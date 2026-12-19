"""Step 5 - IFRS 9 staging and probability-weighted ECL for the open book at
the data cut-off.

For every open loan:
  * PD at origination and PD today: the scorecard is applied to origination
    data, then re-applied with the refreshed FICO score.
  * Each PD36 is turned into a monthly default hazard by scaling the
    grade/term base curve so its 36-month cumulative default (with
    prepayment competing) matches the scorecard PD exactly.
  * Stage 3: 31-120 days past due or in default (PD = 100%).
    Stage 2: 16-30 days past due or in grace, OR significant increase in
             credit risk (remaining-life PD at least 2x the PD expected at
             origination for the same window, and +5pp).
    Stage 1: everything else (12-month ECL).
  * ECL = sum_t  S(t-1) * h_d(t) * EAD(t) * LGD * DF(t), where S includes
    prepayment, EAD follows the contractual schedule times the empirical
    EAD factor, and DF uses the loan's contract rate.
  * Three unemployment scenarios scale default hazards for the first
    FORECAST_MONTHS, then revert to the through-the-cycle curve.
"""
import json
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (PROCESSED, FIG, TAB, SCENARIOS, FORECAST_MONTHS,
                    SICR_PD_MULTIPLE, SICR_MIN_ABS_INCREASE, PD_HORIZON,
                    DPD_PD_FLOOR)
from woe import woe_transform

OPEN = ["Current", "In Grace Period", "Late (16-30 days)",
        "Late (31-120 days)", "Default"]
STAGE2_STATUS = ["In Grace Period", "Late (16-30 days)"]
STAGE3_STATUS = ["Late (31-120 days)", "Default"]
K_GRID = np.logspace(-2, np.log10(25), 600)
CHUNK = 100_000


def score(df, art):
    X = woe_transform(df, art["binners"], art["features"])
    return art["model"].predict_proba(X)[:, 1]


def cif36_grid(hd, hp):
    """36-month cumulative default for each hazard multiplier in K_GRID."""
    hd36, hp36 = hd[:PD_HORIZON], hp[:PD_HORIZON]
    H = np.clip(np.outer(K_GRID, hd36), 0, 1 - hp36)
    surv = np.cumprod(1 - H - hp36, axis=1)
    surv = np.hstack([np.ones((len(K_GRID), 1)), surv[:, :-1]])
    return (surv * H).sum(axis=1)


def project(hd, hp, mob, k, months, macro_mult):
    """Marginal default probability for months t=1..months after cut-off.
    hd, hp: base curves indexed by month on book (0 = month 1)."""
    term = len(hd)
    t = np.arange(1, months + 1)
    idx = mob[:, None] + t[None, :] - 1
    valid = idx < term
    idx = np.minimum(idx, term - 1)
    mult = np.where(t <= FORECAST_MONTHS, macro_mult, 1.0)[None, :]
    h_d = np.where(valid, np.clip(hd[idx] * k[:, None] * mult, 0, 1 - hp[idx]), 0.0)
    h_p = np.where(valid, hp[idx], 0.0)
    surv = np.cumprod(1 - h_d - h_p, axis=1)
    surv = np.hstack([np.ones((len(mob), 1)), surv[:, :-1]])
    return surv * h_d, valid


def main():
    art = pickle.load(open(PROCESSED / "pd_model.pkl", "rb"))
    lc = json.load(open(PROCESSED / "lifetime_curves.json"))
    le = json.load(open(PROCESSED / "lgd_ead.json"))
    curves = {k: (np.array(v["hd"]), np.array(v["hp"])) for k, v in lc["curves"].items()}
    beta, ur_ref = lc["macro_beta"], lc["ur_reference"]

    df = pd.read_parquet(PROCESSED / "loans.parquet")
    df = df[df.loan_status.isin(OPEN) & (df.out_prncp > 0)].copy()
    df["key"] = df.grade + "_" + df.term.astype(str)
    df = df[df.key.isin(curves)].reset_index(drop=True)
    print(f"Open book at cut-off: {len(df):,} loans, "
          f"outstanding {df.out_prncp.sum()/1e9:.2f} bn")

    # --- PDs ------------------------------------------------------------------
    df["pd36_orig"] = score(df, art)
    cur = df.copy()
    cur["fico"] = cur["last_fico"].fillna(cur["fico"])
    df["pd36_now"] = score(cur, art)

    for col_pd, col_k in (("pd36_orig", "k_orig"), ("pd36_now", "k_now")):
        df[col_k] = np.nan
        for key, g in df.groupby("key"):
            hd, hp = curves[key]
            grid = cif36_grid(hd, hp)
            df.loc[g.index, col_k] = np.interp(g[col_pd], grid, K_GRID)
    # Calibration check: CIF36 implied by k equals the scorecard PD
    chk = []
    for key, g in df.sample(20000, random_state=0).groupby("key"):
        hd, hp = curves[key]
        mpd, _ = project(hd, hp, np.zeros(len(g), int), g.k_now.to_numpy(), PD_HORIZON, 1.0)
        chk.append(np.abs(mpd.sum(1) - g.pd36_now.clip(upper=cif36_grid(hd, hp).max())).max())
    print(f"Max |CIF36(k) - PD36| on sample: {max(chk):.2e}")

    # --- LGD / EAD / discounting ---------------------------------------------
    df["lgd"] = df.key.map(le["lgd_by_grade_term"]).fillna(le["lgd_overall"])
    df["ead_factor"] = df.term.astype(str).map(le["ead_factor_by_term"]).fillna(1.0)
    df["mob"] = df.mob_at_cutoff.clip(lower=0).astype(int)
    df["rem"] = (df.term - df.mob).clip(lower=1).astype(int)

    # --- staging ----------------------------------------------------------------
    df["stage"] = 1
    life = {}
    for col_k in ("k_orig", "k_now"):
        out = np.zeros(len(df))
        for key, g in df.groupby("key"):
            hd, hp = curves[key]
            mpd, _ = project(hd, hp, g.mob.to_numpy(), g[col_k].to_numpy(), 60, 1.0)
            out[g.index] = mpd.sum(1)
        life[col_k] = out
    df["lifetime_pd_expected_at_orig"] = life["k_orig"]
    df["lifetime_pd_now"] = life["k_now"]
    sicr = ((df.lifetime_pd_now >= SICR_PD_MULTIPLE * df.lifetime_pd_expected_at_orig)
            & (df.lifetime_pd_now - df.lifetime_pd_expected_at_orig >= SICR_MIN_ABS_INCREASE))
    df["sicr_pd"] = sicr
    print(f"SICR (PD test) loans: {sicr.sum():,}; "
          f"days-past-due Stage 2 loans: {df.loan_status.isin(STAGE2_STATUS).sum():,}")
    df.loc[sicr | df.loan_status.isin(STAGE2_STATUS), "stage"] = 2
    df.loc[df.loan_status.isin(STAGE3_STATUS), "stage"] = 3

    # --- ECL by scenario ----------------------------------------------------------
    results = {}
    for name, (ur, weight, lgd_add) in list(SCENARIOS.items()) + [("TTC (no macro)", (ur_ref, 0, 0))]:
        mult = np.exp(beta * (ur - ur_ref))
        ecl12 = np.zeros(len(df)); ecl_life = np.zeros(len(df)); pd12 = np.zeros(len(df))
        lgd = np.minimum(df.lgd.to_numpy() + lgd_add, 1.0)
        for key, g in df.groupby("key"):
            hd, hp = curves[key]
            for s in range(0, len(g), CHUNK):
                gi = g.iloc[s:s + CHUNK]
                idx = gi.index.to_numpy()
                T = 60
                mpd, valid = project(hd, hp, gi.mob.to_numpy(), gi.k_now.to_numpy(), T, mult)
                t = np.arange(1, T + 1)
                r = (gi.int_rate.to_numpy() / 1200)[:, None]
                n = gi.rem.to_numpy()[:, None]
                bal0 = gi.out_prncp.to_numpy()[:, None]
                kk = t[None, :] - 1          # payments made before month t
                with np.errstate(over="ignore", invalid="ignore"):
                    bal = bal0 * ((1 + r) ** n - (1 + r) ** kk) / ((1 + r) ** n - 1)
                bal = np.where(kk < n, np.clip(bal, 0, None), 0.0)
                ead = np.minimum(bal * gi.ead_factor.to_numpy()[:, None], bal0)
                dfac = (1 + r) ** (-(t[None, :] - 0.5))
                loss = mpd * ead * dfac * lgd[idx][:, None]
                ecl12[idx] = loss[:, :12].sum(1)
                ecl_life[idx] = loss.sum(1)
                pd12[idx] = mpd[:, :12].sum(1)
        stage = df.stage.to_numpy()
        # Early-delinquency floor: lifetime loss at least floor x EAD x LGD.
        floor = df.loan_status.map(DPD_PD_FLOOR).fillna(0).to_numpy()
        ecl_life = np.maximum(ecl_life, floor * df.out_prncp.to_numpy() * lgd)
        ecl12 = np.minimum(np.maximum(ecl12, floor * df.out_prncp.to_numpy() * lgd), ecl_life)
        pd12 = np.maximum(pd12, floor)
        ecl = np.where(stage == 1, ecl12, ecl_life)
        ecl = np.where(stage == 3, df.out_prncp.to_numpy() * lgd, ecl)
        assert (ecl12 <= ecl_life + 1e-6).all(), "12m ECL exceeds lifetime ECL"
        results[name] = {"ecl": ecl, "ecl12": ecl12, "ecl_life": ecl_life,
                         "pd12": pd12, "weight": weight, "mult": mult, "ur": ur}
        print(f"{name:15s} UR {ur:.1f}%  PD multiplier {mult:.3f}  ECL {ecl.sum()/1e6:,.1f} mn")

    w = np.array([results[s]["weight"] for s in SCENARIOS])
    assert abs(w.sum() - 1) < 1e-9
    df["ecl"] = sum(results[s]["ecl"] * results[s]["weight"] for s in SCENARIOS)
    df["ecl_12m_base"] = results["Base"]["ecl12"]
    df["ecl_lifetime_base"] = results["Base"]["ecl_life"]
    df["pd12_base"] = np.where(df.stage == 3, 1.0, results["Base"]["pd12"])
    for s in results:
        df[f"ecl_{s.split()[0].lower()}"] = results[s]["ecl"]

    # --- summaries ----------------------------------------------------------------
    def summarise(by):
        g = df.groupby(by).agg(loans=("id", "size"), exposure=("out_prncp", "sum"),
                               ecl=("ecl", "sum"), avg_pd12=("pd12_base", "mean"))
        g["coverage"] = g.ecl / g.exposure
        tot = g.sum(numeric_only=True)
        tot["coverage"] = tot.ecl / tot.exposure
        tot["avg_pd12"] = df.pd12_base.mean()
        g.loc["Total"] = tot
        return g

    by_stage = summarise("stage"); by_grade = summarise("grade")
    by_stage.to_csv(TAB / "05_ecl_by_stage.csv"); by_grade.to_csv(TAB / "05_ecl_by_grade.csv")
    scen = pd.DataFrame([{"scenario": s, "unemployment": r["ur"], "weight": r["weight"],
                          "pd_multiplier": r["mult"], "ecl": r["ecl"].sum(),
                          "coverage": r["ecl"].sum() / df.out_prncp.sum()}
                         for s, r in results.items()])
    scen.loc[len(scen)] = {"scenario": "Probability-weighted", "unemployment": np.nan,
                           "weight": 1.0, "pd_multiplier": np.nan, "ecl": df.ecl.sum(),
                           "coverage": df.ecl.sum() / df.out_prncp.sum()}
    scen.to_csv(TAB / "05_ecl_by_scenario.csv", index=False)
    print("\n", by_stage.round(4), "\n\n", by_grade.round(4), "\n\n", scen.round(4))

    df[["id", "grade", "sub_grade", "term", "issue_d", "loan_status", "out_prncp",
        "int_rate", "mob", "rem", "fico", "last_fico", "pd36_orig", "pd36_now",
        "lifetime_pd_expected_at_orig", "lifetime_pd_now", "sicr_pd", "stage",
        "pd12_base", "lgd", "ead_factor", "ecl_12m_base", "ecl_lifetime_base",
        "ecl_upside", "ecl_base", "ecl_downside", "ecl"]].to_parquet(
        PROCESSED / "ecl_loan_level.parquet", index=False)

    # --- figures ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    st = by_stage.drop("Total")
    axes[0].bar([f"Stage {int(i)}" for i in st.index], st.exposure / 1e6, color="#4C72B0")
    axes[0].set(title="Exposure by stage", ylabel="Outstanding principal ($ mn)")
    axes[1].bar([f"Stage {int(i)}" for i in st.index], st.coverage, color="#C44E52")
    for i, v in enumerate(st.coverage):
        axes[1].text(i, v, f"{v:.1%}", ha="center", va="bottom", fontsize=9)
    axes[1].set(title="ECL coverage by stage", ylabel="ECL / exposure")
    axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    fig.tight_layout(); fig.savefig(FIG / "ecl_by_stage.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    sc = scen.set_index("scenario").drop("TTC (no macro)")
    colors = ["#55A868", "#4C72B0", "#C44E52", "#333333"]
    ax.bar(sc.index, sc.ecl / 1e6, color=colors)
    for i, v in enumerate(sc.ecl / 1e6):
        ax.text(i, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=9)
    ax.set(title="ECL by macro scenario", ylabel="ECL ($ mn)")
    fig.tight_layout(); fig.savefig(FIG / "ecl_scenarios.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    gr = by_grade.drop("Total")
    ax.bar(gr.index, gr.coverage, color="#8172B2")
    ax.set(title="ECL coverage by grade", ylabel="ECL / exposure", xlabel="Lending Club grade")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    fig.tight_layout(); fig.savefig(FIG / "ecl_by_grade.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
