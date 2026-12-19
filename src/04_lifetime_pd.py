"""Step 4 - lifetime PD term structure with prepayment as a competing risk,
and a macro link between default rates and unemployment.

(a) Monthly cause-specific hazards for default and prepayment by grade and
    term, estimated from all loans with right-censoring of active loans.
(b) Calendar-year observed / expected default ratio regressed on the US
    unemployment rate -> elasticity used for forward-looking scenarios.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (PROCESSED, FIG, TAB, US_UNEMPLOYMENT, UR_REFERENCE,
                    MACRO_BETA_BENCHMARK)

SMOOTH = 3


def hazards(g: pd.DataFrame, term: int):
    m = g.exit_mob.clip(upper=term).to_numpy()
    t = g.exit_type.to_numpy()
    at_risk = np.bincount(m, minlength=term + 1)[::-1].cumsum()[::-1]  # exit_mob >= k
    d = np.bincount(m[t == "default"], minlength=term + 1)
    p = np.bincount(m[t == "prepay"], minlength=term + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        hd = np.nan_to_num(d / at_risk)[1:term + 1]
        hp = np.nan_to_num(p / at_risk)[1:term + 1]
    sm = lambda h: pd.Series(h).rolling(SMOOTH, center=True, min_periods=1).mean().to_numpy()
    return sm(hd), sm(hp), at_risk[1:term + 1]


def cumulative_incidence(hd, hp):
    surv = np.concatenate([[1.0], np.cumprod(1 - hd - hp)[:-1]])
    return np.cumsum(surv * hd), np.cumsum(surv * hp)


def main():
    df = pd.read_parquet(PROCESSED / "loans.parquet",
                         columns=["grade", "term", "issue_d", "issue_year",
                                  "exit_type", "exit_mob"])
    df = df[df.issue_year >= 2010]

    curves, rows = {}, []
    for (grade, term), g in df.groupby(["grade", "term"]):
        if len(g) < 2000:
            continue
        hd, hp, n = hazards(g, term)
        cd, cp = cumulative_incidence(hd, hp)
        curves[f"{grade}_{term}"] = {"hd": hd.tolist(), "hp": hp.tolist()}
        rows.append({"grade": grade, "term": term, "loans": len(g),
                     "cum_pd_12m": cd[11], "cum_pd_36m": cd[35],
                     "cum_pd_life": cd[-1], "cum_prepay_life": cp[-1]})
    summary = pd.DataFrame(rows)
    summary.to_csv(TAB / "04_lifetime_pd_by_grade_term.csv", index=False)
    print(summary.round(4))

    # ------------------------------------------------------------------ macro
    # Expected defaults per calendar year from the grade/term TTC hazards,
    # compared with observed defaults in that year.
    df["key"] = df["grade"] + "_" + df["term"].astype(str)
    df = df[df.key.isin(curves)]
    issue_idx = df.issue_d.dt.year * 12 + df.issue_d.dt.month - 1
    cumhaz = {k: np.concatenate([[0], np.cumsum(v["hd"])]) for k, v in curves.items()}
    last_m = df.exit_mob.clip(upper=df.term).to_numpy()
    obs_rows = []
    for year in range(2010, 2019):
        y0, y1 = year * 12, year * 12 + 11
        # months on book that fall inside the calendar year
        lo = np.clip(y0 - issue_idx.to_numpy(), 1, None)
        hi = np.minimum(y1 - issue_idx.to_numpy(), last_m)
        valid = hi >= lo
        expected = 0.0
        for k, ch in cumhaz.items():
            sel = valid & (df.key.to_numpy() == k)
            h = np.minimum(hi[sel], len(ch) - 1)
            l = np.minimum(lo[sel], len(ch) - 1)
            expected += (ch[h] - ch[l - 1]).sum()
        def_cal = issue_idx + df.exit_mob
        observed = ((df.exit_type == "default") & (def_cal >= y0) & (def_cal <= y1)).sum()
        obs_rows.append({"year": year, "observed": int(observed), "expected": expected,
                         "unemployment": US_UNEMPLOYMENT[year]})
    macro = pd.DataFrame(obs_rows)
    macro["o_e_ratio"] = macro.observed / macro.expected
    # Weighted least squares of log(O/E) on unemployment
    w = macro.expected.to_numpy()
    w = w / w.mean()
    X = np.column_stack([np.ones(len(macro)), macro.unemployment])
    yv = np.log(macro.o_e_ratio.to_numpy())
    W = np.diag(w)
    beta = np.linalg.solve(X.T @ W @ X, X.T @ W @ yv)
    resid = yv - X @ beta
    sigma2 = (w * resid ** 2).sum() / (len(yv) - 2)
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(X.T @ W @ X)))
    macro.to_csv(TAB / "04_macro_observed_vs_expected.csv", index=False)
    print(macro.round(3))
    print(f"In-sample: log(O/E) = {beta[0]:.3f} + {beta[1]:.3f} * UR  (se {se[1]:.3f})")

    # An in-sample slope <= 0 means falling unemployment coincided with
    # rising defaults - credit-policy drift, not a macro effect. Fall back to
    # the external benchmark in that case.
    if beta[1] > 0 and beta[1] > 2 * se[1]:
        macro_beta, source = float(beta[1]), "in-sample"
    else:
        macro_beta, source = MACRO_BETA_BENCHMARK, "benchmark (in-sample slope rejected)"
    print(f"Macro elasticity used: {macro_beta:.3f} [{source}]")
    pd.Series({"in_sample_slope": beta[1], "in_sample_se": se[1],
               "slope_used": macro_beta, "source": source}).to_csv(
        TAB / "04_macro_elasticity.csv", header=["value"])

    with open(PROCESSED / "lifetime_curves.json", "w") as f:
        json.dump({"curves": curves, "macro_beta": macro_beta,
                   "macro_source": source, "ur_reference": UR_REFERENCE}, f)

    # ------------------------------------------------------------------ plots
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for term, ax in zip((36, 60), axes):
        for grade in "ABCDEFG":
            k = f"{grade}_{term}"
            if k not in curves:
                continue
            cd, _ = cumulative_incidence(np.array(curves[k]["hd"]), np.array(curves[k]["hp"]))
            ax.plot(np.arange(1, term + 1), cd, label=grade)
        ax.set(title=f"Cumulative default rate - {term}-month loans",
               xlabel="Months on book", ylabel="Cumulative PD")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.legend(title="Grade", fontsize=8, ncol=2)
    fig.tight_layout(); fig.savefig(FIG / "lifetime_pd_curves.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.scatter(macro.unemployment, macro.o_e_ratio, s=w / w.max() * 300, alpha=0.7)
    for r in macro.itertuples():
        ax.annotate(str(r.year), (r.unemployment, r.o_e_ratio), fontsize=8,
                    xytext=(4, 4), textcoords="offset points")
    xs = np.linspace(macro.unemployment.min(), macro.unemployment.max(), 50)
    ax.plot(xs, np.exp(beta[0] + beta[1] * xs), "--", color="grey",
            label=f"In-sample fit (slope {beta[1]:.2f}, rejected)")
    ax.legend(fontsize=8)
    ax.set(xlabel="US unemployment rate (%)", ylabel="Observed / expected defaults",
           title="Default rates vs unemployment (calendar year)")
    fig.tight_layout(); fig.savefig(FIG / "macro_link.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
