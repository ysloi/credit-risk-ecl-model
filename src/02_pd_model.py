"""Step 2 - WOE logistic-regression PD scorecard with out-of-time validation.

Target: default within 36 months of origination (PD36).
Development: loans issued 2012-2014. Out-of-time test: loans issued 2015.
The lender's own sub-grade is kept OUT of the model and used as a benchmark.
"""
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss

from config import PROCESSED, FIG, TAB, PD_HORIZON, TRAIN_YEARS, OOT_YEARS
from woe import fit_binners, woe_transform

NUMERIC = ["fico", "dti", "annual_inc", "loan_amnt", "pti", "loan_to_income",
           "revol_util", "inq_last_6mths", "delinq_2yrs", "open_acc", "total_acc",
           "pub_rec", "mort_acc", "acc_open_past_24mths", "bc_util",
           "percent_bc_gt_75", "credit_hist_yrs", "emp_years",
           "pub_rec_bankruptcies", "num_tl_op_past_12m", "revol_bal",
           "tot_cur_bal", "total_rev_hi_lim"]
CATEGORICAL = ["term", "home_ownership", "purpose", "verification_status",
               "addr_state"]
IV_MIN = 0.02
CORR_MAX = 0.6

# Scorecard scaling: 600 points = 19:1 good:bad odds, 20 points to double odds.
PDO, BASE_SCORE, BASE_ODDS = 20, 600, 19


def ks_stat(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def psi(expected, actual, bins=10):
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def main():
    df = pd.read_parquet(PROCESSED / "loans.parquet")
    df = df[df["mob_at_cutoff"] >= PD_HORIZON]
    df["target"] = ((df["exit_type"] == "default")
                    & (df["exit_mob"] <= PD_HORIZON)).astype(int)
    dev = df[df["issue_year"].isin(TRAIN_YEARS)].copy()
    oot = df[df["issue_year"].isin(OOT_YEARS)].copy()
    print(f"Development: {len(dev):,} loans, PD36 = {dev.target.mean():.2%}")
    print(f"Out-of-time: {len(oot):,} loans, PD36 = {oot.target.mean():.2%}")

    # --- WOE binning and IV ---------------------------------------------------
    binners = fit_binners(dev, dev["target"], NUMERIC, CATEGORICAL)
    iv = pd.Series({c: b.iv for c, b in binners.items()}).sort_values(ascending=False)
    iv.rename("information_value").to_csv(TAB / "02_information_value.csv")
    print("\nInformation value:\n", iv.round(4))

    candidates = [c for c in iv.index if iv[c] >= IV_MIN]
    X_dev_all = woe_transform(dev, binners, candidates)
    corr = X_dev_all.corr().abs()
    selected = []
    for c in candidates:                         # ordered by IV, keep strongest
        if all(corr.loc[c, s] < CORR_MAX for s in selected):
            selected.append(c)

    # Refit until every coefficient has the expected (negative) sign:
    # higher WOE = safer bin = lower PD.
    while True:
        model = LogisticRegression(C=1.0, max_iter=2000)
        model.fit(X_dev_all[selected], dev["target"])
        coefs = pd.Series(model.coef_[0], index=selected)
        wrong = coefs[coefs >= 0]
        if wrong.empty:
            break
        selected.remove(wrong.idxmax())
    print("\nSelected features:", selected)

    # --- scoring -------------------------------------------------------------
    X_dev = X_dev_all[selected]
    X_oot = woe_transform(oot, binners, selected)
    dev["pd36"] = model.predict_proba(X_dev)[:, 1]
    oot["pd36"] = model.predict_proba(X_oot)[:, 1]

    factor = PDO / np.log(2)
    offset = BASE_SCORE - factor * np.log(BASE_ODDS)
    to_score = lambda p: offset + factor * np.log((1 - p) / p)
    dev["score"], oot["score"] = to_score(dev["pd36"]), to_score(oot["pd36"])

    # Scorecard points per bin: -(beta * WOE) * factor + share of offset.
    n = len(selected)
    rows = []
    for c in selected:
        b = binners[c]
        lab = b.labels()
        for bin_id, w in b.woe_map.items():
            pts = -(coefs[c] * w + model.intercept_[0] / n) * factor + offset / n
            rows.append({"feature": c, "bin": lab.get(bin_id, bin_id),
                         "woe": round(w, 4), "points": round(pts, 1),
                         "bad_rate_dev": round(b.table.loc[bin_id, "bad_rate"], 4),
                         "n_dev": int(b.table.loc[bin_id, "n"])})
    pd.DataFrame(rows).to_csv(TAB / "02_scorecard_points.csv", index=False)

    # --- validation ------------------------------------------------------------
    sub_grade_rank = lambda s: s.rank(method="dense")   # A1 < ... < G5
    metrics = {}
    for name, d in (("development", dev), ("out_of_time", oot)):
        auc = roc_auc_score(d.target, d.pd36)
        metrics[name] = {
            "loans": len(d), "observed_pd36": d.target.mean(),
            "mean_predicted_pd36": d.pd36.mean(), "auc": auc, "gini": 2 * auc - 1,
            "ks": ks_stat(d.target, d.pd36),
            "brier": brier_score_loss(d.target, d.pd36),
            "benchmark_auc_lc_subgrade": roc_auc_score(d.target, sub_grade_rank(d.sub_grade)),
            "benchmark_auc_int_rate": roc_auc_score(d.target, d.int_rate),
        }
    metrics["score_psi_dev_vs_oot"] = {"psi": psi(dev.score, oot.score)}
    m = pd.DataFrame(metrics).T
    m.to_csv(TAB / "02_pd_validation.csv")
    print("\n", m.round(4))

    coefs.rename("coefficient").to_csv(TAB / "02_coefficients.csv")

    # Calibration by decile (OOT)
    oot["decile"] = pd.qcut(oot.pd36, 10, labels=False) + 1
    cal = oot.groupby("decile").agg(predicted=("pd36", "mean"),
                                    observed=("target", "mean"),
                                    loans=("target", "size"))
    cal.to_csv(TAB / "02_oot_calibration.csv")

    # --- figures ---------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, d in (("Development 2012-14", dev), ("Out-of-time 2015", oot)):
        fpr, tpr, _ = roc_curve(d.target, d.pd36)
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(d.target, d.pd36):.3f})")
    fpr, tpr, _ = roc_curve(oot.target, sub_grade_rank(oot.sub_grade))
    ax.plot(fpr, tpr, "--", color="grey",
            label=f"LC sub-grade, OOT (AUC {metrics['out_of_time']['benchmark_auc_lc_subgrade']:.3f})")
    ax.plot([0, 1], [0, 1], ":", color="black", lw=0.8)
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="PD36 scorecard - ROC")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "pd_roc.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(cal.index, cal.predicted, "o-", label="Predicted")
    ax.plot(cal.index, cal.observed, "s-", label="Observed")
    ax.set(xlabel="Risk decile (out-of-time 2015)", ylabel="36-month default rate",
           title="PD36 calibration - out-of-time")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend(); fig.tight_layout(); fig.savefig(FIG / "pd_calibration_oot.png", dpi=130)
    plt.close(fig)

    # --- recalibration for production use --------------------------------------
    # After validation, shift the intercept so the mean PD matches the latest
    # fully observed vintage (2015). Ranking is unchanged.
    logit = np.log(oot.pd36 / (1 - oot.pd36))
    lo, hi = -2.0, 2.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-(logit + mid)))).mean() < oot.target.mean():
            lo = mid
        else:
            hi = mid
    shift = (lo + hi) / 2
    print(f"Intercept shift to calibrate to 2015 vintage: {shift:+.4f}")
    model.intercept_ = model.intercept_ + shift

    with open(PROCESSED / "pd_model.pkl", "wb") as f:
        pickle.dump({"binners": binners, "features": selected, "model": model,
                     "offset": offset, "factor": factor,
                     "calibration_shift": shift}, f)


if __name__ == "__main__":
    main()
