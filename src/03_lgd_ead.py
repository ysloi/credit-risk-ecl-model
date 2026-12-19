"""Step 3 - empirical LGD and EAD from realised defaults.

LGD = 1 - (recoveries - collection fees) / principal outstanding at default.
Only loans issued up to LGD_MAX_ISSUE_YEAR are used so that the recovery
work-out is largely complete.

EAD factor = actual principal outstanding at default / contractual
scheduled balance in the default month. Values above 1 capture missed
payments before default.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import PROCESSED, FIG, TAB, LGD_MAX_ISSUE_YEAR

MIN_SEGMENT = 500


def main():
    df = pd.read_parquet(PROCESSED / "loans.parquet")
    d = df[(df.exit_type == "default") & (df.ead_realised > 0)
           & (df.loan_status != "Late (31-120 days)")].copy()

    # ----- LGD -------------------------------------------------------------
    lgd = d[d.issue_year <= LGD_MAX_ISSUE_YEAR]
    w = lgd.ead_realised
    overall = np.average(lgd.lgd_realised, weights=w)
    print(f"LGD sample: {len(lgd):,} charge-offs, EAD-weighted LGD = {overall:.2%}")

    seg = (lgd.groupby(["grade", "term"])
              .apply(lambda g: pd.Series({
                  "n": len(g),
                  "lgd_ead_weighted": np.average(g.lgd_realised, weights=g.ead_realised),
                  "lgd_mean": g.lgd_realised.mean(),
                  "share_zero_recovery": (g.lgd_realised >= 0.999).mean()}),
                  include_groups=False)
              .reset_index())
    by_grade = (lgd.groupby("grade")
                   .apply(lambda g: np.average(g.lgd_realised, weights=g.ead_realised),
                          include_groups=False))
    seg["lgd_model"] = np.where(seg.n >= MIN_SEGMENT, seg.lgd_ead_weighted,
                                seg.grade.map(by_grade))
    seg.to_csv(TAB / "03_lgd_by_grade_term.csv", index=False)
    print(seg.round(4))

    # Recovery maturity check: LGD by issue year (recent years still recovering)
    by_year = (d.groupby("issue_year")
                .apply(lambda g: pd.Series({
                    "n": len(g),
                    "lgd_ead_weighted": np.average(g.lgd_realised, weights=g.ead_realised)}),
                    include_groups=False))
    by_year.to_csv(TAB / "03_lgd_by_issue_year.csv")

    # ----- EAD -------------------------------------------------------------
    e = d[d.sched_bal_at_default > 0].copy()
    e["ead_factor"] = (e.ead_realised / e.sched_bal_at_default).clip(0, 2)
    ead_factor = (e.groupby("term")
                    .apply(lambda g: g.ead_realised.sum() / g.sched_bal_at_default.sum(),
                           include_groups=False))
    print("EAD / scheduled balance at default, by term:\n", ead_factor.round(4))

    # ----- figures -----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    piv = seg.pivot(index="grade", columns="term", values="lgd_model")
    piv.plot(kind="bar", ax=axes[0], rot=0)
    axes[0].axhline(overall, color="black", ls=":", lw=1, label=f"Portfolio {overall:.0%}")
    axes[0].set(title="Realised LGD by grade and term", ylabel="EAD-weighted LGD",
                ylim=(0, 1))
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[0].legend(title="Term (months)", fontsize=8)
    axes[1].hist(lgd.lgd_realised, bins=40, color="#4C72B0")
    axes[1].set(title="Distribution of loan-level LGD", xlabel="LGD", ylabel="Charge-offs")
    fig.tight_layout(); fig.savefig(FIG / "lgd.png", dpi=130); plt.close(fig)

    with open(PROCESSED / "lgd_ead.json", "w") as f:
        json.dump({
            "lgd_overall": overall,
            "lgd_by_grade_term": {f"{r.grade}_{r.term}": r.lgd_model for r in seg.itertuples()},
            "ead_factor_by_term": {str(k): float(v) for k, v in ead_factor.items()},
        }, f, indent=2)


if __name__ == "__main__":
    main()
