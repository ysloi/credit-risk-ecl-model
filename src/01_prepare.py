"""Step 1 - load the raw Lending Club file, clean it and derive loan outcomes.

Outputs data/processed/loans.parquet with one row per loan and:
  * origination features
  * outcome: exit_type (default / prepay / matured / active) and exit_mob
    (months on book at default or payoff; months on book at cut-off if active)
  * realised EAD and LGD for defaulted loans
"""
import numpy as np
import pandas as pd

from config import RAW_FILE, PROCESSED, TAB

COLS = [
    "id", "loan_amnt", "funded_amnt", "term", "int_rate", "installment",
    "grade", "sub_grade", "emp_length", "home_ownership", "annual_inc",
    "verification_status", "issue_d", "loan_status", "purpose", "addr_state",
    "dti", "delinq_2yrs", "earliest_cr_line", "fico_range_low",
    "fico_range_high", "inq_last_6mths", "open_acc", "pub_rec", "revol_bal",
    "revol_util", "total_acc", "out_prncp", "total_pymnt", "total_rec_prncp",
    "total_rec_int", "recoveries", "collection_recovery_fee", "last_pymnt_d",
    "last_fico_range_high", "last_fico_range_low", "application_type",
    "mort_acc", "acc_open_past_24mths", "bc_util", "percent_bc_gt_75",
    "pub_rec_bankruptcies", "num_tl_op_past_12m", "tot_cur_bal",
    "total_rev_hi_lim",
]

DEFAULT_STATUSES = {
    "Charged Off", "Default",
    "Does not meet the credit policy. Status:Charged Off",
}
PAID_STATUSES = {
    "Fully Paid", "Does not meet the credit policy. Status:Fully Paid",
}


def months_between(later: pd.Series, earlier: pd.Series) -> pd.Series:
    return (later.dt.year - earlier.dt.year) * 12 + (later.dt.month - earlier.dt.month)


def main():
    print("Reading raw file ...")
    df = pd.read_csv(RAW_FILE, usecols=COLS, low_memory=False)
    audit = {"raw_rows": len(df)}

    # Footer/summary rows in the raw file have no issue date.
    df = df[df["issue_d"].notna() & df["loan_amnt"].notna()].copy()
    df["id"] = pd.to_numeric(df["id"], errors="coerce")
    df = df.dropna(subset=["id"]).drop_duplicates("id")
    audit["after_dropping_blank_rows"] = len(df)

    # --- types --------------------------------------------------------------
    df["term"] = df["term"].str.extract(r"(\d+)").astype(int)
    for c in ("issue_d", "last_pymnt_d", "earliest_cr_line"):
        df[c] = pd.to_datetime(df[c], format="%b-%Y", errors="coerce")
    df["issue_year"] = df["issue_d"].dt.year
    df["fico"] = (df["fico_range_low"] + df["fico_range_high"]) / 2
    df["last_fico"] = (df["last_fico_range_low"] + df["last_fico_range_high"]) / 2
    df.loc[df["last_fico"] < 300, "last_fico"] = np.nan   # 0 = no refresh
    df["credit_hist_yrs"] = (df["issue_d"] - df["earliest_cr_line"]).dt.days / 365.25
    df["emp_years"] = (df["emp_length"].str.replace("< 1", "0", regex=False)
                       .str.extract(r"(\d+)")[0].astype(float))
    df["pti"] = df["installment"] * 12 / df["annual_inc"].replace(0, np.nan)
    df["loan_to_income"] = df["loan_amnt"] / df["annual_inc"].replace(0, np.nan)
    df.loc[df["dti"] < 0, "dti"] = np.nan

    # --- data cut-off -------------------------------------------------------
    cutoff = df["last_pymnt_d"].max()
    print(f"Data cut-off (latest payment date): {cutoff:%b-%Y}")
    audit["cutoff"] = f"{cutoff:%Y-%m}"
    df["mob_at_cutoff"] = months_between(pd.Series(cutoff, index=df.index), df["issue_d"])

    # --- outcomes -----------------------------------------------------------
    # Months on book at last payment; the borrower defaults on the next one.
    last_mob = months_between(df["last_pymnt_d"], df["issue_d"]).fillna(0).clip(lower=0)
    status = df["loan_status"]

    df["exit_type"] = "active"
    df.loc[status.isin(DEFAULT_STATUSES), "exit_type"] = "default"
    # Seriously delinquent loans at cut-off are treated as defaults
    # (missed payments since last_pymnt_d).
    df.loc[status.eq("Late (31-120 days)"), "exit_type"] = "default"
    paid = status.isin(PAID_STATUSES)
    df.loc[paid & (last_mob < df["term"] - 1), "exit_type"] = "prepay"
    df.loc[paid & (last_mob >= df["term"] - 1), "exit_type"] = "matured"

    df["exit_mob"] = df["mob_at_cutoff"].clip(upper=df["term"])
    is_def = df["exit_type"].eq("default")
    df.loc[is_def, "exit_mob"] = (last_mob[is_def] + 1).clip(upper=df["term"] + 6)
    is_paid = df["exit_type"].isin(["prepay", "matured"])
    df.loc[is_paid, "exit_mob"] = last_mob[is_paid].clip(lower=1)
    df["exit_mob"] = df["exit_mob"].astype(int).clip(lower=1)

    # --- realised EAD / LGD for defaulted loans -----------------------------
    df["ead_realised"] = np.where(is_def, df["funded_amnt"] - df["total_rec_prncp"], np.nan)
    net_rec = (df["recoveries"] - df["collection_recovery_fee"]).clip(lower=0)
    df["lgd_realised"] = np.where(
        is_def & (df["ead_realised"] > 0),
        (1 - net_rec / df["ead_realised"]).clip(0, 1), np.nan)

    # Scheduled (contractual) balance at the default month, to measure how
    # actual exposure at default compares with the amortisation schedule.
    r = df["int_rate"] / 1200
    n = df["term"]
    k = (df["exit_mob"] - 1).clip(lower=0)
    sched = df["funded_amnt"] * ((1 + r) ** n - (1 + r) ** k) / ((1 + r) ** n - 1)
    df["sched_bal_at_default"] = np.where(is_def, sched, np.nan)

    df["is_individual"] = df["application_type"].eq("Individual").astype(int)
    df = df.drop(columns=["fico_range_low", "fico_range_high",
                          "last_fico_range_low", "last_fico_range_high",
                          "emp_length", "earliest_cr_line", "application_type"])

    audit["final_rows"] = len(df)
    df.to_parquet(PROCESSED / "loans.parquet", index=False)

    summary = (df.groupby("issue_year")
                 .agg(loans=("id", "size"),
                      funded_mn=("funded_amnt", lambda s: s.sum() / 1e6),
                      default_share=("exit_type", lambda s: (s == "default").mean()),
                      prepay_share=("exit_type", lambda s: (s == "prepay").mean()),
                      active_share=("exit_type", lambda s: (s == "active").mean()))
                 .round(4))
    summary.to_csv(TAB / "01_vintage_summary.csv")
    print(summary)
    print(df["loan_status"].value_counts())
    pd.Series(audit).to_csv(TAB / "01_data_audit.csv", header=["value"])
    print(audit)


if __name__ == "__main__":
    main()
