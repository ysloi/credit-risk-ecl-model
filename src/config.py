"""Shared paths and modelling assumptions for the Lending Club IFRS 9 ECL project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "accepted_2007_to_2018Q4.csv"
PROCESSED = ROOT / "data" / "processed"
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
for p in (PROCESSED, FIG, TAB):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42

# --- PD model design -------------------------------------------------------
# Target: default within 36 months of origination (observable for any loan
# issued at least 36 months before the data cut-off).
PD_HORIZON = 36
TRAIN_YEARS = (2012, 2013, 2014)     # development sample
OOT_YEARS = (2015,)                  # out-of-time validation sample

# --- LGD -------------------------------------------------------------------
# Only charge-offs old enough for recoveries to be largely complete.
LGD_MAX_ISSUE_YEAR = 2014

# --- Macro scenarios (US unemployment rate, %) -----------------------------
# Annual averages, BLS CPS series LNS14000000.
US_UNEMPLOYMENT = {
    2007: 4.6, 2008: 5.8, 2009: 9.3, 2010: 9.6, 2011: 8.9, 2012: 8.1,
    2013: 7.4, 2014: 6.2, 2015: 5.3, 2016: 4.9, 2017: 4.4, 2018: 3.9,
    2019: 3.7,
}
# Forward-looking scenarios applied to the first FORECAST_MONTHS of the
# projection, then reverting to the through-the-cycle curve.
SCENARIOS = {
    #            unemployment, weight, LGD add-on
    "Upside":   (3.5, 0.25, 0.00),
    "Base":     (4.0, 0.50, 0.00),
    "Downside": (7.5, 0.25, 0.05),
}
FORECAST_MONTHS = 24
# PDs are calibrated to the latest observable vintage, so scenarios are
# expressed relative to unemployment at the reporting date (2018 average).
UR_REFERENCE = 3.9
# Sensitivity of log default rate to a 1pp rise in unemployment. Lending
# Club's own history has no recession and its credit mix loosened as
# unemployment fell, so the in-sample slope is confounded (step 4 shows it).
# Benchmark (FRED annual averages): credit-card charge-offs CORCCACBS rose
# from 3.99% (2007) to 9.40% (2010) as UNRATE went from 4.62% to 9.61%:
# ln(9.40/3.99) / 4.99 = 0.172 -> 0.17.
MACRO_BETA_BENCHMARK = 0.17

# --- Staging (IFRS 9) ------------------------------------------------------
SICR_PD_MULTIPLE = 2.0      # lifetime PD at least doubled since origination
SICR_MIN_ABS_INCREASE = 0.05  # ... and up by at least 5 percentage points

# The scorecard uses application data only, so it cannot see that a loan is
# already behind. Expert-judgement floors on the lifetime PD of early-
# delinquent loans (the snapshot data has no month-by-month roll rates to
# estimate these from). Treated as a key assumption in the README.
DPD_PD_FLOOR = {"In Grace Period": 0.25, "Late (16-30 days)": 0.50}
