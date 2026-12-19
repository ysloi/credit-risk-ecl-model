# IFRS 9 Expected Credit Loss for an Unsecured Consumer Loan Book (Lending Club 2007–2018)

An end-to-end credit risk pipeline in Python. It builds a probability of default (PD) scorecard, empirical loss given default (LGD) and exposure at default (EAD), lifetime PD curves with prepayment, IFRS 9 staging, and scenario-weighted expected credit loss (ECL). It runs on 2.26 million Lending Club personal loans.

The project's structure (PD → EAD → LGD → lifetime PD → ECL) was inspired by [sumsur/ECL-modeling-project](https://github.com/sumsur/ECL-modeling-project), which applies it to Freddie Mac mortgages. This project uses a different asset class and dataset, and adds the pieces that the mortgage project had to assume or leave out:

| Component | Earlier mortgage project | This project |
|---|---|---|
| PD validation | Random split, loans grouped so none is in both sets | **Out-of-time**: develop on 2012–14 vintages, test on 2015 |
| Benchmark | – | Scorecard compared against the lender's own sub-grade |
| LGD | Assumed 20 / 35 / 50 % | **Measured** from 77k charge-offs and their recoveries |
| EAD | Current balance | Amortisation schedule × **empirical EAD factor** |
| Lifetime PD | Constant hazard extrapolated from the 12-month PD | **Hazard curves estimated by grade and term, with prepayment as a competing risk** |
| Staging | – | Stage 1 / 2 / 3 using a SICR test and days-past-due backstops |
| Scenarios | LGD only | **Unemployment-driven PD** (and downturn LGD), probability-weighted |

## Data

- **Source:** Lending Club accepted loans 2007–2018Q4 (`accepted_2007_to_2018Q4.csv`, 1.68 GB, 2,260,668 loans, 151 columns), downloaded from the CC0 mirror on Hugging Face: [codesignal/lending-club-loan-accepted](https://huggingface.co/datasets/codesignal/lending-club-loan-accepted).
- **Data cut-off:** March 2019, the latest payment date in the file. This is the reporting date for the ECL.
- **Granularity:** the file is a snapshot with one row per loan, not monthly performance history. The month of default is inferred from the last payment date, and a payoff before the final scheduled month is treated as prepayment.

## How to run

```bash
pip install -r requirements.txt
# put accepted_2007_to_2018Q4.csv in data/raw/
python run_all.py        # about 3 minutes on a laptop with 8 GB RAM
```

| Step | Script | What it does |
|---|---|---|
| 1 | `src/01_prepare.py` | Cleans the data, derives outcomes (default / prepay / matured / active, with exit month) and realised EAD and LGD |
| 2 | `src/02_pd_model.py` | WOE binning with monotonic merging, IV selection, logistic scorecard, out-of-time validation, recalibration |
| 3 | `src/03_lgd_ead.py` | Empirical LGD by grade × term; EAD factor |
| 4 | `src/04_lifetime_pd.py` | Default and prepayment hazard curves by grade × term; test of the link to unemployment |
| 5 | `src/05_ecl.py` | Loan-level PD calibration, staging, 12-month and lifetime ECL for each scenario |

All assumptions are in `src/config.py`. Tables go to `outputs/tables/` and charts to `outputs/figures/`.

---

## 1. Portfolio and outcomes

| Vintage | Loans | Defaulted | Prepaid | Still active (Mar-2019) |
|---|---|---|---|---|
| 2012 | 53k | 16.2 % | 49.7 % | 0 % |
| 2014 | 236k | 17.6 % | 54.5 % | 5 % |
| 2015 | 421k | 18.3 % | 50.0 % | 10 % |
| 2016 | 434k | 16.8 % | 46.0 % | 31 % |
| 2018 | 495k | 3.3 % | 9.6 % | 87 % |

About half of all loans prepay. Any lifetime PD or EAD that ignores prepayment overstates losses heavily.

## 2. PD scorecard

- **Target:** default within 36 months of origination (PD36). A loan counts as defaulted if it was charged off or is 31–120 days past due.
- **Samples:** development uses 2012–2014 vintages (423,810 loans, PD36 15.3%). Out-of-time testing uses the 2015 vintage (421,095 loans, PD36 17.3%).
- **Method:** each variable is split into quantile bins, and adjacent bins are merged until the default rate is monotonic. Variables with Information Value (IV) ≥ 0.02 are kept, and any pair with WOE correlation ≥ 0.6 is reduced to the stronger one. The model is a logistic regression in which every coefficient must have the expected sign. Lending Club's own grade and interest rate are deliberately left out so they can serve as benchmarks.
- **Selected variables (12):** FICO, loan-to-income, term, accounts opened in the past 24 months, annual income, DTI, total current balance, total revolving limit, % of bankcards above 75% utilisation, income verification, number of mortgage accounts, home ownership.

| Metric | Development 2012–14 | Out-of-time 2015 |
|---|---|---|
| AUC | 0.662 | **0.675** |
| Gini | 0.324 | 0.351 |
| KS | 0.233 | 0.252 |
| Brier | 0.124 | 0.135 |
| Benchmark AUC: Lending Club sub-grade | 0.658 | 0.684 |
| Score PSI, development vs out-of-time | – | **0.013** (stable) |

![ROC](outputs/figures/pd_roc.png)

Built from application data alone, the scorecard nearly matches the lender's own sub-grade out of time. The lender's grade also draws on its internal data.

![Calibration](outputs/figures/pd_calibration_oot.png)

The model ranks the 2015 vintage well but underpredicts its default rate (16.2% predicted vs 17.3% observed). The 2015 loans were riskier than the earlier vintages. For production use, the intercept is shifted by +0.084 so that the mean PD matches the latest fully observed vintage. This changes the level of PDs but not their ranking. Points per bin are in `outputs/tables/02_scorecard_points.csv`.

## 3. LGD and EAD from realised losses

- **LGD sample:** 77,261 charge-offs from loans issued up to 2014, so that collections are largely complete. LGD = 1 − (recoveries − collection fees) / principal outstanding at default.
- **Result:** EAD-weighted LGD is **89.1%**, with very little variation by grade (88–90%). About 25% of charge-offs recover nothing.

![LGD](outputs/figures/lgd.png)

The LGD distribution clusters around 85%. That fits charged-off accounts being sold to debt buyers at a fairly standard price, so recovery depends little on borrower quality. This differs sharply from mortgages, where collateral drives LGD.

- **EAD factor:** actual principal at default ÷ scheduled balance in the default month = **1.025** for 36-month loans and **1.009** for 60-month loans. Borrowers usually miss a few payments before default, so exposure sits slightly above the amortisation schedule.

## 4. Lifetime PD with prepayment as a competing risk

For each grade × term segment, the pipeline estimates monthly cause-specific hazards for default and for prepayment. Loans still active at the cut-off are censored. Cumulative default comes from the Aalen–Johansen form:

$$
CIF_D(t)=\sum_{m\le t} S(m-1)\,h_D(m),\qquad S(m)=\prod_{j\le m}\big(1-h_D(j)-h_P(j)\big)
$$

![Lifetime PD](outputs/figures/lifetime_pd_curves.png)

| Grade | 36-month loans: lifetime PD | 60-month loans: lifetime PD | 60-month loans: lifetime prepayment |
|---|---|---|---|
| A | 5.6 % | 8.3 % | 67 % |
| C | 19.0 % | 23.5 % | 59 % |
| E | 30.9 % | 37.6 % | 50 % |
| G | – | 46.7 % | 45 % |

Default hazard peaks around months 8–20 and then declines. A constant-hazard assumption would misstate both 12-month and lifetime PD.

**Loan-level PD.** Each loan's scorecard PD36 is mapped to a hazard multiplier *k*, so that its segment curve scaled by *k* reproduces the PD exactly over 36 months. The maximum reconciliation error is 5×10⁻⁶.

## 5. Forward-looking scenarios: what the data could and could not support

The pipeline tests whether calendar-year default rates (observed ÷ expected from the through-the-cycle curves) move with US unemployment:

![Macro link](outputs/figures/macro_link.png)

The in-sample slope is **negative** (−0.12 per percentage point, se 0.03). Unemployment fell steadily from 2010 to 2018 while Lending Club's credit quality weakened, and the sample contains no recession. That slope reflects credit-policy drift, not macro sensitivity, so the model **rejects it** and uses an external benchmark instead.

**Where the 0.17 comes from.** The benchmark is taken from the last US recession, using credit-card charge-offs as the closest published comparison for unsecured consumer loans:

| Annual averages (FRED) | 2007 | 2010 | Change |
|---|---|---|---|
| Credit-card charge-off rate, all commercial banks (`CORCCACBS`) | 3.99% | 9.40% | ×2.36 |
| US unemployment rate (`UNRATE`) | 4.62% | 9.61% | +4.99 pp |

$$
\beta=\frac{\ln(9.40\%/3.99\%)}{9.61-4.62}=\frac{0.857}{4.99}\approx 0.17
$$

The model uses **0.17**. Quarterly, charge-offs peaked at 10.54% in Q4 2009. Data downloaded from FRED in December 2026.

The elasticity is the change in the *log* default rate per percentage point of unemployment. In other words, each extra point of unemployment multiplies default rates by $e^{0.17}\approx 1.19$, about +19%. Five points compound to $1.19^5\approx 2.3$, close to the observed ×2.36 rise. A scenario's PD multiplier is $e^{0.17\,(UR_{scenario}-3.9)}$, where 3.9% is unemployment at the reporting date. For example, the downside gives $e^{0.17\times 3.6}\approx 1.84$.

**Caveats.**
- **Recession-specific:** a regression of log charge-offs on unemployment over all quarters from 1990 to 2019 gives a much lower slope, about 0.09. Charge-offs fell back to 4% by 2012 while unemployment was still 8%, helped by tighter lending and the 2009 CARD Act. So 0.17 measures how losses respond going *into* a recession, which is what a downside scenario needs, and sits at the high end of plausible values.
- **Two points only:** the estimate uses two endpoints, not a regression, and it ignores the lag between unemployment and defaults.
- **Not Lending Club's own data:** 2008–10 card charge-offs also reflect banks tightening lending, and card borrowers differ from Lending Club borrowers.
- **Assumption, not estimate:** 0.17 is a judgement-based input, set in `MACRO_BETA_BENCHMARK` in `src/config.py`.

| Scenario | Unemployment | Weight | PD multiplier (first 24 months) | LGD add-on |
|---|---|---|---|---|
| Upside | 3.5 % | 25 % | 0.93 | – |
| Base | 4.0 % | 50 % | 1.02 | – |
| Downside | 7.5 % | 25 % | 1.84 | +5 pp |

The multiplier is relative to unemployment at the reporting date (3.9%). After 24 months, hazards revert to the through-the-cycle curve.

## 6. IFRS 9 staging and ECL

$$
ECL_i=\sum_{t=1}^{T_i} S_i(t-1)\,h^D_i(t)\;\cdot\;EAD_i(t)\;\cdot\;LGD_i\;\cdot\;(1+r_i/12)^{-(t-0.5)}
$$

- **Discount rate:** the loan's contract rate stands in for the effective interest rate (EIR).
- **Survival** includes prepayment.
- **EAD(t)** is the scheduled balance × the EAD factor, capped at the current balance.

**Staging rules:**
- **Stage 3:** 31–120 days past due or in default. PD = 100%, so ECL = balance × LGD.
- **Stage 2:** in grace period or 16–30 days past due (days-past-due backstop), **or** a significant increase in credit risk (SICR). SICR means the remaining-life PD, rescored with the borrower's *refreshed* FICO, is at least 2× the PD expected at origination for the same window **and** at least 5 pp higher.
- **Stage 1:** all other loans, with 12-month ECL.

**Delinquency floor:** the scorecard uses application data only, so loans that are already behind get a lifetime-PD floor: 25% in grace, 50% at 16–30 days past due. This is an expert-judgement assumption.

**Open book at March 2019:** 907,492 loans, **$9.51 bn** outstanding.

| Stage | Loans | Exposure | ECL | Coverage |
|---|---|---|---|---|
| 1 | 870,984 | $9.10 bn | $565 mn | 6.2 % |
| 2 | 15,073 | $0.16 bn | $45 mn | 27.5 % |
| 3 | 21,435 | $0.24 bn | $221 mn | 90.5 % |
| **Total** | **907,492** | **$9.51 bn** | **$831 mn** | **8.7 %** |

Stage 2 is made up of 12,623 loans moved in by the days-past-due backstop and 2,951 by the PD-based SICR test (some loans meet both).

![ECL by stage](outputs/figures/ecl_by_stage.png)

| Scenario | ECL | Coverage |
|---|---|---|
| Upside | $699 mn | 7.3 % |
| Base | $736 mn | 7.7 % |
| Downside | $1,154 mn | 12.1 % |
| **Probability-weighted** | **$831 mn** | **8.7 %** |

![Scenarios](outputs/figures/ecl_scenarios.png)

Weighting the scenarios adds about 13% over the base case alone. The gap exists because losses respond non-linearly to the downside, which is why IFRS 9 requires multiple scenarios.

![ECL by grade](outputs/figures/ecl_by_grade.png)

Coverage rises steadily from 4.0% for grade A to 18.7% for grade G.

## Checks built into the pipeline

- Every scorecard coefficient has the expected sign; unexpected-sign variables are dropped.
- The out-of-time score distribution is stable (PSI 0.013).
- Loan-level hazard calibration reproduces the scorecard PD36 to within 5×10⁻⁶.
- 12-month ECL ≤ lifetime ECL for every loan, in every scenario (asserted in code).
- Scenario weights sum to 1, and ECL is ordered Upside < Base < Downside.

## Limitations and next steps

1. **Snapshot data:** month of default and prepayment are inferred from the last payment date, and there is no monthly roll-rate history. With monthly performance data, the delinquency floors could be replaced by an estimated transition matrix.
2. **Macro elasticity:** it comes from an external benchmark because the sample has no recession. A natural extension is to estimate it on a lender or dataset that spans 2008–2010.
3. **Out-of-time test of ECL:** the PD model is validated out of time, but ECL itself is not backtested. One approach: rebuild the portfolio as of an earlier date (for example March 2016) and compare its predicted 12-month losses with what actually happened.
4. **Refreshed FICO for SICR:** the scorecard was trained on origination FICO, so rescoring with refreshed FICO is an approximation.
5. **EIR:** the contract rate stands in for the EIR; origination fees are ignored.
6. **Model choice:** a gradient-boosting challenger model with SHAP explanations could be compared against the scorecard.
