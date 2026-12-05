# Clinical trial operations: is enrollment on track, and what closes the gap?

> **[Open the live dashboard](https://devk-stack.github.io/Clinical-trial-operations/dashboard.html)** · [Excel models](excel/) · [Charts](charts/)

![Key chart](charts/01_enrollment_vs_plan.png)

> **Simulated data:** all figures in this project are generated for demonstration and clearly do not describe a real organization.

## The answer
**Enrollment is 509 of 900 (57%) at month 14, 191 patients behind plan. On the current path completion lands at month 21 versus 18 planned; the best scenario (12 new sites plus rescuing underperformers) recovers only about 1.1 months, so the timeline or target needs to be reset with the sponsor.**

## Charts

![01 enrollment vs plan](charts/01_enrollment_vs_plan.png)

![02 site performance](charts/02_site_performance.png)

![03 scenarios](charts/03_scenarios.png)

![04 site risk drivers](charts/04_site_risk_drivers.png)

_Interactive dashboard: download `dashboard.html` and open it in any browser (GitHub shows HTML files as code, not as a page)._

## What we found
1. **17 of 60 sites** enroll below half the target rate of 1 patient per active month.
2. **Recent pace:** 55 patients per month over the last three months.
3. **Site risk is predictable at activation:** cross-validated AUC 0.85 (Logistic regression); the 15 highest-risk sites contain 59% of the underperformers.
4. **Retention:** 12% of enrolled patients dropped out.

## What we recommend
- Reset the timeline with the sponsor now, and add sites plus a rescue plan in parallel to limit the slip.
- Use the site-risk score in feasibility to choose better sites.

> **[Open the live dashboard](https://devk-stack.github.io/Clinical-trial-operations/dashboard.html)** · [Excel models](excel/) · [Charts](charts/)

![Key chart](charts/01_enrollment_vs_plan.png)
- Review recruitment support weekly until the gap to plan closes.

> **Data note:** Simulated. Site traits were linked to enrollment in the generator, so the model shows the method, not real drivers. Scenario projections are month-by-month rate arithmetic with stated assumptions: 12 new sites at the average rate after a 3-month activation, and underperformers closing half their gap to target after 2 months.

## How we got there
1. Generate a reproducible simulated trial (`generate_data.py`).
2. Compute site metrics, cumulative enrollment and dropout with SQL (DuckDB).
3. Project completion under three transparent scenarios.
4. Predict site underperformance from activation-time features with 5-fold CV (see `ML_EXPLAINED.md`).

**Data:** SIMULATED trial data: 60 sites, 635 site-months, 1,300+ screened patients (generate_data.py, seed 11)

## What is in this folder
| File | Purpose |
|---|---|
| `generate_data.py` | Builds the simulated data |
| `analysis.py` | Pipeline |
| `queries.sql` | SQL |
| `ML_EXPLAINED.md` | Plain-English guide + interview Q&A |
| `dashboard.html` | Interactive dashboard |
| `charts/` | Four charts |
| `excel/` | Formula dashboard + native PivotTables |
| `data/` | Inputs and outputs |

## Reproduce
```bash
pip install pandas numpy scikit-learn matplotlib plotly xlsxwriter duckdb
python generate_data.py && python analysis.py
```
