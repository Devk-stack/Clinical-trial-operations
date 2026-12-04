# The machine-learning part, in plain English

> **All data here is simulated.** Site characteristics were linked to enrollment inside the simulator, so the model demonstrates the *method*.

## Question
Before a site has enrolled anyone, can we tell which sites will underperform, so the study team can add support or pick better sites?

## Target and inputs
**Underperformer** = enrolls less than half the target rate (1 patient per site-month) over its active months. **Inputs known at activation:** patient pool, principal investigator's prior trials, number of coordinators, activation delay vs plan.

## Model
**Logistic regression** (transparent: each input gets a weight) and **random forest** (many voting decision trees). We keep the simpler model if it is as accurate.

## How we test honestly
**5-fold cross-validation** with **AUC**; no site is scored by a model that trained on it.

## Enrollment forecast (not ML)
A transparent calculation: recent monthly enrollment (last 3 months) projected forward to the target, then three what-if scenarios. We avoid a black box where a simple rate is clearer to executives.

## Interview Q&A
**Why not predict enrollment counts?** Counts per site are noisy (small numbers); classifying underperformance is a more stable question.
**Why activation-time features only?** Using outcomes to predict outcomes is leakage.
**Limits?** Simulated; 60 sites is small; real selection needs historical feasibility data.
