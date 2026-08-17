# How This Project Works

A step-by-step technical companion to `Telco_Churn_Prediction.ipynb`. Every technique
below is explained mechanically first (with a small worked example you can follow by
hand), then grounded with the actual numbers your notebook produced, so you can defend
any of it in an interview without reciting a memorized definition.

---

## Pipeline overview

```mermaid
flowchart LR
    A["Raw CSV\n7,043 rows x 21 cols"] --> B["Clean\nTotalCharges blanks -> 0"]
    B --> C["Encode\nbinary -> 0/1\nmulti-cat -> one-hot"]
    C --> D["Scale\ntenure, MonthlyCharges,\nTotalCharges -> z-scores"]
    D --> E["Mahalanobis\noutlier flagging"]
    D --> F["PCA\n30 -> 9 dims (80% var)"]
    D --> G["Train / test split\n75% / 25%, stratified"]
    G --> H["5-fold CV +\nRandomizedSearchCV\nper model"]
    H --> I["4 tuned models\nLR, RF, KNN, XGBoost"]
    F --> J["PCA + tuned KNN\n5th comparison row"]
    I --> K["Metrics + SHAP\n+ confusion matrices"]
    J --> K
    D --> L["Kaplan-Meier +\nCox Proportional Hazards"]
```

Two branches leave the same cleaned, scaled table: a **classification** branch (Sections
5–8 of the notebook) that predicts *whether* a customer churns, and a **survival**
branch (Section 9) that models *when*.

---

## 1. Preprocessing

**Missing values.** `TotalCharges` loads as text because 11 rows are blank strings —
those are customers with `tenure == 0` (brand new, no bill yet). Converting to numeric
turns the blanks into `NaN`, which are then filled with `0` — the correct value, not a
guess, since a customer with zero tenure genuinely has zero total charges.

**Encoding.**
- Binary columns (`gender`, `Partner`, `PaperlessBilling`, ...) become `0`/`1`.
- Multi-category columns (`Contract`, `PaymentMethod`, `InternetService`, ...) become
  one-hot columns via `pd.get_dummies(..., drop_first=True)`. `drop_first` avoids the
  **dummy variable trap**: if you kept all 3 `Contract` columns, the third is always
  fully determined by the other two (`Contract_Two_year = 1 - Contract_Month-to-month -
  Contract_One_year`), which makes the encoded features perfectly collinear.

**Scaling.** `tenure`, `MonthlyCharges`, `TotalCharges` are the only columns with a
real numeric scale (0–72, $18–$118, $0–$8,684). Everything else is already 0/1.
`StandardScaler` converts each to `z = (x - mean) / std`, so a customer with
`tenure=1` month sits at roughly `z ≈ -1.28` (see the SHAP example below — that's a
real number from your notebook). Distance- and gradient-based models (KNN, Logistic
Regression, PCA) need this: without it, `TotalCharges` (range ~8,684) would dominate
`SeniorCitizen` (range 1) purely because of units, not actual importance.

---

## 2. Mahalanobis distance (outlier detection)

**The problem with a plain z-score.** A z-score flags a point as unusual by asking "how
many standard deviations from the mean is this, on *one* variable?" That breaks down
with several correlated variables — a customer with high `tenure` **and** high
`TotalCharges` isn't unusual (that's expected — long-tenure customers accumulate
charges), but a plain per-column z-score check would flag both as individually extreme
and miss that *together* they're perfectly normal.

**The fix.** Mahalanobis distance measures distance from the centroid **through the
lens of the covariance matrix**, so it automatically discounts the direction where
variables are expected to move together, and stays sensitive to the direction where
they aren't.

```
D²(x) = (x - μ)ᵀ Σ⁻¹ (x - μ)
```

- `x - μ`: how far the point is from the centroid, per feature.
- `Σ⁻¹` (inverse covariance matrix): stretches distances along low-variance /
  weakly-correlated directions and shrinks them along high-variance / correlated
  directions.
- If `Σ` were the identity matrix (all features independent, unit variance), this
  formula collapses to ordinary Euclidean distance — Mahalanobis is a generalization,
  not a different idea.

**Worked example.** Two features, tenure (z) and TotalCharges (z), correlation 0.8:

```
Σ = [[1.0, 0.8],
     [0.8, 1.0]]

Σ⁻¹ = 1/(1-0.8²) * [[1.0, -0.8],
                     [-0.8, 1.0]]
    = [[2.78, -2.22],
       [-2.22, 2.78]]
```

Point A: `tenure_z = 2, TotalCharges_z = 2` (both high — expected combination):
```
D² = [2 2] · Σ⁻¹ · [2 2]ᵀ = 2.78(4) + 2.78(4) - 2(2.22)(4) = 22.24 - 17.76 = 4.48
```

Point B: `tenure_z = 2, TotalCharges_z = -2` (long tenure, almost no spend — an
unusual combination):
```
D² = 2.78(4) + 2.78(4) - 2(-2.22)(-4) ... = 22.24 + 17.76 = 40.0
```

Same distance from the mean on each axis individually, but Point B's `D²` is **~9x**
larger, because it moves *against* the correlation structure instead of with it. That's
the entire mechanism.

**In your notebook:** 3 features (tenure, MonthlyCharges, TotalCharges), threshold set
at the 97.5th percentile of a chi-square distribution with 3 degrees of freedom
(`χ²(0.975, df=3) = 9.35`) — the chi-square distribution is what `D²` follows under
multivariate normality, which is why it's the right threshold to compare against, not
an arbitrary cutoff. **218 of 7,043 customers (3.10%)** exceeded it.

---

## 3. PCA (Principal Component Analysis)

**The idea.** Find the direction in feature space along which the data varies the
*most*, call that PC1. Find the next direction — orthogonal to PC1 — with the most
*remaining* variance, call that PC2. Repeat. Each PC is a weighted combination of the
original features (a "linear combination"), and by construction they're uncorrelated
with each other.

**Mechanically:** compute the covariance matrix of the (scaled) features, then find its
eigenvectors and eigenvalues. Each eigenvector is a principal component's direction;
its eigenvalue is how much variance lies along it. Sort by eigenvalue, descending —
that ordering *is* PC1, PC2, PC3, ...

**Worked example.** Two correlated features, `x` and `y`, roughly following `y ≈ x`:

```
points: (1,1), (2,2.2), (3,2.8), (4,4.1), (5,4.9)
```

These lie almost on a diagonal line. The direction along the line (roughly
`[0.71, 0.71]`, a 45° vector) captures nearly all the spread; the direction
perpendicular to it (`[-0.71, 0.71]`) captures almost none. PCA finds exactly that: PC1
≈ the 45° diagonal, PC2 ≈ the small leftover wobble around it. If you kept only PC1, you'd
reconstruct these 5 points almost exactly from a single number each, instead of two.

**In your notebook:** 30 encoded features compress to **9 components while retaining
80% of the variance** — meaning most of the 30 one-hot columns are redundant with each
other (e.g., `InternetService_No`, `OnlineSecurity_No internet service`,
`TechSupport_No internet service`, etc. all fire together for the same customers,
since "no internet" implies "no internet-dependent add-ons"). Section 7.5 then tests
whether that compression is *useful*, not just mathematically valid — see the
cross-validation section below for why that distinction matters.

---

## 4. Cross-validation & hyperparameter search

**Why a single train/test split isn't enough.** One split gives one number. Get a
slightly "easy" test set by chance, and your reported ROC-AUC is inflated; get a hard
one, and it's deflated. You can't tell which happened from one number alone.

**K-fold cross-validation.** Split the training data into `k` equal chunks ("folds").
Train on `k-1` of them, validate on the held-out one; repeat `k` times so every fold
gets a turn as the validation set; average the `k` scores. **Stratified** k-fold keeps
the class balance (26.5% churn) consistent in every fold — with plain random folds, a
fold could end up with 15% or 35% churn by chance, especially with an imbalanced target.

```
Training data (5,282 rows) split into 5 folds of ~1,056 each:

Fold 1: [ VAL ][ train ][ train ][ train ][ train ]  -> score₁
Fold 2: [ train ][ VAL ][ train ][ train ][ train ]  -> score₂
Fold 3: [ train ][ train ][ VAL ][ train ][ train ]  -> score₃
Fold 4: [ train ][ train ][ train ][ VAL ][ train ]  -> score₄
Fold 5: [ train ][ train ][ train ][ train ][ VAL ]  -> score₅

CV score = mean(score₁..score₅), CV std = how much they disagree
```

**RandomizedSearchCV** wraps this: instead of hand-picking `max_depth=8`, you give it a
*distribution* per hyperparameter (e.g. `max_depth ∈ {3,4,5,6,8,None}`), it draws `n`
random combinations, runs full 5-fold CV for each, and keeps whichever combination had
the best average CV score. It's "random" instead of an exhaustive grid purely for
speed — with several hyperparameters, testing every combination explodes combinatorially,
while random sampling gets close to the best region with far fewer fits.

**In your notebook:** this is exactly what caught a wrong conclusion. Random Forest with
default hyperparameters got 48.0% recall; once `class_weight="balanced"` was included in
the search space, the tuned version got **80.9%** — a completely different model
quality, found only because the search space was wide enough to include it. The 5-fold
CV stability check (Section 7.0) then re-confirmed the *chosen* configuration wasn't
a fluke: XGBoost's fold scores were `[0.865, 0.867, 0.823, 0.839, 0.840]` — a spread of
about 0.04, small enough that no single fold is doing the work.

---

## 5. Logistic Regression

**The mechanism.** A linear model — `z = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ` — pushed
through the **sigmoid function** to squash it into a 0–1 probability:

```
P(churn) = 1 / (1 + e^(-z))
```

Each `βᵢ` is the change in the **log-odds** of churning per one-unit increase in
feature `i` (holding everything else fixed). `exp(βᵢ)` converts that into an **odds
ratio** — how much the odds of churning multiply by.

**Worked example** using your model's actual top coefficient, `InternetService_Fiber
optic = 2.737`:
```
exp(2.737) ≈ 15.4
```
A fiber-optic customer has roughly **15x the odds** of churning versus a non-fiber
customer, holding every other feature constant. (This looks larger than the Cox
model's fiber hazard ratio of 1.60 — that's expected: this coefficient is on a *heavily
regularized* logistic model with `C=73.9` fit on 30 correlated one-hot columns, so it's
partly absorbing correlated effects other coefficients would otherwise carry. It's
still directionally consistent with every other view of the data in the notebook: fiber
increases churn risk.)

**Full mechanics on a tiny example.** Say `β₀ = -1`, `β_tenure_z = -1.5` (standardized),
and a customer has `tenure_z = -1` (short tenure):
```
z = -1 + (-1.5)(-1) = -1 + 1.5 = 0.5
P(churn) = 1 / (1 + e^-0.5) = 1 / (1 + 0.607) = 0.623
```
That customer is predicted 62.3% likely to churn — short tenure pushed the log-odds up.

---

## 6. Random Forest

**Building block: a decision tree.** A tree asks a sequence of yes/no questions
(`Contract == Month-to-month?`, `tenure < 12?`) that split the data into
increasingly pure groups (mostly-churn or mostly-retained). Each split is chosen to
maximize purity gain, typically via **Gini impurity**:

```
Gini = 1 - Σ (pᵢ)²
```
where `pᵢ` is the fraction of each class in a node. A node that's 100% one class has
Gini = 0 (perfectly pure); a 50/50 node has Gini = 0.5 (maximally impure for 2 classes).
The tree picks the split (feature + threshold) that reduces Gini the most.

**Worked example.** A node has 10 customers: 7 churned, 3 didn't (`Gini = 1 - (0.7² +
0.3²) = 0.42`). Splitting on `Contract == Month-to-month` sends 8 month-to-month
customers (6 churned, 2 didn't → `Gini = 0.375`) one way and 2 contract customers
(1 churned, 1 didn't → `Gini = 0.5`) the other. Weighted Gini after split:
`(8/10)(0.375) + (2/10)(0.5) = 0.4` — an improvement from 0.42, so this split is kept
(and compared against every other candidate split before being chosen).

**Random Forest = many such trees, decorrelated on purpose.** Two tricks:
1. **Bagging** — each tree trains on a random *bootstrap sample* (same size, drawn
   with replacement) of the training rows, so no two trees see identical data.
2. **Feature subsampling** — at each split, the tree only considers a random subset of
   features, not all 30. This stops one dominant feature (e.g. `tenure`) from
   appearing at the top of every tree, which would make the trees too similar to each
   other to average out each other's errors.

Final prediction = majority vote (classification) across all trees — errors that are
uncorrelated across trees cancel out on average; errors that every tree makes
(genuine signal) don't.

**In your notebook:** tuned to 306 trees, `max_depth=8`, `min_samples_leaf=9`,
`class_weight="balanced"`. Top feature importances (how much total Gini reduction each
feature was responsible for, averaged across all 306 trees): `tenure` (0.188),
`Contract_Two year` (0.126), `TotalCharges` (0.120), `InternetService_Fiber optic`
(0.087) — the same features the Cox model and SHAP independently point to.

---

## 7. K-Nearest Neighbors (KNN)

**The mechanism.** No training in the usual sense — KNN just memorizes the training
data. To predict a new point, find the `k` closest training points (by Euclidean
distance, on the scaled features) and take a majority vote (or, with
`weights="distance"`, a vote weighted by `1/distance` so closer neighbors count more).

**Worked example.** `k=3`, predicting for a new customer at `(tenure_z, charges_z) =
(0, 0)`. Three nearest training points: `(0.1, -0.1, churn=No)`, `(-0.2, 0.3,
churn=Yes)`, `(0.05, 0.05, churn=No)`. Majority vote: 2 "No" vs 1 "Yes" → predict "No",
with predicted probability ≈ 2/3 = 0.67 for retention.

**Why scaling matters here specifically.** Distance is computed as
`√(Σ(xᵢ - yᵢ)²)` across *all* features equally. Without scaling, `TotalCharges`
(spanning thousands) would swamp `SeniorCitizen` (spanning 0–1) in the distance
calculation regardless of which one actually matters — every neighbor search would
effectively become "find the customer with the closest TotalCharges" and ignore
everything else.

**Why it's the model most hurt by extra dimensions.** In 30-dimensional space, the
*ratio* between the nearest and farthest neighbor's distance shrinks toward 1 as
dimensions increase — loosely, everything starts looking equidistant, because there
are so many directions to be "a little bit far" in that the total distance
concentrates. That's why Section 7.5 specifically tests KNN (not the tree models) on
the 9-component PCA projection: it's the model with a real theoretical reason to
benefit from fewer dimensions. It came out roughly a wash on ROC-AUC (0.838 → 0.835)
and slightly worse on recall — mild empirical evidence, not a strong effect, for this
dataset's actual dimensionality.

**In your notebook:** tuned to `n_neighbors=28, weights="uniform"` — a large
neighborhood, which smooths out noise at the cost of missing sharper, more local
patterns.

---

## 8. XGBoost (gradient-boosted trees)

**Different philosophy from Random Forest.** Random Forest builds many independent
trees and averages them (parallel, error-cancelling). Gradient boosting builds trees
**sequentially**, where each new tree's job is specifically to correct the *errors* of
everything built so far.

**Mechanically, one round:**
1. Current model predicts probabilities for every training row.
2. Compute the **residual** (roughly, `actual - predicted`, more precisely the
   gradient of the loss function with respect to the prediction — hence "gradient"
   boosting) for every row.
3. Fit a new, small tree to predict *those residuals*, not the original labels.
4. Add that tree's predictions to the running total, scaled down by the
   **learning rate** (a small step, not a full correction, so no single tree
   overcorrects and the ensemble stays stable).
5. Repeat for `n_estimators` rounds.

**Worked example**, learning rate 0.1, 3 rounds, one customer whose true label is
churn (`y=1`):
```
Round 0: model predicts P=0.50 (uninformed baseline)   residual = 1 - 0.50 = 0.50
Round 1: new tree predicts +0.50 for this customer's residual pattern
         model output += 0.1 * 0.50  ->  P ≈ 0.55       residual = 1 - 0.55 = 0.45
Round 2: new tree predicts +0.45 for the (still positive) residual
         model output += 0.1 * 0.45  ->  P ≈ 0.595       residual = 1 - 0.595 = 0.405
Round 3: same pattern, P keeps climbing toward 1 in small, damped steps
```
Each tree is weak on its own (shallow, `max_depth=3` in your tuned model) — the power
comes from many weak trees, each fixing a small piece of what's still wrong.

**`scale_pos_weight`.** Multiplies the gradient/loss contribution of every churn
(minority-class) row by `(count of No) / (count of Yes)` ≈ 2.77 in your training set —
so the model is penalized ~2.77x harder for missing a churner than for a false alarm,
directly counteracting the 73.5%/26.5% class imbalance instead of treating both
classes as equally likely.

**In your notebook:** tuned to `n_estimators=121, max_depth=3, learning_rate=0.082,
subsample=0.6, colsample_bytree=0.6` — many shallow, fast trees, each seeing only 60%
of rows and 60% of features per round (both intentional randomness, same
decorrelation idea as Random Forest's bagging, layered on top of the sequential
boosting).

---

## 9. SHAP (SHapley Additive exPlanations)

**The problem it solves.** Gain-based feature importance (what Random Forest and
XGBoost's `.feature_importances_` give you) is a single *global* number per feature —
it can't tell you whether a feature pushed *one specific customer's* prediction up or
down, only that it was "useful" on average across the whole tree.

**The idea, from cooperative game theory.** Treat each feature as a "player"
contributing to a "payout" (the model's prediction for one customer). A Shapley value
answers: *averaged over every possible order you could reveal the features to the
model, how much did adding this particular feature change the prediction?* This
guarantees the contributions add up exactly:
```
prediction = base_value + Σ(SHAP value of each feature)
```
where `base_value` is the model's average output across all customers (what it would
predict with zero feature information).

**Worked example, real customer from your test set (index 786):**
```
Base value (average predicted log-odds across all customers): 0.037
Predicted churn probability for this customer:                 0.958

Top contributions:
  tenure = 1 month (z = -1.28)              ->  +0.900  (biggest single push toward churn)
  TotalCharges = $95.10 (z = -0.96)          ->  +0.331
  InternetService = Fiber optic              ->  +0.284
  Contract != Two year                       ->  +0.255
  PaymentMethod = Electronic check           ->  +0.193
  PaperlessBilling = Yes                     ->  +0.155
  Contract != One year                       ->  +0.138
  StreamingTV = Yes                          ->  +0.120
```
Sum these on top of the base value and (after converting log-odds back through the
sigmoid) you land at the model's actual 0.958 output. That's the whole mechanism: every
number is a real, individually-meaningful contribution, not a black box.

**Why this specific customer is instructive to know cold:** a brand-new customer
(1 month in), already spending near the top of the fiber/electronic-check/paperless
combination that the rest of the notebook independently flags as high-risk. If asked
"walk me through why the model thinks this customer will churn," this is the answer,
feature by feature, with real numbers.

**Beeswarm plot (global view).** Same SHAP values, but for every test customer at
once: one dot per customer per feature, x-position = SHAP value (push toward/away from
churn), color = that customer's actual feature value (red = high, blue = low). A
feature where red dots cluster right and blue dots cluster left (like `tenure`, in
reverse — low tenure pushes right) has a clean, consistent effect; a feature with mixed
colors on both sides has a more conditional, interaction-dependent effect.

---

## 10. Evaluation metrics, from a confusion matrix

Every metric in Section 8 is built from four counts, using your actual tuned Logistic
Regression as the running example (test set: 1,761 customers, 467 actually churned):

```
                    Predicted: No churn   Predicted: Churn
Actual: No churn         TN = 1,159            FP = 135
Actual: Churn            FN = 209               TP = 258
```

```
Accuracy  = (TP + TN) / total       = (258 + 1159) / 1761        = 0.805
Precision = TP / (TP + FP)          = 258 / (258 + 135)          = 0.656
Recall    = TP / (TP + FN)          = 258 / (258 + 209)          = 0.552
F1        = 2 * P * R / (P + R)     = 2(.656)(.552) / (.656+.552) = 0.600
```

**Precision** answers "of the customers we flagged, how many really churn?" — the cost
of a **false positive** (wasted retention offer). **Recall** answers "of the customers
who really churn, how many did we catch?" — the cost of a **false negative** (lost
customer, no intervention). They trade off against each other because pushing the
decision threshold to flag more people always catches more true churners *and* more
false alarms simultaneously.

**ROC-AUC** is different in kind: instead of one threshold, it asks "across *every*
possible threshold, how well does the model rank actual churners above actual
non-churners?" Concretely: **the probability that a randomly chosen churner gets a
higher predicted score than a randomly chosen non-churner.** A value of 0.848
(XGBoost, your best) means: pick one random churner and one random non-churner from the
test set, and the model ranks the churner as riskier 84.8% of the time. This is why
model *choice* in Section 8 came down to recall/precision, not ROC-AUC — every tuned
model was within 0.013 of the others on ranking ability, so ranking wasn't the
deciding factor.

---

## 11. Kaplan-Meier survival curve

**The problem classification can't answer.** "Will this customer churn?" is a snapshot.
"How long do customers typically last, and does that differ by contract type?" needs a
different tool, because of **censoring**: for every customer still subscribed at the
end of the data collection window, you know they survived *at least* that long — not
whether or when they'll eventually churn. Simply dropping those rows (or treating them
as "never churns") would bias the analysis; Kaplan-Meier handles them correctly instead.

**The mechanism — the product-limit estimator.** At every month `t` where at least one
churn event happens, compute the fraction of *still-at-risk* customers who survived
that month, then multiply all those fractions together:

```
S(t) = Π (1 - dᵢ/nᵢ)   for all event times tᵢ ≤ t
```
where `nᵢ` = number of customers still at risk (not yet churned or censored) just
before time `tᵢ`, and `dᵢ` = number who churn exactly at `tᵢ`.

**Worked example**, 10 customers, tracked over 5 months (`+` = still subscribed at data
cutoff, i.e. censored):
```
Month:        1    2    3    4    5
At risk (n):  10   9    7    5    3
Churned (d):  1    2    1    0    1
Survival factor this month: 9/10  7/9   6/7   5/5   2/3
```
```
S(1) = 9/10                        = 0.900
S(2) = 0.900 * 7/9                 = 0.700
S(3) = 0.700 * 6/7                 = 0.600
S(4) = 0.600 * 5/5                 = 0.600   (no events -> no drop)
S(5) = 0.600 * 2/3                 = 0.400
```
The curve only drops at event times, stays flat between them, and censored customers
still count toward `n` (the denominator) at every step up through their last observed
month — they just never generate a `d`.

**Why your notebook's median survival time printed `inf`:** the median survival time is
defined as the first `t` where `S(t) ≤ 0.5`. Your overall churn rate is 26.5% — the
survival curve, across the full observed range, never actually drops below 50%, so
there's no `t` where the definition is satisfied. That's not a bug; it's the correct,
literal answer: **fewer than half of all customers ever churn in this dataset**, so
"time until half are gone" doesn't exist within the observed window.

**Comparing groups — the log-rank test.** Asks: if contract type had *no* real effect
on survival, how likely is it to see curves this different just by chance? It compares,
at every event time, the *observed* number of events in each group against the number
*expected* if the groups had identical hazard, and accumulates the discrepancy into a
chi-square statistic. **In your notebook:** comparing month-to-month vs. one-year vs.
two-year contracts gave `p ≈ 0.00e+00` — the discrepancy is so large relative to chance
that the p-value underflows to zero in floating point. Contract type's effect on
survival is not a statistical coin flip.

---

## 12. Cox Proportional Hazards model

**What it adds over Kaplan-Meier.** KM answers "does survival differ by contract type"
one variable at a time. Cox answers "how much does *each* factor change churn risk,
holding every other factor fixed simultaneously" — the survival-analysis equivalent of
moving from a single-variable comparison to a full regression.

**The hazard function.** `h(t)` = the instantaneous risk of churning at time `t`,
*given* the customer has survived up to `t`. Cox models it as:

```
h(t | x) = h₀(t) * exp(β₁x₁ + β₂x₂ + ... + βₙxₙ)
```

`h₀(t)` (the "baseline hazard") is left completely unspecified and unestimated — this
is what makes it "semi-parametric." Cox only estimates the `β` coefficients, by finding
whichever values make it most likely that, at each observed churn event, the customer
who actually churned had a higher hazard score than everyone else still at risk at that
moment (the "partial likelihood"). The **proportional hazards assumption** is that the
`exp(βx)` multiplier is constant over time — a two-year-contract customer's *relative*
safety versus a month-to-month customer doesn't change whether you're looking at month
3 or month 30.

**Reading a coefficient**, using your actual fitted values:
```
Contract_Two year:            coef = -1.05,  exp(coef) = 0.35
InternetService_Fiber optic:  coef =  0.47,  exp(coef) = 1.60
```
- `exp(coef) = 0.35` for a two-year contract: this customer's instantaneous churn
  hazard is **35% of** a month-to-month customer's, at every point in time, holding
  every other feature fixed — a 65% risk *reduction*.
- `exp(coef) = 1.60` for fiber internet: **60% higher** instantaneous hazard than a
  non-fiber customer, all else equal.

**Worked example**, combining two customers, both otherwise identical:
```
Customer A: month-to-month, no fiber   -> hazard multiplier = exp(0) = 1.0   (reference)
Customer B: two-year contract, fiber   -> hazard multiplier = exp(-1.05 + 0.47)
                                        = exp(-0.58) = 0.56
```
Customer B's instantaneous churn risk is 56% of Customer A's — the contract protection
(0.35x) and the fiber risk (1.60x) combine multiplicatively (because they're both
inside the same `exp(...)`), not additively.

**Model fit — concordance.** Your Cox model scored **concordance = 0.90**: analogous to
ROC-AUC for survival data — the probability that, given two randomly chosen customers,
the one predicted higher-risk actually churned first (or is still at risk longer for
the lower-risk one). 0.90 is a strong fit, well above the 0.5 "random guess" floor and
above the classification models' ROC-AUC (~0.84–0.85) — likely because the Cox model
gets to use the *exact time* of churn as signal, not just the yes/no outcome.

---

## Quick reference: which technique answers which question

| Question | Technique | Section |
|---|---|---|
| Is this customer unusual compared to the rest? | Mahalanobis distance | 5 |
| Can we compress the feature space without losing much? | PCA | 6 |
| Will this customer churn (yes/no)? | Logistic Regression / RF / KNN / XGBoost | 7 |
| Are we confident these model scores aren't a lucky split? | Cross-validation | 7.0 |
| Why did the model predict what it predicted, for *this* customer? | SHAP | 7.4 |
| How good is the model at ranking risk vs. making a hard call? | ROC-AUC vs. Precision/Recall | 8 |
| How long do customers typically stay before churning? | Kaplan-Meier | 9 |
| How much does each factor change churn *risk*, controlling for the rest? | Cox Proportional Hazards | 9 |
