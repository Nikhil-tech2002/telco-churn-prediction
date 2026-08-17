# Interview Question Threads

A rehearsal script, not a glossary. Each thread starts with the question an interviewer
is actually likely to open with, and branches the way a real conversation branches — the
answer you give determines what they ask next. `>` marks a follow-up nested one level
deeper into the same line of questioning. Answers are written in first person, ready to
say out loud, and are honest about the project's real limitations (see Thread 11) rather
than pretending they don't exist — an interviewer who pokes at a weak spot and gets a
straight answer trusts the rest of what you say more, not less.

---

## Thread 1 — The opener

**Q: Walk me through this project.**
A: It's a churn prediction project on the IBM Telco dataset — 7,043 customers, 21
features. I did three things with it: built and properly tuned four classifiers to
predict *whether* a customer churns, ran a Kaplan-Meier and Cox survival analysis to
model *when* and *why* they churn over time, and used SHAP to explain individual
predictions rather than stopping at aggregate feature importance. The most interesting
result wasn't a number — it was catching my own wrong conclusion: Random Forest looked
weak on recall (48%) with default hyperparameters, and a proper 5-fold cross-validated
search revealed that was just a missing `class_weight` setting, not a real limitation —
tuned, it hit 81% recall, tied with XGBoost.

> **Follow-up: What was the hardest part?**
> A: Getting the evaluation honest. It's easy to report a single train/test split and
> call it done — the hard part was making sure the numbers I reported would survive
> someone asking "are you sure that's not just a lucky split," which is why I added a
> 5-fold cross-validated stability check on top of the hyperparameter search, not just
> the search itself.
>
> > **Deeper: How do you know your stability check itself wasn't lucky?**
> > A: I can't get infinite certainty from one dataset, but I can bound it: the fold
> > scores for XGBoost were `[0.865, 0.867, 0.823, 0.839, 0.840]` — a spread of about
> > 0.044 across 5 different validation sets. If the folds had disagreed by 0.15+ I'd
> > trust the headline number a lot less. A tight spread across folds is the best
> > evidence available short of a genuinely new dataset.

**Q: Why churn prediction specifically?**
A: It's a problem with a direct, quantifiable business cost — acquiring a customer is
well-documented to cost more than retaining one — and it has a genuinely interesting
property most classification demos don't: the label is a *snapshot* of something that's
actually a *process over time*, which is what justified adding survival analysis instead
of stopping at a yes/no classifier.

> **Follow-up: Isn't this a very common dataset — doesn't that hurt the project?**
> A: Yes, and I won't pretend otherwise — it's one of the most reused datasets in
> DS/ML portfolios. I picked it anyway because the goal was depth of technique, not
> dataset novelty: proper cross-validation, SHAP, and survival analysis are not things
> most people bother adding to this dataset, even though everyone's seen the EDA a
> hundred times. If I were doing this again for a specific employer, I'd rather use
> a dataset closer to their actual domain, even if less clean.

---

## Thread 2 — Preprocessing choices

**Q: How did you handle the missing `TotalCharges` values?**
A: They weren't really missing at random — all 11 blank rows were customers with
`tenure == 0`, i.e., brand-new customers who hadn't been billed yet. So I converted to
numeric (which turns the blanks into `NaN`) and filled with 0, because 0 is the
*correct* value for those rows, not an imputation guess.

> **Follow-up: Why not just drop those 11 rows instead?**
> A: Dropping is throwing away 11 real, valid customers over a formatting artifact —
> there's no missingness problem here to justify losing data, once you understand *why*
> they're blank. Dropping would only make sense if the cause were unclear or the values
> were genuinely unrecoverable.
>
> > **Deeper: What if it had been genuine missingness, not this explainable pattern?**
> > A: Then I'd check whether it's missing-completely-at-random or correlated with the
> > target before picking a strategy — median/mean imputation for MCAR numeric data, or
> > a "missing" indicator category if the missingness itself might be predictive (e.g.,
> > if certain payment methods disproportionately fail to report a value).

**Q: Why one-hot encoding with `drop_first=True`?**
A: Multi-category columns like `Contract` (3 values) become 3 dummy columns without
`drop_first`; but the third is always a linear function of the other two — knowing a
customer isn't month-to-month and isn't one-year tells you they're two-year, with
certainty. That perfect collinearity (the "dummy variable trap") breaks the assumptions
behind Logistic Regression's coefficient estimates and inflates their variance.
`drop_first` drops one column per category and keeps that information available
implicitly through the intercept.

> **Follow-up: Does that trap actually matter for Random Forest or XGBoost?**
> A: No — tree-based models split on one feature at a time and don't invert a design
> matrix, so they're not sensitive to collinearity the way linear models are. I used
> the same encoding for every model anyway for a simpler, single shared pipeline, but
> it's fair to call that a slight inefficiency for the tree models specifically.
>
> > **Deeper: What would the "correct" encoding be for tree models specifically?**
> > A: XGBoost and newer scikit-learn versions support native categorical splitting
> > (`enable_categorical=True` in XGBoost), which can find better splits than one-hot
> > because it doesn't have to reconstruct a categorical boundary out of several binary
> > columns. I didn't use it here because I wanted one feature matrix shared across all
> > four models for a fair, simple comparison — that's a deliberate trade-off, not an
> > oversight.

**Q: Why `StandardScaler` and not min-max scaling?**
A: Standardization (`z = (x-mean)/std`) is the more common default for models like
Logistic Regression and KNN because it's less sensitive to outliers than min-max, which
squashes everything into `[0,1]` using just the min and max — so one extreme value can
compress the rest of the distribution. `MonthlyCharges` and `TotalCharges` both have a
right skew, which makes standardization the safer choice here.

> **Follow-up: Did every model actually need this?**
> A: No — Random Forest and XGBoost split on raw thresholds and are completely
> invariant to monotonic transformations like scaling. I scaled the whole feature set
> once for simplicity and because Logistic Regression, KNN, and PCA all *do* need it,
> not because the tree models benefited. It's harmless for them, just unnecessary.

---

## Thread 3 — Outlier detection (Mahalanobis distance)

**Q: Why Mahalanobis distance instead of a simpler z-score or IQR rule?**
A: A per-column z-score treats each feature independently, so it can't tell "unusual on
its own" apart from "unusual as a combination." A customer with high tenure *and* high
TotalCharges isn't actually strange — that's the expected correlation. Mahalanobis
distance accounts for the covariance structure directly, so it only flags points that
are unusual *given* how the features normally move together.

> **Follow-up: What did you actually do with the customers it flagged?**
> A: Flagged them, visualized the distribution against the chi-square threshold, and
> left them in the dataset — I didn't drop them or treat them specially in the models.
> That was a deliberate choice: these edge cases (218 customers, 3.10% of the data) are
> often exactly the customers a retention team most wants visibility into, not noise to
> remove.
>
> > **Deeper (gotcha): So was that step actually useful, or just decorative?**
> > A: Fair challenge — as run, it's informational rather than wired into a downstream
> > decision, which is a real limitation I'd call out myself before an interviewer has
> > to. Contrast that with the PCA section, where I deliberately closed that gap by
> > using the PCA-reduced features to actually retrain and compare a model. I'd apply
> > the same fix here if extending the project: for instance, training separately on
> > flagged vs. unflagged customers to see if the drivers of churn differ for that 3.1%.

**Q: Why the specific chi-square threshold at the 97.5th percentile?**
A: Squared Mahalanobis distance follows a chi-square distribution with degrees of
freedom equal to the number of features, under the assumption the data is
multivariate-normal — so `χ²(0.975, df=3) = 9.35` isn't an arbitrary cutoff, it's the
distance value past which only 2.5% of points would fall by chance if the data really
were multivariate-normal.

> **Follow-up: Is the multivariate-normal assumption actually true here?**
> A: Not exactly — `MonthlyCharges` and `TotalCharges` are right-skewed, not normal.
> The threshold is still a reasonable, principled cutoff in practice (this is a common,
> accepted use even under mild non-normality), but I'd flag it as an approximation, not
> an exact probability guarantee, if asked to defend the precise 2.5% figure.

---

## Thread 4 — PCA

**Q: Why run PCA here, and did it actually help?**
A: Two separate reasons, and I kept them separate. First, as an EDA tool — projecting
onto 2 components shows visually that churned and retained customers overlap
substantially, which told me up front this wasn't a linearly-separable problem before I
even got to modeling. Second, as an actual dimensionality-reduction experiment: I
compressed 30 encoded features to 9 components (80% of variance) and retrained the
already-tuned KNN configuration on that reduced space to see if performance held.

> **Follow-up: And did it hold?**
> A: Almost — ROC-AUC barely moved (0.838 → 0.835), so *ranking* quality survived the
> compression nearly intact. But accuracy, precision, recall, and F1 all dropped a few
> points, so the quality of a hard yes/no decision at a fixed threshold suffered more
> than the ranking did. I didn't adopt it as the default pipeline because of that —
> it's a genuine trade-off, not a clean win, useful mainly if this ever needed to run
> somewhere memory- or latency-constrained.
>
> > **Deeper: How did you avoid leaking test data into that result?**
> > A: I fit a fresh `PCA(n_components=9)` on `X_train` only, then used that same
> > fitted transform to project `X_test` — the components themselves never saw a single
> > test-set row. That's separate from the PCA used earlier for the 2D visualization,
> > which was fit on the full dataset — fine for a purely visual EDA plot with no
> > downstream modeling decision riding on it, but I was careful to refit properly once
> > I used it for anything that touched an actual evaluated model.

**Q: Why 80% variance as the cutoff, not 90% or 95%?**
A: It's a reasonable middle ground — a common rule of thumb — but it's a judgment call,
not a derived number. I'd defend it as "enough to meaningfully compress the space
without throwing away the majority of the signal," and if precision mattered more than
compression I'd have picked a higher threshold and accepted fewer dimensions saved.

> **Follow-up (gotcha): Does PCA even make sense on one-hot encoded binary columns?**
> A: This is a fair critique — PCA assumes linear correlation structure and works best
> on continuous data; applying it to mostly-binary dummy columns is a known
> simplification. It still produces a mathematically valid, useful result here because
> the dummy columns do carry real correlational structure (e.g., all the "no internet
> service" dummies co-occur), but the textbook-correct tool for a mostly-categorical
> feature set would be something like Multiple Correspondence Analysis (MCA), which is
> built for exactly this case. I'd name that as the more rigorous alternative if pushed.

---

## Thread 5 — Model selection ("why this, not that")

**Q: Why these four models — Logistic Regression, Random Forest, KNN, XGBoost?**
A: Deliberately spanning different modeling philosophies rather than four variations on
one idea: Logistic Regression as an interpretable linear baseline, KNN as a
non-parametric distance-based method, Random Forest as a bagged tree ensemble, and
XGBoost as a boosted tree ensemble. That spread meant the model comparison was actually
informative about *which kind* of decision boundary this problem needs, not just which
library's defaults happened to fit best.

> **Follow-up: Why not SVM?**
> A: I considered it and decided it wasn't likely to add much here specifically. SVM
> would have been a reasonable fifth entry — the features are already scaled, which SVM
> needs — but on a dataset this size and shape it tends to land close to Logistic
> Regression's performance while being slower to get calibrated probabilities from
> (`probability=True` needs an internal CV pass). I'd add it if I specifically needed a
> maximum-margin, kernel-based comparison point, but it wasn't likely to change the
> conclusion.
>
> > **Deeper: What if I told you to add it right now — what result would you expect?**
> > A: I'd expect it to land in a similar ROC-AUC band to Logistic Regression, roughly
> > 0.84–0.85, because both are fundamentally finding a linear-ish decision boundary
> > (SVM with an RBF kernel less so, but the class overlap I saw in the PCA projection
> > suggests even a non-linear boundary won't separate these classes cleanly). I
> > wouldn't expect it to beat XGBoost or tuned Random Forest on recall.

> **Follow-up: Why not a neural network / deep learning?**
> A: Wrong tool for this data. Neural nets earn their advantage on high-dimensional,
> unstructured data (images, text, audio) where they learn useful representations
> automatically. Here I've got 7,043 rows and 30 mostly-categorical engineered
> features — gradient-boosted trees consistently match or beat deep learning on tabular
> data this size in practice, and a neural net would add training complexity and
> interpretability cost for no expected accuracy gain.
>
> > **Deeper: Is there any tabular case where you WOULD reach for a neural net?**
> > A: Yes — much larger tabular datasets (millions of rows), or cases needing to fuse
> > tabular data with another modality (e.g., customer support call transcripts,
> > images), where architectures like TabNet or an embedding layer for high-cardinality
> > categoricals start to earn their complexity.

> **Follow-up: Why not just a single Decision Tree?**
> A: I discussed this explicitly and skipped it — a single tree is a weaker, more
> overfit-prone version of the Random Forest I already have. It wouldn't add
> predictive signal on top of the ensemble; the only thing it would've added is a
> visualizable single tree diagram, which is a nice-to-have, not a modeling
> contribution.

**Q: If you could only ship one model, which one, and why?**
A: Depends entirely on the retention program's constraints, which is the point I'd make
before naming one. If outreach is cheap (an automated email or discount code),
**Random Forest** — tied with XGBoost on recall (80.9% vs 79.9%) but simpler to tune and
gives native feature importances without needing SHAP bolted on. If outreach is
expensive or limited (a human agent calling), **Logistic Regression** — nearly the same
ROC-AUC (0.846 vs 0.847–0.848) with far higher precision (65.6% vs ~52%), so far fewer
wasted calls, and every decision is a transparent, auditable coefficient.

> **Follow-up: Why not stack or ensemble all four together?**
> A: I'd consider it if squeezing out the last bit of ROC-AUC mattered more than
> interpretability — but all five variants (including the PCA-KNN one) are within 0.013
> ROC-AUC of each other already, so a stacked ensemble's likely gain is small, and it
> costs you a meta-model layer that makes the "why did it predict this" question harder
> to answer for a business stakeholder. Given the actual differentiator here is
> precision/recall trade-off, not raw ranking power, stacking wasn't the lever that
> mattered.

---

## Thread 6 — Class imbalance

**Q: The dataset is 73.5%/26.5% imbalanced. How did you handle that?**
A: `scale_pos_weight` for XGBoost (weights the minority class's loss contribution by
the class ratio, ~2.77x) and `class_weight` as a tunable hyperparameter (`None` vs.
`"balanced"`) for Logistic Regression and Random Forest, selected by the cross-validated
search rather than assumed. That's what caught Random Forest's real recall — untuned it
defaulted to `class_weight=None` and looked weak; the search found `"balanced"` was
better and picked it.

> **Follow-up: Why not oversampling techniques like SMOTE?**
> A: Reweighting keeps every real customer's row exactly as observed and just tells the
> loss function to care more about getting the minority class right — no synthetic data
> is created. SMOTE generates synthetic minority-class points by interpolating between
> real ones, which can work well but risks creating unrealistic synthetic customers,
> especially with a lot of categorical/one-hot structure where "interpolating between
> two customers" doesn't have an obvious meaning (a synthetic customer that's 50% fiber,
> 50% DSL isn't a real category). Reweighting sidesteps that entirely.

> **Follow-up: Why not just undersample the majority class?**
> A: That throws away real, informative data — with roughly 3,880 non-churn customers
> in training, undersampling to match the ~1,400 churn customers discards nearly two
> thirds of the majority class. Reweighting gets the same "pay more attention to the
> minority" effect without losing any information.

> **Follow-up: Why not just move the decision threshold instead of reweighting?**
> A: That's actually a complementary lever, not a substitute — I used reweighting during
> *training* so the model itself learns a better-calibrated sense of risk, but you're
> right that threshold tuning at *evaluation/deployment* time is a separate, additional
> knob. In production I'd tune the threshold to hit a specific target recall or a
> specific expected cost, rather than defaulting to the standard 0.5 cutoff I used for
> the metrics table here.

---

## Thread 7 — Hyperparameter tuning & cross-validation

**Q: Walk me through your tuning methodology.**
A: `RandomizedSearchCV` with `StratifiedKFold(n_splits=5)`, 25 sampled hyperparameter
combinations per model, scoring on ROC-AUC, fit only on the training set — the test set
is never touched until final evaluation, exactly once.

> **Follow-up: Why RandomizedSearchCV over an exhaustive GridSearchCV?**
> A: Search space size. Random Forest alone had `n_estimators` (150–400),
> `max_depth` (6 options), `min_samples_leaf` (1–12), and `class_weight` (2 options) —
> an exhaustive grid over continuous-ish ranges either needs a coarse grid (missing the
> best region) or an enormous number of fits. Random sampling covers the space more
> efficiently for the same compute budget, particularly once you include a continuous
> distribution like `learning_rate` where a grid has to arbitrarily discretize it anyway.

> **Follow-up: Why 25 iterations — how did you pick that number?**
> A: A practical budget, not a theoretically derived value — enough combinations to
> meaningfully explore each search space (4-5 hyperparameters per model) within a few
> minutes of runtime. I'd increase it if the CV scores across iterations were still
> trending upward near the end (a sign the search hadn't converged); they weren't.

> **Follow-up: Why tune on ROC-AUC when your business framing cares more about recall?**
> A: I used ROC-AUC as a consistent yardstick across all five model variants so I was
> comparing them on the same axis rather than accidentally biasing the search toward
> whichever model happens to game a recall-focused objective most easily. `XGBoost`'s
> `scale_pos_weight` is what pulls its recall up structurally; the *search* optimizes
> ranking quality, and the recall/precision trade-off is then read off the resulting
> models rather than baked directly into the search objective. If I were tuning purely
> for a specific deployed recall target, I'd switch the scoring function to `recall` or
> a custom cost-weighted metric — that's a legitimate alternative design I didn't take.

> **Follow-up (gotcha): Doesn't reporting metrics from models chosen via CV on the same
> data risk optimism bias?**
> A: The search's internal CV only ever sees `X_train`; `X_test` is held out completely
> until the one-time final evaluation, so there's no leakage into the reported numbers.
> What I don't have is *nested* cross-validation — an outer loop that would give an
> unbiased estimate of "how good is this whole model-selection process," not just "how
> good is the final chosen model on one held-out set." With more compute budget, nested
> CV would be the more rigorous version of what I did here.

---

## Thread 8 — Evaluation & business framing

**Q: Why report five different metrics instead of just accuracy?**
A: Because accuracy is actively misleading on a 73.5/26.5 imbalanced target — a model
that predicts "no churn" for every single customer gets 73.5% accuracy while catching
zero actual churners. Precision and recall expose the trade-off accuracy hides; ROC-AUC
measures ranking quality independent of any specific threshold.

> **Follow-up: How would you actually decide which model to deploy, concretely?**
> A: I'd want the actual dollar cost of a false negative (a lost customer's lifetime
> value) and a false positive (the cost of an unnecessary retention offer), then pick
> whichever model minimizes total expected cost given the real confusion matrix counts —
> not whichever wins on an abstract metric. I didn't do that dollar-cost calculation in
> this version of the project, which I'd flag as a real gap: the confusion-matrix counts
> are already sitting there (e.g., Random Forest: 330 false positives, 89 false
> negatives), so it's a fast addition, just one I haven't made yet.
>
> > **Deeper: If you had to guess a rough retention-offer cost and CLV right now, how
> > would that change your recommendation?**
> > A: If a retention offer costs roughly $20–50 and an average churned customer
> > represents hundreds of dollars in lost lifetime value, the math strongly favors
> > recall — the cost of 330 wasted offers is small next to the cost of missing even a
> > handful of the 89 customers Random Forest's threshold still lets through. That would
> > make Random Forest or XGBoost the clear pick over Logistic Regression, not a
> > close call. I'd want to confirm the actual CLV and offer-cost numbers before
> > committing to that, though — this is a plausible estimate, not a verified one.

**Q: What does an ROC-AUC of 0.848 actually mean, in plain terms?**
A: Take one random customer who actually churned and one random customer who didn't;
0.848 is the probability the model scores the churner as riskier than the non-churner.
0.5 is coin-flip; 1.0 is perfect separation.

---

## Thread 9 — Interpretability (SHAP)

**Q: You already had feature importances from Random Forest and XGBoost — why add SHAP?**
A: Gain-based importance is a single global number per feature — it can tell you
`tenure` mattered a lot on average, but not whether it pushed any *specific* customer's
prediction up or down, and it's biased toward high-cardinality features. SHAP attributes
each individual prediction to each feature with sign and magnitude, so it answers "why
did the model flag *this* customer," not just "what did the model find useful overall."

> **Follow-up: Walk me through one real example.**
> A: Test customer #786 — predicted 95.8% churn probability. The model's average output
> across all customers (the "base value") was near-neutral; for this specific customer,
> one month of tenure contributed +0.90 toward churn (the single biggest push), on top
> of low total charges (+0.33), fiber internet (+0.28), no long-term contract (+0.26 and
> +0.14 combined), and electronic check payment (+0.19). Those add up, through the
> sigmoid, to the final 0.958 prediction — every number in that explanation is real and
> individually verifiable, not a black box.

> **Follow-up: Does SHAP work identically for Logistic Regression as for XGBoost?**
> A: The Shapley-value concept is model-agnostic, but I used `TreeExplainer` here, which
> is specific to tree-based models and computes exact SHAP values efficiently by walking
> the tree structure. For a linear model like Logistic Regression, SHAP values reduce to
> something very close to `coefficient × (feature value - feature mean)` — which is why
> I didn't bother adding SHAP for the Logistic Regression model in this notebook: the
> coefficient plot is already giving essentially the same information a linear-model
> SHAP explainer would.

> **Follow-up: What's the difference between SHAP and permutation importance?**
> A: Permutation importance shuffles one feature across all rows and measures how much
> performance drops — a global, model-agnostic measure of how much the model *relies* on
> a feature, but it doesn't decompose individual predictions the way SHAP does. They
> often agree directionally but answer different questions: "how much does the model
> need this feature overall" vs. "how much did this feature move this one prediction."

---

## Thread 10 — Survival analysis

**Q: Why add survival analysis when you already have a working classifier?**
A: Classification answers "will this customer churn" as a single snapshot label. It
can't answer "when" or "does the risk change over the customer's lifetime" — and those
are exactly the questions a retention team needs to time an intervention. Kaplan-Meier
and Cox let me model churn as a *process over time* instead of a fixed yes/no outcome.

> **Follow-up: What is censoring, and why does it matter here?**
> A: Every customer still subscribed when the data was collected is "right-censored" —
> I know they survived *at least* that long, not whether or when they'll eventually
> churn. Dropping those rows, or treating them as "never churns," would both bias the
> analysis. Kaplan-Meier's product-limit estimator handles this correctly by keeping
> censored customers in the risk set (the denominator) right up until their last
> observed month, without ever assuming an outcome for them.

> **Follow-up: Your median survival time printed `inf` — is that a bug?**
> A: No — it's the mathematically correct answer given the data. Median survival time is
> defined as the first point where the survival curve drops to 50% or below. Since only
> 26.5% of customers churn overall, the curve never actually crosses 50% within the
> observed window — so "time until half the customers are gone" literally doesn't exist
> here yet. That's a real, defensible answer, not a broken calculation, and being able to
> explain *why* a metric returned an unusual value is exactly the kind of thing I'd want
> to catch before shipping a dashboard that just prints "N/A" with no explanation.

> **Follow-up: What does the proportional hazards assumption actually assume, and how
> would you check it?**
> A: That the hazard ratio between any two groups — say, two-year vs. month-to-month
> contract — stays constant over the whole observation period; a two-year customer isn't
> only safer in month 3 and equally risky by month 30. I didn't formally test this
> assumption in the notebook (e.g., via Schoenfeld residuals, which `lifelines` supports
> directly), which I'd flag as a real next step before trusting the hazard ratios for a
> high-stakes decision — visually, the Kaplan-Meier curves by contract type do stay
> roughly proportionally separated throughout, which is informal supporting evidence,
> but not a substitute for the formal test.

> **Follow-up: How is Cox's concordance (0.90) different from the classifiers' ROC-AUC
> (~0.85)?**
> A: Conceptually the same idea — probability that a randomly chosen higher-risk
> observation is correctly ranked above a lower-risk one — but computed over
> survival *times*, using the exact month of churn as signal, not just a yes/no label.
> That's likely why it scores higher: the Cox model gets more information per customer
> (when, not just whether) than the classifiers do.

> **Follow-up: How would a retention team actually use survival output differently from
> classification output?**
> A: Classification gives a prioritized list — "these are your riskiest customers right
> now." Survival analysis tells you *when* to intervene — e.g., since the steepest
> survival drop happens in the first 12 months, that's the window an onboarding or
> early-engagement program should target, regardless of which specific customers the
> classifier flags this week. They answer complementary questions: who, versus when.

---

## Thread 11 — Weaknesses (asked directly, or found by a sharp interviewer)

**Q: What would you say is the weakest part of this project?**
A: I'd name three honestly, in order of how much they'd matter to a hiring decision:
no version control (no git repo, no README — the project currently only exists as a
single notebook file), no dollar-cost quantification of the precision/recall trade-off
(I can describe it qualitatively but haven't attached real numbers), and no engineered
features beyond the raw columns — no service-count aggregates, no tenure buckets, no
derived ratios.

> **Follow-up: Why didn't you fix those before showing me this?**
> A: Sequencing, not oversight — I prioritized getting the modeling rigor right first
> (cross-validation, tuning, SHAP) because that's the part most likely to get challenged
> in a technical screen, and treated repo hygiene and ROI framing as fast follow-ups.
> They're genuinely the next things I'd do, not things I'm avoiding.

> **Follow-up: If I gave you 30 more minutes right now, what's the highest-value thing
> to add?**
> A: The dollar-cost calculation — it directly upgrades the "which model should we ship"
> answer from a qualitative trade-off into an actual expected-cost comparison, and every
> number it needs (the confusion matrix counts) already exists in the notebook. Feature
> engineering would probably move the metrics more, but the cost calculation changes
> the *decision*, which matters more than a few points of ROC-AUC.

---

## Thread 12 — Stretch: production / system design (more likely from a senior or ML-engineering interviewer)

**Q: How would you actually deploy this?**
A: Wrap the tuned model behind a scheduled batch scoring job (churn risk doesn't need
real-time inference — a nightly or weekly score per customer is plenty), write scores to
a table the retention team's CRM can read from, and version the model artifact so a bad
retrain can be rolled back.

> **Follow-up: How would you monitor it after deployment?**
> A: Track the input feature distributions over time (e.g., are contract-type
> proportions drifting as pricing changes) and periodically recompute ROC-AUC/recall on
> a recent labeled window, not just at launch — this dataset is a static snapshot, but a
> real deployment needs to catch the moment the world it was trained on stops matching
> the world it's scoring.

> **Follow-up: How would you validate that the retention actions actually work, not just
> that the model's predictions are accurate?**
> A: Randomized A/B test — hold out a control group of flagged at-risk customers who
> receive no intervention, compare actual churn rates between treated and control. Model
> accuracy tells you the predictions are *correlated* with real risk; it says nothing
> about whether the intervention *causally* reduces churn, which is a separate question
> this project doesn't (and can't, from observational data alone) answer.

---

## Thread 13 — Core ML theory (fundamentals, can open from any thread above)

**Q: What's the bias-variance tradeoff?**
A: Bias is error from a model being too simple to capture the real pattern
(underfitting — it's systematically wrong the same way on both train and test data).
Variance is error from a model being too sensitive to the specific training sample
(overfitting — it fits training noise, so it looks great on train and falls apart on
test). Total expected error is roughly bias² + variance + irreducible noise, so pushing
one down usually pushes the other up — the tradeoff is finding the point that minimizes
the sum, not either term alone.

> **Follow-up: Where does that show up concretely in this project?**
> A: In the Random Forest and XGBoost hyperparameter search directly — `max_depth` is a
> bias-variance dial. A depth-2 tree is high-bias (too simple to capture real
> interactions); depth-None (no limit) is high-variance (memorizes training rows). The
> search found `max_depth=8` for Random Forest and just `max_depth=3` for XGBoost — XGBoost
> needs shallower individual trees because it has many rounds (121) compounding on top
> of each other, so each one only needs to be a weak learner; Random Forest has no such
> compounding, so its trees need to be more expressive on their own.

**Q: What is regularization, and how does it help?**
A: A penalty added to the loss function for large coefficients, which discourages the
model from fitting noise by keeping weights small. L2 (Ridge) penalizes the sum of
squared coefficients, shrinking all of them smoothly toward zero; L1 (Lasso) penalizes
the sum of absolute values, which can push some coefficients to *exactly* zero — a form
of automatic feature selection.

> **Follow-up: What did your own tuning find about how much regularization this problem
> needed?**
> A: Less than I might have guessed. Logistic Regression's `C` parameter is the
> *inverse* of regularization strength — small `C` means strong regularization, large
> `C` means weak. The search landed on `C ≈ 73.9`, close to unregularized. That's
> consistent with the data: 5,282 training rows against just 30 features is a
> comfortable ratio (~176 rows per feature), so the model has little room to overfit —
> heavy regularization would just be adding unnecessary bias with no variance benefit to
> offset it.

**Q: What's the difference between a parametric, non-parametric, and semi-parametric
model — and where does each show up in your project?**
A: Parametric models assume a fixed functional form with a fixed number of parameters,
learned from data (Logistic Regression: a fixed set of coefficients, regardless of
dataset size). Non-parametric models don't assume a fixed form — their effective
complexity can grow with the data (KNN: the "model" is literally the training set
itself; Kaplan-Meier: the survival curve is just empirical event proportions, no
functional form assumed). Semi-parametric sits in between: Cox Proportional Hazards
estimates a fixed number of coefficients (the parametric part) but leaves the baseline
hazard `h₀(t)` completely unspecified (the non-parametric part) — which is exactly why
it doesn't require guessing the "shape" of risk over time to still get valid, comparable
hazard ratios.

**Q: What's the difference between a parameter and a hyperparameter?**
A: A parameter is learned from data during training — Logistic Regression's
coefficients, a tree's split thresholds. A hyperparameter is set *before* training and
controls how learning happens — `max_depth`, `n_neighbors`, `learning_rate`. That's the
whole reason `RandomizedSearchCV` exists as a separate step from `.fit()`: you can't
learn a hyperparameter from gradient descent the way you learn a coefficient, so you
have to search over candidate values and re-fit for each one.

---

## Thread 14 — Classification fundamentals

**Q: What's a Type I vs. Type II error, and what do they mean for this specific
problem?**
A: Type I is a false positive — rejecting a true null when you shouldn't have; here,
flagging a customer as a churn risk who was never going to leave. Type II is a false
negative — failing to reject a false null; here, missing a customer who actually
churns. Every precision/recall trade-off discussed in Thread 8 is a Type I/Type II
trade-off in different language: high recall means fewer Type II errors at the cost of
more Type I errors, and vice versa.

**Q: Mechanically, how is an ROC curve actually built — not just what AUC means?**
A: The model outputs a continuous probability, not just a class. Sweep the decision
threshold from 1.0 down to 0.0; at every threshold, compute the true positive rate
(recall) and false positive rate (`FP / (FP+TN)`) using that threshold's confusion
matrix, and plot one point per threshold. At threshold 1.0 nothing gets flagged (0,0);
at threshold 0.0 everything does (1,1); the curve traces every point in between. AUC is
just the area under that curve — a threshold-independent summary of the whole curve at
once, which is why it's useful for comparing models before committing to any single
operating point.

**Q: What is data leakage, and give a concrete example from your own pipeline where you
had to guard against it.**
A: Any situation where information from outside the training set — especially from the
test set, or from the future — influences the model during training, making evaluation
metrics look better than they'd be in reality. Two places I specifically guarded against
it: fitting `PCA(n_components=9)` on `X_train` only before transforming `X_test` for the
Section 7.5 comparison (fitting PCA on the full dataset first, then splitting, would let
the components "see" the test distribution); and making sure `RandomizedSearchCV`'s
internal 5-fold CV never touches `X_test` — only the training set is split into folds,
so the test set is used exactly once, at the very end, for evaluation.

> **Follow-up: Is there a subtler leakage risk you *didn't* fully address?**
> A: Possibly — the 2D PCA scatter plot in Section 6 was fit on the *full* dataset
> (train and test together) since it was purely an EDA visualization with no model
> attached to it. That's harmless on its own — no metric depends on it — but it's worth
> naming precisely because "harmless because it's just a plot" is exactly the kind of
> reasoning that quietly stops being true if someone later reuses that fitted PCA object
> for something that *does* touch evaluation.

---

## Thread 15 — Statistical fundamentals

**Q: What does a p-value actually mean, and what's the most common way people
misinterpret it?**
A: The probability of seeing data at least this extreme *if the null hypothesis were
true* — not the probability the null hypothesis is true, and not the probability the
result is due to chance in some general sense. The log-rank test's `p ≈ 0.00e+00`
means: if contract type truly had no effect on survival, seeing curves this different
across three groups would be astronomically unlikely — it does not mean "there's a 0%
chance this is a fluke" as a statement about the hypothesis itself.

**Q: What's multicollinearity, and why does it matter for this project specifically?**
A: When two or more features are highly correlated with each other, which makes it hard
for a linear model to attribute effect to one versus the other — coefficients become
unstable (small data changes cause large coefficient swings) and their individual
p-values become unreliable, even though the model's overall predictions may still be
fine. This is exactly why `drop_first=True` matters in one-hot encoding (Thread 2) — the
undropped dummy trap is a *guaranteed*, worst-case form of multicollinearity (perfect
linear dependence), not just a correlation risk.

**Q: What's the difference between correlation and causation — and where does this
project actually cross that line?**
A: Correlation means two things move together; causation means one *produces* the
other. I'd flag this honestly: Section 10's business insights use language like "support
add-ons are protective," which is a causal claim, but everything backing it — Cox
hazard ratios, SHAP values, feature importances — is observational. Customers who buy
tech support might already be less price-sensitive or more engaged for reasons that
independently make them less likely to churn; the model can't distinguish "tech support
prevents churn" from "the kind of customer who buys tech support was already unlikely to
churn." That's exactly why Thread 12's A/B test answer matters — it's the actual fix for
this gap, not a detail I'd skip if asked.

**Q: What are "degrees of freedom," concretely, in the chi-square threshold you used for
Mahalanobis distance?**
A: The number of independent dimensions being compared — here, 3 (`tenure`,
`MonthlyCharges`, `TotalCharges`), matching `df=3` in `χ²(0.975, df=3) = 9.35`. Squared
Mahalanobis distance is a sum of 3 roughly-independent squared standard-normal-ish
terms (after the covariance transform whitens the correlation between them), and a sum
of `k` squared independent standard normals is exactly what a chi-square distribution
with `k` degrees of freedom describes — that's the mathematical reason the threshold
uses `df=3` and not some other number tied to sample size.

---

## Thread 16 — Ensembles & optimization fundamentals

**Q: In general terms — not just Random Forest vs. XGBoost — what's the difference
between bagging and boosting?**
A: Bagging trains multiple models **independently and in parallel** on bootstrap
samples of the data, then averages their predictions — it reduces *variance* by
cancelling out each model's individual overfitting, since the models' errors are
decorrelated. Boosting trains models **sequentially**, where each new model is
explicitly built to correct the errors of everything trained so far — it reduces
*bias*, by iteratively focusing capacity on whatever the ensemble still gets wrong.
That's why bagged models (Random Forest) tend to use deeper, more expressive individual
trees, while boosted models (XGBoost) tend to use shallow "weak learner" trees — each
one only needs to explain a small residual piece, not the whole problem.

**Q: Where does gradient descent show up in this project, and did you actually use
plain gradient descent anywhere?**
A: Not literally plain gradient descent, and I'd correct myself if I said otherwise.
scikit-learn's default `LogisticRegression` solver is L-BFGS, a quasi-Newton method that
approximates second-order curvature information to converge faster than vanilla
gradient descent — but it's minimizing the same log-loss objective a from-scratch
gradient descent implementation would target, just more efficiently. XGBoost goes a
step further: it's technically *second-order* gradient boosting — each tree fits not
just the gradient (first derivative of the loss) but also uses the Hessian (second
derivative) to choose a better step size per leaf, which is one of the specific
technical improvements XGBoost made over the original Gradient Boosting Machine
algorithm.

**Q: What's the difference between Gini impurity and entropy as split criteria for a
decision tree, and which did you use?**
A: Both measure node "impurity" and both pick the split that reduces it the most; they
just weight class proportions slightly differently — Gini is `1 - Σpᵢ²` (cheaper to
compute, no logarithm), entropy is `-Σpᵢlog₂(pᵢ)` (information-theoretic, slightly more
sensitive to changes when classes are nearly balanced). In practice they almost always
pick the same splits. I used scikit-learn's default, Gini, for Random Forest, and didn't
have a specific reason to override it — the choice rarely changes results meaningfully
for this kind of problem.

**Q: What's the "curse of dimensionality," in general terms — not just as it applies to
KNN?**
A: As the number of dimensions grows, the volume of the space grows exponentially, so a
fixed amount of data becomes exponentially sparser within it — points that would be
"close" in low dimensions end up roughly equidistant from each other in high dimensions,
and the notion of a "local neighborhood" that many models rely on (KNN's nearest
neighbors, but also kernel methods, some clustering algorithms) starts to break down.
It doesn't affect every model equally — tree-based models split one feature at a time
and don't rely on a global distance metric, so they're much more robust to it, which is
exactly why Section 7.5 tested dimensionality reduction specifically on KNN and not on
Random Forest or XGBoost.

---

## Thread 17 — Process & reproducibility

**Q: Why did you set `random_state=42` in nearly every function call?**
A: Reproducibility — without a fixed seed, the train/test split, the bootstrap samples
in Random Forest, the fold assignments in cross-validation, and `RandomizedSearchCV`'s
sampled hyperparameter combinations would all differ slightly on every run, making it
impossible for me (or anyone reviewing this) to reproduce a specific reported number
exactly. It doesn't make the *conclusions* more valid — a different seed would give
slightly different numbers within the same noise band the CV stability check already
characterizes — it just makes any specific run auditable and debuggable.

**Q: Why 5-fold cross-validation specifically — why not 10-fold, or leave-one-out?**
A: A practical bias-variance tradeoff in the *evaluation* itself. More folds means each
training split is larger (lower bias in the per-fold estimate, since each fold trains on
more data) but the folds become more correlated with each other and it costs more
compute; leave-one-out (k = n) is the extreme end — minimal bias, but very high variance
across "folds" and expensive at scale. 5-fold is a standard, well-tested default that
keeps each validation fold large enough to be stable (~1,056 training rows, on the order
of 280 churners per fold — enough to get a meaningful recall estimate) without the
compute cost of 10-fold across 4 models × 25 search iterations each.
