# Resume Story Guide

How to talk through each resume bullet out loud, and what a recruiter is likely to ask
about it. This is scoped specifically to a **recruiter or HR screen** — lighter,
behavioral, "tell me about this" questions, not deep technical cross-examination. If the
conversation goes technical (hiring manager, panel, take-home debrief), each section
below points to the matching thread in `INTERVIEW_QUESTIONS.md`, which has that depth
already.

**One general rule before the specifics:** say raw numbers, not derived percentages,
whenever both are available. "ROC-AUC held at 0.835 vs. 0.838" is exactly as impressive
as "99.6% retained" and can't be misheard as a suspiciously perfect score — that mix-up
is exactly what just happened when reviewing this bullet, and it's a cheap trap to walk
into out loud in an actual interview. If a number could be misread as "too good to be
true," say it the unambiguous way.

---

## Bullet 1

> Tuned 5 ML models (LR, RF, KNN, XGBoost) via cross-validated search, audited for
> leakage — recall 48%→81%, PR-AUC 0.658 vs 0.265 baseline

### The story (30–40 seconds, said out loud)

"I built a churn prediction system on about 7,000 telecom customers. Instead of hand-
picking settings for one model, I trained and properly tuned four different
classifiers — Logistic Regression, Random Forest, KNN, and XGBoost — using cross-
validated hyperparameter search, so the results weren't just luck from one lucky
train/test split. That process actually caught a real mistake: Random Forest looked
weak at catching churners — only 48% recall — with default settings, but once I
widened the search to include class-weighting, it jumped to 81%, tied with XGBoost.
Later, I went back and audited the whole pipeline for data leakage and found the
feature scaler had been fit on the full dataset before the train/test split — fixed
that — and added a second ranking metric, PR-AUC, specifically because the data's
imbalanced (about 3-to-1 non-churn to churn), and the usual ROC-AUC metric can hide
how a model handles the minority class."

### What a recruiter is likely to ask

- **"What does 'recall' mean, in plain English?"** — Of everyone who actually churned,
  what fraction did the model catch. 81% means it catches about 4 out of 5 real
  churners.
- **"Why does that matter for the business?"** — A missed churner is a customer you
  never got the chance to try to retain. Higher recall means fewer of those.
- **"What tools did you use?"** — Python, scikit-learn, XGBoost, pandas; `lifelines`
  and SHAP for the other two bullets.
- **"How long did this take you?"** — Answer honestly based on your own timeline; be
  ready to say it started simpler and was extended in stages (tuning, then leakage
  audit, then explainability) rather than built perfectly in one pass.
- **"Was this for school, work, or personal?"** — Be upfront: a self-directed
  portfolio project on a public dataset (IBM's Telco Customer Churn data), built to
  practice the full modeling lifecycle end-to-end, not a work deliverable.
- **"What was the hardest part?"** — Either the leakage catch or the Random Forest
  recall correction are both real, specific, good answers — pick whichever you can
  narrate most naturally.

### If it goes technical
`INTERVIEW_QUESTIONS.md` Threads 5 (model selection), 6 (imbalance handling), 7
(tuning methodology), 13 (bias-variance/regularization), 14 (leakage, ROC mechanics).

---

## Bullet 2

> Modeled churn hazard using Cox regression across 29 features — 2-yr contracts cut
> risk 65%, fiber raised it 60%

### The story

"Most churn projects stop at predicting yes-or-no. I went a step further and modeled
*when* and *how much* risk changes over a customer's lifetime, using survival
analysis — specifically a Cox Proportional Hazards model. It let me quantify exactly
how much each factor changes a customer's churn risk while holding every other factor
constant. For example: a two-year contract cuts a customer's churn risk by 65%
compared to month-to-month, while having fiber internet increases it by 60% — both
numbers controlling for everything else about that customer at the same time."

### What a recruiter is likely to ask

- **"What's survival analysis / what's a 'hazard'?"** — Instead of predicting a single
  yes/no label, it models risk *as it changes over time* — here, a customer's ongoing
  risk of churning the longer they stay subscribed.
- **"Why not just use the classification model for this too?"** — They answer different
  questions: the classifiers say *who's* likely to churn right now; this says *why*,
  and how risk shifts over a customer's tenure — useful for deciding *when* to
  intervene, not just who to target.
- **"Where would this actually get used?"** — Deciding which contract types to push
  retention offers toward, and timing onboarding/engagement campaigns around the
  highest-risk window in a customer's lifecycle.
- **"Is this a common technique?"** — Less common in typical churn portfolios than
  classification is — it's borrowed from clinical/reliability statistics (originally
  used for medical survival curves), applied here to customer retention.
- **"What's a 'hazard ratio' mean in one sentence?"** — How many times more or less
  likely someone is to churn *right now*, compared to a baseline customer, all else
  equal.

### If it goes technical
`INTERVIEW_QUESTIONS.md` Thread 10 (censoring, proportional hazards assumption,
concordance vs. ROC-AUC), Thread 15 (p-values, correlation vs. causation — this
bullet's claims are observational, not causal, and that's a fair question to expect).

---

## Bullet 3

> Cut feature dimensionality 70% via PCA — ROC-AUC held at 0.835 vs. 0.838 baseline,
> 3.1% flagged as outliers

### The story

"I also tested whether the model actually needed all its input features. Using PCA, I
compressed 30 encoded features down to just 9 while keeping 80% of the underlying
variance, then re-tested a nearest-neighbor model on the reduced set. Performance
barely moved — ROC-AUC went from 0.838 to 0.835, a rounding-level difference — meaning
the model doesn't need all 30 raw features to make essentially the same predictions.
That's useful if this ever needed to run somewhere fast or storage-constrained.
Separately, I used a statistical technique called Mahalanobis distance to flag
customers whose *combination* of features was unusual — not just outliers on one
column, but genuinely atypical overall — which came out to about 3% of the dataset."

### What a recruiter is likely to ask

- **"What's PCA, in plain English?"** — A way to compress many correlated features
  into a smaller number of new ones that still capture most of the original
  information.
- **"Why does cutting dimensions matter if performance is the same?"** — Faster to
  compute, cheaper to store, and a simpler model is generally easier to maintain and
  less prone to overfitting on noise.
- **"Wait, did accuracy actually drop then?"** — A fair question to expect after any
  number close to "the same" — have the direct answer ready: ROC-AUC dropped 0.003
  (0.838→0.835), a difference small enough to be noise, not a real decline. (This is
  the same clarification that came up reviewing this exact bullet — expect it.)
- **"What's an outlier, and why detect them?"** — A data point that doesn't fit the
  normal pattern — useful for data-quality checks and for surfacing genuinely unusual
  customers a business might want visibility into.
- **"What did you actually do with the flagged outliers?"** — Be straightforward:
  flagged and visualized, not removed or treated specially in the models — a
  deliberate choice, not an oversight, since those edge cases can be exactly the
  customers worth understanding rather than discarding.

### If it goes technical
`INTERVIEW_QUESTIONS.md` Thread 3 (Mahalanobis distance, chi-square threshold), Thread
4 (PCA validity on encoded data, leakage-free train-only fit), Thread 16 (curse of
dimensionality, why KNN specifically was tested).

---

## Delivery tips, in general

- **Lead with the story, not the number.** Say the 30-second version first; let them
  ask for the number if they want it. Reciting metrics first, unprompted, reads as
  rehearsed rather than understood.
- **Don't over-explain jargon they didn't ask about.** If they don't ask what ROC-AUC
  means, don't define it — answer the question actually asked.
- **It's fine to say "let me clarify what that number means"** if you catch yourself
  about to say something that could be misheard (exactly what happened with "99.6%
  ROC-AUC" above) — correcting yourself mid-sentence reads as precision, not
  weakness.
- **If asked something you don't know cold, say so and reason through it live**
  rather than guessing confidently — "I didn't test that directly, but here's how I'd
  expect it to behave" is a strong answer, not a weak one.
