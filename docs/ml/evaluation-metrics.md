---
title: "Evaluation metrics"
description: "Measuring models: confusion matrix, precision, recall, F1, ROC-AUC, PR curves, log loss, RMSE, R-squared and cross-validation, from scratch."
seoTitle: "ML evaluation metrics: precision, recall, F1, ROC AUC"
---

# Evaluation metrics

An **evaluation metric** turns a model's predictions into a number that says how good they are. Which metric to use depends on the problem: accuracy, precision, recall, F1 and ROC-AUC for classification, RMSE and R-squared for regression, and cross-validation to estimate them reliably.

## Where this fits

The [previous chapter](./supervised-learning) said that a model is judged by its error on held-out data. This chapter is about what "error" should mean. That choice is less obvious than it sounds: a fraud model that never flags anything can be 99.9% accurate, and a model with a better AUC can be the worse choice for your product. Picking the wrong metric is one of the most common ways an ML project fails while every number looks good.

The chapter has three parts: metrics for classification, metrics for regression, and cross-validation, which is how you estimate any of them reliably when data is limited. Interviewers ask about this material constantly, usually as "which metric would you use for X, and why?"

**Course mapping.** Model evaluation and cross-validation are covered in CS 4375 (Introduction to Machine Learning) and CS 6375 (Machine Learning). See the [course map](../coursework/course-map).

## Classification: the confusion matrix

Start with binary classification. Call the class you care about detecting **positive** (spam, fraud, disease) and the other **negative**. Every prediction lands in one of four cells:

| | Predicted positive | Predicted negative |
|---|---|---|
| **Actually positive** | True positive (TP) | False negative (FN) |
| **Actually negative** | False positive (FP) | True negative (TN) |

The names read as "was the prediction right (true/false), and what was predicted (positive/negative)". A false positive is a false alarm. A false negative is a miss.

Every classification metric in this chapter is a ratio built from these four counts.

| Metric | Formula | Question it answers |
|---|---|---|
| Accuracy | $\dfrac{TP + TN}{TP + TN + FP + FN}$ | What fraction of all predictions were right? |
| Precision | $\dfrac{TP}{TP + FP}$ | Of the items I flagged, how many were really positive? |
| Recall (sensitivity, TPR) | $\dfrac{TP}{TP + FN}$ | Of the real positives, how many did I find? |
| Specificity (TNR) | $\dfrac{TN}{TN + FP}$ | Of the real negatives, how many did I leave alone? |
| False positive rate | $\dfrac{FP}{FP + TN}$ | Of the real negatives, how many did I wrongly flag? |
| F1 | $\dfrac{2 \cdot P \cdot R}{P + R}$ | A single number that is high only if precision and recall both are |

A memory aid: precision has **p**redicted positives in the denominator. Recall has **r**eal positives in the denominator.

```python
import numpy as np


def confusion_counts(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    return tp, fp, fn, tn


def precision_recall_f1(y_true, y_pred):
    tp, fp, fn, tn = confusion_counts(y_true, y_pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1
```

### Why accuracy fails on imbalanced data

Suppose 1 transaction in 1,000 is fraud. A "model" that always says "not fraud" has 99.9% accuracy and catches nothing.

```python
def test_accuracy_is_misleading_when_classes_are_imbalanced():
    y_true = np.array([1] * 1 + [0] * 999)
    always_negative = np.zeros(1000, dtype=int)
    accuracy = np.mean(always_negative == y_true)
    precision, recall, f1 = precision_recall_f1(y_true, always_negative)
    assert accuracy == 0.999
    assert recall == 0.0 and f1 == 0.0
```

Accuracy is fine when classes are roughly balanced and both kinds of error cost about the same. Otherwise report precision and recall.

### Precision versus recall

The two pull against each other. Flag more items and you find more of the positives (recall rises) but include more false alarms (precision falls). Which one matters more depends on the cost of each error:

| Situation | Costly error | Favor |
|---|---|---|
| Cancer screening | Missing a sick patient (FN) | Recall |
| Fraud detection queue reviewed by humans | Missed fraud (FN), within reviewer capacity | Recall at a fixed precision |
| Spam filter | Losing a real email (FP) | Precision |
| Search results, recommendations | Showing junk at the top (FP) | Precision at the top k |
| Legal document discovery | Missing a relevant document (FN) | Recall |

### F1 and F-beta

**F1** is the harmonic mean of precision and recall. The harmonic mean is dominated by the smaller value, so a model cannot get a good F1 by being excellent at one and terrible at the other. Precision 1.0 with recall 0.1 gives an arithmetic mean of 0.55 but an F1 of only 0.18.

When the two errors are not equally costly, use **F-beta**, which weights recall $\beta$ times as much as precision:

$$
F_\beta = (1 + \beta^2)\,\frac{P \cdot R}{\beta^2 P + R}
$$

$F_2$ favors recall. $F_{0.5}$ favors precision.

Note that precision, recall and F1 ignore true negatives entirely. That is the point: on imbalanced problems the huge TN count is what makes accuracy uninformative.

## Thresholds: one model, many classifiers

Most classifiers output a score or probability, and you turn it into a decision by comparing it with a **threshold**. The default of 0.5 is arbitrary. Moving the threshold moves you along the precision-recall tradeoff without retraining anything.

We will use one tiny dataset for the rest of the section: 4 positives, 6 negatives, and a model's scores.

```python
y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
scores = np.array([0.95, 0.85, 0.60, 0.30, 0.70, 0.40, 0.35, 0.20, 0.10, 0.05])

# Threshold 0.5: flags 0.95, 0.85, 0.60 (positives) and 0.70 (a negative). Misses 0.30.
assert confusion_counts(y_true, scores >= 0.5) == (3, 1, 1, 5)
assert precision_recall_f1(y_true, scores >= 0.5) == (0.75, 0.75, 0.75)

# Lower threshold: every positive found, more false alarms.
p, r, f1 = precision_recall_f1(y_true, scores >= 0.25)
assert r == 1.0 and round(p, 3) == 0.571

# Higher threshold: no false alarms, half the positives missed.
p, r, f1 = precision_recall_f1(y_true, scores >= 0.8)
assert p == 1.0 and r == 0.5
```

Because the threshold is a business decision, it helps to have metrics that judge the *scores* across all thresholds at once. That is what ROC and PR curves do.

### The ROC curve and AUC

The **ROC curve** plots the true positive rate (recall) against the false positive rate as the threshold sweeps from high to low. Each threshold gives one point. A very high threshold flags nothing: the point (0, 0). A very low threshold flags everything: the point (1, 1).

<figure>
<svg viewBox="0 0 320 270" width="320" role="img" aria-label="ROC curve for the example scores, a staircase from the bottom left to the top right that stays above the diagonal">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M60 20 L60 220 L260 220"/>
    <path d="M60 220 L260 20" stroke-dasharray="4 4" stroke-width="1"/>
    <path d="M60 220 L60 120 L93.3 120 L93.3 70 L160 70 L160 20 L260 20" stroke-width="2.5"/>
  </g>
  <g fill="currentColor">
    <circle cx="93.3" cy="70" r="4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13">
    <text x="160" y="255" text-anchor="middle">False positive rate</text>
    <text x="22" y="120" text-anchor="middle" transform="rotate(-90 22 120)">True positive rate</text>
    <text x="60" y="236" text-anchor="middle" font-size="12">0</text>
    <text x="260" y="236" text-anchor="middle" font-size="12">1</text>
    <text x="50" y="24" text-anchor="end" font-size="12">1</text>
    <text x="102" y="88" font-size="12">threshold 0.5</text>
    <text x="205" y="110" font-size="12">random</text>
    <text x="170" y="170" font-size="12">AUC = 0.833</text>
  </g>
</svg>
<figcaption>ROC curve for the ten example scores. The dashed diagonal is a model that scores at random. The dot is the 0.5 threshold: TPR 0.75, FPR 0.167.</figcaption>
</figure>

**AUC** (area under the ROC curve) summarizes the curve in one number between 0 and 1. It has a concrete meaning that is worth memorizing:

> AUC is the probability that a randomly chosen positive example gets a higher score than a randomly chosen negative example.

So 0.5 is random ranking, 1.0 is perfect ranking, and below 0.5 means the scores are backwards. In the example there are $4 \times 6 = 24$ positive-negative pairs, and the positive outranks the negative in 20 of them, so AUC is $20/24 \approx 0.833$. The code checks that the area and the pair count agree.

```python
def roc_curve(y_true, scores):
    order = np.argsort(-scores, kind="stable")        # highest score first
    y = np.asarray(y_true)[order]
    tps = np.concatenate([[0], np.cumsum(y)])         # true positives as the threshold drops
    fps = np.concatenate([[0], np.cumsum(1 - y)])
    return fps / fps[-1], tps / tps[-1]               # FPR, TPR


def auc_trapezoid(fpr, tpr):
    return float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2))


def auc_pairwise(y_true, scores):
    pos, neg = scores[y_true == 1], scores[y_true == 0]
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(wins / (len(pos) * len(neg)))


fpr, tpr = roc_curve(y_true, scores)
assert abs(auc_trapezoid(fpr, tpr) - 20 / 24) < 1e-12
assert abs(auc_pairwise(y_true, scores) - 20 / 24) < 1e-12
```

(This simple `roc_curve` assumes no tied scores. Library versions group ties into one step.)

Properties of AUC to know:

- It depends only on the **ranking** of the scores. Squaring every score, or any other increasing transformation, leaves it unchanged.
- It is **threshold-free**. It tells you how good the scores are, not how good any particular decision rule is.
- It does not change when you change the ratio of positives to negatives in the test set, because TPR and FPR are each computed within one class.

That last property is also its weakness. With 1 positive per 10,000 negatives, an FPR of 1% sounds excellent but means 100 false alarms for every real positive. ROC curves can look great on problems where the model is useless in practice.

### Precision-recall curves

For rare positives, plot **precision against recall** instead. Precision compares true positives with false positives directly, so it does feel the imbalance. The summary number is **average precision** (AP), the area under the PR curve, computed as the mean of the precision values at each rank where a positive appears.

```python
def average_precision(y_true, scores):
    order = np.argsort(-scores, kind="stable")
    y = np.asarray(y_true)[order]
    precision_at_k = np.cumsum(y) / np.arange(1, len(y) + 1)
    return float(np.sum(precision_at_k * y) / y.sum())


# Positives sit at ranks 1, 2, 4 and 7, so AP = (1/1 + 2/2 + 3/4 + 4/7) / 4.
assert abs(average_precision(y_true, scores) - (1 + 1 + 3 / 4 + 4 / 7) / 4) < 1e-12
```

The baseline differs from ROC: a random model's AP equals the fraction of positives in the data, not 0.5. An AP of 0.3 is poor if 25% of examples are positive and excellent if 0.1% are.

| | ROC-AUC | PR-AUC (average precision) |
|---|---|---|
| Axes | TPR vs FPR | Precision vs recall |
| Random baseline | 0.5 | Positive rate |
| Uses true negatives | Yes | No |
| Best when | Classes are balanced, or both classes matter | Positives are rare and are what you care about |

Metrics for whole ranked lists (NDCG, MAP, MRR) are in [Recommender systems](./recommender-systems#measuring-a-ranked-list).

### Log loss: are the probabilities any good?

AUC only looks at ranking. Sometimes you need the probabilities themselves to be right, for example to compute expected cost, or to combine the model with other signals. **Log loss** (binary cross-entropy) scores the predicted probability $p_i$ of the positive class:

$$
\text{LogLoss} = -\frac{1}{n} \sum_{i=1}^{n} \big[\, y_i \log p_i + (1 - y_i) \log (1 - p_i) \,\big]
$$

Each example contributes $-\log$ of the probability the model gave to what actually happened. Saying 0.99 and being right costs 0.01. Saying 0.01 and being wrong costs 4.6. Log loss punishes confident mistakes severely, and a single prediction of exactly 0 for something that happened costs infinity, which is why implementations clip probabilities.

```python
def log_loss(y_true, p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)))


assert round(log_loss(y_true, scores), 3) == 0.445
assert abs(log_loss(y_true, np.full(10, 0.5)) - np.log(2)) < 1e-12    # "I don't know" costs ln 2
assert round(log_loss(np.array([1]), np.array([0.01])), 2) == 4.61    # confident and wrong
```

Reference points: always predicting 0.5 gives $\ln 2 \approx 0.693$. A useful model should beat the log loss of always predicting the base rate.

Log loss is the training objective of logistic regression and neural network classifiers (see [Linear and logistic regression](./linear-models)). A model is **calibrated** if, among the examples where it says 70%, about 70% are positive. Two models can have identical AUC and very different calibration. A reliability diagram (predicted probability against observed frequency, in bins) shows this. The [Calibration](#calibration) section below shows how to measure and repair it.

### More than two classes

With $K$ classes the confusion matrix is $K \times K$, and precision, recall and F1 are computed per class (that class against the rest) and then averaged:

- **Macro average:** the plain mean over classes. Every class counts equally, so rare classes matter as much as common ones.
- **Micro average:** pool all the TP, FP and FN counts first, then compute. Every example counts equally, so common classes dominate. For single-label problems, micro-averaged F1 equals accuracy.
- **Weighted average:** the mean over classes weighted by class size.

Use macro when performance on rare classes matters.

## Regression metrics

For numeric targets, with errors $e_i = y_i - \hat{y}_i$:

| Metric | Formula | Notes |
|---|---|---|
| MSE | $\frac{1}{n}\sum e_i^2$ | Squared units. Penalizes large errors heavily. |
| RMSE | $\sqrt{\text{MSE}}$ | Same units as $y$. Still dominated by large errors. |
| MAE | $\frac{1}{n}\sum \lvert e_i \rvert$ | Same units as $y$. Robust to outliers. |
| $R^2$ | $1 - \dfrac{\sum e_i^2}{\sum (y_i - \bar{y})^2}$ | Fraction of variance explained, relative to predicting the mean. |

```python
def regression_metrics(y_true, y_pred):
    err = y_true - y_pred
    mse = float(np.mean(err ** 2))
    mae = float(np.mean(np.abs(err)))
    r2 = float(1 - np.sum(err ** 2) / np.sum((y_true - y_true.mean()) ** 2))
    return {"mse": mse, "rmse": mse ** 0.5, "mae": mae, "r2": r2}


m = regression_metrics(np.array([3.0, 5.0, 2.0, 7.0]), np.array([2.5, 5.0, 4.0, 8.0]))
assert m["mse"] == 1.3125 and m["mae"] == 0.875
assert round(m["rmse"], 3) == 1.146 and round(m["r2"], 3) == 0.644
assert m["rmse"] >= m["mae"]          # always true
```

**RMSE versus MAE.** RMSE is always at least as large as MAE, and the gap grows when a few errors are much bigger than the rest. In the example, one error of 2 contributes 4 of the 5.25 total squared error. Choose RMSE when large errors are disproportionately bad (a delivery estimate that is an hour off is more than twice as bad as one that is 30 minutes off). Choose MAE when all errors cost in proportion to their size, or when the data has outliers you do not want to chase. There is also a deeper link: minimizing squared error makes a model predict the conditional **mean**, and minimizing absolute error makes it predict the conditional **median**.

**$R^2$** is 1 for perfect predictions, 0 for a model no better than predicting the mean, and negative for a model that is worse than that, which happens on test data more often than people expect. On training data, $R^2$ never decreases when you add a feature, so it cannot be used to compare models of different sizes without held-out data.

Forecast-specific metrics (MAPE, sMAPE, MASE and pinball loss) are in [Time series and forecasting](./time-series#point-forecast-metrics).

## Cross-validation

A single validation split has two problems when data is limited: the estimate is noisy because it depends on which rows landed in the split, and the rows held out are not used for training. **k-fold cross-validation** fixes both.

1. Shuffle the data and cut it into $k$ equal folds.
2. For each fold: train on the other $k - 1$ folds and evaluate on this one.
3. Average the $k$ scores.

<figure>
<svg viewBox="0 0 420 170" width="420" role="img" aria-label="Five-fold cross-validation: in each of five rounds a different fifth of the data is the validation fold">
  <g fill="none" stroke="currentColor" stroke-width="1.2">
    <g id="cvrow"><rect x="80" y="14" width="60" height="20"/><rect x="140" y="14" width="60" height="20"/><rect x="200" y="14" width="60" height="20"/><rect x="260" y="14" width="60" height="20"/><rect x="320" y="14" width="60" height="20"/></g>
    <use href="#cvrow" y="28"/><use href="#cvrow" y="56"/><use href="#cvrow" y="84"/><use href="#cvrow" y="112"/>
  </g>
  <g fill="currentColor" fill-opacity="0.45">
    <rect x="80" y="14" width="60" height="20"/><rect x="140" y="42" width="60" height="20"/><rect x="200" y="70" width="60" height="20"/><rect x="260" y="98" width="60" height="20"/><rect x="320" y="126" width="60" height="20"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="70" y="29" text-anchor="end">Round 1</text><text x="70" y="57" text-anchor="end">Round 2</text><text x="70" y="85" text-anchor="end">Round 3</text><text x="70" y="113" text-anchor="end">Round 4</text><text x="70" y="141" text-anchor="end">Round 5</text>
    <text x="230" y="164" text-anchor="middle">Shaded: validation fold. White: training folds.</text>
  </g>
</svg>
<figcaption>Five-fold cross-validation. Every row is used for validation exactly once and for training four times.</figcaption>
</figure>

Here it is from scratch, used for its main job: choosing a hyperparameter. The data has 60 rows and 40 features, so unregularized least squares overfits badly, and cross-validation finds a good ridge penalty.

```python
def k_fold_indices(n, k, rng):
    folds = np.array_split(rng.permutation(n), k)
    for i in range(k):
        train = np.concatenate([folds[j] for j in range(k) if j != i])
        yield train, folds[i]


def ridge_fit(X, y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)


def cv_mse(X, y, lam, k=5, seed=0):
    rng = np.random.default_rng(seed)       # same folds for every lam: a fair comparison
    fold_scores = []
    for train, val in k_fold_indices(len(y), k, rng):
        w = ridge_fit(X[train], y[train], lam)
        fold_scores.append(np.mean((X[val] @ w - y[val]) ** 2))
    return float(np.mean(fold_scores))


rng = np.random.default_rng(3)
X = rng.normal(size=(60, 40))
w_true = np.zeros(40)
w_true[:5] = [2, -1, 1.5, 0.5, -2]
y = X @ w_true + rng.normal(0, 1.0, 60)

lams = [0.0001, 0.1, 1, 10, 100, 1000]
cv_scores = {lam: cv_mse(X, y, lam) for lam in lams}
# {0.0001: 11.8, 0.1: 7.5, 1: 4.0, 10: 3.7, 100: 8.7, 1000: 15.8}
best = min(cv_scores, key=cv_scores.get)
assert best == 10
assert cv_scores[0.0001] > 2 * cv_scores[best]      # too little regularization: overfits
assert cv_scores[1000] > 2 * cv_scores[best]        # too much: underfits
```

The scores trace the U-shaped curve from the previous chapter, this time against regularization strength.

### Choosing k and the variants

| Variant | What it does | When to use |
|---|---|---|
| k-fold, $k = 5$ or $10$ | The default | Most problems |
| Stratified k-fold | Keeps the class ratio the same in every fold | Classification, especially imbalanced |
| Leave-one-out (LOOCV) | $k = n$: each row is its own fold | Very small datasets. Costs $n$ trainings |
| Group k-fold | Keeps all rows from one group (user, patient) in one fold | Rows are not independent |
| Time-series split | Always trains on the past and validates on the future | Anything ordered in time |
| Nested CV | An outer loop estimates error, an inner loop tunes hyperparameters | An honest error estimate for a tuned model |

Larger $k$ means each model trains on more of the data, so the estimate is less pessimistic, but it costs more compute and the fold scores become more correlated. Five and ten are the conventional compromises.

### Rules that keep cross-validation honest

- **Everything that learns from data goes inside the loop.** Scaling, imputation, feature selection and encoding must be fitted on the training folds only, then applied to the validation fold. Fitting them on all the data first is [leakage](./features-and-dimensionality#data-leakage).
- **The CV score of the best hyperparameter is optimistic.** You picked the winner of a noisy contest. Keep a separate test set, or use nested CV, for the final number.
- **Never shuffle time series.** Random folds let the model train on the future.
- **After choosing hyperparameters, retrain on all the training data** with those settings. The $k$ models from the folds are thrown away.

For ordered data, rolling-origin backtesting is built in [Time series and forecasting](./time-series#time-based-splits-and-rolling-origin-backtesting).

## Calibration

The log loss section defined a **calibrated** model: among the cases where it says 70%, about 70% turn out positive. Formally, $P(y = 1 \mid \hat{p} = q) = q$ for every value $q$ the model outputs. Calibration matters whenever the number itself is used and not only the order: expected cost ($p \times$ loss), a triage rule such as "call anyone above 20% risk", or a product of several models' probabilities.

Ranking metrics cannot see it. AUC depends only on the order of the scores, so replacing every probability $p$ with $p^3$ (or any other increasing function) leaves AUC unchanged while making the numbers badly wrong. Calibration and ranking are separate properties and need separate measurements.

### Reliability diagrams

To check calibration, group the predictions into bins by predicted probability (0 to 0.1, 0.1 to 0.2, and so on). For each bin plot the mean prediction on the x-axis and the fraction of positives actually observed on the y-axis. A calibrated model lies on the diagonal.

<figure>
<svg viewBox="0 0 340 300" width="340" role="img" aria-label="Reliability diagram with the diagonal of perfect calibration, a flatter curve for an overconfident model and an S-shaped curve for an underconfident model">
  <g fill="none" stroke="currentColor">
    <path d="M60 10 L60 250 L300 250" stroke-width="1.5"/>
    <path d="M60 250 L300 10" stroke-width="1" stroke-dasharray="6 4"/>
    <path d="M64.8 208.2 L74.4 190.1 L84.0 179.6 L93.6 171.7 L103.2 165.3 L112.8 159.7 L122.4 154.7 L132.0 150.1 L141.6 145.8 L151.2 141.7 L160.8 137.7 L170.4 133.8 L180.0 130.0 L189.6 126.2 L199.2 122.3 L208.8 118.3 L218.4 114.2 L228.0 109.9 L237.6 105.3 L247.2 100.3 L256.8 94.7 L266.4 88.3 L276.0 80.4 L285.6 69.9 L295.2 51.8" stroke-width="2.5"/>
    <path d="M64.8 250.0 L74.4 249.8 L84.0 249.0 L93.6 247.5 L103.2 244.7 L112.8 240.3 L122.4 233.6 L132.0 224.2 L141.6 211.6 L151.2 195.5 L160.8 175.9 L170.4 153.7 L180.0 130.0 L189.6 106.3 L199.2 84.1 L208.8 64.5 L218.4 48.4 L228.0 35.8 L237.6 26.4 L247.2 19.7 L256.8 15.3 L266.4 12.5 L276.0 11.0 L285.6 10.2 L295.2 10.0" stroke-width="1.5" stroke-dasharray="2 3"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13">
    <text x="180" y="290" text-anchor="middle">Predicted probability</text>
    <text x="22" y="130" text-anchor="middle" transform="rotate(-90 22 130)">Observed frequency</text>
    <text x="60" y="266" text-anchor="middle" font-size="12">0</text>
    <text x="300" y="266" text-anchor="middle" font-size="12">1</text>
    <text x="50" y="14" text-anchor="end" font-size="12">1</text>
    <text x="215" y="144" font-size="12">overconfident</text>
    <text x="205" y="40" text-anchor="end" font-size="12">underconfident</text>
  </g>
</svg>
<figcaption>A reliability diagram. The dashed diagonal is perfect calibration. The thick curve is flatter than the diagonal: predictions of 0.9 come true about 70% of the time. The dotted S-shaped curve is the opposite distortion.</figcaption>
</figure>

Read the curve against the diagonal. Below the diagonal, the model predicts more than happens. A curve **flatter** than the diagonal (above it on the left, below on the right) is **overconfident**: its predictions are more extreme than reality, and they should be pulled toward the middle. A curve **steeper** than the diagonal, the S shape, is **underconfident**: the model hedges near 0.5 on cases that are in fact nearly certain. A curve that sits entirely above or below the diagonal means the overall base rate is wrong.

### Expected calibration error and the Brier score

**Expected calibration error (ECE)** compresses the diagram into one number: the average gap between the curve and the diagonal, weighted by how many predictions fall in each bin. With $B$ bins, $n_b$ predictions in bin $b$, mean prediction $\operatorname{conf}(b)$ and observed positive rate $\operatorname{freq}(b)$:

$$
\text{ECE} = \sum_{b=1}^{B} \frac{n_b}{n} \,\bigl\lvert \operatorname{freq}(b) - \operatorname{conf}(b) \bigr\rvert
$$

ECE is easy to read (0.05 means predictions are off by five points on average), and it has blind spots you must know:

- **It depends on the binning.** More bins means fewer examples per bin, and the noise in each bin's observed rate is counted as miscalibration, so the estimate rises with $B$ even for a perfect model. Always compare models with the same bins.
- **Equal-width bins waste resolution.** On a rare-event problem nearly every prediction lands in the first bin. **Equal-mass** bins (cut at quantiles of the predictions, so each bin holds the same count) spend the bins where the data is.
- **Errors can cancel inside a bin.** If half of a bin is too high and half too low, the bin looks perfect.
- **It ignores usefulness.** A model that predicts the base rate for everyone has an ECE of zero and says nothing about anyone.

The **Brier score**, the mean squared error of the probabilities, $\frac{1}{n}\sum_i (p_i - y_i)^2$, covers that last gap. It splits exactly, when predictions are grouped by value, into three parts:

$$
\text{Brier} = \underbrace{\text{reliability}}_{\text{calibration error}} - \underbrace{\text{resolution}}_{\text{how far groups differ from the base rate}} + \underbrace{\bar{y}(1 - \bar{y})}_{\text{uncertainty}}
$$

Reliability is a squared version of ECE. Resolution rewards separating high-risk from low-risk cases. The base-rate predictor has perfect reliability and zero resolution, so its Brier score equals the uncertainty term, the worst a calibrated model can do. Like log loss, the Brier score is a proper scoring rule: its expected value is best when you report your true belief.

```python
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def logit(p):
    return np.log(p / (1 - p))


def calibration_bins(y, p, n_bins=10, equal_mass=False):
    """Per-bin (count, mean prediction, observed positive rate), skipping empty bins."""
    if equal_mass:
        edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    else:
        edges = np.linspace(0, 1, n_bins + 1)
    which = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
    return [(int(np.sum(which == b)), float(p[which == b].mean()), float(y[which == b].mean()))
            for b in range(n_bins) if np.any(which == b)]


def ece(y, p, n_bins=10, equal_mass=False):
    bins = calibration_bins(y, p, n_bins, equal_mass)
    return sum(n_b * abs(freq - conf) for n_b, conf, freq in bins) / len(y)


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def brier_decomposition(y, p):
    base, reliability, resolution = y.mean(), 0.0, 0.0
    for value in np.unique(p):                       # one group per distinct prediction
        group = p == value
        reliability += group.sum() * (value - y[group].mean()) ** 2
        resolution += group.sum() * (y[group].mean() - base) ** 2
    return reliability / len(y), resolution / len(y), base * (1 - base)


def make_scores(n, seed):
    """Labels drawn from known probabilities, plus two distorted versions of those probabilities."""
    rng = np.random.default_rng(seed)
    true_logit = rng.normal(-1.0, 1.5, n)
    y = (rng.random(n) < sigmoid(true_logit)).astype(float)
    return y, sigmoid(true_logit), sigmoid(2.5 * true_logit), sigmoid(true_logit) ** 3


y_cal, p_true_cal, p_over_cal, p_cube_cal = make_scores(3000, seed=0)    # for fitting calibrators
y_te, p_true_te, p_over_te, p_cube_te = make_scores(3000, seed=1)        # for judging them

# Three models with the same ranking, hence the same AUC, and very different calibration.
assert auc_pairwise(y_te, p_true_te) == auc_pairwise(y_te, p_over_te) == auc_pairwise(y_te, p_cube_te)
assert ece(y_te, p_true_te) < 0.02           # 0.015: sampling noise only
assert ece(y_te, p_over_te) > 0.10           # 0.123: logits 2.5 times too large (overconfident)
assert ece(y_te, p_cube_te) > 0.20           # 0.211: every probability far too low

# Overconfidence in one bin: predictions above 0.9 average 0.96 and come true 81% of the time.
n_top, conf_top, freq_top = calibration_bins(y_te, p_over_te)[-1]
assert round(conf_top, 2) == 0.96 and round(freq_top, 2) == 0.81

# Blind spots: the base-rate predictor has zero ECE, and more bins inflate ECE for a perfect model.
base_rate = np.full(len(y_te), y_te.mean())
assert ece(y_te, base_rate) < 1e-12 and brier(y_te, base_rate) > brier(y_te, p_true_te)
assert ece(y_te, p_true_te, n_bins=200) > 4 * ece(y_te, p_true_te, n_bins=10)

rounded = np.round(p_over_te, 1)
reliability, resolution, uncertainty = brier_decomposition(y_te, rounded)
assert abs(reliability - resolution + uncertainty - brier(y_te, rounded)) < 1e-12
```

### Why models come out miscalibrated

A model is calibrated only if its training objective pushes it to be, and only on data like its training data.

- **Margin-based models.** An SVM's score is a distance from a boundary, not a probability, and squashing it into the unit interval typically gives the S-shaped, underconfident curve. Niculescu-Mizil and Caruana (2005) found the same shape for boosted trees. Bagged trees and random forests rarely output values near 0 or 1, because that would need every tree to agree.
- **Naive Bayes** errs the other way. It multiplies the evidence from features as if they were independent (see [Naive Bayes](./svm-and-knn#naive-bayes)), so correlated features are counted several times and probabilities pile up near 0 and 1.
- **Modern neural networks** are usually overconfident. Guo et al. (2017) tied this to the choices that made networks accurate: depth, width, batch normalization and light weight decay. One mechanism is that once the training examples are classified correctly, log loss can still be lowered by scaling the logits up, which buys confidence without accuracy. The fix they recommend is below.
- **Resampling and class weights** change the base rate the model sees, which shifts every probability. The next section derives the exact shift.

Logistic regression trained on log loss without heavy regularization is typically close to calibrated, which is why it serves as the repair tool.

### Fixing calibration after training

Post-hoc calibration learns a function $g$ that maps the model's score $s$ to a better probability, using a held-out **calibration set**. The model itself is left alone.

**Platt scaling** fits a one-feature logistic regression on the score: $g(s) = \sigma(a s + b)$. To see what this can repair, suppose the scores of positives and of negatives are each Gaussian with the same variance $\tau^2$ and means $m_1$ and $m_0$. Bayes' rule gives the true log-odds as the log-likelihood ratio plus the prior log-odds, and the quadratic terms cancel:

$$
\log \frac{P(y = 1 \mid s)}{P(y = 0 \mid s)} = \frac{m_1 - m_0}{\tau^2}\, s \;-\; \frac{m_1^2 - m_0^2}{2\tau^2} + \log\frac{\pi}{1 - \pi}
$$

That is a straight line in $s$, exactly the family Platt scaling fits. So with $s$ taken as the model's logit, the slope $a$ repairs a logit scale that is uniformly too large or too small (over- or underconfidence), and the intercept $b$ repairs a wrong base rate. It cannot repair a distortion that is not a straight line in log-odds, and since $g$ is strictly increasing when $a > 0$ it never changes the ranking, so it cannot improve AUC either. With two parameters it needs little data.

**Isotonic regression** assumes only that $g$ is non-decreasing. It finds the monotone step function closest to the labels in squared error, using the **pool-adjacent-violators (PAV)** algorithm: sort the calibration examples by score, start with each label (0 or 1) as its own block, and whenever a block's mean is lower than the block before it, merge the two into one block holding their combined mean. Each merge removes a block, so with a stack the pass after sorting is $O(n)$ time and space. Isotonic regression can fix any monotone distortion, but it has as many free parameters as blocks, so it overfits small calibration sets (the scikit-learn guide suggests roughly a thousand examples or more), and its flat steps create ties that can move AUC slightly.

**Temperature scaling** is the multiclass version for networks: divide all logits by one learned number $T$ before the softmax, $\operatorname{softmax}(z / T)$, choosing $T$ to minimize log loss on the calibration set. $T > 1$ softens overconfident predictions. Dividing by a positive constant does not change which logit is largest, so accuracy is untouched. It is Platt scaling with one shared slope and no intercept.

```python
def fit_logistic(X, y, sample_weight=None, iters=25):
    """Logistic regression by Newton's method. Returns (weights, intercept)."""
    A = np.column_stack([X, np.ones(len(y))])
    w = np.ones(len(y)) if sample_weight is None else sample_weight
    theta = np.zeros(A.shape[1])
    for _ in range(iters):
        p = sigmoid(A @ theta)
        grad = A.T @ (w * (p - y))
        hess = (A * (w * p * (1 - p))[:, None]).T @ A
        theta -= np.linalg.solve(hess + 1e-9 * np.eye(len(theta)), grad)
    return theta[:-1], float(theta[-1])


def platt_fit(score, y):
    (a,), b = fit_logistic(score[:, None], y)
    return float(a), b


def pav(y):
    """Pool adjacent violators: the non-decreasing sequence closest to y in squared error."""
    blocks = []                                   # each block: [sum, length]
    for value in y:
        blocks.append([value, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            total, length = blocks.pop()          # violation: merge the last two blocks
            blocks[-1][0] += total
            blocks[-1][1] += length
    return np.concatenate([np.full(length, total / length) for total, length in blocks])


def isotonic_brute_force(y):
    """The known closed form: fit[i] = max over a <= i of min over b >= i of mean(y[a..b])."""
    n = len(y)
    return np.array([max(min(np.mean(y[a:b + 1]) for b in range(i, n)) for a in range(i + 1))
                     for i in range(n)])


def isotonic_fit(score, y):
    order = np.argsort(score, kind="stable")
    return score[order], pav(y[order])


def isotonic_apply(model, score):
    xs, values = model
    return np.interp(score, xs, values)           # interpolate between the fitted steps


assert np.allclose(pav(np.array([1.0, 3.0, 2.0, 4.0, 3.5, 0.0])), [1, 2.5, 2.5, 2.5, 2.5, 2.5])
pav_rng = np.random.default_rng(0)
for _ in range(50):
    labels_01 = pav_rng.integers(0, 2, 12).astype(float)
    assert np.allclose(pav(labels_01), isotonic_brute_force(labels_01))

# Overconfident logits are a straight-line distortion: Platt scaling undoes it almost exactly.
a, b = platt_fit(logit(p_over_cal), y_cal)
assert abs(a - 1 / 2.5) < 0.03 and abs(b) < 0.1                  # a = 0.38, the inverse of the 2.5
p_platt = sigmoid(a * logit(p_over_te) + b)
assert ece(y_te, p_platt) < 0.02 < 0.10 < ece(y_te, p_over_te)
assert auc_pairwise(y_te, p_platt) == auc_pairwise(y_te, p_over_te)   # monotone map: same ranking

# Cubed probabilities are not a straight line in log-odds: Platt helps, isotonic does better.
a3, b3 = platt_fit(logit(p_cube_cal), y_cal)
ece_platt_cube = ece(y_te, sigmoid(a3 * logit(p_cube_te) + b3))
p_iso = isotonic_apply(isotonic_fit(p_cube_cal, y_cal), p_cube_te)
assert ece(y_te, p_iso) < ece_platt_cube < 0.03 < 0.20 < ece(y_te, p_cube_te)   # 0.009, 0.026, 0.211
assert abs(auc_pairwise(y_te, p_iso) - auc_pairwise(y_te, p_cube_te)) < 0.005   # ties: tiny change

# With only 50 calibration examples the flexible method is the worse one.
few = slice(0, 50)
a_few, b_few = platt_fit(logit(p_cube_cal[few]), y_cal[few])
iso_few = isotonic_apply(isotonic_fit(p_cube_cal[few], y_cal[few]), p_cube_te)
assert brier(y_te, sigmoid(a_few * logit(p_cube_te) + b_few)) < brier(y_te, iso_few)
```

Temperature scaling on a synthetic five-class "network" whose logits are three times too large:

```python
def softmax_rows(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def multiclass_log_loss(logits, labels):
    return float(-np.mean(np.log(softmax_rows(logits)[np.arange(len(labels)), labels])))


def fit_temperature(logits, labels):
    lo, hi = np.log(0.05), np.log(20.0)          # ternary search on log T (the loss has one minimum)
    for _ in range(60):
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if multiclass_log_loss(logits / np.exp(m1), labels) < multiclass_log_loss(logits / np.exp(m2), labels):
            hi = m2
        else:
            lo = m1
    return float(np.exp((lo + hi) / 2))


temp_rng = np.random.default_rng(2)
true_logits = temp_rng.normal(0, 1.5, (4000, 5))
class_labels = np.array([temp_rng.choice(5, p=q) for q in softmax_rows(true_logits)])
net_logits = 3.0 * true_logits                                   # an overconfident network
T = fit_temperature(net_logits[:2000], class_labels[:2000])      # fit on the first half
held_logits, held_labels = net_logits[2000:], class_labels[2000:]

assert abs(T - 3.0) < 0.15
accuracy = np.mean(held_logits.argmax(axis=1) == held_labels)                        # 0.56
assert softmax_rows(held_logits).max(axis=1).mean() > accuracy + 0.2                 # confidence 0.82
assert abs(softmax_rows(held_logits / T).max(axis=1).mean() - accuracy) < 0.02       # now 0.56
assert np.array_equal((held_logits / T).argmax(axis=1), held_logits.argmax(axis=1))  # same predictions
assert multiclass_log_loss(held_logits / T, held_labels) < multiclass_log_loss(held_logits, held_labels)
```

### Choosing a method, and what calibration cannot do

| Method | Parameters | Fixes | Use when |
|---|---|---|---|
| Platt scaling | 2 | Straight-line distortion in log-odds | Small calibration sets, S-shaped or uniformly over- or underconfident curves |
| Isotonic regression | Up to one per example | Any monotone distortion | Thousands of calibration examples, irregular curves |
| Temperature scaling | 1 | Uniformly scaled logits | Multiclass neural networks |

Two rules apply to all of them. First, **fit the calibrator on data the model did not train on.** On its own training data a flexible model looks more confident and more correct than it will be on new data, so a calibrator fitted there learns the wrong correction. Use a separate split or cross-validated predictions, and keep the test set separate from both. Second, **calibration is a statement about one distribution.** If the base rate or the mix of inputs drifts after deployment, a calibrated model stops being calibrated even when its ranking survives, so reliability belongs on the monitoring dashboard next to accuracy.

Calibration does not survive a change in the data; what to do then is covered in [Robustness and uncertainty](./robustness-and-uncertainty#distribution-shift-precisely).

## Imbalanced data

When one class is rare (fraud, disease, churn, defects) the usual advice is to "fix the imbalance". Before doing anything, ask what is broken.

### Is there a problem at all?

A model trained on log loss with 2% positives learns to output small probabilities, which is correct: most cases are unlikely to be positive. Its **ranking** is often perfectly good. What fails is the habit of cutting at 0.5: almost no example reaches a 50% probability, so the model flags almost nothing and recall is near zero. That is a threshold problem, and it is fixed without touching the training data.

Real problems do exist. With very few positives in absolute terms (dozens, not thousands) the model has little to learn from, and no reweighting creates information. Minibatch training can see whole batches with no positives. And a model with limited capacity may spend it on the easy majority. The remedies below address these to different degrees, and all of them interact with [calibration](#calibration).

### Threshold moving

If the probabilities are calibrated, the best threshold follows from the costs. Let a false positive cost $c_{FP}$ and a false negative cost $c_{FN}$, with correct decisions costing nothing. For a case with probability $p$, flagging it costs $(1 - p)\,c_{FP}$ on average and not flagging it costs $p\,c_{FN}$. Flag when the first is smaller:

$$
(1 - p)\,c_{FP} < p\,c_{FN} \quad\Longleftrightarrow\quad p > t^\ast = \frac{c_{FP}}{c_{FP} + c_{FN}}
$$

Equal costs give 0.5. If a missed fraud costs 20 times a false alarm, $t^\ast = 1/21 \approx 0.048$: flag anything with more than about a 5% chance. Nothing about the class balance appears in the formula. The balance is already inside $p$.

When costs are hard to state, choose the threshold on a validation set to meet an operating constraint instead: the highest recall with precision of at least 0.9, or the top 500 cases a review team can handle per day.

### Class weights and resampling

The other family of fixes changes what the model trains on.

- **Class weights** multiply each positive example's loss by a weight $w > 1$.
- **Random oversampling** duplicates positives until the classes are balanced.
- **Random undersampling** discards negatives, keeping each with probability $\beta < 1$.

All three do the same thing to the target of learning: they change the class prior and leave everything else alone. By Bayes' rule the odds of a positive at input $x$ factor into a likelihood ratio and the prior odds:

$$
\frac{P(y = 1 \mid x)}{P(y = 0 \mid x)} = \frac{p(x \mid y = 1)}{p(x \mid y = 0)} \cdot \frac{\pi}{1 - \pi}
$$

Dropping negatives at random does not change what negatives look like, so the likelihood ratio is untouched. Only the prior odds change, from $\pi / (1 - \pi)$ to $\pi / (\beta (1 - \pi))$. Writing $p_s$ for the probability under the resampled distribution:

$$
\frac{p_s}{1 - p_s} = \frac{1}{\beta} \cdot \frac{p}{1 - p}
\qquad\text{so}\qquad
\operatorname{logit}(p_s) = \operatorname{logit}(p) + \log\frac{1}{\beta}
$$

Every log-odds is shifted by the same constant. Weighting positives by $w$, or duplicating each one $w$ times, is the same shift with $w = 1/\beta$. Three consequences follow.

**The probabilities are no longer calibrated.** A model trained on balanced data predicts as if half the world were positive. Solving the odds equation for $p$ gives the **prior-shift correction**:

$$
p = \frac{\beta\, p_s}{\beta\, p_s + 1 - p_s}
$$

More generally, to move from a training prior $\pi_s$ to a deployment prior $\pi$, multiply the odds by $\frac{\pi}{1 - \pi} \big/ \frac{\pi_s}{1 - \pi_s}$. The same formula repairs a model deployed where the base rate differs from training.

**Rebalancing is threshold moving in disguise.** Cutting the resampled model at 0.5 means $p_s / (1 - p_s) > 1$, which is $p / (1 - p) > \beta$, or $p > \beta / (1 + \beta)$ on the original scale. For a model flexible enough to fit either distribution, balancing the data and keeping 0.5 gives the same decisions as leaving the data alone and lowering the threshold. That is why resampling so often fails to improve AUC: the ranking was never the problem.

**The three differ in variance and cost, not in what they aim at.** Undersampling throws away data, so the fit is noisier, but training is far cheaper, which is the right trade when there are millions of redundant negatives. Oversampling keeps everything but trains on duplicates, which costs more and invites a flexible model to memorize the repeated points. Class weights equal oversampling in expectation without the extra rows. Reweighting changes more than the intercept only when the model is too simple to fit both regions well, since it then moves capacity toward the minority class; that is the case where it can change the ranking, for better or worse.

```python
imb_rng = np.random.default_rng(4)
n_imb = 200_000
X_imb = imb_rng.normal(size=(n_imb, 2))
p_imb = sigmoid(X_imb @ np.array([1.5, -1.0]) - 5.0)          # true probabilities, 2.6% positive
y_imb = (imb_rng.random(n_imb) < p_imb).astype(float)

w_full, b_full = fit_logistic(X_imb, y_imb)

beta = 0.05                                                    # keep 1 negative in 20
keep = (y_imb == 1) | (imb_rng.random(n_imb) < beta)
w_under, b_under = fit_logistic(X_imb[keep], y_imb[keep])      # 14,860 rows, 34% positive
w_weighted, b_weighted = fit_logistic(X_imb, y_imb, sample_weight=np.where(y_imb == 1, 1 / beta, 1.0))

# Same slopes, intercept shifted by log(1 / beta) = 3.0, for undersampling and for class weights.
assert np.allclose(w_under, w_full, atol=0.05) and np.allclose(w_weighted, w_full, atol=0.05)
assert abs((b_under - b_full) - np.log(1 / beta)) < 0.05
assert abs((b_weighted - b_full) - np.log(1 / beta)) < 0.05


def prior_shift(p_s, odds_ratio):
    """Multiply the odds of every prediction by odds_ratio."""
    return odds_ratio * p_s / (odds_ratio * p_s + 1 - p_s)


X_new = imb_rng.normal(size=(50_000, 2))                       # fresh data at the true base rate
p_new = sigmoid(X_new @ np.array([1.5, -1.0]) - 5.0)
y_new = (imb_rng.random(50_000) < p_new).astype(float)
p_under = sigmoid(X_new @ w_under + b_under)
p_fixed = prior_shift(p_under, beta)

assert p_under.mean() > 8 * y_new.mean()                       # predicts 20.7% on average. Truth: 2.6%
assert abs(p_fixed.mean() - y_new.mean()) < 0.002
assert ece(y_new, p_under, equal_mass=True) > 0.15
assert ece(y_new, p_fixed, equal_mass=True) < 0.005            # calibration recovered
head = slice(0, 6000)                                          # the correction is monotone: same AUC
assert auc_pairwise(y_new[head], p_under[head]) == auc_pairwise(y_new[head], p_fixed[head])

# Undersampled model at 0.5 and full-data model at beta / (1 + beta): the same operating point.
recall_full_default = np.mean(sigmoid(X_new @ w_full + b_full)[y_new == 1] >= 0.5)
recall_full_moved = np.mean(sigmoid(X_new @ w_full + b_full)[y_new == 1] >= beta / (1 + beta))
recall_under = np.mean(p_under[y_new == 1] >= 0.5)
assert recall_full_default < 0.1                               # 0.075: the "imbalance problem"
assert recall_full_moved > 0.65 and abs(recall_full_moved - recall_under) < 0.02   # both 0.71
```

And threshold moving with costs, using the true probabilities as a perfectly calibrated model:

```python
c_fp, c_fn = 1.0, 20.0
t_star = c_fp / (c_fp + c_fn)


def expected_cost(p, t):
    return float(np.sum(np.where(p >= t, (1 - p) * c_fp, p * c_fn)))


def realized_cost(y, p, t):
    flagged = p >= t
    return float(np.sum(flagged & (y == 0)) * c_fp + np.sum(~flagged & (y == 1)) * c_fn)


assert all(expected_cost(p_new, t_star) <= expected_cost(p_new, t) for t in np.linspace(0.005, 0.995, 199))
assert realized_cost(y_new, p_new, t_star) < 0.6 * realized_cost(y_new, p_new, 0.5)    # 13,313 vs 23,882
# The rule assumes calibration. The uncorrected undersampled model, cut at t_star, is worse than flagging nothing.
assert realized_cost(y_new, p_under, t_star) > realized_cost(y_new, p_new, 2.0)        # 34,030 vs 25,740
assert realized_cost(y_new, p_fixed, t_star) < 0.6 * realized_cost(y_new, p_new, 0.5)  # corrected: 13,214
```

### SMOTE

**SMOTE** (synthetic minority oversampling technique, Chawla et al., 2002) avoids exact duplicates. For a minority point $x$, pick one of its $k$ nearest minority neighbors $x'$ and create a synthetic positive somewhere on the segment between them: $x + u\,(x' - x)$ with $u$ uniform on $[0, 1]$. The minority class becomes a filled-in region instead of a set of repeated points, which can help trees and nearest-neighbor models on low-dimensional, continuous features where the minority class forms coherent clumps.

Its problems are worth knowing because SMOTE is often applied by reflex:

- **It invents data along straight lines.** If the classes overlap, or the minority class comes in separate clumps, the segment between two positives can pass through majority territory, and the synthetic points there are label noise. Interpolating categorical or integer features produces values that mean nothing.
- **It shrinks the minority class's spread.** A point between two samples is closer to the center than they are, so synthetic data has lower variance than the real minority class (the code checks this).
- **High dimensions.** Blagus and Lusa (2013) found that with many features SMOTE gave little or no benefit for most classifiers they tried, and that it biases k-NN toward the minority class unless variables are selected first. Nearest neighbors are a weak notion in high dimensions (see [the curse of dimensionality](./svm-and-knn#the-curse-of-dimensionality)).
- **It miscalibrates like any resampling.** In a study with logistic regression, van den Goorbergh et al. (2022) found that undersampling, oversampling and SMOTE all produced strongly overestimated risks and none improved AUC over the untouched data.

```python
def smote(X_min, n_new, k, rng):
    sq = ((X_min[:, None, :] - X_min[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(sq, np.inf)
    neighbors = np.argsort(sq, axis=1)[:, :k]                  # k nearest minority neighbors
    base = rng.integers(len(X_min), size=n_new)
    partner = neighbors[base, rng.integers(k, size=n_new)]
    u = rng.random((n_new, 1))
    return X_min[base] + u * (X_min[partner] - X_min[base])


smote_rng = np.random.default_rng(6)
minority = smote_rng.normal(size=(200, 2))
synthetic = smote(minority, 2000, k=5, rng=smote_rng)
assert np.all(synthetic.min(axis=0) >= minority.min(axis=0)) and np.all(synthetic.max(axis=0) <= minority.max(axis=0))
assert np.all(synthetic.var(axis=0) < minority.var(axis=0))    # less spread than the real points
```

### Resample inside the folds, evaluate on the real distribution

Resampling is a step that learns from data, so the [cross-validation rules](#rules-that-keep-cross-validation-honest) apply: split first, then resample **only the training part** of each fold. Oversampling before splitting puts copies of the same positive (or SMOTE points interpolated from it) on both sides of the split, and the model is graded on rows it has memorized. This is the same [leakage](./features-and-dimensionality#data-leakage) as fitting a scaler on all the data, and usually far larger. Below, the labels are pure noise, so nothing can be learned, yet oversampling first reports perfect recall.

```python
def one_nn_hits(X_tr, y_tr, X_va, y_va):
    sq = ((X_va[:, None, :] - X_tr[None, :, :]) ** 2).sum(axis=2)
    pred = y_tr[sq.argmin(axis=1)]
    return int(np.sum(pred[y_va == 1] == 1)), int(np.sum(y_va == 1))


def oversample_minority(X, y, rng):
    pos = np.flatnonzero(y == 1)
    extra = rng.choice(pos, size=int(np.sum(y == 0)) - len(pos))
    idx = np.concatenate([np.arange(len(y)), extra])
    return X[idx], y[idx]


def cv_recall_1nn(X, y, rng, oversample_inside):
    hits = total = 0
    for train, val in k_fold_indices(len(y), 5, rng):
        X_tr, y_tr = oversample_minority(X[train], y[train], rng) if oversample_inside else (X[train], y[train])
        h, t = one_nn_hits(X_tr, y_tr, X[val], y[val])
        hits, total = hits + h, total + t
    return hits / total


noise_rng = np.random.default_rng(5)
X_noise = noise_rng.normal(size=(400, 5))
y_noise = (noise_rng.random(400) < 0.1).astype(int)            # labels unrelated to the features

X_leaky, y_leaky = oversample_minority(X_noise, y_noise, noise_rng)        # wrong: before splitting
assert cv_recall_1nn(X_leaky, y_leaky, noise_rng, oversample_inside=False) > 0.95
assert cv_recall_1nn(X_noise, y_noise, noise_rng, oversample_inside=True) < 0.2   # the honest answer
```

The validation and test folds must keep the **natural class ratio**. Precision depends on prevalence, so precision measured on a balanced test set says nothing about deployment.

### Metrics, focal loss and the extreme case

For the headline number use metrics that focus on the rare class: **PR-AUC** (average precision) for the scores, and for the deployed rule **recall at a fixed precision** (or precision at the top $k$), which matches how such systems are run.

```python
def recall_at_precision(y_true, scores, min_precision):
    order = np.argsort(-scores, kind="stable")
    y_sorted = np.asarray(y_true)[order]
    precision = np.cumsum(y_sorted) / np.arange(1, len(y_sorted) + 1)
    recall = np.cumsum(y_sorted) / y_sorted.sum()
    return float(recall[precision >= min_precision].max(initial=0.0))


assert recall_at_precision(y_true, scores, 0.75) == 0.75       # the ten-example dataset from earlier
assert recall_at_precision(y_true, scores, 1.0) == 0.5
```

One loss-level alternative from deep learning: **focal loss** (Lin et al., 2017) multiplies each example's cross-entropy by $(1 - p_t)^\gamma$, where $p_t$ is the probability given to the true class, so the flood of easy negatives contributes almost nothing and training concentrates on hard cases. Like class weights, it changes the probabilities the model outputs.

When positives are so rare or so varied that there are not enough to learn a class from (a handful of known intrusions, each different), stop treating it as classification. Model what normal looks like and flag departures from it: see [anomaly detection](./clustering#anomaly-detection).

## Choosing a metric

A procedure that works in interviews and in practice:

1. **Start from the decision.** What happens with the prediction, and what does each kind of error cost?
2. **Check the class balance.** If positives are rare, accuracy and ROC-AUC will flatter the model. Prefer precision, recall and PR-AUC.
3. **Decide whether you need a decision, a ranking or a probability.** Decisions: precision, recall, F1 at a chosen threshold. Rankings: AUC, average precision. Probabilities: log loss and calibration.
4. **Always compare against a baseline.** The majority class for classification, the mean or the last value for regression. A metric without a baseline is not interpretable.
5. **Remember the metric is a proxy.** The offline metric stands in for a business outcome (revenue, retention, safety). When they disagree in an A/B test, the business outcome wins.

## Common traps

- **"99% accuracy is good."** Not without knowing the class balance. Compare with the majority-class baseline.
- **"AUC is the accuracy of the model."** AUC measures ranking quality across all thresholds. A model with AUC 0.95 can have terrible accuracy at a badly chosen threshold.
- **"A high AUC means the probabilities are trustworthy."** AUC ignores calibration completely.
- **"F1 is always the right single number."** F1 assumes precision and recall matter equally and ignores true negatives. That is a choice, not a law.
- **"Precision and recall are properties of the model."** They are properties of the model *at a threshold*, on a dataset with a particular class balance. Precision in particular changes when the positive rate changes.
- **Calibrating on the training set.** The model's training-set scores are too good, so the calibrator learns a correction that does not transfer. Use held-out data, and a third split for the final test.
- **Balancing the classes and then trusting the probabilities.** Class weights, undersampling, oversampling and SMOTE all shift the predicted log-odds. Correct for the prior shift or recalibrate before using the numbers, and expect the ranking to be about what it was.
- **Resampling before splitting.** Copies or interpolations of the same minority rows land in both training and validation folds, and the score is inflated. Resample inside each training fold and evaluate at the natural class ratio.
- **"Cross-validation prevents overfitting."** It *measures* generalization. If you try enough configurations, you can overfit to the CV score too.
- **"R² close to 1 means a good model."** On training data it only means a flexible one.

## Explain it simply

Think of a smoke detector. It can be wrong in two ways: it can go off when you make toast (a false positive), or stay silent during a real fire (a false negative). **Precision** asks: when it goes off, how often is there really a fire? **Recall** asks: of all the real fires, how many did it catch? Turn the sensitivity dial up and it catches every fire but shrieks at toast. Turn it down and it never bothers you, and it also sleeps through fires. The dial is the threshold, and there is no setting that is best for everyone: a hospital and a kitchen want different ones.

Accuracy would be "what fraction of all the minutes of the year was the detector correct?" Since almost every minute has no fire, a detector with no battery scores nearly 100%. That is why accuracy misleads when the thing you are looking for is rare.

AUC grades the sensor without choosing a dial setting: show it one room with a fire and one without, and ask how often it is more alarmed by the right room. Cross-validation is just not trusting one test: you test the design in five different houses and average the results.

## Practice questions

1. Define precision and recall in words and as formulas.
2. Your classifier for a disease with 1% prevalence has 99% accuracy. Why might it be useless?
3. Give an example where you would favor recall over precision, and one for the reverse.
4. What does an AUC of 0.8 mean in terms of probabilities?
5. When would you prefer a precision-recall curve to a ROC curve?
6. Why is F1 a harmonic mean and not an arithmetic mean?
7. Two models have the same AUC. Could one still be better for your application? How?
8. What is the difference between RMSE and MAE, and when would you choose each?
9. Describe k-fold cross-validation. Why is it better than one validation split?
10. You standardize the whole dataset, then run 5-fold cross-validation. What is wrong?
11. A model's predictions between 0.8 and 0.9 come true 60% of the time. Is it over- or underconfident, what does its reliability curve look like there, and can this model still have a high AUC?
12. When would you choose Platt scaling over isotonic regression, and the reverse?
13. You trained on data where negatives were undersampled to keep 1 in 10. The model outputs 0.5 for a case. What is the calibrated probability?
14. A false negative costs 9 times as much as a false positive. With calibrated probabilities, what threshold minimizes expected cost? Why might you prefer this to oversampling the positives?

::: details Answers
1. Precision is TP / (TP + FP): of everything predicted positive, the fraction that is truly positive. Recall is TP / (TP + FN): of everything truly positive, the fraction the model found.
2. Predicting "healthy" for everyone gives 99% accuracy with zero recall. Accuracy is dominated by the majority class. Look at recall, precision and the PR curve.
3. Recall: disease screening or safety-critical detection, where a miss is far worse than a false alarm. Precision: a spam filter, where sending a real email to spam is worse than letting one spam through.
4. If you pick one positive and one negative example at random, there is an 80% chance the model scores the positive higher.
5. When positives are rare and are the class you care about. ROC's false positive rate is diluted by the large number of negatives, so the ROC curve can look excellent while precision is very low.
6. The harmonic mean is pulled toward the smaller of the two values, so both precision and recall must be high for F1 to be high. An arithmetic mean would reward a model with recall 1.0 and precision near 0.
7. Yes. The curves can cross, so one model may be better in the low-FPR region you operate in. One may be better calibrated. They may also differ in latency, cost or fairness across groups.
8. RMSE squares errors before averaging, so large errors dominate. MAE treats all errors in proportion. Use RMSE when big misses are disproportionately costly. Use MAE when you want robustness to outliers.
9. Split the data into $k$ folds, train on $k - 1$ and validate on the remaining one, rotate through all $k$, and average. Every row is used for both training and validation, and averaging over $k$ splits gives a less noisy estimate than one split.
10. The mean and standard deviation were computed using the validation folds, so information from validation data leaked into training. Fit the scaler inside each fold on the training part only.
11. Overconfident: it claims about 85% and delivers 60%, so the curve is below the diagonal in that bin. Yes. AUC depends only on the order of the scores, and any increasing distortion of well-ranked probabilities keeps the ranking.
12. Platt scaling has two parameters, so it is the safer choice with a small calibration set, and it is the right shape when the distortion is a straight line in log-odds (uniform over- or underconfidence, a wrong base rate). Isotonic regression can fix any monotone distortion but needs on the order of a thousand or more calibration examples to avoid overfitting, and its steps introduce ties.
13. Undersampling with $\beta = 0.1$ multiplied the odds by 10, so divide them by 10: the model's odds of 1 become 0.1, and $p = 0.1 / 1.1 \approx 0.091$. The formula $\beta p_s / (\beta p_s + 1 - p_s)$ gives the same number.
14. $t^\ast = c_{FP} / (c_{FP} + c_{FN}) = 1/10$. Moving the threshold changes the decisions without retraining, keeps the probabilities calibrated, can be changed again when the costs change, and adds no duplicated rows that could leak across cross-validation folds. Oversampling by a factor of 9 aims at the same decision boundary at a threshold of 0.5.
:::

## Further reading

- [scikit-learn user guide: Metrics and scoring](https://scikit-learn.org/stable/modules/model_evaluation.html), precise definitions of every metric here.
- [scikit-learn user guide: Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html), including the grouped and time-series variants.
- Fawcett, [An introduction to ROC analysis](https://doi.org/10.1016/j.patrec.2005.10.010) (2006), the standard reference on ROC curves.
- Saito and Rehmsmeier, [The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets](https://doi.org/10.1371/journal.pone.0118432) (2015), open access.
- [An Introduction to Statistical Learning](https://www.statlearning.com/), Chapter 5 (resampling methods).
- [scikit-learn user guide: Probability calibration](https://scikit-learn.org/stable/modules/calibration.html), reliability curves for common model families and the sigmoid, isotonic and temperature methods.
- Niculescu-Mizil and Caruana, [Predicting Good Probabilities with Supervised Learning](https://mlanthology.org/icml/2005/niculescumizil2005icml-predicting) (ICML 2005), which model families are miscalibrated in which direction, and Platt versus isotonic.
- Guo, Pleiss, Sun and Weinberger, [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599) (ICML 2017), the temperature scaling paper.
- Elkan, [The Foundations of Cost-Sensitive Learning](https://ijcai.org/proceedings/2001/133) (IJCAI 2001), the cost-optimal threshold and how changing the base rate changes probabilities.
- Chawla, Bowyer, Hall and Kegelmeyer, [SMOTE: Synthetic Minority Over-sampling Technique](https://jair.org/index.php/jair/article/view/10302) (JAIR 2002).
- Blagus and Lusa, [SMOTE for high-dimensional class-imbalanced data](https://pmc.ncbi.nlm.nih.gov/articles/PMC3648438) (BMC Bioinformatics 2013), open access.
- van den Goorbergh, van Smeden, Timmerman and Van Calster, [The harm of class imbalance corrections for risk prediction models](https://pmc.ncbi.nlm.nih.gov/articles/PMC9382395) (JAMIA 2022), open access.
- Lin, Goyal, Girshick, He and Dollar, [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002) (2017).
- [Google Machine Learning Crash Course: Classification](https://developers.google.com/machine-learning/crash-course/classification), a short interactive treatment of thresholds, ROC and AUC.
