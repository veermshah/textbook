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

Log loss is the training objective of logistic regression and neural network classifiers (see [Linear and logistic regression](./linear-models)). A model is **calibrated** if, among the examples where it says 70%, about 70% are positive. Two models can have identical AUC and very different calibration. A reliability diagram (predicted probability against observed frequency, in bins) shows this.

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
:::

## Further reading

- [scikit-learn user guide: Metrics and scoring](https://scikit-learn.org/stable/modules/model_evaluation.html), precise definitions of every metric here.
- [scikit-learn user guide: Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html), including the grouped and time-series variants.
- Fawcett, [An introduction to ROC analysis](https://doi.org/10.1016/j.patrec.2005.10.010) (2006), the standard reference on ROC curves.
- Saito and Rehmsmeier, [The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets](https://doi.org/10.1371/journal.pone.0118432) (2015), open access.
- [An Introduction to Statistical Learning](https://www.statlearning.com/), Chapter 5 (resampling methods).
- [Google Machine Learning Crash Course: Classification](https://developers.google.com/machine-learning/crash-course/classification), a short interactive treatment of thresholds, ROC and AUC.
