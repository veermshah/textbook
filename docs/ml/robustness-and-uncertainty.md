---
title: "Robustness and uncertainty"
description: "Distribution shift, spurious correlations, out-of-distribution detection, adversarial examples, uncertainty estimates and conformal prediction, with code."
reviewed: "2026-12-14"
---

# Robustness and uncertainty

**Robustness** is how well a model keeps working when the data it meets differs from the data it was trained on. **Uncertainty estimation** is the model's ability to say how much its own answer should be trusted. Together they decide whether a model that scored well on a test set can be relied on after it ships.

## Where this fits

[Supervised learning](./supervised-learning) promised that a model judged on held-out data will do about as well on new data. [Evaluation metrics](./evaluation-metrics) made that judgment precise. Both rest on one assumption, that new data comes from the same distribution as the old, and this chapter is about what happens when it does not: the inputs drift, the model has learned a shortcut, somebody is actively searching for the input that breaks it, or the question is simply one the training data never covered.

The first half is about failure: distribution shift, spurious correlations, out-of-distribution inputs and adversarial examples. The second is about honesty: separating noise from ignorance, prediction sets with a coverage guarantee (conformal prediction), and letting a model abstain.

Neighbouring chapters cover adjacent ground and are linked, not repeated. [Calibration](./evaluation-metrics#calibration) (reliability diagrams, temperature scaling) is in the evaluation chapter and is assumed here. [Anomaly detection](./clustering#anomaly-detection) covers isolation forests and local outlier factor. [Gaussian processes](./gaussian-processes) give uncertainty in closed form, and [Bayesian inference](../math/bayesian-inference) supplies the posterior that most uncertainty methods approximate. Running these checks in production is in [ML system design](../system-design/ml-system-design#monitoring-and-drift). You need [logistic regression](./linear-models#logistic-regression) and the [i.i.d. model from statistics](../math/statistics). Every phenomenon below is reproduced with a small linear or logistic model; none needs a deep network to appear.

## The i.i.d. assumption and why deployment breaks it

A model is trained by minimizing average loss on a sample, and it is graded on a second sample, the test set. The grade is meaningful because of one assumption: the training rows, the test rows and every future row are **independent and identically distributed** (i.i.d.) draws from a single fixed distribution $p(x, y)$. Under that assumption the test error is an unbiased estimate of the error on all future data, and the [learning-theory bounds](./supervised-learning#learning-theory-in-brief) hold.

In practice the test set is a slice cut from one shuffled dataset. That guarantees it looks like the training set, and guarantees nothing about next month. The test set shares the training set's hospitals, cameras, annotators and season, so it flatters the model: it measures interpolation within a world the model has already seen.

Even a small change matters. Recht, Roelofs, Schmidt and Shankar (2019) built new test sets for CIFAR-10 and ImageNet by following the original collection procedures as closely as they could. Across a wide range of published models, accuracy fell by 3% to 15% on CIFAR-10 and by 11% to 14% on ImageNet. A second sample drawn years later by different people was enough.

The ways the deployed world can differ from the training world fall into a few families, and the rest of the chapter takes them in turn:

- **The inputs move.** New users, new sensors, a new season. This is distribution shift, the next section.
- **The model learned the wrong thing.** A feature that happened to predict the label in the training data stops doing so. This is a spurious correlation.
- **The input is of a kind never seen.** A chest X-ray model is handed a knee. This is an out-of-distribution input.
- **Someone is choosing the input to make the model fail.** This is an adversarial example.
- **The model's own predictions change the data.** See [feedback loops](../system-design/ml-system-design#feedback-loops).

Underneath all of them is a second problem: a standard model answers either way, with nothing to say which answers deserve trust. That is why uncertainty shares a chapter with robustness.

## Distribution shift, precisely

A **distribution shift** is any difference between the joint distribution the model was trained on, $p_{\text{train}}(x, y)$, and the one it is used on, $p_{\text{test}}(x, y)$. "The data changed" is too vague to act on. The useful question is which factor changed, because the two factorizations

$$
p(x, y) = p(x)\, p(y \mid x) = p(y)\, p(x \mid y)
$$

give four named cases with different remedies.

<figure>
<svg viewBox="0 0 350 312" width="350" role="img" aria-label="Four panels, one per kind of distribution shift, each comparing a solid training curve with a dashed deployment curve">
  <g fill="none" stroke="currentColor" stroke-width="1">
    <path d="M6 105 L164 105"/>
    <path d="M186 105 L344 105"/>
    <path d="M6 255 L164 255"/>
    <path d="M186 255 L344 255"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="2">
    <path d="M15 105 C35.0 105 35.0 50 55 50 C75.0 50 75.0 105 95 105"/>
    <path d="M197 105 C216.0 105 216.0 45 235 45 C254.0 45 254.0 105 273 105"/><path d="M262 105 C281.0 105 281.0 80 300 80 C319.0 80 319.0 105 338 105"/>
    <path d="M10 250 C85 250 85 185 160 185"/>
    <path d="M194 255 C212.0 255 212.0 195 230 195 C248.0 195 248.0 255 266 255"/><path d="M262 255 C280.0 255 280.0 240 298 240 C316.0 240 316.0 255 334 255"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="2" stroke-dasharray="5 4">
    <path d="M72 105 C92.0 105 92.0 50 112 50 C132.0 50 132.0 105 152 105"/>
    <path d="M197 105 C216.0 105 216.0 75 235 75 C254.0 75 254.0 105 273 105"/><path d="M262 105 C281.0 105 281.0 50 300 50 C319.0 50 319.0 105 338 105"/>
    <path d="M10 185 C85 185 85 250 160 250"/>
    <path d="M194 255 C212.0 255 212.0 217 230 217 C248.0 217 248.0 255 266 255"/><path d="M262 255 C280.0 255 280.0 217 298 217 C316.0 217 316.0 255 334 255"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1" opacity="0.5">
    <path d="M10 98 C85 98 85 40 160 40"/>
    <path d="M25 255 C55.0 255 55.0 215 85 215 C115.0 215 115.0 255 145 255"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="4" y="14">Covariate: p(x) moves</text>
    <text x="184" y="14">Label: p(y) moves</text>
    <text x="4" y="164">Concept: p(y given x) moves</text>
    <text x="184" y="164">Subpopulation: mix moves</text>
    <text x="84" y="122" text-anchor="middle">input x</text>
    <text x="235" y="122" text-anchor="middle">y = 0</text><text x="300" y="122" text-anchor="middle">y = 1</text>
    <text x="84" y="272" text-anchor="middle">input x</text>
    <text x="230" y="272" text-anchor="middle">group A</text><text x="298" y="272" text-anchor="middle">group B</text>
    <text x="175" y="302" text-anchor="middle">Solid: training. Dashed: deployment.</text>
  </g>
</svg>
<figcaption>Four kinds of shift. In the covariate panel the faint curve is p(y given x), which stays put while the inputs slide along it. In the concept panel the faint bump is p(x), which stays put while the relationship flips.</figcaption>
</figure>

A clinic records one binary input, $x = 1$ if a symptom is present, and one label, $y = 1$ if the patient has the disease. In the training data 30% of patients have the symptom, and the disease rate is 10% without it and 80% with it. The obvious classifier predicts "disease" exactly when the symptom is present, and is wrong on the 10% of symptom-free patients who are ill and the 20% of symptomatic patients who are not:

$$
\text{error} = 0.7 \times 0.1 + 0.3 \times 0.2 = 0.13 .
$$

**Covariate shift** means $p(x)$ changes while $p(y \mid x)$ stays fixed. Suppose the clinic becomes a referral centre and 70% of arriving patients now have the symptom. Nothing about the disease changed, so the rule is still the best rule, but its error is now $0.3 \times 0.1 + 0.7 \times 0.2 = 0.17$, because more patients fall where the rule is weaker. It is the natural description when $x$ causes $y$: the mechanism is stable and only the mix of inputs moves.

**Label shift**, also called prior shift, means $p(y)$ changes while $p(x \mid y)$ stays fixed. It is the natural description when $y$ causes $x$: a disease produces symptoms in the same way whether it is rare or common. In training, 31% of patients are ill ($0.7 \times 0.1 + 0.3 \times 0.8$). During an outbreak 60% are. The symptom rates among the ill (77%) and the healthy (9%) do not move, but Bayes' rule now gives different posteriors: the chance of disease given the symptom rises from 0.80 to 0.93, and without the symptom from 0.10 to 0.27. A model that keeps reporting 0.10 and 0.80 is miscalibrated, and its error rises to 0.17. Note that $p(y \mid x)$ changed even though nothing about the disease did: label shift and covariate shift are different assumptions, and at most one of them holds.

**Concept shift**, often called concept drift, means $p(y \mid x)$ itself changes. A new strain makes the symptom far less specific: the disease rate given the symptom drops from 80% to 30%. The inputs look exactly as before, 30% symptomatic, and the error more than doubles to $0.7 \times 0.1 + 0.3 \times 0.7 = 0.28$.

**Subpopulation shift** means the population is a mixture of groups whose proportions change while each group's own distribution stays fixed. Say the rule has a 10% error on adults and 40% on children, and training data was 90% adults: $0.9 \times 0.1 + 0.1 \times 0.4 = 0.13$. A paediatric clinic with a 50/50 mix sees $0.25$. When group membership is a function of the inputs this is a special case of covariate shift. It earns its own name because the groups are often not recorded as features and the average hides them.

The code checks every number above, then shows two repairs that need no new labels.

```python
import math
from statistics import NormalDist

import numpy as np


def error_of_rule(joint):
    """Error of the rule 'predict y = x' under a 2x2 joint table joint[x, y]."""
    return joint[0, 1] + joint[1, 0]


def joint_from(px1, p_y1_given_x):
    """Build joint[x, y] from P(x=1) and (P(y=1 | x=0), P(y=1 | x=1))."""
    px = np.array([1 - px1, px1])
    py1 = np.array(p_y1_given_x)
    return np.column_stack([px * (1 - py1), px * py1])


train_joint = joint_from(0.3, (0.1, 0.8))
assert np.isclose(error_of_rule(train_joint), 0.13)

# Covariate shift: P(x) moves, P(y | x) is untouched.
cov_joint = joint_from(0.7, (0.1, 0.8))
assert np.isclose(error_of_rule(cov_joint), 0.17)

# Label shift: P(y) moves, P(x | y) is untouched.
p_y_train = train_joint.sum(axis=0)                       # [0.69, 0.31]
p_x_given_y = train_joint / p_y_train                     # columns sum to 1
p_y_new = np.array([0.4, 0.6])
label_joint = p_x_given_y * p_y_new
assert np.isclose(error_of_rule(label_joint), 0.170, atol=5e-4)
posterior_new = label_joint[:, 1] / label_joint.sum(axis=1)
assert np.allclose(posterior_new, [0.270, 0.930], atol=1e-3)   # was [0.1, 0.8]: P(y | x) moved

# Concept shift: P(x) is untouched, P(y | x) moves.
concept_joint = joint_from(0.3, (0.1, 0.3))
assert np.isclose(error_of_rule(concept_joint), 0.28)
assert np.allclose(concept_joint.sum(axis=1), train_joint.sum(axis=1))   # inputs look identical

# Subpopulation shift: two groups with fixed error rates, a new mixture.
group_error = np.array([0.10, 0.40])
assert np.isclose(np.array([0.9, 0.1]) @ group_error, 0.13)
assert np.isclose(np.array([0.5, 0.5]) @ group_error, 0.25)

# Fix 1, covariate shift: reweight training rows by p_test(x) / p_train(x). No test labels used.
ratio = cov_joint.sum(axis=1) / train_joint.sum(axis=1)                  # [3/7, 7/3]
assert np.isclose(error_of_rule(train_joint * ratio[:, None]), error_of_rule(cov_joint))

# Fix 2, label shift: the new P(x=1) is a mixture of the two known P(x=1 | y); solve for the mix.
a0, a1 = p_x_given_y[1, 0], p_x_given_y[1, 1]
pi_hat = (label_joint.sum(axis=1)[1] - a0) / (a1 - a0)
assert np.isclose(pi_hat, 0.6)
```

### Which shifts can be fixed without new labels

- **Covariate shift: yes, in principle.** Since $p(y \mid x)$ is unchanged, the labelled training data is still correct about every input it contains. Only the emphasis is wrong, and unlabelled deployment inputs are enough to correct it by reweighting, provided they fall where training data exists.
- **Label shift: yes.** Since $p(x \mid y)$ is unchanged, the deployment inputs are a mixture of the known class-conditional distributions, and the mixing proportion can be solved for. With a real classifier the same idea is black box shift estimation (Lipton, Wang and Smola, 2018): the classifier's predicted-class proportions on unlabelled deployment data equal its confusion matrix times the new class proportions, so inverting the confusion matrix recovers them. Once the new prior is known, the [prior-shift correction](./evaluation-metrics#class-weights-and-resampling) from the evaluation chapter rescales the model's odds and restores calibration.
- **Subpopulation shift: yes if the groups are recorded.** Reweight or evaluate per group. If they are not recorded, someone has to label groups.
- **Concept shift: no.** If the relationship between input and label has changed, the old labels are wrong about the new world, and no amount of unlabelled data reveals the new relationship. The remedy is fresh labels.

Real shifts are mixtures of these, and the factorization is an assumption you choose. Its value is that it says what to measure and which fixes could possibly work.

## Correcting covariate shift with importance weights

The error we care about is an average over the deployment distribution, and the data we have comes from the training distribution. Multiplying and dividing by the training density converts one into the other:

$$
\mathbb{E}_{\text{test}}\bigl[\ell(x, y)\bigr]
= \int p_{\text{test}}(x)\, p(y \mid x)\, \ell \; dx\, dy
= \mathbb{E}_{\text{train}}\!\left[\frac{p_{\text{test}}(x)}{p_{\text{train}}(x)}\, \ell(x, y)\right] .
$$

The step uses covariate shift exactly once: the same $p(y \mid x)$ appears on both sides. The factor $w(x) = p_{\text{test}}(x) / p_{\text{train}}(x)$ is the **density ratio**, and **importance weighting** means counting each training row $w(x)$ times: rows that look like deployment data count more and rows that deployment rarely sees count less. This is [importance sampling](../math/bayesian-inference#importance-sampling) applied to a dataset, and the same trick as [inverse propensity weighting](./causal-inference#inverse-propensity-weighting). Its use for covariate shift goes back to Shimodaira (2000). The formula needs $p_{\text{train}}(x) > 0$ wherever $p_{\text{test}}(x) > 0$.

### Estimating the ratio with a domain classifier

Estimating two high-dimensional densities and dividing them is hopeless, and unnecessary. Pool the training inputs (label them $d = 0$) with unlabelled deployment inputs ($d = 1$) and train a classifier to tell them apart. Such a model is called a **domain classifier**. By Bayes' rule its output $c(x) = P(d = 1 \mid x)$ satisfies

$$
\frac{c(x)}{1 - c(x)} = \frac{p_{\text{test}}(x)}{p_{\text{train}}(x)} \cdot \frac{n_{\text{test}}}{n_{\text{train}}} ,
$$

so the density ratio is the classifier's odds, rescaled by the sample sizes. A hard density-estimation problem has become ordinary classification, with one requirement: the classifier's probabilities must be [calibrated](./evaluation-metrics#calibration), since the weights are read straight from them.

The experiment uses one feature whose true relationship to the label is curved, and a straight-line logistic model, which is therefore wrong somewhere. Training inputs centre on 0, deployment inputs on 1.2.

```python
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def add_bias(X):
    return np.column_stack([np.ones(len(X)), X])


def fit_logistic(X, y, sample_weight=None, l2=1e-3, iters=25):
    """Weighted logistic regression by Newton's method. y in {0, 1}. Returns [bias, w...].

    O(iters * (n d^2 + d^3)) time, O(d^2) extra space.
    """
    A = add_bias(X)
    sw = np.ones(len(y)) if sample_weight is None else sample_weight * len(y) / sample_weight.sum()
    theta = np.zeros(A.shape[1])
    reg = l2 * len(y) * np.eye(A.shape[1])
    reg[0, 0] = 0.0                                        # do not penalize the bias
    for _ in range(iters):
        p = sigmoid(A @ theta)
        grad = A.T @ (sw * (p - y)) + reg @ theta
        hess = (A * (sw * p * (1 - p))[:, None]).T @ A + reg + 1e-9 * np.eye(A.shape[1])
        theta = theta - np.linalg.solve(hess, grad)
    return theta


def predict_proba(theta, X):
    return sigmoid(add_bias(X) @ theta)


def auroc(scores, labels):
    """Probability that a random positive outscores a random negative (ties count half). O(n log n)."""
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    s = np.asarray(scores)[order]
    start = 0
    for end in range(1, len(s) + 1):                      # average the ranks inside each run of ties
        if end == len(s) or s[end] != s[start]:
            ranks[order[start:end]] = (start + 1 + end) / 2
            start = end
    pos = np.asarray(labels) == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    return (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


assert auroc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])) == 0.75
```

```python
def make_curved(n, x_mean, rng):
    """One feature. The true P(y=1 | x) is curved, so a straight-line model is wrong somewhere."""
    x = rng.normal(x_mean, 1.0, size=n)
    p = sigmoid(1.5 * x - 0.8 * x ** 2 + 0.5)
    return x[:, None], (rng.random(n) < p).astype(float)


def effective_sample_size(w):
    return w.sum() ** 2 / (w ** 2).sum()


def density_ratio_weights(X_source, X_target):
    """Estimate p_target(x) / p_source(x) with a classifier that tells the two samples apart."""
    X = np.vstack([X_source, X_target])
    d = np.concatenate([np.zeros(len(X_source)), np.ones(len(X_target))])
    theta = fit_logistic(X, d)
    c = predict_proba(theta, X_source)
    return (c / (1 - c)) * (len(X_source) / len(X_target))


iw_rng = np.random.default_rng(0)
X_tr, y_tr = make_curved(4000, 0.0, iw_rng)        # training inputs centered at 0
X_val, y_val = make_curved(4000, 0.0, iw_rng)      # validation: same distribution as training
X_te, y_te = make_curved(4000, 1.2, iw_rng)        # deployment inputs centered at 1.2
model = fit_logistic(X_tr, y_tr)

val_wrong = ((predict_proba(model, X_val) > 0.5) != y_val).astype(float)
test_error = ((predict_proba(model, X_te) > 0.5) != y_te).mean()
plain_estimate = val_wrong.mean()

w_val = density_ratio_weights(X_val, X_te)          # uses test INPUTS only, never test labels
weighted_estimate = (w_val * val_wrong).sum() / w_val.sum()

assert test_error > plain_estimate + 0.08                                    # validation flatters the model
assert abs(weighted_estimate - test_error) < 0.25 * abs(plain_estimate - test_error)
assert 0.9 < w_val.mean() < 1.1                                              # a density ratio averages to 1

# The price: a few validation rows now carry most of the weight.
ess = effective_sample_size(w_val)
assert 0.2 * len(w_val) < ess < 0.6 * len(w_val)

# A larger shift makes the weights explode. The exact ratio of N(m, 1) to N(0, 1) is exp(m x - m^2 / 2).
x0 = np.random.default_rng(1).normal(size=4000)
ess_by_shift = [effective_sample_size(np.exp(m * x0 - m ** 2 / 2)) for m in (0.5, 1.0, 2.0, 3.0)]
assert all(a > b for a, b in zip(ess_by_shift, ess_by_shift[1:]))
assert ess_by_shift[-1] < 40                                                 # 4,000 rows worth fewer than 40

# Reweighting the TRAINING loss moves the straight line to fit where the test inputs are.
w_tr = density_ratio_weights(X_tr, X_te)
model_iw = fit_logistic(X_tr, y_tr, sample_weight=w_tr)
test_error_iw = ((predict_proba(model_iw, X_te) > 0.5) != y_te).mean()
assert test_error_iw < test_error - 0.03
```

The unweighted validation set reports an error near 0.29. The true deployment error is about 0.38. The weighted validation estimate lands within half a point of the truth, using deployment inputs and no deployment labels. Reweighting the training loss also helps (test error 0.38 to 0.34), because it tells a model that cannot fit everywhere which region to fit.

Two caveats apply.

**A correct model does not need it.** If the model class can represent the true $p(y \mid x)$ and there is enough data, the unweighted fit is already right everywhere, and weighting only adds variance. Weighted training pays off when the model is misspecified, as the straight line is here. Weighted evaluation is useful either way.

**The weights can explode.** A weighted average is dominated by its largest weights. The **effective sample size** of a set of weights is

$$
n_{\text{eff}} = \frac{\bigl(\sum_i w_i\bigr)^2}{\sum_i w_i^2} ,
$$

which equals $n$ when all weights are equal and 1 when a single row carries everything. In the experiment, 4,000 validation rows are worth about 870. For two unit-variance Gaussians whose means differ by $m$, the expected squared weight is $e^{m^2}$, so the effective sample size is about $n\, e^{-m^2}$: a shift of two standard deviations leaves under 2% of the data, and a shift of three leaves almost nothing. With $d$ independent features each shifted by $m$, the exponent becomes $d\, m^2$, so modest shifts in many features are as destructive as one large one. A collapsed $n_{\text{eff}}$ means the training data does not cover the deployment distribution. Clipping the weights trades that variance for bias, exactly as with [extreme propensity weights](./causal-inference#overlap-and-extreme-weights), and the real fix is labelled data from the new region.

## Detecting shift without labels

Labels arrive late or never, so the first line of defence has to work on inputs and predictions alone. Four signals are standard.

**Two-sample tests on features.** A **two-sample test** is a hypothesis test of whether two samples come from the same distribution. For one numeric feature, the Kolmogorov-Smirnov statistic is the largest vertical gap between the two empirical CDFs, with a p-value from a known limiting distribution. For categorical features, use a chi-square test on the counts. The [population stability index](../system-design/ml-system-design#measuring-a-shift) is a binned relative. Per-feature tests are easy to explain and have two weaknesses: with many features some fire by chance (correct for [multiple comparisons](../math/statistics#a-b-testing)), and they miss changes in how features relate when each marginal stays put.

**The domain classifier as a drift score.** The classifier from the last section doubles as a multivariate test. Train it to separate reference rows from recent rows and measure its [AUC](./evaluation-metrics#the-roc-curve-and-auc) on held-out rows. An AUC of 0.5 means the samples are indistinguishable; anything reliably above it is shift, and the classifier's most important features say where. It sees interactions that per-feature tests miss.

**Predicted-class proportions.** If the model flagged 2% of transactions last month and 9% this week, something moved. Under label shift this signal is exactly what black box shift estimation inverts.

**Confidence.** Track the distribution of the model's top probability. A slide toward 0.5 means inputs are landing nearer the decision boundary. The out-of-distribution section shows why the opposite, rising confidence, is not reassuring.

Rabanser, Günnemann and Lipton (2019) compared many such detectors and found that running two-sample tests on a trained classifier's low-dimensional outputs worked best across the shifts they tried, with domain classifiers most useful for describing a shift once found. The practical advice matches: watch the model's outputs first, then the features.

```python
def ks_statistic(a, b):
    """Two-sample Kolmogorov-Smirnov statistic: the largest gap between two empirical CDFs. O(n log n)."""
    grid = np.sort(np.concatenate([a, b]))
    cdf_a = np.searchsorted(np.sort(a), grid, side="right") / len(a)
    cdf_b = np.searchsorted(np.sort(b), grid, side="right") / len(b)
    return np.abs(cdf_a - cdf_b).max()


def ks_pvalue(stat, n, m):
    """Large-sample p-value from the Kolmogorov distribution."""
    lam = stat * math.sqrt(n * m / (n + m))
    if lam < 0.2:                                   # the series is useless here and the answer is 1
        return 1.0
    return float(min(1.0, 2 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam) for k in range(1, 101))))


def domain_auc(X_ref, X_new, rng):
    """Drift score: held-out AUROC of a classifier trained to tell reference rows from new rows."""
    X = np.vstack([X_ref, X_new])
    d = np.concatenate([np.zeros(len(X_ref)), np.ones(len(X_new))])
    idx = rng.permutation(len(X))
    fit, held = idx[: len(X) // 2], idx[len(X) // 2:]
    theta = fit_logistic(X[fit], d[fit])
    return auroc(predict_proba(theta, X[held]), d[held])


det_rng = np.random.default_rng(2)
X_same, _ = make_curved(4000, 0.0, det_rng)         # fresh sample, no shift

# No shift: the test does not reject and the domain classifier is at chance.
assert ks_pvalue(ks_statistic(X_val[:, 0], X_same[:, 0]), 4000, 4000) > 0.01
assert abs(domain_auc(X_val, X_same, det_rng) - 0.5) < 0.04

# Covariate shift: both alarms fire, and so do the model's own outputs.
assert ks_pvalue(ks_statistic(X_val[:, 0], X_te[:, 0]), 4000, 4000) < 1e-6
assert domain_auc(X_val, X_te, det_rng) > 0.75
positive_rate_val = (predict_proba(model, X_val) > 0.5).mean()
positive_rate_te = (predict_proba(model, X_te) > 0.5).mean()
assert positive_rate_te > positive_rate_val + 0.15

# Concept shift: same inputs, new labelling rule. Nothing computed from inputs can change.
y_flipped = (det_rng.random(len(X_val)) < sigmoid(-1.5 * X_val[:, 0] + 0.5)).astype(float)
accuracy_before = ((predict_proba(model, X_val) > 0.5) == y_val).mean()
accuracy_after = ((predict_proba(model, X_val) > 0.5) == y_flipped).mean()
assert ks_statistic(X_val[:, 0], X_val[:, 0]) == 0.0                         # the inputs ARE the same
assert accuracy_before > 0.7 and accuracy_after < 0.45                       # and the model is now wrong
```

The final block is the limit of everything in this section. Under concept shift the inputs are, by definition, distributed as before, so every statistic computed from inputs or from the model's outputs is unchanged while accuracy falls from 0.71 to 0.28. Only labels can reveal it. This is why monitoring needs a slow third layer, [model quality on fresh labels](../system-design/ml-system-design#monitoring-and-drift).

The reverse error is also common: an alarm does not mean harm. With enough rows a test flags differences too small to matter, and inputs can move a long way inside a region where the model is accurate.

## Spurious correlations and shortcut learning

A **spurious correlation** is a relationship between a feature and the label that holds in the training data for reasons unrelated to the task, so that it can vanish or reverse elsewhere. Cows are photographed on grass and camels on sand, so "green background" predicts "cow". A model that minimizes training loss cannot know the background is incidental, and if the spurious feature is easier to extract than the real one, the model will use it. Geirhos and coauthors (2020) named the general pattern **shortcut learning**: decision rules that do well on standard benchmarks and fail to transfer to harder conditions.

The example has two features. The first is the real signal: it points the right way but is noisy, and used alone it gives about 84% accuracy. The second is a shortcut: nearly noise-free, and it agrees with the label in 95% of training rows. At deployment the shortcut is reversed.

```python
def make_shortcut(n, agree, rng):
    """Feature 0 is the real signal (noisy). Feature 1 is a shortcut that matches the label
    with probability `agree`. Returns X, y in {0, 1}, and whether the shortcut agrees."""
    y = (rng.random(n) < 0.5).astype(float)
    s = 2 * y - 1
    core = s + rng.normal(0, 1.0, n)
    agrees = rng.random(n) < agree
    shortcut = np.where(agrees, s, -s) + rng.normal(0, 0.1, n)
    return np.column_stack([core, shortcut]), y, agrees


def accuracy(theta, X, y):
    return ((predict_proba(theta, X) > 0.5) == y).mean()


def worst_group_accuracy(theta, X, y, groups):
    return min(accuracy(theta, X[groups == g], y[groups == g]) for g in np.unique(groups))


sp_rng = np.random.default_rng(3)
Xs_tr, ys_tr, ag_tr = make_shortcut(5000, 0.95, sp_rng)      # shortcut right 95% of the time
Xs_val, ys_val, ag_val = make_shortcut(5000, 0.95, sp_rng)   # validation from the same world
Xs_te, ys_te, ag_te = make_shortcut(5000, 0.05, sp_rng)      # deployment: shortcut reversed

erm = fit_logistic(Xs_tr, ys_tr)
assert erm[2] > 1.4 * erm[1] > 0                            # the largest weight is on the shortcut
assert accuracy(erm, Xs_val, ys_val) > 0.95                  # and looks excellent in validation
assert accuracy(erm, Xs_te, ys_te) < 0.4                     # then does worse than a coin flip

# The warning was available all along: split validation into groups and look at the worst one.
groups_val = 2 * ys_val + ag_val                             # four groups: label x (agrees or not)
assert worst_group_accuracy(erm, Xs_val, ys_val, groups_val) < 0.35

# Ten times more data from the same distribution changes nothing.
Xs_big, ys_big, _ = make_shortcut(50_000, 0.95, sp_rng)
assert accuracy(fit_logistic(Xs_big, ys_big), Xs_te, ys_te) < 0.4

# Reweight so the four groups carry equal total weight: the shortcut stops being predictive.
groups_tr = 2 * ys_tr + ag_tr
counts = {g: (groups_tr == g).sum() for g in np.unique(groups_tr)}
balanced = fit_logistic(Xs_tr, ys_tr, sample_weight=np.array([1.0 / counts[g] for g in groups_tr]))
assert abs(balanced[2]) < 0.3 * abs(balanced[1])
assert worst_group_accuracy(balanced, Xs_val, ys_val, groups_val) > 0.78
assert accuracy(balanced, Xs_te, ys_te) > 0.8                # about what the real signal allows
assert accuracy(balanced, Xs_val, ys_val) < accuracy(erm, Xs_val, ys_val)    # the in-distribution price
```

**The validation set cannot see the problem.** Validation data shares the correlation, so the shortcut model scores 96%. At deployment it scores 32%, worse than guessing, because it confidently follows the feature that now points the wrong way.

**Group-wise evaluation can.** Split the validation rows into groups by label and by whether the shortcut agrees with it. The minority groups, where the shortcut is wrong, already exist in validation; they are just 5% of it. The **worst-group accuracy** is the lowest accuracy over the groups, and here it is 29% against a 96% average. Reporting the worst group next to the average is the most useful habit in this chapter, and it applies to any slicing you care about: region, device, language, demographic group.

**More data from the same distribution does not help.** Ten times as many rows carry the same 95% correlation, and the model just learns the shortcut with more certainty. The misleading pattern is in the distribution itself, so a larger sample of it cannot help.

**Balancing the groups does.** Weight each row so the four groups carry equal total weight. In the reweighted data the shortcut agrees with the label exactly half the time, so it predicts nothing, and its coefficient collapses. Deployment accuracy rises to about 85%, roughly what the real signal allows. The price is visible in the last assert: in-distribution accuracy drops from 96% to 83%, because inside the training world the shortcut really was informative. Robustness here means giving up a predictive feature on purpose.

### Mitigations and how well they are supported

- **Reweighting or subsampling groups.** Needs group labels, at least on a validation set. Idrissi, Arjovsky, Pezeshki and Lopez-Paz (2022) found that simply balancing classes and groups matched much more elaborate methods on the standard worst-group benchmarks, and that group labels mattered most for model selection.
- **Group distributionally robust optimization (group DRO).** Minimize the loss of the worst group instead of the average. Sagawa, Koh, Hashimoto and Liang (2020) showed that for networks able to fit the training set perfectly this does little alone, since every group's training loss goes to zero; it helped only with unusually strong regularization or early stopping.
- **Data augmentation.** If you know which variation is irrelevant, generate it: random backgrounds, colour changes, paraphrases. Dependable when the nuisance is known and can be synthesized, and no help for shortcuts you did not anticipate.
- **Invariance-based methods.** Invariant risk minimization (Arjovsky, Bottou, Gulrajani and Lopez-Paz, 2019) looks for a representation on which the same classifier is optimal in every training environment, on the reasoning that causal relationships are stable across environments and spurious ones are not. The evidence is sobering. Gulrajani and Lopez-Paz (2021) re-ran many domain generalization algorithms under one protocol with careful tuning and found that plain empirical risk minimization was as good as any of them, and the WILDS benchmark (Koh and coauthors, 2021) reported that the gap between in-distribution and out-of-distribution performance on its real-world shifts persisted for the specialized methods it tested.

In short: when you can name the groups or the nuisance, balancing and augmentation work. No current method reliably removes shortcuts nobody has identified, so the dependable defences are diverse training data and evaluation on slices and on differently collected data. In the language of [causal inference](./causal-inference), a shortcut is a non-causal association, and prediction alone cannot tell it from a causal one.

## Out-of-distribution detection

A classifier trained on three kinds of skin lesion will assign one of those three labels to a photo of a cat. **Out-of-distribution (OOD) detection** is the task of recognizing, at prediction time, that an input does not belong to the distribution the model was trained on, so that the system can refuse, fall back or ask a person. Unlike drift detection it judges one input at a time, and it is close kin to [anomaly detection](./clustering#anomaly-detection) with one extra ingredient: a trained classifier whose internals can serve as the detector.

### Softmax confidence, the baseline and its flaw

The obvious score is the model's own confidence. Hendrycks and Gimpel (2017) established the **maximum softmax probability** (MSP), the largest class probability, as the baseline: on their vision, language and speech tasks, correctly classified in-distribution inputs tended to get higher maximum probabilities than misclassified or out-of-distribution ones. Threshold it and you have a detector.

The flaw is geometric. A linear classifier's logits are $z_k = w_k^\top x + b_k$. Move the input away from the origin along a direction $u$, so $x = t\,u$. Every logit grows linearly in $t$, and so does the gap between the largest and the second largest. Softmax turns a gap of $g$ into odds of $e^{g}$, so confidence goes to 1 as $t$ grows. The further an input is from anything the model has seen, the more certain the model becomes. Hein, Andriushchenko and Bitterwolf (2019) proved the same for ReLU networks, which are piecewise linear: far enough from the data in almost any direction, their confidence becomes arbitrarily high. Softmax confidence measures distance from the decision boundary, not distance from the data.

### Better scores

- **Logit and energy scores.** Use the largest logit, or the **energy score** $\log \sum_k e^{z_k}$ (Liu and coauthors, 2020, who define energy as its negative). Softmax discards the overall scale of the logits by normalizing, and these keep it. On deep-network benchmarks the energy score improved on MSP. It is still a function of the logits, so the linear argument above applies to it too.
- **Distance in feature space.** Take the network's penultimate-layer features and ask how far the input is from the training data there. The **Mahalanobis** score (Lee and coauthors, 2018) fits a Gaussian per class with a shared covariance and uses the distance to the nearest class mean. The **k-nearest-neighbour** score (Sun and coauthors, 2022) uses the distance to the $k$-th nearest training feature and makes no Gaussian assumption. These measure the right thing, and depend entirely on a feature space in which novel inputs land far away.
- **Outlier exposure.** Train the classifier with a second loss term that pushes its output toward uniform on an auxiliary set of known outliers (Hendrycks, Mazeika and Dietterich, 2019). It works well when real outliers resemble the auxiliary ones.

Flagging inputs to which a density model $p(x)$ gives low likelihood sounds principled and is unreliable: the outlier exposure paper notes that deep generative models trained on one image dataset can assign higher likelihood to images from another.

### Evaluation depends on the outliers you pick

OOD detectors are scored by [AUROC](./evaluation-metrics#the-roc-curve-and-auc): the probability that a random in-distribution input gets a higher score than a random outlier. The catch is that "outlier" is not one distribution. The code trains a three-class linear classifier on Gaussian blobs and tests two kinds of outlier: points far beyond one class, and points in the empty middle between the classes.

```python
def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def fit_softmax(X, y, n_classes, lr=0.5, steps=400):
    """Multiclass logistic regression by full-batch gradient descent. O(steps * n * d * k)."""
    A = add_bias(X)
    W = np.zeros((A.shape[1], n_classes))
    Y = np.eye(n_classes)[y]
    for _ in range(steps):
        W -= lr * A.T @ (softmax(A @ W) - Y) / len(y)
    return W


def logits_of(W, X):
    return add_bias(X) @ W


CENTERS = np.array([[2.0, 0.0], [-1.0, 1.75], [-1.0, -1.75]])


def make_blobs(n, rng):
    y = rng.integers(0, 3, n)
    return CENTERS[y] + rng.normal(0, 1.0, (n, 2)), y


ood_rng = np.random.default_rng(4)
Xb_tr, yb_tr = make_blobs(3000, ood_rng)
Xb_te, yb_te = make_blobs(2000, ood_rng)
W = fit_softmax(Xb_tr, yb_tr, 3)
assert (logits_of(W, Xb_te).argmax(axis=1) == yb_te).mean() > 0.85

# Walk away from the data along a ray: confidence rises toward 1 as the inputs get stranger.
ray = np.array([[1.0, 0.3]]) * np.array([1, 3, 10, 30, 100])[:, None]
conf_along_ray = softmax(logits_of(W, ray)).max(axis=1)
assert np.all(np.diff(conf_along_ray) >= 0) and conf_along_ray[-1] > 0.999999


def msp_score(W, X):                       # higher = more in-distribution, for all four scores
    return softmax(logits_of(W, X)).max(axis=1)


def energy_score(W, X):                    # log-sum-exp of the logits (the negative "energy")
    Z = logits_of(W, X)
    m = Z.max(axis=1)
    return m + np.log(np.exp(Z - m[:, None]).sum(axis=1))


class_means = np.array([Xb_tr[yb_tr == k].mean(axis=0) for k in range(3)])
shared_cov = sum(np.cov(Xb_tr[yb_tr == k].T) * (yb_tr == k).sum() for k in range(3)) / len(yb_tr)
cov_inv = np.linalg.inv(shared_cov)


def mahalanobis_score(X):
    diffs = X[:, None, :] - class_means[None, :, :]
    d2 = np.einsum("nkd,de,nke->nk", diffs, cov_inv, diffs)
    return -d2.min(axis=1)                 # minus the squared distance to the closest class


def knn_score(X, k=10):
    d = np.sqrt(((X[:, None, :] - Xb_tr[None, :1000, :]) ** 2).sum(axis=2))
    return -np.sort(d, axis=1)[:, k - 1]   # minus the distance to the k-th nearest training point


def ood_auroc(score_in, score_out):
    return auroc(np.concatenate([score_in, score_out]),
                 np.concatenate([np.ones(len(score_in)), np.zeros(len(score_out))]))


far = ood_rng.normal(0, 1.0, (2000, 2)) + np.array([12.0, 0.0])       # far out, beyond class 0
middle = ood_rng.normal(0, 0.3, (2000, 2))                            # the gap between the classes

# Far outliers: the logit-based scores rank them as MORE normal than real data.
assert ood_auroc(msp_score(W, Xb_te), msp_score(W, far)) < 0.2
assert ood_auroc(energy_score(W, Xb_te), energy_score(W, far)) < 0.2
assert ood_auroc(mahalanobis_score(Xb_te), mahalanobis_score(far)) > 0.99
assert ood_auroc(knn_score(Xb_te), knn_score(far)) > 0.99

# Outliers sitting between the classes: the ranking of the detectors reverses.
auroc_msp_middle = ood_auroc(msp_score(W, Xb_te), msp_score(W, middle))
auroc_maha_middle = ood_auroc(mahalanobis_score(Xb_te), mahalanobis_score(middle))
assert auroc_msp_middle > 0.93 and auroc_maha_middle < auroc_msp_middle - 0.1
```

On the far outliers the two logit-based scores do not merely fail; they get an AUROC near 0, meaning they rank every outlier as more normal than real data, while the distance scores are essentially perfect. On the in-between outliers the order reverses: those points sit near the decision boundaries, so low confidence finds them easily (AUROC about 0.96), while they are not far from any class mean and the Mahalanobis score manages about 0.82. A benchmark made of one kind would crown a different winner, so choose outliers that resemble what deployment will actually send, and report several sets.

## Adversarial examples

So far the world changed by accident. An **adversarial example** is an input that has been changed by a small perturbation chosen deliberately to make the model's prediction wrong. Szegedy and coauthors (2014) found that image classifiers could be made to misclassify by perturbations too small to see, and that the same perturbed image often fooled a second network trained separately. Random noise of the same size does nothing.

### Why linear behaviour in high dimensions makes them inevitable

Goodfellow, Shlens and Szegedy (2015) gave the basic explanation: models behave too linearly, not too nonlinearly. Take a linear score $w^\top x + b$ and perturb the input by $\delta$ with every coordinate bounded by $\epsilon$. The score changes by $w^\top \delta$, and the worst choice is to push every coordinate by the full $\epsilon$ in the direction of its weight's sign:

$$
\max_{\lVert \delta \rVert_\infty \le \epsilon} w^\top \delta = \epsilon \sum_{j=1}^{d} \lvert w_j \rvert = \epsilon \lVert w \rVert_1,
\qquad \text{attained at } \delta = \epsilon \operatorname{sign}(w) .
$$

If the weights have typical size $m$, the score moves by about $\epsilon\, m\, d$, which grows in proportion to the dimension $d$. A random perturbation with the same per-coordinate size has contributions that mostly cancel, and moves the score by only about $\epsilon\, m \sqrt{d}$. In a 1,000-dimensional input the coordinated push is up to about 30 times stronger than the random one. An image has hundreds of thousands of coordinates, so a change invisible in each pixel adds up to a large change in the score.

<figure>
<svg viewBox="0 0 340 250" width="340" role="img" aria-label="A point x inside a square of allowed perturbations; the corner of the square in the direction of the weight signs lies across the decision boundary">
  <g fill="none" stroke="currentColor">
    <path d="M70 20 L290 240" stroke-width="2"/>
    <rect x="85" y="105" width="90" height="90" stroke-width="1.2" stroke-dasharray="4 3"/>
    <path d="M130 150 L170 110" stroke-width="2"/>
    <path d="M130 150 L130 195 M130 150 L175 150" stroke-width="1" opacity="0.5"/>
  </g>
  <g fill="currentColor">
    <circle cx="130" cy="150" r="4"/><circle cx="175" cy="105" r="4"/>
    <path d="M175 105 L163 109 L171 117 Z"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="116" y="146" text-anchor="end">x</text>
    <text x="183" y="100">x + ε sign(w)</text>
    <text x="152" y="165" text-anchor="middle">ε</text><text x="122" y="178" text-anchor="end">ε</text>
    <text x="240" y="186" text-anchor="middle" transform="rotate(45 240 186)">decision boundary</text>
    <text x="12" y="226">predicted: cat</text>
    <text x="328" y="30" text-anchor="end">predicted: dog</text>
    <text x="12" y="244">dashed box: each coordinate within ε</text>
  </g>
</svg>
<figcaption>The allowed perturbations form a box around x. Its corner in the direction sign(w) is the worst case. In d dimensions that corner is ε√d away from x in straight-line distance even though no single coordinate moved by more than ε.</figcaption>
</figure>

The demonstration uses 1,000 features, each carrying a sliver of signal (its mean differs between the classes by about a fifth of its noise). No single feature is useful; together they give 99.6% accuracy.

```python
def make_many_weak(n, d, rng, strength=3.0):
    """Every one of d features carries a little signal: mean (strength / sqrt(d)) * s, noise sd 1."""
    y = (rng.random(n) < 0.5).astype(float)
    s = 2 * y - 1
    return s[:, None] * (strength / math.sqrt(d)) + rng.normal(0, 1.0, (n, d)), y


def fgsm(theta, X, y, eps):
    """Fast gradient sign method for logistic regression: one step of size eps in the L-infinity ball.
    The loss gradient with respect to x is (p - y) * w, so its sign is sign(p - y) * sign(w)."""
    p = predict_proba(theta, X)
    return X + eps * np.sign((p - y)[:, None] * theta[1:][None, :])


def pgd(theta, X, y, eps, step, n_steps):
    """Projected gradient descent attack: repeated small signed steps, clipped back into the ball."""
    X_adv = X.copy()
    for _ in range(n_steps):
        X_adv = fgsm(theta, X_adv, y, step)
        X_adv = X + np.clip(X_adv - X, -eps, eps)
    return X_adv


adv_rng = np.random.default_rng(5)
D = 1000
Xa_tr, ya_tr = make_many_weak(2000, D, adv_rng)
Xa_te, ya_te = make_many_weak(1000, D, adv_rng)
clf = fit_logistic(Xa_tr, ya_tr, l2=1.0, iters=3)
clean_acc = accuracy(clf, Xa_te, ya_te)
assert clean_acc > 0.95

EPS = 0.2                                              # one fifth of the noise in every coordinate
attacked = fgsm(clf, Xa_te, ya_te, EPS)
assert np.abs(attacked - Xa_te).max() <= EPS + 1e-12   # no coordinate moved by more than EPS
assert accuracy(clf, attacked, ya_te) < 0.05           # yet almost every prediction flips

# Random noise of exactly the same size per coordinate does nothing.
random_signs = adv_rng.choice([-1.0, 1.0], size=Xa_te.shape)
assert accuracy(clf, Xa_te + EPS * random_signs, ya_te) > clean_acc - 0.03

# The arithmetic behind it: the score moves by eps * ||w||_1 under attack, about eps * ||w||_2 at random.
w = clf[1:]
adv_shift = EPS * np.abs(w).sum()
typical_margin = np.median(np.abs(add_bias(Xa_te) @ clf))
assert adv_shift > 2 * typical_margin
assert EPS * np.linalg.norm(w) < 0.1 * typical_margin
assert np.abs(w).sum() / np.linalg.norm(w) > 0.7 * math.sqrt(D)      # the gap is a factor of about sqrt(d)

# For a linear model one signed step is already the worst case, so PGD lands on the same point.
pgd_points = pgd(clf, Xa_te[:50], ya_te[:50], EPS, step=EPS / 4, n_steps=10)
assert np.allclose(pgd_points, attacked[:50])
```

Moving every coordinate by 0.2, a fifth of its own noise level, takes accuracy from 99.6% to 0.2%. Random signs of the same magnitude cost nothing. The middle asserts are the arithmetic from above: the adversarial shift in the score is about twice the typical margin, the random shift is under a tenth of it, and their ratio is close to $\sqrt{d}$.

Dimension is what makes the budget small. Hold the clean accuracy fixed and vary the number of features:

```python
def flip_budget(d, rng):
    """Smallest per-coordinate eps that flips the median test point, for a model trained in d dimensions."""
    X, y = make_many_weak(2000, d, rng)
    X_new, y_new = make_many_weak(1000, d, rng)
    theta = fit_logistic(X, y, l2=1.0, iters=3)
    margins = np.abs(add_bias(X_new) @ theta)
    return accuracy(theta, X_new, y_new), np.median(margins) / np.abs(theta[1:]).sum()


dim_rng = np.random.default_rng(6)
results = [flip_budget(d, dim_rng) for d in (9, 90, 900)]
assert all(acc > 0.95 for acc, _ in results)                    # same clean accuracy at every width
budgets = [b for _, b in results]
assert budgets[0] > 2 * budgets[1] > 4 * budgets[2]             # the flip budget shrinks like 1 / sqrt(d)
```

With 9 features the median point needs every coordinate moved by about 1.0 (a full noise standard deviation) to flip. With 90 it needs 0.32, and with 900 it needs 0.10. A classifier that sums many weak pieces of evidence is accurate and fragile for the same reason.

### Attacks: FGSM and PGD

For a nonlinear model the same idea is applied to a local linear approximation: the gradient of the loss with respect to the input, computed by [backpropagation](../deep-learning/backpropagation).

The **fast gradient sign method** (FGSM, from the same Goodfellow paper) takes one step:

$$
x' = x + \epsilon \operatorname{sign}\bigl(\nabla_x L(\theta; x, y)\bigr) .
$$

**Projected gradient descent** (PGD; Madry and coauthors, 2018) repeats smaller signed steps of size $\alpha$, and after each one projects back into the allowed set around the original input, usually from a random starting point inside it:

$$
x^{(t+1)} = \Pi_{\lVert x' - x \rVert_\infty \le \epsilon}\Bigl(x^{(t)} + \alpha \operatorname{sign}\bigl(\nabla_x L(\theta; x^{(t)}, y)\bigr)\Bigr) .
$$

FGSM costs one gradient; PGD with $K$ steps costs $K$. For a linear model the gradient's sign never changes, so the two coincide, which the last assert above checks. For a deep network the loss surface curves, and PGD finds much stronger perturbations. It is the standard attack for evaluating a defence.

### Threat models

A claim of robustness is meaningless without a **threat model**: a statement of what the attacker can change and what the attacker knows.

- **What can change.** Usually a norm ball around the input. $L_\infty$ bounds the change to every coordinate (the box in the figure), $L_2$ bounds the straight-line distance, and $L_0$ bounds how many coordinates change at all (a few pixels, a few words). Norm balls are convenient stand-ins for "looks the same to a person", and robustness in one norm does not carry over to another, or to rotations, patches or paraphrases.
- **What is known.** A **white-box** attacker has the weights and can compute gradients. A **black-box** attacker can only query the model, and may see scores or only labels.

Black-box access is weak protection, because adversarial examples transfer. Papernot, McDaniel and Goodfellow (2016) trained a substitute model from a victim's answers to a modest number of queries, attacked the substitute, and found that most of the resulting examples fooled the victim too, including commercial services and other model families such as trees and SVMs. Models trained on similar data learn similar boundaries.

### Adversarial training

The defence with the best track record is the direct one: train on the worst case. **Adversarial training** minimizes the loss at the worst perturbation of each training point,

$$
\min_\theta \; \mathbb{E}_{(x, y)}\Bigl[\max_{\lVert \delta \rVert \le \epsilon} L(\theta; x + \delta, y)\Bigr] ,
$$

a min-max problem that the [game theory chapter](../math/game-theory#adversarial-examples-and-robust-optimization) treats as a game between a defender who commits to weights and an attacker who responds. Madry and coauthors approximate the inner maximum with PGD at every training step. For a linear model it is exact (every margin shrinks by $\epsilon \lVert w \rVert_1$), so the experiment below needs no inner loop.

The data follows a construction from Tsipras and coauthors (2019). One feature is large and agrees with the label 90% of the time. Two hundred more are individually weak and together nearly perfect.

```python
def make_robust_plus_weak(n, d, rng):
    """Feature 0 is large and right 90% of the time. The other d are weak but jointly very accurate."""
    y = (rng.random(n) < 0.5).astype(float)
    s = 2 * y - 1
    strong = np.where(rng.random(n) < 0.9, s, -s)
    weak = s[:, None] * (3.0 / math.sqrt(d)) + rng.normal(0, 1.0, (n, d))
    return np.column_stack([strong, weak]), y


def fit_adversarial(X, y, eps, lr=0.3, steps=400):
    """Minimize the worst-case logistic loss over an L-infinity ball of radius eps.

    For a linear model the inner maximum is exact: every margin drops by eps * ||w||_1.
    """
    s = 2 * y - 1
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        margin = s * (X @ w + b) - eps * np.abs(w).sum()
        g = -sigmoid(-margin)                                   # d loss / d margin
        w -= lr * ((g * s) @ X / len(y) - g.mean() * eps * np.sign(w))
        b -= lr * (g * s).mean()
    return np.concatenate([[b], w])


def robust_accuracy(theta, X, y, eps):
    s = 2 * y - 1
    return (s * (add_bias(X) @ theta) - eps * np.abs(theta[1:]).sum() > 0).mean()


at_rng = np.random.default_rng(7)
Xr_tr, yr_tr = make_robust_plus_weak(3000, 200, at_rng)
Xr_te, yr_te = make_robust_plus_weak(3000, 200, at_rng)
EPS_TRAIN = 0.4

standard = fit_adversarial(Xr_tr, yr_tr, eps=0.0)               # eps = 0 is ordinary training
hardened = fit_adversarial(Xr_tr, yr_tr, eps=EPS_TRAIN)

assert accuracy(standard, Xr_te, yr_te) > 0.97                  # uses every weak feature
assert robust_accuracy(standard, Xr_te, yr_te, EPS_TRAIN) < 0.05
assert robust_accuracy(hardened, Xr_te, yr_te, EPS_TRAIN) > 0.85
assert 0.86 < accuracy(hardened, Xr_te, yr_te) < 0.93           # the cost: clean accuracy falls to about 0.9
assert np.abs(hardened[2:]).sum() < 0.25 * np.abs(standard[2:]).sum()  # the weak features are all but dropped
```

Standard training uses all the weak features and reaches 99.9% clean accuracy, which an attacker with $\epsilon = 0.4$ drives to about 1%. Adversarial training drops the weak features, each of which can be flipped within the budget, and relies on the one feature too large to flip. It ends at about 90% whether attacked or not. That is the trade:

- **Clean accuracy falls.** The weak features were real signal. Tsipras and coauthors prove that in this kind of setting a robust classifier and a maximally accurate one must differ, so better optimization cannot remove the loss.
- **Compute rises.** PGD with $K$ steps makes each training step cost about $K + 1$ times as much.
- **The guarantee is narrow.** The model is robust to the perturbation set and $\epsilon$ it was trained against.

### Certified robustness

A **certified** defence offers proof instead of evidence: a guarantee that no perturbation inside a given ball changes the prediction. **Randomized smoothing** (Cohen, Rosenfeld and Kolter, 2019) is the method that scales. Replace the classifier $f$ by a smoothed one that returns whichever class $f$ predicts most often when Gaussian noise $\mathcal{N}(0, \sigma^2 I)$ is added to the input. If the top class has probability at least $p_A$ under noise and every other class at most $p_B$, the smoothed prediction provably cannot change within an $L_2$ radius of

$$
R = \frac{\sigma}{2}\bigl(\Phi^{-1}(p_A) - \Phi^{-1}(p_B)\bigr) ,
$$

where $\Phi^{-1}$ is the inverse standard normal CDF. With two classes, $p_B = 1 - p_A$ and the radius is $\sigma\, \Phi^{-1}(p_A)$. For a linear classifier that is exactly the distance to the decision boundary, which gives a check:

```python
def certified_radius(theta, x, sigma, n_samples, rng):
    """Randomized smoothing for a binary classifier: classify noisy copies of x, then certify.
    Returns (majority class, L2 radius sigma * Phi^{-1}(p_majority))."""
    noisy = x[None, :] + rng.normal(0, sigma, (n_samples, len(x)))
    p1 = (predict_proba(theta, noisy) > 0.5).mean()
    p_top = min(max(p1, 1 - p1), 1 - 1e-6)
    return int(p1 > 0.5), sigma * NormalDist().inv_cdf(p_top)


sm_rng = np.random.default_rng(8)
x_point = Xa_te[0]
_, radius = certified_radius(clf, x_point, sigma=2.0, n_samples=4000, rng=sm_rng)
true_distance = abs(clf[0] + clf[1:] @ x_point) / np.linalg.norm(clf[1:])
assert abs(radius - true_distance) < 0.15 * true_distance       # for a linear model the bound is tight
```

The costs: each prediction needs thousands of forward passes to estimate $p_A$ (in practice a statistical lower bound on it), the guarantee covers only the $L_2$ norm, and the base classifier must be trained to stay accurate under noise.

### Why defences that hide gradients fail

Many proposed defences made attacks fail without making the model robust: they added non-differentiable preprocessing, randomness or saturating layers, so that the gradient an attacker computes is useless. Athalye, Carlini and Wagner (2018) called this **obfuscated gradients** and showed it gives a false sense of security. They sorted the cases into three types (shattered gradients from non-differentiable steps, stochastic gradients from randomness, and vanishing or exploding gradients from very deep computation) and gave a workaround for each, such as a smooth approximation of the non-differentiable step on the backward pass, or averaging gradients over the randomness. Of the nine defences at ICLR 2018 that claimed white-box robustness without a certificate, seven relied on obfuscated gradients; their attacks fully defeated six and partially defeated one.

Whether an adversarial example exists is a property of the function. Hiding the gradient only makes it harder to find with one particular algorithm, and transfer and query-based attacks need no gradient at all. A defence must be tested with **adaptive attacks**, designed by someone who knows the defence. Tell-tale signs of masking: one-step attacks beating iterative ones, black-box attacks beating white-box ones, or accuracy that does not go to zero as $\epsilon$ becomes unbounded.

### Beyond images

- **Text.** Inputs are discrete, so there is no small step in input space. Attacks swap synonyms, insert typos or append token sequences, searching by gradients in embedding space or by trial. "Means the same to a reader" replaces the norm ball and is much harder to formalize.
- **Tabular fraud and abuse.** Here the adversary is real and paid. The attacker can change only what they control (amount, timing, device) and not what they do not (account age), and every change has a cost. Robustness analysis means asking which features are cheap to manipulate and how much the model leans on them.
- **The physical world.** Perturbations must survive printing, viewing angle and lighting. Eykholt and coauthors (2018) showed that sticker-like patterns on a real stop sign could make a classifier read it as another sign across distances and angles, including from a moving car.

## Two kinds of uncertainty

The rest of the chapter is about a model reporting what it does not know. "Uncertain" means two different things with different remedies.

**Aleatoric uncertainty** is the randomness in the outcome itself given the inputs: sensor noise, the genuine unpredictability of whether a particular patient responds. More training data does not shrink it, because it is a property of the world at that input. **Epistemic uncertainty** is uncertainty about the model, caused by having too little data to pin it down. More data in the right region shrinks it. Kendall and Gal (2017) brought the distinction into deep learning practice.

The right action differs. High aleatoric uncertainty says the outcome is unpredictable, so plan for a range. High epistemic uncertainty says the model has not seen enough like this, so collect data, defer, or distrust the prediction.

<figure>
<svg viewBox="0 0 360 262" width="360" role="img" aria-label="A regression fit with a shaded noise band that is wide on the left and narrow in the middle, and dashed ensemble-spread lines that are tight over the data and fan out where there is no data">
  <path d="M30.0 32.3 L37.5 42.9 L45.0 53.5 L52.5 64.0 L60.0 74.2 L67.5 84.1 L75.0 93.3 L82.5 101.7 L90.0 109.2 L97.5 115.6 L105.0 120.7 L112.5 124.5 L120.0 127.0 L127.5 128.0 L135.0 127.7 L142.5 126.2 L150.0 123.5 L157.5 119.8 L165.0 115.3 L172.5 110.3 L180.0 105.0 L180.0 115.0 L172.5 121.6 L165.0 128.0 L157.5 134.1 L150.0 139.6 L142.5 144.3 L135.0 148.2 L127.5 151.1 L120.0 153.0 L112.5 153.9 L105.0 153.8 L97.5 152.9 L90.0 151.3 L82.5 149.2 L75.0 146.8 L67.5 144.4 L60.0 142.3 L52.5 140.7 L45.0 140.0 L37.5 140.4 L30.0 142.3 Z" fill="currentColor" opacity="0.2"/>
  <g fill="none" stroke="currentColor">
    <path d="M30 20 L30 200 L330 200" stroke-width="1.2"/>
    <path d="M180 20 L180 200" stroke-width="1" stroke-dasharray="2 4" opacity="0.6"/>
    <path d="M30.0 87.3 L37.5 91.6 L45.0 96.7 L52.5 102.3 L60.0 108.2 L67.5 114.2 L75.0 120.0 L82.5 125.5 L90.0 130.3 L97.5 134.3 L105.0 137.3 L112.5 139.2 L120.0 140.0 L127.5 139.6 L135.0 138.0 L142.5 135.2 L150.0 131.5 L157.5 126.9 L165.0 121.7 L172.5 116.0 L180.0 110.0" stroke-width="2.2"/>
    <path d="M180.0 110.0 L187.5 104.0 L195.0 98.3 L202.5 93.1 L210.0 88.5 L217.5 84.8 L225.0 82.0 L232.5 80.4 L240.0 80.0 L247.5 80.8 L255.0 82.7 L262.5 85.7 L270.0 89.7 L277.5 94.5 L285.0 100.0 L292.5 105.8 L300.0 111.8 L307.5 117.7 L315.0 123.3 L322.5 128.4 L330.0 132.7" stroke-width="1.2" opacity="0.6"/>
    <path d="M30.0 84.9 L37.5 89.2 L45.0 94.3 L52.5 99.9 L60.0 105.8 L67.5 111.8 L75.0 117.6 L82.5 123.1 L90.0 127.9 L97.5 131.9 L105.0 134.9 L112.5 136.8 L120.0 137.6 L127.5 137.2 L135.0 135.6 L142.5 132.8 L150.0 129.1 L157.5 124.5 L165.0 119.3 L172.5 113.6 L180.0 107.6 L187.5 101.4 L195.0 94.9 L202.5 88.3 L210.0 81.9 L217.5 75.8 L225.0 70.1 L232.5 65.1 L240.0 60.7 L247.5 57.0 L255.0 53.9 L262.5 51.4 L270.0 49.3 L277.5 47.5 L285.0 45.8 L292.5 44.0 L300.0 41.8 L307.5 39.0 L315.0 35.3 L322.5 30.7 L330.0 24.7" stroke-width="1.5" stroke-dasharray="5 4"/>
    <path d="M30.0 89.7 L37.5 94.0 L45.0 99.1 L52.5 104.7 L60.0 110.6 L67.5 116.6 L75.0 122.4 L82.5 127.9 L90.0 132.7 L97.5 136.7 L105.0 139.7 L112.5 141.6 L120.0 142.4 L127.5 142.0 L135.0 140.4 L142.5 137.6 L150.0 133.9 L157.5 129.3 L165.0 124.1 L172.5 118.4 L180.0 112.4 L187.5 106.7 L195.0 101.8 L202.5 97.8 L210.0 95.1 L217.5 93.8 L225.0 93.9 L232.5 95.8 L240.0 99.3 L247.5 104.6 L255.0 111.5 L262.5 120.1 L270.0 130.2 L277.5 141.6 L285.0 154.1 L292.5 167.6 L300.0 181.7 L307.5 196.4" stroke-width="1.5" stroke-dasharray="5 4"/>
  </g>
  <g fill="currentColor" opacity="0.7"><circle cx="65.7" cy="131.9" r="2"/><circle cx="120.6" cy="142.3" r="2"/><circle cx="123.9" cy="138.7" r="2"/><circle cx="155.6" cy="127.8" r="2"/><circle cx="68.9" cy="109.0" r="2"/><circle cx="100.5" cy="96.7" r="2"/><circle cx="155.5" cy="135.2" r="2"/><circle cx="52.6" cy="97.0" r="2"/><circle cx="125.2" cy="133.3" r="2"/><circle cx="141.2" cy="141.3" r="2"/><circle cx="130.7" cy="127.7" r="2"/><circle cx="118.7" cy="134.1" r="2"/><circle cx="75.2" cy="85.2" r="2"/><circle cx="100.9" cy="131.2" r="2"/><circle cx="137.8" cy="129.6" r="2"/><circle cx="168.2" cy="123.7" r="2"/><circle cx="89.2" cy="125.0" r="2"/><circle cx="170.3" cy="121.6" r="2"/><circle cx="161.8" cy="122.0" r="2"/><circle cx="62.5" cy="103.5" r="2"/><circle cx="174.8" cy="118.8" r="2"/><circle cx="75.2" cy="110.4" r="2"/><circle cx="106.1" cy="145.2" r="2"/><circle cx="117.8" cy="134.4" r="2"/><circle cx="117.6" cy="128.6" r="2"/><circle cx="169.3" cy="121.8" r="2"/><circle cx="158.5" cy="119.3" r="2"/><circle cx="54.5" cy="106.0" r="2"/><circle cx="159.1" cy="116.0" r="2"/><circle cx="115.4" cy="144.1" r="2"/><circle cx="137.1" cy="134.3" r="2"/><circle cx="116.0" cy="122.8" r="2"/><circle cx="72.7" cy="84.9" r="2"/><circle cx="178.5" cy="108.6" r="2"/><circle cx="43.3" cy="86.0" r="2"/><circle cx="52.6" cy="127.3" r="2"/><circle cx="74.1" cy="115.0" r="2"/><circle cx="36.6" cy="157.6" r="2"/><circle cx="122.2" cy="127.2" r="2"/><circle cx="79.6" cy="116.1" r="2"/><circle cx="162.1" cy="118.5" r="2"/><circle cx="179.8" cy="110.7" r="2"/><circle cx="76.5" cy="100.3" r="2"/><circle cx="34.7" cy="68.5" r="2"/><circle cx="59.6" cy="134.2" r="2"/><circle cx="53.4" cy="84.1" r="2"/></g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="36" y="16">noisy data</text>
    <text x="140" y="190" text-anchor="middle">clean data</text>
    <text x="255" y="190" text-anchor="middle">no data</text>
    <text x="180" y="216" text-anchor="middle">input x</text>
    <text x="30" y="238">Shaded: aleatoric (noise the model predicts).</text>
    <text x="30" y="254">Dashed: epistemic (spread of an ensemble).</text>
  </g>
</svg>
<figcaption>One regression, two kinds of uncertainty. On the left there is plenty of data and it is noisy: the noise band is wide and the ensemble agrees. On the right there is no data: the predicted noise says nothing useful and the ensemble members fan apart.</figcaption>
</figure>

### Predicting a variance

For aleatoric uncertainty, let the model output a spread as well as a mean. **Heteroscedastic regression** means the noise level depends on the input, and the model predicts both $\mu(x)$ and $\sigma^2(x)$. Assuming Gaussian noise, the negative log-likelihood of one observation is

$$
-\log p(y \mid x) = \frac{1}{2}\log\bigl(2\pi\,\sigma^2(x)\bigr) + \frac{\bigl(y - \mu(x)\bigr)^2}{2\,\sigma^2(x)} .
$$

The second term is squared error divided by the predicted variance, so the model can excuse a large miss by claiming a large variance. The first term charges for that claim. The minimum is at a variance equal to the actual squared error in that neighbourhood. With $\sigma^2$ held constant the first term is a constant and this is ordinary [least squares](./linear-models#why-squared-error-the-maximum-likelihood-view). Networks usually output $\log \sigma^2$ so that the variance is positive without a constraint.

The code fits this loss with a polynomial mean and a log-variance that is linear in $x$. The data covers only $x \in [-4, 0]$, with noise that is large on the left and small on the right.

```python
def poly_features(x, degree=5):
    return np.column_stack([(x / 4.0) ** k for k in range(degree + 1)])


def true_noise_sd(x):
    return np.exp(-0.6 * x - 2.2)            # about 1.2 at x = -4, about 0.11 at x = 0


def make_regression(n, rng):
    """Inputs only cover [-4, 0]. Noise is large on the left and small on the right."""
    x = rng.uniform(-4.0, 0.0, n)
    return x, np.sin(x) + true_noise_sd(x) * rng.normal(size=n)


def fit_heteroscedastic(x, y, rounds=10):
    """Mean = polynomial in x, log variance = a + b x. Minimizes the Gaussian negative log-likelihood
    by alternating: weighted least squares for the mean, Newton steps for the variance."""
    Phi, Psi = poly_features(x), np.column_stack([np.ones(len(x)), x])
    v = np.array([np.log(y.var()), 0.0])
    for _ in range(rounds):
        prec = np.exp(-Psi @ v)                                            # 1 / sigma^2 per row
        beta = np.linalg.solve((Phi * prec[:, None]).T @ Phi + 1e-8 * np.eye(Phi.shape[1]),
                               Phi.T @ (prec * y))
        r2 = (y - Phi @ beta) ** 2
        for _ in range(5):
            u = r2 * np.exp(-Psi @ v)                                      # squared standardized residual
            v -= np.linalg.solve((Psi * u[:, None]).T @ Psi, Psi.T @ (1 - u))
    return beta, v


def gaussian_nll(y, mean, var):
    return 0.5 * np.mean(np.log(2 * np.pi * var) + (y - mean) ** 2 / var)


unc_rng = np.random.default_rng(9)
xr, yr = make_regression(600, unc_rng)
xr_new, yr_new = make_regression(4000, unc_rng)
beta, v = fit_heteroscedastic(xr, yr)

# Aleatoric: the learned noise level matches the truth where there is data.
learned_sd = lambda x: np.exp(0.5 * (v[0] + v[1] * np.asarray(x)))
assert abs(learned_sd(-3.5) / true_noise_sd(-3.5) - 1) < 0.2
assert abs(learned_sd(-0.5) / true_noise_sd(-0.5) - 1) < 0.2

# Scored by held-out NLL, an input-dependent variance beats one constant variance.
mean_new = poly_features(xr_new) @ beta
constant_var = np.mean((yr - poly_features(xr) @ beta) ** 2)
assert gaussian_nll(yr_new, mean_new, learned_sd(xr_new) ** 2) < gaussian_nll(yr_new, mean_new, constant_var) - 0.2


def bootstrap_ensemble(x, y, n_models, rng):
    """Each member is the same model fitted to a resample of the rows (drawn with replacement)."""
    members = []
    for _ in range(n_models):
        idx = rng.integers(0, len(x), len(x))
        members.append(fit_heteroscedastic(x[idx], y[idx])[0])
    return np.array(members)


def epistemic_sd(members, x):
    return (poly_features(np.atleast_1d(x)) @ members.T).std(axis=1)


ens = bootstrap_ensemble(xr, yr, 30, unc_rng)

# Left region: plenty of data, lots of noise. Aleatoric dominates.
assert learned_sd(-3.5) > 4 * epistemic_sd(ens, -3.5)[0]
# Right of the data: no observations at all. The members fan out and epistemic dominates.
assert epistemic_sd(ens, 3.0)[0] > 20 * epistemic_sd(ens, -2.0)[0]
assert epistemic_sd(ens, 3.0)[0] > 10 * learned_sd(3.0)

# Four times the data: epistemic uncertainty roughly halves, the noise estimate does not move.
xr_big, yr_big = make_regression(2400, unc_rng)
beta_big, v_big = fit_heteroscedastic(xr_big, yr_big)
ens_big = bootstrap_ensemble(xr_big, yr_big, 30, unc_rng)
assert epistemic_sd(ens_big, -2.0)[0] < 0.75 * epistemic_sd(ens, -2.0)[0]
assert abs(np.exp(0.5 * (v_big[0] + v_big[1] * -3.5)) / learned_sd(-3.5) - 1) < 0.15
```

### Disagreement as epistemic uncertainty

A predicted variance cannot capture epistemic uncertainty, because it is itself a learned function with nothing to constrain it where there is no data. In the experiment the variance head extrapolates to a noise level of about 0.02 at $x = 3$, a confident claim about a region it has never observed.

The standard remedy is to train several models and measure how much they disagree. Where data pins the function down, every plausible fit passes through the same place. Elsewhere the fits are free to differ, and they do. For an ensemble of $M$ members, each predicting a mean $\mu_m(x)$ and variance $\sigma_m^2(x)$, the law of total variance splits the predictive variance into the two kinds:

$$
\operatorname{Var}[y \mid x] \approx \underbrace{\frac{1}{M}\sum_{m} \sigma_m^2(x)}_{\text{aleatoric}} + \underbrace{\frac{1}{M}\sum_{m} \bigl(\mu_m(x) - \bar\mu(x)\bigr)^2}_{\text{epistemic}} .
$$

The second half of the code builds a bootstrap ensemble of 30 fits. At $x = -3.5$, inside the noisy data, the noise standard deviation is about 0.9 and the members disagree by only 0.07: aleatoric dominates. At $x = 3$, where there is no data, the members disagree by far more than the whole range of the training targets. Quadrupling the data halves the disagreement inside the data region, as $1/\sqrt{n}$ predicts, and leaves the noise estimate where it was. The kind that shrinks with data is the epistemic one.

Three ways to get the set of models, in rough order of cost:

- **Deep ensembles** (Lakshminarayanan, Pritzel and Blundell, 2017). Train the same network several times from different random initializations and average. For a neural network, different starting points reach different solutions, which supplies the diversity. The models in this chapter have a single optimum, so the code resamples the data instead ([bagging](./trees-and-ensembles#bagging)). Ensembles cost $M$ times the training and inference, and they are the baseline to beat: in a large comparison under dataset shift, Ovadia and coauthors (2019) found that post-hoc calibration degraded as shift increased and that methods which average over several models held up best. The [Gaussian process chapter](./gaussian-processes#gps-neural-networks-and-deep-ensembles) compares them with an exact posterior.
- **MC dropout** (Gal and Ghahramani, 2016). Leave [dropout](../deep-learning/training-techniques#dropout) switched on at prediction time and run the network several times; each pass samples a different thinned network. The paper interprets this as approximate Bayesian inference. It needs one trained model, and its estimates are generally less reliable than an ensemble's.
- **Bayesian last layer.** Treat the network up to its final layer as a fixed feature map $\phi(x)$ and do exact [Bayesian linear regression](./gaussian-processes#the-weight-space-view) on the last layer alone. With noise variance $\sigma^2$ and prior variance $\tau^2$, the posterior covariance of the weights is $\Sigma = (\Phi^\top \Phi / \sigma^2 + I / \tau^2)^{-1}$, and the epistemic variance at a new input is $\phi(x)^\top \Sigma\, \phi(x)$: small when $\phi(x)$ lies along directions the training features covered, large otherwise. It costs one matrix inverse.

```python
def last_layer_sd(Phi_train, noise_var, Phi_query, prior_var=10.0):
    """Epistemic sd of a Bayesian linear layer on fixed features: sqrt(phi^T Sigma phi)."""
    Sigma = np.linalg.inv(Phi_train.T @ Phi_train / noise_var + np.eye(Phi_train.shape[1]) / prior_var)
    return np.sqrt(np.einsum("nd,de,ne->n", Phi_query, Sigma, Phi_query))


bll = last_layer_sd(poly_features(xr), constant_var, poly_features(np.array([-2.0, 3.0])))
assert bll[1] > 20 * bll[0]                    # same shape as the ensemble: narrow on data, wide off it
```

None of these is a guarantee. They approximate a [posterior](../math/bayesian-inference#what-a-posterior-is) under modelling assumptions, and members that share a blind spot agree confidently and wrongly. A statement that holds regardless of the model needs a different tool.

## Conformal prediction

**Conformal prediction** is a method that wraps any trained model and turns its point predictions into prediction sets that contain the true answer with a probability you choose, such as 90%. Developed by Vovk, Gammerman and Saunders, it assumes nothing about the model or the shape of the data distribution, and its guarantee holds for finite samples. It is the most practical tool in this chapter: a few lines of code and no retraining.

### Split conformal, step by step

<figure>
<svg viewBox="0 0 340 300" width="340" role="img" aria-label="Split conformal prediction as a flow: split the data, fit a model on one part, score the other part, take a quantile of the scores, and use it as the interval half-width">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="90" y="6" width="160" height="30" rx="4"/>
    <rect x="6" y="66" width="158" height="46" rx="4"/><rect x="176" y="66" width="158" height="46" rx="4"/>
    <rect x="30" y="142" width="280" height="46" rx="4"/>
    <rect x="30" y="218" width="280" height="46" rx="4"/>
    <path d="M130 36 L90 62 M210 36 L250 62 M85 112 L85 127 L160 127 L160 138 M255 112 L255 127 L180 127 L180 138 M170 188 L170 214"/>
  </g>
  <g fill="currentColor">
    <path d="M85 66 L88 57 L95 63 Z"/><path d="M255 66 L245 63 L252 57 Z"/><path d="M160 142 L156 133 L164 133 Z"/><path d="M180 142 L176 133 L184 133 Z"/><path d="M170 218 L166 209 L174 209 Z"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="170" y="26">labelled data</text>
    <text x="85" y="86">training split</text><text x="85" y="102">fit any model f</text>
    <text x="255" y="86">calibration split</text><text x="255" y="102">n rows, never fitted</text>
    <text x="170" y="162">score each calibration row: |y − f(x)|</text><text x="170" y="178">q = the ⌈(n+1)(1−α)⌉-th smallest score</text>
    <text x="170" y="238">new input x</text><text x="170" y="254">output the interval f(x) ± q</text>
    <text x="170" y="288">Covers the true y with probability at least 1 − α.</text>
  </g>
</svg>
<figcaption>Split conformal prediction for regression. The model is fitted once and never touched again; the calibration rows only measure how wrong it tends to be.</figcaption>
</figure>

Pick a miscoverage level $\alpha$ (0.1 for 90% coverage).

1. **Split.** Divide the labelled data into a training part and a **calibration set** of $n$ rows that the model never sees during fitting.
2. **Fit.** Train any model $f$ on the training part.
3. **Score.** Choose a **nonconformity score** $s(x, y)$, a number that is large when the label $y$ disagrees with what the model expects at $x$. For regression the simplest is the absolute residual $\lvert y - f(x) \rvert$. Compute $s_i = s(x_i, y_i)$ on each calibration row.
4. **Take the quantile.** Let $\hat q$ be the $\lceil (n + 1)(1 - \alpha) \rceil$-th smallest of the $n$ calibration scores.
5. **Predict.** For a new input, output every label whose score is at most $\hat q$, the set $C(x) = \{\, y : s(x, y) \le \hat q \,\}$. With the absolute residual this is the interval $[f(x) - \hat q,\; f(x) + \hat q]$.

With $n = 19$ and $\alpha = 0.1$, for example, $\lceil 20 \times 0.9 \rceil = 18$, so $\hat q$ is the second largest residual.

### The guarantee and its one assumption

A sequence of random variables is called **exchangeable** if its joint distribution does not change when the order is shuffled. I.i.d. data is exchangeable, and exchangeability is slightly weaker. If the calibration rows and the new test row are exchangeable, then

$$
1 - \alpha \;\le\; P\bigl(y_{\text{new}} \in C(x_{\text{new}})\bigr) \;\le\; 1 - \alpha + \frac{1}{n + 1} ,
$$

with the upper bound requiring that the scores have no ties. Nothing is assumed about the model. It can be badly wrong, and the sets are then wide, but they are still valid. This property is called **marginal coverage**: the probability is an average over the draw of the calibration set and the test point together.

**Proof sketch.** Write $s_{n+1}$ for the score of the test row at its true label. The test row is covered exactly when $s_{n+1} \le \hat q$. The model was fixed before any of these $n + 1$ rows were looked at, so the $n + 1$ scores are exchangeable, and with no ties the rank of $s_{n+1}$ among them is equally likely to be any of $1, 2, \ldots, n + 1$. The test score is at most the $k$-th smallest calibration score exactly when its rank among all $n + 1$ is at most $k$, which has probability $k / (n + 1)$. Choosing $k = \lceil (n + 1)(1 - \alpha) \rceil$ makes that at least $1 - \alpha$, and less than $1 - \alpha + 1/(n + 1)$.

The proof shows where the **finite-sample correction** comes from. The test point is one of $n + 1$ exchangeable values, so the right index is computed from $n + 1$, not $n$. Taking the plain $1 - \alpha$ empirical quantile of the calibration scores instead under-covers, and noticeably so when $n$ is small. If $\lceil (n + 1)(1 - \alpha) \rceil > n$ (fewer than 9 calibration rows at $\alpha = 0.1$), the only valid set is everything.

```python
def conformal_quantile(scores, alpha):
    """The ceil((n + 1)(1 - alpha))-th smallest calibration score. O(n log n)."""
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    return np.inf if k > n else np.sort(scores)[k - 1]


def make_wavy(n, rng, lo=-4.0, hi=0.0):
    x = rng.uniform(lo, hi, n)
    return x, np.sin(x) + true_noise_sd(x) * rng.normal(size=n)


cp_rng = np.random.default_rng(10)
ALPHA = 0.1

# 1. Fit any model on the training split. A straight line is a poor fit here, on purpose.
x_fit, y_fit = make_wavy(500, cp_rng)
line = np.polyfit(x_fit, y_fit, 1)
predict_line = lambda x: np.polyval(line, x)

# 2-4. Calibrate, take the quantile, and check coverage on fresh points. Repeat with new draws.
coverages, n_cal = [], 200
for _ in range(400):
    x_cal, y_cal = make_wavy(n_cal, cp_rng)
    q = conformal_quantile(np.abs(y_cal - predict_line(x_cal)), ALPHA)
    x_new, y_new = make_wavy(200, cp_rng)
    coverages.append((np.abs(y_new - predict_line(x_new)) <= q).mean())
exact = math.ceil((n_cal + 1) * (1 - ALPHA)) / (n_cal + 1)         # 181 / 201
assert 1 - ALPHA <= exact <= 1 - ALPHA + 1 / (n_cal + 1)
assert abs(np.mean(coverages) - exact) < 0.005                     # the guarantee holds, bad model and all

# The finite-sample correction matters when the calibration set is small.
naive_cov, corrected_cov = [], []
for _ in range(4000):
    x_cal, y_cal = make_wavy(19, cp_rng)
    scores = np.abs(y_cal - predict_line(x_cal))
    x_one, y_one = make_wavy(1, cp_rng)
    miss = abs(y_one[0] - predict_line(x_one[0]))
    naive_cov.append(miss <= np.quantile(scores, 1 - ALPHA))
    corrected_cov.append(miss <= conformal_quantile(scores, ALPHA))
assert np.mean(naive_cov) < 0.885                                  # the plain 90% quantile under-covers
assert abs(np.mean(corrected_cov) - 0.90) < 0.015                  # the 18th of 19 scores gives 18/20
```

A straight line fitted to a sine wave with uneven noise is a poor model, and across 400 fresh calibration sets the intervals cover 90.06% of new points against a predicted $181/201 = 90.05\%$. With only 19 calibration rows, the corrected quantile covers 90% and the naive one about 87%.

### What the guarantee does not give

**Conditional coverage.** The 90% is an average over all inputs. It is not a promise of 90% for inputs like this one. Constant-width intervals on unevenly noisy data are too narrow where noise is large and too wide where it is small, and the errors cancel in the average. Exact coverage conditional on every possible input is provably unattainable without distributional assumptions, except by sets too wide to be useful, since no finite sample contains enough rows at any single $x$. What can be done is to choose a score that adapts.

**A fixed calibration set.** The guarantee also averages over calibration sets. For the one set you drew, coverage on future data is random, centred near $1 - \alpha$ with a standard deviation of roughly $\sqrt{\alpha(1 - \alpha)/n}$: about one percentage point at $n = 1{,}000$ and $\alpha = 0.1$. A larger calibration set makes the realized coverage more dependable. It does not make the intervals narrower.

**A useful width.** A poor model gives valid but wide sets.

### Adaptive scores

Two standard regression variants make the width depend on the input.

- **Normalized scores.** Use $s(x, y) = \lvert y - f(x) \rvert / \hat\sigma(x)$, where $\hat\sigma$ is any estimate of spread, such as the heteroscedastic model from the previous section. The interval becomes $f(x) \pm \hat q\, \hat\sigma(x)$.
- **Conformalized quantile regression** (Romano, Patterson and Candès, 2019). Train two [quantile regressors](./time-series#quantile-forecasts-and-pinball-loss) for the $\alpha/2$ and $1 - \alpha/2$ quantiles, $\hat q_{\text{lo}}(x)$ and $\hat q_{\text{hi}}(x)$. Score each calibration row by how far the label falls outside that band, $s = \max\bigl(\hat q_{\text{lo}}(x) - y,\; y - \hat q_{\text{hi}}(x)\bigr)$, and widen (or shrink) the band by $\hat q$ on both sides.

Either way the marginal guarantee is untouched, because it holds for any score. The score only determines how tight the sets are and how close they come to conditional coverage.

```python
x_cal, y_cal = make_wavy(2000, cp_rng)
x_new, y_new = make_wavy(20_000, cp_rng)
noisy, quiet = x_new < -3.0, x_new > -1.0

# Constant-width intervals: right on average, wrong in both regions.
q_abs = conformal_quantile(np.abs(y_cal - predict_line(x_cal)), ALPHA)
covered = np.abs(y_new - predict_line(x_new)) <= q_abs
assert abs(covered.mean() - 0.9) < 0.02
assert covered[noisy].mean() < 0.75 and covered[quiet].mean() > 0.97

# Normalized scores: divide each residual by a predicted spread, so the interval is mu(x) +- q * sd(x).
beta_cp, v_cp = fit_heteroscedastic(x_fit, y_fit)
mu = lambda x: poly_features(x) @ beta_cp
sd = lambda x: np.exp(0.5 * (v_cp[0] + v_cp[1] * x))
q_norm = conformal_quantile(np.abs(y_cal - mu(x_cal)) / sd(x_cal), ALPHA)
covered_norm = np.abs(y_new - mu(x_new)) <= q_norm * sd(x_new)
assert abs(covered_norm.mean() - 0.9) < 0.02                       # same marginal guarantee
assert abs(covered_norm[noisy].mean() - 0.9) < 0.04                # and now close to 90% in each region
assert abs(covered_norm[quiet].mean() - 0.9) < 0.04
assert 2 * q_norm * sd(-0.5) < 0.5 * 2 * q_abs                     # with much shorter intervals where it is quiet

# Covariate shift breaks exchangeability, and the guarantee goes with it.
x_shift, y_shift = make_wavy(20_000, cp_rng, lo=-4.0, hi=-3.0)     # deployment only sees the noisy region
assert (np.abs(y_shift - predict_line(x_shift)) <= q_abs).mean() < 0.75
```

With constant-width intervals, coverage is 70% in the noisy region and 99% in the quiet one. With normalized scores both are within a few points of 90%, and intervals in the quiet region are less than half as wide.

### Classification sets

For classification the set is a list of labels. The simplest score is one minus the probability the model gives the true class, $s(x, y) = 1 - \hat p_y(x)$. After computing $\hat q$, the prediction set is every class with probability at least $1 - \hat q$.

```python
def make_overlapping(n, rng):
    y = rng.integers(0, 3, n)
    return 0.6 * CENTERS[y] + rng.normal(0, 1.0, (n, 2)), y


cc_rng = np.random.default_rng(11)
Xc_tr, yc_tr = make_overlapping(3000, cc_rng)
Xc_cal, yc_cal = make_overlapping(1000, cc_rng)
Xc_te, yc_te = make_overlapping(20_000, cc_rng)
Wc = fit_softmax(Xc_tr, yc_tr, 3)

P_cal = softmax(logits_of(Wc, Xc_cal))
cal_scores = 1 - P_cal[np.arange(len(yc_cal)), yc_cal]     # nonconformity: 1 - probability of the true class
q_cls = conformal_quantile(cal_scores, ALPHA)

P_te = softmax(logits_of(Wc, Xc_te))
pred_sets = P_te >= 1 - q_cls                               # boolean matrix: is class k in the set?
set_covers = pred_sets[np.arange(len(yc_te)), yc_te]
set_sizes = pred_sets.sum(axis=1)

top1_accuracy = (P_te.argmax(axis=1) == yc_te).mean()
assert top1_accuracy < 0.8                                  # the classifier alone is right under 80% of the time
assert abs(set_covers.mean() - 0.9) < 0.025                 # the sets contain the truth about 90% of the time
assert 1.0 < set_sizes.mean() < 2.0                         # by naming more than one class when unsure
confident = P_te.max(axis=1) > 0.9
assert set_sizes[confident].mean() < set_sizes[~confident].mean()
```

The classifier's top choice is right 76% of the time. The conformal sets contain the true class about 89% of the time (the target is 90%, and a single calibration set of 1,000 rows lands within a point or two of it), and they manage it by growing: about two thirds of inputs get a single label, most of the rest get two, and a few get all three. The plain score tends to over-cover easy inputs and under-cover hard ones. **Adaptive prediction sets** (Romano, Sesia and Candès, 2020) instead add classes in order of probability until a calibrated cumulative mass is reached, which evens coverage out.

### What breaks under shift

Exchangeability is the one assumption, and distribution shift is exactly its failure. In the last assert of the regression code, deployment inputs come only from the noisy region and coverage falls from 90% to about 70%, with no warning from the method itself.

Partial repairs exist. Under covariate shift with a known or estimated density ratio, **weighted conformal prediction** (Tibshirani, Barber, Candès and Ramdas, 2019) reweights the calibration scores by the same importance weights as earlier in this chapter and restores coverage, subject to the same overlap and weight-variance limits. For data that arrives over time, calibrating on a recent window keeps coverage close to target, the same logic as [prediction intervals from backtest errors](./time-series#prediction-intervals). Under concept shift only fresh labelled calibration data helps, and that is cheap: recalibrating needs a few hundred rows and no gradient steps.

## Selective prediction

If a model can tell which of its predictions are shaky, the simplest use of that knowledge is not to make them. **Selective prediction** (also called classification with a reject option) pairs a model with a rule that decides, per input, whether to answer or to **abstain**: hand the case to a person, a slower model, or a safe default.

The usual rule is a threshold on a confidence score: answer when confidence is at least $\tau$. Two numbers describe the result. **Coverage** is the fraction of inputs answered. **Selective risk** is the error rate on the answered inputs. (This is a different quantity from conformal coverage.) Sweeping $\tau$ from high to low traces the **risk-coverage curve**. With a good confidence score, errors concentrate among the last inputs to be admitted.

```python
def risk_coverage(confidence, correct):
    """Error rate on the most-confident fraction c of inputs, for every c. O(n log n)."""
    order = np.argsort(-confidence)
    errors = np.cumsum(~correct[order])
    kept = np.arange(1, len(correct) + 1)
    return kept / len(correct), errors / kept


conf_te = P_te.max(axis=1)
correct_te = P_te.argmax(axis=1) == yc_te
coverage, risk = risk_coverage(conf_te, correct_te)
full_risk = risk[-1]
at = lambda c: risk[np.searchsorted(coverage, c)]
assert at(0.25) < at(0.5) < at(0.75) < full_risk            # answering less means erring less
assert at(0.5) < 0.5 * full_risk


def threshold_for_risk(confidence, correct, target):
    """Lowest confidence threshold whose selective error on this sample is at most `target`."""
    cov, rsk = risk_coverage(confidence, correct)
    ok = np.nonzero(rsk <= target)[0]
    return np.inf if len(ok) == 0 else np.sort(confidence)[::-1][ok[-1]]


# Choose the threshold on held-out data, then check it on data the threshold never saw.
Xc_hold, yc_hold = make_overlapping(5000, cc_rng)
P_hold = softmax(logits_of(Wc, Xc_hold))
tau = threshold_for_risk(P_hold.max(axis=1), P_hold.argmax(axis=1) == yc_hold, target=0.10)
answered = conf_te >= tau
assert abs((~correct_te[answered]).mean() - 0.10) < 0.02    # about 10% error on what it answers
assert 0.3 < answered.mean() < 0.9                          # at the cost of deferring the rest

# The same rule on far-away inputs defers nothing: confidence is not a novelty detector.
assert (softmax(logits_of(Wc, far)).max(axis=1) >= tau).mean() > 0.99
```

Answering everything gives 24% error. Answering only the more confident half gives 9%, and the most confident quarter 4%. Choosing the threshold for a 10% target on held-out data yields a model that answers 55% of inputs with a 10.2% error rate on fresh data.

- **The curve depends only on ranking.** Any monotone transformation of the confidence gives the same risk-coverage curve, so [calibration](./evaluation-metrics#calibration) is not required to draw it. Calibration matters when the threshold must mean something by itself, such as "defer below 80%" in a policy.
- **A threshold tuned on a sample is an estimate.** The realized risk fluctuates around the target. Geifman and El-Yaniv (2017) choose the threshold so that the risk bound holds with high probability over the held-out sample, which costs a little coverage.
- **It inherits every failure of the confidence score.** The last assert sends the far-away outliers from the OOD section through the same rule, and it defers none of them, since their softmax confidence is near 1. Abstention by confidence protects against inputs near the decision boundary and needs an OOD score beside it for inputs far from the data.

Deferral has a cost too: reviewers get the hardest cases and their capacity is finite, so what matters is the error of the whole system at the volume the fallback can handle.

## The same ideas in language models

Every phenomenon in this chapter reappears in large language models under another name.

**Distribution shift is a prompt unlike the training data.** A language model's inputs are whatever people type. A rare language, an unfamiliar format or a newly released library is covariate shift, and [prompt brittleness](../llms/prompting-and-test-time-compute#why-prompts-are-brittle) is what it looks like from outside. Benchmarks play the flattering test set, with the added problem that test items leak into training data ([what goes wrong with benchmarks](../llms/evaluation-and-rag#what-goes-wrong-with-benchmarks)).

**Hallucination is a failure to signal uncertainty.** Asked about something it has little information on, a model still produces fluent, specific text, because plausible continuation is what it was trained for. As with softmax far from the data, the output format has no built-in way to say "I have not seen this", so epistemic uncertainty comes out looking like knowledge.

**Token probabilities are not answer confidence.** The model does assign a probability to every token, and it is tempting to multiply them and call the result confidence. It measures the wrong thing. The probability of a particular string is split among every way of phrasing the same answer, so a correct answer with many paraphrases can have a lower probability than a wrong answer with one natural wording. It also falls with length, whatever the content. A confidence the model states in words is itself generated text and must be validated like any other output.

**Sampling gives a usable signal.** Draw several answers at a non-zero temperature and measure agreement. This is ensemble disagreement, using samples from one model instead of several models: if the answers scatter, the model is uncertain. [Self-consistency](../llms/prompting-and-test-time-compute#self-consistency) uses the majority answer as the prediction, and the vote share works as a confidence. For free-form answers, Kuhn, Gal and Farquhar (2023) cluster the samples by meaning before computing entropy (semantic entropy), so that paraphrases count as agreement. As with any ensemble, a model that is consistently wrong agrees with itself. Selective prediction then applies directly: answer when agreement is high, otherwise retrieve, escalate or decline.

**Adversarial inputs are jailbreaks and prompt injection.** A jailbreak is an input crafted to make a model violate its instructions, and optimization-based versions are adversarial examples in the literal sense: Zou and coauthors (2023) used gradient-guided search over tokens to find suffixes that, appended to a request, made aligned models comply, and found that suffixes optimized on open models transferred to commercial ones they had no access to. [Prompt injection](../agents/evaluation-and-safety#prompt-injection), where the hostile text arrives inside a document or tool result, is treated in the agents chapter, and the training-side view is in [interpretability and alignment](../llms/interpretability-and-alignment). The earlier lessons carry over: state the threat model, assume the attacker adapts, and do not trust a defence because one attack algorithm stopped finding inputs.

What models reveal about their training data is a separate failure, covered in [Privacy in machine learning](./privacy).

## A practical checklist

1. **Split the way deployment splits.** If the model will face new time periods, hospitals or users, hold out by time, hospital or user ([time-based splits](./time-series#time-based-splits-and-rolling-origin-backtesting)).
2. **Report the worst group** next to the average, for every grouping you care about, and find one test set collected differently from the training data.
3. **Ask what the model could be cheating with.** Inspect the top features for anything that would not mean the same in deployment.
4. **Check calibration**, then wrap the model in split conformal with a held-out calibration set.
5. **Decide what happens to low-confidence and unfamiliar inputs**: a threshold, an OOD score, and a fallback with known capacity.
6. **Write down the threat model** if anyone gains by fooling the model, and test with attacks that know the defence.
7. **Monitor inputs and outputs** after launch: per-feature tests, a domain-classifier AUC, predicted-class proportions, confidence, and realized conformal coverage.
8. **Buy a trickle of labels.** Nothing else sees concept shift.
9. **Treat a drift alarm as a question**, and rule out a broken pipeline first.

| Symptom | Likely cause | How to confirm | What to do |
|---|---|---|---|
| Test accuracy high, production accuracy low from day one | Random split hid a shift, or a shortcut feature | Re-split by time or source; check worst-group accuracy | Split like deployment; balance groups or drop the feature |
| Accuracy decays slowly over months | Covariate or concept drift | Domain-classifier AUC over time; accuracy on fresh labels | Retrain on recent data; reweight if inputs alone moved |
| Share of predicted positives jumps, inputs per class look the same | Label shift | Estimate the new prior from predictions and the confusion matrix | Apply the prior-shift correction; move the threshold |
| Input monitors quiet, fresh-label accuracy down | Concept shift | Only labels can show it | New labels and retraining |
| Very confident and wrong on odd inputs | OOD inputs; softmax grows with distance | Feature-space distance to training data | Add an OOD score and a fallback |
| Tiny input edits flip the prediction | Adversarial fragility | PGD at a stated $\epsilon$; adaptive attacks | Adversarial training; limit attacker-controlled features |
| Prediction intervals miss more often than promised | Calibration data no longer exchangeable with production | Track coverage on labelled production rows | Recalibrate on recent data; weighted conformal |

## Common traps

- **Reading a random-split test score as a forecast of production.** It estimates performance on more data from the same collection process.
- **Applying importance weights without checking the effective sample size.**
- **Treating a quiet input monitor as proof the model is fine.** Concept shift is invisible to it.
- **Reporting only average accuracy.** Shortcuts hide in minority groups.
- **Using softmax confidence as a novelty detector.** It measures distance from the decision boundary and tends to rise far from the data.
- **Claiming robustness without a threat model**, or without adaptive attacks.
- **Calling a predicted variance "the model's uncertainty".** It is the aleatoric part, and it extrapolates as blindly as the mean.
- **Reading a 90% conformal set as 90% for this particular input.** The guarantee is marginal.
- **Calibrating conformal prediction on the training data.** Training residuals are too small, so the sets under-cover.
- **Assuming calibration survives a shift.** Calibration fitted on one distribution holds on that distribution.
- **Using an LLM's token probabilities, or its stated confidence, as a calibrated probability of being right** without checking against labelled answers.

## Explain it simply

Imagine a student who prepared for an exam by working through last year's paper many times. If this year's paper is drawn from the same question bank, the practice score predicts the real score. If the examiner changes the mix of topics, the student does worse without having forgotten anything; that is distribution shift. If the student noticed that last year the longest option was usually right, they scored well for the wrong reason; that is a shortcut. If a question comes from another subject entirely, a sensible student says "we never covered this", while a model answers with total confidence. And a hostile examiner who words each question to trip up this particular student needs only tiny changes.

A trustworthy student also knows two different ways of being unsure. "This is a coin flip, nobody could know" is one. "I never studied this" is the other, and only the second is cured by more study. Asking several students who studied separately tells them apart: on coin flips they hedge the same way, and on unstudied material they contradict one another. Conformal prediction adds a simple discipline: see how far off the student was on a fresh quiz, and from then on give a range wide enough to have covered nine answers in ten. Selective prediction is the student leaving the shakiest questions for the teacher.

## Practice questions

1. A shuffled 80/20 split gives 94% accuracy and the model reaches 81% in production. Give three distinct explanations from this chapter and say what you would check for each.
2. Define covariate shift, label shift and concept shift using the factorizations of $p(x, y)$. For each, say whether unlabelled deployment data is enough to correct for it, and why.
3. In the clinic example, the symptom rate among arriving patients rises from 30% to 49.9% while the symptom rates among the ill and the healthy stay at 77.4% and 8.7%. What is the new disease prevalence, and which kind of shift is this?
4. Derive the density ratio from the output of a domain classifier. What property must the classifier's probabilities have, and what does an effective sample size of 15 out of 5,000 tell you?
5. In the shortcut experiment, why does training on ten times more data leave deployment accuracy unchanged, and why does balancing the four groups fix it? What does the fix cost?
6. Explain why a linear classifier's softmax confidence approaches 1 as an input moves far from the training data. Which family of OOD scores avoids the problem, and what does it depend on?
7. A regression model outputs a mean and a variance, trained with the Gaussian negative log-likelihood. Which kind of uncertainty does the variance capture? Describe a region of input space where it will be misleading and a method that covers the gap.
8. You have 99 calibration residuals and want 95% coverage. Which order statistic is $\hat q$? State the guarantee, its assumption, and one thing it does not promise.
9. A model answers when its confidence is at least $\tau$. How would you choose $\tau$ for a selective error of at most 5%, and name two situations in which the deployed error on answered inputs would exceed 5% anyway.

::: details Answers
1. (a) Deployment inputs differ from training inputs (covariate or subpopulation shift): compare feature distributions, train a domain classifier, look at per-slice accuracy. (b) The model relies on a shortcut that fails outside the collected data: compute worst-group accuracy and test on data collected differently. (c) The relationship changed, or the split leaked (the same user or period on both sides): re-split by time or entity, and label a fresh production sample.
2. Covariate: $p(x)$ changes, $p(y \mid x)$ fixed. Correctable by importance weighting, given overlap, because the old labels remain correct for every input. Label: $p(y)$ changes, $p(x \mid y)$ fixed. Correctable, because deployment inputs are a mixture of known class-conditional distributions, so the new prior can be solved for and the posterior adjusted. Concept: $p(y \mid x)$ changes. Not correctable, since unlabelled inputs carry no information about the new relationship.
3. Solve $0.774\,\pi + 0.087\,(1 - \pi) = 0.499$: $\pi = (0.499 - 0.087)/(0.774 - 0.087) = 0.60$. Prevalence rose from 31% to 60%. It is label shift, because the class-conditional symptom rates $p(x \mid y)$ are unchanged while $p(y)$ moved.
4. With $d = 1$ for deployment rows, Bayes' rule gives $c(x)/(1 - c(x)) = \bigl[p_{\text{test}}(x)\, n_{\text{test}}\bigr] / \bigl[p_{\text{train}}(x)\, n_{\text{train}}\bigr]$, so $w(x) = \frac{c(x)}{1 - c(x)} \cdot \frac{n_{\text{train}}}{n_{\text{test}}}$. The probabilities must be calibrated, since they are used as numbers and not only as a ranking. An effective sample size of 15 means the weighted estimate is as noisy as an average of 15 rows: the training data barely overlaps the deployment distribution.
5. The extra data has the same 95% agreement between shortcut and label, so the loss-minimizing model is the same one, estimated more precisely. Balancing gives the four (label, agreement) groups equal weight, which makes the shortcut agree with the label half the time in the weighted data. Its weight goes to about zero, leaving the real feature. The cost is in-distribution accuracy (96% to 83%), because the shortcut was informative inside the training distribution.
6. Logits are linear in $x$, so along a ray $x = t\,u$ the gap between the top two logits grows linearly in $t$ and softmax turns it into odds that grow exponentially. Distance-based scores in feature space (Mahalanobis, $k$-nearest neighbours) measure distance from the training data instead, and depend on a feature space in which unfamiliar inputs land far from the training features.
7. Aleatoric: the noise in $y$ at that input. It misleads wherever training data is sparse or absent, because there the variance output is an unconstrained extrapolation. An ensemble (or MC dropout, or a Bayesian last layer) covers the gap: the spread of the members' means estimates epistemic uncertainty and grows away from the data.
8. $\lceil (99 + 1) \times 0.95 \rceil = 95$, so $\hat q$ is the 95th smallest residual. If the calibration rows and the new row are exchangeable, the interval $f(x) \pm \hat q$ contains the true value with probability at least 95% (and at most 96% with no ties), averaged over calibration sets and test points. It does not promise 95% for a specific input or subgroup, or narrow intervals, and it fails if deployment data differs from the calibration data.
9. On held-out data, sort by confidence and compute the error rate among the top-$k$ for every $k$ (the risk-coverage curve). Take the lowest threshold whose selective error is at most 5% (or whose upper confidence bound is, for a guarantee). It can still be exceeded when deployment data differs from the held-out data, in particular OOD inputs that receive high confidence, and through sampling noise when the threshold was tuned on a small sample.
:::

## Further reading

- Anastasios Angelopoulos and Stephen Bates, [A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification](https://arxiv.org/abs/2107.07511), 2021. The best starting point for conformal methods, with code.
- Yaniv Romano, Evan Patterson and Emmanuel Candès, [Conformalized Quantile Regression](https://arxiv.org/abs/1905.03222), NeurIPS 2019; and Ryan Tibshirani and coauthors, [Conformal Prediction Under Covariate Shift](https://arxiv.org/abs/1904.06019), NeurIPS 2019.
- Benjamin Recht, Rebecca Roelofs, Ludwig Schmidt and Vaishaal Shankar, [Do ImageNet Classifiers Generalize to ImageNet?](https://arxiv.org/abs/1902.10811), ICML 2019.
- Zachary Lipton, Yu-Xiang Wang and Alex Smola, [Detecting and Correcting for Label Shift with Black Box Predictors](https://arxiv.org/abs/1802.03916), ICML 2018; and Stephan Rabanser and coauthors, [Failing Loudly](https://arxiv.org/abs/1810.11953), NeurIPS 2019, on detecting shift.
- Robert Geirhos and coauthors, [Shortcut Learning in Deep Neural Networks](https://arxiv.org/abs/2004.07780), Nature Machine Intelligence, 2020.
- Shiori Sagawa, Pang Wei Koh, Tatsunori Hashimoto and Percy Liang, [Distributionally Robust Neural Networks for Group Shifts](https://arxiv.org/abs/1911.08731), ICLR 2020.
- Ishaan Gulrajani and David Lopez-Paz, [In Search of Lost Domain Generalization](https://arxiv.org/abs/2007.01434), ICLR 2021.
- Dan Hendrycks and Kevin Gimpel, [A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks](https://arxiv.org/abs/1610.02136), ICLR 2017.
- Ian Goodfellow, Jonathon Shlens and Christian Szegedy, [Explaining and Harnessing Adversarial Examples](https://arxiv.org/abs/1412.6572), ICLR 2015.
- Aleksander Madry and coauthors, [Towards Deep Learning Models Resistant to Adversarial Attacks](https://arxiv.org/abs/1706.06083), ICLR 2018.
- Anish Athalye, Nicholas Carlini and David Wagner, [Obfuscated Gradients Give a False Sense of Security](https://arxiv.org/abs/1802.00420), ICML 2018.
- Jeremy Cohen, Elan Rosenfeld and Zico Kolter, [Certified Adversarial Robustness via Randomized Smoothing](https://arxiv.org/abs/1902.02918), ICML 2019.
- Balaji Lakshminarayanan, Alexander Pritzel and Charles Blundell, [Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles](https://arxiv.org/abs/1612.01474), NeurIPS 2017; and Yaniv Ovadia and coauthors, [Can You Trust Your Model's Uncertainty?](https://arxiv.org/abs/1906.02530), NeurIPS 2019.
- Lorenz Kuhn, Yarin Gal and Sebastian Farquhar, [Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation](https://arxiv.org/abs/2302.09664), ICLR 2023.
