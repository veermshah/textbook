---
title: "CS 6375: Machine Learning"
description: "UT Dallas CS 6375 Machine Learning study guide: a map to the ML chapters, plus PAC learning, VC dimension, why AdaBoost works and the derivation of EM."
seoTitle: "CS 6375 Machine Learning (UT Dallas): study guide"
---

# CS 6375: Machine Learning

## Where this fits

CS 6375 Machine Learning at UT Dallas is the core graduate ML course: supervised and unsupervised learning, the main model families, how to evaluate them, and formal models of learnability. Nearly all of it is taught in the machine learning and deep learning chapters. This page is the map, plus the material that lives only here: **learning theory**, and the two derivations the course adds to algorithms taught elsewhere, **why AdaBoost works** and **where EM comes from**.

| Course topic | Where it is taught |
|---|---|
| The supervised setup, overfitting, bias-variance, regularization | [Supervised learning, bias-variance and regularization](../ml/supervised-learning) |
| Linear regression, logistic regression, gradient descent | [Linear and logistic regression](../ml/linear-models) |
| Decision trees (ID3-style splitting), bagging, random forests | [Decision trees and ensembles](../ml/trees-and-ensembles) |
| Boosting and AdaBoost | [Decision trees and ensembles](../ml/trees-and-ensembles); the theory on this page |
| Nearest neighbors, support vector machines, kernels | [SVMs and k-nearest neighbors](../ml/svm-and-knn) |
| Naive Bayes | [Pre-transformer NLP](../nlp/pre-transformer-nlp) |
| Perceptrons, multi-layer networks, backpropagation | [Neural networks and backpropagation](../deep-learning/backpropagation) |
| k-means, hierarchical clustering, Gaussian mixtures and EM | [Clustering](../ml/clustering); the general EM derivation on this page |
| PCA and feature engineering | [Feature engineering and dimensionality reduction](../ml/features-and-dimensionality) |
| Precision, recall, ROC, cross-validation | [Evaluation metrics](../ml/evaluation-metrics) |
| Maximum likelihood and MAP | [Statistics](../math/statistics) |
| Reinforcement learning | [Markov decision processes](../reinforcement-learning/mdps) |
| PAC learning, VC dimension | This page |
| Review | [ML concept review: questions and answers](../ml/interview-questions) |

## Learning theory

### The question

Every other chapter trains a model and then *measures* how well it generalizes on held-out data. Learning theory asks whether generalization can be **guaranteed in advance**: how many training examples are enough for a model that fits the training set to also be right on new data? The answer turns the informal advice "simpler models need less data" into a formula.

### The setup

- Examples are drawn independently from a fixed, unknown distribution. Training and test data come from the **same** distribution.
- A **hypothesis** $h$ is a candidate classifier. The **hypothesis class** $H$ is the set of classifiers the algorithm can choose from (all linear separators, all depth-3 trees).
- The **training error** is the fraction of training examples $h$ gets wrong. The **true error** is the probability it gets a fresh example wrong. Only the first can be observed; the second is what matters.

### PAC learning

Certainty is impossible: the training sample might be unrepresentative by bad luck. So the guarantee is **probably approximately correct (PAC)**: with probability at least $1 - \delta$ (probably), the learned hypothesis has true error at most $\varepsilon$ (approximately correct).

**The bound for a finite class.** Suppose $H$ is finite and some hypothesis in it is perfect. The learner returns any hypothesis with zero training error. When could that go wrong? Only if some *bad* hypothesis, one with true error above $\varepsilon$, happens to get all $m$ training examples right.

- One particular bad hypothesis survives one example with probability at most $1 - \varepsilon$, and all $m$ with probability at most $(1 - \varepsilon)^m \le e^{-\varepsilon m}$.
- There are at most $|H|$ bad hypotheses. By the union bound, the probability that **any** of them survives is at most $|H| e^{-\varepsilon m}$.

Setting that to at most $\delta$ and solving for $m$:

$$
m \ge \frac{1}{\varepsilon} \left( \ln |H| + \ln \frac{1}{\delta} \right)
$$

Read the formula as a set of trade-offs:

- Data needed grows with $\ln |H|$: a **richer** class needs more data, but only logarithmically.
- It grows as $1/\varepsilon$: halving the error you will tolerate doubles the data.
- It grows only as $\ln(1/\delta)$: high confidence is cheap.

```python
import math


def pac_sample_size(hypothesis_count, epsilon, delta):
    """Examples that suffice for a consistent learner over a finite hypothesis class."""
    return math.ceil((math.log(hypothesis_count) + math.log(1 / delta)) / epsilon)


def test_pac_bound():
    base = pac_sample_size(2 ** 20, epsilon=0.1, delta=0.05)
    assert base == 169                                              # (20 ln 2 + ln 20) / 0.1
    assert pac_sample_size(2 ** 40, 0.1, 0.05) < 2 * base           # squaring |H| less than doubles the data
    assert pac_sample_size(2 ** 20, 0.05, 0.05) >= 2 * base - 1     # halving epsilon doubles it
    assert pac_sample_size(2 ** 20, 0.1, 0.0005) < 1.3 * base       # 100x more confidence costs little
```

When no hypothesis is perfect (the realistic, **agnostic** case), a similar argument using Hoeffding's inequality shows that training error and true error are close for *every* hypothesis at once, with the gap shrinking like $\sqrt{\ln |H| / m}$. So choosing the hypothesis with the lowest training error (**empirical risk minimization**) is justified once $m$ is large relative to $\ln |H|$.

The agnostic bound and VC dimension are developed in [Learning theory in brief](../ml/supervised-learning#learning-theory-in-brief).

### VC dimension

Linear classifiers have infinitely many members, so $\ln |H|$ is useless. What matters is how many genuinely different *labelings* a class can produce.

A set of points is **shattered** by $H$ if, for every possible way of labeling those points positive or negative, some hypothesis in $H$ produces exactly that labeling. The **VC dimension** of $H$ is the size of the largest set of points that $H$ can shatter.

**Example: intervals on a line.** Let $H$ be all classifiers of the form "positive inside $[a, b]$, negative outside".

- Any 2 points can be shattered: an interval can contain neither, just the left one, just the right one, or both.
- No 3 points can be: with points $x_1 < x_2 < x_3$, the labeling (+, −, +) is impossible, since an interval containing $x_1$ and $x_3$ contains $x_2$.

So the VC dimension is 2.

**Example: lines in the plane.** Three points not on a line can be shattered. No 4 points can (the XOR arrangement defeats any line), so the VC dimension is 3. In general, linear classifiers in $d$ dimensions have VC dimension $d + 1$, which is the number of parameters. That equality is a coincidence of linear models, not a rule: the class $\text{sign}(\sin(\omega x))$ has one parameter and infinite VC dimension.

```python
from itertools import product


def intervals_can_shatter(points):
    """Can 'positive iff a <= x <= b' realize every labeling of these points?"""
    points = sorted(points)
    cuts = [points[0] - 1] + [(p + q) / 2 for p, q in zip(points, points[1:])] + [points[-1] + 1]
    achievable = {tuple(a <= x <= b for x in points) for a in cuts for b in cuts}
    return all(labeling in achievable for labeling in product([False, True], repeat=len(points)))


def test_vc_dimension_of_intervals_is_two():
    assert intervals_can_shatter([1.0, 4.0])
    assert not intervals_can_shatter([1.0, 4.0, 9.0])       # (+, -, +) cannot be produced
```

The VC dimension $d_{VC}$ takes the place of $\ln |H|$. With probability at least $1 - \delta$, for every $h$ in $H$:

$$
\text{true error}(h) \le \text{training error}(h) + O\!\left( \sqrt{\frac{d_{VC} \ln(m / d_{VC}) + \ln(1/\delta)}{m}} \right)
$$

This one line is the formal version of the [bias-variance tradeoff](../ml/supervised-learning). A richer class can drive the first term (training error) down and makes the second term (the complexity penalty) larger. More data shrinks the second term. A class with infinite VC dimension has no guarantee at all.

### What the theory does and does not explain

- It explains why **regularization and margins help**: an SVM's large margin restricts the effective class and tightens the bound, even in very high dimensions (see [SVMs and k-nearest neighbors](../ml/svm-and-knn)).
- It justifies a **held-out test set**: evaluating one fixed model on $m$ fresh examples is the case $|H| = 1$, so the test error is within about $\sqrt{\ln(2/\delta)/(2m)}$ of the truth.
- Its bounds are **worst-case over all distributions**, so they are far too loose to predict real sample sizes.
- It does **not** explain deep learning well. Modern networks have enough capacity to memorize random labels, which makes these bounds vacuous, and they generalize anyway. Why they do is an open research question involving the training algorithm and the data, not only the hypothesis class.

## Why AdaBoost works

[Decision trees and ensembles](../ml/trees-and-ensembles) gives the AdaBoost algorithm and traces it on ten points. Two questions are left open there: where does the formula $\alpha_t = \tfrac{1}{2}\ln\frac{1 - \varepsilon_t}{\varepsilon_t}$ come from, and why does training error fall so fast? Both answers come from one observation.

### AdaBoost minimizes exponential loss

Let $F(x) = \sum_t \alpha_t h_t(x)$ be the weighted vote so far, with labels $y \in \{-1, +1\}$. The quantity $y F(x)$ is the **margin**: positive when the vote is right, and larger when it is right by more. AdaBoost is greedy coordinate descent on the **exponential loss**

$$
E = \sum_{i=1}^{n} e^{-y_i F(x_i)} .
$$

Adding one more learner $h$ with weight $\alpha$ multiplies each term by $e^{-\alpha y_i h(x_i)}$. The factor $e^{-y_i F(x_i)}$ that each example already carries is exactly AdaBoost's example weight $w_i$ (up to normalization), which is where the reweighting rule comes from. With normalized weights, correct examples contribute $e^{-\alpha}$ and mistakes $e^{\alpha}$:

$$
E(\alpha) \propto (1 - \varepsilon)\, e^{-\alpha} + \varepsilon\, e^{\alpha} .
$$

Setting the derivative to zero gives $\varepsilon e^{\alpha} = (1 - \varepsilon) e^{-\alpha}$, so $\alpha = \tfrac{1}{2} \ln \frac{1-\varepsilon}{\varepsilon}$: the formula is the exact minimizer for the new learner's weight. And the best weak learner to add is the one with the smallest weighted error, which is what the weak learner is asked to find.

### The training error bound

Plugging the optimal $\alpha$ back in, each round multiplies the normalized loss by $2\sqrt{\varepsilon_t(1 - \varepsilon_t)}$. Since a mistake has margin at most 0, its term $e^{-y F}$ is at least 1, so the training error is at most the average exponential loss. Writing $\varepsilon_t = \tfrac{1}{2} - \gamma_t$, where $\gamma_t$ is how much better than a coin flip round $t$ was:

$$
\text{training error} \;\le\; \prod_{t=1}^{T} 2\sqrt{\varepsilon_t (1 - \varepsilon_t)} \;=\; \prod_{t=1}^{T} \sqrt{1 - 4\gamma_t^2} \;\le\; \exp\!\Big(-2 \sum_{t=1}^{T} \gamma_t^2\Big) .
$$

If every weak learner beats chance by at least $\gamma$, training error falls **exponentially** in the number of rounds. That is the formal version of "weak learners combine into a strong one". It is a bound on training error only; generalization is a separate question, and the margin view (boosting keeps increasing margins even after training error reaches zero) is the usual explanation for why AdaBoost often does not overfit as quickly as its growing complexity suggests. The exponential loss also explains AdaBoost's weakness: a mislabeled point that stays wrong gets exponentially large weight, so AdaBoost is sensitive to label noise.

```python
import numpy as np


def stump_predict(x, threshold, sign):
    return np.where(x < threshold, sign, -sign)


def boost_with_bound(x, y, rounds):
    """AdaBoost with decision stumps. Yields (training error, bound, alpha, weighted error) per round."""
    n = len(y)
    w = np.full(n, 1 / n)
    score = np.zeros(n)
    bound = 1.0
    for _ in range(rounds):
        candidates = [(w[stump_predict(x, t, s) != y].sum(), t, s)
                      for t in np.arange(x.min() - 0.5, x.max() + 1.0) for s in (1, -1)]
        err, t, s = min(candidates)
        alpha = 0.5 * np.log((1 - err) / err)
        pred = stump_predict(x, t, s)
        score += alpha * pred
        w = w * np.exp(-alpha * y * pred)
        w /= w.sum()
        bound *= 2 * np.sqrt(err * (1 - err))
        yield np.mean(np.sign(score) != y), bound, alpha, err


def test_adaboost_theory():
    x = np.arange(10.0)
    y = np.array([1, 1, 1, -1, -1, -1, -1, 1, 1, 1])
    for train_err, bound, alpha, err in boost_with_bound(x, y, rounds=8):
        assert train_err <= bound + 1e-12                       # the product bound always holds
        grid = np.linspace(alpha - 1, alpha + 1, 2001)
        loss = (1 - err) * np.exp(-grid) + err * np.exp(grid)
        assert abs(grid[np.argmin(loss)] - alpha) < 1e-3        # alpha minimizes the exponential loss
    assert train_err == 0                                       # the final vote fits all ten points
```

## Deriving EM

[Clustering](../ml/clustering) presents the EM algorithm for Gaussian mixtures as "soft k-means" and shows that it works. This section shows *why* it works for any model with hidden variables, which is how the course derives it.

### The problem

The data $x_1, \dots, x_n$ were generated with hidden variables $z_i$ (which cluster, which tag sequence). The likelihood we want to maximize sums the hidden variable out:

$$
\ell(\theta) = \sum_{i=1}^{n} \log \sum_{z} p(x_i, z; \theta) .
$$

The log of a sum does not split into simple pieces, so there is no closed-form maximizer. If the $z_i$ were observed, the problem would be easy: the complete-data log-likelihood $\sum_i \log p(x_i, z_i; \theta)$ usually decouples into one simple estimate per parameter (a mean, a proportion). EM gets the easy problem back by filling in the hidden variables with a distribution.

### The lower bound

Take any distribution $q_i(z)$ over the hidden variable of each example. Multiply and divide by it, then use **Jensen's inequality** (the log of an average is at least the average of the logs, because log is concave):

$$
\log \sum_z p(x_i, z; \theta) = \log \sum_z q_i(z) \frac{p(x_i, z; \theta)}{q_i(z)} \;\ge\; \sum_z q_i(z) \log \frac{p(x_i, z; \theta)}{q_i(z)} .
$$

Summed over $i$, the right side is the **evidence lower bound (ELBO)**, written $\mathcal{L}(q, \theta)$. The gap between the two sides is exactly $\text{KL}\big(q_i \,\|\, p(z \mid x_i; \theta)\big)$, which is zero when $q_i$ is the posterior. EM is coordinate ascent on the ELBO:

- **E-step.** Fix $\theta$ and set $q_i(z) = p(z \mid x_i; \theta)$. The gap closes: the bound now touches $\ell$ at the current $\theta$. For a mixture, these posteriors are the responsibilities.
- **M-step.** Fix $q$ and maximize $\mathcal{L}(q, \theta)$ over $\theta$. The $-\sum q \log q$ part does not depend on $\theta$, so this maximizes the **expected complete-data log-likelihood** $\sum_i \sum_z q_i(z) \log p(x_i, z; \theta)$, which is the easy weighted problem. For a mixture, it gives responsibility-weighted means, variances and proportions.

<figure>
<svg viewBox="0 0 360 215" width="360" role="img" aria-label="A hill-shaped log-likelihood curve and, below it, a narrower lower-bound curve that touches it at theta old. The lower bound peaks at theta new, where the log-likelihood is higher than at theta old.">
  <g fill="none" stroke="currentColor">
    <path stroke-width="1" d="M20 190 L350 190"/>
    <path stroke-width="2" d="M30 189.6 L40 189.3 L50 188.8 L60 188.0 L70 186.8 L80 185.1 L90 182.7 L100 179.4 L110 175.0 L120 169.4 L130 162.4 L140 154.1 L150 144.6 L160 134.2 L170 123.2 L180 112.2 L190 101.9 L200 92.9 L210 85.9 L220 81.5 L230 80.0 L240 81.5 L250 85.9 L260 92.9 L270 101.9 L280 112.2 L290 123.2 L300 134.2 L310 144.6 L320 154.1 L330 162.4"/>
    <path stroke-width="1.5" stroke-dasharray="5 3" d="M95 187.6 L105 179.7 L115 172.6 L125 166.4 L135 160.9 L145 156.2 L155 152.3 L165 149.3 L175 147.0 L185 145.5 L195 144.8 L205 144.9 L215 145.9 L225 147.6 L235 150.1 L245 153.4 L255 157.6"/>
    <path stroke-width="1" stroke-dasharray="2 3" d="M120 169.4 L120 190 M198 94.2 L198 190"/>
  </g>
  <g fill="currentColor">
    <circle cx="120" cy="169.4" r="4"/><circle cx="198" cy="144.8" r="4"/><circle cx="198" cy="94.2" r="4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="230" y="66">log-likelihood</text>
    <text x="200" y="168">lower bound (ELBO)</text>
    <text x="112" y="206">θ old</text><text x="206" y="206">θ new</text>
  </g>
</svg>
<figcaption>One EM iteration. The E-step builds a lower bound (dashed) that touches the log-likelihood at the current parameters. The M-step jumps to the top of that bound. The log-likelihood at the new point is at least the bound there, which is at least the old log-likelihood.</figcaption>
</figure>

### Why the likelihood never decreases

Chain the steps from $\theta_{\text{old}}$ to $\theta_{\text{new}}$:

$$
\ell(\theta_{\text{new}}) \;\ge\; \mathcal{L}(q, \theta_{\text{new}}) \;\ge\; \mathcal{L}(q, \theta_{\text{old}}) \;=\; \ell(\theta_{\text{old}}) .
$$

The first inequality is Jensen, the second is the M-step, and the equality is the E-step. So every iteration is at least as good as the last, and the sequence converges because the likelihood is bounded above. It converges to a stationary point, usually a local maximum, so restarts from several initializations are standard. The same derivation gives Baum-Welch for hidden Markov models (see [Pre-transformer NLP](../nlp/pre-transformer-nlp)) and, with an approximate $q$, the variational autoencoder (see [Generative models](../deep-learning/generative-models)).

```python
def normal_pdf(x, mean, var):
    return np.exp(-(x - mean) ** 2 / (2 * var)) / np.sqrt(2 * np.pi * var)


def em_gmm_1d(x, means, iters=30):
    """Two-component 1-D Gaussian mixture. Returns the log-likelihood before each iteration."""
    means, variances, weights = np.array(means, float), np.ones(2), np.full(2, 0.5)
    history = []
    for _ in range(iters):
        joint = weights * normal_pdf(x[:, None], means, variances)        # p(x_i, z = k), shape (n, 2)
        history.append(np.log(joint.sum(axis=1)).sum())                   # log-likelihood
        q = joint / joint.sum(axis=1, keepdims=True)                      # E-step: posteriors
        elbo = np.sum(q * (np.log(joint) - np.log(q)))
        assert abs(elbo - history[-1]) < 1e-9                             # the bound is tight after the E-step
        counts = q.sum(axis=0)                                            # M-step: weighted estimates
        means = (q * x[:, None]).sum(axis=0) / counts
        variances = (q * (x[:, None] - means) ** 2).sum(axis=0) / counts
        weights = counts / len(x)
    return history, means


def test_em_monotone():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(-2, 0.7, 150), rng.normal(3, 1.0, 100)])
    history, means = em_gmm_1d(x, means=[0.0, 0.5])
    assert all(b >= a - 1e-9 for a, b in zip(history, history[1:]))     # never decreases
    assert np.allclose(sorted(means), [-2, 3], atol=0.3)
```

## Common traps

- **Confusing training error with true error.** Theory exists because only the first is observable.
- **Assuming VC dimension equals the number of parameters.** It does for linear classifiers and not in general.
- **Misreading "shatter".** $H$ must shatter *some* set of that size, not every set; and to show a dimension is below $n$, *no* set of $n$ points may be shattered.
- **Reading a PAC bound as a prediction.** It is a sufficient sample size in the worst case, usually a large overestimate.
- **Forgetting the same-distribution assumption.** No bound survives a shift between training and deployment data.
- **Reading the AdaBoost bound as a generalization guarantee.** It bounds training error only.
- **Expecting EM to find the global maximum.** It only guarantees the likelihood never decreases; it can stop at a local maximum, so restart from several initializations.
- **Tuning on the test set.** Each look at the test set effectively enlarges the class being selected from, and the guarantee weakens.

## Explain it simply

Machine learning works by showing a program examples and hoping it does well on examples it has not seen. Learning theory asks when that hope is justified. The answer has a simple shape: the more ways a model has to explain things, the more examples you need before you can trust that the explanation it picked is real and not a coincidence. The other two topics here explain two familiar algorithms. Boosting works because each new weak rule is aimed squarely at the examples the team still gets wrong, so mistakes are squeezed out round after round. EM works by guessing the missing information, solving the easy problem that the guess creates, and repeating; each round can only improve the fit.

**Analogy.** Suppose a friend claims to have a rule that predicts coin flips, and shows you it got ten flips right. If they had one rule in mind before the flips, you should be impressed. If they tried a million rules and are showing you the one that happened to work, you should not be: with that many rules, one was bound to fit ten flips by luck. The number of rules tried is the size of the hypothesis class. PAC bounds say how many flips you need to see before even the luckiest of a million wrong rules would have been caught. VC dimension measures the same thing for infinite families of rules: how many points can the family fit no matter how they are labeled?

## Practice questions

1. What is the difference between training error and true error?
2. What do "probably" and "approximately correct" refer to in PAC learning?
3. Derive the sample size bound for a finite hypothesis class with a consistent learner.
4. A class has $2^{30}$ hypotheses. How many examples suffice for $\varepsilon = 0.05$ and $\delta = 0.01$?
5. What does it mean for a hypothesis class to shatter a set of points? Define VC dimension.
6. What is the VC dimension of thresholds on a line ("positive iff $x \ge a$")? Of intervals? Of lines in the plane?
7. How does the VC generalization bound express the bias-variance tradeoff?
8. Why do classical generalization bounds fail to explain deep networks?
9. Show that AdaBoost's weight $\alpha = \tfrac{1}{2}\ln\frac{1-\varepsilon}{\varepsilon}$ minimizes the exponential loss. What does the training error bound say if every round has error at most 0.4?
10. In EM, what does the E-step do to the lower bound, and why does the likelihood never decrease?

::: details Answers
1. Training error is the fraction of training examples misclassified. True error is the probability of misclassifying a new example from the same distribution.
2. "Probably": the guarantee holds with probability at least $1 - \delta$ over the random training sample. "Approximately correct": the learned hypothesis has true error at most $\varepsilon$.
3. A hypothesis with true error above $\varepsilon$ is consistent with $m$ examples with probability at most $(1-\varepsilon)^m \le e^{-\varepsilon m}$. By the union bound over at most $|H|$ such hypotheses, the failure probability is at most $|H|e^{-\varepsilon m}$. Requiring this to be at most $\delta$ gives $m \ge \frac{1}{\varepsilon}(\ln|H| + \ln\frac{1}{\delta})$.
4. $(30 \ln 2 + \ln 100)/0.05 = (20.79 + 4.61)/0.05 \approx 508$.
5. For every one of the $2^n$ labelings of the $n$ points, some hypothesis in the class produces it. The VC dimension is the size of the largest set that can be shattered.
6. Thresholds: 1 (a single point can be labeled either way, but for two points the labeling "left positive, right negative" is impossible). Intervals: 2. Lines in the plane: 3.
7. True error is bounded by training error plus a term that grows with VC dimension and shrinks with sample size. A more complex class lowers the first term and raises the second; the best class balances them.
8. Their capacity is large enough to fit random labels, so capacity-based bounds become vacuous, yet they generalize in practice. The explanation must involve the optimizer and the structure of real data, which these bounds ignore.
9. With normalized weights the loss after adding the learner is $(1-\varepsilon)e^{-\alpha} + \varepsilon e^{\alpha}$. Its derivative is zero when $\varepsilon e^{\alpha} = (1-\varepsilon)e^{-\alpha}$, giving that $\alpha$. With $\varepsilon_t \le 0.4$, $\gamma_t \ge 0.1$, so training error is at most $e^{-2 \cdot 0.01 T} = e^{-0.02T}$, which falls below $1/n$ (zero mistakes) after about $50 \ln n$ rounds.
10. It sets each $q_i$ to the posterior of the hidden variable, which makes the bound equal to the log-likelihood at the current parameters. Then $\ell(\theta_{\text{new}}) \ge \mathcal{L}(q, \theta_{\text{new}}) \ge \mathcal{L}(q, \theta_{\text{old}}) = \ell(\theta_{\text{old}})$: Jensen, then the M-step, then the E-step.
:::

## Further reading

- [Understanding Machine Learning: From Theory to Algorithms](https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/) by Shai Shalev-Shwartz and Shai Ben-David. Free PDF from the authors; the standard text on PAC learning and VC dimension.
- [Stanford CS229 lecture notes](https://cs229.stanford.edu/main_notes.pdf) by Andrew Ng and Tengyu Ma. Free; includes a learning theory section with the finite-class and VC bounds.
- [Caltech Learning From Data](https://work.caltech.edu/telecourse) by Yaser Abu-Mostafa. Free video lectures that build the VC bound step by step.
- [Understanding deep learning requires rethinking generalization](https://arxiv.org/abs/1611.03530) by Zhang et al. The paper showing that networks can fit random labels.
