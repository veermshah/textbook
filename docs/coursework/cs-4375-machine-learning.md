---
title: "CS 4375 Introduction to Machine Learning (UT Dallas): exam review"
description: "UT Dallas CS 4375 Intro to Machine Learning exam review: bias-variance, decision trees, naive Bayes, SVMs, neural nets, boosting and k-means by hand."
---

# CS 4375 Introduction to Machine Learning (UT Dallas): exam review

CS 4375 Introduction to Machine Learning is the undergraduate machine learning course at UT Dallas. Its exams are mostly hand computations (an information gain, a naive Bayes posterior, a perceptron update, a backpropagation step, a k-means iteration) plus short conceptual answers about overfitting and model choice. This page reviews each topic in that form, with code that checks every number, and ends with a practice exam.

## Where this fits

The catalog lists cross-validation, decision trees, neural nets, statistical tests, Bayesian learning, computational learning theory, instance-based learning, reinforcement learning, bagging, boosting, support vector machines, hidden Markov models, clustering, and semi-supervised and unsupervised learning. Recent public syllabi cover linear and logistic regression with gradient descent, neural networks and backpropagation, clustering (k-means, Gaussian mixtures, hierarchical), SVMs and boosting, reinforcement learning, dimensionality reduction (PCA) and optimizers for deep learning. Sections differ in emphasis, so check your own syllabus. Prerequisites are probability and statistics (CS 3341) and data structures (CS 3345).

Every model here is taught properly in the machine learning chapters, and the graduate [CS 6375](./cs-6375-machine-learning) page adds learning theory and the AdaBoost and EM derivations. This page is the exam layer.

| Course topic | Taught in depth | Exam drill on this page |
|---|---|---|
| Setup, overfitting, bias-variance, regularization | [Supervised learning, bias-variance and regularization](../ml/supervised-learning) | Diagnosing from train and validation error |
| Evaluation, cross-validation | [Evaluation metrics](../ml/evaluation-metrics) | Metrics from a confusion matrix |
| Linear and logistic regression | [Linear and logistic regression](../ml/linear-models) | Closed-form fit, one gradient step |
| Decision trees, bagging, boosting | [Decision trees and ensembles](../ml/trees-and-ensembles) | Entropy and information gain, one AdaBoost round |
| Naive Bayes, Bayesian learning | [SVMs and k-nearest neighbors](../ml/svm-and-knn), [Statistics](../math/statistics) | Posterior with and without Laplace smoothing |
| k-nearest neighbors | [SVMs and k-nearest neighbors](../ml/svm-and-knn) | Effect of k and scaling |
| SVMs and kernels | [SVMs and k-nearest neighbors](../ml/svm-and-knn) | Margin, support vectors, hinge loss by hand |
| Perceptron and neural networks | [Neural networks and backpropagation](../deep-learning/backpropagation), [Optimizers](../deep-learning/training-techniques) | Perceptron trace, backpropagation by hand |
| Clustering | [Clustering](../ml/clustering) | k-means iterations |
| PCA | [Feature engineering and dimensionality reduction](../ml/features-and-dimensionality) | Eigenvectors of a 2 by 2 covariance |
| Learning theory | [CS 6375](./cs-6375-machine-learning) | PAC sample bound, VC dimension |
| Hidden Markov models | [CS 6320](./cs-6320-natural-language-processing), [CS 6364](./cs-6364-artificial-intelligence) | Pointer only |
| Reinforcement learning | [Markov decision processes](../reinforcement-learning/mdps), [Q-learning](../reinforcement-learning/td-and-q-learning) | One Q-learning update |

## Evaluation and bias-variance

**Splits.** Fit on the training set, choose hyperparameters on a validation set (or by $k$-fold cross-validation: train $k$ times, each time holding out one fold, and average), and touch the test set once at the end. Anything fitted on all the data before splitting, including scaling and feature selection, leaks.

**Confusion-matrix metrics.** With TP = 40, FP = 10, FN = 20, TN = 130: accuracy $170/200 = 0.85$, precision $40/50 = 0.8$, recall $40/60 \approx 0.667$, F1 $= 2PR/(P + R) \approx 0.727$. The definitions and ROC curves are in [Evaluation metrics](../ml/evaluation-metrics).

**Bias-variance.** For squared error, expected test error at a point splits into $\text{bias}^2 + \text{variance} + \text{noise}$ (derived in [Supervised learning](../ml/supervised-learning)). Bias is error from a model too simple to represent the truth; variance is error from sensitivity to the particular training sample; noise is irreducible.

<figure>
<svg viewBox="0 0 360 200" width="360" role="img" aria-label="Plot against model complexity. Bias squared falls from high to low. Variance rises from low to high. Total error is U-shaped with its minimum in the middle. The left region is labeled underfit and the right region overfit.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M40 170 L340 170 M40 170 L40 20"/>
    <path d="M50 40 C 110 120, 200 150, 330 158"/>
    <path d="M50 160 C 180 155, 260 120, 330 40" stroke-dasharray="5 4"/>
    <path d="M50 35 C 120 130, 220 130, 330 30" stroke-width="2.5"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="190" y="192">model complexity</text>
    <text x="300" y="150">bias²</text><text x="300" y="80">variance</text><text x="190" y="95">total error</text>
    <text x="85" y="185">underfit</text><text x="300" y="185">overfit</text>
  </g>
</svg>
<figcaption>Bias falls and variance rises as the model gets more flexible; total error is smallest in between. Depth of a tree, 1/k for k-NN and 1/lambda for regularization all move you rightward.</figcaption>
</figure>

| Symptom | Diagnosis | Fixes |
|---|---|---|
| Training error high, validation close to it | High bias (underfit) | More features, more flexible model, less regularization |
| Training error low, validation much higher | High variance (overfit) | More data, regularization, simpler model, bagging, early stopping |

## Linear and logistic regression

**Least squares with one feature.** The slope is $\hat{w} = \sum (x_i - \bar{x})(y_i - \bar{y}) / \sum (x_i - \bar{x})^2$ and the intercept $\bar{y} - \hat{w}\bar{x}$. For points (0, 1), (1, 3), (2, 4): $\bar{x} = 1$, $\bar{y} = 8/3$, numerator $5/3 + 4/3 = 3$, denominator 2, so $\hat{w} = 1.5$ and the intercept is $8/3 - 1.5 = 7/6$. In general $\mathbf{w} = (X^\top X)^{-1} X^\top \mathbf{y}$, and ridge regression adds $\lambda I$ inside the inverse.

**Logistic regression** models $P(y = 1 \mid \mathbf{x}) = \sigma(\mathbf{w}^\top \mathbf{x})$ and minimizes cross-entropy. Its gradient for one example is $(\sigma(\mathbf{w}^\top \mathbf{x}) - y)\,\mathbf{x}$, the same form as linear regression's. One step from $\mathbf{w} = 0$ with $\mathbf{x} = (1, 2)$ (the 1 is the bias feature), $y = 1$, learning rate 0.5: prediction 0.5, gradient $(-0.5, -1)$, new $\mathbf{w} = (0.25, 0.5)$.

```python
import math
import numpy as np


def test_regression_by_hand():
    X = np.array([[1.0, 0], [1, 1], [1, 2]])                 # bias column, then x
    y = np.array([1.0, 3, 4])
    w = np.linalg.solve(X.T @ X, X.T @ y)                     # normal equations
    assert np.allclose(w, [7 / 6, 1.5])

    sigmoid = lambda z: 1 / (1 + math.exp(-z))
    w_log, x, target, lr = np.zeros(2), np.array([1.0, 2.0]), 1, 0.5
    grad = (sigmoid(w_log @ x) - target) * x
    w_log = w_log - lr * grad
    assert np.allclose(w_log, [0.25, 0.5])
```

## Decision trees

A tree splits on the attribute with the largest **information gain**, the drop in entropy $H(S) = -\sum_c p_c \log_2 p_c$:

$$
\text{Gain}(S, A) = H(S) - \sum_{v} \frac{\lvert S_v \rvert}{\lvert S \rvert} H(S_v)
$$

**Worked example.** Will a student pass, from attendance and homework?

| # | Attendance | Homework | Pass |
|---|---|---|---|
| 1 | high | done | yes |
| 2 | high | done | yes |
| 3 | high | not | yes |
| 4 | high | not | no |
| 5 | low | done | yes |
| 6 | low | done | yes |
| 7 | low | not | no |
| 8 | low | not | no |

- $H(S)$ with 5 yes and 3 no: $-\tfrac58 \log_2 \tfrac58 - \tfrac38 \log_2 \tfrac38 \approx 0.954$.
- Homework: done is 4 yes, 0 no (entropy 0); not is 1 yes, 3 no (entropy 0.811). Gain $= 0.954 - \tfrac12 \cdot 0 - \tfrac12 \cdot 0.811 \approx 0.549$.
- Attendance: high is 3 yes, 1 no (0.811); low is 2 yes, 2 no (1.0). Gain $\approx 0.954 - 0.406 - 0.5 = 0.049$.

Split on homework. The "done" branch is pure and becomes a leaf; the "not" branch splits again on attendance. Trees overfit when grown to purity; control them with a depth limit, a minimum leaf size or pruning on validation data. Information gain favors attributes with many values (an ID column has maximal gain), which **gain ratio** corrects. Gini impurity $1 - \sum_c p_c^2$ is the common alternative and usually picks the same split.

```python
from collections import Counter

PASS_DATA = [("high", "done", "yes"), ("high", "done", "yes"), ("high", "not", "yes"),
             ("high", "not", "no"), ("low", "done", "yes"), ("low", "done", "yes"),
             ("low", "not", "no"), ("low", "not", "no")]


def entropy(labels):
    n = len(labels)
    return -sum(c / n * math.log2(c / n) for c in Counter(labels).values())


def info_gain(rows, feature):
    labels = [r[-1] for r in rows]
    remainder = 0.0
    for value in {r[feature] for r in rows}:
        subset = [r[-1] for r in rows if r[feature] == value]
        remainder += len(subset) / len(rows) * entropy(subset)
    return entropy(labels) - remainder


def test_information_gain():
    assert round(entropy([r[-1] for r in PASS_DATA]), 3) == 0.954
    assert round(info_gain(PASS_DATA, 1), 3) == 0.549          # homework
    assert round(info_gain(PASS_DATA, 0), 3) == 0.049          # attendance
```

**Ensembles.** **Bagging** trains models on bootstrap samples and averages them, cutting variance; random forests also sample features at each split to decorrelate the trees. **Boosting** trains models in sequence, each focusing on the previous ones' mistakes, cutting bias. One **AdaBoost** round: with weighted error $\epsilon$, the learner's vote is $\alpha = \tfrac12 \ln\frac{1 - \epsilon}{\epsilon}$; misclassified weights are multiplied by $e^{\alpha}$, correct ones by $e^{-\alpha}$, then all are normalized. With 10 points at weight 0.1 and 3 mistakes, $\epsilon = 0.3$, $\alpha \approx 0.424$, and the new weights are $1/6$ for each mistake and $1/14$ for each correct point: the mistakes now carry exactly half the total weight. Why that is always true, and the training error bound, are on the [CS 6375](./cs-6375-machine-learning) page.

```python
def adaboost_round(weights, wrong):
    eps = sum(w for w, bad in zip(weights, wrong) if bad)
    alpha = 0.5 * math.log((1 - eps) / eps)
    new = [w * math.exp(alpha if bad else -alpha) for w, bad in zip(weights, wrong)]
    z = sum(new)
    return alpha, [w / z for w in new]


def test_adaboost_round():
    alpha, w = adaboost_round([0.1] * 10, [True] * 3 + [False] * 7)
    assert round(alpha, 3) == 0.424
    assert all(math.isclose(x, 1 / 6) for x in w[:3]) and all(math.isclose(x, 1 / 14) for x in w[3:])
    assert math.isclose(sum(w[:3]), 0.5)
```

## Naive Bayes and k-nearest neighbors

**Naive Bayes** picks the class maximizing $P(c) \prod_j P(x_j \mid c)$, assuming features are independent given the class. On the pass data, predict a student with high attendance and homework not done:

- yes: $P(\text{yes}) = 5/8$, $P(\text{high} \mid \text{yes}) = 3/5$, $P(\text{not} \mid \text{yes}) = 1/5$, product $0.075$.
- no: $P(\text{no}) = 3/8$, $P(\text{high} \mid \text{no}) = 1/3$, $P(\text{not} \mid \text{no}) = 3/3$, product $0.125$.

Predict no, with posterior $0.125 / (0.075 + 0.125) = 0.625$. For low attendance and homework done, $P(\text{done} \mid \text{no}) = 0/3$ zeroes out the "no" class no matter what else is observed. **Laplace smoothing** adds 1 to every count (and the number of values to every denominator): $P(\text{done} \mid \text{no})$ becomes $1/5$.

```python
def naive_bayes(rows, query, smoothing=0):
    labels = Counter(r[-1] for r in rows)
    scores = {}
    for c, n_c in labels.items():
        p = n_c / len(rows)
        for j, value in enumerate(query):
            n_values = len({r[j] for r in rows})
            match = sum(1 for r in rows if r[-1] == c and r[j] == value)
            p *= (match + smoothing) / (n_c + smoothing * n_values)
        scores[c] = p
    return scores


def test_naive_bayes():
    s = naive_bayes(PASS_DATA, ("high", "not"))
    assert math.isclose(s["yes"], 0.075) and math.isclose(s["no"], 0.125)
    assert naive_bayes(PASS_DATA, ("low", "done"))["no"] == 0          # one zero count kills the class
    smoothed = naive_bayes(PASS_DATA, ("low", "done"), smoothing=1)
    assert smoothed["no"] > 0 and smoothed["yes"] > smoothed["no"]
```

**k-NN** predicts the majority label of the $k$ closest training points. Small $k$ means low bias and high variance (k = 1 has zero training error); large $k$ smooths. Features must be **scaled**, or the one with the largest units dominates the distance. In high dimensions distances concentrate and neighbors stop being meaningful (the curse of dimensionality, in [SVMs and k-nearest neighbors](../ml/svm-and-knn)).

## SVMs and the perceptron

A linear classifier predicts $\text{sign}(\mathbf{w}^\top \mathbf{x} + b)$. The **hard-margin SVM** chooses the separator with the widest margin: minimize $\tfrac12 \lVert \mathbf{w} \rVert^2$ subject to $y_i(\mathbf{w}^\top \mathbf{x}_i + b) \ge 1$. The margin width is $2 / \lVert \mathbf{w} \rVert$, and the **support vectors** are the points with $y_i(\mathbf{w}^\top \mathbf{x}_i + b) = 1$; moving any other point (without crossing the margin) leaves the solution unchanged.

<figure>
<svg viewBox="0 0 360 200" width="360" role="img" aria-label="Two classes in the plane. The solid decision line runs diagonally. Dashed margin lines run parallel on each side. One positive circle sits on the upper margin and one negative square on the lower margin; the other points of each class lie farther out.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M60 30 L260 190"/>
    <path d="M110 10 L330 186" stroke-dasharray="5 4"/>
    <path d="M10 50 L190 194" stroke-dasharray="5 4"/>
    <circle cx="159" cy="49" r="6"/><circle cx="230" cy="80" r="6"/><circle cx="285" cy="70" r="6"/><circle cx="250" cy="40" r="6"/>
    <rect x="95" y="117" width="12" height="12"/><rect x="40" y="160" width="12" height="12"/><rect x="70" y="175" width="12" height="12"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="190" y="40">(2, 2)</text><text x="66" y="128">(0, 0)</text>
    <text x="310" y="30">positive</text><text x="135" y="190">negative</text>
    <text x="50" y="14">dashed: margins</text>
  </g>
</svg>
<figcaption>With one positive point at (2, 2) and one negative at (0, 0), the max-margin separator is the perpendicular bisector x1 + x2 = 2. Both points are support vectors.</figcaption>
</figure>

**Worked example.** Positive $(2, 2)$, negative $(0, 0)$. The separator is the perpendicular bisector, $\mathbf{w} \propto (1, 1)$; scaling so both points sit exactly on the margins gives $\mathbf{w} = (0.5, 0.5)$, $b = -1$: $\mathbf{w}^\top(2, 2) + b = 1$ and $\mathbf{w}^\top(0, 0) + b = -1$. Margin $2 / \lVert \mathbf{w} \rVert = 2 / \sqrt{0.5} = 2\sqrt{2}$, exactly the distance between the points.

The **soft-margin SVM** minimizes $\tfrac12\lVert\mathbf{w}\rVert^2 + C \sum_i \max(0, 1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b))$. The **hinge loss** is 0 for points beyond their margin, between 0 and 1 for points inside the margin on the correct side, and above 1 for misclassified points. Large $C$ punishes violations (narrow margin, low bias); small $C$ allows them (wide margin). **Kernels** replace dot products with $K(\mathbf{x}, \mathbf{z})$, such as the RBF kernel $\exp(-\gamma\lVert\mathbf{x} - \mathbf{z}\rVert^2)$, to get nonlinear boundaries without computing features explicitly.

The **perceptron** finds *some* separator, not the widest. On each mistake it updates $\mathbf{w} \leftarrow \mathbf{w} + y_i \mathbf{x}_i$ (with a constant 1 feature for the bias). It converges on separable data, after at most $(R/\gamma)^2$ mistakes for data radius $R$ and margin $\gamma$. Trace on A $(2, 1)$ positive, B $(0, 2)$ positive, C $(-1, 0)$ negative, D $(1, -1)$ negative, starting at $\mathbf{w} = 0$ and predicting positive only when $\mathbf{w}^\top\mathbf{x} > 0$:

| Step | Point | $\mathbf{w}^\top \mathbf{x}$ | Mistake? | $\mathbf{w}$ after (w1, w2, b) |
|---|---|---|---|---|
| 1 | A (+) | 0 | yes | (2, 1, 1) |
| 2 | B (+) | 3 | no | (2, 1, 1) |
| 3 | C (−) | −1 | no | (2, 1, 1) |
| 4 | D (−) | 2 | yes | (1, 2, 0) |
| 5 to 8 | A, B, C, D | 4, 4, −1, −1 | no | converged |

```python
def hinge(w, b, x, y):
    return max(0.0, 1 - y * (np.dot(w, x) + b))


def perceptron(points, labels, epochs=100):
    w = np.zeros(len(points[0]) + 1)
    for _ in range(epochs):
        mistakes = 0
        for x, y in zip(points, labels):
            xa = np.append(x, 1.0)
            if (1 if w @ xa > 0 else -1) != y:
                w = w + y * xa
                mistakes += 1
        if mistakes == 0:
            return w
    return w


def test_margin_and_perceptron():
    w, b = np.array([0.5, 0.5]), -1.0
    assert np.dot(w, [2, 2]) + b == 1 and np.dot(w, [0, 0]) + b == -1
    assert math.isclose(2 / np.linalg.norm(w), math.dist((2, 2), (0, 0)))
    assert hinge(w, b, [3, 3], 1) == 0                       # beyond the margin
    assert hinge(w, b, [1.5, 1.5], 1) == 0.5                 # inside the margin, correct side
    assert hinge(w, b, [0, 0], 1) == 2                       # wrong side
    w_p = perceptron([(2, 1), (0, 2), (-1, 0), (1, -1)], [1, 1, -1, -1])
    assert np.allclose(w_p, [1, 2, 0])
```

## Neural networks and backpropagation

A network is layers of $\mathbf{h} = g(W\mathbf{x} + \mathbf{b})$ with a nonlinearity $g$ (sigmoid, tanh, ReLU). Without $g$ the whole stack collapses into one linear map. Backpropagation is the chain rule applied backward through the computation graph, taught in [Neural networks and backpropagation](../deep-learning/backpropagation); optimizers (momentum, RMSProp, Adam) are in [Optimizers, initialization, normalization and regularization](../deep-learning/training-techniques).

**By hand.** Input $x = 2$, hidden $h = \text{ReLU}(w_1 x)$, output $\hat{y} = w_2 h$, loss $L = \tfrac12(\hat{y} - y)^2$, with $w_1 = 0.5$, $w_2 = 3$, $y = 2$.

- Forward: $w_1 x = 1$, $h = 1$, $\hat{y} = 3$, $L = 0.5$.
- Backward: $\partial L / \partial \hat{y} = \hat{y} - y = 1$. $\partial L / \partial w_2 = 1 \cdot h = 1$. $\partial L / \partial h = 1 \cdot w_2 = 3$. ReLU passes the gradient because its input is positive, so $\partial L / \partial w_1 = 3 \cdot x = 6$.
- With learning rate 0.1: $w_2 \to 2.9$, $w_1 \to -0.1$. That step overshoots (the new $w_1 x$ is negative, so the ReLU outputs 0 and the unit is "dead" for this input), which is why learning rates are tuned.

A **numerical gradient check** compares backprop against $(L(w + \epsilon) - L(w - \epsilon)) / 2\epsilon$, the standard way to debug a hand-written backward pass.

```python
def tiny_net(w1, w2, x=2.0, y=2.0):
    h = max(0.0, w1 * x)
    y_hat = w2 * h
    loss = 0.5 * (y_hat - y) ** 2
    d_yhat = y_hat - y
    d_w2 = d_yhat * h
    d_h = d_yhat * w2
    d_w1 = d_h * (x if w1 * x > 0 else 0.0)
    return loss, d_w1, d_w2


def test_backprop_by_hand():
    loss, g1, g2 = tiny_net(0.5, 3.0)
    assert (loss, g1, g2) == (0.5, 6.0, 1.0)
    eps = 1e-6
    num_g1 = (tiny_net(0.5 + eps, 3.0)[0] - tiny_net(0.5 - eps, 3.0)[0]) / (2 * eps)
    num_g2 = (tiny_net(0.5, 3.0 + eps)[0] - tiny_net(0.5, 3.0 - eps)[0]) / (2 * eps)
    assert math.isclose(num_g1, g1, rel_tol=1e-5) and math.isclose(num_g2, g2, rel_tol=1e-5)
```

## Unsupervised learning

**k-means** alternates two steps until nothing changes: assign each point to the nearest center, then move each center to the mean of its points. Each step can only lower the within-cluster sum of squares, so it converges, but to a local optimum that depends on the start. On 1, 2, 3, 8, 9, 12 with centers 2 and 3:

| Iteration | Clusters | New centers |
|---|---|---|
| 1 | {1, 2}, {3, 8, 9, 12} | 1.5, 8 |
| 2 | {1, 2, 3}, {8, 9, 12} | 2, 9.67 |
| 3 | unchanged | converged |

**Gaussian mixtures** replace hard assignments with probabilities and are fitted with EM; **hierarchical clustering** merges the closest clusters bottom-up under single, complete or average linkage. Both are in [Clustering](../ml/clustering).

**PCA** projects onto the directions of largest variance: the top eigenvectors of the covariance matrix. For covariance $\begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$, the eigenvalues are 3 and 1 with eigenvectors $(1, 1)/\sqrt{2}$ and $(1, -1)/\sqrt{2}$; the first component explains $3/4$ of the variance. Center the data first, and scale it when features have different units.

```python
def kmeans_1d(points, centers):
    points, centers = np.asarray(points, float), np.asarray(centers, float)
    history = []
    while True:
        assign = np.argmin(np.abs(points[:, None] - centers[None, :]), axis=1)
        new = np.array([points[assign == k].mean() for k in range(len(centers))])
        history.append(new)
        if np.allclose(new, centers):
            return new, history
        centers = new


def test_unsupervised_by_hand():
    final, hist = kmeans_1d([1, 2, 3, 8, 9, 12], [2, 3])
    assert np.allclose(hist[0], [1.5, 8]) and np.allclose(final, [2, 29 / 3])
    vals, vecs = np.linalg.eigh(np.array([[2.0, 1], [1, 2]]))
    assert np.allclose(vals, [1, 3])
    assert np.isclose(abs(vecs[:, 1] @ np.array([1, 1]) / math.sqrt(2)), 1)   # top PC is (1,1)/sqrt 2
    assert vals[1] / vals.sum() == 0.75
    final, _ = kmeans_1d([2, 4, 10, 12, 3, 20, 30, 11, 25], [2, 5])     # practice question 15
    assert np.allclose(final, [7, 25])
```

## Learning theory, HMMs and reinforcement learning

**PAC bound for a finite hypothesis class.** A learner that outputs any hypothesis consistent with $m$ examples has true error at most $\epsilon$ with probability at least $1 - \delta$ when

$$
m \ge \frac{1}{\epsilon}\left(\ln \lvert H \rvert + \ln \frac{1}{\delta}\right)
$$

Conjunctions over 10 Boolean features (each feature appears positive, negated or not at all) give $\lvert H \rvert = 3^{10}$; with $\epsilon = 0.1$ and $\delta = 0.05$, $m \ge 10(10.99 + 3.00)$, so 140 examples. The **VC dimension** of lines in the plane is 3: some 3 points can be labeled every way, but no 4 points can (the XOR labeling of 4 points fails). Both ideas are developed on the [CS 6375](./cs-6375-machine-learning) page.

**Hidden Markov models** have hidden states emitting observations; the forward algorithm sums over state paths to get an observation's probability, and Viterbi finds the most likely path, both by dynamic programming. They are worked through on the [CS 6320](./cs-6320-natural-language-processing) and [CS 6364](./cs-6364-artificial-intelligence) pages.

**Q-learning** updates $Q(s, a) \leftarrow Q(s, a) + \alpha\,[\,r + \gamma \max_{a'} Q(s', a') - Q(s, a)\,]$. With $Q(s, a) = 2$, $r = 1$, $\gamma = 0.9$, $\max_{a'} Q(s', a') = 5$ and $\alpha = 0.5$: the target is $1 + 4.5 = 5.5$, and $Q$ becomes $2 + 0.5 \cdot 3.5 = 3.75$. See [Temporal-difference learning and Q-learning](../reinforcement-learning/td-and-q-learning).

```python
def pac_samples(h_size, eps, delta):
    return math.ceil((math.log(h_size) + math.log(1 / delta)) / eps)


def test_theory_and_rl():
    assert pac_samples(3**10, 0.1, 0.05) == 140
    q, r, gamma, best_next, alpha = 2.0, 1.0, 0.9, 5.0, 0.5
    assert math.isclose(q + alpha * (r + gamma * best_next - q), 3.75)
    assert pac_samples(2**20, 0.05, 0.01) == 370                         # practice question 17
    assert round(info_gain([("a", "+")] * 4 + [("b", "+")] * 2 + [("b", "-")] * 2, 0), 3) == 0.311
```

## Common exam mistakes

- **Tuning on the test set**, or scaling and selecting features before splitting.
- **Calling a model overfit because training error is low.** Overfitting is a *gap* between training and validation error.
- **Using $\ln$ in entropy** when the answer key uses $\log_2$, or forgetting to weight each branch's entropy by its share of the examples.
- **Leaving a zero probability in naive Bayes.** One unseen feature value zeroes the class; smooth.
- **Forgetting to scale features** for k-NN, SVMs with RBF kernels, k-means and PCA.
- **Saying the SVM margin is $1/\lVert\mathbf{w}\rVert$** when the question asks for the full width, $2/\lVert\mathbf{w}\rVert$. Read which one is asked.
- **Updating the perceptron on correct predictions**, or forgetting the bias feature.
- **Dropping the activation's derivative** in backpropagation (ReLU passes 0 for negative inputs, sigmoid multiplies by $\sigma(1 - \sigma)$).
- **Treating k-means as globally optimal.** It finds a local optimum; restart from several initializations.
- **Confusing bagging and boosting**: bagging is parallel and reduces variance, boosting is sequential and reduces bias.

## Explain it simply

Machine learning is teaching a computer by examples instead of rules. The whole course is a balancing act: a model that is too simple misses the pattern, and a model that is too flexible memorizes the examples and is fooled by noise, so you always judge it on examples it has not seen. The models are different ways of drawing a boundary or making a guess: asking a sequence of yes-or-no questions (trees), counting how often features go with each answer (naive Bayes), copying your nearest neighbors (k-NN), drawing the widest street between the groups (SVM), or stacking many tiny adjustable units and nudging them all to reduce the error (neural networks). Clustering and PCA do the same kind of work with no answers given, just looking for structure.

## Practice questions

1. TP = 30, FP = 20, FN = 10, TN = 140. Compute accuracy, precision, recall and F1. Why is accuracy misleading here if positives are rare?
2. Training error 2 percent, validation error 25 percent. Diagnose the problem and give three fixes.
3. Fit $y = w_0 + w_1 x$ by least squares to (1, 2), (2, 2), (3, 5).
4. A logistic regression model has $\mathbf{w} = (0, 1)$ (bias first). For $\mathbf{x} = (1, 1)$ with $y = 0$, compute the prediction and the weights after one gradient step with learning rate 1.
5. A node holds 6 positive and 2 negative examples. A split gives children with (4+, 0−) and (2+, 2−). Compute the information gain.
6. Why does information gain favor attributes with many distinct values, and what fixes it?
7. Using the pass data on this page with Laplace smoothing, compute the unnormalized naive Bayes scores for (low attendance, homework done).
8. What happens to k-NN's training error and decision boundary as $k$ goes from 1 to $n$?
9. An SVM has $\mathbf{w} = (3, 4)$ and $b = -5$. What is the margin width? Classify $(1, 1)$ and give its hinge loss if its label is $-1$.
10. Run the perceptron (predict positive only if $\mathbf{w}^\top\mathbf{x} > 0$, bias feature last) from $\mathbf{w} = 0$ on $(1, 1)$ positive then $(2, -1)$ negative, for one pass. Give $\mathbf{w}$ after each step.
11. In the tiny network on this page, change $y$ to 4 and recompute the loss and both gradients.
12. Why does a network with no nonlinear activation reduce to a linear model, however many layers it has?
13. An AdaBoost weak learner has weighted error 0.2. Compute $\alpha$, and the factor by which misclassified weights grow before normalization.
14. Contrast bagging and boosting: how the training sets differ, what each reduces, and which is easier to parallelize.
15. Run k-means on 2, 4, 10, 12, 3, 20, 30, 11, 25 with initial centers 2 and 5 until it converges.
16. A covariance matrix is $\begin{bmatrix} 4 & 0 \\ 0 & 1 \end{bmatrix}$. Give the principal components and the fraction of variance the first explains.
17. How many examples does the PAC bound require for $\lvert H \rvert = 2^{20}$, $\epsilon = 0.05$, $\delta = 0.01$?
18. Apply one Q-learning update to $Q(s, a) = 0$ with $r = -1$, $\gamma = 0.5$, $\max_{a'} Q(s', a') = 4$, $\alpha = 0.1$.

::: details Answers
1. Accuracy $170/200 = 0.85$. Precision $30/50 = 0.6$. Recall $30/40 = 0.75$. F1 $= 2 \cdot 0.6 \cdot 0.75 / 1.35 \approx 0.667$. With rare positives, a model that always says negative would score $160/200 = 0.8$ accuracy while finding none of them, so accuracy hides the failure.
2. High variance (overfitting): the model fits the training data far better than new data. Fixes: more training data, stronger regularization (or a simpler model, shallower tree, larger $k$), bagging or early stopping, fewer features.
3. $\bar{x} = 2$, $\bar{y} = 3$. Numerator $(-1)(-1) + 0 \cdot (-1) + (1)(2) = 3$; denominator 2. $w_1 = 1.5$, $w_0 = 3 - 1.5 \cdot 2 = 0$. The line is $y = 1.5x$.
4. $\mathbf{w}^\top\mathbf{x} = 1$, prediction $\sigma(1) \approx 0.731$. Gradient $(0.731 - 0)(1, 1) = (0.731, 0.731)$. New $\mathbf{w} \approx (-0.731, 0.269)$.
5. Parent: $p = 3/4$, entropy $\approx 0.811$. Children: (4, 0) has 0; (2, 2) has 1. Weighted: $\tfrac48 \cdot 0 + \tfrac48 \cdot 1 = 0.5$. Gain $\approx 0.311$.
6. Splitting on an attribute with a distinct value per example puts each example in its own pure child, so the remainder is 0 and the gain is maximal, yet the split cannot generalize. Gain ratio divides by the split's own entropy, penalizing many-way splits; a validation set or pruning also catches it.
7. Yes: $P(\text{yes}) = 5/8$; low given yes $(2 + 1)/(5 + 2) = 3/7$; done given yes $(4 + 1)/(5 + 2) = 5/7$. Score $\tfrac58 \cdot \tfrac37 \cdot \tfrac57 \approx 0.191$. No: $3/8$; low given no $(2 + 1)/(3 + 2) = 3/5$; done given no $(0 + 1)/(3 + 2) = 1/5$. Score $\tfrac38 \cdot \tfrac35 \cdot \tfrac15 = 0.045$. Predict yes.
8. At $k = 1$ training error is 0 (each point is its own neighbor) and the boundary is jagged: high variance. As $k$ grows the boundary smooths and training error rises. At $k = n$ every prediction is the overall majority class: high bias.
9. $\lVert\mathbf{w}\rVert = 5$, margin width $2/5 = 0.4$. $\mathbf{w}^\top(1, 1) + b = 7 - 5 = 2 > 0$: classified positive. With label $-1$, hinge loss $\max(0, 1 - (-1)(2)) = 3$.
10. Step 1: $(1, 1, 1)$ positive, score 0, mistake: $\mathbf{w} = (1, 1, 1)$. Step 2: $(2, -1, 1)$ negative, score $2 - 1 + 1 = 2 > 0$, mistake: $\mathbf{w} = (1, 1, 1) - (2, -1, 1) = (-1, 2, 0)$.
11. Forward: $h = 1$, $\hat{y} = 3$, $L = \tfrac12(3 - 4)^2 = 0.5$. $\partial L/\partial \hat{y} = -1$, $\partial L/\partial w_2 = -1$, $\partial L/\partial w_1 = -1 \cdot 3 \cdot 2 = -6$. Same size, opposite sign: both weights should grow.
12. A composition of linear maps is linear: $W_2(W_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2 = (W_2 W_1)\mathbf{x} + (W_2\mathbf{b}_1 + \mathbf{b}_2)$. Depth adds nothing without a nonlinearity between layers.
13. $\alpha = \tfrac12 \ln(0.8/0.2) = \tfrac12 \ln 4 = \ln 2 \approx 0.693$. Misclassified weights multiply by $e^{\alpha} = 2$ and correct ones by $1/2$ before normalizing.
14. Bagging trains each model independently on a bootstrap sample and averages; it reduces variance and parallelizes trivially. Boosting trains sequentially on reweighted data so each model fixes its predecessors' errors; it reduces bias (and can overfit noisy labels), and each round needs the previous one.
15. Sorted: 2, 3, 4, 10, 11, 12, 20, 25, 30. Centers 2, 5: 3 is closer to 2 and 4 is closer to 5, so the clusters are {2, 3}, {4, 10, 11, 12, 20, 25, 30}, new centers 2.5, 16. Next: {2, 3, 4}, {10, 11, 12, 20, 25, 30} (a point goes to the first center when it is closer to 2.5 than to 16, which holds up to 9), centers 3, 18. Next: {2, 3, 4, 10}, {11, 12, 20, 25, 30}, centers 4.75, 19.6. Next: {2, 3, 4, 10, 11, 12}, {20, 25, 30}, centers 7, 25. Next: same clusters (12 is closer to 7 than to 25): converged at 7 and 25.
16. The matrix is diagonal, so the components are the axes: first $(1, 0)$ with variance 4, second $(0, 1)$ with variance 1. The first explains $4/5 = 80$ percent.
17. $m \ge 20\,(20 \ln 2 + \ln 100) = 20(13.86 + 4.61) \approx 369.4$, so 370 examples.
18. Target $-1 + 0.5 \cdot 4 = 1$. $Q \leftarrow 0 + 0.1 \cdot (1 - 0) = 0.1$.
:::

## Further reading

- [An Introduction to Statistical Learning](https://www.statlearning.com/) by James, Witten, Hastie and Tibshirani. Free PDF covering regression, classification, resampling, trees, SVMs and unsupervised learning.
- [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/) by Hastie, Tibshirani and Friedman. The free, more mathematical companion.
- [Machine Learning lecture notes (CS 229)](https://cs229.stanford.edu/main_notes.pdf) by Andrew Ng and Tengyu Ma. Free notes on linear models, SVMs, learning theory, EM and RL.
- [Dive into Deep Learning](https://d2l.ai/) by Zhang, Lipton, Li and Smola (CC BY-SA 4.0). Free interactive book for the neural network part of the course.
- [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html) by Sutton and Barto. Free PDF; chapter 6 covers Q-learning.
- In this book: [CS 6375](./cs-6375-machine-learning), [Supervised learning](../ml/supervised-learning), [Decision trees and ensembles](../ml/trees-and-ensembles), [SVMs and k-nearest neighbors](../ml/svm-and-knn).
