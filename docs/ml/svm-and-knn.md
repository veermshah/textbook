---
title: "SVMs and k-nearest neighbors"
description: "Support vector machines (margins, hinge loss, kernels), k-nearest neighbors and the curse of dimensionality, and naive Bayes, with NumPy code."
---

# SVMs and k-nearest neighbors

A **support vector machine (SVM)** separates classes with the boundary that has the widest margin, and kernels let it draw curved boundaries. **k-nearest neighbors (k-NN)** classifies a point by the labels of the closest training examples, and **naive Bayes** applies Bayes' rule with an independence assumption.

## Where this fits

[Logistic regression](./linear-models#logistic-regression) draws a straight boundary between classes by maximizing likelihood. This chapter covers three other classic answers to "how should a classifier decide?", and each starts from a different idea:

- **Support vector machines (SVMs)** keep the straight boundary but choose it geometrically: the boundary that stays as far as possible from both classes. With the **kernel trick** the same method draws curved boundaries, which removes the main limitation of linear models.
- **k-nearest neighbors (k-NN)** has no formula at all. To classify a point, look at the most similar training points and copy them.
- **Naive Bayes** models how each class generates its features and applies Bayes' rule. It is the simplest *generative* classifier and the natural counterpart to logistic regression.

Seeing them side by side makes the design choices in every other model clearer: global formula or local memory, which loss, and whether to model the classes or only the boundary.

**Course mapping.** SVMs, kernels, k-NN and naive Bayes are units of CS 4375 (Introduction to Machine Learning) and CS 6375 (Machine Learning). Naive Bayes for text also appears in CS 6320 (Natural Language Processing). See [Text classification and word embeddings](../nlp/pre-transformer-nlp).

## Support vector machines

### The idea: the widest street

Suppose two classes can be separated by a straight line. Usually infinitely many lines do it. Logistic regression picks one through likelihood. The SVM asks a different question: **which line leaves the most room for error?**

Picture the boundary as the center line of a street, widened until its edges touch the nearest points of each class. The SVM picks the line whose street is widest. The width is the **margin**. A boundary with a wide margin is less likely to misclassify a new point that falls a little off from the training points.

<figure>
<svg viewBox="0 0 330 285" width="330" role="img" aria-label="Two classes of three points each, a solid decision boundary between them, and two dashed margin lines passing through the nearest points, which are the support vectors">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M42 72 L228 258" stroke-width="2.5"/>
    <path d="M42 162 L138 258" stroke-dasharray="5 4"/>
    <path d="M96 36 L264 204" stroke-dasharray="5 4"/>
    <path d="M94 206 L176 124" stroke-width="1" marker-end="url(#svmArr)" marker-start="url(#svmArr)"/>
    <circle cx="60" cy="240" r="6"/>
    <circle cx="120" cy="240" r="6"/>
    <circle cx="60" cy="180" r="6"/>
    <circle cx="120" cy="240" r="11" stroke-width="1"/>
    <circle cx="60" cy="180" r="11" stroke-width="1"/>
    <circle cx="180" cy="120" r="11" stroke-width="1"/>
  </g>
  <defs><marker id="svmArr" markerWidth="8" markerHeight="8" refX="4" refY="4" orient="auto-start-reverse"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="currentColor">
    <rect x="174" y="114" width="12" height="12"/>
    <rect x="234" y="114" width="12" height="12"/>
    <rect x="174" y="54" width="12" height="12"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="150" y="182">margin = 2 / ‖w‖</text>
    <text x="232" y="254">w·x + b = 0</text>
    <text x="250" y="186">w·x + b = +1</text>
    <text x="8" y="150">w·x + b = −1</text>
  </g>
</svg>
<figcaption>The maximum-margin boundary for six points. The ringed points sit on the edges of the street. They are the support vectors, and they alone determine the boundary.</figcaption>
</figure>

### From the picture to an optimization problem

Label the classes $y_i \in \{-1, +1\}$ and classify with the sign of a linear score, $f(x) = w^\top x + b$.

**Step 1: distance to the boundary.** The distance from a point $x$ to the hyperplane $w^\top x + b = 0$ is $|w^\top x + b| \,/\, \lVert w \rVert$. (The vector $w$ is perpendicular to the boundary, and dividing by its length converts the score into a distance.)

**Step 2: fix the scale.** Multiplying $w$ and $b$ by any constant gives the same boundary, so we are free to choose the scale. Choose it so that the closest points have score exactly $\pm 1$. Then every training point must satisfy

$$
y_i\,(w^\top x_i + b) \ge 1
$$

**Step 3: the margin.** With that scaling, the closest points are at distance $1 / \lVert w \rVert$ on each side, so the street is $2 / \lVert w \rVert$ wide.

**Step 4: maximize it.** Making $2 / \lVert w \rVert$ large is the same as making $\lVert w \rVert^2$ small. This gives the **hard-margin SVM**:

$$
\min_{w,\, b} \ \tfrac{1}{2}\lVert w \rVert^2
\quad \text{subject to} \quad y_i\,(w^\top x_i + b) \ge 1 \ \text{ for all } i
$$

This is a convex quadratic program with a single global solution.

### Support vectors

In the solution, only the points sitting exactly on the edge of the street (where $y_i f(x_i) = 1$) matter. They are the **support vectors**. Move or delete any other point, as long as it stays outside the street, and the boundary does not change at all.

This is a real difference from logistic regression, where every point pulls on the boundary a little, however far away it is.

### Soft margin: allowing violations

Real data is rarely separable, and even when it is, one outlier can force a very narrow street. The **soft-margin SVM** lets points violate the margin, at a price. Give each point a slack $\xi_i \ge 0$ that measures how far it is on the wrong side of its margin edge:

$$
\min_{w,\, b,\, \xi} \ \tfrac{1}{2}\lVert w \rVert^2 + C \sum_{i=1}^{n} \xi_i
\quad \text{subject to} \quad y_i\,(w^\top x_i + b) \ge 1 - \xi_i, \ \ \xi_i \ge 0
$$

The hyperparameter $C$ is the price of a violation:

- **Large $C$:** violations are expensive. Narrow street, few training errors, more risk of overfitting.
- **Small $C$:** violations are cheap. Wide street, more training errors tolerated, a smoother boundary.

$C$ plays the role of $1/\lambda$ in [regularized models](./supervised-learning#regularization): large $C$ means weak regularization.

### The hinge loss view

At the optimum each slack is as small as its constraint allows, $\xi_i = \max(0,\ 1 - y_i f(x_i))$. Substitute that in and the constraints disappear:

$$
\min_{w,\, b} \ \tfrac{1}{2}\lVert w \rVert^2 + C \sum_{i=1}^{n} \max\big(0,\ 1 - y_i\,(w^\top x_i + b)\big)
$$

The second term is the **hinge loss**. So an SVM is "L2 regularization plus hinge loss", in the same template as every other model in this book. Only the loss differs from logistic regression. Writing $m = y f(x)$ for the margin of a point (positive means correct):

| Loss | Formula | Behavior |
|---|---|---|
| 0-1 loss | 1 if $m \le 0$, else 0 | What we care about. Cannot be optimized by gradients |
| Hinge (SVM) | $\max(0,\ 1 - m)$ | Exactly 0 once $m \ge 1$. Those points are ignored |
| Logistic | $\log(1 + e^{-m})$ | Never exactly 0. Every point contributes |

The flat region of the hinge loss is where the sparsity in support vectors comes from: a point classified correctly with room to spare has zero loss and zero gradient. The price is that an SVM's score is not a probability. If you need probabilities, use logistic regression or calibrate the SVM's scores afterwards.

### A linear SVM by subgradient descent

The hinge loss has a kink at $m = 1$, so it has no gradient there, but any slope between the two sides works (a **subgradient**). For a point with $m < 1$ the subgradient of its hinge term with respect to $w$ is $-y_i x_i$. Otherwise it is 0.

```python
import numpy as np


def train_linear_svm(X, y, C, steps=20000, lr0=0.1):
    """Minimizes 0.5 * ||w||^2 + C * sum(hinge) by subgradient descent with a decaying step."""
    w, b = np.zeros(X.shape[1]), 0.0
    for t in range(1, steps + 1):
        lr = lr0 / (1 + 0.01 * t)
        violating = y * (X @ w + b) < 1                  # inside the street or misclassified
        grad_w = w - C * (y[violating, None] * X[violating]).sum(axis=0)
        grad_b = -C * y[violating].sum()
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b


# The six points from the figure.
X_svm = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 2.0], [3.0, 2.0], [2.0, 3.0]])
y_svm = np.array([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0])

w, b = train_linear_svm(X_svm, y_svm, C=1.0)
assert np.allclose(w, [2 / 3, 2 / 3], atol=0.01) and abs(b + 5 / 3) < 0.01
assert abs(2 / np.linalg.norm(w) - 3 / np.sqrt(2)) < 0.01      # margin width, about 2.12

margins = y_svm * (X_svm @ w + b)
on_edge = np.isclose(margins, 1.0, atol=0.01)
assert list(on_edge) == [False, True, True, True, False, False]   # the three support vectors
```

The boundary is $x_1 + x_2 = 2.5$, exactly halfway between the closest points of the two classes, and three of the six points are support vectors. You can check the margin by hand: the distance between the lines $x_1 + x_2 = 1$ and $x_1 + x_2 = 4$ is $3/\sqrt{2} \approx 2.12$.

Now add one awkward negative point at $(1.6, 1.6)$, close to the positive class, and watch $C$ decide what to do with it:

```python
X_out = np.vstack([X_svm, [[1.6, 1.6]]])
y_out = np.append(y_svm, -1.0)

w_soft, b_soft = train_linear_svm(X_out, y_out, C=0.1)
w_hard, b_hard = train_linear_svm(X_out, y_out, C=10.0)

assert 2 / np.linalg.norm(w_soft) > 3.0        # small C: wide street (about 3.2) ...
assert (X_out[-1] @ w_soft + b_soft) > 0       # ... and the awkward point is left misclassified
assert 2 / np.linalg.norm(w_hard) < 0.7        # large C: the street collapses (about 0.57) ...
assert (X_out[-1] @ w_hard + b_hard) < 0       # ... to squeeze the point onto the correct side
```

Neither answer is "right". If that point is noise, small $C$ is the better model. If it is real, large $C$ is. Cross-validation decides.

### Kernels

A linear boundary cannot separate classes arranged like a ring around a blob, or like XOR. The classical fix is to add features: with $x_1^2$ and $x_2^2$ as extra features, a circle in the original space becomes a straight line in the new one. The trouble is that useful feature spaces can be enormous or infinite.

SVMs have a way around this. The optimization problem can be rewritten in an equivalent **dual** form, in which there is one coefficient $\alpha_i$ per training point and the solution has the shape

$$
w = \sum_{i} \alpha_i\, y_i\, x_i,
\qquad
f(x) = \sum_{i} \alpha_i\, y_i\, (x_i^\top x) + b
$$

with $\alpha_i > 0$ only for support vectors. Look at how the data appears: both in training and in prediction, the inputs show up **only inside dot products** $x_i^\top x_j$.

So if we want to work in a feature space $\phi(x)$, all we ever need is $\phi(x_i)^\top \phi(x_j)$. A **kernel** is a function that returns that number directly from the original inputs:

$$
K(x, z) = \phi(x)^\top \phi(z)
$$

The **kernel trick** is to replace every dot product with $K$, and so train a linear model in the feature space without ever computing $\phi$.

A concrete case in two dimensions: $K(x, z) = (x^\top z)^2$. Expand it:

$$
(x_1 z_1 + x_2 z_2)^2 = x_1^2 z_1^2 + x_2^2 z_2^2 + 2\,x_1 x_2\, z_1 z_2
= \phi(x)^\top \phi(z),
\quad \phi(x) = \big(x_1^2,\ x_2^2,\ \sqrt{2}\,x_1 x_2\big)
$$

One multiplication and one squaring in 2D give the dot product in a 3D space of all degree-2 terms.

```python
def phi_quadratic(x):
    x1, x2 = x
    return np.array([x1 * x1, x2 * x2, np.sqrt(2) * x1 * x2])


def test_quadratic_kernel_equals_dot_product_of_feature_maps():
    a, c = np.array([1.0, 2.0]), np.array([3.0, -1.0])
    assert np.isclose((a @ c) ** 2, phi_quadratic(a) @ phi_quadratic(c))
```

The common kernels:

| Kernel | $K(x, z)$ | Feature space |
|---|---|---|
| Linear | $x^\top z$ | The original features |
| Polynomial | $(x^\top z + c)^p$ | All products of up to $p$ features |
| RBF (Gaussian) | $\exp(-\gamma \lVert x - z \rVert^2)$ | Infinite-dimensional |

The **RBF kernel** is best read as a similarity score: 1 when the two points coincide, falling to 0 as they move apart. The prediction $\sum_i \alpha_i y_i K(x_i, x)$ is then a weighted vote of the support vectors, with nearby ones counting more. $\gamma$ sets how fast similarity fades. Large $\gamma$ means each support vector influences only its immediate surroundings, which gives a wiggly boundary and overfitting. Small $\gamma$ gives a smooth, nearly linear boundary. $\gamma$ and $C$ are tuned together.

To see the trick work with very little code, here is the **kernel perceptron**. It is not an SVM (it does not maximize the margin), but it has the same dual form: one coefficient per training point, with the data touched only through $K$. Each time a point is misclassified, its coefficient goes up by one. The SVM's own dual is derived step by step in [Constrained optimization and duality](../math/constrained-optimization#the-svm-dual-derived).

```python
def rbf_kernel(A, B, gamma):
    sq_dist = (A ** 2).sum(axis=1)[:, None] + (B ** 2).sum(axis=1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma * sq_dist)


def kernel_perceptron(K, y, epochs=200):
    alpha = np.zeros(len(y))
    for _ in range(epochs):
        mistakes = 0
        for i in range(len(y)):
            if y[i] * ((alpha * y) @ K[:, i]) <= 0:      # point i is misclassified
                alpha[i] += 1
                mistakes += 1
        if mistakes == 0:
            break
    return alpha


# XOR: no straight line separates these four points.
X_xor = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
y_xor = np.array([-1.0, -1.0, 1.0, 1.0])

alpha_rbf = kernel_perceptron(rbf_kernel(X_xor, X_xor, 1.0), y_xor)
assert np.all(np.sign((alpha_rbf * y_xor) @ rbf_kernel(X_xor, X_xor, 1.0)) == y_xor)   # solved

linear_K = X_xor @ X_xor.T + 1                           # linear kernel (the +1 acts as a bias)
alpha_lin = kernel_perceptron(linear_K, y_xor)
assert not np.all(np.sign((alpha_lin * y_xor) @ linear_K) == y_xor)                    # cannot be solved
```

The same on a larger problem, class 1 inside a circle:

```python
rng = np.random.default_rng(0)
X_circle = rng.uniform(-1, 1, (200, 2))
y_circle = np.where((X_circle ** 2).sum(axis=1) < 0.5, 1.0, -1.0)
X_circle_test = rng.uniform(-1, 1, (1000, 2))
y_circle_test = np.where((X_circle_test ** 2).sum(axis=1) < 0.5, 1.0, -1.0)

alpha = kernel_perceptron(rbf_kernel(X_circle, X_circle, 2.0), y_circle)
pred = np.sign((alpha * y_circle) @ rbf_kernel(X_circle, X_circle_test, 2.0))
assert np.mean(pred == y_circle_test) > 0.95
assert (alpha > 0).sum() < 100          # most training points have coefficient 0 and are never used
```

The same kernels act as covariance functions in [Gaussian processes](./gaussian-processes#kernels-as-covariance).

### SVMs in practice

- **Scale the features.** The margin is a distance, and RBF similarity is a distance. A feature with a large range dominates both.
- **Cost.** Kernel SVM training works with the $n \times n$ matrix of kernel values, so it scales between $O(n^2)$ and $O(n^3)$. That is fine for thousands of points and impractical for millions. Linear SVMs scale to very large, sparse data.
- **Where they fit today.** Linear SVMs are still strong for high-dimensional sparse data such as text. Kernel SVMs do well on small and medium datasets with clean numeric features. For large tabular data, [gradient-boosted trees](./trees-and-ensembles#gradient-boosting) usually win, and for images, audio and text, neural networks do.
- **Multi-class.** An SVM is a two-class method. Libraries combine several: one-vs-rest (one classifier per class) or one-vs-one (one per pair).

## k-nearest neighbors

### The idea

SVMs and linear models compress the training set into a formula. **k-NN keeps the whole training set and uses it directly.** To predict for a new point:

1. Compute its distance to every training point.
2. Take the $k$ closest.
3. Classification: return the majority class among them. Regression: return the average of their targets.

There is no training step, which is why k-NN is called a **lazy** or **instance-based** learner. All the work happens at prediction time.

The assumption underneath is simple: **points that are close in feature space have similar labels.** Everything about k-NN, good and bad, follows from how true that is for your features and your notion of distance.

```python
def knn_predict(X_train, y_train, X_query, k):
    """k-NN regression. For 0/1 labels the output is the fraction of neighbors in class 1."""
    sq_dist = ((X_query[:, None, :] - X_train[None, :, :]) ** 2).sum(axis=2)
    nearest = np.argsort(sq_dist, axis=1)[:, :k]
    return y_train[nearest].mean(axis=1)
```

### Choosing k

$k$ is the bias-variance dial:

- **$k = 1$:** the prediction copies the single nearest training point. Training error is zero. The decision boundary is jagged and follows every noisy point. Low bias, high variance.
- **Large $k$:** predictions are averages over wide regions. Smooth, stable, and blind to local structure. With $k = n$ every prediction is the global average. High bias, low variance.

Note the direction: for k-NN, **smaller $k$ means a more complex model**.

```python
def wavy(X):
    return 2 * np.sin(3 * X[:, 0]) * np.cos(3 * X[:, 1])


rng = np.random.default_rng(0)
X_tr = rng.uniform(-1, 1, (500, 2))
X_te = rng.uniform(-1, 1, (1000, 2))
y_tr = wavy(X_tr) + rng.normal(0, 0.3, 500)
y_te = wavy(X_te) + rng.normal(0, 0.3, 1000)


def knn_errors(k):
    train = float(np.mean((knn_predict(X_tr, y_tr, X_tr, k) - y_tr) ** 2))
    test = float(np.mean((knn_predict(X_tr, y_tr, X_te, k) - y_te) ** 2))
    return train, test


# k:    (train MSE, test MSE)       noise floor is 0.09
# 1:    (0.00, 0.21)   memorizes
# 10:   (0.11, 0.12)   about right
# 500:  (1.13, 1.10)   predicts the global mean everywhere
assert knn_errors(1)[0] == 0.0
assert knn_errors(10)[1] < knn_errors(1)[1] < knn_errors(500)[1]
```

Choose $k$ by cross-validation. For two-class problems an odd $k$ avoids ties.

A refinement is **distance weighting**: instead of giving each of the $k$ neighbors an equal vote, weight closer neighbors more, for example by $1/\text{distance}$ or by a Gaussian of the distance. Taken further, this becomes kernel smoothing, where every training point votes with a weight that fades smoothly with distance. Notice the family resemblance to the RBF-kernel SVM's weighted vote.

### Distance and scaling

"Nearest" needs a distance. The common choices:

| Distance | Formula | Notes |
|---|---|---|
| Euclidean (L2) | $\sqrt{\sum_j (x_j - z_j)^2}$ | The default for numeric features |
| Manhattan (L1) | $\sum_j \lvert x_j - z_j \rvert$ | Less dominated by one large difference |
| Cosine distance | $1 - \dfrac{x^\top z}{\lVert x \rVert \lVert z \rVert}$ | Compares direction only. Standard for text and embeddings |
| Hamming | Number of positions that differ | Categorical or binary features |

**Feature scaling is not optional for k-NN.** If income is in dollars and age in years, income differences are thousands of times larger and age is ignored. Standardize first (see [feature scaling](./features-and-dimensionality#scaling)). Irrelevant features hurt too, because they add noise to every distance.

### Linear models and k-NN: two ends of a spectrum

Both least squares and k-NN regression are trying to estimate the same thing: the **average value of $y$ among cases with this $x$**, the conditional mean $\mathbb{E}[y \mid x]$, which is the best possible prediction under squared error. They estimate it under opposite assumptions:

| | Linear regression | k-NN |
|---|---|---|
| Assumption | The conditional mean is a linear function everywhere | The conditional mean is roughly constant in a small neighborhood |
| Uses data | Globally: every point shapes one formula | Locally: only nearby points matter |
| Bias | High if the truth is not linear | Low for small $k$ |
| Variance | Low: few parameters | High for small $k$ |
| Effective number of parameters | $d + 1$ | Roughly $n / k$ |

The experiment below compares them on a truly linear target and on a wavy one, each in 2 and in 20 dimensions (the extra 18 features are irrelevant noise).

```python
def linear_target(X):
    return 2 * X[:, 0] - X[:, 1]


def linear_fit_predict(X_train, y_train, X_query):
    A = np.column_stack([np.ones(len(X_train)), X_train])
    w = np.linalg.lstsq(A, y_train, rcond=None)[0]
    return np.column_stack([np.ones(len(X_query)), X_query]) @ w


def compare_models(target, d, n=500, k=10, seed=0):
    rng = np.random.default_rng(seed)
    X_train, X_query = rng.uniform(-1, 1, (n, d)), rng.uniform(-1, 1, (1000, d))
    y_train = target(X_train) + rng.normal(0, 0.3, n)
    y_query = target(X_query) + rng.normal(0, 0.3, 1000)
    mse_linear = float(np.mean((linear_fit_predict(X_train, y_train, X_query) - y_query) ** 2))
    mse_knn = float(np.mean((knn_predict(X_train, y_train, X_query, k) - y_query) ** 2))
    return mse_linear, mse_knn


#                         (linear, k-NN) test MSE
# linear target,  2 dims: (0.09, 0.10)   both near the noise floor
# linear target, 20 dims: (0.09, 0.73)   k-NN falls apart
# wavy target,    2 dims: (1.09, 0.12)   the line cannot bend
# wavy target,   20 dims: (1.11, 1.14)   now neither works

lin2, knn2 = compare_models(linear_target, 2)
lin20, knn20 = compare_models(linear_target, 20)
assert lin20 < 0.11 and knn20 > 5 * lin20          # the linear model shrugs off 18 junk features

wavy_lin2, wavy_knn2 = compare_models(wavy, 2)
assert wavy_knn2 < wavy_lin2 / 5                   # in low dimensions k-NN adapts to any shape
wavy_lin20, wavy_knn20 = compare_models(wavy, 20)
assert wavy_knn20 > 5 * wavy_knn2                  # in 20 dimensions the neighbors are no longer near
```

When its assumption holds, the rigid model wins easily and barely notices extra dimensions. When it does not, the flexible model wins, but only while the dimension is low. The reason for that last clause is the most important idea in this section.

### The curse of dimensionality

In high dimensions, "nearby" stops meaning anything. Three ways to see it:

**Neighborhoods stop being local.** Spread data uniformly in a unit cube. To capture 10% of the data in a smaller cube around a query point, that cube needs side length $0.1^{1/d}$. In 2 dimensions that is 0.32. In 10 dimensions it is 0.79, and in 100 it is 0.98. A "neighborhood" containing a tenth of the data spans nearly the entire range of every feature, so it is not local at all.

**Everything is near the edge.** The fraction of a unit cube that lies within 0.1 of some face is $1 - 0.8^d$: 36% in 2 dimensions, 89% in 10. In high dimensions almost every point is near the boundary of the data, so predicting at a new point is extrapolation, not interpolation.

**Distances concentrate.** As $d$ grows, the nearest and farthest training points become almost equally far away. If all points are about the same distance from the query, picking the "nearest" ones is close to picking at random.

```python
def nearest_to_farthest_ratio(d, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    points, query = rng.uniform(0, 1, (n, d)), rng.uniform(0, 1, d)
    dist = np.sqrt(((points - query) ** 2).sum(axis=1))
    return float(dist.min() / dist.max())


# d = 2: 0.01     d = 10: 0.22     d = 100: 0.71     d = 1000: 0.89
ratios = [nearest_to_farthest_ratio(d) for d in (2, 10, 100, 1000)]
assert ratios == sorted(ratios) and ratios[0] < 0.05 and ratios[-1] > 0.85

assert round(0.1 ** (1 / 10), 2) == 0.79           # side of a cube holding 10% of the data, d = 10
assert round(1 - 0.8 ** 10, 2) == 0.89             # fraction of the cube near a face, d = 10
```

To keep neighborhoods equally dense as dimension grows, the amount of data needed grows exponentially with $d$. Models with strong structural assumptions (linear models) are much less affected, which is why they hold up in high dimensions.

The curse is about the *intrinsic* dimension of the data, not the raw count of columns. Images have many thousands of pixels but lie near a much lower-dimensional surface, and nearest-neighbor search works well on learned **embeddings**, where distance has been trained to mean similarity. That is the basis of vector search in retrieval systems (see [Evaluation and RAG](../llms/evaluation-and-rag)).

Kernel density estimation hits the same wall; see [Estimating a density from data](../math/distributions#estimating-a-density-from-data-histograms-and-kernel-density-estimation).

### Cost

| | Brute-force k-NN |
|---|---|
| Training | $O(1)$: just store the data |
| Prediction for one query | $O(nd)$: a distance to every training point |
| Memory | $O(nd)$: the whole training set |

Slow prediction is the practical drawback. Tree structures (k-d trees, ball trees) speed up exact search in low dimensions. In high dimensions, **approximate nearest neighbor** indexes such as HNSW or inverted-file methods trade a little accuracy for large speedups.

## Naive Bayes

### A different kind of model

Logistic regression, SVMs and k-NN all go straight for the boundary, or for $P(y \mid x)$. They are **discriminative**. A **generative** classifier models how each class produces its data, $P(x \mid y)$, together with how common each class is, $P(y)$, and then turns that around with Bayes' rule (see [Probability](../math/probability)):

$$
P(y \mid x) = \frac{P(x \mid y)\,P(y)}{P(x)}
$$

The denominator is the same for every class, so to classify we only need to compare $P(x \mid y)\,P(y)$ across classes.

### The naive assumption

The hard part is $P(x \mid y)$, the joint distribution of all the features within a class. With 10,000 possible words, the number of feature combinations is beyond any dataset. Naive Bayes makes it tractable with one strong assumption: **given the class, the features are independent of each other.**

$$
P(x_1, \dots, x_d \mid y) = \prod_{j=1}^{d} P(x_j \mid y)
\qquad\Longrightarrow\qquad
\hat{y} = \arg\max_{y}\ P(y)\prod_{j=1}^{d} P(x_j \mid y)
$$

Now each feature's distribution is estimated separately by simple counting. The assumption is called naive because it is almost never true. In an email, "credit" and "card" are obviously not independent.

It still works for classification, because we only need the *right class to come out on top*, not correct probabilities. Correlated features get double-counted, which pushes the probabilities toward 0 and 1, but often does not change which class wins. So naive Bayes tends to be a decent classifier and a poor probability estimator.

### Worked example: spam by counting

Five training messages:

| Message | Class |
|---|---|
| win money now | spam |
| free money win | spam |
| meeting at noon | ham |
| lunch at noon now | ham |
| free lunch meeting | ham |

The vocabulary has 8 distinct words. Spam messages contain 6 words in total, ham messages contain 10. Classify the new message **"free money"**.

**Priors.** $P(\text{spam}) = 2/5$ and $P(\text{ham}) = 3/5$.

**Word probabilities.** The plain estimate is (count of the word in the class) / (total words in the class). There is a problem: "money" never appears in ham, so $P(\text{money} \mid \text{ham}) = 0$, and one zero wipes out the whole product no matter what the other words say. **Laplace (add-one) smoothing** fixes this by pretending every vocabulary word was seen once more in each class:

$$
P(\text{word} \mid \text{class}) = \frac{\text{count}(\text{word}, \text{class}) + 1}{\text{total words in class} + |V|}
$$

With $|V| = 8$:

| | free | money |
|---|---|---|
| Spam | $(1 + 1)/(6 + 8) = 2/14$ | $(2 + 1)/14 = 3/14$ |
| Ham | $(1 + 1)/(10 + 8) = 2/18$ | $(0 + 1)/18 = 1/18$ |

**Scores.**

$$
\begin{aligned}
\text{spam:}\quad & \tfrac{2}{5} \cdot \tfrac{2}{14} \cdot \tfrac{3}{14} \approx 0.01224 \\
\text{ham:}\quad & \tfrac{3}{5} \cdot \tfrac{2}{18} \cdot \tfrac{1}{18} \approx 0.00370
\end{aligned}
$$

Spam wins. Normalizing gives $P(\text{spam} \mid \text{free money}) = 0.01224 / (0.01224 + 0.00370) \approx 0.77$.

```python
from collections import Counter
import math


def train_naive_bayes(docs):
    """docs: list of (text, label). Returns priors, per-class word counts and the vocabulary."""
    class_docs = Counter(label for _, label in docs)
    word_counts = {label: Counter() for label in class_docs}
    for text, label in docs:
        word_counts[label].update(text.split())
    vocab = {w for counts in word_counts.values() for w in counts}
    priors = {label: class_docs[label] / len(docs) for label in class_docs}
    return priors, word_counts, vocab


def naive_bayes_log_scores(text, priors, word_counts, vocab):
    scores = {}
    for label in priors:
        total = sum(word_counts[label].values())
        score = math.log(priors[label])
        for word in text.split():
            if word in vocab:                                  # ignore words never seen in training
                score += math.log((word_counts[label][word] + 1) / (total + len(vocab)))
        scores[label] = score
    return scores


docs = [
    ("win money now", "spam"), ("free money win", "spam"),
    ("meeting at noon", "ham"), ("lunch at noon now", "ham"), ("free lunch meeting", "ham"),
]
priors, word_counts, vocab = train_naive_bayes(docs)
scores = naive_bayes_log_scores("free money", priors, word_counts, vocab)

assert len(vocab) == 8
assert math.isclose(math.exp(scores["spam"]), 2 / 5 * 2 / 14 * 3 / 14)
assert math.isclose(math.exp(scores["ham"]), 3 / 5 * 2 / 18 * 1 / 18)
p_spam = math.exp(scores["spam"]) / (math.exp(scores["spam"]) + math.exp(scores["ham"]))
assert round(p_spam, 2) == 0.77
```

Training is one pass of counting, $O(\text{total words})$. Prediction is one addition per word per class.

**Why the code adds logs.** A real document multiplies hundreds of probabilities, each well below 1. The product underflows to exactly 0.0 in floating point. Summing logarithms gives the same ranking without underflow. It also reveals something: the log score is a constant (the log prior) plus a sum of per-word terms, so **naive Bayes has a linear decision boundary in the word counts**, the same form as logistic regression. The two differ in how the weights are obtained: by counting, or by optimizing the conditional likelihood.

### Variants

| Variant | Feature type | $P(x_j \mid y)$ |
|---|---|---|
| Multinomial | Word counts | Word frequency in the class (the example above) |
| Bernoulli | Word present or absent | Fraction of the class's documents that contain the word |
| Gaussian | Real numbers | A normal distribution with a per-class mean and variance for each feature |

### Naive Bayes versus logistic regression

| | Naive Bayes | Logistic regression |
|---|---|---|
| Type | Generative: models $P(x \mid y)P(y)$ | Discriminative: models $P(y \mid x)$ |
| Training | Counting, one pass, closed form | Iterative optimization |
| Correlated features | Double-counts them | Handles them by sharing weight |
| Small training sets | Often better: strong assumptions mean low variance | Can overfit |
| Large training sets | Limited by its assumption (bias) | Usually better |
| Probabilities | Overconfident | Better calibrated |

The pattern is the bias-variance tradeoff again. Naive Bayes reaches its (higher) error floor quickly. Logistic regression needs more data but ends up lower.

The same contrast for Gaussian class models is worked out in [Gaussian discriminant analysis](./linear-models#generative-versus-discriminative-gaussian-discriminant-analysis).

## Choosing among them

| Situation | Reasonable choice |
|---|---|
| High-dimensional sparse text, quick baseline | Naive Bayes, then a linear SVM or logistic regression |
| Small or medium dataset, numeric features, curved boundary | SVM with an RBF kernel |
| Low dimension, plenty of data, irregular boundary | k-NN |
| Similarity search over embeddings | Nearest neighbors with an approximate index |
| You need probabilities | Logistic regression |
| Very large dataset | Linear models or tree ensembles. Kernel SVMs and brute-force k-NN do not scale |

## Common traps

- **"An SVM outputs probabilities."** It outputs a signed score related to distance from the boundary. Probabilities require a separate calibration step.
- **"All training points affect the SVM boundary."** Only the support vectors do.
- **"The kernel trick computes the high-dimensional features efficiently."** It never computes them. It computes their dot product directly.
- **"Large C means more regularization."** The reverse. $C$ multiplies the loss, so large $C$ means less regularization.
- **"k-NN has no training, so it is cheap."** It moves the whole cost to prediction time and to memory.
- **"Larger k means a more complex model."** Larger $k$ is smoother and simpler. $k = 1$ is the most complex.
- **Forgetting to scale features** for SVMs and k-NN. Both are built on distances.
- **"Naive Bayes fails if features are dependent."** Its probabilities degrade, but its class decisions are often still good.
- **"Naive Bayes is a Bayesian method."** It uses Bayes' rule, but its parameters are usually simple point estimates from counts.
- **Multiplying raw probabilities** in naive Bayes. Use log probabilities, and smooth to avoid zeros.

## Explain it simply

**SVM.** Two groups of houses, and you have to build a straight road between them. You could build it many ways. The SVM builds the widest road that fits, so that nobody's front door is close to the traffic. Only the few houses right at the curb decide where the road goes. Everyone further back could move around without changing it. If one stubborn house sits in the way, a setting decides whether to bend the road around it or accept that it ends up on the wrong side. When no straight road can separate the groups, a kernel is like viewing the town from a different angle: lift the middle of the map up like a tent, and a flat sheet can now slice between a hill of inner houses and the outer ones.

**k-NN.** You move to a new street and want to know whether you will like a restaurant. You ask the five people most similar to you what they thought, and go with the majority. No theory of restaurants is involved, just "people like me liked it". It works when "similar to me" is measured on the things that matter. It breaks when you describe people with hundreds of traits, because then nobody is really similar to anybody.

**Naive Bayes.** A mail sorter who has learned how often each word shows up in junk and in real mail. For a new letter, the sorter treats each word as a separate vote for "junk" or "real", weighted by how lopsided that word's history is, and adds the votes to how common junk is overall. Treating words as separate votes is naive, since words travel in phrases, but the tally points the right way most of the time.

## Practice questions

1. What is the margin of an SVM, and why is it equal to $2 / \lVert w \rVert$?
2. What are support vectors? What happens to the boundary if you remove a training point that is not one?
3. What does the hyperparameter $C$ control? What happens as it grows?
4. Write the hinge loss and explain how it differs from the logistic loss.
5. What is the kernel trick, and why does it work for SVMs?
6. How does $k$ in k-NN affect bias and variance?
7. Why must features be scaled for k-NN and SVMs but not for decision trees?
8. Explain the curse of dimensionality and why it hurts k-NN more than linear regression.
9. What is the "naive" assumption in naive Bayes, and why does the classifier still work when it is violated?
10. Why is Laplace smoothing needed, and why are log probabilities used?
11. When would you expect naive Bayes to beat logistic regression?

::: details Answers
1. The margin is the width of the gap between the two classes around the boundary. After scaling $w$ and $b$ so the closest points have $|w^\top x + b| = 1$, each of those points is at distance $1/\lVert w \rVert$ from the boundary, so the gap is $2/\lVert w \rVert$.
2. The training points that lie on the margin edge or violate it. They are the only points with nonzero dual coefficients. Removing any other point leaves the solution unchanged.
3. $C$ is the penalty per unit of margin violation. Large $C$: few violations allowed, narrow margin, lower bias, higher variance. Small $C$: wider margin, more violations tolerated, more regularization.
4. $\max(0, 1 - y f(x))$. It is exactly zero for points classified correctly with margin at least 1, so those points do not influence the solution. Logistic loss $\log(1 + e^{-y f(x)})$ is never zero, so every point contributes, and its output can be read as a probability.
5. Replacing every dot product $x_i^\top x_j$ with a kernel $K(x_i, x_j)$ that equals a dot product in some feature space. It works because the SVM's dual problem and its prediction function use the data only through dot products, so the feature map never has to be computed.
6. Small $k$: low bias, high variance (jagged, sensitive to noise). Large $k$: high bias, low variance (smooth, eventually the global average).
7. k-NN and SVMs use distances or dot products, where a feature with a larger numeric range contributes more. Trees split on one feature at a time using only the order of its values, so rescaling changes nothing.
8. As dimension grows, a fixed amount of data becomes sparse, neighborhoods containing enough points stop being local, and distances to the nearest and farthest points become similar. k-NN depends entirely on local neighborhoods, so it degrades. Linear regression assumes a global structure with only $d + 1$ parameters, so its data needs grow linearly, not exponentially.
9. That features are conditionally independent given the class. Classification only requires the correct class to have the highest score. Dependence distorts the probability values, usually toward overconfidence, but often leaves the ranking of classes unchanged.
10. Without smoothing, a word never seen with a class has probability 0, which zeroes the entire product for that class. Logs turn a product of many small numbers, which would underflow, into a sum.
11. With little training data, with very high-dimensional sparse features such as text, when training speed matters, or when the independence assumption is roughly true. With plenty of data, logistic regression usually overtakes it.
:::

## Further reading

- [Stanford CS229 lecture notes](https://cs229.stanford.edu/main_notes.pdf), the chapters on generative learning algorithms (naive Bayes), kernel methods and support vector machines, including the dual derivation, which this book works through in [Constrained optimization and duality](../math/constrained-optimization#the-svm-dual-derived).
- [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/), free PDF. Chapter 2 contrasts least squares with nearest neighbors and explains the curse of dimensionality. Chapter 12 covers SVMs. Chapter 13 covers nearest-neighbor methods.
- [An Introduction to Statistical Learning](https://www.statlearning.com/), Chapter 9 (support vector machines), free PDF.
- Cortes and Vapnik, [Support-Vector Networks](https://doi.org/10.1007/BF00994018) (1995), the soft-margin SVM paper, open access.
- Ng and Jordan, [On Discriminative vs. Generative Classifiers: A comparison of logistic regression and naive Bayes](https://papers.nips.cc/paper/2001/hash/7b7a53e239400a13bd6be6c91c4f6c4e-Abstract.html) (2001).
- Jurafsky and Martin, [Speech and Language Processing, Chapter 4: Naive Bayes and text classification](https://web.stanford.edu/~jurafsky/slp3/), free draft.
- [scikit-learn user guide: Support Vector Machines](https://scikit-learn.org/stable/modules/svm.html), [Nearest Neighbors](https://scikit-learn.org/stable/modules/neighbors.html) and [Naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html).
