---
title: "Supervised learning, bias-variance and regularization"
description: "The supervised learning setup: train, validation and test sets, overfitting, the bias-variance decomposition, and L1 and L2 regularization."
---

# Supervised learning, bias-variance and regularization

**Supervised learning** trains a model on examples that come with the right answer so it can predict answers for new examples. The central difficulty is **overfitting**: doing well on training data but badly on new data, which this chapter explains through the bias-variance trade-off and regularization.

## Where this fits

The programming chapters of this book are about writing programs where you state the rules. Machine learning flips that: you give the computer examples and it finds the rules. The machine learning chapters cover the classical version of that idea, which is still what most production ML is built on. [Deep learning](../deep-learning/backpropagation) and [large language models](../llms/transformers) use bigger models, but every concept in this chapter carries over unchanged.

This chapter is the foundation for the rest of the machine learning chapters. It answers three questions that every later chapter assumes you can answer:

1. What does it mean to "learn" from data, precisely?
2. Why does a model that is perfect on its training data often do badly on new data?
3. What can you do about it?

The math used here is in the math chapters: [linear algebra](../math/linear-algebra), [probability](../math/probability) and [optimization](../math/optimization).

**Course mapping.** This chapter covers the opening units of CS 4375 (Introduction to Machine Learning) and CS 6375 (Machine Learning) at UT Dallas: the learning setup, generalization, model selection and regularization. See the [course map](../coursework/course-map).

## The supervised learning setup

In **supervised learning** you are given examples of inputs paired with correct outputs, and you want a function that predicts the output for inputs you have not seen.

The pieces, with the standard names:

| Piece | Symbol | Example (house prices) |
|---|---|---|
| Input, or features | $x \in \mathbb{R}^d$ | size, bedrooms, age |
| Output, label or target | $y$ | sale price |
| Training set | $\{(x_i, y_i)\}_{i=1}^n$ | 10,000 past sales |
| Model, or hypothesis | $f_\theta(x)$ | a formula with adjustable numbers $\theta$ |
| Parameters | $\theta$ | the adjustable numbers |
| Loss function | $L(y, \hat{y})$ | how bad a prediction $\hat{y}$ is when the truth is $y$ |

If $y$ is a number, the task is **regression**. If $y$ is one of a fixed set of classes, the task is **classification**.

### Learning is minimizing average loss

We assume the examples are drawn independently from some unknown distribution $P(x, y)$. The quantity we actually care about is the expected loss on a fresh example from that distribution, called the **true risk** or **generalization error**:

$$
R(\theta) = \mathbb{E}_{(x, y) \sim P}\big[L(y, f_\theta(x))\big]
$$

We cannot compute it because we do not know $P$. What we can compute is the average loss on the training set, the **empirical risk**:

$$
\hat{R}(\theta) = \frac{1}{n} \sum_{i=1}^{n} L(y_i, f_\theta(x_i))
$$

**Training** means searching for the $\theta$ that makes $\hat{R}$ small. This is called empirical risk minimization. The whole subject of generalization is about the gap between the two quantities: a small $\hat{R}$ only helps if it implies a small $R$.

Two choices define a learning algorithm:

- The **hypothesis class**: which functions $f_\theta$ are allowed. Lines, trees of depth 3, neural networks with a given shape.
- The **loss**: squared error $(y - \hat{y})^2$ for regression, cross-entropy for classification (see [Linear and logistic regression](./linear-models)).

### Parameters and hyperparameters

**Parameters** are learned from the training data by the training algorithm (the weights of a linear model). **Hyperparameters** are set before training and control the training itself (polynomial degree, regularization strength, tree depth, learning rate). Hyperparameters cannot be chosen by minimizing training loss, because the most flexible setting always wins on training data. That is why we need a second set of data.

### Train, validation and test sets

Split the data into three parts with three different jobs:

| Set | Used for | Typical share |
|---|---|---|
| Training | Fitting parameters | 60 to 80% |
| Validation | Choosing hyperparameters and comparing models | 10 to 20% |
| Test | One final, honest estimate of generalization error | 10 to 20% |

The rule that makes this work: **any data that influenced any decision about the model can no longer give an unbiased estimate of its performance.** The validation set influenced your choice of hyperparameters, so validation error is optimistic. The test set is only trustworthy if you look at it once, at the end. When data is scarce, [cross-validation](./evaluation-metrics#cross-validation) replaces the single validation split.

The split must also respect how the model will be used. If you will predict the future, split by time. If several rows belong to one patient or one user, keep each group on one side of the split. Getting this wrong is a form of [data leakage](./features-and-dimensionality#data-leakage).

## Overfitting and underfitting

Here is the central experiment of the chapter. The true relationship is $y = \sin(2\pi x)$ plus noise. We fit polynomials of degree 1, 3 and 12 to 20 noisy points and measure error on the training points and on 1,000 fresh points.

```python
import numpy as np


def poly_features(x, degree):
    """Columns 1, x, x^2, ..., x^degree."""
    return np.vander(x, degree + 1, increasing=True)


def fit_poly(x, y, degree):
    w, *_ = np.linalg.lstsq(poly_features(x, degree), y, rcond=None)
    return w


def predict_poly(w, x):
    return poly_features(x, len(w) - 1) @ w


def mse(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))


def true_f(x):
    return np.sin(2 * np.pi * x)


rng = np.random.default_rng(0)
x_train = rng.uniform(0, 1, 20)
y_train = true_f(x_train) + rng.normal(0, 0.3, 20)
x_test = rng.uniform(0, 1, 1000)
y_test = true_f(x_test) + rng.normal(0, 0.3, 1000)

errors = {}
for degree in (1, 3, 12):
    w = fit_poly(x_train, y_train, degree)
    errors[degree] = (mse(y_train, predict_poly(w, x_train)), mse(y_test, predict_poly(w, x_test)))

# degree: (train MSE, test MSE), rounded
#  1: (0.332, 0.314)   underfits: both errors high
#  3: (0.036, 0.132)   about right
# 12: (0.016, 0.331)   overfits: lowest train error, bad test error
assert errors[12][0] < errors[3][0] < errors[1][0]     # training error always falls
assert errors[3][1] < errors[1][1] and errors[3][1] < errors[12][1]   # test error is U-shaped
```

Read the three rows carefully, because they are the whole story:

- **Degree 1 underfits.** A straight line cannot follow a sine wave. Training and test error are both high and close to each other.
- **Degree 3 fits well.** Test error is close to the noise floor, which is $0.3^2 = 0.09$. No model can beat the noise floor on average.
- **Degree 12 overfits.** It has 13 parameters for 20 points, so it bends to pass near every training point, including the noise. Training error is the lowest of the three and test error is the worst.

**Overfitting** is fitting the noise in the training set in addition to the signal. Its signature is a large gap between training error and validation error. **Underfitting** is failing to fit even the signal. Its signature is high error on both.

Training error can only go down as you add flexibility, so it tells you nothing about which model to pick. Validation error does.

Overfitting is also a privacy leak: a model that memorizes its training examples reveals who was in them; see [membership inference](./privacy#membership-inference).

## The bias-variance decomposition

The U shape in test error has a precise explanation. Suppose the data is generated as $y = f(x) + \varepsilon$, where the noise $\varepsilon$ has mean 0 and variance $\sigma^2$. Imagine drawing many different training sets and training a model $\hat{f}$ on each one. At a fixed input $x$, the prediction $\hat{f}(x)$ is a random variable, because it depends on which training set you happened to draw.

The expected squared error at $x$, averaged over training sets and noise, splits into three parts:

$$
\mathbb{E}\big[(y - \hat{f}(x))^2\big]
= \underbrace{\big(\mathbb{E}[\hat{f}(x)] - f(x)\big)^2}_{\text{bias}^2}
+ \underbrace{\mathbb{E}\big[(\hat{f}(x) - \mathbb{E}[\hat{f}(x)])^2\big]}_{\text{variance}}
+ \underbrace{\sigma^2}_{\text{noise}}
$$

- **Bias** is how far the *average* model is from the truth. It measures error from wrong assumptions, such as assuming a line when the truth is a curve.
- **Variance** is how much the model changes from one training set to another. It measures sensitivity to the particular sample.
- **Noise** (irreducible error) is the part of $y$ that no function of $x$ can predict.

### Derivation

Write $\bar{f} = \mathbb{E}[\hat{f}(x)]$. Add and subtract $f$ and $\bar{f}$ inside the square:

$$
y - \hat{f} = \underbrace{(y - f)}_{\varepsilon} + \underbrace{(f - \bar{f})}_{\text{constant}} + \underbrace{(\bar{f} - \hat{f})}_{\text{mean } 0}
$$

Square it and take expectations. The three squared terms give $\sigma^2$, $\text{bias}^2$ and the variance. All three cross terms vanish: $\varepsilon$ has mean 0 and is independent of $\hat{f}$ (the new noise is not in the training set), and $\bar{f} - \hat{f}$ has mean 0 by the definition of $\bar{f}$.

### Seeing it in a simulation

We can estimate bias and variance directly by doing what the definition says: train on many training sets and look at the spread of predictions.

```python
def bias_variance(degree, trials=500, n=20, noise=0.3, seed=1):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, n)                 # fixed inputs; only the noise changes
    preds = np.empty((trials, n))
    for t in range(trials):
        y = true_f(x) + rng.normal(0, noise, n)
        preds[t] = predict_poly(fit_poly(x, y, degree), x)
    bias_sq = float(np.mean((preds.mean(axis=0) - true_f(x)) ** 2))
    variance = float(np.mean(preds.var(axis=0)))
    return bias_sq, variance


b1, v1 = bias_variance(1)
b3, v3 = bias_variance(3)
b9, v9 = bias_variance(9)

assert b1 > b3 > b9            # bias falls as the model gets more flexible
assert v1 < v3 < v9            # variance rises
assert b3 + v3 < b1 + v1       # degree 3 has the best total here
assert b3 + v3 < b9 + v9

# For least squares with p parameters and n points, the average variance is noise^2 * p / n.
assert abs(v9 - 0.09 * 10 / 20) < 0.005
```

The last assertion checks a useful fact: for least squares with $p$ parameters fitted to $n$ points, the variance averaged over the training inputs is exactly $\sigma^2 p / n$. Variance grows with the number of parameters and shrinks with the amount of data. That one formula explains most practical advice about overfitting.

<figure>
<svg viewBox="0 0 460 250" width="460" role="img" aria-label="Bias squared falls and variance rises as model complexity grows; their sum is U-shaped">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M50 20 L50 210 L440 210"/>
    <path d="M60 50 Q150 190 430 200" stroke-dasharray="6 4"/>
    <path d="M60 200 Q330 190 430 40" stroke-dasharray="2 4"/>
    <path d="M60 70 Q230 185 430 45" stroke-width="2.5"/>
    <path d="M222 128 L222 210" stroke-width="1" stroke-dasharray="3 3"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13">
    <text x="245" y="240" text-anchor="middle">Model complexity</text>
    <text x="20" y="115" text-anchor="middle" transform="rotate(-90 20 115)">Error</text>
    <text x="68" y="42">bias²</text>
    <text x="388" y="86">variance</text>
    <text x="300" y="60" text-anchor="end">total test error</text>
    <text x="222" y="226" text-anchor="middle" font-size="12">best</text>
    <text x="90" y="226" text-anchor="middle" font-size="12">underfit</text>
    <text x="380" y="226" text-anchor="middle" font-size="12">overfit</text>
  </g>
</svg>
<figcaption>The classical picture. Simple models have high bias. Flexible models have high variance. Test error is lowest in between.</figcaption>
</figure>

### Diagnosing which problem you have

| Symptom | Diagnosis | What helps |
|---|---|---|
| Training error high, validation error about the same | High bias (underfitting) | More flexible model, better features, less regularization, train longer |
| Training error low, validation error much higher | High variance (overfitting) | More data, regularization, simpler model, fewer features, ensembling |
| Both low | Good fit | Stop |

A **learning curve** plots training and validation error against the number of training examples. If the two curves have converged to a high value, more data will not help: the model is biased. If there is still a wide gap, more data will help: the model has high variance.

::: tip A caveat for deep learning
The U-shaped curve describes classical models well. Very large neural networks can fit the training data perfectly and still generalize, and test error can fall again past the point of perfect fit ("double descent"). The decomposition itself still holds. What changes is that variance does not keep rising with parameter count once training methods and implicit regularization are taken into account. For interviews about classical ML, use the U-shaped picture.
:::

## Regularization

**Regularization** is any change to training that is meant to reduce variance, usually accepting a little extra bias in exchange. The most common form adds a penalty on the size of the weights to the training loss:

$$
J(w) = \underbrace{\frac{1}{n}\sum_{i=1}^{n} L\big(y_i, f_w(x_i)\big)}_{\text{fit the data}} + \underbrace{\lambda \, \Omega(w)}_{\text{stay simple}}
$$

The hyperparameter $\lambda \ge 0$ sets the tradeoff. With $\lambda = 0$ there is no regularization. As $\lambda$ grows, the weights are pushed toward 0 and the model approaches a constant. You choose $\lambda$ on the validation set.

Why does penalizing large weights help? Look at the degree-12 polynomial above. To pass through noisy points it uses enormous coefficients with alternating signs that nearly cancel. Large weights mean the output changes violently when the input changes a little, which is exactly what high variance looks like. Keeping weights small forces a smoother function.

### L2 regularization (ridge)

The L2 penalty is the sum of squared weights:

$$
\Omega(w) = \lVert w \rVert_2^2 = \sum_j w_j^2
$$

For linear regression this is called **ridge regression**, and it has a closed-form solution. With the loss written as $\lVert Xw - y\rVert^2 + \lambda \lVert w \rVert^2$:

$$
w_{\text{ridge}} = (X^\top X + \lambda I)^{-1} X^\top y
$$

Compare with ordinary least squares, $w = (X^\top X)^{-1} X^\top y$. Adding $\lambda I$ makes the matrix invertible even when features are collinear or when there are more features than examples, which is a second reason ridge is used.

In gradient descent, the L2 penalty adds $2\lambda w$ to the gradient, so each step first shrinks every weight by a constant factor and then applies the usual update. That is why it is also called **weight decay**.

### L1 regularization (lasso)

The L1 penalty is the sum of absolute values:

$$
\Omega(w) = \lVert w \rVert_1 = \sum_j |w_j|
$$

For linear regression this is the **lasso**. Its defining property is that it drives some weights to **exactly zero**, so it performs feature selection as a side effect. There is no closed form, but coordinate descent solves it one weight at a time using the **soft-thresholding** function, which shrinks a value toward 0 and clips it to 0 if it is within $t$ of 0:

$$
S(z, t) = \operatorname{sign}(z)\,\max(|z| - t,\ 0)
$$

### Why L1 gives zeros and L2 does not

Three ways to see it. Use whichever one sticks.

**The gradient view.** The L2 penalty's gradient on weight $w_j$ is $2\lambda w_j$. It gets weaker as the weight gets smaller, so the weight approaches 0 but never arrives. The L1 penalty's gradient is $\lambda \operatorname{sign}(w_j)$, a constant push regardless of size. A weight that only helps the data loss a little is pushed all the way to 0 and held there.

**The geometric view.** Minimizing loss plus penalty is equivalent to minimizing the loss subject to the weights lying inside a region: a diamond for L1, a circle for L2. The solution is where the loss contours first touch the region. A diamond has corners on the axes, and contours usually hit a corner first. At a corner, some coordinates are exactly 0.

<figure>
<svg viewBox="0 0 480 220" width="480" role="img" aria-label="Loss contours touch the L1 diamond at a corner on an axis, and touch the L2 circle at a point where both weights are nonzero">
  <g fill="none" stroke="currentColor" stroke-width="1.2">
    <path d="M20 140 L220 140 M110 20 L110 200" stroke-width="1"/>
    <path d="M110 90 L160 140 L110 190 L60 140 Z" stroke-width="2"/>
    <ellipse cx="160" cy="55" rx="16" ry="11" transform="rotate(-35 160 55)"/>
    <ellipse cx="160" cy="55" rx="36" ry="24" transform="rotate(-35 160 55)"/>
    <ellipse cx="160" cy="55" rx="55" ry="35.5" transform="rotate(-35 160 55)"/>
    <path d="M260 140 L460 140 M350 20 L350 200" stroke-width="1"/>
    <circle cx="350" cy="140" r="50" stroke-width="2"/>
    <ellipse cx="400" cy="55" rx="16" ry="11" transform="rotate(-35 400 55)"/>
    <ellipse cx="400" cy="55" rx="36" ry="24" transform="rotate(-35 400 55)"/>
    <ellipse cx="400" cy="55" rx="55" ry="38" transform="rotate(-35 400 55)"/>
  </g>
  <g fill="currentColor">
    <circle cx="110" cy="90" r="4"/>
    <circle cx="372" cy="95" r="4"/>
    <circle cx="160" cy="55" r="2.5"/>
    <circle cx="400" cy="55" r="2.5"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13">
    <text x="110" y="216" text-anchor="middle">L1: solution at a corner</text>
    <text x="350" y="216" text-anchor="middle">L2: both weights nonzero</text>
    <text x="214" y="156" font-size="12">w₁</text>
    <text x="116" y="30" font-size="12">w₂</text>
    <text x="454" y="156" font-size="12">w₁</text>
    <text x="356" y="30" font-size="12">w₂</text>
  </g>
</svg>
<figcaption>Ellipses are contours of the data loss around its unregularized minimum. The large dot is the regularized solution. The diamond's corner sets w₁ to exactly 0.</figcaption>
</figure>

**The Bayesian view.** Minimizing squared error plus an L2 penalty is the same as finding the most probable weights (the MAP estimate) under a Gaussian prior centered at 0. An L1 penalty corresponds to a Laplace prior, which has a sharp peak at 0 and heavier tails. The Laplace prior says "most weights are exactly irrelevant, a few are large".

The derivation, and why only the MAP (not the posterior) is sparse, is in [Regularization is a prior](../math/bayesian-inference#regularization-is-a-prior).

### Both in code

The data below has 8 features, but only the first two matter.

```python
def ridge_fit(X, y, lam):
    d = X.shape[1]
    return np.linalg.solve(X.T @ X + lam * np.eye(d), X.T @ y)


def soft_threshold(z, t):
    return np.sign(z) * np.maximum(np.abs(z) - t, 0.0)


def lasso_fit(X, y, lam, sweeps=200):
    """Minimizes (1 / 2n) * ||y - Xw||^2 + lam * ||w||_1 by coordinate descent."""
    n, d = X.shape
    w = np.zeros(d)
    col_sq = (X ** 2).sum(axis=0) / n
    for _ in range(sweeps):
        for j in range(d):
            residual = y - X @ w + X[:, j] * w[j]      # residual ignoring feature j
            rho = X[:, j] @ residual / n
            w[j] = soft_threshold(rho, lam) / col_sq[j]
    return w


def test_soft_threshold():
    assert soft_threshold(3.0, 1.0) == 2.0       # shrunk toward 0
    assert soft_threshold(-3.0, 1.0) == -2.0
    assert soft_threshold(0.4, 1.0) == 0.0       # inside the threshold: exactly 0


rng = np.random.default_rng(2)
X = rng.normal(size=(100, 8))
true_w = np.array([3.0, -2.0, 0, 0, 0, 0, 0, 0])
y = X @ true_w + rng.normal(0, 0.5, 100)

w_ols = ridge_fit(X, y, 0.0)       # [ 2.99 -2.04  0.03  0.01 -0.01 -0.07 -0.04 -0.08]
w_ridge = ridge_fit(X, y, 50.0)    # [ 2.07 -1.24 -0.03  0.06  0.01 -0.03  0.01 -0.03]
w_lasso = lasso_fit(X, y, 0.2)     # [ 2.80 -1.80  0.    0.    0.    0.    0.    0.  ]

assert np.linalg.norm(w_ridge) < np.linalg.norm(w_ols)     # ridge shrinks everything
assert np.all(w_ridge != 0)                                # but nothing is exactly zero
assert np.all(w_lasso[2:] == 0)                            # lasso zeroes the six useless features
assert np.all(np.abs(w_lasso[:2]) < np.abs(w_ols[:2]))     # and shrinks the ones it keeps
```

And regularization rescuing the overfit degree-12 polynomial from earlier:

```python
P_train = poly_features(x_train, 12)
w_reg = ridge_fit(P_train, y_train, 1e-3)
w_unreg = fit_poly(x_train, y_train, 12)

test_reg = mse(y_test, predict_poly(w_reg, x_test))        # about 0.11
test_unreg = mse(y_test, predict_poly(w_unreg, x_test))    # about 0.33
assert test_reg < test_unreg
assert np.abs(w_reg).max() < 100 < np.abs(w_unreg).max()   # the unregularized weights are huge
```

Same model class, same data, a tiny penalty: the largest coefficient drops from the millions to about 14, and the test error drops by a factor of three.

### L1 versus L2 at a glance

| | L2 (ridge) | L1 (lasso) |
|---|---|---|
| Penalty | $\sum_j w_j^2$ | $\sum_j \lvert w_j \rvert$ |
| Effect on weights | Shrinks all, none exactly 0 | Sets some exactly to 0 |
| Feature selection | No | Yes |
| Correlated features | Spreads weight across them | Tends to keep one and drop the rest |
| Solution | Closed form for linear regression | Iterative (coordinate descent, proximal methods) |
| Differentiable | Everywhere | Not at 0 |
| Prior (MAP view) | Gaussian | Laplace |

**Elastic net** uses both penalties at once. It keeps the sparsity of L1 and handles groups of correlated features more stably.

### Practical rules

- **Standardize features before regularizing.** The penalty treats all weights alike, but a feature measured in millimeters needs a much smaller weight than the same feature in kilometers. Without scaling, the penalty falls unevenly. See [feature scaling](./features-and-dimensionality#scaling).
- **Do not penalize the bias term.** The intercept just sets the average output. Shrinking it toward 0 makes no sense.
- **Tune $\lambda$ on validation data**, usually on a log scale: 0.001, 0.01, 0.1, 1, 10.

### Other ways to regularize

The weight penalty is one tool among several that all reduce variance:

- **More data.** Variance falls as $n$ grows. This is the most reliable fix when it is available.
- **A simpler model.** Fewer features, lower degree, shallower trees.
- **Early stopping.** Stop iterative training when validation error starts rising.
- **Ensembling.** Averaging many models reduces variance. See [Decision trees and ensembles](./trees-and-ensembles).
- **Dropout and data augmentation** for neural networks. See [Optimizers, initialization, normalization and regularization](../deep-learning/training-techniques).

## Learning theory in brief

Everything so far *measures* generalization on held-out data. Learning theory asks what can be promised in advance: **when does low training error imply low true error?** In the notation above, when is $R(h)$ guaranteed to be close to $\hat{R}(h)$ for the hypothesis $h$ that training returns? This section uses classification with 0/1 loss, so both risks are error rates.

For one hypothesis fixed *before* seeing the data, the answer is immediate. Its training error is an average of $n$ independent 0/1 variables whose mean is its true error, so [Hoeffding's inequality](../math/probability#concentration-markov-chebyshev-and-hoeffding) gives

$$
P\big(\lvert \hat{R}(h) - R(h) \rvert \ge \varepsilon\big) \le 2e^{-2n\varepsilon^2}
$$

Training breaks the "fixed before" condition. It searches the class and returns a hypothesis *because* its training error is low, and among many candidates the best-looking one is disproportionately one that got lucky on this sample.

### A finite class: Hoeffding plus the union bound

Let the class $H$ contain $\lvert H \rvert$ hypotheses. The fix is to demand that *no* hypothesis is misleading. The chance that at least one of them has a gap of $\varepsilon$ or more is at most the sum of the individual chances (the union bound):

$$
P\big(\exists\, h \in H: \lvert \hat{R}(h) - R(h) \rvert \ge \varepsilon\big) \le 2\,\lvert H \rvert\, e^{-2n\varepsilon^2}
$$

Set the right side to $\delta$ and solve for $\varepsilon$. With probability at least $1 - \delta$, **for every $h$ in $H$ at once**:

$$
R(h) \le \hat{R}(h) + \sqrt{\frac{\ln \lvert H \rvert + \ln(2/\delta)}{2n}}
$$

This is **uniform convergence**. Because it covers all hypotheses simultaneously, it covers whichever one the algorithm picks, however it picks. It also shows empirical risk minimization works: if $\hat{h}$ has the lowest training error and $h^\ast$ the lowest true error in $H$, then $R(\hat{h}) \le \hat{R}(\hat{h}) + \varepsilon \le \hat{R}(h^\ast) + \varepsilon \le R(h^\ast) + 2\varepsilon$.

With $n = 2000$ and $\delta = 0.05$ the gap is at most 0.030 for a single model, 0.051 for the best of a thousand and 0.066 for the best of a million. The first number is why a test set used once is trustworthy. The second is why validation error after comparing a thousand configurations is not.

**PAC learning** names this kind of guarantee: the output is **p**robably (with probability at least $1 - \delta$) **a**pproximately **c**orrect (within $\varepsilon$ of the best in the class), for any data distribution. The number of examples that suffices is the **sample complexity**. Solving the bound for $n$:

$$
n \ge \frac{\ln \lvert H \rvert + \ln(2/\delta)}{2\varepsilon^2}
$$

Data needs grow only with the *logarithm* of the class size. Since $\log_2 \lvert H \rvert$ is the number of bits needed to name a hypothesis, the bound says: you need data in proportion to the description length of your model. When some hypothesis is perfect, a different argument improves $1/\varepsilon^2$ to $1/\varepsilon$; see [PAC learning](../coursework/cs-6375-machine-learning#pac-learning) in the CS 6375 page and the worked sample sizes in [CS 4375](../coursework/cs-4375-machine-learning#learning-theory-hmms-and-reinforcement-learning).

```python
import math


def finite_class_gap(class_size, n, delta):
    return math.sqrt((math.log(class_size) + math.log(2 / delta)) / (2 * n))


assert [round(finite_class_gap(k, 2000, 0.05), 3) for k in (1, 10 ** 3, 10 ** 6)] == [0.030, 0.051, 0.066]

# A class of 51 threshold rules "predict 1 when x >= a". Labels follow the rule a = 0.3, flipped 20% of the time,
# so the true error of threshold a is known exactly: 0.2 + 0.6 * |a - 0.3|.
lt_rng = np.random.default_rng(0)
lt_thresholds = np.linspace(0, 1, 51)
lt_true_risk = 0.2 + 0.6 * np.abs(lt_thresholds - 0.3)
lt_trials, lt_n = 4000, 50
lt_x = lt_rng.uniform(0, 1, (lt_trials, lt_n))
lt_y = (lt_x >= 0.3) ^ (lt_rng.uniform(size=(lt_trials, lt_n)) < 0.2)
lt_train_risk = np.stack([((lt_x >= a) != lt_y).mean(axis=1) for a in lt_thresholds], axis=1)   # trials x 51

lt_gaps = np.abs(lt_train_risk - lt_true_risk)
lt_eps = finite_class_gap(51, lt_n, delta=0.05)                    # about 0.276
assert np.mean(lt_gaps.max(axis=1) >= lt_eps) <= 0.05              # the uniform bound holds (with room to spare)
assert np.mean(lt_gaps[:, 0] >= finite_class_gap(1, lt_n, 0.05)) <= 0.05   # and so does the one-hypothesis bound

# Selection makes training error optimistic: the chosen rule looks better than it is, on average.
lt_pick = lt_train_risk.argmin(axis=1)
lt_rows = np.arange(lt_trials)
assert lt_train_risk[lt_rows, lt_pick].mean() < lt_true_risk[lt_pick].mean() - 0.02    # 0.19 seen, 0.22 real
assert abs((lt_train_risk[:, 15] - lt_true_risk[15]).mean()) < 0.005   # a rule fixed in advance has no such bias
assert np.all(lt_true_risk[lt_pick] <= lt_true_risk.min() + 2 * lt_eps + 1e-12)   # ERM is within 2 * eps of the best
```

### Infinite classes: VC dimension

Linear classifiers have infinitely many members, so $\ln \lvert H \rvert$ is useless. But on a given sample, many of them behave identically. What matters is how many distinct *labelings* of the data the class can produce.

A set of points is **shattered** by $H$ if every one of the $2^k$ ways to label its $k$ points is produced by some hypothesis. The **VC dimension** of $H$ is the size of the largest set it can shatter. One shattered set of size $k$ shows the VC dimension is at least $k$; to show it is below $k$ you must show that *no* set of $k$ points can be shattered.

- **Thresholds on a line** ("1 when $x \ge a$"): one point can get either label. For two points $x_1 < x_2$, labeling $x_1$ positive and $x_2$ negative is impossible. VC dimension 1.
- **Intervals** ("1 when $a \le x \le b$"): any two points can be shattered. For three, positive-negative-positive is impossible, since an interval containing the outer two contains the middle one. VC dimension 2.
- **Lines in the plane**: three points not on a common line can be shattered, because a line can cut any one of them off from the other two. Four points never can. Either one lies inside the triangle of the others, and then labeling it against the other three fails because a half-plane containing the three corners contains everything between them. Or the four form a quadrilateral, and giving opposite corners the same label (the XOR pattern) fails because the two diagonals cross, and the crossing point would have to be on both sides. VC dimension 3. In $d$ dimensions it is $d + 1$, the number of weights including the intercept.

```python
from itertools import combinations, product


def labelings_thresholds(points):
    cuts = [min(points) - 1] + [p + 1e-9 for p in points]
    return {tuple(x >= a for x in points) for a in cuts}


def labelings_intervals(points):
    cuts = sorted([min(points) - 1] + [p - 1e-9 for p in points] + [p + 1e-9 for p in points])
    return {tuple(a <= x <= b for x in points) for a in cuts for b in cuts}


def labelings_lines(points):
    """Every labeling of 2D points by a half-plane, trying each direction set by a pair of points (tilted both ways)."""
    P = np.asarray(points, dtype=float)
    found = {tuple([False] * len(P)), tuple([True] * len(P))}
    for i, j in combinations(range(len(P)), 2):
        dx, dy = P[j] - P[i]
        for angle in (np.arctan2(dy, dx) + np.pi / 2 + tilt for tilt in (-1e-6, 1e-6)):
            proj = P @ np.array([np.cos(angle), np.sin(angle)])
            for cut in proj:
                found.add(tuple(proj >= cut))
                found.add(tuple(proj < cut))
    return found


def shatters(labelings, points):
    return len(labelings(points)) == 2 ** len(points)


def test_vc_dimension_by_brute_force():
    assert shatters(labelings_thresholds, [0.4]) and not shatters(labelings_thresholds, [0.4, 0.7])
    assert shatters(labelings_intervals, [0.2, 0.7]) and not shatters(labelings_intervals, [0.2, 0.5, 0.7])
    assert (True, False, True) not in labelings_intervals([0.2, 0.5, 0.7])
    assert shatters(labelings_lines, [(0, 0), (1, 0), (0, 1)])
    assert not shatters(labelings_lines, [(0, 0), (1, 0), (2, 0)])               # three points on one line
    assert not shatters(labelings_lines, [(0, 0), (1, 0), (0, 1), (1, 1)])       # square: XOR is missing
    assert (True, False, False, True) not in labelings_lines([(0, 0), (1, 0), (0, 1), (1, 1)])
    assert not shatters(labelings_lines, [(0, 0), (3, 0), (0, 3), (1, 1)])       # one point inside a triangle
    rng_sets = np.random.default_rng(1)
    for _ in range(50):                                                          # no random 4 points are shattered
        pts = rng_sets.uniform(0, 1, (4, 2))
        assert shatters(labelings_lines, pts[:3]) and not shatters(labelings_lines, pts)
```

**The VC bound.** With probability at least $1 - \delta$, for every $h$ in a class of VC dimension $d_{VC}$:

$$
R(h) \le \hat{R}(h) + O\!\left(\sqrt{\frac{d_{VC}\,\ln(n / d_{VC}) + \ln(1/\delta)}{n}}\right)
$$

It is the finite-class bound with $\ln \lvert H \rvert$ replaced by roughly $d_{VC} \ln n$. The reason is a counting fact (Sauer's lemma): a class with VC dimension $d_{VC}$ produces at most on the order of $n^{d_{VC}}$ labelings of $n$ points, not $2^n$, so on any sample it acts like a finite class of polynomial size. The gap is small once $n$ is a healthy multiple of $d_{VC}$, and a class with infinite VC dimension gets no guarantee of this kind at all. VC dimension is not always the parameter count; the [CS 6375 page](../coursework/cs-6375-machine-learning#vc-dimension) gives a one-parameter class with infinite VC dimension.

### What this says about the rest of the chapter

The bound is the [bias-variance tradeoff](#the-bias-variance-decomposition) as an inequality. A richer class lowers the first term, the training error it can reach, and raises the second, the price of having more ways to fit noise. [Regularization](#regularization) is a way to shrink the class without changing its parameter count: restricting weights to a small norm leaves fewer effectively different functions, and minimizing "training error plus a complexity penalty" is the bound turned into an objective (**structural risk minimization**). For large-margin classifiers the complexity term depends on the margin and the weight norm, not the dimension, which is why [SVMs](./svm-and-knn#support-vector-machines) work in huge feature spaces.

**Deep networks.** For a network with millions of weights and fewer training examples than weights, these bounds exceed 1. A bound that says the error rate is at most, say, 140% is called **vacuous**: true and useless. Worse, Zhang and coauthors (2017) showed that standard image networks fit randomly relabeled training sets perfectly. The same class and the same algorithm generalize on real labels and cannot generalize on random ones, so no bound that depends only on the hypothesis class can explain the difference; the explanation has to involve the data and the training algorithm, and it is still an active research question. The ideas keep their value as guides: control capacity (weight decay, early stopping), prefer large margins, hold out data because one fixed model is a class of size 1, and remember that every model compared on a benchmark spends some of its $\ln \lvert H \rvert$ budget.

## Common traps

- **"Low training error means a good model."** Training error measures memory. Only held-out error measures learning.
- **"The test set is for tuning."** The moment you tune on it, it becomes a validation set and you no longer have an honest estimate.
- **"More data fixes everything."** More data reduces variance. It does nothing for bias. A line will never fit a sine wave no matter how many points you give it.
- **"Regularization always improves accuracy."** It trades variance for bias. Too much regularization underfits.
- **"Bias in bias-variance means unfairness."** It is a statistical term: systematic error of the average model. It is unrelated to social bias, and unrelated to the "bias term" (intercept) of a linear model. Three different meanings for one word.
- **"L2 does feature selection."** L2 makes weights small, not zero. Only L1 produces exact zeros.
- **"A generalization bound predicts the test error."** PAC and VC bounds are worst-case ceilings over every data distribution. They are usually far above the real gap and are vacuous for deep networks. Use them for how the gap scales with data and capacity, and measure the gap itself with held-out data.
- **"VC dimension is the number of parameters."** It equals $d + 1$ for linear classifiers, but it is defined by shattering, not by counting weights. A one-parameter class can have infinite VC dimension, and a norm or margin constraint can make the effective capacity far smaller than the parameter count.
- **"A more complex model is always higher variance."** It is, for a fixed training procedure. Regularization, ensembling and more data can all make a complex model lower variance than a simple one.

## Explain it simply

A student preparing for an exam has a stack of past papers with answers. One student memorizes every past paper word for word. They score 100% on those papers and fail the real exam, because the real questions are new. That is overfitting: high variance, learning the accidents of the particular examples. Another student decides every answer is "C". They score the same mediocre mark on the past papers and on the real exam. That is underfitting: high bias, a rule too crude to capture the subject. The student you want learns the ideas behind the answers, which is harder to measure, so the teacher holds back a few papers the student has never seen and uses those to check. That held-back stack is the validation set, and a final sealed paper is the test set.

Regularization is the teacher saying "explain it in two sentences". A short explanation cannot encode every quirk of every past paper, so it is forced to capture what the papers have in common. L2 says "keep every part of your explanation modest". L1 says "use as few ideas as possible", so it throws the unimportant ones away completely.

## Practice questions

1. What is the difference between empirical risk and true risk?
2. Why do you need both a validation set and a test set?
3. A model has 99% training accuracy and 70% validation accuracy. What is wrong, and what are three things you could try?
4. A model has 72% training accuracy and 70% validation accuracy, and you need 90%. What is wrong, and will collecting more data help?
5. State the bias-variance decomposition of expected squared error and say what each term means.
6. Why does L1 regularization produce sparse weights while L2 does not?
7. What happens to bias and variance as the regularization strength $\lambda$ increases?
8. Why should features be standardized before applying L1 or L2 regularization?
9. What is the closed-form solution for ridge regression, and why does it exist even when $X^\top X$ is not invertible?
10. In k-nearest neighbors, does increasing $k$ raise or lower variance?
11. You evaluate 500 hyperparameter configurations on a validation set of 5,000 examples and pick the best. Using the finite-class bound with $\delta = 0.05$, how far can the winner's true error be from its validation error? Compare with a single model on a fresh test set of the same size.
12. What is the VC dimension of the class of intervals on the real line, and how do you prove both directions?
13. A network with ten million weights reaches 0% training error on 50,000 images and 5% test error. Why does the VC bound not explain this, and what experiment shows that no bound based only on the hypothesis class can?

::: details Answers
1. Empirical risk is the average loss on the training set, which you can compute. True risk is the expected loss on new data from the same distribution, which you cannot compute and must estimate with held-out data.
2. The validation set is used to choose hyperparameters and models, so the chosen model is partly fitted to it and its validation error is optimistic. The test set is untouched until the end, so it gives an unbiased estimate.
3. High variance (overfitting). Options: more training data, stronger regularization, a simpler model or fewer features, early stopping, ensembling such as bagging.
4. High bias (underfitting). More data will not help much because the two errors have already converged. Use a more flexible model, add better features, or reduce regularization.
5. Expected squared error equals bias squared plus variance plus irreducible noise. Bias is the gap between the average model (over training sets) and the truth. Variance is how much the model's prediction varies across training sets. Noise is the variance of $y$ that $x$ cannot explain.
6. The L1 penalty pushes each weight toward 0 with constant force $\lambda$ regardless of the weight's size, so weak weights reach exactly 0. The L2 push is proportional to the weight, so it fades as the weight shrinks and never reaches 0. Geometrically, the L1 constraint region has corners on the axes where solutions tend to land.
7. Bias increases and variance decreases. At $\lambda = 0$ you have the unregularized model. As $\lambda \to \infty$ the weights go to 0 and the model predicts a constant.
8. The penalty depends on the size of the weights, and the size of a weight depends on the units of its feature. Without scaling, features on large scales (which need small weights) are barely penalized and features on small scales are penalized heavily.
9. $w = (X^\top X + \lambda I)^{-1} X^\top y$. The matrix $X^\top X$ is positive semidefinite, so adding $\lambda I$ with $\lambda > 0$ makes every eigenvalue at least $\lambda$, which makes it invertible.
10. It lowers variance and raises bias. With $k = 1$ the prediction depends on a single neighbor and changes with every change in the data. Averaging over more neighbors is smoother. See [SVMs and k-nearest neighbors](./svm-and-knn).
11. The validation set was not used to fit parameters, so the 500 configurations are a finite class of size 500 evaluated on $n = 5000$ examples. The gap is at most $\sqrt{(\ln 500 + \ln 40) / 10000} \approx 0.031$ for all of them at once, with probability 95%. A single model on a fresh test set gets $\sqrt{\ln 40 / 10000} \approx 0.019$. Selecting among 500 costs about 64% more uncertainty, not 500 times more, because the class size enters through a logarithm.
12. It is 2. At least 2: any two points $x_1 < x_2$ are shattered, since an interval can contain neither, only $x_1$, only $x_2$, or both. Less than 3: for any three points $x_1 < x_2 < x_3$, an interval containing $x_1$ and $x_3$ contains $x_2$, so the labeling positive, negative, positive is never produced. The lower bound needs one shattered set; the upper bound needs an argument about every set of that size.
13. The VC dimension of such a network is far larger than 50,000, so the complexity term exceeds 1 and the bound is vacuous. The random-label experiment (Zhang and coauthors, 2017) settles the stronger claim: the same architecture trained the same way fits randomly relabeled images perfectly, where test error is necessarily at chance. One class and one algorithm give both good and useless generalization, so the difference must come from the data and from which solution training finds, not from the size of the class.
:::

## Further reading

- [An Introduction to Statistical Learning](https://www.statlearning.com/) (James, Witten, Hastie, Tibshirani), free PDF. Chapters 2, 5 and 6 cover this chapter's material.
- [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/) (Hastie, Tibshirani, Friedman), free PDF. Section 7.3 has the bias-variance decomposition, and Chapter 3 covers ridge and lasso.
- [Stanford CS229 lecture notes](https://cs229.stanford.edu/main_notes.pdf), the sections on generalization and regularization.
- [scikit-learn user guide: linear models](https://scikit-learn.org/stable/modules/linear_model.html), for ridge, lasso and elastic net in practice.
- [Foundations of Machine Learning](https://cs.nyu.edu/mohri/mlbook/) (Mohri, Rostamizadeh, Talwalkar, MIT Press, 2nd edition 2018), free PDF and HTML from the book page. The opening chapters cover PAC learning, finite-class bounds and VC dimension with full proofs.
- Zhang, Bengio, Hardt, Recht and Vinyals, [Understanding deep learning requires rethinking generalization](https://arxiv.org/abs/1611.03530) (ICLR 2017), the random-label experiment.
- Belkin, Hsu, Ma and Mandal, [Reconciling modern machine-learning practice and the classical bias-variance trade-off](https://arxiv.org/abs/1812.11118) (2019), the double descent paper.
