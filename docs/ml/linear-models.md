---
title: "Linear and logistic regression"
description: "Linear and logistic regression from the ground up: least squares, gradient descent, maximum likelihood, the logistic gradient and softmax."
---

# Linear and logistic regression

**Linear regression** predicts a number as a weighted sum of the input features, fitted by least squares. **Logistic regression** passes the same weighted sum through a sigmoid to predict the probability of a class, and softmax extends it to many classes.

## Where this fits

The [first chapter of this part](./supervised-learning) described learning in general: pick a family of functions, pick a loss, minimize the average loss. This chapter does that with the simplest useful family, functions that are a weighted sum of the inputs. Linear regression predicts a number. Logistic regression predicts a probability of a class.

These two models deserve more attention than their simplicity suggests:

- They are strong baselines. On tabular data with good features, they are often within reach of far more complicated models, and they train in seconds.
- They are interpretable. Each weight says something you can explain to a non-specialist.
- They are the building block of everything later. A neural network is layers of "weighted sum, then a nonlinearity". The last layer of almost every classifier, including a large language model choosing the next token, is logistic regression's multi-class form (softmax) applied to learned features.

The chapters that follow each fix a limitation of linear models: [trees](./trees-and-ensembles) handle interactions and nonlinearity automatically, [SVMs](./svm-and-knn) change the loss and add kernels, and [k-nearest neighbors](./svm-and-knn#k-nearest-neighbors) drops the assumption of a global formula altogether.

**Course mapping.** Linear regression, logistic regression, gradient descent and maximum likelihood are core units of CS 4375 (Introduction to Machine Learning) and CS 6375 (Machine Learning). The statistical inference at the end connects to CS 6313 (Statistical Methods for Data Science). See the [course map](../coursework/course-map).

## Linear regression

### The model

Predict the output as a weighted sum of the features plus a constant:

$$
\hat{y} = w_0 + w_1 x_1 + w_2 x_2 + \dots + w_d x_d
$$

$w_0$ is the **intercept** (also called the bias term). Each other weight $w_j$ says how much the prediction changes when feature $j$ increases by one unit and the other features stay fixed.

To keep the notation short, give every example a constant feature $x_0 = 1$. Then the model is a dot product, $\hat{y} = w^\top x$. Stack the $n$ examples as rows of a matrix $X$ (shape $n \times (d+1)$) and the targets as a vector $y$. All predictions at once are $\hat{y} = Xw$.

"Linear" means linear in the **weights**. The features can be anything: $x^2$, $\log x$, products of two inputs. The polynomial fits in the previous chapter were linear regression on the features $1, x, x^2, \dots$

### The loss: least squares

The difference between a target and its prediction is the **residual**, $r_i = y_i - \hat{y}_i$. Least squares chooses the weights that minimize the sum of squared residuals:

$$
J(w) = \sum_{i=1}^{n} (y_i - w^\top x_i)^2 = \lVert y - Xw \rVert^2
$$

Why squares? Three reasons, in increasing order of depth: squaring makes positive and negative errors both count; the resulting problem has an exact solution; and it is what you get from assuming Gaussian noise, shown [below](#why-squared-error-the-maximum-likelihood-view).

### Solving it exactly: the normal equations

$J$ is a bowl-shaped (convex) function of $w$, so its minimum is where the gradient is zero. Expand and differentiate:

$$
\begin{aligned}
J(w) &= (y - Xw)^\top (y - Xw) \\
\nabla_w J &= -2 X^\top (y - Xw)
\end{aligned}
$$

Setting the gradient to zero gives the **normal equations**:

$$
X^\top X \, w = X^\top y
\qquad\Longrightarrow\qquad
w = (X^\top X)^{-1} X^\top y
$$

**The geometric meaning** is worth holding on to. The gradient condition says $X^\top (y - Xw) = 0$: the residual vector is perpendicular to every column of $X$. The predictions $Xw$ can only be combinations of the columns of $X$, so they live in a flat subspace. Least squares picks the point in that subspace closest to $y$, and the closest point is the one where the leftover error sticks straight out of the subspace. Linear regression is an orthogonal projection of $y$ onto the space spanned by the features.

<figure>
<svg viewBox="0 0 400 210" width="400" role="img" aria-label="The target vector y is projected straight down onto the plane spanned by the feature columns; the residual is perpendicular to the plane">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M30 170 L250 190 L370 120 L150 100 Z" stroke-width="1.2"/>
    <path d="M110 150 L258 143" marker-end="url(#lmArrow)"/>
    <path d="M110 150 L252 36" marker-end="url(#lmArrow)"/>
    <path d="M260 138 L260 42" stroke-dasharray="5 4"/>
    <path d="M250 143 L250 133 L260 132.5" stroke-width="1"/>
  </g>
  <defs><marker id="lmArrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13">
    <text x="262" y="30">y (targets)</text>
    <text x="268" y="158">Xw (predictions)</text>
    <text x="268" y="95">residual y − Xw</text>
    <text x="40" y="188" font-size="12">all combinations of the feature columns</text>
  </g>
</svg>
<figcaption>Least squares as projection. The prediction is the shadow of y on the plane of things the features can express, and the residual is perpendicular to that plane.</figcaption>
</figure>

A house-price example. The true rule used to generate the data is price = 50 + 3.0 × size − 1.5 × age, plus noise.

```python
import numpy as np

rng = np.random.default_rng(0)
n = 200
size = rng.uniform(50, 250, n)           # square meters
age = rng.uniform(0, 40, n)              # years
price = 50 + 3.0 * size - 1.5 * age + rng.normal(0, 20, n)    # thousands of dollars

X = np.column_stack([np.ones(n), size, age])       # the column of ones is the intercept

w_normal = np.linalg.solve(X.T @ X, X.T @ price)   # normal equations
w_lstsq, *_ = np.linalg.lstsq(X, price, rcond=None)

assert np.allclose(w_normal, w_lstsq)
assert np.allclose(w_normal, [48.975, 2.996, -1.391], atol=1e-3)   # close to the true 50, 3.0, -1.5

residual = price - X @ w_normal
assert np.allclose(X.T @ residual, 0, atol=1e-6)   # residual is orthogonal to every feature column
```

Two implementation notes:

- Use `np.linalg.solve` or `np.linalg.lstsq`, never an explicit matrix inverse. They are faster and more accurate. `lstsq` uses the SVD and also works when $X^\top X$ is not invertible.
- Because the residual is orthogonal to the column of ones, **the residuals of a model with an intercept always sum to zero**.

### Solving it iteratively: gradient descent

The exact solution costs about $O(nd^2 + d^3)$ time, which is fine for hundreds or thousands of features and hopeless for millions. It also does not exist for most other models. **Gradient descent** is the general alternative: start anywhere, repeatedly step downhill.

$$
w \leftarrow w - \eta \, \nabla_w J(w)
$$

$\eta$ is the **learning rate**. For the mean squared error $\frac{1}{n}\lVert Xw - y\rVert^2$, the gradient is $\frac{2}{n} X^\top (Xw - y)$: each example's error, multiplied by its features, averaged.

```python
def gradient_descent(X, y, lr, steps):
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        grad = 2 / len(y) * X.T @ (X @ w - y)
        w -= lr * grad
    return w


# Standardize the features: subtract the mean, divide by the standard deviation.
F = np.column_stack([size, age])
mu, sd = F.mean(axis=0), F.std(axis=0)
X_scaled = np.column_stack([np.ones(n), (F - mu) / sd])

w_gd = gradient_descent(X_scaled, price, lr=0.1, steps=500)
w_exact = np.linalg.solve(X_scaled.T @ X_scaled, X_scaled.T @ price)
assert np.allclose(w_gd, w_exact)

# The scaled model is the same model. Convert its weights back to the original units:
assert np.allclose(w_gd[1:] / sd, w_normal[1:])
```

**Why the scaling step matters.** Without it, size ranges over hundreds and the intercept column is all ones, so the loss surface is a long, narrow valley: very steep in one direction, almost flat in another. A learning rate small enough not to overshoot in the steep direction makes almost no progress in the flat one.

```python
w_slow = gradient_descent(X, price, lr=1e-5, steps=500)     # unscaled features
mse_slow = np.mean((X @ w_slow - price) ** 2)
mse_best = np.mean((X @ w_normal - price) ** 2)
assert mse_slow > 1.4 * mse_best          # 500 steps later, still far from the minimum
assert abs(w_slow[0] - w_normal[0]) > 40  # the intercept has barely moved from 0

with np.errstate(all="ignore"):
    w_diverged = gradient_descent(X, price, lr=1e-4, steps=100)
assert not np.all(np.abs(w_diverged) < 1e10)     # ten times larger and it blows up
```

Scaling does not change what the model can represent. It changes how easy the optimization is. [Optimizers](../deep-learning/training-techniques) such as Adam are, in part, automated answers to this same problem.

| | Normal equations | Gradient descent |
|---|---|---|
| Cost | $O(nd^2 + d^3)$, one shot | $O(nd)$ per step, many steps |
| Hyperparameters | None | Learning rate, number of steps |
| Feature scaling | Not needed | Needed in practice |
| Many features ($d$ in the millions) | Infeasible | Works |
| Other models and losses | No | Yes |

**Stochastic gradient descent (SGD)** estimates the gradient from one example or a small batch per step. Each step is noisy but cheap, and it is how all large models are trained.

### Why squared error? The maximum likelihood view

Assume each target is the linear prediction plus Gaussian noise:

$$
y_i = w^\top x_i + \varepsilon_i, \qquad \varepsilon_i \sim \mathcal{N}(0, \sigma^2)
$$

Then the probability density of observing $y_i$ given $x_i$ is a Gaussian centered on the prediction. **Maximum likelihood** picks the weights that make the observed data most probable. The log-likelihood of the whole dataset is

$$
\log \prod_{i=1}^{n} p(y_i \mid x_i; w)
= -\frac{1}{2\sigma^2} \sum_{i=1}^{n} (y_i - w^\top x_i)^2 + \text{const}
$$

Maximizing this over $w$ is exactly minimizing the sum of squares. So least squares is not arbitrary: it is the maximum likelihood estimate when noise is Gaussian. Swap in a different noise assumption and you get a different loss: Laplace noise gives absolute error, and a Bernoulli outcome gives logistic regression, later in this chapter. Add a Gaussian prior on $w$ and you get [ridge regression](./supervised-learning#l2-regularization-ridge).

### What the model assumes

Least squares will return weights for any data. Whether those weights mean anything depends on assumptions:

| Assumption | Plain meaning | If it fails |
|---|---|---|
| Linearity | The average of $y$ is a linear function of the features | Systematic error (bias). Add transformed features or use another model |
| Independent errors | One example's noise tells you nothing about another's | Standard errors are wrong. Common with time series and grouped data |
| Constant noise variance (homoscedasticity) | The noise is equally large everywhere | Weights are still unbiased, but standard errors are wrong |
| No perfect collinearity | No feature is an exact combination of others | $X^\top X$ is singular and the weights are not unique |
| Gaussian noise | Needed only for exact small-sample tests and intervals | Usually tolerable with enough data |

The first diagnostic is always a **residual plot**: residuals against predictions. It should look like a shapeless horizontal band. A curve means missed nonlinearity. A funnel means non-constant variance.

Under the first four assumptions, the **Gauss-Markov theorem** says least squares has the smallest variance among all estimators that are both linear in $y$ and unbiased. That sounds like the end of the story, but [ridge and lasso](./supervised-learning#regularization) deliberately accept a little bias to get a larger drop in variance, and often predict better.

### How sure are we about each weight?

A fitted weight is an estimate from a noisy sample, and it comes with uncertainty. With noise variance $\sigma^2$, the covariance matrix of the least squares weights is

$$
\operatorname{Cov}(\hat{w}) = \sigma^2 (X^\top X)^{-1}
$$

Estimate $\sigma^2$ from the residuals as $\hat\sigma^2 = \frac{1}{n - p}\sum r_i^2$, where $p$ is the number of weights. The square roots of the diagonal are the **standard errors**. A weight divided by its standard error is its **t-statistic**: how many standard errors it is away from 0. Values beyond about 2 in absolute value are the usual evidence that the feature has a real linear relationship with the target, given the other features.

```python
p = X.shape[1]
sigma2_hat = residual @ residual / (n - p)
std_err = np.sqrt(np.diag(sigma2_hat * np.linalg.inv(X.T @ X)))
t_stats = w_normal / std_err

assert abs(np.sqrt(sigma2_hat) - 20) < 1            # recovers the true noise level of 20
assert np.allclose(std_err, [4.81, 0.023, 0.123], atol=0.01)
assert np.all(np.abs(t_stats) > 10)                 # all three weights are far from 0
```

### Reading coefficients, and three ways to be fooled

"$w_j$ is the change in the prediction per unit of feature $j$, holding the other features fixed." The last clause carries the weight, and it causes three classic confusions.

**1. Correlated features make individual weights unstable.** If two features move together, the data cannot tell which one deserves the credit. The *sum* of their effects is pinned down well, but the split between them is not. Below, both features truly have weight 1. When they are 99% correlated, each estimated weight swings about seven times more from sample to sample, while their sum is as stable as ever.

```python
def coef_spread(corr, trials=300, n=50, seed=7):
    rng = np.random.default_rng(seed)
    fits = []
    for _ in range(trials):
        x1 = rng.normal(size=n)
        x2 = corr * x1 + np.sqrt(1 - corr ** 2) * rng.normal(size=n)
        y = x1 + x2 + rng.normal(size=n)
        fits.append(np.linalg.lstsq(np.column_stack([x1, x2]), y, rcond=None)[0])
    fits = np.array(fits)
    return fits[:, 0].std(), fits.sum(axis=1).std()


single_indep, sum_indep = coef_spread(0.0)
single_corr, sum_corr = coef_spread(0.99)
assert single_corr > 5 * single_indep       # individual weights: far noisier
assert sum_corr < 1.5 * sum_indep           # their sum: just as stable
```

The variance of a weight is multiplied by $1 / (1 - R_j^2)$, the **variance inflation factor**, where $R_j^2$ measures how well feature $j$ is predicted by the other features. This is **multicollinearity**. It hurts interpretation much more than prediction. Symptoms: huge weights with opposite signs, signs that flip when you add a feature, large standard errors on features that are obviously relevant. Remedies: drop or combine features, or use ridge.

**2. Leaving out a variable changes the others.** Suppose wages depend on schooling (true weight 1) and ability (true weight 2), and able people get more schooling. If you regress wages on schooling alone, schooling absorbs credit for ability:

```python
rng = np.random.default_rng(6)
m = 5000
ability = rng.normal(size=m)
school = 0.8 * ability + rng.normal(size=m)
wage = 1.0 * school + 2.0 * ability + rng.normal(size=m)
ones = np.ones(m)


def ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


w_long = ols(np.column_stack([ones, school, ability]), wage)     # both features
w_short = ols(np.column_stack([ones, school]), wage)             # ability left out
assert abs(w_long[1] - 1.0) < 0.05        # correct effect of schooling
assert abs(w_short[1] - 1.97) < 0.05      # nearly double: schooling is taking credit for ability

# The size of the distortion is exact: (weight of the omitted variable) x (slope of omitted on included).
slope_ability_on_school = ols(np.column_stack([ones, school]), ability)[1]
assert np.isclose(w_short[1], w_long[1] + w_long[2] * slope_ability_on_school)
```

This is **omitted variable bias**. It is the reason a regression weight is not a causal effect unless every common cause of the feature and the outcome is in the model, or the feature was assigned at random as in an experiment. See [Statistics](../math/statistics) for experiments.

"Holding the others fixed" also has a mechanical meaning. The weight on schooling in the two-feature model equals what you get by first removing from schooling everything ability can predict, then regressing wages on what is left:

```python
school_resid = school - np.column_stack([ones, ability]) @ ols(np.column_stack([ones, ability]), school)
assert np.isclose(school_resid @ wage / (school_resid @ school_resid), w_long[1])
```

Each weight in a multiple regression measures the effect of the part of its feature that the other features cannot explain. With correlated features that leftover part is small, which is exactly why the weights get noisy.

**3. Regressing y on x is not the inverse of regressing x on y.** With one feature, the slope is $\operatorname{Cov}(x, y) / \operatorname{Var}(x)$. Swapping roles gives $\operatorname{Cov}(x, y) / \operatorname{Var}(y)$. Their product is the squared correlation $r^2$, not 1, so the two lines differ unless the fit is perfect. Each one minimizes errors in a different direction (vertical versus horizontal).

```python
rng = np.random.default_rng(5)
a = rng.normal(size=500)
b = 0.6 * a + rng.normal(0, 0.8, 500)


def slope(x, y):
    return np.cov(x, y, bias=True)[0, 1] / np.var(x)


r = np.corrcoef(a, b)[0, 1]
assert np.isclose(slope(a, b) * slope(b, a), r ** 2)
assert slope(b, a) < 1 / slope(a, b)       # not the algebraic inverse
```

In simple regression $R^2$ equals $r^2$, the squared correlation between feature and target.

## Logistic regression

### From a number to a probability

Now the target is a class, 0 or 1. Fitting a line directly to 0/1 labels has two problems: the predictions escape the range $[0, 1]$ so they cannot be probabilities, and squared error punishes a confidently correct prediction (say 3 when the label is 1) as if it were a mistake.

Logistic regression keeps the linear score $z = w^\top x$ and passes it through the **sigmoid** (logistic) function to squash it into $(0, 1)$:

$$
p = P(y = 1 \mid x) = \sigma(z) = \frac{1}{1 + e^{-z}}
$$

<figure>
<svg viewBox="0 0 440 215" width="440" role="img" aria-label="The sigmoid function: an S-shaped curve rising from 0 on the left through 0.5 at z equals 0 to 1 on the right">
  <g fill="none" stroke="currentColor" stroke-width="1">
    <path d="M40 180 L400 180"/>
    <path d="M220 20 L220 180"/>
    <path d="M40 30 L400 30" stroke-dasharray="3 4"/>
    <path d="M215 105 L225 105"/>
    <polyline stroke-width="2.5" points="40,179.6 100,177.3 130,172.9 160,162.1 175,152.7 190,139.7 205,123.3 220,105 235,86.7 250,70.3 265,57.3 280,47.9 310,37.1 340,32.7 400,30.4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="220" y="196" text-anchor="middle">0</text>
    <text x="100" y="196" text-anchor="middle">−4</text>
    <text x="340" y="196" text-anchor="middle">4</text>
    <text x="405" y="184">z</text>
    <text x="34" y="34" text-anchor="end">1</text>
    <text x="210" y="109" text-anchor="end">0.5</text>
    <text x="34" y="184" text-anchor="end">0</text>
    <text x="300" y="92">σ(z) = 1 / (1 + e^(−z))</text>
  </g>
</svg>
<figcaption>The sigmoid turns any score into a probability. Score 0 means 50%. Large positive scores approach 1, large negative scores approach 0.</figcaption>
</figure>

Three facts about the sigmoid that get used constantly:

$$
\sigma(-z) = 1 - \sigma(z), \qquad
\sigma'(z) = \sigma(z)\,(1 - \sigma(z)), \qquad
\log\frac{p}{1 - p} = z
$$

The third one says what the model is really assuming. $p / (1 - p)$ is the **odds** (a probability of 0.75 is odds of 3 to 1), and its logarithm is the **log-odds** or **logit**. Logistic regression is a *linear model for the log-odds*. Despite the name, it is a classification method. The "regression" refers to this linear fit.

**The decision boundary is linear.** Predicting class 1 when $p \ge 0.5$ is the same as predicting class 1 when $w^\top x \ge 0$, and the set where $w^\top x = 0$ is a line (in 2D) or a flat hyperplane. The sigmoid only decides how confident the model is as you move away from that boundary.

### The loss: cross-entropy from maximum likelihood

Follow the same recipe as for linear regression: write down the probability of the data and maximize it. A label that is 1 with probability $p_i$ is a Bernoulli variable, and both cases can be written in one expression:

$$
P(y_i \mid x_i) = p_i^{\,y_i} (1 - p_i)^{\,1 - y_i}
$$

Take the log of the product over all examples and flip the sign to get something to minimize. The result is the **log loss**, also called **binary cross-entropy**:

$$
J(w) = -\frac{1}{n}\sum_{i=1}^{n} \big[\, y_i \log p_i + (1 - y_i)\log(1 - p_i) \,\big],
\qquad p_i = \sigma(w^\top x_i)
$$

For each example only one of the two terms is active. If $y_i = 1$ the cost is $-\log p_i$: zero if the model said 1, growing without bound as the model's probability for the truth goes to 0. This is the same log loss used as a [metric](./evaluation-metrics#log-loss-are-the-probabilities-any-good).

### The gradient, derived

This derivation is short and shows up again in every neural network, so it is worth doing once by hand. Take one example and drop the index. With $z = w^\top x$ and $p = \sigma(z)$, the loss is

$$
\ell = -\,y \log p - (1 - y)\log(1 - p)
$$

Apply the chain rule through $p$ and then $z$:

$$
\begin{aligned}
\frac{\partial \ell}{\partial p} &= -\frac{y}{p} + \frac{1 - y}{1 - p} = \frac{p - y}{p\,(1 - p)} \\[4pt]
\frac{\partial p}{\partial z} &= p\,(1 - p) \\[4pt]
\frac{\partial \ell}{\partial z} &= \frac{p - y}{p\,(1 - p)} \cdot p\,(1 - p) = p - y \\[4pt]
\frac{\partial \ell}{\partial w} &= (p - y)\,x
\end{aligned}
$$

The awkward $p(1-p)$ factors cancel, leaving **prediction minus label, times the input**. Averaged over the data:

$$
\nabla_w J = \frac{1}{n} X^\top (p - y)
$$

Compare with linear regression's gradient, $\frac{1}{n}X^\top(\hat{y} - y)$ up to a constant. It is the same form. That is not a coincidence: both models belong to a family (generalized linear models) where pairing the natural output function with the maximum likelihood loss always gives "error times input".

Two consequences:

- There is **no closed-form solution**, because $p$ depends on $w$ through the sigmoid. Use gradient descent or Newton's method.
- The loss is **convex** in $w$, so there are no bad local minima. Gradient descent with a reasonable learning rate finds the global optimum.

**Why not squared error with the sigmoid?** Its gradient with respect to $z$ is $(p - y)\,p\,(1 - p)$, with no cancellation. When the model is confidently wrong, $p(1-p)$ is near 0 and the gradient vanishes exactly when a large correction is needed. That loss is also not convex in $w$. Cross-entropy gives a large gradient for large mistakes.

### Logistic regression in NumPy

The data: whether a student passes, from hours studied and hours slept. Labels are sampled from a true logistic model with weights $-6$, $0.9$ and $0.4$.

```python
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def log_loss(w, X, y):
    p = np.clip(sigmoid(X @ w), 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def log_loss_grad(w, X, y):
    return X.T @ (sigmoid(X @ w) - y) / len(y)        # (1/n) X^T (p - y)


def fit_logistic(X, y, lr, steps, lam=0.0):
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        grad = log_loss_grad(w, X, y)
        grad[1:] += lam * w[1:]                       # L2 penalty, intercept excluded
        w -= lr * grad
    return w


rng = np.random.default_rng(1)
n_students = 400
hours = rng.uniform(0, 10, n_students)
sleep = rng.uniform(4, 9, n_students)
passed = (rng.uniform(size=n_students) < sigmoid(-6 + 0.9 * hours + 0.4 * sleep)).astype(float)
X_cls = np.column_stack([np.ones(n_students), hours, sleep])

w_fit = fit_logistic(X_cls, passed, lr=0.05, steps=40000)
assert np.allclose(w_fit, [-5.19, 0.82, 0.27], atol=0.01)       # near the true -6, 0.9, 0.4

assert abs(log_loss(np.zeros(3), X_cls, passed) - np.log(2)) < 1e-12   # all-zero weights: p = 0.5 everywhere
assert log_loss(w_fit, X_cls, passed) < 0.39                           # training brought it down from 0.693
accuracy = np.mean((sigmoid(X_cls @ w_fit) >= 0.5) == passed)
assert accuracy > 0.8
```

Always verify a hand-derived gradient numerically before trusting it. Nudge each weight up and down by a tiny amount and compare the slope with the formula:

```python
def numeric_grad(f, w, eps=1e-6):
    grad = np.zeros_like(w)
    for i in range(len(w)):
        step = np.zeros_like(w)
        step[i] = eps
        grad[i] = (f(w + step) - f(w - step)) / (2 * eps)
    return grad


def test_logistic_gradient_matches_numeric_gradient():
    w0 = np.array([0.1, -0.2, 0.3])
    numeric = numeric_grad(lambda v: log_loss(v, X_cls, passed), w0)
    assert np.allclose(numeric, log_loss_grad(w0, X_cls, passed), atol=1e-7)
```

The same check, applied to a whole network, is the [gradient check for neural networks](../deep-learning/training-and-debugging#gradient-checking).

### Reading the coefficients: odds ratios

Because the model is linear in the log-odds, increasing feature $j$ by one unit adds $w_j$ to the log-odds, which **multiplies the odds by $e^{w_j}$**. The fitted weight for hours studied is about 0.82, and $e^{0.82} \approx 2.27$: each extra hour of study multiplies the odds of passing by about 2.3, holding sleep fixed.

```python
assert abs(np.exp(w_fit[1]) - 2.27) < 0.01
```

Note what this does *not* say. The change in *probability* is not constant: one more hour moves a student from 50% to about 69%, but from 95% to only about 98%. All the cautions about correlated and omitted features from linear regression apply here too.

### Perfectly separable data

If some line separates the classes perfectly, the likelihood can always be improved by scaling the weights up, which makes every prediction more confident. The loss approaches 0 but never reaches it, and the weights grow forever:

```python
x_sep = np.array([-2.0, -1.0, 1.0, 2.0])
y_sep = np.array([0.0, 0.0, 1.0, 1.0])
X_sep = np.column_stack([np.ones(4), x_sep])

w_1k = fit_logistic(X_sep, y_sep, lr=0.5, steps=1000)
w_100k = fit_logistic(X_sep, y_sep, lr=0.5, steps=100000)
assert w_100k[1] > w_1k[1] > 5                     # 5.5 after 1,000 steps, 10.1 after 100,000, still growing

w_l2 = fit_logistic(X_sep, y_sep, lr=0.5, steps=10000, lam=0.01)
assert abs(w_l2[1] - 2.90) < 0.01                  # with an L2 penalty it settles
```

This is one reason logistic regression is almost always fitted with [L2 regularization](./supervised-learning#regularization) (scikit-learn applies it by default). The penalty also handles correlated features, exactly as ridge does.

### More than two classes: softmax

For $K$ classes, compute one score per class, $z_k = w_k^\top x$, and turn the scores into probabilities with the **softmax** function:

$$
P(y = k \mid x) = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}
$$

Exponentiating makes every score positive, and dividing by the sum makes them add to 1. The loss is the cross-entropy, $-\log$ of the probability assigned to the correct class. Its gradient with respect to the scores is again **probabilities minus the one-hot label**, $p - y$. With $K = 2$, softmax reduces to the sigmoid applied to the difference of the two scores.

```python
def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)      # subtracting a constant changes nothing but avoids overflow
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


probs = softmax(np.array([[2.0, 1.0, 0.1]]))
assert np.allclose(probs, [[0.659, 0.242, 0.099]], atol=1e-3)
assert np.isclose(probs.sum(), 1.0)
assert np.all(np.isfinite(softmax(np.array([[1000.0, 1001.0, 1002.0]]))))   # stable for huge scores
assert np.isclose(softmax(np.array([[0.0, 3.0]]))[0, 1], sigmoid(3.0))      # two classes: sigmoid
```

Softmax with cross-entropy is the output layer of nearly every neural classifier. See [Neural networks and backpropagation](../deep-learning/backpropagation).

## Linear versus logistic regression

| | Linear regression | Logistic regression |
|---|---|---|
| Target | A number | A class (probability of class 1) |
| Model | $\hat{y} = w^\top x$ | $p = \sigma(w^\top x)$ |
| Assumed distribution of $y$ given $x$ | Gaussian | Bernoulli |
| Loss | Squared error | Cross-entropy (log loss) |
| Gradient | $X^\top(\hat{y} - y)$ | $X^\top(p - y)$ |
| Closed form | Yes | No |
| Convex | Yes | Yes |
| A weight means | Change in $y$ per unit of the feature | Change in log-odds per unit of the feature |

## Limits of linear models

- They cannot represent **interactions or curves** unless you build those features by hand. If the effect of a discount depends on the customer's age, a linear model needs an explicit discount × age feature.
- A linear decision boundary cannot solve problems like XOR, where the classes are not separable by a line. This limitation is what motivates [kernels](./svm-and-knn#kernels), [trees](./trees-and-ensembles) and [hidden layers](../deep-learning/backpropagation).
- Least squares is **sensitive to outliers**, because squaring makes one huge residual dominate.
- They need the features on reasonable scales for gradient descent and for regularization to behave.

## Common traps

- **"Logistic regression is a regression algorithm."** It is a classifier. It regresses the log-odds.
- **"Linear regression can only fit straight lines."** It is linear in the weights. With polynomial or other transformed features it fits curves.
- **"A large weight means an important feature."** Weight size depends on the feature's units. Compare weights only after standardizing, and even then correlated features share credit unpredictably.
- **"A regression coefficient is a causal effect."** Only if nothing that affects both the feature and the outcome was left out.
- **"The features must be normally distributed."** No assumption is made about the distribution of features. The Gaussian assumption is about the noise, and matters mainly for small-sample inference.
- **"Logistic regression outputs calibrated probabilities no matter what."** They are well calibrated when the model is roughly correct and not heavily regularized. Always check.
- **"Gradient descent can get stuck in a local minimum here."** Both losses are convex. The only minimum is the global one.
- **"High R² means the model is right."** A model can have high $R^2$ and a clearly curved residual plot.

## Explain it simply

**Linear regression.** You want to guess a house's price from its size. Plot past sales as dots and lay a ruler across them so the dots are as close to the ruler as possible, measuring closeness by the squared vertical gaps. The ruler's tilt says how many dollars each extra square meter adds. With more features it is the same idea with a flat sheet instead of a ruler. It is like a recipe: so many dollars per square meter, minus so many per year of age, plus a base amount.

**Logistic regression.** Now the question is yes or no: will this student pass? You still add up points, so many per hour studied and so many per hour slept, but the total is a score, not an answer. A dial converts the score to a chance: zero points means 50/50, a big positive total means almost certain, a big negative total means almost no chance. Training adjusts the points per feature so that students who passed get high chances and students who failed get low ones, with an especially heavy fine for being confident and wrong.

**How both learn.** Make a guess. Look at how wrong it was. Nudge each weight in proportion to the error and to how much that feature contributed. Repeat. "Error times input" is the entire update, and it is the same update a neural network uses on its last layer.

## Practice questions

1. Derive the normal equations for least squares. What does the solution mean geometrically?
2. When would you use gradient descent for linear regression even though a closed form exists?
3. Why is feature scaling important for gradient descent but irrelevant for the normal equations?
4. Show that least squares is the maximum likelihood estimate under Gaussian noise.
5. Derive the gradient of the logistic loss with respect to the weights.
6. Why does logistic regression use cross-entropy and not squared error?
7. What does a logistic regression weight of 0.7 mean?
8. What happens to logistic regression's weights when the classes are perfectly separable, and how do you fix it?
9. Two features in your linear regression are 99% correlated. What happens to the weights, the predictions and your interpretation?
10. You regress $y$ on $x$ and get slope 0.5. Someone claims regressing $x$ on $y$ must give slope 2. Are they right?
11. List the main assumptions of linear regression and say which ones matter for prediction and which for inference.

::: details Answers
1. Minimize $\lVert y - Xw\rVert^2$. The gradient is $-2X^\top(y - Xw)$. Setting it to 0 gives $X^\top X w = X^\top y$, so $w = (X^\top X)^{-1}X^\top y$. Geometrically, $Xw$ is the orthogonal projection of $y$ onto the column space of $X$, and the residual is perpendicular to every feature column.
2. When the number of features is very large (the closed form costs $O(d^3)$ and needs the $d \times d$ matrix in memory), when the data does not fit in memory and must be processed in batches, or when data arrives as a stream.
3. Gradient descent's speed depends on the shape of the loss surface. Features on very different scales create a narrow valley that forces a tiny learning rate. The normal equations solve the system exactly whatever its shape (up to numerical precision).
4. With $y_i = w^\top x_i + \varepsilon_i$ and Gaussian noise, the log-likelihood is $-\frac{1}{2\sigma^2}\sum(y_i - w^\top x_i)^2$ plus a constant. Maximizing it over $w$ is minimizing the sum of squared errors.
5. For one example with $p = \sigma(w^\top x)$: $\partial \ell/\partial p = (p - y)/(p(1-p))$ and $\partial p/\partial z = p(1-p)$, so $\partial \ell/\partial z = p - y$ and $\partial \ell/\partial w = (p - y)x$. Over the dataset, $\frac{1}{n}X^\top(p - y)$.
6. Cross-entropy is the maximum likelihood loss for Bernoulli labels, it is convex in the weights, and its gradient $p - y$ stays large when the model is confidently wrong. Squared error through a sigmoid is non-convex and its gradient vanishes for confident wrong predictions because of the extra $p(1-p)$ factor.
7. A one-unit increase in that feature adds 0.7 to the log-odds, which multiplies the odds of the positive class by $e^{0.7} \approx 2$, holding other features fixed. The change in probability depends on where you start.
8. The weights grow without bound, because scaling them up keeps increasing the likelihood. Add L2 (or L1) regularization, or stop early.
9. The individual weights become unstable, with large standard errors and possibly opposite signs, because the data cannot separate the two effects. Predictions on data with the same correlation structure are still fine, since the combined effect is well determined. Interpretation of each weight alone is unreliable. Drop one, combine them, or use ridge.
10. No. The slopes are $\operatorname{Cov}/\operatorname{Var}(x)$ and $\operatorname{Cov}/\operatorname{Var}(y)$, and their product is $r^2 \le 1$. The second slope is 2 only if the correlation is perfect. Otherwise it is smaller than 2.
11. Linearity of the mean, independent errors, constant error variance, no perfect collinearity, and (for exact small-sample tests) Gaussian errors. For prediction, linearity matters most, since a wrong functional form means bias. Independence, constant variance and normality mainly affect standard errors, confidence intervals and tests.
:::

## Further reading

- [Stanford CS229 lecture notes](https://cs229.stanford.edu/main_notes.pdf), Part I: linear regression, the probabilistic interpretation, logistic regression and generalized linear models.
- [An Introduction to Statistical Learning](https://www.statlearning.com/), Chapters 3 and 4, free PDF. Good on interpretation, collinearity and diagnostics.
- [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/), Chapters 2 to 4, free PDF. Chapter 3 covers least squares geometry, Gauss-Markov and regression by successive orthogonalization.
- [Dive into Deep Learning, Chapter 3: Linear Neural Networks for Regression](https://d2l.ai/chapter_linear-regression/index.html) and [Chapter 4: for Classification](https://d2l.ai/chapter_linear-classification/index.html), which present these models as one-layer networks.
- [MIT OpenCourseWare 18.06 Linear Algebra, lecture on projections and least squares](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/), for the projection view.
- [scikit-learn user guide: Logistic regression](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), for the solvers and regularization options used in practice.
