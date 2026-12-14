---
title: "Optimization basics"
description: "Convexity, gradient descent and why it works, learning rate effects, conditioning, SGD and mini-batches, momentum, Adam, schedules and Newton's method."
---

# Optimization basics

**Optimization** means finding the input that minimizes (or maximizes) a function. Training a machine learning model is optimization of the loss, and the main tool is **gradient descent** with variants such as SGD, momentum and Adam.

## Where this fits

Almost every machine learning method has the same outline: write down a number that measures how wrong the model is (the **loss**), then search for the parameters that make that number as small as possible. The first half is modeling. The second half is **optimization**, and it is the subject of this chapter.

The [calculus chapter](./calculus) ended with the gradient: an arrow pointing in the direction in which a function increases fastest. Optimization is what you do with that arrow. The core algorithm, gradient descent, fits in one line. Understanding why it works, when it fails, and how each popular variant (momentum, Adam, learning-rate schedules) repairs a specific failure is what lets you debug training runs instead of guessing.

This chapter uses gradients, Hessians and Taylor approximations from calculus, and eigenvalues from [Linear algebra for ML](./linear-algebra). It sets up [Linear and logistic regression](../ml/linear-models) and the practical training material in [Optimizers, initialization, normalization and regularization](../deep-learning/training-techniques).

In interviews: "explain gradient descent", "what happens if the learning rate is too high?", "what is the difference between SGD and Adam?", "why does momentum help?", "is this loss convex and why does that matter?".

**Course map.** No single course in the UT Dallas sequence is devoted to this material. It is the shared background for CS 6375 (Machine Learning) and the deep learning special-topics course, and it applies the derivative tests from MATH 2413 in many dimensions.

## The problem

An optimization problem has an **objective function** $f$ and a variable $\boldsymbol{\theta}$ (the parameters), and asks for

$$
\boldsymbol{\theta}^{*} = \arg\min_{\boldsymbol{\theta}} f(\boldsymbol{\theta}).
$$

In ML, $f$ is the average loss over the training data, and $\boldsymbol{\theta}$ holds every weight in the model. (Maximizing something is the same as minimizing its negative, so it is enough to talk about minimization.)

Some vocabulary for the points you might end up at:

- A **global minimum** is a point where $f$ is as small as it gets anywhere.
- A **local minimum** is a point that is lowest in its own neighborhood, though something lower may exist elsewhere.
- A **critical point** (or stationary point) is anywhere the gradient is zero. Minima are critical points, but so are maxima and **saddle points**, which curve up in some directions and down in others, like a mountain pass.

For a few problems you can find the minimum with algebra: set the gradient to zero and solve. Least squares is the main example (the normal equations). For nearly everything else, including every neural network, there is no formula. You start somewhere and walk downhill.

## Convexity: when downhill is enough

Walking downhill finds **a** low point. Whether it finds **the** lowest point depends on the shape of the landscape. The friendliest shape is a convex one.

### Intuition

A function is **convex** if it is shaped like a bowl: it never curves downward. The test you can picture is the **chord test**: pick any two points on the graph and connect them with a straight line. If the function is convex, the graph between those points never rises above the line.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 520 190" width="520" role="img" aria-label="Left: a convex function where the chord between two points lies above the graph and there is one minimum. Right: a non-convex function with a chord that dips below the graph, a local minimum and a lower global minimum.">
  <g fill="none" stroke="currentColor">
    <path d="M25 30 Q120 250 225 40" stroke-width="1.8"/>
    <path d="M52 78 L204 73" stroke-width="1.1" stroke-dasharray="5 4"/>
    <path d="M285 35 C310 190, 345 175, 365 105 S 420 20, 440 120 S 480 170, 500 40" stroke-width="1.8"/>
    <path d="M300 97 L462 147" stroke-width="1.1" stroke-dasharray="5 4"/>
  </g>
  <g fill="currentColor">
    <circle cx="52" cy="78" r="3"/><circle cx="204" cy="73" r="3"/>
    <circle cx="300" cy="97" r="3"/><circle cx="462" cy="147" r="3"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="125" y="66">chord stays above the curve</text>
    <text x="125" y="160">one minimum</text>
    <text x="125" y="182" font-size="13">convex</text>
    <text x="330" y="172">local min</text>
    <text x="458" y="172">global min</text>
    <text x="398" y="182" font-size="13">not convex</text>
    <text x="398" y="60">curve pokes above the chord</text>
  </g>
</svg>
</div>
<figcaption>The chord test. On a convex function, every chord lies on or above the graph, and the only valley is the global one. A non-convex function can have several valleys, and where you end up depends on where you start.</figcaption>
</figure>

### Definition

$f$ is convex if for all points $\mathbf{x}, \mathbf{y}$ and every $t \in [0, 1]$:

$$
f\big(t\,\mathbf{x} + (1 - t)\,\mathbf{y}\big) \;\le\; t\,f(\mathbf{x}) + (1 - t)\,f(\mathbf{y})
$$

The left side is the function evaluated at a point on the segment between $\mathbf{x}$ and $\mathbf{y}$. The right side is the height of the chord above that point. So this is the chord test in symbols.

For functions with second derivatives there is an easier check:

- One variable: $f$ is convex exactly when $f''(x) \ge 0$ everywhere.
- Many variables: $f$ is convex exactly when its Hessian is **positive semidefinite** everywhere (all eigenvalues $\ge 0$, so it curves upward or stays flat in every direction).

| Convex | Not convex |
|---|---|
| $x^2$, $\;\lvert x \rvert$, $\;e^x$, $\;-\log x$ | $x^3$, $\;\sin x$, $\;x^4 - x^2$ |
| any norm $\lVert \mathbf{x} \rVert$; $\;\lVert A\mathbf{x} - \mathbf{b} \rVert^2$ | $-x^2$ (concave: an upside-down bowl) |
| a sum of convex functions; a maximum of convex functions | a product of convex functions (in general) |

### Why it matters

> **For a convex function, every local minimum is a global minimum.**

**Why.** Suppose $\mathbf{x}$ is a local minimum but some other point $\mathbf{y}$ is strictly lower. Walk from $\mathbf{x}$ a tiny way along the segment toward $\mathbf{y}$. By the chord inequality, the function there is at most a weighted average of $f(\mathbf{x})$ and the smaller value $f(\mathbf{y})$, which is strictly less than $f(\mathbf{x})$. So there are lower points arbitrarily close to $\mathbf{x}$, which contradicts $\mathbf{x}$ being a local minimum.

So on a convex problem, "the gradient is zero" means "done", and gradient descent with a sensible step size cannot get trapped. If the function is **strictly** convex (the chord lies strictly above the graph), the minimum is also unique.

Which ML problems are convex?

| Convex in the parameters | Not convex |
|---|---|
| linear regression (squared error) | neural networks with hidden layers |
| logistic regression (cross-entropy) | k-means clustering |
| support vector machines | [matrix factorization](../ml/recommender-systems#matrix-factorization) |
| any of these plus an L1 or L2 penalty | Gaussian mixture models |

Neural network losses are not convex. One quick way to see it: swapping two hidden units and their weights gives a different parameter vector with exactly the same loss, so there are many equally good minima with ridges between them. The theory in this chapter still guides practice, because near a minimum a smooth function looks like a convex quadratic bowl, and that local picture explains how the learning rate, momentum and conditioning behave.

A related fact that the [information theory chapter](./information-theory) relies on is **Jensen's inequality**: for a convex $f$ and a random variable $X$, $f(E[X]) \le E[f(X)]$. It is the chord inequality extended from two points to a whole distribution.

```python
import numpy as np


def chord_test(f, xs, ts=np.linspace(0, 1, 11)):
    """True if f passes the chord inequality for every pair of sample points."""
    return all(
        f(t * x + (1 - t) * y) <= t * f(x) + (1 - t) * f(y) + 1e-12
        for x in xs for y in xs for t in ts
    )


samples = np.linspace(-3, 3, 25)
assert chord_test(lambda x: x ** 2, samples)
assert chord_test(abs, samples)
assert chord_test(np.exp, samples)
assert not chord_test(lambda x: x ** 3, samples)
assert not chord_test(np.sin, samples)
assert not chord_test(lambda x: x ** 4 - x ** 2, samples)       # two valleys

# Least squares is convex: its Hessian 2 A^T A is positive semidefinite for any A.
rng = np.random.default_rng(0)
A = rng.normal(size=(8, 3))
assert (np.linalg.eigvalsh(2 * A.T @ A) >= -1e-12).all()
```

## Gradient descent

### Intuition

You are on a hillside in thick fog and want to reach the valley. You cannot see far, but you can feel which way the ground slopes under your feet. So you take a step in the steepest downhill direction, feel the slope again, and repeat. That is the whole algorithm.

### The update rule

The gradient $\nabla f(\boldsymbol{\theta})$ points in the direction of steepest ascent, so its negative is the direction of steepest descent. Starting from an initial guess $\boldsymbol{\theta}_0$, repeat:

$$
\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \, \nabla f(\boldsymbol{\theta}_t)
$$

The positive number $\eta$ (eta) is the **learning rate** or step size. It is the most important hyperparameter in ML.

Notice that the step is the learning rate times the **gradient**, not a fixed distance. Where the slope is steep, steps are long. As the minimum approaches and the slope flattens, steps shrink automatically.

### Why a small enough step always helps

The first-order Taylor approximation from the calculus chapter says that a small step $\mathbf{h}$ changes $f$ by about $\nabla f \cdot \mathbf{h}$. Plug in the gradient descent step $\mathbf{h} = -\eta \nabla f$:

$$
f(\boldsymbol{\theta} - \eta \nabla f) \;\approx\; f(\boldsymbol{\theta}) - \eta \, \nabla f \cdot \nabla f \;=\; f(\boldsymbol{\theta}) - \eta \, \lVert \nabla f \rVert^2
$$

The term subtracted is a squared length, which is never negative. So as long as the gradient is not zero and $\eta$ is small enough for the linear approximation to be trusted, **each step lowers the function**. The catch is "small enough": the approximation ignores curvature, and a step that is too long lands where the straight-line picture no longer holds.

### Worked example

Minimize $f(x) = (x - 3)^2$, whose minimum is clearly at $x = 3$. The derivative is $f'(x) = 2(x - 3)$. Start at $x_0 = 0$ with $\eta = 0.1$:

| Step | $x_t$ | $f'(x_t)$ | Update | Distance to 3 |
|---|---|---|---|---|
| 0 | 0 | $-6$ | $0 - 0.1 \cdot (-6) = 0.6$ | 3 |
| 1 | 0.6 | $-4.8$ | $0.6 + 0.48 = 1.08$ | 2.4 |
| 2 | 1.08 | $-3.84$ | $1.08 + 0.384 = 1.464$ | 1.92 |
| 3 | 1.464 | $-3.072$ | $1.464 + 0.3072 = 1.7712$ | 1.536 |

The distance to the minimum is multiplied by 0.8 at every step. That is no accident. Subtract 3 from both sides of the update:

$$
x_{t+1} - 3 = (x_t - 3) - \eta \cdot 2(x_t - 3) = (1 - 2\eta)(x_t - 3)
$$

With $\eta = 0.1$ the factor is $0.8$. After $t$ steps the error is $0.8^t$ times the starting error: it shrinks geometrically but never reaches exactly zero. This is called **linear convergence** (linear on a log scale).

```python
def gradient_descent_1d(grad, x0, lr, steps):
    xs = [x0]
    for _ in range(steps):
        xs.append(xs[-1] - lr * grad(xs[-1]))
    return xs


path = gradient_descent_1d(lambda x: 2 * (x - 3), x0=0.0, lr=0.1, steps=50)
assert np.allclose(path[:5], [0.0, 0.6, 1.08, 1.464, 1.7712])
assert np.allclose([3 - x for x in path[:5]], [3 * 0.8 ** t for t in range(5)])   # error shrinks by 0.8
assert abs(path[-1] - 3) < 1e-4
```

## The learning rate

The formula $x_{t+1} - 3 = (1 - 2\eta)(x_t - 3)$ contains the whole story of learning rates. Everything depends on the size of the multiplier $1 - 2\eta$.

| Learning rate $\eta$ | Multiplier $1 - 2\eta$ | Behavior |
|---|---|---|
| 0.01 | 0.98 | converges, but slowly: about 114 steps to cut the error by 10 |
| 0.1 | 0.8 | converges smoothly from one side |
| 0.5 | 0 | lands on the minimum in one step (possible only for a perfect parabola) |
| 0.9 | $-0.8$ | overshoots every step and bounces across the valley, but still converges |
| 1.0 | $-1$ | bounces between two points forever |
| 1.1 | $-1.2$ | each bounce is bigger than the last: **diverges** |

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 440 190" width="440" role="img" aria-label="Two parabolas. On the left, a small learning rate walks down one side in shrinking steps. On the right, a large learning rate jumps back and forth across the valley while slowly descending.">
  <g fill="none" stroke="currentColor">
    <polyline stroke-width="1.6" points="22,14.5 30,38.0 38,59.3 46,78.3 54,95.1 62,109.7 70,122.0 78,132.1 86,139.9 94,145.5 102,148.9 110,150.0 118,148.9 126,145.5 134,139.9 142,132.1 150,122.0 158,109.7 166,95.1 174,78.3 182,59.3 190,38.0 198,14.5"/>
    <path stroke-width="1" stroke-dasharray="4 3" d="M190 38.0 L174 78.3 L161 104.1 L151 120.6 L143 131.2 L136 138.0"/>
    <polyline stroke-width="1.6" points="242,14.5 250,38.0 258,59.3 266,78.3 274,95.1 282,109.7 290,122.0 298,132.1 306,139.9 314,145.5 322,148.9 330,150.0 338,148.9 346,145.5 354,139.9 362,132.1 370,122.0 378,109.7 386,95.1 394,78.3 402,59.3 410,38.0 418,14.5"/>
    <path stroke-width="1" stroke-dasharray="4 3" d="M410 38.0 L266 78.3 L381 104.1 L289 120.6 L363 131.2 L304 138.0"/>
  </g>
  <g fill="currentColor">
    <circle cx="190" cy="38.0" r="3"/><circle cx="174" cy="78.3" r="3"/><circle cx="161" cy="104.1" r="3"/><circle cx="151" cy="120.6" r="3"/><circle cx="143" cy="131.2" r="3"/><circle cx="136" cy="138.0" r="3"/>
    <circle cx="410" cy="38.0" r="3"/><circle cx="266" cy="78.3" r="3"/><circle cx="381" cy="104.1" r="3"/><circle cx="289" cy="120.6" r="3"/><circle cx="363" cy="131.2" r="3"/><circle cx="304" cy="138.0" r="3"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12.5" text-anchor="middle">
    <text x="110" y="178">η = 0.1: steady descent</text>
    <text x="330" y="178">η = 0.9: overshoots and oscillates</text>
  </g>
</svg>
</div>
<figcaption>Gradient descent on f(x) = x² from the same starting point with two learning rates. Both shrink the distance to the minimum by a factor of 0.8 per step, but the larger one does it by jumping to the other side each time. Slightly larger still and the jumps would grow.</figcaption>
</figure>

### The general rule: the limit is set by curvature

For a general quadratic $f(x) = \frac{L}{2} x^2$, the second derivative is $L$ (the **curvature**), the gradient is $Lx$, and the update is $x_{t+1} = (1 - \eta L)\, x_t$. The iteration converges exactly when $\lvert 1 - \eta L \rvert < 1$:

$$
0 < \eta < \frac{2}{L}
$$

**The sharper the curvature, the smaller the learning rate must be.** In a narrow valley the slope changes quickly, so the straight-line approximation is valid only over a short distance. The example above has $L = 2$, giving the limit $\eta < 1$ seen in the table.

What this looks like when training a real model:

| Symptom in the loss curve | Likely cause |
|---|---|
| loss becomes `nan` or shoots upward | learning rate far too high (divergence) |
| loss jumps around and does not settle | learning rate too high |
| loss decreases smoothly but very slowly | learning rate too low |
| loss drops quickly, then stalls at a high value | too high to settle into the valley; decay it |

```python
def error_multiplier_after(lr, steps=30):
    xs = gradient_descent_1d(lambda x: 2 * (x - 3), x0=0.0, lr=lr, steps=steps)
    return abs(xs[-1] - 3) / 3


assert error_multiplier_after(0.01) > 0.5               # slow: 0.98^30 is about 0.55
assert error_multiplier_after(0.1) < 0.002              # fine
assert error_multiplier_after(0.5) == 0.0               # one step
assert error_multiplier_after(0.9) < 0.002              # oscillates but converges
assert np.isclose(error_multiplier_after(1.0), 1.0)     # stuck bouncing
assert error_multiplier_after(1.1) > 200                # diverges: 1.2^30 is about 237

osc = gradient_descent_1d(lambda x: 2 * (x - 3), x0=0.0, lr=0.9, steps=4)
assert [x > 3 for x in osc] == [False, True, False, True, False]   # alternates sides of the minimum

assert np.log(0.1) / np.log(0.98) > 113                 # steps for lr = 0.01 to cut the error tenfold
```

This limit is the stability limit of Euler's method applied to gradient flow; see [Numerical methods](./numerical-methods#gradient-descent-is-euler-s-method).

## Many dimensions: conditioning and the zigzag

With one parameter, you choose the learning rate to suit the one curvature. With many parameters, different directions have different curvatures, and **one learning rate has to serve them all**. This is the central difficulty of gradient-based optimization.

Take the two-dimensional bowl

$$
f(x, y) = \tfrac12 \big(\lambda_1 x^2 + \lambda_2 y^2\big), \qquad \nabla f = (\lambda_1 x, \; \lambda_2 y).
$$

Gradient descent acts on each coordinate separately:

$$
x_{t+1} = (1 - \eta\lambda_1)\, x_t, \qquad y_{t+1} = (1 - \eta\lambda_2)\, y_t.
$$

Say $\lambda_1 = 1$ (a gentle slope along $x$) and $\lambda_2 = 25$ (a steep wall along $y$). Stability in the steep direction requires $\eta < 2/25 = 0.08$. But with $\eta$ that small, the gentle direction shrinks by a factor of only $1 - 0.08 = 0.92$ per step. The steep direction forces small steps, and the gentle direction then takes forever. Meanwhile, with $\eta$ near the limit, the steep coordinate overshoots and flips sign every step. The path **zigzags** across the valley while creeping along its floor.

For a general function, the role of $\lambda_1$ and $\lambda_2$ is played by the eigenvalues of the Hessian, and the eigenvectors are the directions. The ratio

$$
\kappa = \frac{\lambda_{\max}}{\lambda_{\min}}
$$

is the **condition number**. The number of steps gradient descent needs grows in proportion to $\kappa$. A round bowl ($\kappa = 1$) is solved almost immediately. A long narrow ravine ($\kappa$ in the thousands) is painfully slow.

This explains several standard practices that otherwise look like folklore:

- **Feature scaling.** If one input is measured in thousands and another in thousandths, the loss surface is a ravine. Standardizing features makes it rounder.
- **Normalization layers** and careful **initialization** in deep networks improve conditioning.
- **Momentum** damps the zigzag.
- **Adaptive methods** such as Adam give each parameter its own effective learning rate.

The rest of the chapter covers the last two.

```python
def descend_quadratic(curvatures, lr, steps, momentum=0.0, start=(10.0, 1.0)):
    """Gradient descent (optionally with momentum) on f = 0.5 * sum(curvatures * theta^2)."""
    theta = np.array(start)
    velocity = np.zeros_like(theta)
    losses = []
    for _ in range(steps):
        grad = curvatures * theta
        velocity = momentum * velocity + grad
        theta = theta - lr * velocity
        losses.append(0.5 * np.sum(curvatures * theta ** 2))
    return np.array(losses)


def steps_until(losses, tolerance=1e-6):
    return int(np.argmax(losses < tolerance)) + 1


ravine = np.array([1.0, 25.0])                         # condition number 25
round_bowl = np.array([1.0, 1.0])                      # condition number 1

assert descend_quadratic(ravine, lr=0.081, steps=200)[-1] > 1e3      # just past 2 / 25: diverges
assert steps_until(descend_quadratic(ravine, lr=0.07, steps=500)) == 123
assert steps_until(descend_quadratic(round_bowl, lr=0.9, steps=500)) < 10   # well conditioned: fast
```

What the condition number does to the accuracy of a linear solve is in [Linear algebra for ML](./linear-algebra#the-condition-number-when-no-algorithm-can-save-you).

## Stochastic and mini-batch gradient descent

The training loss is an average over all $N$ examples:

$$
f(\boldsymbol{\theta}) = \frac{1}{N} \sum_{i=1}^{N} \ell_i(\boldsymbol{\theta}),
\qquad
\nabla f(\boldsymbol{\theta}) = \frac{1}{N} \sum_{i=1}^{N} \nabla \ell_i(\boldsymbol{\theta}).
$$

Computing the exact gradient means a pass over the whole dataset for a single step. With millions of examples that is wasteful: you do not need the exact downhill direction to make progress, only a reasonable estimate of it.

**Stochastic gradient descent (SGD)** estimates the gradient from a random subset $B$ of the data, a **mini-batch**:

$$
\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \cdot \frac{1}{\lvert B \rvert} \sum_{i \in B} \nabla \ell_i(\boldsymbol{\theta}_t)
$$

| Variant | Examples per step | Gradient | Cost per step |
|---|---|---|---|
| Batch (full) gradient descent | all $N$ | exact | high |
| Stochastic gradient descent | 1 | very noisy | tiny |
| Mini-batch SGD | typically 32 to a few thousand | moderately noisy | low; uses GPU parallelism |

In current usage, "SGD" almost always means the mini-batch version. One pass through the whole dataset is an **epoch**.

**Why it works.** A mini-batch gradient is a sample mean, so the tools from the [probability](./probability) and [statistics](./statistics) chapters apply directly. It is an **unbiased** estimate of the full gradient: on average it points the right way. Its noise has standard deviation proportional to $1/\sqrt{\lvert B \rvert}$. That square root is the reason small batches are efficient: using 100 times more examples per step makes the gradient only 10 times more accurate, while 100 small steps would have made far more progress.

**The noise is not only a cost.** It lets the iterate shake loose from saddle points and narrow, sharp minima, and in practice it often leads to solutions that generalize better. The price is that SGD with a constant learning rate never fully settles: it rattles around the minimum in a region whose size grows with $\eta$. The usual fix is to **decay the learning rate** over time (see schedules below).

Batch size and learning rate interact. A larger batch gives a cleaner gradient, which supports a larger learning rate. A common heuristic is to scale them together.

```python
rng = np.random.default_rng(1)
N = 2000
features = rng.normal(size=(N, 3))
true_w = np.array([2.0, -1.0, 0.5])
targets = features @ true_w + 0.1 * rng.normal(size=N)


def mse_gradient(w, X, y):
    return 2 * X.T @ (X @ w - y) / len(y)


w_closed_form = np.linalg.solve(features.T @ features, features.T @ targets)   # normal equations

# Full-batch gradient descent reaches the closed-form answer.
w = np.zeros(3)
for _ in range(300):
    w -= 0.1 * mse_gradient(w, features, targets)
assert np.allclose(w, w_closed_form, atol=1e-6)

# Mini-batch SGD gets close using only 32 examples per step.
w = np.zeros(3)
for step in range(1500):
    batch = rng.integers(0, N, size=32)
    w -= 0.05 * mse_gradient(w, features[batch], targets[batch])
assert np.allclose(w, w_closed_form, atol=0.05)

# A mini-batch gradient is an unbiased but noisy estimate, with noise shrinking like 1 / sqrt(batch size).
w0 = np.zeros(3)
full = mse_gradient(w0, features, targets)


def batch_gradients(size, repeats=2000):
    idx = rng.integers(0, N, size=(repeats, size))
    return np.array([mse_gradient(w0, features[i], targets[i]) for i in idx])


small, large = batch_gradients(16), batch_gradients(256)
assert np.allclose(small.mean(axis=0), full, atol=0.15)                  # unbiased on average
noise_ratio = small.std(axis=0).mean() / large.std(axis=0).mean()
assert 3.3 < noise_ratio < 4.8                                           # sqrt(256 / 16) = 4
```

## Momentum

**The problem it solves:** the zigzag. In a ravine, successive gradients across the valley point in opposite directions and mostly cancel, while the small components along the valley floor all point the same way.

**The idea:** do not step along the current gradient alone. Keep a running sum of past gradients, the **velocity**, and step along that. Components that flip sign cancel out in the sum. Components that persist build up.

$$
\begin{aligned}
\mathbf{v}_{t+1} &= \beta \, \mathbf{v}_t + \nabla f(\boldsymbol{\theta}_t) \\
\boldsymbol{\theta}_{t+1} &= \boldsymbol{\theta}_t - \eta \, \mathbf{v}_{t+1}
\end{aligned}
$$

The **momentum coefficient** $\beta$ is typically 0.9. Setting $\beta = 0$ recovers plain gradient descent.

The physical picture is a heavy ball rolling downhill. It does not change direction instantly with every bump. It accumulates speed along consistent slopes and coasts through small dips and flat stretches.

How much does it speed things up? If the gradient stayed constant at $\mathbf{g}$, the velocity would build up to $\mathbf{g}\,(1 + \beta + \beta^2 + \cdots) = \dfrac{\mathbf{g}}{1 - \beta}$. With $\beta = 0.9$, steps along a consistent direction become up to 10 times longer, while oscillating directions are damped. In theory, momentum improves the dependence on the condition number from $\kappa$ to roughly $\sqrt{\kappa}$.

**Nesterov momentum** is a small refinement: evaluate the gradient at the point the velocity is about to carry you to, not at the current point. It corrects course slightly earlier.

```python
plain = steps_until(descend_quadratic(ravine, lr=0.07, steps=500))
with_momentum = steps_until(descend_quadratic(ravine, lr=0.07, steps=500, momentum=0.5))
assert (plain, with_momentum) == (123, 48)       # same learning rate, less than half the steps
```

## Adaptive learning rates: AdaGrad, RMSProp, Adam

**The problem they solve:** one learning rate for all parameters. Some parameters see large gradients and need small steps. Others see tiny or rare gradients (think of the embedding of a rare word) and need large ones.

**The idea:** track the typical size of each parameter's gradient and divide that parameter's step by it. Each parameter gets its own effective learning rate. In the formulas below, squaring, square roots and division are applied element by element, and $\mathbf{g}_t$ is the current (mini-batch) gradient.

**AdaGrad** accumulates the sum of squared gradients:

$$
\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t^2,
\qquad
\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \frac{\eta}{\sqrt{\mathbf{s}_t} + \epsilon} \, \mathbf{g}_t
$$

Its weakness is that the sum only grows, so the effective learning rate decays toward zero and training can stall.

**RMSProp** replaces the sum with an exponential moving average, which forgets old gradients:

$$
\mathbf{s}_t = \rho \, \mathbf{s}_{t-1} + (1 - \rho) \, \mathbf{g}_t^2
$$

**Adam** (adaptive moment estimation) combines momentum with RMSProp. It keeps a moving average of the gradient (the first moment, $\mathbf{m}$) and of the squared gradient (the second moment, $\mathbf{v}$):

$$
\begin{aligned}
\mathbf{m}_t &= \beta_1 \, \mathbf{m}_{t-1} + (1 - \beta_1) \, \mathbf{g}_t \\
\mathbf{v}_t &= \beta_2 \, \mathbf{v}_{t-1} + (1 - \beta_2) \, \mathbf{g}_t^2 \\[4pt]
\hat{\mathbf{m}}_t &= \frac{\mathbf{m}_t}{1 - \beta_1^t}, \qquad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1 - \beta_2^t} \\[4pt]
\boldsymbol{\theta}_{t+1} &= \boldsymbol{\theta}_t - \eta \, \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}
\end{aligned}
$$

The defaults suggested in the original paper are $\beta_1 = 0.9$, $\beta_2 = 0.999$ and $\epsilon = 10^{-8}$, with $\eta = 0.001$.

Two details are worth understanding, because interviewers ask about them:

- **Bias correction.** $\mathbf{m}$ and $\mathbf{v}$ start at zero, so early on they underestimate the true averages. At $t = 1$, $\mathbf{m}_1 = (1 - \beta_1)\,\mathbf{g}_1$, only a tenth of the gradient. Dividing by $1 - \beta_1^t$ undoes this: $\hat{\mathbf{m}}_1 = \mathbf{g}_1$. The correction fades as $t$ grows.
- **Step size is roughly scale-free.** The update is a ratio: average gradient over root-mean-square gradient. If the gradient for a parameter is steady, that ratio is near $\pm 1$ whatever the gradient's magnitude, so each parameter moves by about $\eta$ per step. Multiplying the loss by 1000 barely changes Adam's trajectory, whereas it would multiply plain SGD's steps by 1000.

**AdamW** is Adam with weight decay applied directly to the weights instead of being added to the gradient (where the adaptive scaling would distort it). It is the default optimizer for training transformers.

| Optimizer | What it adds | Typical use |
|---|---|---|
| SGD | nothing | simple baselines, convex problems |
| SGD with momentum | velocity | vision models; often generalizes very well when tuned |
| RMSProp | per-parameter scaling | recurrent networks, some reinforcement learning |
| Adam, AdamW | velocity and per-parameter scaling | the default for transformers and most deep learning |

```python
def adam_minimize(grad_fn, theta0, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8, steps=1000):
    theta = np.array(theta0, dtype=float)
    m, v = np.zeros_like(theta), np.zeros_like(theta)
    history = [theta.copy()]
    for t in range(1, steps + 1):
        g = grad_fn(theta)
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g ** 2
        m_hat = m / (1 - beta1 ** t)                 # bias correction
        v_hat = v / (1 - beta2 ** t)
        theta = theta - lr * m_hat / (np.sqrt(v_hat) + eps)
        history.append(theta.copy())
    return np.array(history)


ravine_grad = lambda th: ravine * th

# The very first Adam step has size lr for every parameter, whatever the gradient's scale.
first = adam_minimize(ravine_grad, [10.0, 1.0], lr=0.1, steps=1)
assert np.allclose(first[0] - first[1], [0.1, 0.1])
scaled = adam_minimize(lambda th: 1000 * ravine_grad(th), [10.0, 1.0], lr=0.1, steps=1)
assert np.allclose(scaled[1], first[1])              # rescaling the loss by 1000 changes nothing

# With a decaying learning rate Adam settles onto the minimum of the ravine.
theta, m, v = np.array([10.0, 1.0]), np.zeros(2), np.zeros(2)
for t in range(1, 2001):
    g = ravine_grad(theta)
    m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g ** 2
    lr_t = 0.5 / np.sqrt(t)                          # a simple decay schedule
    theta = theta - lr_t * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
assert np.abs(theta).max() < 1e-3
```

## Learning-rate schedules

The best learning rate is not constant over a training run. Early on, large steps cover ground quickly. Later, small steps let the parameters settle into a minimum instead of rattling around it. A **schedule** changes $\eta$ as training proceeds.

| Schedule | What it does |
|---|---|
| Step decay | multiply $\eta$ by a factor (for example 0.1) at chosen epochs |
| Exponential decay | multiply $\eta$ by a constant slightly below 1 every step |
| Cosine decay | lower $\eta$ smoothly from its peak to near zero along half a cosine wave |
| Warmup | raise $\eta$ linearly from near zero over the first steps, then decay |

**Warmup** matters most for adaptive optimizers and transformers. In the first steps the weights are random, the gradients are large and erratic, and Adam's moving averages are built from only a few samples. Starting with tiny steps avoids being thrown far off before those estimates stabilize. Linear warmup followed by cosine or linear decay is the standard recipe for training large language models.

## Newton's method: using curvature

Gradient descent uses only the first-order Taylor term. **Newton's method** uses the second-order approximation as well:

$$
f(\boldsymbol{\theta} + \mathbf{h}) \approx f(\boldsymbol{\theta}) + \nabla f^{\top}\mathbf{h} + \tfrac12 \, \mathbf{h}^{\top} H \, \mathbf{h}
$$

This is a quadratic bowl in $\mathbf{h}$ (when $H$ is positive definite). Setting its gradient with respect to $\mathbf{h}$ to zero gives $\nabla f + H\mathbf{h} = \mathbf{0}$, so the step that jumps straight to the bottom of the bowl is

$$
\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - H^{-1} \nabla f(\boldsymbol{\theta}_t).
$$

Multiplying by $H^{-1}$ rescales each direction by the inverse of its curvature: long steps along flat directions, short steps along sharp ones. That is exactly the fix for ill-conditioning, with no learning rate to tune. On a quadratic it reaches the minimum in **one step** whatever the condition number.

It is rarely used for deep learning, for three reasons. The Hessian has $n^2$ entries, which is impossible to store for millions of parameters. Solving the linear system costs $O(n^3)$. And at a saddle point, where some curvatures are negative, the Newton step moves **toward** the saddle. Quasi-Newton methods such as L-BFGS approximate the curvature cheaply and are used for medium-sized problems. Adam's per-parameter scaling can be read as a very rough diagonal stand-in for the same idea.

```python
H = np.diag(ravine)                                  # Hessian of the ravine
start = np.array([10.0, 1.0])
newton_step = start - np.linalg.solve(H, ravine_grad(start))
assert np.allclose(newton_step, [0.0, 0.0])          # one step, despite condition number 25


# Newton's method in one variable on a non-quadratic function: f(x) = x^2 + e^x.
def newton_1d(x, iterations=6):
    for _ in range(iterations):
        x -= (2 * x + np.exp(x)) / (2 + np.exp(x))   # f'(x) / f''(x)
    return x


x_star = newton_1d(0.0)
assert abs(2 * x_star + np.exp(x_star)) < 1e-12      # the derivative is zero: converged in 6 steps
```

Hessian-vector products, which give curvature information without forming the Hessian, are in [Matrix calculus](./matrix-calculus#hessian-vector-products).

## Non-convex landscapes in practice

Neural network losses are not convex, so none of the guarantees above strictly apply. What is known from practice and theory:

- **Saddle points and plateaus are the main obstacles, not bad local minima.** In high dimensions, a critical point is a minimum only if the function curves upward in **every** one of millions of directions. Most critical points are saddles. Gradients are tiny near them, so training appears to stall and then suddenly resumes. Noise from mini-batches and momentum help the iterate escape.
- **Most local minima that training finds are about equally good** in large networks. Finding the single global minimum is neither feasible nor necessary.
- **Initialization matters**, because it decides which region of the landscape you descend into. Starting all weights at zero makes every unit in a layer compute the same thing forever.
- **Lower training loss is not the real goal.** The goal is good performance on new data. Regularization, early stopping and the noise in SGD all deliberately stop short of the exact minimum of the training loss.

## Constraints in one paragraph

Sometimes the parameters must satisfy a condition, such as "$\mathbf{w}$ has length 1" or "the probabilities sum to 1". The classical tool is the **Lagrange multiplier**. To minimize $f(\mathbf{x})$ subject to $g(\mathbf{x}) = 0$, look for points where the gradient of $f$ is parallel to the gradient of the constraint:

$$
\nabla f(\mathbf{x}) = \lambda \, \nabla g(\mathbf{x}), \qquad g(\mathbf{x}) = 0.
$$

The reasoning: if $\nabla f$ had any component **along** the constraint surface, you could slide along the surface and decrease $f$, so at the best point $\nabla f$ must be perpendicular to the surface, which is the direction of $\nabla g$. Example: maximize $xy$ subject to $x + y = 10$. The condition $(y, x) = \lambda (1, 1)$ gives $x = y$, so $x = y = 5$. This is also where PCA's eigenvector answer comes from: maximizing $\mathbf{w}^{\top}C\mathbf{w}$ subject to $\mathbf{w}^{\top}\mathbf{w} = 1$ gives $C\mathbf{w} = \lambda\mathbf{w}$. Regularization is a soft version of a constraint: an L2 penalty $\lambda \lVert \mathbf{w} \rVert^2$ added to the loss corresponds to limiting the size of the weights.

The full theory (KKT conditions, duality and the SVM dual) is in [Constrained optimization and duality](./constrained-optimization).

## Common traps

- **"The gradient points to the minimum."** It points in the steepest uphill direction at the current point. The negative gradient is only locally the best way down, which is why paths zigzag.
- **"A smaller learning rate is always safer."** It is more stable, but it can be so slow that training effectively never finishes, and it can settle into sharp, poorly generalizing minima.
- **"Gradient zero means minimum."** It could be a maximum or, far more often in deep learning, a saddle point.
- **"Gradient descent finds the global minimum."** Only guaranteed for convex problems (with a suitable step size).
- **"Adam does not need learning-rate tuning."** It is less sensitive than SGD, but the learning rate and schedule still matter, and its best value differs from SGD's by orders of magnitude.
- **Confusing an epoch with a step.** A step is one parameter update from one mini-batch. An epoch is one pass through the dataset, which is many steps.
- **Forgetting to scale features.** Unscaled inputs create an ill-conditioned problem and slow convergence even for linear models.
- **Calling a noisy loss curve a failure.** Mini-batch losses fluctuate by design. Look at a smoothed curve, and at validation loss.
- **Thinking convexity is about the data.** A loss is convex or not **as a function of the parameters**. Logistic regression is convex in its weights however messy the data are.
- **Assuming "linear convergence" is slow.** It means the error shrinks by a constant factor per step, which is exponentially fast in the number of steps.

## Explain it simply

Optimization is the art of finding the best setting of some knobs when you cannot try every combination.

**The analogy.** You are dropped on a mountain in thick fog and want to reach the lowest point. You cannot see the valley. All you can do is feel the ground around your feet. So you find the direction that slopes down most steeply, take a step that way, and repeat. That is **gradient descent**. The mountain is the model's error, your position is the current setting of all its knobs, and the slope under your feet is the gradient.

The **learning rate** is how big your steps are. Tiny steps are safe but you will be walking all week. Giant leaps can carry you clear across the valley and up the other side, possibly higher than where you started. The art is taking steps as large as the terrain allows and shortening them as you get close.

**Convex** means the terrain is one single bowl. Then any downhill walk ends at the very bottom. Real neural-network terrain is not like that. It has many valleys, flat plains and mountain passes, so where you start and how you walk affect where you end up.

**Stochastic** gradient descent is checking the slope with a quick, slightly unreliable reading instead of a careful survey. Each reading is rough, but you can take hundreds of rough steps in the time one careful survey would take, and the errors average out.

**Momentum** is swapping your careful steps for a heavy ball rolling down the hill. It does not jerk left and right with every bump. It builds up speed in the direction that is consistently downhill and coasts through small dips. **Adam** goes one step further and gives every knob its own step size: big steps for knobs that rarely get a clear signal, small steps for knobs that are being pushed hard.

## Practice questions

1. Run two steps of gradient descent by hand on $f(x) = x^2 - 4x$ from $x_0 = 0$ with $\eta = 0.25$. Where is the true minimum?
2. For $f(x) = 5x^2$, what range of learning rates makes gradient descent converge? What happens at $\eta = 0.2$ exactly?
3. Is $f(x) = x^4$ convex? Is $f(x) = x^4 - 2x^2$? Justify with the second derivative.
4. Why is every local minimum of a convex function a global minimum? Why does this not help with neural networks?
5. A loss has Hessian eigenvalues 0.01 and 100 near its minimum. What is the condition number, what is the largest stable learning rate, and why will plain gradient descent be slow?
6. Compare batch gradient descent, SGD and mini-batch SGD. Why is a noisy gradient estimate acceptable?
7. If you quadruple the batch size, by how much does the noise in the gradient estimate fall?
8. Write the momentum update and explain, using a ravine, why it speeds up convergence.
9. In Adam, what are $\mathbf{m}$ and $\mathbf{v}$, and why is bias correction needed? What is the size of the very first update?
10. Your training loss goes to `nan` after a few hundred steps. List three things you would check, in order.

::: details Answers
1. $f'(x) = 2x - 4$. Step 1: $x_1 = 0 - 0.25 \cdot (-4) = 1$. Step 2: $x_2 = 1 - 0.25 \cdot (-2) = 1.5$. The true minimum is where $f'(x) = 0$: $x = 2$. The distance to it halves each step ($2, 1, 0.5$), since the multiplier is $1 - 2\eta = 0.5$.
2. The curvature is $f''(x) = 10$, so it converges for $0 < \eta < 2/10 = 0.2$. At exactly $\eta = 0.2$ the multiplier is $1 - 0.2 \cdot 10 = -1$: the iterate bounces between $x_0$ and $-x_0$ forever, neither converging nor diverging.
3. $x^4$: $f'' = 12x^2 \ge 0$ everywhere, so it is convex. $x^4 - 2x^2$: $f'' = 12x^2 - 4$, which is negative for $\lvert x \rvert < 1/\sqrt{3}$, so it is not convex. It has two minima, at $x = \pm 1$, with a bump between them at 0.
4. If some point were lower than a local minimum, the chord inequality says the function decreases along the segment toward it, so there would be lower points arbitrarily close to the "local minimum", a contradiction. Neural network losses are not convex in their weights (permuting hidden units alone gives many separate equivalent minima), so the guarantee does not apply.
5. $\kappa = 100 / 0.01 = 10{,}000$. Stability requires $\eta < 2/100 = 0.02$. At that rate, the flat direction contracts by a factor of at most $1 - 0.02 \cdot 0.01 = 0.9998$ per step, so it takes on the order of ten thousand steps to make real progress along it. The steep direction dictates the step size and the flat direction pays for it.
6. Batch uses all examples per step: exact gradient, expensive steps. SGD uses one example: very cheap, very noisy. Mini-batch uses a small random subset: cheap, moderately noisy, and efficient on parallel hardware. The mini-batch gradient is an unbiased estimate of the true gradient, so on average each step moves in the right direction and the errors average out over many steps. The noise even helps escape saddle points.
7. The standard deviation of a mean of $B$ samples scales as $1/\sqrt{B}$, so quadrupling the batch size halves the noise.
8. $\mathbf{v}_{t+1} = \beta\mathbf{v}_t + \nabla f(\boldsymbol{\theta}_t)$, $\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta\mathbf{v}_{t+1}$. In a ravine, the gradient component across the valley flips sign each step, so it cancels in the running sum, while the component along the valley floor has a consistent sign and accumulates (up to a factor of $1/(1 - \beta)$). The result is less zigzag and faster travel along the floor.
9. $\mathbf{m}$ is an exponential moving average of the gradients (momentum), and $\mathbf{v}$ is an exponential moving average of the squared gradients (per-parameter scale). Both start at zero, so early values are biased toward zero. Dividing by $1 - \beta^t$ corrects that. At $t = 1$, $\hat{\mathbf{m}}_1 = \mathbf{g}_1$ and $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$, so the update is $\eta \cdot \mathbf{g}_1 / \lvert \mathbf{g}_1 \rvert$: every parameter moves by exactly $\eta$ (ignoring $\epsilon$), in the direction of the sign of its gradient.
10. (1) The learning rate: lower it by a factor of 10, and add warmup. Divergence from too large a step is the most common cause. (2) Exploding gradients: log the gradient norm and add gradient clipping. (3) Numerical problems in the loss or data: a logarithm of zero, a division by zero, or bad input values such as `nan` or unscaled features. Also check initialization.
:::

```python
def test_practice_answers():
    q1 = gradient_descent_1d(lambda x: 2 * x - 4, x0=0.0, lr=0.25, steps=2)
    assert q1 == [0.0, 1.0, 1.5]

    q2 = gradient_descent_1d(lambda x: 10 * x, x0=1.0, lr=0.2, steps=4)
    assert np.allclose(q2, [1.0, -1.0, 1.0, -1.0, 1.0])
    assert abs(gradient_descent_1d(lambda x: 10 * x, x0=1.0, lr=0.19, steps=400)[-1]) < 1e-6
    assert abs(gradient_descent_1d(lambda x: 10 * x, x0=1.0, lr=0.21, steps=200)[-1]) > 1e3

    grid = np.linspace(-2, 2, 41)
    assert chord_test(lambda x: x ** 4, grid)
    assert not chord_test(lambda x: x ** 4 - 2 * x ** 2, grid)

    assert np.isclose(1 - 0.02 * 0.01, 0.9998)

    one_step = adam_minimize(lambda th: np.array([300.0, -0.002]) * 1.0, [0.0, 0.0], lr=0.01, steps=1)
    assert np.allclose(one_step[1], [-0.01, 0.01], atol=1e-6)     # size lr, sign opposite the gradient

    # Lagrange example: the maximum of x * y on the line x + y = 10 is at x = y = 5.
    xs = np.linspace(0, 10, 1001)
    assert np.isclose(xs[np.argmax(xs * (10 - xs))], 5.0)
```

## Further reading

- [Boyd and Vandenberghe, *Convex Optimization*](https://web.stanford.edu/~boyd/cvxbook/) (free PDF from the authors): the standard reference on convexity. Chapters 2, 3 and 9 cover convex sets, convex functions and unconstrained minimization.
- [Goodfellow, Bengio and Courville, *Deep Learning*](https://www.deeplearningbook.org/) (free to read online): chapter 4 on numerical computation and chapter 8 on optimization for training deep models.
- [Sebastian Ruder, "An overview of gradient descent optimization algorithms"](https://arxiv.org/abs/1609.04747): a readable survey of momentum, AdaGrad, RMSProp, Adam and their relatives.
- [Kingma and Ba, "Adam: A Method for Stochastic Optimization"](https://arxiv.org/abs/1412.6980): the original Adam paper, including the default hyperparameters quoted above.
- [Loshchilov and Hutter, "Decoupled Weight Decay Regularization"](https://arxiv.org/abs/1711.05101): the AdamW paper.
- [Gabriel Goh, "Why Momentum Really Works"](https://distill.pub/2017/momentum/), *Distill*, 2017 (CC BY): interactive analysis of momentum on quadratics, including the role of the condition number.
- [Deisenroth, Faisal and Ong, *Mathematics for Machine Learning*](https://mml-book.github.io/), chapter 7 (Continuous Optimization).
