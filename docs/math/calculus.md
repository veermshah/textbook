---
title: "Calculus for ML"
description: "Derivatives, the chain rule, partial derivatives, gradients, Jacobians and Hessians, why the chain rule gives backpropagation, plus integrals and Taylor series."
---

# Calculus for ML

**Calculus** measures how a quantity changes when its inputs change. For machine learning the key tools are derivatives, gradients and the chain rule, because training a model means following the gradient of the loss downhill.

## Where this fits

Training a model means adjusting millions of numbers so that a loss gets smaller. The only practical way to know **which way** to adjust each number is to ask how the loss would change if that number were nudged slightly. That question is the definition of a derivative. Everything about training neural networks, from gradient descent to backpropagation, is the derivative applied at scale.

So this chapter has one goal: make the sentence "compute the gradient of the loss with respect to the weights" completely clear. It builds up in layers: the derivative of a function of one variable, the chain rule for functions built from other functions, partial derivatives and gradients for functions of many variables, and Jacobians for functions with many outputs. Then it puts them together to show why the chain rule **is** backpropagation. The chapter ends with the two pieces of integral calculus that ML keeps using: integrals as areas (for probability) and Taylor series (for approximation).

It uses vectors, dot products and matrices from [Linear algebra for ML](./linear-algebra), and it feeds directly into [Optimization basics](./optimization).

In interviews: "what is a gradient?", "derive the gradient of logistic regression", "explain backpropagation", "why is the derivative of the sigmoid a problem for deep networks?".

**Course map.** This chapter covers the parts of MATH 2413 (Differential Calculus) and MATH 2414 (Integral Calculus) that ML depends on: limits and derivatives, differentiation rules, the chain rule, optimization with derivatives, the definite integral and the fundamental theorem, and Taylor series. It then goes past both courses into partial derivatives, gradients and Jacobians, which belong to multivariable calculus. It does not drill integration techniques (substitution, parts, partial fractions) or series convergence tests. For those, use the OpenStax volumes under Further reading.

## The derivative

### Intuition

A function turns an input into an output. The **derivative** answers: if I nudge the input a little, how much does the output move, per unit of nudge?

- If $f'(x) = 3$, then increasing $x$ by a tiny amount $h$ increases $f$ by about $3h$.
- If $f'(x) = -2$, increasing $x$ by $h$ **decreases** $f$ by about $2h$.
- If $f'(x) = 0$, the output is momentarily not responding at all: the function is flat there.

So the derivative is a **sensitivity**: the exchange rate between a change in input and the change in output. Geometrically it is the slope of the graph at that point. Physically it is a rate: if $f(t)$ is position at time $t$, then $f'(t)$ is velocity.

### Definition

The average rate of change between $x$ and $x + h$ is the slope of the line through those two points on the graph (a **secant** line). The derivative is what that slope approaches as the two points merge:

$$
f'(x) = \frac{df}{dx} = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}
$$

<figure>
<svg viewBox="0 0 420 215" width="420" role="img" aria-label="The parabola y equals x squared with a secant line through the points at x equals 1 and x equals 2, and the tangent line at x equals 1 that the secant approaches as the second point slides toward the first">
  <g fill="none" stroke="currentColor">
    <path d="M40 190 L400 190 M50 200 L50 15" stroke-width="0.7"/>
    <polyline stroke-width="1.8" points="50,190.0 65,189.7 80,188.6 95,186.8 110,184.4 125,181.2 140,177.4 155,172.8 170,167.6 185,161.7 200,155.0 215,147.6 230,139.6 245,130.8 260,121.4 275,111.2 290,100.4 305,88.8 320,76.6 335,63.6 350,50.0 365,35.7 380,20.6"/>
    <path d="M170 176 L380 29" stroke-width="1.1" stroke-dasharray="6 4"/>
    <path d="M110 197 L380 71" stroke-width="1.3"/>
    <path d="M200 155 L350 155 L350 50" stroke-width="0.8" stroke-dasharray="2 3"/>
  </g>
  <g fill="currentColor">
    <circle cx="200" cy="155" r="3.5"/>
    <circle cx="350" cy="50" r="3.5"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="200" y="205" text-anchor="middle">x</text>
    <text x="350" y="205" text-anchor="middle">x + h</text>
    <text x="275" y="170" text-anchor="middle">h</text>
    <text x="356" y="108">f(x + h) − f(x)</text>
    <text x="238" y="72" text-anchor="end">secant (slope 3)</text>
    <text x="392" y="84" text-anchor="end">tangent (slope 2)</text>
  </g>
</svg>
<figcaption>For f(x) = x², the secant through x = 1 and x = 2 has slope 3. As h shrinks, the secant swings down toward the tangent line at x = 1, whose slope, 2, is the derivative there.</figcaption>
</figure>

**Worked example from the definition.** For $f(x) = x^2$:

$$
\begin{aligned}
\frac{f(x + h) - f(x)}{h} &= \frac{(x + h)^2 - x^2}{h} \\
                          &= \frac{2xh + h^2}{h} \\
                          &= 2x + h \;\longrightarrow\; 2x \quad \text{as } h \to 0
\end{aligned}
$$

So $f'(x) = 2x$. At $x = 1$ the slope is 2, at $x = 3$ it is 6, and at $x = 0$ it is 0 (the bottom of the parabola).

### The derivative is the best linear approximation

Rearranging the definition gives the most useful way to hold the derivative in your head:

$$
f(x + h) \approx f(x) + f'(x) \, h \qquad \text{for small } h
$$

Near any point, a smooth function looks like a straight line, and the derivative is that line's slope. Gradient descent is built on exactly this approximation: it trusts the straight-line model for one small step, then recomputes.

### Derivatives by computer: finite differences

You can estimate a derivative numerically by using a small $h$ in the definition. The symmetric version is much more accurate:

$$
f'(x) \approx \frac{f(x + h) - f(x - h)}{2h}
$$

This is too slow and too imprecise to train with (it needs two function evaluations per parameter), but it is the standard way to **test** a derivative you worked out by hand. That test is called a gradient check.

```python
import math


def numeric_derivative(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)


square = lambda x: x ** 2
assert math.isclose(numeric_derivative(square, 1.0), 2.0, rel_tol=1e-8)
assert math.isclose(numeric_derivative(square, 3.0), 6.0, rel_tol=1e-8)
assert (square(2.0) - square(1.0)) / 1.0 == 3.0                     # the secant slope in the figure

# Linear approximation: f(1 + 0.01) is about f(1) + f'(1) * 0.01.
assert math.isclose(square(1.01), 1.0 + 2.0 * 0.01, abs_tol=2e-4)   # exact value 1.0201
```

How to pick the step size, and why smaller is not always better, is derived in [Numerical methods](./numerical-methods#the-best-step-size).

## Differentiation rules

Nobody computes limits in practice. A small set of rules covers every function you will meet.

| Function | Derivative |
|---|---|
| constant $c$ | $0$ |
| $x^n$ | $n x^{n-1}$ |
| $e^x$ | $e^x$ |
| $\ln x$ | $\dfrac{1}{x}$ |
| $\sin x$, $\;\cos x$ | $\cos x$, $\;-\sin x$ |

| Rule | Statement |
|---|---|
| Constant multiple | $(c f)' = c f'$ |
| Sum | $(f + g)' = f' + g'$ |
| Product | $(f g)' = f' g + f g'$ |
| Quotient | $\left(\dfrac{f}{g}\right)' = \dfrac{f' g - f g'}{g^2}$ |
| Chain | $\big(f(g(x))\big)' = f'(g(x)) \cdot g'(x)$ |

The first two rules say differentiation is **linear**, so you can differentiate a polynomial term by term: $(3x^4 - 5x + 7)' = 12x^3 - 5$.

**Why the product rule has two terms.** Think of $f \cdot g$ as the area of a rectangle with sides $f$ and $g$. Nudging $x$ makes both sides grow. The area gains a strip $f' g$ along one side and a strip $f g'$ along the other. The tiny corner where the strips overlap is a product of two small quantities and vanishes in the limit.

Two facts about $e^x$ and $\ln x$ explain why they are everywhere in ML. $e^x$ is its own derivative. And the logarithm turns products into sums, $\ln(ab) = \ln a + \ln b$, which turns a likelihood (a product over data points) into a sum that is easy to differentiate.

## The chain rule

### Intuition

Most functions are built by feeding one function into another. The chain rule says how sensitivities combine: **rates multiply along a chain**.

Suppose a car travels 60 km per hour, and it burns 0.1 liters per km. How fast does it burn fuel per hour? $0.1 \times 60 = 6$ liters per hour. You multiplied "liters per km" by "km per hour". That is the entire idea.

### Statement

If $y = f(u)$ and $u = g(x)$, then

$$
\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx}
$$

**Why it holds.** Nudge $x$ by a small $h$. By the linear approximation, $u$ changes by about $g'(x) \, h$. That change in $u$ is itself a small nudge to $f$'s input, so $y$ changes by about $f'(u)$ times it: $f'(u) \, g'(x) \, h$. The output moved by $f'(u) \, g'(x)$ per unit of $h$.

For a longer chain, keep multiplying: if $y = f(g(h(x)))$, then $\dfrac{dy}{dx} = f' \cdot g' \cdot h'$, each evaluated at its own input.

**Worked example.** $y = (3x + 1)^2$. The outer function is $u^2$ and the inner is $u = 3x + 1$:

$$
\frac{dy}{dx} = 2u \cdot 3 = 6(3x + 1).
$$

At $x = 1$ that is 24. Check by expanding: $y = 9x^2 + 6x + 1$, so $y' = 18x + 6 = 24$.

### The derivatives of the standard activation functions

The **sigmoid** squashes any number into $(0, 1)$:

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

Its derivative, by the chain rule on $(1 + e^{-z})^{-1}$:

$$
\begin{aligned}
\sigma'(z) &= -(1 + e^{-z})^{-2} \cdot (-e^{-z}) \\[2pt]
           &= \frac{1}{1 + e^{-z}} \cdot \frac{e^{-z}}{1 + e^{-z}} \\[2pt]
           &= \sigma(z) \, \big(1 - \sigma(z)\big)
\end{aligned}
$$

The last step uses $\dfrac{e^{-z}}{1 + e^{-z}} = 1 - \dfrac{1}{1 + e^{-z}}$. This tidy form means the derivative can be computed from the output alone. It is at most $\frac14$ (at $z = 0$) and close to 0 when $\lvert z \rvert$ is large.

| Activation | Formula | Derivative |
|---|---|---|
| Sigmoid | $\sigma(z) = \dfrac{1}{1 + e^{-z}}$ | $\sigma(z)(1 - \sigma(z))$, at most $\frac14$ |
| Tanh | $\tanh z$ | $1 - \tanh^2 z$, at most $1$ |
| ReLU | $\max(0, z)$ | $1$ if $z > 0$, $0$ if $z < 0$ |

This table explains the **vanishing gradient** problem. By the chain rule, the gradient reaching an early layer is a product with one activation-derivative factor per layer. With sigmoids each factor is at most $\frac14$, so after 10 layers the product is at most $(1/4)^{10} \approx 10^{-6}$. ReLU's derivative is exactly 1 on its active side, which is a large part of why it replaced the sigmoid in deep networks.

```python
def sigmoid(z):
    return 1 / (1 + math.exp(-z))


for z in (-2.0, 0.0, 0.5, 3.0):
    assert math.isclose(numeric_derivative(sigmoid, z), sigmoid(z) * (1 - sigmoid(z)), rel_tol=1e-7)
    assert math.isclose(numeric_derivative(math.tanh, z), 1 - math.tanh(z) ** 2, rel_tol=1e-7)

assert sigmoid(0.0) * (1 - sigmoid(0.0)) == 0.25                      # the maximum slope
assert math.isclose(numeric_derivative(lambda x: (3 * x + 1) ** 2, 1.0), 24.0, rel_tol=1e-8)
assert 0.25 ** 10 < 1e-6
```

## Second derivatives, maxima and minima

The **second derivative** $f''(x)$ is the derivative of the derivative: how fast the slope is changing. It measures **curvature**.

- $f''(x) > 0$: the slope is increasing, and the graph curves upward like a bowl (**convex**).
- $f''(x) < 0$: the slope is decreasing, and the graph curves downward like a dome (**concave**).

At the lowest or highest point of a smooth function, the graph is flat. So the candidates for a minimum or maximum are the **critical points**, where $f'(x) = 0$. The second derivative classifies them:

| At a critical point | Shape | Type |
|---|---|---|
| $f''(x) > 0$ | bowl | local minimum |
| $f''(x) < 0$ | dome | local maximum |
| $f''(x) = 0$ | undetermined | could be either, or a flat inflection such as $x^3$ at 0 |

**Worked example.** $f(x) = x^3 - 3x$. Then $f'(x) = 3x^2 - 3 = 3(x - 1)(x + 1)$, which is zero at $x = \pm 1$. And $f''(x) = 6x$: at $x = 1$ it is $6 > 0$, a local minimum with $f(1) = -2$; at $x = -1$ it is $-6 < 0$, a local maximum with $f(-1) = 2$.

"Set the derivative to zero and solve" is how closed-form solutions are found: the maximum likelihood estimates in the [statistics chapter](./statistics) and the normal equations for least squares both come from it. When the equation cannot be solved by hand, which is the usual case in ML, you walk downhill numerically instead. That is [gradient descent](./optimization).

## Functions of many variables

A loss depends on many parameters at once. Write $f(x_1, x_2, \ldots, x_n)$, or $f(\mathbf{x})$ with $\mathbf{x}$ a vector. Picture $f(x, y)$ as a landscape: $x$ and $y$ are map coordinates and $f$ is the altitude.

### Partial derivatives

A **partial derivative** asks the one-variable question about one input at a time: nudge $x_i$, hold every other variable fixed, and see how the output responds.

$$
\frac{\partial f}{\partial x_i} = \lim_{h \to 0} \frac{f(x_1, \ldots, x_i + h, \ldots, x_n) - f(x_1, \ldots, x_n)}{h}
$$

To compute it, treat all the other variables as constants and differentiate as usual.

**Worked example.** $f(x, y) = x^2 y + 3y$.

$$
\frac{\partial f}{\partial x} = 2xy
\qquad\qquad
\frac{\partial f}{\partial y} = x^2 + 3
$$

At the point $(2, 1)$: $\partial f / \partial x = 4$ and $\partial f / \partial y = 7$. On the landscape, walking east from that point climbs at rate 4, and walking north climbs at rate 7.

### The gradient

Collect all the partial derivatives into a vector. That is the **gradient**:

$$
\nabla f(\mathbf{x}) = \begin{bmatrix} \dfrac{\partial f}{\partial x_1} \\[8pt] \vdots \\[4pt] \dfrac{\partial f}{\partial x_n} \end{bmatrix}
$$

For the example, $\nabla f(2, 1) = (4, 7)$. The gradient has one entry per input, so it has the same shape as $\mathbf{x}$. For a neural network, it has one entry per weight.

The linear approximation carries over with a dot product in place of a product:

$$
f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x}) \cdot \mathbf{h}
$$

Each coordinate's nudge contributes its own partial derivative times its own step, and the contributions add.

### Why the gradient points uphill

The partial derivatives give the slope along each axis. What about the slope in an arbitrary direction? Take a unit vector $\mathbf{u}$ and step a distance $t$ along it. The approximation above gives the rate of change per unit distance, the **directional derivative**:

$$
D_{\mathbf{u}} f = \nabla f \cdot \mathbf{u} = \lVert \nabla f \rVert \cos\theta
$$

where $\theta$ is the angle between $\mathbf{u}$ and the gradient (using the geometric form of the dot product and $\lVert \mathbf{u} \rVert = 1$). Now read off three facts:

- The slope is largest when $\cos\theta = 1$: when you walk **in the direction of the gradient**. So the gradient points in the direction of steepest ascent, and its length is the slope in that direction.
- The slope is most negative when $\cos\theta = -1$. The direction of **steepest descent** is $-\nabla f$. This is the direction gradient descent steps in.
- The slope is zero when $\theta = 90°$. Moving perpendicular to the gradient keeps $f$ constant, so the gradient is perpendicular to the **level curves** (the contour lines of the landscape).

<figure>
<svg viewBox="0 0 400 200" width="400" role="img" aria-label="Elliptical contour lines of a bowl-shaped function. At a point on the outer contour, the gradient arrow points outward, perpendicular to the contour, and the negative gradient points inward toward the minimum.">
  <defs><marker id="ca-arr" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0 0 L9 4.5 L0 9 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor">
    <ellipse cx="150" cy="105" rx="120" ry="60" stroke-width="1"/>
    <ellipse cx="150" cy="105" rx="80" ry="40" stroke-width="1"/>
    <ellipse cx="150" cy="105" rx="40" ry="20" stroke-width="1"/>
    <path d="M234.9 62.6 L255 22.4" stroke-width="2" marker-end="url(#ca-arr)"/>
    <path d="M234.9 62.6 L214.8 102.8" stroke-width="2" stroke-dasharray="5 3" marker-end="url(#ca-arr)"/>
  </g>
  <g fill="currentColor">
    <circle cx="150" cy="105" r="3"/>
    <circle cx="234.9" cy="62.6" r="3"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="150" y="124" text-anchor="middle">minimum</text>
    <text x="262" y="24">∇f: steepest uphill</text>
    <text x="244" y="108">−∇f: steepest downhill,</text>
    <text x="244" y="123">the gradient descent step</text>
    <text x="30" y="190">contour lines: f is constant along each</text>
  </g>
</svg>
<figcaption>Contour lines of a bowl. The gradient is perpendicular to the contour through each point and points uphill. Note that the downhill direction does not aim straight at the minimum when the bowl is stretched, which is why gradient descent zigzags (see the next chapter).</figcaption>
</figure>

At a minimum, a maximum or a saddle point, there is no uphill direction, so $\nabla f = \mathbf{0}$. That is the multivariable version of "set the derivative to zero".

```python
import numpy as np


def numeric_gradient(f, x, h=1e-6):
    """Central-difference gradient of a scalar function of a vector."""
    x = np.asarray(x, dtype=float)
    grad = np.zeros_like(x)
    for i in range(x.size):
        step = np.zeros_like(x)
        step[i] = h
        grad[i] = (f(x + step) - f(x - step)) / (2 * h)
    return grad


f_xy = lambda p: p[0] ** 2 * p[1] + 3 * p[1]
point = np.array([2.0, 1.0])
grad = numeric_gradient(f_xy, point)
assert np.allclose(grad, [4.0, 7.0])                       # (2xy, x^2 + 3) at (2, 1)

# Directional derivative: slope along u equals grad . u, and is largest along the gradient itself.
unit = lambda v: np.asarray(v) / np.linalg.norm(v)
slope_along = lambda u: (f_xy(point + 1e-6 * u) - f_xy(point - 1e-6 * u)) / 2e-6
east = np.array([1.0, 0.0])
assert np.isclose(slope_along(east), grad @ east)
assert np.isclose(slope_along(unit(grad)), np.linalg.norm(grad))
rng = np.random.default_rng(0)
assert all(slope_along(unit(rng.normal(size=2))) <= np.linalg.norm(grad) + 1e-6 for _ in range(100))
perpendicular = unit([-grad[1], grad[0]])
assert abs(slope_along(perpendicular)) < 1e-6              # no change along the level curve
```

## Jacobians and Hessians

### The Jacobian: the derivative of a vector-valued function

A neural network layer takes a vector in and gives a vector out. For a function $\mathbf{f} : \mathbb{R}^n \to \mathbb{R}^m$ there are $m$ outputs and $n$ inputs, so there are $m \times n$ partial derivatives. Arrange them in a matrix, one **row per output** and one **column per input**. That is the **Jacobian**:

$$
J = \frac{\partial \mathbf{f}}{\partial \mathbf{x}} =
\begin{bmatrix}
\dfrac{\partial f_1}{\partial x_1} & \cdots & \dfrac{\partial f_1}{\partial x_n} \\[6pt]
\vdots & \ddots & \vdots \\[2pt]
\dfrac{\partial f_m}{\partial x_1} & \cdots & \dfrac{\partial f_m}{\partial x_n}
\end{bmatrix}
\qquad J_{ij} = \frac{\partial f_i}{\partial x_j}
$$

It plays the same role as before: it is the best linear approximation, $\mathbf{f}(\mathbf{x} + \mathbf{h}) \approx \mathbf{f}(\mathbf{x}) + J\mathbf{h}$. Near any point, a smooth function behaves like a matrix, and the Jacobian is that matrix.

**Worked example.** $\mathbf{f}(x, y) = \begin{bmatrix} x^2 y \\ 5x + \sin y \end{bmatrix}$ has

$$
J = \begin{bmatrix} 2xy & x^2 \\ 5 & \cos y \end{bmatrix}.
$$

Special cases worth recognizing:

- For a linear function $\mathbf{f}(\mathbf{x}) = A\mathbf{x}$, the Jacobian is $A$ itself.
- For a function applied element by element (an activation), the Jacobian is diagonal, with the scalar derivatives on the diagonal.
- For a scalar-valued function ($m = 1$), the Jacobian is a single row: the gradient, written as a row.

### The chain rule with Jacobians

If $\mathbf{y} = \mathbf{f}(\mathbf{u})$ and $\mathbf{u} = \mathbf{g}(\mathbf{x})$, the Jacobian of the composition is the **matrix product** of the Jacobians:

$$
\frac{\partial \mathbf{y}}{\partial \mathbf{x}} = \frac{\partial \mathbf{y}}{\partial \mathbf{u}} \, \frac{\partial \mathbf{u}}{\partial \mathbf{x}}
$$

It is the same rule as in one variable, "multiply the rates", with matrices in place of numbers. It makes sense from the previous chapter: each function is locally a linear map, and composing linear maps is multiplying matrices. Written out for a single entry, it says: to find how $y_i$ responds to $x_j$, **sum over every intermediate variable** the effect of $x_j$ on that variable times the effect of that variable on $y_i$:

$$
\frac{\partial y_i}{\partial x_j} = \sum_{k} \frac{\partial y_i}{\partial u_k} \, \frac{\partial u_k}{\partial x_j}
$$

### The Hessian: second derivatives in many variables

For a scalar function $f(\mathbf{x})$, the **Hessian** is the matrix of all second partial derivatives:

$$
H_{ij} = \frac{\partial^2 f}{\partial x_i \, \partial x_j}
$$

For smooth functions the order of differentiation does not matter, so $H$ is symmetric. It is the multivariable second derivative: it describes curvature in every direction. The curvature along a unit direction $\mathbf{u}$ is $\mathbf{u}^{\top}H\mathbf{u}$, and by the spectral theorem the eigenvalues of $H$ are the curvatures along its eigenvector directions. So at a critical point:

- all eigenvalues positive (positive definite): a bowl, a local minimum;
- all eigenvalues negative: a dome, a local maximum;
- mixed signs: a **saddle point**, uphill in some directions and downhill in others.

In high-dimensional loss landscapes, saddle points are far more common than local maxima or minima. The Hessian has $n^2$ entries, which is why methods that need it are impractical for networks with millions of parameters.

```python
def numeric_jacobian(f, x, h=1e-6):
    x = np.asarray(x, dtype=float)
    columns = []
    for j in range(x.size):
        step = np.zeros_like(x)
        step[j] = h
        columns.append((f(x + step) - f(x - step)) / (2 * h))
    return np.stack(columns, axis=1)                # column j = sensitivity to input j


vec_f = lambda p: np.array([p[0] ** 2 * p[1], 5 * p[0] + np.sin(p[1])])
x0 = np.array([2.0, 1.0])
assert np.allclose(numeric_jacobian(vec_f, x0), [[4.0, 4.0], [5.0, np.cos(1.0)]])

# Chain rule: the Jacobian of a composition is the product of the Jacobians.
g = lambda p: np.array([p[0] * p[1], p[0] + p[1], p[1] ** 2])          # R^2 -> R^3
f_outer = lambda u: np.array([u[0] + u[1] * u[2], np.exp(u[0])])       # R^3 -> R^2
J_g = numeric_jacobian(g, x0)                                          # 3 x 2
J_f = numeric_jacobian(f_outer, g(x0))                                 # 2 x 3
assert np.allclose(numeric_jacobian(lambda p: f_outer(g(p)), x0), J_f @ J_g, atol=1e-4)

# The Jacobian of a linear map is its matrix.
A = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
assert np.allclose(numeric_jacobian(lambda p: A @ p, x0), A)

# A saddle: f(x, y) = x^2 - y^2 has zero gradient at the origin and a Hessian with mixed signs.
assert np.allclose(numeric_gradient(lambda p: p[0] ** 2 - p[1] ** 2, [0.0, 0.0]), [0.0, 0.0])
assert np.allclose(np.linalg.eigvalsh(np.array([[2.0, 0.0], [0.0, -2.0]])), [-2.0, 2.0])
```

## Why the chain rule gives backpropagation

A neural network is a long composition of simple functions. The loss is a function of the last output, which is a function of the previous layer, and so on back to the first weights. The chain rule says the derivative of the whole thing is a product of local derivatives. **Backpropagation is the chain rule, organized so that no work is repeated.**

### A complete example by hand

Take the smallest possible network: one input, one weight, one bias, a sigmoid and a squared-error loss.

$$
z = w x + b, \qquad a = \sigma(z), \qquad L = (a - y)^2
$$

Use $x = 2$, $w = 0.5$, $b = -1$ and target $y = 1$.

**Forward pass.** Compute and store each intermediate value, left to right:

$$
z = 0.5 \cdot 2 - 1 = 0, \qquad a = \sigma(0) = 0.5, \qquad L = (0.5 - 1)^2 = 0.25
$$

**Backward pass.** Start from the loss and move right to left, multiplying by one local derivative at each step:

$$
\begin{aligned}
\frac{\partial L}{\partial a} &= 2(a - y) = 2(0.5 - 1) = -1 \\[4pt]
\frac{\partial L}{\partial z} &= \frac{\partial L}{\partial a} \cdot \sigma'(z) = -1 \cdot a(1 - a) = -1 \cdot 0.25 = -0.25 \\[4pt]
\frac{\partial L}{\partial w} &= \frac{\partial L}{\partial z} \cdot \frac{\partial z}{\partial w} = -0.25 \cdot x = -0.5 \\[4pt]
\frac{\partial L}{\partial b} &= \frac{\partial L}{\partial z} \cdot \frac{\partial z}{\partial b} = -0.25 \cdot 1 = -0.25
\end{aligned}
$$

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 600 170" width="600" role="img" aria-label="Computation graph. Forward pass left to right: w, x and b feed z equals w x plus b which is 0, then a equals sigmoid of z which is 0.5, then the loss which is 0.25. Backward pass right to left: the derivative of the loss with respect to a is minus 1, with respect to z is minus 0.25, with respect to w is minus 0.5 and with respect to b is minus 0.25.">
  <defs><marker id="ca-arr2" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0 0 L9 4.5 L0 9 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.4">
    <rect x="20" y="20" width="76" height="30" rx="4"/>
    <rect x="20" y="70" width="76" height="30" rx="4"/>
    <rect x="20" y="120" width="76" height="30" rx="4"/>
    <rect x="170" y="65" width="110" height="40" rx="4"/>
    <rect x="330" y="65" width="100" height="40" rx="4"/>
    <rect x="480" y="65" width="110" height="40" rx="4"/>
    <path d="M96 35 L166 72" marker-end="url(#ca-arr2)"/>
    <path d="M96 85 L166 85" marker-end="url(#ca-arr2)"/>
    <path d="M96 135 L166 98" marker-end="url(#ca-arr2)"/>
    <path d="M280 78 L326 78" marker-end="url(#ca-arr2)"/>
    <path d="M430 78 L476 78" marker-end="url(#ca-arr2)"/>
    <path d="M476 94 L434 94" stroke-dasharray="4 3" marker-end="url(#ca-arr2)"/>
    <path d="M326 94 L284 94" stroke-dasharray="4 3" marker-end="url(#ca-arr2)"/>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="12.5" text-anchor="middle">
    <text x="58" y="40">w = 0.5</text>
    <text x="58" y="90">x = 2</text>
    <text x="58" y="140">b = −1</text>
    <text x="225" y="82">z = wx + b</text>
    <text x="225" y="98">= 0</text>
    <text x="380" y="82">a = σ(z)</text>
    <text x="380" y="98">= 0.5</text>
    <text x="535" y="82">L = (a − y)²</text>
    <text x="535" y="98">= 0.25</text>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="455" y="122">∂L/∂a = −1</text>
    <text x="305" y="122">∂L/∂z = −0.25</text>
    <text x="130" y="26">∂L/∂w = −0.5</text>
    <text x="134" y="150">∂L/∂b = −0.25</text>
    <text x="300" y="20">forward: compute values (solid)</text>
    <text x="300" y="160">backward: multiply local derivatives (dashed)</text>
  </g>
</svg>
</div>
<figcaption>The forward pass computes values from left to right. The backward pass carries the sensitivity of the loss from right to left, multiplying by one local derivative per node. The value ∂L/∂z is computed once and reused for both w and b.</figcaption>
</figure>

Both gradients are negative, so increasing $w$ or $b$ would decrease the loss. That is correct: the output 0.5 is below the target 1, and increasing either parameter raises the output.

### What makes it efficient

Three things turn the chain rule into an algorithm that scales to billions of parameters.

1. **Reuse.** $\partial L / \partial z$ was computed once and used for both $w$ and $b$. In a deep network, the gradient with respect to a layer's output is computed once and shared by every parameter in and before that layer. Backpropagation is dynamic programming on the chain rule.
2. **Direction.** The loss is one number and the parameters are many. Working **backward** from the single output, each step multiplies a row vector (the gradient so far) by a Jacobian. The intermediate results stay vector-sized. Working forward from each parameter would need one full pass per parameter. Going backward gets every gradient in **one** pass that costs about as much as the forward pass. This is called reverse-mode automatic differentiation.
3. **Locality.** Each operation only needs to know its own local derivative. A framework such as PyTorch stores, for every primitive operation, how to multiply an incoming gradient by that operation's Jacobian, and chains them automatically. The full Jacobian matrices are never built.

For a layer $\mathbf{z} = W\mathbf{x} + \mathbf{b}$ with upstream gradient $\boldsymbol{\delta} = \partial L / \partial \mathbf{z}$, the same reasoning as the scalar example gives

$$
\frac{\partial L}{\partial W} = \boldsymbol{\delta} \, \mathbf{x}^{\top},
\qquad
\frac{\partial L}{\partial \mathbf{b}} = \boldsymbol{\delta},
\qquad
\frac{\partial L}{\partial \mathbf{x}} = W^{\top} \boldsymbol{\delta}.
$$

The first is the vector form of "$\partial L / \partial w = \delta \cdot x$". The third passes the gradient back to the previous layer, and the cycle repeats. The full algorithm for deep networks is in [Neural networks and backpropagation](../deep-learning/backpropagation).

```python
def tiny_network_loss(w, b, x=2.0, y=1.0):
    return (sigmoid(w * x + b) - y) ** 2


# Forward pass.
w, b, x, y = 0.5, -1.0, 2.0, 1.0
z = w * x + b
a = sigmoid(z)
loss = (a - y) ** 2
assert (z, a, loss) == (0.0, 0.5, 0.25)

# Backward pass: one local derivative per step.
dL_da = 2 * (a - y)
dL_dz = dL_da * a * (1 - a)
dL_dw = dL_dz * x
dL_db = dL_dz * 1
assert (dL_da, dL_dz, dL_dw, dL_db) == (-1.0, -0.25, -0.5, -0.25)

# Gradient check against finite differences.
assert math.isclose(numeric_derivative(lambda w_: tiny_network_loss(w_, b), w), dL_dw, rel_tol=1e-6)
assert math.isclose(numeric_derivative(lambda b_: tiny_network_loss(w, b_), b), dL_db, rel_tol=1e-6)

# The layer formulas, checked numerically for a linear layer followed by a squared-error loss.
rng = np.random.default_rng(1)
W_layer, b_layer = rng.normal(size=(3, 4)), rng.normal(size=3)
x_in, target = rng.normal(size=4), rng.normal(size=3)
layer_loss = lambda W_, b_, x_: np.sum((W_ @ x_ + b_ - target) ** 2)
delta = 2 * (W_layer @ x_in + b_layer - target)                        # dL/dz
num_dW = numeric_gradient(lambda flat: layer_loss(flat.reshape(3, 4), b_layer, x_in), W_layer.ravel())
assert np.allclose(num_dW.reshape(3, 4), np.outer(delta, x_in), atol=1e-5)
assert np.allclose(numeric_gradient(lambda b_: layer_loss(W_layer, b_, x_in), b_layer), delta, atol=1e-5)
assert np.allclose(numeric_gradient(lambda x_: layer_loss(W_layer, b_layer, x_), x_in), W_layer.T @ delta, atol=1e-5)
```

## Gradients you should be able to derive

### Vector and matrix identities

These are the multivariable versions of the power rule. Each can be verified by writing out the sum and differentiating one coordinate.

| Function of $\mathbf{x}$ | Gradient | Scalar analogue |
|---|---|---|
| $\mathbf{a}^{\top}\mathbf{x}$ | $\mathbf{a}$ | $(ax)' = a$ |
| $\mathbf{x}^{\top}\mathbf{x} = \lVert \mathbf{x} \rVert^2$ | $2\mathbf{x}$ | $(x^2)' = 2x$ |
| $\mathbf{x}^{\top}A\mathbf{x}$ | $(A + A^{\top})\mathbf{x}$, which is $2A\mathbf{x}$ for symmetric $A$ | $(ax^2)' = 2ax$ |
| $\lVert A\mathbf{x} - \mathbf{b} \rVert^2$ | $2A^{\top}(A\mathbf{x} - \mathbf{b})$ | $((ax - b)^2)' = 2a(ax - b)$ |

**Least squares, by calculus.** Setting the last gradient to zero gives $A^{\top}A\mathbf{x} = A^{\top}\mathbf{b}$: the normal equations that the linear algebra chapter derived from geometry. Two different arguments, one answer.

[Matrix calculus](./matrix-calculus#the-differential-method) gives the method that produces identities like these, so you can derive ones that are not in the table.

### Logistic regression

The model predicts $p = \sigma(\mathbf{w}^{\top}\mathbf{x})$ and the loss for one example with label $y \in \{0, 1\}$ is the cross-entropy $L = -y \log p - (1 - y) \log(1 - p)$. Let $z = \mathbf{w}^{\top}\mathbf{x}$ and apply the chain rule through $L \to p \to z \to \mathbf{w}$:

$$
\begin{aligned}
\frac{\partial L}{\partial p} &= -\frac{y}{p} + \frac{1 - y}{1 - p} = \frac{p - y}{p(1 - p)} \\[4pt]
\frac{\partial L}{\partial z} &= \frac{p - y}{p(1 - p)} \cdot p(1 - p) = p - y \\[4pt]
\nabla_{\mathbf{w}} L &= (p - y) \, \mathbf{x}
\end{aligned}
$$

The sigmoid's derivative cancels the denominator exactly, leaving **(prediction minus target) times input**. The update is proportional to the error and to how active each input was.

### Softmax with cross-entropy

For multi-class classification with logits $\mathbf{z}$, probabilities $p_k = e^{z_k} / \sum_i e^{z_i}$ and a one-hot target $\mathbf{y}$, the loss is $L = -\sum_k y_k \log p_k$. Since $\log p_k = z_k - \log \sum_i e^{z_i}$,

$$
\frac{\partial \log p_k}{\partial z_j} = [k = j] - p_j,
$$

where $[k = j]$ is 1 if $k = j$ and 0 otherwise. Therefore

$$
\frac{\partial L}{\partial z_j} = -\sum_k y_k \big([k = j] - p_j\big) = -y_j + p_j \sum_k y_k = p_j - y_j.
$$

In vector form, $\nabla_{\mathbf{z}} L = \mathbf{p} - \mathbf{y}$: again prediction minus target. This is the gradient that starts the backward pass of every classifier and every language model.

```python
rng = np.random.default_rng(2)
a_vec, x_vec = rng.normal(size=4), rng.normal(size=4)
A_sq = rng.normal(size=(4, 4))
A_tall, b_tall = rng.normal(size=(6, 4)), rng.normal(size=6)

assert np.allclose(numeric_gradient(lambda v: a_vec @ v, x_vec), a_vec)
assert np.allclose(numeric_gradient(lambda v: v @ v, x_vec), 2 * x_vec)
assert np.allclose(numeric_gradient(lambda v: v @ A_sq @ v, x_vec), (A_sq + A_sq.T) @ x_vec, atol=1e-5)
assert np.allclose(
    numeric_gradient(lambda v: np.sum((A_tall @ v - b_tall) ** 2), x_vec),
    2 * A_tall.T @ (A_tall @ x_vec - b_tall),
    atol=1e-5,
)

# Logistic regression: gradient = (p - y) x.
w_vec, label = rng.normal(size=4), 1.0


def logistic_loss(w_):
    p = 1 / (1 + np.exp(-(w_ @ x_vec)))
    return -label * np.log(p) - (1 - label) * np.log(1 - p)


p_hat = 1 / (1 + np.exp(-(w_vec @ x_vec)))
assert np.allclose(numeric_gradient(logistic_loss, w_vec), (p_hat - label) * x_vec, atol=1e-6)


# Softmax + cross-entropy: gradient with respect to the logits = p - y.
def softmax(logits):
    shifted = np.exp(logits - logits.max())
    return shifted / shifted.sum()


logits = np.array([2.0, 1.0, -1.0])
one_hot = np.array([0.0, 1.0, 0.0])
cross_entropy = lambda z_: -np.sum(one_hot * np.log(softmax(z_)))
assert np.allclose(numeric_gradient(cross_entropy, logits), softmax(logits) - one_hot, atol=1e-6)
```

## Integrals in one section

The derivative breaks a function down into rates. The **integral** does the reverse: it accumulates a rate into a total.

**Intuition.** If a car's speed over time is $v(t)$, the distance covered between times $a$ and $b$ is the area under the speed curve. Slice the interval into thin strips of width $\Delta t$, treat the speed as constant on each, add up speed times time, and let the strips get thinner. The limit is the **definite integral**:

$$
\int_a^b f(x) \, dx = \lim_{n \to \infty} \sum_{i=1}^{n} f(x_i) \, \Delta x
$$

**The fundamental theorem of calculus** says that accumulating and differentiating are inverse operations. If $F$ is an **antiderivative** of $f$, meaning $F' = f$, then

$$
\int_a^b f(x) \, dx = F(b) - F(a).
$$

So you find areas by running the derivative rules backward.

| $f(x)$ | An antiderivative $F(x)$ |
|---|---|
| $x^n$, $\; n \ne -1$ | $\dfrac{x^{n+1}}{n + 1}$ |
| $\dfrac{1}{x}$ | $\ln \lvert x \rvert$ |
| $e^{kx}$ | $\dfrac{e^{kx}}{k}$ |
| $\cos x$, $\;\sin x$ | $\sin x$, $\;-\cos x$ |

**Worked examples.**

$$
\int_0^1 x^2 \, dx = \left[\frac{x^3}{3}\right]_0^1 = \frac13
\qquad\qquad
\int_0^\infty \lambda e^{-\lambda x} \, dx = \left[-e^{-\lambda x}\right]_0^\infty = 0 - (-1) = 1
$$

The second one confirms that the exponential density from the [probability chapter](./probability) has total area 1, as every density must.

**Where integrals show up in ML.** Almost always through probability. For a continuous random variable with density $f$:

- probabilities are areas: $P(a \le X \le b) = \int_a^b f(x) \, dx$;
- expectations are weighted integrals: $E[g(X)] = \int g(x) f(x) \, dx$;
- marginalizing out a variable is integrating over it: $f_X(x) = \int f(x, y) \, dy$.

In practice these integrals are rarely done by hand. They are approximated by **averages over samples** (the law of large numbers), which is what a mini-batch loss is: a sample estimate of an expected loss.

```python
def integrate(f, a, b, n=10_000):
    """Midpoint rule: a Riemann sum with n strips."""
    width = (b - a) / n
    return sum(f(a + (i + 0.5) * width) for i in range(n)) * width


assert math.isclose(integrate(lambda x: x ** 2, 0, 1), 1 / 3, rel_tol=1e-6)
rate = 2.0
assert math.isclose(integrate(lambda x: rate * math.exp(-rate * x), 0, 20), 1.0, rel_tol=1e-6)
# Mean of an exponential(2) variable: the integral of x f(x) is 1 / 2.
assert math.isclose(integrate(lambda x: x * rate * math.exp(-rate * x), 0, 20), 0.5, rel_tol=1e-6)
# The fundamental theorem: the integral of cos from 0 to 1 is sin(1) - sin(0).
assert math.isclose(integrate(math.cos, 0, 1), math.sin(1), rel_tol=1e-6)
```

## Taylor series: approximating functions with polynomials

The linear approximation $f(x + h) \approx f(x) + f'(x) h$ uses only the slope. Using the curvature as well gives a better fit, and continuing with higher derivatives gives the **Taylor series**:

$$
f(x + h) = f(x) + f'(x) \, h + \frac{f''(x)}{2!} h^2 + \frac{f'''(x)}{3!} h^3 + \cdots
$$

Each term matches one more derivative of $f$ at the point $x$. The factorials are there so that differentiating the polynomial $k$ times leaves exactly $f^{(k)}(x)$.

Series worth knowing (expanding around 0):

$$
\begin{aligned}
e^x &= 1 + x + \frac{x^2}{2!} + \frac{x^3}{3!} + \cdots \\
\ln(1 + x) &= x - \frac{x^2}{2} + \frac{x^3}{3} - \cdots \qquad (\lvert x \rvert < 1) \\
\frac{1}{1 - x} &= 1 + x + x^2 + x^3 + \cdots \qquad (\lvert x \rvert < 1)
\end{aligned}
$$

For small $x$, the first terms are excellent approximations: $e^{0.1} \approx 1 + 0.1 + 0.005 = 1.105$ (the true value is $1.10517\ldots$), and $\ln(1.1) \approx 0.1 - 0.005 = 0.095$ (true value $0.09531\ldots$). The rule $\ln(1 + x) \approx x$ is the reason a 1% change in a quantity is about a 0.01 change in its logarithm.

For a function of many variables, the expansion to second order uses the gradient and the Hessian:

$$
f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^{\top}\mathbf{h} + \tfrac12 \, \mathbf{h}^{\top} H \, \mathbf{h}
$$

This formula organizes the whole of the next chapter. **Gradient descent** trusts only the first-order term. **Newton's method** uses the second-order term as well. And the size of the second-order term, set by the Hessian's eigenvalues, determines how large a step can be before the first-order picture stops being trustworthy.

```python
assert math.isclose(1 + 0.1 + 0.1 ** 2 / 2, 1.105)
assert abs(math.exp(0.1) - 1.105) < 2e-4
assert abs(math.log(1.1) - 0.095) < 4e-4

taylor_exp = lambda x, terms: sum(x ** k / math.factorial(k) for k in range(terms))
assert math.isclose(taylor_exp(1.0, 15), math.e, rel_tol=1e-10)

# Second-order Taylor in two variables: f(x, y) = x^2 y + 3y around (2, 1).
hessian = np.array([[2 * 1.0, 2 * 2.0], [2 * 2.0, 0.0]])       # [[2y, 2x], [2x, 0]] at (2, 1)
step = np.array([0.05, -0.03])
first_order = f_xy(point) + grad @ step
second_order = first_order + 0.5 * step @ hessian @ step
exact = f_xy(point + step)
assert abs(exact - second_order) < abs(exact - first_order) < 0.01
```

## Common traps

- **Forgetting the inner derivative in the chain rule.** $\frac{d}{dx} e^{3x}$ is $3e^{3x}$, not $e^{3x}$. $\frac{d}{dx}(3x + 1)^2$ is $6(3x + 1)$, not $2(3x + 1)$.
- **Treating $f'(x) = 0$ as "minimum".** A zero derivative gives a critical point, which may be a minimum, a maximum or a saddle. Check the second derivative, or the Hessian's eigenvalues.
- **Thinking the gradient points toward the minimum.** It points in the direction of steepest ascent **at the current point**. The negative gradient is the steepest way down locally, which is generally not the direction of the minimum.
- **Confusing the gradient with the slope of a 1D graph.** The gradient is a vector in **input** space (one entry per parameter), not an arrow drawn on the surface.
- **Getting Jacobian shapes backwards.** Rows are outputs and columns are inputs: a function from $\mathbb{R}^n$ to $\mathbb{R}^m$ has an $m \times n$ Jacobian. When in doubt, check that the shapes in the chain-rule product match.
- **Assuming differentiability everywhere.** ReLU has a kink at 0 and $\lvert x \rvert$ has no derivative there. In practice frameworks pick a value (usually 0) at the kink, and it rarely matters.
- **Subtracting nearly equal numbers in finite differences.** If $h$ is too small, rounding error dominates. If it is too large, the approximation is poor. About $10^{-5}$ with central differences is a reasonable default in double precision.
- **Believing backpropagation is a different thing from the chain rule.** It is the chain rule, applied from the output backward, with intermediate results cached.
- **Taking the log of a sum as the sum of logs.** $\log(a + b) \ne \log a + \log b$. Logs turn **products** into sums.

## Explain it simply

Calculus is about two questions: "how fast is this changing right now?" and "how much has built up in total?".

The **derivative** answers the first. Your car's speedometer shows a derivative: it does not tell you how far you have gone, only how quickly your position is changing at this instant. A derivative of zero means "not changing right now", like a ball at the very top of its arc. The **integral** answers the second: the odometer adds up all those moment-by-moment speeds into a total distance. The two undo each other.

The **chain rule** says that when changes pass through several stages, the rates multiply. If each turn of the pedals turns the wheel 3 times, and each turn of the wheel moves the bike 2 meters, then each turn of the pedals moves the bike 6 meters.

A **gradient** is the derivative for something with many knobs. **The analogy:** you are standing on a hillside in thick fog and want to get down. You cannot see the valley, but you can feel the slope under your feet. The gradient is an arrow that points in the steepest uphill direction, and its length tells you how steep it is. To descend, take a step the opposite way, feel the slope again, and repeat. That is how a neural network learns: the "hill" is its error, the knobs are its weights, and each training step moves every weight a little in the direction that reduces the error.

**Backpropagation** is how the network works out the slope for millions of knobs at once. Think of a factory line where a defect is found at the end. You walk the line backward, asking each station "how much did you contribute to this?", and each station answers using only its own small piece of the process and what the station after it reported. One walk back through the line assigns responsibility to every station.

## Practice questions

1. Use the limit definition to find the derivative of $f(x) = 3x^2 + 1$.
2. Differentiate: (a) $x^3 e^x$; (b) $\ln(x^2 + 1)$; (c) $e^{-x^2}$.
3. Find and classify the critical points of $f(x) = x^3 - 12x$.
4. For $f(x, y) = x^2 + 3xy + y^2$, compute the gradient at $(1, 2)$. In which unit direction does $f$ increase fastest there, and how fast?
5. What is the Jacobian of $\mathbf{f}(\mathbf{x}) = A\mathbf{x} + \mathbf{b}$? What is the Jacobian of ReLU applied element by element?
6. For $L = (wx + b - y)^2$ with $x = 3$, $w = 2$, $b = 1$, $y = 10$, compute $\partial L / \partial w$ and $\partial L / \partial b$ with a forward and a backward pass.
7. Why does backpropagation run backward from the loss, instead of forward from each parameter?
8. Derive the gradient of the mean squared error $L(\mathbf{w}) = \frac{1}{n} \lVert X\mathbf{w} - \mathbf{y} \rVert^2$ and state the equation its minimizer satisfies.
9. Why do deep networks with sigmoid activations suffer from vanishing gradients?
10. Compute $\int_0^2 (3x^2 + 1) \, dx$. Then use a first-order Taylor approximation to estimate $\sqrt{4.1}$.

::: details Answers
1. $\dfrac{3(x + h)^2 + 1 - (3x^2 + 1)}{h} = \dfrac{6xh + 3h^2}{h} = 6x + 3h \to 6x$.
2. (a) Product rule: $3x^2 e^x + x^3 e^x = x^2 e^x (3 + x)$. (b) Chain rule: $\dfrac{2x}{x^2 + 1}$. (c) Chain rule: $-2x \, e^{-x^2}$.
3. $f'(x) = 3x^2 - 12 = 3(x - 2)(x + 2)$, zero at $x = \pm 2$. $f''(x) = 6x$. At $x = 2$: $f'' = 12 > 0$, a local minimum with $f(2) = -16$. At $x = -2$: $f'' = -12 < 0$, a local maximum with $f(-2) = 16$.
4. $\nabla f = (2x + 3y, \; 3x + 2y) = (8, 7)$ at $(1, 2)$. The direction of fastest increase is the gradient direction, $(8, 7) / \sqrt{113}$, and the rate is the gradient's length, $\sqrt{113} \approx 10.63$.
5. The Jacobian of $A\mathbf{x} + \mathbf{b}$ is $A$ (the constant $\mathbf{b}$ contributes nothing). The Jacobian of element-wise ReLU is a diagonal matrix with entry 1 where the input is positive and 0 where it is negative.
6. Forward: prediction $= 2 \cdot 3 + 1 = 7$, error $= 7 - 10 = -3$, $L = 9$. Backward: $\partial L / \partial(\text{prediction}) = 2 \cdot (-3) = -6$, so $\partial L / \partial w = -6 \cdot x = -18$ and $\partial L / \partial b = -6$.
7. There is one output (the loss) and many parameters. Going backward from the single output computes the gradient with respect to **every** parameter in one pass, reusing shared intermediate gradients. Going forward would need a separate pass for each parameter.
8. By the identity for $\lVert A\mathbf{x} - \mathbf{b} \rVert^2$: $\nabla L = \frac{2}{n} X^{\top}(X\mathbf{w} - \mathbf{y})$. Setting it to zero gives the normal equations $X^{\top}X\mathbf{w} = X^{\top}\mathbf{y}$.
9. The chain rule multiplies one activation derivative per layer, and the sigmoid's derivative is at most $\frac14$ (and near 0 when the unit saturates). The product over many layers shrinks geometrically, so early layers receive almost no gradient and learn very slowly.
10. $\left[x^3 + x\right]_0^2 = 8 + 2 = 10$. For the square root: $f(x) = \sqrt{x}$, $f'(x) = \dfrac{1}{2\sqrt{x}}$, so $\sqrt{4.1} \approx 2 + \dfrac{1}{4} \cdot 0.1 = 2.025$ (true value $2.02485\ldots$).
:::

```python
def test_practice_answers():
    assert math.isclose(numeric_derivative(lambda x: 3 * x ** 2 + 1, 2.0), 12.0, rel_tol=1e-8)
    t = 1.3
    assert math.isclose(numeric_derivative(lambda x: x ** 3 * math.exp(x), t), t ** 2 * math.exp(t) * (3 + t), rel_tol=1e-7)
    assert math.isclose(numeric_derivative(lambda x: math.log(x ** 2 + 1), t), 2 * t / (t ** 2 + 1), rel_tol=1e-7)
    assert math.isclose(numeric_derivative(lambda x: math.exp(-x ** 2), t), -2 * t * math.exp(-t ** 2), rel_tol=1e-7)

    cubic = lambda x: x ** 3 - 12 * x
    assert abs(numeric_derivative(cubic, 2.0)) < 1e-6 and abs(numeric_derivative(cubic, -2.0)) < 1e-6
    assert (cubic(2.0), cubic(-2.0)) == (-16.0, 16.0)

    g2 = numeric_gradient(lambda p: p[0] ** 2 + 3 * p[0] * p[1] + p[1] ** 2, [1.0, 2.0])
    assert np.allclose(g2, [8.0, 7.0]) and np.isclose(np.linalg.norm(g2), 113 ** 0.5)

    sq_loss = lambda w_, b_: (w_ * 3 + b_ - 10) ** 2
    assert math.isclose(numeric_derivative(lambda w_: sq_loss(w_, 1.0), 2.0), -18.0, rel_tol=1e-7)
    assert math.isclose(numeric_derivative(lambda b_: sq_loss(2.0, b_), 1.0), -6.0, rel_tol=1e-7)

    assert math.isclose(integrate(lambda x: 3 * x ** 2 + 1, 0, 2), 10.0, rel_tol=1e-6)
    assert abs(math.sqrt(4.1) - 2.025) < 2e-4
```

## Further reading

- [OpenStax, *Calculus Volume 1*](https://openstax.org/details/books/calculus-volume-1) (CC BY-NC-SA): limits, derivatives, applications of derivatives and the definite integral.
- [OpenStax, *Calculus Volume 2*](https://openstax.org/details/books/calculus-volume-2) (CC BY-NC-SA): integration techniques, sequences and series, Taylor series.
- [OpenStax, *Calculus Volume 3*](https://openstax.org/details/books/calculus-volume-3) (CC BY-NC-SA): partial derivatives, gradients, directional derivatives and multiple integrals.
- [MIT OpenCourseWare 18.01SC, Single Variable Calculus](https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/) and [18.02SC, Multivariable Calculus](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/): full courses with lecture videos and solved problems.
- [Parr and Howard, "The Matrix Calculus You Need For Deep Learning"](https://arxiv.org/abs/1802.01528): a careful derivation of Jacobians and the vector chain rule for neural networks.
- [Deisenroth, Faisal and Ong, *Mathematics for Machine Learning*](https://mml-book.github.io/), chapter 5 (Vector Calculus): gradients, Jacobians, backpropagation and automatic differentiation.
- [3Blue1Brown, *Essence of Calculus*](https://www.3blue1brown.com/topics/calculus): visual intuition for derivatives, the chain rule, integrals and Taylor series.
