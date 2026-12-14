---
title: "Numerical methods"
description: "Floating-point error, root finding, interpolation, numerical derivatives and integrals, Monte Carlo, ODE solvers, stiffness and diffusion sampling."
---

# Numerical methods

**Numerical methods** are algorithms that compute approximate answers to continuous mathematical problems (roots, derivatives, integrals, differential equations) using a finite number of arithmetic operations, together with an estimate of how wrong the answer can be. Most of the continuous mathematics a computer does, from training a network to drawing a sample from a diffusion model, is one of these methods.

## Where this fits

Calculus hands you exact objects: a derivative is a limit, an integral is a limit, the solution of a differential equation is a whole function. A computer can do none of those. It can add, subtract, multiply and divide a finite number of times, on numbers that carry about 16 digits. Numerical analysis is the study of how to get from the second world to the first with an error you can predict and control.

This chapter assumes derivatives, integrals and Taylor series from [Calculus for ML](./calculus), since nearly every error estimate below is a Taylor series with the first neglected term kept as the error. It uses eigenvalues and condition numbers from [Linear algebra for ML](./linear-algebra), whose section on [numerical linear algebra](./linear-algebra#numerical-linear-algebra-solving-systems-on-a-real-computer) covers LU, QR, Cholesky and power iteration. Nothing from there is repeated here: this chapter covers the numerical methods that are **not** linear algebra. The bit-level layout of floats is in [Mixed precision and numerics](../gpu-performance/mixed-precision), and [Optimization basics](./optimization) is the closest neighbor, because gradient descent turns out to be one of the differential-equation solvers derived below.

The payoff for machine learning is concrete. Stable softmax and log-sum-exp are floating-point techniques. The learning-rate limit of gradient descent is the stability limit of Euler's method. A residual network is a discretized differential equation. And [sampling from a diffusion or flow-matching model](../deep-learning/generative-models) is solving an ODE, where the choice of solver decides whether an image costs 1,000 network evaluations or 20.

## Approximating with a known error

A numerical method is judged by two things: how much work it does and how large its error is. The error comes from three places, and it pays to keep them apart because they have different cures.

**Rounding error** comes from the machine. Every stored number and every arithmetic result is rounded to the nearest representable float. One rounding is tiny (a relative error near $10^{-16}$), but an algorithm can amplify it.

**Truncation error** comes from the method. A method replaces an infinite process with a finite one: a limit $h \to 0$ with a small fixed $h$, an infinite series with its first terms, a curve with straight pieces. Truncation error is what that replacement costs, and it would exist even on a machine with infinitely many digits.

**Conditioning** comes from the problem itself. A problem is **ill-conditioned** when a small change in its input produces a large change in its exact answer. No algorithm can repair that, because the input was already rounded on its way in. For a function of one variable, the **relative condition number**

$$
\kappa(x) = \left\lvert \frac{x\, f'(x)}{f(x)} \right\rvert
$$

says how many times a relative error in $x$ is magnified in $f(x)$. Take $f(x) = x - 1$ near $x = 1.0001$: $\kappa \approx 10^4$, so an input known to 16 digits gives an output good to only 12. The matrix version of the same idea is the [condition number of a linear system](./linear-algebra#the-condition-number-when-no-algorithm-can-save-you).

Conditioning belongs to the problem and **stability** belongs to the algorithm. A stable algorithm adds no more error than the conditioning already forces. An unstable algorithm loses digits on a problem that was perfectly well-conditioned, and the next section has a famous example.

### Order of accuracy, and how to measure it

Most methods have a knob $h$: a step size, a panel width, a grid spacing. Smaller $h$ means more work and less truncation error. A method has **order of accuracy** $p$ when its error behaves like

$$
\text{error} \approx C\, h^{p}
$$

for small $h$, written $O(h^p)$. The constant $C$ depends on the problem, but $p$ belongs to the method, and it is the single most useful number to know about it. With $p = 1$, ten times the work buys one more digit. With $p = 4$ it buys four.

The order is also something you can **measure**, which makes it the best debugging tool in numerical code. Halve $h$ and the error should fall by a factor of $2^p$:

$$
\frac{\text{error}(h)}{\text{error}(h/2)} \approx 2^{p}, \qquad p \approx \log_2 \frac{\text{error}(h)}{\text{error}(h/2)} .
$$

A ratio of 2 means first order, 4 means second, 16 means fourth. If you implement a fourth-order method and measure a ratio of 2, there is a bug, even if the answers look plausible. Every method in this chapter is checked this way.

```python
import cmath
import math
import sys

import numpy as np


def observed_order(err_coarse, err_fine):
    """The order p implied by the errors at step h and at step h / 2."""
    return math.log2(err_coarse / err_fine)


assert observed_order(0.08, 0.04) == 1.0          # error halves: first order
assert observed_order(0.08, 0.005) == 4.0         # error falls 16 times: fourth order
```

## Floating point: what you need here

[Mixed precision and numerics](../gpu-performance/mixed-precision#how-a-float-stores-a-number) explains the bit layout. Three consequences matter for this chapter.

1. **Finite precision.** A 64-bit float keeps 53 significant bits, about 16 decimal digits. **Machine epsilon** is the gap between 1 and the next float, $\varepsilon = 2^{-52} \approx 2.2 \times 10^{-16}$. Every operation returns the float nearest the true result, a relative error of at most $\varepsilon / 2$.
2. **Precision is relative.** Floats near $10^{8}$ are about $1.5 \times 10^{-8}$ apart, and floats near $10^{16}$ are 2 apart. Adding 1 to $10^{16}$ changes nothing.
3. **Most decimals are not representable.** In binary, 0.1 is a repeating fraction, so the stored value is slightly off, and `0.1 + 0.2` is not the float nearest 0.3.

```python
EPS = sys.float_info.epsilon
assert EPS == 2.0 ** -52
assert 1.0 + EPS > 1.0 and 1.0 + EPS / 2 == 1.0       # half an epsilon rounds away
assert 1e16 + 1.0 == 1e16                             # absorbed: the gap up there is 2
assert 0.1 + 0.2 != 0.3
assert abs((0.1 + 0.2) - 0.3) < 1e-16                 # off by one unit in the last place
```

### Why exact float comparison fails

Two computations that are equal on paper round differently, so `==` between computed floats tests whether the rounding errors happened to match. Compare with a tolerance instead, and make the tolerance **relative** (scaled by the size of the numbers) with an absolute floor for values near zero. That is what `math.isclose` and `np.allclose` do.

```python
assert math.isclose(0.1 + 0.2, 0.3)                       # default relative tolerance 1e-9
assert not math.isclose(1e-12, 0.0)                       # relative tolerance is useless at zero ...
assert math.isclose(1e-12, 0.0, abs_tol=1e-9)             # ... so give an absolute floor there
assert 0.1 * 3 != 0.3 and math.isclose(0.1 * 3, 0.3)
```

Exact comparison is fine when no arithmetic produced the value: checking for a sentinel you assigned, or for integers stored in floats (exact up to $2^{53}$).

### Catastrophic cancellation

Multiplication and division are harmless: relative errors add. The dangerous operation is **subtracting two nearly equal numbers**. The leading digits cancel, and what remains is built from the trailing digits, which were the rounding errors. The subtraction itself is exact. It just promotes old errors from the sixteenth digit to the first. This is called **catastrophic cancellation**.

**Worked example: the quadratic formula.** Solve $x^2 + 10^8 x + 1 = 0$. The roots are very close to $-10^{8}$ and $-10^{-8}$ (their product must be $c/a = 1$). The textbook formula for the small one is

$$
x = \frac{-b + \sqrt{b^2 - 4ac}}{2a} = \frac{-10^{8} + \sqrt{10^{16} - 4}}{2}.
$$

The square root is $10^8 - 2 \times 10^{-8}$ to many digits. But floats near $10^8$ are $1.49 \times 10^{-8}$ apart, so the closest the machine can get is $10^8 - 1.49 \times 10^{-8}$. Subtracting $10^8$ leaves $-1.49 \times 10^{-8}$, and halving gives $-7.45 \times 10^{-9}$. The true root is $-10^{-8}$: the answer is wrong by 25%, on a problem whose condition number is about 1.

The cure is to never perform the subtraction. One of the two roots always adds numbers of the same sign, so compute that one, then get the other from the product of the roots, $x_1 x_2 = c/a$:

$$
q = -\tfrac12\left(b + \operatorname{sign}(b)\sqrt{b^2 - 4ac}\right), \qquad x_1 = \frac{q}{a}, \qquad x_2 = \frac{c}{q}.
$$

```python
def quadratic_naive(a, b, c):
    d = math.sqrt(b * b - 4 * a * c)
    return (-b + d) / (2 * a), (-b - d) / (2 * a)


def quadratic_stable(a, b, c):
    d = math.sqrt(b * b - 4 * a * c)
    q = -(b + math.copysign(d, b)) / 2        # b and sign(b) * d have the same sign: no cancellation
    return c / q, q / a


small_naive, big_naive = quadratic_naive(1.0, 1e8, 1.0)
small_stable, big_stable = quadratic_stable(1.0, 1e8, 1.0)
assert big_naive == big_stable == -1e8
assert abs(small_naive - (-1e-8)) / 1e-8 > 0.25           # a quarter of the answer is wrong
assert math.isclose(small_stable, -1e-8, rel_tol=1e-15)   # full precision
```

The same pattern, **rewrite the formula so the nearly equal quantities never meet**, explains several library functions that look redundant.

**log1p and expm1.** For tiny $x$, computing $\ln(1 + x)$ first forms $1 + x$, which rounds away most of the digits of $x$ before the logarithm sees it. With $x = 10^{-10}$, only about 6 digits of $x$ survive inside $1 + x$, and `math.log(1 + x)` is wrong in the eighth digit. `math.log1p(x)` computes $\ln(1 + x)$ directly from $x$ (in effect from the series $x - x^2/2 + \cdots$) and keeps all 16. `math.expm1(x)` does the same for $e^x - 1$, which otherwise subtracts two numbers that agree to ten digits. These show up in ML whenever a probability is close to 0 or 1: $\log(1 - p)$ for small $p$ should be `log1p(-p)`.

```python
tiny = 1e-10
exact_log1p = tiny - tiny ** 2 / 2                        # the series, accurate to 1e-30 here
assert abs(math.log(1 + tiny) - exact_log1p) / exact_log1p > 1e-8
assert abs(math.log1p(tiny) - exact_log1p) / exact_log1p < 1e-15
assert abs((math.exp(tiny) - 1) - tiny) / tiny > 1e-8
assert abs(math.expm1(tiny) - (tiny + tiny ** 2 / 2)) / tiny < 1e-15
assert math.log(1 + 1e-17) == 0.0 and math.log1p(1e-17) == 1e-17
```

**Log-sum-exp and softmax.** The quantity $\log \sum_i e^{z_i}$ appears in every cross-entropy loss. Computed as written it fails for a different reason, range instead of precision: $e^{1000}$ overflows to infinity and $e^{-1000}$ underflows to zero, although the answer itself is an ordinary number near $\max_i z_i$. Factor the largest term out first. With $m = \max_i z_i$,

$$
\log \sum_i e^{z_i} = m + \log \sum_i e^{z_i - m}.
$$

Now every exponent is at most 0, so nothing overflows, and the largest term is exactly $e^0 = 1$, so the sum cannot underflow to zero. Softmax uses the same identity: subtracting a constant from every logit leaves $e^{z_i} / \sum_j e^{z_j}$ unchanged, because the factor $e^{-m}$ cancels between top and bottom. That is why every softmax implementation subtracts the maximum first. It changes nothing mathematically and removes the overflow. ([Mixed precision](../gpu-performance/mixed-precision#numerically-fragile-spots) shows the same failure at much smaller logits in 16-bit floats.)

```python
def logsumexp(z):
    m = np.max(z)
    return m + np.log(np.sum(np.exp(z - m)))


def softmax(z):
    e = np.exp(z - np.max(z))
    return e / e.sum()


big_logits = np.array([1000.0, 999.0, 998.0])
with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
    assert np.isinf(np.log(np.sum(np.exp(big_logits))))               # naive: overflow
    assert np.isnan(np.exp(big_logits) / np.sum(np.exp(big_logits))).all()   # inf / inf
    assert np.isinf(np.log(np.sum(np.exp(-big_logits))))              # naive: log(0)
assert math.isclose(logsumexp(big_logits), 1000 + math.log(1 + math.exp(-1) + math.exp(-2)))
assert math.isclose(logsumexp(-big_logits), -998 + math.log(1 + math.exp(-1) + math.exp(-2)))
assert np.allclose(softmax(big_logits), softmax(np.array([2.0, 1.0, 0.0])))   # shift invariance
```

### Summation error and Kahan summation

Adding many numbers accumulates one rounding error per addition, and the errors get worse as the running total grows, because each small term is rounded to the spacing of the large total. Adding 0.1 a million times in a loop is off in the eleventh digit.

**Kahan summation** (compensated summation) carries a second variable holding the low-order bits that the last addition threw away, and feeds them back into the next term. The line `(t - total) - y` looks as if it should be zero. In exact arithmetic it would be. In floating point, `t - total` recovers what was actually added to the total, and subtracting what should have been added leaves exactly the rounding error.

```python
def kahan_sum(values):
    total = 0.0
    lost = 0.0                      # running estimate of the low-order bits lost so far
    for x in values:
        y = x - lost                # put back what the previous addition dropped
        t = total + y               # big + small: low bits of y are rounded away here
        lost = (t - total) - y      # (what was added) - (what should have been added)
        total = t
    return total


tenths = [0.1] * 1_000_000
naive_total = 0.0
for x in tenths:
    naive_total += x
exact_total = math.fsum(tenths)                           # correctly rounded sum
assert abs(naive_total - exact_total) > 1e-6              # about 1.3e-6 off
assert kahan_sum(tenths) == exact_total                   # compensated: no error at all here
assert abs(float(np.sum(np.array(tenths))) - exact_total) < 1e-9
```

Kahan summation costs four additions per term instead of one, with $O(1)$ extra memory. The last assert shows a cheaper middle ground: `np.sum` uses **pairwise summation**, which adds the two halves of the array separately and recursively, so that numbers of similar size meet each other. Its error grows like $\log n$ instead of $n$ at no extra cost. Python's `math.fsum` returns the correctly rounded result. Loss accumulators over millions of examples and long running means are where this matters in practice.

## Root finding

Many problems reduce to: find $x$ with $f(x) = 0$. Where does a trajectory hit the ground, what interest rate makes two cash flows equal, which $y$ satisfies an implicit equation. A solution is called a **root**. There is rarely a formula, so every method here is an iteration that improves a guess.

The speed of an iteration is described by its **order of convergence**. Write $e_k$ for the error after $k$ steps. If

$$
e_{k+1} \approx C\, e_k^{\,p},
$$

the iteration converges with order $p$. With $p = 1$ and $C < 1$ (**linear convergence**) each step multiplies the error by a constant, gaining a fixed number of digits per step. With $p = 2$ (**quadratic convergence**) each step squares the error, **doubling** the number of correct digits. This is a different use of the word "order" from the $h^p$ of the last section: there the knob was a step size, here it is the iteration count.

### Bisection: guaranteed and linear

If $f$ is continuous and $f(a)$ and $f(b)$ have opposite signs, the graph must cross zero somewhere between them (the intermediate value theorem). **Bisection** evaluates the midpoint, keeps the half whose endpoints still have opposite signs, and repeats. The interval containing the root halves every step, so after $k$ steps the error is at most $(b - a) / 2^{k+1}$.

This is linear convergence with $C = \tfrac12$: one binary digit per step, about 3.3 steps per decimal digit, whatever the function looks like. From an interval of width 1 it takes 40 steps to reach $10^{-12}$. It is [binary search](../dsa/binary-search) on a continuous domain. It cannot fail, and it needs nothing but the sign of $f$. Its weaknesses are that it is slow, it needs a starting bracket, and it does not generalize beyond one dimension.

```python
def bisection(f, a, b, tol=1e-12):
    """Root of a continuous f on [a, b] with f(a), f(b) of opposite sign. O(log((b - a) / tol)) evaluations."""
    fa = f(a)
    assert fa * f(b) < 0, "need a sign change"
    steps = 0
    while b - a > tol:
        mid = (a + b) / 2
        fm = f(mid)
        if fa * fm <= 0:
            b = mid
        else:
            a, fa = mid, fm
        steps += 1
    return (a + b) / 2, steps


ROOT2 = math.sqrt(2.0)
root, n_bisect = bisection(lambda x: x * x - 2, 1.0, 2.0)
assert abs(root - ROOT2) < 1e-12
assert n_bisect == 40                                     # ceil(log2(1 / 1e-12))
```

### Newton's method

Bisection uses only the sign of $f$. Newton's method uses its value and its slope. Near the current guess $x_k$, replace the curve by its tangent line, which is the [best linear approximation](./calculus#the-derivative-is-the-best-linear-approximation):

$$
f(x) \approx f(x_k) + f'(x_k)\,(x - x_k).
$$

The line is easy to solve. Setting the right side to zero gives the next guess:

$$
x_{k+1} = x_k - \frac{f(x_k)}{f'(x_k)}.
$$

<figure>
<svg viewBox="0 0 360 215" width="360" role="img" aria-label="The curve x squared minus 2 with two Newton steps. From x0 = 3 the tangent line hits the axis at x1 = 1.83, and the tangent there hits the axis at x2 = 1.46, close to the root at 1.414.">
  <g fill="none" stroke="currentColor">
    <path d="M20 170 H345" stroke-width="1"/>
    <polyline stroke-width="1.8" points="30.0,193.8 37.5,191.7 45.0,189.4 52.5,187.0 60.0,184.5 67.5,181.8 75.0,179.0 82.5,176.1 90.0,173.0 97.5,169.8 105.0,166.5 112.5,163.0 120.0,159.4 127.5,155.7 135.0,151.9 142.5,147.9 150.0,143.8 157.5,139.5 165.0,135.1 172.5,130.6 180.0,126.0 187.5,121.2 195.0,116.3 202.5,111.2 210.0,106.0 217.5,100.7 225.0,95.3 232.5,89.7 240.0,84.0 247.5,78.2 255.0,72.2 262.5,66.1 270.0,59.8 277.5,53.5 285.0,47.0 292.5,40.3 300.0,33.6 307.5,26.7 315.0,19.7 322.5,12.5 330.0,5.2"/>
    <path d="M303.9 30.0 L151.7 170" stroke-width="1.1"/>
    <path d="M151.7 170 V142.8" stroke-width="1" stroke-dasharray="4 3"/>
    <path d="M151.7 142.8 L103.3 170" stroke-width="1.1"/>
    <path d="M103.3 170 V167.2" stroke-width="1" stroke-dasharray="4 3"/>
    <path d="M303.9 170 V30.0" stroke-width="1" stroke-dasharray="4 3"/>
    <circle cx="97.1" cy="170" r="4" stroke-width="1.2"/>
  </g>
  <g fill="currentColor">
    <circle cx="303.9" cy="30.0" r="3"/>
    <circle cx="151.7" cy="142.8" r="3"/>
    <circle cx="103.3" cy="167.2" r="3"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="303.9" y="188">x₀</text>
    <text x="151.7" y="188">x₁</text>
    <text x="109.3" y="188">x₂</text>
    <text x="67.1" y="160">root</text>
    <text x="205" y="60">tangent at x₀</text>
    <text x="150" y="20">f(x) = x² − 2</text>
    <text x="180" y="208">each tangent is followed down to the axis</text>
  </g>
</svg>
<figcaption>Newton's method on f(x) = x² − 2 from x₀ = 3. Each step slides down the tangent to the axis, then goes back up to the curve. Two steps reach 1.46, and the open circle marks the root at 1.414.</figcaption>
</figure>

**Worked example.** Take $f(x) = x^2 - 2$, whose positive root is $\sqrt 2 = 1.41421356\ldots$ The update simplifies to $x_{k+1} = \tfrac12 (x_k + 2/x_k)$, the ancient Babylonian square-root rule. From $x_0 = 1$:

| Step | $x_k$ | Error | Correct digits |
|---|---|---|---|
| 0 | 1 | $4.1 \times 10^{-1}$ | 0 |
| 1 | 1.5 | $8.6 \times 10^{-2}$ | 1 |
| 2 | 1.41666667 | $2.5 \times 10^{-3}$ | 3 |
| 3 | 1.41421569 | $2.1 \times 10^{-6}$ | 6 |
| 4 | 1.41421356237469 | $1.6 \times 10^{-12}$ | 12 |
| 5 | 1.41421356237310 | below $10^{-16}$ | all 16 |

The number of correct digits doubles each step. Five steps did what bisection needs over fifty for.

**Why it is quadratic.** Let $r$ be the root. Expand $f$ around $x_k$ to second order and evaluate at $r$, where $f(r) = 0$:

$$
0 = f(x_k) + f'(x_k)(r - x_k) + \tfrac12 f''(\xi)(r - x_k)^2
$$

for some $\xi$ between $x_k$ and $r$. Divide by $f'(x_k)$ and recognize $x_{k+1} = x_k - f(x_k)/f'(x_k)$:

$$
x_{k+1} - r = \frac{f''(\xi)}{2 f'(x_k)}\,(x_k - r)^2 .
$$

The new error is the old error **squared** times a constant near $f''(r) / (2 f'(r))$. For $x^2 - 2$ that constant is $2 / (2 \cdot 2\sqrt2) = 0.354$, and the code checks it. The derivation also shows what can go wrong: it needs $f'(r) \ne 0$, and it only helps once the error is small enough that squaring it makes it smaller.

```python
def newton(f, df, x, steps):
    """Newton iterates x_0 .. x_steps. One evaluation of f and one of f' per step."""
    xs = [x]
    for _ in range(steps):
        x = x - f(x) / df(x)
        xs.append(x)
    return xs


newton_xs = newton(lambda x: x * x - 2, lambda x: 2 * x, 1.0, 5)
newton_err = [abs(x - ROOT2) for x in newton_xs]
assert newton_xs[1] == 1.5 and abs(newton_xs[2] - 17 / 12) < 1e-15
assert newton_err[4] < 1e-11 and newton_err[5] < 1e-15
# Quadratic convergence: e_{k+1} / e_k^2 approaches f''(r) / (2 f'(r)) = 1 / (2 sqrt 2).
assert abs(newton_err[4] / newton_err[3] ** 2 - 1 / (2 * ROOT2)) < 0.01
```

**How it fails.** Newton's guarantee is local: it holds only near the root.

- **Divergence from a poor start.** On $f(x) = \arctan x$ (root at 0) the curve flattens out, so a tangent taken far from the root shoots past it. From $x_0 = 1.5$ the iterates are $-1.69,\ 2.32,\ -5.11,\ 32.3$: each lands farther away.
- **Cycles.** On $f(x) = x^3 - 2x + 2$ from $x_0 = 0$ the iterates go $0, 1, 0, 1, \ldots$ forever.
- **Zero slope.** If $f'(x_k) = 0$ the tangent is horizontal and never meets the axis. A nearly flat tangent sends the next guess far away.
- **Repeated roots.** If $f'(r) = 0$ as well (the curve touches the axis without crossing, as $x^2$ does at 0), the convergence drops to linear. On $x^2$ every step just halves $x$.

Production root finders therefore combine the two ideas: keep a bracket as bisection does, try a fast step, and fall back to bisecting whenever the fast step leaves the bracket. Brent's method, the default in most libraries, is of this kind.

```python
diverging = newton(math.atan, lambda x: 1 / (1 + x * x), 1.5, 4)
assert [abs(x) for x in diverging] == sorted(abs(x) for x in diverging) and abs(diverging[-1]) > 30
assert newton(lambda x: x ** 3 - 2 * x + 2, lambda x: 3 * x * x - 2, 0.0, 4) == [0.0, 1.0, 0.0, 1.0, 0.0]
assert newton(lambda x: x * x, lambda x: 2 * x, 1.0, 5)[-1] == 1 / 32     # double root: only linear
```

### The secant method

Newton needs $f'$, which may be unavailable or expensive. The **secant method** replaces the tangent with the line through the last two iterates, whose slope is a finite-difference estimate of the derivative:

$$
x_{k+1} = x_k - f(x_k)\,\frac{x_k - x_{k-1}}{f(x_k) - f(x_{k-1})}.
$$

Its order of convergence is the golden ratio, $p = (1 + \sqrt5)/2 \approx 1.618$: slower than Newton per step, but each step costs one function evaluation instead of a function and a derivative. Per evaluation it is often the faster of the two. It has the same failure modes as Newton.

```python
def secant(f, x0, x1, steps):
    xs = [x0, x1]
    for _ in range(steps):
        f0, f1 = f(xs[-2]), f(xs[-1])
        if f1 == f0:
            break
        xs.append(xs[-1] - f1 * (xs[-1] - xs[-2]) / (f1 - f0))
    return xs


secant_err = [abs(x - ROOT2) for x in secant(lambda x: x * x - 2, 1.0, 2.0, 7)]
assert secant_err[-1] < 1e-15                             # 7 steps, 9 evaluations of f in total
# Order between linear and quadratic: log(e_{k+1}) / log(e_k) is near 1.618.
secant_orders = [math.log(secant_err[k + 1]) / math.log(secant_err[k]) for k in range(3, 6)]
assert all(1.5 < p < 1.9 for p in secant_orders)
```

### Fixed-point iteration and the contraction condition

A third way to see root finding: rewrite the equation as $x = g(x)$ and iterate $x_{k+1} = g(x_k)$. A solution is called a **fixed point** of $g$. Type any number into a calculator and press cosine repeatedly, and the display settles on $0.739085\ldots$, the solution of $x = \cos x$.

When does this converge? If $r = g(r)$, then by the mean value theorem

$$
x_{k+1} - r = g(x_k) - g(r) = g'(\xi)\,(x_k - r)
$$

for some $\xi$ between them. So if $\lvert g'(x) \rvert \le L < 1$ near $r$, every step shrinks the error by at least the factor $L$. Such a $g$ is called a **contraction**, and the iteration converges linearly at rate $\lvert g'(r) \rvert$. If $\lvert g'(r) \rvert > 1$ the fixed point repels and the iteration runs away from it. For cosine, $\lvert g'(r) \rvert = \sin(0.739) = 0.674$, so each press removes about a third of the error.

This one condition organizes the rest. Newton's method is the fixed-point iteration with $g(x) = x - f(x)/f'(x)$, and a short calculation gives $g'(r) = f(r) f''(r) / f'(r)^2 = 0$. A contraction factor of zero at the root is exactly why Newton is faster than linear. Gradient descent is a fixed-point iteration too, with $g(\theta) = \theta - \eta \nabla L(\theta)$, and the requirement that it be a contraction is the [learning-rate limit](./optimization#the-general-rule-the-limit-is-set-by-curvature). Value iteration in reinforcement learning is a contraction with factor equal to the discount $\gamma$.

```python
def fixed_point(g, x, steps):
    xs = [x]
    for _ in range(steps):
        x = g(x)
        xs.append(x)
    return xs


cos_xs = fixed_point(math.cos, 1.0, 80)
cos_root = cos_xs[-1]
assert abs(cos_root - math.cos(cos_root)) < 1e-13
cos_err = [abs(x - cos_root) for x in cos_xs[:30]]
# Linear convergence: the error ratio settles at |g'(r)| = sin(r).
assert abs(cos_err[21] / cos_err[20] - math.sin(cos_root)) < 1e-3
# x = 2 cos(x) has |g'| = 2 sin(1.03) = 1.71 at its fixed point: each step pushes the iterate away.
two_cos_root, _ = bisection(lambda x: x - 2 * math.cos(x), 1.0, 1.1)
repelled = fixed_point(lambda x: 2 * math.cos(x), two_cos_root + 1e-3, 5)
assert all(abs(repelled[k + 1] - two_cos_root) > 1.5 * abs(repelled[k] - two_cos_root) for k in range(5))
```

### Newton for systems

For $n$ equations in $n$ unknowns, $F(\mathbf{x}) = \mathbf{0}$, the tangent line becomes a tangent plane. The derivative is the [Jacobian matrix](./calculus#the-jacobian-the-derivative-of-a-vector-valued-function) $J$, the linearization is $F(\mathbf{x}_k) + J(\mathbf{x}_k)\,\boldsymbol{\delta} = \mathbf{0}$, and each step solves that linear system for the correction:

$$
J(\mathbf{x}_k)\,\boldsymbol{\delta} = -F(\mathbf{x}_k), \qquad \mathbf{x}_{k+1} = \mathbf{x}_k + \boldsymbol{\delta}.
$$

Convergence is still quadratic near a root where $J$ is invertible, and each step costs one Jacobian and one [linear solve](./linear-algebra#do-not-invert-factor-and-solve), $O(n^3)$ for a dense matrix. Minimizing a function means solving $\nabla f = \mathbf{0}$, and the Jacobian of the gradient is the Hessian, so [Newton's method as an optimizer](./optimization#newton-s-method-using-curvature) is this same iteration. The implicit differential-equation solvers later in this chapter run it inside every time step.

```python
def newton_system(F, J, x, steps=8):
    for _ in range(steps):
        x = x + np.linalg.solve(J(x), -F(x))
    return x


# Intersect the circle x^2 + y^2 = 4 with the hyperbola x y = 1.
circle_hyperbola = lambda v: np.array([v[0] ** 2 + v[1] ** 2 - 4, v[0] * v[1] - 1])
circle_hyperbola_jac = lambda v: np.array([[2 * v[0], 2 * v[1]], [v[1], v[0]]])
crossing = newton_system(circle_hyperbola, circle_hyperbola_jac, np.array([2.0, 0.5]))
assert np.allclose(circle_hyperbola(crossing), 0.0, atol=1e-14)
```

## Interpolation and approximation

**Interpolation** means building a function that passes exactly through given data points, so that it can be evaluated between them. It is how a lookup table becomes a function, how keyframes become motion, and (less obviously) the foundation of numerical differentiation and integration: both work by interpolating $f$ with something simple and then differentiating or integrating that instead.

### Polynomial interpolation

Through $n + 1$ points with distinct $x$ values there is exactly one polynomial of degree at most $n$: one line through two points, one parabola through three. The **Lagrange form** writes it down directly. For each node $x_i$ build the polynomial that equals 1 at $x_i$ and 0 at every other node,

$$
\ell_i(x) = \prod_{j \ne i} \frac{x - x_j}{x_i - x_j},
\qquad
p(x) = \sum_{i=0}^{n} y_i\, \ell_i(x).
$$

At $x_i$ every term but the $i$-th vanishes and $p(x_i) = y_i$. Uniqueness follows because the difference of two such polynomials would have degree at most $n$ and $n + 1$ roots, which forces it to be zero.

If the data come from a smooth function $f$, the error between the nodes is

$$
f(x) - p(x) = \frac{f^{(n+1)}(\xi)}{(n+1)!}\;\prod_{i=0}^{n} (x - x_i)
$$

for some $\xi$ in the interval. It looks like the next Taylor term, with the power $(x - a)^{n+1}$ replaced by a product over the nodes. Two things control it: how fast the derivatives of $f$ grow, and the size of the **node polynomial** $\prod (x - x_i)$, which depends only on where the nodes are.

### Runge's phenomenon

It seems obvious that more points and a higher degree should give a better fit. For equally spaced points this is false. The standard counterexample is the bell-shaped function $f(x) = 1 / (1 + 25x^2)$ on $[-1, 1]$:

| Degree | Max error, equally spaced nodes | Max error, Chebyshev nodes |
|---|---|---|
| 5 | 0.43 | 0.56 |
| 10 | 1.9 | 0.11 |
| 20 | 60 | 0.015 |
| 40 | about $10^{5}$ | 0.00029 |

With equally spaced nodes the interpolant matches the data perfectly and oscillates wildly between the nodes near the two ends of the interval, worse with every added point. This is **Runge's phenomenon**. The cause is in the error formula: for equally spaced nodes the node polynomial is far larger near the ends of the interval than in the middle, and this function's high derivatives grow fast enough for that to win.

There is a second, independent reason to avoid it. High-degree interpolation through equally spaced points amplifies noise in the data by a factor that grows exponentially with the degree. In the code below, noise of size 0.01 on 21 points becomes an error of about 30.

### Chebyshev nodes

The cure is to move the nodes. **Chebyshev nodes** are the projections onto the $x$-axis of points equally spaced around a semicircle:

$$
x_k = \cos\!\left(\frac{(2k + 1)\,\pi}{2n + 2}\right), \qquad k = 0, \ldots, n.
$$

They crowd toward the ends of the interval, which is exactly where the equally spaced interpolant misbehaved. Among all choices of $n + 1$ nodes on $[-1, 1]$ they make the maximum of the node polynomial as small as possible, $2^{-n}$. For $n = 20$ that is $9.5 \times 10^{-7}$ against $2.3 \times 10^{-4}$ for equal spacing. With these nodes, interpolation converges for every reasonably smooth function, and for functions like Runge's the error falls geometrically with the degree, as the right-hand column shows. The lesson generalizes: when you get to choose where to sample a function, equally spaced is rarely the best choice.

```python
def lagrange_eval(nodes, values, x):
    """Evaluate the interpolating polynomial at the points x. O(n^2) work per point."""
    x = np.asarray(x, dtype=float)
    total = np.zeros_like(x)
    for i in range(len(nodes)):
        basis = np.ones_like(x)
        for j in range(len(nodes)):
            if j != i:
                basis *= (x - nodes[j]) / (nodes[i] - nodes[j])
        total += values[i] * basis
    return total


def runge(x):
    return 1 / (1 + 25 * x * x)


def chebyshev_nodes(n):
    return np.cos((2 * np.arange(n + 1) + 1) * np.pi / (2 * n + 2))


FINE = np.linspace(-1, 1, 2001)


def interpolation_error(nodes):
    return np.max(np.abs(lagrange_eval(nodes, runge(nodes), FINE) - runge(FINE)))


three = np.array([-1.0, 0.0, 1.0])                        # parabola through 3 points of x^2 is x^2
assert np.allclose(lagrange_eval(three, three ** 2, FINE), FINE ** 2)

equal_err = [interpolation_error(np.linspace(-1, 1, n + 1)) for n in (5, 10, 20)]
cheb_err = [interpolation_error(chebyshev_nodes(n)) for n in (5, 10, 20)]
assert equal_err[0] < equal_err[1] < equal_err[2] and equal_err[2] > 50    # more points: worse
assert cheb_err[0] > cheb_err[1] > cheb_err[2] and cheb_err[2] < 0.02      # more points: better

node_poly_max = lambda nodes: max(abs(np.prod(x - nodes)) for x in FINE)
assert math.isclose(node_poly_max(chebyshev_nodes(20)), 2.0 ** -20, rel_tol=1e-3)
assert node_poly_max(np.linspace(-1, 1, 21)) > 200 * 2.0 ** -20
```

### Piecewise interpolation and splines

The other cure is to stop raising the degree. Keep the degree low and use many pieces.

**Piecewise-linear interpolation** connects consecutive points with straight segments (`np.interp`). On a segment of width $h$ the error formula with $n = 1$ gives an error of at most $\tfrac{h^2}{8} \max \lvert f'' \rvert$: second order, with no oscillation and no surprises. Its flaw is the corners. The slope jumps at every data point.

A **cubic spline** is a piecewise-cubic function through the data whose first and second derivatives are continuous at every data point. The name comes from the flexible strip of wood that draftsmen bent around pegs, which takes this shape. Each of the $n$ intervals has a cubic with 4 coefficients. Matching the data and the two derivatives at the interior points leaves two conditions free, usually spent at the ends. The **natural** spline sets the second derivative to zero at both ends. The unknowns can be taken to be the second derivatives $M_i$ at the nodes, and the continuity conditions become a tridiagonal linear system,

$$
h_{i-1} M_{i-1} + 2(h_{i-1} + h_i) M_i + h_i M_{i+1} = 6\left(\frac{y_{i+1} - y_i}{h_i} - \frac{y_i - y_{i-1}}{h_{i-1}}\right),
$$

which a banded solver handles in $O(n)$ time. A cubic spline is fourth-order accurate, $O(h^4)$, provided the end conditions match the function. The natural condition $f'' = 0$ is usually false for the true function, which degrades the accuracy near the ends to second order. The code shows both cases.

```python
def natural_cubic_spline(xn, yn):
    """Return s(x), the natural cubic spline through (xn, yn). Dense solve for brevity: O(n^3)."""
    n = len(xn) - 1
    h = np.diff(xn)
    A = np.zeros((n + 1, n + 1))
    rhs = np.zeros(n + 1)
    A[0, 0] = A[n, n] = 1.0                               # natural ends: M_0 = M_n = 0
    for i in range(1, n):
        A[i, i - 1], A[i, i], A[i, i + 1] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        rhs[i] = 6 * ((yn[i + 1] - yn[i]) / h[i] - (yn[i] - yn[i - 1]) / h[i - 1])
    M = np.linalg.solve(A, rhs)                           # second derivatives at the nodes

    def s(x):
        x = np.asarray(x, dtype=float)
        i = np.clip(np.searchsorted(xn, x) - 1, 0, n - 1)
        a, b = (xn[i + 1] - x) / h[i], (x - xn[i]) / h[i]
        return a * yn[i] + b * yn[i + 1] + ((a ** 3 - a) * M[i] + (b ** 3 - b) * M[i + 1]) * h[i] ** 2 / 6

    return s


def linear_interp_error(f, lo, hi, n):
    xn, grid = np.linspace(lo, hi, n + 1), np.linspace(lo, hi, 2001)
    return np.max(np.abs(np.interp(grid, xn, f(xn)) - f(grid)))


def spline_error(f, lo, hi, n):
    xn, grid = np.linspace(lo, hi, n + 1), np.linspace(lo, hi, 2001)
    return np.max(np.abs(natural_cubic_spline(xn, f(xn))(grid) - f(grid)))


# Piecewise linear is second order: halving h divides the error by 4.
assert abs(observed_order(linear_interp_error(np.sin, 0, np.pi, 20), linear_interp_error(np.sin, 0, np.pi, 40)) - 2) < 0.05
# sin has zero second derivative at 0 and pi, so the natural end condition is right: fourth order.
assert abs(observed_order(spline_error(np.sin, 0, np.pi, 10), spline_error(np.sin, 0, np.pi, 20)) - 4) < 0.1
# exp does not, and the mismatch at the ends leaves only second order.
assert abs(observed_order(spline_error(np.exp, 0, 1, 20), spline_error(np.exp, 0, 1, 40)) - 2) < 0.1
# No Runge phenomenon: 20 equal intervals give 0.003 where the degree-20 polynomial gave 60.
assert spline_error(runge, -1, 1, 20) < 0.005
```

**Where piecewise interpolation is used.** A [learning-rate schedule](./optimization#learning-rate-schedules) with linear warmup and piecewise-linear or cosine decay is a function defined by a few knots and interpolated between them. Animation systems store keyframes and fill the frames between with splines, so that motion has continuous velocity and acceleration instead of visible jerks. Fonts and vector graphics are outlines made of piecewise polynomial (Bézier) curves. Image resizing is two-dimensional interpolation: "bilinear" and "bicubic" are the piecewise-linear and piecewise-cubic rules applied along each axis. Positional-embedding tables are interpolated when a vision transformer is run at a new resolution.

### Least squares: fitting instead of interpolating

Interpolation trusts every data point completely. If the data are noisy, passing through every point means reproducing the noise, and a high-degree interpolant magnifies it. The alternative is to choose a simple model with **fewer** parameters than data points and ask for the best fit instead of an exact one: minimize the sum of squared residuals. That is [least squares](./linear-algebra#least-squares-solving-systems-with-no-exact-solution), and it is a linear-algebra problem (solved properly with [QR](./linear-algebra#qr-and-least-squares-done-properly), not by the normal equations).

```python
noise_rng = np.random.default_rng(0)
noisy_x = np.linspace(-1, 1, 21)
noisy_y = runge(noisy_x) + 0.01 * noise_rng.standard_normal(21)

through_every_point = lagrange_eval(noisy_x, noisy_y, FINE)          # degree 20, exact at the data
coeffs = np.polynomial.chebyshev.chebfit(noisy_x, noisy_y, 8)       # degree 8, least squares
smooth_fit = np.polynomial.chebyshev.chebval(FINE, coeffs)

assert np.max(np.abs(through_every_point - runge(FINE))) > 10        # noise of 0.01 became an error of 30
assert np.max(np.abs(smooth_fit - runge(FINE))) < 0.2
```

The fit is not perfect (a degree-8 polynomial cannot follow the sharp peak), but it is a hundred times closer than the interpolant. Choosing the degree is the [bias-variance tradeoff](../ml/supervised-learning#the-bias-variance-decomposition) in its simplest form: interpolation is the zero-training-error, high-variance extreme.

## Numerical differentiation

The [calculus chapter](./calculus#derivatives-by-computer-finite-differences) introduced finite differences as a way to check a gradient. This section explains how accurate they are and why there is a best step size, which is the cleanest example of truncation error and rounding error pulling in opposite directions.

### Forward and central differences

Taylor-expand $f$ around $x$:

$$
f(x + h) = f(x) + h f'(x) + \tfrac{h^2}{2} f''(x) + \tfrac{h^3}{6} f'''(x) + \cdots
$$

Solving for $f'(x)$ gives the **forward difference** and its truncation error:

$$
\frac{f(x + h) - f(x)}{h} = f'(x) + \tfrac{h}{2} f''(x) + \cdots \qquad \text{first order, } O(h).
$$

Now write the same expansion for $f(x - h)$, where the odd powers of $h$ flip sign, and subtract. The $f(x)$ terms and the $h^2$ terms cancel, leaving the **central difference**:

$$
\frac{f(x + h) - f(x - h)}{2h} = f'(x) + \tfrac{h^2}{6} f'''(x) + \cdots \qquad \text{second order, } O(h^2).
$$

Same number of function evaluations, one extra order of accuracy, bought by symmetry. This trick of arranging for error terms to cancel recurs throughout the chapter.

### The best step size

Truncation error says: make $h$ small. Rounding error says the opposite. The numerator $f(x + h) - f(x)$ subtracts two nearly equal numbers, each carrying a rounding error of about $\varepsilon \lvert f \rvert$. That absolute error survives the subtraction and is then divided by the small number $h$. So the total error of the forward difference is roughly

$$
E(h) \approx \underbrace{\tfrac{h}{2}\lvert f'' \rvert}_{\text{truncation}} + \underbrace{\frac{2\,\varepsilon\,\lvert f \rvert}{h}}_{\text{rounding}} .
$$

One term grows with $h$ and the other shrinks. Setting $dE/dh = 0$ gives the minimum:

$$
h^{*} = 2\sqrt{\frac{\varepsilon\,\lvert f \rvert}{\lvert f'' \rvert}} \approx \sqrt{\varepsilon} \approx 10^{-8},
\qquad
E(h^{*}) \approx 2\sqrt{\varepsilon\,\lvert f \rvert\,\lvert f'' \rvert} \approx 10^{-8}.
$$

**The best a forward difference can do in double precision is about 8 correct digits**, half of what the machine carries, and it gets there at $h \approx 10^{-8}$. For the central difference the truncation term is $\tfrac{h^2}{6}\lvert f''' \rvert$ and the rounding term is $\varepsilon \lvert f \rvert / h$, and the same calculation gives

$$
h^{*} = \left(\frac{3\,\varepsilon\,\lvert f \rvert}{\lvert f''' \rvert}\right)^{1/3} \approx \varepsilon^{1/3} \approx 10^{-5},
\qquad
E(h^{*}) \approx \varepsilon^{2/3} \approx 10^{-11}.
$$

Measured errors for the derivative of $e^x$ at $x = 1$ show the V shape. The error falls as $h$ shrinks, bottoms out near the predicted $h^*$, and then rises again as rounding takes over:

| $h$ | Forward difference error | Central difference error |
|---|---|---|
| $10^{-2}$ | $1.4 \times 10^{-2}$ | $4.5 \times 10^{-5}$ |
| $10^{-4}$ | $1.4 \times 10^{-4}$ | $4.5 \times 10^{-9}$ |
| $10^{-6}$ | $1.4 \times 10^{-6}$ | $1.6 \times 10^{-10}$ |
| $10^{-8}$ | $6.6 \times 10^{-9}$ | $6.6 \times 10^{-9}$ |
| $10^{-10}$ | $1.5 \times 10^{-6}$ | $6.7 \times 10^{-7}$ |
| $10^{-12}$ | $4.3 \times 10^{-4}$ | $2.1 \times 10^{-4}$ |

In single precision $\varepsilon \approx 10^{-7}$, so the best steps are near $3 \times 10^{-4}$ and $5 \times 10^{-3}$ and the best errors near $3 \times 10^{-4}$ and $2 \times 10^{-5}$. A gradient check written with $h = 10^{-8}$ in float32 measures pure noise.

```python
def forward_diff(f, x, h):
    return (f(x + h) - f(x)) / h


def central_diff(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)


fwd_err = lambda h: abs(forward_diff(math.exp, 1.0, h) - math.e)
ctr_err = lambda h: abs(central_diff(math.exp, 1.0, h) - math.e)

assert abs(observed_order(fwd_err(1e-2), fwd_err(5e-3)) - 1) < 0.05      # forward: first order
assert abs(observed_order(ctr_err(1e-2), ctr_err(5e-3)) - 2) < 0.05      # central: second order

# The V shape: the error is smallest near the predicted step and larger on both sides.
assert fwd_err(1e-8) < fwd_err(1e-4) and fwd_err(1e-8) < fwd_err(1e-12)
assert ctr_err(1e-5) < ctr_err(1e-2) and ctr_err(1e-5) < ctr_err(1e-9)
assert fwd_err(2 * math.sqrt(EPS)) < 1e-7                 # about 8 digits at best
assert ctr_err((3 * EPS) ** (1 / 3)) < 1e-10              # about 11 digits at best
```

### The complex-step trick

Rounding hurts finite differences only because of the subtraction. For a function built from operations that also work on complex numbers, there is a way to avoid subtracting at all. Step in the imaginary direction:

$$
f(x + ih) = f(x) + i h f'(x) - \tfrac{h^2}{2} f''(x) - i\,\tfrac{h^3}{6} f'''(x) + \cdots
$$

The derivative sits alone in the imaginary part, so

$$
f'(x) = \frac{\operatorname{Im} f(x + ih)}{h} + O(h^2).
$$

No two nearby numbers are subtracted, so $h$ can be made absurdly small ($10^{-20}$ works) and the result is accurate to machine precision. The price is that $f$ must be written with complex-safe operations (no `abs`, no comparisons on the value), and one evaluation still gives only one directional derivative.

```python
complex_step = lambda f, x, h=1e-20: f(complex(x, h)).imag / h
assert abs(complex_step(cmath.exp, 1.0) - math.e) < 1e-15            # all 16 digits

wiggly = lambda z: cmath.exp(z) / cmath.sqrt(cmath.sin(z) ** 3 + cmath.cos(z) ** 3)
reference = central_diff(lambda x: wiggly(x).real, 1.5, 1e-5)
assert abs(complex_step(wiggly, 1.5) - reference) < 1e-8
```

### Why automatic differentiation replaced all of this

Finite differences have two problems that no choice of $h$ fixes. They are **inexact**, limited to 8 or 11 digits. And they are **expensive**: a gradient with respect to $n$ parameters needs $n + 1$ function evaluations (or $2n$ for central differences), one perturbation per parameter. For a model with a billion parameters that is a billion forward passes for one gradient.

**Automatic differentiation** has neither problem. It applies the chain rule to the actual sequence of operations the program performed, so the result is exact up to ordinary rounding, with no step size to choose. In reverse mode ([backpropagation](../deep-learning/backpropagation#automatic-differentiation)) it produces the entire gradient of a scalar loss for a small constant multiple of the cost of **one** function evaluation, whatever $n$ is. The complex-step trick is a relative of forward-mode automatic differentiation: the imaginary part carries the derivative alongside the value. [Matrix calculus](./matrix-calculus) covers the rules those systems apply.

Finite differences survive in two roles. They are the standard independent **test** of a hand-written or automatic gradient (a [gradient check](../deep-learning/backpropagation#checking-the-gradients-numerically)), and they are the only option when the function is a black box, such as a simulator you cannot see inside.

## Numerical integration

Most integrals have no closed form: the Gaussian's $\int e^{-x^2} dx$ is the famous example. Numerical integration, also called **quadrature**, approximates $\int_a^b f(x)\,dx$ by a weighted sum of function values, $\sum_i w_i f(x_i)$. The rules differ only in where they sample and how they weight. The [calculus chapter](./calculus#integrals-in-one-section) used a midpoint Riemann sum without analyzing it. Here are the standard rules and where their accuracy comes from.

### Riemann, midpoint and trapezoid

Split $[a, b]$ into $n$ panels of width $h = (b - a)/n$.

- The **left Riemann sum** treats $f$ as constant on each panel, at its left-end value.
- The **midpoint rule** uses the value at the panel's center.
- The **trapezoid rule** replaces $f$ on each panel by the straight line through its two endpoint values, so each panel contributes $\tfrac{h}{2}\big(f(x_i) + f(x_{i+1})\big)$.

**Deriving the errors.** Look at one panel centered at $c$, running from $c - h/2$ to $c + h/2$. Expand $f(x) = f(c) + f'(c)(x - c) + \tfrac12 f''(c)(x - c)^2 + \cdots$ and integrate term by term. The odd powers of $(x - c)$ integrate to zero by symmetry, leaving

$$
\int_{c - h/2}^{c + h/2} f(x)\,dx = h f(c) + \frac{h^3}{24} f''(c) + O(h^5).
$$

The first term is exactly the midpoint rule $M$, so its error on one panel is $\tfrac{h^3}{24} f''(c)$. For the trapezoid rule, expand the two endpoint values: $f(c \pm h/2) = f(c) \pm \tfrac{h}{2} f'(c) + \tfrac{h^2}{8} f''(c) + \cdots$, so $T = \tfrac{h}{2}\big(f(c - h/2) + f(c + h/2)\big) = h f(c) + \tfrac{h^3}{8} f''(c) + \cdots$. Subtracting from the exact integral,

$$
\text{exact} - M \approx +\frac{h^3}{24} f''(c), \qquad \text{exact} - T \approx -\frac{h^3}{12} f''(c).
$$

Each panel has an error of order $h^3$, and there are $n = (b - a)/h$ panels, so the total error is of order $h^2$: both rules are **second order**. The left Riemann sum does not have the symmetry that killed the $f'$ term, so its panel error is $\tfrac{h^2}{2} f'$ and its total is only first order.

Two things are worth noticing. The midpoint rule, with one sample per panel, is twice as accurate as the trapezoid rule and errs in the opposite direction. And losing one power of $h$ in going from one panel to all of them is the same local-to-global bookkeeping that will reappear for differential equations.

### Simpson's rule

Since the midpoint and trapezoid errors are $+\tfrac{1}{24}$ and $-\tfrac{1}{12}$ of the same quantity, the combination $\tfrac13(2M + T)$ makes them cancel. Take a double panel from $x_0$ to $x_2$ with center $x_1$ and spacing $h$ between points, so that $M = 2h f(x_1)$ and $T = h\big(f(x_0) + f(x_2)\big)$. Then

$$
\frac{2M + T}{3} = \frac{h}{3}\big(f(x_0) + 4 f(x_1) + f(x_2)\big),
$$

which is **Simpson's rule**. It is also the exact integral of the parabola through the three points. With the $h^3$ terms gone the panel error is of order $h^5$ (the precise value is $-\tfrac{h^5}{90} f''''$), and the total over all panels is of order $h^4$: **fourth order**. Because the error involves the fourth derivative, Simpson's rule is exact for cubics, one degree more than the parabola it was built from.

<figure>
<svg viewBox="0 0 360 200" width="360" role="img" aria-label="Two copies of the same curve over two panels. On the left the curve is replaced by two straight chords, leaving visible gaps. On the right it is replaced by one parabola through the three points, which follows the curve closely.">
  <g fill="none" stroke="currentColor">
    <polygon points="20.0,150.0 20.0,125.8 90.0,59.3 160.0,96.7 160.0,150.0" fill="currentColor" opacity="0.13" stroke="none"/>
    <polyline points="20.0,125.8 23.5,121.2 27.0,116.6 30.5,112.1 34.0,107.6 37.5,103.2 41.0,98.9 44.5,94.8 48.0,90.7 51.5,86.9 55.0,83.2 58.5,79.7 62.0,76.4 65.5,73.3 69.0,70.5 72.5,68.0 76.0,65.7 79.5,63.6 83.0,61.9 86.5,60.4 90.0,59.3 93.5,58.4 97.0,57.9 100.5,57.6 104.0,57.7 107.5,58.1 111.0,58.8 114.5,59.7 118.0,61.0 121.5,62.6 125.0,64.5 128.5,66.7 132.0,69.1 135.5,71.8 139.0,74.7 142.5,77.9 146.0,81.3 149.5,84.8 153.0,88.6 156.5,92.6 160.0,96.7" stroke-width="1.8"/>
    <polyline points="20.0,125.8 90.0,59.3 160.0,96.7" stroke-width="1.2" stroke-dasharray="5 3"/>
    <path d="M12.0 150 H168.0" stroke-width="1"/>
    <path d="M20.0 150 V125.8" stroke-width="1"/>
    <path d="M90.0 150 V59.3" stroke-width="1"/>
    <path d="M160.0 150 V96.7" stroke-width="1"/>
    <polygon points="200.0,150.0 200.0,125.8 203.5,120.0 207.0,114.5 210.5,109.2 214.0,104.2 217.5,99.4 221.0,94.9 224.5,90.7 228.0,86.7 231.5,83.0 235.0,79.5 238.5,76.3 242.0,73.4 245.5,70.7 249.0,68.3 252.5,66.1 256.0,64.2 259.5,62.6 263.0,61.2 266.5,60.1 270.0,59.3 273.5,58.7 277.0,58.3 280.5,58.2 284.0,58.4 287.5,58.9 291.0,59.6 294.5,60.5 298.0,61.7 301.5,63.2 305.0,65.0 308.5,67.0 312.0,69.2 315.5,71.7 319.0,74.5 322.5,77.6 326.0,80.9 329.5,84.4 333.0,88.2 336.5,92.3 340.0,96.7 340.0,150.0" fill="currentColor" opacity="0.13" stroke="none"/>
    <polyline points="200.0,125.8 203.5,121.2 207.0,116.6 210.5,112.1 214.0,107.6 217.5,103.2 221.0,98.9 224.5,94.8 228.0,90.7 231.5,86.9 235.0,83.2 238.5,79.7 242.0,76.4 245.5,73.3 249.0,70.5 252.5,68.0 256.0,65.7 259.5,63.6 263.0,61.9 266.5,60.4 270.0,59.3 273.5,58.4 277.0,57.9 280.5,57.6 284.0,57.7 287.5,58.1 291.0,58.8 294.5,59.7 298.0,61.0 301.5,62.6 305.0,64.5 308.5,66.7 312.0,69.1 315.5,71.8 319.0,74.7 322.5,77.9 326.0,81.3 329.5,84.8 333.0,88.6 336.5,92.6 340.0,96.7" stroke-width="1.8"/>
    <polyline points="200.0,125.8 203.5,120.0 207.0,114.5 210.5,109.2 214.0,104.2 217.5,99.4 221.0,94.9 224.5,90.7 228.0,86.7 231.5,83.0 235.0,79.5 238.5,76.3 242.0,73.4 245.5,70.7 249.0,68.3 252.5,66.1 256.0,64.2 259.5,62.6 263.0,61.2 266.5,60.1 270.0,59.3 273.5,58.7 277.0,58.3 280.5,58.2 284.0,58.4 287.5,58.9 291.0,59.6 294.5,60.5 298.0,61.7 301.5,63.2 305.0,65.0 308.5,67.0 312.0,69.2 315.5,71.7 319.0,74.5 322.5,77.6 326.0,80.9 329.5,84.4 333.0,88.2 336.5,92.3 340.0,96.7" stroke-width="1.2" stroke-dasharray="5 3"/>
    <path d="M192.0 150 H348.0" stroke-width="1"/>
    <path d="M200.0 150 V125.8" stroke-width="1"/>
    <path d="M270.0 150 V59.3" stroke-width="1"/>
    <path d="M340.0 150 V96.7" stroke-width="1"/>
  </g>
  <g fill="currentColor">
    <circle cx="20.0" cy="125.8" r="3"/>
    <circle cx="90.0" cy="59.3" r="3"/>
    <circle cx="160.0" cy="96.7" r="3"/>
    <circle cx="200.0" cy="125.8" r="3"/>
    <circle cx="270.0" cy="59.3" r="3"/>
    <circle cx="340.0" cy="96.7" r="3"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="90" y="170">trapezoid</text>
    <text x="90" y="188">straight chords</text>
    <text x="270" y="170">Simpson</text>
    <text x="270" y="188">one parabola</text>
  </g>
</svg>
<figcaption>The same curve over two panels (three sample points). The trapezoid rule integrates the dashed chords and misses the area between chord and curve. Simpson's rule integrates the dashed parabola through the same three points, which is almost indistinguishable from the curve.</figcaption>
</figure>

**Worked example.** $\int_0^1 e^x\,dx = e - 1 = 1.7182818\ldots$ with four panels ($h = 0.25$). The five values are $1,\ 1.2840,\ 1.6487,\ 2.1170,\ 2.7183$.

- Trapezoid: $0.25 \times \big(\tfrac12 \cdot 1 + 1.2840 + 1.6487 + 2.1170 + \tfrac12 \cdot 2.7183\big) = 1.72722$, error $8.9 \times 10^{-3}$.
- Simpson: $\tfrac{0.25}{3} \times \big(1 + 4 \cdot 1.2840 + 2 \cdot 1.6487 + 4 \cdot 2.1170 + 2.7183\big) = 1.718319$, error $3.7 \times 10^{-5}$.

Same five function values, weighted differently, and 240 times more accurate.

```python
def left_riemann(f, a, b, n):
    h = (b - a) / n
    return h * sum(f(a + i * h) for i in range(n))


def midpoint_rule(f, a, b, n):
    h = (b - a) / n
    return h * sum(f(a + (i + 0.5) * h) for i in range(n))


def trapezoid(f, a, b, n):
    h = (b - a) / n
    return h * (0.5 * f(a) + sum(f(a + i * h) for i in range(1, n)) + 0.5 * f(b))


def simpson(f, a, b, n):
    """Composite Simpson with n panels (n even). n + 1 evaluations."""
    h = (b - a) / n
    odd = sum(f(a + i * h) for i in range(1, n, 2))
    even = sum(f(a + i * h) for i in range(2, n, 2))
    return h / 3 * (f(a) + 4 * odd + 2 * even + f(b))


EXP_AREA = math.e - 1
assert abs(trapezoid(math.exp, 0, 1, 4) - 1.72722) < 1e-5 and abs(simpson(math.exp, 0, 1, 4) - 1.718319) < 1e-6

quad_order = lambda rule: observed_order(abs(rule(math.exp, 0, 1, 8) - EXP_AREA), abs(rule(math.exp, 0, 1, 16) - EXP_AREA))
assert abs(quad_order(left_riemann) - 1) < 0.05
assert abs(quad_order(midpoint_rule) - 2) < 0.01
assert abs(quad_order(trapezoid) - 2) < 0.01
assert abs(quad_order(simpson) - 4) < 0.01

# The derived error constants are right: midpoint errs by half as much as trapezoid, with opposite sign.
mid_e, trap_e = EXP_AREA - midpoint_rule(math.exp, 0, 1, 8), EXP_AREA - trapezoid(math.exp, 0, 1, 8)
assert mid_e > 0 > trap_e and abs(trap_e / mid_e + 2) < 0.01
# Summing -h^3/12 f'' over the panels gives -(h^2 / 12) (f'(b) - f'(a)).
assert math.isclose(trap_e, -(1 / 8) ** 2 / 12 * (math.e - 1), rel_tol=1e-3)
# Simpson is exact for cubics.
assert math.isclose(simpson(lambda x: x ** 3 - 2 * x, 0, 2, 2), 0.0, abs_tol=1e-15)
```

These orders assume $f$ is smooth. A kink, a jump or an infinite slope inside the interval drags every rule back to low order, whatever its nominal accuracy.

### Adaptive quadrature

A fixed panel width wastes effort where the function is tame and is too coarse where it is not. **Adaptive quadrature** estimates the error on each panel and subdivides only where it is large. The estimate comes for free: apply Simpson's rule to a panel once as a whole and once as two halves. Because the error falls 16 times when the width halves, the difference between the two answers is about 15 times the error of the better one. If that is within tolerance, accept. Otherwise recurse on each half with half the tolerance.

```python
def adaptive_simpson(f, a, b, tol):
    def recurse(a, b, fa, fm, fb, whole, tol):
        m = (a + b) / 2
        flm, frm = f((a + m) / 2), f((m + b) / 2)
        left = (m - a) / 6 * (fa + 4 * flm + fm)
        right = (b - m) / 6 * (fm + 4 * frm + fb)
        if abs(left + right - whole) <= 15 * tol:
            return left + right + (left + right - whole) / 15
        return recurse(a, m, fa, flm, fm, left, tol / 2) + recurse(m, b, fm, frm, fb, right, tol / 2)

    fa, fm, fb = f(a), f((a + b) / 2), f(b)
    return recurse(a, b, fa, fm, fb, (b - a) / 6 * (fa + 4 * fm + fb), tol)


sqrt_calls = [0]


def counted_sqrt(x):
    sqrt_calls[0] += 1
    return math.sqrt(x)


# sqrt has an infinite slope at 0, which ruins fixed-width rules. The exact integral on [0, 1] is 2/3.
adaptive_answer = adaptive_simpson(counted_sqrt, 0.0, 1.0, 1e-9)
assert abs(adaptive_answer - 2 / 3) < 1e-10
assert sqrt_calls[0] < 600
assert abs(simpson(math.sqrt, 0.0, 1.0, 600) - 2 / 3) > 1e-6          # same budget, evenly spaced
```

With about 560 evaluations the adaptive rule is accurate to $10^{-12}$ here, while evenly spaced Simpson with the same budget is stuck near $5 \times 10^{-6}$, because nearly all of its error comes from the first panel next to the singularity. Library integrators are adaptive by default.

### Gaussian quadrature

The rules so far fix the sample points on an even grid and choose only the weights. **Gaussian quadrature** chooses the points as well. With $n$ points there are $2n$ free numbers ($n$ positions and $n$ weights), enough to integrate every polynomial of degree up to $2n - 1$ exactly, about twice what evenly spaced points achieve. The optimal points are the roots of the degree-$n$ Legendre polynomial, and like Chebyshev nodes they cluster toward the ends of the interval. For smooth integrands the accuracy is remarkable: five points integrate $e^x$ on $[0, 1]$ to $10^{-12}$, where Simpson with five points managed $10^{-5}$. The costs are that the points are irregular (no use for data already sampled on a grid) and that points for $n$ are not reused for $2n$.

```python
gauss_x, gauss_w = np.polynomial.legendre.leggauss(5)                 # nodes and weights on [-1, 1]
gauss_estimate = 0.5 * np.sum(gauss_w * np.exp((gauss_x + 1) / 2))    # mapped to [0, 1]
assert abs(gauss_estimate - EXP_AREA) < 1e-11
assert math.isclose(np.sum(gauss_w * gauss_x ** 8), 2 / 9)           # degree 8 <= 2 * 5 - 1: exact
assert abs(np.sum(gauss_w * gauss_x ** 10) - 2 / 11) > 1e-3          # degree 10: not exact
```

### The curse of dimensionality and Monte Carlo

Everything above was one-dimensional. The integrals that matter in ML (expectations over a posterior, over a latent space, over data) are over tens to millions of dimensions, and there the grid idea collapses.

A grid with $m$ points along each of $d$ axes has $N = m^d$ points. The accuracy of a rule of order $p$ depends on the spacing $h \approx 1/m = N^{-1/d}$, so in terms of the total work $N$,

$$
\text{grid error} \approx C\, h^{p} = C\, N^{-p/d}.
$$

The order is divided by the dimension. Simpson's rule is $N^{-4}$ in one dimension, $N^{-1}$ in four and $N^{-0.04}$ in a hundred. Even a miserly two points per axis in 100 dimensions is $2^{100} \approx 10^{30}$ evaluations. This exponential blow-up is the **curse of dimensionality**.

**Monte Carlo integration** ([derived in the Bayesian inference chapter](./bayesian-inference#monte-carlo-integration)) replaces the grid with $N$ random points and averages $f$ over them. By the central limit theorem its error is

$$
\text{Monte Carlo error} \approx \frac{\sigma_f}{\sqrt{N}},
$$

where $\sigma_f$ is the standard deviation of $f$ over the domain. The dimension $d$ does not appear in the exponent. The rate $N^{-1/2}$ is poor by one-dimensional standards (two more digits cost 10,000 times the work), but it is the same in a million dimensions as in one. Comparing exponents, $N^{-1/2}$ beats $N^{-p/d}$ once $d > 2p$: above 4 dimensions for the trapezoid or midpoint rule, above 8 for Simpson.

The code integrates the same kind of function in 1 and in 6 dimensions with a budget of $N = 4096$ points each way. In 6 dimensions that budget buys the grid only 4 points per axis.

```python
def bump(x):
    """Product of (pi / 2) sin(pi x_i) over the coordinates. Its integral over the unit cube is exactly 1."""
    return np.prod(np.pi / 2 * np.sin(np.pi * x), axis=-1)


def grid_integral(d, per_axis):
    pts = (np.arange(per_axis) + 0.5) / per_axis                      # midpoint rule on each axis
    mesh = np.stack(np.meshgrid(*[pts] * d, indexing="ij"), axis=-1).reshape(-1, d)
    return bump(mesh).mean()


def monte_carlo_integral(d, n, seed):
    return bump(np.random.default_rng(seed).random((n, d))).mean()


BUDGET = 4096
mc_rms = lambda d, n: math.sqrt(np.mean([(monte_carlo_integral(d, n, s) - 1) ** 2 for s in range(100)]))

# One dimension: 4096 grid points give 8 digits, Monte Carlo gives 2.
assert abs(grid_integral(1, BUDGET) - 1) < 1e-7
assert mc_rms(1, BUDGET) > 1e-3
# Six dimensions: the same budget is a 4 x 4 x 4 x 4 x 4 x 4 grid, and the ranking flips.
assert 4 ** 6 == BUDGET
grid_err_6d = abs(grid_integral(6, 4) - 1)
assert grid_err_6d > 0.15                                             # 17% off
assert mc_rms(6, BUDGET) < 0.04                                       # about 2.5% off
# The Monte Carlo rate: 4 times the samples halves the error, in any dimension.
assert abs(observed_order(mc_rms(6, 1000), mc_rms(6, 4000)) - 1) < 0.25
```

Two refinements attack the constant and the rate.

**Importance sampling** reduces $\sigma_f$. Instead of sampling uniformly, draw points from a density $q$ concentrated where the integrand is large and weight each sample by $f/q$. A good $q$ can cut the variance by orders of magnitude, and a bad one makes it infinite. The details and a worked rare-event example are in [the Bayesian inference chapter](./bayesian-inference#importance-sampling).

**Quasi-Monte Carlo** improves the rate. Random points clump and leave gaps by chance. A **low-discrepancy sequence** (Halton and Sobol are the common ones) is a deterministic sequence built to fill the cube more evenly than random points do. For smooth integrands in moderate dimension the error falls nearly like $1/N$ instead of $1/\sqrt N$. The Halton sequence writes the index $i$ in base $p$ and mirrors its digits about the decimal point, using a different prime base for each coordinate.

```python
def halton(n, d):
    primes = [2, 3, 5, 7, 11, 13][:d]
    points = np.zeros((n, d))
    for j, p in enumerate(primes):
        index, scale = np.arange(1, n + 1), 1.0
        while index.any():
            scale /= p
            points[:, j] += scale * (index % p)                       # next digit, mirrored
            index //= p
    return points


assert np.allclose(halton(4, 1)[:, 0], [0.5, 0.25, 0.75, 0.125])      # base 2: 1, 10, 11, 100 mirrored
assert abs(bump(halton(BUDGET, 6)).mean() - 1) < 0.01                 # several times better than random
```

## Ordinary differential equations

A differential equation states how something changes instead of what it is. An **initial value problem** is

$$
\frac{dy}{dt} = f(t, y), \qquad y(t_0) = y_0 :
$$

a rule for the rate of change at every time and state, plus a starting point. The unknown is the whole function $y(t)$. Here $y$ may be a single number or a vector (positions and velocities of a physical system, the pixels of an image being denoised, all the weights of a network), and every formula below works unchanged for vectors. It is an "ordinary" differential equation (ODE) because there is one independent variable, $t$. Integration is the special case where $f$ does not depend on $y$.

A solver produces values $y_1, y_2, \ldots$ approximating the solution at times $t_n = t_0 + nh$. All of them answer the same question: given the state now, where is it a time $h$ later?

### Euler's method

The simplest answer: assume the slope stays what it is right now for the whole step. From the Taylor series,

$$
y(t + h) = y(t) + h\,y'(t) + \tfrac{h^2}{2}\,y''(t) + \cdots
$$

and since $y'(t) = f(t, y)$, dropping everything after the linear term gives **Euler's method**:

$$
y_{n+1} = y_n + h\,f(t_n, y_n).
$$

The first dropped term, $\tfrac{h^2}{2} y''$, is the error committed in a single step.

**Worked example.** $y' = y$, $y(0) = 1$, whose solution is $e^t$. With $h = 0.25$ each step multiplies by $1.25$, so after four steps $y_4 = 1.25^4 = 2.4414$ against the true $e = 2.7183$: 10% low. Euler follows a tangent, the true solution curves upward and away from it, and the method never catches up.

### Local error and global error

Two different errors are in play, and confusing them is a common mistake.

The **local error** is the error made in one step, starting from an exactly correct value. For Euler it is $\tfrac{h^2}{2} y''$, of order $h^2$.

The **global error** is the error at a fixed final time $T$ after all the steps. Reaching $T$ takes $N = T/h$ steps, each contributing a local error of order $h^2$, so the total is of order $N h^2 = T h$: **first order**. (Errors from early steps are also stretched or shrunk as they are carried forward, by a factor that is bounded when $f$ is well behaved, so this counting gives the right power of $h$.)

The rule holds for every method: **local error of order $h^{p+1}$ gives global error of order $h^p$**, and a method is named by its global order. It is the same bookkeeping as for quadrature panels.

### Midpoint and Heun: second order

Euler's weakness is using the slope at the start of the step for the whole step. Two repairs each spend one extra evaluation of $f$.

**Heun's method** takes a trial Euler step, measures the slope at the far end, and then redoes the step with the **average** of the two slopes:

$$
k_1 = f(t_n, y_n), \qquad k_2 = f(t_n + h,\; y_n + h k_1), \qquad y_{n+1} = y_n + \tfrac{h}{2}(k_1 + k_2).
$$

The **midpoint method** takes half an Euler step and uses the slope found there for the full step:

$$
k_1 = f(t_n, y_n), \qquad k_2 = f\big(t_n + \tfrac{h}{2},\; y_n + \tfrac{h}{2} k_1\big), \qquad y_{n+1} = y_n + h k_2.
$$

These are the trapezoid rule and the midpoint rule for integrals, carried over to ODEs, and like them they are second order. On the worked example, Heun with $h = 0.25$ gives $2.6949$, an error of 0.9% where Euler's was 10%.

### Classical fourth-order Runge-Kutta

The family of methods that combine several slope evaluations within one step is called **Runge-Kutta**. Its best-known member, **RK4**, samples four slopes: one at the start, two at the midpoint (the second using the first to get there), and one at the end.

$$
\begin{aligned}
k_1 &= f(t_n,\; y_n) \\
k_2 &= f\big(t_n + \tfrac{h}{2},\; y_n + \tfrac{h}{2} k_1\big) \\
k_3 &= f\big(t_n + \tfrac{h}{2},\; y_n + \tfrac{h}{2} k_2\big) \\
k_4 &= f(t_n + h,\; y_n + h k_3) \\
y_{n+1} &= y_n + \tfrac{h}{6}\,(k_1 + 2k_2 + 2k_3 + k_4)
\end{aligned}
$$

The weights $1, 4, 1$ over 6 (with the middle weight split between $k_2$ and $k_3$) are Simpson's rule, and when $f$ does not depend on $y$ the method reduces to Simpson's rule exactly. The weights are chosen so that the result agrees with the Taylor series through the $h^4$ term, giving local error of order $h^5$ and global order 4. On the worked example four RK4 steps give $2.71821$, an error of $7 \times 10^{-5}$.

<figure>
<svg viewBox="0 0 360 215" width="360" role="img" aria-label="The exact solution of an initial value problem as a smooth curve, with eight Euler steps drifting visibly away from it and eight fourth-order Runge-Kutta steps landing on it.">
  <g fill="none" stroke="currentColor">
    <path d="M35 175 H345 M35 175 V15" stroke-width="1"/>
    <polyline stroke-width="1.8" points="35.0,124.9 38.8,121.1 42.5,116.9 46.2,112.4 50.0,107.7 53.8,102.8 57.5,97.7 61.2,92.4 65.0,87.0 68.8,81.5 72.5,76.0 76.2,70.7 80.0,65.4 83.8,60.5 87.5,55.8 91.2,51.6 95.0,47.9 98.8,44.7 102.5,42.2 106.2,40.4 110.0,39.3 113.8,38.9 117.5,39.4 121.2,40.5 125.0,42.5 128.8,45.0 132.5,48.3 136.2,52.1 140.0,56.3 143.8,61.0 147.5,66.0 151.2,71.3 155.0,76.6 158.8,82.1 162.5,87.6 166.2,93.0 170.0,98.3 173.8,103.4 177.5,108.3 181.2,112.9 185.0,117.4 188.8,121.5 192.5,125.4 196.2,128.9 200.0,132.3 203.8,135.3 207.5,138.1 211.2,140.6 215.0,142.8 218.8,144.9 222.5,146.7 226.2,148.4 230.0,149.8 233.8,151.1 237.5,152.3 241.2,153.2 245.0,154.1 248.8,154.8 252.5,155.4 256.2,155.8 260.0,156.2 263.8,156.4 267.5,156.6 271.2,156.6 275.0,156.5 278.8,156.3 282.5,156.1 286.2,155.7 290.0,155.2 293.8,154.5 297.5,153.8 301.2,152.9 305.0,151.9 308.8,150.7 312.5,149.4 316.2,147.8 320.0,146.1 323.8,144.2 327.5,142.1 331.2,139.7 335.0,137.1"/>
    <polyline stroke-width="1.1" stroke-dasharray="5 3" points="35.0,124.9 72.5,87.4 110.0,39.3 147.5,32.1 185.0,99.4 222.5,155.5 260.0,167.5 297.5,168.7 335.0,166.3"/>
    <circle cx="72.5" cy="76.1" r="4.5" stroke-width="1.3"/>
    <circle cx="110.0" cy="39.5" r="4.5" stroke-width="1.3"/>
    <circle cx="147.5" cy="66.2" r="4.5" stroke-width="1.3"/>
    <circle cx="185.0" cy="117.4" r="4.5" stroke-width="1.3"/>
    <circle cx="222.5" cy="146.7" r="4.5" stroke-width="1.3"/>
    <circle cx="260.0" cy="156.2" r="4.5" stroke-width="1.3"/>
    <circle cx="297.5" cy="153.8" r="4.5" stroke-width="1.3"/>
    <circle cx="335.0" cy="137.2" r="4.5" stroke-width="1.3"/>
  </g>
  <g fill="currentColor">
    <circle cx="35.0" cy="124.9" r="2.8"/>
    <circle cx="72.5" cy="87.4" r="2.8"/>
    <circle cx="110.0" cy="39.3" r="2.8"/>
    <circle cx="147.5" cy="32.1" r="2.8"/>
    <circle cx="185.0" cy="99.4" r="2.8"/>
    <circle cx="222.5" cy="155.5" r="2.8"/>
    <circle cx="260.0" cy="167.5" r="2.8"/>
    <circle cx="297.5" cy="168.7" r="2.8"/>
    <circle cx="335.0" cy="166.3" r="2.8"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="190" y="192" text-anchor="middle">t</text>
    <text x="22" y="20" text-anchor="middle">y</text>
    <text x="180" y="210" text-anchor="middle">dots: Euler, rings: RK4, line: exact</text>
  </g>
</svg>
<figcaption>Eight steps of each method on y′ = y cos t, whose solution is exp(sin t). Euler commits to the slope at the start of each step and overshoots every bend. RK4 with the same step size stays on the curve.</figcaption>
</figure>

The fair comparison is at equal **work**, counted in evaluations of $f$, since RK4 uses four per step. Solving $y' = y - t^2 + 1$, $y(0) = 0.5$ to $t = 2$:

| Steps | Euler error | Heun error | RK4 error |
|---|---|---|---|
| 20 | $2.4 \times 10^{-1}$ | $1.9 \times 10^{-2}$ | $7.0 \times 10^{-6}$ |
| 40 | $1.3 \times 10^{-1}$ | $4.8 \times 10^{-3}$ | $4.4 \times 10^{-7}$ |
| 80 | $6.5 \times 10^{-2}$ | $1.2 \times 10^{-3}$ | $2.8 \times 10^{-8}$ |
| Ratio per halving | 2 | 4 | 16 |

RK4 with 20 steps (80 evaluations) is about nine thousand times more accurate than Euler with 80 steps (80 evaluations). For smooth problems, higher order wins decisively once you want more than a digit or two.

```python
def euler_step(f, t, y, h):
    return y + h * f(t, y)


def heun_step(f, t, y, h):
    k1 = f(t, y)
    k2 = f(t + h, y + h * k1)
    return y + h / 2 * (k1 + k2)


def midpoint_step(f, t, y, h):
    return y + h * f(t + h / 2, y + h / 2 * f(t, y))


def rk4_step(f, t, y, h):
    k1 = f(t, y)
    k2 = f(t + h / 2, y + h / 2 * k1)
    k3 = f(t + h / 2, y + h / 2 * k2)
    k4 = f(t + h, y + h * k3)
    return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def integrate_ode(step, f, t0, y0, t1, n):
    """n fixed steps of the given one-step method from t0 to t1. Returns y(t1)."""
    h = (t1 - t0) / n
    y = y0
    for i in range(n):
        y = step(f, t0 + i * h, y, h)
    return y


growth = lambda t, y: y
assert integrate_ode(euler_step, growth, 0, 1.0, 1, 4) == 1.25 ** 4
assert abs(integrate_ode(heun_step, growth, 0, 1.0, 1, 4) - 2.6949) < 1e-4
assert abs(integrate_ode(rk4_step, growth, 0, 1.0, 1, 4) - math.e) < 1e-4

ref_rhs = lambda t, y: y - t * t + 1
ref_exact = lambda t: (t + 1) ** 2 - 0.5 * math.exp(t)
ode_err = lambda step, n: abs(integrate_ode(step, ref_rhs, 0.0, 0.5, 2.0, n) - ref_exact(2.0))

# Global order: halve h and the error falls by 2, 4, 4, 16.
assert abs(observed_order(ode_err(euler_step, 40), ode_err(euler_step, 80)) - 1) < 0.1
assert abs(observed_order(ode_err(heun_step, 40), ode_err(heun_step, 80)) - 2) < 0.1
assert abs(observed_order(ode_err(midpoint_step, 40), ode_err(midpoint_step, 80)) - 2) < 0.1
assert abs(observed_order(ode_err(rk4_step, 40), ode_err(rk4_step, 80)) - 4) < 0.1

# Local order is one higher: the error of a single step falls by 4, 8, 32.
one_step_err = lambda step, h: abs(step(ref_rhs, 0.0, 0.5, h) - ref_exact(h))
assert abs(observed_order(one_step_err(euler_step, 0.1), one_step_err(euler_step, 0.05)) - 2) < 0.05
assert abs(observed_order(one_step_err(heun_step, 0.1), one_step_err(heun_step, 0.05)) - 3) < 0.05
assert abs(observed_order(one_step_err(rk4_step, 0.1), one_step_err(rk4_step, 0.05)) - 5) < 0.05

# Equal work: RK4 with 20 steps and Euler with 80 steps both make 80 evaluations.
assert ode_err(rk4_step, 20) < 2e-4 * ode_err(euler_step, 80)

# With no dependence on y, RK4 is Simpson's rule.
assert math.isclose(integrate_ode(rk4_step, lambda t, y: math.exp(t), 0, 0.0, 1, 2), simpson(math.exp, 0, 1, 4))
```

### Adaptive step sizes

As with quadrature, a fixed step is wasteful: solutions have quiet stretches and violent ones. Adaptive solvers estimate the local error of each step and adjust $h$ to hold it at a tolerance. The estimate comes from computing the step twice at two different orders and comparing. **Embedded** Runge-Kutta pairs are designed so that the two answers share the same slope evaluations, making the estimate nearly free. Since the local error scales like $h^{p+1}$, the controller sets the next step to

$$
h_{\text{new}} = h \left(\frac{\text{tolerance}}{\text{estimated error}}\right)^{1/(p+1)}
$$

times a safety factor, and repeats a step whose error was too large. The default method in most general-purpose libraries is an embedded pair of orders 4 and 5. You hand it a tolerance, and it chooses the steps.

### Stability and stiffness

Accuracy is not the only constraint on the step size. Consider

$$
y' = -1000\,(y - \cos t) - \sin t, \qquad y(0) = 1.5, \qquad \text{solution } y(t) = \cos t + 0.5\,e^{-1000 t}.
$$

The solution has two parts: a transient that dies within about a hundredth of a time unit, and then the slow curve $\cos t$. After the transient, following $\cos t$ accurately needs only a handful of steps per unit time. Yet explicit Euler with $h = 0.0025$, far finer than $\cos t$ requires, returns a value near $10^{70}$ at $t = 1$.

To see why, use the standard **test equation** $y' = \lambda y$ with $\lambda < 0$, whose solution $e^{\lambda t}$ decays. One Euler step gives

$$
y_{n+1} = y_n + h\lambda\,y_n = (1 + h\lambda)\,y_n .
$$

The numerical solution decays only if $\lvert 1 + h\lambda \rvert < 1$, that is

$$
h < \frac{2}{\lvert \lambda \rvert}.
$$

Beyond that limit every step multiplies the solution by a number of magnitude greater than 1, with alternating sign: growing oscillations. With $\lambda = -1000$ the limit is $h < 0.002$. At $h = 0.0025$ the multiplier is $-1.5$, and $1.5^{400}$ is about $10^{70}$. The fast component had long since decayed to nothing in the true solution, but it still dictates the step size, forever. Any rounding error re-excites it.

A problem is **stiff** when stability, not accuracy, limits the step size of explicit methods. It arises whenever a system has widely separated time scales: fast modes that decay almost instantly and slow modes that you actually care about. For a linear system $\mathbf{y}' = A\mathbf{y}$ the modes are the eigenvectors of $A$ and the rates are its eigenvalues, the step limit is set by the largest $\lvert \lambda \rvert$, the time you need to simulate is set by the smallest, and their ratio (a condition number) is the number of steps you are forced to take. Higher-order explicit methods do not escape: RK4's limit is $h < 2.79 / \lvert \lambda \rvert$, barely better than Euler's.

**Implicit (backward) Euler** is the fix. Use the slope at the **end** of the step instead of the start:

$$
y_{n+1} = y_n + h\,f(t_{n+1}, y_{n+1}).
$$

The unknown $y_{n+1}$ now appears on both sides, so each step requires solving an equation, which is what **implicit** means. On the test equation, $y_{n+1} = y_n + h\lambda y_{n+1}$ gives

$$
y_{n+1} = \frac{1}{1 - h\lambda}\,y_n ,
$$

and for $\lambda < 0$ the multiplier is between 0 and 1 for **every** $h > 0$. There is no stability limit at all. The step size can be chosen for accuracy alone. Backward Euler is still only first-order accurate, and each step is more expensive: for a nonlinear $f$ the equation for $y_{n+1}$ is solved by Newton's method, with a linear solve involving the Jacobian of $f$ inside every iteration. That is a good trade exactly when the problem is stiff.

<figure>
<svg viewBox="0 0 360 215" width="360" role="img" aria-label="Two complex planes for the product of step size and eigenvalue. Explicit Euler is stable only inside a disk of radius 1 centred at minus 1. Backward Euler is stable everywhere except inside a disk of radius 1 centred at plus 1, so it is stable on the whole left half plane.">
  <circle cx="90" cy="95" r="35" fill="currentColor" opacity="0.15"/>
  <path fill="currentColor" opacity="0.15" fill-rule="evenodd" d="M180 22 H340 V168 H180 Z M285 95 A35 35 0 1 0 215 95 A35 35 0 1 0 285 95 Z"/>
  <g fill="none" stroke="currentColor">
    <path d="M35 95 H160 M125 22 V168" stroke-width="1"/>
    <path d="M180 95 H340 M215 22 V168" stroke-width="1"/>
    <circle cx="90" cy="95" r="35" stroke-width="1.5"/>
    <circle cx="250" cy="95" r="35" stroke-width="1.5"/>
  </g>
  <g fill="currentColor">
    <circle cx="90" cy="95" r="2.5"/>
    <circle cx="250" cy="95" r="2.5"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="90" y="112">−1</text>
    <text x="47" y="112">−2</text>
    <text x="250" y="112">+1</text>
    <text x="90" y="80">stable</text>
    <text x="250" y="80">unstable</text>
    <text x="300" y="150">stable</text>
    <text x="95" y="186">explicit Euler</text>
    <text x="260" y="186">backward Euler</text>
    <text x="180" y="208">plane of z = hλ (real part across, imaginary up)</text>
  </g>
</svg>
<figcaption>Stability regions. For the test equation y′ = λy, a method is stable when z = hλ falls in the shaded region. Explicit Euler needs z inside a small disk, which caps the step at 2/|λ|. Backward Euler is stable everywhere outside the mirror-image disk, which includes the entire left half-plane where decaying solutions live.</figcaption>
</figure>

The figure shows the general picture, allowing complex $\lambda$ (oscillating modes). Explicit Euler's multiplier is $1 + z$ with $z = h\lambda$, so its stable set is the disk $\lvert 1 + z \rvert < 1$. Backward Euler's multiplier is $1/(1 - z)$, stable wherever $\lvert 1 - z \rvert > 1$. A method whose stability region contains the whole left half-plane is called **A-stable**, and no explicit Runge-Kutta method is.

```python
STIFF_RATE = -1000.0
stiff_rhs = lambda t, y: STIFF_RATE * (y - math.cos(t)) - math.sin(t)


def backward_euler(f, dfdy, t0, y0, t1, n, newton_steps=5):
    """Implicit Euler for a scalar ODE. Each step solves z = y + h f(t_next, z) for z by Newton's method."""
    h = (t1 - t0) / n
    y = y0
    for i in range(n):
        t_next = t0 + (i + 1) * h
        z = y
        for _ in range(newton_steps):
            z -= (z - y - h * f(t_next, z)) / (1 - h * dfdy(t_next, z))
        y = z
    return y


stiff_err = lambda approx: abs(approx - math.cos(1.0))
# Explicit Euler, 400 steps (h = 0.0025 > 2 / 1000): blows up.
assert stiff_err(integrate_ode(euler_step, stiff_rhs, 0.0, 1.5, 1.0, 400)) > 1e60
# Just inside the limit (h = 0.0019) it works. The step was set by stability, not by accuracy.
assert stiff_err(integrate_ode(euler_step, stiff_rhs, 0.0, 1.5, 1.0, 527)) < 1e-5
# Backward Euler with only 10 steps (h = 0.1, fifty times the explicit limit) is fine ...
be_err = lambda n: stiff_err(backward_euler(stiff_rhs, lambda t, y: STIFF_RATE, 0.0, 1.5, 1.0, n))
assert be_err(10) < 1e-4
# ... and first-order accurate.
assert abs(observed_order(be_err(10), be_err(20)) - 1) < 0.1
# RK4 has a stability limit too: 2.79 / 1000. 350 steps is outside it, 400 inside.
assert stiff_err(integrate_ode(rk4_step, stiff_rhs, 0.0, 1.5, 1.0, 350)) > 1e10
assert stiff_err(integrate_ode(rk4_step, stiff_rhs, 0.0, 1.5, 1.0, 400)) < 1e-5
# Backward Euler on a nonlinear problem, y' = -y^3, exact solution 1 / sqrt(1 + 2t).
cubic_decay = backward_euler(lambda t, y: -y ** 3, lambda t, y: -3 * y * y, 0.0, 1.0, 1.0, 200)
assert abs(cubic_decay - 1 / math.sqrt(3)) < 1e-3
```

### Symplectic integrators

Some problems should conserve something forever. A frictionless mechanical system (a planet in orbit, a pendulum, a molecule) keeps its total energy constant. General-purpose solvers do not respect this: their small errors per step accumulate in one direction, and the energy drifts. For the oscillator $q' = p$, $p' = -q$, each Euler step multiplies the energy by exactly $1 + h^2$, so the orbit spirals outward without limit.

A **symplectic integrator** is built to preserve the geometric structure of such systems (it conserves volume in the space of positions and momenta). The standard one is **leapfrog**: half a step for the momentum, a full step for the position using the new momentum, and another half step for the momentum using the new position.

$$
p \leftarrow p - \tfrac{h}{2}\nabla U(q), \qquad q \leftarrow q + h\,p, \qquad p \leftarrow p - \tfrac{h}{2}\nabla U(q)
$$

It is second-order accurate, costs one gradient per step (the final half step merges with the next step's first), and is exactly reversible in time. It does not conserve energy exactly, but its energy error oscillates within a band of size $h^2$ and never drifts, however long the simulation runs.

This is why [Hamiltonian Monte Carlo](./bayesian-inference#hamiltonian-monte-carlo) uses leapfrog and not RK4. HMC proposes a new sample by simulating a frictionless particle on the landscape of the negative log posterior, then accepts or rejects based on the change in energy. Volume preservation and reversibility are what make that accept-reject rule correct, and bounded energy error is what keeps the acceptance rate high over long trajectories. A more accurate solver without those two properties would give a wrong sampler.

```python
def oscillator_euler(q, p, h, steps):
    for _ in range(steps):
        q, p = q + h * p, p - h * q
    return q, p


def oscillator_leapfrog(q, p, h, steps):
    for _ in range(steps):
        p -= h / 2 * q                                    # gradient of U(q) = q^2 / 2 is q
        q += h * p
        p -= h / 2 * q
    return q, p


energy = lambda q, p: 0.5 * (q * q + p * p)
# Euler multiplies the energy by (1 + h^2) every step: 0.5 becomes about 10,000 after 1000 steps.
assert math.isclose(energy(*oscillator_euler(1.0, 0.0, 0.1, 1000)), 0.5 * 1.01 ** 1000)
# Leapfrog: the energy error stays within h^2 / 8 of the start, with no drift, for as long as you like.
worst, state = 0.0, (1.0, 0.0)
for _ in range(5000):
    state = oscillator_leapfrog(*state, 0.1, 1)
    worst = max(worst, abs(energy(*state) - 0.5))
assert worst < 0.1 ** 2 / 8 + 1e-9
# Reversible: flip the momentum, run the same steps, and you are back where you started.
q_end, p_end = oscillator_leapfrog(1.0, 0.0, 0.1, 300)
q_back, p_back = oscillator_leapfrog(q_end, -p_end, 0.1, 300)
assert abs(q_back - 1.0) < 1e-12 and abs(p_back) < 1e-12
```

## Where this shows up in ML

### Gradient descent is Euler's method

Imagine the parameters sliding continuously downhill, always moving in the direction of steepest descent. That motion is the ODE

$$
\frac{d\boldsymbol{\theta}}{dt} = -\nabla L(\boldsymbol{\theta}),
$$

called **gradient flow**. Apply explicit Euler with step $h = \eta$:

$$
\boldsymbol{\theta}_{k+1} = \boldsymbol{\theta}_k - \eta\,\nabla L(\boldsymbol{\theta}_k).
$$

That is gradient descent, exactly. The learning rate is the time step.

Now the stability analysis transfers word for word. Near a minimum the loss is approximately quadratic, $L \approx \tfrac12 \boldsymbol{\theta}^\top H \boldsymbol{\theta}$, and gradient flow is the linear system $\boldsymbol{\theta}' = -H\boldsymbol{\theta}$, whose eigenvalues are $\lambda_i = -c_i$ where $c_i$ are the curvatures (the Hessian's eigenvalues). Euler's condition $h < 2/\lvert \lambda \rvert$ for the fastest mode reads

$$
\eta < \frac{2}{c_{\max}},
$$

which is the [learning-rate limit derived in the optimization chapter](./optimization#the-general-rule-the-limit-is-set-by-curvature). A loss that goes to `nan` because the learning rate is too high is explicit Euler leaving its stability region. And an **ill-conditioned** loss is a **stiff** ODE: the sharpest direction sets the step, the flattest direction sets how far you must travel, and their ratio, the condition number, is the number of steps. The zigzag across a ravine is the alternating-sign multiplier $1 - \eta c$ of a mode near the edge of stability.

The correspondence suggests what else could be tried. Backward Euler on gradient flow is unconditionally stable. It is known in optimization as the proximal point method, and each step requires solving an optimization problem of its own. Momentum corresponds to discretizing a second-order equation, a heavy ball rolling with friction.

```python
curvatures = np.array([1.0, 10.0])                        # Hessian eigenvalues of L = 0.5 * sum(c * theta^2)
loss_grad = lambda theta: curvatures * theta
flow_rhs = lambda t, theta: -loss_grad(theta)

theta0 = np.array([1.0, 1.0])
lr = 0.05
gd = theta0.copy()
for _ in range(50):
    gd = gd - lr * loss_grad(gd)                          # 50 steps of gradient descent
assert np.allclose(gd, integrate_ode(euler_step, flow_rhs, 0.0, theta0, 50 * lr, 50))    # = 50 Euler steps

# The stability limit is 2 / c_max = 0.2: just below converges, just above diverges.
run_gd = lambda eta: np.abs(integrate_ode(euler_step, flow_rhs, 0.0, theta0, 200 * eta, 200)).max()
assert run_gd(0.19) < 1e-3
assert run_gd(0.21) > 1e3
```

### Residual networks and neural ODEs

A [residual block](../deep-learning/architectures#residual-connections) computes

$$
\mathbf{x}_{l+1} = \mathbf{x}_l + F_l(\mathbf{x}_l).
$$

Compare Euler's method, $\mathbf{x}_{n+1} = \mathbf{x}_n + h\,f(t_n, \mathbf{x}_n)$. A residual network is an Euler discretization, with step size 1, of an ODE $d\mathbf{x}/dt = f(t, \mathbf{x})$ in which depth plays the role of time and each block supplies the velocity at its own time. This reading explains why residual networks tolerate great depth (each layer makes a small correction to a state that is carried forward) and why deleting a single block from a trained residual network often does little harm.

A **neural ODE** (Chen et al., 2018) takes the limit. Instead of a stack of distinct layers, one network $f_\theta(t, \mathbf{x})$ defines the velocity field, and the model's output is the solution of the ODE at a final time, computed by an off-the-shelf adaptive solver. Depth is no longer a hyperparameter: the solver takes as many steps as its tolerance demands, more for hard inputs and fewer for easy ones. Gradients can be obtained by solving a second, related ODE backward in time (the adjoint method), which avoids storing the intermediate states. Neural ODEs are not a standard architecture for large models, but the idea underlies continuous normalizing flows and the generative models of the next subsection.

### Sampling from diffusion and flow models is solving an ODE

A [flow-matching model](../deep-learning/generative-models#flow-matching) trains a network $v_\theta(x, t)$ to be a velocity field, and generates by starting from noise and integrating $dx/dt = v_\theta(x, t)$ from $t = 0$ to $t = 1$. A diffusion model's deterministic sampler is the same thing with a different path between noise and data (Song et al., 2021, call it the probability flow ODE). Generation **is** an initial value problem, and everything in the ODE section applies.

The cost model is unusual. The right-hand side is a full forward pass of a large network, so the cost of sampling is counted in the **number of function evaluations** (NFE), and nothing else matters. The original [DDPM sampler](../deep-learning/generative-models#ddpm-sampling) takes one step per noise level, a thousand in its original form. The question that produced a small research field is: how few evaluations can reach the same sample quality?

The answers are the ideas of this chapter.

- **Use a deterministic first-order solver with larger steps.** DDIM, which the generative models chapter describes, can be read as a first-order method for this ODE, and it needs far fewer steps than the original sampler.
- **Use a higher-order solver.** A method of order $p$ has error $h^p$, so for a given accuracy it needs far fewer, larger steps. Karras et al. (2022) settled on Heun's second-order method as the best tradeoff between truncation error and evaluations, and report high-quality images with 35 network evaluations.
- **Exploit the structure of the equation.** The diffusion ODE has a linear part that can be solved exactly by hand, leaving only the network-dependent part to be approximated. DPM-Solver (Lu et al., 2022) does this with a high-order method and produces good samples in 10 to 20 evaluations.
- **Choose the time steps unevenly.** As with adaptive quadrature, the trajectory is not equally hard everywhere. Samplers place more steps where it bends most.
- **Make the problem easier.** The error of every solver depends on how curved the trajectories are. A perfectly straight path is integrated exactly by a single Euler step, which is the [practical appeal of flow matching's straight-line paths](../deep-learning/generative-models#how-it-relates-to-diffusion).

The code makes the tradeoff concrete on a case with a known answer. Noise is $\mathcal{N}(0, 1)$, data are $\mathcal{N}(3, 0.2^2)$, and for straight-line paths between independent Gaussian noise and data the exact velocity field has a closed form, so there is no network and the only error is the solver's. Each method gets the same budget of evaluations.

```python
DATA_MEAN, DATA_STD = 3.0, 0.2
path_std = lambda t: math.sqrt((1 - t) ** 2 + (t * DATA_STD) ** 2)        # std of x_t = (1 - t) x_0 + t x_1


def true_velocity(t, x):
    """Exact marginal velocity field carrying N(0, 1) at t = 0 to N(3, 0.2^2) at t = 1."""
    d_std = (-(1 - t) + t * DATA_STD ** 2) / path_std(t)
    return DATA_MEAN + d_std / path_std(t) * (x - t * DATA_MEAN)


start_noise = np.random.default_rng(0).standard_normal(1000)
exact_samples = DATA_MEAN + DATA_STD * start_noise                        # where the exact flow takes each point


def sampler_error(step, evals_per_step, nfe):
    out = integrate_ode(step, true_velocity, 0.0, start_noise, 1.0, nfe // evals_per_step)
    return np.max(np.abs(out - exact_samples))


at_24 = [sampler_error(euler_step, 1, 24), sampler_error(heun_step, 2, 24), sampler_error(rk4_step, 4, 24)]
assert at_24[0] > 5 * at_24[1] > 25 * at_24[2]            # 24 evaluations: 0.08, 0.013, 0.002
# To match RK4 at 24 evaluations, Euler needs about a thousand.
assert sampler_error(euler_step, 1, 1000) > at_24[2]
# At a very small budget, higher order is not automatically better: 8 evaluations is 2 RK4 steps.
assert sampler_error(heun_step, 2, 8) < sampler_error(rk4_step, 4, 8)
```

The last assert is a reminder that "order" is a statement about small $h$. With only two or three steps the asymptotic regime has not started, and a lower-order method that takes more steps can win. That is the regime few-step samplers live in, and it is why the best choice was found by experiment. Reducing the count further, to one to four evaluations, is done by training (distilling the solver's trajectory into the network), not by a better solver.

### Stochastic differential equations and Euler-Maruyama

The original diffusion sampler adds fresh noise at every step, so it is not solving an ODE. It is solving a **stochastic differential equation** (SDE),

$$
dX = a(X, t)\,dt + b(X, t)\,dW,
$$

a drift $a$ plus random kicks of strength $b$ driven by Brownian motion $W$ ([Stochastic processes](./stochastic-processes) develops these). The analogue of Euler's method is **Euler-Maruyama**:

$$
X_{n+1} = X_n + a(X_n, t_n)\,h + b(X_n, t_n)\,\sqrt{h}\;\xi_n, \qquad \xi_n \sim \mathcal{N}(0, 1).
$$

The noise is scaled by $\sqrt h$, not $h$, because a Brownian increment over time $h$ has variance $h$. That square root makes SDE solvers less accurate than their ODE counterparts: Euler-Maruyama follows an individual random path with error of order $h^{1/2}$ (its **strong** order), though statistics of the distribution, such as means and variances, are accurate to order $h$ (its **weak** order). Sampling cares about the distribution, so the weak order is the relevant one. A DDPM reverse step, the Langevin dynamics used in score-based models and SGD with its mini-batch noise all have this drift-plus-scaled-noise form.

```python
def euler_maruyama_ou(h, steps, n_paths, seed):
    """dX = -X dt + sqrt(2) dW, whose stationary distribution is N(0, 1)."""
    rng = np.random.default_rng(seed)
    x = np.zeros(n_paths)
    for _ in range(steps):
        x = x - h * x + math.sqrt(2 * h) * rng.standard_normal(n_paths)
    return x


ou = euler_maruyama_ou(h=0.1, steps=150, n_paths=50_000, seed=0)
assert abs(ou.mean()) < 0.02
# The discretized chain's stationary variance is 1 / (1 - h / 2) = 1.053, not 1: an O(h) bias.
assert abs(ou.var() - 1 / (1 - 0.1 / 2)) < 0.02
assert abs(euler_maruyama_ou(0.02, 500, 50_000, 1).var() - 1 / (1 - 0.02 / 2)) < 0.02     # smaller h, smaller bias
```

## Which method for which problem

| Problem | Method | Error | When to use it |
|---|---|---|---|
| Root of $f$ in a bracket | bisection | halves per step | always works; the fallback |
| Root, derivative known | Newton | squares per step | good starting guess, simple root |
| Root, no derivative | secant | order 1.62 | cheap steps; same risks as Newton |
| Root, in a library | bracketing hybrid (Brent) | fast and guaranteed | the default in one dimension |
| $n$ equations, $n$ unknowns | Newton with a linear solve | squares per step | needs a Jacobian and a good start |
| Function from samples | piecewise linear | $O(h^2)$ | simple, never oscillates |
| Smooth curve from samples | cubic spline | $O(h^4)$ | animation, lookup tables |
| Function you can sample anywhere | polynomial at Chebyshev nodes | geometric for smooth $f$ | never equally spaced at high degree |
| Noisy samples | least squares | set by the noise | fit, do not interpolate |
| Derivative for testing | central difference, $h \approx 10^{-5}$ | $O(h^2)$, about 11 digits | gradient checks, black boxes |
| Derivative for training | automatic differentiation | exact to rounding | everything else |
| Integral, 1 to 3 dimensions | Simpson, adaptive or Gaussian | $O(h^4)$ or better | smooth integrands |
| Integral, many dimensions | Monte Carlo | $\sigma / \sqrt N$ | any dimension |
| Smooth ODE, low accuracy | Euler | $O(h)$ | gradient descent, quick sketches |
| Smooth ODE, general | RK4 or an adaptive embedded pair | $O(h^4)$ | the default |
| Stiff ODE | implicit (backward Euler and relatives) | $O(h)$ and up | fast and slow scales together |
| Energy-conserving dynamics | leapfrog | $O(h^2)$, no drift | physics, HMC |
| SDE | Euler-Maruyama | strong $h^{1/2}$, weak $h$ | diffusion sampling, Langevin |

## Common traps

- **Testing floats with `==`.** Compare with a relative tolerance and an absolute floor. Exact equality is only for values no arithmetic has touched.
- **"Smaller h is always more accurate."** For finite differences the error has a minimum, near $10^{-8}$ for forward and $10^{-5}$ for central differences in double precision. Below it, rounding dominates and the answer gets worse.
- **Blaming the method for the problem's conditioning, or the reverse.** The naive quadratic formula fails on a well-conditioned problem (an unstable algorithm). No algorithm recovers digits that an ill-conditioned problem has already destroyed.
- **Subtracting nearly equal numbers and trusting the result.** If a formula has $a - b$ with $a \approx b$, look for an algebraic rewrite or a library function (`log1p`, `expm1`, `hypot`, `logsumexp`).
- **Writing your own softmax without subtracting the maximum.** It works in every test with small logits and overflows in production.
- **Expecting Newton's method to converge from anywhere.** Its quadratic convergence is local. Far from the root it can diverge or cycle, so pair it with a bracket or a step-size safeguard.
- **Raising the polynomial degree to improve an equally spaced fit.** This makes it worse (Runge). Use Chebyshev nodes, splines or least squares.
- **Confusing local and global error.** Euler's per-step error is $O(h^2)$, but it is a first-order method, because the number of steps grows like $1/h$.
- **Comparing solvers by step count.** RK4 costs four evaluations per step. Compare at equal function evaluations.
- **Assuming a high-order method is stable.** Order is about accuracy as $h \to 0$. Stability is about what happens at the $h$ you actually use. On a stiff problem RK4 blows up almost as readily as Euler.
- **Reading a blown-up solution as a bug in the model.** Growing oscillations with alternating sign are the signature of an explicit method outside its stability region. Reduce the step (or the learning rate) or go implicit.
- **Using a grid in high dimensions.** Ten points per axis in 20 dimensions is $10^{20}$ evaluations. Above a handful of dimensions, sample.
- **Using a general-purpose ODE solver for long Hamiltonian simulations.** The energy drifts. Use a symplectic method.

## Explain it simply

Computers cannot do calculus exactly. They can only do arithmetic, a finite number of times, on numbers with about sixteen digits. Numerical methods are the recipes for getting calculus-quality answers out of that, along with an honest estimate of how far off the answer is.

**The analogy.** You are crossing unfamiliar country with a compass and a set of directions that change from place to place: "at this spot, head northeast". You cannot read the directions continuously, only when you stop. The simplest plan is to read them, walk a fixed distance in a straight line, stop and read again. That is **Euler's method**. If the path curves, each straight leg drifts off it, and the drifts add up. Shorter legs help, but slowly: halving the leg length only halves the final miss. A cleverer walker scouts ahead before committing. She walks half a leg, reads the directions there, comes back, and uses a blend of what she found to choose one good heading for the whole leg. That is **Runge-Kutta**: more looking per leg, but each leg is so much better aimed that she needs far fewer of them. Generating an image with a diffusion model is this walk, from pure noise to a picture, where every look at the directions costs one run of a huge neural network. Fewer, smarter legs means faster images.

Three things can spoil any such calculation. The recipe itself cuts corners (straight legs on a curved path). The measuring tape has only so many tick marks, and subtracting two long, nearly equal measurements leaves you with nothing but the tape's own imprecision. And some questions are simply touchy: a hair's difference at the start gives a mile's difference at the end, and no amount of care can fix that.

Then there is the path along a cliff edge. One side falls away steeply, so any small misstep must be corrected at once. A walker who looks only where she is must take tiny steps the whole way, even where the path is straight. That is a **stiff** problem. The fix is to aim each step by where it will land instead of where it starts, which costs more thought per step but allows long strides. And when a problem lives in many dimensions at once, careful grids become impossible, and the best strategy turns out to be the crudest: try random points and average.

## Practice questions

1. Name the three sources of error in a numerical computation. For the forward difference $(f(x + h) - f(x))/h$ with $h = 10^{-12}$ in double precision, which one dominates and why?
2. Solve $x^2 - 10^{6} x + 1 = 0$ for its smaller root. Why does the textbook formula lose digits here, and what do you compute instead?
3. Why does a softmax implementation subtract the maximum logit before exponentiating? Show that the result is unchanged.
4. Run two steps of Newton's method on $f(x) = x^2 - 3$ from $x_0 = 2$. How many correct digits would you expect after two more steps?
5. The iteration $x_{k+1} = g(x_k)$ with $g(x) = 1 + \tfrac12 \sin x$ is started from $x_0 = 0$. Must it converge? At what rate, at worst?
6. You interpolate a smooth function at 30 equally spaced points with a degree-29 polynomial and see huge oscillations near the ends. Name the effect and give two fixes.
7. Derive the optimal step size for the central difference, given truncation error $\tfrac{h^2}{6}\lvert f''' \rvert$ and rounding error $\varepsilon \lvert f \rvert / h$. What changes in single precision?
8. A code computes an integral with $n = 100$ and $n = 200$ panels and the errors are $3.2 \times 10^{-6}$ and $2.0 \times 10^{-7}$. What is the order of the rule, and which rule is it likely to be?
9. You need an expectation over a 50-dimensional distribution to two digits. Why not Simpson's rule? What does Monte Carlo cost, and what does a third digit cost?
10. Apply explicit Euler to $y' = -50y$ with $h = 0.05$. What happens, and what is the largest stable $h$? What does backward Euler do with the same $h$?
11. Explain the sentence "gradient descent is Euler's method". What does it predict about the largest usable learning rate on a loss whose largest Hessian eigenvalue is 400?
12. A diffusion sampler uses 50 Euler steps. Someone proposes Heun's method with 50 steps. Is that a fair comparison? What would you compare, and why might a higher-order method not help at 4 evaluations?

::: details Answers
1. Rounding (finite-precision arithmetic), truncation (the method replaces a limit by a finite step) and conditioning (sensitivity of the exact answer to the input). At $h = 10^{-12}$ rounding dominates: the numerator's absolute error is about $\varepsilon \lvert f \rvert \approx 10^{-16}$, and dividing by $h$ gives about $10^{-4}$, while the truncation error $\tfrac{h}{2} f''$ is only about $10^{-12}$.
2. The roots are near $10^6$ and $10^{-6}$. The small one is $\big(10^6 - \sqrt{10^{12} - 4}\big)/2$, a difference of two numbers that agree to about 12 digits, so only about 4 of the 16 digits survive. Compute the large root, where the two terms add: $q = \tfrac12\big(10^6 + \sqrt{10^{12} - 4}\big) \approx 10^6$, then use the product of the roots: $x_{\text{small}} = c / q = 1/q \approx 1.000000000001 \times 10^{-6}$.
3. $e^{z_i}$ overflows for large logits (above about 709 in double precision, 88 in single, 11 in half), giving infinity divided by infinity. With $m = \max_j z_j$: $\dfrac{e^{z_i - m}}{\sum_j e^{z_j - m}} = \dfrac{e^{-m} e^{z_i}}{e^{-m}\sum_j e^{z_j}} = \dfrac{e^{z_i}}{\sum_j e^{z_j}}$. After the shift the largest exponent is 0, so nothing overflows and the denominator is at least 1.
4. $x_{k+1} = \tfrac12(x_k + 3/x_k)$. $x_1 = \tfrac12(2 + 1.5) = 1.75$. $x_2 = \tfrac12(1.75 + 1.7142857) = 1.7321429$. The root is $1.7320508$, so the error is $9 \times 10^{-5}$: about 4 correct digits. Each step roughly doubles that: about 8 after the third step and all 16 after the fourth.
5. Yes. $\lvert g'(x) \rvert = \tfrac12 \lvert \cos x \rvert \le \tfrac12 < 1$ everywhere, so $g$ is a contraction on the whole line, the fixed point is unique, and the iteration converges from any start. The error at least halves each step (linear convergence with rate at most $\tfrac12$).
6. Runge's phenomenon: for equally spaced nodes the node polynomial is large near the ends of the interval, and high-degree interpolation also amplifies any noise. Fixes: sample at Chebyshev nodes if you can choose the points, use a piecewise low-degree interpolant such as a cubic spline, or fit a lower-degree polynomial by least squares.
7. $E(h) = \tfrac{h^2}{6}\lvert f''' \rvert + \varepsilon \lvert f \rvert / h$. Setting $E'(h) = \tfrac{h}{3}\lvert f''' \rvert - \varepsilon \lvert f \rvert / h^2 = 0$ gives $h^3 = 3\varepsilon \lvert f \rvert / \lvert f''' \rvert$, so $h^* \approx \varepsilon^{1/3}$, about $6 \times 10^{-6}$ in double precision with error near $\varepsilon^{2/3} \approx 10^{-11}$. In single precision $\varepsilon \approx 1.2 \times 10^{-7}$, so $h^* \approx 5 \times 10^{-3}$ and the best error is about $10^{-5}$.
8. The ratio is $16 = 2^4$, so the rule is fourth order: most likely Simpson's rule. The trapezoid or midpoint rule would give a ratio of 4.
9. A grid with only 2 points per axis needs $2^{50} \approx 10^{15}$ evaluations, and a rule of order 4 converges like $N^{-4/50}$ in the total work, which is hopeless. Monte Carlo's error is $\sigma_f / \sqrt N$ whatever the dimension: two digits (relative error about 0.01 when $\sigma_f$ is comparable to the answer) takes on the order of $10^4$ samples. A third digit needs 100 times as many, about $10^6$.
10. The multiplier is $1 + h\lambda = 1 - 2.5 = -1.5$, so the iterates alternate in sign and grow by 50% per step, while the true solution decays to zero. Stability requires $h < 2/50 = 0.04$. Backward Euler's multiplier is $1/(1 - h\lambda) = 1/3.5 \approx 0.286$: it decays monotonically, as the true solution does, though not at the exact rate.
11. Gradient flow is the ODE $\boldsymbol{\theta}' = -\nabla L(\boldsymbol{\theta})$. One explicit Euler step of size $\eta$ is $\boldsymbol{\theta} - \eta \nabla L(\boldsymbol{\theta})$, the gradient descent update. Near a minimum the flow is linear with rates equal to the Hessian eigenvalues, and Euler is stable only for $h < 2/\lvert \lambda \rvert_{\max}$, so the learning rate must satisfy $\eta < 2/400 = 0.005$. Above that the sharpest direction oscillates with growing amplitude.
12. No. Heun's method evaluates the network twice per step, so 50 Heun steps cost 100 evaluations. Compare at equal NFE: 50 Euler steps against 25 Heun steps. Being second order, Heun at 25 steps is usually more accurate, or can match Euler's quality with fewer evaluations. At 4 evaluations it has only 2 steps. Order describes how the error shrinks as $h \to 0$, and with $h = 0.5$ the neglected higher-order terms are not small, so the advantage is not guaranteed.
:::

```python
def test_practice_answers():
    # Q1: at h = 1e-12 the forward-difference error is rounding-sized, far above the truncation term.
    assert fwd_err(1e-12) > 1e-6 > 1e-12 * math.e / 2

    # Q2: the stable formula keeps every digit, the naive one loses most of them.
    naive_small = (1e6 - math.sqrt(1e12 - 4)) / 2
    stable_small, _ = quadratic_stable(1.0, -1e6, 1.0)
    reference = 1e-6 * (1 + 1e-12)                          # small root to first order
    assert abs(stable_small - reference) / reference < 1e-15
    assert abs(naive_small - reference) / reference > 1e-7

    # Q3
    assert np.allclose(softmax(np.array([3.0, 1.0, 0.2])), softmax(np.array([3.0, 1.0, 0.2]) + 500.0))

    # Q4
    q4 = newton(lambda x: x * x - 3, lambda x: 2 * x, 2.0, 4)
    assert q4[1] == 1.75 and abs(q4[2] - 1.7321429) < 1e-7
    assert abs(q4[2] - math.sqrt(3)) < 1e-4 and abs(q4[4] - math.sqrt(3)) < 1e-15

    # Q5
    q5 = fixed_point(lambda x: 1 + 0.5 * math.sin(x), 0.0, 60)
    assert abs(q5[-1] - (1 + 0.5 * math.sin(q5[-1]))) < 1e-15
    assert all(abs(q5[k + 1] - q5[-1]) <= 0.5 * abs(q5[k] - q5[-1]) + 1e-15 for k in range(20))

    # Q6
    assert interpolation_error(np.linspace(-1, 1, 30)) > 100 * interpolation_error(chebyshev_nodes(29))

    # Q7
    assert 5e-6 < (3 * EPS) ** (1 / 3) < 1e-5
    assert 4e-3 < (3 * 2.0 ** -23) ** (1 / 3) < 8e-3

    # Q8
    assert observed_order(3.2e-6, 2.0e-7) == 4.0

    # Q10
    decay = lambda t, y: -50 * y
    assert math.isclose(integrate_ode(euler_step, decay, 0.0, 1.0, 0.5, 10), (-1.5) ** 10)
    assert abs(integrate_ode(euler_step, decay, 0.0, 1.0, 39 * 0.039, 39)) < 1.0      # h = 0.039 < 0.04
    assert math.isclose(backward_euler(decay, lambda t, y: -50.0, 0.0, 1.0, 0.05, 1), 1 / 3.5)

    # Q11
    sharp = lambda t, th: -400 * th
    assert abs(integrate_ode(euler_step, sharp, 0.0, 1.0, 300 * 0.0049, 300)) < 1e-2
    assert abs(integrate_ode(euler_step, sharp, 0.0, 1.0, 300 * 0.0051, 300)) > 1e2

    # Q12: at equal NFE = 50, Heun (25 steps) beats Euler (50 steps) on the sampling ODE.
    assert sampler_error(heun_step, 2, 50) < sampler_error(euler_step, 1, 50)
```

## Further reading

- [Tobin Driscoll and Richard Braun, *Fundamentals of Numerical Computation*](https://fncbook.com/) (free online edition, with Julia, MATLAB and Python versions): a full first course. Chapters on roots of nonlinear equations, piecewise interpolation, initial-value problems and global function approximation cover this chapter's ground at textbook length.
- [David Goldberg, "What Every Computer Scientist Should Know About Floating-Point Arithmetic"](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html), *ACM Computing Surveys*, 1991 (reprint hosted by Oracle): the classic account of rounding, cancellation and the IEEE standard.
- [Chen, Rubanova, Bettencourt and Duvenaud, "Neural Ordinary Differential Equations"](https://arxiv.org/pdf/1806.07366), NeurIPS 2018: residual networks as Euler discretizations, and networks defined by an ODE solver.
- [Song, Sohl-Dickstein, Kingma, Kumar, Ermon and Poole, "Score-Based Generative Modeling through Stochastic Differential Equations"](https://arxiv.org/pdf/2011.13456), ICLR 2021: diffusion models as SDEs, and the probability flow ODE that makes sampling an initial value problem.
- [Karras, Aittala, Aila and Laine, "Elucidating the Design Space of Diffusion-Based Generative Models"](https://arxiv.org/abs/2206.00364), 2022: a careful study of solver choice, step placement and their effect on the number of network evaluations.
- [Lu, Zhou, Bao, Chen, Li and Zhu, "DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling in Around 10 Steps"](https://arxiv.org/abs/2206.00927), 2022: a high-order solver that handles the linear part of the diffusion ODE analytically.
