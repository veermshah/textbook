---
title: "Constrained optimization and duality"
description: "Lagrange multipliers, KKT conditions, Lagrangian duality and Slater's condition, the SVM dual derived step by step, and where constraints appear in ML."
seoTitle: "Lagrange multipliers, KKT and duality, explained"
---

# Constrained optimization and duality

**Constrained optimization** finds the best point among those that satisfy some conditions, such as "the probabilities sum to 1" or "every training point is on the right side of the margin". **Lagrange multipliers** and the **KKT conditions** describe what the optimum looks like, and **duality** turns the problem into a second problem about the constraints themselves, which is where support vector machines get their support vectors and their kernels.

## Where this fits

[Optimization basics](./optimization) was about walking downhill with no fences. It ended with one paragraph on Lagrange multipliers. This chapter builds that paragraph into the full theory, because a surprising amount of machine learning is constrained:

- A [support vector machine](../ml/svm-and-knn) maximizes a margin **subject to** every point being classified correctly. Its famous properties (sparse support vectors, kernels) come from the dual problem, which the SVM chapter states without deriving. It is derived here.
- Softmax and the exponential family are what you get when you maximize entropy **subject to** matching some averages.
- TRPO and PPO in [Actor-critic methods and PPO](../reinforcement-learning/actor-critic-and-ppo) improve a policy **subject to** a limit on how far it moves.
- Regularization is a constraint in disguise: an L2 penalty is the multiplier for a bound on the weights' size.

You need gradients from [Calculus for ML](./calculus), convexity and gradient descent from [Optimization basics](./optimization), and dot products and eigenvalues from [Linear algebra for ML](./linear-algebra).

## The problem and its vocabulary

A constrained problem in **standard form** is

$$
\begin{aligned}
\min_{x \in \mathbb{R}^n} \quad & f(x) \\
\text{subject to} \quad & g_i(x) \le 0, \quad i = 1, \ldots, m \\
& h_j(x) = 0, \quad j = 1, \ldots, p
\end{aligned}
$$

$f$ is the **objective**, the $g_i$ are **inequality constraints** and the $h_j$ are **equality constraints**. Any constraint can be put in this shape: $x_1 \ge 3$ becomes $3 - x_1 \le 0$, and maximizing $f$ is minimizing $-f$.

- The **feasible set** is the set of points satisfying every constraint.
- The **optimal value** $p^\star$ is the smallest value of $f$ on the feasible set, and an optimal point $x^\star$ achieves it.
- An inequality constraint is **active** (or tight) at $x$ if $g_i(x) = 0$, so $x$ sits on its boundary, and **inactive** if $g_i(x) < 0$.

## Convex sets and convex problems

[Optimization basics](./optimization#convexity-when-downhill-is-enough) defined convex **functions** with the chord test. Constraints need the matching idea for **sets**.

A set $C$ is **convex** if the straight segment between any two of its points stays inside it: for $x, y \in C$ and $t \in [0, 1]$, the point $t x + (1 - t) y$ is in $C$.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 320 150" width="320" role="img" aria-label="Left: an oval, a convex set, where the segment between two points stays inside. Right: a crescent, not convex, where the segment between two points leaves the set.">
<g fill="none" stroke="currentColor">
<ellipse cx="72" cy="70" rx="55" ry="42" stroke-width="1.8"/>
<path d="M45 85 L108 56" stroke-width="1.3" stroke-dasharray="5 3"/>
<path d="M190 30 C300 10, 310 130, 200 115 C255 100, 255 45, 190 30 Z" stroke-width="1.8"/>
<path d="M224 34 L231 110" stroke-width="1.3" stroke-dasharray="5 3"/>
</g>
<g fill="currentColor">
<circle cx="45" cy="85" r="3"/><circle cx="108" cy="56" r="3"/>
<circle cx="224" cy="34" r="3"/><circle cx="231" cy="110" r="3"/>
</g>
<g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
<text x="72" y="138">convex</text><text x="245" y="138">not convex</text>
<text x="210" y="74" text-anchor="end">leaves the set</text>
</g>
</svg>
</div>
<figcaption>A set is convex when every segment between two of its points stays inside. The crescent fails: the dashed segment crosses the gap.</figcaption>
</figure>

The facts that make constraints easy to reason about:

- Half-spaces $\{x : a^\top x \le b\}$, balls $\{x : \lVert x - c \rVert \le r\}$ and the probability simplex $\{x : x \ge 0,\ \sum_i x_i = 1\}$ are convex.
- **Intersections of convex sets are convex.** So a list of convex constraints, all imposed together, gives a convex feasible set.
- If $g$ is a convex function, the **sublevel set** $\{x : g(x) \le 0\}$ is convex. That is why inequality constraints are written with convex $g_i$ on the left and $\le 0$.
- An equality $h(x) = 0$ is convex only when $h$ is **affine** ($a^\top x - b$). A curved equality such as $x_1^2 + x_2^2 = 1$ is a circle, not a disk, and the segment between two points on a circle leaves it.

A **convex optimization problem** has a convex objective, convex inequality constraint functions and affine equality constraints. For such problems the main theorem of [Optimization basics](./optimization) survives the fences: **every local minimum on the feasible set is a global minimum**, by the same argument (a strictly better feasible point would pull nearby points down along the segment, and the segment stays feasible).

## Equality constraints and Lagrange multipliers

### The geometry: gradients line up

Minimize $f(x, y) = x^2 + y^2$ (squared distance from the origin) on the line $h(x, y) = x + y - 1 = 0$.

Picture the level curves of $f$, circles around its unconstrained minimum, and the constraint line cutting through them. Walk along the line. At a point where the line **crosses** a level curve, you can keep walking in one direction and reach a smaller circle, so that point is not optimal. At the best point, the line just **touches** a level curve without crossing it. Touching means tangent, and two curves that are tangent at a point have parallel normals there. The normal of a level curve of $f$ is $\nabla f$, and the normal of the constraint is $\nabla h$.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 320 200" width="320" role="img" aria-label="Concentric circles are level curves of f around its minimum. A straight constraint line crosses the outer circle and is tangent to a middle circle. At the tangent point the gradient of f and the gradient of h are parallel, pointing in opposite directions.">
<defs><marker id="arrco1" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
<g fill="none" stroke="currentColor">
<circle cx="200" cy="90" r="25" stroke-width="1" opacity="0.7"/>
<circle cx="200" cy="90" r="53.7" stroke-width="1" opacity="0.7"/>
<circle cx="200" cy="90" r="80" stroke-width="1" opacity="0.7"/>
<path d="M30 65 L290 195" stroke-width="1.8"/>
<path d="M176 138 L163 165" stroke-width="1.6" marker-end="url(#arrco1)"/>
<path d="M176 138 L189 111" stroke-width="1.6" marker-end="url(#arrco1)"/>
<path d="M90 95 L120 110" stroke-width="1.4" stroke-dasharray="4 3" marker-end="url(#arrco1)"/>
</g>
<g fill="currentColor">
<circle cx="200" cy="90" r="3"/><circle cx="176" cy="138" r="4"/><circle cx="90" cy="95" r="3"/>
</g>
<g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
<text x="208" y="86">min of f</text>
<text x="146" y="178">∇f</text><text x="194" y="108">∇h</text>
<text x="258" y="168">h(x) = 0</text>
<text x="8" y="126">here f still drops</text><text x="8" y="140">along the line</text>
</g>
</svg>
</div>
<figcaption>Level curves of f (circles) and the constraint line. Where the line crosses a level curve, sliding along it lowers f. At the optimum the line is tangent to a level curve, so ∇f and ∇h are parallel (large dot).</figcaption>
</figure>

The same argument in symbols: if $\nabla f$ had any component **along** the constraint surface, a small step in the opposite direction along the surface would stay feasible and lower $f$. So at a constrained optimum, $\nabla f$ is perpendicular to the surface, which means it is a multiple of $\nabla h$:

$$
\nabla f(x^\star) + \nu\, \nabla h(x^\star) = 0, \qquad h(x^\star) = 0
$$

for some number $\nu$, the **Lagrange multiplier**. (Writing $+\nu$ or $-\nu$ is a convention; the sign of $\nu$ is free for equality constraints.) With several equality constraints, the constraint surface's normals are all the $\nabla h_j$, and the condition becomes $\nabla f + \sum_j \nu_j \nabla h_j = 0$.

### The Lagrangian packages it

Define the **Lagrangian**

$$
L(x, \nu) = f(x) + \sum_j \nu_j\, h_j(x).
$$

Setting its gradient with respect to $x$ to zero gives the parallel-gradients condition, and setting its gradient with respect to $\nu$ to zero gives back the constraints $h_j(x) = 0$. So **the constrained optimum is a stationary point of the Lagrangian**. You traded a constrained problem in $n$ variables for an unconstrained stationarity problem in $n + p$ variables.

**Worked example.** For $f = x^2 + y^2$ and $h = x + y - 1$:

$$
\frac{\partial L}{\partial x} = 2x + \nu = 0, \qquad
\frac{\partial L}{\partial y} = 2y + \nu = 0, \qquad
x + y = 1.
$$

The first two give $x = y = -\nu/2$, the third gives $x = y = \tfrac12$, so $\nu = -1$ and the minimum value is $\tfrac12$.

**A second example: PCA.** Maximize the variance $w^\top C w$ along a unit direction, where $C$ is a covariance matrix: $h(w) = w^\top w - 1 = 0$. The Lagrangian $w^\top C w - \nu (w^\top w - 1)$ has gradient $2 C w - 2 \nu w$, so $C w = \nu w$. The optimal directions are **eigenvectors** of $C$, and the variance at one of them is $w^\top C w = \nu$, its eigenvalue. The largest eigenvalue wins. That is exactly the PCA result from [Linear algebra for ML](./linear-algebra).

### What the multiplier means

The multiplier is a **price**: it says how fast the optimal value changes if you loosen the constraint. If the constraint $h(x) = 0$ is changed to $h(x) = u$, then near $u = 0$

$$
\frac{d p^\star(u)}{d u} = -\nu^\star.
$$

In the example, moving the line to $x + y = 1 + u$ gives $p^\star(u) = (1 + u)^2 / 2$, with derivative $1$ at $u = 0$, and indeed $-\nu^\star = 1$. In economics the multiplier is the **shadow price** of a resource: how much more profit one more unit of it would buy.

For an equality-constrained quadratic objective, the stationarity conditions are linear, so one linear solve finds $x^\star$ and $\nu^\star$ together:

```python
import itertools

import numpy as np


def solve_equality_qp(P, q, A, b):
    """Minimize 0.5 x^T P x + q^T x subject to A x = b, via the linear KKT system."""
    n, p = P.shape[0], A.shape[0]
    kkt = np.block([[P, A.T], [A, np.zeros((p, p))]])
    sol = np.linalg.solve(kkt, np.concatenate([-q, b]))
    return sol[:n], sol[n:]                              # x*, nu*


# min x^2 + y^2 subject to x + y = 1   (P = 2I, so 0.5 x^T P x = x^2 + y^2)
P2, q2, A_line = 2 * np.eye(2), np.zeros(2), np.array([[1.0, 1.0]])
x_eq, nu_eq = solve_equality_qp(P2, q2, A_line, np.array([1.0]))
assert np.allclose(x_eq, [0.5, 0.5]) and np.allclose(nu_eq, [-1.0])
assert np.allclose(P2 @ x_eq + q2, -nu_eq[0] * A_line[0])  # gradients parallel


def optimal_value(u):
    x, _ = solve_equality_qp(P2, q2, A_line, np.array([1.0 + u]))
    return x @ x


slope = (optimal_value(1e-6) - optimal_value(-1e-6)) / 2e-6
assert np.isclose(slope, -nu_eq[0])                      # the multiplier is the price of the constraint

# PCA as a Lagrange problem: the best unit direction is the top eigenvector, and nu is its eigenvalue.
rng = np.random.default_rng(0)
data = rng.normal(size=(500, 3)) @ np.array([[3.0, 0, 0], [1.0, 1.0, 0], [0, 0, 0.3]])
cov = np.cov(data.T)
eigvals, eigvecs = np.linalg.eigh(cov)
top = eigvecs[:, -1]
random_dirs = rng.normal(size=(2000, 3))
random_dirs /= np.linalg.norm(random_dirs, axis=1, keepdims=True)
assert np.einsum("ij,jk,ik->i", random_dirs, cov, random_dirs).max() <= top @ cov @ top + 1e-12
assert np.isclose(top @ cov @ top, eigvals[-1])
```

## Inequality constraints and the KKT conditions

### Two cases, one rule

An inequality constraint $g(x) \le 0$ is a fence you may stand anywhere behind. At the optimum one of two things is true:

1. **The fence is not touched** ($g(x^\star) < 0$). Then small steps in every direction stay feasible, so the point must be an ordinary unconstrained minimum: $\nabla f(x^\star) = 0$. The constraint plays no role, and its multiplier is $\lambda = 0$.
2. **You are leaning on the fence** ($g(x^\star) = 0$). Then it acts like an equality: $\nabla f + \lambda \nabla g = 0$. But there is an extra condition. The fence can only push you **back**, never pull you **out**. $\nabla g$ points out of the feasible region (the direction in which $g$ grows), and downhill $-\nabla f$ must point into the fence, toward the outside. So $-\nabla f = \lambda \nabla g$ with $\lambda \ge 0$. If $\lambda$ were negative, downhill would point back into the feasible region, and you could simply walk away from the fence and do better.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 340 150" width="340" role="img" aria-label="Two panels with a parabola and a wall, feasible region to the left of the wall. Left: the minimum is left of the wall, the wall is not touched and lambda is zero. Right: the parabola's minimum is beyond the wall, so the best feasible point is at the wall and lambda is positive.">
<defs><marker id="arrco2" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
<g fill="none" stroke="currentColor">
<polyline stroke-width="1.6" points="15,30.0 20,46.8 25,61.6 30,74.4 35,85.3 40,94.2 45,101.1 50,106.0 55,109.0 60,110.0 65,109.0 70,106.0 75,101.1 80,94.2 85,85.3 90,74.4 95,61.6 100,46.8 105,30.0"/>
<path d="M125 20 L125 120" stroke-width="2.4"/>
<path d="M125 30 L133 22 M125 50 L133 42 M125 70 L133 62 M125 90 L133 82 M125 110 L133 102" stroke-width="1"/>
<polyline stroke-width="1.6" points="200,30.0 205,39.7 210,48.8 215,57.2 220,65.0 225,72.2 230,78.8 235,84.7 240,90.0 245,94.7 250,98.8 255,102.2 260,105.0 265,107.2 270,108.8 275,109.7 280,110.0 285,109.7 290,108.8 295,107.2 300,105.0 305,102.2 310,98.8 315,94.7 320,90.0 325,84.7 330,78.8"/>
<path d="M240 20 L240 120" stroke-width="2.4"/>
<path d="M240 30 L248 22 M240 50 L248 42 M240 70 L248 62 M240 90 L248 82 M240 110 L248 102" stroke-width="1"/>
<path d="M240 90 L214 90" stroke-width="1.5" marker-end="url(#arrco2)"/>
</g>
<g fill="currentColor">
<circle cx="60" cy="110" r="4"/><circle cx="240" cy="90" r="4"/><circle cx="280" cy="110" r="2.5" opacity="0.6"/>
</g>
<g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
<text x="70" y="140">wall unused: λ = 0</text>
<text x="255" y="140">pressed on wall: λ &gt; 0</text>
<text x="200" y="104">push</text>
</g>
</svg>
</div>
<figcaption>Complementary slackness in one dimension, with the feasible side to the left of each wall. Either the minimum is inside and the wall exerts no force, or the minimum is beyond the wall, the solution sits on it, and the wall pushes back with force λ.</figcaption>
</figure>

Both cases are captured by one equation, **complementary slackness**:

$$
\lambda_i \, g_i(x^\star) = 0 \quad \text{for every } i.
$$

For each constraint, at least one of the two factors is zero: either the constraint is slack ($g_i < 0$) and its multiplier is zero, or the multiplier is positive and the constraint is tight. A fence only pushes when you lean on it.

### The KKT conditions

Put together, with Lagrangian $L(x, \lambda, \nu) = f(x) + \sum_i \lambda_i g_i(x) + \sum_j \nu_j h_j(x)$, the **Karush-Kuhn-Tucker (KKT) conditions** for $x^\star$ with multipliers $\lambda^\star, \nu^\star$ are:

| Condition | Equation | Meaning |
|---|---|---|
| Stationarity | $\nabla f(x^\star) + \sum_i \lambda_i^\star \nabla g_i(x^\star) + \sum_j \nu_j^\star \nabla h_j(x^\star) = 0$ | The forces balance |
| Primal feasibility | $g_i(x^\star) \le 0$, $\ h_j(x^\star) = 0$ | The point obeys the constraints |
| Dual feasibility | $\lambda_i^\star \ge 0$ | Fences push, never pull |
| Complementary slackness | $\lambda_i^\star g_i(x^\star) = 0$ | Only touched fences push |

Two facts tell you how to use them:

- **For a convex problem, KKT is sufficient.** Any point with multipliers satisfying all four conditions is a global optimum. This is the workhorse: guess which constraints are active, solve the resulting equations, check the signs.
- **KKT is necessary under a mild regularity condition** (a "constraint qualification"). For convex problems, Slater's condition (below) is enough. Without one, an optimum can fail to satisfy KKT. The example under Slater's condition shows how.

**Worked example.** Minimize $(x - 2)^2 + (y - 2)^2$ subject to $x + y \le 2$. The unconstrained minimum $(2, 2)$ violates the constraint ($4 > 2$), so guess it is active. Stationarity gives $2(x - 2) + \lambda = 0$ and $2(y - 2) + \lambda = 0$, so $x = y = 2 - \lambda/2$. Activity gives $x + y = 2$, so $x = y = 1$ and $\lambda = 2 \ge 0$. All four conditions hold, the problem is convex, so $(1, 1)$ is the answer. Change the constraint to $x + y \le 5$ and the same guess would give $\lambda = -1 < 0$: the guess is wrong, the constraint is inactive, and the answer is $(2, 2)$ with $\lambda = 0$.

### A small QP, solved two ways and checked

A **quadratic program** (QP) has a convex quadratic objective and linear constraints:

$$
\min_x \ \tfrac12 x^\top P x + q^\top x \quad \text{subject to} \quad A x \le b,
$$

with $P$ positive definite. With few constraints, you can try every guess of the active set, solve the linear system for it, and keep the guess whose solution is feasible with non-negative multipliers. That is exponential in the number of constraints, but it makes a trustworthy reference. Below it is compared with the dual method of the next section, and the KKT conditions are checked numerically.

```python
def kkt_residuals(P, q, A, b, x, lam, tol=1e-6):
    """Check the four KKT conditions for min 0.5 x'Px + q'x s.t. Ax <= b. Returns the worst violation of each."""
    return {
        "stationarity": np.abs(P @ x + q + A.T @ lam).max(),
        "primal feasibility": max(0.0, (A @ x - b).max()),
        "dual feasibility": max(0.0, -lam.min()),
        "complementary slackness": np.abs(lam * (A @ x - b)).max(),
    }


def qp_active_set_brute(P, q, A, b):
    """Try every set of active constraints; return the KKT point. Exponential, for reference only."""
    n, m = P.shape[0], A.shape[0]
    for k in range(min(n, m) + 1):
        for active in itertools.combinations(range(m), k):
            act = list(active)
            Aa = A[act]
            kkt = np.block([[P, Aa.T], [Aa, np.zeros((k, k))]])
            try:
                sol = np.linalg.solve(kkt, np.concatenate([-q, b[act]]))
            except np.linalg.LinAlgError:
                continue
            x, lam = sol[:n], np.zeros(m)
            lam[act] = sol[n:]
            if (A @ x <= b + 1e-9).all() and (lam >= -1e-9).all():
                return x, lam
    raise ValueError("infeasible")


P_qp = np.array([[2.0, 0.5], [0.5, 1.0]])
q_qp = np.array([-4.0, -3.0])
A_qp = np.array([[1.0, 1.0], [-1.0, 0.0], [0.0, -1.0], [1.0, -2.0]])   # x + y <= 2, x >= 0, y >= 0, x - 2y <= 1
b_qp = np.array([2.0, 0.0, 0.0, 1.0])

x_ref, lam_ref = qp_active_set_brute(P_qp, q_qp, A_qp, b_qp)
assert np.allclose(x_ref, [1.0, 1.0]) and np.allclose(lam_ref, [1.5, 0, 0, 0])
assert max(kkt_residuals(P_qp, q_qp, A_qp, b_qp, x_ref, lam_ref).values()) < 1e-9

# The two-variable example from the text: the constraint binds with lambda = 2, or is slack.
x_ex, lam_ex = qp_active_set_brute(2 * np.eye(2), np.array([-4.0, -4.0]), np.array([[1.0, 1.0]]), np.array([2.0]))
assert np.allclose(x_ex, [1, 1]) and np.allclose(lam_ex, [2])
x_ex, lam_ex = qp_active_set_brute(2 * np.eye(2), np.array([-4.0, -4.0]), np.array([[1.0, 1.0]]), np.array([5.0]))
assert np.allclose(x_ex, [2, 2]) and np.allclose(lam_ex, [0])
```

Only the first constraint is active ($x + y = 2$); the other three are slack and their multipliers are exactly zero, as complementary slackness demands.

## The Lagrangian dual

### A lower bound for every choice of multipliers

Fix any multipliers with $\lambda \ge 0$ and minimize the Lagrangian over $x$ with **no constraints at all**:

$$
d(\lambda, \nu) = \min_x \ L(x, \lambda, \nu) = \min_x \Big( f(x) + \sum_i \lambda_i g_i(x) + \sum_j \nu_j h_j(x) \Big).
$$

This is the **dual function**. Its key property takes one line to prove. For any **feasible** $x$, every $g_i(x) \le 0$ and every $h_j(x) = 0$, so with $\lambda \ge 0$ the added terms are $\le 0$, and $L(x, \lambda, \nu) \le f(x)$. The minimum over all $x$ is no larger than the value at this particular $x$, so

$$
d(\lambda, \nu) \le f(x) \quad \text{for every feasible } x \text{ and every } \lambda \ge 0.
$$

Every choice of multipliers gives a **lower bound** on the optimal value. The **dual problem** asks for the best (largest) such bound:

$$
d^\star = \max_{\lambda \ge 0,\ \nu} \ d(\lambda, \nu) \qquad \text{and} \qquad d^\star \le p^\star \quad \text{(weak duality)}.
$$

The difference $p^\star - d^\star \ge 0$ is the **duality gap**.

Two things make the dual worth having:

- **The dual is always a concave maximization**, even when the original problem is not convex. For each fixed $x$, $L$ is a linear function of $(\lambda, \nu)$, and a pointwise minimum of linear functions is concave. Maximizing a concave function over $\lambda \ge 0$ is a convex problem.
- **Its variables are the constraints.** There is one dual variable per constraint. When a problem has many variables and few constraints, or when the constraints have a simple shape (like $\lambda \ge 0$), the dual can be much easier.

### A game view

Another way to see it. For any $x$,

$$
\max_{\lambda \ge 0,\ \nu} L(x, \lambda, \nu) =
\begin{cases}
f(x) & \text{if } x \text{ is feasible} \\
+\infty & \text{otherwise}
\end{cases}
$$

because if some $g_i(x) > 0$, the maximizer sends $\lambda_i$ to infinity, and if $x$ is feasible the best it can do is set the multipliers of slack constraints to zero. So the original problem is $p^\star = \min_x \max_{\lambda, \nu} L$: you choose $x$, then an adversary punishes any violation. The dual swaps the order, $d^\star = \max_{\lambda, \nu} \min_x L$: the adversary commits to prices first, then you respond. Moving second is never worse, which is weak duality again.

The min-max reading is developed in [Game theory](./game-theory#the-minimax-theorem), where LP strong duality becomes the minimax theorem.

## Strong duality and Slater's condition

When $d^\star = p^\star$, we say **strong duality** holds. Then solving the dual solves the primal, and the optimal multipliers certify optimality: any feasible $x$ and $\lambda \ge 0$ with $f(x) = d(\lambda, \nu)$ are both optimal, because the lower bound is achieved.

**Slater's condition.** If the problem is convex and there is a **strictly feasible** point, one with $g_i(x) < 0$ for every inequality (and $h_j(x) = 0$ for the affine equalities), then strong duality holds and the dual optimum is attained. (Affine inequality constraints only need to be satisfied, not strictly.) Under Slater's condition, KKT is necessary and sufficient: a point is optimal exactly when there are multipliers making all four conditions true. And those multipliers are the dual optimum.

**When the conditions fail.** Two small cases show what each hypothesis protects against.

- **Convex, but no strictly feasible point.** Minimize $x$ subject to $x^2 \le 0$. The only feasible point is $x = 0$, so $p^\star = 0$. The dual function is $d(\lambda) = \min_x (x + \lambda x^2) = -\frac{1}{4\lambda}$ for $\lambda > 0$, which approaches 0 but never reaches it. So $d^\star = p^\star = 0$ but no multiplier achieves it, and KKT fails at the optimum: stationarity would need $1 + 2\lambda \cdot 0 = 0$. The constraint's gradient vanishes at the only feasible point, so it cannot balance $\nabla f$.
- **Not convex.** Minimize $-x^2$ subject to $-1 \le x \le 1$. The optimum is $p^\star = -1$ at $x = \pm 1$. But for any multipliers, $L = -x^2 + (\text{linear in } x)$ goes to $-\infty$, so $d^\star = -\infty$. The gap is infinite. The dual can only "see" a convex lower approximation of the problem.

For **linear programs** strong duality holds whenever the primal has an optimal solution, with no Slater-type condition needed.

### The dual of a QP, solved by projected gradient

For the QP above, $\min_x L$ is an unconstrained quadratic, minimized at $x(\lambda) = -P^{-1}(q + A^\top \lambda)$. Substituting gives

$$
d(\lambda) = -\tfrac12 (q + A^\top \lambda)^\top P^{-1} (q + A^\top \lambda) - b^\top \lambda,
\qquad \nabla d(\lambda) = A\, x(\lambda) - b.
$$

The gradient of the dual is the **constraint violation** at the current $x(\lambda)$: when a constraint is violated, its price goes up. The only constraint left is $\lambda \ge 0$, and projecting onto it is clipping negatives to zero. So gradient **ascent** on $d$ with clipping, a method sometimes called dual ascent, solves the QP:

```python
def qp_dual_ascent(P, q, A, b, steps=3000):
    """Maximize the QP's dual over lambda >= 0 by projected gradient ascent; recover x from lambda."""
    P_inv = np.linalg.inv(P)
    step = 1.0 / np.linalg.eigvalsh(A @ P_inv @ A.T).max()    # 1 / Lipschitz constant of the dual gradient
    lam = np.zeros(len(b))
    for _ in range(steps):
        x = -P_inv @ (q + A.T @ lam)
        lam = np.maximum(0.0, lam + step * (A @ x - b))         # raise prices on violated constraints
    x = -P_inv @ (q + A.T @ lam)
    return x, lam


x_dual, lam_dual = qp_dual_ascent(P_qp, q_qp, A_qp, b_qp)
assert np.allclose(x_dual, x_ref, atol=1e-8) and np.allclose(lam_dual, lam_ref, atol=1e-8)
assert max(kkt_residuals(P_qp, q_qp, A_qp, b_qp, x_dual, lam_dual).values()) < 1e-8

primal_value = 0.5 * x_dual @ P_qp @ x_dual + q_qp @ x_dual
v = q_qp + A_qp.T @ lam_dual
dual_value = -0.5 * v @ np.linalg.solve(P_qp, v) - b_qp @ lam_dual
assert abs(primal_value - dual_value) < 1e-8                    # strong duality: zero gap


def test_dual_ascent_on_random_qps():
    rng = np.random.default_rng(42)
    for _ in range(20):
        M = rng.normal(size=(3, 3))
        P = M @ M.T + 0.5 * np.eye(3)
        q, A = rng.normal(size=3), rng.normal(size=(4, 3))
        b = A @ rng.normal(size=3) + rng.uniform(0.1, 1.0, size=4)  # strictly feasible: Slater holds
        x_b, lam_b = qp_active_set_brute(P, q, A, b)
        x_d, lam_d = qp_dual_ascent(P, q, A, b, steps=20000)
        assert np.allclose(x_d, x_b, atol=1e-5)
        assert max(kkt_residuals(P, q, A, b, x_d, lam_d).values()) < 1e-5
```

## The SVM dual, derived

The [SVM chapter](../ml/svm-and-knn) set up the soft-margin SVM and asserted that it has an equivalent dual form with one coefficient per training point. Here is the derivation, using only the tools above.

### The primal

With labels $y_i \in \{-1, +1\}$, slack variables $\xi_i$ and a price $C$ per unit of violation:

$$
\min_{w,\, b,\, \xi} \ \tfrac12 \lVert w \rVert^2 + C \sum_{i=1}^n \xi_i
\quad \text{subject to} \quad
y_i (w^\top x_i + b) \ge 1 - \xi_i, \quad \xi_i \ge 0 .
$$

It is convex (a convex quadratic plus a linear term, with linear constraints), and it is strictly feasible (take $w = 0$, $b = 0$, $\xi_i = 2$). So Slater's condition holds, strong duality holds, and KKT characterizes the optimum.

### Step 1: the Lagrangian

Write each constraint in $\le 0$ form and give it a multiplier: $\alpha_i \ge 0$ for $1 - \xi_i - y_i(w^\top x_i + b) \le 0$, and $\mu_i \ge 0$ for $-\xi_i \le 0$.

$$
L = \tfrac12 \lVert w \rVert^2 + C \sum_i \xi_i
+ \sum_i \alpha_i \big( 1 - \xi_i - y_i (w^\top x_i + b) \big)
- \sum_i \mu_i \xi_i .
$$

### Step 2: minimize over the primal variables

$L$ is a convex quadratic in $w$ and linear in $b$ and $\xi$, so set the derivatives to zero:

$$
\begin{aligned}
\frac{\partial L}{\partial w} &= w - \sum_i \alpha_i y_i x_i = 0 &&\Longrightarrow\quad w = \sum_i \alpha_i y_i x_i \\
\frac{\partial L}{\partial b} &= -\sum_i \alpha_i y_i = 0 &&\Longrightarrow\quad \sum_i \alpha_i y_i = 0 \\
\frac{\partial L}{\partial \xi_i} &= C - \alpha_i - \mu_i = 0 &&\Longrightarrow\quad \alpha_i = C - \mu_i \le C
\end{aligned}
$$

If $\sum_i \alpha_i y_i \ne 0$, the Lagrangian is linear in $b$ with nonzero slope, its minimum is $-\infty$, and that choice of multipliers is useless. So the second line becomes a constraint of the dual. The third line, with $\mu_i \ge 0$, turns into the **box** $0 \le \alpha_i \le C$.

### Step 3: substitute back

With $w = \sum_i \alpha_i y_i x_i$, the $\xi$ terms cancel (their coefficient is $C - \alpha_i - \mu_i = 0$), the $b$ term vanishes, and

$$
\tfrac12 \lVert w \rVert^2 - \sum_i \alpha_i y_i w^\top x_i
= \tfrac12 \lVert w \rVert^2 - \lVert w \rVert^2
= -\tfrac12 \sum_i \sum_j \alpha_i \alpha_j y_i y_j \, x_i^\top x_j .
$$

The dual problem is therefore

$$
\max_{\alpha} \ \sum_i \alpha_i - \tfrac12 \sum_{i,j} \alpha_i \alpha_j y_i y_j \, x_i^\top x_j
\quad \text{subject to} \quad 0 \le \alpha_i \le C, \quad \sum_i \alpha_i y_i = 0 .
$$

### What the derivation explains

**Support vectors come from complementary slackness.** The KKT conditions say $\alpha_i \big( y_i f(x_i) - 1 + \xi_i \big) = 0$ and $\mu_i \xi_i = (C - \alpha_i)\xi_i = 0$. Read them case by case:

| Multiplier | What KKT forces | Where the point is |
|---|---|---|
| $\alpha_i = 0$ | $\xi_i = 0$ and $y_i f(x_i) \ge 1$ | Outside the street, correctly classified. Irrelevant to $w$ |
| $0 < \alpha_i < C$ | $\xi_i = 0$ and $y_i f(x_i) = 1$ | Exactly on the edge of the street |
| $\alpha_i = C$ | $y_i f(x_i) = 1 - \xi_i \le 1$ | Inside the street or misclassified |

Since $w = \sum_i \alpha_i y_i x_i$, only points with $\alpha_i > 0$ contribute. Those are the **support vectors**, and every other point could be deleted without changing the solution. This is the sparsity the SVM chapter described, and now you can see where it comes from: a constraint that is not tight has a zero multiplier.

**The offset $b$** is recovered from any point with $0 < \alpha_i < C$, which sits exactly on the margin: $b = y_i - w^\top x_i$.

**The kernel trick comes from the shape of the dual.** The training data appears in the dual **only** through dot products $x_i^\top x_j$, and predictions $f(x) = \sum_i \alpha_i y_i \, x_i^\top x + b$ also need only dot products. Replace every $x_i^\top x_j$ with a kernel $K(x_i, x_j)$ and the same optimization trains a linear classifier in the kernel's feature space, which may be infinite-dimensional, without ever computing a feature vector. The primal has one variable per feature. The dual has one per training point. For kernels, that exchange is the whole point.

### Solving it numerically

The dual is a QP in $\alpha$ with a box and one linear equality. Projected gradient ascent works if we can project onto $\{0 \le \alpha \le C,\ \sum_i \alpha_i y_i = 0\}$. That projection has the form $\alpha_i = \operatorname{clip}(v_i - \tau y_i, 0, C)$ for the scalar $\tau$ that makes $\sum_i \alpha_i y_i = 0$ (this follows from the KKT conditions of the projection problem itself), and the sum is monotone in $\tau$, so bisection finds it. Production solvers use specialized methods such as SMO, but the answer is the same.

On the six points from the SVM chapter, the dual recovers the boundary $x_1 + x_2 = 2.5$ that subgradient descent found there, and every KKT condition can be checked:

```python
def project_box_and_hyperplane(v, y, C, iters=80):
    """Euclidean projection of v onto {0 <= a <= C, y . a = 0}: a = clip(v - tau * y, 0, C), tau by bisection."""
    lo, hi = -np.abs(v).max() - C - 1, np.abs(v).max() + C + 1
    for _ in range(iters):
        tau = (lo + hi) / 2
        if y @ np.clip(v - tau * y, 0, C) > 0:
            lo = tau                                     # the sum decreases as tau grows
        else:
            hi = tau
    return np.clip(v - (lo + hi) / 2 * y, 0, C)


def svm_dual(K, y, C, steps=2000):
    """Projected gradient ascent on the SVM dual, given the kernel (Gram) matrix K."""
    Q = (y[:, None] * y[None, :]) * K
    step = 1.0 / np.linalg.eigvalsh(Q).max()
    alpha = np.zeros(len(y))
    for _ in range(steps):
        alpha = project_box_and_hyperplane(alpha + step * (1 - Q @ alpha), y, C)
    return alpha


X_six = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 2.0], [3.0, 2.0], [2.0, 3.0]])
y_six = np.array([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0])
C_svm = 1.0
alpha = svm_dual(X_six @ X_six.T, y_six, C_svm)

w_svm = (alpha * y_six) @ X_six                          # stationarity in w
on_margin = (alpha > 1e-6) & (alpha < C_svm - 1e-6)
b_svm = np.mean(y_six[on_margin] - X_six[on_margin] @ w_svm)
margins = y_six * (X_six @ w_svm + b_svm)

assert np.allclose(alpha, [0, 2 / 9, 2 / 9, 4 / 9, 0, 0], atol=1e-6)
assert np.allclose(w_svm, [2 / 3, 2 / 3], atol=1e-6) and np.isclose(b_svm, -5 / 3, atol=1e-6)
assert list(alpha > 1e-6) == [False, True, True, True, False, False]   # the three support vectors
assert abs(alpha @ y_six) < 1e-9                                     # stationarity in b
assert (margins >= 1 - 1e-6).all()                                   # primal feasibility (all slacks 0)
assert np.abs(alpha * (margins - 1)).max() < 1e-6                    # complementary slackness

primal_svm = 0.5 * w_svm @ w_svm                                     # + C * sum(xi), and every xi is 0
dual_svm = alpha.sum() - 0.5 * (alpha * y_six) @ (X_six @ X_six.T) @ (alpha * y_six)
assert np.isclose(primal_svm, 4 / 9) and np.isclose(dual_svm, 4 / 9, atol=1e-6)   # zero duality gap
```

You can check the multipliers by hand. The three support vectors give $w = \alpha_4 (2, 2) - \alpha_2 (1, 0) - \alpha_3 (0, 1)$, and the constraint $\sum \alpha_i y_i = 0$ gives $\alpha_4 = \alpha_2 + \alpha_3$. Setting $w = (2/3, 2/3)$ forces $\alpha_2 = \alpha_3 = 2/9$ and $\alpha_4 = 4/9$.

The same `svm_dual` function trains a kernel SVM if you pass an RBF Gram matrix instead of `X @ X.T`. Nothing else changes, which is the kernel trick in one line:

```python
def rbf_gram(A, B, gamma):
    sq = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma * sq)


X_xor4 = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
y_xor4 = np.array([-1.0, -1.0, 1.0, 1.0])
K_xor = rbf_gram(X_xor4, X_xor4, gamma=2.0)
alpha_xor = svm_dual(K_xor, y_xor4, C=10.0)
sv = (alpha_xor > 1e-6) & (alpha_xor < 10.0 - 1e-6)
b_xor = np.mean(y_xor4[sv] - K_xor[sv] @ (alpha_xor * y_xor4))
assert (np.sign(K_xor @ (alpha_xor * y_xor4) + b_xor) == y_xor4).all()   # XOR separated
```

## Linear programming and its dual, briefly

A **linear program** (LP) has a linear objective and linear constraints. One common form, and its dual:

$$
\text{primal:}\ \ \min_x \ c^\top x \ \ \text{s.t.}\ \ A x \ge b,\ x \ge 0
\qquad\qquad
\text{dual:}\ \ \max_y \ b^\top y \ \ \text{s.t.}\ \ A^\top y \le c,\ y \ge 0
$$

(Derive it with the recipe above: the Lagrangian is linear in $x$, so its minimum is $-\infty$ unless the coefficient of $x$ is non-negative, which becomes the dual constraint $A^\top y \le c$.)

The classical reading is the **diet problem**. The primal buys amounts $x$ of foods with costs $c$ so that each nutrient requirement $b$ is met. The dual sets a price $y_k$ on each nutrient, as a seller of pure nutrient pills would, as high as possible while keeping every food at least as expensive as the nutrients it contains. Weak duality says the pills can never beat the cheapest diet. Strong duality says the best prices match it exactly. Complementary slackness says a food that is bought is priced exactly at its nutrient value, and a nutrient supplied in surplus has price zero.

The feasible set of an LP is a polygon (a **polytope** in higher dimensions), and an optimum, when one exists, is always at a corner. The **simplex method** walks from corner to corner; **interior-point methods** cut through the inside using barrier functions. Both are mature, and LPs with millions of variables are solved routinely in logistics and scheduling. With two variables you can simply list the corners:

```python
def lp_min_2d(c, G, h):
    """Minimize c.x subject to G x <= h in two variables, by checking every corner. Tiny problems only."""
    best = None
    for i, j in itertools.combinations(range(len(h)), 2):
        M = G[[i, j]]
        if abs(np.linalg.det(M)) < 1e-12:
            continue
        x = np.linalg.solve(M, h[[i, j]])
        if (G @ x <= h + 1e-9).all() and (best is None or c @ x < c @ best):
            best = x
    return best


# Primal: min 2 x1 + 3 x2  s.t.  x1 + x2 >= 4,  x1 + 3 x2 >= 6,  x >= 0
A_lp, b_lp, c_lp = np.array([[1.0, 1.0], [1.0, 3.0]]), np.array([4.0, 6.0]), np.array([2.0, 3.0])
x_lp = lp_min_2d(c_lp, np.vstack([-A_lp, -np.eye(2)]), np.concatenate([-b_lp, np.zeros(2)]))
# Dual: max 4 y1 + 6 y2  s.t.  A^T y <= c,  y >= 0   (written as a minimization of the negative)
y_lp = lp_min_2d(-b_lp, np.vstack([A_lp.T, -np.eye(2)]), np.concatenate([c_lp, np.zeros(2)]))

assert np.allclose(x_lp, [3, 1]) and np.allclose(y_lp, [1.5, 0.5])
assert np.isclose(c_lp @ x_lp, b_lp @ y_lp)                       # both equal 9: strong duality
assert np.allclose(y_lp * (A_lp @ x_lp - b_lp), 0)                  # complementary slackness, primal side
assert np.allclose(x_lp * (c_lp - A_lp.T @ y_lp), 0)                # and dual side
```

## Algorithms: projected gradient and penalty methods

The dual approach is elegant when the dual is simple. Two other families work directly on the primal.

### Projected gradient descent

Take a gradient step, then snap back to the feasible set $C$:

$$
x_{t+1} = \Pi_C\big( x_t - \eta \nabla f(x_t) \big), \qquad \Pi_C(z) = \arg\min_{x \in C} \lVert x - z \rVert.
$$

It is worth using whenever the projection is cheap:

| Set | Projection |
|---|---|
| Box $\ell \le x \le u$ | clip each coordinate |
| Non-negative orthant | `max(x, 0)` |
| Ball $\lVert x \rVert \le r$ | rescale to length $r$ if longer |
| Probability simplex | sort, then subtract a threshold and clip, $O(n \log n)$ |

For a convex problem, $x^\star$ is a **fixed point** of the update: $x^\star = \Pi_C(x^\star - \eta \nabla f(x^\star))$ holds exactly when $x^\star$ is optimal. With the step size rules from [Optimization basics](./optimization), the convergence guarantees carry over from the unconstrained case.

On the simplex, the KKT conditions have a memorable form. With multipliers $\nu$ for $\sum_i x_i = 1$ and $\mu_i \ge 0$ for $x_i \ge 0$, stationarity reads $\partial_i f = \mu_i - \nu$, and complementary slackness sets $\mu_i = 0$ wherever $x_i > 0$. So **at the optimum, every coordinate in use has the same partial derivative, and every unused coordinate has a partial derivative at least that large.** Mass flows to the cheapest coordinates until their marginal costs equalize, which is the same equal-marginal-cost rule economists use for allocating a budget.

```python
def project_simplex(v):
    """Euclidean projection onto {x >= 0, sum(x) = 1}."""
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    k = np.nonzero(u - (css - 1) / np.arange(1, len(v) + 1) > 0)[0][-1]
    theta = (css[k] - 1) / (k + 1)
    return np.maximum(v - theta, 0.0)


# Fit nonnegative mixture weights that sum to 1: min ||M x - t||^2 over the simplex.
rng = np.random.default_rng(3)
M_mix = rng.normal(size=(30, 5))
t_mix = M_mix @ np.array([0.6, 0.4, 0.0, 0.0, 0.0]) + 0.3 * rng.normal(size=30)
step_mix = 1.0 / (2 * np.linalg.eigvalsh(M_mix.T @ M_mix).max())
x_mix = np.full(5, 0.2)
for _ in range(5000):
    x_mix = project_simplex(x_mix - step_mix * 2 * M_mix.T @ (M_mix @ x_mix - t_mix))

grad_mix = 2 * M_mix.T @ (M_mix @ x_mix - t_mix)
used = x_mix > 1e-8
assert np.isclose(x_mix.sum(), 1) and (x_mix >= 0).all()
assert np.ptp(grad_mix[used]) < 1e-6                               # equal marginal cost where used
assert (grad_mix[~used] >= grad_mix[used].min() - 1e-6).all()      # and no cheaper unused coordinate
assert np.allclose(project_simplex(x_mix - 0.1 * grad_mix), x_mix, atol=1e-8)   # a fixed point
```

### Penalty methods

Replace the constraint with a cost for violating it, and solve an unconstrained problem:

$$
\min_x \ f(x) + \frac{\rho}{2} \sum_i \max\big(0, g_i(x)\big)^2 + \frac{\rho}{2} \sum_j h_j(x)^2 .
$$

As the penalty weight $\rho$ grows, the solutions approach the constrained optimum. For the worked example (minimize $(x-2)^2 + (y-2)^2$ with $x + y \le 2$), symmetry and one line of calculus give $x = y = \frac{2 + \rho}{1 + \rho}$, so the constraint is violated by $\frac{2}{1 + \rho}$. Two lessons hide in that formula:

- **The violation shrinks only like $1/\rho$**, so you need a huge $\rho$ for an accurate answer. A huge $\rho$ makes the objective a steep-walled ravine, which is exactly the ill-conditioning that slows gradient descent (see the condition number in [Optimization basics](./optimization#many-dimensions-conditioning-and-the-zigzag)).
- **$\rho$ times the violation converges to the multiplier**: $\rho \cdot \frac{2}{1+\rho} \to 2 = \lambda^\star$. The penalty is secretly estimating the price.

The **augmented Lagrangian** method (and its distributed cousin, ADMM) uses the second lesson to fix the first: keep an explicit multiplier estimate, update it with the observed violation, and you reach the exact answer with a moderate $\rho$. **Barrier** (interior-point) methods take the opposite approach, adding $-\frac{1}{t}\sum_i \log(-g_i(x))$, which blows up at the boundary and keeps iterates strictly inside.

```python
def penalty_solution(rho):
    """min (x-2)^2 + (y-2)^2 + rho/2 * max(0, x + y - 2)^2, solved exactly (the minimizer violates the constraint)."""
    t = (2 + rho) / (1 + rho)
    return np.array([t, t])


for rho in [1.0, 10.0, 100.0, 1e4]:
    xp = penalty_solution(rho)
    grad = 2 * (xp - 2) + rho * max(0.0, xp.sum() - 2) * np.ones(2)
    assert np.allclose(grad, 0)                                 # it is the penalized minimizer
    violation = xp.sum() - 2
    assert np.isclose(violation, 2 / (1 + rho))                 # shrinks like 1 / rho
assert np.isclose(1e4 * (penalty_solution(1e4).sum() - 2), 2.0, atol=1e-3)   # rho * violation -> lambda* = 2
```

## Where constrained optimization shows up in ML

### Support vector machines

Derived above. Two more things follow from the dual. **SMO**, the classical SVM training algorithm, repeatedly picks two $\alpha_i$ and optimizes them analytically while keeping $\sum_i \alpha_i y_i = 0$ (two, because changing one alone would break that equality). And the dual's size depends on the number of training points, not on the number of features, which is why kernel SVMs are excellent on small and medium datasets and impractical on millions of examples, where the $n \times n$ kernel matrix is too large.

### Maximum entropy and the softmax

Suppose all you know about a distribution $p$ over outcomes $1, \ldots, k$ is the average of some feature: $\sum_i p_i f_i = \mu$. Which distribution should you assume? The **maximum entropy** principle picks the one that commits to nothing else: the one with the highest entropy (see [Information theory basics](./information-theory)). The Lagrangian is

$$
L = -\sum_i p_i \log p_i + \nu \Big( \sum_i p_i - 1 \Big) + \theta \Big( \sum_i p_i f_i - \mu \Big),
$$

and setting $\partial L / \partial p_i = -\log p_i - 1 + \nu + \theta f_i = 0$ gives

$$
p_i = \frac{e^{\theta f_i}}{\sum_k e^{\theta f_k}} .
$$

The maximum entropy distribution is a **softmax** of the features, with the multiplier $\theta$ as the weight. With several features you get $p \propto \exp(\theta^\top f)$, the [exponential family](./distributions#the-exponential-family). Multinomial logistic regression is the conditional version, and in NLP it was long called a "maximum entropy model". Entropy is concave and the constraints are linear, so this is a convex problem and the stationary point is the global maximum.

```python
faces = np.arange(1, 7, dtype=float)


def maxent_die(mean):
    """Max-entropy distribution on die faces with a given mean: p ~ exp(theta * face), theta by bisection."""
    lo, hi = -10.0, 10.0
    for _ in range(100):
        theta = (lo + hi) / 2
        p = np.exp(theta * faces) / np.exp(theta * faces).sum()
        lo, hi = (theta, hi) if p @ faces < mean else (lo, theta)
    return p


def entropy(p):
    p = p[p > 0]
    return -(p * np.log(p)).sum()


p_star = maxent_die(4.5)                                       # a die whose average roll is 4.5
assert np.isclose(p_star @ faces, 4.5) and np.isclose(p_star.sum(), 1)
assert np.allclose(maxent_die(3.5), 1 / 6)                       # the fair mean gives the uniform die

# No other distribution with mean 4.5 has higher entropy. Perturb along directions that keep both constraints.
basis = np.linalg.svd(np.vstack([np.ones(6), faces]))[2][2:]    # null space of the two constraints
rng = np.random.default_rng(4)
for _ in range(2000):
    q = p_star + 0.05 * rng.normal(size=4) @ basis
    if (q > 0).all():
        assert entropy(q) <= entropy(p_star) + 1e-12
```

The same Lagrangian argument, with a KL divergence in place of the entropy, gives the closed-form optimal policy of KL-regularized RLHF derived in [RL for language models](../reinforcement-learning/rl-for-llms#deriving-the-optimum): $\pi^\star \propto \pi_{\text{ref}} \exp(r / \beta)$.

### Trust regions: TRPO and PPO

[Policy optimization](../reinforcement-learning/actor-critic-and-ppo#trust-regions) improves a surrogate objective while limiting how far the policy moves, measured by KL divergence. TRPO approximates the objective linearly (gradient $g$) and the KL constraint quadratically (with the Fisher information matrix $F$):

$$
\max_d \ g^\top d \quad \text{subject to} \quad \tfrac12 d^\top F d \le \delta .
$$

The objective is linear, so the constraint must be active. Stationarity of $g^\top d - \lambda(\tfrac12 d^\top F d - \delta)$ gives $g = \lambda F d$, so $d \propto F^{-1} g$, the **natural gradient** direction. Plugging into the active constraint fixes the length:

$$
d^\star = \sqrt{\frac{2\delta}{g^\top F^{-1} g}} \; F^{-1} g .
$$

So the natural gradient is not a heuristic: it is the exact answer to "best first-order improvement within a KL ball". TRPO computes $F^{-1} g$ with conjugate gradients and then line-searches to enforce the true constraint. PPO drops the constraint and keeps the spirit, either by clipping the probability ratio or by a KL **penalty** whose weight is adapted up and down, which is a penalty method with a hand-tuned multiplier.

```python
rng = np.random.default_rng(5)
B_f = rng.normal(size=(4, 4))
F_fisher = B_f @ B_f.T + 0.1 * np.eye(4)                      # positive definite, like a Fisher matrix
g_pol, delta = rng.normal(size=4), 0.01
nat = np.linalg.solve(F_fisher, g_pol)
d_star = np.sqrt(2 * delta / (g_pol @ nat)) * nat

assert np.isclose(0.5 * d_star @ F_fisher @ d_star, delta)       # the trust region constraint is active
for _ in range(2000):                                          # no other step on the boundary does better
    d = rng.normal(size=4)
    d *= np.sqrt(2 * delta / (d @ F_fisher @ d))
    assert g_pol @ d <= g_pol @ d_star + 1e-12
```

### Fairness constraints

A classifier can be trained to be accurate **subject to** a fairness requirement, such as similar positive rates across groups. Exact fairness metrics are counts of decisions, which are not differentiable, so methods use convex stand-ins. Zafar and coauthors bound the covariance between the sensitive attribute and the signed distance to the decision boundary. For a linear model that covariance is linear in the weights, so "absolute covariance at most $c$" is two linear constraints, and logistic regression under them is still a convex problem. A second line of work (Agarwal and coauthors' reductions approach) writes the constrained problem's Lagrangian and solves it as a game between a learner, who minimizes it over classifiers, and an auditor, who raises the multipliers on violated constraints. That is dual ascent, the same loop as `qp_dual_ascent`.

### Constraints hidden as penalties

An L2 penalty $\lambda \lVert w \rVert^2$ is the Lagrangian term for the constraint $\lVert w \rVert^2 \le r$: for each $r$ there is a $\lambda$ giving the same solution, with larger $r$ matching smaller $\lambda$. The L1 penalty corresponds to a diamond-shaped constraint region, whose corners sit on the axes, which is the usual picture of why L1 produces exact zeros. Gradient clipping, max-norm constraints on weights and the probability simplex in mixture models are all direct constraints, usually handled by projection.

## Common traps

- **Getting the multiplier sign wrong for inequalities.** With constraints written as $g_i(x) \le 0$ and the Lagrangian $f + \sum_i \lambda_i g_i$, require $\lambda_i \ge 0$. If you write $g_i \ge 0$, the sign of the term flips. Pick one convention and convert every constraint into it first.
- **Forgetting complementary slackness when solving by hand.** Guessing that every constraint is active gives equations with a solution, but if a multiplier comes out negative the guess was wrong.
- **Treating KKT as sufficient for non-convex problems.** A KKT point of a non-convex problem can be a saddle point or a local optimum. Sufficiency is a convex-problem fact.
- **Assuming strong duality always holds.** It needs convexity plus a condition such as Slater's (or linearity). Without it, the dual is only a lower bound.
- **Using a curved equality constraint and calling the problem convex.** $\lVert w \rVert = 1$ is not a convex set. $\lVert w \rVert \le 1$ is.
- **Reading $\alpha_i = 0$ as "far from the boundary".** It means the point is on or outside the edge of the street. In degenerate cases a point exactly on the edge can have $\alpha_i = 0$. What $\alpha_i > 0$ guarantees is that the point is on the edge or inside the street.
- **Cranking a penalty weight to infinity.** The answer improves only like $1/\rho$ while the conditioning gets worse. Use an augmented Lagrangian, a projection, or a real QP solver.
- **Forgetting that the dual variables are prices.** They tell you which constraints matter and by how much. A zero multiplier means the constraint could be removed without changing the answer.

## Explain it simply

Think of a marble rolling in a bowl that has walls inside it. Without walls, the marble settles at the bottom. With walls, it settles either at the bottom (if the bottom is in its allowed area, and then the walls do nothing) or pressed against a wall, where the wall pushes back exactly hard enough to stop it rolling further. The **KKT conditions** say precisely this: the forces balance, the marble is in the allowed area, walls only push and never pull, and a wall pushes only if the marble is touching it.

The size of each wall's push is its **Lagrange multiplier**. It tells you how much better you could do if that wall moved back a little, so it is the wall's price.

**Duality** looks at the same situation from the walls' side. Instead of building walls, you charge a fee for crossing each line, and let the marble go anywhere. For any fees, the cheapest outcome is never better than the true answer with walls, so each set of fees gives a lower bound. Raise the fees until that bound is as high as it can go. For well-behaved (convex) problems, the best fees reproduce the true answer exactly. In an SVM, almost all of those fees come out zero: only the few points the boundary is actually leaning on, the support vectors, have to be paid for.

## Practice questions

1. Minimize $x + y$ subject to $x^2 + y^2 = 2$ using a Lagrange multiplier. Which stationary point is the minimum?
2. Why is $\{x : \lVert x \rVert = 1\}$ not a convex set, while $\{x : \lVert x \rVert \le 1\}$ is?
3. State the four KKT conditions and say in a sentence what each means.
4. Minimize $x^2$ subject to $x \ge 1$. Find $x^\star$ and $\lambda^\star$, and check complementary slackness. Then do the same with $x \ge -1$.
5. Prove weak duality in two lines.
6. Why is the dual function concave even when the original problem is not convex?
7. State Slater's condition. Give an example where it fails, and what goes wrong.
8. In the SVM dual derivation, where does the constraint $\sum_i \alpha_i y_i = 0$ come from? Where does $\alpha_i \le C$ come from?
9. A training point has $\alpha_i = C$ in the soft-margin SVM. What can you say about where it lies?
10. Explain why the SVM dual makes the kernel trick possible, and why the primal does not.
11. With a quadratic penalty $\frac{\rho}{2}\max(0, g(x))^2$, the constraint violation at the penalized optimum is $v(\rho)$. What does $\rho\, v(\rho)$ approach as $\rho \to \infty$, and why is a very large $\rho$ a bad idea?
12. Derive the maximum entropy distribution on $\{1, \ldots, k\}$ with no constraint other than summing to one.

::: details Answers
1. $L = x + y + \nu(x^2 + y^2 - 2)$. Stationarity: $1 + 2\nu x = 0$ and $1 + 2\nu y = 0$, so $x = y = -1/(2\nu)$. The constraint gives $x = y = \pm 1$. The minimum is at $(-1, -1)$ with value $-2$ (and $\nu = 1/2$); $(1, 1)$ is the maximum.
2. The segment between two points of the unit sphere passes through its inside, where $\lVert x \rVert < 1$, so it leaves the sphere. The ball is a sublevel set of the convex function $\lVert x \rVert$, so it is convex (by the triangle inequality, $\lVert t x + (1-t) y \rVert \le t \lVert x \rVert + (1 - t)\lVert y \rVert \le 1$).
3. Stationarity: the gradient of $f$ is balanced by the multiplier-weighted constraint gradients. Primal feasibility: the point satisfies the constraints. Dual feasibility: inequality multipliers are non-negative, so constraints push back and never pull. Complementary slackness: $\lambda_i g_i = 0$, so only active constraints have nonzero multipliers.
4. Write $g = 1 - x \le 0$. $L = x^2 + \lambda(1 - x)$, stationarity $2x - \lambda = 0$. The unconstrained minimum 0 is infeasible, so the constraint is active: $x^\star = 1$, $\lambda^\star = 2 \ge 0$, and $\lambda g = 2 \cdot 0 = 0$. With $x \ge -1$, the unconstrained minimum $x = 0$ is feasible, so $\lambda^\star = 0$ and $g(0) = -1 < 0$; again $\lambda g = 0$.
5. For feasible $x$ and $\lambda \ge 0$: $\lambda_i g_i(x) \le 0$ and $h_j(x) = 0$, so $L(x, \lambda, \nu) \le f(x)$. Then $d(\lambda, \nu) = \min_z L(z, \lambda, \nu) \le L(x, \lambda, \nu) \le f(x)$, and taking the best of both sides gives $d^\star \le p^\star$.
6. For each fixed $x$, $L(x, \lambda, \nu)$ is linear (affine) in the multipliers. The dual function is the pointwise minimum of this family of linear functions, and a minimum of linear functions is concave.
7. A convex problem satisfies Slater's condition if some point satisfies all inequality constraints strictly (and the affine equalities). Example of failure: minimize $x$ subject to $x^2 \le 0$. The only feasible point is 0, the dual optimum is approached but not attained, and no multiplier satisfies stationarity at the optimum.
8. From minimizing the Lagrangian over $b$: $b$ appears linearly with coefficient $-\sum_i \alpha_i y_i$, so unless that is zero the minimum is $-\infty$. The bound $\alpha_i \le C$ comes from minimizing over $\xi_i$: $C - \alpha_i - \mu_i = 0$ with $\mu_i \ge 0$.
9. $\mu_i = C - \alpha_i = 0$, so the constraint $\xi_i \ge 0$ need not be tight, and $\alpha_i > 0$ forces $y_i f(x_i) = 1 - \xi_i$. The point is on the margin edge, inside the street, or misclassified, depending on whether $\xi_i = 0$, $0 < \xi_i \le 1$ or $\xi_i > 1$.
10. In the dual, training data appears only through dot products $x_i^\top x_j$, and so does prediction. Any dot product can be replaced with a kernel $K(x_i, x_j) = \phi(x_i)^\top \phi(x_j)$. The primal works with $w$ directly, which lives in the feature space and may be infinite-dimensional.
11. It approaches the optimal multiplier $\lambda^\star$. A very large $\rho$ creates a steep wall in the objective, making the problem badly conditioned, so gradient methods slow down or become unstable.
12. $L = -\sum_i p_i \log p_i + \nu(\sum_i p_i - 1)$. Stationarity gives $-\log p_i - 1 + \nu = 0$, so every $p_i$ equals the same constant, which must be $1/k$: the uniform distribution.
:::

```python
def test_practice_answers():
    # Q1: on the circle x^2 + y^2 = 2, x + y is smallest at (-1, -1).
    angles = np.linspace(0, 2 * np.pi, 100001)
    pts = np.sqrt(2) * np.column_stack([np.cos(angles), np.sin(angles)])
    assert np.allclose(pts[np.argmin(pts.sum(1))], [-1, -1], atol=1e-3)
    # Q4: min x^2 subject to x >= 1, i.e. -x <= -1.
    x4, lam4 = qp_active_set_brute(np.array([[2.0]]), np.zeros(1), np.array([[-1.0]]), np.array([-1.0]))
    assert np.allclose(x4, [1]) and np.allclose(lam4, [2])
    x4, lam4 = qp_active_set_brute(np.array([[2.0]]), np.zeros(1), np.array([[-1.0]]), np.array([1.0]))
    assert np.allclose(x4, [0]) and np.allclose(lam4, [0])
    # Q7: d(lambda) = -1 / (4 lambda) approaches 0 from below and never reaches it.
    grid = np.linspace(-1, 1, 200001)
    lams = np.array([1.0, 10.0, 100.0])
    duals = np.array([(grid + l * grid ** 2).min() for l in lams])
    assert np.allclose(duals, -1 / (4 * lams), atol=1e-6) and (duals < 0).all()
    # Q12: maximum entropy with no other constraint is uniform.
    assert np.allclose(maxent_die(3.5), np.full(6, 1 / 6))
```

## Further reading

- Stephen Boyd and Lieven Vandenberghe, [*Convex Optimization*](https://web.stanford.edu/~boyd/cvxbook/) (free PDF from the authors). Chapters 2 to 4 cover convex sets, functions and problems; chapter 5 is the standard treatment of Lagrangian duality, KKT and Slater's condition, including the shadow-price interpretation.
- [Stanford CS229 lecture notes](https://cs229.stanford.edu/main_notes.pdf) by Andrew Ng and coauthors. The kernel methods and SVM chapters derive the SVM dual and the SMO algorithm.
- Marc Peter Deisenroth, A. Aldo Faisal and Cheng Soon Ong, [*Mathematics for Machine Learning*](https://mml-book.github.io/) (free PDF). Chapter 7 covers constrained optimization, Lagrange multipliers and convex duality at an introductory level, and chapter 12 applies them to SVMs.
- Adam Berger, Stephen Della Pietra and Vincent Della Pietra, ["A Maximum Entropy Approach to Natural Language Processing"](https://aclanthology.org/J96-1002/), *Computational Linguistics*, 1996. Maximum entropy models and their duality with maximum likelihood.
- John Schulman, Sergey Levine, Philipp Moritz, Michael Jordan and Pieter Abbeel, ["Trust Region Policy Optimization"](https://arxiv.org/abs/1502.05477), 2015. The KL-constrained policy update and its natural-gradient solution.
- Muhammad Bilal Zafar, Isabel Valera, Manuel Gomez Rodriguez and Krishna Gummadi, ["Fairness Constraints: Mechanisms for Fair Classification"](https://arxiv.org/abs/1507.05259), 2017. Convex covariance constraints for fair classification.
- Alekh Agarwal, Alina Beygelzimer, Miroslav Dudík, John Langford and Hanna Wallach, ["A Reductions Approach to Fair Classification"](https://arxiv.org/abs/1803.02453), 2018. Fairness constraints solved as a Lagrangian game.
