---
title: "Matrix calculus"
description: "Derive any gradient with vectors and matrices: shapes, differentials and the trace trick, JVPs and VJPs, layer backward passes, Hessian-vector products."
---

# Matrix calculus

**Matrix calculus** is ordinary multivariable calculus with the bookkeeping done on whole vectors and matrices instead of one entry at a time. It gives a small set of rules for differentiating expressions such as $\lVert XW - Y \rVert^2$ or $\log\det X$ directly, and it is the language in which every backward pass of a neural network is written.

## Where this fits

[Calculus for ML](./calculus) defined the gradient, the [Jacobian and the Hessian](./calculus#jacobians-and-hessians), showed [why the chain rule gives backpropagation](./calculus#why-the-chain-rule-gives-backpropagation), and derived a [handful of gradients](./calculus#gradients-you-should-be-able-to-derive) by writing out sums. This chapter does not repeat those derivations. It gives you the method that produces them, so that you can derive a gradient nobody has handed you.

The notation (bold lowercase vectors, uppercase matrices, transpose, trace, inverse, determinant) is from [Linear algebra for ML](./linear-algebra). The results feed [Optimization basics](./optimization), where gradients and Hessians drive the algorithms, and [Neural networks and backpropagation](../deep-learning/backpropagation), whose layer equations are derived here in batched matrix form. The [tiny autograd engine](../deep-learning/numpy-and-pytorch#build-a-tiny-autograd-engine) is this chapter turned into code: one hand-derived rule per operation.

## Why a separate toolkit

You can always differentiate entry by entry. Take $f(\mathbf{x}) = \lVert A\mathbf{x} - \mathbf{b} \rVert^2$. Written out, it is $\sum_i \big(\sum_j A_{ij} x_j - b_i\big)^2$, and

$$
\frac{\partial f}{\partial x_k} = \sum_i 2\Big(\sum_j A_{ij} x_j - b_i\Big) A_{ik}.
$$

Now you must stare at the indices to recognize $2A^{\top}(A\mathbf{x} - \mathbf{b})$. That works for one layer. For a batched layer $Y = XW$ inside a loss there are three indices on each side, and for attention there are more. The index method has two costs: it is slow and error-prone for a person, and the result is a loop over scalars, when what you want is a matrix expression that a linear algebra library can run fast.

The goal of this chapter is to go from a matrix expression for the function straight to a matrix expression for its derivative, never dropping to indices. Three ideas do it:

1. **Shapes.** Know what shape every derivative must have before computing it.
2. **Differentials.** Compute the small change $df$ caused by a small change $dX$, using rules that look like the scalar ones, then read the gradient off the result.
3. **Products, not Jacobians.** In a chain of operations, never build a Jacobian. Only ever multiply a vector by one.

## Shapes first

A derivative holds one number for each (output entry, input entry) pair. So the count of entries is fixed in advance: outputs times inputs. Only the arrangement is a convention.

<figure>
<svg viewBox="0 0 360 256" width="360" role="img" aria-label="Table of derivative shapes. Scalar by vector with n entries gives a gradient with n entries. Vector with m entries by vector with n entries gives an m by n Jacobian. Scalar by m by n matrix gives an m by n gradient. Vector by matrix gives a tensor with three axes. Matrix by matrix gives a tensor with four axes.">
  <g fill="none" stroke="currentColor">
    <path d="M4 28 H356" stroke-width="1.2"/>
    <path d="M4 76 H356 M4 120 H356 M4 164 H356 M4 208 H356" stroke-width="0.5" opacity="0.5"/>
    <rect x="219" y="41" width="6" height="26" stroke-width="1.3"/>
    <rect x="211" y="85" width="22" height="26" stroke-width="1.3"/>
    <rect x="211" y="129" width="22" height="26" stroke-width="1.3"/>
    <rect x="208" y="177" width="20" height="22" stroke-width="1.3"/>
    <path d="M212 177 V173 H232 V195 H228" stroke-width="1.3"/>
    <rect x="206" y="223" width="18" height="20" stroke-width="1.3"/>
    <path d="M210 223 V219 H228 V239 H224 M214 219 V215 H232 V235 H228" stroke-width="1.3"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="8" y="20" font-weight="600">output</text>
    <text x="96" y="20" font-weight="600">input</text>
    <text x="206" y="20" font-weight="600">derivative</text>
    <text x="8" y="58">scalar f</text>
    <text x="96" y="58">vector x (n)</text>
    <text x="244" y="50">gradient</text>
    <text x="244" y="66">n entries, like x</text>
    <text x="8" y="102">vector y (m)</text>
    <text x="96" y="102">vector x (n)</text>
    <text x="244" y="94">Jacobian</text>
    <text x="244" y="110">m × n</text>
    <text x="8" y="146">scalar f</text>
    <text x="96" y="146">matrix X (m × n)</text>
    <text x="244" y="138">gradient</text>
    <text x="244" y="154">m × n, like X</text>
    <text x="8" y="190">vector y (m)</text>
    <text x="96" y="190">matrix X (p × q)</text>
    <text x="244" y="182">3-axis tensor</text>
    <text x="244" y="198">m × p × q</text>
    <text x="8" y="236">matrix Y</text>
    <text x="96" y="236">matrix X</text>
    <text x="244" y="228">4-axis tensor</text>
    <text x="244" y="244">rarely formed</text>
  </g>
</svg>
<figcaption>What differentiated by what gives what. The first three rows are objects you compute. The last two are objects you avoid building: you only ever need them multiplied by a gradient.</figcaption>
</figure>

### The layout convention

For a vector-valued $\mathbf{y} \in \mathbb{R}^m$ and a vector $\mathbf{x} \in \mathbb{R}^n$ there are two ways to arrange the $mn$ partial derivatives, and textbooks are split between them.

- **Numerator layout**: rows follow the output. The derivative of $\mathbf{y}$ by $\mathbf{x}$ is $m \times n$, and the derivative of a scalar by $\mathbf{x}$ is a $1 \times n$ row.
- **Denominator layout**: rows follow the input. The derivative of $\mathbf{y}$ by $\mathbf{x}$ is $n \times m$ (the transpose), and the derivative of a scalar by $\mathbf{x}$ is an $n \times 1$ column.

Formulas from the two camps differ by transposes, which is the main reason an identity copied from one source fails next to an identity from another. This book, like the deep learning frameworks, uses the following mix and sticks to it:

- The Jacobian of $\mathbf{y}$ with respect to $\mathbf{x}$ is $m \times n$, with $J_{ij} = \partial y_i / \partial x_j$ (numerator layout).
- The gradient of a scalar **has the shape of the variable**: $\nabla_{\mathbf{x}} f$ is a column like $\mathbf{x}$, and $\nabla_X f$ is $m \times n$ like $X$, with entry $(i, j)$ equal to $\partial f / \partial X_{ij}$.

So the gradient of a scalar is the transpose of its $1 \times n$ Jacobian. The payoff of "gradient has the shape of the variable" is that the update $X \leftarrow X - \eta \, \nabla_X f$ type-checks with no reshaping.

### Why you rarely form the tensor

Take $\mathbf{y} = W\mathbf{x}$ with $W$ of shape $3 \times 4$. The derivative of $\mathbf{y}$ with respect to $W$ has $3 \times 3 \times 4 = 36$ entries, and $\partial y_i / \partial W_{jk} = [i = j] \, x_k$: output $i$ only depends on row $i$ of $W$. Only 12 of the 36 entries are non-zero, and they are copies of $\mathbf{x}$.

What training needs is never this tensor by itself. It needs the gradient of a scalar loss $L$, which is the tensor contracted with the upstream gradient $\boldsymbol{\delta} = \partial L / \partial \mathbf{y}$:

$$
\frac{\partial L}{\partial W_{jk}} = \sum_i \delta_i \, [i = j] \, x_k = \delta_j x_k
\qquad\Longrightarrow\qquad
\nabla_W L = \boldsymbol{\delta} \, \mathbf{x}^{\top}.
$$

The contraction collapses to an outer product with 12 entries. For a layer with 4096 inputs and outputs, the tensor would have $4096^3 \approx 7 \times 10^{10}$ entries, and the outer product has $1.7 \times 10^7$. Every method in this chapter is a way of getting the contracted answer without passing through the tensor.

### Checking by shapes

Suppose $Y = XW$ with $X$ of shape $n \times d$ and $W$ of shape $d \times k$, and you hold $G = \partial L / \partial Y$, which is $n \times k$ like $Y$. The gradient for $W$ must be $d \times k$ and must be built from $X$ and $G$. The only product that fits is $X^{\top} G$: $(d \times n)(n \times k)$. The gradient for $X$ must be $n \times d$, built from $G$ and $W$: only $G W^{\top}$ fits. Both guesses are correct, as derived below.

The shape check is a filter, not a proof. It cannot tell $A$ from $A^{\top}$ when $A$ is square, and it cannot see a missing factor of 2. For those you need a numerical check. The helper below is used for every identity in this chapter: it compares a claimed gradient with central differences, entry by entry, and checks the shape first.

```python
import numpy as np


def numeric_grad(f, X, h=1e-6):
    """Central-difference gradient of a scalar function f at the array X. Same shape as X."""
    X = np.array(X, dtype=float)                 # a private copy, perturbed in place
    G = np.zeros_like(X)
    for idx in np.ndindex(X.shape):
        old = X[idx]
        X[idx] = old + h
        f_plus = f(X)
        X[idx] = old - h
        f_minus = f(X)
        X[idx] = old
        G[idx] = (f_plus - f_minus) / (2 * h)
    return G


def check_grad(f, grad, X, tol=1e-6):
    """Assert that the claimed gradient of f at X has the right shape and matches finite differences."""
    grad = np.asarray(grad, dtype=float)
    assert grad.shape == np.shape(X), f"shape check failed: {grad.shape} vs {np.shape(X)}"
    numeric = numeric_grad(f, X)
    error = np.max(np.abs(numeric - grad)) / max(1.0, np.max(np.abs(numeric)))
    assert error < tol, f"gradient check failed: relative error {error:.2e}"
    return error


rng = np.random.default_rng(0)
W0, x0, delta0 = rng.normal(size=(3, 4)), rng.normal(size=4), rng.normal(size=3)

# The 3 x 3 x 4 derivative of y = W x with respect to W: entry [i, j, k] = [i == j] * x[k].
tensor = np.zeros((3, 3, 4))
for i in range(3):
    tensor[i, i, :] = x0
    check_grad(lambda W, i=i: (W @ x0)[i], tensor[i], W0)       # slice i is the gradient of y_i
assert np.count_nonzero(tensor) == 12 and tensor.size == 36

# Contracting it with the upstream gradient gives the outer product, which is all you ever need.
assert np.allclose(np.einsum("i,ijk->jk", delta0, tensor), np.outer(delta0, x0))
check_grad(lambda W: delta0 @ (W @ x0), np.outer(delta0, x0), W0)
```

## The differential method

### Differentials

The derivative was introduced as the best linear approximation: $f(x + h) \approx f(x) + f'(x) h$. The **differential** $df$ is that linear part: the change in $f$, to first order, when the input changes by a small $dx$. For matrices the definition is the same. Perturb $X$ by a small matrix $dX$ of the same shape, expand $F(X + dX) - F(X)$, and keep only the terms with exactly one factor of $dX$. That is $dF$.

The point of working with differentials is that $dF$ always has the same shape as $F$, whatever the shape of $X$. No tensors appear. A differential is an ordinary matrix expression, so it can be manipulated with ordinary matrix algebra.

The rules:

| Expression | Differential | Why |
|---|---|---|
| constant $A$ | $0$ | it does not change |
| $\alpha X + \beta Y$ | $\alpha \, dX + \beta \, dY$ | linearity |
| $XY$ | $dX \, Y + X \, dY$ | product rule, **order kept** |
| $X^{\top}$, $\;\operatorname{tr}(X)$ | $(dX)^{\top}$, $\;\operatorname{tr}(dX)$ | both are linear |

The product rule comes from expanding $(X + dX)(Y + dY) = XY + dX\,Y + X\,dY + dX\,dY$ and dropping the last term, which is second order. It is the scalar rule with one difference: matrices do not commute, so each $dX$ stays in the slot where its $X$ was.

Two more rules follow from these.

**Inverse.** Differentiate both sides of $X X^{-1} = I$ with the product rule: $dX \, X^{-1} + X \, d(X^{-1}) = 0$. Solve for the unknown:

$$
d(X^{-1}) = -X^{-1} \, dX \, X^{-1}.
$$

It is the scalar rule $d(1/x) = -dx / x^2$, with the two factors of $1/x$ forced to sit on either side.

**Log-determinant.** Factor $\det(X + dX) = \det(X) \, \det(I + X^{-1} dX)$. For a small matrix $E$, $\det(I + E) = 1 + \operatorname{tr}(E)$ to first order: in the expansion of the determinant, the product of the diagonal entries $\prod_i (1 + E_{ii})$ contributes $1 + \sum_i E_{ii}$, and every other term contains at least two off-diagonal entries of $E$, so it is second order. Taking logs and using $\log(1 + t) \approx t$:

$$
d(\log\det X) = \operatorname{tr}(X^{-1} \, dX).
$$

```python
def differential(F, X, dX, t=1e-6):
    """Numerical dF: the first-order change of F(X) along the direction dX."""
    return (F(X + t * dX) - F(X - t * dX)) / (2 * t)


X0 = rng.normal(size=(4, 4)) + 4 * np.eye(4)        # well conditioned, positive determinant
Y0, dX, dY = rng.normal(size=(4, 4)), rng.normal(size=(4, 4)), rng.normal(size=(4, 4))
X_inv = np.linalg.inv(X0)
assert np.linalg.det(X0) > 0

t = 1e-6
d_product = ((X0 + t * dX) @ (Y0 + t * dY) - (X0 - t * dX) @ (Y0 - t * dY)) / (2 * t)
assert np.allclose(d_product, dX @ Y0 + X0 @ dY)
assert not np.allclose(d_product, Y0 @ dX + X0 @ dY)                  # the order matters
assert np.allclose(differential(np.linalg.inv, X0, dX), -X_inv @ dX @ X_inv, atol=1e-7)
log_det = lambda M: np.linalg.slogdet(M)[1]
assert np.isclose(differential(log_det, X0, dX), np.trace(X_inv @ dX))
assert np.isclose(np.linalg.det(np.eye(4) + 1e-4 * dX), 1 + 1e-4 * np.trace(dX), atol=1e-6)
```

### Reading the gradient off

For a scalar function of a vector, the multivariable linear approximation says $df = \sum_i \frac{\partial f}{\partial x_i} dx_i$. For a scalar function of a matrix, the sum runs over all entries: $df = \sum_{i,j} \frac{\partial f}{\partial X_{ij}} \, dX_{ij}$. That double sum is a dot product between two matrices treated as long vectors, and it has a compact name:

$$
\sum_{i,j} G_{ij} \, dX_{ij} = \operatorname{tr}(G^{\top} dX).
$$

So there is a dictionary between a differential and the derivative it encodes:

| If you can write | then |
|---|---|
| $df = \mathbf{g}^{\top} d\mathbf{x}$ | the gradient is $\nabla_{\mathbf{x}} f = \mathbf{g}$ |
| $df = \operatorname{tr}(G^{\top} dX)$ | the gradient is $\nabla_X f = G$ |
| $d\mathbf{y} = J \, d\mathbf{x}$ | the Jacobian is $J$ |

The whole method is to massage $df$ into one of these forms. The form is unique, so whatever multiplies $dX$ **is** the gradient.

### The trace trick

Getting to $\operatorname{tr}(G^{\top} dX)$ usually means moving $dX$ from the middle of a product to the right-hand end. Four facts about the trace do that:

1. A scalar equals its own trace: $s = \operatorname{tr}(s)$. This lets you wrap any scalar expression in a trace.
2. $\operatorname{tr}(A) = \operatorname{tr}(A^{\top})$.
3. The trace is linear: $\operatorname{tr}(A + B) = \operatorname{tr}(A) + \operatorname{tr}(B)$.
4. **The cyclic property**: $\operatorname{tr}(ABC) = \operatorname{tr}(BCA) = \operatorname{tr}(CAB)$. You may move the last factor to the front, as often as you like. It holds even when the factors are not square, as long as the products are defined. It does not allow arbitrary reordering: $\operatorname{tr}(ABC) \ne \operatorname{tr}(BAC)$ in general.

The cyclic property is the single fact $\operatorname{tr}(AB) = \sum_{i,j} A_{ij} B_{ji} = \operatorname{tr}(BA)$ applied with one factor grouped.

The recipe:

1. Take the differential of the expression with the rules above.
2. If the result is a scalar, wrap it in a trace.
3. Cycle (and transpose) until each term reads $\operatorname{tr}(\text{something} \cdot dX)$.
4. The gradient is the transpose of that something.

### Six worked examples

**1. A linear function.** $f(\mathbf{x}) = \mathbf{a}^{\top}\mathbf{x}$. The differential is $df = \mathbf{a}^{\top} d\mathbf{x}$, which is already in the dictionary: $\nabla f = \mathbf{a}$.

**2. A quadratic form.** $f(\mathbf{x}) = \mathbf{x}^{\top} A \mathbf{x}$. The product rule gives two terms, one for each $\mathbf{x}$:

$$
df = d\mathbf{x}^{\top} A \mathbf{x} + \mathbf{x}^{\top} A \, d\mathbf{x}.
$$

The first term is a scalar, so it equals its own transpose, $\mathbf{x}^{\top} A^{\top} d\mathbf{x}$. Then $df = \mathbf{x}^{\top}(A^{\top} + A) \, d\mathbf{x}$ and $\nabla f = (A + A^{\top})\mathbf{x}$.

With numbers: $A = \begin{bmatrix} 1 & 2 \\ 0 & 3 \end{bmatrix}$ and $\mathbf{x} = (1, 1)$ give $f = x_1^2 + 2x_1x_2 + 3x_2^2$, whose partial derivatives at that point are $2 + 2 = 4$ and $2 + 6 = 8$. The formula gives $\begin{bmatrix} 2 & 2 \\ 2 & 6 \end{bmatrix}\begin{bmatrix} 1 \\ 1 \end{bmatrix} = (4, 8)$.

**3. Least squares and the normal equations.** $f(\mathbf{x}) = \lVert A\mathbf{x} - \mathbf{b} \rVert^2$. Name the residual $\mathbf{r} = A\mathbf{x} - \mathbf{b}$, so $f = \mathbf{r}^{\top}\mathbf{r}$ and $d\mathbf{r} = A \, d\mathbf{x}$. Then

$$
df = 2\,\mathbf{r}^{\top} d\mathbf{r} = 2\,\mathbf{r}^{\top} A \, d\mathbf{x}
\qquad\Longrightarrow\qquad
\nabla_{\mathbf{x}} f = 2A^{\top}(A\mathbf{x} - \mathbf{b}).
$$

Setting the gradient to zero gives the **normal equations** $A^{\top}A\mathbf{x} = A^{\top}\mathbf{b}$, the same equations that [linear algebra derives from projection](./linear-algebra#least-squares-solving-systems-with-no-exact-solution). Naming an intermediate and differentiating it separately is the chain rule, done in two lines.

The same method differentiates the same function with respect to the **matrix**. Hold $\mathbf{x}$ fixed and vary $A$: $d\mathbf{r} = dA \, \mathbf{x}$, so $df = 2\,\mathbf{r}^{\top} dA \, \mathbf{x} = \operatorname{tr}(2\,\mathbf{x}\mathbf{r}^{\top} dA)$ after wrapping in a trace and cycling $\mathbf{x}$ to the front. The gradient is the transpose of what multiplies $dA$: $\nabla_A f = 2\,\mathbf{r}\mathbf{x}^{\top}$, an outer product with the shape of $A$.

**4. A trace of a product.** $f(X) = \operatorname{tr}(AXB)$ with $A$ of shape $p \times m$, $X$ of shape $m \times n$ and $B$ of shape $n \times p$. Then $df = \operatorname{tr}(A \, dX \, B) = \operatorname{tr}(BA \, dX)$ by cycling $B$ to the front. So $G^{\top} = BA$ and

$$
\nabla_X \operatorname{tr}(AXB) = A^{\top}B^{\top}.
$$

Shape check: $(m \times p)(p \times n) = m \times n$, the shape of $X$.

**5. The log-determinant.** $f(X) = \log\det X$. The rule gives $df = \operatorname{tr}(X^{-1} dX)$ directly, so $G^{\top} = X^{-1}$ and

$$
\nabla_X \log\det X = X^{-\top}.
$$

This one identity fits a Gaussian. For data with sample covariance $S$, the log-likelihood of a zero-mean [multivariate normal](./distributions#the-multivariate-normal) as a function of the precision matrix $\Lambda = \Sigma^{-1}$ is, up to constants and a positive factor, $\log\det\Lambda - \operatorname{tr}(S\Lambda)$. Its gradient is $\Lambda^{-\top} - S^{\top}$, which is zero exactly when $\Lambda^{-1} = S$: the maximum likelihood covariance is the sample covariance. The same identity gives the gradient of the [Gaussian process marginal likelihood](../ml/gaussian-processes#the-log-marginal-likelihood).

**6. The Frobenius norm of a matrix product.** The squared Frobenius norm is the sum of squared entries, $\lVert M \rVert_F^2 = \operatorname{tr}(M^{\top}M)$, and its differential is $2\operatorname{tr}(M^{\top} dM)$ (example 3 with a matrix in place of the residual). For $f(X) = \lVert AX \rVert_F^2$, $dM = A \, dX$, so $df = 2\operatorname{tr}(X^{\top}A^{\top}A \, dX)$ and $\nabla_X f = 2A^{\top}AX$.

With two unknown factors, as in [matrix factorization](../ml/recommender-systems#matrix-factorization), take $f(U, V) = \lVert UV^{\top} - M \rVert_F^2$ and $R = UV^{\top} - M$. Then $dR = dU \, V^{\top} + U \, dV^{\top}$ and

$$
df = 2\operatorname{tr}(R^{\top} dU \, V^{\top}) + 2\operatorname{tr}(R^{\top} U \, dV^{\top})
   = 2\operatorname{tr}(V^{\top}R^{\top} dU) + 2\operatorname{tr}(U^{\top}R \, dV).
$$

The first term was cycled. The second was transposed inside the trace and then cycled. Reading off: $\nabla_U f = 2RV$ and $\nabla_V f = 2R^{\top}U$.

```python
a = rng.normal(size=5)
x = rng.normal(size=5)
A_sq = rng.normal(size=(5, 5))
A_tall, b_tall = rng.normal(size=(7, 5)), rng.normal(size=7)

# 1 and 2: linear and quadratic forms.
check_grad(lambda v: a @ v, a, x)
check_grad(lambda v: v @ A_sq @ v, (A_sq + A_sq.T) @ x, x)
A_small, ones2 = np.array([[1.0, 2.0], [0.0, 3.0]]), np.array([1.0, 1.0])
assert np.allclose((A_small + A_small.T) @ ones2, [4.0, 8.0])
check_grad(lambda v: v @ A_small @ v, [4.0, 8.0], ones2)

# 3: least squares, with respect to x and with respect to A.
r = A_tall @ x - b_tall
check_grad(lambda v: np.sum((A_tall @ v - b_tall) ** 2), 2 * A_tall.T @ r, x)
check_grad(lambda M: np.sum((M @ x - b_tall) ** 2), 2 * np.outer(r, x), A_tall)
x_hat = np.linalg.solve(A_tall.T @ A_tall, A_tall.T @ b_tall)             # normal equations
assert np.allclose(2 * A_tall.T @ (A_tall @ x_hat - b_tall), 0.0, atol=1e-10)
assert np.allclose(x_hat, np.linalg.lstsq(A_tall, b_tall, rcond=None)[0])

# 4: tr(A X B), with non-square factors.
A4, X4, B4 = rng.normal(size=(2, 3)), rng.normal(size=(3, 4)), rng.normal(size=(4, 2))
check_grad(lambda M: np.trace(A4 @ M @ B4), A4.T @ B4.T, X4)
assert np.isclose(np.trace(A4 @ X4 @ B4), np.trace(B4 @ A4 @ X4))         # cyclic property

# 5: log det, and the Gaussian maximum likelihood fit.
check_grad(log_det, X_inv.T, X0)
data = rng.normal(size=(50, 3)) @ rng.normal(size=(3, 3))
S = data.T @ data / 50
gaussian_fit = lambda Lam: log_det(Lam) - np.trace(S @ Lam)
Lam_hat = np.linalg.inv(S)
check_grad(gaussian_fit, np.linalg.inv(Lam_hat).T - S.T, Lam_hat)
assert np.allclose(np.linalg.inv(Lam_hat).T - S.T, 0.0, atol=1e-9)        # stationary at Sigma = S

# 6: Frobenius norms of products.
check_grad(lambda M: np.sum((A4 @ M) ** 2), 2 * A4.T @ A4 @ X4, X4)
U, V, M_target = rng.normal(size=(6, 2)), rng.normal(size=(4, 2)), rng.normal(size=(6, 4))
R = U @ V.T - M_target
check_grad(lambda U_: np.sum((U_ @ V.T - M_target) ** 2), 2 * R @ V, U)
check_grad(lambda V_: np.sum((U @ V_.T - M_target) ** 2), 2 * R.T @ U, V)
```

## Elementwise functions and broadcasting

### The Hadamard product

Activations apply a scalar function $\sigma$ to every entry. Each output entry depends only on the matching input entry, so the differential is entry by entry too:

$$
d\,\sigma(X) = \sigma'(X) \odot dX,
$$

where $\odot$ is the **Hadamard product**, which means entry-by-entry multiplication of two arrays of the same shape. To get a Hadamard product out of the way inside a trace, use the fact that the sum of all entries of a triple elementwise product does not care how it is grouped:

$$
\operatorname{tr}\big(A^{\top}(B \odot C)\big) = \sum_{i,j} A_{ij} B_{ij} C_{ij} = \operatorname{tr}\big((A \odot B)^{\top} C\big).
$$

**Example.** $f(\mathbf{x}) = \mathbf{1}^{\top} \tanh(A\mathbf{x})$, the sum of the activations of a layer. With $\mathbf{z} = A\mathbf{x}$:

$$
df = \mathbf{1}^{\top}\big(\tanh'(\mathbf{z}) \odot A\,d\mathbf{x}\big) = \tanh'(\mathbf{z})^{\top} A \, d\mathbf{x}
\qquad\Longrightarrow\qquad
\nabla f = A^{\top} \tanh'(\mathbf{z}),
$$

with $\tanh'(\mathbf{z}) = 1 - \tanh^2(\mathbf{z})$ applied entry by entry.

### Broadcasting is a hidden sum

Code writes `Y = X + b` with `X` of shape $n \times k$ and `b` of shape $k$, and [broadcasting](../deep-learning/numpy-and-pytorch#broadcasting) silently copies `b` into every row. In matrix notation the copy is explicit: $Y = X + \mathbf{1}\mathbf{b}^{\top}$, where $\mathbf{1}$ is a column of $n$ ones. Given the gradient $G = \nabla_Y L$:

$$
dL = \operatorname{tr}(G^{\top} \, \mathbf{1} \, d\mathbf{b}^{\top}) = \operatorname{tr}(d\mathbf{b}^{\top} G^{\top}\mathbf{1}) = (G^{\top}\mathbf{1})^{\top} d\mathbf{b}
\qquad\Longrightarrow\qquad
\nabla_{\mathbf{b}} L = G^{\top}\mathbf{1}.
$$

$G^{\top}\mathbf{1}$ is the sum of the rows of $G$: `G.sum(axis=0)`. The general rule: **a value that was copied receives the sum of the gradients of its copies**, so the gradient of a broadcast operation sums over the axes that broadcasting created or stretched. It is the matrix form of "gradients add when a value is used more than once".

The rule runs in the other direction as well. If the forward pass sums, $\mathbf{s} = X^{\top}\mathbf{1}$ (column sums), then $d\mathbf{s} = dX^{\top}\mathbf{1}$ and $\nabla_X L = \mathbf{1}\,(\nabla_{\mathbf{s}} L)^{\top}$: the backward pass copies the gradient into every row. Sum and broadcast are each other's backward pass.

```python
A_act, x_act = rng.normal(size=(6, 4)), rng.normal(size=4)
z_act = A_act @ x_act
check_grad(lambda v: np.sum(np.tanh(A_act @ v)), A_act.T @ (1 - np.tanh(z_act) ** 2), x_act)

# <A, B * C> = <A * B, C>: grouping does not matter inside a sum of elementwise products.
P_, Q_, R_ = rng.normal(size=(3, 3, 4))
assert np.isclose(np.trace(P_.T @ (Q_ * R_)), np.trace((P_ * Q_).T @ R_))

# Broadcast add: the bias gradient is the upstream gradient summed over the batch axis.
X_b, bias, G_up = rng.normal(size=(5, 3)), rng.normal(size=3), rng.normal(size=(5, 3))
check_grad(lambda b_: np.sum(G_up * (X_b + b_)), G_up.sum(axis=0), bias)

# Sum in the forward pass: the gradient is broadcast back to every row.
g_s = rng.normal(size=3)
check_grad(lambda X_: g_s @ X_.sum(axis=0), np.ones((5, 1)) * g_s, X_b)
```

## The chain rule as Jacobian products

### Never build the Jacobians

A network is a composition $\mathbf{x} \to \mathbf{h}_1 \to \mathbf{h}_2 \to \mathbf{y}$, and the [chain rule](./calculus#jacobians-and-hessians) says its Jacobian is the product $J = J_3 J_2 J_1$ of the layer Jacobians. Two observations decide how that product should be computed.

**The product is associative, but its cost is not.** Suppose every layer is $1000$ wide and the output is a scalar loss, so $J_3$ is a $1 \times 1000$ row. Grouping from the left, $(J_3 J_2) J_1$, is two row-times-matrix products: about $2 \times 10^6$ multiplications. Grouping from the right, $J_3 (J_2 J_1)$, starts with a matrix-times-matrix product: $10^9$ multiplications. Same answer, a factor of 500 apart.

**A layer's Jacobian is far bigger than the work needed to apply it.** The Jacobian of an elementwise activation on $n$ entries is an $n \times n$ diagonal matrix. Multiplying a vector by it is $n$ scalar multiplications, and storing it as a matrix would cost $n^2$. A linear layer on a batch has a Jacobian with (batch $\times$ outputs) $\times$ (batch $\times$ inputs) entries, and applying it is one matrix product.

So the operations a layer must support are not "give me your Jacobian" but two products with it.

- A **Jacobian-vector product** (JVP) is $J\mathbf{v}$: given a perturbation $\mathbf{v}$ of the layer's input, how does its output move? The answer has the shape of the output.
- A **vector-Jacobian product** (VJP) is $\mathbf{u}^{\top}J$, or as a column $J^{\top}\mathbf{u}$: given the gradient $\mathbf{u}$ of the loss with respect to the layer's output, what is the gradient with respect to its input? The answer has the shape of the input.

<figure>
<svg viewBox="0 0 360 212" width="360" role="img" aria-label="Two rows of three boxes labeled J1, J2 and J3. In the top row, forward mode, a tangent vector v enters on the left and is pushed right, becoming J1 v, then J2 J1 v, then J3 J2 J1 v. In the bottom row, reverse mode, a vector u enters on the right and is pulled left, becoming u transpose J3, then u transpose J3 J2, then u transpose J3 J2 J1.">
  <defs><marker id="mc-arr" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0 0 L9 4.5 L0 9 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.4">
    <rect x="62" y="30" width="56" height="30" rx="4"/>
    <rect x="152" y="30" width="56" height="30" rx="4"/>
    <rect x="242" y="30" width="56" height="30" rx="4"/>
    <path d="M14 45 H58" marker-end="url(#mc-arr)"/>
    <path d="M118 45 H148" marker-end="url(#mc-arr)"/>
    <path d="M208 45 H238" marker-end="url(#mc-arr)"/>
    <path d="M298 45 H346" marker-end="url(#mc-arr)"/>
    <rect x="62" y="132" width="56" height="30" rx="4"/>
    <rect x="152" y="132" width="56" height="30" rx="4"/>
    <rect x="242" y="132" width="56" height="30" rx="4"/>
    <path d="M346 147 H302" stroke-dasharray="5 3" marker-end="url(#mc-arr)"/>
    <path d="M242 147 H212" stroke-dasharray="5 3" marker-end="url(#mc-arr)"/>
    <path d="M152 147 H122" stroke-dasharray="5 3" marker-end="url(#mc-arr)"/>
    <path d="M62 147 H14" stroke-dasharray="5 3" marker-end="url(#mc-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="180" y="16" font-weight="600">Forward mode: push a tangent (JVP)</text>
    <text x="90" y="50">J₁</text>
    <text x="180" y="50">J₂</text>
    <text x="270" y="50">J₃</text>
    <text x="36" y="80">v</text>
    <text x="134" y="80">J₁v</text>
    <text x="224" y="80">J₂J₁v</text>
    <text x="318" y="80">J₃J₂J₁v</text>
    <text x="180" y="118" font-weight="600">Reverse mode: pull a gradient back (VJP)</text>
    <text x="90" y="152">J₁</text>
    <text x="180" y="152">J₂</text>
    <text x="270" y="152">J₃</text>
    <text x="324" y="182">uᵀ</text>
    <text x="226" y="182">uᵀJ₃</text>
    <text x="136" y="182">uᵀJ₃J₂</text>
    <text x="40" y="182">uᵀJ₃J₂J₁</text>
    <text x="180" y="204">only vectors travel; no box is ever written out</text>
  </g>
</svg>
<figcaption>The same chain of Jacobians, multiplied from the two ends. Forward mode carries a vector shaped like the input from left to right. Reverse mode carries a vector shaped like the output from right to left.</figcaption>
</figure>

### Forward mode and reverse mode

**Forward mode** pushes a tangent $\mathbf{v}$ through the chain alongside the values: $\mathbf{v} \to J_1\mathbf{v} \to J_2 J_1 \mathbf{v} \to \cdots$. One pass yields $J\mathbf{v}$, the derivative of **every output** along **one input direction**. Choosing $\mathbf{v}$ to be the $j$-th standard basis vector gives column $j$ of the Jacobian, so the full Jacobian of a function from $\mathbb{R}^n$ to $\mathbb{R}^m$ costs $n$ passes. Nothing needs to be stored: the tangent moves with the computation.

**Reverse mode** runs the function first, storing the intermediate values, then pulls a vector $\mathbf{u}$ back: $\mathbf{u}^{\top} \to \mathbf{u}^{\top}J_3 \to \mathbf{u}^{\top}J_3J_2 \to \cdots$. One pass yields $\mathbf{u}^{\top}J$, the derivative of **one weighted combination of outputs** with respect to **every input**. Choosing $\mathbf{u}$ to be a basis vector gives one row, so the full Jacobian costs $m$ passes. Its price is memory: every intermediate value needed by a VJP must be kept until the backward pass reaches it.

| | Forward mode (JVP) | Reverse mode (VJP) |
|---|---|---|
| One pass gives | one column of $J$ | one row of $J$ |
| Full Jacobian costs | $n$ passes (inputs) | $m$ passes (outputs) |
| Extra memory | none beyond the tangent | all intermediates |
| Wins when | few inputs, many outputs | many inputs, few outputs |

Each pass of either kind costs a small constant multiple of evaluating the function. Training has millions of inputs (the parameters) and one output (the loss), so $m = 1$: one reverse pass with $u = 1$ gives the whole gradient. **Backpropagation is that sequence of VJPs**, one per layer, as [the backpropagation chapter](../deep-learning/backpropagation#why-backward-and-not-forward) argues from the other direction. Forward mode wins for a function of a few variables with many outputs (the sensitivity of a whole simulated trajectory to one parameter), and it reappears below as half of the Hessian-vector product.

### Differentials give both

The differential of a layer **is** its JVP: $dY$ in terms of $dX$ tells you how an input perturbation moves the output. The VJP comes from the same line by the trace trick. Write $\bar{Y} = \nabla_Y L$ for the gradient arriving from downstream (same shape as $Y$), so that $dL = \operatorname{tr}(\bar{Y}^{\top} dY)$. Substitute the layer's differential for $dY$, cycle until it reads $\operatorname{tr}(\bar{X}^{\top} dX)$, and $\bar{X}$ is the gradient to pass upstream. That three-step move derives every backward pass in the next section.

The code below writes a three-layer function with a hand-coded JVP and VJP, neither of which builds a Jacobian, and checks both against the Jacobian assembled by finite differences. The last assertion is the **dot-product test**: $\mathbf{u}^{\top}(J\mathbf{v}) = (J^{\top}\mathbf{u})^{\top}\mathbf{v}$ must hold for any $\mathbf{u}$ and $\mathbf{v}$, which checks a JVP and a VJP against each other with no Jacobian at all.

```python
def numeric_jac(f, x, h=1e-6):
    """Jacobian of a vector function by central differences: one column per input."""
    x = np.asarray(x, dtype=float)
    columns = []
    for j in range(x.size):
        step = np.zeros_like(x)
        step[j] = h
        columns.append((f(x + step) - f(x - step)) / (2 * h))
    return np.stack(columns, axis=1)


W1, W2, W3 = rng.normal(size=(8, 5)), rng.normal(size=(6, 8)), rng.normal(size=(3, 6))


def chain_forward(x):
    h1 = np.tanh(W1 @ x)
    h2 = np.tanh(W2 @ h1)
    return W3 @ h2, (h1, h2)


def chain_jvp(x, v):
    """J v: push a tangent forward. Every step is a matrix-vector or elementwise product."""
    _, (h1, h2) = chain_forward(x)
    t1 = (1 - h1 ** 2) * (W1 @ v)
    t2 = (1 - h2 ** 2) * (W2 @ t1)
    return W3 @ t2


def chain_vjp(x, u):
    """J^T u: pull a gradient back, in the reverse order, using the stored h1 and h2."""
    _, (h1, h2) = chain_forward(x)
    g2 = W3.T @ u
    g1 = W2.T @ ((1 - h2 ** 2) * g2)
    return W1.T @ ((1 - h1 ** 2) * g1)


x_c, v_c, u_c = rng.normal(size=5), rng.normal(size=5), rng.normal(size=3)
J_chain = numeric_jac(lambda p: chain_forward(p)[0], x_c)
assert J_chain.shape == (3, 5)                                     # outputs x inputs
assert np.allclose(chain_jvp(x_c, v_c), J_chain @ v_c, atol=1e-7)
assert np.allclose(chain_vjp(x_c, u_c), J_chain.T @ u_c, atol=1e-7)

# The full Jacobian: 5 forward passes (columns) or 3 reverse passes (rows).
by_columns = np.stack([chain_jvp(x_c, e) for e in np.eye(5)], axis=1)
by_rows = np.stack([chain_vjp(x_c, e) for e in np.eye(3)], axis=0)
assert np.allclose(by_columns, by_rows) and np.allclose(by_rows, J_chain, atol=1e-7)

# Dot-product test: <u, J v> == <J^T u, v>.
assert np.isclose(u_c @ chain_jvp(x_c, v_c), chain_vjp(x_c, u_c) @ v_c)
```

## Backward passes of the standard layers

Conventions for this section: a batch is a matrix with **one example per row**, a bar marks the gradient of the scalar loss with respect to that quantity ($\bar{Y} = \nabla_Y L$), and every bar has the shape of the thing under it.

### Linear layer

$Y = XW + \mathbf{1}\mathbf{b}^{\top}$ with $X$ of shape $n \times d$, $W$ of shape $d \times k$ and $\mathbf{b}$ of length $k$. All three inputs can vary:

$$
dY = dX \, W + X \, dW + \mathbf{1} \, d\mathbf{b}^{\top}.
$$

Substitute into $dL = \operatorname{tr}(\bar{Y}^{\top} dY)$ and cycle each term:

$$
dL = \operatorname{tr}(W\bar{Y}^{\top} dX) + \operatorname{tr}(\bar{Y}^{\top}X \, dW) + \operatorname{tr}(d\mathbf{b}^{\top} \bar{Y}^{\top}\mathbf{1}).
$$

Reading off the transposes of what multiplies each differential:

$$
\bar{X} = \bar{Y} W^{\top}, \qquad \bar{W} = X^{\top}\bar{Y}, \qquad \bar{\mathbf{b}} = \bar{Y}^{\top}\mathbf{1}.
$$

These are the shapes guessed earlier. The calculus chapter's single-example result, upstream gradient times input as an outer product, is the $n = 1$ case: $X^{\top}\bar{Y} = \sum_i \mathbf{x}_i \bar{\mathbf{y}}_i^{\top}$ adds one outer product per example. The general matrix product $C = AB$ follows the same pattern and is worth memorizing: $\bar{A} = \bar{C}B^{\top}$ and $\bar{B} = A^{\top}\bar{C}$.

### Elementwise activation

$Y = \sigma(Z)$ has $dY = \sigma'(Z) \odot dZ$, so $dL = \operatorname{tr}\big(\bar{Y}^{\top}(\sigma'(Z) \odot dZ)\big) = \operatorname{tr}\big((\bar{Y} \odot \sigma'(Z))^{\top} dZ\big)$ and

$$
\bar{Z} = \bar{Y} \odot \sigma'(Z).
$$

The activation gates the gradient entry by entry. For ReLU the gate is 0 or 1.

### Softmax and cross-entropy

For one example, the calculus chapter shows by scalar differentiation that the gradient of [softmax with cross-entropy](./calculus#softmax-with-cross-entropy) with respect to the logits is $\mathbf{p} - \mathbf{y}$. Here is the batched form, in two lines. Let $Z$ be the $n \times k$ logits, $P$ the row-wise softmax, and $Y$ the targets with rows summing to 1. Since $\log p_k = z_k - \operatorname{lse}(\mathbf{z})$ with $\operatorname{lse}(\mathbf{z}) = \log\sum_i e^{z_i}$, the mean loss is

$$
L = \frac{1}{n}\Big(\sum_{i} \operatorname{lse}(\mathbf{z}_i) - \operatorname{tr}(Y^{\top}Z)\Big).
$$

The differential of $\operatorname{lse}$ is $\mathbf{p}^{\top}d\mathbf{z}$ (differentiate the log of a sum of exponentials: the softmax falls out). Stacking the rows, $dL = \frac{1}{n}\operatorname{tr}\big((P - Y)^{\top} dZ\big)$, so

$$
\bar{Z} = \frac{1}{n}(P - Y).
$$

The $1/n$ is easy to lose. It belongs there whenever the loss is a mean over the batch.

A softmax that is **not** followed by cross-entropy (attention weights, for example) needs its own VJP. For one row, $d\mathbf{p} = \mathbf{p} \odot d\mathbf{z} - \mathbf{p}\,(\mathbf{p}^{\top}d\mathbf{z})$, so the Jacobian is $\operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^{\top}$, which is symmetric, and

$$
\bar{\mathbf{z}} = \mathbf{p} \odot \bar{\mathbf{p}} - \mathbf{p}\,(\mathbf{p}^{\top}\bar{\mathbf{p}}) = \mathbf{p} \odot \big(\bar{\mathbf{p}} - \mathbf{p}^{\top}\bar{\mathbf{p}}\big).
$$

It costs $O(k)$ per row. The $k \times k$ Jacobian is never formed.

### Layer normalization

[Layer normalization](../deep-learning/training-techniques#layer-normalization) rescales each example to zero mean and unit variance across its $d$ features. For one row $\mathbf{x}$:

$$
\mathbf{c} = \mathbf{x} - \mu\mathbf{1}, \qquad s = \sqrt{\tfrac{1}{d}\mathbf{c}^{\top}\mathbf{c} + \epsilon}, \qquad \mathbf{y} = \mathbf{c} / s,
$$

with $\mu$ the mean of $\mathbf{x}$. This is the first layer where every output depends on every input, so guessing fails and the method earns its keep. Work backward through the three steps.

**From $\mathbf{y}$ to $\mathbf{c}$.** The quotient rule gives $d\mathbf{y} = d\mathbf{c}/s - \mathbf{c}\,ds/s^2$, and differentiating $s^2 = \frac{1}{d}\mathbf{c}^{\top}\mathbf{c} + \epsilon$ gives $ds = \mathbf{c}^{\top}d\mathbf{c}/(d\,s)$. Substituting, and using $\mathbf{c}/s = \mathbf{y}$:

$$
d\mathbf{y} = \frac{1}{s}\Big(I - \frac{\mathbf{y}\mathbf{y}^{\top}}{d}\Big)d\mathbf{c}
\qquad\Longrightarrow\qquad
\bar{\mathbf{c}} = \frac{1}{s}\Big(\bar{\mathbf{y}} - \mathbf{y}\,\frac{\mathbf{y}^{\top}\bar{\mathbf{y}}}{d}\Big).
$$

The matrix in brackets is symmetric, so the VJP uses the same matrix.

**From $\mathbf{c}$ to $\mathbf{x}$.** Centering is the linear map $\mathbf{c} = \big(I - \frac{1}{d}\mathbf{1}\mathbf{1}^{\top}\big)\mathbf{x}$, also symmetric, so $\bar{\mathbf{x}} = \bar{\mathbf{c}} - \operatorname{mean}(\bar{\mathbf{c}})\,\mathbf{1}$: the backward pass of "subtract the mean" is "subtract the mean". Since $\mathbf{y}$ already has zero mean, the two steps combine into

$$
\bar{\mathbf{x}} = \frac{1}{s}\Big(\bar{\mathbf{y}} - \operatorname{mean}(\bar{\mathbf{y}}) - \mathbf{y}\,\operatorname{mean}(\mathbf{y} \odot \bar{\mathbf{y}})\Big).
$$

The formula explains itself. The output does not change when a constant is added to $\mathbf{x}$, so the gradient has no component along $\mathbf{1}$: that is the first subtraction. With $\epsilon = 0$ the output does not change when $\mathbf{x}$ is scaled about its mean either, so the gradient has no component along $\mathbf{c}$: that is the second. A learned gain and bias, $\boldsymbol{\gamma} \odot \mathbf{y} + \boldsymbol{\beta}$, are an elementwise multiply and a broadcast add, both covered above.

### Attention scores

[Attention](../deep-learning/architectures#queries-keys-and-values) computes $S = QK^{\top}/\sqrt{d}$, $A = \operatorname{softmax}(S)$ row by row, and $O = AV$. Every step is already in the toolkit. Going backward from $\bar{O}$:

$$
\begin{aligned}
\bar{V} &= A^{\top}\bar{O}, \qquad \bar{A} = \bar{O}V^{\top} \\[2pt]
\bar{S} &= A \odot \big(\bar{A} - \operatorname{rowsum}(A \odot \bar{A})\big) \\[2pt]
\bar{Q} &= \bar{S}K / \sqrt{d}, \qquad \bar{K} = \bar{S}^{\top}Q / \sqrt{d}
\end{aligned}
$$

The first line is the matrix product rule for $O = AV$. The second is the softmax VJP applied to each row. The third is the matrix product rule for $QK^{\top}$, where the transpose on $K$ in the forward pass becomes a transpose on $\bar{S}$ in the backward pass.

A VJP with upstream gradient $R$ is the gradient of the scalar $\operatorname{tr}(R^{\top}F(X))$. That turns the gradient checker into a VJP checker.

```python
def check_vjp(F, vjp, X, tol=1e-6):
    """The VJP of F at X with upstream gradient R is the gradient of the scalar <R, F(X)>."""
    upstream = np.random.default_rng(1).normal(size=np.shape(F(X)))
    return check_grad(lambda X_: np.sum(upstream * F(X_)), vjp(X, upstream), X, tol)


def softmax_rows(Z):
    E = np.exp(Z - Z.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)


def softmax_rows_vjp(Z, P_bar):
    P = softmax_rows(Z)
    return P * (P_bar - np.sum(P * P_bar, axis=1, keepdims=True))


def layer_norm(X, eps=1e-5):
    C = X - X.mean(axis=1, keepdims=True)
    s = np.sqrt(np.mean(C ** 2, axis=1, keepdims=True) + eps)
    return C / s


def layer_norm_vjp(X, Y_bar, eps=1e-5):
    C = X - X.mean(axis=1, keepdims=True)
    s = np.sqrt(np.mean(C ** 2, axis=1, keepdims=True) + eps)
    Y = C / s
    return (Y_bar - Y_bar.mean(axis=1, keepdims=True) - Y * np.mean(Y * Y_bar, axis=1, keepdims=True)) / s


n, d, k = 5, 4, 3
X_l, W_l, b_l = rng.normal(size=(n, d)), rng.normal(size=(d, k)), rng.normal(size=k)

# Linear layer: all three VJPs.
check_vjp(lambda X_: X_ @ W_l + b_l, lambda X_, Yb: Yb @ W_l.T, X_l)
check_vjp(lambda W_: X_l @ W_ + b_l, lambda W_, Yb: X_l.T @ Yb, W_l)
check_vjp(lambda b_: X_l @ W_l + b_, lambda b_, Yb: Yb.sum(axis=0), b_l)

# Elementwise activation.
check_vjp(np.tanh, lambda Z, Yb: Yb * (1 - np.tanh(Z) ** 2), X_l)

# Softmax followed by mean cross-entropy: gradient (P - Y) / n.
Z_l = X_l @ W_l + b_l
Y_onehot = np.eye(k)[[0, 2, 1, 1, 0]]
mean_ce = lambda Z: -np.sum(Y_onehot * np.log(softmax_rows(Z))) / n
check_grad(mean_ce, (softmax_rows(Z_l) - Y_onehot) / n, Z_l)

# Softmax alone, and its Jacobian diag(p) - p p^T for one row.
check_vjp(softmax_rows, softmax_rows_vjp, Z_l)
p_row = softmax_rows(Z_l[:1])[0]
J_soft = numeric_jac(lambda z: softmax_rows(z[None, :])[0], Z_l[0])
assert np.allclose(J_soft, np.diag(p_row) - np.outer(p_row, p_row), atol=1e-8)

# Layer normalization, and the two directions its gradient cannot have (eps = 0).
check_vjp(layer_norm, layer_norm_vjp, X_l)
X_bar = layer_norm_vjp(X_l, rng.normal(size=(n, d)), eps=0.0)
centered = X_l - X_l.mean(axis=1, keepdims=True)
assert np.allclose(X_bar.sum(axis=1), 0.0) and np.allclose(np.sum(X_bar * centered, axis=1), 0.0)


def attention(Q, K, V):
    return softmax_rows(Q @ K.T / np.sqrt(Q.shape[1])) @ V


def attention_vjp(Q, K, V, O_bar):
    scale = np.sqrt(Q.shape[1])
    S = Q @ K.T / scale
    A = softmax_rows(S)
    V_bar = A.T @ O_bar
    S_bar = softmax_rows_vjp(S, O_bar @ V.T)
    return S_bar @ K / scale, S_bar.T @ Q / scale, V_bar


Q_a, K_a, V_a = rng.normal(size=(3, 4)), rng.normal(size=(6, 4)), rng.normal(size=(6, 2))
check_vjp(lambda Q: attention(Q, K_a, V_a), lambda Q, Ob: attention_vjp(Q, K_a, V_a, Ob)[0], Q_a)
check_vjp(lambda K: attention(Q_a, K, V_a), lambda K, Ob: attention_vjp(Q_a, K, V_a, Ob)[1], K_a)
check_vjp(lambda V: attention(Q_a, K_a, V), lambda V, Ob: attention_vjp(Q_a, K_a, V, Ob)[2], V_a)
```

## Second order

### The Hessian is the Jacobian of the gradient

The gradient $\nabla f$ is itself a function from $\mathbb{R}^n$ to $\mathbb{R}^n$. Its Jacobian is the [Hessian](./calculus#jacobians-and-hessians) $H$. In differential form: take the differential of the gradient, and whatever multiplies $d\mathbf{x}$ is the Hessian.

$$
d(\nabla f) = H \, d\mathbf{x}.
$$

**A quadratic.** $f(\mathbf{x}) = \frac12\mathbf{x}^{\top}A\mathbf{x} - \mathbf{b}^{\top}\mathbf{x}$ has $\nabla f = \frac12(A + A^{\top})\mathbf{x} - \mathbf{b}$, so $H = \frac12(A + A^{\top})$: the symmetric part of $A$, constant everywhere. For symmetric $A$ it is $A$ itself, and the minimizer solves $A\mathbf{x} = \mathbf{b}$.

**Least squares.** $\nabla f = 2A^{\top}(A\mathbf{x} - \mathbf{b})$, so $d(\nabla f) = 2A^{\top}A \, d\mathbf{x}$ and $H = 2A^{\top}A$. Since $\mathbf{v}^{\top}A^{\top}A\mathbf{v} = \lVert A\mathbf{v} \rVert^2 \ge 0$, the Hessian is positive semidefinite, which is why least squares is [convex](./optimization#convexity-when-downhill-is-enough).

**Logistic regression.** With data matrix $X$, probabilities $\mathbf{p} = \sigma(X\mathbf{w})$ and mean cross-entropy loss, the gradient is $\frac{1}{n}X^{\top}(\mathbf{p} - \mathbf{y})$. Only $\mathbf{p}$ depends on $\mathbf{w}$, and $d\mathbf{p} = \mathbf{p} \odot (1 - \mathbf{p}) \odot X \, d\mathbf{w}$, so

$$
H = \frac{1}{n} X^{\top} D X, \qquad D = \operatorname{diag}\big(\mathbf{p} \odot (1 - \mathbf{p})\big).
$$

$D$ has positive entries, so this is positive semidefinite too: logistic regression is convex.

### Hessian-vector products

For $n$ parameters the Hessian has $n^2$ entries, which cannot be stored for a large model. The same escape as before applies: most algorithms only need the Hessian **times a vector**, and that product is cheap. A **Hessian-vector product** (HVP) is $H\mathbf{v}$: the rate at which the gradient changes as you move in direction $\mathbf{v}$. There are three ways to get it without forming $H$.

- **By hand**, when the structure is simple. For least squares $H\mathbf{v} = 2A^{\top}(A\mathbf{v})$ and for logistic regression $H\mathbf{v} = \frac1n X^{\top}\big(\mathbf{p} \odot (1 - \mathbf{p}) \odot X\mathbf{v}\big)$: two matrix-vector products, never an $n \times n$ matrix.
- **Finite difference of gradients.** By the definition of a directional derivative,
  $$
  H\mathbf{v} \approx \frac{\nabla f(\mathbf{x} + \epsilon\mathbf{v}) - \nabla f(\mathbf{x} - \epsilon\mathbf{v})}{2\epsilon}.
  $$
  Two gradient evaluations, approximate, and it works with any code that computes gradients.
- **Double backward.** $H\mathbf{v} = \nabla_{\mathbf{x}}\big(\nabla f(\mathbf{x})^{\top}\mathbf{v}\big)$ with $\mathbf{v}$ held constant: compute the gradient, take its dot product with $\mathbf{v}$ to get a scalar, and differentiate that scalar again. This is exact and costs a small constant multiple of one gradient. Equivalently, apply a JVP to the gradient function (forward mode over reverse mode).

```python-norun
# Not run here: requires PyTorch.
grad, = torch.autograd.grad(loss, w, create_graph=True)   # keep the graph of the gradient itself
hvp, = torch.autograd.grad(grad @ v, w)                   # differentiate the scalar grad . v
```

HVPs are what make second-order information usable at scale: [conjugate gradient](./linear-algebra#iterative-solvers-for-very-large-systems) solves the Newton system $H\mathbf{s} = -\nabla f$ using only products $H\mathbf{v}$, and [power iteration](./linear-algebra#power-iteration-eigenvectors-from-matrix-vector-products) with HVPs finds the largest Hessian eigenvalue, the sharpness that limits the learning rate.

```python
n_s, d_s = 40, 6
X_s, y_s, w_s = rng.normal(size=(n_s, d_s)), rng.integers(0, 2, size=n_s).astype(float), rng.normal(size=d_s)
sigmoid = lambda z: 1 / (1 + np.exp(-z))


def logistic_loss(w):
    p = sigmoid(X_s @ w)
    return -np.mean(y_s * np.log(p) + (1 - y_s) * np.log(1 - p))


logistic_grad = lambda w: X_s.T @ (sigmoid(X_s @ w) - y_s) / n_s


def logistic_hvp(w, v):
    """H v with two matrix-vector products. The d x d Hessian is never formed."""
    p = sigmoid(X_s @ w)
    return X_s.T @ (p * (1 - p) * (X_s @ v)) / n_s


check_grad(logistic_loss, logistic_grad(w_s), w_s)

# The Hessian is the Jacobian of the gradient.
p_s = sigmoid(X_s @ w_s)
H_logistic = X_s.T @ np.diag(p_s * (1 - p_s)) @ X_s / n_s
assert np.allclose(numeric_jac(logistic_grad, w_s), H_logistic, atol=1e-8)
assert np.all(np.linalg.eigvalsh(H_logistic) > 0)                          # convex

# Three routes to H v agree: explicit H, the structured product, a finite difference of gradients.
v_s, eps = rng.normal(size=d_s), 1e-5
fd_hvp = (logistic_grad(w_s + eps * v_s) - logistic_grad(w_s - eps * v_s)) / (2 * eps)
assert np.allclose(logistic_hvp(w_s, v_s), H_logistic @ v_s)
assert np.allclose(fd_hvp, H_logistic @ v_s, atol=1e-8)

# Hessians of a quadratic and of least squares.
quad_grad = lambda v: 0.5 * (A_sq + A_sq.T) @ v - a
check_grad(lambda v: 0.5 * v @ A_sq @ v - a @ v, quad_grad(x), x)
assert np.allclose(numeric_jac(quad_grad, x), 0.5 * (A_sq + A_sq.T), atol=1e-8)
ls_grad = lambda v: 2 * A_tall.T @ (A_tall @ v - b_tall)
assert np.allclose(numeric_jac(ls_grad, x), 2 * A_tall.T @ A_tall, atol=1e-7)

# Power iteration with HVPs alone finds the largest Hessian eigenvalue.
q = np.ones(d_s)
for _ in range(500):
    q = logistic_hvp(w_s, q)
    q /= np.linalg.norm(q)
assert np.isclose(q @ logistic_hvp(w_s, q), np.linalg.eigvalsh(H_logistic)[-1])
```

### The Gauss-Newton approximation

Many losses are a sum of squares of a residual: $f(\mathbf{x}) = \frac12\lVert \mathbf{r}(\mathbf{x}) \rVert^2$ with Jacobian $J = \partial\mathbf{r}/\partial\mathbf{x}$. The gradient is $J^{\top}\mathbf{r}$. Differentiating again with the product rule gives two terms, one from $d\mathbf{r} = J\,d\mathbf{x}$ and one from the change in $J$ itself:

$$
H = J^{\top}J + \sum_i r_i \, \nabla^2 r_i .
$$

The **Gauss-Newton approximation** is the matrix $J^{\top}J$: the Hessian with the second term dropped. It needs only first derivatives, it is always positive semidefinite (so its step never points uphill), and it is exact when the residual is linear or when the fit is perfect, since then either $\nabla^2 r_i$ or $r_i$ vanishes. Products with it are one JVP followed by one VJP. Using it in place of $H$ in [Newton's method](./optimization#newton-s-method-using-curvature) gives the Gauss-Newton method, and adding a multiple of the identity gives Levenberg-Marquardt.

## Derivatives through solves and decompositions

A model sometimes contains a linear solve: $\mathbf{x} = A^{-1}\mathbf{b}$, with a loss downstream of $\mathbf{x}$. Differentiate $A\mathbf{x} = \mathbf{b}$ with the product rule, $dA\,\mathbf{x} + A\,d\mathbf{x} = d\mathbf{b}$, so

$$
d\mathbf{x} = A^{-1}(d\mathbf{b} - dA\,\mathbf{x}).
$$

For the VJP, put this into $dL = \bar{\mathbf{x}}^{\top}d\mathbf{x}$ and define $\boldsymbol{\lambda} = A^{-\top}\bar{\mathbf{x}}$. Then $dL = \boldsymbol{\lambda}^{\top}d\mathbf{b} - \boldsymbol{\lambda}^{\top}dA\,\mathbf{x} = \boldsymbol{\lambda}^{\top}d\mathbf{b} - \operatorname{tr}(\mathbf{x}\boldsymbol{\lambda}^{\top}dA)$, and

$$
\bar{\mathbf{b}} = \boldsymbol{\lambda} = A^{-\top}\bar{\mathbf{x}}, \qquad \bar{A} = -\boldsymbol{\lambda}\,\mathbf{x}^{\top}.
$$

The backward pass of a solve is **one more solve**, with the transposed matrix, plus an outer product. No inverse is formed, and the factorization from the forward solve can be reused. This is the **adjoint method**: the same idea differentiates through the solution of any equation, including iterative solvers and differential equations, without differentiating through the solver's individual steps.

Decompositions follow the same recipe (differentiate the defining equation, then solve for the unknown differentials), but the eigendecomposition needs care. For a symmetric matrix with a simple eigenvalue $\lambda_i$ and unit eigenvector $\mathbf{v}_i$, the eigenvalue is well behaved: $d\lambda_i = \mathbf{v}_i^{\top}\,dA\,\mathbf{v}_i$. The eigenvectors are not: $d\mathbf{v}_i$ contains factors of $1/(\lambda_i - \lambda_j)$, so gradients blow up when two eigenvalues are close, and at a repeated eigenvalue the eigenvectors are not even unique, so the derivative does not exist. Losses that depend on the eigenvectors only through well-defined quantities (a sum over a whole group of equal eigenvalues, a projector) are fine. Losses that pick out individual eigenvectors are numerically fragile. The SVD has the same issue with close singular values.

```python
A_solve = rng.normal(size=(5, 5)) + 5 * np.eye(5)
b_solve, x_bar = rng.normal(size=5), rng.normal(size=5)        # x_bar: gradient arriving at x
x_sol = np.linalg.solve(A_solve, b_solve)
lam = np.linalg.solve(A_solve.T, x_bar)                        # the one extra (adjoint) solve

check_grad(lambda b_: x_bar @ np.linalg.solve(A_solve, b_), lam, b_solve)
check_grad(lambda A_: x_bar @ np.linalg.solve(A_, b_solve), -np.outer(lam, x_sol), A_solve)

# Eigenvalue of a symmetric matrix: d(lambda_i) = v_i^T dA v_i.
S_eig = np.diag([1.0, 2.0, 4.0]) + 0.1 * (A_solve[:3, :3] + A_solve[:3, :3].T)
dS = rng.normal(size=(3, 3))
dS = dS + dS.T                                                 # a symmetric perturbation
eigvals, eigvecs = np.linalg.eigh(S_eig)
d_eigvals = differential(np.linalg.eigvalsh, S_eig, dS)
assert np.allclose(d_eigvals, [eigvecs[:, i] @ dS @ eigvecs[:, i] for i in range(3)], atol=1e-7)
```

## A reference table

Every row is derived by the recipe (differential, trace, cycle, read off) and verified by the code below. Layout: the gradient has the shape of the variable.

| Expression | Differential | Gradient | Notes |
|---|---|---|---|
| $\mathbf{a}^{\top}\mathbf{x}$ | $\mathbf{a}^{\top}d\mathbf{x}$ | $\mathbf{a}$ | |
| $\mathbf{x}^{\top}A\mathbf{x}$ | $\mathbf{x}^{\top}(A + A^{\top})d\mathbf{x}$ | $(A + A^{\top})\mathbf{x}$ | $2A\mathbf{x}$ if $A$ symmetric |
| $\lVert A\mathbf{x} - \mathbf{b} \rVert^2$ | $2\mathbf{r}^{\top}A\,d\mathbf{x}$ | $2A^{\top}\mathbf{r}$ | $\mathbf{r} = A\mathbf{x} - \mathbf{b}$ |
| $\lVert \mathbf{x} \rVert$ | $\mathbf{x}^{\top}d\mathbf{x} / \lVert \mathbf{x} \rVert$ | $\mathbf{x} / \lVert \mathbf{x} \rVert$ | undefined at $\mathbf{0}$ |
| $\mathbf{a}^{\top}X\mathbf{b}$ | $\mathbf{a}^{\top}dX\,\mathbf{b}$ | $\mathbf{a}\mathbf{b}^{\top}$ | outer product |
| $\operatorname{tr}(AX)$ | $\operatorname{tr}(A\,dX)$ | $A^{\top}$ | |
| $\operatorname{tr}(AXB)$ | $\operatorname{tr}(BA\,dX)$ | $A^{\top}B^{\top}$ | cycle $B$ to the front |
| $\operatorname{tr}(X^{\top}AX)$ | $\operatorname{tr}(X^{\top}(A + A^{\top})dX)$ | $(A + A^{\top})X$ | matrix quadratic form |
| $\lVert X \rVert_F^2$ | $2\operatorname{tr}(X^{\top}dX)$ | $2X$ | |
| $\lVert AXB - C \rVert_F^2$ | $2\operatorname{tr}(R^{\top}A\,dX\,B)$ | $2A^{\top}RB^{\top}$ | $R = AXB - C$ |
| $\log\det X$ | $\operatorname{tr}(X^{-1}dX)$ | $X^{-\top}$ | needs $\det X > 0$ |
| $\det X$ | $\det(X)\operatorname{tr}(X^{-1}dX)$ | $\det(X)\,X^{-\top}$ | |
| $\operatorname{tr}(X^{-1})$ | $-\operatorname{tr}(X^{-2}dX)$ | $-(X^{-2})^{\top}$ | |
| $\mathbf{a}^{\top}X^{-1}\mathbf{b}$ | $-\mathbf{a}^{\top}X^{-1}dX\,X^{-1}\mathbf{b}$ | $-X^{-\top}\mathbf{a}\mathbf{b}^{\top}X^{-\top}$ | the solve rule |
| $\mathbf{1}^{\top}\sigma(A\mathbf{x})$ | $\sigma'(A\mathbf{x})^{\top}A\,d\mathbf{x}$ | $A^{\top}\sigma'(A\mathbf{x})$ | $\sigma$ elementwise |
| $\operatorname{lse}(\mathbf{x})$ | $\operatorname{softmax}(\mathbf{x})^{\top}d\mathbf{x}$ | $\operatorname{softmax}(\mathbf{x})$ | $\log\sum_i e^{x_i}$ |

```python
def test_reference_table():
    g = np.random.default_rng(7)
    xv, av, bv = g.normal(size=4), g.normal(size=4), g.normal(size=4)
    A, B, C = g.normal(size=(4, 4)), g.normal(size=(4, 4)), g.normal(size=(4, 4))
    T, c = g.normal(size=(6, 4)), g.normal(size=6)
    X = g.normal(size=(4, 4)) + 4 * np.eye(4)
    Xi = np.linalg.inv(X)
    R = A @ X @ B - C
    soft = np.exp(xv) / np.exp(xv).sum()
    rows = [                                                   # (function, claimed gradient, point)
        (lambda v: av @ v, av, xv),
        (lambda v: v @ A @ v, (A + A.T) @ xv, xv),
        (lambda v: np.sum((T @ v - c) ** 2), 2 * T.T @ (T @ xv - c), xv),
        (lambda v: np.linalg.norm(v), xv / np.linalg.norm(xv), xv),
        (lambda M: av @ M @ bv, np.outer(av, bv), X),
        (lambda M: np.trace(A @ M), A.T, X),
        (lambda M: np.trace(A @ M @ B), A.T @ B.T, X),
        (lambda M: np.trace(M.T @ A @ M), (A + A.T) @ X, X),
        (lambda M: np.sum(M ** 2), 2 * X, X),
        (lambda M: np.sum((A @ M @ B - C) ** 2), 2 * A.T @ R @ B.T, X),
        (lambda M: np.linalg.slogdet(M)[1], Xi.T, X),
        (lambda M: np.linalg.det(M), np.linalg.det(X) * Xi.T, X),
        (lambda M: np.trace(np.linalg.inv(M)), -(Xi @ Xi).T, X),
        (lambda M: av @ np.linalg.inv(M) @ bv, -Xi.T @ np.outer(av, bv) @ Xi.T, X),
        (lambda v: np.sum(np.tanh(T @ v)), T.T @ (1 - np.tanh(T @ xv) ** 2), xv),
        (lambda v: np.log(np.sum(np.exp(v))), soft, xv),
    ]
    assert len(rows) == 16
    for f, grad, point in rows:
        check_grad(f, grad, point)
```

## Checking your own derivations

Use three checks, cheapest first.

**1. Shapes.** Every term of the gradient must have the shape of the variable, and every product in it must be defined. This costs nothing and catches most transposition and ordering mistakes.

**2. Finite differences.** `check_grad` above perturbs each entry in turn, so it costs two function evaluations per entry. Run it on a small random instance (a few rows, a few columns), in double precision, at a random point. Avoid special points: at zero, or at the exact minimum, wrong terms are often multiplied by zero and a wrong gradient passes.

**3. A random direction.** For big inputs, check one directional derivative instead: compare $\big(f(X + tD) - f(X - tD)\big)/2t$ with $\operatorname{tr}(G^{\top}D)$ for a random $D$. Two function evaluations in total, and a wrong gradient almost never agrees along a random direction. The dot-product test from earlier does the same job for a JVP and VJP pair. More on applying this to a whole network is in [gradient checking](../deep-learning/training-and-debugging#_4-gradient-checking).

A numerical check can also mislead. Three ways:

- **Step size.** The central difference has a truncation error that shrinks like $h^2$ and a rounding error that grows like $\epsilon/h$, where $\epsilon \approx 10^{-16}$ is double precision. The total is smallest near $h \approx 10^{-5}$. With $h$ much larger the check fails on a correct gradient because of curvature. With $h$ much smaller it fails because $f(x + h) - f(x - h)$ is mostly rounding noise. In single precision the best possible agreement is only four or five digits, so check in double precision.
- **Kinks.** At a point where the function is not differentiable (ReLU at 0, a max with tied inputs, an absolute value at 0), the finite difference straddles the kink and reports an average of the two slopes. A correct backward pass then "fails". Check away from kinks, or use a smooth activation for the test.
- **Symmetric matrices.** The formulas in the table treat all $n^2$ entries of $X$ as independent. If your code perturbs a symmetric matrix symmetrically (entries $(i, j)$ and $(j, i)$ together), it measures $G_{ij} + G_{ji}$, twice the expected off-diagonal value. And if the function only reads one triangle of its input, as symmetric eigenvalue and Cholesky routines do, an entry-by-entry check sees a lopsided gradient with all the off-diagonal weight in that triangle. In both cases the remedy is the same: derive with unconstrained entries, and if the variable must stay symmetric, symmetrize the gradient, $\frac12(G + G^{\top})$.

```python
smooth = lambda v: np.sum(np.exp(v))
x_step = np.array([0.3, -1.2, 2.0])
step_error = lambda h: np.max(np.abs(numeric_grad(smooth, x_step, h) - np.exp(x_step)))
assert step_error(1e-5) < 1e-8                                  # the sweet spot
assert step_error(1e-1) > 1e-4                                  # too large: truncation error
assert step_error(1e-13) > 1e-6                                 # too small: rounding error

# A kink: ReLU just right of 0 has slope 1, but the finite difference straddles 0.
relu_sum = lambda v: np.sum(np.maximum(v, 0.0))
assert np.isclose(numeric_grad(relu_sum, np.array([1e-9]))[0], 0.5, atol=1e-2)

# A random-direction check: two function evaluations, whatever the size of X.
D_dir = rng.normal(size=(4, 4))
assert np.isclose(differential(log_det, X0, D_dir), np.trace(X_inv @ D_dir))

# Symmetric input, perturbed symmetrically: the off-diagonal entries come out doubled.
S_sym = X0 @ X0.T                                               # symmetric positive definite
G_sym = np.linalg.inv(S_sym)                                    # gradient of log det (symmetric here)
E01 = np.zeros((4, 4))
E01[0, 1] = E01[1, 0] = 1.0
assert np.isclose(differential(log_det, S_sym, E01), 2 * G_sym[0, 1])

# A function that reads only the lower triangle: lopsided numeric gradient, correct after symmetrizing.
top_eig = lambda M: np.linalg.eigvalsh(M)[-1]
v_top = np.linalg.eigh(S_sym)[1][:, -1]
lopsided = numeric_grad(top_eig, S_sym)
assert np.allclose(np.triu(lopsided, 1), 0.0)                   # the upper triangle is ignored
assert np.allclose((lopsided + lopsided.T) / 2, np.outer(v_top, v_top), atol=1e-6)
```

## Common traps

- **Mixing layout conventions.** An identity from a numerator-layout source next to one from a denominator-layout source will be off by a transpose. Pick one rule (here: the gradient has the shape of the variable) and re-derive anything that does not fit it.
- **Commuting matrices in the product rule.** $d(XY)$ is $dX\,Y + X\,dY$, not $Y\,dX + X\,dY$. Each differential stays in its factor's position.
- **Forgetting the transpose when reading off.** From $df = \operatorname{tr}(M\,dX)$ the gradient is $M^{\top}$, not $M$.
- **Writing $2A\mathbf{x}$ for the gradient of a quadratic form** when $A$ is not symmetric. The general answer is $(A + A^{\top})\mathbf{x}$.
- **Dropping the sum over a broadcast axis.** A bias added to a batch gets the sum of the per-example gradients. A shape mismatch here is the hint, and "fixing" it by broadcasting again hides the bug.
- **Losing the batch-mean factor.** A loss averaged over $n$ examples puts $1/n$ on every gradient. Without it the learning rate silently scales with the batch size.
- **Building a Jacobian to multiply by it.** If your backward pass allocates an array with (output size) $\times$ (input size) entries, there is a cheaper VJP.
- **Forming the Hessian to compute a Hessian-vector product.** $H\mathbf{v}$ costs about two gradients. $H$ costs $n$ of them and $n^2$ memory.
- **Trusting a gradient check at a special point** (zero weights, a kink, the optimum), in single precision, or with a badly chosen step.

## Explain it simply

Think of a factory's price list. A function takes in many ingredients, arranged in a grid, and produces one number: the cost. The **gradient** is a price tag on every cell of the grid, saying how much the cost rises if that one ingredient goes up by a unit. It is a grid of the same shape as the ingredients, because there is one tag per cell. If you change many ingredients a little, the change in cost is each change times its tag, all added up. Matrix calculus is the skill of writing down that whole grid of tags in one line instead of working out each tag separately.

The method is to ask "if I nudge the input, how does the output nudge?", and to answer using rules that look like school calculus, except that you must keep things in order because matrices do not commute. Once the answer reads "total change equals tags times nudges, summed", the tags are the gradient.

For a long production line, each station has a simple job: given price tags on what it **makes**, work out price tags on what it **consumes**. It never needs a table of how every output depends on every input. It passes a list of tags backward, the same size as its own inputs. Run that from the end of the line to the start and every ingredient in the whole factory has a tag after one walk. That walk is backpropagation, and each station's step is a vector-Jacobian product. Walking the other way, following one nudged ingredient forward to see everything it affects, is forward mode: good when there are few ingredients and many products.

## Practice questions

1. A layer computes $Y = XW$ with $X$ of shape $32 \times 10$ and $W$ of shape $10 \times 4$, followed by a scalar loss. What are the shapes of $\nabla_W L$ and $\nabla_X L$? How many entries would the full derivative of $Y$ with respect to $W$ have, and why is it never formed?
2. Use differentials to find the gradient of $f(\mathbf{x}) = (\mathbf{x}^{\top}\mathbf{x})^2$.
3. Find $\nabla_X \operatorname{tr}(X^{\top}AX)$ for a square matrix $A$ that is not symmetric.
4. For multi-output linear regression, $f(W) = \lVert XW - Y \rVert_F^2$. Derive $\nabla_W f$ and the equation the minimizer satisfies.
5. Ridge regression minimizes $f(\mathbf{w}) = \lVert X\mathbf{w} - \mathbf{y} \rVert^2 + \lambda\lVert \mathbf{w} \rVert^2$. Find the gradient and the Hessian, and explain why the minimizer is unique for any $\lambda > 0$.
6. A layer computes $Y = AXB$ with $A$ and $B$ fixed. Given $\bar{Y}$, find $\bar{X}$.
7. A function maps $\mathbb{R}^{1000}$ to $\mathbb{R}^3$. How many JVPs give its full Jacobian? How many VJPs? Which mode would you use, and what does the other mode save?
8. In `Y = X + b`, `X` has shape $64 \times 8$ and `b` has shape $8$. Given $\bar{Y}$, what is $\bar{\mathbf{b}}$ and why? If instead $\mathbf{m}$ is the mean of the rows of $X$ and you hold $\bar{\mathbf{m}}$, what is $\bar{X}$?
9. For $f(\mathbf{x}) = \lVert A\mathbf{x} - \mathbf{b} \rVert^2$ with $A$ of shape $m \times n$, how do you compute the Hessian-vector product $H\mathbf{v}$ without forming $H$, and what does each approach cost?
10. A scalar loss depends on $\mathbf{x}$, where $A\mathbf{x} = \mathbf{b}$, through $L = \mathbf{c}^{\top}\mathbf{x}$. Find $\nabla_{\mathbf{b}} L$ and $\nabla_A L$ using one linear solve.

::: details Answers
1. $\nabla_W L$ is $10 \times 4$ and $\nabla_X L$ is $32 \times 10$: each has the shape of its variable. The full derivative of $Y$ ($32 \times 4$) with respect to $W$ ($10 \times 4$) has $128 \times 40 = 5120$ entries, most of them zero. Training only needs it contracted with $\bar{Y}$, which is $X^{\top}\bar{Y}$: 40 entries computed by one matrix product.
2. Let $s = \mathbf{x}^{\top}\mathbf{x}$, so $ds = 2\mathbf{x}^{\top}d\mathbf{x}$. Then $df = 2s\,ds = 4(\mathbf{x}^{\top}\mathbf{x})\,\mathbf{x}^{\top}d\mathbf{x}$, and $\nabla f = 4(\mathbf{x}^{\top}\mathbf{x})\,\mathbf{x}$.
3. $df = \operatorname{tr}(dX^{\top}AX) + \operatorname{tr}(X^{\top}A\,dX)$. Transposing inside the first trace gives $\operatorname{tr}(X^{\top}A^{\top}dX)$, so $df = \operatorname{tr}\big(X^{\top}(A + A^{\top})\,dX\big)$ and the gradient is $(A + A^{\top})X$.
4. With $R = XW - Y$ and $dR = X\,dW$: $df = 2\operatorname{tr}(R^{\top}X\,dW)$, so $\nabla_W f = 2X^{\top}(XW - Y)$. Setting it to zero gives $X^{\top}XW = X^{\top}Y$: the normal equations, solved for every output column at once.
5. $\nabla f = 2X^{\top}(X\mathbf{w} - \mathbf{y}) + 2\lambda\mathbf{w}$ and $H = 2(X^{\top}X + \lambda I)$. For any non-zero $\mathbf{v}$, $\mathbf{v}^{\top}H\mathbf{v} = 2\lVert X\mathbf{v} \rVert^2 + 2\lambda\lVert \mathbf{v} \rVert^2 > 0$, so $H$ is positive definite, the function is strictly convex, and $(X^{\top}X + \lambda I)\mathbf{w} = X^{\top}\mathbf{y}$ has exactly one solution even when $X^{\top}X$ is singular.
6. $dY = A\,dX\,B$, so $dL = \operatorname{tr}(\bar{Y}^{\top}A\,dX\,B) = \operatorname{tr}(B\bar{Y}^{\top}A\,dX)$ and $\bar{X} = A^{\top}\bar{Y}B^{\top}$.
7. 1000 JVPs (one per input, each giving a column) or 3 VJPs (one per output, each giving a row). Use reverse mode: 3 passes instead of 1000. Forward mode would save memory, because it does not need to store the intermediate values.
8. $\bar{\mathbf{b}} = \bar{Y}^{\top}\mathbf{1}$, the sum of $\bar{Y}$ over the 64 rows: `b` was copied into every row, and a copied value receives the sum of the gradients of its copies. For the mean, $\mathbf{m} = \frac{1}{64}X^{\top}\mathbf{1}$, so $\bar{X} = \frac{1}{64}\mathbf{1}\bar{\mathbf{m}}^{\top}$: the gradient is divided by 64 and copied into every row.
9. $H = 2A^{\top}A$, so $H\mathbf{v} = 2A^{\top}(A\mathbf{v})$: two matrix-vector products, $O(mn)$ time and no extra matrix. Forming $H$ first costs $O(mn^2)$ time and $O(n^2)$ memory. A finite difference of two gradients gives the same product (exactly here, up to rounding, because the gradient is linear in $\mathbf{x}$).
10. Here $\bar{\mathbf{x}} = \mathbf{c}$. Solve $A^{\top}\boldsymbol{\lambda} = \mathbf{c}$. Then $\nabla_{\mathbf{b}} L = \boldsymbol{\lambda}$ and $\nabla_A L = -\boldsymbol{\lambda}\mathbf{x}^{\top}$.
:::

```python
def test_practice_answers():
    g = np.random.default_rng(11)
    X, W, Y = g.normal(size=(32, 10)), g.normal(size=(10, 4)), g.normal(size=(32, 4))
    assert (X.T @ Y).shape == W.shape and (Y @ W.T).shape == X.shape and 32 * 4 * 10 * 4 == 5120

    xv, A = g.normal(size=4), g.normal(size=(4, 4))
    check_grad(lambda v: (v @ v) ** 2, 4 * (xv @ xv) * xv, xv)
    check_grad(lambda M: np.trace(M.T @ A @ M), (A + A.T) @ A, A)

    check_grad(lambda W_: np.sum((X @ W_ - Y) ** 2), 2 * X.T @ (X @ W - Y), W)
    W_hat = np.linalg.solve(X.T @ X, X.T @ Y)
    assert np.allclose(X.T @ (X @ W_hat - Y), 0.0, atol=1e-9)

    Xr, yr, wr, lam_r = g.normal(size=(3, 5)), g.normal(size=3), g.normal(size=5), 0.1    # rank-deficient
    ridge_grad = lambda w: 2 * Xr.T @ (Xr @ w - yr) + 2 * lam_r * w
    check_grad(lambda w: np.sum((Xr @ w - yr) ** 2) + lam_r * w @ w, ridge_grad(wr), wr)
    H_ridge = 2 * (Xr.T @ Xr + lam_r * np.eye(5))
    assert np.allclose(numeric_jac(ridge_grad, wr), H_ridge, atol=1e-7)
    assert np.linalg.eigvalsh(H_ridge)[0] > 0 and np.linalg.matrix_rank(Xr.T @ Xr) < 5

    B = g.normal(size=(4, 4))
    check_vjp(lambda M: A @ M @ B, lambda M, Yb: A.T @ Yb @ B.T, A)

    Xm, m_bar = g.normal(size=(64, 8)), g.normal(size=8)
    check_grad(lambda M: m_bar @ M.mean(axis=0), np.ones((64, 1)) * m_bar / 64, Xm)

    T, c, v = g.normal(size=(6, 4)), g.normal(size=6), g.normal(size=4)
    grad_T = lambda p: 2 * T.T @ (T @ p - c)
    assert np.allclose((grad_T(xv + v) - grad_T(xv - v)) / 2, 2 * T.T @ (T @ v))

    As, bs, cs = A + 4 * np.eye(4), g.normal(size=4), g.normal(size=4)
    lam = np.linalg.solve(As.T, cs)
    check_grad(lambda b_: cs @ np.linalg.solve(As, b_), lam, bs)
    check_grad(lambda A_: cs @ np.linalg.solve(A_, bs), -np.outer(lam, np.linalg.solve(As, bs)), As)
```

## Further reading

- [Bright, Edelman and Johnson, "Matrix Calculus (for Machine Learning and Beyond)"](https://arxiv.org/abs/2501.14787) (MIT lecture notes, arXiv 2025): derivatives as linear operators, differentials of matrix functions, forward and reverse mode, and derivatives of determinants, inverses and eigenproblems. The lectures are on [MIT OpenCourseWare, 18.S096](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023).
- [Thomas Minka, "Old and New Matrix Algebra Useful for Statistics"](https://tminka.github.io/papers/matrix) (MIT Media Lab note, 1997, revised 2000): a short note on computing matrix derivatives and second derivatives.
- [Petersen and Pedersen, *The Matrix Cookbook*](https://www2.imm.dtu.dk/pubdb/pubs/3274-full.html) (Technical University of Denmark): a large reference list of matrix identities and derivatives. Check its layout convention against yours before copying a formula.
- [Parr and Howard, "The Matrix Calculus You Need For Deep Learning"](https://explained.ai/matrix-calculus/) (2018): a slower, index-level route to the Jacobians of neural network layers.
- [Mike Giles, "Collected matrix derivative results for forward and reverse mode algorithmic differentiation"](https://people.maths.ox.ac.uk/gilesm/files/AD2008.pdf) (Oxford, 2008): forward-mode and reverse-mode rules for products, inverses, determinants, solves and decompositions.
- [The JAX Autodiff Cookbook](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html) (JAX documentation): Jacobian-vector products, vector-Jacobian products and Hessian-vector products in a real framework.
