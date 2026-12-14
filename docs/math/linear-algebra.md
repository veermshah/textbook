---
title: "Linear algebra for ML"
description: "Vectors, dot products, norms, matrices as transformations, rank, eigenvectors, SVD, PCA and least squares, explained geometrically with NumPy checks."
---

# Linear algebra for ML

**Linear algebra** is the math of vectors and matrices. Almost every ML model is built from them, so ideas such as dot products, rank, eigenvectors and the singular value decomposition (SVD) explain how models and methods such as PCA work.

## Where this fits

Machine learning stores everything as arrays of numbers. A data point is a vector. A dataset is a matrix with one row per example. A neural network layer multiplies a vector by a matrix and adds another vector. An embedding is a vector whose direction carries meaning, and "how similar are these two things?" becomes a dot product. Attention in a transformer is, mechanically, a table of dot products. If you can read a line such as $\mathbf{y} = W\mathbf{x} + \mathbf{b}$ and see what it does geometrically, most of ML notation stops being intimidating.

This chapter builds that picture from the ground up. The order is: vectors and the dot product (measuring length, angle and similarity), matrices as functions that move vectors around, the structure inside a matrix (rank, eigenvectors, singular values), and then the two applications that depend on all of it, PCA and least squares.

In interviews, linear algebra appears in ML rounds: "what is an eigenvector?", "explain PCA", "what does the rank of a matrix tell you?", "why is cosine similarity used for embeddings?". The goal here is that you can answer each with a picture as well as a formula.

**Course map.** This chapter covers the core of MATH 2418 (Linear Algebra): vectors, matrix algebra, linear systems, independence, rank, determinants, eigenvalues and orthogonality, plus the singular value decomposition, which that course reaches only briefly. Row-reduction by hand is not drilled here. PCA as a preprocessing tool is continued in [Feature engineering and dimensionality reduction](../ml/features-and-dimensionality).

## Vectors

A **vector** is an ordered list of numbers. There are two ways to think of one, and you should hold both:

- **As data:** a list of features. A house might be $(3 \text{ bedrooms}, 1500 \text{ sq ft}, 20 \text{ years old})$.
- **As geometry:** an arrow from the origin to a point, with a length and a direction.

Vectors are written in bold lowercase and, by convention, as columns:

$$
\mathbf{v} = \begin{bmatrix} 3 \\ 4 \end{bmatrix} \in \mathbb{R}^2
$$

$\mathbb{R}^n$ is the set of all vectors with $n$ real components. Embeddings live in spaces such as $\mathbb{R}^{768}$, which cannot be drawn, but every rule below works the same way as in $\mathbb{R}^2$.

Two operations define everything else:

$$
\begin{bmatrix} 1 \\ 2 \end{bmatrix} + \begin{bmatrix} 3 \\ 1 \end{bmatrix} = \begin{bmatrix} 4 \\ 3 \end{bmatrix}
\qquad\qquad
2 \begin{bmatrix} 1 \\ 2 \end{bmatrix} = \begin{bmatrix} 2 \\ 4 \end{bmatrix}
$$

**Addition** is component by component (geometrically: place the arrows tip to tail). **Scalar multiplication** stretches the arrow, and a negative scalar flips it.

A **linear combination** of vectors is any sum of scaled copies: $c_1 \mathbf{v}_1 + c_2 \mathbf{v}_2 + \cdots + c_k \mathbf{v}_k$. The whole subject is the study of linear combinations. Hold on to that phrase.

## The dot product

The **dot product** takes two vectors of the same size and returns one number:

$$
\mathbf{a} \cdot \mathbf{b} = \mathbf{a}^{\top} \mathbf{b} = \sum_{i=1}^{n} a_i b_i = a_1 b_1 + a_2 b_2 + \cdots + a_n b_n
$$

That is the computation. The meaning comes from an equivalent geometric formula:

$$
\mathbf{a} \cdot \mathbf{b} = \lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert \cos\theta
$$

where $\theta$ is the angle between the vectors and $\lVert \cdot \rVert$ is length. So the dot product measures **how much two vectors point the same way**, scaled by their lengths:

| Dot product | Angle | Meaning |
|---|---|---|
| positive | less than 90° | pointing in broadly the same direction |
| zero | exactly 90° | **orthogonal** (perpendicular): unrelated directions |
| negative | more than 90° | pointing in broadly opposite directions |

**Why the two formulas agree.** Apply the law of cosines to the triangle with sides $\mathbf{a}$, $\mathbf{b}$ and $\mathbf{a} - \mathbf{b}$: $\lVert \mathbf{a} - \mathbf{b} \rVert^2 = \lVert \mathbf{a} \rVert^2 + \lVert \mathbf{b} \rVert^2 - 2 \lVert \mathbf{a} \rVert \lVert \mathbf{b} \rVert \cos\theta$. Expanding the left side with the component formula gives $\lVert \mathbf{a} \rVert^2 + \lVert \mathbf{b} \rVert^2 - 2 \, \mathbf{a} \cdot \mathbf{b}$. Comparing the two finishes it.

### Length, cosine similarity and projection

The dot product of a vector with itself is its squared length, which is the Pythagorean theorem:

$$
\lVert \mathbf{a} \rVert = \sqrt{\mathbf{a} \cdot \mathbf{a}} = \sqrt{a_1^2 + a_2^2 + \cdots + a_n^2}
$$

Dividing out the lengths leaves only the angle. This is **cosine similarity**, the standard way to compare embeddings:

$$
\cos\theta = \frac{\mathbf{a} \cdot \mathbf{b}}{\lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert} \in [-1, 1]
$$

It ignores magnitude and compares direction only, which is what you want when a long document and a short one on the same topic should count as similar.

The **projection** of $\mathbf{b}$ onto $\mathbf{a}$ is the shadow $\mathbf{b}$ casts on the line through $\mathbf{a}$: the closest point to $\mathbf{b}$ on that line.

$$
\operatorname{proj}_{\mathbf{a}} \mathbf{b} = \frac{\mathbf{a} \cdot \mathbf{b}}{\mathbf{a} \cdot \mathbf{a}} \, \mathbf{a}
$$

<figure>
<svg viewBox="0 0 400 210" width="400" role="img" aria-label="Vector b projected onto vector a. The projection is the shadow of b along a, and the leftover part of b is perpendicular to a.">
  <defs><marker id="la-arr" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0 0 L9 4.5 L0 9 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor">
    <path d="M40 180 L340 105" stroke-width="1.8" marker-end="url(#la-arr)"/>
    <path d="M40 180 L190 40" stroke-width="1.8" marker-end="url(#la-arr)"/>
    <path d="M190 40 L216.5 136" stroke-width="1.2" stroke-dasharray="5 4"/>
    <path d="M40 186 L214 142.5" stroke-width="3.4" transform="translate(1.5 6)"/>
    <path d="M205 139 L202 128 L213.5 125" stroke-width="1"/>
    <path d="M78 170.5 A40 40 0 0 0 69 153" stroke-width="1"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="14">
    <text x="345" y="100">a</text>
    <text x="180" y="30">b</text>
    <text x="86" y="160" font-size="13">θ</text>
    <text x="95" y="198" font-size="13">projection of b onto a</text>
    <text x="222" y="85" font-size="13">leftover, perpendicular to a</text>
  </g>
</svg>
<figcaption>The dot product measures how far <strong>b</strong> reaches along the direction of <strong>a</strong>. The projection (thick segment) is that reach as a vector. What is left over is orthogonal to <strong>a</strong>.</figcaption>
</figure>

**Worked example.** Let $\mathbf{a} = (3, 4)$ and $\mathbf{b} = (4, 3)$.

- $\mathbf{a} \cdot \mathbf{b} = 3 \cdot 4 + 4 \cdot 3 = 24$
- $\lVert \mathbf{a} \rVert = \sqrt{9 + 16} = 5$ and $\lVert \mathbf{b} \rVert = 5$
- $\cos\theta = \frac{24}{25} = 0.96$, an angle of about 16°
- $\operatorname{proj}_{\mathbf{a}} \mathbf{b} = \frac{24}{25} (3, 4) = (2.88, 3.84)$

```python
import numpy as np

a = np.array([3.0, 4.0])
b = np.array([4.0, 3.0])

assert a @ b == 24.0
assert np.linalg.norm(a) == 5.0
cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
assert np.isclose(cos, 0.96)
assert np.isclose(np.degrees(np.arccos(cos)), 16.26, atol=0.01)

proj = (a @ b) / (a @ a) * a
assert np.allclose(proj, [2.88, 3.84])
assert np.isclose((b - proj) @ a, 0.0)        # the leftover part is orthogonal to a
```

## Norms: measuring size

A **norm** assigns a length to a vector. The Euclidean length above is the L2 norm, but it is not the only useful one.

| Norm | Formula | For $\mathbf{v} = (3, -4)$ | Where it appears |
|---|---|---|---|
| L1 (Manhattan) | $\lVert \mathbf{v} \rVert_1 = \sum_i \lvert v_i \rvert$ | 7 | lasso regularization, robust losses |
| L2 (Euclidean) | $\lVert \mathbf{v} \rVert_2 = \sqrt{\sum_i v_i^2}$ | 5 | distances, ridge and weight decay |
| L∞ (max) | $\lVert \mathbf{v} \rVert_\infty = \max_i \lvert v_i \rvert$ | 4 | worst-case bounds, adversarial examples |

<figure>
<svg viewBox="0 0 420 160" width="420" role="img" aria-label="The set of vectors with norm one is a diamond for L1, a circle for L2 and a square for L-infinity">
  <g fill="none" stroke="currentColor" stroke-width="1.6">
    <path d="M70 20 L125 75 L70 130 L15 75 Z"/>
    <circle cx="210" cy="75" r="55"/>
    <rect x="295" y="20" width="110" height="110"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="0.7" stroke-dasharray="3 3">
    <path d="M10 75 L130 75 M70 15 L70 135 M150 75 L270 75 M210 15 L210 135 M290 75 L410 75 M350 15 L350 135"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="70" y="152">L1 norm = 1</text>
    <text x="210" y="152">L2 norm = 1</text>
    <text x="350" y="152">L∞ norm = 1</text>
  </g>
</svg>
<figcaption>All the vectors of "length 1" under three norms. The L1 ball has corners on the axes, which is the geometric reason L1 regularization pushes weights to exactly zero (see <a href="../ml/supervised-learning">regularization</a>).</figcaption>
</figure>

A **unit vector** has norm 1. Dividing a vector by its norm (**normalizing**) keeps its direction and sets its length to 1. The **distance** between two vectors is the norm of their difference, $\lVert \mathbf{a} - \mathbf{b} \rVert$. For matrices, the **Frobenius norm** treats the matrix as one long vector: $\lVert A \rVert_F = \sqrt{\sum_{i,j} A_{ij}^2}$.

```python
v = np.array([3.0, -4.0])
assert np.linalg.norm(v, 1) == 7.0
assert np.linalg.norm(v, 2) == 5.0
assert np.linalg.norm(v, np.inf) == 4.0
assert np.isclose(np.linalg.norm(v / np.linalg.norm(v)), 1.0)
```

## Matrices are functions

A **matrix** is a rectangular grid of numbers. An $m \times n$ matrix has $m$ rows and $n$ columns. The useful way to think of it is not as a table but as a **function** that takes a vector in $\mathbb{R}^n$ and returns a vector in $\mathbb{R}^m$.

### Matrix times vector

The product $A\mathbf{x}$ is a **linear combination of the columns of $A$**, with the entries of $\mathbf{x}$ as the weights:

$$
\begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix} \begin{bmatrix} x_1 \\ x_2 \end{bmatrix}
= x_1 \begin{bmatrix} 2 \\ 1 \end{bmatrix} + x_2 \begin{bmatrix} 1 \\ 2 \end{bmatrix}
= \begin{bmatrix} 2x_1 + x_2 \\ x_1 + 2x_2 \end{bmatrix}
$$

The other way to compute it is row by row: entry $i$ of the result is the dot product of row $i$ of $A$ with $\mathbf{x}$. Both views give the same numbers. The column view explains what the matrix **does**. The row view is how you compute by hand.

The column view has an immediate consequence. Feed in the standard basis vectors $\mathbf{e}_1 = (1, 0)$ and $\mathbf{e}_2 = (0, 1)$ and you get back the first and second columns. So:

> **The columns of a matrix are where the basis vectors land.** Knowing that is knowing the whole transformation, because every other vector is a combination of basis vectors and the matrix preserves combinations.

"Preserves combinations" is the definition of a **linear** function: $A(c\,\mathbf{u} + d\,\mathbf{v}) = c\,A\mathbf{u} + d\,A\mathbf{v}$. Geometrically, linear maps keep the origin fixed and keep grid lines straight, parallel and evenly spaced. They can rotate, stretch, shear, reflect and flatten, and nothing else.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 520 240" width="520" role="img" aria-label="The matrix with columns (2,1) and (1,2) maps the unit square to a parallelogram. The vector (1,1) is stretched to (3,3) along its own line and the vector (1,-1) is unchanged.">
  <defs><marker id="la-arr2" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0 0 L9 4.5 L0 9 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor">
    <path d="M30 170 L190 170 M60 225 L60 30" stroke-width="0.7"/>
    <path d="M270 170 L460 170 M300 225 L300 30" stroke-width="0.7"/>
    <path d="M60 170 L100 170 L100 130 L60 130 Z" stroke-width="1" stroke-dasharray="4 3"/>
    <path d="M300 170 L380 130 L420 50 L340 90 Z" stroke-width="1" stroke-dasharray="4 3"/>
    <path d="M60 170 L100 170" stroke-width="2" marker-end="url(#la-arr2)"/>
    <path d="M60 170 L60 130" stroke-width="2" marker-end="url(#la-arr2)"/>
    <path d="M300 170 L380 130" stroke-width="2" marker-end="url(#la-arr2)"/>
    <path d="M300 170 L340 90" stroke-width="2" marker-end="url(#la-arr2)"/>
    <path d="M60 170 L100 130" stroke-width="1.3" marker-end="url(#la-arr2)"/>
    <path d="M60 170 L100 210" stroke-width="1.3" marker-end="url(#la-arr2)"/>
    <path d="M300 170 L420 50" stroke-width="1.3" marker-end="url(#la-arr2)"/>
    <path d="M300 170 L340 210" stroke-width="1.3" marker-end="url(#la-arr2)"/>
    <path d="M200 120 L250 120" stroke-width="1.2" marker-end="url(#la-arr2)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="104" y="184">e₁</text>
    <text x="40" y="128">e₂</text>
    <text x="104" y="126">(1, 1)</text>
    <text x="104" y="222">(1, −1)</text>
    <text x="386" y="134">Ae₁ = (2, 1)</text>
    <text x="318" y="82" text-anchor="end">Ae₂ = (1, 2)</text>
    <text x="426" y="48">(3, 3)</text>
    <text x="346" y="222">(1, −1)</text>
    <text x="225" y="112" text-anchor="middle">A</text>
  </g>
</svg>
</div>
<figcaption>The matrix A with columns (2, 1) and (1, 2) sends the unit square (left) to a parallelogram (right). The basis vectors land on the columns. Two special directions are not knocked off their own line: (1, 1) is stretched by 3, and (1, −1) is left alone. Those are the eigenvectors, covered below.</figcaption>
</figure>

Some transformations to recognize on sight:

$$
\underbrace{\begin{bmatrix} 2 & 0 \\ 0 & 3 \end{bmatrix}}_{\text{scale axes by 2 and 3}}
\qquad
\underbrace{\begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}}_{\text{rotate by } \theta}
\qquad
\underbrace{\begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}}_{\text{shear}}
\qquad
\underbrace{\begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}}_{\text{project onto the x-axis}}
$$

### Matrix times matrix

If $B$ is applied first and then $A$, the combined function is also linear, so it is some matrix. That matrix is the product $AB$. **Matrix multiplication is function composition.**

The rule follows from that. Column $j$ of $AB$ is where $\mathbf{e}_j$ ends up: $B$ sends it to column $j$ of $B$, then $A$ acts on that. So column $j$ of $AB$ is $A$ times column $j$ of $B$. Entry by entry:

$$
(AB)_{ij} = \sum_{k} A_{ik} B_{kj} = (\text{row } i \text{ of } A) \cdot (\text{column } j \text{ of } B)
$$

**Worked example.**

$$
\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} \begin{bmatrix} 5 & 6 \\ 7 & 8 \end{bmatrix}
= \begin{bmatrix} 1 \cdot 5 + 2 \cdot 7 & 1 \cdot 6 + 2 \cdot 8 \\ 3 \cdot 5 + 4 \cdot 7 & 3 \cdot 6 + 4 \cdot 8 \end{bmatrix}
= \begin{bmatrix} 19 & 22 \\ 43 & 50 \end{bmatrix}
$$

Rules that follow from "composition":

- **Shapes.** $(m \times n)(n \times p) = (m \times p)$. The inner dimensions must match, because the output of the first function must be a valid input to the second. Most bugs in ML code are shape mismatches, and this rule is how you debug them.
- **Not commutative.** In general $AB \ne BA$. Rotating then stretching is different from stretching then rotating. Putting on socks then shoes is different from shoes then socks.
- **Associative.** $(AB)C = A(BC)$. You can regroup, but not reorder.
- **Identity.** The identity matrix $I$ (ones on the diagonal, zeros elsewhere) does nothing: $AI = IA = A$.
- **Cost.** Multiplying two $n \times n$ matrices the direct way takes $O(n^3)$ scalar multiplications.

### Transpose and inverse

The **transpose** $A^{\top}$ swaps rows and columns: $(A^{\top})_{ij} = A_{ji}$. A matrix equal to its own transpose is **symmetric**. The transpose of a product reverses the order: $(AB)^{\top} = B^{\top} A^{\top}$.

The **inverse** $A^{-1}$ of a square matrix undoes it: $A^{-1} A = A A^{-1} = I$. Like the transpose, the inverse of a product reverses the order, $(AB)^{-1} = B^{-1} A^{-1}$ (to undo socks-then-shoes, take off shoes first). Not every matrix has an inverse. A matrix that flattens the plane onto a line has destroyed information, and no function can restore it. Such a matrix is called **singular**. The next section makes this precise.

For a $2 \times 2$ matrix the inverse has a closed form:

$$
\begin{bmatrix} a & b \\ c & d \end{bmatrix}^{-1} = \frac{1}{ad - bc} \begin{bmatrix} d & -b \\ -c & a \end{bmatrix}
\qquad \text{when } ad - bc \ne 0
$$

In numerical code, you almost never compute an inverse explicitly. To solve $A\mathbf{x} = \mathbf{b}$, call a solver (`np.linalg.solve`), which is faster and more accurate than forming $A^{-1}$ and multiplying.

```python
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
assert (A @ B == np.array([[19, 22], [43, 50]])).all()
assert not (A @ B == B @ A).all()                         # not commutative
assert ((A @ B).T == B.T @ A.T).all()                     # transpose reverses the order

# Matrix-vector product as a combination of columns.
M = np.array([[2, 1], [1, 2]])
x = np.array([3, -1])
assert (M @ x == 3 * M[:, 0] + (-1) * M[:, 1]).all()
assert (M @ np.array([1, 0]) == M[:, 0]).all()            # e1 lands on the first column

A_inv = np.linalg.inv(A)
assert np.allclose(A_inv, np.array([[4, -2], [-3, 1]]) / (1 * 4 - 2 * 3))
assert np.allclose(A_inv @ A, np.eye(2))
rhs = np.array([5.0, 11.0])
assert np.allclose(np.linalg.solve(A, rhs), A_inv @ rhs)  # same answer; solve is preferred
assert np.allclose(np.linalg.inv(A @ B), np.linalg.inv(B) @ np.linalg.inv(A))

# A neural network layer on a batch: 32 examples with 10 features -> 4 outputs.
X = np.ones((32, 10))
W = np.ones((10, 4))
bias = np.zeros(4)
assert (X @ W + bias).shape == (32, 4)
```

## Span, independence, rank

These four ideas answer one question: **how much does a set of vectors really give you?**

- The **span** of a set of vectors is everything you can reach with linear combinations of them. One non-zero vector spans a line. Two vectors pointing in different directions span a plane.
- Vectors are **linearly independent** if none of them is a linear combination of the others. Equivalently, the only way to combine them into the zero vector is with all-zero weights. A dependent vector is redundant: it adds nothing to the span.
- A **basis** of a space is an independent set that spans it: the minimum number of directions needed to reach everything, with no redundancy. Every basis of a given space has the same size, and that size is the **dimension**.
- The **rank** of a matrix is the number of linearly independent columns. It is the dimension of the **column space**, the set of all possible outputs $A\mathbf{x}$.

A fact that is not obvious and always true: **the number of independent rows equals the number of independent columns.** Row rank equals column rank, so $\operatorname{rank}(A) = \operatorname{rank}(A^{\top})$ and the rank is at most $\min(m, n)$.

**Worked example.**

$$
A = \begin{bmatrix} 1 & 2 & 3 \\ 2 & 4 & 6 \\ 1 & 0 & 1 \end{bmatrix}
$$

The second row is twice the first, so there are only two independent rows and the rank is 2. Checking the columns gives the same answer: the third column equals the first plus the second. This matrix takes all of 3D space and flattens it onto a plane.

The inputs that get flattened to zero form the **null space**: all $\mathbf{x}$ with $A\mathbf{x} = \mathbf{0}$. The **rank-nullity theorem** is the bookkeeping:

$$
\underbrace{\operatorname{rank}(A)}_{\text{dimensions that survive}} + \underbrace{\dim \operatorname{null}(A)}_{\text{dimensions crushed to zero}} = \underbrace{n}_{\text{input dimensions}}
$$

For the example, $2 + 1 = 3$: one direction of inputs, the line through $(1, 1, -1)$, is sent to zero.

### Determinant and invertibility

The **determinant** of a square matrix is the factor by which it scales area (in 2D) or volume (in 3D and up). For a $2 \times 2$ matrix, $\det \begin{bmatrix} a & b \\ c & d \end{bmatrix} = ad - bc$. A negative sign means orientation is flipped. The matrix in the figure above has determinant $2 \cdot 2 - 1 \cdot 1 = 3$: the unit square becomes a parallelogram of area 3. Determinants multiply: $\det(AB) = \det(A) \det(B)$.

A determinant of zero means the matrix squashes space into something with no volume, such as a plane into a line. This ties everything together. For an $n \times n$ matrix $A$, the following statements are all equivalent:

- $A$ is invertible.
- $\det(A) \ne 0$.
- The columns of $A$ are linearly independent.
- $\operatorname{rank}(A) = n$ (full rank).
- The null space contains only the zero vector.
- $A\mathbf{x} = \mathbf{b}$ has exactly one solution for every $\mathbf{b}$.
- Zero is not an eigenvalue of $A$.

**Why this matters in ML.** If two features are perfectly correlated (one column is a multiple of another), the data matrix is rank-deficient, $X^{\top}X$ is singular, and linear regression has no unique solution. That is the linear-algebra description of **multicollinearity**. Low rank is also an opportunity: if a large matrix is approximately low rank, it can be stored and applied with far fewer numbers. That is the idea behind LoRA [fine-tuning](../llms/fine-tuning).

### Orthogonal matrices

A set of vectors is **orthonormal** if each has length 1 and every pair is orthogonal. A square matrix $Q$ whose columns are orthonormal is called an **orthogonal matrix**, and it satisfies

$$
Q^{\top} Q = I, \qquad \text{so} \quad Q^{-1} = Q^{\top}.
$$

Orthogonal matrices are the rigid motions: rotations and reflections. They preserve lengths and angles, since $\lVert Q\mathbf{x} \rVert^2 = \mathbf{x}^{\top} Q^{\top} Q \mathbf{x} = \mathbf{x}^{\top}\mathbf{x} = \lVert \mathbf{x} \rVert^2$. Their inverse is free (just transpose) and they never amplify numerical error, which is why the decompositions below are built from them.

```python
A3 = np.array([[1, 2, 3], [2, 4, 6], [1, 0, 1]])
assert np.linalg.matrix_rank(A3) == 2
assert np.linalg.matrix_rank(A3.T) == 2                   # row rank = column rank
assert (A3 @ np.array([1, 1, -1]) == 0).all()             # a null-space direction
assert np.isclose(np.linalg.det(A3), 0.0)                 # singular

assert np.isclose(np.linalg.det(M), 3.0)                  # area scaling of the figure's matrix

theta = np.pi / 6
Q = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
assert np.allclose(Q.T @ Q, np.eye(2))
assert np.isclose(np.linalg.norm(Q @ v), np.linalg.norm(v))   # rotations preserve length
```

## Eigenvalues and eigenvectors

### The idea

A matrix usually changes a vector's direction. But for most square matrices there are a few special directions where it does not: a vector along one of them comes out pointing along the same line, only stretched, shrunk or flipped. Those directions are the **eigenvectors**, and the stretch factors are the **eigenvalues**.

$$
A\mathbf{v} = \lambda \mathbf{v}, \qquad \mathbf{v} \ne \mathbf{0}
$$

Read it as: "applying $A$ to $\mathbf{v}$ does the same thing as multiplying $\mathbf{v}$ by the number $\lambda$." Along an eigenvector, a complicated matrix behaves like plain scalar multiplication. That is why they are useful: they are the directions in which the matrix is simple.

Look back at the transformation figure. The matrix $A = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$ sends $(1, 1)$ to $(3, 3)$, the same direction three times as long. It sends $(1, -1)$ to $(1, -1)$, unchanged. Every other vector gets turned. So the eigenvectors are $(1, 1)$ with $\lambda = 3$ and $(1, -1)$ with $\lambda = 1$. The whole transformation can be described in one sentence: stretch by 3 along the diagonal and leave the anti-diagonal alone.

Any non-zero multiple of an eigenvector is also an eigenvector with the same eigenvalue, so an eigenvector really names a **line**, and it is conventional to report it as a unit vector.

### Finding them

Rewrite $A\mathbf{v} = \lambda\mathbf{v}$ as $(A - \lambda I)\mathbf{v} = \mathbf{0}$. This says a non-zero vector is sent to zero by $A - \lambda I$, which is only possible if that matrix is singular:

$$
\det(A - \lambda I) = 0
$$

This is the **characteristic equation**. For the example:

$$
\begin{aligned}
\det \begin{bmatrix} 2 - \lambda & 1 \\ 1 & 2 - \lambda \end{bmatrix}
  &= (2 - \lambda)^2 - 1 \\
  &= \lambda^2 - 4\lambda + 3 \\
  &= (\lambda - 3)(\lambda - 1) = 0
\end{aligned}
$$

So $\lambda = 3$ or $\lambda = 1$. For each eigenvalue, solve $(A - \lambda I)\mathbf{v} = \mathbf{0}$. With $\lambda = 3$: $\begin{bmatrix} -1 & 1 \\ 1 & -1 \end{bmatrix}\mathbf{v} = \mathbf{0}$ forces $v_1 = v_2$, the direction $(1, 1)$.

Two quick checks for any matrix: the eigenvalues **sum to the trace** (the sum of the diagonal: $3 + 1 = 2 + 2$) and **multiply to the determinant** ($3 \cdot 1 = 3$).

Not every real matrix has real eigenvectors. A rotation by 90° turns every vector, so no direction is preserved, and its eigenvalues are the complex numbers $\pm i$.

### Diagonalization: changing to the eigenvector basis

If an $n \times n$ matrix has $n$ independent eigenvectors, put them in the columns of a matrix $V$ and the eigenvalues on the diagonal of $\Lambda$. The $n$ equations $A\mathbf{v}_i = \lambda_i \mathbf{v}_i$ stack into $AV = V\Lambda$, so

$$
A = V \Lambda V^{-1}
$$

Read right to left, this is a three-step recipe: $V^{-1}$ re-expresses a vector in eigenvector coordinates, $\Lambda$ scales each coordinate independently, and $V$ converts back. In the right coordinates, the matrix is just a list of scale factors.

Powers become easy, because the inner $V^{-1}V$ pairs cancel:

$$
A^k = V \Lambda^k V^{-1}
$$

Applying $A$ repeatedly multiplies each eigen-direction by $\lambda_i^k$. The direction with the largest $\lvert \lambda \rvert$ grows fastest and eventually dominates. This one observation explains:

- **Power iteration and PageRank.** Repeatedly multiplying any starting vector by $A$ converges to the top eigenvector.
- **Markov chains.** The long-run distribution is the eigenvector of the transition matrix with eigenvalue 1. Markov chains, stationary distributions and PageRank are treated fully in [Bayesian inference, Markov chains and MCMC](./bayesian-inference#markov-chains).
- **Exploding and vanishing gradients.** Backpropagating through many layers multiplies by many matrices. Factors larger than 1 blow up, and factors smaller than 1 die out (see [Neural networks and backpropagation](../deep-learning/backpropagation)).
- **Gradient descent speed.** The eigenvalues of the Hessian set the largest stable learning rate and the convergence speed (see [Optimization basics](./optimization)).

### Symmetric matrices are the nice case

Covariance matrices, Hessians and $A^{\top}A$ are all symmetric, and symmetric matrices behave as well as one could hope. The **spectral theorem** says that a real symmetric matrix has

1. real eigenvalues, and
2. a full set of eigenvectors that can be chosen **orthonormal**.

So the eigenvector matrix is orthogonal ($V^{-1} = V^{\top}$), and the decomposition becomes

$$
A = Q \Lambda Q^{\top} \qquad (A \text{ symmetric}, \; Q \text{ orthogonal}).
$$

Geometrically: every symmetric matrix is a pure stretch along perpendicular axes, with no shear and no rotation.

**Why the eigenvectors are orthogonal** (for distinct eigenvalues). Take $A\mathbf{u} = \lambda\mathbf{u}$ and $A\mathbf{v} = \mu\mathbf{v}$ with $\lambda \ne \mu$. Compute $\mathbf{u}^{\top}A\mathbf{v}$ two ways, using $A = A^{\top}$:

$$
\mathbf{u}^{\top}(A\mathbf{v}) = \mu \, \mathbf{u}^{\top}\mathbf{v}
\qquad\text{and}\qquad
\mathbf{u}^{\top}A\mathbf{v} = (A\mathbf{u})^{\top}\mathbf{v} = \lambda \, \mathbf{u}^{\top}\mathbf{v}
$$

So $(\lambda - \mu)\,\mathbf{u}^{\top}\mathbf{v} = 0$, and since $\lambda \ne \mu$, the dot product $\mathbf{u}^{\top}\mathbf{v}$ must be zero.

A symmetric matrix is **positive semidefinite** (PSD) if $\mathbf{x}^{\top}A\mathbf{x} \ge 0$ for every $\mathbf{x}$, which is equivalent to all eigenvalues being $\ge 0$. It is **positive definite** if the inequality is strict for $\mathbf{x} \ne \mathbf{0}$ (all eigenvalues $> 0$). Covariance matrices are always PSD, and so is any matrix of the form $B^{\top}B$, because $\mathbf{x}^{\top}B^{\top}B\mathbf{x} = \lVert B\mathbf{x} \rVert^2 \ge 0$. A positive definite Hessian means a function curves upward in every direction: a bowl with a unique minimum.

```python
M = np.array([[2.0, 1.0], [1.0, 2.0]])
eigenvalues, Q = np.linalg.eigh(M)            # eigh: for symmetric matrices, ascending eigenvalues
assert np.allclose(eigenvalues, [1.0, 3.0])
assert np.allclose(M @ Q[:, 1], 3.0 * Q[:, 1])                    # A v = lambda v
assert np.allclose(np.abs(Q[:, 1]), [1 / np.sqrt(2), 1 / np.sqrt(2)])   # direction (1, 1)
assert np.allclose(Q.T @ Q, np.eye(2))                            # orthonormal eigenvectors
assert np.allclose(Q @ np.diag(eigenvalues) @ Q.T, M)             # A = Q Lambda Q^T
assert np.isclose(eigenvalues.sum(), np.trace(M)) and np.isclose(eigenvalues.prod(), np.linalg.det(M))

# Powers through the eigendecomposition.
assert np.allclose(np.linalg.matrix_power(M, 5), Q @ np.diag(eigenvalues ** 5) @ Q.T)

# Power iteration: repeated multiplication finds the top eigenvector.
vec = np.array([1.0, 0.0])
for _ in range(50):
    vec = M @ vec
    vec /= np.linalg.norm(vec)
assert np.allclose(vec, [1 / np.sqrt(2), 1 / np.sqrt(2)])

# A two-state Markov chain: columns sum to 1. The long-run distribution has eigenvalue 1.
P = np.array([[0.9, 0.5], [0.1, 0.5]])
state = np.array([0.0, 1.0])
for _ in range(100):
    state = P @ state
assert np.allclose(state, [5 / 6, 1 / 6]) and np.allclose(P @ state, state)

# A rotation by 90 degrees has no real eigenvectors.
rot90 = np.array([[0.0, -1.0], [1.0, 0.0]])
assert np.allclose(np.sort_complex(np.linalg.eigvals(rot90)), [-1j, 1j])
```

## The singular value decomposition

Eigendecomposition has limits: it needs a square matrix, and even then it may not exist or may be complex. The **singular value decomposition** (SVD) has no such limits. **Every** matrix, of any shape, has one.

### The statement

Any $m \times n$ matrix $A$ can be written as

$$
A = U \Sigma V^{\top}
$$

where

- $V$ is an $n \times n$ orthogonal matrix. Its columns are the **right singular vectors**: an orthonormal set of input directions.
- $\Sigma$ is an $m \times n$ diagonal matrix with entries $\sigma_1 \ge \sigma_2 \ge \cdots \ge 0$, the **singular values**.
- $U$ is an $m \times m$ orthogonal matrix. Its columns are the **left singular vectors**: an orthonormal set of output directions.

### The meaning

Reading $A\mathbf{x} = U \Sigma V^{\top}\mathbf{x}$ from right to left: **rotate, stretch along the axes, rotate again.** Every linear map, however complicated it looks, is those three steps.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 600 150" width="600" role="img" aria-label="SVD as three steps: a unit circle is rotated by V transpose, stretched along the axes into an ellipse by Sigma, then rotated by U">
  <defs><marker id="la-arr3" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0 0 L9 4.5 L0 9 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <circle cx="60" cy="65" r="34"/>
    <path d="M60 65 L94 65 M60 65 L60 31" marker-end="url(#la-arr3)"/>
    <circle cx="215" cy="65" r="34"/>
    <path d="M215 65 L239 41 M215 65 L191 41" marker-end="url(#la-arr3)"/>
    <ellipse cx="385" cy="65" rx="60" ry="22"/>
    <path d="M385 65 L445 65 M385 65 L385 43" marker-end="url(#la-arr3)"/>
    <ellipse cx="540" cy="65" rx="60" ry="22" transform="rotate(-35 540 65)"/>
    <path d="M540 65 L589 30.6 M540 65 L527.4 47" marker-end="url(#la-arr3)"/>
    <path d="M108 65 L165 65 M263 65 L310 65 M455 65 L478 65" stroke-width="1.1" marker-end="url(#la-arr3)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="136" y="55">Vᵀ</text>
    <text x="286" y="55">Σ</text>
    <text x="466" y="55">U</text>
    <text x="60" y="130">unit circle</text>
    <text x="215" y="130">rotate</text>
    <text x="385" y="130">stretch by σ₁, σ₂</text>
    <text x="540" y="140">rotate</text>
  </g>
</svg>
</div>
<figcaption>Every matrix maps the unit circle to an ellipse. The SVD names the pieces: the singular values are the lengths of the ellipse's semi-axes, the columns of U are their directions, and the columns of V are the input directions that land on them.</figcaption>
</figure>

Equivalently, column by column: $A\mathbf{v}_i = \sigma_i \mathbf{u}_i$. The matrix sends the input direction $\mathbf{v}_i$ to the output direction $\mathbf{u}_i$, scaled by $\sigma_i$. This looks like the eigenvector equation, with the freedom to use different bases for the input and output.

Facts that fall out:

- **The rank is the number of non-zero singular values.**
- The largest singular value $\sigma_1$ is the most the matrix can stretch any unit vector.
- The ratio $\sigma_1 / \sigma_{\min}$ is the **condition number**. When it is huge, the matrix is nearly singular and solving systems with it amplifies errors.

### Where it comes from

Take the SVD for granted for a moment and compute $A^{\top}A$:

$$
A^{\top}A = (U\Sigma V^{\top})^{\top}(U\Sigma V^{\top}) = V \Sigma^{\top} \underbrace{U^{\top}U}_{I} \Sigma V^{\top} = V \, (\Sigma^{\top}\Sigma) \, V^{\top}
$$

That is an eigendecomposition of the symmetric PSD matrix $A^{\top}A$. So the right singular vectors are the eigenvectors of $A^{\top}A$, and the **singular values are the square roots of its eigenvalues**. The same calculation with $AA^{\top}$ gives the left singular vectors. The spectral theorem guarantees those eigenvectors exist and are orthonormal, which is why the SVD always exists.

### Low-rank approximation

Expanding the product gives a sum of rank-one pieces, ordered from most to least important:

$$
A = \sigma_1 \mathbf{u}_1 \mathbf{v}_1^{\top} + \sigma_2 \mathbf{u}_2 \mathbf{v}_2^{\top} + \cdots + \sigma_r \mathbf{u}_r \mathbf{v}_r^{\top}
$$

The **Eckart-Young theorem** says that keeping the first $k$ terms gives the **best possible rank-$k$ approximation** of $A$ (in both the Frobenius and the largest-singular-value sense). The error is governed by the singular values you dropped. If the singular values fall off quickly, a few terms capture nearly everything. This is the mathematical basis of compression, denoising, latent-factor recommender systems, and PCA.

**Worked example.** For $A = \begin{bmatrix} 3 & 0 \\ 4 & 5 \end{bmatrix}$, $A^{\top}A = \begin{bmatrix} 25 & 20 \\ 20 & 25 \end{bmatrix}$ has eigenvalues 45 and 5, so the singular values are $\sqrt{45} \approx 6.71$ and $\sqrt{5} \approx 2.24$. The best rank-one approximation is $\sigma_1 \mathbf{u}_1 \mathbf{v}_1^{\top} = \begin{bmatrix} 1.5 & 1.5 \\ 4.5 & 4.5 \end{bmatrix}$, and its error (in Frobenius norm) is exactly the dropped singular value, $\sqrt{5}$.

```python
A = np.array([[3.0, 0.0], [4.0, 5.0]])
U, S, Vt = np.linalg.svd(A)
assert np.allclose(S, [np.sqrt(45), np.sqrt(5)])
assert np.allclose(U @ np.diag(S) @ Vt, A)                         # A = U Sigma V^T
assert np.allclose(U.T @ U, np.eye(2)) and np.allclose(Vt @ Vt.T, np.eye(2))
assert np.allclose(np.linalg.eigvalsh(A.T @ A), [5.0, 45.0])       # sigma^2 = eigenvalues of A^T A
assert np.allclose(A @ Vt[0], S[0] * U[:, 0])                      # A v1 = sigma1 u1

rank_one = S[0] * np.outer(U[:, 0], Vt[0])
assert np.allclose(rank_one, [[1.5, 1.5], [4.5, 4.5]])
assert np.isclose(np.linalg.norm(A - rank_one), S[1])              # error = dropped singular value

# The SVD exists for non-square matrices, and the rank is the number of non-zero singular values.
tall = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
assert np.sum(np.linalg.svd(tall, compute_uv=False) > 1e-10) == 1
```

## PCA: finding the directions that matter

### The idea

You have data with many features, and the features are correlated. **Principal component analysis** (PCA) finds a new set of perpendicular axes for the data, ordered so that the first axis is the direction along which the data vary the most, the second is the direction of most remaining variance perpendicular to the first, and so on. Keeping only the first few axes gives a lower-dimensional summary that loses as little variance as possible.

Picture a cloud of points shaped like a tilted cigar. The first principal component points along the cigar's length. If the cigar is thin, one number per point (its position along the length) describes the data almost completely.

### Why the answer is an eigenvector

Center the data by subtracting each feature's mean, giving a matrix $X$ with $n$ rows. The **covariance matrix** is

$$
C = \frac{1}{n - 1} X^{\top} X.
$$

Project every data point onto a unit vector $\mathbf{w}$. The projections are the entries of $X\mathbf{w}$, and their variance is

$$
\frac{1}{n-1} \lVert X\mathbf{w} \rVert^2 = \frac{1}{n-1} \mathbf{w}^{\top}X^{\top}X\mathbf{w} = \mathbf{w}^{\top} C \, \mathbf{w}.
$$

PCA asks for the unit vector that maximizes $\mathbf{w}^{\top} C \mathbf{w}$. Write $\mathbf{w}$ in the orthonormal eigenvector basis of $C$, with coordinates $c_i$ (so $\sum_i c_i^2 = 1$). Then

$$
\mathbf{w}^{\top} C \mathbf{w} = \sum_i \lambda_i c_i^2,
$$

a weighted average of the eigenvalues. A weighted average is largest when all the weight is on the largest value, so the maximum is $\lambda_1$, reached when $\mathbf{w}$ is the top eigenvector. Therefore:

> **The principal components are the eigenvectors of the covariance matrix, and each eigenvalue is the variance of the data along its component.**

The fraction of variance explained by the first $k$ components is $\dfrac{\lambda_1 + \cdots + \lambda_k}{\lambda_1 + \cdots + \lambda_d}$.

### The recipe, and the SVD shortcut

1. Center the data (and usually scale each feature to unit variance, or the feature with the biggest units dominates).
2. Compute the covariance matrix $C$ and its eigenvectors, sorted by eigenvalue. Call the top $k$, as columns, $W_k$.
3. Project: $Z = X W_k$. Each row of $Z$ is a data point in $k$ dimensions.

In practice step 2 is done with the SVD of the centered data. If $X = U\Sigma V^{\top}$, then $C = \frac{1}{n-1} V \Sigma^2 V^{\top}$, so the principal components are the right singular vectors (the rows of $V^{\top}$) and the variances are $\sigma_i^2 / (n - 1)$. This avoids forming $X^{\top}X$, which is more accurate numerically. Reducing to $k$ dimensions and mapping back is exactly the rank-$k$ approximation from Eckart-Young.

**Worked example.** Five points that lie close to the line $y = x$:

```python
X_raw = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 5.0], [5.0, 4.0]])
X_centered = X_raw - X_raw.mean(axis=0)
n_points = len(X_raw)

C = X_centered.T @ X_centered / (n_points - 1)
assert np.allclose(C, [[2.5, 2.25], [2.25, 2.5]])
assert np.allclose(C, np.cov(X_raw, rowvar=False))

variances, components = np.linalg.eigh(C)              # ascending order
assert np.allclose(variances, [0.25, 4.75])
first_pc = components[:, -1]
assert np.allclose(np.abs(first_pc), [1 / np.sqrt(2), 1 / np.sqrt(2)])   # the direction (1, 1)
assert np.isclose(variances[-1] / variances.sum(), 0.95)                 # 95% of the variance

# The same answer through the SVD of the centered data.
_, singular_values, Vt_pca = np.linalg.svd(X_centered, full_matrices=False)
assert np.allclose(singular_values ** 2 / (n_points - 1), [4.75, 0.25])
assert np.allclose(np.abs(Vt_pca[0]), np.abs(first_pc))

# Project to one dimension and reconstruct: the variance of the projection is the top eigenvalue.
z = X_centered @ first_pc
assert np.isclose(z.var(ddof=1), 4.75)
reconstruction = np.outer(z, first_pc) + X_raw.mean(axis=0)
assert np.abs(reconstruction - X_raw).max() < 0.75      # close to the original points
```

The covariance matrix has eigenvalues 4.75 and 0.25. The first principal component is the diagonal direction $(1, 1)/\sqrt{2}$ and carries $4.75 / 5 = 95\%$ of the variance, so replacing each 2D point by its single coordinate along the diagonal loses very little.

PCA has limits: it finds only **linear** structure, it is sensitive to feature scaling, the components can be hard to interpret, and high variance is not the same as usefulness for a prediction task.

## Least squares: solving systems with no exact solution

Fitting a line to more than two points gives a system $A\mathbf{x} = \mathbf{b}$ with more equations than unknowns. There is usually no exact solution, because $\mathbf{b}$ is not in the column space of $A$. The next best thing is the $\mathbf{x}$ that makes $A\mathbf{x}$ as close to $\mathbf{b}$ as possible:

$$
\min_{\mathbf{x}} \; \lVert A\mathbf{x} - \mathbf{b} \rVert^2
$$

**The geometry gives the answer.** The closest point to $\mathbf{b}$ in the column space is its projection onto that space, and at the projection the error $\mathbf{b} - A\mathbf{x}$ is perpendicular to every column of $A$. "Perpendicular to every column" is the statement $A^{\top}(\mathbf{b} - A\mathbf{x}) = \mathbf{0}$, which rearranges to the **normal equations**:

$$
A^{\top}A \, \mathbf{x} = A^{\top}\mathbf{b}
\qquad\Longrightarrow\qquad
\hat{\mathbf{x}} = (A^{\top}A)^{-1}A^{\top}\mathbf{b}
$$

This is the same projection idea as the dot-product figure near the top of the chapter, in more dimensions. The formula needs $A^{\top}A$ to be invertible, which holds exactly when the columns of $A$ are independent (no redundant features). The matrix $(A^{\top}A)^{-1}A^{\top}$ is the **pseudo-inverse** of $A$. This is linear regression. The [calculus chapter](./calculus) derives the same equations by setting a gradient to zero.

```python
xs = np.array([0.0, 1.0, 2.0, 3.0])
ys = np.array([1.0, 3.0, 4.0, 7.0])
design = np.column_stack([np.ones_like(xs), xs])        # columns: intercept, slope

coef = np.linalg.solve(design.T @ design, design.T @ ys)
assert np.allclose(coef, [0.9, 1.9])                    # best line: y = 0.9 + 1.9 x
assert np.allclose(coef, np.linalg.lstsq(design, ys, rcond=None)[0])
assert np.allclose(coef, np.linalg.pinv(design) @ ys)

residual = ys - design @ coef
assert np.allclose(design.T @ residual, 0.0)            # the error is orthogonal to every column
```

## Numerical linear algebra: solving systems on a real computer

Everything above treated numbers as exact. A computer stores each number in 64 bits, and that changes which formulas are safe to use. Two methods that are identical on paper can differ by ten digits of accuracy in code. This section is about the methods that libraries such as `np.linalg` actually run, why they were chosen, and how to tell when the answer cannot be trusted whatever method you use.

### Floating point in one paragraph

A double-precision float keeps about 16 significant decimal digits ([Mixed precision and numerics](../gpu-performance/mixed-precision) explains the bit layout). Every arithmetic operation rounds its result to the nearest representable number, a relative error of at most about $1.1 \times 10^{-16}$. The gap between 1 and the next float, $2^{-52} \approx 2.2 \times 10^{-16}$, is called **machine epsilon**. So no computed result is better than about 16 digits, and the real question is how much an algorithm *amplifies* the tiny errors made at each step. Good algorithms keep them at the $10^{-16}$ level. Bad ones multiply them by huge factors.

Cancellation and compensated summation are covered in [Numerical methods](./numerical-methods#catastrophic-cancellation).

### Do not invert: factor and solve

The formula $\mathbf{x} = A^{-1}\mathbf{b}$ is the right way to think and the wrong way to compute. Three reasons:

- **Cost.** Solving one system by factorization (below) costs about $\tfrac{2}{3}n^3$ arithmetic operations. Computing $A^{-1}$ amounts to solving $n$ systems, one per column of the identity, and costs about $2n^3$: three times as much, before the extra multiplication by $\mathbf{b}$.
- **Accuracy.** A solver finds an $\hat{\mathbf{x}}$ whose **residual** $A\hat{\mathbf{x}} - \mathbf{b}$ is at rounding level. Going through a computed inverse adds a second round of rounding errors, and the residual can be many orders of magnitude larger. (The error in $\mathbf{x}$ itself is often similar for the two, because on a hard problem the condition number, discussed below, dominates both.)
- **Structure.** If $A$ is sparse (mostly zeros) or banded, its factors can stay sparse, but $A^{-1}$ is usually completely dense. A sparse matrix with a million rows fits in memory. Its inverse, with $10^{12}$ entries, does not.

The standard hard test case is the **Hilbert matrix**, $H_{ij} = 1/(i + j - 1)$, whose columns are very nearly dependent.

```python
assert 0.1 + 0.2 != 0.3                                   # each literal is rounded to the nearest double
machine_eps = np.finfo(np.float64).eps
assert machine_eps == 2.0 ** -52 and 1.0 + machine_eps / 2 == 1.0

def hilbert(n):
    """The n x n Hilbert matrix, H[i, j] = 1 / (i + j + 1) with 0-based indices."""
    idx = np.arange(n)
    return 1.0 / (idx[:, None] + idx[None, :] + 1.0)

def relative_residual(A, x, b):
    return np.linalg.norm(A @ x - b) / (np.linalg.norm(A) * np.linalg.norm(x))

H10 = hilbert(10)
x_known = np.ones(10)
b_h = H10 @ x_known

x_by_solve = np.linalg.solve(H10, b_h)
x_by_inverse = np.linalg.inv(H10) @ b_h
res_solve = relative_residual(H10, x_by_solve, b_h)
res_inverse = relative_residual(H10, x_by_inverse, b_h)
assert res_solve < 1e-15                                  # solve: residual at rounding level
assert res_inverse > 100 * res_solve                      # inverse-then-multiply: far larger residual

# A tiny residual does not mean x is right. Here x is wrong in about the fifth digit,
# for a reason no algorithm can fix: the condition number (below) is about 1.6e13.
err_solve = np.linalg.norm(x_by_solve - x_known) / np.linalg.norm(x_known)
assert 1e-9 < err_solve < 1e-2
assert np.linalg.cond(H10) > 1e13
```

### LU with partial pivoting

**Gaussian elimination** is the method from school: subtract multiples of the first equation from the others to eliminate the first unknown, then repeat on the smaller system, until the matrix is upper triangular. The **LU factorization** is the same process with a record kept. The multipliers go into a lower-triangular matrix $L$ with ones on its diagonal, the triangular result is $U$, and $A = LU$.

Triangular systems are easy, which is the point. With $A = LU$, solving $A\mathbf{x} = \mathbf{b}$ splits into $L\mathbf{y} = \mathbf{b}$ (**forward substitution**: the first equation has one unknown, the second then has one new unknown, and so on) and $U\mathbf{x} = \mathbf{y}$ (**back substitution**, the same from the bottom up). Each costs about $n^2$ operations, against $\tfrac{2}{3}n^3$ for the factorization. So factor once and reuse: a thousand right-hand sides cost one factorization plus a thousand cheap triangular solves. That reuse is everything an explicit inverse offers, at a third of the price.

**Why pivoting matters.** Elimination divides by the diagonal entry it is working on, the **pivot**. A zero pivot stops the method, and a tiny pivot is worse because nothing visibly fails. Take

$$
\begin{bmatrix} 10^{-20} & 1 \\ 1 & 1 \end{bmatrix}
\begin{bmatrix} x_1 \\ x_2 \end{bmatrix} =
\begin{bmatrix} 1 \\ 2 \end{bmatrix},
\qquad \text{true solution very close to } (1, 1).
$$

Eliminating with the pivot $10^{-20}$ uses the multiplier $10^{20}$, and the new second row contains $1 - 10^{20}$, which rounds to $-10^{20}$. The original entry 1 has been wiped out, and the computed answer is $(0, 1)$. The matrix itself is harmless (its condition number is about 2.6). The algorithm caused the damage. **Partial pivoting** prevents it: before each elimination step, swap in the row with the largest entry in the current column, so that every multiplier is at most 1 in size. The swaps are recorded in a permutation matrix $P$, giving $PA = LU$. This is what `np.linalg.solve` runs.

The determinant comes for free: $\det A = \pm \prod_i U_{ii}$, with a minus sign when the number of row swaps is odd.

```python
def lu_factor(A):
    """PA = LU by Gaussian elimination with partial pivoting. O(n^3) time, O(n^2) space.
    Returns (perm, L, U, swaps) with A[perm] == L @ U."""
    U = np.array(A, dtype=float)
    n = len(U)
    L = np.eye(n)
    perm = np.arange(n)
    swaps = 0
    for k in range(n - 1):
        p = k + int(np.argmax(np.abs(U[k:, k])))          # largest entry in column k, on or below the diagonal
        if p != k:
            U[[k, p]] = U[[p, k]]
            L[[k, p], :k] = L[[p, k], :k]
            perm[[k, p]] = perm[[p, k]]
            swaps += 1
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]                   # the multiplier, at most 1 in size
            U[i, k:] -= L[i, k] * U[k, k:]
    return perm, L, np.triu(U), swaps

def forward_substitution(L, b):
    """Solve L y = b for lower-triangular L, top row first. O(n^2)."""
    y = np.zeros(len(b))
    for i in range(len(b)):
        y[i] = (b[i] - L[i, :i] @ y[:i]) / L[i, i]
    return y

def back_substitution(U, y):
    """Solve U x = y for upper-triangular U, bottom row first. O(n^2)."""
    x = np.zeros(len(y))
    for i in range(len(y) - 1, -1, -1):
        x[i] = (y[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x

def lu_solve(factors, b):
    perm, L, U, _ = factors
    return back_substitution(U, forward_substitution(L, b[perm]))

nla_rng = np.random.default_rng(0)
A_lu = nla_rng.normal(size=(6, 6))
lu_factors = lu_factor(A_lu)
perm_lu, L_lu, U_lu, swaps_lu = lu_factors
assert np.allclose(A_lu[perm_lu], L_lu @ U_lu)            # PA = LU
assert np.allclose(L_lu, np.tril(L_lu)) and np.abs(L_lu).max() <= 1.0
for _ in range(3):                                        # one factorization, many right-hand sides
    rhs_k = nla_rng.normal(size=6)
    assert np.allclose(lu_solve(lu_factors, rhs_k), np.linalg.solve(A_lu, rhs_k))
assert np.isclose((-1) ** swaps_lu * np.prod(np.diag(U_lu)), np.linalg.det(A_lu))

# The tiny-pivot system, eliminated by hand with no row swap.
A_tiny = np.array([[1e-20, 1.0], [1.0, 1.0]])
b_tiny = np.array([1.0, 2.0])
multiplier = A_tiny[1, 0] / A_tiny[0, 0]                  # 1e20
u22 = A_tiny[1, 1] - multiplier * A_tiny[0, 1]            # 1 - 1e20 rounds to -1e20: the 1 is lost
x2_bad = (b_tiny[1] - multiplier * b_tiny[0]) / u22
x1_bad = (b_tiny[0] - A_tiny[0, 1] * x2_bad) / A_tiny[0, 0]
assert (x1_bad, x2_bad) == (0.0, 1.0)                     # x1 is completely wrong
assert np.linalg.cond(A_tiny) < 3                         # although the problem is well-conditioned
assert np.allclose(lu_solve(lu_factor(A_tiny), b_tiny), [1.0, 1.0])   # with the swap: correct
```

### Cholesky: the factorization for positive definite matrices

When $A$ is symmetric positive definite (covariance matrices, kernel matrices, $X^{\top}X$ with independent columns, Hessians at a strict minimum), elimination can exploit the symmetry. The **Cholesky factorization** writes

$$
A = L L^{\top}, \qquad L \text{ lower triangular with a positive diagonal.}
$$

It costs about $\tfrac{1}{3}n^3$ operations, half of LU, and needs **no pivoting**: positive definiteness bounds the entries of $L$ (each row satisfies $\sum_k L_{ik}^2 = A_{ii}$), so nothing can blow up. The algorithm computes one column at a time, and each diagonal entry is the square root of what is left of $A_{jj}$ after removing the part explained by earlier columns.

That square root doubles as a test. The quantity under it is positive at every step exactly when $A$ is positive definite, so **attempting a Cholesky factorization is the standard way to check positive definiteness**, cheaper and more reliable than computing eigenvalues. When it fails on a matrix that should be positive definite in theory (a covariance matrix with duplicated or nearly duplicated rows, say), the usual repair is **jitter**: add a small multiple of the identity, $A + \epsilon I$, which raises every eigenvalue by $\epsilon$.

Where it appears:

- **Sampling a multivariate Gaussian.** If $\Sigma = LL^{\top}$ and $\mathbf{z}$ is standard normal, then $\boldsymbol{\mu} + L\mathbf{z}$ has covariance $\Sigma$ (see [the multivariate normal](./distributions#the-multivariate-normal)).
- **Gaussian processes.** Fitting and predicting need solves with a kernel matrix and its log-determinant, and both come from one Cholesky factor, since $\log\det A = 2\sum_i \log L_{ii}$. See [Gaussian processes and Bayesian optimization](../ml/gaussian-processes).
- **The normal equations.** $A^{\top}A$ is symmetric positive definite when $A$ has independent columns, so Cholesky is the fast way to solve them. The next subsection explains when that is unwise.

```python
def cholesky_lower(A):
    """A = L L^T for symmetric positive definite A. O(n^3) time (about n^3 / 3 operations).
    Raises ValueError if a pivot is not positive, which means A is not positive definite."""
    n = len(A)
    L = np.zeros((n, n))
    for j in range(n):
        pivot = A[j, j] - L[j, :j] @ L[j, :j]
        if pivot <= 0.0:
            raise ValueError("matrix is not positive definite")
        L[j, j] = np.sqrt(pivot)
        for i in range(j + 1, n):
            L[i, j] = (A[i, j] - L[i, :j] @ L[j, :j]) / L[j, j]
    return L

def is_positive_definite(A):
    try:
        cholesky_lower(A)
        return True
    except ValueError:
        return False

B_spd = nla_rng.normal(size=(8, 5))
A_spd = B_spd.T @ B_spd + 0.1 * np.eye(5)                 # symmetric positive definite
L_chol = cholesky_lower(A_spd)
assert np.allclose(L_chol @ L_chol.T, A_spd) and np.allclose(L_chol, np.linalg.cholesky(A_spd))
rhs_spd = nla_rng.normal(size=5)
x_chol = back_substitution(L_chol.T, forward_substitution(L_chol, rhs_spd))   # two triangular solves
assert np.allclose(x_chol, np.linalg.solve(A_spd, rhs_spd))
assert np.isclose(2 * np.log(np.diag(L_chol)).sum(), np.linalg.slogdet(A_spd)[1])

assert is_positive_definite(A_spd)
assert not is_positive_definite(np.array([[1.0, 2.0], [2.0, 1.0]]))    # eigenvalues 3 and -1

# A kernel matrix with a repeated input is only positive SEMIdefinite: Cholesky breaks down.
pts = np.array([0.0, 0.5, 0.5, 1.0])
K_rbf = np.exp(-0.5 * (pts[:, None] - pts[None, :]) ** 2)
assert not is_positive_definite(K_rbf)
assert is_positive_definite(K_rbf + 1e-8 * np.eye(4))                  # jitter restores it
```

### QR and least squares done properly

The **QR factorization** writes a matrix as $A = QR$, with $Q$ having orthonormal columns and $R$ upper triangular. For a tall $m \times n$ matrix the "thin" version has $Q$ of size $m \times n$ and $R$ of size $n \times n$. The columns of $Q$ are an orthonormal basis for the column space of $A$.

**Gram-Schmidt** is the obvious way to build it: take the columns in order, subtract from each its projections onto the $\mathbf{q}$ vectors found so far, and normalize what remains. In floating point the classical version loses orthogonality badly when columns are nearly dependent. Subtracting nearly equal vectors leaves mostly rounding error, and every later column is then projected against directions that are slightly wrong. **Modified Gram-Schmidt** computes each projection coefficient from the partly reduced vector instead of the original column, which is the same algebra and much more accurate, but still not at rounding level. Libraries use **Householder reflections** instead: each step applies one mirror reflection, itself an orthogonal matrix, chosen to zero out a column below the diagonal. A product of exactly orthogonal operations stays orthogonal to machine precision. The cost for an $m \times n$ matrix is about $2mn^2 - \tfrac{2}{3}n^3$ operations.

**Least squares via QR.** The [normal equations](#least-squares-solving-systems-with-no-exact-solution) $A^{\top}A\mathbf{x} = A^{\top}\mathbf{b}$ are correct mathematics and risky numerics, because forming $A^{\top}A$ **squares the condition number** (defined just below): the singular values of $A^{\top}A$ are $\sigma_i^2$, so the ratio of largest to smallest is squared too. A problem that should lose 5 digits loses 10. Substituting $A = QR$ avoids the product entirely:

$$
A^{\top}A\mathbf{x} = A^{\top}\mathbf{b}
\;\Longrightarrow\; R^{\top}Q^{\top}Q R\,\mathbf{x} = R^{\top}Q^{\top}\mathbf{b}
\;\Longrightarrow\; R\,\mathbf{x} = Q^{\top}\mathbf{b},
$$

one back substitution, working with the condition number of $A$ itself. The normal equations with Cholesky are about twice as fast when $m$ is much larger than $n$, and they are fine for well-conditioned problems. When $A$ is rank-deficient or nearly so, even QR needs care, and the most robust tool is the [SVD](#the-singular-value-decomposition): invert only the singular values above a threshold and treat the rest as zero. That gives the minimum-norm solution, and it is what `np.linalg.lstsq` and `np.linalg.pinv` do.

```python
def gram_schmidt(A, modified):
    """Orthonormalize the columns of A. O(m n^2). Classical GS takes every coefficient from
    the ORIGINAL column; modified GS takes it from the running remainder."""
    m, n = A.shape
    Q = np.zeros((m, n))
    for j in range(n):
        v = A[:, j].copy()
        for i in range(j):
            coeff = Q[:, i] @ (v if modified else A[:, j])
            v -= coeff * Q[:, i]
        Q[:, j] = v / np.linalg.norm(v)
    return Q

def orthogonality_loss(Q):
    return np.linalg.norm(Q.T @ Q - np.eye(Q.shape[1]))

H8 = hilbert(8)                                           # nearly dependent columns
loss_classical = orthogonality_loss(gram_schmidt(H8, modified=False))
loss_modified = orthogonality_loss(gram_schmidt(H8, modified=True))
loss_householder = orthogonality_loss(np.linalg.qr(H8)[0])
assert loss_classical > 1.0                               # the "orthonormal" columns are nothing of the kind
assert loss_modified < 1e-3 * loss_classical              # far better, still well above rounding level
assert loss_householder < 1e-14                           # orthogonal to machine precision

# Least squares: fit a degree-7 polynomial at 50 points. The exact coefficients are all ones.
ts = np.linspace(0.0, 1.0, 50)
V_poly = np.vander(ts, 8, increasing=True)
coef_true = np.ones(8)
y_poly = V_poly @ coef_true
cond_V = np.linalg.cond(V_poly)                           # about 1e5
assert np.isclose(np.linalg.cond(V_poly.T @ V_poly), cond_V ** 2, rtol=1e-2)   # squared: about 1e10

coef_normal = np.linalg.solve(V_poly.T @ V_poly, V_poly.T @ y_poly)    # normal equations
Q_v, R_v = np.linalg.qr(V_poly)                                        # thin QR (Householder)
coef_qr = back_substitution(R_v, Q_v.T @ y_poly)                       # solve R x = Q^T y
err_normal = np.linalg.norm(coef_normal - coef_true)
err_qr = np.linalg.norm(coef_qr - coef_true)
assert err_qr < 1e-7 and err_normal > 100 * err_qr                     # QR keeps far more digits
```

### The condition number: when no algorithm can save you

The Hilbert example had a residual of $10^{-16}$ and an error in the fifth digit. The explanation is a property of the matrix, not of the solver. The **condition number** is

$$
\kappa(A) = \frac{\sigma_{\max}}{\sigma_{\min}} = \lVert A \rVert \, \lVert A^{-1} \rVert ,
$$

the ratio of the largest to the smallest singular value (the two forms agree because the largest stretch of $A^{-1}$ is $1/\sigma_{\min}$). It is 1 for an orthogonal matrix and infinite for a singular one.

**What it bounds.** Perturb the right-hand side: $A\mathbf{x} = \mathbf{b}$ and $A(\mathbf{x} + \delta\mathbf{x}) = \mathbf{b} + \delta\mathbf{b}$. Subtracting gives $\delta\mathbf{x} = A^{-1}\delta\mathbf{b}$, so $\lVert \delta\mathbf{x} \rVert \le \lVert \delta\mathbf{b} \rVert / \sigma_{\min}$. Also $\lVert \mathbf{b} \rVert = \lVert A\mathbf{x} \rVert \le \sigma_{\max}\lVert \mathbf{x} \rVert$, so $1/\lVert \mathbf{x} \rVert \le \sigma_{\max} / \lVert \mathbf{b} \rVert$. Multiplying the two inequalities:

$$
\frac{\lVert \delta\mathbf{x} \rVert}{\lVert \mathbf{x} \rVert} \;\le\; \kappa(A)\, \frac{\lVert \delta\mathbf{b} \rVert}{\lVert \mathbf{b} \rVert}.
$$

A relative error in the data can be amplified by up to $\kappa$ in the answer, and a similar bound holds for errors in $A$. Since the data are rounded to about $10^{-16}$ on entry, the **rule of thumb** is that solving a system loses about $\log_{10}\kappa$ of the 16 digits. For the $10 \times 10$ Hilbert matrix, $\kappa \approx 10^{13}$ leaves three or four.

Geometrically, an ill-conditioned $2 \times 2$ system is a pair of nearly parallel lines: a tiny shift of one line moves the intersection a long way. The code below shifts one right-hand side by $10^{-4}$ and the solution jumps from $(1, 1)$ to $(0, 2)$.

**Conditioning versus stability.** These are two separate things, and the two failures in this section are one of each.

- **Conditioning** belongs to the *problem*: how sensitive the true answer is to the input. Nothing done after the data are stored can undo it.
- **Stability** belongs to the *algorithm*. An algorithm is **backward stable** if the answer it returns is the exact answer to a slightly different problem, with the input changed by a relative amount near $10^{-16}$. LU with partial pivoting (in practice), Cholesky and Householder QR are all backward stable. Elimination without pivoting is not: it wrecked a problem with $\kappa \approx 2.6$.

Put together: error in the answer $\lesssim \kappa \times$ (backward error). A backward stable method on an ill-conditioned problem gives a tiny residual and a possibly poor $\mathbf{x}$, which is the best that is possible. An unstable method can give a poor answer to an easy problem.

**What to do about ill-conditioning.**

- **Rescale.** Columns in wildly different units (metres next to nanometres) inflate $\kappa$ artificially. Standardizing features often removes most of it.
- **Regularize.** Replacing $A^{\top}A$ by $A^{\top}A + \lambda I$ lifts every eigenvalue by $\lambda$, capping the condition number at $(\sigma_{\max}^2 + \lambda)/(\sigma_{\min}^2 + \lambda)$. This is ridge regression ([Linear models](../ml/linear-models)), and jitter is the same trick.
- **Change the formulation.** Use QR instead of the normal equations, an orthogonal polynomial basis instead of raw powers, or a truncated SVD that discards the directions the data cannot determine.

The same number governs iterative methods: gradient descent on a quadratic needs a number of steps proportional to the condition number of the Hessian, as shown in [Optimization basics](./optimization#many-dimensions-conditioning-and-the-zigzag).

```python
A_c = np.array([[1.0, 1.0], [1.0, 1.0001]])               # two nearly parallel lines
sing_c = np.linalg.svd(A_c, compute_uv=False)
kappa_c = sing_c[0] / sing_c[-1]
assert np.isclose(kappa_c, np.linalg.cond(A_c)) and 3e4 < kappa_c < 5e4

b_c = np.array([2.0, 2.0001])                             # exact solution (1, 1)
db_c = np.array([0.0, 1e-4])                              # nudge one right-hand side
x_c = np.linalg.solve(A_c, b_c)
dx_c = np.linalg.solve(A_c, b_c + db_c) - x_c
rel_in = np.linalg.norm(db_c) / np.linalg.norm(b_c)
rel_out = np.linalg.norm(dx_c) / np.linalg.norm(x_c)
assert np.allclose(x_c, [1.0, 1.0]) and np.allclose(x_c + dx_c, [0.0, 2.0])
assert rel_out > 1e4 * rel_in                             # amplified more than ten-thousand-fold
assert rel_out <= kappa_c * rel_in                        # and never by more than the condition number
```

### Power iteration: eigenvectors from matrix-vector products

For a large matrix, a full eigendecomposition ($O(n^3)$) is out of reach and usually unnecessary: you want the top eigenvector or the top few. **Power iteration** gets them using nothing except products $A\mathbf{v}$. Start from a random vector and repeat: multiply by $A$, normalize.

**Why it converges, and how fast.** Let $A$ be diagonalizable with eigenvalues ordered $\lvert\lambda_1\rvert > \lvert\lambda_2\rvert \ge \cdots$ and eigenvectors $\mathbf{q}_i$. Write the start as $\mathbf{v}_0 = \sum_i c_i \mathbf{q}_i$. After $k$ multiplications,

$$
A^k \mathbf{v}_0 = \sum_i c_i \lambda_i^k \mathbf{q}_i
= \lambda_1^k \Big( c_1 \mathbf{q}_1 + \sum_{i \ge 2} c_i \Big(\frac{\lambda_i}{\lambda_1}\Big)^{k} \mathbf{q}_i \Big).
$$

Every unwanted component shrinks relative to the first by its own ratio each step, and the slowest is $\lvert\lambda_2/\lambda_1\rvert$. So the direction error falls like $\lvert\lambda_2/\lambda_1\rvert^k$: a ratio of 0.5 gains a digit every three or four steps, and a ratio of 0.999 needs thousands. A random start has $c_1 \ne 0$ with probability 1.

The eigenvalue estimate is the **Rayleigh quotient** $\mathbf{v}^{\top}A\mathbf{v} / \mathbf{v}^{\top}\mathbf{v}$, the value of $\lambda$ that best fits $A\mathbf{v} \approx \lambda\mathbf{v}$. For a symmetric matrix its error is the *square* of the direction error, so it converges like $\lvert\lambda_2/\lambda_1\rvert^{2k}$, which the code checks.

**More than one vector.** *Deflation* subtracts the found component, $A - \lambda_1\mathbf{q}_1\mathbf{q}_1^{\top}$ for symmetric $A$, and runs again. *Orthogonal iteration* is tidier: iterate a block of $k$ vectors at once and re-orthonormalize with a QR factorization after every multiplication, so they converge to the top $k$ eigenvectors instead of all collapsing onto the first. Run with $k = n$ and rearranged, orthogonal iteration becomes the **QR algorithm**, which (with shifts and other refinements) is how dense eigenvalue routines work. The **Lanczos** method uses the same matrix-vector products but keeps all the iterates and extracts the best estimates from the whole subspace they span, and is the standard choice for large sparse symmetric matrices.

**Uses.** [PageRank](./bayesian-inference#pagerank-the-web-as-a-markov-chain) is power iteration on a web-sized transition matrix. The largest Hessian eigenvalue of a neural network's loss, which sets [the largest stable learning rate](./optimization#the-general-rule-the-limit-is-set-by-curvature), is estimated the same way from Hessian-vector products, without ever forming the Hessian. And the spectral norm $\sigma_{\max}(A)$ is the square root of the top eigenvalue of $A^{\top}A$, so it needs only products with $A$ and $A^{\top}$.

```python
def power_iteration(matvec, n, steps, seed=0):
    """Dominant eigenpair using only matrix-vector products. O(steps * cost of one product)."""
    v = np.random.default_rng(seed).normal(size=n)
    v /= np.linalg.norm(v)
    estimates = []
    for _ in range(steps):
        w = matvec(v)
        estimates.append(v @ w)                           # Rayleigh quotient of the current unit vector
        v = w / np.linalg.norm(w)
    return v, estimates

Q_rand, _ = np.linalg.qr(nla_rng.normal(size=(6, 6)))
eigs_known = np.array([5.0, 4.0, 2.0, 1.0, 0.5, 0.1])
S_sym = Q_rand @ np.diag(eigs_known) @ Q_rand.T           # symmetric, with a known spectrum
v_top, rayleigh = power_iteration(lambda v: S_sym @ v, 6, steps=60)
assert np.isclose(abs(v_top @ Q_rand[:, 0]), 1.0, atol=1e-5)
assert np.isclose(rayleigh[-1], 5.0, atol=1e-8)
eig_errors = 5.0 - np.array(rayleigh)
assert np.isclose(eig_errors[30] / eig_errors[29], (4.0 / 5.0) ** 2, atol=0.01)   # (l2 / l1)^2 per step

def orthogonal_iteration(A, k, steps, seed=0):
    """Top-k eigenvectors of symmetric A: power iteration on k vectors, re-orthonormalized by QR."""
    Qk, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(len(A), k)))
    for _ in range(steps):
        Qk, _ = np.linalg.qr(A @ Qk)
    return Qk

Q_top3 = orthogonal_iteration(S_sym, 3, steps=200)
assert np.allclose(np.diag(Q_top3.T @ S_sym @ Q_top3), [5.0, 4.0, 2.0], atol=1e-6)

# Spectral norm of a rectangular matrix: power iteration on A^T A, never forming it.
A_rect = nla_rng.normal(size=(40, 15))
_, sq_estimates = power_iteration(lambda v: A_rect.T @ (A_rect @ v), 15, steps=300)
assert np.isclose(np.sqrt(sq_estimates[-1]), np.linalg.norm(A_rect, 2), rtol=1e-6)
```

The Rayleigh quotient also turns graph partitioning into an eigenvector problem; see [Spectral graph theory](./spectral-graph-theory#the-relaxation).

### Iterative solvers for very large systems

When $n$ is in the millions, even a factorization is too expensive, but the matrix is often sparse or available only as a function that computes $A\mathbf{v}$. **Iterative solvers** improve a guess using only such products. For symmetric positive definite systems the standard one is the **conjugate gradient** method (CG). It minimizes the bowl $\tfrac12\mathbf{x}^{\top}A\mathbf{x} - \mathbf{b}^{\top}\mathbf{x}$, whose minimizer solves $A\mathbf{x} = \mathbf{b}$, but unlike gradient descent it makes each search direction "conjugate" to the earlier ones ($\mathbf{p}_i^{\top}A\mathbf{p}_j = 0$), so progress made along one direction is never undone. In exact arithmetic it finishes in at most $n$ steps, and in practice it is stopped far earlier: the number of steps to a fixed accuracy grows like $\sqrt{\kappa}$, against $\kappa$ for gradient descent. Each step costs one matrix-vector product and $O(n)$ extra memory. A **preconditioner**, a cheap approximate inverse applied at each step, lowers the effective $\kappa$ and is usually what makes CG practical.

```python
def conjugate_gradient(matvec, b, tol=1e-10, max_iter=1000):
    """Solve A x = b for symmetric positive definite A using only products A @ v.
    O(iterations * cost of one product) time, O(n) extra space."""
    x = np.zeros_like(b)
    r = b.copy()                                          # residual b - A x
    p = r.copy()                                          # search direction
    rs = r @ r
    for it in range(max_iter):
        if np.sqrt(rs) <= tol * np.linalg.norm(b):
            return x, it
        Ap = matvec(p)
        alpha = rs / (p @ Ap)
        x += alpha * p
        r -= alpha * Ap
        rs_new = r @ r
        p = r + (rs_new / rs) * p
        rs = rs_new
    return x, max_iter

def laplacian_matvec(v):
    """The tridiagonal matrix with 2 on the diagonal and -1 beside it, applied in O(n)."""
    out = 2.0 * v
    out[1:] -= v[:-1]
    out[:-1] -= v[1:]
    return out

n_cg = 200
b_cg = np.ones(n_cg)
x_cg, cg_iters = conjugate_gradient(laplacian_matvec, b_cg)
T_dense = 2 * np.eye(n_cg) - np.eye(n_cg, k=1) - np.eye(n_cg, k=-1)
assert np.allclose(x_cg, np.linalg.solve(T_dense, b_cg), atol=1e-6)
assert cg_iters <= n_cg                                   # at most n steps, with the matrix never stored
```

### Which method for which problem

Costs are leading terms for an $n \times n$ system, or an $m \times n$ least-squares problem with $m \ge n$.

| Problem | Method | Cost | Notes |
|---|---|---|---|
| Square system, general $A$ | LU with partial pivoting | $\tfrac23 n^3$, then $n^2$ per solve | `np.linalg.solve` |
| Symmetric positive definite system | Cholesky | $\tfrac13 n^3$, then $n^2$ per solve | Fails cleanly if not positive definite |
| Least squares, well-conditioned | Normal equations with Cholesky | $mn^2 + \tfrac13 n^3$ | Squares the condition number |
| Least squares, general | Householder QR | $2mn^2 - \tfrac23 n^3$ | The safe default |
| Rank-deficient or nearly so | SVD | $O(mn^2)$, largest constant | `np.linalg.lstsq`, `pinv` |
| Top few eigenvectors, large $A$ | Power iteration, Lanczos | one product per step | Rate set by the eigenvalue gap |
| Large sparse positive definite system | Conjugate gradient | one product per step | Steps grow like $\sqrt{\kappa}$ |

## Where linear algebra shows up in ML

| ML concept | The linear algebra underneath |
|---|---|
| A dense layer | $W\mathbf{x} + \mathbf{b}$: a linear map plus a shift, followed by a nonlinearity |
| Embedding similarity, retrieval | cosine similarity or dot product |
| Attention scores | dot products between query and key vectors |
| Linear regression | least squares and the normal equations |
| PCA, latent factors | eigenvectors of the covariance matrix, truncated SVD |
| LoRA | a weight update constrained to low rank: $\Delta W = BA$ |
| L1 and L2 regularization | vector norms |
| Conditioning of training | eigenvalues of the Hessian |
| Exploding and vanishing gradients | repeated multiplication by matrices with large or small singular values |

Without a nonlinearity between them, stacked linear layers collapse into one, because $W_2(W_1\mathbf{x}) = (W_2W_1)\mathbf{x}$ is a single matrix. That is the linear-algebra reason activation functions exist.

Broadcasting and `einsum`, the array tools for writing these operations, are in [NumPy and PyTorch fundamentals](../deep-learning/numpy-and-pytorch#broadcasting).

## Common traps

- **Assuming $AB = BA$.** Matrix multiplication is not commutative. $(AB)^{\top} = B^{\top}A^{\top}$ and $(AB)^{-1} = B^{-1}A^{-1}$ both reverse the order.
- **Confusing `*` with `@` in NumPy.** `A * B` multiplies element by element. `A @ B` is matrix multiplication.
- **Ignoring shapes.** Write the shapes next to every product: $(m \times n)(n \times p)$. A shape `(n,)` array is neither a row nor a column, and broadcasting can silently produce an $n \times n$ result from what you meant as a dot product.
- **Thinking every matrix has an inverse.** Only square, full-rank matrices do. And even then, solve the system instead of inverting.
- **Thinking eigenvectors are unique.** Any non-zero multiple is also an eigenvector, so the sign and scale are arbitrary. Different libraries can return $\mathbf{v}$ or $-\mathbf{v}$. Compare directions, not raw entries.
- **Expecting every matrix to have real eigenvectors.** Rotations do not. Symmetric matrices always do.
- **Mixing up eigenvalues and singular values.** They coincide only for symmetric PSD matrices. Singular values are always real and non-negative and exist for every matrix.
- **Running PCA without centering,** or without scaling features that have very different units.
- **Reading "orthogonal" as "independent" in the statistical sense.** Uncorrelated principal components are not necessarily statistically independent.
- **Assuming dot product and cosine similarity rank things the same way.** They agree only when the vectors are normalized. With unnormalized embeddings, the dot product favors long vectors.
- **Calling `inv` to solve a system, or forming $X^{\top}X$ for a badly conditioned fit.** The first costs three times as much and leaves a larger residual than `solve`. The second squares the condition number and can throw away half of the available digits. Factor and solve, and use QR or `lstsq` for least squares.
- **Judging a solve by its residual, or near-singularity by the determinant.** A tiny residual only says the algorithm was stable. The error in $\mathbf{x}$ can still be $\kappa$ times larger. And the determinant measures volume, not conditioning: $0.1 \cdot I$ in 100 dimensions has determinant $10^{-100}$ and a perfect condition number of 1. Look at the condition number.

## Explain it simply

Linear algebra is the math of arrows and of machines that move arrows.

A **vector** is an arrow: it has a direction and a length. It can also be read as a list of numbers describing something, the way "3 blocks east, 4 blocks north" describes a walk. The **dot product** asks how much two arrows agree. If they point the same way it is large, if they are at right angles it is zero, and if they oppose each other it is negative. That is how a search engine decides that two pieces of text are about the same thing: it turns each into an arrow and checks whether they point the same way.

A **matrix** is a machine that takes in arrows and gives back arrows, and it is only allowed to stretch, turn, flip, lean or flatten space, always keeping straight lines straight. Multiplying two matrices means running one machine after the other.

**An analogy for eigenvectors.** Spin a globe. Every point on its surface moves, except the points on the axis running through the poles. That axis is the one direction the spinning does not change. Most machines have a few such special directions, where the arrow you put in comes out pointing along the same line, only longer or shorter. Those directions are the eigenvectors, and "how much longer or shorter" is the eigenvalue. Once you know them you understand the machine, because along those directions it just multiplies by a number.

**The SVD** says every such machine, no matter how complicated, is secretly three simple steps: turn, stretch along the axes, turn again. **PCA** uses that to find the best angle from which to look at data. If you had to photograph a flying frisbee with one snapshot, you would shoot it face-on, where it looks like a full circle, and not edge-on, where it looks like a line. PCA finds the face-on view: the directions along which the data are most spread out, so that a flat picture keeps as much of the shape as possible.

## Practice questions

1. Compute the dot product, the cosine similarity and the angle between $(1, 0)$ and $(1, 1)$.
2. Compute $\begin{bmatrix} 1 & 2 \\ 0 & 1 \end{bmatrix} \begin{bmatrix} 3 \\ 4 \end{bmatrix}$ two ways: as dot products with rows, and as a combination of columns.
3. $A$ is $3 \times 4$ and $B$ is $4 \times 2$. What is the shape of $AB$? Is $BA$ defined? What is the largest possible rank of $AB$?
4. Find the eigenvalues and eigenvectors of $\begin{bmatrix} 4 & 1 \\ 2 & 3 \end{bmatrix}$.
5. A $5 \times 5$ matrix has rank 3. What is the dimension of its null space? Is it invertible? What can you say about its determinant, its eigenvalues and its singular values?
6. Why does a stack of linear layers with no activation function have no more expressive power than one linear layer?
7. Explain geometrically what an eigenvector is. Then explain why a 90° rotation in the plane has no real eigenvectors.
8. A matrix has singular values 10, 5, 0.1 and 0.01. What does that suggest about approximating it, and what is its condition number?
9. Describe the steps of PCA. Why must the data be centered first?
10. Why is cosine similarity often preferred over Euclidean distance for comparing text embeddings? When do the two give the same ranking?
11. You must solve $A\mathbf{x} = \mathbf{b}_k$ for 1,000 different right-hand sides with the same $2000 \times 2000$ matrix. A colleague suggests computing $A^{-1}$ once and multiplying. What do you do instead, and roughly how do the costs compare?
12. A least-squares design matrix has condition number $10^6$. Working in double precision, about how many correct digits should you expect from the normal equations, and how many from QR? Why the difference?
13. A symmetric matrix has eigenvalues 10, 9 and 1. About how many power-iteration steps reduce the error in the eigenvector's direction by a factor of $10^6$? What if the eigenvalues were 10, 1 and 1?

::: details Answers
1. Dot product: $1 \cdot 1 + 0 \cdot 1 = 1$. Norms: $1$ and $\sqrt{2}$. Cosine similarity: $1/\sqrt{2} \approx 0.707$. Angle: 45°.
2. Rows: $(1 \cdot 3 + 2 \cdot 4, \; 0 \cdot 3 + 1 \cdot 4) = (11, 4)$. Columns: $3 \, (1, 0) + 4 \, (2, 1) = (3 + 8, \; 0 + 4) = (11, 4)$.
3. $AB$ is $3 \times 2$. $BA$ is not defined, because the inner dimensions ($2$ and $3$) do not match. The rank of a product is at most the smallest rank involved, and $B$ has at most rank 2, so $\operatorname{rank}(AB) \le 2$.
4. Characteristic equation: $(4 - \lambda)(3 - \lambda) - 2 = \lambda^2 - 7\lambda + 10 = (\lambda - 5)(\lambda - 2) = 0$, so $\lambda = 5$ and $\lambda = 2$. For $\lambda = 5$: $-v_1 + v_2 = 0$, eigenvector $(1, 1)$. For $\lambda = 2$: $2v_1 + v_2 = 0$, eigenvector $(1, -2)$. Check: trace $7 = 5 + 2$ and determinant $10 = 5 \cdot 2$.
5. By rank-nullity the null space has dimension $5 - 3 = 2$. It is not invertible, its determinant is 0, zero is an eigenvalue, and exactly three of its five singular values are non-zero.
6. The composition of linear maps is linear: $W_2(W_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2 = (W_2W_1)\mathbf{x} + (W_2\mathbf{b}_1 + \mathbf{b}_2)$, which is a single layer with weight $W_2W_1$. Nonlinear activations between layers are what prevent the collapse.
7. An eigenvector is a direction that the matrix does not turn: vectors along it are only scaled (by the eigenvalue). A 90° rotation turns every non-zero vector by a quarter turn, so no vector stays on its own line. Algebraically, the characteristic equation is $\lambda^2 + 1 = 0$, whose roots $\pm i$ are not real.
8. Two directions carry almost all of the matrix's action, so a rank-2 approximation would be very accurate (the error is governed by the dropped values 0.1 and 0.01). The condition number is $10 / 0.01 = 1000$: the matrix is close to singular, and solving systems with it can amplify errors by up to that factor.
9. Center each feature (and usually standardize), compute the covariance matrix, find its eigenvectors and eigenvalues (or take the SVD of the centered data), sort by eigenvalue, keep the top $k$ eigenvectors, and project the data onto them. Centering matters because variance is measured around the mean. Without it, the first component tends to point from the origin toward the data's mean, describing where the data are and not how they vary.
10. Cosine similarity compares direction only and ignores length, and embedding length often reflects things like document length or word frequency and not meaning. For unit-length vectors the two agree, because $\lVert \mathbf{a} - \mathbf{b} \rVert^2 = 2 - 2\,\mathbf{a} \cdot \mathbf{b}$: a smaller distance is exactly a larger cosine.
11. Factor once with LU ($PA = LU$, about $\tfrac23 n^3 \approx 5 \times 10^9$ operations) and reuse the factors: each right-hand side then needs two triangular solves, about $2n^2 = 8 \times 10^6$ operations in total, so all 1,000 cost about as much again as the factorization. Computing the inverse costs about $2n^3$, three times the factorization, and each multiplication by it costs the same order as the triangular solves, so nothing is gained afterward. The factor-and-solve answers also have smaller residuals.
12. Double precision carries about 16 digits and a solve loses about $\log_{10}\kappa$ of them. The normal equations work with $A^{\top}A$, whose condition number is $\kappa^2 = 10^{12}$, leaving about 4 digits. QR works with $A$ directly, losing 6 and leaving about 10. Forming $A^{\top}A$ squares every singular value, and the damage is done before any solver runs.
13. The direction error shrinks by $\lvert\lambda_2/\lambda_1\rvert = 0.9$ per step, so $0.9^k = 10^{-6}$ gives $k = 6\ln 10 / \ln(1/0.9) \approx 131$ steps. With eigenvalues 10, 1, 1 the ratio is 0.1 and 6 steps are enough. Convergence depends on the gap between the top two eigenvalue magnitudes, not on the size of the matrix.
:::

```python
def test_practice_answers():
    p, q = np.array([1.0, 0.0]), np.array([1.0, 1.0])
    cos_pq = p @ q / (np.linalg.norm(p) * np.linalg.norm(q))
    assert np.isclose(cos_pq, 1 / np.sqrt(2)) and np.isclose(np.degrees(np.arccos(cos_pq)), 45.0)

    assert (np.array([[1, 2], [0, 1]]) @ np.array([3, 4]) == np.array([11, 4])).all()

    rng = np.random.default_rng(0)
    product = rng.normal(size=(3, 4)) @ rng.normal(size=(4, 2))
    assert product.shape == (3, 2) and np.linalg.matrix_rank(product) <= 2

    vals, vecs = np.linalg.eig(np.array([[4.0, 1.0], [2.0, 3.0]]))
    assert np.allclose(sorted(vals), [2.0, 5.0])
    top = vecs[:, np.argmax(vals)]
    assert np.isclose(top[0], top[1])                                 # direction (1, 1)
    low = vecs[:, np.argmin(vals)]
    assert np.isclose(low[1], -2 * low[0])                            # direction (1, -2)

    W1, W2 = rng.normal(size=(5, 3)), rng.normal(size=(2, 5))
    x_in = rng.normal(size=3)
    assert np.allclose(W2 @ (W1 @ x_in), (W2 @ W1) @ x_in)            # two linear layers = one

    u1, u2 = rng.normal(size=8), rng.normal(size=8)
    u1, u2 = u1 / np.linalg.norm(u1), u2 / np.linalg.norm(u2)
    assert np.isclose(np.linalg.norm(u1 - u2) ** 2, 2 - 2 * (u1 @ u2))
```

```python
def test_numerical_practice_answers():
    n = 2000
    factor_cost, inverse_cost, solves_cost = 2 * n ** 3 / 3, 2 * n ** 3, 1000 * 2 * n ** 2
    assert np.isclose(inverse_cost / factor_cost, 3.0) and 1.0 < solves_cost / factor_cost < 2.0

    assert 16 - 2 * 6 == 4 and 16 - 6 == 10                           # digits left: normal equations, QR

    assert int(np.ceil(np.log(1e-6) / np.log(0.9))) == 132            # about 131 steps
    assert int(np.ceil(np.log(1e-6) / np.log(0.1))) == 6
    assert np.isclose(np.linalg.det(0.1 * np.eye(100)), 1e-100) and np.isclose(np.linalg.cond(0.1 * np.eye(100)), 1.0)
```

## Further reading

- [MIT OpenCourseWare 18.06, Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) (Gilbert Strang, CC BY-NC-SA): the classic lecture series. The lectures on the four subspaces, eigenvalues and the SVD map directly onto this chapter.
- [MIT OpenCourseWare 18.065, Matrix Methods in Data Analysis, Signal Processing, and Machine Learning](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/) (Gilbert Strang): SVD, PCA and least squares with an ML focus.
- [3Blue1Brown, *Essence of Linear Algebra*](https://www.3blue1brown.com/topics/linear-algebra): short animated videos that build the geometric picture used here.
- [Deisenroth, Faisal and Ong, *Mathematics for Machine Learning*](https://mml-book.github.io/) (free PDF from the authors): chapters 2 to 4 on linear algebra, analytic geometry and matrix decompositions, and chapter 10 on PCA.
- [Jim Hefferon, *Linear Algebra*](https://hefferon.net/linearalgebra/) (free, GFDL / CC BY-SA): a full open textbook with worked exercises.
- [NumPy documentation: `numpy.linalg`](https://numpy.org/doc/stable/reference/routines.linalg.html).
- Nicholas J. Higham, [What Is a Condition Number?](https://nhigham.com/2020/03/19/what-is-a-condition-number/), [What Is Backward Error?](https://nhigham.com/2020/03/25/what-is-backward-error/) and [What is Numerical Stability?](https://nhigham.com/2020/08/04/what-is-numerical-stability/) (blog, 2020): short, precise notes by a leading numerical analyst on the three ideas behind "forward error is at most condition number times backward error".
- John D. Cook, [Don't invert that matrix](https://www.johndcook.com/blog/2010/01/19/dont-invert-that-matrix/) (blog, 2010): the practical case for factor-and-solve, including the sparse example.
- Alex Druinsky and Sivan Toledo, [How Accurate is inv(A)*b?](https://arxiv.org/abs/1201.6035) (arXiv, 2012): a careful correction to the folklore. Under reasonable assumptions, the error in $\mathbf{x}$ from a well-computed inverse matches that of a backward stable solver, so the case against inverting rests on cost, structure and the residual.
- Jonathan Richard Shewchuk, [An Introduction to the Conjugate Gradient Method Without the Agonizing Pain](https://www.cs.cmu.edu/~quake-papers/painless-conjugate-gradient.pdf) (Carnegie Mellon University, 1994): the standard free introduction to conjugate gradient, built up from steepest descent with pictures.
