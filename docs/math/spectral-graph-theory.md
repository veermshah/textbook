---
title: "Spectral graph theory"
description: "Graph Laplacians, the Fiedler vector, cuts and Cheeger's inequality, spectral clustering, random walks and graph convolutions, with NumPy checks."
---

# Spectral graph theory

**Spectral graph theory** studies a graph by writing it as a matrix and reading the graph's structure off that matrix's eigenvalues and eigenvectors. Whether the graph is connected, where its bottleneck is, how its nodes cluster and how fast a random walk spreads over it can all be read from a handful of numbers.

## Where this fits

A graph is combinatorial: nodes and edges, explored by walking, as in [Graph traversal](../dsa/graph-traversal). A matrix is algebraic: it stretches vectors along its eigenvectors, as in [Linear algebra for ML](./linear-algebra). This chapter joins the two. Everything rests on one fact from that chapter, the spectral theorem for [symmetric matrices](./linear-algebra#symmetric-matrices-are-the-nice-case): real eigenvalues and an orthonormal set of eigenvectors. Read that section first if eigenvectors feel shaky.

The payoff is a set of tools that traversal alone does not give:

- Splitting a graph into balanced pieces is NP-hard as a discrete problem, but its continuous relaxation is an eigenvector problem. The derivation is a small exercise in [constrained optimization](./constrained-optimization).
- Spectral clustering separates shapes that [k-means](../ml/clustering#k-means) cannot.
- A random walk on a graph is a [Markov chain](./bayesian-inference#markov-chains), and its speed of convergence is an eigenvalue.
- The graph convolution layer used in graph neural networks is a smoothing step whose behavior, including its main failure, is clearest in the eigenvector basis.

The chapter covers undirected graphs with non-negative edge weights. Directed graphs lose the symmetry that makes all of this clean.

## From a graph to a matrix

Take a graph with $n$ nodes and $m$ edges. Three matrices describe it.

The **adjacency matrix** is the $n \times n$ matrix $A$ with $A_{ij} = 1$ when nodes $i$ and $j$ share an edge and $0$ otherwise. This is one of the standard ways of [representing a graph](../dsa/graph-traversal#representing-a-graph) in code. For an undirected graph it is symmetric. For a weighted graph, $A_{ij} = w_{ij}$, the weight of the edge.

The **degree matrix** is the diagonal matrix $D$ whose entry $D_{ii} = d_i = \sum_j A_{ij}$ is the degree of node $i$ (or the total weight of its edges).

The **graph Laplacian** is the matrix $L = D - A$. It has the degrees on the diagonal and $-1$ (or $-w_{ij}$) wherever there is an edge.

<figure>
<svg viewBox="0 0 340 170" width="340" role="img" aria-label="A four node graph: nodes 0, 1 and 2 form a triangle and node 3 hangs off node 2. Beside it is its Laplacian matrix with rows 2 -1 -1 0, -1 2 -1 0, -1 -1 3 -1 and 0 0 -1 1.">
<g fill="none" stroke="currentColor" stroke-width="1.6">
<path d="M30 48 L30 112 M41 43 L84 73 M41 117 L84 87 M108 80 L137 80"/>
<circle cx="30" cy="35" r="13"/>
<circle cx="30" cy="125" r="13"/>
<circle cx="95" cy="80" r="13"/>
<circle cx="150" cy="80" r="13"/>
<path d="M214 28 L208 28 L208 128 L214 128 M327 28 L333 28 L333 128 L327 128" stroke-width="1.2"/>
</g>
<g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="14" text-anchor="middle">
<text x="30" y="40">0</text>
<text x="30" y="130">1</text>
<text x="95" y="85">2</text>
<text x="150" y="85">3</text>
<text x="188" y="85">L =</text>
</g>
<g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="14" text-anchor="end">
<text x="238" y="50">2</text><text x="266" y="50">-1</text><text x="294" y="50">-1</text><text x="322" y="50">0</text>
<text x="238" y="75">-1</text><text x="266" y="75">2</text><text x="294" y="75">-1</text><text x="322" y="75">0</text>
<text x="238" y="100">-1</text><text x="266" y="100">-1</text><text x="294" y="100">3</text><text x="322" y="100">-1</text>
<text x="238" y="125">0</text><text x="266" y="125">0</text><text x="294" y="125">-1</text><text x="322" y="125">1</text>
</g>
<text x="170" y="160" fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">degrees on the diagonal, -1 for each edge</text>
</svg>
<figcaption>The running example: a triangle with a tail. Every row of the Laplacian sums to zero.</figcaption>
</figure>

The Laplacian looks like an arbitrary bookkeeping choice. The next section shows why it is the right one: as a function on vectors, it measures how much a labeling of the nodes changes across edges.

```python
import itertools
import numpy as np

def adjacency(n, edges):
    A = np.zeros((n, n))
    for i, j in edges:
        A[i, j] = A[j, i] = 1.0
    return A

def laplacian(A):
    return np.diag(A.sum(axis=1)) - A

paw_edges = [(0, 1), (0, 2), (1, 2), (2, 3)]
A_paw = adjacency(4, paw_edges)
L_paw = laplacian(A_paw)
assert (L_paw == np.array([[2, -1, -1, 0], [-1, 2, -1, 0], [-1, -1, 3, -1], [0, 0, -1, 1]])).all()
assert np.allclose(L_paw.sum(axis=1), 0)            # every row sums to zero
assert np.trace(L_paw) == 2 * len(paw_edges)        # sum of degrees = 2m
```

### The incidence matrix

There is a fourth matrix that explains the other three. Give each edge an arbitrary direction. The **incidence matrix** is the $m \times n$ matrix $B$ with one row per edge: the row for edge $(i, j)$ has $+1$ in column $i$, $-1$ in column $j$ and zeros elsewhere. Multiplying a vector $\mathbf{x}$ of node values by $B$ gives one number per edge, the difference $x_i - x_j$ across it. So $B$ is a discrete derivative.

Then $L = B^{\top}B$. Check an entry: the diagonal entry $(B^{\top}B)_{ii}$ counts the edges touching $i$, and an off-diagonal entry gets $(+1)(-1) = -1$ from the single edge joining $i$ and $j$, if there is one. The arbitrary directions cancel. With edge weights collected in a diagonal matrix $W$, the same identity reads $L = B^{\top}WB$.

```python
def incidence(n, edges):
    B = np.zeros((len(edges), n))
    for e, (i, j) in enumerate(edges):
        B[e, i], B[e, j] = 1.0, -1.0
    return B

B_paw = incidence(4, paw_edges)
assert np.allclose(B_paw.T @ B_paw, L_paw)
flipped = incidence(4, [(j, i) for i, j in paw_edges])      # reverse every edge direction
assert np.allclose(flipped.T @ flipped, L_paw)               # the orientation does not matter
```

## The quadratic form: measuring smoothness

Put a number $x_i$ on every node. Call the vector $\mathbf{x}$ a labeling, or a **graph signal**. Because $L = B^{\top}B$,

$$
\mathbf{x}^{\top}L\mathbf{x} = (B\mathbf{x})^{\top}(B\mathbf{x}) = \lVert B\mathbf{x} \rVert^2 = \sum_{(i,j) \in E} (x_i - x_j)^2 .
$$

With weights, each term is multiplied by $w_{ij}$. This identity is the center of the subject. The number $\mathbf{x}^{\top}L\mathbf{x}$ adds up the squared change of the labeling across every edge. It is small when neighbors have similar values, which is what "smooth on the graph" means, and large when neighbors disagree.

**By hand on the 4-node graph.** The edges are $(0,1)$, $(0,2)$, $(1,2)$ and $(2,3)$.

| Labeling $\mathbf{x}$ | Squared differences per edge | $\mathbf{x}^{\top}L\mathbf{x}$ |
| --- | --- | --- |
| $(1, 1, 1, 1)$ | $0 + 0 + 0 + 0$ | 0 |
| $(1, 1, 0, -1)$ | $0 + 1 + 1 + 1$ | 3 |
| $(1, 1, 1, -1)$ | $0 + 0 + 0 + 4$ | 4 |
| $(1, -1, 1, -1)$ | $4 + 0 + 4 + 4$ | 12 |

Check the second row the long way: $L\mathbf{x} = (2 - 1 - 0, \; -1 + 2 - 0, \; -1 - 1 + 0 + 1, \; 0 + 1) = (1, 1, -1, -1)$, and $\mathbf{x} \cdot L\mathbf{x} = 1 + 1 + 0 + 1 = 3$. The third row is a labeling by $\pm 1$ that separates node 3 from the triangle, and its value is $4$ times the number of edges cut. That observation becomes the link to graph partitioning below.

Three facts follow at once from the sum of squares.

1. **$L$ is positive semidefinite.** A sum of squares cannot be negative, so $\mathbf{x}^{\top}L\mathbf{x} \ge 0$ for every $\mathbf{x}$. All eigenvalues are therefore real and non-negative. Order them $0 \le \lambda_1 \le \lambda_2 \le \dots \le \lambda_n$.
2. **The all-ones vector has eigenvalue 0.** A constant labeling has no differences. Directly: each row of $L$ sums to zero, so $L\mathbf{1} = \mathbf{0} = 0 \cdot \mathbf{1}$. So $\lambda_1 = 0$ always.
3. **Eigenvalues are smoothness scores.** For a unit eigenvector $\mathbf{v}$ with eigenvalue $\lambda$, $\mathbf{v}^{\top}L\mathbf{v} = \lambda$. Eigenvectors with small eigenvalues vary slowly across edges. Those with large eigenvalues flip sign between neighbors.

For this graph the full spectrum can be found by hand. Besides $\mathbf{1}$, try $(-1, -1, 0, 2)$: $L$ sends it to $(-2 + 1, \; 1 - 2, \; 1 + 1 - 2, \; 2) = (-1, -1, 0, 2)$, so $\lambda = 1$. The vector $(1, -1, 0, 0)$ goes to $(3, -3, 0, 0)$, so $\lambda = 3$. And $(-1, -1, 3, -1)$ goes to $(-4, -4, 12, -4)$, so $\lambda = 4$. The eigenvalues $0, 1, 3, 4$ sum to $8$, the trace.

```python
def quadratic_form(A, x):
    n = len(A)
    return sum(A[i, j] * (x[i] - x[j]) ** 2 for i in range(n) for j in range(i + 1, n))

for x, expected in [((1, 1, 1, 1), 0), ((1, 1, 0, -1), 3), ((1, 1, 1, -1), 4), ((1, -1, 1, -1), 12)]:
    x = np.array(x, dtype=float)
    assert np.isclose(x @ L_paw @ x, expected) and np.isclose(quadratic_form(A_paw, x), expected)

paw_vals, paw_vecs = np.linalg.eigh(L_paw)         # eigh: symmetric input, ascending eigenvalues
assert np.allclose(paw_vals, [0, 1, 3, 4])
assert np.allclose(np.abs(paw_vecs[:, 0]), 0.5)    # the constant vector, normalized
for vec, lam in [((-1, -1, 0, 2), 1), ((1, -1, 0, 0), 3), ((-1, -1, 3, -1), 4)]:
    assert np.allclose(L_paw @ np.array(vec), lam * np.array(vec))
```

### The normalized Laplacians

In $\mathbf{x}^{\top}L\mathbf{x}$ a node with a thousand edges contributes a thousand terms and a node with one edge contributes one. When degrees vary a lot, the high-degree nodes dominate the spectrum. Two rescaled versions fix this.

The **symmetric normalized Laplacian** is $L_{\text{sym}} = D^{-1/2} L D^{-1/2} = I - D^{-1/2} A D^{-1/2}$. Its quadratic form is $\sum_{(i,j)} w_{ij}\left(x_i/\sqrt{d_i} - x_j/\sqrt{d_j}\right)^2$, so it is also positive semidefinite. Its eigenvalue 0 belongs to the vector $D^{1/2}\mathbf{1}$, with entries $\sqrt{d_i}$, not to the constant vector.

The **random-walk Laplacian** is $L_{\text{rw}} = D^{-1}L = I - D^{-1}A$. The matrix $D^{-1}A$ is the transition matrix of a random walk on the graph, which is where the name comes from. $L_{\text{rw}}$ is not symmetric, but it is similar to $L_{\text{sym}}$: $L_{\text{rw}} = D^{-1/2} L_{\text{sym}} D^{1/2}$. So the two have the same eigenvalues, and if $\mathbf{u}$ is an eigenvector of $L_{\text{sym}}$ then $D^{-1/2}\mathbf{u}$ is an eigenvector of $L_{\text{rw}}$. Its eigenvalue 0 does belong to the constant vector.

The eigenvalues of both lie in $[0, 2]$. Both need every degree to be positive, so isolated nodes must be removed or given a self-loop.

| Matrix | Use it when |
| --- | --- |
| $L = D - A$ | Degrees are similar, or the problem is physical (resistance, heat flow), or you want balance by node count. |
| $L_{\text{sym}}$ | You need a symmetric matrix for `eigh` or a proof, and degrees vary. Cheeger's inequality and graph convolutions use it. |
| $L_{\text{rw}}$ | You care about the random walk, or want eigenvectors that are constant on clusters. Compute it through $L_{\text{sym}}$. |

On a regular graph, where every node has degree $d$, all three agree up to the factor $d$ and the choice does not matter.

```python
def sym_laplacian(A):
    s = 1.0 / np.sqrt(A.sum(axis=1))
    return np.eye(len(A)) - s[:, None] * A * s[None, :]

Ls_paw = sym_laplacian(A_paw)
d_paw = A_paw.sum(axis=1)
Lrw_paw = np.eye(4) - A_paw / d_paw[:, None]
sym_vals, sym_vecs = np.linalg.eigh(Ls_paw)
assert np.isclose(sym_vals[0], 0) and sym_vals[-1] <= 2
assert np.allclose(Ls_paw @ np.sqrt(d_paw), 0)                        # null vector is sqrt(degree)
assert np.allclose(np.sort(np.linalg.eigvals(Lrw_paw).real), sym_vals)  # same eigenvalues
u = sym_vecs[:, 1] / np.sqrt(d_paw)                                   # D^{-1/2} u
assert np.allclose(Lrw_paw @ u, sym_vals[1] * u)                      # is an eigenvector of L_rw
```

## Connectivity

### Zero eigenvalues count components

**Claim.** The multiplicity of the eigenvalue 0 of $L$ equals the number of [connected components](../dsa/graph-traversal#connected-components) of the graph.

**Proof.** Since $L$ is symmetric and positive semidefinite, $L\mathbf{x} = \mathbf{0}$ exactly when $\mathbf{x}^{\top}L\mathbf{x} = 0$. (One direction is immediate. For the other, $\mathbf{x}^{\top}L\mathbf{x} = \lVert B\mathbf{x} \rVert^2 = 0$ forces $B\mathbf{x} = \mathbf{0}$, hence $L\mathbf{x} = B^{\top}B\mathbf{x} = \mathbf{0}$.) And $\sum_{(i,j)} (x_i - x_j)^2 = 0$ exactly when $x_i = x_j$ across every edge. Following edges, $\mathbf{x}$ must then be constant on each connected component, and it is free to take a different constant on each. So the null space of $L$ is the set of vectors that are constant on components. If there are $c$ components, the indicator vectors of the components (1 on the component, 0 elsewhere) form a basis for it, so its dimension is $c$. For a symmetric matrix the dimension of the null space is the multiplicity of the eigenvalue 0.

In particular, a graph is connected exactly when $\lambda_2 > 0$.

```python
def count_components(A):
    """Depth-first search, for comparison."""
    n, seen, count = len(A), set(), 0
    for s in range(n):
        if s in seen:
            continue
        count += 1
        stack = [s]
        seen.add(s)
        while stack:
            u = stack.pop()
            for v in np.nonzero(A[u])[0]:
                if v not in seen:
                    seen.add(int(v))
                    stack.append(int(v))
    return count

def zero_eigenvalues(A, tol=1e-9):
    return int((np.linalg.eigvalsh(laplacian(A)) < tol).sum())

def test_zero_eigenvalues_count_components():
    rng = np.random.default_rng(0)
    for _ in range(30):
        n = int(rng.integers(2, 12))
        upper = np.triu(rng.random((n, n)) < 0.2, 1)
        A = (upper | upper.T).astype(float)
        assert zero_eigenvalues(A) == count_components(A)
```

The tolerance matters. Floating-point eigenvalues that should be 0 come back as numbers like $10^{-16}$, sometimes negative.

### The algebraic connectivity

The second-smallest eigenvalue $\lambda_2$ of $L$ is called the **algebraic connectivity** of the graph. It is zero for a disconnected graph, and for a connected one it measures how far the graph is from falling apart. The reason is the smoothness reading: $\lambda_2$ is the smallest value of $\mathbf{x}^{\top}L\mathbf{x}$ over unit vectors perpendicular to $\mathbf{1}$ (shown in the next section). A vector perpendicular to $\mathbf{1}$ must take both positive and negative values, so it has to change somewhere. If the graph has a bottleneck, the labeling can be nearly constant on each side and do all of its changing across a few edges, which makes $\lambda_2$ small. If every way of splitting the nodes crosses many edges, no labeling is cheap and $\lambda_2$ is large.

Four graphs on 10 nodes show the range. The **barbell graph** used here is two complete graphs on 5 nodes joined by one edge.

| Graph on 10 nodes | Edges | $\lambda_2$ |
| --- | --- | --- |
| Path | 9 | 0.098 |
| Barbell (two $K_5$ and a bridge) | 21 | 0.298 |
| Cycle | 10 | 0.382 |
| Complete graph $K_{10}$ | 45 | 10 |

The barbell has more than twice the edges of the cycle and a smaller $\lambda_2$: edge count is not connectivity, and the single bridge is what the eigenvalue sees. The path is a bottleneck everywhere. Its $\lambda_2$ is $2 - 2\cos(\pi/n) \approx \pi^2/n^2$, which shrinks quickly as the path grows. The complete graph has $\lambda_2 = n$, the largest possible.

Adding an edge never lowers $\lambda_2$, because it adds one more non-negative term to the quadratic form of every vector.

```python
def path_graph(n):
    return adjacency(n, [(i, i + 1) for i in range(n - 1)])

def cycle_graph(n):
    return adjacency(n, [(i, (i + 1) % n) for i in range(n)])

def complete_graph(n):
    return np.ones((n, n)) - np.eye(n)

def barbell_graph(m):
    A = np.zeros((2 * m, 2 * m))
    A[:m, :m] = complete_graph(m)
    A[m:, m:] = complete_graph(m)
    A[m - 1, m] = A[m, m - 1] = 1.0
    return A

def lambda2(A):
    return np.linalg.eigvalsh(laplacian(A))[1]

assert np.isclose(lambda2(path_graph(10)), 2 - 2 * np.cos(np.pi / 10))
assert np.isclose(lambda2(complete_graph(10)), 10)
assert np.allclose([lambda2(path_graph(10)), lambda2(barbell_graph(5)), lambda2(cycle_graph(10))],
                   [0.098, 0.298, 0.382], atol=1e-3)
with_chord = cycle_graph(10)
with_chord[0, 5] = with_chord[5, 0] = 1.0
assert lambda2(with_chord) >= lambda2(cycle_graph(10))     # an extra edge cannot hurt
```

## The Fiedler vector and graph partitioning

The eigenvector that belongs to $\lambda_2$ is called the **Fiedler vector**, after Miroslav Fiedler, who studied the algebraic connectivity in the 1970s. This section shows why its signs split the graph at its bottleneck.

### Cutting a graph is a discrete problem

A **cut** is a split of the nodes into a set $S$ and its complement $\bar{S}$. Its size $\operatorname{cut}(S)$ is the number (or total weight) of edges with one end on each side. A good partition cuts few edges.

Minimizing $\operatorname{cut}(S)$ alone is easy: it is the [minimum cut](../dsa/advanced-graphs#maximum-flow-and-minimum-cut) problem. It is also usually useless for clustering, because the cheapest cut tends to slice off a single low-degree node. On the 4-node example the minimum cut isolates node 3. A useful objective must also ask for balance. Two standard choices divide by the size of each side:

$$
\operatorname{RatioCut}(S) = \operatorname{cut}(S)\left(\frac{1}{\lvert S \rvert} + \frac{1}{\lvert \bar{S} \rvert}\right),
\qquad
\operatorname{Ncut}(S) = \operatorname{cut}(S)\left(\frac{1}{\operatorname{vol}(S)} + \frac{1}{\operatorname{vol}(\bar{S})}\right),
$$

where $\operatorname{vol}(S) = \sum_{i \in S} d_i$ is the total degree inside $S$. Ratio cut balances the number of nodes. **Normalized cut** balances the volume, so a side counts as large when it holds many edge endpoints. A tiny side makes one of the fractions blow up, so both objectives punish lopsided splits. With the balance term added, both problems are [NP-hard](../dsa/np-hard): there are $2^{n-1} - 1$ splits and no known shortcut through them.

### The relaxation

The trick is to encode a split as a vector, notice the objective is a quadratic form, and then allow any vector. For a set $S$ with $\lvert S \rvert = s$ and $\lvert \bar{S} \rvert = n - s$, define

$$
x_i = \begin{cases} \sqrt{(n - s)/s} & i \in S \\ -\sqrt{s/(n - s)} & i \notin S. \end{cases}
$$

Three computations:

- **It is perpendicular to $\mathbf{1}$.** $\sum_i x_i = s\sqrt{(n-s)/s} - (n-s)\sqrt{s/(n-s)} = \sqrt{s(n-s)} - \sqrt{s(n-s)} = 0$.
- **Its squared length is $n$.** $\sum_i x_i^2 = s \cdot \frac{n-s}{s} + (n-s) \cdot \frac{s}{n-s} = n$.
- **Its quadratic form counts the cut.** Edges inside one side contribute 0. Each cut edge contributes $\left(\sqrt{(n-s)/s} + \sqrt{s/(n-s)}\right)^2 = \frac{n-s}{s} + \frac{s}{n-s} + 2 = \frac{n^2}{s(n-s)}$. So $\mathbf{x}^{\top}L\mathbf{x} = \operatorname{cut}(S)\,\frac{n^2}{s(n-s)} = n \cdot \operatorname{RatioCut}(S)$.

Dividing the third line by the second,

$$
\operatorname{RatioCut}(S) = \frac{\mathbf{x}^{\top}L\mathbf{x}}{\mathbf{x}^{\top}\mathbf{x}} .
$$

The right side is the [Rayleigh quotient](./linear-algebra#power-iteration-eigenvectors-from-matrix-vector-products) of $L$ at $\mathbf{x}$. So minimizing ratio cut is exactly minimizing the Rayleigh quotient over the vectors of this special two-valued shape. Every such vector is perpendicular to $\mathbf{1}$. The **relaxation** drops the two-valued requirement and keeps only that:

$$
\min_{\mathbf{x}} \; \frac{\mathbf{x}^{\top}L\mathbf{x}}{\mathbf{x}^{\top}\mathbf{x}} \quad \text{subject to} \quad \mathbf{x} \perp \mathbf{1}, \; \mathbf{x} \ne \mathbf{0}.
$$

**The relaxed problem is solved by the Fiedler vector, and its minimum is $\lambda_2$.** Expand $\mathbf{x}$ in the orthonormal eigenvectors of $L$: $\mathbf{x} = \sum_k c_k \mathbf{v}_k$. Then $\mathbf{x}^{\top}L\mathbf{x} = \sum_k \lambda_k c_k^2$ and $\mathbf{x}^{\top}\mathbf{x} = \sum_k c_k^2$, so the Rayleigh quotient is a weighted average of the eigenvalues with weights $c_k^2$. The constraint $\mathbf{x} \perp \mathbf{1}$ says $c_1 = 0$, which removes $\lambda_1 = 0$ from the average. The smallest remaining average is $\lambda_2$, reached by putting all the weight on $\mathbf{v}_2$.

The same result comes out of a [Lagrangian](./constrained-optimization#equality-constraints-and-lagrange-multipliers). Minimize $\mathbf{x}^{\top}L\mathbf{x}$ subject to $\mathbf{x}^{\top}\mathbf{x} = 1$: setting the gradient of $\mathbf{x}^{\top}L\mathbf{x} - \lambda(\mathbf{x}^{\top}\mathbf{x} - 1)$ to zero gives $L\mathbf{x} = \lambda\mathbf{x}$. The stationary points are the eigenvectors, the multiplier is the eigenvalue, and the objective value there is $\lambda$. This is the same argument that makes [PCA](../ml/features-and-dimensionality#dimensionality-reduction-with-pca) an eigenvector problem, with a minimum in place of a maximum.

Because the relaxation searches a larger set, its optimum can only be lower: $\lambda_2 \le \min_S \operatorname{RatioCut}(S)$. The eigenvalue is a lower bound on how good any balanced cut can be.

For normalized cut the same steps with $\sqrt{\operatorname{vol}(\bar{S})/\operatorname{vol}(S)}$ and $-\sqrt{\operatorname{vol}(S)/\operatorname{vol}(\bar{S})}$ give $\operatorname{Ncut}(S) = \mathbf{x}^{\top}L\mathbf{x} / \mathbf{x}^{\top}D\mathbf{x}$ with $\mathbf{x}^{\top}D\mathbf{1} = 0$. Relaxing leads to the generalized eigenproblem $L\mathbf{x} = \lambda D\mathbf{x}$, whose solutions are the eigenvectors of $L_{\text{rw}}$. So the unnormalized Laplacian goes with ratio cut, and the normalized Laplacians go with normalized cut.

### Rounding by sign

The Fiedler vector has real-valued entries and a partition needs a yes or no for each node. The simplest **rounding** is by sign: nodes with a positive entry on one side, the rest on the other. The entries are small in magnitude near the boundary and large deep inside a cluster, so they also rank how firmly each node belongs to its side.

<figure>
<svg viewBox="0 0 340 180" width="340" role="img" aria-label="A barbell graph: two groups of five fully connected nodes joined by one bridge edge. The Fiedler vector is negative on the left group, drawn as circles, and positive on the right group, drawn as squares. A dashed line through the bridge marks the cut.">
<g fill="none" stroke="currentColor" stroke-width="1.1">
<path d="M130 80 L95.5 127.6 L39.5 109.4 L39.5 50.6 L95.5 32.4 Z M130 80 L39.5 109.4 L95.5 32.4 L95.5 127.6 L39.5 50.6 Z"/>
<path d="M210 80 L244.5 32.4 L300.5 50.6 L300.5 109.4 L244.5 127.6 Z M210 80 L300.5 50.6 L244.5 127.6 L244.5 32.4 L300.5 109.4 Z"/>
<path d="M130 80 L210 80" stroke-width="2"/>
<path d="M170 22 L170 140" stroke-dasharray="5 4"/>
</g>
<g fill="currentColor" stroke="none">
<circle cx="130" cy="80" r="6"/><circle cx="95.5" cy="127.6" r="6"/><circle cx="39.5" cy="109.4" r="6"/><circle cx="39.5" cy="50.6" r="6"/><circle cx="95.5" cy="32.4" r="6"/>
<rect x="204.5" y="74.5" width="11" height="11"/><rect x="239" y="26.9" width="11" height="11"/><rect x="295" y="45.1" width="11" height="11"/><rect x="295" y="103.9" width="11" height="11"/><rect x="239" y="122.1" width="11" height="11"/>
</g>
<g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
<text x="170" y="15">cut: 1 edge</text>
<text x="143" y="67">-0.23</text>
<text x="198" y="67">+0.23</text>
<text x="85" y="165">other four: -0.33</text>
<text x="255" y="165">other four: +0.33</text>
</g>
</svg>
<figcaption>The Fiedler vector of the barbell graph. Its sign separates the two cliques, and the two bridge nodes have the smallest magnitude.</figcaption>
</figure>

On graphs small enough to try every split, the bound and the rounding can both be checked.

```python
def cut_size(A, mask):
    return A[mask][:, ~mask].sum()

def all_splits(n):
    for r in range(1, n // 2 + 1):
        for subset in itertools.combinations(range(n), r):
            mask = np.zeros(n, dtype=bool)
            mask[list(subset)] = True
            yield mask

def ratio_cut(A, mask):
    return cut_size(A, mask) * (1 / mask.sum() + 1 / (~mask).sum())

def fiedler_vector(A):
    return np.linalg.eigh(laplacian(A))[1][:, 1]

def test_ratio_cut_is_a_rayleigh_quotient_and_lambda2_bounds_it():
    for A in [A_paw, barbell_graph(5), path_graph(9), cycle_graph(10), complete_graph(6)]:
        n, L = len(A), laplacian(A)
        best = np.inf
        for mask in all_splits(n):
            s = mask.sum()
            x = np.where(mask, np.sqrt((n - s) / s), -np.sqrt(s / (n - s)))
            assert np.isclose(x.sum(), 0) and np.isclose(x @ x, n)
            assert np.isclose(x @ L @ x / (x @ x), ratio_cut(A, mask))
            best = min(best, ratio_cut(A, mask))
        assert lambda2(A) <= best + 1e-9

def test_sign_of_fiedler_vector_finds_the_bridge():
    A = barbell_graph(5)
    side = fiedler_vector(A) > 0
    assert side[:5].all() != side[5:].all() and len(set(side[:5])) == 1 and len(set(side[5:])) == 1
    assert cut_size(A, side) == 1
    best = min(all_splits(10), key=lambda mask: ratio_cut(A, mask))
    assert np.isclose(ratio_cut(A, side), ratio_cut(A, best))     # the sign split is the optimum here
    assert np.allclose(np.sort(np.abs(fiedler_vector(A)))[[0, -1]], [0.234, 0.334], atol=1e-3)
```

The eigenvector's overall sign is arbitrary, so the code checks that the two cliques land on opposite sides, not which side is "positive".

A more realistic test is a random graph with two planted communities: 20 nodes each, an edge inside a community with probability 0.5 and across with probability 0.05.

```python
def planted_partition(sizes, p_in, p_out, rng):
    labels = np.repeat(np.arange(len(sizes)), sizes)
    prob = np.where(labels[:, None] == labels[None, :], p_in, p_out)
    upper = np.triu(rng.random(prob.shape) < prob, 1)
    return (upper | upper.T).astype(float), labels

def agreement(a, b):
    """Fraction of nodes on which two 2-way labelings agree, up to swapping the names."""
    same = (np.asarray(a).astype(int) == np.asarray(b).astype(int)).mean()
    return max(same, 1 - same)

A_comm, comm_labels = planted_partition([20, 20], 0.5, 0.05, np.random.default_rng(0))
assert cut_size(A_comm, comm_labels == 0) == 19           # 19 edges do cross between the communities
assert agreement(fiedler_vector(A_comm) > 0, comm_labels) == 1.0
```

Nineteen edges cross between the communities, and the sign of one eigenvector still recovers all 40 memberships.

Sign rounding is the crudest option. A **sweep cut** sorts the nodes by their Fiedler entry, tries each of the $n - 1$ thresholds, and keeps the best split under the chosen objective. To get more than two parts, either split recursively or use several eigenvectors at once, which is spectral clustering.

### Cheeger's inequality

Rounding could in principle lose a lot: the relaxed optimum might be far below every real cut. **Cheeger's inequality** says it cannot be too far. Define the **conductance** of a split and of a graph as

$$
\phi(S) = \frac{\operatorname{cut}(S)}{\min(\operatorname{vol}(S), \operatorname{vol}(\bar{S}))}, \qquad \phi(G) = \min_S \phi(S).
$$

Conductance is the fraction of the smaller side's edge endpoints that leave it: near 0 means a strong bottleneck, near 1 means none. Let $\nu_2$ be the second-smallest eigenvalue of the normalized Laplacian $L_{\text{sym}}$. Then

$$
\frac{\nu_2}{2} \;\le\; \phi(G) \;\le\; \sqrt{2\nu_2}.
$$

Read the two sides separately.

- **Left side (easy, from the relaxation).** No cut can have conductance below $\nu_2 / 2$. A large second eigenvalue certifies that the graph has no bottleneck at all, without examining a single cut.
- **Right side (hard, constructive).** A cut with conductance at most $\sqrt{2\nu_2}$ exists, and the sweep cut over the normalized eigenvector $D^{-1/2}\mathbf{u}_2$ finds one. A small second eigenvalue guarantees a real bottleneck and hands you a cut that is nearly as good.

The gap between the sides is a square root, so the guarantee is loose when $\nu_2$ is small: with $\nu_2 = 0.01$ the bounds are $0.005$ and $0.14$. Both extremes occur. The proof of the right side is omitted here. It is in the sources under Further reading.

```python
def conductance(A, mask):
    d = A.sum(axis=1)
    return cut_size(A, mask) / min(d[mask].sum(), d[~mask].sum())

def sweep_cut(A):
    d = A.sum(axis=1)
    order = np.argsort(np.linalg.eigh(sym_laplacian(A))[1][:, 1] / np.sqrt(d))
    best = np.inf
    for k in range(1, len(A)):
        mask = np.zeros(len(A), dtype=bool)
        mask[order[:k]] = True
        best = min(best, conductance(A, mask))
    return best

def test_cheeger_inequality_on_small_graphs():
    for A in [A_paw, barbell_graph(5), path_graph(9), cycle_graph(10), complete_graph(6)]:
        nu2 = np.linalg.eigvalsh(sym_laplacian(A))[1]
        phi = min(conductance(A, mask) for mask in all_splits(len(A)))
        assert nu2 / 2 <= phi + 1e-9
        assert phi <= sweep_cut(A) + 1e-9 <= np.sqrt(2 * nu2) + 2e-9
    assert np.isclose(min(conductance(barbell_graph(5), m) for m in all_splits(10)), 1 / 21)
```

For the barbell, the best conductance is $1/21$: one bridge edge over a volume of 21 on each side.

## Spectral clustering

Spectral clustering turns the partitioning idea into a general-purpose clustering algorithm for points in space. The points do not come with a graph, so the first step builds one.

### The algorithm

1. **Build a similarity graph.** Two common choices. The Gaussian graph connects every pair with weight $w_{ij} = \exp(-\lVert \mathbf{x}_i - \mathbf{x}_j \rVert^2 / 2\sigma^2)$, so nearby points are strongly tied and far ones barely. The $k$-nearest-neighbor graph connects each point to its $k$ closest points with weight 1 and then symmetrizes, giving a sparse graph.
2. **Form a Laplacian**, usually a normalized one.
3. **Take the bottom $k$ eigenvectors** (smallest eigenvalues) as the columns of an $n \times k$ matrix. Row $i$ is a new $k$-dimensional coordinate for point $i$, called its **spectral embedding**.
4. **Run k-means on the rows.**

Why this works: if the graph had $k$ disconnected components, the bottom $k$ eigenvalues would all be 0 and the eigenvectors of $L_{\text{rw}}$ would span the component indicators. Every point in the same component would get the same row, so the embedding would consist of $k$ distinct points and any clustering method would finish the job. A real similarity graph is a perturbed version of that ideal: weak edges between clusters move the eigenvalues slightly above 0 and blur the embedded points into $k$ tight blobs. Tight, round, well-separated blobs are exactly the case [k-means](../ml/clustering#k-means) handles.

### Two rings

Two concentric rings defeat k-means on the raw coordinates. k-means assigns each point to the nearest center, so its clusters are separated by a straight line, and no straight line separates an inner ring from an outer one. Spectral clustering never uses straight-line geometry. It only asks which points are connected through chains of near neighbors, and each ring is such a chain.

<figure>
<svg viewBox="0 0 340 165" width="340" role="img" aria-label="Two panels, each showing an inner ring and an outer ring of points. Left, k-means on the coordinates: the points are split into a left half and a right half by a straight line, mixing the rings. Right, spectral clustering: the inner ring is one cluster and the outer ring the other.">
<path d="M85 14 L85 142" fill="none" stroke="currentColor" stroke-width="1" stroke-dasharray="5 4"/>
<g fill="currentColor" stroke="none"><circle cx="81.5" cy="95.7" r="4"/><circle cx="70.0" cy="88.0" r="4"/><circle cx="67.3" cy="74.5" r="4"/><circle cx="75.0" cy="63.0" r="4"/><circle cx="80.7" cy="132.8" r="4"/><circle cx="64.0" cy="128.8" r="4"/><circle cx="49.3" cy="119.8" r="4"/><circle cx="38.1" cy="106.7" r="4"/><circle cx="31.5" cy="90.8" r="4"/><circle cx="30.2" cy="73.7" r="4"/><circle cx="34.2" cy="57.0" r="4"/><circle cx="43.2" cy="42.3" r="4"/><circle cx="56.3" cy="31.1" r="4"/><circle cx="72.2" cy="24.5" r="4"/></g>
<g fill="none" stroke="currentColor" stroke-width="1.4"><circle cx="102.7" cy="81.5" r="3.5"/><circle cx="95.0" cy="93.0" r="3.5"/><circle cx="88.5" cy="60.3" r="3.5"/><circle cx="100.0" cy="68.0" r="3.5"/><circle cx="139.8" cy="82.3" r="3.5"/><circle cx="135.8" cy="99.0" r="3.5"/><circle cx="126.8" cy="113.7" r="3.5"/><circle cx="113.7" cy="124.9" r="3.5"/><circle cx="97.8" cy="131.5" r="3.5"/><circle cx="89.3" cy="23.2" r="3.5"/><circle cx="106.0" cy="27.2" r="3.5"/><circle cx="120.7" cy="36.2" r="3.5"/><circle cx="131.9" cy="49.3" r="3.5"/><circle cx="138.5" cy="65.2" r="3.5"/></g>
<g fill="currentColor" stroke="none"><circle cx="272.7" cy="81.5" r="4"/><circle cx="265.0" cy="93.0" r="4"/><circle cx="251.5" cy="95.7" r="4"/><circle cx="240.0" cy="88.0" r="4"/><circle cx="237.3" cy="74.5" r="4"/><circle cx="245.0" cy="63.0" r="4"/><circle cx="258.5" cy="60.3" r="4"/><circle cx="270.0" cy="68.0" r="4"/></g>
<g fill="none" stroke="currentColor" stroke-width="1.4"><circle cx="309.8" cy="82.3" r="3.5"/><circle cx="305.8" cy="99.0" r="3.5"/><circle cx="296.8" cy="113.7" r="3.5"/><circle cx="283.7" cy="124.9" r="3.5"/><circle cx="267.8" cy="131.5" r="3.5"/><circle cx="250.7" cy="132.8" r="3.5"/><circle cx="234.0" cy="128.8" r="3.5"/><circle cx="219.3" cy="119.8" r="3.5"/><circle cx="208.1" cy="106.7" r="3.5"/><circle cx="201.5" cy="90.8" r="3.5"/><circle cx="200.2" cy="73.7" r="3.5"/><circle cx="204.2" cy="57.0" r="3.5"/><circle cx="213.2" cy="42.3" r="3.5"/><circle cx="226.3" cy="31.1" r="3.5"/><circle cx="242.2" cy="24.5" r="3.5"/><circle cx="259.3" cy="23.2" r="3.5"/><circle cx="276.0" cy="27.2" r="3.5"/><circle cx="290.7" cy="36.2" r="3.5"/><circle cx="301.9" cy="49.3" r="3.5"/><circle cx="308.5" cy="65.2" r="3.5"/></g>
<g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
<text x="85" y="158">k-means on coordinates</text>
<text x="255" y="158">spectral clustering</text>
</g>
</svg>
<figcaption>Filled and hollow markers are the two clusters found. k-means can only split by a straight line; spectral clustering follows the connectivity of each ring.</figcaption>
</figure>

The code below runs the whole pipeline with a small k-means written inline (farthest-point initialization, then Lloyd's iterations).

```python
def two_rings(n_per_ring, rng, radii=(1.0, 3.0), noise=0.08):
    angle = rng.uniform(0, 2 * np.pi, 2 * n_per_ring)
    radius = np.repeat(radii, n_per_ring) + rng.normal(0, noise, 2 * n_per_ring)
    return np.c_[radius * np.cos(angle), radius * np.sin(angle)], np.repeat([0, 1], n_per_ring)

def tiny_kmeans(X, k, iters=100):
    centers = [X[0]]
    for _ in range(k - 1):                       # farthest-point initialization: deterministic
        dist = np.min([((X - c) ** 2).sum(axis=1) for c in centers], axis=0)
        centers.append(X[dist.argmax()])
    centers = np.array(centers)
    for _ in range(iters):
        labels = ((X[:, None, :] - centers[None]) ** 2).sum(axis=2).argmin(axis=1)
        new = np.array([X[labels == j].mean(axis=0) if (labels == j).any() else centers[j] for j in range(k)])
        if np.allclose(new, centers):
            break
        centers = new
    return labels

def squared_distances(X):
    return ((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)

def gaussian_graph(X, sigma):
    W = np.exp(-squared_distances(X) / (2 * sigma ** 2))
    np.fill_diagonal(W, 0.0)
    return W

def knn_graph(X, k):
    D2 = squared_distances(X)
    np.fill_diagonal(D2, np.inf)
    nearest = np.argsort(D2, axis=1)[:, :k]
    W = np.zeros_like(D2)
    W[np.arange(len(X))[:, None], nearest] = 1.0
    return np.maximum(W, W.T)                    # keep an edge if either end chose it

def spectral_embedding(W, k):
    vals, vecs = np.linalg.eigh(sym_laplacian(W))
    return vecs[:, :k] / np.sqrt(W.sum(axis=1))[:, None], vals   # D^{-1/2} u: eigenvectors of L_rw

def spectral_clustering(W, k):
    return tiny_kmeans(spectral_embedding(W, k)[0], k)

X_rings, ring_labels = two_rings(100, np.random.default_rng(1))
assert agreement(tiny_kmeans(X_rings, 2), ring_labels) < 0.6             # k-means: barely above chance
assert agreement(spectral_clustering(gaussian_graph(X_rings, 0.5), 2), ring_labels) == 1.0
assert agreement(spectral_clustering(knn_graph(X_rings, 8), 2), ring_labels) == 1.0
```

k-means on the coordinates gets about 53% of the points right, which is a coin flip. Both similarity graphs give 100%.

### Choosing k by the eigengap

The number of near-zero eigenvalues estimates the number of clusters. Sort the eigenvalues and look for the first large jump: if $\lambda_1, \dots, \lambda_k$ are tiny and $\lambda_{k+1}$ is much larger, choose $k$. This is the **eigengap heuristic**. It works well when the clusters are clean and gives no clear answer when they overlap, which is honest: in that case the data does not have a well-defined $k$.

```python
ring_vals = spectral_embedding(gaussian_graph(X_rings, 0.5), 2)[1]
assert ring_vals[1] < 0.002 and ring_vals[2] > 0.005        # two tiny eigenvalues, then a jump
assert ring_vals[2] / ring_vals[1] > 5

knn_vals = np.linalg.eigvalsh(sym_laplacian(knn_graph(X_rings, 8)))
assert (knn_vals < 1e-9).sum() == 2                         # the kNN graph is exactly two components
assert agreement(spectral_clustering(gaussian_graph(X_rings, 1.0), 2), ring_labels) < 0.9
```

The last line is the main practical hazard. With $\sigma = 1$ the Gaussian weights tie the two rings together strongly, the gap disappears and the clustering fails. The graph construction, meaning $\sigma$ or the number of neighbors, is the real hyperparameter of spectral clustering, and results can be sensitive to it.

### Cost and scaling

A dense similarity matrix takes $O(n^2)$ memory and a full `eigh` takes $O(n^3)$ time, which limits the plain method to a few thousand points. Larger problems use a sparse $k$-nearest-neighbor graph, so the Laplacian has $O(nk)$ non-zeros, together with an iterative eigensolver such as Lanczos that needs only matrix-vector products and computes just the few eigenvectors required. That is the same family of idea as [power iteration](./linear-algebra#power-iteration-eigenvectors-from-matrix-vector-products). A second limitation is that the embedding is defined only for the points in the graph. A new point has no row, so there is no direct way to assign it to a cluster without rebuilding or approximating.

## Random walks on graphs

Stand on a node, pick one of its edges uniformly at random (or in proportion to weight), follow it and repeat. This random walk is a [Markov chain](./bayesian-inference#markov-chains) with transition matrix

$$
P = D^{-1}A, \qquad P_{ij} = \frac{A_{ij}}{d_i}.
$$

Each row sums to 1. If $\mathbf{p}$ is a row vector of probabilities over nodes, one step turns it into $\mathbf{p}P$.

**The stationary distribution is proportional to degree.** Let $\pi_i = d_i / 2m$, where $2m = \sum_i d_i$. Then $(\boldsymbol{\pi}P)_j = \sum_i \frac{d_i}{2m} \cdot \frac{A_{ij}}{d_i} = \frac{1}{2m}\sum_i A_{ij} = \frac{d_j}{2m} = \pi_j$. So in the long run the walk visits each node in proportion to how many edges it has, whatever the rest of the structure is. Equivalently, every edge is crossed equally often in each direction, which is [detailed balance](./bayesian-inference#detailed-balance-and-reversibility).

**The eigenvalues of $P$ are one minus those of the normalized Laplacian.** Since $L_{\text{rw}} = I - P$, an eigenvalue $\nu$ of $L_{\text{rw}}$ (equivalently of $L_{\text{sym}}$) corresponds to the eigenvalue $1 - \nu$ of $P$. So $P$ has real eigenvalues in $[-1, 1]$, even though it is not symmetric. The eigenvalue $1$ pairs with $\nu = 0$. The eigenvalue $-1$ pairs with $\nu = 2$ and occurs exactly when a component is bipartite: there the walk alternates sides forever and never settles. The standard fix is the **lazy walk**, which stays put with probability one half: $P_{\text{lazy}} = \frac{1}{2}(I + P)$, with eigenvalues $1 - \nu/2$ in $[0, 1]$.

```python
def transition_matrix(A):
    return A / A.sum(axis=1, keepdims=True)

P_bar = transition_matrix(barbell_graph(5))
pi_bar = barbell_graph(5).sum(axis=1) / barbell_graph(5).sum()
assert np.allclose(pi_bar @ P_bar, pi_bar)                              # degree / 2m is stationary
assert np.allclose(np.sort(np.linalg.eigvals(P_bar).real),
                   np.sort(1 - np.linalg.eigvalsh(sym_laplacian(barbell_graph(5)))))
assert np.isclose(np.linalg.eigvalsh(sym_laplacian(cycle_graph(10)))[-1], 2)   # even cycle: bipartite
assert np.linalg.eigvalsh(sym_laplacian(cycle_graph(9)))[-1] < 2              # odd cycle: not
```

### The spectral gap and mixing time

Start the lazy walk anywhere and write the starting distribution in the eigenvector basis. Each step multiplies the component along eigenvector $k$ by $1 - \nu_k/2$. The component with $\nu_1 = 0$ is the stationary distribution and survives. Every other component decays geometrically, and the slowest one decays like $(1 - \nu_2/2)^t$. The number $\nu_2 / 2$ is the **spectral gap** of the lazy walk: the distance between its top eigenvalue 1 and the next one.

The **mixing time** is the number of steps until the walk's distribution is close to stationary from every start. It scales like one over the gap: for the lazy walk, on the order of $\frac{2}{\nu_2}\log\frac{1}{\epsilon\,\pi_{\min}}$ steps suffice to get within $\epsilon$ in total variation distance.

Cheeger's inequality ties this to the picture. A bottleneck means small conductance, hence small $\nu_2$, hence slow mixing: a walker inside one clique of a barbell has to find the single bridge before it can even start to equalize, and on each visit to the bridge node it only has a small chance of crossing. A graph with no bottleneck has a large gap and forgets its starting point in a few steps.

```python
def steps_to_mix(A, eps=0.01, start=0):
    n = len(A)
    P_lazy = 0.5 * (np.eye(n) + transition_matrix(A))
    pi = A.sum(axis=1) / A.sum()
    p = np.zeros(n)
    p[start] = 1.0
    for t in range(100_000):
        if 0.5 * np.abs(p - pi).sum() < eps:       # total variation distance
            return t
        p = p @ P_lazy
    return None

def lazy_gap(A):
    return np.linalg.eigvalsh(sym_laplacian(A))[1] / 2

mix = {name: (steps_to_mix(A), lazy_gap(A)) for name, A in
       [("complete", complete_graph(20)), ("cycle", cycle_graph(20)), ("barbell", barbell_graph(10))]}
assert mix["complete"][0] < 10 and mix["cycle"][0] > 100 and mix["barbell"][0] > 400
assert mix["complete"][1] > mix["cycle"][1] > mix["barbell"][1]        # smaller gap, slower mixing
```

On 20 nodes the complete graph mixes in 7 steps (gap 0.53), the cycle in 168 (gap 0.024) and the barbell in 420 (gap 0.009), even though the barbell has 91 edges to the cycle's 20.

**PageRank** is a random walk with a damping factor: with some probability the walker jumps to a random page instead of following a link. The jump guarantees a unique stationary distribution on a directed graph that has dead ends and disconnected pieces, and it also forces a spectral gap, which is why power iteration converges quickly on it. The construction and code are in [PageRank: the web as a Markov chain](./bayesian-inference#pagerank-the-web-as-a-markov-chain).

**Expanders.** An **expander graph** is a sparse graph with a large spectral gap, more precisely a family of graphs with bounded degree whose $\nu_2$ stays above a fixed positive constant as the number of nodes grows. An expander has the connectivity benefits of a complete graph at a linear number of edges: no bottlenecks, random walks that mix in $O(\log n)$ steps, and a small diameter. Random regular graphs are expanders with high probability. They are used in error-correcting codes, in reducing the randomness an algorithm needs, and in designing networks that stay connected when links fail.

## Embeddings: Laplacian eigenmaps and spectral drawing

The spectral embedding from the clustering section is useful on its own. **Laplacian eigenmaps** is a nonlinear dimensionality reduction method that takes points in a high-dimensional space, builds a neighbor graph, and uses the bottom non-constant eigenvectors as low-dimensional coordinates. The objective it solves is the quadratic form again, now for several coordinates at once:

$$
\min_{Y} \sum_{(i,j)} w_{ij} \lVert \mathbf{y}_i - \mathbf{y}_j \rVert^2 \quad \text{subject to} \quad Y^{\top}DY = I,
$$

where $\mathbf{y}_i$ is the new coordinate of point $i$. Strongly connected points are pulled together, and the constraint stops everything collapsing to a single point. The solution is the bottom eigenvectors of $L\mathbf{y} = \lambda D\mathbf{y}$, skipping the constant one.

Compare [PCA](../ml/features-and-dimensionality#dimensionality-reduction-with-pca). PCA takes the top eigenvectors of a covariance matrix and preserves large global variance through a linear projection. Laplacian eigenmaps takes the bottom eigenvectors of a Laplacian and preserves local neighborhoods, with no linear map from input to output. When data lies on a curved surface, such as a rolled-up sheet, PCA projects straight through the roll while a neighbor graph follows the surface. The price is the same as for spectral clustering: sensitivity to the graph construction and no map for new points. **Diffusion maps** are a close relative that scale each eigenvector of the random-walk matrix by a power of its eigenvalue, so that distance in the embedding matches how differently random walks from two points spread.

**Spectral drawing** applies the same idea to visualization: place node $i$ at the point $(v_2(i), v_3(i))$ given by the second and third eigenvectors of $L$. Minimizing squared edge length subject to the coordinates being centered, normalized and uncorrelated gives a layout where neighbors sit close together. For a cycle the result is exact: the nodes land on a circle in order.

```python
ring_n = 12
ring_vals2, ring_vecs2 = np.linalg.eigh(laplacian(cycle_graph(ring_n)))
xy = ring_vecs2[:, 1:3]                                    # one row of 2-D coordinates per node
assert np.isclose(ring_vals2[1], ring_vals2[2])            # a repeated eigenvalue: a 2-D eigenspace
assert np.allclose(np.linalg.norm(xy, axis=1), np.sqrt(2 / ring_n))     # all at the same radius
gaps = np.linalg.norm(xy - np.roll(xy, -1, axis=0), axis=1)
assert np.allclose(gaps, gaps[0])                          # neighbors are equally spaced: a regular 12-gon
```

## Signals on graphs

### Laplacian eigenvectors are the graph's Fourier basis

On a line or a circle, the classical Fourier basis consists of sines and cosines, which are the eigenfunctions of the second-derivative operator, ordered by frequency. The graph Laplacian is the discrete second derivative (recall $L = B^{\top}B$ with $B$ a discrete derivative), and its eigenvectors play the same role for a graph. The eigenvalue is the frequency: $\mathbf{v}_k^{\top}L\mathbf{v}_k = \lambda_k$ says a low-$\lambda$ eigenvector changes little across edges and a high-$\lambda$ one changes a lot.

The **graph Fourier transform** of a signal $\mathbf{x}$ is its list of coefficients in the eigenvector basis, $\hat{\mathbf{x}} = V^{\top}\mathbf{x}$, and $\mathbf{x} = V\hat{\mathbf{x}}$ transforms back, because $V$ is orthogonal.

The path graph makes the analogy literal. Its eigenvectors are sampled cosines,

$$
v_k(i) = \cos\!\left(\frac{\pi k (i + \tfrac{1}{2})}{n}\right), \qquad \lambda_k = 2 - 2\cos\!\left(\frac{\pi k}{n}\right), \qquad k = 0, \dots, n - 1,
$$

which is the basis of the discrete cosine transform. Eigenvector $k$ crosses zero exactly $k$ times. The cycle graph gives the sines and cosines of the discrete Fourier transform. See [Fourier analysis](./fourier-analysis) for the classical theory. On an irregular graph there are no cosines, but the ordering from smooth to oscillating survives.

<figure>
<svg viewBox="0 0 340 195" width="340" role="img" aria-label="Two rows, each showing an eigenvector of the Laplacian of an 8 node path as a stem plot. Top: the eigenvector with eigenvalue 0.15 rises smoothly from negative to positive with one sign change. Bottom: the eigenvector with eigenvalue 3.85 alternates sign at every node.">
<g fill="none" stroke="currentColor">
<path d="M40 58 L299 58" stroke-width="1" opacity="0.5"/>
<path d="M40 58 L40 87.4 M77 58 L77 83.2 M114 58 L114 74.8 M151 58 L151 64.0 M188 58 L188 52.0 M225 58 L225 41.2 M262 58 L262 32.8 M299 58 L299 28.6" stroke-width="1.6"/>
<path d="M40 152 L299 152" stroke-width="1" opacity="0.5"/>
<path d="M40 152 L40 158.0 M77 152 L77 135.2 M114 152 L114 177.2 M151 152 L151 122.6 M188 152 L188 181.4 M225 152 L225 126.8 M262 152 L262 168.8 M299 152 L299 146.0" stroke-width="1.6"/>
</g>
<g fill="currentColor" stroke="none"><circle cx="40" cy="87.4" r="4.5"/><circle cx="77" cy="83.2" r="4.5"/><circle cx="114" cy="74.8" r="4.5"/><circle cx="151" cy="64.0" r="4.5"/><circle cx="188" cy="52.0" r="4.5"/><circle cx="225" cy="41.2" r="4.5"/><circle cx="262" cy="32.8" r="4.5"/><circle cx="299" cy="28.6" r="4.5"/></g>
<g fill="currentColor" stroke="none"><circle cx="40" cy="158.0" r="4.5"/><circle cx="77" cy="135.2" r="4.5"/><circle cx="114" cy="177.2" r="4.5"/><circle cx="151" cy="122.6" r="4.5"/><circle cx="188" cy="181.4" r="4.5"/><circle cx="225" cy="126.8" r="4.5"/><circle cx="262" cy="168.8" r="4.5"/><circle cx="299" cy="146.0" r="4.5"/></g>
<g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
<text x="30" y="14">eigenvalue 0.15: smooth, one sign change</text>
<text x="30" y="110">eigenvalue 3.85: flips at every edge</text>
</g>
</svg>
<figcaption>The second and the last eigenvector of the 8-node path. Low eigenvalue means low frequency.</figcaption>
</figure>

```python
def sign_changes(v):
    return int((np.sign(v[:-1]) != np.sign(v[1:])).sum())

path_n = 8
path_vals, path_vecs = np.linalg.eigh(laplacian(path_graph(path_n)))
for k in range(path_n):
    cosine = np.cos(np.pi * k * (np.arange(path_n) + 0.5) / path_n)
    cosine /= np.linalg.norm(cosine)
    assert np.isclose(abs(cosine @ path_vecs[:, k]), 1.0)              # same vector up to sign
    assert np.isclose(path_vals[k], 2 - 2 * np.cos(np.pi * k / path_n))
    assert sign_changes(path_vecs[:, k]) == k
```

### Low-pass filtering is smoothing

A **graph filter** rescales each Fourier coefficient by a function of its eigenvalue: $\mathbf{y} = V\,h(\Lambda)\,V^{\top}\mathbf{x}$. A low-pass filter keeps the low frequencies and shrinks the high ones. Since real signals on graphs (temperatures at weather stations, opinions in a social network) tend to be smooth while noise is spread over all frequencies, low-pass filtering removes noise.

The useful fact is that some filters need no eigendecomposition at all. One step of local averaging, $\mathbf{y} = (I - \alpha L)\mathbf{x}$, replaces each value by a mix of itself and its neighbors. In the Fourier basis it multiplies coefficient $k$ by $1 - \alpha\lambda_k$: close to 1 for small $\lambda_k$ and close to 0 for large $\lambda_k$ (for $\alpha \le 1/\lambda_{\max}$). Averaging with neighbors is a low-pass filter, and any polynomial in $L$ is a filter computable with only neighbor-to-neighbor operations.

```python
filt_n = 60
L_line = laplacian(path_graph(filt_n))
line_vals, line_vecs = np.linalg.eigh(L_line)
position = np.arange(filt_n)
clean = np.sin(2 * np.pi * position / filt_n) + 0.5 * position / filt_n
noisy = clean + np.random.default_rng(5).normal(0, 0.3, filt_n)

def rmse(a, b):
    return np.sqrt(((a - b) ** 2).mean())

coeffs = line_vecs.T @ noisy                    # graph Fourier transform
coeffs[6:] = 0.0                                # ideal low-pass: keep the 6 lowest frequencies
assert rmse(line_vecs @ coeffs, clean) < 0.5 * rmse(noisy, clean)

averaged = noisy.copy()
for _ in range(10):                             # ten rounds of neighbor averaging, no eigenvectors
    averaged = averaged - 0.25 * (L_line @ averaged)
assert rmse(averaged, clean) < 0.5 * rmse(noisy, clean)
response = (1 - 0.25 * line_vals) ** 10         # what those ten rounds do to each frequency
assert np.allclose(line_vecs.T @ averaged, response * (line_vecs.T @ noisy))
assert np.isclose(response[0], 1.0) and response[-1] < 1e-6
```

Both filters cut the error by more than half (from 0.29 to about 0.13 and 0.12).

### Graph neural networks as learned filters

A graph neural network takes a graph whose nodes carry feature vectors, stacked as the rows of a matrix $X$, and computes new features for each node that depend on its neighborhood. The **graph convolutional network** (GCN) of Kipf and Welling (ICLR 2017) uses the layer

$$
H^{(l+1)} = \sigma\!\left(\hat{A}\,H^{(l)}\,W^{(l)}\right), \qquad \hat{A} = \tilde{D}^{-1/2}(A + I)\,\tilde{D}^{-1/2},
$$

where $H^{(0)} = X$, $\tilde{D}$ is the degree matrix of $A + I$ (the graph with a self-loop added to every node), $W^{(l)}$ is a learned weight matrix and $\sigma$ is a nonlinearity such as ReLU. The paper derives it as a first-order simplification of polynomial spectral filters. Read right to left, the layer has three parts.

1. **Propagate: $\hat{A}H$.** A fixed smoothing step with no learned parameters. $\hat{A}$ equals $I - \tilde{L}_{\text{sym}}$ for the self-looped graph, so its eigenvalues are $1 - \tilde{\nu}_k$: it is a low-pass filter that keeps smooth components and damps oscillating ones.
2. **Transform: multiply by $W$.** An ordinary linear map applied to every node's feature vector, with weights shared across nodes.
3. **Nonlinearity.**

**Message passing** is the spatial view of the same computation. Row $i$ of $\hat{A}H$ is

$$
\sum_{j \in N(i) \cup \{i\}} \frac{1}{\sqrt{\tilde{d}_i \tilde{d}_j}}\,\mathbf{h}_j ,
$$

so each node collects its neighbors' feature vectors (the messages), takes a degree-weighted average including its own, and then applies the shared linear map and nonlinearity. Nothing here needs an eigendecomposition, and the cost of a layer is proportional to the number of edges. The spectral view explains what the layer does; the spatial view is how it is implemented. Other message-passing networks change the aggregation (a plain mean, a max, or attention weights) but keep this shape. After $k$ layers, a node's features depend on everything within $k$ hops.

```python
def gcn_norm_adjacency(A):
    A_tilde = A + np.eye(len(A))
    s = 1.0 / np.sqrt(A_tilde.sum(axis=1))
    return s[:, None] * A_tilde * s[None, :]

def gcn_layer(A_hat, H, W):
    return np.maximum(A_hat @ H @ W, 0.0)                    # propagate, transform, ReLU

def message_passing_layer(A, H, W):
    """The same layer written as a loop over nodes and their neighbors."""
    deg = A.sum(axis=1) + 1
    out = np.zeros((len(A), W.shape[1]))
    for i in range(len(A)):
        total = H[i] / deg[i]                                # the node's own message
        for j in np.nonzero(A[i])[0]:
            total = total + H[j] / np.sqrt(deg[i] * deg[j])
        out[i] = np.maximum(total @ W, 0.0)
    return out

gnn_rng = np.random.default_rng(7)
A_gnn, gnn_labels = planted_partition([10, 10], 0.6, 0.05, gnn_rng)
X_gnn = gnn_rng.normal(size=(20, 3)) + np.outer(2 * gnn_labels - 1, [1.0, 0.0, 0.0])
W_gnn = gnn_rng.normal(size=(3, 4))
A_hat = gcn_norm_adjacency(A_gnn)
assert np.allclose(gcn_layer(A_hat, X_gnn, W_gnn), message_passing_layer(A_gnn, X_gnn, W_gnn))

hat_vals = np.linalg.eigvalsh(A_hat)
assert np.isclose(hat_vals[-1], 1.0) and hat_vals[0] > -1    # eigenvalues in (-1, 1]
assert np.allclose(A_hat @ np.sqrt(A_gnn.sum(axis=1) + 1), np.sqrt(A_gnn.sum(axis=1) + 1))
```

The models, how they are trained and where they fall short are in [Graph neural networks](../deep-learning/graph-neural-networks#the-standard-layers).

### Over-smoothing

One propagation step helps: averaging over neighbors removes noise from each node's features, and neighbors usually share a class. Many steps hurt. Applying $\hat{A}$ $k$ times multiplies the component along eigenvector $j$ by $(1 - \tilde{\nu}_j)^k$. Every eigenvalue of $\hat{A}$ except the top one is strictly inside $(-1, 1)$ on a connected graph, so every component but one dies out, and

$$
\hat{A}^k X \;\longrightarrow\; \mathbf{u}\mathbf{u}^{\top}X, \qquad \mathbf{u} \propto \tilde{D}^{1/2}\mathbf{1}.
$$

The limit has rank one: every node ends up with the same feature vector, scaled only by the square root of its degree. All information that distinguishes one node from another is gone. This is **over-smoothing**, and it is the reason stacking many plain GCN layers lowers accuracy. It is repeated low-pass filtering taken to its limit, and it is also the random-walk mixing of the previous section: node features converge for the same reason a walk forgets where it started, and at a rate set by the same spectral gap.

```python
def node_spread(H, A):
    """How different the nodes' features are once the degree scaling is removed (0 = identical)."""
    scaled = H / np.sqrt(A.sum(axis=1) + 1)[:, None]
    return np.linalg.norm(scaled - scaled.mean(axis=0)) / np.linalg.norm(scaled)

def class_gap(H, A, labels):
    scaled = H / np.sqrt(A.sum(axis=1) + 1)[:, None]
    return np.linalg.norm(scaled[labels == 0].mean(axis=0) - scaled[labels == 1].mean(axis=0))

smoothed = {k: np.linalg.matrix_power(A_hat, k) @ X_gnn for k in [0, 1, 2, 8, 32, 64]}
spreads = [node_spread(smoothed[k], A_gnn) for k in [0, 1, 2, 8, 32, 64]]
assert all(a > b for a, b in zip(spreads, spreads[1:]))          # every extra step removes detail
assert spreads[0] > 0.9 and spreads[4] < 0.01 and spreads[5] < 1e-4
assert class_gap(smoothed[32], A_gnn, gnn_labels) < 0.01 * class_gap(smoothed[1], A_gnn, gnn_labels)
singular = np.linalg.svd(smoothed[64], compute_uv=False)
assert singular[1] < 1e-4 * singular[0]                          # rank one: a single shared direction
second = np.sort(np.abs(hat_vals))[-2]
assert np.isclose(second, 0.832, atol=1e-3)                      # the decay rate per layer
```

In this example the second-largest eigenvalue magnitude is 0.83, so each layer keeps 83% of the slowest-decaying detail, and after 32 propagation steps the gap between the two communities' average features is under 1% of what it was after one. The demonstration is of the linear propagation alone. A trained network has weight matrices and nonlinearities between the steps, which change the details but not the tendency. Practical responses are to keep graph networks shallow (two or three layers is common) and to add residual or skip connections so that earlier, less-smoothed features stay available.

For a demonstration with nonlinear layers, and for the related problem of over-squashing, see [what goes wrong with depth](../deep-learning/graph-neural-networks#what-goes-wrong-with-depth).

## Where else it appears

**Image segmentation.** Treat each pixel as a node and connect nearby pixels with weights that are high when their colors are similar. Segmenting the image is then a graph partitioning problem. Shi and Malik's normalized cuts paper (2000) introduced the normalized cut objective for exactly this purpose and solved it with the generalized eigenproblem $L\mathbf{x} = \lambda D\mathbf{x}$. Learned models have since taken over [segmentation](../computer-vision/cnns-detection-and-segmentation), but the objective remains the standard way to say what a good partition is.

**Community detection.** Finding groups in social, citation or biological networks is spectral clustering applied to a graph that already exists, as in the planted-partition example above.

**Semi-supervised label propagation.** Given labels for a few nodes, predict the rest by assuming the labeling is smooth on the graph. Fix the known labels and choose the unknown values to minimize $\mathbf{f}^{\top}L\mathbf{f}$. Setting the gradient with respect to the unknown block to zero gives a linear system, $L_{uu}\mathbf{f}_u = -L_{ul}\mathbf{f}_l$, whose solution makes every unlabeled value the average of its neighbors. The same answer comes from repeatedly replacing each unlabeled value by its neighbors' average, which is how the method gets its name.

```python
A_semi, semi_labels = planted_partition([15, 15], 0.5, 0.05, np.random.default_rng(2))
L_semi = laplacian(A_semi)
known = np.array([0, 29])                                 # one labeled node per community
f_known = np.array([1.0, -1.0])
unknown = np.setdiff1d(np.arange(30), known)
f_unknown = np.linalg.solve(L_semi[np.ix_(unknown, unknown)], -L_semi[np.ix_(unknown, known)] @ f_known)
assert ((f_unknown > 0) == (semi_labels[unknown] == 0)).all()    # 28 nodes labeled from 2 examples

f_iter = np.zeros(30)
f_iter[known] = f_known
P_semi = transition_matrix(A_semi)
for _ in range(2000):                                     # propagate: average the neighbors, re-clamp
    f_iter = P_semi @ f_iter
    f_iter[known] = f_known
assert np.allclose(f_iter[unknown], f_unknown)
```

**Effective resistance.** Replace every edge with a resistor of 1 ohm (or conductance $w_{ij}$). The Laplacian is then the matrix that relates node voltages to injected currents, $L\mathbf{v} = \mathbf{i}$, and the **effective resistance** between nodes $a$ and $b$ is the voltage difference when one unit of current enters at $a$ and leaves at $b$: $R_{ab} = (\mathbf{e}_a - \mathbf{e}_b)^{\top}L^{+}(\mathbf{e}_a - \mathbf{e}_b)$, where $L^{+}$ is the pseudoinverse. It is a distance between nodes that shrinks when there are many short paths between them, unlike shortest-path distance, which only sees the best one. It also has a random-walk meaning: $2m \cdot R_{ab}$ is the expected number of steps for a walk to go from $a$ to $b$ and back. Large instances are handled with [iterative solvers](./linear-algebra#iterative-solvers-for-very-large-systems) on $L$ instead of a pseudoinverse.

```python
def effective_resistance(A, a, b):
    e = np.zeros(len(A))
    e[a], e[b] = 1.0, -1.0
    return e @ np.linalg.pinv(laplacian(A)) @ e

assert np.isclose(effective_resistance(path_graph(4), 0, 3), 3.0)      # three resistors in series
assert np.isclose(effective_resistance(cycle_graph(4), 0, 1), 0.75)    # 1 ohm in parallel with 3 ohms
```

## Common traps

- **Reading the wrong end of the spectrum.** For Laplacians the informative eigenvectors are the ones with the smallest eigenvalues. For the adjacency or transition matrix they are the largest. PCA habits (take the top components) give the wrong vectors on a Laplacian.
- **Using `eig` instead of `eigh`.** `np.linalg.eig` on a symmetric matrix returns eigenvalues in no particular order and can return tiny imaginary parts. `eigh` returns sorted real eigenvalues and orthonormal eigenvectors. For $L_{\text{rw}}$, which is not symmetric, decompose $L_{\text{sym}}$ and rescale.
- **Testing eigenvalues against exact zero.** Count components with a tolerance, and remember that a nearly disconnected graph has a nearly zero $\lambda_2$ that no tolerance can tell apart from a true zero.
- **Comparing eigenvector signs.** $\mathbf{v}$ and $-\mathbf{v}$ are the same eigenvector, so "positive side" has no fixed meaning. With a repeated eigenvalue, any rotation within the eigenspace is also valid, so individual eigenvectors are not even well defined, only the space they span.
- **Minimizing the raw cut.** Without a balance term the best cut usually isolates one node. Ratio cut and normalized cut exist for this reason.
- **Mixing up which Laplacian has the constant null vector.** $L$ and $L_{\text{rw}}$ do. $L_{\text{sym}}$ has $D^{1/2}\mathbf{1}$, so its eigenvectors must be rescaled by $D^{-1/2}$ before being used as cluster indicators.
- **Isolated nodes with a normalized Laplacian.** A zero degree means a division by zero. Remove them or add self-loops.
- **Treating spectral clustering as parameter-free.** The neighbor count or kernel width decides the graph, and the graph decides the answer. Check the eigengap, and try more than one setting.
- **Applying the theory to directed graphs unchanged.** The adjacency matrix is no longer symmetric, eigenvalues can be complex and the quadratic-form argument fails. Symmetrize the graph or use tools built for directed walks, as PageRank does.
- **Reading Cheeger's inequality as tight.** The two sides differ by a square root. A small $\nu_2$ proves a bottleneck exists but not that the sign cut is optimal.
- **Stacking graph convolution layers for depth's sake.** Each layer is another low-pass filter. Past a few layers the node features converge and accuracy drops.

## Explain it simply

Imagine a group of islands joined by bridges, and suppose every island has a thermometer. Heat flows across bridges from warmer islands to cooler ones. The Laplacian is the rule book for that flow: for each island it adds up how much warmer it is than each of its neighbors.

Now ask which temperature patterns even out slowly. If the islands form two tight clusters with a single bridge between them, the slowest pattern is "one cluster warm, the other cold". Inside each cluster the many bridges equalize the temperature almost at once, but the lone bridge between them carries heat across very slowly. That slowest pattern is the Fiedler vector, and how slowly it fades is the second eigenvalue. So by watching heat, without ever looking at a map, you can tell that the islands come in two groups and which island belongs to which: the warm ones are one group and the cold ones the other.

Everything in the chapter is a version of this. If there are two groups with no bridge at all, the pattern never fades, which is a second zero eigenvalue. A wanderer crossing random bridges gets stuck in one cluster for the same reason the heat does. Spectral clustering draws invisible bridges between nearby data points and then watches the heat. And a graph neural network that averages each island's information with its neighbors' over and over is letting the heat flow, which is helpful for a moment and, if it goes on too long, leaves every island at the same temperature with nothing left to tell them apart.

## Practice questions

1. Write down $A$, $D$ and $L$ for the path on three nodes, 0 - 1 - 2. Compute $\mathbf{x}^{\top}L\mathbf{x}$ for $\mathbf{x} = (1, 0, -1)$ two ways, and find all three eigenvalues.
2. Why is every graph Laplacian positive semidefinite, and why is 0 always an eigenvalue?
3. A Laplacian has eigenvalues $0, 0, 0, 0.4, 1.3, 2, 3.1$. What do you know about the graph?
4. Two graphs on 100 nodes have $\lambda_2 = 0.001$ and $\lambda_2 = 12$. Describe what each probably looks like and how a random walk behaves on each.
5. Why does minimizing the number of cut edges alone give poor clusters, and how do ratio cut and normalized cut differ in fixing it?
6. In the relaxation of ratio cut, what exactly is relaxed, why is the answer the second eigenvector and not the first, and why is $\lambda_2$ a lower bound on the optimal ratio cut?
7. A graph has $\nu_2 = 0.02$ for its normalized Laplacian. What does Cheeger's inequality say about its best conductance?
8. Why does k-means fail on two concentric rings while spectral clustering succeeds? Name one way spectral clustering can still fail on them.
9. What is the stationary distribution of a random walk on a connected undirected graph? Why might the walk fail to converge to it, and what fixes that?
10. In what sense are Laplacian eigenvectors a Fourier basis? What does "low-pass filter" mean for a signal on a graph?
11. Write the GCN layer and explain each factor. Why does a deep stack of such layers over-smooth?
12. Three nodes form a triangle. Node 0 is labeled $+1$ and node 1 is labeled $-1$. What value does label propagation assign to node 2, and what is the effective resistance between nodes 0 and 1?

```python
def test_practice_answers():
    L3 = laplacian(path_graph(3))
    x = np.array([1.0, 0.0, -1.0])
    assert np.isclose(x @ L3 @ x, 2) and np.allclose(np.linalg.eigvalsh(L3), [0, 1, 3])

    nu2 = 0.02
    assert np.isclose(nu2 / 2, 0.01) and np.isclose(np.sqrt(2 * nu2), 0.2)

    tri = complete_graph(3)
    L_tri = laplacian(tri)
    f2 = -(L_tri[2, 0] * 1.0 + L_tri[2, 1] * -1.0) / L_tri[2, 2]
    assert np.isclose(f2, 0.0)
    assert np.isclose(effective_resistance(tri, 0, 1), 2 / 3)
```

::: details Answers
1. $A = \begin{bmatrix} 0 & 1 & 0 \\ 1 & 0 & 1 \\ 0 & 1 & 0 \end{bmatrix}$, $D = \operatorname{diag}(1, 2, 1)$, $L = \begin{bmatrix} 1 & -1 & 0 \\ -1 & 2 & -1 \\ 0 & -1 & 1 \end{bmatrix}$. By edges: $(1 - 0)^2 + (0 - (-1))^2 = 2$. By matrix: $L\mathbf{x} = (1, 0, -1)$ and $\mathbf{x} \cdot L\mathbf{x} = 2$. That also shows $\mathbf{x}$ is an eigenvector with $\lambda = 1$. The others are $(1, 1, 1)$ with $\lambda = 0$ and $(1, -2, 1)$ with $\lambda = 3$. Check: $0 + 1 + 3 = 4$, the trace.
2. $\mathbf{x}^{\top}L\mathbf{x} = \sum_{(i,j)} w_{ij}(x_i - x_j)^2$ is a sum of non-negative terms, so it is never negative, which is the definition of positive semidefinite. A constant vector has zero difference across every edge, and each row of $L$ sums to zero, so $L\mathbf{1} = \mathbf{0}$.
3. It has 7 nodes and exactly 3 connected components, because the multiplicity of the eigenvalue 0 equals the number of components. The sum of the eigenvalues, 6.8, is the sum of the degrees (for a weighted graph), so the total edge weight is 3.4.
4. With $\lambda_2 = 0.001$ the graph is barely connected: a long path-like shape, or dense clusters joined by very few edges. A random walk stays in one region for a long time and mixes slowly. With $\lambda_2 = 12$ every split of the nodes cuts many edges, so the graph is dense and well knit, every node has degree at least 12 (since $\lambda_2 \le \frac{n}{n-1} d_{\min}$), and a walk forgets its start within a few steps.
5. The smallest cut usually detaches a single low-degree node, which is cheap and uninformative. Both objectives multiply the cut by a term that grows when a side is small. Ratio cut measures a side by its number of nodes. Normalized cut measures it by its volume, the sum of its degrees, so it balances edge endpoints and is the better choice when degrees vary widely. Their relaxations use $L$ and the normalized Laplacians respectively.
6. A split is encoded as a vector with only two distinct values, and for such vectors the Rayleigh quotient of $L$ equals the ratio cut. The relaxation allows any real vector perpendicular to $\mathbf{1}$. The first eigenvector is $\mathbf{1}$ itself, which puts every node on the same side and is excluded by the perpendicularity that every valid encoding satisfies. Among vectors perpendicular to $\mathbf{1}$ the Rayleigh quotient is minimized by the second eigenvector with value $\lambda_2$. Since every true split is one of the vectors searched, the minimum over the larger set can only be smaller or equal.
7. $\nu_2/2 \le \phi(G) \le \sqrt{2\nu_2}$ gives $0.01 \le \phi(G) \le 0.2$. No split has conductance below 1%, and some split, found by a sweep over the eigenvector, has conductance at most 20%.
8. k-means assigns points to the nearest center, so the boundary between two clusters is a straight line, and a ring cannot be separated from a ring around it by a line. Spectral clustering first builds a neighbor graph, in which each ring is a connected chain with few or no links to the other, and the bottom eigenvectors are nearly constant on each ring. It fails if the graph is built badly: a kernel width or neighbor count so large that the rings are strongly linked, or so small that a ring breaks into pieces.
9. $\pi_i = d_i / 2m$, proportional to degree. If the graph is bipartite, the walk alternates between the two sides and its distribution oscillates forever; this shows up as the eigenvalue $-1$ of $P$. The lazy walk, which stays in place with probability $1/2$, has eigenvalues in $[0, 1]$ and always converges on a connected graph.
10. They are an orthonormal basis in which the Laplacian, a discrete second derivative, is diagonal, and they are ordered by eigenvalue from smooth to oscillating, just as sines and cosines are ordered by frequency. On a path they are exactly sampled cosines. A low-pass filter multiplies the coefficients of high-eigenvalue eigenvectors by small factors and leaves the low ones nearly unchanged, which smooths the signal. Averaging each node with its neighbors is such a filter.
11. $H^{(l+1)} = \sigma(\hat{A}H^{(l)}W^{(l)})$ with $\hat{A} = \tilde{D}^{-1/2}(A + I)\tilde{D}^{-1/2}$. $\hat{A}H$ replaces each node's features with a degree-normalized average over itself and its neighbors, $W$ is a learned linear map shared by all nodes, and $\sigma$ is a nonlinearity. $\hat{A}$ has one eigenvalue equal to 1 and the rest strictly smaller in magnitude, so repeated multiplication keeps only the top eigenvector's component. All nodes' features converge to the same vector up to a degree scaling, and the differences a classifier needs disappear.
12. Node 2's value is the average of its neighbors: $(1 + (-1))/2 = 0$. For the resistance, the direct edge is 1 ohm and the route through node 2 is 2 ohms, in parallel: $1/(1 + 1/2) = 2/3$.
:::

## Further reading

- Daniel A. Spielman, [*Spectral and Algebraic Graph Theory*](https://www.cs.yale.edu/homes/spielman/sagt) (Yale, free book draft): the Laplacian, the quadratic form, Cheeger's inequality with proof, random walks, expanders and effective resistance, by one of the field's leading researchers.
- Ulrike von Luxburg, [A Tutorial on Spectral Clustering](https://arxiv.org/pdf/0711.0189) (arXiv; published in *Statistics and Computing*, 2007): the standard reference for the three Laplacians, the ratio cut and normalized cut derivations, the random-walk view and practical advice on building the graph.
- Jianbo Shi and Jitendra Malik, [Normalized Cuts and Image Segmentation](https://www.ri.cmu.edu/publications/normalized-cuts-and-image-segmentation) (IEEE Transactions on Pattern Analysis and Machine Intelligence, 2000): the paper that introduced normalized cut.
- Thomas N. Kipf and Max Welling, [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907) (arXiv 2016, ICLR 2017): the graph convolution layer and its derivation from spectral filters.
- Qimai Li, Zhichao Han and Xiao-Ming Wu, [Deeper Insights into Graph Convolutional Networks for Semi-Supervised Learning](https://arxiv.org/pdf/1801.07606) (arXiv, 2018): shows that graph convolution is Laplacian smoothing and analyzes over-smoothing.
