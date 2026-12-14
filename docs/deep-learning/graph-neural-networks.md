---
title: "Graph neural networks"
description: "Message passing on graphs from the ground up: GCN, GraphSAGE, GAT and GIN in NumPy, training traps, depth limits, the Weisfeiler-Leman bound and scale."
---

# Graph neural networks

A **graph neural network** (GNN) is a network whose input is a graph: a set of nodes with feature vectors and a set of edges saying which nodes are related. Every layer does the same thing: each node collects vectors from its neighbors, combines them, and updates its own vector. Stacking layers lets information travel further along the edges.

## Where this fits

The [previous chapter](./architectures) built three architectures by wiring an assumption about the data into the network: a CNN assumes a grid, an RNN assumes an order, and attention assumes a set whose elements may all need each other. Many datasets are none of these. A molecule is atoms joined by bonds. A citation network is papers joined by references. A road network, a social network and a table of users and the items they bought are all graphs, with no grid and no first element. A graph neural network is the architecture for that shape, and its built-in assumption is that a node's neighbors are the right place to look for context.

This chapter assumes you know how a graph is stored and searched, from [Graphs: BFS, DFS and grids](../dsa/graph-traversal), and how a layer, a loss and a gradient step work, from [Backpropagation](./backpropagation). It uses [attention](./architectures#attention) and the [residual connections](./architectures#residual-connections) from the previous chapter, and the normalization layers from [Optimizers, initialization, normalization and regularization](./training-techniques).

One part of the story is told elsewhere. [Spectral graph theory](../math/spectral-graph-theory#signals-on-graphs) derives the graph convolution layer as a low-pass filter in the eigenvector basis of the graph Laplacian, and explains over-smoothing as that filter applied too many times. This chapter does not repeat the derivation. It takes the other view of the same layer, the *spatial* one, where nodes pass messages along edges, and covers the models, how they are trained, where they break and how they are used.

## Graphs as data

A graph dataset has up to four parts.

- **Nodes with features.** Node $i$ carries a vector $\mathbf{x}_i$: an atom's element and charge, a paper's bag of words, a user's profile. Stacked as rows they form the matrix $X$ of shape $n \times d$.
- **Edges.** Either an **edge list** of pairs $(u, v)$ or an **adjacency matrix** $A$ with $A_{uv} = 1$ when the edge exists. These are the same [representations](../dsa/graph-traversal#representing-a-graph) used for traversal. Real graphs are sparse (the number of edges $m$ is far below $n^2$), so GNN code stores the edge list as two integer arrays, one for sources and one for destinations, and never builds the dense matrix.
- **Edge features** (optional). A bond's type, a road segment's length, the timestamp of a transaction.
- **Labels**, attached at one of three levels.

| Task level | The prediction is about | Examples |
|---|---|---|
| Node | one node | topic of a paper in a citation network, whether an account is fraudulent, speed on a road segment an hour from now |
| Edge (link) | a pair of nodes | will this user buy this item (recommendation), is this missing fact true (knowledge graph completion), do these two proteins interact |
| Graph | a whole graph | is this molecule toxic, what is its solubility, which class of circuit is this |

The level decides what comes after the GNN layers. All three use the same layers to turn node features into node **embeddings**, vectors that summarize each node together with its surroundings. A node task puts a classifier on each embedding. A link task scores a pair of embeddings. A graph task first pools all the embeddings into one vector.

The running example is a six-node graph, small enough to check by hand.

```python
import numpy as np

EDGES = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (3, 5)]
X_TOY = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.0], [0.0, 2.0], [1.0, -1.0]])


def to_adjacency(n, edges):
    A = np.zeros((n, n))
    for u, v in edges:
        A[u, v] = A[v, u] = 1.0
    return A


def to_directed(edges):
    """An undirected edge carries a message each way, so store it as two directed pairs."""
    e = np.array(edges)
    return np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]])


A_TOY = to_adjacency(6, EDGES)
SRC, DST = to_directed(EDGES)
assert len(SRC) == 2 * len(EDGES) == A_TOY.sum()
assert sorted(SRC[DST == 2]) == [0, 1, 3]          # the neighbors of node 2
```

## Why not flatten the adjacency matrix?

The obvious first attempt is to treat the graph as a vector: flatten $A$ and $X$, concatenate them, and feed the result to an MLP. This fails for a reason that shapes everything else in the chapter.

**A graph has no canonical node order.** The numbers 0 to 5 above are names, not positions. Call the nodes in a different order and you have the same graph, but a different matrix $A$ and a different matrix $X$. A graph with $n$ nodes has up to $n!$ such matrices, and an MLP treats each as an unrelated input. It would have to learn the same fact $n!$ times, and it would give different answers for the same molecule depending on which atom the file happened to list first. It also cannot handle graphs of different sizes.

A relabeling is a permutation. Write it as a permutation matrix $P$. The relabeled graph has features $PX$ and adjacency $PAP^{\top}$. Two properties say what a correct model must do.

- A function $g$ that outputs one value for the whole graph is **permutation invariant** when $g(PAP^{\top}, PX) = g(A, X)$: relabeling changes nothing.
- A function $f$ that outputs one vector per node is **permutation equivariant** when $f(PAP^{\top}, PX) = P\,f(A, X)$: relabeling the input relabels the output in the same way and changes nothing else.

These are the graph versions of the translation [equivariance of a convolution](./architectures#why-this-is-such-a-good-idea) and the invariance that pooling adds. The design rule is: every GNN layer is equivariant, and a graph-level output is made invariant by a final pooling step. A flattened MLP is neither.

```python
def relabel(edges, X, perm):
    """Rename node i to perm[i]."""
    new_X = np.zeros_like(X)
    new_X[perm] = X
    return [(int(perm[u]), int(perm[v])) for u, v in edges], new_X


toy_rng = np.random.default_rng(0)
PERM = toy_rng.permutation(6)
EDGES_P, X_P = relabel(EDGES, X_TOY, PERM)

flat_w = toy_rng.normal(size=6 * 6 + 6 * 2)        # a "model" that reads the flattened graph


def flat_model(A, X):
    return float(flat_w @ np.concatenate([A.ravel(), X.ravel()]))


# Same graph, two labelings, two different answers.
assert not np.isclose(flat_model(A_TOY, X_TOY), flat_model(to_adjacency(6, EDGES_P), X_P))
```

## Message passing: the one idea

What can a node compute that does not depend on how the nodes are numbered? It cannot say "my first neighbor", because there is no first. It can say "all my neighbors, taken together". That is the whole idea.

**Message passing** is one round of the following, done by every node at once:

1. **Message.** Each neighbor $j$ of node $i$ prepares a vector to send, computed from its current state (and possibly $i$'s state and the edge's features).
2. **Aggregate.** Node $i$ combines the incoming messages with a function that ignores their order.
3. **Update.** Node $i$ computes its new state from its old state and the aggregate.

In symbols, with $\mathbf{h}_i^{(l)}$ the state of node $i$ after layer $l$, $\mathbf{h}_i^{(0)} = \mathbf{x}_i$ and $N(i)$ the neighbors of $i$:

$$
\mathbf{h}_i^{(l+1)} = \operatorname{update}\!\left(\mathbf{h}_i^{(l)},\; \operatorname{aggregate}_{j \in N(i)}\, \operatorname{message}\!\left(\mathbf{h}_i^{(l)}, \mathbf{h}_j^{(l)}, \mathbf{e}_{ij}\right)\right)
$$

The message and update functions are small learned networks, often a single linear map. Their weights are shared by all nodes and all edges, the way a convolution kernel is shared by all positions. So the parameter count does not depend on the size of the graph, and the same trained layer runs on a graph of any size. Gilmer and colleagues (2017) named this form the message passing neural network and showed that several earlier models for molecules were instances of it.

<figure>
<svg viewBox="0 0 340 192" width="340" role="img" aria-label="A six-node graph. Arrows carry messages from nodes 0, 1 and 3 into node 2, which is drawn with a heavier outline. The other edges are faint.">
<defs><marker id="gnnMsgArr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
<g fill="none" stroke="currentColor" stroke-width="1" opacity="0.4">
<path d="M50 54 L50 116 M227 77.8 L278 47.2 M227 92.2 L278 122.8"/>
</g>
<g fill="none" stroke="currentColor" stroke-width="2">
<path d="M62.2 46.9 L116.1 77.2" marker-end="url(#gnnMsgArr)"/>
<path d="M62.2 123.1 L116.1 92.8" marker-end="url(#gnnMsgArr)"/>
<path d="M201 85 L147 85" marker-end="url(#gnnMsgArr)"/>
</g>
<g fill="none" stroke="currentColor" stroke-width="1.5">
<circle cx="50" cy="40" r="14"/><circle cx="50" cy="130" r="14"/><circle cx="215" cy="85" r="14"/><circle cx="290" cy="40" r="14"/><circle cx="290" cy="130" r="14"/>
<circle cx="130" cy="85" r="14" stroke-width="3.5"/>
</g>
<g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
<text x="50" y="45">0</text><text x="50" y="135">1</text><text x="130" y="90">2</text><text x="215" y="90">3</text><text x="290" y="45">4</text><text x="290" y="135">5</text>
<text x="170" y="168" font-size="12">node 2 aggregates the messages from 0, 1 and 3,</text>
<text x="170" y="185" font-size="12">then updates its own vector</text>
</g>
</svg>
<figcaption>One message-passing step, seen from node 2. Every other node does the same thing at the same time with the same weights.</figcaption>
</figure>

### Message passing in code: gather and scatter

With the edges stored as arrays `SRC` and `DST`, one round is three array operations. `H[SRC]` *gathers* the sender's state for every directed edge. A matrix multiply turns states into messages. Then the messages are *scattered* into their destination rows and added, which NumPy does with `np.add.at`. (Plain `out[DST] += messages` is wrong: when a destination repeats, NumPy keeps only one of the writes.)

```python
def aggregate(messages, dst, n, how="sum"):
    """Combine the messages arriving at each node. messages[e] goes to node dst[e]."""
    if how == "max":
        out = np.full((n, messages.shape[1]), -np.inf)
        np.maximum.at(out, dst, messages)
        return np.where(np.isinf(out), 0.0, out)          # nodes with no neighbors get zeros
    out = np.zeros((n, messages.shape[1]))
    np.add.at(out, dst, messages)                          # scatter-add
    if how == "mean":
        count = np.zeros(n)
        np.add.at(count, dst, 1.0)
        out = out / np.maximum(count, 1.0)[:, None]
    return out


def mp_layer(H, src, dst, W_self, W_nbr, how="sum"):
    messages = H[src] @ W_nbr                              # message: one per directed edge
    pooled = aggregate(messages, dst, len(H), how)         # aggregate: order does not matter
    return np.maximum(H @ W_self + pooled, 0.0)            # update: combine with own state, ReLU


# Node 2 has neighbors 0, 1, 3 with features (1, 0), (0, 1), (2, 0).
assert np.allclose(aggregate(X_TOY[SRC], DST, 6, "sum")[2], [3.0, 1.0])
assert np.allclose(aggregate(X_TOY[SRC], DST, 6, "mean")[2], [1.0, 1 / 3])
assert np.allclose(aggregate(X_TOY[SRC], DST, 6, "max")[2], [2.0, 1.0])
```

A layer costs $O(m \cdot d)$ time for the gather and scatter plus $O(n \cdot d^2)$ for the linear maps, and $O(m \cdot d)$ memory for the messages. Nothing is quadratic in the number of nodes.

Now the two properties from the previous section can be checked. The layer is equivariant, and summing its output over nodes (a **readout**) is invariant.

```python
W_SELF, W_NBR = toy_rng.normal(size=(2, 4)), toy_rng.normal(size=(2, 4))
SRC_P, DST_P = to_directed(EDGES_P)

for how in ["sum", "mean", "max"]:
    out = mp_layer(X_TOY, SRC, DST, W_SELF, W_NBR, how)
    out_p = mp_layer(X_P, SRC_P, DST_P, W_SELF, W_NBR, how)
    assert np.allclose(out_p[PERM], out)                   # equivariant: rows move with the labels
    assert np.allclose(out_p.sum(axis=0), out.sum(axis=0)) # sum readout: invariant
```

### The aggregator must ignore order, and the choice matters

The aggregate step receives a bag of vectors with no order and a size that varies from node to node. Any function used there has to give the same answer for every ordering, or the layer stops being equivariant. Sum, mean and max all qualify. They are not interchangeable, because each throws away different information about the bag (strictly a *multiset*, since the same vector can appear more than once).

Take a node whose neighbors all carry one of two feature vectors, $a$ or $b$.

| Neighbor multiset | Sum | Mean | Max |
|---|---|---|---|
| $\{a, b\}$ | $a + b$ | $(a+b)/2$ | $\max(a, b)$ |
| $\{a, a, b, b\}$ | $2a + 2b$ | $(a+b)/2$ | $\max(a, b)$ |
| $\{a, a, b\}$ | $2a + b$ | $(2a+b)/3$ | $\max(a, b)$ |

- **Mean** sees proportions. It cannot tell the first row from the second: doubling every neighbor changes nothing. It answers "what is the typical neighbor like?"
- **Max** sees which distinct values are present. It cannot tell any of the three rows apart. It answers "is there at least one neighbor with this property?"
- **Sum** keeps the counts, so it separates all three. It answers "how much of each kind of neighbor is there?"

```python
va, vb = np.array([1.0, 0.0]), np.array([0.0, 1.0])
bags = [np.array([va, vb]), np.array([va, va, vb, vb]), np.array([va, va, vb])]
means = [b.mean(axis=0) for b in bags]
maxes = [b.max(axis=0) for b in bags]
sums = [b.sum(axis=0) for b in bags]
assert np.allclose(means[0], means[1]) and not np.allclose(means[0], means[2])
assert np.allclose(maxes[0], maxes[1]) and np.allclose(maxes[0], maxes[2])
assert not np.allclose(sums[0], sums[1]) and not np.allclose(sums[0], sums[2])
```

Sum is the most discriminating, which matters for the expressive power results later. It is also the least stable: a node with 10,000 neighbors produces an aggregate 10,000 times larger than a node with one, so sum-based models need normalization and are sensitive to degree shifts between training and deployment. Mean is the usual default when neighbors are noisy samples of some local property, as in social and citation graphs. Sum is the usual default for molecules, where the count of each kind of neighbor is the chemistry.

### k layers see k hops

After one layer, a node's state depends on itself and its neighbors. After two, its neighbors have already absorbed *their* neighbors, so the node now depends on everything within two hops. In general, **the output of a $k$-layer GNN at node $i$ depends only on the nodes within $k$ hops of $i$**, which are the nodes that [breadth-first search](../dsa/graph-traversal#breadth-first-search) reaches in its first $k$ levels. That set is the node's **receptive field**, by analogy with the patch of pixels that a unit in a CNN can see.

<figure>
<svg viewBox="0 0 340 182" width="340" role="img" aria-label="The same six-node graph with node 4 as the target. Node 3 is reached after one layer, nodes 2 and 5 after two layers, and nodes 0 and 1 after three layers. Nodes are shaded more lightly the further they are from the target.">
<g fill="none" stroke="currentColor" stroke-width="1.5">
<path d="M50 64 L50 126 M62.2 56.9 L117.8 88.1 M62.2 133.1 L117.8 101.9 M144 95 L201 95 M227 87.8 L278 57.2 M227 102.2 L278 132.8"/>
</g>
<g fill="currentColor" stroke="none">
<circle cx="290" cy="50" r="14" fill-opacity="0.85"/><circle cx="215" cy="95" r="14" fill-opacity="0.5"/><circle cx="130" cy="95" r="14" fill-opacity="0.25"/><circle cx="290" cy="140" r="14" fill-opacity="0.25"/><circle cx="50" cy="50" r="14" fill-opacity="0.08"/><circle cx="50" cy="140" r="14" fill-opacity="0.08"/>
</g>
<g fill="none" stroke="currentColor" stroke-width="1.5">
<circle cx="50" cy="50" r="14"/><circle cx="50" cy="140" r="14"/><circle cx="130" cy="95" r="14"/><circle cx="215" cy="95" r="14"/><circle cx="290" cy="50" r="14"/><circle cx="290" cy="140" r="14"/>
</g>
<g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
<text x="50" y="28">3 layers</text><text x="50" y="172">3 layers</text><text x="130" y="127">2 layers</text><text x="215" y="127">1 layer</text><text x="290" y="28">target</text><text x="290" y="172">2 layers</text>
</g>
</svg>
<figcaption>The receptive field of the target node grows by one hop per layer. Each label says how many layers are needed before that node can influence the target.</figcaption>
</figure>

The check below changes one node's input feature and records which outputs move. They are exactly the nodes within $k$ hops.

```python
from collections import deque


def hop_distances(n, edges, start):
    """BFS levels from start. O(n + m). Unreachable nodes get -1."""
    nbrs = [[] for _ in range(n)]
    for u, v in edges:
        nbrs[u].append(v)
        nbrs[v].append(u)
    dist = [-1] * n
    dist[start] = 0
    queue = deque([start])
    while queue:
        u = queue.popleft()
        for v in nbrs[u]:
            if dist[v] == -1:
                dist[v] = dist[u] + 1
                queue.append(v)
    return np.array(dist)


def run_layers(X, src, dst, weights):
    H = X
    for W_s, W_n in weights:
        H = mp_layer(H, src, dst, W_s, W_n)
    return H


assert list(hop_distances(6, EDGES, 4)) == [3, 3, 2, 1, 0, 2]

square = np.abs(toy_rng.normal(size=(3, 2, 2, 2)))           # three layers of positive 2 x 2 weights
bumped = X_TOY.copy()
bumped[4] += 1.0                                             # perturb node 4 only
for k in [1, 2, 3]:
    layers = [(square[l, 0], square[l, 1]) for l in range(k)]
    moved = np.abs(run_layers(bumped, SRC, DST, layers) - run_layers(X_TOY, SRC, DST, layers)).sum(axis=1) > 0
    assert np.array_equal(moved, hop_distances(6, EDGES, 4) <= k)
```

This sets the first design decision. The number of layers is the distance over which the model can relate two nodes. If a label depends on something four hops away, a two-layer model cannot learn it, whatever its width.

## The standard layers

Four layers account for most GNNs in use. Each is the general form with a particular message, aggregator and update.

| Layer | Message from $j$ | Aggregate | What it adds |
|---|---|---|---|
| GCN | $W\mathbf{h}_j$, scaled by $1/\sqrt{d_i d_j}$ | sum, self included | the simplest useful layer |
| GraphSAGE | $\mathbf{h}_j$ | mean (or max) over a *sample* | separate self weights, sampling, unseen nodes |
| GAT | $W\mathbf{h}_j$, scaled by a learned $\alpha_{ij}$ | sum, self included | the node chooses whom to listen to |
| GIN | $\mathbf{h}_j$ | sum | an MLP update, maximal discriminating power |

### GCN: a degree-normalized average

The **graph convolutional network** (Kipf and Welling, ICLR 2017) first adds a self-loop to every node, so a node hears itself along with its neighbors, and then computes

$$
\mathbf{h}_i' = \sigma\!\left(\sum_{j \in N(i) \cup \{i\}} \frac{1}{\sqrt{\tilde{d}_i\,\tilde{d}_j}}\; W\mathbf{h}_j\right),
$$

where $\tilde{d}_i$ is the degree of $i$ counting the self-loop. In matrix form this is $H' = \sigma(\hat{A} H W)$ with $\hat{A} = \tilde{D}^{-1/2}(A + I)\tilde{D}^{-1/2}$.

Dividing by $\tilde{d}_i$ alone would give a plain mean over the neighborhood. The symmetric version divides by $\sqrt{\tilde{d}_i}$ on the receiving side and $\sqrt{\tilde{d}_j}$ on the sending side, so a message from a hub with thousands of neighbors is scaled down: a hub says the same thing to everyone, and its message carries little information about any one of them. Where that particular normalization comes from, and why it keeps the layer's eigenvalues in a safe range, is the subject of [the normalized Laplacians](../math/spectral-graph-theory#the-normalized-laplacians) and [graph neural networks as learned filters](../math/spectral-graph-theory#graph-neural-networks-as-learned-filters). The self-loop matters for a plain reason: without it, a node's new state would not depend on its own old state at all.

```python
def gcn_layer(H, src, dst, W):
    n = len(H)
    loops = np.arange(n)
    s, d = np.concatenate([src, loops]), np.concatenate([dst, loops])   # add self-loops
    deg = np.zeros(n)
    np.add.at(deg, d, 1.0)
    coef = 1.0 / np.sqrt(deg[s] * deg[d])                               # one coefficient per edge
    out = np.zeros((n, W.shape[1]))
    np.add.at(out, d, coef[:, None] * (H[s] @ W))
    return np.maximum(out, 0.0)


def gcn_norm(A):
    A_tilde = A + np.eye(len(A))
    s = 1.0 / np.sqrt(A_tilde.sum(axis=1))
    return s[:, None] * A_tilde * s[None, :]


W_GCN = toy_rng.normal(size=(2, 3))
assert np.allclose(gcn_layer(X_TOY, SRC, DST, W_GCN), np.maximum(gcn_norm(A_TOY) @ X_TOY @ W_GCN, 0.0))
```

The edge-array version is how libraries implement the layer on large sparse graphs. The matrix version is convenient for small graphs and analysis, and the rest of the chapter uses whichever is clearer.

A GCN has two limits that the next layers address. It uses one weight matrix for both the node's own state and its neighbors', so it cannot treat "what I am" differently from "what surrounds me". And its weights on neighbors are fixed by the degrees, not learned.

### GraphSAGE: sample, aggregate, and handle new nodes

**GraphSAGE** (Hamilton, Ying and Leskovec, NeurIPS 2017; the name is short for "sample and aggregate") changes three things.

1. **Separate self and neighbor transforms.** The paper concatenates the node's own state with the aggregate of its neighbors and applies one linear map to the pair, which is the same as two matrices:
$$
\mathbf{h}_i' = \sigma\!\left(W_{\text{self}}\,\mathbf{h}_i + W_{\text{nbr}} \cdot \operatorname{mean}_{j \in S(i)} \mathbf{h}_j\right)
$$
2. **Sampled neighborhoods.** $S(i)$ is a fixed-size random sample of the neighbors, redrawn each time. A node with a million followers costs the same as a node with ten. The mean of a sample is an unbiased estimate of the mean of all neighbors, so training sees a noisy version of the full layer.
3. **Inductive use.** The paper's framing is that earlier node-embedding methods learned one free vector per node, so a node that arrived after training had no embedding. GraphSAGE learns the *function* that maps a neighborhood's features to an embedding. A new node, or a whole new graph, gets embeddings by running that function. Any GNN with shared weights and feature inputs can do this; GraphSAGE made it the point and showed it working on graphs unseen during training.

```python
def sample_neighbors(nbrs, fanout, rng):
    """For every node keep at most `fanout` random neighbors. Returns directed (src, dst) arrays."""
    src, dst = [], []
    for i, cand in enumerate(nbrs):
        keep = cand if len(cand) <= fanout else rng.choice(cand, size=fanout, replace=False)
        src.extend(int(j) for j in keep)
        dst.extend([i] * len(keep))
    return np.array(src, dtype=int), np.array(dst, dtype=int)


def sage_layer(H, src, dst, W_self, W_nbr):
    return np.maximum(H @ W_self + aggregate(H[src], dst, len(H), "mean") @ W_nbr, 0.0)


def neighbor_lists(n, edges):
    nbrs = [[] for _ in range(n)]
    for u, v in edges:
        nbrs[u].append(v)
        nbrs[v].append(u)
    return nbrs


NBRS_TOY = neighbor_lists(6, EDGES)
s_all, d_all = sample_neighbors(NBRS_TOY, fanout=10, rng=toy_rng)     # fanout above every degree
assert np.allclose(sage_layer(X_TOY, s_all, d_all, W_SELF, W_NBR), sage_layer(X_TOY, SRC, DST, W_SELF, W_NBR))
s_two, d_two = sample_neighbors(NBRS_TOY, fanout=2, rng=toy_rng)
assert np.bincount(d_two, minlength=6).max() == 2                    # nobody listens to more than 2

# Inductive use: node 6 arrives after "training", attached to nodes 4 and 5. Same weights, no retraining.
src7, dst7 = to_directed(EDGES + [(6, 4), (6, 5)])
X7 = np.vstack([X_TOY, [[0.5, 0.5]]])
emb7 = sage_layer(X7, src7, dst7, W_SELF, W_NBR)
assert emb7.shape == (7, 4)
assert np.allclose(emb7[:3], sage_layer(X_TOY, SRC, DST, W_SELF, W_NBR)[:3])   # far-away nodes unchanged
```

### GAT: let the node choose whom to listen to

In a GCN, how much node $i$ listens to neighbor $j$ is set by their degrees. A **graph attention network** (Veličković and colleagues, ICLR 2018) learns it from the two nodes' features. For each edge it computes a score, turns the scores of one node's neighbors into weights with a softmax, and takes the weighted sum:

$$
e_{ij} = \operatorname{LeakyReLU}\!\left(\mathbf{a}^{\top}\,[\,W\mathbf{h}_i \,\Vert\, W\mathbf{h}_j\,]\right), \qquad
\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k \in N(i) \cup \{i\}} \exp(e_{ik})}, \qquad
\mathbf{h}_i' = \sigma\!\left(\sum_{j \in N(i) \cup \{i\}} \alpha_{ij}\, W\mathbf{h}_j\right)
$$

Here $\Vert$ is concatenation and $\mathbf{a}$ is a learned vector. As in a transformer, several independent heads are usually run and concatenated.

This is the [self-attention](./architectures#self-attention) of the previous chapter with one restriction and one substitution. The restriction is a mask: the softmax runs over the node's neighbors only, not over all nodes (the paper calls it masked self-attention). The substitution is the scoring function: a transformer takes the dot product of a query projection and a key projection, and GAT applies a small additive network to the concatenated pair. Everything else, weights that sum to one and a weighted average of transformed values, is the same. [Transformers in detail](../llms/transformers#multi-head-attention) covers the multi-head machinery.

```python
def segment_softmax(scores, dst, n):
    """Softmax over the edges that share a destination node."""
    top = np.full(n, -np.inf)
    np.maximum.at(top, dst, scores)
    expd = np.exp(scores - top[dst])                 # subtract each group's max for stability
    total = np.zeros(n)
    np.add.at(total, dst, expd)
    return expd / total[dst]


def gat_layer(H, src, dst, W, a_dst, a_src, return_attention=False):
    n = len(H)
    loops = np.arange(n)
    s, d = np.concatenate([src, loops]), np.concatenate([dst, loops])
    Z = H @ W
    raw = Z[d] @ a_dst + Z[s] @ a_src                # a^T [z_i || z_j], split into its two halves
    alpha = segment_softmax(np.where(raw > 0, raw, 0.2 * raw), d, n)
    out = np.zeros_like(Z)
    np.add.at(out, d, alpha[:, None] * Z[s])
    return (np.maximum(out, 0.0), alpha, s, d) if return_attention else np.maximum(out, 0.0)


W_GAT = toy_rng.normal(size=(2, 4))
a_dst, a_src = toy_rng.normal(size=4), toy_rng.normal(size=4)
gat_out, alpha, gs, gd = gat_layer(X_TOY, SRC, DST, W_GAT, a_dst, a_src, return_attention=True)
assert np.allclose(np.bincount(gd, weights=alpha), 1.0)              # each node's weights sum to 1
assert np.allclose(gat_layer(X_P, SRC_P, DST_P, W_GAT, a_dst, a_src)[PERM], gat_out)   # equivariant

# With a = 0 every score ties, and attention collapses to a plain mean over neighbors and self.
zero = np.zeros(4)
plain_mean = (A_TOY + np.eye(6)) / (A_TOY.sum(axis=1) + 1)[:, None]
assert np.allclose(gat_layer(X_TOY, SRC, DST, W_GAT, zero, zero), np.maximum(plain_mean @ X_TOY @ W_GAT, 0.0))
```

The scoring function has a weakness worth knowing. Because $\mathbf{a}^{\top}[\mathbf{z}_i \Vert \mathbf{z}_j]$ splits into a term that depends only on $i$ plus a term that depends only on $j$, and LeakyReLU is increasing, every node ranks a shared set of candidates in the same order. The receiving node can change how *sharp* its attention is, but not who comes first. Brody, Alon and Yahav (ICLR 2022) named this static attention and fixed it in GATv2 by applying the nonlinearity before the vector $\mathbf{a}$, which lets the ranking depend on the receiver at the same parameter cost.

```python
full_src, full_dst = to_directed([(u, v) for u in range(6) for v in range(u + 1, 6)])   # complete graph
_, alpha_full, fs, fd = gat_layer(X_TOY, full_src, full_dst, W_GAT, a_dst, a_src, return_attention=True)
favorite = [int(fs[fd == i][np.argmax(alpha_full[fd == i])]) for i in range(6)]
assert len(set(favorite)) == 1          # all six nodes attend most to the same node
```

### GIN: sum, then an MLP

The **graph isomorphism network** (Xu, Hu, Leskovec and Jegelka, ICLR 2019) came out of asking which choices lose no information. Its answer: aggregate with a sum, because sum keeps the counts, and update with an MLP, because a single linear layer followed by a ReLU cannot represent every function of that sum.

$$
\mathbf{h}_i' = \operatorname{MLP}\!\left((1 + \epsilon)\,\mathbf{h}_i + \sum_{j \in N(i)} \mathbf{h}_j\right)
$$

The scalar $\epsilon$ (learned or fixed at 0) lets the node weigh itself differently from its neighbors.

```python
def gin_layer(H, src, dst, W1, W2, eps=0.0):
    pooled = (1.0 + eps) * H + aggregate(H[src], dst, len(H), "sum")
    return np.maximum(np.maximum(pooled @ W1, 0.0) @ W2, 0.0)        # a two-layer MLP


GIN_W1, GIN_W2 = toy_rng.normal(size=(2, 8)), toy_rng.normal(size=(8, 4))
assert np.allclose(gin_layer(X_P, SRC_P, DST_P, GIN_W1, GIN_W2)[PERM], gin_layer(X_TOY, SRC, DST, GIN_W1, GIN_W2))
```

GIN is the usual starting point for molecules and other graph-level tasks where structure carries the label. The section on expressive power below says exactly what "loses no information" means.

## Predicting for a whole graph

A graph-level task needs one vector for the whole graph, whatever its size. The step that produces it is called the **readout** (or global pooling), and it has the same constraint as the aggregator: it must be permutation invariant.

- **Sum, mean or max** over all node embeddings. The same tradeoffs apply. Sum keeps the size of the graph (a molecule with twice the atoms gets a larger vector), mean removes it, max keeps only the strongest signal per feature. For properties that add up over the parts, like a molecule's mass or energy, sum is the natural fit.
- **Attention readout.** Score each node with a small learned function, softmax the scores over the graph, and take the weighted sum. The model learns which nodes matter for the label, such as the functional group that makes a molecule reactive.

```python
def attention_readout(H, q):
    scores = H @ q
    weights = np.exp(scores - scores.max())
    weights = weights / weights.sum()
    return weights @ H


readout_q = toy_rng.normal(size=4)
H_toy = gin_layer(X_TOY, SRC, DST, GIN_W1, GIN_W2)
H_toy_p = gin_layer(X_P, SRC_P, DST_P, GIN_W1, GIN_W2)
assert np.allclose(attention_readout(H_toy, readout_q), attention_readout(H_toy_p, readout_q))
```

**Virtual nodes.** A readout applied after the last layer is the only moment when distant parts of the graph meet. A **virtual node** is an extra node connected to every real node. It takes part in message passing like any other, so in each layer it gathers a summary of the whole graph and broadcasts it back. Any two nodes are now at most two hops apart, at the cost of $n$ extra edges. Gilmer and colleagues used the same device under the name master node.

```python
path10 = [(i, i + 1) for i in range(9)]
assert hop_distances(10, path10, 0).max() == 9
with_virtual = path10 + [(i, 10) for i in range(10)]                 # node 10 touches everyone
assert hop_distances(11, with_virtual, 0).max() == 2
```

**Hierarchical pooling.** A CNN shrinks its feature map in stages. The graph version groups nodes into clusters, replaces each cluster by one super-node, and continues message passing on the smaller graph. The clusters can come from a fixed [clustering](../ml/clustering) of the graph or be learned: DiffPool (Ying and colleagues, NeurIPS 2018) has a second GNN output a soft assignment of nodes to clusters at each stage. A plain readout is the baseline it has to beat.

## Training setups and their traps

The layers are ordinary differentiable functions, so training is [backpropagation](./backpropagation) with the optimizers of [the training chapter](./training-techniques). What is different about graphs is how the data is divided: the examples are connected to each other, and that breaks habits formed on independent rows.

### Transductive and inductive

- In a **transductive** setup there is one fixed graph. All nodes and edges are visible during training, including the test nodes and their features. Only the test nodes' *labels* are hidden. The model is asked to fill in labels on the graph it was trained on. Classifying the unlabeled papers of a citation network is the standard example.
- In an **inductive** setup the model must work on nodes or whole graphs it never saw: a new user tomorrow, a new molecule. Test nodes and their edges are removed from the training graph.

Transductive training is not cheating: using unlabeled data is what semi-supervised learning means. But if the deployed system will face new nodes, a transductive score overstates what you will get.

### A small GCN trained end to end

The dataset is a **stochastic block model**: two communities of 60 nodes, where two nodes in the same community are linked with probability 0.12 and two nodes in different communities with probability 0.01. Each node has eight noisy features, of which one carries a weak class signal. Only eight nodes per class are labeled. The two-layer GCN is $Z = \hat{A}\,\operatorname{ReLU}(\hat{A} X W_1)\,W_2$, trained full-batch with the gradients written out by hand.

```python
def stochastic_block_model(sizes, p_in, p_out, rng):
    labels = np.repeat(np.arange(len(sizes)), sizes)
    n = len(labels)
    prob = np.where(labels[:, None] == labels[None, :], p_in, p_out)
    upper = np.triu(rng.random((n, n)) < prob, k=1)
    return [(int(u), int(v)) for u, v in zip(*np.nonzero(upper))], labels


def softmax_rows(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def fit_softmax(F, y, mask, steps=300, lr=0.5, l2=1e-3):
    """Multinomial logistic regression on the rows where mask is 1."""
    W = np.zeros((F.shape[1], y.max() + 1))
    Y = np.eye(y.max() + 1)[y]
    for _ in range(steps):
        G = (softmax_rows(F @ W) - Y) * mask[:, None] / mask.sum()
        W -= lr * (F.T @ G + l2 * W)
    return W


def train_gcn(A_hat, X, y, mask, hidden=16, steps=300, lr=0.5, l2=1e-3, seed=0):
    rng = np.random.default_rng(seed)
    classes = y.max() + 1
    W1 = rng.normal(0, np.sqrt(2 / X.shape[1]), (X.shape[1], hidden))
    W2 = np.zeros((hidden, classes))
    Y = np.eye(classes)[y]
    AX = A_hat @ X                                        # constant, so computed once
    for _ in range(steps):
        H = np.maximum(AX @ W1, 0.0)
        AH = A_hat @ H
        dZ = (softmax_rows(AH @ W2) - Y) * mask[:, None] / mask.sum()   # loss on labeled nodes only
        dH = (A_hat.T @ dZ @ W2.T) * (H > 0)
        W2 -= lr * (AH.T @ dZ + l2 * W2)
        W1 -= lr * (AX.T @ dH + l2 * W1)
    return lambda A_new, X_new: (A_new @ np.maximum(A_new @ X_new @ W1, 0.0) @ W2).argmax(axis=1)


sbm_rng = np.random.default_rng(0)
SBM_EDGES, SBM_Y = stochastic_block_model([60, 60], 0.12, 0.01, sbm_rng)
SBM_A = to_adjacency(120, SBM_EDGES)
SBM_X = sbm_rng.normal(size=(120, 8))
SBM_X[:, 0] += 0.8 * (2 * SBM_Y - 1)                      # one weakly informative feature
TRAIN = np.zeros(120)
TRAIN[np.concatenate([sbm_rng.choice(60, 8, replace=False), 60 + sbm_rng.choice(60, 8, replace=False)])] = 1
TEST = TRAIN == 0
SBM_AHAT = gcn_norm(SBM_A)


def heldout_accuracy(pred):
    return float((pred[TEST] == SBM_Y[TEST]).mean())


acc_features = heldout_accuracy((SBM_X @ fit_softmax(SBM_X, SBM_Y, TRAIN)).argmax(axis=1))
acc_gcn = heldout_accuracy(train_gcn(SBM_AHAT, SBM_X, SBM_Y, TRAIN)(SBM_AHAT, SBM_X))
assert acc_features < 0.85 and acc_gcn > 0.97
```

A classifier that sees only each node's own features gets 82% of the 104 unlabeled nodes right. The GCN gets 99%. The gain has a simple source: averaging a noisy feature over a dozen neighbors who mostly share your class shrinks the noise, and two layers average over neighbors of neighbors. Note where the labels enter. The forward pass runs on *all* nodes, labeled or not, and the loss is taken on the 16 labeled ones. That is the transductive setup in code.

### Mini-batches and the neighborhood explosion

Full-batch training keeps every node's activations for every layer in memory. That works for 120 nodes or a few hundred thousand, and not for a billion.

The natural fix, a mini-batch of nodes, runs into a problem that independent data does not have. To compute a $k$-layer output for one node you need its whole $k$-hop neighborhood. If the average degree is $d$, that is roughly $d^k$ nodes: with $d = 50$ and three layers, $50^3 = 125{,}000$ nodes to produce *one* prediction, and a batch of a thousand targets pulls in most of the graph. This is the **neighborhood explosion**.

**Neighbor sampling**, introduced with GraphSAGE, caps the growth. At each layer keep at most a fixed number of sampled neighbors per node, the **fan-out**. With fan-outs $f_1, f_2$ a target node needs at most $1 + f_1 + f_1 f_2$ nodes, a bound that does not depend on the graph.

```python
def computation_nodes(nbrs, target, fanouts, rng):
    """Nodes needed to compute one target's output with sampled neighborhoods, one hop per layer."""
    needed, frontier = {target}, {target}
    for fanout in fanouts:
        nxt = set()
        for u in frontier:
            cand = nbrs[u]
            keep = cand if len(cand) <= fanout else rng.choice(cand, size=fanout, replace=False)
            nxt.update(int(v) for v in keep)
        needed |= nxt
        frontier = nxt
    return needed


SBM_NBRS = neighbor_lists(120, SBM_EDGES)
full_3hop = int((hop_distances(120, SBM_EDGES, 0) <= 3).sum())
sampled = computation_nodes(SBM_NBRS, 0, [3, 3, 3], np.random.default_rng(1))
assert full_3hop == 94                                   # three hops reach 94 of the 120 nodes
assert len(sampled) <= 1 + 3 + 9 + 27 and len(sampled) < full_3hop / 2
```

Sampling trades memory for noise: each step sees a random thinning of every neighborhood, so the gradient is a noisier estimate. Fan-outs between 5 and 25 per layer and two or three layers are common. At prediction time you can sample again (fast, slightly random) or compute exact embeddings layer by layer over the whole graph offline.

### Link prediction and negative sampling

For a link task the model produces node embeddings with any of the layers above, and a small **decoder** scores a pair, most simply by the dot product $s(u, v) = \mathbf{z}_u \cdot \mathbf{z}_v$. This is the [two-tower](../ml/recommender-systems#two-tower-retrieval-models) shape from recommender systems, where both towers are the same GNN. A user-item table is a bipartite graph, and [matrix factorization](../ml/recommender-systems#matrix-factorization) is the special case with no message passing at all.

The graph supplies only positives: the edges that exist. Training needs pairs that should score low as well, so **negative sampling** draws node pairs that are not edges and trains the model to score real edges above them, with a binary cross-entropy or a [contrastive](./representation-learning#contrastive-learning) loss. Uniformly random negatives are easy (a random pair of users is obviously unrelated), so strong systems mix in *hard* negatives that are close but wrong.

The trap specific to link prediction is that the label is part of the input. If the edge $(u, v)$ you are asking the model to predict is also present in the graph used for message passing, the model can read the answer off the structure. The fix is to split the edges into roles:

- **message edges**, which the GNN passes messages along;
- **supervision edges**, held out of message passing, which the loss is computed on;
- validation and test edges, hidden from both.

```python
def auc(pos_scores, neg_scores):
    """Probability that a random positive outranks a random negative (ties count half). O(P * N)."""
    diff = np.asarray(pos_scores)[:, None] - np.asarray(neg_scores)[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def sample_negatives(n, existing, count, rng):
    negatives = set()
    while len(negatives) < count:
        u, v = (int(x) for x in rng.integers(0, n, size=2))
        if u != v and (min(u, v), max(u, v)) not in existing:
            negatives.add((min(u, v), max(u, v)))
    return sorted(negatives)


lp_rng = np.random.default_rng(3)
order = lp_rng.permutation(len(SBM_EDGES))
held_out = [SBM_EDGES[i] for i in order[:80]]             # test positives
message_edges = [SBM_EDGES[i] for i in order[80:]]
negatives = sample_negatives(120, set(SBM_EDGES), 80, lp_rng)
A_message = to_adjacency(120, message_edges)


def structure_score(A, pairs):
    """A structural heuristic: 'is there an edge', plus counts of 2-step and 3-step paths."""
    paths = A @ A + 0.1 * (A @ A @ A)
    return [100 * A[u, v] + paths[u, v] for u, v in pairs]


leaky = auc(structure_score(SBM_A, held_out), structure_score(SBM_A, negatives))
honest = auc(structure_score(A_message, held_out), structure_score(A_message, negatives))
assert leaky == 1.0                                       # test edges left in the graph: perfect and worthless
assert 0.55 < honest < 0.75                               # short paths alone, no leak
```

With the test edges left in the message graph the score is a perfect 1.0, which measures nothing. With them removed, the same heuristic gives an honest AUC of about 0.64 on this sparse graph. A GNN leaks in exactly the same way, less visibly.

### Splits that leak

A random split of rows is safe when rows are independent. Nodes are not.

- **Edges between train and test nodes.** In an inductive evaluation, a test node that keeps its edges into the training graph has shaped the training nodes' embeddings, and can be recognized through them. Remove test nodes *and all their edges* from the training graph.
- **Labels as features.** Feeding neighbors' labels in as input features is a legitimate and strong technique, but only with the labels of training nodes, and never a node's own label.
- **Temporal leakage.** Most real graphs grow over time. A random split lets the model train on edges and nodes from the future of its test examples: the citation that has not happened yet, the fraud ring's later transactions. Split by time, with training before a cutoff and testing after, and build each example's neighborhood only from edges that existed at that moment. This is the same rule as [time-based splits](../ml/time-series#time-based-splits-and-rolling-origin-backtesting) for time series.
- **Near-duplicates across the split.** In molecular datasets, a random split puts close relatives of a test molecule in training. Grouping molecules by their core structure and keeping each group on one side gives a harder and more honest test. The Open Graph Benchmark (Hu and colleagues, 2020) was built around such application-specific splits, and its authors reported that generalizing under them is a significant challenge for current models.

## What goes wrong with depth

Image networks got better as they got deeper. Message-passing networks mostly do not: two to four layers is typical, and plain stacks get worse beyond that. Two different failures are responsible, and they call for different fixes.

### Over-smoothing

Each layer replaces a node's state by an average over its neighborhood. Average repeatedly and the states of nearby nodes grow alike, then the states of all nodes in a connected graph grow alike, until nothing distinguishes one node from another. This is **over-smoothing**. Li, Han and Wu (AAAI 2018) described the graph convolution as a form of Laplacian smoothing and raised the concern for deep stacks. [Spectral graph theory](../math/spectral-graph-theory#over-smoothing) gives the exact account for the linear propagation: every component of the features except the smoothest decays geometrically, at a rate set by the graph's spectral gap, for the same reason a [random walk](../math/spectral-graph-theory#random-walks-on-graphs) forgets where it started.

The demonstration here includes what that analysis leaves out: a random weight matrix and a nonlinearity at every layer. It runs on the two-community graph from the training section and tracks two numbers. The **class gap** is the distance between the two communities' average feature vectors, relative to the typical size of a feature vector: the signal a classifier needs. The **node variation** is how far the nodes are from their common mean: zero when all nodes are identical.

```python
def class_gap(H, y):
    return float(np.linalg.norm(H[y == 0].mean(axis=0) - H[y == 1].mean(axis=0)) / np.sqrt((H ** 2).sum(axis=1).mean()))


def node_variation(H):
    return float(np.linalg.norm(H - H.mean(axis=0)) / np.linalg.norm(H))


def deep_stack(P, X, y, depth, alpha=0.0, seed=0):
    """depth mean-aggregation layers with random orthogonal weights and tanh.

    alpha mixes the input features back in at every layer. Returns (class gap, node variation) per depth.
    """
    rng = np.random.default_rng(seed)
    H, history = X, [(class_gap(X, y), node_variation(X))]
    for _ in range(depth):
        W = np.linalg.qr(rng.normal(size=(X.shape[1], X.shape[1])))[0]
        H = (1 - alpha) * np.tanh(P @ H @ W) + alpha * X
        history.append((class_gap(H, y), node_variation(H)))
    return history


SBM_P = (SBM_A + np.eye(120)) / (SBM_A.sum(axis=1) + 1)[:, None]      # row-normalized: a plain mean
plain = deep_stack(SBM_P, SBM_X, SBM_Y, 64)
kept = deep_stack(SBM_P, SBM_X, SBM_Y, 64, alpha=0.2)
assert plain[4][0] > 2.5 * plain[0][0]                    # a few layers help: the gap nearly triples
assert plain[32][0] < 0.5 * plain[0][0]                   # many layers hurt
assert plain[64][0] < 0.02 and plain[64][1] < 0.02        # at 64 the nodes are all but identical
assert kept[64][0] > 0.9 * kept[0][0] and kept[64][1] > 0.9   # mixing the input back in prevents collapse
```

| Layers | 0 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| Class gap, plain stack | 0.58 | 1.55 | 1.73 | 1.61 | 1.09 | 0.27 | 0.01 |

The first few layers *help*. Averaging within a community cancels the per-node noise, so the two communities pull apart and the gap triples by layer 4. This is the denoising that made the trained GCN work. Then the slower process takes over: the few edges between the communities keep mixing them, the gap shrinks, and by layer 64 all 120 nodes carry essentially the same vector. No classifier on top can separate them. Smoothing is the mechanism of a GNN and over-smoothing is the same mechanism run past its useful point, and where that point lies depends on how well separated the graph's communities are.

The fixes all give a node a way to keep something that has not been averaged.

- **Residual connections**, as in [ResNets](./architectures#residual-connections): add the layer's input to its output. The second run above uses a variant that mixes the *original* features back in at every layer. At depth 64 its class gap is where it started instead of at zero.
- **Jumping knowledge** (Xu and colleagues, ICML 2018): feed the outputs of *all* layers, not just the last, to the final classifier, by concatenation or max. Each node can then draw on whichever neighborhood radius suits it, a tight one in a dense community and a wide one in a sparse region.
- **Normalization.** [Layer or batch normalization](./training-techniques#normalization) on node features keeps their scale stable through the stack, and variants designed for graphs re-center features across nodes so they cannot all drift to one point.

These make depth harmless. They do not by themselves make it *useful*: in the run above the residual stack never reaches the gap that four plain layers do, and if the label depends on the two-hop neighborhood, layers three to thirty have nothing to add.

### Over-squashing

The second failure appears on tasks that do need long range. The number of nodes in a receptive field can grow exponentially with the number of layers, while the vector that has to summarize them stays the same size. When the information from many nodes must pass through a few edges to reach its destination, it is compressed beyond recovery. Alon and Yahav (ICLR 2021) named this **over-squashing** and showed networks failing to fit long-range signals even on their training data.

It is a different problem from over-smoothing. Over-smoothing is nodes becoming alike. Over-squashing is a distant node's signal failing to arrive at all, because the graph has a **bottleneck**: a place where few edges join large regions. Bottlenecks are what the [Fiedler vector and Cheeger's inequality](../math/spectral-graph-theory#the-fiedler-vector-and-graph-partitioning) measure, and Topping and colleagues (ICLR 2022) tied over-squashing to a notion of edge curvature, proving that strongly negatively curved edges, the bridges, are where it happens.

<figure>
<svg viewBox="0 0 340 190" width="340" role="img" aria-label="Two groups of four nodes, each attached to its own hub. The two hubs are joined by a single edge labeled bridge, drawn heavier than the rest.">
<g fill="none" stroke="currentColor" stroke-width="1.2">
<path d="M41 32 L111 80 M42 68 L109 85 M42 112 L109 95 M41 148 L111 100"/>
<path d="M299 32 L229 80 M298 68 L231 85 M298 112 L231 95 M299 148 L229 100"/>
</g>
<path d="M132 90 L208 90" fill="none" stroke="currentColor" stroke-width="4"/>
<g fill="none" stroke="currentColor" stroke-width="1.5">
<circle cx="30" cy="25" r="11"/><circle cx="30" cy="65" r="11"/><circle cx="30" cy="115" r="11"/><circle cx="30" cy="155" r="11"/>
<circle cx="310" cy="25" r="11"/><circle cx="310" cy="65" r="11"/><circle cx="310" cy="115" r="11"/><circle cx="310" cy="155" r="11"/>
<circle cx="120" cy="90" r="12"/><circle cx="220" cy="90" r="12"/>
</g>
<g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
<text x="170" y="78">bridge</text>
<text x="170" y="183">every left-to-right message shares one edge</text>
</g>
</svg>
<figcaption>Over-squashing. Whatever the four nodes on the left have to say to the right side must be packed into the single vector that crosses the bridge.</figcaption>
</figure>

A rough way to see it in numbers: in a linear mean-aggregation network with propagation matrix $P$, the entry $(P^k)_{ts}$ is how strongly node $s$'s input affects node $t$'s output after $k$ layers. Take two 8-node cliques joined by one bridge.

```python
def barbell(m):
    """Two m-cliques joined by a single edge between node m-1 and node m."""
    edges = [(u, v) for u in range(m) for v in range(u + 1, m)]
    edges += [(u + m, v + m) for u, v in edges]
    return edges + [(m - 1, m)]


def mean_propagation(n, edges):
    A = to_adjacency(n, edges)
    return (A + np.eye(n)) / (A.sum(axis=1) + 1)[:, None]


def cross_influence(edges, k=3, m=8):
    """Share of node 2m-1's output (right clique) that comes from the m nodes of the left clique."""
    Pk = np.linalg.matrix_power(mean_propagation(2 * m, edges), k)
    return float(Pk[2 * m - 1, :m].sum())


bridge_only = cross_influence(barbell(8))
rewired = cross_influence(barbell(8) + [(0, 15), (1, 14), (2, 13), (3, 12)])
assert bridge_only < 0.03 and rewired > 5 * bridge_only
```

After three layers, under 3% of a right-clique node's output comes from the entire left clique: eight nodes' worth of signal squeezed through one edge. Four extra cross edges raise the share more than fivefold.

That is the idea behind the fixes, which change the graph the messages travel on instead of the layer:

- **Rewiring**: add edges across bottlenecks (chosen by curvature, by spectral gap or simply between nodes two hops apart) and pass messages on the modified graph. The input graph is treated as data about the problem, not as the mandatory computation graph.
- **A virtual node**, which gives every pair a two-hop path, though that path is itself a narrow channel.
- **A fully connected last layer or global attention**, which leads to graph transformers below.

The two failures pull in opposite directions: adding edges and layers relieves squashing and speeds up smoothing. That is why depth and connectivity are tuned per task.

## Expressive power: what message passing cannot see

A separate question from "can it be trained" is "what can it represent at all". Are there two different graphs that a message-passing network must map to the same output, whatever its weights? There are, and they are characterized by an algorithm from 1968.

### The Weisfeiler-Leman test

Two graphs are **isomorphic** when one can be relabeled into the other. No polynomial-time algorithm is known for deciding this in general. The **Weisfeiler-Leman test** (also spelled Lehman; the basic version is called 1-WL or color refinement) is a fast heuristic that can prove two graphs different and is sometimes fooled:

1. Give every node the same color (or a color from its features).
2. Give each node a new color determined by the pair (its current color, the multiset of its neighbors' colors). Nodes with the same pair get the same new color.
3. Repeat until the grouping of nodes stops changing.
4. Compare the two graphs' color counts. If they ever differ, the graphs are certainly not isomorphic. If they never differ, the test is inconclusive.

Step 2 is a message-passing layer in which the message is the neighbor's color, the aggregate is "collect the multiset" and the update is "look up a fresh color for this exact pair". That update is injective: different inputs always get different outputs.

```python
from collections import Counter


def wl_distinguishes(n1, edges1, n2, edges2, init1=None, init2=None):
    """1-WL color refinement on two graphs in lock-step with a shared palette.

    True means the color histograms differ in some round, so the graphs are not isomorphic.
    At most n rounds, each O((n + m) log n) for sorting the neighbor colors.
    """
    graphs = [neighbor_lists(n1, edges1), neighbor_lists(n2, edges2)]
    colors = [list(init1) if init1 is not None else [0] * n1,
              list(init2) if init2 is not None else [0] * n2]
    for _ in range(max(n1, n2)):
        if Counter(colors[0]) != Counter(colors[1]):
            return True
        palette, refined = {}, []
        for nbrs, col in zip(graphs, colors):
            signatures = [(col[v], tuple(sorted(col[u] for u in nbrs[v]))) for v in range(len(nbrs))]
            refined.append([palette.setdefault(sig, len(palette)) for sig in signatures])
        colors = refined
    return Counter(colors[0]) != Counter(colors[1])


PATH4 = [(0, 1), (1, 2), (2, 3)]
STAR4 = [(0, 1), (0, 2), (0, 3)]
assert wl_distinguishes(4, PATH4, 4, STAR4)               # degrees differ, caught after one round
assert not wl_distinguishes(6, EDGES, 6, EDGES_P)         # a relabeling is never "distinguished"
```

### Message-passing networks are at most as powerful as 1-WL

Two papers proved the connection independently: Xu, Hu, Leskovec and Jegelka (ICLR 2019) and Morris and colleagues (AAAI 2019).

- **Upper bound.** If 1-WL cannot distinguish two graphs, then no network of the message, aggregate, update form can either, for any choice of weights, width or depth (given the same starting features). The reason is an induction on layers: if two nodes have the same WL color after round $l$, they have the same state after layer $l$, because the layer is a function of exactly the information the color encodes.
- **Matching it.** If the aggregate, update and readout are all injective on multisets, the network distinguishes every pair that 1-WL does. GIN is built to meet that condition, with a sum (injective on multisets of features, given a suitable preceding transform) and an MLP.

The meaning is practical. The bound is a ceiling on what any amount of training can achieve for a standard GNN, and the pairs under the ceiling are not exotic.

### Two graphs a standard GNN cannot tell apart

Take six nodes with no features. Join them as two separate triangles, or as one hexagon.

<figure>
<svg viewBox="0 0 340 168" width="340" role="img" aria-label="On the left, two separate triangles of three nodes each. On the right, a single hexagon of six nodes. Every node in both graphs has exactly two neighbors.">
<g fill="none" stroke="currentColor" stroke-width="1.5">
<path d="M30 112 L90 112 L60 60 Z M110 112 L170 112 L140 60 Z"/>
<path d="M303 86 L279 127.6 L231 127.6 L207 86 L231 44.4 L279 44.4 Z"/>
</g>
<g fill="currentColor" stroke="none">
<circle cx="30" cy="112" r="7"/><circle cx="90" cy="112" r="7"/><circle cx="60" cy="60" r="7"/><circle cx="110" cy="112" r="7"/><circle cx="170" cy="112" r="7"/><circle cx="140" cy="60" r="7"/>
<circle cx="303" cy="86" r="7"/><circle cx="279" cy="127.6" r="7"/><circle cx="231" cy="127.6" r="7"/><circle cx="207" cy="86" r="7"/><circle cx="231" cy="44.4" r="7"/><circle cx="279" cy="44.4" r="7"/>
</g>
<g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
<text x="100" y="156">two triangles</text><text x="255" y="156">one hexagon</text>
</g>
</svg>
<figcaption>Every node in both graphs has two neighbors, each of which has two neighbors, and so on. Color refinement never splits the nodes, so it cannot separate the graphs.</figcaption>
</figure>

They are plainly different: one is connected and the other is not, one has triangles and the other has none. But every node in both has exactly two neighbors that look exactly like itself. Round after round, every node receives the same multiset and keeps the same color. A message-passing network is in the same position: each node sees "I have two neighbors like me", forever. It cannot count triangles, and it cannot tell one ring from two.

```python
TWO_TRIANGLES = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)]
HEXAGON = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 5)]
A_TRI, A_HEX = to_adjacency(6, TWO_TRIANGLES), to_adjacency(6, HEXAGON)

# They really are different graphs: a triangle count separates them.
triangles = lambda A: int(round(np.trace(np.linalg.matrix_power(A, 3)) / 6))
assert triangles(A_TRI) == 2 and triangles(A_HEX) == 0
assert (hop_distances(6, TWO_TRIANGLES, 0) == -1).sum() == 3     # disconnected
assert (hop_distances(6, HEXAGON, 0) == -1).sum() == 0           # connected

assert not wl_distinguishes(6, TWO_TRIANGLES, 6, HEXAGON)        # 1-WL is fooled


def gin_graph_embedding(n, edges, X, weights):
    """A GIN stack with a sum readout. weights is a list of (W1, W2) pairs."""
    src, dst = to_directed(edges)
    H = X
    for W1, W2 in weights:
        H = gin_layer(H, src, dst, W1, W2)
    return H.sum(axis=0)


wl_rng = np.random.default_rng(4)
gin_weights = [(wl_rng.normal(size=(d_in, 8)), wl_rng.normal(size=(8, 8))) for d_in in [1, 8, 8, 8]]
ones6 = np.ones((6, 1))
assert np.allclose(gin_graph_embedding(6, TWO_TRIANGLES, ones6, gin_weights),
                   gin_graph_embedding(6, HEXAGON, ones6, gin_weights))    # so is a 4-layer GIN
```

The embeddings are equal for these random weights, and by the theorem for all weights. The same holds for any two regular graphs of the same size and degree.

### Why sum beats mean and max here

The aggregator table earlier is the whole explanation. Mean and max are not injective on multisets, so a network using them sits strictly below the WL ceiling. With no node features, a mean aggregator gives every node the same state in every graph, since the mean of identical vectors is that vector, and so does max. The network cannot even see degree. Sum can: a node with three neighbors gets a different total from a node with one.

```python
def graph_embedding(n, edges, how, weights):
    src, dst = to_directed(edges)
    H = np.ones((n, 1))
    for W_s, W_n in weights:
        H = mp_layer(H, src, dst, W_s, W_n, how)
    return H.sum(axis=0) / n                              # mean readout, so graph size is not a giveaway


mp_weights = [(wl_rng.normal(size=(d_in, 4)), wl_rng.normal(size=(d_in, 4))) for d_in in [1, 4]]
for how in ["mean", "max"]:                               # a path and a star look identical
    assert np.allclose(graph_embedding(4, PATH4, how, mp_weights), graph_embedding(4, STAR4, how, mp_weights))
assert not np.allclose(graph_embedding(4, PATH4, "sum", mp_weights), graph_embedding(4, STAR4, "sum", mp_weights))
```

This is a statement about distinguishing structures, not about accuracy. When nodes come with rich features, mean aggregators are often as good or better.

### Getting past the limit

The limit comes from nodes being anonymous: each sees multisets of states and nothing that identifies who is who. The ways around it give nodes more to go on.

- **Structural encodings.** Add features computed from the graph before any message passing: the node's degree, the number of triangles it sits in, or the probability that a random walk returns to it after 2, 3, 4 steps. These cost a precomputation and lift the model above 1-WL for the structures they capture.
- **Positional encodings.** Give each node coordinates that say where it is in the graph, most often a few low-frequency [Laplacian eigenvectors](../math/spectral-graph-theory#signals-on-graphs). One catch: an eigenvector is defined only up to sign, so the model must be trained with random sign flips or made invariant to them.
- **Higher-order models.** Pass messages between pairs or triples of nodes instead of single nodes, mirroring the stronger $k$-dimensional WL tests, as in the $k$-GNNs of Morris and colleagues. Each step up costs a factor of $n$ in memory, so these are for small graphs.

```python
def random_walk_encoding(A, steps=4):
    """Column k: probability that a random walk from each node is back home after k+1 steps."""
    P = A / A.sum(axis=1, keepdims=True)
    Pk, columns = np.eye(len(A)), []
    for _ in range(steps):
        Pk = Pk @ P
        columns.append(np.diag(Pk).copy())
    return np.stack(columns, axis=1)


rw_tri, rw_hex = random_walk_encoding(A_TRI), random_walk_encoding(A_HEX)
assert np.allclose(rw_tri[:, 2], 0.25) and np.allclose(rw_hex[:, 2], 0.0)   # back in 3 steps needs a triangle

enc_weights = [(wl_rng.normal(size=(d_in, 8)), wl_rng.normal(size=(8, 8))) for d_in in [4, 8]]
assert not np.allclose(gin_graph_embedding(6, TWO_TRIANGLES, rw_tri, enc_weights),
                       gin_graph_embedding(6, HEXAGON, rw_hex, enc_weights))
assert wl_distinguishes(6, TWO_TRIANGLES, 6, HEXAGON,
                        init1=[tuple(r) for r in rw_tri.round(6)], init2=[tuple(r) for r in rw_hex.round(6)])
```

With the random-walk features as input, the same kind of GIN separates the two graphs at once.

## Graph transformers

Over-squashing says the input graph can be a poor route for information. The WL bound says anonymous neighbors limit what can be computed. A **graph transformer** responds to both by dropping the restriction to neighbors: every node attends to every other node, as in an ordinary [transformer](../llms/transformers), and the graph's structure is supplied as extra input.

That last part is essential. Self-attention [has no sense of order](./architectures#attention-has-no-sense-of-order) for a sentence, and for a graph it has no sense of *edges*: with nothing added, a transformer sees a bag of node features and gives the same output whatever the edges are. The structure is put back in two ways.

- **Node encodings** added to the input features: Laplacian eigenvectors, random-walk encodings, degree.
- **Attention biases**: a learned number added to the attention score of each pair, chosen by their relationship, such as their shortest-path distance or the features of the edge between them.

Graphormer (Ying and colleagues, NeurIPS 2021) uses a degree-based node encoding, a shortest-path attention bias and an edge-feature bias on a standard transformer, plus a virtual node for the readout. The GPS recipe (Rampášek and colleagues, NeurIPS 2022) frames the design as three parts used together: an encoding, a local message-passing layer on the real edges and a global attention layer.

```python
def all_pairs_hops(n, edges):
    """BFS from every node: O(n (n + m)). Unreachable pairs get n, a 'far away' bucket."""
    D = np.stack([hop_distances(n, edges, s) for s in range(n)])
    return np.where(D < 0, n, D)


def global_attention(X, Wq, Wk, Wv, bias=None, mask=None):
    scores = (X @ Wq) @ (X @ Wk).T / np.sqrt(Wq.shape[1])
    if bias is not None:
        scores = scores + bias
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)
    return softmax_rows(scores) @ (X @ Wv)


gt_rng = np.random.default_rng(5)
Wq, Wk, Wv = (gt_rng.normal(size=(2, 4)) for _ in range(3))
hop_bias = gt_rng.normal(size=7)                          # one learned scalar per distance 0..6

# No structural input: the edges are invisible. Two triangles and a hexagon give the same output.
plain_attention = global_attention(X_TOY, Wq, Wk, Wv)
# With a shortest-path bias the two graphs are told apart, and the layer is still equivariant.
out_tri = global_attention(X_TOY, Wq, Wk, Wv, bias=hop_bias[all_pairs_hops(6, TWO_TRIANGLES)])
out_hex = global_attention(X_TOY, Wq, Wk, Wv, bias=hop_bias[all_pairs_hops(6, HEXAGON)])
assert not np.allclose(out_tri, out_hex)
out_perm = global_attention(X_P, Wq, Wk, Wv, bias=hop_bias[all_pairs_hops(6, EDGES_P)])
assert np.allclose(out_perm[PERM], global_attention(X_TOY, Wq, Wk, Wv, bias=hop_bias[all_pairs_hops(6, EDGES)]))
```

**A transformer is a GNN on a complete graph.** Attention restricted to a node's neighbors is a GAT-style message-passing layer. Remove the restriction and the "neighbors" are all nodes: message passing on the graph where every pair is joined. Seen from the other side, a GNN is a transformer whose attention mask is the adjacency matrix.

```python
everyone = np.ones((6, 6), dtype=bool)
neighbors_only = (A_TOY + np.eye(6)) > 0
assert np.allclose(global_attention(X_TOY, Wq, Wk, Wv, mask=everyone), plain_attention)
masked = global_attention(X_TOY, Wq, Wk, Wv, mask=neighbors_only)
assert not np.allclose(masked, plain_attention)           # the mask is where the graph enters
assert neighbors_only.sum() == 2 * len(EDGES) + 6 and everyone.sum() == 36
```

**The cost** is the price of all pairs: $O(n^2)$ time and memory per layer against $O(m)$ for message passing. For a molecule with 30 atoms that is nothing. For a social graph with a hundred million nodes it is impossible without sampling or sparse attention.

**When they win.** Graph transformers do best on many small or medium graphs where distant parts interact and there is plenty of training data, with molecular property prediction as the leading case. They need that data because they have discarded the locality assumption and must learn from the encodings when locality matters. On one huge graph with strong local signal, such as node classification in a citation or social network, a well-tuned message-passing network is usually as accurate and far cheaper.

## Heterogeneous, knowledge and dynamic graphs

So far every node and edge has been of one kind. In a **heterogeneous graph** they are typed: users, items and shops; "bought", "viewed" and "sold by". A **knowledge graph** is the extreme case, a set of facts (subject, relation, object) such as (Paris, capital of, France), with hundreds of relation types.

One weight matrix for all edges would treat "follows" and "blocks" as the same signal. The standard answer is a **relation-specific transform**: a separate message function per edge type, aggregated per type and then combined. The relational GCN of Schlichtkrull and colleagues (2018) is the basic form:

$$
\mathbf{h}_i' = \sigma\!\left(W_0\,\mathbf{h}_i + \sum_{r} \frac{1}{\lvert N_r(i)\rvert} \sum_{j \in N_r(i)} W_r\,\mathbf{h}_j\right)
$$

where $N_r(i)$ is the set of neighbors of $i$ under relation $r$. With many relations the number of matrices becomes the problem, so they are built from a small shared set of basis matrices. For knowledge graph completion, which is link prediction with typed edges, the decoder must also take the relation into account, for instance with a per-relation weighting inside the dot product.

```python
def rgcn_layer(H, src, dst, rel, W_rel, W_self):
    out = H @ W_self
    for r, W in enumerate(W_rel):
        pick = rel == r
        out = out + aggregate(H[src[pick]] @ W, dst[pick], len(H), "mean")
    return np.maximum(out, 0.0)


rel_types = np.array([0, 1] * (len(SRC) // 2))            # two relation types
W_rel = [toy_rng.normal(size=(2, 4)), toy_rng.normal(size=(2, 4))]
typed = rgcn_layer(X_TOY, SRC, DST, rel_types, W_rel, W_SELF)
assert not np.allclose(typed, rgcn_layer(X_TOY, SRC, DST, 1 - rel_types, W_rel, W_SELF))   # types matter
one_type = np.zeros(len(SRC), dtype=int)                  # a single relation: a GraphSAGE mean layer
assert np.allclose(rgcn_layer(X_TOY, SRC, DST, one_type, [W_NBR], W_SELF), sage_layer(X_TOY, SRC, DST, W_SELF, W_NBR))
```

**Dynamic graphs** change over time: edges arrive as timestamped events, nodes appear, features drift. Two treatments are common. One cuts time into snapshots, runs a GNN on each and feeds the per-node sequence of embeddings to a sequence model. The other keeps the event stream and, when it needs a node's embedding at time $t$, aggregates only over interactions before $t$, usually with the time gap as an edge feature so that recent events count for more. Either way the rule from the section on splits is built into the model: nothing after $t$ may influence a prediction at $t$.

## Geometry: molecules and proteins in 3D

A molecule is more than its bond graph. Its atoms have positions in space, and properties such as energy depend on the distances and angles between them. Models for this data build a graph from the geometry (join atoms closer than a cutoff) and attach coordinates to the nodes.

Coordinates bring a new symmetry. Rotate or shift the whole molecule and it is the same molecule, but every coordinate changes. This is the node-ordering problem again with a different group: the model should not depend on an arbitrary choice of axes.

- A scalar property such as energy must be **invariant**: the same for every rotation and translation of the input.
- A vector property such as the force on each atom must be **equivariant**: rotate the input and the predicted forces rotate with it.

A network fed raw coordinates has to learn this from examples, usually by training on many random rotations of each structure, and it still only approximates it. A geometric GNN has it by construction. The simple route uses only distances and angles inside the messages. The richer route lets nodes carry vectors and restricts every operation to ones that commute with rotation.

```python
def random_rotation(rng):
    Q, R = np.linalg.qr(rng.normal(size=(3, 3)))
    Q = Q * np.sign(np.diag(R))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def invariant_energy(pos, src, dst):
    """A scalar built from distances only."""
    return float(np.tanh(np.linalg.norm(pos[src] - pos[dst], axis=1)).sum())


def equivariant_forces(pos, src, dst):
    """A vector per node: relative positions weighted by a function of distance, scatter-added."""
    rel = pos[src] - pos[dst]
    dist = np.linalg.norm(rel, axis=1, keepdims=True)
    return aggregate(np.exp(-dist) * rel, dst, len(pos), "sum")


geo_rng = np.random.default_rng(6)
positions = geo_rng.normal(size=(6, 3))
R, shift = random_rotation(geo_rng), geo_rng.normal(size=3)
moved_positions = positions @ R.T + shift
assert np.isclose(invariant_energy(moved_positions, SRC, DST), invariant_energy(positions, SRC, DST))
assert np.allclose(equivariant_forces(moved_positions, SRC, DST), equivariant_forces(positions, SRC, DST) @ R.T)

raw_w = geo_rng.normal(size=18)                           # a model that reads raw coordinates
assert not np.isclose(raw_w @ moved_positions.ravel(), raw_w @ positions.ravel())
```

The payoff is data efficiency and physical consistency: the model never spends capacity learning that a rotated molecule is the same molecule, and its forces can be made the exact gradient of its energy. Protein structure prediction uses the same principle. AlphaFold 2 (Jumper and colleagues, Nature 2021) describes its trunk as treating structure prediction as a graph inference problem in 3D space, keeping a representation for every pair of residues as the edges, and its structure module gives each residue its own local coordinate frame and updates them with an attention operation, invariant point attention, that is constructed to be unaffected by rotating or translating the whole protein.

## Scale and production

A research GNN runs on a graph that fits on a GPU. A production graph may have billions of nodes, change every second and need answers in milliseconds. Three techniques carry most of the load.

**Sampling**, covered above, bounds the cost of a training step.

**Precomputed propagation.** If the neighbor aggregation has no learned parameters, it can be done once, before training. Wu and colleagues (ICML 2019) removed the nonlinearities between GCN layers, which collapses the network to $\hat{A}^k X$ followed by a linear classifier: a fixed low-pass filter and then logistic regression, with accuracy close to the full model on many tasks. The expensive graph work becomes an offline feature-engineering job, and training is ordinary mini-batch learning over independent rows. A common extension concatenates several depths, $[X, \hat{A}X, \hat{A}^2X]$, and trains an MLP on top.

```python
propagated = np.hstack([SBM_X, SBM_AHAT @ SBM_X, SBM_AHAT @ SBM_AHAT @ SBM_X])    # computed once
acc_precomputed = heldout_accuracy((propagated @ fit_softmax(propagated, SBM_Y, TRAIN)).argmax(axis=1))
assert acc_precomputed > 0.94 and acc_gcn - acc_precomputed < 0.05
```

On the earlier dataset, logistic regression on these precomputed columns reaches 96%, against 99% for the trained GCN and 82% for the raw features.

**GNNs as candidate generators.** PinSage (Ying and colleagues, KDD 2018) is the reference example of a GNN in a web-scale recommender. Pinterest's graph of pins and the boards that collect them had about 3 billion nodes and 18 billion edges. The paper's design choices are all about scale:

- Neighborhoods are defined by short random walks instead of by hops: a node's neighbors are the nodes those walks visit most often, and the visit counts weight the aggregation. This picks a fixed number of *important* neighbors for every node, hub or not.
- Training uses sampled mini-batches with a ranking objective, and negatives that get harder as training proceeds.
- The model is trained on a subset of the graph and then, being inductive, applied to all of it. Embeddings for every node are produced by an offline MapReduce job.
- The embeddings are used for [candidate generation](../ml/recommender-systems#the-multi-stage-funnel) by nearest-neighbor lookup: given a pin, find the pins with the closest embeddings.

That last point is the general pattern. The GNN is not called while the user waits. It runs in batch, writes one vector per item, and the vectors go into an [approximate nearest neighbor index](../llms/retrieval-and-vector-search#approximate-nearest-neighbor-indexes). At request time the system does a vector lookup, and a separate ranking model orders the candidates.

**Serving embeddings or serving the model.** The two options have different failure modes.

| | Precomputed embeddings | Online GNN inference |
|---|---|---|
| Request-time cost | one lookup | fetch a sampled neighborhood, run the layers |
| Freshness | stale until the next batch run | sees edges created seconds ago |
| New nodes | no vector until the next run | handled if features and edges exist |
| Typical use | recommendation retrieval, features for other models | fraud and abuse scoring, where the newest edges are the signal |

## When a GNN is the wrong tool

A GNN earns its cost when the edges carry information that the node features do not. Often they carry little.

**A weak graph.** The GCN earlier helped because neighbors shared a class. That property is called **homophily**, and a quick measure is the fraction of edges whose two endpoints have the same label. When it is near what random pairing would give, averaging over neighbors mixes in noise. The experiment below gives the nodes a strong feature and replaces the community graph with a random one of the same density.

```python
def edge_homophily(edges, y):
    return float(np.mean([y[u] == y[v] for u, v in edges]))


RANDOM_EDGES, _ = stochastic_block_model([120], 0.065, 0.065, np.random.default_rng(100))
assert edge_homophily(SBM_EDGES, SBM_Y) > 0.9             # the community graph
assert 0.4 < edge_homophily(RANDOM_EDGES, SBM_Y) < 0.6    # edges unrelated to the labels

STRONG_X = SBM_X.copy()
STRONG_X[:, 0] += 1.2 * (2 * SBM_Y - 1)                   # a feature that nearly decides the class
RANDOM_AHAT = gcn_norm(to_adjacency(120, RANDOM_EDGES))
acc_strong = heldout_accuracy((STRONG_X @ fit_softmax(STRONG_X, SBM_Y, TRAIN)).argmax(axis=1))
acc_gcn_random = heldout_accuracy(train_gcn(RANDOM_AHAT, STRONG_X, SBM_Y, TRAIN)(RANDOM_AHAT, STRONG_X))
assert acc_strong > 0.95 and acc_gcn_random < 0.7
```

Logistic regression on the features alone scores 97%. The GCN on the uninformative graph scores about 50%, no better than a coin: it has averaged each node's good feature with those of a dozen unrelated nodes. A layer with a separate self path (GraphSAGE, or any residual connection) would recover most of that, which is one reason those designs are preferred. But the best it could do is learn to ignore the graph.

**Strong tabular features.** Fraud, credit and churn datasets usually have dozens of informative columns per row. [Gradient-boosted trees](../ml/trees-and-ensembles#gradient-boosting) are very hard to beat on such columns, and a GNN's dense layers are worse at them. The practical move is to hand the graph to the trees as features: for each node, compute the count, mean and max of each column over its neighbors, perhaps over two hops, perhaps per edge type, and append them to the row. This is one round of message passing with fixed aggregators, done in SQL, and it is easy to debug.

**How to check.** Build the ladder from the bottom and require each rung to pay for itself on the same honest split:

1. A model on node features alone.
2. The same model with neighbor-aggregate features added.
3. Label propagation, or a simple model corrected by it. Huang and colleagues (ICLR 2021) showed that a shallow model that ignores the graph, followed by two label-propagation steps that spread its training errors and smooth its predictions, matches or beats GNNs on many transductive node-classification benchmarks at a small fraction of the parameters.
4. A two-layer GraphSAGE or GCN.
5. Anything more elaborate.

Two ablations tell you what the GNN is using. Retrain it on a randomly rewired graph: if the score barely moves, the edges were not contributing. Retrain it with the node features replaced by constants: what is left is the value of structure alone. If rung 2 is within noise of rung 4, ship rung 2.

## Common traps

- **"More layers, better model."** Layers set the hop radius. Past the radius the task needs, extra layers over-smooth. Start with two.
- **Confusing over-smoothing with over-squashing.** Smoothing is nodes becoming indistinguishable, and residual connections help. Squashing is distant information failing to get through a bottleneck, and changing the graph (rewiring, virtual node, global attention) helps.
- **Writing `out[dst] += messages`.** With repeated indices NumPy applies only one of the writes. Use `np.add.at` (or the scatter operation of your framework).
- **Predicting edges that are in the message graph.** The model reads the answer from its input. Keep supervision edges out of message passing.
- **A random split on a graph that grows over time,** or leaving test nodes' edges in an inductive training graph. Both inflate the score.
- **"Attention makes GAT strictly better than GCN."** Attention adds parameters and noise. On homophilous graphs with informative degrees it often ties. The original scoring function also ranks neighbors the same way for every node.
- **"Mean is a safe default aggregator."** With weak or absent node features, mean and max cannot see degree. Use sum, or add degree as a feature.
- **Assuming a GNN can count triangles or cycles.** Standard message passing is bounded by 1-WL. Add structural features if the task depends on such patterns.
- **Feeding a transformer a graph with no structural encoding.** It sees a bag of nodes.
- **Skipping the baselines.** A GNN that has not been compared with features plus neighbor aggregates has not been shown to be needed.

## Explain it simply

Imagine a town where everyone has a notebook with a few facts about themselves. Once a day, at the same moment, every person reads the notebooks of the people they know, blends what they read (adds it up, or averages it), and rewrites their own notebook using a rule that is the same for the whole town. That rule is what gets learned. After one day your notebook reflects your friends. After two days it reflects friends of friends, because your friends' notebooks had already absorbed theirs. That is a graph neural network: the people are nodes, the friendships are edges, a day is a layer.

It does not matter in what order the town's census lists people, because nobody ever asks "who is my first friend", only "what do my friends say in total". That is why the same rule works for any town of any size.

To answer a question about one person, read their notebook. To answer whether two people should know each other, compare their notebooks. To answer a question about the whole town, pile up all the notebooks and summarize the pile.

Two things go wrong if you run too many days. Everyone keeps averaging with everyone until all notebooks say the same thing, and no one can be told apart. And if two halves of the town are joined by a single bridge-keeper, everything one half wants to tell the other must fit in that one person's notebook, and most of it is lost. There is also a blind spot: if everybody in two different towns has exactly two friends who look just like them, the notebooks come out identical, and you cannot tell whether the town is one big ring of people or several small rings.

## Practice questions

1. Why does an MLP on a flattened adjacency matrix fail as a model of graphs? State the two properties a correct model has instead, and which part of a GNN provides each.
2. Write the general message-passing update and name its three functions. Which of them must be permutation invariant, and why?
3. A node has neighbors with features $(1, 0)$, $(1, 0)$ and $(0, 2)$. Compute the sum, mean and max aggregates. Give a different neighbor multiset that mean cannot distinguish from this one.
4. A graph has average degree 20 and you train a 3-layer GNN with mini-batches of 512 target nodes. Roughly how many nodes can one target's computation touch without sampling? What is the bound with fan-outs of 10, 10 and 5?
5. What is the difference between transductive and inductive node classification? Which layers' design makes inductive use possible, and what does a method that learns one free embedding per node lack?
6. You are training a link predictor. Describe two ways the evaluation can leak and how to split the data to prevent each.
7. Distinguish over-smoothing from over-squashing: what is lost in each, what property of the graph governs each, and one fix for each.
8. State the relationship between message-passing GNNs and the 1-WL test. Give a pair of graphs that neither can distinguish and explain in one sentence why.
9. In what sense is a transformer a GNN? What must be added to a transformer before it can use a graph's structure, and what does full attention cost compared with message passing?
10. You have a fraud dataset with 60 strong tabular features per account and a graph of shared devices. Describe the sequence of models you would try and the two ablations that tell you whether the graph matters.

::: details Answers
1. Node numbering is arbitrary, so one graph has up to $n!$ different matrices and the MLP treats them as unrelated inputs, giving different outputs for the same graph. It also needs a fixed size and $n^2$ inputs. A correct node-level function is permutation equivariant (relabeling the input relabels the output the same way), which every message-passing layer provides. A graph-level function is permutation invariant (relabeling changes nothing), which the readout provides.
2. $\mathbf{h}_i' = \operatorname{update}(\mathbf{h}_i, \operatorname{aggregate}_{j \in N(i)} \operatorname{message}(\mathbf{h}_i, \mathbf{h}_j, \mathbf{e}_{ij}))$. Message computes what each neighbor sends, aggregate combines the incoming messages, update produces the new state. The aggregate must be permutation invariant because neighbors have no order and their number varies. If it depended on order, the output would depend on the arbitrary numbering.
3. Sum $(2, 2)$, mean $(2/3, 2/3)$, max $(1, 2)$. Mean cannot distinguish it from any multiset with the same proportions, for example six neighbors: four with $(1, 0)$ and two with $(0, 2)$.
4. Without sampling roughly $20^3 = 8{,}000$ nodes at the third hop (about $1 + 20 + 400 + 8{,}000$ in total), so 512 targets can touch millions before overlaps. With fan-outs 10, 10, 5 the bound is $1 + 10 + 100 + 500 = 611$ nodes per target.
5. Transductive: one fixed graph, test nodes and their features are present during training, and only their labels are hidden. Inductive: the model is applied to nodes or graphs absent from training. Inductive use is possible because the layer's weights are shared across nodes and act on features, so the learned object is a function of a neighborhood (GraphSAGE made this explicit). A method with one free embedding per node has no embedding for a node it never saw.
6. First, the edge to be predicted is also in the graph used for message passing, so the model reads it off the input. Split edges into message edges and held-out supervision, validation and test edges. Second, a random split on a graph that grows over time trains on edges from the future of the test edges. Split by timestamp and build each example's neighborhood only from earlier edges.
7. Over-smoothing: repeated averaging makes node states converge, so the differences between nodes are lost. It is governed by how fast the propagation mixes (the spectral gap), and residual or jumping-knowledge connections help. Over-squashing: information from an exponentially growing receptive field must fit into fixed-size vectors passing through few edges, so signals from distant nodes are lost. It is governed by bottlenecks in the graph, and rewiring, a virtual node or global attention helps.
8. A message-passing GNN is at most as powerful as 1-WL at distinguishing graphs: if color refinement gives two graphs the same color histograms, every such GNN gives them the same output. With injective aggregate, update and readout (as in GIN) it is exactly as powerful. Two triangles versus one hexagon: every node in both has two neighbors that look like itself, so no round of refinement or message passing ever splits the nodes.
9. Self-attention is message passing in which every node is every other node's neighbor: a GNN on the complete graph, or equivalently a GAT is a transformer masked by the adjacency matrix. Without added structure the transformer sees only a bag of node features, so it needs positional or structural encodings (Laplacian eigenvectors, random-walk features, degree) or attention biases (shortest-path distance, edge features). Full attention costs $O(n^2)$ per layer against $O(m)$ for message passing.
10. Gradient-boosted trees on the 60 features. Then the same model with neighbor aggregates over the device graph (counts, means and maxima of features and of known fraud labels from training accounts, one and two hops). Then label propagation as a correction, then a two-layer GraphSAGE, all on a time-based split. Ablations: retrain the graph model on a randomly rewired graph (if the score holds, the edges do not matter) and with node features removed (what remains is the value of structure alone).
:::

## Further reading

- Sanchez-Lengeling, Reif, Pearce and Wiltschko, [A Gentle Introduction to Graph Neural Networks](https://distill.pub/2021/gnn-intro/) (Distill, 2021, CC BY 4.0). Interactive.
- William L. Hamilton, [Graph Representation Learning](https://www.cs.mcgill.ca/~wlh/grl_book/) (Morgan and Claypool). The author hosts a free pre-publication PDF. Chapters 5 to 7 cover the GNN model, practice and theory.
- Bronstein, Bruna, Cohen and Veličković, [Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges](https://arxiv.org/abs/2104.13478) (2021).
- Gilmer, Schoenholz, Riley, Vinyals and Dahl, [Neural Message Passing for Quantum Chemistry](https://arxiv.org/abs/1704.01212) (2017). The message, aggregate, update framework.
- Kipf and Welling, [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907) (ICLR 2017). GCN.
- Hamilton, Ying and Leskovec, [Inductive Representation Learning on Large Graphs](https://arxiv.org/abs/1706.02216) (NeurIPS 2017). GraphSAGE and neighbor sampling.
- Veličković et al., [Graph Attention Networks](https://arxiv.org/abs/1710.10903) (ICLR 2018), and Brody, Alon and Yahav, [How Attentive are Graph Attention Networks?](https://arxiv.org/abs/2105.14491) (ICLR 2022).
- Xu, Hu, Leskovec and Jegelka, [How Powerful are Graph Neural Networks?](https://arxiv.org/abs/1810.00826) (ICLR 2019), and Morris et al., [Weisfeiler and Leman Go Neural: Higher-order Graph Neural Networks](https://arxiv.org/abs/1810.02244) (AAAI 2019). The 1-WL bound and GIN.
- Li, Han and Wu, [Deeper Insights into Graph Convolutional Networks for Semi-Supervised Learning](https://ojs.aaai.org/index.php/AAAI/article/view/11604) (AAAI 2018), and Xu et al., [Representation Learning on Graphs with Jumping Knowledge Networks](https://arxiv.org/abs/1806.03536) (ICML 2018). Over-smoothing and one fix.
- Alon and Yahav, [On the Bottleneck of Graph Neural Networks and its Practical Implications](https://arxiv.org/abs/2006.05205) (ICLR 2021), and Topping et al., [Understanding over-squashing and bottlenecks on graphs via curvature](https://arxiv.org/abs/2111.14522) (ICLR 2022).
- Ying et al., [Do Transformers Really Perform Bad for Graph Representation?](https://arxiv.org/abs/2106.05234) (NeurIPS 2021), and Rampášek et al., [Recipe for a General, Powerful, Scalable Graph Transformer](https://arxiv.org/abs/2205.12454) (NeurIPS 2022).
- Schlichtkrull et al., [Modeling Relational Data with Graph Convolutional Networks](https://arxiv.org/abs/1703.06103) (2018). Relational GCN for knowledge graphs.
- Ying et al., [Hierarchical Graph Representation Learning with Differentiable Pooling](https://arxiv.org/abs/1806.08804) (NeurIPS 2018).
- Ying et al., [Graph Convolutional Neural Networks for Web-Scale Recommender Systems](https://arxiv.org/abs/1806.01973) (KDD 2018). PinSage.
- Wu et al., [Simplifying Graph Convolutional Networks](https://arxiv.org/abs/1902.07153) (ICML 2019), and Huang et al., [Combining Label Propagation and Simple Models Out-performs Graph Neural Networks](https://arxiv.org/abs/2010.13993) (ICLR 2021). The simple baselines to beat.
- Hu et al., [Open Graph Benchmark: Datasets for Machine Learning on Graphs](https://arxiv.org/abs/2005.00687) (2020). Datasets with realistic splits.
- Jumper et al., [Highly accurate protein structure prediction with AlphaFold](https://pmc.ncbi.nlm.nih.gov/articles/PMC8371605/) (Nature, 2021, open access).
