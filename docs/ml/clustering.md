---
title: "Clustering"
description: "Unsupervised grouping from the ground up: k-means and why it converges, hierarchical clustering and dendrograms, Gaussian mixtures and the EM algorithm."
seoTitle: "Clustering: k-means, hierarchical clustering and GMMs"
---

# Clustering

**Clustering** groups unlabeled data points so that points in the same group are similar. This chapter covers **k-means**, **hierarchical clustering** and **Gaussian mixture models** fitted with the EM algorithm.

## Where this fits

Every chapter so far has been [supervised](./supervised-learning): each example came with the right answer, and the model learned to predict it. Often there are no answers. You have customers but no segments, documents but no topics, sensor readings but no label saying which ones are faults. **Unsupervised learning** looks for structure in the inputs alone, and **clustering** is its most common form: divide the data into groups so that points in the same group are similar and points in different groups are not.

The lack of labels changes the nature of the problem. There is no test accuracy to tell you whether you are right, and "similar" is something you define through your choice of features and distance. Clustering is a tool for exploring data and for building features, and a clustering is judged mostly by whether it is useful.

This chapter covers three methods that build on each other:

1. **k-means:** each cluster is a center point, and each point belongs to its nearest center.
2. **Hierarchical clustering:** no need to pick the number of clusters up front. Build a tree of nested groupings and cut it where you like.
3. **Gaussian mixture models (GMMs):** each cluster is a bell-shaped blob with its own shape, and each point belongs to every cluster with some probability. Fitted with the **EM algorithm**, which turns out to be a soft version of k-means.

**Course mapping.** k-means, hierarchical clustering, mixture models and EM are units of CS 4375 (Introduction to Machine Learning) and CS 6375 (Machine Learning). For a full derivation of EM, see [Deriving EM](../coursework/cs-6375-machine-learning#deriving-em) in the Machine Learning (CS 6375) course page.

## k-means

### The idea and the objective

Pick a number of clusters $k$. Represent each cluster by one point, its **centroid** $\mu_j$. Assign every data point to the nearest centroid. A good set of centroids is one where points are close to their own centroid, measured by the total squared distance, called the **inertia** or within-cluster sum of squares:

$$
J = \sum_{i=1}^{n} \lVert x_i - \mu_{c(i)} \rVert^2
$$

Here $c(i)$ is the cluster that point $i$ is assigned to. We want the assignments and centroids that minimize $J$. Finding the true minimum is NP-hard in general, so in practice we use a simple iterative method that finds a good local minimum.

### Lloyd's algorithm

There are two sets of unknowns, the assignments and the centroids. Each is easy to optimize if the other is held fixed, so alternate:

1. **Initialize** $k$ centroids (for example, $k$ random data points).
2. **Assignment step:** assign each point to its nearest centroid.
3. **Update step:** move each centroid to the mean of the points assigned to it.
4. Repeat steps 2 and 3 until the assignments stop changing.

**Why it converges.** Each step can only lower $J$ or leave it unchanged:

- The assignment step moves each point to the centroid that minimizes its own term in the sum, with centroids fixed.
- The update step picks, for each cluster, the single point that minimizes the sum of squared distances to the cluster's members. That point is the mean. (Set the derivative of $\sum_i \lVert x_i - \mu \rVert^2$ with respect to $\mu$ to zero and you get $\mu = \frac{1}{m}\sum_i x_i$.)

$J$ never increases and there are finitely many possible assignments, so the algorithm must stop. This "optimize one block of variables, then the other" pattern is called coordinate descent, and it will come back in EM.

### A run by hand

Six points on a line: 1, 2, 3, 10, 11, 12, with $k = 2$ and a deliberately poor start, centroids at 1 and 2.

| Iteration | Centroids | Cluster A | Cluster B | $J$ |
|---|---|---|---|---|
| 1 | 1, 2 | {1} | {2, 3, 10, 11, 12} | 246 |
| 2 | 1, 7.6 | {1, 2, 3} | {10, 11, 12} | 41.68 |
| 3 | 2, 11 | {1, 2, 3} | {10, 11, 12} | 4 |

In iteration 1 everything except the point 1 is closer to the centroid at 2. Cluster B's mean is $(2 + 3 + 10 + 11 + 12)/5 = 7.6$. In iteration 2, the points 2 and 3 are now closer to 1 than to 7.6, so they switch. The centroids move to 2 and 11, nothing changes after that, and $J = 1 + 0 + 1 + 1 + 0 + 1 = 4$.

### k-means in NumPy

```python
import numpy as np


def kmeans(X, centers, max_iters=100):
    """Lloyd's algorithm from the given starting centers. Returns centers, labels, inertia per iteration."""
    k = len(centers)
    history = []
    for _ in range(max_iters):
        sq_dist = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)   # n x k
        labels = sq_dist.argmin(axis=1)                                       # assignment step
        history.append(float(sq_dist[np.arange(len(X)), labels].sum()))
        new_centers = np.array([
            X[labels == j].mean(axis=0) if np.any(labels == j) else centers[j]   # keep an empty cluster's center
            for j in range(k)
        ])                                                                    # update step
        if np.allclose(new_centers, centers):
            break
        centers = new_centers
    return centers, labels, history


def test_kmeans_matches_the_hand_computation():
    points = np.array([[1.0], [2.0], [3.0], [10.0], [11.0], [12.0]])
    centers, labels, history = kmeans(points, np.array([[1.0], [2.0]]))
    assert np.allclose(history, [246.0, 41.68, 4.0])
    assert np.allclose(centers.ravel(), [2.0, 11.0])
    assert list(labels) == [0, 0, 0, 1, 1, 1]
```

Each iteration costs $O(nkd)$ for $n$ points in $d$ dimensions, which is why k-means scales to very large datasets.

### Initialization matters

k-means finds a *local* minimum, and which one depends on where it starts. Below, three well-separated blobs are clustered from 20 different random starts. Most runs find the right answer. One does not: it puts two centroids in one blob and makes the third centroid cover two blobs, and no single step of the algorithm can fix that.

```python
rng = np.random.default_rng(0)
blob_centers = np.array([[0, 0], [5, 0], [0, 5]])
X_blobs = np.vstack([c + rng.normal(0, 0.8, (100, 2)) for c in blob_centers])


def random_init(X, k, rng):
    return X[rng.choice(len(X), k, replace=False)]


final_inertia = []
for seed in range(20):
    start = random_init(X_blobs, 3, np.random.default_rng(seed))
    centers, labels, history = kmeans(X_blobs, start)
    assert all(a >= b - 1e-9 for a, b in zip(history, history[1:]))     # inertia never increases
    final_inertia.append(history[-1])

assert round(min(final_inertia), 1) == 379.1          # the good solution
assert max(final_inertia) > 4 * min(final_inertia)    # at least one run got stuck (inertia about 1560)
```

Two standard remedies, usually used together:

- **Restarts.** Run from several initializations and keep the result with the lowest inertia.
- **k-means++ initialization.** Choose the first center at random. Choose each later center at random with probability proportional to its squared distance from the nearest center already chosen. This spreads the starting centers out, so two of them rarely begin in the same cluster.

```python
def kmeans_pp_init(X, k, rng):
    centers = [X[rng.integers(len(X))]]
    for _ in range(k - 1):
        sq_dist = np.min([((X - c) ** 2).sum(axis=1) for c in centers], axis=0)
        centers.append(X[rng.choice(len(X), p=sq_dist / sq_dist.sum())])     # far points are more likely
    return np.array(centers)


# Five tight blobs: a harder problem for random starts.
rng = np.random.default_rng(0)
five_centers = np.array([[0, 0], [10, 0], [0, 10], [10, 10], [5, 5]])
X_five = np.vstack([c + rng.normal(0, 0.5, (60, 2)) for c in five_centers])

random_runs = [kmeans(X_five, random_init(X_five, 5, np.random.default_rng(s)))[2][-1] for s in range(50)]
pp_runs = [kmeans(X_five, kmeans_pp_init(X_five, 5, np.random.default_rng(s)))[2][-1] for s in range(50)]
best = min(random_runs + pp_runs)
success_random = np.mean(np.array(random_runs) < 1.01 * best)
success_pp = np.mean(np.array(pp_runs) < 1.01 * best)
assert success_pp > 0.9 and success_random < 0.6      # k-means++ finds the best solution far more often
```

### Choosing k

Inertia cannot choose $k$ for you, because it always goes down as $k$ goes up. With $k = n$ every point is its own cluster and the inertia is 0. Three approaches:

**The elbow method.** Plot inertia against $k$ and look for the point where the curve bends: adding clusters before the bend removes a lot of inertia, and after it very little. For the three-blob data the inertia goes 3705, 1608, 379, 332, 286 for $k = 1$ to $5$. The drop collapses after $k = 3$. Real data often has no clear elbow.

**The silhouette score.** For each point, let $a$ be its mean distance to the other points in its own cluster and $b$ its mean distance to the points in the nearest other cluster. Its silhouette is

$$
s = \frac{b - a}{\max(a, b)}
$$

It is near 1 when the point is much closer to its own cluster than to any other, near 0 on a border, and negative when the point is probably in the wrong cluster. Average over all points and pick the $k$ with the highest mean.

```python
def silhouette(X, labels):
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    scores = []
    for i in range(len(X)):
        same = labels == labels[i]
        a = D[i, same].sum() / max(same.sum() - 1, 1)                  # excludes the point itself
        b = min(D[i, labels == c].mean() for c in set(labels) if c != labels[i])
        scores.append((b - a) / max(a, b))
    return float(np.mean(scores))


def best_of_restarts(X, k, restarts=10):
    runs = [kmeans(X, kmeans_pp_init(X, k, np.random.default_rng(s))) for s in range(restarts)]
    return min(runs, key=lambda run: run[2][-1])


silhouettes = {k: silhouette(X_blobs, best_of_restarts(X_blobs, k)[1]) for k in range(2, 6)}
assert max(silhouettes, key=silhouettes.get) == 3      # scores: 0.55, 0.71, 0.59, 0.45
```

**The use case.** Often the right $k$ comes from outside the data: the marketing team can handle four segments, or the codebook must have 256 entries.

### What k-means assumes

Assigning each point to the nearest centroid by Euclidean distance builds in assumptions. k-means works well when clusters are:

- roughly **spherical** (round, not stretched),
- of **similar size** and spread,
- **separated** by distance from their centers.

It does badly on elongated clusters, on clusters of very different density, and on shapes like two interlocking crescents or a ring around a blob. Other things to know:

- **Scale the features first.** Distances are dominated by features with large numeric ranges. See [feature scaling](./features-and-dimensionality#scaling).
- **Outliers pull centroids**, because the mean is sensitive to extreme values. **k-medoids** uses an actual data point as each center and is more robust.
- **Every point gets a cluster**, even pure noise, and every point belongs fully to exactly one.
- It needs a mean, so it does not apply directly to categorical data.

The last three methods in this chapter each relax one of these limits.

## Hierarchical clustering

### The idea

k-means needs $k$ in advance and gives one flat grouping. **Hierarchical clustering** produces a whole family of nested groupings at once, from "every point alone" to "everything together", recorded as a tree.

The common version is **agglomerative** (bottom-up):

1. Start with every point as its own cluster.
2. Find the two closest clusters and merge them.
3. Repeat until one cluster remains.

The sequence of merges is drawn as a **dendrogram**. The height of each join is the distance at which that merge happened. To get a flat clustering, cut the tree with a horizontal line: each branch the line crosses is a cluster. A long vertical stretch with no merges means the clusters below it are well separated, which is a natural place to cut.

### Linkage: the distance between two clusters

The distance between two points is given. The distance between two *groups* of points is a choice, called the **linkage**, and it changes the result substantially:

| Linkage | Distance between clusters A and B | Tends to produce |
|---|---|---|
| Single | Smallest distance between a point in A and a point in B | Long chains. Can follow curved shapes, but one stray point can bridge two clusters |
| Complete | Largest distance between a point in A and a point in B | Compact clusters of similar diameter |
| Average | Mean distance over all pairs | A compromise between the two |
| Ward | Increase in total within-cluster squared error caused by the merge | Compact, similar-sized clusters, like k-means |

### Worked example

Six points on a line: 1, 2, 4, 7, 11, 12, with **single linkage**.

| Step | Merge | Distance | Clusters afterwards |
|---|---|---|---|
| 1 | {1} + {2} | 1 | {1,2} {4} {7} {11} {12} |
| 2 | {11} + {12} | 1 | {1,2} {4} {7} {11,12} |
| 3 | {1,2} + {4} | 2 | {1,2,4} {7} {11,12} |
| 4 | {1,2,4} + {7} | 3 | {1,2,4,7} {11,12} |
| 5 | {1,2,4,7} + {11,12} | 4 | everything |

In step 4, single linkage measures {1,2,4} to {7} by the closest pair, 4 and 7, a distance of 3. The alternative, {7} to {11,12}, is 4. So 7 joins the left group.

<figure>
<svg viewBox="0 0 450 250" width="450" role="img" aria-label="Dendrogram for the six points under single linkage, with merges at heights 1, 1, 2, 3 and 4 and a dashed line showing a cut that gives three clusters">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M40 200 L430 200" stroke-width="1"/>
    <path d="M40 200 L40 45" stroke-width="1"/>
    <path d="M70 200 L70 165 L100 165 L100 200"/>
    <path d="M370 200 L370 165 L400 165 L400 200"/>
    <path d="M85 165 L85 130 L160 130 L160 200"/>
    <path d="M122.5 130 L122.5 95 L250 95 L250 200"/>
    <path d="M186 95 L186 60 L385 60 L385 165"/>
    <path d="M40 112 L430 112" stroke-dasharray="5 4" stroke-width="1"/>
    <path d="M36 165 L40 165 M36 130 L40 130 M36 95 L40 95 M36 60 L40 60" stroke-width="1"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="70" y="216">1</text><text x="100" y="216">2</text><text x="160" y="216">4</text><text x="250" y="216">7</text><text x="370" y="216">11</text><text x="400" y="216">12</text>
    <text x="28" y="169">1</text><text x="28" y="134">2</text><text x="28" y="99">3</text><text x="28" y="64">4</text>
    <text x="235" y="240">Data points. Height of a join = distance at which the merge happened.</text>
    <text x="330" y="107">cut here: 3 clusters</text>
  </g>
</svg>
<figcaption>Single-linkage dendrogram for the points 1, 2, 4, 7, 11, 12. Cutting at height 2.5 gives the clusters {1, 2, 4}, {7} and {11, 12}.</figcaption>
</figure>

**Complete linkage** disagrees from step 4 on. It measures {1,2,4} to {7} by the farthest pair, 1 and 7, a distance of 6, while {7} to {11,12} is only 5. So 7 joins the right group instead. Same data, same algorithm, different linkage, different clusters.

```python
def agglomerative(points, linkage):
    """Naive agglomerative clustering of 1D points. Returns the list of merges in order."""
    combine = {"single": min, "complete": max, "average": lambda d: sum(d) / len(d)}[linkage]
    clusters = [[p] for p in points]
    merges = []
    while len(clusters) > 1:
        best = None
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                dist = combine([abs(p - q) for p in clusters[a] for q in clusters[b]])
                if best is None or dist < best[0]:
                    best = (dist, a, b)
        dist, a, b = best
        merges.append((sorted(clusters[a]), sorted(clusters[b]), dist))
        clusters[a] = clusters[a] + clusters[b]
        del clusters[b]
    return merges


def test_linkage_changes_the_hierarchy():
    pts = [1, 2, 4, 7, 11, 12]
    single = agglomerative(pts, "single")
    complete = agglomerative(pts, "complete")
    assert [m[2] for m in single] == [1, 1, 2, 3, 4]
    assert single[3] == ([1, 2, 4], [7], 3)             # 7 joins the left group
    assert complete[3] == ([7], [11, 12], 5)            # 7 joins the right group
    assert complete[4] == ([1, 2, 4], [7, 11, 12], 11)
```

### Tradeoffs

| | Hierarchical | k-means |
|---|---|---|
| Number of clusters | Chosen afterwards by cutting the tree | Chosen before running |
| Output | A full hierarchy | One flat partition |
| Deterministic | Yes | No, depends on initialization |
| Distance | Any distance or similarity | Euclidean (it needs means) |
| Cost | $O(n^2)$ memory, $O(n^2)$ to $O(n^3)$ time | $O(nkd)$ per iteration |
| Scale | Thousands of points | Millions |

The naive algorithm above recomputes every pairwise distance on each pass and is slower still. Real implementations keep an $n \times n$ distance matrix and update it after each merge. Either way, the quadratic memory is what limits hierarchical clustering to small and medium datasets. Like k-means, the merges are greedy and are never undone.

Hierarchical clustering is the natural choice when the hierarchy itself is the point (taxonomies, gene expression families) or when you want to inspect the structure before committing to a number of clusters.

## Gaussian mixture models and EM

### From hard to soft clusters

k-means makes two rigid choices: every cluster is a round ball, and every point belongs to exactly one cluster. A point halfway between two centroids is assigned to one of them with the same certainty as a point sitting on a centroid.

A **Gaussian mixture model** replaces both choices with probability. It is a **generative model**, a story about how the data was produced:

1. Pick a cluster $j$ at random, with probability $\pi_j$ (the **mixing weights**, which sum to 1).
2. Draw the point from that cluster's Gaussian distribution, with mean $\mu_j$ and covariance $\Sigma_j$.

The density of a point is therefore a weighted sum of Gaussian bumps:

$$
p(x) = \sum_{j=1}^{k} \pi_j \, \mathcal{N}(x \mid \mu_j, \Sigma_j)
$$

Each cluster now has its own size ($\pi_j$), location ($\mu_j$) and shape ($\Sigma_j$, which can be stretched and rotated). Which cluster generated each point is not observed. It is a **latent variable**.

### Why we cannot just maximize the likelihood

As in [linear models](./linear-models#why-squared-error-the-maximum-likelihood-view), we want the parameters that make the data most probable. The log-likelihood is

$$
\log L = \sum_{i=1}^{n} \log \sum_{j=1}^{k} \pi_j \, \mathcal{N}(x_i \mid \mu_j, \Sigma_j)
$$

The sum sits *inside* the logarithm, so the log cannot reach the exponentials in the Gaussians, and setting the derivative to zero does not give a formula for the parameters. There is a chicken-and-egg structure, though:

- If we knew which cluster each point came from, fitting would be trivial: for each cluster, compute the mean and variance of its points.
- If we knew the parameters, we could compute the probability that each point came from each cluster.

The **expectation-maximization (EM)** algorithm alternates between the two, exactly as k-means alternates between assignments and centroids.

### The EM algorithm

**E-step (expectation).** With the current parameters, compute for each point the probability that it came from each cluster. This is Bayes' rule, and the result $r_{ij}$ is called the **responsibility** of cluster $j$ for point $i$:

$$
r_{ij} = \frac{\pi_j \, \mathcal{N}(x_i \mid \mu_j, \Sigma_j)}{\sum_{l=1}^{k} \pi_l \, \mathcal{N}(x_i \mid \mu_l, \Sigma_l)}
$$

The numerator is "how common is cluster $j$, times how well does it explain this point". The denominator normalizes so that each point's responsibilities sum to 1.

**M-step (maximization).** Refit each cluster using every point, weighted by responsibility. Let $n_j = \sum_i r_{ij}$ be the effective number of points in cluster $j$. Then

$$
\mu_j = \frac{1}{n_j}\sum_{i} r_{ij}\, x_i,
\qquad
\Sigma_j = \frac{1}{n_j}\sum_{i} r_{ij}\,(x_i - \mu_j)(x_i - \mu_j)^\top,
\qquad
\pi_j = \frac{n_j}{n}
$$

These are the ordinary formulas for a mean, a covariance and a proportion, with fractional membership in place of 0/1 membership.

**A small E-step and M-step by hand.** Seven points on a line: 0, 1, 2, 4, 6, 7, 8. Two clusters with current means 1 and 7, both with variance 1 and weight 0.5. The points 0, 1, 2 are so much closer to mean 1 that their responsibilities are essentially (1, 0). The points 6, 7, 8 are (0, 1). The point 4 is 3 away from both means, so both clusters explain it equally well and its responsibilities are (0.5, 0.5). In the M-step, cluster 1 has effective size $n_1 = 3.5$ and its new mean is

$$
\mu_1 = \frac{0 + 1 + 2 + 0.5 \times 4}{3.5} = \frac{5}{3.5} \approx 1.43
$$

The ambiguous point pulls both means toward it, with half strength each. k-means would have had to give it entirely to one side.

### Why EM works

A full proof takes some machinery, but the reason can be stated simply. The log-likelihood is hard to maximize directly, so EM builds an easier function that sits below it everywhere and touches it at the current parameters. The E-step builds that lower bound (computing the responsibilities is what makes it touch). The M-step maximizes the bound, which has a closed-form answer. Since the bound touches the true log-likelihood at the old parameters and the new parameters make the bound higher, the true log-likelihood at the new parameters must be at least as high as before.

So **the log-likelihood never decreases from one EM iteration to the next**, and it converges, though possibly to a local maximum. This guarantee is also a debugging tool: if your log-likelihood ever goes down, there is a bug.

### EM in NumPy

A one-dimensional mixture: 300 points from a Gaussian with mean 0 and standard deviation 1, and 700 from a Gaussian with mean 5 and standard deviation 1.5. EM is told only that there are two components.

```python
def gaussian_pdf(x, mean, var):
    return np.exp(-(x - mean) ** 2 / (2 * var)) / np.sqrt(2 * np.pi * var)


def em_gmm_1d(x, means, variances, weights, iters=100):
    log_likelihoods = []
    for _ in range(iters):
        # E-step: responsibilities, an n x k matrix whose rows sum to 1.
        weighted = weights * gaussian_pdf(x[:, None], means, variances)
        log_likelihoods.append(float(np.log(weighted.sum(axis=1)).sum()))
        resp = weighted / weighted.sum(axis=1, keepdims=True)
        # M-step: weighted mean, variance and proportion for each component.
        n_j = resp.sum(axis=0)
        means = (resp * x[:, None]).sum(axis=0) / n_j
        variances = (resp * (x[:, None] - means) ** 2).sum(axis=0) / n_j
        weights = n_j / len(x)
    return means, variances, weights, log_likelihoods


rng = np.random.default_rng(0)
x_mix = np.concatenate([rng.normal(0, 1, 300), rng.normal(5, 1.5, 700)])

means, variances, weights, log_liks = em_gmm_1d(
    x_mix, means=np.array([-1.0, 1.0]), variances=np.array([1.0, 1.0]), weights=np.array([0.5, 0.5])
)

assert np.allclose(means, [0, 5], atol=0.1)                  # recovered: -0.06 and 4.93
assert np.allclose(np.sqrt(variances), [1, 1.5], atol=0.1)   # 0.99 and 1.41
assert np.allclose(weights, [0.3, 0.7], atol=0.01)           # 0.30 and 0.70
assert all(b >= a - 1e-9 for a, b in zip(log_liks, log_liks[1:]))   # never decreases
```

The hand computation from above, checked:

```python
def test_one_em_step_by_hand():
    pts = np.array([0.0, 1.0, 2.0, 4.0, 6.0, 7.0, 8.0])
    weighted = 0.5 * gaussian_pdf(pts[:, None], np.array([1.0, 7.0]), np.array([1.0, 1.0]))
    resp = weighted / weighted.sum(axis=1, keepdims=True)
    assert np.allclose(resp[3], [0.5, 0.5])                   # the point 4 is shared equally
    assert np.allclose(resp[:3, 0], 1, atol=1e-3) and np.allclose(resp[4:, 1], 1, atol=1e-3)
    new_means = (resp * pts[:, None]).sum(axis=0) / resp.sum(axis=0)
    assert np.allclose(new_means, [5 / 3.5, 23 / 3.5], atol=1e-3)
```

Compare with k-means on the same data. k-means splits the points at the midpoint between its two centroids, which ignores the fact that the right-hand cluster is wider, so it hands the wide cluster's left tail to the narrow cluster:

```python
km_centers, km_labels, _ = kmeans(x_mix[:, None], np.array([[-1.0], [1.0]]))
km_share = np.bincount(km_labels) / len(x_mix)
assert km_share[0] > 0.32          # k-means puts about 33% in the left cluster. The truth is 30%
assert abs(weights[0] - 0.30) < abs(km_share[0] - 0.30)
```

### k-means is a special case of EM

Take a GMM and impose two restrictions: every component has the same spherical covariance $\sigma^2 I$, and equal weights. Then let $\sigma^2$ shrink toward 0. The responsibilities become winner-take-all (1 for the nearest mean, 0 for the others), so the E-step turns into "assign each point to the nearest centroid" and the M-step into "move each centroid to the mean of its points". That is Lloyd's algorithm.

| | k-means | GMM with EM |
|---|---|---|
| Assignment | Hard: one cluster per point | Soft: a probability for each cluster |
| Cluster shape | Spherical, equal size | Ellipses of any size and orientation |
| Objective | Sum of squared distances | Log-likelihood |
| Step 1 | Assign to nearest centroid | E-step: compute responsibilities |
| Step 2 | Centroid = mean of members | M-step: weighted mean, covariance, weight |
| Parameters per cluster | A mean | A mean, a covariance and a weight |
| Speed | Faster | Slower, more parameters to estimate |

### Practical points

- **Initialization.** EM also finds local optima. Initialize from a k-means solution and use several restarts.
- **Collapsing components.** If a component centers itself on a single data point and shrinks its variance toward 0, the density at that point goes to infinity and so does the likelihood. This is a degenerate solution, not a good fit. Implementations add a small constant to the variances or covariance diagonals to prevent it.
- **Covariance type.** A full covariance matrix has $d(d+1)/2$ parameters per component, which is a lot in high dimensions. Restricting to diagonal or spherical covariances trades flexibility for stability.
- **Choosing $k$.** Likelihood always improves with more components, so penalize complexity. The Bayesian information criterion, $\text{BIC} = p \ln n - 2 \ln \hat{L}$ with $p$ parameters, is the usual choice (lower is better). Held-out log-likelihood also works.
- **More than clustering.** A fitted GMM is a density estimate. Points with very low density under the model are candidate anomalies (see [Anomaly detection](#anomaly-detection)), and you can sample new points from it.

EM is far more general than mixtures. It applies to any model with latent variables, including hidden Markov models (see [Hidden Markov models and Baum-Welch](../nlp/pre-transformer-nlp#hidden-markov-models) in Pre-transformer NLP).

## Other methods worth knowing

**DBSCAN** defines clusters as dense regions separated by sparse ones. A point with at least `min_samples` neighbors within radius `eps` is a core point, connected core points form a cluster, and points in no dense region are labeled noise. It finds clusters of arbitrary shape, does not need $k$, and has an explicit notion of outliers. It struggles when clusters have very different densities, and choosing `eps` is hard in high dimensions.

**Spectral clustering** builds a similarity graph over the points and clusters using the eigenvectors of a matrix derived from that graph. It can separate shapes such as concentric rings that defeat k-means.

Spectral clustering is developed in [Spectral graph theory](../math/spectral-graph-theory#spectral-clustering).

## Evaluating a clustering

Without labels there is no single correct score. The options:

- **Internal measures** use only the data and the clustering: inertia, silhouette, BIC for mixtures. They reward compact, well-separated clusters, which builds in the same assumptions k-means makes.
- **External measures** compare against known labels when some exist, for example the adjusted Rand index or normalized mutual information. Both account for the fact that cluster numbering is arbitrary.
- **Stability.** Recluster after resampling the data or changing the seed. Structure that disappears was probably not real.
- **Usefulness.** Can a person look at the clusters and name them? Do they improve the downstream task they were made for? In practice this is the test that counts.

## Anomaly detection

**Anomaly detection** (or outlier detection) looks for the few observations that do not fit the pattern of the rest: a fraudulent transaction, a failing machine, a corrupted record. It is usually unsupervised, and it starts from the question clustering asks: what does the bulk of the data look like?

Detecting unusual inputs to a trained classifier is covered in [Robustness and uncertainty](./robustness-and-uncertainty#out-of-distribution-detection).

### What counts as an anomaly

Three kinds are worth separating, because they need different features.

- A **point anomaly** is unusual on its own: a 50,000 dollar purchase on a card that normally spends 50.
- A **contextual anomaly** is ordinary in general and unusual in its context: 30°C is a normal temperature, but not in January in Oslo. The context (time, location, user) must be part of the features.
- A **collective anomaly** is a group of individually normal points that is unusual together: a heartbeat trace that goes flat for ten seconds, where each reading is a value seen all the time.

Why not train a classifier? With thousands of labeled anomalies you should (see [imbalanced data](./evaluation-metrics#imbalanced-data)). Usually labels are few or absent, because confirming an anomaly takes an investigation. And anomalies are **heterogeneous**: a classifier learns the kinds of fraud it has seen, while the next fraud will be a new kind. So turn the problem around: model what normal looks like, which you have plenty of data for, and score each point by how badly it fits. The methods below differ in what "fits" means.

### Distance and density baselines

**Z-scores.** Standardize each feature and flag values more than about 3 standard deviations from the mean. This assumes one roughly bell-shaped clump. With two modes it fails completely: a point in the empty gap between them sits near the overall mean and gets a z-score near zero.

**Mahalanobis distance.** Per-feature z-scores also miss points that are ordinary in every coordinate and unusual in combination, such as a person 190 cm tall who weighs 50 kg. The [Mahalanobis distance](../math/distributions#the-multivariate-normal), $\sqrt{(x - \mu)^\top \Sigma^{-1} (x - \mu)}$, measures distance from the mean in standard deviations along the data's own correlated directions. It still assumes a single elliptical clump, and outliers distort the mean and covariance it relies on.

**GMM likelihood.** For several clumps, fit a [Gaussian mixture](#gaussian-mixture-models-and-em) and score each point by its density $p(x)$ under the model. This generalizes Mahalanobis distance to several ellipses.

**k-NN distance.** Make no shape assumption: score each point by the distance to its $k$-th nearest neighbor. Isolated points have distant neighbors.

```python
def precision_at_k(scores, is_anomaly, k):
    """Of the k highest-scoring points, the fraction that are true anomalies."""
    return float(np.mean(is_anomaly[np.argsort(-scores)[:k]]))


base_rng = np.random.default_rng(7)
two_modes = np.concatenate([base_rng.normal(-5, 1, 500), base_rng.normal(5, 1, 500), [0.0]])
z_scores = np.abs(two_modes - two_modes.mean()) / two_modes.std()
assert z_scores[-1] < 0.05 and z_scores[-1] == z_scores.min()   # the gap point looks like the most normal one

mix_means, mix_vars, mix_weights, _ = em_gmm_1d(
    two_modes, means=np.array([-1.0, 1.0]), variances=np.array([1.0, 1.0]), weights=np.array([0.5, 0.5])
)
density = (mix_weights * gaussian_pdf(two_modes[:, None], mix_means, mix_vars)).sum(axis=1)
assert np.argmin(density) == len(two_modes) - 1                 # under the mixture it is the least likely


def mahalanobis(X):
    centered = X - X.mean(axis=0)
    inv_cov = np.linalg.inv(np.cov(X, rowvar=False))
    return np.sqrt(np.einsum("ij,jk,ik->i", centered, inv_cov, centered))


X_corr = base_rng.multivariate_normal([0, 0], [[1.0, 0.9], [0.9, 1.0]], 1000)
X_corr = np.vstack([X_corr, [1.5, -1.5]])                        # each coordinate is only 1.5 sd out
per_feature_z = np.abs((X_corr - X_corr.mean(axis=0)) / X_corr.std(axis=0)).max(axis=1)
assert np.sum(per_feature_z > per_feature_z[-1]) > 100           # over 100 points look more extreme
assert np.argmax(mahalanobis(X_corr)) == len(X_corr) - 1         # Mahalanobis distance 6.3: the clear maximum
```

### Local outlier factor

k-NN distance uses one global scale, which breaks when clusters have different densities. A point 2 units from a tight cluster is far out of place, while inside a diffuse cluster neighbors 2 units apart are routine. No single cutoff handles both. The **local outlier factor (LOF)** fixes this by comparing each point's density with the density *of its own neighbors*.

With $N_k(p)$ the $k$ nearest neighbors of $p$ and $k\text{-dist}(o)$ the distance from $o$ to its $k$-th neighbor:

1. The **reachability distance** from $p$ to a neighbor $o$ is $\max\bigl(k\text{-dist}(o),\ d(p, o)\bigr)$: the true distance, but never less than $o$'s own neighborhood radius. This smooths out the noise among points that are all close together.
2. The **local reachability density** of $p$ is the inverse of its mean reachability distance to its neighbors: $\operatorname{lrd}(p) = 1 \big/ \operatorname{mean}_{o \in N_k(p)} \operatorname{reach}(p, o)$.
3. The score is the ratio of the neighbors' density to the point's own:

$$
\operatorname{LOF}(p) = \frac{1}{k} \sum_{o \in N_k(p)} \frac{\operatorname{lrd}(o)}{\operatorname{lrd}(p)}
$$

A point deep inside any cluster, dense or diffuse, has about the same density as its neighbors, so its LOF is near 1. A point whose neighbors are much denser than it is has a LOF well above 1. The brute-force version below takes $O(n^2)$ time and memory for the distance matrix.

```python
def lof_scores(X, k):
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(D, np.inf)
    nbrs = np.argsort(D, axis=1)[:, :k]                      # each point's k nearest neighbors
    k_dist = D[np.arange(len(X)), nbrs[:, -1]]               # distance to the k-th neighbor
    reach = np.maximum(k_dist[nbrs], np.take_along_axis(D, nbrs, axis=1))
    lrd = 1 / reach.mean(axis=1)
    return lrd[nbrs].mean(axis=1) / lrd, k_dist


lof_rng = np.random.default_rng(1)
tight = lof_rng.normal([0, 0], 0.3, (150, 2))
diffuse = lof_rng.normal([10, 0], 2.5, (150, 2))
X_lof = np.vstack([tight, diffuse, [[1.8, 1.8]]])            # planted: just outside the tight cluster
lof, k_dist = lof_scores(X_lof, k=10)

assert np.argmax(lof) == 300 and lof[300] > 9                # LOF 9.9, the highest by a wide margin
assert abs(np.median(lof[:150]) - 1) < 0.1 and abs(np.median(lof[150:300]) - 1) < 0.1   # both clusters near 1
assert np.sum(k_dist > k_dist[300]) >= 10                    # plain k-NN distance ranks 16 diffuse points above it
```

### Isolation forest

The **isolation forest** (Liu, Ting and Zhou, 2008) skips distances and densities. Its observation: anomalies are few and different, so they are **easy to separate from everything else with random cuts**. Build a tree by picking a random feature and a random split value between that feature's minimum and maximum, and recurse on both sides until every point is alone. A point far from the crowd tends to be cut off within the first few splits. A point in the middle of a cluster needs many splits before it is alone. The **path length** $h(x)$, the depth at which $x$ is isolated, is the raw signal, averaged over many random trees.

To make depths comparable across sample sizes, divide by $c(n)$, the average depth at which such a tree isolates a point among $n$. The tree has the structure of a binary search tree built from random insertions, which gives

$$
c(n) = 2 H_{n-1} - \frac{2(n - 1)}{n}, \qquad s(x) = 2^{-\,\mathbb{E}[h(x)] \,/\, c(n)}
$$

where $H_i$ is the harmonic number $1 + \frac{1}{2} + \dots + \frac{1}{i} \approx \ln i + 0.577$. A point isolated almost immediately scores near 1, a point of average depth scores exactly 0.5, and points deep in the crowd score below that.

Two details make it fast. Each tree is built on a small random **subsample** of size $\psi$ (256 in the original paper), and trees stop growing at depth $\lceil \log_2 \psi \rceil$, since only short paths matter. A leaf that still holds $m$ points adds $c(m)$ to the depth as an estimate of the unbuilt subtree. Building $t$ trees costs $O(t\,\psi \log \psi)$ and scoring a point costs $O(t \log \psi)$, independent of the dataset size.

```python
def c_factor(n):
    return 0.0 if n <= 1 else 2 * sum(1 / i for i in range(1, n)) - 2 * (n - 1) / n


def expected_isolation_depths(n_max):
    """E[depth] by recurrence: one of the n - 1 gaps is cut uniformly, and the point lands on a side."""
    E = [0.0, 0.0]
    for n in range(2, n_max + 1):
        E.append(1 + sum((i / n) * E[i] + ((n - i) / n) * E[n - i] for i in range(1, n)) / (n - 1))
    return E


depths = expected_isolation_depths(60)
assert all(abs(depths[n] - c_factor(n)) < 1e-9 for n in range(2, 61))    # the formula matches the recurrence


def grow_itree(X, rng, depth, max_depth):
    if len(X) <= 1 or depth >= max_depth or np.all(X == X[0]):
        return len(X)                                        # leaf: how many points stopped here
    f = rng.choice(np.flatnonzero(X.max(axis=0) > X.min(axis=0)))
    split = rng.uniform(X[:, f].min(), X[:, f].max())
    left = X[:, f] < split
    return f, split, grow_itree(X[left], rng, depth + 1, max_depth), grow_itree(X[~left], rng, depth + 1, max_depth)


def path_lengths(X, tree, depth=0):
    if not isinstance(tree, tuple):
        return np.full(len(X), depth + c_factor(tree))
    f, split, left_tree, right_tree = tree
    out = np.empty(len(X))
    left = X[:, f] < split
    out[left] = path_lengths(X[left], left_tree, depth + 1)
    out[~left] = path_lengths(X[~left], right_tree, depth + 1)
    return out


def isolation_forest_scores(X, n_trees=100, sample_size=256, seed=0):
    rng = np.random.default_rng(seed)
    m = min(sample_size, len(X))
    max_depth = int(np.ceil(np.log2(m)))
    total = np.zeros(len(X))
    for _ in range(n_trees):
        sample = X[rng.choice(len(X), m, replace=False)]
        total += path_lengths(X, grow_itree(sample, rng, 0, max_depth))
    return 2 ** (-(total / n_trees) / c_factor(m))


if_rng = np.random.default_rng(3)
X_if = np.vstack([
    if_rng.normal([0, 0], 1, (300, 2)), if_rng.normal([8, 8], 1, (300, 2)),      # two normal clusters
    [[-6, 8], [14, 0], [0, 12], [9, -5], [15, 15]],                              # five planted outliers
])
planted = np.arange(len(X_if)) >= 600
if_scores = isolation_forest_scores(X_if)
assert precision_at_k(if_scores, planted, 5) == 1.0          # the five planted points score highest
assert if_scores[planted].min() > 0.7 and np.median(if_scores) < 0.5
```

### Reconstruction error

A third idea: learn to **compress** normal data, and flag what compresses badly. An [autoencoder](../deep-learning/generative-models#from-autoencoders-to-vaes) squeezes each input through a narrow bottleneck and reconstructs it. Trained on mostly normal data it learns the regularities of normal data, so an input that breaks them comes back distorted, and the reconstruction error $\lVert x - \hat{x} \rVert^2$ is the score.

[PCA](./features-and-dimensionality#dimensionality-reduction-with-pca) is the linear special case: project onto the top $k$ principal components and back. The error is the squared distance from the point to the subspace where the data lives. Below, the data lies near a 2D plane inside 6 dimensions, and the anomalies sit off the plane while staying ordinary in every single coordinate.

```python
def pca_reconstruction_error(X, k):
    mean = X.mean(axis=0)
    _, _, Vt = np.linalg.svd(X - mean, full_matrices=False)
    V = Vt[:k].T                                             # top k principal directions
    reconstruction = (X - mean) @ V @ V.T + mean
    return ((X - reconstruction) ** 2).sum(axis=1)


pca_rng = np.random.default_rng(5)
plane = pca_rng.normal(size=(2, 6))
X_plane = pca_rng.normal(size=(500, 2)) @ plane + pca_rng.normal(0, 0.1, (500, 6))
off_plane_dirs = np.linalg.svd(plane)[2][2:]                 # unit directions orthogonal to the plane
X_off = 0.5 * pca_rng.normal(size=(5, 2)) @ plane + 1.2 * off_plane_dirs[pca_rng.integers(4, size=5)]
X_pca = np.vstack([X_plane, X_off])
off_plane = np.arange(len(X_pca)) >= 500

largest_z = np.abs((X_pca - X_pca.mean(axis=0)) / X_pca.std(axis=0)).max(axis=1)
assert precision_at_k(largest_z, off_plane, 5) == 0.0                         # z-scores find none of them
assert precision_at_k(pca_reconstruction_error(X_pca, 2), off_plane, 5) == 1.0
assert pca_reconstruction_error(X_pca, 6).max() < 1e-20                       # too much capacity: no signal
```

The last line is the failure mode. A model with too much capacity reconstructs **everything** well, anomalies included: with all 6 components PCA is the identity, and a large autoencoder can learn something close to it. Training data that contains many anomalies has the same effect, since the model learns them as normal.

One more name to recognize: the **one-class SVM** fits a boundary, usually with an RBF [kernel](./svm-and-knn#kernels), that encloses most of the training data and flags points outside it.

| Method | Scores a point by | Strong when | Weak when |
|---|---|---|---|
| Z-score, Mahalanobis | Distance from the mean in standard deviations | One elliptical clump, few features | Several modes, outliers distorting the estimates |
| GMM likelihood | Density under a fitted mixture | A few elliptical clumps | High dimensions, wrong number of components |
| k-NN distance, LOF | Distance to neighbors, or density relative to neighbors | Clusters of different density (LOF), any shape | Large $n$ (quadratic cost), high dimensions |
| Isolation forest | How few random splits isolate it | Large tabular data, little tuning | Anomalies visible only in combinations of features, since splits are axis-aligned |
| Reconstruction error | How badly a compressor reproduces it | Structured data (images, sensors, correlated features) | Too much capacity, contaminated training data |

### Evaluating without labels

A detector that has never been checked against reality is untested, however sensible its scores look. What can be done:

- **Label a small audit set.** Have an expert review the top 100 scores and a random 100 of the rest. The first gives **precision at k** (of the $k$ alerts raised, how many were real), which matches how alerts are consumed. The second hints at what is being missed.
- **Inject synthetic anomalies.** Corrupt some normal records in realistic ways (swap fields, scale a value by 10) and measure how many are recovered. This tests only the kinds of anomaly you thought of.
- **Check stability.** Refit with another seed, subsample or $k$. If the top-ranked points change completely, the ranking is noise.
- **Treat the contamination parameter as a guess.** Libraries ask for the expected fraction of anomalies and turn it into a score threshold. Set it to 1% and 1% of points are flagged, whether or not any are anomalous.
- **Use an alert budget.** In practice capacity sets the threshold: if analysts can review 50 cases a day, send the top 50 and track their precision over time.

### Practical issues

- **Scale the features.** Distance and density methods inherit every [scaling](./features-and-dimensionality#scaling) problem of k-means. Isolation forests are far less sensitive, since each split looks at one feature's own range.
- **Seasonality.** In [time series](./time-series), high traffic at noon on a Monday is not an anomaly. Model the expected pattern (trend, daily and weekly cycles) and run detection on the residuals.
- **Concept drift.** Normal changes: new products, new user behavior, a new sensor. Refit on a rolling window and monitor the alert rate.
- **Feedback loops.** Once analysts act on alerts, new labels come only from flagged cases, so you learn nothing about what the detector misses. Keep reviewing a small random sample of unflagged cases.

## Common traps

- **"k-means finds the best clustering."** It finds a local minimum of its objective. Use k-means++ and restarts.
- **"Lower inertia means a better clustering."** Only when comparing runs with the same $k$. Inertia always falls as $k$ rises.
- **"The algorithm found clusters, so the data has clusters."** k-means will partition uniform noise into $k$ tidy groups. Finding a partition is not evidence of structure.
- **Forgetting to scale.** All the methods here are built on distance.
- **Using k-means on non-spherical data** and trusting the result. Plot it, or use a GMM, DBSCAN or spectral clustering.
- **"EM finds the maximum likelihood solution."** It finds a local maximum, and the true maximum of a GMM likelihood is a degenerate collapsed component anyway.
- **"Cluster 0 means the same thing across runs."** Labels are arbitrary and can permute from run to run.
- **"Hierarchical clustering avoids choosing k."** It postpones the choice. You still choose where to cut, and you choose the linkage.
- **"The detector flagged 1% of the data, so 1% is anomalous."** The contamination setting decided that number before the detector saw any data. An anomaly score is a ranking. Whether the top of the ranking is real has to be checked on labeled cases.
- **Using z-scores on data that is not one clump.** With several modes or correlated features, the strangest points can have unremarkable z-scores. Use a density, neighbor or isolation method that matches the shape of the data.

## Explain it simply

Imagine a table covered in loose buttons and no instructions except "sort these".

**k-means** is deciding in advance to use three bowls. Put the bowls down anywhere. Every button goes to the nearest bowl. Then slide each bowl to the middle of its own buttons. Some buttons are now nearer a different bowl, so move them, and slide the bowls again. Keep going until nothing moves. It is fast and simple. It also depends on where you first put the bowls, and it assumes each kind of button forms a round pile.

**Hierarchical clustering** uses no bowls. Find the two most alike buttons and glue them together. Then glue the next two most alike things, where a "thing" may be a single button or a glued clump. Keep going until everything is one big clump. The record of what got glued when is a family tree of buttons, and you can read off two groups, or five, or twenty from the same tree.

**A Gaussian mixture** admits that some buttons could reasonably go in more than one pile. Instead of forcing a choice, each button is recorded as "70% this pile, 30% that pile", and each pile is described by where its center is and how spread out it is, in each direction. The fitting loop is the same back-and-forth as with the bowls: guess the piles, work out how strongly each button belongs to each one, use those strengths to describe the piles again, and repeat.

In every case there is no answer key. The sorting is good if it is useful to you.

## Practice questions

1. State the k-means objective and the two steps of Lloyd's algorithm.
2. Why is k-means guaranteed to converge? Is it guaranteed to find the best clustering?
3. What does k-means++ do, and why does it help?
4. How would you choose the number of clusters?
5. Name three kinds of data on which k-means performs poorly.
6. What is the difference between single and complete linkage, and how does it affect the clusters?
7. What is a dendrogram, and how do you get a flat clustering from it?
8. Describe the E-step and the M-step for a Gaussian mixture model.
9. In what sense is k-means a special case of EM for GMMs?
10. Why can the likelihood of a GMM become infinite, and what is done about it?
11. A dataset has one tight cluster and one diffuse cluster. Why can k-NN distance miss an outlier sitting just outside the tight cluster, and how does the local outlier factor catch it?
12. In an isolation forest, why do anomalies have short path lengths, and what does a score of 0.5 mean?

::: details Answers
1. Minimize the total squared distance from each point to its assigned centroid. Assignment step: assign each point to the nearest centroid. Update step: move each centroid to the mean of its assigned points. Repeat until assignments stop changing.
2. Each step can only lower the objective or leave it the same, and there are finitely many assignments, so it must stop. It converges to a local minimum that depends on the initialization, not necessarily the global one.
3. It picks initial centers one at a time, each with probability proportional to its squared distance from the nearest center already chosen. The centers start spread out, which avoids placing two in the same true cluster and leads to better and more consistent solutions.
4. Plot inertia against $k$ and look for an elbow, choose the $k$ with the highest mean silhouette score, use BIC for a mixture model, check stability across resamples, and above all let the purpose of the clustering constrain the choice.
5. Elongated or otherwise non-spherical clusters, clusters with very different sizes or densities, non-convex shapes such as rings or crescents, data with strong outliers, and data with unscaled features.
6. Single linkage uses the closest pair of points between two clusters and tends to chain clusters together into long strings. Complete linkage uses the farthest pair and produces compact clusters of similar diameter.
7. A tree that records the order of merges, with the height of each join equal to the distance at which the merge happened. Cut it with a horizontal line at a chosen height. Each branch crossed by the line is one cluster.
8. E-step: with parameters fixed, compute each point's responsibilities, the posterior probability that each component generated it, by Bayes' rule. M-step: with responsibilities fixed, re-estimate each component's mean, covariance and mixing weight as responsibility-weighted averages.
9. With equal mixing weights and a shared spherical covariance whose variance goes to 0, responsibilities become 0 or 1 (all weight to the nearest mean). The E-step becomes nearest-centroid assignment and the M-step becomes averaging the assigned points.
10. A component can place its mean exactly on one data point and shrink its variance toward 0, sending the density at that point to infinity. Implementations add a small regularization term to the covariances, and the degenerate solutions are avoided in favor of a sensible local maximum.
11. k-NN distance applies one global scale. Ordinary points in the diffuse cluster have larger neighbor distances than the outlier does, so they outrank it. LOF divides the density of a point's neighbors by the point's own density. Inside either cluster that ratio is about 1, while the outlier's neighbors (members of the tight cluster) are far denser than it is, so its ratio is large.
12. Each tree splits on a random feature at a random value. A point far from the rest is likely to be cut off alone after a few splits, while a point inside a cluster needs many splits to be separated from its close neighbors. The score is $2^{-\mathbb{E}[h(x)]/c(n)}$, so 0.5 means the average path length equals $c(n)$, the expected isolation depth for a sample of that size: an unremarkable point. Scores near 1 mean very short paths.
:::

## Further reading

- [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/) (Hastie, Tibshirani, Friedman), free PDF. Section 14.3 covers cluster analysis, and Section 8.5 covers the EM algorithm.
- [An Introduction to Statistical Learning](https://www.statlearning.com/), Chapter 12 (unsupervised learning), free PDF.
- [Stanford CS229 lecture notes](https://cs229.stanford.edu/main_notes.pdf), the chapters on k-means, mixtures of Gaussians and the general EM algorithm with the lower-bound derivation.
- Arthur and Vassilvitskii, [k-means++: The Advantages of Careful Seeding](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf) (2007).
- Ester, Kriegel, Sander and Xu, [A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise](https://cdn.aaai.org/KDD/1996/KDD96-037.pdf) (1996), the DBSCAN paper.
- Chandola, Banerjee and Kumar, [Anomaly Detection: A Survey](https://www-users.cse.umn.edu/~kumar001/papers/anomaly-survey.php) (ACM Computing Surveys, 2009), the standard taxonomy of point, contextual and collective anomalies.
- Breunig, Kriegel, Ng and Sander, [LOF: Identifying Density-Based Local Outliers](https://cs.fit.edu/~pkc/ml/related/breunig00sigmod.pdf) (SIGMOD 2000).
- Liu, Ting and Zhou, Isolation Forest (ICDM 2008). The Wikipedia article [Isolation forest](https://en.wikipedia.org/wiki/Isolation_forest) summarizes the algorithm and its score.
- [scikit-learn user guide: Novelty and outlier detection](https://scikit-learn.org/stable/modules/outlier_detection.html), covering isolation forest, LOF, one-class SVM and robust covariance.
- [scikit-learn user guide: Clustering](https://scikit-learn.org/stable/modules/clustering.html), with a side-by-side picture of each algorithm on differently shaped data, and [Gaussian mixture models](https://scikit-learn.org/stable/modules/mixture.html).
