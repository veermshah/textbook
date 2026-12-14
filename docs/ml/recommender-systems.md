---
title: "Recommender systems and learning to rank"
description: "Collaborative filtering, matrix factorization with ALS and SGD, two-tower retrieval, learning to rank, NDCG and cold start, built from scratch."
seoTitle: "Recommender systems and learning to rank, explained"
---

# Recommender systems and learning to rank

A **recommender system** picks, for one user at one moment, a short ordered list of items from a catalog far too large to browse: videos, products, songs, posts, jobs. **Learning to rank** is the family of methods that train a model to put that list in the right order, rather than to predict a single number for each item in isolation.

## Where this fits

Most of the [machine learning](./supervised-learning) chapters predict one label for one example. A recommender is different in three ways that drive everything in this chapter:

1. **The data is a sparse matrix of interactions, not a table of labeled rows.** A store with a million users and a million products has a trillion possible (user, item) pairs, and a typical user has touched a few dozen of them.
2. **The output is an ordered list.** Getting the top three right matters far more than getting items 500 to 503 right, so the loss and the metrics have to care about position.
3. **The system creates its own training data.** Users can only click what they were shown, so yesterday's model decides what today's model learns from.

The chapter builds up from the simplest idea (recommend what similar users liked) to the methods used at scale: matrix factorization, two-tower retrieval with [approximate nearest neighbor search](../llms/retrieval-and-vector-search#approximate-nearest-neighbor-indexes), and ranking models trained with pairwise and listwise losses. The production view of the same system, with its data pipeline, feature store and monitoring, is the worked example in [ML system design](../system-design/ml-system-design#a-worked-example-recommending-videos), and [ML system design cases](../system-design/ml-design-cases) applies the ranking ideas to search and ads.

## The data: a user-item matrix

Write the interactions as a matrix $R$ with one row per user and one column per item. Entry $r_{ui}$ records what user $u$ did with item $i$, and most entries are missing.

What an entry means depends on the kind of feedback:

| Feedback | Example | What a missing entry means |
|---|---|---|
| Explicit | 1 to 5 stars | Unknown. The user has not rated it. |
| Implicit | Clicked, watched 80%, bought, played twice | Ambiguous: not seen, or seen and not wanted |

Explicit ratings are clean but scarce: most people never rate anything. Implicit signals are plentiful, and almost every production system is built on them. They bring two complications. There are **no negative labels**, only positives and unknowns. And the positives are **biased by exposure**: a user can only click what the system showed them, and is more likely to click whatever was at the top of the page.

A useful number to keep in mind is **density**, the fraction of observed entries. Netflix-style rating data is around 1% dense; implicit e-commerce data is often far below that. Every method below is a different answer to the question of how to fill in a matrix that is 99% holes.

## Content-based filtering and collaborative filtering

There are two basic sources of evidence that a user will like an item.

**Content-based filtering** uses what the items are. Describe each item with features (genre, words in the description, an embedding of its image) and build a profile of each user from the features of items they liked. Recommend items whose features match the profile.

**Collaborative filtering** ignores what the items are and uses only the pattern of who interacted with what. If many people who watched A also watched B, then B is a good suggestion for a new viewer of A, whatever A and B happen to be.

| | Content-based | Collaborative |
|---|---|---|
| Needs | Item features | Many users' interactions |
| New item with no interactions | Works | Cannot place it |
| Finds surprising links | Rarely: only what the features describe | Yes: "people who bought tents also bought this book" |
| Main weakness | Over-specializes: more of the same | Cold start and popularity bias |

Real systems combine both. The two-tower model later in the chapter is the standard way: a collaborative model whose inputs include content features, so it degrades gracefully when interaction data is thin.

## Neighborhood methods

The oldest collaborative method is the most intuitive. **Item-based k-nearest neighbors** says: to guess how user $u$ will rate item $i$, find the $k$ items most similar to $i$ that $u$ has already rated, and take a similarity-weighted average of those ratings.

Similarity between two items is computed from their columns of $R$. With **cosine similarity**, two items are similar when the same users rated them highly:

$$\operatorname{sim}(i, j) = \frac{r_{:i} \cdot r_{:j}}{\lVert r_{:i} \rVert \, \lVert r_{:j} \rVert}
\qquad
\hat r_{ui} = \frac{\sum_{j \in N_k(i;\,u)} \operatorname{sim}(i, j)\, r_{uj}}{\sum_{j \in N_k(i;\,u)} \operatorname{sim}(i, j)}$$

where $N_k(i; u)$ is the set of the $k$ items most similar to $i$ among those $u$ has rated. Production versions subtract each user's mean rating first (people use the star scale differently) and shrink similarities computed from few common users toward zero.

```python
import numpy as np

# 5 users x 5 items, 0 = not rated. Items 0-1 are one "taste", items 2-4 another.
R_small = np.array([
    [5, 4, 0, 1, 0],
    [4, 5, 1, 0, 1],
    [1, 0, 5, 4, 5],
    [0, 1, 4, 5, 4],
    [5, 5, 0, 0, 1],
], dtype=float)


def item_cosine(R):
    """Cosine similarity between every pair of item columns. O(items^2 * users)."""
    norms = np.linalg.norm(R, axis=0)
    return (R.T @ R) / np.outer(norms, norms)


def predict_item_knn(R, S, u, i, k=2):
    """Similarity-weighted average of u's ratings on the k items most similar to i."""
    rated = np.flatnonzero(R[u])
    rated = rated[rated != i]
    nbrs = rated[np.argsort(-S[i, rated])][:k]
    w = S[i, nbrs]
    return float(w @ R[u, nbrs] / w.sum())


S_items = item_cosine(R_small)
assert S_items[0, 1] > 0.9 and S_items[0, 2] < 0.3       # same taste vs different taste
# User 4 loves items 0 and 1 and gave item 4 a 1, so item 3 (the other taste) is predicted low.
assert predict_item_knn(R_small, S_items, u=4, i=3) < 2.0
```

Item-based neighbors became the industry default over user-based ones for a practical reason: item similarities are stable (two films stay similar for years) and can be precomputed in batch, while a user's neighbors change with every click. The "customers who bought this also bought" panel is this method.

Neighborhood methods have real limits. Similarity is only defined between items that share raters, so on very sparse data most pairs have no overlap and the similarity is noise. And the method has no notion of *why* items are similar, so it cannot generalize from "liked these three thrillers" to a fourth thriller nobody in the neighborhood has rated. Factorization fixes both.

## Matrix factorization

### The idea

Suppose each user and each item can be described by $k$ hidden numbers, a vector of **latent factors**, with $k$ small (say 20 to 200). A film's factors might loosely encode how much action, romance or seriousness it has; a user's factors encode how much they like each. The predicted affinity is the dot product:

$$\hat r_{ui} = p_u \cdot q_i = \sum_{f=1}^{k} p_{uf}\, q_{if}$$

Stack the user vectors as rows of $P$ (users by $k$) and the item vectors as rows of $Q$ (items by $k$). The claim is that $R \approx P Q^\top$: the huge matrix is approximately **low rank**.

<figure>
<svg viewBox="0 0 360 200" width="360" role="img" aria-label="A large sparse ratings matrix R is approximated by a tall thin user matrix P times a short wide item matrix Q transposed">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="12" y="40" width="120" height="110" rx="3"/>
    <rect x="182" y="40" width="30" height="110" rx="3" fill="currentColor" fill-opacity="0.12"/>
    <rect x="228" y="40" width="120" height="30" rx="3" fill="currentColor" fill-opacity="0.12"/>
  </g>
  <g fill="currentColor" fill-opacity="0.35">
    <rect x="22" y="50" width="10" height="10"/><rect x="62" y="50" width="10" height="10"/>
    <rect x="42" y="70" width="10" height="10"/><rect x="102" y="70" width="10" height="10"/>
    <rect x="82" y="90" width="10" height="10"/><rect x="22" y="110" width="10" height="10"/>
    <rect x="112" y="110" width="10" height="10"/><rect x="52" y="130" width="10" height="10"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="72" y="30" font-weight="600">R</text>
    <text x="72" y="170" font-size="12">users x items</text>
    <text x="72" y="186" font-size="12">mostly missing</text>
    <text x="157" y="100" font-size="20">≈</text>
    <text x="197" y="30" font-weight="600">P</text>
    <text x="197" y="170" font-size="12">users x k</text>
    <text x="288" y="30" font-weight="600">Qᵀ</text>
    <text x="288" y="92" font-size="12">k x items</text>
    <text x="288" y="130" font-size="12">r̂(u,i) = row u of P</text>
    <text x="288" y="146" font-size="12">dot column i of Qᵀ</text>
  </g>
</svg>
<figcaption>Matrix factorization. A sparse users-by-items matrix is approximated by the product of two thin matrices, one row of k numbers per user and one per item. The few observed cells (shaded) are enough to fit them.</figcaption>
</figure>

Why should this work? Because tastes are not arbitrary. If a few broad dimensions explain most of why people like what they like, then the matrix of all ratings really is close to low rank, and a few observed entries per row and column pin down the factors. This is the same structure that [PCA](./features-and-dimensionality) finds in a dense matrix, with one crucial difference: PCA (through the SVD) needs every entry, and here most are missing. So instead of decomposing $R$, we fit $P$ and $Q$ to the entries we do have.

### The objective

Let $\Omega$ be the set of observed (user, item) pairs. Real ratings also carry **biases**: some users rate everything high, some items are rated high by everyone. The standard model adds a global mean $\mu$, a user bias $b_u$ and an item bias $b_i$:

$$\hat r_{ui} = \mu + b_u + b_i + p_u \cdot q_i$$

and minimizes squared error on the observed entries plus an [L2 penalty](./supervised-learning#l2-regularization-ridge) that keeps the factors from fitting noise:

$$L = \sum_{(u,i) \in \Omega} \left(r_{ui} - \hat r_{ui}\right)^2 + \lambda \left( \sum_u \lVert p_u \rVert^2 + \sum_i \lVert q_i \rVert^2 + \sum_u b_u^2 + \sum_i b_i^2 \right)$$

The regularization is not optional. A user with three ratings has $k$ free parameters; without the penalty, their vector would memorize those three numbers exactly and predict garbage for everything else.

This loss is **not convex** in $(P, Q)$ jointly: swapping the sign of both $p_u$ and $q_i$ gives the same prediction, so there are many equivalent minima. But it is convex in $P$ when $Q$ is held fixed, and in $Q$ when $P$ is fixed. The two standard training methods exploit these two views.

### Training with SGD: deriving the update

Take one observed rating and write its error as $e_{ui} = r_{ui} - \hat r_{ui}$. The part of $L$ that involves this rating (spreading the penalty across ratings) is

$$\ell_{ui} = e_{ui}^2 + \lambda\left(\lVert p_u \rVert^2 + \lVert q_i \rVert^2 + b_u^2 + b_i^2\right)$$

Differentiate with the [chain rule](../math/calculus). Since $\partial \hat r_{ui} / \partial p_u = q_i$, and $e_{ui}$ depends on $p_u$ only through $\hat r_{ui}$ with a minus sign:

$$\frac{\partial \ell_{ui}}{\partial p_u} = -2 e_{ui}\, q_i + 2\lambda p_u
\qquad
\frac{\partial \ell_{ui}}{\partial q_i} = -2 e_{ui}\, p_u + 2\lambda q_i
\qquad
\frac{\partial \ell_{ui}}{\partial b_u} = -2 e_{ui} + 2\lambda b_u$$

A [gradient descent](../math/optimization#stochastic-and-mini-batch-gradient-descent) step moves against the gradient. Folding the 2 into the learning rate $\eta$:

$$\begin{aligned}
b_u &\leftarrow b_u + \eta\,(e_{ui} - \lambda b_u) \\
b_i &\leftarrow b_i + \eta\,(e_{ui} - \lambda b_i) \\
p_u &\leftarrow p_u + \eta\,(e_{ui}\, q_i - \lambda p_u) \\
q_i &\leftarrow q_i + \eta\,(e_{ui}\, p_u - \lambda q_i)
\end{aligned}$$

Read the factor update in words: if the prediction was too low ($e_{ui} > 0$), nudge the user's vector toward the item's vector and the item's toward the user's, so their dot product grows; if too high, push them apart. The $-\lambda p_u$ term is weight decay, a constant pull toward zero. Both factor updates must use the *old* values of $p_u$ and $q_i$.

Stochastic gradient descent loops over the observed ratings in random order, one rating at a time. Each step costs $O(k)$, so an epoch costs $O(\lvert\Omega\rvert k)$: linear in the number of ratings, not in the size of the matrix. That is what makes factorization feasible on billions of interactions.

The test below builds a toy dataset from a known low-rank model plus noise, holds out 20% of the observed ratings, and checks the two claims that matter: training loss falls, and held-out error beats simple baselines.

```python
import numpy as np


def make_ratings(n_users=150, n_items=80, rank=3, density=0.2, noise=0.3, seed=0):
    """Ratings from a true low-rank model with biases, observed at random, split 80/20."""
    rng = np.random.default_rng(seed)
    P_true = rng.normal(0, 1, (n_users, rank))
    Q_true = rng.normal(0, 1, (n_items, rank))
    bu_true = rng.normal(0, 0.5, n_users)
    bi_true = rng.normal(0, 0.5, n_items)
    full = 3.5 + bu_true[:, None] + bi_true[None, :] + P_true @ Q_true.T / np.sqrt(rank)
    users, items = np.nonzero(rng.random((n_users, n_items)) < density)
    r = full[users, items] + rng.normal(0, noise, len(users))
    order = rng.permutation(len(r))
    test_idx, train_idx = order[: len(r) // 5], order[len(r) // 5:]
    split = lambda idx: (users[idx], items[idx], r[idx])
    return split(train_idx), split(test_idx), n_users, n_items


def rmse(pred, truth):
    return float(np.sqrt(np.mean((np.asarray(pred) - truth) ** 2)))


def mf_sgd(train, n_users, n_items, k=3, lr=0.02, reg=0.05, epochs=25, seed=0):
    """Biased matrix factorization trained by SGD. One epoch is O(ratings * k)."""
    rng = np.random.default_rng(seed)
    u, i, r = train
    mu = r.mean()
    P = rng.normal(0, 0.1, (n_users, k))
    Q = rng.normal(0, 0.1, (n_items, k))
    bu, bi = np.zeros(n_users), np.zeros(n_items)
    losses = []
    for _ in range(epochs):
        for idx in rng.permutation(len(r)):
            a, b = u[idx], i[idx]
            e = r[idx] - (mu + bu[a] + bi[b] + P[a] @ Q[b])
            bu[a] += lr * (e - reg * bu[a])
            bi[b] += lr * (e - reg * bi[b])
            # Tuple assignment: both right-hand sides use the old P[a] and Q[b].
            P[a], Q[b] = P[a] + lr * (e * Q[b] - reg * P[a]), Q[b] + lr * (e * P[a] - reg * Q[b])
        pred = mu + bu[u] + bi[i] + np.sum(P[u] * Q[i], axis=1)
        losses.append(float(np.mean((r - pred) ** 2)))

    def predict(uu, ii):
        return mu + bu[uu] + bi[ii] + np.sum(P[uu] * Q[ii], axis=1)

    return predict, losses


train_set, test_set, N_USERS, N_ITEMS = make_ratings()


def test_mf_sgd_learns_and_beats_baselines():
    predict, losses = mf_sgd(train_set, N_USERS, N_ITEMS)
    assert losses[-1] < 0.25 * losses[0]                       # training loss drops a lot

    tu, ti, tr = test_set
    _, iu, ir = train_set
    global_mean = rmse(np.full(len(tr), ir.mean()), tr)
    item_sum = np.bincount(iu, weights=ir, minlength=N_ITEMS)
    item_cnt = np.bincount(iu, minlength=N_ITEMS)
    item_mean = np.where(item_cnt > 0, item_sum / np.maximum(item_cnt, 1), ir.mean())
    item_baseline = rmse(item_mean[ti], tr)
    model = rmse(predict(tu, ti), tr)
    # Roughly 1.15 (global mean), 1.07 (item mean), 0.43 (factorization) on held-out ratings.
    assert model < 0.6 * item_baseline < 0.6 * global_mean
```

The baselines are worth taking seriously. The item-mean baseline ("everyone gets the item's average rating") is what a non-personalized system does, and the gap between it and the factorization model is the value of personalization on this data.

### Training with ALS: alternating least squares

SGD treats the problem as generic non-convex optimization. **Alternating least squares (ALS)** uses its structure. Fix every item vector $Q$. Then the loss for one user is

$$L_u(p_u) = \sum_{i \in \Omega_u} \left(r_{ui} - p_u \cdot q_i\right)^2 + \lambda \lVert p_u \rVert^2$$

which is exactly [ridge regression](./supervised-learning#l2-regularization-ridge): the "features" are the item vectors $q_i$ of the items user $u$ rated, and the "targets" are their ratings. Stack those item vectors as the rows of $Q_u$ and the ratings as $r_u$. Setting the gradient to zero, $-2 Q_u^\top (r_u - Q_u p_u) + 2\lambda p_u = 0$, gives the closed form

$$p_u = \left(Q_u^\top Q_u + \lambda I\right)^{-1} Q_u^\top r_u$$

The matrix to invert is only $k$ by $k$, and $\lambda I$ makes it always invertible. Then fix $P$ and solve for each $q_i$ the same way, and alternate.

Two properties follow directly from this derivation:

- **The loss never increases.** Each half-step finds the *exact* minimizer over one block of variables with the other block fixed, so it can only lower $L$ or leave it unchanged. ALS is block coordinate descent, and the test below checks the monotone decrease.
- **It parallelizes perfectly.** Given $Q$, every user's solve is independent of every other user's. This is why Spark's MLlib ships ALS: a cluster can solve millions of small $k$ by $k$ systems in parallel, then swap roles.

The cost per sweep is $O(\lvert\Omega\rvert k^2 + (\text{users} + \text{items})\, k^3)$: forming each $Q_u^\top Q_u$ and then solving it.

```python
import numpy as np


def als(R_obs, mask, k=5, reg=1.0, sweeps=15, seed=0):
    """Alternating least squares on observed entries. Returns factors and the loss after each sweep."""
    rng = np.random.default_rng(seed)
    n_u, n_i = R_obs.shape
    P = rng.normal(0, 0.1, (n_u, k))
    Q = rng.normal(0, 0.1, (n_i, k))
    eye = np.eye(k)
    history = []
    for _ in range(sweeps):
        for a in range(n_u):                               # every user: one ridge regression
            Qa = Q[mask[a]]
            P[a] = np.linalg.solve(Qa.T @ Qa + reg * eye, Qa.T @ R_obs[a, mask[a]])
        for b in range(n_i):                               # every item: one ridge regression
            Pb = P[mask[:, b]]
            Q[b] = np.linalg.solve(Pb.T @ Pb + reg * eye, Pb.T @ R_obs[mask[:, b], b])
        err = mask * (R_obs - P @ Q.T)
        history.append(float((err ** 2).sum() + reg * ((P ** 2).sum() + (Q ** 2).sum())))
    return P, Q, history


def test_als_is_monotone_and_generalizes():
    (u, i, r), (tu, ti, tr), n_u, n_i = train_set, test_set, N_USERS, N_ITEMS
    mu = r.mean()
    mask = np.zeros((n_u, n_i), bool)
    R_obs = np.zeros((n_u, n_i))
    mask[u, i] = True
    R_obs[u, i] = r - mu                                   # center; biases are absorbed by extra rank
    P, Q, history = als(R_obs, mask)
    assert all(b <= a + 1e-9 for a, b in zip(history, history[1:]))   # never goes up
    pred = mu + np.sum(P[tu] * Q[ti], axis=1)
    assert rmse(pred, tr) < 0.6 * rmse(np.full(len(tr), mu), tr)
```

This version has no explicit bias terms. It uses rank 5 for data generated with rank 3 plus two bias vectors, because a user bias is just one more factor whose item-side value is constant. With rank 3 its held-out error is about twice as large: the biases eat up factors that the taste dimensions needed.

### Implicit feedback

With clicks and plays, the missing entries are not "unknown rating" but "probably not interested, or never saw it". Fitting only the observed entries would be disastrous: every observed value is a positive, so the model could predict "yes" for everything and reach zero loss.

The standard formulation, due to Hu, Koren and Volinsky, splits each entry into a **preference** and a **confidence**:

$$y_{ui} = \begin{cases} 1 & \text{if } r_{ui} > 0 \\ 0 & \text{otherwise} \end{cases}
\qquad
c_{ui} = 1 + \alpha\, r_{ui}$$

Here $r_{ui}$ is a count such as number of plays, so a song played 50 times is a confident positive and an unplayed song is a weak negative with confidence 1. The loss now runs over **every** (user, item) pair, observed or not:

$$L = \sum_{u, i} c_{ui} \left(y_{ui} - p_u \cdot q_i\right)^2 + \lambda\left(\sum_u \lVert p_u \rVert^2 + \sum_i \lVert q_i \rVert^2\right)$$

Summing over a trillion pairs looks hopeless for SGD, but ALS handles it with an algebraic trick. Writing $C^u$ for the diagonal matrix of user $u$'s confidences, the same derivation as before gives

$$p_u = \left(Q^\top C^u Q + \lambda I\right)^{-1} Q^\top C^u y_u$$

and the expensive term splits as $Q^\top C^u Q = Q^\top Q + Q^\top (C^u - I) Q$. The first part is the same for every user and is computed once per sweep. The second part is nonzero only on the items user $u$ actually touched, because $c_{ui} - 1 = 0$ elsewhere. So each user's solve costs time proportional to *their* interactions, not to the catalog, even though the loss counts every item.

## Two-tower retrieval models

Factorization learns one free vector per user ID and per item ID. That has two weaknesses. A brand-new item has no vector at all. And it ignores everything else known: the item's text and category, the user's country, device and last ten clicks.

A **two-tower model** replaces the lookup tables with neural networks. A **user tower** maps everything known about the user and their context to a vector $u$. An **item tower** maps everything known about an item to a vector $v$. The score is their dot product $u \cdot v$, exactly as in factorization. Matrix factorization is the special case where each tower is a single embedding lookup by ID.

<figure>
<svg viewBox="0 0 360 290" width="360" role="img" aria-label="Two-tower model: user features go through a user tower to a user vector, item features through an item tower to an item vector, and their dot product is the score. Item vectors are precomputed into a nearest neighbor index.">
  <defs><marker id="ah-rs-tt" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="10" width="150" height="44" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="200" y="10" width="150" height="44" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="10" y="90" width="150" height="44" rx="4"/>
    <rect x="200" y="90" width="150" height="44" rx="4"/>
    <rect x="10" y="170" width="150" height="44" rx="4" fill="currentColor" fill-opacity="0.12"/>
    <rect x="200" y="170" width="150" height="44" rx="4" fill="currentColor" fill-opacity="0.12"/>
    <rect x="95" y="240" width="170" height="40" rx="4"/>
    <path d="M85 54 L85 88" marker-end="url(#ah-rs-tt)"/>
    <path d="M275 54 L275 88" marker-end="url(#ah-rs-tt)"/>
    <path d="M85 134 L85 168" marker-end="url(#ah-rs-tt)"/>
    <path d="M275 134 L275 168" marker-end="url(#ah-rs-tt)"/>
    <path d="M85 214 L140 238" marker-end="url(#ah-rs-tt)"/>
    <path d="M275 214 L220 238" marker-end="url(#ah-rs-tt)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="85" y="29" font-weight="600">User features</text>
    <text x="85" y="45" font-size="12">ID, history, context</text>
    <text x="275" y="29" font-weight="600">Item features</text>
    <text x="275" y="45" font-size="12">ID, text, category</text>
    <text x="85" y="117" font-weight="600">User tower</text>
    <text x="275" y="117" font-weight="600">Item tower</text>
    <text x="85" y="189" font-weight="600">User vector u</text>
    <text x="85" y="205" font-size="12">computed per request</text>
    <text x="275" y="189" font-weight="600">Item vector v</text>
    <text x="275" y="205" font-size="12">precomputed, ANN index</text>
    <text x="180" y="265" font-weight="600">score = u · v</text>
  </g>
</svg>
<figcaption>A two-tower model. The towers never see each other's inputs, which is what lets every item vector be computed ahead of time and searched with an approximate nearest neighbor index.</figcaption>
</figure>

**Training.** Positive pairs come from logs: (user context, item they engaged with). The loss is a softmax over items, "which item did this user pick?", approximated with **in-batch negatives**: the other items in the batch serve as negatives for each user. This is the same contrastive InfoNCE loss used to train text embedding models, derived in [Retrieval and vector search](../llms/retrieval-and-vector-search#how-embedding-models-are-trained).

In-batch negatives carry a hidden bias. An item appears in a batch roughly in proportion to its popularity, so popular items are used as negatives far more often than rare ones, and the model learns to push them down too hard. The fix, from Yi et al. at Google, is the **logQ correction**: subtract $\log Q_i$, the log of the item's estimated sampling probability, from its logit during training:

$$s^{c}(u, i) = u \cdot v_i - \log Q_i$$

This makes the sampled softmax an unbiased estimate of the full softmax. At serving time the plain dot product is used.

**Serving.** The architecture is chosen for this step. Because the item tower does not depend on the user, every item vector is computed offline and loaded into an [approximate nearest neighbor index](../llms/retrieval-and-vector-search#approximate-nearest-neighbor-indexes) such as HNSW or IVF with product quantization. At request time the system runs only the user tower once and asks the index for the few hundred items with the largest dot product, in milliseconds, out of hundreds of millions.

**The price.** The towers interact only through one dot product at the very end. The model cannot represent "this user likes horror, *but only on weekend nights*" as an interaction between a user feature and an item feature, and it cannot use features of the (user, item) pair itself, such as "how many times this user already saw this item". That limitation is why retrieval is followed by ranking.

The contrastive objective behind two-tower training is developed in [Representation learning and distillation](../deep-learning/representation-learning#contrastive-learning).

A graph neural network over the user-item graph can serve as a tower; see [Graph neural networks](../deep-learning/graph-neural-networks#scale-and-production).

## The multi-stage funnel

A production recommender narrows the catalog in stages, each stage using a more expensive model on fewer items:

| Stage | Items in, items out | Typical model | What it optimizes |
|---|---|---|---|
| Candidate generation | Millions to about 1,000 | Two-tower plus ANN, co-visitation, popular, fresh | Recall: do not lose good items |
| Ranking | About 1,000 to about 100 | Gradient boosted trees or a deep network with cross features | Accuracy of the order |
| Re-ranking | About 100 to the final page | Rules and a light model | The page as a whole |

**Candidate generation** usually merges several sources, because each has blind spots: two-tower neighbors for personal taste, item-to-item co-visitation for "more like what you just watched", trending items, new items that need exposure, and items from followed creators. The stage's metric is **recall@K**: of the items the user went on to engage with, how many were in the candidate set? An item lost here can never be recovered, so a weak candidate stage caps the quality of the whole system.

**Ranking** scores each candidate with a model that can see everything: user features, item features, and the **cross features** of the pair (this user's click rate on this creator, time since they last saw this item). Because only a thousand items are scored, the model can be large. It usually predicts several outcomes at once, such as click, long watch, like, share and "not interested", and the final score combines them with weights chosen by the product team. That weighted combination is a product decision, not a learned one.

**Re-ranking** fixes what scoring items one at a time cannot see. Ten near-identical items might each score highest individually, and the page made from them is bad. Re-ranking enforces diversity (no more than two items from one creator), removes items already consumed, applies policy and freshness rules, and inserts exploration slots. A common diversity method is **maximal marginal relevance (MMR)**: build the list greedily, each time adding the item that maximizes

$$\theta \cdot \operatorname{score}(i) - (1 - \theta) \max_{j \in \text{chosen}} \operatorname{sim}(i, j)$$

so an item loses value when something too similar is already on the page.

The same funnel, with latency numbers attached, is drawn in the [video recommender example](../system-design/ml-system-design#a-worked-example-recommending-videos).

## Learning to rank

The ranking stage has a choice of loss. Suppose for one query or user there are candidates with relevance labels (clicked or not, or graded 0 to 3 by human raters). What should the model be trained to do?

### Pointwise

Treat each (query, item) as an independent example and fit the label directly: regression on the grade, or [logistic regression](./linear-models#logistic-regression) on click versus no click. This is simple, uses standard tools, and produces calibrated probabilities, which matter when the score is used for more than ordering (an ads auction multiplies it by a bid).

Its weakness is that it optimizes the wrong thing for ordering. Ranking only cares about relative scores within one list, but a pointwise loss spends effort getting absolute values right across lists: it penalizes predicting 0.6 for an item whose label is 1 even when that item is already ranked first.

### Pairwise: RankNet

A pairwise loss looks at pairs of items in the same list where one is more relevant than the other, and asks only that the model order them correctly.

**RankNet** models the probability that item $i$ should be ranked above item $j$ as a [sigmoid](./linear-models#from-a-number-to-a-probability) of the score difference:

$$P_{ij} = \frac{1}{1 + e^{-\sigma (s_i - s_j)}}$$

and trains with cross-entropy against the target "$i$ is better". For a pair where $i$ truly is better, the loss is $C = \log\left(1 + e^{-\sigma(s_i - s_j)}\right)$ and its gradient with respect to $s_i$ is

$$\lambda_{ij} = \frac{\partial C}{\partial s_i} = \frac{-\sigma}{1 + e^{\sigma (s_i - s_j)}} = -\frac{\partial C}{\partial s_j}$$

Read the gradient as a force: it pushes $s_i$ up and $s_j$ down, strongly when the pair is in the wrong order ($s_i \ll s_j$) and hardly at all once $i$ is comfortably ahead. This is the same Bradley-Terry model used to train [reward models for RLHF](../llms/fine-tuning#step-1-the-reward-model) from human preference pairs.

### Pairwise: BPR for implicit feedback

**Bayesian personalized ranking (BPR)** applies the pairwise idea to implicit feedback. For user $u$, any item $i$ they interacted with should outscore any item $j$ they did not. With $\hat x_{uij} = \hat r_{ui} - \hat r_{uj}$, BPR maximizes

$$\sum_{(u, i, j)} \ln \sigma\left(\hat x_{uij}\right) - \lambda \lVert \Theta \rVert^2$$

over triples sampled at random: a user, one of their positives, and a random item as the negative. This sidesteps the "missing means negative" problem more gently than treating every unobserved item as a 0: it only assumes that a consumed item is *preferred* to an unconsumed one. The objective is a smooth version of the per-user AUC, the probability that a random positive is ranked above a random negative.

With matrix factorization as the scorer, the gradient of $\ln \sigma(x)$ is $1 - \sigma(x) = \sigma(-x)$, which gives the update below.

```python
import numpy as np


def bpr_mf(pos_sets, n_users, n_items, k=8, lr=0.05, reg=0.01, steps=30_000, seed=0):
    """BPR with a matrix factorization scorer, trained on sampled (user, positive, negative) triples."""
    rng = np.random.default_rng(seed)
    P = rng.normal(0, 0.1, (n_users, k))
    Q = rng.normal(0, 0.1, (n_items, k))
    users = [u for u in range(n_users) if pos_sets[u]]
    pos_lists = [sorted(s) for s in pos_sets]
    for _ in range(steps):
        u = users[rng.integers(len(users))]
        i = pos_lists[u][rng.integers(len(pos_lists[u]))]
        j = rng.integers(n_items)
        while j in pos_sets[u]:                       # sample an item the user has not touched
            j = rng.integers(n_items)
        x = P[u] @ (Q[i] - Q[j])
        g = 1.0 / (1.0 + np.exp(x))                   # d/dx ln sigmoid(x) = sigmoid(-x)
        pu = P[u].copy()
        P[u] += lr * (g * (Q[i] - Q[j]) - reg * P[u])
        Q[i] += lr * (g * pu - reg * Q[i])
        Q[j] += lr * (-g * pu - reg * Q[j])
    return P, Q


def test_bpr_ranks_held_out_positives_high():
    rng = np.random.default_rng(1)
    n_u, n_i = 100, 60
    affinity = rng.normal(size=(n_u, 3)) @ rng.normal(size=(n_i, 3)).T
    liked = affinity > np.quantile(affinity, 0.8, axis=1, keepdims=True)   # each user likes 20%
    train_pos, held_out = [], []
    for u in range(n_u):
        items = rng.permutation(np.flatnonzero(liked[u]))
        held_out.append(items[0])                     # hide one positive per user
        train_pos.append(set(items[1:].tolist()))
    P, Q = bpr_mf(train_pos, n_u, n_i)

    def mean_auc(P, Q):
        aucs = []
        for u in range(n_u):
            s = Q @ P[u]
            neg = [j for j in range(n_i) if j not in train_pos[u] and j != held_out[u]]
            aucs.append(np.mean(s[held_out[u]] > s[neg]))
        return float(np.mean(aucs))

    assert mean_auc(P, Q) > 0.9                       # about 0.98 here
    assert abs(mean_auc(rng.normal(size=P.shape), rng.normal(size=Q.shape)) - 0.5) < 0.1
```

### Listwise: LambdaRank and LambdaMART

Pairwise losses still miss something. Every misordered pair counts the same, wherever it sits in the list. But users mostly see the top of the page: swapping the items at positions 1 and 2 matters far more than swapping 41 and 42. The metric we actually care about, such as NDCG below, weights positions accordingly. Why not optimize it directly?

Because it has no useful gradient. NDCG depends on the scores only through the *sorted order*, so as the scores change smoothly, NDCG stays flat and then jumps when two items swap. Its gradient is zero almost everywhere and undefined at the jumps.

**LambdaRank** escapes with an observation by Burges and colleagues: gradient descent never needs the loss itself, only its gradient. So define the gradient directly. Take the RankNet force on each pair and scale it by how much the metric would change if those two items swapped places:

$$\lambda_{ij} = \frac{-\sigma}{1 + e^{\sigma (s_i - s_j)}} \, \left\lvert \Delta \text{NDCG}_{ij} \right\rvert$$

Each item's total force $\lambda_i$ is the sum over all pairs it belongs to. A misordered pair near the top, where a swap changes NDCG a lot, gets a strong push; the same mistake at position 40 gets a weak one. Training with these "lambdas" improves NDCG in practice, even though no one wrote down the loss they are the gradient of first; the method was justified by what it does, and theory came later.

**LambdaMART** plugs these lambdas into [gradient boosted trees](./trees-and-ensembles#gradient-boosting) ("MART" is multiple additive regression trees). Each new tree is fitted to the lambdas, the per-item gradients, exactly as ordinary gradient boosting fits each tree to the negative gradient of a loss. It has been one of the strongest learning-to-rank methods for tabular features for over a decade, and it is what `objective="lambdarank"` means in LightGBM and XGBoost.

The code below computes lambdas for one list. In this book's sign convention a positive $\lambda_i$ means "move item $i$ up".

```python
import numpy as np


def dcg_score(grades_in_rank_order, k=None):
    """DCG with exponential gain 2^grade - 1 and log2 position discount."""
    g = np.asarray(grades_in_rank_order, float)[:k]
    return float(np.sum((2 ** g - 1) / np.log2(np.arange(2, len(g) + 2))))


def lambdarank_forces(scores, grades, sigma=1.0):
    """Per-item LambdaRank force: RankNet pair gradient times |change in NDCG| if the pair swapped."""
    scores, grades = np.asarray(scores, float), np.asarray(grades, float)
    n = len(scores)
    rank = np.empty(n, int)
    rank[np.argsort(-scores)] = np.arange(n)          # 0 = top position
    discount = 1 / np.log2(rank + 2)
    gain = 2 ** grades - 1
    ideal = dcg_score(sorted(grades, reverse=True))
    lam = np.zeros(n)
    for i in range(n):
        for j in range(n):
            if grades[i] > grades[j]:                 # i should be above j
                delta = abs((gain[i] - gain[j]) * (discount[i] - discount[j])) / ideal
                push = sigma / (1 + np.exp(sigma * (scores[i] - scores[j]))) * delta
                lam[i] += push
                lam[j] -= push
    return lam


# Six results in score order. The relevant ones (grade 1) sit at positions 2 and 6.
forces = lambdarank_forces(scores=[5, 4, 3, 2, 1, 0], grades=[0, 1, 0, 0, 0, 1])
assert abs(forces.sum()) < 1e-12                      # forces come in equal and opposite pairs
assert forces[1] > 0 and forces[5] > 0                # both relevant items pushed up
assert forces[0] == forces.min()                      # the irrelevant top result pushed down hardest
```

### Which to use

| Approach | Loss sees | Strength | Typical use |
|---|---|---|---|
| Pointwise | One item | Calibrated scores, simple | Ads CTR, multi-objective rankers |
| Pairwise | Two items | Optimizes order, not values | BPR for implicit data, RankNet |
| Listwise | Whole list | Focuses on the top positions | LambdaMART for search ranking |

Many production rankers are pointwise multi-task networks whose outputs are combined by a formula. That is not a failure to use LTR: when the score feeds an auction or a weighted blend of objectives, calibrated probabilities are worth more than a slightly better order.

## Measuring a ranked list

Ranking metrics score one list for one user or query and are then averaged. Let $\text{rel}_k$ be 1 if the item at position $k$ is relevant (or its grade, for graded labels), and let $R$ be the set of all relevant items.

- **Precision@k** is the fraction of the top $k$ that is relevant. **Recall@k** is the fraction of $R$ found in the top $k$. Recall@k is the candidate-generation metric; precision@k describes a page.
- **Average precision (AP)** averages precision@k over the positions where relevant items appear, and **MAP** is its mean over users or queries. It rewards putting relevant items early, and is the area under the precision-recall curve described in [Evaluation metrics](./evaluation-metrics#precision-recall-curves).
- **Reciprocal rank** is $1/k$ for the position $k$ of the first relevant item, and **MRR** is its mean. Use it when only one answer matters, such as navigational search.
- **NDCG@k** handles graded relevance and discounts by position:

$$\text{DCG@}k = \sum_{p=1}^{k} \frac{2^{\text{rel}_p} - 1}{\log_2(p + 1)} \qquad \text{NDCG@}k = \frac{\text{DCG@}k}{\text{IDCG@}k}$$

where IDCG is the DCG of the best possible ordering. The **exponential gain** $2^{\text{rel}} - 1$ makes a grade-3 item worth 7 and a grade-1 item worth 1, so getting the excellent result to the top dominates. Some libraries use the **linear gain** $\text{rel}_p$ instead, as in the [retrieval chapter](../llms/retrieval-and-vector-search#measuring-retrieval); the two agree for 0 or 1 labels and differ for graded ones, so always check which one a number was computed with.

```python
import numpy as np


def precision_at_k(ranked, relevant, k):
    return len(set(ranked[:k]) & relevant) / k


def recall_at_k(ranked, relevant, k):
    return len(set(ranked[:k]) & relevant) / len(relevant)


def average_precision(ranked, relevant):
    """Mean of precision@k at each relevant position; relevant items never retrieved count as 0."""
    hits, total = 0, 0.0
    for pos, item in enumerate(ranked, start=1):
        if item in relevant:
            hits += 1
            total += hits / pos
    return total / len(relevant)


def reciprocal_rank(ranked, relevant):
    for pos, item in enumerate(ranked, start=1):
        if item in relevant:
            return 1.0 / pos
    return 0.0


def ndcg_at_k(grades_in_rank_order, k, all_grades=None, exponential=True):
    """NDCG@k. all_grades lists every judged item, so missed relevant items lower the ideal."""
    def dcg(g):
        g = np.asarray(g, float)[:k]
        gain = 2 ** g - 1 if exponential else g
        return float(np.sum(gain / np.log2(np.arange(2, len(g) + 2))))
    pool = grades_in_rank_order if all_grades is None else all_grades
    ideal = dcg(sorted(pool, reverse=True))
    return dcg(grades_in_rank_order) / ideal if ideal > 0 else 0.0


ranked = ["a", "b", "c", "d", "e"]
relevant = {"a", "c", "f"}                            # "f" was never retrieved
assert precision_at_k(ranked, relevant, 3) == 2 / 3
assert recall_at_k(ranked, relevant, 3) == 2 / 3
assert abs(average_precision(ranked, relevant) - (1 / 1 + 2 / 3) / 3) < 1e-12
assert reciprocal_rank(ranked, relevant) == 1.0

assert ndcg_at_k([3, 2, 0], k=3) == 1.0                                 # already ideal
assert round(ndcg_at_k([3, 0, 2], k=3, exponential=False), 3) == 0.939  # matches the retrieval chapter
assert round(ndcg_at_k([3, 0, 2], k=3), 3) == 0.956                     # exponential gain: top grade dominates
assert ndcg_at_k([0, 2, 3], k=3) < ndcg_at_k([3, 0, 2], k=3)            # same items, worse order
assert ndcg_at_k([3, 2, 0], k=3, all_grades=[3, 3, 2, 0]) < 1           # a grade-3 item was missed
```

## Cold start

**Cold start** is the problem of recommending for users or items with little or no interaction history. Collaborative signals need interactions, so they are silent exactly when a new user's first impression is being formed.

**New users.** Fall back on what is known without history: popular items in their region and language, the context of the visit (the page they landed on, the search that brought them), and a short onboarding question ("pick three topics"). Session-based models that condition on the last few clicks start personalizing within minutes. A two-tower user tower that takes these features rather than only a user ID produces a sensible vector on the first request.

**New items.** Give the item tower content features (text, image embeddings, category, creator) so a new item lands near similar existing items before anyone has clicked it. Then reserve some exposure for new items, because without impressions they never collect the interactions that would let the collaborative signal take over.

**New system.** With no users at all, start with content-based and editorial recommendations and popularity, and log everything from the first day.

## Popularity bias and feedback loops

Interaction data is dominated by a few popular items: often a small fraction of the catalog accounts for most of the interactions. Models trained on it learn to recommend popular items, which then get more impressions and more interactions, which makes them look even better to the next model. Meanwhile **position bias** inflates whatever was shown at the top: an item at position 1 is clicked more than the same item at position 5 simply because more people looked at it.

This is a measurement problem as much as a modeling one. The logs say "item B was clicked less", and they do not say "because it was shown lower". One standard correction is **inverse propensity scoring (IPS)**. If the probability that a user examines position $k$ is $\theta_k$ (estimated, for example, from a small experiment that randomly swaps result positions), then weighting each click by $1/\theta_k$ gives an unbiased estimate of how often the item would be clicked if it were always examined:

$$\widehat{\text{CTR}}_{\text{IPS}}(i) = \frac{1}{n} \sum_{t=1}^{n} \frac{\text{click}_t}{\theta_{k_t}}$$

```python
import numpy as np

rng_ips = np.random.default_rng(0)
examine_prob = np.array([1.0, 0.6, 0.35, 0.2])        # chance a user looks at positions 1..4
true_appeal = {"A": 0.3, "B": 0.5}                     # click rate if examined
shown_at = {"A": 0, "B": 2}                            # the old ranker always put A first, B third
n_views = 200_000

naive, ips = {}, {}
for item, pos in shown_at.items():
    examined = rng_ips.random(n_views) < examine_prob[pos]
    clicks = (examined & (rng_ips.random(n_views) < true_appeal[item])).astype(float)
    naive[item] = clicks.mean()
    ips[item] = (clicks / examine_prob[pos]).mean()

assert naive["A"] > naive["B"]                          # raw CTR says A is better: position bias
assert ips["B"] > ips["A"]                              # corrected estimate recovers the truth
assert abs(ips["B"] - 0.5) < 0.02
```

Other remedies act on the list rather than the estimate: the logQ correction during training, re-ranking that caps how much of a page can come from the head of the catalog, and deliberate exploration.

Inverse propensity weighting is derived in [Causal inference](./causal-inference#inverse-propensity-weighting).

## Exploration

A recommender that always shows its current best guess never learns whether its other options were better. This is the **exploration-exploitation** tradeoff, studied as the **multi-armed bandit** problem: each item is an arm with an unknown payoff, and each impression either exploits the arm believed best or explores one whose value is uncertain.

Three standard strategies:

- **Epsilon-greedy.** With probability $\epsilon$ (say 2%), fill a slot with a random candidate instead of the top-scored one. Simple, and the random slots also produce unbiased data for evaluating future models.
- **Upper confidence bound (UCB).** Score each item by its estimated value plus a bonus that shrinks as it collects impressions. Items that have been shown rarely get the benefit of the doubt.
- **Thompson sampling.** Keep a posterior distribution over each item's click rate (a Beta distribution for clicks), draw one sample from each, and show the item with the highest draw. Uncertain items sometimes draw high and get shown; as evidence accumulates, the posteriors narrow and exploration fades on its own.

**Contextual bandits** extend these to scores that depend on user features, and are the usual framing for exploration slots in a ranked feed. Whatever the strategy, log the probability with which each item was shown. Those logged propensities are what make IPS-style off-policy evaluation of new models possible.

The algorithms and their regret are developed in [Multi-armed bandits](../reinforcement-learning/bandits), including [contextual bandits](../reinforcement-learning/bandits#contextual-bandits) and [off-policy evaluation](../reinforcement-learning/bandits#off-policy-evaluation).

## Evaluating recommenders offline

Offline evaluation of a recommender is easy to get wrong, because the logs are both biased and time-ordered.

- **Split by time, not at random.** A random split lets the model train on Tuesday's interactions and be tested on Monday's, which leaks trends and future popularity. Train on everything before a cutoff and test on what came after, as described in [ML system design](../system-design/ml-system-design#splitting-by-time).
- **Beat popularity first.** "Recommend the most popular items" is a strong baseline on most datasets, and a surprising number of published models fail to beat a well-tuned version of it.
- **Do not trust sampled metrics.** A common shortcut ranks each held-out item against 100 random negatives instead of the full catalog. Krichene and Rendle showed that such sampled metrics can disagree with the full metric about which model is better, so compute metrics against the full catalog, or at least correct for the sampling.
- **Logs only show what the old model chose.** A new model that would surface items the old one never showed gets no credit for them offline, because there are no interactions to score. Offline metrics are therefore conservative about novelty, and the [A/B test](../math/statistics#a-b-testing) is the verdict.
- **Measure more than accuracy.** Coverage (what fraction of the catalog ever gets recommended), diversity within a page, and novelty catch systems that score well by recommending the same hundred items to everyone.
- **Segment.** Report metrics separately for new and established users, and for head and tail items. An average can improve while cold-start users get worse.

## Common traps

- **Treating missing implicit feedback as "dislike".** Unobserved means unknown, mostly "never seen". Use confidence weights or pairwise losses instead of hard zeros.
- **Fitting only the observed entries of implicit data.** Every observed value is a positive, so the model learns to predict "yes" everywhere.
- **Forgetting regularization in factorization.** Users and items with few interactions get vectors that memorize them.
- **Judging the whole system by the ranker.** If candidate generation did not retrieve an item, no ranker can show it. Measure recall@K of the candidate stage separately.
- **Reporting NDCG without saying which gain.** Linear and exponential gains give different numbers for graded labels.
- **Random train-test splits** on interaction logs, which leak the future.
- **Evaluating against a handful of sampled negatives** and trusting the model comparison.
- **Ignoring position bias** when training on clicks: the model learns "what we put at the top" rather than "what users like".
- **No exploration.** The system grows confident about a shrinking slice of the catalog.

## Explain it simply

Imagine a bookshop clerk who has watched thousands of customers. The simplest clerk says "people who bought this also bought that" (neighborhood methods). A better clerk has noticed that every customer and every book can be placed on a few hidden scales, like "likes dark plots" or "wants something light", and matches people to books by those scales (matrix factorization). A busy shop works in stages: grab a hundred plausible books off the shelves quickly, examine those carefully, then arrange the display so it is not ten copies of the same series (the funnel). The clerk's ranking skill is graded mostly on what lands at the front of the display, because that is what customers see (NDCG). And a wise clerk occasionally puts an unproven book on display, because otherwise the shop only ever learns about the books it already pushes (exploration).

## Practice questions

1. Why is implicit feedback harder to learn from than explicit ratings, even though there is much more of it?
2. In item-based kNN, why are item-item similarities usually preferred to user-user similarities in production?
3. Write the biased matrix factorization prediction and explain what each term captures.
4. Derive the SGD update for $q_i$ in matrix factorization, starting from the squared error on one rating plus L2 regularization.
5. Why does ALS never increase the loss, and why does it parallelize well?
6. In implicit ALS, the loss sums over every user-item pair. Why is each user's update still cheap?
7. What can a ranking model do that a two-tower retrieval model cannot, and why does the two-tower model give that up?
8. Why do in-batch negatives bias a two-tower model, and what does the logQ correction do?
9. Why can NDCG not be optimized directly with gradient descent, and how does LambdaRank get around that?
10. Compute NDCG@3 with exponential gain for a list whose grades in ranked order are $[0, 2, 1]$, assuming no other relevant items exist.
11. Item A is always shown at position 1 and gets a 30% click rate. Item B is always at position 3, where only 35% of users look, and gets 17.5%. Which item is more appealing, and how do you know?
12. Give three reasons an offline improvement in a recommender might not show up in an A/B test.

::: details Answers
1. There are no explicit negatives: a missing entry may mean "not interested" or "never saw it". The positives are also biased by what the system chose to show and where, so the data reflects past recommendations as much as user taste.
2. Item similarities are stable over time and can be precomputed in batch, there are often fewer items than users, and they give a natural explanation ("because you watched X"). A user's neighbors change with every new interaction.
3. $\hat r_{ui} = \mu + b_u + b_i + p_u \cdot q_i$. $\mu$ is the overall average rating, $b_u$ how much this user rates above or below average, $b_i$ how much this item is rated above or below average, and $p_u \cdot q_i$ the user-specific interaction between taste and item traits.
4. With $e = r_{ui} - \hat r_{ui}$, the loss is $e^2 + \lambda \lVert q_i \rVert^2$. Since $\partial \hat r_{ui}/\partial q_i = p_u$, the gradient is $-2 e\, p_u + 2 \lambda q_i$. Stepping against it and folding the 2 into the learning rate gives $q_i \leftarrow q_i + \eta (e\, p_u - \lambda q_i)$, using the old $p_u$.
5. With one factor matrix fixed, the loss is a ridge regression in the other, and ALS solves it exactly, so each half-step can only lower the loss or leave it unchanged. Given the item factors, each user's solve is independent of every other user's, so all users can be solved in parallel, and likewise for items.
6. The term $Q^\top C^u Q$ splits into $Q^\top Q$, shared by all users and computed once per sweep, plus a correction that is nonzero only on the items this user interacted with. So the per-user cost depends on that user's interactions, not on the catalog size.
7. It can use cross features of the (user, item) pair and model arbitrary interactions between user and item features. The two-tower model only combines the two sides through one final dot product, which is the price of being able to precompute every item vector and search them with an ANN index.
8. Items appear in batches in proportion to their popularity, so popular items serve as negatives much more often and get pushed down too hard. LogQ subtracts the log of each item's sampling probability from its logit during training, which makes the sampled softmax an unbiased estimate of the full softmax.
9. NDCG depends on scores only through the sorted order, so it is piecewise constant: its gradient is zero almost everywhere. LambdaRank defines the gradient directly as the RankNet pairwise gradient scaled by the change in NDCG from swapping the pair, which pushes hardest on mistakes near the top.
10. DCG $= 0/1 + 3/\log_2 3 + 1/2 = 1.893 + 0.5 = 2.393$. The ideal order $[2, 1, 0]$ gives $3/1 + 1/1.585 = 3.631$. NDCG $= 2.393 / 3.631 \approx 0.659$.
11. Item B. Dividing by the examination probability, A's appeal is $0.30 / 1.0 = 0.30$ and B's is $0.175 / 0.35 = 0.50$. Raw click rates mostly measured where each item was placed.
12. Any three of: the logs only contain items the old model chose, so the offline data cannot reward new discoveries; the offline metric is a proxy that does not track the business metric; training-serving skew in features; feedback effects such as users reacting to more diverse pages over time; a random rather than time-based split inflating the offline gain; the gain being within noise.
:::

## Further reading

- Aston Zhang, Zachary Lipton, Mu Li and Alexander Smola, [Dive into Deep Learning, Recommender Systems chapter](https://d2l.ai/chapter_recommender-systems/index.html). Free, with code for matrix factorization, neural collaborative filtering and factorization machines.
- Google, [Recommendation Systems course](https://developers.google.com/machine-learning/recommendation). Candidate generation, matrix factorization, deep retrieval and re-ranking, in short lessons.
- Steffen Rendle, Christoph Freudenthaler, Zeno Gantner and Lars Schmidt-Thieme, [BPR: Bayesian Personalized Ranking from Implicit Feedback](https://arxiv.org/abs/1205.2618). The pairwise objective for implicit data.
- Christopher Burges, [From RankNet to LambdaRank to LambdaMART: An Overview](https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/), Microsoft Research technical report. The derivations behind the lambdas, by their author.
- Xinyang Yi and colleagues, [Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations](https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/). Two-tower retrieval with the logQ correction.
- Walid Krichene and Steffen Rendle, [On Sampled Metrics for Item Recommendation](https://arxiv.org/abs/1912.02263). Why evaluating against a few sampled negatives can mislead.
- Thorsten Joachims, Adith Swaminathan and Tobias Schnabel, [Unbiased Learning-to-Rank with Biased Feedback](https://arxiv.org/abs/1608.04468). Inverse propensity weighting for position bias.
