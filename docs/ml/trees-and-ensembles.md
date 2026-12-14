---
title: "Decision trees and ensembles"
description: "Decision trees from entropy and Gini impurity up, then why combining trees works: bagging, random forests, AdaBoost and gradient boosting, each built in NumPy."
---

# Decision trees and ensembles

A **decision tree** predicts by asking a sequence of yes-or-no questions about the features. **Ensembles** combine many trees: random forests average trees trained on resampled data, and boosting (AdaBoost, gradient boosting) adds trees one at a time to fix the previous ones' errors.

## Where this fits

[Linear and logistic regression](./linear-models) assume the answer is a weighted sum of the features. That fails whenever features interact ("a link is suspicious only if the sender is unknown") or the effect of a feature is not a straight line. You can add interaction and polynomial features by hand, but you have to know which ones to add.

A **decision tree** takes the opposite approach. It makes no assumption about the shape of the relationship and instead asks a sequence of yes/no questions about the features, learned from the data. Trees handle interactions, nonlinearity, mixed feature types and unscaled features with no effort. Their weakness is that a single tree is unstable: small changes in the data produce a very different tree. In the language of the [bias-variance tradeoff](./supervised-learning#the-bias-variance-decomposition), a deep tree has low bias and high variance.

**Ensembles** fix this by combining many trees. There are two main ideas, and they attack opposite terms of the decomposition:

- **Bagging and random forests** average many deep trees to cut **variance**.
- **Boosting** adds many shallow trees in sequence, each correcting the last, to cut **bias**.

Gradient-boosted trees remain the usual first choice for tabular data, so this chapter is as practical as it is conceptual.

**Course mapping.** Decision trees, bagging, random forests and boosting are units of CS 4375 (Introduction to Machine Learning) and CS 6375 (Machine Learning). For why AdaBoost works, as stagewise minimization of exponential loss, see [Why AdaBoost works](../coursework/cs-6375-machine-learning#why-adaboost-works) in the Machine Learning (CS 6375) course page.

## Decision trees

### What a tree is

A decision tree is a flowchart. Each internal node tests one feature against a threshold. Each branch is an outcome of the test. Each leaf holds a prediction: the majority class of the training examples that reached it (classification) or their mean target (regression).

<figure>
<svg viewBox="0 0 440 230" width="440" role="img" aria-label="A decision tree for spam: the root asks whether the email has a link; the yes branch asks whether the sender is known; leaves predict spam or not spam">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="150" y="12" width="140" height="36" rx="6"/>
    <rect x="40" y="100" width="150" height="36" rx="6"/>
    <rect x="290" y="100" width="110" height="36" rx="18"/>
    <rect x="10" y="184" width="100" height="36" rx="18"/>
    <rect x="130" y="184" width="100" height="36" rx="18"/>
    <path d="M190 48 L125 100 M250 48 L340 100 M90 136 L62 184 M140 136 L178 184"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="220" y="35">Has a link?</text>
    <text x="115" y="123">Known sender?</text>
    <text x="345" y="123">Not spam</text>
    <text x="60" y="207">Not spam</text>
    <text x="180" y="207">Spam</text>
    <text x="140" y="74" font-size="12">yes</text>
    <text x="308" y="74" font-size="12">no</text>
    <text x="62" y="162" font-size="12">yes</text>
    <text x="172" y="162" font-size="12">no</text>
  </g>
</svg>
<figcaption>A small classification tree. Rectangles are tests, rounded boxes are leaves. The left branch encodes an interaction: a link matters only when the sender is unknown.</figcaption>
</figure>

Geometrically, each test cuts the feature space with a line parallel to an axis, so a tree divides the space into rectangles and predicts a constant in each one.

### How a tree is grown

Finding the best possible tree is computationally intractable, so every practical algorithm (ID3, C4.5, CART) is **greedy**:

1. Start with all the training data at the root.
2. Consider every feature and every threshold. Pick the split that makes the two child groups as "pure" as possible.
3. Repeat on each child.
4. Stop when a node is pure, or too small, or the tree is too deep.

Greedy means the algorithm never reconsiders an earlier split. The whole method rests on step 2, so we need a number for "purity".

### Measuring impurity: entropy and Gini

Let $p_k$ be the fraction of examples at a node that belong to class $k$.

**Entropy** measures the uncertainty about the class of a random example from the node, in bits (see [Information theory basics](../math/information-theory)):

$$
H = -\sum_k p_k \log_2 p_k
$$

**Gini impurity** is the probability that two examples drawn at random from the node have different classes, which is also the error rate of guessing a label at random according to the node's class proportions:

$$
G = 1 - \sum_k p_k^2
$$

Both are 0 for a pure node and largest for an even mix. With two classes at 50/50, entropy is 1 bit and Gini is 0.5.

The quality of a split is the impurity of the parent minus the size-weighted average impurity of the children. With entropy this is called **information gain**:

$$
\text{Gain} = H(\text{parent}) - \sum_{c \,\in\, \text{children}} \frac{n_c}{n}\, H(c)
$$

### A split worked by hand

Ten emails, five spam and five not. Two candidate yes/no features:

| Feature | Value | Spam | Not spam |
|---|---|---|---|
| Has a link | yes | 4 | 1 |
| | no | 1 | 4 |
| Subject in capitals | yes | 3 | 2 |
| | no | 2 | 3 |

The parent has entropy 1 bit (an even mix).

*Has a link.* Each child is a 4-to-1 mix: $H = -(0.8\log_2 0.8 + 0.2\log_2 0.2) \approx 0.722$. Both children hold half the data, so the weighted average is 0.722 and the gain is $1 - 0.722 = 0.278$ bits.

*Subject in capitals.* Each child is a 3-to-2 mix: $H \approx 0.971$. The gain is $1 - 0.971 = 0.029$ bits.

The link feature removes about ten times as much uncertainty, so the tree splits on it first.

```python
import numpy as np


def entropy(labels):
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p)))


def gini(labels):
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return float(1 - np.sum(p ** 2))


def impurity_drop(parent, left, right, measure):
    n = len(parent)
    after = len(left) / n * measure(left) + len(right) / n * measure(right)
    return measure(parent) - after


spam = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
has_link = np.array([1, 1, 1, 1, 0, 1, 0, 0, 0, 0])
all_caps = np.array([1, 1, 1, 0, 0, 1, 1, 0, 0, 0])


def test_information_gain_by_hand():
    assert entropy(spam) == 1.0
    gain_link = impurity_drop(spam, spam[has_link == 1], spam[has_link == 0], entropy)
    gain_caps = impurity_drop(spam, spam[all_caps == 1], spam[all_caps == 0], entropy)
    assert round(gain_link, 3) == 0.278
    assert round(gain_caps, 3) == 0.029
    # Gini ranks the two splits the same way.
    assert round(impurity_drop(spam, spam[has_link == 1], spam[has_link == 0], gini), 3) == 0.18
    assert round(impurity_drop(spam, spam[all_caps == 1], spam[all_caps == 0], gini), 3) == 0.02
```

**Entropy or Gini?** They almost always choose the same split. Gini avoids a logarithm, so it is slightly faster and is the default in CART and scikit-learn. Why not use the plain misclassification rate? It is too insensitive: a split can make both children purer without changing the majority class in either, and the error rate would report no progress.

**Regression trees** use the same procedure with variance as the impurity. The best split is the one that most reduces the squared error around each child's mean.

**Numeric features** are split by threshold. Sort the values, and consider the midpoint between each adjacent pair as a candidate. Because only the order of values matters, trees do not care about feature scaling or about any monotonic transformation such as taking logs.

### A tree in NumPy

A complete classification tree fits in a few short functions. `max_features` is unused for now. It is the hook for random forests later.

```python
def best_split(X, y, feature_ids):
    best_gain, best_feature, best_threshold = 0.0, None, None
    for j in feature_ids:
        values = np.unique(X[:, j])
        for t in (values[:-1] + values[1:]) / 2:          # midpoints between sorted values
            mask = X[:, j] <= t
            gain = impurity_drop(y, y[mask], y[~mask], gini)
            if gain > best_gain + 1e-12:
                best_gain, best_feature, best_threshold = gain, j, t
    return best_feature, best_threshold


def build_tree(X, y, max_depth, rng=None, max_features=None, depth=0):
    values, counts = np.unique(y, return_counts=True)
    leaf = {"leaf": True, "pred": values[np.argmax(counts)]}
    if depth == max_depth or len(values) == 1:
        return leaf
    d = X.shape[1]
    feature_ids = range(d) if max_features is None else rng.choice(d, max_features, replace=False)
    j, t = best_split(X, y, feature_ids)
    if j is None:                                         # no split improves purity
        return leaf
    mask = X[:, j] <= t
    return {
        "leaf": False, "feature": j, "threshold": t,
        "left": build_tree(X[mask], y[mask], max_depth, rng, max_features, depth + 1),
        "right": build_tree(X[~mask], y[~mask], max_depth, rng, max_features, depth + 1),
    }


def predict_tree(tree, X):
    out = []
    for x in X:
        node = tree
        while not node["leaf"]:
            node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
        out.append(node["pred"])
    return np.array(out)
```

Training cost: at each node, each of the $d$ features is sorted and scanned, so a balanced tree costs about $O(d \, n \log^2 n)$ in total (this simple version recomputes impurities from scratch and is slower). Prediction follows one path from the root, $O(\text{depth})$.

### Trees overfit

A tree grown until every leaf is pure memorizes the training set, noise included. The experiment: points in a square, class 1 inside a circle, with 15% of labels flipped at random. No model can beat 85% test accuracy on this data.

```python
def make_circle_data(n, rng):
    X = rng.uniform(-1, 1, size=(n, 2))
    y = (X[:, 0] ** 2 + X[:, 1] ** 2 < 0.5).astype(int)
    flip = rng.uniform(size=n) < 0.15                    # label noise
    return X, np.where(flip, 1 - y, y)


rng = np.random.default_rng(0)
X_train, y_train = make_circle_data(300, rng)
X_test, y_test = make_circle_data(2000, rng)


def accuracy(tree, X, y):
    return float(np.mean(predict_tree(tree, X) == y))


stump = build_tree(X_train, y_train, max_depth=1)
medium = build_tree(X_train, y_train, max_depth=4)
full = build_tree(X_train, y_train, max_depth=50)

# depth:  (train accuracy, test accuracy)
#  1:     (0.59, 0.52)    underfits: one cut cannot describe a circle
#  4:     (0.83, 0.76)
#  full:  (1.00, 0.70)    memorized the flipped labels
assert accuracy(full, X_train, y_train) == 1.0
assert accuracy(medium, X_test, y_test) > accuracy(full, X_test, y_test) > accuracy(stump, X_test, y_test)
```

The ways to control a single tree's complexity:

- **Pre-pruning (early stopping):** limit the depth, require a minimum number of examples per leaf or per split, or require a minimum gain.
- **Post-pruning:** grow the full tree, then remove subtrees that do not pay for themselves on validation data. Cost-complexity pruning (used by CART) minimizes error plus a penalty per leaf.

### Strengths and weaknesses of a single tree

| Strengths | Weaknesses |
|---|---|
| Easy to read and explain when small | High variance: unstable under small data changes |
| No scaling needed, handles mixed feature types | Greedy splits are not globally optimal |
| Captures interactions and nonlinearity automatically | Axis-aligned cuts approximate diagonal boundaries with a staircase |
| Fast prediction | Predictions are piecewise constant, so it cannot extrapolate a trend |

The high variance is the weakness that ensembles are designed to remove.

## Bagging

### Why averaging helps

If you average $B$ independent estimates that each have variance $\sigma^2$, the average has variance $\sigma^2 / B$. Averaging does not change the mean, so bias is untouched while variance shrinks. Deep trees are low-bias and high-variance, which makes them ideal candidates for averaging.

The catch is that we have only one training set. **Bagging** (bootstrap aggregating) manufactures many:

1. Draw a **bootstrap sample**: $n$ rows sampled from the training set *with replacement*.
2. Train a deep tree on it.
3. Repeat $B$ times.
4. Predict by majority vote (classification) or by averaging (regression).

Each bootstrap sample leaves out some rows and repeats others. The chance that a given row is never picked in $n$ draws is $(1 - 1/n)^n$, which approaches $1/e \approx 0.368$. So each tree sees about 63.2% of the distinct rows.

```python
def test_bootstrap_sample_contains_about_63_percent_of_rows():
    rng = np.random.default_rng(0)
    n = 10000
    unique_fraction = len(np.unique(rng.integers(0, n, n))) / n
    assert abs(unique_fraction - (1 - np.exp(-1))) < 0.01
```

The rows a tree did not see are its **out-of-bag** (OOB) rows. Predicting each row using only the trees that never saw it gives a validation estimate for free, with no separate holdout.

### The limit of bagging: correlation

Bagged trees are not independent. They are trained on overlapping data and tend to make the same top splits. If each tree's prediction has variance $\sigma^2$ and any two trees have correlation $\rho$, the variance of the average is

$$
\operatorname{Var}\Big(\frac{1}{B}\sum_{b=1}^{B} T_b\Big) = \rho\,\sigma^2 + \frac{1 - \rho}{B}\,\sigma^2
$$

The second term vanishes as $B$ grows. The first does not. **Adding trees can only take you down to $\rho\sigma^2$.** To go lower you have to make the trees less correlated.

```python
def variance_of_average(rho, B, trials=200000, seed=0):
    rng = np.random.default_rng(seed)
    shared = rng.normal(size=(trials, 1))            # the part all B models have in common
    own = rng.normal(size=(trials, B))               # the part unique to each model
    models = np.sqrt(rho) * shared + np.sqrt(1 - rho) * own   # each has variance 1, pairwise correlation rho
    return float(models.mean(axis=1).var())


assert abs(variance_of_average(0.0, 25) - 1 / 25) < 0.005            # independent: sigma^2 / B
assert abs(variance_of_average(0.5, 25) - (0.5 + 0.5 / 25)) < 0.01   # correlated: stuck near rho * sigma^2
```

## Random forests

A **random forest** is bagging plus one change that lowers $\rho$: at every split, the tree may only choose among a **random subset of the features** (commonly $\sqrt{d}$ for classification and $d/3$ for regression).

Why this helps: if one feature is a very strong predictor, every bagged tree splits on it first and the trees look alike. Restricting the candidates forces different trees to rely on different features. Each individual tree gets a little worse, but the trees become less correlated, and the average gets better.

Bagging and a small random forest, reusing `build_tree`:

```python
def train_forest(X, y, n_trees, rng, max_features=None):
    trees = []
    for _ in range(n_trees):
        idx = rng.integers(0, len(y), len(y))                 # bootstrap sample
        trees.append(build_tree(X[idx], y[idx], 50, rng, max_features))
    return trees


def predict_forest(trees, X):
    votes = np.mean([predict_tree(t, X) for t in trees], axis=0)
    return (votes >= 0.5).astype(int)


rng = np.random.default_rng(1)
forest = train_forest(X_train, y_train, n_trees=30, rng=rng)
forest_acc = float(np.mean(predict_forest(forest, X_test) == y_test))        # about 0.75
single_acc = float(np.mean([accuracy(t, X_test, y_test) for t in forest]))   # about 0.70 on average

assert forest_acc > single_acc + 0.03          # the vote beats its own members
assert forest_acc > accuracy(full, X_test, y_test)
```

Every tree in that forest fits its bootstrap sample perfectly and scores about 70% on test data. Their vote scores about 75%. Nothing about any single tree improved. The errors that came from memorized noise differ from tree to tree, so they get outvoted.

Properties of random forests worth knowing:

- **More trees never hurt** generalization. The error levels off. The number of trees is a compute budget, not something to tune for overfitting.
- They need little tuning and no feature scaling, which makes them an excellent baseline.
- Trees are independent, so training is easy to parallelize.
- **Feature importance** comes in two forms. Impurity-based importance sums each feature's impurity reductions across the forest. It is fast, but biased toward features with many distinct values. Permutation importance shuffles one feature on held-out data and measures the drop in accuracy. It is more trustworthy. Both are built and compared in [Explaining and auditing tabular models](#explaining-and-auditing-tabular-models).
- They are bulky and slower at prediction than a single model, and they do not extrapolate beyond the range of the training targets.

## Boosting

Bagging trains strong, overfit models independently and averages them. **Boosting** does the reverse: it trains **weak** models (typically very shallow trees) **one after another**, each concentrating on what the ensemble so far gets wrong, and adds them up. A weak learner is one that is only slightly better than guessing. The surprising result behind boosting is that weak learners can be combined into an arbitrarily accurate one.

### AdaBoost

AdaBoost (adaptive boosting) keeps a weight on every training example. Labels are coded as $y_i \in \{-1, +1\}$.

1. Start with equal weights $w_i = 1/n$.
2. For each round $t = 1, \dots, T$:
   - Fit a weak learner $h_t$ to the weighted data.
   - Compute its weighted error $\varepsilon_t$: the total weight of the examples it misclassifies.
   - Give it a say of $\alpha_t = \tfrac{1}{2} \ln \dfrac{1 - \varepsilon_t}{\varepsilon_t}$.
   - Multiply the weight of each misclassified example by $e^{\alpha_t}$ and each correct one by $e^{-\alpha_t}$, then rescale the weights to sum to 1.
3. Predict with the weighted vote $\operatorname{sign}\big(\sum_t \alpha_t h_t(x)\big)$.

The say $\alpha_t$ is large when the error is near 0, zero when the error is 0.5 (a coin flip deserves no vote), and negative when the error is above 0.5 (do the opposite of what it says).

The reweighting has a neat property: after the update, the examples the last learner got wrong carry exactly half the total weight. The next learner cannot do well by repeating its predecessor.

### AdaBoost worked on ten points

Ten points on a line at $x = 0, 1, \dots, 9$. The pattern is positive, negative, positive, which no single threshold can classify. The weak learner is a **decision stump**: one threshold, predict one sign on the left and the other on the right.

```python
def best_stump(x, y, w):
    """The threshold and orientation with the lowest weighted error."""
    best = None
    for t in np.arange(x.min() - 0.5, x.max() + 1.0, 1.0):
        for sign in (1, -1):                              # sign is the prediction left of t
            pred = np.where(x < t, sign, -sign)
            err = w[pred != y].sum()
            if best is None or err < best[0] - 1e-12:
                best = (err, t, sign)
    return best


def adaboost(x, y, rounds):
    n = len(y)
    w = np.full(n, 1 / n)
    model, history = [], []
    for _ in range(rounds):
        err, t, sign = best_stump(x, y, w)
        alpha = 0.5 * np.log((1 - err) / err)
        pred = np.where(x < t, sign, -sign)
        w = w * np.exp(-alpha * y * pred)                 # up-weight mistakes, down-weight hits
        w = w / w.sum()
        model.append((alpha, t, sign))
        history.append((err, alpha, w.copy(), pred != y))
    return model, history


def adaboost_predict(model, x):
    score = sum(alpha * np.where(x < t, sign, -sign) for alpha, t, sign in model)
    return np.sign(score)


x_pts = np.arange(10.0)
y_pts = np.array([1, 1, 1, -1, -1, -1, -1, 1, 1, 1])
model, history = adaboost(x_pts, y_pts, rounds=3)
```

What happens in each round:

| Round | Stump | Mistakes | Weighted error | Say $\alpha$ |
|---|---|---|---|---|
| 1 | $+$ if $x < 2.5$ | $x = 7, 8, 9$ | 0.300 | 0.424 |
| 2 | $+$ if $x > 6.5$ | $x = 0, 1, 2$ | 0.214 | 0.650 |
| 3 | $+$ everywhere | $x = 3, 4, 5, 6$ | 0.182 | 0.752 |

After round 1, the three missed points go from weight 0.1 each to 1/6 each, half the total. Round 2 therefore prioritizes them and gets them right, at the cost of the left group. Round 3 looks useless alone (it says "positive" for everything) but it is the tiebreaker: it sides with whichever of the first two stumps voted positive. For a middle point both earlier stumps vote negative, and $0.424 + 0.650 > 0.752$, so the total stays negative.

```python
errs = [h[0] for h in history]
alphas = [h[1] for h in history]
assert np.allclose(errs, [0.3, 0.2143, 0.1818], atol=1e-4)
assert np.allclose(alphas, [0.4236, 0.6496, 0.7520], atol=1e-4)

for err, alpha, new_w, missed in history:
    assert np.isclose(new_w[missed].sum(), 0.5)           # the mistakes now hold half the weight

assert np.mean(adaboost_predict(model[:1], x_pts) == y_pts) == 0.7
assert np.mean(adaboost_predict(model[:2], x_pts) == y_pts) == 0.7
assert np.mean(adaboost_predict(model, x_pts) == y_pts) == 1.0   # three weak rules, zero errors
```

Each stump alone is 70% accurate at best. The weighted vote of three is perfect.

**What AdaBoost is optimizing.** It can be derived as greedy, stage-by-stage minimization of the **exponential loss** $\sum_i e^{-y_i F(x_i)}$, where $F$ is the weighted sum of learners. That view explains its main weakness: the exponential loss grows very fast for badly misclassified points, so mislabeled examples and outliers receive enormous weight.

### Gradient boosting

Gradient boosting generalizes the idea to any differentiable loss, and it is the form used in practice.

Start with regression and squared error. The ensemble's prediction is a running sum:

$$
F_m(x) = F_{m-1}(x) + \eta \, h_m(x)
$$

What should the next tree $h_m$ predict? Whatever is still missing: the **residuals** $r_i = y_i - F_{m-1}(x_i)$. Fit a small tree to the residuals, add a fraction $\eta$ of it, and repeat.

Here is why it is called *gradient* boosting. For the loss $L = \tfrac{1}{2}(y - F)^2$, the derivative with respect to the prediction is $-(y - F)$. The residual is the **negative gradient of the loss with respect to the current prediction**. Fitting a tree to the residuals is taking a gradient descent step, except that the step is taken in the space of functions: each tree is an approximate downhill direction for the predictions on all training points at once. For any other loss, replace "residual" with "negative gradient" (the pseudo-residual). For log loss, the pseudo-residual is $y - p$, the same "label minus probability" that appeared in [logistic regression](./linear-models#the-gradient-derived).

```python
def fit_regression_stump(x, r):
    """Best single split of a 1D feature for predicting r with a constant on each side."""
    best = None
    xs = np.unique(x)
    for t in (xs[:-1] + xs[1:]) / 2:
        left, right = r[x <= t], r[x > t]
        sse = ((left - left.mean()) ** 2).sum() + ((right - right.mean()) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, t, left.mean(), right.mean())
    return best[1:]


def stump_predict(stump, x):
    t, left_value, right_value = stump
    return np.where(x <= t, left_value, right_value)


def gradient_boost(x, y, rounds, lr):
    base = y.mean()                                   # F_0: the best constant
    pred = np.full(len(y), base)
    stumps, train_mse = [], []
    for _ in range(rounds):
        residual = y - pred                           # negative gradient of squared error
        stump = fit_regression_stump(x, residual)
        pred = pred + lr * stump_predict(stump, x)
        stumps.append(stump)
        train_mse.append(float(np.mean((y - pred) ** 2)))
    return base, stumps, train_mse


def boost_predict(base, stumps, lr, x):
    return base + lr * sum(stump_predict(s, x) for s in stumps)


rng = np.random.default_rng(0)
x_gb = rng.uniform(0, 6, 200)
y_gb = np.sin(x_gb) + rng.normal(0, 0.2, 200)
x_gb_test = rng.uniform(0, 6, 2000)
y_gb_test = np.sin(x_gb_test) + rng.normal(0, 0.2, 2000)

base, stumps, train_mse = gradient_boost(x_gb, y_gb, rounds=300, lr=0.1)
assert all(a >= b for a, b in zip(train_mse, train_mse[1:]))      # training error never goes up
test_mse = float(np.mean((y_gb_test - boost_predict(base, stumps, 0.1, x_gb_test)) ** 2))
assert test_mse < 0.05                                            # close to the noise floor of 0.04
```

Three hundred one-split trees, each nearly useless, add up to a smooth fit of a sine wave with test error close to the noise floor.

### Controlling a boosted model

Unlike a random forest, a boosted model **does overfit if you keep adding trees**, because each round keeps reducing training error. The main controls:

- **Learning rate (shrinkage) $\eta$.** Smaller steps need more trees but generalize better. Typical values are 0.01 to 0.3.
- **Number of trees.** Chosen by early stopping on validation data. It trades off against the learning rate: halve one, roughly double the other.
- **Tree size.** Depth 1 (stumps) allows no interactions between features. Depth $k$ allows interactions among up to $k$ features. Depths of 3 to 8 are typical.
- **Subsampling.** Fitting each tree on a random fraction of the rows (stochastic gradient boosting) or of the columns adds bagging-style variance reduction.

```python
base_fast, stumps_fast, mse_fast = gradient_boost(x_gb, y_gb, rounds=300, lr=1.0)
test_fast = float(np.mean((y_gb_test - boost_predict(base_fast, stumps_fast, 1.0, x_gb_test)) ** 2))

assert mse_fast[-1] < train_mse[-1]       # full-size steps fit the training set more closely
assert test_fast > test_mse               # and generalize worse than the shrunken version
```

Boosted scores often need recalibrating before they are used as probabilities; see [Calibration](./evaluation-metrics#calibration).

### XGBoost, LightGBM and CatBoost

These libraries are engineered implementations of gradient-boosted trees. The ideas they add, at the level an interview expects:

- **XGBoost** uses a second-order (Newton) approximation of the loss when choosing splits and leaf values, adds explicit L1/L2 penalties on leaf values and a penalty per leaf, and handles missing values by learning a default direction at each split.
- **LightGBM** buckets feature values into histograms so split finding is much faster, and grows trees leaf-wise (always splitting the leaf with the largest gain) instead of level by level.
- **CatBoost** specializes in categorical features, using an ordered form of target statistics designed to avoid [target leakage](./features-and-dimensionality#data-leakage).

Their ranking objective is LambdaMART, explained in [Recommender systems](./recommender-systems#listwise-lambdarank-and-lambdamart).

## Bagging versus boosting

| | Bagging / random forest | Boosting |
|---|---|---|
| Trees are built | Independently, in parallel | Sequentially, each depends on the last |
| Base learner | Deep trees (low bias, high variance) | Shallow trees (high bias, low variance) |
| Mainly reduces | Variance | Bias (and some variance) |
| More trees | Never hurts | Eventually overfits |
| Sensitivity to label noise | Low | Higher |
| Tuning needed | Little | More (learning rate, trees, depth) |
| Typical accuracy on tabular data | Strong | Usually the best |

**Stacking** is a third way to combine models: train several different models, then train a final model on their predictions (made out-of-fold, to avoid leakage).

### When to use what

- **A single small tree:** when a human must read and audit the rule.
- **Random forest:** a robust baseline with almost no tuning. Good when the data is noisy.
- **Gradient boosting:** when you want the best accuracy on tabular data and can afford some tuning.
- **Linear models:** when the relationship really is close to additive, when data is very high-dimensional and sparse (text), when you need to extrapolate, or when you need coefficients you can explain.
- **Neural networks:** when the input is images, audio or text, where learned features beat hand-made ones.

## Explaining and auditing tabular models

A forest or a boosted ensemble is hundreds of trees, and nobody can read it the way they can read one small tree. Yet tabular models decide loans, fraud flags and medical triage, so two questions follow every deployment. **What is the model relying on?** And **does it treat groups of people differently?** This section builds the standard tools for both, and is as careful about what they cannot tell you as about what they can.

### Impurity importance and its bias

Trees come with a free importance score. Every split reduces impurity by some amount. Weight each reduction by the fraction of training rows that reach the node, add them up per feature, and average over the trees. This is **impurity-based importance** (also called Gini importance or mean decrease in impurity).

It has a systematic flaw. A feature with many distinct values offers many candidate thresholds, so it has many chances to find a split that looks good by luck, especially deep in the tree where nodes hold few rows. A binary feature offers exactly one split. And because the score is computed on training data, splits that only memorize noise count as much as splits that generalize.

The experiment: one binary feature that agrees with the label 75% of the time, and one continuous feature of pure noise. A fully grown tree splits on the real feature once, then spends dozens of splits carving up the noise feature to memorize the remaining labels.

```python
def impurity_importance(tree, X, y, total=None):
    """Per-feature sum of Gini drops, each weighted by the share of training rows at its node."""
    total = len(y) if total is None else total
    scores = np.zeros(X.shape[1])
    if tree["leaf"]:
        return scores
    mask = X[:, tree["feature"]] <= tree["threshold"]
    scores[tree["feature"]] = len(y) / total * impurity_drop(y, y[mask], y[~mask], gini)
    return (scores + impurity_importance(tree["left"], X[mask], y[mask], total)
            + impurity_importance(tree["right"], X[~mask], y[~mask], total))


def make_signal_and_noise(n, rng):
    signal = rng.integers(0, 2, n)
    y = np.where(rng.uniform(size=n) < 0.25, 1 - signal, signal)      # label = signal, flipped 25% of the time
    return np.column_stack([signal, rng.uniform(size=n)]).astype(float), y


xa_rng = np.random.default_rng(7)
X_imp, y_imp = make_signal_and_noise(300, xa_rng)
X_imp_test, y_imp_test = make_signal_and_noise(2000, xa_rng)
deep_tree = build_tree(X_imp, y_imp, max_depth=50)

imp_share = impurity_importance(deep_tree, X_imp, y_imp)
imp_share = imp_share / imp_share.sum()
assert imp_share[1] > 0.7          # the pure-noise feature gets about 80% of the importance
```

### Permutation importance

A better question is: how much worse does the model get when a feature's information is destroyed?

1. Score the fitted model on **held-out** data.
2. For feature $j$, shuffle its column. This breaks its link to the label and to the other features but keeps its own distribution.
3. Score again. The drop is the importance of feature $j$. Repeat with a few different shuffles and average.

It works for any model, needs no retraining and costs one pass of predictions per feature per repeat. The held-out data matters: on training rows the memorized noise looks essential, because the model really does use it there.

```python
def permutation_importance(predict, X, y, rng, repeats=5):
    """Mean drop in accuracy when one column is shuffled. O(repeats * d) prediction passes."""
    base_acc = np.mean(predict(X) == y)
    drops = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        for _ in range(repeats):
            X_perm = X.copy()
            X_perm[:, j] = rng.permutation(X_perm[:, j])
            drops[j] += base_acc - np.mean(predict(X_perm) == y)
    return drops / repeats


def predict_deep(X):
    return predict_tree(deep_tree, X)


perm_test = permutation_importance(predict_deep, X_imp_test, y_imp_test, xa_rng)
perm_train = permutation_importance(predict_deep, X_imp, y_imp, xa_rng)
assert perm_test[0] > 0.1 and abs(perm_test[1]) < 0.03      # held-out: signal matters, noise does not
assert perm_train[1] > 0.25                                 # training rows: the noise looks vital
```

**The correlated-features problem.** Shuffling one column while leaving its near-duplicate alone does two bad things. The model can still read the signal from the duplicate, so each of a correlated pair looks unimportant even when the pair is essential. And the shuffled rows are combinations that never occur (a 20-year-old with 30 years of work history), so the model is scored on inputs it was never trained on. Below, a model averages two copies of one signal. Each copy alone appears half as important as the pair shuffled together.

```python
def predict_from_copies(X):
    return (X[:, 0] + X[:, 1] > 0).astype(int)


z_copy = xa_rng.normal(size=4000)
X_copy = np.column_stack([z_copy, z_copy])
y_copy = (z_copy > 0).astype(int)
single = permutation_importance(predict_from_copies, X_copy, y_copy, xa_rng)
joint_rows = xa_rng.permutation(4000)
joint_drop = 1.0 - np.mean(predict_from_copies(X_copy[joint_rows]) == y_copy)      # shuffle both together
assert np.allclose(single, 0.25, atol=0.03) and abs(joint_drop - 0.5) < 0.03
```

The remedies are to shuffle correlated features as a group, or to cluster them and keep one per cluster before interpreting.

### Partial dependence and ICE

Importance says *whether* a feature matters. **Partial dependence** shows *how*. For feature $j$ and a value $v$, set feature $j$ to $v$ in every row, leave everything else alone, and average the predictions. Sweeping $v$ traces a curve of the model's average output against the feature. An **ICE** (individual conditional expectation) plot draws the same curve for each row separately; the partial dependence curve is the average of the ICE curves.

The average can hide what matters. If a feature pushes predictions up for half the rows and down for the other half, the partial dependence is flat while every ICE curve is steep. That is an interaction, and it is the reason to look at ICE curves. Both plots share permutation importance's weakness: setting a feature to $v$ in every row creates impossible combinations when features are correlated.

```python
def ice_curves(model, X, j, grid):
    curves = np.empty((len(X), len(grid)))
    for g, v in enumerate(grid):
        X_set = X.copy()
        X_set[:, j] = v
        curves[:, g] = model(X_set)
    return curves                                   # one row per example; the column means are the partial dependence


def interaction_model(X):
    return X[:, 0] * X[:, 1]


X_pd = np.column_stack([xa_rng.normal(size=1000), np.repeat([-1.0, 1.0], 500)])
ice = ice_curves(interaction_model, X_pd, 0, np.array([-2.0, 0.0, 2.0]))
assert np.allclose(ice.mean(axis=0), 0)                       # flat partial dependence
assert np.allclose(np.abs(ice[:, 2] - ice[:, 0]), 4)          # every individual curve has slope +1 or -1
```

### Shapley values from the ground up

The tools so far describe the model as a whole. A **local** explanation answers a narrower question: this applicant was scored 100 when the average score is 50; how much of the extra 50 is due to each feature?

Game theory answered this in 1953, for a different purpose. A **cooperative game** has players and a value function $v(S)$ giving the payout that any subset $S$ of players can earn together. The task is to split the full team's payout fairly. Here the players are features, and $v(S)$ is the model's expected prediction when only the features in $S$ are known.

The difficulty is that a player's contribution depends on who is already on the team. Take two features, income (A) and credit history (B):

| Known features | Expected prediction |
|---|---|
| none | 50 |
| A only | 60 |
| B only | 70 |
| A and B | 100 |

If A is revealed first it adds $60 - 50 = 10$, and B then adds $100 - 60 = 40$. If B is revealed first it adds 20, and A then adds $100 - 70 = 30$. Neither order is privileged, so average them: A gets $(10 + 30)/2 = 20$ and B gets $(40 + 20)/2 = 30$. Together they account for the whole gap of 50. Alone the features are worth 10 and 20, and the remaining 20 exists only when both are present. The averaging splits that interaction evenly.

The **Shapley value** of player $j$ is this average of marginal contributions over all $d!$ orderings. Grouping the orderings by the set $S$ of players that come before $j$ gives the usual formula:

$$
\phi_j = \sum_{S \subseteq N \setminus \{j\}} \frac{\lvert S \rvert!\,(d - \lvert S \rvert - 1)!}{d!}\,\big[v(S \cup \{j\}) - v(S)\big]
$$

The weight is the fraction of orderings in which exactly the players in $S$ precede $j$. Shapley proved that this is the only way of sharing that satisfies four properties at once:

- **Efficiency.** The shares add up to $v(\text{all}) - v(\text{none})$. Nothing is left unexplained.
- **Symmetry.** Two players that contribute the same amount to every team get equal shares.
- **Dummy.** A player that never changes any team's payout gets zero.
- **Additivity.** For a game that is the sum of two games, the shares are the sums of the shares. (For an ensemble that averages models, the explanation is the average of the per-model explanations.)

```python
import math
from itertools import combinations, permutations


def shapley_values(value, d):
    """Exact Shapley values for players 0..d-1. value(frozenset) is the payout. O(d * 2^d) value calls."""
    phi = np.zeros(d)
    for j in range(d):
        others = [k for k in range(d) if k != j]
        for size in range(d):
            weight = math.factorial(size) * math.factorial(d - size - 1) / math.factorial(d)
            for subset in combinations(others, size):
                phi[j] += weight * (value(frozenset(subset) | {j}) - value(frozenset(subset)))
    return phi


def shapley_by_orderings(value, d):
    """The definition itself: average each player's marginal contribution over all d! orderings."""
    phi = np.zeros(d)
    orders = list(permutations(range(d)))
    for order in orders:
        seen = frozenset()
        for j in order:
            phi[j] += value(seen | {j}) - value(seen)
            seen = seen | {j}
    return phi / len(orders)


loan_game = {frozenset(): 50, frozenset({0}): 60, frozenset({1}): 70, frozenset({0, 1}): 100}
assert np.allclose(shapley_values(loan_game.__getitem__, 2), [20, 30])       # the worked example
assert np.allclose(shapley_by_orderings(loan_game.__getitem__, 2), [20, 30])
```

Where the Shapley value sits among other solution concepts is covered in [Game theory](../math/game-theory#cooperative-games-briefly).

### SHAP: Shapley values for a prediction

To use this on a model, one thing must be decided: what does the model predict when a feature is "not known"? Most models cannot skip an input. **SHAP** (Lundberg and Lee, 2017) fills the missing features with values from a **background dataset** and averages the predictions. The result is an additive explanation of one prediction:

$$
f(x) = \underbrace{E[f(X)]}_{\text{base value}} + \sum_{j=1}^{d} \phi_j
$$

```python
def interventional_value(model, x, background):
    """v(S): average prediction when the features in S are set to x and the rest come from background rows."""
    def value(subset):
        rows = background.copy()
        cols = list(subset)
        rows[:, cols] = x[cols]
        return float(model(rows).mean())
    return value


def shap_demo_model(X):
    return 2 * X[:, 0] + X[:, 1] * X[:, 2]           # feature 3 is never used


background = xa_rng.normal(size=(200, 4))
x_explain = np.array([1.5, -1.0, 2.0, 0.7])
shap_value_fn = interventional_value(shap_demo_model, x_explain, background)
phi = shapley_values(shap_value_fn, 4)

assert np.isclose(phi.sum(), shap_demo_model(x_explain[None])[0] - shap_demo_model(background).mean())   # efficiency
assert phi[3] == 0                                                           # dummy: the unused feature gets nothing
assert np.isclose(phi[0], 2 * (x_explain[0] - background[:, 0].mean()))      # additive term: weight * (x - mean)
assert np.allclose(phi, shapley_by_orderings(shap_value_fn, 4))
assert phi[1] < 0 and phi[2] < 0             # the product term (-2 here) is shared between its two features
```

Exact computation needs all $2^d$ subsets, which is hopeless beyond a few dozen features. Two algorithms make it practical:

- **KernelSHAP** samples subsets, evaluates the model on each, and fits a weighted linear regression whose coefficients estimate the Shapley values. It works for any model and is slow and noisy.
- **TreeSHAP** is exact and fast for tree ensembles. A tree's prediction with some features missing can be computed by following both branches at every split on a missing feature. TreeSHAP tracks, for all subsets at once, how much weight flows down each path, so it runs in time polynomial in the size of the trees and never enumerates subsets.

**Interventional or conditional?** There are two ways to fill in missing features, and they give different answers when features are correlated.

- **Interventional** (marginal): draw the missing features from the background regardless of the known ones, as the code above does. A feature the model never reads always gets zero. The cost is scoring the model on unrealistic rows.
- **Conditional**: draw the missing features from their distribution *given* the known ones. The rows stay realistic, but a feature the model never reads can get credit, because knowing it reveals a correlated feature the model does read.

Suppose a model reads only income, and zip code predicts income perfectly. Interventional values give zip code nothing. Conditional values split the credit equally, because revealing either one reveals the prediction:

```python
income_only_gap = 40.0                                     # f(x) - E[f(X)] for this row
interventional_game = lambda s: income_only_gap if 0 in s else 0.0
conditional_game = lambda s: income_only_gap if len(s) > 0 else 0.0       # either feature reveals income
assert np.allclose(shapley_values(interventional_game, 2), [40, 0])
assert np.allclose(shapley_values(conditional_game, 2), [20, 20])
```

Neither is wrong. The first is faithful to the model's wiring, the second to the information in the data, and with correlated features no single attribution is "the" explanation. Know which one your tool computes.

**From local to global.** Averaging $\lvert \phi_j \rvert$ over many rows gives a global importance score in the units of the prediction. Plotting $\phi_j$ against the feature's value for every row gives a dependence plot that, unlike partial dependence, shows the spread caused by interactions.

**What explanations are not.** All of these methods explain **the model, not the world**. A large attribution means the model's output moves with that feature. It does not mean that changing the feature for a real person would change their outcome; that is a causal claim and needs the tools of [causal inference](./causal-inference). An explanation also says nothing about whether the model is right. A model that leans on a leaked or spurious feature will have a clean, confident and misleading explanation, which is in fact one of the best uses of these tools: finding out that it does.

### Fairness metrics

A **protected attribute** is a characteristic such as race, sex, age or disability that decisions should not turn on. The obvious fix, deleting the column, does not work. Other features act as **proxies**: zip code, first name, shopping history and browser language can jointly reconstruct the deleted attribute, and a flexible model will use them. Removing the column also removes your ability to *measure* disparity. Auditing needs the attribute.

Auditing means computing a [confusion matrix](./evaluation-metrics#classification-the-confusion-matrix) separately for each group and comparing rates. The main criteria each ask for one rate to be equal across groups:

| Criterion | Must be equal across groups | Formula |
|---|---|---|
| Demographic parity | Selection rate, $P(\hat{y} = 1)$ | $\frac{TP + FP}{n}$ |
| Equal opportunity | True positive rate | $\frac{TP}{TP + FN}$ |
| Equalized odds | True positive rate and false positive rate | $\frac{TP}{TP + FN}$ and $\frac{FP}{FP + TN}$ |
| Predictive parity | Precision, $P(y = 1 \mid \hat{y} = 1)$ | $\frac{TP}{TP + FP}$ |

Demographic parity ignores the labels altogether: it asks only that groups are selected at the same rate. Equal opportunity asks that people who deserve the positive outcome have the same chance of getting it. Equalized odds adds that people who do not are wrongly flagged at the same rate. Predictive parity asks that a positive prediction means the same thing in each group. Its version for scores is **calibration within groups**: among people given a score of 0.7, about 70% are positive, in every group.

**You cannot have them all.** Let $p$ be a group's base rate, the fraction that is actually positive. The four counts of a confusion matrix are tied together by an identity (Chouldechova, 2016):

$$
\text{FPR} = \frac{p}{1 - p} \cdot \frac{1 - \text{PPV}}{\text{PPV}} \cdot \text{TPR}
$$

It follows from the definitions: $FP = TP \cdot \frac{1 - \text{PPV}}{\text{PPV}}$, $TP = \text{TPR} \cdot p\,n$, and there are $(1 - p)\,n$ negatives. If two groups have different base rates and the classifier has the same precision and the same true positive rate in both, the identity forces their false positive rates to differ. Predictive parity and equalized odds are incompatible unless base rates are equal or the classifier is perfect. Kleinberg, Mullainathan and Raghavan (2016) proved the matching result for scores: calibration within groups and balanced average scores for the positive and negative classes cannot all hold except in those same two special cases.

A numeric example. Two groups of 1,000 people, base rates 50% and 20%, and a classifier with TPR 0.8 and precision 0.8 in both:

| | Positives | TP | FP | False positive rate |
|---|---|---|---|---|
| Group A ($p = 0.5$) | 500 | 400 | 100 | $100 / 500 = 0.20$ |
| Group B ($p = 0.2$) | 200 | 160 | 40 | $40 / 800 = 0.05$ |

Equally precise and equally sensitive, and a person in group A who should not be flagged is flagged four times as often. No amount of engineering removes this. It is arithmetic.

**Mitigation happens at three stages.**

| Stage | Examples | Tradeoff |
|---|---|---|
| Pre-processing (the data) | Reweight or resample groups, collect more data for a group the model serves badly, transform proxy features | Works with any model, but offers no guarantee about the final metric |
| In-processing (the training) | Add a fairness constraint or penalty to the loss | Best accuracy for a given fairness level, but ties training to one criterion and needs a custom objective |
| Post-processing (the decisions) | Group-specific thresholds on the scores of a finished model | Simple and model-agnostic, but uses the protected attribute at decision time, which some laws restrict, and costs accuracy |

The code below audits a perfectly calibrated score with one threshold, then applies group-specific thresholds to equalize the true positive rate, the post-processing approach of Hardt, Price and Srebro (2016).

```python
def group_rates(y, y_hat):
    tp = np.sum((y_hat == 1) & (y == 1))
    fp = np.sum((y_hat == 1) & (y == 0))
    fn = np.sum((y_hat == 0) & (y == 1))
    tn = np.sum((y_hat == 0) & (y == 0))
    return {"base": (tp + fn) / len(y), "selection": (tp + fp) / len(y),
            "tpr": tp / (tp + fn), "fpr": fp / (fp + tn), "ppv": tp / (tp + fp)}


def chouldechova_fpr(rates):
    p = rates["base"]
    return p / (1 - p) * (1 - rates["ppv"]) / rates["ppv"] * rates["tpr"]


table_a = group_rates(np.repeat([1, 1, 0, 0], [400, 100, 100, 400]), np.repeat([1, 0, 1, 0], [400, 100, 100, 400]))
table_b = group_rates(np.repeat([1, 1, 0, 0], [160, 40, 40, 760]), np.repeat([1, 0, 1, 0], [160, 40, 40, 760]))
assert table_a["tpr"] == table_b["tpr"] == 0.8 and table_a["ppv"] == table_b["ppv"] == 0.8
assert np.isclose(table_a["fpr"], 0.20) and np.isclose(table_b["fpr"], 0.05)

# Each person has a true risk; the score IS that risk, so it is calibrated in both groups by construction.
fair_rng = np.random.default_rng(9)
n_group = 20000
risk_a, risk_b = fair_rng.beta(4, 4, n_group), fair_rng.beta(2, 6, n_group)       # mean risk 0.50 and 0.25
y_a = (fair_rng.uniform(size=n_group) < risk_a).astype(int)
y_b = (fair_rng.uniform(size=n_group) < risk_b).astype(int)
for risk, y in ((risk_a, y_a), (risk_b, y_b)):
    for lo in (0.1, 0.3, 0.5):
        in_bin = (risk >= lo) & (risk < lo + 0.2)
        assert abs(risk[in_bin].mean() - y[in_bin].mean()) < 0.03                 # calibration within groups

# One threshold for everyone: calibrated, and very unequal error rates.
rates_a = group_rates(y_a, (risk_a >= 0.5).astype(int))
rates_b = group_rates(y_b, (risk_b >= 0.5).astype(int))
assert rates_a["tpr"] > rates_b["tpr"] + 0.4          # 0.64 against 0.15
assert rates_a["fpr"] > rates_b["fpr"] + 0.3          # 0.36 against 0.04
assert rates_a["selection"] > 5 * rates_b["selection"]
for rates in (table_a, table_b, rates_a, rates_b):
    assert np.isclose(rates["fpr"], chouldechova_fpr(rates))      # the identity holds for any confusion matrix

# Post-processing: lower group B's threshold until its true positive rate matches group A's.
positives_b = np.sort(risk_b[y_b == 1])
threshold_b = positives_b[int(round((1 - rates_a["tpr"]) * len(positives_b)))]    # about 0.27
equalized_b = group_rates(y_b, (risk_b >= threshold_b).astype(int))
assert abs(equalized_b["tpr"] - rates_a["tpr"]) < 0.01            # equal opportunity achieved
assert equalized_b["ppv"] < rates_a["ppv"] - 0.2                  # predictive parity lost: 0.40 against 0.64
accuracy_before = np.mean((risk_b >= 0.5) == y_b)
accuracy_after = np.mean((risk_b >= threshold_b) == y_b)
assert accuracy_after < accuracy_before - 0.05                    # and group B's accuracy fell, 0.76 to 0.67
```

The score was as good as a score can be, the true risk itself, and it still produced unequal error rates under one threshold, and unequal precision once the thresholds were adjusted. Which inequality to accept is not a modeling question. It depends on what the errors cost and who bears them: a missed loan, a wrongful flag and an unneeded medical test are different harms. It also depends on whether the labels deserve trust, since a recorded outcome such as an arrest can carry the bias of past decisions. The impossibility result means that choosing a fairness metric is choosing a value judgment. The technical job is to measure the rates per group, show the tradeoffs with numbers, and put the choice in front of the people accountable for it.

## Common traps

- **"Random forests cannot overfit."** Adding trees does not cause overfitting, but each tree can still be too deep for a small, noisy dataset. The forest reduces variance. It does not remove it.
- **"Boosting is just bagging done in sequence."** Bagging averages independent models to reduce variance. Boosting fits each model to the current errors to reduce bias. Different mechanism, different failure modes.
- **"More boosting rounds is always better."** Training error keeps falling while validation error turns up. Use early stopping.
- **"Trees need scaled features."** Splits depend only on the order of values. Scaling changes nothing.
- **"Impurity-based feature importance tells you what matters causally."** It tells you what the model used. It inflates high-cardinality features and splits credit arbitrarily among correlated ones.
- **"A large SHAP value means changing that feature would change the outcome."** It means the model's output moves with the feature. Whether the world would respond is a causal question the model cannot answer, and with correlated features even the attribution depends on how missing features are filled in.
- **"We dropped the protected attribute, so the model cannot discriminate."** Proxies carry the same information, and without the attribute you cannot measure the disparity. Audit per-group error rates instead, and expect that not every fairness criterion can hold at once when base rates differ.
- **"Information gain is unbiased across features."** A feature with a unique value per row (an ID) gives perfect purity and maximal gain while being useless. C4.5's gain ratio and limits on leaf size address this.
- **"Gradient boosting fits residuals, so it only works for regression."** For any loss, the trees fit the negative gradient. For squared error that happens to be the residual.

## Explain it simply

**A decision tree** is a game of twenty questions. To guess whether an email is spam you ask the single most revealing yes/no question first ("does it have a link?"), then the most revealing follow-up for each answer, and so on until you are confident. Learning a tree means working out which questions are most revealing, where "revealing" means the answers sort the examples into cleaner piles.

One person playing twenty questions from a small set of examples picks up odd superstitions. So you use a crowd.

**A random forest** is asking a hundred people who each studied a slightly different pile of examples, and who were each allowed to look at only some of the clues, then taking a vote. Their individual superstitions are different, so they cancel out. What they agree on is the real pattern. It works for the same reason the average of many guesses at the number of sweets in a jar beats most individual guesses, as long as the guessers are not all copying each other.

**Boosting** is a relay of tutors. The first tutor teaches a rough rule. The second looks only at the problems the student still gets wrong and teaches a small correction. The third corrects what is left. Each tutor is unremarkable, but the stack of small corrections becomes an expert. The danger is a tutor who starts "correcting" things that were only typos in the answer key, which is why you stop when a practice test stops improving.

## Practice questions

1. How does a decision tree choose which feature and threshold to split on?
2. Compute the entropy and Gini impurity of a node with 8 positive and 2 negative examples.
3. Why are deep decision trees high-variance, and name two ways to control it within a single tree.
4. What is a bootstrap sample, and roughly what fraction of the original rows does it contain?
5. Bagging averages trees. Why does a random forest add feature subsampling on top?
6. What is the out-of-bag error?
7. In AdaBoost, what happens to an example's weight when it is misclassified, and how is a learner's vote determined?
8. Why is it called "gradient" boosting?
9. Compare bagging and boosting in terms of bias and variance.
10. Your gradient-boosted model has 99% training accuracy and 80% validation accuracy. What would you change?
11. Why should permutation importance be computed on held-out data, and what goes wrong when two features are highly correlated?
12. A model's expected prediction is 10 with no features known, 30 knowing only A, 10 knowing only B, and 50 knowing both. Compute the Shapley values of A and B and check the efficiency property.
13. Two groups have base rates of 40% and 10%. A classifier has true positive rate 0.75 and precision 0.6 in both. Find each group's false positive rate and selection rate. Which fairness criteria hold?

::: details Answers
1. It evaluates every candidate split and picks the one with the largest reduction in impurity: parent impurity minus the size-weighted impurity of the children. Impurity is entropy or Gini for classification, variance for regression. The choice is greedy and is never revisited.
2. With $p = 0.8$: entropy is $-(0.8\log_2 0.8 + 0.2\log_2 0.2) \approx 0.722$ bits. Gini is $1 - (0.64 + 0.04) = 0.32$.
3. They keep splitting until leaves are pure, so they fit noise, and a small change in the data can change a split near the root and everything beneath it. Control it by limiting depth or leaf size (pre-pruning) or by pruning afterwards with a complexity penalty.
4. A sample of $n$ rows drawn with replacement from the $n$ training rows. It contains about 63.2% of the distinct rows, since the chance a row is never drawn is $(1 - 1/n)^n \approx 1/e$.
5. The variance of an average of correlated models is $\rho\sigma^2 + (1-\rho)\sigma^2/B$. More trees shrink only the second term. Restricting each split to a random subset of features makes the trees less alike, lowering $\rho$ and therefore the floor.
6. Each row is predicted using only the trees whose bootstrap samples did not include it. The resulting error is an estimate of generalization error that needs no separate validation set.
7. Its weight is multiplied by $e^{\alpha}$ (and correctly classified examples by $e^{-\alpha}$) and then normalized, so the next learner focuses on it. A learner's vote is $\alpha = \tfrac{1}{2}\ln\frac{1-\varepsilon}{\varepsilon}$, where $\varepsilon$ is its weighted error: accurate learners get a large vote, a coin flip gets zero.
8. Each new tree is fitted to the negative gradient of the loss with respect to the current predictions, so adding it is a gradient descent step in function space. For squared error the negative gradient is the residual.
9. Bagging combines low-bias, high-variance models and reduces variance, leaving bias roughly unchanged. Boosting combines high-bias, low-variance models and reduces bias step by step. It can also raise variance if run too long.
10. It is overfitting. Use early stopping to pick fewer trees, lower the learning rate, make trees shallower or require more examples per leaf, subsample rows and columns, add regularization on leaf values, or get more data.
11. On training data the model's memorized noise looks useful, so features it overfit to get credit; held-out data measures what the model relies on to generalize. With two highly correlated features, shuffling one leaves the signal available through the other, so both look unimportant even if the pair is essential, and the shuffled rows are unrealistic combinations the model never saw. Shuffle correlated features together, or keep one per cluster.
12. Order A then B: A adds $30 - 10 = 20$, B adds $50 - 30 = 20$. Order B then A: B adds $10 - 10 = 0$, A adds $50 - 10 = 40$. Averaging, $\phi_A = (20 + 40)/2 = 30$ and $\phi_B = (20 + 0)/2 = 10$. Efficiency: $30 + 10 = 40 = 50 - 10$. B is worth nothing alone and still gets credit, because it adds 20 once A is present; the interaction is split evenly.
13. Use $\text{FPR} = \frac{p}{1-p} \cdot \frac{1 - \text{PPV}}{\text{PPV}} \cdot \text{TPR}$. First group: $\frac{0.4}{0.6} \cdot \frac{0.4}{0.6} \cdot 0.75 \approx 0.33$. Second group: $\frac{0.1}{0.9} \cdot \frac{0.4}{0.6} \cdot 0.75 \approx 0.056$. Selection rate is $\text{TPR} \cdot p / \text{PPV}$: 0.5 and 0.125. Equal opportunity (equal TPR) and predictive parity (equal precision) hold. Equalized odds fails because the false positive rates differ sixfold, and demographic parity fails because the selection rates differ fourfold.
:::

## Further reading

- [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/) (Hastie, Tibshirani, Friedman), free PDF. Chapter 9 (trees), 10 (boosting), 15 (random forests).
- [An Introduction to Statistical Learning](https://www.statlearning.com/), Chapter 8, free PDF. A gentler treatment of the same topics.
- Breiman, [Random Forests](https://doi.org/10.1023/A:1010933404324) (2001), the original paper, open access.
- Freund and Schapire, [A Short Introduction to Boosting](https://cseweb.ucsd.edu/~yfreund/papers/IntroToBoosting.pdf) (1999).
- Friedman, [Greedy Function Approximation: A Gradient Boosting Machine](https://doi.org/10.1214/aos/1013203451) (2001), open access.
- Chen and Guestrin, [XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754) (2016).
- Christoph Molnar, [Interpretable Machine Learning](https://christophm.github.io/interpretable-ml-book/) (free online, CC BY-NC-SA 4.0). See the chapters on [permutation feature importance](https://christophm.github.io/interpretable-ml-book/feature-importance.html), [partial dependence](https://christophm.github.io/interpretable-ml-book/pdp.html), [Shapley values](https://christophm.github.io/interpretable-ml-book/shapley.html) and [SHAP](https://christophm.github.io/interpretable-ml-book/shap.html).
- Lundberg and Lee, [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874) (2017), the SHAP paper.
- Barocas, Hardt and Narayanan, [Fairness and Machine Learning](https://fairmlbook.org/) (MIT Press, 2023; free online, CC BY-NC-ND 4.0). The classification chapter covers the criteria above and their incompatibility.
- Chouldechova, [Fair prediction with disparate impact](https://arxiv.org/abs/1610.07524) (2016), and Kleinberg, Mullainathan and Raghavan, [Inherent Trade-Offs in the Fair Determination of Risk Scores](https://arxiv.org/abs/1609.05807) (2016): the two impossibility results.
- Hardt, Price and Srebro, [Equality of Opportunity in Supervised Learning](https://arxiv.org/abs/1610.02413) (2016): equalized odds, equal opportunity and threshold post-processing.
- [scikit-learn user guide: Decision trees](https://scikit-learn.org/stable/modules/tree.html) and [Ensembles](https://scikit-learn.org/stable/modules/ensemble.html).
