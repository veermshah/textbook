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
- **Feature importance** comes in two forms. Impurity-based importance sums each feature's impurity reductions across the forest. It is fast, but biased toward features with many distinct values. Permutation importance shuffles one feature on held-out data and measures the drop in accuracy. It is more trustworthy.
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

### XGBoost, LightGBM and CatBoost

These libraries are engineered implementations of gradient-boosted trees. The ideas they add, at the level an interview expects:

- **XGBoost** uses a second-order (Newton) approximation of the loss when choosing splits and leaf values, adds explicit L1/L2 penalties on leaf values and a penalty per leaf, and handles missing values by learning a default direction at each split.
- **LightGBM** buckets feature values into histograms so split finding is much faster, and grows trees leaf-wise (always splitting the leaf with the largest gain) instead of level by level.
- **CatBoost** specializes in categorical features, using an ordered form of target statistics designed to avoid [target leakage](./features-and-dimensionality#data-leakage).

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

## Common traps

- **"Random forests cannot overfit."** Adding trees does not cause overfitting, but each tree can still be too deep for a small, noisy dataset. The forest reduces variance. It does not remove it.
- **"Boosting is just bagging done in sequence."** Bagging averages independent models to reduce variance. Boosting fits each model to the current errors to reduce bias. Different mechanism, different failure modes.
- **"More boosting rounds is always better."** Training error keeps falling while validation error turns up. Use early stopping.
- **"Trees need scaled features."** Splits depend only on the order of values. Scaling changes nothing.
- **"Impurity-based feature importance tells you what matters causally."** It tells you what the model used. It inflates high-cardinality features and splits credit arbitrarily among correlated ones.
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
:::

## Further reading

- [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/) (Hastie, Tibshirani, Friedman), free PDF. Chapter 9 (trees), 10 (boosting), 15 (random forests).
- [An Introduction to Statistical Learning](https://www.statlearning.com/), Chapter 8, free PDF. A gentler treatment of the same topics.
- Breiman, [Random Forests](https://doi.org/10.1023/A:1010933404324) (2001), the original paper, open access.
- Freund and Schapire, [A Short Introduction to Boosting](https://cseweb.ucsd.edu/~yfreund/papers/IntroToBoosting.pdf) (1999).
- Friedman, [Greedy Function Approximation: A Gradient Boosting Machine](https://doi.org/10.1214/aos/1013203451) (2001), open access.
- Chen and Guestrin, [XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754) (2016).
- [scikit-learn user guide: Decision trees](https://scikit-learn.org/stable/modules/tree.html) and [Ensembles](https://scikit-learn.org/stable/modules/ensemble.html).
