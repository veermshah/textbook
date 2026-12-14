---
title: "Feature engineering and dimensionality reduction"
description: "Turning raw data into model inputs: scaling, encoding, missing values, feature selection, data leakage and how to prevent it, and PCA derived and coded."
---

# Feature engineering and dimensionality reduction

**Feature engineering** turns raw data into numeric inputs a model can learn from: scaling, encoding categories, handling missing values and avoiding data leakage. **Dimensionality reduction** such as PCA compresses many features into a few that keep most of the information.

## Where this fits

The earlier chapters treated the feature matrix $X$ as given. In real projects it is not. You start with timestamps, free text, categories, missing entries and columns on wildly different scales, and most of the work, and most of the gains, come from turning that into numbers a model can use. A [linear model](./linear-models) with well-designed features often beats a complex model fed raw columns.

This chapter has three parts:

1. **Feature engineering:** scaling, encoding categories, handling missing values, creating and selecting features.
2. **Data leakage:** the ways information about the answer slips into training, which produces models that look excellent offline and fail in production. This is the most expensive class of mistake in applied ML.
3. **Dimensionality reduction:** compressing many features into a few, with **principal component analysis (PCA)** as the main tool.

Deep learning changes the picture for images, audio and text, where networks learn their own features from raw input (see [Neural networks and backpropagation](../deep-learning/backpropagation)). For tabular data, which is most business data, everything here still applies, and leakage applies everywhere.

**Course mapping.** Feature preprocessing, feature selection and PCA are covered in CS 4375 (Introduction to Machine Learning) and CS 6375 (Machine Learning). PCA rests on the eigendecomposition and SVD from [Linear algebra for ML](../math/linear-algebra).

## Scaling

Many models are sensitive to the numeric range of each feature:

| Model family | Needs scaling? | Why |
|---|---|---|
| k-NN, k-means, SVMs, PCA | Yes | They are built on distances or variances |
| Linear and logistic regression with L1/L2 | Yes | The penalty treats all weights alike |
| Anything trained by gradient descent, including neural networks | Yes | Unequal scales make the loss surface badly conditioned |
| Decision trees, random forests, gradient-boosted trees | No | Splits depend only on the order of values |

The usual transformations:

| Method | Formula | Result | Notes |
|---|---|---|---|
| Standardization (z-score) | $(x - \text{mean}) / \text{std}$ | Mean 0, standard deviation 1 | The default choice |
| Min-max | $(x - \min) / (\max - \min)$ | Range 0 to 1 | One outlier squashes everything else |
| Robust | $(x - \text{median}) / \text{IQR}$ | Centered on the median | Use when there are outliers |
| Log | $\log(1 + x)$ | Compresses long right tails | For counts, prices, incomes |

```python
import numpy as np


def test_scalers_and_outliers():
    x = np.array([1.0, 2.0, 3.0, 4.0, 100.0])                 # one outlier
    standard = (x - x.mean()) / x.std()
    minmax = (x - x.min()) / (x.max() - x.min())
    iqr = np.percentile(x, 75) - np.percentile(x, 25)
    robust = (x - np.median(x)) / iqr

    assert np.isclose(standard.mean(), 0) and np.isclose(standard.std(), 1)
    assert np.all(minmax[:4] < 0.04)                # the four ordinary values are crushed near 0
    assert np.allclose(robust[:4], [-1, -0.5, 0, 0.5])   # robust scaling keeps them spread out
```

**The rule that matters most:** compute the scaling statistics (mean, standard deviation, min, max) **on the training set only**, then apply the same numbers to validation and test data. Computing them on all the data is [leakage](#data-leakage).

## Encoding categorical features

Models need numbers. How you turn a category such as city or product type into numbers depends on what kind of category it is and how many values it takes.

| Encoding | What it does | Use when | Watch out for |
|---|---|---|---|
| One-hot | One 0/1 column per category | Few categories, no natural order | Many categories means many sparse columns |
| Ordinal | Map to integers 0, 1, 2, ... | The categories have a real order (small, medium, large) | Implies an order and spacing that may not exist |
| Target (mean) encoding | Replace each category with the average target for that category | Many categories | Leaks the target unless done out-of-fold |
| Hashing | Hash the category into one of a fixed number of buckets | Huge or open-ended vocabularies | Collisions merge unrelated categories |
| Learned embedding | A trainable vector per category | Neural networks, very many categories | Needs enough data per category |

**Why not just number the categories?** Encoding red, green, blue as 0, 1, 2 tells a linear model that blue is "twice green" and that green lies between red and blue. One-hot encoding avoids inventing that structure. Tree models are more tolerant of integer codes because they can split the range repeatedly, but they still work with an arbitrary ordering.

**The dummy variable trap.** With $k$ categories, $k$ one-hot columns always sum to 1, which makes them perfectly collinear with the intercept. For unregularized linear regression, drop one column (the dropped category becomes the baseline). With regularization or with trees it does not matter.

**Rare and unseen categories.** Decide in advance what happens to a category that appears at prediction time but not in training. A common approach groups rare categories into "other" and maps unseen ones there.

### Target encoding and why it leaks

Target encoding is powerful and dangerous. If a category appears only a few times, its "average target" is mostly the labels of those few rows, so the encoded feature contains each row's own label. The model learns to trust the feature, and the feature is useless on new data.

The demonstration below uses a category with 500 values and labels that are pure coin flips, so there is nothing real to learn. Naive target encoding still produces a feature that correlates strongly with the label.

```python
rng = np.random.default_rng(4)
n_rows, n_cats = 2000, 500
category = rng.integers(0, n_cats, n_rows)
label = rng.integers(0, 2, n_rows).astype(float)          # random: the category has no real signal


def category_means(cat, y, n_cats, fallback):
    sums = np.bincount(cat, weights=y, minlength=n_cats)
    counts = np.bincount(cat, minlength=n_cats)
    return np.where(counts > 0, sums / np.maximum(counts, 1), fallback)


# Naive: each row's encoding includes its own label.
naive = category_means(category, label, n_cats, 0.5)[category]
assert np.corrcoef(naive, label)[0, 1] > 0.4              # looks highly predictive. It is an illusion

# Out-of-fold: each row is encoded using only the labels of the other folds.
folds = np.array_split(rng.permutation(n_rows), 5)
out_of_fold = np.empty(n_rows)
for i, val in enumerate(folds):
    train = np.concatenate([f for j, f in enumerate(folds) if j != i])
    means = category_means(category[train], label[train], n_cats, label[train].mean())
    out_of_fold[val] = means[category[val]]
assert abs(np.corrcoef(out_of_fold, label)[0, 1]) < 0.1   # the truth: no signal
```

Safe target encoding computes the statistic out-of-fold, as above, and usually also shrinks each category's mean toward the global mean in proportion to how few rows it has.

## Missing values

First ask **why** the value is missing, because the answer determines what is safe:

- **Missing completely at random:** a sensor dropped a reading. Missingness carries no information.
- **Missing depending on other observed features:** older customers skip the email field more often.
- **Missing depending on the unobserved value itself:** people with high incomes decline to state their income. Here the fact that the value is missing is itself a signal.

The options:

| Approach | How | Notes |
|---|---|---|
| Drop rows | Remove examples with missing values | Wastes data, and biases the sample unless missingness is completely random |
| Drop the column | Remove a feature that is mostly missing | Reasonable above very high missing rates |
| Simple imputation | Fill with the mean, median or most frequent value | Fast. Shrinks the feature's variance |
| Missing indicator | Add a 0/1 column "was missing", plus an imputed value | Lets the model use missingness as a signal. Cheap and often effective |
| Model-based imputation | Predict the missing value from other features (k-NN, iterative regression) | More accurate, more complex, more ways to leak |
| Native handling | Some gradient-boosted tree libraries learn which way to send missing values at each split | Often the simplest good answer |

As with scaling, the imputation value (say the median) is **learned from the training set** and reused on validation and test data.

## Creating features

A model can only use relationships that its form can express. Feature creation is how you hand it the ones it cannot find alone. The most useful kinds:

- **Transformations** of one feature: logs of skewed quantities, square roots, clipping extreme values, binning a number into ranges.
- **Interactions** between features: products and ratios such as price per square meter, debt-to-income, clicks per impression. Linear models cannot discover these. Trees can approximate them, but an explicit ratio is easier for a tree too.
- **Polynomial features:** $x^2$, $x_1 x_2$, and so on, to let a linear model fit curves (see the polynomial fits in [Supervised learning](./supervised-learning#overfitting-and-underfitting)).
- **Date and time parts:** hour of day, day of week, days since an event, whether it is a holiday. Cyclical quantities are best encoded as a sine and cosine pair, so that 23:00 and 00:00 end up close together.
- **Aggregates over history or groups:** a user's purchase count in the last 30 days, the average price in a zip code. These are frequently the strongest features in production systems, and the most common source of temporal leakage.
- **Text:** counts or TF-IDF weights of words, or embeddings from a pretrained model. See [Text classification and word embeddings](../nlp/pre-transformer-nlp).

The best features come from understanding the problem. Ask what a human expert would look at, and compute that.

## Feature selection

More features are not always better. Irrelevant features add variance, slow training, and for distance-based models degrade every distance (the [curse of dimensionality](./svm-and-knn#the-curse-of-dimensionality)). Selection also makes models easier to explain. There are three families:

| Family | How it works | Examples | Tradeoff |
|---|---|---|---|
| Filter | Score each feature independently of any model and keep the best | Correlation with the target, mutual information, variance threshold | Fast. Misses features that are only useful together, and keeps redundant ones |
| Wrapper | Search over subsets, training a model for each candidate | Forward stepwise, backward elimination, recursive feature elimination | Accounts for interactions. Expensive, and can overfit the selection |
| Embedded | Selection happens during training | L1 regularization, tree feature importance | Efficient. Tied to one model family |

**Stepwise selection** in brief. Forward stepwise starts with no features and repeatedly adds the one that improves the validation score most. Backward elimination starts with all of them and repeatedly removes the least useful. Trying every subset would be ideal, but there are $2^d$ of them. Stepwise methods are greedy approximations, and the [lasso](./supervised-learning#l1-regularization-lasso) can be seen as a smoother, continuous version of the same idea: it shrinks coefficients gradually and lets some reach zero, where stepwise makes all-or-nothing choices.

Whichever method you use, selection is part of training and must only see training data. The next section shows what happens otherwise.

## Data leakage

**Data leakage** means the model was trained or evaluated using information that will not be available when it makes real predictions. The model's offline scores are inflated, sometimes spectacularly, and its real-world performance is much worse. Nothing crashes and no error is raised, which is what makes it dangerous.

### The main kinds

**Target leakage.** A feature is a consequence of the label, or is recorded after it. Predicting whether a patient has pneumonia using a feature "was prescribed antibiotics". Predicting customer churn using "reason for cancellation". The test to apply to every feature: **at the moment the prediction has to be made, would this value already be known?**

**Train-test contamination through preprocessing.** Any step that learns from data (scaling, imputation, feature selection, target encoding, PCA, oversampling) was fitted on rows that are later used for evaluation. The evaluation rows have influenced the model.

**Temporal leakage.** A random split on time-ordered data lets the model train on the future and be tested on the past. Features computed over a window that extends beyond the prediction time do the same.

**Group leakage and duplicates.** Several rows from the same patient, user or document land on both sides of the split. The model recognizes the individual instead of learning the pattern. Exact or near duplicates across the split are the extreme case.

### A demonstration: selecting features before cross-validation

This is a classic. The dataset has 100 rows and 5,000 features, and **everything is random noise**, including the labels. No model can do better than 50% on new data.

The wrong procedure picks the 20 features most correlated with the label using all the rows, and then cross-validates a classifier on those 20. The right procedure repeats the selection inside each fold, using that fold's training rows only.

```python
def nearest_centroid_accuracy(X_train, y_train, X_val, y_val):
    c0, c1 = X_train[y_train == 0].mean(axis=0), X_train[y_train == 1].mean(axis=0)
    pred = (((X_val - c1) ** 2).sum(axis=1) < ((X_val - c0) ** 2).sum(axis=1)).astype(int)
    return float(np.mean(pred == y_val))


def top_correlated(X, y, m):
    Xc, yc = X - X.mean(axis=0), y - y.mean()
    corr = np.abs(Xc.T @ yc) / (np.sqrt((Xc ** 2).sum(axis=0)) * np.sqrt((yc ** 2).sum()))
    return np.argsort(-corr)[:m]


def cv_accuracy(X, y, m, select_inside_folds, k=5, seed=0):
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(len(y)), k)
    chosen_once = top_correlated(X, y, m)                     # uses every row, including validation rows
    scores = []
    for i in range(k):
        val = folds[i]
        train = np.concatenate([folds[j] for j in range(k) if j != i])
        keep = top_correlated(X[train], y[train], m) if select_inside_folds else chosen_once
        scores.append(nearest_centroid_accuracy(X[train][:, keep], y[train], X[val][:, keep], y[val]))
    return float(np.mean(scores))


rng = np.random.default_rng(0)
X_noise = rng.normal(size=(100, 5000))
y_noise = rng.integers(0, 2, 100)

leaky = cv_accuracy(X_noise, y_noise, 20, select_inside_folds=False)     # 0.90
honest = cv_accuracy(X_noise, y_noise, 20, select_inside_folds=True)     # 0.53
assert leaky > 0.8
assert abs(honest - 0.5) < 0.15
```

Ninety percent cross-validated accuracy on pure noise. Among 5,000 random features, some will correlate with any 100 labels by chance. Choosing them with all the rows means they were chosen partly *because* they match the validation labels. Inside the folds, the chance correlations found on the training rows do not carry over to the held-out rows, and the estimate drops to what it should be.

### Preventing leakage

- **Split first.** Before any exploration that could influence modeling, set the test set aside.
- **Fit every preprocessing step on training data only.** In cross-validation, that means inside each fold. A pipeline object that bundles preprocessing with the model makes this automatic.
- **Split the way the model will be used.** By time for forecasting. By group when rows share an entity. Remove duplicates before splitting.
- **Audit features for availability.** For each one, write down when its value becomes known relative to the prediction time.
- **Compute historical features as of the prediction time,** using only events before it (a point-in-time join).

Time-ordered data has its own leaks; see [leakage specific to time series](./time-series#leakage-specific-to-time-series).

### Warning signs

- Performance that is too good for the problem.
- One feature with overwhelming importance. Find out what it is.
- A large gap between offline validation and production results.
- A model that gets worse when you fix the split.

## Dimensionality reduction with PCA

### Why reduce dimensions

Datasets often have many features that are partly redundant: height in inches and in centimeters, a dozen survey questions that all measure the same attitude, neighboring pixels. **Dimensionality reduction** replaces the $d$ original features with $k < d$ new ones that keep most of the information. Reasons to do it:

- **Visualization:** humans can look at 2 or 3 dimensions.
- **Noise reduction:** directions with little variance are often mostly noise.
- **Speed and memory.**
- **Fighting the curse of dimensionality** for distance-based methods.
- **Removing collinearity** before regression.

Feature selection keeps a subset of the original columns. PCA builds **new** features, each a weighted combination of all the originals.

### The idea

Picture a cloud of points in 3D that is shaped like a flat pancake. Although each point has three coordinates, two numbers nearly suffice: its position within the plane of the pancake. PCA finds that plane.

More precisely, PCA finds a new set of perpendicular axes for the data, ordered by how much the data varies along each:

- The **first principal component** is the direction along which the data varies the most.
- The second is the direction of greatest remaining variance that is perpendicular to the first.
- And so on.

Keeping the first $k$ components keeps as much variance as any $k$-dimensional linear projection can.

<figure>
<svg viewBox="0 0 400 250" width="400" role="img" aria-label="An elongated cloud of points with a long arrow along its length labelled PC1 and a short perpendicular arrow labelled PC2">
  <defs><marker id="pcaArr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1">
    <path d="M40 220 L380 220 M40 220 L40 20"/>
    <ellipse cx="210" cy="120" rx="140" ry="34" transform="rotate(-30 210 120)" stroke-dasharray="4 4"/>
    <path d="M210 120 L322 55" stroke-width="2.5" marker-end="url(#pcaArr)"/>
    <path d="M210 120 L190 85" stroke-width="2.5" marker-end="url(#pcaArr)"/>
  </g>
  <g fill="currentColor">
    <circle cx="110" cy="178" r="3"/><circle cx="130" cy="160" r="3"/><circle cx="142" cy="172" r="3"/><circle cx="155" cy="140" r="3"/>
    <circle cx="170" cy="150" r="3"/><circle cx="182" cy="128" r="3"/><circle cx="196" cy="142" r="3"/><circle cx="205" cy="110" r="3"/>
    <circle cx="222" cy="124" r="3"/><circle cx="232" cy="98" r="3"/><circle cx="246" cy="112" r="3"/><circle cx="258" cy="84" r="3"/>
    <circle cx="272" cy="96" r="3"/><circle cx="286" cy="70" r="3"/><circle cx="300" cy="80" r="3"/><circle cx="316" cy="62" r="3"/>
    <circle cx="165" cy="126" r="3"/><circle cx="240" cy="128" r="3"/><circle cx="215" cy="92" r="3"/><circle cx="125" cy="182" r="3"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13">
    <text x="328" y="50">PC1</text>
    <text x="170" y="78">PC2</text>
    <text x="210" y="240" text-anchor="middle" font-size="12">feature 1</text>
    <text x="22" y="120" text-anchor="middle" font-size="12" transform="rotate(-90 22 120)">feature 2</text>
  </g>
</svg>
<figcaption>PCA rotates the axes to line up with the data. Most of the spread is along PC1, so describing each point by its PC1 coordinate alone loses little.</figcaption>
</figure>

### The math

Center the data by subtracting each feature's mean, giving a matrix $X$ with $n$ rows. The **covariance matrix** summarizes how the features vary together:

$$
C = \frac{1}{n - 1} X^\top X
$$

Project every point onto a unit vector $w$. The projections are $Xw$, and their variance is

$$
\operatorname{Var}(Xw) = \frac{1}{n-1}\,(Xw)^\top (Xw) = w^\top C\, w
$$

The first principal component is the unit vector that makes this as large as possible:

$$
w_1 = \arg\max_{\lVert w \rVert = 1} \ w^\top C\, w
$$

The constraint is needed because otherwise you could increase the variance just by making $w$ longer. Solve it with a Lagrange multiplier: maximize $w^\top C w - \lambda (w^\top w - 1)$. Setting the gradient to zero gives

$$
C w = \lambda w
$$

That is the definition of an **eigenvector** of $C$. And the variance it achieves is $w^\top C w = \lambda\, w^\top w = \lambda$, its **eigenvalue**. So:

- The principal components are the eigenvectors of the covariance matrix.
- The variance along each one is its eigenvalue.
- The first principal component is the eigenvector with the largest eigenvalue, and the rest follow in decreasing order. Because $C$ is symmetric, its eigenvectors are perpendicular to each other.

The **explained variance ratio** of component $j$ is $\lambda_j / \sum_i \lambda_i$: the share of the total variance it captures.

**Two views, one answer.** The directions that maximize the variance of the projections are the same directions that minimize the squared distance between each point and its projection (the reconstruction error). For centered data, each point's squared length is fixed, and by the Pythagorean theorem it equals the squared length of its projection plus the squared distance to the projection. Making one as large as possible makes the other as small as possible.

**In practice, use the SVD.** Decompose the centered data as $X = U S V^\top$. Then $X^\top X = V S^2 V^\top$, so the columns of $V$ are the principal components and the eigenvalues are $\lambda_j = s_j^2 / (n - 1)$. Computing the SVD of $X$ directly is more numerically stable than forming $X^\top X$ first.

### The algorithm

1. Center the data (and standardize it if features are in different units).
2. Compute the SVD of the centered data, or the eigendecomposition of its covariance matrix.
3. Keep the top $k$ directions as the rows of a matrix $W$.
4. Project: $Z = X W^\top$ gives each point's $k$ new coordinates.
5. To map back: $\hat{X} = Z W + \text{mean}$.

```python
def pca(X, k):
    """Returns the feature means, the top k components (as rows) and all component variances."""
    mean = X.mean(axis=0)
    U, S, Vt = np.linalg.svd(X - mean, full_matrices=False)
    variances = S ** 2 / (len(X) - 1)
    return mean, Vt[:k], variances


# An elongated 2D cloud: standard deviation 3 along one axis and 0.5 along the other, rotated by 30 degrees.
rng = np.random.default_rng(1)
angle = np.pi / 6
rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
X_cloud = (rng.normal(size=(500, 2)) * [3.0, 0.5]) @ rotation.T + [10.0, 5.0]

mean, components, variances = pca(X_cloud, 2)

# PC1 recovers the 30-degree direction (up to sign), and the variances are near 3^2 = 9 and 0.5^2 = 0.25.
assert np.allclose(np.abs(components[0]), [np.cos(angle), np.sin(angle)], atol=0.02)
assert abs(variances[0] - 9) < 1 and abs(variances[1] - 0.25) < 0.05
assert variances[0] / variances.sum() > 0.97               # PC1 alone explains 97% of the variance
assert np.isclose(components[0] @ components[1], 0)        # components are perpendicular

# The eigendecomposition of the covariance matrix gives the same variances.
eigenvalues = np.linalg.eigvalsh(np.cov(X_cloud, rowvar=False))
assert np.allclose(sorted(eigenvalues, reverse=True), variances)
```

Compress to one dimension and reconstruct. The variance kept is the first eigenvalue, and the error is exactly the eigenvalue that was thrown away:

```python
Z = (X_cloud - mean) @ components[:1].T                    # 500 x 1: each point's coordinate along PC1
X_back = mean + Z @ components[:1]                         # back in 2D, on the PC1 line

reconstruction_error = np.sum((X_cloud - X_back) ** 2) / (len(X_cloud) - 1)
assert np.isclose(Z.var(ddof=1), variances[0])             # variance kept
assert np.isclose(reconstruction_error, variances[1])      # variance lost = the discarded eigenvalue
```

A more realistic case: ten observed features that are really driven by two hidden factors plus a little noise. PCA finds that two components carry almost everything.

```python
rng = np.random.default_rng(2)
hidden = rng.normal(size=(300, 2))
mixing = rng.normal(size=(2, 10))
X_ten = hidden @ mixing + 0.1 * rng.normal(size=(300, 10))

_, _, var_ten = pca(X_ten, 2)
cumulative = np.cumsum(var_ten) / var_ten.sum()
assert cumulative[1] > 0.99            # two components explain over 99% of the variance
assert cumulative[0] < 0.9             # one is not enough
```

### Choosing the number of components

- **Cumulative explained variance.** Keep enough components to reach a target such as 90% or 95%.
- **Scree plot.** Plot the eigenvalues in order and look for the elbow where they level off.
- **Downstream performance.** If PCA feeds a supervised model, treat $k$ as a hyperparameter and choose it by cross-validation.
- **Two or three** if the goal is a picture.

### Things to get right

**Center, and usually standardize.** PCA finds directions of large variance, and variance depends on units. Measure one feature in millimeters instead of meters and its variance grows by a factor of a million, so it becomes the first principal component regardless of whether it matters.

```python
rng = np.random.default_rng(3)
a = rng.normal(size=300)
b = 0.8 * a + 0.6 * rng.normal(size=300)                   # correlated with a, same variance
X_units = np.column_stack([a, 1000 * b])                   # second feature in much smaller units

_, raw_pc, _ = pca(X_units, 1)
assert abs(raw_pc[0, 1]) > 0.999                           # PC1 is just "the feature with big numbers"

X_standardized = (X_units - X_units.mean(axis=0)) / X_units.std(axis=0)
_, std_pc, _ = pca(X_standardized, 1)
assert np.allclose(np.abs(std_pc[0]), [0.7071, 0.7071], atol=1e-3)   # now an equal blend of both
```

PCA on standardized data is PCA on the correlation matrix. Use it whenever features have different units.

**Fit on training data only.** The means and components are learned parameters. Fitting them on all the data is leakage.

**High variance is not the same as useful.** PCA never looks at the labels. The direction that best separates two classes can be a low-variance direction that PCA discards. If the goal is prediction, validate that the reduced features actually help.

**It is linear.** PCA finds flat subspaces. Data lying on a curved surface (a spiral, a sphere) is not captured well. Kernel PCA and autoencoders are nonlinear generalizations.

**Components are hard to interpret.** Each one mixes all the original features, with weights that can be positive or negative.

### PCA and regression

PCA connects directly to the linear models of earlier chapters, and the connection explains what ridge regression is doing.

**Principal components regression (PCR)** runs least squares on the top $k$ principal components instead of the original features. This removes the low-variance directions, which are exactly the directions that make coefficients unstable when features are [collinear](./linear-models#reading-coefficients-and-three-ways-to-be-fooled).

**Ridge regression does a soft version of the same thing.** Using the SVD $X = U S V^\top$, the ridge solution can be written as

$$
w_{\text{ridge}} = \sum_{j} \frac{s_j}{s_j^2 + \lambda}\,(u_j^\top y)\, v_j
$$

Setting $\lambda = 0$ gives least squares, with factor $1/s_j$. So relative to least squares, ridge multiplies the contribution of each principal direction by $s_j^2 / (s_j^2 + \lambda)$. Directions with large variance ($s_j^2$ much bigger than $\lambda$) are almost untouched. Directions with small variance are shrunk heavily. PCR makes the same decision as a hard cutoff: keep or drop.

Below, two features are near-copies of each other, so the data has one direction of very small variance.

```python
rng = np.random.default_rng(3)
base = rng.normal(size=(100, 3))
X_col = np.column_stack([base[:, 0], base[:, 0] + 0.05 * rng.normal(size=100), base[:, 1], base[:, 2]])
X_col = X_col - X_col.mean(axis=0)
y_col = X_col[:, 0] + X_col[:, 1] + 0.5 * X_col[:, 2] + rng.normal(0, 0.5, 100)   # true weights 1, 1, 0.5, 0
y_col = y_col - y_col.mean()

U, S, Vt = np.linalg.svd(X_col, full_matrices=False)
lam = 5.0

w_ols = np.linalg.lstsq(X_col, y_col, rcond=None)[0]
w_ridge = np.linalg.solve(X_col.T @ X_col + lam * np.eye(4), X_col.T @ y_col)
w_ridge_svd = Vt.T @ (S / (S ** 2 + lam) * (U.T @ y_col))
w_pcr = Vt[:3].T @ ((U[:, :3].T @ y_col) / S[:3])           # drop the smallest direction entirely

assert np.allclose(w_ridge, w_ridge_svd)                    # the SVD formula is ridge

shrink = S ** 2 / (S ** 2 + lam)
assert np.all(shrink[:3] > 0.94) and shrink[3] < 0.03       # only the tiny-variance direction is suppressed

assert abs(w_ols[0] - 1) > 1.5                              # least squares: about 2.9 and -1.0 for true weights 1 and 1
assert np.allclose(w_ridge[:2], [1, 1], atol=0.1)           # ridge: about 1.0 and 0.9
assert np.allclose(w_pcr[:2], [1, 1], atol=0.1)             # PCR: about 1.0 and 1.0
```

Least squares splits the two near-identical features wildly (2.9 and −1.0, which sum to about the right total). Ridge and PCR both recover weights near the true 1 and 1, because both refuse to trust the one direction, the *difference* between the twin features, along which the data barely varies.

### Other methods, briefly

| Method | Idea | Typical use |
|---|---|---|
| t-SNE | Places points in 2D so that near neighbors stay near | Visualization only. Distances between clusters and cluster sizes in the plot are not meaningful |
| UMAP | Similar goal, faster, keeps somewhat more global structure | Visualization, sometimes preprocessing |
| LDA (linear discriminant analysis) | Supervised: finds directions that best separate known classes | Reduction before classification |
| Autoencoders | A neural network trained to compress and reconstruct its input | Nonlinear reduction. With linear layers and squared error it recovers the PCA subspace |
| Random projection | Multiply by a random matrix | Very fast, approximately preserves distances |

## Common traps

- **Fitting scalers, imputers, encoders, selectors or PCA on the full dataset** before splitting. Fit on training data, apply to the rest.
- **Using a feature that is not available at prediction time.** It is the most common cause of models that fail on deployment.
- **Random splits on temporal or grouped data.**
- **Integer-coding unordered categories** for linear or distance-based models.
- **Running PCA without standardizing** features that have different units.
- **Assuming the top principal components are the most predictive.** PCA ignores the target.
- **Believing PCA "selects features".** It creates new features that are mixtures of all the originals. Every original feature still has to be collected.
- **Reading meaning into distances in a t-SNE plot.**
- **Imputing with the mean and forgetting the indicator.** If missingness is informative, you have erased the signal.
- **Adding features without limit.** Each one adds variance, maintenance cost and another opportunity to leak.

## Explain it simply

**Feature engineering** is preparing ingredients before cooking. A recipe can be excellent, but if you throw in unpeeled onions and whole spices still in the jar, dinner is bad. Scaling is putting everything in the same units so that "2 cups" and "500 milligrams" can be compared. Encoding is turning words on a label into something the recipe can measure. A good cook with well-prepared ingredients and a simple recipe usually beats a fancy recipe with poor preparation.

**Data leakage** is studying for an exam with a copy of the exam. Your practice scores are wonderful, and they tell you nothing about what you know. It can be subtle. Perhaps nobody handed you the exam, but your study guide was written by someone who had seen it, so the guide emphasizes exactly the questions that will come up. Selecting features or computing averages using the test rows is that study guide. The fix is strict: lock the exam away first, and make sure nothing you use to prepare has touched it.

**PCA** is finding the best camera angle. A flat object like a dinner plate is three-dimensional, but a photo taken from directly above shows nearly everything about it, and a photo taken edge-on shows only a line. PCA looks for the angle from which the data appears most spread out, because that is the view that hides the least. Keeping the first two principal components is keeping the single most informative photograph of the data.

## Practice questions

1. Which models need feature scaling and which do not? Why?
2. When would you use one-hot encoding, and when would it be a poor choice?
3. What is target encoding, and how does it cause leakage?
4. Give three ways to handle missing values and a situation in which each is appropriate.
5. Define data leakage and give two distinct examples.
6. You standardize your dataset, run PCA, and then cross-validate a classifier. Your CV score is much higher than your test score. What went wrong?
7. Explain what the first principal component is, both in words and in terms of the covariance matrix.
8. Why must data be centered, and usually standardized, before PCA?
9. How do you choose the number of principal components?
10. How are ridge regression and principal components regression related?
11. PCA reduced your 100 features to 10 components that explain 95% of the variance, but your classifier got worse. How is that possible?

::: details Answers
1. Scaling is needed for distance-based models (k-NN, k-means, SVMs), for PCA, for regularized linear models and for anything trained by gradient descent, because feature magnitude affects distances, penalties and the conditioning of the optimization. Tree-based models do not need it, since splits depend only on the ordering of values.
2. Use it for unordered categories with a modest number of values. It is a poor choice when there are thousands of categories, because it creates a huge sparse matrix with little data per column. Then use target encoding, hashing or embeddings.
3. Replacing each category with the mean of the target for that category. If the mean is computed using the same rows that are then used for training or evaluation, each row's feature contains its own label, especially for rare categories. Compute it out-of-fold and shrink toward the global mean.
4. Drop rows when very few are affected and values are missing completely at random. Impute with the median plus a missing indicator when the fact of being missing may carry signal. Use model-based imputation when other features predict the missing one well. Use a tree library's native handling when available.
5. Using information during training or evaluation that would not be available at prediction time. Examples: a feature recorded after the outcome (target leakage), fitting a scaler or selecting features on the full dataset before cross-validation, a random split on time series, the same patient appearing in both train and test.
6. The standardization and PCA were fitted on all the data, including the validation folds, so the folds leaked into preprocessing. Put the scaler and PCA inside the cross-validation loop, fitted on each fold's training part only. Also check that the split respects time and groups.
7. It is the direction in feature space along which the centered data has the greatest variance. It is the eigenvector of the covariance matrix with the largest eigenvalue, and that eigenvalue is the variance along it.
8. PCA measures variance around the mean, so without centering the first component just points toward the mean. Variance depends on units, so without standardizing, features with large numeric ranges dominate the components regardless of their importance.
9. By a cumulative explained variance target such as 95%, by the elbow in a scree plot, by cross-validating downstream performance when PCA feeds a model, or 2 to 3 for visualization.
10. Both reduce the influence of low-variance principal directions of the features. PCR drops those directions entirely and runs least squares on the rest. Ridge keeps all of them but shrinks each by $s_j^2/(s_j^2 + \lambda)$, which is near 1 for high-variance directions and near 0 for low-variance ones.
11. PCA is unsupervised. It keeps directions of high variance, and the information that separates the classes may lie in a low-variance direction that was among the 5% discarded.
:::

## Further reading

- [An Introduction to Statistical Learning](https://www.statlearning.com/), free PDF. Section 6.3 covers principal components regression, and Chapter 12 covers PCA.
- [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/), free PDF. Section 3.4 explains ridge regression through the SVD, Sections 3.3 and 3.5 cover subset selection and PCR, and Section 7.10.2 gives "the wrong and right way to do cross-validation", the basis for the leakage demonstration here.
- Kaufman, Rosset and Perlich, [Leakage in Data Mining: Formulation, Detection, and Avoidance](https://doi.org/10.1145/2020408.2020496) (2011).
- Shlens, [A Tutorial on Principal Component Analysis](https://arxiv.org/abs/1404.1100) (2014), a clear derivation through both eigenvectors and the SVD.
- [scikit-learn user guide: Preprocessing data](https://scikit-learn.org/stable/modules/preprocessing.html), [Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html) (on leakage and pipelines) and [Decomposing signals in components](https://scikit-learn.org/stable/modules/decomposition.html).
- Wattenberg, Viégas and Johnson, [How to Use t-SNE Effectively](https://distill.pub/2016/misread-tsne/) (Distill, 2016), on what t-SNE plots do and do not show.
- [Google: Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml) (Martin Zinkevich), practical advice on features and pipelines.
