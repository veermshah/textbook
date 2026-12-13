---
title: "ML concept review: questions and answers"
description: "A self-test across classical machine learning: one map of all the models, then questions with hidden answers on generalization, metrics, models and data."
seoTitle: "Machine learning concept questions with answers"
---

# ML concept review: questions and answers

This chapter is a self-test for classical machine learning: a one-page map of the main models followed by conceptual questions with hidden answers on generalization, metrics, models and data.

## Where this fits

This chapter closes the machine learning chapters. It adds no new material. Its job is to check whether the ideas from the previous seven chapters have become things you can explain without notes, and to show how they connect to each other.

Understanding has a simple test: can you explain the idea out loud, in plain words, to someone who has not seen it, and then answer their "but why?" If you can only recognize the right answer when you read it, you do not own it yet.

How to use the chapter:

1. Read the map in the next section. It is the whole subject on one page.
2. For each question, answer **out loud or on paper before opening the answer**. Reading an answer and nodding feels like knowing and is not.
3. When an answer surprises you, follow the link back to the chapter and reread that section, then try the question again another day.
4. Come back in a week. The questions you find easy can be skipped. The ones you miss are your study list.

These are also the questions that come up in machine learning interviews, because they are the questions that separate memorized vocabulary from understanding. Prepare for the understanding and the interview takes care of itself.

## One map of the whole subject

Every supervised method in these chapters answers the same three design questions differently:

1. **What shape of function is allowed?** (the hypothesis class)
2. **What counts as a good fit?** (the loss)
3. **What keeps it from memorizing?** (the regularizer)

| Model | Shape of function | Loss | Main complexity control |
|---|---|---|---|
| [Linear regression](./linear-models#linear-regression) | Weighted sum | Squared error | L1/L2 penalty |
| [Logistic regression](./linear-models#logistic-regression) | Weighted sum through a sigmoid | Log loss | L1/L2 penalty |
| [SVM](./svm-and-knn#support-vector-machines) | Weighted sum, or kernel expansion | Hinge | $C$, kernel width |
| [k-NN](./svm-and-knn#k-nearest-neighbors) | Average of nearby training points | None (no training) | $k$ |
| [Naive Bayes](./svm-and-knn#naive-bayes) | Per-class feature distributions | Likelihood, by counting | Smoothing |
| [Decision tree](./trees-and-ensembles#decision-trees) | Nested yes/no rules | Impurity, greedily | Depth, leaf size |
| [Random forest](./trees-and-ensembles#random-forests) | Average of many deep trees | Impurity per tree | Averaging, feature subsampling |
| [Gradient boosting](./trees-and-ensembles#gradient-boosting) | Sum of many shallow trees | Any differentiable loss | Learning rate, number of trees, depth |

And how they behave in practice:

| Model | Needs scaling | Handles nonlinearity | Interpretable | Training cost |
|---|---|---|---|---|
| Linear / logistic regression | Yes | Only with engineered features | Yes | Low |
| SVM with a kernel | Yes | Yes | No | High for large $n$ |
| k-NN | Yes | Yes | By example | None (prediction is costly) |
| Naive Bayes | No | Limited | Somewhat | Very low |
| Decision tree | No | Yes | Yes, when small | Low |
| Random forest | No | Yes | Partly | Moderate, parallel |
| Gradient boosting | No | Yes | Partly | Moderate to high |

The story that links them:

- **Linear models** assume a global formula. Low variance, high bias when the world is not linear.
- **k-NN** assumes nothing global, only that nearby points are alike. Low bias, high variance, and it breaks in high dimensions.
- **Trees** learn the interactions and thresholds that linear models need to be given, at the price of instability.
- **Forests** fix a tree's instability by averaging. **Boosting** fixes a shallow tree's crudeness by adding corrections.
- **SVMs** keep the linear form but choose the boundary by margin, and kernels let that linear method draw curves.
- **Naive Bayes** models how each class generates data, which works with very little data and very many features.

Underneath all of them sits one tradeoff, [bias against variance](./supervised-learning#the-bias-variance-decomposition), and one rule: [judge on data the model has not seen](./evaluation-metrics).

## Learning and generalization

Chapter: [Supervised learning, bias-variance and regularization](./supervised-learning).

1. What is overfitting? How would you detect it and what would you do about it?
2. Explain the bias-variance tradeoff to someone who has never heard of it.
3. Why do we need separate training, validation and test sets?
4. What is regularization, and why does making weights small reduce overfitting?
5. Explain the difference between L1 and L2 regularization, and why L1 produces zeros.
6. Will collecting more data fix a model with high bias? With high variance?
7. What is the difference between a parameter and a hyperparameter?
8. What is the difference between a parametric and a nonparametric model?

::: details Answers
1. Overfitting is fitting the noise of the training sample in addition to the real pattern. You detect it as a large gap: low training error, much higher validation error. Remedies: more data, a simpler model, regularization, early stopping, ensembling, or removing noisy features.
2. A model can be wrong in two ways. It can be too rigid to capture the pattern, so it is wrong in the same way no matter what data it sees (bias). Or it can be so flexible that it latches onto the accidents of the particular sample, so a different sample would give a very different model (variance). Making a model more flexible lowers the first error and raises the second. The best model balances them. Formally, expected squared error is bias squared plus variance plus irreducible noise.
3. Training data fits the parameters. Validation data chooses between models and hyperparameters, which means the chosen model is tuned to it and its score there is optimistic. The test set is used once at the end to get an estimate that no decision has been tuned to.
4. Regularization is any modification to training that reduces variance, usually by penalizing complexity. Large weights let the output change sharply with small input changes, which is what fitting noise requires. Penalizing weight size forces smoother functions that cannot chase individual noisy points.
5. L2 penalizes the sum of squared weights and shrinks all weights smoothly toward zero without reaching it. L1 penalizes the sum of absolute values and sets some weights exactly to zero, so it also selects features. The L1 penalty pushes each weight toward zero with a constant force regardless of its size, so a weight with little benefit goes all the way to zero. The L2 force is proportional to the weight and fades as the weight shrinks. Geometrically, the L1 constraint region is a diamond with corners on the axes, and the optimum tends to sit on a corner.
6. High bias: no. The model cannot represent the pattern, and the training and validation errors have already converged. High variance: yes. Variance falls as the sample grows.
7. Parameters are learned by the training algorithm from the data (weights, split thresholds). Hyperparameters are chosen before training and control it (regularization strength, tree depth, $k$, learning rate). They are tuned on validation data.
8. A parametric model has a fixed number of parameters whatever the data size (linear regression, logistic regression, naive Bayes). A nonparametric model's complexity grows with the data (k-NN stores every point, a tree can keep splitting, a kernel SVM keeps support vectors). Nonparametric does not mean "no parameters".
:::

## Evaluation

Chapter: [Evaluation metrics](./evaluation-metrics).

1. Why can accuracy be misleading, and what would you report in its place?
2. Explain precision and recall with an example where each is the one that matters.
3. What does ROC-AUC measure? When does it mislead?
4. Why is F1 a harmonic mean?
5. What is log loss, and why does it punish confident mistakes so heavily?
6. When would you choose MAE over RMSE?
7. What is k-fold cross-validation, and what must go inside the loop?
8. How should you split data that is ordered in time?
9. Your offline metric improved but the business metric did not. What could explain that?

::: details Answers
1. With imbalanced classes, predicting the majority class always gets high accuracy and finds none of the cases you care about. Report precision, recall, F1 and the precision-recall curve, and always compare against the majority-class baseline.
2. Precision: of the items flagged, how many are truly positive. Recall: of the true positives, how many were flagged. A spam filter needs precision, because sending real mail to spam is costly. Cancer screening needs recall, because a missed case is far worse than a false alarm that a follow-up test will clear.
3. The probability that a randomly chosen positive is scored above a randomly chosen negative. It measures ranking quality across all thresholds. It misleads when positives are rare: the false positive rate is diluted by the huge number of negatives, so the curve looks good while precision is poor. It also says nothing about calibration or about performance at the threshold you will use.
4. The harmonic mean is dominated by the smaller value, so F1 is high only when both precision and recall are high. An arithmetic mean would give 0.5 to a classifier that flags everything.
5. The average of minus the log of the probability assigned to the true outcome. As that probability approaches 0 the log goes to minus infinity, so one confident wrong prediction costs more than many mildly wrong ones. That is the right behavior for a score of probabilities: claiming certainty and being wrong should be expensive.
6. When errors cost in proportion to their size and you do not want a few outliers to dominate. RMSE squares errors, so it is the choice when large errors are disproportionately harmful.
7. Split the data into $k$ folds, train on $k-1$ and validate on the remaining one, rotate, and average. Every step that learns from data belongs inside the loop and is fitted on the training folds only: scaling, imputation, encoding, feature selection, PCA, resampling.
8. Train on the past and validate on the future, with expanding or rolling windows. Never shuffle. Features must also be computed using only information available before the prediction time.
9. The offline metric may be a poor proxy for the business goal. The offline data may not match live traffic (distribution shift, or selection effects in logged data). There may be leakage inflating the offline score. The threshold or calibration may be wrong for production. Or the model changed user behavior in ways the offline data cannot show.
:::

## Linear models

Chapter: [Linear and logistic regression](./linear-models).

1. Derive the least squares solution. What does it mean geometrically?
2. Why does assuming Gaussian noise lead to squared error?
3. What are the assumptions of linear regression, and which ones matter for prediction?
4. Derive the gradient of the logistic loss. Why is the result so simple?
5. Why is logistic regression a linear classifier when the sigmoid is nonlinear?
6. Why not train a classifier with squared error?
7. How do you interpret a logistic regression coefficient?
8. What does multicollinearity do to a regression, and how would you deal with it?
9. Why is a regression coefficient not a causal effect?

::: details Answers
1. Minimize $\lVert y - Xw \rVert^2$. The gradient is $-2X^\top(y - Xw)$, and setting it to zero gives $X^\top X w = X^\top y$. The predictions $Xw$ are the orthogonal projection of $y$ onto the space spanned by the feature columns, so the residual is perpendicular to every feature.
2. If $y$ is the linear prediction plus Gaussian noise, the log-likelihood of the data is a constant minus the sum of squared residuals divided by $2\sigma^2$. Maximizing likelihood is then the same as minimizing squared error.
3. The mean of $y$ is linear in the features, errors are independent, errors have constant variance, no feature is an exact combination of others, and for exact small-sample inference the errors are Gaussian. For prediction, linearity is the important one. The others mainly affect whether standard errors and tests can be trusted.
4. With $p = \sigma(w^\top x)$, the derivative of the loss with respect to $p$ is $(p - y)/(p(1-p))$ and the derivative of the sigmoid is $p(1-p)$. They cancel, leaving $(p - y)x$. The simplicity comes from pairing the sigmoid with the loss that maximum likelihood gives for it. The same "prediction minus target" form appears for linear regression and for softmax.
5. The predicted class changes where $p = 0.5$, which is where $w^\top x = 0$. That set is a hyperplane. The sigmoid only converts distance from the hyperplane into confidence.
6. Through a sigmoid, the squared-error gradient carries an extra factor $p(1-p)$, which is nearly zero when the model is confidently wrong, so learning stalls exactly when it is most needed. The loss is also not convex in the weights. Log loss has neither problem.
7. A one-unit increase in the feature adds the coefficient to the log-odds, so it multiplies the odds by $e^{w}$, holding other features fixed. The effect on the probability depends on the starting probability.
8. When features are highly correlated the data cannot determine how to divide credit among them. Individual coefficients have large variance and may have surprising signs, while their combined effect and the predictions remain stable. Options: drop or combine features, use ridge regression or PCA, or collect data that breaks the correlation.
9. A coefficient describes association given the other features in the model. If some variable that affects both the feature and the outcome is missing, the feature's coefficient absorbs part of that variable's effect (omitted variable bias). A causal reading requires either a randomized experiment or a credible argument that all such confounders are controlled.
:::

## Trees and ensembles

Chapter: [Decision trees and ensembles](./trees-and-ensembles).

1. How does a decision tree decide where to split?
2. Why is a single deep tree a high-variance model?
3. How does bagging reduce variance, and what limits it?
4. What does a random forest add to bagging, and why does it help?
5. Explain boosting. How is it different from bagging?
6. Why is gradient boosting called "gradient" boosting?
7. Can a random forest overfit by having too many trees? Can gradient boosting?
8. When would you choose a linear model over gradient-boosted trees?

::: details Answers
1. It tries every feature and threshold and picks the split that most reduces impurity: the parent's impurity minus the size-weighted impurity of the children. Impurity is Gini or entropy for classification and variance for regression. The search is greedy.
2. It keeps splitting until it has memorized the training set, including noise, and a small change in the data can alter an early split and therefore the entire subtree beneath it.
3. It trains many trees on bootstrap samples and averages them. Averaging leaves bias alone and reduces variance. The limit is correlation: the variance of the average is $\rho\sigma^2 + (1-\rho)\sigma^2/B$, and more trees shrink only the second term.
4. At each split it considers only a random subset of features. This makes the trees less similar, lowering the correlation $\rho$ and with it the floor on the ensemble's variance, at a small cost in each tree's individual accuracy.
5. Boosting builds weak models one after another, each fitted to the errors of the ensemble so far, and sums them. Bagging trains strong models independently and averages them to reduce variance. Boosting trains weak models dependently to reduce bias.
6. Each new tree is fitted to the negative gradient of the loss with respect to the current predictions. Adding it is a step of gradient descent taken in the space of functions. For squared error the negative gradient is the residual.
7. More trees in a random forest do not cause overfitting. The error levels off. The individual trees can still be too complex for a small noisy dataset. Gradient boosting does overfit with too many rounds, so the number of trees is chosen by early stopping.
8. When the relationship is close to linear and additive, when there is little data, when features are very high-dimensional and sparse (text), when you must extrapolate beyond the training range, when you need coefficients you can explain or audit, or when prediction must be extremely fast and small.
:::

## SVMs, k-NN and naive Bayes

Chapter: [SVMs and k-nearest neighbors](./svm-and-knn).

1. What is an SVM trying to maximize, and what are support vectors?
2. What is the kernel trick, and why is it possible?
3. Compare the hinge loss with the logistic loss.
4. How does $k$ affect a k-NN model?
5. What is the curse of dimensionality?
6. Why is naive Bayes "naive", and why does it work anyway?
7. What is the difference between a generative and a discriminative model?
8. Contrast linear regression and k-NN as ways to estimate the same thing.

::: details Answers
1. The margin: the distance between the decision boundary and the closest training points of each class. Support vectors are the points on or inside the margin. They alone determine the boundary.
2. Replacing every dot product between data points with a kernel function that equals a dot product in some higher-dimensional feature space. It is possible because the SVM's dual formulation and its predictions depend on the data only through dot products, so the feature map never needs to be computed.
3. Hinge loss is exactly zero for points beyond the margin, so they do not affect the solution and the model is determined by a few points. Logistic loss is never zero, so every point has some influence, and its output is a probability.
4. Small $k$ gives a jagged, low-bias, high-variance model that follows noise. Large $k$ gives a smooth, high-bias, low-variance model. Smaller $k$ is the more complex model.
5. As the number of dimensions grows, a fixed amount of data becomes sparse, a neighborhood that holds enough points stops being local, and all points become nearly equidistant. Methods that rely on nearby points need exponentially more data.
6. It assumes the features are independent given the class, which is rarely true. Classification only needs the right class to score highest. Dependence makes the probabilities overconfident but often leaves the ranking of classes unchanged.
7. A generative model learns how each class produces data, $P(x \mid y)$ and $P(y)$, and classifies with Bayes' rule. A discriminative model learns $P(y \mid x)$ or the boundary directly. Generative models can work with less data and can handle missing features and generate samples. Discriminative models usually reach lower error with enough data.
8. Both estimate the average $y$ for a given $x$. Linear regression assumes that average is one linear function everywhere and fits it with all the data: stable, but wrong if the assumption is. k-NN assumes only that the average is roughly constant near each point and uses the local neighbors: flexible, but noisy and unusable in high dimensions.
:::

## Unsupervised learning

Chapters: [Clustering](./clustering) and [Feature engineering and dimensionality reduction](./features-and-dimensionality).

1. How does k-means work, and why does it always converge?
2. What are the limitations of k-means?
3. How do you choose the number of clusters?
4. Explain the EM algorithm for a Gaussian mixture, and how it relates to k-means.
5. What is PCA doing, in one sentence and then in terms of linear algebra?
6. Why must you standardize before PCA?
7. How do you evaluate a clustering when there are no labels?

::: details Answers
1. Alternate between assigning each point to its nearest centroid and moving each centroid to the mean of its points. Each step can only lower the total squared distance, and there are finitely many assignments, so it stops, at a local minimum.
2. It needs $k$ in advance, depends on initialization, assumes roughly spherical clusters of similar size, is sensitive to scale and outliers, and assigns every point to exactly one cluster even when the data has no cluster structure.
3. The elbow in the inertia curve, the silhouette score, BIC for mixture models, stability under resampling, and the needs of whatever the clusters are for.
4. E-step: compute each point's probability of belonging to each component under the current parameters. M-step: re-estimate each component's mean, covariance and weight as averages weighted by those probabilities. The likelihood never decreases. k-means is the limiting case with equal spherical components whose variance goes to zero, where the probabilities become hard assignments.
5. It finds the perpendicular directions along which the data varies most and re-expresses the data in those directions. The directions are the eigenvectors of the covariance matrix, ordered by eigenvalue, and each eigenvalue is the variance along its direction. Equivalently they are the right singular vectors of the centered data.
6. PCA maximizes variance, and variance depends on units. A feature with large numbers would dominate the components for no reason other than its scale.
7. Internal measures such as silhouette, stability across runs and resamples, comparison with any partial labels available, and above all whether the clusters are interpretable and useful for their purpose.
:::

## Data and practice

Chapter: [Feature engineering and dimensionality reduction](./features-and-dimensionality).

1. What is data leakage? Give examples and say how to prevent it.
2. How would you handle a dataset where 1% of examples are positive?
3. How do you handle missing values?
4. How would you encode a categorical feature with 10,000 distinct values?
5. Which models need feature scaling?
6. Your model performs well in validation and badly in production. List the possible causes.
7. A stakeholder asks which features "matter". How do you answer responsibly?

::: details Answers
1. Using information during training or evaluation that will not be available at prediction time. Examples: a feature recorded after the outcome, preprocessing fitted on the full dataset, random splits of time-ordered or grouped data, duplicates across the split. Prevent it by splitting first, fitting every data-dependent step on training data only, splitting by time or group as appropriate, and checking when each feature's value becomes known.
2. Choose metrics that reflect the minority class (precision, recall, PR-AUC), not accuracy. Use stratified splits. Then consider class weights in the loss, resampling the training set only (never the validation or test set), and choosing the decision threshold deliberately. Collecting more positives helps most. If the model's probabilities are used downstream, recalibrate after reweighting or resampling.
3. First ask why they are missing. Then: drop rows or columns if the loss is small, impute with a statistic learned on the training set, add a missing-indicator feature when missingness may be informative, use model-based imputation when other features predict the value, or use a model that handles missing values natively.
4. One-hot is impractical. Options: out-of-fold target encoding with shrinkage, hashing into a fixed number of buckets, grouping rare values into "other", frequency encoding, or learned embeddings in a neural network.
5. Distance-based models (k-NN, k-means, SVMs), PCA, regularized linear models and anything trained by gradient descent. Tree-based models do not.
6. Leakage in validation. A training-serving skew, where features are computed differently online. Distribution shift between training data and live data, including shift over time. A validation split that did not reflect real use (random where it should have been temporal or grouped). Overfitting to the validation set through repeated tuning. Feedback effects, where the model's own decisions change the data. Plain bugs in the serving path.
7. Say what the measure is and what it is not. Model-based importances describe what the model used, not what causes the outcome. Correlated features share and trade importance arbitrarily. Prefer permutation importance on held-out data, check stability across retrains, and be explicit that a causal claim needs an experiment.
:::

## Choosing a method

A rough guide, to be overridden by evidence from validation:

| Situation | Start with |
|---|---|
| Any new tabular problem | A simple baseline (majority class or mean), then logistic or linear regression |
| Tabular data, accuracy matters | Gradient-boosted trees |
| Tabular data, little time to tune | Random forest |
| A human must read the rule | A small decision tree or a sparse linear model |
| Text with bag-of-words features | Naive Bayes, then a linear model |
| Small dataset, curved boundary, numeric features | SVM with an RBF kernel |
| Images, audio, raw text at scale | Neural networks. See [Neural networks and backpropagation](../deep-learning/backpropagation) |
| No labels, want groups | k-means first, then a GMM or DBSCAN if the shapes demand it |
| Too many correlated features | Regularization, or PCA |

And a workflow that prevents most disasters:

1. Define the decision the model supports and the metric that reflects it.
2. Split the data the way the model will be used, and lock the test set away.
3. Build the simplest baseline and measure it.
4. Add complexity one step at a time, and keep only what improves validation.
5. Look at the errors, not only the score.
6. Evaluate once on the test set, then monitor after deployment.

## Common traps

- **Reciting definitions without the reason.** "L1 gives sparsity" is a fact. "Because its pull toward zero does not weaken as the weight shrinks" is understanding.
- **Naming a model before asking about the data.** How many rows, how many features, what types, how were labels obtained, what is the cost of each error?
- **Treating the metric as the goal.** The metric stands in for a real outcome and can drift away from it.
- **Skipping the baseline.** A score means nothing without a reference point.
- **Trusting a result that is too good.** Suspect leakage first.
- **Saying "it depends" and stopping.** Say what it depends on, and what you would choose in each case.
- **Confusing the three meanings of "bias":** the statistical bias of an estimator, the intercept term of a model, and unfairness toward a group.

## Explain it simply

All of classical machine learning is one activity: **guessing from examples**. You show a program many cases where you know the answer, it adjusts itself until its guesses on those cases are good, and you hope it guesses well on new cases.

The different models are different styles of guesser. One uses a formula (linear models). One asks "what did the most similar past cases turn out to be?" (k-NN). One plays twenty questions (trees). One polls a crowd of twenty-questions players (forests) or lets a line of them correct each other (boosting). One draws the widest possible road between two groups (SVMs). One tallies how typical each clue is of each answer (naive Bayes).

They all face the same danger, which is the difference between **learning and memorizing**. A guesser that memorizes its examples is perfect on them and useless on anything new. So the craft comes down to three habits. Keep some examples hidden and test on those. Prefer the simpler explanation when two fit equally well. And measure success by what a mistake really costs, not by whatever number is easiest to compute.

## Practice questions

Mixed questions that draw on several chapters at once. Work each one through before opening the answers.

1. You are asked to predict which customers will cancel a subscription next month. Walk through how you would set up the problem, including the split, the metric and one leakage risk.
2. Training accuracy is 99.5% and validation accuracy is 99.4% on a fraud dataset. Is the model good?
3. You add 200 new features and validation performance gets worse. Why might that happen with k-NN? With linear regression? With a random forest?
4. A logistic regression and a gradient-boosted model have the same AUC. What else would you compare before choosing?
5. You standardize, select the 50 best features and then cross-validate, getting 92%. On new data you get 71%. Diagnose it.
6. Rank linear regression, a depth-20 decision tree and a random forest by variance, and explain.
7. Explain how ridge regression, PCA and multicollinearity are connected.
8. Why does "prediction minus target, times input" keep appearing as a gradient?
9. Someone proposes using k-means cluster labels as a feature for a classifier. What must they be careful about?
10. For each of these, say whether you would lower or raise model complexity: (a) train error 2%, validation error 15%; (b) train error 14%, validation error 15%.

::: details Answers
1. Define the label precisely (cancelled within 30 days of a reference date) and the prediction time. Build features only from data before that time. Split by time: train on earlier months, validate on later ones. Churn is usually imbalanced, so use precision and recall at the number of customers the retention team can contact, or PR-AUC, not accuracy. Compare with a baseline. A leakage risk: features such as "contacted support to cancel" or anything logged after the prediction time. Finally, note that predicting who will churn is different from knowing who can be persuaded to stay, which needs an experiment.
2. Unknown. If 0.5% of transactions are fraud, predicting "not fraud" every time scores 99.5%. Check recall and precision on the fraud class and the PR curve, against a majority-class baseline.
3. k-NN: every irrelevant feature adds noise to distances, and the curse of dimensionality makes neighbors meaningless. Linear regression: more parameters with the same data means more variance, and correlated features destabilize the weights, unless regularized. Random forest: more robust, but with many noise features the random subset considered at each split often contains no useful feature, so individual trees weaken.
4. Calibration of the probabilities, performance in the operating region you care about (the curves may cross), latency and memory, how easily each can be explained and debugged, robustness to distribution shift, and the cost of maintaining it.
5. The scaling and, more seriously, the feature selection used the validation folds, so the selected features were partly chosen because they fit those folds. Move both inside the cross-validation loop and re-estimate. Also check the split for temporal or group leakage.
6. Highest variance: the deep tree, which memorizes its sample. Lowest: linear regression, which has few parameters and a rigid form (though high bias if the truth is not linear). The random forest sits between: each tree is high-variance, but averaging decorrelated trees removes much of it.
7. Multicollinearity means the features have directions of very small variance (small singular values). Least squares divides by those small values, so coefficients along those directions explode. PCA identifies the directions. Principal components regression drops them. Ridge shrinks each direction by $s^2/(s^2 + \lambda)$, which suppresses the small-variance ones and barely touches the rest.
8. Linear regression with squared error, logistic regression with log loss and softmax with cross-entropy are all generalized linear models paired with the loss that maximum likelihood gives for their output distribution. In each case the derivative of the loss with respect to the pre-activation score is prediction minus target, and the chain rule through the linear layer multiplies by the input. The same pattern is the starting point of [backpropagation](../deep-learning/backpropagation).
9. The clustering is a learned preprocessing step, so it must be fitted on training data only and then applied to validation and test data. It must be given a fixed seed or stored centroids so labels are consistent. The labels are categories with no order, so they should be one-hot encoded or replaced by distances to the centroids. And features must be scaled before clustering.
10. (a) High variance: lower complexity, regularize more or get more data. (b) High bias: raise complexity, add features or reduce regularization. More data will not help much in (b).
:::

## Further reading

- [An Introduction to Statistical Learning](https://www.statlearning.com/) (James, Witten, Hastie, Tibshirani), free PDF. The best single book for the level of this chapter.
- [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/) (Hastie, Tibshirani, Friedman), free PDF. The deeper reference behind it.
- [Stanford CS229 lecture notes](https://cs229.stanford.edu/main_notes.pdf), for derivations.
- [Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course), short interactive lessons on the fundamentals.
- [Google: Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml) (Martin Zinkevich), on the practice of building ML systems.
- Domingos, [A Few Useful Things to Know About Machine Learning](https://homes.cs.washington.edu/~pedrod/papers/cacm12.pdf) (2012), a short paper on the lessons that textbooks tend to leave implicit.
- Chip Huyen, [Introduction to Machine Learning Interviews](https://huyenchip.com/ml-interviews-book/), free online. Useful for seeing which topics are asked about. The questions and answers in this chapter are original.
