---
title: "CS 6313: Statistical Methods for Data Science"
description: "UT Dallas CS 6313 study guide: estimation, testing and the bootstrap, plus inference for regression, one-way ANOVA and a short guide to R."
seoTitle: "CS 6313 Statistical Methods (UT Dallas): study guide"
---

# CS 6313: Statistical Methods for Data Science

## Where this fits

CS 6313 at UT Dallas covers sampling distributions, point and interval estimation, parametric and nonparametric hypothesis tests, analysis of variance, regression with model building and diagnostics, Monte Carlo simulation and the bootstrap, and a statistical software package (R).

Most of this is taught in the math and machine learning chapters. This page maps the course onto them and teaches the three topics found only here: statistical **inference for regression**, **ANOVA**, and **R**.

| Course topic | Where it is taught |
|---|---|
| Random variables, distributions, the central limit theorem | [Probability](../math/probability) |
| Estimators, bias and variance, maximum likelihood | [Statistics](../math/statistics) |
| Confidence intervals, the t distribution | [Statistics](../math/statistics) |
| Hypothesis tests, p-values, error types, permutation tests | [Statistics](../math/statistics) |
| The bootstrap and simulation | [Statistics](../math/statistics) |
| Fitting linear regression (least squares, gradient descent) | [Linear and logistic regression](../ml/linear-models) |
| Inference for regression, diagnostics | This page |
| Analysis of variance | This page |
| R | This page |

The two views of regression are worth separating. Machine learning asks: how well does the fitted line **predict** new data? Statistics asks: how **sure** are we about each coefficient, given that the data are a noisy sample? This page is about the second question.

## Inference for regression

### The model

Simple linear regression assumes each response is a straight-line function of the predictor plus independent noise:

$$
y_i = \beta_0 + \beta_1 x_i + \varepsilon_i, \qquad \varepsilon_i \sim N(0, \sigma^2)
$$

The least-squares estimates are

$$
\hat\beta_1 = \frac{\sum (x_i - \bar x)(y_i - \bar y)}{\sum (x_i - \bar x)^2} = \frac{S_{xy}}{S_{xx}}, \qquad \hat\beta_0 = \bar y - \hat\beta_1 \bar x
$$

### How sure are we about the slope?

**Intuition.** A different sample would give a different fitted line. The **standard error** of the slope measures how much the slope would wobble from sample to sample. It is small when the noise is small, when there are many points, and when the $x$ values are spread out (a long lever pins the line down better than a short one).

**Mechanism.** Estimate the noise variance from the residuals $e_i = y_i - \hat y_i$, dividing by $n - 2$ because two parameters were estimated:

$$
s^2 = \frac{\sum e_i^2}{n - 2}, \qquad \text{SE}(\hat\beta_1) = \frac{s}{\sqrt{S_{xx}}}
$$

To test $H_0: \beta_1 = 0$ (no linear relationship), use

$$
t = \frac{\hat\beta_1}{\text{SE}(\hat\beta_1)}
$$

which follows a t distribution with $n - 2$ degrees of freedom when $H_0$ is true. A 95% confidence interval for the slope is $\hat\beta_1 \pm t^*_{n-2} \cdot \text{SE}(\hat\beta_1)$. This is the same test-and-interval logic as in [Statistics](../math/statistics), applied to a slope instead of a mean.

### How much does the line explain?

Split the total variation in $y$ into what the line explains and what is left over:

$$
\underbrace{\sum (y_i - \bar y)^2}_{\text{SST}} = \underbrace{\sum (\hat y_i - \bar y)^2}_{\text{SSR}} + \underbrace{\sum (y_i - \hat y_i)^2}_{\text{SSE}}, \qquad R^2 = 1 - \frac{\text{SSE}}{\text{SST}}
$$

<figure>
<svg viewBox="0 0 360 200" width="360" role="img" aria-label="Scatter plot with a fitted regression line and a dashed horizontal line at the mean of y. For one highlighted point, the vertical distance from the mean to the line is labeled explained, and the distance from the line to the point is labeled residual.">
  <g fill="none" stroke="currentColor">
    <path stroke-width="1" d="M20 185 L350 185 M20 185 L20 15"/>
    <path stroke-width="2" d="M30 170 L330 40"/>
    <path stroke-width="1" stroke-dasharray="5 4" d="M30 105 L340 105"/>
    <path stroke-width="2.5" d="M270 105 L270 68"/>
    <path stroke-width="1.5" stroke-dasharray="2 2" d="M270 64 L270 44"/>
  </g>
  <g fill="currentColor">
    <circle cx="60" cy="150" r="4"/><circle cx="110" cy="145" r="4"/><circle cx="160" cy="104" r="4"/>
    <circle cx="210" cy="98" r="4"/><circle cx="310" cy="55" r="4"/><circle cx="270" cy="40" r="5"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13">
    <text x="276" y="92">explained</text>
    <text x="200" y="38">residual</text>
    <text x="30" y="122">mean of y</text>
    <text x="300" y="198" font-size="12">x</text>
  </g>
</svg>
<figcaption>For each point, the distance from the mean to the observed value splits into the part the line explains (solid) and the residual (dotted). Squaring and summing those pieces over all points gives SSR and SSE, and they add up to SST.</figcaption>
</figure>

$R^2$ is the fraction of variance explained. In simple regression it equals the squared correlation between $x$ and $y$.

```python
import math

import numpy as np


def simple_regression(x, y):
    """Least-squares fit with the quantities needed for inference."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    sxx = np.sum((x - x.mean()) ** 2)
    slope = np.sum((x - x.mean()) * (y - y.mean())) / sxx
    intercept = y.mean() - slope * x.mean()
    residuals = y - (intercept + slope * x)
    sse = float(np.sum(residuals ** 2))
    se_slope = math.sqrt(sse / (n - 2) / sxx)
    r_squared = 1 - sse / float(np.sum((y - y.mean()) ** 2))
    return {"slope": slope, "intercept": intercept, "se_slope": se_slope,
            "t": slope / se_slope, "r_squared": r_squared}


def test_regression_inference():
    x = [1, 2, 3, 4, 5, 6]
    y = [2.1, 3.9, 6.2, 7.8, 10.1, 11.9]                      # roughly y = 2x
    fit = simple_regression(x, y)
    assert abs(fit["slope"] - 1.98) < 0.01 and fit["r_squared"] > 0.99
    assert fit["t"] > 30                                      # far beyond the critical value 2.78 for 4 df
    assert np.isclose(fit["r_squared"], np.corrcoef(x, y)[0, 1] ** 2)
    rng = np.random.default_rng(0)
    noise_fit = simple_regression(x, rng.normal(size=6))      # y unrelated to x
    assert abs(noise_fit["t"]) < 2.78                         # not significant at the 5% level
```

### Multiple regression and model building

With several predictors, $y = \beta_0 + \beta_1 x_1 + \dots + \beta_p x_p + \varepsilon$:

- Each coefficient is the expected change in $y$ for a one-unit change in that predictor **with the others held fixed**. Its meaning depends on what else is in the model.
- Each coefficient has its own t-test. An **overall F-test** asks whether the predictors together explain anything.
- $R^2$ never decreases when a predictor is added, even a useless one. **Adjusted $R^2$** penalizes extra predictors, and criteria such as AIC and BIC do the same for model selection.
- **Multicollinearity** (predictors that are strongly correlated with each other) inflates standard errors: the model cannot tell which predictor deserves the credit. The variance inflation factor measures it.
- Categorical predictors enter as **dummy variables**, one fewer than the number of categories.

### Diagnostics

The t-tests and intervals are only valid if the assumptions hold. They are checked with plots of the residuals:

| Assumption | Check | If violated |
|---|---|---|
| Linearity | Residuals vs fitted values show no curve | Transform a variable or add a term |
| Constant variance | Residual spread does not fan out | Transform $y$ (often a log) or use weighted least squares |
| Normal errors | Normal Q-Q plot of residuals is roughly straight | Matters mainly for small samples |
| Independence | No pattern over time or by group | Use a model for correlated data |

Also look for **outliers** (large residuals) and **high-leverage** points (unusual $x$ values). A point that is both can move the whole line.

## Analysis of variance

### Intuition

A t-test compares two group means. With three or more groups, running a t-test on every pair inflates the false-positive rate: at 5% each, ten comparisons give about a 40% chance of at least one false alarm. **One-way ANOVA** asks a single question with a single test: are *all* the group means equal?

The name is odd for a test about means, but the method really does compare two variances. If the groups truly share one mean, then the group averages should differ from each other only as much as random noise allows. If the averages are spread out *more* than the noise inside the groups can explain, something real separates them.

### Mechanism

With $k$ groups and $N$ observations in total, split the total variation:

$$
\underbrace{\sum_{j}\sum_{i} (y_{ij} - \bar y)^2}_{\text{SST}} = \underbrace{\sum_{j} n_j (\bar y_j - \bar y)^2}_{\text{SSB (between groups)}} + \underbrace{\sum_{j}\sum_{i} (y_{ij} - \bar y_j)^2}_{\text{SSW (within groups)}}
$$

Turn each sum of squares into a **mean square** by dividing by its degrees of freedom, and take the ratio:

$$
F = \frac{\text{MSB}}{\text{MSW}} = \frac{\text{SSB} / (k - 1)}{\text{SSW} / (N - k)}
$$

Under $H_0$ (all means equal), both mean squares estimate the same noise variance, so $F$ is near 1, and it follows an F distribution with $(k - 1, N - k)$ degrees of freedom. A large $F$ is evidence against $H_0$.

| Source | Sum of squares | df | Mean square | F |
|---|---|---|---|---|
| Between groups | SSB | $k - 1$ | MSB | MSB / MSW |
| Within groups | SSW | $N - k$ | MSW | |
| Total | SST | $N - 1$ | | |

```python
def one_way_anova(groups):
    """Return (F, df_between, df_within) for a list of samples."""
    groups = [np.asarray(g, float) for g in groups]
    everything = np.concatenate(groups)
    grand_mean, k, n_total = everything.mean(), len(groups), len(everything)
    ssb = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    ssw = sum(np.sum((g - g.mean()) ** 2) for g in groups)
    sst = np.sum((everything - grand_mean) ** 2)
    assert np.isclose(ssb + ssw, sst)                         # the decomposition always holds
    return (ssb / (k - 1)) / (ssw / (n_total - k)), k - 1, n_total - k


def test_anova():
    f, df1, df2 = one_way_anova([[4, 5, 6], [5, 6, 7], [9, 10, 11]])
    assert (df1, df2) == (2, 6)
    assert np.isclose(f, 21.0)                                # SSB = 42, SSW = 6: (42/2) / (6/6)
    same, _, _ = one_way_anova([[4, 5, 6], [5, 4, 6], [6, 5, 4]])
    assert same == 0                                          # identical group means: no between-group variation
```

For the first data set the critical value of $F_{2,6}$ at the 5% level is about 5.14, so $F = 21$ rejects equal means.

Three things to know beyond the test itself:

- **A significant F says only that some means differ, not which.** Follow up with **post-hoc comparisons** that control the overall error rate, such as Tukey's HSD or a Bonferroni correction.
- **Assumptions:** independent observations, roughly normal data within each group, and similar variances across groups. When they fail badly, the **Kruskal-Wallis test** is the rank-based (nonparametric) alternative.
- **ANOVA is regression.** One-way ANOVA is exactly a linear regression of the response on dummy variables for the groups, and its F-test is that regression's overall F-test. With two groups it reduces to the two-sample t-test, with $F = t^2$.

## R in one page

R is a language built for statistics: data tables, model fitting and plotting are part of the language. The essentials:

```r
x <- c(1, 2, 3, 4, 5, 6)                  # c() builds a vector; <- assigns
y <- c(2.1, 3.9, 6.2, 7.8, 10.1, 11.9)
mean(y); sd(y); summary(y)                # functions are vectorized
y[y > 5]                                  # indexing starts at 1; logical indexing filters

df <- data.frame(x = x, y = y)            # a data frame is a table of named columns
df$y                                      # one column
df[df$x > 2, ]                            # rows where x > 2, all columns
str(df); head(df)

fit <- lm(y ~ x, data = df)               # y ~ x is a formula: "y modeled by x"
summary(fit)                              # coefficients, standard errors, t, p-values, R-squared
confint(fit)                              # confidence intervals for the coefficients
plot(fit)                                 # the residual diagnostic plots
predict(fit, data.frame(x = 7), interval = "prediction")

t.test(y ~ group, data = d)               # two-sample t-test
a <- aov(score ~ method, data = d)        # one-way ANOVA; summary(a) prints the table
TukeyHSD(a)                               # which pairs of groups differ

qt(0.975, df = 4)                         # quantile of the t distribution (the critical value)
pnorm(1.96); rnorm(5); dbinom(3, 10, 0.5) # p = CDF, r = random draws, d = density, q = quantile
```

Things that surprise Python programmers:

- **Indexing starts at 1**, and `x[-1]` means "everything except the first element".
- **Everything is a vector.** A single number is a vector of length 1, and arithmetic applies element by element without loops.
- **The formula syntax** `y ~ x1 + x2` describes a model. `y ~ .` means all other columns; `x1:x2` is an interaction.
- **Distribution functions come in fours**: prefix `d`, `p`, `q` or `r` on the distribution's name (`norm`, `t`, `binom`, `chisq`, `f`).
- **Factors** are R's categorical type. `lm` and `aov` turn a factor into dummy variables automatically.

The Python counterparts are `statsmodels` for model summaries and `scipy.stats` for tests and distributions.

## Common traps

- **Reading a small p-value as a large effect.** With enough data a tiny slope is "significant". Report the estimate and its interval.
- **Reading a coefficient without "holding the others fixed".** In multiple regression that qualifier is the whole meaning.
- **Trusting $R^2$ to compare models of different sizes.** It always rises with more predictors. Use adjusted $R^2$ or held-out error.
- **Skipping residual plots.** The numbers in the summary table assume the model's assumptions.
- **Extrapolating** a fitted line beyond the range of the data.
- **Running many pairwise t-tests instead of ANOVA,** or after ANOVA without a correction.
- **Concluding "all groups differ" from a significant F.** It says at least one mean differs.
- **Correlation as causation.** A regression on observational data describes association.

## Explain it simply

Fitting a line through a cloud of points is the easy part. The statistics question is how much to believe the line. If you collected the data again you would get slightly different points and a slightly different line, so every number the line gives you comes with a margin of error. Inference for regression is the arithmetic for that margin: is the slope clearly different from zero, or could a flat line plus bad luck have produced these points?

ANOVA answers a similar question for groups. Suppose three classes are taught by three methods and their average scores differ. Are the methods really different, or is that just the usual variation between students? ANOVA compares how far apart the class averages are with how much students vary inside each class.

**Analogy.** Three bakeries sell loaves that are supposed to weigh the same. You weigh a few loaves from each. Loaves from the *same* bakery differ a little: that is the ordinary noise. If the three bakeries' averages differ from each other by about that much, nothing is going on. If the averages are much further apart than loaves from one bakery ever are, some bakery is doing something different. The F statistic is that comparison expressed as one number.

## Practice questions

1. What is the difference between the prediction view and the inference view of regression?
2. Write the formulas for the least-squares slope and its standard error. What makes the standard error small?
3. How do you test whether a slope is zero, and with how many degrees of freedom?
4. Define SST, SSR, SSE and $R^2$.
5. Why can $R^2$ not be used to choose between models with different numbers of predictors?
6. Name the regression assumptions and the plot that checks each.
7. Why not run a t-test on every pair of groups instead of ANOVA?
8. Write the F statistic for one-way ANOVA with its degrees of freedom. Why is it near 1 under the null hypothesis?
9. Three groups of 5 observations have SSB = 60 and SSW = 72. Compute F.
10. What does a significant ANOVA result tell you, and what do you do next?
11. In R, what do `lm(y ~ x, data = df)`, `summary(fit)` and `qt(0.975, 10)` do?

::: details Answers
1. Prediction asks how accurately the fitted model predicts new observations. Inference asks how precisely the coefficients are estimated and whether an apparent relationship could be due to chance.
2. $\hat\beta_1 = S_{xy}/S_{xx}$ and $\text{SE}(\hat\beta_1) = s/\sqrt{S_{xx}}$ with $s^2 = \text{SSE}/(n-2)$. It is small when the residual noise is small, the sample is large, and the $x$ values are widely spread.
3. Compute $t = \hat\beta_1 / \text{SE}(\hat\beta_1)$ and compare it with a t distribution with $n - 2$ degrees of freedom.
4. SST is the total variation of $y$ about its mean; SSR is the part explained by the fitted values; SSE is the residual part; $R^2 = 1 - \text{SSE}/\text{SST}$.
5. Adding any predictor can only reduce SSE, so $R^2$ never decreases, even for irrelevant predictors.
6. Linearity (residuals vs fitted), constant variance (residuals vs fitted, look for fanning), normal errors (Q-Q plot), independence (residuals vs time or order).
7. Each test has its own chance of a false positive, so many tests make at least one false positive likely. ANOVA tests all means at once at the stated level.
8. $F = \dfrac{\text{SSB}/(k-1)}{\text{SSW}/(N-k)}$ with $(k-1, N-k)$ degrees of freedom. If all means are equal, both the numerator and the denominator estimate the same error variance.
9. $k = 3$, $N = 15$: $\text{MSB} = 60/2 = 30$, $\text{MSW} = 72/12 = 6$, so $F = 5$.
10. That at least one group mean differs from the others. Use a post-hoc procedure such as Tukey's HSD to find which pairs differ while controlling the overall error rate.
11. Fit a linear regression of `y` on `x` using the columns of `df`; print the coefficient table with standard errors, t statistics, p-values and $R^2$; return the 97.5th percentile of the t distribution with 10 degrees of freedom (the two-sided 95% critical value).
:::

## Further reading

- [OpenIntro Statistics](https://www.openintro.org/book/os/) by Diez, Çetinkaya-Rundel and Barr (Creative Commons). Free textbook; see the chapters on inference for regression and on ANOVA.
- [An Introduction to Statistical Learning](https://www.statlearning.com/) by James, Witten, Hastie and Tibshirani. Free PDF; the linear regression chapter covers inference, diagnostics and R labs.
- [An Introduction to R](https://cran.r-project.org/doc/manuals/r-release/R-intro.html). The official manual from the R project.
- [R for Data Science (2nd edition)](https://r4ds.hadley.nz/) by Wickham, Çetinkaya-Rundel and Grolemund. Free online.
- [Penn State STAT 501: Regression Methods](https://online.stat.psu.edu/stat501/) and [STAT 502: Analysis of Variance](https://online.stat.psu.edu/stat502/). Free online course notes.
