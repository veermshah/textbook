---
title: "Causal inference and advanced experimentation"
description: "Potential outcomes, confounding, DAGs, propensity scores, difference-in-differences, instruments, CUPED and network effects, with runnable simulations."
seoTitle: "Causal inference and A/B testing beyond the basics"
---

# Causal inference and advanced experimentation

**Causal inference** is the set of methods for answering "what would happen if we changed this?" rather than "what tends to go along with this?". **Advanced experimentation** is what you need when the plain A/B test is too noisy, too slow, or broken by users affecting one another.

## Where this fits

Almost everything in the [machine learning](./supervised-learning) chapters is about prediction: given features, guess the label. Prediction only needs association. A model that sees "users with the app's dark mode on churn less" can use that to predict churn perfectly well. It cannot tell you whether turning dark mode on for everyone would reduce churn, and that second question is the one a product team, a doctor or a policy maker is actually asking.

The cleanest way to answer a causal question is a randomized experiment. The [A/B testing section of Statistics](../math/statistics#a-b-testing) covers the mechanics (the two-proportion test, sample size, peeking, multiple comparisons), and [Bayesian A/B testing](../math/bayesian-inference#bayesian-a-b-testing) covers the posterior view. This chapter assumes both and does not repeat them. It does three other things:

1. Explains precisely **why** randomization works, using a notation (potential outcomes) that makes the problem visible.
2. Covers what to do when you **cannot randomize**: adjustment, propensity scores, difference-in-differences, instrumental variables, regression discontinuity and synthetic control. Each one replaces the coin flip with an assumption, and the skill is knowing which assumption you are making.
3. Covers what to do when you **can randomize but the simple test is not enough**: variance reduction, ratio metrics, sequential looks, heterogeneous effects, and experiments in marketplaces and social networks where one user's treatment leaks into another's outcome.

You need [conditional probability and conditional expectation](../math/probability#conditional-probability), and [linear regression](./linear-models), whose section on omitted variable bias is the regression face of the confounding problem below. Every method here comes with a seeded simulation in which the true effect is known, because that is the only setting in which you can check that an estimator works.

## Correlation, causation and the fundamental problem

Suppose users who turn on one-click checkout spend 4.90 more per month than users who do not. Three different stories produce that same number:

- **Causation.** The feature makes buying easier, so people buy more.
- **Confounding.** Heavy shoppers are the ones who bother to turn the feature on, and heavy shoppers would spend more anyway.
- **Reverse causation.** Spending a lot is what prompts people to set the feature up.

The data alone cannot separate them. What separates them is a statement about a world we did not observe: what would these same users have spent **without** the feature?

### Potential outcomes

The **potential outcomes** notation writes that unobserved world down. For each unit $i$ (a user, a store, a patient) and a binary treatment $T_i$:

- $Y_i(1)$ is the outcome unit $i$ would have **if treated**.
- $Y_i(0)$ is the outcome unit $i$ would have **if not treated**.

Both numbers are properties of the unit, fixed before anyone decides the treatment. The **individual treatment effect** is $Y_i(1) - Y_i(0)$. What we observe is only one of the two:

$$
Y_i = T_i \, Y_i(1) + (1 - T_i) \, Y_i(0) .
$$

This is the **fundamental problem of causal inference**: no unit is ever seen in both states, so no individual effect is ever observed. The other outcome is called the **counterfactual**. Causal inference is a missing data problem in which exactly half of every row is missing.

| User | $T$ | $Y(0)$ | $Y(1)$ | Observed $Y$ |
|---|---|---|---|---|
| Ana | 1 | ? | 14 | 14 |
| Ben | 0 | 9 | ? | 9 |
| Chi | 1 | ? | 17 | 17 |
| Dev | 0 | 6 | ? | 6 |

Since individual effects are out of reach, we aim for averages:

- **ATE**, the average treatment effect: $\mathbb{E}[Y(1) - Y(0)]$ over everyone. "What happens on average if we give this to all users instead of none?"
- **ATT**, the average effect on the treated: $\mathbb{E}[Y(1) - Y(0) \mid T = 1]$. "How much did the feature help the people who actually got it?"
- **CATE**, the conditional average effect: $\tau(x) = \mathbb{E}[Y(1) - Y(0) \mid X = x]$. "How much does it help users like this one?"

These can differ. If a feature helps subscribers more and subscribers adopt it more, the ATT is larger than the ATE. Which one you want depends on the decision: launching to everyone is an ATE question; judging a program people opted into is an ATT question; deciding whom to target is a CATE question.

### Why the naive comparison fails

The naive estimate compares the average outcome of the treated with the average outcome of the untreated. Add and subtract $\mathbb{E}[Y(0) \mid T = 1]$, the untreated outcome of the treated group (which nobody observed):

$$
\begin{aligned}
\underbrace{\mathbb{E}[Y \mid T = 1] - \mathbb{E}[Y \mid T = 0]}_{\text{naive difference}}
&= \mathbb{E}[Y(1) \mid T = 1] - \mathbb{E}[Y(0) \mid T = 0] \\
&= \underbrace{\mathbb{E}[Y(1) - Y(0) \mid T = 1]}_{\text{ATT}}
 + \underbrace{\mathbb{E}[Y(0) \mid T = 1] - \mathbb{E}[Y(0) \mid T = 0]}_{\text{selection bias}} .
\end{aligned}
$$

The **selection bias** term asks: would the two groups have differed even if nobody had been treated? If heavy shoppers opt in, the answer is yes, and the naive number is the effect plus that pre-existing gap.

### Why randomization works

If a coin flip assigns the treatment, the coin knows nothing about the unit. Formally, treatment is **independent of the potential outcomes**:

$$
\bigl(Y(0), Y(1)\bigr) \perp T .
$$

Then $\mathbb{E}[Y(0) \mid T = 1] = \mathbb{E}[Y(0) \mid T = 0] = \mathbb{E}[Y(0)]$, so the selection bias term is exactly zero. The same argument gives $\mathbb{E}[Y(1) \mid T = 1] = \mathbb{E}[Y(1)]$, so ATT and ATE coincide and the naive difference in means is an unbiased estimate of both. Randomization balances every cause of the outcome between the groups, including the ones nobody measured or thought of. Every method later in the chapter is an attempt to get that independence back without the coin.

Note what the independence is about: the **potential** outcomes, not the observed one. The observed outcome $Y$ depends on $T$ whenever there is an effect. That is the point.

The simulation below builds a world in which both potential outcomes are visible, which lets us compute the truth and watch each estimator hit or miss it. The same generator is used through the first half of the chapter.

```python
import math

import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def simulate_users(n, seed, selection=1.0):
    """A world where we can see BOTH potential outcomes, which real data never allows.

    x1: prior engagement (standardized).  x2: 1 if the user is a paying subscriber.
    Treatment: the user turned on one-click checkout.  Outcome: spend next month.
    """
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = (rng.random(n) < 0.4).astype(float)
    y0 = 10 + 3 * x1 + 2 * x2 + rng.normal(size=n)        # spend without the feature
    tau = 2 + 1 * x2                                      # the feature helps subscribers more
    y1 = y0 + tau                                         # spend with the feature
    e = sigmoid(selection * (0.8 * x1 + 1.0 * x2 - 0.4))  # engaged users opt in more often
    t = (rng.random(n) < e).astype(float)
    y = np.where(t == 1, y1, y0)                          # we only ever see one of the two
    return {"x1": x1, "x2": x2, "t": t, "y": y, "y0": y0, "y1": y1, "e": e}


def diff_in_means(y, t):
    return y[t == 1].mean() - y[t == 0].mean()


world = simulate_users(200_000, seed=0)
true_ate = (world["y1"] - world["y0"]).mean()
true_att = (world["y1"] - world["y0"])[world["t"] == 1].mean()
assert abs(true_ate - 2.4) < 0.01                 # 2 + 1 * P(subscriber) = 2.4
assert true_att > true_ate + 0.05                 # adopters are more often subscribers

# Self-selected treatment: the naive comparison is badly wrong.
naive = diff_in_means(world["y"], world["t"])
assert naive > 4.5                                # about double the true effect

# The decomposition is exact: naive = ATT + selection bias.
selection_bias = world["y0"][world["t"] == 1].mean() - world["y0"][world["t"] == 0].mean()
assert abs(naive - (true_att + selection_bias)) < 1e-9

# Same people, but a coin flip decides treatment: the bias term vanishes.
coin = (np.random.default_rng(1).random(200_000) < 0.5).astype(float)
y_randomized = np.where(coin == 1, world["y1"], world["y0"])
assert abs(diff_in_means(y_randomized, coin) - true_ate) < 0.05
balance = world["y0"][coin == 1].mean() - world["y0"][coin == 0].mean()
assert abs(balance) < 0.05                        # the groups' untreated outcomes match
```

In this run the naive difference is about 4.91: an ATT of 2.50 plus a selection bias of 2.41. Someone reading the dashboard would credit the feature with twice what it did.

## Confounding and Simpson's paradox

A **confounder** is a variable that causes both the treatment and the outcome. Engagement above is one: it raises the chance of opting in and it raises spend. Confounding can do more than inflate an effect. It can reverse its sign, which is **Simpson's paradox**: a comparison that points one way inside every subgroup and the other way in the pooled data.

A team ships a new checkout page. The rollout went to mobile first, so most users who saw the new page were on mobile, and mobile users convert far less than desktop users on any page.

| Device | Old page | New page | Difference |
|---|---|---|---|
| Desktop | 200 / 800 = 25% | 60 / 200 = 30% | +5 points |
| Mobile | 10 / 200 = 5% | 80 / 800 = 10% | +5 points |
| **Pooled** | 210 / 1000 = 21% | 140 / 1000 = 14% | **-7 points** |

The new page is better on desktop and better on mobile, and worse overall. Nothing is wrong with the arithmetic. The pooled rate for the new page is an average dominated by mobile users (800 of 1,000), and the pooled rate for the old page is dominated by desktop users. The pooled comparison is mostly comparing devices.

The fix is to compare like with like and then average over one common population. Each device is half of all 2,000 users, so the **standardized** effect is $0.5 \times 5 + 0.5 \times 5 = 5$ points. The page helps.

```python
#                      (users, conversions)
table = {
    ("desktop", "old"): (800, 200), ("desktop", "new"): (200, 60),
    ("mobile", "old"): (200, 10), ("mobile", "new"): (800, 80),
}


def rate(device, arm):
    users, conversions = table[(device, arm)]
    return conversions / users


def pooled_rate(arm):
    users = sum(table[(d, arm)][0] for d in ("desktop", "mobile"))
    conversions = sum(table[(d, arm)][1] for d in ("desktop", "mobile"))
    return conversions / users


# The new page wins inside every device ...
assert math.isclose(rate("desktop", "new") - rate("desktop", "old"), 0.05)
assert math.isclose(rate("mobile", "new") - rate("mobile", "old"), 0.05)
# ... and loses in the pooled table.
assert math.isclose(pooled_rate("new") - pooled_rate("old"), -0.07)

# Standardization: weight each device's effect by its share of ALL users (1000 of 2000 each).
share = {"desktop": 0.5, "mobile": 0.5}
standardized = sum(share[d] * (rate(d, "new") - rate(d, "old")) for d in share)
assert math.isclose(standardized, 0.05)
```

The uncomfortable lesson is that **the table cannot tell you which answer is right**. Here the stratified answer is right because device came first and influenced who got the page. If the third variable had instead been something the page itself changed (say, "reached the payment step"), splitting on it would be the mistake and the pooled number would be the right one. The same numbers support opposite conclusions under different causal stories. You need a model of what causes what, and the next section gives a language for writing one down.

## Causal graphs

A **causal DAG** (directed acyclic graph) has one node per variable and an arrow $A \to B$ when $A$ directly causes $B$. "Acyclic" means no variable is its own ancestor. The graph is an assumption you bring, built from knowledge of how the system works. Its value is that it turns the question "what should I control for?" into a mechanical check.

### Three building blocks

Every path between two variables is made of three kinds of junction, and each one passes or blocks statistical association by a different rule.

<figure>
<svg viewBox="0 0 360 240" width="360" role="img" aria-label="Three junctions. Chain T to M to Y: open unless M is conditioned on. Fork T from Z to Y: open unless Z is conditioned on. Collider T to C from Y: closed unless C is conditioned on.">
  <defs><marker id="ah-ci-j" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="10" y="16">Chain: open. Conditioning on M blocks it.</text>
    <text x="10" y="96">Fork: open. Conditioning on Z blocks it.</text>
    <text x="10" y="176">Collider: blocked. Conditioning on C opens it.</text>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <circle cx="70" cy="46" r="16"/><circle cx="180" cy="46" r="16"/><circle cx="290" cy="46" r="16"/>
    <path d="M86 46 L162 46" marker-end="url(#ah-ci-j)"/>
    <path d="M196 46 L272 46" marker-end="url(#ah-ci-j)"/>
    <circle cx="70" cy="126" r="16"/><circle cx="180" cy="126" r="16"/><circle cx="290" cy="126" r="16"/>
    <path d="M164 126 L88 126" marker-end="url(#ah-ci-j)"/>
    <path d="M196 126 L272 126" marker-end="url(#ah-ci-j)"/>
    <circle cx="70" cy="206" r="16"/><circle cx="180" cy="206" r="16" fill="currentColor" fill-opacity="0.12"/><circle cx="290" cy="206" r="16"/>
    <path d="M86 206 L162 206" marker-end="url(#ah-ci-j)"/>
    <path d="M274 206 L198 206" marker-end="url(#ah-ci-j)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="14" text-anchor="middle">
    <text x="70" y="51">T</text><text x="180" y="51">M</text><text x="290" y="51">Y</text>
    <text x="70" y="131">T</text><text x="180" y="131">Z</text><text x="290" y="131">Y</text>
    <text x="70" y="211">T</text><text x="180" y="211">C</text><text x="290" y="211">Y</text>
  </g>
</svg>
<figcaption>The three junctions. In a chain, M is a mediator. In a fork, Z is a common cause (a confounder). In a collider, C is a common effect, and it behaves in the opposite way to the other two.</figcaption>
</figure>

- **Chain** $T \to M \to Y$. $T$ affects $Y$ through $M$, a **mediator**. $T$ and $Y$ are associated. If you hold $M$ fixed, the association disappears, because $M$ carries all of it. Example: discount $\to$ items in cart $\to$ revenue.
- **Fork** $T \leftarrow Z \to Y$. $Z$ is a **common cause**. $T$ and $Y$ are associated even though neither affects the other. Hold $Z$ fixed and the association disappears. Example: ice cream sales $\leftarrow$ hot weather $\to$ drownings.
- **Collider** $T \to C \leftarrow Y$. $C$ is a **common effect**. $T$ and $Y$ are not associated. Hold $C$ fixed and an association **appears**. Example: a restaurant survives if it has good food or a good location. Among surviving restaurants, the ones in bad locations must have good food, so food and location look negatively related, though in the full population they are unrelated.

The collider is the one that surprises people, so here is the mechanism again in plain terms. If two independent causes can each produce an effect, then once you know the effect happened, learning that one cause was absent makes the other more likely. Conditioning on the effect makes its causes informative about each other. The same thing happens, more weakly, when you condition on any **descendant** of a collider.

```python
def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def residual(a, b):
    """The part of a that a straight-line fit on b cannot explain ("a with b held fixed")."""
    slope = np.cov(a, b)[0, 1] / b.var(ddof=1)
    return a - a.mean() - slope * (b - b.mean())


def partial_corr(a, b, given):
    return corr(residual(a, given), residual(b, given))


rng = np.random.default_rng(2)
n = 100_000

# Chain: A -> B -> C.  Associated; conditioning on the middle blocks the path.
a = rng.normal(size=n); b = a + rng.normal(size=n); c = b + rng.normal(size=n)
assert corr(a, c) > 0.5 and abs(partial_corr(a, c, b)) < 0.02

# Fork: A <- B -> C.  Associated with no arrow between A and C; conditioning on B blocks it.
b = rng.normal(size=n); a = b + rng.normal(size=n); c = b + rng.normal(size=n)
assert corr(a, c) > 0.45 and abs(partial_corr(a, c, b)) < 0.02

# Collider: A -> B <- C.  Independent, until you condition on B.
a = rng.normal(size=n); c = rng.normal(size=n); b = a + c + rng.normal(size=n)
assert abs(corr(a, c)) < 0.02 and partial_corr(a, c, b) < -0.45

# Selection bias is collider conditioning: keep only the rows where B is large.
kept = b > 1.5
assert corr(a[kept], c[kept]) < -0.3
```

### d-separation in plain terms

Think of association as water and each path between two variables as a pipe made of junctions. A path is **open** if water can flow through every junction on it, and **blocked** if at least one junction stops it. Given a set $S$ of variables you condition on:

- A chain or fork junction is blocked when its middle variable **is** in $S$.
- A collider junction is blocked when its middle variable **is not** in $S$, and neither is any of its descendants.

Two variables are **d-separated** by $S$ if every path between them is blocked, and in that case the graph implies they are independent given $S$. If some path is open, they are generally associated. That is the whole rule. It lets you read conditional independencies off a picture, and it explains both failure modes: forgetting to block a fork leaves confounding in, and conditioning on a collider lets bias in through a path that was closed.

The same graphs read as a factorization of a joint distribution, with algorithms for computing posteriors on them, are in [Probabilistic graphical models](./graphical-models#bayesian-networks).

### The backdoor criterion

We want the association that flows along causal paths from $T$ to $Y$ (paths that follow the arrows out of $T$) and none of the rest. A **backdoor path** is any path between $T$ and $Y$ that starts with an arrow **into** $T$. Backdoor paths carry non-causal association: they are how confounding gets in.

A set of variables $X$ satisfies the **backdoor criterion** if

1. no variable in $X$ is a descendant of $T$, and
2. $X$ blocks every backdoor path from $T$ to $Y$.

When it holds, treatment is as good as random within each level of $X$. In potential outcomes language this is **conditional ignorability** (also called unconfoundedness or "no unmeasured confounders"): $(Y(0), Y(1)) \perp T \mid X$. It gives the **adjustment formula**:

$$
\mathbb{E}[Y(1)] = \sum_x \mathbb{E}[Y \mid T = 1, X = x] \, P(X = x),
\qquad
\text{ATE} = \sum_x \bigl( \mathbb{E}[Y \mid T = 1, x] - \mathbb{E}[Y \mid T = 0, x] \bigr) P(x) .
$$

Read it as: compare treated and untreated units within each stratum of $X$, then average the strata using the weights of the **whole population**, not of either group. That is exactly the standardization step in the Simpson table. The formula also needs every stratum to contain both treated and untreated units, a condition called overlap that returns under propensity scores.

### What to adjust for, and what not to

"Control for everything you have" is wrong, and the graph says why.

| Variable | Example | Adjust? |
|---|---|---|
| Confounder (common cause of $T$ and $Y$) | Prior engagement | Yes: this is the point |
| Cause of $Y$ only | Seasonality, when $T$ is randomized | Optional: no bias either way, and it reduces variance |
| Cause of $T$ only | A nudge that affects only adoption | No: it adds variance and can amplify leftover bias |
| Mediator ($T \to M \to Y$) | Sessions caused by the feature | No: it removes part of the effect you want |
| Collider or its descendant | "Contacted support" | No: it opens a closed path |
| Anything affected by $T$ | Post-treatment activity | No, as a rule |

The practical rule that covers the last three rows: **adjust only for variables measured before the treatment was assigned**. A variable that the treatment can influence is either a mediator, a collider or a descendant of one.

Adjusting for a mediator is the most common version of the mistake, and it bites even in a randomized experiment. In the simulation, the feature raises sessions, sessions raise spend, and an unobserved trait (motivation) raises both sessions and spend. The mediator is therefore also a collider on the path $T \to M \leftarrow U \to Y$. Conditioning on it blocks the causal path through $M$ and opens a non-causal one through $U$.

```python
rng = np.random.default_rng(3)
n = 200_000
t = (rng.random(n) < 0.5).astype(float)            # randomized, so no confounding at all
u = rng.normal(size=n)                             # unobserved motivation
m = 1.0 * t + u + rng.normal(size=n)               # mediator: sessions per week
y = 0.5 * t + 1.0 * m + 2.0 * u + rng.normal(size=n)
# Total effect of t on y = direct 0.5 + through the mediator 1.0 * 1.0 = 1.5.


def ols(features, y):
    """Least-squares coefficients with an intercept first. O(n k^2) time for k features."""
    design = np.column_stack([np.ones(len(y))] + list(features))
    return np.linalg.lstsq(design, y, rcond=None)[0]


assert abs(ols([t], y)[1] - 1.5) < 0.05            # unadjusted: correct
with_mediator = ols([t, m], y)[1]
assert with_mediator < -0.3                        # "controlling for" m: wrong sign
```

The adjusted coefficient is about $-0.5$. A randomized experiment with a true effect of $+1.5$ has been turned into evidence of harm by one extra regressor.

### Selection bias is collider conditioning

Conditioning does not have to happen in a regression. It also happens when the data set itself is filtered by something the treatment or the outcome affects. Common cases:

- **Analyzing only users who stayed.** If the treatment changes who churns, the survivors in the two arms are different kinds of people.
- **Analyzing only users who triggered an event after assignment**, such as "users who opened the email". Opening is post-treatment.
- **Survivorship in observational data**: studying only funded startups, only published results, only customers who did not cancel.

In each case the filter is a common effect, and restricting to one value of it is conditioning on a collider. The last assert in the junction code above is this effect: two independent variables become clearly negatively correlated once only the rows with a large common effect are kept.

## Adjustment in practice

Suppose a set of pre-treatment covariates $X$ satisfies the backdoor criterion. There are three classic ways to use it. All three estimate the same adjustment formula and differ in how they handle the fact that with many or continuous covariates, exact strata are empty.

**Stratification.** Cut $X$ into bins, take the difference in means inside each bin, and average with the bins' population shares. It is transparent and assumes no functional form, but it suffers from the curse of dimensionality (ten binary covariates give 1,024 cells) and from **residual confounding** when bins are wide enough that treated and control units inside one bin still differ.

**Regression adjustment.** Fit a model of the outcome given covariates, separately for each arm: $\hat\mu_1(x) \approx \mathbb{E}[Y \mid T = 1, x]$ and $\hat\mu_0(x) \approx \mathbb{E}[Y \mid T = 0, x]$. Predict both for every unit and average the difference:

$$
\widehat{\text{ATE}} = \frac{1}{n} \sum_{i=1}^n \bigl( \hat\mu_1(X_i) - \hat\mu_0(X_i) \bigr) .
$$

This fills in each unit's missing potential outcome with a model prediction. It is efficient and handles many covariates, but it is only as good as the model, and where treated and control units do not overlap in $X$ it silently extrapolates. The more familiar shortcut, one regression of $Y$ on $T$ and $X$ and reading the coefficient on $T$, is correct when the effect is the same for everyone. When effects vary, that coefficient is a weighted average of stratum effects with weights that favor strata where treatment is most evenly split, which is not the ATE.

**Matching.** For each treated unit, find the untreated unit (or few) with the closest covariates and use its outcome as the missing counterfactual. Averaging the differences over treated units estimates the ATT, because the comparison group is rebuilt to look like the treated group. Matching makes few modeling assumptions and makes poor overlap visible (you can see when the nearest match is far away), but closeness gets hard to define in many dimensions, and inexact matches leave bias.

```python
obs = simulate_users(40_000, seed=4)
obs_ate = (obs["y1"] - obs["y0"]).mean()
obs_att = (obs["y1"] - obs["y0"])[obs["t"] == 1].mean()
obs_naive = diff_in_means(obs["y"], obs["t"])
assert obs_naive - obs_ate > 2.0


def stratified_ate(y, t, strata):
    """Weight each stratum's difference in means by the stratum's share of all units."""
    total = 0.0
    for s in np.unique(strata):
        rows = strata == s
        total += rows.mean() * diff_in_means(y[rows], t[rows])
    return total


# Strata: subscriber flag crossed with 20 equal-count bins of engagement.
edges = np.quantile(obs["x1"], np.linspace(0, 1, 21)[1:-1])
strata = np.digitize(obs["x1"], edges) + 100 * obs["x2"]
est_strat = stratified_ate(obs["y"], obs["t"], strata)
assert abs(est_strat - obs_ate) < 0.1

# Too coarse a stratification leaves confounding inside each bin.
coarse = stratified_ate(obs["y"], obs["t"], obs["x2"])
assert coarse - obs_ate > 1.0


def fit_outcome_models(x, y, t):
    """One linear model per arm. Returns predictions (mu0, mu1) for EVERY unit."""
    design = np.column_stack([np.ones(len(y)), x])
    beta0 = np.linalg.lstsq(design[t == 0], y[t == 0], rcond=None)[0]
    beta1 = np.linalg.lstsq(design[t == 1], y[t == 1], rcond=None)[0]
    return design @ beta0, design @ beta1


x_obs = np.column_stack([obs["x1"], obs["x2"]])
mu0, mu1 = fit_outcome_models(x_obs, obs["y"], obs["t"])
est_reg = (mu1 - mu0).mean()
assert abs(est_reg - obs_ate) < 0.05
assert abs((mu1 - mu0)[obs["t"] == 1].mean() - obs_att) < 0.05     # same models give the ATT


def matched_att(x1, x2, y, t):
    """1-nearest-neighbor matching with replacement: exact on x2, closest on x1.

    O(n log n) time, O(n) space: sort the controls once, then binary-search per treated unit.
    """
    effects = []
    for flag in (0.0, 1.0):
        treated = (t == 1) & (x2 == flag)
        control = (t == 0) & (x2 == flag)
        order = np.argsort(x1[control])
        cx, cy = x1[control][order], y[control][order]
        pos = np.clip(np.searchsorted(cx, x1[treated]), 1, len(cx) - 1)
        left_closer = (x1[treated] - cx[pos - 1]) < (cx[pos] - x1[treated])
        match = np.where(left_closer, pos - 1, pos)
        effects.append(y[treated] - cy[match])
    return np.concatenate(effects).mean()


est_match = matched_att(obs["x1"], obs["x2"], obs["y"], obs["t"])
assert abs(est_match - obs_att) < 0.1
```

On this data the naive estimate is 4.92 against a true ATE of 2.40. Fine stratification gives 2.43, regression 2.40, and matching recovers the ATT of 2.50. Stratifying on the subscriber flag alone gives 4.49: engagement is still confounding inside each stratum.

All three worked because the simulation handed us every confounder. On real data, none of them can fix a confounder that was not measured, and no statistic computed from the data can confirm that none is missing. That is an assumption defended with domain knowledge, and it is the weak point of every method in this section and the next.

## Propensity scores

With many covariates, stratifying or matching on all of them is hopeless. The **propensity score** collapses them into one number:

$$
e(x) = P(T = 1 \mid X = x) ,
$$

the probability that a unit with covariates $x$ receives treatment. In a 50/50 experiment it is 0.5 for everyone. In observational data it is unknown and is estimated by a classifier that predicts treatment from covariates: logistic regression, or [gradient-boosted trees](./trees-and-ensembles) when the relationship is not linear.

### The balancing property

The key fact (due to Rosenbaum and Rubin) is that among units with the same propensity score, treatment is independent of the covariates: $T \perp X \mid e(X)$. The reason is short. Take units that share the value $e(X) = p$. For any covariate value $x$ in that group, $P(T = 1 \mid X = x) = e(x) = p$. So within the group, the chance of treatment is the same number $p$ whatever $x$ is, which is what independence means. Two users with very different covariates but the same propensity of 0.3 are, as far as treatment assignment is concerned, both people on whom a 30% coin was flipped.

The consequence: if $X$ is sufficient to remove confounding, then the single number $e(X)$ is also sufficient. You can stratify or match on the score instead of on the whole vector. The score is also a diagnostic. After adjusting, treated and control units should have matching covariate distributions, and checking this **covariate balance** (for example, standardized mean differences near zero) is how you judge a propensity model. Its job is to balance covariates, not to predict treatment as accurately as possible.

### Inverse propensity weighting

**Inverse propensity weighting** (IPW) skips the strata. It reweights the observed units so that each arm looks like the whole population. A treated unit that had only a 20% chance of being treated is a rare sighting of how such units respond to treatment, so it counts for $1 / 0.2 = 5$ units.

$$
\widehat{\text{ATE}}_{\text{IPW}} = \frac{1}{n} \sum_{i=1}^n \frac{T_i Y_i}{e(X_i)} - \frac{1}{n} \sum_{i=1}^n \frac{(1 - T_i) Y_i}{1 - e(X_i)} .
$$

**Why it is unbiased.** Take the first term. Since $T Y = T \, Y(1)$, condition on $X$ and use ignorability, which lets the expectation of the product split:

$$
\begin{aligned}
\mathbb{E}\!\left[ \frac{T \, Y}{e(X)} \right]
&= \mathbb{E}\!\left[ \frac{\mathbb{E}[T \, Y(1) \mid X]}{e(X)} \right]
 = \mathbb{E}\!\left[ \frac{\mathbb{E}[T \mid X] \; \mathbb{E}[Y(1) \mid X]}{e(X)} \right] \\
&= \mathbb{E}\!\left[ \frac{e(X) \; \mathbb{E}[Y(1) \mid X]}{e(X)} \right]
 = \mathbb{E}\bigl[ \mathbb{E}[Y(1) \mid X] \bigr] = \mathbb{E}[Y(1)] .
\end{aligned}
$$

The propensity cancels. The second term gives $\mathbb{E}[Y(0)]$ the same way, so the difference is the ATE. Two assumptions were used: ignorability (to split the product) and $e(X) > 0$ (to divide). This is the same trick as [importance sampling](../math/bayesian-inference#importance-sampling): we have samples drawn under one assignment rule and want an average under another, so each sample is weighted by the ratio of the two. It is also the correction used for position bias in [recommender systems](./recommender-systems#popularity-bias-and-feedback-loops) and for off-policy evaluation in [offline reinforcement learning](../reinforcement-learning/imitation-and-offline-rl).

### Overlap and extreme weights

The division requires **overlap**, also called **positivity**: $0 < e(x) < 1$ for every $x$ in the population. If some kind of user is always treated, there is no data on what they do untreated, and no reweighting can invent it. The effect for that region is not identified, and the honest options are to say so or to narrow the question to the region where both arms exist.

Near-violations are the practical problem. A propensity of 0.01 gives a weight of 100: one unit speaks for a hundred, and the estimate's variance is driven by a handful of such units. A useful summary is the **effective sample size** of the weights, $(\sum w_i)^2 / \sum w_i^2$, which equals the real count when weights are equal and collapses when a few dominate. Three standard remedies:

- **Self-normalization** (the Hajek estimator): divide each arm's weighted sum by the sum of its weights instead of by $n$. The weights in a sample never add up to exactly $n$, and normalizing removes that source of noise. It introduces a small bias that vanishes as $n$ grows and is nearly always worth it.
- **Clipping** (or trimming): cap propensities into a range such as $[0.05, 0.95]$, or drop units outside it. Variance falls, and bias appears, because the clipped weights no longer cancel the true propensities. Dropping units also changes the population the estimate describes.
- **Changing the target**: estimate the effect for the overlap population only, and report it as that.

```python
def fit_logistic(x, t, steps=25):
    """Logistic regression by Newton's method. Returns fitted probabilities."""
    design = np.column_stack([np.ones(len(t)), x])
    w = np.zeros(design.shape[1])
    for _ in range(steps):
        p = sigmoid(design @ w)
        gradient = design.T @ (t - p)
        hessian = (design * (p * (1 - p))[:, None]).T @ design
        w += np.linalg.solve(hessian, gradient)
    return sigmoid(design @ w)


e_hat = fit_logistic(x_obs, obs["t"])
assert np.abs(e_hat - obs["e"]).max() < 0.05          # the model is correctly specified here

# Balancing property: among units with (nearly) the same propensity, treated and control
# units have the same average engagement, although engagement itself was never matched.
raw_gap = obs["x1"][obs["t"] == 1].mean() - obs["x1"][obs["t"] == 0].mean()
ps_bin = np.digitize(e_hat, np.quantile(e_hat, np.linspace(0, 1, 51)[1:-1]))
gaps = []
for s in np.unique(ps_bin):
    rows = ps_bin == s
    gaps.append(diff_in_means(obs["x1"][rows], obs["t"][rows]))
assert raw_gap > 0.6 and abs(np.mean(gaps)) < 0.05


def ipw_ate(y, t, e):
    """Horvitz-Thompson form: divide by n."""
    return np.mean(t * y / e) - np.mean((1 - t) * y / (1 - e))


def ipw_ate_normalized(y, t, e):
    """Hajek form: divide each arm by the sum of its own weights."""
    w1, w0 = t / e, (1 - t) / (1 - e)
    return np.sum(w1 * y) / np.sum(w1) - np.sum(w0 * y) / np.sum(w0)


assert abs(ipw_ate(obs["y"], obs["t"], e_hat) - obs_ate) < 0.15
assert abs(ipw_ate_normalized(obs["y"], obs["t"], e_hat) - obs_ate) < 0.1


def ipw_replications(selection, reps=300, n=2_000, clip=None):
    """Sampling distribution of both IPW forms, using the TRUE propensities."""
    ht, hajek, ess = [], [], []
    for seed in range(reps):
        d = simulate_users(n, seed=1000 + seed, selection=selection)
        e = d["e"] if clip is None else np.clip(d["e"], clip, 1 - clip)
        ht.append(ipw_ate(d["y"], d["t"], e))
        hajek.append(ipw_ate_normalized(d["y"], d["t"], e))
        w = d["t"] / e                                   # weights in the treated arm
        ess.append(w.sum() ** 2 / (w ** 2).sum() / d["t"].sum())
    return np.array(ht), np.array(hajek), float(np.mean(ess))


ht, hajek, ess_good = ipw_replications(selection=1.0)
assert abs(ht.mean() - 2.4) < 0.1                 # unbiased: centered on the truth
assert hajek.std() < 0.5 * ht.std()               # self-normalizing cuts the variance

# Poor overlap: stronger selection pushes propensities toward 0 and 1.
ht_bad, hajek_bad, ess_bad = ipw_replications(selection=3.0)
assert ht_bad.std() > 2.5 * ht.std()              # a few huge weights dominate
assert ess_bad < 0.5 * ess_good                   # the effective sample shrinks

# Clipping propensities into [0.05, 0.95] buys variance with bias.
_, hajek_clip, _ = ipw_replications(selection=3.0, clip=0.05)
assert hajek_clip.std() < hajek_bad.std()
assert abs(hajek_clip.mean() - 2.4) > abs(hajek_bad.mean() - 2.4)
```

With good overlap, the plain estimator is centered on 2.4 with a standard deviation of about 0.62 across replications, and the self-normalized one cuts that to 0.19. With strong selection, the plain estimator's spread triples and the treated arm's effective sample size falls from about 79% of its units to about 21%. Clipping at 0.05 brings the spread down to 0.23 but moves the center from 2.4 to about 3.6: the clipped units were exactly the ones carrying the correction for confounding. Clipping is not free, and with poor overlap no setting of the threshold is right. The data do not contain the answer for the population you asked about.

### Doubly robust estimation

Regression adjustment is right if the outcome model is right. IPW is right if the propensity model is right. **Augmented IPW** (AIPW) combines them so that the estimate is right if **either** model is right:

$$
\widehat{\text{ATE}}_{\text{AIPW}} = \frac{1}{n} \sum_{i=1}^n \left[ \hat\mu_1(X_i) - \hat\mu_0(X_i)
+ \frac{T_i \bigl( Y_i - \hat\mu_1(X_i) \bigr)}{\hat e(X_i)}
- \frac{(1 - T_i) \bigl( Y_i - \hat\mu_0(X_i) \bigr)}{1 - \hat e(X_i)} \right] .
$$

Read it as the regression estimate plus an IPW estimate of **the regression's errors**. The first two terms are the outcome model's guess. The last two take the model's residuals on the units where the truth was observed and reweight them to the full population.

Why it gets two chances, for the treated half (the control half is symmetric):

- **Outcome model right, propensity wrong.** The residual $Y - \hat\mu_1(X)$ has mean zero given $X$ among the treated. Multiplying a mean-zero quantity by any function of $X$, even a wrong weight, still gives mean zero. The correction vanishes and the regression term, which is right, remains.
- **Propensity right, outcome model wrong.** Regroup the treated half as $\frac{T Y}{e(X)} + \hat\mu_1(X) \bigl( 1 - \frac{T}{e(X)} \bigr)$. The first piece is plain IPW, which is unbiased. In the second, $\mathbb{E}[T / e(X) \mid X] = 1$, so the bracket has mean zero given $X$ and the wrong model is multiplied away.

More precisely, the bias of AIPW is an average of the **product** of the two models' errors, $(\hat e - e)(\hat\mu - \mu)$. A product is small when either factor is small, and when both are moderately small the product is much smaller than either. That second property is why AIPW pairs well with flexible machine learning models, which converge slowly on their own. In that setting the nuisance models are fit on one part of the data and evaluated on another (**cross-fitting**) so that overfitting does not leak into the estimate.

```python
def aipw_ate(y, t, e, mu0, mu1):
    """Outcome-model prediction plus an inverse-propensity-weighted correction of its errors."""
    return np.mean(mu1 - mu0 + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e))


n_obs = len(obs["y"])
bad_e = np.full(n_obs, obs["t"].mean())                       # ignores the covariates
bad_mu0 = np.full(n_obs, obs["y"][obs["t"] == 0].mean())      # ignores the covariates
bad_mu1 = np.full(n_obs, obs["y"][obs["t"] == 1].mean())

both_right = aipw_ate(obs["y"], obs["t"], e_hat, mu0, mu1)
only_outcome_right = aipw_ate(obs["y"], obs["t"], bad_e, mu0, mu1)
only_propensity_right = aipw_ate(obs["y"], obs["t"], e_hat, bad_mu0, bad_mu1)
both_wrong = aipw_ate(obs["y"], obs["t"], bad_e, bad_mu0, bad_mu1)

assert abs(both_right - obs_ate) < 0.05
assert abs(only_outcome_right - obs_ate) < 0.05
assert abs(only_propensity_right - obs_ate) < 0.15
assert abs(both_wrong - obs_naive) < 1e-9           # no chances left: back to the naive answer
```

"Doubly robust" is a statement about model misspecification only. It gives no protection against an unmeasured confounder: if ignorability fails, both models are estimating the wrong thing and AIPW inherits the bias.

## Difference-in-differences

The methods so far require measuring every confounder. The next three get around that by exploiting some structure in how treatment came about. **Difference-in-differences** (DiD) uses time: a treated group and an untreated group, each observed before and after the treatment starts.

A chain changes its pricing in some stores. Average weekly orders per store:

| | Before | After | Change |
|---|---|---|---|
| Treated stores | 58.0 | 61.5 | +3.5 |
| Control stores | 50.0 | 51.5 | +1.5 |
| **Difference** | 8.0 | 10.0 | **+2.0** |

Two tempting comparisons are both wrong. Comparing the groups after the change (10.0) ignores that the treated stores were already bigger. Comparing the treated stores before and after (3.5) ignores that orders were rising everywhere. DiD subtracts one from the other:

$$
\widehat{\text{DiD}} = \bigl( \bar Y_{\text{treated, after}} - \bar Y_{\text{treated, before}} \bigr) - \bigl( \bar Y_{\text{control, after}} - \bar Y_{\text{control, before}} \bigr) = 3.5 - 1.5 = 2.0 .
$$

The first difference removes anything fixed about each group (location, size, clientele), measured or not. The second removes anything that changed over time for both groups (season, economy, a marketing push).

<figure>
<svg viewBox="0 0 360 220" width="360" role="img" aria-label="Difference-in-differences plot. Control stores rise from 50 to 51.5. Treated stores rise from 58 to 61.5. A dashed line shows the treated group following the control trend to 59.5; the gap between 61.5 and 59.5 is the estimated effect of 2.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M50 20 L50 190 L340 190"/>
    <path d="M100 158 L290 146"/>
    <path d="M100 94 L290 66"/>
    <path d="M100 94 L290 82" stroke-dasharray="5 4"/>
    <path d="M195 22 L195 190" stroke-dasharray="2 4" stroke-opacity="0.6"/>
    <path d="M296 66 L302 66 L302 82 L296 82"/>
  </g>
  <g fill="currentColor">
    <circle cx="100" cy="158" r="3.5"/><circle cx="290" cy="146" r="3.5"/>
    <circle cx="100" cy="94" r="3.5"/><circle cx="290" cy="66" r="3.5"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="195" y="14" text-anchor="middle">change ships</text>
    <text x="110" y="80">treated</text>
    <text x="110" y="176">control</text>
    <text x="202" y="108">if untreated (assumed)</text>
    <text x="308" y="78">DiD = 2</text>
    <text x="44" y="162" text-anchor="end">50</text>
    <text x="44" y="98" text-anchor="end">58</text>
    <text x="100" y="208" text-anchor="middle">before</text>
    <text x="290" y="208" text-anchor="middle">after</text>
  </g>
</svg>
<figcaption>Difference-in-differences. The dashed line is the assumption: without the change, treated stores would have moved in parallel with control stores. The effect is the gap between where the treated group ended up and where that line says it would have been.</figcaption>
</figure>

### The parallel-trends assumption

DiD rests on one assumption, **parallel trends**: had the treated group not been treated, its average outcome would have **changed** by the same amount as the control group's.

$$
\mathbb{E}[Y_{\text{after}}(0) - Y_{\text{before}}(0) \mid \text{treated}] = \mathbb{E}[Y_{\text{after}}(0) - Y_{\text{before}}(0) \mid \text{control}] .
$$

Under it, the control group's change stands in for the treated group's missing counterfactual change, and DiD equals the ATT. Notice what is and is not required. The groups may differ in **level** by any amount. They may not differ in **trend**. This is weaker than ignorability in one way (unmeasured fixed differences are fine) and it is still an untestable assumption about a counterfactual.

The assumption depends on the scale. If treated stores are bigger and everything grows 3%, the trends are parallel in logs and not in raw units. Choosing between levels and logs is choosing which parallel-trends assumption you believe.

### How it fails, and the event-study check

- **Different pre-existing trends.** Treated units were already growing faster (often the reason they were chosen).
- **Something else happened at the same time** to one group only: a competitor closed near the treated stores the same week.
- **Anticipation.** Units change behavior before the official start, contaminating the "before" period.
- **Composition changes.** The set of units in a group differs between periods (stores open and close).
- **Spillover.** Control stores lose customers to treated ones, so the control group is itself affected.
- **Staggered adoption.** When units adopt at different times and effects grow over time, the standard two-way fixed effects regression compares late adopters against already-treated early adopters and can give a misleading average. Estimators built for staggered timing exist, and the simple 2x2 logic should not be stretched over this case.

You cannot test parallel trends in the treatment period, but with several pre-periods you can check whether trends were parallel **before**. An **event study** estimates the treated-minus-control gap in every period relative to the last pre-treatment period. Before treatment those numbers should hover around zero with no slope. After, they trace out the effect over time. A visible pre-trend is strong evidence against the design. A flat pre-trend is supporting evidence, not proof: trends can diverge exactly when treatment starts.

```python
def simulate_did(n_per_group, seed, effect=2.0, extra_trend=0.0, periods=range(-4, 4)):
    """Weekly orders per store. Treated stores start the new pricing at period 0.

    Treated stores have a higher baseline (a level difference, which DiD allows).
    extra_trend is a per-period drift only they have (a trend difference, which it does not).
    Returns the mean outcome for each (group, period).
    """
    rng = np.random.default_rng(seed)
    means = {}
    for group, baseline in (("control", 50.0), ("treated", 58.0)):
        store_level = baseline + rng.normal(0, 5, n_per_group)
        for p in periods:
            y = store_level + 1.5 * p + rng.normal(0, 3, n_per_group)   # shared trend
            if group == "treated":
                y = y + extra_trend * p + (effect if p >= 0 else 0.0)
            means[(group, p)] = y.mean()
    return means


def did_2x2(means, pre=-1, post=0):
    treated_change = means[("treated", post)] - means[("treated", pre)]
    control_change = means[("control", post)] - means[("control", pre)]
    return treated_change - control_change


did = simulate_did(5_000, seed=5)
post_gap = did[("treated", 0)] - did[("control", 0)]             # compares different stores
before_after = did[("treated", 0)] - did[("treated", -1)]        # absorbs the shared trend
assert post_gap > 9.0 and before_after > 3.2                     # both far from 2.0
assert abs(did_2x2(did) - 2.0) < 0.3


def event_study(means, reference=-1):
    """Treated-minus-control gap in each period, relative to the gap in the reference period."""
    def gap(p):
        return means[("treated", p)] - means[("control", p)]

    return {p: gap(p) - gap(reference) for p in sorted({p for _, p in means})}


study = event_study(did)
assert all(abs(study[p]) < 0.4 for p in (-4, -3, -2))            # flat before: reassuring
assert all(abs(study[p] - 2.0) < 0.4 for p in (0, 1, 2, 3))      # a clean step after

# Break parallel trends: treated stores were already growing 0.8 per period faster.
drifting = simulate_did(5_000, seed=5, extra_trend=0.8)
assert abs(did_2x2(drifting) - 2.8) < 0.3                        # off by one period of drift
assert abs(did_2x2(drifting, pre=-4, post=3) - (2.0 + 0.8 * 7)) < 0.3   # and worse over 7 periods
drift_study = event_study(drifting)
assert drift_study[-4] < -2.0 and drift_study[-3] < -1.2         # the pre-period slope gives it away
```

## Instrumental variables

Sometimes the confounder cannot be measured and there is no before-and-after structure. An **instrumental variable** rescues the situation if you can find a source of variation in the treatment that is as good as random and affects the outcome **only through the treatment**.

<figure>
<svg viewBox="0 0 360 200" width="360" role="img" aria-label="Instrument DAG. Z points to T, T points to Y. An unobserved U points to both T and Y. There is no arrow from Z to Y and none between U and Z.">
  <defs><marker id="ah-ci-iv" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <circle cx="40" cy="110" r="16"/><circle cx="150" cy="110" r="16"/><circle cx="290" cy="110" r="16"/>
    <circle cx="220" cy="36" r="16" stroke-dasharray="4 3"/>
    <path d="M56 110 L132 110" marker-end="url(#ah-ci-iv)"/>
    <path d="M166 110 L272 110" marker-end="url(#ah-ci-iv)"/>
    <path d="M209 48 L163 97" marker-end="url(#ah-ci-iv)" stroke-dasharray="4 3"/>
    <path d="M231 48 L277 97" marker-end="url(#ah-ci-iv)" stroke-dasharray="4 3"/>
    <path d="M48 126 Q165 196 280 125" stroke-dasharray="2 4" stroke-opacity="0.6"/>
    <path d="M158 153 L172 167 M172 153 L158 167"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="14" text-anchor="middle">
    <text x="40" y="115">Z</text><text x="150" y="115">T</text><text x="290" y="115">Y</text><text x="220" y="41">U</text>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="94" y="101" text-anchor="middle">relevance</text>
    <text x="244" y="26">unobserved</text>
    <text x="165" y="190" text-anchor="middle">exclusion: no path from Z to Y except via T</text>
  </g>
</svg>
<figcaption>An instrument Z (for example a randomized nudge) moves the treatment T. The unobserved confounder U affects T and the outcome Y but has no link to Z. The crossed-out dotted path is the one that must not exist.</figcaption>
</figure>

A valid instrument $Z$ needs three things:

1. **Relevance.** $Z$ changes the treatment: $\operatorname{Cov}(Z, T) \ne 0$. This one can be checked from data.
2. **Independence.** $Z$ is as good as randomly assigned, so it shares no causes with $Y$. Guaranteed if you randomized $Z$ yourself.
3. **Exclusion.** $Z$ affects $Y$ only through $T$. No direct arrow and no other route. This cannot be checked from data and has to be argued.

### The Wald estimator

Take a binary instrument. Because $Z$ is as good as random, two effects are easy to estimate without bias by a simple difference in means: the effect of $Z$ on $Y$ (the **reduced form**, or **intent-to-treat** effect) and the effect of $Z$ on $T$ (the **first stage**). By exclusion, all of the first one happens through the second. So divide:

$$
\hat\tau_{\text{Wald}} = \frac{\mathbb{E}[Y \mid Z = 1] - \mathbb{E}[Y \mid Z = 0]}{\mathbb{E}[T \mid Z = 1] - \mathbb{E}[T \mid Z = 0]} = \frac{\operatorname{Cov}(Z, Y)}{\operatorname{Cov}(Z, T)} .
$$

If a nudge raises adoption by 40 percentage points and raises average spend by 1.20, then the spend change per adopter moved is $1.20 / 0.40 = 3.00$.

**Two-stage least squares** (2SLS) is the same idea in regression form, and it extends to continuous instruments, several instruments and added covariates. Stage one regresses $T$ on $Z$ and keeps the fitted values $\hat T$, which contain only the part of the treatment's variation that the instrument produced. Stage two regresses $Y$ on $\hat T$. With one binary instrument and no covariates, 2SLS equals the Wald ratio exactly. One practical warning: running the two stages by hand gives the right coefficient and the **wrong standard error**, because stage two does not know $\hat T$ was estimated. Proper 2SLS software corrects this.

### LATE and compliers

Whose effect is that 3.00? With a binary instrument and treatment, sort units by how they would respond to the instrument:

| Type | $T$ if $Z = 0$ | $T$ if $Z = 1$ |
|---|---|---|
| Never-taker | 0 | 0 |
| Complier | 0 | 1 |
| Always-taker | 1 | 1 |
| Defier | 1 | 0 |

Assume there are no defiers (**monotonicity**: the nudge never makes anyone less likely to adopt). Always-takers and never-takers do the same thing whatever $Z$ is, so by exclusion their outcomes do not move with $Z$, and they contribute zero to the numerator. The whole intent-to-treat effect comes from compliers:

$$
\text{ITT} = P(\text{complier}) \times \mathbb{E}[Y(1) - Y(0) \mid \text{complier}] ,
$$

and the first stage is exactly $P(\text{complier})$. Their ratio is the **local average treatment effect** (LATE): the average effect among compliers. It is not the ATE, and it is not the ATT. Compliers are the people whose behavior the instrument can change, and you cannot point at them individually: a treated unit with $Z = 1$ might be a complier or an always-taker. A different instrument has different compliers and can give a different, equally valid, answer.

### Weak instruments

The first stage sits in the denominator, which has two consequences when it is small. First, noise: dividing by an estimate near zero makes the ratio swing wildly, and its sampling distribution has heavy tails, so the usual confidence intervals mislead. Second, fragility: any small violation of exclusion or independence, a direct effect of size $\delta$, creates a bias of $\delta$ divided by the first stage. A tiny flaw over a tiny denominator is a large error. The conventional check is the first-stage F statistic, with values under about 10 treated as a warning sign.

### Encouragement designs

In a tech product, instruments are often things you build. You cannot force users to enable a feature, link a bank account or join a loyalty program, and those who do are self-selected. You can randomize an **encouragement**: a notification, a banner, a default setting, a small incentive. The random encouragement is $Z$, actual adoption is $T$. The plain A/B comparison of the two arms gives the intent-to-treat effect of the nudge, and dividing by the adoption lift gives the effect of the feature on users who adopt because of the nudge. The exclusion restriction is the part to worry about: a notification might bring users back to the app and raise the outcome whether or not they adopt.

A/B tests with **noncompliance** are the same structure: assignment is the instrument for actual exposure. Past experiments can also serve as instruments. A stack of old tests that each nudged some intermediate metric (say, page load time) at random can be used to estimate that metric's effect on a long-term outcome.

```python
def simulate_encouragement(n, seed, first_stage=0.4):
    """Half the users get a push notification (z) nudging them to enable a feature (t).

    Motivation u is unobserved: it raises both adoption and the outcome.
    Types: always-takers enable it regardless, compliers only if nudged, never-takers never.
    The effect is 3.0 for compliers and 1.0 for always-takers.
    """
    rng = np.random.default_rng(seed)
    u = rng.normal(size=n)
    z = (rng.random(n) < 0.5).astype(float)
    always = u > 1.0                                    # the most motivated 16%
    complier = ~always & (rng.random(n) < first_stage / (1 - always.mean()))
    t = (always | (complier & (z == 1))).astype(float)
    effect = np.where(complier, 3.0, 1.0)
    y = 5 + 2 * u + effect * t + rng.normal(size=n)     # z appears nowhere: exclusion holds
    return {"z": z, "t": t, "y": y, "complier": complier}


def wald(y, t, z):
    """(effect of z on y) / (effect of z on t)."""
    return diff_in_means(y, z) / diff_in_means(t, z)


def two_stage_least_squares(y, t, z):
    """Stage 1: predict t from z. Stage 2: regress y on the prediction."""
    stage_one = ols([z], t)
    t_hat = stage_one[0] + stage_one[1] * z
    return ols([t_hat], y)[1]


iv = simulate_encouragement(200_000, seed=6)
iv_naive = diff_in_means(iv["y"], iv["t"])
assert iv_naive > 3.5                                    # motivated users adopt AND spend more
itt = diff_in_means(iv["y"], iv["z"])                    # intent-to-treat: effect of the nudge
first = diff_in_means(iv["t"], iv["z"])                  # share of compliers
assert abs(first - 0.4) < 0.01 and abs(itt - 1.2) < 0.05
late = wald(iv["y"], iv["t"], iv["z"])
assert abs(late - 3.0) < 0.1                             # the compliers' effect ...
assert abs(two_stage_least_squares(iv["y"], iv["t"], iv["z"]) - late) < 1e-8
ate_all = np.where(iv["complier"], 3.0, 1.0).mean()      # ... which is not the population ATE
assert abs(ate_all - 1.8) < 0.01


def wald_spread(first_stage, n=2_000, reps=400):
    estimates = []
    for seed in range(reps):
        d = simulate_encouragement(n, seed=2000 + seed, first_stage=first_stage)
        estimates.append(wald(d["y"], d["t"], d["z"]))
    q25, q50, q75 = np.quantile(estimates, [0.25, 0.5, 0.75])
    return q50, q75 - q25


median_strong, iqr_strong = wald_spread(first_stage=0.4)
median_weak, iqr_weak = wald_spread(first_stage=0.02)
assert abs(median_strong - 3.0) < 0.1 and iqr_strong < 0.5
assert iqr_weak > 10 * iqr_strong                        # dividing by a number near zero
```

The naive comparison says 3.71. The instrument recovers 2.99 for compliers, while the population-wide effect is 1.80. None of these three numbers is the effect on always-takers (1.0), which this instrument cannot see at all. With a 2-point first stage, the interquartile range of the estimate across replications is over twenty times wider than with a 40-point first stage.

## Regression discontinuity and synthetic control

**Regression discontinuity** (RDD) applies when treatment is assigned by a threshold on a continuous score: free shipping for orders over 50, a loyalty tier at 1,000 points, a credit line above a risk score cutoff. Units just below and just above the cutoff are nearly identical in everything except treatment, so the jump in the outcome at the cutoff estimates the effect. In practice you fit a regression line on each side within a narrow window (the **bandwidth**) and measure the gap where they meet. The assumption is **continuity**: potential outcomes vary smoothly through the cutoff, so nothing else changes there and units cannot precisely manipulate their score to land on one side. A pile-up of units just above the threshold is the warning sign. The estimate is local to units at the cutoff and says little about units far from it, and the bandwidth is a bias-variance choice: narrow windows are more credible and noisier.

**Synthetic control** applies when one unit (a country, a city, a large market) gets the treatment and a handful of others do not. No single untreated unit is a good comparison, so you build one: a weighted average of the untreated units, with non-negative weights summing to one, chosen so that the blend tracks the treated unit's outcome closely over a long pre-treatment period. After treatment, the gap between the real unit and its synthetic twin estimates the effect. It is a data-driven cousin of difference-in-differences that relaxes parallel trends to "some fixed combination of the others would have kept tracking it". With one treated unit there is no conventional standard error. Inference uses **placebo tests**: pretend each untreated unit was the treated one, rerun the method, and ask whether the real gap stands out from the placebo gaps. It needs a long, well-fit pre-period, and it fails if the donor units are affected by the treatment or hit by their own shocks. The forecasting ideas in [time series](./time-series) are closely related.

## Getting more from randomized experiments

When you can randomize, do. Then the questions change from "is this biased?" to "is this precise enough, and am I measuring the right thing?".

### Variance reduction with CUPED

The sample size formula in [Statistics](../math/statistics#a-b-testing) says the users needed are proportional to $\sigma^2 / \delta^2$. You cannot change the effect $\delta$, and waiting for more users is slow. The other lever is $\sigma^2$, the variance of the metric.

Most of the variance in a metric like weekly spend has nothing to do with the experiment. Some users are heavy spenders and some are not, and that was true before the test began. **CUPED** (controlled-experiment using pre-experiment data) removes the part of each user's outcome that could have been predicted from their own history.

Let $Y$ be the metric during the experiment and $X$ a covariate measured **before** assignment, typically the same metric over the previous weeks. Define the adjusted metric

$$
Y^{\text{cv}} = Y - \theta \, (X - \bar X) ,
$$

and compare the arms on $Y^{\text{cv}}$ instead of $Y$.

**It is still unbiased, for any** $\theta$. $X$ was measured before the coin flip, so randomization makes its expected value identical in both arms. Subtracting $\theta (X - \bar X)$ from everyone shifts both arm means by amounts whose expected difference is zero. The estimated effect has the same expectation as before.

**The best** $\theta$. Choose $\theta$ to minimize the variance of the adjusted metric:

$$
\operatorname{Var}(Y - \theta X) = \operatorname{Var}(Y) - 2 \theta \operatorname{Cov}(Y, X) + \theta^2 \operatorname{Var}(X) .
$$

This is a parabola in $\theta$. Setting the derivative $-2 \operatorname{Cov}(Y, X) + 2 \theta \operatorname{Var}(X)$ to zero gives

$$
\theta^{*} = \frac{\operatorname{Cov}(Y, X)}{\operatorname{Var}(X)} ,
$$

which is the slope of the regression of $Y$ on $X$. Substituting back:

$$
\operatorname{Var}(Y^{\text{cv}}) = \operatorname{Var}(Y) - \frac{\operatorname{Cov}(Y, X)^2}{\operatorname{Var}(X)} = \operatorname{Var}(Y) \, (1 - \rho^2) ,
$$

where $\rho$ is the correlation between $Y$ and $X$. The variance drops by the factor $1 - \rho^2$. With $\rho = 0.8$, the variance falls to 36% of what it was, which is the same as running the test with $1 / 0.36 \approx 2.8$ times the traffic, or reaching the same precision in 36% of the time. With $\rho = 0.3$ the saving is only 9%, so the method lives or dies on how predictable the metric is from history.

Details that matter:

- **The covariate must be pre-treatment.** Anything measured after assignment can be affected by the treatment, and adjusting for it is the mediator mistake from earlier, now inside your experiment platform.
- **Estimate one** $\theta$ **from both arms pooled.** Separate values per arm amount to a different (interaction) model.
- **New users have no history.** Give them a covariate of zero plus an indicator, or use signup-time attributes. The gain is concentrated in returning users.
- **CUPED is regression adjustment.** It is the same as regressing $Y$ on the treatment indicator and $X$. Adding more pre-treatment covariates, or replacing $X$ with a machine learning prediction of $Y$ made from pre-experiment features, is the natural extension.

```python
def simulate_ab(n, seed, effect=0.5, rho=0.8):
    """Randomized test. pre = the same metric measured before the experiment."""
    rng = np.random.default_rng(seed)
    pre = rng.normal(20, 5, n)
    noise_sd = 5 * math.sqrt(1 - rho ** 2) / rho          # makes corr(pre, y) equal rho
    t = (rng.random(n) < 0.5).astype(float)
    y = pre + rng.normal(0, noise_sd, n) + effect * t
    return pre, t, y


def cuped_adjust(y, pre):
    theta = np.cov(y, pre)[0, 1] / pre.var(ddof=1)
    return y - theta * (pre - pre.mean()), theta


pre, t_ab, y_ab = simulate_ab(100_000, seed=7)
y_cuped, theta = cuped_adjust(y_ab, pre)
rho_hat = corr(y_ab, pre)
assert abs(rho_hat - 0.8) < 0.01
assert abs(y_cuped.var() / y_ab.var() - (1 - rho_hat ** 2)) < 0.005   # variance x (1 - rho^2)
assert abs(y_cuped.mean() - y_ab.mean()) < 1e-9                       # the mean is untouched

# Across many small experiments: same center, much tighter spread.
plain, adjusted = [], []
for seed in range(1500):
    pre_s, t_s, y_s = simulate_ab(1_000, seed=3000 + seed)
    plain.append(diff_in_means(y_s, t_s))
    adjusted.append(diff_in_means(cuped_adjust(y_s, pre_s)[0], t_s))
plain, adjusted = np.array(plain), np.array(adjusted)
assert abs(plain.mean() - 0.5) < 0.05 and abs(adjusted.mean() - 0.5) < 0.05
assert abs(adjusted.var() / plain.var() - (1 - 0.8 ** 2)) < 0.05      # 0.36: like 2.8x the traffic
```

### Stratification and post-stratification

The same idea works with a categorical covariate. If outcomes differ a lot between platforms or countries, part of the noise in a difference in means comes from the two arms happening to get slightly different mixes.

- **Stratified randomization** (blocking) fixes the mix by design: randomize separately within each stratum so both arms get exactly the same share of each.
- **Post-stratification** fixes it in analysis: after an ordinary randomized test, compute the difference in means inside each stratum and combine them with the strata's known population shares. This is the `stratified_ate` function from earlier, applied to an experiment.

Both remove the between-strata part of the variance and keep the within-strata part. With large samples they are nearly equally good, because randomization already makes the mixes close. Blocking matters most in small experiments, such as tests with a few dozen cities or stores. The strata must be defined by pre-treatment variables, for the usual reason.

### Ratio metrics and the delta method

Many metrics are ratios of two sums: click-through rate (clicks over page views), revenue per session, average order value. If users are randomized and the metric's denominator is something users have many of, the page views are **not independent observations**. One user contributes several, and they share that user's habits. Treating page views as the sample size understates the variance, sometimes badly, and produces false positives. This is the "wrong unit of analysis" pitfall in concrete form.

The fix keeps the user as the unit. Let user $i$ contribute a numerator $N_i$ (clicks) and a denominator $D_i$ (views). The metric is $R = \bar N / \bar D$, a ratio of two per-user averages, each of which is approximately normal. The **delta method** approximates the variance of a smooth function of averages by linearizing it. A first-order expansion around the true means $(\mu_N, \mu_D)$ gives

$$
\frac{\bar N}{\bar D} - \frac{\mu_N}{\mu_D} \approx \frac{1}{\mu_D} \bigl( \bar N - R \, \bar D \bigr) ,
$$

so the ratio behaves like the average of the per-user quantity $(N_i - R \, D_i) / \mu_D$, and

$$
\operatorname{Var}(R) \approx \frac{1}{n \, \mu_D^2} \left( \sigma_N^2 - 2 R \, \sigma_{ND} + R^2 \sigma_D^2 \right) ,
$$

with $n$ the number of users and $\sigma_{ND}$ the covariance of $N_i$ and $D_i$. Compute this for each arm, add the two variances, and run the usual z-test on the difference of ratios. The [bootstrap](../math/statistics#the-bootstrap), resampling **users** rather than page views, gives the same answer at more computational cost.

```python
def ratio_and_delta_se(num, den):
    """Ratio of sums for per-user (numerator, denominator) pairs, with its delta-method SE."""
    n = len(num)
    r = num.sum() / den.sum()
    var_n, var_d = num.var(ddof=1), den.var(ddof=1)
    cov_nd = np.cov(num, den)[0, 1]
    var_r = (var_n - 2 * r * cov_nd + r ** 2 * var_d) / (n * den.mean() ** 2)
    return r, math.sqrt(var_r)


def simulate_ctr_users(n_users, rng):
    """Each user has their own click rate and their own number of page views."""
    views = 1 + rng.poisson(8, n_users) + (rng.random(n_users) < 0.1) * rng.poisson(60, n_users)
    user_rate = rng.beta(2, 18, n_users)                 # mean 0.10, varies a lot by user
    clicks = rng.binomial(views, user_rate)
    return clicks.astype(float), views.astype(float)


rng = np.random.default_rng(8)
ratios, delta_ses, naive_ses = [], [], []
for _ in range(400):
    clicks, views = simulate_ctr_users(2_000, rng)
    r, se = ratio_and_delta_se(clicks, views)
    ratios.append(r)
    delta_ses.append(se)
    naive_ses.append(math.sqrt(r * (1 - r) / views.sum()))   # pretends page views are i.i.d.
true_se = np.std(ratios)
assert abs(np.mean(delta_ses) / true_se - 1) < 0.1       # delta method matches the real spread
assert np.mean(naive_ses) < 0.7 * true_se                # the page-view formula is too small
```

Here the page-view formula reports a standard error about 63% of the true one. A test that believes it will call noise significant far more often than 5% of the time.

### Sequential testing and peeking

The [A/B testing section of Statistics](../math/statistics#a-b-testing) shows by simulation that stopping the first time $p < 0.05$ inflates false positives, and the [Bayesian section](../math/bayesian-inference#bayesian-a-b-testing) shows that a posterior threshold checked daily has the same problem. The cure is not to forbid looking. It is to use a procedure designed for repeated looks. Two families are in common use:

- **Group sequential tests** plan a fixed number of interim looks and spend the 5% error budget across them with an **alpha spending function**. O'Brien-Fleming style boundaries demand overwhelming evidence early and leave the final look almost at the usual threshold. Pocock style boundaries use the same stricter threshold at every look.
- **Always-valid inference** (the mixture sequential probability ratio test and confidence sequences) produces p-values and intervals that remain valid at every moment, however often you check and whenever you stop.

Both pay for the flexibility with some power: for the same data at the planned end, the intervals are somewhat wider than a fixed-horizon test's. What you get in return is the ability to stop early on a large effect or a harmful one. A separate question from when to stop is how to allocate traffic while learning, which is the subject of [bandits](../reinforcement-learning/bandits).

### Heterogeneous effects and uplift modeling

The ATE can hide a lot. A change that helps new users and hurts power users may average to zero. The **CATE** $\tau(x)$ describes how the effect varies with user features, and estimating it from a randomized experiment is called **uplift modeling**.

The motivating use is targeting an intervention that costs something, such as a discount. A churn model ranks users by how likely they are to leave. That is the wrong ranking: what matters is how much the discount **changes** their behavior. Users split into four groups: **persuadables** (stay only if treated), **sure things** (stay either way), **lost causes** (leave either way) and **sleeping dogs** (leave only if treated, for example because the email reminds them to cancel). Only persuadables are worth the discount, and a churn model targets lost causes and sleeping dogs along with them.

The simplest estimators reuse regression adjustment. A **T-learner** fits one outcome model on treated users and one on control users and subtracts the predictions, exactly as `fit_outcome_models` did above. An **S-learner** fits one model with treatment as a feature. More refined versions (X-learner, R-learner, causal forests) are designed to cope with the fact that the effect is usually a small difference between two large, noisy predictions.

Two cautions. First, **no individual effect is ever observed**, so an uplift model cannot be scored with ordinary accuracy metrics. It is evaluated in aggregate on held-out randomized data: sort users by predicted uplift, and check that the measured treatment-control difference really is larger in the top-ranked groups (the uplift or Qini curve). Second, searching through dozens of segments for one with a significant effect is a multiple comparisons problem. Segments found that way are hypotheses to confirm in a new experiment.

### Sample ratio mismatch

A **sample ratio mismatch** (SRM) is when the observed split between arms differs from the designed split by more than chance allows. It is the single most useful automated check on an experiment, because it tests the one thing the whole analysis depends on: that the groups being compared are the randomized groups.

The test is a chi-square goodness-of-fit test on the counts. With a designed 50/50 split, 5,020 versus 4,980 users is ordinary noise. The same proportions on a million users, 502,000 versus 498,000, have a p-value around $6 \times 10^{-5}$. Because the check runs on every experiment, a strict threshold such as $p < 0.001$ is typical.

```python
def srm_p_value(n_control, n_treatment, expected_treatment_share=0.5):
    """Chi-square goodness-of-fit test with 1 degree of freedom."""
    total = n_control + n_treatment
    exp_t = total * expected_treatment_share
    exp_c = total - exp_t
    chi2 = (n_treatment - exp_t) ** 2 / exp_t + (n_control - exp_c) ** 2 / exp_c
    return math.erfc(math.sqrt(chi2 / 2))        # P(chi-square with 1 df > chi2)


assert srm_p_value(5_020, 4_980) > 0.5           # 50.2 / 49.8 of 10,000: ordinary noise
assert srm_p_value(502_000, 498_000) < 1e-4      # the same ratio on a million users: a bug
```

An SRM means users are missing from one arm for a reason connected to the treatment, which is selection bias, the collider problem again. Typical causes: the treatment crashes or slows the page so fewer treated users get logged; a redirect loses some users; bot filtering removes users differently by arm; the analysis is restricted to users who triggered something the treatment influences; assignment starts at different times in each arm. When an SRM fires, the effect estimates are not to be trusted or patched. Find the cause.

### Novelty and primacy effects

An experiment measures the effect during its own window, and the first days are not always representative. A **novelty effect** is an early boost that fades: users click a new button because it is new. A **primacy effect** (or change aversion) is the opposite: experienced users are slowed by a change at first and recover as they learn it.

To detect either, plot the treatment effect by day since each user's **first exposure** (not by calendar day, which mixes cohorts) and look for a trend. Compare the effect in new users, who have no habits to disturb, with the effect in existing users. A persistent difference suggests the existing-user effect is transitional. For decisions that depend on long-run behavior, run longer, and keep a small **holdback** group on the old experience after launch so the long-term effect can still be measured. Outcomes that take a long time to arrive need the same care as the label delays discussed for fraud in [ML system design cases](../system-design/ml-design-cases#case-3-fraud-detection): a metric that looks settled may simply not have reported yet.

## Network effects and interference

Everything so far assumed that one unit's outcome depends only on its own treatment. That assumption has a name, **SUTVA** (the stable unit treatment value assumption), and it has two parts: there is one version of the treatment, and there is **no interference** between units. The notation $Y_i(1), Y_i(0)$ quietly assumed it, since it gives each unit only two potential outcomes. With interference, unit $i$'s outcome depends on the whole assignment vector, and "the" effect needs redefining. The usual target becomes the **global treatment effect**: the difference between everyone treated and no one treated, which is what a launch decision needs.

### Why it breaks

**Marketplaces.** Riders and drivers, buyers and sellers, advertisers and ad slots share a limited resource. Give treated riders a feature that makes them request more rides, and they take drivers that control riders would have had. The treated arm goes up and the control arm goes **down**, so the difference between arms overstates what would happen at full launch, where there is nobody left to take supply from. Competition for a shared budget or inventory generally biases user-level tests **away from zero**.

**Social products.** If a treated user sends more messages, their untreated friends receive more and respond more. The control group gets a partial dose of the treatment, and the difference between arms **understates** the full-launch effect. Positive spillover generally biases toward zero.

**Shared systems.** Two ranking models that train on each other's logged data, or arms that share a cache or a rate limit, interfere through the infrastructure.

### Designs that contain interference

The fix is to randomize at a level where interference stays inside a unit.

- **Cluster randomization.** Randomize groups (cities, schools, communities in a social graph, sellers together with their buyers) so that most interactions happen within one arm. The cost is precision: the effective sample size is closer to the number of clusters than the number of users. With clusters of size $m$ and intra-cluster correlation $\rho$, the variance is inflated by the **design effect** $1 + (m - 1) \rho$. With $m = 1{,}000$ and $\rho = 0.05$ that is about 51, so 100,000 users in 100 clusters carry the information of roughly 2,000 independent users. Analysis must be done at the cluster level or with cluster-robust standard errors.
- **Switchback experiments.** When the whole market is one connected unit, randomize **time**: the entire market alternates between treatment and control in windows (for example every 30 minutes, with the order randomized). Every unit experiences both conditions, so market-level differences cancel. The risk is **carryover**: the state left by one window (drivers repositioned, queues built up) leaks into the next. Longer windows and discarding a burn-in period after each switch reduce that bias, at the price of fewer effective observations.
- **Geo experiments.** Randomize regions. This is standard for marketing spend, where the treatment cannot be delivered per user at all. There are few regions and they differ a lot, so designs use matched pairs, and analysis leans on pre-period data through difference-in-differences or synthetic control.

| Design | What it removes | What it costs |
|---|---|---|
| User-level A/B | Nothing: biased under interference | Lowest variance |
| Graph or market clusters | Interference within clusters | Variance grows by the design effect; leakage between clusters remains |
| Switchback | Interference across users in a market | Carryover bias; time windows are the sample size |
| Geo | Interference within regions | Few, dissimilar units; low power; cross-region leakage |

In every row the trade is the same: bigger randomization units mean less bias from interference and more variance. The simulation shows the bias side in a toy ride marketplace where supply can cover 52% of riders, control riders request with probability 0.5 and treated riders with probability 0.6.

```python
def marketplace_rides(treated, rng, supply_ratio=0.52):
    """One market, one hour. Riders request with prob 0.5 (control) or 0.6 (treated).
    Drivers can serve only supply_ratio * riders trips; requests are filled at random."""
    n = len(treated)
    requests = rng.random(n) < np.where(treated, 0.6, 0.5)
    capacity = int(supply_ratio * n)
    asked = np.flatnonzero(requests)
    served = np.zeros(n, dtype=bool)
    served[rng.permutation(asked)[:capacity]] = True
    return served


rng = np.random.default_rng(9)
n_riders, n_markets = 1_000, 400
everyone = np.mean([marketplace_rides(np.ones(n_riders, bool), rng).mean() for _ in range(200)])
no_one = np.mean([marketplace_rides(np.zeros(n_riders, bool), rng).mean() for _ in range(200)])
global_effect = everyone - no_one                 # what launching to all riders would do
assert abs(global_effect - 0.02) < 0.005          # supply caps the gain at 0.52 - 0.50

# Rider-level A/B test inside each market: treated riders take trips from control riders.
user_level = []
for _ in range(n_markets):
    treated = rng.random(n_riders) < 0.5
    served = marketplace_rides(treated, rng)
    user_level.append(served[treated].mean() - served[~treated].mean())
assert np.mean(user_level) > 4 * global_effect    # about 0.093: a large overstatement

# Market-level (cluster) randomization: whole markets are treated or not.
market_treated = rng.random(n_markets) < 0.5
market_rate = np.array([
    marketplace_rides(np.full(n_riders, flag), rng).mean() for flag in market_treated
])
cluster_estimate = diff_in_means(market_rate, market_treated.astype(float))
assert abs(cluster_estimate - global_effect) < 0.005
```

The rider-level test reports a lift of about 9.3 points in rides per rider. Launching to everyone delivers 2. The test was internally valid: treated riders really did get more rides than control riders. It answered a question nobody asked, which is how riders fare when competing against untreated riders for the same drivers.

A related design, for a different problem: **interleaving**, described in [ML system design cases](../system-design/ml-design-cases#case-1-search-ranking), compares two rankers within a single user's result list. It is a within-unit design that gains a great deal of sensitivity by removing between-user variance, and it measures preference between rankers, not the size of the effect on a business metric.

## Which method when

Every method buys identification with an assumption. The useful habit is to name the assumption before trusting the number.

| Situation | Method | What it rests on |
|---|---|---|
| You control assignment | Randomized A/B test | Randomization done correctly; no interference |
| Randomized, but noisy | CUPED, stratification | Covariates measured before assignment |
| Randomized, users interact | Cluster, switchback or geo design | Interference contained in the unit; limited carryover |
| Cannot force treatment, can nudge | Encouragement design with IV | Exclusion and monotonicity; gives LATE for compliers |
| Not randomized, confounders measured | Regression, matching, IPW, AIPW | No unmeasured confounding; overlap |
| Groups observed before and after | Difference-in-differences | Parallel trends; no simultaneous shock |
| Treatment set by a cutoff | Regression discontinuity | Continuity at the cutoff; no manipulation |
| A natural source of random variation | Instrumental variables | Relevance, independence, exclusion |
| One treated unit, a few untreated | Synthetic control | A donor blend that tracks the pre-period keeps tracking |

Roughly, credibility falls as you move from assumptions you enforce by design (randomization) to assumptions you can partly check (pre-trends, balance, density at a cutoff) to assumptions you can only argue (no unmeasured confounders, exclusion). When the stakes justify it, estimate the same effect two ways that rest on different assumptions. Agreement is not proof, but disagreement is information.

Observational estimates also benefit from stress tests. A **placebo outcome** is something the treatment cannot possibly affect (last month's spend): a nonzero "effect" on it reveals confounding. A **placebo treatment** date or group should show no effect. A **sensitivity analysis** asks how strong an unmeasured confounder would have to be to explain the result away.

## Common traps

- **Treating a predictive model's feature importance or coefficient as an effect.** A model can rely on a feature that has no causal role. See the omitted variable discussion in [linear models](./linear-models).
- **Controlling for everything available.** Adjusting for a mediator removes part of the effect, and adjusting for a collider creates bias from nothing. Adjust for pre-treatment variables only.
- **Filtering on a post-treatment event.** "Among users who opened the email" or "among users who stayed" conditions on a collider even though no regression is involved.
- **Trusting the pooled table, or the stratified table, without a causal story.** Simpson's paradox is resolved by the graph, not by the numbers.
- **Ignoring overlap.** If some kinds of unit are always or never treated, the estimate for them is extrapolation. Look at the propensity distributions in each arm.
- **Judging a propensity model by its AUC.** Its job is covariate balance. A near-perfect classifier means there is almost no overlap, which is bad news.
- **Believing "doubly robust" covers unmeasured confounding.** It covers a wrong model, not a missing variable.
- **Running difference-in-differences without looking at pre-trends**, or on a scale (levels versus logs) chosen for convenience.
- **Reporting a LATE as the effect for everyone.** It is the effect on compliers for that particular instrument.
- **Using a weak instrument.** A tiny first stage makes the estimate noisy and magnifies any exclusion violation.
- **Running the two stages of 2SLS by hand** and reporting the second stage's standard errors.
- **CUPED with a covariate measured after assignment.** That turns a valid experiment into a biased one.
- **Analyzing ratio metrics as if each page view were independent.** The unit of analysis has to match the unit of randomization.
- **Ignoring a sample ratio mismatch** because the metric movement looks plausible.
- **User-level randomization in a marketplace or social product**, then reading the difference as the launch effect.
- **Analyzing a cluster-randomized test at the user level**, which understates the variance by the design effect.

## Explain it simply

Suppose you want to know whether a fertilizer makes plants grow taller. You could compare the gardens that use it with the gardens that do not, but the people who buy fertilizer are also the people who water every day and have the sunniest plots. Their plants would be taller anyway. What you really want is to see each plant twice, once with fertilizer and once without, and you never can. Every method in this chapter is a way of making a fair comparison despite that.

The best way is to flip a coin for each pot. The coin does not know which pots get more sun, so the two groups come out alike in everything except the fertilizer. When you cannot flip a coin, you look for the next best thing: compare only pots with the same sun and water (adjustment); reweight the pots so both groups have the same mix (propensity scores); compare how much each group grew rather than how tall it is (difference-in-differences); find something random that pushed some gardeners to use fertilizer, like a coupon in the mail (an instrument); or compare pots just on either side of an arbitrary rule (discontinuity). Each one works only if a specific thing is true, and the craft is saying that thing out loud and asking whether you believe it. Even with a coin there is work left: measure each pot before you start so you can subtract what you already knew (CUPED), and be careful if the pots share one watering can, because then giving more to one takes from another (interference).

## Practice questions

1. State the fundamental problem of causal inference, and explain why it means individual treatment effects cannot be computed even with unlimited data.
2. Write the naive difference in means as the ATT plus a second term. Name that term and explain why randomization makes it zero.
3. In the Simpson table, the new page wins on each device and loses overall. Explain how that happens, and say under what causal structure the pooled number would be the right one to use.
4. For each of the three junctions (chain, fork, collider), say whether the two end variables are associated, and what conditioning on the middle variable does.
5. An analyst studying whether a feature raises revenue adds "number of sessions after the feature launched" as a control. Why is that a mistake even if the feature was randomized?
6. Show that $\mathbb{E}[T Y / e(X)] = \mathbb{E}[Y(1)]$, and identify where each of the two key assumptions is used.
7. A propensity model gives some treated users $\hat e = 0.999$ and some control users $\hat e = 0.001$. What does this tell you, and what are your options?
8. Explain in words why AIPW is consistent if the outcome model is right and the propensity model is wrong.
9. Treated stores average 40 before and 49 after. Control stores average 30 before and 34 after. Compute the difference-in-differences estimate, state the assumption behind it, and describe a check.
10. A randomized banner raises feature adoption from 10% to 30% and raises average weekly spend from 20.00 to 21.00. Compute the Wald estimate, and say precisely whose effect it is.
11. Derive the variance-minimizing $\theta$ for CUPED. If the pre-period metric has correlation 0.6 with the experiment metric, by what factor does the variance fall, and what is the equivalent increase in traffic?
12. A ride-sharing company tests a rider discount with rider-level randomization and sees a large lift in rides per rider. Why might the launch effect be much smaller, and what designs would give a better estimate?

::: details Answers
1. Each unit has two potential outcomes, $Y(1)$ and $Y(0)$, and only the one matching the treatment it received is ever observed. The individual effect is their difference, so it always involves one unobserved number. More data adds more units, each still missing half its row. Averages can be recovered under assumptions, because other units stand in for the missing counterfactuals.
2. $\mathbb{E}[Y \mid T{=}1] - \mathbb{E}[Y \mid T{=}0] = \text{ATT} + \bigl(\mathbb{E}[Y(0) \mid T{=}1] - \mathbb{E}[Y(0) \mid T{=}0]\bigr)$. The second term is selection bias: the difference the groups would show with no treatment at all. Randomization makes $T$ independent of $Y(0)$, so both conditional expectations equal $\mathbb{E}[Y(0)]$ and the term is zero.
3. Mobile users convert much less on any page, and 80% of new-page users are mobile while 80% of old-page users are desktop. The pooled rates are averages over different device mixes, so the pooled gap mostly reflects device. Stratifying is right here because device is a pre-treatment common cause of exposure and conversion. If the third variable were caused by the page (a mediator), conditioning on it would remove or distort part of the effect and the pooled comparison would be the right one.
4. Chain: associated; conditioning on the mediator blocks the association. Fork: associated through the common cause; conditioning on it blocks the association. Collider: not associated; conditioning on the common effect (or a descendant of it) creates an association.
5. Sessions after launch are affected by the feature, so they are a mediator: holding them fixed removes the part of the effect that works through sessions. If anything unobserved affects both sessions and revenue, sessions are also a collider, and conditioning opens a non-causal path that can even flip the sign. Randomization protects the unadjusted comparison, not one that conditions on post-treatment variables.
6. $T Y = T \, Y(1)$. Conditioning on $X$: $\mathbb{E}[T Y(1) \mid X] = \mathbb{E}[T \mid X] \, \mathbb{E}[Y(1) \mid X]$ by ignorability (given $X$, treatment is independent of the potential outcome). $\mathbb{E}[T \mid X] = e(X)$ cancels the denominator, leaving $\mathbb{E}[\mathbb{E}[Y(1) \mid X]] = \mathbb{E}[Y(1)]$. Overlap, $e(X) > 0$, is what allows the division.
7. Overlap is nearly violated: those kinds of user are almost always, or almost never, treated, so the data contain almost no counterfactual information for them. IPW would give them weights near 1,000 and a very high variance. Options: self-normalize the weights; clip or trim and accept bias and a changed target population; restrict the question to the region of common support and say so; or conclude that the effect for those users cannot be learned from this data.
8. AIPW equals the regression estimate plus a weighted average of the outcome model's residuals. If the outcome model is right, the residuals have mean zero given $X$ in each arm, so multiplying them by any function of $X$, including wrong weights, still averages to zero. The correction vanishes and the correct regression estimate remains.
9. Treated change $= 9$, control change $= 4$, so DiD $= 5$. It assumes parallel trends: without treatment the treated stores would also have risen by 4. Check with an event study over several pre-periods: the treated-minus-control gap should be flat before treatment. Also look for other events that hit only one group at the same time.
10. Intent-to-treat effect $= 1.00$, first stage $= 0.20$, so Wald $= 1.00 / 0.20 = 5.00$ per week. It is the average effect of the feature on compliers: users who adopt because of the banner and would not have otherwise. It is not the effect on the 10% who adopt anyway, nor on those who never adopt, and it assumes the banner affects spend only through adoption and discourages nobody from adopting.
11. $\operatorname{Var}(Y - \theta X) = \operatorname{Var}(Y) - 2\theta \operatorname{Cov}(Y, X) + \theta^2 \operatorname{Var}(X)$. Setting the derivative to zero gives $\theta = \operatorname{Cov}(Y, X) / \operatorname{Var}(X)$, and the minimum is $\operatorname{Var}(Y)(1 - \rho^2)$. With $\rho = 0.6$ the variance is multiplied by $0.64$, a 36% reduction, equivalent to $1 / 0.64 \approx 1.56$ times the traffic.
12. Treated riders compete with control riders for the same drivers. Their extra rides come partly at the control group's expense, so the treated arm rises and the control arm falls, and the gap overstates the effect. At launch, all riders have the discount and supply limits total rides. Better designs randomize at a level that contains the competition: whole cities or markets (cluster or geo experiments), or time windows for the entire market (switchback), accepting higher variance and, for switchbacks, carryover between windows.
:::

## Further reading

- Miguel Hernán and James Robins, [Causal Inference: What If](https://miguelhernan.org/whatifbook), Chapman and Hall/CRC, 2020. The full text is free from the authors. Careful treatment of potential outcomes, graphs, IPW and doubly robust estimation.
- Scott Cunningham, [Causal Inference: The Mixtape](https://mixtape.scunning.com/), Yale University Press, 2021, free to read online. Difference-in-differences, instrumental variables, regression discontinuity and synthetic control, with code.
- Matheus Facure, [Causal Inference for the Brave and True](https://www.github.com/matheusfacure/python-causality-handbook). A free, open-source Python handbook covering most of this chapter, including heterogeneous effects.
- Alex Deng, Ya Xu, Ron Kohavi and Toby Walker, [Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data](https://exp-platform.com/cuped/), WSDM 2013. The CUPED paper.
- Ramesh Johari, Leo Pekelis and David Walsh, [Always Valid Inference: Bringing Sequential Analysis to A/B Testing](https://arxiv.org/abs/1512.04922). P-values and intervals that stay valid under continuous monitoring.
- Aleksander Fabijan and colleagues, [Diagnosing Sample Ratio Mismatch in Online Controlled Experiments: A Taxonomy and Rules of Thumb for Practitioners](https://www.lukasvermeer.nl/publications/papers/2019/07/25/diagnosing-sample-ratio-mismatch-in-online-controlled-experiments.html), KDD 2019. Where SRMs come from and how to track them down.
- Iavor Bojinov, David Simchi-Levi and Jinglong Zhao, [Design and Analysis of Switchback Experiments](https://arxiv.org/abs/2009.00148). How to choose switching windows when carryover is present.
