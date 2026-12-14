---
title: "Probability distributions"
description: "Every important distribution from its story: PMF, PDF, CDF, mean, variance, MGF, how the families connect, conjugate priors and choosing one for data."
seoTitle: "Probability distributions explained, with relationships"
---

# Probability distributions

A **probability distribution** is a complete description of a random quantity: which values it can take and how probability is spread across them. A handful of named families (binomial, Poisson, exponential, normal, beta and their relatives) cover most of what you meet in computing and machine learning, and each one comes from a simple story about how the data were generated.

## Where this fits

[Probability](./probability) introduced random variables, expectation, variance and a short table of [the distributions worth memorizing](./probability#the-distributions-worth-memorizing). This chapter goes much deeper into each family: the story that produces it, its PMF or PDF and CDF, its mean and variance with a derivation, its moment generating function, how it connects to the others, and where it shows up in practice. [Statistics](./statistics), the next chapter, uses the t, chi-square and F distributions to build intervals and tests without deriving them; their derivations live here.

Knowing the families well pays off in three ways:

- **Modeling.** Most ML losses are negative log-likelihoods of a distribution you chose, often without noticing. Squared error assumes Gaussian noise, absolute error assumes Laplace noise and cross-entropy assumes a categorical output (see [Linear and logistic regression](../ml/linear-models) and [Information theory basics](./information-theory)).
- **Reasoning about systems.** Request arrivals, retries, timeouts and queue lengths are Poisson, geometric and exponential stories. The queueing curve in [Latency and throughput](../inference-serving/latency-and-throughput#queueing-why-latency-explodes-near-capacity) is built from them.
- **Inference.** A/B tests, confidence intervals and Bayesian updates are all statements about the distribution of an estimate.

The chapter is organized from the general to the specific and back. First come the tools for describing any distribution (PMF, PDF, CDF, quantiles, moment generating functions) and a map of how the families relate. Then each family gets its own section. The last part steps back to the ideas that unify them: the exponential family, conjugate priors, sampling, and choosing a distribution for real data.

**Course map.** This chapter covers the distributions material of CS 3341 (Probability and Statistics in Computer Science and Software Engineering), whose formula sheet is in [the CS 3341 exam review](../coursework/cs-3341-probability-and-statistics), and the distribution theory behind the inference in [CS 6313](../coursework/cs-6313-statistical-methods).

## How to read any distribution

Every section below describes a distribution with the same handful of items. Here is what each one means.

### The story

A **story** is a description of a random process that produces the distribution: "flip a coin with heads probability $p$ until the first head, and count the flips." Stories are how you recognize which distribution fits a problem, and they often prove facts faster than algebra. If you remember the story, you can rebuild the formulas.

### PMF, PDF and CDF

- The **support** is the set of values the variable can take: $\{0, 1\}$, the non-negative integers, the positive reals, the interval $(0, 1)$, all of $\mathbb{R}$.
- A **discrete** variable has a **probability mass function** (PMF) $p(x) = P(X = x)$. The values are probabilities and sum to 1.
- A **continuous** variable has a **probability density function** (PDF) $f(x)$. Probabilities are areas, $P(a \le X \le b) = \int_a^b f(x) \, dx$. A density is a height, not a probability, and it can exceed 1.
- Both have a **cumulative distribution function** (CDF) $F(x) = P(X \le x)$. It rises from 0 to 1, is a step function for discrete variables and is continuous for continuous ones. For a continuous variable, $f = F'$.

The CDF is the most universal of the three: every random variable has one, it is always a probability, and it is the right tool for deriving new distributions (the CDF method from [Probability](./probability#functions-of-random-variables)).

### Quantiles and the survival function

The **quantile function** is the inverse of the CDF. $Q(p)$ is the value below which a fraction $p$ of the distribution lies:

$$
Q(p) = \min\{x : F(x) \ge p\}, \qquad 0 < p < 1.
$$

For a continuous, strictly increasing $F$ this is just $F^{-1}(p)$. The "min" version also works for step-shaped discrete CDFs. The median is $Q(0.5)$, and the p99 latency of a service is $Q(0.99)$ of its latency distribution. The quantile function is also how computers sample from a distribution, as a later section shows.

Two more functions matter for waiting times and lifetimes:

- The **survival function** $S(x) = P(X > x) = 1 - F(x)$: the probability of lasting past $x$.
- The **hazard rate** $h(x) = f(x) / S(x)$: the instantaneous rate of failure at time $x$, given survival until $x$. A constant hazard means "no aging", which is the exponential distribution. An increasing hazard means wear-out.

### Parameters: location, scale and shape

A family is indexed by **parameters**. Many continuous families are built from one standard member by shifting and stretching: if $Z$ has a standard version, then $X = \mu + \sigma Z$ has **location** $\mu$ and **scale** $\sigma$. Location moves the distribution without changing its shape. Scale stretches it, so the mean scales by $\sigma$ and the variance by $\sigma^2$. A **shape** parameter changes the form itself, like the number of exponential waits added in a gamma distribution.

The same family is often written with different parameters, and this causes more real bugs than any formula. The exponential uses a **rate** $\lambda$ (events per unit time, mean $1/\lambda$) in most textbooks, but NumPy's `rng.exponential(scale)` takes the **scale** $1/\lambda$. The normal is written with the variance $\sigma^2$ in math and with the standard deviation in code (`rng.normal(loc, scale)`). Always check which one a library wants.

```python
import bisect
import math
import random
from collections import Counter
from fractions import Fraction
from statistics import NormalDist

import numpy as np

rng = np.random.default_rng(2026)
N = 200_000

# Quantile function = inverse CDF. Exponential with rate lam: F(x) = 1 - exp(-lam x).
lam = 2.0
exp_cdf = lambda x: 1 - math.exp(-lam * x)
exp_quantile = lambda p: -math.log(1 - p) / lam
for p in (0.1, 0.5, 0.99):
    assert abs(exp_cdf(exp_quantile(p)) - p) < 1e-12
assert abs(exp_quantile(0.5) - math.log(2) / lam) < 1e-12        # median = ln 2 / lam, below the mean 1/lam

# Rate versus scale: NumPy's exponential takes the scale 1/lam, not the rate.
draws = rng.exponential(scale=1 / lam, size=N)
assert abs(draws.mean() - 1 / lam) < 0.01

# Location and scale: X = mu + sigma Z has mean mu and variance sigma^2.
z = rng.standard_normal(N)
x = 3 + 2 * z
assert abs(x.mean() - 3) < 0.02 and abs(x.var() - 4) < 0.05
```

## A map of the families

Before the details, here is how the families fit together. Most named distributions come from a few others by adding, taking a limit, squaring, dividing or exponentiating. Solid arrows are such constructions. Dashed lines are pairings: a discrete and continuous analog, or a conjugate prior and its likelihood.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 360 404" width="360" role="img" aria-label="Map of how the common distributions are related. Arrows numbered 1 to 18 go from Bernoulli to binomial, geometric, Poisson and normal; from exponential to gamma, chi-square, t and F; from gamma to beta and negative binomial; and from Dirichlet and categorical to multinomial. The numbered list below the figure explains each arrow.">
  <defs><marker id="di-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.3">
    <rect x="3" y="8" width="94" height="28" rx="4"/>
    <rect x="133" y="8" width="94" height="28" rx="4"/>
    <rect x="263" y="8" width="94" height="28" rx="4"/>
    <rect x="3" y="80" width="94" height="28" rx="4"/>
    <rect x="133" y="80" width="94" height="28" rx="4"/>
    <rect x="263" y="80" width="94" height="28" rx="4"/>
    <rect x="3" y="152" width="94" height="28" rx="4"/>
    <rect x="133" y="152" width="94" height="28" rx="4"/>
    <rect x="263" y="152" width="94" height="28" rx="4"/>
    <rect x="3" y="224" width="94" height="28" rx="4"/>
    <rect x="133" y="224" width="94" height="28" rx="4"/>
    <rect x="263" y="224" width="94" height="28" rx="4"/>
    <rect x="3" y="296" width="94" height="28" rx="4"/>
    <rect x="133" y="296" width="94" height="28" rx="4"/>
    <rect x="263" y="296" width="94" height="28" rx="4"/>
    <rect x="133" y="368" width="94" height="28" rx="4"/>
    <rect x="263" y="368" width="94" height="28" rx="4"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.2">
    <path d="M50 36 L50 80" marker-end="url(#di-arr)"/>
    <path d="M97 22 L133 22" marker-end="url(#di-arr)"/>
    <path d="M227 22 L263 22" stroke-dasharray="4 3"/>
    <path d="M180 36 L180 80" marker-end="url(#di-arr)"/>
    <path d="M310 36 L310 80" marker-end="url(#di-arr)"/>
    <path d="M50 108 L50 152" marker-end="url(#di-arr)"/>
    <path d="M50 180 L50 224" marker-end="url(#di-arr)"/>
    <path d="M310 108 L310 152" marker-end="url(#di-arr)"/>
    <path d="M92 224 L263 176" marker-end="url(#di-arr)"/>
    <path d="M97 238 L133 238" marker-end="url(#di-arr)"/>
    <path d="M282 180 L213 224" marker-end="url(#di-arr)"/>
    <path d="M319 180 L319 224" marker-end="url(#di-arr)"/>
    <path d="M180 252 L180 296" marker-end="url(#di-arr)"/>
    <path d="M50 252 L50 296" marker-end="url(#di-arr)"/>
    <path d="M147 152 L88 108" stroke-dasharray="4 3"/>
    <path d="M263 94 L227 94" marker-end="url(#di-arr)"/>
    <path d="M277 108 L213 152" marker-end="url(#di-arr)"/>
    <path d="M310 324 L310 368" stroke-dasharray="4 3"/>
    <path d="M227 382 L263 382" marker-end="url(#di-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13">
    <text x="50" y="26.5" text-anchor="middle">Bernoulli</text>
    <text x="180" y="26.5" text-anchor="middle">Geometric</text>
    <text x="310" y="26.5" text-anchor="middle">Exponential</text>
    <text x="50" y="98.5" text-anchor="middle">Binomial</text>
    <text x="180" y="98.5" text-anchor="middle">Neg. binomial</text>
    <text x="310" y="98.5" text-anchor="middle">Gamma</text>
    <text x="50" y="170.5" text-anchor="middle">Poisson</text>
    <text x="180" y="170.5" text-anchor="middle">Beta</text>
    <text x="310" y="170.5" text-anchor="middle">Chi-square</text>
    <text x="50" y="242.5" text-anchor="middle">Normal</text>
    <text x="180" y="242.5" text-anchor="middle">Student's t</text>
    <text x="310" y="242.5" text-anchor="middle">F</text>
    <text x="50" y="314.5" text-anchor="middle">Log-normal</text>
    <text x="180" y="314.5" text-anchor="middle">Cauchy</text>
    <text x="310" y="314.5" text-anchor="middle">Dirichlet</text>
    <text x="180" y="386.5" text-anchor="middle">Categorical</text>
    <text x="310" y="386.5" text-anchor="middle">Multinomial</text>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-weight="600">
    <text x="62" y="62" font-size="12">1</text>
    <text x="115" y="16" font-size="12">2</text>
    <text x="245" y="16" font-size="12">3</text>
    <text x="192" y="62" font-size="12">4</text>
    <text x="322" y="62" font-size="12">5</text>
    <text x="62" y="134" font-size="12">6</text>
    <text x="62" y="206" font-size="12">7</text>
    <text x="322" y="134" font-size="12">8</text>
    <text x="180" y="204" font-size="12">9</text>
    <text x="115" y="232" font-size="12">10</text>
    <text x="257" y="206" font-size="12">10</text>
    <text x="331" y="206" font-size="12">11</text>
    <text x="192" y="278" font-size="12">12</text>
    <text x="62" y="278" font-size="12">13</text>
    <text x="123" y="134" font-size="12">14</text>
    <text x="245" y="88" font-size="12">15</text>
    <text x="251" y="134" font-size="12">16</text>
    <text x="322" y="350" font-size="12">17</text>
    <text x="245" y="376" font-size="12">18</text>
  </g>
</svg>
</div>
<figcaption>How the common distributions are built from each other. Each numbered arrow is explained in the list below and derived in its family's section.</figcaption>
</figure>

1. A **binomial** is a sum of $n$ independent **Bernoulli** trials.
2. A **geometric** counts Bernoulli trials until the first success.
3. The **exponential** is the continuous version of the geometric. Both are memoryless.
4. A **negative binomial** is a sum of $r$ independent geometrics: the wait for the $r$-th success.
5. A **gamma** with integer shape $k$ (an **Erlang**) is a sum of $k$ independent exponentials: the wait for the $k$-th event.
6. A binomial with many trials and a small success probability is approximately **Poisson** with $\lambda = np$.
7. A Poisson with a large mean is approximately **normal**, and so is a binomial with large $n$ (both by the central limit theorem).
8. The **chi-square** with $k$ degrees of freedom is a gamma with shape $k/2$ and rate $1/2$.
9. A chi-square is also a sum of $k$ squared independent standard normals.
10. **Student's t** is a standard normal divided by the square root of an independent chi-square over its degrees of freedom.
11. **F** is a ratio of two independent chi-squares, each divided by its degrees of freedom.
12. A t with one degree of freedom is the **Cauchy**.
13. Exponentiate a normal and you get a **log-normal**.
14. The **beta** is the conjugate prior of the binomial: a beta belief about $p$ stays beta after binomial data.
15. A Poisson whose rate is itself gamma-distributed is negative binomial.
16. If $X$ and $Y$ are independent gammas with the same rate, $X / (X + Y)$ is beta.
17. The **Dirichlet** is the conjugate prior of the multinomial, and it is the beta generalized to $K$ categories.
18. A **multinomial** is a sum of $n$ independent **categorical** draws, just as a binomial is a sum of Bernoullis.

Two links are missing from the picture to keep it readable. The gaps between events of a Poisson process are exponential, which ties the Poisson (counts in a window) to the exponential (time between events). And the gamma is also the conjugate prior of the Poisson rate.

## Moment generating functions

The **moment generating function** (MGF) of $X$ is

$$
M_X(t) = E\big[e^{tX}\big],
$$

defined for the values of $t$ where this expectation is finite. It packs the whole distribution into one function, and it earns its keep through three properties.

**1. It generates moments.** Expand $e^{tX}$ as a power series and take expectations term by term:

$$
M_X(t) = E\left[1 + tX + \frac{t^2 X^2}{2!} + \cdots\right] = 1 + t \, E[X] + \frac{t^2}{2!} E[X^2] + \cdots
$$

So the $n$-th derivative at zero is the $n$-th moment: $M_X'(0) = E[X]$ and $M_X''(0) = E[X^2]$, which gives the variance as $M_X''(0) - M_X'(0)^2$.

**2. Sums of independent variables multiply MGFs.** If $X$ and $Y$ are independent,

$$
M_{X+Y}(t) = E\big[e^{tX} e^{tY}\big] = E\big[e^{tX}\big] \, E\big[e^{tY}\big] = M_X(t) \, M_Y(t).
$$

The middle step is where independence is used: the expectation of a product of independent variables is the product of the expectations. This turns the convolution sum or integral that defines the distribution of a sum into a plain multiplication.

**3. It identifies the distribution.** If two variables have the same MGF on an open interval around $t = 0$, they have the same distribution. So to find the distribution of a sum, multiply the MGFs and recognize the result.

**Worked example: sums of Poissons.** A Poisson($\lambda$) variable has MGF $e^{\lambda(e^t - 1)}$ (derived in its section). For independent $X \sim$ Poisson($\lambda_1$) and $Y \sim$ Poisson($\lambda_2$):

$$
M_{X+Y}(t) = e^{\lambda_1 (e^t - 1)} \, e^{\lambda_2 (e^t - 1)} = e^{(\lambda_1 + \lambda_2)(e^t - 1)},
$$

which is the Poisson($\lambda_1 + \lambda_2$) MGF. Requests from two independent sources merge into one Poisson stream whose rate is the sum.

The same move shows that a sum of $n$ Bernoulli($p$) variables is binomial, that a sum of $k$ exponentials is gamma, and that independent normals add to a normal. It is also the standard route to proving the central limit theorem: the MGF of a standardized sum converges to $e^{t^2/2}$, the MGF of the standard normal.

**When there is no MGF.** The MGF needs $E[e^{tX}]$ to be finite for some $t$ on each side of 0, which fails for heavy-tailed distributions: the log-normal, Student's t, F and Cauchy have no MGF. The **characteristic function** $E[e^{itX}]$ always exists (because $\lvert e^{itX} \rvert = 1$) and has the same three properties, which is why proofs use it in general.

```python
def binomial_pmf(k, n, p):
    return math.comb(n, k) * p**k * (1 - p) ** (n - k)


def poisson_pmf(k, lam):
    return math.exp(-lam) * lam**k / math.factorial(k)


# The binomial MGF is the Bernoulli MGF to the n-th power.
n_b, p_b, t = 12, 0.3, 0.7
mgf_direct = sum(math.exp(t * k) * binomial_pmf(k, n_b, p_b) for k in range(n_b + 1))
assert abs(mgf_direct - (1 - p_b + p_b * math.exp(t)) ** n_b) < 1e-9

# Moments from derivatives at 0 (central differences on the Poisson MGF).
lam_m, h = 3.0, 1e-4
mgf_pois = lambda s: math.exp(lam_m * (math.exp(s) - 1))
first = (mgf_pois(h) - mgf_pois(-h)) / (2 * h)
second = (mgf_pois(h) - 2 * mgf_pois(0) + mgf_pois(-h)) / h**2
assert abs(first - lam_m) < 1e-6                     # E[X] = lam
assert abs(second - first**2 - lam_m) < 1e-4        # Var(X) = lam

# Sum of independent Poissons is Poisson: convolve the PMFs exactly.
l1, l2 = 1.5, 2.5
for s in range(10):
    conv = sum(poisson_pmf(i, l1) * poisson_pmf(s - i, l2) for i in range(s + 1))
    assert abs(conv - poisson_pmf(s, l1 + l2)) < 1e-12
```

## Discrete distributions

Discrete distributions count things: successes, failures, arrivals, items of each kind. The first four all come from one experiment, a sequence of independent trials that each succeed with probability $p$. They differ only in what you count.

| Distribution | What is counted | Mean | Variance |
|---|---|---|---|
| Bernoulli($p$) | success in one trial | $p$ | $p(1-p)$ |
| Binomial($n, p$) | successes in $n$ trials | $np$ | $np(1-p)$ |
| Geometric($p$) | trials until the first success | $\dfrac{1}{p}$ | $\dfrac{1-p}{p^2}$ |
| Negative binomial($r, p$) | failures before the $r$-th success | $\dfrac{r(1-p)}{p}$ | $\dfrac{r(1-p)}{p^2}$ |

### Bernoulli

- **Story.** One trial that succeeds with probability $p$. Clicked or not, spam or not, test passed or failed.
- **Support and parameter.** $\{0, 1\}$, with $0 \le p \le 1$.
- **PMF.** $P(X = 1) = p$ and $P(X = 0) = 1 - p$, or in one line $p^x (1-p)^{1-x}$.
- **CDF.** 0 below 0, $1 - p$ on $[0, 1)$, and 1 from 1 on.
- **Mean and variance.** $E[X] = 0 \cdot (1-p) + 1 \cdot p = p$. Since $X^2 = X$, $E[X^2] = p$ and $\operatorname{Var}(X) = p - p^2 = p(1-p)$. The variance is largest at $p = \frac12$: a fair coin is the most uncertain.
- **MGF.** $M(t) = 1 - p + p e^t$.
- **In practice.** The output of a binary classifier, a conversion in an A/B test, any indicator variable. Logistic regression models $p$ as a function of features, and its loss (binary cross-entropy) is the Bernoulli negative log-likelihood.

### Binomial

- **Story.** The number of successes in $n$ independent Bernoulli($p$) trials.
- **Support and parameters.** $\{0, 1, \ldots, n\}$, with $n$ a positive integer and $0 \le p \le 1$.
- **PMF.** $P(X = k) = \binom{n}{k} p^k (1-p)^{n-k}$. Any particular sequence with $k$ successes has probability $p^k (1-p)^{n-k}$, and there are $\binom{n}{k}$ such sequences.
- **CDF.** $P(X \le k) = \sum_{j=0}^{k} \binom{n}{j} p^j (1-p)^{n-j}$. There is no simpler closed form; libraries compute it through the incomplete beta function.
- **Mean and variance.** Write $X = I_1 + \cdots + I_n$, a sum of Bernoulli indicators. Linearity gives $E[X] = np$, and because the trials are independent the variances add: $\operatorname{Var}(X) = np(1-p)$.
- **MGF.** $(1 - p + p e^t)^n$, the Bernoulli MGF to the $n$-th power, because the trials are independent.
- **Relations.** Sum of Bernoullis. Poisson limit when $n$ is large and $p$ small. Normal approximation $\text{Normal}(np, np(1-p))$ when $np$ and $n(1-p)$ are both at least about 10. The beta is its conjugate prior.
- **In practice.** Correct predictions out of $n$ test examples, conversions out of $n$ visitors, replicas that are up out of $n$. The standard error of an accuracy estimate, $\sqrt{p(1-p)/n}$, is the binomial standard deviation divided by $n$.

**Continuity correction.** The normal approximation replaces bars of width 1 with a smooth curve, so $P(X \le k)$ is better approximated by the normal probability up to $k + \frac12$. For $n = 100$ fair coin flips, $P(X \le 45)$ is 0.184 exactly. The normal approximation gives 0.159 without the correction and 0.184 with it.

### Geometric

- **Story.** Repeat independent Bernoulli($p$) trials until the first success.
- **Two conventions.** This is where most mistakes happen, so check every time.

| Convention | Support | PMF | Mean |
|---|---|---|---|
| Trials until the first success | $1, 2, 3, \ldots$ | $(1-p)^{k-1} p$ | $\dfrac{1}{p}$ |
| Failures before the first success | $0, 1, 2, \ldots$ | $(1-p)^{k} p$ | $\dfrac{1-p}{p}$ |

  The two differ by exactly 1 (trials = failures + 1), so they have the same variance $\frac{1-p}{p^2}$. [Probability](./probability) and NumPy's `rng.geometric` count trials. Many statistics texts and `scipy` with a shifted location count failures.
- **CDF (trials).** More than $k$ trials are needed exactly when the first $k$ fail, so $P(X > k) = (1-p)^k$ and $F(k) = 1 - (1-p)^k$.
- **Mean (trials), by first-step analysis.** The first trial succeeds with probability $p$ and you are done. Otherwise you have used one trial and face the same problem again: $E[X] = 1 + (1 - p) E[X]$, so $E[X] = 1/p$.
- **MGF (trials).** $\dfrac{p e^t}{1 - (1-p) e^t}$ for $t < -\ln(1-p)$.
- **Memoryless.** $P(X > s + t \mid X > s) = P(X > t)$, shown in [Probability](./probability#the-distributions-worth-memorizing). It is the only discrete distribution with this property.
- **In practice.** Retries until a request succeeds, rolls until a six, the number of probes in a hash table with a fixed load factor (approximately), the length of a run of failures.

### Negative binomial

- **Story.** Keep running independent Bernoulli($p$) trials until the $r$-th success. Count the failures along the way (or the total trials; again two conventions).
- **Support and parameters.** Failures: $\{0, 1, 2, \ldots\}$, with $r > 0$ and $0 < p \le 1$.
- **PMF (failures).** $P(X = k) = \binom{k + r - 1}{k} p^r (1-p)^k$. The last trial must be the $r$-th success, and the $k$ failures can sit anywhere among the first $k + r - 1$ trials.
- **Mean and variance.** It is a sum of $r$ independent geometric failure counts, so $E[X] = \frac{r(1-p)}{p}$ and $\operatorname{Var}(X) = \frac{r(1-p)}{p^2}$. In the trials convention add $r$ to the mean; the variance is unchanged.
- **MGF (failures).** $\left(\dfrac{p}{1 - (1-p) e^t}\right)^r$.
- **The overdispersion view.** Notice $\operatorname{Var}(X) = E[X] / p$, which is larger than the mean. If counts come from a Poisson whose rate varies from unit to unit according to a gamma distribution, the resulting counts are exactly negative binomial (shown in the conjugate prior section). This is why the formula extends to non-integer $r$, and why the negative binomial is the default model for count data that are more spread out than a Poisson allows: bug reports per user, reads per gene, visits per customer.
- **In practice.** Count regression when the Poisson's variance is too small, and "how many attempts to get $r$ successes" questions.

### Poisson

- **Story.** The number of events in a fixed window when events happen independently at a constant average rate: requests per second, typos per page, decays per minute, arrivals at a queue.
- **Support and parameter.** $\{0, 1, 2, \ldots\}$, with rate $\lambda > 0$ (the expected count in the window).
- **PMF.** $P(X = k) = \dfrac{e^{-\lambda} \lambda^k}{k!}$.
- **CDF.** $\sum_{j=0}^{k} e^{-\lambda} \lambda^j / j!$, with no simpler closed form.
- **Where it comes from.** Split the window into $n$ tiny slots, each with an event with probability $\lambda / n$. The count is Binomial($n, \lambda/n$), and as $n \to \infty$:

$$
\binom{n}{k} \left(\frac{\lambda}{n}\right)^k \left(1 - \frac{\lambda}{n}\right)^{n-k}
= \underbrace{\frac{n(n-1)\cdots(n-k+1)}{n^k}}_{\to 1} \cdot \frac{\lambda^k}{k!} \cdot \underbrace{\left(1 - \frac{\lambda}{n}\right)^{n}}_{\to e^{-\lambda}} \cdot \underbrace{\left(1 - \frac{\lambda}{n}\right)^{-k}}_{\to 1}
\to \frac{\lambda^k e^{-\lambda}}{k!}.
$$

- **Mean and variance.** Using $\sum_k \lambda^k / k! = e^\lambda$:

$$
E[X] = \sum_{k=1}^{\infty} k \frac{e^{-\lambda} \lambda^k}{k!} = \lambda e^{-\lambda} \sum_{k=1}^{\infty} \frac{\lambda^{k-1}}{(k-1)!} = \lambda.
$$

  The same trick on $E[X(X-1)]$ gives $\lambda^2$, so $E[X^2] = \lambda^2 + \lambda$ and $\operatorname{Var}(X) = \lambda$. **Mean equals variance** is the Poisson's signature and the first thing to check on real count data.
- **MGF.** $E[e^{tX}] = \sum_k e^{-\lambda} \frac{(\lambda e^t)^k}{k!} = e^{-\lambda} e^{\lambda e^t} = e^{\lambda(e^t - 1)}$.
- **Relations.** Limit of the binomial. Sums of independent Poissons are Poisson with the rates added (merging streams), and each event of a Poisson($\lambda$) stream kept independently with probability $q$ leaves a Poisson($q\lambda$) stream (thinning). Approximately Normal($\lambda, \lambda$) for large $\lambda$.
- **The Poisson process.** If events arrive so that counts in disjoint windows are independent and the count in any window of length $t$ is Poisson($\lambda t$), the times between events are independent Exponential($\lambda$). The count tells you how many; the exponential tells you how long between them. One consequence links the two: the $k$-th event comes by time $t$ exactly when the window $[0, t]$ holds at least $k$ events.
- **In practice.** Arrival models in queueing and capacity planning, rare-event counts (incidents per week), Poisson regression for counts with a log link.

The process that generates these counts over time is covered in [Stochastic processes and queues](./stochastic-processes#the-poisson-process).

### Hypergeometric

- **Story.** An urn holds $N$ items, $K$ of them marked. Draw $n$ **without replacement** and count the marked ones.
- **Support and parameters.** $\max(0, n - (N - K)) \le k \le \min(n, K)$.
- **PMF.** $P(X = k) = \dfrac{\binom{K}{k} \binom{N-K}{n-k}}{\binom{N}{n}}$: choose which marked and which unmarked items you drew, out of all equally likely samples.
- **Mean.** Indicators again: draw $i$ is marked with probability $K/N$ (every position is equally likely to hold any item), so $E[X] = nK/N$, exactly the binomial mean with $p = K/N$.
- **Variance.**

$$
\operatorname{Var}(X) = n \frac{K}{N}\left(1 - \frac{K}{N}\right) \cdot \frac{N - n}{N - 1}.
$$

  The last factor is the **finite population correction**. Drawing without replacement makes the draws negatively correlated (each marked item drawn leaves fewer behind), which shrinks the variance below the binomial's. When $n$ is a small fraction of $N$ the factor is close to 1 and the binomial is a fine approximation. When $n = N$ the variance is 0: you drew everything.
- **In practice.** Card hands, auditing a sample of $n$ records out of $N$, quality control on a lot, and Fisher's exact test for a 2-by-2 table (the count in one cell, given the margins, is hypergeometric). Gene set enrichment tests use it too.

### Discrete uniform

- **Story.** Each of the integers $a, a+1, \ldots, b$ is equally likely: a die, a random array index, a random shard.
- **PMF.** $\frac{1}{m}$ for each value, where $m = b - a + 1$ is the number of values. CDF: $\frac{\lfloor x \rfloor - a + 1}{m}$ for $a \le x \le b$.
- **Mean and variance.** $E[X] = \frac{a + b}{2}$ by symmetry, and $\operatorname{Var}(X) = \frac{m^2 - 1}{12}$. For a die, $m = 6$ gives $\frac{35}{12}$, matching [Probability](./probability#variance-and-standard-deviation).
- **In practice.** Random choice and shuffling, hashing into $m$ buckets (an ideal hash function makes the bucket uniform), the starting point of every sampler.

### Categorical and multinomial

The **categorical** distribution is the Bernoulli with $K$ outcomes instead of 2: one draw lands in category $j$ with probability $p_j$, where $p_1 + \cdots + p_K = 1$. It is often written as a **one-hot** vector, all zeros except a 1 in the chosen category.

A language model's next token is a categorical draw over the vocabulary, with the probabilities produced by a softmax. Classification with cross-entropy loss is maximum likelihood for a categorical model.

The **multinomial** counts the outcomes of $n$ independent categorical draws: $X = (X_1, \ldots, X_K)$ with $X_j$ the number of draws in category $j$ and $X_1 + \cdots + X_K = n$.

- **PMF.** $P(X_1 = x_1, \ldots, X_K = x_K) = \dfrac{n!}{x_1! \cdots x_K!} \, p_1^{x_1} \cdots p_K^{x_K}$. The multinomial coefficient counts the orderings.
- **Marginals.** Each count alone is binomial: $X_j \sim$ Binomial($n, p_j$), since every draw either lands in $j$ or does not. So $E[X_j] = np_j$ and $\operatorname{Var}(X_j) = np_j(1 - p_j)$.
- **Covariance.** $\operatorname{Cov}(X_i, X_j) = -n p_i p_j$ for $i \ne j$. The counts compete for a fixed total, so one being high forces others low. (Proof sketch: $\operatorname{Var}(X_i + X_j) = n(p_i + p_j)(1 - p_i - p_j)$ because $X_i + X_j$ is itself binomial; expand and solve for the covariance.)
- **In practice.** Word counts in a document (the bag-of-words model), counts of each class in a dataset, the chi-square goodness-of-fit test, which compares observed multinomial counts to expected ones.

### Checking the discrete facts

```python
# Binomial mean and variance by exact summation.
n_bin, p_bin = 10, 0.3
pmf = [binomial_pmf(k, n_bin, p_bin) for k in range(n_bin + 1)]
mean = sum(k * q for k, q in enumerate(pmf))
var = sum(k * k * q for k, q in enumerate(pmf)) - mean**2
assert abs(sum(pmf) - 1) < 1e-12 and abs(mean - 3) < 1e-12 and abs(var - 2.1) < 1e-12

# Continuity correction for 100 fair flips: P(X <= 45).
exact = sum(math.comb(100, k) for k in range(46)) / 2**100
Zstd = NormalDist()
assert round(exact, 3) == 0.184
assert round(Zstd.cdf((45 - 50) / 5), 3) == 0.159            # no correction
assert round(Zstd.cdf((45.5 - 50) / 5), 3) == 0.184          # with correction

# Geometric: NumPy counts trials (support starts at 1). Failures = trials - 1.
p_g = 0.2
trials = rng.geometric(p_g, size=N)
assert trials.min() == 1
assert abs(trials.mean() - 1 / p_g) < 0.05
assert abs((trials - 1).mean() - (1 - p_g) / p_g) < 0.05
assert abs(trials.var() - (1 - p_g) / p_g**2) < 0.5
# Memoryless: P(X > 8 | X > 5) = P(X > 3).
assert abs((trials > 8).sum() / (trials > 5).sum() - (1 - p_g) ** 3) < 0.01

# Negative binomial = sum of r geometric failure counts. NumPy counts failures.
r_nb, p_nb = 4, 0.25
nb_from_geoms = (rng.geometric(p_nb, size=(N, r_nb)) - 1).sum(axis=1)
nb_direct = rng.negative_binomial(r_nb, p_nb, size=N)
for sample in (nb_from_geoms, nb_direct):
    assert abs(sample.mean() - r_nb * (1 - p_nb) / p_nb) < 0.1          # 12
    assert abs(sample.var() / (r_nb * (1 - p_nb) / p_nb**2) - 1) < 0.03  # 48

# Poisson as the limit of Binomial(n, lam/n).
worst = max(abs(binomial_pmf(k, 1000, 0.003) - poisson_pmf(k, 3)) for k in range(20))
assert worst < 0.001
counts = rng.poisson(3.0, size=N)
assert abs(counts.mean() - 3) < 0.02 and abs(counts.var() - 3) < 0.05   # mean = variance

# Thinning: keep each event of a Poisson(10) stream with probability 0.3.
kept = rng.binomial(rng.poisson(10.0, size=N), 0.3)
assert abs(kept.mean() - 3) < 0.02 and abs(kept.var() - 3) < 0.05


# Hypergeometric: exact mean and variance, including the finite population correction.
def hypergeom_pmf(k, N_pop, K, n):
    return math.comb(K, k) * math.comb(N_pop - K, n - k) / math.comb(N_pop, n)


N_pop, K_mark, n_draw = 50, 12, 10
hp = {k: hypergeom_pmf(k, N_pop, K_mark, n_draw) for k in range(n_draw + 1)}
h_mean = sum(k * q for k, q in hp.items())
h_var = sum(k * k * q for k, q in hp.items()) - h_mean**2
frac = K_mark / N_pop
assert abs(h_mean - n_draw * frac) < 1e-12
assert abs(h_var - n_draw * frac * (1 - frac) * (N_pop - n_draw) / (N_pop - 1)) < 1e-12
assert abs(hypergeom_pmf(2, 52, 4, 5) - 0.0399) < 1e-4       # exactly two aces in a poker hand

# Discrete uniform on {a, ..., b}: variance (m^2 - 1) / 12.
a_u, b_u = 3, 11
vals = range(a_u, b_u + 1)
m_u = len(vals)
mu_u = Fraction(sum(vals), m_u)
assert mu_u == Fraction(a_u + b_u, 2)
assert Fraction(sum(v * v for v in vals), m_u) - mu_u**2 == Fraction(m_u**2 - 1, 12)

# Multinomial: marginals are binomial, and different counts are negatively correlated.
probs = np.array([0.5, 0.3, 0.2])
n_mult = 20
X = rng.multinomial(n_mult, probs, size=N)
assert np.allclose(X.mean(axis=0), n_mult * probs, atol=0.03)
assert abs(np.cov(X[:, 0], X[:, 1])[0, 1] - (-n_mult * 0.5 * 0.3)) < 0.06
```

## Continuous distributions

Continuous distributions describe measurements: times, sizes, proportions, errors. The first few are the continuous partners of the discrete ones above. The exponential and gamma are the geometric and negative binomial with time made continuous, the beta describes an unknown probability, and the normal is where sums end up.

| Distribution | Support | Mean | Variance |
|---|---|---|---|
| Uniform($a, b$) | $[a, b]$ | $\dfrac{a+b}{2}$ | $\dfrac{(b-a)^2}{12}$ |
| Exponential($\lambda$) | $[0, \infty)$ | $\dfrac{1}{\lambda}$ | $\dfrac{1}{\lambda^2}$ |
| Gamma($k, \lambda$) | $(0, \infty)$ | $\dfrac{k}{\lambda}$ | $\dfrac{k}{\lambda^2}$ |
| Beta($\alpha, \beta$) | $(0, 1)$ | $\dfrac{\alpha}{\alpha + \beta}$ | $\dfrac{\alpha\beta}{(\alpha+\beta)^2(\alpha+\beta+1)}$ |
| Normal($\mu, \sigma^2$) | $\mathbb{R}$ | $\mu$ | $\sigma^2$ |
| Log-normal($\mu, \sigma^2$) | $(0, \infty)$ | $e^{\mu + \sigma^2/2}$ | $(e^{\sigma^2} - 1) e^{2\mu + \sigma^2}$ |
| Laplace($\mu, b$) | $\mathbb{R}$ | $\mu$ | $2b^2$ |
| Cauchy($x_0, \gamma$) | $\mathbb{R}$ | none | none |

### Uniform

- **Story.** Every point of $[a, b]$ is equally likely. A random number generator's output, a random phase, a position chosen with no preference.
- **PDF and CDF.** $f(x) = \frac{1}{b - a}$ on $[a, b]$, and $F(x) = \frac{x - a}{b - a}$ there.
- **Mean and variance.** The mean is the midpoint. For Uniform(0, 1), $E[X^2] = \int_0^1 x^2 \, dx = \frac13$, so $\operatorname{Var}(X) = \frac13 - \frac14 = \frac{1}{12}$. Scaling to width $b - a$ multiplies this by $(b-a)^2$.
- **MGF.** $\dfrac{e^{tb} - e^{ta}}{t(b - a)}$ for $t \ne 0$.
- **Why it matters.** Uniform(0, 1) is the raw material of all simulation: every other distribution can be produced from it (see the section on sampling). The order statistics of uniforms are beta distributed.

### Exponential

- **Story.** The waiting time until the next event of a Poisson process with rate $\lambda$: the time to the next request, the next failure, the next radioactive decay.
- **PDF, CDF and survival.** $f(x) = \lambda e^{-\lambda x}$ for $x \ge 0$, $F(x) = 1 - e^{-\lambda x}$ and $S(x) = e^{-\lambda x}$. The survival function follows from the story: the wait exceeds $x$ exactly when a Poisson($\lambda x$) count is zero, which has probability $e^{-\lambda x}$.
- **Mean and variance.** Integrate by parts, or use the survival function: for a non-negative variable $E[X] = \int_0^\infty S(x) \, dx = \int_0^\infty e^{-\lambda x} \, dx = \frac{1}{\lambda}$. Similarly $E[X^2] = \frac{2}{\lambda^2}$, so $\operatorname{Var}(X) = \frac{1}{\lambda^2}$. The standard deviation equals the mean.
- **MGF.** $\int_0^\infty e^{tx} \lambda e^{-\lambda x} \, dx = \dfrac{\lambda}{\lambda - t}$ for $t < \lambda$.
- **Memoryless, constant hazard.** $P(X > s + t \mid X > s) = e^{-\lambda t} = P(X > t)$, and $h(x) = \lambda e^{-\lambda x} / e^{-\lambda x} = \lambda$. A light bulb modeled this way never ages: having burned for 1000 hours tells you nothing about the remaining time. It is the only continuous memoryless distribution.
- **Competing exponentials.** If $X_1, \ldots, X_n$ are independent Exponential($\lambda_i$), then $\min_i X_i$ is Exponential($\lambda_1 + \cdots + \lambda_n$), because $P(\min > x) = \prod_i e^{-\lambda_i x}$. The probability that $X_i$ is the smallest is $\lambda_i / \sum_j \lambda_j$. With three servers whose failures have rates 1, 2 and 3 per year, the first failure comes after $1/6$ of a year on average, and it is the third server's with probability $\frac12$.
- **Median.** $Q(0.5) = \frac{\ln 2}{\lambda} \approx 0.69 / \lambda$, below the mean: the distribution is right-skewed.
- **In practice.** Inter-arrival and service times in queueing models (the M/M/1 queue's two M's), time to failure of components without wear-out, timeouts and backoff analysis.

### Gamma and Erlang

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 340 200" width="340" role="img" aria-label="Gamma densities with rate 1 and shape 1, 2 and 5. Shape 1 is the exponential, highest at zero and decaying. Larger shapes move the peak right and look more symmetric.">
  <g fill="none" stroke="currentColor">
    <path stroke-width="0.8" d="M30 172 L330 172 M30 172 L30 10"/>
    <polyline stroke-width="1.8" points="30.0,14.0 31.9,23.6 33.8,32.6 35.6,41.0 37.5,48.9 39.4,56.4 41.2,63.4 43.1,70.0 45.0,76.2 46.9,82.0 48.8,87.4 50.6,92.6 52.5,97.4 54.4,101.9 56.2,106.1 58.1,110.1 60.0,113.9 61.9,117.4 63.8,120.7 65.6,123.8 67.5,126.7 69.4,129.5 71.2,132.1 73.1,134.5 75.0,136.7 76.9,138.9 78.8,140.9 80.6,142.8 82.5,144.5 84.4,146.2 86.2,147.8 88.1,149.2 90.0,150.6 91.9,151.9 93.8,153.1 95.6,154.3 97.5,155.3 99.4,156.4 101.2,157.3 103.1,158.2 105.0,159.0 106.9,159.8 108.8,160.6 110.6,161.2 112.5,161.9 114.4,162.5 116.2,163.1 118.1,163.6 120.0,164.1 121.9,164.6 123.8,165.1 125.6,165.5 127.5,165.9 129.4,166.2 131.2,166.6 133.1,166.9 135.0,167.2 136.9,167.5 138.8,167.8 140.6,168.0 142.5,168.3 144.4,168.5 146.2,168.7 148.1,168.9 150.0,169.1 151.9,169.3 153.8,169.4 155.6,169.6 157.5,169.7 159.4,169.9 161.2,170.0 163.1,170.1 165.0,170.2 166.9,170.4 168.8,170.5 170.6,170.5 172.5,170.6 174.4,170.7 176.2,170.8 178.1,170.9 180.0,170.9 181.9,171.0 183.8,171.1 185.6,171.1 187.5,171.2 189.4,171.2 191.2,171.3 193.1,171.3 195.0,171.4 196.9,171.4 198.8,171.4 200.6,171.5 202.5,171.5 204.4,171.5 206.2,171.6 208.1,171.6 210.0,171.6 211.9,171.6 213.8,171.7 215.6,171.7 217.5,171.7 219.4,171.7 221.2,171.7 223.1,171.7 225.0,171.8 226.9,171.8 228.8,171.8 230.6,171.8 232.5,171.8 234.4,171.8 236.2,171.8 238.1,171.8 240.0,171.9 241.9,171.9 243.8,171.9 245.6,171.9 247.5,171.9 249.4,171.9 251.2,171.9 253.1,171.9 255.0,171.9 256.9,171.9 258.8,171.9 260.6,171.9 262.5,171.9 264.4,171.9 266.2,171.9 268.1,171.9 270.0,171.9 271.9,172.0 273.8,172.0 275.6,172.0 277.5,172.0 279.4,172.0 281.2,172.0 283.1,172.0 285.0,172.0 286.9,172.0 288.8,172.0 290.6,172.0 292.5,172.0 294.4,172.0 296.2,172.0 298.1,172.0 300.0,172.0 301.9,172.0 303.8,172.0 305.6,172.0 307.5,172.0 309.4,172.0 311.2,172.0 313.1,172.0 315.0,172.0 316.9,172.0 318.8,172.0 320.6,172.0 322.5,172.0 324.4,172.0 326.2,172.0 328.1,172.0 330.0,172.0"/>
    <polyline stroke-width="1.8" stroke-dasharray="6 4" points="30.0,172.0 31.9,162.7 33.8,154.6 35.6,147.4 37.5,141.2 39.4,135.9 41.2,131.3 43.1,127.4 45.0,124.1 46.9,121.4 48.8,119.1 50.6,117.4 52.5,116.0 54.4,115.0 56.2,114.4 58.1,114.0 60.0,113.9 61.9,114.0 63.8,114.3 65.6,114.8 67.5,115.4 69.4,116.2 71.2,117.1 73.1,118.1 75.0,119.1 76.9,120.3 78.8,121.4 80.6,122.7 82.5,124.0 84.4,125.3 86.2,126.6 88.1,127.9 90.0,129.2 91.9,130.6 93.8,131.9 95.6,133.2 97.5,134.5 99.4,135.8 101.2,137.1 103.1,138.3 105.0,139.6 106.9,140.8 108.8,142.0 110.6,143.1 112.5,144.2 114.4,145.3 116.2,146.4 118.1,147.4 120.0,148.4 121.9,149.4 123.8,150.3 125.6,151.2 127.5,152.1 129.4,152.9 131.2,153.8 133.1,154.5 135.0,155.3 136.9,156.0 138.8,156.7 140.6,157.4 142.5,158.1 144.4,158.7 146.2,159.3 148.1,159.9 150.0,160.4 151.9,161.0 153.8,161.5 155.6,162.0 157.5,162.4 159.4,162.9 161.2,163.3 163.1,163.7 165.0,164.1 166.9,164.5 168.8,164.8 170.6,165.2 172.5,165.5 174.4,165.8 176.2,166.1 178.1,166.4 180.0,166.7 181.9,166.9 183.8,167.2 185.6,167.4 187.5,167.6 189.4,167.9 191.2,168.1 193.1,168.3 195.0,168.4 196.9,168.6 198.8,168.8 200.6,169.0 202.5,169.1 204.4,169.3 206.2,169.4 208.1,169.5 210.0,169.7 211.9,169.8 213.8,169.9 215.6,170.0 217.5,170.1 219.4,170.2 221.2,170.3 223.1,170.4 225.0,170.5 226.9,170.5 228.8,170.6 230.6,170.7 232.5,170.8 234.4,170.8 236.2,170.9 238.1,170.9 240.0,171.0 241.9,171.0 243.8,171.1 245.6,171.1 247.5,171.2 249.4,171.2 251.2,171.3 253.1,171.3 255.0,171.3 256.9,171.4 258.8,171.4 260.6,171.4 262.5,171.5 264.4,171.5 266.2,171.5 268.1,171.6 270.0,171.6 271.9,171.6 273.8,171.6 275.6,171.6 277.5,171.7 279.4,171.7 281.2,171.7 283.1,171.7 285.0,171.7 286.9,171.7 288.8,171.8 290.6,171.8 292.5,171.8 294.4,171.8 296.2,171.8 298.1,171.8 300.0,171.8 301.9,171.8 303.8,171.8 305.6,171.9 307.5,171.9 309.4,171.9 311.2,171.9 313.1,171.9 315.0,171.9 316.9,171.9 318.8,171.9 320.6,171.9 322.5,171.9 324.4,171.9 326.2,171.9 328.1,171.9 330.0,171.9"/>
    <polyline stroke-width="1.8" stroke-dasharray="2 3" points="30.0,172.0 31.9,172.0 33.8,172.0 35.6,172.0 37.5,172.0 39.4,172.0 41.2,171.9 43.1,171.8 45.0,171.8 46.9,171.6 48.8,171.5 50.6,171.3 52.5,171.0 54.4,170.7 56.2,170.4 58.1,170.0 60.0,169.6 61.9,169.1 63.8,168.6 65.6,168.0 67.5,167.4 69.4,166.7 71.2,166.1 73.1,165.3 75.0,164.6 76.9,163.8 78.8,163.0 80.6,162.1 82.5,161.3 84.4,160.4 86.2,159.5 88.1,158.6 90.0,157.7 91.9,156.9 93.8,156.0 95.6,155.1 97.5,154.2 99.4,153.4 101.2,152.5 103.1,151.7 105.0,150.9 106.9,150.1 108.8,149.4 110.6,148.6 112.5,147.9 114.4,147.3 116.2,146.6 118.1,146.0 120.0,145.5 121.9,144.9 123.8,144.4 125.6,143.9 127.5,143.5 129.4,143.1 131.2,142.8 133.1,142.5 135.0,142.2 136.9,141.9 138.8,141.7 140.6,141.5 142.5,141.4 144.4,141.3 146.2,141.2 148.1,141.1 150.0,141.1 151.9,141.1 153.8,141.2 155.6,141.3 157.5,141.4 159.4,141.5 161.2,141.6 163.1,141.8 165.0,142.0 166.9,142.2 168.8,142.5 170.6,142.7 172.5,143.0 174.4,143.3 176.2,143.6 178.1,143.9 180.0,144.3 181.9,144.6 183.8,145.0 185.6,145.4 187.5,145.8 189.4,146.2 191.2,146.6 193.1,147.0 195.0,147.4 196.9,147.8 198.8,148.2 200.6,148.7 202.5,149.1 204.4,149.5 206.2,150.0 208.1,150.4 210.0,150.9 211.9,151.3 213.8,151.7 215.6,152.2 217.5,152.6 219.4,153.0 221.2,153.5 223.1,153.9 225.0,154.3 226.9,154.8 228.8,155.2 230.6,155.6 232.5,156.0 234.4,156.4 236.2,156.8 238.1,157.2 240.0,157.6 241.9,158.0 243.8,158.3 245.6,158.7 247.5,159.1 249.4,159.4 251.2,159.8 253.1,160.1 255.0,160.5 256.9,160.8 258.8,161.1 260.6,161.5 262.5,161.8 264.4,162.1 266.2,162.4 268.1,162.7 270.0,163.0 271.9,163.2 273.8,163.5 275.6,163.8 277.5,164.0 279.4,164.3 281.2,164.5 283.1,164.8 285.0,165.0 286.9,165.2 288.8,165.5 290.6,165.7 292.5,165.9 294.4,166.1 296.2,166.3 298.1,166.5 300.0,166.7 301.9,166.9 303.8,167.0 305.6,167.2 307.5,167.4 309.4,167.5 311.2,167.7 313.1,167.8 315.0,168.0 316.9,168.1 318.8,168.3 320.6,168.4 322.5,168.5 324.4,168.7 326.2,168.8 328.1,168.9 330.0,169.0"/>
    <path stroke-width="1.8" d="M170 22 L194 22"/>
    <path stroke-width="1.8" stroke-dasharray="6 4" d="M170 39 L194 39"/>
    <path stroke-width="1.8" stroke-dasharray="2 3" d="M170 56 L194 56"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="30" y="188" text-anchor="middle">0</text><text x="90" y="188" text-anchor="middle">2</text><text x="150" y="188" text-anchor="middle">4</text><text x="210" y="188" text-anchor="middle">6</text><text x="270" y="188" text-anchor="middle">8</text><text x="330" y="188" text-anchor="middle">10</text>
    <text x="200" y="26">k = 1 (exponential)</text><text x="200" y="43">k = 2</text><text x="200" y="60">k = 5</text>
  </g>
</svg>
</div>
<figcaption>Gamma densities with rate 1. Shape 1 is the exponential. Adding more exponential waits moves the mass right and makes it more symmetric; by the central limit theorem a gamma with large shape is close to normal.</figcaption>
</figure>

- **Story.** The waiting time until the $k$-th event of a Poisson process with rate $\lambda$, which is a sum of $k$ independent Exponential($\lambda$) gaps. With integer $k$ this is called the **Erlang** distribution. The gamma allows any shape $k > 0$.
- **PDF.**

$$
f(x) = \frac{\lambda^k}{\Gamma(k)} x^{k-1} e^{-\lambda x}, \qquad x > 0,
$$

  where $\Gamma(k) = \int_0^\infty x^{k-1} e^{-x} \, dx$ is the gamma function, with $\Gamma(k) = (k-1)!$ for integers. The $x^{k-1}$ factor pulls the density to zero at the origin for $k > 1$: it is unlikely that $k$ events all happen almost immediately.
- **CDF.** For integer $k$, use the story: the $k$-th event comes by time $x$ exactly when at least $k$ events occur in $[0, x]$, so

$$
F(x) = P\big(\text{Poisson}(\lambda x) \ge k\big) = 1 - \sum_{j=0}^{k-1} \frac{e^{-\lambda x} (\lambda x)^j}{j!}.
$$

- **Mean and variance.** As a sum of $k$ independent exponentials, $E[X] = \frac{k}{\lambda}$ and $\operatorname{Var}(X) = \frac{k}{\lambda^2}$.
- **MGF.** $\left(\dfrac{\lambda}{\lambda - t}\right)^k$ for $t < \lambda$: the exponential MGF to the $k$-th power. Multiplying MGFs also shows that independent Gamma($k_1, \lambda$) and Gamma($k_2, \lambda$) add to Gamma($k_1 + k_2, \lambda$).
- **Parameterization trap.** "Gamma($\alpha, \beta$)" means shape and **rate** in most Bayesian texts and shape and **scale** ($\theta = 1/\lambda$, mean $k\theta$) in others. NumPy's `rng.gamma(shape, scale)` uses scale.
- **Relations.** Exponential is shape 1. Chi-square with $k$ degrees of freedom is shape $k/2$, rate $\frac12$. Normalized gammas give the beta and Dirichlet. It is the conjugate prior of the Poisson rate and of the exponential rate.
- **In practice.** Total time for $k$ sequential stages (an Erlang service time), positive skewed quantities such as rainfall or claim sizes, priors on rates and precisions in Bayesian models.

### Beta

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 340 200" width="340" role="img" aria-label="Beta densities on the interval from 0 to 1. Beta(1, 1) is flat. Beta(2, 8) peaks near 0.12. Beta(8, 4) peaks near 0.7. Beta(one half, one half) is U-shaped, high at both ends.">
  <g fill="none" stroke="currentColor">
    <path stroke-width="0.8" d="M30 172 L330 172 M30 172 L30 10"/>
    <polyline stroke-width="1.8" points="30.0,134.4 31.9,134.4 33.8,134.4 35.6,134.4 37.5,134.4 39.4,134.4 41.2,134.4 43.1,134.4 45.0,134.4 46.9,134.4 48.8,134.4 50.6,134.4 52.5,134.4 54.4,134.4 56.2,134.4 58.1,134.4 60.0,134.4 61.9,134.4 63.8,134.4 65.6,134.4 67.5,134.4 69.4,134.4 71.2,134.4 73.1,134.4 75.0,134.4 76.9,134.4 78.8,134.4 80.6,134.4 82.5,134.4 84.4,134.4 86.2,134.4 88.1,134.4 90.0,134.4 91.9,134.4 93.8,134.4 95.6,134.4 97.5,134.4 99.4,134.4 101.2,134.4 103.1,134.4 105.0,134.4 106.9,134.4 108.7,134.4 110.6,134.4 112.5,134.4 114.4,134.4 116.3,134.4 118.1,134.4 120.0,134.4 121.9,134.4 123.7,134.4 125.6,134.4 127.5,134.4 129.4,134.4 131.2,134.4 133.1,134.4 135.0,134.4 136.9,134.4 138.8,134.4 140.6,134.4 142.5,134.4 144.4,134.4 146.2,134.4 148.1,134.4 150.0,134.4 151.9,134.4 153.8,134.4 155.6,134.4 157.5,134.4 159.4,134.4 161.2,134.4 163.1,134.4 165.0,134.4 166.9,134.4 168.7,134.4 170.6,134.4 172.5,134.4 174.4,134.4 176.2,134.4 178.1,134.4 180.0,134.4 181.9,134.4 183.8,134.4 185.6,134.4 187.5,134.4 189.4,134.4 191.3,134.4 193.1,134.4 195.0,134.4 196.9,134.4 198.8,134.4 200.6,134.4 202.5,134.4 204.4,134.4 206.2,134.4 208.1,134.4 210.0,134.4 211.9,134.4 213.8,134.4 215.6,134.4 217.5,134.4 219.4,134.4 221.3,134.4 223.1,134.4 225.0,134.4 226.9,134.4 228.8,134.4 230.6,134.4 232.5,134.4 234.4,134.4 236.2,134.4 238.1,134.4 240.0,134.4 241.9,134.4 243.7,134.4 245.6,134.4 247.5,134.4 249.4,134.4 251.2,134.4 253.1,134.4 255.0,134.4 256.9,134.4 258.8,134.4 260.6,134.4 262.5,134.4 264.4,134.4 266.2,134.4 268.1,134.4 270.0,134.4 271.9,134.4 273.8,134.4 275.6,134.4 277.5,134.4 279.4,134.4 281.2,134.4 283.1,134.4 285.0,134.4 286.9,134.4 288.8,134.4 290.6,134.4 292.5,134.4 294.4,134.4 296.2,134.4 298.1,134.4 300.0,134.4 301.9,134.4 303.8,134.4 305.6,134.4 307.5,134.4 309.4,134.4 311.3,134.4 313.1,134.4 315.0,134.4 316.9,134.4 318.8,134.4 320.6,134.4 322.5,134.4 324.4,134.4 326.2,134.4 328.1,134.4 330.0,134.4"/>
    <polyline stroke-width="1.8" stroke-dasharray="6 4" points="30.0,170.7 31.9,154.6 33.8,139.9 35.6,126.5 37.5,114.4 39.4,103.4 41.2,93.6 43.1,84.7 45.0,76.9 46.9,69.9 48.8,63.8 50.6,58.6 52.5,54.0 54.4,50.2 56.2,47.0 58.1,44.4 60.0,42.3 61.9,40.8 63.8,39.8 65.6,39.2 67.5,39.0 69.4,39.3 71.2,39.8 73.1,40.7 75.0,41.8 76.9,43.2 78.8,44.9 80.6,46.8 82.5,48.8 84.4,51.0 86.2,53.4 88.1,55.9 90.0,58.5 91.9,61.2 93.8,64.0 95.6,66.9 97.5,69.8 99.4,72.7 101.2,75.7 103.1,78.7 105.0,81.7 106.9,84.7 108.7,87.7 110.6,90.7 112.5,93.7 114.4,96.6 116.3,99.5 118.1,102.4 120.0,105.2 121.9,107.9 123.7,110.6 125.6,113.3 127.5,115.9 129.4,118.4 131.2,120.9 133.1,123.3 135.0,125.6 136.9,127.8 138.8,130.0 140.6,132.2 142.5,134.2 144.4,136.2 146.2,138.1 148.1,139.9 150.0,141.7 151.9,143.4 153.8,145.0 155.6,146.6 157.5,148.1 159.4,149.5 161.2,150.9 163.1,152.2 165.0,153.5 166.9,154.6 168.7,155.8 170.6,156.8 172.5,157.9 174.4,158.8 176.2,159.7 178.1,160.6 180.0,161.4 181.9,162.2 183.8,162.9 185.6,163.6 187.5,164.2 189.4,164.8 191.3,165.4 193.1,165.9 195.0,166.4 196.9,166.9 198.8,167.3 200.6,167.7 202.5,168.1 204.4,168.4 206.2,168.8 208.1,169.1 210.0,169.3 211.9,169.6 213.8,169.8 215.6,170.0 217.5,170.2 219.4,170.4 221.3,170.6 223.1,170.7 225.0,170.9 226.9,171.0 228.8,171.1 230.6,171.2 232.5,171.3 234.4,171.4 236.2,171.5 238.1,171.5 240.0,171.6 241.9,171.6 243.7,171.7 245.6,171.7 247.5,171.8 249.4,171.8 251.2,171.8 253.1,171.9 255.0,171.9 256.9,171.9 258.8,171.9 260.6,171.9 262.5,171.9 264.4,171.9 266.2,172.0 268.1,172.0 270.0,172.0 271.9,172.0 273.8,172.0 275.6,172.0 277.5,172.0 279.4,172.0 281.2,172.0 283.1,172.0 285.0,172.0 286.9,172.0 288.8,172.0 290.6,172.0 292.5,172.0 294.4,172.0 296.2,172.0 298.1,172.0 300.0,172.0 301.9,172.0 303.8,172.0 305.6,172.0 307.5,172.0 309.4,172.0 311.3,172.0 313.1,172.0 315.0,172.0 316.9,172.0 318.8,172.0 320.6,172.0 322.5,172.0 324.4,172.0 326.2,172.0 328.1,172.0 330.0,172.0"/>
    <polyline stroke-width="1.8" stroke-dasharray="2 3" points="30.0,172.0 31.9,172.0 33.8,172.0 35.6,172.0 37.5,172.0 39.4,172.0 41.2,172.0 43.1,172.0 45.0,172.0 46.9,172.0 48.8,172.0 50.6,172.0 52.5,172.0 54.4,172.0 56.2,172.0 58.1,172.0 60.0,172.0 61.9,172.0 63.8,172.0 65.6,172.0 67.5,172.0 69.4,172.0 71.2,172.0 73.1,172.0 75.0,171.9 76.9,171.9 78.8,171.9 80.6,171.9 82.5,171.9 84.4,171.8 86.2,171.8 88.1,171.7 90.0,171.7 91.9,171.6 93.8,171.5 95.6,171.4 97.5,171.3 99.4,171.2 101.2,171.1 103.1,170.9 105.0,170.7 106.9,170.5 108.7,170.3 110.6,170.0 112.5,169.7 114.4,169.4 116.3,169.1 118.1,168.7 120.0,168.3 121.9,167.8 123.7,167.3 125.6,166.7 127.5,166.1 129.4,165.5 131.2,164.8 133.1,164.0 135.0,163.2 136.9,162.3 138.8,161.4 140.6,160.4 142.5,159.3 144.4,158.2 146.2,157.0 148.1,155.7 150.0,154.4 151.9,153.0 153.8,151.5 155.6,150.0 157.5,148.3 159.4,146.6 161.2,144.9 163.1,143.0 165.0,141.1 166.9,139.1 168.7,137.1 170.6,135.0 172.5,132.8 174.4,130.6 176.2,128.3 178.1,125.9 180.0,123.5 181.9,121.1 183.8,118.6 185.6,116.1 187.5,113.5 189.4,110.9 191.3,108.3 193.1,105.7 195.0,103.1 196.9,100.5 198.8,97.9 200.6,95.4 202.5,92.8 204.4,90.3 206.2,87.8 208.1,85.4 210.0,83.1 211.9,80.8 213.8,78.6 215.6,76.5 217.5,74.5 219.4,72.6 221.3,70.8 223.1,69.2 225.0,67.7 226.9,66.3 228.8,65.1 230.6,64.1 232.5,63.2 234.4,62.5 236.2,62.0 238.1,61.7 240.0,61.6 241.9,61.7 243.7,62.0 245.6,62.5 247.5,63.2 249.4,64.2 251.2,65.4 253.1,66.8 255.0,68.4 256.9,70.2 258.8,72.2 260.6,74.5 262.5,76.9 264.4,79.5 266.2,82.4 268.1,85.4 270.0,88.5 271.9,91.9 273.8,95.3 275.6,98.9 277.5,102.6 279.4,106.4 281.2,110.2 283.1,114.1 285.0,118.1 286.9,122.0 288.8,125.9 290.6,129.8 292.5,133.7 294.4,137.5 296.2,141.1 298.1,144.6 300.0,148.0 301.9,151.3 303.8,154.3 305.6,157.1 307.5,159.7 309.4,162.0 311.3,164.1 313.1,166.0 315.0,167.6 316.9,168.9 318.8,169.9 320.6,170.7 322.5,171.3 324.4,171.7 326.2,171.9 328.1,172.0 330.0,172.0"/>
    <polyline stroke-width="1.8" stroke-dasharray="9 3 2 3" points="30.0,10.8 31.9,25.7 33.8,66.2 35.6,84.8 37.5,96.0 39.4,103.7 41.2,109.3 43.1,113.7 45.0,117.3 46.9,120.2 48.8,122.7 50.6,124.8 52.5,126.7 54.4,128.3 56.2,129.7 58.1,131.0 60.0,132.2 61.9,133.2 63.8,134.2 65.6,135.0 67.5,135.8 69.4,136.6 71.2,137.3 73.1,137.9 75.0,138.5 76.9,139.1 78.8,139.6 80.6,140.1 82.5,140.5 84.4,140.9 86.2,141.3 88.1,141.7 90.0,142.1 91.9,142.4 93.8,142.7 95.6,143.0 97.5,143.3 99.4,143.6 101.2,143.9 103.1,144.1 105.0,144.4 106.9,144.6 108.7,144.8 110.6,145.0 112.5,145.2 114.4,145.4 116.3,145.5 118.1,145.7 120.0,145.9 121.9,146.0 123.7,146.2 125.6,146.3 127.5,146.4 129.4,146.6 131.2,146.7 133.1,146.8 135.0,146.9 136.9,147.0 138.8,147.1 140.6,147.2 142.5,147.3 144.4,147.3 146.2,147.4 148.1,147.5 150.0,147.6 151.9,147.6 153.8,147.7 155.6,147.7 157.5,147.8 159.4,147.8 161.2,147.9 163.1,147.9 165.0,147.9 166.9,148.0 168.7,148.0 170.6,148.0 172.5,148.0 174.4,148.0 176.2,148.0 178.1,148.0 180.0,148.1 181.9,148.0 183.8,148.0 185.6,148.0 187.5,148.0 189.4,148.0 191.3,148.0 193.1,148.0 195.0,147.9 196.9,147.9 198.8,147.9 200.6,147.8 202.5,147.8 204.4,147.7 206.2,147.7 208.1,147.6 210.0,147.6 211.9,147.5 213.8,147.4 215.6,147.3 217.5,147.3 219.4,147.2 221.3,147.1 223.1,147.0 225.0,146.9 226.9,146.8 228.8,146.7 230.6,146.6 232.5,146.4 234.4,146.3 236.2,146.2 238.1,146.0 240.0,145.9 241.9,145.7 243.7,145.5 245.6,145.4 247.5,145.2 249.4,145.0 251.2,144.8 253.1,144.6 255.0,144.4 256.9,144.1 258.8,143.9 260.6,143.6 262.5,143.3 264.4,143.0 266.2,142.7 268.1,142.4 270.0,142.1 271.9,141.7 273.8,141.3 275.6,140.9 277.5,140.5 279.4,140.1 281.2,139.6 283.1,139.1 285.0,138.5 286.9,137.9 288.8,137.3 290.6,136.6 292.5,135.8 294.4,135.0 296.2,134.2 298.1,133.2 300.0,132.2 301.9,131.0 303.8,129.7 305.6,128.3 307.5,126.7 309.4,124.8 311.3,122.7 313.1,120.2 315.0,117.3 316.9,113.7 318.8,109.3 320.6,103.7 322.5,96.0 324.4,84.8 326.2,66.2 328.1,25.7 330.0,10.8"/>
    <path stroke-width="1.8" d="M150 18 L174 18"/>
    <path stroke-width="1.8" stroke-dasharray="6 4" d="M150 35 L174 35"/>
    <path stroke-width="1.8" stroke-dasharray="2 3" d="M150 52 L174 52"/>
    <path stroke-width="1.8" stroke-dasharray="9 3 2 3" d="M150 69 L174 69"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="30" y="188" text-anchor="middle">0</text><text x="105" y="188" text-anchor="middle">0.25</text><text x="180" y="188" text-anchor="middle">0.5</text><text x="255" y="188" text-anchor="middle">0.75</text><text x="330" y="188" text-anchor="middle">1</text>
    <text x="180" y="22">Beta(1, 1)</text><text x="180" y="39">Beta(2, 8)</text><text x="180" y="56">Beta(8, 4)</text><text x="180" y="73">Beta(½, ½)</text>
  </g>
</svg>
</div>
<figcaption>The beta family on the interval from 0 to 1. Beta(1, 1) is uniform. Beta(2, 8) and Beta(8, 4) peak near their modes, 0.125 and 0.7. Beta(½, ½) piles up near 0 and 1.</figcaption>
</figure>

- **Story.** Two stories, both useful. (1) A belief about an unknown probability $p$: Beta($\alpha, \beta$) behaves as if you had seen $\alpha - 1$ successes and $\beta - 1$ failures starting from a flat prior. (2) The $k$-th smallest of $n$ independent Uniform(0, 1) draws is Beta($k, n - k + 1$).
- **Support and parameters.** $(0, 1)$, with shapes $\alpha, \beta > 0$.
- **PDF.**

$$
f(x) = \frac{x^{\alpha - 1} (1 - x)^{\beta - 1}}{B(\alpha, \beta)}, \qquad B(\alpha, \beta) = \int_0^1 x^{\alpha-1}(1-x)^{\beta-1} \, dx = \frac{\Gamma(\alpha) \Gamma(\beta)}{\Gamma(\alpha + \beta)}.
$$

  The CDF is the regularized incomplete beta function, computed numerically.
- **Mean.** Multiply by $x$ and the integral becomes another beta function:

$$
E[X] = \frac{B(\alpha + 1, \beta)}{B(\alpha, \beta)} = \frac{\Gamma(\alpha + 1) \, \Gamma(\alpha + \beta)}{\Gamma(\alpha) \, \Gamma(\alpha + \beta + 1)} = \frac{\alpha}{\alpha + \beta},
$$

  using $\Gamma(z + 1) = z \Gamma(z)$. The same steps give $E[X^2] = \frac{\alpha(\alpha + 1)}{(\alpha + \beta)(\alpha + \beta + 1)}$ and the variance in the table above. The mode is $\frac{\alpha - 1}{\alpha + \beta - 2}$ when both shapes exceed 1.
- **Reading the parameters.** The mean is $\alpha / (\alpha + \beta)$, and $\alpha + \beta$ acts as a sample size: the larger it is, the narrower the distribution. Beta(2, 8) and Beta(20, 80) have the same mean 0.2, but the second is far more concentrated.
- **Relations.** Conjugate prior of the Bernoulli and binomial. If $X \sim$ Gamma($\alpha, \lambda$) and $Y \sim$ Gamma($\beta, \lambda$) are independent, $X / (X + Y) \sim$ Beta($\alpha, \beta$). The Dirichlet generalizes it to more than two categories.
- **In practice.** Bayesian A/B testing (a posterior over each variant's conversion rate), Thompson sampling for bandits, modeling rates and proportions, and priors on probabilities in general.

### Normal

The normal density and the 68-95-99.7 rule are in [Probability](./probability#the-normal-distribution). What matters here is why it is everywhere and how it behaves.

- **PDF and CDF.** $f(x) = \frac{1}{\sigma\sqrt{2\pi}} e^{-(x - \mu)^2 / (2\sigma^2)}$. The CDF has no closed form; it is written $\Phi\left(\frac{x - \mu}{\sigma}\right)$ with $\Phi$ the standard normal CDF, available as `statistics.NormalDist().cdf`.
- **MGF.** $M(t) = e^{\mu t + \sigma^2 t^2 / 2}$. For the standard normal, complete the square: $\int e^{tz} \frac{e^{-z^2/2}}{\sqrt{2\pi}} \, dz = e^{t^2/2} \int \frac{e^{-(z - t)^2/2}}{\sqrt{2\pi}} \, dz = e^{t^2/2}$.
- **Closed under linear combinations.** If $X$ and $Y$ are independent normals, $aX + bY + c$ is normal with mean $a\mu_X + b\mu_Y + c$ and variance $a^2\sigma_X^2 + b^2\sigma_Y^2$. The MGF proof is one line: the exponents add.
- **Why it is everywhere.** (1) The central limit theorem: sums and averages of many independent small effects are approximately normal. (2) Among all distributions with a given mean and variance, the normal has the most entropy, so it is the least committal choice when those two numbers are all you know. (3) It is mathematically convenient: conditionals and marginals of joint normals are normal, which makes Kalman filters, Gaussian processes and linear regression solvable in closed form.
- **Tails.** Normal tails fall off like $e^{-x^2/2}$, extremely fast. A value at least 5 standard deviations above the mean has probability about 1 in 3.5 million. Real data with occasional large outliers (returns, latencies, losses during training) have heavier tails than this, which is the main reason to reach for t, Laplace or log-normal models.
- **In practice.** Measurement noise, errors of averaged estimates (every confidence interval), weight initialization, the noise in diffusion models and the latent prior of a VAE (see [Generative models](../deep-learning/generative-models)).

### Log-normal

- **Story.** A positive quantity that is the **product** of many independent positive factors. Its logarithm is a sum, so by the CLT the logarithm is approximately normal. Growth by random percentages, file sizes, incomes, and response times are often roughly log-normal.
- **Definition.** $X = e^Y$ with $Y \sim$ Normal($\mu, \sigma^2$). The parameters $\mu$ and $\sigma$ describe $\ln X$, **not** $X$.
- **PDF.** By change of variables, $f(x) = \dfrac{1}{x \sigma \sqrt{2\pi}} e^{-(\ln x - \mu)^2 / (2\sigma^2)}$ for $x > 0$. CDF: $\Phi\left(\frac{\ln x - \mu}{\sigma}\right)$.
- **Median and mean.** The median is $e^\mu$, because $\ln$ preserves order. The mean is $E[e^Y] = M_Y(1) = e^{\mu + \sigma^2/2}$, read straight off the normal MGF. The mean is above the median because the long right tail drags it up, and the gap grows quickly with $\sigma$.
- **Quantiles.** $Q(p) = e^{\mu + \sigma z_p}$ where $z_p$ is the standard normal quantile. Since quantiles transform cleanly and means do not, log-normal data are best summarized by percentiles.
- **No MGF.** All moments exist ($E[X^n] = e^{n\mu + n^2\sigma^2/2}$), yet $E[e^{tX}]$ is infinite for every $t > 0$. Having all moments does not guarantee an MGF.
- **In practice.** If latencies or sizes look log-normal, analyze $\ln x$: averages, t-tests and regressions behave much better on the log scale, and a difference in mean log is a ratio of medians.

### Laplace

- **Story.** The difference of two independent Exponential($1/b$) variables (that is, with mean $b$), shifted by $\mu$. Equivalently, an exponential distance from $\mu$ in a random direction.
- **PDF and CDF.**

$$
f(x) = \frac{1}{2b} e^{-\lvert x - \mu \rvert / b},
\qquad
F(x) = \begin{cases} \frac12 e^{(x - \mu)/b} & x < \mu \\ 1 - \frac12 e^{-(x - \mu)/b} & x \ge \mu \end{cases}
$$

- **Mean and variance.** Mean $\mu$ by symmetry. Variance $2b^2$, the sum of the two exponential variances $b^2 + b^2$.
- **MGF.** $\dfrac{e^{\mu t}}{1 - b^2 t^2}$ for $\lvert t \rvert < 1/b$.
- **Why it matters in ML.** The negative log-density is $\lvert x - \mu \rvert / b$ plus a constant. So maximum likelihood with Laplace noise is minimizing absolute error, whose solution is the **median** (robust to outliers), and a Laplace prior on weights gives L1 regularization (the lasso), which drives weights exactly to zero. Compare the Gaussian, which gives squared error, the mean and ridge.
- **In practice.** Robust regression, sparse priors, and the Laplace mechanism of differential privacy, which adds Laplace noise scaled to a query's sensitivity.

### Cauchy: the distribution with no mean

- **Story.** The ratio $Z_1 / Z_2$ of two independent standard normals. Also: shine a light from a point one unit above a line at a uniformly random angle, and record where the beam hits the line.
- **PDF, CDF and quantile.** For location $x_0$ and scale $\gamma$:

$$
f(x) = \frac{1}{\pi \gamma \left(1 + \left(\frac{x - x_0}{\gamma}\right)^2\right)},
\qquad
F(x) = \frac12 + \frac{1}{\pi} \arctan\left(\frac{x - x_0}{\gamma}\right),
$$

  and $Q(p) = x_0 + \gamma \tan\left(\pi\left(p - \frac12\right)\right)$. It is bell-shaped and symmetric about $x_0$, which is its median.
- **No mean.** $E[\lvert X \rvert] = \int \frac{\lvert x \rvert}{\pi(1 + x^2)} \, dx$ diverges, because the integrand behaves like $\frac{1}{\pi \lvert x \rvert}$ far out, and $\int \frac{dx}{x}$ grows like a logarithm. So the mean does not exist, and neither does the variance or the MGF.
- **The consequence.** The average of $n$ independent standard Cauchy variables is again standard Cauchy, no narrower than a single draw (the characteristic function $e^{-\lvert t \rvert}$ shows it). The law of large numbers and the CLT both fail, because their assumptions (a finite mean, a finite variance) fail. A running average of Cauchy data never settles down; it keeps getting knocked away by enormous values. The **sample median** still estimates $x_0$ well.
- **Relations.** Student's t with 1 degree of freedom.
- **Why it matters.** It is the standard counterexample: "averaging always helps" is false without a finite variance. Any time data have power-law tails (some network traffic, file sizes, financial returns), averages can be dominated by a few observations, and medians, trimmed means or log transforms are safer.

### Weibull

- **Story.** A lifetime whose hazard changes as a power of age. It is the minimum-type law of reliability engineering: a chain fails at its weakest link.
- **CDF and PDF.** With shape $k > 0$ and scale $\lambda > 0$, $F(x) = 1 - e^{-(x/\lambda)^k}$ and $f(x) = \frac{k}{\lambda}\left(\frac{x}{\lambda}\right)^{k-1} e^{-(x/\lambda)^k}$ for $x \ge 0$.
- **Hazard.** $h(x) = \frac{k}{\lambda}\left(\frac{x}{\lambda}\right)^{k-1}$. With $k < 1$ the hazard falls with age (infant mortality: units that survive early defects get more reliable), $k = 1$ gives the exponential (constant hazard), and $k > 1$ means wear-out.
- **Mean and variance.** $\lambda \, \Gamma(1 + 1/k)$ and $\lambda^2\left[\Gamma(1 + 2/k) - \Gamma(1 + 1/k)^2\right]$.
- **In practice.** Disk, SSD and component lifetimes, time to churn, wind speeds. Fitting the shape answers the operational question: do these things wear out?

```python
# Exponential: memoryless and constant hazard.
lam_e = 0.5
wait = rng.exponential(1 / lam_e, size=N)
assert abs(wait.mean() - 2) < 0.03 and abs(wait.std() - 2) < 0.03       # sd equals mean
assert abs((wait > 5).sum() / (wait > 3).sum() - math.exp(-lam_e * 2)) < 0.01

# Competing exponentials: the minimum has the summed rate, and the winner is chosen by rate.
rates = np.array([1.0, 2.0, 3.0])
lifetimes = rng.exponential(1 / rates, size=(N, 3))
assert abs(lifetimes.min(axis=1).mean() - 1 / 6) < 0.003
assert abs((lifetimes.argmin(axis=1) == 2).mean() - 0.5) < 0.005

# Gamma: a sum of k exponentials; the Erlang CDF is a Poisson tail.
k_g, lam_g = 3, 2.0
erlang = rng.exponential(1 / lam_g, size=(N, k_g)).sum(axis=1)
assert abs(erlang.mean() - k_g / lam_g) < 0.01 and abs(erlang.var() - k_g / lam_g**2) < 0.02
gamma_np = rng.gamma(shape=k_g, scale=1 / lam_g, size=N)          # NumPy wants the scale
assert abs(gamma_np.mean() - erlang.mean()) < 0.02
x_e = 1.2
erlang_cdf = 1 - sum(poisson_pmf(j, lam_g * x_e) for j in range(k_g))
assert abs((erlang <= x_e).mean() - erlang_cdf) < 0.005

# Beta from uniforms and from gammas.
n_u, k_u = 9, 3
kth = np.sort(rng.random((N, n_u)), axis=1)[:, k_u - 1]          # 3rd smallest of 9
a_b, b_b = k_u, n_u - k_u + 1                                      # Beta(3, 7)
assert abs(kth.mean() - a_b / (a_b + b_b)) < 0.002
g1, g2 = rng.gamma(2.0, size=N), rng.gamma(5.0, size=N)
ratio = g1 / (g1 + g2)                                             # Beta(2, 5)
assert abs(ratio.mean() - 2 / 7) < 0.002
assert abs(ratio.var() - 2 * 5 / (7**2 * 8)) < 0.001

# One-sided 5-sigma tail: about 1 in 3.5 million.
assert 3.4e6 < 1 / (1 - NormalDist().cdf(5)) < 3.6e6

# Log-normal: median e^mu, mean e^(mu + sigma^2 / 2).
mu_ln, s_ln = 1.0, 0.8
ln_draws = rng.lognormal(mean=mu_ln, sigma=s_ln, size=N)          # parameters of the log
assert abs(np.median(ln_draws) / math.exp(mu_ln) - 1) < 0.01
assert abs(ln_draws.mean() / math.exp(mu_ln + s_ln**2 / 2) - 1) < 0.01

# Laplace: difference of two exponentials with mean b; variance 2 b^2.
b_l = 1.5
lap = rng.exponential(b_l, size=N) - rng.exponential(b_l, size=N)
assert abs(lap.var() - 2 * b_l**2) < 0.1
assert abs((lap <= -1).mean() - 0.5 * math.exp(-1 / b_l)) < 0.005

# Cauchy: the ratio of two normals. Averages do not settle; medians do.
cauchy = rng.standard_normal((2000, 1000)) / rng.standard_normal((2000, 1000))
row_means = cauchy.mean(axis=1)                    # 2000 averages of 1000 draws each
row_medians = np.median(cauchy, axis=1)
assert abs((np.abs(row_means) > 1).mean() - 0.5) < 0.05     # still standard Cauchy: P(|C| > 1) = 1/2
assert (np.abs(row_medians) > 0.2).mean() < 0.01            # medians concentrate near 0

# Weibull with shape 1 is exponential; the CDF formula matches.
k_w, lam_w = 2.0, 3.0
weib = lam_w * rng.weibull(k_w, size=N)                     # NumPy's weibull has scale 1
assert abs((weib <= 2).mean() - (1 - math.exp(-((2 / lam_w) ** k_w)))) < 0.005
assert abs(weib.mean() - lam_w * math.gamma(1 + 1 / k_w)) < 0.01
```

## Distributions built from the normal

Three distributions exist mainly because of what happens when you estimate things from normal data. They are the reference distributions for the tests in [Statistics](./statistics). Each is built by squaring, adding and dividing normals.

### Chi-square

- **Story.** If $Z_1, \ldots, Z_k$ are independent standard normals, $Q = Z_1^2 + \cdots + Z_k^2$ has a chi-square distribution with $k$ **degrees of freedom**, written $\chi^2_k$. It is the squared length of a random standard normal vector in $k$ dimensions.
- **PDF.** $f(x) = \dfrac{x^{k/2 - 1} e^{-x/2}}{2^{k/2} \Gamma(k/2)}$ for $x > 0$, which is Gamma($k/2$, rate $\frac12$).
- **Mean and variance.** $E[Z^2] = 1$, and $E[Z^4] = 3$ (from the fourth derivative of $e^{t^2/2}$), so $\operatorname{Var}(Z^2) = 2$. Adding $k$ independent copies gives mean $k$ and variance $2k$.
- **MGF.** $(1 - 2t)^{-k/2}$ for $t < \frac12$.
- **The key fact for statistics.** For a sample of size $n$ from Normal($\mu, \sigma^2$),

$$
\frac{(n - 1) S^2}{\sigma^2} \sim \chi^2_{n-1},
$$

  and $S^2$ is independent of $\bar{X}$. One degree of freedom is used up by estimating the mean, which is the same $n - 1$ as in Bessel's correction in [Statistics](./statistics). This fact gives confidence intervals for a variance and is half of the t distribution.
- **In practice.** Goodness-of-fit and independence tests on count tables ($\sum (O - E)^2 / E$ is approximately chi-square), likelihood ratio tests (twice the log-likelihood ratio is approximately chi-square), and squared Mahalanobis distances (below).

### Student's t

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 340 200" width="340" role="img" aria-label="Standard normal, t with 3 degrees of freedom and standard Cauchy densities. The normal is tallest in the middle and its tails vanish by 4. The t and especially the Cauchy keep visible tails out to 5.">
  <g fill="none" stroke="currentColor">
    <path stroke-width="0.8" d="M30 172 L330 172 M30 172 L30 10"/>
    <polyline stroke-width="1.8" points="30.0,172.0 31.9,172.0 33.8,172.0 35.6,172.0 37.5,172.0 39.4,172.0 41.2,172.0 43.1,172.0 45.0,172.0 46.9,172.0 48.8,172.0 50.6,172.0 52.5,172.0 54.4,172.0 56.2,172.0 58.1,172.0 60.0,171.9 61.9,171.9 63.8,171.9 65.6,171.9 67.5,171.9 69.4,171.8 71.2,171.8 73.1,171.7 75.0,171.7 76.9,171.6 78.8,171.5 80.6,171.4 82.5,171.2 84.4,171.1 86.2,170.9 88.1,170.6 90.0,170.3 91.9,170.0 93.8,169.6 95.6,169.1 97.5,168.6 99.4,167.9 101.2,167.2 103.1,166.4 105.0,165.4 106.9,164.3 108.8,163.1 110.6,161.6 112.5,160.1 114.4,158.3 116.2,156.3 118.1,154.1 120.0,151.7 121.9,149.0 123.8,146.1 125.6,143.0 127.5,139.5 129.4,135.9 131.2,131.9 133.1,127.7 135.0,123.3 136.9,118.6 138.8,113.7 140.6,108.6 142.5,103.3 144.4,97.9 146.2,92.3 148.1,86.7 150.0,81.0 151.9,75.3 153.8,69.7 155.6,64.1 157.5,58.7 159.4,53.5 161.2,48.5 163.1,43.9 165.0,39.6 166.9,35.6 168.8,32.1 170.6,29.1 172.5,26.5 174.4,24.5 176.2,23.1 178.1,22.2 180.0,21.9 181.9,22.2 183.8,23.1 185.6,24.5 187.5,26.5 189.4,29.1 191.2,32.1 193.1,35.6 195.0,39.6 196.9,43.9 198.8,48.5 200.6,53.5 202.5,58.7 204.4,64.1 206.2,69.7 208.1,75.3 210.0,81.0 211.9,86.7 213.8,92.3 215.6,97.9 217.5,103.3 219.4,108.6 221.2,113.7 223.1,118.6 225.0,123.3 226.9,127.7 228.8,131.9 230.6,135.9 232.5,139.5 234.4,143.0 236.2,146.1 238.1,149.0 240.0,151.7 241.9,154.1 243.8,156.3 245.6,158.3 247.5,160.1 249.4,161.6 251.2,163.1 253.1,164.3 255.0,165.4 256.9,166.4 258.8,167.2 260.6,167.9 262.5,168.6 264.4,169.1 266.2,169.6 268.1,170.0 270.0,170.3 271.9,170.6 273.8,170.9 275.6,171.1 277.5,171.2 279.4,171.4 281.2,171.5 283.1,171.6 285.0,171.7 286.9,171.7 288.8,171.8 290.6,171.8 292.5,171.9 294.4,171.9 296.2,171.9 298.1,171.9 300.0,171.9 301.9,172.0 303.8,172.0 305.6,172.0 307.5,172.0 309.4,172.0 311.2,172.0 313.1,172.0 315.0,172.0 316.9,172.0 318.8,172.0 320.6,172.0 322.5,172.0 324.4,172.0 326.2,172.0 328.1,172.0 330.0,172.0"/>
    <polyline stroke-width="1.8" stroke-dasharray="6 4" points="30.0,170.4 31.9,170.3 33.8,170.3 35.6,170.2 37.5,170.1 39.4,170.0 41.2,169.9 43.1,169.8 45.0,169.7 46.9,169.6 48.8,169.5 50.6,169.3 52.5,169.2 54.4,169.0 56.2,168.9 58.1,168.7 60.0,168.6 61.9,168.4 63.8,168.2 65.6,168.0 67.5,167.7 69.4,167.5 71.2,167.2 73.1,166.9 75.0,166.6 76.9,166.3 78.8,166.0 80.6,165.6 82.5,165.2 84.4,164.8 86.2,164.4 88.1,163.9 90.0,163.4 91.9,162.8 93.8,162.2 95.6,161.5 97.5,160.8 99.4,160.1 101.2,159.3 103.1,158.4 105.0,157.5 106.9,156.4 108.8,155.3 110.6,154.1 112.5,152.9 114.4,151.5 116.2,150.0 118.1,148.4 120.0,146.6 121.9,144.7 123.8,142.7 125.6,140.5 127.5,138.1 129.4,135.6 131.2,132.9 133.1,130.0 135.0,126.9 136.9,123.5 138.8,120.0 140.6,116.2 142.5,112.2 144.4,108.0 146.2,103.6 148.1,99.0 150.0,94.2 151.9,89.3 153.8,84.2 155.6,79.1 157.5,73.9 159.4,68.8 161.2,63.8 163.1,58.9 165.0,54.2 166.9,49.8 168.8,45.8 170.6,42.3 172.5,39.3 174.4,36.9 176.2,35.2 178.1,34.1 180.0,33.7 181.9,34.1 183.8,35.2 185.6,36.9 187.5,39.3 189.4,42.3 191.2,45.8 193.1,49.8 195.0,54.2 196.9,58.9 198.8,63.8 200.6,68.8 202.5,73.9 204.4,79.1 206.2,84.2 208.1,89.3 210.0,94.2 211.9,99.0 213.8,103.6 215.6,108.0 217.5,112.2 219.4,116.2 221.2,120.0 223.1,123.5 225.0,126.9 226.9,130.0 228.8,132.9 230.6,135.6 232.5,138.1 234.4,140.5 236.2,142.7 238.1,144.7 240.0,146.6 241.9,148.4 243.8,150.0 245.6,151.5 247.5,152.9 249.4,154.1 251.2,155.3 253.1,156.4 255.0,157.5 256.9,158.4 258.8,159.3 260.6,160.1 262.5,160.8 264.4,161.5 266.2,162.2 268.1,162.8 270.0,163.4 271.9,163.9 273.8,164.4 275.6,164.8 277.5,165.2 279.4,165.6 281.2,166.0 283.1,166.3 285.0,166.6 286.9,166.9 288.8,167.2 290.6,167.5 292.5,167.7 294.4,168.0 296.2,168.2 298.1,168.4 300.0,168.6 301.9,168.7 303.8,168.9 305.6,169.0 307.5,169.2 309.4,169.3 311.2,169.5 313.1,169.6 315.0,169.7 316.9,169.8 318.8,169.9 320.6,170.0 322.5,170.1 324.4,170.2 326.2,170.3 328.1,170.3 330.0,170.4"/>
    <polyline stroke-width="1.8" stroke-dasharray="2 3" points="30.0,167.4 31.9,167.3 33.8,167.2 35.6,167.0 37.5,166.9 39.4,166.8 41.2,166.7 43.1,166.5 45.0,166.4 46.9,166.2 48.8,166.1 50.6,165.9 52.5,165.7 54.4,165.5 56.2,165.4 58.1,165.2 60.0,165.0 61.9,164.7 63.8,164.5 65.6,164.3 67.5,164.1 69.4,163.8 71.2,163.5 73.1,163.3 75.0,163.0 76.9,162.7 78.8,162.3 80.6,162.0 82.5,161.6 84.4,161.3 86.2,160.9 88.1,160.5 90.0,160.0 91.9,159.6 93.8,159.1 95.6,158.6 97.5,158.0 99.4,157.4 101.2,156.8 103.1,156.2 105.0,155.5 106.9,154.7 108.8,154.0 110.6,153.1 112.5,152.2 114.4,151.3 116.2,150.3 118.1,149.2 120.0,148.1 121.9,146.8 123.8,145.5 125.6,144.1 127.5,142.5 129.4,140.9 131.2,139.1 133.1,137.2 135.0,135.2 136.9,132.9 138.8,130.6 140.6,128.0 142.5,125.3 144.4,122.3 146.2,119.1 148.1,115.8 150.0,112.1 151.9,108.3 153.8,104.2 155.6,99.9 157.5,95.4 159.4,90.7 161.2,85.9 163.1,81.0 165.0,76.2 166.9,71.5 168.8,67.0 170.6,62.9 172.5,59.3 174.4,56.3 176.2,54.1 178.1,52.7 180.0,52.3 181.9,52.7 183.8,54.1 185.6,56.3 187.5,59.3 189.4,62.9 191.2,67.0 193.1,71.5 195.0,76.2 196.9,81.0 198.8,85.9 200.6,90.7 202.5,95.4 204.4,99.9 206.2,104.2 208.1,108.3 210.0,112.1 211.9,115.8 213.8,119.1 215.6,122.3 217.5,125.3 219.4,128.0 221.2,130.6 223.1,132.9 225.0,135.2 226.9,137.2 228.8,139.1 230.6,140.9 232.5,142.5 234.4,144.1 236.2,145.5 238.1,146.8 240.0,148.1 241.9,149.2 243.8,150.3 245.6,151.3 247.5,152.2 249.4,153.1 251.2,154.0 253.1,154.7 255.0,155.5 256.9,156.2 258.8,156.8 260.6,157.4 262.5,158.0 264.4,158.6 266.2,159.1 268.1,159.6 270.0,160.0 271.9,160.5 273.8,160.9 275.6,161.3 277.5,161.6 279.4,162.0 281.2,162.3 283.1,162.7 285.0,163.0 286.9,163.3 288.8,163.5 290.6,163.8 292.5,164.1 294.4,164.3 296.2,164.5 298.1,164.7 300.0,165.0 301.9,165.2 303.8,165.4 305.6,165.5 307.5,165.7 309.4,165.9 311.2,166.1 313.1,166.2 315.0,166.4 316.9,166.5 318.8,166.7 320.6,166.8 322.5,166.9 324.4,167.0 326.2,167.2 328.1,167.3 330.0,167.4"/>
    <path stroke-width="1.8" d="M236 22 L260 22"/>
    <path stroke-width="1.8" stroke-dasharray="6 4" d="M236 39 L260 39"/>
    <path stroke-width="1.8" stroke-dasharray="2 3" d="M236 56 L260 56"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="60" y="188" text-anchor="middle">−4</text><text x="120" y="188" text-anchor="middle">−2</text><text x="180" y="188" text-anchor="middle">0</text><text x="240" y="188" text-anchor="middle">2</text><text x="300" y="188" text-anchor="middle">4</text>
    <text x="266" y="26">Normal</text><text x="266" y="43">t, 3 df</text><text x="266" y="60">Cauchy</text>
  </g>
</svg>
</div>
<figcaption>Standard normal, t with 3 degrees of freedom, and Cauchy (t with 1). The t has less mass in the middle and more in the tails; with more degrees of freedom it approaches the normal.</figcaption>
</figure>

- **Story.** If $Z$ is standard normal and $V \sim \chi^2_\nu$ is independent of it,

$$
T = \frac{Z}{\sqrt{V / \nu}}
$$

  has a t distribution with $\nu$ degrees of freedom. The denominator is a noisy estimate of 1. Dividing by it occasionally divides by something small, which produces the heavy tails.
- **Why the t-test uses it.** With normal data, $\frac{\bar{X} - \mu}{\sigma / \sqrt{n}}$ is standard normal and $\frac{(n-1) S^2}{\sigma^2}$ is $\chi^2_{n-1}$, independent of it. Their ratio as above is

$$
\frac{\bar{X} - \mu}{S / \sqrt{n}} \sim t_{n-1},
$$

  and the unknown $\sigma$ cancels. That is the whole derivation of the one-sample t-test and of the $t^*$ values in [Statistics](./statistics#small-samples-the-t-distribution).
- **PDF.** $f(t) = \dfrac{\Gamma\left(\frac{\nu + 1}{2}\right)}{\sqrt{\nu \pi} \, \Gamma\left(\frac{\nu}{2}\right)} \left(1 + \frac{t^2}{\nu}\right)^{-(\nu + 1)/2}$. The tails decay like a power, $\lvert t \rvert^{-(\nu+1)}$, not like $e^{-t^2/2}$.
- **Mean and variance.** Mean 0 for $\nu > 1$ (undefined for $\nu = 1$). Variance $\frac{\nu}{\nu - 2}$ for $\nu > 2$, infinite for $\nu = 2$. Only moments below order $\nu$ exist, and there is no MGF.
- **Limits.** $\nu = 1$ is the Cauchy. As $\nu \to \infty$, $V / \nu \to 1$ by the law of large numbers and $T$ becomes standard normal. The 97.5% quantile drops from 12.71 at $\nu = 1$ to 2.262 at $\nu = 9$ and 1.96 in the limit.
- **In practice.** Small-sample t-tests and intervals, regression coefficient tests, and as a heavy-tailed noise model: robust regression with t errors down-weights outliers instead of being dragged by them.

### F

- **Story.** The ratio of two independent chi-squares, each divided by its degrees of freedom:

$$
F = \frac{U / d_1}{V / d_2}, \qquad U \sim \chi^2_{d_1}, \; V \sim \chi^2_{d_2}.
$$

  It compares two variance estimates. If two samples come from normals with the same variance, the ratio of their sample variances is $F_{n_1 - 1, \, n_2 - 1}$.
- **PDF.** $f(x) = \dfrac{1}{B\left(\frac{d_1}{2}, \frac{d_2}{2}\right)} \left(\frac{d_1}{d_2}\right)^{d_1/2} x^{d_1/2 - 1} \left(1 + \frac{d_1}{d_2} x\right)^{-(d_1 + d_2)/2}$ for $x > 0$.
- **Mean and variance.** $E[F] = \frac{d_2}{d_2 - 2}$ for $d_2 > 2$ (it does not depend on $d_1$), and $\operatorname{Var}(F) = \frac{2 d_2^2 (d_1 + d_2 - 2)}{d_1 (d_2 - 2)^2 (d_2 - 4)}$ for $d_2 > 4$.
- **Relations.** If $T \sim t_\nu$ then $T^2 \sim F_{1, \nu}$: square the numerator $Z$ and it is $\chi^2_1$. Also $1/F_{d_1, d_2}$ is $F_{d_2, d_1}$.
- **In practice.** ANOVA (does any group mean differ? compare variance between groups to variance within groups), the overall F-test of a linear regression, and nested model comparison.

```python
# Chi-square: sums of squared standard normals. Mean k, variance 2k.
k_c = 5
chi2 = (rng.standard_normal((N, k_c)) ** 2).sum(axis=1)
assert abs(chi2.mean() - k_c) < 0.05 and abs(chi2.var() - 2 * k_c) < 0.2
# Same thing as Gamma(k/2, rate 1/2), that is scale 2.
assert abs(rng.gamma(k_c / 2, 2.0, size=N).var() - 2 * k_c) < 0.2

# (n - 1) S^2 / sigma^2 is chi-square with n - 1 degrees of freedom.
n_s, sigma_s = 8, 3.0
samples = rng.normal(10, sigma_s, size=(N, n_s))
scaled = (n_s - 1) * samples.var(axis=1, ddof=1) / sigma_s**2
assert abs(scaled.mean() - (n_s - 1)) < 0.05 and abs(scaled.var() - 2 * (n_s - 1)) < 0.3

# Student's t built from its story; variance nu / (nu - 2); the 97.5% quantile for nu = 9.
nu = 9
t_draws = rng.standard_normal(N) / np.sqrt(rng.chisquare(nu, size=N) / nu)
assert abs(t_draws.var() - nu / (nu - 2)) < 0.03
assert abs(np.quantile(t_draws, 0.975) - 2.262) < 0.03

# The t-statistic from small normal samples follows t with n - 1 df.
t_stat = (samples.mean(axis=1) - 10) / (samples.std(axis=1, ddof=1) / math.sqrt(n_s))
assert abs(np.mean(np.abs(t_stat) > 2.365) - 0.05) < 0.003      # 2.365 = t quantile, 7 df

# F: mean d2 / (d2 - 2); T^2 with nu df has the F(1, nu) mean.
d1, d2 = 4, 12
f_draws = (rng.chisquare(d1, size=N) / d1) / (rng.chisquare(d2, size=N) / d2)
assert abs(f_draws.mean() - d2 / (d2 - 2)) < 0.01
assert abs((t_draws**2).mean() - nu / (nu - 2)) < 0.03
```

## Multivariate distributions

Real data are vectors: the pixels of an image, the features of a user, the probabilities of $K$ classes. Two multivariate distributions carry most of the weight.

### The multivariate normal

A random vector $X \in \mathbb{R}^k$ is **multivariate normal**, $X \sim \mathcal{N}(\mu, \Sigma)$, when every linear combination $a^\top X$ is a (one-dimensional) normal. It is described by a mean vector $\mu$ and a **covariance matrix** $\Sigma$ with $\Sigma_{ij} = \operatorname{Cov}(X_i, X_j)$, which is symmetric and positive semidefinite (positive definite if no component is an exact linear function of the others). When $\Sigma$ is positive definite the density is

$$
f(x) = \frac{1}{(2\pi)^{k/2} \det(\Sigma)^{1/2}} \exp\left(-\frac12 (x - \mu)^\top \Sigma^{-1} (x - \mu)\right).
$$

**Story.** Take a vector $Z$ of $k$ independent standard normals and apply any affine map, $X = \mu + AZ$. Then $X \sim \mathcal{N}(\mu, AA^\top)$. Every multivariate normal arises this way, which is also how you sample one: factor $\Sigma = LL^\top$ with the Cholesky decomposition and set $X = \mu + LZ$.

**The shape.** The density is constant on the ellipsoids $(x - \mu)^\top \Sigma^{-1} (x - \mu) = c$. The eigenvectors of $\Sigma$ are the ellipse's axes and their lengths are proportional to the square roots of its eigenvalues, which is why PCA, the eigendecomposition of a covariance matrix, finds the directions of greatest spread (see [Linear algebra for ML](./linear-algebra)).

**Affine maps stay normal.** If $X \sim \mathcal{N}(\mu, \Sigma)$ then $BX + c \sim \mathcal{N}(B\mu + c, \, B\Sigma B^\top)$. Both rules are the vector versions of "means shift, variances scale by the square".

**Marginals and conditionals.** Split $X$ into two blocks, $X_1$ and $X_2$, with

$$
\mu = \begin{pmatrix} \mu_1 \\ \mu_2 \end{pmatrix}, \qquad
\Sigma = \begin{pmatrix} \Sigma_{11} & \Sigma_{12} \\ \Sigma_{21} & \Sigma_{22} \end{pmatrix}.
$$

- The **marginal** of $X_1$ is $\mathcal{N}(\mu_1, \Sigma_{11})$: just drop the other rows and columns.
- The **conditional** of $X_1$ given $X_2 = x_2$ is normal with

$$
\begin{aligned}
\mu_{1 \mid 2} &= \mu_1 + \Sigma_{12} \Sigma_{22}^{-1} (x_2 - \mu_2), \\
\Sigma_{1 \mid 2} &= \Sigma_{11} - \Sigma_{12} \Sigma_{22}^{-1} \Sigma_{21}.
\end{aligned}
$$

In two dimensions with correlation $\rho$ this reads $E[X_1 \mid X_2 = x_2] = \mu_1 + \rho \frac{\sigma_1}{\sigma_2}(x_2 - \mu_2)$ and $\operatorname{Var}(X_1 \mid X_2) = \sigma_1^2 (1 - \rho^2)$. The conditional mean is a straight line in $x_2$: this is linear regression, and why it is exactly right when the data are jointly normal. The conditional variance does not depend on the observed value and is always smaller than the marginal one: observing a correlated variable can only reduce uncertainty. Gaussian process regression and the Kalman filter are this formula applied repeatedly.

**Uncorrelated means independent, here only.** For a multivariate normal, $\Sigma_{12} = 0$ makes the density factor, so uncorrelated blocks are independent. This is special. Two variables can each be normal and uncorrelated yet dependent if they are not jointly normal (for example, $Y = SX$ with $S$ a random sign independent of $X$).

**Mahalanobis distance.** The quantity in the exponent,

$$
D(x) = \sqrt{(x - \mu)^\top \Sigma^{-1} (x - \mu)},
$$

is the **Mahalanobis distance**: distance measured in standard deviations along each direction of the ellipse, accounting for correlation. Two points at the same Euclidean distance from the mean can be very different. If height and weight are strongly correlated, a tall light person is more unusual than a tall heavy one. Writing $X = \mu + LZ$ shows $D(X)^2 = Z^\top Z$, so for normal data $D^2 \sim \chi^2_k$. That gives a principled outlier threshold: in 2 dimensions, 95% of points have $D^2 \le 5.99$.

**In practice.** Gaussian noise models in regression and Kalman filters, Gaussian processes, the latent space of a VAE (a diagonal-covariance normal, which the reparameterization trick samples as $\mu + \sigma \odot z$), Gaussian mixture models for clustering, linear discriminant analysis, and anomaly detection by Mahalanobis distance.

Gaussian process regression is this conditioning formula applied once; see [Gaussian processes and Bayesian optimization](../ml/gaussian-processes#the-posterior-conditioning-on-data).

The Kalman filter, which applies this conditioning step once per time step, is derived in [Probabilistic graphical models](../ml/graphical-models#continuous-state-the-kalman-filter).

### Dirichlet

- **Story.** A random probability vector. Draw independent $G_j \sim$ Gamma($\alpha_j$, 1) for $j = 1, \ldots, K$ and normalize: $p_j = G_j / \sum_i G_i$. The result lies on the **simplex** (non-negative entries summing to 1) and has a Dirichlet($\alpha_1, \ldots, \alpha_K$) distribution. This is also the standard sampler.
- **PDF.** On the simplex, $f(p) = \dfrac{\Gamma(\alpha_0)}{\prod_j \Gamma(\alpha_j)} \prod_{j=1}^{K} p_j^{\alpha_j - 1}$, with $\alpha_0 = \sum_j \alpha_j$.
- **Mean, variance, covariance.** $E[p_j] = \frac{\alpha_j}{\alpha_0}$, $\operatorname{Var}(p_j) = \frac{\alpha_j(\alpha_0 - \alpha_j)}{\alpha_0^2(\alpha_0 + 1)}$ and $\operatorname{Cov}(p_i, p_j) = -\frac{\alpha_i \alpha_j}{\alpha_0^2(\alpha_0 + 1)}$. As with the beta, the ratios set the mean and the total $\alpha_0$ sets the concentration.
- **Relations.** With $K = 2$ it is the beta: $p_1 \sim$ Beta($\alpha_1, \alpha_2$). Each component alone is Beta($\alpha_j, \alpha_0 - \alpha_j$). It is the conjugate prior of the categorical and multinomial.
- **Reading $\alpha$.** All $\alpha_j = 1$ is uniform over the simplex. Large equal $\alpha_j$ concentrate near the center (nearly equal probabilities). Small $\alpha_j$ below 1 push mass to the corners, giving **sparse** vectors where most probability sits on a few categories.
- **In practice.** Topic models (latent Dirichlet allocation: each document has a Dirichlet-distributed mix of topics), priors and smoothing for categorical counts (add-$\alpha$ smoothing of word counts is the posterior mean under a symmetric Dirichlet prior), and exploration noise in AlphaZero-style tree search.

```python
# Multivariate normal by Cholesky: X = mu + L Z has covariance L L^T.
mu_v = np.array([1.0, -2.0])
Sigma = np.array([[4.0, 2.4], [2.4, 9.0]])                 # sd 2 and 3, correlation 0.4
L = np.linalg.cholesky(Sigma)
Zs = rng.standard_normal((N, 2))
Xv = mu_v + Zs @ L.T
assert np.allclose(Xv.mean(axis=0), mu_v, atol=0.03)
assert np.allclose(np.cov(Xv.T), Sigma, atol=0.1)

# Conditional of X2 given X1: mean is a line with slope S21 / S11, variance S22 - S21^2 / S11.
slope, intercept = np.polyfit(Xv[:, 0], Xv[:, 1], 1)
assert abs(slope - Sigma[1, 0] / Sigma[0, 0]) < 0.01
resid = Xv[:, 1] - (slope * Xv[:, 0] + intercept)
assert abs(resid.var() - (Sigma[1, 1] - Sigma[1, 0] ** 2 / Sigma[0, 0])) < 0.08   # 9 - 1.44 = 7.56

# Squared Mahalanobis distance is chi-square with k = 2 df: P(D^2 <= 5.991) = 0.95.
diff = Xv - mu_v
d2 = np.einsum("ij,jk,ik->i", diff, np.linalg.inv(Sigma), diff)
assert abs(d2.mean() - 2) < 0.02
assert abs((d2 <= 5.991).mean() - 0.95) < 0.003
assert abs((1 - math.exp(-5.991 / 2)) - 0.95) < 1e-3         # chi-square, 2 df, is Exponential(1/2)

# Dirichlet from normalized gammas: means alpha / alpha0, first component Beta(a1, a0 - a1).
alpha = np.array([2.0, 3.0, 5.0])
g = rng.gamma(alpha, size=(N, 3))
dir_draws = g / g.sum(axis=1, keepdims=True)
a0 = alpha.sum()
assert np.allclose(dir_draws.mean(axis=0), alpha / a0, atol=0.003)
assert abs(dir_draws[:, 0].var() - alpha[0] * (a0 - alpha[0]) / (a0**2 * (a0 + 1))) < 0.0005
assert abs(np.cov(dir_draws[:, 0], dir_draws[:, 1])[0, 1] - (-alpha[0] * alpha[1] / (a0**2 * (a0 + 1)))) < 0.0005
assert np.allclose(rng.dirichlet(alpha, size=N).mean(axis=0), alpha / a0, atol=0.003)
```

## The exponential family

Many of the distributions above share one algebraic form. A family is an **exponential family** if its PMF or PDF can be written

$$
p(x \mid \eta) = h(x) \exp\big(\eta^\top T(x) - A(\eta)\big).
$$

- $\eta$ is the **natural parameter**.
- $T(x)$ is the **sufficient statistic**: everything the data say about $\eta$ is in $\sum_i T(x_i)$.
- $A(\eta)$ is the **log-partition function**, the log of the normalizing constant.
- $h(x)$ is a base measure that does not involve the parameter.

**Examples.** Rewrite each PMF or PDF as an exponential and read off the pieces.

| Distribution | Natural parameter $\eta$ | $T(x)$ | $A(\eta)$ |
|---|---|---|---|
| Bernoulli($p$) | $\log \frac{p}{1-p}$ (the logit) | $x$ | $\log(1 + e^\eta)$ |
| Poisson($\lambda$) | $\log \lambda$ | $x$ | $e^\eta$ |
| Exponential($\lambda$) | $-\lambda$ | $x$ | $-\log(-\eta)$ |
| Normal($\mu, \sigma^2$) | $\left(\frac{\mu}{\sigma^2}, -\frac{1}{2\sigma^2}\right)$ | $(x, x^2)$ | $-\frac{\eta_1^2}{4\eta_2} - \frac12 \log(-2\eta_2)$ |

For the Bernoulli: $p^x (1-p)^{1-x} = \exp\left(x \log \frac{p}{1-p} + \log(1-p)\right)$, and $-\log(1-p) = \log(1 + e^\eta)$. The categorical (natural parameters are log-probabilities, and $A$ is the log-sum-exp behind softmax), binomial with known $n$, geometric, gamma, beta, Dirichlet and multivariate normal are all exponential families. The uniform (its support depends on the parameter), the Cauchy, Student's t and mixtures are not.

**Why the form matters.**

1. **Derivatives of $A$ give moments.** $A'(\eta) = E[T(X)]$ and $A''(\eta) = \operatorname{Var}(T(X))$. For the Bernoulli, $A'(\eta) = \frac{e^\eta}{1 + e^\eta} = \sigma(\eta) = p$: the sigmoid function is the derivative of the log-partition function. Since a variance is non-negative, $A$ is convex.
2. **Maximum likelihood is convex and moment-matching.** The log-likelihood of $n$ observations is $\eta^\top \sum_i T(x_i) - nA(\eta)$ plus a constant: linear minus convex, so concave in $\eta$, with no bad local optima. Setting the gradient to zero gives $A'(\hat\eta) = \frac1n \sum_i T(x_i)$: choose the parameter whose expected sufficient statistic equals the observed average.
3. **Generalized linear models.** A GLM sets the natural parameter to a linear function of features, $\eta = w^\top x$, and picks the family to suit the response. Gaussian gives linear regression, Bernoulli gives logistic regression (the logit is the canonical link), Poisson gives Poisson regression with a log link, and categorical gives softmax regression. Each inherits the convex loss above, and its gradient has the same shape for every family: $\sum_i (y_i - A'(w^\top x_i)) \, x_i$, the observed response minus the predicted mean, times the features. This is why the gradients of linear and logistic regression in [Linear and logistic regression](../ml/linear-models) look identical.
4. **Conjugate priors exist** and have a matching exponential-family form, which the next section uses.
5. **Maximum entropy.** The exponential family with sufficient statistic $T$ is the maximum-entropy distribution among those with a given $E[T]$. Fix only the mean of a positive variable and you get the exponential; fix the mean and variance and you get the normal.

The output layer of a neural network classifier is a GLM on learned features, so these properties are why softmax with cross-entropy has such clean gradients.

```python
# Bernoulli in exponential-family form: A(eta) = log(1 + e^eta). A' = sigmoid = p, A'' = p(1 - p).
A_bern = lambda eta: math.log1p(math.exp(eta))
p_ef = 0.3
eta_ef = math.log(p_ef / (1 - p_ef))
h_ef = 1e-4
A1 = (A_bern(eta_ef + h_ef) - A_bern(eta_ef - h_ef)) / (2 * h_ef)
A2 = (A_bern(eta_ef + h_ef) - 2 * A_bern(eta_ef) + A_bern(eta_ef - h_ef)) / h_ef**2
assert abs(A1 - p_ef) < 1e-8 and abs(A2 - p_ef * (1 - p_ef)) < 1e-5
for x_ef in (0, 1):
    assert abs(math.exp(x_ef * eta_ef - A_bern(eta_ef)) - p_ef**x_ef * (1 - p_ef) ** (1 - x_ef)) < 1e-12

# Poisson MLE matches moments: the best rate on a grid is the sample mean.
data_counts = [2, 0, 3, 1, 4, 2, 2]
loglik_pois = lambda lam_: sum(x * math.log(lam_) - lam_ for x in data_counts)
best_rate = max((i / 1000 for i in range(1, 6000)), key=loglik_pois)
assert abs(best_rate - sum(data_counts) / len(data_counts)) < 1e-3
```

Maximizing entropy subject to matching averages yields the softmax and the exponential family; see [Constrained optimization and duality](./constrained-optimization).

## Conjugate priors

In Bayesian inference the posterior is proportional to likelihood times prior. A prior is **conjugate** to a likelihood when the posterior lands in the same family as the prior, so updating on data is just updating the prior's parameters. No integrals are needed.

| Likelihood | Prior | Posterior after the data | How to read the prior |
|---|---|---|---|
| Binomial: $k$ successes in $n$ | Beta($\alpha, \beta$) | Beta($\alpha + k, \; \beta + n - k$) | $\alpha$ prior successes, $\beta$ prior failures |
| Poisson: counts $x_1, \ldots, x_n$ | Gamma($\alpha, \beta$), rate $\beta$ | Gamma($\alpha + \sum_i x_i, \; \beta + n$) | $\alpha$ prior events in $\beta$ prior windows |
| Normal, known $\sigma^2$: mean $\bar{x}$ of $n$ | Normal($\mu_0, \tau_0^2$) | Normal($\mu_n, \tau_n^2$), below | $\mu_0$ is worth $\sigma^2 / \tau_0^2$ observations |
| Multinomial: counts $c_1, \ldots, c_K$ | Dirichlet($\alpha_1, \ldots, \alpha_K$) | Dirichlet($\alpha_1 + c_1, \ldots, \alpha_K + c_K$) | $\alpha_j$ prior observations of category $j$ |

**Why beta-binomial works.** As functions of $p$, the likelihood is $p^k (1-p)^{n-k}$ and the prior is $p^{\alpha - 1}(1-p)^{\beta - 1}$. Their product is $p^{\alpha + k - 1}(1-p)^{\beta + n - k - 1}$, a beta shape. The posterior mean $\frac{\alpha + k}{\alpha + \beta + n}$ sits between the prior mean $\frac{\alpha}{\alpha + \beta}$ and the observed rate $\frac{k}{n}$, weighted by $\alpha + \beta$ against $n$. With little data the prior dominates; with lots of data the data do. Add-one (Laplace) smoothing, $\frac{k + 1}{n + 2}$, is the posterior mean under the uniform Beta(1, 1) prior.

**Normal-normal.** Precisions (inverse variances) add, and the posterior mean is the precision-weighted average of the prior mean and the data:

$$
\frac{1}{\tau_n^2} = \frac{1}{\tau_0^2} + \frac{n}{\sigma^2},
\qquad
\mu_n = \tau_n^2 \left(\frac{\mu_0}{\tau_0^2} + \frac{n \bar{x}}{\sigma^2}\right).
$$

**The predictive side.** Integrating the parameter out gives the distribution of the next observation, and these are distributions in their own right. A Poisson count whose rate has a Gamma($\alpha, \beta$) prior is negative binomial with $r = \alpha$ and $p = \frac{\beta}{\beta + 1}$. That is arrow 15 on the map, and it is why the negative binomial models counts whose rate varies across units. A binomial count with a beta-distributed $p$ is called **beta-binomial**, and a multinomial with a Dirichlet prior is **Dirichlet-multinomial**. Both are overdispersed versions of their parents.

**Worked example: a Bayesian A/B test.** Variant A converts 120 of 1000 visitors and B converts 145 of 1000. Start both at Beta(1, 1). The posteriors are Beta(121, 881) and Beta(146, 856). To estimate $P(p_B > p_A)$, draw from both posteriors many times and count how often B's draw is larger. The answer is about 0.95. This is a direct statement about the parameters, which is what people usually wish a p-value were; the price is that it depends on the prior (here a weak one). Thompson sampling for bandits uses the same posteriors: each round, draw once from each arm's beta and play the arm with the largest draw.

```python
# Beta-binomial update and the A/B comparison by posterior sampling.
post_a = rng.beta(1 + 120, 1 + 880, size=N)
post_b = rng.beta(1 + 145, 1 + 855, size=N)
prob_b_better = (post_b > post_a).mean()
assert 0.93 < prob_b_better < 0.97
assert Fraction(1 + 7, 2 + 10) == Fraction(2, 3)                           # add-one smoothing, 7 of 10

# Gamma-Poisson: the posterior mean moves from alpha / beta toward the sample mean.
alpha_p, beta_p = 2.0, 1.0
obs = [4, 6, 5, 7]
post_mean = (alpha_p + sum(obs)) / (beta_p + len(obs))
assert abs(post_mean - 24 / 5) < 1e-12

# Gamma mixture of Poissons is negative binomial with r = alpha, p = beta / (beta + 1).
mix = rng.poisson(rng.gamma(alpha_p, 1 / beta_p, size=N))
p_mix = beta_p / (beta_p + 1)
for k_mix in range(6):
    nb_pmf = math.comb(k_mix + 1, k_mix) * p_mix**2 * (1 - p_mix) ** k_mix   # r = 2
    assert abs((mix == k_mix).mean() - nb_pmf) < 0.004
assert mix.var() > 1.5 * mix.mean()                                        # overdispersed

# Normal-normal: precisions add, posterior mean is precision-weighted.
mu0, tau0, sigma_n, n_n, xbar = 0.0, 2.0, 4.0, 16, 3.0
prec = 1 / tau0**2 + n_n / sigma_n**2
mu_post = (mu0 / tau0**2 + n_n * xbar / sigma_n**2) / prec
assert abs(prec - 1.25) < 1e-12 and abs(mu_post - 2.4) < 1e-12
```

## Sampling from any distribution

Computers produce uniform random numbers. Everything else is made from them.

**Inverse transform sampling.** If $U \sim$ Uniform(0, 1) and $F$ is a continuous, strictly increasing CDF, then $X = F^{-1}(U)$ has CDF $F$. The proof is one line:

$$
P(X \le x) = P\big(F^{-1}(U) \le x\big) = P\big(U \le F(x)\big) = F(x).
$$

For the exponential, solving $u = 1 - e^{-\lambda x}$ gives $x = -\ln(1 - u)/\lambda$. For the Cauchy, $x = \tan(\pi(u - \frac12))$. For a Weibull, $x = \lambda(-\ln(1 - u))^{1/k}$. With the generalized inverse $Q(u) = \min\{x : F(x) \ge u\}$ the same method samples discrete distributions: build the cumulative sums of the PMF and binary search for the first one that reaches $u$. That is how sampling a token from a language model's softmax works.

**The reverse direction.** If $X$ has continuous CDF $F$, then $F(X) \sim$ Uniform(0, 1). This **probability integral transform** is why p-values are uniform under the null hypothesis, and it is how calibration of probabilistic forecasts is checked.

**When the inverse is not available.** The normal CDF has no closed-form inverse, so samplers use other constructions. The Box-Muller transform turns two uniforms into two independent standard normals: $R = \sqrt{-2 \ln U_1}$ and angle $\Theta = 2\pi U_2$, then $Z_1 = R\cos\Theta$ and $Z_2 = R\sin\Theta$. It works because $R^2$ is $\chi^2_2$, an Exponential with mean 2, and the angle of a standard normal pair is uniform. Other families come from their stories: gammas by summing exponentials (or by rejection sampling for non-integer shapes), betas and Dirichlets by normalizing gammas, chi-square, t and F by their definitions, and multivariate normals by Cholesky. When nothing works, rejection sampling and Markov chain Monte Carlo sample from densities known only up to a constant.

```python
# Inverse CDF sampling for the exponential, using only the standard library.
py_rng = random.Random(11)
lam_s = 4.0
inv_exp = [-math.log(1 - py_rng.random()) / lam_s for _ in range(50_000)]
assert abs(sum(inv_exp) / len(inv_exp) - 1 / lam_s) < 0.005


# Discrete inverse CDF: cumulative sums plus binary search (how a token is sampled).
def sample_categorical(probs_, u):
    cumulative, total = [], 0.0
    for q in probs_:
        total += q
        cumulative.append(total)
    return bisect.bisect_left(cumulative, u * total)


cat_probs = [0.1, 0.6, 0.3]
tally = Counter(sample_categorical(cat_probs, py_rng.random()) for _ in range(50_000))
assert all(abs(tally[i] / 50_000 - cat_probs[i]) < 0.01 for i in range(3))

# Box-Muller: two uniforms give two independent standard normals.
u1, u2 = 1 - rng.random(N), rng.random(N)
radius = np.sqrt(-2 * np.log(u1))
z1, z2 = radius * np.cos(2 * np.pi * u2), radius * np.sin(2 * np.pi * u2)
assert abs(z1.std() - 1) < 0.01 and abs(np.corrcoef(z1, z2)[0, 1]) < 0.01
assert abs((np.abs(z1) <= 1.96).mean() - 0.95) < 0.003

# Probability integral transform: F(X) is uniform.
pit = 1 - np.exp(-lam_s * rng.exponential(1 / lam_s, size=N))
assert np.allclose(np.quantile(pit, [0.1, 0.5, 0.9]), [0.1, 0.5, 0.9], atol=0.005)
```

## Choosing a distribution for data

### Start from the support and the story

Most choices are settled by two questions: what values can the quantity take, and what process produced it?

| The quantity | Start with | Upgrade when |
|---|---|---|
| Yes or no | Bernoulli or binomial | success rates vary across units: beta-binomial |
| One of $K$ categories | Categorical or multinomial | you need a prior or smoothing: Dirichlet |
| Unbounded counts | Poisson | variance well above the mean: negative binomial |
| Draws without replacement | Hypergeometric | the sample is a small fraction of the population: binomial is fine |
| Waiting times, lifetimes | Exponential | hazard rises or falls with age: Weibull or gamma |
| Positive and right-skewed | Log-normal or gamma | heavy power-law tails: model the log, use medians |
| A proportion in $(0, 1)$ | Beta | |
| Real-valued noise | Normal | outliers: Student's t or Laplace |
| A vector of measurements | Multivariate normal | strong non-linearity or several clusters: mixtures |

Then check the cheap diagnostics. Compare the sample mean and variance for counts (the ratio, called the **dispersion index**, is near 1 for a Poisson). Look at skewness and at the ratio of the mean to the median. Plot a histogram on a log scale for positive data. And remember the CLT does not apply to raw data: a mean of many observations may be normal while the observations themselves are nothing like it.

**In systems.** Arrivals from many independent users are close to a Poisson process, so inter-arrival times are near exponential. Service times are often not exponential: they tend to be right-skewed with a long tail, closer to log-normal, and that tail is what p99 latency measures. Retries with independent failure probability are geometric, which is why a fixed retry budget gives a failure probability of $(1-p)^k$, small only if failures really are independent.

**In ML.** The loss is the negative log-likelihood of a distribution, so choosing one is choosing a loss: normal for squared error, Laplace for absolute error, Bernoulli or categorical for cross-entropy, Poisson for count targets. A heavy-tailed target trained with squared error lets a few examples dominate the gradient.

**In A/B testing.** Conversions are binomial and compared through the normal approximation or beta posteriors. Revenue per user is a mix of many zeros and a heavy right tail, so its mean converges slowly and needs far more users than conversion rate does; tests on such metrics often trim or cap values, or compare on a log scale.

### Check the fit with Q-Q plots

A histogram is hard to judge by eye, especially in the tails where the important differences live. A **quantile-quantile (Q-Q) plot** is the standard check:

1. Sort the $n$ observations: $x_{(1)} \le \cdots \le x_{(n)}$.
2. For each $i$, compute the theoretical quantile $q_i = Q\left(\frac{i - 0.5}{n}\right)$ of the candidate distribution. (Other plotting positions exist; this one is common.)
3. Plot the points $(q_i, x_{(i)})$.

If the data come from the candidate distribution, the points lie near a straight line. For a location-scale family you can compare against the standard member: the line's intercept estimates the location and its slope the scale, so you do not need to know the parameters first.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 300 270" width="300" role="img" aria-label="Q-Q plot of 40 Laplace quantiles against normal quantiles. The middle points fall slightly below the diagonal reference line on the right and above it on the left, and the outermost points bend away from it: the S shape of a heavier-tailed distribution.">
  <g fill="none" stroke="currentColor">
    <path stroke-width="0.8" d="M34 226 L290 226 M34 226 L34 12"/>
    <path stroke-width="1" stroke-dasharray="5 4" d="M34 226 L290 12"/>
  </g>
  <g fill="currentColor">
    <circle cx="66.4" cy="212.0" r="3"/>
    <circle cx="86.0" cy="184.3" r="3"/>
    <circle cx="96.5" cy="171.4" r="3"/>
    <circle cx="104.1" cy="163.0" r="3"/>
    <circle cx="110.2" cy="156.6" r="3"/>
    <circle cx="115.4" cy="151.6" r="3"/>
    <circle cx="120.0" cy="147.3" r="3"/>
    <circle cx="124.1" cy="143.7" r="3"/>
    <circle cx="128.0" cy="140.6" r="3"/>
    <circle cx="131.5" cy="137.8" r="3"/>
    <circle cx="134.9" cy="135.3" r="3"/>
    <circle cx="138.1" cy="133.0" r="3"/>
    <circle cx="141.1" cy="130.9" r="3"/>
    <circle cx="144.1" cy="128.9" r="3"/>
    <circle cx="147.0" cy="127.1" r="3"/>
    <circle cx="149.8" cy="125.4" r="3"/>
    <circle cx="152.6" cy="123.9" r="3"/>
    <circle cx="155.3" cy="122.4" r="3"/>
    <circle cx="158.0" cy="121.0" r="3"/>
    <circle cx="160.7" cy="119.6" r="3"/>
    <circle cx="163.3" cy="118.4" r="3"/>
    <circle cx="166.0" cy="117.0" r="3"/>
    <circle cx="168.7" cy="115.6" r="3"/>
    <circle cx="171.4" cy="114.1" r="3"/>
    <circle cx="174.2" cy="112.6" r="3"/>
    <circle cx="177.0" cy="110.9" r="3"/>
    <circle cx="179.9" cy="109.1" r="3"/>
    <circle cx="182.9" cy="107.1" r="3"/>
    <circle cx="185.9" cy="105.0" r="3"/>
    <circle cx="189.1" cy="102.7" r="3"/>
    <circle cx="192.5" cy="100.2" r="3"/>
    <circle cx="196.0" cy="97.4" r="3"/>
    <circle cx="199.9" cy="94.3" r="3"/>
    <circle cx="204.0" cy="90.7" r="3"/>
    <circle cx="208.6" cy="86.4" r="3"/>
    <circle cx="213.8" cy="81.4" r="3"/>
    <circle cx="219.9" cy="75.0" r="3"/>
    <circle cx="227.5" cy="66.6" r="3"/>
    <circle cx="238.0" cy="53.7" r="3"/>
    <circle cx="257.6" cy="26.0" r="3"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="77" y="242" text-anchor="middle">-2</text><text x="162" y="242" text-anchor="middle">0</text><text x="247" y="242" text-anchor="middle">2</text><text x="28" y="194" text-anchor="end">-2</text><text x="28" y="123" text-anchor="end">0</text><text x="28" y="52" text-anchor="end">2</text>
    <text x="162" y="258" text-anchor="middle">normal quantiles</text>
    <text x="42" y="24">data quantiles</text>
    <text x="179" y="197">dashed line: y = x</text>
  </g>
</svg>
</div>
<figcaption>Q-Q plot of 40 Laplace quantiles against the normal. The middle is flatter than the line and the ends bend away from it: an S shape, the signature of tails heavier than the normal's.</figcaption>
</figure>

How to read the departures:

- **S shape** (points below the line on the left, above it on the right at the ends): heavier tails than the candidate. Swap a normal for t or Laplace.
- **Inverted S**: lighter tails than the candidate.
- **Convex curve** (bending upward): right skew. Consider the log-normal, gamma or a log transform.
- **A few points far off at the ends only**: outliers, which deserve a look before any modeling choice.

Formal tests (Kolmogorov-Smirnov, Shapiro-Wilk, Anderson-Darling) turn this into a p-value, but with large samples they reject every model for trivial departures and with small samples they miss real ones. The plot shows **how** the fit fails, which is what you need to choose a better model. To compare candidate families on the same data, fit each by maximum likelihood and compare log-likelihoods penalized for the number of parameters (AIC or BIC), or check predictions on held-out data.

```python
# Q-Q diagnostics: correlation between sorted data and theoretical normal quantiles.
Zq = NormalDist()
n_q = 400
plot_pos = [(i - 0.5) / n_q for i in range(1, n_q + 1)]
normal_q = np.array([Zq.inv_cdf(p) for p in plot_pos])


def qq_correlation(sample):
    return np.corrcoef(normal_q, np.sort(sample))[0, 1]


assert qq_correlation(rng.normal(5, 2, n_q)) > 0.99                    # straight line
assert qq_correlation(rng.exponential(1.0, n_q)) < 0.97               # skewed: curved
assert qq_correlation(np.log(rng.lognormal(0, 1, n_q))) > 0.99         # log fixes a log-normal

# Slope and intercept of the Q-Q line estimate scale and location.
slope_q, icpt_q = np.polyfit(normal_q, np.sort(rng.normal(5, 2, n_q)), 1)
assert abs(slope_q - 2) < 0.3 and abs(icpt_q - 5) < 0.3

# Dispersion index: about 1 for Poisson counts, well above 1 for a gamma mixture.
pois_counts = rng.poisson(4.0, size=5000)
mixed_counts = rng.poisson(rng.gamma(2.0, 2.0, size=5000))
assert abs(pois_counts.var() / pois_counts.mean() - 1) < 0.1
assert mixed_counts.var() / mixed_counts.mean() > 2.5                  # theory: 1 + scale = 3
```

## Estimating a density from data: histograms and kernel density estimation

Everything above assumes a named family fits. Sometimes none does: the data have two peaks, a shoulder, or a shape no story predicts. Then the problem is turned around. You have samples $x_1, \ldots, x_n$ from an unknown density $f$, and you want an estimate $\hat{f}$ of the whole curve without committing to a formula for it. This is called **nonparametric density estimation**, and its two standard tools are the histogram and the kernel density estimate.

### Histograms and their two arbitrary choices

A histogram cuts the line into bins of width $w$ starting at an origin $x_0$, counts the samples in each bin, and divides by $n w$ so that the bars have total area 1. The estimate inside a bin is

$$
\hat{f}(x) = \frac{\text{number of samples in the bin containing } x}{n \, w}.
$$

Both $w$ and $x_0$ are your choice, and both change the picture.

- **Bin width is a bias-variance tradeoff.** A bar reports the average of $f$ over its bin. Wide bins average away real structure (bias that grows with $w$). Narrow bins hold only a few samples each, so their heights are mostly counting noise (variance proportional to $1/(nw)$). Balancing the two gives a best width that shrinks like $n^{-1/3}$, slowly: a thousand times more data only earns bins ten times narrower.
- **Bin origin should not matter, and does.** Sliding every bin edge by half a bin can move a peak, split it in two or hide it. The code below draws 400 samples from two well-separated normals and bins them at width 2: with edges at even numbers the four bars are roughly level and the data look uniform, and with edges at odd numbers the two peaks and the nearly empty gap between them are obvious.

A histogram is also a step function, although the density it estimates is usually smooth.

### A bump on every sample

**Kernel density estimation** (KDE) removes the bin origin and the steps. Put a small smooth bump of area $1/n$ on top of every sample and add the bumps up:

$$
\hat{f}_h(x) = \frac{1}{n h} \sum_{i=1}^{n} K\!\left(\frac{x - x_i}{h}\right).
$$

$K$ is the **kernel**, a fixed density centered at 0 (most often the standard normal density), and $h > 0$ is the **bandwidth**, the width of each bump. Because each term integrates to $1/n$, the estimate is a density for every $h$. With a Gaussian kernel it is a [Gaussian mixture](../ml/clustering#gaussian-mixture-models-and-em) with one equal-weight component per sample, all of standard deviation $h$. A histogram asks "how many samples share my bin?"; a KDE asks "how many samples are near me, weighted by closeness?", so there is no grid to place. (The word kernel is used here for a bump-shaped weight. The [kernels of SVMs](../ml/svm-and-knn#kernels) are similarity functions; the Gaussian one happens to be both.)

**The kernel matters little; the bandwidth matters a lot.** Swapping the Gaussian for a triangle, a box or the theoretically best kernel (a parabola, the Epanechnikov kernel) changes the error by a few percent once each is used with its own best bandwidth. Changing $h$ by a factor of 3 changes the conclusion. Too small, and the estimate is a comb of spikes, one per sample, reporting structure that the next sample would not reproduce (high variance). Too large, and the bumps blur into one mound that hides real peaks (high bias). It is the histogram's tradeoff again, with a better payoff: for smooth densities the best $h$ shrinks like $n^{-1/5}$ and the error falls like $n^{-4/5}$, against $n^{-2/3}$ for the histogram.

<figure>
<svg viewBox="0 0 340 318" width="340" role="img" aria-label="Three kernel density estimates of the same 400 samples from a two-peaked density. With bandwidth 0.04 the curve is a comb of narrow spikes. With bandwidth 0.18 it follows the two true peaks. With bandwidth 1.5 the peaks are low and wide and the valley between them is mostly filled in.">
  <text x="20" y="16" fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">h = 0.04: undersmoothed, spiky</text>
  <path fill="none" stroke="currentColor" stroke-width="0.8" d="M20 90 L320 90"/>
  <polyline fill="none" stroke="currentColor" stroke-width="1" stroke-dasharray="4 3" opacity="0.5" points="20.0,90.0 25.0,90.0 30.0,90.0 35.0,90.0 40.0,90.0 45.0,89.9 50.0,89.8 55.0,89.5 60.0,88.9 65.0,87.7 70.0,85.5 75.0,82.2 80.0,77.6 85.0,72.0 90.0,66.1 95.0,60.9 100.0,57.7 105.0,57.2 110.0,59.6 115.0,64.2 120.0,70.0 125.0,75.8 130.0,80.8 135.0,84.6 140.0,87.1 145.0,88.6 150.0,89.3 155.0,89.7 160.0,89.9 165.0,90.0 170.0,90.0 175.0,90.0 180.0,89.9 185.0,89.7 190.0,89.3 195.0,88.6 200.0,87.1 205.0,84.6 210.0,80.8 215.0,75.8 220.0,70.0 225.0,64.2 230.0,59.6 235.0,57.2 240.0,57.7 245.0,60.9 250.0,66.1 255.0,72.0 260.0,77.6 265.0,82.2 270.0,85.5 275.0,87.7 280.0,88.9 285.0,89.5 290.0,89.8 295.0,89.9 300.0,90.0 305.0,90.0 310.0,90.0 315.0,90.0 320.0,90.0"/>
  <polyline fill="none" stroke="currentColor" stroke-width="1.6" points="20.0,90.0 21.0,90.0 22.0,90.0 23.0,90.0 24.0,90.0 25.0,90.0 26.0,90.0 27.0,90.0 28.0,90.0 29.0,90.0 30.0,90.0 31.0,90.0 32.0,90.0 33.0,90.0 34.0,90.0 35.0,90.0 36.0,90.0 37.0,90.0 38.0,90.0 39.0,90.0 40.0,90.0 41.0,90.0 42.0,90.0 43.0,90.0 44.0,90.0 45.0,90.0 46.0,90.0 47.0,90.0 48.0,90.0 49.0,90.0 50.0,90.0 51.0,90.0 52.0,90.0 53.0,90.0 54.0,90.0 55.0,90.0 56.0,90.0 57.0,90.0 58.0,89.9 59.0,89.6 60.0,88.8 61.0,88.0 62.0,88.1 63.0,89.0 64.0,89.7 65.0,89.7 66.0,89.1 67.0,87.6 68.0,85.5 69.0,83.3 70.0,82.2 71.0,82.5 72.0,83.1 73.0,82.9 74.0,82.7 75.0,83.3 76.0,83.8 77.0,82.6 78.0,81.0 79.0,79.6 80.0,76.8 81.0,72.7 82.0,70.1 83.0,70.3 84.0,71.8 85.0,72.4 86.0,72.1 87.0,71.4 88.0,69.6 89.0,67.0 90.0,66.3 91.0,66.6 92.0,63.3 93.0,56.8 94.0,51.7 95.0,50.6 96.0,53.3 97.0,56.3 98.0,55.3 99.0,51.4 100.0,46.7 101.0,42.9 102.0,40.3 103.0,39.3 104.0,41.6 105.0,47.6 106.0,56.1 107.0,63.3 108.0,66.5 109.0,68.1 110.0,71.0 111.0,73.1 112.0,71.9 113.0,67.7 114.0,62.4 115.0,60.2 116.0,63.0 117.0,66.8 118.0,68.9 119.0,70.7 120.0,73.5 121.0,75.9 122.0,76.6 123.0,76.5 124.0,76.2 125.0,76.1 126.0,76.3 127.0,77.3 128.0,79.5 129.0,82.5 130.0,85.2 131.0,87.0 132.0,88.3 133.0,89.3 134.0,89.6 135.0,89.0 136.0,88.2 137.0,88.0 138.0,88.5 139.0,88.7 140.0,88.1 141.0,88.0 142.0,88.7 143.0,89.5 144.0,89.9 145.0,90.0 146.0,90.0 147.0,90.0 148.0,90.0 149.0,90.0 150.0,90.0 151.0,90.0 152.0,90.0 153.0,90.0 154.0,90.0 155.0,90.0 156.0,90.0 157.0,90.0 158.0,90.0 159.0,90.0 160.0,90.0 161.0,90.0 162.0,90.0 163.0,90.0 164.0,90.0 165.0,90.0 166.0,90.0 167.0,90.0 168.0,90.0 169.0,90.0 170.0,90.0 171.0,90.0 172.0,90.0 173.0,90.0 174.0,90.0 175.0,90.0 176.0,90.0 177.0,90.0 178.0,90.0 179.0,89.9 180.0,89.6 181.0,88.9 182.0,88.1 183.0,88.1 184.0,88.9 185.0,89.7 186.0,89.9 187.0,90.0 188.0,90.0 189.0,90.0 190.0,89.9 191.0,89.4 192.0,88.5 193.0,87.9 194.0,88.4 195.0,89.2 196.0,89.8 197.0,89.8 198.0,89.3 199.0,88.1 200.0,86.8 201.0,86.2 202.0,86.1 203.0,85.6 204.0,85.1 205.0,85.1 206.0,84.3 207.0,81.4 208.0,77.8 209.0,76.7 210.0,78.7 211.0,80.3 212.0,79.1 213.0,76.8 214.0,75.2 215.0,73.9 216.0,72.0 217.0,69.4 218.0,67.1 219.0,65.8 220.0,65.5 221.0,66.5 222.0,68.3 223.0,70.1 224.0,71.2 225.0,71.2 226.0,70.4 227.0,70.3 228.0,70.4 229.0,69.5 230.0,66.4 231.0,60.8 232.0,53.4 233.0,47.7 234.0,45.6 235.0,43.5 236.0,40.1 237.0,40.2 238.0,45.7 239.0,51.8 240.0,54.3 241.0,56.6 242.0,61.1 243.0,65.3 244.0,65.8 245.0,64.0 246.0,65.5 247.0,70.6 248.0,73.7 249.0,71.8 250.0,67.0 251.0,64.6 252.0,67.4 253.0,71.4 254.0,72.6 255.0,72.9 256.0,75.9 257.0,80.4 258.0,83.2 259.0,83.6 260.0,80.9 261.0,75.9 262.0,73.4 263.0,76.6 264.0,81.9 265.0,85.3 266.0,86.0 267.0,85.0 268.0,83.3 269.0,82.5 270.0,83.1 271.0,85.1 272.0,87.4 273.0,88.1 274.0,87.9 275.0,88.2 276.0,89.1 277.0,89.7 278.0,90.0 279.0,90.0 280.0,90.0 281.0,90.0 282.0,90.0 283.0,90.0 284.0,90.0 285.0,90.0 286.0,90.0 287.0,90.0 288.0,90.0 289.0,90.0 290.0,90.0 291.0,90.0 292.0,90.0 293.0,90.0 294.0,90.0 295.0,90.0 296.0,90.0 297.0,90.0 298.0,90.0 299.0,90.0 300.0,90.0 301.0,90.0 302.0,90.0 303.0,90.0 304.0,90.0 305.0,90.0 306.0,90.0 307.0,90.0 308.0,90.0 309.0,90.0 310.0,90.0 311.0,90.0 312.0,90.0 313.0,90.0 314.0,90.0 315.0,90.0 316.0,90.0 317.0,90.0 318.0,90.0 319.0,90.0 320.0,90.0"/>
  <text x="20" y="116" fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">h = 0.18: chosen by leave-one-out</text>
  <path fill="none" stroke="currentColor" stroke-width="0.8" d="M20 190 L320 190"/>
  <polyline fill="none" stroke="currentColor" stroke-width="1" stroke-dasharray="4 3" opacity="0.5" points="20.0,190.0 25.0,190.0 30.0,190.0 35.0,190.0 40.0,190.0 45.0,189.9 50.0,189.8 55.0,189.5 60.0,188.9 65.0,187.7 70.0,185.5 75.0,182.2 80.0,177.6 85.0,172.0 90.0,166.1 95.0,160.9 100.0,157.7 105.0,157.2 110.0,159.6 115.0,164.2 120.0,170.0 125.0,175.8 130.0,180.8 135.0,184.6 140.0,187.1 145.0,188.6 150.0,189.3 155.0,189.7 160.0,189.9 165.0,190.0 170.0,190.0 175.0,190.0 180.0,189.9 185.0,189.7 190.0,189.3 195.0,188.6 200.0,187.1 205.0,184.6 210.0,180.8 215.0,175.8 220.0,170.0 225.0,164.2 230.0,159.6 235.0,157.2 240.0,157.7 245.0,160.9 250.0,166.1 255.0,172.0 260.0,177.6 265.0,182.2 270.0,185.5 275.0,187.7 280.0,188.9 285.0,189.5 290.0,189.8 295.0,189.9 300.0,190.0 305.0,190.0 310.0,190.0 315.0,190.0 320.0,190.0"/>
  <polyline fill="none" stroke="currentColor" stroke-width="1.6" points="20.0,190.0 25.0,190.0 30.0,190.0 35.0,190.0 40.0,190.0 45.0,190.0 50.0,189.9 55.0,189.6 60.0,188.8 65.0,187.1 70.0,184.4 75.0,180.9 80.0,176.3 85.0,170.7 90.0,163.9 95.0,156.8 100.0,153.0 105.0,155.7 110.0,162.2 115.0,167.7 120.0,172.4 125.0,177.7 130.0,182.9 135.0,186.7 140.0,188.5 145.0,189.4 150.0,189.8 155.0,190.0 160.0,190.0 165.0,190.0 170.0,189.9 175.0,189.8 180.0,189.5 185.0,189.4 190.0,189.1 195.0,188.3 200.0,186.3 205.0,183.0 210.0,178.5 215.0,173.8 220.0,170.0 225.0,166.3 230.0,160.3 235.0,155.2 240.0,156.7 245.0,163.1 250.0,169.2 255.0,174.2 260.0,178.5 265.0,181.9 270.0,185.0 275.0,187.6 280.0,189.2 285.0,189.8 290.0,190.0 295.0,190.0 300.0,190.0 305.0,190.0 310.0,190.0 315.0,190.0 320.0,190.0"/>
  <text x="20" y="216" fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">h = 1.5: oversmoothed</text>
  <path fill="none" stroke="currentColor" stroke-width="0.8" d="M20 290 L320 290"/>
  <polyline fill="none" stroke="currentColor" stroke-width="1" stroke-dasharray="4 3" opacity="0.5" points="20.0,290.0 25.0,290.0 30.0,290.0 35.0,290.0 40.0,290.0 45.0,289.9 50.0,289.8 55.0,289.5 60.0,288.9 65.0,287.7 70.0,285.5 75.0,282.2 80.0,277.6 85.0,272.0 90.0,266.1 95.0,260.9 100.0,257.7 105.0,257.2 110.0,259.6 115.0,264.2 120.0,270.0 125.0,275.8 130.0,280.8 135.0,284.6 140.0,287.1 145.0,288.6 150.0,289.3 155.0,289.7 160.0,289.9 165.0,290.0 170.0,290.0 175.0,290.0 180.0,289.9 185.0,289.7 190.0,289.3 195.0,288.6 200.0,287.1 205.0,284.6 210.0,280.8 215.0,275.8 220.0,270.0 225.0,264.2 230.0,259.6 235.0,257.2 240.0,257.7 245.0,260.9 250.0,266.1 255.0,272.0 260.0,277.6 265.0,282.2 270.0,285.5 275.0,287.7 280.0,288.9 285.0,289.5 290.0,289.8 295.0,289.9 300.0,290.0 305.0,290.0 310.0,290.0 315.0,290.0 320.0,290.0"/>
  <polyline fill="none" stroke="currentColor" stroke-width="1.6" points="20.0,286.9 25.0,286.4 30.0,285.8 35.0,285.3 40.0,284.7 45.0,284.1 50.0,283.5 55.0,282.8 60.0,282.2 65.0,281.6 70.0,281.1 75.0,280.6 80.0,280.1 85.0,279.8 90.0,279.5 95.0,279.2 100.0,279.1 105.0,279.0 110.0,279.0 115.0,279.0 120.0,279.2 125.0,279.3 130.0,279.5 135.0,279.8 140.0,280.0 145.0,280.2 150.0,280.4 155.0,280.6 160.0,280.7 165.0,280.8 170.0,280.8 175.0,280.7 180.0,280.6 185.0,280.5 190.0,280.3 195.0,280.1 200.0,279.9 205.0,279.7 210.0,279.5 215.0,279.3 220.0,279.2 225.0,279.1 230.0,279.1 235.0,279.2 240.0,279.3 245.0,279.5 250.0,279.8 255.0,280.1 260.0,280.5 265.0,281.0 270.0,281.5 275.0,282.1 280.0,282.7 285.0,283.3 290.0,283.9 295.0,284.5 300.0,285.1 305.0,285.6 310.0,286.2 315.0,286.7 320.0,287.1"/>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="37" y="306" text-anchor="middle">-4</text>
    <text x="103" y="306" text-anchor="middle">-2</text>
    <text x="170" y="306" text-anchor="middle">0</text>
    <text x="237" y="306" text-anchor="middle">2</text>
    <text x="303" y="306" text-anchor="middle">4</text>
  </g>
</svg>
<figcaption>One sample of 400 points from a two-peaked density (dashed), estimated with three bandwidths. The kernel is Gaussian in all three; only the bandwidth changes.</figcaption>
</figure>

### Choosing the bandwidth

**Silverman's rule of thumb** is the default in most libraries:

$$
h = 0.9 \, \min\!\left(\hat{\sigma}, \frac{\text{IQR}}{1.34}\right) n^{-1/5},
$$

where $\hat\sigma$ is the sample standard deviation and IQR the interquartile range. It comes from working out the error-minimizing bandwidth **under the assumption that the data are roughly normal** (for a normal, $\text{IQR}/1.34 \approx \sigma$; the minimum guards against outliers inflating $\hat\sigma$). When the assumption holds it is hard to beat. It fails on multimodal data, because the overall spread then measures the distance between the peaks, not the width of each. On the two-peak data below the peaks have standard deviation 0.5 but the sample has standard deviation 2.1, so the rule picks $h \approx 0.56$, wider than the peaks themselves.

**Leave-one-out likelihood** lets the data vote. A good density estimate should give high density to data it has not seen. So for each candidate $h$, score every sample under the KDE built from the other $n - 1$ samples and average the logs:

$$
\operatorname{LOO}(h) = \frac{1}{n} \sum_{i=1}^{n} \log \hat{f}_{h, -i}(x_i),
\qquad
\hat{f}_{h, -i}(x) = \frac{1}{(n-1) h} \sum_{j \ne i} K\!\left(\frac{x - x_j}{h}\right).
$$

Leaving the point out is essential. Scoring each sample under a KDE that includes its own bump rewards $h \to 0$ without limit, since every sample then sits on a spike of height proportional to $1/h$. With the point removed, a tiny $h$ leaves it in a region of nearly zero density and is punished. This is ordinary cross-validation with log-likelihood as the score, and it costs $O(n^2)$ kernel evaluations per candidate.

```python
kde_rng = np.random.default_rng(7)                  # a separate generator, so later blocks are unaffected
kde_data = np.concatenate([kde_rng.normal(-2.0, 0.5, 200), kde_rng.normal(2.0, 0.5, 200)])

# Bin origin: same data, same width 2, edges shifted by half a bin.
even_edges, _ = np.histogram(kde_data, bins=[-4, -2, 0, 2, 4])
odd_edges, _ = np.histogram(kde_data, bins=[-5, -3, -1, 1, 3, 5])
assert all(80 <= c <= 120 for c in even_edges)                  # looks uniform
assert odd_edges[2] < 20 and odd_edges[1] > 170 and odd_edges[3] > 170  # two peaks and a gap


def gaussian_kde(points, data, h):
    """Average of Gaussian bumps of width h, one per sample. O(len(points) * len(data)) time and space."""
    z = (points[:, None] - data[None, :]) / h
    return np.exp(-0.5 * z**2).sum(axis=1) / (len(data) * h * math.sqrt(2 * math.pi))


def loo_log_likelihood(data, h):
    """Mean log density of each sample under the KDE of the other n - 1 samples. O(n^2)."""
    n = len(data)
    bumps = np.exp(-0.5 * ((data[:, None] - data[None, :]) / h) ** 2)
    np.fill_diagonal(bumps, 0.0)                                # leave the point itself out
    density = bumps.sum(axis=1) / ((n - 1) * h * math.sqrt(2 * math.pi))
    return np.log(density + 1e-300).mean()


def silverman_bandwidth(data):
    q75, q25 = np.percentile(data, [75, 25])
    return 0.9 * min(data.std(ddof=1), (q75 - q25) / 1.34) * len(data) ** (-0.2)


kde_grid = np.linspace(-8, 8, 3201)
kde_dx = kde_grid[1] - kde_grid[0]
for h_try in (0.05, 0.2, 1.0):                                  # a density for every bandwidth
    assert abs(gaussian_kde(kde_grid, kde_data, h_try).sum() * kde_dx - 1) < 1e-6

kde_bandwidths = np.geomspace(0.02, 3.0, 40)
h_loo = kde_bandwidths[int(np.argmax([loo_log_likelihood(kde_data, h) for h in kde_bandwidths]))]
h_silverman = silverman_bandwidth(kde_data)
assert 0.1 < h_loo < 0.3                                        # about 0.18: narrower than a peak (0.5)
assert 0.5 < h_silverman < 0.65 and h_silverman > 2.5 * h_loo   # about 0.56: fooled by the gap between peaks

# Judge each choice against the true density (possible only because this is a simulation).
kde_truth = sum(np.exp(-0.5 * ((kde_grid - m) / 0.5) ** 2) for m in (-2.0, 2.0)) / (2 * 0.5 * math.sqrt(2 * math.pi))


def kde_squared_error(h):
    return ((gaussian_kde(kde_grid, kde_data, h) - kde_truth) ** 2).sum() * kde_dx


assert kde_squared_error(h_loo) < kde_squared_error(h_silverman) / 4    # about 0.003 against 0.025
assert kde_squared_error(h_loo) < kde_squared_error(0.02) / 4           # undersmoothing is also worse
assert kde_squared_error(h_loo) < kde_squared_error(3.0) / 20           # and oversmoothing is much worse

# On data that really are normal, Silverman's rule and leave-one-out roughly agree.
kde_normal = kde_rng.normal(0.0, 1.0, 400)
h_loo_normal = kde_bandwidths[int(np.argmax([loo_log_likelihood(kde_normal, h) for h in kde_bandwidths]))]
assert 0.5 < h_loo_normal / silverman_bandwidth(kde_normal) < 2
```

Leave-one-out likelihood has its own weakness: a single far outlier has almost no neighbors, so it drags the chosen $h$ upward to cover itself. With heavy tails, take logs of the data first or use a criterion based on squared error.

### Why it stops working in high dimensions

KDE extends to vectors by using a multivariate bump, and then runs into the [curse of dimensionality](../ml/svm-and-knn#the-curse-of-dimensionality). A bump of width $h$ in $d$ dimensions covers a fraction of space that shrinks like $h^d$, so almost every bump is empty of other samples unless $h$ is so large that it smooths everything away. The best achievable error falls only like $n^{-4/(4+d)}$: in one dimension that is $n^{-0.8}$, in ten it is $n^{-0.29}$, and the sample size needed for a fixed accuracy grows exponentially with $d$. KDE is a tool for one, two or perhaps three or four dimensions.

Beyond that, density models need structure to stand in for data: a parametric family, a [Gaussian mixture](../ml/clustering#gaussian-mixture-models-and-em) with a handful of components instead of $n$, or a neural density model. Normalizing flows are the neural models closest in spirit: they push a simple density through a learned invertible map and compute the exact density of the result with the change-of-variables formula (see [how the generative families compare](../deep-learning/generative-models#how-the-families-compare)).

### Where it is used

- **Visualization.** A KDE is the smooth curve drawn over a histogram, and the body of a violin plot.
- **Anomaly scores.** A point where $\hat{f}$ is very low is unlike the training data. That is the density baseline in [anomaly detection](../ml/clustering#anomaly-detection), with bumps in place of a fitted mixture.
- **Nearest neighbors.** KDE is also known as the **Parzen window** method: fix the window width and count the samples inside. [k-nearest neighbors](../ml/svm-and-knn#k-nearest-neighbors) is the mirror image: fix the count $k$ and let the window grow until it holds that many, which gives the estimate $k / (n V)$ for a window of volume $V$. Voting among the $k$ neighbors is Bayes' rule applied to those per-class density estimates.
- **Classification.** [Naive Bayes](../ml/svm-and-knn#naive-bayes) needs a density for each feature within each class; a one-dimensional KDE per feature replaces the usual Gaussian when the features are clearly not normal.

## Common traps

- **Mixing up parameterizations.** Rate or scale for the exponential and gamma, variance or standard deviation for the normal, trials or failures for the geometric and negative binomial, and $\mu, \sigma$ of the log for the log-normal. NumPy's `exponential` and `gamma` take a scale, `normal` takes a standard deviation, `geometric` counts trials and `negative_binomial` counts failures. Read the docs of every library call.
- **Fitting a Poisson to overdispersed counts.** Real counts usually vary more than their mean, because the rate differs across users, days or machines. A Poisson then understates uncertainty and makes every effect look significant. Check the dispersion index and use a negative binomial if it is well above 1.
- **Using a normal for positive, skewed data.** A normal fit to latencies puts probability on negative times and badly understates the tail. Model the log, or use a log-normal or gamma.
- **Confusing $2X$ with $X_1 + X_2$.** For independent copies, $\operatorname{Var}(X_1 + X_2) = 2\operatorname{Var}(X)$ while $\operatorname{Var}(2X) = 4\operatorname{Var}(X)$. Twice a Poisson is not Poisson (it only takes even values); a sum of two Poissons is.
- **Assuming means and variances exist.** The Cauchy has neither, and a t with 2 degrees of freedom has infinite variance. For power-law data, sample means jump around no matter how much data you collect. Use medians and quantiles.
- **Treating a density as a probability.** Beta(2, 8) has density above 3 near its mode; probabilities are areas.
- **Thinking normal marginals make a joint normal.** Each coordinate can be normal while the pair is not, and then zero correlation does not imply independence.
- **Applying memorylessness to things that age.** Disks, batteries and people wear out; their remaining life depends on age. The exponential is right only when the hazard is constant.
- **Using the binomial for draws without replacement from a small population.** The variance is too large by the factor $\frac{N - 1}{N - n}$; use the hypergeometric.
- **Reading the log-normal's $\mu$ as its mean.** $e^\mu$ is the median. The mean is larger by the factor $e^{\sigma^2/2}$.
- **Using the normal approximation where it fails.** The binomial with tiny $np$ (rare events), small-sample means of skewed data, and anything heavy-tailed need exact distributions, the t, or the bootstrap.
- **Trusting a default bandwidth or bin width.** Peaks appear and vanish as the bandwidth changes, and a histogram's shape also depends on where its bins start. Before believing a bump or a gap, redraw the estimate at half and at twice the smoothing. Silverman's rule assumes roughly normal data and oversmooths anything with several peaks.
- **Running a KDE across a hard boundary.** Bumps centered near zero on latencies, prices or counts spill probability onto negative values and pull the estimate down just inside the edge. Estimate the density of the log and transform back, or use a method built for the boundary.

## Explain it simply

A distribution is a recipe for randomness: it lists what could happen and how often. The surprising part is how few recipes you need, because most come from the same few stories. Flip a weighted coin once and you have a Bernoulli. Flip it $n$ times and count heads: binomial. Flip until the first head: geometric. Make the flips tiny and very frequent, and count how many heads land in an hour: Poisson. Ask instead how long you wait for the next one: exponential. Wait for the fifth one: gamma.

Add up many small independent effects and you get the bell curve, the normal, which is why it shows up in measurement errors and averages. Multiply many small effects instead and you get the log-normal, a lopsided curve with a long right tail, like incomes or page load times. Square and divide normals and you get the chi-square, t and F, which statisticians use to say how much to trust an estimate made from a small sample.

**An analogy.** Think of the families as tools in a workshop. You do not need every tool in the catalog. You need to recognize the job: counting, waiting, measuring a proportion, measuring noise. Each job has a standard tool, and when the job is a little different (the counts are lumpier, the noise has wild outliers) there is a sturdier version on the next hook. And before trusting the tool, you hold the work up to the light: the Q-Q plot shows whether the data really have the shape you assumed.

## Practice questions

1. A server receives on average 3 requests per second, arriving as a Poisson process. What is the probability of no requests in a given second? Of at least 2? What is the expected time until the next request?
2. A flaky test fails independently on each run with probability 0.1. How many runs do you expect until the first failure, counting the failing run? How many passing runs before it? What is the probability that the first 20 runs all pass?
3. What is the probability that a 5-card poker hand contains exactly two aces? Which distribution is this, and why not the binomial?
4. Starting from a Beta(1, 1) prior, a landing page converts 30 of 200 visitors. What is the posterior, and what is the posterior mean conversion rate?
5. $X \sim$ Exponential(2) and $Y \sim$ Exponential(3) are independent. What is the distribution of $\min(X, Y)$ and its mean? What is $P(X < Y)$?
6. Use MGFs to identify the distribution of the sum of three independent Exponential($\lambda$) variables. What are its mean and variance?
7. You average a million draws from a standard Cauchy distribution. Why does the result not settle near 0, and what should you compute instead to estimate the center?
8. Request latency is log-normal with $\mu = \ln 100$ (in milliseconds) and $\sigma = 0.5$. Find the median, the mean and the 99th percentile.
9. Daily error counts have mean 10 and variance 35. Is a Poisson model reasonable? Suggest a better model and fit its parameters by matching the mean and variance.
10. $X = (X_1, X_2)$ is bivariate normal with mean 0, unit variances and correlation 0.8. What is the distribution of $X_2$ given $X_1 = 1$?
11. With the same distribution as question 10, compute the Mahalanobis distances of the points $(1, 1)$ and $(1, -1)$ from the mean. Their Euclidean distances are equal; explain the difference.
12. A random variable has CDF $F(x) = x^2$ on $[0, 1]$. Write a sampler for it using one Uniform(0, 1) draw, and find its mean.
13. Show that the Poisson is an exponential family. Identify the natural parameter and $A(\eta)$, and use $A$ to get the mean and variance.
14. $Z$ is standard normal. What is the distribution of $Z^2$, and what is $P(Z^2 > 3.84)$?
15. Three samples are $0$, $1$ and $3$. With a Gaussian kernel and bandwidth $h = 1$, what is the kernel density estimate at $x = 1$? What happens to the estimate at $x = 1$ as $h \to 0$, and at $x = 2$?
16. A sample of $n = 32$ values has standard deviation 2.0 and interquartile range 2.01. Compute Silverman's bandwidth. The histogram then shows two separate peaks. Is that bandwidth likely to be too small or too large, and how would you choose a better one?
17. A colleague wants to flag anomalous 50-dimensional embeddings by fitting a KDE to a million normal examples and thresholding the density. Why is that unlikely to work, and what would you use instead?

::: details Answers
1. With $\lambda = 3$: $P(0) = e^{-3} \approx 0.050$. $P(\ge 2) = 1 - e^{-3}(1 + 3) = 1 - 4e^{-3} \approx 0.801$. The gaps are Exponential(3), so the expected wait is $1/3$ of a second, and by memorylessness this holds at any moment, however long since the last request.
2. Geometric with $p = 0.1$. Trials until the first failure: $1/p = 10$. Passing runs before it: $(1-p)/p = 9$. All of the first 20 pass with probability $0.9^{20} \approx 0.122$.
3. Hypergeometric with $N = 52$, $K = 4$, $n = 5$: $\binom{4}{2}\binom{48}{3} / \binom{52}{5} = 103{,}776 / 2{,}598{,}960 \approx 0.0399$. The cards are drawn without replacement, so the draws are dependent and the probability of an ace changes as cards are removed.
4. Beta($1 + 30, 1 + 170$) = Beta(31, 171), with mean $31/202 \approx 0.153$, slightly above the raw rate 0.15 because the prior acts like one extra success and one extra failure.
5. $\min(X, Y) \sim$ Exponential(5) with mean $1/5$. $P(X < Y) = \frac{2}{2 + 3} = 0.4$.
6. Each has MGF $\frac{\lambda}{\lambda - t}$; independence multiplies them to $\left(\frac{\lambda}{\lambda - t}\right)^3$, the Gamma(3, $\lambda$) (Erlang) MGF. Mean $3/\lambda$, variance $3/\lambda^2$.
7. The Cauchy has no mean, so the law of large numbers does not apply: the average of $n$ standard Cauchy draws is itself standard Cauchy, as spread out as one draw. Use the sample median, which converges to the center.
8. Median $e^\mu = 100$ ms. Mean $e^{\mu + \sigma^2/2} = 100 e^{0.125} \approx 113$ ms. The 99th percentile is $e^{\mu + 2.326\sigma} = 100 e^{1.163} \approx 320$ ms.
9. No: a Poisson needs variance about equal to the mean, and here it is 3.5 times larger. Use a negative binomial (failures form). From $\text{variance} = \text{mean} / p$: $p = 10/35 = 2/7$. From $\text{mean} = r(1-p)/p$: $r = 10p/(1-p) = 4$.
10. Normal with mean $0 + 0.8 \cdot 1 = 0.8$ and variance $1 - 0.8^2 = 0.36$ (standard deviation 0.6).
11. $\Sigma^{-1} = \frac{1}{0.36}\begin{pmatrix} 1 & -0.8 \\ -0.8 & 1 \end{pmatrix}$. For $(1, 1)$: $D^2 = \frac{1 - 1.6 + 1}{0.36} = \frac{0.4}{0.36} \approx 1.11$, so $D \approx 1.05$. For $(1, -1)$: $D^2 = \frac{1 + 1.6 + 1}{0.36} = 10$, so $D \approx 3.16$. The variables are strongly positively correlated, so moving in the same direction is typical while moving in opposite directions is rare. Mahalanobis distance accounts for that; Euclidean distance does not.
12. Solve $u = x^2$: $X = \sqrt{U}$. The density is $2x$, so $E[X] = \int_0^1 2x^2 \, dx = \frac23$.
13. $\frac{e^{-\lambda}\lambda^x}{x!} = \frac{1}{x!} \exp(x \log \lambda - \lambda)$. So $h(x) = 1/x!$, $T(x) = x$, $\eta = \log\lambda$ and $A(\eta) = e^\eta$. Then $A'(\eta) = e^\eta = \lambda$ is the mean and $A''(\eta) = e^\eta = \lambda$ the variance.
14. Chi-square with 1 degree of freedom. $P(Z^2 > 3.84) = P(\lvert Z \rvert > 1.96) \approx 0.05$.
15. $\hat{f}(1) = \frac{1}{3}\big(\varphi(1) + \varphi(0) + \varphi(2)\big) = \frac{0.2420 + 0.3989 + 0.0540}{3} \approx 0.232$, where $\varphi$ is the standard normal density. As $h \to 0$ the bump on the sample at 1 becomes a spike of height $\varphi(0)/(3h)$, so the estimate at $x = 1$ grows without bound, while at $x = 2$, which is not a sample, every bump's contribution vanishes and the estimate goes to 0. That is the comb of spikes of an undersmoothed estimate.
16. $\text{IQR}/1.34 = 1.5$, which is smaller than 2.0, and $32^{-1/5} = 0.5$, so $h = 0.9 \times 1.5 \times 0.5 = 0.675$. The rule assumes one roughly normal mound. With two peaks the spread it measures is mostly the distance between them, so the bandwidth is too large and will blur the peaks together. Choose $h$ by leave-one-out likelihood (or another cross-validation score), and look at the estimate at several bandwidths.
17. In 50 dimensions any bump narrow enough to be local contains essentially no other samples, and any bump wide enough to contain some is no longer local, so the estimated density reflects the bandwidth more than the data. The error rate $n^{-4/(4+d)}$ is $n^{-0.074}$ at $d = 50$: a million points buy almost nothing. Use a model with structure: a Gaussian or Gaussian mixture (Mahalanobis distance), a distance-based score such as k-nearest-neighbor distance or an isolation forest (see [Anomaly detection](../ml/clustering#anomaly-detection)), or a KDE after reducing to a few dimensions.
:::

```python
def test_distribution_practice_answers():
    assert round(math.exp(-3), 3) == 0.050 and round(1 - 4 * math.exp(-3), 3) == 0.801
    assert round(0.9**20, 3) == 0.122
    assert math.comb(4, 2) * math.comb(48, 3) == 103_776 and math.comb(52, 5) == 2_598_960
    assert round(31 / 202, 3) == 0.153
    assert Fraction(2, 2 + 3) == Fraction(2, 5)
    assert round(100 * math.exp(0.125)) == 113
    assert round(100 * math.exp(0.5 * NormalDist().inv_cdf(0.99))) == 320
    p_nb9 = Fraction(10, 35)
    assert p_nb9 == Fraction(2, 7) and 10 * p_nb9 / (1 - p_nb9) == 4
    S = np.array([[1.0, 0.8], [0.8, 1.0]])
    S_inv = np.linalg.inv(S)
    same, opposite = np.array([1.0, 1.0]), np.array([1.0, -1.0])
    assert abs(same @ S_inv @ same - 0.4 / 0.36) < 1e-9 and abs(opposite @ S_inv @ opposite - 10) < 1e-9
    sqrt_samples = np.sqrt(rng.random(N))
    assert abs(sqrt_samples.mean() - 2 / 3) < 0.005 and abs((sqrt_samples <= 0.5).mean() - 0.25) < 0.005
    assert abs(2 * (1 - NormalDist().cdf(math.sqrt(3.84))) - 0.05) < 0.001
    three_exp = rng.exponential(0.5, size=(N, 3)).sum(axis=1)       # lambda = 2
    assert abs(three_exp.mean() - 1.5) < 0.01 and abs(three_exp.var() - 0.75) < 0.02
```

```python
def test_density_estimation_practice_answers():
    phi = NormalDist().pdf
    by_hand = (phi(1) + phi(0) + phi(2)) / 3
    assert round(by_hand, 3) == 0.232
    assert abs(gaussian_kde(np.array([1.0]), np.array([0.0, 1.0, 3.0]), 1.0)[0] - by_hand) < 1e-12
    tiny = gaussian_kde(np.array([1.0, 2.0]), np.array([0.0, 1.0, 3.0]), 0.01)
    assert tiny[0] > 10 and tiny[1] < 1e-100                      # spike on the sample, nothing between
    assert abs(0.9 * min(2.0, 2.01 / 1.34) * 32 ** (-0.2) - 0.675) < 1e-9
    assert round(4 / (4 + 50), 3) == 0.074 and round(4 / (4 + 10), 2) == 0.29
```

## Further reading

- [Blitzstein and Hwang, *Introduction to Probability*](https://stat110.hsites.harvard.edu/) (Harvard Stat 110): free book and lectures. Its chapters on named distributions, MGFs, joint distributions and the beta and gamma are built around stories, the approach this chapter follows.
- [Grinstead and Snell, *Introduction to Probability*](https://math.dartmouth.edu/~prob/prob/prob.pdf) (GNU Free Documentation License): free textbook with a careful treatment of the important discrete and continuous densities, generating functions and the central limit theorem.
- [MIT OpenCourseWare 18.05, Introduction to Probability and Statistics](https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/) (Orloff and Bloom, CC BY-NC-SA): readings on continuous distributions, conjugate priors and Bayesian updating.
- [Leemis and McQueston, Univariate Distribution Relationships](https://www.math.wm.edu/~leemis/chart/UDR/about.html): an interactive chart linking dozens of distributions, a much larger version of the map in this chapter.
- [NIST/SEMATECH e-Handbook of Statistical Methods: Gallery of Distributions](https://www.itl.nist.gov/div898/handbook/eda/section3/eda366.htm): plots and formulas for common distributions, with notes on when each is used.
- [NumPy documentation: random Generator](https://numpy.org/doc/stable/reference/random/generator.html): the exact parameterization of every sampler used above.
- Simon J. Sheather, [Density Estimation](https://stat.cmu.edu/~rnugent/PCMI2016/papers/Sheather_StatSci_2004.pdf) (*Statistical Science* 19(4), 2004): a short survey of kernel density estimation and bandwidth selection, including Silverman's rule, cross-validation and plug-in methods, with worked examples.
- [R documentation: Bandwidth Selectors for Kernel Density Estimation](https://search.r-project.org/CRAN/refmans/stats/html/bandwidth.html): the exact rule-of-thumb formulas (`bw.nrd0` is Silverman's, `bw.nrd` is Scott's variant) and the references behind them.
