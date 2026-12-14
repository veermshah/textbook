---
title: "Bayesian inference, Markov chains and MCMC"
description: "Priors, posteriors and conjugate updates, MAP as regularization, Markov chains and PageRank, Monte Carlo, Metropolis-Hastings, Gibbs, HMC and VI."
---

# Bayesian inference, Markov chains and MCMC

**Bayesian inference** treats an unknown quantity as something you are uncertain about, describes that uncertainty with a probability distribution, and updates the distribution with Bayes' rule as data arrives. When the update cannot be done with a formula, **Markov chain Monte Carlo (MCMC)** builds a random walk whose long-run behavior matches the answer, so you can learn about the posterior by sampling from it.

## Where this fits

[Probability](./probability) used Bayes' theorem on events: one hypothesis, one test result. [Statistics](./statistics) estimated parameters with maximum likelihood and described uncertainty with confidence intervals, and it gave MAP estimation one paragraph. This chapter turns Bayes' theorem into a complete method for learning parameters, then builds the machinery that makes it work on real models:

1. **The Bayesian view.** Parameters get distributions. The answer to "what is $\theta$?" is a whole posterior distribution, not one number.
2. **Conjugate updating.** For a few prior and likelihood pairs, the posterior has a closed form. These cases build intuition and run inside bigger systems (A/B tests, bandits, Kalman filters).
3. **Point estimates and regularization.** MLE, MAP and the posterior mean are three different summaries. MAP explains why L2 and L1 penalties work.
4. **Markov chains.** A random process that forgets its past. They model web surfers and text, and they are the engine of MCMC.
5. **Monte Carlo and MCMC.** When the posterior has no formula, sample from it: Metropolis-Hastings, Gibbs sampling, Hamiltonian Monte Carlo. Variational inference trades exactness for speed, and it leads straight to the ELBO behind VAEs.

The named distributions used here (beta, gamma, normal, multivariate normal) and the [table of conjugate pairs](./distributions#conjugate-priors) live in [Probability distributions](./distributions). This chapter uses them; that one catalogs them. The matrix facts about eigenvectors come from [Linear algebra for ML](./linear-algebra).

## The Bayesian view

### Two meanings of "probability"

Suppose a coin lands heads 7 times in 10 flips. What is the probability of heads, $\theta$?

A **frequentist** says $\theta$ is a fixed number. It is unknown, but it is not random, so it makes no sense to say "there is a 90% chance that $\theta > 0.5$". Probability describes the data, which would come out differently if you repeated the experiment. Uncertainty is expressed through procedures: an interval-building recipe that captures the true $\theta$ in 95% of repeated experiments.

A **Bayesian** says probability measures degree of belief, so it applies to anything you are unsure about, including $\theta$. Before the flips you hold a **prior** distribution $p(\theta)$. After the flips you hold a **posterior** distribution $p(\theta \mid \text{data})$. "There is a 90% chance that $\theta > 0.5$" is a direct statement about that posterior.

Both views use the same probability rules. They disagree about what a probability is allowed to describe, and therefore about what an answer looks like.

| | Frequentist | Bayesian |
|---|---|---|
| Parameter $\theta$ | Fixed and unknown | Uncertain, has a distribution |
| Main output | Estimate plus a procedure's error rate | Posterior distribution |
| Interval | Confidence interval | Credible interval |
| Needs a prior | No | Yes |
| Typical computation | Optimization (MLE) | Integration (or sampling) |

### What a posterior is

The posterior is the complete answer to "what do I now believe about $\theta$?" Every other output is a summary of it:

- a single best guess (its mean, median or mode),
- an interval that holds $\theta$ with 95% probability,
- the probability of any claim, such as $P(\theta > 0.5 \mid \text{data})$,
- predictions for new data that account for not knowing $\theta$ exactly.

That last point is the practical payoff. A maximum likelihood fit plugs in one value of $\theta$ and predicts as if it were certain. A Bayesian prediction averages over every plausible $\theta$, weighted by the posterior, so it is automatically less confident when data are scarce.

### Priors are assumptions, stated out loud

The prior is the part people argue about. It is an assumption, and like any modeling assumption (linearity, independence, a Gaussian noise model) it can be good or bad. Three things make it less scary than it looks:

1. **Every method has assumptions.** Maximum likelihood with no penalty behaves like a Bayesian analysis with a flat prior. A regularization strength is a prior in disguise, as the MAP section shows. Writing the prior down makes the assumption visible and arguable.
2. **Data overwhelm the prior.** As the sample grows, the likelihood becomes sharply peaked and the prior's influence fades. Two analysts with different reasonable priors converge to the same posterior.
3. **You can check sensitivity.** Rerun with a wider or different prior. If the conclusion changes, the data alone do not settle the question, which is worth knowing.

Kinds of priors you will meet:

- **Flat or uniform**: every value equally plausible. Simple, but "flat" depends on the parameterization (flat in $\theta$ is not flat in $\log \theta$).
- **Weakly informative**: rules out absurd values (a conversion rate of 90%, a regression weight of $10^6$) without pushing hard otherwise. The common default in practice.
- **Informative**: built from past experiments or domain knowledge. Useful, and the thing to report clearly.
- **Conjugate**: chosen so the math has a closed form. A convenience, not a belief.

### Credible intervals versus confidence intervals

A **95% credible interval** is an interval that contains 95% of the posterior probability. The statement "given the data and the prior, $\theta$ is in this interval with probability 0.95" is exactly what it means.

A **95% confidence interval** comes from a procedure that, over many repeated experiments, produces intervals covering the true $\theta$ 95% of the time (see [what "95% confident" means](./statistics#what-95-confident-means)). Once you have computed one specific interval, the true $\theta$ is either in it or not; the 95% describes the recipe.

The sentence most people say about confidence intervals, "there is a 95% chance the parameter is in here", is the definition of a credible interval. In large samples with weak priors the two kinds of interval nearly coincide numerically, which is why the confusion rarely bites. They separate when data are scarce or the prior is strong. For 7 heads in 10 flips, the textbook confidence interval (Wald) is $(0.42, 0.98)$, while the credible interval under a mild Beta(2, 2) prior is $(0.39, 0.86)$: the prior pulls it away from the edge, where ten flips carry little information.

Two common ways to choose a credible interval: **equal-tailed** (cut 2.5% from each end) and **highest density** (the shortest interval, made of the most probable values). They agree for symmetric posteriors.

## Bayes' rule for parameters

Bayes' theorem for a parameter $\theta$ and data $D$ is the same theorem as for events, with densities:

$$
p(\theta \mid D) = \frac{p(D \mid \theta)\, p(\theta)}{p(D)}, \qquad p(D) = \int p(D \mid \theta)\, p(\theta)\, d\theta .
$$

- $p(\theta)$ is the **prior**.
- $p(D \mid \theta)$, viewed as a function of $\theta$ with the data fixed, is the **likelihood** $L(\theta)$, the same object maximum likelihood maximizes.
- $p(D)$ is the **evidence** or **marginal likelihood**: the probability of the data averaged over the prior. It does not depend on $\theta$, so it only rescales the posterior to integrate to 1.

Because $p(D)$ is a constant, the working form is

$$
\underbrace{p(\theta \mid D)}_{\text{posterior}} \;\propto\; \underbrace{p(D \mid \theta)}_{\text{likelihood}} \times \underbrace{p(\theta)}_{\text{prior}} .
$$

Read it as a vote. The prior says how plausible each $\theta$ was beforehand; the likelihood says how well each $\theta$ explains what you saw; the posterior is their product, renormalized. Where both agree, the posterior is high. Where either one says "nearly impossible", the posterior is low.

<figure>
<svg viewBox="0 0 360 200" width="360" role="img" aria-label="Three curves over theta from 0 to 1. The prior Beta(2,2) is a low wide hump centered at 0.5. The likelihood for 7 heads in 10 flips peaks at 0.7. The posterior Beta(9,5) is taller and peaks at about 0.67, between them and closer to the likelihood.">
  <g fill="none" stroke="currentColor">
    <path d="M30 170 L340 170" stroke-width="1"/>
    <path d="M31.6 168.8 L36.8 164.7 L42.0 160.8 L47.2 157.1 L52.4 153.5 L57.6 150.0 L62.8 146.7 L68.0 143.5 L73.2 140.4 L78.4 137.5 L83.6 134.7 L88.8 132.0 L94.0 129.5 L99.2 127.2 L104.4 124.9 L109.6 122.9 L114.8 120.9 L120.0 119.1 L125.2 117.4 L130.4 115.9 L135.6 114.5 L140.8 113.3 L146.0 112.1 L151.2 111.2 L156.4 110.3 L161.6 109.6 L166.8 109.1 L172.0 108.7 L177.2 108.4 L182.4 108.3 L187.6 108.3 L192.8 108.4 L198.0 108.7 L203.2 109.1 L208.4 109.6 L213.6 110.3 L218.8 111.2 L224.0 112.1 L229.2 113.3 L234.4 114.5 L239.6 115.9 L244.8 117.4 L250.0 119.1 L255.2 120.9 L260.4 122.9 L265.6 124.9 L270.8 127.2 L276.0 129.5 L281.2 132.0 L286.4 134.7 L291.6 137.5 L296.8 140.4 L302.0 143.5 L307.2 146.7 L312.4 150.0 L317.6 153.5 L322.8 157.1 L328.0 160.8 L333.2 164.7 L338.4 168.8" stroke-width="1.5" stroke-dasharray="6 4"/>
    <path d="M31.6 170.0 L78.4 169.9 L99.2 169.3 L114.8 167.6 L125.2 165.3 L135.6 161.7 L146.0 156.3 L156.4 148.9 L166.8 139.1 L177.2 127.2 L187.6 113.3 L198.0 98.3 L208.4 83.1 L218.8 69.0 L229.2 57.7 L239.6 50.7 L244.8 49.3 L250.0 49.4 L255.2 51.2 L260.4 54.7 L265.6 60.0 L270.8 66.9 L276.0 75.3 L281.2 85.0 L286.4 95.7 L291.6 107.0 L296.8 118.6 L302.0 130.0 L307.2 140.6 L312.4 150.1 L317.6 157.9 L322.8 163.8 L328.0 167.6 L338.4 170.0" stroke-width="1.5" stroke-dasharray="2 3"/>
    <path d="M31.6 170.0 L83.6 169.9 L99.2 169.4 L114.8 167.7 L125.2 165.2 L135.6 160.9 L146.0 154.4 L156.4 145.1 L166.8 132.9 L177.2 117.9 L187.6 100.9 L198.0 83.2 L208.4 66.5 L218.8 52.8 L229.2 44.3 L234.4 42.5 L239.6 42.7 L244.8 44.8 L250.0 48.9 L255.2 55.0 L260.4 62.8 L265.6 72.2 L276.0 94.4 L286.4 118.2 L296.8 140.0 L307.2 156.5 L317.6 166.1 L328.0 169.6 L338.4 170.0" stroke-width="2.6"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="30" y="186">0</text><text x="185" y="186">0.5</text><text x="340" y="186">1</text>
    <text x="185" y="198">θ (probability of heads)</text>
    <text x="110" y="104">prior</text>
    <text x="300" y="58">likelihood</text>
    <text x="210" y="34">posterior</text>
  </g>
</svg>
<figcaption>Prior Beta(2, 2) (dashed), likelihood of 7 heads in 10 flips (dotted, scaled) and the posterior Beta(9, 5) (solid). The posterior sits between them, closer to the likelihood, and is narrower than either.</figcaption>
</figure>

### The universal method: a grid

For one parameter you can compute any posterior by brute force: lay down a fine grid of $\theta$ values, multiply prior by likelihood at each, and divide by the sum. This is worth having as ground truth, because everything later in the chapter (closed forms, samplers, approximations) can be checked against it.

```python
import math
from fractions import Fraction

import numpy as np

THETA = np.linspace(0.0, 1.0, 200_001)
DTH = THETA[1] - THETA[0]


def grid_posterior(log_prior, log_lik):
    """Normalized posterior density on THETA from log prior and log likelihood arrays."""
    log_post = log_prior + log_lik
    w = np.exp(log_post - log_post.max())
    return w / (w.sum() * DTH)


def grid_quantile(density, q):
    cdf = np.cumsum(density) * DTH
    return THETA[np.searchsorted(cdf, q)]


with np.errstate(divide="ignore"):
    log_t, log_1mt = np.log(THETA), np.log1p(-THETA)

heads, tails = 7, 3
post = grid_posterior(log_prior=log_t + log_1mt,          # Beta(2, 2) prior, up to a constant
                      log_lik=heads * log_t + tails * log_1mt)
post_mean = (THETA * post).sum() * DTH
lo, hi = grid_quantile(post, 0.025), grid_quantile(post, 0.975)
assert abs(post_mean - 9 / 14) < 1e-6                    # matches Beta(9, 5), derived next
assert (round(lo, 2), round(hi, 2)) == (0.39, 0.86)       # 95% credible interval

# The Wald confidence interval for the same data is wider and runs nearly to 1.
p_hat = heads / 10
se = math.sqrt(p_hat * (1 - p_hat) / 10)
assert (round(p_hat - 1.96 * se, 2), round(p_hat + 1.96 * se, 2)) == (0.42, 0.98)

# Probability of a claim: is the coin biased toward heads?
assert 0.85 < post[THETA > 0.5].sum() * DTH < 0.88
```

A grid costs $G$ evaluations for one parameter and $G^d$ for $d$ parameters. With 100 points per axis and 10 parameters that is $10^{20}$ evaluations. This curse of dimensionality is the whole reason for the sampling methods later in the chapter.

## Conjugate updating

A prior is **conjugate** to a likelihood when the posterior lands in the same family as the prior. Then updating is just changing the parameters, often by adding counts. Three pairs cover most practical uses; the [conjugate prior table](./distributions#conjugate-priors) lists them side by side, along with the Dirichlet-multinomial pair for categories.

### Beta-binomial: learning a probability

**Setup.** Data are $h$ successes and $t$ failures from independent trials with success probability $\theta$. The prior is $\theta \sim \operatorname{Beta}(a, b)$, with density proportional to $\theta^{a-1}(1-\theta)^{b-1}$.

**Derivation.** Multiply and collect exponents:

$$
p(\theta \mid D) \;\propto\; \underbrace{\theta^{h}(1-\theta)^{t}}_{\text{likelihood}} \cdot \underbrace{\theta^{a-1}(1-\theta)^{b-1}}_{\text{prior}} \;=\; \theta^{a+h-1}(1-\theta)^{b+t-1} .
$$

That is the shape of a $\operatorname{Beta}(a + h,\; b + t)$ density, and since a density is fixed by its shape (the constant must make it integrate to 1), that is the posterior. No integral was needed.

$$
\boxed{\operatorname{Beta}(a, b) \;\xrightarrow{\;h \text{ heads},\ t \text{ tails}\;}\; \operatorname{Beta}(a + h,\ b + t)}
$$

**Pseudo-counts.** The prior acts like $a$ heads and $b$ tails you saw before the experiment. Beta(1, 1) is the uniform distribution. Beta(2, 2) says "probably near fair, but I have only the weight of four flips of evidence". Beta(50, 50) says "I am confident it is close to fair". The prior's strength is $a + b$, measured in flips.

**Worked example.** Prior Beta(2, 2), data 7 heads and 3 tails, so the posterior is Beta(9, 5).

| Summary | Formula for $\operatorname{Beta}(\alpha, \beta)$ | Value for Beta(9, 5) |
|---|---|---|
| Mean | $\alpha / (\alpha + \beta)$ | $9/14 \approx 0.643$ |
| Mode (MAP) | $(\alpha - 1)/(\alpha + \beta - 2)$ | $8/12 \approx 0.667$ |
| Variance | $\alpha\beta / \big((\alpha+\beta)^2(\alpha+\beta+1)\big)$ | $45/2940 \approx 0.0153$ |
| MLE (no prior) | $h / (h + t)$ | $0.7$ |

The posterior mean is a weighted average of the prior mean and the MLE:

$$
\frac{a + h}{a + b + n} = \frac{a + b}{a + b + n} \cdot \frac{a}{a + b} \;+\; \frac{n}{a + b + n} \cdot \frac{h}{n} .
$$

Here: $\frac{4}{14} \cdot 0.5 + \frac{10}{14} \cdot 0.7 = 0.643$. The weight on the data, $n / (a + b + n)$, goes to 1 as $n$ grows. This pattern, **the posterior mean is a compromise that shifts toward the data as data accumulate**, appears in every conjugate pair. It is called **shrinkage**: the estimate is shrunk from the raw data toward the prior.

**Sequential equals batch.** Updating one flip at a time, with each posterior becoming the next prior, gives exactly the same answer as updating on all the data at once, because adding counts is order-independent. This is what makes Bayesian updating natural for streams: you never need to store the raw data, only $(a, b)$.

### Gamma-Poisson: learning a rate

**Setup.** Counts $x_1, \ldots, x_n$ (errors per hour, arrivals per minute) are Poisson with rate $\lambda$. The prior is $\lambda \sim \operatorname{Gamma}(\alpha, \beta)$ in the shape-rate form, with density proportional to $\lambda^{\alpha - 1} e^{-\beta\lambda}$ and mean $\alpha / \beta$.

**Derivation.** The Poisson likelihood is $\prod_i \lambda^{x_i} e^{-\lambda} / x_i!$. Dropping the factorials (they do not involve $\lambda$):

$$
p(\lambda \mid D) \;\propto\; \lambda^{\sum_i x_i} e^{-n\lambda} \cdot \lambda^{\alpha-1} e^{-\beta\lambda} \;=\; \lambda^{\alpha + \sum_i x_i - 1}\, e^{-(\beta + n)\lambda} ,
$$

so the posterior is $\operatorname{Gamma}\big(\alpha + \sum_i x_i,\ \beta + n\big)$. Read $\alpha$ as "prior events" and $\beta$ as "prior periods of observation".

**Worked example.** A service's error rate per hour has prior Gamma(2, 1): about 2 errors per hour, with the weight of one hour of observation. Over 5 hours you see 3, 1, 4, 2, 2 errors (12 in total). The posterior is Gamma(2 + 12, 1 + 5) = Gamma(14, 6), with mean $14/6 \approx 2.33$ and standard deviation $\sqrt{14}/6 \approx 0.62$. The MLE is $12/5 = 2.4$; the prior pulled it slightly toward 2.

### Normal-normal: learning a mean with known noise

**Setup.** Measurements $x_1, \ldots, x_n$ are $\mathcal{N}(\mu, \sigma^2)$ with $\sigma$ known (a sensor with a calibrated noise level). The prior is $\mu \sim \mathcal{N}(\mu_0, \tau_0^2)$.

**Derivation.** In the exponent, the likelihood contributes $-\frac{1}{2\sigma^2}\sum_i (x_i - \mu)^2$ and the prior contributes $-\frac{1}{2\tau_0^2}(\mu - \mu_0)^2$. Both are quadratic in $\mu$, so their sum is quadratic in $\mu$, so the posterior is normal. Collecting the $\mu^2$ and $\mu$ terms (completing the square) gives

$$
\frac{1}{\tau_n^2} = \frac{1}{\tau_0^2} + \frac{n}{\sigma^2}, \qquad
\mu_n = \tau_n^2 \left( \frac{\mu_0}{\tau_0^2} + \frac{n \bar{x}}{\sigma^2} \right).
$$

Two rules fall out, and they are worth memorizing in words:

- **Precisions add.** Precision is one over variance. The posterior precision is the prior's precision plus the data's precision ($n / \sigma^2$, the precision of $\bar{x}$). Information accumulates.
- **The mean is a precision-weighted average.** Whichever source is more precise gets more say.

**Worked example.** Prior $\mu \sim \mathcal{N}(50, 5^2)$, noise $\sigma = 10$, and four readings averaging $\bar{x} = 60$. Prior precision $1/25 = 0.04$; data precision $4/100 = 0.04$. They are equal, so the posterior mean is halfway, $\mu_n = 55$, and the posterior precision is $0.08$, a variance of $12.5$.

This one formula, applied over and over as measurements arrive while the state also drifts, is the [Kalman filter](https://en.wikipedia.org/wiki/Kalman_filter) used for tracking in robotics and navigation.

### The posterior predictive

Often you care less about $\theta$ than about the next observation $\tilde{x}$. The **posterior predictive** averages the model's predictions over the posterior:

$$
p(\tilde{x} \mid D) = \int p(\tilde{x} \mid \theta)\, p(\theta \mid D)\, d\theta .
$$

It contains two kinds of uncertainty: the randomness of a new observation even if $\theta$ were known, and your remaining uncertainty about $\theta$.

- **Beta-binomial.** The probability that the next flip is heads is the posterior mean: $\frac{a + h}{a + b + n}$, so $9/14$ in the example. With a uniform prior this is **Laplace's rule of succession**, $\frac{h + 1}{n + 2}$: after 3 heads in 3 flips, the next is heads with probability $4/5$, not the MLE's certain 1. The add-one (Laplace) smoothing used in [naive Bayes](../ml/svm-and-knn#naive-bayes) and n-gram models is this rule.
- **Gamma-Poisson.** The next count has a negative binomial distribution with mean $\alpha_n / \beta_n$ and variance $\frac{\alpha_n}{\beta_n} + \frac{\alpha_n}{\beta_n^2}$. The first term is Poisson noise; the second is rate uncertainty, and it shrinks as $\beta_n$ (hours observed) grows.
- **Normal-normal.** The next reading is $\mathcal{N}(\mu_n,\ \sigma^2 + \tau_n^2)$: measurement noise plus uncertainty about $\mu$. In the example, $\mathcal{N}(55, 112.5)$.

Plugging in a point estimate instead, such as predicting $\mathcal{N}(\hat{\mu}, \sigma^2)$, ignores the second term and is overconfident, badly so with little data.

```python
rng = np.random.default_rng(0)

# Beta-binomial: conjugate update, sequential = batch, and the grid agrees.
def beta_update(a, b, flips):
    h = sum(flips)
    return a + h, b + len(flips) - h

flips = [1, 1, 0, 1, 1, 0, 1, 1, 0, 1]                    # 7 heads, 3 tails
a_n, b_n = beta_update(2, 2, flips)
assert (a_n, b_n) == (9, 5)
a_seq, b_seq = 2, 2
for f in flips:
    a_seq, b_seq = beta_update(a_seq, b_seq, [f])
assert (a_seq, b_seq) == (a_n, b_n)
assert Fraction(a_n, a_n + b_n) == Fraction(4, 14) * Fraction(1, 2) + Fraction(10, 14) * Fraction(7, 10)

# Predictive for the next flip equals the posterior mean: check by simulation.
theta_draws = rng.beta(a_n, b_n, 400_000)
next_flip = rng.random(400_000) < theta_draws
assert abs(next_flip.mean() - 9 / 14) < 0.003

# Gamma-Poisson: rate of errors per hour.
counts = [3, 1, 4, 2, 2]
alpha_n, beta_n = 2 + sum(counts), 1 + len(counts)
assert (alpha_n, beta_n) == (14, 6)
lam = rng.gamma(alpha_n, 1 / beta_n, 400_000)               # numpy uses scale = 1 / rate
x_new = rng.poisson(lam)
assert abs(x_new.mean() - 14 / 6) < 0.01
assert abs(x_new.var() - (14 / 6 + 14 / 36)) < 0.03          # Poisson noise + rate uncertainty

# Normal-normal with known sigma: precisions add, mean is precision-weighted.
def normal_update(mu0, tau0_sq, sigma_sq, xs):
    prec = 1 / tau0_sq + len(xs) / sigma_sq
    mean = (mu0 / tau0_sq + sum(xs) / sigma_sq) / prec
    return mean, 1 / prec

mu_n, tau_n_sq = normal_update(50, 25, 100, [55, 62, 58, 65])   # mean of readings = 60
assert math.isclose(mu_n, 55) and math.isclose(tau_n_sq, 12.5)
mu_draws = rng.normal(mu_n, math.sqrt(tau_n_sq), 400_000)
x_pred = rng.normal(mu_draws, 10)
assert abs(x_pred.var() - 112.5) < 1.5                       # sigma^2 + tau_n^2, not just sigma^2
```

## MLE, MAP and the full posterior

Three ways to turn data into an answer:

| Method | What it computes | Cost |
|---|---|---|
| MLE | $\arg\max_\theta\, p(D \mid \theta)$ | One optimization |
| MAP | $\arg\max_\theta\, p(D \mid \theta)\, p(\theta)$ | One optimization |
| Full Bayes | The whole $p(\theta \mid D)$, then averages over it | Integration or sampling |

**A worked comparison.** A coin lands heads 3 times in 3 flips. With a Beta(2, 2) prior the posterior is Beta(5, 2).

- MLE: $3/3 = 1$. The coin "always lands heads". It predicts a tail is impossible.
- MAP: the mode of Beta(5, 2), $\frac{5-1}{5+2-2} = 0.8$.
- Posterior mean: $5/7 \approx 0.714$. Full Bayes also hands you the spread: the 95% credible interval is roughly $(0.36, 0.96)$, which tells you three flips prove little.

MAP is "MLE plus a penalty"; taking logs,

$$
\hat{\theta}_{\text{MAP}} = \arg\max_\theta \Big[ \underbrace{\log p(D \mid \theta)}_{\text{fit}} + \underbrace{\log p(\theta)}_{\text{penalty}} \Big] .
$$

With a flat prior, MAP equals MLE. With lots of data, the fit term grows with $n$ while the penalty stays fixed, so MAP and MLE converge. They differ most when data are scarce, which is exactly when a guardrail helps.

MAP is still a single point. It inherits MLE's main weakness: it reports no uncertainty, and predictions made from it are overconfident. It also has a subtle flaw the posterior mean does not: **it depends on how you parameterize**. A density changes shape when you change variables (the Jacobian factor), so its peak moves. The posterior over the log-odds $\phi = \log\frac{\theta}{1-\theta}$ has its mode at a different $\theta$ than the posterior over $\theta$ itself, even though the two describe the same beliefs. The posterior median and credible intervals have no such problem.

### Regularization is a prior

Linear regression with Gaussian noise: $y_i = w^\top x_i + \varepsilon_i$ with $\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$. Put an independent Gaussian prior on each weight, $w_j \sim \mathcal{N}(0, \tau^2)$. The negative log posterior is

$$
-\log p(w \mid D) = \frac{1}{2\sigma^2} \lVert y - Xw \rVert^2 + \frac{1}{2\tau^2} \lVert w \rVert^2 + \text{const}.
$$

Multiply by $2\sigma^2$ (which does not move the minimum):

$$
\hat{w}_{\text{MAP}} = \arg\min_w \; \lVert y - Xw \rVert^2 + \lambda \lVert w \rVert^2, \qquad \lambda = \frac{\sigma^2}{\tau^2} .
$$

That is [ridge regression](../ml/supervised-learning#l2-regularization-ridge). The regularization strength has a meaning: noise variance divided by prior variance. A tight prior (small $\tau$, "weights should be small") or noisy data (large $\sigma$) both call for more regularization.

Replace the Gaussian prior by a **Laplace** prior, $p(w_j) \propto e^{-\lvert w_j \rvert / b}$, and the penalty becomes $\frac{1}{b} \sum_j \lvert w_j \rvert$: the MAP estimate is the [lasso](../ml/supervised-learning#l1-regularization-lasso), with $\lambda = 2\sigma^2 / b$ in the same scaling. The Laplace density has a sharp peak at zero, and that corner is what lets the MAP estimate land exactly on zero.

Two refinements that a pure "regularization = prior" slogan hides:

1. **Only the MAP is sparse.** Under a Laplace prior, the posterior mean of a weight is never exactly zero. Sparsity comes from taking the mode, not from the Bayesian model itself. Bayesian methods that want real sparsity use other priors (spike-and-slab, horseshoe).
2. **Full Bayes gives more than ridge.** With a Gaussian prior the posterior is itself Gaussian: mean equal to the ridge solution, covariance $\big(X^\top X / \sigma^2 + I/\tau^2\big)^{-1}$. That covariance gives error bars on every prediction, wider where the training data were sparse. This is **Bayesian linear regression**, and its kernelized form is the Gaussian process used in Bayesian optimization.

Weight decay in neural networks is the same Gaussian prior, applied to millions of weights.

```python
# 3 heads in 3 flips with a Beta(2, 2) prior: MLE, MAP, posterior mean differ.
post_335 = grid_posterior(log_t + log_1mt, 3 * log_t)        # Beta(5, 2)
map_theta = THETA[np.argmax(post_335)]
assert abs(map_theta - 0.8) < 1e-4
assert abs((THETA * post_335).sum() * DTH - 5 / 7) < 1e-6

# MAP is not invariant: the mode on the log-odds scale is at a different theta.
# Changing variables multiplies the density by d(theta)/d(phi) = theta * (1 - theta).
inner = slice(1, -1)                                          # avoid log(0) at the ends
density_phi = post_335[inner] * THETA[inner] * (1 - THETA[inner])
theta_at_phi_mode = THETA[inner][np.argmax(density_phi)]
assert abs(theta_at_phi_mode - 5 / 7) < 1e-4                  # not 0.8

# Ridge = MAP with a Gaussian prior, and the posterior also gives a covariance.
rng = np.random.default_rng(1)
X = rng.normal(size=(40, 3))
w_true = np.array([2.0, -1.0, 0.0])
sigma, tau = 1.5, 0.7
y = X @ w_true + sigma * rng.normal(size=40)

lam_ridge = sigma**2 / tau**2
w_ridge = np.linalg.solve(X.T @ X + lam_ridge * np.eye(3), X.T @ y)
post_prec = X.T @ X / sigma**2 + np.eye(3) / tau**2
w_post_mean = np.linalg.solve(post_prec, X.T @ y / sigma**2)
assert np.allclose(w_ridge, w_post_mean)


def neg_log_post_gauss(w):
    return np.sum((y - X @ w) ** 2) / (2 * sigma**2) + np.sum(w**2) / (2 * tau**2)


for _ in range(20):                                            # any perturbation scores worse
    assert neg_log_post_gauss(w_ridge) < neg_log_post_gauss(w_ridge + 0.05 * rng.normal(size=3))

# Laplace prior, one weight, one observation: the MAP soft-thresholds to exactly zero.
def laplace_map_1d(obs, s2, b):
    return math.copysign(max(abs(obs) - s2 / b, 0.0), obs)

ws = np.linspace(-3, 3, 600_001)
for obs in [2.0, 0.3, -1.2]:
    objective = (obs - ws) ** 2 / (2 * 1.0) + np.abs(ws) / 1.0
    assert abs(ws[np.argmin(objective)] - laplace_map_1d(obs, 1.0, 1.0)) < 1e-4
assert laplace_map_1d(0.3, 1.0, 1.0) == 0.0
```

## Comparing models

Bayes' rule also works one level up, on models. With models $M_1$ and $M_2$:

$$
\frac{P(M_1 \mid D)}{P(M_2 \mid D)} = \underbrace{\frac{p(D \mid M_1)}{p(D \mid M_2)}}_{\text{Bayes factor}} \times \frac{P(M_1)}{P(M_2)} .
$$

This is the [odds form of Bayes](./probability#bayes-in-odds-form) again. The new ingredient is the **marginal likelihood** of each model, the evidence from before:

$$
p(D \mid M) = \int p(D \mid \theta, M)\, p(\theta \mid M)\, d\theta .
$$

It is the probability that the model, with its parameters drawn from its prior, would have produced your data. That makes it a built-in **Occam's razor**. A flexible model spreads its prior probability over many possible datasets, so it assigns each one less. A simple model bets on a narrow range. If the data land in that narrow range, the simple model wins, even though the flexible one could also fit them.

**Worked example.** Is a coin fair? $M_0$: $\theta = 0.5$ exactly. $M_1$: $\theta \sim \operatorname{Uniform}(0, 1)$. For $k$ heads in $n$ flips (as counts), $p(D \mid M_0) = \binom{n}{k} 2^{-n}$, and under $M_1$ every count from 0 to $n$ is equally likely, so $p(D \mid M_1) = \frac{1}{n + 1}$.

- 9 heads in 10: $M_0$ gives $10/1024 \approx 0.0098$; $M_1$ gives $1/11 \approx 0.091$. Bayes factor about 9.3 for "biased".
- 5 heads in 10: $M_0$ gives $252/1024 \approx 0.246$; $M_1$ gives $0.091$. Bayes factor about 2.7 for "fair".

The flexible model can explain 5 out of 10 perfectly well (with $\theta$ near 0.5), but it also had to reserve probability for 0, 1, 2 and 10 heads, so it is penalized for the outcomes it predicted and did not see.

**Cautions.** Bayes factors depend strongly on the prior width within each model, in a way posteriors do not. Make $M_1$'s prior absurdly wide and its evidence drops toward zero for any data. Use them with priors you would defend, and prefer predictive checks (held-out log-likelihood, cross-validation) when priors are arbitrary.

**BIC as a shortcut.** The marginal likelihood is an integral, often intractable. For large $n$, a Laplace approximation (a Gaussian around the peak) gives

$$
-2 \log p(D \mid M) \approx \text{BIC} = k \ln n - 2 \ln \hat{L} ,
$$

where $k$ is the number of parameters and $\hat{L}$ the maximized likelihood. Each parameter costs $\ln n$: the price of spreading prior mass over a dimension that the data then pin down to a width of about $1/\sqrt{n}$. This is why BIC is used to choose the number of [clusters in a Gaussian mixture](../ml/clustering) (lower is better).

```python
from math import comb, lgamma, log


def log_evidence_fair(k, n):
    return log(comb(n, k)) - n * log(2)


def log_evidence_uniform(k, n):
    return -log(n + 1)


bf_9 = math.exp(log_evidence_uniform(9, 10) - log_evidence_fair(9, 10))
bf_5 = math.exp(log_evidence_fair(5, 10) - log_evidence_uniform(5, 10))
assert round(bf_9, 1) == 9.3 and round(bf_5, 1) == 2.7

# BIC approximates the exact log Bayes factor well for large n (here 600 heads in 1000).
n_big, k_big = 1000, 600
exact_log_bf = log_evidence_uniform(k_big, n_big) - log_evidence_fair(k_big, n_big)
p_mle = k_big / n_big
loglik_1 = log(comb(n_big, k_big)) + k_big * log(p_mle) + (n_big - k_big) * log(1 - p_mle)
bic_1 = 1 * log(n_big) - 2 * loglik_1
bic_0 = 0 - 2 * log_evidence_fair(k_big, n_big)
assert abs(exact_log_bf - (bic_0 - bic_1) / 2) < 1.0        # within one nat of about 16.9
```

## Markov chains

Exact Bayesian answers need integrals over the posterior, and the grid method dies in high dimensions. The way out is to **sample** from the posterior and average over the samples. The tool for sampling from a distribution you can only evaluate up to a constant is a Markov chain, so this section builds Markov chains properly. They are worth knowing for their own sake too: PageRank, n-gram text models, queueing models, the [MDPs of reinforcement learning](../reinforcement-learning/mdps) and the forward process of [diffusion models](../deep-learning/generative-models#forward-noising) are all Markov chains.

### Definition and the transition matrix

A **Markov chain** is a sequence of random states $X_0, X_1, X_2, \ldots$ where the next state depends only on the current one, not on how you got there:

$$
P(X_{t+1} = j \mid X_t = i, X_{t-1}, \ldots, X_0) = P(X_{t+1} = j \mid X_t = i) .
$$

This is the **Markov property**: the present screens off the past. When these probabilities do not depend on $t$ (time-homogeneous, the only case here), a chain on states $1, \ldots, n$ is fully described by its **transition matrix** $P$ with entries $P_{ij} = P(X_{t+1} = j \mid X_t = i)$. Each row is a probability distribution over the next state, so every entry is non-negative and **every row sums to 1** (a row-stochastic matrix).

<figure>
<svg viewBox="0 0 360 270" width="360" role="img" aria-label="Three-state weather chain. Sunny stays sunny 0.7, goes to cloudy 0.2 and rainy 0.1. Cloudy goes to sunny 0.3, stays 0.4, goes to rainy 0.3. Rainy goes to sunny 0.2, cloudy 0.3, stays 0.5.">
  <defs><marker id="bi-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.4">
    <circle cx="180" cy="72" r="28"/>
    <circle cx="70" cy="212" r="28"/>
    <circle cx="290" cy="212" r="28"/>
    <path d="M162 94 L92 188" marker-end="url(#bi-arr)"/>
    <path d="M82 186 L152 92" marker-end="url(#bi-arr)" stroke-dasharray="5 3"/>
    <path d="M198 94 L268 188" marker-end="url(#bi-arr)"/>
    <path d="M278 186 L208 92" marker-end="url(#bi-arr)" stroke-dasharray="5 3"/>
    <path d="M98 206 L262 206" marker-end="url(#bi-arr)"/>
    <path d="M262 220 L98 220" marker-end="url(#bi-arr)" stroke-dasharray="5 3"/>
    <path d="M166 47 C150 12, 210 12, 194 47" marker-end="url(#bi-arr)"/>
    <path d="M44 228 C10 252, 20 182, 44 198" marker-end="url(#bi-arr)"/>
    <path d="M316 198 C340 182, 350 252, 316 228" marker-end="url(#bi-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="180" y="77">Sunny</text>
    <text x="70" y="217">Cloudy</text>
    <text x="290" y="217">Rainy</text>
    <text x="224" y="26">0.7</text>
    <text x="16" y="216">0.4</text>
    <text x="345" y="216">0.5</text>
    <text x="100" y="132">0.2</text>
    <text x="140" y="152">0.3</text>
    <text x="262" y="132">0.1</text>
    <text x="220" y="152">0.2</text>
    <text x="180" y="198">0.3</text>
    <text x="180" y="238">0.3</text>
  </g>
</svg>
<figcaption>A three-state weather chain. Each pair of states has one arrow per direction (the dashed one is the return trip), and each loop is the chance of staying put. A state's outgoing probabilities sum to 1 and form one row of the transition matrix.</figcaption>
</figure>

With states ordered (Sunny, Cloudy, Rainy):

$$
P = \begin{pmatrix} 0.7 & 0.2 & 0.1 \\ 0.3 & 0.4 & 0.3 \\ 0.2 & 0.3 & 0.5 \end{pmatrix}.
$$

**Convention.** Here distributions are **row vectors** and you multiply on the right: if $\mu_t$ is the distribution of $X_t$, then $\mu_{t+1} = \mu_t P$. Some texts, including the example in [Linear algebra for ML](./linear-algebra), use the transpose (columns sum to 1, column vectors, multiply on the left). The math is identical; only the bookkeeping flips.

### Multi-step transitions: Chapman-Kolmogorov

The probability of going from $i$ to $j$ in two steps must pass through some intermediate state $k$. Condition on it and use the Markov property:

$$
P(X_2 = j \mid X_0 = i) = \sum_k P_{ik} P_{kj} = (P^2)_{ij} .
$$

The same argument for $m$ steps then $n$ steps gives the **Chapman-Kolmogorov equations**,

$$
P^{(m+n)}_{ij} = \sum_k P^{(m)}_{ik} P^{(n)}_{kj}, \qquad \text{that is} \qquad P^{(m+n)} = P^{(m)} P^{(n)} ,
$$

so the $n$-step transition matrix is just the matrix power $P^n$, and $\mu_n = \mu_0 P^n$. From Sunny, the chance of Sunny two days later is $0.7 \cdot 0.7 + 0.2 \cdot 0.3 + 0.1 \cdot 0.2 = 0.57$.

### Stationary distributions

A distribution $\pi$ (a row vector with non-negative entries summing to 1) is **stationary** if one step of the chain leaves it unchanged:

$$
\pi P = \pi .
$$

If today's weather is drawn from $\pi$, so is tomorrow's, and every day after. In linear algebra terms, $\pi$ is a **left eigenvector** of $P$ with eigenvalue 1 (an ordinary eigenvector of $P^\top$). Eigenvalue 1 always exists for a stochastic matrix, because $P \mathbf{1} = \mathbf{1}$ (rows sum to 1), and no eigenvalue has absolute value above 1.

For the weather chain, $\pi P = \pi$ plus $\pi_S + \pi_C + \pi_R = 1$ is a small linear system. Its solution is $\pi = \left(\frac{21}{46}, \frac{13}{46}, \frac{12}{46}\right) \approx (0.457, 0.283, 0.261)$: in the long run, about 46% of days are sunny.

Three ways to compute $\pi$, all used in practice:

1. **Power iteration.** Start from any distribution and multiply by $P$ repeatedly. Each step costs one vector-matrix product, which is cheap even for huge sparse chains. This is how PageRank is computed.
2. **Eigenvector.** Ask a linear algebra library for the eigenvector of $P^\top$ with eigenvalue 1 and normalize it to sum to 1. Fine for small dense chains.
3. **Linear solve.** Write $\pi (P - I) = 0$, replace one (redundant) equation with $\sum_i \pi_i = 1$, and solve. Exact and fast for moderate sizes.

**How fast does power iteration converge?** Write the starting distribution in terms of $P$'s eigenvectors. Each step multiplies the component along eigenvalue $\lambda_k$ by $\lambda_k$. The $\lambda = 1$ component is $\pi$ and stays; the others decay like $\lvert \lambda_2 \rvert^t$, where $\lambda_2$ is the second-largest eigenvalue in absolute value. The **spectral gap** $1 - \lvert \lambda_2 \rvert$ sets the speed. For the weather chain $\lvert \lambda_2 \rvert \approx 0.47$, so the error shrinks by about half each day and the starting weather is forgotten within a week or two.

Why repeated multiplication converges, and how fast, is derived in [power iteration](./linear-algebra#power-iteration-eigenvectors-from-matrix-vector-products).

### When is the long run well behaved?

Two things can go wrong.

**The chain can be split.** If some states cannot reach others, the chain's long-run behavior depends on where it starts, and there can be many stationary distributions. A chain is **irreducible** if every state can reach every other state with positive probability in some number of steps.

**The chain can cycle.** The two-state chain that always switches, $P = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}$, has stationary distribution $(0.5, 0.5)$, but started in state 1 its distribution alternates $(1, 0), (0, 1), (1, 0), \ldots$ forever and never converges. The **period** of a state is the greatest common divisor of the lengths of all paths that return to it. Here every return takes an even number of steps, so the period is 2. A chain is **aperiodic** if every state has period 1. A single self-loop ($P_{ii} > 0$) makes a state aperiodic, which is why the standard fix is a **lazy chain**, $\frac{1}{2}(I + P)$: flip a coin each step to decide whether to move at all.

**The ergodic theorem for finite chains.** If a finite chain is irreducible and aperiodic (it is then called **ergodic**):

- it has exactly one stationary distribution $\pi$, and every $\pi_i > 0$;
- from any starting distribution, $\mu_0 P^t \to \pi$;
- **time averages equal space averages**: for any function $f$ of the state, $\frac{1}{T} \sum_{t=1}^{T} f(X_t) \to \sum_i \pi_i f(i)$ with probability 1. In particular, the fraction of time spent in state $i$ tends to $\pi_i$.

The last bullet only needs irreducibility, and it is the one MCMC relies on. It says one long run of a chain can stand in for independent draws from $\pi$: average a function along the trajectory and you get its expectation under $\pi$.

A related fact: the expected time to return to state $i$, starting from $i$, is $1 / \pi_i$. A state visited 25% of the time is revisited every 4 steps on average.

How fast a walk on a graph converges is set by an eigenvalue gap; see [the spectral gap and mixing time](./spectral-graph-theory#the-spectral-gap-and-mixing-time).

### Detailed balance and reversibility

Checking $\pi P = \pi$ means checking a sum for every state. There is a stronger, local condition that is often easier. A distribution $\pi$ satisfies **detailed balance** with $P$ if, for every pair of states,

$$
\pi_i P_{ij} = \pi_j P_{ji} .
$$

Read it as flow. In the long run, the rate of moving from $i$ to $j$ is (fraction of time at $i$) times (probability of stepping to $j$), and detailed balance says the flow along every edge is the same in both directions.

**Detailed balance implies stationarity.** Sum both sides over $i$:

$$
\sum_i \pi_i P_{ij} = \sum_i \pi_j P_{ji} = \pi_j \sum_i P_{ji} = \pi_j .
$$

The left side is $(\pi P)_j$, so $\pi P = \pi$. That one line is the foundation of Metropolis-Hastings: to build a chain with a desired stationary distribution, it is enough to make every pair of moves balance.

The converse is false. A chain that cycles $1 \to 2 \to 3 \to 1$ with probability 0.9 (and goes backward with 0.1) has the uniform stationary distribution, but the flow around the cycle runs one way, so detailed balance fails. Chains that do satisfy it are called **reversible**: run backward in time, a stationary reversible chain looks statistically the same.

**Random walk on a graph.** On an undirected graph, step from a node to a uniformly random neighbor. With $d_i$ the degree of node $i$ and $m$ the number of edges, $\pi_i = d_i / 2m$ satisfies detailed balance, since $\pi_i P_{ij} = \frac{d_i}{2m} \cdot \frac{1}{d_i} = \frac{1}{2m}$ is symmetric in $i$ and $j$. Long-run, a random walker visits each node in proportion to its number of connections.

### Absorbing chains

Some states trap the chain: once entered, it stays. A state $i$ is **absorbing** if $P_{ii} = 1$. Games that end, users who churn, and a gambler who goes broke all lead to absorbing chains. The questions are different now: not "where does it spend its time in the long run?" (in the trap) but "how long until absorption, and which trap?"

Order the states with the $r$ transient ones first and write

$$
P = \begin{pmatrix} Q & R \\ 0 & I \end{pmatrix},
$$

where $Q$ holds transient-to-transient probabilities and $R$ transient-to-absorbing ones. Then:

- $(Q^t)_{ij}$ is the probability of being at transient $j$ after $t$ steps from $i$. Summing over all $t$ counts expected visits, a geometric series of matrices: $N = I + Q + Q^2 + \cdots = (I - Q)^{-1}$, the **fundamental matrix**. $N_{ij}$ is the expected number of visits to $j$ starting from $i$.
- The expected number of steps before absorption is the row sum, $t = N \mathbf{1}$.
- The probability of ending in each absorbing state is $B = N R$.

**Worked example: gambler's ruin.** You hold 2 dollars and bet 1 dollar on each flip of a fair coin until you have 0 or 4 dollars. States 1, 2, 3 are transient; 0 and 4 absorb. By symmetry you finish with 4 dollars with probability $1/2$, and the fundamental matrix confirms it and gives the expected duration, 4 flips. In general, starting with $i$ dollars, a target of $N$ and a fair coin, you win with probability $i/N$ after $i(N - i)$ flips on average. The "condition on the first step" equations from [expected flips](./probability#expected-flips-condition-on-the-first-step) are exactly $(I - Q)\,t = \mathbf{1}$ written out by hand.

Closed forms for these hitting probabilities, and a martingale proof, are in [Stochastic processes and queues](./stochastic-processes#martingales).

### PageRank: the web as a Markov chain

Imagine a surfer who clicks a random link on each page. The fraction of time they spend on a page, in the long run, is a measure of its importance: pages that many pages link to get visited often, and links from often-visited pages count more. That fraction is the stationary distribution of the surfer's Markov chain. This is the idea behind **PageRank**, described by Page, Brin, Motwani and Winograd in 1999.

The raw link chain is broken in both ways the ergodic theorem warns about. Pages with no outgoing links (dangling nodes) trap the surfer; groups of pages that only link among themselves split the chain; link loops can create periodicity. The fix is **teleportation**: with probability $d$ (the damping factor, classically 0.85) follow a random outgoing link, and with probability $1 - d$ jump to a page chosen uniformly at random. A dangling page always teleports. The resulting matrix

$$
G = d\, S + \frac{1 - d}{n} \mathbf{1}\mathbf{1}^\top
$$

(where $S$ is the link-following matrix with dangling rows replaced by uniform ones) has every entry positive. That makes the chain irreducible and aperiodic, so the ranking exists and is unique. Its second eigenvalue is at most $d$ in absolute value, so power iteration converges at least as fast as $0.85^t$: about 50 iterations for 3 to 4 digits, independent of the size of the web. Each iteration is one sparse matrix-vector product, which is why it scaled to billions of pages (see the [MapReduce formulation](../coursework/cs-6350-big-data)).

```python
P_weather = np.array([[0.7, 0.2, 0.1],
                      [0.3, 0.4, 0.3],
                      [0.2, 0.3, 0.5]])
assert np.allclose(P_weather.sum(axis=1), 1.0)

# Chapman-Kolmogorov: two-step probabilities are the matrix square.
P2 = P_weather @ P_weather
assert math.isclose(P2[0, 0], 0.57)
assert np.allclose(np.linalg.matrix_power(P_weather, 5),
                   np.linalg.matrix_power(P_weather, 2) @ np.linalg.matrix_power(P_weather, 3))


def stationary_power(P, iters=200):
    mu = np.full(len(P), 1.0 / len(P))
    for _ in range(iters):
        mu = mu @ P
    return mu


def stationary_eig(P):
    vals, vecs = np.linalg.eig(P.T)                    # left eigenvectors of P
    v = np.real(vecs[:, np.argmin(np.abs(vals - 1.0))])
    return v / v.sum()


def stationary_solve(P):
    n = len(P)
    A = (P - np.eye(n)).T
    A[-1, :] = 1.0                                     # replace one equation by sum(pi) = 1
    rhs = np.zeros(n)
    rhs[-1] = 1.0
    return np.linalg.solve(A, rhs)


pi_w = stationary_power(P_weather)
assert np.allclose(pi_w, stationary_eig(P_weather))
assert np.allclose(pi_w, stationary_solve(P_weather))
assert np.allclose(pi_w, np.array([21, 13, 12]) / 46)
assert np.allclose(pi_w @ P_weather, pi_w)

# Convergence speed is set by the second-largest eigenvalue magnitude.
lam2 = sorted(np.abs(np.linalg.eigvals(P_weather)))[-2]
assert 0.47 < lam2 < 0.48
err = [np.abs(np.array([1.0, 0, 0]) @ np.linalg.matrix_power(P_weather, t) - pi_w).sum() for t in (10, 20)]
assert err[1] / err[0] < 1.5 * lam2**10

# Ergodic theorem: the fraction of time in each state along ONE long run approaches pi.
def simulate_chain(P, steps, start, rng):
    cum = np.cumsum(P, axis=1)
    u = rng.random(steps)
    states = np.empty(steps, dtype=int)
    s = start
    for t in range(steps):
        s = int(np.searchsorted(cum[s], u[t]))
        states[t] = s
    return states


run = simulate_chain(P_weather, 60_000, start=2, rng=np.random.default_rng(2))
assert np.allclose(np.bincount(run, minlength=3) / len(run), pi_w, atol=0.01)

# A periodic chain has a stationary distribution but does not converge; the lazy version does.
flip = np.array([[0.0, 1.0], [1.0, 0.0]])
assert np.allclose(np.array([1.0, 0.0]) @ np.linalg.matrix_power(flip, 101), [0.0, 1.0])
lazy = 0.5 * (np.eye(2) + flip)
assert np.allclose(np.array([1.0, 0.0]) @ np.linalg.matrix_power(lazy, 60), [0.5, 0.5])

# Detailed balance: random walk on an undirected graph has pi proportional to degree.
adj = np.array([[0, 1, 1, 1],
                [1, 0, 1, 0],
                [1, 1, 0, 0],
                [1, 0, 0, 0]], dtype=float)
deg = adj.sum(axis=1)
P_walk = adj / deg[:, None]
pi_deg = deg / deg.sum()
flow = pi_deg[:, None] * P_walk
assert np.allclose(flow, flow.T)                       # pi_i P_ij = pi_j P_ji
assert np.allclose(stationary_solve(P_walk), pi_deg)

# A one-way cycle: stationary but NOT reversible.
cyc = np.array([[0.0, 0.9, 0.1], [0.1, 0.0, 0.9], [0.9, 0.1, 0.0]])
pi_cyc = stationary_solve(cyc)
assert np.allclose(pi_cyc, [1 / 3, 1 / 3, 1 / 3])
assert not np.allclose(pi_cyc[:, None] * cyc, (pi_cyc[:, None] * cyc).T)

# Absorbing chain: gambler's ruin from 2 dollars with target 4, fair coin.
Q = np.array([[0.0, 0.5, 0.0],                          # transient states 1, 2, 3 dollars
              [0.5, 0.0, 0.5],
              [0.0, 0.5, 0.0]])
R = np.array([[0.5, 0.0],                               # absorbing states 0 and 4 dollars
              [0.0, 0.0],
              [0.0, 0.5]])
N_fund = np.linalg.inv(np.eye(3) - Q)
steps_to_absorb = N_fund @ np.ones(3)
absorb_probs = N_fund @ R
assert np.allclose(steps_to_absorb, [3, 4, 3])          # i * (N - i)
assert np.allclose(absorb_probs[:, 1], [0.25, 0.5, 0.75])  # i / N


def pagerank(links, n, d=0.85, iters=100):
    """links: dict page -> list of pages it links to. Returns the stationary distribution."""
    S = np.zeros((n, n))
    for i in range(n):
        outs = links.get(i, [])
        if outs:
            S[i, outs] = 1.0 / len(outs)
        else:
            S[i, :] = 1.0 / n                            # dangling page: jump anywhere
    G = d * S + (1 - d) / n
    r = np.full(n, 1.0 / n)
    for _ in range(iters):
        r = r @ G
    return r, G


web = {0: [1, 2], 1: [2], 2: [0], 3: [2], 4: []}         # page 4 is dangling
ranks, G = pagerank(web, 5)
assert np.isclose(ranks.sum(), 1.0)
assert np.allclose(ranks, stationary_eig(G))
assert np.argmax(ranks) == 2                            # most pages point at page 2
assert (G > 0).all()                                    # teleportation makes the chain ergodic
```

## Monte Carlo integration

Almost everything you want from a posterior is an expectation: the posterior mean is $\mathbb{E}[\theta]$, a probability is $\mathbb{E}[\mathbf{1}\{\theta > 0.5\}]$, the predictive is $\mathbb{E}[p(\tilde{x} \mid \theta)]$. **Monte Carlo integration** estimates an expectation by averaging over random draws:

$$
\mathbb{E}_p[f(X)] = \int f(x)\, p(x)\, dx \;\approx\; \frac{1}{S} \sum_{s=1}^{S} f(x_s), \qquad x_s \sim p .
$$

The law of large numbers makes it converge, and the central limit theorem gives the error: the standard error is $\sigma_f / \sqrt{S}$, where $\sigma_f$ is the standard deviation of $f(X)$. Two facts make this the default tool:

- **The error does not depend on the dimension.** A grid in 50 dimensions is hopeless; Monte Carlo in 50 dimensions has the same $1/\sqrt{S}$ rate as in one. The dimension can still hurt through $\sigma_f$ and through how hard it is to draw the samples, but not through the rate.
- **The rate is slow.** Each extra digit of accuracy costs 100 times the samples. Monte Carlo is for "good to two or three digits", not for ten.

### Importance sampling

Sometimes you cannot sample from $p$, or sampling from $p$ is wasteful because the action is in a region $p$ rarely visits. Rewrite the expectation using any distribution $q$ that you can sample from and that is positive wherever $p f$ is:

$$
\mathbb{E}_p[f(X)] = \int f(x) \frac{p(x)}{q(x)} q(x)\, dx = \mathbb{E}_q\!\left[ f(X)\, w(X) \right], \qquad w(x) = \frac{p(x)}{q(x)} .
$$

Draw from $q$, and reweight each draw by how much more (or less) likely it was under $p$. The weights correct for sampling from the wrong distribution.

**Rare events.** For $P(Z > 4)$ with $Z \sim \mathcal{N}(0,1)$, the true value is about $3.2 \times 10^{-5}$. A plain Monte Carlo run of 100,000 draws sees about 3 hits, so its estimate is noise. Sampling from $q = \mathcal{N}(4, 1)$ puts half the draws in the region of interest, and the weights $p/q$ shrink them back down; the estimate is accurate to a few percent with the same budget.

**Unnormalized targets.** A posterior is usually known only up to its constant: $\tilde{p}(\theta) = p(D \mid \theta) p(\theta)$. **Self-normalized importance sampling** uses weights $w_s = \tilde{p}(\theta_s)/q(\theta_s)$ and divides by their sum, so the unknown constant cancels:

$$
\mathbb{E}_p[f] \approx \frac{\sum_s w_s f(\theta_s)}{\sum_s w_s} .
$$

**The failure mode.** If $q$ has lighter tails than $p$, or is centered in the wrong place, a few draws get enormous weights and dominate the average. The estimate is then unbiased in theory and useless in practice. A diagnostic is the **effective sample size of the weights**, $\frac{(\sum_s w_s)^2}{\sum_s w_s^2}$: it equals $S$ when all weights are equal and drops toward 1 when one weight dominates. In high dimensions, finding a $q$ close enough to $p$ is nearly as hard as the original problem, which is why MCMC, which adapts to $p$ as it goes, took over.

```python
rng = np.random.default_rng(3)

# Plain Monte Carlo: integral of exp(-x^2) on [0, 1] = 0.746824...
S = 100_000
fx = np.exp(-rng.random(S) ** 2)
mc_est, mc_se = fx.mean(), fx.std() / math.sqrt(S)
true_val = 0.7468241328124271
assert abs(mc_est - true_val) < 4 * mc_se and mc_se < 0.001

# Importance sampling for a rare event: P(Z > 4).
p_true = 0.5 * math.erfc(4 / math.sqrt(2))
z = rng.standard_normal(S)
naive = (z > 4).mean()                                   # a handful of hits at best
xq = rng.normal(4.0, 1.0, S)
weights = np.exp(-0.5 * xq**2 + 0.5 * (xq - 4.0) ** 2)   # N(0,1) density / N(4,1) density
is_est = np.mean((xq > 4) * weights)
assert abs(is_est - p_true) / p_true < 0.03
assert abs(naive - p_true) / p_true > abs(is_est - p_true) / p_true


def weight_ess(w):
    return w.sum() ** 2 / (w**2).sum()


# Self-normalized IS for the Beta(9, 5) posterior using only the unnormalized density.
theta_q = rng.random(S)                                  # proposal: uniform on (0, 1)
w_post = theta_q**8 * (1 - theta_q) ** 4                 # likelihood x Beta(2, 2) prior, no constant
snis_mean = np.sum(w_post * theta_q) / np.sum(w_post)
assert abs(snis_mean - 9 / 14) < 0.005
assert 0.3 * S < weight_ess(w_post) < 0.6 * S            # decent: uniform covers the posterior

# A badly placed proposal collapses the effective sample size.
theta_bad = rng.beta(1, 8, S)                            # mass near 0, posterior near 0.65
w_bad = theta_bad**8 * (1 - theta_bad) ** 4 / ((1 - theta_bad) ** 7 * 8)
assert weight_ess(w_bad) < 0.01 * S
```

## MCMC: sampling from the posterior

### The idea

We want draws from a posterior $\pi(\theta) = \tilde{\pi}(\theta) / Z$, where we can evaluate $\tilde{\pi}(\theta) = p(D \mid \theta)\, p(\theta)$ at any $\theta$ but the constant $Z = p(D)$ is an intractable integral. **Markov chain Monte Carlo** reverses the usual Markov chain question. Instead of "given a chain, what is its stationary distribution?", it asks "given a distribution, design a chain that has it as its stationary distribution". Then run the chain for a long time. By the ergodic theorem, its states behave like (correlated) draws from $\pi$, and averages along the run converge to posterior expectations.

Detailed balance makes the design problem local. We need $\pi(x)\, T(x \to y) = \pi(y)\, T(y \to x)$ for every pair $x, y$, and that condition only involves the **ratio** $\pi(y)/\pi(x) = \tilde{\pi}(y)/\tilde{\pi}(x)$. The unknown $Z$ cancels. That is the entire trick.

### Metropolis-Hastings, derived from detailed balance

Start with any **proposal** distribution $q(y \mid x)$ that suggests a move from $x$ to $y$ (for example, $y = x + $ Gaussian noise). It will not satisfy detailed balance by itself. Fix it by accepting the proposed move only with some probability $\alpha(x, y)$; if rejected, stay at $x$. For $x \ne y$ the chain's transition density is then $T(x \to y) = q(y \mid x)\, \alpha(x, y)$, and detailed balance requires

$$
\pi(x)\, q(y \mid x)\, \alpha(x, y) = \pi(y)\, q(x \mid y)\, \alpha(y, x) .
$$

Define the ratio

$$
r(x, y) = \frac{\pi(y)\, q(x \mid y)}{\pi(x)\, q(y \mid x)} = \frac{\tilde{\pi}(y)\, q(x \mid y)}{\tilde{\pi}(x)\, q(y \mid x)} ,
$$

and note $r(y, x) = 1 / r(x, y)$. Detailed balance asks for $\alpha(x, y) / \alpha(y, x) = r(x, y)$. We want acceptance probabilities as large as possible (rejections waste work), and they cannot exceed 1. The largest choice is

$$
\boxed{\alpha(x, y) = \min\big(1,\ r(x, y)\big)} .
$$

**Check.** Suppose $r(x, y) \le 1$. Then $\alpha(x, y) = r(x, y)$, and since $r(y, x) = 1/r(x,y) \ge 1$, $\alpha(y, x) = 1$. Left side: $\pi(x) q(y \mid x) \cdot \frac{\pi(y) q(x \mid y)}{\pi(x) q(y \mid x)} = \pi(y) q(x \mid y)$. Right side: $\pi(y) q(x \mid y) \cdot 1$. Equal. The case $r \ge 1$ is the same with $x$ and $y$ swapped. So $\pi$ is stationary, and as long as the proposal can eventually reach everywhere $\pi$ is positive (irreducibility; the possibility of rejection makes it aperiodic), the chain converges to $\pi$.

**The algorithm.** From the current state $x$:

1. Propose $y \sim q(\cdot \mid x)$.
2. Compute $r = \frac{\tilde{\pi}(y)\, q(x \mid y)}{\tilde{\pi}(x)\, q(y \mid x)}$ (in logs, to avoid underflow).
3. With probability $\min(1, r)$ move to $y$; otherwise **stay at $x$ and record $x$ again**.

With a **symmetric** proposal, $q(y \mid x) = q(x \mid y)$, the $q$ terms cancel and $r = \tilde{\pi}(y)/\tilde{\pi}(x)$. This is the original **Metropolis** algorithm (1953): always accept a move uphill in probability, accept a move downhill with probability equal to the ratio. It looks like a noisy hill climber that never stops wandering, and the wandering is what turns it from an optimizer into a sampler.

### Tuning the step size

For a random-walk proposal $y = x + s \cdot \varepsilon$ with $\varepsilon \sim \mathcal{N}(0, I)$, the step size $s$ controls everything:

- **Too small:** nearly every proposal is accepted, but each moves a tiny distance. The chain diffuses slowly, like a random walk, and takes forever to cross the distribution.
- **Too large:** proposals land far out in the tails, where $\tilde{\pi}$ is tiny, and are almost all rejected. The chain sits still for long stretches.
- **About right:** a moderate acceptance rate. Theory for Gaussian-like targets (Roberts, Gelman and Gilks, 1997) suggests about 0.44 in one dimension and about 0.234 in high dimensions. These are rules of thumb, not targets to hit exactly.

<figure>
<svg viewBox="0 0 360 225" width="360" role="img" aria-label="Three trace plots of a Metropolis sampler on a standard normal target. With a tiny step the trace drifts slowly. With a good step it jumps around the whole range with some flat spots. With a huge step it is flat for long stretches because almost every proposal is rejected.">
  <g fill="none" stroke="currentColor">
    <path d="M70 45 L355 45 M70 115 L355 115 M70 185 L355 185" stroke-width="0.6" stroke-dasharray="2 3"/>
    <path d="M70 45 L73 45 L75 45 L78 46 L80 46 L83 47 L86 46 L88 46 L91 46 L93 48 L96 48 L99 50 L101 52 L104 52 L106 52 L109 52 L112 54 L114 54 L117 55 L119 56 L122 55 L125 55 L127 55 L130 54 L132 57 L135 56 L138 54 L140 55 L143 55 L145 54 L148 53 L151 54 L153 54 L156 56 L158 56 L161 55 L164 56 L166 58 L169 58 L171 58 L174 58 L177 56 L179 56 L182 57 L184 58 L187 59 L190 58 L192 57 L195 55 L197 55 L200 54 L203 57 L205 58 L208 55 L210 56 L213 55 L216 56 L218 55 L221 55 L223 56 L226 58 L229 57 L231 58 L234 61 L236 60 L239 59 L242 58 L244 57 L247 59 L249 57 L252 58 L255 59 L257 60 L260 60 L262 61 L265 62 L268 62 L270 62 L273 62 L275 62 L278 63 L281 63 L283 63 L286 63 L288 63 L291 62 L294 62 L296 61 L299 62 L301 63 L304 64 L307 64 L309 65 L312 65 L314 65 L317 64 L320 65 L322 64 L325 64 L327 63 L330 61 L333 59 L335 58 L338 57 L340 55 L343 57 L346 59 L348 58 L351 58 L353 57" stroke-width="1.4"/>
    <path d="M70 115 L73 114 L88 114 L91 131 L93 124 L96 124 L99 126 L101 126 L104 110 L106 108 L114 108 L117 123 L125 123 L127 122 L130 121 L132 109 L135 109 L138 124 L148 124 L151 116 L153 110 L156 108 L158 114 L174 114 L177 110 L179 114 L182 114 L184 115 L187 115 L190 104 L192 112 L195 113 L197 122 L213 122 L216 118 L221 118 L223 122 L226 115 L229 115 L231 135 L234 102 L236 102 L239 106 L244 106 L247 126 L252 126 L255 120 L257 121 L260 123 L262 123 L265 121 L268 113 L275 113 L278 128 L283 128 L286 129 L291 129 L294 106 L296 116 L299 119 L304 119 L307 123 L312 123 L314 115 L325 115 L327 102 L330 110 L333 110 L335 114 L346 114 L348 136 L353 136" stroke-width="1.4"/>
    <path d="M70 185 L78 185 L80 184 L99 184 L101 173 L109 173 L112 186 L132 186 L135 193 L138 182 L169 182 L171 189 L182 189 L184 203 L203 204 L205 189 L353 189" stroke-width="1.4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="end">
    <text x="64" y="40">tiny</text><text x="64" y="54">step</text>
    <text x="64" y="110">good</text><text x="64" y="124">step</text>
    <text x="64" y="180">huge</text><text x="64" y="194">step</text>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="212" y="220">iteration (110 steps each)</text>
  </g>
</svg>
<figcaption>Trace plots of random-walk Metropolis on a standard normal target with step sizes 0.15, 2.4 and 25. Acceptance rates were about 94%, 43% and 8%. Only the middle chain covers the target's range in 110 steps.</figcaption>
</figure>

### A sampler that recovers a known posterior

The coin example has the exact answer Beta(9, 5), so it is a good test. The sampler only sees the unnormalized log posterior $8 \log\theta + 4 \log(1 - \theta)$; proposals outside $(0, 1)$ have zero density and are always rejected.

```python
def metropolis(log_target, x0, step, n_steps, rng):
    """Random-walk Metropolis. log_target may be unnormalized and may return -inf."""
    x, lp = x0, log_target(x0)
    samples = np.empty(n_steps)
    accepted = 0
    for i in range(n_steps):
        y = x + step * rng.standard_normal()
        lp_y = log_target(y)
        if math.log(rng.random()) < lp_y - lp:           # accept with prob min(1, ratio)
            x, lp = y, lp_y
            accepted += 1
        samples[i] = x                                    # a rejection records x again
    return samples, accepted / n_steps


def log_coin_posterior(th):
    if not 0.0 < th < 1.0:
        return -math.inf
    return 8 * math.log(th) + 4 * math.log(1 - th)       # Beta(2,2) prior x 7 heads, 3 tails


rng = np.random.default_rng(4)
draws, acc_rate = metropolis(log_coin_posterior, x0=0.5, step=0.25, n_steps=40_000, rng=rng)
kept = draws[2_000:]                                      # discard warm-up
assert 0.3 < acc_rate < 0.7
assert abs(kept.mean() - 9 / 14) < 0.01                  # exact mean 0.643
assert abs(kept.var() - 45 / 2940) < 0.002               # exact variance 0.0153
lo_mh, hi_mh = np.quantile(kept, [0.025, 0.975])
assert abs(lo_mh - 0.386) < 0.02 and abs(hi_mh - 0.861) < 0.02

# Dropping rejected steps instead of repeating the current state gives the wrong answer.
def metropolis_buggy(log_target, x0, step, n_steps, rng):
    x, lp, out = x0, log_target(x0), []
    for _ in range(n_steps):
        y = x + step * rng.standard_normal()
        lp_y = log_target(y)
        if math.log(rng.random()) < lp_y - lp:
            x, lp = y, lp_y
            out.append(x)                                  # only records accepted moves
    return np.array(out)


buggy = metropolis_buggy(log_coin_posterior, 0.5, 0.5, 40_000, np.random.default_rng(4))
assert buggy.std() > 1.05 * math.sqrt(45 / 2940)        # spread is too wide: tails over-counted
```

### Gibbs sampling

In several dimensions, a random walk in all coordinates at once has to make one step size fit every direction. **Gibbs sampling** updates one coordinate (or block) at a time, drawing it exactly from its **full conditional distribution**: its distribution given the current values of all the others.

For $\theta = (\theta_1, \ldots, \theta_d)$, one sweep is:

$$
\theta_1 \sim p(\theta_1 \mid \theta_2, \ldots, \theta_d, D), \quad \theta_2 \sim p(\theta_2 \mid \theta_1, \theta_3, \ldots, D), \quad \ldots
$$

always using the newest values. Gibbs is a special case of Metropolis-Hastings in which the proposal is the full conditional. Plug that proposal into $r$: the joint density factors as (conditional) times (marginal of the other coordinates), the conditionals cancel against the proposal terms, and the marginals are equal because the other coordinates did not change. So $r = 1$ and every proposal is accepted.

Gibbs is attractive whenever the full conditionals are easy to sample, which is exactly what conjugacy buys. A model can have a messy joint posterior while each conditional is a beta, gamma or normal. Large hierarchical models, topic models (LDA) and the classic BUGS and JAGS software are built on this.

**Example: a normal with unknown mean and variance.** Data $x_1, \ldots, x_n \sim \mathcal{N}(\mu, 1/\tau)$, where $\tau$ is the precision. Priors: $\mu \sim \mathcal{N}(m_0, s_0^2)$ and $\tau \sim \operatorname{Gamma}(a_0, b_0)$. The joint posterior is not a standard distribution, but each conditional is:

- Given $\tau$, this is the normal-normal model with known variance: $\mu \mid \tau, D \sim \mathcal{N}\!\left(\frac{m_0/s_0^2 + \tau \sum_i x_i}{1/s_0^2 + n\tau},\ \frac{1}{1/s_0^2 + n\tau}\right)$.
- Given $\mu$, the likelihood in $\tau$ is $\tau^{n/2} e^{-\tau \sum_i (x_i - \mu)^2 / 2}$, which is gamma-shaped, so $\tau \mid \mu, D \sim \operatorname{Gamma}\!\left(a_0 + \frac{n}{2},\ b_0 + \frac{1}{2} \sum_i (x_i - \mu)^2\right)$.

Alternate the two draws.

**Where Gibbs struggles.** When coordinates are strongly correlated, each conditional is a narrow slice, and moving one axis at a time takes tiny zigzag steps along a diagonal ridge. On a bivariate normal with correlation $\rho$, the conditional of $x$ given $y$ is $\mathcal{N}(\rho y, 1 - \rho^2)$. With $\rho = 0.99$ the conditional standard deviation is 0.14 while the marginal is 1, and the chain crawls. Remedies: reparameterize to reduce correlation, update correlated coordinates together as a block, or use HMC.

```python
def gibbs_normal_model(xs, n_iter, rng, m0=0.0, s0_sq=100.0, a0=0.01, b0=0.01):
    """Gibbs sampler for x ~ N(mu, 1/tau) with N(m0, s0_sq) and Gamma(a0, b0) priors."""
    xs = np.asarray(xs)
    n, total = len(xs), xs.sum()
    mu, tau = xs.mean(), 1.0
    out = np.empty((n_iter, 2))
    for i in range(n_iter):
        prec = 1 / s0_sq + n * tau
        mu = rng.normal((m0 / s0_sq + tau * total) / prec, 1 / math.sqrt(prec))
        tau = rng.gamma(a0 + n / 2, 1 / (b0 + 0.5 * np.sum((xs - mu) ** 2)))
        out[i] = mu, tau
    return out


rng = np.random.default_rng(5)
data_g = rng.normal(3.0, 2.0, size=50)
chain_g = gibbs_normal_model(data_g, 6_000, rng)[500:]
mu_s, sigma_s = chain_g[:, 0], 1 / np.sqrt(chain_g[:, 1])
assert abs(mu_s.mean() - data_g.mean()) < 0.05           # weak priors: centered on the data
assert abs(sigma_s.mean() - data_g.std(ddof=1)) < 0.1
assert abs(mu_s.std() - data_g.std(ddof=1) / math.sqrt(50)) < 0.05   # about s / sqrt(n)


def gibbs_bivariate_normal(rho, n_iter, rng):
    x = y = 0.0
    sd = math.sqrt(1 - rho**2)
    out = np.empty((n_iter, 2))
    for i in range(n_iter):
        x = rng.normal(rho * y, sd)
        y = rng.normal(rho * x, sd)
        out[i] = x, y
    return out


bvn = gibbs_bivariate_normal(0.8, 20_000, np.random.default_rng(6))[500:]
assert np.allclose(bvn.mean(axis=0), 0, atol=0.06)
assert abs(np.corrcoef(bvn.T)[0, 1] - 0.8) < 0.03
```

### Burn-in, mixing and autocorrelation

**Burn-in (warm-up).** The chain starts wherever you put it, possibly in a region of negligible posterior probability. The early iterations reflect the start more than the target, so they are discarded. There is no magic number; diagnostics, not a rule like "drop 1000", tell you whether the chain has forgotten its start. Modern samplers also use warm-up to tune step sizes, which is another reason to throw it away.

**Mixing.** A chain **mixes well** if it moves around the whole posterior quickly; it **mixes poorly** if it gets stuck in one region or crawls. Poor mixing has two common causes: steps too small or too often rejected (tuning), and posterior geometry such as strong correlations, very different scales across parameters, or several separated modes. A multimodal posterior is the hardest case: a random walk may never cross the low-probability valley between modes, and a single chain will report one mode with total confidence.

**Autocorrelation.** Consecutive MCMC draws are correlated, because each one is a small move from the last. Correlated draws carry less information than independent ones. The **autocorrelation at lag $k$**, $\rho_k$, is the correlation between $\theta_t$ and $\theta_{t+k}$ along the chain. A well-mixing chain's autocorrelation drops to near zero within a few lags; a sticky chain's stays high for hundreds.

**Effective sample size (ESS).** The variance of the average of $S$ correlated draws, for large $S$, is

$$
\operatorname{Var}(\bar{\theta}) \approx \frac{\sigma^2}{S} \Big( 1 + 2 \sum_{k=1}^{\infty} \rho_k \Big) ,
$$

which is what you would get from $S_{\text{eff}} = S \,/\, \big(1 + 2 \sum_{k \ge 1} \rho_k\big)$ independent draws. That $S_{\text{eff}}$ is the **effective sample size**, and it, not the raw number of iterations, sets the Monte Carlo error: report $\sigma / \sqrt{S_{\text{eff}}}$. For a chain with $\rho_k = \phi^k$ (an AR(1) process), the sum is a geometric series and $S_{\text{eff}} = S \frac{1 - \phi}{1 + \phi}$. With $\phi = 0.9$, 10,000 iterations are worth about 526 independent draws. The Gibbs sampler on a bivariate normal is exactly this case for each coordinate, with $\phi = \rho^2$, so $\rho = 0.99$ leaves about 1% of the draws' worth of information.

In practice the infinite sum is truncated, because estimated autocorrelations at large lags are pure noise. A standard rule (Geyer's initial positive sequence) sums pairs $\rho_{2k-1} + \rho_{2k}$ until a pair turns negative.

**Thinning** (keeping every 10th draw) reduces storage but never increases the information in the run; it is not a fix for autocorrelation.

### Diagnostics: running several chains and R-hat

A single chain cannot tell you that it is missing part of the posterior; it only knows where it has been. The standard defense is to run several chains (commonly 4) from **dispersed starting points** and compare them. If they have all converged to the same distribution, the spread between chains should match the spread within each chain.

The **potential scale reduction factor** $\hat{R}$ (Gelman and Rubin, 1992) makes this precise. With $m$ chains of length $n$, let $W$ be the average within-chain variance and $B/n$ the variance of the chain means. Then

$$
\widehat{\operatorname{Var}} = \frac{n - 1}{n} W + \frac{B}{n}, \qquad \hat{R} = \sqrt{\frac{\widehat{\operatorname{Var}}}{W}} .
$$

If the chains agree, $B/n$ is small and $\hat{R} \approx 1$. If they are stuck in different places, $B/n$ is large and $\hat{R} > 1$. The current recommendation (Vehtari, Gelman, Simpson, Carpenter and Bürkner) is a rank-normalized, split-chain version, with $\hat{R}$ below 1.01 and a bulk and tail ESS of a few hundred per quantity before trusting the results.

Diagnostics can prove a chain has **not** converged; they can never prove it has. All chains can miss the same mode. Visual checks still help: **trace plots** (should look like a fuzzy caterpillar with no trends, as in the middle trace above), overlaid histograms from each chain, and pair plots of parameters to spot ridges and funnels.

```python
def autocorr(x, max_lag):
    x = x - x.mean()
    var = x @ x / len(x)
    return np.array([(x[: len(x) - k] @ x[k:]) / len(x) / var for k in range(max_lag)])


def effective_sample_size(x):
    """ESS with Geyer's initial positive sequence: sum lag pairs until one is negative."""
    rho = autocorr(x, min(len(x) // 2, 3000))
    total = 0.0
    for k in range(1, len(rho) - 1, 2):
        pair = rho[k] + rho[k + 1]
        if pair < 0:
            break
        total += pair
    return len(x) / (1 + 2 * total)


# Check the ESS estimator on an AR(1) chain, where the exact ratio is (1 - phi) / (1 + phi).
rng = np.random.default_rng(7)
for phi in (0.5, 0.9):
    noise = rng.standard_normal(50_000)
    ar = np.empty(50_000)
    ar[0] = noise[0]
    for t in range(1, 50_000):
        ar[t] = phi * ar[t - 1] + noise[t]
    ratio = effective_sample_size(ar) / len(ar)
    assert abs(ratio - (1 - phi) / (1 + phi)) < 0.25 * (1 - phi) / (1 + phi)

# Gibbs on a strongly correlated target mixes far worse.
ess_mild = effective_sample_size(gibbs_bivariate_normal(0.5, 20_000, rng)[:, 0])
ess_steep = effective_sample_size(gibbs_bivariate_normal(0.99, 20_000, rng)[:, 0])
assert ess_mild > 20 * ess_steep
assert ess_steep < 0.05 * 20_000


def r_hat(chains):
    """Classic Gelman-Rubin R-hat. chains: array of shape (m, n)."""
    chains = np.asarray(chains)
    n = chains.shape[1]
    W = chains.var(axis=1, ddof=1).mean()
    B_over_n = chains.mean(axis=1).var(ddof=1)
    var_hat = (n - 1) / n * W + B_over_n
    return math.sqrt(var_hat / W)


# Four chains from dispersed starts on the coin posterior agree ...
good_chains = [metropolis(log_coin_posterior, x0, 0.25, 6_000, np.random.default_rng(10 + i))[0][1_000:]
               for i, x0 in enumerate([0.05, 0.3, 0.7, 0.95])]
assert r_hat(good_chains) < 1.01

# ... while chains that are stuck in different places are caught.
rng = np.random.default_rng(8)
stuck = [rng.normal(0, 1, 5_000), rng.normal(0, 1, 5_000), rng.normal(3, 1, 5_000), rng.normal(3, 1, 5_000)]
assert r_hat(stuck) > 1.5
```

### Hamiltonian Monte Carlo

Random-walk proposals explore by diffusion: to travel a distance $L$ with steps of size $s$ takes about $(L/s)^2$ steps. In high dimensions the step size must shrink to keep acceptance up, and the random walk becomes hopeless. **Hamiltonian Monte Carlo (HMC)** proposes distant points that are still likely to be accepted, by using the gradient of the log posterior.

**The physics picture.** Turn the negative log posterior into a landscape: $U(\theta) = -\log \tilde{\pi}(\theta)$, low where the posterior is high. Place a frictionless puck on it, give it a random kick (a momentum $p$ drawn from $\mathcal{N}(0, I)$), and let it slide for a while. It speeds up going downhill into high-probability regions and slows going uphill. Total energy $H(\theta, p) = U(\theta) + \frac{1}{2}\lVert p \rVert^2$ is conserved, so the puck travels far along the contours of the distribution instead of diffusing. Where it ends up is the proposal.

**The algorithm.**

1. Draw a fresh momentum $p \sim \mathcal{N}(0, I)$.
2. Simulate the motion for $L$ steps of size $\varepsilon$ with the **leapfrog** integrator: half a momentum step using $-\nabla U$, alternating full position and momentum steps, and a final half momentum step.
3. Accept the endpoint with probability $\min\big(1, e^{-\Delta H}\big)$, where $\Delta H$ is the change in total energy.

Exact dynamics would conserve $H$ and every proposal would be accepted. Leapfrog is not exact, but it is reversible and volume-preserving, which is what makes the Metropolis correction in step 3 valid, and its energy error stays small, so acceptance rates of 0.65 to 0.9 are typical even for long trajectories.

**The costs.** HMC needs gradients of the log posterior (automatic differentiation provides them, as in deep learning), and it has two knobs, $\varepsilon$ and $L$. The **No-U-Turn Sampler (NUTS)** picks the trajectory length automatically by stopping when the path starts to double back, and adapts $\varepsilon$ during warm-up. NUTS is the default in Stan and PyMC. When the step size is too large for a region of high curvature (a narrow funnel, typical of hierarchical models), the energy error explodes; samplers report these as **divergences**, a warning that the posterior geometry is not being explored and the results may be biased.

HMC does not fix multimodality and cannot handle discrete parameters directly, but on smooth, continuous, high-dimensional posteriors it is often orders of magnitude more efficient per iteration than a random walk.

```python
def hmc_sampler(grad_U, U, x0, eps, n_leap, n_iter, rng):
    x = np.array(x0, dtype=float)
    out = np.empty((n_iter, len(x)))
    accepted = 0
    for i in range(n_iter):
        p = rng.standard_normal(len(x))
        x_new = x.copy()
        p_new = p - 0.5 * eps * grad_U(x_new)            # half step for momentum
        for step in range(n_leap):
            x_new = x_new + eps * p_new                    # full step for position
            if step < n_leap - 1:
                p_new = p_new - eps * grad_U(x_new)
        p_new = p_new - 0.5 * eps * grad_U(x_new)        # final half step
        dH = (U(x_new) + 0.5 * p_new @ p_new) - (U(x) + 0.5 * p @ p)
        if math.log(rng.random()) < -dH:
            x = x_new
            accepted += 1
        out[i] = x
    return out, accepted / n_iter


# Target: a strongly correlated 2-D Gaussian, the case that defeats Gibbs and random walks.
Sigma_t = np.array([[1.0, 0.95], [0.95, 1.0]])
Prec_t = np.linalg.inv(Sigma_t)
U_gauss = lambda q: 0.5 * q @ Prec_t @ q
grad_U_gauss = lambda q: Prec_t @ q

hmc_draws, hmc_acc = hmc_sampler(grad_U_gauss, U_gauss, [0.0, 0.0], eps=0.15, n_leap=20,
                                 n_iter=3_000, rng=np.random.default_rng(9))
assert hmc_acc > 0.8
assert np.allclose(np.cov(hmc_draws.T), Sigma_t, atol=0.1)

# Random-walk Metropolis in 2-D with the same number of iterations.
def rw_metropolis_2d(U, step, n_iter, rng):
    x = np.zeros(2)
    out = np.empty((n_iter, 2))
    for i in range(n_iter):
        y = x + step * rng.standard_normal(2)
        if math.log(rng.random()) < U(x) - U(y):
            x = y
        out[i] = x
    return out


rw_draws = rw_metropolis_2d(U_gauss, 0.5, 3_000, np.random.default_rng(9))
# HMC's draws are far less autocorrelated (each HMC iteration costs 20 gradient evaluations).
assert effective_sample_size(hmc_draws[:, 0]) > 10 * effective_sample_size(rw_draws[:, 0])
```

Why HMC needs a symplectic integrator is explained in [Numerical methods](./numerical-methods#symplectic-integrators).

## Variational inference

MCMC is exact in the limit but can be slow, and it is hard to scale to millions of data points or to run inside a training loop. **Variational inference (VI)** turns inference into optimization. Pick a family of tractable distributions $q_\phi(\theta)$, for example Gaussians with mean and variance $\phi$, and find the member closest to the posterior:

$$
q^* = \arg\min_{\phi}\ \mathrm{KL}\big(q_\phi(\theta) \,\Vert\, p(\theta \mid D)\big) .
$$

The KL divergence (from [Information theory](./information-theory)) contains the unknown posterior, so it cannot be computed directly. The same rearrangement used for VAEs fixes that. Write $p(\theta \mid D) = p(D, \theta)/p(D)$ inside the KL:

$$
\log p(D) = \underbrace{\mathbb{E}_{q}\big[\log p(D, \theta) - \log q_\phi(\theta)\big]}_{\text{ELBO}(\phi)} + \mathrm{KL}\big(q_\phi \,\Vert\, p(\theta \mid D)\big) .
$$

The left side does not depend on $\phi$, so **maximizing the ELBO is the same as minimizing the KL**, and the ELBO needs only the joint $p(D, \theta) = p(D \mid \theta)\,p(\theta)$, which you can evaluate. Because the KL is non-negative, the ELBO is a lower bound on the log evidence, and it is often used as a cheap stand-in for it in model comparison.

This is the identical derivation to [the VAE's ELBO](../deep-learning/generative-models#deriving-the-elbo), with the latent variable $z$ in place of the parameters $\theta$. A VAE is variational inference with two twists: one $q$ per data point, produced by an encoder network (**amortized inference**), and the generative model's parameters trained by the same objective. Diffusion models' training loss is also derived from an ELBO.

**Mean-field VI** assumes $q$ factorizes across parameters, $q(\theta) = \prod_j q_j(\theta_j)$. Coordinate ascent then updates one factor at a time, each update having a closed form for conjugate models; it looks like a deterministic cousin of Gibbs sampling.

**What VI gets wrong.** Minimizing $\mathrm{KL}(q \,\Vert\, p)$ punishes $q$ heavily for putting mass where $p$ has almost none, but barely punishes it for missing regions where $p$ has mass. So VI is **mode-seeking**: it tends to lock onto one mode and to **underestimate posterior variance**. With a mean-field Gaussian fit to a correlated Gaussian posterior, the fitted means are exact, but each fitted variance is $1 / \Lambda_{jj}$ (one over the diagonal of the precision matrix), which is smaller than the true marginal variance $\Sigma_{jj}$. At correlation 0.9 it reports a variance of 0.19 when the truth is 1.

| | MCMC | Variational inference |
|---|---|---|
| Answer | Samples, exact in the limit | A fitted $q$, biased by its family |
| Speed | Slower; hard to parallelize one chain | Fast; uses stochastic gradients and minibatches |
| Uncertainty | Faithful if mixed | Usually too narrow |
| Convergence check | R-hat, ESS | ELBO stops improving (says nothing about bias) |
| Typical use | Careful analysis of moderate models | Huge data, deep models, inference inside training |

```python
# Mean-field VI on a correlated Gaussian target by coordinate ascent (CAVI).
rho_vi = 0.9
Sigma_vi = np.array([[1.0, rho_vi], [rho_vi, 1.0]])
mean_vi = np.array([1.0, -2.0])
Lam = np.linalg.inv(Sigma_vi)

m = np.zeros(2)                                     # q_j = N(m_j, 1 / Lam_jj)
for _ in range(200):
    for j in range(2):
        k = 1 - j
        m[j] = mean_vi[j] - Lam[j, k] / Lam[j, j] * (m[k] - mean_vi[k])
q_var = 1 / np.diag(Lam)

assert np.allclose(m, mean_vi)                      # the means are right
assert np.allclose(q_var, 1 - rho_vi**2)            # 0.19 ...
assert (q_var < np.diag(Sigma_vi)).all()            # ... far below the true variance of 1


def elbo_gauss(mq, vq):
    """ELBO for a diagonal Gaussian q against the Gaussian target, up to the target's log constant."""
    e_log_p = -0.5 * ((mq - mean_vi) @ Lam @ (mq - mean_vi) + np.sum(np.diag(Lam) * vq))
    entropy = 0.5 * np.sum(np.log(2 * np.pi * np.e * vq))
    return e_log_p + entropy


# The CAVI answer beats nearby alternatives, including the "honest" marginal variances.
best = elbo_gauss(m, q_var)
assert best > elbo_gauss(m, np.diag(Sigma_vi))
assert best > elbo_gauss(m + 0.1, q_var) and best > elbo_gauss(m, q_var * 1.2)
```

## Bayesian A/B testing

The [A/B testing section of Statistics](./statistics#a-b-testing) used a two-proportion z-test. The Bayesian version asks the question product teams usually mean: **how likely is it that B is better, and how much do we lose if we ship it and it is not?**

**Model.** Each variant's conversion rate gets a Beta prior, often Beta(1, 1), or a weakly informative prior centered on the historical rate. Conversions are binomial, so each posterior is Beta by the conjugate update. The two posteriors are independent.

**Worked example.** A converts 120 of 1,000 visitors; B converts 145 of 1,000 (the same data as the short example in [Probability distributions](./distributions#conjugate-priors), carried further here). With Beta(1, 1) priors:

$$
p_A \mid D \sim \operatorname{Beta}(121, 881), \qquad p_B \mid D \sim \operatorname{Beta}(146, 856) .
$$

The quantities to report come from sampling both posteriors (or integrating numerically):

- **Probability B is better**, $P(p_B > p_A \mid D) \approx 0.95$.
- **Expected lift**: the mean of $p_B - p_A$, about 2.5 percentage points, with a credible interval for it.
- **Expected loss** of each decision. If you ship B and A was actually better, you lose $p_A - p_B$; otherwise nothing. Its expectation, $\mathbb{E}[\max(p_A - p_B, 0)]$, is about 0.03 percentage points for B and about 2.5 points for A. A common decision rule: ship the variant whose expected loss is below a threshold you care about (say 0.1 points).

**Comparison with the frequentist test.** The z-test on the same data gives $z \approx 1.65$ and a two-sided p-value of about 0.10: "not significant". The Bayesian summary says 95% probability that B is better. They are not contradicting each other. With flat priors and this much data, $P(p_B > p_A)$ is approximately one minus the **one-sided** p-value (about 0.05 here). The difference is in the question and the decision rule: the p-value controls how often you would claim a difference when there is none, while the expected loss weighs how much is at stake. Being clear about which question you are answering matters more than which school you follow.

**Caveats.**

- **Peeking is not free.** A posterior is valid at any moment given the prior, so it is often said that Bayesian tests can be checked continuously. But a rule like "stop as soon as $P(B > A) > 0.95$", checked daily, will still declare a winner between two identical variants far more often than 5% of the time. If you care about error rates, simulate your stopping rule.
- **The prior matters with small samples.** An informative prior centered on the historical rate guards against early noise but should be stated and defended.
- **The model matters.** Revenue per user is heavy-tailed and not binomial; a Beta posterior on conversion rate says nothing about it.

```python
rng = np.random.default_rng(11)
conv_a, n_a, conv_b, n_b = 120, 1000, 145, 1000
draws_a = rng.beta(1 + conv_a, 1 + n_a - conv_a, 400_000)
draws_b = rng.beta(1 + conv_b, 1 + n_b - conv_b, 400_000)

prob_b_better = (draws_b > draws_a).mean()
loss_ship_b = np.maximum(draws_a - draws_b, 0).mean()
loss_ship_a = np.maximum(draws_b - draws_a, 0).mean()
assert abs(prob_b_better - 0.95) < 0.01
assert loss_ship_b < 0.001 < 0.02 < loss_ship_a

# Numerical integration agrees: P(B > A) = integral of f_B(x) * F_A(x) dx.
xg = np.linspace(1e-6, 1 - 1e-6, 200_001)
dx = xg[1] - xg[0]


def beta_pdf_grid(a, b):
    logd = (a - 1) * np.log(xg) + (b - 1) * np.log1p(-xg) + lgamma(a + b) - lgamma(a) - lgamma(b)
    return np.exp(logd)


f_a, f_b = beta_pdf_grid(121, 881), beta_pdf_grid(146, 856)
F_a = np.cumsum(f_a) * dx
assert abs(np.sum(f_b * F_a) * dx - prob_b_better) < 0.005

# The frequentist two-proportion z-test on the same data.
p_pool = (conv_a + conv_b) / (n_a + n_b)
z_stat = (conv_b / n_b - conv_a / n_a) / math.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
one_sided_p = 0.5 * math.erfc(z_stat / math.sqrt(2))
assert round(z_stat, 2) == 1.65 and round(2 * one_sided_p, 2) == 0.10
assert abs((1 - one_sided_p) - prob_b_better) < 0.01
```

## Where this shows up in ML

- **Thompson sampling for bandits.** To choose among options with unknown payoff rates (ads, recommendations, prompts), keep a Beta posterior per option, draw one sample from each posterior, and pick the option with the highest draw. Uncertain options sometimes draw high and get tried; clearly bad ones stop being picked. It balances exploration and exploitation with no tuning parameter, and it is a strong baseline in practice (see the code below). The same idea, with neural network posteriors approximated, drives exploration in some [reinforcement learning](../reinforcement-learning/policy-gradients) methods.
- **Bayesian optimization.** Hyperparameter search where each trial is a full training run. Fit a cheap probabilistic surrogate, usually a Gaussian process (Bayesian linear regression with a kernel), to the trials so far. Its posterior gives both a predicted score and an uncertainty for every untried configuration. An **acquisition function**, such as expected improvement, upper confidence bound or Thompson sampling, picks the next trial where the surrogate is promising or unsure. It needs far fewer trials than grid or random search when each trial is expensive.
- **Uncertainty in predictions.** A network trained by maximum likelihood is a point estimate and can be confidently wrong off its training distribution. Bayesian approaches estimate **epistemic** uncertainty (from not knowing the parameters, which more data would reduce) separately from **aleatoric** uncertainty (noise in the data itself): Bayesian neural networks trained with VI, Monte Carlo dropout, deep ensembles (several networks, read as rough posterior samples) and Laplace approximations around the trained weights. Uses include active learning, out-of-distribution detection, and safety-critical decisions.
- **Regularization and smoothing.** Weight decay is a Gaussian prior; Laplace smoothing in naive Bayes and n-gram models is a Beta or Dirichlet prior's pseudo-counts.
- **Generative models.** VAEs are amortized variational inference; diffusion models run a Markov chain forward to add noise and learn to run it backward; sampling from energy-based models uses Langevin dynamics, a gradient-driven MCMC closely related to HMC.
- **Sequence models.** An n-gram language model is a Markov chain over recent words, and a [hidden Markov model](../nlp/pre-transformer-nlp#hidden-markov-models) adds unobserved states. The Markov decision processes of reinforcement learning are Markov chains with actions.
- **Probabilistic programming.** Stan, PyMC and NumPyro let you write the model (priors and likelihood) and run NUTS or VI automatically, with the diagnostics above built in.

```python
def thompson_bernoulli(true_rates, rounds, rng):
    k = len(true_rates)
    wins, losses = np.ones(k), np.ones(k)            # Beta(1, 1) prior for every arm
    pulls = np.empty(rounds, dtype=int)
    for t in range(rounds):
        arm = int(np.argmax(rng.beta(wins, losses)))  # one posterior draw per arm
        reward = rng.random() < true_rates[arm]
        wins[arm] += reward
        losses[arm] += 1 - reward
        pulls[t] = arm
    return pulls


rates = np.array([0.3, 0.5, 0.6])
for seed in range(5):
    pulls_ts = thompson_bernoulli(rates, 2_000, np.random.default_rng(seed))
    regret_ts = np.sum(rates.max() - rates[pulls_ts])
    regret_random = 2_000 * (rates.max() - rates.mean())   # pick an arm uniformly at random
    assert (pulls_ts[-1_000:] == 2).mean() > 0.85          # settles on the best arm
    assert regret_ts < 0.25 * regret_random
```

Expected improvement is derived, with a runnable loop, in [Gaussian processes and Bayesian optimization](../ml/gaussian-processes#bayesian-optimization).

Thompson sampling is compared with epsilon-greedy and UCB, with regret analysis, in [Multi-armed bandits](../reinforcement-learning/bandits#thompson-sampling).

## Common traps

- **"The 95% confidence interval has a 95% chance of containing the parameter."** That is the meaning of a credible interval. A confidence interval's 95% is a property of the procedure over repeated samples.
- **Treating the prior as optional.** Every method embeds assumptions; maximum likelihood is roughly a flat prior, and a flat prior on one scale is informative on another. State the prior and check how much it matters.
- **Using MAP and calling it Bayesian.** MAP gives one point, no uncertainty, depends on the parameterization, and makes Laplace priors look sparse when the posterior is not. The value of the Bayesian approach is mostly in the spread.
- **Plugging in a point estimate for prediction.** Predicting with the single best $\theta$ ignores parameter uncertainty and is overconfident with little data. Use the posterior predictive.
- **Getting the gamma parameterization wrong.** Gamma distributions come in shape-rate and shape-scale forms. NumPy's `gamma(shape, scale)` takes scale, which is one over the rate.
- **Forgetting the row convention for Markov chains.** With rows summing to 1, distributions are row vectors and $\pi$ is a left eigenvector of $P$ (an eigenvector of $P^\top$). Calling `eig(P)` instead of `eig(P.T)` returns the all-ones vector.
- **Assuming a stationary distribution means convergence.** A periodic chain has a stationary distribution and never converges to it; a reducible chain can have many. Check irreducibility and aperiodicity.
- **Discarding rejected Metropolis steps.** When a proposal is rejected, the current state must be recorded again. Dropping it changes the stationary distribution.
- **Counting iterations instead of effective samples.** 100,000 highly autocorrelated draws can carry the information of 200 independent ones. Report ESS and Monte Carlo standard errors.
- **Trusting one chain, or trusting $\hat{R}$ as proof.** Run several dispersed chains. Diagnostics detect failure; they cannot certify success, and all chains can miss the same mode.
- **Taking VI's uncertainty at face value.** Mean-field VI usually underestimates posterior variance. Use it for speed, and validate against MCMC on a smaller version of the problem when the uncertainty matters.
- **Peeking at a Bayesian A/B test with a fixed threshold.** The posterior is valid at any time, but a "stop when $P(B > A) > 0.95$" rule checked repeatedly still picks false winners often.

## Explain it simply

Bayesian inference is how you would change your mind if you were perfectly honest about it. You start with a belief about something you cannot see directly, like how often a coin lands heads. You watch what happens. Each observation nudges your belief toward the values that explain it well. After enough observations, everyone ends up in the same place, whatever they believed at the start. Your answer is never a single number; it is a range of possibilities with weights, and the range tightens as evidence comes in.

**An analogy: a detective with a suspect board.** At the start of a case, the detective already has hunches: some suspects seem more likely than others (the prior). Each clue fits some suspects well and others badly (the likelihood). After every clue, the detective re-weights the board (the posterior). A detective who ignores the hunches entirely is the frequentist's maximum likelihood; one who only names the single top suspect is MAP; the Bayesian keeps the whole board and can say "70% it was the butler".

When the board is too big to reason about directly, you send out a wanderer instead. A **Markov chain** is a wanderer who decides each next step only from where they are standing now. **MCMC** gives the wanderer one simple rule: always step toward more plausible explanations, and sometimes step toward less plausible ones, with a chance equal to how much less plausible they are. Follow the wanderer long enough and the amount of time they spend at each spot is exactly how plausible that spot is. You learn the shape of the posterior by watching where the wanderer lingers.

## Practice questions

1. You start with a Beta(1, 1) prior on a click-through rate and observe 4 clicks in 5 impressions. Give the posterior, its mean, the MAP estimate, the MLE, and the probability that the next impression is clicked.
2. A colleague reports a 95% confidence interval for a conversion rate as $(0.11, 0.14)$ and says "so there is a 95% chance the rate is between 11% and 14%". What is wrong with that sentence, and what kind of interval would justify it?
3. A website's sign-ups per day have a Gamma(3, 2) prior on the rate (shape 3, rate 2). Over two days you see 4 and 6 sign-ups. What is the posterior, and what is its mean? How does the mean compare with the MLE?
4. A quantity has prior $\mathcal{N}(0, 4)$. You take one measurement $x = 3$ with known noise variance 1. Give the posterior mean and variance, and the predictive distribution of a second measurement.
5. Linear regression with noise standard deviation 2 and independent $\mathcal{N}(0, 0.5^2)$ priors on the weights. What ridge penalty $\lambda$ in $\lVert y - Xw \rVert^2 + \lambda \lVert w \rVert^2$ gives the MAP estimate? Is the posterior mean of a weight under a Laplace prior ever exactly zero?
6. A coin lands heads 10 times in 10 flips. Compute the Bayes factor for "$\theta$ uniform on (0, 1)" against "$\theta = 0.5$". Why is the Bayes factor for 5 heads in 10 below 1?
7. A two-state chain has transition matrix with rows $(0.5, 0.5)$ and $(0.2, 0.8)$. Find its stationary distribution. Does detailed balance hold?
8. Why does the chain with rows $(0, 1)$ and $(1, 0)$ not converge to its stationary distribution from state 1? What small change fixes it, and what is the stationary distribution of the fixed chain?
9. You bet 1 dollar on each flip of a fair coin, starting with 1 dollar and stopping at 0 or 3 dollars. What is the probability of reaching 3 dollars, and the expected number of flips?
10. In Metropolis-Hastings with an asymmetric proposal $q(y \mid x)$, write the acceptance probability. Why does the posterior's normalizing constant never need to be computed?
11. An MCMC run of 10,000 iterations has autocorrelations $\rho_k = 0.8^k$. What is its effective sample size, and what does that mean for the Monte Carlo standard error of the posterior mean?
12. Variational inference with a mean-field Gaussian reports a posterior standard deviation of 0.1 for a parameter, while a long NUTS run reports 0.3. Which do you believe, and why does this happen?

::: details Answers
1. Posterior Beta(1 + 4, 1 + 1) = Beta(5, 2). Mean $5/7 \approx 0.714$. MAP is the mode, $(5 - 1)/(5 + 2 - 2) = 0.8$, which equals the MLE $4/5 = 0.8$ because the prior is flat. The predictive probability of a click is the posterior mean, $5/7$ (Laplace's rule: $(4 + 1)/(5 + 2)$).
2. A confidence interval's 95% describes the procedure: intervals built this way cover the true rate in 95% of repeated experiments. A specific computed interval either contains it or not. The sentence is the definition of a 95% credible interval, which requires a prior and a posterior. With lots of data and a weak prior, the two intervals are usually close numerically, but the meaning differs.
3. Gamma(3 + 10, 2 + 2) = Gamma(13, 4), mean $13/4 = 3.25$ sign-ups per day. The MLE is $10/2 = 5$. The prior (mean 1.5, worth 2 days) pulls the estimate down; with only 2 days of data, the prior still carries half the weight on the rate scale.
4. Prior precision $1/4$, data precision 1, posterior precision $1.25$, so the variance is $0.8$ and the mean is $0.8 \times (0/4 + 3/1) = 2.4$. The next measurement is predicted as $\mathcal{N}(2.4, 1 + 0.8) = \mathcal{N}(2.4, 1.8)$.
5. $\lambda = \sigma^2 / \tau^2 = 4 / 0.25 = 16$. No: under a Laplace prior the posterior puts zero probability on exactly zero (it is a continuous distribution), so the posterior mean is not exactly zero. Only the MAP (the lasso solution) lands exactly on zero.
6. Under the uniform model, $p(D) = 1/11$ for the count; under the fair model, $p(D) = 1/1024$. Bayes factor $1024/11 \approx 93$. For 5 heads in 10, the uniform model must spread its probability over all 11 possible counts, while the fair model concentrates near 5, so the fair model predicted the observed count better: Bayes factor about $0.37$ for the uniform model. That is the automatic Occam's razor.
7. Balance: $\pi_1 \cdot 0.5 = \pi_2 \cdot 0.2$, so $\pi_2 = 2.5 \pi_1$ and $\pi = (2/7, 5/7)$. Yes: every two-state chain that has a stationary distribution satisfies detailed balance, since the only flows are between the two states and stationarity forces them to match.
8. It is periodic with period 2: from state 1 its distribution alternates between $(1, 0)$ and $(0, 1)$. Adding self-loops fixes it, for example the lazy chain $\frac{1}{2}(I + P)$ with rows $(0.5, 0.5)$ and $(0.5, 0.5)$. Its stationary distribution is still $(0.5, 0.5)$, and now it converges (here in a single step).
9. Probability $i/N = 1/3$. Expected flips $i(N - i) = 1 \times 2 = 2$. Check: from 1 dollar, half the time you go broke in one flip; otherwise you hold 2 dollars after one flip, which by symmetry also takes an expected 2 more flips. So $t_1 = 1 + 0.5\, t_2$ and $t_2 = 1 + 0.5\, t_1$, giving $t_1 = t_2 = 2$.
10. $\alpha(x, y) = \min\!\left(1, \dfrac{\tilde{\pi}(y)\, q(x \mid y)}{\tilde{\pi}(x)\, q(y \mid x)}\right)$. The target appears only as a ratio $\pi(y)/\pi(x)$, and the normalizing constant cancels in that ratio. This is why MCMC works with unnormalized posteriors: likelihood times prior is enough.
11. $1 + 2\sum_{k \ge 1} 0.8^k = 1 + 2 \times 4 = 9$, so ESS $= 10{,}000 / 9 \approx 1111$. The Monte Carlo standard error is $\sigma / \sqrt{1111}$, three times larger than 10,000 independent draws would give.
12. Believe the NUTS answer, provided its diagnostics ($\hat{R}$, ESS, no divergences) are clean. Mean-field VI minimizes $\mathrm{KL}(q \,\Vert\, p)$, which is mode-seeking and ignores correlations between parameters, so it typically underestimates posterior variance.
:::

```python
def test_practice_answers():
    # 1. Beta(5, 2) summaries.
    assert Fraction(5, 7) == Fraction(4 + 1, 5 + 2)
    assert Fraction(5 - 1, 5 + 2 - 2) == Fraction(4, 5)
    # 3. Gamma-Poisson.
    assert (3 + 4 + 6, 2 + 2) == (13, 4) and 13 / 4 == 3.25
    # 4. Normal-normal and the predictive.
    mean4, var4 = normal_update(0, 4, 1, [3])
    assert math.isclose(mean4, 2.4) and math.isclose(var4, 0.8)
    # 5. Ridge strength.
    assert 2.0**2 / 0.5**2 == 16
    # 6. Bayes factors.
    assert round(math.exp(log_evidence_uniform(10, 10) - log_evidence_fair(10, 10)), 1) == 93.1
    assert round(math.exp(log_evidence_uniform(5, 10) - log_evidence_fair(5, 10)), 2) == 0.37
    # 7. Stationary distribution and detailed balance.
    P7 = np.array([[0.5, 0.5], [0.2, 0.8]])
    pi7 = stationary_solve(P7)
    assert np.allclose(pi7, [2 / 7, 5 / 7])
    assert math.isclose(pi7[0] * P7[0, 1], pi7[1] * P7[1, 0])
    # 8. The lazy flip chain converges.
    assert np.allclose(np.array([1.0, 0.0]) @ (0.5 * (np.eye(2) + flip)), [0.5, 0.5])
    # 9. Gambler's ruin, from 1 dollar with target 3.
    Q9 = np.array([[0.0, 0.5], [0.5, 0.0]])
    R9 = np.array([[0.5, 0.0], [0.0, 0.5]])
    N9 = np.linalg.inv(np.eye(2) - Q9)
    assert np.allclose(N9 @ np.ones(2), [2, 2]) and np.isclose((N9 @ R9)[0, 1], 1 / 3)
    # 11. ESS with rho_k = 0.8^k.
    tau_int = 1 + 2 * sum(0.8**k for k in range(1, 500))
    assert round(tau_int, 6) == 9 and round(10_000 / tau_int) == 1111
```

## Further reading

- Peter Doyle's edition of [Grinstead and Snell, *Introduction to Probability*](https://math.dartmouth.edu/~prob/prob/prob.pdf) (GNU Free Documentation License): Chapter 11 covers Markov chains, absorbing chains, the fundamental matrix and ergodic chains with many worked examples.
- [MIT OpenCourseWare 18.05, Introduction to Probability and Statistics](https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/) (Orloff and Bloom, CC BY-NC-SA): readings on Bayesian updating with discrete and continuous priors, conjugate priors and probabilistic prediction.
- Allen B. Downey, [*Think Bayes*, 2nd edition](https://allendowney.github.io/ThinkBayes2/) (CC BY-NC-SA 4.0): Bayesian statistics taught through Python code, including grid methods and Bayesian A/B testing.
- Alicia A. Johnson, Miles Q. Ott and Mine Dogucu, [*Bayes Rules! An Introduction to Applied Bayesian Modeling*](https://www.bayesrulesbook.com/) (free online edition): beta-binomial and gamma-Poisson models, posterior simulation with MCMC, and diagnostics, written for a first course.
- Gelman, Carlin, Stern, Dunson, Vehtari and Rubin, [*Bayesian Data Analysis*, 3rd edition](https://sites.stat.columbia.edu/gelman/book/) (PDF free for non-commercial use from the book's page): the standard graduate reference, including the derivations of Metropolis-Hastings, Gibbs, HMC and convergence diagnostics.
- Michael Betancourt, [A Conceptual Introduction to Hamiltonian Monte Carlo](https://arxiv.org/abs/1701.02434) (arXiv, 2017): why HMC works, built from geometric intuition.
- Vehtari, Gelman, Simpson, Carpenter and Bürkner, [Rank-normalization, folding, and localization: An improved R-hat for assessing convergence of MCMC](https://arxiv.org/abs/1903.08008) (arXiv): the modern R-hat and ESS used by Stan and ArviZ.
- Blei, Kucukelbir and McAuliffe, [Variational Inference: A Review for Statisticians](https://arxiv.org/abs/1601.00670) (arXiv, 2016): the ELBO, mean-field coordinate ascent and stochastic VI.
- Russo, Van Roy, Kazerouni, Osband and Wen, [A Tutorial on Thompson Sampling](https://arxiv.org/abs/1707.02038) (arXiv, 2017).
- Peter I. Frazier, [A Tutorial on Bayesian Optimization](https://arxiv.org/abs/1807.02811) (arXiv, 2018): Gaussian process surrogates and acquisition functions such as expected improvement.
- Page, Brin, Motwani and Winograd, [The PageRank Citation Ranking: Bringing Order to the Web](http://ilpubs.stanford.edu:8090/422/) (Stanford InfoLab technical report, 1999).
