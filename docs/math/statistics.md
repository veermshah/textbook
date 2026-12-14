---
title: "Statistics"
description: "Estimators, bias and variance, maximum likelihood, confidence intervals, hypothesis tests, p-values, A/B testing and the bootstrap, built from the CLT."
---

# Statistics

**Statistics** works backward from data to the process that produced it: estimating unknown quantities, saying how uncertain those estimates are, and testing claims. This chapter covers estimators, maximum likelihood, confidence intervals, hypothesis tests, A/B testing and the bootstrap.

## Where this fits

[Probability](./probability) starts with a known model and asks what data it will produce: "this coin is fair, how likely are 61 heads in 100 flips?" Statistics runs the other way. You have the data and want to learn about the process behind it: "I saw 61 heads in 100 flips, is this coin fair?" Every time you report a model's accuracy from a test set, compare two models, or decide whether a product change helped, you are doing statistics, whether or not you call it that.

Three questions organize the whole subject:

1. **Estimation.** What is my best guess for an unknown quantity?
2. **Uncertainty.** How far off might that guess be? (Confidence intervals.)
3. **Decisions.** Is an effect I see real, or could chance alone explain it? (Hypothesis tests, A/B testing.)

The answers to all three rest on two results from the previous chapter: the law of large numbers and the central limit theorem. If those feel shaky, review them first.

In interviews, statistics shows up as A/B testing questions for data science and ML roles ("how would you decide whether this change worked?", "what is a p-value?") and as the reasoning behind evaluation: how big a test set you need and whether a 0.5% improvement means anything.

**Course map.** This chapter covers the statistics half of CS 3341 (Probability and Statistics in Computer Science and Software Engineering) and the inference core of CS 6313 (Statistical Methods for Data Science): estimation, confidence intervals, hypothesis tests and the bootstrap. Regression, ANOVA and R are in [the CS 6313 chapter](../coursework/cs-6313-statistical-methods).

## The setup: populations, samples and the i.i.d. model

A **population** is the full set of things you care about (all users, all possible inputs). A **parameter** is a fixed but unknown number describing it, such as the true mean $\mu$ or the true conversion rate $p$. You cannot see the population. You see a **sample** $X_1, \ldots, X_n$, and you compute a **statistic** from it, such as the sample mean.

The standard modeling assumption is that the observations are **i.i.d.**: independent and identically distributed. Each $X_i$ is a random variable drawn from the same distribution, and one draw tells you nothing about another. The recipe for statistical modeling is then:

1. Choose a model for one observation (Bernoulli for a click, normal for a measurement error, and so on).
2. Connect the unknown parameter to something you can compute from data. This function of the data is an **estimator**.
3. Quantify how far the estimator is likely to be from the truth.

The i.i.d. assumption is where real analyses most often go wrong. Two visits by the same user are not independent. Data collected on Monday may not have the same distribution as data from Saturday.

### Describing a sample

| Statistic | Formula | What it tells you |
|---|---|---|
| Sample mean | $\bar{x} = \dfrac{1}{n} \sum_{i=1}^{n} x_i$ | the center; sensitive to outliers |
| Median | the middle value when sorted | the center; robust to outliers |
| Sample variance | $s^2 = \dfrac{1}{n-1} \sum_{i=1}^{n} (x_i - \bar{x})^2$ | the spread, in squared units |
| Sample standard deviation | $s = \sqrt{s^2}$ | the spread, in the data's units |
| Quantile (percentile) | the value below which a given fraction of the data falls | tails; p95 and p99 latency |

For skewed data such as incomes or latencies, the mean and median can be far apart, and the median or a high percentile is usually the more honest summary.

## Estimators and their quality

An estimator is written with a hat: $\hat{\theta}$ estimates $\theta$. The key idea of the chapter is that **an estimator is itself a random variable**. A different sample would have given a different value. The distribution of an estimator across hypothetical repeated samples is its **sampling distribution**, and the standard deviation of that distribution is the **standard error** (SE).

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 560 150" width="560" role="img" aria-label="A population with unknown parameter produces many possible samples; each sample gives a different estimate; the spread of those estimates is the standard error">
  <defs><marker id="st-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.4">
    <ellipse cx="80" cy="75" rx="70" ry="50"/>
    <rect x="220" y="14" width="110" height="30" rx="4"/>
    <rect x="220" y="60" width="110" height="30" rx="4"/>
    <rect x="220" y="106" width="110" height="30" rx="4"/>
    <path d="M150 60 L216 32" marker-end="url(#st-arr)"/>
    <path d="M152 75 L216 75" marker-end="url(#st-arr)"/>
    <path d="M150 90 L216 118" marker-end="url(#st-arr)"/>
    <path d="M330 29 L396 29" marker-end="url(#st-arr)"/>
    <path d="M330 75 L396 75" marker-end="url(#st-arr)"/>
    <path d="M330 121 L396 121" marker-end="url(#st-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="80" y="70">population</text>
    <text x="80" y="88">true mean μ</text>
    <text x="275" y="34">sample 1</text>
    <text x="275" y="80">sample 2</text>
    <text x="275" y="126">sample 3</text>
    <text x="470" y="34" text-anchor="middle">estimate 10.3</text>
    <text x="470" y="80" text-anchor="middle">estimate 9.6</text>
    <text x="470" y="126" text-anchor="middle">estimate 10.1</text>
  </g>
</svg>
</div>
<figcaption>You only ever get one sample, but the estimate it gives is one draw from a distribution of possible estimates. The spread of that distribution is the standard error.</figcaption>
</figure>

For the sample mean, the previous chapter already derived the answer:

$$
E[\bar{X}] = \mu, \qquad \operatorname{SE}(\bar{X}) = \frac{\sigma}{\sqrt{n}}.
$$

Do not confuse the two spreads. The **standard deviation** $\sigma$ describes how much individual data points vary, and it does not shrink as you collect more data. The **standard error** $\sigma / \sqrt{n}$ describes how much your estimate varies, and it shrinks with more data.

### Bias, variance and mean squared error

Two things can be wrong with an estimator:

- **Bias**: it is off on average. $\operatorname{Bias}(\hat{\theta}) = E[\hat{\theta}] - \theta$. An estimator with zero bias is **unbiased**.
- **Variance**: it jumps around from sample to sample.

The **mean squared error** combines both, and it splits cleanly:

$$
\operatorname{MSE}(\hat{\theta}) = E\big[(\hat{\theta} - \theta)^2\big] = \operatorname{Var}(\hat{\theta}) + \operatorname{Bias}(\hat{\theta})^2
$$

**Why.** Let $m = E[\hat{\theta}]$ and write $\hat{\theta} - \theta = (\hat{\theta} - m) + (m - \theta)$. Square it and take expectations:

$$
\begin{aligned}
E\big[(\hat{\theta} - \theta)^2\big]
  &= E\big[(\hat{\theta} - m)^2\big] + 2 (m - \theta) \, E[\hat{\theta} - m] + (m - \theta)^2 \\
  &= \operatorname{Var}(\hat{\theta}) + 0 + \operatorname{Bias}^2
\end{aligned}
$$

The cross term vanishes because $E[\hat{\theta} - m] = 0$. A dartboard picture helps: bias is how far the center of your cluster of darts is from the bullseye, and variance is how spread out the cluster is. This is the same bias-variance tradeoff that governs model complexity in [supervised learning](../ml/supervised-learning): a slightly biased estimator with much lower variance can have lower total error.

An estimator is **consistent** if it converges to the true value as $n \to \infty$. The sample mean is consistent by the law of large numbers.

### Why the sample variance divides by $n - 1$

The natural estimator of variance would divide by $n$. It is biased: it comes out too small on average. The reason is that deviations are measured from $\bar{x}$, not from the true mean $\mu$, and $\bar{x}$ is by construction the point closest to the data, so the squared deviations from it are smaller than those from $\mu$.

The size of the shortfall can be computed exactly. A little algebra gives the identity

$$
\sum_{i=1}^{n} (X_i - \bar{X})^2 = \sum_{i=1}^{n} (X_i - \mu)^2 - n (\bar{X} - \mu)^2.
$$

Take expectations. Each term of the first sum has expectation $\sigma^2$, and $E[(\bar{X} - \mu)^2] = \operatorname{Var}(\bar{X}) = \sigma^2 / n$:

$$
E\left[\sum_{i=1}^{n} (X_i - \bar{X})^2\right] = n \sigma^2 - n \cdot \frac{\sigma^2}{n} = (n - 1) \, \sigma^2
$$

So dividing by $n - 1$ instead of $n$ makes the expectation exactly $\sigma^2$. This is called **Bessel's correction**. Another way to say it: the $n$ deviations from $\bar{x}$ always sum to zero, so only $n - 1$ of them are free to vary. The data have $n - 1$ **degrees of freedom** left after estimating the mean.

```python
import random
import statistics

rng = random.Random(0)
n, trials = 5, 40_000
divide_by_n, divide_by_n_minus_1 = [], []
for _ in range(trials):
    xs = [rng.gauss(0, 2) for _ in range(n)]           # true variance = 4
    divide_by_n.append(statistics.pvariance(xs))        # divides by n
    divide_by_n_minus_1.append(statistics.variance(xs)) # divides by n - 1

assert abs(statistics.fmean(divide_by_n) - 4 * (n - 1) / n) < 0.06     # about 3.2: biased low
assert abs(statistics.fmean(divide_by_n_minus_1) - 4) < 0.08           # about 4: unbiased
```

NumPy note: `np.var(x)` and `np.std(x)` divide by $n$ by default. Pass `ddof=1` to get the sample versions. (pandas defaults to `ddof=1`.) This mismatch is a classic source of small discrepancies.

## Maximum likelihood estimation

The sample mean is an obvious estimator of the mean. For a general model you need a recipe, and the standard one is **maximum likelihood**: choose the parameter value under which the observed data would have been most probable.

For i.i.d. data and a model with parameter $\theta$, the **likelihood** is the probability (or density) of the data viewed as a function of $\theta$:

$$
L(\theta) = \prod_{i=1}^{n} p(x_i; \theta)
\qquad\qquad
\ell(\theta) = \log L(\theta) = \sum_{i=1}^{n} \log p(x_i; \theta)
$$

Products of many small numbers underflow and are awkward to differentiate, so in practice you maximize the **log-likelihood** $\ell$. The logarithm is increasing, so it has the same maximizer.

### Worked example: a coin

You observe $k$ heads in $n$ flips of a coin with unknown heads probability $p$. The log-likelihood is

$$
\ell(p) = k \log p + (n - k) \log(1 - p).
$$

Set the derivative to zero:

$$
\ell'(p) = \frac{k}{p} - \frac{n - k}{1 - p} = 0
\;\;\Longrightarrow\;\; k (1 - p) = (n - k) \, p
\;\;\Longrightarrow\;\; \hat{p} = \frac{k}{n}
$$

The maximum likelihood estimate is the observed fraction of heads. That is reassuring: the general recipe reproduces the common-sense answer.

### Worked example: a normal mean, and where squared error comes from

For data modeled as Normal($\mu$, $\sigma^2$) with $\sigma$ known, the log-likelihood is

$$
\ell(\mu) = -\frac{1}{2\sigma^2} \sum_{i=1}^{n} (x_i - \mu)^2 + \text{constant}.
$$

Maximizing it is the same as **minimizing the sum of squared errors**, and the minimizer is $\hat{\mu} = \bar{x}$. This is the reason squared error is the default regression loss: least squares is maximum likelihood under Gaussian noise. In the same way, the cross-entropy loss for classification is the negative log-likelihood of a Bernoulli or categorical model (see [Information theory basics](./information-theory)).

The MLE of the normal variance turns out to be the divide-by-$n$ version, which the previous section showed is biased. MLEs are not always unbiased, but under mild conditions they are consistent and, for large $n$, approximately normal with the smallest possible variance.

```python
import math


def coin_log_likelihood(p, k=7, n=10):
    return k * math.log(p) + (n - k) * math.log(1 - p)


grid = [i / 1000 for i in range(1, 1000)]
assert max(grid, key=coin_log_likelihood) == 0.7           # k / n

data = [2.1, 3.4, 1.9, 4.0, 2.6]


def squared_error(mu):
    return sum((x - mu) ** 2 for x in data)


mu_grid = [i / 1000 for i in range(0, 6000)]
assert abs(min(mu_grid, key=squared_error) - statistics.fmean(data)) < 1e-9   # the mean, 2.8
```

### MAP estimation in one paragraph

Maximum likelihood uses only the data. If you also have a prior belief $p(\theta)$, Bayes' theorem gives the posterior $p(\theta \mid \text{data}) \propto L(\theta) \, p(\theta)$, and maximizing it is **maximum a posteriori** (MAP) estimation: maximize $\ell(\theta) + \log p(\theta)$. The prior acts as a penalty term. A Gaussian prior centered at zero on the weights gives L2 regularization (weight decay), and a Laplace prior gives L1.

For the full Bayesian treatment (posteriors, credible intervals, conjugate priors and MCMC), see [Bayesian inference, Markov chains and MCMC](./bayesian-inference).

## Confidence intervals

A point estimate with no error bar is half an answer. "Accuracy is 90%" means something very different on 50 test examples than on 50,000.

### Building one from the CLT

The central limit theorem says that for large $n$ the standardized sample mean is approximately standard normal, and a standard normal lands between $-1.96$ and $1.96$ with probability 0.95:

$$
P\left(-1.96 \;\le\; \frac{\bar{X} - \mu}{\sigma / \sqrt{n}} \;\le\; 1.96\right) \approx 0.95
$$

Now rearrange the inequalities inside to isolate the unknown $\mu$. Multiply through by $\sigma / \sqrt{n}$, subtract $\bar{X}$, and multiply by $-1$ (which flips the inequalities):

$$
P\left(\bar{X} - 1.96 \, \frac{\sigma}{\sqrt{n}} \;\le\; \mu \;\le\; \bar{X} + 1.96 \, \frac{\sigma}{\sqrt{n}}\right) \approx 0.95
$$

That is the 95% confidence interval. The center comes from the law of large numbers (the estimate), and the width comes from the central limit theorem (the standard error).

One obstacle: the formula needs $\sigma$, which you do not know. For large samples you simply plug in the sample standard deviation $s$. This is legitimate because $s$ converges to $\sigma$, and replacing a quantity by something that converges to it does not change the limiting distribution (a result known as Slutsky's theorem). The general pattern is

$$
\text{estimate} \;\pm\; z^{*} \times \text{standard error},
\qquad\text{for the mean:}\quad \bar{x} \pm z^{*} \, \frac{s}{\sqrt{n}}
$$

| Confidence level | $z^{*}$ |
|---|---|
| 90% | 1.645 |
| 95% | 1.960 |
| 99% | 2.576 |

**Worked example.** You time 100 requests: mean 250 ms, standard deviation 40 ms. The standard error is $40 / \sqrt{100} = 4$ ms, so a 95% interval for the true mean latency is $250 \pm 1.96 \times 4$, which is $(242.2, 257.8)$ ms.

More confidence means a wider interval. More data means a narrower one, but only as $1 / \sqrt{n}$: to halve the width you need four times the data.

### Intervals for a proportion

A proportion is the mean of 0/1 data, so the same recipe applies with $\sigma = \sqrt{p(1-p)}$. Plugging in the estimate $\hat{p}$ gives

$$
\hat{p} \;\pm\; z^{*} \sqrt{\frac{\hat{p} (1 - \hat{p})}{n}}.
$$

**Worked example.** In a poll of 1000 people, 540 prefer option A. $\hat{p} = 0.54$, the standard error is $\sqrt{0.54 \times 0.46 / 1000} \approx 0.0158$, and the 95% interval is $0.54 \pm 0.031$, or $(0.509, 0.571)$.

There is also a way to avoid plugging in anything. The product $p(1-p)$ is largest at $p = \frac12$, where it equals $\frac14$, so $\sigma \le \frac12$ always and the margin of error is at most

$$
z^{*} \cdot \frac{1}{2\sqrt{n}} \approx \frac{1}{\sqrt{n}} \quad \text{at 95\%}.
$$

This conservative bound is the source of the rule of thumb that a poll of 1000 has a margin of about $\pm 3\%$, and it tells you the sample size for a target margin $m$ before you collect any data: $n \approx 1 / m^2$.

The plug-in formula (the "Wald" interval) is unreliable when $n$ is small or $\hat{p}$ is near 0 or 1. With 0 successes in 20 trials it gives the absurd interval $0 \pm 0$. The Wilson interval is the usual fix.

### Small samples: the t distribution

Plugging in $s$ for $\sigma$ adds extra uncertainty that matters when $n$ is small. If the data are roughly normal, the standardized mean $\frac{\bar{X} - \mu}{s / \sqrt{n}}$ follows a **t distribution** with $n - 1$ degrees of freedom: bell-shaped like the normal but with heavier tails. The interval becomes $\bar{x} \pm t^{*} \, s / \sqrt{n}$, where $t^{*}$ is larger than $z^{*}$: 2.262 for $n = 10$, 2.045 for $n = 30$, approaching 1.96 as $n$ grows. Above a few dozen observations the difference is negligible.

Where the t distribution comes from (a standard normal divided by the square root of an independent chi-square over its degrees of freedom) is derived in [Probability distributions](./distributions#student-s-t).

### What "95% confident" means

This is the most misunderstood sentence in statistics, so it is worth being careful.

The parameter $\mu$ is a fixed number. The **interval** is random, because it is computed from a random sample. "95% confidence" is a statement about the procedure: if you repeated the whole experiment many times, about 95% of the intervals you built would contain $\mu$.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 520 225" width="520" role="img" aria-label="Twenty confidence intervals from twenty simulated samples drawn as horizontal bars around a vertical line at the true mean. Nineteen cross the line and one, drawn thicker, misses it.">
  <g fill="none" stroke="currentColor">
    <path d="M260 12 L260 204" stroke-width="1" stroke-dasharray="5 4"/>
    <path d="M194 24 L333 24" stroke-width="1.4"/><circle cx="263" cy="24" r="2.2" fill="currentColor"/>
    <path d="M217 33 L353 33" stroke-width="1.4"/><circle cx="285" cy="33" r="2.2" fill="currentColor"/>
    <path d="M203 42 L322 42" stroke-width="1.4"/><circle cx="262" cy="42" r="2.2" fill="currentColor"/>
    <path d="M125 51 L240 51" stroke-width="3.2"/><circle cx="182" cy="51" r="2.2" fill="currentColor"/>
    <path d="M212 60 L334 60" stroke-width="1.4"/><circle cx="273" cy="60" r="2.2" fill="currentColor"/>
    <path d="M202 69 L331 69" stroke-width="1.4"/><circle cx="267" cy="69" r="2.2" fill="currentColor"/>
    <path d="M164 78 L299 78" stroke-width="1.4"/><circle cx="231" cy="78" r="2.2" fill="currentColor"/>
    <path d="M240 87 L365 87" stroke-width="1.4"/><circle cx="302" cy="87" r="2.2" fill="currentColor"/>
    <path d="M199 96 L375 96" stroke-width="1.4"/><circle cx="287" cy="96" r="2.2" fill="currentColor"/>
    <path d="M199 105 L323 105" stroke-width="1.4"/><circle cx="261" cy="105" r="2.2" fill="currentColor"/>
    <path d="M204 114 L356 114" stroke-width="1.4"/><circle cx="280" cy="114" r="2.2" fill="currentColor"/>
    <path d="M209 123 L357 123" stroke-width="1.4"/><circle cx="283" cy="123" r="2.2" fill="currentColor"/>
    <path d="M231 132 L343 132" stroke-width="1.4"/><circle cx="287" cy="132" r="2.2" fill="currentColor"/>
    <path d="M190 141 L343 141" stroke-width="1.4"/><circle cx="267" cy="141" r="2.2" fill="currentColor"/>
    <path d="M241 150 L406 150" stroke-width="1.4"/><circle cx="323" cy="150" r="2.2" fill="currentColor"/>
    <path d="M244 159 L375 159" stroke-width="1.4"/><circle cx="310" cy="159" r="2.2" fill="currentColor"/>
    <path d="M192 168 L347 168" stroke-width="1.4"/><circle cx="270" cy="168" r="2.2" fill="currentColor"/>
    <path d="M204 177 L367 177" stroke-width="1.4"/><circle cx="286" cy="177" r="2.2" fill="currentColor"/>
    <path d="M173 186 L282 186" stroke-width="1.4"/><circle cx="227" cy="186" r="2.2" fill="currentColor"/>
    <path d="M174 195 L317 195" stroke-width="1.4"/><circle cx="246" cy="195" r="2.2" fill="currentColor"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="260" y="220" text-anchor="middle">true mean μ (fixed)</text>
    <text x="116" y="55" text-anchor="end">misses μ</text>
    <text x="420" y="110" text-anchor="start">each bar: one</text>
    <text x="420" y="126" text-anchor="start">sample's interval</text>
  </g>
</svg>
</div>
<figcaption>Twenty 95% confidence intervals from twenty simulated samples of size 25. The true mean never moves. The intervals do, and in this run one of the twenty (thick bar) fails to cover it, which is what 95% coverage looks like.</figcaption>
</figure>

After you have computed one specific interval such as (242.2, 257.8), the true mean is either in it or not. In the standard (frequentist) framework there is no probability left to assign, so "there is a 95% chance $\mu$ is in this interval" is, strictly, the wrong reading. People say it anyway as shorthand. The statement that does assign probability to the parameter is a Bayesian **credible interval**, which needs a prior. For interviews, the safe wording is: "the method produces intervals that cover the true value 95% of the time."

```python
from statistics import NormalDist

Z = NormalDist()
z95 = Z.inv_cdf(0.975)
assert round(z95, 3) == 1.960
assert round(Z.inv_cdf(0.95), 3) == 1.645 and round(Z.inv_cdf(0.995), 3) == 2.576

# Latency example.
low, high = 250 - z95 * 40 / math.sqrt(100), 250 + z95 * 40 / math.sqrt(100)
assert (round(low, 1), round(high, 1)) == (242.2, 257.8)

# Poll example and the conservative bound.
p_hat, n_poll = 0.54, 1000
margin = z95 * math.sqrt(p_hat * (1 - p_hat) / n_poll)
assert round(margin, 3) == 0.031
assert round(z95 / (2 * math.sqrt(n_poll)), 3) == 0.031      # worst case is barely wider here

# Coverage: build many intervals from skewed (exponential) data with true mean 1.
rng = random.Random(1)
n_obs, experiments, covered = 100, 4000, 0
for _ in range(experiments):
    xs = [rng.expovariate(1.0) for _ in range(n_obs)]
    half = z95 * statistics.stdev(xs) / math.sqrt(n_obs)
    covered += abs(statistics.fmean(xs) - 1.0) <= half
assert 0.92 < covered / experiments < 0.97                    # close to the promised 95%
```

The coverage simulation uses exponential data, which is far from bell-shaped. The interval still works because it relies on the distribution of the **mean**, which the CLT makes approximately normal.

## Hypothesis testing

A confidence interval answers "what values are plausible?". A hypothesis test answers a yes/no question: "is this effect real, or could it be noise?"

### The logic

A hypothesis test is a proof by contradiction with probability in place of certainty.

1. State the **null hypothesis** $H_0$: the boring explanation, usually "no effect" or "no difference". The **alternative** $H_1$ is what you suspect instead.
2. Assume $H_0$ is true and work out what data it would typically produce.
3. Measure how surprising your actual data are under that assumption. That measure is the **p-value**.
4. If the data would be very surprising under $H_0$ (p-value below a threshold $\alpha$ chosen in advance, typically 0.05), **reject** $H_0$. Otherwise, **fail to reject** it.

A courtroom is the standard picture: the defendant ($H_0$) is presumed innocent, and you convict only if the evidence would be very unlikely for an innocent person. "Not guilty" is not the same as "proven innocent": failing to reject $H_0$ does not show that $H_0$ is true. You may simply not have had enough data.

### The p-value

> The **p-value** is the probability, assuming the null hypothesis is true, of seeing a result at least as extreme as the one observed.

**Worked example: is this coin fair?** You flip a coin 100 times and see 61 heads. $H_0$: $p = 0.5$. $H_1$: $p \ne 0.5$.

Under $H_0$, the number of heads has mean $100 \times 0.5 = 50$ and standard deviation $\sqrt{100 \times 0.5 \times 0.5} = 5$, and by the CLT it is approximately normal. The **test statistic** is the z-score of the observation:

$$
z = \frac{\text{observed} - \text{expected under } H_0}{\text{standard error under } H_0} = \frac{61 - 50}{5} = 2.2
$$

"At least as extreme" in a **two-sided** test means 2.2 or more standard deviations away in either direction:

$$
p\text{-value} = P(\lvert Z \rvert \ge 2.2) = 2 \times (1 - \Phi(2.2)) \approx 0.028
$$

where $\Phi$ is the standard normal CDF. If the coin were fair, a result this lopsided would happen in fewer than 3 of 100 experiments. Since $0.028 < 0.05$, you reject $H_0$ at the 5% level.

Use a **one-sided** test only if you decided before seeing the data that one direction is the only one of interest. Choosing the side after looking doubles your false positive rate.

### Two kinds of error

| | $H_0$ is actually true | $H_0$ is actually false |
|---|---|---|
| **Reject $H_0$** | Type I error (false positive), probability $\alpha$ | correct, probability $1 - \beta$ (the **power**) |
| **Fail to reject $H_0$** | correct | Type II error (false negative), probability $\beta$ |

- $\alpha$, the **significance level**, is the false positive rate you agree to tolerate. You choose it.
- **Power** is the probability of detecting an effect that really exists. It grows with the sample size, with the size of the true effect, and with $\alpha$, and it shrinks with noisier data.

There is a tradeoff: demanding stronger evidence (smaller $\alpha$) means missing more real effects, unless you collect more data. This mirrors the precision-recall tradeoff in classification.

### Tests and intervals are the same calculation

A two-sided test at level $\alpha$ rejects $H_0 : \mu = \mu_0$ exactly when $\mu_0$ falls outside the $(1 - \alpha)$ confidence interval. The interval is the set of null values that the data would not reject. Reporting the interval is usually more informative than the p-value alone, because it shows the size of the effect and not just whether it is distinguishable from zero.

### Which test?

All the common tests share one template: $\dfrac{\text{estimate} - \text{null value}}{\text{standard error}}$, compared against a reference distribution.

| Situation | Test | Statistic |
|---|---|---|
| Mean, large $n$ (or known $\sigma$) | one-sample z-test | $\dfrac{\bar{x} - \mu_0}{s / \sqrt{n}}$ |
| Mean, small $n$, roughly normal data | one-sample t-test, $n - 1$ df | same formula, t reference |
| Proportion | one-proportion z-test | $\dfrac{\hat{p} - p_0}{\sqrt{p_0 (1 - p_0) / n}}$ |
| Two independent means | two-sample (Welch) t-test | $\dfrac{\bar{x}_1 - \bar{x}_2}{\sqrt{s_1^2 / n_1 + s_2^2 / n_2}}$ |
| Before and after on the same units | paired t-test | one-sample test on the differences |
| Counts in categories | chi-square test | compares observed and expected counts |

The chi-square, t and F reference distributions behind these tests are built from the normal in [Probability distributions](./distributions#distributions-built-from-the-normal).

The standard error of a difference of two independent estimates follows from "variances add": $\operatorname{SE}(\bar{x}_1 - \bar{x}_2) = \sqrt{\operatorname{SE}_1^2 + \operatorname{SE}_2^2}$.

### A test that needs no formula: the permutation test

If the treatment did nothing, the group labels are meaningless, so shuffling them should produce differences as large as the observed one fairly often. Shuffle many times and count.

```python
assert round(2 * (1 - Z.cdf(2.2)), 3) == 0.028              # the coin example


def permutation_p_value(a, b, shuffles=5000, seed=0):
    rng = random.Random(seed)
    observed = abs(statistics.fmean(a) - statistics.fmean(b))
    pooled, extreme = a + b, 0
    for _ in range(shuffles):
        rng.shuffle(pooled)
        diff = abs(statistics.fmean(pooled[: len(a)]) - statistics.fmean(pooled[len(a):]))
        extreme += diff >= observed
    return extreme / shuffles


rng = random.Random(0)
control = [rng.gauss(10.0, 2.0) for _ in range(60)]
same = [rng.gauss(10.0, 2.0) for _ in range(60)]
shifted = [rng.gauss(11.5, 2.0) for _ in range(60)]
assert permutation_p_value(control, same) > 0.05             # no real difference: not rejected
assert permutation_p_value(control, shifted) < 0.01          # real difference: rejected
```

A fitting footnote: the first random seed tried for this example produced a p-value of 0.003 for the two groups with **no** real difference. That is not a bug. A test at the 5% level rejects a true null hypothesis 5% of the time by design, and across 40 seeds this one did so in 2 of them. One significant result is never the end of the story.

The t critical values quoted earlier can be checked by integrating the t density numerically, without any statistics library:

```python
def t_pdf(x, df):
    c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
    return c * (1 + x * x / df) ** (-(df + 1) / 2)


def t_cdf(x, df, steps=2000):
    """P(T <= x) for x >= 0, by Simpson's rule on [0, x]."""
    h = x / steps
    total = t_pdf(0, df) + t_pdf(x, df)
    total += sum((4 if i % 2 else 2) * t_pdf(i * h, df) for i in range(1, steps))
    return 0.5 + total * h / 3


assert abs(t_cdf(2.262, 9) - 0.975) < 1e-4        # n = 10
assert abs(t_cdf(2.045, 29) - 0.975) < 1e-4       # n = 30
assert t_cdf(1.96, 9) < 0.96                      # using 1.96 with n = 10 gives a too-narrow interval
```

## A/B testing

An **A/B test** is a hypothesis test run as a product experiment. Users are randomly split into a control group (A, the current version) and a treatment group (B, the change), and you compare a metric between them.

**Randomization is the whole point.** Because a coin flip decides who sees what, the two groups are alike on average in every other respect, measured or not. Any difference beyond chance must therefore be caused by the change. Comparing users who happened to choose a feature against those who did not gives you correlation. Randomizing gives you causation.

A Bayesian version that reports the probability B is better and the expected loss of each choice is in [Bayesian A/B testing](./bayesian-inference#bayesian-a-b-testing). Interleaving, label delays and paired comparisons in production systems are covered in [ML system design cases](../system-design/ml-design-cases).

Variance reduction with CUPED, ratio metrics and interference between users are covered in [Causal inference and advanced experimentation](../ml/causal-inference#getting-more-from-randomized-experiments). For allocation that adapts during the experiment, see [bandits versus A/B tests](../reinforcement-learning/bandits#bandits-versus-a-b-tests).

### Worked example: a two-proportion test

Control: 10,000 users, 1,000 convert (10.0%). Treatment: 10,000 users, 1,100 convert (11.0%). Is the 1 percentage point lift real?

$H_0$: the two conversion rates are equal. Under $H_0$ there is one common rate, estimated by pooling the groups:

$$
\hat{p} = \frac{1000 + 1100}{20000} = 0.105
$$

The standard error of the difference under $H_0$, and the test statistic:

$$
\begin{aligned}
\operatorname{SE} &= \sqrt{\hat{p} (1 - \hat{p}) \left(\frac{1}{n_A} + \frac{1}{n_B}\right)}
                   = \sqrt{0.105 \times 0.895 \times \frac{2}{10000}} \approx 0.00434 \\[4pt]
z &= \frac{\hat{p}_B - \hat{p}_A}{\operatorname{SE}} = \frac{0.110 - 0.100}{0.00434} \approx 2.31
\end{aligned}
$$

The two-sided p-value is about 0.021, so the result is significant at the 5% level. A 95% confidence interval for the lift (using the unpooled standard error) is $0.010 \pm 1.96 \times 0.00433$, or about $(0.0015, 0.0185)$: somewhere between 0.15 and 1.85 percentage points. The interval says more than the p-value: the effect is probably real, but its size is quite uncertain.

### How many users do you need?

Decide the sample size **before** the experiment. You need four inputs: the significance level $\alpha$, the desired power $1 - \beta$, the noise $\sigma$ of the metric, and the **minimum detectable effect** $\delta$ (the smallest difference worth detecting). For comparing two means, the number of users per group is approximately

$$
n \approx \frac{2 \, (z_{\alpha/2} + z_{\beta})^2 \, \sigma^2}{\delta^2}
$$

With the usual $\alpha = 0.05$ and 80% power, $(1.96 + 0.84)^2 \approx 7.85$, which gives the rule of thumb $n \approx 16 \sigma^2 / \delta^2$ per group.

For the example above (baseline rate 0.10, so $\sigma^2 = 0.1 \times 0.9 = 0.09$, and $\delta = 0.01$): $n \approx 2 \times 7.85 \times 0.09 / 0.0001 \approx 14{,}100$ per group. The $\delta^2$ in the denominator is what makes small effects expensive: detecting an effect half as large takes four times as many users.

### Pitfalls that interviewers ask about

- **Peeking.** Checking the p-value every day and stopping as soon as it dips below 0.05 inflates the false positive rate far above 5%, because you give chance many opportunities to cross the line. Fix the sample size in advance, or use a sequential testing method designed for repeated looks. The simulation below shows the effect.
- **Multiple comparisons.** Test 20 metrics with no real effects at $\alpha = 0.05$ and the chance of at least one false positive is $1 - 0.95^{20} \approx 64\%$. Pick one primary metric in advance, or correct for the number of tests. The simplest correction is **Bonferroni**: with $m$ tests, require $p < \alpha / m$.
- **Statistical versus practical significance.** With millions of users, a 0.01% lift can have a tiny p-value and still not be worth shipping. A p-value measures evidence, not importance. Look at the confidence interval for the effect size.
- **Sample ratio mismatch.** If you intended a 50/50 split and got 50.8/49.2 on a large sample, something in the assignment or logging is broken, and the results cannot be trusted.
- **Wrong unit of randomization.** If you randomize by page view but analyze as if each view were an independent user, your observations are correlated and your standard errors are too small. Randomize and analyze at the same level (usually the user).
- **Novelty and time effects.** Users may click on anything new for a few days. Run for at least one full weekly cycle.
- **Interference.** In social or marketplace products, treating one user can affect others, which breaks the independence between groups.
- **Underpowered tests.** A non-significant result from a small test does not show there is no effect. Check the interval: if it includes both zero and effects you would care about, the test was inconclusive.

```python
# Two-proportion z-test for the worked example.
n_a = n_b = 10_000
conv_a, conv_b = 1_000, 1_100
p_a, p_b = conv_a / n_a, conv_b / n_b
pooled = (conv_a + conv_b) / (n_a + n_b)
se_pooled = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
z_stat = (p_b - p_a) / se_pooled
p_value = 2 * (1 - Z.cdf(abs(z_stat)))
assert round(z_stat, 2) == 2.31 and round(p_value, 3) == 0.021

se_unpooled = math.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
ci = (p_b - p_a - z95 * se_unpooled, p_b - p_a + z95 * se_unpooled)
assert (round(ci[0], 4), round(ci[1], 4)) == (0.0015, 0.0185)

# Sample size per group for 80% power.
z_beta = Z.inv_cdf(0.80)
n_needed = 2 * (z95 + z_beta) ** 2 * 0.09 / 0.01 ** 2
assert round(z_beta, 2) == 0.84 and 14_000 < n_needed < 14_300

# Multiple comparisons.
assert round(1 - 0.95 ** 20, 2) == 0.64


def aa_test_false_positive_rate(looks, per_look=200, experiments=1000, seed=4):
    """Both groups are identical (rate 0.1). Stop at the first look with |z| > 1.96."""
    rng = random.Random(seed)
    false_positives = 0
    for _ in range(experiments):
        a = b = 0
        for look in range(1, looks + 1):
            a += sum(rng.random() < 0.1 for _ in range(per_look))
            b += sum(rng.random() < 0.1 for _ in range(per_look))
            n = look * per_look
            pool = (a + b) / (2 * n)
            se = math.sqrt(pool * (1 - pool) * 2 / n)
            if se > 0 and abs(a - b) / n / se > 1.96:
                false_positives += 1
                break
    return false_positives / experiments


assert aa_test_false_positive_rate(looks=1) < 0.08       # one look: about 5%, as designed
assert aa_test_false_positive_rate(looks=10) > 0.12      # ten looks: several times higher
```

## The bootstrap

The formulas above cover means and proportions. What is the standard error of a median, a 95th percentile or an F1 score? The **bootstrap** answers without a formula.

The idea: you would like to draw many fresh samples from the population to see how your statistic varies, but you only have one sample. So treat the sample as a stand-in for the population and draw from **it**: resample $n$ points **with replacement**, recompute the statistic, and repeat a few thousand times. The spread of the recomputed values estimates the standard error, and their 2.5th and 97.5th percentiles give a 95% interval (the percentile method).

```python
def bootstrap_interval(data, stat, resamples=2000, seed=0):
    rng = random.Random(seed)
    values = sorted(stat(rng.choices(data, k=len(data))) for _ in range(resamples))
    return values[int(0.025 * resamples)], values[int(0.975 * resamples)]


rng = random.Random(3)
latencies = [rng.expovariate(1 / 100) for _ in range(400)]        # skewed, mean 100
lo, hi = bootstrap_interval(latencies, statistics.fmean)

# For the mean, the bootstrap agrees with the formula-based interval.
formula_half_width = z95 * statistics.stdev(latencies) / math.sqrt(len(latencies))
assert abs((hi - lo) / 2 - formula_half_width) < 0.15 * formula_half_width

# And it works for statistics with no simple formula, such as the median.
med_lo, med_hi = bootstrap_interval(latencies, statistics.median)
assert med_lo < statistics.median(latencies) < med_hi
```

The bootstrap is widely used in ML evaluation, for example to put an interval on a benchmark score by resampling test examples. It assumes the sample represents the population and that observations are independent, and it struggles with extremes such as the maximum.

## Where statistics shows up in ML

- **A test-set metric is an estimate.** Accuracy of 0.90 on 1000 examples has standard error $\sqrt{0.9 \times 0.1 / 1000} \approx 0.0095$, so the 95% interval is about $\pm 1.9$ points. A model that scores 0.91 on the same set is not clearly better.
- **Comparing two models on the same test set** is a paired comparison. Look at per-example differences (or bootstrap them), which is far more sensitive than comparing two separate intervals.
- **Maximum likelihood is how models are trained.** Squared error and cross-entropy are negative log-likelihoods.
- **Regularization is a prior** (MAP estimation).
- **Bias and variance** of estimators become the bias-variance tradeoff of models.
- **Online experiments** decide whether a model that looks better offline actually helps users.

## Common traps

- **"The p-value is the probability that the null hypothesis is true."** No. It is the probability of data this extreme **given** that the null is true. Turning it around needs Bayes' theorem and a prior, exactly like the medical test in the probability chapter.
- **"p > 0.05 means there is no effect."** It means you failed to detect one. Absence of evidence is not evidence of absence, especially with small samples.
- **"p < 0.05 means the effect is large or important."** Significance depends on sample size as much as on effect size.
- **"There is a 95% probability the true value is in this interval."** The 95% describes the long-run success rate of the procedure, not this one interval.
- **"A 95% interval contains 95% of the data."** It is an interval for the **mean** (or another parameter), not for individual observations. It shrinks as $n$ grows, while the spread of the data does not.
- **Confusing standard deviation with standard error.** One describes the data, the other describes the estimate.
- **Stopping an experiment when it reaches significance.** This is peeking.
- **Testing many things and reporting the one that worked.** This is the multiple comparisons problem, also called p-hacking when done on purpose.
- **Assuming the data must be normal to use these methods.** The CLT makes the sample **mean** approximately normal for large $n$ whatever the data look like. Normality of the data matters mainly for small samples.
- **Reading correlation as causation.** Without randomization, a third factor (a confounder) can drive both variables. Ice cream sales and drownings rise together because of summer.

## Explain it simply

Statistics is the craft of learning about something big by looking at a small piece of it, and being honest about how wrong you might be.

**The analogy: tasting soup.** You do not need to drink the whole pot to know whether it needs salt. One spoonful is enough, provided you stirred first. The spoonful is the sample, the pot is the population, and stirring is random sampling: it makes the spoonful representative. Notice that what matters is the size of the spoon, not the size of the pot. A thousand randomly chosen people tell you about a country nearly as well as they tell you about a city.

A **confidence interval** is the honest version of your answer. Not "the soup has exactly 1.2% salt" but "somewhere between 1.0% and 1.4%". A bigger spoon gives a narrower range, though with diminishing returns: four times the soup for half the uncertainty.

A **hypothesis test** is how you avoid fooling yourself. Suppose a friend claims they can tell two colas apart and gets 6 out of 10 right. Impressive? Ask what a pure guesser would do. Guessers get 6 or more quite often, so that proves nothing. If your friend got 10 out of 10, a guesser would almost never do that, so you believe them. The **p-value** is just the answer to "how often would a guesser do at least this well?" A small p-value means luck is a poor explanation.

An **A/B test** applies the same idea to a decision. Flip a coin for each visitor to decide which version they see, then ask whether the difference between the groups is bigger than what the coin flips alone would produce.

## Practice questions

1. What is the difference between the standard deviation and the standard error?
2. A sample of 400 response times has mean 120 ms and standard deviation 30 ms. Give a 95% confidence interval for the true mean. How large a sample would cut the interval's width in half?
3. Explain precisely what a p-value of 0.03 means. Then give two things it does **not** mean.
4. A model gets 870 of 1000 test examples right. Give a 95% confidence interval for its accuracy. A second model gets 880 right on a different test set of 1000. Is it clearly better?
5. You want a poll with a margin of error of at most 2 percentage points at 95% confidence, whatever the true proportion is. How many people do you need?
6. Derive the maximum likelihood estimate of the rate $\lambda$ of an exponential distribution, with density $\lambda e^{-\lambda x}$, from observations $x_1, \ldots, x_n$.
7. An A/B test shows a lift with $p = 0.04$. The team ran it on 15 metrics and this was the only significant one. What do you conclude?
8. A coin is flipped 400 times and lands heads 220 times. Test whether it is fair at the 5% level.
9. Why does randomization let an A/B test support a causal conclusion, when comparing users who opted in to a feature against those who did not cannot?
10. An estimator has bias 2 and variance 5. Another is unbiased with variance 12. Which has the lower mean squared error?

::: details Answers
1. The standard deviation measures how spread out individual observations are. The standard error measures how much an **estimate** (such as the sample mean) would vary from sample to sample. For the mean, $\operatorname{SE} = \sigma / \sqrt{n}$, so it shrinks as the sample grows while the standard deviation does not.
2. $\operatorname{SE} = 30 / \sqrt{400} = 1.5$ ms. Interval: $120 \pm 1.96 \times 1.5 = (117.06, 122.94)$ ms. Width scales as $1 / \sqrt{n}$, so halving it needs four times the data: 1600.
3. If the null hypothesis were true, results at least as extreme as the observed one would occur about 3% of the time. It does not mean there is a 3% chance the null hypothesis is true, and it does not mean the effect is large or important. (It also does not mean there is a 97% chance the result will replicate.)
4. $\hat{p} = 0.87$, $\operatorname{SE} = \sqrt{0.87 \times 0.13 / 1000} \approx 0.0106$, interval $0.87 \pm 0.021 = (0.849, 0.891)$. The second model's 0.88 sits well inside that interval, and the standard error of the difference between two independent estimates is about $\sqrt{2} \times 0.0106 \approx 0.015$, larger than the 0.01 gap. There is no clear evidence it is better.
5. Use the conservative bound $1.96 / (2\sqrt{n}) \le 0.02$, so $\sqrt{n} \ge 49$ and $n \ge 2401$.
6. $\ell(\lambda) = \sum_i (\log \lambda - \lambda x_i) = n \log \lambda - \lambda \sum_i x_i$. Setting $\ell'(\lambda) = n / \lambda - \sum_i x_i = 0$ gives $\hat{\lambda} = n / \sum_i x_i = 1 / \bar{x}$: the estimated rate is one over the average waiting time.
7. Be skeptical. With 15 independent metrics and no real effects, the chance of at least one $p < 0.05$ is $1 - 0.95^{15} \approx 54\%$. A Bonferroni threshold would be $0.05 / 15 \approx 0.0033$, which 0.04 does not meet. Treat it as a hypothesis to confirm with a new test on that one metric.
8. Under $H_0$: mean 200, standard deviation $\sqrt{400 \times 0.25} = 10$. $z = (220 - 200) / 10 = 2.0$, two-sided p-value about 0.046. Reject at the 5% level, though only just.
9. Random assignment makes the two groups alike on average in every other respect, including things you did not measure, so the treatment is the only systematic difference. Users who opt in differ from those who do not in ways (engagement, need, skill) that also affect the outcome, so the comparison is confounded.
10. First: $\operatorname{MSE} = 5 + 2^2 = 9$. Second: $12 + 0 = 12$. The biased estimator has the lower mean squared error.
:::

```python
def test_practice_answers():
    assert (round(120 - z95 * 1.5, 2), round(120 + z95 * 1.5, 2)) == (117.06, 122.94)
    se = math.sqrt(0.87 * 0.13 / 1000)
    assert round(se, 4) == 0.0106 and round(z95 * se, 3) == 0.021
    assert math.ceil((z95 / (2 * 0.02)) ** 2) == 2401
    assert round(1 - 0.95 ** 15, 2) == 0.54
    assert round(2 * (1 - Z.cdf(2.0)), 3) == 0.046
    assert round(math.sqrt(0.9 * 0.1 / 1000), 4) == 0.0095

    # Exponential MLE: 1 / mean maximizes the log-likelihood.
    xs = [0.5, 2.0, 1.2, 0.3]
    loglik = lambda lam: len(xs) * math.log(lam) - lam * sum(xs)
    best = max((i / 1000 for i in range(1, 5000)), key=loglik)
    assert abs(best - len(xs) / sum(xs)) < 1e-3
```

## Further reading

- [MIT OpenCourseWare 18.05, Introduction to Probability and Statistics](https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/) (Orloff and Bloom, CC BY-NC-SA): class readings on maximum likelihood, confidence intervals, null hypothesis significance testing and the bootstrap.
- [OpenStax, *Introductory Statistics 2e*](https://openstax.org/details/books/introductory-statistics-2e) (CC BY): chapters 7 to 10 cover the central limit theorem, confidence intervals and hypothesis tests with one and two samples.
- [Diez, Çetinkaya-Rundel and Barr, *OpenIntro Statistics*](https://www.openintro.org/book/os/) (CC BY-SA): a free textbook with a clear treatment of inference for means and proportions.
- [Wasserstein and Lazar, "The ASA Statement on p-Values: Context, Process, and Purpose"](https://doi.org/10.1080/00031305.2016.1154108), *The American Statistician*, 2016: six principles on what p-values do and do not mean.
- [Kohavi, Tang and Xu, *Trustworthy Online Controlled Experiments*](https://experimentguide.com/): the standard practical reference on A/B testing (book site; the book itself is not free).
- [Python documentation: `statistics`](https://docs.python.org/3/library/statistics.html).
