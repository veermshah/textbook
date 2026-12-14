---
title: "CS 3341 Probability and Statistics in Computer Science and Software Engineering (UT Dallas): exam review"
description: "UT Dallas CS 3341 exam review: probability, distributions, CLT, Markov chains, Poisson processes, estimation, tests and regression, with a practice exam."
seoTitle: "CS 3341 Probability and Statistics (UT Dallas) exam review"
---

# CS 3341 Probability and Statistics in Computer Science and Software Engineering (UT Dallas): exam review

## Where this fits

CS 3341 (cross-listed as SE 3341 and STAT 3341) is the probability and statistics course in the UT Dallas computer science and software engineering degrees. The catalog description covers axiomatic probability, independence and conditional probability; discrete and continuous random variables and the distributions that matter in computing; expectation; simulation; the central limit theorem; basic statistical inference, parameter estimation, hypothesis testing and linear regression; and an introduction to stochastic processes, with examples from queuing and reliability. Public syllabi use Michael Baron's *Probability and Statistics for Computer Scientists*, and a typical semester runs: probability and discrete random variables (first exam), continuous distributions and stochastic processes (second exam), then descriptive statistics, inference and regression.

This page is a formula sheet with worked examples for each exam, followed by a practice exam with full solutions. The probability and statistics chapters teach the ideas from the ground up; read them first if a section here feels like a list of facts. The course builds on counting from [CS 2305](./cs-2305-discrete-math-i).

| Course topic | Where it is taught in depth |
|---|---|
| Axioms, conditional probability, independence, Bayes | [Probability](../math/probability) |
| Counting for equally likely outcomes | [Discrete math and proofs](../math/discrete-math), [CS 2305 review](./cs-2305-discrete-math-i) |
| Random variables, expectation, variance, covariance | [Probability](../math/probability) |
| Named distributions, the normal, the CLT | [Probability](../math/probability) |
| Reliability of systems, Monte Carlo simulation | This page; simulation code in [Probability](../math/probability) |
| Markov chains, Poisson processes, queues | This page; Markov decision processes in [Markov decision processes](../reinforcement-learning/mdps) |
| Descriptive statistics, estimation, maximum likelihood | [Statistics](../math/statistics) |
| Confidence intervals and hypothesis tests | [Statistics](../math/statistics) |
| Linear regression | [Linear and logistic regression](../ml/linear-models), [CS 6313](./cs-6313-statistical-methods) |

## Probability

### Rules

- Axioms: $P(\Omega) = 1$, $P(A) \ge 0$, and $P$ adds over disjoint events. From them: $P(\overline{A}) = 1 - P(A)$ and $P(A \cup B) = P(A) + P(B) - P(A \cap B)$.
- Equally likely outcomes: $P(A) = \lvert A \rvert / \lvert \Omega \rvert$, counted with the formulas on the [CS 2305 page](./cs-2305-discrete-math-i).
- Conditional probability: $P(A \mid B) = P(A \cap B) / P(B)$. Multiplication rule: $P(A \cap B) = P(B) P(A \mid B)$.
- Independence: $P(A \cap B) = P(A) P(B)$, equivalently $P(A \mid B) = P(A)$. Disjoint events with positive probability are never independent: knowing one happened rules out the other.
- Law of total probability over a partition $B_1, \dots, B_k$: $P(A) = \sum_i P(A \mid B_i) P(B_i)$.
- Bayes: $P(B_j \mid A) = \dfrac{P(A \mid B_j) P(B_j)}{\sum_i P(A \mid B_i) P(B_i)}$.

**Worked example (Bayes).** 30% of incoming mail is spam. The word "free" appears in 40% of spam and 5% of legitimate mail. Given that a message contains "free", $P(\text{spam} \mid \text{free}) = \dfrac{0.4 \cdot 0.3}{0.4 \cdot 0.3 + 0.05 \cdot 0.7} = \dfrac{0.12}{0.155} \approx 0.774$.

### Reliability

Baron's favorite application. Components work independently with given probabilities.

- **Series** (all must work): $P = p_1 p_2 \cdots p_n$.
- **Parallel** (at least one must work): $P = 1 - (1 - p_1)(1 - p_2) \cdots (1 - p_n)$. Compute "at least one" through its complement.
- **Mixed**: collapse parallel groups into a single equivalent component, then multiply along the series.

<figure>
<svg viewBox="0 0 360 130" width="360" role="img" aria-label="Reliability block diagram. Component A with reliability 0.9 is in series with a parallel pair B and C, each 0.8, which is in series with component D, 0.95.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="30" y="50" width="50" height="30"/><rect x="130" y="20" width="50" height="30"/><rect x="130" y="80" width="50" height="30"/><rect x="240" y="50" width="50" height="30"/>
    <path d="M5 65 L30 65 M80 65 L110 65 M110 35 L110 95 M110 35 L130 35 M110 95 L130 95 M180 35 L210 35 M180 95 L210 95 M210 35 L210 95 M210 65 L240 65 M290 65 L350 65"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="55" y="70">A 0.9</text><text x="155" y="40">B 0.8</text><text x="155" y="100">C 0.8</text><text x="265" y="70">D 0.95</text>
  </g>
</svg>
<figcaption>The B-C pair works unless both fail: $1 - 0.2^2 = 0.96$. The whole system works with probability $0.9 \cdot 0.96 \cdot 0.95 = 0.8208$.</figcaption>
</figure>

## Discrete random variables

For a random variable $X$ with probability mass function $p(x) = P(X = x)$:

- Cumulative distribution function $F(x) = P(X \le x)$, nondecreasing from 0 to 1.
- $E[X] = \sum_x x\, p(x)$, $\operatorname{Var}(X) = E[X^2] - (E[X])^2$, standard deviation $\sigma = \sqrt{\operatorname{Var}(X)}$.
- $E[aX + b] = aE[X] + b$ and $\operatorname{Var}(aX + b) = a^2 \operatorname{Var}(X)$. Adding a constant never changes the variance.
- For two variables: $E[X + Y] = E[X] + E[Y]$ always; $\operatorname{Var}(X + Y) = \operatorname{Var}(X) + \operatorname{Var}(Y) + 2\operatorname{Cov}(X, Y)$, where $\operatorname{Cov}(X, Y) = E[XY] - E[X]E[Y]$ and the correlation is $\rho = \operatorname{Cov}(X, Y)/(\sigma_X \sigma_Y)$. Independent variables have covariance 0 (the converse is false).
- Marginals come from the joint pmf by summing out the other variable: $p_X(x) = \sum_y p(x, y)$.
- **Chebyshev's inequality**: $P(\lvert X - \mu \rvert > \varepsilon) \le \sigma^2 / \varepsilon^2$, for any distribution.

| Distribution | $P(X = x)$ | Mean | Variance |
|---|---|---|---|
| Bernoulli($p$) | $p$ for 1, $1 - p$ for 0 | $p$ | $p(1-p)$ |
| Binomial($n, p$): successes in $n$ trials | $\binom{n}{x} p^x (1-p)^{n-x}$ | $np$ | $np(1-p)$ |
| Geometric($p$): trials until the first success | $(1-p)^{x-1} p$, $x \ge 1$ | $1/p$ | $(1-p)/p^2$ |
| Negative binomial($k, p$): trials until the $k$-th success | $\binom{x-1}{k-1}(1-p)^{x-k}p^k$ | $k/p$ | $k(1-p)/p^2$ |
| Poisson($\lambda$): count of rare events | $e^{-\lambda} \lambda^x / x!$ | $\lambda$ | $\lambda$ |

**Poisson approximation to the binomial.** When $n$ is large and $p$ is small (Baron's rule of thumb: $n \ge 30$, $p \le 0.05$), Binomial($n, p$) is close to Poisson($np$). For 1000 chips with defect probability 0.002, $P(\text{at least one defect}) \approx 1 - e^{-2} = 0.8647$; the exact answer is $1 - 0.998^{1000} = 0.8649$.

Check the parametrization of the geometric distribution on every problem: Baron counts trials *including* the success (mean $1/p$); some books count failures before it (mean $(1-p)/p$).

## Continuous random variables

A density $f$ satisfies $f \ge 0$ and $\int f = 1$; probabilities are areas: $P(a \le X \le b) = \int_a^b f(x)\,dx$, so $P(X = x) = 0$ and $\le$ versus $<$ does not matter. $F'(x) = f(x)$. $E[X] = \int x f(x)\,dx$ and $E[X^2] = \int x^2 f(x)\,dx$.

| Distribution | Density | Mean | Variance |
|---|---|---|---|
| Uniform($a, b$) | $\frac{1}{b-a}$ on $[a, b]$ | $\frac{a+b}{2}$ | $\frac{(b-a)^2}{12}$ |
| Exponential($\lambda$) | $\lambda e^{-\lambda x}$, $x \ge 0$ | $1/\lambda$ | $1/\lambda^2$ |
| Gamma($\alpha, \lambda$): sum of $\alpha$ independent Exponential($\lambda$) | $\frac{\lambda^\alpha}{\Gamma(\alpha)} x^{\alpha-1} e^{-\lambda x}$ | $\alpha/\lambda$ | $\alpha/\lambda^2$ |
| Normal($\mu, \sigma$) | $\frac{1}{\sigma\sqrt{2\pi}} e^{-(x-\mu)^2/(2\sigma^2)}$ | $\mu$ | $\sigma^2$ |

- **Exponential**: $P(X > t) = e^{-\lambda t}$. It is **memoryless**: $P(X > s + t \mid X > s) = P(X > t)$. A component with exponential lifetime does not age.
- **Normal**: standardize with $Z = (X - \mu)/\sigma$ and use $\Phi(z) = P(Z \le z)$. Values to remember: $\Phi(1) = 0.8413$, $\Phi(1.645) = 0.95$, $\Phi(1.96) = 0.975$, $\Phi(2) = 0.9772$, $\Phi(2.326) = 0.99$, and $\Phi(-z) = 1 - \Phi(z)$.
- **Central limit theorem**: for independent $X_i$ with mean $\mu$ and standard deviation $\sigma$, the sum $S_n$ is approximately Normal($n\mu$, $\sigma\sqrt{n}$) for large $n$, and the mean $\bar{X}$ is approximately Normal($\mu$, $\sigma/\sqrt{n}$).
- **Normal approximation to the binomial**, with **continuity correction**: $P(X \ge 60)$ for $X \sim$ Binomial(100, 0.5) becomes $P(Y \ge 59.5)$ for $Y \sim$ Normal(50, 5). The correction widens the interval by half a unit on each side that includes its endpoint.

## Simulation

Monte Carlo estimates a probability by the fraction of $N$ simulated trials in which the event happens. The estimate $\hat{p}$ has standard deviation $\sqrt{p(1-p)/N}$, so the error shrinks like $1/\sqrt{N}$: a hundred times more runs buy one more correct digit.

To generate a variable with cdf $F$ from a Uniform(0, 1) draw $U$, use the **inverse transform** $X = F^{-1}(U)$. For Exponential($\lambda$), solving $U = 1 - e^{-\lambda X}$ gives $X = -\ln(1 - U)/\lambda$. For a discrete variable, split $[0, 1]$ into intervals of lengths $p(x_1), p(x_2), \dots$ and return the $x_i$ whose interval contains $U$.

```python
import numpy as np
from math import comb, erf, exp, factorial, sqrt


def phi_3341(z):
    """Standard normal cdf."""
    return 0.5 * (1 + erf(z / sqrt(2)))


def simulate_reliability_3341(n_runs, rng):
    """Monte Carlo estimate for the A, (B or C), D system in the figure."""
    a = rng.random(n_runs) < 0.9
    b = rng.random(n_runs) < 0.8
    c = rng.random(n_runs) < 0.8
    d = rng.random(n_runs) < 0.95
    return np.mean(a & (b | c) & d)


rng_3341 = np.random.default_rng(3341)
est = simulate_reliability_3341(200_000, rng_3341)
assert abs(est - 0.8208) < 4 * sqrt(0.8208 * 0.1792 / 200_000)    # within 4 standard errors

# Inverse transform: exponential samples with rate 2 should have mean about 1/2.
u = rng_3341.random(200_000)
x = -np.log(1 - u) / 2.0
assert abs(x.mean() - 0.5) < 0.01
```

## Stochastic processes

### Markov chains

A Markov chain moves between states, and the next state depends only on the current one. The **transition matrix** $P$ has $p_{ij} = P(X_{t+1} = j \mid X_t = i)$; each row sums to 1. Then:

- The $h$-step transition probabilities are the entries of $P^h$.
- If the distribution at time 0 is the row vector $P_0$, the distribution at time $h$ is $P_h = P_0 P^h$.
- A **steady-state distribution** $\pi$ solves $\pi P = \pi$ with $\sum_i \pi_i = 1$. For a **regular** chain (some power of $P$ has all entries positive), $P_h \to \pi$ from any start.

<figure>
<svg viewBox="0 0 360 140" width="360" role="img" aria-label="Two-state Markov chain. Up stays Up with probability 0.9 and goes to Down with probability 0.1. Down goes to Up with probability 0.4 and stays Down with probability 0.6.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <circle cx="100" cy="80" r="28"/><circle cx="260" cy="80" r="28"/>
    <path d="M125 66 Q180 35 235 66 M226 66 L235 66 L230 59"/>
    <path d="M235 94 Q180 125 125 94 M134 94 L125 94 L130 101"/>
    <path d="M74 70 C30 50, 30 110, 74 90 M68 97 L74 90 L65 90"/>
    <path d="M286 70 C330 50, 330 110, 286 90 M295 90 L286 90 L292 97"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="100" y="85">Up</text><text x="260" y="85">Down</text>
    <text x="180" y="40">0.1</text><text x="180" y="130">0.4</text>
    <text x="24" y="84">0.9</text><text x="338" y="84">0.6</text>
  </g>
</svg>
<figcaption>A server that is up or down each day. Its transition matrix has rows (0.9, 0.1) and (0.4, 0.6). In the long run it is up 80% of the time.</figcaption>
</figure>

**Worked example.** For the chain in the figure, starting Up, $P(\text{Up after 2 days}) = 0.9 \cdot 0.9 + 0.1 \cdot 0.4 = 0.85$, the (Up, Up) entry of $P^2$. For the steady state, $\pi P = \pi$ gives $0.1\pi_U = 0.4\pi_D$, so $\pi_U = 4\pi_D$, and with $\pi_U + \pi_D = 1$, $\pi = (0.8, 0.2)$.

For irreducibility, periodicity, detailed balance, absorbing chains and PageRank, see [Markov chains](../math/bayesian-inference#markov-chains).

### Counting processes

- **Binomial process**: in each of a sequence of frames, an arrival happens with probability $p$. The number of arrivals in $n$ frames is Binomial($n, p$); the number of frames between arrivals is Geometric($p$).
- **Poisson process** with rate $\lambda$: the number of arrivals in time $t$ is Poisson($\lambda t$), the times between arrivals are independent Exponential($\lambda$), and the time of the $k$-th arrival is Gamma($k, \lambda$). Counts in disjoint intervals are independent. It is the limit of the binomial process as the frames shrink.

### Queues in one paragraph

In an M/M/1 queue, arrivals form a Poisson process with rate $\lambda_A$ and the single server's service times are Exponential($\lambda_S$). With utilization $r = \lambda_A / \lambda_S < 1$, the number of jobs in the system has the steady-state distribution $\pi_x = (1 - r) r^x$, so $E[X] = r/(1 - r)$, and **Little's law** $E[X] = \lambda_A E[R]$ gives the mean response time $E[R] = 1/(\lambda_S - \lambda_A)$. As $r \to 1$ the queue grows without bound, which is why servers are not run near full utilization.

## Descriptive statistics

- Sample mean $\bar{x}$; sample median (the middle value, or the average of the two middle values).
- Sample variance $s^2 = \frac{1}{n-1}\sum (x_i - \bar{x})^2$. The $n - 1$ makes it unbiased; the [Statistics](../math/statistics) chapter explains why.
- Quartiles $Q_1$ and $Q_3$, interquartile range $\text{IQR} = Q_3 - Q_1$. Conventions differ for small samples; state the one you use. A common rule flags values below $Q_1 - 1.5\,\text{IQR}$ or above $Q_3 + 1.5\,\text{IQR}$ as outliers, which a boxplot draws as separate points.
- The mean is pulled by outliers; the median and IQR are not (they are **robust**).

## Estimation

- **Method of moments**: set sample moments equal to population moments and solve. For Exponential($\lambda$), $\bar{x} = 1/\lambda$ gives $\hat{\lambda} = 1/\bar{x}$.
- **Maximum likelihood**: choose the parameter that makes the observed data most probable; maximize the log-likelihood by setting its derivative to 0. For Poisson, $\hat{\lambda} = \bar{x}$; for Exponential, $\hat{\lambda} = 1/\bar{x}$; for a Bernoulli proportion, $\hat{p}$ is the sample fraction. The [Statistics](../math/statistics) chapter works these out.
- An estimator is **unbiased** if its expected value equals the parameter. Its **standard error** is its standard deviation; for $\bar{X}$ it is $\sigma/\sqrt{n}$.

## Confidence intervals

A $(1 - \alpha)$ confidence interval has the form *estimate* $\pm$ *critical value* $\times$ *standard error*.

| Parameter | Interval |
|---|---|
| Mean, $\sigma$ known (or $n$ large) | $\bar{x} \pm z_{\alpha/2}\, \sigma/\sqrt{n}$ |
| Mean, $\sigma$ unknown, normal data | $\bar{x} \pm t_{\alpha/2,\, n-1}\, s/\sqrt{n}$ |
| Proportion, $n$ large | $\hat{p} \pm z_{\alpha/2} \sqrt{\hat{p}(1-\hat{p})/n}$ |
| Difference of means, $\sigma$'s known | $\bar{x} - \bar{y} \pm z_{\alpha/2}\sqrt{\sigma_X^2/n + \sigma_Y^2/m}$ |

Here $z_{\alpha/2}$ satisfies $\Phi(z_{\alpha/2}) = 1 - \alpha/2$: 1.645 for 90%, 1.96 for 95%, 2.576 for 99%. To get a margin of error at most $\Delta$ for a mean, take $n \ge (z_{\alpha/2}\,\sigma/\Delta)^2$, rounded up. A 95% interval means the *procedure* captures the true parameter 95% of the time, not that this particular interval has a 95% chance.

## Hypothesis testing

1. State $H_0$ (an equality, such as $\mu = \mu_0$) and the alternative $H_A$ (two-sided $\ne$, or one-sided $<$ or $>$).
2. Compute a test statistic, such as $Z = \dfrac{\bar{x} - \mu_0}{\sigma/\sqrt{n}}$, $T = \dfrac{\bar{x} - \mu_0}{s/\sqrt{n}}$ with $n - 1$ degrees of freedom, or $Z = \dfrac{\hat{p} - p_0}{\sqrt{p_0(1-p_0)/n}}$ for a proportion (note $p_0$, not $\hat{p}$, in the standard error).
3. Either compare with the rejection region at level $\alpha$, or compute the **p-value**: the probability, assuming $H_0$, of a statistic at least as extreme as the one observed. Reject $H_0$ when the p-value is at most $\alpha$.

A **type I error** rejects a true $H_0$ (probability $\alpha$). A **type II error** fails to reject a false one; the **power** is $1 - P(\text{type II})$. A two-sided test at level $\alpha$ rejects exactly when $\mu_0$ falls outside the $(1-\alpha)$ confidence interval. "Fail to reject" is not "accept": it means the data are consistent with $H_0$, not that $H_0$ is proven.

## Linear regression

Fit $\hat{y} = b_0 + b_1 x$ by least squares:

$$
S_{xx} = \sum (x_i - \bar{x})^2, \quad S_{xy} = \sum (x_i - \bar{x})(y_i - \bar{y}), \quad b_1 = \frac{S_{xy}}{S_{xx}}, \quad b_0 = \bar{y} - b_1 \bar{x}.
$$

The total variation $\text{SS}_{\text{TOT}} = \sum (y_i - \bar{y})^2$ splits into the explained part $\text{SS}_{\text{REG}} = b_1^2 S_{xx}$ and the residual part $\text{SS}_{\text{ERR}} = \sum (y_i - \hat{y}_i)^2$. The coefficient of determination $R^2 = \text{SS}_{\text{REG}}/\text{SS}_{\text{TOT}}$ is the fraction of variation explained. The [Linear and logistic regression](../ml/linear-models) chapter derives the formulas and the [CS 6313 page](./cs-6313-statistical-methods) covers inference for the slope.

**Worked example.** For $x = 1, 2, 3, 4, 5$ and $y = 2, 4, 5, 4, 5$: $\bar{x} = 3$, $\bar{y} = 4$, $S_{xx} = 10$, $S_{xy} = 4 + 0 + 0 + 0 + 2 = 6$. So $b_1 = 0.6$, $b_0 = 4 - 1.8 = 2.2$, and the prediction at $x = 6$ is $5.8$. $\text{SS}_{\text{TOT}} = 6$ and $\text{SS}_{\text{REG}} = 0.36 \cdot 10 = 3.6$, so $R^2 = 0.6$.

## Common exam mistakes

- **Treating disjoint as independent.** Disjoint events with positive probabilities are dependent.
- **Reversing a conditional.** $P(\text{free} \mid \text{spam})$ is not $P(\text{spam} \mid \text{free})$; use Bayes.
- **Computing a parallel system's reliability as a sum.** Use one minus the product of the failure probabilities.
- **$\operatorname{Var}(aX + b) = a\operatorname{Var}(X) + b$.** The constant disappears and $a$ is squared. Likewise $\operatorname{Var}(X - Y)$ *adds* the variances for independent variables.
- **Mixing geometric conventions**, or Poisson rates and time windows. Scale the rate to the interval: 3 per hour is 1 per 20 minutes.
- **Forgetting the continuity correction**, or applying it in the wrong direction.
- **Dividing by $\sigma$ instead of $\sigma/\sqrt{n}$** when standardizing a sample mean.
- **Using $z$ when $\sigma$ is unknown and $n$ is small.** Use $t$ with $n - 1$ degrees of freedom.
- **Using $\hat{p}$ in the standard error of a proportion test.** The test uses $p_0$; the confidence interval uses $\hat{p}$.
- **Writing the steady state as a column of $P$.** Solve $\pi P = \pi$ with the probabilities summing to 1.
- **Saying "accept $H_0$"** or "there is a 95% chance the parameter is in this interval".

## Explain it simply

Probability is the arithmetic of uncertainty: how likely something is, and how that changes when you learn something new. A random variable turns outcomes into numbers so you can average them, and a handful of named distributions describe most of what happens in computing, from coin-flip successes to waiting times between requests. The central limit theorem says that adding up lots of small random effects gives a bell curve, which is why the normal table appears everywhere. Statistics runs the logic backward: from data you estimate the hidden numbers, say how sure you are with an interval, and test whether a claim survives the evidence. Regression draws the straight line that best follows a cloud of points.

## Practice questions

A practice exam in the style of CS 3341. Use $\Phi$ values from a normal table and $t$ values from a $t$ table; the numbers you need are quoted in the solutions.

1. Two fair dice are rolled. Given that at least one die shows a 3, what is the probability that the sum is 7?
2. 30% of mail is spam. The word "free" appears in 40% of spam and 5% of legitimate mail. A message contains "free". What is the probability it is spam?
3. Find the reliability of the system in the reliability figure (A 0.9, then B and C in parallel at 0.8 each, then D 0.95).
4. $X$ takes values 0, 1, 2 with probabilities 0.2, 0.5, 0.3. Find $E[X]$, $\operatorname{Var}(X)$, and the mean and standard deviation of $Y = 3X - 2$.
5. Each packet is corrupted independently with probability 0.1. Of 12 packets, what is the probability that at most one is corrupted?
6. A login succeeds with probability 0.6 on each independent attempt. What is the expected number of attempts? What is the probability that more than 3 attempts are needed?
7. Errors occur as a Poisson process at 3 per hour. Find the probability of no errors in a 20-minute window, and of at least 2 errors in an hour.
8. 1000 chips each fail independently with probability 0.002. Approximate the probability that at least one fails, and say why the approximation is justified.
9. $X$ has density $f(x) = cx^2$ on $[0, 2]$. Find $c$, $P(X > 1)$, $E[X]$ and $\operatorname{Var}(X)$.
10. A server's lifetime is exponential with mean 5 years. Find the probability it lasts more than 3 years. Given that it has lasted 3 years, find the probability it lasts more than 6 years in total.
11. Download time is normal with mean 20 s and standard deviation 4 s. Find $P(X > 26)$ and the 90th percentile ($\Phi(1.2816) = 0.90$).
12. 100 independent jobs each take a random time with mean 2 s and standard deviation 0.5 s. Approximate the probability that the total exceeds 205 s.
13. A fair coin is tossed 100 times. Use the normal approximation with continuity correction to estimate $P(\text{at least 60 heads})$.
14. For the Markov chain in the figure, starting Up, find the probability of being Up after 2 days, and find the steady-state distribution.
15. Requests arrive as a Poisson process at 2 per minute. What is the expected time until the 5th request? What is the probability that the first request takes more than a minute to arrive?
16. For the data 3, 5, 6, 8, 9, 11, 12, 14, 40, find the mean, median, quartiles (medians of the lower and upper halves, excluding the overall median) and IQR, and decide whether 40 is an outlier by the 1.5 IQR rule.
17. The times 2, 3, 5, 6 are a sample from an Exponential($\lambda$) distribution. Find the method of moments and maximum likelihood estimates of $\lambda$.
18. A sample of 16 response times has $\bar{x} = 52.3$ ms and $s = 4.0$ ms. Build a 95% confidence interval for $\mu$, then test $H_0: \mu = 50$ against $H_A: \mu \ne 50$ at the 5% level. ($t_{0.025, 15} = 2.131$, $t_{0.01, 15} = 2.602$.)
19. In a test of a new interface, 540 of 1000 users prefer it. Test $H_0: p = 0.5$ against $H_A: p > 0.5$ at the 1% level and give the p-value ($\Phi(2.53) = 0.9943$).
20. Fit the least squares line to $x = 1, 2, 3, 4, 5$, $y = 2, 4, 5, 4, 5$, predict $y$ at $x = 6$, and find $R^2$.

::: details Answers
1. "At least one 3" has 11 of the 36 outcomes (6 + 6 minus the double-counted (3, 3)). Of these, sum 7 needs (3, 4) or (4, 3). So the answer is $2/11 \approx 0.182$.
2. $\dfrac{0.4 \cdot 0.3}{0.4 \cdot 0.3 + 0.05 \cdot 0.7} = \dfrac{0.12}{0.155} \approx 0.774$.
3. The parallel pair works with probability $1 - 0.2 \cdot 0.2 = 0.96$. The series gives $0.9 \cdot 0.96 \cdot 0.95 = 0.8208$.
4. $E[X] = 0.5 + 0.6 = 1.1$. $E[X^2] = 0.5 + 1.2 = 1.7$, so $\operatorname{Var}(X) = 1.7 - 1.21 = 0.49$. $E[Y] = 3(1.1) - 2 = 1.3$, $\operatorname{Var}(Y) = 9 \cdot 0.49 = 4.41$, so the standard deviation of $Y$ is 2.1.
5. Binomial(12, 0.1): $0.9^{12} + 12 \cdot 0.1 \cdot 0.9^{11} \approx 0.2824 + 0.3766 = 0.6590$.
6. Geometric(0.6): $E = 1/0.6 \approx 1.67$ attempts. More than 3 attempts means the first 3 fail: $0.4^3 = 0.064$.
7. In 20 minutes the count is Poisson(1): $P(0) = e^{-1} \approx 0.368$. In an hour it is Poisson(3): $P(\ge 2) = 1 - e^{-3}(1 + 3) \approx 1 - 0.199 = 0.801$.
8. The count is Binomial(1000, 0.002), with $n$ large and $p$ small, so it is close to Poisson($np = 2$): $P(\ge 1) \approx 1 - e^{-2} \approx 0.865$ (exact 0.865 to three places).
9. $\int_0^2 cx^2\,dx = 8c/3 = 1$, so $c = 3/8$. $P(X > 1) = 1 - \int_0^1 \tfrac{3}{8}x^2\,dx = 1 - \tfrac{1}{8} = \tfrac{7}{8}$. $E[X] = \int_0^2 \tfrac{3}{8}x^3\,dx = \tfrac{3}{8} \cdot 4 = 1.5$. $E[X^2] = \tfrac{3}{8} \cdot \tfrac{32}{5} = 2.4$, so $\operatorname{Var}(X) = 2.4 - 2.25 = 0.15$.
10. $\lambda = 1/5$. $P(X > 3) = e^{-3/5} \approx 0.549$. By memorylessness, $P(X > 6 \mid X > 3) = P(X > 3) \approx 0.549$ as well.
11. $P(X > 26) = P(Z > 1.5) = 1 - 0.9332 = 0.0668$. The 90th percentile is $20 + 1.2816 \cdot 4 \approx 25.13$ s.
12. The total has mean $100 \cdot 2 = 200$ and standard deviation $0.5\sqrt{100} = 5$. By the CLT, $P(S > 205) \approx P(Z > 1) = 1 - 0.8413 = 0.1587$.
13. Mean 50, standard deviation $\sqrt{100 \cdot 0.25} = 5$. $P(X \ge 60) \approx P(Y \ge 59.5) = P(Z \ge 1.9) = 1 - 0.9713 = 0.0287$. (The exact binomial value is about 0.0284.)
14. $0.9 \cdot 0.9 + 0.1 \cdot 0.4 = 0.85$. Steady state: $0.1\pi_U = 0.4\pi_D$ and $\pi_U + \pi_D = 1$ give $\pi = (0.8, 0.2)$.
15. The 5th arrival time is Gamma(5, 2) with mean $5/2 = 2.5$ minutes. The first interarrival time is Exponential(2): $P(T > 1) = e^{-2} \approx 0.135$.
16. Mean $108/9 = 12$. Median 9. Lower half 3, 5, 6, 8 gives $Q_1 = 5.5$; upper half 11, 12, 14, 40 gives $Q_3 = 13$. IQR = 7.5, so the upper fence is $13 + 1.5 \cdot 7.5 = 24.25$, and 40 is an outlier. The mean (12) sits above the median (9) because of it.
17. $\bar{x} = 4$. Method of moments: $1/\lambda = 4$, so $\hat{\lambda} = 0.25$. MLE: the log-likelihood is $n \ln \lambda - \lambda \sum x_i$; its derivative $n/\lambda - \sum x_i = 0$ gives $\hat{\lambda} = 1/\bar{x} = 0.25$, the same.
18. The standard error is $4/\sqrt{16} = 1$, so the interval is $52.3 \pm 2.131 = [50.17, 54.43]$. The test statistic is $t = (52.3 - 50)/1 = 2.3 > 2.131$, so reject $H_0$ at 5%, consistent with 50 lying outside the interval. Since $2.131 < 2.3 < 2.602$, the two-sided p-value is between 0.02 and 0.05.
19. $z = \dfrac{0.54 - 0.5}{\sqrt{0.5 \cdot 0.5/1000}} = \dfrac{0.04}{0.0158} \approx 2.53 > z_{0.01} = 2.326$: reject $H_0$. The p-value is $1 - \Phi(2.53) = 0.0057$.
20. $\bar{x} = 3$, $\bar{y} = 4$, $S_{xx} = 10$, $S_{xy} = 6$, so $b_1 = 0.6$ and $b_0 = 2.2$: $\hat{y} = 2.2 + 0.6x$, and $\hat{y}(6) = 5.8$. $\text{SS}_{\text{TOT}} = 4 + 0 + 1 + 0 + 1 = 6$ and $\text{SS}_{\text{REG}} = 0.6^2 \cdot 10 = 3.6$, so $R^2 = 0.6$.
:::

```python
def test_cs3341_practice_answers():
    dice = [(a, b) for a in range(1, 7) for b in range(1, 7)]
    given = [d for d in dice if 3 in d]
    assert len(given) == 11 and sum(1 for d in given if sum(d) == 7) == 2
    assert abs(0.12 / 0.155 - 0.774) < 1e-3
    assert abs(0.9 * (1 - 0.2 ** 2) * 0.95 - 0.8208) < 1e-12
    xs, ps = np.array([0, 1, 2]), np.array([0.2, 0.5, 0.3])
    mean = (xs * ps).sum()
    var = (xs ** 2 * ps).sum() - mean ** 2
    assert abs(mean - 1.1) < 1e-12 and abs(var - 0.49) < 1e-12 and abs(sqrt(9 * var) - 2.1) < 1e-12
    p_le1 = sum(comb(12, k) * 0.1 ** k * 0.9 ** (12 - k) for k in range(2))
    assert abs(p_le1 - 0.6590) < 1e-4
    assert abs(0.4 ** 3 - 0.064) < 1e-12
    assert abs(1 - exp(-3) * sum(3 ** k / factorial(k) for k in range(2)) - 0.8009) < 1e-4
    assert abs((1 - 0.998 ** 1000) - (1 - exp(-2))) < 1e-3
    # Q9 with the antiderivatives of c x^2, c x^3 and c x^4 on [0, 2], c = 3/8
    c = 3 / 8
    assert abs(c * 2 ** 3 / 3 - 1) < 1e-12 and abs(1 - c / 3 - 7 / 8) < 1e-12
    e1, e2 = c * 2 ** 4 / 4, c * 2 ** 5 / 5
    assert abs(e1 - 1.5) < 1e-12 and abs(e2 - e1 ** 2 - 0.15) < 1e-12
    assert abs(1 - phi_3341(1.5) - 0.0668) < 1e-4 and abs(1 - phi_3341(1) - 0.1587) < 1e-4
    assert abs(1 - phi_3341(1.9) - 0.0287) < 1e-4
    exact = sum(comb(100, k) for k in range(60, 101)) / 2 ** 100
    assert abs(exact - 0.0284) < 1e-4
    trans = np.array([[0.9, 0.1], [0.4, 0.6]])
    assert abs(np.linalg.matrix_power(trans, 2)[0, 0] - 0.85) < 1e-12
    assert np.allclose(np.array([0.8, 0.2]) @ trans, [0.8, 0.2])
    assert np.allclose(np.linalg.matrix_power(trans, 200)[0], [0.8, 0.2])
    data = [3, 5, 6, 8, 9, 11, 12, 14, 40]
    assert sum(data) / len(data) == 12 and sorted(data)[4] == 9
    q1, q3 = (5 + 6) / 2, (12 + 14) / 2
    assert q3 + 1.5 * (q3 - q1) == 24.25
    assert 1 / np.mean([2, 3, 5, 6]) == 0.25
    lo, hi = 52.3 - 2.131 * 4 / sqrt(16), 52.3 + 2.131 * 4 / sqrt(16)
    assert abs(lo - 50.169) < 1e-3 and abs(hi - 54.431) < 1e-3
    z = (0.54 - 0.5) / sqrt(0.25 / 1000)
    assert 2.52 < z < 2.54 and abs(1 - phi_3341(z) - 0.0057) < 1e-4
    x_r, y_r = np.array([1, 2, 3, 4, 5.0]), np.array([2, 4, 5, 4, 5.0])
    b1, b0 = np.polyfit(x_r, y_r, 1)
    assert abs(b1 - 0.6) < 1e-9 and abs(b0 - 2.2) < 1e-9 and abs(b0 + 6 * b1 - 5.8) < 1e-9
    r2 = np.corrcoef(x_r, y_r)[0, 1] ** 2
    assert abs(r2 - 0.6) < 1e-9
```

## Further reading

- [Introduction to Probability](https://open.umn.edu/opentextbooks/textbooks/21) by Charles Grinstead and J. Laurie Snell (GNU FDL). Free; strong on conditional probability, the central limit theorem and Markov chains.
- [OpenIntro Statistics](https://www.openintro.org/book/os/) by David Diez, Mine Çetinkaya-Rundel and Christopher Barr (CC BY-SA). Free; confidence intervals, hypothesis tests and regression explained with worked examples.
- [Probability Course](https://www.probabilitycourse.com/) by Hossein Pishro-Nik. A free online textbook with every discrete and continuous distribution in this course, random processes and basic statistics.
- [MIT OpenCourseWare 18.05 Introduction to Probability and Statistics](https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/) (CC BY-NC-SA). Free notes, problem sets and exams with solutions at the same level.
- [UT Dallas undergraduate catalog: CS 3341](https://catalog.utdallas.edu/2025/undergraduate/courses/cs3341). The official course description.
