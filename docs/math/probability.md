---
title: "Probability"
description: "Probability from the ground up: conditional probability, Bayes, expectation, variance, joint distributions, the CLT and classic interview puzzles."
---

# Probability

**Probability** is the mathematics of uncertainty: it assigns numbers between 0 and 1 to events and gives rules for combining them. This chapter builds it from the ground up, through conditional probability, Bayes' rule, expectation and variance, and the central limit theorem.

## Where this fits

Probability is the language machine learning is written in. A classifier outputs a probability. A language model is a probability distribution over the next token. Training by "maximum likelihood" means choosing the parameters that make the data most probable. Randomized algorithms (quicksort pivots, hashing, sampling) are analyzed with expected values. And [statistics](./statistics), the next chapter, is probability run backwards: instead of predicting data from a known model, you infer the model from data.

Probability is also a standard interview topic in its own right. Data science, ML and quantitative roles ask short puzzles that test whether you can set up a sample space, condition correctly and use linearity of expectation. This chapter builds the rules from the ground up, then works through the puzzles that come up most.

It leans on the counting tools from [Discrete math and proofs](./discrete-math).

**Course map.** This chapter covers the probability half of CS 3341 (Probability and Statistics in Computer Science and Software Engineering) and the probability review at the start of CS 6313 (Statistical Methods for Data Science). Bayes nets and Markov models, which build on it, are in [the CS 6364 chapter on probabilistic reasoning](../coursework/cs-6364-artificial-intelligence).

## Sample spaces, events and the three axioms

An **experiment** is anything with an uncertain result. The **sample space** $\Omega$ is the set of all possible outcomes. An **event** is a set of outcomes, that is, a subset of $\Omega$.

Roll one die: $\Omega = \{1, 2, 3, 4, 5, 6\}$. The event "the roll is even" is $A = \{2, 4, 6\}$.

A probability function $P$ assigns a number to every event, subject to three rules (Kolmogorov's axioms):

1. $P(A) \ge 0$ for every event $A$.
2. $P(\Omega) = 1$.
3. If $A$ and $B$ cannot both happen ($A \cap B = \emptyset$), then $P(A \cup B) = P(A) + P(B)$.

Everything else follows from these. The rules you will use daily:

| Rule | Formula |
|---|---|
| Complement | $P(\overline{A}) = 1 - P(A)$ |
| Union (inclusion-exclusion) | $P(A \cup B) = P(A) + P(B) - P(A \cap B)$ |
| Subset | if $A \subseteq B$ then $P(A) \le P(B)$ |
| Union bound | $P(A \cup B) \le P(A) + P(B)$ |

### Equally likely outcomes

When every outcome is equally likely, probability reduces to counting:

$$
P(A) = \frac{\lvert A \rvert}{\lvert \Omega \rvert} = \frac{\text{number of favorable outcomes}}{\text{number of possible outcomes}}
$$

**Worked example.** Roll two dice. What is the probability the sum is 7? The sample space has $6 \times 6 = 36$ equally likely ordered pairs. Six of them sum to 7: $(1,6), (2,5), (3,4), (4,3), (5,2), (6,1)$. So $P(\text{sum} = 7) = 6/36 = 1/6$.

The most common mistake here is using a sample space whose outcomes are **not** equally likely. The 11 possible sums $2, \ldots, 12$ are a valid sample space, but they are not equally likely, so "1 out of 11" is wrong.

**The complement trick.** "At least one" is almost always easier as one minus "none". The probability of at least one six in four rolls is $1 - (5/6)^4 \approx 0.518$.

```python
from fractions import Fraction
from itertools import product

rolls = list(product(range(1, 7), repeat=2))
assert Fraction(sum(1 for a, b in rolls if a + b == 7), len(rolls)) == Fraction(1, 6)

four = list(product(range(1, 7), repeat=4))
at_least_one_six = Fraction(sum(1 for r in four if 6 in r), len(four))
assert at_least_one_six == 1 - Fraction(5, 6) ** 4
assert abs(float(at_least_one_six) - 0.518) < 0.001
```

## Conditional probability

Often you learn something partway through. The probability of $A$ **given** that $B$ happened is

$$
P(A \mid B) = \frac{P(A \cap B)}{P(B)} \qquad (P(B) > 0).
$$

**Intuition first.** Learning that $B$ happened throws away every outcome outside $B$. The world is now $B$. Inside that smaller world, the outcomes where $A$ also happens are $A \cap B$. So the new probability of $A$ is the share of $B$ that is also in $A$. Dividing by $P(B)$ is just rescaling so the probabilities inside the new world add up to 1 again.

**Worked example.** Roll a die. Given that the roll is even, what is the probability it is at least 4? Here $B = \{2, 4, 6\}$ and $A \cap B = \{4, 6\}$, so $P(A \mid B) = \frac{2/6}{3/6} = \frac{2}{3}$.

Rearranging the definition gives the **multiplication rule**:

$$
P(A \cap B) = P(A \mid B) \, P(B) = P(B \mid A) \, P(A)
$$

It chains: $P(A \cap B \cap C) = P(A) \, P(B \mid A) \, P(C \mid A \cap B)$. For example, the probability of drawing two aces in a row from a deck without replacement is $\frac{4}{52} \cdot \frac{3}{51} = \frac{1}{221}$.

### Independence

$A$ and $B$ are **independent** when knowing one tells you nothing about the other:

$$
P(A \cap B) = P(A) \, P(B), \qquad \text{equivalently} \quad P(A \mid B) = P(A).
$$

Two coin flips are independent. Two cards drawn without replacement are not.

Independence is not the same as being mutually exclusive. In fact the two are nearly opposites: if $A$ and $B$ are mutually exclusive and $A$ happens, you know for certain that $B$ did not, which is as dependent as it gets.

### The law of total probability

If $B_1, B_2, \ldots, B_n$ split the sample space into non-overlapping cases that cover everything (a **partition**), then

$$
P(A) = \sum_{i=1}^{n} P(A \mid B_i) \, P(B_i).
$$

This is "solve it case by case, then take the weighted average". It is the workhorse of probability puzzles: pick the thing you wish you knew, condition on it, and average.

## Bayes' theorem

You usually know how likely the evidence is under each hypothesis ("if the disease is present, the test is positive 95% of the time"). What you want is the reverse: how likely the hypothesis is given the evidence. **Bayes' theorem** reverses the direction of a conditional probability:

$$
P(H \mid E) = \frac{P(E \mid H) \, P(H)}{P(E)}
$$

**Why it holds.** It is the multiplication rule written two ways. The probability that both $H$ and $E$ happen can be computed starting from either one:

$$
P(H \mid E) \, P(E) = P(H \cap E) = P(E \mid H) \, P(H).
$$

Divide both ends by $P(E)$ and you have the theorem. There is nothing more to the proof than that. The content is in how you use it.

The names for the pieces:

- $P(H)$ is the **prior**: how likely the hypothesis $H$ was before seeing evidence.
- $P(E \mid H)$ is the **likelihood**: how probable the evidence is if $H$ is true.
- $P(H \mid E)$ is the **posterior**: how likely $H$ is after seeing the evidence.
- $P(E)$ is the **evidence**, usually expanded with the law of total probability: $P(E) = P(E \mid H) P(H) + P(E \mid \overline{H}) P(\overline{H})$.

### Worked example: the medical test

A disease affects 1% of a population. A test detects it 95% of the time when it is present (sensitivity) and gives a false positive 5% of the time when it is absent. You test positive. What is the probability you have the disease?

Most people answer "about 95%". The real answer is about 16%.

$$
\begin{aligned}
P(D \mid +) &= \frac{P(+ \mid D) \, P(D)}{P(+ \mid D) \, P(D) + P(+ \mid \overline{D}) \, P(\overline{D})} \\[4pt]
            &= \frac{0.95 \times 0.01}{0.95 \times 0.01 + 0.05 \times 0.99} \\[4pt]
            &= \frac{0.0095}{0.0590} \approx 0.161
\end{aligned}
$$

The easiest way to see it is to imagine 10,000 people instead of probabilities:

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 520 230" width="520" role="img" aria-label="Tree of 10,000 people: 100 have the disease of whom 95 test positive; 9,900 do not, of whom 495 test positive. Of 590 positives, 95 are true positives.">
  <defs><marker id="pr-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.4">
    <rect x="190" y="10" width="140" height="34" rx="4"/>
    <rect x="50" y="90" width="150" height="34" rx="4"/>
    <rect x="320" y="90" width="150" height="34" rx="4"/>
    <rect x="10" y="176" width="110" height="40" rx="4" stroke-width="2.6"/>
    <rect x="135" y="176" width="110" height="40" rx="4"/>
    <rect x="275" y="176" width="110" height="40" rx="4" stroke-width="2.6"/>
    <rect x="400" y="176" width="110" height="40" rx="4"/>
    <path d="M235 44 L135 88" marker-end="url(#pr-arr)"/>
    <path d="M285 44 L385 88" marker-end="url(#pr-arr)"/>
    <path d="M100 124 L70 174" marker-end="url(#pr-arr)"/>
    <path d="M150 124 L185 174" marker-end="url(#pr-arr)"/>
    <path d="M370 124 L335 174" marker-end="url(#pr-arr)"/>
    <path d="M420 124 L450 174" marker-end="url(#pr-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="260" y="32">10,000 people</text>
    <text x="125" y="112">100 have disease</text>
    <text x="395" y="112">9,900 healthy</text>
    <text x="65" y="193">95 test +</text>
    <text x="65" y="209" font-size="11">true positives</text>
    <text x="190" y="193">5 test −</text>
    <text x="190" y="209" font-size="11">missed</text>
    <text x="330" y="193">495 test +</text>
    <text x="330" y="209" font-size="11">false positives</text>
    <text x="455" y="193">9,405 test −</text>
    <text x="455" y="209" font-size="11">correctly clear</text>
    <text x="150" y="70" font-size="11">1%</text>
    <text x="370" y="70" font-size="11">99%</text>
  </g>
</svg>
</div>
<figcaption>Of the 95 + 495 = 590 people who test positive (thick boxes), only 95 have the disease: 95 / 590 ≈ 16%. The healthy group is so much larger that its 5% false positives outnumber the true positives.</figcaption>
</figure>

The lesson is the **base rate**: when the condition is rare, even an accurate test produces mostly false positives. The same arithmetic governs spam filters, fraud detection and any classifier on imbalanced data, and it is why precision and recall exist as separate metrics (see [Evaluation metrics](../ml/evaluation-metrics)).

```python
def posterior(prior, sensitivity, false_positive_rate):
    evidence = sensitivity * prior + false_positive_rate * (1 - prior)
    return sensitivity * prior / evidence


assert abs(posterior(0.01, 0.95, 0.05) - 95 / 590) < 1e-12
assert round(posterior(0.01, 0.95, 0.05), 3) == 0.161

# A second positive test (independent given disease status): yesterday's posterior is today's prior.
assert round(posterior(posterior(0.01, 0.95, 0.05), 0.95, 0.05), 3) == 0.785
```

The last line shows Bayesian updating: after one positive test the probability is 16%, and after a second independent positive test it rises to about 78%.

### Bayes in odds form

A faster way to do these in your head: work with odds instead of probabilities.

$$
\underbrace{\frac{P(H \mid E)}{P(\overline{H} \mid E)}}_{\text{posterior odds}}
= \underbrace{\frac{P(H)}{P(\overline{H})}}_{\text{prior odds}}
\times \underbrace{\frac{P(E \mid H)}{P(E \mid \overline{H})}}_{\text{likelihood ratio}}
$$

In the medical test the prior odds are $1 : 99$ and a positive result is $0.95 / 0.05 = 19$ times more likely for a sick person, so the posterior odds are $19 : 99$, which is $19 / 118 \approx 0.161$. A second positive multiplies by 19 again: $361 : 99$, or $0.785$. Each independent piece of evidence multiplies the odds by its likelihood ratio.

**Worked example: the loaded die.** A bag holds 100 dice. 99 are fair and one has a six on every face. You pick a die at random, roll it three times and see three sixes. How likely is it that you hold the loaded die? Prior odds are $1 : 99$. Three sixes have probability 1 for the loaded die and $(1/6)^3 = 1/216$ for a fair one, a likelihood ratio of 216. Posterior odds are $216 : 99$, so the probability is $216 / 315 \approx 0.686$. Strong evidence, but the 99-to-1 prior still leaves real doubt.

```python
assert Fraction(216, 216 + 99) == Fraction(1 * 1, 1 * 1 + 99 * Fraction(1, 216))
assert round(216 / 315, 3) == 0.686
assert abs(19 / 118 - posterior(0.01, 0.95, 0.05)) < 1e-12
```

## Random variables

A **random variable** is a number determined by the outcome of an experiment. Formally it is a function from the sample space to the real numbers. "The sum of two dice" is a random variable $X$ that maps the outcome $(3, 4)$ to 7.

- A **discrete** random variable takes countable values. It is described by a **probability mass function** (PMF) $p(x) = P(X = x)$, with $\sum_x p(x) = 1$.
- A **continuous** random variable takes values in a range. It is described by a **probability density function** (PDF) $f(x)$, where probabilities are areas: $P(a \le X \le b) = \int_a^b f(x) \, dx$ and the total area is 1.
- Both have a **cumulative distribution function** (CDF) $F(x) = P(X \le x)$.

For a continuous variable, the probability of any exact value is zero, and a density can be larger than 1 (it is a height, not a probability). Only areas under it are probabilities.

## Expectation

The **expected value** (or mean) of a random variable is the average of its values weighted by probability:

$$
E[X] = \sum_x x \, p(x) \quad \text{(discrete)}
\qquad
E[X] = \int_{-\infty}^{\infty} x \, f(x) \, dx \quad \text{(continuous)}
$$

It is the long-run average over many repetitions, not a value you should expect to see. For one fair die,

$$
E[X] = \frac{1 + 2 + 3 + 4 + 5 + 6}{6} = 3.5,
$$

which no die can show.

To get the expectation of a function of $X$, weight the function's values the same way: $E[g(X)] = \sum_x g(x) \, p(x)$. In general $E[g(X)] \ne g(E[X])$. For a die, $E[X^2] = \frac{91}{6} \approx 15.17$, while $(E[X])^2 = 12.25$.

### Linearity of expectation

For any random variables $X$ and $Y$ and constants $a, b$:

$$
E[aX + bY] = a \, E[X] + b \, E[Y]
$$

**Why it holds.** Write the expectation of the sum over the joint distribution and split the sum:

$$
\begin{aligned}
E[X + Y] &= \sum_{x} \sum_{y} (x + y) \, p(x, y) \\
         &= \sum_{x} x \sum_{y} p(x, y) + \sum_{y} y \sum_{x} p(x, y) \\
         &= \sum_{x} x \, p(x) + \sum_{y} y \, p(y) = E[X] + E[Y]
\end{aligned}
$$

Nowhere did the proof need $p(x, y)$ to factor, so no independence is required.

This holds **whether or not $X$ and $Y$ are independent**. That is what makes it the most useful tool in the chapter: you can break a complicated count into simple pieces, find each piece's expectation separately, and add, even when the pieces depend on each other in complicated ways.

The standard technique is **indicator variables**. An indicator $I_A$ is 1 if event $A$ happens and 0 otherwise, so $E[I_A] = P(A)$. Write the quantity you want as a sum of indicators.

**Worked example: hat check.** $n$ people hand in their hats and get them back in a uniformly random order. What is the expected number of people who get their own hat? Let $I_i$ indicate that person $i$ gets their own hat. Each person is equally likely to get any of the $n$ hats, so $E[I_i] = 1/n$. The number of matches is $I_1 + \cdots + I_n$, and

$$
E[\text{matches}] = \sum_{i=1}^{n} E[I_i] = n \cdot \frac{1}{n} = 1.
$$

The answer is 1 for every $n$. The indicators are not independent (if everyone else gets their own hat, so do you), and it did not matter.

The same trick gives the expected number of heads in $n$ flips ($n/2$), the expected number of collisions when hashing $n$ keys into $m$ buckets ($\binom{n}{2} \cdot \frac{1}{m}$ colliding pairs), and the expected number of comparisons in randomized quicksort.

```python
from itertools import permutations

n = 6
perms = list(permutations(range(n)))
fixed_points = Fraction(sum(sum(1 for i, x in enumerate(p) if i == x) for p in perms), len(perms))
assert fixed_points == 1          # exactly 1, averaged over all 720 orderings

die = range(1, 7)
mean = Fraction(sum(die), 6)
second_moment = Fraction(sum(x * x for x in die), 6)
assert mean == Fraction(7, 2) and second_moment == Fraction(91, 6)
```

## Variance and standard deviation

Expectation says where a distribution is centered. **Variance** says how spread out it is: the expected squared distance from the mean.

$$
\operatorname{Var}(X) = E\big[(X - \mu)^2\big] = E[X^2] - (E[X])^2, \qquad \mu = E[X]
$$

The second form comes from expanding the square and using linearity (remember $\mu$ is a constant):

$$
\begin{aligned}
E\big[(X - \mu)^2\big] &= E[X^2 - 2\mu X + \mu^2] \\
                        &= E[X^2] - 2\mu \, E[X] + \mu^2 \\
                        &= E[X^2] - \mu^2
\end{aligned}
$$

It is usually the easier one to compute. Why square the distance instead of taking the absolute value? Squares are smooth, which makes the algebra and calculus work out, and they make variances of independent variables add. The **standard deviation** $\sigma = \sqrt{\operatorname{Var}(X)}$ is in the same units as $X$.

For a die: $\operatorname{Var}(X) = \frac{91}{6} - \left(\frac{7}{2}\right)^2 = \frac{35}{12} \approx 2.92$, so $\sigma \approx 1.71$.

Rules for variance:

$$
\begin{aligned}
\operatorname{Var}(aX + b) &= a^2 \operatorname{Var}(X) \\
\operatorname{Var}(X + Y) &= \operatorname{Var}(X) + \operatorname{Var}(Y) + 2 \operatorname{Cov}(X, Y) \\
\operatorname{Var}(X + Y) &= \operatorname{Var}(X) + \operatorname{Var}(Y) \quad \text{if } X, Y \text{ are independent}
\end{aligned}
$$

Shifting by a constant does not change the spread. Scaling by $a$ scales the variance by $a^2$. Unlike expectation, variances only add when the covariance term is zero.

**The most important consequence.** If $X_1, \ldots, X_n$ are independent with the same variance $\sigma^2$, their average $\bar{X}$ has

$$
\operatorname{Var}(\bar{X}) = \operatorname{Var}\!\left(\frac{1}{n} \sum_{i=1}^{n} X_i\right) = \frac{1}{n^2} \cdot n \sigma^2 = \frac{\sigma^2}{n},
\qquad \text{so} \quad \operatorname{sd}(\bar{X}) = \frac{\sigma}{\sqrt{n}}.
$$

Averaging $n$ independent measurements cuts the noise by a factor of $\sqrt{n}$. To halve the error you need four times the data. This one formula is behind confidence intervals, A/B test sample sizes, mini-batch gradient noise and the benefit of ensembling.

## Joint distributions, covariance and correlation

One random variable is described by a distribution. Two random variables need more than their two separate distributions, because those say nothing about how the variables move **together**. That information lives in the **joint distribution**.

| | Discrete | Continuous |
|---|---|---|
| Joint | $p(x, y) = P(X = x, Y = y)$ | density $f(x, y)$; probabilities are volumes under it |
| Marginal of $X$ | $p_X(x) = \sum_y p(x, y)$ | $f_X(x) = \int f(x, y) \, dy$ |
| Conditional | $p(y \mid x) = \dfrac{p(x, y)}{p_X(x)}$ | $f(y \mid x) = \dfrac{f(x, y)}{f_X(x)}$ |
| Independence | $p(x, y) = p_X(x) \, p_Y(y)$ | $f(x, y) = f_X(x) \, f_Y(y)$ |

The **marginal** is what you get when you ignore the other variable: sum (or integrate) it out. The name comes from writing the totals in the margins of a table. The joint CDF is $F(x, y) = P(X \le x, Y \le y)$, and for continuous variables the joint density is its mixed partial derivative, $f(x, y) = \frac{\partial^2 F}{\partial x \, \partial y}$.

**Worked example.** Flip a fair coin twice. Let $X$ be 1 if the first flip is heads (else 0) and $Y$ the total number of heads. The four equally likely outcomes TT, TH, HT, HH give this joint table:

| | $Y = 0$ | $Y = 1$ | $Y = 2$ | marginal of $X$ |
|---|---|---|---|---|
| $X = 0$ | $\frac14$ | $\frac14$ | $0$ | $\frac12$ |
| $X = 1$ | $0$ | $\frac14$ | $\frac14$ | $\frac12$ |
| **marginal of $Y$** | $\frac14$ | $\frac12$ | $\frac14$ | $1$ |

$X$ and $Y$ are not independent: $p(0, 2) = 0$ but $p_X(0) \, p_Y(2) = \frac18$. The conditional distribution of $Y$ given $X = 1$ is the $X = 1$ row divided by its total: $0, \frac12, \frac12$.

### Covariance

**Covariance** measures whether two variables tend to be above their means at the same time:

$$
\operatorname{Cov}(X, Y) = E\big[(X - \mu_X)(Y - \mu_Y)\big] = E[XY] - E[X] \, E[Y]
$$

When $X$ is above its mean and $Y$ tends to be above its mean too, the product inside is mostly positive and so is the covariance. If they tend to move in opposite directions it is negative.

In the coin example, $E[X] = \frac12$, $E[Y] = 1$ and $E[XY] = 1 \cdot 1 \cdot \frac14 + 1 \cdot 2 \cdot \frac14 = \frac34$, so $\operatorname{Cov}(X, Y) = \frac34 - \frac12 = \frac14$: a heads on the first flip goes with a larger total, as it should.

Properties worth knowing:

- $\operatorname{Cov}(X, X) = \operatorname{Var}(X)$. Variance is the covariance of a variable with itself.
- **Symmetry:** $\operatorname{Cov}(X, Y) = \operatorname{Cov}(Y, X)$.
- **Bilinearity:** $\operatorname{Cov}(aX_1 + bX_2, \, Y) = a \operatorname{Cov}(X_1, Y) + b \operatorname{Cov}(X_2, Y)$. Covariance behaves like a product.
- **Independent variables have zero covariance**, because independence gives $E[XY] = E[X] \, E[Y]$.

Bilinearity explains the variance-of-a-sum rule. Treat $\operatorname{Var}(X + Y)$ as $\operatorname{Cov}(X + Y, X + Y)$ and expand it like $(x + y)^2$:

$$
\begin{aligned}
\operatorname{Var}(X + Y) &= \operatorname{Cov}(X, X) + 2 \operatorname{Cov}(X, Y) + \operatorname{Cov}(Y, Y) \\
                          &= \operatorname{Var}(X) + \operatorname{Var}(Y) + 2 \operatorname{Cov}(X, Y)
\end{aligned}
$$

It also gives a shortcut for the coin example. With $X_1, X_2$ the two flips, $Y = X_1 + X_2$, so $\operatorname{Cov}(X_1, X_1 + X_2) = \operatorname{Var}(X_1) + \operatorname{Cov}(X_1, X_2) = \frac14 + 0$.

For many variables, the covariances are collected in the **covariance matrix** $\Sigma$ with entries $\Sigma_{ij} = \operatorname{Cov}(X_i, X_j)$. Its diagonal holds the variances. It is the object that PCA takes apart in the [linear algebra chapter](./linear-algebra).

### Correlation

The size of a covariance depends on units (measure height in centimeters instead of meters and it grows 100 times), so it is rescaled to the **correlation coefficient**, which is unit-free and always between $-1$ and $1$:

$$
\rho(X, Y) = \frac{\operatorname{Cov}(X, Y)}{\sigma_X \, \sigma_Y}
$$

$\rho = \pm 1$ means the points lie exactly on a line. In the coin example $\rho = \frac{1/4}{\sqrt{1/4} \sqrt{1/2}} \approx 0.707$.

Independent variables are uncorrelated. **The reverse is false**: correlation only detects **linear** relationships. If $X$ is uniform on $\{-1, 0, 1\}$ and $Y = X^2$, then $Y$ is completely determined by $X$, yet $\operatorname{Cov}(X, Y) = E[X^3] - E[X] \, E[X^2] = 0 - 0 = 0$.

### Conditional expectation

$E[X \mid Y = y]$ is the mean of $X$ computed from the conditional distribution. Averaging it over the values of $Y$ recovers the overall mean. This is the **law of total expectation**, the expectation version of the law of total probability:

$$
E[X] = \sum_{y} E[X \mid Y = y] \, P(Y = y)
$$

It is how the "expected number of flips" puzzles below are solved: condition on what happens first.

```python
joint = {(0, 0): Fraction(1, 4), (0, 1): Fraction(1, 4), (1, 1): Fraction(1, 4), (1, 2): Fraction(1, 4)}


def expect(g):
    return sum(g(x, y) * pr for (x, y), pr in joint.items())


cov = expect(lambda x, y: x * y) - expect(lambda x, y: x) * expect(lambda x, y: y)
var_x = expect(lambda x, y: x * x) - expect(lambda x, y: x) ** 2
var_y = expect(lambda x, y: y * y) - expect(lambda x, y: y) ** 2
assert (cov, var_x, var_y) == (Fraction(1, 4), Fraction(1, 4), Fraction(1, 2))
assert round(float(cov) / float(var_x * var_y) ** 0.5, 3) == 0.707

# Zero covariance without independence: Y = X^2 with X uniform on {-1, 0, 1}.
xs = [-1, 0, 1]
e_x = Fraction(sum(xs), 3)
e_y = Fraction(sum(x * x for x in xs), 3)
e_xy = Fraction(sum(x * x * x for x in xs), 3)
assert e_xy - e_x * e_y == 0
```

## The distributions worth memorizing

| Distribution | What it models | PMF or PDF | Mean, variance |
|---|---|---|---|
| Bernoulli($p$) | one yes/no trial | $P(X{=}1) = p$ | $p$, $\;p(1-p)$ |
| Binomial($n, p$) | successes in $n$ independent trials | $\binom{n}{k} p^k (1-p)^{n-k}$ | $np$, $\;np(1-p)$ |
| Geometric($p$) | trials until the first success | $(1-p)^{k-1} p$ | $\dfrac{1}{p}$, $\;\dfrac{1-p}{p^2}$ |
| Poisson($\lambda$) | events in a fixed interval at average rate $\lambda$ | $\dfrac{\lambda^k e^{-\lambda}}{k!}$ | $\lambda$, $\;\lambda$ |
| Uniform($a, b$) | any value in a range, equally likely | $\dfrac{1}{b-a}$ | $\dfrac{a+b}{2}$, $\;\dfrac{(b-a)^2}{12}$ |
| Exponential($\lambda$) | waiting time between Poisson events | $\lambda e^{-\lambda x}$ | $\dfrac{1}{\lambda}$, $\;\dfrac{1}{\lambda^2}$ |
| Normal($\mu, \sigma^2$) | sums and averages of many small effects | see below | $\mu$, $\;\sigma^2$ |

[Probability distributions](./distributions) covers each of these families in depth, along with many more (gamma, beta, log-normal, t, chi-square, the multivariate normal and others) and a map of how they relate.

How they connect:

- A **binomial** is a sum of $n$ independent Bernoullis. That is why its mean is $np$ (linearity) and its variance is $np(1-p)$ (independent variances add).
- The **geometric** distribution answers "how long until it works?". If each attempt succeeds with probability $p$, you need $1/p$ attempts on average. It is **memoryless**: having failed 10 times does not make success any closer.
- A **Poisson** is the limit of a binomial with many trials and a small success probability, with $\lambda = np$. It models counts such as requests per second or typos per page.
- The **exponential** is the continuous counterpart of the geometric and is also memoryless. If events arrive as a Poisson process with rate $\lambda$ (the count in any window of length $t$ is Poisson with mean $\lambda t$), the gaps between consecutive events are independent Exponential($\lambda$) variables.

**Why the geometric is memoryless.** Needing more than $k$ trials means the first $k$ all failed, so $P(X > k) = (1-p)^k$. Then

$$
P(X > s + t \mid X > s) = \frac{P(X > s + t)}{P(X > s)} = \frac{(1-p)^{s+t}}{(1-p)^{s}} = (1-p)^t = P(X > t).
$$

Given that you have already failed $s$ times, the remaining wait has the same distribution as a fresh start. The exponential satisfies the same identity with $P(X > t) = e^{-\lambda t}$. These are the only memoryless distributions (discrete and continuous respectively).

### The normal distribution

The normal (Gaussian) density is the bell curve:

$$
f(x) = \frac{1}{\sigma \sqrt{2\pi}} \exp\!\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)
$$

Any normal variable can be standardized to a **z-score** $Z = \frac{X - \mu}{\sigma}$, which follows the standard normal with mean 0 and variance 1. The z-score says how many standard deviations a value is from the mean.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 520 215" width="520" role="img" aria-label="Bell curve with bands showing that 68 percent of the area is within one standard deviation of the mean, 95 percent within two and 99.7 percent within three">
  <g fill="none" stroke="currentColor">
    <polyline stroke-width="1.8" points="40,169.9 46,169.9 51,169.9 56,169.8 62,169.8 68,169.7 73,169.5 78,169.4 84,169.1 90,168.8 95,168.3 100,167.8 106,167.0 111,166.1 117,164.9 122,163.4 128,161.6 134,159.3 139,156.7 144,153.5 150,149.7 156,145.3 161,140.3 166,134.6 172,128.3 178,121.3 183,113.7 188,105.6 194,97.0 200,88.1 205,79.0 210,70.0 216,61.1 222,52.6 227,44.7 232,37.6 238,31.5 244,26.6 249,23.0 255,20.7 260,20.0 266,20.7 271,23.0 276,26.6 282,31.5 288,37.6 293,44.7 298,52.6 304,61.1 310,70.0 315,79.0 321,88.1 326,97.0 332,105.6 337,113.7 342,121.3 348,128.3 354,134.6 359,140.3 364,145.3 370,149.7 376,153.5 381,156.7 387,159.3 392,161.6 398,163.4 403,164.9 408,166.1 414,167.0 420,167.8 425,168.3 431,168.8 436,169.1 442,169.4 447,169.5 452,169.7 458,169.8 464,169.8 469,169.9 474,169.9 480,169.9"/>
    <path stroke-width="1" d="M40 170 L480 170"/>
    <path stroke-width="1" stroke-dasharray="4 3" d="M205 79 L205 170 M315 79 L315 170 M150 150 L150 170 M370 150 L370 170 M95 168 L95 176 M425 168 L425 176 M260 20 L260 170"/>
    <path stroke-width="1" d="M205 112 L315 112 M150 140 L205 140 M315 140 L370 140"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="260" y="107">68%</text>
    <text x="178" y="136">95%</text>
    <text x="342" y="136">in total</text>
    <text x="95" y="190">μ − 3σ</text>
    <text x="150" y="190">μ − 2σ</text>
    <text x="205" y="190">μ − σ</text>
    <text x="260" y="190">μ</text>
    <text x="315" y="190">μ + σ</text>
    <text x="370" y="190">μ + 2σ</text>
    <text x="425" y="190">μ + 3σ</text>
    <text x="260" y="208">99.7% of the area lies between μ − 3σ and μ + 3σ</text>
  </g>
</svg>
</div>
<figcaption>The 68-95-99.7 rule for a normal distribution. About 68% of values fall within one standard deviation of the mean, 95% within two (more exactly 1.96) and 99.7% within three.</figcaption>
</figure>

```python
from statistics import NormalDist

Z = NormalDist()                                   # standard normal
assert round(Z.cdf(1) - Z.cdf(-1), 3) == 0.683
assert round(Z.cdf(2) - Z.cdf(-2), 3) == 0.954
assert round(Z.cdf(3) - Z.cdf(-3), 4) == 0.9973
assert round(Z.inv_cdf(0.975), 2) == 1.96          # the number behind "95% confidence"
```

## Functions of random variables

If $X$ is random then so is $Y = g(X)$. Getting the **mean** of $Y$ is easy: $E[g(X)] = \sum_x g(x) \, p(x)$, no new distribution needed. Getting the **distribution** of $Y$ takes one more idea.

### The CDF method

For a continuous $X$, do not try to transform the density directly. Transform the CDF, which is a plain probability, and differentiate at the end.

**Worked example.** Let $X$ be Uniform(0, 1) and $Y = X^2$. For $0 \le y \le 1$:

$$
F_Y(y) = P(X^2 \le y) = P(X \le \sqrt{y}) = \sqrt{y},
\qquad
f_Y(y) = \frac{d}{dy} \sqrt{y} = \frac{1}{2\sqrt{y}}.
$$

Squaring pushes numbers in $(0, 1)$ toward 0, and the density shows it: it is large near 0. Check with the mean: $E[Y] = \int_0^1 x^2 \, dx = \frac13$, which is larger than $(E[X])^2 = \frac14$. The gap $\frac13 - \frac14 = \frac1{12}$ is exactly the variance of $X$.

In general, for a strictly increasing $g$, $F_Y(y) = F_X(g^{-1}(y))$, and differentiating with the chain rule gives the **change of variables** formula (the absolute value makes it work for decreasing $g$ too):

$$
f_Y(y) = f_X\big(g^{-1}(y)\big) \, \left\lvert \frac{d}{dy} g^{-1}(y) \right\rvert
$$

The extra derivative factor is there because $g$ stretches some regions and squeezes others, and density is probability **per unit length**.

### Maximum and minimum

The CDF method makes order statistics easy. Let $M$ be the largest of $n$ independent Uniform(0, 1) draws. The maximum is at most $m$ exactly when **every** draw is at most $m$:

$$
F_M(m) = P(\text{all } X_i \le m) = m^n,
\qquad f_M(m) = n \, m^{n-1},
\qquad E[M] = \int_0^1 m \cdot n \, m^{n-1} \, dm = \frac{n}{n+1}.
$$

For the minimum, use the complement: the minimum exceeds $m$ exactly when every draw does, so $P(\min > m) = (1 - m)^n$ and $E[\min] = \frac{1}{n+1}$. A helpful picture: $n$ random points cut the interval into $n + 1$ pieces that each have expected length $\frac{1}{n+1}$.

### Sums of independent variables

The distribution of $X + Y$ for independent $X$ and $Y$ is found by adding up every way to split the total. This operation is called **convolution**:

$$
P(X + Y = s) = \sum_{x} P(X = x) \, P(Y = s - x)
$$

For two dice this produces the familiar triangle: one way to make 2, six ways to make 7, one way to make 12. Convolving a distribution with itself over and over smooths it into a bell shape, which is the central limit theorem in the next section. Some families are closed under addition: a sum of independent normals is normal (means and variances add), and a sum of independent Poissons is Poisson (rates add).

```python
import random
from collections import Counter

rng = random.Random(7)
N = 100_000

squares = [rng.random() ** 2 for _ in range(N)]
assert abs(sum(squares) / N - 1 / 3) < 0.005
assert abs(sum(1 for y in squares if y <= 0.25) / N - 0.25 ** 0.5) < 0.01     # F_Y(y) = sqrt(y)

n_draws = 4
maxima = [max(rng.random() for _ in range(n_draws)) for _ in range(N)]
minima = [min(rng.random() for _ in range(n_draws)) for _ in range(N)]
assert abs(sum(maxima) / N - n_draws / (n_draws + 1)) < 0.005
assert abs(sum(minima) / N - 1 / (n_draws + 1)) < 0.005

# Convolution of two dice.
die_pmf = {face: Fraction(1, 6) for face in range(1, 7)}
total_pmf = Counter()
for a, pa in die_pmf.items():
    for b, pb in die_pmf.items():
        total_pmf[a + b] += pa * pb
assert total_pmf[2] == Fraction(1, 36) and total_pmf[7] == Fraction(6, 36) and total_pmf[12] == Fraction(1, 36)
```

## The law of large numbers and the central limit theorem

Two theorems explain why averages are so well behaved. Let $X_1, X_2, \ldots$ be independent draws from the same distribution with mean $\mu$ and variance $\sigma^2$, and let $\bar{X}_n$ be the average of the first $n$.

**Law of large numbers (LLN).** As $n$ grows, $\bar{X}_n$ converges to $\mu$. The sample average approaches the true mean. This is what justifies estimating a probability by simulation, and estimating a model's true error from a test set.

**Central limit theorem (CLT).** For large $n$, the distribution of $\bar{X}_n$ is approximately normal, **whatever the shape of the original distribution**:

$$
\bar{X}_n \;\approx\; \text{Normal}\!\left(\mu, \; \frac{\sigma^2}{n}\right)
\qquad \text{equivalently} \qquad
\frac{\bar{X}_n - \mu}{\sigma / \sqrt{n}} \;\approx\; \text{Normal}(0, 1)
$$

**Why the CLT matters.** Without it, saying anything about the error of an average would require knowing the full distribution of the data, which you almost never do. With it, you only need two numbers, the mean and the standard deviation, because the average of many independent draws forgets everything else about where it came from. Every "plus or minus" on a poll, every A/B test verdict and every error bar on a benchmark score leans on this.

**Why it is plausible.** Adding independent variables convolves their distributions, and repeated convolution smooths any starting shape toward the same bell. Variances add, so the sum of $n$ draws has standard deviation $\sigma\sqrt{n}$, and dividing by $n$ to get the average leaves $\sigma / \sqrt{n}$. (A full proof uses moment generating or characteristic functions and is in the references.)

The LLN says where the average goes. The CLT says how far from $\mu$ it typically is on the way there (about $\sigma / \sqrt{n}$) and what shape the error has (a bell). This is the reason the normal distribution appears everywhere, and the reason the next chapter can build confidence intervals with the number 1.96 without knowing the distribution of the data.

Limits to keep in mind: the CLT needs finite variance, the samples must be independent (or nearly so), and "large $n$" depends on how skewed the original distribution is. A common rule of thumb is $n \ge 30$, but heavily skewed data needs more.

```python
import random
import statistics

rng = random.Random(0)

# Averages of n = 30 uniform(0, 1) draws: mean 1/2, sd = sqrt((1/12) / 30) ~ 0.0527.
n, trials = 30, 20_000
means = [sum(rng.random() for _ in range(n)) / n for _ in range(trials)]
sd_theory = (1 / 12 / n) ** 0.5
assert abs(statistics.fmean(means) - 0.5) < 0.002
assert abs(statistics.pstdev(means) - sd_theory) < 0.002

# CLT: about 95% of the averages land within 1.96 standard deviations of the mean,
# even though a single uniform draw looks nothing like a bell curve.
inside = sum(1 for m in means if abs(m - 0.5) <= 1.96 * sd_theory) / trials
assert abs(inside - 0.95) < 0.01
```

### Two useful inequalities

When you know only the mean, or the mean and variance, you can still bound tail probabilities:

- **Markov.** For a non-negative $X$ and $a > 0$: $P(X \ge a) \le \dfrac{E[X]}{a}$.
- **Chebyshev.** For any $X$ and $k > 0$: $P(\lvert X - \mu \rvert \ge k\sigma) \le \dfrac{1}{k^2}$.

Chebyshev says at most a quarter of any distribution lies two or more standard deviations from its mean. For a normal distribution the true figure is about 5%, so these bounds are loose, but they need no assumptions. The [next section](#concentration-markov-chebyshev-and-hoeffding) proves both and adds a far sharper bound for averages.

## Concentration: Markov, Chebyshev and Hoeffding

The CLT says an average is *approximately* normal for *large* $n$. Neither word is a guarantee. A **concentration inequality** is a guarantee: an upper bound on the probability that a random quantity lands far from its mean, valid for every $n$ and every distribution that meets its conditions. The three below form a ladder. Each assumes more than the one before and returns a much smaller bound. The previous section stated the first two; here are their proofs, and the rung that most of machine learning theory stands on.

**Markov: only the mean.** Take $X \ge 0$ and $a > 0$. The variable $a \cdot \mathbf{1}[X \ge a]$ equals $a$ when $X \ge a$ and 0 otherwise, so it never exceeds $X$. Take expectations of both sides:

$$
a \, P(X \ge a) \le E[X]
\qquad\Longrightarrow\qquad
P(X \ge a) \le \frac{E[X]}{a}
$$

If the mean response time is 100 ms, at most 10% of requests can take a second or longer, whatever the distribution. Otherwise those requests alone would push the mean above 100 ms.

**Chebyshev: Markov on the squared deviation.** $(X - \mu)^2$ is non-negative with mean $\sigma^2$, and $\lvert X - \mu \rvert \ge t$ is the same event as $(X - \mu)^2 \ge t^2$. Markov gives

$$
P(\lvert X - \mu \rvert \ge t) \le \frac{\sigma^2}{t^2}
$$

Apply it to an average of $n$ independent draws, whose variance is $\sigma^2 / n$, and you get $P(\lvert \bar{X}_n - \mu \rvert \ge t) \le \sigma^2 / (n t^2)$. The right side goes to 0 as $n$ grows, which is a complete proof of the law of large numbers for variables with finite variance.

**Why these two are loose.** Each uses one number about the distribution and must hold for the worst distribution with that number. Markov is exact only for a variable that sits at 0 or at $a$. Chebyshev's bound for an average shrinks like $1/n$, while the CLT says the true tail shrinks like $e^{-c n}$. For 100 fair coin flips, the chance that the fraction of heads misses 0.5 by 0.15 or more is about 0.004. Chebyshev can only promise 0.11.

A striking application of concentration plus a union bound is the [Johnson-Lindenstrauss lemma](../ml/features-and-dimensionality#random-projections-and-the-johnson-lindenstrauss-lemma).

### Hoeffding's inequality

**Statement.** Let $X_1, \ldots, X_n$ be independent with each $X_i$ confined to an interval of width $c$ (for example $[0, 1]$, so $c = 1$), and let $\mu = E[\bar{X}_n]$. Then for every $t > 0$:

$$
P(\bar{X}_n - \mu \ge t) \le e^{-2 n t^2 / c^2},
\qquad
P(\lvert \bar{X}_n - \mu \rvert \ge t) \le 2 e^{-2 n t^2 / c^2}
$$

The bound falls exponentially in $n$, as the CLT predicts, but it holds for every $n$ with no approximation. For the coin example it gives $2e^{-4.5} \approx 0.022$, five times better than Chebyshev, and the advantage grows fast in the tail: at a deviation of 0.25 Chebyshev says 0.04 and Hoeffding says $7.5 \times 10^{-6}$.

**Proof idea.** Apply Markov to an exponential of the sum instead of its square. Write $S = \sum_i (X_i - E[X_i])$. For any $s > 0$, the event $S \ge nt$ is the same as $e^{sS} \ge e^{snt}$, so

$$
P(S \ge nt) \le e^{-snt} \, E\big[e^{sS}\big] = e^{-snt} \prod_{i=1}^{n} E\big[e^{s(X_i - E[X_i])}\big]
$$

The product is where **independence** is used: the expectation of a product of independent variables is the product of expectations. Each factor is a [moment generating function](./distributions#moment-generating-functions), and **Hoeffding's lemma** (not proved here) bounds it for a mean-zero variable in a range of width $c$ by $e^{s^2 c^2 / 8}$. That leaves $e^{-snt + n s^2 c^2 / 8}$, which is smallest at $s = 4t / c^2$, where it equals $e^{-2nt^2/c^2}$. This exponential-moment trick is called the Chernoff method. Squaring looks at one moment; the exponential weighs all of them, which is why the result is so much sharper.

**What it buys: sample sizes.** Set the two-sided bound equal to a failure probability $\delta$ and solve, taking $c = 1$:

$$
n \ge \frac{\ln(2/\delta)}{2 t^2}
\qquad\text{or equivalently}\qquad
\lvert \bar{X}_n - \mu \rvert \le \sqrt{\frac{\ln(2/\delta)}{2n}} \ \text{ with probability at least } 1 - \delta
$$

| Accuracy $t$ | Confidence $1 - \delta$ | Hoeffding $n$ | Chebyshev $n$ |
|---|---|---|---|
| 0.05 | 95% | 738 | 2,000 |
| 0.05 | 99.9% | 1,521 | 100,000 |
| 0.01 | 95% | 18,445 | 50,000 |

Accuracy is expensive (halving $t$ quadruples $n$) and confidence is nearly free (it enters through a logarithm). The Chebyshev column uses $n \ge \sigma^2 / (\delta t^2)$ with the largest variance a $[0, 1]$ variable can have, $1/4$; it pays $1/\delta$ where Hoeffding pays $\ln(1/\delta)$.

**Its partner, the union bound.** Hoeffding controls one average. Most uses need many at once: every arm of a bandit, every candidate model, every counter in a sketch. The union bound from the table of rules at the start of this chapter says the chance that any of $k$ bad events happens is at most the sum of their chances. Give each event a budget of $\delta / k$ and all $k$ averages are within $\sqrt{\ln(2k/\delta) / (2n)}$ of their means at once. Because $k$ sits inside the logarithm, a million simultaneous guarantees cost only about 2.2 times the interval width of one.

**Limits.** Hoeffding needs independence and a known bounded range, and it ignores the variance, so it is pessimistic for variables that rarely move (Bernstein's inequality fixes that). Compared with the CLT interval $1.96 \, \sigma / \sqrt{n}$, its 95% interval for a proportion is about 39% wider. That is the price of a guarantee over an approximation.

**Where it is used.**

- [Confidence intervals](./statistics#confidence-intervals) that hold at small $n$ and without normality.
- The exploration bonus of UCB in [bandits](../reinforcement-learning/bandits): pull the arm whose Hoeffding upper bound is highest.
- Generalization bounds: test error is an average of bounded losses, and Hoeffding plus the union bound over a hypothesis class is the first theorem of [learning theory](../ml/supervised-learning#learning-theory-in-brief).
- Error guarantees for sampling and sketching in [randomized algorithms](../dsa/randomized-algorithms).

```python
import math

import numpy as np


def binom_two_sided_tail(n_flips, dev):
    """Exact P(|heads / n - 1/2| >= dev) for a fair coin."""
    hits = sum(math.comb(n_flips, k) for k in range(n_flips + 1) if abs(k / n_flips - 0.5) >= dev - 1e-12)
    return hits / 2 ** n_flips


def chebyshev_bound(variance, n_draws, dev):
    return min(1.0, variance / (n_draws * dev ** 2))


def hoeffding_bound(n_draws, dev, width=1.0):
    return min(1.0, 2 * math.exp(-2 * n_draws * dev ** 2 / width ** 2))


def hoeffding_sample_size(dev, delta, width=1.0):
    return math.ceil(width ** 2 * math.log(2 / delta) / (2 * dev ** 2))


# Exact tails of 100 fair flips never exceed either bound, at any deviation.
for dev_c in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3):
    exact_tail = binom_two_sided_tail(100, dev_c)
    assert exact_tail <= chebyshev_bound(0.25, 100, dev_c)
    assert exact_tail <= hoeffding_bound(100, dev_c)
assert round(binom_two_sided_tail(100, 0.15), 4) == 0.0035
assert round(chebyshev_bound(0.25, 100, 0.15), 3) == 0.111
assert round(hoeffding_bound(100, 0.15), 3) == 0.022
assert chebyshev_bound(0.25, 100, 0.25) == 0.04 and hoeffding_bound(100, 0.25) < 1e-5

# The same check by simulation, on a skewed bounded variable: X = U^3 for U uniform on (0, 1).
conc_rng = np.random.default_rng(0)
cubes = conc_rng.random((100_000, 50)) ** 3          # mean 1/4, variance 1/7 - 1/16
cube_means = cubes.mean(axis=1)
for dev_c in (0.05, 0.1, 0.15, 0.2):
    freq = float(np.mean(np.abs(cube_means - 0.25) >= dev_c))
    assert freq <= chebyshev_bound(1 / 7 - 1 / 16, 50, dev_c)
    assert freq <= hoeffding_bound(50, dev_c)

# Markov on single draws (mean 1/4): the tail frequency never exceeds mean / a.
for a_c in (0.3, 0.5, 0.75, 0.9):
    assert float(np.mean(cubes >= a_c)) <= 0.25 / a_c

# Sample sizes from the table, and the cost of a union bound over a million events.
assert hoeffding_sample_size(0.05, 0.05) == 738
assert hoeffding_sample_size(0.05, 0.001) == 1521
assert hoeffding_sample_size(0.01, 0.05) == 18445
assert math.ceil(0.25 / (0.001 * 0.05 ** 2)) == 100_000
assert round(math.sqrt(math.log(2 * 10 ** 6 / 0.05) / math.log(2 / 0.05)), 1) == 2.2
assert round(math.sqrt(math.log(40) / 2) / (1.96 * 0.5), 2) == 1.39       # Hoeffding vs CLT width

# Practice questions 15 and 16.
assert 80 / 400 == 0.2 and (40 / 320) ** 2 == 1 / 64
assert hoeffding_sample_size(0.02, 0.01) == 6623
assert hoeffding_sample_size(0.02, 0.01 / 20) == 10368
```

## Classic interview puzzles

Each puzzle below illustrates one technique. The method matters more than the answer.

### Monty Hall: condition on what the host knows

A prize is behind one of three doors. You pick a door. The host, who knows where the prize is, opens one of the other two doors to show it is empty, then offers you the chance to switch. Should you?

**Switch. It wins with probability 2/3.** Your first pick is right with probability 1/3. If it is right, switching loses. If it is wrong (probability 2/3), the host has no choice but to open the other empty door, so the remaining door has the prize and switching wins.

The 50/50 intuition fails because the host's choice is not random: it carries information. With 100 doors where the host opens 98 empty ones, almost everyone sees that the one door the host avoided is the likely winner.

### The birthday problem: count the complement, and count pairs

How many people do you need in a room for a better than even chance that two share a birthday? Assume 365 equally likely birthdays.

Compute the probability that all $n$ birthdays are different and subtract from 1:

$$
P(\text{some shared birthday}) = 1 - \frac{365}{365} \cdot \frac{364}{365} \cdot \frac{363}{365} \cdots \frac{365 - n + 1}{365}
$$

This first exceeds one half at $n = 23$, where it is about 0.507. The surprise fades when you count pairs rather than people: 23 people form $\binom{23}{2} = 253$ pairs, and each pair matches with probability $1/365$.

The engineering form of this: with $m$ possible hash values, collisions become likely after roughly $\sqrt{m}$ items, not $m$. A 32-bit hash is expected to see its first collision after tens of thousands of keys, not billions.

### Two children: define the sample space carefully

A family has two children. (a) The older one is a boy. What is the probability both are boys? (b) At least one is a boy. What is the probability both are boys?

List the equally likely outcomes in birth order: BB, BG, GB, GG.

- (a) The condition leaves BB and BG. The answer is $1/2$.
- (b) The condition leaves BB, BG and GB. The answer is $1/3$.

The two conditions sound alike but rule out different outcomes.

### Expected flips: condition on the first step

**Until the first head.** Let $E$ be the expected number of flips of a fair coin until a head appears. After one flip, with probability $\frac12$ you are done, and with probability $\frac12$ you are back where you started:

$$
E = 1 + \tfrac12 \cdot 0 + \tfrac12 \cdot E \quad\Longrightarrow\quad E = 2.
$$

This is the geometric distribution's mean $1/p$ with $p = \frac12$.

**Until two heads in a row.** Use two states. Let $E_0$ be the expected remaining flips with no progress and $E_1$ the expected remaining flips right after one head.

$$
\begin{aligned}
E_0 &= 1 + \tfrac12 E_1 + \tfrac12 E_0 \\
E_1 &= 1 + \tfrac12 \cdot 0 + \tfrac12 E_0
\end{aligned}
$$

Substituting the second equation into the first gives $E_0 = \tfrac32 + \tfrac34 E_0$, so $E_0 = 6$.

By the same method, the expected number of flips until the pattern HT appears is 4, not 6. After the first head you can never lose your progress when waiting for HT (another head still leaves you one flip away), whereas for HH a tail sends you back to the start.

Writing one equation per state like this is the foundation of Markov chains, and of the value functions in reinforcement learning.

These first-step equations are the absorbing Markov chain calculation in [Bayesian inference, Markov chains and MCMC](./bayesian-inference#markov-chains).

### Coupon collector: add up geometric waits

Each cereal box contains one of $n$ coupons, uniformly at random. How many boxes do you expect to buy to collect all $n$?

Split the process into stages. When you already hold $k$ distinct coupons, each box gives a new one with probability $\frac{n-k}{n}$, so that stage takes $\frac{n}{n-k}$ boxes on average (a geometric wait). By linearity:

$$
E[\text{boxes}] = \frac{n}{n} + \frac{n}{n-1} + \cdots + \frac{n}{1} = n \left(1 + \frac12 + \cdots + \frac1n\right) \approx n \ln n
$$

For a die ($n = 6$), you expect $6 \times (1 + \frac12 + \frac13 + \frac14 + \frac15 + \frac16) = 14.7$ rolls to see every face.

### A fair coin from a biased coin: use symmetry

You have a coin that lands heads with unknown probability $p$. How do you generate a fair bit?

Flip twice. If the results are HT, output 0. If TH, output 1. If HH or TT, discard them and repeat. HT and TH both have probability $p(1-p)$, so the two outputs are equally likely. (This is von Neumann's trick.)

### Maximum of two dice: just enumerate

What is the expected value of the larger of two dice? With only 36 outcomes, counting is the most reliable method. The maximum equals $k$ in $2k - 1$ of the 36 outcomes, so

$$
E[\max] = \sum_{k=1}^{6} k \cdot \frac{2k - 1}{36} = \frac{161}{36} \approx 4.47.
$$

### Checking the puzzles by simulation

When you are unsure of an answer, simulate. It takes a few lines and settles arguments.

```python
import random
from fractions import Fraction
from itertools import product

rng = random.Random(1)


def monty_hall(switch):
    prize, pick = rng.randrange(3), rng.randrange(3)
    opened = next(d for d in range(3) if d != pick and d != prize)
    if switch:
        pick = next(d for d in range(3) if d != pick and d != opened)
    return pick == prize


trials = 20_000
assert abs(sum(monty_hall(True) for _ in range(trials)) / trials - 2 / 3) < 0.02
assert abs(sum(monty_hall(False) for _ in range(trials)) / trials - 1 / 3) < 0.02


def shared_birthday(n):
    p_all_different = 1.0
    for i in range(n):
        p_all_different *= (365 - i) / 365
    return 1 - p_all_different


assert shared_birthday(22) < 0.5 < shared_birthday(23)
assert round(shared_birthday(23), 3) == 0.507


def flips_until(pattern):
    recent, count = "", 0
    while not recent.endswith(pattern):
        recent += rng.choice("HT")
        count += 1
    return count


assert abs(sum(flips_until("H") for _ in range(trials)) / trials - 2) < 0.1
assert abs(sum(flips_until("HH") for _ in range(trials)) / trials - 6) < 0.2
assert abs(sum(flips_until("HT") for _ in range(trials)) / trials - 4) < 0.15


def rolls_to_see_all_faces():
    seen, count = set(), 0
    while len(seen) < 6:
        seen.add(rng.randrange(6))
        count += 1
    return count


assert abs(6 * sum(1 / k for k in range(1, 7)) - 14.7) < 1e-9
assert abs(sum(rolls_to_see_all_faces() for _ in range(trials)) / trials - 14.7) < 0.3


def fair_bit(p):
    while True:
        a, b = rng.random() < p, rng.random() < p
        if a != b:
            return int(a)


assert abs(sum(fair_bit(0.8) for _ in range(trials)) / trials - 0.5) < 0.02

two_dice = list(product(range(1, 7), repeat=2))
assert Fraction(sum(max(a, b) for a, b in two_dice), 36) == Fraction(161, 36)

# Two children.
families = list(product("BG", repeat=2))           # (older, younger)
older_boy = [f for f in families if f[0] == "B"]
any_boy = [f for f in families if "B" in f]
assert Fraction(older_boy.count(("B", "B")), len(older_boy)) == Fraction(1, 2)
assert Fraction(any_boy.count(("B", "B")), len(any_boy)) == Fraction(1, 3)
```

## Where probability shows up in ML

- **Maximum likelihood.** Training picks the parameters $\theta$ that maximize $\prod_i p(y_i \mid x_i; \theta)$. Taking the negative log turns that product into the sum that is the cross-entropy loss (see [Information theory basics](./information-theory)).
- **Naive Bayes** applies Bayes' theorem with an independence assumption between features.
- **Expectation** defines the quantity every model tries to minimize: the expected loss over the data distribution. The training loss is a sample average that estimates it (LLN).
- **Mini-batch gradients** are sample averages, so their noise shrinks like $1/\sqrt{\text{batch size}}$.
- **Sampling from a language model** is drawing from a categorical distribution over tokens.

## Common traps

- **Confusing $P(A \mid B)$ with $P(B \mid A)$.** The probability of a positive test given disease is not the probability of disease given a positive test. This is called the prosecutor's fallacy, and Bayes' theorem is the cure.
- **Ignoring the base rate.** A rare condition plus a good test still means most positives are false.
- **Treating independent and mutually exclusive as the same.** Mutually exclusive events with non-zero probability are always dependent.
- **The gambler's fallacy.** After five heads in a row, a fair coin is still 50/50. Independent trials have no memory.
- **Assuming outcomes are equally likely when they are not.** The sums of two dice are not equally likely. The ordered pairs are.
- **Thinking linearity of expectation needs independence.** It does not. Additivity of variance does.
- **Assuming $E[g(X)] = g(E[X])$.** In general $E[X^2] \ne (E[X])^2$ and $E[1/X] \ne 1/E[X]$. The gap between the first pair is exactly the variance.
- **Reading zero correlation as independence.** Correlation only measures linear association.
- **Thinking the CLT says data become normal.** It says **averages** (and sums) of many independent draws are approximately normal. The raw data keep whatever distribution they have.
- **Reading a density as a probability.** A PDF can exceed 1. Only its integral over a range is a probability.
- **Using Hoeffding's inequality on dependent or unbounded data.** The proof multiplies expectations, which needs independence, and it needs a known range. Rows from one user, consecutive time steps, or heavy-tailed values break it.
- **Reading a concentration bound as an estimate.** Markov, Chebyshev and Hoeffding give ceilings on a tail probability, often far above the true value. They tell you what cannot happen, not what will.

## Explain it simply

Probability is a way of keeping score when you do not know what will happen. Imagine running the same situation a huge number of times. The probability of an event is the fraction of those runs in which it happens. A 30% chance of rain means: of all the days that look like today, it rains on about 3 in 10.

**Conditional probability** is what happens to that score when you learn something. Throw away every run that does not match what you learned and look at the fraction among the runs that remain. **Bayes' theorem** is the bookkeeping for that: start with how common each explanation was before, multiply by how well each explanation predicts what you saw, and renormalize.

**An analogy for Bayes.** You hear hoofbeats outside your window in Texas. Horses and zebras both make that sound equally well, so the sound alone cannot tell them apart. But horses are thousands of times more common here, so it is almost certainly a horse. The sound is the likelihood, how common each animal is beforehand is the prior, and your conclusion is the posterior. Now move the same sound to a safari park and the answer changes, although the evidence did not. That is all the medical test example says: a positive result is the hoofbeats, and a rare disease is the zebra.

**Expected value** is the long-run average: what you would get per play if you played forever. **Variance** measures how much individual plays scatter around that average. And the **central limit theorem** is the reason averages can be trusted: individual results may be wild, but the average of many independent ones settles into a predictable bell shape whose width shrinks like one over the square root of how many you averaged.

## Practice questions

1. You roll two dice. What is the probability that at least one shows a 6?
2. A bag has 3 red and 2 blue balls. You draw two without replacement. What is the probability both are red?
3. 2% of emails are spam. A filter flags 90% of spam and 1% of legitimate email. What fraction of flagged emails are spam?
4. You flip a fair coin 10 times. What are the expected number and the variance of the number of heads? What is the probability of exactly 5 heads?
5. A server handles each request successfully with probability 0.8, independently. How many attempts do you expect to need until the first success?
6. $X$ and $Y$ are independent with variances 4 and 9. What is the variance of $X - Y$? Of $2X + 3$?
7. You draw cards from a shuffled 52-card deck one at a time. What is the expected number of aces among the first 13 cards?
8. What is the expected number of rolls of a die until you roll a 6? Until you have rolled two 6s in total (not necessarily in a row)?
9. In a room of 30 people, what is the expected number of **pairs** that share a birthday?
10. A fair coin is flipped 100 times. Using the CLT, give an interval that contains the number of heads with about 95% probability.
11. A shuffled playlist has 20 songs, 5 of them by the same artist. What is the expected number of adjacent pairs of songs that are both by that artist?
12. $X$ is Uniform(0, 1). Find the density of $Y = -\ln X$.
13. $X$ and $Y$ have variances 4 and 9 and correlation 0.5. What is $\operatorname{Var}(X + Y)$? What is $\operatorname{Var}(X - Y)$?
14. Three independent Uniform(0, 1) numbers are drawn. What is the probability that the largest is below 0.8, and what is the expected value of the largest?
15. A service has mean latency 80 ms. What does Markov's inequality say about the fraction of requests that take 400 ms or more? If the standard deviation is 40 ms, what does Chebyshev say?
16. Using Hoeffding's inequality, how many test examples guarantee that a classifier's measured accuracy is within 0.02 of its true accuracy with probability at least 99%? What if you need that for 20 classifiers at once?

::: details Answers
1. Complement: $1 - (5/6)^2 = 11/36 \approx 0.306$.
2. Multiplication rule: $\frac{3}{5} \cdot \frac{2}{4} = \frac{3}{10}$.
3. Bayes: $\dfrac{0.9 \times 0.02}{0.9 \times 0.02 + 0.01 \times 0.98} = \dfrac{0.018}{0.0278} \approx 0.647$. About 65% of flagged emails are spam.
4. Binomial(10, 0.5): mean $np = 5$, variance $np(1-p) = 2.5$. $P(X = 5) = \binom{10}{5} / 2^{10} = 252 / 1024 \approx 0.246$.
5. Geometric with $p = 0.8$: $1/p = 1.25$ attempts.
6. $\operatorname{Var}(X - Y) = \operatorname{Var}(X) + (-1)^2 \operatorname{Var}(Y) = 13$. Variances add even for a difference. $\operatorname{Var}(2X + 3) = 4 \cdot 4 = 16$.
7. Indicators: each of the 13 positions holds an ace with probability $4/52$, so the expectation is $13 \cdot \frac{4}{52} = 1$. The draws are dependent, and linearity does not care.
8. Geometric with $p = 1/6$: 6 rolls. For two 6s, add two independent geometric waits: 12 rolls.
9. There are $\binom{30}{2} = 435$ pairs and each matches with probability $1/365$, so the expectation is $435 / 365 \approx 1.19$.
10. The number of heads has mean 50 and standard deviation $\sqrt{100 \cdot 0.5 \cdot 0.5} = 5$. About 95% of the time it lies within $50 \pm 1.96 \times 5$, roughly 40 to 60.
11. Indicators: there are 19 adjacent positions. A given adjacent pair is both by the artist with probability $\frac{5}{20} \cdot \frac{4}{19} = \frac{1}{19}$. By linearity the expectation is $19 \cdot \frac{1}{19} = 1$.
12. CDF method. For $y \ge 0$: $P(-\ln X \le y) = P(X \ge e^{-y}) = 1 - e^{-y}$. Differentiating gives $f_Y(y) = e^{-y}$, the Exponential(1) density. (This is how exponential samples are generated from uniform ones.)
13. $\operatorname{Cov}(X, Y) = \rho \, \sigma_X \sigma_Y = 0.5 \cdot 2 \cdot 3 = 3$. So $\operatorname{Var}(X + Y) = 4 + 9 + 2 \cdot 3 = 19$ and $\operatorname{Var}(X - Y) = 4 + 9 - 2 \cdot 3 = 7$.
14. $P(\max \le 0.8) = 0.8^3 = 0.512$, and $E[\max] = \frac{3}{4}$.
15. Markov: at most $80 / 400 = 0.2$. Chebyshev: 400 ms is $320 = 8\sigma$ above the mean, so at most $1/8^2 = 1/64 \approx 0.016$. Knowing the variance tightened the bound more than tenfold.
16. Each example's correctness is a 0/1 variable, so $n \ge \ln(2/\delta) / (2t^2) = \ln(200) / 0.0008 \approx 6{,}623$. For 20 classifiers, give each a failure budget of $0.01 / 20$ (union bound): $n \ge \ln(4000) / 0.0008 \approx 10{,}368$. Twenty guarantees cost about 57% more data, not 20 times more.
:::

```python
import math


def test_practice_answers():
    assert 1 - Fraction(5, 6) ** 2 == Fraction(11, 36)
    assert Fraction(3, 5) * Fraction(2, 4) == Fraction(3, 10)
    assert round(posterior(0.02, 0.9, 0.01), 3) == 0.647
    assert math.comb(10, 5) == 252 and round(252 / 1024, 3) == 0.246
    assert round(math.comb(30, 2) / 365, 2) == 1.19
    # Exact binomial probability that 100 flips give between 40 and 60 heads.
    p_40_to_60 = sum(math.comb(100, k) for k in range(40, 61)) / 2 ** 100
    assert 0.95 < p_40_to_60 < 0.97
    assert 19 * Fraction(5, 20) * Fraction(4, 19) == 1
    exp_samples = [-math.log(1 - rng.random()) for _ in range(50_000)]
    assert abs(sum(exp_samples) / len(exp_samples) - 1) < 0.02            # Exponential(1) has mean 1
    assert 4 + 9 + 2 * 3 == 19 and 4 + 9 - 2 * 3 == 7
    assert abs(0.8 ** 3 - 0.512) < 1e-12
```

## Further reading

- [MIT OpenCourseWare 18.05, Introduction to Probability and Statistics](https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/): readings, problem sets and R studios for everything in this chapter and the next.
- [Blitzstein and Hwang, *Introduction to Probability*](https://stat110.hsites.harvard.edu/) (Harvard Stat 110): free book and lecture videos, strong on intuition and "story proofs".
- [Grinstead and Snell, *Introduction to Probability*](https://math.dartmouth.edu/~prob/prob/prob.pdf): a free textbook with many simulation-based examples.
- [OpenStax, *Introductory Statistics 2e*](https://openstax.org/details/books/introductory-statistics-2e), chapters 3 to 7: probability topics, discrete and continuous random variables, the normal distribution and the central limit theorem.
- [Carnegie Mellon 36-705 (Intermediate Statistics), Lecture Notes 2](https://www.stat.cmu.edu/%7Elarry/=stat705/Lecture2.pdf): Markov, Chebyshev, the Chernoff method and Hoeffding's bound with proofs. Its Hoeffding statement uses a weaker constant than the standard one given in this chapter.
- [*Concentration Inequalities*](https://ai.stanford.edu/~gwthomas/notes/concentration.html), notes hosted by the Stanford AI Lab: the same ladder of bounds, including a proof of Hoeffding's lemma.
- [Python documentation: `statistics.NormalDist`](https://docs.python.org/3/library/statistics.html#normaldist-objects) and [`random`](https://docs.python.org/3/library/random.html).
