---
title: "Information theory basics"
description: "Surprise, entropy, cross-entropy, KL divergence and mutual information, why cross-entropy is the classification loss, and what perplexity measures."
---

# Information theory basics

**Information theory** measures information and uncertainty in bits. Its key quantities, **entropy**, **cross-entropy** and **KL divergence**, are why cross-entropy is the standard classification loss and how language models are scored by perplexity.

## Where this fits

When a classifier or a language model is trained, the number being pushed down is almost always called **cross-entropy**. When a language model is evaluated, the number reported is often **perplexity**. When a decision tree picks a split, it maximizes **information gain**. When a model is distilled, or a policy is kept close to an older one, or a variational autoencoder is regularized, the tool is the **KL divergence**. All four come from one small theory, built on a single question: how surprised should you be?

This chapter builds that theory from the ground up. It needs only [probability](./probability) (distributions, expectation, Bayes) and the logarithm. It uses the gradient result for softmax from [Calculus for ML](./calculus) and connects to maximum likelihood from [Statistics](./statistics).

In interviews: "what is entropy?", "why do we use cross-entropy instead of squared error for classification?", "what is KL divergence and is it symmetric?", "what is perplexity?".

**Course map.** Information theory has no course of its own in the UT Dallas sequence. It appears inside CS 6375 (Machine Learning) for decision trees and loss functions, inside CS 6320 (Natural Language Processing) for perplexity, and inside the deep learning course for losses. See [Decision trees and ensembles](../ml/trees-and-ensembles) and [the NLP chapter](../nlp/pre-transformer-nlp).

## Surprise: the information in one event

### Intuition

"The sun rose this morning" tells you nothing. "It snowed in Dallas in July" tells you a great deal. The difference is probability: **the less likely an event, the more you learn when it happens**. Information is surprise.

So the information in an event should be a decreasing function of its probability $p$. Three reasonable requirements pin down which function:

1. A certain event carries no information: $I(1) = 0$.
2. Rarer events carry more: $I$ decreases as $p$ increases.
3. Information from **independent** events adds. Learning two unrelated facts should give you the sum of what each gives alone. Since independent probabilities multiply, this means $I(p \cdot q) = I(p) + I(q)$.

The third requirement asks for a function that turns products into sums. That is the logarithm, and it is essentially the only choice.

### Definition

The **information content** (or **surprisal**) of an event with probability $p$ is

$$
I(p) = \log \frac{1}{p} = -\log p.
$$

The base of the logarithm sets the unit. Base 2 gives **bits**. The natural log gives **nats**, which is what ML libraries use. They differ by a constant factor: $1 \text{ nat} = 1/\ln 2 \approx 1.443$ bits.

| Event | Probability | Surprise in bits |
|---|---|---|
| a certain event | 1 | 0 |
| a fair coin lands heads | $\frac12$ | 1 |
| a fair die shows 6 | $\frac16$ | 2.58 |
| three heads in a row | $\frac18$ | 3 |
| a specific card from a shuffled deck | $\frac1{52}$ | 5.70 |

One bit is the information in one fair yes/no answer. Three heads in a row is 3 bits, the sum of three 1-bit events, as requirement 3 demands. An event with probability $1/8$ is like being told the answers to three fair yes/no questions at once.

## Entropy: average surprise

### Intuition

Surprise describes one outcome. **Entropy** describes a whole distribution: it is the surprise you should expect on average, before you see the outcome. It measures **uncertainty**. A fair coin is as uncertain as a coin gets. A coin that lands heads 99% of the time is barely uncertain at all, because you nearly always know what is coming.

### Definition

For a discrete random variable $X$ with distribution $p$, entropy is the expected surprise:

$$
H(X) = E\left[\log \frac{1}{p(X)}\right] = -\sum_{x} p(x) \log p(x)
$$

Terms with $p(x) = 0$ contribute nothing (by convention $0 \log 0 = 0$, since an outcome that never happens adds no average surprise).

**Worked examples** (in bits):

- **Fair coin.** $H = -\left(\frac12 \log_2 \frac12 + \frac12 \log_2 \frac12\right) = 1$ bit.
- **Biased coin, 90% heads.** $H = -(0.9 \log_2 0.9 + 0.1 \log_2 0.1) \approx 0.137 + 0.332 = 0.469$ bits. Less than half as uncertain as a fair coin.
- **Fair four-sided die.** Four outcomes at $\frac14$ each: $H = \log_2 4 = 2$ bits.
- **Skewed four outcomes** with probabilities $\frac12, \frac14, \frac18, \frac18$:

$$
H = \tfrac12 \cdot 1 + \tfrac14 \cdot 2 + \tfrac18 \cdot 3 + \tfrac18 \cdot 3 = 1.75 \text{ bits}
$$

<figure>
<svg viewBox="0 0 440 215" width="440" role="img" aria-label="Binary entropy curve: entropy of a coin as a function of the probability of heads. It is zero at probability 0 and 1 and peaks at one bit when the probability is one half.">
  <g fill="none" stroke="currentColor">
    <path d="M40 170 L405 170 M40 175 L40 20" stroke-width="0.8"/>
    <polyline stroke-width="1.8" points="40,170.0 49,146.4 58,129.9 67,116.2 76,104.3 85,93.9 94,84.6 103,76.3 112,68.9 121,62.3 130,56.4 139,51.2 148,46.6 157,42.6 166,39.2 175,36.4 184,34.1 193,32.3 202,31.0 211,30.3 220,30.0 229,30.3 238,31.0 247,32.3 256,34.1 265,36.4 274,39.2 283,42.6 292,46.6 301,51.2 310,56.4 319,62.3 328,68.9 337,76.3 346,84.6 355,93.9 364,104.3 373,116.2 382,129.9 391,146.4 400,170.0"/>
    <path d="M220 30 L220 170 M40 30 L220 30 M364 104.3 L364 170" stroke-width="0.8" stroke-dasharray="4 3"/>
  </g>
  <g fill="currentColor"><circle cx="220" cy="30" r="3"/><circle cx="364" cy="104.3" r="3"/></g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="40" y="188">0</text>
    <text x="220" y="188">0.5</text>
    <text x="364" y="188">0.9</text>
    <text x="400" y="188">1</text>
    <text x="220" y="207">probability of heads</text>
    <text x="30" y="34" text-anchor="end">1</text>
    <text x="30" y="174" text-anchor="end">0</text>
    <text x="228" y="24" text-anchor="start">fair coin: 1 bit</text>
    <text x="372" y="100" text-anchor="start">0.47 bits</text>
    <text x="20" y="100" transform="rotate(-90 20 100)">entropy (bits)</text>
  </g>
</svg>
<figcaption>The entropy of a coin flip as a function of its bias. It is largest when the coin is fair, and falls to zero when the outcome is certain either way.</figcaption>
</figure>

### Properties

- $H(X) \ge 0$, with equality exactly when one outcome has probability 1.
- For $n$ possible outcomes, $H(X) \le \log n$, with equality exactly for the **uniform** distribution. Uniform means maximum uncertainty.
- Entropy depends only on the probabilities, not on what the outcomes are called or how large their values are.

### The coding interpretation

Entropy has a concrete meaning: it is the **minimum average number of bits per outcome** needed to transmit outcomes drawn from the distribution. This is Shannon's source coding theorem. The trick that achieves it is to give common outcomes short codewords and rare ones long codewords, with a length of about $\log_2 \frac{1}{p(x)}$ bits for outcome $x$.

For the skewed example, the code `0`, `10`, `110`, `111` uses lengths 1, 2, 3, 3. Its average length is $\frac12 \cdot 1 + \frac14 \cdot 2 + \frac18 \cdot 3 + \frac18 \cdot 3 = 1.75$ bits, exactly the entropy, compared with 2 bits for a fixed-length code. Equivalently, entropy is the average number of well-chosen yes/no questions needed to identify the outcome: "is it A?" (half the time you are done), "is it B?", "is it C?".

This picture is the key to the next two sections: **surprise is codeword length**, and entropy is the best achievable average length.

```python
import numpy as np


def entropy(p, base=2):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]                                  # 0 log 0 = 0
    return float(-np.sum(p * np.log(p)) / np.log(base))


assert entropy([0.5, 0.5]) == 1.0
assert round(entropy([0.9, 0.1]), 3) == 0.469
assert entropy([0.25] * 4) == 2.0
assert entropy([0.5, 0.25, 0.125, 0.125]) == 1.75
assert entropy([1.0, 0.0]) == 0.0

# Surprise table.
assert np.isclose(-np.log2(1 / 6), 2.585, atol=1e-3) and np.isclose(-np.log2(1 / 52), 5.70, atol=1e-2)

# Uniform maximizes entropy: no random distribution over 4 outcomes beats log2(4) = 2 bits.
rng = np.random.default_rng(0)
assert all(entropy(rng.dirichlet(np.ones(4))) <= 2.0 + 1e-12 for _ in range(1000))

# The prefix code 0, 10, 110, 111 has average length equal to the entropy.
assert np.dot([0.5, 0.25, 0.125, 0.125], [1, 2, 3, 3]) == 1.75

# Nats and bits differ by a factor of ln 2.
assert np.isclose(entropy([0.5, 0.5], base=np.e), np.log(2))
```

## Cross-entropy: the cost of believing the wrong distribution

### Intuition

Suppose outcomes really come from a distribution $p$, but you do not know $p$. You have a model $q$, and you design your code (or place your bets) as if $q$ were the truth. You assign outcome $x$ a codeword of length $\log \frac{1}{q(x)}$. But the outcomes still arrive with their true frequencies $p(x)$. Your average cost is the **cross-entropy**.

### Definition

$$
H(p, q) = E_{x \sim p}\left[\log \frac{1}{q(x)}\right] = -\sum_{x} p(x) \log q(x)
$$

Read it as: **surprise measured with $q$, averaged using $p$**. The outcomes are generated by the truth, and the surprise is felt by the model.

Two facts make it useful as a loss:

- $H(p, q) \ge H(p)$ always. Using the wrong distribution can only cost more than using the right one.
- $H(p, q) = H(p)$ exactly when $q = p$. So **minimizing cross-entropy over $q$ drives the model toward the truth**.

Both are proved in the next section. Note that cross-entropy is not symmetric: $H(p, q) \ne H(q, p)$ in general.

**Worked example.** The truth is $p = (\frac12, \frac14, \frac18, \frac18)$, with entropy 1.75 bits. Your model is uniform, $q = (\frac14, \frac14, \frac14, \frac14)$, so every outcome costs $\log_2 4 = 2$ bits:

$$
H(p, q) = \tfrac12 \cdot 2 + \tfrac14 \cdot 2 + \tfrac18 \cdot 2 + \tfrac18 \cdot 2 = 2 \text{ bits}
$$

You pay 2 bits per outcome where 1.75 would have been enough. The wasted 0.25 bits has a name.

## KL divergence: the extra cost

### Definition

The **Kullback-Leibler divergence** from $q$ to $p$ is the gap between the cross-entropy and the entropy: the extra surprise you suffer, on average, for using the model $q$ when the truth is $p$.

$$
D_{\mathrm{KL}}(p \,\Vert\, q) = \sum_{x} p(x) \log \frac{p(x)}{q(x)} = H(p, q) - H(p)
$$

The second form follows by splitting the logarithm: $\sum p \log \frac{p}{q} = -\sum p \log q + \sum p \log p$.

So the three quantities are tied together by one identity:

$$
\underbrace{H(p, q)}_{\text{cross-entropy: what you pay}} = \underbrace{H(p)}_{\text{entropy: the unavoidable part}} + \underbrace{D_{\mathrm{KL}}(p \,\Vert\, q)}_{\text{KL: the penalty for being wrong}}
$$

In the worked example: $2 = 1.75 + 0.25$.

<figure>
<svg viewBox="0 0 460 110" width="460" role="img" aria-label="A bar representing cross-entropy split into two parts: entropy of the true distribution and the KL divergence">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="20" y="30" width="330" height="36"/>
    <rect x="350" y="30" width="90" height="36" stroke-dasharray="5 4"/>
    <path d="M20 84 L440 84 M20 79 L20 89 M440 79 L440 89" stroke-width="1"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="185" y="53">H(p): entropy of the truth</text>
    <text x="395" y="53">KL(p ‖ q)</text>
    <text x="230" y="103">H(p, q): cross-entropy</text>
    <text x="185" y="22" font-size="12">fixed by the data</text>
    <text x="395" y="22" font-size="12">shrinks as q improves</text>
  </g>
</svg>
<figcaption>Cross-entropy is entropy plus KL divergence. Training can only shrink the dashed part. When the model matches the truth, the KL part is zero and the cross-entropy bottoms out at the entropy.</figcaption>
</figure>

### Why KL is never negative (Gibbs' inequality)

**Claim.** $D_{\mathrm{KL}}(p \,\Vert\, q) \ge 0$, with equality exactly when $p = q$.

**Proof.** Use the fact that $\ln t \le t - 1$ for all $t > 0$, with equality only at $t = 1$ (the line $t - 1$ is tangent to the concave curve $\ln t$ at $t = 1$). Apply it with $t = q(x)/p(x)$:

$$
\begin{aligned}
-D_{\mathrm{KL}}(p \,\Vert\, q) &= \sum_{x} p(x) \ln \frac{q(x)}{p(x)} \\
  &\le \sum_{x} p(x) \left(\frac{q(x)}{p(x)} - 1\right) \\
  &= \sum_{x} q(x) - \sum_{x} p(x) = 1 - 1 = 0
\end{aligned}
$$

So $D_{\mathrm{KL}} \ge 0$. Equality needs $q(x)/p(x) = 1$ wherever $p(x) > 0$, that is, $q = p$. $\blacksquare$

This is Jensen's inequality from the [optimization chapter](./optimization) in action, since the logarithm is concave. It immediately gives the two cross-entropy facts promised earlier: $H(p, q) = H(p) + D_{\mathrm{KL}} \ge H(p)$, with equality only when $q = p$.

### KL is not a distance

KL divergence behaves like a distance in that it is zero only when the distributions match and positive otherwise. But it is **not symmetric**, and it does not satisfy the triangle inequality:

$$
D_{\mathrm{KL}}(p \,\Vert\, q) \ne D_{\mathrm{KL}}(q \,\Vert\, p) \quad \text{in general}
$$

**Worked example.** Let $p = (0.5, 0.5)$ and $q = (0.9, 0.1)$.

$$
\begin{aligned}
D_{\mathrm{KL}}(p \,\Vert\, q) &= 0.5 \log_2 \frac{0.5}{0.9} + 0.5 \log_2 \frac{0.5}{0.1} \approx -0.424 + 1.161 = 0.737 \text{ bits} \\[4pt]
D_{\mathrm{KL}}(q \,\Vert\, p) &= 0.9 \log_2 \frac{0.9}{0.5} + 0.1 \log_2 \frac{0.1}{0.5} \approx 0.763 - 0.232 = 0.531 \text{ bits}
\end{aligned}
$$

The asymmetry has a meaning. The expectation is taken under the **first** argument, so $D_{\mathrm{KL}}(p \,\Vert\, q)$ only cares about places where $p$ puts mass.

- **Forward KL**, $D_{\mathrm{KL}}(p \,\Vert\, q)$ with $p$ the data: the penalty is enormous wherever the data occur but the model says "nearly impossible" ($q \approx 0$ where $p > 0$). Minimizing it forces the model to **cover** everything the data do. This is what maximum likelihood training does.
- **Reverse KL**, $D_{\mathrm{KL}}(q \,\Vert\, p)$: the penalty is enormous wherever the model puts mass but the truth does not. Minimizing it makes the model **avoid** unlikely regions, even at the cost of ignoring some modes. This is the form used in [variational inference](./bayesian-inference#variational-inference).

If $q(x) = 0$ for some outcome with $p(x) > 0$, then $D_{\mathrm{KL}}(p \,\Vert\, q)$ is infinite. A model that declares something impossible and then sees it happen has made an infinitely costly mistake. This is why models are smoothed and why probabilities are clipped before taking logs.

```python
def cross_entropy(p, q, base=2):
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    mask = p > 0
    return float(-np.sum(p[mask] * np.log(q[mask])) / np.log(base))


def kl_divergence(p, q, base=2):
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    mask = p > 0
    return float(np.sum(p[mask] * np.log(p[mask] / q[mask])) / np.log(base))


truth = [0.5, 0.25, 0.125, 0.125]
uniform = [0.25] * 4
assert np.isclose(cross_entropy(truth, uniform), 2.0)
assert np.isclose(kl_divergence(truth, uniform), 0.25)
assert np.isclose(cross_entropy(truth, uniform), entropy(truth) + kl_divergence(truth, uniform))
assert np.isclose(cross_entropy(truth, truth), entropy(truth))           # the minimum, reached at q = p

fair, biased = [0.5, 0.5], [0.9, 0.1]
assert round(kl_divergence(fair, biased), 3) == 0.737
assert round(kl_divergence(biased, fair), 3) == 0.531           # not symmetric

# Gibbs' inequality on random pairs of distributions.
for _ in range(1000):
    p_rand, q_rand = rng.dirichlet(np.ones(5)), rng.dirichlet(np.ones(5))
    assert kl_divergence(p_rand, q_rand) >= 0
    assert cross_entropy(p_rand, q_rand) >= entropy(p_rand) - 1e-12

with np.errstate(divide="ignore"):
    assert kl_divergence([0.5, 0.5], [1.0, 0.0]) == np.inf      # the model ruled out something that happens
```

## Cross-entropy as a loss function

### The loss for one example

In classification, each training example has a true label. As a distribution, the label is **one-hot**: probability 1 on the correct class $c$ and 0 elsewhere. The model outputs a distribution $q$ over classes. Plugging a one-hot $p$ into the cross-entropy formula kills every term except one:

$$
H(p, q) = -\sum_{k} p_k \log q_k = -\log q_c
$$

**The cross-entropy loss is the negative log of the probability the model gave to the correct answer.** It is the model's surprise at the truth.

| Probability given to the correct class | Loss $-\ln q_c$ (nats) |
|---|---|
| 0.99 | 0.01 |
| 0.7 | 0.36 |
| 0.5 | 0.69 |
| 0.1 | 2.30 |
| 0.01 | 4.61 |

The loss is near zero when the model is confidently right and grows without bound as the model becomes confidently wrong. A one-hot label has zero entropy, so here the cross-entropy and the KL divergence are the same number.

For binary classification with label $y \in \{0, 1\}$ and predicted probability $\hat{y}$ of class 1, the same formula is written as **binary cross-entropy** (log loss):

$$
L = -\big[y \log \hat{y} + (1 - y) \log(1 - \hat{y})\big]
$$

### It is maximum likelihood

The [statistics chapter](./statistics) defined the maximum likelihood estimate as the parameters that make the observed data most probable. For a classifier with parameters $\theta$ and $N$ independent examples:

$$
\begin{aligned}
\hat{\theta} &= \arg\max_{\theta} \prod_{i=1}^{N} q_\theta(y_i \mid x_i) \\
             &= \arg\max_{\theta} \sum_{i=1}^{N} \log q_\theta(y_i \mid x_i) \\
             &= \arg\min_{\theta} \; \frac{1}{N} \sum_{i=1}^{N} -\log q_\theta(y_i \mid x_i)
\end{aligned}
$$

The last line is the average cross-entropy loss. So three descriptions name one procedure:

> **Minimizing cross-entropy = maximizing likelihood = minimizing the KL divergence from the data distribution to the model.**

The third follows from $H(p, q) = H(p) + D_{\mathrm{KL}}(p \,\Vert\, q)$: the data entropy $H(p)$ does not depend on the model, so pushing down the cross-entropy pushes down exactly the KL term.

### Why not squared error for classification?

Two reasons, one practical and one principled.

- **Gradients.** With a softmax (or sigmoid) output and cross-entropy, the gradient with respect to the logits is $\mathbf{q} - \mathbf{p}$, prediction minus target, as derived in the [calculus chapter](./calculus). It is large whenever the model is wrong. With squared error, the gradient carries an extra factor of the sigmoid's derivative $\hat{y}(1 - \hat{y})$, which is nearly zero when the model is **confidently wrong**. The worse the mistake, the weaker the learning signal.
- **Penalty shape.** Squared error caps the cost of a confident mistake at 1. Cross-entropy makes it unbounded, which matches what a probability claim means: saying "1% chance" about something that happens should hurt far more than saying "40%".

Cross-entropy for logistic regression is also convex in the weights, while squared error through a sigmoid is not.

```python
def softmax(logits):
    shifted = np.exp(logits - np.max(logits))
    return shifted / shifted.sum()


logits = np.array([2.0, 1.0, 0.1])
probs = softmax(logits)
correct = 0
loss = -np.log(probs[correct])
assert np.isclose(loss, cross_entropy([1, 0, 0], probs, base=np.e))   # one-hot cross-entropy = -log q_c
assert np.isclose(loss, kl_divergence([1, 0, 0], probs, base=np.e))   # and equals KL, since H(one-hot) = 0

assert [round(float(-np.log(q)), 2) for q in (0.99, 0.7, 0.5, 0.1, 0.01)] == [0.01, 0.36, 0.69, 2.3, 4.61]


def bce(y, y_hat):
    return -(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))


assert np.isclose(bce(1, 0.9), -np.log(0.9)) and np.isclose(bce(0, 0.9), -np.log(0.1))

# Confidently wrong (true label 1, logit -6): cross-entropy still gives a strong gradient, squared error does not.
z = -6.0
y_hat = 1 / (1 + np.exp(-z))
grad_cross_entropy = y_hat - 1                                 # d/dz of -log(sigmoid(z))
grad_squared_error = 2 * (y_hat - 1) * y_hat * (1 - y_hat)     # d/dz of (sigmoid(z) - 1)^2
assert abs(grad_cross_entropy) > 0.99 and abs(grad_squared_error) < 0.005

# Maximum likelihood: the cross-entropy between observed frequencies and a model is minimized by those frequencies.
counts = np.array([50, 30, 20])
freqs = counts / counts.sum()
assert all(cross_entropy(freqs, rng.dirichlet(np.ones(3))) >= cross_entropy(freqs, freqs) for _ in range(500))
```

## Perplexity

A language model assigns a probability to each next token. Its average cross-entropy loss on held-out text, in nats per token, is hard to interpret directly. **Perplexity** converts it to a more intuitive scale by undoing the logarithm:

$$
\text{perplexity} = e^{H(p, q)} \quad (\text{loss in nats})
\qquad\text{or}\qquad 2^{H(p, q)} \quad (\text{loss in bits})
$$

**Interpretation.** Perplexity is the **effective number of equally likely choices** the model is hesitating between at each step. A model that is always uniformly unsure among $k$ tokens has loss $\log k$ and perplexity exactly $k$. So:

- A perplexity of 1 means the model is certain and always right.
- A model guessing uniformly over a vocabulary of 50,000 tokens has perplexity 50,000 (a loss of $\ln 50000 \approx 10.8$ nats). That is the loss you should see at the very start of training, which makes it a useful sanity check.
- A loss of 3.0 nats per token is a perplexity of $e^{3} \approx 20$: on average the model is as uncertain as if it were choosing among 20 equally likely tokens.

Lower is better. Perplexities are only comparable between models that use the same tokenizer and the same test text, because the number of tokens changes the per-token average.

```python
assert np.isclose(np.exp(cross_entropy([1, 0, 0, 0], uniform, base=np.e)), 4.0)   # uniform over k: perplexity k
assert round(float(np.log(50_000)), 1) == 10.8
assert round(float(np.exp(3.0)), 1) == 20.1

# Perplexity from per-token probabilities: the geometric mean of 1 / q.
token_probs = np.array([0.5, 0.25, 0.1, 0.4])
mean_loss = -np.mean(np.log(token_probs))
assert np.isclose(np.exp(mean_loss), np.prod(1 / token_probs) ** (1 / len(token_probs)))
```

## Joint entropy, conditional entropy and mutual information

So far there has been one variable. With two, the question becomes: **how much does knowing one tell you about the other?**

- **Joint entropy** $H(X, Y) = -\sum_{x, y} p(x, y) \log p(x, y)$ is the uncertainty about the pair.
- **Conditional entropy** $H(Y \mid X)$ is the uncertainty that remains about $Y$ once $X$ is known, averaged over the values of $X$:

$$
H(Y \mid X) = \sum_{x} p(x) \, H(Y \mid X = x)
$$

They obey a **chain rule** that mirrors $p(x, y) = p(x) \, p(y \mid x)$, with the log turning the product into a sum:

$$
H(X, Y) = H(X) + H(Y \mid X)
$$

The uncertainty about the pair is the uncertainty about $X$ plus what is left about $Y$ afterward.

- **Mutual information** is the reduction in uncertainty about one variable from learning the other:

$$
I(X; Y) = H(Y) - H(Y \mid X) = H(X) + H(Y) - H(X, Y)
$$

It can also be written as a KL divergence between the joint distribution and what the joint would be under independence:

$$
I(X; Y) = \sum_{x, y} p(x, y) \log \frac{p(x, y)}{p(x) \, p(y)} = D_{\mathrm{KL}}\big(p(x, y) \,\Vert\, p(x) \, p(y)\big)
$$

From this form and Gibbs' inequality, three facts follow at once: $I(X; Y) \ge 0$; it is symmetric in $X$ and $Y$; and it is **zero exactly when $X$ and $Y$ are independent**. A consequence is that **conditioning never increases entropy on average**: $H(Y \mid X) \le H(Y)$.

That last property makes mutual information a stronger measure of dependence than correlation. The probability chapter showed that $Y = X^2$ can have zero correlation with $X$ despite depending on it completely. Mutual information is not fooled: it detects any kind of dependence, linear or not.

<figure>
<svg viewBox="0 0 400 180" width="400" role="img" aria-label="Two overlapping circles. The left circle is the entropy of X, the right is the entropy of Y. The overlap is the mutual information. The left-only part is H of X given Y and the right-only part is H of Y given X. The whole area is the joint entropy.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <circle cx="150" cy="85" r="70"/>
    <circle cx="250" cy="85" r="70"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="112" y="90">H(X | Y)</text>
    <text x="200" y="90">I(X; Y)</text>
    <text x="288" y="90">H(Y | X)</text>
    <text x="110" y="14">H(X)</text>
    <text x="290" y="14">H(Y)</text>
    <text x="200" y="174">whole shape: H(X, Y)</text>
  </g>
</svg>
<figcaption>How the quantities fit together. Each circle is one variable's entropy. The overlap is the information they share. If the variables are independent, the circles do not overlap.</figcaption>
</figure>

**Worked example.** $X$ and $Y$ are each a fair bit, and they agree 80% of the time: $p(0,0) = p(1,1) = 0.4$ and $p(0,1) = p(1,0) = 0.1$. Then $H(X) = H(Y) = 1$ bit. Given $X$, the value of $Y$ is an 80/20 coin, so $H(Y \mid X) = 0.722$ bits. The mutual information is $1 - 0.722 = 0.278$ bits: knowing $X$ removes about 28% of the uncertainty about $Y$.

### Information gain in decision trees

A decision tree chooses the split that tells it the most about the label. **Information gain** is the mutual information between the split and the label:

$$
\text{gain} = H(\text{label}) - H(\text{label} \mid \text{split})
$$

**Worked example.** A node holds 10 examples: 5 positive and 5 negative, so the label entropy is 1 bit. A candidate split sends 4 positives and 1 negative left, and 1 positive and 4 negatives right. Each child is an 80/20 mix with entropy 0.722 bits, and each holds half the data, so the conditional entropy is 0.722 and the gain is $1 - 0.722 = 0.278$ bits. A split that produced two 50/50 children would have gain 0. A split that separated the classes perfectly would have gain 1.

```python
joint = np.array([[0.4, 0.1], [0.1, 0.4]])            # rows: x, columns: y
p_x, p_y = joint.sum(axis=1), joint.sum(axis=0)

H_xy = entropy(joint.ravel())
H_y_given_x = sum(p_x[i] * entropy(joint[i] / p_x[i]) for i in range(2))
mutual_info = entropy(p_y) - H_y_given_x

assert round(H_y_given_x, 3) == 0.722 and round(mutual_info, 3) == 0.278
assert np.isclose(H_xy, entropy(p_x) + H_y_given_x)                              # chain rule
assert np.isclose(mutual_info, entropy(p_x) + entropy(p_y) - H_xy)
assert np.isclose(mutual_info, kl_divergence(joint.ravel(), np.outer(p_x, p_y).ravel()))

independent = np.outer([0.3, 0.7], [0.6, 0.4])
assert abs(entropy(independent.sum(axis=0)) + entropy(independent.sum(axis=1)) - entropy(independent.ravel())) < 1e-12

# Zero correlation but positive mutual information: Y = X^2 with X uniform on {-1, 0, 1}.
# Joint over (x, y) with y in {0, 1}: (-1, 1), (0, 0), (1, 1), each with probability 1/3.
joint_sq = np.array([[0, 1 / 3], [1 / 3, 0], [0, 1 / 3]])
mi_sq = entropy(joint_sq.sum(axis=1)) + entropy(joint_sq.sum(axis=0)) - entropy(joint_sq.ravel())
assert np.isclose(mi_sq, entropy([1 / 3, 2 / 3])) and mi_sq > 0.9                # Y is fully determined by X

# Information gain of the decision-tree split.
gain = entropy([0.5, 0.5]) - (0.5 * entropy([0.8, 0.2]) + 0.5 * entropy([0.2, 0.8]))
assert round(gain, 3) == 0.278
```

## Where information theory shows up in ML

| Where | What is used |
|---|---|
| Classification and language-model training | cross-entropy loss (negative log-likelihood) |
| Language-model evaluation | perplexity |
| Decision trees | entropy and information gain |
| Knowledge distillation | KL divergence between teacher and student outputs |
| Variational autoencoders | a KL term pulling the latent distribution toward a prior |
| Policy-gradient reinforcement learning (TRPO, PPO) | a KL limit on how far a policy update may move |
| Exploration and sampling | entropy bonuses; temperature raises or lowers the entropy of the output distribution |
| Label smoothing | replaces one-hot targets with slightly higher-entropy ones |
| Feature selection, representation learning | mutual information |
| Compression | entropy as the lower bound on code length |

**Temperature** deserves a sentence, since it comes up with LLMs. Dividing the logits by a temperature $T$ before the softmax changes the entropy of the output: $T > 1$ flattens the distribution (higher entropy, more varied samples), $T < 1$ sharpens it (lower entropy), and $T \to 0$ approaches always picking the most likely token. See [Inference](../llms/inference).

For continuous variables, the sum in the entropy formula becomes an integral over the density. This **differential entropy** can be negative and changes with the units of measurement, so it is not a count of bits in the same sense. KL divergence and mutual information, being built from ratios, carry over to the continuous case without those problems.

```python
def with_temperature(z, T):
    return softmax(np.asarray(z) / T)


base_logits = [2.0, 1.0, 0.1]
assert entropy(with_temperature(base_logits, 0.5)) < entropy(with_temperature(base_logits, 1.0)) < entropy(with_temperature(base_logits, 2.0))
assert np.isclose(entropy(with_temperature(base_logits, 1000.0)), np.log2(3), atol=1e-5)   # hot: nearly uniform
assert with_temperature(base_logits, 0.01).max() > 0.999                                   # cold: nearly argmax
```

Two uses are worked through in [Representation learning and distillation](../deep-learning/representation-learning): [InfoNCE as a bound on mutual information](../deep-learning/representation-learning#infonce-as-a-bound-on-mutual-information) and [knowledge distillation](../deep-learning/representation-learning#knowledge-distillation).

## Common traps

- **Thinking KL divergence is a distance.** It is not symmetric and does not obey the triangle inequality. Always say which direction you mean.
- **Swapping the arguments of cross-entropy.** In $H(p, q)$ the truth $p$ supplies the weights and the model $q$ goes inside the log. In a library call, the target and the prediction are not interchangeable.
- **Mixing up entropy and cross-entropy.** Entropy involves one distribution. Cross-entropy involves two. A cross-entropy loss can never fall below the entropy of the data, so a loss that will not go to zero is not necessarily a bug: noisy labels have irreducible entropy.
- **Mixing bits and nats.** Textbooks use $\log_2$. PyTorch and NumPy use the natural log. A loss of 0.693 nats is 1 bit.
- **Taking the log of zero.** A predicted probability of exactly 0 for the true class gives an infinite loss. Compute losses from logits with a log-softmax routine, not by taking the log of a softmax output.
- **Passing probabilities where logits are expected.** Many library loss functions (for example PyTorch's `CrossEntropyLoss`) apply the softmax internally. Applying it yourself first gives a wrong, flatter loss with no error message.
- **Reading low entropy as correctness.** A model can be confidently wrong. Entropy of the output measures confidence. Cross-entropy against the labels measures correctness.
- **Comparing perplexities across tokenizers or datasets.** The per-token average depends on how the text is split.
- **Treating zero correlation as zero mutual information.** Correlation captures only linear dependence.
- **Expecting differential entropy to behave like discrete entropy.** It can be negative.

## Explain it simply

Information theory measures surprise.

If a friend tells you something you already knew, you learned nothing. If they tell you something you would have bet heavily against, you learned a lot. So the amount of information in a message is just how unexpected it was. The unit, a **bit**, is the amount you learn from the answer to one fair yes/no question.

**Entropy** is how surprised you expect to be, on average, before the news arrives. **The analogy:** the game of twenty questions. If your friend picks one of eight animals with no favorites, you need three yes/no questions to pin it down, because each question can halve the possibilities. That is 3 bits of entropy. But if you know your friend picks "dog" half the time, you ask "is it a dog?" first and often finish in one question. The more predictable the source, the fewer questions you need on average, and the lower its entropy.

**Cross-entropy** is how many questions you end up asking when your picture of your friend's habits is wrong. If you think they love cats but they actually love dogs, you ask about cats first and waste questions. **KL divergence** is exactly the number of wasted questions: the price of a wrong belief. It is zero only when your picture is right.

That is why a neural network is trained by lowering cross-entropy. The network holds beliefs about what comes next. Reality keeps answering. Every time reality surprises the network, the surprise is the loss, and training adjusts the beliefs so that the truth becomes less surprising next time. A model with low loss is one that is rarely caught off guard.

## Practice questions

1. How many bits of information are in learning that a fair die showed an even number? That it showed a 4?
2. Compute the entropy in bits of a distribution with probabilities $\frac12, \frac14, \frac14$. What is the largest entropy any distribution over three outcomes can have?
3. The truth is $p = (0.5, 0.5)$ and the model is $q = (0.25, 0.75)$. Compute $H(p)$, $H(p, q)$ and $D_{\mathrm{KL}}(p \,\Vert\, q)$ in bits and verify the identity connecting them.
4. A classifier assigns probabilities $(0.7, 0.2, 0.1)$ to three classes and the true class is the second. What is the cross-entropy loss in nats? What would it be for a perfect prediction, and for a uniform one?
5. Explain why minimizing cross-entropy is the same as maximum likelihood estimation.
6. Is KL divergence symmetric? Describe what goes wrong in $D_{\mathrm{KL}}(p \,\Vert\, q)$ when $q$ assigns zero probability to something $p$ does not.
7. A language model has an average loss of 2.3 nats per token. What is its perplexity and how do you interpret it? What loss should an untrained model with a 10,000-token vocabulary show?
8. A node in a decision tree has 8 positive and 8 negative examples. A split sends 6 positive and 2 negative left, and 2 positive and 6 negative right. Compute the information gain.
9. $X$ and $Y$ are independent. What are $I(X; Y)$ and $H(X, Y)$ in terms of $H(X)$ and $H(Y)$? What if $Y$ is an exact copy of $X$?
10. Why is cross-entropy preferred to squared error for training a classifier with a sigmoid or softmax output?

::: details Answers
1. "Even" has probability $\frac12$: $\log_2 2 = 1$ bit. "Showed a 4" has probability $\frac16$: $\log_2 6 \approx 2.58$ bits.
2. $H = \frac12 \cdot 1 + \frac14 \cdot 2 + \frac14 \cdot 2 = 1.5$ bits. The maximum is the uniform distribution: $\log_2 3 \approx 1.585$ bits.
3. $H(p) = 1$ bit. $H(p, q) = 0.5 \log_2 4 + 0.5 \log_2 \frac43 = 1 + 0.2075 = 1.2075$ bits. $D_{\mathrm{KL}} = 0.5 \log_2 \frac{0.5}{0.25} + 0.5 \log_2 \frac{0.5}{0.75} = 0.5 - 0.2925 = 0.2075$ bits. Check: $1.2075 = 1 + 0.2075$.
4. $-\ln 0.2 \approx 1.609$ nats. A perfect prediction gives $-\ln 1 = 0$. A uniform prediction gives $-\ln \frac13 = \ln 3 \approx 1.099$. The model does worse than uniform here because it was confident in the wrong class.
5. The likelihood of independent data is the product of the probabilities the model assigns to the observed labels. Taking the log turns it into a sum, and negating and averaging gives the mean of $-\log q(y_i \mid x_i)$, which is the cross-entropy loss with one-hot targets. Maximizing one is minimizing the other. Equivalently, both minimize the KL divergence from the empirical data distribution to the model.
6. No: $D_{\mathrm{KL}}(p \,\Vert\, q) \ne D_{\mathrm{KL}}(q \,\Vert\, p)$ in general. If $q(x) = 0$ where $p(x) > 0$, the term $p(x) \log \frac{p(x)}{q(x)}$ is infinite: the model called something impossible that does happen.
7. Perplexity $= e^{2.3} \approx 10$: on average the model is as uncertain as if choosing uniformly among about 10 tokens. An untrained model should be near uniform: $\ln 10000 \approx 9.21$ nats.
8. Parent entropy: 1 bit. Each child is a 75/25 mix: $H = -(0.75 \log_2 0.75 + 0.25 \log_2 0.25) \approx 0.811$ bits, and each holds half the examples. Gain $= 1 - 0.811 = 0.189$ bits.
9. Independent: $I(X; Y) = 0$ and $H(X, Y) = H(X) + H(Y)$. Exact copy: knowing $X$ leaves no uncertainty about $Y$, so $H(Y \mid X) = 0$, $I(X; Y) = H(X)$ and $H(X, Y) = H(X)$.
10. With cross-entropy the gradient with respect to the logits is prediction minus target, which stays large when the model is confidently wrong. Squared error multiplies in the activation's derivative, which vanishes when the output saturates, so badly wrong predictions learn slowly. Cross-entropy is also the maximum likelihood loss for a categorical model, penalizes confident mistakes without bound, and is convex for logistic regression.
:::

```python
def test_practice_answers():
    assert np.isclose(np.log2(6), 2.585, atol=1e-3)
    assert entropy([0.5, 0.25, 0.25]) == 1.5 and np.isclose(np.log2(3), 1.585, atol=1e-3)

    p3, q3 = [0.5, 0.5], [0.25, 0.75]
    assert round(cross_entropy(p3, q3), 4) == 1.2075 and round(kl_divergence(p3, q3), 4) == 0.2075
    assert np.isclose(cross_entropy(p3, q3), entropy(p3) + kl_divergence(p3, q3))

    assert round(float(-np.log(0.2)), 3) == 1.609 and round(float(np.log(3)), 3) == 1.099
    assert round(float(np.exp(2.3)), 1) == 10.0 and round(float(np.log(10_000)), 2) == 9.21
    assert round(1 - entropy([0.75, 0.25]), 3) == 0.189

    copy = np.array([[0.5, 0.0], [0.0, 0.5]])                   # Y is an exact copy of a fair bit X
    assert np.isclose(entropy(copy.ravel()), 1.0)                        # H(X, Y) = H(X)
```

## Further reading

- [Claude Shannon, "A Mathematical Theory of Communication"](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf), *Bell System Technical Journal*, 1948: the paper that founded the field. The first sections are readable and introduce entropy from the same requirements used here.
- [David MacKay, *Information Theory, Inference, and Learning Algorithms*](https://www.inference.org.uk/mackay/itila/book.html) (free PDF from the author's site): chapters 1, 2 and 4 cover entropy, KL divergence and source coding with many worked examples.
- [Christopher Olah, "Visual Information Theory"](https://colah.github.io/posts/2015-09-Visual-Information/): a visual explanation of codes, entropy, cross-entropy and KL divergence.
- [Goodfellow, Bengio and Courville, *Deep Learning*](https://www.deeplearningbook.org/), section 3.13 (Information Theory) and section 5.5 (Maximum Likelihood Estimation).
- [MIT OpenCourseWare 6.050J, Information and Entropy](https://ocw.mit.edu/courses/6-050j-information-and-entropy-spring-2008/): an introductory course with notes on bits, codes and entropy.
- [Jurafsky and Martin, *Speech and Language Processing*](https://web.stanford.edu/~jurafsky/slp3/) (free draft online): the n-gram chapter covers perplexity and its relation to entropy.
