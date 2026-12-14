---
title: "Speculative decoding in practice"
description: "Draft-then-verify decoding: the acceptance rule and why it is exact, acceptance-rate and speedup math, Medusa and EAGLE style heads, and when it stops helping."
reviewed: "2026-12-12"
---

# Speculative decoding in practice

**Speculative decoding** speeds up LLM generation by letting a small fast draft model propose several tokens and having the large model verify them all in one pass. A careful acceptance rule makes the output distribution exactly the same as the large model's.

## Where this fits

[Prefill, decode and the KV cache](./prefill-and-decode) found two facts about decode that look like pure bad news. Tokens come out one at a time, each needing a full pass over the weights. And at small batch that pass is limited by memory bandwidth, so most of the accelerator's arithmetic sits idle.

Speculative decoding turns the second fact into a cure for the first. If a cheap process can guess the next several tokens, the large model can check all the guesses **in one forward pass**, because checking $k$ tokens is a small prefill, and prefill over a few tokens costs about the same as a single decode step when compute is idle. Every correct guess is a token the large model did not need a separate step for.

The remarkable part is that, done properly, the output is distributed exactly as if the large model had generated it alone. This chapter covers the rule that guarantees this, the math that predicts the speedup, the main ways to produce guesses (a separate draft model, Medusa heads, EAGLE heads), and the conditions under which the technique helps or hurts. Sampling itself is covered in [Inference](../llms/inference), and the probability used here in [Probability](../math/probability).

## The idea

Call the large model the **target**, with next-token distribution $p(\cdot \mid \text{context})$. Call the cheap guesser the **draft**, with distribution $q(\cdot \mid \text{context})$. One round of speculative decoding:

1. **Draft.** Run the draft autoregressively for $\gamma$ steps, producing candidate tokens $x_1, \dots, x_\gamma$.
2. **Verify.** Run the target once on the context plus all $\gamma$ candidates. Because of the causal mask, this single pass yields the target's distribution at every one of the $\gamma + 1$ positions: what it would have predicted before $x_1$, after $x_1$, after $x_1 x_2$, and so on.
3. **Accept a prefix.** Go through the candidates in order. Accept each one that passes a test against the target's distribution. At the first failure, discard that candidate and everything after it, and emit a corrected token from the target instead.
4. **Bonus token.** If all $\gamma$ candidates pass, the target's distribution after $x_\gamma$ is already computed, so sample one more token from it for free.

Each round costs one target pass and yields between 1 and $\gamma + 1$ tokens. Ordinary decoding yields exactly 1 token per target pass, so a round is never worse in target passes. The KV cache entries computed for rejected positions are discarded.

Why should a small model ever guess right? Because much of text is easy. After "The capital of France is", or in the middle of a variable name already used ten times, or closing a bracket, a model one-twentieth the size agrees with the large one. The large model's capacity is needed only at the hard tokens.

## The acceptance rule

### Greedy decoding

If the target decodes greedily, the test is simple: accept $x_i$ if it equals the target's argmax at that position. On the first mismatch, emit the target's argmax. The output is identical to plain greedy decoding, token for token (up to floating point differences from batching).

### Sampling

With temperature sampling, an exact-match test would be wrong: it would only accept when two independent samples coincide, and it would bias the output. The right rule, from Leviathan et al. (2023) and Chen et al. (2023), is a form of rejection sampling. For a candidate $x$ drawn from $q$:

- Accept $x$ with probability $\min\!\left(1, \dfrac{p(x)}{q(x)}\right)$.
- If rejected, draw the replacement from the **residual distribution**

$$
p'(x) = \frac{\max\big(0,\; p(x) - q(x)\big)}{\sum_{x'} \max\big(0,\; p(x') - q(x')\big)}
$$

Read it this way. Where the draft proposes a token **less** often than the target wants ($q(x) \le p(x)$), always accept. Where the draft proposes it **too often**, accept only the fraction $p(x)/q(x)$ that the target wants. The rejected probability mass is redistributed to exactly the tokens the draft under-proposed.

### Why the output is exactly the target distribution

Compute the probability that the emitted token is some particular $x$. There are two ways it can happen.

- The draft proposed $x$ and it was accepted: $q(x) \cdot \min(1, p(x)/q(x)) = \min\big(p(x), q(x)\big)$.
- Some proposal was rejected and the replacement was $x$. The total rejection probability is $1 - \sum_{x'} \min(p(x'), q(x'))$, which equals $\sum_{x'} \max(0, p(x') - q(x'))$, the denominator of $p'$. So this path contributes $\max(0, p(x) - q(x))$.

Add them:

$$
\min\big(p(x), q(x)\big) + \max\big(0,\; p(x) - q(x)\big) = p(x)
$$

The emitted token is distributed exactly according to $p$, whatever $q$ is. A bad draft cannot change what is generated. It can only make generation slower.

### The acceptance rate

The probability that a proposal is accepted is

$$
\alpha = \sum_x \min\big(p(x), q(x)\big) = 1 - \tfrac{1}{2} \sum_x \lvert p(x) - q(x) \rvert
$$

which is one minus the total variation distance between the two distributions. It is the overlap between the two histograms. Identical distributions give $\alpha = 1$. Distributions with no common support give $\alpha = 0$.

**Worked example.** Over five tokens, let $p = (0.5, 0.2, 0.15, 0.1, 0.05)$ and $q = (0.3, 0.4, 0.1, 0.1, 0.1)$. The overlaps are $0.3, 0.2, 0.1, 0.1, 0.05$, so $\alpha = 0.75$. The residual is proportional to $(0.2, 0, 0.05, 0, 0)$: on rejection, the replacement is token 0 with probability 0.8 and token 2 with probability 0.2.

```python
import numpy as np


def acceptance_rate(p, q):
    return float(np.minimum(p, q).sum())


def residual(p, q):
    r = np.maximum(p - q, 0.0)
    return r / r.sum()


def speculative_round(p, q, gamma, rng):
    """One draft-then-verify round. For clarity, p and q do not depend on context here."""
    out = []
    for _ in range(gamma):
        x = rng.choice(len(q), p=q)                       # draft proposes
        if rng.random() < min(1.0, p[x] / q[x]):          # target accepts...
            out.append(x)
        else:                                             # ...or rejects and corrects
            out.append(rng.choice(len(p), p=residual(p, q)))
            return out
    out.append(rng.choice(len(p), p=p))                   # all accepted: bonus token
    return out


P_TARGET = np.array([0.5, 0.2, 0.15, 0.1, 0.05])
Q_DRAFT = np.array([0.3, 0.4, 0.1, 0.1, 0.1])


def test_worked_example_rates():
    assert np.isclose(acceptance_rate(P_TARGET, Q_DRAFT), 0.75)
    assert np.allclose(residual(P_TARGET, Q_DRAFT), [0.8, 0, 0.2, 0, 0])
    # Total variation form of the same quantity.
    assert np.isclose(1 - 0.5 * np.abs(P_TARGET - Q_DRAFT).sum(), 0.75)
```

## How much faster

### Tokens per round

Assume each proposal is accepted independently with probability $\alpha$ (a simplification: real acceptance varies with context). A round emits $1 + \alpha + \alpha^2 + \dots + \alpha^\gamma$ tokens in expectation, because the $i$-th extra token is emitted only if the first $i$ proposals were all accepted:

$$
\mathbb{E}[\text{tokens per round}] = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha}
$$

### Speedup

Let $c$ be the cost of one draft step relative to one target pass. A round costs $\gamma c + 1$ target-pass equivalents (assuming verifying $\gamma + 1$ positions costs the same as one ordinary step, which holds while compute is idle). Ordinary decoding gets 1 token per unit cost, so

$$
\text{speedup} = \frac{1 - \alpha^{\gamma + 1}}{(1 - \alpha)(\gamma c + 1)}
$$

**Worked numbers.** With $\alpha = 0.8$, $\gamma = 4$ and $c = 0.05$: tokens per round $= (1 - 0.8^5)/0.2 = 3.36$. Cost per round $= 1.2$. Speedup $= 2.8$.

The formula exposes the three levers:

- **$\alpha$** dominates. As $\alpha \to 1$, tokens per round approach $\gamma + 1$. At $\alpha = 0.5$ the series can never exceed 2 however long the draft.
- **$c$** must be small. A draft that costs a third of the target eats most of the gain.
- **$\gamma$** has an optimum. Longer drafts add tokens with geometrically shrinking probability and linearly growing cost.

```python
def expected_tokens_per_round(alpha, gamma):
    return (1 - alpha ** (gamma + 1)) / (1 - alpha)


def speedup(alpha, gamma, c):
    return expected_tokens_per_round(alpha, gamma) / (gamma * c + 1)


def best_gamma(alpha, c, max_gamma=30):
    return max(range(1, max_gamma + 1), key=lambda g: speedup(alpha, g, c))


def test_speedup_math():
    assert np.isclose(expected_tokens_per_round(0.8, 4), 3.3616)
    assert np.isclose(speedup(0.8, 4, 0.05), 2.8013, atol=1e-4)
    assert expected_tokens_per_round(0.5, 1000) < 2 + 1e-9        # capped by 1 / (1 - alpha)
    assert [best_gamma(a, 0.05) for a in (0.5, 0.7, 0.9)] == [3, 6, 13]   # better drafts earn longer runs
    assert speedup(0.8, 4, 0.5) < 1.2                             # an expensive draft kills the gain


def test_simulation_matches_theory():
    rng = np.random.default_rng(0)
    rounds = [speculative_round(P_TARGET, Q_DRAFT, gamma=4, rng=rng) for _ in range(20000)]
    tokens = np.concatenate(rounds)
    # 1. Correctness: emitted tokens follow the TARGET distribution, not the draft's.
    empirical = np.bincount(tokens, minlength=5) / len(tokens)
    assert np.abs(empirical - P_TARGET).max() < 0.01
    assert np.abs(empirical - Q_DRAFT).max() > 0.15
    # 2. Speed: mean tokens per round matches the formula at alpha = 0.75.
    mean_len = np.mean([len(r) for r in rounds])
    assert abs(mean_len - expected_tokens_per_round(0.75, 4)) < 0.05
```

The simulation draws 20,000 rounds with the worked example's distributions. The emitted tokens match $p$ to within sampling noise even though every proposal came from $q$, and the average round emits about 3.05 tokens, as the formula predicts for $\alpha = 0.75$ and $\gamma = 4$.

## Where the drafts come from

### A separate draft model

The original setup: a smaller model from the same family, sharing the tokenizer. It is simple and needs no training if a suitable small model exists. Its problems are practical. A second set of weights and a second KV cache occupy memory. The draft's own autoregressive steps are bandwidth bound like any decode, so $c$ is not as small as the parameter ratio suggests. And a generic small model was not trained to agree with this particular target, so $\alpha$ can be mediocre, particularly after the target has been fine-tuned.

### Lookup drafts

No model at all: propose the continuation by copying. If the last few generated tokens also appear earlier in the prompt, guess that the following tokens will match too. This is nearly free ($c \approx 0$) and works very well when outputs repeat inputs, as in code editing, summarization with quotes, and retrieval-augmented answers. It proposes nothing useful otherwise.

### Medusa: extra heads on the target

Medusa (Cai et al., 2024) removes the separate model. It adds a few small **extra decoding heads** on top of the target's final hidden state. The ordinary head predicts the token at position $t+1$. Medusa head $k$ predicts the token at position $t + 1 + k$ directly from the same hidden state, skipping the tokens in between.

- **Drafting is almost free.** All heads read a hidden state the target already computed. There are no draft steps at all.
- **Candidates form a tree.** Each head offers its top few tokens. Combining the choices across heads yields many candidate continuations, arranged as a tree. A special attention mask lets one target pass verify every branch at once, with each node attending only to its own ancestors.
- **Training.** Either train only the heads with the backbone frozen (cheap, the base model is unchanged), or fine-tune heads and backbone together for higher head accuracy.
- **Acceptance.** Medusa introduces a relaxed "typical acceptance" rule that accepts candidates the target finds sufficiently likely. This is faster than exact rejection sampling but no longer reproduces the target's sampling distribution exactly. With greedy verification the output still matches greedy decoding.

The weakness is in what head $k$ sees. It predicts a token several positions ahead **without knowing which tokens will be chosen in between**. That uncertainty makes later heads much less accurate than the first.

### EAGLE: autoregress on features

EAGLE (Li et al., 2024) keeps the draft tiny but restores autoregression. Its observations:

- The target's top-layer **feature** (the hidden state just before the output head) is more regular and easier to predict than the token sequence.
- Predicting features alone has the same uncertainty problem as Medusa: the next feature depends on which token was actually sampled. So EAGLE feeds the draft head the features **and the sampled tokens, shifted one step ahead**, which resolves the ambiguity.

The draft is a single transformer layer. It takes the feature sequence and the token sequence, predicts the next feature, and passes it through the target's own frozen output head to get a token distribution. It then continues autoregressively on its own predictions. The successors refine this recipe:

- **EAGLE-2** builds the draft tree dynamically. It uses the draft's own confidence, which tracks acceptance probability well, to expand promising branches and prune the rest, instead of a fixed tree shape.
- **EAGLE-3** drops the feature-prediction loss and trains the head to predict tokens directly, simulates multi-step drafting during training so the head learns on its own imperfect inputs, and feeds it a fusion of features from several layers of the target.

EAGLE verifies with the exact speculative sampling rule, generalized to trees, so the output distribution is preserved.

| Draft source | Extra memory | Draft cost | Needs training | Notes |
|---|---|---|---|---|
| Separate small model | A second model and KV cache | $\gamma$ small-model steps | No, if one exists | Simple. Acceptance depends on how well the two models agree |
| Lookup in the prompt | None | About zero | No | Only helps when the output copies the input |
| Medusa heads | A few small heads | About zero | Heads (optionally backbone) | Later heads guess blind. Typical acceptance is approximate |
| EAGLE-style head | One transformer layer | $\gamma$ one-layer steps | The head | Conditions on sampled tokens. Tree drafts with exact verification |

### Tree verification

Trees are worth a closer look because they change the math. With one linear draft, a single rejection ends the round. With a tree, each position has several candidates, and the round continues if **any** child is accepted. The target verifies the whole tree in one pass using an attention mask that follows the tree's parent links. The effective acceptance per level rises, at the cost of verifying more tokens per pass. That cost is the subject of the next section.

## When it helps and when it hurts

The speedup formula assumed that verifying $\gamma + 1$ tokens costs the same as decoding one. That is true only while the accelerator has idle arithmetic, which is the small-batch, bandwidth-bound regime.

Under load, [continuous batching](./batching-and-scheduling) has already filled the idle compute with other requests' tokens. Now verification is no longer free: a batch of $B$ sequences each verifying $\gamma + 1$ positions is a pass over $B(\gamma + 1)$ tokens. Once that exceeds the crossover batch, the pass takes proportionally longer, and tokens spent verifying rejected guesses are pure waste that other requests could have used.

The model below reuses the roofline from the first chapter (same illustrative hardware, a 7-billion-parameter target and a draft one-twentieth its size) to show the effect.

```python
def roofline_step(tokens, params, flops=1e14, bandwidth=1e12, bytes_per_param=2):
    return max(params * bytes_per_param / bandwidth, 2 * params * tokens / flops)


def speedup_under_load(batch, alpha=0.8, gamma=4, target=7e9, draft=3.5e8):
    plain = roofline_step(batch, target)                               # one token per sequence
    spec_round = (gamma * roofline_step(batch, draft)                  # gamma draft steps
                  + roofline_step(batch * (gamma + 1), target))        # one verification pass
    return expected_tokens_per_round(alpha, gamma) * plain / spec_round


def test_speculation_fades_under_load():
    low, mid, high = speedup_under_load(1), speedup_under_load(32), speedup_under_load(128)
    assert np.isclose(low, 2.8, atol=0.01)       # idle compute: the textbook speedup
    assert 1.0 < mid < low                       # verification starts to cost real time
    assert high < 1.0                            # compute bound: speculation is a slowdown
```

In this model the speedup is 2.8 at batch 1, falls to about 1.9 at batch 32, crosses 1.0 near batch 64 and settles at about 0.65. The specific batch sizes come from made-up hardware numbers. The shape is the lesson: **speculative decoding converts spare compute into latency, and it has nothing to convert when there is no spare compute.**

Practical guidance that follows:

- It is a **latency** optimization for lightly loaded or single-user serving. It is usually not a throughput optimization for a saturated server.
- **Adapt to load.** Shorten or disable speculation as the batch grows, and track acceptance per request to stop speculating where it is failing.
- **Task matters.** Code, structured output, extraction and translation of formulaic text have high acceptance. Creative writing at high temperature has low acceptance, because the target's own distribution is flat and any single guess is unlikely.
- **Temperature matters.** Lower temperature concentrates $p$, which raises overlap with a decent draft.
- **Measure acceptance directly.** It is the single number that predicts whether the technique pays.
- **Other changes to the target shift $\alpha$.** Fine-tuning or [quantizing](./quantization) the target changes its distribution, so a draft trained against the old target agrees less with the new one.

## Common traps

- **Thinking the draft affects output quality.** With exact verification, quality is the target's. The draft only affects speed. This does not hold for relaxed rules such as typical acceptance.
- **Using exact-match acceptance while sampling.** It biases the output distribution. Use the $\min(1, p/q)$ rule with residual resampling.
- **Estimating $c$ from parameter counts.** A small model's decode step is bandwidth bound too, and there is per-step overhead. Measure wall-clock time.
- **Quoting a batch-1 speedup for a production server.** The gain shrinks, and can reverse, as load rises.
- **Longer drafts are always better.** Tokens per round is capped at $1/(1-\alpha)$. Cost keeps growing.
- **Forgetting the memory.** A separate draft model's weights and KV cache reduce the room for the target's KV cache, which lowers the maximum batch.
- **Expecting bit-identical outputs with a fixed seed.** The procedure consumes random numbers differently from plain sampling. The distribution is the same. Individual samples differ.

## Explain it simply

Picture a senior editor and a fast junior writer. Without help, the editor writes every word personally, slowly, one at a time. With speculative decoding, the junior writes the next few words as a guess. The editor reads all of them in a single glance, which takes no longer than writing one word, and keeps the guess up to the first word they would have written differently. That word gets replaced with the editor's own choice, and the junior starts guessing again from there. The final text is exactly what the editor would have written alone, because nothing survives without the editor's approval. It just gets written faster, as long as the junior guesses well and the editor has attention to spare. If the editor is already reviewing a hundred other manuscripts at once, checking guesses that turn out wrong is time taken from them, and the trick stops paying.

## Practice questions

1. Describe the four steps of one speculative decoding round and say how many target passes it uses.
2. Why can the target verify $\gamma$ candidate tokens in one forward pass?
3. State the acceptance rule for sampling and the distribution used after a rejection.
4. Prove that the emitted token is distributed according to $p$.
5. Let $p = (0.6, 0.3, 0.1)$ and $q = (0.2, 0.3, 0.5)$. Compute $\alpha$ and the residual distribution.
6. With $\alpha = 0.6$, $\gamma = 3$ and $c = 0.1$, compute the expected tokens per round and the speedup.
7. Why is there an optimal draft length, and how does it move as $\alpha$ increases?
8. What limits the accuracy of Medusa's later heads, and how does EAGLE address it?
9. Why does speculative decoding help less, or hurt, on a heavily loaded server?
10. A team fine-tunes its target model and notices that speculative decoding's speedup drops although nothing else changed. Why?

::: details Answers
1. Draft $\gamma$ tokens with the cheap model. Run the target once over the context plus the drafts. Accept the longest prefix that passes the acceptance test and replace the first failing token with a corrected sample. If all passed, sample a bonus token from the target's distribution at the last position. One target pass.
2. The causal mask makes the output at each position depend only on earlier tokens. Feeding all the candidates at once gives, at each position, the distribution the target would have produced had it generated the preceding candidates itself.
3. Accept $x \sim q$ with probability $\min(1, p(x)/q(x))$. On rejection, sample from $\max(0, p - q)$ normalized.
4. $P(\text{emit } x) = q(x)\min(1, p(x)/q(x)) + P(\text{reject}) \cdot p'(x)$. The first term is $\min(p(x), q(x))$. $P(\text{reject}) = 1 - \sum \min(p, q) = \sum \max(0, p - q)$, which cancels the normalizer of $p'$, leaving $\max(0, p(x) - q(x))$. The sum of the two terms is $p(x)$.
5. Overlaps: $0.2, 0.3, 0.1$, so $\alpha = 0.6$. $\max(0, p - q) = (0.4, 0, 0)$, so the residual puts all its mass on token 0.
6. Tokens per round: $(1 - 0.6^4)/0.4 = 0.8704/0.4 = 2.176$. Cost: $3 \times 0.1 + 1 = 1.3$. Speedup: about 1.67.
7. The $i$-th drafted token is used with probability $\alpha^i$, which shrinks geometrically, while each drafted token costs a constant $c$. Beyond some length the expected gain of one more token is below its cost. Higher $\alpha$ makes later tokens more likely to be used, so the optimal length grows.
8. Head $k$ predicts the token $k$ positions ahead from one hidden state, without knowing which intermediate tokens will actually be chosen, so its target is ambiguous. EAGLE drafts autoregressively at the feature level and feeds in the sampled tokens (shifted one step), so each prediction is conditioned on the choices already made.
9. The speedup relies on verification being nearly free because compute is idle at small batch. Under load, batching has already used that compute. Verifying $\gamma + 1$ positions per sequence then lengthens the step in proportion, and work spent on rejected tokens displaces useful work for other requests.
10. Fine-tuning changed the target's distribution $p$. The draft (or draft head) was matched to the old target, so the overlap $\sum \min(p, q)$ fell, lowering the acceptance rate. The draft needs to be retrained or distilled against the new target.
:::

## Further reading

- Leviathan, Kalman and Matias, "Fast Inference from Transformers via Speculative Decoding" (ICML 2023). The acceptance rule, its proof and the speedup analysis. Free on arXiv: https://arxiv.org/abs/2211.17192
- Chen et al., "Accelerating Large Language Model Decoding with Speculative Sampling" (2023). An independent derivation. Free on arXiv: https://arxiv.org/abs/2302.01318
- Cai et al., "Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads" (ICML 2024). Free on arXiv: https://arxiv.org/abs/2401.10774
- Li et al., "EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty" (ICML 2024). Free on arXiv: https://arxiv.org/abs/2401.15077
- Li et al., "EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees" (EMNLP 2024). Free on arXiv: https://arxiv.org/abs/2406.16858
- Li et al., "EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test" (2025). Free on arXiv: https://arxiv.org/abs/2503.01840
- Miao et al., "SpecInfer: Accelerating Generative Large Language Model Serving with Tree-based Speculative Inference and Verification" (ASPLOS 2024), for token trees. Free on arXiv: https://arxiv.org/abs/2305.09781
- Stern, Shazeer and Uszkoreit, "Blockwise Parallel Decoding for Deep Autoregressive Models" (NeurIPS 2018), an early draft-and-verify scheme with greedy acceptance. Free on arXiv: https://arxiv.org/abs/1811.03115
