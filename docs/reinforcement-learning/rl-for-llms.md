---
title: "RL for language models"
description: "Text generation as an MDP, RLHF with a reward model and PPO, why the KL penalty matters, DPO as an RL-free alternative, and GRPO with verifiable rewards."
reviewed: "2026-12-12"
---

# RL for language models

**Reinforcement learning for language models** treats generating a response as a sequence of actions and optimizes the model for a reward instead of for imitation. This chapter covers RLHF with a reward model and PPO, the KL penalty, DPO, and GRPO with verifiable rewards for reasoning.

## Where this fits

This chapter is where the two halves of this book's story about learning meet. Everything in this part so far has built a toolkit: [Markov decision processes](./mdps) for stating the problem, value learning in [Temporal-difference learning and Q-learning](./td-and-q-learning), the policy gradient in [Policy gradients](./policy-gradients), and stable updates in [Actor-critic methods and PPO](./actor-critic-and-ppo). The chapters on language models explain how a model is pretrained to predict the next token ([Tokenization and pretraining](../llms/tokenization-and-pretraining)) and how it is adapted afterward ([Fine-tuning](../llms/fine-tuning)).

A pretrained language model imitates text. Imitation has a ceiling: the model can be no better than its data, and it has no notion of what its text is **for**. Reinforcement learning removes the ceiling by optimizing for outcomes. Was this answer preferred? Is this proof correct? Did the code pass the tests?

[Fine-tuning](../llms/fine-tuning) introduces RLHF and DPO from the language-model side, including the reward model's loss and the DPO loss. This chapter looks at the same methods as RL algorithms: what the MDP is, where each piece of PPO goes, what can go wrong, and how newer methods (GRPO, verifiable rewards) change the recipe. It also proves the one result everything else here leans on, the closed-form optimum of the KL-regularized objective, and derives DPO from it step by step.

## Text generation is an MDP

A language model generating a response fits the MDP template exactly.

| MDP concept | For a language model |
|---|---|
| State $s_t$ | The prompt plus all tokens generated so far |
| Action $a_t$ | The next token |
| Policy $\pi_\theta(a \mid s)$ | The model's next-token distribution. The network **is** the policy |
| Transition | Deterministic: append the token to the text |
| Episode | One complete response, ending at the end-of-sequence token |
| Reward | Usually one number for the whole response, given at the end |

A softmax over a vocabulary is precisely the parameterized stochastic policy of [Policy gradients](./policy-gradients), and $\log \pi_\theta(y \mid x) = \sum_t \log \pi_\theta(y_t \mid x, y_{<t})$ is the trajectory log-probability that REINFORCE differentiates. So the policy gradient applies without modification:

$$
\nabla_\theta J = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\Big[ \big(R(x, y) - b\big) \sum_t \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t}) \Big]
$$

Sample a response, score it, and raise or lower the log-probability of every token in it according to the score. Note the contrast with supervised fine-tuning, which raises the log-probability of tokens in a **given** target. Here the model learns from its own samples, weighted by how good they were.

This MDP has an unusual profile, and each feature shapes the algorithms:

- **A huge action space** (tens of thousands of tokens) rules out Q-learning's argmax as the main tool and favors policy-gradient methods.
- **Deterministic, known transitions.** There is no environment to model. All the difficulty is in the reward.
- **Sparse, terminal reward.** One score for hundreds of token-level decisions. Credit assignment within the response is left to the algorithm.
- **A very strong starting policy.** Unlike a robot that starts by flailing, a pretrained model already produces sensible text. RL here is refinement, and protecting what the model already knows is as important as improving it.
- **Expensive reward.** Rollouts are just sampling. The costly part is judging them.

## Where the reward comes from

Everything depends on the scoring function. There are four sources in use.

| Source | Example | Strength | Weakness |
|---|---|---|---|
| Humans, directly | A person rates each sample | The real target | Far too slow for an RL loop |
| A learned reward model | A network trained on human preferences | Scores anything, instantly | Imperfect, and exploitable |
| A verifier | Unit tests, exact-match answers, a proof checker | Correct by construction | Only exists for some tasks |
| Another model as judge | An LLM grading against a rubric | Flexible | Biased and exploitable in its own ways |

RLHF uses the second. Reasoning-focused training uses the third. The trade-off between them is the main thread of the rest of this chapter.

## RLHF

Reinforcement learning from human feedback, in the form established by InstructGPT (Ouyang et al., 2022), has three stages.

1. **Supervised fine-tuning.** Train the pretrained model on human-written demonstrations. This gives the starting policy, which also serves as the **reference policy** $\pi_{\text{ref}}$.
2. **Reward model.** Collect several responses per prompt, have humans rank them, and train a network $r_\phi(x, y)$ so that preferred responses score higher. The loss is logistic regression on score differences (the Bradley-Terry model, derived in [Fine-tuning](../llms/fine-tuning)).
3. **Policy optimization.** Use PPO to maximize the reward model's score while staying close to the reference policy.

Humans appear only in stage 2. The reward model is a stand-in for human judgment that is fast enough to sit inside a training loop.

### The objective

$$
\max_\theta\;\; \mathbb{E}_{x \sim \mathcal{D},\ y \sim \pi_\theta(\cdot \mid x)}\big[ r_\phi(x, y) \big] \;-\; \beta\, D_{\text{KL}}\big(\pi_\theta(\cdot \mid x) \,\Vert\, \pi_{\text{ref}}(\cdot \mid x)\big)
$$

Reward, minus a penalty for drifting from the reference policy.

### How PPO is applied

Each piece of PPO from the previous chapter has a specific place.

**Rollouts.** Sample a batch of prompts and generate a response to each with the current policy. Store the tokens and their log-probabilities.

**Rewards, per token.** The KL penalty is folded into the reward so that standard PPO can be used unchanged. Since $D_{\text{KL}}(\pi_\theta \Vert \pi_{\text{ref}})$ is the expected value of $\log \pi_\theta(y_t \mid s_t) - \log \pi_{\text{ref}}(y_t \mid s_t)$ under the policy's own samples, each sampled token gets a penalty equal to that log-ratio, and the reward model's score is added at the final token:

$$
r_t = -\beta \log \frac{\pi_\theta(y_t \mid s_t)}{\pi_{\text{ref}}(y_t \mid s_t)} \;+\; \mathbb{1}[t = T]\; r_\phi(x, y)
$$

A token the policy now favors much more than the reference did costs reward. The total over the response is the reward-model score minus $\beta$ times a sample estimate of the KL divergence.

**Critic.** A value head on the language model (or a separate copy) predicts the expected return from each partial response. It supplies the baseline.

**Advantages.** GAE over the token sequence, using the per-token rewards and the critic.

**Update.** Several epochs of the clipped objective on the batch, with the token-level ratio $\pi_\theta(y_t \mid s_t) / \pi_{\text{old}}(y_t \mid s_t)$.

Three different policies appear, and confusing them is a common source of error:

| Policy | Role | Changes |
|---|---|---|
| $\pi_\theta$ | The model being trained | Every gradient step |
| $\pi_{\text{old}}$ | The snapshot that generated the current batch. Denominator of PPO's ratio | Every iteration |
| $\pi_{\text{ref}}$ | The frozen SFT model. Anchor of the KL penalty | Never |

PPO's clipping limits the change **per iteration**. The KL penalty limits the **total** drift over all of training. They are separate mechanisms with separate jobs.

```python
import numpy as np


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def rlhf_token_rewards(logp_policy, logp_ref, final_score, beta):
    """Per-token rewards for PPO in RLHF.

    logp_policy, logp_ref: log-probabilities of the sampled tokens under the current
    policy and under the frozen reference policy. final_score: the reward model's
    score for the whole response.
    """
    rewards = -beta * (np.asarray(logp_policy) - np.asarray(logp_ref))
    rewards[-1] += final_score
    return rewards


def test_rlhf_token_rewards():
    logp_policy = np.array([-0.5, -1.0, -0.2])
    logp_ref = np.array([-0.5, -3.0, -0.4])              # the policy has drifted on tokens 2 and 3
    rewards = rlhf_token_rewards(logp_policy, logp_ref, final_score=2.0, beta=0.1)
    assert np.allclose(rewards, [0.0, -0.2, 1.98])
    # The total is the score minus beta times the sampled log-ratio of the whole response.
    assert np.isclose(rewards.sum(), 2.0 - 0.1 * (logp_policy.sum() - logp_ref.sum()))
    # A response the reference would have produced with the same probabilities pays no penalty.
    assert np.isclose(rlhf_token_rewards(logp_ref, logp_ref, 2.0, 0.1).sum(), 2.0)
```

InstructGPT added one more stabilizer: mixing gradients from the original pretraining objective into the PPO updates, which reduced regressions on other tasks.

### Why the KL penalty is not optional

The reward model is a learned approximation, trained on responses that look like the SFT model's. Away from that region it is extrapolating, and extrapolations can be wildly wrong. An RL algorithm is an optimizer, and an optimizer pointed at an imperfect objective finds the imperfections. This is the **reward hacking** warned about in [Markov decision processes](./mdps), with a learned reward making it far worse.

The KL-regularized objective has a closed-form solution that makes the role of $\beta$ exact. The best possible policy is the reference policy reweighted by exponentiated reward:

$$
\pi^*(y \mid x) \;\propto\; \pi_{\text{ref}}(y \mid x)\, \exp\!\Big(\frac{r(x, y)}{\beta}\Big)
$$

A response the reference considers nearly impossible needs an enormous reward to become likely. $\beta$ sets the exchange rate between reward and plausibility.

The example below has three candidate responses. The third is degenerate (imagine repetitive flattery), nearly impossible under the reference, but the flawed reward model scores it highest.

```python
def kl_regularized_optimum(pi_ref, rewards, beta):
    weights = pi_ref * np.exp(np.asarray(rewards) / beta)
    return weights / weights.sum()


def test_kl_penalty_controls_reward_hacking():
    #                    helpful  mediocre  degenerate
    pi_ref = np.array([0.60,     0.39,     0.01])
    reward = np.array([1.0,      0.2,      3.0])         # the reward model has a blind spot
    careful = kl_regularized_optimum(pi_ref, reward, beta=1.0)
    reckless = kl_regularized_optimum(pi_ref, reward, beta=0.2)
    # A strong penalty: the policy shifts toward the helpful answer and mostly ignores the exploit.
    assert careful[0] > 0.7 and careful[2] < 0.1
    # A weak penalty: the optimum is almost entirely the degenerate response.
    assert reckless[2] > 0.99
```

With $\beta = 1$ the optimal policy puts about 71% on the helpful response and 9% on the exploit. With $\beta = 0.2$ it puts over 99% on the exploit. Nothing about the reward model changed. Only how hard the optimizer was allowed to lean on it.

### Deriving the optimum

The proof is short and worth knowing, because DPO is built directly on it. Fix one prompt $x$ and drop it from the notation. Treat the policy as a distribution $\pi(y)$ over complete responses. The objective is

$$
F(\pi) = \sum_y \pi(y)\, r(y) \;-\; \beta \sum_y \pi(y) \log \frac{\pi(y)}{\pi_{\text{ref}}(y)}
$$

Define the candidate $\pi^*(y) = \pi_{\text{ref}}(y) \exp(r(y)/\beta) / Z$, where $Z = \sum_y \pi_{\text{ref}}(y) \exp(r(y)/\beta)$ makes it sum to one. Take logs and solve for the reward:

$$
r(y) = \beta \log \frac{\pi^*(y)}{\pi_{\text{ref}}(y)} + \beta \log Z
$$

Substitute this into the first sum of $F$. The two log-ratios to $\pi_{\text{ref}}$ combine, and the reference policy drops out:

$$
F(\pi) = \beta \log Z + \beta \sum_y \pi(y) \Big[ \log \frac{\pi^*(y)}{\pi_{\text{ref}}(y)} - \log \frac{\pi(y)}{\pi_{\text{ref}}(y)} \Big] = \beta \log Z - \beta\, D_{\text{KL}}(\pi \,\Vert\, \pi^*)
$$

$\beta \log Z$ does not depend on $\pi$, and a KL divergence is never negative and is zero only when the two distributions are equal ([Information theory basics](../math/information-theory)). So $F$ is maximized exactly at $\pi = \pi^*$, and its maximum value is $\beta \log Z$. Maximizing reward under a KL penalty is the same as getting as close as possible, in KL, to the reweighted reference.

Two remarks connect this to the token-level picture. First, the KL between two distributions over whole responses equals the expected sum of per-token KL terms along the sampled response, by the chain rule of probability, which is why the per-token penalty in PPO implements the sequence-level objective. Second, the optimum is a distribution over whole responses. Whether a given network can represent it is a separate question, and $Z$ is a sum over every possible response, far too large to compute. RLHF approaches $\pi^*$ by sampling and gradient steps. DPO avoids ever needing $Z$.

### What goes wrong in practice

- **Reward model exploitation.** The policy finds features the reward model likes for the wrong reasons: length, confident tone, agreeing with the user, stock phrases.
- **Inherited bias.** The reward model encodes the preferences and blind spots of the people who labeled its data, and RL amplifies whatever it encodes.
- **Loss of diversity.** Maximizing expected reward concentrates probability on a narrow set of high-scoring responses.
- **Cost and fragility.** Three models in memory (policy, reference, critic) plus the reward model, fresh sampling at every iteration, and all of PPO's sensitivity to hyperparameters.

Common mitigations: stopping early based on held-out human evaluation and not on reward-model score, ensembles of reward models, periodically retraining the reward model on the current policy's outputs, and monitoring KL from the reference.

## DPO: the RL-free alternative

Direct preference optimization (Rafailov et al., 2023) starts from the closed-form solution above and runs it backward. The derivation has four steps.

1. **The preference model.** The reward model in RLHF is trained under the Bradley-Terry assumption: the probability that $y_w$ is preferred to $y_l$ is $\sigma\big(r(x, y_w) - r(x, y_l)\big)$, and the loss on a labeled pair is $-\log \sigma\big(r(x, y_w) - r(x, y_l)\big)$.
2. **Reward from policy.** The optimum of the KL-regularized objective satisfies $r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$. Read in this direction, any policy defines a reward: the one for which it would be optimal.
3. **The awkward term cancels.** Only the **difference** of two rewards for the same prompt enters the preference model, so the $\beta \log Z(x)$ terms cancel. This is the crucial step, since $Z(x)$ is impossible to compute.
4. **Parameterize.** Let the trained policy $\pi_\theta$ play the role of $\pi^*$. The reward model's loss becomes a loss on the policy itself:

$$
\mathcal{L}_{\text{DPO}} = -\log \sigma\!\left( \beta \left[ \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right] \right)
$$

Fitting a reward model to the preferences and then solving for its optimal policy has become one step: fit the policy so that its **implicit reward** $\hat{r}_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$ explains the preferences.

The gradient shows what DPO does to the model. Write $u = \hat{r}_\theta(x, y_w) - \hat{r}_\theta(x, y_l)$. Since $\frac{d}{du}\big[-\log \sigma(u)\big] = -\sigma(-u)$,

$$
\nabla_\theta \mathcal{L}_{\text{DPO}} = -\beta\, \sigma\big(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\big) \Big[ \nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x) \Big]
$$

Descending this raises the log-probability of the preferred response and lowers that of the rejected one, like a policy gradient with advantage $+1$ on the winner and $-1$ on the loser. The weight $\sigma(\hat{r}_l - \hat{r}_w)$ is large when the implicit reward currently ranks the pair the wrong way and near zero once it ranks it correctly by a margin, so effort goes to the pairs the model still gets wrong.

The code checks both claims on a small example with four possible responses. Plain gradient ascent on the KL-regularized objective lands exactly on the closed form, and no other distribution scores higher. DPO, trained on the expected loss over all pairs with preferences drawn from the same reward, recovers the same policy without ever seeing a reward value. Then one response is left out of every comparison, and DPO cannot learn anything about it.

```python
def regularized_objective(pi, pi_ref, rewards, beta):
    return float(pi @ rewards - beta * np.sum(pi * np.log(pi / pi_ref)))


def maximize_by_gradient_ascent(pi_ref, rewards, beta, steps=3000, lr=0.5):
    theta = np.log(pi_ref).copy()
    for _ in range(steps):
        pi = softmax(theta)
        per_response = rewards - beta * np.log(pi / pi_ref)        # reward minus the KL "cost"
        theta += lr * pi * (per_response - pi @ per_response)       # exact gradient for a softmax
    return softmax(theta)


def dpo_population(pi_ref, rewards, beta, pairs, steps=3000, lr=0.5):
    """Minimize the expected DPO loss under Bradley-Terry preferences for the given pairs."""
    theta, log_ref = np.log(pi_ref).copy(), np.log(pi_ref)
    for _ in range(steps):
        grad = np.zeros_like(theta)
        for i, j in pairs:
            p_i_wins = 1 / (1 + np.exp(-(rewards[i] - rewards[j])))          # Bradley-Terry
            u = beta * ((theta[i] - log_ref[i]) - (theta[j] - log_ref[j]))  # implicit reward gap
            g = 1 / (1 + np.exp(-u)) - p_i_wins                              # d loss / d u
            grad[i] += beta * g
            grad[j] -= beta * g
        theta -= lr * grad / len(pairs)
    return softmax(theta), theta


PI_REF_4 = np.array([0.5, 0.3, 0.15, 0.05])
REWARD_4 = np.array([0.2, 1.0, -0.5, 1.5])


def test_closed_form_optimum():
    beta = 0.5
    best = kl_regularized_optimum(PI_REF_4, REWARD_4, beta)
    assert np.allclose(maximize_by_gradient_ascent(PI_REF_4, REWARD_4, beta), best, atol=1e-6)
    max_value = beta * np.log(np.sum(PI_REF_4 * np.exp(REWARD_4 / beta)))      # beta log Z
    assert np.isclose(regularized_objective(best, PI_REF_4, REWARD_4, beta), max_value)
    rng = np.random.default_rng(0)
    for _ in range(100):                                                       # nothing beats it
        other = rng.dirichlet(np.ones(4))
        assert regularized_objective(other, PI_REF_4, REWARD_4, beta) <= max_value + 1e-12


def test_dpo_recovers_the_optimum_only_where_the_data_reaches():
    beta = 0.5
    best = kl_regularized_optimum(PI_REF_4, REWARD_4, beta)
    all_pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    policy, _ = dpo_population(PI_REF_4, REWARD_4, beta, all_pairs)
    assert np.allclose(policy, best, atol=1e-3)
    # Response 3 has the highest reward. Leave it out of every comparison...
    partial = [(i, j) for i, j in all_pairs if 3 not in (i, j)]
    policy_partial, theta = dpo_population(PI_REF_4, REWARD_4, beta, partial)
    assert np.isclose(theta[3], np.log(PI_REF_4[3]))      # ...and its logit never receives a gradient
    assert policy_partial[3] < 0.2 * best[3]              # so the best response stays rare
```

With every pair covered, DPO lands on the optimum, which puts 25% on the best response. With that response never compared, its logit is never touched, other responses absorb the probability, and it ends near 3%. This is the offline limitation in miniature. From the RL point of view, what matters is what disappeared:

- **No reward model.** The policy's log-ratio to the reference plays that role implicitly.
- **No sampling.** Training runs on a fixed dataset of preference pairs.
- **No critic, no advantages, no clipping.** It is a classification-style loss, as stable as supervised fine-tuning.

In RL terms DPO is **offline**: it learns from a fixed set of logged comparisons and never tests its own new behavior. That is the source of both its convenience and its limit.

| | RLHF with PPO | DPO |
|---|---|---|
| Learns from | Its own fresh samples, scored by a reward model | A fixed set of human preference pairs |
| Online or offline | Online | Offline |
| Can discover responses outside the data | Yes | No |
| Can be misled by a learned reward | Yes | Not in the same way. It can still overfit the pairs |
| Moving parts | Policy, reference, critic, reward model | Policy and reference |

DPO optimizes the same KL-regularized objective, under the assumption that the preference data is enough to pin it down. When the model's behavior moves into regions the pairs do not cover, nothing in the loss evaluates it. An online method with a reward function can keep probing.

IPO, KTO, ORPO and SimPO are compared in [Fine-tuning](../llms/fine-tuning#preference-optimization-variants).

## GRPO: group-relative policy optimization

PPO needs a critic to turn rewards into advantages. For language models the critic is a burden: a second large network (or head) to train and hold in memory, trying to predict a single end-of-response reward from a partial response, which is a hard regression problem. A poor critic gives noisy advantages.

GRPO, introduced in the DeepSeekMath paper (Shao et al., 2024), removes the critic. Its replacement for the baseline is simple: **sample several responses to the same prompt and compare them with each other**.

### The algorithm

For each prompt $x$:

1. Sample a group of $G$ responses $y_1, \dots, y_G$ from the current policy.
2. Score each one: $R_1, \dots, R_G$.
3. Compute each response's advantage by normalizing within the group:

$$
\hat{A}_i = \frac{R_i - \text{mean}(R_1, \dots, R_G)}{\text{std}(R_1, \dots, R_G)}
$$

4. Use $\hat{A}_i$ as the advantage for **every token** of response $i$.
5. Update with a PPO-style clipped objective, plus a KL term to the reference policy applied directly in the loss (not folded into the reward as in RLHF):

$$
J_{\text{GRPO}}(\theta) = \mathbb{E}\left[ \frac{1}{G} \sum_{i=1}^{G} \frac{1}{\lvert y_i \rvert} \sum_{t} \Big( \min\big( r_{i,t}\, \hat{A}_i,\ \text{clip}(r_{i,t}, 1 - \epsilon, 1 + \epsilon)\, \hat{A}_i \big) - \beta\, D_{\text{KL}}\big[\pi_\theta \,\Vert\, \pi_{\text{ref}}\big] \Big) \right]
$$

where $r_{i,t} = \pi_\theta(y_{i,t} \mid \cdot) / \pi_{\text{old}}(y_{i,t} \mid \cdot)$ is the token-level probability ratio. The paper estimates the KL term per token with $\frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1$, evaluated at the sampled token. Its expected value under the policy is exactly the KL divergence, and unlike the plain log-ratio it is never negative for an individual sample. Later work has varied several of these choices, such as dividing by the standard deviation and averaging over each response's length.

### Reading it with what you know

- The group mean is a **baseline**, in exactly the sense of [Policy gradients](./policy-gradients). The ideal baseline is $v_\pi(s_0)$, the expected reward for this prompt. The average reward of $G$ samples from this prompt is a Monte Carlo estimate of that quantity. GRPO replaces a learned critic with a sampled one.
- The baseline is **per prompt**, which is what matters. Prompts differ enormously in difficulty. Comparing a response with other responses to the same prompt removes that variation.
- Dividing by the standard deviation rescales rewards so that the update size does not depend on the reward's units, like advantage normalization in PPO.
- There is no bootstrapping and no per-token critic, so this is a Monte Carlo method: every token in a response shares one advantage. It gives up fine-grained credit assignment within a response for simplicity and for immunity to critic error.
- The clipping and the ratio are PPO's, and serve the same purpose.

The price is compute per prompt: $G$ full generations where PPO could use one.

```python
def group_advantages(rewards, eps=1e-6):
    r = np.asarray(rewards, dtype=float)
    return (r - r.mean()) / (r.std() + eps)


def test_group_advantages():
    adv = group_advantages([1, 0, 0, 0])
    assert adv[0] > 0 and np.all(adv[1:] < 0) and np.isclose(adv.sum(), 0, atol=1e-6)
    # Shifting or rescaling the rewards changes nothing: only relative standing matters.
    assert np.allclose(group_advantages([10, 0, 0, 0]), adv, atol=1e-4)
    assert np.allclose(group_advantages([101, 100, 100, 100]), adv, atol=1e-4)
    # If every response gets the same reward, there is no signal at all.
    assert np.allclose(group_advantages([1, 1, 1, 1]), 0)
    assert np.allclose(group_advantages([0, 0, 0, 0]), 0)
```

The last two assertions are important and are discussed below.

## Verifiable rewards for reasoning

How such models spend compute at inference time is in [Prompting, reasoning and test-time compute](../llms/prompting-and-test-time-compute#reasoning-models).

### The idea

RLHF's weakness is the learned reward model. For some tasks, no reward model is needed because correctness can be **checked**:

- a math problem with a known final answer,
- code that must pass a test suite,
- a formal proof that a proof checker accepts,
- a puzzle or game with a rule-based outcome.

Training on such rewards is often called RL with verifiable rewards. The reward is typically binary: 1 if the final answer is correct, 0 otherwise. This is the pattern [Markov decision processes](./mdps) recommended: reward the outcome you can verify, not your guess at the method.

### Why reasoning emerges

The reward looks only at the final answer. The model, though, is free to write anything before it. If writing out intermediate steps makes the final answer correct more often, then responses with useful intermediate steps get positive advantage, and the policy gradient makes that style of working more likely. Nobody labels the reasoning as good or bad. It is reinforced because it works.

DeepSeek-R1 (Guo et al., 2025) is the widely cited demonstration. Its R1-Zero variant was trained with GRPO starting from a base model with no supervised reasoning data, using rule-based rewards: one for the correctness of the final answer and one for following the required output format (reasoning inside designated tags, then the answer). The paper reports that long chains of reasoning, self-checking and backtracking developed over the course of training.

This is the purest form of the argument for RL made at the top of this chapter: the model is not imitating demonstrations of reasoning, so it is not limited to the reasoning in any dataset.

### A toy you can run

The "model" below answers two-digit addition problems. For each problem it has an independent distribution over each digit of the answer, held as a table of logits. The reward is verifiable: 1 if both digits are right. Training is GRPO-style: a group of samples per problem, group-normalized advantages applied to every token, and a KL penalty toward the starting (reference) policy. With one gradient step per batch the PPO ratio equals 1, so the clipped objective reduces to the plain policy gradient and is written that way here.

```python
PROBLEMS = [(3, 4), (5, 2), (6, 6), (9, 8), (7, 5), (8, 8)]
ANSWERS = [divmod(a + b, 10) for a, b in PROBLEMS]          # (tens digit, units digit)


def make_reference(strength, seed=0):
    """A 'pretrained' policy: logits[problem, position, digit], nudged toward the right digits."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(scale=0.3, size=(len(PROBLEMS), 2, 10))
    for i, (tens, units) in enumerate(ANSWERS):
        logits[i, 0, tens] += strength
        logits[i, 1, units] += strength
    return logits


def exact_accuracy(logits):
    p = softmax(logits)
    return float(np.mean([p[i, 0, t] * p[i, 1, u] for i, (t, u) in enumerate(ANSWERS)]))


def grpo_train(reference, iterations=100, group=8, lr=0.5, beta=0.02, seed=0):
    rng = np.random.default_rng(seed)
    theta, p_ref = reference.copy(), softmax(reference)
    accuracy, silent_groups = [], 0
    for _ in range(iterations):
        p = softmax(theta)
        grad = np.zeros_like(theta)
        for i in range(len(PROBLEMS)):
            samples = [(rng.choice(10, p=p[i, 0]), rng.choice(10, p=p[i, 1])) for _ in range(group)]
            rewards = [1.0 if s == ANSWERS[i] else 0.0 for s in samples]      # the verifier
            advantages = group_advantages(rewards)
            silent_groups += int(np.allclose(advantages, 0))
            for tokens, adv in zip(samples, advantages):
                for position, token in enumerate(tokens):       # the same advantage for every token
                    g = -p[i, position].copy(); g[token] += 1.0
                    grad[i, position] += adv * g / group
            for position in range(2):                            # gradient of -beta * KL(pi || ref)
                log_ratio = np.log(p[i, position] / p_ref[i, position])
                kl = np.sum(p[i, position] * log_ratio)
                grad[i, position] -= beta * p[i, position] * (log_ratio - kl)
        theta += lr * grad
        accuracy.append(exact_accuracy(theta))
    return theta, accuracy, silent_groups


def test_grpo_with_a_verifiable_reward():
    decent = make_reference(strength=1.5)                  # starts about 11% correct
    _, acc, _ = grpo_train(decent)
    assert exact_accuracy(decent) < 0.15 and acc[-1] > 0.9

    clueless = make_reference(strength=0.0)                # starts about 1% correct
    _, acc_clueless, silent = grpo_train(clueless, iterations=30)
    _, acc_decent, silent_decent = grpo_train(decent, iterations=30)
    assert acc_clueless[-1] < acc_decent[-1]               # a weak start learns much more slowly...
    assert silent > silent_decent                          # ...because most of its groups carry no signal
```

Starting from a policy that is right about 11% of the time, this reaches over 90% accuracy from a pass or fail signal alone, with no example of a correct answer ever shown. It is a table of 120 numbers, not a language model, and it says nothing about real training cost. It does show the mechanism, and the second half of the test shows its main limitation.

### Limits and failure modes

**No signal without variation.** If every response in a group gets the same reward, all advantages are zero and the prompt contributes nothing. That happens when a problem is too hard (all wrong) and when it is too easy (all right). Learning comes only from prompts at the edge of the model's ability, where some samples succeed and others fail. This is why a capable starting policy matters, why group size matters, and why training sets are curated or scheduled by difficulty. In the toy above, the policy that starts at 1% accuracy spends most of its early groups learning nothing.

**Exploration is only sampling.** There is no exploration bonus. If the model never samples a correct solution to a problem, it never learns that problem. Temperature and group size are the only levers.

**Verifiers can be gamed too.** A verifier is exact about what it checks and silent about everything else. Code can pass tests by special-casing the test inputs. An answer can match a checker's format while the reasoning before it is nonsense. A model with tool access can edit the tests. "Verifiable" narrows the room for reward hacking. It does not remove it, and the checker needs the same suspicion as any other reward.

**Coarse credit assignment.** One number for thousands of tokens. A response with flawless reasoning and an arithmetic slip at the end gets the same 0 as gibberish, and every token of a lucky guess gets reinforced.

**Limited reach.** Most of what people want from language models (helpfulness, tone, judgment, honesty) has no checker. Those properties still need human preferences, learned rewards or model judges, with all the caveats of RLHF.

## Putting the methods side by side

| | PPO for RLHF | DPO | GRPO with a verifier |
|---|---|---|---|
| Reward source | Learned reward model | Implicit in preference pairs | Rule-based checker |
| Baseline | Learned critic | Not applicable | Mean of the sample group |
| Samples from the policy during training | Yes | No | Yes, several per prompt |
| Anchor to a reference policy | KL in the reward | Built into the loss | KL in the loss |
| Main risk | Exploiting the reward model | Limited to the data's coverage | No signal on too-hard prompts, gaming the checker |
| Best suited for | Subjective quality with a good reward model | Preference tuning on a budget | Tasks with checkable answers |

They share a skeleton: a policy gradient (explicit or implicit), a baseline to control variance, and a tether to a trusted reference policy. The differences are in where the reward comes from and how much machinery surrounds it. In practice they are combined: preference methods for style and helpfulness, verifiable rewards for correctness.

The safety side of this (what it means that an optimizer will exploit any flaw in its reward) is taken up in [Interpretability and alignment](../llms/interpretability-and-alignment).

## Common traps

- **Mixing up $\pi_{\text{old}}$ and $\pi_{\text{ref}}$.** One is last iteration's snapshot for the PPO ratio. The other is the frozen anchor for the KL penalty.
- **Treating reward-model score as the measure of success.** The policy is optimized to raise it, so it rises whether or not real quality does. Evaluate with something the policy was not trained against.
- **Setting $\beta$ too low.** The optimizer leans on the reward model's errors.
- **Saying DPO "does RL without the instability".** It avoids RL entirely, and with it the ability to learn from its own new behavior.
- **Thinking a verifiable reward cannot be hacked.** It is exact only about what it checks.
- **Ignoring zero-signal prompts.** A training set that is mostly too hard or too easy for the current model wastes most of its compute.
- **Reading emergent reasoning as trustworthy reasoning.** The reward was on the answer. The text before it was shaped by whatever raised the answer's correctness, which need not be a faithful account of how the answer was reached.

## Explain it simply

A language model writes one word-piece at a time. You can treat that like a game: each word-piece is a move, and when the response is finished, someone gives it a score. Reinforcement learning then does what it always does. Have the model try several responses, and nudge it toward writing more like the ones that scored well.

The interesting question is who keeps score. If people's preferences are the goal, you train a second model to imitate human judges, since people are too slow to grade millions of tries. That works, with a catch: the judge-model has blind spots, and the writer will find them, like a student who learns what a particular grader likes instead of learning the subject. So the writer is kept on a leash, not allowed to stray far from how it wrote before training.

When an answer can simply be checked, such as a math result or code that must pass tests, you skip the judge and use the checker. Then something striking happens: the model learns to write out its working before answering, not because anyone told it to, but because doing so gets more answers right. A simple way to run this is to have the model attempt each problem several times and compare the attempts with each other. The ones that did better than their siblings get reinforced.

## Practice questions

1. Map the elements of an MDP onto a language model generating a response.
2. Why do policy-gradient methods suit language models better than Q-learning?
3. Describe the three stages of RLHF and say where humans are involved.
4. In PPO for RLHF, how is the KL penalty implemented as a per-token reward? Compute the rewards for a two-token response with policy log-probabilities $(-1, -2)$, reference log-probabilities $(-1.5, -1)$, reward-model score 3 and $\beta = 0.2$.
5. Name the three policies involved in PPO-based RLHF and the role of each.
6. State the closed-form optimum of the KL-regularized objective and explain what $\beta$ controls.
7. What does DPO remove from the RLHF pipeline, and what capability is lost with it?
8. How does GRPO compute advantages, and what does the group mean correspond to in standard policy-gradient terms?
9. A group of 8 responses to a prompt are all incorrect under a binary verifiable reward. What is the gradient contribution from this prompt, and what does that imply for choosing training problems?
10. Why can training on a final-answer reward cause step-by-step reasoning to emerge?
11. Give two ways a "verifiable" reward can still be gamed.
12. Show that the KL-regularized objective for one prompt equals $\beta \log Z - \beta D_{\text{KL}}(\pi \Vert \pi^*)$. What does this prove, and why does DPO never need to compute $Z$?

::: details Answers
1. State: the prompt plus tokens generated so far. Action: the next token. Policy: the model's next-token distribution. Transition: deterministic, append the token. Episode: one response, ending at end-of-sequence. Reward: usually a single score at the end.
2. The action space is the whole vocabulary at every step, the policy is already a softmax distribution that can be differentiated and sampled, and the pretrained model is a strong starting policy to refine. Q-learning would need a value for every token in every context and an argmax-based policy, discarding the pretrained distribution.
3. Supervised fine-tuning on human demonstrations. Training a reward model on human rankings of model responses. Optimizing the policy with PPO against the reward model, with a KL penalty to the SFT model. Humans write the demonstrations and provide the rankings. They are not in the RL loop.
4. Each sampled token receives $-\beta$ times $\log \pi_\theta - \log \pi_{\text{ref}}$ for that token, and the reward model's score is added at the last token. Token 1: $-0.2 \times (-1 - (-1.5)) = -0.1$. Token 2: $-0.2 \times (-2 - (-1)) + 3 = 0.2 + 3 = 3.2$.
5. $\pi_\theta$, the policy being trained. $\pi_{\text{old}}$, the snapshot that generated the current batch, used in the PPO ratio and refreshed every iteration. $\pi_{\text{ref}}$, the frozen SFT model that anchors the KL penalty for the whole of training.
6. $\pi^*(y \mid x) \propto \pi_{\text{ref}}(y \mid x) \exp(r(x, y)/\beta)$. $\beta$ sets how much reward is needed to overcome implausibility under the reference. Large $\beta$ keeps the policy near the reference. Small $\beta$ lets reward dominate, including the reward model's errors.
7. The explicit reward model, sampling from the policy during training, the critic and PPO. What is lost is online learning: the ability to generate new responses and have them evaluated, so it cannot improve on behavior the preference data does not cover.
8. Sample a group of responses to the same prompt, score them, and set each response's advantage to its reward minus the group mean, divided by the group standard deviation. The same advantage is used for all its tokens. The group mean is a Monte Carlo estimate of the state-value baseline for that prompt.
9. All rewards are equal, so every advantage is zero and the policy-gradient term contributes nothing (only the KL term acts). Problems must be at a difficulty where the current model sometimes succeeds and sometimes fails. Problems that are far too hard or already solved produce no learning signal.
10. The model may write anything before its final answer. Responses whose preceding text makes the final answer more likely to be correct receive positive advantage, so the token choices that produce such text are reinforced. Reasoning is rewarded indirectly, because it raises the success rate.
11. Passing unit tests by special-casing the test inputs or modifying the tests instead of solving the task. Matching the output format or an answer-extraction pattern the checker looks for without a valid solution behind it. Guessing among a small set of possible answers.
12. Write $r(y) = \beta \log(\pi^*(y)/\pi_{\text{ref}}(y)) + \beta \log Z$ and substitute into $\sum_y \pi(y) r(y)$. Combined with $-\beta \sum_y \pi(y) \log(\pi(y)/\pi_{\text{ref}}(y))$, the reference terms cancel and what remains is $\beta \log Z - \beta \sum_y \pi(y) \log(\pi(y)/\pi^*(y))$. Since KL is nonnegative and zero only at equality, $\pi^*$ is the unique maximizer. In DPO, $Z$ appears in both rewards of a pair for the same prompt, and the Bradley-Terry model uses only their difference, so it cancels.
:::

## Further reading

- Ouyang et al., "Training language models to follow instructions with human feedback" (NeurIPS 2022), the InstructGPT paper. Free on arXiv: https://arxiv.org/abs/2203.02155
- Christiano et al., "Deep Reinforcement Learning from Human Preferences" (NeurIPS 2017), the origin of learning a reward model from comparisons. Free on arXiv: https://arxiv.org/abs/1706.03741
- Stiennon et al., "Learning to summarize from human feedback" (NeurIPS 2020), an earlier full RLHF pipeline with a KL-penalized PPO objective. Free on arXiv: https://arxiv.org/abs/2009.01325
- Schulman et al., "Proximal Policy Optimization Algorithms" (2017). Free on arXiv: https://arxiv.org/abs/1707.06347
- Rafailov et al., "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" (NeurIPS 2023). Free on arXiv: https://arxiv.org/abs/2305.18290
- Shao et al., "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models" (2024), section 4 introduces GRPO. Free on arXiv: https://arxiv.org/abs/2402.03300
- Guo et al., "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning" (2025). Free on arXiv: https://arxiv.org/abs/2501.12948
- Skalse et al., "Defining and Characterizing Reward Hacking" (NeurIPS 2022). Free on arXiv: https://arxiv.org/abs/2209.13085
- Sutton and Barto, "Reinforcement Learning: An Introduction", 2nd edition (2018), chapter 13, for the policy-gradient foundations used throughout. Free: http://incompleteideas.net/book/the-book-2nd.html
