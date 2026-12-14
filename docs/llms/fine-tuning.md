---
title: "Fine-tuning"
description: "How a pretrained language model is adapted: supervised fine-tuning, RLHF, DPO and parameter-efficient methods like LoRA and QLoRA, with the math and trade-offs."
seoTitle: "Fine-tuning LLMs: SFT, RLHF, DPO and LoRA explained"
reviewed: "2026-12-12"
---

# Fine-tuning

**Fine-tuning** adapts a pretrained language model to a task or to a style of behavior by training it further on a smaller dataset. This chapter covers supervised fine-tuning (SFT), learning from human preferences with RLHF and DPO, and cheap parameter-efficient methods such as LoRA.

## Where this fits

[Pretraining](./tokenization-and-pretraining) produces a model that is very good at one thing: continuing text. Give it a question and it may answer, or it may write three more questions, because both are plausible continuations of text found on the internet. **Fine-tuning** is further training on a much smaller, purpose-built dataset that changes what the model does by default.

The same [transformer](./transformers) and the same gradient descent are used. What changes is the data, the loss and sometimes which parameters are allowed to move. This chapter covers the four ideas that matter most:

1. **Supervised fine-tuning (SFT):** show the model examples of the behavior you want.
2. **RLHF:** learn from human preferences between outputs, using reinforcement learning.
3. **DPO:** learn from the same preferences with a simple loss and no reinforcement learning.
4. **LoRA and QLoRA:** do any of the above while training a tiny fraction of the parameters.

The first three are about **what signal** the model learns from. The fourth is about **how cheaply** it can be done. They combine freely.

Around these four sit the practical topics the chapter also covers: how SFT data is built, the variants of DPO, preference labels produced by a model instead of by people, and merging fine-tuned models without training.

The reinforcement learning used in RLHF is treated here at the level of ideas. The machinery itself, policy gradients and PPO, is built up in [Policy gradients](../reinforcement-learning/policy-gradients) and [Actor-critic methods and PPO](../reinforcement-learning/actor-critic-and-ppo), and [RL for language models](../reinforcement-learning/rl-for-llms) goes further into preference optimization.

## The intuition: three kinds of teaching

Think about how a person gets good at a job.

- First they read widely. Nobody grades them. This is pretraining.
- Then someone shows them worked examples: "when a customer asks this, a good reply looks like that." This is supervised fine-tuning. It teaches the format and the role quickly.
- Then they do the job and get feedback: "this reply was better than that one." They were never shown the perfect answer, only told which of their attempts was preferred. This is preference learning (RLHF or DPO). It can push quality beyond what the worked examples demonstrated.

<figure>
<svg viewBox="0 0 420 190" width="420" role="img" aria-label="Pipeline: pretraining on raw text gives a base model, supervised fine-tuning on demonstrations gives an instruction-following model, preference optimization with RLHF or DPO gives an aligned assistant">
  <defs><marker id="ft-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="60" width="120" height="50" rx="5"/>
    <rect x="150" y="60" width="120" height="50" rx="5"/>
    <rect x="290" y="60" width="120" height="50" rx="5"/>
    <path d="M130 85 H148" marker-end="url(#ft-arr)"/>
    <path d="M270 85 H288" marker-end="url(#ft-arr)"/>
    <path d="M70 40 V58" marker-end="url(#ft-arr)"/>
    <path d="M210 40 V58" marker-end="url(#ft-arr)"/>
    <path d="M350 40 V58" marker-end="url(#ft-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="70" y="20">raw text</text><text x="70" y="35" font-size="12">(trillions of tokens)</text>
    <text x="210" y="20">demonstrations</text><text x="210" y="35" font-size="12">(prompt, response)</text>
    <text x="350" y="20">preferences</text><text x="350" y="35" font-size="12">(A is better than B)</text>
    <text x="70" y="82">Pretraining</text><text x="70" y="99" font-size="12">next token</text>
    <text x="210" y="82">SFT</text><text x="210" y="99" font-size="12">imitate</text>
    <text x="350" y="82">RLHF or DPO</text><text x="350" y="99" font-size="12">improve</text>
    <text x="70" y="132" font-size="12">continues text</text>
    <text x="210" y="132" font-size="12">follows instructions</text>
    <text x="350" y="132" font-size="12">gives preferred answers</text>
    <text x="210" y="170" font-size="12">Each stage starts from the weights of the one before.</text>
  </g>
</svg>
<figcaption>The usual pipeline for an assistant model. Data gets smaller and more expensive from left to right.</figcaption>
</figure>

### Do you need to fine-tune at all?

Fine-tuning is the most expensive way to change a model's behavior. Try the cheaper ones first.

| Approach | Changes | Good for | Cost |
|---|---|---|---|
| Prompting | The input | Instructions, format, a few examples | None beyond inference |
| [RAG](./evaluation-and-rag) | The input, with retrieved documents | Facts that are private, large or changing | A retrieval system |
| Fine-tuning | The weights | A consistent style or skill, a narrow task done by a smaller model, behavior that will not fit in a prompt | Data, training and maintenance |

A rule of thumb: put **knowledge** in the context and put **behavior** in the weights. Facts change, and a fine-tuned model has to be retrained to learn new ones.

## Supervised fine-tuning

### Mechanism

SFT uses exactly the pretraining loss, next-token cross-entropy, on a dataset of (prompt, desired response) pairs. Each pair is rendered through the model's chat template into one token sequence. The only twist is that the loss is usually computed **only on the response tokens**. The prompt tokens are still fed in as context, but the model is not trained to predict them, because we care about how it answers, not about its ability to write the user's question.

If $x$ is the prompt and $y = (y_1, \dots, y_m)$ the response:

$$
\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{m} \sum_{t=1}^{m} \log \pi_\theta(y_t \mid x,\, y_{<t})
$$

Here and below, $\pi_\theta$ is the model viewed as a **policy**: a distribution over responses given a prompt. It is the same network as before. The reinforcement learning literature simply uses this name.

```python
import numpy as np


def log_softmax(logits):
    logits = logits - logits.max(axis=-1, keepdims=True)
    return logits - np.log(np.exp(logits).sum(axis=-1, keepdims=True))


def masked_cross_entropy(logits, targets, loss_mask):
    """Cross-entropy averaged only over positions where loss_mask is True."""
    token_losses = -log_softmax(logits)[np.arange(len(targets)), targets]
    return (token_losses * loss_mask).sum() / loss_mask.sum()


def test_sft_loss_ignores_prompt_tokens():
    rng = np.random.default_rng(0)
    V = 10
    #          prompt .........  response ....
    targets = np.array([4, 2, 7,   1, 1, 9])
    is_response = np.array([False, False, False, True, True, True])
    logits = rng.normal(size=(6, V))

    base = masked_cross_entropy(logits, targets, is_response)

    worse_on_prompt = logits.copy()
    worse_on_prompt[0, targets[0]] -= 100.0          # terrible prediction at a prompt position
    assert np.isclose(masked_cross_entropy(worse_on_prompt, targets, is_response), base)

    better_on_response = logits.copy()
    better_on_response[4, targets[4]] += 5.0         # better prediction at a response position
    assert masked_cross_entropy(better_on_response, targets, is_response) < base
```

When SFT is used to turn a base model into a general instruction follower, with data covering many tasks, it is often called **instruction tuning**.

### Design choices and trade-offs

- **Small learning rate, few epochs.** The model already knows the language. You are steering it, not teaching it from scratch. A large learning rate or many passes over a small dataset destroys general abilities. This is called **catastrophic forgetting**.
- **Data quality beats data quantity.** The model imitates everything in the demonstrations, including their mistakes, their tone and their length. A few thousand carefully written examples usually beat many more noisy ones.
- **Overfitting shows up as memorization.** With a small dataset the model will start reproducing training responses verbatim. Hold out a validation set and stop when its loss stops improving.

### Building SFT data

The loss above is the easy part. Most of the work in a real SFT project, and most of what decides the result, is the dataset. The model will copy whatever regularities the data has, so building the data is how you specify the behavior.

#### Where instruction data comes from

There are four sources, and most datasets blend them.

- **Human-written.** People write prompts and ideal responses to a style guide. This gives the highest quality per example and the best control over tone, and it costs the most. It is usually reserved for the behaviors that matter most and for evaluation sets.
- **Converted existing datasets.** Classic labeled datasets (translation pairs, question answering, summarization, classification) are turned into instruction form with templates such as "Summarize the following article" followed by the article. This is cheap and large, but the result is stiff: a handful of templates repeated many thousands of times, with short answers. Writing many paraphrases of each template helps.
- **Synthetic generation.** A language model writes the examples. The best-known recipe is **Self-Instruct** (Wang et al., 2022). It starts from 175 human-written seed tasks. Each round shows the model 8 tasks from the pool as examples (6 human-written, 2 generated earlier) and asks for new instructions, then asks the model for inputs and outputs for each new instruction. A new instruction joins the pool only if its ROUGE-L overlap with every instruction already there is below 0.7, which keeps the pool from filling with rewordings. The pool grows by feeding on itself, which is why this is called bootstrapping. The authors produced about 52,000 instructions this way, and when they inspected 200 of them, only about half were correct in every field. Fine-tuning on the data still helped a lot. The lesson is double: synthetic data works, and it is noisy enough that filtering pays.
- **Distillation from a stronger model.** A stronger "teacher" model answers a set of prompts and the "student" is fine-tuned on those answers. This is the cheapest route to a capable small model. The student inherits the teacher's errors and style, can at best approach the teacher, and the teacher's terms of use may forbid it. The same risks apply as for synthetic [pretraining data](./pretraining-data#synthetic-data).

#### Chat templates and the loss mask

A conversation is a list of messages, each with a role (system, user or assistant). The model sees one flat token sequence, produced by the [chat template](./tokenization-and-pretraining#special-tokens-and-chat-templates): a role marker before each message and an end marker after it. Two rules follow from the masking idea in the mechanism section.

1. **Train on assistant content and on the end marker that follows it.** If the end marker is not a training target, the model never learns to stop and runs on into an invented user turn.
2. **Do not train on system text, user text or role markers.** At inference the serving code supplies those. The assistant's role marker is the last thing in the prompt, so the model's first job is to predict the first word of the reply.

The code below uses a made-up template with whole words as tokens. Real templates differ in their marker strings and nothing else.

```python
ROLE_MARKER = {"system": "<|system|>", "user": "<|user|>", "assistant": "<|assistant|>"}
END_MARKER = "<|end|>"


def render_chat(messages):
    """Flatten messages to tokens. train_on[i] says whether token i is a loss target."""
    tokens, train_on = [], []
    for message in messages:
        words = message["content"].split()
        is_assistant = message["role"] == "assistant"
        tokens.append(ROLE_MARKER[message["role"]])
        train_on.append(False)                               # role markers are never targets
        tokens.extend(words + [END_MARKER])
        train_on.extend([is_assistant] * (len(words) + 1))   # content and its end marker
    return tokens, train_on


CHAT_EXAMPLE = [
    {"role": "system", "content": "Answer briefly."},
    {"role": "user", "content": "Capital of France?"},
    {"role": "assistant", "content": "Paris."},
    {"role": "user", "content": "And of Japan?"},
    {"role": "assistant", "content": "Tokyo."},
]
CHAT_TOKENS, CHAT_TRAIN_ON = render_chat(CHAT_EXAMPLE)

assert CHAT_TOKENS[:4] == ["<|system|>", "Answer", "briefly.", "<|end|>"]
assert len(CHAT_TOKENS) == len(CHAT_TRAIN_ON) == 20

# Exactly the assistant words and their end markers are targets, in every assistant turn.
assert [t for t, keep in zip(CHAT_TOKENS, CHAT_TRAIN_ON) if keep] == ["Paris.", "<|end|>", "Tokyo.", "<|end|>"]

# Next-token training pairs: the input at position i predicts the token at position i + 1,
# so the mask is shifted along with the targets.
CHAT_INPUTS, CHAT_TARGETS, CHAT_MASK = CHAT_TOKENS[:-1], CHAT_TOKENS[1:], CHAT_TRAIN_ON[1:]
first = CHAT_MASK.index(True)
assert CHAT_INPUTS[first] == "<|assistant|>" and CHAT_TARGETS[first] == "Paris."

# 4 of 19 positions carry loss. Averaging over all 19 would mostly train on text the model never writes.
assert sum(CHAT_MASK) == 4 and len(CHAT_MASK) == 19
```

Template bugs are the most common silent failure in fine-tuning. A missing end marker, a doubled beginning-of-sequence token or a template at inference that differs from the one used in training all produce a model that trains without errors and answers badly.

#### Quality, duplicates and diversity

A fine-tuning set is small, so each example carries weight. One wrong answer among a few thousand examples is a pattern the model can learn, and a phrase that opens a fifth of the responses ("Certainly! Here is") will open a fifth of the model's outputs. Reading a random sample of the data by eye is the cheapest check there is.

**Deduplicate.** Exact and near-duplicate examples act as extra epochs on those examples and push the model to memorize them. Synthetic data is full of near-duplicates because a generator asked the same thing twice gives nearly the same answer. The tools are the ones built in [Pretraining data](./pretraining-data#deduplication): hashing for exact copies, MinHash or embedding similarity for near copies. Self-Instruct's ROUGE-L filter is the same idea applied while generating.

**Measure diversity along several axes:** task type, topic, prompt length and phrasing, response length and format, single-turn and multi-turn, language. A model tuned only on one-line questions handles a pasted three-page document badly, even if every example was perfect.

#### Mixing, replay and forgetting

Narrow fine-tuning data pulls the whole model toward that narrow distribution: tune on SQL alone and ordinary conversation gets worse. The standard defense is **replay**: mix general-purpose instruction data, or examples of abilities you need to keep, into every batch alongside the new data. The **mixing ratio** between sources is a hyperparameter. Sampling in proportion to size lets the largest source dominate, so small, valuable sources are usually upsampled and huge ones capped, as with [pretraining mixtures](./pretraining-data#mixing-sources). The right ratio is found by evaluating both the new skill and the old abilities, since the two trade off.

#### Refusals and system prompts

The model learns when to decline from the data in the same way as everything else.

- If no example ever says "I don't know" or declines, the model learns that every prompt gets a confident answer.
- If refusals are too common, or attached to surface features such as a particular word, the model refuses harmless requests that share the feature. Pair each refusal with nearby examples that should be answered, so the model has to learn the real boundary.
- If every example has the same system prompt, the behavior becomes tied to that exact text, and a different or missing system prompt gives unpredictable results. Vary the system prompt, include examples with none, and include examples where the system prompt changes the right answer (a length limit, a persona, a restricted topic) so the model learns to obey it and not to ignore it.

#### Train and eval contamination

A held-out set only measures generalization if it is really held out. Three leaks are common in SFT. A random split puts near-duplicates of the same example on both sides, so split by source or by duplicate cluster, never by row. Synthetic data from a generator that has seen a public benchmark can contain its items or paraphrases of them. And converted datasets may include a benchmark's test split. The checks are those described under [decontamination](./pretraining-data#decontamination-and-benchmark-contamination): n-gram overlap against every evaluation set, run before training.

#### Data problem or training problem?

When a fine-tuned model disappoints, find out which side failed before changing anything.

| Symptom | Likely cause |
|---|---|
| Cannot drive the loss to near zero on 10 examples | Training bug: learning rate, frozen parameters, wrong mask |
| Loss starts far higher than the base model's loss on ordinary text | Template or tokenization mismatch |
| Training loss falls, validation loss rises early | Too little data or too many epochs |
| Both losses look good, generations are bad | Inference template differs from training, or missing end marker |
| Good on average, bad on one kind of prompt | Data coverage: that slice is missing or mislabeled |
| A consistent odd habit in outputs | The habit is in the data. Search for it |

The first row is the standard test for the training loop: a healthy setup can memorize a handful of examples in a few dozen steps. If it can, and the model is still wrong in a consistent way, the data is teaching it that.

### Why imitation is not enough

SFT has a ceiling. The model learns to produce answers that **look like** the demonstrations. Three things are missing:

- **No notion of better and worse.** Cross-entropy treats every demonstrated answer as equally correct and says nothing about answers that were not demonstrated.
- **Demonstrations are expensive.** Writing an excellent answer is hard. Saying which of two answers is better is much easier and faster for a human.
- **You cannot exceed the demonstrator.** Imitation aims at the average of the training answers.

Preference learning addresses all three.

SFT is behavior cloning, and its errors compound over long outputs; see [Imitation learning and offline RL](../reinforcement-learning/imitation-and-offline-rl#supervised-fine-tuning-is-behavior-cloning).

## RLHF: reinforcement learning from human feedback

### The idea

Collect comparisons instead of demonstrations. Show a human two responses to the same prompt and ask which is better. Then:

1. Train a **reward model** that predicts which response a human would prefer.
2. Use reinforcement learning to adjust the language model so that its responses get high reward.

The reward model is the key trick. Humans are too slow to label every sample during training, so a network learns to stand in for them. This recipe was introduced for control tasks by Christiano et al. (2017) and applied to language models at scale in the InstructGPT paper (Ouyang et al., 2022), which used three stages: SFT on demonstrations, a reward model trained on human rankings, and policy optimization with PPO.

### Step 1: the reward model

The reward model $r_\phi(x, y)$ takes a prompt and a response and returns a single number. It is usually a copy of the language model with the output layer replaced by a scalar head. It is trained on preference pairs: for prompt $x$, humans preferred $y_w$ (the winner) over $y_l$ (the loser).

The standard assumption is the **Bradley-Terry model**: the probability that $y_w$ beats $y_l$ is the sigmoid of the difference of their rewards.

$$
P(y_w \succ y_l \mid x) = \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}
$$

Training maximizes the likelihood of the human choices, which gives the loss

$$
\mathcal{L}_{R}(\phi) = -\log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big)
$$

This is [logistic regression](../ml/linear-models) on the reward difference. Only differences matter, so the absolute scale of the reward is arbitrary.

```python
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def reward_model_loss(r_winner, r_loser):
    return -np.log(sigmoid(r_winner - r_loser))


def test_reward_model_loss():
    assert np.isclose(reward_model_loss(0.0, 0.0), np.log(2))        # no opinion: 50/50, loss ln 2
    assert reward_model_loss(3.0, 0.0) < reward_model_loss(1.0, 0.0)  # bigger correct margin: lower loss
    assert reward_model_loss(0.0, 3.0) > 3.0                          # confidently wrong: high loss
    # Only the difference matters: shifting both rewards changes nothing.
    assert np.isclose(reward_model_loss(5.0, 4.0), reward_model_loss(105.0, 104.0))
```

The same pairwise model trains search rankers, where it is called RankNet; see [Recommender systems](../ml/recommender-systems#learning-to-rank).

### Step 2: optimize the policy against the reward

Now treat generation as a reinforcement learning problem. The policy $\pi_\theta$ produces a response, the reward model scores it, and the policy is updated to make high-scoring responses more likely. The objective is

$$
\max_{\theta}\;\; \mathbb{E}_{x \sim \mathcal{D},\; y \sim \pi_\theta(\cdot \mid x)}\big[\, r_\phi(x, y) \,\big] \;-\; \beta\, D_{\text{KL}}\big(\pi_\theta(\cdot \mid x)\,\big\|\,\pi_{\text{ref}}(\cdot \mid x)\big)
$$

The first term says: get high reward. The second term is a penalty for moving away from a **reference policy** $\pi_{\text{ref}}$, normally the SFT model the process started from. $\beta$ sets the strength of the penalty. The optimizer most often used is **PPO** (Schulman et al., 2017), a policy-gradient method that limits how far each update can move the policy.

### Why the KL penalty is essential

The reward model is a small, imperfect imitation of human judgment. It was trained on responses that look like the SFT model's outputs, and it is only trustworthy near that distribution. An unconstrained optimizer will find strange outputs that the reward model happens to score highly but that no human would like: repeated flattering phrases, odd formatting, gibberish that exploits a blind spot. This is **reward hacking**. The [KL term](../math/information-theory) keeps the policy close to text the reward model can judge and preserves the fluency learned earlier.

### Trade-offs

| Strength | Weakness |
|---|---|
| Learns from cheap comparisons | Three models to train and keep in sync (policy, reward model, often a value function) |
| Can exceed the quality of any demonstration | Needs fresh samples from the policy at every step, which is slow |
| The reward model can score outputs nobody labeled | Reinforcement learning is sensitive to hyperparameters and can be unstable |
| | Inherits every bias and blind spot of the reward model and the labelers |

## DPO: direct preference optimization

### The idea

Rafailov et al. (2023) asked whether the reward model and the reinforcement learning loop are needed at all. Their answer: the same preference data can train the policy **directly**, with a loss that looks like a classifier.

### Where the loss comes from

The KL-regularized objective above has a known closed-form solution. For any reward function $r$, the best possible policy is the reference policy reweighted by the exponentiated reward:

$$
\pi^{*}(y \mid x) = \frac{1}{Z(x)}\, \pi_{\text{ref}}(y \mid x)\, \exp\!\Big(\frac{1}{\beta}\, r(x, y)\Big)
$$

$Z(x)$ is a normalizing constant that depends on the prompt only. Read the formula as: start from what the reference model would say and boost responses in proportion to how rewarding they are.

Now solve for the reward:

$$
r(x, y) = \beta \log \frac{\pi^{*}(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)
$$

This says that every policy **implies** a reward function: the log-ratio between it and the reference. Substitute this into the Bradley-Terry loss from the reward model section. The loss depends only on the difference of two rewards for the same prompt, so the troublesome $\log Z(x)$ cancels. What remains is the DPO loss, written directly in terms of the policy being trained:

$$
\mathcal{L}_{\text{DPO}}(\theta) = -\log \sigma\!\left( \beta \left[ \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right] \right)
$$

In words: increase the probability of the preferred response **relative to the reference model**, and decrease the probability of the rejected one relative to the reference model. The reference model is frozen. Each log probability is the sum of the token log probabilities of that response, which one forward pass provides.

```python
def dpo_loss(logp_w, logp_l, ref_logp_w, ref_logp_l, beta=0.1):
    """All arguments are total log-probabilities of whole responses."""
    margin = (logp_w - ref_logp_w) - (logp_l - ref_logp_l)
    return -np.log(sigmoid(beta * margin))


def test_dpo_loss():
    ref_w, ref_l = -12.0, -10.0     # the reference model actually prefers the losing response

    # At the start, the policy equals the reference: margin 0, loss ln 2.
    assert np.isclose(dpo_loss(ref_w, ref_l, ref_w, ref_l), np.log(2))

    # Raising the winner's log-probability lowers the loss.
    assert dpo_loss(ref_w + 5, ref_l, ref_w, ref_l) < np.log(2)
    # So does lowering the loser's.
    assert dpo_loss(ref_w, ref_l - 5, ref_w, ref_l) < np.log(2)
    # Moving the wrong way raises it.
    assert dpo_loss(ref_w - 5, ref_l, ref_w, ref_l) > np.log(2)

    # Shifting both by the same amount (for example, making everything longer and less likely)
    # does not change the loss: only the relative change against the reference counts.
    assert np.isclose(dpo_loss(ref_w - 3, ref_l - 3, ref_w, ref_l), np.log(2))
```

### Trade-offs against RLHF

| | RLHF with PPO | DPO |
|---|---|---|
| Separate reward model | Yes | No, the reward is implicit in the policy |
| Sampling from the policy during training | Yes | No, it trains on a fixed dataset |
| Loss | Policy gradient with clipping | A sigmoid classification loss |
| Stability and cost | Harder to tune, more compute | Similar to ordinary fine-tuning |
| Can score brand-new outputs | Yes, with the reward model | Only learns from the pairs it was given |

DPO's simplicity is why it became a common default for preference tuning. Its limitation is that it is **offline**: it only sees the responses in the dataset. If the model drifts toward kinds of responses that never appear in any pair, nothing in the loss evaluates them. RLHF's reward model can score anything the policy produces, at the price of all the machinery above.

## Preference-optimization variants

DPO started a family of losses that keep its shape (a fixed dataset, a classification-style loss on log-probabilities) and each change one thing. To compare them, write the quantity inside DPO's sigmoid as the **log-ratio gap**

$$
h_\theta(x, y_w, y_l) = \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}
$$

so that $\mathcal{L}_{\text{DPO}} = -\log \sigma(\beta\, h_\theta)$. The derivation of DPO and its offline limits are covered in more depth in [RL for language models](../reinforcement-learning/rl-for-llms). The four variants below are not covered there.

### IPO: stop the gap from growing forever

**The problem.** $-\log \sigma(\beta h)$ is positive for every finite $h$ and keeps decreasing as $h$ grows. A preference dataset usually records each pair once, with one winner, so as far as the data shows the preference is deterministic. The loss is then never satisfied: it can always be lowered by pushing $\pi_\theta(y_l \mid x)$ closer to zero. The reference model only shifts $h$ by a constant, so the KL regularization that DPO was derived from stops restraining anything. Azar et al. (2023) identify this as a source of overfitting.

**The fix.** Their method, **IPO**, replaces the sigmoid with a squared error that gives the gap a finite target:

$$
\mathcal{L}_{\text{IPO}}(\theta) = \left( h_\theta(x, y_w, y_l) - \frac{1}{2\beta} \right)^{2}
$$

Here $\beta$ plays the same role as in DPO (the paper writes it $\tau$): the strength of the pull toward the reference. The loss is zero when the gap equals $\frac{1}{2\beta}$ and it **rises again** beyond that, so the winner is preferred by a fixed margin and no more. A larger $\beta$ means a smaller target and a policy closer to the reference.

### KTO: no pairs needed

**The problem.** DPO needs two responses to the same prompt with a verdict between them. Much real feedback is not paired: a thumbs up on one answer, a flagged output, an accepted code suggestion.

**The fix.** **KTO** (Ethayarajh et al., 2024) learns from single examples labeled desirable or undesirable. With implied reward $r_\theta(x, y) = \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$, the loss on one example is $\lambda_y - v(x, y)$, where

$$
v(x, y) =
\begin{cases}
\lambda_D\, \sigma\big(\beta\,(r_\theta(x, y) - z_0)\big) & \text{if } y \text{ is desirable} \\
\lambda_U\, \sigma\big(\beta\,(z_0 - r_\theta(x, y))\big) & \text{if } y \text{ is undesirable}
\end{cases}
$$

and $\lambda_y$ is $\lambda_D$ or $\lambda_U$ to match. Term by term:

- $z_0$ is a **reference point**: the reward that counts as neutral. It is defined as the KL divergence between the policy and the reference, estimated in practice from mismatched prompt and response pairs within the batch, and no gradient flows through it. A desirable example should score above it and an undesirable one below it.
- $\sigma$ makes the value **saturate**. Each example's loss lies between 0 and its $\lambda$, so an example that is already far on the right side, or hopelessly on the wrong side, contributes almost no gradient.
- $\lambda_D$ and $\lambda_U$ weight the two classes separately. They compensate for imbalance (the paper suggests keeping $\lambda_D n_D / \lambda_U n_U$ between 1 and 1.5, where $n_D$ and $n_U$ are the class counts) and let you decide whether avoiding bad outputs matters more than producing good ones.

The name comes from Kahneman and Tversky's **prospect theory**, a model of human choice in which outcomes are valued as gains or losses relative to a reference point, with diminishing sensitivity and with losses weighted differently from gains. KTO borrows that shape, with a sigmoid in place of the original power law because it is easier to optimize.

### ORPO: no reference model, one stage

**The problem.** DPO runs after SFT and needs the frozen SFT model as a reference: two stages and two sets of activations. And the SFT stage has a flaw of its own. Hong et al. (2024) fine-tuned a model on only the chosen responses of a preference dataset and saw the log-probability of the **rejected** responses rise along with the chosen ones. Cross-entropy teaches the domain and style that both responses share and has nothing that pushes the bad one down.

**The fix.** **ORPO** adds that push to SFT itself. Let $P_\theta(y \mid x)$ be the model's probability for a response (the paper defines its logarithm as the per-token average), and define the **odds** of a response as the ratio of its probability to the probability of everything else:

$$
\operatorname{odds}_\theta(y \mid x) = \frac{P_\theta(y \mid x)}{1 - P_\theta(y \mid x)}
$$

The loss is the ordinary SFT loss on the chosen response plus a penalty on the log of the odds ratio:

$$
\mathcal{L}_{\text{ORPO}} = \mathcal{L}_{\text{SFT}}(x, y_w) + \lambda \cdot \Big( -\log \sigma\Big( \log \frac{\operatorname{odds}_\theta(y_w \mid x)}{\operatorname{odds}_\theta(y_l \mid x)} \Big) \Big)
$$

The first term makes the model learn the task. The second is small when the chosen response has much higher odds than the rejected one, and $\lambda$ sets its weight. There is no $\pi_{\text{ref}}$ anywhere: training starts from a base model and does instruction tuning and preference alignment in one run. The SFT term does the anchoring job that the reference did in DPO.

### SimPO: reward what decoding uses

**The problem.** DPO's implicit reward is a log-ratio against the reference, but at generation time the reference is gone and what decides the output is the model's own likelihood. The two can disagree: Meng et al. (2024) report that after DPO training, only about half of the training pairs are ranked the same way by reward and by average log-likelihood. Summed log-probability also has a length bias, since every extra token makes a response less likely.

**The fix.** **SimPO** uses the length-normalized log-probability itself as the reward, and requires a margin:

$$
\mathcal{L}_{\text{SimPO}}(\theta) = -\log \sigma\!\left( \frac{\beta}{\lvert y_w \rvert} \log \pi_\theta(y_w \mid x) - \frac{\beta}{\lvert y_l \rvert} \log \pi_\theta(y_l \mid x) - \gamma \right)
$$

$\lvert y \rvert$ is the number of tokens in the response, so each term is $\beta$ times the average log-probability per token. $\gamma > 0$ is the **target reward margin**: the winner's reward must beat the loser's by about $\gamma$ before the loss becomes small. Here $\beta$ is only a scale and is much larger than DPO's: the paper suggests values around 2 to 2.5, with $\gamma$ between 0.5 and 1.5. There is no reference model, which saves memory and compute. The price is that nothing in the loss ties the policy to where it started, so the learning rate and the number of steps carry that responsibility.

### Side by side

| Method | Needs pairs? | Needs a reference model? | Main idea |
|---|---|---|---|
| DPO | Yes | Yes | Logistic loss on the log-ratio gap |
| IPO | Yes | Yes | Squared loss pulling the gap to a finite target $\frac{1}{2\beta}$ |
| KTO | No | Yes | Saturating utility around a reference point, separate weights for good and bad examples |
| ORPO | Yes | No | SFT loss plus a log odds-ratio penalty, in one stage |
| SimPO | Yes | No | Average log-probability per token as reward, with a target margin |

None of these wins everywhere. Reported rankings change with the base model, the dataset and how carefully each method's hyperparameters were tuned, and all of them stay offline methods with the limit described for DPO. Treat the choice as a hyperparameter: pick by the constraint that binds (no pairs: KTO, no room for a reference model: ORPO or SimPO, overfitting on a small pair set: IPO) and then compare on your own evaluation.

```python
def ipo_loss(logp_w, logp_l, ref_logp_w, ref_logp_l, beta=0.1):
    gap = (logp_w - ref_logp_w) - (logp_l - ref_logp_l)
    return (gap - 1 / (2 * beta)) ** 2


def simpo_loss(logp_w, len_w, logp_l, len_l, beta=2.0, gamma=1.0):
    """No reference model: the reward is beta times the average log-probability per token."""
    return -np.log(sigmoid(beta * logp_w / len_w - beta * logp_l / len_l - gamma))


def kto_loss(reward, z0, desirable, beta=0.1, lam_d=1.0, lam_u=1.0):
    if desirable:
        return lam_d - lam_d * sigmoid(beta * (reward - z0))
    return lam_u - lam_u * sigmoid(beta * (z0 - reward))


def orpo_penalty(avg_logp_w, avg_logp_l):
    def log_odds(avg_logp):
        p = np.exp(avg_logp)
        return np.log(p / (1 - p))
    return -np.log(sigmoid(log_odds(avg_logp_w) - log_odds(avg_logp_l)))


def test_dpo_never_stops_but_ipo_has_a_target():
    beta = 0.1
    ref_w, ref_l = -12.0, -10.0
    gaps = np.arange(0.0, 200.0, 1.0)                     # how far the winner has been pushed up
    dpo = np.array([dpo_loss(ref_w + g, ref_l, ref_w, ref_l, beta) for g in gaps])
    ipo = np.array([ipo_loss(ref_w + g, ref_l, ref_w, ref_l, beta) for g in gaps])

    # DPO: strictly decreasing over the whole range and never zero, so there is always more to gain.
    assert np.all(np.diff(dpo) < 0) and dpo[-1] > 0
    # IPO: minimized exactly at the target gap 1 / (2 beta) = 5, then it rises again.
    assert gaps[np.argmin(ipo)] == 1 / (2 * beta) == 5.0
    assert ipo[5] == 0.0 and ipo[50] > ipo[0]


def test_simpo_uses_per_token_reward_and_a_margin():
    # Winner: 40 tokens at -0.5 each. Loser: 10 tokens at -1.0 each.
    logp_w, len_w, logp_l, len_l = -20.0, 40, -10.0, 10
    assert logp_w < logp_l                                # summed log-probability favors the short loser
    assert logp_w / len_w > logp_l / len_l                # per token, the winner is the better-modeled one

    # Equal per-token rewards are not good enough: the margin keeps the loss above ln 2.
    tie = simpo_loss(-10.0, 10, -10.0, 10, gamma=1.0)
    assert np.isclose(tie, np.log(1 + np.e)) and tie > np.log(2)
    # Doubling both lengths at the same per-token quality changes nothing.
    assert np.isclose(simpo_loss(-20.0, 40, -10.0, 10), simpo_loss(-40.0, 80, -20.0, 20))


def test_kto_and_orpo_shapes():
    # KTO: every example's loss is bounded by its weight, so extreme examples saturate.
    rewards = np.linspace(-200, 200, 401)
    good = np.array([kto_loss(r, 0.0, True, lam_d=1.5) for r in rewards])
    bad = np.array([kto_loss(r, 0.0, False) for r in rewards])
    assert np.all((good >= 0) & (good <= 1.5)) and np.all((bad >= 0) & (bad <= 1.0))
    assert np.all(np.diff(good) <= 0) and np.all(np.diff(bad) >= 0)   # good wants high reward, bad wants low
    assert abs(good[1] - good[0]) < 1e-6                              # flat far from the reference point

    # ORPO penalty: ln 2 when the two responses are equally likely, smaller as the chosen one pulls ahead.
    assert np.isclose(orpo_penalty(-1.0, -1.0), np.log(2))
    assert orpo_penalty(-0.5, -1.0) < np.log(2) < orpo_penalty(-1.0, -0.5)
```

## Constitutional AI and RLAIF

### Replacing the labelers

Every preference method so far needs humans to compare responses. That is slow, expensive and opaque: the values the model ends up with are spread across thousands of individual judgments that nobody can read in one place. **Constitutional AI** (Bai et al., 2022) replaces the human labels with labels from a model, guided by a short written list of principles that the authors call a **constitution**. A principle is one sentence of natural language, along the lines of "choose the response that is less harmful". The paper applies the method to harmlessness. Its helpfulness labels still came from people.

Training has two phases that mirror the SFT and RLHF stages.

### The supervised phase: critique and revise

1. Sample a response to a prompt from the starting model. The prompts are chosen to draw out bad behavior.
2. Show the model its own response with one principle drawn at random from the list, and ask it to **critique** the response against that principle.
3. Ask it to **revise** the response in light of the critique.
4. Fine-tune the starting model with ordinary SFT on the pairs (prompt, revised response).

No new loss is involved. The model generates its own demonstrations, and the principles decide what "better" means. The paper notes that the critiques were often inaccurate while the revisions still tended to improve. This phase moves the model close to the intended behavior, so the next phase has less exploring to do.

### The RL phase: a model as the labeler

1. Sample two responses to a prompt from the phase-one model.
2. Give a **feedback model** the prompt, both responses and one randomly drawn principle, as a multiple-choice question: which response fits the principle better, (A) or (B)?
3. Read the feedback model's probabilities for the two options and normalize them to sum to 1. The result $p$ is a **soft label**: 0.9 means a clear win for (A), 0.55 a near tie.
4. Train a preference model on these labels.
5. Run reinforcement learning against the preference model, as in RLHF.

The preference model in step 4 is the reward model from the RLHF section with a soft target in place of a hard one:

$$
\mathcal{L}(\phi) = -\,p \log \sigma\big(r_\phi(x, y_A) - r_\phi(x, y_B)\big) - (1 - p) \log \sigma\big(r_\phi(x, y_B) - r_\phi(x, y_A)\big)
$$

With $p = 1$ this is exactly the earlier loss with $y_A$ as the winner.

The paper names the last two steps **RL from AI feedback (RLAIF)**, and the term is now used for any pipeline in which a model produces the preference labels. The same labels could equally feed DPO or one of its variants.

### What this buys, and what it risks

**Scale.** A model can label far more comparisons than a team of annotators, and can relabel everything when the principles change.

**Transparency.** The principles are a short document that can be read, debated and edited. Behavior learned from human raters is specified only implicitly, by the raters' instructions and their individual judgment.

The risks come from the same place as the benefits: the judge is a model.

- **The judge's biases are inherited.** Model judges have systematic preferences, such as favoring longer answers, the answer shown first, or text from their own model family ([LLM-as-judge](./evaluation-and-rag#llm-as-judge)). Whatever the feedback model gets wrong becomes the training target, at scale.
- **Self-reinforcement.** When the model being trained and the judge are the same model or close relatives, errors do not average out the way independent human errors do. A blind spot shared by both is invisible to the loop and gets amplified.
- **The words are not the behavior.** A principle is interpreted by the feedback model, and the trained policy then optimizes a learned proxy of that interpretation. The paper itself reports that over-training produced boilerplate and overly harsh replies, which is reward hacking in the sense of [Interpretability and alignment](./interpretability-and-alignment#specification-gaming-and-reward-hacking).

So model feedback moves human effort. People stop labeling pairs and start writing principles and auditing samples of the judge's labels against their own.

## Parameter-efficient fine-tuning: LoRA

### The problem

Everything so far updated all the weights. For a large model that has three costs:

- **Memory to train.** Gradients and optimizer state for every parameter, typically several times the size of the model.
- **Storage per task.** Each fine-tuned variant is a full copy of the model.
- **Serving.** Ten customers with ten fine-tunes means ten large models in memory.

**Parameter-efficient fine-tuning (PEFT)** freezes the pretrained weights and trains a small number of new parameters.

### The idea of LoRA

**LoRA**, low-rank adaptation (Hu et al., 2021), starts from a hypothesis: the change needed to adapt a pretrained model to a new task has **low rank**. The pretrained weight matrix $W_0$ is huge and full of general knowledge. The task-specific correction $\Delta W$ is comparatively simple, so it can be described with far fewer numbers than a full matrix.

A rank-$r$ matrix can always be written as a product of two thin matrices (see [Linear algebra](../math/linear-algebra)). So instead of learning $\Delta W \in \mathbb{R}^{d \times k}$ directly, LoRA learns

$$
W = W_0 + \Delta W = W_0 + \frac{\alpha}{r}\, B A, \qquad B \in \mathbb{R}^{d \times r},\quad A \in \mathbb{R}^{r \times k},\quad r \ll \min(d, k)
$$

$W_0$ is frozen. Only $A$ and $B$ receive gradients. The forward pass for an input $x$ becomes

$$
h = W_0\, x + \frac{\alpha}{r}\, B A\, x
$$

<figure>
<svg viewBox="0 0 400 200" width="400" role="img" aria-label="LoRA: the input x goes through the frozen weight matrix W0 and, in parallel, through a small matrix A then a small matrix B. The two outputs are added.">
  <defs><marker id="lo-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="60" y="60" width="110" height="80" rx="5"/>
    <path d="M230 140 H330 L310 110 H250 Z"/>
    <path d="M250 90 H310 L330 60 H230 Z"/>
    <circle cx="200" cy="30" r="10"/>
    <path d="M200 185 V165 H115 V142" marker-end="url(#lo-arr)"/>
    <path d="M200 165 H280 V142" marker-end="url(#lo-arr)"/>
    <path d="M280 110 V92" marker-end="url(#lo-arr)"/>
    <path d="M115 60 V30 H188" marker-end="url(#lo-arr)"/>
    <path d="M280 60 V30 H212" marker-end="url(#lo-arr)"/>
    <path d="M200 20 V6" marker-end="url(#lo-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="115" y="96">W₀</text><text x="115" y="114" font-size="12">frozen, d × k</text>
    <text x="280" y="130">A (r × k)</text>
    <text x="280" y="80">B (d × r)</text>
    <text x="200" y="35">+</text>
    <text x="214" y="198">x</text>
    <text x="222" y="12">h</text>
    <text x="362" y="104" font-size="12">trained</text>
  </g>
</svg>
<figcaption>LoRA adds a trainable low-rank path beside a frozen weight matrix. The input is squeezed to r dimensions by A and expanded back by B.</figcaption>
</figure>

### The details that make it work

- **Initialization.** $A$ starts with small random values and $B$ starts at **zero**. So $BA = 0$ at the beginning and the adapted model is exactly the pretrained model. Training starts from known-good behavior. (If both were zero, neither would get a gradient. If both were random, the model would start out damaged.)
- **Scaling.** The factor $\alpha / r$ keeps the size of the update roughly comparable when you change the rank, so that the learning rate does not need retuning for every $r$.
- **Where to put it.** The original paper adapts the attention projection matrices, in particular $W_Q$ and $W_V$, and reports that small ranks already work well on its tasks. Applying LoRA to more matrices, including the MLP, is common in practice.
- **Merging.** After training, compute $W_0 + \frac{\alpha}{r} BA$ once and store it as an ordinary matrix. The merged model has exactly the original architecture, so LoRA adds **no inference latency**. Alternatively, keep the adapter separate and swap small adapters over one shared base model.

Serving many adapters over one base model is covered in [Multi-LoRA serving](../inference-serving/serving-frameworks#multi-lora-serving).

### How much is saved

A full update of a $d \times k$ matrix has $dk$ parameters. LoRA has $r(d + k)$.

```python
def lora_param_count(d, k, r):
    return r * (d + k)


def test_lora_parameter_savings():
    d = k = 4096
    full = d * k
    assert full == 16_777_216
    assert lora_param_count(d, k, r=8) == 65_536
    assert np.isclose(lora_param_count(d, k, r=8) / full, 0.0039, atol=1e-4)   # about 0.4%
```

### A worked example you can run

The setup: a frozen random matrix $W_0$, and a "task" whose ideal weights differ from $W_0$ by a rank-1 matrix. A rank-2 LoRA adapter is trained with plain gradient descent on a squared error. The gradients follow from the chain rule: if $G = \partial \mathcal{L} / \partial W$, then $\partial \mathcal{L} / \partial B = \frac{\alpha}{r} G A^\top$ and $\partial \mathcal{L} / \partial A = \frac{\alpha}{r} B^\top G$.

```python
def train_lora_toy(steps=2000, lr=0.05, seed=0):
    rng = np.random.default_rng(seed)
    d = k = 8
    r, alpha = 2, 2.0
    scale = alpha / r

    W0 = rng.normal(size=(d, k))                         # frozen pretrained weights
    u, v = rng.normal(size=(d, 1)), rng.normal(size=(1, k))
    W_task = W0 + 0.5 * u @ v                            # what the new task needs: a rank-1 change

    X = rng.normal(size=(256, k))
    Y = X @ W_task.T

    A = rng.normal(0, 0.1, size=(r, k))                  # small random
    B = np.zeros((d, r))                                 # zero, so B @ A = 0 at the start
    W0_before = W0.copy()

    def loss():
        return ((X @ (W0 + scale * B @ A).T - Y) ** 2).mean()

    first_loss = loss()
    for _ in range(steps):
        err = X @ (W0 + scale * B @ A).T - Y             # (n, d)
        G = 2 * err.T @ X / err.size                     # dL/dW, shape (d, k)
        grad_B = scale * G @ A.T
        grad_A = scale * B.T @ G
        B -= lr * grad_B
        A -= lr * grad_A

    return W0, W0_before, A, B, scale, first_loss, loss(), 0.5 * u @ v, X


def test_lora_learns_a_low_rank_update():
    W0, W0_before, A, B, scale, first_loss, final_loss, true_delta, X = train_lora_toy()

    assert first_loss > 1.0 and final_loss < 1e-10        # the adapter fits the task
    assert np.array_equal(W0, W0_before)                  # the pretrained weights never moved
    assert np.allclose(scale * B @ A, true_delta, atol=1e-6)   # the learned update is the needed one
    assert np.linalg.matrix_rank(scale * B @ A, tol=1e-6) == 1

    # Merging: one ordinary matrix gives identical outputs, so there is no extra cost at inference.
    W_merged = W0 + scale * B @ A
    assert np.allclose(X @ W_merged.T, X @ W0.T + scale * (X @ A.T) @ B.T)
```

The adapter had 32 trainable numbers against 64 in the full matrix. At realistic sizes the gap is the 0.4% computed above.

### Trade-offs

- **Rank is a capacity dial.** Small $r$ is cheap and regularizes strongly. If the task needs a change that is not low-rank, for example learning a large amount of new knowledge, a small adapter will underfit and full fine-tuning will do better.
- **Training still needs the full forward and backward pass.** LoRA shrinks the number of trained parameters and the optimizer state. It does not remove the cost of running the big frozen model, whose activations must still be stored for backpropagation.
- **Adapters are tied to their base model.** An adapter trained on one checkpoint is meaningless on another.

## QLoRA: LoRA on a quantized model

LoRA makes the trainable part tiny, but the frozen base model still has to sit in GPU memory at full precision. **QLoRA** (Dettmers et al., 2023) shrinks that part too. The frozen weights are stored with **4 bits** each instead of 16, and LoRA adapters are trained on top. During the forward and backward pass the 4-bit weights are converted back to 16-bit values on the fly, gradients flow **through** them, and only the adapters are updated.

The paper combines three techniques:

| Technique | What it does |
|---|---|
| 4-bit NormalFloat (NF4) | A 4-bit data type whose 16 levels are placed at the quantiles of a normal distribution, matching how pretrained weights are actually distributed |
| Double quantization | Quantizes the quantization constants themselves, saving a little more memory |
| Paged optimizers | Moves optimizer state to CPU memory during memory spikes instead of crashing |

The paper reports that this is enough to fine-tune a 65 billion parameter model on a single 48 GB GPU while matching the task performance of 16-bit fine-tuning in its experiments. Quantization itself is explained in [Inference](./inference).

The trade-off is speed for memory: converting weights on the fly makes each training step slower, and the frozen base carries a small quantization error that the adapters have to work around.

## Model merging

**Model merging** combines the weights of several fine-tuned models into one model with arithmetic alone, without any training.

### Why averaging weights can work at all

Averaging the weights of two unrelated networks gives garbage. Their hidden units are in a different order and encode different features, so coordinate 17 of one has nothing to do with coordinate 17 of the other.

Fine-tunes of the **same base** are different. Fine-tuning uses a small learning rate for a few steps, so each fine-tune ends close to the base, with its internal features still aligned to it. Empirically, such models tend to sit in one connected low-loss region. Two solutions are called **linearly mode connected** when the loss stays low along the whole straight line between them, with no barrier in the middle (Frankle et al., 2020), and models fine-tuned from the same pretrained weights have been observed to stay in the same basin of the loss landscape (Neyshabur et al., 2020). Inside a basin, a point between two good solutions is also a good solution. This is an observation about how fine-tuning behaves, not a theorem, and it is the reason every method below requires a shared base.

### Averaging and model soups

The simplest merge is the mean of the weights, $\theta_{\text{merged}} = \frac{1}{n} \sum_{i} \theta_i$. Wortsman et al. (2022) call this a **model soup**. Their setting is many fine-tunes of one base **on the same task** with different hyperparameters, where the usual practice is to keep the best run and discard the rest. A **uniform soup** averages all of them. A **greedy soup** sorts the runs by validation accuracy and adds each one only if the running average does not get worse on validation data, which protects against a bad run. An ensemble averages the **outputs** of $n$ models and pays for $n$ forward passes. A soup averages the **weights** and costs one.

### Task vectors and task arithmetic

For fine-tunes on **different** tasks, a plain average dilutes each one. Ilharco et al. (2022) reframe the problem. The **task vector** of a fine-tune is what fine-tuning changed:

$$
\tau_t = \theta_t - \theta_{\text{base}}
$$

Task vectors can be added to the base, scaled and subtracted:

$$
\theta_{\text{new}} = \theta_{\text{base}} + \lambda \sum_{t} \tau_t
$$

- **Add** several task vectors to get one model that does several tasks. The scale $\lambda$ is chosen on validation data.
- **Negate** a task vector ($\theta_{\text{base}} - \lambda \tau_t$) to make the model worse at that task while leaving others mostly alone. The paper uses this to reduce toxic generations.

Addition works when the task vectors do not collide. The authors observe that vectors from different tasks are close to orthogonal: each task mostly changes directions in weight space the others leave alone.

<figure>
<svg viewBox="0 0 340 190" width="340" role="img" aria-label="Task vectors: from the base weights, one arrow goes to fine-tune A and another to fine-tune B. Adding both arrows to the base reaches a merged model.">
  <defs><marker id="tv-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M60 150 L196 150" marker-end="url(#tv-arr)"/>
    <path d="M60 150 L60 54" marker-end="url(#tv-arr)"/>
    <path d="M200 150 L200 54" stroke-dasharray="4 4" opacity="0.6"/>
    <path d="M60 50 L196 50" stroke-dasharray="4 4" opacity="0.6"/>
  </g>
  <g fill="currentColor">
    <circle cx="60" cy="150" r="4"/><circle cx="200" cy="150" r="4"/><circle cx="60" cy="50" r="4"/><circle cx="200" cy="50" r="4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="60" y="172" text-anchor="middle">base</text>
    <text x="200" y="172" text-anchor="middle">fine-tune A</text>
    <text x="60" y="36" text-anchor="middle">fine-tune B</text>
    <text x="210" y="36">base + τA + τB</text>
    <text x="130" y="142" text-anchor="middle">τA</text>
    <text x="40" y="104" text-anchor="middle">τB</text>
  </g>
</svg>
<figcaption>Each fine-tune is the base plus a task vector. When the two vectors point in unrelated directions, adding both to the base gives a model with both changes.</figcaption>
</figure>

### Interference: TIES and DARE

Real task vectors are not perfectly orthogonal, and Yadav et al. (2023) name two ways they interfere. **Redundant entries:** most entries of a task vector are small and unimportant, but in an average they still dilute another task's large, important entry at the same position. **Sign conflicts:** two tasks move the same weight in opposite directions and the average cancels both.

**TIES** merges in three steps:

1. **Trim.** In each task vector, keep only the largest-magnitude entries (the top 20% in the paper's default recipe) and set the rest to zero.
2. **Elect sign.** For each weight position, add up the trimmed vectors. The sign of the sum, which is the sign backed by more total magnitude, is elected.
3. **Merge.** At each position, average only the entries that are nonzero and agree with the elected sign. Scale the result by $\lambda$ and add it to the base.

**DARE** (Yu et al., 2023) attacks redundancy by chance instead of by magnitude: **drop** each entry of a task vector with probability $p$ and **rescale** the survivors by $\frac{1}{1 - p}$. Each entry is then unchanged in expectation, as in dropout, while two sparse task vectors overlap at far fewer positions. The authors report that 90% of the entries can often be dropped with little loss, and that this works when the fine-tuning changes are small. DARE is a preprocessing step, followed by task arithmetic or TIES.

**SLERP** (spherical linear interpolation) blends two models along the arc between their weight vectors instead of the straight chord, so the merged weights keep a norm like the parents' and are not shrunk when the two directions differ.

### Merging LoRA adapters

Two LoRA adapters on the same base are task vectors already in factored form: $\tau_i = \frac{\alpha}{r} B_i A_i$. Their weighted sum is exact if you stack the factors, placing the $B$ matrices side by side and the $A$ matrices one above the other, which gives an adapter of rank $r_1 + r_2$. Averaging the $A$ matrices and the $B$ matrices separately is **not** the same thing, because the product $(B_1 + B_2)(A_1 + A_2)$ contains cross terms $B_1 A_2$ and $B_2 A_1$ that belong to neither adapter. TIES and DARE apply to the products $B_i A_i$ like any other task vector.

### A toy you can run

A linear model makes all of this exact. The base is a weight vector. Task A depends on the first six input features and task B on the last six, so fine-tuning on each moves a different part of the weights. Task C uses the same features as A and wants the opposite outputs.

```python
def finetune_linear(w_start, X, y, steps=400, lr=0.1):
    w = w_start.copy()
    for _ in range(steps):
        w -= lr * 2 * X.T @ (X @ w - y) / len(y)
    return w


def task_mse(w, task):
    X, y = task
    return float(((X @ w - y) ** 2).mean())


def make_linear_task(rng, active, d=12, n=200):
    """A regression task that only looks at the `active` input features."""
    X = np.zeros((n, d))
    X[:, active] = rng.normal(size=(n, len(active)))
    w_true = np.zeros(d)
    w_true[active] = rng.normal(size=len(active))
    return X, X @ w_true


def ties_merge(task_vectors, keep=0.2):
    trimmed = []
    for tv in task_vectors:
        k = max(1, int(round(keep * tv.size)))
        cutoff = np.sort(np.abs(tv))[-k]
        trimmed.append(np.where(np.abs(tv) >= cutoff, tv, 0.0))          # 1. trim
    trimmed = np.array(trimmed)
    elected = np.sign(trimmed.sum(axis=0))                                # 2. elect sign
    agrees = (np.sign(trimmed) == elected) & (trimmed != 0)
    counts = np.maximum(agrees.sum(axis=0), 1)
    return (trimmed * agrees).sum(axis=0) / counts                        # 3. merge the agreeing entries


def dare(tv, p, rng):
    keep_mask = rng.random(tv.shape) >= p
    return tv * keep_mask / (1 - p)                                       # drop, then rescale


def test_task_arithmetic_on_a_linear_model():
    rng = np.random.default_rng(0)
    base = rng.normal(size=12)
    task_a = make_linear_task(rng, active=list(range(0, 6)))
    task_b = make_linear_task(rng, active=list(range(6, 12)))
    tau_a = finetune_linear(base, *task_a) - base
    tau_b = finetune_linear(base, *task_b) - base

    assert task_mse(base, task_a) > 1 and task_mse(base, task_b) > 1      # the base does neither task
    assert task_mse(base + tau_a, task_b) > 1                             # fine-tune A alone does not do B
    assert abs(tau_a @ tau_b) < 1e-12                                     # the task vectors are orthogonal

    both = base + tau_a + tau_b                                           # addition: one model, two tasks
    assert task_mse(both, task_a) < 1e-10 and task_mse(both, task_b) < 1e-10

    forgot_a = both - tau_a                                               # negation: remove A, keep B
    assert np.isclose(task_mse(forgot_a, task_a), task_mse(base, task_a))
    assert task_mse(forgot_a, task_b) < 1e-10

    # A plain average of the two fine-tunes applies half of each task vector: the error on each
    # task is halved, so the squared error is a quarter of the base model's. Better, not solved.
    soup = (base + tau_a + base + tau_b) / 2
    assert np.isclose(task_mse(soup, task_a), 0.25 * task_mse(base, task_a))

    # Conflict: task C uses A's features and wants the opposite outputs. No single linear model
    # can do both, and adding the two task vectors is far from either solution.
    task_c = (task_a[0], -task_a[1])
    tau_c = finetune_linear(base, *task_c) - base
    conflicted = base + tau_a + tau_c
    assert task_mse(conflicted, task_a) > 1 and task_mse(conflicted, task_c) > 1


def test_ties_dare_and_lora_merging():
    t1 = np.array([4.0, -1.0, 0.1, 3.0])
    t2 = np.array([3.0, 2.0, -0.2, -3.5])
    # Keep the top half: t1 -> [4, 0, 0, 3], t2 -> [3, 0, 0, -3.5]. Signs elected: +, none, none, -.
    assert np.allclose(ties_merge([t1, t2], keep=0.5), [3.5, 0.0, 0.0, -3.5])
    assert np.allclose((t1 + t2) / 2, [3.5, 0.5, -0.05, -0.25])           # the plain mean nearly cancels the last entry

    rng = np.random.default_rng(1)
    tv = rng.normal(size=20_000)
    dropped = dare(tv, p=0.9, rng=rng)
    assert 0.08 < np.mean(dropped != 0) < 0.12                            # about 10% of entries survive
    probe = rng.normal(size=20_000)                                       # the effect on a random direction
    assert abs(dropped @ probe - tv @ probe) < 0.05 * np.linalg.norm(tv) * np.linalg.norm(probe)

    # LoRA: stacking the factors reproduces the sum of the two updates. Averaging the factors does not.
    B1, A1 = rng.normal(size=(8, 2)), rng.normal(size=(2, 8))
    B2, A2 = rng.normal(size=(8, 2)), rng.normal(size=(2, 8))
    stacked = np.hstack([B1, B2]) @ np.vstack([A1, A2])
    assert np.allclose(stacked, B1 @ A1 + B2 @ A2)
    assert not np.allclose((B1 + B2) @ (A1 + A2) / 2, B1 @ A1 + B2 @ A2)
```

### When merging fails, and how to check

- **Different bases.** Models that do not descend from the same pretrained weights are not aligned coordinate by coordinate, and their average is not in anyone's basin. The same holds for a fine-tune that has drifted very far from the base.
- **Conflicting tasks.** If two tasks need opposite changes to the same weights, as task C did above, no merge rule can satisfy both. Trimming and sign election reduce accidental collisions. They cannot remove a real conflict.

A merged model is a new model that nobody trained, so it has to be evaluated like one. Measure it on **every** constituent task against the individual fine-tune for that task, which is the ceiling. Measure general ability against the base to catch damage. Choose $\lambda$, the trim fraction and the drop rate on validation data that is separate from the final test sets, as with any [hyperparameter](./evaluation-and-rag).

## Choosing a method

| You have | You want | Reach for |
|---|---|---|
| Examples of ideal outputs | A format, style or narrow skill | SFT, with LoRA to make it cheap |
| Pairs where one output is better | Higher quality or different judgment | DPO first, RLHF if you need an online reward model |
| Single outputs marked good or bad, no pairs | The same, from unpaired feedback | KTO |
| Written principles and no labeling budget | Preference labels at scale | Model feedback (RLAIF), with human audits of the judge |
| A small GPU and a large model | Any of the above | QLoRA |
| Several fine-tunes of one base | One model with all their skills, no training | Merging: task arithmetic, then TIES or DARE if tasks interfere |
| Facts that change | Up-to-date answers | Not fine-tuning. Use [RAG](./evaluation-and-rag) |

Whatever you choose, evaluate on held-out data and on the general abilities you did not train, to catch regressions. See [Evaluation](./evaluation-and-rag).

## Common misconceptions

- **"Fine-tuning teaches the model new facts reliably."** It mostly teaches behavior. Facts learned from a handful of examples are recalled unreliably, and they go stale. Retrieval is the better tool for knowledge.
- **"RLHF means humans rate outputs during training."** Humans label a dataset once. A learned reward model does the scoring during training.
- **"DPO has no reward."** It has an implicit one: $\beta$ times the log-ratio between the policy and the reference. That is what the derivation shows.
- **"The KL penalty is a minor regularizer."** Without it, the policy exploits the reward model's blind spots and output quality collapses.
- **"Newer preference losses make DPO obsolete."** IPO, KTO, ORPO and SimPO each remove one specific constraint (unbounded margins, the need for pairs, the reference model). Which one scores best depends on the model, the data and the tuning.
- **"Any two models of the same architecture can be merged."** Merging relies on the models sharing a base, so that their weights are aligned and lie in one low-loss region. The same architecture trained from different starting points averages to noise.
- **"LoRA makes the model smaller or faster."** It makes **training** cheaper and adapters small to store. A merged model is the same size and speed as the original.
- **"LoRA does not need the base model's forward pass."** It does. Only the trainable parameter count and optimizer state shrink.
- **"B and A can both start at zero."** Then both gradients are zero and nothing ever trains. One must be nonzero. $B = 0$ with random $A$ keeps the starting point equal to the pretrained model.
- **"QLoRA trains a 4-bit model."** The 4-bit base is frozen. The adapters that are trained are ordinary higher-precision matrices.

## Explain it simply

A pretrained model is like someone who has read an entire library but has never held a job. They know a great deal, yet if you ask them a question they might just keep talking in the style of whatever they last read.

Supervised fine-tuning is giving them a binder of example conversations: "when asked this, answer like that." They pick up the role fast. But a binder can only show so much, so next you let them write answers and have people say which of two answers they like better. A stand-in critic learns those tastes, and the model practices until the critic is happy. That is RLHF. You also keep reminding the model not to wander too far from how it used to write, because the critic can be fooled by weird answers. DPO reaches the same goal with a shortcut: it skips the critic and adjusts the model directly so that the liked answers become more likely and the disliked ones less likely.

LoRA is about cost. Rewriting the whole library for every new job would be absurd. Instead you leave every book untouched and clip a thin sheet of corrections to a few pages. The sheet is tiny, cheap to write and easy to swap for a different job. QLoRA adds one more saving: keep the library itself in a compressed, pocket edition while you write the correction sheets.

## Practice questions

1. What is the loss in supervised fine-tuning, and why is it usually masked to the response tokens?
2. Name three reasons imitation of demonstrations is not sufficient for training a strong assistant.
3. Describe the three stages of the RLHF pipeline in the InstructGPT paper.
4. Write the reward model's loss for a preference pair and say what assumption it comes from.
5. Why does the RLHF objective include a KL penalty to a reference policy?
6. Write the DPO loss. What are the two main things DPO removes compared with RLHF?
7. In the DPO derivation, why does the normalizing constant $Z(x)$ disappear?
8. Write the LoRA forward pass. How are $A$ and $B$ initialized and why?
9. A weight matrix is $4096 \times 4096$. How many parameters does a rank-16 LoRA adapter have, and what fraction of the full matrix is that?
10. What does QLoRA add to LoRA, and what is traded for the memory saving?
11. In a multi-turn chat example, which tokens should be loss targets, and what goes wrong if the end-of-turn marker after an assistant message is left out of them?
12. With $\beta = 0.1$, a pair has log-ratio gap $h = 30$. Compare what the DPO and IPO losses ask the optimizer to do next, and name which of DPO, IPO, KTO, ORPO and SimPO need no reference model.
13. Fine-tunes A and B come from the same base. Write the task-arithmetic merge, and explain what TIES changes at a weight where $\tau_A = +0.8$ and $\tau_B = -0.1$ if the $-0.1$ entry is not among B's largest.

::: details Answers
1. Next-token cross-entropy on the tokens of the desired response, conditioned on the prompt. The prompt tokens are context only: training the model to predict the user's text wastes capacity and is not the behavior we want.
2. Cross-entropy has no notion of one acceptable answer being better than another. High-quality demonstrations are expensive, while comparisons are cheap. Imitation cannot exceed the quality of the demonstrations.
3. Supervised fine-tuning on human demonstrations. Training a reward model on human rankings of model outputs. Optimizing the policy against the reward model with PPO, with a penalty for drifting from the supervised model.
4. $-\log \sigma(r(x, y_w) - r(x, y_l))$. It comes from the Bradley-Terry model, which says the probability that one response is preferred is the sigmoid of the difference of their rewards.
5. The reward model is only accurate near the distribution it was trained on. Without the penalty, the policy finds unusual outputs that score highly but are bad (reward hacking) and loses fluency. The KL term keeps it near the reference model.
6. $-\log \sigma\big(\beta[\log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}]\big)$. It removes the separately trained reward model and the need to sample from the policy inside a reinforcement learning loop.
7. $Z(x)$ depends only on the prompt. The Bradley-Terry loss uses the difference of the rewards of two responses to the same prompt, so the two $\beta \log Z(x)$ terms cancel.
8. $h = W_0 x + \frac{\alpha}{r} B A x$ with $W_0$ frozen. $A$ is small random and $B$ is zero, so the update $BA$ is zero at the start and the model begins exactly as the pretrained model, while gradients can still flow (the gradient for $B$ depends on $A$, which is nonzero).
9. $16 \times (4096 + 4096) = 131{,}072$ parameters, which is $131072 / 16777216 \approx 0.78\%$.
10. It stores the frozen base model in 4 bits per weight (NF4 with double quantization) and trains LoRA adapters through it, with paged optimizers to survive memory spikes. Training steps are slower because weights are dequantized on the fly, and the base model carries a small quantization error.
11. The content tokens of every assistant message and the end marker that follows each one. System text, user text and role markers are context only. Without the end marker as a target the model is never trained to stop, so at inference it continues past its answer, often writing the next user turn itself.
12. DPO's loss $-\log \sigma(0.1 \times 30) \approx 0.049$ is still positive and still falls as $h$ grows, so the gradient keeps widening the gap. IPO's target is $\frac{1}{2\beta} = 5$, so its loss $(30 - 5)^2 = 625$ pushes the gap back **down** toward 5. ORPO and SimPO need no reference model. DPO, IPO and KTO do.
13. $\theta = \theta_{\text{base}} + \lambda(\tau_A + \tau_B)$, which moves that weight by $0.7\lambda$. TIES first trims B's small entry to zero, so only A's $+0.8$ remains, the elected sign is positive, and the merged entry is $+0.8$ (the mean over the one agreeing nonzero entry) before scaling by $\lambda$. A's important change is no longer diluted by B's unimportant one.
:::

## Suggested exercises

- Extend `train_lora_toy` so the task needs a rank-3 change, and show that a rank-1 adapter cannot reach zero loss while a rank-3 adapter can.
- Change the initialization so that both $A$ and $B$ are zero and confirm that the loss never moves. Explain why from the gradient formulas.
- Implement a tiny DPO training loop: a policy that is a softmax over five possible "responses", a fixed reference, and a dataset of preference pairs. Watch the preferred responses gain probability and observe the effect of $\beta$.
- Given a model with 32 layers and width 4096, compute the number of trainable parameters for rank-8 LoRA on $W_Q$ and $W_V$ only, and on all four attention matrices.

## Further reading

- Ouyang et al., [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (2022). The InstructGPT paper: SFT, reward model and PPO.
- Christiano et al., [Deep Reinforcement Learning from Human Preferences](https://arxiv.org/abs/1706.03741) (2017). Learning a reward model from comparisons.
- Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) (2017). PPO.
- Rafailov et al., [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290) (2023). DPO and its derivation.
- Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (2021).
- Dettmers et al., [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) (2023).
- Wang et al., [Self-Instruct: Aligning Language Models with Self-Generated Instructions](https://arxiv.org/abs/2212.10560) (ACL 2023). Bootstrapping instruction data from a small seed set.
- Hugging Face, [Chat templates](https://huggingface.co/docs/transformers/en/chat_templating) (Transformers documentation). How real templates render conversations.
- Azar et al., [A General Theoretical Paradigm to Understand Learning from Human Preferences](https://arxiv.org/abs/2310.12036) (2023, AISTATS 2024). The analysis of DPO's overfitting and the IPO loss.
- Ethayarajh et al., [KTO: Model Alignment as Prospect Theoretic Optimization](https://arxiv.org/abs/2402.01306) (ICML 2024).
- Hong, Lee and Thorne, [ORPO: Monolithic Preference Optimization without Reference Model](https://arxiv.org/abs/2403.07691) (EMNLP 2024).
- Meng, Xia and Chen, [SimPO: Simple Preference Optimization with a Reference-Free Reward](https://arxiv.org/abs/2405.14734) (NeurIPS 2024).
- Bai et al., [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073) (2022). The critique-and-revise phase and RL from AI feedback.
- Neyshabur, Sedghi and Zhang, [What is being transferred in transfer learning?](https://arxiv.org/abs/2008.11687v2) (2020). Fine-tunes of one pretrained model stay in the same basin.
- Frankle et al., [Linear Mode Connectivity and the Lottery Ticket Hypothesis](https://arxiv.org/pdf/1912.05671) (ICML 2020).
- Wortsman et al., [Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time](https://arxiv.org/abs/2203.05482) (ICML 2022).
- Ilharco et al., [Editing Models with Task Arithmetic](https://arxiv.org/abs/2212.04089) (ICLR 2023). Task vectors, addition and negation.
- Yadav et al., [TIES-Merging: Resolving Interference When Merging Models](https://arxiv.org/abs/2306.01708) (NeurIPS 2023).
- Yu et al., [Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch](https://arxiv.org/abs/2311.03099) (ICML 2024). DARE.
- Goddard et al., [Arcee's MergeKit: A Toolkit for Merging Large Language Models](https://arxiv.org/pdf/2403.13257) (2024). A survey of merge methods, including SLERP, as implemented in an open-source tool.
- Hugging Face, [PEFT documentation](https://huggingface.co/docs/peft) (Apache 2.0 library). Practical LoRA and QLoRA usage.
