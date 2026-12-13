---
title: "Fine-tuning"
description: "How a pretrained language model is adapted: supervised fine-tuning, RLHF, DPO and parameter-efficient methods like LoRA and QLoRA, with the math and trade-offs."
seoTitle: "Fine-tuning LLMs: SFT, RLHF, DPO and LoRA explained"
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

### Why imitation is not enough

SFT has a ceiling. The model learns to produce answers that **look like** the demonstrations. Three things are missing:

- **No notion of better and worse.** Cross-entropy treats every demonstrated answer as equally correct and says nothing about answers that were not demonstrated.
- **Demonstrations are expensive.** Writing an excellent answer is hard. Saying which of two answers is better is much easier and faster for a human.
- **You cannot exceed the demonstrator.** Imitation aims at the average of the training answers.

Preference learning addresses all three.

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

## Choosing a method

| You have | You want | Reach for |
|---|---|---|
| Examples of ideal outputs | A format, style or narrow skill | SFT, with LoRA to make it cheap |
| Pairs where one output is better | Higher quality or different judgment | DPO first, RLHF if you need an online reward model |
| A small GPU and a large model | Any of the above | QLoRA |
| Facts that change | Up-to-date answers | Not fine-tuning. Use [RAG](./evaluation-and-rag) |

Whatever you choose, evaluate on held-out data and on the general abilities you did not train, to catch regressions. See [Evaluation](./evaluation-and-rag).

## Common misconceptions

- **"Fine-tuning teaches the model new facts reliably."** It mostly teaches behavior. Facts learned from a handful of examples are recalled unreliably, and they go stale. Retrieval is the better tool for knowledge.
- **"RLHF means humans rate outputs during training."** Humans label a dataset once. A learned reward model does the scoring during training.
- **"DPO has no reward."** It has an implicit one: $\beta$ times the log-ratio between the policy and the reference. That is what the derivation shows.
- **"The KL penalty is a minor regularizer."** Without it, the policy exploits the reward model's blind spots and output quality collapses.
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
- Hugging Face, [PEFT documentation](https://huggingface.co/docs/peft) (Apache 2.0 library). Practical LoRA and QLoRA usage.
