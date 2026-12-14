---
title: "Prompting, reasoning and test-time compute"
description: "How prompts steer a fixed model, why in-context learning and chain of thought work, and how voting, verifiers and search trade compute for accuracy."
seoTitle: "Prompting, chain of thought and test-time compute explained"
reviewed: "2026-12-13"
---

# Prompting, reasoning and test-time compute

A trained language model is one fixed function, and the prompt is the only input you control: it selects which of the model's many behaviors you get. **Test-time compute** is everything you can spend after training to get a better answer from the same weights: letting the model write out its reasoning, sampling several answers and voting, checking candidates with a verifier, or searching over partial solutions.

## Where this fits

[Tokenization and pretraining](./tokenization-and-pretraining) explained how a model learns to predict the next token, and [Inference](./inference) explained the loop that turns those predictions into text. This chapter sits directly on top of that loop. Nothing here changes the weights. Everything here changes either **what the model is conditioned on** (prompting, in-context examples) or **how many tokens and samples you spend per question** (reasoning, voting, verification, search).

The chapter has two halves that mirror each other.

- **Prompting and in-context learning**: how a prompt picks a behavior, why a few examples can teach a task without any gradient step, and why the result is fragile.
- **Spending compute at inference**: chain of thought, self-consistency, best-of-n with a verifier, reward models that score steps, search, and models trained to reason. It ends with the budgeting question: for a fixed amount of compute, is a bigger model, more samples or a search the best buy?

The alternative to all of this is changing the weights, covered in [Fine-tuning](./fine-tuning). The training method behind modern reasoning models is covered in [RL for language models](../reinforcement-learning/rl-for-llms), and this chapter links to it instead of deriving it again. Wrapping a reasoning model in a loop with tools is the subject of [Tool use and agent loops](../agents/tool-use-and-agent-loops).

## A prompt is conditioning

### One function, many behaviors

A language model computes $p_\theta(\text{next token} \mid \text{context})$. The parameters $\theta$ are frozen at inference. The same $\theta$ translates French, writes SQL, role-plays a pirate and grades essays, because all of those appeared, in some form, as continuations of text during pretraining. The **prompt** is the context you supply, and its job is to make the continuation you want the most probable one.

That framing explains most prompting advice. You are not giving orders to an agent that then decides what to do. You are writing the beginning of a document, and the model continues it in the way its training makes most likely. A vague beginning is consistent with many continuations, so you get an average of them. A specific beginning is consistent with few.

The standard ingredients:

- **Zero-shot.** Describe the task and give the input, with no examples. Works when the task is common enough that a description identifies it.
- **Few-shot.** Add a handful of worked input and output pairs before the real input. The examples pin down things that are tedious to describe: the label set, the length, the tone, the exact output format.
- **Instructions.** Explicit statements of the goal, constraints and audience. Models fine-tuned for chat are trained to treat these as binding (see [supervised fine-tuning](./fine-tuning#supervised-fine-tuning)), which is why plain instructions work far better on them than on a raw pretrained model.
- **Roles.** Chat models are trained on conversations split into system, user and assistant turns, marked with special tokens. The system turn conventionally carries standing instructions. A role is still only conditioning: it shifts probabilities, it is not an access-control mechanism.
- **Delimiters.** Markers such as XML-style tags or triple quotes that separate instructions from data. They reduce the chance that a sentence inside a pasted document is read as an instruction, and they give the model unambiguous spans to refer to.
- **Output formats.** Ask for JSON, a fixed heading structure or a single letter. When the format must be exact, enforce it with [constrained decoding](./inference#constrained-decoding) instead of hoping.

A prompt that uses all of them:

```text
System: You label support tickets. Answer with exactly one word: billing, bug or other.

User:
<examples>
Ticket: I was charged twice this month.      Label: billing
Ticket: The export button does nothing.      Label: bug
Ticket: Do you have an office in Lisbon?     Label: other
</examples>
<ticket>
The invoice shows the wrong tax rate.
</ticket>
Label:
```

### Conditioning as inference over tasks

A useful mental model, made precise later in this chapter, is that the model holds a prior over "what kind of document is this and what task is going on", and the prompt is evidence that updates it. The toy below makes that literal. The "model" knows four possible tasks with prior weights, standing in for how often each showed up in pretraining. Each demonstration multiplies in a likelihood, and the prediction for a new input is the posterior-weighted mix.

```python
from math import comb

import numpy as np

TOY_TASKS = {
    "add 2": lambda x: x + 2,
    "double": lambda x: 2 * x,
    "square": lambda x: x * x,
    "negate": lambda x: -x,
}
TOY_PRIOR = {"add 2": 0.4, "double": 0.3, "square": 0.2, "negate": 0.1}


def task_posterior(demos, prior=TOY_PRIOR, noise=0.05):
    """Posterior over tasks after seeing (input, output) demonstrations.

    A demonstration agrees with a task with probability 1 - noise if the task maps
    input to output, and otherwise gets a small leftover probability."""
    post = {}
    for name, f in TOY_TASKS.items():
        likelihood = 1.0
        for x, y in demos:
            likelihood *= (1 - noise) if f(x) == y else noise / 3
        post[name] = prior[name] * likelihood
    total = sum(post.values())
    return {name: v / total for name, v in post.items()}


def predictive(demos, x_query):
    """Distribution over outputs for x_query: each task votes with its posterior weight."""
    out = {}
    for name, weight in task_posterior(demos).items():
        y = TOY_TASKS[name](x_query)
        out[y] = out.get(y, 0.0) + weight
    return out


def test_prompt_as_task_inference():
    # Zero-shot: the answer for input 3 just follows the prior. "add 2" wins, so 5.
    zero_shot = predictive([], 3)
    assert max(zero_shot, key=zero_shot.get) == 5

    # One demonstration, 2 -> 4, rules out "negate" but fits add 2, double AND square.
    one = task_posterior([(2, 4)])
    assert one["negate"] < 0.01 and one["add 2"] > one["double"] > one["square"] > 0.2

    # A second, well-chosen demonstration, 3 -> 9, separates them.
    two = task_posterior([(2, 4), (3, 9)])
    assert two["square"] > 0.94
    few_shot = predictive([(2, 4), (3, 9)], 5)
    assert max(few_shot, key=few_shot.get) == 25

    # A wrong label in the examples makes the model less sure: (3, 6) fits "double", (5, 25) fits "square".
    confused = task_posterior([(2, 4), (3, 6), (5, 25)])
    assert 0.3 < confused["square"] < 0.6 and confused["double"] > 0.3
```

Three lessons carry over to real models. With no examples, you get the prior: the most common reading of your words. An ambiguous example (2 maps to 4) barely helps, because it fits several tasks at once. Good examples are the ones that **distinguish** the task you mean from its neighbors.

### Why prompts are brittle

Few-shot prompting is sensitive to details that should not matter. Zhao et al. (2021) studied this on GPT-3 and found that accuracy on the same task could move from near chance to near the best reported results depending on the prompt format, which examples were chosen and the order they were listed in. They traced much of it to three biases in which label the model favors:

- **Majority label bias**: the model leans toward labels that appear more often among the examples.
- **Recency bias**: it leans toward labels that appear near the end of the prompt.
- **Common token bias**: it leans toward label words that were frequent in pretraining text.

Lu et al. (2021) looked at ordering alone and found that permuting the same set of examples could separate strong performance from random guessing, that the effect persisted in larger models, and that an order that worked for one model did not transfer to another.

The conditioning view predicts all of this. The model is not reading the examples as a labeled training set with an order-invariant loss. It is predicting the next token of one long string, and the last few lines and the overall label counts are legitimate evidence about what comes next in ordinary text.

**Calibration.** Zhao et al. also proposed a cheap fix, **contextual calibration**. Keep the prompt and examples but replace the real input with a content-free one such as "N/A". Whatever label distribution comes out is pure bias, since there was nothing to classify. Then rescale every real prediction so that the content-free input would have come out uniform. In the simplest version, divide each class probability by its content-free probability and renormalize.

```python
def softmax_rows(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def test_contextual_calibration_removes_label_bias():
    rng = np.random.default_rng(0)
    n = 20_000
    labels = rng.integers(0, 2, size=n)

    # Evidence in the input: a logit that points at the true class, with noise.
    evidence = np.zeros((n, 2))
    evidence[np.arange(n), labels] = 1.0
    evidence += rng.normal(scale=1.0, size=(n, 2))

    # The prompt (say, three of four examples labeled class 0) adds a fixed bias.
    prompt_bias = np.array([1.5, 0.0])
    probs = softmax_rows(evidence + prompt_bias)
    biased_accuracy = (probs.argmax(axis=1) == labels).mean()

    # Content-free input: no evidence, so the output is the bias alone.
    p_content_free = softmax_rows(prompt_bias[None, :])[0]
    calibrated = probs / p_content_free
    calibrated /= calibrated.sum(axis=1, keepdims=True)
    calibrated_accuracy = (calibrated.argmax(axis=1) == labels).mean()

    unbiased_accuracy = (evidence.argmax(axis=1) == labels).mean()
    assert p_content_free[0] > 0.8                       # "N/A" is called class 0 four times in five
    assert biased_accuracy < 0.70                        # the bias costs accuracy
    assert np.isclose(calibrated_accuracy, unbiased_accuracy)   # calibration undoes it exactly here
    assert calibrated_accuracy > 0.75
```

In this toy the bias is a constant shift of the logits, so calibration removes it exactly. Real biases also depend on the input, so real calibration helps without being exact. The practical habits that follow: balance the labels in your examples, shuffle or rotate their order, and never judge a prompt on one ordering.

## In-context learning

### What it is

**In-context learning** is a model performing a task from examples in its prompt, with no change to its weights. The phenomenon was established at scale by the GPT-3 paper (Brown et al., 2020), as described in [what scale buys](./tokenization-and-pretraining#what-scale-buys-in-context-learning). It is surprising because nothing in the training objective mentions tasks or examples. The model was only ever asked to predict the next token.

There are two broad explanations. They are not rivals so much as descriptions at different levels, and the evidence for each is of a different kind.

### Explanation 1: identifying a task the model already knows

Pretraining text is coherent over long ranges. A document has a topic, a language, a style and often an implicit task (a table of translations, a list of questions and answers), and predicting the next token well requires inferring those hidden properties from the text so far. A few-shot prompt is then one more document: the examples reveal the latent task, and the model continues accordingly. The toy in the previous section is exactly this computation.

Xie et al. (2021) made the argument formal. They model pretraining data as a mixture of hidden Markov models, where each document is generated from a latent concept, and prove that a model that fits this distribution performs in-context learning by implicitly inferring the concept shared by the prompt's examples, even though prompts look different from pretraining documents. This is a theorem about a stylized data distribution, plus experiments on a small synthetic dataset built to match it. It shows that implicit Bayesian inference is **sufficient** to produce in-context learning. It does not show that this is what a production model computes on real text.

An empirical result points the same way. Min et al. (2022) replaced the labels in few-shot demonstrations with random ones and found that performance on a range of classification and multiple-choice tasks dropped only slightly. What mattered more was that the demonstrations showed the label space, the kind of input text and the overall format. In those settings, the examples were acting less like training data and more like a pointer to a task the model could already do. The size of this effect depends on the model and the task, so treat it as evidence about a regime, not a law.

### Explanation 2: running a learning algorithm in the forward pass

Task identification cannot be the whole story, because models also pick up mappings in context that cannot have been in pretraining, such as an arbitrary linear function with freshly drawn coefficients. Garg et al. (2022) trained transformers from scratch on prompts of the form $x_1, f(x_1), \dots, x_k, f(x_k), x_{\text{query}}$ with a new random function $f$ in every prompt. For linear $f$, the trained model's predictions for unseen functions were comparable to the optimal least squares estimator, and the same approach worked for sparse linear functions, small neural networks and decision trees. A forward pass can therefore **implement a learning algorithm**.

Which algorithm? Two papers gave constructive answers for linear regression. Von Oswald et al. (2022) showed that a single linear self-attention layer can produce exactly the update of one gradient descent step on a regression loss, and that small trained self-attention-only transformers either behave like gradient descent or end up with weights that match the construction. Akyürek et al. (2022) proved that transformers can implement gradient descent and closed-form ridge regression, and found that trained in-context learners match different estimators depending on depth and noise.

The core of the construction fits in a few lines. Start linear regression from $w = 0$ and take one gradient step on the squared error over the in-context examples:

$$
w_1 = \frac{\eta}{n} \sum_{i=1}^{n} y_i\, x_i, \qquad \hat{y}_{\text{query}} = w_1^\top x_{\text{query}} = \frac{\eta}{n} \sum_{i=1}^{n} y_i \,\big(x_i^\top x_{\text{query}}\big)
$$

Read the right-hand side as attention. The query token compares itself with each example through the dot product $x_i^\top x_{\text{query}}$ (a query-key score with no softmax), and sums the examples' labels $y_i$ (the values) weighted by those scores. One gradient step **is** one linear attention readout.

```python
def one_gd_step_prediction(X, y, x_query, lr):
    """Fit w by ONE gradient step from w = 0 on mean squared error / 2, then predict."""
    n = len(X)
    grad_at_zero = -(X.T @ y) / n            # gradient of (1/2n) * sum (w.x_i - y_i)^2 at w = 0
    w = -lr * grad_at_zero
    return w @ x_query


def linear_attention_prediction(X, y, x_query, lr):
    """The same number, computed the way an attention head would."""
    scores = X @ x_query                     # query-key dot products, one per in-context example
    return lr / len(X) * (scores @ y)        # weighted sum of the values (the labels)


def many_gd_steps_prediction(X, y, x_query, lr, steps):
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        w -= lr * X.T @ (X @ w - y) / len(X)
    return w @ x_query


def test_attention_can_implement_gradient_descent():
    rng = np.random.default_rng(1)
    n, d = 40, 5
    w_true = rng.normal(size=d)              # a brand-new task, never seen in "training"
    X = rng.normal(size=(n, d))
    y = X @ w_true
    x_query = rng.normal(size=d)

    a = one_gd_step_prediction(X, y, x_query, lr=0.5)
    b = linear_attention_prediction(X, y, x_query, lr=0.5)
    assert np.isclose(a, b)

    # More steps (more layers, in the construction) approach the least squares answer.
    w_ls = np.linalg.lstsq(X, y, rcond=None)[0]
    truth = w_ls @ x_query
    err_1 = abs(many_gd_steps_prediction(X, y, x_query, 0.5, 1) - truth)
    err_50 = abs(many_gd_steps_prediction(X, y, x_query, 0.5, 50) - truth)
    assert err_50 < 1e-3 < err_1
```

### The mechanism seen from inside

A third line of evidence comes from interpretability. An **induction head** is an attention head that, on seeing a token A that appeared earlier followed by B, attends to that earlier B and predicts it again. It completes the pattern "A B ... A" with "B", which is the most primitive form of learning from context. The two-head circuit behind it is described in [Interpretability and alignment](./interpretability-and-alignment#circuits). Olsson et al. (2022) reported that induction heads form at the same point in training at which in-context learning ability jumps, and hypothesized that they are the main mechanism behind in-context learning in general. They are explicit about the strength of their evidence: causal for small attention-only models, only correlational for large models with MLP layers.

### What is established and what is not

| Claim | Status |
|---|---|
| Large pretrained models perform new tasks from examples in the prompt | Established empirically |
| Transformers **can** implement learning algorithms such as gradient descent in a forward pass | Proved by construction; observed in small models trained on synthetic regression |
| Implicit Bayesian inference over latent tasks produces in-context learning | Proved for a stylized data distribution |
| Induction heads drive in-context learning | Causal evidence in small attention-only models, correlational in large ones |
| A production model answering your few-shot prompt is running gradient descent internally | Hypothesis. Not shown |

The honest summary: real in-context learning is probably a blend. Sometimes the examples mostly select a known task, sometimes the model fits something new from them, and the mix depends on the model, the task and the number of examples. The constructions prove what is possible. They do not tell you what a given model does on a given prompt.

## Chain of thought

### The observation

Ask a model a multi-step word problem and demand the answer immediately, and it often fails. Let it write out intermediate steps first, and the same model succeeds far more often. Nye et al. (2021) showed this with models trained to write intermediate results to a "scratchpad" for tasks such as long addition and program execution. Wei et al. (2022) showed that few-shot examples containing worked reasoning are enough to elicit it from large models, and named it **chain-of-thought** prompting. Kojima et al. (2022) showed that no examples are needed: appending "Let's think step by step" before the answer improved zero-shot accuracy on arithmetic and symbolic reasoning benchmarks.

```text
Direct:
Q: A shop has 23 apples. It sells 9, then receives 3 crates of 6. How many apples now?
A: 32

Chain of thought:
Q: A shop has 23 apples. It sells 9, then receives 3 crates of 6. How many apples now?
A: After selling 9 there are 23 - 9 = 14. Three crates of 6 is 18. 14 + 18 = 32. The answer is 32.
```

### Why writing steps helps: serial depth

Why should writing things down matter to a machine that could, in principle, do the arithmetic silently? The answer comes from the shape of the computation.

A transformer with $L$ layers computes each output token with **one forward pass**: a fixed sequence of $L$ rounds of attention and MLP. Within a pass, information can only move up through the layers. However wide the layers are, the number of **sequential** steps available between reading the input and emitting a token is bounded by $L$. Some problems need more sequential steps than that: the output of step 7 is needed to begin step 8, and no amount of parallel width substitutes.

Generation offers a way out. Each emitted token is appended to the context, and the next forward pass can attend to it. A value computed at the top of the network in one pass becomes an input at the bottom of the network in the next. So a model that writes $m$ tokens before its answer has chained $m$ forward passes, each of which can build on the written results of the earlier ones. The token stream is the model's **working memory**, and it is the only state that survives from one pass to the next (the [KV cache](./inference#the-kv-cache) stores intermediate vectors, but those are a function of the tokens and nothing more).

<figure>
<svg viewBox="0 0 360 200" width="360" role="img" aria-label="Top row: answering directly uses one forward pass through a fixed number of layers. Bottom row: with chain of thought each written step is fed back in, so every later pass reads the earlier steps.">
  <defs><marker id="cot-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="30" width="90" height="28" rx="4"/><rect x="135" y="30" width="90" height="28" rx="4"/><rect x="260" y="30" width="90" height="28" rx="4"/>
    <path d="M100 44 H133" marker-end="url(#cot-arr)"/><path d="M225 44 H258" marker-end="url(#cot-arr)"/>
    <rect x="10" y="120" width="70" height="28" rx="4"/><rect x="105" y="120" width="60" height="28" rx="4"/><rect x="190" y="120" width="60" height="28" rx="4"/><rect x="275" y="120" width="75" height="28" rx="4"/>
    <path d="M80 134 H103" marker-end="url(#cot-arr)"/><path d="M165 134 H188" marker-end="url(#cot-arr)"/><path d="M250 134 H273" marker-end="url(#cot-arr)"/>
    <path d="M45 150 Q 180 190 312 150" stroke-dasharray="4 4"/><path d="M135 150 Q 225 174 300 150" stroke-dasharray="4 4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="180" y="18">Direct: one pass, depth L</text>
    <text x="55" y="49">question</text><text x="180" y="49">L layers</text><text x="305" y="49">answer</text>
    <text x="180" y="108">Chain of thought: one pass per written token</text>
    <text x="45" y="139">question</text><text x="135" y="139">step 1</text><text x="220" y="139">step 2</text><text x="312" y="139">answer</text>
    <text x="180" y="195">later passes read the earlier written steps</text>
  </g>
</svg>
<figcaption>Answering directly gives the model one fixed-depth pass. Writing steps chains many passes through the text, which acts as working memory.</figcaption>
</figure>

A toy makes the depth argument concrete. The task is pointer chasing: given a table that maps each position to another, start somewhere and follow the pointers $n$ times. Each hop needs the result of the one before. The "model" can perform at most `depth` hops in a single pass.

```python
def hops_in_one_pass(table, start, hops):
    pos = start
    for _ in range(hops):
        pos = table[pos]
    return pos


def answer_directly(table, start, n_hops, depth):
    """One pass. The model can only chain `depth` lookups, however many are needed."""
    return hops_in_one_pass(table, start, min(n_hops, depth))


def answer_with_scratchpad(table, start, n_hops, depth):
    """Write an intermediate position after every pass and continue from it.

    Returns (answer, scratchpad). Passes used: ceil(n_hops / depth)."""
    scratchpad, pos, remaining = [], start, n_hops
    while remaining > 0:
        step = min(depth, remaining)
        pos = hops_in_one_pass(table, pos, step)
        scratchpad.append(pos)                # an emitted token: visible to every later pass
        remaining -= step
    return pos, scratchpad


def test_scratchpad_extends_serial_depth():
    rng = np.random.default_rng(2)
    table = rng.permutation(50)
    truth = hops_in_one_pass(table, 0, 23)

    assert answer_directly(table, 0, n_hops=3, depth=4) == hops_in_one_pass(table, 0, 3)   # shallow: fine
    assert answer_directly(table, 0, n_hops=23, depth=4) != truth                          # too deep for one pass

    answer, scratchpad = answer_with_scratchpad(table, 0, n_hops=23, depth=4)
    assert answer == truth
    assert len(scratchpad) == 6                                                            # ceil(23 / 4) passes
```

The toy is an illustration of the argument, not a model of a transformer. The rigorous versions come from circuit complexity. Feng et al. (2023) proved that bounded-depth transformers cannot directly output the answers to basic arithmetic and linear equation problems unless their size grows super-polynomially with the input length, while constant-size autoregressive transformers can solve the same problems by generating a step-by-step derivation. Merrill and Sabharwal (2023) characterized how the power grows with the number of intermediate steps: a logarithmic number of steps adds little, a linear number adds real power (enough to recognize all regular languages, under standard complexity conjectures), and a polynomial number of steps gives exactly the class of polynomial-time solvable problems. These are statements about what the architecture **can** represent, not guarantees that training finds it.

Two other effects ride along with depth. Writing the steps conditions the model on text that looks like careful worked solutions, which pulls its later tokens toward that distribution. And decomposition turns one hard prediction into several easy ones, each of which the model saw many times in training.

### When it does not help

- **Problems that fit in one pass.** Fact recall, simple classification and extraction need no serial depth. Sprague et al. (2024), in a meta-analysis of over 100 papers and their own experiments on 20 datasets, found that chain of thought gives large gains mainly on math and symbolic reasoning tasks and much smaller gains elsewhere.
- **Long chains compound errors.** If each step is right with probability $s$ and one bad step ruins the answer, an $n$-step chain succeeds with probability $s^n$. At $s = 0.99$ a 50-step chain already fails about four times in ten. Longer reasoning is only better if something catches mistakes, which is what the rest of this chapter builds.
- **Execution the model is bad at.** Sprague et al. also found that much of the benefit comes from carrying out symbolic computation, and that a model handing the computation to a real solver does better still. If the steps are arithmetic or code, a [tool call](../agents/tool-use-and-agent-loops) beats reasoning in prose.
- **Cost.** Reasoning tokens are generated one at a time. A 500-token chain before a one-word answer multiplies decode cost and latency by hundreds.

```python
def chain_success_probability(step_accuracy, n_steps):
    return step_accuracy ** n_steps


assert round(chain_success_probability(0.99, 50), 3) == 0.605
assert chain_success_probability(0.95, 50) < 0.08
```

### The faithfulness problem

It is tempting to read a chain of thought as the model's explanation of how it got its answer. That needs care. The chain is generated text, optimized like any other output. There are two separate questions:

1. Does the written reasoning **cause** the answer, or would the answer be the same without it?
2. Does it **mention** the things that actually influenced the answer?

Both have been tested. Turpin et al. (2023) added biasing features to prompts, for example reordering the few-shot examples so that the correct option was always "(A)". Models were pulled toward the biased answer, their accuracy fell, and their chains of thought systematically failed to mention the bias. When the bias pointed at a wrong answer, the reasoning often rationalized that answer. Lanham et al. (2023) intervened on the chain itself, for instance by inserting a mistake or paraphrasing it, and watched whether the final answer changed. Dependence on the chain varied a great deal by task, and on most tasks they studied, larger and more capable models relied on their stated reasoning **less**.

Models trained specifically to reason show the same gap. Chen et al. (2025) gave reasoning models hints toward an answer and measured how often a model that used the hint said so in its reasoning. For most models and settings the rate was often below 20 percent.

The practical reading: a chain of thought is useful evidence, since it shows steps you can check, and it genuinely is part of the computation when the task is too deep for one pass. It is not a guaranteed account of why the answer came out as it did. The alignment side of this is discussed in [Interpretability and alignment](./interpretability-and-alignment).

## Self-consistency

### Sample, then vote

A chain of thought decoded greedily gives one attempt. **Self-consistency** (Wang et al., 2022) replaces it with many: sample several chains at a nonzero [temperature](./inference#temperature), extract the final answer from each, and return the answer that occurs most often. The reasoning paths are discarded. Only the answers are counted.

The premise is an asymmetry. There are usually many valid routes to the right answer, and they all end at the same place. Mistakes are more varied: a slip in step 2 and a slip in step 5 usually land on different wrong answers. So correct chains pile up on one answer while incorrect ones scatter.

<figure>
<svg viewBox="0 0 360 210" width="360" role="img" aria-label="Self-consistency: one prompt is sampled five times. The five reasoning chains end in the answers 18, 18, 26, 18 and 14. A majority vote returns 18.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="8" y="88" width="64" height="30" rx="4"/>
    <rect x="112" y="10" width="110" height="24" rx="4"/><rect x="112" y="50" width="110" height="24" rx="4"/><rect x="112" y="90" width="110" height="24" rx="4"/><rect x="112" y="130" width="110" height="24" rx="4"/><rect x="112" y="170" width="110" height="24" rx="4"/>
    <rect x="236" y="10" width="36" height="24" rx="4"/><rect x="236" y="50" width="36" height="24" rx="4"/><rect x="236" y="90" width="36" height="24" rx="4" stroke-dasharray="4 4"/><rect x="236" y="130" width="36" height="24" rx="4"/><rect x="236" y="170" width="36" height="24" rx="4" stroke-dasharray="4 4"/>
    <rect x="300" y="88" width="52" height="30" rx="4" stroke-width="3"/>
    <path d="M72 103 L112 22 M72 103 L112 62 M72 103 L112 102 M72 103 L112 142 M72 103 L112 182"/>
    <path d="M222 22 H236 M222 62 H236 M222 102 H236 M222 142 H236 M222 182 H236"/>
    <path d="M272 22 L300 100 M272 62 L300 102 M272 142 L300 104 M272 102 L300 103 M272 182 L300 106" opacity="0.5"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="40" y="107">prompt</text>
    <text x="167" y="26">reasoning 1</text><text x="167" y="66">reasoning 2</text><text x="167" y="106">reasoning 3</text><text x="167" y="146">reasoning 4</text><text x="167" y="186">reasoning 5</text>
    <text x="254" y="26">18</text><text x="254" y="66">18</text><text x="254" y="106">26</text><text x="254" y="146">18</text><text x="254" y="186">14</text>
    <text x="326" y="107">18</text><text x="326" y="80">vote</text><text x="326" y="134">3 of 5</text>
  </g>
</svg>
<figcaption>Self-consistency. Five sampled chains disagree, but the correct answer is the only one reached by more than one path.</figcaption>
</figure>

### The arithmetic of voting

Start with the cleanest case: two possible answers, and each sample is independently correct with probability $p$. With an odd number $n$ of samples, the majority is right when more than half are:

$$
P(\text{majority correct}) = \sum_{k = (n+1)/2}^{n} \binom{n}{k}\, p^k (1-p)^{n-k}
$$

This is the setting of the **Condorcet jury theorem**, an eighteenth-century result about juries. If $p > 1/2$ the probability rises toward 1 as $n$ grows. If $p < 1/2$ it falls toward 0: a crowd that is individually worse than a coin flip is collectively much worse. Voting does not add knowledge. It amplifies whichever answer is already the most likely one.

With $p = 0.6$: one sample is right 60% of the time, five samples 68%, fifteen samples 79%, and 101 samples 98%. With $p = 0.4$ the same sequence goes 40%, 32%, 21%, 2%.

```python
def majority_correct(p, n):
    """Exact probability that a strict majority of n independent votes is correct (n odd)."""
    return sum(comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n // 2 + 1, n + 1))


def test_condorcet_binary_voting():
    assert np.isclose(majority_correct(0.6, 1), 0.6)
    assert np.isclose(majority_correct(0.6, 3), 0.648)           # 3 p^2 (1-p) + p^3
    assert round(majority_correct(0.6, 5), 3) == 0.683
    assert round(majority_correct(0.6, 15), 3) == 0.787
    assert majority_correct(0.6, 101) > 0.97

    assert round(majority_correct(0.4, 15), 3) == 0.213          # below one half, voting hurts
    assert majority_correct(0.4, 101) < 0.03
    assert all(np.isclose(majority_correct(0.5, n), 0.5) for n in (1, 5, 41))

    # Brute force check against every possible outcome of 5 votes.
    brute = 0.0
    for outcome in range(2 ** 5):
        votes = [(outcome >> i) & 1 for i in range(5)]
        if sum(votes) >= 3:
            brute += np.prod([0.6 if v else 0.4 for v in votes])
    assert np.isclose(brute, majority_correct(0.6, 5))
```

### The real threshold is plurality

Open-ended questions have many possible answers, and then the threshold is not one half. The vote returns the **plurality** answer, so what matters is whether the correct answer is more likely than **each** wrong answer individually. A model that is right only 40% of the time still wins the vote if its errors are spread thinly, and loses it if its errors agree.

```python
def plurality_accuracy(answer_probs, n, trials, rng):
    """Monte Carlo accuracy of plurality voting. answer_probs[0] is the correct answer's probability;
    the rest are distinct wrong answers. Ties are broken at random."""
    counts = rng.multinomial(n, answer_probs, size=trials)
    tie_break = rng.random(counts.shape)
    return float(np.mean(np.argmax(counts + tie_break, axis=1) == 0))


def test_plurality_threshold_and_correlated_errors():
    rng = np.random.default_rng(3)

    # Right 40% of the time, wrong answers scattered over four alternatives (15% each).
    scattered = [0.40, 0.15, 0.15, 0.15, 0.15]
    assert plurality_accuracy(scattered, 1, 20_000, rng) < 0.42
    assert plurality_accuracy(scattered, 15, 20_000, rng) > 0.74
    assert plurality_accuracy(scattered, 41, 20_000, rng) > 0.94

    # Same 40%, but half of all samples make the SAME mistake. Voting locks the mistake in.
    shared_mistake = [0.40, 0.50, 0.10]
    assert plurality_accuracy(shared_mistake, 15, 20_000, rng) < 0.37
    assert plurality_accuracy(shared_mistake, 41, 20_000, rng) < 0.28

    # A realistic benchmark mixes both kinds of question. 70% are "easy" (correct answer is the mode),
    # 30% are "hard" (a popular wrong answer is the mode).
    def mixed(n):
        easy = plurality_accuracy([0.8, 0.1, 0.1], n, 20_000, rng)
        hard = plurality_accuracy([0.3, 0.5, 0.2], n, 20_000, rng)
        return 0.7 * easy + 0.3 * hard

    assert mixed(1) < 0.67 and 0.73 < mixed(5) < 0.77
    assert mixed(41) < mixed(5)              # more votes, LOWER accuracy
    assert 0.70 < mixed(201) < 0.72          # the limit is the share of questions whose mode is correct
```

The last block is the most important one. On an individual question, voting pushes accuracy toward 1 if the correct answer is the model's most likely answer and toward 0 if it is not. Averaged over a benchmark, accuracy converges to **the fraction of questions on which the model's modal answer is correct**, and no number of samples moves it further. Because easy questions saturate quickly while hard ones keep getting worse, the average can rise and then fall. Chen et al. (2024) observed and analyzed exactly this non-monotonic behavior in voting systems built from repeated model calls.

### When voting fails

- **Correlated errors.** Independence is the assumption carrying the whole argument, and samples from one model with one prompt are not independent. They share the same misreading of an ambiguous question, the same missing fact, the same tempting shortcut. Sampling again draws from the same biased distribution.
- **A popular wrong answer.** Trick questions and common misconceptions are, by construction, cases where the mode is wrong.
- **Answers that cannot be counted.** Voting needs answers that can be compared for equality. A number or a multiple-choice letter works. Essays, programs and plans do not, unless you add a step that clusters equivalent outputs, and that step has its own error rate.
- **Low-temperature sampling.** With too little randomness the samples are near copies and the vote carries no information.

A side benefit: the vote share is a usable **confidence signal**. An answer that wins 39 of 40 samples deserves more trust than one that wins 12 of 40, and the split can be used to decide when to escalate to a stronger method.

## Best-of-n with a verifier

### Selection instead of counting

Voting uses no information about the answers except how often each occurs. If you have any way to **judge** a candidate, you can do better: generate $n$ candidates and keep the one the judge likes best. The judge may be

- an exact check: unit tests for code, a proof checker for a formal proof, substituting a solution back into an equation;
- a trained model that scores candidates, called a **verifier**, **reranker** or **reward model**;
- the same or another language model asked to grade, as in [LLM-as-judge](./evaluation-and-rag#llm-as-judge).

Cobbe et al. (2021), who introduced the GSM8K dataset of grade-school math problems, trained a verifier to predict whether a generated solution was correct, sampled many solutions at test time and returned the verifier's top choice, which did better than fine-tuning the generator alone.

Two quantities separate. **Coverage** is the probability that at least one of the $n$ candidates is correct: $1 - (1-p)^n$ for independent samples. It is the ceiling for any selection method, and it is what [pass@k](./evaluation-and-rag) measures. **Selection accuracy** is how often the judge picks a correct candidate when one exists. Brown et al. (2024) measured coverage over several orders of magnitude of sample counts and found that it keeps growing, often close to log-linearly in the number of samples. In domains with automatic verifiers such as code and formal proofs, the extra coverage became solved problems. Without one, majority voting and reward models stopped improving after a few hundred samples. Generating a correct answer somewhere in the pile was the easy part. Finding it was the bottleneck.

### How verifier accuracy bounds the gain

Model the verifier as a binary classifier. It accepts a correct candidate with probability $a$ (its true positive rate) and wrongly accepts an incorrect one with probability $b$ (its false positive rate). Draw candidates one at a time and return the first one accepted. If all $n$ are rejected, return one of them at random.

A single candidate is accepted with probability $q = pa + (1-p)b$. Given that it was accepted, it is correct with probability

$$
\text{precision} = \frac{p\,a}{p\,a + (1-p)\,b}
$$

and that fraction does not depend on $n$. So

$$
\text{accuracy}(n) = \big(1 - (1-q)^n\big)\cdot\frac{pa}{q} \;+\; (1-q)^n \cdot \frac{p(1-a)}{1-q}
$$

As $n \to \infty$ the second term vanishes and accuracy converges to the verifier's precision, not to 1. More samples buy certainty that **something** gets accepted. They do nothing about the chance that the accepted thing is a false positive. Stroebl et al. (2024) make this point about resampling in general: with an imperfect verifier there is a ceiling that no amount of compute passes.

Worked numbers with a generator at $p = 0.3$:

| Verifier | $n = 1$ | $n = 4$ | $n = 16$ | Limit |
|---|---|---|---|---|
| Perfect ($a = 1$, $b = 0$) | 0.30 | 0.76 | 0.997 | 1.00 |
| Good ($a = 0.9$, $b = 0.1$) | 0.30 | 0.65 | 0.79 | 0.79 |
| Weak ($a = 0.8$, $b = 0.3$) | 0.30 | 0.50 | 0.53 | 0.53 |
| Coin flip ($a = b = 0.5$) | 0.30 | 0.30 | 0.30 | 0.30 |

```python
def best_of_n_accuracy(p, tpr, fpr, n):
    """Return the first candidate the verifier accepts; if none is accepted, a random candidate."""
    q = p * tpr + (1 - p) * fpr                           # P(a candidate is accepted)
    none_accepted = (1 - q) ** n
    precision = p * tpr / q if q > 0 else 0.0
    correct_given_rejected = p * (1 - tpr) / (1 - q) if q < 1 else 0.0
    return (1 - none_accepted) * precision + none_accepted * correct_given_rejected


def simulate_best_of_n(p, tpr, fpr, n, trials, rng):
    correct = rng.random((trials, n)) < p
    accepted = np.where(correct, rng.random((trials, n)) < tpr, rng.random((trials, n)) < fpr)
    first_accepted = np.argmax(accepted, axis=1)
    fallback = rng.integers(0, n, size=trials)
    pick = np.where(accepted.any(axis=1), first_accepted, fallback)
    return float(correct[np.arange(trials), pick].mean())


def test_verifier_quality_bounds_best_of_n():
    rng = np.random.default_rng(4)
    p = 0.3

    # The closed form matches simulation.
    for tpr, fpr in [(1.0, 0.0), (0.9, 0.1), (0.8, 0.3)]:
        assert abs(best_of_n_accuracy(p, tpr, fpr, 8) - simulate_best_of_n(p, tpr, fpr, 8, 40_000, rng)) < 0.01

    # A perfect verifier turns coverage into accuracy.
    for n in (1, 4, 16):
        assert np.isclose(best_of_n_accuracy(p, 1.0, 0.0, n), 1 - (1 - p) ** n)

    # An imperfect one saturates at its precision.
    assert round(best_of_n_accuracy(p, 0.9, 0.1, 4), 2) == 0.65
    assert np.isclose(best_of_n_accuracy(p, 0.9, 0.1, 500), 0.27 / 0.34)          # 0.794
    assert np.isclose(best_of_n_accuracy(p, 0.8, 0.3, 500), 0.24 / 0.45)          # 0.533

    # A verifier no better than chance adds nothing at any n.
    assert all(np.isclose(best_of_n_accuracy(p, 0.5, 0.5, n), p) for n in (1, 10, 100))

    # False positives matter far more than false negatives: missing 40% of good answers
    # with no false alarms still reaches 1.0 in the limit.
    assert best_of_n_accuracy(p, 0.6, 0.0, 200) > 0.999
```

The last assertion is the design lesson. A verifier that sometimes rejects good answers only costs extra samples. A verifier that sometimes accepts bad ones caps your accuracy. When you can choose, build verifiers that are strict.

Many verifiers output a score, not a yes or no, and you take the highest-scoring candidate. The same logic holds, with a twist: as $n$ grows you are taking the maximum over more and more incorrect candidates, so you increasingly select for whatever makes a wrong answer **look** right to the scorer.

```python
def rerank_accuracy(p, separation, n, trials, rng):
    """Score = separation * correct + standard normal noise. Return the top-scored candidate."""
    correct = rng.random((trials, n)) < p
    scores = separation * correct + rng.normal(size=(trials, n))
    pick = np.argmax(scores, axis=1)
    return float(correct[np.arange(trials), pick].mean())


def test_reranker_separation_controls_the_gain():
    rng = np.random.default_rng(5)
    coverage_16 = 1 - 0.7 ** 16                                        # 0.997

    assert abs(rerank_accuracy(0.3, 0.0, 16, 20_000, rng) - 0.3) < 0.02    # uninformative scores: no gain
    weak = rerank_accuracy(0.3, 1.0, 16, 20_000, rng)
    strong = rerank_accuracy(0.3, 4.0, 16, 20_000, rng)
    assert 0.65 < weak < 0.75
    assert strong > 0.98 and strong <= coverage_16 + 0.01              # a sharp scorer approaches coverage
```

### The generator-verifier gap

All of this pays off only when **checking is easier than solving**. That asymmetry is familiar from complexity theory: verifying a proposed solution to a Sudoku takes one scan of the grid, while finding it takes search. For language models the gap is large in some domains and nearly absent in others.

| Domain | Verifier | Gap |
|---|---|---|
| Code with a test suite | Run the tests | Large, as long as the tests cover the behavior |
| Formal mathematics | A proof checker accepts or rejects | Very large: the checker is sound |
| Equations, constraint puzzles | Substitute the answer back | Large |
| Math word problems with no answer key | A learned verifier or a second model | Moderate. The verifier makes the same kinds of mistakes |
| Essays, advice, summaries | A model judge | Small. Judging quality is about as hard as producing it |

Even "exact" verifiers are only exact about what they check. A test suite with poor coverage accepts wrong programs, which is a false positive rate in the sense above, and Stroebl et al. found this to be a real limit on code benchmarks. When the verifier is another language model, its errors tend to be correlated with the generator's: an argument that fooled the model once while writing it is likely to fool it again while grading it.

## Outcome and process reward models

A trained verifier can judge two different things: whole solutions, or individual steps.

### Outcome reward models

An **outcome reward model (ORM)** takes a problem and a complete solution and predicts whether the final answer is correct. Training data is cheap. Sample many solutions per problem from the generator, compare each final answer with the known answer, and label the whole solution 1 or 0. No human reads any reasoning. The verifier of Cobbe et al. is of this kind.

The weaknesses come from the label:

- It is one bit for a long solution, so the model must work out for itself which part of a wrong solution was wrong.
- It is noisy in a specific way. A solution can reach the right final answer through flawed reasoning, and it gets labeled correct. The ORM is being trained to approve of some bad reasoning.
- It can only score a finished solution, so it cannot steer generation part-way through.

### Process reward models

A **process reward model (PRM)** scores each step. Given the problem and the solution so far, it predicts whether the latest step is correct. Step scores are then combined into a score for the solution. Lightman et al. (2023) trained one on human labels: annotators marked each step of model-written math solutions as positive, negative or neutral, stopping at the first incorrect step, and the resulting dataset of about 800,000 step labels was released as PRM800K. They scored a solution by the product of its steps' correctness probabilities (the probability that every step is right) and found that, for selecting among many sampled solutions to competition math problems, the process-supervised model was considerably better than an outcome-supervised one.

<figure>
<svg viewBox="0 0 360 160" width="360" role="img" aria-label="An outcome reward model gets one label for a whole four-step solution. A process reward model gets a label for each step up to the first error: step one correct, step two correct, step three wrong.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="26" width="75" height="26" rx="4"/><rect x="95" y="26" width="75" height="26" rx="4"/><rect x="180" y="26" width="75" height="26" rx="4"/><rect x="265" y="26" width="85" height="26" rx="4"/>
    <rect x="10" y="106" width="75" height="26" rx="4"/><rect x="95" y="106" width="75" height="26" rx="4"/><rect x="180" y="106" width="75" height="26" rx="4" stroke-width="3"/><rect x="265" y="106" width="85" height="26" rx="4" stroke-dasharray="4 4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="180" y="16">ORM: one label for the whole solution</text>
    <text x="47" y="43">step 1</text><text x="132" y="43">step 2</text><text x="217" y="43">step 3</text><text x="307" y="43">answer</text>
    <text x="307" y="68">label 0</text>
    <text x="180" y="96">PRM: one label per step</text>
    <text x="47" y="123">step 1</text><text x="132" y="123">step 2</text><text x="217" y="123">step 3</text><text x="307" y="123">answer</text>
    <text x="47" y="148">label 1</text><text x="132" y="148">label 1</text><text x="217" y="148">label 0</text><text x="307" y="148">unlabeled</text>
  </g>
</svg>
<figcaption>The same wrong solution as training data. The outcome label says only that something failed. The process labels say where.</figcaption>
</figure>

**Where step labels come from.** Human step labels are expensive and need skilled annotators. The common alternative is to estimate them with rollouts. Wang et al. (2023), in Math-Shepherd, take a partial solution ending at a given step, have a model complete it several times, and check the final answers. If at least one completion reaches the correct answer the step is labeled good (their "hard" estimate), or the label is the fraction of completions that succeed (the "soft" estimate). This is a Monte Carlo estimate of a value function in the sense of [TD and Q-learning](../reinforcement-learning/td-and-q-learning): the label is not "is this step logically valid" but "how likely is success from here". Snell et al. (2024) trained their PRM the same way and reported that the human-labeled data transferred poorly to a different generator model, which is a reminder that a reward model is fitted to the distribution of solutions it was trained on.

**What supervision buys.** Uesato et al. (2022) compared the two kinds of supervision on GSM8K and found a split result. Outcome-based supervision was enough to match process-based supervision on final-answer error, with less labeling. But to get solutions whose **reasoning** was correct, and not only the last line, process-based feedback or a reward model imitating it was needed.

### PRM-guided beam search

Because a PRM scores partial solutions, it can do more than rerank finished ones. It can guide generation. The procedure is [beam search](./inference#beam-search) with two changes: the unit is a reasoning step instead of a token, and the score comes from the PRM instead of the generator's own probability.

1. From the problem, sample $N$ candidate first steps.
2. Score each partial solution with the PRM.
3. Keep the top $B$ and discard the rest.
4. From each survivor, sample $M$ candidate next steps, giving $B \times M$ partial solutions. Go to step 2.
5. Stop when solutions are complete or a step limit is reached. Return the best-scored complete solution.

<figure>
<svg viewBox="0 0 360 215" width="360" role="img" aria-label="PRM-guided beam search. Four candidate first steps get scores 0.9, 0.2, 0.7 and 0.4. The two best are kept and each is expanded into two second steps, scored 0.8, 0.3, 0.1 and 0.6. Again the two best are kept.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="140" y="8" width="80" height="24" rx="4"/>
    <path d="M180 32 L45 68 M180 32 L135 68 M180 32 L225 68 M180 32 L315 68"/>
    <rect x="15" y="68" width="60" height="24" rx="4" stroke-width="3"/><rect x="105" y="68" width="60" height="24" rx="4" stroke-dasharray="4 4" opacity="0.5"/><rect x="195" y="68" width="60" height="24" rx="4" stroke-width="3"/><rect x="285" y="68" width="60" height="24" rx="4" stroke-dasharray="4 4" opacity="0.5"/>
    <path d="M45 92 L45 148 M45 92 L135 148 M225 92 L225 148 M225 92 L315 148"/>
    <rect x="15" y="148" width="60" height="24" rx="4" stroke-width="3"/><rect x="105" y="148" width="60" height="24" rx="4" stroke-dasharray="4 4" opacity="0.5"/><rect x="195" y="148" width="60" height="24" rx="4" stroke-dasharray="4 4" opacity="0.5"/><rect x="285" y="148" width="60" height="24" rx="4" stroke-width="3"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="180" y="25">problem</text>
    <text x="45" y="85">0.9</text><text x="135" y="85">0.2</text><text x="225" y="85">0.7</text><text x="315" y="85">0.4</text>
    <text x="45" y="165">0.8</text><text x="135" y="165">0.3</text><text x="225" y="165">0.1</text><text x="315" y="165">0.6</text>
    <text x="180" y="60">step 1</text><text x="180" y="138">step 2</text>
    <text x="180" y="200">PRM scores each partial solution; keep the top 2</text>
  </g>
</svg>
<figcaption>Two rounds of PRM-guided beam search with a beam of 2 and 2 expansions per survivor. Thick boxes survive, dashed boxes are pruned.</figcaption>
</figure>

Why should this beat sampling the same number of complete solutions? Because of the $s^n$ problem. In a long solution, most sampled chains die at some early step and the rest of their tokens are wasted. Beam search prunes dead prefixes as soon as the PRM notices them and spends the budget on continuations of live ones.

The simulation below uses the simplest model of that. A solution needs $T$ steps, each proposed step is sound with probability $s$, and one unsound step makes the solution wrong. The PRM's score for a partial solution is 1 if it is still sound and 0 if not, plus Gaussian noise of standard deviation `sigma`. Both methods generate the same number of steps in total.

```python
def best_of_n_chains(s, T, n, sigma, trials, rng):
    """Sample n complete T-step solutions, score each once at the end, return the top-scored."""
    sound = (rng.random((trials, n, T)) < s).all(axis=2)
    scores = sound + sigma * rng.normal(size=(trials, n))
    pick = np.argmax(scores, axis=1)
    return float(sound[np.arange(trials), pick].mean())


def prm_beam_search(s, T, beam, expand, sigma, trials, rng):
    """Keep `beam` partial solutions; each round expand each into `expand` candidates and re-select."""
    rows = np.arange(trials)[:, None]
    sound = np.ones((trials, beam), dtype=bool)
    for _ in range(T):
        candidates = np.repeat(sound, expand, axis=1) & (rng.random((trials, beam * expand)) < s)
        scores = candidates + sigma * rng.normal(size=candidates.shape)
        keep = np.argsort(-scores, axis=1)[:, :beam]
        sound, kept_scores = candidates[rows, keep], scores[rows, keep]
    pick = np.argmax(kept_scores, axis=1)
    return float(sound[np.arange(trials), pick].mean())


def test_prm_beam_search_versus_best_of_n():
    rng = np.random.default_rng(6)
    s, T = 0.8, 10                           # a single sampled chain succeeds with 0.8^10 = 0.107
    # Equal budgets: 16 chains x 10 steps = 160 steps; beam 4 x expand 4 x 10 rounds = 160 steps.

    # A reasonably accurate PRM (noise = 1 score unit).
    flat = best_of_n_chains(s, T, 16, 1.0, 4000, rng)
    beam = prm_beam_search(s, T, 4, 4, 1.0, 4000, rng)
    assert 0.25 < flat < 0.45
    assert beam > 0.9                        # pruning early stops errors from compounding

    # A useless PRM (scores are pure noise): search has nothing to follow and the gain disappears.
    flat_blind = best_of_n_chains(s, T, 16, 50.0, 4000, rng)
    beam_blind = prm_beam_search(s, T, 4, 4, 50.0, 4000, rng)
    assert abs(flat_blind - s ** T) < 0.03 and abs(beam_blind - s ** T) < 0.03

    # Short, easy problems: both methods already succeed and search adds little.
    assert best_of_n_chains(0.95, 3, 16, 1.0, 4000, rng) > 0.97
    assert prm_beam_search(0.95, 3, 4, 4, 1.0, 4000, rng) > 0.97
```

Per round, beam search does $O(BM)$ generator calls and $O(BM)$ PRM calls, so $O(BMT)$ of each over $T$ steps, and it holds $O(B)$ partial solutions in memory.

### Costs and failure modes

The simulation flatters the PRM in one way that matters: its errors are independent noise. A real PRM has **systematic** errors, patterns of bad reasoning that it reliably scores highly. Search is an optimizer pointed at the PRM's score, and optimizers find such patterns. Snell et al. saw this directly. On the easiest problems, PRM-guided beam search got **worse** as the budget grew while plain best-of-n did not, and a deeper lookahead variant produced solutions padded with repetitive low-information steps or cut suspiciously short, both of which the PRM happened to score well. It is the same phenomenon as [reward hacking](./interpretability-and-alignment#specification-gaming-and-reward-hacking) in training, happening at inference.

Other costs to weigh:

- **Verifier compute.** Every candidate step needs a PRM forward pass over the whole prefix. A PRM as large as the generator roughly doubles the cost per step.
- **Latency.** Best-of-n parallelizes fully. Beam search is sequential across rounds: round $t+1$ cannot start until round $t$ is scored.
- **Collapsed diversity.** After a few rounds all survivors may descend from one early step. If that step was a subtle mistake the PRM missed, the whole beam is wrong together.
- **Step boundaries.** The method needs solutions that split cleanly into steps. Free-form reasoning does not always oblige.
- **Biased scoring rules.** A product of step probabilities penalizes long solutions, and a minimum over steps ignores everything but the worst one. The choice changes which solutions win.

## Searching over thoughts

Beam search is one member of a family. Once a solution is seen as a sequence of steps with a scoring function, reasoning becomes search in a tree: nodes are partial solutions, edges are candidate next steps, and any tree search algorithm applies.

**Tree of Thoughts** (Yao et al., 2023) framed it this way for prompting alone, with no trained verifier. The model proposes several candidate "thoughts" at each node, the model itself is prompted to evaluate how promising each one is, and breadth-first or depth-first search explores the tree with lookahead and backtracking. They demonstrated it on tasks that need planning or trial and error, including the Game of 24, a creative writing task and small crosswords.

With a learned value estimate, the natural algorithm is **Monte Carlo tree search**, which decides where to spend the next simulation by balancing nodes that look good against nodes that have been tried little. That balance is the explore-exploit trade-off of [Multi-armed bandits](../reinforcement-learning/bandits), and the algorithm itself, including its use over language model outputs, is covered in [Model-based RL and search](../reinforcement-learning/model-based-and-search).

Three things decide whether search over thoughts is worth it:

- **The evaluator.** Search is only as good as the scores it follows. A self-evaluating model shares its generator's blind spots.
- **Branching and depth.** Text has an enormous branching factor. Search helps when a few sampled candidates per node usually contain a good one and when wrong turns are detectable early.
- **Cost.** A tree with branching $b$ and depth $d$ has up to $b^d$ leaves. Every practical method is a way of visiting only a small part of it.

## Reasoning models

Everything so far wraps a fixed model in an outer procedure. **Reasoning models** move the procedure inside: they are trained so that, on their own, they produce a long chain of thought before the final answer, including the checking and backtracking that the outer loops were supplying.

### How they are trained

Three ingredients appear in the published accounts.

**Supervised training on long reasoning traces.** Fine-tune on examples whose targets contain extended reasoning followed by an answer. This teaches the format and gives the model a starting policy that reasons at length. It is ordinary [supervised fine-tuning](./fine-tuning#supervised-fine-tuning), with the usual limit that the model can only imitate the reasoning in the data.

**Reinforcement learning on verifiable rewards.** Sample full responses, check the final answer automatically (a known numeric answer, a test suite), and reinforce the responses that were right. The reward looks only at the outcome, so the model is free to discover whatever style of reasoning raises its success rate. The mechanics, the GRPO algorithm usually used and the failure modes are in [RL for language models](../reinforcement-learning/rl-for-llms#verifiable-rewards-for-reasoning). DeepSeek-R1 (Guo et al., 2025) is the most detailed public description: its R1-Zero variant used this kind of RL alone from a base model, and the full R1 pipeline alternated a small supervised "cold start" on long chain-of-thought examples, large-scale RL, a round of supervised training on filtered samples from the RL model, and a final RL stage. OpenAI's announcement of its o1 models likewise describes training with reinforcement learning to use a chain of thought, and reports that performance improved both with more training compute and with more time spent thinking at test time.

There is a direct link to the earlier sections. RL on verifiable rewards is best-of-n with a perfect verifier, moved from inference into training: sample several attempts, see which pass the check, and shift the policy toward them so that next time the first sample is more likely to be a good one. Training amortizes the search.

**Distillation of reasoning traces.** A strong reasoning model can generate training data for a weaker one. Have the teacher solve many problems, keep its full outputs (reasoning and answer), and fine-tune a smaller student on them with plain supervised learning. The DeepSeek-R1 paper did this with roughly 800,000 samples and several small open models as students, and reported that a student distilled from R1 clearly outperformed the same-size model trained directly with RL. The intuition: RL has to discover good reasoning by trial and error from a sparse reward, which needs a capable starting model, while distillation hands the student demonstrations of the finished skill. The student's ceiling is the teacher, though, and it inherits the teacher's habits, good and bad.

### Thinking budgets

A reasoning model decides how long to think by deciding when to stop generating reasoning tokens. Providers expose control over this, either as an explicit token budget for the reasoning phase or as a coarse effort level. In Anthropic's API, for example, the token-budget form is documented as a target, not a strict cap: the model may stop well short of it, and reasoning tokens are billed as output tokens. Its newer models replace the budget with an effort level and let the model decide whether and how much to think on each request. The properties worth knowing are the same everywhere:

- **Diminishing returns.** Accuracy as a function of thinking tokens rises quickly and then flattens, and where it flattens depends on the task. Easy questions gain nothing from a large budget.
- **Latency before the first visible token.** The answer does not begin streaming until the thinking ends.
- **You pay for tokens you may not see.** Some providers return a summary of the reasoning instead of the raw text.
- **A budget is not a search.** Thinking longer is one long sample. It can still commit to a wrong approach early, and its errors are still correlated with themselves. Sampling several independent attempts and selecting among them remains a separate, complementary lever.

## Compute-optimal test-time scaling

### The question

You have a fixed inference budget per question. You could spend it on one call to a large model, on many samples from a small model with a vote or a verifier, on a search guided by a PRM, or on a longer thinking budget. Which is best?

The sections above already contain the answer in pieces:

- If the model is almost always right in one sample, extra compute has nothing to fix.
- If the correct answer is the model's mode but not by much, voting helps and is nearly free to set up.
- If correct answers are present but rare among the samples, only a verifier can find them, and its precision caps the result.
- If solutions are long and errors are detectable step by step, PRM-guided search uses the budget better than flat sampling.
- If the model essentially never produces a correct answer, no amount of selection helps, because there is nothing to select. Coverage is zero. Only a better model (or better tools, or better context) moves the needle.

So the best strategy depends on two things: **how hard the question is for this model** and **how good the available verifier is**. Snell et al. (2024) tested this systematically on competition math problems. They binned questions by the base model's own success rate and found that the best method changed across bins: on easy questions best-of-n was enough and beam search could hurt, on medium questions beam search won, and on the hardest questions nothing made much progress. Allocating compute per question according to its difficulty, which they call a **compute-optimal** strategy, was reported to be more than four times as efficient as a best-of-n baseline.

### A small cost model

The code below turns that into a decision procedure. A small model costs 1 unit per sample and a large one `large_cost` units. Verification costs `verify_cost` per candidate. For a given budget it enumerates every affordable configuration of four strategies and returns the one with the highest expected accuracy, using the formulas already derived.

```python
def affordable_strategies(budget, p_small, p_large, tpr, fpr, large_cost=10.0, verify_cost=0.2):
    """Yield (name, n, cost, expected accuracy) for every configuration that fits the budget."""
    for n in range(1, int(budget) + 1, 2):                         # odd n for a clean majority
        if n <= budget:
            yield ("small, vote", n, float(n), majority_correct(p_small, n))
    n = 1
    while n * (1 + verify_cost) <= budget:
        yield ("small, verify", n, n * (1 + verify_cost), best_of_n_accuracy(p_small, tpr, fpr, n))
        n += 1
    if large_cost <= budget:
        yield ("large, single", 1, large_cost, p_large)
    n = 2
    while n * (large_cost + verify_cost) <= budget:
        yield ("large, verify", n, n * (large_cost + verify_cost), best_of_n_accuracy(p_large, tpr, fpr, n))
        n += 1


def best_strategy(budget, p_small, p_large, tpr, fpr):
    """Highest expected accuracy within budget. Ties go to the cheaper option."""
    options = list(affordable_strategies(budget, p_small, p_large, tpr, fpr))
    name, n, cost, acc = max(options, key=lambda o: (round(o[3], 6), -o[2]))
    return name, n, round(acc, 3)


def test_compute_optimal_strategy_depends_on_difficulty_and_verifier():
    good = dict(tpr=0.95, fpr=0.02)          # for example, a decent test suite
    weak = dict(tpr=0.70, fpr=0.30)          # for example, a small model grading itself

    # Easy question, tiny budget: one small sample is all you can buy, and it is nearly enough.
    assert best_strategy(1, 0.90, 0.97, **good) == ("small, vote", 1, 0.9)

    # Medium question, budget of 12 units, good verifier: many cheap samples beat one large call.
    name, n, acc = best_strategy(12, 0.40, 0.75, **good)
    assert name == "small, verify" and n == 10 and acc > 0.95

    # Same question, weak verifier: selection is capped near 0.61, so buy the bigger model.
    assert best_of_n_accuracy(0.40, 0.70, 0.30, 500) < 0.61
    assert best_strategy(12, 0.40, 0.75, **weak) == ("large, single", 1, 0.75)

    # Hard question (the small model is right 2% of the time): even a good verifier cannot
    # rescue it at this budget. The large model wins.
    assert best_strategy(12, 0.02, 0.35, **good) == ("large, single", 1, 0.35)

    # Hard question, big budget: now the best plan is the large model AND verification.
    name, n, acc = best_strategy(100, 0.02, 0.35, **good)
    assert name == "large, verify" and acc > 0.9

    # With no usable verifier and p below one half, voting never beats a single sample.
    assert best_strategy(9, 0.40, 0.75, tpr=0.5, fpr=0.5)[2] == 0.4
```

The numbers are invented, and the model ignores correlation between samples, so treat the outputs as a map of the regimes and not as predictions. What transfers is the procedure: estimate per-sample success rates and verifier quality on a held-out set of your own questions, cost each strategy in tokens, and choose per difficulty band. Since you do not know a new question's difficulty in advance, practical systems estimate it, for instance from the agreement among a few cheap samples, and escalate only when agreement is low.

### Trading training compute for inference compute

The same trade exists one level up. Capability can be bought at training time (a bigger model, more RL) or at inference time (more samples, more search), and to a degree one substitutes for the other. Which is cheaper depends on how many questions you will answer, because training is paid once and inference is paid per query.

$$
\text{total compute} = C_{\text{train}} + Q \cdot C_{\text{query}}
$$

A small model with heavy search has a low $C_{\text{train}}$ and a high $C_{\text{query}}$. A large model answering directly has the opposite. The break-even number of queries is the extra training cost divided by the per-query saving.

```python
def total_compute(train_cost, cost_per_query, n_queries):
    return train_cost + cost_per_query * n_queries


def break_even_queries(train_small, query_small, train_large, query_large):
    """Number of queries above which the large model's higher training cost has paid for itself."""
    return (train_large - train_small) / (query_small - query_large)


def test_training_versus_inference_compute():
    # Small model + search: cheap to train, 16 units per query.
    # Large model, single pass: 9 million units more to train, 10 units per query.
    q_star = break_even_queries(1e6, 16.0, 1e7, 10.0)
    assert q_star == 1.5e6
    assert total_compute(1e6, 16.0, 1e5) < total_compute(1e7, 10.0, 1e5)      # few queries: search wins
    assert total_compute(1e6, 16.0, 1e7) > total_compute(1e7, 10.0, 1e7)      # many queries: train more
```

Snell et al. ran this comparison with matched compute and reached a conditional conclusion. When inference volume is small relative to pretraining, and the questions are easy or of medium difficulty for the small model, spending on test-time compute was more effective than scaling the model, in some settings beating a model about 14 times larger. When inference volume is large, or the questions are hard for the small model, extra pretraining was the better use. Test-time compute and training compute are exchangeable only where the small model already has a foothold on the problem.

## Practical guidance and costs

**Start with the cheapest thing that could work.** A clearer prompt and two or three well-chosen examples cost nothing per query. Add reasoning only for tasks with real multi-step structure. Add sampling and verification only when a single reasoned answer is measurably not good enough.

**Know what each technique costs.**

| Technique | Extra tokens | Extra latency | Needs |
|---|---|---|---|
| Few-shot examples | Input tokens on every call (cacheable) | Small | Good examples |
| Chain of thought, thinking budget | Output tokens, the expensive kind | Sequential: grows with length | Nothing |
| Self-consistency, $n$ samples | About $n$ times the output | Little if run in parallel | Answers comparable for equality |
| Best-of-n with a verifier | About $n$ times the output, plus verification | Little if run in parallel | A verifier with low false positives |
| PRM beam search, tree search | Many times the output, plus scoring | Sequential across rounds | A step-level scorer |

Two serving facts from [Inference](./inference#prefill-and-decode) matter here. Output tokens are produced one at a time and input tokens are processed in parallel, so reasoning is paid for in the slow phase. And $n$ samples of the same prompt share one prefix, so the prompt's prefill can be computed once and reused, which makes parallel sampling cheaper than $n$ separate requests.

**Variance is part of the product.** Sampling makes outputs differ from run to run. Voting and verification reduce that variance, which is often as valuable as the gain in average accuracy. If a user asks the same question twice and gets two different answers, your system has a consistency problem that a benchmark average hides.

**Order the prompt for the cache and for attention.** Put stable content (instructions, examples, tool definitions) first and the variable input last. That keeps the cacheable prefix identical across requests, and it puts the actual question nearest the point where generation starts.

**Evaluate prompt changes as you would any other change.** A prompt is code, and it needs tests. The method is in [Evals](../software-engineering/evals), with the statistics in its section on [comparing two versions](../software-engineering/evals#comparing-two-versions). The points specific to prompting:

- **Do not trust a handful of examples.** On 200 questions at 70% accuracy the standard error is about 3 points, so a 2-point "improvement" is indistinguishable from noise.
- **Compare paired.** Run both prompts on the same questions and look at the questions where they disagree. This removes question difficulty from the comparison.
- **Account for sampling noise.** Run several seeds, or run at a fixed setting and report the spread (see [randomness in the system itself](../software-engineering/evals#randomness-in-the-system-itself)).
- **Hold out a test set.** If you tweak the prompt while watching one set of questions, you are fitting the prompt to that set. Tune on a development set and confirm on questions you have not looked at.
- **Vary the things that should not matter.** Shuffle example order, rephrase the instruction, swap the examples. A prompt whose score collapses under these is fragile, whatever its best run says.
- **Re-run when the model changes.** A prompt is tuned to one model's quirks. Orders, phrasings and examples that helped one model do not reliably carry to the next.
- **Measure cost alongside accuracy.** Report tokens and latency per question. A technique that gains two points for ten times the tokens should lose to a larger model.

## Common traps

- **Treating the prompt as a command channel.** It is conditioning. System prompts, roles and delimiters shift probabilities. They do not enforce anything, which is why untrusted text in the context can still steer the model.
- **Reading few-shot examples as a training set.** The model is sensitive to their order, their label balance and the last one it saw. Balance and shuffle them, and consider calibration.
- **Claiming that in-context learning "is" gradient descent.** Constructions show that a transformer can implement it, and small synthetic-task models appear to. Whether a large model does so on your prompt is open.
- **Assuming chain of thought always helps.** It helps where serial depth is needed. On recall and simple classification it mostly adds cost.
- **Trusting the reasoning as an explanation.** A chain of thought can omit the real cause of an answer and can rationalize a conclusion reached for other reasons.
- **Expecting voting to fix systematic errors.** Voting amplifies the most likely answer. If that answer is wrong, more samples make the system more confidently wrong.
- **Reporting coverage as accuracy.** "At least one of 100 samples was correct" is only an achievement if you can tell which one.
- **Ignoring false positives in a verifier.** Precision, not recall, sets the ceiling of best-of-n. Weak tests and lenient judges cap accuracy no matter the sample count.
- **Searching hard against a learned scorer.** The harder you optimize a PRM's score, the more you find its blind spots. More search budget can lower real accuracy.
- **Comparing methods at unequal compute.** A method that uses 40 samples should be compared with other ways of spending 40 samples' worth of tokens, including a bigger model.
- **Tuning a prompt on the test set.** Each tweak made after looking at the scores leaks information. The final number is optimistic.

## Explain it simply

Think of the model as a very well-read student sitting an exam, and of yourself as the person writing the exam paper. You cannot teach the student anything new during the exam. All you control is the wording of the paper and the rules of the room.

Writing a good prompt is writing a clear question: say what you want, show a couple of worked examples, and say what form the answer should take. The student already knows a great deal, and the examples mostly tell them **which** of the things they know you are asking about. Oddly, the student is swayed by silly things, such as which example came last, so you shuffle your examples and check that the answer does not change.

Chain of thought is allowing scratch paper. The student can only hold so many steps in their head at once. With paper they can write down a partial result, look at it, and carry on from there, so long problems become possible. But what they write on the scratch paper is not always the true story of how they chose the answer.

Self-consistency is having the student solve the problem five times on separate sheets and taking the answer that comes up most. Right answers tend to agree and slips tend to differ, so this works, unless the student has a misconception, in which case all five sheets repeat it.

A verifier is a marker who checks each sheet. If checking is easier than solving, as it is when you can simply run the program or plug the number back in, you can hand in the sheet the marker approves. The marker's own mistakes set the limit: a marker who sometimes passes wrong work will sometimes pass it however many sheets you give them. A process reward model is a marker who reads over the student's shoulder and says "stop, that line is wrong" early, so effort goes into the attempts that are still on track.

Finally, the budget question. You can hire a brilliant student for one attempt or an average student for twenty attempts plus a marker. For moderately hard questions with a reliable marker, the second is often the better deal. For questions the average student simply cannot do, twenty attempts are twenty failures, and you need the brilliant one.

## Practice questions

1. In what sense is a prompt "conditioning", and how does that explain why vague prompts give generic answers?
2. Name the three few-shot biases identified by Zhao et al. and describe how contextual calibration corrects for them.
3. Give the two main explanations for in-context learning. For each, say what has actually been demonstrated and what remains a hypothesis.
4. Show that one step of gradient descent from zero weights on in-context linear regression examples gives a prediction that a linear attention layer could compute.
5. Why can a fixed-depth transformer solve some problems with a chain of thought that it cannot solve by answering directly?
6. What does it mean for a chain of thought to be unfaithful, and what kind of experiment reveals it?
7. Each sample is independently correct with probability 0.7 on a two-answer question. What is the accuracy of a majority vote over three samples? What happens as the number of samples grows, and what if the probability were 0.45?
8. A model gives the correct answer 35% of the time and spreads its wrong answers evenly over 13 other values. Will self-consistency help? What if 45% of its samples gave one particular wrong answer?
9. A generator is correct 20% of the time. A verifier accepts correct answers 90% of the time and incorrect answers 5% of the time. What accuracy does best-of-n approach as n grows, and which of the two verifier error rates matters more?
10. What is each of an ORM and a PRM trained on? Give one advantage and one cost of the PRM.
11. Why can PRM-guided beam search do better than best-of-n at the same budget, and why can it do worse?
12. Under a fixed inference budget, when is a larger model the right choice over more samples from a smaller one? How does query volume change the trade between training and inference compute?

::: details Answers
1. The weights are fixed, and the model computes a distribution over continuations given the context. The prompt is that context, so it selects which continuation is likely. A vague prompt is consistent with many kinds of document, and the model's output reflects the average of them, which reads as generic. Specific instructions, examples and formats narrow the set of consistent continuations.
2. Majority label bias (favoring labels frequent among the examples), recency bias (favoring labels near the end of the prompt) and common token bias (favoring label words frequent in pretraining). Contextual calibration feeds the same prompt with a content-free input such as "N/A", records the label probabilities that come out, and rescales real predictions so that the content-free input would be uniform, in the simplest form by dividing each class probability by its content-free value and renormalizing.
3. Task identification: the prompt's examples reveal a latent task the model already learned, and the model does implicit Bayesian inference over tasks. This is proved for a stylized mixture-of-HMMs data distribution, and supported by the finding that random labels in demonstrations often hurt little. Learning in the forward pass: the network implements a learning algorithm on the examples. It is proved by construction that transformers can implement gradient descent and ridge regression, and small transformers trained on synthetic regression match such estimators. That large models on natural-language prompts run these algorithms is not shown. Induction heads are causally implicated in small attention-only models and only correlationally in large ones.
4. With squared error and $w_0 = 0$, the gradient is $-\frac{1}{n}\sum_i y_i x_i$, so one step gives $w_1 = \frac{\eta}{n}\sum_i y_i x_i$ and the prediction $w_1^\top x_q = \frac{\eta}{n}\sum_i y_i (x_i^\top x_q)$. That is a sum over examples of a value ($y_i$) weighted by a query-key dot product ($x_i^\top x_q$), which is what an attention layer without softmax computes.
5. One forward pass has a fixed number of layers and therefore a bounded number of sequential computation steps. Problems whose steps depend on each other in a long chain can exceed that bound. Each generated token is fed back as input, so a value computed at the end of one pass is available at the start of the next. Writing $m$ intermediate tokens chains $m$ passes, with the text as working memory.
6. The stated reasoning does not reflect what actually determined the answer. Experiments either add a hidden influence to the prompt (such as making the correct option always "(A)" in the examples, or inserting a hint) and check whether the reasoning mentions it when the answer follows it, or edit the reasoning (insert an error, paraphrase) and check whether the final answer changes.
7. $3p^2(1-p) + p^3 = 3(0.49)(0.3) + 0.343 = 0.784$. Since $p > 1/2$, accuracy tends to 1 as the number of samples grows. At $p = 0.45$, below one half, the majority is more often wrong than a single sample and accuracy tends to 0.
8. Yes in the first case: each wrong answer has probability $0.65 / 13 = 0.05$, far below 0.35, so the correct answer is the plurality and voting drives accuracy up. No in the second: a wrong answer at 0.45 beats the correct one at 0.35, so more samples make the wrong answer win more reliably.
9. It approaches the verifier's precision: $\frac{0.2 \times 0.9}{0.2 \times 0.9 + 0.8 \times 0.05} = \frac{0.18}{0.22} \approx 0.82$. The false positive rate matters more. With no false positives the limit is 1 whatever the true positive rate, since rejecting good answers only costs more samples.
10. An ORM is trained on complete solutions labeled by whether the final answer is correct, which is cheap and automatic. A PRM is trained on a correctness label for each step, from human annotators or from rollouts that estimate whether the step can still lead to a correct answer. Advantage of the PRM: it localizes errors and can score partial solutions, so it can guide search and tends to be the better selector. Cost: step labels are expensive or noisy, and it must be run on every candidate step.
11. In a long solution most sampled chains contain an error somewhere, so best-of-n wastes most of its tokens finishing doomed chains. Beam search prunes them early and reinvests in live prefixes. It does worse when the PRM has systematic errors: the search optimizes the PRM's score and finds flawed steps the PRM likes, it loses diversity so the whole beam can share one early mistake, and on easy problems this over-optimization can reduce accuracy below plain sampling.
12. When the small model's per-sample success rate is so low that coverage stays small at the affordable number of samples, or when no verifier with low false positives exists and the correct answer is not the small model's mode. More samples only help if a correct answer is likely to be among them and can be identified. For the training trade: training cost is paid once and inference cost per query, so with few queries a small model with heavy test-time compute is cheaper overall, and beyond the break-even volume (extra training cost divided by per-query saving) the larger model is.
:::

## Further reading

- Zhao, Wallace, Feng, Klein and Singh, [Calibrate Before Use: Improving Few-Shot Performance of Language Models](https://arxiv.org/abs/2102.09690) (2021). The three label biases and contextual calibration.
- Lu, Bartolo, Moore, Riedel and Stenetorp, [Fantastically Ordered Prompts and Where to Find Them](https://arxiv.org/abs/2104.08786) (2021). Sensitivity to the order of few-shot examples.
- Min et al., [Rethinking the Role of Demonstrations: What Makes In-Context Learning Work?](https://arxiv.org/abs/2202.12837) (EMNLP 2022). Random labels in demonstrations.
- Xie, Raghunathan, Liang and Ma, [An Explanation of In-context Learning as Implicit Bayesian Inference](https://arxiv.org/abs/2111.02080) (2021).
- Garg, Tsipras, Liang and Valiant, [What Can Transformers Learn In-Context? A Case Study of Simple Function Classes](https://arxiv.org/abs/2208.01066) (2022).
- von Oswald et al., [Transformers Learn In-Context by Gradient Descent](https://arxiv.org/abs/2212.07677) (2022), and Akyürek et al., [What Learning Algorithm Is In-Context Learning? Investigations with Linear Models](https://arxiv.org/abs/2211.15661) (2022).
- Olsson et al., [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895) (2022).
- Nye et al., [Show Your Work: Scratchpads for Intermediate Computation with Language Models](https://arxiv.org/abs/2112.00114) (2021); Wei et al., [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903) (2022); Kojima et al., [Large Language Models are Zero-Shot Reasoners](https://arxiv.org/abs/2205.11916) (NeurIPS 2022).
- Feng et al., [Towards Revealing the Mystery behind Chain of Thought: A Theoretical Perspective](https://arxiv.org/abs/2305.15408) (2023), and Merrill and Sabharwal, [The Expressive Power of Transformers with Chain of Thought](https://arxiv.org/abs/2310.07923) (2023). The depth argument made rigorous.
- Sprague et al., [To CoT or not to CoT? Chain-of-thought helps mainly on math and symbolic reasoning](https://arxiv.org/abs/2409.12183) (2024).
- Turpin, Michael, Perez and Bowman, [Language Models Don't Always Say What They Think](https://arxiv.org/abs/2305.04388) (2023); Lanham et al., [Measuring Faithfulness in Chain-of-Thought Reasoning](https://arxiv.org/abs/2307.13702) (2023); Chen et al., [Reasoning Models Don't Always Say What They Think](https://arxiv.org/abs/2505.05410) (2025).
- Wang et al., [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171) (ICLR 2023), and Chen et al., [Are More LLM Calls All You Need? Towards Scaling Laws of Compound Inference Systems](https://arxiv.org/abs/2403.02419) (2024).
- Cobbe et al., [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168) (2021). GSM8K and verifier reranking.
- Brown et al., [Large Language Monkeys: Scaling Inference Compute with Repeated Sampling](https://arxiv.org/abs/2407.21787) (2024), and Stroebl, Kapoor and Narayanan, [The Limits of Inference Scaling Through Resampling](https://arxiv.org/abs/2411.17501) (2024). Coverage, and the ceiling set by imperfect verifiers.
- Uesato et al., [Solving Math Word Problems with Process- and Outcome-Based Feedback](https://arxiv.org/abs/2211.14275) (2022); Lightman et al., [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) (2023); Wang et al., [Math-Shepherd: Verify and Reinforce LLMs Step-by-step without Human Annotations](https://arxiv.org/abs/2312.08935) (2023).
- Yao et al., [Tree of Thoughts: Deliberate Problem Solving with Large Language Models](https://arxiv.org/abs/2305.10601) (NeurIPS 2023).
- Snell, Lee, Xu and Kumar, [Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters](https://arxiv.org/abs/2408.03314) (2024). The compute-optimal scaling argument.
- DeepSeek-AI (Guo et al.), [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948) (2025). RL for reasoning and distillation of reasoning traces.
- OpenAI, [Learning to Reason with LLMs](https://openai.com/index/learning-to-reason-with-llms/) (2024), and Anthropic, [Extended thinking](https://platform.claude.com/docs/en/build-with-claude/extended-thinking) (API documentation). How reasoning models and thinking budgets are exposed in practice.
