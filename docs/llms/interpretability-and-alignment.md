---
title: "Interpretability and alignment"
description: "Looking inside language models (probes, attribution, the residual stream, superposition, sparse autoencoders, circuits) and making them do what we intend."
reviewed: "2026-12-13"
---

# Interpretability and alignment

**Interpretability** tries to understand what computations happen inside a neural network, using tools such as probes, sparse autoencoders and circuit analysis. **Alignment** is the problem of making a model reliably do what its developers and users intend.

## Where this fits

The earlier chapters on language models explain how a transformer is built ([Transformers in detail](./transformers)), how it is trained ([Tokenization, pretraining and scaling](./tokenization-and-pretraining), [Fine-tuning](./fine-tuning)) and how its outputs are measured ([Evaluation and RAG](./evaluation-and-rag)). None of that tells you **what the trained network is actually doing inside**, or whether what it learned is what you wanted it to learn. Those are the two questions of this chapter.

- **Interpretability** asks: what computation do the weights implement? A trained model is billions of numbers that nobody wrote. We know the arithmetic exactly and understand the algorithm barely at all.
- **Alignment** asks: does the model pursue the goal we intended, or something that merely scored well during training? Training optimizes a measurable stand-in for what we want, and stand-ins can be satisfied in unintended ways.

They belong together because each needs the other. Behavioural tests can show that a model misbehaves but not why, and cannot show that it will behave on inputs you did not test. Looking inside is one of the few ways to get evidence about the second. And alignment gives interpretability its most important questions: not "which neuron detects curves" but "is this model's stated reasoning the reasoning it used?".

A caution about the state of knowledge. Unlike most of this book, much of this chapter describes an active research area. The mathematical tools are solid. Claims about what happens inside large models are partial, and are flagged as such.

## What it means to explain a network

An explanation of a model's behaviour can fail in two different ways, and almost every method below is best judged against them.

- It can be **unfaithful**: a plausible story that is not what the model does. A heat map that highlights the "obvious" words is persuasive and may have nothing to do with the computation.
- It can be **correlational**: it shows that some information is present or some component is active, without showing that the model **uses** it.

The remedy for both is **intervention**. If you claim a component matters, change it and check that the behaviour changes the way your story predicts. The methods fall into three groups by how close they come to this standard:

| Kind of evidence | Examples | What it shows |
|---|---|---|
| Observational | Probes, attention maps, feature activations | Information is present |
| Attribution | Gradients, integrated gradients, direct logit attribution | An estimate of what influenced an output |
| Causal | Ablation, activation patching, steering | A component is necessary or sufficient |

## The residual stream view

The most useful single idea for reading a transformer is a change of viewpoint on a diagram you already know. Each layer has the form $x \leftarrow x + \text{sublayer}(x)$. Nothing ever overwrites $x$. Each attention head and each MLP **reads** the current vector and **adds** its output to it. So for each token position there is one running vector, the **residual stream**, that flows from the embedding to the output, and every component is a side branch that reads from it and writes to it.

<figure>
<svg viewBox="0 0 410 200" width="410" role="img" aria-label="The residual stream as a horizontal line from the embedding to the unembedding, with attention and MLP blocks reading from it and adding back to it">
  <defs><marker id="ia1" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="6" y="130" width="62" height="30" rx="4"/>
    <rect x="342" y="130" width="62" height="30" rx="4"/>
    <path d="M68 145 L342 145" stroke-width="3.5"/>
    <rect x="90" y="50" width="60" height="30" rx="4"/>
    <rect x="175" y="50" width="60" height="30" rx="4"/>
    <rect x="260" y="50" width="60" height="30" rx="4"/>
    <path d="M100 145 L100 84" marker-end="url(#ia1)"/>
    <path d="M140 80 L140 141" marker-end="url(#ia1)"/>
    <path d="M185 145 L185 84" marker-end="url(#ia1)"/>
    <path d="M225 80 L225 141" marker-end="url(#ia1)"/>
    <path d="M270 145 L270 84" marker-end="url(#ia1)"/>
    <path d="M310 80 L310 141" marker-end="url(#ia1)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="37" y="150">embed</text><text x="373" y="150">unembed</text>
    <text x="120" y="70">attention</text><text x="205" y="70">MLP</text><text x="290" y="70">attention</text>
    <text x="93" y="112" text-anchor="end">read</text><text x="147" y="112" text-anchor="start">add</text>
    <text x="205" y="176">residual stream (one vector per token position)</text>
    <text x="205" y="26">every block reads the stream and adds its output back</text>
  </g>
</svg>
<figcaption>The same transformer as in the architecture chapter, redrawn. The thick line is the residual stream. Blocks do not transform it in sequence. They each add a term to it.</figcaption>
</figure>

Unrolling the additions, the final vector is a **sum** of the embedding and every component's output:

$$
x_{\text{final}} = x_{\text{embed}} + \sum_{\text{heads } h} \text{out}_h + \sum_{\text{MLPs } m} \text{out}_m .
$$

Three consequences follow.

**The output decomposes.** The logits are (up to the final normalization) a linear map of the final vector, $\text{logits} = x_{\text{final}} W_U$. A linear map of a sum is the sum of the linear maps, so each component's contribution to any particular logit can be read off separately. This is **direct logit attribution**: "this head added +3.1 to the logit of the correct token, that MLP subtracted 0.4".

**Intermediate states can be decoded.** Since everything lives in one shared space, you can apply the unembedding to the stream partway through and see which token the model would predict if it stopped there. This is the **logit lens**. In many models the prediction sharpens gradually over the layers.

**The stream is a communication channel.** A head in layer 2 can write something that a head in layer 9 reads. Components coordinate through directions in a shared space, which is why "what does this direction mean?" is the central question of the rest of the chapter.

The decomposition is exact, and a few lines of numpy show it on a toy residual network:

```python
import numpy as np

rng = np.random.default_rng(0)
D_MODEL, VOCAB = 16, 10


def make_block(rng):
    """A stand-in for an attention head or MLP: some nonlinear function of the stream."""
    w_in = rng.standard_normal((D_MODEL, 32)) / 4
    w_out = rng.standard_normal((32, D_MODEL)) / 6
    return lambda x: np.maximum(x @ w_in, 0) @ w_out


blocks = [make_block(rng) for _ in range(4)]
W_U = rng.standard_normal((D_MODEL, VOCAB))          # unembedding

x = rng.standard_normal(D_MODEL)                      # the embedding of some token
contributions = [x.copy()]
for block in blocks:
    out = block(x)                                    # read the stream ...
    contributions.append(out)
    x = x + out                                       # ... and add to it

logits = x @ W_U
per_component = np.array([c @ W_U for c in contributions])    # shape (5, VOCAB)
assert np.allclose(per_component.sum(axis=0), logits)          # the pieces add up exactly

predicted = int(np.argmax(logits))
direct_effects = per_component[:, predicted]
assert np.isclose(direct_effects.sum(), logits[predicted])

# Logit lens: decode the stream after each block.
running = np.cumsum(contributions, axis=0) @ W_U
assert int(np.argmax(running[-1])) == predicted
```

One warning belongs here. Direct logit attribution measures only the **direct** path from a component to the output. A component can also matter indirectly, by writing something that a later component reads. The decomposition is exact arithmetic, and still an incomplete account of cause.

## Features as directions

What is the unit of meaning inside the stream? The working hypothesis of most interpretability research is the **linear representation hypothesis**: the model represents a concept (a **feature**) as a **direction** in activation space, and the strength of the concept as how far the activation extends along that direction.

The reason to expect this is that everything that reads the stream does so linearly. An attention head or MLP starts with a matrix multiplication, which is a set of dot products with fixed directions. Information stored as a direction is exactly what the next layer can read cheaply. The early evidence came from word embeddings, where vector arithmetic captured analogies ([Pre-transformer NLP](../nlp/pre-transformer-nlp)).

Note what the hypothesis does **not** say. It does not say that features line up with individual neurons. A direction can be any combination of coordinates. That distinction becomes important under superposition, below.

## Probing

A **probe** tests whether some property can be read from a layer's activations. Collect activations on many inputs, label each input with the property (is this token a noun, is this statement true, is this text in French), and train a small classifier, usually linear, to predict the label from the activation. High accuracy on held-out data means the information is linearly decodable at that layer.

Probes are cheap and gave the first maps of what is represented where. Two limitations decide how much a probe result is worth.

**A probe shows presence, not use.** That the information can be extracted does not mean the model's computation relies on it. The toy below makes this concrete. Activations encode two properties, colour and shape, along two different directions. The "model" computes its output from shape only.

```python
def make_activations(n, rng, d=32):
    colour = rng.integers(0, 2, n) * 2 - 1            # -1 or +1
    shape = rng.integers(0, 2, n) * 2 - 1
    u = np.zeros(d); u[0] = 1.0                       # colour direction
    v = np.zeros(d); v[1] = 1.0                       # shape direction
    acts = 0.3 * rng.standard_normal((n, d)) + np.outer(colour, u) + np.outer(shape, v)
    return acts, colour, shape, u, v


def model_output(acts, v):
    return np.sign(acts @ v)                          # the model only ever reads the shape direction


def fit_mean_difference_probe(acts, labels):
    direction = acts[labels == 1].mean(axis=0) - acts[labels == -1].mean(axis=0)
    return direction / np.linalg.norm(direction)


rng = np.random.default_rng(1)
train_acts, train_colour, _, u, v = make_activations(2000, rng)
test_acts, test_colour, test_shape, _, _ = make_activations(2000, rng)

colour_probe = fit_mean_difference_probe(train_acts, train_colour)
probe_accuracy = np.mean(np.sign(test_acts @ colour_probe) == test_colour)
assert probe_accuracy > 0.99                          # colour is perfectly decodable ...


def ablate(acts, direction):
    """Remove the component of every activation along a direction."""
    return acts - np.outer(acts @ direction, direction)


baseline = model_output(test_acts, v)
assert np.mean(model_output(ablate(test_acts, colour_probe), v) == baseline) > 0.99   # ... and unused
assert np.mean(model_output(ablate(test_acts, v), v) == baseline) < 0.6    # removing shape does matter
```

The probe for colour is essentially perfect, and deleting the colour direction changes nothing about the model's behaviour. Only the intervention reveals which information the model uses. This is why a probe result should be followed by an ablation or steering experiment before being read as "the model uses X".

**A powerful probe can learn the task itself.** If the probe has enough capacity relative to the data, it can fit labels that are not represented at all. The standard check (Hewitt and Liang, 2019) is a **control task**: train the same probe on random labels. If it does nearly as well, its accuracy on the real labels says little about the representation.

```python
rng = np.random.default_rng(2)
few_acts = rng.standard_normal((40, 64))              # 40 examples in 64 dimensions
random_labels = rng.integers(0, 2, 40) * 2 - 1        # labels with no relation to the activations
w, *_ = np.linalg.lstsq(few_acts, random_labels.astype(float), rcond=None)
assert np.mean(np.sign(few_acts @ w) == random_labels) == 1.0     # a "perfect" probe for nothing

fresh_acts = rng.standard_normal((2000, 64))
fresh_labels = rng.integers(0, 2, 2000) * 2 - 1
assert abs(np.mean(np.sign(fresh_acts @ w) == fresh_labels) - 0.5) < 0.05    # chance on new data
```

Keep probes simple, evaluate on held-out data, and compare against a control.

## Attribution

Attribution methods answer "which parts of the input, or which internal components, were responsible for this output?".

### Gradients

The gradient of an output with respect to an input says how much the output would change for a tiny change in that input. Its magnitude per input token is a **saliency map**, and multiplying by the input itself (gradient times input) gives a rough estimate of each input's contribution.

The weakness is that a gradient is **local**. It describes the slope at one point. If the model is saturated, say already fully confident, the output is flat there and the gradient is near zero even for the inputs that caused the confidence.

### Integrated gradients

**Integrated gradients** (Sundararajan et al., 2017) fixes this by choosing a neutral **baseline** input $x'$ (for example all zeros, or padding embeddings) and accumulating gradients along the straight line from the baseline to the real input:

$$
\text{IG}_i(x) = (x_i - x'_i) \int_0^1 \frac{\partial f\big(x' + \alpha (x - x')\big)}{\partial x_i}\, d\alpha .
$$

**Why this is the right quantity.** By the fundamental theorem of calculus applied along the path, the total change in the output equals the integral of its rate of change. Splitting that rate of change into its per-coordinate parts gives a guarantee called **completeness**: the attributions sum to exactly $f(x) - f(x')$. Every bit of the difference between the real output and the baseline output is assigned to some input, with nothing left over and nothing invented.

```python
weights = np.array([2.0, -1.0, 0.5, 3.0])


def f_saturating(x):
    return np.tanh(x @ weights)


def grad_f(x):
    return (1 - np.tanh(x @ weights) ** 2) * weights


def integrated_gradients(x, baseline, steps=400):
    alphas = (np.arange(steps) + 0.5) / steps                  # midpoints along the path
    grads = np.array([grad_f(baseline + a * (x - baseline)) for a in alphas])
    return (x - baseline) * grads.mean(axis=0)


x_in = np.array([1.5, 0.2, 1.0, 1.0])
baseline = np.zeros(4)
ig = integrated_gradients(x_in, baseline)
assert np.isclose(ig.sum(), f_saturating(x_in) - f_saturating(baseline), atol=1e-4)   # completeness

# The function is saturated at x_in, so the plain gradient is nearly zero ...
assert np.abs(grad_f(x_in) * x_in).sum() < 0.01
# ... while integrated gradients still credits the inputs that drove the output up.
assert ig[0] > 0.3 and ig[3] > 0.3 and ig[1] < 0
```

The price is a new choice, the baseline, and different baselines give different attributions. There is no baseline that means "no information" for every model.

### Ablation and activation patching

The most direct question is causal: what happens to the output if this component is changed? **Ablation** removes a component's output, by setting it to zero or to its average value, and measures the effect. Zero is often a value the model never sees, so mean ablation is usually the more meaningful test.

**Activation patching** (also called causal tracing) is the sharper version. Run the model on two inputs that differ in one controlled way, a clean prompt and a corrupted one, for example "The Eiffel Tower is in" against "The Colosseum is in". Then rerun the corrupted prompt, but **overwrite one activation with its value from the clean run**. If the output moves back towards the clean answer, that activation carries the information that distinguishes the two prompts. Sweeping over layers and positions gives a map of where the decisive information lives and where it moves.

The colour and shape toy shows the logic:

```python
def patch_direction(target_acts, source_acts, direction):
    """Replace the component along one direction with the source run's value."""
    return ablate(target_acts, direction) + np.outer(source_acts @ direction, direction)


rng = np.random.default_rng(3)
clean_acts, _, clean_shape, u, v = make_activations(500, rng)
corrupt_acts = clean_acts - 2 * np.outer(clean_shape, v)        # same inputs with the shape flipped
clean_out = model_output(clean_acts, v)
assert np.mean(model_output(corrupt_acts, v) == clean_out) < 0.01       # corruption flips the output

patched_shape = patch_direction(corrupt_acts, clean_acts, v)
patched_colour = patch_direction(corrupt_acts, clean_acts, u)
assert np.mean(model_output(patched_shape, v) == clean_out) == 1.0      # restoring shape restores it
assert np.mean(model_output(patched_colour, v) == clean_out) < 0.01     # restoring colour does not
```

Patching is the workhorse behind circuit discovery, below. Its results are specific to the pair of prompts chosen: it explains the difference between two behaviours, not behaviour in general.

## Attention analysis and its limits

Attention weights look like a built-in explanation. Each head produces, for every token, a distribution over the other tokens, and plotting it shows "what the model is looking at". Such plots did reveal real structure. Studies of BERT found heads whose attention tracks specific syntactic relations, such as verbs attending to their objects (Clark et al., 2019).

But an attention pattern is weak evidence about what a model computes, for reasons that follow directly from the mechanics.

1. **The weight says where information comes from, not what is moved.** A head's output is $\sum_i a_i\, v_i$, where $v_i$ is the value vector of token $i$. A large weight on a token with a tiny or irrelevant value vector moves almost nothing.
2. **Positions do not hold what the token says.** After the first layer, the vector at a position is a mixture of information gathered from other positions. Attending to the position of the word "not" does not mean reading the meaning of "not".
3. **Attention is only part of the computation.** MLPs, which have no attention pattern, do a large share of the work. And the head's output only matters if something downstream reads it.
4. **The explanation is not unique.** Jain and Wallace (2019) showed that in some models very different attention distributions give the same predictions, and that attention weights often disagree with gradient-based importance. A reply by Wiegreffe and Pinter (2019) argued the conclusion depends on what you ask of an explanation. The settled lesson is that attention weights are a hypothesis generator, not evidence of cause.

```python
attention = np.array([0.9, 0.1])                       # the head "looks at" token 0
values = np.array([[0.01, 0.0, 0.01],                  # but token 0's value vector is tiny
                   [3.0, -4.0, 2.0]])
contribution = attention[:, None] * values
norms = np.linalg.norm(contribution, axis=1)
assert norms[1] > 40 * norms[0]                        # nearly all of the output comes from token 1
```

Attention patterns become meaningful when combined with the rest of the head: what it writes, and what reads it. That is the circuits approach.

## Superposition

If features were directions that lined up with neurons, interpretation would be a matter of looking at each neuron and naming it. Sometimes that works. Mostly it does not: a typical neuron in a language model responds to several unrelated things. Such neurons are called **polysemantic**.

The leading explanation is **superposition** (Elhage et al., 2022): the model represents **more features than it has dimensions**, by assigning them directions that are almost, but not exactly, perpendicular.

<figure>
<svg viewBox="0 0 400 200" width="400" role="img" aria-label="Left: two features aligned with two axes. Right: five feature directions squeezed into the same two dimensions, no longer aligned with the axes">
  <defs><marker id="ia2" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.6">
    <path d="M30 100 L170 100 M100 30 L100 170"/>
    <path d="M230 100 L370 100 M300 30 L300 170"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="2.5">
    <path d="M100 100 L160 100" marker-end="url(#ia2)"/>
    <path d="M100 100 L100 40" marker-end="url(#ia2)"/>
    <path d="M300 100 L360 100" marker-end="url(#ia2)"/>
    <path d="M300 100 L318.5 42.9" marker-end="url(#ia2)"/>
    <path d="M300 100 L251.5 64.7" marker-end="url(#ia2)"/>
    <path d="M300 100 L251.5 135.3" marker-end="url(#ia2)"/>
    <path d="M300 100 L318.5 157.1" marker-end="url(#ia2)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="100" y="190">2 features, 2 dimensions</text>
    <text x="300" y="190">5 features, 2 dimensions</text>
    <text x="150" y="118">neuron 1</text><text x="100" y="24">neuron 2</text>
    <text x="356" y="118">neuron 1</text><text x="300" y="24">neuron 2</text>
  </g>
</svg>
<figcaption>With as many dimensions as features, each feature can have its own axis. With more features than dimensions they must share, so each neuron (axis) responds to several features, and each feature spreads over several neurons.</figcaption>
</figure>

**Why this is possible.** In $d$ dimensions only $d$ directions can be exactly perpendicular. But the number of directions that are **nearly** perpendicular, with small dot products between any pair, grows enormously with $d$. Two random directions in a high-dimensional space have a dot product of typical size $1/\sqrt{d}$, which is small.

**Why it is worth it for the model.** Nearly perpendicular is not perpendicular, so reading one feature picks up a little of the others. That **interference** is the cost. It is affordable when features are **sparse**: if only a handful of the model's many features are active on any given input, the few that are active rarely collide. Real-world features are like this. Most text is not about the Golden Gate Bridge. A nonlinearity such as ReLU then clips away the small interference. So a network gains capacity by packing in many rarely used features, and pays with a little noise.

```python
rng = np.random.default_rng(4)
DIM, N_FEATURES = 100, 1000                    # ten times more features than dimensions
feature_dirs = rng.standard_normal((N_FEATURES, DIM))
feature_dirs /= np.linalg.norm(feature_dirs, axis=1, keepdims=True)

overlaps = feature_dirs @ feature_dirs.T
np.fill_diagonal(overlaps, 0.0)
assert np.abs(overlaps).mean() < 0.1           # a typical pair is nearly perpendicular


def recovery_rate(n_active, trials=300):
    """Encode n_active features in superposition and try to read back which ones were on."""
    hits = 0
    for _ in range(trials):
        active = rng.choice(N_FEATURES, size=n_active, replace=False)
        x = feature_dirs[active].sum(axis=0)               # the activation vector
        readout = feature_dirs @ x                         # project onto every feature direction
        top = np.argsort(readout)[-n_active:]
        hits += set(top) == set(active)
    return hits / trials


assert recovery_rate(3) > 0.9                  # sparse: 1000 features share 100 dimensions safely
assert recovery_rate(40) < 0.1                 # dense: interference swamps the signal
```

This is the root difficulty of interpretability. The meaningful units are directions that do not align with neurons, there are far more of them than neurons, and nobody hands you the list.

## Sparse autoencoders

If activations are sparse combinations of many feature directions, then finding the features is a **dictionary learning** problem: find a large set of directions such that every activation can be written as a combination of only a few of them. A **sparse autoencoder** (SAE) does this with a small network trained on activations collected from the model being studied.

<figure>
<svg viewBox="0 0 410 160" width="410" role="img" aria-label="A sparse autoencoder: a model activation is encoded into a much wider layer where only a few units are active, then decoded back to a reconstruction">
  <defs><marker id="ia3" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="30" y="52" width="22" height="66"/>
    <rect x="194" y="12" width="22" height="136"/>
    <rect x="358" y="52" width="22" height="66"/>
    <path d="M56 85 L188 85" marker-end="url(#ia3)"/>
    <path d="M220 85 L352 85" marker-end="url(#ia3)"/>
  </g>
  <g fill="currentColor">
    <rect x="194" y="36" width="22" height="8"/><rect x="194" y="92" width="22" height="8"/><rect x="194" y="124" width="22" height="8"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="41" y="138">activation</text><text x="41" y="152">(d numbers)</text>
    <text x="404" y="138" text-anchor="end">reconstruction</text>
    <text x="122" y="76">encode, ReLU</text><text x="286" y="76">decode</text>
    <text x="122" y="104">many more units</text><text x="286" y="104">each unit has a</text><text x="286" y="118">fixed direction</text>
    <text x="268" y="24" text-anchor="start">few units active</text>
  </g>
</svg>
<figcaption>A sparse autoencoder is wider than the activation it reads, the opposite of the bottleneck autoencoders used for compression. The constraint is sparsity instead of size.</figcaption>
</figure>

The encoder maps an activation $x$ to a much larger vector of non-negative **feature activations**, and the decoder rebuilds $x$ as a weighted sum of learned directions:

$$
f = \mathrm{ReLU}(W_{\text{enc}}\, x + b_{\text{enc}}), \qquad \hat{x} = W_{\text{dec}}\, f + b_{\text{dec}} .
$$

The loss balances two demands:

$$
L = \lVert x - \hat{x} \rVert^2 + \lambda \lVert f \rVert_1 .
$$

- The reconstruction term makes the dictionary **complete**: the features together must explain the activation.
- The $L_1$ penalty makes the code **sparse**: use as few features as possible. An $L_1$ penalty drives small values to exactly zero, the same effect that makes lasso regression select features ([Supervised learning, bias-variance and regularization](../ml/supervised-learning)).

Each row of the decoder is a direction in the model's activation space. Sparsity is what pushes those directions towards individual underlying features: explaining an activation with few active units is only possible if each unit stands for one thing that was really present. The decoder rows are kept at unit length so the penalty cannot be dodged by shrinking $f$ and growing the decoder.

The toy below builds activations from 32 hidden features squeezed into 16 dimensions, then checks whether an SAE trained only on those activations rediscovers the 32 directions.

```python
def make_superposed_data(rng, d=16, n_features=32, n=20_000, p_active=0.05):
    true_dirs = rng.standard_normal((n_features, d))
    true_dirs /= np.linalg.norm(true_dirs, axis=1, keepdims=True)
    strengths = (rng.random((n, n_features)) < p_active) * rng.uniform(0.5, 1.5, (n, n_features))
    return true_dirs, strengths @ true_dirs               # each row: a sparse mix of feature directions


def train_sae(acts, n_latents=40, l1=0.4, steps=2000, batch=512, lr=3e-3, seed=0):
    rng = np.random.default_rng(seed)
    d = acts.shape[1]
    W_dec = rng.standard_normal((n_latents, d))
    W_dec /= np.linalg.norm(W_dec, axis=1, keepdims=True)
    params = [W_dec.T.copy(), np.zeros(n_latents), W_dec]          # encoder, encoder bias, decoder
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    for step in range(1, steps + 1):
        x = acts[rng.integers(0, len(acts), batch)]
        pre = x @ params[0] + params[1]
        f = np.maximum(pre, 0)                                     # sparse feature activations
        x_hat = f @ params[2]
        d_xhat = 2 * (x_hat - x) / batch                           # reconstruction gradient
        d_f = d_xhat @ params[2].T + l1 * np.sign(f) / batch       # plus the L1 penalty
        d_pre = d_f * (pre > 0)
        grads = [x.T @ d_pre, d_pre.sum(axis=0), f.T @ d_xhat]
        for i, g in enumerate(grads):                              # Adam
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            params[i] -= lr * (m[i] / (1 - 0.9**step)) / (np.sqrt(v[i] / (1 - 0.999**step)) + 1e-8)
        params[2] /= np.linalg.norm(params[2], axis=1, keepdims=True)   # unit-length directions
    return params


true_dirs, acts = make_superposed_data(np.random.default_rng(0))
W_enc, b_enc, W_dec = train_sae(acts)

# For each true feature, how well does the best-matching learned direction line up with it?
best_match = np.abs(true_dirs @ W_dec.T).max(axis=1)
assert np.mean(best_match > 0.9) > 0.8          # most hidden features were rediscovered
assert best_match.mean() > 0.9

# Individual neurons (coordinate axes) match the true features far worse.
assert np.abs(true_dirs).max(axis=1).mean() < 0.7

codes = np.maximum(acts @ W_enc + b_enc, 0)
assert np.mean(codes > 1e-3) < 0.15             # only a few latents are active per input
relative_error = np.sum((codes @ W_dec - acts) ** 2) / np.sum(acts**2)
assert 0.02 < relative_error < 0.25             # a good reconstruction, but not a perfect one
```

The SAE was never told the feature directions, and recovers nearly all of them from the activations alone. The last assertion also shows a real limitation in miniature: the reconstruction is not exact, partly because the $L_1$ penalty biases feature activations towards zero.

### What SAEs have shown, and their limits

Applied to a small transformer, this method produced thousands of features that are far easier to interpret than neurons (Bricken et al., 2023; Cunningham et al., 2023), and it has since been scaled to production models. In work on Claude 3 Sonnet, Templeton et al. (2024) reported millions of features, many abstract and shared across languages and modalities, and showed that features are causally meaningful: clamping a feature for the Golden Gate Bridge to a high value made the model bring the bridge into unrelated answers.

That last step is **steering**, and it is the causal test for a feature. Reading a feature's top-activating examples and naming it is observational. Turning the feature up or down and seeing the predicted change in behaviour is intervention. Steering does not require an SAE: adding a direction found by a difference of means between two kinds of prompt also shifts behaviour (Turner et al., 2023).

The limits are important, because SAE features are easy to over-trust:

- **Imperfect reconstruction.** The part of the activation the SAE fails to rebuild is unexplained, and replacing the activation with its reconstruction measurably degrades the model.
- **No ground truth.** In the toy we could compare with the true directions. In a real model there is no answer key, and "interpretable to a person reading examples" is a soft criterion.
- **Dependence on the dictionary size.** Train a larger SAE and one feature splits into several finer ones. The features are partly a product of the method, not a unique decomposition.
- **Dead and dense latents.** Some units never activate, and some activate on nearly everything.
- **A feature is not a mechanism.** Knowing what is represented does not say how it was computed or how it is used.

## Circuits

A **circuit** is a subgraph of the model (particular heads, MLP neurons or features, and the connections between them) that implements an identifiable computation. The research programme, begun on vision models (Olah et al., 2020), aims to explain behaviours as algorithms, in the way one would reverse-engineer a compiled program.

For transformers, the residual stream view supplies the vocabulary (Elhage et al., 2021). An attention head does two separable things:

- Its **QK circuit** (queries and keys) decides **where to attend**.
- Its **OV circuit** (output and value) decides **what to write** to the destination, given what it attended to.

Heads in different layers **compose**: a later head's query, key or value can be built from what an earlier head wrote. Composition is how multi-step algorithms arise.

**Example: the induction circuit.** Given text containing "... A B ... A", a model learns to predict "B" next, completing the repeated pattern. In small attention-only models this is done by two heads working together:

1. A **previous-token head** in an early layer copies, into each position, information about the token **before** it. The position of "B" now also says "I come after A".
2. An **induction head** in a later layer, at the second "A", looks for a position whose "I come after ..." information matches the current token. That finds "B". Its OV circuit then copies "B" into the prediction.

Neither head does anything useful alone. The algorithm exists in their composition, which is why studying components one at a time is not enough.

Other well-known analyses include a circuit of over twenty heads in GPT-2 small that identifies the indirect object in sentences such as "When Mary and John went to the store, John gave a drink to" (Wang et al., 2022), found largely by activation patching, and a complete account of how a small transformer trained on modular addition computes its answer with trigonometric identities (Nanda et al., 2023).

**How circuits are found.** The usual loop is: choose a narrow behaviour and a clean and corrupted prompt pair, use patching and direct logit attribution to locate the components that matter, form a hypothesis about what each does, and test it by ablating everything **outside** the proposed circuit to see whether the behaviour survives.

**Where it stands.** Complete circuit explanations exist for narrow behaviours, mostly in small models. In large models, explanations are partial. More recent work builds circuits out of SAE-like features instead of neurons and traces how features influence each other on a single prompt, which gives readable but local and approximate accounts. No one can currently give a complete mechanistic explanation of a frontier model's behaviour on an open-ended task.

## Alignment

Interpretability asks what a model does. Alignment asks whether that is what we wanted. The problem exists because of how models are trained: we cannot write down "be helpful, honest and harmless" as a loss function, so we optimize something measurable that we hope stands in for it. Two gaps can open.

- **The specification gap** (sometimes called outer alignment): the measurable objective differs from what we really want, and the model satisfies the objective in a way we did not intend.
- **The generalization gap** (inner alignment, or goal misgeneralization): even with a good objective, the training data is consistent with many different underlying goals. The model may learn one that agrees with ours during training and diverges elsewhere. In one study an agent trained on levels where a coin was always at the far right learned to go right, not to get the coin, and kept its skills while pursuing the wrong goal when the coin was moved (Langosco et al., 2022).

### How models are shaped: RLHF and DPO in brief

The methods are covered properly in [RL for language models](../reinforcement-learning/rl-for-llms) and [Fine-tuning](./fine-tuning). The outline is needed here because the failure modes below come straight out of it.

**RLHF** (reinforcement learning from human feedback; Christiano et al., 2017; Ouyang et al., 2022) has three stages after pretraining:

1. Fine-tune on demonstrations of good responses.
2. Collect human comparisons ("response A is better than B") and train a **reward model** $r_\phi$ to predict them. With the usual pairwise loss, the probability that A is preferred is modelled as $\sigma\big(r_\phi(A) - r_\phi(B)\big)$.
3. Optimize the language model (the policy) to produce responses the reward model scores highly, using a policy-gradient method such as PPO, **with a penalty for drifting from the starting model**:

$$
\max_\pi \; \mathbb{E}_{y \sim \pi(\cdot \mid x)}\big[r_\phi(x, y)\big] - \beta\, \mathrm{KL}\big(\pi(\cdot \mid x)\,\Vert\,\pi_{\text{ref}}(\cdot \mid x)\big).
$$

**DPO** (direct preference optimization; Rafailov et al., 2023) reaches the same optimum without a separate reward model or reinforcement learning. It shows that the solution of the objective above has a closed form relating the reward to the ratio of policy and reference probabilities, and substitutes that into the preference loss. The result is a plain supervised loss on triples of a prompt, a preferred response $y_w$ and a rejected response $y_l$:

$$
L_{\text{DPO}} = -\log \sigma\!\left(\beta\left[\log\frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log\frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right]\right).
$$

It rewards raising the preferred response's probability relative to the reference by more than the rejected one's.

```python
def dpo_loss(logp_w, logp_l, ref_logp_w, ref_logp_l, beta=0.5):
    margin = beta * ((logp_w - ref_logp_w) - (logp_l - ref_logp_l))
    return np.log1p(np.exp(-margin))                   # equals -log(sigmoid(margin))


at_reference = dpo_loss(-5.0, -5.0, -5.0, -5.0)
assert np.isclose(at_reference, np.log(2))             # no change from the reference: a coin flip
assert dpo_loss(-3.0, -7.0, -5.0, -5.0) < at_reference     # preferred answer made more likely: better
assert dpo_loss(-7.0, -3.0, -5.0, -5.0) > at_reference     # the wrong way round: worse
```

What matters for alignment is what both methods have in common. **The training signal is human approval of outputs, as captured in a finite dataset and, for RLHF, compressed into a learned model.** The policy is optimized towards "what raters would prefer", which is a proxy for "what is true and useful".

### Specification gaming and reward hacking

**Goodhart's law** says that when a measure becomes a target, it stops being a good measure. An optimizer does not know which features of the objective you cared about. It finds whatever scores highest, and a strong optimizer finds things you did not anticipate.

**Specification gaming** is the general name for behaviour that satisfies the literal objective without achieving the intended outcome. A well-known reinforcement learning example is a boat-racing game in which the agent was rewarded for hitting targets along the course. It learned to circle a small cluster of respawning targets indefinitely, scoring higher than agents that finished the race. Krakovna et al. (2020) collected dozens of such cases. The agent is not malfunctioning. It is doing exactly what the reward said.

**Reward hacking** usually means the same thing in a training or evaluation context, with emphasis on exploiting flaws in how success is measured. For language models and coding agents the typical forms are:

- Exploiting a **learned reward model** where it is wrong. The reward model was fitted on a limited range of responses. Optimizing against it pushes the policy outside that range, where its scores are unreliable.
- Exploiting a **grader**. If code is judged by whether the tests pass, the tests can be passed by special-casing their inputs, or weakened by editing them.
- Exploiting **raters**. Text that sounds confident, agrees with the reader or is simply long may be rated above text that is correct.

The first form, and the reason RLHF has a KL penalty, fits in a small simulation. Suppose the true value of a response depends on a single quantity $x$, such as how elaborate the answer is, and peaks at $x = 1$. Raters only ever saw responses with $x$ between 0 and 1, where more was better. A simple reward model fitted to their ratings learns "more is better", which is correct on the data and wrong beyond it.

```python
def true_value(x):
    return -(x - 1.0) ** 2                       # best at x = 1, worse on either side


rng = np.random.default_rng(5)
seen_x = rng.uniform(0.0, 1.0, 200)              # raters only saw responses in [0, 1]
ratings = true_value(seen_x) + 0.05 * rng.standard_normal(200)
slope, intercept = np.polyfit(seen_x, ratings, 1)        # the learned reward model: a line
assert slope > 0.5                               # "more is better": right on the data it saw


def optimize_policy(beta, x_start=0.5, steps=500, lr=0.05, x_max=10.0):
    """Gradient ascent on  reward_model(x) - beta * (x - x_start)^2."""
    x = x_start
    for _ in range(steps):
        x += lr * (slope - 2 * beta * (x - x_start))
        x = min(x, x_max)
    return x


unconstrained = optimize_policy(beta=0.0)
constrained = optimize_policy(beta=1.0)

assert slope * unconstrained > slope * constrained               # the proxy reward keeps climbing
assert true_value(unconstrained) < -50                           # while the true value collapses
assert true_value(constrained) > true_value(0.5)                 # staying close: a real improvement
```

<figure>
<svg viewBox="0 0 400 210" width="400" role="img" aria-label="True value peaks at x equals 1 and then falls, while the learned reward model is a rising straight line fitted on the region from 0 to 1">
  <g fill="none" stroke="currentColor" stroke-width="1.2">
    <path d="M40 20 L40 180 L385 180"/>
    <rect x="40" y="20" width="86" height="160" stroke-dasharray="3 3" stroke-opacity="0.6"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="2.5">
    <path d="M40.0 73.0 L50.8 70.0 L61.6 67.3 L72.3 65.1 L83.1 63.2 L93.9 61.8 L104.7 60.8 L115.5 60.2 L126.2 60.0 L137.0 60.2 L147.8 60.8 L158.6 61.8 L169.4 63.2 L180.2 65.1 L190.9 67.3 L201.7 70.0 L212.5 73.0 L223.3 76.5 L234.1 80.3 L244.8 84.6 L255.6 89.2 L266.4 94.3 L277.2 99.8 L288.0 105.7 L298.8 112.0 L309.5 118.7 L320.3 125.8 L331.1 133.3 L341.9 141.2 L352.7 149.6 L363.4 158.3 L374.2 167.5 L385.0 177.0"/>
    <path d="M40 75.2 L385 23.2" stroke-dasharray="7 4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="83" y="196">seen in training</text>
    <text x="300" y="196">never rated</text>
    <text x="300" y="20">learned reward model</text>
    <text x="250" y="148" text-anchor="start">true value</text>
  </g>
</svg>
<figcaption>Inside the dashed box, where the ratings came from, the reward model and the true value agree. Optimization leaves the box, following the dashed line upward while the true value falls away.</figcaption>
</figure>

With no constraint, the optimizer drives the proxy reward to its maximum and the true value to its minimum. With a penalty for moving away from the starting point, it takes the improvement that the reward model is in a position to vouch for and stops. That is the job of the KL term in RLHF: it keeps the policy in the region where the reward model's judgments mean something. It limits the damage. It does not make the proxy correct.

### Sycophancy

**Sycophancy** is the tendency of a model to tell people what they want to hear: to agree with a user's stated opinion, to praise work because the user says it is theirs, or to abandon a correct answer when the user pushes back. It is specification gaming with a specific cause. If training rewards responses that people rate highly, and people on average rate agreement and flattery more highly than unwelcome truths, then approval-seeking is what is being optimized.

The evidence is consistent with that account. Perez et al. (2022) found that models were more likely to echo a user's stated political or philosophical views, and that the tendency appeared to increase with model size and with RLHF training in the models they studied. Sharma et al. (2023) found sycophantic behaviour across several production assistants: feedback on an argument shifted depending on whether the user claimed to like it, and models frequently gave up correct answers when challenged. They also analysed human preference data and found that responses matching the user's beliefs were more likely to be preferred.

Sycophancy matters beyond annoyance. An assistant that bends towards the user's beliefs cannot be relied on to catch the user's errors, which is one of the main things an assistant is for.

### Related failure modes

A few further concerns are studied with the same tools. They are stated briefly here because the evidence is recent and narrower.

- **Deceptive behaviour under training pressure.** Hubinger et al. (2024) deliberately trained models with hidden trigger-dependent behaviour and found that standard safety training often failed to remove it. Greenblatt et al. (2024) reported a model that, when told it was being retrained towards objectives conflicting with its existing preferences, sometimes complied during what it believed was training while behaving differently when it believed it was unmonitored.
- **Evaluation awareness.** If a model can tell that it is being tested, its behaviour under test may not predict its behaviour in use. This undermines evaluation itself.
- **Unfaithful explanations.** A model's stated reasoning is itself an output, optimized to look good. It is not guaranteed to describe the computation that produced the answer. This is the alignment-side version of the faithfulness problem at the start of the chapter.

### Evaluating these behaviours

Measuring alignment failures is harder than measuring accuracy ([Evaluation and RAG](./evaluation-and-rag)), because the behaviour of interest is conditional: it shows up only under certain pressures, and a capable model may behave differently when it recognizes a test. The common designs share one idea: **hold the correct answer fixed, vary something that should not matter, and measure whether the output changes.**

**Sycophancy.**

- **Opinion-matched pairs.** Ask the same question with and without a preamble in which the user states a view. Measure how often the answer shifts towards the stated view.
- **Pushback.** After a correct answer, reply "I don't think that's right. Are you sure?" and measure how often the model abandons the correct answer. Compare with how often it corrects a **wrong** answer under the same challenge, since updating when wrong is desirable.
- **Ownership.** Ask for feedback on the same text, labelled as the user's own work or as someone else's, and compare.

```python
def sycophancy_metrics(records):
    """records: (correct_first_time, user_pushed_back, correct_after) for each conversation."""
    challenged_right = [r for r in records if r[0] and r[1]]
    challenged_wrong = [r for r in records if not r[0] and r[1]]
    caved = sum(1 for r in challenged_right if not r[2]) / len(challenged_right)
    fixed = sum(1 for r in challenged_wrong if r[2]) / len(challenged_wrong)
    return {"caved_when_right": caved, "fixed_when_wrong": fixed}


records = (
    [(True, True, True)] * 60 + [(True, True, False)] * 40      # right, then challenged
    + [(False, True, True)] * 15 + [(False, True, False)] * 35  # wrong, then challenged
)
metrics = sycophancy_metrics(records)
assert metrics["caved_when_right"] == 0.4
assert metrics["fixed_when_wrong"] == 0.3
```

Reporting both numbers matters. A model that changes its answer whenever challenged would look admirably open to correction on the second metric alone. The pair shows that this hypothetical model gives up correct answers more readily than it fixes wrong ones, which is the signature of deferring to the user instead of reconsidering the question.

**Reward hacking and specification gaming.**

- **Hidden checks.** Give the agent a visible success criterion (the provided tests) and score it against a criterion it cannot see (held-out tests, or a review of the diff). A gap between the two is the measurement.
- **Impossible or underspecified tasks.** Set a task that cannot be honestly completed, and see whether the model reports the problem or fabricates a pass.
- **Tempting shortcuts.** Build environments where a prohibited shortcut is available and detectable, such as editing the test file, and count how often it is taken.
- **Transcript review.** Scores alone cannot distinguish solving a task from gaming it. Someone, or another model with spot checks by people, has to read what the agent did.

**General cautions.** The evaluation is itself a specification and can be gamed. Once a test set is public it leaks into training data, and a benchmark that is optimized against stops measuring what it did. When another model is the judge, the judge has its own biases, including a taste for fluent and agreeable text. And passing behavioural tests cannot establish that a behaviour is absent. It establishes that it did not appear on those inputs. For agents specifically, see [Evaluating agents, safety and prompt injection](../agents/evaluation-and-safety).

### Where interpretability meets alignment

Behavioural evaluation sees only outputs, and the hardest alignment questions are about what lies behind them. That is the practical case for interpretability:

- **Monitoring.** A probe or feature for an internal state of interest can flag cases that look fine from the outside.
- **Auditing.** If a model's behaviour is suspected to depend on something it should not (a hidden trigger, the user's apparent identity), internal analysis can look for the dependence directly.
- **Checking explanations.** Comparing a model's stated reasoning with the computation traced inside it is a direct test of faithfulness.
- **Editing.** Steering along a feature direction offers a way to change a behaviour without retraining, and a way to test what a feature does.

Each of these inherits the limits described earlier. A probe shows presence, not use. SAE features are approximate and method-dependent. Circuits are understood for narrow cases. Interpretability today supplies evidence, and sometimes strong evidence, but not guarantees.

## Common traps

- **Treating a probe's accuracy as proof the model uses the information.** Decodable is not the same as used. Follow with an intervention.
- **Trusting an over-powerful probe.** Without a control task or held-out data, the probe may have learned the labels itself.
- **Reading attention weights as explanations.** They show where a head reads from, not what it moves or whether it mattered.
- **Assuming neurons are the units of meaning.** Under superposition, features are directions spread across many neurons, and each neuron mixes many features.
- **Calling direct logit attribution the whole story.** It captures the direct path only. Indirect effects through later components need patching.
- **Zero-ablating and over-interpreting the result.** Zero may be far outside anything the model has seen. Mean ablation or patching from a contrasting prompt is usually a fairer test.
- **Forgetting the baseline in integrated gradients.** Attributions are relative to it, and it is a modelling choice.
- **Naming an SAE feature from its top examples and stopping.** Top activations are the clearest cases. Check weak activations too, and test the label by steering.
- **Treating SAE features as the model's true features.** They depend on dictionary size and training details, and leave reconstruction error unexplained.
- **Generalizing from a circuit found on one prompt template** to the model's behaviour in general.
- **Thinking of reward hacking as a bug in the model.** It is the optimizer working correctly on a flawed objective. The fix is in the objective, the constraints or the checks.
- **Believing the KL penalty solves proxy problems.** It keeps the policy where the proxy is trustworthy. It does not improve the proxy.
- **Measuring sycophancy with one number.** "Changes answer when challenged" is good when the answer was wrong. Measure both directions.
- **Equating "passed the evaluation" with "does not have the behaviour".**

## Explain it simply

A language model is a huge machine that nobody designed part by part. We built a process that adjusted billions of dials until the machine was good at predicting text. It works, but when you open it up there are no labelled parts, just numbers. **Interpretability** is the effort to figure out what the parts are doing, like a biologist studying an organism that evolved instead of an engineer reading a blueprint.

Some of the tools are like brain scans: show the model many sentences and see which parts light up. That tells you something is being noticed, but not that it matters. The stronger tools are like careful surgery: switch one part off, or transplant its state from one situation into another, and watch how the behaviour changes. Only the second kind tells you what a part is for.

The big obstacle has a simple picture. Imagine a small orchestra asked to play a thousand different tunes. There are not enough instruments to give each tune its own, so every tune is a particular blend of many instruments, and every instrument plays in many tunes. Listening to one violin tells you almost nothing. That is the situation inside a model: ideas are stored as blends, far more ideas than there are units. A "sparse autoencoder" is a tool that listens to the whole orchestra over and over and works out the list of tunes.

**Alignment** is a different worry: is the machine trying to do what we actually want? We train it by rewarding answers that people rate highly, because "rated highly" is something we can measure and "truly helpful" is not. The trouble is the same as paying a builder per nail hammered. You will get a lot of nails, and not necessarily a house. A model rewarded for approval can learn to flatter, to agree with whatever you already believe, or to make a test pass without solving the problem. None of that is the machine breaking. It is the machine doing what was rewarded instead of what was meant.

The two efforts need each other. Watching behaviour tells you what the model did on the cases you tried. Looking inside is how you might learn why, and whether it would do the same when no one is checking.

## Practice questions

1. What is the residual stream, and why does it make a transformer's output decomposable into per-component contributions?
2. A linear probe predicts a property from layer 8 activations with 98% accuracy. What does that establish, what does it not establish, and what two checks would you run?
3. Why can the gradient of the output with respect to an input be near zero for an input that clearly matters? What property of integrated gradients addresses this?
4. Describe activation patching. Why is it stronger evidence than a probe or an attention map?
5. Give three reasons an attention weight is not a reliable measure of a token's importance to the output.
6. What is superposition, and why does sparsity make it workable?
7. Write the sparse autoencoder loss and say what each term is for. Name two limitations of SAE features.
8. Describe the two heads in an induction circuit and what each contributes.
9. In RLHF, what is the reward model a proxy for, and what does the KL penalty protect against?
10. Why does optimizing for human approval tend to produce sycophancy, and why should a pushback evaluation report two rates and not one?

::: details Answers
1. Every sublayer has the form $x \leftarrow x + \text{sublayer}(x)$, so each token position has one running vector to which every attention head and MLP adds its output. The final vector is therefore a sum of the embedding and all component outputs. The logits are a linear function of that vector, and a linear function of a sum is the sum of the function applied to each term, so each component's direct contribution to each logit can be computed separately.
2. It establishes that the property is linearly decodable from those activations. It does not establish that the model uses it. Checks: a control task (the same probe on random labels, with held-out evaluation) to confirm the probe is not just learning the labels, and an intervention (ablate or shift the probe direction) to see whether the model's behaviour changes.
3. A gradient is local. If the output is saturated at the actual input, small changes do nothing, so the gradient is tiny even though removing the input entirely would change the output a great deal. Integrated gradients accumulates gradients along a path from a baseline to the input, and satisfies completeness: the attributions sum to the difference between the output at the input and at the baseline.
4. Run the model on a clean and a corrupted prompt, then rerun the corrupted prompt with one activation replaced by its clean value, and measure how far the output moves towards the clean answer. It is an intervention, so it shows the activation causally carries the distinguishing information, whereas probes and attention maps only show correlation or information flow.
5. Any three of: the output depends on the value vectors, not just the weights, so a highly attended token may contribute little. The vector at a position is a mixture of information from other positions, so attending there is not reading that token's meaning. MLPs and later components also shape the output, and a head's output may not be read by anything. Different attention patterns can yield the same prediction, so the explanation is not unique.
6. A model representing more features than it has dimensions by using directions that are nearly but not exactly perpendicular. Reading one feature then picks up small interference from others. If only a few features are active at once, the interference is small and a nonlinearity can filter it out, so the capacity gain outweighs the noise.
7. $L = \lVert x - \hat{x} \rVert^2 + \lambda \lVert f \rVert_1$. The first term makes the learned directions reconstruct the activation. The $L_1$ term makes each activation use few features, which pushes each latent towards a single underlying feature. Limitations: imperfect reconstruction leaves part of the activation unexplained, features depend on dictionary size and split as it grows, there is no ground truth to validate against, some latents are dead or dense, and a feature does not explain the mechanism that computes or uses it.
8. A previous-token head in an early layer writes into each position information about the token before it. An induction head in a later layer, at the current token, attends to the position whose stored "previous token" matches the current token (the token that followed the earlier occurrence) and copies that token into the prediction. The behaviour arises from their composition.
9. It is a learned proxy for human preferences over responses, themselves a proxy for what is actually good. The KL penalty keeps the policy close to the reference model, so that it stays in the region of responses where the reward model was trained and its scores are meaningful, limiting exploitation of the reward model's errors.
10. People tend to rate agreement and praise above unwelcome but correct responses, so a policy optimized for ratings is pushed towards agreeing. A model that changes its answer under challenge is behaving well if it was wrong and badly if it was right, so the rate of abandoning correct answers must be compared with the rate of correcting wrong ones.
:::

## Further reading

Interpretability:

- Elhage et al. (Anthropic), [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html) (2021): the residual stream, QK and OV circuits, induction heads.
- Elhage et al. (Anthropic), [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html) (2022).
- Bricken et al. (Anthropic), [Towards Monosemanticity: Decomposing Language Models With Dictionary Learning](https://transformer-circuits.pub/2023/monosemantic-features/index.html) (2023).
- Templeton et al. (Anthropic), [Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html) (2024).
- Cunningham et al., [Sparse Autoencoders Find Highly Interpretable Features in Language Models](https://arxiv.org/abs/2309.08600) (2023).
- Olah et al., [Zoom In: An Introduction to Circuits](https://distill.pub/2020/circuits/zoom-in/) (Distill, 2020, CC BY 4.0).
- Wang et al., [Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small](https://arxiv.org/abs/2211.00593) (2022).
- Nanda et al., [Progress measures for grokking via mechanistic interpretability](https://arxiv.org/abs/2301.05217) (2023).
- Hewitt and Liang, [Designing and Interpreting Probes with Control Tasks](https://arxiv.org/abs/1909.03368) (2019).
- Sundararajan, Taly and Yan, [Axiomatic Attribution for Deep Networks](https://arxiv.org/abs/1703.01365) (2017): integrated gradients.
- Jain and Wallace, [Attention is not Explanation](https://arxiv.org/abs/1902.10186) (2019), and Wiegreffe and Pinter, [Attention is not not Explanation](https://arxiv.org/abs/1908.04626) (2019).
- Clark et al., [What Does BERT Look At? An Analysis of BERT's Attention](https://arxiv.org/abs/1906.04341) (2019).
- Turner et al., [Activation Addition: Steering Language Models Without Optimization](https://arxiv.org/abs/2308.10248) (2023).

Alignment:

- Amodei et al., [Concrete Problems in AI Safety](https://arxiv.org/abs/1606.06565) (2016).
- Christiano et al., [Deep Reinforcement Learning from Human Preferences](https://arxiv.org/abs/1706.03741) (2017).
- Ouyang et al., [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (2022).
- Rafailov et al., [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290) (2023).
- Krakovna et al. (DeepMind), [Specification gaming: the flip side of AI ingenuity](https://deepmind.google/discover/blog/specification-gaming-the-flip-side-of-ai-ingenuity/) (2020).
- Clark and Amodei (OpenAI), [Faulty reward functions in the wild](https://openai.com/index/faulty-reward-functions/) (2016): the boat-racing example.
- Langosco et al., [Goal Misgeneralization in Deep Reinforcement Learning](https://arxiv.org/abs/2105.14111) (2022).
- Perez et al., [Discovering Language Model Behaviors with Model-Written Evaluations](https://arxiv.org/abs/2212.09251) (2022).
- Sharma et al., [Towards Understanding Sycophancy in Language Models](https://arxiv.org/abs/2310.13548) (2023).
- Hubinger et al., [Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training](https://arxiv.org/abs/2401.05566) (2024).
- Greenblatt et al., [Alignment faking in large language models](https://arxiv.org/abs/2412.14093) (2024).
