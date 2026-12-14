---
title: "Optimizers, initialization, normalization and regularization"
description: "What makes deep networks trainable: SGD, momentum, Adam, Xavier and He initialization, batch and layer normalization, dropout and weight decay, in NumPy."
---

# Optimizers, initialization, normalization and regularization

Deep networks only train well with the right supporting techniques: optimizers such as SGD with momentum and **Adam**, careful **weight initialization**, **normalization** layers, and regularizers such as dropout and weight decay. This chapter explains what each one fixes.

## Where this fits

[Backpropagation](./backpropagation) gives the gradient of the loss with respect to every weight. In principle that is all you need: step downhill and repeat. In practice, a deep network trained with plain gradient descent from a careless starting point usually does not train at all. The loss sits still, or becomes NaN, or creeps down a thousand times more slowly than it should.

The reason was visible in the backpropagation equations. Signals going forward and gradients going backward are both multiplied by something at every layer. Fifty multiplications by numbers a little below 1 give nearly zero. Fifty multiplications by numbers a little above 1 give something enormous. Most of this chapter is a set of tools for keeping those products under control:

- **Optimizers** decide how to turn a gradient into a step. Momentum and Adam fix the slow, zig-zagging progress of plain gradient descent on badly scaled problems.
- **Initialization** picks starting weights so that signals neither die nor blow up on the first pass.
- **Normalization** keeps them in range during the rest of training.
- **Regularization** (weight decay, dropout, and others) deals with the separate problem of [overfitting](../ml/supervised-learning#overfitting-and-underfitting).

The first three are about **optimization**: getting the training loss down. The last is about **generalization**: making low training loss mean something on new data. Keeping those two apart is half of diagnosing any training problem, which is the subject of [Training in practice and debugging](./training-and-debugging).

**Course mapping.** CS 6301 Special Topics (Deep Learning) at UT Dallas, and the optimization units of CS 6375 (Machine Learning). Background is in [Optimization basics](../math/optimization).

## Optimizers

### Batch, stochastic and mini-batch gradient descent

The loss is an average over the training set, so its exact gradient needs a pass over all the data. Three choices of how much data to use per step:

| Variant | Examples per step | Character |
|---|---|---|
| Batch gradient descent | All $n$ | Exact gradient, one very expensive step |
| Stochastic gradient descent (SGD) | 1 | Very cheap, very noisy |
| Mini-batch SGD | A batch of $B$ (often 32 to 512) | The standard compromise |

A mini-batch gradient is a noisy but unbiased estimate of the full gradient. Averaging over $B$ examples shrinks the noise by a factor of $\sqrt{B}$, not $B$, so many cheap noisy steps make faster progress per unit of computation than a few exact ones. Batches also match how GPUs work: one batch is one set of large matrix operations (see [GPU architecture](../gpu-performance/gpu-architecture)).

One pass through the whole training set is an **epoch**. The update rule, for parameters $\theta$, learning rate $\eta$ and mini-batch gradient $g_t$:

$$
\theta_{t+1} = \theta_t - \eta \, g_t
$$

In everyday usage "SGD" means mini-batch SGD.

### Why plain SGD struggles: ravines

Consider a loss surface shaped like a long narrow valley: steep across, gently sloped along. This is what you get whenever different directions have very different curvature, which is the normal situation in a neural network.

The simplest example is $f(w) = \tfrac{1}{2}(w_1^2 + 50\,w_2^2)$. The gradient is $(w_1,\ 50 w_2)$: fifty times stronger in the steep direction. A step of size $\eta$ multiplies $w_2$ by $(1 - 50\eta)$, so the steep direction is only stable if $\eta < 2/50 = 0.04$. But at that learning rate the shallow direction shrinks by a factor of only $0.96$ per step. **The steep direction sets the speed limit and the shallow direction pays for it.** If $\eta$ is slightly too large, the iterates bounce from wall to wall and diverge.

<figure>
<svg viewBox="40 0 400 225" width="400" role="img" aria-label="Elongated elliptical contours of a ravine-shaped loss. One path zig-zags across the valley making slow progress toward the minimum. A second, smoother path reaches the minimum directly.">
  <defs><marker id="optArr" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0 0 L7 3.5 L0 7 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1">
    <ellipse cx="330" cy="100" rx="30" ry="12"/>
    <ellipse cx="330" cy="100" rx="110" ry="36"/>
    <ellipse cx="330" cy="100" rx="200" ry="62"/>
    <ellipse cx="330" cy="100" rx="300" ry="90"/>
    <polyline stroke-width="1.8" stroke-dasharray="5 3" points="50,45 78,150 106,58 134,138 162,68 190,128 218,76 246,120" marker-end="url(#optArr)"/>
    <path stroke-width="2.5" d="M50 45 Q90 130 170 112 T322 100" marker-end="url(#optArr)"/>
  </g>
  <g fill="currentColor">
    <circle cx="330" cy="100" r="3"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13">
    <text x="50" y="205">dashed: plain gradient descent zig-zags</text>
    <text x="50" y="222">solid: with momentum</text>
    <text x="338" y="92">minimum</text>
  </g>
</svg>
<figcaption>A ravine. The gradient points mostly across the valley, not along it, so plain gradient descent oscillates. Momentum cancels the side-to-side motion and accumulates the motion along the valley floor.</figcaption>
</figure>

```python
import numpy as np

curvature = np.array([1.0, 50.0])


def ravine_loss(w):
    return float(0.5 * np.sum(curvature * w * w))


def ravine_grad(w):
    return curvature * w


def run_sgd(lr, steps=100):
    w = np.array([10.0, 1.0])
    for _ in range(steps):
        w = w - lr * ravine_grad(w)
    return ravine_loss(w)


start = ravine_loss(np.array([10.0, 1.0]))        # 75.0
assert run_sgd(0.01) > 6                          # stable but slow: still 6.7 after 100 steps
assert run_sgd(0.039) < 0.02                      # just under the limit of 0.04: the best it can do
assert run_sgd(0.041) > 1e5                       # just over: diverges
```

### Momentum

Momentum adds memory. Keep a running sum of past gradients, the **velocity**, and step along that:

$$
v_t = \beta\, v_{t-1} + g_t, \qquad \theta_{t+1} = \theta_t - \eta\, v_t
$$

with $\beta$ typically 0.9. Think of a heavy ball rolling down the valley. Across the valley the gradient keeps flipping sign, so successive contributions cancel and the oscillation is damped. Along the valley the gradient keeps the same sign, so contributions pile up: a constant gradient $g$ builds toward a velocity of $g / (1 - \beta)$, which is ten times larger for $\beta = 0.9$.

```python
def run_momentum(lr, beta=0.9, steps=100):
    w, v = np.array([10.0, 1.0]), np.zeros(2)
    for _ in range(steps):
        v = beta * v + ravine_grad(w)
        w = w - lr * v
    return ravine_loss(w)


assert run_momentum(0.01) < 1e-3                  # same learning rate as the slow SGD run
assert run_momentum(0.01) < run_sgd(0.01) / 1000  # more than a thousand times lower loss
```

**Nesterov momentum** is a variant that evaluates the gradient at the point the velocity is about to carry you to, which corrects overshooting a little earlier.

### Per-parameter learning rates: AdaGrad and RMSProp

Momentum still uses one learning rate for every parameter. The ravine suggests something more direct: take smaller steps in directions where gradients are consistently large, and larger steps where they are small.

**AdaGrad** divides each parameter's step by the square root of the sum of all its past squared gradients. That works well for sparse features, but the sum only grows, so the effective learning rate decays toward zero and training stalls.

**RMSProp** replaces the sum with an exponential moving average, so old gradients are forgotten:

$$
s_t = \beta_2\, s_{t-1} + (1 - \beta_2)\, g_t^2, \qquad
\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{s_t} + \epsilon}\, g_t
$$

All operations are per parameter. $\sqrt{s_t}$ is roughly the typical size of that parameter's recent gradients, so dividing by it makes every parameter's step about the same size regardless of the scale of its gradient.

### Adam

**Adam** combines both ideas: a momentum-style average of the gradient (the first moment) and an RMSProp-style average of the squared gradient (the second moment).

$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1 - \beta_1)\, g_t && \text{average gradient} \\
v_t &= \beta_2 v_{t-1} + (1 - \beta_2)\, g_t^2 && \text{average squared gradient} \\
\hat{m}_t &= \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t} && \text{bias correction} \\
\theta_{t+1} &= \theta_t - \eta\, \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
\end{aligned}
$$

The usual defaults are $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$.

**Why the bias correction.** Both averages start at zero, so early on they underestimate. After one step, $m_1 = 0.1\, g_1$, a tenth of the only gradient seen so far. Dividing by $1 - \beta_1^1 = 0.1$ restores $g_1$. As $t$ grows, $\beta^t$ goes to 0 and the correction fades away.

**What the update size means.** The ratio $\hat{m} / \sqrt{\hat{v}}$ is roughly "average gradient divided by typical gradient magnitude", which lies between $-1$ and $1$. So each parameter moves by at most about $\eta$ per step, whatever the scale of its gradients. That is why a learning rate around $10^{-3}$ works across very different models, and why Adam is forgiving of badly scaled problems. On the first step, every parameter moves by exactly $\eta$:

```python
def adam_run(lr, steps, beta1=0.9, beta2=0.999, eps=1e-8):
    w = np.array([10.0, 1.0])
    m, v = np.zeros(2), np.zeros(2)
    path = [w.copy()]
    for t in range(1, steps + 1):
        g = ravine_grad(w)
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        m_hat = m / (1 - beta1 ** t)                 # bias correction
        v_hat = v / (1 - beta2 ** t)
        w = w - lr * m_hat / (np.sqrt(v_hat) + eps)
        path.append(w.copy())
    return path


path = adam_run(lr=0.1, steps=1)
assert np.allclose(path[0] - path[1], [0.1, 0.1])   # gradients were 10 and 50; both steps are 0.1

assert ravine_loss(adam_run(lr=0.3, steps=100)[-1]) < 0.01
assert ravine_loss(adam_run(lr=1.0, steps=100)[-1]) < 0.01   # a 25x larger rate than SGD's limit is still stable
```

### Choosing an optimizer

| Optimizer | Idea | Notes |
|---|---|---|
| SGD | Step along the gradient | Needs careful learning-rate tuning |
| SGD with momentum | Step along a running sum of gradients | Long the standard for convolutional image models |
| RMSProp | Scale each step by recent gradient size | Predecessor of Adam |
| Adam | Momentum plus per-parameter scaling | A robust default |
| AdamW | Adam with decoupled weight decay | The standard for transformers |

Whichever you use, **the learning rate is the most important hyperparameter**. Too high and the loss diverges or oscillates. Too low and training crawls. In practice it also changes during training: see [learning-rate schedules](./training-and-debugging#learning-rate-schedules).

Newer directions (muP for transferring hyperparameters across width, and Muon) are in [Optimizers and hyperparameters at scale](./training-and-debugging#optimizers-and-hyperparameters-at-scale).

## Initialization

### What goes wrong

Weights must start random to [break symmetry](./backpropagation#why-the-weights-start-random). The question is how large. Push a batch through 50 layers of 256 units and look at the size of the activations at the end:

```python
def final_activation_std(weight_std, activation, depth=50, width=256, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(200, width))
    for _ in range(depth):
        a = activation(a @ rng.normal(0, weight_std, (width, width)))
    return float(a.std())


def relu(z):
    return np.maximum(z, 0)


n_in = 256
assert final_activation_std(0.01, np.tanh) < 1e-30          # too small: the signal vanishes
assert final_activation_std(1.0, np.tanh) > 0.95            # too large: every tanh unit is saturated at +-1
assert 0.05 < final_activation_std(np.sqrt(1 / n_in), np.tanh) < 0.5    # Xavier: a usable range

assert final_activation_std(np.sqrt(1 / n_in), relu) < 1e-6             # Xavier with ReLU: dies out
assert 0.2 < final_activation_std(np.sqrt(2 / n_in), relu) < 1.5        # He: stays alive
```

- **Too small:** each layer shrinks its input. After 50 layers the activations are numerically zero, and so are the gradients, since each weight's gradient is proportional to the activation feeding it.
- **Too large:** pre-activations are huge. With tanh or sigmoid every unit saturates, where the derivative is zero, so gradients vanish for a different reason. With ReLU the activations explode instead.

### The derivation

The goal: choose the weight variance so that a layer's output has about the same variance as its input. Take one pre-activation $z = \sum_{i=1}^{n_{\text{in}}} w_i x_i$ with independent, zero-mean weights of variance $\sigma_w^2$, independent of the inputs. Then

$$
\operatorname{Var}(z) = n_{\text{in}}\; \sigma_w^2\; \mathbb{E}[x_i^2]
$$

For the scale to be preserved we need $n_{\text{in}}\,\sigma_w^2 \approx 1$, so $\sigma_w^2 = 1/n_{\text{in}}$. The number of inputs to a neuron is called its **fan-in**. The more inputs are summed, the smaller each weight must be.

Running the same argument on the backward pass, where gradients are summed over a neuron's outputs, gives $\sigma_w^2 = 1/n_{\text{out}}$ (the **fan-out**). **Xavier (Glorot) initialization** compromises between the two:

$$
\sigma_w^2 = \frac{2}{n_{\text{in}} + n_{\text{out}}}
$$

This assumes the activation is roughly linear with slope 1 around zero, which holds for tanh.

**ReLU breaks that assumption**: it sets about half of its inputs to zero, which halves $\mathbb{E}[x_i^2]$ at every layer. To compensate, double the variance. This is **He (Kaiming) initialization**:

$$
\sigma_w^2 = \frac{2}{n_{\text{in}}}
$$

| Initialization | Weight variance | Use with |
|---|---|---|
| Xavier / Glorot | $2 / (n_{\text{in}} + n_{\text{out}})$ | Tanh, sigmoid |
| He / Kaiming | $2 / n_{\text{in}}$ | ReLU and its variants |

Biases are normally initialized to zero. Frameworks apply sensible defaults per layer type, but knowing the rule matters as soon as you write a custom layer or see activations collapse.

## Normalization

Good initialization fixes the scale of activations at step zero. Once the weights start moving there is no guarantee it stays fixed. **Normalization layers** enforce it throughout training, by rescaling activations inside the network on every forward pass.

### Batch normalization

For each feature (each unit of a layer), batch normalization computes the mean and variance **across the mini-batch**, standardizes, then applies a learned scale and shift:

$$
\mu_B = \frac{1}{B}\sum_{i=1}^{B} x_i, \qquad
\sigma_B^2 = \frac{1}{B}\sum_{i=1}^{B} (x_i - \mu_B)^2, \qquad
\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad
y_i = \gamma\, \hat{x}_i + \beta
$$

$\gamma$ and $\beta$ are learned parameters, one pair per feature. They let the network choose any mean and scale it wants, including undoing the normalization. The difference is that the scale is now set by one explicit parameter, not by a delicate interaction among all the weights of earlier layers.

**Training versus inference.** During training the statistics come from the current batch. At inference there may be a single example and the output must not depend on what else is in the batch, so the layer uses **running averages** of the mean and variance collected during training. This difference in behavior between the two modes is the most common source of batch norm bugs: forgetting to switch the model to evaluation mode gives wrong and noisy predictions.

```python
def batchnorm_forward(x, gamma, beta, eps=1e-5):
    mu, var = x.mean(axis=0), x.var(axis=0)
    x_hat = (x - mu) / np.sqrt(var + eps)
    return gamma * x_hat + beta, (x_hat, var, eps, gamma)


def batchnorm_backward(grad_out, cache):
    x_hat, var, eps, gamma = cache
    g = grad_out * gamma
    grad_x = (g - g.mean(axis=0) - x_hat * (g * x_hat).mean(axis=0)) / np.sqrt(var + eps)
    return grad_x, (grad_out * x_hat).sum(axis=0), grad_out.sum(axis=0)     # d/dx, d/dgamma, d/dbeta


rng = np.random.default_rng(0)
x_batch = rng.normal(3, 5, (8, 4))                    # badly scaled input: mean 3, std 5
out, _ = batchnorm_forward(x_batch, np.ones(4), np.zeros(4))
assert np.allclose(out.mean(axis=0), 0, atol=1e-7) and np.allclose(out.std(axis=0), 1, atol=1e-3)
```

The backward pass is less obvious than the forward pass, because every output depends on every input in the batch through the mean and variance. Subtracting `g.mean` and the `x_hat` term accounts for those two paths. As always, verify with finite differences:

```python
def test_batchnorm_backward_matches_finite_differences():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(6, 3))
    gamma, beta, target = rng.normal(size=3), rng.normal(size=3), rng.normal(size=(6, 3))

    def loss_fn(x_in):
        return 0.5 * np.sum((batchnorm_forward(x_in, gamma, beta)[0] - target) ** 2)

    out, cache = batchnorm_forward(x, gamma, beta)
    grad_x, _, _ = batchnorm_backward(out - target, cache)
    for idx in np.ndindex(*x.shape):
        bump = np.zeros_like(x)
        bump[idx] = 1e-5
        numeric = (loss_fn(x + bump) - loss_fn(x - bump)) / 2e-5
        assert abs(numeric - grad_x[idx]) < 1e-6
```

**Why it helps.** The original explanation was that it reduces "internal covariate shift", the way each layer's input distribution keeps changing as earlier layers learn. Later work argues that the main effect is making the loss surface smoother, so gradients are more predictable and larger learning rates are safe. The practical effects are not in dispute: faster training, far less sensitivity to initialization and learning rate, and a mild regularizing effect, because each example's activations are perturbed by the statistics of whichever other examples share its batch.

**Limitations.** It needs reasonably large batches for the statistics to be reliable. It makes examples in a batch depend on each other. And it fits poorly with variable-length sequences.

### Layer normalization

**Layer normalization** uses the same formula but computes the mean and variance **across the features of a single example**, not across the batch:

<figure>
<svg viewBox="0 0 400 190" width="400" role="img" aria-label="Two grids with rows as examples and columns as features. For batch normalization one column is shaded: statistics are computed down the batch for each feature. For layer normalization one row is shaded: statistics are computed across the features for each example.">
  <g fill="currentColor" fill-opacity="0.4">
    <rect x="90" y="40" width="30" height="120"/>
    <rect x="240" y="70" width="150" height="30"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1">
    <g id="normGrid">
      <rect x="30" y="40" width="150" height="120"/>
      <path d="M60 40 V160 M90 40 V160 M120 40 V160 M150 40 V160 M30 70 H180 M30 100 H180 M30 130 H180"/>
    </g>
    <use href="#normGrid" x="210"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="14" text-anchor="middle">
    <text x="105" y="22">Batch norm</text>
    <text x="315" y="22">Layer norm</text>
    <text x="105" y="181" font-size="13">features →</text>
    <text x="315" y="181" font-size="13">features →</text>
    <text x="16" y="100" font-size="13" transform="rotate(-90 16 100)">examples →</text>
    <text x="226" y="100" font-size="13" transform="rotate(-90 226 100)">examples →</text>
  </g>
</svg>
<figcaption>Each grid is one batch of activations. Batch norm standardizes each feature using the other examples in the batch. Layer norm standardizes each example using its own features.</figcaption>
</figure>

Because nothing depends on the rest of the batch, layer norm behaves identically in training and inference, works with a batch size of 1, and handles sequences of any length. It is the normalization used in [transformers](../llms/transformers).

```python
def layernorm(x, eps=1e-5):
    return (x - x.mean(axis=1, keepdims=True)) / np.sqrt(x.var(axis=1, keepdims=True) + eps)


assert np.allclose(layernorm(x_batch).mean(axis=1), 0, atol=1e-7)          # each row is standardized
assert np.allclose(layernorm(x_batch[:1]), layernorm(x_batch)[:1])         # a row's result ignores the other rows

alone, _ = batchnorm_forward(x_batch[:2], np.ones(4), np.zeros(4))
assert not np.allclose(alone, out[:2])                                     # batch norm depends on batch-mates
```

| | Batch norm | Layer norm |
|---|---|---|
| Statistics over | The batch, per feature | The features, per example |
| Depends on batch size | Yes | No |
| Train and inference behave differently | Yes (running averages) | No |
| Typical home | Convolutional networks | Transformers, recurrent networks |

Other members of the family: **group norm** normalizes over groups of channels within one example and is used for convolutional networks with small batches. **RMSNorm** drops the mean subtraction and only rescales, and is common in recent large language models.

## Regularization

A network with millions of parameters can memorize its training set. The classical remedies from [Supervised learning](../ml/supervised-learning#regularization) all apply, along with some that are specific to neural networks.

### Weight decay

Adding an L2 penalty $\tfrac{\lambda}{2}\lVert \theta \rVert^2$ to the loss adds $\lambda\theta$ to the gradient. With plain SGD the update becomes

$$
\theta \leftarrow \theta - \eta\,(g + \lambda\theta) = (1 - \eta\lambda)\,\theta - \eta\, g
$$

Each step first shrinks every weight by a constant factor and then applies the usual gradient step. That is why the penalty is called **weight decay**.

**Adam and AdamW.** With SGD, "L2 penalty in the loss" and "shrink the weights each step" are the same thing. With Adam they are not. If the penalty goes into the gradient, it passes through Adam's division by $\sqrt{\hat{v}}$ along with everything else, so weights with large gradients get decayed *less* than weights with small gradients, which is not what anyone intended. **AdamW** applies the shrinkage directly to the weights, outside the adaptive scaling:

$$
\theta \leftarrow \theta - \eta\, \frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon} - \eta\,\lambda\,\theta
$$

This "decoupled" weight decay is the default for transformers. By convention weight decay is not applied to biases or to normalization parameters.

### Dropout

During training, **dropout** sets each activation of a layer to zero independently with probability $p$, choosing a fresh random set on every forward pass. At inference nothing is dropped.

Why this regularizes: a unit can no longer rely on any particular other unit being present, so units cannot form fragile co-dependent arrangements that only work on the training data, and information has to be spread redundantly. Another way to see it is that every forward pass trains a different thinned sub-network, all sharing weights, and the full network at inference behaves like an average of that enormous ensemble, in the spirit of [bagging](../ml/trees-and-ensembles#bagging).

**Inverted dropout.** If a fraction $p$ of the activations are zeroed, the next layer receives a smaller total input during training than at inference. To keep the expected value the same, the surviving activations are scaled up by $1/(1-p)$ during training. Then inference needs no adjustment at all.

```python
def dropout(a, p, rng, training=True):
    if not training:
        return a                                            # inference: do nothing
    mask = (rng.uniform(size=a.shape) >= p) / (1 - p)       # keep with probability 1 - p, and rescale
    return a * mask


rng = np.random.default_rng(0)
activations = np.ones((1000, 100))
dropped = dropout(activations, p=0.5, rng=rng)

assert abs((dropped == 0).mean() - 0.5) < 0.01              # half the units are zeroed
assert set(np.unique(dropped)) == {0.0, 2.0}                # survivors are doubled
assert abs(dropped.mean() - 1.0) < 0.01                     # so the expected value is unchanged
assert np.array_equal(dropout(activations, 0.5, rng, training=False), activations)
```

Typical rates are 0.1 to 0.5. Like batch norm, dropout behaves differently in training and evaluation modes, so the same "forgot to switch modes" bug applies.

### Other regularizers

- **Early stopping.** Track validation loss and keep the weights from the point where it was lowest. Cheap and almost always worth doing.
- **Data augmentation.** Create modified copies of training examples that keep the label: flips, crops and color changes for images, noise or time shifts for audio. It encodes knowledge about which changes should not matter, and is often the most effective regularizer for image models.
- **Label smoothing.** Train toward 0.9 for the correct class and spread the remaining 0.1 over the others, instead of toward exactly 1 and 0. It discourages extreme confidence and tends to improve calibration.
- **More data.** Still the most reliable cure for overfitting.

## How the pieces fit together

A typical modern training setup uses all four families at once:

| Concern | Typical choice for a convolutional network | Typical choice for a transformer |
|---|---|---|
| Optimizer | SGD with momentum, or AdamW | AdamW |
| Learning rate | Step or cosine decay | Warmup, then cosine or linear decay |
| Initialization | He | Small-variance normal, scaled per layer |
| Normalization | Batch norm | Layer norm (or RMSNorm) |
| Regularization | Weight decay, augmentation | Weight decay, dropout |
| Stability | [Residual connections](./architectures#residual-connections) | Residual connections, [gradient clipping](./training-and-debugging#gradient-clipping) |

When training larger models, memory and speed become constraints too. See [Mixed precision](../gpu-performance/mixed-precision) and [Parallelism strategies](../distributed-training/parallelism-strategies).

## Common traps

- **Mixing up optimization and generalization.** If the *training* loss will not go down, adding dropout or weight decay makes it worse. Fix optimization first (learning rate, initialization, normalization), then regularize.
- **"Adam does not need a learning rate."** It adapts step sizes per parameter relative to a global rate that you still have to choose, and usually schedule.
- **Using Adam with an L2 term and calling it weight decay.** Use AdamW for decoupled decay.
- **Forgetting evaluation mode.** Batch norm and dropout both behave differently at inference. Evaluating in training mode gives noisy, wrong results.
- **Batch norm with tiny batches.** The batch statistics become too noisy. Use group norm or layer norm.
- **Applying dropout at inference,** or forgetting the $1/(1-p)$ rescaling in a hand-written version.
- **Xavier initialization with ReLU in a deep plain network.** The signal halves in variance every layer. Use He.
- **"Momentum's $\beta$ and Adam's $\beta_1$ are learning rates."** They set how long the memory of past gradients is: roughly the last $1/(1-\beta)$ steps.
- **Assuming a bigger batch is always better.** It reduces gradient noise but gives fewer updates per epoch, usually needs a higher learning rate to compensate, and some noise helps generalization.

## Explain it simply

Training a network is like walking down a mountain in thick fog. You cannot see the valley. You can only feel the slope under your feet and take a step.

**Plain gradient descent** takes a step straight downhill every time. In a narrow canyon the steepest way down points at the opposite wall, so you bounce from wall to wall and make little progress along the canyon floor.

**Momentum** is doing the walk on a heavy bike. The side-to-side wobble cancels out, and the steady downhill pull along the canyon builds up speed.

**Adam** gives each foot its own stride length. On ground that is steep in one direction and nearly flat in another, it takes short steps in the steep direction and long steps in the flat one, so you move at a sensible pace in both.

**Initialization** is where you are dropped off. Start on a perfectly flat plateau and there is no slope to follow. Start on a cliff and your first step throws you into the next county. A good starting point has a slope you can feel.

**Normalization** is a volume knob inside the network. A message passed through fifty people, each speaking a little quieter or a little louder than the last, arrives as silence or as a scream. Normalization resets the volume at every handoff.

**Dropout** is a team that practices with random players missing each time. Nobody can depend on one star teammate, so everyone learns to cover, and the full team on match day is sturdier. **Weight decay** is a small tax on every weight, so a weight only stays large if it earns its keep.

## Practice questions

1. Why is mini-batch SGD preferred over using the full dataset for each step?
2. Explain what momentum does and why it helps in a ravine-shaped loss surface.
3. Write the Adam update and explain the purpose of the bias correction.
4. Why does a learning rate near $10^{-3}$ work for Adam across many different problems?
5. What happens if all weights are initialized to very small values? To very large values?
6. Derive the variance condition behind Xavier initialization. Why does He initialization have a factor of 2?
7. What does batch normalization compute, and why does it behave differently during training and inference?
8. How does layer normalization differ from batch normalization, and why do transformers use it?
9. How does dropout work, and why are the kept activations scaled by $1/(1-p)$?
10. What is the difference between L2 regularization and weight decay under Adam, and what does AdamW change?
11. Your training loss is stuck high from the first step. Which of the tools in this chapter would you look at, and which would you leave alone?

::: details Answers
1. A mini-batch gradient is an unbiased estimate that costs a small fraction of a full pass, and its noise falls only as $1/\sqrt{B}$, so many cheap steps make more progress per unit of computation than few exact ones. Batches also fit GPU memory and parallel hardware, and the noise can help escape poor regions.
2. It keeps an exponentially weighted sum of past gradients and steps along it. Across the ravine the gradient alternates in sign, so the contributions cancel and oscillation is damped. Along the ravine the gradient is consistent, so contributions accumulate and the effective step grows by up to $1/(1-\beta)$.
3. $m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t$, $v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2$, $\hat{m}_t = m_t/(1-\beta_1^t)$, $\hat{v}_t = v_t/(1-\beta_2^t)$, $\theta \leftarrow \theta - \eta\,\hat{m}_t/(\sqrt{\hat{v}_t}+\epsilon)$. The averages start at zero and so underestimate early in training. Dividing by $1-\beta^t$ removes that bias, and the correction disappears as $t$ grows.
4. The update is the learning rate times a ratio of the average gradient to the typical gradient magnitude, which is at most about 1 in size. Each parameter therefore moves by at most about $\eta$ per step regardless of the scale of the loss or gradients.
5. Very small: activations shrink layer by layer toward zero, and gradients, which are proportional to activations, vanish. Very large: pre-activations grow, saturating sigmoid or tanh units (zero derivative, vanishing gradients) or exploding with ReLU.
6. For $z = \sum_i w_i x_i$ with independent zero-mean weights, $\operatorname{Var}(z) = n_{\text{in}}\sigma_w^2\,\mathbb{E}[x^2]$. Keeping the scale constant requires $\sigma_w^2 = 1/n_{\text{in}}$. The backward pass gives $1/n_{\text{out}}$, and Xavier averages them: $2/(n_{\text{in}}+n_{\text{out}})$. ReLU zeroes about half its inputs, halving $\mathbb{E}[x^2]$, so He doubles the variance to $2/n_{\text{in}}$.
7. For each feature it subtracts the batch mean, divides by the batch standard deviation, then applies a learned scale $\gamma$ and shift $\beta$. At inference the batch may be one example and outputs must be deterministic, so it uses running averages of the mean and variance gathered during training.
8. Layer norm computes the mean and variance across the features of each individual example, not across the batch. It has no dependence on batch size or batch-mates, behaves the same in training and inference, and works with variable-length sequences, all of which suit transformers.
9. During training each activation is zeroed with probability $p$, which prevents units from co-adapting and acts like training an ensemble of sub-networks. Scaling the survivors by $1/(1-p)$ keeps the expected activation equal to its value without dropout, so no change is needed at inference.
10. With SGD they are equivalent. Under Adam, an L2 term added to the gradient is divided by $\sqrt{\hat{v}}$, so the effective decay differs per parameter and is weaker for parameters with large gradients. AdamW subtracts $\eta\lambda\theta$ directly from the weights, outside the adaptive scaling, so all weights decay at the same relative rate.
11. That is an optimization failure. Check the learning rate (try several orders of magnitude), the initialization, whether normalization and residual connections are present and correct, and the data and loss for bugs. Leave regularization alone, or remove it: dropout, weight decay and augmentation make fitting harder and only help once the model can fit the training data.
:::

## Further reading

- [Dive into Deep Learning](https://d2l.ai/), free and open source. [Chapter 12: Optimization Algorithms](https://d2l.ai/chapter_optimization/index.html) (momentum, AdaGrad, RMSProp, Adam, schedules), plus the sections on [numerical stability and initialization](https://d2l.ai/chapter_multilayer-perceptrons/numerical-stability-and-init.html), [dropout](https://d2l.ai/chapter_multilayer-perceptrons/dropout.html) and [batch normalization](https://d2l.ai/chapter_convolutional-modern/batch-norm.html).
- Goodfellow, Bengio and Courville, [Deep Learning](https://www.deeplearningbook.org/), free online. Chapter 7 (regularization) and Chapter 8 (optimization).
- Goh, [Why Momentum Really Works](https://distill.pub/2017/momentum/) (Distill, 2017), an interactive explanation.
- Kingma and Ba, [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980) (2014).
- Loshchilov and Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) (2017), the AdamW paper.
- Glorot and Bengio, [Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html) (2010), and He, Zhang, Ren and Sun, [Delving Deep into Rectifiers](https://arxiv.org/abs/1502.01852) (2015).
- Ioffe and Szegedy, [Batch Normalization](https://arxiv.org/abs/1502.03167) (2015). Santurkar, Tsipras, Ilyas and Madry, [How Does Batch Normalization Help Optimization?](https://arxiv.org/abs/1805.11604) (2018). Ba, Kiros and Hinton, [Layer Normalization](https://arxiv.org/abs/1607.06450) (2016).
- Srivastava, Hinton, Krizhevsky, Sutskever and Salakhutdinov, [Dropout: A Simple Way to Prevent Neural Networks from Overfitting](https://jmlr.org/papers/v15/srivastava14a.html) (2014).
- [Stanford CS231n notes](https://cs231n.github.io/), the neural network modules on initialization, normalization, regularization and parameter updates.
