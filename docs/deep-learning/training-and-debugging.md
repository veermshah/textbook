---
title: "Training in practice and debugging"
description: "A working method for training neural networks: sanity checks, overfitting a tiny batch, gradient checks, learning-rate schedules, reading loss curves."
---

# Training in practice and debugging

Training a neural network in practice is a debugging process: most failures are silent and show up only as a loss that does not fall. This chapter gives a working method, from overfitting one batch and checking gradients to reading learning curves.

## Where this fits

The previous three chapters covered the parts: [how gradients are computed](./backpropagation), [how they are used](./training-techniques), and [how networks are shaped](./architectures). This chapter is about putting the parts together and finding out why it does not work, because the first time it usually does not.

Neural networks are unusually hard to debug for one reason: **they fail silently.** Ordinary code with a bug crashes or gives an obviously wrong answer. A network with a bug still runs, the loss still goes down a bit, and the result is a model that is merely worse than it should be. A flipped sign in an augmentation, labels shifted by one row, a layer left out of the optimizer, evaluation run in training mode: none of these raises an error. Gradient descent is very good at making *something* work, and it will route around your bug and hide it.

So training needs a method, not just a script. The method in this chapter has two halves:

1. **Before trusting a result, check each piece** with tests that have known right answers: the initial loss, overfitting a tiny batch, a gradient check.
2. **While training, read the evidence**: loss curves, gradient norms and predictions tell you whether the problem is optimization, generalization or a bug, and each has different fixes.

The same diagnostic thinking as [bias and variance](../ml/supervised-learning#diagnosing-which-problem-you-have) applies, with more things that can go wrong.

**Course mapping.** CS 6301 Special Topics (Deep Learning) at UT Dallas. The practical material here is what course projects demand and lectures rarely have time for.

## The training loop

Every training script, however large, has this skeleton:

```text
for each epoch:
    for each mini-batch:
        predictions = model(inputs)            # forward pass
        loss = loss_fn(predictions, targets)
        gradients = backward(loss)             # backpropagation
        clip gradients (optional)
        optimizer step                         # update the weights
        scheduler step                         # update the learning rate
    evaluate on validation data (in evaluation mode)
    save a checkpoint if validation improved
```

To have something concrete to debug, here is a small classifier in NumPy: ReLU hidden layers, a softmax output, cross-entropy loss. The backward pass has a `skip_relu_mask` switch that deliberately introduces a bug, used later.

```python
import numpy as np


def init_net(sizes, rng):
    """He initialization for ReLU layers."""
    return [(rng.normal(0, np.sqrt(2 / m), (m, n)), np.zeros(n)) for m, n in zip(sizes[:-1], sizes[1:])]


def net_forward(params, X):
    activations = [X]
    for i, (W, b) in enumerate(params):
        z = activations[-1] @ W + b
        activations.append(z if i == len(params) - 1 else np.maximum(z, 0))    # last layer outputs logits
    return activations


def softmax_rows(Z):
    E = np.exp(Z - Z.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)


def cross_entropy(logits, y):
    p = softmax_rows(logits)
    return float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-12)))


def net_backward(params, activations, y, skip_relu_mask=False):
    n = len(y)
    delta = softmax_rows(activations[-1])
    delta[np.arange(n), y] -= 1                      # probabilities minus one-hot
    delta /= n
    grads = []
    for i in reversed(range(len(params))):
        W, _ = params[i]
        grads.append((activations[i].T @ delta, delta.sum(axis=0)))
        if i > 0:
            delta = delta @ W.T
            if not skip_relu_mask:                   # the correct code multiplies by the ReLU derivative
                delta = delta * (activations[i] > 0)
    return grads[::-1]


def train_net(params, X, y, lr, steps, skip_relu_mask=False):
    losses = []
    for _ in range(steps):
        activations = net_forward(params, X)
        losses.append(cross_entropy(activations[-1], y))
        grads = net_backward(params, activations, y, skip_relu_mask)
        params = [(W - lr * gW, b - lr * gb) for (W, b), (gW, gb) in zip(params, grads)]
    return params, losses


rng = np.random.default_rng(0)
X_data = rng.normal(size=(256, 20))                  # 256 examples, 20 features
y_data = rng.integers(0, 10, 256)                    # 10 classes
```

The PyTorch version of this loop, and the bugs it invites (forgetting `zero_grad`, eval mode, device and dtype mismatches), are in [NumPy and PyTorch fundamentals](./numpy-and-pytorch#the-training-loop).

## Sanity checks before training

Each of these takes minutes and has a known correct outcome. Run them in this order, before any long training run.

### 1. Look at the data

Print a batch exactly as it enters the model, after all preprocessing: the shapes, the value ranges, a few inputs decoded back to something a human can read, and their labels. A large share of "model" bugs are data bugs: labels misaligned with inputs, images normalized twice, text truncated to nothing, a class missing from the training split.

### 2. Check the loss at initialization

A freshly initialized classifier knows nothing, so it should assign roughly equal probability to each of the $C$ classes. Its cross-entropy should therefore be about

$$
-\log\frac{1}{C} = \log C
$$

That is 2.30 for 10 classes, 6.91 for 1,000, and about 10.8 for a 50,000-token vocabulary. If the initial loss is far above that, the output layer is starting out confidently wrong, usually an initialization or scaling problem. If it is far below, something is leaking the answer.

```python
def test_initial_loss_matches_log_num_classes():
    params = init_net([20, 64, 10], np.random.default_rng(0))
    small_output = [(W * 0.01 if i == len(params) - 1 else W, b) for i, (W, b) in enumerate(params)]
    assert abs(cross_entropy(net_forward(small_output, X_data)[-1], y_data) - np.log(10)) < 0.01

    # With a full-scale output layer the first logits are large, and the loss starts well above log(10).
    assert cross_entropy(net_forward(params, X_data)[-1], y_data) > np.log(10) + 0.5
```

The second assertion is a real lesson: the standard initialization gives a starting loss of about 3.3 here, not 2.3, because random logits of ordinary size already express strong opinions. Scaling down the last layer's weights makes the network start out uncertain, and it then does not waste its first steps unlearning false confidence.

### 3. Overfit a tiny batch

Take a handful of examples, 2 to 16, turn off all regularization, and train on only those. **A correctly wired model with enough capacity must drive the loss to nearly zero and reach 100% training accuracy.** It is just memorizing a few items. If it cannot, there is a bug somewhere in the path from data to weight update, and no amount of full-scale training will fix it.

This test is fast, needs no validation data, and exercises the whole pipeline: data loading, forward pass, loss, backward pass and optimizer.

```python
X_tiny, y_tiny = X_data[:8], y_data[:8]              # eight examples with random labels

params, losses = train_net(init_net([20, 64, 10], np.random.default_rng(1)), X_tiny, y_tiny, lr=0.1, steps=500)
assert losses[0] > 1.5 and losses[-1] < 0.01
assert np.all(net_forward(params, X_tiny)[-1].argmax(axis=1) == y_tiny)     # all eight memorized
```

Now the same test with a typical data bug: a broadcasting mistake has made every row of the batch identical, so the inputs carry no information about which label goes with which example.

```python
X_broken = np.repeat(X_tiny[:1], 8, axis=0)          # the bug: eight copies of the first example

_, losses_broken = train_net(init_net([20, 64, 10], np.random.default_rng(1)), X_broken, y_tiny, lr=0.1, steps=500)
assert losses_broken[-1] > 1.7                       # stuck. It cannot get below the entropy of the labels
```

The loss stalls at 1.73 and will not move. That number is not arbitrary: it is the entropy of the label counts in the batch, the best any model can do when all inputs look the same. A loss that plateaus at a suspiciously meaningful value such as $\log C$ or the label entropy is telling you **the model is ignoring its input**.

### 4. Gradient checking

If you wrote any part of the backward pass yourself (a custom layer, a custom loss), compare it with a numerical derivative. For each parameter $\theta_i$ tested:

$$
\text{numerical} = \frac{L(\theta + \varepsilon e_i) - L(\theta - \varepsilon e_i)}{2\varepsilon},
\qquad
\text{relative error} = \frac{\lvert \text{numerical} - \text{analytic} \rvert}{\lvert \text{numerical} \rvert + \lvert \text{analytic} \rvert}
$$

Use the **centered** difference (its error shrinks as $\varepsilon^2$, where a one-sided difference only shrinks as $\varepsilon$). Use the **relative** error, because gradients vary over many orders of magnitude and an absolute difference of $10^{-5}$ may be negligible or enormous. Rough guide in double precision: below $10^{-7}$ is correct, above $10^{-3}$ is almost certainly a bug.

```python
def max_relative_gradient_error(params, X, y, skip_relu_mask=False, eps=1e-5):
    grads = net_backward(params, net_forward(params, X), y, skip_relu_mask)
    worst = 0.0
    for layer, (W, _) in enumerate(params):
        for idx in list(np.ndindex(*W.shape))[::37]:          # a sample of the weights is enough
            original = W[idx]
            W[idx] = original + eps
            loss_up = cross_entropy(net_forward(params, X)[-1], y)
            W[idx] = original - eps
            loss_down = cross_entropy(net_forward(params, X)[-1], y)
            W[idx] = original
            numeric = (loss_up - loss_down) / (2 * eps)
            analytic = grads[layer][0][idx]
            worst = max(worst, abs(numeric - analytic) / max(abs(numeric) + abs(analytic), 1e-12))
    return worst


check_params = init_net([20, 64, 10], np.random.default_rng(2))
assert max_relative_gradient_error(check_params, X_tiny, y_tiny) < 1e-6                        # correct backward pass
assert max_relative_gradient_error(check_params, X_tiny, y_tiny, skip_relu_mask=True) > 0.1    # buggy one is caught
```

Here is why you need more than one kind of check. The buggy backward pass, which forgets the ReLU derivative, is plainly wrong according to the gradient check. Yet it **passes the overfitting test**:

```python
_, losses_buggy = train_net(
    init_net([20, 64, 10], np.random.default_rng(1)), X_tiny, y_tiny, lr=0.1, steps=500, skip_relu_mask=True
)
assert losses_buggy[-1] < 0.01          # wrong gradients, and it still memorizes eight examples
```

The output layer's gradients are still correct, and a wrong-but-correlated gradient for the first layer is enough to fit eight points. On a real problem this bug would quietly cost accuracy and nobody would know why. This is the silent failure described at the start of the chapter, in miniature.

Practical notes on gradient checking:

- Use double precision. In single precision, rounding error swamps the comparison.
- Turn off dropout and anything else random, and use a few data points.
- $\varepsilon$ around $10^{-5}$ is typical. Too large and the approximation is poor. Too small and floating-point cancellation takes over.
- Kinks such as ReLU at exactly 0 can cause an occasional mismatch that is not a bug.
- If you only use a framework's built-in layers, automatic differentiation is already tested, and this check is unnecessary. Write the check for anything you differentiate by hand.

### 5. Establish baselines

Before judging a model, know what trivial performance looks like: predicting the most common class, a linear model on the same features, and where possible a published or human reference number. A network that scores 91% sounds fine until a logistic regression scores 90%.

## The learning rate

If you can only tune one thing, tune the learning rate.

### Finding a good value

Try values spaced by factors of 10 (or 3) for a short run each, and compare the loss:

```python
def loss_after(lr, steps=100):
    with np.errstate(all="ignore"):
        _, losses = train_net(init_net([20, 64, 10], np.random.default_rng(1)), X_data, y_data, lr, steps)
    return losses[0], losses[-1], max(losses)


start, slow_end, _ = loss_after(1e-4)
assert start - slow_end < 0.05                       # far too small: the loss barely moves (2.94 to 2.92)

_, good_end, _ = loss_after(1.0)
assert good_end < 0.2                                # a good value: 2.94 down to 0.14

_, _, worst = loss_after(100.0)
assert worst > 10                                    # far too large: the loss shoots up instead of down
```

| Symptom | Likely cause |
|---|---|
| Loss decreases very slowly, almost linearly | Learning rate too low |
| Loss drops fast, then plateaus high | Too high for the later phase: decay it |
| Loss oscillates wildly or climbs | Too high |
| Loss becomes NaN or infinite | Far too high, or a numerical bug |

A common procedure, the learning-rate range test, automates the sweep: increase the rate exponentially over a few hundred steps, plot loss against rate, and choose a value somewhat below the point where the loss starts to blow up.

### Learning-rate schedules

No single learning rate is best for the whole run. Early on, large steps make fast progress. Later, the same steps bounce around the minimum without settling, and smaller steps are needed to settle into it. A **schedule** changes the rate over time.

| Schedule | Rule | Notes |
|---|---|---|
| Constant | Fixed rate | A baseline. Rarely the best |
| Step decay | Multiply by a factor (such as 0.1) at set epochs | Classic for convolutional image models |
| Exponential decay | Multiply by a constant slightly below 1 every step | Smooth version of step decay |
| Cosine decay | Follow half a cosine wave from the peak down to near 0 | A strong default with nothing to tune but the length |
| Reduce on plateau | Cut the rate when validation loss stops improving | Adapts to the run, but reacts late |
| Warmup, then decay | Ramp up linearly from near 0, then decay | Standard for transformers |

**Why warmup.** At the start, the weights are random, the gradients are large and point in erratic directions, and Adam's running estimates of gradient size are based on very few steps. A full-size learning rate at that moment can knock the network into a bad region from which it never recovers. Ramping the rate up over the first few hundred or thousand steps avoids this. It matters most for transformers and for large batch sizes.

<figure>
<svg viewBox="0 0 400 210" width="400" role="img" aria-label="Learning rate against training step: a straight ramp up during warmup to a peak, followed by a smooth cosine-shaped decline to zero">
  <g fill="none" stroke="currentColor" stroke-width="1.2">
    <path d="M50 20 L50 170 L390 170"/>
    <path d="M90 40 L90 170" stroke-dasharray="3 4" stroke-width="1"/>
    <path stroke-width="2.5" d="M50 170 L90 40 C190 40 280 170 380 170"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="220" y="202">Training step</text>
    <text x="20" y="100" transform="rotate(-90 20 100)">Learning rate</text>
    <text x="70" y="186">warmup</text>
    <text x="235" y="186">cosine decay</text>
    <text x="112" y="34">peak</text>
  </g>
</svg>
<figcaption>Linear warmup followed by cosine decay, the most common schedule for training transformers.</figcaption>
</figure>

```python
def lr_schedule(step, total_steps, warmup_steps, peak_lr):
    if step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps                       # linear warmup
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * peak_lr * (1 + np.cos(np.pi * progress))                # cosine decay to 0


schedule = [lr_schedule(s, total_steps=1000, warmup_steps=100, peak_lr=1e-3) for s in range(1000)]
assert np.isclose(schedule[0], 1e-5) and np.isclose(schedule[99], 1e-3)  # ramps up to the peak
assert np.isclose(schedule[550], 5e-4)                                   # halfway down at the midpoint
assert schedule[-1] < 1e-8                                               # ends near zero
assert schedule.index(max(schedule)) == 99
```

### Batch size and learning rate

The two interact. A larger batch gives a less noisy gradient, which permits a larger learning rate, and a common rule of thumb scales the rate in proportion to the batch size. The batch size itself is usually set by memory: as large as fits, within reason. If the batch you want does not fit, **gradient accumulation** sums the gradients of several small batches before taking one optimizer step, which imitates a larger batch at the cost of time.

## Gradient clipping

An occasional huge gradient, from an unusual batch or a steep region of the loss surface, can undo thousands of steps of progress in a single update. **Gradient clipping** caps the size of the gradient before the optimizer uses it. The standard form clips by global norm: if the norm of the whole gradient vector exceeds a threshold $c$, rescale it to have norm exactly $c$.

$$
g \leftarrow g \cdot \min\!\left(1,\ \frac{c}{\lVert g \rVert}\right)
$$

This shrinks the step without changing its direction. Small gradients are untouched.

```python
def clip_by_norm(grad, max_norm):
    norm = np.linalg.norm(grad)
    return grad * min(1.0, max_norm / norm)


assert np.allclose(clip_by_norm(np.array([30.0, 40.0]), 5.0), [3.0, 4.0])    # norm 50 becomes norm 5, same direction
assert np.allclose(clip_by_norm(np.array([0.3, 0.4]), 5.0), [0.3, 0.4])      # already small: unchanged
```

Clipping is standard for [recurrent networks](./architectures#the-vanishing-and-exploding-gradient-problem) and transformers. A threshold of 1.0 is a common starting point. Logging the gradient norm before clipping is useful on its own: if nearly every step is being clipped, the learning rate is effectively being set by the clip threshold, which usually means something else is wrong.

Clipping addresses exploding gradients only. It does nothing for vanishing ones.

## Reading loss curves

Plot training loss and validation loss on the same axes, against steps. The shapes are diagnostic.

<figure>
<svg viewBox="0 0 400 200" width="400" role="img" aria-label="Three small plots of training and validation loss. In the first both curves stay high. In the second the training curve keeps falling while the validation curve turns upward. In the third both fall and level off close together.">
  <g fill="none" stroke="currentColor" stroke-width="1">
    <path d="M12 20 L12 140 L128 140"/>
    <path d="M146 20 L146 140 L262 140"/>
    <path d="M280 20 L280 140 L396 140"/>
    <path stroke-width="2.2" d="M16 40 Q40 62 124 66"/>
    <path stroke-width="2.2" stroke-dasharray="6 4" d="M16 34 Q40 54 124 58"/>
    <path stroke-width="2.2" d="M150 40 Q175 125 258 132"/>
    <path stroke-width="2.2" stroke-dasharray="6 4" d="M150 44 Q178 108 200 98 T258 58"/>
    <path stroke-width="2.2" d="M284 40 Q309 120 392 126"/>
    <path stroke-width="2.2" stroke-dasharray="6 4" d="M284 44 Q309 112 392 116"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="14" text-anchor="middle">
    <text x="70" y="162">Underfitting</text>
    <text x="204" y="162">Overfitting</text>
    <text x="338" y="162">Good fit</text>
    <text x="200" y="190" font-size="13">solid: training loss, dashed: validation loss</text>
  </g>
</svg>
<figcaption>The three basic shapes. Underfitting: both losses stay high. Overfitting: training loss keeps falling while validation loss turns upward. Good fit: both fall and level off with a small gap.</figcaption>
</figure>

| What you see | Diagnosis | What to try |
|---|---|---|
| Training loss does not decrease at all | Bug, or learning rate off by orders of magnitude | Sanity checks above. Sweep the learning rate |
| Training loss stuck at $\log C$ | The model is ignoring the input | Check the data pipeline, labels, and that gradients reach the weights |
| Both losses high and close together | Underfitting | Bigger model, train longer, higher learning rate, less regularization |
| Training low, validation much higher and rising | Overfitting | More data, augmentation, dropout, weight decay, early stopping, smaller model |
| Loss is very noisy | Batch too small or learning rate too high | Larger batch, lower rate, smooth the plot |
| Sudden spikes, or NaN | Exploding gradients or a numerical problem | Clip gradients, lower the rate, see the NaN list below |
| Validation loss *lower* than training loss | Often normal: dropout and augmentation are on during training only | If the gap is large, check for leakage between the splits |
| Validation accuracy fine, then collapses at test time | Train/evaluation mode mismatch, or a data difference | Check evaluation mode and preprocessing at inference |

### Overfitting in action, and early stopping

A small demonstration: a network with thousands of weights, 40 noisy training examples and three classes.

```python
def make_noisy_task(n, rng):
    true_weights = np.random.default_rng(9).normal(size=(20, 3))
    X = rng.normal(size=(n, 20))
    probs = softmax_rows(X @ true_weights)
    y = np.array([rng.choice(3, p=p) for p in probs])        # labels are sampled, so they are noisy
    return X, y


rng = np.random.default_rng(5)
X_fit, y_fit = make_noisy_task(40, rng)
X_val, y_val = make_noisy_task(1000, rng)

params = init_net([20, 64, 3], np.random.default_rng(1))
train_curve, val_curve = [], []
for step in range(600):
    grads = net_backward(params, net_forward(params, X_fit), y_fit)
    params = [(W - 0.1 * gW, b - 0.1 * gb) for (W, b), (gW, gb) in zip(params, grads)]
    if step % 20 == 0:
        train_curve.append(cross_entropy(net_forward(params, X_fit)[-1], y_fit))
        val_curve.append(cross_entropy(net_forward(params, X_val)[-1], y_val))

assert all(a > b for a, b in zip(train_curve, train_curve[1:]))    # training loss falls the whole time
assert train_curve[-1] < 0.01                                      # to essentially zero
best = int(np.argmin(val_curve))
assert best <= 2                                                   # validation loss was best very early
assert val_curve[-1] > val_curve[best] + 0.2                       # and has been getting worse ever since
```

Training loss goes to zero. Validation loss bottoms out near 1.0 within the first few dozen steps and then climbs to 1.3 as the network memorizes the noise in its 40 examples. **Early stopping** means keeping the checkpoint from the best validation step instead of the last one. It costs nothing but a validation pass and a saved copy of the weights.

Note that the rising validation *loss* can coexist with flat validation *accuracy*: the model's wrong answers are becoming more confident, which loss punishes and accuracy does not see. Watch both.

## What else to monitor

Loss curves are the minimum. When training misbehaves, look inside:

- **Gradient norms, per layer.** Norms shrinking toward zero in the early layers mean vanishing gradients. Norms growing without bound mean exploding gradients.
- **Update-to-weight ratio.** The size of one update divided by the size of the weights it changes. A commonly quoted healthy range is around $10^{-3}$. Much smaller and the layer is barely learning. Much larger and it is thrashing.
- **Activation statistics.** The fraction of ReLU units outputting zero for every example in a batch (dead units), or the fraction of tanh or sigmoid units pinned at the extremes (saturated).
- **The model's actual predictions.** Read or view a sample of outputs every so often, and look specifically at the examples with the highest loss. They are usually either the hardest cases or mislabeled data, and both are informative.

```python
grads = net_backward(check_params, net_forward(check_params, X_tiny), y_tiny)
update_ratio = np.linalg.norm(0.1 * grads[0][0]) / np.linalg.norm(check_params[0][0])
assert 1e-3 < update_ratio < 1e-1          # about 0.012 with a learning rate of 0.1 on this network
```

## When the loss is NaN

NaN ("not a number") spreads: once one value is NaN, everything computed from it is too. The usual sources, roughly in order of likelihood:

1. **Learning rate too high**, so the weights overflow. Lower it, add warmup, clip gradients.
2. **`log(0)` or division by zero.** Taking the log of a probability that has underflowed to 0, or dividing by a standard deviation of 0. Use from-logits losses and add a small epsilon to denominators.
3. **Overflow in `exp`.** Use numerically stable softmax and log-sum-exp (see [output layers and loss functions](./backpropagation#output-layers-and-loss-functions)).
4. **Bad input data.** NaN or infinite values in the inputs or labels. Check the data before blaming the model.
5. **Mixed precision.** Half-precision floats overflow at about 65,000. See [Mixed precision](../gpu-performance/mixed-precision).

To locate the source, find the first step and the first layer where a non-finite value appears. Frameworks provide an anomaly-detection mode for this.

## Hyperparameter tuning

Roughly in order of how much they usually matter:

1. Learning rate, and its schedule
2. Model size and architecture
3. Batch size
4. Regularization strength: weight decay, dropout, augmentation
5. Optimizer settings other than the learning rate

Guidelines:

- **Search on a log scale** for anything that spans orders of magnitude: learning rate, weight decay.
- **Prefer random search to grid search.** Usually only one or two hyperparameters matter much. A grid spends most of its trials varying the ones that do not, while random search tries a new value of every hyperparameter on every trial.
- **Go coarse, then fine.** A broad search with short runs, then a narrow one with longer runs around the best region.
- **Change one thing at a time** when diagnosing, and keep a record of every run: configuration, code version, seed, result.
- **Tune on validation data only.** Every look at the test set uses it up (see [Evaluation metrics](../ml/evaluation-metrics#cross-validation)).
- **Check the noise.** Run the same configuration with a few different seeds. If two configurations differ by less than the seed-to-seed variation, you have not found a difference.

## A debugging recipe

When a model is not working, resist the urge to change five things at once. Work through the stages in order, and do not move on until the current one is solid.

1. **Start simple.** A small, standard architecture, default optimizer settings (Adam at around $3 \times 10^{-4}$ is a common starting point), no regularization, no augmentation, a fixed random seed.
2. **Verify the data.** Look at what actually enters the model.
3. **Verify the loss at initialization.**
4. **Overfit one tiny batch.** Do not continue until this works.
5. **Overfit the training set.** With a model large enough, training loss should go low. If it will not, you have an optimization or capacity problem.
6. **Then regularize.** Only now add dropout, weight decay, augmentation and early stopping, to close the gap between training and validation.
7. **Then tune.**
8. **Add complexity one piece at a time,** confirming each addition helps before adding the next.

The ordering encodes the main idea of this chapter and the [last](./training-techniques): **first get the model to fit, then get it to generalize.** Regularizing a model that cannot yet fit its training data makes the real problem harder to see.

A short list of bugs that are worth checking for by name, because they are common and silent:

- Evaluating with the model still in training mode (dropout on, batch norm using batch statistics).
- Forgetting to reset the gradients between steps, so they accumulate.
- Applying softmax before a loss function that already applies it.
- Preprocessing the training and inference inputs differently.
- Labels shuffled or offset relative to the inputs.
- Leakage between training and validation data (see [data leakage](../ml/features-and-dimensionality#data-leakage)).
- A parameter that was never registered with the optimizer and so never updates.
- The wrong axis in a `sum`, `mean` or `softmax`, which broadcasting silently accepts.

When a single GPU is no longer enough, the next set of concerns is in [Profiling](../gpu-performance/profiling) and [Parallelism strategies](../distributed-training/parallelism-strategies).

## Optimizers and hyperparameters at scale

The advice so far assumes you can afford to try things: run a learning-rate sweep, train a few seeds, look at the curves. For a model that takes weeks on a cluster, you get one attempt. Tuning therefore happens on small models and short runs, and the question becomes whether what you learned there still holds at full size. This section covers two recent ideas about that, one about scaling (µP) and one optimizer (Muon), and then the standard machinery for spending a search budget well. [Adam and AdamW](./training-techniques#adam), [initialization](./training-techniques#initialization) and [schedules](#learning-rate-schedules) are taken as known.

Bayesian optimization, with expected improvement derived, is in [Gaussian processes and Bayesian optimization](../ml/gaussian-processes#bayesian-optimization).

### Why tuned hyperparameters do not transfer across width

Take a network, tune its learning rate, then make every layer four times wider and reuse that rate. Under the usual setup (weights drawn with variance $1/\text{fan-in}$, one global learning rate, called the **standard parameterization** or SP), this tends to fail. The initialization rules keep activations at a sensible scale *at initialization* for any width. They say nothing about how far one optimizer step moves them, and that does depend on width.

A two-layer network $f(\mathbf{x}) = \mathbf{v}^{\top}\operatorname{relu}(W\mathbf{x})$ with $n$ hidden units shows the effect. One SGD step changes $\mathbf{v}$ by $-\eta \cdot \text{error} \cdot \mathbf{h}$, where $\mathbf{h}$ is the hidden activation vector, so the output moves by about $\eta \cdot \text{error} \cdot \lVert\mathbf{h}\rVert^2$. That squared norm is a sum over $n$ units, each of order 1, so **the output change grows in proportion to the width**. A learning rate that was right at width 256 is 16 times too aggressive at width 4,096. The obvious repair, shrinking the rate like $1/n$, steadies the output but starves the first layer: its update is already small (each $v_i$ is of size $1/\sqrt{n}$) and now shrinks further, so in the wide limit the hidden features stop moving and the network behaves like a linear model on fixed random features. Yang and Hu showed that this is general: neither the standard nor the "neural tangent" parameterization has an infinite-width limit that learns features.

### µP: scale each layer so that every layer keeps learning

The **maximal update parameterization** (µP, written muP in code), from Greg Yang and coauthors' *Tensor Programs* papers, asks for a rule for initialization scales and per-layer learning rates under which, as width grows, every layer's activations change by an amount of order 1 per step: not blowing up and not vanishing. "Maximal" refers to every layer being updated as much as it can be without instability.

What changes relative to SP, for SGD, as given in the µP paper's summary table (stated as proportionalities, so only the way quantities scale with width is fixed, and the constants are the hyperparameters you tune):

| Layer | Init variance | SGD learning rate |
|---|---|---|
| Input weights and biases | $1/\text{fan-in}$ (as SP) | $\times\ \text{fan-out}$ |
| Hidden weights | $1/\text{fan-in}$ (as SP) | unchanged |
| Output weights | $1/\text{fan-in}^2$ (SP: $1/\text{fan-in}$) | $\times\ 1/\text{fan-in}$ |

The output layer is the main difference: it starts smaller and learns more slowly as the network widens, which cancels the sum-over-$n$ growth above. The input layer learns faster, so features keep moving. For Adam the table differs (hidden and output learning rates scale like $1/\text{fan-in}$, the input rate is unchanged), because Adam's normalization already removes the gradient's scale. In transformers, µP also divides attention logits by the head dimension $d$ instead of $\sqrt{d}$. In practice people use a library that applies these rules relative to a chosen base width.

The experiment below applies the SGD rules to the two-layer network and measures one step.

```python
def one_step_changes(width, scheme, base_lr=0.02, d_in=16, batch=8, seed=0):
    """Two-layer net f(x) = v . relu(W x). Take ONE SGD step on squared loss and return
    (mean |change in output|, mean |change in one hidden pre-activation|). O(batch * width * d_in)."""
    step_rng = np.random.default_rng(seed)
    X = step_rng.normal(size=(batch, d_in))
    y = step_rng.choice([-1.0, 1.0], size=batch)
    W = step_rng.normal(size=(width, d_in)) / np.sqrt(d_in)   # input layer: variance 1 / fan_in in every scheme
    if scheme == "mup":
        v = step_rng.normal(size=width) / width               # output layer: variance 1 / fan_in^2
        lr_in, lr_out = base_lr * width, base_lr / width      # input lr * fan_out, output lr / fan_in
    else:
        v = step_rng.normal(size=width) / np.sqrt(width)      # output layer: variance 1 / fan_in
        lr = base_lr / width if scheme == "sp_lr_over_width" else base_lr
        lr_in, lr_out = lr, lr
    H = X @ W.T                                               # hidden pre-activations, batch x width
    A = np.maximum(H, 0.0)
    err = A @ v - y                                           # dLoss/df for loss = mean of 0.5 * (f - y)^2
    grad_v = A.T @ err / batch
    grad_W = ((err[:, None] * (H > 0)) * v).T @ X / batch
    W_new, v_new = W - lr_in * grad_W, v - lr_out * grad_v
    H_new = X @ W_new.T
    d_out = np.abs(np.maximum(H_new, 0.0) @ v_new - A @ v).mean()
    d_hidden = np.abs(H_new - H).mean()
    return d_out, d_hidden

def coordinate_check(scheme, widths=(256, 1024, 4096)):
    """Average the one-step changes over 10 seeds at each width."""
    return np.array([np.mean([one_step_changes(w, scheme, seed=s) for s in range(10)], axis=0) for w in widths])

sp, sp_small, mup = (coordinate_check(s) for s in ("sp", "sp_lr_over_width", "mup"))

# Standard parameterization, fixed learning rate: 4x the width gives about 4x the output change.
assert 3.0 < sp[1, 0] / sp[0, 0] < 5.5 and 3.0 < sp[2, 0] / sp[1, 0] < 5.5
# Dividing the learning rate by the width steadies the output but freezes the features.
assert 0.7 < sp_small[2, 0] / sp_small[0, 0] < 1.4
assert sp_small[2, 1] < sp_small[0, 1] / 30
# muP: output change AND hidden change are flat across a 16x range of widths.
assert np.all(np.abs(mup / mup[0] - 1.0) < 0.15)
```

**The payoff.** Because the per-step behaviour no longer depends on width, the best hyperparameters barely move with it. Yang and coauthors call the resulting workflow *µTransfer*: put the model in µP, tune a narrow version, and reuse the settings on the wide one. They report that in SP the best learning rate shifted by about a factor of ten between widths 256 and 8,192 and that wide SP models could diverge at a rate tuned on a small one, while in µP the optimum (and the best initialization scale and schedule) stayed put. Their headline results were tuning a 13-million-parameter proxy to beat published BERT-large numbers, and tuning a 40-million-parameter proxy for a 6.7-billion-parameter GPT-3 variant at about 7% of the cost of one pretraining run.

**The coordinate check.** The test that an implementation is right is the experiment above on your real model: for several widths, run a few training steps and record the average size of the entries of each layer's activations. Plotted against width, every curve should be flat. A curve that climbs or decays with width means some layer's scaling is wrong. The reference library's advice is to do this with a learning rate *larger* than you would train with, so that a blow-up is not hidden by tiny updates.

**Limits.** The theory is a statement about *width*. The authors report that the settings also transferred across depth, batch size and sequence length in the ranges they tried, but describe that as empirical, and list regularization (dropout, weight decay) as something that does not transfer, since the right amount depends on model size and data. The guarantee is also about the large-width limit: a proxy that is too narrow is not yet in the regime where the theory applies. Treat µP as a way to make a learning-rate sweep on a small model informative, and still confirm with a short run at full size.

### Muon: orthogonalized updates for weight matrices

[Adam](../math/optimization#adaptive-learning-rates-adagrad-rmsprop-adam) treats a weight matrix as a bag of unrelated numbers and rescales each one. **Muon** (Keller Jordan and collaborators, 2024) uses the fact that a hidden-layer weight is a *matrix* that acts on vectors. Its update has two steps:

1. Compute the usual (Nesterov) momentum matrix $M$ from the gradients.
2. Replace $M$ by the nearest **semi-orthogonal** matrix. If $M = U\Sigma V^{\top}$ is its [SVD](../math/linear-algebra#the-singular-value-decomposition), that matrix is $UV^{\top}$: the same singular directions with every singular value set to 1. Step by $-\eta\,UV^{\top}$.

**Why this is a sensible direction.** Steepest descent means: among all steps of a given size, take the one that lowers the linearized loss the most. The answer depends on how "size" is measured. Measured entry by entry with the Frobenius norm, it is the ordinary gradient direction. For a matrix, a more relevant size is the **spectral norm** $\lVert\Delta W\rVert_2$, the largest singular value, because it bounds how much the layer's output can change: $\lVert\Delta W\mathbf{x}\rVert \le \lVert\Delta W\rVert_2\lVert\mathbf{x}\rVert$. Maximizing $\langle G, X\rangle$ over matrices with $\lVert X\rVert_2 \le 1$ gives $X = UV^{\top}$, since $\langle G, X\rangle = \sum_i \sigma_i\,\mathbf{u}_i^{\top}X\mathbf{v}_i \le \sum_i \sigma_i$ with equality there. So Muon without momentum is steepest descent under the spectral norm (up to a dimension-dependent scale factor), in the same way that Adam with its averaging switched off is sign descent, which is steepest descent under the largest-entry norm. Jordan's stated motivation is an observation, from inspecting transformer training, that momentum and Adam updates for weight matrices are close to low rank: a few directions dominate. Orthogonalizing gives the many small directions the same step size as the dominant ones. That this is why it helps is his conjecture, not an established result.

**Doing it cheaply.** An SVD per layer per step is too slow. Muon instead applies a **Newton-Schulz iteration**, a polynomial in the matrix that needs only matrix multiplications. The simplest is the cubic

$$
X_{k+1} = \tfrac32 X_k - \tfrac12 X_k X_k^{\top} X_k , \qquad X_0 = M / \lVert M \rVert_F .
$$

An odd polynomial of a matrix leaves $U$ and $V$ alone and applies the scalar polynomial to each singular value: here $\sigma \mapsto 1.5\sigma - 0.5\sigma^3$, which has a fixed point at 1 and pushes any value in $(0, \sqrt3)$ toward it. The normalization guarantees every singular value starts in $(0, 1]$. Small singular values grow by only about 1.5 times per step, so the cubic can need many steps. Muon uses a degree-five polynomial with coefficients tuned to rise much faster near zero, runs it for five steps, and accepts singular values that land in a band around 1 instead of exactly on it.

```python
def newton_schulz_orthogonalize(G, steps):
    """Cubic Newton-Schulz iteration toward U V^T. O(steps * m * n * min(m, n)); no SVD."""
    X = G / np.linalg.norm(G)                              # Frobenius norm: all singular values now <= 1
    for _ in range(steps):
        X = 1.5 * X - 0.5 * X @ X.T @ X
    return X

def muon_quintic(G, steps=5, coeffs=(3.4445, -4.7750, 2.0315)):
    """The tuned degree-5 iteration from the Muon write-up: fast, but only approximately orthogonal."""
    a, b, c = coeffs
    X = G / np.linalg.norm(G)
    for _ in range(steps):
        S = X @ X.T
        X = a * X + b * S @ X + c * S @ S @ X
    return X

ns_rng = np.random.default_rng(0)
G_small = ns_rng.normal(size=(8, 5))
U_g, s_g, Vt_g = np.linalg.svd(G_small, full_matrices=False)
polar = U_g @ Vt_g                                         # the target: singular values all set to 1
X_ns = newton_schulz_orthogonalize(G_small, steps=20)
assert np.allclose(X_ns, polar, atol=1e-10)                # converges to U V^T
assert np.allclose(X_ns.T @ X_ns, np.eye(5), atol=1e-10)   # semi-orthogonal: orthonormal columns

# Steepest descent under the spectral norm: U V^T has the largest inner product with G among
# matrices of spectral norm <= 1, and that inner product is the sum of G's singular values.
assert np.isclose(np.sum(G_small * polar), s_g.sum())
for _ in range(200):
    candidate = ns_rng.normal(size=(8, 5))
    candidate /= np.linalg.norm(candidate, 2)              # spectral norm exactly 1
    assert np.sum(G_small * candidate) < s_g.sum()
assert np.sum(G_small * G_small / s_g[0]) < s_g.sum()      # the plain gradient direction does worse too

# A 64 x 64 matrix has some tiny singular values. Five cubic steps leave them near zero;
# five steps of the tuned quintic bring every singular value into a band around 1.
G_big = ns_rng.normal(size=(64, 64))
sv_cubic = np.linalg.svd(newton_schulz_orthogonalize(G_big, steps=5), compute_uv=False)
sv_quintic = np.linalg.svd(muon_quintic(G_big), compute_uv=False)
assert sv_cubic.min() < 0.05
assert 0.3 < sv_quintic.min() and sv_quintic.max() < 1.3
```

**Where it applies.** Muon is defined for two-dimensional hidden weights (convolution filters are flattened to matrices). In the reference setups, embeddings, the output layer, and all gains and biases are still trained with AdamW, so "using Muon" in practice means two optimizers with separate learning rates. The extra matrix multiplications are small next to the forward and backward pass. Jordan estimates under 1% additional computation for typical language-model training.

**The state of the evidence.** Muon first drew attention through training-speed competitions: its author reports a new record for reaching 94% accuracy on CIFAR-10 and a 1.35 times speedup on a small-GPT benchmark, with gains persisting up to 1.5 billion parameters. Two later papers from industry groups tested larger scales. Liu and coauthors found that adding weight decay and adjusting the per-layer update scale were needed, then estimated roughly twice the compute efficiency of AdamW in their scaling experiments and trained a mixture-of-experts language model on 5.7 trillion tokens with it. Shah and coauthors report favourable compute-time trade-offs against AdamW for models up to 4 billion parameters, and combine Muon with µP. Be clear about what this does and does not establish. The results are almost all language-model pretraining, reported largely by groups that develop or have adopted the method. Jordan's own write-up lists fine-tuning, reinforcement learning and much larger runs as open questions, and notes that optimizer comparisons are easy to get wrong when the baseline is undertuned. Muon is a credible alternative to AdamW for transformer hidden layers, and the claim should be tested on your own problem with both optimizers tuned.

### Spending a search budget: successive halving and beyond

[Hyperparameter tuning](#hyperparameter-tuning) above gave the basics: the learning rate matters most, sample scale-like quantities on a log scale, and prefer random search to a grid because only a few hyperparameters matter and a grid wastes trials repeating the same values of those few. In numbers: with two hyperparameters and nine trials, a $3 \times 3$ grid tests three distinct learning rates and random search tests nine. And sampling a learning rate uniformly between $10^{-5}$ and $10^{-1}$ puts 90% of the trials above $10^{-2}$, where sampling its logarithm uniformly gives each decade a quarter.

The next gain comes from noticing that **most bad configurations reveal themselves early**. A run whose loss is terrible after one epoch rarely wins after a hundred. This turns tuning into a [bandit problem](../reinforcement-learning/bandits): each configuration is an arm, and pulling it means training it a little longer.

**Successive halving** is the simplest such strategy. Start many configurations on a small budget, rank them by validation loss, keep the best fraction $1/\eta$ (commonly $\eta = 3$), give the survivors $\eta$ times the budget, and repeat until one remains. With 81 configurations, $\eta = 3$ and a first rung of 1 epoch, the rungs train 81, 27, 9, 3 and 1 configurations to 1, 3, 9, 27 and 81 epochs. If runs resume from checkpoints, the total is 297 epochs, against 6,561 to train all 81 in full. The same budget buys random search three full-length runs.

```python
def make_configs(n, cfg_rng):
    """Each configuration has a final loss it approaches and a speed. Both are hidden from the tuner."""
    log_lr = cfg_rng.uniform(-5.0, -1.0, size=n)              # learning rate sampled on a log scale
    final = 0.2 + 0.15 * (log_lr + 3.0) ** 2                  # best final loss near lr = 1e-3
    rate = cfg_rng.uniform(0.1, 0.5, size=n)                  # how quickly a run approaches its final loss
    return final, rate

def observed_loss(final, rate, epochs, noise_rng):
    """Validation loss after `epochs` epochs: exponential approach from 2.3, plus evaluation noise."""
    return final + (2.3 - final) * np.exp(-rate * epochs) + noise_rng.normal(0.0, 0.02, size=np.shape(final))

def successive_halving(final, rate, noise_rng, min_epochs=1, eta=3):
    """Keep the best 1/eta of the configurations at each rung; survivors train eta times longer.
    Returns (winner index, total epochs trained). Runs resume, so a rung costs only its extra epochs.
    O(n log n) bookkeeping; the training cost is the returned epoch count."""
    alive = np.arange(len(final))
    epochs, trained, spent = min_epochs, 0, 0
    while True:
        spent += len(alive) * (epochs - trained)
        trained = epochs
        losses = observed_loss(final[alive], rate[alive], epochs, noise_rng)
        if len(alive) == 1:
            return int(alive[0]), spent
        alive = alive[np.argsort(losses)[:max(1, len(alive) // eta)]]
        epochs *= eta

def test_successive_halving_beats_random_search_at_equal_budget():
    hp_rng = np.random.default_rng(0)
    sh_gap, random_gap = [], []
    for _ in range(200):                                      # 200 independent tuning problems
        final, rate = make_configs(81, hp_rng)
        winner, spent = successive_halving(final, rate, hp_rng)
        assert spent == 297                                   # 81 + 27*2 + 9*6 + 3*18 + 1*54
        sh_gap.append(final[winner] - final.min())
        tried = hp_rng.choice(81, size=spent // 81, replace=False)   # same budget: 3 full 81-epoch runs
        random_gap.append(final[tried].min() - final.min())
    assert np.mean(sh_gap) < 0.02                             # close to the best of all 81 on average
    assert np.mean(random_gap) > 3 * np.mean(sh_gap)          # three random full runs do much worse
    assert np.mean(np.array(sh_gap) < 0.02) > 0.8             # and it is close in most problems, not all

uniform_lrs = np.random.default_rng(1).uniform(1e-5, 1e-1, size=10_000)
log_lrs = 10 ** np.random.default_rng(1).uniform(-5, -1, size=10_000)
assert np.mean(uniform_lrs > 1e-2) > 0.88                     # uniform sampling: 90% in the top decade
assert 0.22 < np.mean(log_lrs > 1e-2) < 0.28                  # log-uniform: a quarter per decade
```

Successive halving has a weakness that the simulation hides only partly: it trusts early rankings. A configuration that starts slowly and finishes best (a small learning rate, a heavily regularized model) is eliminated in the first rung. How aggressive to be is itself unknown, and **Hyperband** hedges by running several successive-halving brackets, from "many configurations, tiny first budget" to "a few configurations, full budget", so that it is never much worse than the best bracket. Its asynchronous variants promote runs as they finish instead of waiting for a whole rung, which suits a cluster.

**Bayesian optimization** attacks the other half of the problem: instead of sampling configurations at random, choose each new one using everything observed so far. It fits a probabilistic model, typically a Gaussian process, to the (configuration, result) pairs, and picks the next trial where the model predicts either a good result or high uncertainty. It pays off when each trial is expensive, the number of hyperparameters is modest, and trials run mostly one after another. With cheap trials or hundreds of parallel workers, random search with early stopping is hard to beat. [Gaussian processes and Bayesian optimization](../ml/gaussian-processes) develops the method in full. **Population-based training** goes one step further and changes hyperparameters during a run: it trains a population in parallel, periodically copies the weights of strong members over weak ones, and perturbs the copies' hyperparameters, which yields a schedule instead of a single setting.

**Report the sensitivity, not only the winner.** A tuned result is one number from a search whose size the reader cannot see. Three habits make it interpretable. Plot final performance against learning rate for each method: a method with a wide flat basin is more useful than one with a slightly lower minimum at a single value, and a best value at the edge of the searched range means the range was too narrow. State the tuning budget, and give every method being compared the same one, since an optimizer compared against a baseline that got a tenth of the tuning will look better than it is. And rerun the final configurations with several seeds and report the spread, because selecting the best of many noisy runs overstates performance even when nothing differs.

## Common traps

- **Trusting a falling loss.** The loss falls with many bugs present. Use tests with known answers.
- **Skipping the tiny-batch test** and launching a long run that fails hours later for a reason you could have found in a minute.
- **Relying on one kind of check.** The overfitting test and the gradient check catch different bugs, as the example above shows.
- **Adding regularization to a model that is underfitting.**
- **Tuning on the test set.**
- **Comparing runs that differ in several ways,** so that you cannot tell which change mattered.
- **Reading meaning into small differences** without measuring the variation across random seeds.
- **Gradient checking in single precision,** or with dropout left on.
- **Ignoring the learning rate when changing the batch size.**
- **"Validation loss below training loss means a bug."** With dropout or augmentation it is expected, since both make the training-time task harder.
- **"More epochs can only help."** Past the best validation point, more training makes the model worse on new data.
- **Reusing a small model's learning rate on a much wider one.** Under the standard parameterization the size of each update changes with width, so the best rate moves. Either re-tune, or use a width-aware parameterization such as µP and confirm it with a coordinate check.
- **Comparing a tuned new optimizer with an untuned baseline.** Give both the same search budget and the same seeds, and compare their whole learning-rate sensitivity curves. Many reported optimizer gains shrink or vanish under that test.

## Explain it simply

Training a neural network is like baking from a recipe you wrote yourself, in an oven with no window. You put the cake in, wait, and all you see is the result. If it comes out badly you cannot tell whether the recipe, the ingredients or the oven was at fault.

So before the real cake, you run small tests where you already know what should happen. **Is the oven at the temperature it claims?** That is checking the starting loss: a model that knows nothing should score exactly as badly as random guessing, and if it does not, something is off before you have begun. **Can you bake one cupcake?** That is overfitting a tiny batch: if the model cannot even memorize eight examples, the big run is hopeless, and you have found that out in a minute. **Do the measuring cups hold what they say?** That is the gradient check: comparing your formula for the slope with a direct measurement of it.

Then, while the real cake bakes, you watch two thermometers. One measures how well the model does on the examples it studies. The other measures how well it does on examples it has never seen. If both stay bad, the model has not learned enough: turn up the heat or use a bigger pan. If the first keeps improving while the second gets worse, the model has started memorizing its examples: take it out of the oven now, which is early stopping.

**The learning rate** is how big a correction you make after each taste. Huge corrections and you swing between too salty and too sweet forever. Tiny corrections and dinner is at midnight. Good cooks start with moderate corrections, make bold ones while the dish is far off, and make finer and finer ones as it gets close. That is a schedule.

## Practice questions

1. Why are neural network bugs harder to find than ordinary software bugs?
2. What loss do you expect from a freshly initialized classifier with 100 classes? What would it mean if you saw 9.0? What about 0.3?
3. Describe the "overfit a tiny batch" test. What does it prove if it passes, and what does it not prove?
4. How does gradient checking work? Why use a centered difference and a relative error?
5. Your training loss decreases very slowly and almost linearly. What is the most likely cause?
6. What is learning-rate warmup, and why is it used?
7. What does gradient clipping do, and which problem does it not solve?
8. Training loss keeps falling while validation loss rises. Name the problem and four remedies.
9. Training loss is stuck at about 2.3 on a 10-class problem. What does that suggest, and what would you check?
10. Your loss becomes NaN after a few hundred steps. List the likely causes.
11. Why is random search usually better than grid search for hyperparameters?
12. Give the order in which you would bring up a new model, from first run to tuning.
13. A two-layer network is trained with SGD under the standard parameterization. You widen the hidden layer from 500 to 8,000 units and keep the learning rate. What happens to the size of the first update to the output, and why is dividing the learning rate by 16 not a full fix?
14. What does Muon do to the momentum matrix of a hidden layer, why is that a steepest-descent direction, and how does it avoid computing an SVD?
15. You run successive halving with 27 configurations, $\eta = 3$ and a first rung of 2 epochs, resuming runs from checkpoints. How many epochs are trained in total, how long does the winner train, and which kind of good configuration is this procedure likely to throw away?

::: details Answers
1. They fail silently. A bug rarely causes a crash. The model still trains and the loss still falls, because gradient descent adapts the remaining correct parts to compensate. The only symptom is worse performance than you would otherwise have had.
2. About $\log 100 \approx 4.6$. A loss of 9.0 means the initial outputs are confidently wrong, pointing to an initialization or input-scaling problem. A loss of 0.3 at initialization means the model already "knows" the answer, which indicates label leakage or a bug in how the loss is computed.
3. Train on a handful of examples with regularization off and confirm the loss goes to nearly zero with 100% accuracy. Passing shows that the data, forward pass, loss, backward pass and optimizer are connected well enough for the model to learn. It does not prove the gradients are exactly right (a partly wrong gradient can still memorize a few points), nor that the model will generalize.
4. Perturb one parameter by $\pm\varepsilon$, compute the loss both times, and take $(L_+ - L_-)/(2\varepsilon)$ as the numerical derivative. Compare with the backpropagated value. The centered difference has error of order $\varepsilon^2$ instead of $\varepsilon$. The relative error is used because gradient magnitudes vary enormously, so an absolute tolerance is meaningless.
5. The learning rate is too low.
6. Starting the learning rate near zero and increasing it linearly to its peak over the first steps. Early gradients are large and unreliable, and adaptive optimizers have poor estimates of gradient statistics at the start, so full-size steps can destabilize training. Warmup is especially important for transformers and large batches.
7. It rescales the gradient when its norm exceeds a threshold, keeping its direction, which prevents a single huge update from wrecking the weights. It handles exploding gradients. It does nothing for vanishing gradients.
8. Overfitting. Remedies: more training data, data augmentation, dropout, weight decay, early stopping, a smaller model.
9. 2.3 is $\log 10$, the loss of uniform guessing, so the model's output does not depend on its input. Check that the inputs are not constant or zeroed, that labels match inputs, that gradients are nonzero and actually reach the weights, that the parameters are registered with the optimizer, and that the learning rate is not zero or absurdly small.
10. A learning rate that is too high, the log of zero or a division by zero, overflow in an exponential, NaN or infinite values in the data, or overflow from reduced precision. Lower the rate, add clipping, use numerically stable loss functions and check the inputs.
11. Typically only a few hyperparameters matter. A grid tests few distinct values of each one, wasting trials on combinations that differ only in unimportant settings. Random search tries a new value of every hyperparameter in every trial, so it explores the important dimensions more thoroughly for the same budget.
12. Start with a simple model and defaults. Inspect the data. Check the initial loss. Overfit a tiny batch. Overfit the full training set. Add regularization to close the validation gap. Tune hyperparameters. Add complexity one piece at a time.
13. The output change after one step is proportional to the squared norm of the hidden activation vector, a sum over hidden units, so it grows by about $8000/500 = 16$ times and the old learning rate is likely unstable. Dividing the rate by 16 restores the output change, but the first layer's update, already small because each output weight is of size $1/\sqrt{n}$, shrinks by another factor of 16. In the wide limit the hidden features barely move and the network stops learning features. µP fixes both at once by scaling the output layer down and the input layer's learning rate up with width.
14. It replaces the momentum matrix $M = U\Sigma V^{\top}$ by (approximately) $UV^{\top}$: the same singular directions with all singular values set to 1. Among all updates whose spectral norm is at most a given size, that is, updates that can change the layer's output by at most a given amount, $-UV^{\top}$ decreases the linearized loss the most. It is computed with a few Newton-Schulz iterations, an odd matrix polynomial that uses only matrix multiplications and pushes every singular value toward 1 while leaving the singular vectors unchanged.
15. Rungs: 27 configurations to 2 epochs, 9 to 6, 3 to 18, 1 to 54. With resuming, the cost is $27 \cdot 2 + 9 \cdot 4 + 3 \cdot 12 + 1 \cdot 36 = 162$ epochs, against $27 \cdot 54 = 1{,}458$ to train all of them fully. The winner trains for 54 epochs. Slow starters are at risk: configurations with a small learning rate or strong regularization that look poor after 2 epochs and would have finished best. Hyperband's extra brackets with larger first budgets exist to protect against that.
:::

## Further reading

- Andrej Karpathy, [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/) (2019). The most widely cited practical guide, and the source of much of the folklore summarized here.
- [Stanford CS231n notes: Neural Networks, Learning and Evaluation](https://cs231n.github.io/neural-networks-3/), on gradient checks, sanity checks, monitoring and hyperparameter search.
- Google Research, [Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook) (CC BY 4.0), a detailed procedure for hyperparameter tuning.
- Goodfellow, Bengio and Courville, [Deep Learning](https://www.deeplearningbook.org/), free online. Chapter 11 (practical methodology).
- [Dive into Deep Learning](https://d2l.ai/), free and open source. [Learning rate scheduling](https://d2l.ai/chapter_optimization/lr-scheduler.html) and [Chapter 19: Hyperparameter Optimization](https://d2l.ai/chapter_hyperparameter-optimization/index.html).
- Bergstra and Bengio, [Random Search for Hyper-Parameter Optimization](https://jmlr.org/papers/v13/bergstra12a.html) (2012).
- Smith, [Cyclical Learning Rates for Training Neural Networks](https://arxiv.org/abs/1506.01186) (2015), which introduced the learning-rate range test.
- Loshchilov and Hutter, [SGDR: Stochastic Gradient Descent with Warm Restarts](https://arxiv.org/abs/1608.03983) (2016), the source of cosine learning-rate decay.
- Pascanu, Mikolov and Bengio, [On the difficulty of training recurrent neural networks](https://arxiv.org/abs/1211.5063) (2013), which introduced gradient norm clipping.
- Yang, Hu and coauthors, [Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer](https://arxiv.org/abs/2203.03466) (arXiv, 2022), the µP and µTransfer paper, with the per-layer scaling table used above. Microsoft Research's [µTransfer blog post](https://www.microsoft.com/en-us/research/blog/%C2%B5transfer-a-technique-for-hyperparameter-tuning-of-enormous-neural-networks) is a shorter account, and the [`mup` package](https://github.com/microsoft/mup) README describes the coordinate check.
- Yang and Hu, [Feature Learning in Infinite-Width Neural Networks](https://arxiv.org/abs/2011.14522) (ICML 2021), which shows that the standard and neural-tangent parameterizations do not learn features in the infinite-width limit.
- Keller Jordan and coauthors, [Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/) (blog, 2024), the original description, with the author's own list of open questions.
- Jeremy Bernstein, [Deriving Muon](https://jeremybernste.in/writing/deriving-muon) (blog), and Bernstein and Newhouse, [Old Optimizer, New Norm: An Anthology](https://arxiv.org/abs/2409.20325) (arXiv, 2024): optimizers as steepest descent under different norms.
- Liu, Su and coauthors, [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982) (arXiv, 2025), and Shah and coauthors, [Practical Efficiency of Muon for Pretraining](https://arxiv.org/abs/2505.02222) (arXiv, 2025): the larger-scale evidence discussed above.
- Li, Jamieson, DeSalvo, Rostamizadeh and Talwalkar, [Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization](https://jmlr.org/papers/v18/16-558.html) (JMLR, 2018), which also explains successive halving.
- Jaderberg and coauthors, [Population Based Training of Neural Networks](https://arxiv.org/abs/1711.09846) (arXiv, 2017).
