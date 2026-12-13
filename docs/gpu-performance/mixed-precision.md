---
title: "Mixed precision and numerics"
description: "How FP32, FP16, BF16 and FP8 represent numbers, why reduced precision is faster, where it breaks, and how loss scaling and FP32 master weights fix it."
---

# Mixed precision and numerics

**Mixed precision** training does most arithmetic in 16-bit (or 8-bit) floating point for speed and memory savings while keeping a 32-bit master copy of the weights for accuracy. This chapter explains FP32, FP16, BF16 and FP8 and the loss scaling that keeps small gradients from vanishing.

## Where this fits

[GPU architecture and the memory hierarchy](./gpu-architecture) showed that tensor cores reach their peak only on reduced-precision data, and [The roofline model](./roofline-model) showed that memory-bound operations speed up in proportion to the bytes they stop moving. Both point the same way: use fewer bits per number. This chapter is about doing that without breaking training. It covers what the bits mean, the two distinct ways a narrow format can fail, and the standard recipe (FP32 master weights, autocasting, loss scaling) that makes 16-bit training reliable.

It connects to optimizer behaviour in [Optimizers, initialization, normalization and regularization](../deep-learning/training-techniques), to diagnosing NaNs in [Training in practice and debugging](../deep-learning/training-and-debugging), and to the related but different topic of integer [Quantization methods](../inference-serving/quantization) for inference.

## How a float stores a number

A binary floating-point number has three fields: a sign bit $s$, an exponent field of $E$ bits and a fraction (mantissa) field of $M$ bits. A normal value is

$$
x = (-1)^s \times 1.f \times 2^{\,e - \text{bias}}, \qquad \text{bias} = 2^{E-1} - 1 .
$$

Think of it as scientific notation in base 2. The two fields control two different things:

- **Exponent bits set the range**: how large and how small a magnitude can be before it overflows to infinity or underflows to zero.
- **Fraction bits set the resolution**: how many significant digits survive. The gap between 1 and the next representable number is $2^{-M}$, called machine epsilon. Spacing is relative: at magnitude $2^k$ the gap between neighbours is $2^{k-M}$.

| Format | Bits (sign / exp / frac) | Largest finite value | Epsilon near 1 |
|---|---|---|---|
| FP32 | 1 / 8 / 23 | about $3.4 \times 10^{38}$ | $2^{-23} \approx 1.2 \times 10^{-7}$ |
| FP16 (half) | 1 / 5 / 10 | 65,504 | $2^{-10} \approx 9.8 \times 10^{-4}$ |
| BF16 (bfloat16) | 1 / 8 / 7 | about $3.4 \times 10^{38}$ | $2^{-7} \approx 7.8 \times 10^{-3}$ |
| FP8 E4M3 | 1 / 4 / 3 | 448 | $2^{-3}$ |
| FP8 E5M2 | 1 / 5 / 2 | 57,344 | $2^{-2}$ |

The design difference between the two 16-bit formats is the whole story of this chapter:

- **FP16** spends its bits on resolution (about 3 decimal digits) and has a narrow range. Its smallest normal value is $2^{-14} \approx 6.1 \times 10^{-5}$ and its smallest subnormal is $2^{-24} \approx 6.0 \times 10^{-8}$. Anything smaller is zero.
- **BF16** is FP32 with the low 16 fraction bits removed. It keeps FP32's full range and has coarser resolution (between 2 and 3 decimal digits).

FP16 tends to fail on range. BF16 tends to fail on resolution.

NumPy has a real `float16`, so FP16 behaviour can be observed directly.

```python
import numpy as np
import warnings

warnings.simplefilter("ignore", RuntimeWarning)       # overflow below is intentional

f16 = np.float16

assert np.finfo(np.float16).max == 65504.0
assert np.isinf(f16(70000.0))                          # overflow: beyond the range
assert f16(1e-8) == 0.0                                # underflow: too small to represent
assert f16(6e-8) != 0.0                                # just above the smallest subnormal

assert f16(1.0) + f16(1e-4) == f16(1.0)                # resolution: lost next to 1
assert f16(2048.0) + f16(1.0) == f16(2048.0)           # spacing at 2048 is 2
assert np.float32(2048.0) + np.float32(1.0) == 2049.0  # FP32 has plenty of room
```

NumPy has no BF16 type, but BF16 is simple to emulate: take an FP32 value and round away its low 16 bits.

```python
def to_bf16(x):
    """Round float32 values to the nearest bfloat16 (ties to even), returned as float32."""
    bits = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    bits = bits + 0x7FFF + ((bits >> 16) & 1)          # round to nearest, ties to even
    return (bits & 0xFFFF0000).astype(np.uint32).view(np.float32)

assert to_bf16(1.0) == 1.0
assert abs(float(to_bf16(1e30)) / 1e30 - 1) < 2**-8  # huge values survive, to about 2 digits
assert to_bf16(1e-30) != 0.0                           # so do tiny ones: FP32's range
assert np.isinf(f16(1e30)) and f16(1e-30) == 0.0       # FP16 loses both

assert to_bf16(np.float32(1.0) + np.float32(0.001)) == 1.0    # but resolution is coarse
assert to_bf16(257.0) == 256.0                         # spacing at 256 is already 2
assert f16(257.0) == 257.0                             # FP16 resolves this easily
```

## Why fewer bits are faster

Three separate benefits, each tied to an earlier chapter:

1. **Tensor cores.** Matrix multiplies and convolutions in FP16 or BF16 run on tensor cores. The A100 datasheet lists 312 TFLOPS for these formats against 19.5 TFLOPS for FP32 on the general units.
2. **Bandwidth.** A memory-bound operation moves half as many bytes and takes about half the time.
3. **Capacity.** Activations stored for the backward pass take half the memory, allowing a larger batch or model. Larger batches in turn raise arithmetic intensity.

There is a middle option on NVIDIA hardware called TF32: tensor cores accept FP32 inputs but round the fraction to 10 bits internally. Data stays FP32 in memory, so only the first benefit applies.

## Failure mode 1: range

In FP16, gradients are the usual casualty. Late in training, or deep in a network, individual gradient values are commonly very small. Any value below about $6 \times 10^{-8}$ becomes exactly zero, and the parameters behind it stop learning without any error being raised. At the other end, a large activation or an intermediate product above 65,504 becomes infinity, and the next subtraction or multiplication by zero turns it into NaN.

```python
tiny_grad = 1e-9
assert f16(tiny_grad) == 0.0          # this gradient is silently lost in FP16

a = f16(300.0)
assert np.isinf(a * a)                # 90,000 does not fit
assert np.isnan(a * a - a * a)        # inf - inf = NaN
```

### Loss scaling

The fix for underflow uses the chain rule. Every gradient in the network is the derivative of the loss, so multiplying the loss by a constant $S$ multiplies every gradient by $S$:

$$
\frac{\partial (S \cdot L)}{\partial w} = S \cdot \frac{\partial L}{\partial w}.
$$

Choose a large $S$, and the whole backward pass runs on values shifted up into FP16's representable range. Before the optimizer uses the gradients, convert them to FP32 and divide by $S$. The result is the true gradient, computed without underflow.

```python
S = 65536.0                                            # 2**16

scaled = f16(tiny_grad * S)                            # what FP16 backprop carries
assert scaled != 0.0
recovered = np.float32(scaled) / np.float32(S)         # unscale in FP32
assert abs(recovered - tiny_grad) / tiny_grad < 1e-3   # the gradient survived
```

Using a power of two for $S$ means scaling changes only the exponent, so it introduces no rounding error of its own.

How large should $S$ be? As large as possible without making the largest gradient overflow. Since that changes during training, the scale is adjusted dynamically:

- If any gradient is infinite or NaN after the backward pass, the scale was too high. **Skip this optimizer step** and reduce the scale.
- If many consecutive steps have been clean, cautiously increase it.

PyTorch's `GradScaler` does exactly this, starting at $2^{16}$, halving on overflow, and doubling after 2,000 consecutive clean steps (its documented defaults).

```python
class ToyGradScaler:
    """The dynamic loss-scale rule, without the framework."""

    def __init__(self, init_scale=2.0**16, growth=2.0, backoff=0.5, growth_interval=2000):
        self.scale = init_scale
        self.growth, self.backoff, self.growth_interval = growth, backoff, growth_interval
        self.clean_steps = 0

    def step(self, scaled_grads_fp16):
        """Return unscaled FP32 gradients, or None if the step must be skipped."""
        if not np.all(np.isfinite(scaled_grads_fp16)):
            self.scale *= self.backoff
            self.clean_steps = 0
            return None
        self.clean_steps += 1
        grads = scaled_grads_fp16.astype(np.float32) / np.float32(self.scale)
        if self.clean_steps == self.growth_interval:
            self.scale *= self.growth
            self.clean_steps = 0
        return grads

def backward_fp16(true_grads, scale):
    """Stand-in for an FP16 backward pass on a scaled loss."""
    return (np.asarray(true_grads, dtype=np.float64) * scale).astype(np.float16)

scaler = ToyGradScaler(growth_interval=3)
true = [1e-9, 2.0]                                     # 2.0 * 65536 overflows FP16

assert scaler.step(backward_fp16(true, scaler.scale)) is None      # overflow: skip, halve
assert scaler.scale == 2.0**15
g = scaler.step(backward_fp16(true, scaler.scale))                 # 2.0 * 32768 = 65536 still overflows
assert g is None and scaler.scale == 2.0**14
g = scaler.step(backward_fp16(true, scaler.scale))                 # now both values fit
assert g is not None and abs(g[1] - 2.0) < 1e-3 and g[0] > 0
```

The example also shows the limit of the technique. One scale must serve every gradient in the model. If the ratio between the largest and smallest gradients that matter exceeds what FP16 can span, no single $S$ saves both ends.

## Failure mode 2: resolution

The second failure has nothing to do with gradients being too small in absolute terms. It is about adding a small number to a large one. A weight update is $w \leftarrow w - \eta g$, and $\eta g$ is typically thousands of times smaller than $w$. In a 16-bit format, a number that is small relative to $w$ is rounded away completely: the sum is exactly the old $w$. This is called **absorption**.

```python
w16, w32 = f16(1.0), np.float32(1.0)
update = 1e-4                                          # representable in both formats

for _ in range(1000):
    w16 = f16(w16 + f16(update))
    w32 = np.float32(w32 + np.float32(update))

assert w16 == 1.0                                      # a thousand updates, no change at all
assert abs(w32 - 1.1) < 1e-4                           # FP32 accumulates them correctly
```

The update here is perfectly representable in FP16. Loss scaling would not help. What fails is the addition.

### FP32 master weights

The fix is to keep the authoritative copy of the weights, and the optimizer's state, in FP32. Each step:

1. Cast the FP32 weights down to 16 bits for the forward and backward pass.
2. Compute gradients in 16 bits (with loss scaling if FP16).
3. Convert gradients to FP32 and apply the update to the FP32 master weights.

Small updates accumulate in the FP32 copy until they are large enough to change the 16-bit view. This is why "mixed" precision is the right name: the expensive tensor math runs in 16 bits and the delicate bookkeeping stays in 32. It is also why the memory accounting in [Data parallelism, FSDP and ZeRO](../distributed-training/data-parallel-and-fsdp) counts FP32 optimizer state alongside 16-bit working copies.

## The recipe in a framework

Frameworks package the recipe as **autocasting** plus a gradient scaler. Autocast runs each operation in the narrow type when that is known to be safe (matrix multiplies, convolutions) and keeps numerically sensitive ones in FP32 (losses, some reductions and normalizations).

```python-norun
# Not run here: requires PyTorch and a GPU.
scaler = torch.amp.GradScaler("cuda")

for x, y in loader:
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        loss = loss_fn(model(x), y)          # forward pass in mixed precision
    scaler.scale(loss).backward()            # backward on the scaled loss
    scaler.unscale_(optimizer)               # gradients back to true magnitudes
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)                   # skipped if gradients contain inf or NaN
    scaler.update()                          # adjust the scale
```

Note the order: unscale before clipping, otherwise the clip threshold is compared against gradients that are $S$ times too large.

With `dtype=torch.bfloat16` the scaler is normally unnecessary, because BF16 has FP32's exponent range and gradients do not underflow. That simplicity is a major reason BF16 became the usual choice for training large transformers on hardware that supports it. The price is resolution: sums over many terms and other precision-sensitive steps need more care, and master weights in FP32 remain essential.

## FP8

Eight-bit floating point pushes the same trade further. Two encodings are in use, differing in how the seven non-sign bits are split: E4M3 (more resolution, maximum 448) and E5M2 (more range, maximum 57,344). With only a handful of fraction bits and a small range, FP8 tensors need a scale factor per tensor to place their values in the representable window, which makes FP8 closer in practice to the quantization schemes in [Quantization methods](../inference-serving/quantization) than to a drop-in data type. The paper that proposed these formats suggests E4M3 for weights and activations and E5M2 for gradients, which need more range.

## Numerically fragile spots

Reduced precision exposes weak points that FP32 hides. The common ones:

**Exponentials.** $e^{12} \approx 163{,}000$ already overflows FP16. Softmax and log-sum-exp must subtract the maximum first, so the largest exponent is $e^0 = 1$.

```python
def logsumexp_naive(x):
    return np.log(np.sum(np.exp(x)))

def logsumexp_stable(x):
    m = np.max(x)
    return m + np.log(np.sum(np.exp(x - m)))

logits = np.array([12.0, 11.0, 10.0], dtype=np.float16)
assert np.isinf(logsumexp_naive(logits))               # exp(12) overflows FP16
assert abs(float(logsumexp_stable(logits)) - 12.4076) < 1e-2
```

**Small epsilons.** A constant such as $10^{-8}$, a common default in Adam's denominator and in normalization layers, is exactly zero in FP16. If the quantity it protects is also zero, the result is a division by zero. Keeping optimizer state in FP32 avoids the Adam case. For layers computed in FP16, use a larger epsilon.

```python
assert f16(1e-8) == 0.0
assert f16(1e-5) != 0.0
```

**Mask constants.** Attention masks often add a large negative number to disallowed positions. A constant like $-10^{9}$ becomes $-\infty$ in FP16, and a row that is entirely masked then produces NaN. Use the data type's own most negative finite value, or handle fully masked rows explicitly.

**Long sums.** Adding many small terms into a growing total loses the small terms once the total is large (absorption again). Accumulate reductions such as means, variances and losses in FP32.

```python
terms = np.full(10_000, 0.01, dtype=np.float16)
acc16 = f16(0.0)
for t in terms:
    acc16 = f16(acc16 + t)
assert acc16 < 40                                      # stalls far short of the true sum of 100
assert abs(float(np.sum(terms, dtype=np.float32)) - 100.0) < 0.1
```

When training produces NaN under mixed precision, the diagnostic order is: find the first operation whose output is non-finite, check whether its input was merely large (range) or whether a subtraction of infinities occurred, and try running that one operation in FP32.

## Common traps

- **Thinking FP16 and BF16 are interchangeable.** They are both 16 bits and fail in opposite ways. FP16 needs loss scaling. BF16 does not, but has less resolution.
- **Clipping before unscaling.** The gradient norm is inflated by the loss scale.
- **Updating weights in 16 bits.** Updates are absorbed and training stalls with no error.
- **FP32-sized epsilons and mask constants.** $10^{-8}$ is zero and $-10^{9}$ is $-\infty$ in FP16.
- **Treating skipped steps as failures.** Occasional skipped steps are the scaler working. A scale that keeps collapsing toward zero is the sign of a real instability.
- **Expecting a 16x speedup.** The tensor-core ratio applies to compute-bound matrix multiplies. Memory-bound operations gain about 2x and overhead-bound code gains nothing.
- **Confusing mixed precision with quantization.** Mixed precision keeps floating-point semantics during training. Quantization maps to integers or very small formats with explicit scale factors, usually for inference.

## Explain it simply

Writing numbers with fewer digits makes arithmetic faster and lets you fit more on the page, but you lose something. A 16-bit number is like a ruler that is either short with fine markings or long with coarse ones. The first kind (FP16) cannot measure very large or very tiny things at all: tiny ones read as zero. The second kind (BF16) can measure almost any size, but only roughly. Training a network needs both: it produces some extremely tiny numbers, and it nudges big numbers by very small amounts. So we do the heavy number crunching with the cheap ruler and keep the important running totals, the model's actual weights, on a precise one. For the short ruler we also use a trick: magnify everything before measuring so the tiny values land on the markings, then shrink the result back afterwards.

## Practice questions

1. What do the exponent bits and the fraction bits of a floating-point format each control?
2. FP16 and BF16 both use 16 bits. How do their layouts differ and what is the practical consequence of each choice?
3. In FP16, what are `70000`, `1e-8` and `2048 + 1`? Explain each result.
4. Give three separate reasons 16-bit computation is faster or cheaper on a GPU.
5. Why does multiplying the loss by $S$ scale every gradient by $S$? Why is $S$ chosen as a power of two?
6. Describe the dynamic loss scaling rule. Why is the optimizer step skipped when a gradient is infinite?
7. A weight of 1.0 receives 1,000 updates of $10^{-4}$ in FP16 and does not move. Would loss scaling fix this? What does?
8. Why does BF16 training usually not need a gradient scaler?
9. Why must gradient clipping come after unscaling?
10. Name three places where FP32-era constants or formulas break in FP16 and how to fix each.

::: details Answers
1. Exponent bits set the range of magnitudes (overflow and underflow limits). Fraction bits set the resolution, the relative spacing between neighbouring values.
2. FP16 is 1 sign, 5 exponent, 10 fraction: good resolution, narrow range (max 65,504, underflow below about $6 \times 10^{-8}$). BF16 is 1 sign, 8 exponent, 7 fraction: FP32's range with coarse resolution. FP16 overflows and underflows easily, BF16 rounds more aggressively.
3. `inf` (above the maximum of 65,504), `0` (below the smallest subnormal), and `2048` (the spacing between FP16 values at 2048 is 2, so 2049 is not representable and the tie rounds to even).
4. Tensor cores run matrix multiplies in 16-bit formats at a much higher peak rate. Memory-bound operations move half the bytes. Activations and working copies take half the memory, allowing larger batches.
5. By linearity of differentiation, $\partial(SL)/\partial w = S\,\partial L/\partial w$ for every parameter. A power of two changes only the exponent field, so scaling and unscaling add no rounding error.
6. Start with a large scale. If any gradient is non-finite, skip the step and multiply the scale by a backoff factor (one half). After a fixed number of consecutive clean steps, multiply it by a growth factor (two). The step is skipped because an infinite or NaN gradient carries no usable information and would corrupt the weights.
7. No. The update is representable. The failure is absorption when adding it to a much larger weight. The fix is FP32 master weights (and FP32 optimizer state), with 16-bit copies used only for the forward and backward passes.
8. BF16 has the same 8-bit exponent as FP32, so small gradients do not underflow. Its weakness is resolution, which scaling does not address.
9. The gradients held after `backward` are $S$ times the true ones. Clipping them against a fixed threshold would clip almost everything. Unscaling first restores true magnitudes.
10. Adam or normalization epsilon of $10^{-8}$ is zero: use a larger value or compute in FP32. Attention mask constants like $-10^9$ become $-\infty$ and can give NaN: use the type's finite minimum and handle fully masked rows. Naive softmax or log-sum-exp overflows at modest logits: subtract the maximum first. Also acceptable: long sums that stall, fixed by accumulating in FP32.
:::

## Further reading

- Paulius Micikevicius and coauthors, [Mixed Precision Training](https://arxiv.org/abs/1710.03740). The paper that introduced FP32 master weights and loss scaling for FP16 training.
- [PyTorch documentation: Automatic Mixed Precision](https://pytorch.org/docs/stable/amp.html) and the [AMP examples](https://pytorch.org/docs/stable/notes/amp_examples.html). `autocast`, `GradScaler` and its defaults, and which operations run in which type.
- [NVIDIA: Train With Mixed Precision](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html). Official guide covering tensor cores, loss scaling and practical advice.
- Paulius Micikevicius and coauthors, [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433). Defines E4M3 and E5M2 and reports their use for training and inference.
- Dhiraj Kalamkar and coauthors, [A Study of BFLOAT16 for Deep Learning Training](https://arxiv.org/abs/1905.12322). Evidence that BF16 trains without loss scaling.
- David Goldberg, [What Every Computer Scientist Should Know About Floating-Point Arithmetic](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html). The classic reference on rounding, cancellation and representable ranges.
