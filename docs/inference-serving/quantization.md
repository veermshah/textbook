---
title: "Quantization methods"
description: "How LLM quantization works: integer and FP8 grids, weight-only versus weight-and-activation schemes, GPTQ and AWQ, and what each choice buys at serving time."
reviewed: "2026-12-12"
---

# Quantization methods

**Quantization** stores a model's weights (and sometimes activations) in fewer bits, such as 8 or 4 instead of 16, to cut memory and speed up inference. This chapter covers integer and FP8 formats and methods such as GPTQ and AWQ that keep accuracy loss small.

## Where this fits

[Prefill, decode and the KV cache](./prefill-and-decode) showed that a decode step at small batch is limited by how many bytes of weights must be read from memory, and that the number of requests a device can hold is limited by what is left after the weights. **Quantization** attacks both: store each number in fewer bits. Fewer bytes to read means faster decode steps. Fewer bytes of weights means the model fits on a smaller device or leaves more room for the KV cache.

The price is accuracy. A model trained in 16-bit or 32-bit floats does not compute the same function once its numbers are rounded to 16 levels. This chapter explains how the rounding is done, why some methods lose much less accuracy than others at the same bit width, and which serving regimes each scheme helps. [Inference](../llms/inference) introduces the idea. The cost of a weight in memory comes from [Transformers in detail](../llms/transformers), and QLoRA in [Fine-tuning](../llms/fine-tuning) shows quantization used during training.

## The basic operation

### Mapping reals to a small grid

Uniform quantization maps a real number $x$ to an integer $q$ with $b$ bits and back:

$$
q = \text{clip}\!\left(\text{round}\!\left(\frac{x}{s}\right) + z,\; q_{\min},\; q_{\max}\right), \qquad \hat{x} = s\,(q - z)
$$

- $s$ is the **scale**: the spacing between adjacent representable values.
- $z$ is the **zero point**: the integer that represents real 0.
- $\hat{x}$ is the dequantized value, the number the model effectively computes with.

Two sources of error are visible in the formula. **Rounding error** is at most $s/2$ per value. **Clipping error** affects values outside the representable range and can be large. A smaller $s$ reduces rounding error but clips more. Choosing $s$ is choosing that trade.

**Symmetric** quantization fixes $z = 0$ and uses a range centered on zero, for example integers $-127..127$ at 8 bits. It suits weights, which are roughly symmetric. **Asymmetric** quantization uses $z \neq 0$ to shift the range, which suits one-sided values such as the outputs of a ReLU.

### Worked example

Quantize the weights $[0.9,\ -0.31,\ 0.05,\ -1.2]$ to 4 bits, symmetric. The integer range is $-7..7$ and the largest magnitude is 1.2, so $s = 1.2 / 7 \approx 0.171$.

| $x$ | $x / s$ | $q$ | $\hat{x} = s q$ | error |
|---|---|---|---|---|
| 0.9 | 5.25 | 5 | 0.857 | 0.043 |
| -0.31 | -1.81 | -2 | -0.343 | 0.033 |
| 0.05 | 0.29 | 0 | 0 | 0.050 |
| -1.2 | -7 | -7 | -1.2 | 0 |

The small weight 0.05 became exactly 0. One large value sets the scale for everything else, so the grid is coarse where most values live. That observation drives most of what follows.

```python
import numpy as np


def quantize(x, bits, scale, zero_point=0):
    qmin, qmax = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    return np.clip(np.round(x / scale) + zero_point, qmin, qmax).astype(np.int32)


def dequantize(q, scale, zero_point=0):
    return scale * (q - zero_point)


def test_worked_example():
    x = np.array([0.9, -0.31, 0.05, -1.2])
    scale = np.max(np.abs(x)) / 7
    q = quantize(x, 4, scale)
    assert q.tolist() == [5, -2, 0, -7]
    assert np.max(np.abs(x - dequantize(q, scale))) <= scale / 2 + 1e-12   # rounding bound
```

### Granularity

The scale does not have to be shared by a whole tensor.

- **Per-tensor**: one scale for the matrix. Cheapest. One outlier row ruins the grid for all rows.
- **Per-channel**: one scale per output row. Standard for weights.
- **Per-group**: one scale for every block of, say, 128 consecutive weights. Common at 4 bits and below. The scales themselves cost storage: with a 16-bit scale and a 16-bit zero point per 128 weights, a "4-bit" scheme really costs $4 + 32/128 = 4.25$ bits per weight.

```python
def rtn(w, bits, per_channel=False):
    """Round to nearest on a symmetric grid. per_channel: one scale per output row."""
    qmax = 2 ** (bits - 1) - 1
    scale = np.max(np.abs(w), axis=1 if per_channel else None, keepdims=True) / qmax
    return dequantize(quantize(w, bits, scale), scale)


def relative_error(a, b):
    return np.mean((a - b) ** 2) / np.mean(a ** 2)


_rng = np.random.default_rng(0)
# A weight matrix whose rows have very different magnitudes, as real layers do.
W = _rng.normal(size=(64, 128)) * _rng.uniform(0.1, 3.0, size=(64, 1))


def test_bits_and_granularity():
    e8 = relative_error(W, rtn(W, 8, per_channel=True))
    e4 = relative_error(W, rtn(W, 4, per_channel=True))
    e3 = relative_error(W, rtn(W, 3, per_channel=True))
    assert e8 < 1e-4 < 1e-2 < e4 < e3                 # error grows fast as bits shrink
    # Each bit removed roughly quadruples the squared error (halving bits doubles the step).
    assert 3 < e3 / e4 < 7
    # Per-channel scales beat one shared scale.
    assert e4 < relative_error(W, rtn(W, 4, per_channel=False)) / 2
```

Each bit removed doubles the step size and so roughly quadruples the squared error. Eight bits is close to lossless for most layers. Four bits is where care is needed.

### Number formats used in serving

| Format | Levels | Notes |
|---|---|---|
| FP16 / BF16 | 16-bit float | The usual unquantized baseline for serving |
| INT8 | 256, evenly spaced | Needs a scale per tensor, channel or group. Wide hardware support |
| FP8 | 256, floating point | Levels are dense near zero and sparse far from it. Two layouts: E4M3 (4 exponent bits, 3 mantissa bits, largest value 448) and E5M2 (5 and 2, more range and less precision) |
| INT4 | 16, evenly spaced | Almost always weight-only, per-group scales |

FP8 is still a quantization scheme: 256 codes per value. Because the codes are floating point, their spacing is proportional to magnitude, which matches the bell-shaped distribution of weights and activations better than an even grid and tolerates outliers without a carefully tuned scale. It needs hardware with native 8-bit float kernels to be fast.

## What gets quantized

The naming convention is W for weight bits and A for activation bits: W4A16 means 4-bit weights with 16-bit activations.

### Weight-only

Only the stored weights are low precision. At run time the kernel expands them to 16-bit floats (on the fly, inside the matrix multiply) and all arithmetic is floating point.

- **Buys**: memory, and memory bandwidth. A 7-billion-parameter model drops from 14 GB at 16 bits to about 3.7 GB at 4.25 bits. In the bandwidth-bound decode regime, a step reads a quarter of the bytes.
- **Does not buy**: arithmetic speed. The multiplications are the same 16-bit float operations, plus the work of unpacking.

So weight-only 4-bit quantization shines for small-batch decode, on-device and single-user inference, and fitting a large model on a small device. At large batch, where the step is compute bound, it can be **slower** than the 16-bit model because the unpacking is added work on the critical path.

### Weights and activations

Both operands of each matrix multiply are low precision (W8A8, or FP8 for both), so the multiply itself runs in a cheaper format.

- **Buys**: arithmetic throughput on hardware with fast 8-bit kernels, plus half the memory of 16-bit. This helps the compute-bound regimes: prefill and large-batch decode.
- **Costs**: activations are harder to quantize than weights. Their range depends on the input, so the scale must be estimated from **calibration data** ahead of time (static quantization) or computed per batch at run time (dynamic quantization, simpler but slower). A few activation channels in transformers have much larger magnitudes than the rest, and an even 8-bit grid sized for those outliers is too coarse for everything else.

### The KV cache

The cache can be stored at lower precision too, for example 8 bits. This doubles the number of tokens that fit and halves the per-sequence memory traffic, at some cost in accuracy that grows with context length.

| Scheme | Memory vs FP16 | Speeds up | Main risk |
|---|---|---|---|
| W8A16 or W4A16 (weight-only) | about 1/2 or 1/4 | Small-batch decode | Slower at large batch. Accuracy at 4 bits and below |
| W8A8 integer | about 1/2 | Prefill, large-batch decode | Activation outliers. Needs calibration |
| FP8 weights and activations | about 1/2 | Prefill, large-batch decode | Needs hardware support |
| Lower-precision KV cache | Cache only | Capacity, long-context decode | Error accumulates over long contexts |

## When the quantization happens

- **Post-training quantization (PTQ)** converts a finished model, using at most a few hundred calibration samples and no gradient training. Almost all LLM serving quantization is PTQ because it takes minutes to hours on one device.
- **Quantization-aware training (QAT)** simulates rounding in the forward pass during training (passing gradients through the rounding as if it were the identity, the straight-through estimator) so the weights adapt to it. It gives the best accuracy at very low bit widths and costs a training run.

The rest of this chapter is about doing PTQ well.

## Why round-to-nearest is not the best you can do

Rounding every weight to its nearest grid point (RTN) minimizes the error in each **weight**. But nobody cares about the weights themselves. What matters is the layer's **output**. For a linear layer with weights $W$ and calibration inputs $X$, the right objective is

$$
\min_{\hat{W} \text{ on the grid}} \; \big\lVert XW^\top - X\hat{W}^\top \big\rVert^2
$$

Two facts make this different from rounding each weight:

- **Inputs are not equally important.** If input channel $j$ is usually large, an error in the weights that multiply it is amplified. If it is usually near zero, errors there barely matter.
- **Errors can cancel.** If two input channels are correlated, rounding one weight up can be compensated by adjusting a weight on the other channel. Independent rounding leaves this cancellation to chance.

GPTQ exploits the second fact, AWQ the first. Both need only a small calibration set and no backpropagation.

### GPTQ: quantize, then compensate

GPTQ (Frantar et al., 2023) descends from Optimal Brain Surgeon, a 1990s method for pruning weights using second-order information. It works on one layer at a time and, within a layer, one column of weights (one input channel) at a time:

1. Compute $H = X^\top X$ from the calibration inputs. This is the Hessian of the layer's squared output error with respect to one row of weights (up to a constant). Entry $H_{jk}$ records how correlated input channels $j$ and $k$ are.
2. Quantize column $j$ by rounding.
3. That rounding introduced an output error. **Adjust all the not-yet-quantized columns** by the amount that best cancels it. The optimal adjustment has a closed form in terms of $H^{-1}$.
4. Move to column $j+1$, which now holds adjusted values, and repeat.

Every weight ends up on the grid, but later weights were nudged before rounding to absorb the errors of earlier ones. The paper's engineering contributions are what make this feasible for billions of weights: quantizing all rows in the same column order so one $H^{-1}$ serves the whole layer, applying updates in blocks, and using a Cholesky factorization of $H^{-1}$ for numerical stability, with a small multiple of the identity added to $H$ (damping).

```python
def make_calibration(n=2048, d=128, seed=1):
    """Inputs with correlated channels and uneven channel magnitudes."""
    rng = np.random.default_rng(seed)
    mix = rng.normal(size=(d, d)) / np.sqrt(d)
    channel_scale = np.exp(rng.normal(size=d))
    return (rng.normal(size=(n, d)) @ mix) * channel_scale


def output_error(w, w_hat, x):
    return np.mean((x @ w.T - x @ w_hat.T) ** 2) / np.mean((x @ w.T) ** 2)


def gptq(w, x, bits, damp=0.01):
    """Quantize columns left to right, pushing each column's error onto later columns."""
    w = w.copy()
    qmax = 2 ** (bits - 1) - 1
    scale = np.max(np.abs(w), axis=1, keepdims=True) / qmax       # per-row grid, fixed up front
    h = x.T @ x
    h += damp * np.mean(np.diag(h)) * np.eye(h.shape[0])          # damping for stability
    u = np.linalg.cholesky(np.linalg.inv(h)).T                    # upper Cholesky factor of H^-1
    out = np.zeros_like(w)
    for j in range(w.shape[1]):
        col = w[:, j:j + 1]
        q = dequantize(quantize(col, bits, scale), scale)
        out[:, j:j + 1] = q
        err = (col - q) / u[j, j]
        w[:, j + 1:] -= err @ u[j:j + 1, j + 1:]                  # compensate in the remaining columns
    return out
```

### AWQ: protect the weights that matter

AWQ (Lin et al., 2023) starts from an observation: a small fraction of weights matters far more than the rest, and they are identified by the **magnitude of the activations they multiply**, not by their own magnitude. Keeping about one percent of weights in full precision recovers most of the lost accuracy, but a matrix with mixed precisions is awkward for hardware.

The trick is to get the same protection with a uniform grid, by rescaling. For any positive per-channel factors $s$:

$$
W x = (W \cdot \text{diag}(s)) \, (\text{diag}(s)^{-1} x)
$$

Scaling up the weights of an important input channel by $s_j > 1$ and scaling that input down by the same factor leaves the layer's function unchanged. But after scaling, those weights are larger relative to the quantization step, so their **relative** rounding error shrinks by about $s_j$. The inverse scaling is folded into the preceding layer, so it costs nothing at run time.

AWQ chooses $s_j = (\text{mean} \lvert x_j \rvert)^{\alpha}$ and searches a small grid of $\alpha$ between 0 (no scaling, plain RTN) and 1 for the value that minimizes the layer's output error on the calibration data. There is no weight update and no matrix inverse, which makes it fast and less prone to overfitting a small calibration set.

```python
def awq(w, x, bits, grid=20):
    """Search per-input-channel scales s = mean|x|^alpha that minimize output error."""
    act = np.mean(np.abs(x), axis=0)
    best_err, best_alpha, best_w = np.inf, None, None
    for alpha in np.linspace(0, 1, grid + 1):
        s = act ** alpha
        w_hat = rtn(w * s, bits, per_channel=True) / s      # quantize scaled weights, fold s back
        err = output_error(w, w_hat, x)
        if err < best_err:
            best_err, best_alpha, best_w = err, alpha, w_hat
    return best_w, best_alpha


def test_activation_aware_methods_beat_rtn():
    x = make_calibration(n=4096)
    calib, held_out = x[:2048], x[2048:]
    plain = rtn(W, 4, per_channel=True)
    compensated = gptq(W, calib, 4)
    scaled, alpha = awq(W, calib, 4)

    e_rtn = output_error(W, plain, held_out)
    e_gptq = output_error(W, compensated, held_out)
    e_awq = output_error(W, scaled, held_out)
    assert e_gptq < 0.7 * e_rtn          # error compensation: clearly lower output error
    assert e_awq < e_rtn and alpha > 0   # scaling helps too, and the search moved off plain RTN

    # The striking part: GPTQ's weights are FARTHER from the originals than RTN's.
    assert np.mean((W - compensated) ** 2) > 2 * np.mean((W - plain) ** 2)
```

On this synthetic layer at 4 bits, measured on held-out inputs, RTN has a relative output error of about 1.3%, AWQ-style scaling about 1.1% and GPTQ-style compensation about 0.7%. These numbers describe a random matrix with made-up input statistics, not any real model. The last assertion is the point to remember: GPTQ's weights are several times **farther** from the original weights than RTN's, and its outputs are closer. Minimizing weight error and minimizing output error are different goals.

### Related ideas

- **SmoothQuant** (Xiao et al., 2022) uses the same rescaling identity for a different purpose: it moves magnitude from outlier activation channels into the weights so that both can be quantized to 8 bits. It targets W8A8.
- **Mixed-precision outlier handling** (LLM.int8, Dettmers et al., 2022) keeps the few outlier dimensions in 16-bit and quantizes the rest to 8 bits.
- **Format-specific schemes.** Runtimes for local inference, such as [llama.cpp](./serving-frameworks) with its GGUF files, define their own families of block-wise quantization types with names that encode bit width and variant.

## Choosing a scheme

Work backward from the bottleneck:

1. **The model does not fit, or only fits with no room for KV cache.** Weight quantization is the direct fix. Go to 8 bits first. Go to 4 bits with GPTQ or AWQ if needed.
2. **Single-user or small-batch latency.** The step is bandwidth bound, so weight-only 4-bit can speed up decode if the runtime has good low-bit kernels.
3. **High-throughput serving at large batch.** The step is compute bound. Prefer 8-bit weights and activations (FP8 or INT8) on hardware that accelerates them. Weight-only 4-bit may reduce throughput.
4. **Always measure accuracy on your task.** Aggregate benchmark deltas hide task-specific damage. Long outputs, exact arithmetic, code and rare languages tend to degrade first because small per-token errors compound over a generation. Compare the quantized and original models on your own evaluation set ([Evaluation and RAG](../llms/evaluation-and-rag)).

A rule of thumb that holds widely, with the caveat in step 4: a larger model at 4 bits usually beats a smaller model at 16 bits for the same memory, down to about 4 bits. Below that, quality falls off quickly without quantization-aware training.

## Common traps

- **Judging a method by weight error.** The target is output error on realistic inputs.
- **Calibrating on unrepresentative data.** GPTQ, AWQ and static activation ranges all inherit the statistics of the calibration set. Random tokens or a single domain can hurt.
- **Assuming fewer bits means faster.** Speed depends on the bottleneck and on kernel support. Weight-only quantization does not reduce arithmetic.
- **Ignoring the storage overhead of scales.** Small groups improve accuracy and raise the true bits per weight.
- **Quantizing everything uniformly.** Embeddings, the output head and normalization parameters are often left at higher precision because they are sensitive or small.
- **Comparing models only on perplexity.** Small perplexity changes can coexist with visible changes in behavior on long or precise tasks.
- **Stacking approximations without rechecking.** A quantized target model changes its agreement with a draft model in [speculative decoding](./speculative-decoding), and a quantized KV cache interacts with long contexts.

## Explain it simply

A model is a very long list of decimal numbers. Quantization rewrites each number with fewer digits, like rounding prices to the nearest dime. The list gets much smaller, so it fits on cheaper hardware and can be read faster, and reading the list is the slow part of generating text. Rounding introduces small mistakes. The clever methods do not round each number in isolation. One approach notices that some numbers matter much more than others, because they get multiplied by big inputs, and rounds those more carefully. Another rounds one number, sees what mistake that caused, and adjusts the numbers it has not rounded yet to cancel it out, like a cashier who rounds one item up and the next one down so the total still comes out right.

## Practice questions

1. Write the quantize and dequantize formulas and name the two kinds of error they introduce.
2. Quantize $[0.5,\ -0.2,\ 2.0]$ to 3 bits, symmetric, with integer range $-3..3$. Give the scale, the integers and the dequantized values.
3. What do per-tensor, per-channel and per-group quantization mean, and what does finer granularity cost?
4. Explain why W4A16 speeds up small-batch decode but may slow large-batch decode.
5. Why are activations harder to quantize than weights?
6. What objective do GPTQ and AWQ optimize that round-to-nearest does not?
7. Describe GPTQ's per-column loop in two or three sentences. What role does $H = X^\top X$ play?
8. AWQ multiplies some weight columns by $s > 1$ before quantizing. Why does this not change the layer's function, and why does it reduce error?
9. How does FP8 differ from INT8, and why can it tolerate outliers better?
10. You quantize a model to 4 bits and a standard benchmark drops by half a point, but users report that long code generations now fail more often. Give a plausible explanation.

::: details Answers
1. $q = \text{clip}(\text{round}(x/s) + z, q_{\min}, q_{\max})$ and $\hat{x} = s(q - z)$. Rounding error (at most $s/2$) for values in range, and clipping error for values outside it.
2. Scale $s = 2.0 / 3 \approx 0.667$. Integers: $0.5/0.667 = 0.75 \to 1$, $-0.2/0.667 = -0.3 \to 0$, $2.0/0.667 = 3 \to 3$. Dequantized: $[0.667,\ 0,\ 2.0]$.
3. One scale for the whole matrix, one per output row, or one per small block of consecutive weights. Finer granularity fits the grid to local ranges and lowers error, but every scale (and zero point) must be stored, raising the true bits per weight, and kernels become more complex.
4. Small-batch decode is limited by bytes of weights read per step, and 4-bit weights are a quarter of the bytes. At large batch the step is limited by arithmetic, which is still 16-bit float work, and unpacking the 4-bit weights adds to it.
5. Weights are fixed and known, so their range is known exactly. Activation ranges depend on the input, must be estimated from calibration data or computed at run time, and transformers have a few channels with much larger magnitudes than the rest.
6. The error in the layer's output on calibration inputs, $\lVert XW^\top - X\hat{W}^\top \rVert^2$, instead of the error in the weights themselves.
7. For each input channel in turn, round that column of weights to the grid, then update all not-yet-quantized columns by the closed-form amount that best cancels the output error just introduced. $H$ captures how input channels co-vary, and its inverse gives both the size of the optimal correction and how to distribute it over the remaining columns.
8. The input to that column is divided by the same $s$ (folded into the previous layer), so the product is unchanged. The scaled weights are larger relative to the fixed quantization step, so their relative rounding error is about $s$ times smaller, and these are the weights whose errors get amplified most by large activations.
9. INT8 has 256 evenly spaced levels and needs a scale. FP8 has 256 floating point codes whose spacing grows with magnitude. It represents small values finely and large values coarsely, so one large outlier does not force a coarse grid on the many small values.
10. Per-token errors are small, so short-answer benchmarks barely move. In a long generation every token conditions on all previous ones, so small shifts in the distribution compound, and code is unforgiving of a single wrong token. The benchmark did not measure long, exact outputs.
:::

## Further reading

- Frantar, Ashkboos, Hoefler and Alistarh, "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers" (ICLR 2023). Free on arXiv: https://arxiv.org/abs/2210.17323
- Lin et al., "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration" (MLSys 2024). Free on arXiv: https://arxiv.org/abs/2306.00978
- Xiao et al., "SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models" (ICML 2023). Free on arXiv: https://arxiv.org/abs/2211.10438
- Dettmers et al., "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale" (NeurIPS 2022). Free on arXiv: https://arxiv.org/abs/2208.07339
- Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference" (CVPR 2018), for the affine scheme and quantization-aware training. Free on arXiv: https://arxiv.org/abs/1712.05877
- Nagel et al., "A White Paper on Neural Network Quantization" (2021), a clear survey of PTQ and QAT. Free on arXiv: https://arxiv.org/abs/2106.08295
- Micikevicius et al., "FP8 Formats for Deep Learning" (2022), defining E4M3 and E5M2. Free on arXiv: https://arxiv.org/abs/2209.05433
- Hassibi and Stork, "Second Order Derivatives for Network Pruning: Optimal Brain Surgeon" (NeurIPS 1992), the ancestor of GPTQ's update. Free in the NeurIPS proceedings.
