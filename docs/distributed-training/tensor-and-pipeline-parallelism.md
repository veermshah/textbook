---
title: "Tensor and pipeline parallelism"
description: "How a linear layer and a transformer block are split across GPUs, how pipeline stages are scheduled with micro-batches, and where bubbles come from."
reviewed: "2026-12-12"
---

# Tensor and pipeline parallelism

**Tensor parallelism** splits individual weight matrices across GPUs so each computes part of every layer. **Pipeline parallelism** gives each GPU a consecutive group of layers and streams micro-batches through them, which leaves idle time called the pipeline bubble.

## Where this fits

[Data parallelism, FSDP and ZeRO](./data-parallel-and-fsdp) keeps the computation of the model on one GPU and distributes the batch and the storage. This chapter covers the two strategies that split the computation of the model itself, introduced briefly in [Parallelism strategies](./parallelism-strategies):

- **Tensor parallelism** cuts each layer across its width. Several GPUs compute one layer together.
- **Pipeline parallelism** cuts the network across its depth. Different GPUs compute different layers.

Both are **model parallelism**: no GPU holds a whole copy. They are used when a model, or even a single layer's activations, is too large for one device, and at the largest sizes they are combined with data parallelism. The layers being split are the attention and MLP blocks of [Transformers in detail](../llms/transformers). The communication operations come from [Collectives and NCCL](./collectives-and-nccl), and the matrix-multiplication cost model from [The roofline model](../gpu-performance/roofline-model).

## Splitting one linear layer

Everything in tensor parallelism follows from the two ways to split a matrix multiplication. Use the row-vector convention $Y = XW$, where $X$ has shape (tokens, $d_{\text{in}}$) and $W$ has shape ($d_{\text{in}}$, $d_{\text{out}}$). Take two GPUs.

**Column split (split the output dimension).** Cut $W$ into left and right halves, $W = [\,W_1 \mid W_2\,]$, one per GPU. Then

$$
Y = X\,[\,W_1 \mid W_2\,] = [\,XW_1 \mid XW_2\,].
$$

Each GPU needs the **whole** input $X$ and produces **half the columns** of $Y$. No communication is needed to compute. The output simply lives in pieces, one piece per GPU.

**Row split (split the input dimension).** Cut $W$ into top and bottom halves and cut $X$ into matching column halves, $X = [\,X_1 \mid X_2\,]$:

$$
Y = [\,X_1 \mid X_2\,] \begin{bmatrix} W_1 \\ W_2 \end{bmatrix} = X_1 W_1 + X_2 W_2 .
$$

Each GPU needs only **its piece** of the input and produces a **full-size partial result**. The true output is the sum of the partial results, so the GPUs must add them together across devices: an all-reduce.

| Split | Each GPU needs | Each GPU produces | Communication |
|---|---|---|---|
| Column (output dim) | all of $X$ | a slice of $Y$ | none to compute |
| Row (input dim) | a slice of $X$ | a full-size partial sum | all-reduce to finish |

The two fit together. A column-split layer produces its output in slices, and a row-split layer consumes its input in slices.

```python
import numpy as np

rng = np.random.default_rng(0)
X = rng.standard_normal((5, 8))           # 5 tokens, d_in = 8
W = rng.standard_normal((8, 6))           # d_out = 6
Y = X @ W

# Column split: each GPU holds half the columns of W and sees all of X.
W_cols = np.split(W, 2, axis=1)
Y_slices = [X @ Wi for Wi in W_cols]                   # no communication
assert np.allclose(np.concatenate(Y_slices, axis=1), Y)
assert Y_slices[0].shape == (5, 3)                     # each GPU holds a slice of the output

# Row split: each GPU holds half the rows of W and half the columns of X.
W_rows = np.split(W, 2, axis=0)
X_slices = np.split(X, 2, axis=1)
partials = [Xi @ Wi for Xi, Wi in zip(X_slices, W_rows)]
assert partials[0].shape == Y.shape                    # full-size partial results
assert np.allclose(sum(partials), Y)                   # the sum is an all-reduce
```

## Splitting a transformer MLP block

A transformer MLP block is two linear layers with a nonlinearity between them:

$$
Z = \operatorname{GeLU}(XA)\,B,
$$

where $A$ widens the hidden size $h$ to $4h$ and $B$ narrows it back. The arrangement introduced by Megatron-LM is:

1. **Column-split $A$.** Each GPU computes $XA_i$, a slice of the wide intermediate activation.
2. **Apply GeLU locally.** GeLU acts on each element independently, so applying it slice by slice gives the same result as applying it to the whole.
3. **Row-split $B$.** Each GPU multiplies its slice by its rows of $B$, producing a partial output $\operatorname{GeLU}(XA_i)B_i$.
4. **All-reduce once** to sum the partial outputs into $Z$.

One communication step for the whole block.

```python
def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))

h, t = 8, 4                                   # hidden size, tensor-parallel degree
A = rng.standard_normal((h, 4 * h))
B = rng.standard_normal((4 * h, h))
Xr = rng.standard_normal((5, h))

Z_ref = gelu(Xr @ A) @ B                      # one device

A_parts = np.split(A, t, axis=1)              # column split of the first layer
B_parts = np.split(B, t, axis=0)              # row split of the second layer
partial_out = [gelu(Xr @ Ai) @ Bi for Ai, Bi in zip(A_parts, B_parts)]   # all local
Z_tp = sum(partial_out)                       # the single all-reduce
assert np.allclose(Z_tp, Z_ref)
```

### Why the order matters

Try it the other way: row-split $A$ first. Each GPU would hold a partial sum $X_i A_i$, and the block needs $\operatorname{GeLU}\!\left(\sum_i X_i A_i\right)$. A nonlinearity does not distribute over a sum, so the GPUs would have to all-reduce *before* GeLU and then again after $B$. Putting the column split first means the nonlinearity only ever sees complete values for the elements each GPU owns.

```python
wrong = sum(gelu(Xi @ Ai) for Xi, Ai in zip(np.split(Xr, t, axis=1), np.split(A, t, axis=0)))
assert not np.allclose(wrong, gelu(Xr @ A))   # GeLU of a sum is not the sum of GeLUs
```

The general rule: split so that everything between two communication points is either linear or acts independently on the pieces each GPU holds.

## Splitting attention

Self-attention has the same shape of solution, and the natural unit to split is the **head**. Heads are independent of each other until the final projection.

1. **Column-split the query, key and value projections** by head. With 16 heads and 4 GPUs, each GPU holds the projection weights for 4 heads and computes their $Q$, $K$, $V$ from the full input.
2. **Each GPU runs attention for its own heads**, entirely locally.
3. **Row-split the output projection.** Each GPU multiplies its heads' outputs by its rows of the projection.
4. **All-reduce once.**

So a transformer layer under tensor parallelism costs **two all-reduces in the forward pass**, one after attention and one after the MLP. The backward pass adds two more: the input $X$ of a column-split layer is shared by all GPUs, so its gradient is a sum of contributions from each of them. Each all-reduce carries an activation-sized tensor of batch $\times$ sequence $\times$ hidden elements.

What is *not* split: the residual stream and the layer normalizations. Every GPU holds the full hidden state between blocks, which is what the all-reduces produce.

### What it buys and what it costs

With tensor-parallel degree $t$:

- Weights of the attention and MLP blocks per GPU: divided by $t$.
- The wide intermediate activations inside each block: divided by $t$.
- Residual-stream activations: not reduced.
- Communication: four activation-sized all-reduces per layer per step.

A rough count shows how heavy that is. The numbers are illustrative.

```python
def tp_bytes_per_step(n_layers, batch, seq, hidden, bytes_per_elem=2, allreduces_per_layer=4):
    """Activation bytes entering all-reduces in one training step, per tensor-parallel group."""
    return n_layers * allreduces_per_layer * batch * seq * hidden * bytes_per_elem

def dp_bytes_per_step(n_params, bytes_per_elem=2):
    """Gradient bytes entering the single data-parallel all-reduce."""
    return n_params * bytes_per_elem

tp = tp_bytes_per_step(n_layers=48, batch=16, seq=2048, hidden=8192)
dp = dp_bytes_per_step(n_params=40e9)
assert round(tp / 1e9) == 103          # about 100 GB of activations through all-reduces per step
assert round(dp / 1e9) == 80           # the same order as a full gradient exchange
```

In this example tensor parallelism pushes about as many bytes per step as exchanging the entire gradient, and it does so in 192 separate operations that the computation must wait for, since the next layer cannot start without the result. That is why tensor parallelism is kept to GPUs joined by the fastest available links, in practice the GPUs within one server, and why its degree rarely exceeds the number of GPUs per server.

## Pipeline parallelism

Now cut the other way. Give the first quarter of the layers to GPU 0, the next quarter to GPU 1, and so on. Each group of consecutive layers is a **stage**. Activations flow forward from stage to stage and gradients flow backward. The only data crossing between GPUs is the activation tensor at each cut, sent point to point.

### The problem with doing it naively

If the whole batch moves through as one unit, only one stage is working at any moment. GPU 0 computes, hands off, and waits while every other stage does the forward pass and then the whole backward pass comes back. With $p$ stages each GPU is busy $1/p$ of the time. The model fits, and $p$ GPUs deliver the throughput of one.

### Micro-batches

The fix is to split the batch into $m$ **micro-batches** and feed them in one after another. As soon as stage 0 finishes micro-batch 1 and passes it on, it starts micro-batch 2. After a short fill period all stages are working at once, each on a different micro-batch. Gradients from all micro-batches are accumulated and the optimizer steps once, so the result is the same as processing the whole batch together.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 620 200" width="620" role="img" aria-label="Timeline of a three-stage pipeline processing three micro-batches forward then backward, with idle slots at the start and end of each stage">
  <g stroke="currentColor" stroke-width="1.2">
    <rect x="90" y="40" width="50" height="36" fill="currentColor" fill-opacity="0.3"/>
    <rect x="140" y="40" width="50" height="36" fill="currentColor" fill-opacity="0.3"/>
    <rect x="190" y="40" width="50" height="36" fill="currentColor" fill-opacity="0.3"/>
    <rect x="240" y="40" width="50" height="36" fill="none" stroke-dasharray="4 4"/>
    <rect x="290" y="40" width="50" height="36" fill="none" stroke-dasharray="4 4"/>
    <rect x="340" y="40" width="50" height="36" fill="none" stroke-dasharray="4 4"/>
    <rect x="390" y="40" width="50" height="36" fill="none" stroke-dasharray="4 4"/>
    <rect x="440" y="40" width="50" height="36" fill="currentColor" fill-opacity="0.08"/>
    <rect x="490" y="40" width="50" height="36" fill="currentColor" fill-opacity="0.08"/>
    <rect x="540" y="40" width="50" height="36" fill="currentColor" fill-opacity="0.08"/>
    <rect x="90" y="76" width="50" height="36" fill="none" stroke-dasharray="4 4"/>
    <rect x="140" y="76" width="50" height="36" fill="currentColor" fill-opacity="0.3"/>
    <rect x="190" y="76" width="50" height="36" fill="currentColor" fill-opacity="0.3"/>
    <rect x="240" y="76" width="50" height="36" fill="currentColor" fill-opacity="0.3"/>
    <rect x="290" y="76" width="50" height="36" fill="none" stroke-dasharray="4 4"/>
    <rect x="340" y="76" width="50" height="36" fill="none" stroke-dasharray="4 4"/>
    <rect x="390" y="76" width="50" height="36" fill="currentColor" fill-opacity="0.08"/>
    <rect x="440" y="76" width="50" height="36" fill="currentColor" fill-opacity="0.08"/>
    <rect x="490" y="76" width="50" height="36" fill="currentColor" fill-opacity="0.08"/>
    <rect x="540" y="76" width="50" height="36" fill="none" stroke-dasharray="4 4"/>
    <rect x="90" y="112" width="50" height="36" fill="none" stroke-dasharray="4 4"/>
    <rect x="140" y="112" width="50" height="36" fill="none" stroke-dasharray="4 4"/>
    <rect x="190" y="112" width="50" height="36" fill="currentColor" fill-opacity="0.3"/>
    <rect x="240" y="112" width="50" height="36" fill="currentColor" fill-opacity="0.3"/>
    <rect x="290" y="112" width="50" height="36" fill="currentColor" fill-opacity="0.3"/>
    <rect x="340" y="112" width="50" height="36" fill="currentColor" fill-opacity="0.08"/>
    <rect x="390" y="112" width="50" height="36" fill="currentColor" fill-opacity="0.08"/>
    <rect x="440" y="112" width="50" height="36" fill="currentColor" fill-opacity="0.08"/>
    <rect x="490" y="112" width="50" height="36" fill="none" stroke-dasharray="4 4"/>
    <rect x="540" y="112" width="50" height="36" fill="none" stroke-dasharray="4 4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="45" y="63">GPU 0</text>
    <text x="115" y="63">F1</text>
    <text x="165" y="63">F2</text>
    <text x="215" y="63">F3</text>
    <text x="465" y="63">B1</text>
    <text x="515" y="63">B2</text>
    <text x="565" y="63">B3</text>
    <text x="45" y="99">GPU 1</text>
    <text x="165" y="99">F1</text>
    <text x="215" y="99">F2</text>
    <text x="265" y="99">F3</text>
    <text x="415" y="99">B1</text>
    <text x="465" y="99">B2</text>
    <text x="515" y="99">B3</text>
    <text x="45" y="135">GPU 2</text>
    <text x="215" y="135">F1</text>
    <text x="265" y="135">F2</text>
    <text x="315" y="135">F3</text>
    <text x="365" y="135">B1</text>
    <text x="415" y="135">B2</text>
    <text x="465" y="135">B3</text>
    <text x="115" y="30">1</text>
    <text x="165" y="30">2</text>
    <text x="215" y="30">3</text>
    <text x="265" y="30">4</text>
    <text x="315" y="30">5</text>
    <text x="365" y="30">6</text>
    <text x="415" y="30">7</text>
    <text x="465" y="30">8</text>
    <text x="515" y="30">9</text>
    <text x="565" y="30">10</text>
    <text x="340" y="175" font-size="12">time slots: dark = forward, light = backward, dashed = idle (the bubble)</text>
  </g>
</svg>
</div>
<figcaption>A GPipe-style schedule with 3 stages and 3 micro-batches. Each GPU is busy for 6 of 10 slots. The idle triangles at the start and end are the bubble.</figcaption>
</figure>

### The bubble

Count time in slots, where a stage needs one slot for a forward pass of one micro-batch and, for simplicity, one slot for a backward pass.

- The last micro-batch enters stage 0 at slot $m$ and needs $p - 1$ more slots to reach the end. The forward phase takes $m + p - 1$ slots.
- The backward phase is the mirror image: another $m + p - 1$ slots.
- Each stage does useful work for exactly $2m$ slots.

So the fraction of time each GPU sits idle is

$$
\text{idle fraction} = \frac{(m + p - 1) - m}{m + p - 1} = \frac{p - 1}{m + p - 1},
$$

and compared with an ideal machine that needs only $2m$ slots, the pipeline takes longer by a factor of $1 + \dfrac{p-1}{m}$. The extra $\dfrac{p - 1}{m}$ is the **bubble overhead**. Two things follow directly:

- More stages mean a bigger bubble.
- More micro-batches mean a smaller one. With $m \gg p$ the bubble becomes negligible.

```python
def bubble_idle_fraction(p, m):
    return (p - 1) / (m + p - 1)

def bubble_overhead(p, m):
    return (p - 1) / m

assert bubble_idle_fraction(p=3, m=3) == 0.4          # the figure above: 4 idle slots of 10
assert bubble_idle_fraction(p=4, m=1) == 0.75         # naive: each GPU busy only 1/4 of the time
assert round(bubble_idle_fraction(p=4, m=32), 3) == 0.086
assert bubble_overhead(p=8, m=64) == 7 / 64           # about 11% slower than ideal
```

### Memory and the 1F1B schedule

The schedule in the figure runs all forward passes before any backward pass. A stage must keep the activations of a micro-batch from its forward pass until its backward pass, so here every stage holds activations for all $m$ micro-batches at the peak. Raising $m$ to shrink the bubble raises memory in proportion.

The **one-forward-one-backward** (1F1B) schedule removes that coupling. A stage starts backward passes as soon as they become available and then alternates: one forward, one backward. A micro-batch's activations are freed soon after they are created, and the number held at once by any stage is at most $p$, the number of stages, regardless of $m$. The total time, and so the bubble, is unchanged.

The simulator below runs both schedules slot by slot. Each stage performs at most one operation per slot, respecting the dependencies: a forward pass needs the previous stage's output, a backward pass needs the next stage's gradient.

```python
def simulate_pipeline(p, m, schedule):
    """Return (total slots, peak micro-batches held per stage, busy slots per stage)."""
    f_done = [[None] * m for _ in range(p)]      # slot when forward of micro-batch j finished on stage s
    b_done = [[None] * m for _ in range(p)]
    next_f, next_b = [0] * p, [0] * p            # next micro-batch to run forward / backward per stage
    peak, busy = [0] * p, [0] * p
    slot = 0

    def finished(table, s, j):
        return table[s][j] is not None and table[s][j] <= slot

    while next_b[0] < m:                         # done when stage 0 has finished every backward pass
        chosen = []
        for s in range(p):
            j, k = next_b[s], next_f[s]
            can_b = j < k and finished(f_done, s, j) and (s == p - 1 or finished(b_done, s + 1, j))
            can_f = k < m and (s == 0 or finished(f_done, s - 1, k))
            if schedule == "gpipe":
                can_b = can_b and k == m         # all forwards first
            else:                                # "1f1b": prefer backward, cap what is in flight
                can_f = can_f and (k - j) < p - s
            if can_b:
                chosen.append((s, "b"))
            elif can_f:
                chosen.append((s, "f"))
        for s, kind in chosen:
            busy[s] += 1
            if kind == "f":
                f_done[s][next_f[s]] = slot + 1
                next_f[s] += 1
                peak[s] = max(peak[s], next_f[s] - next_b[s])
            else:
                b_done[s][next_b[s]] = slot + 1
                next_b[s] += 1
        slot += 1
    return slot, peak, busy

p, m = 4, 16
t_gpipe, peak_gpipe, busy_gpipe = simulate_pipeline(p, m, "gpipe")
t_1f1b, peak_1f1b, busy_1f1b = simulate_pipeline(p, m, "1f1b")

assert t_gpipe == t_1f1b == 2 * (m + p - 1)                      # same duration, same bubble
assert busy_gpipe == busy_1f1b == [2 * m] * p                    # every stage works 2m slots
assert abs((1 - busy_gpipe[0] / t_gpipe) - bubble_idle_fraction(p, m)) < 1e-12
assert peak_gpipe == [16, 16, 16, 16]                            # holds all m micro-batches
assert peak_1f1b == [4, 3, 2, 1]                                 # at most p, independent of m
assert simulate_pipeline(4, 64, "1f1b")[1] == [4, 3, 2, 1]       # still true with 4x the micro-batches
```

With 1F1B, $m$ can be raised to shrink the bubble without paying for it in activation memory. A further refinement, the interleaved schedule, gives each GPU several non-adjacent groups of layers ($v$ chunks each). A micro-batch then visits each GPU $v$ times, the fill and drain periods shorten, and the bubble overhead becomes $\dfrac{p-1}{v \cdot m}$, at the price of $v$ times as many hand-offs between GPUs.

### Practical points

- **Balance the stages.** The pipeline advances at the pace of its slowest stage. Stages should hold equal work, not merely equal layer counts, and the first and last stages carry extras such as embeddings and the output head.
- **Micro-batch size has a floor.** Very small micro-batches make each kernel less efficient on the GPU, so $m$ cannot grow without limit for a fixed batch.
- **Batch-dependent layers.** Batch normalization would see micro-batch statistics. Layer normalization is unaffected.
- **Communication is light.** One activation tensor of micro-batch $\times$ sequence $\times$ hidden per boundary per pass, which is why pipeline stages can sit on different servers.

## Comparing the two

| | Tensor parallelism | Pipeline parallelism |
|---|---|---|
| Cut | across each layer's width | across the network's depth |
| Per-GPU weights | every layer, $1/t$ of each | $1/p$ of the layers, whole |
| Communication | all-reduce, several per layer | point-to-point, one per stage boundary |
| Volume | high | low |
| Needs | the fastest links (within a server) | ordinary inter-server links |
| Inefficiency | time waiting on all-reduces | bubbles |
| Tuning knob | degree $t$ | stages $p$, micro-batches $m$, schedule |

They are complementary. A common arrangement uses tensor parallelism across the GPUs inside each server, turning the server into one wide virtual device, and pipeline parallelism across servers, with data parallelism replicating the whole arrangement. Compared with sharded data parallelism, model parallelism is more work to set up and to debug, but it also divides activation memory inside the blocks and avoids moving full parameter sets every step.

## Context parallelism for long sequences

Tensor and pipeline parallelism divide the weights. Neither helps much when the thing that does not fit is the activations of one very long sequence. **Context parallelism**, also called sequence parallelism, adds another cut: along the sequence dimension, so each GPU holds only some of the token positions.

### Why length is a memory problem

Training must keep activations from the forward pass until the backward pass uses them. Each saved tensor has batch $\times$ sequence $\times$ hidden elements, so memory grows linearly with the sequence length $n$. With $n = 2^{20}$ tokens (about a million), hidden size 4,096 and 16-bit floats, a single such tensor for a single sequence is 8 GiB, and every layer saves several.

The attention scores are worse on paper: an $n \times n$ matrix per head. FlashAttention-style kernels never store that matrix ([The roofline model](../gpu-performance/roofline-model#tiling-why-flashattention-helps), [Modern LLM architectures](../llms/modern-architectures#flashattention-the-algorithm)), which removes the quadratic memory but leaves the quadratic arithmetic and the linear activations.

The other strategies do not shrink the per-sequence footprint enough:

- **Data parallelism** hands each GPU whole sequences. Its smallest unit is one sequence.
- **Pipeline parallelism** gives each GPU fewer layers, but each of those layers still holds full-length activations.
- **Tensor parallelism** divides the activations inside the blocks and leaves the residual stream whole on every GPU.

### Sequence parallelism inside a tensor-parallel group

The Megatron authors closed that last gap first. Layer normalization and dropout act on each token independently, so those regions can be split by position: GPU $i$ of the $t$ in a tensor-parallel group keeps only positions in its $1/t$ slice. The collectives change to match. The all-reduce that ends each block becomes a **reduce-scatter**, which sums the partial outputs and leaves each GPU with only its slice of positions. An **all-gather** before the next block reassembles the full sequence for the tensor-parallel computation. Since an all-reduce is a reduce-scatter followed by an all-gather ([Collectives and NCCL](./collectives-and-nccl)), the bytes moved are the same and the residual stream is no longer replicated.

Inside attention and the MLP, though, every GPU still sees all $n$ positions (for its share of heads or columns). The degree is also tied to $t$, which is limited to one server.

### Sharding every activation by position

Context parallelism goes further: split the input into $c$ chunks of $n/c$ tokens and keep **every** activation in every layer sharded that way. Embeddings, normalizations, MLPs and residual additions are per-token operations, so each GPU runs them on its chunk with no communication at all. Each GPU needs a full copy of the weights it uses (or its tensor-parallel slice of them).

Attention is the one place where tokens interact. A GPU can compute queries, keys and values for its own chunk locally, but each query needs the keys and values of every other chunk. The two main designs differ in how they bring those together.

### Ring attention

Arrange the $c$ GPUs in a ring. Each keeps its query chunk fixed. In round 0 it attends to its own key and value chunk. Then every GPU passes the key/value chunk it holds to its neighbor and receives one from the other side, and attends to that. After $c$ rounds every query chunk has met every key/value chunk.

<figure>
<svg viewBox="0 0 360 250" width="360" role="img" aria-label="Four GPUs arranged in a ring. Each holds a fixed query chunk. Arrows going clockwise show key and value chunks being passed from each GPU to the next every round.">
  <defs><marker id="ring-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="130" y="20" width="100" height="44" rx="4"/>
    <rect x="250" y="103" width="100" height="44" rx="4"/>
    <rect x="130" y="186" width="100" height="44" rx="4"/>
    <rect x="10" y="103" width="100" height="44" rx="4"/>
    <path d="M232 50 L290 101" marker-end="url(#ring-arr)"/>
    <path d="M290 149 L232 200" marker-end="url(#ring-arr)"/>
    <path d="M128 200 L70 149" marker-end="url(#ring-arr)"/>
    <path d="M70 101 L128 50" marker-end="url(#ring-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="180" y="39">GPU 0</text><text x="180" y="55">keeps Q0</text>
    <text x="300" y="122">GPU 1</text><text x="300" y="138">keeps Q1</text>
    <text x="180" y="205">GPU 2</text><text x="180" y="221">keeps Q2</text>
    <text x="60" y="122">GPU 3</text><text x="60" y="138">keeps Q3</text>
    <text x="180" y="121">K, V chunks move</text>
    <text x="180" y="137">one hop per round</text>
  </g>
</svg>
<figcaption>Ring attention with four GPUs. Queries stay put. Key and value chunks travel around the ring, so after four rounds each query chunk has attended to the whole sequence.</figcaption>
</figure>

Softmax normalizes over the whole row, and a GPU sees only one block of the row per round. The fix is the **online softmax** that FlashAttention uses between tiles: per query, keep a running maximum, a running sum of exponentials and a running weighted sum of values, and rescale the sums whenever the maximum rises. Merging blocks this way is exact and works in any order (derived in [Modern LLM architectures](../llms/modern-architectures#flashattention-the-algorithm)). Ring attention is the same tiling with the tiles spread over devices.

Three properties make it practical:

- **Memory is independent of $n$.** A GPU holds its own chunk, the visiting key/value chunk and the incoming one.
- **Communication hides behind computation.** A GPU sends its current key/value chunk onward while it is still computing with it. Attending one chunk to another costs arithmetic proportional to $(n/c)^2$, while the transfer is proportional to $n/c$, so for long enough chunks the transfer finishes first and costs no wall-clock time.
- **Links are point to point**, neighbor to neighbor, with no collective.

In the backward pass the gradients with respect to keys and values travel back to the GPUs that own them.

### Causal masks and striped assignment

With a causal mask, a query may see only earlier positions. If GPU $j$ holds the $j$-th contiguous chunk, then a visiting chunk from later in the sequence is fully masked (no work), one from earlier is fully visible (full work), and only its own is half masked. Rounds are synchronized, so each round takes as long as its busiest GPU, and nearly every round has a GPU doing full work. The mask halves the useful arithmetic without shortening the rounds.

**Striped attention** fixes the balance by dealing tokens out like cards: position $i$ goes to GPU $i \bmod c$. Each GPU's tokens are then spread evenly over the whole sequence, every pair of chunks is about half masked, and all GPUs do nearly equal work in every round. The tokens carry their original position ids, so position encodings and the mask still refer to the true order.

The simulation below runs causal ring attention for both assignments, checks both against ordinary attention, and counts the visible query-key pairs each GPU handles per round.

```python
def causal_attention_reference(Q, K, V):
    n, d = Q.shape
    S = Q @ K.T / np.sqrt(d)
    S = np.where(np.tril(np.ones((n, n), dtype=bool)), S, -np.inf)
    Pm = np.exp(S - S.max(axis=1, keepdims=True))
    return (Pm / Pm.sum(axis=1, keepdims=True)) @ V


def ring_causal_attention(Q, K, V, held):
    """held[j] = original positions of the tokens on GPU j. Returns (output, work[round, gpu])."""
    c, d = len(held), Q.shape[1]
    out = np.empty_like(V)
    work = np.zeros((c, c), dtype=int)
    for j, qpos in enumerate(held):                       # each GPU runs this loop concurrently
        run_max = np.full(len(qpos), -np.inf)             # running maximum per query
        run_sum = np.zeros(len(qpos))                     # running sum of exponentials
        run_val = np.zeros((len(qpos), V.shape[1]))       # running weighted sum of values
        for r in range(c):
            kpos = held[(j - r) % c]                      # the K, V chunk visiting GPU j in round r
            visible = kpos[None, :] <= qpos[:, None]
            work[r, j] = visible.sum()
            S = np.where(visible, Q[qpos] @ K[kpos].T / np.sqrt(d), -np.inf)
            new_max = np.maximum(run_max, S.max(axis=1))
            rescale = np.exp(run_max - new_max)           # re-express old sums against the new maximum
            w = np.exp(S - new_max[:, None])
            run_sum = run_sum * rescale + w.sum(axis=1)
            run_val = run_val * rescale[:, None] + w @ V[kpos]
            run_max = new_max
        out[qpos] = run_val / run_sum[:, None]
    return out, work


def test_ring_attention_matches_full_attention():
    r = np.random.default_rng(1)
    n, d, c = 32, 16, 4
    Q, K, V = (r.standard_normal((n, d)) for _ in range(3))
    exact = causal_attention_reference(Q, K, V)

    contiguous = np.split(np.arange(n), c)                # GPU j holds positions 8j .. 8j+7
    striped = [np.arange(j, n, c) for j in range(c)]      # GPU j holds positions j, j+4, j+8, ...
    out_contig, work_contig = ring_causal_attention(Q, K, V, contiguous)
    out_striped, work_striped = ring_causal_attention(Q, K, V, striped)
    assert np.allclose(out_contig, exact) and np.allclose(out_striped, exact)

    # Same useful work in total: every visible (query, key) pair exactly once.
    assert work_contig.sum() == work_striped.sum() == n * (n + 1) // 2
    # A round lasts as long as its busiest GPU.
    assert work_contig.max(axis=1).tolist() == [36, 64, 64, 64]       # full 8 x 8 blocks after round 0
    assert work_striped.max(axis=1).tolist() == [36, 36, 36, 36]      # every block about half masked
    assert work_contig.min(axis=1).tolist() == [36, 0, 0, 0]          # some GPU idles in every later round
```

In this small case the striped rounds are bounded by 144 pair-units against 228 for contiguous chunks. As chunks and GPU counts grow the ratio approaches 2.

### The all-to-all alternative

DeepSpeed-Ulysses reaches the same goal with a different exchange. Each GPU computes queries, keys and values for its chunk. An **all-to-all** then re-shards them from "some positions, all heads" to "all positions, some heads". Heads are independent (as in [Splitting attention](#splitting-attention)), so each GPU now runs ordinary attention over the full sequence for its heads, using any single-device kernel. A second all-to-all converts the outputs back to position shards for the per-token layers.

There is no ring loop and no causal imbalance, and the exchange is two collectives per layer whose per-GPU volume stays constant when $n$ and the GPU count grow together. In return, the degree cannot exceed the number of heads, and an all-to-all across many machines needs a network that handles that traffic pattern well.

### Costs and composition

Context parallelism does not reduce total arithmetic or the weights each GPU stores. It divides activation memory by $c$ and spreads the attention work, at the price of key/value traffic in every attention layer (smaller when grouped-query attention reduces the number of key/value heads). With short sequences the chunks are too small to hide the communication, so it is a tool for long contexts only.

It composes as a fourth axis next to the three of [3D parallelism](./parallelism-strategies#putting-it-together-3d-parallelism): with $d$ data-parallel replicas, the GPU count becomes $d \times t \times p \times c$. Within a pipeline stage, each context-parallel chunk is handled by a tensor-parallel group, and key/value chunks are exchanged between corresponding GPUs of different groups. Raising $t$ could also relieve activation memory, but it cuts each GPU's computation while leaving the all-reduce payloads the same size, so communication is harder to hide. Raising $c$ shrinks computation and payloads together.

Splitting the sequence solves the memory problem only. Whether a model's position encoding behaves beyond its trained length is a separate question, covered under [extending the context window](../llms/modern-architectures#extending-the-context-window).

## Common traps

- **Splitting in the wrong order.** A row split before a nonlinearity forces an extra synchronization, or silently computes the wrong thing.
- **Tensor parallelism over slow links.** Every layer blocks on its all-reduces.
- **Assuming tensor parallelism shrinks all activations.** The residual stream is replicated on every GPU.
- **Too few micro-batches.** With $m$ close to $p$ a large fraction of GPU time is bubble.
- **Raising $m$ under a forward-then-backward schedule** and running out of memory. Use 1F1B.
- **Unbalanced stages.** One heavy stage throttles all the others.
- **Forgetting that the bubble formula assumes equal stage times** and counts no communication time. Real overhead is higher.
- **Contiguous chunks under a causal mask in ring attention.** Late chunks do full work while early ones idle, and every round waits for the busiest GPU. Interleave the positions, and keep each token's original position id with it.

## Explain it simply

Think of a car factory with too much work for one workshop. One way to share the work is to have several mechanics work on the same step of the same car at once, each handling a different part of it, and then put their partial work together before the car moves on. That is tensor parallelism. It works, but the mechanics must keep stopping to combine what they did, so they need to stand right next to each other. The other way is an assembly line: one station does the first steps and passes the car along to the next. That is pipeline parallelism. Stations do not need to talk much, but when the line starts in the morning the later stations have nothing to do yet, and at the end of the day the early stations are finished while the last ones are still busy. Those idle stretches are the bubble. Sending many small cars down the line instead of one enormous one keeps every station busy most of the time.

## Practice questions

1. For $Y = XW$, describe the column split and the row split. Which one needs communication to produce the result, and why?
2. In the Megatron-style MLP block, which layer is column-split and which is row-split? How many all-reduces does the forward pass need?
3. Why would row-splitting the first MLP layer be a poor choice?
4. How is self-attention split across GPUs, and why are heads a natural unit?
5. How many all-reduces does one transformer layer need per training step under tensor parallelism, and what size of tensor does each carry?
6. Which activations does tensor parallelism not reduce?
7. With $p = 8$ stages and one micro-batch, what fraction of the time is each GPU idle? What about $m = 56$?
8. Derive the idle fraction $(p-1)/(m+p-1)$.
9. What limits memory in a forward-then-backward schedule, and how does 1F1B change it? Does 1F1B change the bubble?
10. Why is tensor parallelism placed inside a server and pipeline parallelism across servers?
11. Under context parallelism, which parts of a transformer layer need no communication, and why can ring attention normalize the softmax correctly when a GPU sees only one key/value chunk at a time?
12. Eight GPUs run causal ring attention on a sequence split into contiguous chunks of $b$ tokens. Counting visible query-key pairs, how much work does the busiest GPU do in round 0 and in each later round? What does the striped assignment change?

::: details Answers
1. Column split: $W$ is cut along its output dimension, each GPU gets the full $X$ and computes a slice of $Y$'s columns, with no communication. Row split: $W$ is cut along its input dimension, each GPU gets the matching slice of $X$ and computes a full-size partial result. The true $Y$ is the sum of the partials, which requires an all-reduce.
2. The first (widening) layer is column-split and the second (narrowing) layer is row-split. GeLU is applied locally in between. One all-reduce at the end.
3. Each GPU would hold only a partial sum of the pre-activation, and GeLU of a sum is not the sum of GeLUs. An all-reduce would be needed before the nonlinearity as well as after the second layer.
4. The query, key and value projections are column-split so each GPU owns a subset of heads and runs attention for them locally. The output projection is row-split, followed by one all-reduce. Heads do not interact until the output projection, so no communication is needed between them.
5. Four: two in the forward pass (after attention and after the MLP) and two in the backward pass. Each carries a tensor of batch $\times$ sequence $\times$ hidden elements.
6. The residual stream between blocks and the layer-normalization inputs and outputs, which every GPU holds in full.
7. $m = 1$: $7/8 = 87.5\%$ idle. $m = 56$: $7/63 \approx 11\%$ idle.
8. The forward phase lasts $m + p - 1$ slots (the last micro-batch starts at slot $m$ and passes $p - 1$ further stages), and each stage works for $m$ of them. The backward phase is symmetric. So each stage is idle for $p - 1$ of every $m + p - 1$ slots.
9. Each stage must hold the activations of all $m$ micro-batches until the backward phase begins, so memory grows with $m$. 1F1B starts backward passes early and alternates, so a stage holds at most $p$ micro-batches' activations regardless of $m$. The total time and the bubble are the same.
10. Tensor parallelism communicates large tensors several times per layer and blocks on each, so it needs the highest-bandwidth, lowest-latency links, found between GPUs in the same server. Pipeline parallelism sends one small tensor per micro-batch per boundary and tolerates the slower links between servers.
11. Everything that acts on each token separately: embeddings, normalizations, the MLP, dropout and the residual additions. Only attention mixes positions. Each GPU keeps, per query, a running maximum, a running sum of exponentials and a running weighted sum of values. When a new chunk arrives, the old sums are rescaled to the new maximum and the chunk's terms are added. That merge is exact in any order, so after all chunks have visited, the weighted sum divided by the sum is the full softmax result.
12. Round 0 pairs each GPU with its own chunk, which is half masked: $b(b+1)/2$ pairs. In every later round some GPU receives a chunk from earlier in the sequence, which is fully visible: $b^2$ pairs, while other GPUs receive fully masked chunks and idle. So seven of eight rounds run at the cost of unmasked attention. With striped assignment every chunk pair is about half masked ($b(b+1)/2$ or $b(b-1)/2$ pairs), so every round costs about half as much and no GPU idles.
:::

## Further reading

- Mohammad Shoeybi and coauthors, [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053). The column and row splits for the MLP and attention blocks, and the count of communication operations.
- Deepak Narayanan and coauthors, [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473). The bubble analysis, the interleaved schedule, and how to combine tensor, pipeline and data parallelism.
- Yanping Huang and coauthors, [GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism](https://arxiv.org/abs/1811.06965). Micro-batching and the original bubble bound.
- Deepak Narayanan and coauthors, [Memory-Efficient Pipeline-Parallel DNN Training](https://arxiv.org/abs/2006.09503). The PipeDream-2BW work that the one-forward-one-backward schedule comes from.
- [Megatron-LM source repository](https://github.com/NVIDIA/Megatron-LM). A reference implementation of both strategies.
- Vijay Korthikanti and coauthors, [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198) (2022). Sequence parallelism for the normalization and dropout regions, and the activation memory accounting.
- Hao Liu, Matei Zaharia and Pieter Abbeel, [Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889) (2023). The ring exchange and the condition for hiding communication behind computation.
- William Brandon and coauthors, [Striped Attention: Faster Ring Attention for Causal Transformers](https://arxiv.org/abs/2311.09431) (2023). The causal workload imbalance and the interleaved assignment.
- Sam Ade Jacobs and coauthors, [DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models](https://arxiv.org/abs/2309.14509) (2023). The all-to-all design.
- NVIDIA, [Context Parallel Overview](https://docs.nvidia.com/megatron-core/developer-guide/nightly/user-guide/features/context_parallel.html), Megatron Core documentation. How context parallelism combines with the other axes in one framework.
