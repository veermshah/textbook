---
title: "Tensor and pipeline parallelism"
description: "How a linear layer and a transformer block are split across GPUs, how pipeline stages are scheduled with micro-batches, and where bubbles come from."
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

## Common traps

- **Splitting in the wrong order.** A row split before a nonlinearity forces an extra synchronization, or silently computes the wrong thing.
- **Tensor parallelism over slow links.** Every layer blocks on its all-reduces.
- **Assuming tensor parallelism shrinks all activations.** The residual stream is replicated on every GPU.
- **Too few micro-batches.** With $m$ close to $p$ a large fraction of GPU time is bubble.
- **Raising $m$ under a forward-then-backward schedule** and running out of memory. Use 1F1B.
- **Unbalanced stages.** One heavy stage throttles all the others.
- **Forgetting that the bubble formula assumes equal stage times** and counts no communication time. Real overhead is higher.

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
:::

## Further reading

- Mohammad Shoeybi and coauthors, [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053). The column and row splits for the MLP and attention blocks, and the count of communication operations.
- Deepak Narayanan and coauthors, [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473). The bubble analysis, the interleaved schedule, and how to combine tensor, pipeline and data parallelism.
- Yanping Huang and coauthors, [GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism](https://arxiv.org/abs/1811.06965). Micro-batching and the original bubble bound.
- Deepak Narayanan and coauthors, [Memory-Efficient Pipeline-Parallel DNN Training](https://arxiv.org/abs/2006.09503). The PipeDream-2BW work that the one-forward-one-backward schedule comes from.
- [Megatron-LM source repository](https://github.com/NVIDIA/Megatron-LM). A reference implementation of both strategies.
