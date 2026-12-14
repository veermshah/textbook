---
title: "Data parallelism, FSDP and ZeRO"
description: "How data-parallel training syncs gradients and how ZeRO and FSDP shard parameters, gradients and optimizer state, with per-GPU memory math and checkpointing."
reviewed: "2026-12-12"
---

# Data parallelism, FSDP and ZeRO

**Data parallelism** keeps a copy of the model on every GPU, gives each GPU part of the batch and averages the gradients. **ZeRO** and **FSDP** (fully sharded data parallel) go further by sharding parameters, gradients and optimizer state across GPUs so that much larger models fit.

## Where this fits

[Parallelism strategies](./parallelism-strategies) introduced data parallelism as the simplest way to use many GPUs: copy the model, split the batch. This chapter looks at it closely, then at its main weakness (every GPU stores everything) and the family of fixes known as ZeRO, implemented in PyTorch as FSDP. Along the way it builds the skill that matters most in practice for large models: accounting for where each byte of GPU memory goes.

The communication primitives used here (all-reduce, all-gather, reduce-scatter) are explained in [Collectives and NCCL](./collectives-and-nccl). The 16-bit and 32-bit copies in the memory accounting come from [Mixed precision and numerics](../gpu-performance/mixed-precision). The alternative way to cut memory, splitting the model itself, is in [Tensor and pipeline parallelism](./tensor-and-pipeline-parallelism). Optimizer state is explained in [Optimizers, initialization, normalization and regularization](../deep-learning/training-techniques).

## Data parallelism

With $N$ GPUs, one training step works like this:

1. Every GPU holds an identical copy of the model.
2. The batch is split into $N$ shards, one per GPU.
3. Each GPU runs the forward and backward pass on its shard and obtains a local gradient.
4. The local gradients are averaged across GPUs with an **all-reduce**. Afterwards every GPU holds the same averaged gradient.
5. Each GPU applies its optimizer to its own copy. Same weights plus same gradient plus same optimizer state gives the same new weights, so the copies remain identical without ever sending weights.

When the data cannot leave the devices that hold it, the same averaging idea becomes [federated learning](../ml/privacy#federated-learning).

### Why this is exact

For a loss that is a mean over examples, the gradient is the mean of the per-example gradients. Split the batch $B$ into equal shards $B_1, \dots, B_N$:

$$
\nabla L(B) = \frac{1}{\lvert B \rvert} \sum_{x \in B} \nabla \ell(x)
= \frac{1}{N} \sum_{i=1}^{N} \left( \frac{1}{\lvert B_i \rvert} \sum_{x \in B_i} \nabla \ell(x) \right)
= \frac{1}{N} \sum_{i=1}^{N} \nabla L(B_i).
$$

The average of the shard gradients *is* the full-batch gradient. Data parallelism does not approximate large-batch training. It computes it.

```python
import numpy as np

def mse_grad(w, X, y):
    """Gradient of mean squared error for a linear model."""
    return 2.0 * X.T @ (X @ w - y) / len(y)

rng = np.random.default_rng(0)
X, y, w = rng.standard_normal((64, 5)), rng.standard_normal(64), rng.standard_normal(5)

full = mse_grad(w, X, y)                                   # one device, whole batch
shards = zip(np.split(X, 4), np.split(y, 4))               # four "GPUs", 16 examples each
averaged = np.mean([mse_grad(w, Xi, yi) for Xi, yi in shards], axis=0)
assert np.allclose(full, averaged)
```

### In PyTorch: DDP

`DistributedDataParallel` (DDP) implements this with one process per GPU. Each process builds the model, wraps it, and uses a sampler that gives it a disjoint slice of the dataset.

```python-norun
# Not run here: requires PyTorch, GPUs and a multi-process launcher such as torchrun.
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

torch.distributed.init_process_group("nccl")
rank = torch.distributed.get_rank()
model = DDP(build_model().to(rank), device_ids=[rank])

sampler = DistributedSampler(dataset)                 # a different shard on each rank
loader = DataLoader(dataset, batch_size=32, sampler=sampler, pin_memory=True)

for epoch in range(epochs):
    sampler.set_epoch(epoch)                          # reshuffle consistently across ranks
    for x, y in loader:
        loss = loss_fn(model(x.to(rank)), y.to(rank))
        loss.backward()                               # gradients are all-reduced in here
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
```

Two implementation details are worth knowing. DDP does not wait for the whole backward pass to finish before communicating: it groups parameters into buckets and starts the all-reduce for a bucket as soon as its gradients are ready, so communication overlaps with the rest of backpropagation. And all processes must start from the same weights and the same random seed for anything that affects the model, or the replicas diverge.

### What changes when you add GPUs

- **The effective batch grows.** With 32 examples per GPU and 64 GPUs, each optimizer step sees 2,048 examples. That gives a less noisy gradient, which usually supports a larger learning rate. A common heuristic is to scale the learning rate in proportion to the batch size and to ramp it up gradually over the first steps (warmup). The heuristic breaks down for very large batches, where extra examples per step add less and less.
- **Batch statistics become local.** Batch normalization computes statistics per GPU unless a synchronized variant is used. Layer normalization, standard in transformers, is unaffected.
- **Every step waits for the slowest GPU.** Synchronous averaging needs all the gradients. See [Scaling efficiency and fault tolerance](./scaling-and-fault-tolerance).

The alternative to synchronous averaging is asynchronous training, where workers push gradients to a central parameter store whenever they finish. Nobody waits, but gradients are applied to weights that have moved on since they were computed (stale gradients), which hurts convergence. Large-model training today is almost entirely synchronous.

## Where the memory goes

Plain data parallelism speeds training up and does nothing for memory: each GPU stores a complete set of everything. To see what "everything" is, count bytes for a model with $\Psi$ parameters trained with Adam under mixed precision, the accounting used in the ZeRO paper.

| Item | Bytes | Why |
|---|---|---|
| FP16 parameters | $2\Psi$ | working copy for forward and backward |
| FP16 gradients | $2\Psi$ | one per parameter |
| FP32 master parameters | $4\Psi$ | small updates need FP32 resolution |
| FP32 Adam first moment | $4\Psi$ | running mean of gradients |
| FP32 Adam second moment | $4\Psi$ | running mean of squared gradients |
| **Total model state** | $16\Psi$ | |

The last three rows are the **optimizer state**, $12\Psi$ bytes, three quarters of the total. On top of model state come the **activations** saved for the backward pass, which depend on batch size, sequence length and depth rather than on $\Psi$ alone, and temporary buffers.

For a 7.5-billion-parameter model that is $16 \times 7.5 = 120$ GB of model state per GPU, before any activations. With plain data parallelism, adding GPUs does not reduce it by a single byte.

## ZeRO: stop storing everything everywhere

The observation behind ZeRO (Zero Redundancy Optimizer) is that in data parallelism every GPU holds identical model state, yet no GPU needs all of it all the time. So partition the state across the $N_d$ data-parallel GPUs, let each own a $1/N_d$ slice, and fetch what is missing only when it is needed. ZeRO does this in three cumulative stages.

**Stage 1: shard the optimizer state.** Each GPU keeps the Adam moments and FP32 master weights for its slice only. After the gradient all-reduce, each GPU updates just its slice of the parameters, then an all-gather distributes the updated FP16 parameters so that everyone again has the full working copy.

$$
\text{memory} = 2\Psi + 2\Psi + \frac{12\Psi}{N_d}
$$

**Stage 2: also shard the gradients.** A GPU only updates its own slice, so it only needs the averaged gradient for that slice. Replace the all-reduce with a **reduce-scatter**, which delivers to each GPU just its slice of the sum, and release gradient memory as backpropagation proceeds.

$$
\text{memory} = 2\Psi + \frac{2\Psi + 12\Psi}{N_d}
$$

**Stage 3: also shard the parameters.** Each GPU permanently stores only its slice of the FP16 weights. Immediately before a layer is used, in the forward pass and again in the backward pass, its full weights are assembled with an **all-gather** and then discarded.

$$
\text{memory} = \frac{16\Psi}{N_d}
$$

In stage 3, per-GPU model state falls in proportion to the number of GPUs. Any model can be made to fit by adding devices, as far as model state is concerned.

```python
def zero_model_state_gb(n_params, n_gpus, stage):
    """Per-GPU model state in GB (10^9 bytes) for mixed-precision Adam, per the ZeRO paper."""
    psi = n_params / 1e9
    params, grads, opt = 2 * psi, 2 * psi, 12 * psi
    if stage == 0:                       # plain data parallelism
        return params + grads + opt
    if stage == 1:
        return params + grads + opt / n_gpus
    if stage == 2:
        return params + (grads + opt) / n_gpus
    if stage == 3:
        return (params + grads + opt) / n_gpus
    raise ValueError(stage)

# The worked example from the ZeRO paper: 7.5B parameters on 64 GPUs.
table = [round(zero_model_state_gb(7.5e9, 64, s), 1) for s in range(4)]
assert table == [120.0, 31.4, 16.6, 1.9]

# Stage 1 can never do better than 4x, stage 2 never better than 8x:
assert zero_model_state_gb(1e9, 10**6, 1) > 16 / 4 - 0.001
assert zero_model_state_gb(1e9, 10**6, 2) > 16 / 8 - 0.001
```

| Configuration (7.5B params, 64 GPUs) | Model state per GPU |
|---|---|
| Plain data parallelism | 120 GB |
| Stage 1 (optimizer state) | 31.4 GB |
| Stage 2 (plus gradients) | 16.6 GB |
| Stage 3 (plus parameters) | 1.9 GB |

### What it costs in communication

Measure communication by the amount of data each GPU sends per step, in units of the model size $\Psi$. As [Collectives and NCCL](./collectives-and-nccl) derives, an all-reduce is a reduce-scatter followed by an all-gather, each moving about $\Psi$.

| Scheme | Operations per step | Volume |
|---|---|---|
| Plain data parallelism | all-reduce of gradients | $2\Psi$ |
| Stages 1 and 2 | reduce-scatter of gradients, all-gather of updated parameters | $2\Psi$ |
| Stage 3 | all-gather of parameters (forward), all-gather again (backward), reduce-scatter of gradients | $3\Psi$ |

Stages 1 and 2 are free in communication terms: the same two halves of an all-reduce, rearranged. Stage 3 costs 1.5 times as much. That is the price of the memory saving, and it is why stage 3 needs a reasonably fast interconnect.

### A sharded step, simulated

The following simulation runs stage-3 style steps for a linear model on four simulated GPUs and checks that the result is identical to ordinary full-batch gradient descent on one device. Each "GPU" stores only its shard of the weights.

```python
def all_gather(shards):
    """Every rank ends up with the concatenation of all shards."""
    return np.concatenate(shards)

def reduce_scatter(vectors, n_ranks):
    """Sum the vectors elementwise, then give rank i only the i-th slice of the sum."""
    return np.split(np.sum(vectors, axis=0), n_ranks)

def sharded_sgd_step(weight_shards, data_shards, lr):
    n = len(weight_shards)
    full_w = all_gather(weight_shards)                       # assemble weights for the computation
    local_grads = [mse_grad(full_w, Xi, yi) for Xi, yi in data_shards]
    del full_w                                               # ...and drop them again
    grad_slices = reduce_scatter(local_grads, n)             # rank i receives only its slice
    return [w_i - lr * g_i / n for w_i, g_i in zip(weight_shards, grad_slices)]

Xs, ys = rng.standard_normal((64, 8)), rng.standard_normal(64)
w0 = rng.standard_normal(8)

w_ref = w0.copy()                                            # reference: one device
shards_w = np.split(w0.copy(), 4)                            # four ranks, 2 weights each
data = list(zip(np.split(Xs, 4), np.split(ys, 4)))
for _ in range(5):
    w_ref = w_ref - 0.05 * mse_grad(w_ref, Xs, ys)
    shards_w = sharded_sgd_step(shards_w, data, lr=0.05)

assert np.allclose(all_gather(shards_w), w_ref)
assert all(s.size == 2 for s in shards_w)                    # no rank ever stores more than its slice
```

Sharding changes where bytes live and when they move. It does not change the mathematics of the update.

## FSDP

**Fully Sharded Data Parallel** (FSDP) is PyTorch's implementation of the stage-3 idea. Its key design element is the **FSDP unit**: a group of layers whose parameters are flattened together, sharded, gathered and freed as one. Typically each transformer block is one unit.

For each unit, in order:

- **Forward**: all-gather the unit's parameters, run the unit, free the gathered parameters.
- **Backward**: all-gather again, compute gradients, reduce-scatter them so each GPU keeps its slice, free the gathered parameters.

Only the unit currently executing exists in full on a GPU. Everything else is present only as a $1/N$ shard. Peak model-state memory is therefore approximately

$$
\underbrace{\frac{16\Psi}{N}}_{\text{all shards}} \;+\; \underbrace{(2 + 2)\,\Psi_{\text{unit}}}_{\text{largest unit, unsharded params and grads}}
$$

where $\Psi_{\text{unit}}$ is the parameter count of the largest unit. This is why the choice of units matters. Wrap the whole model as one unit and the second term is $4\Psi$: you are back to stage-1-like memory. Wrap each block separately and the second term is small.

```python
def fsdp_peak_state_gb(n_params, n_gpus, largest_unit_params):
    sharded = 16 * n_params / n_gpus
    unsharded_unit = (2 + 2) * largest_unit_params          # FP16 params + FP16 grads
    return (sharded + unsharded_unit) / 1e9

# Illustrative: 7.5B parameters in 48 equal blocks, 64 GPUs.
per_block = 7.5e9 / 48
good = fsdp_peak_state_gb(7.5e9, 64, largest_unit_params=per_block)
bad = fsdp_peak_state_gb(7.5e9, 64, largest_unit_params=7.5e9)    # whole model as one unit
assert round(good, 1) == 2.5
assert round(bad, 1) == 31.9
```

```python-norun
# Not run here: requires PyTorch and GPUs.
import functools
import torch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

model = FSDP(
    build_model(),
    sharding_strategy=ShardingStrategy.FULL_SHARD,                 # stage-3 style
    auto_wrap_policy=functools.partial(
        transformer_auto_wrap_policy, transformer_layer_cls={TransformerBlock}),   # one unit per block
    mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16),
    device_id=torch.cuda.current_device(),
)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)         # create after wrapping
```

The sharding strategy selects the trade-off: `FULL_SHARD` frees parameters after each unit (lowest memory, most communication), `SHARD_GRAD_OP` keeps gathered parameters for the whole step and shards gradients and optimizer state (similar to stage 2), and `NO_SHARD` behaves like plain data parallelism. The optimizer must be created after wrapping, because it needs to see the sharded parameters.

## Activation memory and checkpointing

ZeRO and FSDP shrink model state. They do not touch **activations**. Backpropagation needs the input to every layer, so a standard forward pass keeps all of them until the backward pass consumes them. For a transformer this grows with batch size $\times$ sequence length $\times$ width $\times$ depth, and for large batches or long sequences it exceeds the model state.

**Activation checkpointing** (also called gradient checkpointing) trades compute for this memory. Divide the network into segments. In the forward pass, keep only the activation at the start of each segment and discard the rest. In the backward pass, when a segment's turn comes, rerun its forward pass from the saved activation to recreate what is needed, backpropagate through it, and free it again.

**Memory.** With $L$ layers in $k$ equal segments, the peak is about $k$ saved checkpoints plus $L/k$ activations inside the one segment being processed:

$$
M(k) \approx k + \frac{L}{k}, \quad \text{minimized at } k = \sqrt{L} \text{ with } M \approx 2\sqrt{L}.
$$

**Compute.** Every layer's forward pass runs twice. If a backward pass costs about twice a forward pass, a step goes from 3 units to 4: roughly a third more compute.

```python
import math

def checkpoint_peak(L, k):
    """Peak number of stored activations: k checkpoints + one segment's worth."""
    return k + math.ceil(L / k)

L = 64
best_k = min(range(1, L + 1), key=lambda k: checkpoint_peak(L, k))
assert best_k == 8 and checkpoint_peak(L, best_k) == 16      # 2 * sqrt(64), down from 64

def step_cost(forward=1.0, backward=2.0, checkpointing=False):
    return forward + backward + (forward if checkpointing else 0.0)

assert round(step_cost(checkpointing=True) / step_cost(), 2) == 1.33
```

The mechanism is short enough to implement for a chain of layers $h_{i+1} = \tanh(W_i h_i)$ with loss $\sum h_L$. The checkpointed version stores far fewer activations at once and produces exactly the same gradients.

```python
def layer_forward(W, h):
    return np.tanh(W @ h)

def layer_backward(W, h_in, h_out, grad_out):
    """Given dLoss/dh_out, return (dLoss/dW, dLoss/dh_in)."""
    dz = grad_out * (1.0 - h_out**2)
    return np.outer(dz, h_in), W.T @ dz

def backprop_standard(Ws, h0):
    hs = [h0]
    for W in Ws:                                   # keep every activation
        hs.append(layer_forward(W, hs[-1]))
    grad, grads = np.ones_like(hs[-1]), [None] * len(Ws)
    for i in reversed(range(len(Ws))):
        grads[i], grad = layer_backward(Ws[i], hs[i], hs[i + 1], grad)
    return grads, len(hs)                          # peak stored activations

def backprop_checkpointed(Ws, h0, seg):
    L = len(Ws)
    checkpoints, h = {}, h0
    for i in range(L):                             # forward: save only segment starts
        if i % seg == 0:
            checkpoints[i] = h
        h = layer_forward(Ws[i], h)
    grad, grads, peak = np.ones_like(h), [None] * L, 0
    for start in sorted(checkpoints, reverse=True):
        end = min(start + seg, L)
        hs = [checkpoints[start]]
        for i in range(start, end):                # recompute this segment's activations
            hs.append(layer_forward(Ws[i], hs[-1]))
        peak = max(peak, len(checkpoints) + len(hs) - 1)
        for i in reversed(range(start, end)):
            grads[i], grad = layer_backward(Ws[i], hs[i - start], hs[i - start + 1], grad)
    return grads, peak

Ws = [rng.standard_normal((6, 6)) * 0.5 for _ in range(16)]
h0 = rng.standard_normal(6)
g_std, peak_std = backprop_standard(Ws, h0)
g_ckpt, peak_ckpt = backprop_checkpointed(Ws, h0, seg=4)

assert all(np.allclose(a, b) for a, b in zip(g_std, g_ckpt))  # identical gradients
assert peak_std == 17 and peak_ckpt == 8                      # 4 checkpoints + 4 recomputed
```

In PyTorch this is `torch.utils.checkpoint.checkpoint`, usually applied per transformer block. Recomputation must reproduce the original forward pass, so randomness such as dropout has to be replayed identically, which the library handles. The same idea, spending abundant FLOPs to avoid storing something large, is what FlashAttention does inside a single attention kernel ([The roofline model](../gpu-performance/roofline-model)).

## A complete per-GPU budget

Putting the pieces together for a planning estimate. All inputs are illustrative.

```python
def per_gpu_budget_gb(n_params, n_gpus, largest_unit_params,
                      n_layers, act_gb_per_layer, checkpoint_segments=None):
    state = fsdp_peak_state_gb(n_params, n_gpus, largest_unit_params)
    if checkpoint_segments is None:
        stored_layers = n_layers
    else:
        stored_layers = checkpoint_peak(n_layers, checkpoint_segments)
    return state + stored_layers * act_gb_per_layer

args = dict(n_params=7.5e9, n_gpus=64, largest_unit_params=7.5e9 / 48,
            n_layers=48, act_gb_per_layer=1.5)
without = per_gpu_budget_gb(**args)
with_ckpt = per_gpu_budget_gb(**args, checkpoint_segments=7)

assert round(without, 1) == 74.5         # 2.5 GB of state, 72 GB of activations
assert round(with_ckpt, 1) == 23.5       # 14 stored layers instead of 48
```

After sharding, activations dominate. This is the usual situation: FSDP makes the model state small, and batch size, sequence length and checkpointing then decide whether the job fits.

## Common traps

- **Expecting DDP to reduce memory.** It replicates all model state on every GPU.
- **Forgetting the optimizer state.** With Adam it is three quarters of the model state under mixed precision. Counting only the weights underestimates by a large factor.
- **Wrapping the whole model as one FSDP unit.** The full parameters are then gathered at once and most of the saving disappears.
- **Creating the optimizer before wrapping with FSDP.** It will hold references to the wrong parameters.
- **Blaming FSDP for activation memory.** Sharding does not reduce activations. Use a smaller per-GPU batch, checkpointing, or mixed precision.
- **Not reshuffling the distributed sampler each epoch**, or giving ranks different seeds for model initialization.
- **Scaling GPUs without revisiting the learning rate.** The effective batch size changed.
- **Running stage 3 on a slow network.** It moves 1.5 times as much data per step as plain data parallelism.

## Explain it simply

Picture a study group preparing for an exam with one enormous textbook. In the simple plan, everyone buys their own copy, each person works through a different set of practice problems, and at the end of each round the group averages what they learned so everyone's notes match. That is fast, but every backpack has to hold the whole book. The smarter plan cuts the book into sections and gives each person one section to carry. When the group needs chapter 5, the person holding it passes copies around, everyone uses it, and the copies are thrown away. Backpacks become light, at the price of more passing things around. There is one more space saver for the scratch paper used while working: instead of keeping every intermediate step of a long calculation, keep only a few milestones and redo the steps in between when you need them. It takes a bit longer and uses far less paper.

## Practice questions

1. List the steps of one data-parallel training step. Why do the replicas stay identical without ever exchanging weights?
2. Show why averaging shard gradients equals the full-batch gradient. What assumption about shard sizes is needed?
3. For mixed-precision Adam, what makes up the $16\Psi$ bytes of model state?
4. Write the per-GPU model-state formula for ZeRO stages 1, 2 and 3. For 7.5B parameters on 64 GPUs, compute each.
5. Why can stage 1 never reduce model state by more than a factor of 4, however many GPUs are used?
6. Compare the per-step communication volume of plain data parallelism, ZeRO stage 2 and ZeRO stage 3.
7. What is an FSDP unit, and what happens to peak memory if the entire model is one unit?
8. Does FSDP reduce activation memory? What does?
9. With 100 layers, how many checkpoint segments minimize peak stored activations, and what is the peak? What is the approximate compute overhead?
10. A job fits its model state easily under FSDP but still runs out of memory. Name three changes that could help and what each costs.

::: details Answers
1. Split the batch, run forward and backward on each GPU's shard, all-reduce to average the gradients, apply the optimizer on each GPU. The replicas start identical and apply the same deterministic update from the same gradient and optimizer state, so they stay identical.
2. The mean over the batch of per-example gradients can be regrouped as the mean over shards of each shard's mean gradient. This requires equal shard sizes (otherwise a weighted average is needed).
3. FP16 parameters ($2\Psi$), FP16 gradients ($2\Psi$), FP32 master parameters ($4\Psi$), FP32 first moment ($4\Psi$) and FP32 second moment ($4\Psi$).
4. Stage 1: $4\Psi + 12\Psi/N_d = 30 + 1.41 = 31.4$ GB. Stage 2: $2\Psi + 14\Psi/N_d = 15 + 1.64 = 16.6$ GB. Stage 3: $16\Psi/N_d = 1.9$ GB.
5. It leaves the FP16 parameters and gradients, $4\Psi$, on every GPU. As $N_d \to \infty$ memory approaches $4\Psi$, a quarter of $16\Psi$.
6. Plain: $2\Psi$ (an all-reduce). Stage 2: $2\Psi$ (reduce-scatter plus all-gather). Stage 3: $3\Psi$ (two parameter all-gathers and one gradient reduce-scatter), 1.5 times as much.
7. A group of layers whose parameters are sharded, gathered and freed together. With one unit for the whole model, the full parameters and gradients ($4\Psi$) are materialized on every GPU at once, so peak memory is close to stage 1.
8. No. Activations depend on batch, sequence length, width and depth. They are reduced by a smaller per-GPU batch, shorter sequences, lower precision or activation checkpointing.
9. $k = \sqrt{100} = 10$ segments, with a peak of about $10 + 10 = 20$ stored activations instead of 100. Each layer's forward runs twice, about a third more compute per step.
10. Activation checkpointing (about 33% more compute). A smaller per-GPU batch, possibly with gradient accumulation (lower throughput per step, more steps for the same effective batch). Mixed precision if not already used (numerical care). Shorter sequences (changes the task). More GPUs help model state but not per-GPU activations.
:::

## Further reading

- Samyam Rajbhandari, Jeff Rasley, Olatunji Ruwase and Yuxiong He, [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054). The source of the $16\Psi$ accounting, the three stages, the 7.5B-parameter example and the communication analysis.
- [PyTorch documentation: FullyShardedDataParallel](https://pytorch.org/docs/stable/fsdp.html). API reference, sharding strategies and wrapping policies.
- Yanli Zhao and coauthors, [PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel](https://arxiv.org/abs/2304.11277). Design of FSDP units, communication overlap and memory behaviour.
- [PyTorch documentation: Distributed Data Parallel](https://pytorch.org/docs/stable/notes/ddp.html). How DDP buckets and synchronizes gradients.
- Tianqi Chen, Bing Xu, Chiyuan Zhang and Carlos Guestrin, [Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174). The square-root checkpointing analysis.
- [PyTorch documentation: `torch.utils.checkpoint`](https://pytorch.org/docs/stable/checkpoint.html). The activation checkpointing API and its caveats.
- Priya Goyal and coauthors, [Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour](https://arxiv.org/abs/1706.02677). The linear learning-rate scaling rule and warmup.
- [DeepSpeed documentation: ZeRO](https://www.deepspeed.ai/tutorials/zero/). The reference implementation of the ZeRO stages.
