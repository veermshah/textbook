---
title: "Collectives and NCCL"
description: "All-reduce, all-gather and reduce-scatter, the ring all-reduce cost, ring vs tree algorithms, what NCCL does, and how interconnects shape communication."
reviewed: "2026-12-12"
---

# Collectives and NCCL

**Collective operations** are the communication patterns GPUs use during distributed training, such as all-reduce, all-gather and reduce-scatter. **NCCL** is NVIDIA's library that implements them efficiently over the links between GPUs and machines.

## Where this fits

Every strategy in [Parallelism strategies](./parallelism-strategies) depends on GPUs exchanging data. [Data parallelism, FSDP and ZeRO](./data-parallel-and-fsdp) averages gradients with an all-reduce and moves parameter shards with all-gather and reduce-scatter. [Tensor and pipeline parallelism](./tensor-and-pipeline-parallelism) sums partial activations with all-reduces inside every layer. Those chapters treated the operations as black boxes. This one opens them.

Understanding the communication layer explains three things that otherwise look arbitrary: why gradient averaging does not get slower as GPUs are added (up to a point), why ZeRO's cost is counted in units of the model size, and why the physical wiring of a cluster dictates which parallelism strategy goes where. The cost models here feed directly into [Scaling efficiency and fault tolerance](./scaling-and-fault-tolerance). The hardware view of a single GPU is in [GPU architecture and the memory hierarchy](../gpu-performance/gpu-architecture).

## Collective operations

A **collective** is a communication operation that involves a whole group of processes at once, as opposed to a point-to-point message from one sender to one receiver. In distributed training each process (a **rank**) drives one GPU, and the group is a set of ranks that need to agree on something.

Suppose there are $p$ ranks and rank $i$ holds a buffer $x_i$. The collectives used in training are:

| Operation | Before | After | Used for |
|---|---|---|---|
| Broadcast | one rank holds $x$ | every rank holds $x$ | distributing initial weights |
| Reduce | rank $i$ holds $x_i$ | one rank holds $\sum_i x_i$ | gathering a metric |
| All-reduce | rank $i$ holds $x_i$ | every rank holds $\sum_i x_i$ | averaging gradients, summing tensor-parallel partials |
| All-gather | rank $i$ holds piece $i$ | every rank holds all pieces, concatenated | assembling sharded parameters |
| Reduce-scatter | rank $i$ holds $x_i$ | rank $i$ holds slice $i$ of $\sum_j x_j$ | sharded gradients |
| All-to-all | rank $i$ holds a piece for every rank | rank $i$ holds the pieces addressed to it | routing tokens to experts |

"Reduce" can use any associative operation (sum, max, min). Training almost always uses sum, and an average is a sum divided by $p$.

Written as plain functions on a list with one entry per rank:

```python
import numpy as np

def all_reduce(bufs):
    total = np.sum(bufs, axis=0)
    return [total.copy() for _ in bufs]

def all_gather(pieces):
    whole = np.concatenate(pieces)
    return [whole.copy() for _ in pieces]

def reduce_scatter(bufs):
    return np.split(np.sum(bufs, axis=0), len(bufs))

rng = np.random.default_rng(0)
x = [rng.standard_normal(8) for _ in range(4)]            # 4 ranks, 8 numbers each

# An all-reduce is exactly a reduce-scatter followed by an all-gather.
two_phase = all_gather(reduce_scatter(x))
assert all(np.allclose(a, b) for a, b in zip(two_phase, all_reduce(x)))
assert reduce_scatter(x)[0].size == 2                     # each rank gets a quarter of the sum
```

The identity in the last lines is the single most useful fact in this chapter:

$$
\text{all-reduce} = \text{reduce-scatter} \;\text{then}\; \text{all-gather}.
$$

It is why ZeRO stage 2 costs no more communication than plain data parallelism: it performs the same two halves, with the parameter update in between.

## A cost model for messages

To compare algorithms we need a model of what a message costs. The standard one has two parameters:

$$
T(n) = \alpha + n\beta
$$

for a message of $n$ bytes, where $\alpha$ is the fixed **latency** of sending anything at all and $\beta$ is the **time per byte**, the inverse of the link's bandwidth. Small messages are dominated by $\alpha$, large ones by $n\beta$. Gradient exchanges are gigabytes, so the bandwidth term usually dominates, but the latency term matters for the many small collectives of tensor parallelism and for very large rank counts.

Throughout, $N$ is the size in bytes of each rank's buffer and $p$ the number of ranks.

## All-reduce the obvious way

The first idea is to pick a root. Everyone sends their buffer to the root, the root adds them up, and sends the total back to everyone.

- The root receives $(p-1)N$ bytes and sends $(p-1)N$ bytes.
- All of it squeezes through the root's link, so the time is about $2(p-1)(\alpha + N\beta)$.

The cost grows linearly with the number of ranks. With 64 GPUs the root handles 63 full copies of the gradient each way. This is the bottleneck that a parameter-server design has, and it is why naive averaging does not scale.

## Ring all-reduce

The ring algorithm removes the bottleneck by making every rank do an equal, small share of the forwarding. Arrange the ranks in a ring so that rank $r$ sends only to rank $r+1$ (wrapping around). Split every rank's buffer into $p$ equal **chunks** of $N/p$ bytes.

<figure>
<svg viewBox="0 0 440 250" width="440" role="img" aria-label="Four ranks arranged in a ring, each sending one chunk to its clockwise neighbour in the same step">
  <defs>
    <marker id="arrow-ring" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M0 0 L10 5 L0 10 z" fill="currentColor"/>
    </marker>
  </defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="60" y="30" width="110" height="50" rx="4"/>
    <rect x="270" y="30" width="110" height="50" rx="4"/>
    <rect x="270" y="150" width="110" height="50" rx="4"/>
    <rect x="60" y="150" width="110" height="50" rx="4"/>
    <path d="M170 55 L268 55" marker-end="url(#arrow-ring)"/>
    <path d="M325 80 L325 148" marker-end="url(#arrow-ring)"/>
    <path d="M270 175 L172 175" marker-end="url(#arrow-ring)"/>
    <path d="M115 150 L115 82" marker-end="url(#arrow-ring)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="115" y="60">rank 0</text><text x="325" y="60">rank 1</text><text x="325" y="180">rank 2</text><text x="115" y="180">rank 3</text>
    <g font-size="12">
      <text x="220" y="46">chunk 0</text><text x="362" y="118">chunk 1</text><text x="220" y="195">chunk 2</text><text x="76" y="118">chunk 3</text>
      <text x="220" y="235">step 1 of the reduce-scatter phase: every link carries one chunk of N/p bytes</text>
    </g>
  </g>
</svg>
<figcaption>Ring all-reduce with four ranks. In every step all links are used at once, each carrying a different chunk, so no rank is a bottleneck.</figcaption>
</figure>

**Phase 1: reduce-scatter.** Follow one chunk, say chunk 0. Rank 0 sends its copy of chunk 0 to rank 1, which adds it to its own chunk 0. Rank 1 sends that running sum to rank 2, which adds its own. After $p - 1$ hops the running sum has collected every rank's contribution, and the rank where it stops holds the complete sum for chunk 0. The same thing happens for every chunk simultaneously, each starting at a different rank, so in each step every rank sends exactly one chunk and receives exactly one. After $p - 1$ steps each rank holds the finished sum for exactly one chunk.

**Phase 2: all-gather.** Now each finished chunk is passed around the ring. A rank that receives a finished chunk stores it and forwards it in the next step. After another $p - 1$ steps every rank has every finished chunk.

### The cost

Each phase has $p - 1$ steps, and in each step a rank sends one chunk of $N/p$ bytes.

$$
\text{bytes sent per rank} = 2\,(p-1)\,\frac{N}{p} = 2N\,\frac{p-1}{p} \;<\; 2N .
$$

$$
T_{\text{ring}} = 2\,(p-1)\left(\alpha + \frac{N}{p}\beta\right)
= \underbrace{2\,(p-1)\,\alpha}_{\text{latency}} \;+\; \underbrace{2\,\frac{p-1}{p}\,N\beta}_{\text{bandwidth}} .
$$

Two things to read off this result:

- **The bandwidth term does not grow with $p$.** It approaches $2N\beta$, the time to send the buffer twice, whether there are 4 ranks or 4,000. Each rank sends less than two buffers' worth in total, which is where the "$2\Psi$" in the ZeRO accounting comes from. This is also essentially the best possible: an all-reduce algorithm cannot move asymptotically fewer bytes per rank.
- **The latency term grows linearly with $p$.** There are $2(p-1)$ sequential steps. For large buffers this is negligible. For small buffers or thousands of ranks it is not.

The simulation below runs the algorithm step by step with explicit sends, then checks both the result and the byte count against the formula.

```python
def ring_all_reduce(bufs):
    """Simulate ring all-reduce. Returns (final buffers, elements sent per rank)."""
    p = len(bufs)
    chunks = [np.array_split(b.astype(float), p) for b in bufs]   # chunks[rank][chunk index]
    sent = [0] * p

    # Phase 1: reduce-scatter. In step s, rank r sends chunk (r - s) mod p to rank r + 1.
    for s in range(p - 1):
        messages = [(r, (r - s) % p, chunks[r][(r - s) % p].copy()) for r in range(p)]
        for r, c, payload in messages:                    # all sends in a step happen together
            chunks[(r + 1) % p][c] += payload             # receiver accumulates
            sent[r] += payload.size
    # Now rank r holds the complete sum for chunk (r + 1) mod p.

    # Phase 2: all-gather. In step s, rank r forwards chunk (r + 1 - s) mod p to rank r + 1.
    for s in range(p - 1):
        messages = [(r, (r + 1 - s) % p, chunks[r][(r + 1 - s) % p].copy()) for r in range(p)]
        for r, c, payload in messages:
            chunks[(r + 1) % p][c] = payload              # receiver overwrites with the finished chunk
            sent[r] += payload.size

    return [np.concatenate(c) for c in chunks], sent

p, n = 8, 64
bufs = [rng.standard_normal(n) for _ in range(p)]
result, sent = ring_all_reduce(bufs)

expected = np.sum(bufs, axis=0)
assert all(np.allclose(r, expected) for r in result)      # every rank ends with the full sum
assert sent == [2 * (p - 1) * n // p] * p                 # 2 (p-1) N / p elements each
assert sent[0] == 112 and sent[0] < 2 * n                 # less than two buffers' worth
```

Compare the load on the busiest rank under the two approaches:

```python
def naive_root_bytes(p, N):
    return 2 * (p - 1) * N            # received plus sent by the root

def ring_bytes_per_rank(p, N):
    return 2 * (p - 1) * N / p

N = 20e9                              # a 10B-parameter gradient in FP16: 20 GB
assert naive_root_bytes(64, N) / 1e9 == 2520.0                   # 2.5 TB through one rank
assert round(ring_bytes_per_rank(64, N) / 1e9, 1) == 39.4        # under 40 GB for every rank
assert round(ring_bytes_per_rank(1024, N) / 1e9, 1) == 40.0      # and it stays there
```

## Tree all-reduce

The ring's weakness is its $2(p-1)$ sequential steps. A tree attacks that. Arrange the ranks in a binary tree. In the reduce phase each rank sends its buffer to its parent, which adds its children's buffers to its own. After about $\log_2 p$ levels the root holds the total. In the broadcast phase the total flows back down. Counting one full-buffer message per level in each direction gives the simple model

$$
T_{\text{tree}} \approx 2 \log_2 p \,\left(\alpha + N\beta\right).
$$

The latency term is logarithmic in $p$ instead of linear. The bandwidth term is worse: whole buffers move at each level instead of chunks.

So neither algorithm dominates. With made-up but plausible link parameters:

```python
import math

def t_ring(p, N, alpha, beta):
    return 2 * (p - 1) * (alpha + (N / p) * beta)

def t_tree(p, N, alpha, beta):
    return 2 * math.log2(p) * (alpha + N * beta)

ALPHA = 20e-6          # 20 microseconds per message (illustrative)
BETA = 1 / 10e9        # a 10 GB/s link (illustrative)

big = 1e9              # a 1 GB gradient bucket
small = 4e3            # a 4 KB metric
assert t_ring(64, big, ALPHA, BETA) < t_tree(64, big, ALPHA, BETA)        # large message: ring
assert t_tree(64, small, ALPHA, BETA) < t_ring(64, small, ALPHA, BETA)    # small message: tree

# For a fixed 1 GB message the ring's latency term eventually catches up as p grows.
assert t_ring(64, big, ALPHA, BETA) < 0.21 < t_ring(4096, big, ALPHA, BETA)
```

Production libraries implement several algorithms and pick per call based on message size, rank count and the physical topology. Refinements narrow the gap from both sides, for example using two complementary trees so that every rank is a leaf in one and an inner node in the other, which balances the load and recovers most of the bandwidth efficiency.

## NCCL

**NCCL** (the NVIDIA Collective Communications Library, pronounced "nickel") is the library that carries out these operations between NVIDIA GPUs. When PyTorch's distributed package is initialized with the `nccl` backend, every gradient all-reduce, FSDP all-gather and tensor-parallel sum is an NCCL call.

What it provides:

- **Collectives**: all-reduce, broadcast, reduce, all-gather and reduce-scatter.
- **Point-to-point** send and receive, from which all-to-all and custom patterns are built.
- **An MPI-like model.** A group of ranks forms a *communicator*. All ranks in it call the same operation, and the library moves the data.

What it does for you:

- **Topology awareness.** At startup NCCL inspects how the GPUs are connected, within the machine and across the network, and builds its rings and trees to follow the fastest paths.
- **Direct GPU-to-GPU transfer.** Data moves from device memory to device memory. The reduction itself (the additions) runs on the GPUs.
- **Integration with CUDA streams.** A collective is enqueued on a stream like a kernel ([CUDA basics](../gpu-performance/cuda-basics)), so it is asynchronous with respect to the host and can overlap with computation on other streams.

```python-norun
# Not run here: requires PyTorch, GPUs and a multi-process launch.
import torch
import torch.distributed as dist

dist.init_process_group(backend="nccl")          # one process per GPU
rank, world = dist.get_rank(), dist.get_world_size()

grad = torch.randn(1_000_000, device=f"cuda:{rank}")
dist.all_reduce(grad, op=dist.ReduceOp.SUM)      # in place: every rank now holds the sum
grad /= world                                    # the average
```

One rule governs correct use: **every rank in a communicator must issue the same sequence of collectives.** If one rank calls all-reduce while another has skipped it, perhaps because of a data-dependent branch or because one process crashed, the others wait for a participant that never arrives. The symptom is not an error message. It is a job that hangs with idle GPUs. Setting the environment variable `NCCL_DEBUG=INFO` makes the library log the topology it found and the transports it chose, which is the first thing to check when communication is unexpectedly slow.

## Interconnects

The parameters $\alpha$ and $\beta$ are set by physical links, and a cluster has several kinds with very different speeds.

**Inside a server**

- **PCIe** connects each GPU to the host. GPU-to-GPU traffic over PCIe shares that path with everything else the host is doing.
- **NVLink** is NVIDIA's direct GPU-to-GPU link, much faster than PCIe. Servers built for training connect all their GPUs through NVLink, often through a switch so that every GPU reaches every other at full speed.

**Between servers**

- **Ethernet with TCP** is the baseline. Data passes through the operating system's network stack on both ends, which costs CPU time and copies.
- **InfiniBand**, and **RoCE** (the same style of transport over Ethernet), support **RDMA**, remote direct memory access. The network card reads from and writes to application memory directly, bypassing the kernel. This lowers $\alpha$ substantially and lets the link run near its rated bandwidth.
- **GPUDirect RDMA** extends this so the network card reads and writes GPU memory directly, without staging data in host RAM.

The general picture: links inside a server are several times faster than links between servers, and the inter-server network is shared among all the GPUs in a machine. Exact figures vary by hardware generation, so look them up for the cluster you are using.

This hierarchy is the reason for the placement rules in [Parallelism strategies](./parallelism-strategies):

| Strategy | Communication pattern | Where it goes |
|---|---|---|
| Tensor parallelism | large all-reduces inside every layer, blocking | within a server, over the fastest links |
| Pipeline parallelism | one small point-to-point transfer per boundary | across servers |
| Data parallelism and FSDP | one model-sized exchange per step, can overlap with compute | across servers |

Collective algorithms respect the hierarchy too. A ring that visits all GPUs in one server before crossing to the next uses the slow inter-server links for only a few of its hops.

## How much does communication cost a training step?

A back-of-envelope estimate, with illustrative link speeds, shows why this matters and what frameworks do about it.

```python
def allreduce_seconds(n_params, bytes_per_param, p, bandwidth_bytes_per_s, alpha=20e-6):
    N = n_params * bytes_per_param
    return t_ring(p, N, alpha, 1 / bandwidth_bytes_per_s)

# Illustrative: 10B parameters, FP16 gradients, 64 ranks, 25 GB/s effective per-rank bandwidth.
t = allreduce_seconds(10e9, 2, 64, 25e9)
assert 1.5 < t < 1.6            # about 1.6 s per step just to average gradients
```

If a training step computes for two seconds, an extra second and a half of communication would nearly halve throughput. Three techniques keep that from happening:

- **Overlap.** Gradients for the last layers are ready long before backpropagation reaches the first. Frameworks start all-reducing each group of gradients as soon as it exists, so communication runs concurrently with the rest of the backward pass.
- **Send fewer bytes.** FP16 or BF16 gradients are half the size of FP32. Accumulating gradients over several micro-steps before synchronizing divides the number of exchanges.
- **Faster or more links.** Using several network interfaces per server raises effective bandwidth.

When overlap is perfect and communication is shorter than the computation it hides behind, it costs nothing. When it is longer, the excess is added to every step.

## Common traps

- **Thinking all-reduce cost grows with the number of GPUs.** With a ring, the bandwidth term is nearly constant in $p$. What grows is the latency term, and the chance that one slow link holds everyone back.
- **Ignoring latency for small messages.** Tensor parallelism issues many modest collectives, where $\alpha$ and the number of steps matter more than bandwidth.
- **Mismatched collectives.** A rank that skips or reorders a call hangs the whole group without an error.
- **Assuming the ring is as fast as its average link.** It is as fast as its slowest link, since every chunk crosses every link.
- **Measuring communication by wall time without accounting for overlap.** A collective that takes a second but overlaps fully with compute costs nothing. One that takes 100 ms and blocks costs 100 ms.
- **Using a slow transport by accident.** A misconfigured job can fall back to TCP sockets on a cluster with RDMA available. The logs from `NCCL_DEBUG=INFO` show which transport is in use.

## Explain it simply

Eight people sit in a circle, each with a long list of numbers, and they need everyone to end up with the list of totals. The clumsy way is for everyone to hand their whole list to one person, who adds everything up and copies the answer out seven times. That one person is swamped. The clever way is for everyone to cut their list into eight strips. On each beat of a drum, every person passes one strip to the neighbour on their right, who adds it to their own matching strip and passes the running total on at the next beat. After seven beats each person holds one finished strip of totals. Seven more beats of passing finished strips around, and everyone has all of them. Nobody ever handles more than about two lists' worth of paper, no matter how big the circle gets. The circle just needs more beats, which only matters when the lists are short. NCCL is the software that organizes this passing for GPUs, and it studies how the GPUs are wired so that neighbours in the circle are the ones with the fastest connections.

## Practice questions

1. Define all-reduce, all-gather and reduce-scatter in terms of what each rank holds before and after.
2. Show that an all-reduce can be built from a reduce-scatter and an all-gather. Why does this matter for ZeRO?
3. In the $\alpha$-$\beta$ model, what do the two parameters represent, and which dominates for a 10 GB message?
4. Why does all-reduce through a single root scale poorly?
5. Derive the number of bytes each rank sends in a ring all-reduce and the total time.
6. For $p = 4$ and $N = 12$ GB, how many bytes does each rank send in a ring all-reduce? What about $p = 400$?
7. Which term of the ring cost grows with $p$, and when does a tree algorithm win?
8. What is NCCL, and name three things it handles for the framework.
9. A distributed job hangs with all GPUs idle and no error. Give a likely cause related to collectives.
10. Why is tensor parallelism confined to a server while data parallelism spans servers, in terms of link properties and communication patterns?

::: details Answers
1. All-reduce: rank $i$ holds $x_i$ before and every rank holds $\sum_i x_i$ after. All-gather: rank $i$ holds piece $i$ before and every rank holds the concatenation of all pieces after. Reduce-scatter: rank $i$ holds $x_i$ before and holds only slice $i$ of $\sum_j x_j$ after.
2. Reduce-scatter leaves rank $i$ with slice $i$ of the sum. All-gather then gives every rank all slices, which is the full sum on every rank. ZeRO stages 1 and 2 use these same two halves (reduce-scatter gradients, update, all-gather parameters), so they cost the same communication as the all-reduce of plain data parallelism.
3. $\alpha$ is the fixed latency per message and $\beta$ the time per byte (inverse bandwidth). For 10 GB the $n\beta$ term dominates by many orders of magnitude.
4. The root must receive and send $p - 1$ full buffers through its own link, so its load and the total time grow linearly with $p$ while other links sit idle.
5. Buffers are split into $p$ chunks of $N/p$. Reduce-scatter takes $p-1$ steps and all-gather another $p-1$, with each rank sending one chunk per step: $2(p-1)N/p$ bytes. Each step costs $\alpha + (N/p)\beta$, so $T = 2(p-1)\alpha + 2\frac{p-1}{p}N\beta$.
6. $p = 4$: $2 \times 3 \times 12 / 4 = 18$ GB. $p = 400$: $2 \times 399 \times 12 / 400 = 23.94$ GB. Both are under $2N = 24$ GB.
7. The latency term $2(p-1)\alpha$. A tree needs only about $2\log_2 p$ steps, so it wins when messages are small or $p$ is very large, where latency outweighs the tree's poorer bandwidth use.
8. NVIDIA's library of collective and point-to-point communication routines for GPUs. It detects topology and builds rings and trees along fast paths, transfers directly between GPU memories using the best available transport, chooses algorithms by message size and rank count, and runs operations asynchronously on CUDA streams.
9. The ranks did not all issue the same sequence of collectives: one skipped a call because of a data-dependent branch, or one process died or stalled. The remaining ranks block forever waiting for it.
10. Tensor parallelism issues several large, blocking all-reduces per layer, so it needs high bandwidth and low latency, which the direct GPU-to-GPU links inside a server provide. Data parallelism exchanges once per step and can overlap that exchange with computation, so the slower shared links between servers are acceptable.
:::

## Further reading

- [NVIDIA NCCL documentation](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html). The primary source for the API, communicators, supported collectives and environment variables.
- [NCCL source repository](https://github.com/NVIDIA/nccl). Implementation and release notes.
- Sylvain Jeaugey, [Massively Scale Your Deep Learning Training with NCCL 2.4](https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/). Explains rings versus double binary trees and why latency matters at high rank counts.
- Pitch Patarasuk and Xin Yuan, [Bandwidth Optimal All-reduce Algorithms for Clusters of Workstations](https://www.cs.fsu.edu/~xyuan/paper/09jpdc.pdf). The analysis behind the ring algorithm's bandwidth optimality.
- [PyTorch documentation: Distributed communication package](https://pytorch.org/docs/stable/distributed.html). Backends, process groups and the collective functions exposed to Python.
- Samyam Rajbhandari and coauthors, [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054). Section on communication volume, which uses the all-reduce decomposition described here.
- [MPI Forum: MPI standard documents](https://www.mpi-forum.org/docs/). The definitions of collective operations that NCCL's interface follows.
