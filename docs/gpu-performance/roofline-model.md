---
title: "The roofline model"
description: "Arithmetic intensity and the roofline model, with worked numbers for elementwise ops, matrix multiply and attention, and why FlashAttention-style tiling helps."
---

# The roofline model

The **roofline model** predicts the best speed a kernel can reach on given hardware from its **arithmetic intensity**: the number of operations it performs per byte it moves. Below a threshold a kernel is memory-bound, above it compute-bound.

## Where this fits

[GPU architecture and the memory hierarchy](./gpu-architecture) ended with a claim: most GPU operations are limited by memory bandwidth, not arithmetic. The roofline model is the tool that makes that claim quantitative. With two numbers about the hardware and two numbers about a kernel, it predicts an upper bound on the kernel's speed and tells you which resource sets the bound. That tells you what kind of optimization can help before you write any code.

This chapter applies the model to the three operations that make up a transformer ([Transformers in detail](../llms/transformers)): elementwise operations, matrix multiplication and attention. It then explains tiling, the idea behind FlashAttention, as a way of moving a kernel along the roofline. The same arithmetic explains why single-request decoding is slow per FLOP ([Prefill, decode and the KV cache](../inference-serving/prefill-and-decode)) and why batching helps ([Continuous batching and scheduling](../inference-serving/batching-and-scheduling)). The kernels themselves are written in [CUDA basics](./cuda-basics) and [Writing kernels with Triton](./triton).

## Two ceilings

A kernel does two things: arithmetic, and moving bytes between main memory and the arithmetic units. The hardware has a maximum rate for each.

- $\pi$: peak arithmetic rate, in FLOP/s (floating-point operations per second).
- $\beta$: peak memory bandwidth, in bytes/s.

Suppose a kernel performs $W$ FLOPs in total and must move $Q$ bytes to and from main memory. It cannot finish faster than the arithmetic allows, $W/\pi$, and it cannot finish faster than the memory traffic allows, $Q/\beta$. So

$$
T \ge \max\!\left(\frac{W}{\pi},\ \frac{Q}{\beta}\right).
$$

## Arithmetic intensity

Divide the work by the traffic to get a property of the kernel alone:

$$
I = \frac{W}{Q} \quad \text{FLOP per byte}.
$$

This is the **arithmetic intensity**: how much computing the kernel does with each byte it touches. Rewriting the time bound as a bound on achieved FLOP/s, $P = W/T$:

$$
P \le \min(\pi,\ \beta \cdot I).
$$

That is the whole model. Plot $P$ against $I$ on log-log axes and you get a line rising with slope $\beta$ until it hits a flat ceiling at $\pi$. The shape looks like a roof, which gives the model its name.

The corner is at the **ridge point**

$$
I^{*} = \frac{\pi}{\beta}.
$$

- If $I < I^{*}$ the kernel is **memory-bound**. Faster arithmetic units would not help. Only moving fewer bytes, or having more bandwidth, would.
- If $I > I^{*}$ the kernel is **compute-bound**. It is already using the arithmetic units as fully as it can, and reducing memory traffic further gains nothing.

For concrete numbers this chapter uses the NVIDIA A100 80 GB, because its figures are published: $\pi = 312$ TFLOPS for FP16 on tensor cores and $\beta = 2{,}039$ GB/s (datasheet, see Further reading). Its ridge point is

$$
I^{*} = \frac{312 \times 10^{12}}{2.039 \times 10^{12}} \approx 153\ \text{FLOP/byte}.
$$

```python
PI = 312e12        # A100 peak FP16 tensor-core FLOP/s (NVIDIA datasheet)
BETA = 2.039e12    # A100 80GB memory bandwidth in bytes/s (NVIDIA datasheet)

def ridge(pi=PI, beta=BETA):
    return pi / beta

def roofline(intensity, pi=PI, beta=BETA):
    """Upper bound on achieved FLOP/s for a kernel of the given arithmetic intensity."""
    return min(pi, beta * intensity)

def regime(intensity, pi=PI, beta=BETA):
    return "memory-bound" if intensity < ridge(pi, beta) else "compute-bound"

assert round(ridge()) == 153
assert roofline(1.0) == BETA          # at 1 FLOP/byte you get exactly beta FLOP/s
assert roofline(10_000) == PI         # far right of the ridge you get the peak
```

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 620 290" width="620" role="img" aria-label="Log-log roofline plot for an A100 with points for elementwise add, matrix-vector product, naive attention, tiled attention and large matrix multiply">
  <g fill="none" stroke="currentColor" stroke-width="1.2">
    <path d="M70 30 L70 230 L580 230"/>
  </g>
  <path d="M70 214.5 L388.5 55.3 L570 55.3" fill="none" stroke="currentColor" stroke-width="3"/>
  <path d="M388.5 55.3 L388.5 230" fill="none" stroke="currentColor" stroke-width="1" stroke-dasharray="5 4"/>
  <g fill="currentColor">
    <circle cx="92" cy="203.4" r="5"/>
    <circle cx="170" cy="164.5" r="5"/>
    <circle cx="320.5" cy="89.3" r="5"/>
    <circle cx="381" cy="58.8" r="5"/>
    <circle cx="483.5" cy="55.3" r="5"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="100" y="222">add</text>
    <text x="180" y="180">matrix-vector</text>
    <text x="328" y="106">naive attention</text>
    <text x="270" y="48">tiled attention</text>
    <text x="440" y="44">matmul, n = 4096</text>
    <text x="394" y="222">ridge, 153</text>
    <text x="150" y="110">slope = bandwidth</text>
    <text x="470" y="76">peak arithmetic</text>
    <text x="230" y="275">arithmetic intensity (FLOP per byte, log scale)</text>
    <text x="14" y="20">attainable FLOP/s (log scale)</text>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle">
    <text x="70" y="248">0.1</text><text x="170" y="248">1</text><text x="270" y="248">10</text><text x="370" y="248">100</text><text x="470" y="248">1000</text><text x="570" y="248">10000</text>
  </g>
</svg>
</div>
<figcaption>Roofline for the A100 figures used in this chapter. Each dot is a kernel from the worked examples below. Kernels left of the ridge are limited by the sloped line, kernels right of it by the flat one.</figcaption>
</figure>

To place a kernel on the plot you need $W$ and $Q$. The next three sections count them. All use FP16 data, 2 bytes per number.

## Worked example: elementwise operations

For `c = a + b` on $n$ elements:

- $W = n$ (one addition each).
- $Q = 3 \cdot 2n = 6n$ bytes (read `a`, read `b`, write `c`).
- $I = 1/6 \approx 0.17$ FLOP/byte.

That is about 900 times below the ridge. The bound is $\beta \cdot I \approx 340$ GFLOP/s, which is 0.11% of the 312 TFLOPS peak. An elementwise operation on a large tensor leaves the arithmetic units almost entirely idle.

```python
BYTES = 2   # FP16

def add_intensity():
    flops_per_elem = 1
    bytes_per_elem = 3 * BYTES
    return flops_per_elem / bytes_per_elem

assert regime(add_intensity()) == "memory-bound"
assert round(roofline(add_intensity()) / 1e9) == 340          # GFLOP/s
assert round(100 * roofline(add_intensity()) / PI, 2) == 0.11  # percent of peak
```

### Fusion

Consider `y = relu(a * x + b)` written as three separate operations. Each one reads its inputs from main memory and writes a full-size result back: a multiply ($3$ tensors of traffic), an add ($3$) and a ReLU ($2$), for $8 \cdot 2n = 16n$ bytes. A **fused** kernel computes the whole expression per element in registers. It reads `a`, `x`, `b` and writes `y`: $4 \cdot 2n = 8n$ bytes. The arithmetic is identical, the traffic halves, and for a memory-bound kernel the time halves with it.

```python
def unfused_bytes(n):   # mul: read a, x, write t1; add: read t1, b, write t2; relu: read t2, write y
    return (3 + 3 + 2) * BYTES * n

def fused_bytes(n):     # read a, x, b; write y
    return 4 * BYTES * n

n = 10**8
speedup = (unfused_bytes(n) / BETA) / (fused_bytes(n) / BETA)
assert speedup == 2.0
```

This is why compilers for ML (and hand-written kernels) fuse chains of elementwise operations, and why "the same FLOPs" can differ in speed by integer factors.

[ML compilers and runtimes](./compilers-and-runtimes#operator-fusion) implements fusion as a pass over a graph.

## Worked example: matrix multiplication

For $C = AB$ with square $n \times n$ matrices:

- $W = 2n^3$ ($n^2$ outputs, each a dot product with $n$ multiplies and about $n$ adds).
- $Q = 3 \cdot 2n^2 = 6n^2$ bytes, **if** each matrix crosses main memory only once.
- $I = \dfrac{2n^3}{6n^2} = \dfrac{n}{3}$ FLOP/byte.

Intensity grows with $n$. Work grows as volume and traffic as surface. Setting $n/3 = 153$ gives a break-even size of about $n = 459$: larger matrices are compute-bound on this hardware, smaller ones are memory-bound.

```python
def matmul_intensity(m, k, n):
    """(m x k) @ (k x n), each operand and the result crossing main memory once."""
    flops = 2 * m * k * n
    bytes_moved = BYTES * (m * k + k * n + m * n)
    return flops / bytes_moved

assert abs(matmul_intensity(4096, 4096, 4096) - 4096 / 3) < 1e-9
assert regime(matmul_intensity(4096, 4096, 4096)) == "compute-bound"
assert regime(matmul_intensity(64, 64, 64)) == "memory-bound"

break_even = next(n for n in range(1, 10_000) if regime(matmul_intensity(n, n, n)) == "compute-bound")
assert break_even == 460
```

This is the reason large matrix multiplications are the one place a GPU reliably approaches its peak, and why tensor cores were worth building.

### The matrix-vector case and batch size

Now shrink one dimension. Multiplying a $d \times d$ weight matrix by a single vector, which is what a linear layer does for one token of one request:

- $W = 2d^2$, $Q \approx 2d^2$ bytes (reading the weights dominates), so $I \approx 1$ FLOP/byte.

Deeply memory-bound, at well under 1% of peak. The weights are read in full and used once. With a batch of $B$ vectors the same weights are read once and used $B$ times, so $I \approx B$ until other terms matter.

```python
d = 8192
assert 0.99 < matmul_intensity(d, d, 1) < 1.0           # one vector: about 1 FLOP/byte
assert 31 < matmul_intensity(d, d, 32) < 32             # batch of 32: about 32 FLOP/byte
assert regime(matmul_intensity(d, d, 32)) == "memory-bound"
assert regime(matmul_intensity(d, d, 256)) == "compute-bound"
```

This single calculation explains a central fact of LLM serving. Generating one token for one request is a sequence of matrix-vector products that must stream all the weights through the chip. Its cost is set almost entirely by bandwidth, and adding more requests to the batch is nearly free until the intensity reaches the ridge. See [Latency and throughput models](../inference-serving/latency-and-throughput).

## Worked example: attention

Take one attention head with sequence length $N$ and head dimension $d$. The textbook computation is

$$
S = QK^{\top} \in \mathbb{R}^{N \times N}, \qquad P = \operatorname{softmax}(S), \qquad O = PV.
$$

**Work.** $QK^{\top}$ costs $2N^2 d$, $PV$ costs $2N^2 d$, and the softmax a few operations per entry of $S$ (call it $5N^2$). Total $W \approx (4d + 5)N^2$.

**Traffic, done naively.** Each step is a separate kernel, and the $N \times N$ intermediates are too large for on-chip memory, so they go to main memory and come back:

- write $S$, read $S$ for the softmax, write $P$, read $P$ for the second product: $4 \cdot 2N^2 = 8N^2$ bytes;
- read $Q$, $K$, $V$ and write $O$: $4 \cdot 2Nd = 8Nd$ bytes.

For $N \gg d$ the quadratic term dominates and

$$
I_{\text{naive}} \approx \frac{(4d+5)N^2}{8N^2} \approx \frac{d}{2}.
$$

With a typical $d = 64$ that is about 32 FLOP/byte, well left of the ridge. Naive attention is memory-bound, limited to about a fifth of peak on this hardware, and the reason is not the matrix multiplications. It is the round trips of $S$ and $P$ through main memory.

```python
def attention_naive(N, d):
    flops = (4 * d + 5) * N * N
    bytes_moved = BYTES * (4 * N * N + 4 * N * d)
    return flops / bytes_moved

I_naive = attention_naive(N=4096, d=64)
assert 32 < I_naive < 33
assert regime(I_naive) == "memory-bound"
assert round(100 * roofline(I_naive) / PI) == 21      # percent of peak
```

## Tiling: why FlashAttention helps

The fix is to never materialize $S$ and $P$ in main memory. Process the problem in **tiles** small enough that a tile of $Q$, a tile of $K$, a tile of $V$ and the tile of scores between them all fit in an SM's on-chip memory at once. For each tile, compute the scores, apply the softmax, multiply by the tile of $V$ and accumulate into the output, all without leaving SRAM. Only $Q$, $K$, $V$ and $O$ ever cross main memory.

There is one obstacle. Softmax normalizes over an entire row of $S$, and a tile sees only part of the row. FlashAttention handles this with an **online softmax**: keep, per row, the running maximum $m$ and the running sum of exponentials $\ell$. When a new tile arrives with a larger maximum, rescale what has been accumulated so far by $e^{m_{\text{old}} - m_{\text{new}}}$ and continue. At the end divide by $\ell$. The result is exactly the same attention output, not an approximation.

The following NumPy version shows the algorithm. It is about the control flow and the arithmetic, not speed: NumPy on a CPU has no SRAM tiles to exploit.

```python
import numpy as np

def attention_reference(Q, K, V):
    S = Q @ K.T
    S = S - S.max(axis=1, keepdims=True)
    P = np.exp(S)
    P /= P.sum(axis=1, keepdims=True)
    return P @ V

def attention_tiled(Q, K, V, q_tile, k_tile):
    """Exact attention without ever forming the full N x N score matrix."""
    N, d = Q.shape
    O = np.zeros_like(V)
    for i in range(0, N, q_tile):                     # one tile of queries at a time
        Qi = Q[i:i + q_tile]
        m = np.full((Qi.shape[0], 1), -np.inf)        # running row maximum
        l = np.zeros((Qi.shape[0], 1))                # running sum of exponentials
        acc = np.zeros((Qi.shape[0], V.shape[1]))     # running unnormalized output
        for j in range(0, K.shape[0], k_tile):        # sweep tiles of keys and values
            S = Qi @ K[j:j + k_tile].T                # small: q_tile x k_tile
            m_new = np.maximum(m, S.max(axis=1, keepdims=True))
            scale = np.exp(m - m_new)                 # rescale old partial results
            Pt = np.exp(S - m_new)
            l = l * scale + Pt.sum(axis=1, keepdims=True)
            acc = acc * scale + Pt @ V[j:j + k_tile]
            m = m_new
        O[i:i + q_tile] = acc / l
    return O

rng = np.random.default_rng(0)
Qm, Km, Vm = (rng.standard_normal((50, 8)) for _ in range(3))
assert np.allclose(attention_tiled(Qm, Km, Vm, q_tile=16, k_tile=7), attention_reference(Qm, Km, Vm))
```

**Traffic, tiled.** $Q$ is read once and $O$ written once: $4Nd$ bytes. In a simple model, $K$ and $V$ are streamed from main memory once for every tile of queries. With $B_q$ query rows per tile there are $N/B_q$ sweeps of $4Nd$ bytes each:

$$
Q_{\text{tiled}} \approx 4Nd + \frac{4N^2 d}{B_q}, \qquad
I_{\text{tiled}} \approx \frac{(4d+5)N^2}{4N^2 d / B_q} \approx B_q .
$$

So in this model the intensity of tiled attention is roughly the number of query rows that fit in a tile. With $d = 64$ and tiles of 128 rows, the four tiles ($Q$, $K$, $V$ at 16 KB each and a $128 \times 128$ score tile at 32 KB) occupy 80 KB, which fits in the 192 KB of SRAM per SM that the FlashAttention paper cites for the A100.

```python
def attention_tiled_intensity(N, d, q_tile):
    flops = (4 * d + 5) * N * N
    bytes_moved = BYTES * (2 * N * d + (N / q_tile) * 2 * N * d)
    return flops / bytes_moved

def tile_bytes(d, q_tile, k_tile):
    return BYTES * (q_tile * d + 2 * k_tile * d + q_tile * k_tile)

assert tile_bytes(64, 128, 128) == 80 * 1024              # fits in 192 KB of SRAM

I_tiled = attention_tiled_intensity(N=4096, d=64, q_tile=128)
assert 126 < I_tiled < 131
assert round(roofline(I_tiled) / roofline(I_naive), 1) == 3.9   # model speedup at equal FLOPs
```

The model predicts roughly a fourfold gain for these sizes, from doing exactly the same arithmetic with less traffic. Treat that figure as an illustration of the mechanism and not as a benchmark. Real kernels differ in tile sizes, cache behaviour and how the softmax is counted. The paper's own analysis states the result asymptotically: standard attention needs $\Theta(Nd + N^2)$ accesses to main memory, while FlashAttention needs $\Theta(N^2 d^2 / M)$ for on-chip memory of size $M$ with $d \le M \le Nd$. Larger fast memory means larger tiles and less traffic.

Two more consequences are worth remembering.

- **Memory capacity.** The naive version stores an $N \times N$ matrix per head. Tiling removes it, so memory use becomes linear in $N$. For long sequences this matters as much as speed.
- **Training.** The backward pass needs $S$ and $P$. FlashAttention recomputes them tile by tile from $Q$, $K$, $V$ and the saved normalization statistics instead of storing them. It spends extra FLOPs to save traffic and comes out ahead, because FLOPs were the abundant resource. The same trade appears as activation checkpointing in [Data parallelism, FSDP and ZeRO](../distributed-training/data-parallel-and-fsdp).

Tiling is not specific to attention. Blocked matrix multiplication uses the same idea, and it is what justifies the assumption above that each matrix "crosses main memory once". Any kernel whose intermediate results are larger than fast memory but can be consumed in pieces is a candidate.

The causal tiling and the recomputation-based backward pass are derived in [Modern LLM architectures](../llms/modern-architectures#flashattention-the-algorithm).

## How to use the model

1. **Count $W$ and $Q$** for the kernel as implemented, including every intermediate that is written out and read back.
2. **Compute $I$** and compare with the ridge point of your hardware and data type.
3. **Pick the lever.**
   - Memory-bound: reduce bytes. Fuse operations, tile, use a narrower data type, increase batch so that weights are reused.
   - Compute-bound: reduce FLOPs or raise $\pi$. Use tensor-core data types, a cheaper algorithm, or more hardware.
4. **Measure** and compare achieved FLOP/s with the bound. If you are far below the roof, something outside the model is in the way, usually overhead ([Profiling ML workloads](./profiling)).

The ridge point moves with the data type. In FP32 without tensor cores the A100's datasheet peak is 19.5 TFLOPS, giving a ridge of about 9.6 FLOP/byte. A kernel can be memory-bound in FP16 and compute-bound in FP32 on the same chip.

```python
ridge_fp32 = ridge(pi=19.5e12)
assert 9.5 < ridge_fp32 < 9.6
assert regime(I_naive) == "memory-bound"                     # FP16 tensor cores
assert regime(I_naive / 2, pi=19.5e12) == "compute-bound"    # FP32: 4 bytes/number halves I
```

## Common traps

- **Counting FLOPs only.** Two implementations with identical FLOP counts can differ by large factors. FLOPs predict time only for compute-bound kernels.
- **Forgetting intermediates.** The inputs and outputs of naive attention are small. Its traffic comes from $S$ and $P$, which never appear in the function signature.
- **Treating the roof as a prediction.** It is an upper bound. Latency of small kernels, divergence, poor access patterns and launch overhead all push real performance below it.
- **Using the wrong $\pi$.** Peak arithmetic depends on data type and on whether the operation can use tensor cores. An elementwise kernel cannot.
- **Optimizing the wrong side.** Buying faster arithmetic for a memory-bound kernel, or shaving bytes from a compute-bound one, changes nothing.
- **Assuming intensity is fixed.** It depends on problem size (matmul), batch size (linear layers) and implementation (tiling, fusion).

## Explain it simply

Imagine a kitchen with a very fast chef and one narrow door to the pantry. If a dish needs a lot of chopping per ingredient, the chef is the limit, and a faster chef helps. If a dish is just "take each item out and put it on a plate", the chef is barely working and the door is the limit. The roofline model is a way to work out, for any recipe, which of the two is holding things up, by asking how much work is done per item carried through the door. Adding two lists of numbers is a "door" recipe. Multiplying big matrices is a "chef" recipe. Attention done the obvious way carries a huge tray of half-finished food back to the pantry and out again several times. FlashAttention cuts the recipe into small portions that fit on the counter, finishes each portion completely before fetching the next, and so walks through the door far less often.

## Practice questions

1. Define arithmetic intensity and the ridge point. What do you conclude when a kernel's intensity is below the ridge?
2. Compute the intensity of `c = a + b` in FP32. Using $\beta = 2{,}039$ GB/s, what is the roofline bound in GFLOP/s?
3. Derive the intensity of an $n \times n$ FP16 matrix multiply. Why does it grow with $n$?
4. A linear layer with a $d \times d$ weight matrix is applied to a batch of $B$ vectors. Roughly what is its intensity, and what does that imply for serving one request at a time?
5. Why is naive attention memory-bound even though it consists mostly of matrix multiplications?
6. What problem does the online softmax solve, and what two running quantities does it keep per row?
7. In the simple tiled model, what determines the intensity of tiled attention, and what hardware resource limits it?
8. Three elementwise operations are applied in sequence to a large tensor. By what factor does fusing them reduce memory traffic if each takes one input and produces one output?
9. A kernel has intensity 30 FLOP/byte. On the A100 figures in this chapter, is it memory-bound in FP16 on tensor cores? What about against the 19.5 TFLOPS FP32 peak (assume the intensity halves because numbers are twice as wide)?
10. A measured kernel achieves 5% of its roofline bound. Name two things the model does not account for that could explain the gap.

::: details Answers
1. Intensity is FLOPs performed per byte moved to or from main memory, $I = W/Q$. The ridge point is $\pi/\beta$, the intensity at which the bandwidth limit and the arithmetic limit coincide. Below it the kernel is memory-bound: speed is $\beta I$ and only reducing traffic or increasing bandwidth helps.
2. One FLOP per 12 bytes, so $I = 1/12$. The bound is $2{,}039 / 12 \approx 170$ GFLOP/s.
3. $W = 2n^3$, $Q = 3 \cdot 2 n^2$, so $I = n/3$. Work scales with the cube of the size and data with the square, so each byte takes part in more operations as $n$ grows.
4. About $B$ FLOP/byte (weights read once, used $B$ times). At $B = 1$ the layer is deeply memory-bound, so single-request decoding runs at a tiny fraction of peak and adding requests to the batch costs little extra time until $B$ approaches the ridge.
5. Because the $N \times N$ score and probability matrices are written to main memory and read back between steps. That is about $8N^2$ bytes of traffic for about $4dN^2$ FLOPs, an intensity near $d/2$, below the ridge for typical head sizes.
6. Softmax needs the whole row, but a tile contains only part of it. The online softmax keeps a running maximum and a running sum of exponentials for each row and rescales earlier partial results whenever the maximum increases, giving an exact result.
7. Roughly the number of query rows per tile, since keys and values are re-read once per query tile. The tile must fit in the on-chip SRAM of an SM, so SRAM size limits it.
8. Unfused: 3 reads and 3 writes of the full tensor, 6 units. Fused: 1 read and 1 write, 2 units. A factor of 3.
9. FP16: $30 < 153$, memory-bound. FP32: intensity about 15, ridge about 9.6, so compute-bound.
10. Kernel launch and framework overhead for small tensors, poor memory access patterns (uncoalesced or cache-unfriendly), branch divergence, time spent waiting for the CPU or the data loader, or the kernel not using tensor cores so the true $\pi$ is lower.
:::

## Further reading

- Samuel Williams, Andrew Waterman and David Patterson, [Roofline: An Insightful Visual Performance Model for Floating-Point Programs and Multicore Architectures](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html). The original technical report, free from UC Berkeley EECS.
- Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra and Christopher Ré, [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135). Tiling, the online softmax, recomputation in the backward pass, and the access-count theorem quoted above.
- Tri Dao, [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691). Refinements to how the tiled work is split across threads.
- [NVIDIA A100 datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf). Source for the peak FLOP/s and bandwidth figures.
- Horace He, [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html). Measured examples of memory-bound elementwise operations and the effect of fusion.
