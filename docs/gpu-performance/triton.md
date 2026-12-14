---
title: "Writing kernels with Triton"
description: "Triton's block-program model for GPU kernels: program ids, masked loads, fusion, tiling and autotuning, with a NumPy emulation and when to write a kernel."
---

# Writing kernels with Triton

**Triton** is a Python-based language and compiler for writing GPU kernels. Instead of programming individual threads as in CUDA, you write a program for one block of data and Triton handles the thread-level details, which makes custom fused kernels much easier to write.

## Where this fits

[CUDA basics](./cuda-basics) showed kernels written one thread at a time. That model gives full control, and with it full responsibility: you arrange coalesced access, manage shared memory, place barriers and choose launch shapes yourself. [The roofline model](./roofline-model) showed that the big wins in ML kernels come from two structural moves, fusion and tiling. Triton is a Python-embedded language designed so that those two moves are easy to express while the thread-level details are left to a compiler.

It matters for two reasons. It is a practical way for an ML engineer to write a custom GPU kernel without leaving Python, and it is the code that PyTorch's compiler generates for GPUs, so reading Triton helps you understand what `torch.compile` did to your model. The decision of *whether* to write a kernel at all belongs to [Profiling ML workloads](./profiling).

The Triton code in this chapter is illustrative and **is not executed by this book's test suite**: it needs the `triton` package and a GPU. It is fenced so the test runner skips it. Each kernel is paired with a NumPy emulation of the same logic that does run.

## The idea: program a block, not a thread

In CUDA the unit you write code for is one thread handling one element. In Triton the unit is one **program** handling one **block** of elements. Inside a program you work with whole blocks at once, using array-style operations much like NumPy. The launch creates a grid of programs, and each one asks "which program am I?" and derives which block of data is its own.

| | CUDA | Triton |
|---|---|---|
| You write code for | one thread | one program (a block of data) |
| Values in the kernel | scalars | small tensors of fixed, compile-time size |
| Identity | `blockIdx`, `threadIdx` | `tl.program_id(axis)` |
| Out-of-range handling | `if (i < n)` | `mask=` on loads and stores |
| Shared memory, barriers, coalescing | written by hand | decided by the compiler |

A Triton program corresponds roughly to a CUDA block. What Triton removes is the layer beneath: how the block's work is spread over threads and warps.

## A first kernel: vector add

```python-norun
# Not run here: requires the triton package and a GPU.
import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)                  # which program am I?
    offsets = pid * BLOCK + tl.arange(0, BLOCK)  # the indices this program owns
    mask = offsets < n                           # the last block may run past the end
    x = tl.load(x_ptr + offsets, mask=mask)      # a block of BLOCK values
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)

def add(x, y):
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)               # ceil(n / BLOCK) programs
    add_kernel[grid](x, y, out, n, BLOCK=1024)
    return out
```

Reading it line by line:

- `@triton.jit` compiles the function to GPU code the first time it is called.
- Tensor arguments arrive as pointers to their first element. Indexing is pointer plus offset.
- `tl.program_id(axis=0)` is this program's position in the launch grid.
- `tl.arange(0, BLOCK)` is a block of consecutive integers. Adding the block's start gives the global indices this program is responsible for. `BLOCK` is a `tl.constexpr`: a compile-time constant, so block shapes are known to the compiler.
- `mask` replaces the CUDA bounds guard. Masked-off lanes are not read or written.
- `add_kernel[grid](...)` launches one program per grid entry.

Because the offsets are consecutive, the compiler can emit coalesced accesses without being asked.

### Emulating the model in NumPy

The model is simple enough to emulate. The helpers below mimic masked `load` and `store` on a flat buffer, and a "launch" is a loop over program ids. On a GPU the programs would run in parallel.

```python
import numpy as np

def cdiv(a, b):
    """Ceiling division, as used to size a launch grid."""
    return (a + b - 1) // b

def load(buf, offsets, mask, other=0.0):
    """Masked load: lanes where mask is False get `other` and never touch memory."""
    out = np.full(offsets.shape, other, dtype=buf.dtype)
    out[mask] = buf[offsets[mask]]
    return out

def store(buf, offsets, values, mask):
    buf[offsets[mask]] = values[mask]

def add_program(pid, x, y, out, n, BLOCK):
    offsets = pid * BLOCK + np.arange(BLOCK)
    mask = offsets < n
    store(out, offsets, load(x, offsets, mask) + load(y, offsets, mask), mask)

def launch_add(x, y, BLOCK=8):
    n = x.size
    out = np.empty_like(x)
    for pid in range(cdiv(n, BLOCK)):        # the launch grid
        add_program(pid, x, y, out, n, BLOCK)
    return out

xs = np.arange(21, dtype=np.float32)         # 21 is not a multiple of 8: the mask matters
ys = np.ones(21, dtype=np.float32)
assert np.array_equal(launch_add(xs, ys), xs + ys)
assert cdiv(21, 8) == 3
```

## Fusion: a row-wise softmax

Written with separate framework operations, a softmax over each row of a matrix reads and writes the matrix several times: find the row maximum, subtract it, exponentiate, sum, divide. Each step is a memory-bound pass over main memory. A fused kernel loads each row once, does all five steps on the block while it sits in fast memory, and stores it once. By the accounting in [The roofline model](./roofline-model), that reduces traffic from several passes to a single read and a single write.

In Triton, fusion is just writing the steps one after another inside a program.

```python-norun
# Not run here: requires the triton package and a GPU.
@triton.jit
def softmax_kernel(in_ptr, out_ptr, row_stride, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(axis=0)                       # one program per row
    cols = tl.arange(0, BLOCK)                        # BLOCK >= n_cols, a power of two
    mask = cols < n_cols
    x = tl.load(in_ptr + row * row_stride + cols, mask=mask, other=-float("inf"))
    x = x - tl.max(x, axis=0)                         # stabilize: largest entry becomes 0
    num = tl.exp(x)                                   # padding lanes: exp(-inf) = 0
    out = num / tl.sum(num, axis=0)
    tl.store(out_ptr + row * row_stride + cols, out, mask=mask)

# launch: softmax_kernel[(n_rows,)](x, y, x.stride(0), n_cols, BLOCK=triton.next_power_of_2(n_cols))
```

The one subtle line is the load. The block size is rounded up to a power of two, so some lanes fall beyond the end of the row. They are filled with $-\infty$, which contributes $e^{-\infty} = 0$ to the sum and can never be the maximum, so the padding does not change the answer. The emulation confirms it:

```python
def softmax_program(row, x, out, row_stride, n_cols, BLOCK):
    cols = np.arange(BLOCK)
    mask = cols < n_cols
    v = load(x, row * row_stride + cols, mask, other=-np.inf)
    v = v - v.max()
    num = np.exp(v)
    store(out, row * row_stride + cols, num / num.sum(), mask)

def launch_softmax(mat):
    n_rows, n_cols = mat.shape
    BLOCK = 1 << (n_cols - 1).bit_length()            # next power of two
    flat_in = mat.ravel().copy()
    flat_out = np.empty_like(flat_in)
    for row in range(n_rows):
        softmax_program(row, flat_in, flat_out, n_cols, n_cols, BLOCK)
    return flat_out.reshape(mat.shape)

rng = np.random.default_rng(1)
m = rng.standard_normal((5, 11))
ref = np.exp(m - m.max(axis=1, keepdims=True))
ref /= ref.sum(axis=1, keepdims=True)
assert np.allclose(launch_softmax(m), ref)
assert np.allclose(launch_softmax(m).sum(axis=1), 1.0)
```

This kernel assumes a row fits in one block. For rows longer than fast memory allows, you would sweep the row in tiles and carry running statistics, which is exactly the online softmax of FlashAttention.

## Tiling: matrix multiplication

A tiled matrix multiply assigns each program one tile of the output $C$. The program walks along the shared dimension, loading a tile of $A$ and a tile of $B$ at each step, multiplying them and accumulating. `tl.dot` multiplies two blocks, and it is the operation the compiler maps onto tensor cores.

```python-norun
# Not run here: requires the triton package and a GPU. A simplified sketch:
# row-major contiguous A (M x K), B (K x N), C (M x N).
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(axis=0)                        # which tile of C, by row...
    pn = tl.program_id(axis=1)                        # ...and by column
    rows = pm * BM + tl.arange(0, BM)
    cols = pn * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)        # lives in fast memory
    for k0 in range(0, K, BK):                        # sweep the shared dimension
        ks = k0 + tl.arange(0, BK)
        a = tl.load(a_ptr + rows[:, None] * K + ks[None, :],
                    mask=(rows[:, None] < M) & (ks[None, :] < K), other=0.0)
        b = tl.load(b_ptr + ks[:, None] * N + cols[None, :],
                    mask=(ks[:, None] < K) & (cols[None, :] < N), other=0.0)
        acc += tl.dot(a, b)                           # tile x tile, on tensor cores
    tl.store(c_ptr + rows[:, None] * N + cols[None, :], acc,
             mask=(rows[:, None] < M) & (cols[None, :] < N))

# launch: matmul_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](a, b, c, M, N, K, BM=64, BN=64, BK=32)
```

The 2D index expressions such as `rows[:, None] * K + ks[None, :]` use broadcasting to build a block of addresses, one per element of the tile. The accumulator never leaves the program, so the only main-memory traffic is the input tiles and one write of the output tile. The same structure in NumPy:

```python
def matmul_program(pm, pn, A, B, C, BM, BN, BK):
    M, K = A.shape
    N = B.shape[1]
    r0, c0 = pm * BM, pn * BN
    acc = np.zeros((min(BM, M - r0), min(BN, N - c0)))
    for k0 in range(0, K, BK):
        a = A[r0:r0 + BM, k0:k0 + BK]          # slicing clips at the edges, like a mask
        b = B[k0:k0 + BK, c0:c0 + BN]
        acc += a @ b
    C[r0:r0 + BM, c0:c0 + BN] = acc

def launch_matmul(A, B, BM=4, BN=4, BK=3):
    M, N = A.shape[0], B.shape[1]
    C = np.empty((M, N))
    for pm in range(cdiv(M, BM)):
        for pn in range(cdiv(N, BN)):
            matmul_program(pm, pn, A, B, C, BM, BN, BK)
    return C

A_ = rng.standard_normal((10, 7))
B_ = rng.standard_normal((7, 9))
assert np.allclose(launch_matmul(A_, B_), A_ @ B_)
```

## Autotuning

Tile sizes are a trade-off with no universal answer. Larger tiles reuse loaded data more (higher arithmetic intensity) but need more registers and shared memory, which lowers the number of programs an SM can hold at once. The best choice depends on the GPU model, the data type and the problem shape. Triton lets you list candidates and picks by measurement.

```python-norun
# Not run here: requires the triton package and a GPU.
@triton.autotune(
    configs=[
        triton.Config({"BM": 64,  "BN": 64,  "BK": 32}, num_warps=4),
        triton.Config({"BM": 128, "BN": 64,  "BK": 32}, num_warps=4),
        triton.Config({"BM": 128, "BN": 128, "BK": 32}, num_warps=8),
    ],
    key=["M", "N", "K"],          # re-tune when these arguments change
)
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    ...
```

The first time the kernel is called with a new value of the `key` arguments, Triton compiles and times every configuration and caches the winner. `num_warps` sets how many warps execute each program.

Autotuning is an empirical search: enumerate, measure, keep the best. The sketch below shows the logic with a made-up cost function standing in for a real timing run.

```python
def autotune(configs, measure):
    """Return the config with the lowest measured cost."""
    return min(configs, key=measure)

def toy_cost(cfg, fast_memory_bytes=64 * 1024, bytes_per_elem=2):
    """Illustrative only: bigger tiles reuse data better, until the tile stops fitting."""
    bm, bn, bk = cfg
    tile_bytes = bytes_per_elem * (bm * bk + bk * bn + bm * bn)
    if tile_bytes > fast_memory_bytes:
        return float("inf")                      # does not fit: reject
    return 1.0 / bm + 1.0 / bn                   # traffic per unit work shrinks with tile size

candidates = [(32, 32, 32), (64, 64, 32), (128, 128, 32), (256, 256, 32)]
assert autotune(candidates, toy_cost) == (128, 128, 32)   # the largest tile that fits
```

Two cautions. The first call pays for compiling and timing every candidate, so warm kernels up before benchmarking. And a configuration tuned on one GPU model is not automatically right for another.

## What the compiler does for you, and what it does not

Triton's compiler takes block-level code and decides how to distribute each block's work across threads, where to use shared memory, how to make accesses coalesced, and where to use tensor cores. Those are the error-prone parts of hand-written CUDA.

It does not choose the algorithm. Deciding what to fuse, how to tile, what to keep in fast memory and what to recompute is still your job, and it is where almost all of the speedup comes from. It also does not differentiate your kernel. A Triton kernel is opaque to autograd, so to train through it you write the backward kernel as well and connect the two with a custom `torch.autograd.Function`.

## When to drop below PyTorch

Writing a kernel is the last step, not the first. A reasonable order:

1. **Profile.** Confirm that one operation, or one short chain of operations, dominates, and that the GPU (not Python or the data loader) is the limit.
2. **Check for an existing implementation.** Built-in operations such as scaled dot-product attention already dispatch to tuned kernels.
3. **Try the compiler.** `torch.compile` fuses elementwise chains automatically and generates Triton itself.
4. **Write a kernel** if the pattern is beyond the compiler: a new attention variant, an unusual fused normalization, a custom sparse or quantized operation, or a case where intermediates must be kept out of main memory.

A kernel is a good candidate when it is memory-bound in its current form, the fused or tiled version has clearly higher arithmetic intensity, and it sits on the hot path. It is a poor candidate when the workload is overhead-bound (many tiny operations), when it is already a large matrix multiply, or when the shapes vary so much that tuning does not hold.

The costs are real: a backward pass to write and verify, numerical checks against a reference implementation across data types and odd shapes, hardware-specific tuning, and a piece of code that fewer people can maintain. Always keep the plain PyTorch version as the reference and test the kernel against it.

What a compiler does for you before you reach for a hand-written kernel is covered in [ML compilers and runtimes](./compilers-and-runtimes#operator-fusion).

## Common traps

- **Forgetting `other=` on a masked load.** Padding lanes must hold a value that is neutral for the operation: $-\infty$ before a max or softmax, 0 before a sum or dot product.
- **Assuming contiguity.** Pointer arithmetic with hard-coded strides is wrong for non-contiguous or transposed tensors. Pass strides, or make the tensor contiguous first.
- **Benchmarking the first call.** It includes compilation and, with autotuning, a full search.
- **Timing without synchronizing.** As with all GPU code, the launch returns before the work is done.
- **Expecting autograd to work.** It will not see inside the kernel.
- **Non-constant block sizes.** Shapes inside a program must be compile-time constants (`tl.constexpr`), and some operations expect powers of two.
- **Writing a kernel for an overhead-bound model.** If the GPU is waiting on Python, a faster kernel changes nothing.

## Explain it simply

Hand-written CUDA is like directing a marching band by giving every single musician individual step-by-step instructions. Triton lets you give instructions to whole sections instead: "this section takes these 64 bars, plays them, and passes the result on." You still decide the arrangement, meaning which sections handle which part of the music and how much each takes on at once. The conductor's assistant, the compiler, works out where each individual stands and when they breathe. You get most of the performance of the detailed approach for a fraction of the effort, as long as your arrangement was a good one to begin with.

## Practice questions

1. What is the unit of work in a Triton kernel, and how does it differ from the unit in a CUDA kernel?
2. In the vector-add kernel, what do `tl.program_id`, `tl.arange` and `mask` each contribute?
3. For $n = 5{,}000$ and `BLOCK = 1024`, how many programs are launched and how many lanes of the last program are masked off?
4. In the softmax kernel, why is `other=-inf` the right padding value? What would go wrong with `other=0`?
5. Explain, using arithmetic intensity, why the fused softmax is faster than a sequence of separate framework operations.
6. In the tiled matmul, where does the accumulator live and why does that matter?
7. What does `@triton.autotune` do, and what does its `key` argument control?
8. Name two things Triton's compiler handles that you would write by hand in CUDA, and two things it does not do for you.
9. A model spends its time in thousands of small tensor operations issued from a Python loop. Is a custom Triton kernel likely to help? Why?
10. What must you add to use a Triton kernel inside a model that is being trained?

::: details Answers
1. A program that processes a block of elements with array-style operations. A CUDA kernel is written for a single thread processing (typically) one element, with blocks and warps managed by hand.
2. `tl.program_id` identifies the program within the launch grid. `tl.arange` creates the block of consecutive offsets, which shifted by the block start gives the indices this program owns. `mask` disables lanes beyond the end of the data so they are neither read nor written.
3. $\lceil 5000/1024 \rceil = 5$ programs covering 5,120 lanes, so 120 lanes of the last program are masked.
4. $-\infty$ cannot be the row maximum and contributes $e^{-\infty} = 0$ to the sum, so padding leaves the result unchanged. With 0, padded lanes could be the maximum when all real entries are negative, and each would add $e^{0 - \max}$ to the denominator, giving probabilities that do not sum to 1.
5. The FLOPs are the same, but separate operations each read and write the full matrix through main memory. The fused kernel reads once and writes once, so traffic falls by several times and intensity rises by the same factor. For a memory-bound kernel, time is proportional to traffic.
6. In the program's local state, which the compiler keeps in registers or other on-chip memory. It is updated many times without touching main memory and written out once.
7. It compiles and times each listed configuration (tile sizes, `num_warps`) and caches the fastest. `key` names the arguments whose values trigger a fresh search when they change.
8. Handled: mapping a block onto threads and warps, coalesced access, shared memory and synchronization, use of tensor cores. Not handled: choosing the algorithm (what to fuse and tile), and differentiating the kernel for autograd.
9. No. That workload is overhead-bound: the GPU is idle between launches. The fix is fewer, larger operations (batching, vectorizing, compiling the loop), not a faster kernel.
10. A backward kernel that computes gradients, wrapped with the forward kernel in a custom `torch.autograd.Function`, plus tests of both against a reference implementation.
:::

## Further reading

- [Triton documentation](https://triton-lang.org/main/index.html) and its [tutorials](https://triton-lang.org/main/getting-started/tutorials/index.html). The primary source: vector addition, fused softmax, matrix multiplication and more, with full runnable versions (MIT license).
- Philippe Tillet, H. T. Kung and David Cox, [Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf). The paper that introduced the tile-based design.
- [Triton source repository](https://github.com/triton-lang/triton). Language reference and examples.
- [PyTorch documentation: `torch.compile`](https://pytorch.org/docs/stable/generated/torch.compile.html). The compiler whose GPU backend emits Triton.
- [PyTorch documentation: Extending PyTorch](https://pytorch.org/docs/stable/notes/extending.html). How to wrap custom forward and backward code in an `autograd.Function`.
- Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra and Christopher Ré, [FlashAttention](https://arxiv.org/abs/2205.14135). The best-known example of the fusion and tiling moves this chapter describes.
