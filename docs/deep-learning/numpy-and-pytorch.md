---
title: "NumPy and PyTorch fundamentals"
description: "Arrays, strides, broadcasting and einsum in NumPy, then PyTorch tensors, autograd (built from scratch), nn.Module, DataLoader and the training loop."
seoTitle: "NumPy and PyTorch fundamentals, from arrays to autograd"
---

# NumPy and PyTorch fundamentals

**NumPy** is Python's library for n-dimensional arrays: one block of numbers in memory plus a description of its shape, so whole-array math runs in compiled code instead of Python loops. **PyTorch** keeps the same array model, calls the arrays tensors, and adds two things deep learning needs: running them on GPUs, and recording every operation so it can compute gradients automatically.

## Where this fits

Every model in this book is, in the end, array code. [Neural networks and backpropagation](./backpropagation) derives gradients by hand and implements a network in NumPy; this chapter explains the array machinery that code relies on, then shows how PyTorch automates the part you did by hand. Read the NumPy half before or after backpropagation, but read the autograd half after it: the engine built here is the chain rule from that chapter, turned into a program.

The plan:

1. **NumPy arrays.** What an array really is (a buffer, a dtype, a shape and strides), when slicing copies and when it does not, broadcasting, why vectorized code beats loops, reductions along an axis, indexing, and `einsum`.
2. **PyTorch tensors and autograd.** Devices, the computation graph, `.backward()`, gradient accumulation, `detach` and `no_grad`. Then a small but complete reverse-mode autograd engine in NumPy, tested against numerical gradients, so nothing about autograd stays magic.
3. **Training code.** `nn.Module`, `Dataset` and `DataLoader`, optimizers, the canonical training loop and the bugs people actually write, with short pointers to mixed precision, `torch.compile` and checkpointing.

The engine is a working miniature of PyTorch's design, so the same section doubles as the runnable version of each PyTorch idea. PyTorch is not installed where this book's code is tested, so PyTorch snippets are shown but not run; every NumPy block runs and checks its claims with asserts.

What to do with gradients once you have them (momentum, Adam, initialization, normalization) is in [Optimizers, initialization, normalization and regularization](./training-techniques). How to debug a model that will not train is in [Training in practice and debugging](./training-and-debugging). Why some array operations are fast on a GPU and others are not is in [The roofline model](../gpu-performance/roofline-model).

## What a NumPy array is

A Python list of floats is an array of pointers, each to a separate float object somewhere on the heap. Adding two lists element by element means, for each element, following two pointers, checking two types, allocating a new float object and storing a pointer to it. That bookkeeping costs far more than the addition.

A NumPy array stores the numbers themselves, packed side by side in one contiguous block of memory (the **buffer**), together with a small header that says how to read it:

- **dtype**: what each element is (`float64`, `float32`, `int64`, `uint8`, `bool`, ...), and so how many bytes it takes (its **itemsize**).
- **shape**: the size along each dimension, for example `(2, 3)`.
- **strides**: for each dimension, how many bytes to jump in the buffer to move one step along it.

Element `[i, j]` of a 2-D array lives at byte offset `i * strides[0] + j * strides[1]` from the start of the buffer. That one formula explains most of NumPy's behavior: transposes, slices and broadcasting are all new headers on the same buffer.

<figure>
<svg viewBox="0 0 360 250" width="360" role="img" aria-label="Six numbers stored in one row of memory, read as a 2 by 3 array with strides 24 and 8 bytes, and as its 3 by 2 transpose with strides 8 and 24 bytes" font-family="ui-sans-serif, system-ui, sans-serif">
<text x="180" y="16" text-anchor="middle" font-size="12" fill="currentColor">one buffer: six int64 values, 8 bytes each</text>
<rect x="30" y="26" width="50" height="28" fill="none" stroke="currentColor"/><text x="55.0" y="44.0" text-anchor="middle" font-size="12" fill="currentColor">0</text>
<rect x="80" y="26" width="50" height="28" fill="none" stroke="currentColor"/><text x="105.0" y="44.0" text-anchor="middle" font-size="12" fill="currentColor">1</text>
<rect x="130" y="26" width="50" height="28" fill="none" stroke="currentColor"/><text x="155.0" y="44.0" text-anchor="middle" font-size="12" fill="currentColor">2</text>
<rect x="180" y="26" width="50" height="28" fill="none" stroke="currentColor"/><text x="205.0" y="44.0" text-anchor="middle" font-size="12" fill="currentColor">3</text>
<rect x="230" y="26" width="50" height="28" fill="none" stroke="currentColor"/><text x="255.0" y="44.0" text-anchor="middle" font-size="12" fill="currentColor">4</text>
<rect x="280" y="26" width="50" height="28" fill="none" stroke="currentColor"/><text x="305.0" y="44.0" text-anchor="middle" font-size="12" fill="currentColor">5</text>
<text x="55" y="70" text-anchor="middle" font-size="12" fill="currentColor">+0</text>
<text x="105" y="70" text-anchor="middle" font-size="12" fill="currentColor">+8</text>
<text x="155" y="70" text-anchor="middle" font-size="12" fill="currentColor">+16</text>
<text x="205" y="70" text-anchor="middle" font-size="12" fill="currentColor">+24</text>
<text x="255" y="70" text-anchor="middle" font-size="12" fill="currentColor">+32</text>
<text x="305" y="70" text-anchor="middle" font-size="12" fill="currentColor">+40</text>
<text x="95" y="100" text-anchor="middle" font-size="12" fill="currentColor">a: shape (2, 3)</text>
<text x="95" y="116" text-anchor="middle" font-size="12" fill="currentColor">strides (24, 8)</text>
<rect x="20" y="128" width="50" height="30" fill="none" stroke="currentColor"/><text x="45.0" y="147.0" text-anchor="middle" font-size="12" fill="currentColor">0</text>
<rect x="70" y="128" width="50" height="30" fill="none" stroke="currentColor"/><text x="95.0" y="147.0" text-anchor="middle" font-size="12" fill="currentColor">1</text>
<rect x="120" y="128" width="50" height="30" fill="none" stroke="currentColor"/><text x="145.0" y="147.0" text-anchor="middle" font-size="12" fill="currentColor">2</text>
<rect x="20" y="158" width="50" height="30" fill="none" stroke="currentColor"/><text x="45.0" y="177.0" text-anchor="middle" font-size="12" fill="currentColor">3</text>
<rect x="70" y="158" width="50" height="30" fill="none" stroke="currentColor"/><text x="95.0" y="177.0" text-anchor="middle" font-size="12" fill="currentColor">4</text>
<rect x="120" y="158" width="50" height="30" fill="none" stroke="currentColor"/><text x="145.0" y="177.0" text-anchor="middle" font-size="12" fill="currentColor">5</text>
<text x="290" y="100" text-anchor="middle" font-size="12" fill="currentColor">a.T: shape (3, 2)</text>
<text x="290" y="116" text-anchor="middle" font-size="12" fill="currentColor">strides (8, 24)</text>
<rect x="240" y="128" width="50" height="30" fill="none" stroke="currentColor"/><text x="265.0" y="147.0" text-anchor="middle" font-size="12" fill="currentColor">0</text>
<rect x="290" y="128" width="50" height="30" fill="none" stroke="currentColor"/><text x="315.0" y="147.0" text-anchor="middle" font-size="12" fill="currentColor">3</text>
<rect x="240" y="158" width="50" height="30" fill="none" stroke="currentColor"/><text x="265.0" y="177.0" text-anchor="middle" font-size="12" fill="currentColor">1</text>
<rect x="290" y="158" width="50" height="30" fill="none" stroke="currentColor"/><text x="315.0" y="177.0" text-anchor="middle" font-size="12" fill="currentColor">4</text>
<rect x="240" y="188" width="50" height="30" fill="none" stroke="currentColor"/><text x="265.0" y="207.0" text-anchor="middle" font-size="12" fill="currentColor">2</text>
<rect x="290" y="188" width="50" height="30" fill="none" stroke="currentColor"/><text x="315.0" y="207.0" text-anchor="middle" font-size="12" fill="currentColor">5</text>
<text x="95" y="220" text-anchor="middle" font-size="12" fill="currentColor">a[i, j] at 24i + 8j</text>
<text x="290" y="236" text-anchor="middle" font-size="12" fill="currentColor">same bytes, no copy</text>
</svg>
<figcaption>One buffer, two headers. A row-major 2 by 3 array of int64 steps 24 bytes per row and 8 per column. Its transpose swaps the strides and touches no data.</figcaption>
</figure>

### dtype

The dtype decides precision, range and memory. Three facts cause most dtype bugs:

- NumPy's default float is `float64`. PyTorch's default is `float32`. Data built in NumPy and handed to PyTorch arrives as `float64` unless you convert it.
- Small integer types wrap around silently on overflow. Images are usually `uint8`, so arithmetic on raw pixels needs a cast first.
- Mixing dtypes promotes to a type that can hold both, which may be wider than you wanted.

```python
import time

import numpy as np

a_float = np.array([1.0, 2.0, 3.0])
assert a_float.dtype == np.float64                  # NumPy's default float is 64-bit
assert a_float.itemsize == 8 and a_float.nbytes == 24

# uint8 holds 0..255 and wraps around: 200 + 100 = 300 = 256 + 44.
pixels = np.array([200, 250], dtype=np.uint8)
assert (pixels + np.array([100, 100], dtype=np.uint8)).tolist() == [44, 94]
assert (pixels.astype(np.int32) + 100).tolist() == [300, 350]   # cast first

# float32 has a 24-bit significand, so above 2**24 it cannot even count by ones.
big = np.float32(2**24)
assert big + np.float32(1) == big

# Promotion: int32 and float32 together become float64, because float32
# cannot represent every int32 exactly. A plain Python float does not upcast.
assert (np.ones(2, np.int32) + np.ones(2, np.float32)).dtype == np.float64
assert (np.ones(2, np.float32) * 2.5).dtype == np.float32
```

Precision is a tradeoff, not a free choice of "more is better". Halving the bytes per element halves memory traffic, and on GPUs the narrow types also run on much faster hardware units; [Mixed precision and numerics](../gpu-performance/mixed-precision) covers when that is safe.

### Shape and strides

NumPy lays out a new array in **row-major** (C) order: the last index changes fastest, so a row is contiguous. The strides fall out of the shape: the last dimension's stride is the itemsize, and each earlier stride is the next one times the next dimension's size.

```python
grid = np.arange(6, dtype=np.int64).reshape(2, 3)
assert grid.shape == (2, 3) and grid.strides == (24, 8)


def byte_offset(arr, index):
    """Where element `index` lives, in bytes from the start of the buffer."""
    return sum(i * s for i, s in zip(index, arr.strides))


assert byte_offset(grid, (1, 2)) == 40              # the 6th int64, 5 * 8 bytes in

grid_t = grid.T                                     # transpose: swap shape and strides
assert grid_t.shape == (3, 2) and grid_t.strides == (8, 24)
assert np.shares_memory(grid, grid_t)               # no data moved
assert grid.flags["C_CONTIGUOUS"] and not grid_t.flags["C_CONTIGUOUS"]

every_other_col = grid[:, ::2]                      # a step of 2 doubles the column stride
assert every_other_col.strides == (24, 16)

# Broadcasting a row to 4 rows uses a stride of 0: every "row" is the same memory.
repeated = np.broadcast_to(np.arange(3), (4, 3))
assert repeated.strides == (0, 8)
```

An array is **contiguous** when its elements sit in the buffer in exactly the order a row-major walk visits them. Transposes and strided slices are not. That matters for speed (contiguous reads use whole cache lines, see [Coalesced memory access](../gpu-performance/cuda-basics#coalesced-memory-access) for the GPU version) and for which reshapes are free.

### Views versus copies

A **view** is a new header on an existing buffer. A **copy** has its own buffer. Writing through a view changes the original; writing to a copy does not. This is the array version of Python's aliasing rules from [References, copies and mutation](../python/references-and-copies), and it causes the same kind of bug.

| Operation | Result | Why |
|---|---|---|
| Basic slicing `a[1:5]`, `a[:, ::2]`, `a[0]` | view | expressible as new offset, shape and strides |
| `a.T`, `a.transpose(...)`, `a[None]` | view | only the header changes |
| `a.reshape(...)` on a contiguous array | view | the same order of bytes fits the new shape |
| `a.reshape(...)` on a transposed array | copy | no strides can describe the new order |
| Fancy indexing `a[[0, 2]]`, boolean `a[mask]` | copy | picked elements are not evenly spaced |
| `a.copy()`, `np.array(a)`, arithmetic `a + 1` | copy | new buffer by definition |

```python
base = np.arange(10)
window = base[2:5]                                  # basic slice: a view
window[0] = 99
assert base[2] == 99 and window.base is base

picked = base[[2, 3, 4]]                            # fancy index: a copy
picked[0] = -1
assert base[2] == 99 and not np.shares_memory(base, picked)

assert np.shares_memory(grid, grid.reshape(3, 2))   # contiguous: reshape is a view
flat_t = grid_t.reshape(6)                          # transposed: reshape must copy
assert not np.shares_memory(grid_t, flat_t)
assert flat_t.tolist() == [0, 3, 1, 4, 2, 5]        # the transposed reading order
```

The practical rules: slicing never protects you from mutation, so call `.copy()` when a function must not change its caller's data; and if you need to know, `np.shares_memory` answers the question directly.

## Broadcasting

**Broadcasting** is how NumPy combines arrays of different shapes elementwise without copying. The rule, applied to the two shapes lined up from the right:

1. If one shape is shorter, pad it with 1s on the left.
2. Two sizes in the same position are compatible if they are equal or one of them is 1.
3. A size-1 dimension is stretched to match the other, using a stride of 0, so no memory is copied.

If any position is incompatible, NumPy raises an error.

<figure>
<svg viewBox="0 0 340 150" width="340" role="img" aria-label="A 3 by 1 column plus a 1 by 4 row: the column is repeated across four columns, the row is repeated down three rows, and the result is a 3 by 4 grid of sums" font-family="ui-sans-serif, system-ui, sans-serif">
<text x="170" y="16" text-anchor="middle" font-size="12" fill="currentColor">dashed cells are virtual copies (stride 0)</text>
<rect x="10" y="36" width="20" height="20" fill="none" stroke="currentColor"/><text x="20.0" y="50.0" text-anchor="middle" font-size="12" fill="currentColor">0</text>
<rect x="30" y="36" width="20" height="20" fill="none" stroke="currentColor" stroke-dasharray="3 3" opacity="0.6"/><text x="40.0" y="50.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="0.6">0</text>
<rect x="50" y="36" width="20" height="20" fill="none" stroke="currentColor" stroke-dasharray="3 3" opacity="0.6"/><text x="60.0" y="50.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="0.6">0</text>
<rect x="70" y="36" width="20" height="20" fill="none" stroke="currentColor" stroke-dasharray="3 3" opacity="0.6"/><text x="80.0" y="50.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="0.6">0</text>
<rect x="10" y="56" width="20" height="20" fill="none" stroke="currentColor"/><text x="20.0" y="70.0" text-anchor="middle" font-size="12" fill="currentColor">10</text>
<rect x="30" y="56" width="20" height="20" fill="none" stroke="currentColor" stroke-dasharray="3 3" opacity="0.6"/><text x="40.0" y="70.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="0.6">10</text>
<rect x="50" y="56" width="20" height="20" fill="none" stroke="currentColor" stroke-dasharray="3 3" opacity="0.6"/><text x="60.0" y="70.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="0.6">10</text>
<rect x="70" y="56" width="20" height="20" fill="none" stroke="currentColor" stroke-dasharray="3 3" opacity="0.6"/><text x="80.0" y="70.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="0.6">10</text>
<rect x="10" y="76" width="20" height="20" fill="none" stroke="currentColor"/><text x="20.0" y="90.0" text-anchor="middle" font-size="12" fill="currentColor">20</text>
<rect x="30" y="76" width="20" height="20" fill="none" stroke="currentColor" stroke-dasharray="3 3" opacity="0.6"/><text x="40.0" y="90.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="0.6">20</text>
<rect x="50" y="76" width="20" height="20" fill="none" stroke="currentColor" stroke-dasharray="3 3" opacity="0.6"/><text x="60.0" y="90.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="0.6">20</text>
<rect x="70" y="76" width="20" height="20" fill="none" stroke="currentColor" stroke-dasharray="3 3" opacity="0.6"/><text x="80.0" y="90.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="0.6">20</text>
<text x="105" y="70" text-anchor="middle" font-size="16" fill="currentColor">+</text>
<rect x="120" y="36" width="20" height="20" fill="none" stroke="currentColor"/><text x="130.0" y="50.0" text-anchor="middle" font-size="12" fill="currentColor">0</text>
<rect x="140" y="36" width="20" height="20" fill="none" stroke="currentColor"/><text x="150.0" y="50.0" text-anchor="middle" font-size="12" fill="currentColor">1</text>
<rect x="160" y="36" width="20" height="20" fill="none" stroke="currentColor"/><text x="170.0" y="50.0" text-anchor="middle" font-size="12" fill="currentColor">2</text>
<rect x="180" y="36" width="20" height="20" fill="none" stroke="currentColor"/><text x="190.0" y="50.0" text-anchor="middle" font-size="12" fill="currentColor">3</text>
<rect x="120" y="56" width="20" height="20" fill="none" stroke="currentColor" stroke-dasharray="3 3" opacity="0.6"/><text x="130.0" y="70.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="0.6">0</text>
<rect x="140" y="56" width="20" height="20" fill="none" stroke="currentColor" stroke-dasharray="3 3" opacity="0.6"/><text x="150.0" y="70.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="0.6">1</text>
<rect x="160" y="56" width="20" height="20" fill="none" stroke="currentColor" stroke-dasharray="3 3" opacity="0.6"/><text x="170.0" y="70.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="0.6">2</text>
<rect x="180" y="56" width="20" height="20" fill="none" stroke="currentColor" stroke-dasharray="3 3" opacity="0.6"/><text x="190.0" y="70.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="0.6">3</text>
<rect x="120" y="76" width="20" height="20" fill="none" stroke="currentColor" stroke-dasharray="3 3" opacity="0.6"/><text x="130.0" y="90.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="0.6">0</text>
<rect x="140" y="76" width="20" height="20" fill="none" stroke="currentColor" stroke-dasharray="3 3" opacity="0.6"/><text x="150.0" y="90.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="0.6">1</text>
<rect x="160" y="76" width="20" height="20" fill="none" stroke="currentColor" stroke-dasharray="3 3" opacity="0.6"/><text x="170.0" y="90.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="0.6">2</text>
<rect x="180" y="76" width="20" height="20" fill="none" stroke="currentColor" stroke-dasharray="3 3" opacity="0.6"/><text x="190.0" y="90.0" text-anchor="middle" font-size="12" fill="currentColor" opacity="0.6">3</text>
<text x="215" y="70" text-anchor="middle" font-size="16" fill="currentColor">=</text>
<rect x="230" y="36" width="20" height="20" fill="none" stroke="currentColor"/><text x="240.0" y="50.0" text-anchor="middle" font-size="12" fill="currentColor">0</text>
<rect x="250" y="36" width="20" height="20" fill="none" stroke="currentColor"/><text x="260.0" y="50.0" text-anchor="middle" font-size="12" fill="currentColor">1</text>
<rect x="270" y="36" width="20" height="20" fill="none" stroke="currentColor"/><text x="280.0" y="50.0" text-anchor="middle" font-size="12" fill="currentColor">2</text>
<rect x="290" y="36" width="20" height="20" fill="none" stroke="currentColor"/><text x="300.0" y="50.0" text-anchor="middle" font-size="12" fill="currentColor">3</text>
<rect x="230" y="56" width="20" height="20" fill="none" stroke="currentColor"/><text x="240.0" y="70.0" text-anchor="middle" font-size="12" fill="currentColor">10</text>
<rect x="250" y="56" width="20" height="20" fill="none" stroke="currentColor"/><text x="260.0" y="70.0" text-anchor="middle" font-size="12" fill="currentColor">11</text>
<rect x="270" y="56" width="20" height="20" fill="none" stroke="currentColor"/><text x="280.0" y="70.0" text-anchor="middle" font-size="12" fill="currentColor">12</text>
<rect x="290" y="56" width="20" height="20" fill="none" stroke="currentColor"/><text x="300.0" y="70.0" text-anchor="middle" font-size="12" fill="currentColor">13</text>
<rect x="230" y="76" width="20" height="20" fill="none" stroke="currentColor"/><text x="240.0" y="90.0" text-anchor="middle" font-size="12" fill="currentColor">20</text>
<rect x="250" y="76" width="20" height="20" fill="none" stroke="currentColor"/><text x="260.0" y="90.0" text-anchor="middle" font-size="12" fill="currentColor">21</text>
<rect x="270" y="76" width="20" height="20" fill="none" stroke="currentColor"/><text x="280.0" y="90.0" text-anchor="middle" font-size="12" fill="currentColor">22</text>
<rect x="290" y="76" width="20" height="20" fill="none" stroke="currentColor"/><text x="300.0" y="90.0" text-anchor="middle" font-size="12" fill="currentColor">23</text>
<text x="50" y="122" text-anchor="middle" font-size="12" fill="currentColor">(3, 1)</text>
<text x="160" y="122" text-anchor="middle" font-size="12" fill="currentColor">(1, 4)</text>
<text x="270" y="122" text-anchor="middle" font-size="12" fill="currentColor">(3, 4)</text>
<text x="170" y="142" text-anchor="middle" font-size="12" fill="currentColor">a[:, None] + b[None, :]</text>
</svg>
<figcaption>Broadcasting a (3, 1) column against a (1, 4) row. Each operand is stretched along its size-1 axis, and the result is every pairwise sum.</figcaption>
</figure>

Worked shape examples, lining up from the right:

| Left | Right | Result | Reading |
|---|---|---|---|
| (3, 4) | (4,) | (3, 4) | add one bias vector to every row |
| (3, 1) | (1, 4) | (3, 4) | an outer sum, as in the figure |
| (8, 1, 6, 1) | (7, 1, 5) | (8, 7, 6, 5) | pad right to (1, 7, 1, 5), then stretch each 1 |
| (3, 4) | (3,) | error | 4 and 3 clash in the last position |
| (5,) | (5, 1) | (5, 5) | legal, and usually a bug |

The rule is short enough to implement and check against NumPy:

```python
def broadcast_shape(s1, s2):
    """Result shape of broadcasting s1 with s2, or ValueError."""
    out = []
    for i in range(1, max(len(s1), len(s2)) + 1):
        d1 = s1[-i] if i <= len(s1) else 1           # missing dims count as 1
        d2 = s2[-i] if i <= len(s2) else 1
        if d1 != d2 and d1 != 1 and d2 != 1:
            raise ValueError(f"cannot broadcast {s1} with {s2}")
        out.append(d2 if d1 == 1 else d1)
    return tuple(reversed(out))


for left, right in [((3, 4), (4,)), ((3, 1), (1, 4)), ((8, 1, 6, 1), (7, 1, 5)), ((5,), (5, 1)), ((2, 0), (1,))]:
    assert broadcast_shape(left, right) == np.broadcast_shapes(left, right)


def test_broadcast_mismatch_raises():
    import pytest
    with pytest.raises(ValueError):
        broadcast_shape((3, 4), (3,))
    with pytest.raises(ValueError):
        np.ones((3, 4)) + np.ones(3)
```

Two everyday uses, and the classic trap:

```python
rng = np.random.default_rng(0)
features = rng.normal(5.0, 2.0, size=(100, 3))     # 100 examples, 3 features

# Standardize each feature: (100, 3) minus (3,) divided by (3,).
standardized = (features - features.mean(axis=0)) / features.std(axis=0)
assert np.allclose(standardized.mean(axis=0), 0) and np.allclose(standardized.std(axis=0), 1)

# The trap: predictions shaped (n, 1) against targets shaped (n,).
targets = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
predictions = targets.reshape(5, 1) + 0.5           # every prediction is off by exactly 0.5
wrong = ((predictions - targets) ** 2).mean()       # (5, 1) - (5,) broadcasts to (5, 5)
right = ((predictions[:, 0] - targets) ** 2).mean()
assert (predictions - targets).shape == (5, 5)
assert right == 0.25 and wrong > 2                  # no error, just a wrong number
```

The `(n, 1)` against `(n,)` bug produces no error, only a loss that is the average over all $n^2$ pairs. It is common in regression heads that output one column. The defence is to assert shapes at the boundaries of your functions.

## Vectorization: why loops are slow

**Vectorizing** means replacing a Python loop over elements with whole-array operations. The work is the same, but it moves from the Python interpreter, which pays for dispatch, type checks and object allocation on every element, into a compiled loop over raw numbers that can use SIMD instructions and reads memory sequentially.

Pairwise Euclidean distances between $n$ points make a good example, because the vectorized version needs broadcasting:

```python
def pairwise_dist_loops(P):
    n, d = P.shape
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            s = 0.0
            for k in range(d):
                diff = P[i, k] - P[j, k]
                s += diff * diff
            D[i, j] = s ** 0.5
    return D


def pairwise_dist_broadcast(P):
    diff = P[:, None, :] - P[None, :, :]               # (n, 1, d) - (1, n, d) -> (n, n, d)
    return np.sqrt((diff ** 2).sum(axis=-1))


def pairwise_dist_matmul(P):
    # |p - q|^2 = |p|^2 + |q|^2 - 2 p.q : one matrix multiply, no (n, n, d) temporary
    sq = (P ** 2).sum(axis=1)
    D2 = sq[:, None] + sq[None, :] - 2 * P @ P.T
    return np.sqrt(np.maximum(D2, 0))                # rounding can make tiny negatives


def best_time(fn, *args, repeat=3):
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn(*args)
        times.append(time.perf_counter() - start)
    return min(times)


def test_vectorized_is_much_faster():
    points = np.random.default_rng(1).normal(size=(120, 3))
    expected = pairwise_dist_loops(points)
    assert np.allclose(pairwise_dist_broadcast(points), expected)
    assert np.allclose(pairwise_dist_matmul(points), expected, atol=1e-6)
    t_loop = best_time(pairwise_dist_loops, points, repeat=1)
    t_vec = best_time(pairwise_dist_broadcast, points)
    print(f"loops {t_loop * 1e3:.1f} ms, broadcast {t_vec * 1e3:.2f} ms, {t_loop / t_vec:.0f}x")
    assert t_loop > 10 * t_vec
```

On the machine that tests this book's code, the loop version took about 10 ms for 120 points and the broadcast version about 0.14 ms, roughly 70 times faster, and the gap widens as $n$ grows. The two vectorized versions also show the next level of thinking. The broadcast version builds an `(n, n, d)` temporary, which is fine for small $d$ and ruinous for $n = 10^5$. The matmul version needs only `(n, n)` and hands the heavy part to a tuned matrix multiply, at the cost of a little rounding error (hence the `np.maximum` and the looser tolerance). Same answer, different memory and numerics: that is the kind of tradeoff vectorized code is full of.

Vectorization has limits. A loop whose step depends on the previous step's result (a recurrence) cannot be written as one array operation; you either find a reformulation (a cumulative sum, a scan) or accept the loop, or compile it.

## Reductions and the axis argument

A **reduction** (`sum`, `mean`, `max`, `argmax`, `std`, ...) collapses dimensions. The `axis` argument names the dimension that **disappears**, not the one that remains. For a data matrix of shape `(N, D)`:

- `X.mean(axis=0)` averages over the examples and has shape `(D,)`: one number per feature.
- `X.mean(axis=1)` averages over the features and has shape `(N,)`: one number per example.
- `keepdims=True` leaves a size-1 dimension in place, so the result broadcasts straight back against `X`.

For image batches of shape `(N, C, H, W)`, `axis=(0, 2, 3)` gives one value per channel, which is exactly what batch normalization computes.

```python
scores = np.array([[1.0, 2.0, 3.0],
                   [1.0, 1.0, 1.0]])                # 2 examples, 3 classes
assert scores.sum(axis=0).shape == (3,)             # per class
assert scores.sum(axis=1).shape == (2,)             # per example
assert scores.sum(axis=1, keepdims=True).shape == (2, 1)
assert scores.argmax(axis=1).tolist() == [2, 0]     # predicted class per example


def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)         # stability: largest logit becomes 0
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


assert np.allclose(softmax(scores).sum(axis=1), 1.0)

# Without keepdims the shapes still broadcast when the matrix is square,
# but along the wrong axis: each column gets divided by a row's total.
square = np.exp(np.array([[0.0, 1.0, 2.0], [0.0, 0.0, 0.0], [3.0, 1.0, 0.0]]))
not_softmax = square / square.sum(axis=1)
assert not np.allclose(not_softmax.sum(axis=1), 1.0)

images = np.ones((8, 3, 4, 4))
assert images.mean(axis=(0, 2, 3)).shape == (3,)   # per-channel statistics
```

The square-matrix case is worth remembering: with a `(3, 3)` array, dividing by a `(3,)` vector is always legal, so dropping `keepdims` gives a silently wrong answer instead of an error.

## Indexing: basic, fancy and boolean

**Basic indexing** uses integers and slices and returns a view. **Advanced indexing** uses arrays and returns a copy. It comes in two kinds:

- **Fancy (integer-array) indexing**: `a[[3, 0, 3]]` picks rows 3, 0 and 3. When you index several axes with arrays, the arrays are paired up elementwise (and broadcast against each other), not crossed.
- **Boolean indexing**: `a[mask]` with a boolean array of the same shape returns a flat array of the elements where the mask is `True`.

Pairing versus crossing is the source of a classic bug when picking each example's probability for its true class:

```python
probs = np.array([[0.7, 0.2, 0.1],
                  [0.1, 0.8, 0.1],
                  [0.3, 0.3, 0.4],
                  [0.25, 0.5, 0.25]])
labels = np.array([0, 1, 2, 1])

true_class_prob = probs[np.arange(4), labels]      # pairs (0,0), (1,1), (2,2), (3,1)
assert true_class_prob.tolist() == [0.7, 0.8, 0.4, 0.5]
assert probs[:, labels].shape == (4, 4)            # crosses: every row, each label column

confident = probs[true_class_prob > 0.6]           # boolean mask on rows
assert confident.shape == (2, 3)

clipped = probs.copy()
clipped[clipped < 0.2] = 0.0                       # masked assignment writes in place
assert (clipped == 0).sum() == 3
```

Indexed assignment with **repeated indices** is the other trap. `counts[idx] += 1` is evaluated as "read `counts[idx]`, add 1, write back", so a repeated index is written twice with the same value instead of being incremented twice. `np.add.at` does the unbuffered version. The autograd engine below needs exactly this, because the gradient of an indexing operation must add up contributions from repeated indices.

```python
idx = np.array([0, 0, 2])
buffered = np.zeros(3)
buffered[idx] += 1
assert buffered.tolist() == [1.0, 0.0, 1.0]        # the duplicate 0 was lost

unbuffered = np.zeros(3)
np.add.at(unbuffered, idx, 1)
assert unbuffered.tolist() == [2.0, 0.0, 1.0]
assert np.bincount(idx, minlength=3).tolist() == [2, 0, 1]
```

## einsum

`np.einsum` writes a contraction in **Einstein summation** notation: label each operand's axes with letters, then name the output's axes. Any label that appears in the inputs but not in the output is summed over. One notation covers transposes, sums, dot products, matrix products, batched products and outer products, and it states the shapes in the code, which makes it a good way to write attention-style tensor algebra.

| Expression | Meaning |
|---|---|
| `"ij->ji"` | transpose |
| `"ij->i"` | row sums |
| `"i,i->"` | dot product |
| `"i,j->ij"` | outer product |
| `"ij,jk->ik"` | matrix product |
| `"bij,bjk->bik"` | batched matrix product |
| `"bhqd,bhkd->bhqk"` | attention scores for every batch and head |

```python
rng_e = np.random.default_rng(2)
A = rng_e.normal(size=(2, 3))
B = rng_e.normal(size=(3, 4))
u, v = rng_e.normal(size=3), rng_e.normal(size=3)

assert np.allclose(np.einsum("ij->ji", A), A.T)
assert np.allclose(np.einsum("ij->i", A), A.sum(axis=1))
assert np.isclose(np.einsum("i,i->", u, v), u @ v)
assert np.allclose(np.einsum("i,j->ij", u, v), np.outer(u, v))
assert np.allclose(np.einsum("ij,jk->ik", A, B), A @ B)
assert np.isclose(np.einsum("ii->", B[:, :3]), np.trace(B[:, :3]))

# Attention scores: batch 2, heads 4, 5 queries and 6 keys, head dimension 8.
Q = rng_e.normal(size=(2, 4, 5, 8))
K = rng_e.normal(size=(2, 4, 6, 8))
scores_einsum = np.einsum("bhqd,bhkd->bhqk", Q, K)
assert scores_einsum.shape == (2, 4, 5, 6)
assert np.allclose(scores_einsum, Q @ K.swapaxes(-1, -2))
```

`torch.einsum` takes the same strings. For contractions of three or more operands, the order of pairwise products can change the cost by orders of magnitude; `np.einsum(..., optimize=True)` searches for a good order.

## Counting memory and FLOPs

Two pieces of arithmetic answer most "will this fit, and how long will it take" questions:

- **Memory of a tensor** is its number of elements times the itemsize. A batch of 32 sequences of 2048 tokens with hidden size 4096 in a 2-byte type is $32 \times 2048 \times 4096 \times 2$ bytes, which is 512 MiB, for one activation tensor.
- **FLOPs of a matrix multiply** of an $m \times k$ by a $k \times n$ matrix are $2mkn$: $mn$ outputs, each a dot product of length $k$ costing $k$ multiplies and $k$ adds.

```python
def tensor_bytes(shape, itemsize):
    return int(np.prod(shape)) * itemsize


def matmul_flops(m, k, n):
    return 2 * m * k * n


assert tensor_bytes((32, 2048, 4096), 2) == 512 * 2**20
assert matmul_flops(4096, 4096, 4096) == 2 * 4096**3     # about 137 GFLOPs
```

Training a model costs roughly three times the forward FLOPs, because the backward pass computes gradients for both the inputs and the weights of each layer (about twice the forward work). Comparing FLOPs with bytes moved tells you whether an operation is compute-bound or memory-bound; that comparison is the subject of [The roofline model](../gpu-performance/roofline-model), and the memory of a full training run (weights, gradients, optimizer state, activations) is broken down in [Data parallelism, FSDP and ZeRO](../distributed-training/data-parallel-and-fsdp).

## PyTorch tensors and devices

A `torch.Tensor` is the same idea as a NumPy array (a storage plus dtype, shape and strides) with three additions:

- a **device**: the tensor's memory lives on the CPU or on a particular GPU (`"cuda:0"`), and operations run where their inputs live;
- **autograd metadata**: `requires_grad`, `.grad`, and `.grad_fn`, covered in the next section;
- a default float type of `float32`, not `float64`.

```python-norun
# Not run here: requires PyTorch.
import numpy as np
import torch

x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
x.dtype, x.shape, x.stride(), x.device
# (torch.float32, torch.Size([2, 2]), (2, 1), device(type='cpu'))
# Note: PyTorch strides count elements, NumPy strides count bytes.

device = "cuda" if torch.cuda.is_available() else "cpu"
x_dev = x.to(device)                      # copies to the GPU (returns x itself if already there)

arr = np.ones(3)
shared = torch.from_numpy(arr)            # shares memory with arr, and is float64
copied = torch.tensor(arr)                # always copies
as_f32 = shared.float()                   # copy converted to float32

back = x_dev.detach().cpu().numpy()       # .numpy() needs a CPU tensor that does not require grad

xt = x.T                                  # a view with swapped strides, like NumPy
xt.is_contiguous()                        # False
# xt.view(4)                              # error: view never copies, and these strides cannot be reshaped
xt.reshape(4)                             # works: copies because it has to
xt.contiguous().view(4)                   # same result, explicit copy
```

Two behaviors are new compared with NumPy.

**GPU operations are asynchronous.** A CUDA operation queues a kernel and returns immediately, so Python runs ahead of the GPU. Anything that needs the actual values on the host waits for the queue to drain: `.item()`, `.cpu()`, `.numpy()`, printing a tensor, or `torch.cuda.synchronize()`. This is why naive timing of GPU code is wrong, see [Timing GPU code correctly](../gpu-performance/profiling#timing-gpu-code-correctly), and why calling `.item()` every step slows training.

**Devices never mix implicitly.** An operation whose inputs live on different devices raises an error rather than copying behind your back. Host to device copies cross the PCIe bus, which is slow compared with GPU memory, so they should be rare and, ideally, overlapped with compute (see [Asynchronous execution and streams](../gpu-performance/cuda-basics#asynchronous-execution-and-streams)).

## Autograd mechanics

PyTorch builds the computation graph **while your code runs** (define-by-run). Every operation on a tensor that requires gradients creates an output tensor that remembers which operation made it (`.grad_fn`) and which tensors went in. Calling `.backward()` on a scalar walks that graph from the output back to the inputs, applying the chain rule exactly as in [the chain rule on a computation graph](./backpropagation#the-chain-rule-on-a-computation-graph). Because the graph is rebuilt on every forward pass, ordinary Python `if` statements and loops can change the model's structure from one step to the next.

<figure>
<svg viewBox="0 0 360 200" width="360" role="img" aria-label="Computation graph for L equals the square of w times x plus b. Leaves w, x and b feed a multiply node and an add node, which feed a square node producing L. A dashed arrow shows backward running from L back to the leaves" font-family="ui-sans-serif, system-ui, sans-serif">
  <defs><marker id="npArr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="8" y="16" width="70" height="28" rx="4"/>
    <rect x="8" y="62" width="70" height="28" rx="4" stroke-dasharray="3 3"/>
    <rect x="8" y="108" width="70" height="28" rx="4"/>
    <rect x="114" y="38" width="56" height="28" rx="4"/>
    <rect x="200" y="84" width="56" height="28" rx="4"/>
    <rect x="284" y="84" width="68" height="28" rx="4"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.2" marker-end="url(#npArr)">
    <path d="M78 32 L112 47"/>
    <path d="M78 74 L112 58"/>
    <path d="M170 56 L198 92"/>
    <path d="M78 120 L198 104"/>
    <path d="M256 98 L282 98"/>
  </g>
  <path d="M318 114 L318 160 L44 160 L44 140" fill="none" stroke="currentColor" stroke-width="1.2" stroke-dasharray="5 4" marker-end="url(#npArr)"/>
  <g fill="currentColor" font-size="12" text-anchor="middle">
    <text x="43" y="34">w (leaf)</text>
    <text x="43" y="80">x (data)</text>
    <text x="43" y="126">b (leaf)</text>
    <text x="142" y="56">mul</text>
    <text x="228" y="102">add</text>
    <text x="318" y="102">square</text>
    <text x="318" y="78">L</text>
    <text x="142" y="30">z₁ = w·x</text>
    <text x="228" y="76">z = z₁ + b</text>
    <text x="180" y="178">backward: from L to the leaves</text>
    <text x="180" y="194">results land in w.grad and b.grad</text>
  </g>
</svg>
<figcaption>The graph recorded for L = (w·x + b)². Solid arrows are the forward pass. Backward starts at L and follows the arrows in reverse; gradients accumulate only in leaves that require them.</figcaption>
</figure>

The vocabulary:

- A **leaf** tensor is one you created directly rather than computed (it has no `grad_fn`). Model parameters are leaves.
- `requires_grad=True` on a leaf means "track operations on this, and give me its gradient". Any result computed from such a tensor requires grad too.
- `.backward()` computes the gradient of a scalar with respect to every leaf that requires grad and **adds** it into that leaf's `.grad`. Intermediate (non-leaf) tensors do not keep `.grad` unless you call `.retain_grad()` on them.
- The graph's saved intermediate values are freed after `.backward()`, so a second backward through the same graph is an error unless the first passed `retain_graph=True`.
- `.detach()` returns a tensor sharing the same data but cut out of the graph. `torch.no_grad()` turns off recording inside a block, and `torch.inference_mode()` is a stricter, faster version for pure inference.

```python-norun
# Not run here: requires PyTorch.
w = torch.tensor([0.5, -1.0], requires_grad=True)      # leaf
x = torch.tensor([2.0, 3.0])                           # data, no grad needed
y = (w * x).sum()                                      # y.grad_fn is a SumBackward0 node
y.is_leaf, w.is_leaf                                   # (False, True)

y.backward()
w.grad                                                 # tensor([2., 3.])  = x

y2 = (w * x).sum()
y2.backward()                                          # no zeroing in between
w.grad                                                 # tensor([4., 6.])  accumulated!
w.grad = None                                          # what optimizer.zero_grad() does by default

# y.backward() again                                   # error: the graph's buffers were freed

with torch.no_grad():
    z = w * x                                          # not recorded: z.requires_grad is False
target = (w * x).detach()                              # a constant from now on

# In-place edits of values that backward needs are caught at backward time:
a = torch.tensor([1.0, 2.0], requires_grad=True)
b = a.sigmoid()                                        # backward of sigmoid needs its output b
b.mul_(2)                                              # in-place change to b
# b.sum().backward()                                   # RuntimeError: a variable needed for
                                                       # gradient computation was modified in place
```

Accumulation is a deliberate design. It makes a value used in two places get the sum of both contributions (the multivariable chain rule requires that), and it lets you add up gradients over several small batches before taking one optimizer step. The price is that you must clear gradients yourself between steps.

## Build a tiny autograd engine

The fastest way to understand autograd is to write one. The engine below is about 120 lines. It supports the operations a small classifier needs, including broadcasting, and mirrors PyTorch's design: a `Tensor` holds data, `requires_grad`, `.grad`, its parent tensors and a backward function (its `grad_fn`); `.backward()` sorts the graph and runs the backward functions in reverse.

Each operation needs only its **local** derivative: given the gradient flowing into its output, return the gradient for each input. Two details are where hand-written versions usually go wrong:

- **Broadcasting in reverse.** If `b` of shape `(4,)` was broadcast to `(5, 4)` in the forward pass, each element of `b` influenced five outputs, so its gradient is the sum of those five. In general, the gradient must be summed over every axis that broadcasting added or stretched (`unbroadcast` below).
- **Accumulation.** A tensor used twice gets the sum of both gradients. The engine adds contributions in a dictionary during the walk and adds the final result into each leaf's `.grad`.

```python
import contextlib

_grad_enabled = True


@contextlib.contextmanager
def no_grad():
    """Inside this block, operations are not recorded (like torch.no_grad)."""
    global _grad_enabled
    previous, _grad_enabled = _grad_enabled, False
    try:
        yield
    finally:
        _grad_enabled = previous


def unbroadcast(grad, shape):
    """Sum grad down to `shape`, undoing what broadcasting did in the forward pass."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)                           # axes broadcasting added on the left
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)     # axes it stretched from 1
    return grad


def as_tensor(x):
    return x if isinstance(x, Tensor) else Tensor(x)


class Tensor:
    def __init__(self, data, requires_grad=False):
        self.data = np.asarray(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad = None
        self.parents = ()
        self.backward_fn = None          # maps the output's gradient to one gradient per parent

    @property
    def is_leaf(self):
        return self.backward_fn is None

    @property
    def shape(self):
        return self.data.shape

    @staticmethod
    def _result(data, parents, backward_fn):
        """Wrap an op's output, recording the graph edge only if a gradient can flow."""
        out = Tensor(data)
        if _grad_enabled and any(p.requires_grad for p in parents):
            out.requires_grad = True
            out.parents = parents
            out.backward_fn = backward_fn
        return out

    def __add__(self, other):
        other = as_tensor(other)
        return Tensor._result(self.data + other.data, (self, other),
                              lambda g: (unbroadcast(g, self.shape), unbroadcast(g, other.shape)))

    def __mul__(self, other):
        other = as_tensor(other)
        return Tensor._result(self.data * other.data, (self, other),
                              lambda g: (unbroadcast(g * other.data, self.shape),
                                         unbroadcast(g * self.data, other.shape)))

    __radd__ = __add__
    __rmul__ = __mul__

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-as_tensor(other))

    def __rsub__(self, other):
        return as_tensor(other) + (-self)

    def __pow__(self, k):                # k is a plain number
        return Tensor._result(self.data ** k, (self,), lambda g: (g * k * self.data ** (k - 1),))

    def __truediv__(self, other):
        return self * as_tensor(other) ** -1.0

    def __matmul__(self, other):         # 2-D only, to keep it short
        return Tensor._result(self.data @ other.data, (self, other),
                              lambda g: (g @ other.data.T, self.data.T @ g))

    def relu(self):
        return Tensor._result(np.maximum(self.data, 0), (self,), lambda g: (g * (self.data > 0),))

    def exp(self):
        e = np.exp(self.data)
        return Tensor._result(e, (self,), lambda g: (g * e,))

    def log(self):
        return Tensor._result(np.log(self.data), (self,), lambda g: (g / self.data,))

    def sum(self, axis=None, keepdims=False):
        def backward(g):
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)               # put the reduced axis back
            return (np.broadcast_to(g, self.shape).copy(),)
        return Tensor._result(self.data.sum(axis=axis, keepdims=keepdims), (self,), backward)

    def mean(self, axis=None, keepdims=False):
        n = self.data.size if axis is None else self.shape[axis]
        return self.sum(axis, keepdims) * (1.0 / n)

    def __getitem__(self, index):
        def backward(g):
            full = np.zeros_like(self.data)
            np.add.at(full, index, g)                     # repeated indices must add up
            return (full,)
        return Tensor._result(self.data[index], (self,), backward)

    def detach(self):
        return Tensor(self.data)                          # same buffer, no history

    def backward(self, grad=None):
        if grad is None:
            if self.data.size != 1:
                raise RuntimeError("grad can be implicitly created only for scalar outputs")
            grad = np.ones_like(self.data)
        # 1. Topological order: every node comes after all of its inputs.
        order, visited = [], set()

        def visit(node):
            if id(node) not in visited:
                visited.add(id(node))
                for parent in node.parents:
                    visit(parent)
                order.append(node)

        visit(self)
        # 2. Walk it in reverse, summing the gradient contributions for each node.
        pending = {id(self): grad}
        for node in reversed(order):
            g = pending.pop(id(node), None)
            if g is None:
                continue
            if node.is_leaf:
                if node.requires_grad:                    # accumulate, as PyTorch does
                    node.grad = g.copy() if node.grad is None else node.grad + g
                continue
            for parent, parent_grad in zip(node.parents, node.backward_fn(g)):
                if parent.requires_grad:
                    pending[id(parent)] = pending.get(id(parent), 0) + parent_grad


def cross_entropy(logits, targets):
    """Mean negative log-probability of the correct class, computed stably."""
    shift = Tensor(logits.data.max(axis=1, keepdims=True))   # a constant: needs no gradient
    z = logits - shift
    log_probs = z - z.exp().sum(axis=1, keepdims=True).log()
    return -log_probs[np.arange(len(targets)), targets].mean()
```

Why a topological order? A node's gradient is complete only when every path from the output to it has contributed. Processing nodes in reverse topological order guarantees that all of a node's consumers have been processed before the node itself, so each backward function runs exactly once, with the final summed gradient. This is the "do the work once and share it" property that makes reverse mode cost about the same as one forward pass, as [Why backward and not forward](./backpropagation#why-backward-and-not-forward) explains.

The same small example as the PyTorch snippet above, now runnable:

```python
w_leaf = Tensor([0.5, -1.0], requires_grad=True)
x_data = Tensor([2.0, 3.0])
y_out = (w_leaf * x_data).sum()
assert w_leaf.is_leaf and not y_out.is_leaf

y_out.backward()
assert w_leaf.grad.tolist() == [2.0, 3.0]
(w_leaf * x_data).sum().backward()                 # forgot to zero the gradient
assert w_leaf.grad.tolist() == [4.0, 6.0]          # accumulated, exactly like PyTorch
w_leaf.grad = None

with no_grad():
    untracked = w_leaf * x_data
assert untracked.is_leaf and not untracked.requires_grad

frozen = w_leaf.detach()
assert not frozen.requires_grad and np.shares_memory(frozen.data, w_leaf.data)
```

Why the gradient of a broadcast operation sums over the broadcast axes is explained in [Matrix calculus](../math/matrix-calculus#broadcasting-is-a-hidden-sum).

### Testing it against numerical gradients

An autograd engine is only trustworthy once it agrees with finite differences. The central difference $\frac{f(\theta + \epsilon) - f(\theta - \epsilon)}{2\epsilon}$ approximates each partial derivative with error of order $\epsilon^2$, and in float64 with $\epsilon = 10^{-6}$ that agrees with the exact gradient to about six significant digits. The test below exercises broadcasting (the bias), a tensor used twice, matrix multiply, ReLU, division by a reduced tensor, indexing with a repeated index, and the full cross-entropy.

```python
def numerical_grad(f, t, eps=1e-6):
    grad = np.zeros_like(t.data)
    with no_grad():
        for idx in np.ndindex(t.shape):
            old = t.data[idx]
            t.data[idx] = old + eps
            plus = f().data.item()
            t.data[idx] = old - eps
            minus = f().data.item()
            t.data[idx] = old
            grad[idx] = (plus - minus) / (2 * eps)
    return grad


def check_grads(f, tensors):
    for t in tensors:
        t.grad = None
    f().backward()
    for t in tensors:
        assert np.allclose(t.grad, numerical_grad(f, t), rtol=1e-5, atol=1e-7)


def test_engine_matches_numerical_gradients():
    rng_g = np.random.default_rng(0)
    W = Tensor(rng_g.normal(size=(3, 4)), requires_grad=True)
    b = Tensor(rng_g.normal(size=4), requires_grad=True)        # broadcast over the batch
    X = Tensor(rng_g.normal(size=(5, 3)))
    y = np.array([0, 3, 1, 3, 2])
    check_grads(lambda: cross_entropy((X @ W + b).relu() * 2.0 - b ** 2, y), [W, b])   # b used twice

    V = Tensor(rng_g.uniform(1.0, 2.0, size=(4, 3)), requires_grad=True)
    check_grads(lambda: (V[[0, 0, 2]].log() / V.sum(axis=0)).mean(), [V])        # repeated index


def test_backward_needs_a_scalar():
    import pytest
    with pytest.raises(RuntimeError):
        (Tensor(np.ones(3), requires_grad=True) * 2.0).backward()
```

This is the engine's whole contract. PyTorch's real one differs in scale, not in kind: hundreds of operations each with a hand-written derivative, tensors on GPUs, saved values freed after use, a version counter to catch in-place edits of saved values, and support for higher-order gradients. [micrograd](https://github.com/karpathy/micrograd) does the same thing with scalars instead of arrays, which is even smaller and worth reading next to this.

## nn.Module: organizing parameters

A real model has many parameters spread across layers. `nn.Module` is the container that keeps track of them. Its jobs:

- **Registration.** Assigning a `Parameter` or another `Module` as an attribute inside `__init__` registers it. `model.parameters()` then finds every parameter recursively, which is what you hand to the optimizer. (That is why `super().__init__()` must come first: it creates the registries.)
- **forward.** You write `forward`; you call the module itself, `model(x)`, which runs `forward` plus any hooks.
- **state_dict.** A flat dictionary from dotted names (`"net.0.weight"`) to tensors, including **buffers**: non-trainable state such as batch normalization's running mean and variance. This is what you save and load.
- **train and eval modes.** `model.train()` and `model.eval()` set a `training` flag on every submodule. Only some layers read it: dropout drops units only in training, and batch normalization uses batch statistics (and updates its running averages) in training but uses the stored running averages in eval.
- **Hooks.** `register_forward_hook` runs a function after a module's forward, which is how you capture intermediate activations without editing the model.

Here is the same machinery on top of the engine:

```python
class Module:
    def __init__(self):
        self.training = True
        self._forward_hooks = []

    def __call__(self, *args):
        out = self.forward(*args)
        for hook in self._forward_hooks:
            hook(self, args, out)
        return out

    def register_forward_hook(self, hook):
        self._forward_hooks.append(hook)
        return lambda: self._forward_hooks.remove(hook)     # call to remove, like handle.remove()

    def _members(self):
        # PyTorch registers through __setattr__ and ignores plain lists (use nn.ModuleList);
        # scanning attributes and lists keeps this version short.
        for name, value in vars(self).items():
            items = enumerate(value) if isinstance(value, list) else [(None, value)]
            for i, v in items:
                if isinstance(v, (Tensor, Module)):
                    yield (name if i is None else f"{name}.{i}"), v

    def named_parameters(self, prefix=""):
        for name, v in self._members():
            if isinstance(v, Module):
                yield from v.named_parameters(prefix + name + ".")
            elif v.requires_grad:
                yield prefix + name, v

    def parameters(self):
        return [p for _, p in self.named_parameters()]

    def train(self, mode=True):
        self.training = mode
        for _, child in self._members():
            if isinstance(child, Module):
                child.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def state_dict(self):
        return {name: p.data.copy() for name, p in self.named_parameters()}

    def load_state_dict(self, state):
        own = dict(self.named_parameters())
        if own.keys() != state.keys():
            raise KeyError(f"missing {sorted(own.keys() - state.keys())}, "
                           f"unexpected {sorted(state.keys() - own.keys())}")
        for name, p in own.items():
            p.data[...] = state[name]       # copy in place: the optimizer holds these same objects


class Linear(Module):
    def __init__(self, n_in, n_out, rng):
        super().__init__()
        # Stored as (in, out) so forward is x @ W. PyTorch stores (out, in) and computes x @ W.T.
        self.weight = Tensor(rng.normal(0, np.sqrt(2 / n_in), (n_in, n_out)), requires_grad=True)
        self.bias = Tensor(np.zeros(n_out), requires_grad=True)

    def forward(self, x):
        return x @ self.weight + self.bias


class ReLU(Module):
    def forward(self, x):
        return x.relu()


class Dropout(Module):
    def __init__(self, p, rng):
        super().__init__()
        self.p, self.rng = p, rng

    def forward(self, x):
        if not self.training or self.p == 0:
            return x                                       # eval mode: identity
        keep = (self.rng.random(x.shape) >= self.p) / (1 - self.p)   # inverted dropout
        return x * keep


class Sequential(Module):
    def __init__(self, *layers):
        super().__init__()
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


rng_m = np.random.default_rng(0)
mlp = Sequential(Linear(2, 16, rng_m), ReLU(), Dropout(0.2, rng_m), Linear(16, 2, rng_m))
assert list(mlp.state_dict()) == ["layers.0.weight", "layers.0.bias", "layers.3.weight", "layers.3.bias"]
assert sum(p.data.size for p in mlp.parameters()) == 2 * 16 + 16 + 16 * 2 + 2

probe = Tensor(rng_m.normal(size=(4, 2)))
with no_grad():
    assert not np.allclose(mlp(probe).data, mlp(probe).data)   # train mode: a new dropout mask each call
    mlp.eval()
    assert np.allclose(mlp(probe).data, mlp(probe).data)       # eval mode: deterministic
    mlp.train()

hidden_shapes = []
remove_hook = mlp.layers[1].register_forward_hook(lambda mod, inp, out: hidden_shapes.append(out.shape))
with no_grad():
    mlp(probe)
remove_hook()
assert hidden_shapes == [(4, 16)]
```

The PyTorch version of the same model:

```python-norun
# Not run here: requires PyTorch.
from torch import nn


class MLP(nn.Module):
    def __init__(self, d_in, d_hidden, n_classes, p_drop=0.1):
        super().__init__()                          # must come first: creates the registries
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.ReLU(),
            nn.Dropout(p_drop),
            nn.Linear(d_hidden, n_classes),
        )

    def forward(self, x):
        return self.net(x)                          # raw logits: the loss applies softmax


model = MLP(20, 64, 10)
[name for name, _ in model.named_parameters()]
# ['net.0.weight', 'net.0.bias', 'net.3.weight', 'net.3.bias']
model.net[0].weight.shape                           # torch.Size([64, 20]): (out, in)

list(nn.BatchNorm1d(64).state_dict())
# ['weight', 'bias', 'running_mean', 'running_var', 'num_batches_tracked']
# The last three are buffers: saved and moved with .to(), but not trained.

acts = []
handle = model.net[1].register_forward_hook(lambda mod, inp, out: acts.append(out.detach()))
handle.remove()

for p in model.net[0].parameters():                 # freeze the first layer
    p.requires_grad_(False)
```

Layers kept in a plain Python list are invisible to PyTorch: not in `parameters()`, not moved by `.to()`, not saved. Use `nn.ModuleList` or `nn.Sequential`. Tensors that are state but not parameters belong in `self.register_buffer(...)` for the same reasons.

## Dataset and DataLoader

A **Dataset** is anything with `__len__` and `__getitem__(i)` returning one example. A **DataLoader** turns a dataset into an iterator of mini-batches: it draws indices (a fresh random permutation each epoch when `shuffle=True`), fetches the examples, and **collates** them by stacking each field into one batch tensor.

```python
class ArrayDataset:
    def __init__(self, X, y):
        self.X, self.y = X, y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


def data_loader(dataset, batch_size, shuffle=False, drop_last=False, rng=None):
    order = rng.permutation(len(dataset)) if shuffle else np.arange(len(dataset))
    for start in range(0, len(order), batch_size):
        batch_idx = order[start:start + batch_size]
        if drop_last and len(batch_idx) < batch_size:
            break
        samples = [dataset[i] for i in batch_idx]
        yield tuple(np.stack(field) for field in zip(*samples))   # the default "collate"


tiny = ArrayDataset(np.arange(20.0).reshape(10, 2), np.arange(10))
assert [xb.shape for xb, _ in data_loader(tiny, 4)] == [(4, 2), (4, 2), (2, 2)]
assert len(list(data_loader(tiny, 4, drop_last=True))) == 2
seen_labels = np.concatenate([yb for _, yb in data_loader(tiny, 4, shuffle=True, rng=np.random.default_rng(0))])
assert sorted(seen_labels.tolist()) == list(range(10))         # every example exactly once per epoch
```

The real `DataLoader` adds what matters at scale:

```python-norun
# Not run here: requires PyTorch.
from torch.utils.data import Dataset, DataLoader


class ArrayDatasetTorch(Dataset):
    def __init__(self, X, y):
        self.X = torch.as_tensor(X, dtype=torch.float32)   # float32, not NumPy's float64
        self.y = torch.as_tensor(y, dtype=torch.long)      # class indices as int64

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


train_loader = DataLoader(
    ArrayDatasetTorch(X_train, y_train),
    batch_size=64,
    shuffle=True,          # new permutation every epoch
    num_workers=4,         # worker processes load and collate batches in parallel
    pin_memory=True,       # page-locked host memory: faster, asynchronous copies to the GPU
    drop_last=True,        # avoid a tiny last batch (matters for batch norm)
)
```

`num_workers` matters because data loading runs on the CPU. If decoding and augmenting a batch takes longer than the GPU's step, the GPU waits; [Profiling ML workloads](../gpu-performance/profiling#test-for-an-input-bottleneck) shows how to test for that.

## Optimizers

An optimizer holds **references** to the parameter tensors, plus its own per-parameter state (momentum buffers for SGD with momentum; first and second moment estimates for Adam). It does two things:

- `zero_grad()` clears every parameter's `.grad` (in PyTorch, by setting it to `None` by default).
- `step()` reads each parameter's `.grad` and updates the parameter **in place**.

Because it holds references, the optimizer and the model always see the same tensors. Because it has state, saving a model without its optimizer and resuming training is not the same run. The math of the update rules is in [Optimizers](./training-techniques#optimizers); here is the mechanism:

```python
class SGD:
    def __init__(self, params, lr, momentum=0.0):
        self.params, self.lr, self.momentum = list(params), lr, momentum
        self.velocity = [np.zeros_like(p.data) for p in self.params]   # per-parameter state

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        for p, v in zip(self.params, self.velocity):
            if p.grad is None:
                continue
            v *= self.momentum
            v += p.grad
            p.data -= self.lr * v            # in place: the model sees the change

    def state_dict(self):
        return {"lr": self.lr, "momentum": self.momentum, "velocity": [v.copy() for v in self.velocity]}

    def load_state_dict(self, state):
        self.lr, self.momentum = state["lr"], state["momentum"]
        for v, saved in zip(self.velocity, state["velocity"]):
            v[...] = saved
```

In PyTorch, `torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)` is the common default for transformers. Parameters can be split into **parameter groups** with different settings (for example, no weight decay on biases and normalization weights). A learning-rate scheduler wraps the optimizer and changes the groups' learning rates; call `scheduler.step()` after `optimizer.step()`.

## The training loop

With all the pieces, the canonical loop is short:

```python-norun
# Not run here: requires PyTorch.
device = "cuda" if torch.cuda.is_available() else "cpu"
model = MLP(20, 64, 10).to(device)                    # move the model first...
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)   # ...then build the optimizer
loss_fn = nn.CrossEntropyLoss()                       # takes raw logits and int64 class indices

for epoch in range(num_epochs):
    model.train()                                     # dropout and batch norm in training mode
    for xb, yb in train_loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        logits = model(xb)                            # forward: builds the graph
        loss = loss_fn(logits, yb)
        optimizer.zero_grad(set_to_none=True)         # clear last step's gradients
        loss.backward()                               # fill .grad on every parameter
        optimizer.step()                              # update parameters in place

    model.eval()                                      # deterministic layers for evaluation
    total, correct, count = 0.0, 0, 0
    with torch.no_grad():                             # no graph: less memory, faster
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            total += loss_fn(logits, yb).item() * len(yb)    # a Python float, graph-free
            correct += (logits.argmax(dim=1) == yb).sum().item()
            count += len(yb)
    print(f"epoch {epoch}: val loss {total / count:.3f}, accuracy {correct / count:.3f}")
```

The same loop, runnable on the engine, learning a problem no linear model can solve (is the point inside a circle?):

```python
def make_circle_data(n, rng):
    X = rng.uniform(-2, 2, size=(n, 2))
    y = (np.linalg.norm(X, axis=1) < 1.3).astype(np.int64)
    return X, y


def train_one_epoch(model, loader, optimizer):
    model.train()
    total, count = 0.0, 0
    for xb, yb in loader:
        loss = cross_entropy(model(Tensor(xb)), yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += float(loss.data) * len(yb)            # a plain number, like loss.item()
        count += len(yb)
    return total / count


def evaluate(model, X, y):
    model.eval()
    with no_grad():
        logits = model(Tensor(X))
        loss = float(cross_entropy(logits, y).data)
        accuracy = float((logits.data.argmax(axis=1) == y).mean())
    return loss, accuracy


def make_run(seed):
    rng_run = np.random.default_rng(seed)
    model = Sequential(Linear(2, 32, rng_run), ReLU(), Dropout(0.1, rng_run),
                       Linear(32, 32, rng_run), ReLU(), Linear(32, 2, rng_run))
    return model, SGD(model.parameters(), lr=0.1, momentum=0.9), rng_run


X_train, y_train = make_circle_data(256, np.random.default_rng(10))
X_val, y_val = make_circle_data(256, np.random.default_rng(11))
train_set = ArrayDataset(X_train, y_train)


def test_training_loop_learns_the_circle():
    model, optimizer, rng_run = make_run(seed=3)
    start_loss, _ = evaluate(model, X_val, y_val)
    for _ in range(30):
        train_one_epoch(model, data_loader(train_set, 32, shuffle=True, rng=rng_run), optimizer)
    val_loss, val_acc = evaluate(model, X_val, y_val)
    assert val_loss < start_loss / 2 and val_acc > 0.9
```

### Gradient accumulation on purpose

Because `.backward()` adds into `.grad`, you can simulate a large batch with several small ones: run backward on each micro-batch's loss divided by the number of micro-batches, and step once. The result is the same gradient as one big batch (for losses that average over examples, and models without batch normalization), using the memory of a small one.

```python
def test_accumulated_microbatches_equal_one_big_batch():
    model, _, _ = make_run(seed=5)
    model.eval()                                       # dropout off so both passes see the same function
    xb, yb = X_train[:32], y_train[:32]

    cross_entropy(model(Tensor(xb)), yb).backward()
    big_batch = [p.grad.copy() for p in model.parameters()]

    for p in model.parameters():
        p.grad = None
    for chunk in range(4):                             # 4 micro-batches of 8, no zeroing in between
        sl = slice(8 * chunk, 8 * (chunk + 1))
        (cross_entropy(model(Tensor(xb[sl])), yb[sl]) * 0.25).backward()

    for p, g in zip(model.parameters(), big_batch):
        assert np.allclose(p.grad, g)
```

### The bugs everyone writes

**Forgetting `zero_grad`.** Each step's gradient is added to every previous step's, so the effective gradient is a running sum and the updates grow. Training may still appear to work for a while, which is why the bug survives. Where to call it matters less than calling it exactly once per optimizer step, before `backward`.

```python
def test_forgetting_zero_grad_accumulates():
    model, optimizer, _ = make_run(seed=6)
    model.eval()
    xb, yb = Tensor(X_train[:16]), y_train[:16]
    cross_entropy(model(xb), yb).backward()
    first = model.parameters()[0].grad.copy()
    cross_entropy(model(xb), yb).backward()           # no optimizer.zero_grad() in between
    assert np.allclose(model.parameters()[0].grad, 2 * first)
```

**Forgetting `model.eval()`** (or forgetting `model.train()` after evaluating). In training mode, dropout randomly zeroes units at evaluation time, and batch normalization normalizes with the evaluation batch's statistics and also overwrites its running averages with them. Results become noisy and depend on the batch size. Note that `torch.no_grad()` does not switch modes; it only stops graph recording. You usually want both.

**Accumulating the loss tensor instead of a number.** `total_loss += loss` keeps a reference to each step's graph, so memory grows every step until it runs out. Use `loss.item()` (or `loss.detach()`). In the engine you can see the chain form:

```python
def graph_size(t):
    seen, stack = set(), [t]
    while stack:
        node = stack.pop()
        if id(node) not in seen:
            seen.add(id(node))
            stack.extend(node.parents)
    return len(seen)


def test_summing_loss_tensors_keeps_every_graph_alive():
    model, _, _ = make_run(seed=7)
    xb, yb = Tensor(X_train[:16]), y_train[:16]
    running = Tensor(0.0)
    sizes = []
    for _ in range(3):
        running = running + cross_entropy(model(xb), yb)    # the bug: a tensor, not a float
        sizes.append(graph_size(running))
    assert sizes[0] < sizes[1] < sizes[2]                   # the graph grows with every step
```

On a GPU, `.item()` has a second cost: it forces Python to wait for the GPU to finish. Calling it once per step for logging is usually fine; calling it inside an inner loop over elements is not. A common compromise is to accumulate `loss.detach()` on the device and call `.item()` every few hundred steps.

**Device mismatches.** "Expected all tensors to be on the same device" means some input is still on the CPU. The usual culprits: the batch was not moved, or `forward` creates a new tensor (`torch.zeros(n)`) without `device=x.device`. Constant tensors that belong to the model should be registered buffers so `.to(device)` moves them.

**dtype mismatches.** Arrays from NumPy arrive as `float64` and clash with a `float32` model; convert with `.float()` or build them with `dtype=torch.float32`. `nn.CrossEntropyLoss` with class-index targets needs integer (`int64`) targets of shape `(N,)`; a float tensor of shape `(N, C)` is read as class probabilities instead. `mean()` on an integer tensor is an error; cast first. And the broadcasting trap returns here: an `(N, 1)` output against an `(N,)` target in `MSELoss` broadcasts to `(N, N)` (PyTorch warns, but warnings scroll by).

**Applying softmax before `CrossEntropyLoss`.** The loss applies log-softmax itself. Feeding it probabilities squashes the logits twice; the model still trains, but badly. Models output raw logits.

## Mixed precision and torch.compile

Two one-line changes give most of the speed available on modern GPUs. Both are covered properly in the GPU chapters; here is where they go in the loop.

**Mixed precision** runs most of the forward and backward pass in a 16-bit type while keeping master weights and sensitive operations in float32. With bfloat16 it is just a context manager around the forward pass and loss:

```python-norun
# Not run here: requires PyTorch and a GPU.
with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    logits = model(xb)
    loss = loss_fn(logits, yb)
loss.backward()                  # outside autocast; gradients land in float32 parameters
optimizer.step()
```

With float16 you also need a gradient scaler, because small gradients underflow. Why, and the full recipe, are in [Mixed precision and numerics](../gpu-performance/mixed-precision#the-recipe-in-a-framework).

**`torch.compile`** captures your model's Python code as a graph and generates fused kernels for it (on GPUs, [Triton](../gpu-performance/triton) kernels). Its main win is fusing chains of small elementwise operations that would otherwise each read and write memory, the effect explained in [Fusion](../gpu-performance/roofline-model#fusion).

```python-norun
# Not run here: requires PyTorch.
model = torch.compile(model)     # same module interface; the first calls are slow while it compiles
```

Expect the first few steps to be slow while it compiles. Code it cannot trace (data-dependent Python control flow, some library calls) causes a **graph break**: that part runs in ordinary Python and the surrounding pieces are compiled separately, which works but loses optimization. Changing input shapes can trigger recompilation. Measure before and after with the tools in [Profiling ML workloads](../gpu-performance/profiling).

How capture, guards and graph breaks work is explained in [ML compilers and runtimes](../gpu-performance/compilers-and-runtimes#capturing-a-graph).

## Checkpointing

A **checkpoint** is everything needed to resume training as if it had never stopped:

- the model's `state_dict` (parameters and buffers);
- the optimizer's `state_dict` (momentum and Adam moments, plus learning rates), without which resuming silently changes the run;
- the scheduler's and gradient scaler's state, the epoch or step counter;
- random number generator states, if you want the resumed run to match exactly.

Save `state_dict`s, not the model object. `torch.save(model)` pickles the class by import path, so the file breaks when the code moves.

```python-norun
# Not run here: requires PyTorch.
import os

checkpoint = {
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "scheduler": scheduler.state_dict(),
    "step": step,
    "torch_rng": torch.get_rng_state(),
}
torch.save(checkpoint, "ckpt.pt.tmp")
os.replace("ckpt.pt.tmp", "ckpt.pt")      # atomic: a crash mid-save never leaves a torn file

# Resume: build the model and optimizer exactly as before, then load into them.
ckpt = torch.load("ckpt.pt", map_location="cpu")   # weights_only=True is the current default
model.load_state_dict(ckpt["model"])                # strict: complains about missing or extra keys
optimizer.load_state_dict(ckpt["optimizer"])
scheduler.load_state_dict(ckpt["scheduler"])
torch.set_rng_state(ckpt["torch_rng"])
model.train()                                       # or model.eval() for inference
```

`torch.load` unpickles, and unpickling arbitrary data can run code; the `weights_only=True` default restricts it to tensors and simple containers, so only pass `weights_only=False` for files you trust. Wrapped models change the keys: a model wrapped by `DistributedDataParallel` has keys prefixed with `module.`, and one returned by `torch.compile` with `_orig_mod.`, so save the underlying module's `state_dict`.

The engine shows why each piece is in the list. Train for two epochs straight; separately, train one epoch, checkpoint, rebuild everything from a different seed, restore, and train one more. The parameters match exactly only because the optimizer's velocity and the RNG state (which drives both shuffling and dropout) were saved too:

```python
import pickle


def test_resuming_from_a_checkpoint_matches_an_uninterrupted_run():
    def epoch(model, optimizer, rng_run):
        train_one_epoch(model, data_loader(train_set, 32, shuffle=True, rng=rng_run), optimizer)

    model_a, opt_a, rng_a = make_run(seed=8)
    epoch(model_a, opt_a, rng_a)
    epoch(model_a, opt_a, rng_a)

    model_b, opt_b, rng_b = make_run(seed=8)
    epoch(model_b, opt_b, rng_b)
    blob = pickle.dumps({"model": model_b.state_dict(), "optimizer": opt_b.state_dict(),
                         "rng": rng_b.bit_generator.state, "epoch": 1})   # torch.save also pickles

    model_c, opt_c, rng_c = make_run(seed=99)            # a fresh process, different init
    ckpt = pickle.loads(blob)
    model_c.load_state_dict(ckpt["model"])
    opt_c.load_state_dict(ckpt["optimizer"])
    rng_c.bit_generator.state = ckpt["rng"]              # dropout and shuffling resume in step
    epoch(model_c, opt_c, rng_c)

    for p_a, p_c in zip(model_a.parameters(), model_c.parameters()):
        assert np.array_equal(p_a.data, p_c.data)
```

Remove the optimizer or RNG lines and the test fails: the resumed run is a different run. How often to checkpoint, and how to do it without stalling a large job, is in [Checkpointing](../distributed-training/scaling-and-fault-tolerance#checkpointing).

## Common traps

- **Assuming a slice is a copy.** Basic slices are views; writing to one changes the original. Fancy and boolean indexing return copies, so writing to their result changes nothing.
- **`(n, 1)` against `(n,)`.** Broadcasts to `(n, n)` silently. Assert shapes where data enters a function.
- **Reductions without `keepdims`.** Fine when the result is used alone, wrong (or wrong only for square inputs) when it is broadcast back.
- **`p[:, labels]` instead of `p[np.arange(n), labels]`.** The first crosses the indices and returns an `n` by `n` array.
- **`a[idx] += 1` with repeated indices.** Each duplicate is counted once. Use `np.add.at` or `np.bincount`.
- **NumPy float64 meeting PyTorch float32.** Convert at the boundary.
- **Comparing NumPy and PyTorch strides.** NumPy counts bytes, PyTorch counts elements.
- **Forgetting that gradients accumulate.** Zero them once per optimizer step, or accumulate on purpose and scale the loss.
- **`no_grad` is not `eval`.** One stops recording the graph, the other changes how dropout and batch norm behave.
- **Storing submodules in a plain list.** Their parameters are not registered, not trained, not moved, not saved.
- **Keeping loss tensors around for logging.** Each one holds its whole graph. Log `loss.item()`.
- **Saving only the model.** Resuming without optimizer state is a different training run.
- **Timing GPU code without synchronizing.** You measure how long it took to queue the kernels.

## Explain it simply

A NumPy array is a long row of numbers in memory plus a little card that says "read this as 2 rows of 3, step 24 bytes to go down a row and 8 to go across". Most clever tricks, like transposing or slicing, just write a new card for the same row of numbers. Broadcasting is a card that says "step 0 bytes", so one row is read again and again as if it were copied, without copying. Doing math on the whole array at once is fast because a compiled loop runs over the numbers, instead of Python looking at each one separately.

PyTorch tensors are the same thing, but they can live on a GPU and they keep a diary. Every time you compute something, the result writes down what it was made from and how. When you call backward, PyTorch reads the diary backwards, and each step hands blame to its ingredients using a rule it knows by heart. The blame adds up in each parameter's `.grad`, like a tab at a bar, which is why you have to clear the tab before every round.

The rest is housekeeping. A module is a labeled box of parameters, a data loader deals out shuffled batches like cards, the optimizer nudges each parameter using its tab, and a checkpoint is a photo of every box, tab and shuffled deck so you can pick up exactly where you left off.

## Practice questions

1. An int64 array has shape `(4, 5)`. What are its strides, and what are the strides of its transpose and of `a[:, ::2]`?
2. Which of these return views and which copies: `a[2:]`, `a.T`, `a[[0, 1]]`, `a[a > 0]`, `a.T.reshape(-1)`, `a.reshape(-1)` for a contiguous `a`?
3. What shape does broadcasting `(4, 1, 3)` with `(5, 1)` give? With `(2, 3)`?
4. A regression model outputs shape `(64, 1)` and the targets have shape `(64,)`. What does `((pred - y) ** 2).mean()` compute, and how do you fix it?
5. `X` has shape `(N, D)`. Write the expression that subtracts each row's mean from that row.
6. Why does `counts[idx] += 1` undercount when `idx` contains duplicates, and what do you use instead?
7. Write the einsum string for batched attention output: weights `(b, h, q, k)` times values `(b, h, k, d)`.
8. In the autograd engine, why must the gradient of the bias in `X @ W + b` be summed over the batch axis?
9. Why does `.backward()` add into `.grad` instead of overwriting it? Give a case where that is the right behavior and a case where it causes a bug.
10. What is the difference between `torch.no_grad()`, `.detach()` and `model.eval()`?
11. Training loss is fine, but validation accuracy changes when you change the validation batch size. What is the most likely bug?
12. You resume training from a checkpoint that contains only `model.state_dict()`, and the loss jumps. Why?

::: details Answers
1. Strides `(40, 8)`: a row is 5 elements of 8 bytes. The transpose has shape `(5, 4)` and strides `(8, 40)`. `a[:, ::2]` has shape `(4, 3)` and strides `(40, 16)`.
2. Views: `a[2:]`, `a.T`, and `a.reshape(-1)` on a contiguous array. Copies: `a[[0, 1]]` and `a[a > 0]` (advanced indexing always copies) and `a.T.reshape(-1)` (no strides can describe the transposed order as one flat run).
3. `(4, 1, 3)` with `(5, 1)`: pad to `(1, 5, 1)`, result `(4, 5, 3)`. With `(2, 3)`: pad to `(1, 2, 3)`; the middle sizes are 1 and 2, compatible, so the result is `(4, 2, 3)`.
4. `pred - y` broadcasts to `(64, 64)`, so it averages the squared difference between every prediction and every target, not matched pairs. Fix with `pred[:, 0]`, `pred.squeeze(1)` or `y[:, None]`, and assert shapes.
5. `X - X.mean(axis=1, keepdims=True)`. Without `keepdims` the `(N,)` result would broadcast against the last axis, which is wrong (and an error unless N equals D).
6. Buffered fancy assignment reads all the selected values, adds 1 to each, and writes them back, so a duplicated position is written twice with the same value. Use `np.add.at(counts, idx, 1)` or `np.bincount(idx, minlength=n)`.
7. `"bhqk,bhkd->bhqd"`. `k` appears in both inputs and not in the output, so it is summed.
8. Broadcasting used each bias element once per example in the batch. By the multivariable chain rule, a value that feeds several outputs gets the sum of the gradients from all of them, so the gradient is summed over the axis broadcasting added.
9. Because a value used in several places must receive the sum of all its gradient contributions, and accumulation across calls follows from the same design. It is right when you deliberately accumulate over micro-batches before one optimizer step. It is a bug when you forget `zero_grad`, so every step's update includes all previous gradients.
10. `torch.no_grad()` is a context in which operations are not recorded in the graph, saving memory and time. `.detach()` returns one tensor that shares data but has no history, so gradients stop flowing through it. `model.eval()` sets the training flag so dropout is off and batch normalization uses running statistics; it does not affect graph recording.
11. Evaluating in training mode. Batch normalization is using the current batch's statistics (and dropout is active), so outputs depend on which and how many examples share a batch. Call `model.eval()` before evaluating, and `model.train()` again afterwards.
12. The optimizer state (momentum, Adam's moment estimates and step counts) and the scheduler position were lost. The optimizer restarts with zero moments (and Adam's bias correction restarts), and the learning rate may restart from the schedule's beginning, so the first updates differ from what the interrupted run would have done.
:::

## Further reading

- NumPy documentation (BSD license): [Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html), [Indexing on ndarrays](https://numpy.org/doc/stable/user/basics.indexing.html), and [numpy.einsum](https://numpy.org/doc/stable/reference/generated/numpy.einsum.html).
- PyTorch documentation, [Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html): how the graph is recorded, leaf tensors, `no_grad` and inference mode, in-place correctness checks.
- PyTorch tutorials, [Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html): tensors, datasets and data loaders, building models, autograd, the optimization loop, saving and loading. [Datasets and DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html) and [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html) go deeper on those two topics.
- PyTorch tutorials, [Introduction to torch.compile](https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html), including graph breaks.
- Andrej Karpathy, [micrograd](https://github.com/karpathy/micrograd) (MIT license): a scalar autograd engine and small neural network library, the inspiration for the engine in this chapter.
- Stanford [CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) (Percy Liang and others), whose second lecture covers PyTorch and resource accounting: FLOPs, memory and arithmetic intensity.
