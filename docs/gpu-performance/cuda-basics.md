---
title: "CUDA basics"
description: "The CUDA programming model: kernels, grids, blocks and threads, shared memory, coalesced access, device memory management and streams, with small kernels."
---

# CUDA basics

**CUDA** is NVIDIA's platform for programming GPUs. You write a **kernel**, a function that thousands of threads run in parallel, and launch it over a grid of thread blocks, managing data movement between CPU and GPU memory yourself.

## Where this fits

[GPU architecture and the memory hierarchy](./gpu-architecture) described the hardware: streaming multiprocessors (SMs) that execute warps of 32 threads, fed from a hierarchy of memories. [The roofline model](./roofline-model) showed that performance depends on how a kernel uses that hierarchy. CUDA is the programming model that exposes both to you. Every PyTorch operation on an NVIDIA GPU ends up as one or more CUDA kernels, so even if you never write one, understanding the model explains what frameworks do on your behalf, why some access patterns are slow, and what profilers are reporting ([Profiling ML workloads](./profiling)). [Writing kernels with Triton](./triton) then shows a higher-level way to write the same kind of code.

The CUDA code in this chapter is illustrative. It is written in CUDA C++ and **is not executed by this book's test suite**, which has no GPU. The Python blocks are plain Python and NumPy models of the same ideas, and those do run.

## The model in one paragraph

A CUDA program runs on the **host** (the CPU) and offloads functions called **kernels** to the **device** (the GPU). Launching a kernel starts many threads that all run the same function. The threads are organized in two levels: threads are grouped into **blocks**, and blocks are arranged in a **grid**. Each thread finds out who it is from built-in index variables and uses that to choose which piece of data to work on. Host and device have separate memories, and you move data between them explicitly.

## A first kernel

The traditional first example is SAXPY, $y \leftarrow a x + y$ on vectors.

```cpp
// Not run here: requires an NVIDIA GPU and the CUDA toolkit.
__global__ void saxpy(int n, float a, const float* x, float* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // this thread's global index
    if (i < n) {                                     // guard: the grid may overshoot n
        y[i] = a * x[i] + y[i];
    }
}

void run(int n, float a, const float* h_x, float* h_y) {
    size_t bytes = n * sizeof(float);
    float *d_x, *d_y;
    cudaMalloc(&d_x, bytes);                               // allocate device memory
    cudaMalloc(&d_y, bytes);
    cudaMemcpy(d_x, h_x, bytes, cudaMemcpyHostToDevice);   // host -> device
    cudaMemcpy(d_y, h_y, bytes, cudaMemcpyHostToDevice);

    int threads_per_block = 256;
    int blocks = (n + threads_per_block - 1) / threads_per_block;   // ceil(n / 256)
    saxpy<<<blocks, threads_per_block>>>(n, a, d_x, d_y);  // launch: returns immediately

    cudaMemcpy(h_y, d_y, bytes, cudaMemcpyDeviceToHost);   // waits for the kernel, then copies
    cudaFree(d_x);
    cudaFree(d_y);
}
```

What to notice:

- `__global__` marks a function as a kernel: callable from the host, executed on the device.
- The kernel body is scalar code for **one** thread. There is no loop over `i`. The loop has been replaced by the launch of many threads, one per element. This is the SIMT model from the architecture chapter.
- `<<<blocks, threads_per_block>>>` is the launch configuration: how many blocks in the grid and how many threads in each.
- Since the total thread count is a multiple of the block size, it usually exceeds `n`. The `if (i < n)` guard stops the extra threads from writing out of bounds.
- Pointers passed to a kernel must point to device memory.

## Grids, blocks and threads

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 620 250" width="620" role="img" aria-label="A grid containing three blocks, with one block expanded to show its threads and their global indices">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="20" y="40" width="580" height="80" rx="4"/>
    <rect x="40" y="58" width="160" height="46"/>
    <rect x="230" y="58" width="160" height="46" stroke-width="3"/>
    <rect x="420" y="58" width="160" height="46"/>
    <path d="M230 104 L60 170 M390 104 L560 170" stroke-dasharray="5 4"/>
    <rect x="60" y="170" width="100" height="40"/><rect x="160" y="170" width="100" height="40"/><rect x="260" y="170" width="100" height="40"/><rect x="360" y="170" width="100" height="40"/><rect x="460" y="170" width="100" height="40"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="310" y="30">grid: one kernel launch (gridDim.x = 3)</text>
    <text x="120" y="86">block 0</text><text x="310" y="86">block 1</text><text x="500" y="86">block 2</text>
    <text x="310" y="160" font-size="12">threads of block 1 (blockDim.x = 256)</text>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle">
    <text x="110" y="188">thread 0</text><text x="210" y="188">thread 1</text><text x="310" y="188">thread 2</text><text x="410" y="188">...</text><text x="510" y="188">thread 255</text>
    <text x="110" y="204">i = 256</text><text x="210" y="204">i = 257</text><text x="310" y="204">i = 258</text><text x="510" y="204">i = 511</text>
  </g>
  <text x="310" y="236" fill="currentColor" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle">i = blockIdx.x * blockDim.x + threadIdx.x</text>
</svg>
</div>
<figcaption>The two-level thread hierarchy. A thread combines its block index and its index within the block into a global index that selects its data.</figcaption>
</figure>

Each thread can read four built-in variables, each with `.x`, `.y` and `.z` components so that grids and blocks can be one, two or three dimensional:

| Variable | Meaning |
|---|---|
| `threadIdx` | this thread's position inside its block |
| `blockIdx` | this block's position inside the grid |
| `blockDim` | number of threads per block |
| `gridDim` | number of blocks in the grid |

Why two levels and not one flat range of threads? Because the block is the unit that maps onto hardware:

- **All threads of a block run on the same SM.** They can therefore share that SM's fast on-chip memory and can wait for each other.
- **Blocks are independent.** The GPU may run them in any order, on any SM, in parallel or one after another. This is what lets the same kernel scale across GPUs with different numbers of SMs.
- Inside a block, threads are executed in warps of 32. A block is limited to 1024 threads.

The index arithmetic can be checked in plain Python by enumerating every (block, thread) pair:

```python
def launch_config(n, threads_per_block):
    """Number of blocks needed to cover n elements (ceiling division)."""
    return (n + threads_per_block - 1) // threads_per_block

def simulate_saxpy(n, a, x, y, threads_per_block=256):
    """Run the SAXPY kernel body once per (block, thread), as the GPU would."""
    y = list(y)
    blocks = launch_config(n, threads_per_block)
    touched = []
    for block_idx in range(blocks):                 # on a GPU these all run in parallel
        for thread_idx in range(threads_per_block):
            i = block_idx * threads_per_block + thread_idx
            if i < n:                               # the bounds guard
                y[i] = a * x[i] + y[i]
                touched.append(i)
    return y, touched, blocks * threads_per_block

out, touched, launched = simulate_saxpy(1000, 2.0, [1.0] * 1000, [3.0] * 1000)
assert out == [5.0] * 1000
assert sorted(touched) == list(range(1000))   # every element handled exactly once
assert launched == 1024                       # 4 blocks of 256: 24 threads do nothing
assert launch_config(1024, 256) == 4 and launch_config(1025, 256) == 5
```

For a 2D problem such as an image or a matrix, use 2D blocks and grids and compute a row and a column:

```cpp
// Not run here. Adds two row-major matrices of size rows x cols.
__global__ void mat_add(const float* a, const float* b, float* c, int rows, int cols) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < rows && col < cols) {
        int i = row * cols + col;       // row-major linear index
        c[i] = a[i] + b[i];
    }
}
// launch: dim3 block(16, 16); dim3 grid((cols + 15) / 16, (rows + 15) / 16);
//         mat_add<<<grid, block>>>(a, b, c, rows, cols);
```

## Memory a kernel can use

A kernel sees several kinds of memory, matching the hardware hierarchy:

| Kind | Scope and lifetime | Where it lives |
|---|---|---|
| Local variables | one thread, one kernel call | registers |
| `__shared__` arrays | one block, one kernel call | the SM's on-chip SRAM |
| Global (device) memory | everything, until freed | HBM, reached through L2 |

### Shared memory and synchronization

Shared memory is the programmer's handle on fast on-chip storage. The standard pattern is: load a tile of data from global memory into shared memory once, do many operations on it there, write the result back once. That is the tiling idea from [The roofline model](./roofline-model) expressed in code.

Because threads of a block share this memory, they need a way to coordinate. `__syncthreads()` is a barrier: no thread of the block continues past it until all have arrived. The example sums the elements owned by one block using a tree of pairwise additions.

```cpp
// Not run here. Assumes blockDim.x == 256.
__global__ void block_sum(const float* x, float* partial, int n) {
    __shared__ float buf[256];               // one copy per block
    int t = threadIdx.x;
    int i = blockIdx.x * blockDim.x + t;
    buf[t] = (i < n) ? x[i] : 0.0f;          // one read from global memory per thread
    __syncthreads();                         // everyone has written buf

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (t < stride) {
            buf[t] += buf[t + stride];       // pairwise add, all in shared memory
        }
        __syncthreads();                     // finish this level before the next
    }
    if (t == 0) partial[blockIdx.x] = buf[0];   // one write per block
}
```

After $\log_2 256 = 8$ rounds, `buf[0]` holds the block's sum. Without the barriers, a thread could read `buf[t + stride]` before its neighbour had finished updating it: a data race. The same structure in Python, with each round's updates applied together the way the barrier guarantees:

```python
def simulate_block_sum(values):
    """Tree reduction over one block; len(values) must be a power of two."""
    buf = list(values)
    rounds = 0
    stride = len(buf) // 2
    while stride > 0:
        # All threads with t < stride act "simultaneously": read old values, then write.
        updates = [buf[t] + buf[t + stride] for t in range(stride)]
        buf[:stride] = updates
        stride //= 2
        rounds += 1
    return buf[0], rounds

total, rounds = simulate_block_sum(list(range(256)))
assert total == sum(range(256))
assert rounds == 8          # log2(256) parallel steps instead of 255 sequential ones
```

Threads in different blocks cannot use `__syncthreads()` with each other. If several threads anywhere must update the same global location, use an atomic operation such as `atomicAdd`, or restructure the kernel so that each output has exactly one writer.

## Coalesced memory access

When the 32 threads of a warp execute a load or store, the hardware combines their individual addresses into as few memory transactions as it can. If the threads touch 32 consecutive floats, the whole warp is served by one contiguous chunk. That is a **coalesced** access. If the addresses are scattered, the warp needs many transactions, each fetching a chunk of which only a few bytes are wanted. Bandwidth is spent hauling bytes that nobody uses.

The rule of thumb: **adjacent threads should access adjacent memory.**

A small model makes this countable. Assume memory is served in aligned 128-byte chunks (a simplification chosen for illustration) and count how many distinct chunks one warp touches.

```python
CHUNK = 128   # bytes per memory transaction in this simplified model

def transactions(addresses):
    """Distinct aligned chunks touched by one warp's byte addresses."""
    return len({addr // CHUNK for addr in addresses})

WARP = range(32)
FLOAT = 4

# 1. Thread t reads element t of a float array: consecutive addresses.
contiguous = [t * FLOAT for t in WARP]
assert transactions(contiguous) == 1

# 2. A 1024-column row-major matrix, with thread t reading row t of one column.
cols = 1024
down_a_column = [(t * cols + 5) * FLOAT for t in WARP]
assert transactions(down_a_column) == 32          # every thread lands in a different chunk

# 3. Array of structs: 8 floats per record, thread t reads field 0 of record t.
aos = [t * 8 * FLOAT for t in WARP]
assert transactions(aos) == 8                     # 7/8 of each fetched chunk is unused

# 4. Struct of arrays: field 0 of all records stored contiguously.
soa = [t * FLOAT for t in WARP]
assert transactions(soa) == 1
```

Three practical consequences:

- **Map the fastest-varying thread index to the fastest-varying memory index.** For a row-major matrix, let `threadIdx.x` walk along a row, as `mat_add` does above.
- **Prefer a struct of arrays to an array of structs** when a kernel uses only some fields.
- **Gather and scatter are expensive.** Indexing with arbitrary indices (embedding lookups, sparse operations) is uncoalesced by nature. This is part of why such operations run far below the bandwidth bound.

## Occupancy

An SM can keep many warps resident and switches among them to hide memory latency. How many it can hold is limited by what each thread and block requests: registers per thread and shared memory per block. **Occupancy** is the ratio of resident warps to the maximum the SM supports. A kernel that asks for a lot of shared memory per block can fit only a few blocks per SM, leaving the scheduler with little to switch to when warps stall. Higher occupancy is not always faster, but very low occupancy in a memory-latency-bound kernel is a common cause of disappointing speed, and it is the main trade-off when choosing tile sizes.

## Managing device memory

Host and device memory are separate address spaces. The basic calls are:

| Call | Purpose |
|---|---|
| `cudaMalloc`, `cudaFree` | allocate and free device memory |
| `cudaMemcpy` | copy between host and device, or device and device |
| `cudaMallocHost` | allocate pinned (page-locked) host memory for faster and asynchronous transfers |
| `cudaMallocManaged` | unified memory: one pointer valid on both sides, pages migrated on demand |

Allocation on the device is slow compared with a host `malloc`, so frameworks do not call `cudaMalloc` for every tensor. PyTorch keeps a caching allocator: when a tensor is freed, its block returns to a pool and is reused for later tensors. This is why the memory reported by `nvidia-smi` (what the process has reserved from the driver) is usually larger than the memory your live tensors occupy, and why memory can be fragmented even when the total free amount looks sufficient.

## Asynchronous execution and streams

A kernel launch does not wait for the kernel to finish. It places the work in a queue and returns to the host immediately. The host thread carries on, typically queueing more work, while the device executes. The host blocks only when it needs a result, for example on a synchronous copy back or an explicit `cudaDeviceSynchronize()`.

A **stream** is one such queue: a sequence of operations (kernel launches and copies) that execute in the order they were issued. Operations in *different* streams have no ordering guarantee relative to each other and may overlap.

```cpp
// Not run here. Overlap a host->device copy with an unrelated kernel.
cudaStream_t s1, s2;
cudaStreamCreate(&s1);
cudaStreamCreate(&s2);

cudaMemcpyAsync(d_next, h_next_pinned, bytes, cudaMemcpyHostToDevice, s1);  // needs pinned host memory
train_step<<<grid, block, 0, s2>>>(d_current);                             // runs concurrently

cudaStreamSynchronize(s1);     // wait for one stream
cudaDeviceSynchronize();       // wait for everything on the device
```

Streams are how a data loader uploads the next batch while the current one is being processed, and how serving systems overlap independent pieces of work. If no stream is given, operations go to a default stream.

Asynchrony has two consequences that surprise people coming from CPU code:

- **Timing.** Wrapping a launch in a host timer measures the time to enqueue, not to execute. You must synchronize before reading the clock. See [Profiling ML workloads](./profiling).
- **Errors.** A fault in a kernel may be reported by a later, unrelated call, because that is when the host next talks to the device.

## How this maps to PyTorch

| In PyTorch | In CUDA terms |
|---|---|
| `x.to("cuda")` | `cudaMemcpy` host to device (asynchronous with `non_blocking=True` and pinned memory) |
| `a + b`, `a @ b` | one or more kernel launches from a library such as cuBLAS or cuDNN, queued on a stream |
| `DataLoader(pin_memory=True)` | batches allocated in pinned host memory |
| `torch.cuda.synchronize()` | `cudaDeviceSynchronize` |
| `x.item()`, `x.cpu()`, `print(x)` | device to host copy, which forces a wait for all queued work |
| `torch.cuda.memory_allocated()` versus `memory_reserved()` | live tensors versus the caching allocator's pool |

The typical deep learning workload therefore looks like a Python thread issuing a rapid series of kernel launches. When each kernel is large, the GPU is the bottleneck and Python's speed is irrelevant. When each kernel is tiny, the GPU waits for Python, and no amount of kernel tuning helps.

Tensors, devices and the asynchronous behavior of `.item()` are covered from the user's side in [NumPy and PyTorch fundamentals](../deep-learning/numpy-and-pytorch#pytorch-tensors-and-devices).

The fix for the launch overhead of many tiny kernels is [CUDA graphs](../inference-serving/serving-frameworks#cuda-graphs).

A compiler attacks the same launch overhead by fusing operations into fewer kernels; see [ML compilers and runtimes](./compilers-and-runtimes).

## Common traps

- **Forgetting the bounds guard.** The grid almost always launches more threads than elements. Without `if (i < n)` the extras write past the end of the array.
- **Assuming blocks run in order.** They do not, and they cannot wait for each other. Any dependence between blocks must go through atomics or a second kernel launch.
- **Missing a barrier.** Reading shared memory that another thread is still writing gives results that vary from run to run.
- **Striding the wrong way.** Walking down a column of a row-major array with `threadIdx.x` turns one transaction per warp into 32.
- **Timing without synchronizing.** You measure the launch, which takes microseconds regardless of the work.
- **Passing a host pointer to a kernel**, or dereferencing a device pointer on the host. They are different address spaces.
- **Oversized tiles.** Asking for the maximum shared memory per block can lower occupancy enough to lose more than the tiling gained.

## Explain it simply

Writing a CUDA kernel is like writing an instruction card for one worker, then photocopying it for thousands of workers. Each worker gets a badge with two numbers, a team number and a seat number, and uses them to work out which item on a long conveyor belt is theirs. Workers on the same team sit at one table, so they can share a small whiteboard and can agree to pause until everyone at the table has finished a step. Different teams are in different rooms and cannot talk. The belt delivers items in trays, so things go fastest when neighbours at a table want neighbouring items: one tray serves all of them. Meanwhile the manager (the CPU) does not stand and watch. They drop off a stack of instruction cards and go on to prepare the next job, only coming back to wait when they need an answer.

## Practice questions

1. What does `__global__` mean, and why does the SAXPY kernel contain no loop?
2. A kernel is launched over $n = 10{,}000$ elements with 256 threads per block. How many blocks are needed, how many threads are launched, and how many of them do no work?
3. Write the expression for a thread's global 1D index. What goes wrong without the `if (i < n)` guard?
4. Give two things threads in the same block can do that threads in different blocks cannot, and say what hardware fact makes this possible.
5. What does `__syncthreads()` do, and what bug appears if it is removed from the tree reduction?
6. Define coalesced access. In a row-major matrix, which traversal is coalesced: thread `t` reads `a[row][t]` or thread `t` reads `a[t][col]`?
7. Why can an array of structs be several times slower than a struct of arrays for a kernel that reads one field?
8. What is a stream? Give one use for having more than one.
9. A script calls a GPU matrix multiply and times it with a host timer, reporting 20 microseconds for a huge matrix. What happened, and how do you fix the measurement?
10. Why does `nvidia-smi` often show more memory in use than the sum of your live tensors?

::: details Answers
1. It marks a function as a kernel, launched from the host and run on the device. The kernel body describes the work of one thread. The loop is implicit in the launch of one thread per element.
2. $\lceil 10000/256 \rceil = 40$ blocks, $40 \times 256 = 10{,}240$ threads, of which 240 fail the bounds check and do nothing.
3. `i = blockIdx.x * blockDim.x + threadIdx.x`. Without the guard, threads with $i \ge n$ read and write beyond the arrays, corrupting memory or faulting.
4. They can share `__shared__` memory and synchronize with `__syncthreads()`. All threads of a block run on one SM, which owns that on-chip memory.
5. It is a barrier that every thread in the block must reach before any continues. Without it, a thread may read `buf[t + stride]` before the owning thread has finished the previous round's update, a data race that gives wrong or non-reproducible sums.
6. Access is coalesced when the threads of a warp touch adjacent addresses so the hardware can serve them with few transactions. `a[row][t]` is coalesced, since consecutive threads read consecutive elements of one row. `a[t][col]` strides by a whole row per thread and is not.
7. With an array of structs the wanted field of consecutive records is separated by the other fields, so each fetched chunk contains mostly unused bytes and the warp needs several transactions. With a struct of arrays the field is contiguous and one transaction serves the warp.
8. An ordered queue of device operations. Operations in different streams may run concurrently, so a second stream lets you, for example, copy the next batch to the device while the current batch is being processed.
9. The launch is asynchronous, so the timer measured only the time to enqueue the kernel. Call `cudaDeviceSynchronize()` (in PyTorch, `torch.cuda.synchronize()`) before starting and before stopping the timer.
10. The framework's caching allocator keeps freed blocks reserved for reuse instead of returning them to the driver, so reserved memory exceeds allocated memory.
:::

## Further reading

- [NVIDIA CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/). The primary reference for kernels, the thread hierarchy, shared memory, streams and the performance guidelines on memory access.
- [NVIDIA CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/). Coalescing, shared memory use, pinned memory and asynchronous transfers in more depth.
- Mark Harris, [An Even Easier Introduction to CUDA](https://developer.nvidia.com/blog/even-easier-introduction-cuda/). A short official tutorial that builds and runs a first kernel.
- [PyTorch documentation: CUDA semantics](https://pytorch.org/docs/stable/notes/cuda.html). Asynchronous execution, the caching allocator, pinned memory and streams from the framework's side.
