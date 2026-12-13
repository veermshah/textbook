---
title: "GPU architecture and the memory hierarchy"
description: "Why GPUs trade latency for throughput, how SIMT, warps, streaming multiprocessors and tensor cores work, and why memory bandwidth limits most ML code."
---

# GPU architecture and the memory hierarchy

A **GPU** is a processor built for throughput: thousands of simple cores run the same instruction on different data, organized into streaming multiprocessors with a deep memory hierarchy. Understanding that hardware explains why most ML code is limited by memory bandwidth rather than arithmetic.

## Where this fits

Every model in this book, from the networks in [Neural networks and backpropagation](../deep-learning/backpropagation) to the stacks in [Transformers in detail](../llms/transformers), is in the end a long list of matrix multiplications and elementwise operations. How fast that list runs is decided by hardware. This chapter builds the mental model of a GPU that the rest of this group of chapters relies on: [The roofline model](./roofline-model) turns it into arithmetic, [CUDA basics](./cuda-basics) and [Writing kernels with Triton](./triton) show how you program it, and [Profiling ML workloads](./profiling) shows how to check your model of the machine against reality. The same picture explains serving behaviour in [Prefill, decode and the KV cache](../inference-serving/prefill-and-decode).

The general background on processors and caches lives in [Computer architecture and digital logic](../systems-and-theory/computer-architecture-and-digital-logic). Here we only need the parts that differ on a GPU.

The single most useful idea in the chapter: **a GPU is a throughput machine, and most of the time its throughput is limited by how fast bytes move, not by how fast it can multiply.**

## Latency versus throughput

Two different questions can be asked of a processor.

- **Latency**: how long does one task take from start to finish?
- **Throughput**: how many tasks finish per second when there are many of them?

A CPU core is built to minimize latency for one unpredictable thread of instructions. Most of its transistors do not compute anything. They predict branches, reorder instructions, speculate, and hold large caches, all so that a single chain of dependent, branchy steps finishes as soon as possible.

A GPU makes the opposite trade. It gives up almost all of that machinery and spends the transistors on thousands of simple arithmetic lanes. Any single lane is slower than a CPU core. All of them together finish far more arithmetic per second, provided the work can be split into many independent pieces that do the same thing.

Neural network math fits this exactly. To add two tensors, every output element is computed the same way and none depends on another. To multiply matrices, every output entry is an independent dot product. There are no data-dependent branches and the work is known in advance.

A small model makes the trade concrete. Suppose a device has a fixed startup cost per job (launching the work, moving data) and then a rate at which it processes elements. The numbers below are invented for illustration only.

```python
def job_time(n_elements, overhead_s, elements_per_s):
    """Time to process a job: fixed overhead plus work divided by throughput."""
    return overhead_s + n_elements / elements_per_s

# Illustrative numbers, not measurements of any real device.
CPU = dict(overhead_s=1e-7, elements_per_s=1e9)    # starts instantly, modest rate
GPU = dict(overhead_s=2e-5, elements_per_s=1e11)   # slow to start, huge rate

def faster_device(n):
    return "cpu" if job_time(n, **CPU) < job_time(n, **GPU) else "gpu"

assert faster_device(1_000) == "cpu"          # tiny job: overhead dominates
assert faster_device(10_000_000) == "gpu"     # big job: throughput dominates

# Break-even size: overheads differ by 2e-5 s, per-element costs by (1e-9 - 1e-11) s.
break_even = (GPU["overhead_s"] - CPU["overhead_s"]) / (1 / CPU["elements_per_s"] - 1 / GPU["elements_per_s"])
assert 20_000 < break_even < 21_000
```

The shape of this result is real even though the numbers are not: small jobs lose on a GPU, large uniform jobs win by a wide margin. This is why batching matters so much in both training and serving, and why a model made of thousands of tiny operations can run a GPU at a few percent of its capability (the "overhead-bound" regime in [Profiling ML workloads](./profiling)).

## SIMT: one instruction, many threads

There are two classic ways to run the same operation on many data elements.

- **SIMD** (single instruction, multiple data): the CPU has wide registers, and one instruction operates on, say, 8 or 16 numbers at once. The programmer or compiler must express the code as vector operations.
- **SIMT** (single instruction, multiple threads): the model NVIDIA GPUs use. You write ordinary scalar code for one thread. The hardware runs many copies of that thread and executes them in lockstep groups.

On NVIDIA GPUs the lockstep group is called a **warp** and contains 32 threads. All threads of a warp start at the same program address and the warp executes one common instruction at a time. Each thread has its own registers, so each works on its own data, but they share the instruction stream. A warp is the hardware's real unit of scheduling. The "thread" is a convenient fiction that lets you write scalar code and get vector execution.

The fiction leaks at branches. If threads in a warp disagree about an `if`, the warp cannot follow both paths at once. It runs the `then` path with the disagreeing threads masked off (they sit idle), then runs the `else` path with the mask flipped. This is **branch divergence**: correctness is preserved, but the warp pays for both paths.

<figure>
<svg viewBox="0 0 560 190" width="560" role="img" aria-label="A warp of eight threads executing an if and else branch in two passes with different threads active in each">
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13">
    <text x="10" y="45">pass 1: then-path</text>
    <text x="10" y="105">pass 2: else-path</text>
    <text x="150" y="165" font-size="12">filled = thread active, hollow = thread masked (idle)</text>
  </g>
  <g stroke="currentColor" stroke-width="1.5">
    <rect x="150" y="26" width="36" height="30" fill="currentColor" fill-opacity="0.35"/>
    <rect x="196" y="26" width="36" height="30" fill="none"/>
    <rect x="242" y="26" width="36" height="30" fill="currentColor" fill-opacity="0.35"/>
    <rect x="288" y="26" width="36" height="30" fill="currentColor" fill-opacity="0.35"/>
    <rect x="334" y="26" width="36" height="30" fill="none"/>
    <rect x="380" y="26" width="36" height="30" fill="none"/>
    <rect x="426" y="26" width="36" height="30" fill="currentColor" fill-opacity="0.35"/>
    <rect x="472" y="26" width="36" height="30" fill="none"/>
    <rect x="150" y="86" width="36" height="30" fill="none"/>
    <rect x="196" y="86" width="36" height="30" fill="currentColor" fill-opacity="0.35"/>
    <rect x="242" y="86" width="36" height="30" fill="none"/>
    <rect x="288" y="86" width="36" height="30" fill="none"/>
    <rect x="334" y="86" width="36" height="30" fill="currentColor" fill-opacity="0.35"/>
    <rect x="380" y="86" width="36" height="30" fill="currentColor" fill-opacity="0.35"/>
    <rect x="426" y="86" width="36" height="30" fill="none"/>
    <rect x="472" y="86" width="36" height="30" fill="currentColor" fill-opacity="0.35"/>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle">
    <text x="168" y="18">t0</text><text x="214" y="18">t1</text><text x="260" y="18">t2</text><text x="306" y="18">t3</text><text x="352" y="18">t4</text><text x="398" y="18">t5</text><text x="444" y="18">t6</text><text x="490" y="18">t7</text>
  </g>
</svg>
<figcaption>Branch divergence, drawn with 8 threads instead of 32. The warp runs each side of the branch in turn, and in each pass only some lanes do useful work.</figcaption>
</figure>

A toy simulation shows the cost. Each "instruction slot" is one step the whole warp spends, whether or not every lane is active.

```python
def warp_slots(conditions, then_len, else_len):
    """Instruction slots a warp spends on an if/else.

    conditions: one bool per thread. A path is executed if at least one thread takes it.
    """
    slots = 0
    if any(conditions):
        slots += then_len
    if not all(conditions):
        slots += else_len
    return slots

uniform = [True] * 32
mixed = [i % 2 == 0 for i in range(32)]

assert warp_slots(uniform, then_len=10, else_len=10) == 10   # everyone agrees: one path
assert warp_slots(mixed, then_len=10, else_len=10) == 20     # divergence: both paths

def lane_utilization(conditions, then_len, else_len):
    useful = sum(then_len if c else else_len for c in conditions)
    return useful / (len(conditions) * warp_slots(conditions, then_len, else_len))

assert lane_utilization(uniform, 10, 10) == 1.0
assert lane_utilization(mixed, 10, 10) == 0.5
```

Deep learning kernels rarely diverge, which is one more reason they suit GPUs. Code with heavy per-element branching (parsing, tree traversal, graph search) does not.

## Inside the chip: streaming multiprocessors

An NVIDIA GPU is a collection of identical units called **streaming multiprocessors** (SMs). An SM is the closest thing to a "core". Each SM contains:

- Arithmetic units that execute warps.
- A warp scheduler. An SM holds many more warps than it can execute at one instant. When one warp is waiting on a memory read, the scheduler switches to another that is ready. Switching is cheap because every warp keeps its own registers. This is how the GPU hides memory latency: by always having other work to do, not by predicting what one thread will need.
- A register file, shared out among the resident threads.
- A small, fast on-chip memory used as L1 cache and as programmer-controlled **shared memory**.
- **Tensor cores** (described below).

The whole chip adds a larger L2 cache shared by all SMs and the main device memory.

As one concrete, citable example: the FlashAttention paper describes the NVIDIA A100 as having 108 SMs, each with 192 KB of on-chip SRAM, alongside 40 to 80 GB of main memory (see Further reading). The counts differ between GPU models. The structure does not.

### Tensor cores

A tensor core is a specialized circuit that performs a small matrix multiply-and-accumulate, $D = A \cdot B + C$, as one hardware operation, typically at reduced precision (FP16, BF16, and on recent parts 8-bit formats). Because dense matrix multiplication is the dominant operation in deep learning, giving it a dedicated circuit raises peak arithmetic throughput by a large factor compared with doing the same multiply-adds on the general-purpose units.

NVIDIA's datasheet for the A100 shows the size of the effect: a peak of 19.5 TFLOPS for FP32 on the general units versus 312 TFLOPS for FP16 or BF16 on tensor cores, a factor of 16. Two consequences follow.

1. You only get tensor-core speed if the work is expressed as matrix multiplication (or convolution) in a supported precision. This is the hardware reason behind [Mixed precision and numerics](./mixed-precision).
2. Peak arithmetic is now so high that the memory system, which did not get 16 times faster, becomes the limit for most operations. That is the subject of the next section and of [The roofline model](./roofline-model).

## The memory hierarchy

Like a CPU, a GPU has several kinds of storage that trade capacity against speed. From fastest and smallest to slowest and largest:

| Level | Scope | What it holds |
|---|---|---|
| Registers | one thread | local variables of the running kernel |
| Shared memory / L1 (SRAM) | one SM | data a block of threads is actively working on |
| L2 cache (SRAM) | whole GPU | recently used pieces of device memory |
| Device memory (HBM or GDDR, "VRAM") | whole GPU | weights, activations, gradients, optimizer state |

Beyond the GPU sit host RAM, reached over PCIe, and then disk or network storage.

Some terms:

- **SRAM** (static RAM) is the fast on-chip memory used for registers, shared memory and caches. It is expensive in area, so there is little of it.
- **HBM** (high bandwidth memory) is stacked DRAM placed right next to the GPU die. It is what "GPU memory" or "VRAM" means on data-center GPUs. Consumer cards use GDDR, which plays the same role.
- **Bandwidth** is the rate at which a memory level can deliver bytes, in GB/s. It is to memory what FLOP/s is to arithmetic.

The FlashAttention paper gives a useful pair of figures for the A100: HBM bandwidth of roughly 1.5 to 2.0 TB/s, and on-chip SRAM bandwidth estimated at around 19 TB/s. NVIDIA's datasheet lists 2,039 GB/s for the 80 GB model. So the on-chip memory is about ten times faster than main memory but, at 108 times 192 KB, about 20 MB in total against 80 GB, it is thousands of times smaller.

<figure>
<svg viewBox="0 0 600 270" width="600" role="img" aria-label="Pyramid of GPU memory levels from registers at the top to host memory at the bottom, getting larger and slower downward">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="240" y="15" width="120" height="38"/>
    <rect x="195" y="65" width="210" height="38"/>
    <rect x="150" y="115" width="300" height="38"/>
    <rect x="90" y="165" width="420" height="38"/>
    <rect x="30" y="215" width="540" height="38" stroke-dasharray="6 4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="300" y="39">registers</text>
    <text x="300" y="89">shared memory / L1, per SM</text>
    <text x="300" y="139">L2 cache, whole GPU</text>
    <text x="300" y="189">device memory (HBM): tens of GB, about 2 TB/s on an A100</text>
    <text x="300" y="239">host RAM and storage, reached over PCIe (much slower link)</text>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="10" y="28">fast, tiny</text>
    <text x="10" y="205">slow, huge</text>
  </g>
</svg>
<figcaption>The GPU memory hierarchy. Each step down holds far more and delivers it far more slowly. Fast kernels keep their inner loop in the top three levels.</figcaption>
</figure>

### Why bandwidth is the number that matters

Take the A100 figures above and ask how much arithmetic the chip can do per byte that main memory can deliver:

$$
\frac{312 \times 10^{12}\ \text{FLOP/s}}{2.039 \times 10^{12}\ \text{B/s}} \approx 153\ \text{FLOP per byte}.
$$

Unless a kernel performs about 150 floating-point operations for every byte it pulls from HBM, the tensor cores are waiting for data. Adding two FP16 tensors performs one operation per six bytes moved (two 2-byte reads and one 2-byte write). It is short of the threshold by a factor of roughly 900. For such an operation the multipliers are irrelevant. Its speed is its byte count divided by bandwidth.

```python
A100_HBM_BYTES_PER_S = 2.039e12      # NVIDIA A100 80GB datasheet
A100_FP16_TENSOR_FLOPS = 312e12      # same datasheet, FP16/BF16 tensor core peak

flops_per_byte_needed = A100_FP16_TENSOR_FLOPS / A100_HBM_BYTES_PER_S
assert 152 < flops_per_byte_needed < 154

def elementwise_add_seconds(n_elements, bytes_per_element):
    """Lower bound on time for c = a + b when limited by memory bandwidth."""
    bytes_moved = 3 * n_elements * bytes_per_element      # read a, read b, write c
    return bytes_moved / A100_HBM_BYTES_PER_S

# One billion FP16 elements: 6 GB of traffic, about 3 ms no matter how fast the arithmetic is.
t = elementwise_add_seconds(10**9, 2)
assert 2.9e-3 < t < 3.0e-3
```

This is why the practical advice for GPU performance so often reduces to "touch main memory less": fuse several elementwise operations into one pass, keep data in on-chip memory while it is being reused, and store fewer bytes per number.

### Host to device transfer

Device memory is separate from host RAM. A tensor created on the CPU must be copied across the PCIe link before a kernel can use it, and that link is far slower than HBM. Three habits follow.

- Move data to the GPU once and keep it there. A stray `.cpu()` or `.item()` inside a training loop forces a transfer and, as [Profiling ML workloads](./profiling) explains, also forces the CPU to wait for all queued GPU work.
- Use **pinned** (page-locked) host memory for input batches. The operating system cannot move pinned pages, so the driver can copy them directly without an intermediate staging copy.
- Transfers can overlap with computation if they are issued asynchronously, which is how data loaders keep the GPU fed.

On multi-socket hosts, which socket the memory sits on matters too; see [NUMA](../systems-and-theory/operating-systems#numa).

## Putting the picture together

When you call a GPU operation from Python, this happens:

1. The CPU thread hands a **kernel** (a function to run on the GPU) and its arguments to the driver. The call returns almost immediately. Execution is asynchronous.
2. The GPU splits the kernel's threads into blocks and assigns blocks to SMs ([CUDA basics](./cuda-basics) covers this layout).
3. Each SM runs its warps, switching among them whenever one stalls on memory.
4. Data flows from HBM through L2 into the SM's own memory and registers, results flow back.

Three things can limit the speed of this process, and telling them apart is the core diagnostic skill:

- **Compute**: the arithmetic units are saturated. Typical of large matrix multiplications.
- **Memory bandwidth**: the SMs are waiting on HBM. Typical of elementwise operations, normalization, and naive attention.
- **Overhead**: the GPU is idle while the CPU decides what to launch next. Typical of small tensors and Python-heavy loops.

## Common traps

- **Reading "GPU utilization" as efficiency.** The utilization figure reported by monitoring tools says a kernel was running, not that the arithmetic units were busy. A memory-bound kernel shows 100%.
- **Comparing devices by peak FLOP/s alone.** For most operations bandwidth is the binding limit, so two GPUs with the same bandwidth run them at about the same speed.
- **Confusing capacity with bandwidth.** 80 GB says how much fits. 2 TB/s says how fast it moves. They are separate constraints, and both bite: capacity limits model and batch size, bandwidth limits speed.
- **Assuming one GPU thread is like one CPU thread.** A GPU thread is one lane of a warp. Alone it is slow, and it cannot branch independently for free.
- **Forgetting the PCIe hop.** Benchmarks that include host-to-device copies of fresh data often measure the copy, not the computation.
- **Quoting one GPU's numbers for another.** SM counts, SRAM sizes and bandwidths vary by model. Look them up for the device in front of you.

## Explain it simply

A CPU is like a few brilliant workers who can each handle any complicated task quickly. A GPU is like a stadium full of people who can each only do simple sums, but who all do them at the same moment when a single caller shouts instructions. That works well when everyone has the same kind of sum to do, which is exactly what neural networks need. The catch is the supply line. The numbers to be added are kept in a big warehouse next door, and the doors are only so wide. Most of the time the crowd is not limited by how fast it can add but by how fast the numbers can be carried in and out. Good GPU code keeps the numbers it is working on close at hand, on small desks inside the stadium, and makes as few trips to the warehouse as it can.

## Practice questions

1. Define latency and throughput. Which does a CPU core optimize, which does a GPU optimize, and what does each give up?
2. What is a warp, and what does it mean that its threads share an instruction stream?
3. A warp reaches an `if/else` where half the threads take each side, and each side is 10 instructions long. How many instruction slots does the warp spend, and what fraction of lane-slots do useful work?
4. Why does an SM keep more warps resident than it can execute at once?
5. List the levels of the GPU memory hierarchy from fastest to slowest and say what each is typically used for.
6. Using the A100 figures in this chapter, how many FLOPs per byte of HBM traffic must a kernel perform before arithmetic, not memory, becomes the limit? What does that imply for `c = a + b`?
7. What is a tensor core and what conditions must hold for your code to benefit from one?
8. Why can a tiny model run faster on a CPU than on a GPU?
9. What is pinned memory and why does it speed up host-to-device copies?
10. A monitoring tool reports 100% GPU utilization. Give two very different situations that would both produce this reading.

::: details Answers
1. Latency is the time for one task. Throughput is tasks completed per unit time. A CPU core minimizes latency of a single unpredictable instruction stream and spends its transistors on prediction, reordering and caches, so it has few arithmetic lanes. A GPU maximizes throughput with thousands of simple lanes and gives up single-thread speed and cheap branching.
2. A warp is a group of 32 threads that the hardware schedules and executes together. They have separate registers and data but execute one common instruction at a time, so you write scalar code and get vector-style execution.
3. 20 slots, because both sides must be run. With 32 lanes that is 640 lane-slots, of which 320 do useful work: 50%.
4. So that when a warp stalls on a memory access the scheduler can run a different warp. Oversubscription hides memory latency and keeps the arithmetic units busy.
5. Registers (per-thread locals), shared memory and L1 (per-SM working data), L2 cache (GPU-wide recently used data), device memory or HBM (weights, activations, optimizer state), then host RAM and storage across PCIe.
6. $312 / 2.039 \approx 153$ FLOP per byte. An FP16 add does 1 FLOP per 6 bytes, about 900 times too little, so it is entirely limited by memory bandwidth.
7. A circuit that performs a small matrix multiply-accumulate as one operation at reduced precision. The work must be a matrix multiply or convolution, in a supported data type such as FP16 or BF16, and large enough that the kernel is not memory-bound or overhead-bound.
8. Each GPU operation has fixed costs: launching the kernel, and possibly transferring data. For small tensors these costs exceed the compute time, and the CPU's low startup cost wins.
9. Host memory that the OS is not allowed to page out or move. The driver can transfer it directly to the device without first copying it to a staging buffer, and the copy can run asynchronously.
10. A compute-bound matrix multiply that really is using the arithmetic units fully, and a memory-bound elementwise kernel (or a stream of tiny kernels) that keeps "a kernel running" while the arithmetic units mostly wait.
:::

## Further reading

- [NVIDIA CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/). The primary source for SIMT, warps, the thread hierarchy and the memory hierarchy. See the "Hardware Implementation" chapter.
- [NVIDIA A100 datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf). Source for the 19.5 TFLOPS, 312 TFLOPS and 2,039 GB/s figures used here.
- Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra and Christopher Ré, [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135). Section 2.1 summarizes the GPU memory hierarchy and is the source for the SM count and SRAM figures quoted above.
- [NVIDIA: GPU Performance Background User's Guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html). Short official overview of how GPUs execute deep learning operations.
- Horace He, [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html). The compute, memory bandwidth and overhead framing, with experiments.
- Kayvon Fatahalian and Kunle Olukotun, [Stanford CS149: Parallel Computing](https://gfxcourses.stanford.edu/cs149/fall23). Free lecture slides covering SIMD, GPU execution and memory bandwidth limits.
