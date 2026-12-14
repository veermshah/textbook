---
title: "Profiling ML workloads"
description: "A method for finding the real bottleneck in ML code: correct GPU timing, what utilization means, compute vs memory vs overhead tests, MFU, and profiler use."
---

# Profiling ML workloads

**Profiling** measures where a program actually spends its time instead of guessing. For ML workloads that means timing GPU work correctly, telling compute-bound, memory-bound and overhead-bound code apart, and reading profiler traces to find the real bottleneck.

## Where this fits

The earlier chapters in this group built a model of the machine: what the hardware is ([GPU architecture and the memory hierarchy](./gpu-architecture)), what bounds a kernel's speed ([The roofline model](./roofline-model)), how kernels run ([CUDA basics](./cuda-basics)), and two major levers ([Writing kernels with Triton](./triton), [Mixed precision and numerics](./mixed-precision)). A model of the machine tells you what *could* be slow. Profiling tells you what *is* slow in the program in front of you. Without it, optimization effort lands on whatever is most interesting, which is rarely what is most expensive.

The same method applies to training loops ([Training in practice and debugging](../deep-learning/training-and-debugging)), to multi-GPU jobs ([Scaling efficiency and fault tolerance](../distributed-training/scaling-and-fault-tolerance)) and to serving ([Latency and throughput models](../inference-serving/latency-and-throughput)).

## The method

Profiling is an experiment loop, not a tool.

1. **Choose the metric.** For training: samples or tokens per second, or time per step. For serving: latency percentiles and throughput at a stated load. Write it down before touching anything.
2. **Measure a baseline** end to end, in steady state, more than once.
3. **Break the time down** from the top: data loading, host-to-device transfer, forward, backward, optimizer, logging, and (for distributed jobs) communication.
4. **Form one hypothesis** about the largest piece and predict what a fix should gain.
5. **Change one thing and re-measure.** If the gain does not match the prediction, your model of the program is wrong, which is the most valuable thing a profile can tell you.

### Why the largest piece comes first: Amdahl's law

If a fraction $p$ of the runtime is sped up by a factor $s$, the overall speedup is

$$
\text{speedup} = \frac{1}{(1 - p) + p/s}.
$$

Even an infinite speedup of that part cannot beat $1/(1-p)$.

```python
def amdahl(p, s):
    """Overall speedup when a fraction p of the time is made s times faster."""
    return 1.0 / ((1.0 - p) + p / s)

# A heroic 10x on something that is 10% of the step gains almost nothing...
assert round(amdahl(0.10, 10), 2) == 1.10
# ...while a modest 1.5x on the 80% piece gains more.
assert round(amdahl(0.80, 1.5), 2) == 1.36
# The ceiling for optimizing a 10% piece, no matter how well:
assert round(amdahl(0.10, float("inf")), 2) == 1.11
```

## Timing GPU code correctly

GPU execution is asynchronous ([CUDA basics](./cuda-basics)). A call into the framework queues a kernel and returns. The host only waits when it needs a value back. Three rules follow.

**Synchronize before reading the clock.** Otherwise you time the enqueue, and the cost of the work shows up later, attributed to whichever innocent line next forces a wait.

The effect is easy to reproduce with a toy model of a host clock and a device queue.

```python
class ToyGPU:
    """A host clock plus a device that runs queued work one item after another."""

    LAUNCH_COST = 0.00001          # seconds of host time to enqueue a kernel (illustrative)

    def __init__(self):
        self.host_now = 0.0
        self.device_free_at = 0.0

    def launch(self, duration):
        """Enqueue a kernel. Returns immediately, like a real kernel launch."""
        self.host_now += self.LAUNCH_COST
        self.device_free_at = max(self.device_free_at, self.host_now) + duration

    def synchronize(self):
        """Block the host until the device has finished everything queued."""
        self.host_now = max(self.host_now, self.device_free_at)

    def item(self):
        """Reading a value back forces a synchronize."""
        self.synchronize()

def naive_timing():
    gpu = ToyGPU()
    t0 = gpu.host_now
    gpu.launch(0.100)              # a big matrix multiply: 100 ms of device time
    t1 = gpu.host_now
    gpu.item()                     # loss.item(): trivial work, but it must wait
    t2 = gpu.host_now
    return t1 - t0, t2 - t1

def correct_timing():
    gpu = ToyGPU()
    gpu.synchronize()
    t0 = gpu.host_now
    gpu.launch(0.100)
    gpu.synchronize()              # wait for the matmul before stopping its timer
    t1 = gpu.host_now
    gpu.item()
    t2 = gpu.host_now
    return t1 - t0, t2 - t1

matmul_naive, item_naive = naive_timing()
assert matmul_naive < 0.001 and item_naive > 0.099      # the wrong line gets the blame

matmul_ok, item_ok = correct_timing()
assert matmul_ok > 0.099 and item_ok < 0.001
```

In a naive profile the matrix multiply looks free and `.item()` looks catastrophically slow. People then "optimize" the logging line. In PyTorch, call `torch.cuda.synchronize()` around timed regions, or use a profiler that records device-side times.

**Warm up first.** The first iterations include one-time costs: library initialization, kernel selection and compilation, memory pools filling, caches warming. Discard them.

**Repeat, and summarize robustly.** Report the median of several runs and look at the spread. A single measurement cannot distinguish a 3% improvement from noise.

```python
import statistics
import time

def benchmark(fn, sync=lambda: None, warmup=3, repeats=10):
    """Median seconds per call. Pass sync=torch.cuda.synchronize when fn uses a GPU."""
    for _ in range(warmup):
        fn()
    sync()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        sync()                                 # make sure the work is finished
        samples.append(time.perf_counter() - start)
    return statistics.median(samples), samples

median_s, samples = benchmark(lambda: sum(range(1000)))
assert len(samples) == 10 and median_s > 0
```

## What "GPU utilization" does and does not mean

The utilization percentage shown by `nvidia-smi` is the fraction of the sampling period during which at least one kernel was executing. It is a measure of *occupancy in time*, not of how much of the chip's capability was used.

- **Low utilization is informative.** The GPU is idle part of the time, so the bottleneck is elsewhere: data loading, Python overhead, synchronous transfers, or waiting on other workers.
- **High utilization is not.** A memory-bound kernel running at 1% of peak FLOP/s and a compute-bound kernel at 90% both show 100%.

So use utilization to detect starvation, and use throughput against a bound to judge efficiency.

## Where the time can go

| Regime | What is happening | Typical cause |
|---|---|---|
| Input-bound | GPU waits for data | slow decoding or augmentation, too few loader workers, slow storage |
| Overhead-bound | GPU waits for the host to issue work | many tiny operations, Python loops, frequent synchronization |
| Memory-bound | arithmetic units wait for bytes | elementwise chains, normalization, naive attention, small batch |
| Compute-bound | arithmetic units saturated | large matrix multiplies and convolutions |
| Communication-bound | GPUs wait for each other | gradient synchronization, slow interconnect, one slow worker |

Each regime has a cheap, decisive test.

### Test for an input bottleneck

Replace the data pipeline with one batch that is already on the GPU and reuse it every step. If throughput jumps, the pipeline is the limit. The complementary test is to iterate the loader alone, with no model, and see how many batches per second it can deliver.

```python
def diagnose_input(step_time_real_data, step_time_cached_batch, tolerance=0.10):
    """Compare step time with the real loader against reusing one on-device batch."""
    waiting = step_time_real_data - step_time_cached_batch
    if waiting / step_time_real_data > tolerance:
        return f"input-bound: {waiting / step_time_real_data:.0%} of each step waits for data"
    return "input pipeline keeps up"

assert diagnose_input(0.50, 0.20).startswith("input-bound: 60%")
assert diagnose_input(0.21, 0.20) == "input pipeline keeps up"
```

### Test for overhead

Double the batch size and time a step again. Work per step doubles. If time per step barely changes, the step was dominated by fixed per-operation costs, not by the work itself: the model is overhead-bound. If time roughly doubles, the GPU was already the limit.

```python
def diagnose_overhead(time_at_b, time_at_2b):
    ratio = time_at_2b / time_at_b
    if ratio < 1.3:
        return "overhead-bound"        # twice the work, nearly the same time
    if ratio > 1.7:
        return "gpu-bound"             # time follows the work
    return "mixed"

assert diagnose_overhead(10.0, 10.5) == "overhead-bound"
assert diagnose_overhead(10.0, 19.5) == "gpu-bound"
```

Fixes for overhead are structural: larger batches, vectorizing loops into tensor operations, compiling the model so that many small operations become few large ones, and removing synchronizing calls such as `.item()` from the hot path.

Whether compiling the model will help is covered in [ML compilers and runtimes](./compilers-and-runtimes#when-compilation-helps-and-how-to-tell).

### Test for compute versus memory

Once the GPU is known to be the limit, compare achieved FLOP/s with the roofline bound for the dominant kernels. Far below the arithmetic peak with a low arithmetic intensity means memory-bound, and the levers are fusion, tiling, narrower data types and larger batches. Near the peak means compute-bound, and the levers are tensor-core data types, a cheaper algorithm or more hardware.

## Model FLOPs utilization

A single summary number for a training job is **model FLOPs utilization** (MFU): the FLOPs the model's math requires per second at the observed throughput, divided by the hardware's peak FLOP/s.

$$
\text{MFU} = \frac{\text{FLOPs per token} \times \text{tokens per second}}{\text{peak FLOP/s}}.
$$

For a dense transformer, a standard estimate is about $6N$ FLOPs per token for a training step, where $N$ is the number of non-embedding parameters: roughly $2N$ for the forward pass (each weight takes part in one multiply and one add) and twice that for the backward pass. Attention's own cost is ignored in this estimate, which is reasonable when the context length is small compared with the model width.

MFU counts only the model's required math. Recomputation (for example from activation checkpointing), padding and framework overhead all lower it, which is the point: it measures how much of the hardware is producing useful training signal.

```python
def training_flops_per_token(n_params):
    return 6 * n_params

def mfu(n_params, tokens_per_s, peak_flops_per_s):
    return training_flops_per_token(n_params) * tokens_per_s / peak_flops_per_s

# Illustrative: a 1-billion-parameter model at 20,000 tokens/s on one GPU with
# a 312 TFLOPS peak (the A100 FP16 tensor-core figure from the datasheet).
u = mfu(1e9, 20_000, 312e12)
assert 0.38 < u < 0.39

# The same throughput spread over 8 such GPUs would be a poor result:
assert mfu(1e9, 20_000, 8 * 312e12) < 0.05
```

MFU is useful for comparing configurations and for spotting scaling losses when moving to more GPUs. It will never be 100%, because real training includes memory-bound operations that cannot reach the arithmetic peak.

## Using a profiler

A profiler automates the breakdown. PyTorch's built-in profiler records both host-side operator time and device-side kernel time, which sidesteps the synchronization trap.

```python-norun
# Not run here: requires PyTorch and a GPU.
import torch
from torch.profiler import profile, record_function, ProfilerActivity

for _ in range(10):                      # warm up outside the profiled region
    train_step(model, next(batches))

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
             record_shapes=True, profile_memory=True) as prof:
    for _ in range(10):
        with record_function("data"):
            x, y = next(batches)
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
        with record_function("forward"):
            loss = loss_fn(model(x), y)
        with record_function("backward"):
            loss.backward()
        with record_function("optimizer"):
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

# Column names differ slightly between PyTorch versions.
print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=15))
prof.export_chrome_trace("trace.json")   # open in a trace viewer such as Perfetto
```

How to read the output:

- **The table** aggregates by operator. Sort by device time to find the heaviest kernels and by host time to find Python or framework overhead. Compare "self" time (the operator itself) with "total" time (including its children).
- **The trace** is a timeline with a host track and a device track. Gaps on the device track are the GPU idle. Look at what the host was doing during each gap: loading data, running Python, or blocked in a synchronization.
- **Labels** from `record_function` let you see your own phases instead of hundreds of low-level operators.

Other tools answer other questions. `nvidia-smi` (or `nvidia-smi dmon` for a rolling view) shows utilization, memory and power per device and is the quickest check for starvation. NVIDIA Nsight Systems gives a system-wide timeline across CPU threads, CUDA calls and kernels. A sampling Python profiler such as `py-spy` shows where host time goes when the workload is overhead-bound.

Profilers add overhead of their own, sometimes a lot. Use them to find *where* time goes, then confirm the size of any improvement with plain end-to-end timing and the profiler off.

## Memory profiling

Running out of memory is the other common performance wall. Three numbers matter in PyTorch:

- `torch.cuda.memory_allocated()`: bytes in live tensors.
- `torch.cuda.memory_reserved()`: bytes the caching allocator holds from the driver, including freed blocks kept for reuse.
- `torch.cuda.max_memory_allocated()`: the peak since the last reset. This is the number that decides whether a configuration fits.

Peak memory during training is usually dominated by activations saved for the backward pass, which scale with batch size, sequence length and depth, plus parameters, gradients and optimizer state, which do not. Measuring the peak at two batch sizes separates the fixed part from the per-sample part.

```python
def split_memory(peak_at_b1, b1, peak_at_b2, b2):
    """Fit peak = fixed + per_sample * batch from two measurements (bytes)."""
    per_sample = (peak_at_b2 - peak_at_b1) / (b2 - b1)
    fixed = peak_at_b1 - per_sample * b1
    return fixed, per_sample

def max_batch(capacity, fixed, per_sample, headroom=0.9):
    return int((capacity * headroom - fixed) // per_sample)

GB = 1024**3
fixed, per_sample = split_memory(14 * GB, 8, 22 * GB, 16)     # illustrative measurements
assert fixed == 6 * GB and per_sample == 1 * GB
assert max_batch(80 * GB, fixed, per_sample) == 66
```

## Latency is a distribution

For serving, a mean hides what users experience. Report percentiles: p50 is the typical request, p99 is what one request in a hundred sees. Tail latency is driven by queueing, batch formation, long inputs and occasional stalls, and it is often several times the median.

```python
def percentile(samples, q):
    """Nearest-rank percentile, q in (0, 100]."""
    ordered = sorted(samples)
    rank = max(1, -(-len(ordered) * q // 100))       # ceiling without floats
    return ordered[int(rank) - 1]

latencies_ms = [20] * 98 + [400, 900]                # two slow requests out of 100
assert statistics.mean(latencies_ms) == 32.6
assert percentile(latencies_ms, 50) == 20
assert percentile(latencies_ms, 99) == 400           # the mean describes no actual request
```

## A worked diagnosis

A training job reports 60% GPU utilization and lower throughput than expected.

1. Utilization below 100% says the GPU is sometimes idle, so this is not primarily a kernel problem.
2. Reusing one cached batch raises throughput by 15%. The input pipeline accounts for part of the idle time but not most of it.
3. Doubling the batch size increases step time by only 20%. The job is largely overhead-bound.
4. The trace shows a `.item()` call for logging on every step and a Python loop over layers issuing many small operations.
5. Logging every 50 steps and compiling the model removes most of the gaps. Utilization rises to nearly 100%.
6. Only now is it worth asking whether the remaining kernels are memory-bound or compute-bound, and considering mixed precision or a fused kernel.

The order matters. Kernel-level work in step 6 would have been wasted if done first, because the GPU was not the limit.

## Common traps

- **Timing without synchronizing.** The cost of asynchronous work is charged to the next blocking call.
- **Including warm-up.** First iterations are not representative.
- **Trusting utilization as efficiency.** It only tells you the GPU was not idle.
- **Optimizing by intuition.** The slow part is frequently logging, data loading or a stray host transfer, not the model.
- **Changing several things at once.** You cannot attribute the result.
- **Measuring with the profiler attached.** Its overhead distorts absolute numbers, especially for overhead-bound code.
- **Profiling a different configuration from production.** Batch size, sequence length, data type and compilation settings all move the bottleneck.
- **Reporting only the mean.** For latency, the tail is the experience.

## Explain it simply

When a restaurant is slow, guessing does not help. You watch one order go through and note where it waits. Maybe the chef is flat out (the GPU is doing as much math as it can). Maybe the chef is standing idle because ingredients arrive slowly (data loading), or because the waiter hands over orders one tiny item at a time (overhead), or because the pantry door is narrow (memory bandwidth). Each cause needs a different fix, and fixing the wrong one changes nothing. One warning about measuring: the waiter drops off an order and walks away without waiting for it to be cooked, so a stopwatch on the waiter tells you nothing about cooking time. You have to wait until the plate actually comes out before stopping the clock.

## Practice questions

1. State Amdahl's law. If data loading is 30% of step time, what is the best possible speedup from optimizing only the model's kernels?
2. Why does timing a GPU operation with a host timer and no synchronization give a wrong answer, and where does the missing time appear?
3. Give two reasons to discard the first iterations of a benchmark.
4. What does the utilization number from `nvidia-smi` measure? What can you conclude from 40%? From 100%?
5. Describe an experiment that tells you whether the input pipeline is the bottleneck.
6. You double the batch size and step time goes from 100 ms to 108 ms. What regime is this and what kinds of fixes apply?
7. Define MFU. A 2-billion-parameter transformer trains at 50,000 tokens/s on 4 GPUs with a 312 TFLOPS peak each. Estimate its MFU.
8. In a profiler trace, the device track shows regular gaps. How do you find out what causes them?
9. Peak memory is 10 GB at batch 4 and 16 GB at batch 8. Estimate the fixed and per-sample memory and the largest batch that fits in 40 GB with 10% headroom.
10. Why are percentiles preferred to the mean for serving latency?

::: details Answers
1. Speedup $= 1/((1-p) + p/s)$ when a fraction $p$ of the time becomes $s$ times faster. Kernels are at most 70% of the time, so the ceiling is $1/0.3 \approx 3.3$, and realistic kernel speedups give much less.
2. The call only enqueues the kernel and returns. The work happens later, and the host waits for it at the next call that needs a result (such as `.item()` or a copy to the CPU), so the time is attributed to that call.
3. They include one-time costs such as library initialization, kernel selection or compilation, and allocator pools filling. They also run with cold caches. None of that reflects steady-state speed.
4. The fraction of the sampling interval in which at least one kernel was running. 40% means the GPU is idle most of the time, so the bottleneck is outside the GPU. 100% means only that it was never idle. It does not show whether the kernels are efficient.
5. Train with a single batch that is already on the device, reused every step, and compare throughput with the real loader. A large increase means the pipeline is the limit. Alternatively, iterate the loader alone and measure batches per second.
6. Overhead-bound: twice the work costs only 8% more time. Use larger batches, vectorize or compile to get fewer and larger operations, and remove per-step synchronization.
7. MFU is required model FLOPs per second divided by peak hardware FLOP/s. $6 \times 2 \times 10^9 \times 5 \times 10^4 = 6 \times 10^{14}$ FLOP/s against $4 \times 312 \times 10^{12} = 1.248 \times 10^{15}$, about 48%.
8. Look at the host track during each gap. It will show data loading, Python execution between operators, or a blocking synchronization or transfer. Labels from `record_function` make the phase obvious.
9. Per sample: $(16 - 10)/(8 - 4) = 1.5$ GB. Fixed: $10 - 1.5 \times 4 = 4$ GB. Usable: 36 GB, so $(36 - 4)/1.5 = 21.3$, batch 21.
10. Latency distributions are skewed. A few slow requests pull the mean to a value that describes no real request, while percentiles state directly what typical and worst-case users experience.
:::

## Further reading

- [PyTorch documentation: `torch.profiler`](https://pytorch.org/docs/stable/profiler.html) and the [profiler recipe](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html). API reference and a worked introduction.
- [PyTorch Performance Tuning Guide](https://pytorch.org/tutorials/recipes/recipes/tuning_guide.html). Data loading, pinned memory, avoiding unnecessary synchronization, mixed precision.
- [PyTorch documentation: CUDA semantics](https://pytorch.org/docs/stable/notes/cuda.html). Asynchronous execution and memory management, the basis for correct timing.
- Horace He, [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html). The compute, memory and overhead regimes and the batch-size test for overhead.
- Aakanksha Chowdhery and coauthors, [PaLM: Scaling Language Modeling with Pathways](https://arxiv.org/abs/2204.02311). Defines model FLOPs utilization (see the appendix on training efficiency).
- Jared Kaplan and coauthors, [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361). Source of the per-token FLOP estimate for transformers.
- [NVIDIA System Management Interface (`nvidia-smi`) documentation](https://docs.nvidia.com/deploy/nvidia-smi/index.html). Definitions of the reported utilization and memory fields.
- [NVIDIA Nsight Systems](https://developer.nvidia.com/nsight-systems). System-wide timeline profiler for CPU and GPU activity.
