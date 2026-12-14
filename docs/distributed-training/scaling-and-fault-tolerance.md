---
title: "Scaling efficiency and fault tolerance"
description: "Strong and weak scaling, where efficiency is lost, stragglers, failure rates at scale, the optimal checkpoint interval, and how large training jobs fail."
reviewed: "2026-12-12"
---

# Scaling efficiency and fault tolerance

**Scaling efficiency** measures how much faster training gets as GPUs are added; communication and stragglers keep it below perfect. **Fault tolerance** is how a long training job survives hardware failures, mainly by checkpointing at the right interval and restarting quickly.

## Where this fits

The earlier chapters in this group explain how to spread training over many GPUs: the strategies ([Parallelism strategies](./parallelism-strategies)), their mechanics ([Data parallelism, FSDP and ZeRO](./data-parallel-and-fsdp), [Tensor and pipeline parallelism](./tensor-and-pipeline-parallelism)) and the communication underneath ([Collectives and NCCL](./collectives-and-nccl)). This chapter asks the two questions that decide whether a large job is worth running. How much of the added hardware turns into faster training? And what happens when, among a thousand machines running for weeks, something breaks?

It builds on the measurement habits of [Profiling ML workloads](../gpu-performance/profiling) and on the training diagnostics in [Training in practice and debugging](../deep-learning/training-and-debugging). The reliability ideas are the same ones that appear for services in [System design fundamentals](../system-design/fundamentals), applied to one long-running, tightly coupled job.

## Measuring scaling

Let $T(p)$ be the time to finish a fixed piece of work on $p$ GPUs.

$$
\text{speedup } S(p) = \frac{T(1)}{T(p)}, \qquad \text{efficiency } E(p) = \frac{S(p)}{p}.
$$

Perfect scaling is $S(p) = p$ and $E = 1$. Efficiency is the fraction of the hardware you are paying for that is doing useful work.

There are two different experiments, and they answer different questions.

- **Strong scaling**: keep the total problem fixed and add GPUs. In training terms, keep the *global* batch size fixed, so each GPU gets a smaller share. This asks: how much faster can I do exactly this?
- **Weak scaling**: grow the problem with the GPUs. Keep the *per-GPU* batch fixed, so the global batch grows. This asks: how much more can I do in the same time?

Strong scaling is governed by Amdahl's law. If a fraction $s$ of the single-GPU step cannot be parallelized, then

$$
S_{\text{strong}}(p) = \frac{1}{s + (1-s)/p} \le \frac{1}{s}.
$$

Weak scaling is governed by Gustafson's law. If a fraction $s$ of the time on the *parallel* machine is serial, the work done relative to one GPU in the same time is

$$
S_{\text{weak}}(p) = s + (1 - s)\,p ,
$$

which keeps growing with $p$. Weak scaling looks much better because the parallel part of the workload grows while the serial part does not.

```python
def strong_speedup(p, serial_fraction):
    return 1.0 / (serial_fraction + (1.0 - serial_fraction) / p)

def weak_speedup(p, serial_fraction):
    return serial_fraction + (1.0 - serial_fraction) * p

s = 0.05
assert round(strong_speedup(64, s), 1) == 15.4          # 64 GPUs, 15x faster: 24% efficiency
assert strong_speedup(10**9, s) < 1 / s                 # can never exceed 20x
assert abs(weak_speedup(64, s) - 60.85) < 1e-9          # 61x the work in the same time: 95%
```

Most large-model training is run in the weak-scaling style: more GPUs, larger global batch. That makes throughput numbers look good, and it hides a second question.

### Throughput is not progress

Samples per second measures how fast data is consumed, not how fast the model improves. A larger batch gives a less noisy gradient, which allows a larger learning rate and so fewer steps. Up to a point, doubling the batch halves the steps needed, and scaling is perfect in the sense that matters. Beyond a problem-dependent batch size, the gradient is already accurate enough that extra samples per step stop reducing the number of steps. From there on, added GPUs raise throughput without shortening training.

A simple illustrative model: steps needed fall in proportion to batch size until a critical batch size, then stay flat.

```python
def steps_to_target(batch, base_batch=256, base_steps=100_000, critical_batch=8192):
    """Illustrative: perfect scaling up to a critical batch size, none beyond it."""
    return base_steps * base_batch / min(batch, critical_batch)

def time_to_target(n_gpus, per_gpu_batch=256, step_seconds=1.0):
    return steps_to_target(n_gpus * per_gpu_batch) * step_seconds

assert time_to_target(32) == time_to_target(1) / 32      # 32 GPUs: 32x faster to the same loss
assert time_to_target(128) == time_to_target(32)         # 4x more GPUs, no further gain
```

The real curve bends gradually and depends on the model, the data and the optimizer. The lesson stands: judge a scaling change by **time to reach a target loss**, and treat throughput as a necessary but not sufficient condition.

## Where efficiency goes

A training step on $p$ GPUs takes

$$
T_{\text{step}} = T_{\text{compute}} + T_{\text{comm, not overlapped}} + T_{\text{idle}} ,
$$

where idle time covers pipeline bubbles, waiting for the slowest worker, and waiting for input. Each term has its own remedies.

| Loss | Grows with | Remedies |
|---|---|---|
| Communication | model size, slow links, tensor-parallel degree | overlap with compute, narrower data types, faster interconnect, better placement |
| Pipeline bubble | number of stages | more micro-batches, interleaved schedule |
| Stragglers | number of workers, variance per worker | remove variance at the source, monitor per-rank timing |
| Input starvation | throughput outgrowing the data pipeline | more loader workers, faster storage, preprocessing offline |
| Smaller per-GPU work | strong scaling shrinking each GPU's batch | keep per-GPU batch large enough to stay off the overhead-bound regime |

```python
def scaling_efficiency(t_compute, t_comm_exposed, t_idle):
    """Fraction of each step spent on useful computation."""
    return t_compute / (t_compute + t_comm_exposed + t_idle)

# Illustrative step: 2.0 s of compute, 0.3 s of communication that could not be overlapped,
# 0.2 s waiting on bubbles and slow ranks.
assert scaling_efficiency(2.0, 0.3, 0.2) == 0.8
```

Measure these terms directly. Record per-rank timings for compute, for time blocked in communication and for time waiting on data, and compare tokens per second per GPU with the single-GPU figure.

## Stragglers

Synchronous training has a hard property: **a step finishes when the slowest worker finishes.** Everyone else waits. The step time is the maximum over workers, not the average.

This makes rare slowness common at scale. Suppose each worker independently has a small probability $q$ of a slow step. The probability that at least one of $p$ workers is slow, and therefore that the whole step is slow, is

$$
1 - (1 - q)^p .
$$

```python
def prob_step_slowed(p, q):
    return 1.0 - (1.0 - q) ** p

q = 0.01                                             # each worker is slow 1% of the time
assert round(prob_step_slowed(1, q), 2) == 0.01
assert round(prob_step_slowed(64, q), 2) == 0.47     # nearly half of all steps
assert round(prob_step_slowed(512, q), 3) == 0.994   # essentially every step

def expected_step_time(p, q, normal=1.0, slow=2.0):
    ps = prob_step_slowed(p, q)
    return (1 - ps) * normal + ps * slow

assert round(expected_step_time(512, q), 2) == 1.99  # the job runs at the slow speed
```

An event that affects 1% of steps on one machine sets the pace of a 512-worker job. Averages are misleading at scale. What matters is the tail of the per-worker distribution.

A straggler can be persistent or transient:

- **Persistent**: a GPU that is thermally throttled, a degraded network link, a node sharing resources with another job, or failing hardware. Per-rank timing shows one rank consistently behind. The fix is to repair or exclude the node.
- **Transient**: variation in data loading, uneven sequence lengths across ranks, garbage collection or other host activity, periodic checkpoint writes. The fix is to remove the variance: bucket inputs by length, give data loading headroom, keep host-side work off the critical path.

Remember also that a ring all-reduce is as fast as its slowest link, so one bad cable can slow every rank's communication equally and will not show up as a single slow rank.

## Failures are normal at scale

On one machine a hardware failure is a rare event. In a large job it is routine, by arithmetic alone. If each node fails independently with mean time between failures $M_{\text{node}}$, a job using $n$ nodes that needs all of them sees failures $n$ times as often:

$$
M_{\text{job}} = \frac{M_{\text{node}}}{n},
\qquad
P(\text{no failure in time } t) = e^{-t / M_{\text{job}}} .
$$

```python
import math

def job_mtbf_hours(node_mtbf_hours, n_nodes):
    return node_mtbf_hours / n_nodes

def survival_probability(run_hours, node_mtbf_hours, n_nodes):
    return math.exp(-run_hours / job_mtbf_hours(node_mtbf_hours, n_nodes))

# Illustrative: suppose a node fails on average once every 3 years.
node_mtbf = 3 * 365 * 24
assert round(job_mtbf_hours(node_mtbf, 1000), 1) == 26.3            # a failure about once a day
assert survival_probability(14 * 24, node_mtbf, 1000) < 1e-5       # a 2-week run never survives intact
assert survival_probability(14 * 24, node_mtbf, 1) > 0.98          # the same run on one node usually does
```

The node reliability figure is invented, but the conclusion is robust to it: with enough nodes, a multi-week run will be interrupted many times. Because synchronous training needs every rank, one failed process stops the whole job. A large training run must therefore be designed as something that is repeatedly killed and resumed.

## Checkpointing

A **checkpoint** is a saved snapshot from which training can resume. Losing a job then costs only the work since the last snapshot.

### What must be saved

Resuming correctly needs more than the weights:

- model parameters;
- optimizer state (for Adam, both moment estimates, which are twice the size of the weights);
- learning-rate schedule position and the step counter;
- the gradient scaler state under mixed precision ([Mixed precision and numerics](../gpu-performance/mixed-precision));
- random number generator states and the position in the data stream, so that data is neither repeated nor skipped.

Forgetting the optimizer state is the classic mistake. Training resumes, but with Adam's statistics reset, and the loss jumps.

The single-process version, with a runnable resume test, is in [NumPy and PyTorch fundamentals](../deep-learning/numpy-and-pytorch#checkpointing).

### How often

Checkpointing has a cost. Writing one takes time $C$ during which the job makes no progress (or less). Checkpoint too often and the job spends its life writing. Too rarely and each failure destroys a lot of work. Let $\tau$ be the interval between checkpoints and $M$ the job's mean time between failures, with $C \ll \tau \ll M$.

- **Writing overhead.** One write of length $C$ per interval: a fraction $C/\tau$ of the time.
- **Rework overhead.** Failures arrive at rate $1/M$. A failure lands, on average, halfway through an interval, losing $\tau/2$ of work: a fraction $\tau/(2M)$ of the time.

The total wasted fraction is

$$
W(\tau) = \frac{C}{\tau} + \frac{\tau}{2M}.
$$

Setting the derivative to zero, $-C/\tau^2 + 1/(2M) = 0$, gives

$$
\tau^{*} = \sqrt{2\,C\,M}, \qquad W(\tau^{*}) = \sqrt{\frac{2C}{M}} .
$$

This is known as the Young-Daly formula. The interval grows with the square root of both quantities. A cheaper checkpoint should be taken more often, and a more reliable system needs fewer.

```python
def waste_fraction(tau, C, M):
    return C / tau + tau / (2 * M)

def optimal_interval(C, M):
    return math.sqrt(2 * C * M)

C = 3.0                      # minutes to write a checkpoint (illustrative)
M = 26.3 * 60                # job MTBF in minutes, from the example above

tau_star = optimal_interval(C, M)
assert 97 < tau_star < 98                                    # checkpoint about every 1.6 hours

# Check numerically that no other whole-minute interval does better.
best = min(range(1, 2000), key=lambda t: waste_fraction(t, C, M))
assert abs(best - tau_star) < 1
assert round(waste_fraction(tau_star, C, M), 3) == 0.062     # about 6% of time lost at best

# Checkpointing far too often or far too rarely is clearly worse.
assert waste_fraction(10, C, M) > 0.3
assert waste_fraction(24 * 60, C, M) > 0.45
```

The formula ignores restart time (rescheduling, reloading, warming up), which adds roughly $R/M$ regardless of $\tau$. In this example a 15-minute restart adds about another 1%.

### Doing it well

- **Make writes cheap.** Each rank can write its own shard in parallel. Writing can happen in a background thread from a snapshot of the state, so training continues.
- **Make writes atomic.** Write to a temporary name and rename when complete. A crash during a write must never leave the only checkpoint corrupted. Keep the previous few.
- **Test the restore path.** A checkpoint that has never been loaded is a hope, not a backup. Resume from one early in every project and confirm the loss curve continues smoothly.
- **Checkpoint on signals.** Preemptible machines usually give a short warning. Catch it and save.
- **Automate the restart.** With a failure a day, a human in the loop is the bottleneck. The launcher should detect the failure, replace the node and resume.

## Failure modes at scale

Hard crashes are the easy case: something stops, and the job restarts. The dangerous failures are the ones that do not announce themselves.

### Crashes

GPU hardware faults and memory errors, node reboots, network links dropping, storage outages, preemption by a scheduler, and out-of-memory errors. The last deserves a note: one rank can run out of memory while others are fine if its batch happens to contain unusually long sequences. Capping or bucketing sequence lengths makes memory use uniform.

### Hangs

A job that stops making progress without exiting. The usual cause is the collective-ordering rule from [Collectives and NCCL](./collectives-and-nccl): one rank died, stalled or took a different code path, and the others wait forever in a collective. GPUs show idle, no error is printed, and the allocation keeps billing. Defences are a watchdog that kills the job when no step completes within a time limit, heartbeats from every rank, and avoiding data-dependent control flow around collectives.

### Poisoned updates

In synchronous training every rank's gradient is summed into everyone's update. A single non-finite value on one rank therefore reaches every replica in one step.

```python
import numpy as np

def all_reduce_mean(grads):
    mean = np.mean(grads, axis=0)
    return [mean.copy() for _ in grads]

healthy = [np.array([0.1, -0.2, 0.3]) for _ in range(7)]
bad = np.array([0.1, np.nan, 0.3])                    # one rank hit a bad batch
synced = all_reduce_mean(healthy + [bad])
assert all(np.isnan(g[1]) for g in synced)            # all 8 replicas now hold a NaN

def safe_to_step(grads):
    return bool(np.all(np.isfinite(grads[0])))        # after the all-reduce, any rank can check

assert not safe_to_step(synced)                       # skip this step instead of corrupting the weights
```

The same holds for a merely huge gradient. Checking that the synchronized gradient is finite before stepping, skipping the step otherwise, and clipping the gradient norm together contain most of these events. Because the check happens after the all-reduce, every rank reaches the same decision and the replicas stay consistent.

### Silent data corruption

Occasionally hardware computes a wrong answer without raising any error: a defective processor, or a bit flipped in memory or in transit. At the scale of thousands of devices over weeks this happens. The result may be a NaN (the lucky case), a sudden loss spike, or a small persistent error that degrades the model without any visible event. Defences include monitoring gradient and weight norms per rank for outliers, checksums on checkpoints and on data, periodically comparing ranks that should hold identical values, and removing hardware that repeatedly produces anomalies.

### Diverged replicas and data bugs

Replicas are supposed to stay identical. They drift if ranks start from different initializations, apply updates in different orders, or use nondeterministic operations in places where exact agreement matters. Data bugs are a quieter variant. If every rank is given the same random seed for sampling, all ranks may draw the *same* examples, so the job processes one shard $p$ times while reporting $p$ times the throughput. Check that shards are disjoint and that the effective epoch covers the dataset.

### Performance failures

Nothing is wrong and everything is slow: a straggler, a throttled GPU, a link that renegotiated to a lower speed, a transport that fell back to a slow path, a storage system saturated by another tenant. These show up only if step time and per-rank timings are tracked and alerted on, like any other failure.

## Working habits for large jobs

- **Scale up gradually.** Run on 1 GPU, then 2, then one node, then several. Most distributed bugs reproduce at 2 ranks, where they are cheap to debug.
- **Know your single-GPU baseline.** Efficiency is only measurable against it.
- **Log per rank, summarize on one.** Keep per-rank timing and health data, and print human-facing metrics from a single rank.
- **Alert on the absence of progress**, not only on errors.
- **Keep runs reproducible.** Fixed seeds, recorded configuration and code version, and deterministic data order make a loss spike possible to investigate.
- **Treat restart as the normal path.** Exercise it deliberately.

## Common traps

- **Reporting throughput as speedup.** More samples per second with a larger batch may not reach the target loss any sooner.
- **Comparing strong and weak scaling numbers** as if they measured the same thing.
- **Reasoning from averages.** Synchronous step time is a maximum over workers. Look at tails.
- **Saving only the weights.** Without optimizer, schedule, scaler and data position, a resume is not a continuation.
- **Never testing restore** until the day it is needed.
- **Checkpointing by habit instead of by arithmetic.** The right interval depends on write cost and failure rate.
- **Assuming a NaN is local.** After one all-reduce it is everywhere.
- **No timeout.** A hung job can burn a large allocation for hours while doing nothing.

## Explain it simply

Adding people to a project does not make it finish proportionally faster. Some of the day goes to meetings, some to waiting for whoever is running late, and beyond a point extra hands have nothing useful to do. Training on many GPUs is the same: you have to measure how much of the extra hardware actually speeds things up, and remember that the whole group moves at the pace of its slowest member. Then there is breakage. One light bulb rarely burns out, but in a stadium with a thousand bulbs, one is always burning out. With a thousand machines, something fails every day or so, and since everyone depends on everyone else, the whole job stops. So you save your work at regular intervals, like saving a document. Saving constantly wastes time, and saving rarely means losing a lot when the crash comes, and there is a simple formula for the best compromise. The worst problems are the quiet ones: a machine that gives slightly wrong answers, or a group that silently stops working while still looking busy. Those you only catch by watching for them on purpose.

## Practice questions

1. Define speedup and efficiency. A job takes 100 hours on 1 GPU and 2 hours on 64 GPUs. What are they?
2. Distinguish strong and weak scaling in terms of batch size. Which law describes each?
3. With a 10% serial fraction, what is the maximum strong-scaling speedup? What is the weak-scaling speedup at $p = 100$?
4. Why can throughput keep rising with more GPUs while time to a target loss stops improving?
5. Name four places where scaling efficiency is lost and one remedy for each.
6. Each worker has a 0.5% chance of a slow step. For 200 workers, what fraction of steps are slowed? Why does this matter more for synchronous training?
7. A node has an MTBF of 2 years. What is the MTBF of a job using 500 such nodes, in hours?
8. Derive the optimal checkpoint interval. For a 5-minute checkpoint and a job MTBF of 40 hours, what is it, and what fraction of time is wasted?
9. List what a checkpoint must contain to resume training faithfully.
10. Explain how a NaN on one rank spreads, and how to contain it without the replicas diverging.

::: details Answers
1. Speedup is $T(1)/T(p)$ and efficiency is speedup divided by $p$. Here $S = 50$ and $E = 50/64 \approx 78\%$.
2. Strong scaling fixes the global batch (the problem) and adds GPUs, described by Amdahl's law. Weak scaling fixes the per-GPU batch so the global batch grows, described by Gustafson's law.
3. Strong: at most $1/0.1 = 10$. Weak: $0.1 + 0.9 \times 100 = 90.1$.
4. Throughput counts samples processed. Past a critical batch size, larger batches no longer reduce the number of optimizer steps needed, so extra samples per step are largely wasted.
5. Communication (overlap with compute, faster links, smaller data types). Pipeline bubbles (more micro-batches). Stragglers (remove variance, fix or exclude slow nodes). Input starvation (more loader capacity, faster storage). Also acceptable: too-small per-GPU batches under strong scaling (keep per-GPU work large).
6. $1 - 0.995^{200} \approx 63\%$. In synchronous training each step waits for the slowest worker, so a rare per-worker event becomes the common case for the whole job.
7. $2 \times 365 \times 24 / 500 = 35$ hours.
8. Waste is $C/\tau + \tau/(2M)$: writing costs $C$ per interval, and each failure (rate $1/M$) loses $\tau/2$ on average. Minimizing gives $\tau^{*} = \sqrt{2CM}$. With $C = 5$ min and $M = 2400$ min, $\tau^{*} = \sqrt{24000} \approx 155$ minutes, and the waste is $\sqrt{2C/M} = \sqrt{10/2400} \approx 6.5\%$.
9. Model parameters, optimizer state, learning-rate schedule position and step count, gradient scaler state if used, random number generator states, and the position in the data stream.
10. Gradients are summed across ranks by the all-reduce, and any sum containing a NaN is NaN, so every replica receives it and would write it into its weights. Check that the synchronized gradient is finite before the optimizer step and skip the step if not. Since all ranks see the same synchronized gradient, they all make the same decision and stay identical. Gradient clipping handles large but finite values.
:::

## Further reading

- Deepak Narayanan and coauthors, [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473). Measured scaling of combined parallelism strategies and an analysis of where efficiency is lost.
- Christopher J. Shallue and coauthors, [Measuring the Effects of Data Parallelism on Neural Network Training](https://arxiv.org/abs/1811.03600). How steps to a target change with batch size, including the regime of diminishing returns.
- Priya Goyal and coauthors, [Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour](https://arxiv.org/abs/1706.02677). Learning-rate scaling and warmup for large batches.
- Jeffrey Dean and Luiz André Barroso, [The Tail at Scale](https://research.google/pubs/the-tail-at-scale/). Why rare slow events dominate in large systems. Written about services, and the reasoning carries over to stragglers.
- Harish Dattatraya Dixit and coauthors, [Silent Data Corruptions at Scale](https://arxiv.org/abs/2102.11245). Evidence and case studies of hardware silently computing wrong results in large fleets.
- [PyTorch tutorial: Saving and Loading Models](https://pytorch.org/tutorials/beginner/saving_loading_models.html). What to include in a general checkpoint for resuming training.
- [PyTorch documentation: torchrun (elastic launch)](https://pytorch.org/docs/stable/elastic/run.html). A launcher that restarts worker groups after failures.
- [NVIDIA NCCL documentation](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html). Debugging options useful for diagnosing hangs and slow transports.
