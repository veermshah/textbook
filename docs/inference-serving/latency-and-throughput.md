---
title: "Latency and throughput models"
description: "TTFT, TPOT and tokens per second per GPU as simple models, with SLOs, goodput, queueing, parallelism across devices, capacity planning and cost per token."
reviewed: "2026-12-12"
---

# Latency and throughput models

LLM serving performance is described by a few numbers: **time to first token (TTFT)**, **time per output token (TPOT)** and **throughput** in tokens per second. This chapter turns them into simple models for setting latency targets, planning capacity and estimating cost per token.

## Where this fits

The earlier chapters of this part each explained one mechanism: the two phases of generation and their bottlenecks ([Prefill, decode and the KV cache](./prefill-and-decode)), how requests share a step ([Continuous batching and scheduling](./batching-and-scheduling)), how memory is managed ([Paged attention and vLLM](./paged-attention-and-vllm)), and two ways to cut the cost of decode ([Quantization methods](./quantization), [Speculative decoding in practice](./speculative-decoding)).

This chapter is where they become numbers you can plan with. It defines the metrics precisely, builds a small model that predicts them, explains the trade between latency and throughput, shows what changes when one device is not enough (tensor, pipeline and expert parallelism), and ends with capacity planning and cost per token. The general vocabulary of latency percentiles, availability and load comes from [System design fundamentals](../system-design/fundamentals).

## The metrics

### Per-request latency

A streaming request has a timeline, and each part of it has a name.

| Metric | Definition | Mostly determined by |
|---|---|---|
| **TTFT**, time to first token | From request arrival to the first streamed token | Queue wait and prefill, so prompt length and load |
| **TPOT**, time per output token | Average gap between tokens after the first: $(t_{\text{end}} - t_{\text{first}}) / (n_{\text{out}} - 1)$ | Decode step time, so batch size and context length |
| **ITL**, inter-token latency | The individual gaps between consecutive tokens | Same as TPOT, plus stalls from other requests' prefills |
| **E2E**, end-to-end latency | From arrival to the last token | All of the above and the output length |

They are linked by

$$
\text{E2E} = \text{TTFT} + (n_{\text{out}} - 1) \times \text{TPOT}
$$

Which one matters depends on the product. A chat interface cares about TTFT (does it feel responsive?) and about TPOT being faster than people read. A typical reading speed is a few words per second, so a TPOT of 50 ms (20 tokens per second) is already ahead of the reader. An agent that waits for the complete tool call cares only about E2E. An offline batch job cares about none of them, only about cost.

TPOT is an average and hides stutter. A stream that emits 30 tokens instantly and then freezes for two seconds has a fine TPOT and a bad experience. Track the tail of ITL as well.

### System throughput

- **Tokens per second per device.** Output tokens across all concurrent requests. This is the number that sets cost. Always say whether prompt tokens are counted, because they are much cheaper to process.
- **Requests per second.** Only meaningful alongside the token length distribution of those requests.
- **Goodput.** The rate of requests that **met their latency targets**. A server pushed past its limit can show record tokens per second while every request misses its TTFT target. Goodput is the throughput that counts.

### SLOs

A **service level objective** is a target on a percentile of a metric over a time window, for example "p95 TTFT under 1 second and p95 TPOT under 60 ms, measured over five minutes". Percentiles are used because averages hide the slow requests that users remember (see [percentiles, not averages](../system-design/fundamentals)). Different traffic classes get different SLOs: tight for interactive, loose or none for batch.

```python
import numpy as np


def request_metrics(arrival, token_times):
    """Latency metrics for one request from its event timestamps (seconds)."""
    gaps = np.diff(token_times)
    return {
        "ttft": token_times[0] - arrival,
        "tpot": gaps.mean() if len(gaps) else 0.0,
        "max_itl": gaps.max() if len(gaps) else 0.0,
        "e2e": token_times[-1] - arrival,
    }


def goodput(metrics, duration, ttft_slo, tpot_slo):
    """Requests per second that met both targets."""
    ok = sum(1 for m in metrics if m["ttft"] <= ttft_slo and m["tpot"] <= tpot_slo)
    return ok / duration


def test_request_metrics():
    # Arrives at t=10. First token at 10.4, then steady 50 ms gaps, with one 1-second stall.
    times = np.array([10.4, 10.45, 10.50, 11.50, 11.55, 11.60])
    m = request_metrics(10.0, times)
    assert np.isclose(m["ttft"], 0.4)
    assert np.isclose(m["tpot"], 0.24)          # the average hides...
    assert np.isclose(m["max_itl"], 1.0)        # ...a one-second freeze
    assert np.isclose(m["e2e"], m["ttft"] + (len(times) - 1) * m["tpot"])
    assert goodput([m], duration=1.0, ttft_slo=0.5, tpot_slo=0.06) == 0.0
```

[Error budgets](../software-engineering/observability#slis-slos-and-error-budgets) turn an SLO into alerts.

## A model of one replica

### Step time

From the roofline picture, a decode step with $B$ running sequences takes about

$$
t_{\text{step}}(B) = a + bB
$$

where $a$ is the fixed cost of a pass (reading the weights, plus framework overhead) and $b$ is the marginal cost per sequence (its arithmetic and its KV cache reads). In the bandwidth-bound regime $a$ dominates. This two-parameter form is the simplest model that reproduces measured curves, and both parameters can be fitted from two measurements at different batch sizes.

Every running sequence gets one token per step, so

$$
\text{TPOT}(B) = a + bB, \qquad \text{throughput}(B) = \frac{B}{a + bB}
$$

### The latency-throughput curve

Those two formulas contain the central trade-off of serving.

- TPOT rises linearly with $B$.
- Throughput rises with $B$ but with diminishing returns. It approaches a ceiling of $1/b$ tokens per second and never exceeds it.

**Worked numbers.** Take $a = 20$ ms and $b = 0.25$ ms (illustrative values).

| Batch $B$ | TPOT | Throughput (tokens/s) |
|---|---|---|
| 1 | 20.25 ms | 49 |
| 16 | 24 ms | 667 |
| 64 | 36 ms | 1,778 |
| 120 | 50 ms | 2,400 |
| 400 | 120 ms | 3,333 |
| ceiling | | 4,000 |

Going from 1 to 64 sequences multiplies throughput by 36 while TPOT less than doubles. Going from 120 to 400 adds 39% throughput and more than doubles TPOT. The sensible operating point is near the knee, and the TPOT target chooses it: the largest batch that meets a TPOT target $T$ is

$$
B_{\max} = \left\lfloor \frac{T - a}{b} \right\rfloor
$$

subject to KV memory holding that many sequences.

```python
A_STEP, B_STEP = 0.020, 0.00025        # seconds: fixed cost per step, marginal cost per sequence


def tpot(batch, a=A_STEP, b=B_STEP):
    return a + b * batch


def throughput(batch, a=A_STEP, b=B_STEP):
    return batch / tpot(batch, a, b)


def max_batch_for_tpot(target, a=A_STEP, b=B_STEP):
    return int((target - a) / b + 1e-9)


def test_latency_throughput_curve():
    assert round(throughput(1)) == 49
    assert round(throughput(64)) == 1778
    assert max_batch_for_tpot(0.050) == 120
    assert round(throughput(120)) == 2400
    assert throughput(10**6) < 1 / B_STEP                   # the ceiling
    # Diminishing returns: the last 280 sequences buy less than the first 64.
    assert throughput(400) - throughput(120) < throughput(64) - throughput(1)
```

### TTFT

For a request with an $n$-token prompt admitted without waiting, prefill is compute bound and roughly linear:

$$
\text{TTFT} \approx t_{\text{queue}} + c \cdot n_{\text{uncached}}
$$

where $c$ is the prefill time per prompt token and $n_{\text{uncached}}$ excludes any prefix served from the [prefix cache](./paged-attention-and-vllm). Prefill work also competes with decode steps for the same device, so prompt-heavy traffic lowers the decode throughput in the table above.

### Queueing: why latency explodes near capacity

The model so far ignores waiting. Requests arrive at random, and a replica has a finite service rate. Define **utilization** $\rho$ as the arrival rate divided by the maximum service rate. Queueing theory's most useful result is qualitative: average waiting time grows like

$$
\frac{\rho}{1 - \rho}
$$

times a typical service time. For the simplest queue (random arrivals, one server, exponential service times) this is exact. At 50% utilization the average wait equals one service time. At 90% it is nine. At 99% it is ninety-nine. The curve is nearly flat and then nearly vertical.

```python
def mm1_wait(utilization, service_time=1.0):
    """Mean time spent waiting in an M/M/1 queue, excluding service."""
    return service_time * utilization / (1 - utilization)


def test_wait_explodes():
    assert np.isclose(mm1_wait(0.5), 1.0)
    assert np.isclose(mm1_wait(0.9), 9.0)
    assert np.isclose(mm1_wait(0.99), 99.0)
    # Ten percent more load, from 0.8 to 0.9, more than doubles the wait.
    assert mm1_wait(0.9) / mm1_wait(0.8) > 2
```

Two results from this model are worth carrying around. First, adding the service itself to the wait gives the mean time a request spends in the system: for this queue (written M/M/1), with arrival rate $\lambda$ and service rate $\mu$, it is $1/(\mu - \lambda)$, which is one service time divided by $1 - \rho$ and has no finite value as utilization approaches 1. Second, pooling wins: several servers fed from one shared queue give shorter waits than the same servers each with a separate queue, because no request waits while any server sits idle. [Stochastic processes](../math/stochastic-processes) derives both.

An LLM replica is not this simple queue. It serves many requests at once and its service rate depends on the batch. But the lesson transfers intact: **TTFT is flat until the replica nears saturation and then rises without bound**, as the overloaded runs in [Continuous batching and scheduling](./batching-and-scheduling) showed. This is why capacity is planned at a utilization well below 100%, and why admission control exists.

## Beyond one device

One replica on one accelerator has a ceiling. There are four ways to use more hardware, and they solve different problems.

### Replicas

Run independent copies of the model behind a router. Each replica holds the full weights and serves its own requests.

- **Solves**: throughput. Capacity scales linearly with replicas, and a failed replica takes out only its share.
- **Does not solve**: a model too large for one device, or per-request latency.
- **Routing matters.** Round robin ignores the fact that replicas differ in queue depth and cached prefixes. Better signals are the number of waiting requests, KV memory in use, and prefix affinity: sending a conversation's next turn to the replica that still holds its cache. Affinity must be balanced against load so popular prefixes do not pile onto one replica.

This is the default. Reach for the other three only when a single device cannot hold the model or cannot meet the latency target.

### Tensor parallelism

Split **each layer** across $N$ devices. Every device holds a slice of every weight matrix and all devices work on the same token at the same time.

For the MLP block $y = f(xA)B$: give device $i$ a slice of the columns of $A$ and the matching rows of $B$. Each device computes its partial result independently, and the partial results are **summed**. For attention, give each device a subset of the heads, and sum after the output projection. The sum requires an all-reduce communication step, so each transformer block needs two: one after attention and one after the MLP. This scheme was laid out for training in Megatron-LM (Shoeybi et al., 2019) and carries over to inference unchanged.

```python
def mlp_block(x, a, b):
    return np.maximum(x @ a, 0.0) @ b            # y = relu(x A) B


def mlp_block_tensor_parallel(x, a, b, devices=2):
    """Each device holds some hidden units: matching columns of A and rows of B."""
    shards = np.array_split(np.arange(a.shape[1]), devices)
    partials = [np.maximum(x @ a[:, idx], 0.0) @ b[idx, :] for idx in shards]   # run in parallel
    return sum(partials)                         # the all-reduce


def test_tensor_parallel_is_exact():
    rng = np.random.default_rng(0)
    x, a, b = rng.normal(size=(3, 8)), rng.normal(size=(8, 32)), rng.normal(size=(32, 8))
    for n in (2, 4):
        assert np.allclose(mlp_block(x, a, b), mlp_block_tensor_parallel(x, a, b, devices=n))
```

- **Solves**: models that do not fit on one device, and per-token latency, because $N$ devices' memory bandwidth and arithmetic all work on each step.
- **Costs**: two synchronizations per layer per step. With dozens of layers that is on the order of a hundred communication rounds per token, so it needs a fast interconnect between devices in the same machine. Speedup is sublinear, and the KV cache is split across devices the same way the heads are.

A simple model shows the sublinearity. If one device takes $t_1$ per step and each all-reduce costs $t_c$, then with $N$ devices and $L$ layers

$$
t_N \approx \frac{t_1}{N} + 2 L\, t_c
$$

```python
def tensor_parallel_step(t1, devices, layers, t_comm):
    return t1 / devices + (2 * layers * t_comm if devices > 1 else 0.0)


def test_tensor_parallel_speedup_is_sublinear():
    t1, layers, t_comm = 0.020, 32, 0.00005                 # 20 ms step, 50 microseconds per all-reduce
    speedups = {n: t1 / tensor_parallel_step(t1, n, layers, t_comm) for n in (2, 4, 8)}
    assert 1.5 < speedups[2] < 2
    assert speedups[8] < 4                                  # far from 8x
    # On a slow link (2 ms per all-reduce) tensor parallelism is a slowdown.
    assert tensor_parallel_step(t1, 4, layers, 0.002) > t1
```

### Pipeline parallelism

Split the model **by depth**. Device 1 holds the first layers, device 2 the next, and so on. A token's hidden state passes through the devices in sequence.

- **Solves**: models that do not fit on one device, with very little communication: one hidden-state handoff per stage per step. It tolerates slower links, so it can span machines.
- **Does not solve**: latency. A token still passes through every layer in order, so one step takes as long as before plus the handoffs. Throughput is recovered by keeping several batches in flight, one per stage, like an assembly line. With autoregressive decoding that requires enough concurrent requests to fill the stages.

### Expert parallelism

A **mixture-of-experts** model replaces each MLP block with many expert MLPs and a small router that sends each token to a few of them. Only the chosen experts run for a given token, so the model has many parameters but uses a fraction per token.

Expert parallelism places different experts on different devices. Tokens are dispatched to the devices holding their experts and gathered afterward.

- **Solves**: fitting the large total parameter count, with each device doing only the work for its experts.
- **Costs**: dispatch and gather communication per layer, and **load imbalance**. The router's choices depend on the input, so some experts are popular and some idle. The step waits for the busiest device.

```python
def expert_load_imbalance(tokens=4096, experts=16, top_k=2, skew=0.0, seed=0):
    """Ratio of the busiest expert's load to the average. 1.0 is perfectly balanced."""
    rng = np.random.default_rng(seed)
    popularity = np.exp(skew * rng.normal(size=experts))    # skew 0: all experts equally likely
    probs = popularity / popularity.sum()
    load = np.zeros(experts)
    for _ in range(tokens):
        load[rng.choice(experts, size=top_k, replace=False, p=probs)] += 1
    return load.max() / load.mean()


def test_expert_imbalance():
    assert expert_load_imbalance(skew=0.0) < 1.2            # uniform routing: near balanced
    assert expert_load_imbalance(skew=1.0) > 2.0            # skewed routing: one device is the bottleneck
```

### Choosing

| Technique | Splits | Communication | Improves |
|---|---|---|---|
| Replicas | Requests | None between replicas | Throughput, availability |
| Tensor parallelism | Every layer's matrices | Two all-reduces per layer per step | Fit, per-token latency |
| Pipeline parallelism | The layer stack by depth | One handoff per stage per step | Fit, across machines |
| Expert parallelism | The experts of an MoE layer | Dispatch and gather per MoE layer | Fit for MoE models |

They compose. A common arrangement is tensor parallelism across the devices in one machine to make one logical replica, then many such replicas behind a router.

## Capacity planning

A capacity plan answers: how many replicas does this workload need to meet its SLOs? The method is the same back-of-envelope procedure as in [System design fundamentals](../system-design/fundamentals), with token-aware inputs.

**Inputs.** Peak arrival rate, the distributions of prompt and output lengths, the prefix cache hit rate, and the SLOs.

**Step 1: decode capacity per replica.** The TPOT target fixes the maximum batch and so the decode throughput.

**Step 2: device time demanded.** Add the device-seconds per second needed for decode and for prefill.

**Step 3: headroom.** Divide by a target utilization, typically 60% to 80%, to keep queueing delay off the steep part of the curve and to absorb bursts and replica failures.

**Worked example** (all hardware constants illustrative). Peak load 50 requests per second, average 1,000 prompt tokens of which 40% are served from the prefix cache, average 300 output tokens. SLO: TPOT at most 50 ms. Replica constants: $a = 20$ ms, $b = 0.25$ ms, prefill $c = 0.05$ ms per token.

- Decode: $B_{\max} = 120$ and 2,400 tokens/s per replica. Demand is $50 \times 300 = 15{,}000$ tokens/s, so 6.25 replicas' worth of device time.
- Prefill: $50 \times 600$ uncached tokens/s $\times\ 0.05$ ms $= 1.5$ device-seconds per second, so 1.5 replicas' worth.
- Total 7.75. At 70% target utilization: $7.75 / 0.7 = 11.1$, so **12 replicas**.
- Check memory: 120 sequences of up to 1,300 tokens is 156,000 tokens of KV cache per replica. Compare with the KV capacity computed in [Prefill, decode and the KV cache](./prefill-and-decode). If it does not fit, memory, not TPOT, sets the batch, and the plan needs more replicas.

```python
import math


def replicas_needed(rps, prompt_tokens, output_tokens, tpot_slo, cache_hit=0.0,
                    a=A_STEP, b=B_STEP, prefill_per_token=0.00005, target_utilization=0.7):
    decode_rate = throughput(max_batch_for_tpot(tpot_slo, a, b), a, b)
    decode_load = rps * output_tokens / decode_rate
    prefill_load = rps * prompt_tokens * (1 - cache_hit) * prefill_per_token
    return math.ceil((decode_load + prefill_load) / target_utilization)


def cost_per_million_output_tokens(replicas, dollars_per_replica_hour, rps, output_tokens):
    return replicas * dollars_per_replica_hour / (rps * output_tokens * 3600) * 1e6


def test_capacity_plan():
    n = replicas_needed(rps=50, prompt_tokens=1000, output_tokens=300, tpot_slo=0.050, cache_hit=0.4)
    assert n == 12
    # Without the prefix cache, prefill load rises and so does the fleet.
    assert replicas_needed(50, 1000, 300, 0.050, cache_hit=0.0) == 13
    # A looser TPOT target allows bigger batches and fewer replicas.
    assert replicas_needed(50, 1000, 300, 0.120, cache_hit=0.4) < n
    # At an assumed 2 dollars per replica-hour:
    assert np.isclose(cost_per_million_output_tokens(n, 2.0, 50, 300), 0.444, atol=0.001)
```

## Cost per token

Cost follows from throughput:

$$
\text{cost per token} = \frac{\text{price of a replica per second}}{\text{tokens served per second per replica}}
$$

In the example, 12 replicas at an assumed 2 dollars per hour serve 54 million output tokens per hour, about 0.44 dollars per million output tokens when all cost is charged to output. The price is an assumption for the arithmetic, not a quote.

The formula makes every lever in this part comparable, because each one changes the denominator:

- **Batch size and the latency target.** Loosening TPOT from 50 ms to 120 ms raises per-replica throughput by 39% in the model above. Latency is bought with money.
- **Utilization.** Capacity sized for peak sits idle off-peak. Autoscaling helps, limited by how long a replica takes to start (loading tens of gigabytes of weights is not instant). Filling troughs with low-priority batch work raises the average.
- **Prefix caching** removes prefill work.
- **Quantization** raises throughput or lets the model run on cheaper devices.
- **Output length.** Output tokens are the expensive ones. Prompting for concise answers and setting sensible `max_tokens` limits is often the cheapest optimization available.

## Measuring honestly

Models guide. Measurements decide. A benchmark of a serving system is only meaningful if it states:

- the model, its precision, and the hardware,
- the prompt and output length distributions (a benchmark with 20-token outputs says little about 1,000-token outputs),
- the arrival process. **Open-loop** load sends requests at a set rate regardless of responses, like real users, and exposes queueing. **Closed-loop** load keeps a fixed number of concurrent clients, each waiting for its response before sending again. It can never overload the server and so understates tail latency,
- the latency percentiles at each load level, not only peak throughput,
- whether outputs were verified to be the same quality (same sampling settings, same `max_tokens`, no truncated generations).

Sweep the arrival rate, plot goodput against it, and find the highest rate at which the SLOs hold. That rate, not the maximum tokens per second, is the replica's capacity.

## Common traps

- **Reporting throughput without latency.** Any server can raise tokens per second by letting latency go.
- **Sizing for average load.** Queueing delay is set by peaks.
- **Running at 95% utilization.** The wait curve is vertical there. A small burst produces a large latency excursion.
- **Averaging TPOT across requests with very different context lengths.** Long contexts are slower per step.
- **Counting prompt tokens in "tokens per second" without saying so.** Prefill throughput is far higher and flatters the number.
- **Assuming tensor parallelism scales linearly.** Communication per layer caps the gain, and a slow link can make it negative.
- **Benchmarking closed-loop and promising open-loop latency.**
- **Forgetting memory in the plan.** KV capacity can bind before the TPOT target does.

## Explain it simply

Running a model server is like running a bus line. A bigger bus (a bigger batch) carries more passengers per trip and costs less per passenger, but every extra stop makes the ride a little longer for everyone on board. So there is a trade between how cheap a seat is and how fast the trip is, and you pick the bus size from how long passengers are willing to ride. Time to first token is how long you wait at the stop. Time per output token is how fast the bus moves once you are on it.

Buses also teach the queueing lesson. If buses are almost always full, one busy minute leaves people waiting several buses, and the line never recovers until demand drops. So you run the line with spare seats on purpose. When one bus is not enough you can add more buses (replicas), or in special cases split one very large vehicle's work across several engines (tensor and pipeline parallelism). What you pay per passenger is just the cost of running a bus divided by how many people it carries.

## Practice questions

1. Define TTFT, TPOT, ITL and E2E, and write the equation that links three of them.
2. Why can a stream have a good TPOT and a bad user experience?
3. With step time $a + bB$, $a = 30$ ms and $b = 0.5$ ms, what are the TPOT and throughput at $B = 40$? What is the throughput ceiling?
4. With the same constants, what is the largest batch that meets a 60 ms TPOT target, and what throughput does it give?
5. What is goodput, and why is it a better capacity measure than peak tokens per second?
6. Using the $\rho/(1-\rho)$ rule, how does average waiting time change when utilization goes from 75% to 95%?
7. Compare tensor and pipeline parallelism: what each splits, how much they communicate, and what each improves.
8. Why does expert parallelism suffer from load imbalance?
9. A workload has 20 requests per second, 2,000 prompt tokens with no caching, and 500 output tokens. A replica decodes 2,000 tokens per second at the target batch and prefills at 0.05 ms per token. How many replicas at 70% utilization?
10. What is the difference between open-loop and closed-loop load generation, and which one reveals overload behavior?

::: details Answers
1. TTFT: arrival to first token. TPOT: average gap between output tokens after the first. ITL: each individual gap. E2E: arrival to last token. $\text{E2E} = \text{TTFT} + (n_{\text{out}} - 1) \times \text{TPOT}$.
2. TPOT is an average over the stream. Long stalls, for example while another request's prefill runs, are hidden by many fast gaps. The tail of ITL shows them.
3. TPOT $= 30 + 0.5 \times 40 = 50$ ms. Throughput $= 40 / 0.05 = 800$ tokens/s. Ceiling $= 1/b = 2{,}000$ tokens/s.
4. $B_{\max} = (60 - 30)/0.5 = 60$. Throughput $= 60 / 0.06 = 1{,}000$ tokens/s.
5. The rate of requests that met their latency targets. Peak tokens per second can be reached while every request violates its SLO, so it overstates usable capacity.
6. From $0.75/0.25 = 3$ service times to $0.95/0.05 = 19$, more than six times longer for about a quarter more load.
7. Tensor parallelism splits each layer's matrices across devices that all work on the same token, with two all-reduces per layer per step. It improves fit and per-token latency and needs a fast interconnect. Pipeline parallelism splits the stack by depth, with one hidden-state handoff per stage. It improves fit and works over slower links but does not reduce per-token latency.
8. The router picks experts based on the input, so some experts receive far more tokens than others. The devices holding popular experts become the bottleneck while others idle, and the step waits for the slowest device.
9. Decode: $20 \times 500 / 2000 = 5$ replicas' worth. Prefill: $20 \times 2000 \times 0.00005 = 2$. Total 7. At 70%: $7 / 0.7 = 10$ replicas.
10. Open-loop sends requests at a fixed rate whatever the server does. Closed-loop keeps a fixed number of clients that each wait for a response before sending the next request, so the offered load falls when the server slows. Open-loop reveals overload and realistic tail latency.
:::

## Further reading

- Pope et al., "Efficiently Scaling Transformer Inference" (2022). Cost and latency trade-offs of batch size and partitioning across chips. Free on arXiv: https://arxiv.org/abs/2211.05102
- Shoeybi et al., "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism" (2019), the tensor parallel scheme for transformer layers. Free on arXiv: https://arxiv.org/abs/1909.08053
- Shazeer et al., "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer" (ICLR 2017). Free on arXiv: https://arxiv.org/abs/1701.06538
- Zhong et al., "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving" (OSDI 2024), for goodput as the objective. Free on arXiv: https://arxiv.org/abs/2401.09670
- Agrawal et al., "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve" (OSDI 2024). Free on arXiv: https://arxiv.org/abs/2403.02310
- Dean and Barroso, "The Tail at Scale" (Communications of the ACM, 2013), on why tail latency dominates in large systems. Free to read at https://research.google/pubs/the-tail-at-scale/
- Beyer et al. (eds.), "Site Reliability Engineering" (Google), chapters on service level objectives and handling overload. Free online: https://sre.google/sre-book/table-of-contents/
