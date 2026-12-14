---
title: "Continuous batching and scheduling"
description: "Static, dynamic and continuous batching for LLM serving, with a runnable scheduler simulation covering queueing, priorities, fairness and preemption."
reviewed: "2026-12-12"
---

# Continuous batching and scheduling

**Continuous batching** is the scheduling technique LLM servers use to keep the GPU busy: instead of waiting for a whole batch to finish, the server adds new requests and removes finished ones after every decoding step. This chapter compares it with static and dynamic batching.

## Where this fits

[Prefill, decode and the KV cache](./prefill-and-decode) showed that a decode step at small batch size leaves most of the accelerator's arithmetic idle, so adding sequences to a step is nearly free. Batching is how a server collects that free capacity. This chapter is about **which requests run together in each step, and who decides**.

The decision has two layers. The batching mechanism determines what is possible: can a request join a batch that is already running? The scheduling policy determines what is chosen: when there are more requests than room, which go first? [Paged attention and vLLM](./paged-attention-and-vllm) supplies the memory management that makes the flexible mechanism practical, and [Latency and throughput models](./latency-and-throughput) turns the results into capacity numbers. General queueing background is in [System design fundamentals](../system-design/fundamentals).

## Why LLM batching is harder than ordinary batching

For an image classifier, batching is simple. Every input is the same shape, every input takes one forward pass, and all results come out together. A server waits a few milliseconds, stacks whatever arrived, and runs it.

Text generation breaks all three assumptions:

- **Inputs differ in length.** Prompts range from ten tokens to a hundred thousand.
- **Each request needs many forward passes, and nobody knows how many.** The output length is decided by the model as it goes.
- **Requests arrive while others are mid-generation.** A response can take tens of seconds. Arrivals cannot wait for the current batch to finish.

## Static batching

The direct port of the classifier approach is **static batching** (also called request-level batching):

1. Wait until $B$ requests have arrived, or a timeout expires.
2. Pad the prompts to a common length and run prefill for the batch.
3. Run decode steps for the whole batch until **every** sequence has finished.
4. Return all responses. Start the next batch.

Waiting for a time window in step 1 is often called **dynamic batching**. It decides when to close a batch. It does not change what happens after the batch starts.

Three costs follow directly:

- **Wasted slots.** A sequence that finishes after 20 tokens stays in the batch as padding until the longest sequence, perhaps 600 tokens, is done. Its row is computed and thrown away at every step.
- **Head-of-line blocking.** A request that arrives one step after a batch starts waits for the entire batch, however short its own answer would be.
- **Late responses.** A finished sequence may not be returned until the batch ends, unless the server streams.

The waste is worse than it first looks, because the batch runs for the **maximum** of its members' lengths, and the maximum of many samples from a long-tailed distribution is far above the mean.

## Continuous batching

**Continuous batching** (also called iteration-level scheduling) moves the scheduling decision from once per batch to once per decode step. The idea was introduced for LLM serving by the Orca system (Yu et al., OSDI 2022). Between any two steps, the engine can:

- remove sequences that just finished and return their slots and memory,
- admit waiting requests into the free slots, running their prefill,
- keep everything else going.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 640 260" width="640" role="img" aria-label="Timeline comparison. Static batching: four slots run until the longest request ends, with idle padding and requests E and F waiting. Continuous batching: E and F take over slots as soon as A and C finish.">
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13">
    <text x="10" y="18">Static batching</text>
    <text x="10" y="150">Continuous batching</text>
    <text x="10" y="44" font-size="12">slot 1</text><text x="10" y="64" font-size="12">slot 2</text>
    <text x="10" y="84" font-size="12">slot 3</text><text x="10" y="104" font-size="12">slot 4</text>
    <text x="10" y="176" font-size="12">slot 1</text><text x="10" y="196" font-size="12">slot 2</text>
    <text x="10" y="216" font-size="12">slot 3</text><text x="10" y="236" font-size="12">slot 4</text>
    <text x="80" y="44" font-size="12" text-anchor="middle">A</text>
    <text x="180" y="64" font-size="12" text-anchor="middle">B</text>
    <text x="100" y="84" font-size="12" text-anchor="middle">C</text>
    <text x="140" y="104" font-size="12" text-anchor="middle">D</text>
    <text x="215" y="44" font-size="12" text-anchor="middle">padding</text>
    <text x="240" y="84" font-size="12" text-anchor="middle">padding</text>
    <text x="300" y="104" font-size="12" text-anchor="middle">padding</text>
    <text x="400" y="44" font-size="12" text-anchor="middle">E</text>
    <text x="440" y="64" font-size="12" text-anchor="middle">F</text>
    <text x="80" y="176" font-size="12" text-anchor="middle">A</text>
    <text x="180" y="196" font-size="12" text-anchor="middle">B</text>
    <text x="100" y="216" font-size="12" text-anchor="middle">C</text>
    <text x="140" y="236" font-size="12" text-anchor="middle">D</text>
    <text x="150" y="176" font-size="12" text-anchor="middle">E</text>
    <text x="240" y="216" font-size="12" text-anchor="middle">F</text>
    <text x="600" y="128" font-size="12" text-anchor="end">time</text>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="50" y="30" width="60" height="18"/>
    <rect x="50" y="50" width="300" height="18"/>
    <rect x="50" y="70" width="100" height="18"/>
    <rect x="50" y="90" width="180" height="18"/>
    <rect x="110" y="30" width="240" height="18" stroke-dasharray="4 3"/>
    <rect x="150" y="70" width="200" height="18" stroke-dasharray="4 3"/>
    <rect x="230" y="90" width="120" height="18" stroke-dasharray="4 3"/>
    <rect x="350" y="30" width="100" height="18"/>
    <rect x="350" y="50" width="180" height="18"/>
    <rect x="50" y="162" width="60" height="18"/>
    <rect x="50" y="182" width="300" height="18"/>
    <rect x="50" y="202" width="100" height="18"/>
    <rect x="50" y="222" width="180" height="18"/>
    <rect x="110" y="162" width="100" height="18"/>
    <rect x="150" y="202" width="180" height="18"/>
    <path d="M50 120 H600"/>
    <path d="M50 252 H600"/>
  </g>
</svg>
</div>
<figcaption>Requests A to D arrive together. E and F arrive just after. With static batching, E and F wait for B, the longest request, while three slots compute padding (dashed). With continuous batching they take over slots the moment A and C finish.</figcaption>
</figure>

The batch is no longer a fixed group. It is whatever set of sequences is running at this step, and its membership changes constantly.

### What makes it work

Sequences in a continuous batch are at different positions: one is on its 3rd token, another on its 900th. Two mechanisms handle this:

- **Per-sequence KV caches.** Each sequence attends only to its own cached keys and values, with its own length. The parts of the network that do not depend on sequence length (the MLPs, the projections, the normalizations) run as one batched operation over all new tokens. Attention handles each sequence's own context. Orca calls this selective batching.
- **Mixed prefill and decode.** A newly admitted request needs a prefill pass over its whole prompt, while running requests need one decode token each. Engines either run prefill as a separate pass between decode steps or combine both kinds of token in one pass. Either way the step that includes a prefill is longer.

### Prefill interference and chunked prefill

That last point matters. A 20,000-token prompt admitted in the middle of a batch adds a long, compute-bound pass. Every running sequence's next token is delayed by it. Users see this as a stutter in the stream: inter-token latency spikes even though average TPOT looks fine.

The usual remedies:

- **A token budget per step.** Cap the number of new tokens processed in one iteration, counting prompt tokens and decode tokens together.
- **Chunked prefill.** Split a long prompt into chunks and process one chunk per iteration, interleaved with decode steps. The long request's TTFT gets somewhat worse. Everyone else's token stream stays smooth.
- **Separate pools.** Some deployments run prefill and decode on different replicas and ship the KV cache between them, so the two phases never compete. This is called disaggregated serving.

Running the two phases on separate pools is covered in [Disaggregated prefill and decode](./serving-frameworks#disaggregated-prefill-and-decode).

## A scheduler you can run

The simulation below models an engine with a step time of the form found in the previous chapter: a fixed cost for reading the weights plus a small cost per sequence, and a prefill cost per prompt token. The constants are made up. Only comparisons between policies run on the same workload mean anything.

```python
import random
from collections import deque
from dataclasses import dataclass

BASE = 0.020                # seconds per decode step regardless of batch size (reading the weights)
PER_SEQ = 0.0005            # extra seconds per sequence in the step
PER_PROMPT_TOKEN = 0.0001   # prefill seconds per prompt token


@dataclass
class Req:
    rid: int
    arrival: float
    prompt: int                  # prompt tokens
    out: int                     # output tokens it will generate (unknown to the scheduler)
    priority: int = 1            # 0 is most urgent
    done: int = 0                # output tokens produced so far
    first_token: float = None
    finish: float = None
    preemptions: int = 0


def make_workload(n=200, rate=2.0, seed=0, interactive_share=0.0):
    """Poisson arrivals. Output lengths are long-tailed, as in real traffic."""
    rng = random.Random(seed)
    t, reqs = 0.0, []
    for i in range(n):
        t += rng.expovariate(rate)
        if rng.random() < interactive_share:
            reqs.append(Req(i, t, prompt=rng.randint(20, 100), out=rng.randint(10, 60), priority=0))
        else:
            reqs.append(Req(i, t, prompt=rng.randint(50, 400),
                            out=int(min(600, rng.expovariate(1 / 120)) + 5)))
    return reqs


def summarize(reqs, clock, wasted=0, steps=0):
    ttft = sorted(r.first_token - r.arrival for r in reqs)
    e2e = sorted(r.finish - r.arrival for r in reqs)
    return {
        "mean_ttft": sum(ttft) / len(ttft),
        "p95_ttft": ttft[int(0.95 * (len(ttft) - 1))],
        "mean_e2e": sum(e2e) / len(e2e),
        "tokens_per_s": sum(r.out for r in reqs) / clock,
        "wasted_slot_steps": wasted,
        "steps": steps,
    }
```

Static batching first. A batch closes when it is full or when a timeout passes, then runs to completion.

```python
def static_batching(reqs, batch_size=16, max_wait=0.5):
    pending = deque(sorted(reqs, key=lambda r: r.arrival))
    clock, wasted, steps = 0.0, 0, 0
    while pending:
        clock = max(clock, pending[0].arrival)
        deadline = clock + max_wait                     # wait a little for the batch to fill
        batch = []
        while pending and len(batch) < batch_size and pending[0].arrival <= deadline:
            batch.append(pending.popleft())
        clock = batch[-1].arrival if len(batch) == batch_size else deadline
        clock += PER_PROMPT_TOKEN * max(r.prompt for r in batch) * len(batch)   # padded prefill
        longest = max(r.out for r in batch)
        for step in range(1, longest + 1):
            clock += BASE + PER_SEQ * len(batch)        # finished rows still ride along as padding
            steps += 1
            for r in batch:
                if step == 1:
                    r.first_token = clock
                if step == r.out:
                    r.finish = clock
                if step > r.out:
                    wasted += 1
    return summarize(reqs, clock, wasted, steps)
```

Continuous batching. The loop body is one engine iteration: admit, step, retire. The `key` and `preempt` arguments are used in the scheduling section below.

```python
def continuous_batching(reqs, max_running=16, kv_capacity=10**9, key=None, preempt=False):
    """Iteration-level scheduling: admit and retire requests between decode steps.

    key:     sort key for the waiting queue (default: arrival time, which is FCFS).
    preempt: if True, a waiting request may evict a running request with a strictly
             worse key. The victim loses its KV cache and must redo prefill later.
    """
    key = key or (lambda r: r.arrival)
    pending = deque(sorted(reqs, key=lambda r: r.arrival))
    waiting, running = [], []
    clock, steps = 0.0, 0

    def kv_used():
        return sum(r.prompt + r.done for r in running)

    while pending or waiting or running:
        if not waiting and not running:
            clock = max(clock, pending[0].arrival)      # idle: jump to the next arrival
        while pending and pending[0].arrival <= clock:
            waiting.append(pending.popleft())
        waiting.sort(key=key)

        step_cost = 0.0
        while waiting:
            cand = waiting[0]
            need = cand.prompt + cand.out               # room for the whole request
            fits = len(running) < max_running and kv_used() + need <= kv_capacity
            if not fits and preempt and running:
                victim = max(running, key=key)
                if key(victim) > key(cand):
                    running.remove(victim)
                    victim.preemptions += 1
                    waiting.append(victim)
                    waiting.sort(key=key)
                    continue
            if not fits:
                break
            waiting.pop(0)
            running.append(cand)
            # Prefill the prompt. A preempted request must also recompute what it had generated.
            step_cost += PER_PROMPT_TOKEN * (cand.prompt + cand.done)

        clock += step_cost + BASE + PER_SEQ * len(running)
        steps += 1
        for r in running:
            r.done += 1
            if r.first_token is None:
                r.first_token = clock
            if r.done == r.out:
                r.finish = clock
        running = [r for r in running if r.finish is None]
    return summarize(reqs, clock, 0, steps)


def test_continuous_beats_static():
    static = static_batching(make_workload())
    cont = continuous_batching(make_workload())
    assert static["wasted_slot_steps"] > 0 and cont["wasted_slot_steps"] == 0
    assert cont["mean_ttft"] < static["mean_ttft"] / 10
    assert cont["mean_e2e"] < static["mean_e2e"]
    assert cont["tokens_per_s"] > static["tokens_per_s"]
    assert cont["steps"] < static["steps"]
```

Results from this simulation, for 200 requests arriving at 2 per second with 16 slots:

| Metric (this simulation only) | Static | Continuous |
|---|---|---|
| Mean TTFT | 4.76 s | 0.06 s |
| Mean end-to-end latency | 8.19 s | 3.12 s |
| Delivered tokens per second | 208 | 239 |
| Slot-steps spent on padding | 53,668 | 0 |

Read the table as a demonstration of mechanisms, not as a benchmark. Three things are visible:

- TTFT collapses, because an arrival no longer waits for a running batch to end.
- More than half of static batching's slot-steps computed padding. In this run the batch ran for the length of its longest member, and the average member was far shorter.
- Throughput improves more modestly here because the load was light enough for both to keep up. The gap in throughput appears as load rises and the wasted slots become needed capacity.

## Scheduling: who goes next

Continuous batching gives the engine a decision at every step. When requests outnumber slots or KV memory, a **policy** is needed.

### First come, first served

FCFS admits requests in arrival order. It is simple, starvation-free and treats requests equally. Its weakness is head-of-line blocking at the queue level: one burst of long batch jobs delays every interactive request that arrives behind it.

### Shortest job first, and why it is hard here

Queueing theory says that running the shortest jobs first minimizes mean waiting time. For LLMs the job length is the output length, which is unknown at admission. Research systems predict it (with a small classifier, or from the prompt), or approximate shortest-remaining-time by demoting requests that have already generated many tokens. Any such policy needs an aging rule, or long requests starve.

### Priorities

Most production systems use something simpler: **priority classes**. Interactive chat traffic gets priority 0, background jobs (evaluation runs, batch summarization, synthetic data) get priority 1. The waiting queue is ordered by priority and then arrival time.

Priority ordering alone only acts at admission. If all slots are held by long batch jobs when an interactive request arrives, it still waits for one to finish.

### Preemption

**Preemption** lets the scheduler take a slot back. Between two decode steps, a low-priority sequence is paused and a high-priority one admitted. The paused sequence's KV cache is the problem. Two options:

- **Keep or swap it.** Leave the cache in accelerator memory if there is room, or copy it to host memory and copy it back later. Resuming is cheap, and the cost is memory or transfer time.
- **Drop it and recompute.** Free the memory now. On resume, run prefill again over the prompt plus everything generated so far. This costs compute, not memory, and prefill is the cheap, parallel phase.

The simulation implements drop-and-recompute. The workload below is 300 requests at 4 per second into 8 slots, 30% of them interactive. That is slightly more than the engine can serve, so a queue builds, which is when policy matters.

```python
def p95_ttft(reqs, priority):
    xs = sorted(r.first_token - r.arrival for r in reqs if r.priority == priority)
    return xs[int(0.95 * (len(xs) - 1))]


def run_policy(policy):
    reqs = make_workload(n=300, rate=4.0, seed=1, interactive_share=0.3)
    by_priority = lambda r: (r.priority, r.arrival)
    if policy == "fcfs":
        stats = continuous_batching(reqs, max_running=8)
    elif policy == "priority":
        stats = continuous_batching(reqs, max_running=8, key=by_priority)
    else:
        stats = continuous_batching(reqs, max_running=8, key=by_priority, preempt=True)
    return {
        "interactive_p95_ttft": p95_ttft(reqs, 0),
        "batch_p95_ttft": p95_ttft(reqs, 1),
        "tokens_per_s": stats["tokens_per_s"],
        "preemptions": sum(r.preemptions for r in reqs),
    }


def test_priorities_and_preemption():
    fcfs, prio, pre = run_policy("fcfs"), run_policy("priority"), run_policy("preempt")
    # Priorities help interactive traffic a lot. Preemption helps it further.
    assert prio["interactive_p95_ttft"] < fcfs["interactive_p95_ttft"] / 5
    assert pre["interactive_p95_ttft"] < prio["interactive_p95_ttft"] / 5
    # Nothing is free: batch traffic waits longer, and recomputation costs a little throughput.
    assert pre["batch_p95_ttft"] > fcfs["batch_p95_ttft"]
    assert pre["tokens_per_s"] < fcfs["tokens_per_s"]
    assert pre["preemptions"] > 0 and prio["preemptions"] == 0
```

| Policy (this simulation only) | Interactive p95 TTFT | Batch p95 TTFT | Tokens per second |
|---|---|---|---|
| FCFS | 20.5 s | 19.0 s | 299 |
| Priority queue | 0.94 s | 20.6 s | 297 |
| Priority with preemption | 0.06 s | 22.4 s | 292 |

The pattern is general even though the numbers are not. A priority queue removes the wait behind other queued requests. Preemption also removes the wait for a slot to free up. The price is paid by the low-priority class, and total throughput drops a little because preempted work is recomputed.

### Fairness between tenants

Priorities order classes of traffic. **Fairness** is about tenants within a class. Under FCFS, a tenant who sends ten times more requests gets ten times more of the machine, and everyone else's latency suffers. Counting requests is the wrong unit, since one request may cost a thousand times more than another. Fair schedulers for LLMs therefore account in **tokens served**, weighting output tokens more heavily than prompt tokens because they cost more, and at each step prefer the tenant who has received the least service so far. The virtual token counter of Sheng et al. (OSDI 2024) is one such design. It adapts fair queueing from networking to the fact that request cost is unknown until the request finishes.

### Admission control

A queue that grows without bound helps nobody: by the time a request reaches the front, its user has given up. Servers bound the damage with:

- a maximum queue length or maximum queue wait, beyond which requests are rejected immediately with an overload error,
- per-tenant rate limits in tokens per minute,
- deadlines, so that a request whose client has already timed out is dropped and not computed,
- cancellation, so that a client disconnect frees the slot at the next step.

Rejecting early is a feature. It lets the client retry on another replica while the answer is still useful. See the discussion of overload in [System design fundamentals](../system-design/fundamentals).

Why an unbounded queue is never the answer is derived in [Stochastic processes and queues](../math/stochastic-processes#queueing-theory).

## Choosing the batch limits

Continuous batching still needs limits, and each one trades a latency for throughput:

| Knob | Raising it | Lowering it |
|---|---|---|
| Maximum running sequences | More throughput, higher TPOT for everyone once past the crossover batch | Lower TPOT, longer queues |
| Token budget per step | Faster prefill and better TTFT for long prompts | Smoother inter-token latency |
| KV memory reserved per admitted request | Fewer preemptions | Fewer concurrent requests |
| Queue limit | Fewer rejections | Bounded worst-case wait |

There is no universally right setting. The limits follow from the latency targets, which is where [Latency and throughput models](./latency-and-throughput) picks up.

## Common traps

- **Confusing dynamic batching with continuous batching.** A time window before the batch starts does not let requests join or leave afterward.
- **Believing average TPOT.** Prefill interference shows up in the tail of inter-token latency, not the mean.
- **Admitting on slots alone.** The real constraint is KV memory, and it depends on how long each sequence will grow.
- **Priority without preemption, then surprise at slow interactive traffic.** Running batch jobs still hold the slots.
- **Preemption without a cap.** A request that is evicted repeatedly recomputes its prefix each time and may never finish. Limit preemptions per request or raise priority with age.
- **Unbounded queues.** They convert overload into timeouts that are computed anyway.
- **Expecting identical outputs across batch compositions.** Batched floating point kernels can produce slightly different logits depending on what else is in the batch, so greedy decoding is not always bit-identical between runs.

## Explain it simply

Think of a ski lift with sixteen seats that goes round in a loop, and each rider needs a different number of laps. Static batching loads sixteen riders and refuses to let anyone on or off until the rider with the most laps is finished. Most seats spend most of the ride empty, and people in line watch empty seats go past. Continuous batching lets a rider step off the moment they are done and the next person in line step on at the same instant. The lift carries the same number of seats per lap but far more of them are occupied by someone who needs the ride.

Scheduling is the rule for the line. First come, first served is simple, but one tour group can block everyone. Priority lanes let urgent riders go first. Preemption goes further: it asks a rider in no hurry to step off and rejoin later, at the cost of that rider redoing part of the trip.

## Practice questions

1. Name two ways static batching wastes capacity and one way it hurts latency.
2. What exactly is rescheduled "continuously" in continuous batching, and at what granularity?
3. A static batch holds 8 requests with output lengths 10, 20, 20, 30, 40, 50, 80 and 400 tokens. What fraction of slot-steps compute padding?
4. Why can sequences at different positions share a forward pass at all?
5. What is prefill interference, who suffers from it, and what are two remedies?
6. Why is shortest-job-first hard to apply to LLM requests? What risk does any approximation of it carry?
7. Compare the two ways of handling a preempted request's KV cache.
8. Why do fair schedulers for LLM serving count tokens and not requests?
9. Your interactive p95 TTFT is fine at low load but jumps to several seconds whenever a nightly batch job runs on the same replicas, even though interactive requests have higher queue priority. What is the likely cause and fix?

::: details Answers
1. Finished sequences occupy slots as padding until the longest one ends, and a partially filled batch (closed by timeout) runs with empty slots. Arrivals wait for the entire running batch before starting (head-of-line blocking).
2. The set of sequences in the batch. After every decode step (one iteration), finished sequences leave and waiting requests may join.
3. The batch runs 400 steps with 8 slots: 3,200 slot-steps. Useful ones: $10+20+20+30+40+50+80+400 = 650$. Padding is $2550 / 3200 \approx 80\%$.
4. Each sequence has its own KV cache and attends only to it, with its own length. The length-independent layers (MLPs, projections, norms) see one new token per sequence and batch normally.
5. Admitting a request with a long prompt adds a long compute-bound pass to an iteration, delaying the next token of every running sequence. Remedies: a per-step token budget with chunked prefill, or running prefill on separate replicas from decode.
6. The job length is the output length, which is not known until generation ends. It must be predicted or approximated by tokens generated so far. Long requests can starve unless the policy ages them.
7. Keeping or swapping the cache makes resuming cheap but occupies accelerator memory or costs transfer time to host memory and back. Dropping it frees memory immediately but requires rerunning prefill over the prompt and everything generated so far when the request resumes.
8. Request cost varies by orders of magnitude with prompt and output length, and output tokens cost more than prompt tokens. Counting requests would let a tenant with a few enormous requests take most of the capacity.
9. Queue priority only orders waiting requests. The batch job's sequences already hold all slots or KV memory, so interactive requests wait for one to finish. Enable preemption of low-priority sequences, or reserve slots and memory for the interactive class, or run the batch job on separate replicas.
:::

## Further reading

- Yu et al., "Orca: A Distributed Serving System for Transformer-Based Generative Models" (OSDI 2022). Introduces iteration-level scheduling and selective batching. Free from USENIX: https://www.usenix.org/conference/osdi22/presentation/yu
- Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention" (SOSP 2023), section 4.5 on scheduling and preemption. Free on arXiv: https://arxiv.org/abs/2309.06180
- Agrawal et al., "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve" (OSDI 2024), on chunked prefill and stall-free batching. Free on arXiv: https://arxiv.org/abs/2403.02310
- Sheng et al., "Fairness in Serving Large Language Models" (OSDI 2024), the virtual token counter. Free on arXiv: https://arxiv.org/abs/2401.00588
- Zhong et al., "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving" (OSDI 2024). Free on arXiv: https://arxiv.org/abs/2401.09670
- Harchol-Balter, "Performance Modeling and Design of Computer Systems" is the standard queueing text (not free). For a free introduction to scheduling policies, see the scheduling chapters of Arpaci-Dusseau and Arpaci-Dusseau, "Operating Systems: Three Easy Pieces": https://pages.cs.wisc.edu/~remzi/OSTEP/
