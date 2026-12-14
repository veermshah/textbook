---
title: "Prefill, decode and the KV cache"
description: "The life of an LLM request, why prefill is compute bound and decode is memory-bandwidth bound, and how to size the KV cache per token."
seoTitle: "Prefill, decode and the KV cache explained"
reviewed: "2026-12-12"
---

# Prefill, decode and the KV cache

LLM generation has two phases. **Prefill** processes the whole prompt in parallel and is compute-bound; **decode** produces one token at a time and is limited by memory bandwidth. The **KV cache** stores each token's attention keys and values so decode never recomputes them.

## Where this fits

[Transformers in detail](../llms/transformers) explains what a decoder-only model computes. [Inference](../llms/inference) explains how a single model turns logits into text: sampling, the idea of the KV cache, and the idea of batching. This chapter starts where those stop. It treats the model as a workload running on real hardware and asks three questions:

1. What happens to a request between the moment it arrives and the moment its last token is streamed back?
2. Why do the two phases of generation, **prefill** and **decode**, stress the hardware in opposite ways?
3. How much memory does the KV cache take, per token, for a given model?

Everything else in this part builds on the answers. [Continuous batching and scheduling](./batching-and-scheduling) exploits the fact that decode wastes compute at small batch sizes. [Paged attention and vLLM](./paged-attention-and-vllm) manages the KV memory computed here. [Quantization methods](./quantization) and [Speculative decoding in practice](./speculative-decoding) attack the decode bottleneck from two different sides. [Latency and throughput models](./latency-and-throughput) turns the per-step costs into capacity plans.

## The life of a request

A chat completion looks like one function call to the client. Inside the serving system it is a pipeline with a loop in the middle.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 640 250" width="640" role="img" aria-label="Request pipeline: client, gateway, router, tokenizer, scheduler queue, prefill, decode loop, detokenize and stream">
  <defs><marker id="pd-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="30" width="90" height="40" rx="4"/>
    <rect x="130" y="30" width="110" height="40" rx="4"/>
    <rect x="270" y="30" width="110" height="40" rx="4"/>
    <rect x="410" y="30" width="110" height="40" rx="4"/>
    <rect x="410" y="110" width="110" height="40" rx="4"/>
    <rect x="270" y="110" width="110" height="40" rx="4"/>
    <rect x="130" y="110" width="110" height="40" rx="4"/>
    <rect x="130" y="190" width="110" height="40" rx="4"/>
    <path d="M100 50 H128" marker-end="url(#pd-arr)"/>
    <path d="M240 50 H268" marker-end="url(#pd-arr)"/>
    <path d="M380 50 H408" marker-end="url(#pd-arr)"/>
    <path d="M465 70 V108" marker-end="url(#pd-arr)"/>
    <path d="M410 130 H382" marker-end="url(#pd-arr)"/>
    <path d="M270 130 H242" marker-end="url(#pd-arr)"/>
    <path d="M185 150 V188" marker-end="url(#pd-arr)"/>
    <path d="M130 210 H55 V72" marker-end="url(#pd-arr)"/>
    <path d="M160 110 C160 88 210 88 210 108" marker-end="url(#pd-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="55" y="55">Client</text>
    <text x="185" y="48">Gateway</text>
    <text x="185" y="63" font-size="12">auth, limits</text>
    <text x="325" y="48">Router</text>
    <text x="325" y="63" font-size="12">pick a replica</text>
    <text x="465" y="48">Tokenize</text>
    <text x="465" y="63" font-size="12">chat template</text>
    <text x="465" y="128">Scheduler</text>
    <text x="465" y="143" font-size="12">waiting queue</text>
    <text x="325" y="128">Prefill</text>
    <text x="325" y="143" font-size="12">whole prompt</text>
    <text x="185" y="128">Decode step</text>
    <text x="185" y="143" font-size="12">one token</text>
    <text x="185" y="84" font-size="12">repeat</text>
    <text x="185" y="208">Detokenize</text>
    <text x="185" y="223" font-size="12">stream chunk</text>
    <text x="90" y="180" font-size="12">tokens stream back</text>
  </g>
</svg>
</div>
<figcaption>One request. Everything left of the scheduler runs on CPUs. Prefill and decode run on the accelerator, and decode repeats once per output token.</figcaption>
</figure>

Step by step:

1. **Gateway.** Authenticates the caller, applies rate limits (usually counted in tokens, not requests), and rejects requests that exceed the context window. See [rate limiting](../system-design/fundamentals).
2. **Router.** Chooses one model replica. A good router knows more than a generic load balancer: which replicas have free KV memory, how long their queues are, and which one already holds a cached copy of this prompt's prefix.
3. **Tokenization.** The chat messages are rendered through the model's chat template into one string and then into token ids ([Tokenization and pretraining](../llms/tokenization-and-pretraining)). A wrong template is a silent quality bug: the server still returns fluent text.
4. **Scheduler queue.** The request waits until the engine has a free slot and enough KV memory for it.
5. **Prefill.** One forward pass over all $n$ prompt tokens at once. It produces the KV cache for the prompt and the logits for the first output token.
6. **Decode loop.** Each iteration feeds one new token, reads the KV cache, appends one new entry to it per layer, and produces the next token's logits. The sampler picks a token.
7. **Detokenize and stream.** Token ids become text and are pushed to the client, usually as server-sent events. Detokenization is incremental because one character can span several tokens.
8. **Finish.** The loop ends on an end-of-sequence token, a stop string, the `max_tokens` limit, or a client disconnect. The request's KV memory is freed (or kept for prefix reuse).

Two timestamps fall out of this pipeline and matter for the rest of the part:

- **Time to first token (TTFT)**: network + gateway + queue wait + prefill + the first sampling step.
- **Time per output token (TPOT)**: the duration of one decode iteration as seen by this request.

## Prefill and decode are different workloads

### What each phase computes

Recall from [Transformers in detail](../llms/transformers) that each block applies attention and an MLP to every position. With a prompt of $n$ tokens and a model with $P$ parameters:

- **Prefill** pushes an $n \times d$ matrix of activations through every weight matrix. Each weight is used $n$ times in one pass. This is a matrix-matrix product.
- **Decode** pushes a single $1 \times d$ row through every weight matrix. Each weight is used once per step. This is a matrix-vector product. Attention for the new token reads the keys and values of all earlier tokens from the cache instead of recomputing them.

A useful approximation: one token through the model costs about $2P$ floating point operations, one multiply and one add per weight. (Attention over the cache adds a term that grows with context length. It is small next to $2P$ until contexts get long.)

### Arithmetic intensity

Hardware has two independent speed limits:

- **Compute**: floating point operations per second (FLOP/s).
- **Memory bandwidth**: bytes per second that can be moved from memory to the arithmetic units.

A workload's **arithmetic intensity** is the number of operations it performs per byte it has to read. Compare it with the hardware's ratio of FLOP/s to bytes/s:

- Intensity **above** the hardware ratio: the arithmetic units are the bottleneck. The workload is **compute bound**.
- Intensity **below** the hardware ratio: the arithmetic units sit idle waiting for data. The workload is **memory-bandwidth bound**.

Now apply this to a model stored in 16-bit floats, 2 bytes per weight.

- A decode step for one sequence reads all $2P$ bytes of weights and performs $2P$ operations. Intensity: **1 FLOP per byte**.
- A prefill pass over $n$ tokens reads the same $2P$ bytes and performs $2Pn$ operations. Intensity: **$n$ FLOP per byte**.
- A decode step for a batch of $B$ sequences reads the weights once and performs $2PB$ operations. Intensity: about **$B$ FLOP per byte**.

Accelerators are built with ratios in the tens to hundreds of FLOP per byte. So a single-sequence decode step leaves almost all of the arithmetic capacity unused: the weights cannot be delivered fast enough. Prefill with a prompt of a few hundred tokens is far above the ratio and uses the arithmetic units fully.

That is the precise meaning of "decode is memory-bandwidth bound". It is a statement about small batches. It also explains the most important trick in serving: **batching decode steps is nearly free** until the batch is large enough to reach the hardware ratio.

### Worked numbers

Take an illustrative accelerator with round numbers. They are chosen for easy arithmetic and do not describe a specific product.

- Compute: $10^{14}$ FLOP/s (100 TFLOP/s) on 16-bit floats.
- Memory bandwidth: $10^{12}$ bytes/s (1,000 GB/s).
- Hardware ratio: 100 FLOP per byte.

And a 7-billion-parameter model in 16-bit floats, so 14 GB of weights and 14 GFLOP per token.

**Decode, batch 1.** Reading 14 GB at 1,000 GB/s takes 14 ms. Doing 14 GFLOP at 100 TFLOP/s takes 0.14 ms. The step takes about 14 ms, set entirely by memory. That is about 71 tokens per second, and the arithmetic units are 99% idle.

**Decode, batch 32.** Memory time is still about 14 ms (plus KV cache reads, below). Compute time is $32 \times 0.14 = 4.5$ ms. Still memory bound. Each request still sees about 71 tokens per second, but the device now produces $32 \times 71 \approx 2{,}300$ tokens per second in total.

**Decode, batch 100.** Compute time reaches 14 ms. This is the crossover. Beyond it, each added sequence makes every step longer.

**Prefill, 1,000 tokens.** 14,000 GFLOP at 100 TFLOP/s is 140 ms of compute, ten times the memory time. Compute bound. The same 1,000 tokens produced by decode at batch 1 would take 14 seconds, so prompt tokens are about 100 times cheaper than output tokens on this machine at batch 1. Commercial price lists that charge more for output tokens than for input tokens reflect the same asymmetry.

The model below is a **roofline model**: the step time is whichever limit is slower.

```python
import numpy as np

PARAMS = 7e9                # weights in the model
BYTES_PER_PARAM = 2         # 16-bit floats
FLOPS = 1e14                # illustrative accelerator: 100 TFLOP/s
BANDWIDTH = 1e12            # illustrative accelerator: 1,000 GB/s


def step_time(tokens_in_step, kv_bytes_read=0.0, params=PARAMS,
              bytes_per_param=BYTES_PER_PARAM, flops=FLOPS, bandwidth=BANDWIDTH):
    """Roofline estimate of one forward pass, in seconds.

    tokens_in_step: new tokens pushed through the weights (batch size for decode,
                    prompt length for prefill).
    kv_bytes_read:  KV cache bytes the attention layers must read in this step.
    """
    memory_time = (params * bytes_per_param + kv_bytes_read) / bandwidth
    compute_time = 2 * params * tokens_in_step / flops
    return max(memory_time, compute_time)


def test_roofline_numbers():
    assert np.isclose(step_time(1), 0.014)               # batch 1 decode: 14 ms, memory bound
    assert np.isclose(step_time(32), 0.014)              # batch 32: same step time
    assert np.isclose(step_time(100), 0.014)             # the crossover batch
    assert np.isclose(step_time(200), 0.028)             # compute bound: time grows with batch
    assert np.isclose(step_time(1000), 0.140)            # 1,000-token prefill: compute bound
    # Total decode throughput (tokens/s) grows with batch, then saturates.
    throughput = {b: b / step_time(b) for b in (1, 32, 100, 400)}
    assert round(throughput[1]) == 71
    assert round(throughput[32]) == 2286
    assert round(throughput[100]) == round(throughput[400]) == 7143
```

Real systems are messier than a roofline. Kernels do not reach the peak rates, small batches have fixed overheads (kernel launches, the Python loop, sampling), and attention over long contexts adds work. The model is still the right first picture, and the shape it predicts (flat step time, then linear growth) is what measurements show.

### Consequences

| Property | Prefill | Decode |
|---|---|---|
| Tokens per forward pass | Whole prompt | One per sequence |
| Bottleneck at batch 1 | Compute | Memory bandwidth |
| Latency it determines | TTFT | TPOT |
| Benefits most from | Faster arithmetic, prefix caching | Batching, smaller weights, fewer sequential steps |

Each row of the right-hand column maps to a later chapter. Batching fills the idle compute. [Quantization](./quantization) shrinks the bytes that must be read per step. [Speculative decoding](./speculative-decoding) spends the idle compute to verify several tokens in one pass.

## The KV cache

### Why it exists

In causal self-attention, the output at position $t$ depends on the keys and values of positions $1..t$. Those keys and values depend only on earlier tokens, so they never change once computed. Without a cache, generating token $t+1$ would recompute all of them: step $t$ would cost $O(t)$ token-passes and a full generation of $T$ tokens would cost $O(T^2)$. Storing each layer's keys and values turns every decode step into one token-pass plus a read of the cache. [Inference](../llms/inference) introduces this idea. Here we size it.

### Memory per token

For every token, every layer stores one key vector and one value vector per KV head:

$$
\text{bytes per token} = 2 \times L \times h_{kv} \times d_{head} \times b
$$

where $L$ is the number of layers, $h_{kv}$ the number of key/value heads, $d_{head}$ the width of one head, and $b$ the bytes per stored number. The leading 2 is for keys and values. Queries are never cached: they are only needed for the token being processed.

With classic multi-head attention, $h_{kv} \times d_{head} = d$, the model width. With **grouped-query attention** (GQA), several query heads share one key/value head, so $h_{kv}$ is smaller than the number of query heads and the cache shrinks by the same factor. This is the main reason GQA exists. MQA, GQA and latent attention (MLA) are compared, with a cache calculator for real models, in [Modern LLM architectures](../llms/modern-architectures#attention-variants-mha-mqa-gqa-and-mla).

Two worked examples, using the published shapes of two open models:

| | Llama 2 7B | Llama 3 8B |
|---|---|---|
| Layers $L$ | 32 | 32 |
| Query heads, KV heads $h_{kv}$ | 32, 32 | 32, 8 |
| Head width $d_{head}$ | 128 | 128 |
| Bytes per token at 16-bit | $2 \cdot 32 \cdot 32 \cdot 128 \cdot 2 = 524{,}288$ (0.5 MiB) | $2 \cdot 32 \cdot 8 \cdot 128 \cdot 2 = 131{,}072$ (0.125 MiB) |
| One 4,096-token context | 2 GiB | 0.5 GiB |

Half a mebibyte per token is a lot. A 4,096-token conversation on the first model needs 2 GiB of cache, about one seventh of the weights themselves.

```python
def kv_bytes_per_token(layers, kv_heads, head_dim, bytes_per_value=2):
    return 2 * layers * kv_heads * head_dim * bytes_per_value


def max_cached_tokens(gpu_bytes, weight_bytes, per_token, overhead_bytes=0):
    """How many tokens of KV cache fit next to the weights."""
    return int((gpu_bytes - weight_bytes - overhead_bytes) // per_token)


def test_kv_math():
    MiB, GiB = 2**20, 2**30
    llama2_7b = kv_bytes_per_token(layers=32, kv_heads=32, head_dim=128)
    llama3_8b = kv_bytes_per_token(layers=32, kv_heads=8, head_dim=128)
    assert llama2_7b == MiB // 2
    assert llama3_8b == MiB // 8
    assert 4096 * llama2_7b == 2 * GiB

    # A 24 GiB device, 13.5 GiB of weights, 1.5 GiB reserved for activations and the runtime.
    tokens = max_cached_tokens(24 * GiB, 13.5 * GiB, llama2_7b, overhead_bytes=1.5 * GiB)
    assert tokens == 18432
    assert tokens // 1024 == 18          # 18 concurrent sequences of 1,024 tokens each
    # The same budget with grouped-query attention holds four times as many tokens.
    assert max_cached_tokens(24 * GiB, 13.5 * GiB, llama3_8b, 1.5 * GiB) == 4 * tokens
```

### The cache is the capacity limit

The weights are a fixed cost. The KV cache is the variable cost, and it scales with the **total number of tokens held in memory across all running requests**, prompt and output alike. In the example above the device can hold 18,432 tokens. That could be 18 requests of 1,024 tokens, or 4 requests of 4,096 tokens with a little room left over. The maximum batch size is therefore not a fixed number. It depends on how long the requests are, and the server does not know output lengths in advance. Managing this uncertainty is the subject of [Paged attention and vLLM](./paged-attention-and-vllm).

### The cache also costs time

Every decode step reads each running sequence's entire cache, because the new token attends to all earlier positions. Unlike the weights, this read is per sequence and does not amortize across the batch. With 0.5 MiB per token, a sequence at 4,096 tokens adds 2 GiB of reads per step. On the illustrative accelerator that is about 2 ms per sequence per step, so a batch of 32 such sequences spends more time reading caches than reading weights.

```python
def test_long_contexts_slow_decode():
    per_token = kv_bytes_per_token(32, 32, 128)
    short = step_time(32, kv_bytes_read=32 * 256 * per_token)      # 32 sequences at 256 tokens
    long = step_time(32, kv_bytes_read=32 * 4096 * per_token)      # 32 sequences at 4,096 tokens
    assert short < 0.02
    assert long > 4 * short           # the same batch size, far slower steps
```

This is why TPOT rises with context length, and why reducing cache size (GQA, a lower-precision cache) speeds up decode as well as increasing capacity.

## What sets time to first token

Put the pieces together for one request with an $n$-token prompt:

$$
\text{TTFT} \approx t_{\text{network}} + t_{\text{queue}} + t_{\text{tokenize}} + t_{\text{prefill}}(n)
$$

- $t_{\text{prefill}}$ grows roughly linearly with $n$ once the pass is compute bound. Long prompts (retrieval context, long system prompts, agent histories) dominate TTFT at low load.
- $t_{\text{queue}}$ is zero on an idle server and dominates on a busy one. It is governed by scheduling, covered in [Continuous batching and scheduling](./batching-and-scheduling).
- If part of the prompt's KV cache already exists from an earlier request, prefill only has to process the rest. This is **prefix caching**, covered in [Paged attention and vLLM](./paged-attention-and-vllm), and it is the largest single lever on TTFT for workloads with shared prefixes.

After the first token, total response time is $\text{TTFT} + (n_{\text{out}} - 1) \times \text{TPOT}$. For a short prompt and a long answer, TPOT dominates. For a long document and a one-word answer, TTFT is nearly everything.

## Common traps

- **"The GPU is at 100% utilization, so it is fully used."** Utilization counters report that a kernel was running, not that the arithmetic units were busy. A batch-1 decode loop shows high utilization while wasting almost all its compute.
- **Treating prompt and output tokens as equally expensive.** Prompt tokens are processed in parallel and are compute bound. Output tokens are sequential and each one pays a full read of the weights.
- **Forgetting the output when sizing the cache.** The KV cache holds prompt and generated tokens. A request with a 500-token prompt and `max_tokens` of 4,000 can grow to 4,500 tokens of cache.
- **Using parameter count as the model's memory footprint.** Weights are fixed. Peak memory is weights plus the KV cache for all concurrent tokens plus activations.
- **Assuming batch size is a configuration constant.** The feasible batch depends on sequence lengths through KV memory.
- **Applying the batch-1 picture at large batch.** Beyond the crossover batch, decode becomes compute bound, and techniques that rely on idle compute stop being free.

## Explain it simply

A language model answers in two stages. First it reads your whole prompt in one go, which is heavy arithmetic but happens all at once. Then it writes its answer one word-piece at a time. For each piece it has to look through every one of its billions of weights, and the chip can only fetch weights from memory so fast. So while writing, the chip's calculators are mostly waiting for data to arrive. Because they are waiting anyway, the server can write answers for many users in the same sweep through the weights at almost no extra cost.

To avoid rereading the conversation for every new piece, the model keeps notes on each earlier word-piece: the KV cache. Those notes take real memory, roughly half a megabyte per word-piece for a mid-sized model, and the amount of notes it can hold is what limits how many conversations fit on one chip.

An analogy: a chef (the arithmetic units) who can chop extremely fast, fed by one slow conveyor belt from the pantry (memory bandwidth). Cooking one dish at a time, the chef mostly waits for the belt. Cooking thirty dishes that use the same ingredients, the belt runs once and the chef finally stays busy.

## Practice questions

1. List the stages a request passes through from client to first streamed token, and say which run on the accelerator.
2. Define arithmetic intensity. What is it, in FLOP per byte, for a batch-1 decode step with 16-bit weights, and for a prefill of 500 tokens?
3. A model has 30 billion parameters stored in 16-bit floats. The accelerator has 2,000 GB/s of memory bandwidth. Ignoring the KV cache, what is the upper bound on tokens per second for one sequence?
4. Why does batching decode steps increase total throughput almost linearly at first, and why does that stop?
5. Compute the KV cache size per token for a model with 40 layers, 8 KV heads and head width 128, stored in 16-bit floats. How much for a 32,000-token context?
6. Why are queries not stored in the KV cache?
7. A server has 20 GiB free for KV cache at 0.25 MiB per token. How many concurrent requests can it hold if each has a 3,000-token prompt and generates up to 1,000 tokens?
8. Two requests have the same batch size around them and the same model, but one is at 200 tokens of context and the other at 20,000. Which sees a higher TPOT, and why?
9. Which component of TTFT dominates on an idle server with a 50,000-token prompt? Which on an overloaded server with a 20-token prompt?

::: details Answers
1. Gateway (auth, rate limits), router (replica choice), tokenization with the chat template, the scheduler queue, prefill, the first sampling step, detokenization and streaming. Only prefill and decode (and usually sampling) run on the accelerator.
2. Operations performed per byte of data read from memory. Batch-1 decode: $2P$ operations over $2P$ bytes, so 1 FLOP per byte. Prefill of 500 tokens: $2P \cdot 500$ operations over the same $2P$ bytes, so 500 FLOP per byte.
3. The weights are 60 GB. Reading them once takes $60 / 2000 = 0.03$ s, so at most about 33 tokens per second.
4. At small batch the step time is set by reading the weights, which is done once per step regardless of batch size, so $B$ sequences get $B$ tokens for the same time. It stops when the arithmetic for $B$ tokens takes as long as the memory read (the crossover batch), or earlier if per-sequence KV cache reads or KV memory capacity become the limit.
5. $2 \times 40 \times 8 \times 128 \times 2 = 163{,}840$ bytes, about 0.156 MiB per token. For 32,000 tokens: about 5.24 GB (4.88 GiB).
6. A query is only used by the token that issues it, at the step when that token is processed. Later tokens never need earlier tokens' queries. They need earlier tokens' keys (to score against) and values (to read).
7. Each request can grow to 4,000 tokens, which is 1,000 MiB. $20 \times 1024 / 1000 = 20.48$, so 20 requests if memory is reserved for the worst case. More can be admitted if the server allocates on demand and most outputs are shorter, at the risk of having to preempt.
8. The one at 20,000 tokens. Each decode step reads that sequence's whole KV cache, and attention does work proportional to the context length. Its step costs more memory traffic and more arithmetic. In a shared batch, it also slows the step for everyone.
9. Idle server, huge prompt: prefill time. Overloaded server, tiny prompt: queue wait.
:::

## Further reading

- Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention" (SOSP 2023), sections 2 and 3 for the two phases and KV cache growth. Free on arXiv: https://arxiv.org/abs/2309.06180
- Pope et al., "Efficiently Scaling Transformer Inference" (2022). Derives the cost of prefill and decode and the latency and throughput trade-offs of batch size. Free on arXiv: https://arxiv.org/abs/2211.05102
- Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints" (2023), for grouped-query attention. Free on arXiv: https://arxiv.org/abs/2305.13245
- Williams, Waterman and Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures" (Communications of the ACM, 2009), the origin of the compute versus bandwidth picture. A free technical report version is hosted by UC Berkeley EECS.
- Vaswani et al., "Attention Is All You Need" (2017). Free on arXiv: https://arxiv.org/abs/1706.03762
