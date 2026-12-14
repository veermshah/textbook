---
title: "Serving frameworks"
description: "What vLLM, SGLang, TGI, TensorRT-LLM and llama.cpp are each designed for, how to choose between them, and how to observe and debug an LLM service."
reviewed: "2026-12-12"
---

# Serving frameworks

An **LLM serving framework** is the software that runs a model behind an API, handling batching, KV cache memory and scheduling. This chapter compares vLLM, SGLang, TGI, TensorRT-LLM and llama.cpp and what each is designed for.

## Where this fits

The other chapters of this part explain mechanisms: [prefill and decode](./prefill-and-decode), [continuous batching](./batching-and-scheduling), [paged KV memory](./paged-attention-and-vllm), [quantization](./quantization), [speculative decoding](./speculative-decoding) and the [latency and throughput models](./latency-and-throughput) that tie them together. Nobody implements all of that from scratch for a product. They pick a **serving framework** that packages the mechanisms, and then they operate it.

This chapter has two halves. The first describes the widely used open-source frameworks by what each is designed for, without ranking them, and gives a method for choosing. The second covers operating a service once it is running: what to measure, and the ways LLM services fail. Both halves assume the vocabulary of the earlier chapters, and the operations half builds on [System design fundamentals](../system-design/fundamentals).

One caution up front. These projects change quickly and borrow each other's ideas. Feature lists go stale in months. The design centers described here are more durable, but check each project's current documentation before deciding anything.

## What a serving framework contains

Every framework is some arrangement of the same layers:

| Layer | Job |
|---|---|
| API frontend | HTTP endpoints (usually compatible with the OpenAI API shape), streaming, chat templates, request validation |
| Scheduler | Queues, continuous batching, token budgets, priorities, preemption |
| Memory manager | KV cache allocation, sharing, prefix caching |
| Execution backend | The forward pass itself: kernels, attention implementations, quantized formats, multi-device parallelism |
| Sampler and output control | Temperature and nucleus sampling, stop conditions, structured output constrained to a grammar or JSON schema |
| Operations surface | Metrics, tracing, health checks, model loading |

The frameworks differ in where they put their effort and what they assume about your hardware and workload. The diagram marks where each one's best-known idea lives.

<figure>
<svg viewBox="0 0 410 322" width="410" role="img" aria-label="The six layers of a serving framework stacked from top to bottom: API frontend, scheduler, KV memory manager, execution backend, sampler and output control, operations surface. Beside each layer, the frameworks that are known for that layer: TGI for its Rust router and built-in metrics, SGLang for cache-aware scheduling, radix-tree prefixes and structured output, vLLM for paged KV blocks, TensorRT-LLM for compiled engines, llama.cpp for portable CPU and GPU execution with GGUF files.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="10" width="150" height="40" rx="4"/>
    <rect x="10" y="62" width="150" height="40" rx="4"/>
    <rect x="10" y="114" width="150" height="40" rx="4"/>
    <rect x="10" y="166" width="150" height="40" rx="4"/>
    <rect x="10" y="218" width="150" height="40" rx="4"/>
    <rect x="10" y="270" width="150" height="40" rx="4" stroke-dasharray="5 4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13">
    <g text-anchor="middle">
      <text x="85" y="35">API frontend</text>
      <text x="85" y="87">Scheduler</text>
      <text x="85" y="139">KV memory manager</text>
      <text x="85" y="191">Execution backend</text>
      <text x="85" y="237">Sampler and</text>
      <text x="85" y="252">output control</text>
      <text x="85" y="295">Operations</text>
    </g>
    <g font-size="12">
      <text x="172" y="27">TGI: Rust router and queueing</text>
      <text x="172" y="43">most: OpenAI-style HTTP API</text>
      <text x="172" y="79">all: continuous batching</text>
      <text x="172" y="95">SGLang: cache-aware ordering</text>
      <text x="172" y="131">vLLM: paged KV blocks</text>
      <text x="172" y="147">SGLang: radix-tree prefixes</text>
      <text x="172" y="183">TensorRT-LLM: compiled engines</text>
      <text x="172" y="199">llama.cpp: CPU and GPU, GGUF</text>
      <text x="172" y="235">SGLang: fast structured output</text>
      <text x="172" y="251">all: sampling and stop rules</text>
      <text x="172" y="287">TGI: metrics and tracing built in</text>
      <text x="172" y="303">all: health checks, model loading</text>
    </g>
  </g>
</svg>
<figcaption>The same layers in every framework, with the layer each one is best known for. A request passes down through the first five layers on every step. The operations surface (dashed) watches all of them.</figcaption>
</figure>

## The frameworks

### vLLM

An open-source engine (Apache 2.0) that began as the research system behind the PagedAttention paper. It is written in Python on top of PyTorch, with custom kernels where needed.

- **Design center**: high-throughput serving of many concurrent requests on accelerators, with efficient KV memory as the organizing idea. See [Paged attention and vLLM](./paged-attention-and-vllm) for its architecture.
- **Characteristics**: an OpenAI-compatible server, continuous batching, automatic prefix caching, support for quantized models, speculative decoding, structured output and multi-device tensor parallelism. Because it loads models through the PyTorch ecosystem, new model architectures tend to be supported early.
- **Consider when**: you serve open-weight models to many users on accelerators and want a general-purpose default.

### SGLang

An open-source project (Apache 2.0) that began as two things together: a programming interface for LLM programs with control flow and structured output, and a runtime optimized for executing them.

- **Design center**: workloads with heavy **prefix reuse** and **structured generation**. Its runtime keeps cached prefixes in a radix tree (RadixAttention) so that multi-call programs, agents, few-shot prompts and branching generations reuse as much KV state as possible, and it puts effort into fast constrained decoding.
- **Characteristics**: an OpenAI-compatible server, continuous batching, cache-aware scheduling, and a serving engine used well beyond the original frontend language.
- **Consider when**: your traffic is agent loops, multi-step programs or shared long prefixes, or structured output is central.

### Text Generation Inference (TGI)

Hugging Face's serving stack. A router written in Rust handles HTTP, queueing and batching, and talks to model server processes that run the forward pass.

- **Design center**: a production-hardened service around models from the Hugging Face Hub, with operations features built in.
- **Characteristics**: continuous batching, token streaming over server-sent events, built-in metrics and distributed tracing, and tight integration with the Hub and Hugging Face's hosted endpoints. Its licensing terms have changed over its history, so check the current license. Hugging Face has since put TGI in maintenance mode (minor bug fixes and documentation only) and recommends vLLM or SGLang going forward.
- **Consider when**: you are already in the Hugging Face ecosystem and value a batteries-included service.

### TensorRT-LLM

NVIDIA's open-source toolkit for LLM inference on NVIDIA accelerators.

- **Design center**: maximum performance on specific NVIDIA hardware through **ahead-of-time compilation**. A model is converted into an optimized engine built for a particular device type and configuration, then run by a C++ runtime.
- **Characteristics**: continuous batching (NVIDIA calls it in-flight batching), paged KV caching, quantization including 8-bit float and low-bit integer formats, multi-device support, and deployment commonly through the Triton Inference Server.
- **Trade-off**: the build step. In the classic workflow, engines are tied to the hardware and settings they were built for, so changing the model, precision or device means rebuilding. That costs flexibility and iteration speed in exchange for a tuned binary. Recent releases have also added a PyTorch-based path that loads models without a separate engine build, so check which workflow the current documentation recommends.
- **Consider when**: you run a stable set of models at scale on NVIDIA hardware and can afford a build pipeline.

### llama.cpp

A C/C++ inference library (MIT license) with minimal dependencies.

- **Design center**: running models **anywhere**, especially on machines without a data-center accelerator: laptops, desktops, phones, single-board computers. It started as CPU inference and gained backends for Apple Silicon, consumer graphics cards and others, including splitting a model's layers between a graphics card and the CPU when it does not fit in video memory.
- **Characteristics**: its own model file format (GGUF) that bundles weights, tokenizer and metadata in one file, a family of [quantization](./quantization) types, and a bundled HTTP server with an OpenAI-compatible API and a fixed number of parallel slots. Many desktop LLM applications are built on it.
- **Trade-off**: it is optimized for portability and low memory, not for packing hundreds of concurrent requests onto a data-center accelerator.
- **Consider when**: local, private, offline or edge inference, or development on your own machine.

### Side by side

| Framework | Design center | Typical hardware | Distinguishing idea |
|---|---|---|---|
| vLLM | General high-throughput serving | Data-center accelerators | Paged KV memory |
| SGLang | Prefix-heavy and structured workloads | Data-center accelerators | Radix-tree prefix reuse, fast constrained decoding |
| TGI | Production service around Hub models | Data-center accelerators | Rust router with built-in operations features |
| TensorRT-LLM | Peak performance on NVIDIA devices | NVIDIA accelerators | Ahead-of-time compiled engines |
| llama.cpp | Run anywhere, small footprint | CPUs, laptops, consumer devices | Portable C/C++, GGUF, aggressive quantization |

Around these sit other pieces you will meet: general model servers such as Triton that host any kind of model and can front an LLM engine, orchestration layers that add routing and autoscaling across replicas, and hosted APIs where the provider runs all of this for you.

## How to choose

Do not choose from a published benchmark. Results depend on the model, hardware, precision, prompt and output lengths, arrival pattern and latency targets, and each project benchmarks the conditions that suit it. Choose from constraints, then measure.

1. **Hardware.** No data-center accelerator means llama.cpp or something built on it. NVIDIA only, with stable models, makes the compiled route an option. Mixed or changing hardware favors the PyTorch-based engines.
2. **Model support.** Is your model architecture, including any fine-tuned adapters and your chosen quantization format, supported today?
3. **Workload shape.** Many independent chats, or programs with shared prefixes and structured output? Interactive, batch, or both with priorities?
4. **Operational fit.** Metrics and tracing you can plug into your stack, health checks, graceful shutdown, a license you can accept, and a release cadence you can keep up with.
5. **Measure with your own traffic.** Replay a realistic sample of requests with open-loop load at several rates. Compare goodput under your SLOs, as described in [Latency and throughput models](./latency-and-throughput). Verify that outputs are equivalent in quality, since a faster configuration that silently truncates or degrades answers has not won.

Keep the switch cheap. Most of these servers expose the same OpenAI-style API, so if the application talks only to that API, the engine behind it can be replaced.

## Running one

### Starting a server

The commands below show the typical shape of starting each server with a mid-sized open model. They are illustrations, not a reference: flag names and defaults change between releases, and some models require accepting a license before download. They cannot run in this book's test environment, so they are not executed.

```bash
# vLLM: an OpenAI-compatible server, port 8000 by default
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --tensor-parallel-size 1

# SGLang: port 30000 by default
python -m sglang.launch_server --model-path meta-llama/Llama-3.1-8B-Instruct --port 30000

# TGI: shipped as a container image (pin a specific version tag in production)
docker run --gpus all -p 8080:80 -v "$PWD/models:/data" \
  ghcr.io/huggingface/text-generation-inference:latest \
  --model-id meta-llama/Llama-3.1-8B-Instruct --max-total-tokens 8192

# TensorRT-LLM: recent releases include an OpenAI-compatible server command
trtllm-serve meta-llama/Llama-3.1-8B-Instruct

# llama.cpp: a 4-bit GGUF file, all layers on the GPU, 4 parallel slots sharing a 16k context
llama-server -m llama-3.1-8b-instruct-Q4_K_M.gguf -c 16384 --parallel 4 -ngl 99 --port 8080
```

Whichever engine is behind it, a client talks to it the same way. Only the host and port change:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "meta-llama/Llama-3.1-8B-Instruct",
       "messages": [{"role": "user", "content": "Say hello."}],
       "max_tokens": 64,
       "stream": true}'
```

### The knobs that matter

Most of a framework's configuration is about one budget: device memory, split between weights, a working reserve, and the KV cache. A handful of settings decide how that budget turns into capacity.

| Setting | What it controls | Turning it up |
|---|---|---|
| Maximum context length (`--max-model-len`, `--max-total-tokens`, `-c`) | The longest prompt plus output a request may have | Accepts longer requests. Where memory is reserved per request, fewer fit at once |
| Memory fraction (`--gpu-memory-utilization`) | The share of device memory the engine claims at start | More KV cache, less room for anything else on the device |
| Concurrency cap (`--max-num-seqs`, `--parallel`) | How many requests are decoded together | Higher throughput, higher time per output token, until KV memory runs out |
| Tensor parallel size | How many devices one copy of the model is split across | More memory and compute per replica, plus communication cost every layer |
| Quantization | Bits per weight, and in some engines per KV entry | More room for KV cache and faster decode, at some risk to quality |

The arithmetic behind the first three is worth doing once by hand. Take the 8B model with grouped-query attention from [Prefill, decode and the KV cache](./prefill-and-decode): its KV cache costs 128 KiB per token at 16-bit precision, so one GiB holds 8,192 tokens. Its weights take about 15 GiB at 16-bit. Suppose a device with 80 GiB, an engine told to use 90% of it, and 4 GiB set aside for activations and runtime overhead (an assumption for the example; the real figure depends on the engine and the batch).

```python
GIB = 2 ** 30
KV_BYTES_PER_TOKEN = 2 * 32 * 8 * 128 * 2          # K and V, 32 layers, 8 KV heads, head width 128, 2 bytes


def kv_token_capacity(device_gib, memory_fraction, weights_gib, reserve_gib, bytes_per_token):
    """How many tokens of KV cache fit in what is left after weights and the reserve."""
    budget_gib = device_gib * memory_fraction - weights_gib - reserve_gib
    return int(budget_gib * GIB // bytes_per_token)


def llama_cpp_slot_context(total_context, parallel_slots):
    """llama.cpp's server divides the context it is given evenly among its parallel slots."""
    return total_context // parallel_slots


def test_sizing_a_deployment():
    tokens = kv_token_capacity(80, 0.90, 15, 4, KV_BYTES_PER_TOKEN)
    assert KV_BYTES_PER_TOKEN == 128 * 1024 and tokens == 53 * 8192          # 53 GiB of cache
    # Paged memory: concurrency is set by the tokens actually live.
    assert tokens // 2_000 == 217          # requests averaging 2,000 live tokens
    # Memory reserved for the worst case: every request is charged the full 8,192 tokens.
    assert tokens // 8_192 == 53
    # An 8-bit KV cache doubles the token capacity on the same budget.
    assert kv_token_capacity(80, 0.90, 15, 4, KV_BYTES_PER_TOKEN // 2) == 2 * tokens
    # llama.cpp: a 16k context with 4 slots gives each request at most 4,096 tokens.
    assert llama_cpp_slot_context(16_384, 4) == 4_096
    assert 5_000 > llama_cpp_slot_context(16_384, 4)                         # this request will not fit
```

Three lessons come out of these numbers.

- **The same memory serves 53 or 217 requests**, depending on whether the engine reserves each request's maximum length or allocates as tokens arrive. That gap is the reason paged KV memory exists ([Paged attention and vLLM](./paged-attention-and-vllm)).
- **Raising the maximum context length is not free.** In an engine that pages memory, it only lets individual requests grow. In a server with fixed slots, it is divided among the slots, and a request longer than its slot fails even though the device has room in total.
- **Capacity is a token budget, not a request count.** The useful planning number is how many tokens are live at once, and [Latency and throughput models](./latency-and-throughput) turns it into requests per second.

## Disaggregated prefill and decode

The engines above run both phases of a request on the same devices. The next four sections cover mechanisms that sit between an engine and a fleet, and that you will meet as configuration options or as separate components around the frameworks.

[Prefill and decode are different workloads](./prefill-and-decode#prefill-and-decode-are-different-workloads): prefill is one large compute-bound pass, and decode is many small passes limited by memory bandwidth that only become efficient in big batches. Co-located, they get in each other's way. A long prefill stalls every stream in the batch, and [chunked prefill](./batching-and-scheduling#prefill-interference-and-chunked-prefill) softens that at the expense of the long request's own time to first token (TTFT). The two phases also want different settings: batch limits, degrees of parallelism, even different hardware.

**Mechanism.** Run two pools of workers. A router sends a new request to a **prefill worker**, which processes the prompt and produces the KV cache along with the logits for the first output token. The KV cache is then copied to a **decode worker**, which adds the sequence to its running batch and generates the rest. Each pool is tuned and scaled on its own: more prefill workers for prompt-heavy traffic, more decode workers for long outputs.

**What it buys.**

- Decode workers never run a long prompt, so inter-token latency stays even. The stutter described in the batching chapter disappears at the source.
- Prefill workers never wait behind a decode batch, so a prompt starts as soon as a prefill worker is free and TTFT is easier to bound.
- Each phase can be held to its own target (TTFT for one pool, time per output token for the other), which is how the DistServe paper frames the gain: more requests served within both targets per device, not more raw tokens per second.

**The cost** is moving the KV cache. Its size is prompt tokens times bytes per token, and for the 8B model used throughout this part (128 KiB per token) an 8,000-token prompt is about 1 GB. The transfer sits between the end of prefill and the first decode step, so it delays the first or the second token, depending on which worker samples the first one. Whether that matters is a bandwidth question, and the arithmetic is the same as for loading a stored cache, worked through in [KV cache offload and reuse](#kv-cache-offload-and-reuse) below. Over the links found inside a server or an RDMA-class cluster network, the copy takes a small fraction of the prefill time it follows. Over ordinary slow networking it can cost more than the interference it removes.

Disaggregation is worth it when prompts are long, load is high enough that interference is constant, latency targets are tight, and the pools are joined by fast links. It is not worth it when:

- **Prompts are short or mostly served from the prefix cache.** The prefill is then too small to disturb anyone, and the hand-off adds a hop.
- **The fleet is small.** Two pools fragment capacity: an idle prefill worker cannot help an overloaded decode pool, and the right ratio between the pools moves with the traffic mix.
- **The interconnect is slow** compared with the KV sizes involved.

It also adds a moving part to operate: a transfer path that can fail or back up, and a router that must pick a worker in each pool.

## CUDA graphs

A decode step for a small batch is hundreds to thousands of tiny operations: for each layer a normalization, several projections, an attention call, an MLP and two residual additions. Each one is a separate kernel launch that passes through Python, the framework's dispatch code and the driver before the device sees it ([CUDA basics](../gpu-performance/cuda-basics#how-this-maps-to-pytorch)). When every kernel finishes in microseconds, the device is idle between launches and the CPU sets the step time. This is the fixed per-step overhead that the roofline picture of decode leaves out, and it is largest exactly where latency matters most: small models and small batches.

**Mechanism.** A **CUDA graph** records a sequence of kernel launches once and replays it with a single call. During **capture** the engine runs one decode step in a recording mode. Nothing is skipped on that run, but the launches and their arguments are stored as a graph. Every later step **replays** the graph: one submission from the CPU, and the device runs the kernels back to back with no host code in between.

**The constraint** is that a replay is literal. It runs the same kernels with the same arguments, and that includes the same memory addresses and tensor shapes.

- Inputs are copied into fixed buffers that the graph reads, and outputs are read from fixed buffers.
- Shapes must be static, so the batch size is baked into the graph.
- No branch may depend on tensor values, and nothing inside the captured region may pull a result back to the CPU.

Decode fits well: one new token per sequence, the same layers every step. What varies is the batch size, since continuous batching changes it from step to step. Engines therefore capture a **set of batch sizes** at startup and, at run time, pad the batch up to the smallest captured size that covers it.

```python
def pick_captured_size(batch_size, captured_sizes):
    """Smallest captured graph that fits the batch, or None to run without a graph."""
    fitting = [s for s in captured_sizes if s >= batch_size]
    return min(fitting) if fitting else None


assert pick_captured_size(5, [1, 2, 4, 8, 16]) == 8          # 3 padding rows ride along
assert pick_captured_size(16, [1, 2, 4, 8, 16]) == 16
assert pick_captured_size(20, [1, 2, 4, 8, 16]) is None      # falls back to launching kernel by kernel
```

The parts that do not fit stay outside. Sampling, stop checks and scheduling run on the CPU between replays. Attention over caches of varying length is the hard case: some engines capture only the pieces between attention calls and launch attention normally, and capture the whole step only when the attention kernel in use supports it. Prefill, whose token count differs for every request, often runs without a graph.

**The cost.**

- **Startup time.** Each captured size needs warm-up runs and a capture, which lengthens cold starts ([Failure modes](#failure-modes)).
- **Memory.** Each graph keeps its buffers alive for as long as it exists, in a pool separate from ordinary allocations. More captured sizes means less memory for the KV cache.
- **Padding.** Rows added to reach a captured size cost real arithmetic.
- **Rigidity.** Anything dynamic added to the forward pass either breaks capture or silently runs outside it, and a batch size with no graph takes the slow path. A step-time histogram with two humps is the usual sign.

How this differs from compiling the model graph is covered in [ML compilers and runtimes](../gpu-performance/compilers-and-runtimes#compilation-and-llm-serving).

## Multi-LoRA serving

A [LoRA](../llms/fine-tuning#the-idea-of-lora) adapter changes a weight matrix $W_0$ by a low-rank product $BA$. The fine-tuning chapter notes that the adapter can be merged, $W = W_0 + BA$, for zero added latency. That is the right choice for one adapter. A product with a thousand customer-specific adapters cannot merge: each merged model is a full copy of the weights, and requests for different copies cannot share a forward pass.

**Mechanism.** Keep one base model in device memory and leave the adapters unmerged. For a request using adapter $a$, each adapted layer computes

$$
h = W_0 x + B_a (A_a x).
$$

The first term is the same for every request, so the whole batch shares it, whichever adapters its members use. The second term is two thin matrix products per request, using that request's $A$ and $B$. The engine gathers the right adapter weights for each row of the batch and runs the small products as a batched operation.

```python
import numpy as np


def test_mixed_adapter_batch():
    r = np.random.default_rng(0)
    d, rank, n_adapters = 64, 4, 3
    W0 = r.standard_normal((d, d))
    A = r.standard_normal((n_adapters, rank, d))
    B = r.standard_normal((n_adapters, d, rank))             # any alpha / r scale is folded into B
    x = r.standard_normal((5, d))                            # a batch of 5 requests
    adapter_of = np.array([0, 2, 2, 1, 0])                   # which adapter each request asked for

    base = x @ W0.T                                          # one product shared by the whole batch
    squeezed = np.einsum("bri,bi->br", A[adapter_of], x)     # per-request A, down to rank numbers
    h = base + np.einsum("bdr,br->bd", B[adapter_of], squeezed)

    for i, a in enumerate(adapter_of):
        merged = W0 + B[a] @ A[a]                            # what a dedicated merged model would use
        assert np.allclose(h[i], merged @ x[i])

    # Rank 16 on a 4096 x 4096 matrix: under 1% of the base layer's parameters and arithmetic.
    assert 16 * (4096 + 4096) / 4096**2 == 0.0078125
```

**What it buys.** An adapter is under 1% of the size of the matrices it modifies, so more than a hundred of them take about as much memory as one extra copy of those matrices, and the ones not in use can wait in host memory. All tenants share one batch, which keeps the base model's weights amortized over many sequences, the thing decode efficiency depends on.

**The cost.**

- **Latency.** The extra arithmetic is small, but it arrives as additional kernels and memory reads in every adapted layer, and adapters of different ranks in one batch need padding or specialized kernels. With a single adapter, merging is faster.
- **Adapter memory management.** Adapters live in host memory or on disk, and only those needed by running requests are on the device. Engines cap how many are resident and evict the least recently used. A request for a cold adapter waits for a load, which shows up as a TTFT spike. Looking at the waiting queue lets an engine fetch adapters before their requests are scheduled.
- **Scheduling.** Many distinct adapters in one batch take device memory away from the KV cache. Grouping requests by adapter raises throughput and can starve rarely used adapters, so it is a fairness trade-off.
- **Caches are per adapter.** KV entries computed under one adapter are wrong for another, so a [prefix cache](./paged-attention-and-vllm#prefix-caching) hit needs the same adapter as well as the same tokens.

## KV cache offload and reuse

[Prefix caching](./paged-attention-and-vllm#prefix-caching) reuses KV blocks that are still in device memory. That memory is small next to everything worth keeping. A user who pauses for five minutes, or a document queried again an hour later, will usually find its blocks evicted, and the prompt is prefilled from scratch.

**Mechanism.** Add slower, larger tiers under the device. When blocks are evicted, or on a schedule, copy them to host memory, then to local disk, then to a remote store that every replica can reach. Entries are keyed the same way as the in-memory cache, by the exact token prefix (plus model and adapter). On a lookup that misses on the device and hits a lower tier, the engine loads the blocks and prefills only the remainder.

**Loading is not always faster than recomputing.** Recomputing $n$ tokens takes $n$ divided by the prefill rate. Loading takes a fixed lookup delay plus the bytes divided by the bandwidth of the tier. Setting the two equal gives a break-even bandwidth:

$$
\text{bandwidth}^{*} = \text{KV bytes per token} \times \text{prefill tokens per second}.
$$

A tier slower than that loses to the GPU for every prefix length. The numbers below use the illustrative accelerator from [Prefill, decode and the KV cache](./prefill-and-decode) (100 TFLOP/s) and an 8B model at 128 KiB per token. The tier bandwidths are round figures for the example.

```python
def kv_recompute_seconds(tokens, prefill_tokens_per_s):
    return tokens / prefill_tokens_per_s


def kv_load_seconds(tokens, bytes_per_token, bandwidth_bytes_per_s, fixed_s=0.0):
    return fixed_s + tokens * bytes_per_token / bandwidth_bytes_per_s


def breakeven_bandwidth(bytes_per_token, prefill_tokens_per_s):
    return bytes_per_token * prefill_tokens_per_s


def test_load_or_recompute():
    per_token = 2 * 32 * 8 * 128 * 2                  # 128 KiB: 32 layers, 8 KV heads, width 128, 16-bit
    prefill_rate = 1e14 / (2 * 8e9)                   # 100 TFLOP/s over 2 FLOP per weight per token
    assert per_token == 131_072 and prefill_rate == 6250

    star = breakeven_bandwidth(per_token, prefill_rate)
    assert np.isclose(star, 0.8192e9)                 # 0.82 GB/s, about 6.6 Gbit/s

    n = 8_000                                         # an 8,000-token prefix is 1.05 GB of KV
    recompute = kv_recompute_seconds(n, prefill_rate)
    assert np.isclose(recompute, 1.28)
    host_ram = kv_load_seconds(n, per_token, 20e9)    # host memory to device
    nvme = kv_load_seconds(n, per_token, 3e9)         # local solid-state disk
    net_100g = kv_load_seconds(n, per_token, 12.5e9)  # 100 Gbit/s link
    net_1g = kv_load_seconds(n, per_token, 0.125e9)   # 1 Gbit/s link
    assert host_ram < 0.06 and nvme < 0.36 and net_100g < 0.09
    assert net_1g > 6 * recompute                     # slower than starting over

    # A short prefix from a remote store with 50 ms of fixed delay: recomputing wins.
    assert kv_load_seconds(200, per_token, 1.25e9, fixed_s=0.05) > kv_recompute_seconds(200, prefill_rate)

    # Without grouped-query attention the cache is 4x larger, and a 10 Gbit/s link no longer keeps up.
    assert breakeven_bandwidth(4 * per_token, prefill_rate) > 1.25e9
```

Two patterns follow. Larger models favor loading: weights per layer grow with the square of the model width while KV bytes per layer grow linearly, so prefill slows down faster than the cache grows. Short prefixes favor recomputing, because the fixed delay dominates. The same arithmetic prices the hand-off in [disaggregated serving](#disaggregated-prefill-and-decode): the 1.05 GB above crosses a 100 Gbit/s link in about 84 ms, after a prefill of 1.28 s.

**Cache-aware routing.** With several replicas, a device-level cache helps only if the request lands on the replica that holds it. Round-robin routing sends a conversation's turns to different replicas and misses every time. A cache-aware router keeps an approximate record of which prefixes each replica has served, sends a request to the replica with the longest match, and falls back to the least loaded replica when loads drift too far apart. That fallback matters: pure affinity lets one popular prefix overload a single replica. A shared remote tier loosens the coupling, since any replica can load the prefix at the price computed above.

**The cost.** Stored KV is large: a gigabyte for one 8,000-token prefix here, so a tier fills quickly and needs its own eviction policy. Writes compete for the same links as reads. Entries are valid only for the exact model version, precision and adapter that produced them, so the cache must be dropped on a rollout. And a store shared across tenants widens the [timing side channel](./paged-attention-and-vllm#prefix-caching) noted for prefix caches.

## Observability

A service you cannot see into cannot be operated. LLM services need the usual signals plus several that are specific to token generation.

### What to measure

| Layer | Signals |
|---|---|
| Request | TTFT, TPOT, inter-token latency tail, end-to-end latency, all as percentiles. Prompt and output token counts. Finish reason. Error rate by type |
| Scheduler | Requests running and waiting. Queue wait time. Preemptions. Rejections from admission control |
| Memory | KV cache utilization. Prefix cache hit rate. Device memory in use |
| Engine | Batch size per step. Step duration. Tokens generated per second. Speculative acceptance rate if used |
| Hardware | Device utilization, temperature, power, memory errors |
| Quality | Output length distribution. Rate of each finish reason. Scores on a fixed set of canary prompts |

Three of these deserve emphasis because they are the earliest warnings.

- **Queue depth and queue wait.** A queue that grows steadily means arrivals exceed capacity. Latency will follow within seconds.
- **KV cache utilization.** At the ceiling, the engine starts preempting or refusing. See [Paged attention and vLLM](./paged-attention-and-vllm).
- **Finish reasons.** Each response ends for a reason: a natural stop, the length limit, a stop string, an error, a cancel. A jump in the share ending on the length limit means runaway or truncated generations, which no latency chart will show.

Device utilization is conspicuously not on the emphasis list. As [Prefill, decode and the KV cache](./prefill-and-decode) explained, a device can report full utilization while most of its arithmetic is idle. It tells you the device is doing something, not that it is near capacity.

### Detecting trouble from the signals

The functions below are deliberately simple versions of three checks worth automating.

```python
import numpy as np


def queue_is_growing(queue_depths, min_slope=0.5):
    """Fit a line to recent queue depth samples. A sustained positive slope means overload."""
    t = np.arange(len(queue_depths))
    slope = np.polyfit(t, queue_depths, 1)[0]
    return slope > min_slope


def length_limit_share(finish_reasons):
    return sum(r == "length" for r in finish_reasons) / len(finish_reasons)


def slo_burn_rate(bad, total, slo_target=0.99):
    """How fast the error budget is being spent. 1.0 means exactly on budget."""
    allowed = 1 - slo_target
    return (bad / total) / allowed


def test_signal_checks():
    rng = np.random.default_rng(0)
    steady = 5 + rng.integers(-2, 3, size=60)                 # noise around 5 waiting requests
    overloaded = 5 + 2 * np.arange(60) + rng.integers(-2, 3, size=60)
    assert not queue_is_growing(steady)
    assert queue_is_growing(overloaded)

    normal = ["stop"] * 95 + ["length"] * 5
    broken = ["stop"] * 40 + ["length"] * 60                  # say, after a bad chat template deploy
    assert length_limit_share(normal) == 0.05
    assert length_limit_share(broken) > 10 * length_limit_share(normal)

    # 99% of requests should meet the TTFT target. 400 of 10,000 missed: budget burning 4x too fast.
    assert np.isclose(slo_burn_rate(400, 10_000), 4.0)
```

### Tracing and logs

A trace for one request should have spans for gateway, queue wait, prefill and decode, with token counts attached. That turns "this request was slow" into "it waited 3 seconds in the queue" or "its prefill was 40,000 tokens".

Logging needs restraint. Prompts and outputs contain user data. Log metadata (token counts, timings, model version, finish reason) by default, and treat full text as sensitive data with access control and retention limits.

### Watching quality

Latency metrics cannot tell you whether the answers are still good. Quality regressions come from changes that leave the service fast and error-free: a new quantization, a chat template edit, a tokenizer version, a different sampling default. The defenses are a fixed set of canary prompts with known expected properties that runs on every deploy and on a schedule, sampled online evaluation, and watching the cheap proxies in the table above. Evaluation methods are in [Evaluation and RAG](../llms/evaluation-and-rag).

## Failure modes

LLM services fail in the ways all services fail and in several ways of their own.

### Resource failures

| Symptom | Likely cause | Mitigation |
|---|---|---|
| Out-of-memory crash under load | KV cache plus activations exceed device memory, often from a few very long contexts | Cap context and output length. Reserve headroom. Limit the engine's memory fraction |
| Throughput drops, preemption count rises | KV pool exhausted, sequences evicted and recomputed | Lower concurrency limit. Add replicas. Shorten limits on long requests |
| TTFT climbs steadily, queue grows | Arrival rate above capacity | Admission control, autoscaling, shedding low-priority traffic |
| Stutter in streams with normal averages | Long prefills interleaved with decode | Chunked prefill, token budget per step, separate prefill capacity |
| Slow first requests after a deploy or scale-up | Cold start: weights loading, caches empty | Readiness checks that wait for the model. Pre-warm. Keep minimum replicas |

### Generation failures

- **Runaway generation.** The model never emits its end token and runs to the length limit, holding a slot and KV memory the whole time. Causes include a wrong chat template, a missing stop sequence, or a degenerate repetition loop. Always set a maximum output length, and watch the length-limit share.
- **Template and tokenizer mismatch.** The server renders messages with a template different from the one the model was trained on. Nothing errors. Quality quietly drops and stop conditions misfire. Pin the template and tokenizer with the model version.
- **Silent quality regression.** After a change of quantization, engine version or sampling defaults. Catch it with canary prompts before rollout.
- **Structured output failures.** Without constrained decoding, some share of "JSON" responses will not parse. With it, a response cut off by the length limit is still invalid.
- **Nondeterminism.** The same request can give slightly different results depending on what else was in the batch, because floating point kernels are not bit-identical across batch shapes. Do not build tests that require exact output equality from a batched server.

### Lifecycle failures

- **Leaked work after disconnect.** A client goes away mid-stream. If cancellation does not reach the engine, the request keeps generating to the length limit for nobody. Propagate cancellation end to end.
- **Hung streams.** The connection is open and no tokens arrive. Use per-token timeouts on the client and watchdogs on the server.
- **Unsafe shutdown.** Killing a replica drops every in-flight stream. Drain first: stop admitting, let running requests finish within a deadline, then exit.
- **Hardware faults.** Accelerators fail: memory errors, overheating and throttling, driver faults, a device dropping off the bus. Health checks should run a real small inference, not only check that the process is alive.

### Overload and retries

The most dangerous failure is the one the system inflicts on itself. When a service is over capacity, some requests fail or time out. If every client retries immediately, the failures create **more** load, which creates more failures. A brief overload becomes a sustained outage. This is a retry storm, a form of metastable failure.

A small fixed-point model shows the amplification. Requests that exceed capacity fail, and each failure is retried up to a limit.

```python
def offered_load(demand, capacity, max_retries, retry_budget=None, iterations=200):
    """Steady-state requests per second hitting the service, including retries.

    retry_budget: if set, retries may add at most this fraction on top of first attempts.
    """
    load = demand
    for _ in range(iterations):
        fail = max(0.0, 1 - capacity / load)                       # fraction of attempts that fail
        attempts_per_request = sum(fail ** k for k in range(max_retries + 1))
        if retry_budget is not None:
            attempts_per_request = min(attempts_per_request, 1 + retry_budget)
        load = 0.5 * load + 0.5 * demand * attempts_per_request    # damped update toward the fixed point
    return load


def test_retry_storm():
    capacity = 100.0
    assert offered_load(90, capacity, max_retries=3) == 90         # under capacity: retries never fire
    storm = offered_load(120, capacity, max_retries=3)
    assert storm > 2 * 120                                         # 20% over capacity becomes 2.3x the demand
    assert np.isclose(offered_load(120, capacity, 3, retry_budget=0.1), 132)   # a budget bounds the damage
```

In this model, demand 20% above capacity with three naive retries settles at about 277 requests per second against a capacity of 100. With retries limited to 10% of traffic it settles at 132. The defenses are standard and worth having before the first incident: exponential backoff with jitter, retry budgets, deadlines propagated with the request so that expired work is dropped, and fast rejection at the server so clients learn quickly. They are covered in general form in [System design fundamentals](../system-design/fundamentals).

LLM services are especially prone to this because requests are long and expensive. A request that times out at 30 seconds has consumed 30 seconds of a slot before failing, and its retry starts over from the first token.

## Rolling out changes

Most incidents follow a change. Changes to an LLM service include new weights, a new quantization, an engine upgrade, a template edit and sampling defaults, and any of them can alter outputs. Safe practice:

- **Version everything together**: weights, tokenizer, chat template, quantization, engine version and default sampling parameters are one artifact.
- **Canary**: send a small share of traffic to the new version and compare latency, finish reasons and quality proxies before widening.
- **Shadow**: replay production requests against the new version without returning its answers, and compare offline.
- **Keep rollback fast**: the previous version's replicas should be restartable in the time it takes to load weights.

The general mechanics of canaries, rollbacks and Kubernetes rolling updates are in [Deploying software](../system-design/deploying-software#deploy-strategies-and-rollbacks).

## Common traps

- **Choosing an engine from someone else's benchmark.** Workload shape changes the ranking.
- **Treating feature lists as stable.** The projects converge and change quickly.
- **Alerting on device utilization.** It does not track capacity.
- **Health checks that only test the process.** A replica can be alive and unable to generate.
- **No maximum output length.** One runaway request holds resources until something else kills it.
- **Monitoring speed but not quality.** The fastest regression to ship is one that makes answers worse without any error.
- **Unbounded client retries.** They turn a blip into an outage.
- **Logging full prompts by default.** They contain user data.
- **Copying launch flags from a tutorial.** Context length, memory fraction and concurrency caps decide capacity. Work out the KV budget for your model and traffic instead.
- **Assuming a stored KV cache always beats recomputing.** Below the break-even bandwidth, or for short prefixes behind a fixed lookup delay, the GPU recomputes faster than the tier can deliver. The same test decides whether splitting prefill from decode pays.
- **Merging adapters, or giving each one a replica, in a multi-tenant service.** Every merged copy is a whole model that cannot share a batch with the others. Keep one base model and apply adapters per request, and remember that cached prefixes belong to one adapter.

## Explain it simply

A serving framework is the kitchen built around a chef. The chef (the model) is the same in every kitchen, but kitchens are laid out for different jobs. One is built to serve a huge dining room quickly. One is built for orders that all start with the same base and differ at the end. One is custom-fitted to a single brand of oven and very fast on it. One is a camp stove you can carry anywhere. None is best in general. You pick by what you are cooking, what equipment you own, and how many people you are feeding, and then you time a real dinner service to be sure.

Running the kitchen is a separate skill. You watch how long the line at the door is, whether the counters are full, and whether dishes are going out complete. And you plan for bad nights: when the room is over capacity, it is better to turn some people away at the door than to let everyone wait an hour and then order twice.

## Practice questions

1. Name the layers that every LLM serving framework contains.
2. For each of vLLM, SGLang, TGI, TensorRT-LLM and llama.cpp, state its design center in one sentence.
3. What does ahead-of-time compilation buy, and what does it cost?
4. Why is choosing a framework from a published benchmark unreliable? What should you do instead?
5. Which three signals give the earliest warning of trouble, and what does each indicate?
6. Why is device utilization a poor capacity signal for LLM serving?
7. The share of responses ending on the length limit jumps from 4% to 55% right after a deploy. Latency per token is unchanged. What probably happened?
8. Explain how client retries can turn a short overload into a sustained outage, and name three defenses.
9. Why should a test suite not require bit-identical outputs from a batched inference server, even at temperature 0?
10. What should be versioned together as one deployable artifact, and why?
11. A model's KV cache costs 128 KiB per token and 40 GiB of device memory is left for it. How many requests averaging 2,500 live tokens fit if memory is allocated as tokens arrive? How many if every request is charged a full 8,192-token context?
12. A llama.cpp server is started with a 32,768-token context and 8 parallel slots. A user sends a 6,000-token document to summarize. What happens, and what are two fixes?
13. A fleet splits prefill and decode into separate pools. Which latency metric of which requests improves, what new cost appears, and under what traffic would you keep the phases together?
14. Why does a CUDA graph speed up decode steps at small batch sizes, and why do engines capture several graphs instead of one?
15. A model's KV cache costs 512 KiB per token and its prefill runs at 5,000 tokens per second. What is the slowest storage tier, in GB/s, from which loading a cached prefix beats recomputing it? Would a 10 Gbit/s network store qualify?

::: details Answers
1. An API frontend, a scheduler, a KV memory manager, an execution backend, a sampler with output control, and an operations surface (metrics, tracing, health, model loading).
2. vLLM: general high-throughput serving built around paged KV memory. SGLang: prefix-heavy and structured workloads, with radix-tree prefix reuse. TGI: a production service around Hugging Face Hub models with operations features built in. TensorRT-LLM: peak performance on NVIDIA hardware via compiled engines. llama.cpp: portable, low-footprint inference on CPUs and consumer devices.
3. It buys a binary tuned for a specific model, precision and device. It costs a build step and flexibility: changing any of those means rebuilding, and engines do not move between device types.
4. Performance depends on model, hardware, precision, length distributions, arrival pattern and SLOs, and published numbers reflect the publisher's chosen conditions. Narrow the choice by constraints, then replay your own traffic open-loop and compare goodput under your SLOs, checking output quality.
5. Queue depth or wait (growing means arrivals exceed capacity), KV cache utilization (near the ceiling means preemptions or refusals are imminent), and finish reasons (a rise in length-limit endings means runaway or truncated generations).
6. A bandwidth-bound decode loop keeps the device busy while most arithmetic capacity is idle, so utilization reads high far below real capacity. It does not rise meaningfully as batch size grows toward the true limit.
7. Generations are no longer stopping naturally. A likely cause is a changed chat template, tokenizer or stop sequence, so the model's end token is not produced or not recognized. Each such request also holds a slot far longer, so capacity falls.
8. Over capacity, some requests fail. Immediate retries add load, which raises the failure rate, which adds more retries, and the load can settle far above the original demand even after the trigger is gone. Defenses: exponential backoff with jitter, retry budgets, propagated deadlines, and fast rejection through admission control.
9. Floating point results depend on kernel and batch shape, so logits can differ in the last bits depending on what else is in the batch. Near-ties in the argmax can then resolve differently and the outputs diverge.
10. Weights, tokenizer, chat template, quantization, engine version and default sampling parameters. Each affects outputs, and a mismatch between any two (for example a template from a different model) degrades quality without raising an error.
11. 128 KiB per token means 8,192 tokens per GiB, so 40 GiB holds 327,680 tokens. Allocated as they arrive: $327{,}680 / 2{,}500 \approx 131$ requests. Charged the full context: $327{,}680 / 8{,}192 = 40$ requests.
12. Each slot gets $32{,}768 / 8 = 4{,}096$ tokens, so the document does not fit in a slot and the request fails or is truncated, even though the server's total context is far larger. Fixes: fewer parallel slots (for example 4 slots of 8,192 tokens), or a larger total context if memory allows.
13. Inter-token latency of streams that are already decoding improves most, because no long prompt is ever inserted into their batch. TTFT becomes more predictable because prompts do not queue behind decode work. The new cost is copying each request's KV cache from a prefill worker to a decode worker (about prompt tokens times KV bytes per token), plus a second pool to size and operate. Keep the phases together when prompts are short or mostly prefix-cache hits, when the fleet is too small to split without stranding capacity, or when the link between pools is slow relative to the KV sizes.
14. At small batch sizes each kernel is tiny, so the time to launch thousands of kernels from the CPU exceeds the time the device spends running them. A graph replays the whole recorded sequence with one submission. A graph fixes tensor shapes, including batch size, and continuous batching changes the batch size every step, so engines capture a set of sizes and pad each batch up to the nearest one. Each extra graph costs startup time and memory.
15. Break-even bandwidth is bytes per token times prefill rate: $512 \times 1024 \times 5{,}000 = 2.62 \times 10^{9}$ bytes per second, about 2.6 GB/s. A 10 Gbit/s link carries 1.25 GB/s, which is below that, so recomputing on the GPU is faster than loading from that store at any prefix length.
:::

## Further reading

- vLLM documentation (Apache 2.0): https://docs.vllm.ai/ and the paper, Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention" (SOSP 2023): https://arxiv.org/abs/2309.06180
- SGLang documentation (Apache 2.0): https://docs.sglang.io/ and the paper, Zheng et al., "SGLang: Efficient Execution of Structured Language Model Programs" (2023): https://arxiv.org/abs/2312.07104
- Hugging Face Text Generation Inference documentation: https://huggingface.co/docs/text-generation-inference
- TensorRT-LLM documentation and source (NVIDIA, open source): https://github.com/NVIDIA/TensorRT-LLM
- llama.cpp source and documentation (MIT): https://github.com/ggml-org/llama.cpp
- Beyer et al. (eds.), "Site Reliability Engineering" (Google), chapters on monitoring, handling overload and addressing cascading failures. Free online: https://sre.google/sre-book/table-of-contents/
- Bronson et al., "Metastable Failures in Distributed Systems" (HotOS 2021), on failures sustained by their own feedback loops such as retry storms. Free from ACM SIGOPS: https://sigops.org/s/conferences/hotos/2021/papers/hotos21-s11-bronson.pdf
- OpenTelemetry documentation, for tracing and metrics concepts: https://opentelemetry.io/docs/
- Zhong et al., "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving" (OSDI 2024), for the interference measurements and the case for separate pools. Free on arXiv: https://arxiv.org/abs/2401.09670v3
- NVIDIA Dynamo documentation, "Disaggregated serving", for how one open-source stack routes requests and moves KV caches between prefill and decode workers: https://docs.nvidia.com/dynamo/latest/design-docs/disaggregated-serving
- "Accelerating PyTorch with CUDA Graphs" (PyTorch blog), for capture, replay and the static-shape requirement: https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/
- vLLM documentation, "CUDA Graphs", for how one engine combines whole-step and piecewise capture and picks a graph per batch: https://docs.vllm.ai/en/latest/design/cuda_graphs/
- Sheng et al., "S-LoRA: Serving Thousands of Concurrent LoRA Adapters" (2023), for unmerged batched adapters and adapter memory management. Free on arXiv: https://arxiv.org/abs/2311.03285v3
- vLLM documentation, "LoRA Adapters", for per-request adapter selection in practice: https://docs.vllm.ai/en/stable/features/lora/
- Liu et al., "LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference" (2025), for tiered KV storage and when loading loses to prefill. Free on arXiv: https://arxiv.org/html/2510.09665v2
- SGLang documentation, "SGLang Router", for a cache-aware load-balancing policy: https://docs.sglang.ai/advanced_features/router.html
