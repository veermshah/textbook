---
title: "Parallelism strategies"
description: "Why training is distributed, how data, tensor, pipeline and expert parallelism split the work, what each communicates, and how they combine into 3D parallelism."
reviewed: "2026-12-12"
---

# Parallelism strategies

**Distributed training** spreads one model's training across many GPUs when it is too slow or too large for one. The four main strategies split different things: **data parallelism** splits the batch, **tensor parallelism** splits each layer, **pipeline parallelism** splits the stack of layers and **expert parallelism** splits mixture-of-experts layers.

## Where this fits

The chapters on single-GPU performance, starting from [GPU architecture and the memory hierarchy](../gpu-performance/gpu-architecture), are about getting the most out of one device. Large models outgrow one device in two ways: they do not fit in its memory, and they would take far too long to train on it. Distributed training is the set of techniques for spreading one training job over many GPUs and many machines.

This chapter is the map. It explains the two problems, introduces the four standard ways to split the work, and shows how they are combined. The following chapters go deep on each piece: [Data parallelism, FSDP and ZeRO](./data-parallel-and-fsdp), [Tensor and pipeline parallelism](./tensor-and-pipeline-parallelism), the communication layer in [Collectives and NCCL](./collectives-and-nccl), and what goes wrong at size in [Scaling efficiency and fault tolerance](./scaling-and-fault-tolerance). Expert parallelism is covered in full here. The models being trained are those of [Transformers in detail](../llms/transformers) and [Tokenization, pretraining and scaling](../llms/tokenization-and-pretraining).

## Two reasons to distribute

**Time.** Training cost is roughly fixed by the model and the data: a certain number of FLOPs must be performed. One GPU delivers a fixed rate. Dividing gives a duration, and for large models it is absurd.

**Memory.** Training needs the weights, their gradients, the optimizer's state and the activations saved for the backward pass, all in device memory at once. Past a certain size this exceeds any single GPU, and the job cannot run at all, at any speed.

The numbers below are illustrative, chosen to show the scale. The $6N$ FLOPs-per-token estimate and the 16 bytes per parameter of training state are explained in [Profiling ML workloads](../gpu-performance/profiling) and [Data parallelism, FSDP and ZeRO](./data-parallel-and-fsdp).

```python
def training_days(n_params, n_tokens, flops_per_s_per_gpu, n_gpus, utilization):
    """Days to train a transformer, using ~6 * params FLOPs per token."""
    total_flops = 6 * n_params * n_tokens
    rate = flops_per_s_per_gpu * n_gpus * utilization
    return total_flops / rate / 86_400

# Illustrative: 10B parameters, 1 trillion tokens, GPUs with a 312 TFLOPS peak at 40% utilization.
one_gpu = training_days(10e9, 1e12, 312e12, n_gpus=1, utilization=0.4)
many = training_days(10e9, 1e12, 312e12, n_gpus=1024, utilization=0.4)
assert 5_500 < one_gpu < 5_600          # about 15 years on one GPU
assert 5 < many < 6                     # under a week on 1,024, if efficiency holds

def training_state_gb(n_params, bytes_per_param=16):
    """Weights + gradients + Adam state under mixed precision, excluding activations."""
    return n_params * bytes_per_param / 1e9

assert training_state_gb(10e9) == 160.0  # does not fit on an 80 GB device at all
```

The phrase "if efficiency holds" is the subject of the rest of this group of chapters. Splitting work creates a need to communicate, and communication is what makes 1,024 GPUs deliver less than 1,024 times the throughput.

These two problems call for different tools. A strategy that replicates the whole model on every GPU addresses time and does nothing for memory. A strategy that splits the model addresses memory and, by itself, may not speed anything up.

## The four strategies at a glance

A training step applies a model to a batch. There are only so many things to split.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 640 300" width="640" role="img" aria-label="Four panels showing data parallelism splitting the batch, tensor parallelism splitting each layer, pipeline parallelism splitting the depth, and expert parallelism splitting the experts">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="30" width="300" height="115" rx="4"/>
    <rect x="330" y="30" width="300" height="115" rx="4"/>
    <rect x="10" y="170" width="300" height="115" rx="4"/>
    <rect x="330" y="170" width="300" height="115" rx="4"/>
    <rect x="40" y="65" width="100" height="60"/><rect x="180" y="65" width="100" height="60"/>
    <rect x="370" y="60" width="220" height="22"/><rect x="370" y="88" width="220" height="22"/><rect x="370" y="116" width="220" height="22"/>
    <path d="M480 56 L480 142" stroke-dasharray="5 4" stroke-width="2"/>
    <rect x="40" y="200" width="60" height="30"/><rect x="100" y="200" width="60" height="30"/><rect x="160" y="200" width="60" height="30"/><rect x="220" y="200" width="60" height="30"/>
    <path d="M160 194 L160 238" stroke-dasharray="5 4" stroke-width="2"/>
    <rect x="360" y="232" width="50" height="34"/><rect x="420" y="232" width="50" height="34"/><rect x="480" y="232" width="50" height="34"/><rect x="540" y="232" width="50" height="34"/>
    <rect x="440" y="196" width="80" height="20"/>
    <path d="M460 216 L385 232 M470 216 L445 232 M490 216 L505 232 M500 216 L565 232"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="160" y="50">Data: split the batch</text>
    <text x="480" y="50">Tensor: split each layer's matrices</text>
    <text x="160" y="190">Pipeline: split the depth</text>
    <text x="480" y="190">Expert: split the experts</text>
    <g font-size="12">
      <text x="90" y="92">full model</text><text x="90" y="110">batch half A</text>
      <text x="230" y="92">full model</text><text x="230" y="110">batch half B</text>
      <text x="425" y="103">GPU 0</text><text x="535" y="103">GPU 1</text>
      <text x="100" y="255">layers 1-2 on GPU 0</text><text x="225" y="255">layers 3-4 on GPU 1</text>
      <text x="480" y="210">router</text>
      <text x="385" y="254">E0</text><text x="445" y="254">E1</text><text x="505" y="254">E2</text><text x="565" y="254">E3</text>
      <text x="480" y="280">one expert per GPU</text>
    </g>
  </g>
</svg>
</div>
<figcaption>The four ways to split a training step. Data parallelism copies the model and divides the batch. The other three divide the model itself along different axes.</figcaption>
</figure>

| Strategy | What is split | What crosses between GPUs | How often |
|---|---|---|---|
| Data | the batch | gradients (or parameter shards) | once per step |
| Tensor | each weight matrix | activations inside every layer | several times per layer |
| Pipeline | the stack of layers | activations at stage boundaries | once per boundary per micro-batch |
| Expert | the experts of an MoE layer | token representations | twice per MoE layer |

### Data parallelism

Every GPU holds a complete copy of the model. The batch is divided, each GPU computes gradients on its share, the gradients are averaged, and every copy applies the same update, so the copies stay identical. Mathematically this is the same as one large batch on one device.

- **Solves**: time. Throughput grows with the number of GPUs.
- **Does not solve**: memory. In the plain form each GPU still stores everything. The sharded variants (ZeRO and FSDP) fix this by having each GPU store only a slice of the weights, gradients and optimizer state, fetching the rest when needed.
- **Communication**: one gradient exchange per step, the size of the model.
- **Limit**: adding GPUs means a larger total batch, and beyond some point larger batches stop improving convergence per sample.

### Tensor parallelism

Individual weight matrices are split across GPUs. Each GPU holds a slice of every layer and computes its part of each matrix multiplication. The partial results must be combined inside the layer.

- **Solves**: memory for weights and activations, and time for very wide layers.
- **Communication**: activation-sized tensors, a few times per layer, in both the forward and backward pass. This is by far the most communication-hungry strategy, so it is used among GPUs joined by the fastest links, normally those in the same machine.

### Pipeline parallelism

The model is cut by depth into consecutive stages, each on a different GPU. Data flows through the stages like a production line.

- **Solves**: memory. Each GPU stores only its layers.
- **Communication**: only the activations at each cut, so it tolerates slower links and is a natural fit across machines.
- **Cost**: stages sit idle while the pipeline fills and drains. These gaps are called bubbles and are reduced by splitting the batch into many micro-batches.

### Expert parallelism

This applies to mixture-of-experts models and is described in the next section.

## Expert parallelism for mixture-of-experts models

A **mixture-of-experts** (MoE) layer replaces the single feed-forward block of a transformer layer with $E$ separate feed-forward blocks, the experts, plus a small **router**. For each token the router scores the experts and sends the token to the top $k$ of them (often $k = 1$ or $2$). The outputs are combined, weighted by the router's scores.

The appeal is that parameter count and compute are decoupled. The layer has $E$ times the feed-forward parameters, but each token passes through only $k$ experts, so the FLOPs per token barely change.

This structure has an obvious way to distribute: **put different experts on different GPUs.** The steps for one MoE layer are:

1. Each GPU runs the router on its own tokens.
2. **Dispatch**: every GPU sends each of its tokens to the GPU that holds the chosen expert. Since any GPU may send to any other, this is an all-to-all exchange.
3. Each GPU runs its experts on the tokens it received.
4. **Combine**: results are sent back to where the tokens came from, a second all-to-all, and merged into the sequence.

What crosses the network is token representations, twice per MoE layer. Expert weights never move.

Router design, auxiliary-loss-free balancing and shared experts are treated as model design in [Modern LLM architectures](../llms/modern-architectures#mixture-of-experts-as-a-model-design).

### Load imbalance and capacity

Nothing forces the router to spread tokens evenly. If one expert is popular, its GPU receives more tokens than the others. That GPU needs more memory and takes longer, and since the step cannot finish until every GPU has, a single overloaded expert slows everyone.

Two standard countermeasures:

- **Expert capacity.** Give each expert a fixed buffer of $\text{capacity} = \lceil c \cdot T / E \rceil$ tokens, where $T$ is the number of tokens being routed and $c$ is the **capacity factor**. With $c = 1$ there is room only for a perfectly even split. Tokens that arrive at a full expert are dropped from that layer: they skip the expert and continue through the residual connection. A larger $c$ drops fewer tokens and costs more memory and compute for padding.
- **A load-balancing loss.** An auxiliary term in the training loss penalizes uneven routing, pushing the router toward using all experts.

Fixed capacity also keeps tensor shapes static, which keeps kernels efficient.

```python
import numpy as np

def route_tokens(expert_probs, n_tokens, capacity_factor, seed=0):
    """Top-1 routing with a per-expert capacity. Returns (tokens kept per expert, drop fraction)."""
    rng = np.random.default_rng(seed)
    n_experts = len(expert_probs)
    choice = rng.choice(n_experts, size=n_tokens, p=expert_probs)
    load = np.bincount(choice, minlength=n_experts)
    capacity = int(np.ceil(capacity_factor * n_tokens / n_experts))
    kept = np.minimum(load, capacity)
    return kept, 1.0 - kept.sum() / n_tokens

E, T = 8, 4096
balanced = np.full(E, 1 / E)

# A well-balanced router still fluctuates, so capacity factor 1.0 drops a few tokens.
_, drop_tight = route_tokens(balanced, T, capacity_factor=1.0)
assert 0.0 < drop_tight < 0.05

# A little slack absorbs the fluctuation.
_, drop_slack = route_tokens(balanced, T, capacity_factor=1.25)
assert drop_slack == 0.0

# A router that favours one expert overflows it badly, even with slack.
skewed = np.array([0.5] + [0.5 / (E - 1)] * (E - 1))
kept, drop_skewed = route_tokens(skewed, T, capacity_factor=1.25)
assert drop_skewed > 0.30
assert kept[0] == int(np.ceil(1.25 * T / E))     # the popular expert is pinned at capacity
```

The simulation shows why balance is treated as a first-class training concern for MoE models: an unbalanced router either discards a large share of tokens or, without a capacity limit, makes one GPU the bottleneck for all.

### How it combines with the others

Expert parallelism only distributes the MoE feed-forward blocks. The attention layers and everything else still need one of the other strategies. A typical arrangement uses data parallelism over the whole model and reuses the same group of GPUs as the expert-parallel group, so that the experts are spread across GPUs that would otherwise each hold a full copy.

## Putting it together: 3D parallelism

For dense models the three general strategies are combined, each used where its communication pattern fits the hardware. With data-parallel degree $d$, tensor-parallel degree $t$ and pipeline-parallel degree $p$, the job uses

$$
\text{GPUs} = d \times t \times p .
$$

Think of it from the inside out:

1. **Tensor parallelism innermost.** It communicates constantly, so the $t$ GPUs of a tensor-parallel group are the ones with the fastest connection to each other, typically all the GPUs in one server.
2. **Pipeline parallelism across servers.** Its traffic is light: one activation tensor per micro-batch per boundary. A chain of $p$ servers holds one complete copy of the model, sliced by depth and, within each slice, by width.
3. **Data parallelism outermost.** The whole $t \times p$ arrangement is replicated $d$ times, and replicas exchange gradients once per step. Each GPU only synchronizes its own piece of the model with the GPUs holding the same piece in other replicas.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 620 230" width="620" role="img" aria-label="Two data-parallel replicas, each made of two pipeline stages, each stage made of two tensor-parallel GPUs">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="20" y="40" width="270" height="150" rx="6" stroke-dasharray="6 4"/>
    <rect x="330" y="40" width="270" height="150" rx="6" stroke-dasharray="6 4"/>
    <rect x="40" y="75" width="105" height="95"/><rect x="165" y="75" width="105" height="95"/>
    <rect x="350" y="75" width="105" height="95"/><rect x="475" y="75" width="105" height="95"/>
    <rect x="52" y="105" width="38" height="50"/><rect x="96" y="105" width="38" height="50"/>
    <rect x="177" y="105" width="38" height="50"/><rect x="221" y="105" width="38" height="50"/>
    <rect x="362" y="105" width="38" height="50"/><rect x="406" y="105" width="38" height="50"/>
    <rect x="487" y="105" width="38" height="50"/><rect x="531" y="105" width="38" height="50"/>
    <path d="M145 122 L165 122 M455 122 L475 122" stroke-width="2.5"/>
    <path d="M290 115 L330 115" stroke-width="2.5" stroke-dasharray="3 3"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="155" y="60">replica 0 (data parallel)</text><text x="465" y="60">replica 1 (data parallel)</text>
    <text x="92" y="94">stage 0</text><text x="217" y="94">stage 1</text><text x="402" y="94">stage 0</text><text x="527" y="94">stage 1</text>
    <text x="71" y="134">G0</text><text x="115" y="134">G1</text><text x="196" y="134">G2</text><text x="240" y="134">G3</text>
    <text x="381" y="134">G4</text><text x="425" y="134">G5</text><text x="506" y="134">G6</text><text x="550" y="134">G7</text>
    <text x="310" y="215">d = 2 replicas, p = 2 pipeline stages, t = 2 tensor-parallel GPUs per stage: 8 GPUs</text>
  </g>
</svg>
</div>
<figcaption>3D parallelism with small degrees. Solid links between stages carry activations. The dotted link between replicas carries gradients once per step. GPUs inside a stage exchange activations within every layer.</figcaption>
</figure>

The sizing logic follows from what each axis buys:

- $t \times p$ is chosen so that one copy of the model **fits**. Model state per GPU is divided by $t \times p$.
- $d$ is chosen for **throughput**, limited by budget and by how large a batch remains useful.

A worked example with illustrative numbers:

```python
def plan_3d(n_params, gpu_mem_gb, gpus_per_node, target_gpus,
            bytes_per_param=16, usable_fraction=0.6):
    """Pick (d, t, p): fill a node with tensor parallelism, add pipeline stages until
    the model state fits in the usable share of memory, then replicate for throughput."""
    t = gpus_per_node
    budget_gb = gpu_mem_gb * usable_fraction        # leave the rest for activations
    state_gb = n_params * bytes_per_param / 1e9
    p = 1
    while state_gb / (t * p) > budget_gb:
        p += 1
    d = target_gpus // (t * p)
    return d, t, p, state_gb / (t * p)

# Illustrative: 100B parameters, 80 GB GPUs, 8 GPUs per server, about 1,000 GPUs available.
d, t, p, per_gpu = plan_3d(100e9, 80, 8, 1000)
assert (t, p) == (8, 5)                 # 1,600 GB of state / 40 GPUs = 40 GB each
assert per_gpu == 40.0
assert d == 25 and d * t * p == 1000    # 25 replicas of a 40-GPU model copy
```

Real planning has more inputs: activation memory depends on batch and sequence length, pipeline stages should hold equal work, and each axis has its own efficiency curve. The point of the sketch is the order of decisions. Sharded data parallelism (ZeRO or FSDP) is the main alternative to this recipe. It reduces per-GPU model state without splitting layers at all, and for models that fit comfortably that way it is much simpler to operate.

Very long sequences add a fourth axis, [context parallelism](./tensor-and-pipeline-parallelism#context-parallelism-for-long-sequences).

## Choosing a strategy

A practical order of escalation:

1. **The model fits on one GPU and you want speed**: data parallelism.
2. **The model's training state does not fit, but its activations for one sample do**: sharded data parallelism (FSDP or ZeRO), plus activation checkpointing if needed.
3. **Even one layer's activations or weights are too much, or communication of full parameters each step is too slow**: add tensor parallelism inside each node.
4. **The model is too deep for one node even then**: add pipeline parallelism across nodes.
5. **The model is an MoE**: place experts across the data-parallel group.

At every step, prefer the simpler option. Each additional axis adds failure modes, tuning parameters and debugging difficulty.

## Common traps

- **Expecting data parallelism to fix out-of-memory errors.** In its plain form every GPU holds the full model. Only the per-GPU batch shrinks.
- **Running tensor parallelism across slow links.** It communicates inside every layer. Across machines without very fast interconnects it can be slower than not parallelizing.
- **Too few micro-batches in a pipeline.** The idle fraction grows with the number of stages and shrinks with the number of micro-batches.
- **Ignoring MoE load balance.** One hot expert either drops many tokens or stalls the whole step.
- **Assuming linear speedup.** Communication, idle time and stragglers all take a share. Measure scaling instead of multiplying.
- **Scaling the batch without adjusting the optimizer.** More data-parallel replicas means a larger effective batch, which interacts with learning rate and warmup.

## Explain it simply

Suppose a huge cookbook has to be tested, and one cook would need years. There are a few ways to share the job. You can hire many cooks, give each a full copy of the cookbook and a different pile of test meals, and have them compare notes after every round (data parallelism). That is faster, but every cook still needs room for the whole book. If the book is too big for anyone's shelf, you can tear each page in half and have two cooks work on every recipe together, constantly passing bowls back and forth (tensor parallelism), or you can split the book by chapters and set up an assembly line where one cook does the first steps and hands the dish on (pipeline parallelism). And if the book has specialist sections, such as pastry and grilling, you can give each specialist their own station and send each dish only to the ones it needs (expert parallelism). Big kitchens use all of these at once, putting the cooks who must talk the most right next to each other.

## Practice questions

1. What are the two distinct reasons to distribute training, and which strategies address each?
2. For each of the four strategies, state what is split and what is communicated.
3. Why is plain data parallelism mathematically equivalent to training with one large batch?
4. Why is tensor parallelism usually confined to the GPUs of a single machine while pipeline parallelism spans machines?
5. In an MoE layer, why does the parameter count grow with the number of experts while the FLOPs per token stay roughly constant?
6. Describe the two all-to-all exchanges in expert parallelism. Do expert weights move?
7. With 8 experts, 4,096 tokens and capacity factor 1.25, what is each expert's capacity? What happens to a token routed to a full expert?
8. A job uses $d = 16$, $t = 8$, $p = 4$. How many GPUs is that, and by what factor is one model copy's state divided per GPU?
9. A 40-billion-parameter model needs about 16 bytes of training state per parameter. Ignoring activations, what is the minimum $t \times p$ to keep state under 40 GB per GPU?
10. Give two reasons a 1,000-GPU job does not train 1,000 times faster than a 1-GPU job.

::: details Answers
1. Time (the job would take too long) and memory (the training state does not fit). Data parallelism addresses time. Tensor, pipeline and expert parallelism, and the sharded forms of data parallelism, address memory, and can also help time.
2. Data: the batch is split, gradients are exchanged. Tensor: weight matrices are split, activations inside each layer are exchanged. Pipeline: the layer stack is split, activations at stage boundaries are passed along. Expert: MoE experts are split, token representations are dispatched and returned.
3. The gradient of a mean loss over a batch is the mean of the per-example gradients. Averaging the gradients computed on equal-sized shards gives exactly the gradient of the whole batch, and every replica applies the same update.
4. Tensor parallelism exchanges activation tensors several times in every layer, so it needs the fastest links, which are those inside a server. Pipeline parallelism sends one tensor per micro-batch across each stage boundary, which slower inter-machine links can handle.
5. There are $E$ feed-forward blocks' worth of parameters, but each token is processed by only $k$ of them, so compute scales with $k$, not $E$.
6. Dispatch: each GPU sends every token to the GPU holding its selected expert. Combine: processed tokens are sent back to their origin. Only token representations move. Expert weights stay where they are.
7. $\lceil 1.25 \times 4096 / 8 \rceil = 640$ tokens. An overflow token is dropped from that layer and passes through on the residual connection.
8. $16 \times 8 \times 4 = 512$ GPUs. Each model copy is spread over $t \times p = 32$ GPUs, so state per GPU is divided by 32.
9. $40 \times 10^9 \times 16 = 640$ GB, and $640 / 40 = 16$, so $t \times p \ge 16$.
10. Any two of: time spent communicating instead of computing, pipeline bubbles, waiting for the slowest worker, input pipeline limits, reduced benefit per sample from a very large batch, and time lost to failures and restarts.
:::

## Further reading

- Mohammad Shoeybi and coauthors, [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053). Tensor parallelism for transformer layers.
- Deepak Narayanan and coauthors, [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473). How tensor, pipeline and data parallelism are composed, with guidance on choosing the degrees.
- Yanping Huang and coauthors, [GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism](https://arxiv.org/abs/1811.06965). Pipeline parallelism with micro-batches.
- Samyam Rajbhandari, Jeff Rasley, Olatunji Ruwase and Yuxiong He, [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054). Sharded data parallelism.
- Dmitry Lepikhin and coauthors, [GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding](https://arxiv.org/abs/2006.16668). MoE transformers with expert capacity and an auxiliary balancing loss.
- William Fedus, Barret Zoph and Noam Shazeer, [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961). Top-1 routing, the capacity factor and dropped tokens.
- [PyTorch documentation: Distributed Data Parallel](https://pytorch.org/docs/stable/notes/ddp.html). The standard data-parallel implementation.
