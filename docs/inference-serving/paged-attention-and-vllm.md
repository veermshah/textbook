---
title: "Paged attention and vLLM"
description: "How block-based KV cache memory removes fragmentation, enables sharing and prefix caching, and how the vLLM engine is organized around it."
reviewed: "2026-12-12"
---

# Paged attention and vLLM

**PagedAttention** stores the KV cache in small fixed-size blocks, like pages of virtual memory, instead of one contiguous slab per request. It removes memory fragmentation and lets requests share blocks, and it is the core idea of the **vLLM** serving engine.

## Where this fits

[Prefill, decode and the KV cache](./prefill-and-decode) established that KV cache memory, not slot count, limits how many requests an accelerator can serve at once. [Continuous batching and scheduling](./batching-and-scheduling) showed an engine admitting and retiring sequences at every step. Put those together and a memory management problem appears: hundreds of sequences, each with a cache that grows by one token per step to a final size nobody knows in advance, all arriving and leaving constantly.

This is the same problem operating systems solved for process memory decades ago, and the solution is the same: **paging**. This chapter explains the problem, the paged design introduced by the vLLM paper (Kwon et al., SOSP 2023), what sharing the design makes possible (including prefix caching), and how the vLLM engine is put together. If virtual memory is unfamiliar, the idea is introduced from scratch below. The comparison of engines is in [Serving frameworks](./serving-frameworks).

## The memory problem

Deep learning frameworks want each tensor in one contiguous region of memory. A straightforward engine therefore stores each sequence's KV cache as one contiguous tensor. Since the final length is unknown, it has two bad options.

**Reserve the maximum.** Allocate room for the model's maximum length when the request is admitted. A request that ends up using 300 tokens of a 4,096-token reservation wastes 93% of its allocation. This is **internal fragmentation**: memory that is allocated but unused. There is also reservation waste while a long request is still growing into its space.

**Grow on demand.** Allocate a small tensor and reallocate a bigger one when it fills, copying the contents. This wastes time copying and creates **external fragmentation**: free memory scattered in gaps between allocations, where the total free space is large but no single gap fits the next request.

The vLLM paper measured existing systems and found that only a minority of the KV cache memory held actual token state. The rest was fragmentation and reservation. Since batch size is limited by KV memory, wasted memory is directly wasted throughput.

## Paging, from the operating system

An operating system faces the same shape of problem. Processes want what looks like one large contiguous address space, they grow unpredictably, and physical RAM is shared. The solution:

- Divide physical memory into fixed-size **pages**.
- Give each process a **page table** that maps its logical page numbers to physical pages, which can be anywhere.
- Allocate a physical page only when the process first touches it.

The process sees contiguous memory. Physical memory is used in small, interchangeable units, so any free page satisfies any request. External fragmentation disappears. Internal fragmentation is limited to the unused tail of each process's last page.

## PagedAttention

PagedAttention applies this to the KV cache.

- The KV memory pool is divided into fixed-size **blocks**. Each block holds the keys and values for a fixed number of tokens (the block size, 16 by default in vLLM), across all layers.
- Each sequence has a **block table**: a list mapping its logical blocks (tokens 0 to 15, 16 to 31, and so on) to physical block numbers.
- A physical block is allocated only when a sequence's token count crosses into a new logical block.
- The attention kernel is modified to read keys and values through the block table, so it can attend over blocks that are not adjacent in memory.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 640 230" width="640" role="img" aria-label="Two sequences with block tables pointing into a shared pool of physical blocks. Sequence A maps to physical blocks 7, 1 and 3. Sequence B maps to blocks 5 and 2. Other blocks are free.">
  <defs><marker id="pa-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="20" y="40" width="50" height="26"/><rect x="70" y="40" width="50" height="26"/><rect x="120" y="40" width="50" height="26"/>
    <rect x="20" y="160" width="50" height="26"/><rect x="70" y="160" width="50" height="26"/>
    <rect x="300" y="90" width="40" height="40"/><rect x="340" y="90" width="40" height="40"/>
    <rect x="380" y="90" width="40" height="40"/><rect x="420" y="90" width="40" height="40"/>
    <rect x="460" y="90" width="40" height="40"/><rect x="500" y="90" width="40" height="40"/>
    <rect x="540" y="90" width="40" height="40"/><rect x="580" y="90" width="40" height="40"/>
    <path d="M45 66 C45 150 590 30 600 88" marker-end="url(#pa-arr)"/>
    <path d="M95 66 C120 90 300 60 358 88" marker-end="url(#pa-arr)"/>
    <path d="M145 66 C200 80 400 60 438 88" marker-end="url(#pa-arr)"/>
    <path d="M45 160 C100 120 480 170 520 132" marker-end="url(#pa-arr)"/>
    <path d="M95 160 C150 140 350 170 398 132" marker-end="url(#pa-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="95" y="28">Sequence A block table</text>
    <text x="45" y="58">7</text><text x="95" y="58">1</text><text x="145" y="58">3</text>
    <text x="70" y="208">Sequence B block table</text>
    <text x="45" y="178">5</text><text x="95" y="178">2</text>
    <text x="460" y="150" font-size="12">physical KV blocks 0 to 7</text>
    <text x="320" y="115" font-size="12">free</text><text x="360" y="115">A</text><text x="400" y="115">B</text><text x="440" y="115">A</text>
    <text x="480" y="115" font-size="12">free</text><text x="520" y="115">B</text><text x="560" y="115" font-size="12">free</text><text x="600" y="115">A</text>
  </g>
</svg>
</div>
<figcaption>Each sequence sees a contiguous cache through its block table. Physically, its blocks are scattered wherever space was free, and any free block can serve any sequence.</figcaption>
</figure>

What this buys:

- **No external fragmentation.** All blocks are the same size, so there are no unusable gaps.
- **Bounded internal fragmentation.** A sequence wastes at most one partly filled block: fewer than 16 token slots, against thousands under maximum-length reservation.
- **No reservation.** Memory is committed as tokens are generated, so the engine can admit requests based on what they use now.
- **Cheap sharing.** Two block tables can point to the same physical block. This is the foundation for the next two sections.

The cost is an extra indirection in the attention kernel and the need for a custom kernel at all. The paper reports that the lookup overhead is small next to the gain in batch size.

### A block allocator you can run

The allocator below manages block numbers and reference counts. It stores no tensors: the point is the bookkeeping.

```python
from collections import OrderedDict
import random


class BlockAllocator:
    """Fixed-size KV blocks with reference counts."""

    def __init__(self, num_blocks, block_size=16):
        self.block_size = block_size
        self.free = list(range(num_blocks - 1, -1, -1))    # stack of free physical blocks
        self.refcount = [0] * num_blocks
        self.copies = 0                                    # copy-on-write events

    def alloc(self):
        if not self.free:
            raise MemoryError("out of KV blocks")
        block = self.free.pop()
        self.refcount[block] = 1
        return block

    def share(self, block):
        self.refcount[block] += 1

    def release(self, block):
        self.refcount[block] -= 1
        if self.refcount[block] == 0:
            self.free.append(block)


class PagedSequence:
    def __init__(self, allocator):
        self.alloc = allocator
        self.table = []          # logical block index -> physical block
        self.length = 0          # tokens stored

    def append_token(self):
        a = self.alloc
        if self.length % a.block_size == 0:
            self.table.append(a.alloc())                   # crossed into a new logical block
        elif a.refcount[self.table[-1]] > 1:
            # The last block is shared and we are about to write into it: copy on write.
            shared = self.table[-1]
            self.table[-1] = a.alloc()
            a.release(shared)
            a.copies += 1
        self.length += 1

    def fork(self):
        """A second sequence with the same history, sharing every block."""
        child = PagedSequence(self.alloc)
        child.table = list(self.table)
        child.length = self.length
        for block in self.table:
            self.alloc.share(block)
        return child

    def free(self):
        for block in self.table:
            self.alloc.release(block)
        self.table, self.length = [], 0


def test_allocation_on_demand():
    pool = BlockAllocator(num_blocks=8, block_size=16)
    seq = PagedSequence(pool)
    for _ in range(33):
        seq.append_token()
    assert len(seq.table) == 3                 # 33 tokens need ceil(33 / 16) = 3 blocks
    assert len(pool.free) == 5
    wasted_slots = len(seq.table) * 16 - seq.length
    assert wasted_slots == 15                  # always under one block
    seq.free()
    assert len(pool.free) == 8
```

### How much capacity fragmentation costs

Compare two admission rules on the same memory and the same requests. The contiguous engine must reserve the maximum length for every request. The paged engine commits blocks as tokens arrive. Each request's true final length is random and usually far below the maximum.

```python
def concurrent_capacity(total_token_slots, max_len, lengths, block_size=16, paged=True):
    """How many of the given requests fit in memory at their final lengths."""
    used = admitted = 0
    for n in lengths:
        need = -(-n // block_size) * block_size if paged else max_len
        if used + need > total_token_slots:
            break
        used += need
        admitted += 1
    return admitted


def test_paging_capacity():
    rng = random.Random(0)
    lengths = [min(2048, int(rng.expovariate(1 / 300)) + 20) for _ in range(1000)]
    contiguous = concurrent_capacity(40_000, 2048, lengths, paged=False)
    paged = concurrent_capacity(40_000, 2048, lengths, paged=True)
    assert contiguous == 19                    # 40,000 // 2,048
    assert paged > 5 * contiguous              # many more sequences in the same memory
```

In this toy workload (mean length near 320 tokens against a 2,048-token maximum) the paged pool holds more than five times as many sequences. The ratio is specific to these made-up lengths. The direction is not: the further typical lengths fall below the maximum, the more a reservation-based design wastes.

On-demand allocation has one hazard. The engine can admit more sequences than will fit once they all grow. When the pool runs out mid-generation, some sequence must be **preempted**: its blocks are freed (or swapped to host memory) and it resumes later. vLLM evicts whole sequences, never individual blocks, because a sequence needs all of its blocks to compute its next token.

## Sharing blocks

### Copy-on-write

Several workloads produce sequences with identical histories:

- **Parallel sampling.** One prompt, `n` independent completions.
- **Beam search.** Candidates share a common prefix and diverge at the end.
- **Speculative branches** in tree-structured decoding ([Speculative decoding in practice](./speculative-decoding)).

Without sharing, the prompt's cache is duplicated per sample. With block tables, each sample's table points to the same physical prompt blocks and a **reference count** tracks how many tables use each block.

Full blocks are read-only forever, so sharing them is safe. The one difficulty is the last, partly filled block: two sequences both want to write their next token into it. The rule is **copy-on-write**, as with forked processes in an operating system. A sequence about to write into a block with a reference count above 1 first copies it into a fresh block, drops its reference to the shared one, and writes into its private copy.

```python
def test_fork_and_copy_on_write():
    pool = BlockAllocator(num_blocks=16, block_size=16)
    parent = PagedSequence(pool)
    for _ in range(40):                         # a 40-token prompt: 2 full blocks + 8 tokens
        parent.append_token()
    assert len(pool.free) == 13

    samples = [parent.fork() for _ in range(3)]  # parallel sampling: 4 sequences, no new memory
    assert len(pool.free) == 13
    assert pool.refcount[parent.table[0]] == 4

    for s in samples:
        s.append_token()                         # each writes into the shared partial block
    assert pool.copies == 3                      # each sample copied that one block
    assert len(pool.free) == 10
    # The two full prompt blocks are still shared by all four sequences.
    assert pool.refcount[parent.table[0]] == pool.refcount[parent.table[1]] == 4
    # Without sharing, 4 sequences of 41 tokens would need 4 * 3 = 12 blocks. Here: 6.
    assert 16 - len(pool.free) == 6
```

### Prefix caching

Sharing within one request generalizes to sharing **across requests**. The property that makes it sound comes from causal attention:

> The keys and values at position $i$ depend only on tokens $0..i$.

So two requests whose token sequences agree on the first $k$ tokens have identical KV entries for those $k$ positions, whatever comes after. If the first request's blocks are still in memory, the second can point its block table at them and run prefill only on the tokens after the shared prefix.

Shared prefixes are everywhere in real traffic:

- the same system prompt on every request to an application,
- few-shot examples and tool definitions,
- a long document that a user asks several questions about,
- a chat or agent conversation, where each turn's prompt is the previous prompt plus the previous answer plus a little more.

The benefit is large because it removes prefill work. For a 10,000-token document followed by a 50-token question, a cache hit turns a 10,050-token prefill into a 50-token one, and TTFT drops accordingly.

**Finding matches.** The engine needs to find reusable blocks for an incoming prompt quickly. Two designs are common:

- **Hash chains over blocks.** Give each full block a hash of its own tokens combined with the hash of the block before it. Equal hash means equal entire prefix up to and including that block. A dictionary maps hashes to physical blocks. vLLM's automatic prefix caching works this way.
- **A radix tree over token sequences.** Store cached sequences in a tree whose edges are runs of tokens, and walk it to find the longest cached prefix. SGLang's RadixAttention does this.

**Eviction.** Cached blocks that no running sequence references are kept as long as memory allows and reclaimed in least-recently-used order when the allocator needs space.

```python
class PrefixCachingPool:
    """Block-level prefix cache using a hash chain. Only full blocks are cached."""

    def __init__(self, num_blocks, block_size=16):
        self.block_size = block_size
        self.free = list(range(num_blocks - 1, -1, -1))
        self.refcount = [0] * num_blocks
        self.by_hash = {}                 # chain hash -> physical block
        self.hash_of = {}                 # physical block -> chain hash
        self.idle = OrderedDict()         # cached blocks with refcount 0, oldest first

    def _take_block(self):
        if self.free:
            return self.free.pop()
        if not self.idle:
            raise MemoryError("out of KV blocks")
        block, _ = self.idle.popitem(last=False)          # evict the least recently used
        del self.by_hash[self.hash_of.pop(block)]
        return block

    def admit(self, tokens):
        """Build a block table for a prompt. Returns (table, tokens_to_prefill)."""
        table, parent, reused = [], None, 0
        still_matching = True
        for start in range(0, len(tokens), self.block_size):
            chunk = tuple(tokens[start:start + self.block_size])
            full = len(chunk) == self.block_size
            h = hash((parent, chunk)) if full else None
            if still_matching and full and h in self.by_hash:
                block = self.by_hash[h]                    # cache hit: reuse the block
                self.idle.pop(block, None)
                self.refcount[block] += 1
                reused += self.block_size
            else:
                still_matching = False                     # after the first miss, compute the rest
                block = self._take_block()
                self.refcount[block] = 1
                if full:
                    self.by_hash[h], self.hash_of[block] = block, h
            table.append(block)
            parent = h
        return table, len(tokens) - reused

    def release(self, table):
        for block in table:
            self.refcount[block] -= 1
            if self.refcount[block] == 0:
                if block in self.hash_of:
                    self.idle[block] = True                # keep it around for future hits
                else:
                    self.free.append(block)


def test_prefix_cache():
    pool = PrefixCachingPool(num_blocks=64)
    system_prompt = list(range(1000, 1100))                # 100 shared tokens
    first = system_prompt + [1, 2, 3, 4, 5]
    second = system_prompt + [9, 8, 7]

    table1, prefill1 = pool.admit(first)
    assert prefill1 == 105                                 # cold: everything is computed
    table2, prefill2 = pool.admit(second)
    assert prefill2 == 103 - 96                            # 6 full blocks (96 tokens) reused
    assert table1[:6] == table2[:6] and table1[6] != table2[6]

    pool.release(table1)
    pool.release(table2)
    _, prefill3 = pool.admit(first)                        # both finished, cache still warm
    assert prefill3 == 105 - 96

    # A prompt that differs in its first token shares nothing, even if the rest is identical.
    _, prefill4 = pool.admit([0] + first[1:])
    assert prefill4 == 105
```

The last assertion is the practical lesson for prompt design: **a cache hit needs an exact token-level prefix match from position 0**. Put stable content first (system prompt, tool definitions, documents) and variable content last (the user's question). A timestamp or request id at the top of the prompt defeats the cache for everything after it.

Hosted model providers expose the same mechanism as **prompt caching**, usually billing cached prompt tokens at a lower rate. The match rules, minimum cacheable lengths and cache lifetimes differ by provider, so check their documentation.

**Isolation.** A shared cache is a shared resource. A cache hit is observably faster than a miss, so if tenants share a cache, one tenant can probe whether another has recently sent a particular prefix by timing requests. Multi-tenant systems scope prefix caches per tenant or per organization for this reason.

Evicted blocks can be tiered to slower storage instead of dropped; see [KV cache offload and reuse](./serving-frameworks#kv-cache-offload-and-reuse).

## The vLLM engine

vLLM is the open-source engine that came out of the PagedAttention paper. Its design is easiest to understand as the consequences of the ideas so far.

| Component | Responsibility |
|---|---|
| API server | An OpenAI-compatible HTTP frontend. Parses requests, applies chat templates, streams results |
| Engine loop | Runs the iteration loop of [continuous batching](./batching-and-scheduling): schedule, execute one step, process outputs |
| Scheduler | Holds waiting and running queues. Each step, decides which sequences run, within a token budget and the KV block budget. Chooses preemption victims when blocks run out |
| KV cache manager | Owns the block pool and the per-sequence block tables. Allocates, shares (reference counts, copy-on-write, prefix hashes) and frees blocks |
| Model executor | Runs the forward pass on one or more accelerators with paged attention kernels, then sampling. Workers on different devices share one view of the block tables |

One iteration of the engine loop:

1. The scheduler picks the sequences for this step and asks the cache manager for any new blocks they need.
2. If blocks run out, the scheduler preempts sequences (latest arrivals first under the default first-come-first-served policy) and retries.
3. The executor receives the token ids and block tables, runs the forward pass, and samples one token per sequence.
4. Outputs are detokenized incrementally and streamed. Finished sequences release their blocks.

The same structure hosts the other techniques in this part: chunked prefill is a scheduler policy, prefix caching lives in the cache manager, [quantized](./quantization) weights are loaded by the executor, and [speculative decoding](./speculative-decoding) wraps the execute step. Specific options and defaults change between releases, so treat the project documentation as the reference for current behavior.

## Common traps

- **Thinking paging makes attention faster.** It makes memory use efficient, which permits bigger batches. The attention kernel itself pays a small indirection cost.
- **Choosing a huge block size.** Bigger blocks mean more waste in each sequence's last block and coarser sharing. Tiny blocks mean large block tables and more lookups.
- **Expecting prefix cache hits on "similar" prompts.** The match is exact, on tokens, from the first token. Reordered tools, a changed date, or a different chat template all miss.
- **Forgetting that the cache competes with running requests.** Idle cached blocks are evicted when memory is tight, so hit rates fall exactly when load is highest.
- **Sharing a prefix cache across trust boundaries.** Timing differences can leak whether a prefix was recently used.
- **Treating on-demand allocation as free capacity.** Admitting more than will fit leads to preemptions, which cost recomputation or swap time.

## Explain it simply

Imagine a restaurant that seats each party at one long table and has to guess the party's final size when they walk in. To be safe it reserves forty chairs for everyone, so a party of three blocks thirty-seven empty chairs and the restaurant looks full when it is mostly empty. Paging replaces the long tables with small four-seat tables scattered around the room, plus a host who keeps a list of which tables belong to which party. A party gets another table only when more guests actually show up. Nothing is reserved, and any free table works for anyone.

The host's list also allows sharing. If ten parties all want to start with the same appetizer platter, the kitchen makes it once and every list points to it. That is prefix caching: when many requests start with the same text, the model's notes on that text are computed once and reused, as long as the beginnings match exactly.

## Practice questions

1. Define internal and external fragmentation in the context of KV cache memory, and say which allocation strategy causes each.
2. What is a block table, and what does the attention kernel do differently under PagedAttention?
3. With a block size of 16, how many blocks does a 1,000-token sequence use, and how many token slots are wasted?
4. A prompt of 70 tokens is used for parallel sampling with `n = 5` and each sample generates 30 tokens. With block size 16, how many blocks are used with sharing, and how many without?
5. State the property of causal attention that makes prefix caching correct.
6. In a hash-chain prefix cache, why does each block's hash include the previous block's hash and not only its own tokens?
7. An application prepends "Current time: 14:03:27" to its system prompt. What happens to its prefix cache hit rate, and how would you fix it?
8. What does vLLM do when the block pool is exhausted in the middle of generation? Why does it evict whole sequences?
9. Why might a multi-tenant provider refuse to share one prefix cache across all customers?

::: details Answers
1. Internal fragmentation is memory allocated to a sequence but not holding tokens. Reserving the maximum length up front causes it. External fragmentation is free memory split into gaps too small to use. Growing variable-size contiguous allocations on demand causes it.
2. A per-sequence list mapping logical block indices (consecutive runs of token positions) to physical block numbers in the KV pool. The kernel fetches keys and values block by block through this table, so the sequence's cache does not need to be contiguous.
3. $\lceil 1000 / 16 \rceil = 63$ blocks, holding 1,008 slots, so 8 are wasted.
4. The prompt takes 4 full blocks and 6 tokens in a fifth. With sharing: the 4 full blocks are shared. Each of the 5 samples needs its own copy of the fifth block (copy-on-write, with the original holder keeping it) and then reaches 100 tokens, which is 7 blocks in total, so 3 private blocks each. Total $4 + 5 \times 3 = 19$. Without sharing: $5 \times 7 = 35$.
5. The keys and values at position $i$ depend only on tokens $0$ through $i$, because each position attends only to itself and earlier positions. Identical prefixes therefore produce identical KV entries regardless of what follows.
6. KV entries depend on the whole prefix, not only the tokens inside the block. Two blocks with the same 16 tokens but different preceding text hold different values. Chaining the hashes makes hash equality mean the entire prefix matches.
7. The first tokens change every second, so nothing after them can match and the hit rate falls to zero. Move the timestamp to the end of the prompt (or into the user turn), or drop precision to something that changes rarely.
8. It preempts sequences (the most recently arrived first under the default policy), freeing or swapping out all their blocks, and resumes them later by recomputation or swap-in. A sequence needs every one of its blocks to compute its next token, so evicting part of a sequence frees memory without letting anything proceed.
9. Cache hits are faster than misses. A tenant could time requests to learn whether another tenant recently sent a given prefix, which leaks information about their prompts.
:::

## Further reading

- Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention" (SOSP 2023). The primary source for this chapter. Free on arXiv: https://arxiv.org/abs/2309.06180
- vLLM documentation, for current architecture, automatic prefix caching and configuration. Apache 2.0 project: https://docs.vllm.ai/
- Zheng et al., "SGLang: Efficient Execution of Structured Language Model Programs" (2023), for RadixAttention. Free on arXiv: https://arxiv.org/abs/2312.07104
- Gim et al., "Prompt Cache: Modular Attention Reuse for Low-Latency Inference" (2023), an early treatment of reusing attention states across prompts. Free on arXiv: https://arxiv.org/abs/2311.04934
- Arpaci-Dusseau and Arpaci-Dusseau, "Operating Systems: Three Easy Pieces", chapters on paging and copy-on-write. Free online: https://pages.cs.wisc.edu/~remzi/OSTEP/
