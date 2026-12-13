---
title: "A repeatable design method"
description: "Seven steps for designing any system in order: requirements, estimates, API, data model, high-level design, deep dives and trade-offs, with one short example."
seoTitle: "A repeatable system design method"
---

# A repeatable design method

A **system design method** gives a vague prompt such as "design a chat app" a fixed order of steps: requirements, estimates, API, data model, high-level design, deep dives and trade-offs. This chapter walks through those seven steps with a short example.

## Where this fits

[System design fundamentals](./fundamentals) explained the building blocks one at a time. A real design problem, at work or in an interview, arrives as one vague sentence: "build a service that lets people share text snippets." The difficulty is rarely a missing block. It is knowing where to start and in what order to decide things.

This short chapter gives one order that works for almost any system. It is the same order an engineer follows in a design document, compressed to fit a 45-minute conversation. The [worked designs](./worked-designs) all follow it, so this chapter stays brief and lets the case studies carry the detail.

## The seven steps

Each step produces the input for the next one. Requirements decide what to estimate. Estimates show which parts are hard. The API and data model pin down what the boxes must do. Only then is it worth drawing boxes.

| Step | Question it answers | Output |
|---|---|---|
| 1. Requirements | What are we building, and what are we not? | 3 to 5 features, plus targets for scale, latency, availability and consistency |
| 2. Estimates | How big is it? | Requests per second, storage, read-to-write ratio |
| 3. API | What can clients ask for? | A few endpoints with inputs and outputs |
| 4. Data model | What is stored, and how is it looked up? | Entities, keys, and the queries they must serve |
| 5. High-level design | What are the parts? | A diagram that serves every endpoint |
| 6. Deep dives | Where will this break first? | A detailed answer for the one or two hardest parts |
| 7. Trade-offs | What did we give up? | Bottlenecks, failure modes, what to monitor, what to change at 10 times the scale |

<figure>
<svg viewBox="0 0 440 100" width="440" role="img" aria-label="A bar divided into seven segments showing the time budget for each step of a 45 minute system design interview">
  <defs><marker id="ah-timeline" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="30" width="46.7" height="44" rx="4"/>
    <rect x="56.7" y="30" width="37.3" height="44" rx="4" fill="currentColor" fill-opacity="0.08"/>
    <rect x="94.0" y="30" width="37.3" height="44" rx="4"/>
    <rect x="131.3" y="30" width="46.7" height="44" rx="4" fill="currentColor" fill-opacity="0.08"/>
    <rect x="178.0" y="30" width="93.3" height="44" rx="4"/>
    <rect x="271.3" y="30" width="121.3" height="44" rx="4" fill="currentColor" fill-opacity="0.08"/>
    <rect x="392.7" y="30" width="37.3" height="44" rx="4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="33.35" y="56.5">1</text>
    <text x="75.35" y="56.5">2</text>
    <text x="112.65" y="56.5">3</text>
    <text x="154.65" y="56.5">4</text>
    <text x="224.65" y="56.5">5</text>
    <text x="331.95" y="56.5">6</text>
    <text x="411.34999999999997" y="56.5">7</text>
    <text x="10" y="92" text-anchor="middle" font-size="12">0</text>
    <text x="56.7" y="92" text-anchor="middle" font-size="12">5</text>
    <text x="94.0" y="92" text-anchor="middle" font-size="12">9</text>
    <text x="131.3" y="92" text-anchor="middle" font-size="12">13</text>
    <text x="178.0" y="92" text-anchor="middle" font-size="12">18</text>
    <text x="271.3" y="92" text-anchor="middle" font-size="12">28</text>
    <text x="392.7" y="92" text-anchor="middle" font-size="12">41</text>
    <text x="430" y="92" text-anchor="end" font-size="12">45</text>
    <text x="10" y="18" text-anchor="start" font-size="12" font-weight="600">Step number, with minutes elapsed underneath</text>
  </g>
</svg>
<figcaption>A time budget for a 45-minute round. Most of the time goes to the high-level design (5) and the deep dives (6).</figcaption>
</figure>

The time budget is a guide, not a rule. The shape matters: the first four steps are quick and take under half the time together, and the largest share goes to the deep dives, because that is where understanding shows.

### 1. Requirements

Split them in two.

**Functional requirements** are features: what a user can do. Pick the three to five that define the product and say out loud what is out of scope. A design that tries to cover everything covers nothing in depth.

**Non-functional requirements** are qualities. These decide the architecture far more than the features do:

- **Scale.** How many users, how much data?
- **Latency.** Which operations must feel instant?
- **Availability.** What happens if it is down for a minute? An hour?
- **Consistency.** May a user ever see stale data? Which data?
- **Durability.** May anything ever be lost?

The most useful single question is "is this read-heavy or write-heavy?" The answer points at the block that will matter most: caches and replicas for reads, partitioning and queues for writes.

### 2. Estimates

Use the method from [back-of-envelope estimation](./fundamentals#back-of-envelope-estimation). Compute only what could change the design, and end with a conclusion: "about 40 writes per second, so a single leader database handles writes. About 4,000 reads per second on a small hot set, so a cache will carry most of the load."

### 3. API

Write the handful of calls that implement the functional requirements. This forces precision about inputs, outputs and who is allowed to call what. It also exposes requirements that were missed. Note which calls must be [idempotent](./fundamentals#idempotency) and which lists need pagination.

### 4. Data model

List the entities, their fields, and above all **the queries**. A storage choice is justified by access patterns: lookup by which key, range scan over what, how big, how often written. From the queries, choose the store, the indexes and, if the data is large, the partition key.

### 5. High-level design

Draw the simplest set of boxes that serves every API call: clients, a load balancer, services, data stores, and any cache or queue the estimates justified. Then trace each API call through the diagram to check that it works. Start simple on purpose. A design that is correct for one machine and then scaled where the numbers demand it is easier to reason about than one that starts with twenty boxes.

### 6. Deep dives

Now find the part that breaks first and fix it properly. The estimates and non-functional requirements say where to look:

| If the system is | The hard part is usually |
|---|---|
| Read-heavy | Caching and invalidation, replicas, CDN |
| Write-heavy | Partition key, hot spots, queues, LSM-based stores |
| Fan-out heavy (feeds, notifications) | Push or pull, precomputing, a few huge accounts |
| Real-time (chat, collaboration) | Long-lived connections, ordering, presence |
| Correctness-critical (money, inventory) | Transactions, idempotency, strong consistency |
| Storage-heavy (media, logs) | Object storage, tiering, retention |

[More worked designs](./more-worked-designs) has a deep dive for each row, and [Low-level design](./low-level-design) applies the same discipline to classes.

### 7. Trade-offs

Close by naming what the design gives up. For each data store and each box, ask what happens when it fails. Say what you would measure in production, and what would have to change if the load grew tenfold. No design is free of weaknesses. A design whose weaknesses are known and chosen is a good one.

## The method on a small example

**Problem.** A service for sharing text snippets by link.

**1. Requirements.** Create a snippet and get a short link. Anyone with the link can read it. Snippets can expire. Out of scope: editing, accounts, search. Non-functional: reads should feel instant, a created snippet must never be lost, and a few seconds of delay before a new snippet is readable everywhere is acceptable.

**2. Estimates.** Assume 1 million new snippets per day at 10 KB each and 100 reads per write. Writes: $10^6 / 86{,}400 \approx 12$ per second. Reads: about 1,200 per second. Storage: $10^6 \times 10$ KB = 10 GB per day, about 3.7 TB per year. Conclusion: traffic is modest and read-heavy. The total size is the only number that grows uncomfortably, so the text belongs in cheap storage built for large blobs.

**3. API.**

```text
POST /snippets        body: text, expires_in    returns: key
GET  /snippets/{key}                             returns: text, or 404
```

**4. Data model.** One entity: `key`, `created_at`, `expires_at`, `size`, and a pointer to the text. The only query is a lookup by `key`. Small metadata rows go in a database indexed by key. The text itself goes in object storage, because it is large, immutable and never queried by content.

**5. High-level design.**

<figure>
<svg viewBox="0 0 440 300" width="440" role="img" aria-label="Client and CDN on top, a load balancer, separate write and read services, and three stores: metadata database, object store and cache">
  <defs><marker id="ah-pastebin" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="160" y="10" width="120" height="34" rx="4"/>
    <rect x="310" y="10" width="110" height="34" rx="4"/>
    <rect x="150" y="80" width="140" height="36" rx="4"/>
    <rect x="40" y="150" width="150" height="40" rx="4"/>
    <rect x="250" y="150" width="150" height="40" rx="4"/>
    <rect x="20" y="240" width="120" height="44" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="160" y="240" width="120" height="44" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="300" y="240" width="120" height="44" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <path d="M220 44 L220 78" marker-end="url(#ah-pastebin)"/>
    <path d="M280 27 L308 27" marker-end="url(#ah-pastebin)"/>
    <path d="M200 116 L120 148" marker-end="url(#ah-pastebin)"/>
    <path d="M240 116 L320 148" marker-end="url(#ah-pastebin)"/>
    <path d="M95 190 L82 238" marker-end="url(#ah-pastebin)"/>
    <path d="M130 190 L205 238" marker-end="url(#ah-pastebin)"/>
    <path d="M300 190 L240 238" marker-end="url(#ah-pastebin)"/>
    <path d="M340 190 L358 238" marker-end="url(#ah-pastebin)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="220.0" y="31.5">Client</text>
    <text x="365.0" y="31.5">CDN</text>
    <text x="220.0" y="102.5">Load balancer</text>
    <text x="115.0" y="174.5">Write service</text>
    <text x="325.0" y="174.5">Read service</text>
    <text x="80.0" y="258.5" font-weight="600">Metadata DB</text>
    <text x="80.0" y="274.5" font-size="12">key, owner, expiry</text>
    <text x="220.0" y="258.5" font-weight="600">Object store</text>
    <text x="220.0" y="274.5" font-size="12">paste text</text>
    <text x="360.0" y="258.5" font-weight="600">Cache</text>
    <text x="360.0" y="274.5" font-size="12">hot pastes</text>
  </g>
</svg>
<figcaption>A first high-level design for the running example. Reads and writes are split because reads are about 100 times more common. The read service also checks the metadata DB for expiry (arrow omitted).</figcaption>
</figure>

**6. Deep dive.** Two parts deserve detail. First, key generation: keys must be unique and hard to guess, which is the same problem solved in the [URL shortener case study](./worked-designs#case-study-1-a-url-shortener). Second, the read path: snippets never change, so they cache perfectly. A cache or CDN can hold a snippet until its expiry time with no invalidation problem at all, as long as the cache TTL never outlives `expires_at`.

**7. Trade-offs.** Expired snippets are deleted by a background job, so storage is reclaimed late. That is acceptable because the read path checks `expires_at` and never serves an expired snippet. The metadata database is a single point of failure until it has a replica. The numbers to watch are read latency at p99, cache hit rate, and total storage.

## Using this in an interview

The method is the same in an interview, with three adjustments. Say each step out loud before doing it, so the interviewer can follow and redirect you. Ask about requirements and do not assume them, because the interviewer often has a specific scope in mind. And let the interviewer choose the deep dive if they want to: their questions show what they care about. The general advice on thinking out loud in [Coding interviews](../appendix/coding-interviews) applies here unchanged.

## Common traps

- **Drawing boxes first.** Without requirements and numbers there is no way to judge whether a box is needed.
- **Estimating without concluding.** A number that does not change a decision was not worth computing.
- **Choosing a database before listing the queries.**
- **Staying shallow everywhere.** Ten boxes with one sentence each shows less than three boxes and one problem solved properly.
- **Hiding the weaknesses.** Naming a limitation and its mitigation is a strength of the design, not an admission.

## Explain it simply

Designing a system is like planning a house. You do not start by choosing bricks. You ask who will live there and how many (requirements and estimates), list what they need to be able to do in it (the API), decide what must be stored and where it has to be reachable from (the data model), sketch the floor plan (the high-level design), and then spend most of your effort on the one difficult thing about this particular plot, such as the slope or the flood risk (the deep dive). At the end you tell the owner honestly what the plan does not do well.

## Practice questions

1. Why do requirements and estimates come before the diagram?
2. Name four non-functional requirements and say what part of a design each one influences.
3. An estimate shows 50 writes per second and 20,000 reads per second. What does that suggest about where to spend design effort?
4. Why should the data model start from queries and not from entities?
5. In the snippet example, why is caching unusually easy, and what one rule must the cache TTL follow?
6. What belongs in the trade-offs step?

::: details Answers
1. They decide which boxes are needed. Without knowing the scale, the read-to-write ratio and the consistency needs, there is no basis for adding or leaving out a cache, a queue or sharding.
2. Scale (whether data must be partitioned), latency (caching, CDNs, precomputation), availability (replication, redundancy, failover), consistency (synchronous or asynchronous replication, choice of store). Durability is a fifth: it decides how many copies are confirmed before a write is acknowledged.
3. The system is read-heavy by a factor of 400. Writes fit on one leader. The effort should go to the read path: caching, replicas, and how cached data is kept fresh.
4. A store and its keys can only be judged against the queries they must serve. The same entities can need very different storage depending on whether they are looked up by ID, scanned by time range or searched by content.
5. Snippets are immutable, so a cached copy can never be out of date. The only rule is that the cache must not keep a snippet past its expiry time.
6. Known bottlenecks and single points of failure, behavior when each component fails, what to monitor, what was deliberately left out, and what would change at ten times the load.
:::

## Further reading

- [The System Design Primer: how to approach a system design interview question](https://github.com/donnemartin/system-design-primer#how-to-approach-a-system-design-interview-question) by Donne Martin, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). A four-step version of the same idea. The steps here are reorganized and the text is original.
- [Tech Interview Handbook: system design](https://www.techinterviewhandbook.org/system-design/) by Yangshun Tay (MIT license). A short preparation guide.
- [Design Docs at Google](https://www.industrialempathy.com/posts/design-docs-at-google/) by Malte Ubl. How the same structure is used for real design work.
