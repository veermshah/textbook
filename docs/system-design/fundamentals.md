---
title: "System design fundamentals"
description: "The building blocks of large systems: scaling, load balancing, caching, databases, replication, sharding, queues, consistency and CAP."
---

# System design fundamentals

**System design** is planning the architecture of a software system that has to serve many users: how it scales, stays available and stays fast. This chapter covers the building blocks, including load balancers, caches, databases, replication, sharding, queues and consistency trade-offs.

## Where this fits

The chapters on [data structures and algorithms](../dsa/big-o) are about one program on one machine. System design is about what happens when one machine is not enough: too many requests, too much data, or too little tolerance for downtime. The answer is always some arrangement of the same dozen building blocks. This chapter teaches each block from the ground up: what problem it solves, how it works inside, and what it costs.

The rest of this part builds on it. [A repeatable design method](./interview-framework) gives an order in which to apply the blocks to a new problem. [Worked designs](./worked-designs) applies them in five case studies. [ML system design](./ml-system-design) adds the blocks that are specific to machine learning.

One idea runs through the whole chapter: **every block is a trade.** A cache trades freshness for speed. A replica trades consistency for availability. A queue trades immediacy for resilience. Knowing that a block exists is the easy part. Understanding a system means knowing what each block costs and why the cost was worth paying.

## The map: one request, end to end

Start with a single server that runs your code and your database. It works until it does not. Each block in the figure below is added to fix one specific problem with what came before.

<figure>
<svg viewBox="0 0 440 470" width="440" role="img" aria-label="A request flows from the client through DNS and a CDN to a load balancer, then to app servers, which use a cache, a database with replicas, and a queue with workers">
  <defs><marker id="ah-request-path" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="160" y="10" width="120" height="36" rx="4"/>
    <rect x="20" y="80" width="110" height="40" rx="4"/>
    <rect x="310" y="80" width="110" height="40" rx="4"/>
    <rect x="150" y="150" width="140" height="40" rx="4"/>
    <rect x="30" y="230" width="110" height="40" rx="4"/>
    <rect x="165" y="230" width="110" height="40" rx="4"/>
    <rect x="300" y="230" width="110" height="40" rx="4"/>
    <rect x="20" y="320" width="110" height="44" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="165" y="320" width="110" height="44" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="310" y="320" width="110" height="44" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="165" y="410" width="110" height="44" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="310" y="410" width="110" height="44" rx="4"/>
    <path d="M160 34 L80 78" marker-end="url(#ah-request-path)"/>
    <path d="M280 34 L360 78" marker-end="url(#ah-request-path)"/>
    <path d="M220 46 L220 148" marker-end="url(#ah-request-path)"/>
    <path d="M200 190 L95 228" marker-end="url(#ah-request-path)"/>
    <path d="M220 190 L220 228" marker-end="url(#ah-request-path)"/>
    <path d="M240 190 L350 228" marker-end="url(#ah-request-path)"/>
    <path d="M200 270 L85 318" marker-end="url(#ah-request-path)"/>
    <path d="M220 270 L220 318" marker-end="url(#ah-request-path)"/>
    <path d="M240 270 L360 318" marker-end="url(#ah-request-path)"/>
    <path d="M220 364 L220 408" marker-end="url(#ah-request-path)"/>
    <path d="M365 364 L365 408" marker-end="url(#ah-request-path)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="220.0" y="32.5">Client</text>
    <text x="75.0" y="104.5">DNS</text>
    <text x="365.0" y="96.5" font-weight="600">CDN</text>
    <text x="365.0" y="112.5" font-size="12">static files</text>
    <text x="220.0" y="174.5">Load balancer</text>
    <text x="85.0" y="254.5">App server</text>
    <text x="220.0" y="254.5">App server</text>
    <text x="355.0" y="254.5">App server</text>
    <text x="75.0" y="338.5" font-weight="600">Cache</text>
    <text x="75.0" y="354.5" font-size="12">hot reads</text>
    <text x="220.0" y="338.5" font-weight="600">Database</text>
    <text x="220.0" y="354.5" font-size="12">leader</text>
    <text x="365.0" y="338.5" font-weight="600">Queue</text>
    <text x="365.0" y="354.5" font-size="12">async jobs</text>
    <text x="220.0" y="428.5" font-weight="600">Replicas</text>
    <text x="220.0" y="444.5" font-size="12">read copies</text>
    <text x="365.0" y="436.5">Workers</text>
    <text x="92.0" y="51.0" font-size="12">1 lookup</text>
    <text x="350.0" y="51.0" font-size="12">2 assets</text>
    <text x="252.0" y="114.0" font-size="12">3 request</text>
    <text x="250.0" y="381.0" font-size="12">replicate</text>
  </g>
</svg>
<figcaption>A map of the building blocks in this chapter. Every block exists to remove one bottleneck from the block before it.</figcaption>
</figure>

| Problem | Block that fixes it | Section |
|---|---|---|
| One server cannot handle the load | More servers behind a load balancer | [Scaling](#scaling-up-and-scaling-out), [Load balancing](#load-balancing) |
| The same data is read again and again | Cache | [Caching](#caching) |
| Users are far away from the servers | CDN | [CDNs](#content-delivery-networks) |
| The database is slow to find rows | Indexes | [Indexes](#indexes) |
| The database is a single point of failure | Replication | [Replication](#replication) |
| The data does not fit on one machine | Partitioning | [Partitioning](#partitioning-and-sharding) |
| Slow work blocks the request | Queue and workers | [Queues and streams](#message-queues-and-streams) |
| Clients send too much, or send twice | Rate limiting, idempotency | [Rate limiting](#rate-limiting), [Idempotency](#idempotency) |
| You cannot tell what is broken | Observability | [Observability](#observability) |

## Latency, throughput and availability

These three words describe how well a system is doing. Requirements for a system are almost always stated in terms of them.

- **Latency** is how long one request takes, measured in milliseconds.
- **Throughput** is how many requests the system completes per unit of time, usually requests per second (RPS) or queries per second (QPS).
- **Availability** is the fraction of time the system answers correctly.

Latency and throughput are related but not the same. A highway analogy: latency is how long one car takes to drive the road, throughput is how many cars pass per hour. Adding lanes raises throughput without making any single car faster. Batching is the classic trade between them: sending 100 writes in one batch raises throughput, but the first write in the batch waits for the other 99.

### Percentiles, not averages

Average latency hides the experience of unlucky users. Use percentiles:

- **p50** (the median): half of requests are faster than this.
- **p99**: 99% of requests are faster than this. One request in a hundred is slower.

A service with a 20 ms average can still have a p99 of 2 seconds. The tail matters more than it seems, because one user action often triggers many backend calls. If a page needs 100 backend calls and each call is slow 1% of the time, the chance that at least one is slow is $1 - 0.99^{100} \approx 63\%$. The slow tail of a single service becomes the common case for the page.

### Availability in nines

| Availability | Downtime per year | Downtime per 30 days |
|---|---|---|
| 99% (two nines) | 3.65 days | 7.2 hours |
| 99.9% (three nines) | 8.8 hours | 43 minutes |
| 99.99% (four nines) | 53 minutes | 4.3 minutes |
| 99.999% (five nines) | 5.3 minutes | 26 seconds |

Two rules for combining components:

- **In sequence** (a request needs both A and B): multiply. Two 99.9% components in sequence give $0.999 \times 0.999 \approx 99.8\%$. Every dependency you add lowers availability.
- **In parallel** (either A or B can serve the request): the system fails only if both fail. Two 99.9% components in parallel give $1 - 0.001^2 = 99.9999\%$, assuming they fail independently. This is why redundancy works.

```python
def downtime_minutes_per_year(availability):
    return (1 - availability) * 365 * 24 * 60


assert round(downtime_minutes_per_year(0.999)) == 526          # about 8.8 hours
assert round(downtime_minutes_per_year(0.9999), 1) == 52.6

in_sequence = 0.999 * 0.999
in_parallel = 1 - (1 - 0.999) ** 2
assert round(in_sequence, 4) == 0.998
assert round(in_parallel, 6) == 0.999999

# Tail latency: 100 backend calls, each slow 1% of the time.
assert round(1 - 0.99 ** 100, 2) == 0.63
```

## Back-of-envelope estimation

Estimation answers one question early in a design: **which parts of this system are hard?** If the write load is 10 per second, any database works and you should not spend time on sharding. If it is 100,000 per second, sharding is the central problem. You only need the order of magnitude, so round aggressively.

### Numbers to know

**Time.**

| Fact | Rounded value |
|---|---|
| Seconds in a day | 86,400, call it $10^5$ |
| Seconds in a month | about 2.6 million |
| Seconds in a year | about 31.5 million |
| 1 million requests per day | about 12 per second |
| 1 billion requests per day | about 12,000 per second |

**Sizes.**

| Unit | Bytes | Power of two |
|---|---|---|
| 1 KB | about $10^3$ | $2^{10}$ |
| 1 MB | about $10^6$ | $2^{20}$ |
| 1 GB | about $10^9$ | $2^{30}$ |
| 1 TB | about $10^{12}$ | $2^{40}$ |
| 1 PB | about $10^{15}$ | $2^{50}$ |

| Item | Size |
|---|---|
| ASCII character | 1 byte |
| 64-bit integer or timestamp | 8 bytes |
| UUID | 16 bytes |
| $2^{32}$ | about 4.3 billion (IPv4 addresses, 32-bit IDs) |

Sizes of things like "a tweet" or "a photo" are assumptions, not facts. State them out loud ("I will assume 1 KB per post including metadata") and move on.

**Latency.** These are the classic order-of-magnitude figures. Exact values change with hardware, but the ratios between rows are what matter.

| Operation | Time |
|---|---|
| L1 cache reference | 0.5 ns |
| Main memory reference | 100 ns |
| Compress 1 KB with a fast compressor | 10 µs |
| Send 1 KB over a 1 Gbps network | 10 µs |
| Read 4 KB randomly from SSD | 150 µs |
| Read 1 MB sequentially from memory | 250 µs |
| Round trip within one datacenter | 0.5 ms |
| Read 1 MB sequentially from SSD | 1 ms |
| Hard disk seek | 10 ms |
| Read 1 MB sequentially from hard disk | 30 ms |
| Packet from California to the Netherlands and back | 150 ms |

Three lessons to take from the table:

1. **Memory is far faster than disk**, and SSD is far faster than a spinning disk for random access. This is the whole reason caches exist.
2. **A network hop inside a datacenter costs about half a millisecond.** A design that makes 50 sequential service calls per request has spent 25 ms on the network alone.
3. **Crossing an ocean costs over 100 ms.** No amount of server tuning fixes distance. Only moving the data closer does, which is what CDNs and multiple regions are for.

### The method

1. Start from **daily active users** (DAU) and actions per user per day.
2. Convert to requests per second by dividing by $10^5$. Multiply by 2 to 3 for peak traffic.
3. Compute storage per day as writes per day times bytes per write. Multiply out to the retention period, and by the replication factor.
4. Say what the numbers imply for the design.

### A worked estimate

A service has 50 million DAU. Each user makes 20 reads and 2 writes per day, and each write stores about 1 KB.

```python
SECONDS_PER_DAY = 86_400
dau = 50_000_000

reads_per_day = dau * 20            # 1 billion
writes_per_day = dau * 2            # 100 million

read_qps = reads_per_day / SECONDS_PER_DAY
write_qps = writes_per_day / SECONDS_PER_DAY
assert 11_000 < read_qps < 12_000   # "about 12,000 reads per second"
assert 1_100 < write_qps < 1_200    # "about 1,200 writes per second"

bytes_per_write = 1_000
storage_per_day_gb = writes_per_day * bytes_per_write / 1e9
storage_per_year_tb = storage_per_day_gb * 365 / 1_000
assert storage_per_day_gb == 100
assert round(storage_per_year_tb, 1) == 36.5
assert round(storage_per_year_tb * 3) == 110   # with 3 copies of everything
```

What the numbers say: about 12,000 reads per second average, perhaps 30,000 at peak, is more than one database should serve directly, so plan for a cache and read replicas. About 1,200 writes per second is within reach of one well-provisioned leader database. Roughly 110 TB per year with three copies will not fit on one machine for long, so the data needs partitioning eventually. Reads outnumber writes 10 to 1, so optimize the read path first.

That paragraph is the point of estimation. The arithmetic is only there to justify it.

## Scaling up and scaling out

There are two ways to handle more load.

**Vertical scaling (scaling up)** means a bigger machine: more CPU, more memory, faster disks. **Horizontal scaling (scaling out)** means more machines.

| | Vertical | Horizontal |
|---|---|---|
| How | Bigger machine | More machines |
| Code changes | None | App must tolerate many copies |
| Ceiling | Largest machine you can buy | Practically none |
| Failure | One machine, one point of failure | One of many fails, the rest carry on |
| Complexity | Low | Higher: load balancing, shared state |

Scaling up is the right first move more often than folklore suggests. It is simple and modern machines are large. A design eventually needs to scale out for two reasons: the hardware ceiling, and the fact that one machine is one point of failure.

### Statelessness makes scaling out easy

A server is **stateless** if it keeps nothing between requests that another server would need. Any request can then go to any server, and adding capacity is as simple as adding servers.

The usual offender is session data held in a server's memory. If server 1 remembers that you are logged in and your next request lands on server 2, you are logged out. The fix is to move state out of the app servers: into a shared store such as Redis or the database, or into a signed token the client sends with every request. The app tier becomes stateless and the hard problem, scaling state, is concentrated in the data tier where the rest of this chapter deals with it.

[Deploying software](./deploying-software#kubernetes-from-the-ground-up) shows how containers and Kubernetes run and autoscale stateless replicas.

## Load balancing

A **load balancer** sits in front of a group of servers and spreads requests across them. It gives you three things: more capacity than one server, the ability to survive a server failure, and the ability to deploy without downtime by taking servers out one at a time.

### How it picks a server

| Algorithm | How it works | Good when |
|---|---|---|
| Round robin | Take turns in order | Servers and requests are alike |
| Weighted round robin | Turns in proportion to weights | Servers differ in size |
| Least connections | Pick the server with the fewest open requests | Request durations vary a lot |
| Hash of a key | Same client or key always goes to the same server | A server holds per-key state or a local cache |
| Two random choices | Pick two at random, use the less loaded | Many balancers, stale load data |

### Layer 4 and layer 7

- A **layer 4** balancer works at the transport level. It sees IP addresses and ports and forwards connections without looking inside. It is fast and simple.
- A **layer 7** balancer works at the application level. It reads the HTTP request, so it can route by path (`/api` to one service, `/images` to another), terminate TLS, and retry failed requests. It does more work per request.

### Health checks and the balancer's own failure

The balancer calls a health endpoint on each server every few seconds and stops sending traffic to servers that fail. This is what turns "we have three servers" into "we survive losing one".

The balancer itself must not be a single point of failure. Run at least two, either active-passive (a standby takes over the address when the primary fails) or active-active (both serve traffic, with DNS or the network spreading load between them).

Kubernetes turns these into readiness and liveness probes; see [Deploying software](./deploying-software#kubernetes-from-the-ground-up).

## Caching

A **cache** keeps a copy of data somewhere faster than its source, usually in memory. Caching works because access is skewed: a small share of the data receives most of the reads. Serving that share from memory removes most of the load from the database.

Caches exist at every layer: the browser, the CDN, the app server's own memory, a shared cache such as Redis or Memcached, and inside the database. The patterns below are about the shared cache, which is the one that appears in architecture diagrams.

### Read patterns

<figure>
<svg viewBox="0 0 440 200" width="440" role="img" aria-label="Cache-aside pattern: the app reads the cache, on a miss reads the database, then writes the value into the cache">
  <defs><marker id="ah-cache-aside" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="20" y="80" width="100" height="40" rx="4"/>
    <rect x="300" y="20" width="120" height="44" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="300" y="136" width="120" height="44" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <path d="M120 84 L298 34" marker-end="url(#ah-cache-aside)"/>
    <path d="M120 98 L298 54" stroke-dasharray="5 4" marker-end="url(#ah-cache-aside)"/>
    <path d="M120 112 L298 158" marker-end="url(#ah-cache-aside)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="70.0" y="104.5">App server</text>
    <text x="360.0" y="46.5">Cache</text>
    <text x="360.0" y="162.5">Database</text>
    <text x="195.0" y="46.0" font-size="12">1 get key (miss)</text>
    <text x="243.0" y="97.0" font-size="12">3 set key, TTL</text>
    <text x="183.0" y="156.0" font-size="12">2 read row</text>
  </g>
</svg>
<figcaption>Cache-aside. The app checks the cache, falls back to the database on a miss, then fills the cache so the next read is a hit.</figcaption>
</figure>

**Cache-aside** (also called lazy loading) is the default. The application does the work: check the cache, on a miss read the database, then write the result to the cache with a time to live (TTL). Only data that is actually requested gets cached, and if the cache fails the app can still read the database. The costs are a slow first read for every key and the possibility of stale data.

**Read-through** is the same idea with the cache library or service loading from the database itself, so application code only ever talks to the cache.

### Write patterns

| Pattern | What happens on a write | Trade |
|---|---|---|
| Write-around | Write the database only. Delete the cache key. | Simple. The next read is a miss. |
| Write-through | Write the cache and the database together | Cache is always fresh. Writes are slower. |
| Write-behind | Write the cache, flush to the database later | Fast writes. Data is lost if the cache dies first. |

The safest default is **cache-aside for reads, and on a write, update the database and then delete the cache key**. Deleting is safer than updating the cached value, because two concurrent writers cannot leave the cache holding the older of two values. A TTL is still needed as a backstop for the rare races that remain.

### Why caches go stale

A cache and a database are two separate systems, and nothing updates them in one atomic step. Between the two updates there is always a gap, and other requests run inside that gap. Here is the classic race with cache-aside, even when writers delete the key correctly. The row starts with the value 1 and nothing is cached.

| Step | Request A (a read) | Request B (a write) |
|---|---|---|
| 1 | Cache miss | |
| 2 | Reads 1 from the database | |
| 3 | | Writes 2 to the database |
| 4 | | Deletes the cache key (nothing there) |
| 5 | Stores 1 in the cache | |

The cache now holds 1 and the database holds 2, and no later event will correct it. Only expiry will. This ordering needs A to stall between steps 2 and 5 for longer than B's whole write, so it is rare, but at thousands of requests per second rare things happen daily. This is the reason every cache entry should have a TTL even when you also invalidate on writes: the TTL puts an upper bound on how long any such mistake can live.

The alternative ordering, deleting the cache key before writing the database, is worse. A reader that arrives between the delete and the write reloads the old value and caches it, and that needs no unusual stall at all.

### Invalidation

A cached value is a promise that the source has not changed. Keeping that promise is the hard part of caching. The tools:

- **TTL.** Every entry expires after a fixed time. Simple and self-healing. Data can be stale for up to the TTL. Choose the TTL by asking how stale this data may be: seconds for a stock level, hours for a user's display name, days for a product image.
- **Explicit invalidation.** Delete or update the entry when the data changes. Fresh, but every code path that writes must remember to do it.
- **Versioned keys.** Put a version in the key (`user:42:v7`). A change bumps the version, so old entries are never read again and simply expire.

### Eviction

When the cache is full, something must go. **LRU** (least recently used) evicts the entry that has gone longest without being read and is the usual default. **LFU** (least frequently used) evicts the entry with the fewest reads and suits workloads with a stable set of popular keys.

An LRU cache is a hash map plus an ordering by recency, with $O(1)$ `get` and `put`. Python's `OrderedDict` provides both pieces:

```python
from collections import OrderedDict


class LRUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.items = OrderedDict()          # oldest first, newest last

    def get(self, key):
        if key not in self.items:
            return None
        self.items.move_to_end(key)         # mark as most recently used
        return self.items[key]

    def put(self, key, value):
        if key in self.items:
            self.items.move_to_end(key)
        self.items[key] = value
        if len(self.items) > self.capacity:
            self.items.popitem(last=False)  # evict the least recently used


def test_lru_cache_evicts_least_recently_used():
    cache = LRUCache(2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1      # "a" is now the most recent
    cache.put("c", 3)               # evicts "b"
    assert cache.get("b") is None
    assert cache.get("a") == 1 and cache.get("c") == 3
```

### How caches fail

| Failure | What happens | Fix |
|---|---|---|
| Stampede | A popular key expires and thousands of requests all miss and hit the database at once | Let one request rebuild while others wait or get the old value. Add random jitter to TTLs. |
| Penetration | Requests for keys that do not exist always miss, so every one reaches the database | Cache the "not found" result briefly. Put a Bloom filter in front. |
| Hot key | One key gets so much traffic that its cache node is overloaded | Copy the key to several nodes. Keep a small local cache in each app server. |
| Cold start | A restarted cache is empty and the database takes full load | Warm the cache before sending traffic. Restart nodes one at a time. |

## Content delivery networks

A **CDN** is a cache that is spread around the world. It keeps copies of your content on **edge servers** close to users, so a user in Sydney fetches an image from Sydney and not from Virginia. The latency table explains why this matters: distance costs over 100 ms per round trip and nothing on your servers can fix it.

CDNs are best for content that is the same for everyone and changes rarely: images, video, CSS, JavaScript, downloads. They also absorb traffic spikes and attacks before they reach your servers.

- A **pull CDN** fetches a file from your server (the origin) the first time someone asks for it, then caches it for the TTL you set in the `Cache-Control` header. This is the common setup: no upload step, and only requested files take space.
- A **push CDN** has you upload content ahead of time. It suits large files that change rarely, where you want control over exactly what is at the edge.

The clean way to invalidate CDN content is to never change a file in place. Put a version or content hash in the file name (`app.3f9a1c.js`), cache it for a year, and publish a new name when the content changes.

## Databases: SQL and NoSQL

The database is where the system's truth lives, so this choice shapes the rest of the design.

### Relational databases

A relational (SQL) database stores rows in tables with a fixed schema, and lets you combine tables with joins. Its defining feature is the **transaction** with ACID guarantees:

- **Atomicity.** All statements in a transaction take effect, or none do.
- **Consistency.** A transaction moves the database from one valid state to another, as defined by your constraints.
- **Isolation.** Concurrent transactions do not see each other's half-finished work.
- **Durability.** Once a transaction commits, it survives a crash.

Examples are PostgreSQL and MySQL. Their weakness is horizontal scale for writes: joins and transactions across many machines are hard, so a relational database traditionally scales writes by scaling up, and needs sharding beyond that. The details of schemas, normal forms and transactions are in [Database Design](../coursework/cs-6360-database-design).

### NoSQL families

"NoSQL" covers several different designs. Most give up joins and multi-row transactions in exchange for easy horizontal scaling.

| Family | Data model | Good at | Examples |
|---|---|---|---|
| Key-value | Opaque value by key | Very fast lookups by key: sessions, caches, counters | Redis, DynamoDB |
| Document | JSON-like documents | Nested objects read as a whole, flexible schema | MongoDB |
| Wide-column | Rows by partition key, sorted within a partition | Huge write volume, time-ordered data | Cassandra, HBase |
| Graph | Nodes and edges | Traversing relationships | Neo4j |

### How to choose

| Lean relational when | Lean NoSQL when |
|---|---|
| Data is relational and you need joins | Access is mostly by one key |
| You need multi-row transactions (money, inventory) | Writes exceed what one machine can take |
| Query patterns are not yet known | Query patterns are known and few |
| The data fits on one large machine | The data is far larger than one machine |

Start from the access patterns: "the main queries are X and Y, so I need a lookup by this key and a range scan by that one." Then name a store that serves them. A relational database is a sound default. "NoSQL because it scales", with no reference to the queries, is not a reason.

## Indexes

Without an index, finding rows means reading the whole table: $O(n)$. An **index** is a separate data structure, kept in sync with the table, that makes lookups fast.

- A **B-tree** index keeps keys sorted in a shallow, wide tree. Lookups are $O(\log n)$ and, because keys are sorted, range queries (`WHERE created_at > ...`) and `ORDER BY` are efficient too. This is the default index in PostgreSQL and MySQL.
- A **hash index** gives $O(1)$ lookups by exact key but cannot serve range queries.
- An **LSM tree** (log-structured merge tree) turns every write into an append: writes go to an in-memory table, which is flushed to sorted files on disk and merged in the background. Writes are very fast. Reads may need to check several files, and Bloom filters are used to skip files that cannot contain the key. Cassandra, HBase and RocksDB use LSM trees. [Storage engines](./storage-engines) builds LSM trees and B-trees from scratch and compares their write, read and space costs.

Two things to remember:

**Indexes are not free.** Each index must be updated on every write and takes storage. Index the columns your queries filter and sort by, not every column.

**Column order matters in a composite index.** An index on `(user_id, created_at)` is sorted by user first, then by time within each user. It serves "posts by user 42, newest first" perfectly. It does not help "all posts from yesterday", because that query does not start with the leading column. A phone book sorted by last name then first name is no help for finding everyone named Maria.

The internals of B+ trees and query planning are covered in [Database internals](../coursework/cs-6360-database-design).

## Replication

**Replication** keeps copies of the same data on several machines. It gives you availability (a copy survives when a machine dies), read capacity (reads can be spread across copies), and lower latency (a copy can live near the user).

### Leader and followers

<figure>
<svg viewBox="0 0 440 270" width="440" role="img" aria-label="Writes go to a leader database which replicates its change log to two followers; reads go to the followers">
  <defs><marker id="ah-replication" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="20" y="22" width="100" height="36" rx="4"/>
    <rect x="165" y="18" width="110" height="44" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="40" y="130" width="120" height="40" rx="16"/>
    <rect x="280" y="130" width="120" height="40" rx="16"/>
    <rect x="170" y="224" width="100" height="36" rx="4"/>
    <path d="M120 40 L163 40" marker-end="url(#ah-replication)"/>
    <path d="M195 62 L110 128" marker-end="url(#ah-replication)"/>
    <path d="M245 62 L330 128" marker-end="url(#ah-replication)"/>
    <path d="M200 224 L110 172" marker-end="url(#ah-replication)"/>
    <path d="M240 224 L330 172" marker-end="url(#ah-replication)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="70.0" y="44.5">Writes</text>
    <text x="220.0" y="44.5">Leader</text>
    <text x="100.0" y="154.5">Follower 1</text>
    <text x="340.0" y="154.5">Follower 2</text>
    <text x="220.0" y="246.5">Reads</text>
    <text x="112.5" y="88.0" font-size="12">change log</text>
    <text x="327.5" y="88.0" font-size="12">change log</text>
  </g>
</svg>
<figcaption>Leader and follower replication. All writes go to the leader, which ships its change log to the followers. Reads can be spread across followers.</figcaption>
</figure>

One node, the **leader**, accepts all writes. It records each change in a log and ships the log to **followers**, which apply the changes in the same order. Reads can go to any node.

The log is what makes this work. Every change gets a position in the log, a number that only goes up. A follower remembers the last position it applied. To catch up after a restart or a network outage, it asks the leader for everything after that position. Because every follower applies the same changes in the same order, each one passes through the same states as the leader, only later. How much later is the **replication lag**, and it can be measured exactly as the leader's log position minus the follower's.

The key decision is whether the leader waits for followers before confirming a write:

| | Synchronous | Asynchronous |
|---|---|---|
| Leader confirms a write | After a follower has it | Immediately |
| Write latency | Higher | Lower |
| If the leader dies | No confirmed write is lost | Recent writes may be lost |
| If a follower is slow | Writes stall | No effect on writes |

Most systems replicate asynchronously, or keep one synchronous follower and the rest asynchronous.

Asynchronous followers are slightly behind the leader. This lag causes a well-known bug: a user saves a change, the page reloads from a follower that has not received it yet, and the change appears to be lost. The fix is **read-your-writes**: for a short time after a user writes, send that user's reads to the leader.

When the leader fails, a follower is promoted. This is **failover**. It is harder than it sounds: the system must be sure the old leader is really dead, pick the most up-to-date follower, and prevent the old leader from accepting writes if it comes back (two leaders at once is called split brain). How a cluster elects a new leader without split brain is covered in [Distributed systems](./distributed-systems#leader-election) and its [Raft section](./distributed-systems#raft).

### Other topologies

- **Multi-leader.** Several nodes accept writes, typically one per region. Writes are fast everywhere, but two leaders can change the same row at the same time, and the system needs a rule for resolving the conflict.
- **Leaderless.** Any replica accepts writes, and reads and writes each contact several replicas. Cassandra and other Dynamo-style stores work this way. The next section explains how.

### Quorums

In a leaderless system each key is stored on $N$ replicas. A write is sent to all $N$ and counts as successful once $W$ of them confirm. A read asks replicas and waits for $R$ answers. Every stored value carries a version (a timestamp or a counter), and the reader keeps the answer with the highest version.

The rule that makes this safe is:

$$W + R > N$$

Here is why. The latest write reached at least $W$ replicas. A read hears from $R$ replicas. If $W + R > N$, those two groups are too big to be disjoint: there are only $N$ replicas, so they must share at least $W + R - N \ge 1$ member. That shared replica has the latest write, so the reader sees it and picks it by its version.

Take $N = 3$, $W = 2$, $R = 2$ with replicas A, B and C. A write of version 7 is confirmed by A and B. C was briefly unreachable and still has version 6. A read can hear from any two replicas:

| Read hears from | Versions seen | Result |
|---|---|---|
| A and B | 7, 7 | 7 |
| A and C | 7, 6 | 7 |
| B and C | 7, 6 | 7 |

Every pair includes A or B, so every read returns version 7. When a reader notices that C is behind, it sends C the newer value. This is called **read repair**, and it is one way stale replicas catch up.

The same numbers tell you what failures are survivable. Writes succeed as long as $W$ replicas are up, so they tolerate $N - W$ failures. Reads tolerate $N - R$. With 3, 2, 2 both tolerate one replica down.

| Setting ($N = 3$) | Behavior |
|---|---|
| $W = 2$, $R = 2$ | Balanced. Reads see the latest write. One failure tolerated for both. |
| $W = 3$, $R = 1$ | Fast reads. A single replica down blocks all writes. |
| $W = 1$, $R = 3$ | Fast writes. A single replica down blocks all reads. |
| $W = 1$, $R = 1$ | Fastest and most available. $W + R \le N$, so reads can be stale. |

The overlap argument can be checked by brute force:

```python
from itertools import combinations


def quorums_always_overlap(n, w, r):
    replicas = range(n)
    return all(set(ws) & set(rs)
               for ws in combinations(replicas, w)
               for rs in combinations(replicas, r))


assert quorums_always_overlap(3, 2, 2)
assert quorums_always_overlap(5, 3, 3)
assert quorums_always_overlap(3, 3, 1)
assert not quorums_always_overlap(3, 1, 1)      # a read can miss the latest write
assert not quorums_always_overlap(5, 2, 3)      # W + R = N is not enough
```

A quorum does not solve everything. Two clients can write the same key at the same time through different replicas, and the system needs a rule to settle it. The simplest rule, "highest timestamp wins", silently discards one of the writes. That is acceptable for some data and not for other data, which is one reason this model is offered as a choice and not as the default everywhere.

## Partitioning and sharding

Replication copies the same data to many machines. **Partitioning** splits the data so that each machine holds a different part. It is the answer when the data, or the write load, is too big for one machine. "Sharding" is the same idea, usually said of databases.

Each row is assigned to a partition by its **partition key**.

| Strategy | How | Strength | Weakness |
|---|---|---|---|
| Range | Key ranges, such as A to F, G to M | Range scans stay on one partition | Uneven load: recent dates or popular prefixes become hot |
| Hash | `hash(key)` picks the partition | Even spread | Range scans touch every partition |
| Directory | A lookup table maps keys to partitions | Fully flexible | The lookup table is one more system to scale |

### Choosing the partition key

This is usually the most important decision in a data-heavy design. A good key does two things:

1. **Spreads load evenly.** A key with few distinct values, or with one dominant value, overloads one partition. That overloaded partition is a **hot spot**.
2. **Keeps data that is read together in one place.** If every query for a chat conversation includes the conversation ID, partition by conversation ID and each query touches one partition.

### What partitioning costs

- **Cross-partition queries.** A query that does not include the partition key must ask every partition and merge the results (scatter-gather). It is slow and its tail latency is poor.
- **Joins and transactions** across partitions are expensive or unavailable. Designs often denormalize, storing data twice, to avoid them.
- **Rebalancing.** When you add machines, data must move. With the naive scheme `hash(key) % N`, changing $N$ moves almost every key. The next section fixes that.

## Consistent hashing

With `hash(key) % N`, going from 4 nodes to 5 changes the answer for about 80% of keys. For a cache this means nearly every lookup misses at once. For a database it means moving nearly all the data.

**Consistent hashing** makes the mapping stable. Picture the hash space as a ring. Hash each node to a point on the ring. To place a key, hash it to a point and walk clockwise to the first node.

<figure>
<svg viewBox="0 0 440 300" width="440" role="img" aria-label="A circle with three nodes A, B and C and four keys; each key is owned by the next node clockwise">
  <defs><marker id="ah-hash-ring" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <circle cx="220" cy="150" r="100"/>
    <rect x="247.2" y="49.0" width="14" height="14" fill="currentColor"/>
    <rect x="277.3" y="219.6" width="14" height="14" fill="currentColor"/>
    <rect x="116.4" y="168.9" width="14" height="14" fill="currentColor"/>
    <circle cx="314.0" cy="115.8" r="5" fill="currentColor" fill-opacity="0.15"/>
    <circle cx="314.0" cy="184.2" r="5" fill="currentColor" fill-opacity="0.15"/>
    <circle cx="185.8" cy="244.0" r="5" fill="currentColor" fill-opacity="0.15"/>
    <circle cx="155.7" cy="73.4" r="5" fill="currentColor" fill-opacity="0.15"/>
    <path d="M187.1 131.0 A38 38 0 0 1 252.9 131.0" marker-end="url(#ah-hash-ring)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="265.8" y="28.1" text-anchor="middle" font-size="13" font-weight="600">Node A</text>
    <text x="306.1" y="256.6" text-anchor="middle" font-size="13" font-weight="600">Node B</text>
    <text x="90.6" y="188.7" text-anchor="middle" font-size="13" font-weight="600">Node C</text>
    <text x="295.2" y="126.6" text-anchor="middle" font-size="12">k1</text>
    <text x="295.2" y="181.4" text-anchor="middle" font-size="12">k2</text>
    <text x="192.6" y="229.2" text-anchor="middle" font-size="12">k3</text>
    <text x="168.6" y="92.7" text-anchor="middle" font-size="12">k4</text>
    <text x="220" y="156" text-anchor="middle" font-size="12">clockwise</text>
  </g>
</svg>
<figcaption>A hash ring. Each key belongs to the first node found going clockwise: k1 and k2 belong to B, k3 to C, k4 to A. Removing B moves only k1 and k2 (to C).</figcaption>
</figure>

When a node leaves, only its keys move, and they move to the next node clockwise. When a node joins, it takes over only the keys between it and the previous node. On average a change moves about $K/N$ of the $K$ keys, compared with nearly all of them under modulo.

Plain consistent hashing has a flaw: with few nodes, the arcs between them are uneven, so some nodes get far more keys. The fix is **virtual nodes**: each physical node is placed on the ring many times under different names. The arcs average out, and when a node leaves, its load is spread across many nodes and not dumped on one neighbor.

```python
import bisect
import hashlib


def stable_hash(text):
    """A hash that is the same on every run (Python's built-in hash() is not)."""
    return int(hashlib.md5(text.encode()).hexdigest(), 16)


class HashRing:
    def __init__(self, nodes, vnodes=100):
        self.vnodes = vnodes
        self.ring = []                      # sorted list of (point, node)
        for node in nodes:
            self.add(node)

    def add(self, node):
        for i in range(self.vnodes):
            bisect.insort(self.ring, (stable_hash(f"{node}#{i}"), node))

    def remove(self, node):
        self.ring = [(point, n) for point, n in self.ring if n != node]

    def node_for(self, key):
        i = bisect.bisect(self.ring, (stable_hash(key), ""))
        return self.ring[i % len(self.ring)][1]   # wrap around past the last point


def test_adding_a_node_moves_few_keys_on_a_ring_and_most_keys_with_modulo():
    keys = [f"key{i}" for i in range(10_000)]

    # Modulo: 4 nodes to 5 nodes.
    moved_mod = sum(stable_hash(k) % 4 != stable_hash(k) % 5 for k in keys)
    assert moved_mod > 0.7 * len(keys)            # about 80% of keys move

    # Ring: 4 nodes to 5 nodes.
    ring = HashRing(["a", "b", "c", "d"])
    before = {k: ring.node_for(k) for k in keys}
    ring.add("e")
    moved = [k for k in keys if ring.node_for(k) != before[k]]
    assert len(moved) < 0.3 * len(keys)           # about 1/5 of keys move
    assert all(ring.node_for(k) == "e" for k in moved)   # and only to the new node


def test_removing_a_node_only_moves_that_nodes_keys():
    keys = [f"key{i}" for i in range(2_000)]
    ring = HashRing(["a", "b", "c"])
    before = {k: ring.node_for(k) for k in keys}
    ring.remove("b")
    for k in keys:
        if before[k] != "b":
            assert ring.node_for(k) == before[k]
```

How much do virtual nodes help? The test below places 20,000 keys on a ring of 4 nodes and compares the busiest node with the average. With one point per node the split depends entirely on where four hashes happen to land. With 200 points per node, each node's share is the sum of 200 small arcs, and the sum is much closer to a fair quarter.

```python
from collections import Counter


def busiest_over_average(vnodes, nodes=("a", "b", "c", "d"), n_keys=20_000):
    ring = HashRing(nodes, vnodes=vnodes)
    load = Counter(ring.node_for(f"key{i}") for i in range(n_keys))
    return max(load.values()) / (n_keys / len(nodes))


def test_virtual_nodes_even_out_the_load():
    assert busiest_over_average(vnodes=200) < 1.25         # within 25% of a fair share
    assert busiest_over_average(vnodes=200) < busiest_over_average(vnodes=1)
```

Consistent hashing shows up wherever keys are spread over a changing set of nodes: distributed caches, Dynamo-style databases, and load balancers that need the same client to reach the same server.

## Message queues and streams

Some work does not need to finish before the user gets a response: sending an email, resizing an image, updating a search index. A **message queue** lets the request handler write a small message describing the work and return at once. **Workers** pick messages up and do the work later.

This buys three things:

- **Decoupling.** The producer does not need the consumer to be up, or even to know who it is.
- **Buffering.** A traffic spike fills the queue. Workers drain it at their own pace, and the spike does not take the system down.
- **Independent scaling.** If the queue is growing, add workers.

The price is that the result is no longer immediate, and the user-facing design must account for that ("your export is being prepared").

What consumers do with a log (windows, joins, exactly-once processing) is in [Batch and stream processing](./batch-and-stream-processing).

### Queues and logs

<figure>
<svg viewBox="0 0 440 300" width="440" role="img" aria-label="Top: a producer sends to a queue consumed by two workers. Bottom: a producer appends to a log read by two consumer groups at different offsets">
  <defs><marker id="ah-queue-vs-log" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="44" width="90" height="36" rx="4"/>
    <rect x="150" y="44" width="140" height="36" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="340" y="24" width="90" height="32" rx="4"/>
    <rect x="340" y="68" width="90" height="32" rx="4"/>
    <rect x="10" y="190" width="90" height="36" rx="4"/>
    <rect x="150" y="190" width="28" height="36" rx="4" fill="currentColor" fill-opacity="0.08"/>
    <rect x="178" y="190" width="28" height="36" rx="4" fill="currentColor" fill-opacity="0.08"/>
    <rect x="206" y="190" width="28" height="36" rx="4" fill="currentColor" fill-opacity="0.08"/>
    <rect x="234" y="190" width="28" height="36" rx="4" fill="currentColor" fill-opacity="0.08"/>
    <rect x="262" y="190" width="28" height="36" rx="4" fill="currentColor" fill-opacity="0.08"/>
    <rect x="340" y="160" width="90" height="32" rx="4"/>
    <rect x="340" y="224" width="90" height="32" rx="4"/>
    <path d="M100 62 L148 62" marker-end="url(#ah-queue-vs-log)"/>
    <path d="M290 56 L338 42" marker-end="url(#ah-queue-vs-log)"/>
    <path d="M290 68 L338 82" marker-end="url(#ah-queue-vs-log)"/>
    <path d="M100 208 L148 208" marker-end="url(#ah-queue-vs-log)"/>
    <path d="M340 176 L250 188" stroke-dasharray="5 4" marker-end="url(#ah-queue-vs-log)"/>
    <path d="M340 240 L196 228" stroke-dasharray="5 4" marker-end="url(#ah-queue-vs-log)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="55.0" y="66.5">Producer</text>
    <text x="220.0" y="66.5">Queue</text>
    <text x="385.0" y="44.5">Worker 1</text>
    <text x="385.0" y="88.5">Worker 2</text>
    <text x="55.0" y="212.5">Producer</text>
    <text x="164.0" y="212.5">0</text>
    <text x="192.0" y="212.5">1</text>
    <text x="220.0" y="212.5">2</text>
    <text x="248.0" y="212.5">3</text>
    <text x="276.0" y="212.5">4</text>
    <text x="385.0" y="180.5">Group X</text>
    <text x="385.0" y="244.5">Group Y</text>
    <text x="10" y="16" text-anchor="start" font-size="12" font-weight="600">Queue: each message goes to one worker, then is deleted</text>
    <text x="10" y="146" text-anchor="start" font-size="12" font-weight="600">Log: messages stay; each group keeps its own offset</text>
    <text x="220" y="276" text-anchor="middle" font-size="12">append-only log (one partition)</text>
    <text x="270" y="170" text-anchor="middle" font-size="12">at offset 3</text>
    <text x="232" y="248" text-anchor="middle" font-size="12">at offset 1</text>
  </g>
</svg>
<figcaption>A queue hands each message to one consumer and forgets it. A log keeps messages in order, and every consumer group reads at its own position.</figcaption>
</figure>

| | Message queue | Log (event stream) |
|---|---|---|
| After a message is processed | It is deleted | It stays until retention expires |
| Consumers | Compete: each message goes to one | Each group reads everything at its own offset |
| Replay old messages | No | Yes |
| Ordering | Often best effort | Guaranteed within a partition |
| Typical use | Task distribution | Event pipelines, many independent readers |
| Examples | RabbitMQ, Amazon SQS | Apache Kafka |

Use a queue when a job should be done once by any worker. Use a log when several systems each need the full sequence of events, or when you may need to replay history.

### Delivery guarantees

Networks and processes fail in the middle of things, so a messaging system has to pick what happens then.

- **At most once.** A message may be lost, never repeated. Acceptable for metrics where a gap is harmless.
- **At least once.** A message is never lost, but may be delivered more than once. A worker that crashes after doing the work but before acknowledging it will cause a redelivery. This is the common default.
- **Exactly once.** Each message takes effect once. In practice this is built from at-least-once delivery plus a consumer whose processing is [idempotent](#idempotency), so repeats do no harm.

Two more terms matter in practice:

- **Back pressure.** If producers are faster than consumers for long enough, the queue grows without limit. A system needs a response: reject new work, slow producers down, or scale consumers.
- **Dead-letter queue.** A message that keeps failing is moved aside after a few attempts so that it does not block the rest. Someone must look at that queue.

## Consistency models, CAP and PACELC

Once data lives on several machines, a new question appears: if I write a value and then read it from another machine, what do I get? A **consistency model** is the system's promise about that.

| Model | The promise | Cost |
|---|---|---|
| Strong (linearizable) | The system behaves as if there is one copy. Every read sees the latest completed write. | Higher latency. May refuse requests during network failures. |
| Read-your-writes | You always see your own writes. Others may briefly see older data. | Routing or session tracking |
| Eventual | If writes stop, all copies converge. Until then, reads may be stale. | Application must tolerate stale reads |

The word "consistency" is overloaded. In ACID it means that the data satisfies your constraints. In distributed systems it means the replicas agree. This section is about the second meaning.

Precise definitions of linearizability, serializability and strict serializability are in [Distributed systems](./distributed-systems#consistency-models-what-clients-are-promised).

### CAP

The CAP theorem considers three properties of a system that replicates data:

- **Consistency:** every read sees the most recent write (linearizability).
- **Availability:** every request to a working node gets a non-error response.
- **Partition tolerance:** the system keeps operating when the network drops messages between nodes.

The theorem says you cannot have all three. The popular summary "pick two of three" is misleading, because network partitions are not optional. They happen. The accurate reading is:

> **When a network partition occurs, a system must choose between consistency and availability.**

Suppose two replicas cannot reach each other and a write arrives at one. The system can refuse the write, or refuse reads on the other side, which keeps the data consistent but makes part of the system unavailable (a **CP** choice). Or it can accept the write and let the other side keep serving old data, which stays available but is inconsistent until the partition heals (an **AP** choice).

Which is right depends on the data. An account balance should refuse to answer before it gives a wrong answer. A like counter or a shopping cart should keep working and reconcile later.

### PACELC

CAP only describes what happens during a partition, which is rare. PACELC extends it to the normal case:

> If there is a **P**artition, choose **A**vailability or **C**onsistency. **E**lse, choose **L**atency or **C**onsistency.

The second half is the everyday trade. Even with a healthy network, confirming a write on several replicas before answering takes time. A system that waits is consistent but slower. A system that answers after one replica is fast but may serve stale reads. Dynamo-style stores such as Cassandra default to availability and low latency (PA/EL). Systems such as HBase choose consistency in both cases (PC/EC). Many databases let you tune this per query.

Apply this per piece of data, not per system: "the payment record needs strong consistency, so it goes in a transactional store with synchronous replication. The view count can be eventually consistent."

## Rate limiting

A **rate limiter** caps how many requests a client may make in a period. It protects the system from abuse, from buggy clients stuck in retry loops, and from one heavy user degrading service for everyone else. A request over the limit is rejected with HTTP status `429 Too Many Requests`, usually with a `Retry-After` header that tells the client when to try again.

An in-process limiter class with an injectable clock is designed in [Low-level design](./low-level-design#worked-design-a-rate-limiter-class).

### Algorithms

<figure>
<svg viewBox="0 0 440 220" width="440" role="img" aria-label="A bucket refilled at a steady rate; each request takes a token if one is available, otherwise it is rejected">
  <defs><marker id="ah-token-bucket" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="150" y="44" width="140" height="56" rx="4" fill="currentColor" fill-opacity="0.08"/>
    <rect x="10" y="146" width="100" height="36" rx="4"/>
    <rect x="330" y="126" width="100" height="30" rx="4"/>
    <rect x="330" y="176" width="100" height="30" rx="4" stroke-dasharray="5 4"/>
    <path d="M220 22 L220 42" marker-end="url(#ah-token-bucket)"/>
    <path d="M110 158 L328 142" marker-end="url(#ah-token-bucket)"/>
    <path d="M110 172 L328 190" stroke-dasharray="5 4" marker-end="url(#ah-token-bucket)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="220.0" y="68.5" font-weight="600">Bucket</text>
    <text x="220.0" y="84.5" font-size="12">holds up to b tokens</text>
    <text x="60.0" y="168.5">Request</text>
    <text x="380.0" y="145.5">Allowed</text>
    <text x="380.0" y="195.5">429 rejected</text>
    <text x="219.0" y="139.0" font-size="12">token available: take one</text>
    <text x="219.0" y="200.0" font-size="12">bucket empty</text>
    <text x="220" y="14" text-anchor="middle" font-size="12">refill r tokens per second</text>
  </g>
</svg>
<figcaption>Token bucket. Tokens drip in at a steady rate. A request spends one token or is rejected. A full bucket allows a short burst.</figcaption>
</figure>

| Algorithm | How it works | Trade |
|---|---|---|
| Token bucket | Tokens refill at rate $r$ up to capacity $b$. A request spends one. | Allows bursts up to $b$. Two numbers of state per client. |
| Leaky bucket | Requests join a queue that drains at a fixed rate | Smooth output. Bursts wait or are dropped. |
| Fixed window | Count requests per clock window, such as per minute | Simplest. Allows up to twice the limit across a window boundary. |
| Sliding window log | Store a timestamp per request, count those in the last window | Exact. Memory grows with the limit. |
| Sliding window counter | Weighted sum of the current and previous window counts | Close to exact. Two counters per client. |

The fixed-window flaw is worth being able to explain. With a limit of 100 per minute, a client can send 100 requests at 12:00:59 and 100 more at 12:01:00. Each window sees 100, but 200 requests arrived within two seconds.

Token bucket is the usual default because it is cheap and matches what you typically want: a steady rate with room for short bursts.

```python
class TokenBucket:
    def __init__(self, rate, capacity, now=0.0):
        self.rate = rate              # tokens added per second
        self.capacity = capacity      # maximum burst size
        self.tokens = capacity        # start full
        self.updated = now

    def allow(self, now):
        elapsed = now - self.updated
        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
        self.updated = now
        if self.tokens >= 1:
            self.tokens -= 1
            return True
        return False


def test_token_bucket_allows_a_burst_then_the_steady_rate():
    bucket = TokenBucket(rate=2, capacity=5)                     # 2 per second, burst of 5
    assert [bucket.allow(now=0.0) for _ in range(6)] == [True] * 5 + [False]
    assert bucket.allow(now=0.5) is True                         # 0.5 s later: 1 new token
    assert bucket.allow(now=0.5) is False
    assert [bucket.allow(now=10.0) for _ in range(6)] == [True] * 5 + [False]   # refill is capped
```

The code takes the time as an argument and does not read a clock. That makes it testable, which is the same advice as in [Unit testing in Python](../python/unit-testing).

Designing a rate limiter for a fleet of servers is one of the [worked designs](./worked-designs#case-study-4-a-rate-limiter).

## Idempotency

Networks fail in an awkward way: a client sends a request, the server processes it, and the response is lost. The client cannot tell this apart from the request never arriving. The only safe move is to retry, and now the server may see the same request twice.

An operation is **idempotent** if doing it twice has the same effect as doing it once.

- "Set the balance to 50" is idempotent. "Add 10 to the balance" is not.
- In HTTP, `GET`, `PUT` and `DELETE` are defined to be idempotent. `POST` is not.

To make a non-idempotent operation safe to retry, use an **idempotency key**:

1. The client generates a unique ID for the operation and sends it with the request. A retry sends the same ID.
2. The server checks whether it has already seen that ID. If so, it returns the stored result without doing the work again.
3. If not, it does the work and stores the ID together with the result, atomically.

Payment APIs work this way, which is why retrying a charge does not charge the card twice.

Idempotency is what makes the rest of this chapter safe to combine. Retries, at-least-once queues and failover all produce duplicates. A system whose handlers are idempotent can use all of them freely. Two refinements complete the picture: clients should retry with **exponential backoff** (wait 1 second, then 2, then 4) and with random **jitter**, so that a thousand clients that failed together do not all retry at the same instant.

Idempotency keys in payments, notifications and job schedulers are worked through in [More worked designs](./more-worked-designs). Why the dedup record must be written atomically with the effect, and how exactly-once works in Kafka, is in [Distributed systems](./distributed-systems#idempotency-keys-and-the-exactly-once-myth).

## Observability

A distributed system fails in parts, and often quietly. **Observability** is the ability to tell what is happening inside from the outside. It rests on three kinds of data:

| Signal | What it is | Answers |
|---|---|---|
| Metrics | Numbers over time: request rate, error rate, p99 latency, queue depth | Is something wrong? How bad? |
| Logs | Timestamped records of events, ideally structured as key-value pairs | What exactly happened? |
| Traces | The path of one request through every service, with timing per hop | Where is the time going? |

A trace works by giving each incoming request an ID and passing that ID along on every downstream call, so the pieces can be joined up afterwards.

[Observability and operations](../software-engineering/observability) builds each signal from the ground up, and covers burn-rate [alerting](../software-engineering/observability#alerting) and incident response.

### What to measure

Google's SRE practice names four **golden signals** for any user-facing service:

1. **Latency.** How long requests take, as percentiles.
2. **Traffic.** How much demand there is, such as requests per second.
3. **Errors.** The rate of failed requests.
4. **Saturation.** How full the service is: CPU, memory, queue depth.

### SLIs, SLOs and SLAs

- An **SLI** (service level indicator) is a measurement: "the fraction of requests that succeed in under 300 ms".
- An **SLO** (service level objective) is a target for it: "99.9% over 30 days".
- An **SLA** (service level agreement) is a contract with customers, with consequences when it is missed.

An SLO implies an **error budget**. A 99.9% target over 30 days allows 0.1% failure, which is about 43 minutes of full downtime. While budget remains, the team can take risks and ship. When it is spent, reliability work comes first.

Alert on symptoms that users feel, such as a rising error rate or p99 latency, and not on every possible cause. High CPU with happy users is not an emergency.

A design is not finished until it says which metrics will be watched and what will page someone. A system that cannot be observed cannot be operated.

## Common traps

- **Naming a technology without a reason.** "Use Kafka" is not a design decision. "Three systems need this event stream and one needs replay, so a log fits better than a queue" is.
- **Treating CAP as "pick two".** Partitions are not a choice. The choice is consistency or availability during a partition, and latency or consistency otherwise.
- **Adding a cache without an invalidation plan.** State the TTL and what happens on a write.
- **Forgetting that the cache can fail.** If the database cannot survive the load when the cache is cold, the cache is a critical dependency and needs the same care as the database.
- **Sharding too early.** A single well-indexed relational database with read replicas goes a long way. Show the numbers that force the move.
- **Picking a partition key without checking for hot spots.** Ask what the busiest key looks like.
- **Assuming exactly-once delivery.** Assume duplicates and make handlers idempotent.
- **Using averages for latency.** Talk in percentiles.
- **Ignoring single points of failure.** For every box in the diagram, ask what happens when it dies.

## Explain it simply

A large system is a restaurant that got too busy for one cook. You hire more cooks (horizontal scaling) and put a host at the door to send each order to a free cook (load balancer). You keep the popular dishes ready on the counter so nobody has to cook them from scratch each time (cache), and you accept that a dish on the counter is a few minutes old. You open branches in other cities so customers do not travel far (CDN). You keep copies of the recipe book in every kitchen in case one burns (replication), and when the book gets too thick you split it into volumes and need a rule for which volume holds which recipe (partitioning and consistent hashing). Orders that take a long time go on a ticket rail for the back kitchen, and the waiter does not stand there waiting (queue).

Every one of these fixes creates a new small problem: the counter dish goes stale, the recipe copies disagree for a moment, a ticket gets cooked twice. The rest of the subject is about choosing which small problem you would prefer to have.

## Practice questions

1. A service receives 500 million requests per day. Roughly how many is that per second on average?
2. Explain the difference between latency and throughput, and give one technique that improves one at the cost of the other.
3. Why is `hash(key) % N` a poor way to assign keys to cache nodes, and what does consistent hashing do differently? What do virtual nodes add?
4. A user updates their profile, the page reloads, and the old data is shown. A second reload shows the new data. What is the likely cause and how do you fix it?
5. Describe cache-aside. On a write, why delete the cache key and not update it?
6. State what the CAP theorem actually says. Give one kind of data where you would choose consistency and one where you would choose availability.
7. What is the weakness of a fixed-window rate limiter, and how does a token bucket behave differently?
8. A leaderless store has $N = 5$. You want reads to always see the latest write and you want writes to survive two replicas being down. What are $W$ and $R$, and how many failures do reads survive?
9. With cache-aside and delete-on-write, describe an ordering of one read and one write that leaves a stale value in the cache. What limits the damage?
10. A queue delivers messages at least once. A worker charges a customer's card for each message. What goes wrong and how do you fix it?
11. You have a table of orders and the index `(customer_id, created_at)`. Which of these queries does it help: (a) all orders for customer 7 in the last week, (b) all orders placed yesterday, (c) the latest order for customer 7?
12. A request passes through four services in sequence, each with 99.9% availability. What is the availability of the whole request path?

::: details Answers
1. $5 \times 10^8 / 86{,}400 \approx 5{,}800$ per second. Using the shortcut of $10^5$ seconds per day gives 5,000, which is close enough for a design discussion.
2. Latency is the time for one request. Throughput is requests completed per unit of time. Batching raises throughput and worsens the latency of the individual items that wait for the batch to fill.
3. Changing $N$ changes the result for almost every key, so nearly all cached data becomes unreachable at once. Consistent hashing places nodes and keys on a ring and assigns each key to the next node clockwise, so adding or removing a node moves only about $1/N$ of the keys. Virtual nodes place each physical node at many points on the ring, which evens out the load and spreads a departed node's keys over many nodes.
4. Replication lag. The write went to the leader and the first read went to a follower that had not received it yet. Fix it with read-your-writes: route a user's reads to the leader for a short time after they write.
5. The app checks the cache, on a miss reads the database and stores the result in the cache with a TTL. Deleting on write avoids a race in which two concurrent writers leave the older value in the cache. The next read simply reloads the current value from the database.
6. When a network partition happens, a system must choose between consistency (refusing some requests so that no stale data is served) and availability (answering every request, possibly with stale data). Consistency: account balances, inventory for the last item. Availability: like counts, shopping carts, feeds.
7. A fixed window resets on a clock boundary, so a client can send a full window's allowance at the end of one window and again at the start of the next: twice the limit in a short span. A token bucket has no boundary. It allows a burst of at most its capacity and after that only the refill rate.
8. Writes must succeed with 3 replicas up, so $W = 3$. Overlap needs $W + R > 5$, so $R = 3$. Reads then also survive $N - R = 2$ failures.
9. The read misses and loads the old value from the database. Before it stores that value in the cache, the write updates the database and deletes the (empty) cache key. The read then stores the old value. Nothing corrects it until the entry expires, so the TTL is what limits the damage.
10. A redelivered message charges the customer twice. Make the handler idempotent: attach a unique ID to each charge, and record processed IDs so that a repeat returns the stored result without charging again.
11. (a) and (c). Both start with the leading column `customer_id`, and the second column gives the time range in (a) and the ordering in (c). Query (b) does not filter by customer, so the index cannot be used efficiently.
12. $0.999^4 \approx 0.996$, or 99.6%. That is about 35 hours of downtime per year compared with under 9 hours for a single service.
:::

## Further reading

- [The System Design Primer](https://github.com/donnemartin/system-design-primer) by Donne Martin, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The topic coverage of this chapter follows its outline, and the latency table and the availability figures are adapted from it. The latency numbers originate with Jeff Dean and Peter Norvig. All explanations here are rewritten.
- [Designing Data-Intensive Applications](https://dataintensive.net/) by Martin Kleppmann (paid book). The standard book on replication, partitioning, consistency and stream processing.
- [Site Reliability Engineering: Monitoring Distributed Systems](https://sre.google/sre-book/monitoring-distributed-systems/) by Google. The source of the four golden signals.
- [The Tail at Scale](https://research.google/pubs/the-tail-at-scale/) by Jeffrey Dean and Luiz André Barroso. Why tail latency dominates in systems that fan out.
- [Dynamo: Amazon's Highly Available Key-value Store](https://www.allthingsdistributed.com/2007/10/amazons_dynamo.html) by DeCandia et al. Consistent hashing, quorums and the availability side of CAP in one real system.
- [Consistency Tradeoffs in Modern Distributed Database System Design](https://www.cs.umd.edu/~abadi/papers/abadi-pacelc.pdf) by Daniel Abadi. The paper that introduced PACELC.
- [Tech Interview Handbook: system design](https://www.techinterviewhandbook.org/system-design/) by Yangshun Tay (MIT license). A short preparation guide.
