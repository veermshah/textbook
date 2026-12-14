---
title: "Worked designs"
description: "Five system design case studies worked from requirements to trade-offs: a URL shortener, a news feed, a chat system, a rate limiter and a distributed cache."
seoTitle: "System design examples: URL shortener, feed, chat"
---

# Worked designs

This chapter applies the design method to five classic **system design problems**, each worked from requirements to trade-offs: a URL shortener, a news feed, a chat system, a rate limiter and a distributed cache.

## Where this fits

[System design fundamentals](./fundamentals) explained the building blocks, and [the framework chapter](./interview-framework) gave an order for applying them. This chapter puts both to work in five case studies. Each one was chosen because it is dominated by a different problem:

| Case study | The problem that dominates | Main building blocks |
|---|---|---|
| 1. URL shortener | Generating unique keys, and a very read-heavy path | ID generation, caching |
| 2. News feed | Fan-out: one write becomes many reads | Queues, precomputed caches |
| 3. Chat | Long-lived connections and message ordering | WebSockets, sequence numbers, partitioning |
| 4. Rate limiter | Shared counters updated concurrently | Atomic operations, a shared store |
| 5. Distributed cache | Spreading keys over nodes that come and go | Consistent hashing, replication, eviction |

Read them as case studies, not as answers to memorize. The value is in seeing why each decision follows from the requirements and the numbers. Change a requirement and the design should change with it. Each study ends by saying which decisions would flip.

Every number below that describes users or data sizes is an **assumption** made for the exercise. The arithmetic that follows from the assumptions is exact.

Eight more case studies (crawler, notifications, typeahead, unique IDs, video, proximity search, job scheduler, payments) are in [More worked designs](./more-worked-designs).

## Case study 1: a URL shortener

A user submits a long URL and gets back a short one, such as `https://sho.rt/aZ3kP9q`. Anyone opening the short URL is redirected to the long one.

### Requirements

- Create a short code for a long URL. Optional: custom alias, expiry date.
- Opening a short URL redirects to the original.
- Out of scope: click analytics, user accounts, editing.

Non-functional: redirects must be fast and highly available, because a broken short link breaks every page that uses it. A mapping, once created, must never be lost or change. A new link may take a moment to become visible everywhere.

### Estimates

Assume 100 million new URLs per month, 100 redirects per URL created, and 5 years of retention at about 500 bytes per record.

- Writes: $10^8 / (2.6 \times 10^6\ \text{s}) \approx 40$ per second.
- Reads: 100 times that, about 4,000 per second.
- Records: $10^8 \times 12 \times 5 = 6$ billion.
- Storage: $6 \times 10^9 \times 500$ bytes $= 3$ TB.

Conclusions: writes are trivial. Reads are moderate and heavily skewed toward recent and popular links, so a cache will absorb most of them. Three terabytes is more than is comfortable on one database node, so the store should be partitioned, and since every query is a lookup by code, partitioning by code is free of downsides.

### API and data model

```text
POST /urls     body: long_url, custom_alias?, expires_at?    returns: code
GET  /{code}                                                 returns: 301 or 302 to long_url, or 404
```

One table: `code` (primary key), `long_url`, `created_at`, `expires_at`. The only query is "get by code". There are no joins and no range scans, which is the textbook case for a key-value store or a hash-partitioned table.

### High-level design

<figure>
<svg viewBox="0 0 440 330" width="440" role="img" aria-label="URL shortener architecture with a shorten service using an ID generator and URL store, and a redirect service using a cache and the URL store">
  <defs><marker id="ah-url-shortener" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="160" y="10" width="120" height="34" rx="4"/>
    <rect x="150" y="76" width="140" height="36" rx="4"/>
    <rect x="30" y="150" width="160" height="44" rx="4"/>
    <rect x="250" y="150" width="160" height="44" rx="4"/>
    <rect x="10" y="250" width="110" height="50" rx="4"/>
    <rect x="165" y="250" width="110" height="50" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="320" y="250" width="110" height="50" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <path d="M220 44 L220 74" marker-end="url(#ah-url-shortener)"/>
    <path d="M200 112 L120 148" marker-end="url(#ah-url-shortener)"/>
    <path d="M240 112 L320 148" marker-end="url(#ah-url-shortener)"/>
    <path d="M80 194 L66 248" marker-end="url(#ah-url-shortener)"/>
    <path d="M130 194 L200 248" marker-end="url(#ah-url-shortener)"/>
    <path d="M350 194 L370 248" marker-end="url(#ah-url-shortener)"/>
    <path d="M310 194 L240 248" marker-end="url(#ah-url-shortener)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="220.0" y="31.5">Client</text>
    <text x="220.0" y="98.5">Load balancer</text>
    <text x="110.0" y="168.5" font-weight="600">Shorten service</text>
    <text x="110.0" y="184.5" font-size="12">POST /urls</text>
    <text x="330.0" y="168.5" font-weight="600">Redirect service</text>
    <text x="330.0" y="184.5" font-size="12">GET /{code}</text>
    <text x="65.0" y="271.5" font-weight="600">ID generator</text>
    <text x="65.0" y="287.5" font-size="12">ranges of IDs</text>
    <text x="220.0" y="271.5" font-weight="600">URL store</text>
    <text x="220.0" y="287.5" font-size="12">code to long URL</text>
    <text x="375.0" y="271.5" font-weight="600">Cache</text>
    <text x="375.0" y="287.5" font-size="12">hot codes</text>
    <text x="41.0" y="216.0" font-size="12">1 next ID</text>
    <text x="189.0" y="220.0" font-size="12">2 insert</text>
    <text x="386.0" y="216.0" font-size="12">1 get</text>
    <text x="245.0" y="220.0" font-size="12">2 on miss</text>
  </g>
</svg>
<figcaption>URL shortener. Writes take an ID and store a row. Reads are served from the cache and fall back to the store.</figcaption>
</figure>

### Deep dive: generating codes

How long must a code be? With the 62 characters `a-z`, `A-Z`, `0-9`, a code of length $n$ has $62^n$ values. $62^6 \approx 5.7 \times 10^{10}$ and $62^7 \approx 3.5 \times 10^{12}$. Six characters would fit 6 billion records with little room. Seven characters gives almost 600 times the space needed.

There are three ways to produce codes:

| Approach | How | Problem |
|---|---|---|
| Hash the URL | Take the first 7 characters of a hash of the long URL | Different URLs can collide. Every insert needs a check and a retry path. |
| Random code | Pick 7 random characters | Same collision check |
| Counter | Give each URL the next integer and write it in base 62 | Needs a counter that many servers can share |

Collisions are not rare enough to ignore. Once 6 billion codes exist, a fresh random code is already taken with probability $6 \times 10^9 / 3.5 \times 10^{12} \approx 0.17\%$. That is one insert in 600 needing a retry, which is workable but must be handled correctly with a conditional insert ("insert only if the code is absent").

The counter approach has no collisions by construction, because two different integers always encode to two different strings. Its problem is the counter. A single shared counter is a bottleneck and a single point of failure. The standard fix is **range allocation**: a small coordinator hands each app server a block of, say, one million IDs. The server then assigns IDs from its block in memory with no coordination at all, and asks for a new block when it runs out. If a server crashes, the unused part of its block is lost. That wastes some of a very large space and harms nothing.

```python
import string

ALPHABET = string.digits + string.ascii_lowercase + string.ascii_uppercase   # 62 characters


def base62_encode(n):
    if n == 0:
        return ALPHABET[0]
    chars = []
    while n > 0:
        n, remainder = divmod(n, 62)
        chars.append(ALPHABET[remainder])
    return "".join(reversed(chars))


def base62_decode(code):
    n = 0
    for ch in code:
        n = n * 62 + ALPHABET.index(ch)
    return n


assert base62_encode(0) == "0"
assert base62_encode(61) == "Z"
assert base62_encode(62) == "10"
assert all(base62_decode(base62_encode(n)) == n for n in (0, 1, 61, 62, 12345, 6_000_000_000))
assert len(base62_encode(6_000_000_000)) == 6          # 6 billion fits in 6 characters
assert 62 ** 7 == 3_521_614_606_208                    # capacity of 7 characters
```

Both functions are $O(\log n)$ in the value, which is the number of digits.

Counter-based codes are sequential, so anyone can enumerate every link by counting. If links must not be guessable, pass the integer through a reversible scrambling function before encoding it, or use random codes and accept the collision check.

Snowflake IDs, UUIDv7 and the birthday bound are covered in [More worked designs](./more-worked-designs#case-study-4-a-unique-id-generator).

### Deep dive: the redirect path

A redirect is a lookup by code, and the mapping never changes. That makes it ideal for [cache-aside](./fundamentals#caching): there is no invalidation problem except expiry. Assume the cache holds the 100 million most active links: $10^8 \times 500$ bytes $= 50$ GB, which fits in a small cache cluster.

Two details matter:

- **Unknown codes.** Requests for codes that do not exist always miss the cache and reach the database. Cache the "not found" answer for a short time.
- **301 or 302.** A `301 Moved Permanently` response lets browsers remember the redirect and skip the service next time: less load, but you never see those clicks again and cannot change or expire the link for those users. A `302 Found` sends every click through the service. Choose 302 if analytics or expiry matter, 301 if minimizing load is the goal.

### Trade-offs and what would change the design

- New links are eventually visible on replicas. A user who creates a link and clicks it within a few milliseconds could get a 404, which is avoided by reading from the leader on a cache miss for very new codes, or simply by writing the new mapping into the cache at creation time.
- The ID coordinator is needed only when a server wants a new block, so a short outage is invisible. It still needs a replica.
- If analytics were in scope, each redirect would publish an event to a [log](./fundamentals#message-queues-and-streams) and counting would happen asynchronously. The redirect itself must not wait for it.
- If the write rate were 1,000 times higher, nothing structural would change. That is the benefit of a design with no coordination on the write path.

## Case study 2: a news feed

Users follow other users. Opening the app shows recent posts from the accounts a user follows.

### Requirements

- Publish a post.
- Load the feed: posts from followed accounts, newest first, with pagination.
- Out of scope: ads, search, media processing. Ranking is discussed only briefly.

Non-functional: loading the feed must be fast, since it is the first screen of the product. The feed may be slightly behind: a post appearing a few seconds late is fine. Availability matters more than consistency here.

### Estimates

Assume 100 million DAU. Each opens the feed 10 times a day. One user in five posts once a day. The average account has 200 followers.

- Feed reads: $10^9$ per day, about 12,000 per second.
- Posts: $2 \times 10^7$ per day, about 230 per second.
- Deliveries, if every post is copied to every follower: $2 \times 10^7 \times 200 = 4 \times 10^9$ per day, about 46,000 per second.

The third number is the heart of the problem. Posts are rare, but each post matters to 200 feeds. Somewhere, either at write time or at read time, that multiplication by 200 has to be paid for.

### Two ways to build a feed

**Fan-out on read (pull).** Store posts by author. When a user opens the feed, look up everyone they follow, fetch each account's recent posts, merge by time. Writing a post is one insert. Reading a feed is hundreds of lookups and a merge, repeated 12,000 times per second.

**Fan-out on write (push).** Keep a precomputed feed for every user: a list of post IDs. When someone posts, add the post's ID to the feed of each follower. Reading a feed is one lookup. Writing a post is 200 inserts on average.

| | Fan-out on read | Fan-out on write |
|---|---|---|
| Cost of a post | 1 write | 1 write per follower |
| Cost of a feed load | 1 query per followed account, then a merge | 1 read |
| Freshness | Always current | Delayed by the fan-out queue |
| Wasted work | None | Feeds built for users who never open the app |
| Worst case | A user who follows thousands | An author with millions of followers |

Feed loads outnumber posts by 50 to 1 and are the latency-sensitive operation, so paying at write time is the better default. The work moves from the moment a user is waiting to a background queue where nobody is.

### High-level design

<figure>
<svg viewBox="0 0 440 330" width="440" role="img" aria-label="News feed architecture: a post service saves posts and enqueues fan-out jobs; workers push post IDs into each follower&#x27;s feed cache; the feed service reads the cache and fetches posts">
  <defs><marker id="ah-news-feed" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="20" y="10" width="120" height="34" rx="4"/>
    <rect x="300" y="10" width="120" height="34" rx="4"/>
    <rect x="20" y="80" width="120" height="40" rx="4"/>
    <rect x="300" y="80" width="120" height="40" rx="4"/>
    <rect x="160" y="84" width="120" height="32" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="20" y="160" width="120" height="44" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="160" y="160" width="120" height="44" rx="4"/>
    <rect x="300" y="160" width="120" height="44" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="160" y="240" width="120" height="44" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <path d="M80 44 L80 78" marker-end="url(#ah-news-feed)"/>
    <path d="M360 44 L360 78" marker-end="url(#ah-news-feed)"/>
    <path d="M80 120 L80 158" marker-end="url(#ah-news-feed)"/>
    <path d="M140 100 L158 100" marker-end="url(#ah-news-feed)"/>
    <path d="M220 116 L220 158" marker-end="url(#ah-news-feed)"/>
    <path d="M220 204 L220 238" marker-end="url(#ah-news-feed)"/>
    <path d="M280 182 L298 182" marker-end="url(#ah-news-feed)"/>
    <path d="M340 120 L340 158" marker-end="url(#ah-news-feed)"/>
    <path d="M420 100 L432 100 L432 300 L80 300 L80 206" stroke-dasharray="5 4" marker-end="url(#ah-news-feed)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="80.0" y="31.5">Author</text>
    <text x="360.0" y="31.5">Reader</text>
    <text x="80.0" y="104.5">Post service</text>
    <text x="360.0" y="104.5">Feed service</text>
    <text x="220.0" y="104.5">Queue</text>
    <text x="80.0" y="186.5">Post store</text>
    <text x="220.0" y="186.5">Fan-out workers</text>
    <text x="360.0" y="178.5" font-weight="600">Feed cache</text>
    <text x="360.0" y="194.5" font-size="12">post IDs per user</text>
    <text x="220.0" y="258.5" font-weight="600">Follow graph</text>
    <text x="220.0" y="274.5" font-size="12">who follows whom</text>
    <text x="52.0" y="134.0" font-size="12">1 save</text>
    <text x="182.0" y="216.0" font-size="12">3 followers</text>
    <text x="220" y="74" text-anchor="middle" font-size="12">2 enqueue</text>
    <text x="292" y="224" text-anchor="middle" font-size="12">4 push IDs</text>
    <text x="384" y="144" text-anchor="middle" font-size="12">5 read IDs</text>
    <text x="256" y="318" text-anchor="middle" font-size="12">6 fetch the post bodies for those IDs</text>
  </g>
</svg>
<figcaption>News feed with fan-out on write. Posting does the expensive work once (steps 1 to 4) so that opening the feed is one cache read plus a batch fetch (steps 5 and 6).</figcaption>
</figure>

The post service stores the post and puts a message on a [queue](./fundamentals#message-queues-and-streams). Fan-out workers read the message, fetch the author's followers, and add the post ID to each follower's list in the feed cache. The feed service reads a user's list of IDs and fetches the post bodies in one batch.

The feed cache stores IDs only, never post content. That keeps it small and means an edited or deleted post is handled in one place. Size: keep the newest 500 IDs per user at 8 bytes each, which is 4 KB per user. For 100 million active users that is 400 GB before overhead, which fits in a partitioned in-memory store keyed by user ID.

### Deep dive: accounts with millions of followers

Averages hide the hard case. An account with 50 million followers turns one post into 50 million inserts. If the workers can do 100,000 inserts per second in total, that single post takes over 8 minutes to deliver and delays everyone else's posts in the queue behind it.

The fix is a **hybrid**. Push for ordinary accounts. For accounts above a follower threshold, do not fan out at all. When a user loads the feed, the feed service takes the precomputed list and merges in recent posts from the few very large accounts that user follows, which are fetched by pull. A user follows a handful of such accounts at most, so the read cost stays small, and the pathological write is gone.

Other details that complete the design:

- **Inactive users.** Skip fan-out for users who have not opened the app in weeks. If they return, build their feed once by pull.
- **Pagination.** Page with a cursor ("posts older than ID X"), not with an offset. New posts arriving at the top would shift offsets and cause duplicates or gaps.
- **Loss of the feed cache.** The cache is derived data. The posts and the follow graph are the source of truth, so any feed can be rebuilt by pull.
- **Ranking.** A ranked feed replaces "newest first" with a score per post. The structure stays the same: the precomputed list becomes the candidate set and a ranking step orders it at read time. [ML system design](./ml-system-design) picks this up.

### Trade-offs and what would change the design

- Feeds are eventually consistent. A post can appear in one follower's feed seconds before another's. For a social feed nobody can tell.
- Unfollowing leaves old post IDs in a feed until they are filtered at read time or age out.
- If the product were a small workplace tool with a few hundred users per organization, fan-out on read with one indexed query would be simpler and entirely sufficient. The push design is a response to the numbers, not a default.

## Case study 3: a chat system

Users exchange messages in one-to-one and small group conversations, in real time.

### Requirements

- Send and receive messages in real time, one-to-one and in groups of up to a few hundred.
- Messages are delivered to users who were offline when they come back.
- Show delivery status and whether a contact is online.
- Out of scope: media, end-to-end encryption, very large channels.

Non-functional: low delivery latency (well under a second), no message lost once the sender sees it as sent, and messages in a conversation shown in the same order to everyone.

### Estimates

Assume 50 million DAU, 40 messages per user per day at about 100 bytes each, and 10 million users connected at the busiest moment.

- Messages: $2 \times 10^9$ per day, about 23,000 per second.
- Storage: $2 \times 10^9 \times 100$ bytes $= 200$ GB per day, about 73 TB per year.
- Connections: 10 million open at once. If one gateway server holds 100,000 connections (an assumption that depends on memory per connection), that is 100 gateways.

Conclusions: this is write-heavy, the data is large and time-ordered, and the system must hold millions of idle connections. Each of those three shapes one part of the design.

### How does the server reach the client?

In normal HTTP the client asks and the server answers. Chat needs the server to speak first.

| Technique | How it works | Cost |
|---|---|---|
| Polling | Client asks "anything new?" every few seconds | Most requests return nothing. Delay up to the interval. |
| Long polling | Server holds the request open until there is a message | One request per message, reconnect each time |
| WebSocket | One connection stays open and both sides send at will | The server must keep state for every open connection |

WebSockets fit chat. The price is that the gateway servers are **stateful**: each knows which users are connected to it. That is the opposite of the stateless servers that make scaling easy, and the design has to work around it.

### High-level design

<figure>
<svg viewBox="0 0 440 350" width="440" role="img" aria-label="Chat architecture: clients connect by WebSocket to gateways; a chat service stores messages, looks up the recipient&#x27;s gateway in a session registry and delivers, or sends a push notification if offline">
  <defs><marker id="ah-chat" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="20" y="10" width="110" height="34" rx="4"/>
    <rect x="310" y="10" width="110" height="34" rx="4"/>
    <rect x="20" y="90" width="110" height="44" rx="4"/>
    <rect x="310" y="90" width="110" height="44" rx="4"/>
    <rect x="160" y="90" width="120" height="44" rx="4"/>
    <rect x="160" y="170" width="120" height="44" rx="4"/>
    <rect x="10" y="270" width="120" height="50" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="160" y="270" width="120" height="50" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="310" y="270" width="120" height="50" rx="4"/>
    <path d="M75 44 L75 88" marker-end="url(#ah-chat)"/>
    <path d="M110 134 L165 168" marker-end="url(#ah-chat)"/>
    <path d="M220 214 L220 268" marker-end="url(#ah-chat)"/>
    <path d="M180 214 L90 268" marker-end="url(#ah-chat)"/>
    <path d="M275 170 L330 136" marker-end="url(#ah-chat)"/>
    <path d="M365 88 L365 46" marker-end="url(#ah-chat)"/>
    <path d="M260 214 L350 268" stroke-dasharray="5 4" marker-end="url(#ah-chat)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="75.0" y="31.5">Alice</text>
    <text x="365.0" y="31.5">Bob</text>
    <text x="75.0" y="108.5" font-weight="600">Gateway 1</text>
    <text x="75.0" y="124.5" font-size="12">WebSockets</text>
    <text x="365.0" y="108.5" font-weight="600">Gateway 2</text>
    <text x="365.0" y="124.5" font-size="12">WebSockets</text>
    <text x="220.0" y="108.5" font-weight="600">Presence</text>
    <text x="220.0" y="124.5" font-size="12">heartbeats</text>
    <text x="220.0" y="196.5">Chat service</text>
    <text x="70.0" y="291.5" font-weight="600">Session registry</text>
    <text x="70.0" y="307.5" font-size="12">user to gateway</text>
    <text x="220.0" y="291.5" font-weight="600">Message store</text>
    <text x="220.0" y="307.5" font-size="12">by conversation</text>
    <text x="370.0" y="291.5" font-weight="600">Push service</text>
    <text x="370.0" y="307.5" font-size="12">offline users</text>
    <text x="47.0" y="61.0" font-size="12">1 send</text>
    <text x="123.5" y="158.0" font-size="12">2</text>
    <text x="252.0" y="254.0" font-size="12">3 persist</text>
    <text x="85.0" y="230.0" font-size="12">4 where is Bob?</text>
    <text x="338.5" y="166.0" font-size="12">5 deliver</text>
    <text x="377.0" y="70.0" font-size="12">6</text>
    <text x="337.0" y="228.0" font-size="12">or push</text>
    <text x="220" y="342" text-anchor="middle" font-size="12">Each client holds one long-lived connection to a gateway</text>
  </g>
</svg>
<figcaption>Chat. Gateways hold the connections. The chat service persists each message, looks up where the recipient is connected, and delivers it.</figcaption>
</figure>

- **Gateways** hold the WebSocket connections and do nothing else. They are kept simple so that they can hold many connections and restart quickly.
- The **session registry** is a fast key-value store that maps each connected user to the gateway holding their connection. It is how the rest of the system finds a user.
- The **chat service** is stateless. For each message it assigns the order, stores the message, and routes it.
- The **message store** holds conversation history.

The path of one message from Alice to Bob: Alice's client sends it over her connection. Her gateway passes it to the chat service, which stores it and only then acknowledges to Alice. The service looks Bob up in the session registry and forwards the message to his gateway, which writes it to his connection. If Bob has no connection, the message is already safe in the store, and a push notification is sent.

### Deep dive: ordering and delivery

**Ordering.** Client clocks cannot be trusted. Two phones can disagree by seconds, so sorting by the sender's timestamp can show a reply above the message it answers. The chat service assigns each message a **sequence number that increases within its conversation**. Every client sorts by it, so everyone sees the same order. Ordering is only needed within a conversation, never across conversations, which is what keeps it cheap: a counter per conversation, not one for the world.

**No loss.** A message is acknowledged to the sender only after it is durably stored. If the acknowledgment does not arrive, the client resends.

**No duplicates.** Resending creates the risk of storing a message twice. Each message carries an ID generated by the client, and the server ignores an ID it has already stored. This is an [idempotency key](./fundamentals#idempotency).

**Catching up.** Each client remembers the last sequence number it has seen in each conversation. On reconnecting it asks for everything after that number. The same mechanism serves a user returning from a week offline, a phone coming out of a tunnel, and a second device being switched on. Live delivery over the WebSocket is then only an optimization: even if a live message is dropped, the next sync repairs it.

### Deep dive: storing messages

The queries are "the latest 50 messages of conversation C" and "messages of conversation C after sequence number N". Both are range scans within one conversation.

So the **partition key is the conversation ID** and rows within a partition are **sorted by sequence number**. Each query touches one partition and reads adjacent rows. The write volume and the append-only pattern suit a wide-column store built on [LSM trees](./fundamentals#indexes). At 73 TB per year the data needs many nodes, and conversation ID spreads it evenly because no single small-group conversation is large.

### Deep dive: presence and failures

**Presence.** Each client sends a heartbeat every few seconds. The presence service stores "user is online" with a short expiry and refreshes it on each heartbeat. If heartbeats stop, the entry expires and the user shows as offline, with no explicit disconnect needed. Telling every contact about every change would be a large fan-out, so clients only receive presence for the contacts currently on screen.

**A gateway dies.** Its 100,000 clients lose their connections and reconnect to other gateways. If they all retry at once they can overload the survivors, so clients reconnect with [backoff and jitter](./fundamentals#idempotency). After reconnecting, each syncs by sequence number. No message is lost, because nothing lived only on the gateway.

### Trade-offs and what would change the design

- A group message is delivered once per member. That is fine for a few hundred members. A channel with a million members is a fan-out problem like the news feed, and would use a different path.
- The session registry can be briefly wrong: a user reconnects to another gateway while a message is routed to the old one. The sync on reconnect covers this.
- If messages had to be end-to-end encrypted, the server could no longer read content, but ordering, storage and routing would work the same way on opaque payloads.

## Case study 4: a rate limiter

A component that decides, for each incoming API request, whether the caller is within its allowance. The algorithms are in [Rate limiting](./fundamentals#rate-limiting). This study is about making one work across many servers.

### Requirements

- Limit requests per client (user ID, API key or IP address), with different rules per endpoint.
- Tell rejected clients when they can retry.
- Out of scope: detecting abuse by content, billing.

Non-functional: the check runs on every request, so it must add very little latency, a millisecond or two at most. It must be accurate enough that the limit means something. And if the limiter itself breaks, it must not take the whole API down with it.

### Estimates

Assume 10 million active clients and 100,000 requests per second across the API.

- State: a token bucket needs two numbers per client, a token count and a timestamp. With key and overhead, call it 100 bytes. $10^7 \times 100$ bytes $= 1$ GB. It fits in memory on one machine.
- Operations: one read-and-update per request, so 100,000 per second.

Conclusion: the data is tiny. The difficulty is purely that many servers update the same small counters at the same time.

### Why this is harder than one process

Run the [token bucket from the fundamentals chapter](./fundamentals#rate-limiting) inside each of 10 gateway servers, and each server sees a tenth of a client's traffic. With independent buckets, a limit of 100 per minute becomes up to 1,000 per minute. The counters must be shared.

<figure>
<svg viewBox="0 0 440 250" width="440" role="img" aria-label="Client calls an API gateway with rate limiter middleware that checks counters in a shared store, forwards allowed requests to services, and returns 429 when over the limit">
  <defs><marker id="ah-rate-limiter" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="20" width="90" height="36" rx="4"/>
    <rect x="150" y="10" width="140" height="56" rx="4"/>
    <rect x="340" y="20" width="90" height="36" rx="4"/>
    <rect x="150" y="130" width="140" height="44" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="150" y="206" width="140" height="34" rx="4" stroke-dasharray="5 4"/>
    <rect x="4" y="110" width="128" height="34" rx="4" stroke-dasharray="5 4"/>
    <path d="M100 38 L148 38" marker-end="url(#ah-rate-limiter)"/>
    <path d="M290 38 L338 38" marker-end="url(#ah-rate-limiter)"/>
    <path d="M220 66 L220 128" marker-end="url(#ah-rate-limiter)"/>
    <path d="M220 204 L220 176" marker-end="url(#ah-rate-limiter)"/>
    <path d="M150 60 L72 108" stroke-dasharray="5 4" marker-end="url(#ah-rate-limiter)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="55.0" y="42.5">Client</text>
    <text x="220.0" y="26.5" font-weight="600">API gateway</text>
    <text x="220.0" y="42.5" font-size="12">rate limiter</text>
    <text x="220.0" y="58.5" font-size="12">middleware</text>
    <text x="385.0" y="42.5">Services</text>
    <text x="220.0" y="148.5" font-weight="600">Counter store</text>
    <text x="220.0" y="164.5" font-size="12">Redis, per key</text>
    <text x="220.0" y="227.5">Rules config</text>
    <text x="68.0" y="131.5">429 + Retry-After</text>
    <text x="314.0" y="27.0" font-size="12">allowed</text>
    <text x="276.0" y="92.0" font-size="12">check and update</text>
    <text x="77.0" y="79.0" font-size="12">over limit</text>
  </g>
</svg>
<figcaption>A rate limiter as gateway middleware. Every gateway instance shares counters in one store, so the limit holds across the fleet.</figcaption>
</figure>

The limiter runs as middleware in the API gateway and keeps its counters in a shared in-memory store such as Redis. That fixes the fleet-wide limit and creates a new problem.

### Deep dive: the race

The naive logic is: read the count, compare it with the limit, write back count plus one. Two gateways can interleave:

| Step | Gateway 1 | Gateway 2 |
|---|---|---|
| 1 | Reads count = 99 | |
| 2 | | Reads count = 99 |
| 3 | 99 is under 100: allow, write 100 | |
| 4 | | 99 is under 100: allow, write 100 |

Two requests were allowed and the counter shows one. Under load this lets clients through well past their limit.

The fix is to make read-check-update a single **atomic** step inside the store, so that no other operation can run in the middle. There are two common ways. For simple counters, an atomic increment command returns the new value, and the gateway compares that. For a token bucket, the whole refill-and-take calculation is sent to the store as a small script that the store runs without interleaving anything else.

### Deep dive: a good approximation

The sliding window counter gets close to exact with only two numbers per client. It keeps a count for the current fixed window and for the previous one, and estimates the count over the last full window length by weighting the previous window by how much of it still overlaps.

Example with a limit of 100 per minute. The previous minute had 80 requests. The current minute has had 30 so far, and we are 15 seconds into it. The sliding minute covers 45 seconds of the previous window, three quarters of it:

$$30 + 80 \times 0.75 = 90$$

90 is under 100, so the request is allowed. The estimate assumes requests in the previous window were evenly spread, which is not exactly true but is close enough in practice, and it removes the [boundary burst](./fundamentals#rate-limiting) of the plain fixed window.

```python
class SlidingWindowCounter:
    def __init__(self, limit, window):
        self.limit = limit
        self.window = window          # window length in seconds
        self.current_index = 0        # which fixed window "now" falls in
        self.current = 0
        self.previous = 0

    def _roll(self, now):
        index = int(now // self.window)
        if index == self.current_index + 1:
            self.previous, self.current = self.current, 0
        elif index > self.current_index + 1:
            self.previous, self.current = 0, 0
        self.current_index = index

    def estimate(self, now):
        self._roll(now)
        elapsed_fraction = (now % self.window) / self.window
        return self.current + self.previous * (1 - elapsed_fraction)

    def allow(self, now):
        if self.estimate(now) >= self.limit:
            return False
        self.current += 1
        return True


def test_sliding_window_matches_the_worked_example():
    limiter = SlidingWindowCounter(limit=100, window=60)
    limiter.previous, limiter.current, limiter.current_index = 80, 30, 1
    assert limiter.estimate(now=75) == 90          # 15 s into window 1: 30 + 80 * 0.75
    assert limiter.allow(now=75) is True


def test_sliding_window_blocks_the_boundary_burst():
    limiter = SlidingWindowCounter(limit=100, window=60)
    assert sum(limiter.allow(now=59.0) for _ in range(150)) == 100    # end of window 0
    assert sum(limiter.allow(now=60.0) for _ in range(150)) == 0      # a fixed window would allow 100 more
    assert sum(limiter.allow(now=90.0) for _ in range(150)) == 50     # half the old window still counts
```

### Deep dive: latency and failure

**Latency.** A call to a store in the same datacenter costs about half a millisecond, which meets the budget. If even that is too much, each gateway can take a small batch of tokens from the shared store, say 10 at a time, and spend them locally. Most requests then need no network call. The cost is accuracy: tokens sitting unused on one gateway are unavailable to the others.

**When the store is unreachable.** There are two choices. **Fail open**: allow all requests. The API stays up but is unprotected for a while. **Fail closed**: reject all requests. The backend is protected but the limiter has caused a full outage. Most public APIs fail open, because an outage of the limiter should not be an outage of the product. A limiter that guards something expensive or dangerous, such as login attempts or payment calls, should fail closed.

**Several regions.** One global counter means a cross-region round trip on every request, which the latency budget does not allow. The usual answer is a separate limit per region, or counters that are synchronized between regions in the background and are therefore approximate.

**The response.** A rejected request gets status `429 Too Many Requests` and a `Retry-After` header. Well-behaved clients wait that long and then retry with backoff.

### Trade-offs and what would change the design

- Accuracy against cost is the central trade. Exact limits need a log of every request. Approximate limits need two numbers.
- The shared store is now on the path of every request. It needs replicas and the fail-open decision above.
- If limits only needed to hold per server, for example to protect each machine from overload, in-process buckets with no shared store would be simpler and faster.

## Case study 5: a distributed cache

An in-memory key-value store spread over many machines, in the style of Memcached or Redis. This is the block that the other four studies used as a box. Here is what is inside the box.

### Requirements

- `get(key)`, `set(key, value, ttl)`, `delete(key)`.
- More data than fits on one machine, and more requests than one machine can serve.
- Out of scope: persistence to disk, queries by anything other than key.

Non-functional: sub-millisecond work per operation on the server. Losing a node must not lose the whole cache. The cache is **not the source of truth**: any entry can be rebuilt from the database, so losing some data is acceptable. That last requirement is what permits most of the simplifications below.

### Estimates

Assume 200 million entries of about 1 KB each and 500,000 operations per second at peak.

- Memory: $2 \times 10^8 \times 1$ KB $= 200$ GB.
- If a node has 64 GB of memory and about 50 GB is usable for data, the data needs 4 nodes.
- If one node serves about 100,000 operations per second (an assumption that depends on hardware and value size), the load needs 5 nodes.

Take 8 nodes for headroom. Then the loss of one node removes one eighth of the cache, 12.5%.

### One node

Inside one node the cache is the [LRU structure from the fundamentals chapter](./fundamentals#caching): a hash table for $O(1)$ lookup, plus a doubly linked list ordered by recency for $O(1)$ eviction. Three additions make it a server:

- **Expiry.** Each entry stores its expiry time. Checking every entry constantly would be too slow, so expiry is done two ways at once: an expired entry found during a `get` is deleted on the spot, and a background task regularly samples entries and deletes the expired ones.
- **Concurrency.** Many clients talk to one node at once. One approach is a single thread that handles all operations one at a time, which needs no locks and makes every operation atomic. Redis executes commands this way. The other is several threads with locks on parts of the hash table, which uses all the cores. Memcached works this way.
- **Memory limit.** When memory is full, the node evicts by its policy, normally LRU, before accepting a new entry.

### Many nodes

<figure>
<svg viewBox="0 0 440 290" width="440" role="img" aria-label="An app server with a cache client that uses a hash ring to choose among three cache nodes, each with an asynchronous replica, plus a membership service">
  <defs><marker id="ah-dist-cache" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="130" y="10" width="180" height="50" rx="4"/>
    <rect x="10" y="120" width="120" height="40" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="160" y="120" width="120" height="40" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="310" y="120" width="120" height="40" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="10" y="200" width="120" height="36" rx="16"/>
    <rect x="160" y="200" width="120" height="36" rx="16"/>
    <rect x="310" y="200" width="120" height="36" rx="16"/>
    <rect x="130" y="254" width="180" height="30" rx="4" stroke-dasharray="5 4"/>
    <path d="M190 60 L80 118" marker-end="url(#ah-dist-cache)"/>
    <path d="M220 60 L220 118" marker-end="url(#ah-dist-cache)"/>
    <path d="M250 60 L360 118" marker-end="url(#ah-dist-cache)"/>
    <path d="M70 160 L70 198" marker-end="url(#ah-dist-cache)"/>
    <path d="M220 160 L220 198" marker-end="url(#ah-dist-cache)"/>
    <path d="M370 160 L370 198" marker-end="url(#ah-dist-cache)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="220.0" y="31.5" font-weight="600">App server</text>
    <text x="220.0" y="47.5" font-size="12">cache client: hash ring</text>
    <text x="70.0" y="144.5">Node A</text>
    <text x="220.0" y="144.5">Node B</text>
    <text x="370.0" y="144.5">Node C</text>
    <text x="70.0" y="222.5">Replica A&#x27;</text>
    <text x="220.0" y="222.5">Replica B&#x27;</text>
    <text x="370.0" y="222.5">Replica C&#x27;</text>
    <text x="220.0" y="273.5">Membership service</text>
    <text x="258.0" y="174.0" font-size="12">async copy</text>
    <text x="376" y="78" text-anchor="middle" font-size="12">the key picks a node</text>
  </g>
</svg>
<figcaption>A distributed cache. The client hashes each key onto a ring to pick a node. Each node has a replica, and a membership service tells clients which nodes are alive.</figcaption>
</figure>

Which node holds a key? Every client must give the same answer, and the answer should change as little as possible when nodes are added or removed. That is exactly what [consistent hashing](./fundamentals#consistent-hashing) provides. With 8 nodes and modulo hashing, adding a ninth node would change the home of about 8 keys in 9, which empties most of the cache in one moment. On a ring, the ninth node takes about one ninth of the keys and the rest stay put.

Where the ring lives is a design choice:

| Where routing happens | Advantage | Cost |
|---|---|---|
| In the client library | One network hop. No extra servers. | Every client must learn about membership changes |
| In a proxy | Clients stay simple | An extra hop, and the proxy needs redundancy |
| In the nodes | Any node accepts any request and redirects or forwards | More complex nodes |

### Deep dive: when a node fails

Without replicas, a failed node means its share of keys all miss at once. With 8 nodes, 12.5% of reads suddenly reach the database. Whether that is survivable depends on how much spare capacity the database has, which is a number to know before it happens. Two protections:

**Replicas.** Each node copies its writes to a replica asynchronously. When the node fails, the replica takes over with a nearly complete copy. Asynchronous copying means the last few writes can be lost. For a cache that is acceptable: a missing entry is only a cache miss. This is the non-functional requirement doing its work, since a database could not make the same choice so easily.

**Agreement on membership.** Clients must agree on which nodes are alive. If half the clients think node B is dead and half think it is alive, they read and write the same key in two different places, and stale values appear. A small, strongly consistent membership service keeps the list of live nodes, and clients subscribe to changes. This is a case of using a [CP system](./fundamentals#consistency-models-cap-and-pacelc) for a tiny amount of critical data so that the large AP system around it behaves.

### Deep dive: hot keys and stampedes

Consistent hashing spreads **keys** evenly. It does not spread **traffic** evenly if one key is far more popular than the rest. A single hot key can saturate its node no matter how many nodes exist. The remedies are to keep a very short-lived local copy of hot keys inside each app server, or to store the key under several names (`key#1` to `key#8`) on different nodes and have readers pick one at random.

When a hot key expires, every request for it misses at once and they all try to rebuild it from the database. This is the [stampede](./fundamentals#caching) from the fundamentals chapter. The cache can help by letting only the first caller rebuild while the others wait briefly or receive the old value.

### Trade-offs and what would change the design

- The design gives up durability and strict consistency to get speed and simplicity. That is sound only because another system holds the truth.
- Replicas double the memory bill. A cache whose loss the database can absorb may run without them.
- If the cache were promoted to a primary store, with no database behind it, everything in the failure section would have to change: synchronous replication or quorums, persistence, and careful failover. It would then be a database, with a database's costs.

## What the five have in common

Each study started from requirements and a few numbers, and in each one a single number pointed at the hard part: the 100 to 1 read ratio, the 200 followers per post, the 10 million open connections, the 10 gateways sharing one counter, the one eighth of keys lost with a node. The designs differ, but the reasoning repeats:

1. Find where the multiplication happens and decide when to pay for it.
2. Make the common operation cheap, even if a rare one gets more expensive.
3. Keep one source of truth, and treat everything else as derived data that can be rebuilt.
4. Assume retries and duplicates, and make them harmless.
5. For each component, decide in advance what happens when it fails.

## Common traps

- **Memorizing an architecture.** The same product at a different scale needs a different design. Start from the numbers every time.
- **Designing for the average.** The account with 50 million followers and the one hot key are what break systems.
- **Trusting client clocks** for ordering.
- **Read-then-write on shared counters** without an atomic operation.
- **Treating a cache as durable.** If nothing else holds the data, it is a database and needs to be designed as one.
- **Forgetting the unhappy path.** What does the client see when a component is down?

## Explain it simply

A URL shortener is a coat check: you hand over a long coat, get a small numbered ticket, and the only hard part is never giving two people the same number. A news feed is a newspaper delivered to your door: someone did the work of assembling it before you woke up, so reading it takes no time, though delivering one paper to fifty million doors needs a different plan. Chat is a phone line that stays open, with numbered messages so that both sides agree on the order. A rate limiter is a bouncer with a clicker, and the difficulty is that there are ten doors and ten bouncers who must share one count. A distributed cache is a row of lockers with a rule that tells everyone which locker holds what, chosen so that adding a locker does not force everyone to move their things.

## Practice questions

1. A URL shortener must store 6 billion links. Why are 7 base-62 characters enough, and what is the advantage of counter-based codes over random ones?
2. In the URL shortener, what breaks if a single database row holds the global counter, and how does range allocation fix it?
3. For a news feed, compare the cost of a post and the cost of a feed load under fan-out on write and fan-out on read. Why is the hybrid needed?
4. Why does the feed cache store post IDs and not post content?
5. In the chat design, why are messages ordered by a server-assigned sequence number per conversation and not by the time on the sender's phone?
6. A chat client's acknowledgment is lost and it resends the message. What prevents the message from appearing twice?
7. Two gateways each read a counter of 99 against a limit of 100 and both allow a request. Name the bug and the fix.
8. A sliding window counter has a limit of 50 per minute. The previous window had 40 requests, the current one has 20, and 30 seconds of the current window have passed. Is the next request allowed?
9. A distributed cache has 10 nodes and no replicas. One node fails. What fraction of reads now miss, and where does that load go? What changes if node selection used `hash(key) % N`?
10. Why is it acceptable for a cache to replicate asynchronously and lose recent writes on failover, when the same choice would be questionable for a database of account balances?

::: details Answers
1. $62^7 \approx 3.5 \times 10^{12}$, almost 600 times more than 6 billion. Counter-based codes are unique by construction, so inserts need no collision check or retry.
2. Every write in the system would update that one row, making it a bottleneck and a single point of failure. With range allocation each server reserves a large block of IDs in one operation and then issues IDs from memory, so the shared counter is touched once per block and not once per URL.
3. Fan-out on write: a post costs one insert per follower and a feed load costs one read. Fan-out on read: a post costs one insert and a feed load costs a query per followed account plus a merge. Feed loads are far more frequent, so push is the default. The hybrid is needed because an account with millions of followers makes a single post cost millions of inserts, so those accounts are merged in at read time.
4. IDs are small, so the cache stays small. Content lives in one place, so an edit or a deletion takes effect everywhere without touching millions of feeds.
5. Phone clocks disagree, so sender timestamps can put a reply before the message it answers and can order messages differently for different users. A per-conversation sequence number assigned in one place gives every participant the same order.
6. The message carries a client-generated ID. The server recognizes an ID it has already stored and returns the earlier result without storing a second copy.
7. A race condition from a non-atomic read-then-write. Make the check and the update one atomic operation in the shared store: an atomic increment whose result is compared with the limit, or a script that the store runs without interleaving.
8. Half of the previous window still overlaps: $20 + 40 \times 0.5 = 40$. That is below 50, so it is allowed.
9. About one tenth of reads miss and fall through to the database until the entries are rebuilt on other nodes. With modulo hashing, removing a node changes $N$, so nearly every key maps to a different node and almost the whole cache misses at once.
10. A cache is not the source of truth. A lost entry is only a cache miss and is rebuilt from the database. A lost balance update is lost money with nothing to rebuild it from.
:::

## Further reading

- [The System Design Primer](https://github.com/donnemartin/system-design-primer) by Donne Martin, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Its solved problems (a URL-shortening paste service, a social timeline, a key-value cache) were used to check coverage. The designs, numbers and text here are original.
- [Scaling Memcache at Facebook](https://www.usenix.org/conference/nsdi13/technical-sessions/presentation/nishtala) by Nishtala et al. A real distributed cache at very large scale, including stampedes, hot keys and failures.
- [Dynamo: Amazon's Highly Available Key-value Store](https://www.allthingsdistributed.com/2007/10/amazons_dynamo.html) by DeCandia et al. Consistent hashing with virtual nodes and membership in a production system.
- [Scaling your API with rate limiters](https://stripe.com/blog/rate-limiters) by Paul Tarjan at Stripe. Which limiters a real API runs, and why they fail open.
- [How we built rate limiting capable of scaling to millions of domains](https://blog.cloudflare.com/counting-things-a-lot-of-different-things/) by Julien Desgats at Cloudflare. The sliding window counter in production.
- [Designing Data-Intensive Applications](https://dataintensive.net/) by Martin Kleppmann (paid book). Chapter 1 discusses the fan-out trade for timelines.
