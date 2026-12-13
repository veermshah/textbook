---
title: "More worked designs"
description: "Eight more system designs worked end to end: web crawler, notifications, typeahead, unique IDs, video, proximity search, job scheduler and payments."
seoTitle: "System design examples: crawler, typeahead, payments"
---

# More worked designs

This chapter works through eight more **system design case studies** from requirements to trade-offs: a web crawler, a notification system, search typeahead, a unique ID generator, video upload and streaming, proximity search, a distributed job scheduler and a payment system. Each one is chosen because a different hard problem dominates it.

## Where this fits

[Worked designs](./worked-designs) applied [the design method](./interview-framework) to five problems. This chapter uses the same structure for eight more: requirements, estimates, API, data model, a high-level diagram, deep dives on the two hardest parts, trade-offs, and what would change the design. The building blocks all come from [System design fundamentals](./fundamentals), and the small pieces of each design are written out in runnable Python so the key mechanism can be read, run and tested.

| Case study | The problem that dominates | Main ideas |
|---|---|---|
| 1. Web crawler | An unbounded graph, and being polite to other people's servers | Frontier with per-host queues, Bloom filters |
| 2. Notifications | One request becomes millions of messages to flaky outside providers | Fan-out, priorities, retries, deduplication |
| 3. Typeahead | A lookup on every keystroke within a few milliseconds | Tries with precomputed top-k, offline builds |
| 4. Unique IDs | Uniqueness without coordination | Bit layouts, clocks, the birthday bound |
| 5. Video | Huge files in, enormous bandwidth out | Resumable uploads, transcoding, adaptive bitrate, CDN |
| 6. Proximity search | "Near" is two-dimensional, indexes are one-dimensional | Geohash, quadtrees, S2 |
| 7. Job scheduler | Running every job on time exactly once, when anything can crash | Leases, fencing tokens, timing wheels |
| 8. Payments | Money must never be created, lost or moved twice | Idempotency, double-entry ledgers, reconciliation |

As before, every number describing users, traffic or sizes is an **assumption** made for the exercise, and the arithmetic that follows is exact. The goal is to see why each decision follows from the requirements, so that a change in a requirement leads you to the right change in the design.

## Case study 1: a web crawler

A crawler starts from a set of seed URLs, downloads each page, extracts its links, and repeats, building a copy of a large part of the web for a search engine or a dataset.

### Requirements

- Download pages starting from seed URLs and follow links to find more.
- Store each page's content and when it was fetched.
- Revisit pages so the copy stays fresh, more often for pages that change often.
- Out of scope: indexing and ranking, running JavaScript to render pages, images and video.

Non-functional: **politeness** comes first. A crawler must obey `robots.txt` and must never send a site more requests than it can comfortably serve. Then **robustness**: the web is full of malformed HTML, servers that never answer, and pages designed to trap crawlers. Then **scale**: the frontier of unvisited URLs grows much faster than pages can be fetched.

### Estimates

Assume 1 billion pages per month, an average page of 100 KB, and 50 links per page.

- Fetch rate: $10^9 / (2.6 \times 10^6\ \text{s}) \approx 400$ pages per second.
- Bandwidth: $400 \times 100\ \text{KB} = 40$ MB/s, about 320 Mbit/s.
- Storage: $10^9 \times 100$ KB $= 100$ TB per month before compression.
- Links discovered: $400 \times 50 = 20{,}000$ per second, each of which must be checked against every URL seen before.
- Concurrency: if a fetch takes 2 seconds on average (slow servers dominate), then by Little's law $400 \times 2 = 800$ fetches are in flight at any moment. That is a few machines of asynchronous I/O, not a large fleet.
- Politeness: if each host may be fetched at most once per second, then 400 pages per second needs **at least 400 different hosts in progress at all times**. A single site with a million pages would take $10^6$ seconds, about 11.6 days, on its own.

Conclusions: CPU is not the problem. The design is shaped by two numbers. 20,000 "have we seen this URL?" checks per second against billions of URLs need a compact membership structure. And the politeness limit forces the crawler to interleave many hosts, which means the queue of URLs cannot be a simple first-in first-out list.

### API and data model

A crawler has no public API. Its control surface is internal:

```text
POST /crawls          body: seeds, scope rules, max_pages     returns: crawl_id
GET  /crawls/{id}     returns: pages fetched, frontier size, errors by type
GET  /pages?url=...   returns: latest stored copy and fetch metadata
```

- **URL table**: `url_hash` (key), `url`, `last_fetched`, `next_due`, `status`, `content_hash`. Looked up by hash, scanned by `next_due` for recrawls.
- **Host table**: `host` (key), parsed `robots.txt` rules and when they were fetched, crawl delay, `next_allowed_time`.
- **Content**: compressed page bodies in object storage, keyed by content hash, so identical pages are stored once.

### High-level design

<figure>
<svg viewBox="0 0 360 330" width="360" role="img" aria-label="Web crawler: seed URLs enter the URL frontier; fetchers take URLs from it using DNS and robots caches; a parser saves pages to the content store and sends extracted links through a URL filter and seen set back into the frontier">
  <defs><marker id="ah-crawler" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="10" width="104" height="34" rx="4"/>
    <rect x="10" y="84" width="104" height="44" rx="4"/>
    <rect x="128" y="84" width="104" height="44" rx="4"/>
    <rect x="246" y="84" width="104" height="44" rx="14" fill="currentColor" fill-opacity="0.08"/>
    <rect x="10" y="178" width="104" height="44" rx="4"/>
    <rect x="128" y="178" width="104" height="44" rx="4"/>
    <rect x="246" y="178" width="104" height="44" rx="14" fill="currentColor" fill-opacity="0.08"/>
    <rect x="10" y="272" width="104" height="44" rx="14" fill="currentColor" fill-opacity="0.08"/>
    <path d="M62 44 L62 82" marker-end="url(#ah-crawler)"/>
    <path d="M114 106 L126 106" marker-end="url(#ah-crawler)"/>
    <path d="M232 100 L244 100" marker-end="url(#ah-crawler)"/>
    <path d="M244 114 L234 114" marker-end="url(#ah-crawler)"/>
    <path d="M180 128 L180 176" marker-end="url(#ah-crawler)"/>
    <path d="M232 200 L244 200" marker-end="url(#ah-crawler)"/>
    <path d="M126 200 L116 200" marker-end="url(#ah-crawler)"/>
    <path d="M50 178 L50 130" marker-end="url(#ah-crawler)"/>
    <path d="M62 222 L62 270" marker-end="url(#ah-crawler)"/>
    <path d="M76 270 L76 224" marker-end="url(#ah-crawler)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="62" y="31.5">Seed URLs</text>
    <text x="62" y="103" font-weight="600">URL frontier</text>
    <text x="62" y="119" font-size="12">per-host queues</text>
    <text x="180" y="103" font-weight="600">Fetchers</text>
    <text x="180" y="119" font-size="12">HTTP workers</text>
    <text x="298" y="103" font-weight="600">DNS, robots</text>
    <text x="298" y="119" font-size="12">caches</text>
    <text x="62" y="197" font-weight="600">URL filter</text>
    <text x="62" y="213" font-size="12">normalize</text>
    <text x="180" y="197" font-weight="600">Parser</text>
    <text x="180" y="213" font-size="12">extract links</text>
    <text x="298" y="197" font-weight="600">Content store</text>
    <text x="298" y="213" font-size="12">pages by hash</text>
    <text x="62" y="291" font-weight="600">Seen set</text>
    <text x="62" y="307" font-size="12">URL fingerprints</text>
    <text x="196" y="156" font-size="12">fetched page</text>
    <text x="34" y="156" font-size="12">new</text>
    <text x="120" y="256" font-size="12">seen?</text>
  </g>
</svg>
<figcaption>A crawler is a loop. The frontier decides what to fetch next and when, fetchers download, the parser stores the page and feeds new links back through the filter.</figcaption>
</figure>

The loop: the **frontier** hands a URL to a **fetcher**, which resolves the host through a DNS cache, checks the cached `robots.txt` rules, and downloads the page with a timeout and a size limit. The **parser** stores the content and extracts links. Each link is normalized and checked against the **seen set**, and only new links go back into the frontier.

DNS gets its own cache because every fetch needs a lookup and public resolvers are slow relative to 400 lookups per second. `robots.txt` is fetched once per host and cached for a day or so, as the [Robots Exclusion Protocol (RFC 9309)](https://www.rfc-editor.org/rfc/rfc9309) suggests.

### Deep dive: the frontier and politeness

The frontier answers "what should be fetched next?" under two constraints that pull in different directions. **Priority** says important pages (high link counts, frequently changing, close to seeds) go first. **Politeness** says a host may only be contacted once every few seconds, however important its pages are.

The classic structure, from the Mercator crawler and described in the [Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/html/htmledition/the-url-frontier-1.html), separates the two:

- **Front queues** handle priority. A prioritizer assigns each new URL a priority and puts it in one of a few queues by level.
- **Back queues** handle politeness. Each back queue holds URLs from **one host only**. A heap holds one entry per host: the earliest time that host may be contacted again.

A fetcher pops the heap. If the top host's time has come, it takes the next URL from that host's queue, and the host goes back into the heap with its next allowed time. When a host's queue empties, it is refilled from the front queues. The heap makes "which host is ready soonest?" an $O(\log H)$ question for $H$ hosts, and since every queue holds a single host, two fetchers can never hit the same host at once.

The sketch below keeps the politeness half: one queue per host and a heap keyed by when each host is next allowed. Fetch times are passed in so the behavior can be tested without waiting.

```python
import heapq
from collections import deque
from urllib.parse import urlsplit


class PoliteFrontier:
    """Hands out URLs so that no host is contacted more than once per `delay` seconds."""

    def __init__(self, delay):
        self.delay = delay
        self.queues = {}          # host -> deque of URLs (one back queue per host)
        self.ready = []           # heap of (earliest allowed time, host)
        self.next_allowed = {}    # host -> earliest time it may be contacted again

    def add(self, url):
        host = urlsplit(url).hostname
        if host not in self.queues:
            self.queues[host] = deque()
            heapq.heappush(self.ready, (self.next_allowed.get(host, 0.0), host))
        self.queues[host].append(url)

    def next_url(self, now):
        """The URL to fetch at time `now`, or None if every host must still wait."""
        if not self.ready or self.ready[0][0] > now:
            return None
        _, host = heapq.heappop(self.ready)
        url = self.queues[host].popleft()
        self.next_allowed[host] = now + self.delay
        if self.queues[host]:
            heapq.heappush(self.ready, (self.next_allowed[host], host))
        else:
            del self.queues[host]          # remembered in next_allowed if it comes back
        return url


def test_frontier_is_polite_and_interleaves_hosts():
    frontier = PoliteFrontier(delay=2.0)
    for path in ("/1", "/2", "/3"):
        frontier.add("https://a.example" + path)
    for path in ("/1", "/2"):
        frontier.add("https://b.example" + path)
    fetches = []                                   # (time, host)
    t = 0.0
    while len(fetches) < 5:
        url = frontier.next_url(t)
        if url is None:
            t += 0.5                               # nothing allowed yet: wait a little
        else:
            fetches.append((t, urlsplit(url).hostname))
    for host in ("a.example", "b.example"):
        times = [when for when, h in fetches if h == host]
        assert all(later - earlier >= 2.0 for earlier, later in zip(times, times[1:]))
    assert fetches[:2] == [(0.0, "a.example"), (0.0, "b.example")]   # two hosts in parallel


def test_host_that_drains_and_returns_still_waits():
    frontier = PoliteFrontier(delay=5.0)
    frontier.add("https://a.example/1")
    assert frontier.next_url(0.0) == "https://a.example/1"
    frontier.add("https://a.example/2")            # newly discovered link to the same host
    assert frontier.next_url(1.0) is None          # too soon
    assert frontier.next_url(5.0) == "https://a.example/2"
```

The second test catches a real bug class. A frontier that forgets a host when its queue empties will let a newly discovered link to that host jump straight to the front, and a crawler following links within one site would hammer it.

At scale the frontier is partitioned **by host**: hash the host name to pick a crawler node, so that all URLs of one host live on one node and its politeness state never has to be shared. Each node keeps its heap and the heads of its queues in memory and spills the long tails of its queues to disk. A link discovered on node 3 that belongs to a host owned by node 7 is forwarded there.

### Deep dive: never fetching the same thing twice

**Normalize first.** `HTTP://Example.com:80/a?b=2&a=1#top` and `http://example.com/a?a=1&b=2` are the same page. Normalization lowercases the scheme and host, drops default ports and fragments (the part after `#` never reaches the server), and sorts query parameters. Sorting parameters is a heuristic: a few sites treat order as meaningful, which is a small price for avoiding millions of duplicates.

**Then check a compact seen set.** Storing every URL ever seen is expensive: 10 billion URLs at about 80 bytes each is 800 GB. Storing an 8-byte hash of each is 80 GB. A **Bloom filter** is smaller still. It is a bit array of $m$ bits and $k$ hash functions. Adding an item sets the $k$ bits its hashes point to; a lookup reports "maybe present" only if all $k$ bits are set. It never forgets an item it was given (no false negatives), but it can report an item it was never given (a false positive), because other items may have set all $k$ bits.

After inserting $n$ items, the probability that one particular bit is still 0 is $(1 - 1/m)^{kn} \approx e^{-kn/m}$. A false positive needs all $k$ of a new item's bits set, so

$$p \approx \left(1 - e^{-kn/m}\right)^k .$$

The best $k$ is $(m/n)\ln 2$, and then the bits needed per item for a target rate $p$ are $-\ln p / (\ln 2)^2$. For $p = 1\%$ that is about 9.6 bits, so 10 billion URLs need about 12 GB: small enough to keep in memory, partitioned by host like the frontier.

For a crawler a false positive means **skipping a page that was never fetched**. A 1% miss rate on newly discovered URLs is usually acceptable, since important pages are linked from many places and get many chances. If it is not, use the Bloom filter only as a fast first check and confirm "maybe present" answers against the exact hash table on disk.

```python
import hashlib
import math
from urllib.parse import parse_qsl, urlencode, urlunsplit


def normalize_url(url):
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    if parts.port and (scheme, parts.port) not in (("http", 80), ("https", 443)):
        host = f"{host}:{parts.port}"
    query = urlencode(sorted(parse_qsl(parts.query, keep_blank_values=True)))
    return urlunsplit((scheme, host, parts.path or "/", query, ""))     # fragment dropped


class BloomFilter:
    def __init__(self, n_bits, n_hashes):
        self.m, self.k = n_bits, n_hashes
        self.bits = bytearray((n_bits + 7) // 8)

    def _positions(self, item):
        digest = hashlib.sha256(item.encode()).digest()
        h1 = int.from_bytes(digest[:8], "big")
        h2 = int.from_bytes(digest[8:16], "big") | 1       # k hashes from two (double hashing)
        return [(h1 + i * h2) % self.m for i in range(self.k)]

    def add(self, item):
        for p in self._positions(item):
            self.bits[p >> 3] |= 1 << (p & 7)

    def __contains__(self, item):
        return all(self.bits[p >> 3] & (1 << (p & 7)) for p in self._positions(item))


def bloom_false_positive_rate(n_items, n_bits, n_hashes):
    return (1 - math.exp(-n_hashes * n_items / n_bits)) ** n_hashes


def bloom_bits_per_item(target_rate):
    return -math.log(target_rate) / math.log(2) ** 2


def test_normalize_url():
    assert normalize_url("HTTP://Example.COM:80/a?b=2&a=1#top") == "http://example.com/a?a=1&b=2"
    assert normalize_url("https://example.com") == "https://example.com/"
    assert normalize_url("https://example.com:8443/x") == "https://example.com:8443/x"


def test_bloom_filter_has_no_false_negatives_and_few_false_positives():
    n, m, k = 10_000, 100_000, 7                     # 10 bits per item, k close to (m/n) ln 2
    seen = BloomFilter(m, k)
    for i in range(n):
        seen.add(f"https://site{i % 97}.example/page/{i}")
    assert all(f"https://site{i % 97}.example/page/{i}" in seen for i in range(n))
    trials = 20_000
    false_positives = sum(f"https://other.example/{i}" in seen for i in range(trials))
    predicted = bloom_false_positive_rate(n, m, k)
    assert 0.005 < predicted < 0.01
    assert false_positives / trials < 2 * predicted


def test_bloom_sizing_for_ten_billion_urls():
    bits = bloom_bits_per_item(0.01)
    assert 9.5 < bits < 9.7
    gigabytes = 10e9 * bits / 8 / 1e9
    assert 11 < gigabytes < 13
```

Both `add` and the lookup cost $O(k)$ regardless of how many items are stored. A plain Bloom filter cannot delete, which is fine for a seen set that only grows.

**Duplicate content under different URLs** is the other half. Mirrors, session IDs in URLs and printer-friendly versions serve the same bytes under many addresses. Hashing the page content and checking that hash catches exact copies. Near-duplicates (the same article with a different date in the footer) need a similarity fingerprint such as SimHash, where similar documents get fingerprints that differ in only a few bits.

**Spider traps** are URL spaces with no end: a calendar with a "next month" link forever, or paths that repeat (`/a/b/a/b/a/b/...`). Defenses are blunt and effective: cap the URL length and path depth, cap the pages fetched per host per crawl, and give each host a budget proportional to how many other sites link to it.

### Trade-offs and what would change the design

- The Bloom filter trades a small chance of missing a page for a 7-fold reduction in memory against exact 8-byte hashes. A crawler for a legal archive, where every page matters, would use exact sets.
- Partitioning by host keeps politeness local but makes load uneven: one node may own a giant site. Splitting very large hosts across a few nodes, each with a share of that host's rate, fixes the hottest cases.
- **If pages had to be rendered** with JavaScript, each fetch would need a headless browser: tens to hundreds of times more CPU and memory per page. The fetcher tier would become the dominant cost and would get its own queue and autoscaling.
- **If freshness mattered most** (a news crawler), recrawl scheduling would dominate: estimate each page's change rate from past fetches and revisit in proportion to it, and use sitemaps and feeds as hints.
- **A focused crawler** (only pages about one topic) adds a classifier in the prioritizer and drops low-scoring links, which shrinks the frontier enormously.

## Case study 2: a notification system

Other services ask this system to tell users something: a login code by SMS, a "your order shipped" push notification, a weekly email digest. It decides which channels to use, respects each user's preferences, and delivers through outside providers.

### Requirements

- Send a notification to one user or to a large segment, on push (iOS and Android), SMS and email.
- Templates with parameters, so callers send `order_shipped` and an order number, not finished text.
- Users can opt out per category and channel. Marketing respects quiet hours and frequency caps.
- Track delivery status per message.
- Out of scope: in-app inbox, composing campaign content, analytics on opens and clicks.

Non-functional: **transactional messages must be fast and must not be lost**: a login code that arrives 10 minutes late is useless. **No duplicates** where avoidable: two identical push notifications look broken, two SMS messages cost twice. The system must absorb **bursts**, since a marketing campaign can target tens of millions of users at once, and it must **isolate** that burst from the login codes.

### Estimates

Assume 100 million notifications per day across channels, plus a weekly campaign to 50 million users that should go out within 30 minutes.

- Average rate: $10^8 / 86{,}400 \approx 1{,}200$ per second.
- Campaign rate: $5 \times 10^7 / 1{,}800\ \text{s} \approx 28{,}000$ per second, more than 20 times the average.
- Storage: one status row of about 200 bytes per message is 20 GB per day; keep 30 days, 600 GB.
- Device tokens: 200 million devices at about 200 bytes is 40 GB.

Conclusions: the average load is small. The design is shaped by the burst, by the fact that the actual delivery happens at third parties that are slow, rate-limited and sometimes down, and by the need to keep urgent messages moving while the burst drains.

### API and data model

```text
POST /notifications
     body: idempotency_key, recipients (user IDs or segment), template, params,
           category (transactional | marketing), channels?, send_at?
     returns: notification_id
GET  /notifications/{id}               returns: counts by status
PUT  /users/{id}/preferences           body: category, channel, enabled
POST /users/{id}/devices               body: platform, token
```

- **Devices**: `user_id`, `platform`, `token`, `last_seen`. Queried by user.
- **Preferences**: `user_id`, `category`, `channel`, `enabled`, plus time zone and quiet hours.
- **Message log**: `notification_id`, `user_id`, `channel` (together unique), `status`, `attempts`, `provider_message_id`. Queried by notification and by user.
- **Templates**: versioned text per channel and language.

### High-level design

<figure>
<svg viewBox="0 0 360 360" width="360" role="img" aria-label="Notification system: producer services call the notification API, which records the request and puts it on a queue; fan-out workers check preferences and caps, render templates and write to per-channel queues; channel workers call push, SMS and email providers">
  <defs><marker id="ah-notify" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="128" y="10" width="104" height="34" rx="4"/>
    <rect x="128" y="78" width="104" height="44" rx="4"/>
    <rect x="246" y="78" width="104" height="44" rx="14" fill="currentColor" fill-opacity="0.08"/>
    <rect x="128" y="156" width="104" height="34" rx="14" fill="currentColor" fill-opacity="0.08"/>
    <rect x="128" y="224" width="104" height="44" rx="4"/>
    <rect x="10" y="224" width="104" height="44" rx="14" fill="currentColor" fill-opacity="0.08"/>
    <rect x="246" y="224" width="104" height="44" rx="14" fill="currentColor" fill-opacity="0.08"/>
    <rect x="10" y="306" width="104" height="44" rx="4" stroke-dasharray="5 4"/>
    <rect x="128" y="306" width="104" height="44" rx="4" stroke-dasharray="5 4"/>
    <rect x="246" y="306" width="104" height="44" rx="4" stroke-dasharray="5 4"/>
    <path d="M180 44 L180 76" marker-end="url(#ah-notify)"/>
    <path d="M232 100 L244 100" marker-end="url(#ah-notify)"/>
    <path d="M180 122 L180 154" marker-end="url(#ah-notify)"/>
    <path d="M180 190 L180 222" marker-end="url(#ah-notify)"/>
    <path d="M126 246 L116 246" marker-end="url(#ah-notify)"/>
    <path d="M232 246 L244 246" marker-end="url(#ah-notify)"/>
    <path d="M150 268 L80 304" marker-end="url(#ah-notify)"/>
    <path d="M180 268 L180 304" marker-end="url(#ah-notify)"/>
    <path d="M210 268 L280 304" marker-end="url(#ah-notify)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="180" y="31.5">Services</text>
    <text x="180" y="97" font-weight="600">Notify API</text>
    <text x="180" y="113" font-size="12">validate, dedupe</text>
    <text x="298" y="97" font-weight="600">Request log</text>
    <text x="298" y="113" font-size="12">status, keys</text>
    <text x="180" y="177.5">Queue</text>
    <text x="180" y="243" font-weight="600">Fan-out</text>
    <text x="180" y="259" font-size="12">prefs, caps</text>
    <text x="62" y="243" font-weight="600">Preferences</text>
    <text x="62" y="259" font-size="12">users, devices</text>
    <text x="298" y="250.5">Templates</text>
    <text x="62" y="325" font-weight="600">Push</text>
    <text x="62" y="341" font-size="12">APNs, FCM</text>
    <text x="180" y="325" font-weight="600">SMS</text>
    <text x="180" y="341" font-size="12">gateways</text>
    <text x="298" y="325" font-weight="600">Email</text>
    <text x="298" y="341" font-size="12">ESP</text>
    <text x="214" y="140" font-size="12">enqueue</text>
    <text x="214" y="208" font-size="12">expand</text>
  </g>
</svg>
<figcaption>A notification system. The API accepts and records the request, fan-out workers turn it into one message per user and channel after checking preferences, and channel workers talk to the outside providers.</figcaption>
</figure>

The **API** validates the request, stores it under its idempotency key (a retried call returns the first result), and puts one message on a queue. It does not fan out itself, so it answers in milliseconds even for a 50-million-user campaign.

**Fan-out workers** expand a segment into user IDs in pages, look up each user's preferences and devices, apply frequency caps and quiet hours, render the template, and write one message per user and channel to that **channel's queue**. **Channel workers** call the provider (Apple's push service, Firebase Cloud Messaging, an SMS gateway, an email service), record the result, and handle retries.

Separate queues per channel mean a slow email provider cannot hold up push notifications. Separate queues per **priority** inside each channel mean transactional messages never wait behind a campaign.

### Deep dive: delivering reliably without duplicates

Every hop is at-least-once: queues redeliver a message whose worker crashed before acknowledging it, and providers time out without saying whether they sent. So duplicates are the default, and avoiding them is deliberate work.

- **Idempotency at the API.** The caller's idempotency key makes retried requests harmless, as in [Idempotency](./fundamentals#idempotency).
- **A unique key per delivery.** The key `(notification_id, user_id, channel)` identifies one delivery. Before calling the provider, the channel worker checks the log; after a success it records the key with a conditional insert. A redelivered message finds the key and stops.
- **Retries with backoff and jitter.** Transient failures (timeouts, provider 5xx responses, rate-limit responses) are retried after a delay that grows exponentially, with a random spread so that thousands of failed messages do not retry in the same instant. Permanent failures (an invalid device token, an unsubscribed number) are not retried; an invalid token is deleted so it is never tried again.
- **Dead-letter queue.** A message that fails every attempt goes to a separate queue for inspection, not into an endless loop.

One window cannot be closed completely: a worker that calls the provider successfully and then crashes before recording the key will send again when the message is redelivered. Some providers accept a caller-supplied ID and drop repeats, which closes the gap where available. Otherwise the window is kept short and the rare duplicate is accepted, which is the right trade for notifications but would not be for payments (case study 8).

```python
import random


class TransientError(Exception):
    pass


class PermanentError(Exception):
    pass


def backoff_delays(attempts, base=1.0, cap=60.0, rng=None):
    """'Full jitter': before retry i, wait a random time between 0 and min(cap, base * 2**i)."""
    rng = rng or random.Random(0)
    return [rng.uniform(0, min(cap, base * 2 ** i)) for i in range(attempts)]


class ChannelWorker:
    def __init__(self, provider, max_attempts=4):
        self.provider = provider
        self.max_attempts = max_attempts
        self.delivered = set()      # in production: a table with a unique key, inserted conditionally
        self.dead_letters = []

    def handle(self, message):
        key = (message["notification_id"], message["user_id"], message["channel"])
        if key in self.delivered:
            return "duplicate"
        for _ in range(self.max_attempts):
            try:
                self.provider(message)
            except TransientError:
                continue            # a real worker sleeps backoff_delays(...)[attempt] here
            except PermanentError:
                return "rejected"   # for example an invalid token: delete it, never retry
            self.delivered.add(key)
            return "sent"
        self.dead_letters.append(message)
        return "dead-lettered"


def test_backoff_grows_and_is_capped():
    delays = backoff_delays(10, base=1.0, cap=30.0)
    assert all(0 <= d <= min(30.0, 2 ** i) for i, d in enumerate(delays))


def test_redelivered_message_is_not_sent_twice():
    sent = []
    worker = ChannelWorker(provider=sent.append)
    message = {"notification_id": "n1", "user_id": 7, "channel": "push", "text": "Shipped"}
    assert worker.handle(message) == "sent"
    assert worker.handle(dict(message)) == "duplicate"       # the queue redelivered it
    assert len(sent) == 1


def test_transient_failures_are_retried_then_dead_lettered():
    calls = {"n": 0}

    def flaky(message):
        calls["n"] += 1
        if calls["n"] < 3:
            raise TransientError("timeout")

    worker = ChannelWorker(provider=flaky)
    assert worker.handle({"notification_id": "n2", "user_id": 1, "channel": "sms"}) == "sent"
    assert calls["n"] == 3

    def always_down(message):
        raise TransientError("503")

    worker = ChannelWorker(provider=always_down)
    assert worker.handle({"notification_id": "n3", "user_id": 1, "channel": "sms"}) == "dead-lettered"
    assert len(worker.dead_letters) == 1
```

### Deep dive: fan-out, preferences and keeping urgent messages fast

**Expanding a segment.** A campaign to 50 million users is split into pages of, say, 10,000 user IDs, and each page becomes one fan-out task. Many workers process pages in parallel, and a crash loses only one page's progress. Expansion is a read-heavy scan of the user and preference tables, so it reads from replicas.

**Preferences and caps.** For each user and channel the fan-out worker asks: is this category enabled on this channel? Is it quiet hours in the user's time zone (then delay the message, do not drop it)? Has the user already received the maximum number of marketing messages today? Transactional messages skip caps and quiet hours, since a login code is wanted right now.

**Priority isolation.** If campaign messages and login codes share one queue, a code enqueued behind 50 million campaign messages waits half an hour. Separate queues per priority, with workers that always drain the high-priority queue first (or dedicated worker pools), keep the urgent path empty. The same idea applies to provider rate limits: give transactional traffic its own reserved share of each provider's allowed throughput, using the [token bucket](./fundamentals#rate-limiting) from the fundamentals.

```python
class FanOut:
    def __init__(self, preferences, devices, marketing_cap_per_day):
        self.preferences = preferences      # (user, category, channel) -> enabled; default enabled
        self.devices = devices              # user -> list of channels the user can be reached on
        self.cap = marketing_cap_per_day
        self.marketing_sent = {}            # (user, day) -> count

    def expand(self, request, day):
        messages = []
        for user in request["users"]:
            for channel in self.devices.get(user, []):
                if not self.preferences.get((user, request["category"], channel), True):
                    continue                                    # the user opted out
                if request["category"] == "marketing":
                    count = self.marketing_sent.get((user, day), 0)
                    if count >= self.cap:
                        continue                                # frequency cap reached
                    self.marketing_sent[(user, day)] = count + 1
                messages.append({"notification_id": request["id"], "user_id": user,
                                 "channel": channel, "priority": request["category"]})
        return messages


def test_fan_out_respects_opt_outs_and_caps():
    fan_out = FanOut(
        preferences={(1, "marketing", "sms"): False},
        devices={1: ["push", "sms"], 2: ["email"]},
        marketing_cap_per_day=2,
    )
    first = fan_out.expand({"id": "c1", "users": [1, 2], "category": "marketing"}, day=0)
    assert {(m["user_id"], m["channel"]) for m in first} == {(1, "push"), (2, "email")}
    fan_out.expand({"id": "c2", "users": [1], "category": "marketing"}, day=0)
    third = fan_out.expand({"id": "c3", "users": [1], "category": "marketing"}, day=0)
    assert third == []                                           # capped at 2 per day
    login = fan_out.expand({"id": "t1", "users": [1], "category": "transactional"}, day=0)
    assert {m["channel"] for m in login} == {"push", "sms"}      # caps and opt-outs do not apply
```

Here the frequency cap counts a message once per channel; a real system decides whether the cap is per channel or per user, and counts at send time rather than fan-out time if messages can be delayed by quiet hours.

### Trade-offs and what would change the design

- At-least-once delivery with deduplication accepts a rare duplicate in exchange for never silently losing a message. For notifications that is the right side to err on.
- Storing a status row per message per channel is the largest storage cost. Campaign rows could be aggregated after a few days, keeping only counts.
- **If the product added an in-app inbox**, the inbox would become a durable store per user (much like [chat](./worked-designs#case-study-3-a-chat-system) storage), and push would become a hint to open it.
- **If messages had to arrive in order** per user (a sequence of status updates), messages for one user would need to go through one partition of the queue, keyed by user ID.
- **At 10 times the campaign size**, the expansion scan and the provider limits become the bottleneck, so campaigns would be scheduled over a longer window and spread across provider accounts.

## Case study 3: search typeahead

As a user types into a search box, a list of suggested completions appears under it, updated on every keystroke.

### Requirements

- Given a prefix, return the 10 most popular past queries that start with it.
- Popularity comes from what people search, with recent searches weighted more.
- Out of scope: spelling correction, personalized suggestions (discussed at the end), suggestions in many languages.

Non-functional: **latency** is everything. A common target is to show suggestions within about 100 ms of a keystroke, and the network takes much of that, so the server gets a few milliseconds. Suggestions may lag reality by minutes or hours. Offensive or dangerous completions must never be shown.

### Estimates

Assume 100 million daily users, 10 searches each per day, and about 5 suggestion requests per search after the client waits for a pause in typing (debouncing).

- Requests: $10^8 \times 10 \times 5 = 5 \times 10^9$ per day, about 58,000 per second on average and perhaps twice that at peak.
- Distinct queries worth suggesting: keep the 10 million most frequent. At about 20 bytes each that is 200 MB of text.
- The trie built over them has at most one node per character, 200 million, and far fewer because queries share prefixes. Even at the worst case with 60 bytes per node (children plus a short top-10 list of query IDs), it is 12 GB.

Conclusions: the whole structure fits in the memory of one server, so it can be **replicated, not sharded**: every server holds the full trie, and throughput is added by adding replicas. If one server answers 20,000 lookups per second (an assumption), peak load needs about 6 servers, more for headroom and for failures. The hard parts are making each lookup a constant amount of work and keeping the data fresh.

### API and data model

```text
GET /suggest?q=how+to+ma&limit=10     returns: ["how to make pancakes", "how to make money", ...]
```

- **Query log**: every completed search, appended to a log or stream.
- **Aggregated counts**: `query`, `score`, recomputed periodically.
- **Trie snapshots**: a serialized trie per build, stored in object storage with a version number.

### High-level design

<figure>
<svg viewBox="0 0 360 300" width="360" role="img" aria-label="Typeahead: on the serve path the client calls an edge cache and then suggest servers that hold a trie in memory; on the build path search logs are aggregated, a trie builder writes snapshots, and the suggest servers load them">
  <defs><marker id="ah-typeahead" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="10" width="140" height="44" rx="4"/>
    <rect x="10" y="90" width="140" height="44" rx="4"/>
    <rect x="10" y="170" width="140" height="44" rx="4"/>
    <rect x="10" y="246" width="140" height="44" rx="14" fill="currentColor" fill-opacity="0.08"/>
    <rect x="210" y="10" width="140" height="44" rx="4"/>
    <rect x="210" y="90" width="140" height="44" rx="4"/>
    <rect x="210" y="170" width="140" height="44" rx="4"/>
    <path d="M80 54 L80 88" marker-end="url(#ah-typeahead)"/>
    <path d="M80 134 L80 168" marker-end="url(#ah-typeahead)"/>
    <path d="M80 214 L80 244" marker-end="url(#ah-typeahead)"/>
    <path d="M280 54 L280 88" marker-end="url(#ah-typeahead)"/>
    <path d="M280 134 L280 168" marker-end="url(#ah-typeahead)"/>
    <path d="M150 262 L250 216" marker-end="url(#ah-typeahead)"/>
    <path d="M208 32 L152 32" stroke-dasharray="5 4" marker-end="url(#ah-typeahead)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="80" y="29" font-weight="600">Search logs</text>
    <text x="80" y="45" font-size="12">every query</text>
    <text x="80" y="109" font-weight="600">Aggregator</text>
    <text x="80" y="125" font-size="12">counts with decay</text>
    <text x="80" y="189" font-weight="600">Trie builder</text>
    <text x="80" y="205" font-size="12">top-k per prefix</text>
    <text x="80" y="265" font-weight="600">Snapshots</text>
    <text x="80" y="281" font-size="12">object storage</text>
    <text x="280" y="29" font-weight="600">Client</text>
    <text x="280" y="45" font-size="12">debounce, cache</text>
    <text x="280" y="109" font-weight="600">Edge cache</text>
    <text x="280" y="125" font-size="12">short prefixes</text>
    <text x="280" y="189" font-weight="600">Suggest servers</text>
    <text x="280" y="205" font-size="12">trie in memory</text>
    <text x="88" y="76" font-size="12" text-anchor="start">build path</text>
    <text x="288" y="76" font-size="12" text-anchor="start">serve path</text>
    <text x="180" y="24" font-size="12">searches</text>
    <text x="214" y="252" font-size="12">load</text>
  </g>
</svg>
<figcaption>Typeahead has two paths. The serve path answers each keystroke from memory in milliseconds. The build path turns search logs into new trie snapshots in the background.</figcaption>
</figure>

The **serve path** is read-only. The client waits for a short pause in typing, keeps recent answers in a local cache (pressing backspace should not cause a request), and asks the nearest edge cache. The edge caches answers for short prefixes, which are few: there are only $26^2 = 676$ two-letter prefixes in lowercase English, and they receive a large share of the traffic. Misses go to **suggest servers**, which answer from an in-memory trie.

The **build path** runs in the background. Search logs are aggregated into a score per query, a builder constructs a new trie with precomputed answers, and servers load the new snapshot and switch to it atomically. Nothing on the serve path ever writes.

### Deep dive: a trie with the answers precomputed

A plain [trie](../dsa/tries) finds the node for a prefix in $O(L)$ steps for a prefix of length $L$. But then answering "the top 10 completions" means visiting every query below that node, and the node for `s` has millions of queries beneath it. That traversal is far too slow for a few milliseconds.

The fix is to **store the answer at every node**. Each node keeps the top $k$ queries in its subtree, sorted by score. A lookup walks $L$ characters and returns the stored list: $O(L + k)$ work regardless of how many queries share the prefix. The cost moves to the build, where each node's list is computed bottom-up as the best $k$ among its own query and its children's lists, and to memory, $k$ entries per node.

```python
import heapq
import random


class SuggestNode:
    __slots__ = ("children", "count", "top")

    def __init__(self):
        self.children = {}
        self.count = 0          # how often this exact query was searched (0 if not a query)
        self.top = []           # up to k entries (-count, query), best first


def build_suggest_trie(counts, k):
    root = SuggestNode()
    for query, count in counts.items():
        node = root
        for ch in query:
            node = node.children.setdefault(ch, SuggestNode())
        node.count += count

    def fill(node, prefix):                  # bottom-up: a node's best k come from its children's
        candidates = [(-node.count, prefix)] if node.count else []
        for ch, child in node.children.items():
            fill(child, prefix + ch)
            candidates.extend(child.top)
        node.top = heapq.nsmallest(k, candidates)

    fill(root, "")
    return root


def suggest(root, prefix):
    node = root
    for ch in prefix:
        node = node.children.get(ch)
        if node is None:
            return []
    return [query for _, query in node.top]


def bump(root, query, delta, k):
    """Raise one query's count and repair the lists on its path. Correct only for delta > 0."""
    assert delta > 0
    path, node = [root], root
    for ch in query:
        node = node.children.setdefault(ch, SuggestNode())
        path.append(node)
    node.count += delta
    entry = (-node.count, query)
    for n in path:
        n.top = sorted([e for e in n.top if e[1] != query] + [entry])[:k]


def brute_force_suggest(counts, prefix, k):
    matches = [(-c, q) for q, c in counts.items() if q.startswith(prefix)]
    return [q for _, q in sorted(matches)[:k]]


def test_trie_matches_brute_force():
    rng = random.Random(1)
    counts = {}
    for _ in range(400):
        query = "".join(rng.choice("abc ") for _ in range(rng.randint(1, 6))).strip()
        if query:
            counts[query] = counts.get(query, 0) + rng.randint(1, 50)
    root = build_suggest_trie(counts, k=5)
    prefixes = {q[:i] for q in counts for i in range(len(q) + 1)} | {"zz"}
    for prefix in prefixes:
        assert suggest(root, prefix) == brute_force_suggest(counts, prefix, 5)


def test_bump_equals_rebuild():
    counts = {"car": 50, "cat": 40, "cart": 30, "care": 20, "cab": 10, "dog": 5}
    root = build_suggest_trie(counts, k=3)
    assert suggest(root, "ca") == ["car", "cat", "cart"]
    bump(root, "cab", 45, k=3)                        # "cab" jumps from 10 to 55
    counts["cab"] += 45
    for prefix in ("", "c", "ca", "cab", "car"):
        assert suggest(root, prefix) == brute_force_suggest(counts, prefix, 3)
```

Ties are broken alphabetically because entries are `(-count, query)` tuples. The `bump` function shows why incremental updates are only safe in one direction. If a count goes **up**, the new top $k$ at each ancestor is the best $k$ of the old list plus the changed query, because nothing else moved. If a count goes **down**, the query may drop out of a node's list, and its replacement could be any query in the subtree that was never stored there. That case needs a recomputation of the subtree. This asymmetry is one reason production systems rebuild the trie in bulk rather than updating it in place.

### Deep dive: keeping suggestions fresh and safe

**Scores with decay.** Raw all-time counts favor old queries forever. A common score sums each search with a weight that halves every $h$ hours:

$$\text{score}(q) = \sum_{\text{searches } i \text{ of } q} 2^{-(t_{\text{now}} - t_i)/h}$$

This can be maintained without keeping every search: multiply the stored score by $2^{-\Delta t / h}$ whenever it is updated, then add 1.

**Two speeds.** A full rebuild from a day or a week of logs runs a few times a day and produces the main trie. Trending queries (a breaking news event) cannot wait hours, so a small streaming job counts queries over the last few minutes, and the suggest server merges a small "trending" list into the main answer for affected prefixes.

**Filtering.** A blocklist is applied during the build, so dangerous completions are never stored. Doing it at build time keeps the serve path simple and means removing a completion takes effect with the next snapshot; an urgent removal also goes into a small override list that servers check at query time.

**Sharding, if it ever becomes necessary.** If the trie outgrew one machine (many languages, many more queries), it would be split by prefix. Splitting by first letter is badly skewed, since far more English queries start with `s` than with `x`. Ranges are instead chosen from the actual query distribution so each shard holds a similar share of traffic, which is the same [partitioning](./fundamentals#partitioning-and-sharding) problem as choosing key ranges for a database.

### Trade-offs and what would change the design

- Precomputed top-$k$ lists trade memory and build time for constant-time lookups. That trade is right because reads outnumber builds by billions to one.
- Suggestions are minutes to hours stale, except for the trending overlay.
- **Personalization** would mix in the user's own recent queries. The cheapest version does it on the client, which already knows its own history, by merging local matches above the server's list.
- **Fuzzy matching** (suggestions despite a typo) cannot be answered by walking one path in a trie. It needs either a search over nearby paths within an edit distance or an index of common misspellings, both far more expensive per keystroke.

## Case study 4: a unique ID generator

Many systems need IDs for new rows, messages or events, generated by many servers at once, with no two ever equal.

### Requirements

- Every ID is unique across all servers and datacenters, forever.
- IDs are 64-bit integers, so they fit in a `BIGINT` column and index compactly.
- IDs are roughly ordered by creation time, so recent rows sort together and B-tree indexes stay compact on insert.
- Out of scope: IDs that must hide creation time or volume (discussed at the end).

Non-functional: generating an ID must not require a network call on the hot path, and must keep working when other servers or a coordination service are down.

### Estimates

The design is a bit layout, so the estimates are about bits. The classic **Snowflake** layout, published by Twitter in 2010, splits 64 bits as follows:

| Field | Bits | Range |
|---|---|---|
| Sign | 1 | always 0, so the integer is positive in signed types |
| Timestamp | 41 | milliseconds since a custom epoch: $2^{41}$ ms $\approx 69.7$ years |
| Worker ID | 10 | $2^{10} = 1{,}024$ generators |
| Sequence | 12 | $2^{12} = 4{,}096$ IDs per millisecond per generator |

So each generator can issue up to 4.1 million IDs per second, and 1,024 generators can run at once for about 70 years. Choosing the epoch as the system's launch date, not 1970, is what buys the full 70 years.

### API and data model

```text
next_id() -> int                      a library call inside each service, no network
decode(id) -> (timestamp, worker, sequence)
```

The only stored state is the worker ID assignment: which running process holds which of the 1,024 worker IDs. It lives in a coordination service such as ZooKeeper or etcd, as a lease that the process renews while it runs.

### High-level design

<figure>
<svg viewBox="0 0 360 250" width="360" role="img" aria-label="A 64-bit Snowflake ID split into 1 unused sign bit, 41 bits of milliseconds since a custom epoch, 10 bits of worker ID and 12 bits of sequence; below, three app servers each embed a generator and get their worker ID from a coordination service">
  <defs><marker id="ah-snowflake" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="30" width="12" height="40"/>
    <rect x="22" y="30" width="196" height="40" fill="currentColor" fill-opacity="0.08"/>
    <rect x="218" y="30" width="56" height="40"/>
    <rect x="274" y="30" width="76" height="40" fill="currentColor" fill-opacity="0.08"/>
    <rect x="10" y="130" width="104" height="44" rx="4"/>
    <rect x="128" y="130" width="104" height="44" rx="4"/>
    <rect x="246" y="130" width="104" height="44" rx="4"/>
    <rect x="90" y="206" width="180" height="36" rx="14" fill="currentColor" fill-opacity="0.08"/>
    <path d="M62 174 L140 204" stroke-dasharray="5 4" marker-end="url(#ah-snowflake)"/>
    <path d="M180 174 L180 204" stroke-dasharray="5 4" marker-end="url(#ah-snowflake)"/>
    <path d="M298 174 L220 204" stroke-dasharray="5 4" marker-end="url(#ah-snowflake)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="10" y="18" text-anchor="start" font-size="12" font-weight="600">64 bits, most significant first</text>
    <text x="120" y="55">41: milliseconds</text>
    <text x="246" y="55">10: ID</text>
    <text x="312" y="55">12: seq</text>
    <text x="16" y="90" font-size="12">0</text>
    <text x="120" y="90" font-size="12">since a custom epoch</text>
    <text x="246" y="90" font-size="12">worker</text>
    <text x="312" y="90" font-size="12">per ms</text>
    <text x="62" y="149" font-weight="600">App server</text><text x="62" y="165" font-size="12">worker 1</text>
    <text x="180" y="149" font-weight="600">App server</text><text x="180" y="165" font-size="12">worker 2</text>
    <text x="298" y="149" font-weight="600">App server</text><text x="298" y="165" font-size="12">worker 3</text>
    <text x="180" y="228.5">Coordinator: ID leases</text>
    <text x="180" y="120" font-size="12">each server generates IDs locally</text>
  </g>
</svg>
<figcaption>Snowflake. The timestamp in the high bits makes IDs sort by creation time. The worker ID makes two servers unable to collide, and the sequence separates IDs made in the same millisecond on one server. The coordinator is consulted only at startup (dashed).</figcaption>
</figure>

Each service instance embeds a generator. At startup it acquires a worker ID lease from the coordinator. After that every `next_id()` is local: read the clock, combine it with the worker ID and a counter, done. The coordinator being down affects only processes that are starting up.

The alternatives, and why they lose for this set of requirements:

| Approach | How it works | Weakness |
|---|---|---|
| Database auto-increment | One database issues 1, 2, 3, ... | A network call per ID, a single bottleneck and point of failure |
| Several databases with a step | Server $i$ of $n$ issues $i, i+n, i+2n, \ldots$ | Adding a server changes $n$; IDs are not time-ordered across servers |
| Range allocation | Each server reserves a block of IDs | Ordering only within a server ([used for the URL shortener](./worked-designs#deep-dive-generating-codes)) |
| UUID version 4 | 122 random bits | 128 bits, no time order, so index inserts land at random places |
| UUID version 7 | 48-bit millisecond timestamp, then random bits | 128 bits, but time-ordered and needs no worker IDs |
| Snowflake | Timestamp, worker ID, sequence | Needs worker ID assignment and a well-behaved clock |

UUID version 7, standardized in [RFC 9562](https://www.rfc-editor.org/rfc/rfc9562), deserves a special mention: it keeps the time ordering that makes Snowflake index-friendly, replaces the worker ID with randomness so no coordination is needed at all, and pays for it with 128 bits instead of 64. When 128-bit keys are acceptable it is often the simpler choice.

### Deep dive: the bit layout

Building an ID is three shifts and two ORs (see [Bit manipulation](../dsa/bit-manipulation) for the operators). Within one millisecond the sequence counts up; when the millisecond changes it resets. If 4,096 IDs have already been issued in the current millisecond, the generator waits for the clock to tick.

```python
TIMESTAMP_BITS, WORKER_BITS, SEQUENCE_BITS = 41, 10, 12
MAX_WORKER = (1 << WORKER_BITS) - 1              # 1023
MAX_SEQUENCE = (1 << SEQUENCE_BITS) - 1          # 4095
EPOCH_MS = 1_577_836_800_000                     # 2020-01-01T00:00:00Z: the system's own epoch


class ClockMovedBackwards(Exception):
    pass


class SnowflakeGenerator:
    def __init__(self, worker_id, clock_ms, epoch_ms=EPOCH_MS):
        if not 0 <= worker_id <= MAX_WORKER:
            raise ValueError("worker ID out of range")
        self.worker_id, self.clock_ms, self.epoch_ms = worker_id, clock_ms, epoch_ms
        self.last_ms, self.sequence = -1, 0

    def next_id(self):
        now = self.clock_ms()
        if now < self.last_ms:
            raise ClockMovedBackwards(f"clock is {self.last_ms - now} ms behind")
        if now == self.last_ms:
            self.sequence = (self.sequence + 1) & MAX_SEQUENCE
            if self.sequence == 0:                  # 4,096 IDs already issued this millisecond
                while now <= self.last_ms:          # wait for the next one
                    now = self.clock_ms()
        else:
            self.sequence = 0
        self.last_ms = now
        return ((now - self.epoch_ms) << (WORKER_BITS + SEQUENCE_BITS)) \
            | (self.worker_id << SEQUENCE_BITS) | self.sequence


def decode_snowflake(snowflake_id, epoch_ms=EPOCH_MS):
    return {
        "ms": (snowflake_id >> (WORKER_BITS + SEQUENCE_BITS)) + epoch_ms,
        "worker": (snowflake_id >> SEQUENCE_BITS) & MAX_WORKER,
        "sequence": snowflake_id & MAX_SEQUENCE,
    }


def make_fake_clock(start_ms, calls_per_ms):
    """A clock that advances one millisecond every `calls_per_ms` reads."""
    state = {"calls": 0}

    def clock():
        state["calls"] += 1
        return start_ms + state["calls"] // calls_per_ms
    return clock


def test_ids_are_unique_and_increasing():
    gen = SnowflakeGenerator(worker_id=5, clock_ms=make_fake_clock(EPOCH_MS + 10**9, calls_per_ms=5000))
    ids = [gen.next_id() for _ in range(10_000)]
    assert len(set(ids)) == len(ids)
    assert all(a < b for a, b in zip(ids, ids[1:]))
    per_ms = {}
    for i in ids:
        d = decode_snowflake(i)
        assert d["worker"] == 5
        per_ms[d["ms"]] = per_ms.get(d["ms"], 0) + 1
    assert max(per_ms.values()) == 4096                # the sequence filled, then it waited


def test_two_workers_never_collide_in_the_same_millisecond():
    frozen = lambda: EPOCH_MS + 1234
    a, b = SnowflakeGenerator(1, frozen), SnowflakeGenerator(2, frozen)
    assert a.next_id() != b.next_id()


def test_layout_limits():
    years = 2 ** 41 / (1000 * 3600 * 24 * 365.25)
    assert round(years, 1) == 69.7
    gen = SnowflakeGenerator(MAX_WORKER, lambda: EPOCH_MS + 2 ** 41 - 1)
    assert gen.next_id() < 2 ** 63                     # still a positive signed 64-bit integer


def test_clock_going_backwards_is_refused():
    times = iter([EPOCH_MS + 100, EPOCH_MS + 99])
    gen = SnowflakeGenerator(3, lambda: next(times))
    gen.next_id()
    try:
        gen.next_id()
        assert False, "should have raised"
    except ClockMovedBackwards:
        pass
```

Because the timestamp occupies the high bits, comparing two IDs as integers compares their creation times first, which is why the IDs sort by time. The order is only **rough** across servers: two servers whose clocks differ by 5 ms produce IDs that can be out of order by up to 5 ms. Within one server they are strictly increasing.

### Deep dive: what can go wrong

**The clock goes backwards.** Server clocks are corrected by NTP, and a correction can move the clock back. If the generator then reused a past millisecond, it could reissue an ID it already gave out, since the sequence restarts at 0. The code above refuses, and the caller can retry a moment later. Alternatives are to wait out small backward jumps, or to keep using `last_ms` (a logical clock that never goes backwards) and let the timestamp drift slightly from real time until the wall clock catches up. Configuring NTP to slew (adjust gradually) rather than step the clock avoids most backward jumps in the first place.

**Two processes with the same worker ID.** This is the failure that actually produces duplicates, and it usually happens through configuration: two containers started from the same template, or a process that lost its lease during a long pause but kept generating. Leases with expiry plus a check before each batch of IDs prevent it. Some systems derive the worker ID from something guaranteed unique, such as a datacenter ID plus a machine number, and split the 10 bits accordingly (5 and 5).

**Why not just use random 64-bit IDs?** The birthday bound says that among $n$ random values from $N = 2^b$ possibilities, the chance of at least one collision is about

$$P \approx 1 - e^{-n(n-1)/(2N)} \approx \frac{n^2}{2^{b+1}} \quad \text{for small } P.$$

```python
def collision_probability(n, bits):
    return -math.expm1(-n * (n - 1) / 2 ** (bits + 1))


def test_birthday_bound():
    assert 0.02 < collision_probability(10**9, 64) < 0.03     # 1 billion random 64-bit IDs: about 2.7%
    assert collision_probability(10**12, 122) < 1e-12         # a trillion UUIDv4s: negligible
    assert collision_probability(10**6, 64) < 1e-7            # small tables are safe either way
```

A billion random 64-bit IDs already carry a 2.7% chance of a collision, which is far too high for a primary key. With 122 random bits the same calculation gives about $10^{-13}$ even for a trillion IDs. That is why random IDs need 128 bits, and why a 64-bit ID needs structure instead of luck.

### Trade-offs and what would change the design

- Snowflake IDs reveal creation time and roughly how many IDs a server issues. **If IDs must not leak** business volume or be guessable, use random 128-bit IDs (and accept the index cost), or encrypt the ID with a small block cipher before exposing it.
- **If strict global order** were required (every ID larger than every earlier one, across servers), there must be a single sequencer, or a consensus protocol, with a network round trip per ID or per batch. Rough order is almost always enough.
- **If a single generator needed more than 4,096 IDs per millisecond**, move bits from the worker field to the sequence. The layout is a budget, and different systems divide it differently.

## Case study 5: video upload and streaming

Users upload videos; other users watch them on phones, laptops and televisions, over connections from poor mobile data to fast fiber.

### Requirements

- Upload videos up to several gigabytes, surviving flaky connections.
- Process each upload into formats and resolutions that every device can play.
- Stream with quick start, few pauses, and quality that adapts to the connection.
- Out of scope: recommendations, comments, live streaming, digital rights management.

Non-functional: an uploaded video must never be lost. Playback must start in a second or two and stall rarely, worldwide. Processing may take minutes. Storage and bandwidth are the dominant costs, so the design must be economical with both.

### Estimates

Assume 500,000 uploads per day averaging 300 MB, and 200 million views per day, each watching 5 minutes at an average of 2 Mbit/s.

- Upload ingest: $5 \times 10^5 \times 300$ MB $= 150$ TB per day, about 1.7 GB/s or 14 Gbit/s.
- Storage: if all the processed versions together are about as large as the original (an assumption), storage grows by 300 TB per day, about 110 PB per year.
- Viewing egress: $2 \times 10^8 \times 300\ \text{s} \times 2\ \text{Mbit/s} = 1.2 \times 10^{17}$ bits per day, an average of about 1.4 Tbit/s.
- A single upload: 2 GB over a 20 Mbit/s uplink takes $2 \times 8 \times 10^9 / (2 \times 10^7) = 800$ seconds, more than 13 minutes.

Conclusions: viewing bandwidth is 100 times the upload bandwidth and can only be served by a [CDN](./fundamentals#content-delivery-networks), with origin servers handling only cache misses. Storage at this scale needs object storage with cheaper tiers for videos nobody watches. And a 13-minute upload will be interrupted often, so uploads must resume where they stopped.

### API and data model

```text
POST /videos                          body: title, size    returns: video_id, upload_id, part size
GET  /uploads/{upload_id}/parts/{n}   returns: a short-lived signed URL to PUT part n directly to storage
POST /uploads/{upload_id}/complete    body: list of part numbers and checksums
GET  /videos/{id}                     returns: metadata, status, manifest URL
```

- **Videos**: `video_id`, `owner`, `title`, `status` (uploading, processing, ready, failed), `duration`.
- **Renditions**: `video_id`, `resolution`, `bitrate`, `codec`, path of its playlist.
- **Upload parts**: `upload_id`, `part_number`, `checksum`, `received_at`.
- **Blobs** in object storage: originals under one prefix, processed segments under another.

### High-level design

<figure>
<svg viewBox="0 0 360 330" width="360" role="img" aria-label="Video platform: the uploader creates a video through the upload API and sends parts straight to the raw object store; on completion the API enqueues a job; transcoders read the raw file and write renditions to the segment store; the CDN serves segments to viewers">
  <defs><marker id="ah-video" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="10" width="104" height="44" rx="4"/>
    <rect x="128" y="10" width="104" height="44" rx="4"/>
    <rect x="246" y="10" width="104" height="44" rx="14" fill="currentColor" fill-opacity="0.08"/>
    <rect x="10" y="100" width="104" height="44" rx="14" fill="currentColor" fill-opacity="0.08"/>
    <rect x="128" y="100" width="104" height="44" rx="14" fill="currentColor" fill-opacity="0.08"/>
    <rect x="128" y="190" width="104" height="44" rx="4"/>
    <rect x="246" y="190" width="104" height="44" rx="14" fill="currentColor" fill-opacity="0.08"/>
    <rect x="128" y="276" width="104" height="44" rx="4"/>
    <rect x="246" y="276" width="104" height="44" rx="4"/>
    <path d="M114 32 L126 32" marker-end="url(#ah-video)"/>
    <path d="M232 32 L244 32" marker-end="url(#ah-video)"/>
    <path d="M62 54 L62 98" marker-end="url(#ah-video)"/>
    <path d="M180 54 L180 98" marker-end="url(#ah-video)"/>
    <path d="M180 144 L180 188" marker-end="url(#ah-video)"/>
    <path d="M90 144 L140 188" marker-end="url(#ah-video)"/>
    <path d="M232 212 L244 212" marker-end="url(#ah-video)"/>
    <path d="M298 234 L298 274" marker-end="url(#ah-video)"/>
    <path d="M244 298 L234 298" marker-end="url(#ah-video)"/>
    <path d="M232 196 L280 56" stroke-dasharray="5 4" marker-end="url(#ah-video)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="62" y="29" font-weight="600">Uploader</text>
    <text x="62" y="45" font-size="12">app or browser</text>
    <text x="180" y="29" font-weight="600">Upload API</text>
    <text x="180" y="45" font-size="12">metadata</text>
    <text x="298" y="29" font-weight="600">Metadata DB</text>
    <text x="298" y="45" font-size="12">video status</text>
    <text x="62" y="119" font-weight="600">Raw store</text>
    <text x="62" y="135" font-size="12">original files</text>
    <text x="180" y="119" font-weight="600">Job queue</text>
    <text x="180" y="135" font-size="12">upload done</text>
    <text x="180" y="209" font-weight="600">Transcoders</text>
    <text x="180" y="225" font-size="12">split, encode</text>
    <text x="298" y="209" font-weight="600">Segment store</text>
    <text x="298" y="225" font-size="12">renditions</text>
    <text x="180" y="295" font-weight="600">Viewer</text>
    <text x="180" y="311" font-size="12">player, ABR</text>
    <text x="298" y="295" font-weight="600">CDN</text>
    <text x="298" y="311" font-size="12">edge caches</text>
    <text x="36" y="80" font-size="12">parts</text>
    <text x="206" y="80" font-size="12">done</text>
    <text x="96" y="172" font-size="12">read</text>
    <text x="322" y="256" font-size="12">pull</text>
    <text x="282" y="130" font-size="12">ready</text>
  </g>
</svg>
<figcaption>Uploads go straight to object storage in parts. A completed upload becomes a job, the transcoders write every rendition back to object storage, and viewers fetch segments from the CDN, never from the origin directly.</figcaption>
</figure>

The API servers never touch video bytes. They hand the client **signed URLs**, and the client uploads parts straight to object storage, which is built to absorb large parallel writes. When all parts have arrived, the client calls `complete`; the API verifies the parts, assembles the object, marks the video `processing` and enqueues a job.

**Transcoders** read the original, produce every rendition, and write them as small segment files plus playlists. When all are done, the video becomes `ready`. Players fetch playlists and segments from the **CDN**, which pulls from the segment store on a miss.

### Deep dive: resumable, parallel uploads

Uploading a 2 GB file as one request means a dropped connection at 95% starts over. Splitting the file into parts fixes this:

1. The client splits the file into fixed-size parts, say 8 MB, and computes a checksum of each.
2. It uploads several parts in parallel, which also uses the uplink better than one stream.
3. The server records each part that arrives intact. A part whose checksum does not match is rejected.
4. After an interruption, the client asks which parts are missing and sends only those.
5. `complete` succeeds only when every part is present; then the parts are joined in order.

```python
class UploadSession:
    def __init__(self, total_size, part_size):
        self.total_size, self.part_size = total_size, part_size
        self.n_parts = -(-total_size // part_size)               # ceiling division
        self.parts = {}                                          # part number -> bytes

    def put_part(self, number, data, checksum):
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError(f"part {number} corrupted in transit")
        expected = min(self.part_size, self.total_size - number * self.part_size)
        if len(data) != expected:
            raise ValueError(f"part {number} has the wrong size")
        self.parts[number] = data                                # re-sending a part is harmless

    def missing(self):
        return [n for n in range(self.n_parts) if n not in self.parts]

    def complete(self):
        if self.missing():
            raise ValueError(f"missing parts {self.missing()}")
        return b"".join(self.parts[n] for n in range(self.n_parts))


def upload(data, session, network):
    """Send every missing part; `network` may raise ConnectionError. Returns bytes sent."""
    sent = 0
    for n in session.missing():
        part = data[n * session.part_size:(n + 1) * session.part_size]
        sent += len(part)
        network(session, n, part, hashlib.sha256(part).hexdigest())
    return sent


def test_interrupted_upload_resumes_with_only_missing_parts():
    data = random.Random(2).randbytes(1_000_000)
    session = UploadSession(total_size=len(data), part_size=64 * 1024)
    assert session.n_parts == 16

    def flaky_network(sess, n, part, checksum):
        if n == 10:
            raise ConnectionError("train entered a tunnel")
        sess.put_part(n, part, checksum)

    try:
        upload(data, session, flaky_network)
    except ConnectionError:
        pass
    assert session.missing() == list(range(10, 16))
    resent = upload(data, session, lambda s, n, p, c: s.put_part(n, p, c))
    assert resent < 0.4 * len(data)                  # only the last 6 parts went again
    assert session.complete() == data


def test_corrupted_part_is_rejected():
    session = UploadSession(total_size=10, part_size=4)
    try:
        session.put_part(0, b"abcd", hashlib.sha256(b"abcX").hexdigest())
        assert False
    except ValueError:
        pass
    assert session.missing() == [0, 1, 2]
```

Object stores provide this as a feature (multipart upload in S3, resumable uploads in Google Cloud Storage), so in practice the server side is configuration, and the application's job is to track which upload belongs to which video and to clean up uploads that were abandoned halfway, since their parts are billed until deleted.

### Deep dive: transcoding and adaptive streaming

**Why transcode at all?** Uploads arrive in every codec, container and resolution that cameras and editing tools produce. Players need a small set of known formats. And one quality level cannot suit both a phone on a weak mobile signal and a television on fiber.

**The bitrate ladder.** Each video is encoded at several resolution and bitrate pairs, for example 240p at 400 kbit/s up to 1080p at 5 Mbit/s. Each rendition is cut into **segments** of a few seconds, all aligned at the same timestamps, and described by a playlist. A master playlist lists the renditions. This is the structure of HLS ([RFC 8216](https://www.rfc-editor.org/rfc/rfc8216)) and of MPEG-DASH.

**Parallel transcoding.** Encoding a long video on one machine is slow. The original is split into chunks at keyframes (frames that decode without reference to earlier frames), each chunk is transcoded independently on a different worker, and the results are joined. The job is a small graph: split, then many encodes in parallel, then package and generate thumbnails, then mark ready. A failed chunk is retried alone. This is the [job scheduler](#case-study-7-a-distributed-job-scheduler) pattern applied to video.

**Adaptive bitrate (ABR).** The player, not the server, chooses the quality. After downloading each segment it knows how fast that download was and how many seconds of video are buffered. It then picks the highest rendition whose bitrate fits comfortably within the measured throughput, and drops lower when the buffer runs low. Because all renditions share segment boundaries, switching happens cleanly at the next segment.

```python
from statistics import harmonic_mean

LADDER = [(240, 400), (360, 800), (480, 1400), (720, 2800), (1080, 5000)]   # (height, kbit/s)


def estimate_throughput(recent_kbps):
    """Harmonic mean: one fast outlier cannot drag the estimate up much."""
    return harmonic_mean(recent_kbps[-5:])


def choose_rendition(throughput_kbps, buffer_s, ladder=LADDER, safety=0.8, low_buffer_s=6):
    budget = throughput_kbps * safety
    if buffer_s < low_buffer_s:
        budget *= 0.5                        # close to stalling: be conservative
    choice = ladder[0]
    for rendition in ladder:
        if rendition[1] <= budget:
            choice = rendition
    return choice


def test_abr_picks_what_fits():
    assert choose_rendition(4000, buffer_s=20) == (720, 2800)     # 3200 budget
    assert choose_rendition(7000, buffer_s=20) == (1080, 5000)
    assert choose_rendition(6000, buffer_s=20) == (720, 2800)     # 4800 budget
    assert choose_rendition(6000, buffer_s=3) == (480, 1400)      # low buffer halves it to 2400
    assert choose_rendition(100, buffer_s=20) == (240, 400)       # never below the lowest rung


def test_one_fast_segment_does_not_cause_a_jump():
    samples = [3000, 3100, 2900, 3000, 30000]                     # last one came from a cache nearby
    assert sum(samples) / len(samples) > 8000                     # the plain mean is fooled
    estimate = estimate_throughput(samples)
    assert estimate < 3800
    assert choose_rendition(estimate, buffer_s=20) == (720, 2800)
```

The payoff is in the estimate above: about 1.4 Tbit/s served almost entirely from CDN edge caches, as small static files that any HTTP cache understands. The origin only sees one request per segment per edge location, not one per viewer.

### Trade-offs and what would change the design

- Encoding every upload into the full ladder costs compute and storage for videos that are never watched, and most uploads on large platforms get few views. A common refinement is to produce a few renditions immediately and the rest only when a video becomes popular.
- Old, unwatched videos move to colder storage tiers that are cheaper per byte but slower and costlier to read.
- **For live streaming**, the pipeline becomes a stream: segments are transcoded as they arrive, playlists are updated every few seconds, and latency (seconds behind live) becomes a requirement that shapes segment length.
- **If uploads were tiny** (short clips of a few megabytes), the multipart machinery would be overhead; a single upload with a retry would do.

## Case study 6: proximity search

Find the places (restaurants, shops, drivers) near a given point, for example "coffee shops within 2 km of me, nearest first".

### Requirements

- Search for places within a radius of a latitude and longitude, optionally filtered by category, sorted by distance.
- View a place's details. Owners add and edit places.
- Out of scope: ranking by reviews, routing and travel times, map tiles.

Non-functional: searches are latency-sensitive and frequent. Places change rarely: a new restaurant can take minutes to appear. Writes are a tiny fraction of traffic.

### Estimates

Assume 100 million places and 100 million daily users who search 5 times a day.

- Searches: $5 \times 10^8$ per day, about 5,800 per second on average.
- Place details: about 1 KB each, $10^8 \times 1$ KB $= 100$ GB, a database-sized dataset.
- Geo index: a place ID and a location code take about 16 bytes, $10^8 \times 16 = 1.6$ GB.

Conclusions: the geo index is small enough to hold in memory on every search server. Like the typeahead trie, it is **replicated, not sharded**, and read throughput scales with replicas. The real question is what index answers "near this point" efficiently, because the usual database index sorts by one value and location has two.

### API and data model

```text
GET  /search/nearby?lat=32.98&lng=-96.75&radius_km=2&category=coffee&limit=20
     returns: list of (place_id, name, distance_km)
GET  /places/{id}           POST /places          PUT /places/{id}
```

- **Places**: `place_id`, `name`, `category`, `lat`, `lng`, address and other details. The source of truth.
- **Geo index**: `cell` (a geohash prefix or a cell ID), `place_id`. Derived from the places table and rebuildable at any time.

### High-level design

<figure>
<svg viewBox="0 0 360 270" width="360" role="img" aria-label="Proximity service: the client calls a search service that holds a geo index in memory and a place service for details; the place service uses a cache and the places database; a change stream feeds an index builder that refreshes the search service">
  <defs><marker id="ah-proximity" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="128" y="10" width="104" height="34" rx="4"/>
    <rect x="10" y="90" width="104" height="44" rx="4"/>
    <rect x="246" y="90" width="104" height="44" rx="4"/>
    <rect x="128" y="90" width="104" height="44" rx="14" fill="currentColor" fill-opacity="0.08"/>
    <rect x="10" y="200" width="104" height="44" rx="4"/>
    <rect x="246" y="200" width="104" height="44" rx="14" fill="currentColor" fill-opacity="0.08"/>
    <path d="M150 44 L90 88" marker-end="url(#ah-proximity)"/>
    <path d="M210 44 L270 88" marker-end="url(#ah-proximity)"/>
    <path d="M244 112 L234 112" marker-end="url(#ah-proximity)"/>
    <path d="M298 134 L298 198" marker-end="url(#ah-proximity)"/>
    <path d="M244 222 L116 222" marker-end="url(#ah-proximity)"/>
    <path d="M62 198 L62 136" marker-end="url(#ah-proximity)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="180" y="31.5">Client</text>
    <text x="62" y="109" font-weight="600">Search</text>
    <text x="62" y="125" font-size="12">geo index in RAM</text>
    <text x="298" y="109" font-weight="600">Place service</text>
    <text x="298" y="125" font-size="12">details, edits</text>
    <text x="180" y="109" font-weight="600">Cache</text>
    <text x="180" y="125" font-size="12">hot places</text>
    <text x="62" y="219" font-weight="600">Index builder</text>
    <text x="62" y="235" font-size="12">cells to IDs</text>
    <text x="298" y="219" font-weight="600">Places DB</text>
    <text x="298" y="235" font-size="12">source of truth</text>
    <text x="92" y="62" font-size="12" text-anchor="end">nearby</text>
    <text x="268" y="62" font-size="12" text-anchor="start">details</text>
    <text x="180" y="214" font-size="12">change stream</text>
    <text x="38" y="172" font-size="12">load</text>
  </g>
</svg>
<figcaption>Proximity search. The geo index is small enough to keep in memory on every search server. It returns IDs, and details come from a cache in front of the database that owns the data.</figcaption>
</figure>

A search goes to a **search server**, which turns the circle into a handful of cells, collects the place IDs in those cells from its in-memory index, computes true distances, filters and sorts. Details for the returned IDs come from a cache in front of the places database. Writes go to the database; a change stream (or a periodic rebuild) updates the index on every search server.

### Why ordinary indexes fail

A B-tree index on `lat` finds all places in a latitude band quickly, and one on `lng` finds a longitude band. A circle is the intersection of the two, and the database would have to scan one band (a strip around the whole planet) and filter it by the other. The fix is to map two-dimensional locations to **one-dimensional keys that preserve nearness**, so that nearby places tend to have nearby keys and a range scan or prefix lookup finds them.

### Deep dive: geohash

A **geohash** encodes a point by repeatedly halving the world. Start with longitude in $[-180, 180]$: is the point in the right half? Write 1, otherwise 0. Then halve latitude in $[-90, 90]$ the same way. Alternate, refining the box each time. Every 5 bits become one base-32 character. Each extra character shrinks the cell by a factor of 32, alternating which side gets the extra bit.

The essential property: **a geohash prefix is a rectangle**, and all points inside that rectangle share the prefix. So "places in this cell" is a prefix query, which a sorted index answers as a range scan, exactly like the typeahead prefix lookup.

| Length | Cell size at the equator |
|---|---|
| 4 | about 39 km by 20 km |
| 5 | about 4.9 km by 4.9 km |
| 6 | about 1.2 km by 0.6 km |
| 7 | about 153 m by 153 m |

**The edge problem.** Two points a meter apart can sit on opposite sides of a cell boundary and share no prefix at all. Searching only the query's own cell misses them. The standard fix is to search the query's cell **and its 8 neighbors**, using a cell size at least as large as the radius. Then every point within the radius is in one of the 9 cells, and a final exact distance check removes the extra matches from the corners.

```python
import bisect

BASE32 = "0123456789bcdefghjkmnpqrstuvwxyz"     # no a, i, l, o


def geohash_encode(lat, lng, precision):
    lat_lo, lat_hi, lng_lo, lng_hi = -90.0, 90.0, -180.0, 180.0
    code, value, n_bits, use_lng = [], 0, 0, True
    while len(code) < precision:
        if use_lng:
            mid = (lng_lo + lng_hi) / 2
            bit = lng >= mid
            lng_lo, lng_hi = (mid, lng_hi) if bit else (lng_lo, mid)
        else:
            mid = (lat_lo + lat_hi) / 2
            bit = lat >= mid
            lat_lo, lat_hi = (mid, lat_hi) if bit else (lat_lo, mid)
        value, n_bits, use_lng = value * 2 + bit, n_bits + 1, not use_lng
        if n_bits == 5:
            code.append(BASE32[value])
            value, n_bits = 0, 0
    return "".join(code)


def geohash_bounds(code):
    lat_lo, lat_hi, lng_lo, lng_hi = -90.0, 90.0, -180.0, 180.0
    use_lng = True
    for ch in code:
        value = BASE32.index(ch)
        for shift in range(4, -1, -1):
            bit = (value >> shift) & 1
            if use_lng:
                mid = (lng_lo + lng_hi) / 2
                lng_lo, lng_hi = (mid, lng_hi) if bit else (lng_lo, mid)
            else:
                mid = (lat_lo + lat_hi) / 2
                lat_lo, lat_hi = (mid, lat_hi) if bit else (lat_lo, mid)
            use_lng = not use_lng
    return lat_lo, lat_hi, lng_lo, lng_hi


def geohash_neighbors(code):
    lat_lo, lat_hi, lng_lo, lng_hi = geohash_bounds(code)
    height, width = lat_hi - lat_lo, lng_hi - lng_lo
    center_lat, center_lng = (lat_lo + lat_hi) / 2, (lng_lo + lng_hi) / 2
    cells = set()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            lat = center_lat + dy * height
            if (dx, dy) == (0, 0) or not -90 < lat < 90:
                continue
            lng = (center_lng + dx * width + 180) % 360 - 180      # wrap across the date line
            cells.add(geohash_encode(lat, lng, len(code)))
    return cells


def haversine_km(lat1, lng1, lat2, lng2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def cell_size_km(precision, lat=0.0):
    bits = 5 * precision
    lng_bits, lat_bits = (bits + 1) // 2, bits // 2
    height = 180 / 2 ** lat_bits * 110.57
    width = 360 / 2 ** lng_bits * 111.32 * math.cos(math.radians(lat))
    return width, height


def precision_for_radius(radius_km, lat):
    """The longest geohash whose cells are still at least radius_km on each side."""
    for precision in range(12, 0, -1):
        width, height = cell_size_km(precision, min(89.0, abs(lat) + 1.0))   # small safety margin
        if width >= radius_km and height >= radius_km:
            return precision
    return 1


class GeohashIndex:
    """Sorted (geohash, id) pairs: a prefix lookup is a range scan, as in a B-tree."""

    def __init__(self, places, precision=9):
        self.places = places
        self.entries = sorted((geohash_encode(lat, lng, precision), pid) for pid, (lat, lng) in places.items())
        self.keys = [key for key, _ in self.entries]

    def ids_with_prefix(self, prefix):
        lo = bisect.bisect_left(self.keys, prefix)
        hi = bisect.bisect_left(self.keys, prefix + "~")          # "~" sorts after every base-32 digit
        return [pid for _, pid in self.entries[lo:hi]]

    def nearby(self, lat, lng, radius_km):
        center = geohash_encode(lat, lng, precision_for_radius(radius_km, lat))
        found = []
        for cell in {center} | geohash_neighbors(center):
            for pid in self.ids_with_prefix(cell):
                distance = haversine_km(lat, lng, *self.places[pid])
                if distance <= radius_km:
                    found.append((round(distance, 6), pid))
        return sorted(found)


def test_geohash_known_values():
    assert geohash_encode(42.6, -5.6, 5) == "ezs42"
    assert geohash_encode(57.64911, 10.40744, 11) == "u4pruydqqvj"
    lat_lo, lat_hi, lng_lo, lng_hi = geohash_bounds("ezs42")
    assert lat_lo <= 42.6 <= lat_hi and lng_lo <= -5.6 <= lng_hi


def test_cell_sizes_match_the_table():
    w5, h5 = cell_size_km(5)
    w6, h6 = cell_size_km(6)
    assert 4.8 < w5 < 5.0 and 4.8 < h5 < 5.0
    assert 1.1 < w6 < 1.3 and 0.55 < h6 < 0.65


def test_nearby_matches_brute_force():
    rng = random.Random(3)
    places = {i: (rng.uniform(32.70, 33.10), rng.uniform(-97.00, -96.60)) for i in range(3000)}
    index = GeohashIndex(places)
    for _ in range(15):
        lat, lng = rng.uniform(32.75, 33.05), rng.uniform(-96.95, -96.65)
        for radius in (0.5, 2.0, 5.0):
            expected = sorted((round(haversine_km(lat, lng, *p), 6), pid)
                              for pid, p in places.items() if haversine_km(lat, lng, *p) <= radius)
            assert index.nearby(lat, lng, radius) == expected
```

The lookup cost is 9 range scans plus a distance check on each candidate, so it is proportional to the number of places in a 3 by 3 block of cells. With the cell size matched to the radius, that block covers 9 squares of side $r$ against a circle of area $\pi r^2 \approx 3.14 r^2$, so roughly a third of the candidates are real results.

Geohash has two weaknesses. Cells near the poles get very thin, since a degree of longitude shrinks toward zero there. And the cell size is fixed per query, so a search in central Tokyo and one in rural Montana use the same cell size although one cell may hold thousands of places and the other none.

### Deep dive: quadtrees and S2

A **quadtree** adapts the cells to the data. Start with one cell covering the whole area. When a cell holds more than a set number of points, split it into four quadrants and move its points into them. Dense cities end up as deep trees of tiny cells; empty oceans stay as one large leaf. A range query descends only into quadrants that overlap the query rectangle.

```python
class QuadTree:
    def __init__(self, x0, y0, x1, y1, capacity=8, depth=0, max_depth=20):
        self.bounds = (x0, y0, x1, y1)
        self.capacity, self.depth, self.max_depth = capacity, depth, max_depth
        self.points = []            # (x, y, item) while this node is a leaf
        self.children = None

    def _contains(self, x, y):
        x0, y0, x1, y1 = self.bounds
        return x0 <= x <= x1 and y0 <= y <= y1

    def insert(self, x, y, item):
        if not self._contains(x, y):
            return False
        if self.children is None:
            if len(self.points) < self.capacity or self.depth == self.max_depth:
                self.points.append((x, y, item))
                return True
            self._split()
        return any(child.insert(x, y, item) for child in self.children)

    def _split(self):
        x0, y0, x1, y1 = self.bounds
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        args = (self.capacity, self.depth + 1, self.max_depth)
        self.children = [QuadTree(x0, y0, mx, my, *args), QuadTree(mx, y0, x1, my, *args),
                         QuadTree(x0, my, mx, y1, *args), QuadTree(mx, my, x1, y1, *args)]
        points, self.points = self.points, []
        for x, y, item in points:
            any(child.insert(x, y, item) for child in self.children)

    def query(self, qx0, qy0, qx1, qy1):
        x0, y0, x1, y1 = self.bounds
        if qx1 < x0 or qx0 > x1 or qy1 < y0 or qy0 > y1:
            return []                                   # no overlap: skip the whole subtree
        if self.children is None:
            return [item for x, y, item in self.points if qx0 <= x <= qx1 and qy0 <= y <= qy1]
        return [item for child in self.children for item in child.query(qx0, qy0, qx1, qy1)]

    def leaves(self):
        if self.children is None:
            return [self]
        return [leaf for child in self.children for leaf in child.leaves()]


def test_quadtree_query_and_adaptivity():
    rng = random.Random(4)
    tree = QuadTree(0, 0, 100, 100, capacity=8)
    points = [(rng.uniform(40, 45), rng.uniform(40, 45)) for _ in range(1500)]   # a dense "city"
    points += [(rng.uniform(0, 100), rng.uniform(0, 100)) for _ in range(500)]   # sparse countryside
    for i, (x, y) in enumerate(points):
        assert tree.insert(x, y, i)
    for _ in range(50):
        qx, qy = rng.uniform(0, 95), rng.uniform(0, 95)
        w = rng.uniform(0.5, 10)
        expected = {i for i, (x, y) in enumerate(points) if qx <= x <= qx + w and qy <= y <= qy + w}
        assert set(tree.query(qx, qy, qx + w, qy + w)) == expected
    city = [leaf.depth for leaf in tree.leaves() if leaf.bounds[0] >= 40 and leaf.bounds[2] <= 45
            and leaf.bounds[1] >= 40 and leaf.bounds[3] <= 45]
    elsewhere = [leaf.depth for leaf in tree.leaves() if leaf.bounds[0] >= 60 and leaf.bounds[1] >= 60]
    assert max(city) > max(elsewhere) + 2          # cells are much smaller where the data is dense
```

The quadtree here works on plane coordinates, which is fine for a city-sized area. Its costs: it lives in memory as a pointer structure, so it is built at startup and rebuilt or patched on change rather than stored in an ordinary database index. With 100 million places and leaves of up to 100 points, there are about a million leaves, which is a modest structure.

**S2** (from Google) handles the whole sphere properly. It projects the Earth onto the six faces of a cube, subdivides each face as a quadtree down to 30 levels (leaf cells are about a centimeter across), and numbers the cells along a Hilbert curve, a space-filling curve that keeps nearby cells numerically close more consistently than geohash's interleaving does. Each cell is a 64-bit integer, and a region such as a circle is approximated by a **covering**: a small set of cells, of mixed sizes, whose union contains the region. A search becomes a handful of integer range scans. **H3** (from Uber) uses hexagons instead, which have the useful property that all six neighbors of a cell are at the same distance from it.

| Index | Cells | Strength | Weakness |
|---|---|---|---|
| Geohash | Fixed-size rectangles from a string prefix | Simple, works in any sorted key-value store | Poor near poles, one size per query |
| Quadtree | Squares that split where data is dense | Adapts to density | An in-memory structure to build and maintain |
| S2 | Hilbert-ordered cells on a cube, mixed sizes | Correct on the sphere, compact coverings | More complex to understand and debug |
| H3 | Hexagons | Uniform neighbor distances, good for aggregation | Cells do not nest exactly |

### Trade-offs and what would change the design

- Replicating the whole index trades memory on every server for no cross-server queries. At 1.6 GB, that trade is easy.
- New places appear after the index refresh delay, which the requirements allow.
- **If the objects moved** (drivers updating their position every few seconds), writes would dominate: millions of updates per minute. The index would become an in-memory map from cell to the set of driver IDs currently in it, updated by removing a driver from the old cell and adding it to the new one, with entries that expire if a driver stops reporting. A quadtree that rebalances constantly would be the wrong choice there.
- **If results were ranked** by more than distance (rating, open now, relevance), the geo index would produce candidates, and a ranking step would order them, the same two-stage shape as [ML system design](./ml-system-design).

## Case study 7: a distributed job scheduler

Users register jobs to run at a given time ("send this reminder at 9:00 tomorrow") or on a schedule ("rebuild this report every hour"), and the system runs them on a pool of workers.

### Requirements

- Create, cancel and inspect jobs: one-off at a time, or recurring with a cron-style schedule.
- Run each job close to its scheduled time, within a few seconds.
- Retry failed runs with a limit; enforce a timeout per run.
- Keep a history of runs with their status.
- Out of scope: dependencies between jobs (workflows), allocating CPU and memory to jobs (that is a cluster scheduler).

Non-functional: **no job is ever silently skipped**, even if schedulers or workers crash. **A job should not run twice at the same time**, and duplicate runs should be rare and harmless. The system must survive the spike at round times, since people schedule things at midnight and on the hour far more than at 00:17.

### Estimates

Assume 100 million jobs stored, 100 million runs per day, and 5 million jobs scheduled exactly at midnight UTC.

- Average run rate: $10^8 / 86{,}400 \approx 1{,}200$ per second.
- Midnight spike: 5 million runs become due in the same second, about 4,000 times the average rate.
- Jobs table: at about 500 bytes per job, 50 GB. Runs history: 100 million rows per day at about 200 bytes is 20 GB per day; keep 30 days, 600 GB.

Conclusions: storage is modest. The hard parts are finding due jobs efficiently without scanning 100 million rows, making sure exactly one worker takes each run even when workers die mid-run, and smoothing the midnight spike.

### API and data model

```text
POST   /jobs        body: schedule (run_at or cron + time zone), handler, payload,
                          timeout_s, max_attempts, idempotency_key      returns: job_id
GET    /jobs/{id}                       returns: job, next_run_at
GET    /jobs/{id}/runs                  returns: run history
DELETE /jobs/{id}
```

- **Jobs**: `job_id`, `schedule`, `time_zone`, `next_run_at` (indexed), `handler`, `payload`, `timeout_s`, `max_attempts`. Partitioned by a hash of `job_id`.
- **Runs**: `run_id`, `job_id`, `scheduled_for` (together with `job_id` unique, so one scheduled time produces at most one run), `status`, `attempt`, `owner`, `lease_until`, `fencing_token`.

### High-level design

<figure>
<svg viewBox="0 0 360 330" width="360" role="img" aria-label="Job scheduler: clients create jobs through the job API into the jobs database; schedulers that each own a partition poll for due jobs and enqueue runs; workers take runs, record status and heartbeats in the runs table; a reaper requeues runs whose lease expired">
  <defs><marker id="ah-scheduler" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="10" width="104" height="34" rx="4"/>
    <rect x="128" y="10" width="104" height="34" rx="4"/>
    <rect x="246" y="6" width="104" height="44" rx="14" fill="currentColor" fill-opacity="0.08"/>
    <rect x="10" y="100" width="104" height="44" rx="4"/>
    <rect x="128" y="100" width="104" height="44" rx="14" fill="currentColor" fill-opacity="0.08"/>
    <rect x="246" y="100" width="104" height="44" rx="4"/>
    <rect x="246" y="196" width="104" height="44" rx="14" fill="currentColor" fill-opacity="0.08"/>
    <rect x="10" y="196" width="104" height="44" rx="4"/>
    <path d="M114 27 L126 27" marker-end="url(#ah-scheduler)"/>
    <path d="M232 27 L244 27" marker-end="url(#ah-scheduler)"/>
    <path d="M84 100 L250 52" marker-end="url(#ah-scheduler)"/>
    <path d="M114 122 L126 122" marker-end="url(#ah-scheduler)"/>
    <path d="M232 122 L244 122" marker-end="url(#ah-scheduler)"/>
    <path d="M298 144 L298 194" marker-end="url(#ah-scheduler)"/>
    <path d="M244 218 L116 218" marker-end="url(#ah-scheduler)"/>
    <path d="M90 196 L160 146" marker-end="url(#ah-scheduler)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="62" y="31.5">Client</text>
    <text x="180" y="31.5">Job API</text>
    <text x="298" y="25" font-weight="600">Jobs DB</text>
    <text x="298" y="41" font-size="12">next_run_at</text>
    <text x="62" y="119" font-weight="600">Schedulers</text>
    <text x="62" y="135" font-size="12">one per partition</text>
    <text x="180" y="119" font-weight="600">Run queue</text>
    <text x="180" y="135" font-size="12">due runs</text>
    <text x="298" y="119" font-weight="600">Workers</text>
    <text x="298" y="135" font-size="12">run, heartbeat</text>
    <text x="298" y="215" font-weight="600">Runs table</text>
    <text x="298" y="231" font-size="12">status, lease</text>
    <text x="62" y="215" font-weight="600">Reaper</text>
    <text x="62" y="231" font-size="12">expired leases</text>
    <text x="118" y="72" font-size="12">poll due</text>
    <text x="320" y="172" font-size="12" text-anchor="start">status</text>
    <text x="180" y="236" font-size="12">scan</text>
    <text x="132" y="186" font-size="12" text-anchor="start">requeue</text>
  </g>
</svg>
<figcaption>A job scheduler. Schedulers turn due jobs into runs, workers execute them under a lease, and a reaper puts back any run whose worker stopped heartbeating. Nothing is lost if any one box dies.</figcaption>
</figure>

The jobs table is split into partitions, and each **scheduler** instance owns some partitions through a lease, so exactly one scheduler scans each partition. Every second it asks its partitions for jobs with `next_run_at <= now`, creates a run row for each (the unique key on `job_id, scheduled_for` makes this safe to repeat), puts the run on a queue, and advances `next_run_at` to the following occurrence.

**Workers** take runs from the queue, claim each with a lease, execute it, renew the lease with heartbeats while it runs, and record the outcome. A **reaper** finds runs whose lease expired, meaning the worker died or hung, and puts them back on the queue for another attempt.

### Deep dive: claiming work exactly once with leases and fencing

A worker that takes a run must mark it as its own so that no other worker takes it too. A plain lock is dangerous: if the worker dies, the lock is held forever and the run never finishes. A **lease** is a lock with an expiry. The worker owns the run until `lease_until` and must renew before then. If it dies, the lease lapses and the run can be claimed again.

Claiming must be a single atomic step: "set the owner to me if the run is pending, or if its lease has expired". As a conditional `UPDATE` the database guarantees that two workers cannot both succeed. In PostgreSQL the same thing is often written as `SELECT ... FOR UPDATE SKIP LOCKED`, which lets many workers each grab a different due row without waiting on one another.

Leases create a subtle problem. A worker can pause (a long garbage collection, a stalled disk, a laptop lid closed) past its lease expiry without knowing it. Meanwhile another worker legitimately claims the run. Then the first wakes up and finishes its work, so two workers have both acted. The fix is a **fencing token**: a number that increases every time the run is claimed. Each claim gets a larger token, every write the worker makes downstream carries it, and the downstream store rejects any write with a token smaller than the largest it has seen. The stale worker's writes bounce off. Martin Kleppmann's essay listed under Further reading explains this in detail.

The code uses `sqlite3` (the `RETURNING` clause needs SQLite 3.35 or later) to make the conditional update real.

```python
import sqlite3


def make_runs_db():
    db = sqlite3.connect(":memory:", isolation_level=None)     # autocommit: each statement is atomic
    db.execute("""CREATE TABLE runs (
        id INTEGER PRIMARY KEY, job TEXT, due_at REAL, status TEXT DEFAULT 'pending',
        owner TEXT, lease_until REAL, fence INTEGER DEFAULT 0, attempts INTEGER DEFAULT 0)""")
    db.execute("CREATE INDEX runs_by_due ON runs (status, due_at)")
    return db


def claim_run(db, worker, now, lease_s):
    """Atomically take the oldest due run (or one whose lease expired). Returns (id, fence) or None."""
    return db.execute("""
        UPDATE runs SET status = 'running', owner = ?, lease_until = ?,
                        fence = fence + 1, attempts = attempts + 1
        WHERE id = (SELECT id FROM runs
                    WHERE (status = 'pending' AND due_at <= ?)
                       OR (status = 'running' AND lease_until < ?)
                    ORDER BY due_at LIMIT 1)
        RETURNING id, fence""", (worker, now + lease_s, now, now)).fetchone()


def renew_lease(db, run_id, fence, now, lease_s):
    cur = db.execute("UPDATE runs SET lease_until = ? WHERE id = ? AND fence = ? AND status = 'running'",
                     (now + lease_s, run_id, fence))
    return cur.rowcount == 1          # False means someone else owns the run now: stop working


def finish_run(db, run_id, fence):
    cur = db.execute("UPDATE runs SET status = 'done' WHERE id = ? AND fence = ? AND status = 'running'",
                     (run_id, fence))
    return cur.rowcount == 1


class FencedStore:
    """A downstream resource that rejects writes carrying an older fencing token."""

    def __init__(self):
        self.data, self.highest_token = {}, {}

    def write(self, key, value, token):
        if token < self.highest_token.get(key, 0):
            return False
        self.highest_token[key] = token
        self.data[key] = value
        return True


def test_lease_expiry_and_fencing_stop_a_stale_worker():
    db = make_runs_db()
    db.execute("INSERT INTO runs (job, due_at) VALUES ('rebuild-report', 0)")
    store = FencedStore()

    run_a = claim_run(db, "worker-a", now=1, lease_s=10)
    assert run_a == (1, 1)
    assert claim_run(db, "worker-b", now=2, lease_s=10) is None       # held by A

    # Worker A pauses for 15 seconds without renewing. Its lease ends at 11.
    run_b = claim_run(db, "worker-b", now=12, lease_s=10)
    assert run_b == (1, 2)                                            # B takes over with a larger token
    assert store.write("report", "from B", token=run_b[1])

    # A wakes up, unaware, and tries to carry on.
    assert not renew_lease(db, 1, fence=run_a[1], now=16, lease_s=10)
    assert not store.write("report", "from A", token=run_a[1])         # rejected by the fence
    assert not finish_run(db, 1, fence=run_a[1])
    assert finish_run(db, 1, fence=run_b[1])
    assert store.data["report"] == "from B"
    assert db.execute("SELECT status, attempts FROM runs").fetchone() == ("done", 2)


def test_each_due_run_is_claimed_once():
    db = make_runs_db()
    for i in range(20):
        db.execute("INSERT INTO runs (job, due_at) VALUES (?, ?)", (f"job-{i}", i % 5))
    claimed = []
    for attempt in range(40):
        row = claim_run(db, f"worker-{attempt % 4}", now=10, lease_s=30)
        if row:
            claimed.append(row[0])
    assert sorted(claimed) == list(range(1, 21))                      # all 20, none twice
```

Fencing protects resources that check tokens. For side effects that cannot (sending an email, calling a payment provider), the defense is the one from the other case studies: an **idempotency key** derived from `(job_id, scheduled_for)`, so that a second execution of the same run is recognized and ignored by whatever it calls. Leases plus idempotent handlers give "effectively once", which is the practical meaning of exactly-once in distributed systems.

### Deep dive: finding due jobs and the midnight spike

**Finding due jobs.** An index on `next_run_at` turns "what is due?" into a range scan from the start of the index to `now`, which touches only due rows. With the table partitioned, each scheduler scans only its own partitions, so scanning work is divided and no two schedulers enqueue the same job. Advancing `next_run_at` in the same transaction as creating the run means a scheduler crash between the two steps cannot skip or double a run.

**A timing wheel** handles near-term timers in memory cheaply. It is a circular array of slots, each covering one tick (say one second). Scheduling a timer $d$ ticks ahead drops it into slot $(\text{current} + d) \bmod n$ along with how many full turns it must wait. Each tick, the wheel advances one slot and fires that slot's timers whose turn count has reached zero. Both scheduling and firing are $O(1)$ per timer, compared with $O(\log n)$ for a heap. Schedulers can load the next few minutes of due jobs into a wheel and fire them precisely, while the database remains the durable record.

```python
class TimingWheel:
    def __init__(self, n_slots):
        self.slots = [[] for _ in range(n_slots)]
        self.current = 0                       # slot for the current tick

    def schedule(self, ticks_ahead, item):
        ticks_ahead = max(1, ticks_ahead)
        slot = (self.current + ticks_ahead) % len(self.slots)
        rounds = (ticks_ahead - 1) // len(self.slots)      # full turns to wait before firing
        self.slots[slot].append([rounds, item])

    def tick(self):
        self.current = (self.current + 1) % len(self.slots)
        due, waiting = [], []
        for entry in self.slots[self.current]:
            if entry[0] == 0:
                due.append(entry[1])
            else:
                entry[0] -= 1
                waiting.append(entry)
        self.slots[self.current] = waiting
        return due


def test_timing_wheel_fires_on_time_across_turns():
    wheel = TimingWheel(n_slots=8)
    delays = {"a": 1, "b": 3, "c": 8, "d": 9, "e": 20, "f": 16}
    for name, delay in delays.items():
        wheel.schedule(delay, name)
    fired_at = {}
    for t in range(1, 25):
        for name in wheel.tick():
            fired_at[name] = t
    assert fired_at == delays
```

**The midnight spike.** If 5 million runs are due at 00:00:00, the queue receives them all at once and workers take many minutes to drain it, so most "midnight" jobs run late anyway, and every system they call gets a burst. Options, usually combined:

- **Jitter where allowed.** For jobs that only need "daily", spread the actual time over a window by hashing the job ID to an offset. This turns a spike into a plateau.
- **Pre-enqueue.** Schedulers look a minute ahead and load due runs into the timing wheel early, so the database scan is not on the critical second.
- **Priorities.** Jobs whose time matters precisely go on a high-priority queue.

**Time is harder than it looks.** Cron schedules are in a time zone, and daylight saving time makes some local times happen twice (a job at 01:30 on the autumn change) and some never (02:30 on the spring change). The system must decide and document what happens. It must also decide what happens to runs missed during an outage: run every missed occurrence (catch up), run only the latest, or skip them. A report should probably run once; a billing job may need every missed period. That is a per-job setting, not a global one.

### Trade-offs and what would change the design

- At-least-once execution with leases and idempotent handlers is far simpler than trying to guarantee exactly-once execution, which no system can do when the side effects live elsewhere.
- Lease length trades recovery speed (a dead worker's run waits until the lease expires) against false takeovers (a slow but alive worker loses its run). Heartbeats every few seconds with a lease of a few multiples of that is the usual balance.
- **If jobs depended on each other** (run B after A succeeds), this becomes a workflow engine: the unit of scheduling is a graph, and state is tracked per step. Airflow, Temporal and similar systems are built on exactly the claiming and leasing machinery above.
- **If precision of milliseconds were needed** (game timers, trading), the database poll would be too slow, and timers would live in memory, in timing wheels, replicated for durability.

## Case study 8: a payment system

A marketplace accepts card payments from customers, keeps a fee, and pays the rest out to merchants. Card details are handled by an external payment processor; this system records what happened to every cent.

### Requirements

- Charge a customer for an order, refund it fully or partly, and pay out merchants' balances daily.
- Every movement of money is recorded and explainable later.
- Out of scope: fraud detection, storing card numbers (the processor's tokenization keeps raw card data out of this system and reduces its compliance burden), currency conversion.

Non-functional: **correctness above all**. A customer must never be charged twice for one order. Money must never appear or disappear in the records. Every balance must be reconstructible from history. Payments are moderately latency-sensitive (a checkout waits for them) but availability yields to correctness: when unsure, the system says "pending", never "succeeded" or "failed" on a guess.

### Estimates

Assume 10 million payments per day, with peaks of 10 times the average during sales.

- Average: $10^7 / 86{,}400 \approx 116$ per second. Peak: about 1,200 per second.
- Ledger lines: about 4 per payment (charge, fee, later settlement and payout) is 40 million per day. At about 100 bytes each, 4 GB per day, about 1.5 TB per year, kept for many years.

Conclusions: the throughput fits a single well-provisioned relational database with replicas, which is a gift, because it provides **transactions**: several writes that all happen or none do. The design should exploit that and stay on one strongly consistent database as long as possible. The hard parts are the call to the outside world, which cannot be part of a database transaction, and proving afterwards that the records match reality.

### API and data model

```text
POST /payments         header: Idempotency-Key
                       body: order_id, amount_minor, currency, customer, merchant, payment_method_token
                       returns: payment_id, status (succeeded | pending | failed)
GET  /payments/{id}
POST /payments/{id}/refunds   header: Idempotency-Key    body: amount_minor
POST /processor/webhooks      events from the processor: charge succeeded, failed, disputed
```

Amounts are **integers in minor units** (cents for dollars). Floating-point numbers cannot represent most decimal fractions exactly, so `0.1 + 0.2 != 0.3` in binary floating point and sums of prices drift (see [Numbers, truthiness and equality](../python/numbers-and-truthiness)). Integers add exactly.

- **Payments**: `payment_id`, `idempotency_key` (unique), `order_id`, `amount_minor`, `currency`, `status`, `processor_charge_id`. The status follows a state machine: `created` to `pending` to `succeeded` or `failed`, and later `refunded` or `disputed`. Transitions only move forward.
- **Ledger entries**: `entry_id`, `transaction_id`, `account`, `amount_minor` (positive for a debit, negative for a credit), `created_at`. **Append-only**: never updated, never deleted.
- **Idempotency keys**: `key`, `request_hash`, `status`, `response`.
- **Outbox**: events to publish, written in the same transaction as the change they describe.

### High-level design

<figure>
<svg viewBox="0 0 360 330" width="360" role="img" aria-label="Payment system: the client calls the payment service with an idempotency key; the service calls the external payment processor and writes payment state, ledger entries and an outbox row in one database transaction; an outbox relay publishes events to payouts and notifications; reconciliation compares the ledger with processor and bank reports">
  <defs><marker id="ah-payments" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="10" width="104" height="44" rx="4"/>
    <rect x="128" y="10" width="104" height="44" rx="4"/>
    <rect x="246" y="10" width="104" height="44" rx="4" stroke-dasharray="5 4"/>
    <rect x="128" y="100" width="104" height="54" rx="14" fill="currentColor" fill-opacity="0.08"/>
    <rect x="10" y="190" width="104" height="44" rx="4"/>
    <rect x="246" y="190" width="104" height="44" rx="4"/>
    <rect x="10" y="276" width="104" height="44" rx="4"/>
    <rect x="246" y="276" width="104" height="44" rx="4" stroke-dasharray="5 4"/>
    <path d="M114 32 L126 32" marker-end="url(#ah-payments)"/>
    <path d="M232 26 L244 26" marker-end="url(#ah-payments)"/>
    <path d="M244 40 L234 40" marker-end="url(#ah-payments)"/>
    <path d="M180 54 L180 98" marker-end="url(#ah-payments)"/>
    <path d="M150 154 L80 188" marker-end="url(#ah-payments)"/>
    <path d="M210 154 L280 188" marker-end="url(#ah-payments)"/>
    <path d="M62 234 L62 274" marker-end="url(#ah-payments)"/>
    <path d="M298 276 L298 236" marker-end="url(#ah-payments)"/>
    <path d="M326 54 L326 188" stroke-dasharray="5 4" marker-end="url(#ah-payments)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="62" y="29" font-weight="600">Client</text>
    <text x="62" y="45" font-size="12">with key</text>
    <text x="180" y="29" font-weight="600">Payment svc</text>
    <text x="180" y="45" font-size="12">state machine</text>
    <text x="298" y="29" font-weight="600">Processor</text>
    <text x="298" y="45" font-size="12">external PSP</text>
    <text x="180" y="124" font-weight="600">Payments DB</text>
    <text x="180" y="140" font-size="12">ledger, outbox</text>
    <text x="62" y="209" font-weight="600">Outbox relay</text>
    <text x="62" y="225" font-size="12">publish events</text>
    <text x="298" y="209" font-weight="600">Reconcile</text>
    <text x="298" y="225" font-size="12">daily match</text>
    <text x="62" y="295" font-weight="600">Payouts</text>
    <text x="62" y="311" font-size="12">to merchants</text>
    <text x="298" y="295" font-weight="600">Bank files</text>
    <text x="298" y="311" font-size="12">statements</text>
    <text x="206" y="82" font-size="12" text-anchor="start">one transaction</text>
    <text x="90" y="172" font-size="12" text-anchor="end">outbox</text>
    <text x="270" y="172" font-size="12" text-anchor="start">ledger</text>
    <text x="318" y="130" font-size="12" text-anchor="end">report</text>
  </g>
</svg>
<figcaption>Payments. One database transaction records the payment state, the balanced ledger entries and an outbox event together. Reconciliation later checks the ledger against what the processor and the bank say actually happened.</figcaption>
</figure>

A payment request carries an idempotency key. The service records the attempt, calls the processor with the same key, and then, **in one database transaction**, updates the payment status, writes the balanced ledger entries and adds an event to the **outbox** table. A relay reads the outbox and publishes events to payouts, receipts and analytics. Because the event is written in the same transaction as the state change, there is never a payment without its event or an event without its payment: this is the **transactional outbox** pattern. A **reconciliation** job compares the ledger with the processor's settlement reports and the bank's statements every day.

### Deep dive: idempotency across the call to the processor

The dangerous moment is the network call to the processor. Suppose the processor charges the card, and then the response is lost to a timeout. The service does not know whether the customer was charged. Retrying blindly may charge twice; giving up may leave a charged customer with no order.

The rules that make this safe:

1. **Record the intent first.** Before calling out, store the idempotency key and a `started` state. A retry with the same key will find it.
2. **Pass the key downstream.** Processors accept an idempotency key too, so a repeated charge request with the same key returns the original charge instead of making a second one. Stripe's article on idempotency in Further reading describes exactly this API design.
3. **On an unknown outcome, ask, do not guess.** A timeout leaves the payment `pending`. A retry with the same key, a status query to the processor, or the processor's webhook resolves it.
4. **Reject a key reused for a different request.** The same key with a different amount is a client bug, and silently returning the old result would hide it.

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class LedgerEntry:
    txn_id: str
    account: str
    amount: int            # minor units; positive is a debit, negative is a credit


class Ledger:
    def __init__(self):
        self.entries = []
        self.txn_ids = set()

    def post(self, txn_id, lines):
        """Append one balanced transaction. Posting the same txn_id twice is a no-op."""
        if txn_id in self.txn_ids:
            return False
        if any(not isinstance(amount, int) for _, amount in lines):
            raise TypeError("amounts must be integers in minor units")
        if len(lines) < 2 or sum(amount for _, amount in lines) != 0:
            raise ValueError("debits and credits must balance")
        self.entries.extend(LedgerEntry(txn_id, account, amount) for account, amount in lines)
        self.txn_ids.add(txn_id)
        return True

    def balance(self, account):
        return sum(e.amount for e in self.entries if e.account == account)

    def check_invariants(self):
        per_txn = {}
        for e in self.entries:
            per_txn[e.txn_id] = per_txn.get(e.txn_id, 0) + e.amount
        assert all(total == 0 for total in per_txn.values()), "an unbalanced transaction"
        assert sum(e.amount for e in self.entries) == 0, "money created or destroyed"


class FakeProcessor:
    """Stands in for the card processor. Like real ones, it deduplicates by idempotency key."""

    def __init__(self):
        self.charges = {}
        self.lose_next_response = False

    def charge(self, key, amount):
        if key not in self.charges:
            self.charges[key] = {"id": f"ch_{len(self.charges) + 1}", "amount": amount}
        if self.lose_next_response:
            self.lose_next_response = False
            raise TimeoutError("charged, but the response was lost")
        return self.charges[key]


class PaymentService:
    FEE_BASIS_POINTS = 300                    # 3%

    def __init__(self, processor, ledger):
        self.processor, self.ledger = processor, ledger
        self.keys = {}                        # idempotency key -> record (a unique-keyed table in practice)

    def create_payment(self, key, amount, merchant):
        request = (amount, merchant)
        record = self.keys.get(key)
        if record is None:
            record = self.keys[key] = {"request": request, "status": "started"}
        elif record["request"] != request:
            raise ValueError("idempotency key reused for a different request")
        elif record["status"] == "succeeded":
            return record["response"]                     # a retry: replay the first answer

        try:
            charge = self.processor.charge(key, amount)    # the same key goes downstream
        except TimeoutError:
            record["status"] = "pending"                   # unknown outcome: never guess
            return {"status": "pending"}

        fee = amount * self.FEE_BASIS_POINTS // 10_000
        # In production the next three writes are one database transaction.
        self.ledger.post(f"charge:{charge['id']}", [
            ("processor_receivable", amount),              # the processor owes us the money
            (f"merchant_payable:{merchant}", -(amount - fee)),
            ("fee_revenue", -fee),
        ])
        record["response"] = {"status": "succeeded", "charge": charge["id"]}
        record["status"] = "succeeded"
        return record["response"]


def test_lost_response_and_retry_charge_exactly_once():
    processor, ledger = FakeProcessor(), Ledger()
    service = PaymentService(processor, ledger)
    processor.lose_next_response = True
    assert service.create_payment("order-42", 10_000, "m1") == {"status": "pending"}
    retried = service.create_payment("order-42", 10_000, "m1")      # the client retries
    again = service.create_payment("order-42", 10_000, "m1")        # and once more
    assert retried == again == {"status": "succeeded", "charge": "ch_1"}
    assert len(processor.charges) == 1                               # the card was charged once
    assert ledger.balance("merchant_payable:m1") == -9_700
    assert ledger.balance("fee_revenue") == -300
    ledger.check_invariants()


def test_key_reuse_with_a_different_amount_is_rejected():
    service = PaymentService(FakeProcessor(), Ledger())
    service.create_payment("k1", 500, "m1")
    try:
        service.create_payment("k1", 900, "m1")
        assert False
    except ValueError:
        pass


def test_floats_are_not_money():
    assert 0.1 + 0.2 != 0.3
    total = 0.0
    for _ in range(10):
        total += 0.1                                                 # ten dimes
    assert total != 1.0                                              # 0.9999999999999999
    assert sum([10] * 10) == 100                                     # cents add exactly
```

The state machine matters as much as the key. A webhook saying "failed" must not overwrite a payment that is already `succeeded` and refunded; transitions are checked against the allowed ones, and events that arrive late or twice are ignored.

### Deep dive: the double-entry ledger and reconciliation

**Double-entry bookkeeping** records every movement of money as at least two entries that sum to zero: money leaves one account and arrives in another. Here debits are positive and credits negative. A $100 payment with a 3% fee posts:

| Account | Amount | Meaning |
|---|---|---|
| processor_receivable | +10,000 | The processor holds $100 that is ours to collect |
| merchant_payable:m1 | -9,700 | We owe the merchant $97 |
| fee_revenue | -300 | We earned $3 |

When the processor settles to the bank, a second transaction debits `bank` and credits `processor_receivable` by 10,000, bringing the receivable to zero. When the merchant is paid out, a third debits `merchant_payable:m1` and credits `bank` by 9,700.

Why go to this trouble when a single `balance` column per merchant would be simpler? Because of the **invariants** it gives:

- Every transaction sums to zero, and so the whole ledger sums to zero. If it does not, there is a bug, and the check is one query.
- Every balance is the sum of its entries, so any balance at any past moment can be recomputed, and any number can be explained by listing the entries behind it.
- Entries are never edited. A mistake is corrected by a new **reversing** transaction, so the history of the mistake and its fix both remain, which is what auditors require.

A mutable balance column has none of these. If a bug or a race adds $5 to it, the evidence is gone.

**Reconciliation** checks the ledger against the outside world. Every day the processor provides a settlement report of the charges it made, and the bank provides a statement of money that actually arrived. Reconciliation matches them line by line and reports **breaks**:

- In the processor's report but not in the ledger: a charge was made but never recorded, perhaps the timeout case where the retry never came.
- In the ledger but not in the report: something recorded as charged that the processor never did.
- In both, with different amounts: a partial capture, a fee deducted unexpectedly, or a bug.

```python
def reconcile(ledger_charges, processor_report):
    """Both arguments map a processor charge ID to an amount in minor units."""
    ours, theirs = set(ledger_charges), set(processor_report)
    return {
        "missing_in_ledger": sorted(theirs - ours),
        "missing_at_processor": sorted(ours - theirs),
        "amount_mismatch": sorted(c for c in ours & theirs if ledger_charges[c] != processor_report[c]),
    }


def test_ledger_rejects_unbalanced_and_float_entries():
    ledger = Ledger()
    try:
        ledger.post("t1", [("bank", 100), ("fee_revenue", -99)])
        assert False
    except ValueError:
        pass
    try:
        ledger.post("t2", [("bank", 0.1), ("fee_revenue", -0.1)])
        assert False
    except TypeError:
        pass
    assert ledger.post("t3", [("bank", 100), ("fee_revenue", -100)])
    assert not ledger.post("t3", [("bank", 100), ("fee_revenue", -100)])   # replay is a no-op
    ledger.check_invariants()


def test_settlement_and_payout_clear_the_intermediate_accounts():
    ledger = Ledger()
    service = PaymentService(FakeProcessor(), ledger)
    service.create_payment("o1", 10_000, "m1")
    ledger.post("settle:2026-12-01", [("bank", 10_000), ("processor_receivable", -10_000)])
    ledger.post("payout:m1:2026-12-02", [("merchant_payable:m1", 9_700), ("bank", -9_700)])
    assert ledger.balance("processor_receivable") == 0
    assert ledger.balance("merchant_payable:m1") == 0
    assert ledger.balance("bank") == 300 == -ledger.balance("fee_revenue")
    ledger.check_invariants()


def test_reconciliation_finds_each_kind_of_break():
    ours = {"ch_1": 10_000, "ch_2": 2_500, "ch_3": 4_000}
    theirs = {"ch_1": 10_000, "ch_2": 2_000, "ch_4": 7_000}
    assert reconcile(ours, theirs) == {
        "missing_in_ledger": ["ch_4"],
        "missing_at_processor": ["ch_3"],
        "amount_mismatch": ["ch_2"],
    }
```

Real reconciliation also has to handle timing: a charge made at 23:59 may appear in tomorrow's report, so unmatched items are held for a few days before being flagged. Every break gets an owner and a resolution, usually a correcting ledger transaction with a reference to the break.

### Trade-offs and what would change the design

- Payments choose consistency over availability. When the database is unreachable, the API fails rather than accepting payments it cannot record. That is the [CAP](./fundamentals#consistency-models-cap-and-pacelc) choice made deliberately.
- Synchronous processor calls make checkout latency depend on the processor. Some systems accept the order, return `pending`, and confirm asynchronously, which is better for availability and worse for the user who wants to know now.
- **At much higher volume**, the ledger would be partitioned by account. A transaction touching two accounts on different partitions then needs a distributed transaction or a saga with compensating entries, which is why ledgers are designed so most transactions stay within one partition (a merchant's entries together, with a few platform accounts aggregated in batches).
- **With several currencies**, every account is per currency, and conversion is a transaction through an exchange account with its own rate record, so each currency still balances on its own.
- **For a marketplace splitting one payment among several sellers**, the same ledger simply gets more lines per transaction. The splitting of cents among parties is the same problem as the [expense-sharing design](./low-level-design#worked-design-splitting-expenses).

## What the eight have in common

The same few ideas carried most of the weight across very different products:

1. **Find the number that dominates.** 400 hosts in parallel for the crawler, a 20-fold burst for notifications, 58,000 keystrokes per second for typeahead, 4,096 IDs per millisecond, 1.4 Tbit/s of video, 9 cells per proximity query, 5 million jobs at midnight, and in payments, one cent that must not go missing.
2. **Precompute what the hot path needs.** Top-$k$ lists in the trie, renditions before anyone presses play, a geo index in memory.
3. **Expect retries and duplicates, and make them harmless** with idempotency keys, unique constraints, conditional updates and fencing tokens.
4. **Keep one source of truth** and treat indexes, tries, caches and seen sets as derived data that can be rebuilt.
5. **Check invariants**: a polite gap per host, unique IDs, a ledger that sums to zero, runs that are claimed once.

## Common traps

- **Using one queue for everything.** A campaign or a midnight spike then delays the urgent messages and jobs behind it.
- **Trusting wall clocks** for uniqueness or ordering. Clocks jump, especially backwards after NTP corrections.
- **Random 64-bit IDs.** The birthday bound makes collisions likely long before the space looks full.
- **Searching only the cell that contains the point.** Neighbors across a cell boundary are missed.
- **Retrying a payment without the same idempotency key**, or treating a timeout as a failure.
- **Floats for money**, and mutable balance columns instead of an append-only ledger.
- **Locks without expiry**, or leases without fencing, for work that a paused process might resume.
- **Streaming video from the origin.** The bandwidth only works through a CDN.

## Explain it simply

A crawler is a librarian copying the world's books who must never knock on the same door twice in a row. A notification system is a post office that sorts one letter into millions of envelopes and keeps an express lane open for urgent mail. Typeahead is a phone book where every page already lists its most popular entries at the top. An ID generator is a ticket printer where every ticket carries the time, the printer's number and a counter, so no two can match. Video streaming is cutting a film into short clips at several qualities and storing copies in every neighborhood, so your player can switch quality between clips. Proximity search is labeling the map with nested grid squares so that "near me" becomes "in my square or the eight around it". A job scheduler is a kitchen ticket rail where each cook holds a ticket only while working on it, and a ticket held too long goes back on the rail. A payment ledger is a notebook in pen where every line has a matching line, so the totals always balance and nothing is ever erased.

## Practice questions

1. A crawler must fetch 400 pages per second and may contact each host at most once per second. Why does that force the frontier to have one queue per host, and what goes wrong with a single FIFO queue?
2. A Bloom filter has 10 bits per item and the best number of hashes. Roughly what is its false positive rate, and what does a false positive cost a crawler?
3. In the notification system, why does the API not perform the fan-out itself, and why are there separate queues per priority?
4. A channel worker sends a push notification and crashes before recording that it did. What happens next, and how could the duplicate be avoided entirely?
5. Why does the typeahead trie store a top-$k$ list at every node, and why can a count decrease not be applied with the same cheap update as an increase?
6. A Snowflake ID uses 41 bits of milliseconds, 10 bits of worker ID and 12 bits of sequence. How many years does it last, and how many IDs per second can one worker issue? What happens if two processes share a worker ID?
7. Why is a random 64-bit ID unsafe for a table that will hold a billion rows, while a random 122-bit ID is safe for a trillion?
8. A user is at the very edge of a geohash cell, and a coffee shop is 50 m away in the next cell. How does the search still find it, and why must the cell be at least as large as the radius?
9. When would you choose a quadtree over geohash, and what does S2 do better than both?
10. A worker's lease expires during a 20-second pause, another worker takes the run, and then the first wakes up. What stops the first worker from corrupting the result?
11. A payment request times out after the processor charged the card. Walk through what the client and server do so that the customer is charged exactly once.
12. Why is an append-only double-entry ledger safer than a `balance` column per account? Name two invariants it lets you check.

::: details Answers
1. With one fetch per host per second, sustaining 400 pages per second needs at least 400 hosts in progress at once. One queue per host plus a heap of next-allowed times lets fetchers always pick a host that is ready. A single FIFO queue fills with consecutive URLs from the same site (links tend to point within a site), so fetchers either stall waiting for that host or violate politeness.
2. With 10 bits per item and $k \approx 7$, the rate is about $(1 - e^{-0.7})^7 \approx 0.8\%$. A false positive makes the crawler believe a new URL was already seen, so that page is skipped. It is usually acceptable because important pages are linked from many places.
3. A campaign to 50 million users would make the API call take minutes and tie up an API server; enqueueing one message lets the API answer in milliseconds and lets fan-out be parallel and retryable. Separate priority queues keep login codes from waiting behind millions of campaign messages.
4. The queue redelivers the message, the delivery key was never recorded, and the user gets the notification twice. It is avoided only if the provider accepts a caller-supplied ID and drops repeats; otherwise the window is made as short as possible and the rare duplicate is accepted.
5. Without stored lists, answering a short prefix means visiting every query below it, possibly millions. With them, a lookup is $O(L + k)$. When a count goes up, each ancestor's new top $k$ is the best $k$ of its old list plus that query. When a count goes down the query may leave a list, and the replacement could be any query in the subtree that was not stored, so the subtree must be recomputed.
6. $2^{41}$ ms is about 69.7 years from the chosen epoch. One worker can issue 4,096 per millisecond, about 4.1 million per second. Two processes with the same worker ID can generate identical IDs in the same millisecond, which is the main real-world source of duplicates; leases on worker IDs prevent it.
7. The birthday bound gives a collision probability of about $n^2 / 2^{b+1}$. For $n = 10^9$ and $b = 64$ that is about 2.7%. For $n = 10^{12}$ and $b = 122$ it is about $10^{-13}$.
8. The search covers the user's cell and all 8 neighbors, then filters by exact distance. If the cell is at least as large as the radius, any point within the radius can be at most one cell away in each direction, so it must be in one of those 9 cells.
9. A quadtree adapts cell size to density, which helps when data is very uneven (dense cities, empty countryside) and the structure can live in memory. S2 works correctly on the whole sphere, including near the poles, and covers a region with a few cells of mixed sizes, each a 64-bit integer, so searches are a few range scans.
10. Each claim increases the fencing token. The second worker's claim got a larger token, and the downstream store has seen it, so writes carrying the first worker's older token are rejected. The first worker's lease renewal and completion also fail because they are conditioned on its token.
11. The server stored the idempotency key before calling the processor and passed the same key to the processor. After the timeout it marks the payment pending. The client retries with the same key; the server finds the record and calls the processor again with the same key, which returns the existing charge instead of creating a new one. The server then records the ledger entries once and returns success, and later retries replay that response.
12. Balances are derived from immutable entries, so every number can be explained and recomputed for any past date, and mistakes are fixed by visible reversing entries. Invariants: every transaction sums to zero, and the whole ledger sums to zero. A balance column can be silently corrupted by a bug or race with no trace.
:::

## Further reading

- [The System Design Primer](https://github.com/donnemartin/system-design-primer) by Donne Martin, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Its [web crawler solution](https://github.com/donnemartin/system-design-primer/blob/master/solutions/system_design/web_crawler/README.md) was used to check coverage; the designs, numbers and text here are original.
- [Introduction to Information Retrieval: The URL frontier](https://nlp.stanford.edu/IR-book/html/htmledition/the-url-frontier-1.html) by Manning, Raghavan and Schütze (Cambridge University Press, free online). Front queues, back queues and the politeness heap.
- [RFC 9309: Robots Exclusion Protocol](https://www.rfc-editor.org/rfc/rfc9309) by Koster, Illyes, Zeller and Sassman. The standard for `robots.txt`.
- [Announcing Snowflake](https://blog.x.com/en/engineering/announcing-snowflake), Twitter Engineering, 2010. The original announcement of the ID scheme.
- [RFC 9562: Universally Unique IDentifiers (UUIDs)](https://www.rfc-editor.org/rfc/rfc9562). Defines UUID versions 4 and 7, among others.
- [RFC 8216: HTTP Live Streaming](https://www.rfc-editor.org/rfc/rfc8216) by Pantos and May. Playlists, segments and variant streams for adaptive streaming.
- [S2 cell hierarchy](https://s2geometry.io/devguide/s2cell_hierarchy) from the S2 Geometry documentation, and the [H3 documentation](https://h3geo.org/docs/) from Uber. The two main hierarchical cell systems for the sphere.
- [Geohash](https://en.wikipedia.org/wiki/Geohash) on Wikipedia (CC BY-SA). The encoding with worked examples; the test values above come from it.
- [Distributed Periodic Scheduling with Cron](https://sre.google/sre-book/distributed-periodic-scheduling/) by Štěpán Davidovič, in Google's free *Site Reliability Engineering* book. Running cron reliably across many machines.
- [How to do distributed locking](https://martin.kleppmann.com/2016/02/08/how-to-do-distributed-locking.html) by Martin Kleppmann. Leases, pauses and fencing tokens.
- [Designing robust and predictable APIs with idempotency](https://stripe.com/blog/idempotency) by Brandur Leach at Stripe. Idempotency keys for payment APIs.
- [Accounting for Developers, Part I](https://www.moderntreasury.com/journal/accounting-for-developers-part-i) by Lucas Rocha at Modern Treasury. Debits, credits and account types explained for engineers.
