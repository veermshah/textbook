---
title: "Observability and operations"
description: "How to see inside running software: structured logs, metrics, traces, SLOs and error budgets, burn-rate alerts, dashboards, incident response and postmortems."
reviewed: "2026-12-13"
---

# Observability and operations

**Observability** is the ability to work out what a running system is doing, and why, from the data it emits. **Operations** is the practice built on that data: deciding how reliable a service needs to be, getting alerted when it is not, restoring it quickly and learning from each failure.

## Where this fits

[Debugging methodology](./debugging) assumed you could reproduce a failure on your own machine and poke at it. In production you usually cannot. The failing request happened an hour ago, on one of forty machines, for one customer, and it will not happen again on demand. The only evidence is whatever the system wrote down at the time, so the quality of that record decides whether the debugging loop takes minutes or days.

[System design fundamentals](../system-design/fundamentals#observability) introduces the three signals (metrics, logs, traces), the four golden signals and the words SLI, SLO and SLA in about a page. This chapter builds each of those from the ground up, with code you can run. [Deploying software](../system-design/deploying-software#deploy-strategies-and-rollbacks) covers how a change reaches production and how canaries and rollbacks work. Here we cover what happens after: how you notice that a change (or anything else) hurt users, and what a team does in the next thirty minutes. The failure modes being observed are the ones from [Distributed systems](../system-design/distributed-systems#partial-failure): partial failure, slow dependencies and timeouts.

## What observability is for

A program on your laptop is easy to question. You add a print statement, run it again and read the answer. A production service is hard to question, because adding the print statement means a code change, a review, a deploy and a wait for the problem to recur. The purpose of observability is to remove that cycle: **to let you answer a question you did not anticipate about a running system, without shipping new code to answer it.**

The word comes from control theory, where a system is observable if its internal state can be inferred from its outputs. For software the outputs are **telemetry**: the logs, metrics and traces the code emits as it runs.

It helps to separate two activities that share tools:

- **Monitoring** watches for failures you predicted. You decided in advance that disk usage, error rate and queue depth matter, you collect them, and you alert on thresholds. Monitoring handles **known unknowns**: you know the question ("is the disk full?") and only the answer varies.
- **Observability** handles **unknown unknowns**: questions nobody thought to ask until the incident. "Why are checkouts slow only for customers in one region, on the new mobile app version, whose carts contain a gift card?" No one built a dashboard for that. You can answer it only if the telemetry is rich enough to slice by region, app version and cart contents after the fact.

You need both. Monitoring tells you *that* something is wrong and wakes someone up. Observability lets that person find out *what*. A team with monitoring alone gets paged and then stares at graphs that all look slightly off. A team with rich telemetry and no alerts finds out about outages from customers.

The practical test of observability is the property in bold above. During an incident, count how often someone says "we would need to add logging and redeploy to know that". Each time is a gap.

## Structured logging

### Events as records

A log line is a record of one event. The traditional form is a sentence for humans:

```text
2026-03-02 14:07:31 INFO Charged card for order 8841 (customer 302) in 412 ms
```

This reads well and queries badly. To find every charge slower than 400 ms you must write a regular expression that depends on the exact wording, and it breaks when someone rewords the message. A **structured log** writes the same event as key-value pairs, usually one JSON object per line:

```json
{"ts": "2026-03-02T14:07:31Z", "level": "INFO", "service": "payments", "event": "card_charged", "order_id": 8841, "customer_tier": "pro", "duration_ms": 412, "request_id": "r-7f3a"}
```

Now a log store can index the fields, and the question becomes a filter: `event = "card_charged" AND duration_ms > 400`, grouped by `customer_tier`. The event name is a stable identifier, not prose. The values that explain the decision are fields, not words buried in a sentence.

A useful way to think about it: each record is a row in a table whose columns you get to invent as you go. The more relevant columns a row has, the more unanticipated questions it can answer. Some teams take this to its conclusion and emit one **wide event** per request per service, with dozens of fields (route, status, duration, user tier, feature flags, cache hit or miss, database time), in place of many small lines.

### Levels

A **level** says how much attention a record deserves:

| Level | Meaning | Typical handling |
|---|---|---|
| DEBUG | Detail useful only while investigating | Off in production, or sampled |
| INFO | A normal, notable event (request served, job finished) | Kept |
| WARNING | Something unexpected that the code handled (a retry, a fallback) | Kept, watched in aggregate |
| ERROR | An operation failed and someone may need to act | Kept, counted, may feed alerts |

The common mistake is logging handled, expected conditions at ERROR (a user typing a wrong password is not an error in your system). When ERROR is noisy, nobody reads it, and the real failure hides among a thousand false ones.

### Correlation IDs

A busy service interleaves the log lines of thousands of concurrent requests. A **correlation ID** (also called a request ID) is a unique value assigned when a request enters the system and attached to every record written on its behalf, in every service it touches. Filter by that one value and the story of a single request falls out of the noise in order. This is the "follow one request" technique from [Debugging methodology](./debugging#logs), and it only works if the ID was attached in advance.

Passing the ID as an argument to every function would be miserable. Languages provide **context propagation** for this: a value that follows the current request implicitly. In Python that is `contextvars`. A `ContextVar` holds a separate value per thread and per `asyncio` task, so two requests being handled concurrently each see their own ID even though they run the same code.

### A tiny structured logger

The logger below writes one JSON object per line, merges in whatever fields are bound to the current context, drops records below a minimum level and redacts a deny-list of field names.

```python
import asyncio
import contextlib
import contextvars
import io
import json
import time

_log_fields = contextvars.ContextVar("log_fields", default={})
LOG_LEVELS = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40}
NEVER_LOG = {"password", "authorization", "token", "card_number"}


@contextlib.contextmanager
def log_context(**fields):
    """Attach fields to every record logged inside this block, in this task only."""
    token = _log_fields.set({**_log_fields.get(), **fields})
    try:
        yield
    finally:
        _log_fields.reset(token)


class JsonLogger:
    def __init__(self, stream, service, min_level="INFO", clock=time.time):
        self.stream = stream
        self.service = service
        self.min_level = LOG_LEVELS[min_level]
        self.clock = clock

    def log(self, level, event, **fields):
        if LOG_LEVELS[level] < self.min_level:
            return
        record = {"ts": self.clock(), "level": level, "service": self.service, "event": event}
        record.update(_log_fields.get())      # context first,
        record.update(fields)                 # explicit fields win
        for key in record:
            if key.lower() in NEVER_LOG:
                record[key] = "[REDACTED]"
        self.stream.write(json.dumps(record, sort_keys=True) + "\n")


def read_json_lines(stream):
    return [json.loads(line) for line in stream.getvalue().splitlines()]


def test_logger_merges_context_filters_levels_and_redacts():
    stream = io.StringIO()
    log = JsonLogger(stream, "payments", clock=lambda: 1700000000.0)
    log.log("DEBUG", "cache_probe")                         # below INFO: dropped
    with log_context(request_id="r-1"):
        log.log("INFO", "request_started", route="/charge")
        with log_context(order_id=8841):                    # nested contexts add fields
            log.log("ERROR", "charge_failed", token="tok_live_abc", duration_ms=412)
        log.log("INFO", "request_finished")                 # order_id is gone again
    log.log("INFO", "idle")                                 # and so is request_id
    records = read_json_lines(stream)
    assert [r["event"] for r in records] == [
        "request_started", "charge_failed", "request_finished", "idle"]
    assert records[1] == {
        "ts": 1700000000.0, "level": "ERROR", "service": "payments", "event": "charge_failed",
        "request_id": "r-1", "order_id": 8841, "token": "[REDACTED]", "duration_ms": 412}
    assert "order_id" not in records[2] and records[2]["request_id"] == "r-1"
    assert "request_id" not in records[3]


def test_context_does_not_leak_between_concurrent_requests():
    stream = io.StringIO()
    log = JsonLogger(stream, "api", clock=lambda: 0.0)

    async def handle(request_id):
        with log_context(request_id=request_id):
            log.log("INFO", "step", n=1)
            await asyncio.sleep(0)                          # let the other request run
            log.log("INFO", "step", n=2)

    async def serve():
        await asyncio.gather(handle("r-A"), handle("r-B"))

    asyncio.run(serve())
    records = read_json_lines(stream)
    assert [(r["request_id"], r["n"]) for r in records] == [
        ("r-A", 1), ("r-B", 1), ("r-A", 2), ("r-B", 2)]    # interleaved, never mixed up
```

The second test is the important one. The two handlers interleave at the `await`, and a plain global variable would have stamped `r-B` on the second line of request A. Each `asyncio` task runs in its own copy of the context, so the fields stay with the request they belong to. Real logging libraries (Python's `logging` with a filter, `structlog`, and the OpenTelemetry logging bridge) work the same way underneath.

### What never to log

Logs are copied to more places, read by more people and kept longer than almost any other data a company holds. Treat anything written to a log as published internally. Never log:

- **Secrets**: passwords, API keys, session tokens, the `Authorization` header, private keys ([Security fundamentals](./security-fundamentals#secrets-handling)). A token in a log is a token every engineer with log access can replay.
- **Personal data** you do not need: names, emails, addresses, payment card numbers, health details, message contents. Privacy laws give people rights over their data, and honoring a deletion request across years of log archives is very hard. Log an internal ID and look the person up when you must.
- **Whole request or response bodies** by default. They contain both of the above sooner or later.

A deny-list like `NEVER_LOG` is a seat belt, not a design. It catches a field named `password` and misses the same value inside a URL query string or an exception message. The durable fix is to log named fields you chose deliberately, never whole objects.

### Volume, sampling and cost

Logging is not free. A service handling 2,000 requests per second that writes five 400-byte lines per request produces 4 MB per second, about 346 GB per day, before replication and indexing. Log bills are routinely among the largest lines in an infrastructure budget, so volume must be designed:

- **Log less, but wider.** One record per request with thirty fields answers more questions than thirty records with one field each, and costs less.
- **Sample the boring.** Keep every error and every slow request; keep 1 in 100 of the fast successes, and record the sample rate on the record so counts can be scaled back up.
- **Tier retention.** A few days searchable and hot, longer in cheap cold storage.
- **Count with metrics, not logs.** If the only question is "how many", a counter costs a few bytes regardless of traffic.

That last point leads to the second signal.

## Metrics

A **metric** is a number measured repeatedly over time, stored as a **time series**: a name, a set of labels and a sequence of (timestamp, value) points. Where a log keeps every event, a metric keeps only an aggregate, which is what makes it cheap: the cost of a counter does not grow with traffic. Metrics are the right tool for "is something wrong, and how bad?" and the foundation for alerts and dashboards.

### Counters, gauges and histograms

Three instrument types cover almost everything:

- A **counter** only goes up: requests served, errors returned, bytes sent. You never look at its raw value. You look at its **rate**, the increase per second over a window. Because the value is cumulative, a missed sample loses resolution but not events, and a restart (the counter dropping to zero) is detectable and can be corrected for.
- A **gauge** is a value that goes up and down: queue depth, memory in use, connections open, temperature. It is a snapshot, so whatever happened between two samples is invisible.
- A **histogram** records a distribution by counting observations into buckets: how many requests took at most 10 ms, at most 25 ms, at most 50 ms and so on. It is a small array of counters, and it is how latency should be measured.

### Why averages hide the tail

Suppose 100 requests arrive. Ninety-nine take 10 ms and one takes 2,000 ms. The mean is $(99 \times 10 + 2000) / 100 = 29.9$ ms, which describes no request at all: it is three times slower than the typical one and 67 times faster than the bad one. Latency distributions are skewed like this in practice, with a long right tail caused by garbage collection pauses, lock contention, cache misses, retries and queueing (see [queueing near capacity](../inference-serving/latency-and-throughput#queueing-why-latency-explodes-near-capacity)).

A **percentile** describes the distribution honestly. The $p$th percentile is the value that $p$ percent of observations fall at or below. The median, p50, is the typical experience. p99 is the experience of the unluckiest 1 in 100. In the example, p50 is 10 ms and p99 is 10 ms too (the 99th of 100 sorted values), while p100, the maximum, is 2,000 ms.

The tail matters more than its size suggests, for two reasons. First, the heaviest users make the most requests, so they are the most likely to hit it. Second, tails compound under fan-out. If rendering one page needs 100 backend calls and each has a 1% chance of being slow, the chance that at least one is slow is

$$
1 - 0.99^{100} \approx 0.634,
$$

so the backend's p99 is what nearly two thirds of page loads experience.

### You cannot average percentiles

Each server can compute its own p99. It is tempting to average them across the fleet. This is wrong, and not by a little. A percentile is a rank in a sorted list, and you cannot recover the rank in a merged list from the ranks in the parts.

A two-server example: server A handles 9,000 requests that are all fast, with a p99 of about 80 ms. Server B handles 1,000 requests that are all slow, with a p99 of about 1,800 ms. The average of the two p99s is around 940 ms. The true fleet p99 is the 9,900th of the 10,000 sorted values. The fastest 9,000 are all A's, so it is the 900th value of B, which is B's 90th percentile, around 1,300 ms. The average is off by hundreds of milliseconds, and weighting by traffic makes it worse.

Histograms do not have this problem. A histogram is a list of counts, and counts add. Merging the histograms of two servers gives exactly the histogram you would have recorded if one server had seen all the requests. So the rule is: **ship buckets, merge buckets, and compute the percentile last.**

```python
import bisect
import math

import numpy as np


class Histogram:
    """Fixed-bucket histogram. Bucket i counts values in (bounds[i-1], bounds[i]]."""

    def __init__(self, bounds):
        self.bounds = list(bounds)
        self.counts = [0] * (len(self.bounds) + 1)          # last bucket is overflow
        self.total = 0

    def observe(self, value):
        self.counts[bisect.bisect_left(self.bounds, value)] += 1
        self.total += 1

    def merge(self, other):
        assert self.bounds == other.bounds, "only histograms with the same buckets can merge"
        merged = Histogram(self.bounds)
        merged.counts = [a + b for a, b in zip(self.counts, other.counts)]
        merged.total = self.total + other.total
        return merged

    def quantile_bucket(self, q):
        """(lower, upper] bounds of the bucket that holds the q-quantile."""
        rank = math.ceil(round(q * self.total, 9))
        seen = 0
        for i, count in enumerate(self.counts):
            seen += count
            if seen >= rank:
                lower = self.bounds[i - 1] if i > 0 else 0.0
                upper = self.bounds[i] if i < len(self.bounds) else math.inf
                return lower, upper


def nearest_rank(values, q):
    """Exact q-quantile by sorting: the value at rank ceil(q * n)."""
    ordered = sorted(values)
    return ordered[math.ceil(round(q * len(ordered), 9)) - 1]


def histogram_of(values, bounds):
    h = Histogram(bounds)
    for v in values:
        h.observe(v)
    return h


rng = np.random.default_rng(7)
fast_server = rng.lognormal(mean=math.log(40), sigma=0.3, size=9000).tolist()    # ms
slow_server = rng.lognormal(mean=math.log(900), sigma=0.3, size=1000).tolist()   # ms
fleet = fast_server + slow_server
BUCKETS_MS = [5 * 2 ** k for k in range(13)]                # 5, 10, 20, ..., 20480

true_p99 = nearest_rank(fleet, 0.99)
average_of_p99s = (nearest_rank(fast_server, 0.99) + nearest_rank(slow_server, 0.99)) / 2
weighted_average = 0.9 * nearest_rank(fast_server, 0.99) + 0.1 * nearest_rank(slow_server, 0.99)

# Averaging percentiles gives the wrong answer, weighted or not.
assert 1200 < true_p99 < 1450
assert abs(average_of_p99s - true_p99) > 250
assert abs(weighted_average - true_p99) > 900

# Merging histograms is exact: same counts as one histogram over all the data.
merged = histogram_of(fast_server, BUCKETS_MS).merge(histogram_of(slow_server, BUCKETS_MS))
assert merged.counts == histogram_of(fleet, BUCKETS_MS).counts

# So the merged histogram locates the true p99 to within one bucket.
low, high = merged.quantile_bucket(0.99)
assert (low, high) == (640, 1280) or (low, high) == (1280, 2560)
assert low < true_p99 <= high

# The mean hides the tail; fan-out exposes it.
assert abs((99 * 10 + 2000) / 100 - 29.9) < 1e-9
assert abs((1 - 0.99 ** 100) - 0.634) < 0.001
```

`observe` is $O(\log b)$ for $b$ buckets, `merge` is $O(b)$, and the space is $O(b)$ no matter how many values are recorded. The price of that compression is resolution: the histogram knows the p99 is inside one bucket, not where. With bounds that double, the answer can be off by up to a factor of two, so put bucket boundaries where you need precision, in particular exactly at your latency target (if the objective is "under 300 ms", make 300 a boundary and the count of good requests is exact). The same merge rule applies across time: to get the p99 for an hour, add the sixty one-minute histograms. Never average sixty one-minute p99s.

One more honesty rule from [Latency, throughput and scaling](../inference-serving/latency-and-throughput#measuring-honestly): measure as close to the user as you can. A latency timer inside the request handler does not see time spent queued in front of it, and it never sees requests that were dropped before reaching it.

### Labels and the cardinality explosion

**Labels** (also called tags or dimensions) split one metric into many series: `http_requests_total{method="GET", route="/cart", status="200"}`. They are what makes a metric sliceable. They are also how metric systems fall over.

Each distinct combination of label values is its own time series, stored and indexed separately. The number of series is the product of the number of values of each label, the metric's **cardinality**. Five methods, 40 routes and 8 status codes is at most $5 \times 40 \times 8 = 1{,}600$ series for a counter. Make it a latency histogram with 12 buckets and it is 19,200. That is fine. Now add a `user_id` label with a million values and the same metric has 19 billion possible series. The metrics database runs out of memory, and it does so at the moment traffic is most diverse, which is usually the worst time.

The rule: label values must come from a **small, bounded set**. Method, status class, route template (`/orders/:id`, never the raw path `/orders/8841`), region and version are good labels. User ID, request ID, email, full URL and error message text are not. That information belongs in logs and traces, which are built for high-cardinality fields. This split is the real division of labor between the signals: metrics are cheap per event and bad at high cardinality, logs and traces cost more per event and handle it well.

### What to measure: RED, USE and the golden signals

Three checklists save you from inventing metrics at random.

**RED**, popularized by Tom Wilkie, is for anything that serves requests. For every service measure:

- **Rate**: requests per second.
- **Errors**: failed requests per second.
- **Duration**: the latency distribution, as a histogram.

**USE**, from Brendan Gregg, is for resources (CPUs, memory, disks, network interfaces, and also software resources such as thread pools and connection pools). For every resource check:

- **Utilization**: the share of time the resource was busy.
- **Saturation**: how much work is waiting that it cannot get to yet, usually a queue length.
- **Errors**: the count of error events.

The **four golden signals** from Google's SRE book are **latency, traffic, errors and saturation**. They are RED plus saturation: the request view of a service with one resource signal added, because saturation is the leading indicator. Latency degrades well before a resource reaches 100% utilization.

The two views answer different questions. RED describes what users feel and is what you alert on. USE describes why, and is what you consult once you know something is wrong. Two refinements are worth carrying: track the latency of failed requests separately from successful ones (a fast error would otherwise flatter your percentiles and a slow one would muddy them), and remember that a response with status 200 and the wrong content is still an error, just one your status-code counter cannot see.

### Pull versus push

Metrics reach the database in one of two ways.

- **Pull**: each service exposes its current values on an HTTP endpoint, and the metrics system fetches (scrapes) them on a schedule. This is the Prometheus model. The collector controls the rate, so a misbehaving service cannot flood it. A failed scrape is itself a signal that the target is down. The cost is that the collector must be able to discover and reach every target, which is awkward across firewalls and for jobs that finish before the next scrape.
- **Push**: each service sends its measurements to a collector. This is the StatsD and OpenTelemetry Protocol model. It works for short-lived jobs, serverless functions and anything behind a firewall. The cost is that silence is ambiguous (is the service dead, or idle?) and that a fleet of clients can overload the collector.

Most real systems mix them: applications push to a local agent, and the central system pulls from the agents or receives batches from them.

## Distributed tracing

Metrics say the p99 of `/checkout` doubled. Logs say what each service did. Neither says **where the time went** for one request that crossed six services. A trace does.

### Traces and spans

A **span** is a record of one timed operation: a name, a start time, an end time, a set of attributes and a status. An HTTP handler is a span. The database query it makes is another. A **trace** is all the spans produced on behalf of one request, linked into a tree. Three IDs do the linking:

- a **trace ID**, shared by every span in the trace,
- a **span ID**, unique to each span,
- a **parent span ID**, pointing at the span that caused this one. The **root span** has no parent.

That is the whole data model. Each service writes its own spans independently and ships them to a tracing backend, which groups them by trace ID and rebuilds the tree from the parent pointers. The usual picture is a **waterfall**: one bar per span on a shared time axis, children indented under parents.

<figure>
<svg viewBox="0 0 360 214" width="360" role="img" aria-label="Trace waterfall for one checkout request of 240 milliseconds. The gateway span covers the whole request. Under it, auth runs from 5 to 25, cart from 30 to 90 with a redis child from 35 to 45, pricing from 30 to 70 in parallel with cart, and payment from 95 to 230 with a bank API child from 100 to 220.">
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="4" y="14">span</text><text x="112" y="14">time</text>
    <text x="4" y="40">gateway</text><text x="14" y="64">auth</text><text x="14" y="88">cart</text>
    <text x="24" y="112">redis GET</text><text x="14" y="136">pricing</text><text x="14" y="160">payment</text>
    <text x="24" y="184">bank API</text>
    <text x="112" y="208">0</text><text x="232" y="208" text-anchor="middle">120 ms</text><text x="352" y="208" text-anchor="end">240 ms</text>
  </g>
  <g fill="currentColor" stroke="none">
    <rect x="112" y="30" width="240" height="12" opacity="0.85"/>
    <rect x="117" y="54" width="20" height="12" opacity="0.85"/>
    <rect x="142" y="78" width="60" height="12" opacity="0.85"/>
    <rect x="147" y="102" width="10" height="12" opacity="0.85"/>
    <rect x="142" y="126" width="40" height="12" opacity="0.3"/>
    <rect x="207" y="150" width="135" height="12" opacity="0.85"/>
    <rect x="212" y="174" width="120" height="12" opacity="0.85"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1" opacity="0.5">
    <path d="M112 194 L352 194"/><path d="M112 190 L112 198"/><path d="M232 190 L232 198"/><path d="M352 190 L352 198"/>
  </g>
</svg>
<figcaption>A trace waterfall for one 240 ms checkout. Indentation shows parent and child. The pale bar (pricing) ran in parallel with cart and finished first, so it is not on the critical path. Half the request is one call to the bank.</figcaption>
</figure>

Reading a waterfall is a skill worth practicing. Wide bars are where time went. Gaps inside a parent with no child bar are the parent's own work, or something that is not instrumented. A staircase of many short identical spans is a loop making one call per item (the N+1 query pattern). Bars that could overlap but run end to end are a missed chance for parallelism.

### Context propagation and the traceparent header

Within one process, the current span lives in a context variable, exactly like the logger's request ID. The hard part is crossing a process boundary. When service A calls service B, B must learn the trace ID and the ID of A's calling span, or B's spans start a new, disconnected trace.

The solution is to send the context along with the request, in metadata: an HTTP header, [gRPC](../concurrency-networking/rpc-and-grpc) metadata or a message attribute on a queue. For years each tracing vendor used its own header, so a trace broke wherever two systems met. The **W3C Trace Context** standard fixed that with one header, `traceparent`, made of four dash-separated fields in lowercase hex:

```text
traceparent: 00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01
             |  |                                |                |
             |  trace-id (32 hex, 16 bytes)      |                trace-flags (01 = sampled)
             version (00)                        parent-id (16 hex, 8 bytes): the caller's span
```

The receiver keeps the trace ID, uses the parent ID as the parent of the span it creates, and when it calls onward sends a new `traceparent` with the same trace ID and its own span ID. An ID that is all zeros is invalid, and a receiver that cannot parse the header starts a fresh trace. A companion header, `tracestate`, carries vendor-specific extras.

Propagation is fragile in one specific way: it takes only one hop that drops the header (a proxy, a hand-rolled HTTP client, a message queue consumer that ignores message attributes) to cut the trace in two. Broken traces are nearly always a propagation gap.

### A minimal tracer

The tracer below keeps the current span in a `ContextVar`, creates child spans under it, and can continue a trace that arrived in a `traceparent` header. Two simulated services share nothing but the header string.

```python
import dataclasses
import itertools
import re

_current_span = contextvars.ContextVar("current_span", default=None)
TRACEPARENT_RE = re.compile(r"^([0-9a-f]{2})-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$")


@dataclasses.dataclass
class Span:
    trace_id: str
    span_id: str
    parent_id: str | None
    name: str
    start: float
    end: float | None = None


def format_traceparent(span, sampled=True):
    return f"00-{span.trace_id}-{span.span_id}-{'01' if sampled else '00'}"


def parse_traceparent(header):
    """Return (trace_id, parent_span_id, sampled), or None if the header is invalid."""
    match = TRACEPARENT_RE.match(header.strip())
    if not match:
        return None
    version, trace_id, parent_id, flags = match.groups()
    if version == "ff" or set(trace_id) == {"0"} or set(parent_id) == {"0"}:
        return None
    return trace_id, parent_id, bool(int(flags, 16) & 1)


class Tracer:
    def __init__(self, clock, id_seed):
        self.clock = clock
        self.finished = []                                  # a real tracer exports these
        self._ids = itertools.count(id_seed)

    @contextlib.contextmanager
    def span(self, name, traceparent=None):
        parent = _current_span.get()
        remote = parse_traceparent(traceparent) if traceparent else None
        if parent is not None:                              # child of a span in this process
            trace_id, parent_id = parent.trace_id, parent.span_id
        elif remote is not None:                            # continue the caller's trace
            trace_id, parent_id = remote[0], remote[1]
        else:                                               # nobody upstream: new trace
            trace_id, parent_id = f"{next(self._ids):032x}", None
        span = Span(trace_id, f"{next(self._ids):016x}", parent_id, name, self.clock())
        token = _current_span.set(span)
        try:
            yield span
        finally:
            span.end = self.clock()
            _current_span.reset(token)
            self.finished.append(span)


def test_trace_context_crosses_a_service_boundary():
    ticks = itertools.count()
    clock = lambda: float(next(ticks))
    frontend, backend = Tracer(clock, id_seed=0xA000), Tracer(clock, id_seed=0xB000)

    def backend_handle(headers):                            # a different service
        with backend.span("backend: GET /price", traceparent=headers.get("traceparent")):
            with backend.span("backend: db query"):
                pass

    with frontend.span("frontend: GET /cart") as root:
        with frontend.span("frontend: call pricing") as client_span:
            backend_handle({"traceparent": format_traceparent(client_span)})

    spans = frontend.finished + backend.finished
    by_name = {s.name: s for s in spans}
    assert len({s.trace_id for s in spans}) == 1            # one trace across both services
    assert by_name["backend: GET /price"].parent_id == client_span.span_id
    assert by_name["backend: db query"].parent_id == by_name["backend: GET /price"].span_id
    assert root.parent_id is None and _current_span.get() is None

    backend_handle({})                                      # header dropped: the trace breaks
    assert backend.finished[-1].trace_id != root.trace_id


W3C_EXAMPLE = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
assert parse_traceparent(W3C_EXAMPLE) == ("4bf92f3577b34da6a3ce929d0e0e4736", "00f067aa0ba902b7", True)
assert parse_traceparent(W3C_EXAMPLE[:-1] + "0")[2] is False              # not sampled
assert parse_traceparent("00-" + "0" * 32 + "-00f067aa0ba902b7-01") is None  # all-zero trace ID
assert parse_traceparent("garbage") is None
```

### Finding the critical path

The total time in a trace's spans can far exceed the request's duration, because some spans run in parallel. Speeding up a span that overlaps a slower sibling does nothing for the user. The **critical path** is the chain of spans that actually determined the end time: the set of intervals where, had that work been faster, the request would have finished sooner.

To find it, walk backwards from the end of the root span. The child that finished last before the current point is the one the parent was waiting for. Recurse into it, then jump to its start and repeat with the children that finished before that. Any time not covered by a blocking child is the parent's own.

```python
import collections


def critical_path(spans):
    """Milliseconds each span contributes to the trace's critical path, keyed by span name."""
    children = collections.defaultdict(list)
    root = None
    for s in spans:
        if s.parent_id is None:
            root = s
        else:
            children[s.parent_id].append(s)
    contribution = collections.defaultdict(float)

    def walk(span):
        cursor = span.end
        for child in sorted(children[span.span_id], key=lambda c: c.end, reverse=True):
            if child.end > cursor:
                continue                                    # overlapped by a later sibling
            contribution[span.name] += cursor - child.end   # parent's own time after the child
            walk(child)
            cursor = child.start
        contribution[span.name] += cursor - span.start      # parent's own time before any child
    walk(root)
    return dict(contribution)


def make_span(span_id, parent_id, name, start, end):
    return Span("0af7651916cd43dd8448eb211c80319c", span_id, parent_id, name, start, end)


CHECKOUT_TRACE = [                                          # the waterfall in the figure
    make_span("a", None, "gateway", 0, 240),
    make_span("b", "a", "auth", 5, 25),
    make_span("c", "a", "cart", 30, 90),
    make_span("d", "c", "redis GET", 35, 45),
    make_span("e", "a", "pricing", 30, 70),                 # parallel with cart
    make_span("f", "a", "payment", 95, 230),
    make_span("g", "f", "bank API", 100, 220),
]
checkout_path = critical_path(CHECKOUT_TRACE)
assert checkout_path == {"gateway": 25, "auth": 20, "cart": 50, "redis GET": 10,
                         "payment": 15, "bank API": 120}
assert "pricing" not in checkout_path                       # finished before cart did
assert sum(checkout_path.values()) == 240                   # the path accounts for every ms
assert sum(s.end - s.start for s in CHECKOUT_TRACE) == 625  # naive total double-counts


def test_critical_path_equals_self_time_when_nothing_overlaps():
    sequential = [make_span("a", None, "root", 0, 100), make_span("b", "a", "x", 10, 40),
                  make_span("c", "a", "y", 40, 90), make_span("d", "c", "z", 50, 60)]
    assert critical_path(sequential) == {"root": 20, "x": 30, "y": 40, "z": 10}
```

Sorting the children dominates, so the cost is $O(n \log n)$ time and $O(n)$ space for $n$ spans. The answer for the checkout is unambiguous: 120 of 240 ms is the bank call, and making `pricing` infinitely fast would change nothing. Run over thousands of traces, the same computation tells you which service owns the latency of an endpoint.

One caveat. Span timestamps come from different machines' clocks, which disagree ([physical clocks and skew](../system-design/distributed-systems#physical-clocks-and-skew)). A child can appear to start before its parent. Durations measured on one machine are reliable, and comparisons across machines are approximate.

### Sampling: head versus tail

Tracing every request of a busy system produces more data than anyone will read, so traces are **sampled**. When the keep-or-drop decision is made changes what you get.

**Head sampling** decides at the start of the trace, before anything is known about how it will turn out. The decision rides along in the sampled flag of `traceparent`, so every service agrees and no trace is half recorded. It is cheap (unsampled requests cost almost nothing) and simple. Its weakness is that it is blind: at 1%, it keeps 1% of the errors and 1% of the slow requests, and the one trace you want was probably dropped.

**Tail sampling** decides after the trace is complete: keep every trace with an error, every trace slower than some threshold, and a small random share of the rest. You keep exactly the interesting ones. The cost is that every span must be produced, shipped and held in memory until the trace finishes, and all the spans of a trace must reach the same decision point, which constrains how collectors are deployed.

```python
import random


def head_sample(trace_id, rate):
    """Deterministic: any service computes the same answer from the trace ID alone."""
    return int(trace_id[-8:], 16) / 2 ** 32 < rate


def tail_sample(spans, slow_ms, baseline_rate, errored=False):
    root = next(s for s in spans if s.parent_id is None)
    if errored or root.end - root.start > slow_ms:
        return True                                         # always keep the interesting ones
    return head_sample(root.trace_id, baseline_rate)


sampling_rng = random.Random(3)
trace_ids = [f"{sampling_rng.getrandbits(128):032x}" for _ in range(20000)]
kept = sum(head_sample(t, 0.05) for t in trace_ids)
assert 900 < kept < 1100                                    # about 5% of 20,000
assert tail_sample(CHECKOUT_TRACE, slow_ms=200, baseline_rate=0.0)       # 240 ms: kept
assert not tail_sample(CHECKOUT_TRACE, slow_ms=500, baseline_rate=0.0)   # fast and healthy
assert tail_sample(CHECKOUT_TRACE, slow_ms=500, baseline_rate=0.0, errored=True)
```

A common compromise is modest head sampling in the application plus tail sampling in a collector, with a rule that errors are always kept.

### OpenTelemetry's model

Instrumentation used to be vendor-specific: switching observability providers meant rewriting every log, metric and trace call. **OpenTelemetry** (OTel) is the open standard that separates producing telemetry from storing it. Its pieces are worth knowing by name, because the separation between them is the design:

- **Signals.** The categories of telemetry it standardizes: traces, metrics and logs, plus **baggage** (key-value pairs that propagate with the request context so that downstream services can read them). A profiles signal is being added.
- **API.** The interfaces that code calls to create spans, record measurements and emit log records. Libraries and frameworks depend only on the API. With no SDK installed, the calls do nothing, so a library can be instrumented without forcing a cost on its users.
- **SDK.** The implementation of the API that an application installs and configures: sampling, batching, attaching resource attributes (service name, version, host) and exporting.
- **Instrumentation libraries.** Ready-made instrumentation for common frameworks and clients, so incoming and outgoing HTTP requests, database calls and the like produce spans without hand-written code.
- **OTLP**, the OpenTelemetry Protocol. The wire format for sending all the signals, over gRPC or HTTP.
- **Collector.** A standalone, vendor-neutral process that receives telemetry (OTLP and other formats), processes it (batching, filtering, redacting attributes, tail sampling) and exports it to one or more backends.
- **Semantic conventions.** Agreed attribute names, such as `http.request.method`, so that telemetry from different libraries and languages can be queried the same way.

<figure>
<svg viewBox="0 0 360 76" width="360" role="img" aria-label="OpenTelemetry pipeline: application code calls the API, the SDK batches and exports over OTLP to a Collector, and the Collector exports to a backend.">
  <defs>
    <marker id="obs-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker>
  </defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="2" y="22" width="72" height="46" rx="6"/><rect x="96" y="22" width="72" height="46" rx="6"/>
    <rect x="190" y="22" width="72" height="46" rx="6"/><rect x="284" y="22" width="72" height="46" rx="6"/>
    <path d="M74 45 L95 45" marker-end="url(#obs-arrow)"/><path d="M168 45 L189 45" marker-end="url(#obs-arrow)"/>
    <path d="M262 45 L283 45" marker-end="url(#obs-arrow)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="38" y="42">Your code</text><text x="38" y="58">calls API</text>
    <text x="132" y="42">SDK</text><text x="132" y="58">batches</text>
    <text x="226" y="42">Collector</text><text x="226" y="58">processes</text>
    <text x="320" y="42">Backend</text><text x="320" y="58">stores</text>
    <text x="179" y="14">OTLP</text><text x="273" y="14">OTLP</text>
  </g>
</svg>
<figcaption>The OpenTelemetry pipeline. Code depends only on the API, so the SDK configuration, the Collector and the backend can each change without touching instrumentation.</figcaption>
</figure>

The payoff of the three signals sharing one context is **correlation**. A log record written inside a span carries the trace ID and span ID. A latency histogram bucket can carry an example trace ID (an exemplar). So the investigation path is: an alert on a metric, a click through to an example slow trace, then the logs of exactly the span that was slow.

## SLIs, SLOs and error budgets

Telemetry tells you what is happening. It does not tell you whether that is acceptable. "Error rate is 0.3%" is a fact. Whether to wake someone at 3 a.m. over it is a decision, and without an agreed target the decision gets made fresh, and differently, every time.

### Choosing an SLI

A **service level indicator** (SLI) is a number that measures how well the service is doing from the user's point of view. The most useful form is a ratio of events:

$$
\text{SLI} = \frac{\text{good events}}{\text{valid events}}
$$

This shape always runs from 0 to 100%, means the same thing for every service, and plugs straight into the alerting arithmetic below. Choosing an SLI is choosing what "good" and "valid" mean:

- **Availability**: valid is every request except those the client got wrong (such as 4xx responses), and good is every valid request that did not fail on the server side.
- **Latency**: good is a request answered within a threshold, such as 300 ms. Note that this is a ratio, not a percentile. "99% of requests under 300 ms" and "p99 under 300 ms" say the same thing, and the ratio form can be added up across servers and time windows.
- **Correctness or freshness**, for pipelines: the share of records processed correctly, or the share of reads served data less than ten minutes old.

Three guidelines. Measure where the user is: at the load balancer or the client, not inside the server, which cannot count the requests that never reached it. Pick the few indicators that track user happiness (if the SLI is green while users are complaining, it is the wrong SLI). And keep CPU, memory and queue depth out of it: those are causes, and users do not experience CPU.

### The SLO and the arithmetic of nines

A **service level objective** (SLO) is a target for an SLI over a window: "99.9% of valid requests succeed, measured over a rolling 30 days." The target is never 100%. Perfect reliability is not achievable, each additional nine costs roughly ten times more than the last, and users on a phone network that drops 1% of requests cannot tell 99.99% from 99.999%.

The **error budget** is what the SLO leaves over: $1 - \text{SLO}$. For 99.9% it is 0.1% of events. Worked through for a 30-day window:

- 30 days is $30 \times 24 \times 60 = 43{,}200$ minutes.
- If the service were entirely down, the budget would last $0.001 \times 43{,}200 = 43.2$ minutes.
- In requests: at 10 million valid requests per month, the budget is $0.001 \times 10{,}000{,}000 = 10{,}000$ failed requests.

Every extra nine divides the budget by ten:

| SLO | Budget | Full downtime allowed per 30 days |
|---|---|---|
| 99% | 1% | 7.2 hours |
| 99.9% | 0.1% | 43.2 minutes |
| 99.99% | 0.01% | 4.32 minutes |
| 99.999% | 0.001% | 25.9 seconds |

The table explains what each level demands. At 99.9%, a human can be paged, wake up, open a laptop and roll back within the budget, once. At 99.99% the entire month's allowance is 4.32 minutes, less than it takes a person to respond, so recovery must be automatic. A service is also bounded by what it depends on: three hard dependencies at 99.9% each give at best $0.999^3 \approx 99.7\%$ unless there is redundancy or graceful degradation.

```python
def downtime_budget_minutes(slo, days=30):
    return (1 - slo) * days * 24 * 60


assert abs(downtime_budget_minutes(0.999) - 43.2) < 1e-9
assert abs(downtime_budget_minutes(0.99) / 60 - 7.2) < 1e-9
assert abs(downtime_budget_minutes(0.9999) - 4.32) < 1e-9
assert abs(downtime_budget_minutes(0.99999) * 60 - 25.92) < 1e-6
assert round((1 - 0.999) * 10_000_000) == 10_000            # failed requests allowed
assert abs(0.999 ** 3 - 0.997) < 1e-4                       # three serial dependencies
```

An **SLA** is different in kind: a contract with customers, with penalties. The SLO is the internal target and is set tighter than the SLA so that you find out before the lawyers do.

### Error budgets as a decision tool

The budget turns an argument into a number. Product teams want to ship; operations wants stability; without a shared measure this is a standing disagreement. With an SLO, both sides agree on the target in advance, and the budget is the amount of unreliability the service is allowed to spend. Spending it is fine. Risky launches, migrations, experiments and plain bad luck all draw on it.

<figure>
<svg viewBox="0 0 360 214" width="360" role="img" aria-label="Error budget burn-down over a 30-day window. A dashed straight line falls from 100 percent to 0 percent, showing an even burn. The actual line falls slowly to 94 percent by day 9, drops sharply to 59 percent during an incident, then declines slowly to 50 percent at day 30.">
  <g fill="none" stroke="currentColor" stroke-width="1" opacity="0.6">
    <path d="M50 20 L50 170 L340 170"/><path d="M46 20 L50 20"/><path d="M46 95 L50 95"/>
    <path d="M195 170 L195 174"/><path d="M340 170 L340 174"/>
  </g>
  <path d="M50 20 L340 170" fill="none" stroke="currentColor" stroke-width="1.5" stroke-dasharray="5 4" opacity="0.6"/>
  <path d="M50 20 L137 29 L139 81.5 L340 95" fill="none" stroke="currentColor" stroke-width="2.5"/>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="44" y="24" text-anchor="end">100%</text><text x="44" y="99" text-anchor="end">50%</text><text x="44" y="174" text-anchor="end">0%</text>
    <text x="50" y="188" text-anchor="middle">0</text><text x="195" y="188" text-anchor="middle">15</text><text x="340" y="188" text-anchor="end">30</text>
    <text x="195" y="208" text-anchor="middle">days into the 30-day window</text>
    <text x="146" y="58">incident: 35% of budget</text>
    <text x="335" y="84" text-anchor="end">actual</text>
    <text x="96" y="152">even burn (rate 1)</text>
  </g>
</svg>
<figcaption>An error-budget burn-down. The vertical axis is budget remaining. The dashed line spends the budget evenly, ending the window at exactly zero. The slope of the solid line at any moment is the burn rate, and the cliff on day 9 is one incident.</figcaption>
</figure>

An **error budget policy** is the agreement, written while everyone is calm, about what happens as the budget runs down. A typical one:

- Budget remaining: ship at will.
- Budget exhausted for the window: feature releases stop, except urgent fixes and security patches, and the team works on reliability until the service is back within its SLO.
- A single incident that consumed a large share of the budget (say a fifth) gets a postmortem, whatever its cause.
- Disagreements about applying the policy escalate to a named person.

The policy also runs in the other direction. A service that never touches its budget is being run too conservatively: it could release faster, or its SLO is looser than what it delivers and users are coming to depend on the higher level.

## Alerting

An alert interrupts a human. That is expensive: it breaks concentration by day and sleep by night, and each false one teaches the recipient to trust the next a little less. The whole design problem is to interrupt people for exactly the events that need a person, and for nothing else.

### Alert on symptoms

A **cause-based** alert fires on an internal condition: CPU above 90%, a replica down, a disk at 80%, a queue growing. A **symptom-based** alert fires on what users experience: requests failing or slow.

Cause-based paging fails in both directions. It produces false alarms, because many causes have no user impact (losing one replica of ten is what the other nine are for, and a batch job is supposed to use all the CPU). And it misses real outages, because you can only write alerts for the causes you thought of, while a bad config push, an expired certificate or a dependency returning garbage can take the service down with every resource graph looking calm.

Symptoms are few and stable, and causes are endless. So **page on symptoms, and use causes for diagnosis**: put them on dashboards and in tickets. A page should be about something urgent, user-visible and requiring human judgment. If the response to an alert is always the same mechanical step, automate the step and delete the alert. A few cause-based alerts do earn a page because they predict an outage with enough lead time to prevent it: a disk that will be full in four hours, a certificate expiring in a week (as a ticket, not at 3 a.m.).

### Why threshold alerts are noisy

The obvious symptom alert is a threshold on the SLI: "page if the error ratio over the last 10 minutes exceeds 0.1%", for a 99.9% SLO. Work out what that alert is saying. Ten minutes at an error ratio of exactly 0.1% consumes

$$
\frac{10}{43{,}200} \approx 0.023\%
$$

of the 30-day budget. The service could trip this alert over and over all month and still meet its SLO, so most of its pages are noise. Lengthening the window to hours fixes the noise but makes the alert slow to fire on a real outage and slow to clear afterwards. Adding a "must be true for 30 minutes" clause has its own problem: a flapping failure resets the timer and never fires.

The underlying issue is that a threshold on the error ratio ignores what you care about, which is the budget. A 0.2% error ratio for a week is a serious problem. A 5% error ratio for 20 seconds is not. The alert should be expressed in terms of how fast the budget is being spent.

### Burn rate

**Burn rate** is how fast the service is consuming its error budget, relative to the rate that would spend exactly all of it by the end of the window:

$$
\text{burn rate} = \frac{\text{observed error ratio}}{1 - \text{SLO}}
$$

At a 99.9% SLO the budgeted error ratio is 0.1%. An observed error ratio of 0.1% is burn rate 1: the budget lasts exactly 30 days. An error ratio of 1% is burn rate 10: the budget is gone in 3 days. A total outage, 100% errors, is burn rate 1,000, and the budget lasts $43{,}200 / 1000 = 43.2$ minutes, which matches the nines table. In general, at burn rate $b$ the whole budget lasts $P / b$ for an SLO period $P$.

Two derived quantities make burn rate useful for alerting. Burning at rate $b$ for a window of length $w$ consumes this fraction of the budget:

$$
\text{budget consumed} = b \cdot \frac{w}{P}
$$

Turn it around: to be told when a fraction $f$ of the budget has gone in a window $w$, alert at burn rate

$$
b = f \cdot \frac{P}{w}.
$$

That is where the well-known numbers in the Google SRE Workbook come from. With a 30-day period, $P = 720$ hours:

| Budget consumed | In window | Burn rate | Action |
|---|---|---|---|
| 2% | 1 hour | $0.02 \times 720 / 1 = 14.4$ | Page |
| 5% | 6 hours | $0.05 \times 720 / 6 = 6$ | Page |
| 10% | 3 days | $0.10 \times 720 / 72 = 1$ | Ticket |

So "14.4" is not a magic constant. It is "2% of a month's budget in one hour". At that rate the budget would last $720 / 14.4 = 50$ hours, which is worth waking someone for. At burn rate 6 it lasts 5 days: still a page, with less panic. At burn rate 1 over three days, 10% is gone and nothing is on fire, so it is a ticket for working hours. For a 99.9% SLO, the alert conditions are an error ratio above $14.4 \times 0.1\% = 1.44\%$ over an hour, or above $0.6\%$ over six hours.

Using several burn rates gives the alert a property thresholds lack: **detection time scales with severity**. A total outage (burn rate 1,000) pushes the one-hour error ratio past 1.44% in under a minute. A 2% error ratio takes about 43 minutes to trip the fast alert. A 1% error ratio never trips it (burn rate 10 is below 14.4), and that is what the six-hour alert is for: it fires after 3.6 hours, when exactly 5% of the budget is gone.

### Multiple windows

One flaw remains. A one-hour window has a one-hour memory. After a five-minute total outage is fixed, the one-hour error ratio stays above 1.44% for the next hour (one bad minute in sixty is already 1.67%), and the alert keeps firing at an engineer who has already solved the problem.

The fix is to require two windows to agree: the **long window** (1 hour) shows that a meaningful amount of budget was spent, and a **short window** (5 minutes, one twelfth of the long one) shows that it is *still* being spent. The alert fires only when both exceed the same burn-rate threshold, and it clears within minutes of recovery. The Workbook's recommended starting point for a 99.9% SLO puts these together as **multiwindow, multi-burn-rate** alerts:

```text
page   if burn(1h)  > 14.4 and burn(5m)  > 14.4
page   if burn(6h)  > 6    and burn(30m) > 6
ticket if burn(3d)  > 1    and burn(6h)  > 1
```

The calculator below implements the formulas and then simulates the alerts minute by minute, checking each number claimed above.

```python
from fractions import Fraction


def burn_rate(error_ratio, slo):
    return error_ratio / (1 - slo)


def budget_consumed(burn, window_hours, period_hours=720):
    return burn * window_hours / period_hours


def burn_for_budget(fraction, window_hours, period_hours=720):
    return fraction * period_hours / window_hours


assert abs(burn_rate(0.001, 0.999) - 1) < 1e-9
assert abs(burn_rate(0.01, 0.999) - 10) < 1e-9
assert abs(burn_rate(1.0, 0.999) - 1000) < 1e-6
assert abs(burn_for_budget(0.02, 1) - 14.4) < 1e-9          # 2% in 1 hour
assert abs(burn_for_budget(0.05, 6) - 6) < 1e-9             # 5% in 6 hours
assert abs(burn_for_budget(0.10, 72) - 1) < 1e-9            # 10% in 3 days
assert abs(budget_consumed(14.4, 1) - 0.02) < 1e-9
assert abs(720 / 14.4 - 50) < 1e-9                          # hours until the budget is gone
assert abs(10 / 43_200 - 0.00023) < 1e-5                    # the noisy threshold alert


def multiwindow_fires(errors_per_minute, minute, long_minutes, short_minutes, burn, slo):
    """Is the alert firing at the end of `minute`? Each minute carries equal traffic,
    and minutes before the start of the list count as error-free."""
    threshold = Fraction(str(burn)) * (1 - Fraction(str(slo)))

    def window_ratio(length):
        recent = errors_per_minute[max(0, minute - length + 1): minute + 1]
        return sum(recent, Fraction(0)) / length
    return window_ratio(long_minutes) >= threshold and window_ratio(short_minutes) >= threshold


def first_firing_minute(errors_per_minute, **alert):
    for minute in range(len(errors_per_minute)):
        if multiwindow_fires(errors_per_minute, minute, **alert):
            return minute + 1                               # minutes elapsed
    return None


FAST = dict(long_minutes=60, short_minutes=5, burn=14.4, slo=0.999)
SLOW = dict(long_minutes=360, short_minutes=30, burn=6, slo=0.999)
steady = lambda ratio: [Fraction(str(ratio))] * 600         # ten hours at one error ratio

assert first_firing_minute(steady(1.0), **FAST) == 1        # total outage: within a minute
assert first_firing_minute(steady(0.02), **FAST) == 44      # 2% errors: 43.2 min, rounded up
assert first_firing_minute(steady(0.01), **FAST) is None    # burn 10 never reaches 14.4
assert first_firing_minute(steady(0.01), **SLOW) == 216     # 3.6 hours
assert abs(budget_consumed(10, 216 / 60) - 0.05) < 1e-9     # with exactly 5% spent
assert first_firing_minute(steady(0.0005), **SLOW) is None  # within budget: silence

# A 5-minute total outage, then recovery.
outage = [Fraction(1)] * 5 + [Fraction(0)] * 120
long_only = dict(FAST, short_minutes=60)                    # short window = long window
still_firing = lambda alert: [m for m in range(len(outage)) if multiwindow_fires(outage, m, **alert)]
assert still_firing(FAST)[-1] == 8                          # outage ends at minute 5; quiet by minute 9
assert still_firing(long_only)[-1] == 63                    # keeps firing for an hour after the fix
```

Low-traffic services need care with all of this. If a service gets ten requests an hour, one failure is a 10% error ratio and a burn rate of 100. Options are to generate synthetic traffic, to combine small services into one SLO, or to accept a longer window before paging.

## Dashboards that help

A dashboard is a set of pre-answered questions. The good ones are designed around the questions an on-call engineer asks, in order:

1. **Are users affected, and how badly?** The top row of a service dashboard is the SLIs against their objectives and the error budget remaining, then request rate, error ratio and latency percentiles (RED).
2. **What changed?** Deploys, config changes and feature-flag flips drawn as vertical markers on every graph. Most incidents start with a change, and lining the marker up with the knee in the graph is the fastest diagnosis there is.
3. **Where is it?** The same RED metrics broken down by one dimension at a time: region, version, endpoint, dependency. Then resource saturation (USE) below that.

Some rules that separate a dashboard people use from a wall of graphs:

- **One screen answers one question.** Twelve graphs can be read. Sixty cannot. Link from an overview down to detail dashboards.
- **Show rates and ratios, not raw counters.** A counter that only climbs tells the eye nothing.
- **Show distributions.** Plot p50, p99 and ideally a heatmap of the latency histogram, never the mean alone.
- **Draw the target.** A latency graph with the SLO threshold marked needs no interpretation.
- **Keep axes honest and consistent.** Label units, share the time range across panels, and be careful with auto-scaled axes, which make a wobble of 0.1% look like a cliff.
- **Link alerts to dashboards and runbooks**, so that a page at 3 a.m. is one click from the relevant graphs.

Dashboards serve the known questions. For the unknown ones you need the query tools over raw logs and traces, which is the monitoring and observability split from the start of the chapter.

## Incident response

An **incident** is an event that is hurting users (or is about to) and needs a coordinated response. Technical skill is rarely what goes wrong in one. Coordination is: three people each restart the same database, nobody tells support what is happening, and the one person who knows the system is typing commands while also answering questions from five managers.

### Detection and declaration

Incidents are detected by alerts (ideally), by internal reports or by customers (the worst case, and worth recording when it happens, since it means the alerting has a hole). The important decision is to **declare** the incident early. Declaring costs little: it creates a channel, names roles and starts a timeline. Hours of quiet solo debugging on a customer-visible problem cost a lot. Google's SRE book offers simple triggers: declare if a second team needs to be involved, if customers can see the problem, or if it is unsolved after an hour of focused work.

Most organizations classify incidents by **severity** so that the size of the response matches the impact. The labels vary. A typical scheme:

| Level | Meaning | Response |
|---|---|---|
| SEV1 | Core function down or data at risk for many users | All hands needed, immediately, with executive and public updates |
| SEV2 | Major feature degraded, or a subset of users badly affected | On-call responds immediately, with regular updates |
| SEV3 | Minor impact, a workaround exists | Handled in working hours |

When unsure, pick the higher severity. It is easy to downgrade and costly to escalate late.

### Roles

Borrowed from emergency services, incident response separates jobs that conflict when one person does them all:

- The **incident commander** (IC) runs the response. The IC keeps the overall picture, decides priorities, assigns work and holds every role not yet handed to someone. The IC does not debug. The moment the IC starts typing commands, nobody is coordinating.
- The **operations lead** and their team work on the system. They are the only people who change production during the incident, which prevents two well-meaning fixes from colliding.
- The **communications lead** keeps everyone else informed: periodic updates to stakeholders, support and the status page, so that the people fixing the problem are not interrupted with "any update?".
- In a long incident, a **planning** role tracks what has been changed (so it can be undone), files follow-up bugs and arranges handoffs.

In a small incident one person may hold two roles, but they should know which one they are doing at each moment. Handoffs are explicit: "You are now the incident commander", acknowledged out loud, because the dangerous state is the one where two people each believe the other is in charge.

A shared **incident document or channel** holds the current status, who has which role and a timestamped **timeline** of observations and actions ("14:12 error ratio at 30%", "14:15 rolled back payments to v41", "14:19 errors recovering"). Writing it during the incident feels like overhead. It lets a newcomer catch up without interrupting anyone, and it is the raw material for the postmortem.

### Mitigate first, then diagnose

This is the place where incident response departs from the debugging method. During an incident the goal is to **stop the harm**, not to understand the bug. Understanding can wait until users are no longer affected. The instinct of a good engineer, to find the root cause, is exactly wrong for the first ten minutes.

The standard mitigations, roughly in order of how often they work:

- **Roll back the most recent change.** Most incidents follow a deploy or config change, and rollback is fast and well understood ([Deploying software](../system-design/deploying-software#rollbacks-and-the-database-problem) explains when a rollback is unsafe because of data changes).
- **Turn off the feature flag** that guards the new behavior.
- **Shift traffic** away from the unhealthy region, zone or version.
- **Add capacity** or shed load: rate-limit, disable expensive optional features, serve cached or degraded responses.
- **Restart**, when the fault is accumulated state such as a leak.

You do not need to know *why* the new version is failing to roll it back. "It started when v42 went out" is enough. Preserve evidence as you go when it is cheap (take one instance out of rotation and keep it, save a heap dump, note the trace IDs of failing requests), since the rollback will destroy the conditions you want to study. Then, with users safe, apply the full method from [Debugging methodology](./debugging) at leisure.

The incident ends when user impact is over and the system is stable, not when the cause is understood.

### Blameless postmortems

A **postmortem** (or incident review) is the written analysis afterwards: what happened, what the impact was, how it was detected and resolved, why it happened and what will change. Its purpose is to make the organization learn from the incident, so that the cost already paid buys something.

**Blameless** is the essential property, and it is a practical requirement, not a courtesy. The people closest to the incident hold the information you need: what they saw, what they believed, why the action they took looked reasonable. If the result of honesty is punishment, they will stop being honest, and you will lose the information while keeping the hazard. Blameless does not mean nobody is accountable. It means starting from the assumption that people acted reasonably given what they knew, and asking what about the system made the mistake easy and its consequences large. "The engineer ran the wrong command" ends the inquiry. "The tool ran a destructive command against production with no confirmation and no dry run, and production looked identical to staging in the terminal" starts it.

For the same reason, be suspicious of the phrase **root cause** here. [Debugging methodology](./debugging) uses it for a single defect in code, where it fits. An outage in a complex system almost never has one cause. It has several **contributing factors** that each had to be present: the bug, the test that did not cover it, the canary that was too small to show it, the alert that fired 20 minutes late, the rollback that needed a manual approval. Remove any one and the incident is smaller or does not happen. Stopping at the first cause, especially at "human error", leaves the rest in place for next time. Asking "how did this make sense at the time?" and "what would have limited the damage?" finds more than asking "why?" five times down a single chain.

A postmortem contains:

- a summary and the **impact** in numbers (duration, share of requests failed, error budget consumed),
- the **timeline**,
- how it was **detected**, and how long detection, mitigation and resolution each took,
- the **contributing factors**,
- what went well and where the team got lucky,
- **action items**.

Action items are where postmortems most often fail. Each one needs a single owner, a priority, a tracked ticket and a concrete finish line. "Be more careful with config changes" is not an action item. "Config pushes go to one region first and wait ten minutes, owner Dana, due before the next release" is. Prefer changes to the system (a guardrail, an automated check, a faster rollback) over changes to people (training, reminders, a new approval step), because systems do not forget. Then review whether past action items were finished: a pile of unclosed ones is the best predictor of a repeat.

The postmortem belongs to a family of documents described in [Reading papers and writing design docs](./reading-papers-and-writing-design-docs#the-same-family-of-documents).

### On-call health, toil and runbooks

On-call is the arrangement by which a specific person is responsible for responding to pages during a shift. It is sustainable only under conditions the team has to protect deliberately:

- **Few pages, all actionable.** Every page that needed no action is a bug in the alerting and gets fixed or deleted in the next review. Track pages per shift the way you track error rates.
- **Enough people.** A rotation needs enough engineers that shifts are infrequent and nobody is on call for weeks at a time, with a secondary to escalate to.
- **Recovery time.** Someone paged at 3 a.m. is not expected to be productive at 9.
- **Authority.** The on-call engineer can roll back, shed load or call for help without asking permission first.

**Toil** is the SRE term for operational work that is manual, repetitive, automatable, reactive and that grows in proportion to the size of the service while leaving nothing lasting behind: restarting the stuck worker, hand-provisioning accounts, clearing the full disk. Some toil is unavoidable. Left unchecked it grows with the service until it consumes the team, and no time remains for the engineering that would remove it. Google's SRE organization aims to keep toil under half of each engineer's time for that reason. The practical habit is to measure it, and to treat anything done by hand for the third time as a candidate for automation.

A **runbook** is the written procedure for a specific alert or task: what the alert means, how to confirm it is real, what user impact to expect, the first mitigations to try with the exact commands, and who to escalate to. Runbooks exist because a person woken at 3 a.m. has a fraction of their usual reasoning ability, and because the engineer on call is often not the one who built the system. Every paging alert should link to one. A runbook that has become a fixed list of steps with no judgment required is a script waiting to be written, and then an alert waiting to be deleted.

## Observability for ML and LLM systems

A machine learning system can be perfectly healthy by every measure above (fast, no errors, plenty of capacity) while giving worse answers every day. Nothing crashes when the input data drifts away from what the model was trained on. So ML systems need a fourth kind of signal on top of the usual three: **quality**.

For classic models that means monitoring the distributions of input features and of predictions, data-quality checks on the pipelines that feed them, and, when the true labels arrive (often days later), the model's real accuracy. [ML system design](../system-design/ml-system-design#monitoring-and-drift) covers drift detection and retraining in detail.

For systems built on large language models, three things change:

- **The unit of work is a chain.** One user request may involve retrieval, several model calls and tool calls. Tracing fits this naturally: one span per model call and per tool call, with attributes for the model name, prompt template version, input and output token counts and the reason the generation stopped. The trace is how you find out why an agent took eleven steps and which one went wrong.
- **Latency and cost have their own metrics.** Time to first token and time per output token replace a single latency number ([Latency, throughput and scaling](../inference-serving/latency-and-throughput#the-metrics)), and tokens are money, so cost per request is a first-class metric with its own budget and alerts.
- **Correctness cannot be read off a status code.** A fluent, confident, wrong answer returns 200. Quality is measured by sampling production traffic and grading it with the methods from [Evals](./evals): automated checks, model graders and human review, plus the signals users give you for free (thumbs down, retries, edits, abandoned sessions).

The privacy rule from the logging section applies with extra force. Prompts and completions are user content, often sensitive, and they are exactly what you want to look at when debugging. Decide deliberately who can read them, how long they are kept and what is redacted before storage.

## Common traps

- **Logging sentences instead of fields.** If answering a question needs a regular expression over message text, the log was not structured.
- **Secrets and personal data in logs.** Logging a whole request object "for debugging" is how tokens end up in a searchable store that half the company can read.
- **Averaging latency, or averaging percentiles.** The mean hides the tail, and percentiles from different servers or minutes cannot be averaged. Merge histograms, then take the percentile.
- **Unbounded label values.** A user ID or raw URL as a metric label multiplies series until the metrics system fails.
- **Bucket boundaries that miss the target.** A histogram with buckets at 250 and 500 ms cannot say how many requests met a 300 ms objective.
- **Dropped trace context.** One proxy, queue or thread pool that does not forward the context splits every trace that passes through it.
- **Head sampling only.** At 1%, the trace of the failure you are investigating was almost certainly discarded.
- **Paging on causes.** High CPU with happy users is not an emergency, and plenty of outages happen with calm resource graphs.
- **Alerts with no action.** Every page that ends in "it resolved itself" trains the team to ignore pages.
- **An SLO of 100%, or one nobody agreed to.** The first leaves no budget to change anything. The second changes no decisions.
- **Measuring the SLI inside the server.** It cannot see requests that never arrived.
- **Diagnosing before mitigating.** Twenty minutes spent understanding a bug that a two-minute rollback would have removed from production.
- **The incident commander debugging.** Then nobody is coordinating.
- **Postmortems that stop at "human error"**, or that produce action items with no owner.
- **Dashboards as wallpaper.** Sixty graphs with no stated question and no deploy markers.

## Explain it simply

Think of a hospital. A patient cannot be opened up every time a doctor has a question, so the body is instrumented. The bedside monitor shows a few numbers continuously: heart rate, blood pressure, oxygen. Those are metrics, cheap and always on, and they tell you something is wrong but not what. The chart is where nurses write down each thing that happened and when. That is the log. And when a specific problem needs tracking down, a dye is injected and followed through the body to see exactly where the flow slows. That is a trace. The hospital also decides in advance which readings are acceptable (the objective), and the alarm at the nurses' station is set to ring when a patient is truly in trouble, not every time a number wiggles, because staff who hear alarms all day stop hearing them. When an emergency does happen, one person runs the room and does not hold the scalpel, the first job is to stabilize the patient and the diagnosis comes after, and later everyone sits down to work out, without hunting for someone to blame, what about the way the ward runs let it happen and what to change.

## Practice questions

1. What is the difference between monitoring and observability, and what is a practical test for whether a system is observable?
2. Why is a structured log record more useful than a sentence, and what does a correlation ID add? How does a logger get the ID without it being passed to every function?
3. Ninety-nine requests take 10 ms and one takes 2,000 ms. Give the mean and the median. Why is p99 reported for services, and why does fan-out make it matter more?
4. Two servers report p99 latencies of 80 ms and 1,800 ms. Why can you not average them to get the fleet p99, and what should each server export so the fleet p99 can be computed?
5. A latency histogram has labels for method (5 values), route (40), status (8) and 12 buckets. How many series is that at most? What happens if you add a customer ID label with 200,000 values, and where should that information go?
6. What do RED and USE stand for, what is each for, and how do the four golden signals relate to them?
7. What are the four fields of a `traceparent` header, and what must a service do with the header when it receives a request and when it calls another service?
8. In a trace, a parent span lasts 100 ms and has two children that run in parallel: A from 10 to 90 ms and B from 10 to 40 ms. Which is on the critical path, and how much would the request speed up if B took zero time?
9. Compare head and tail sampling. Why might a team use both?
10. An SLO is 99.95% over 30 days. What is the error budget as a fraction, in minutes of full downtime, and in requests if the service handles 20 million valid requests in the window?
11. Define burn rate. For a 99.9% SLO over 30 days, derive the burn rate that corresponds to spending 2% of the budget in one hour, state the error ratio that triggers it, and explain why the alert also checks a 5-minute window.
12. During an incident, what does "mitigate first, then diagnose" mean, what does the incident commander do and not do, and what makes a postmortem blameless?

::: details Answers
1. Monitoring checks for conditions you predicted, with dashboards and thresholds chosen in advance (known unknowns). Observability is the ability to answer questions you did not predict from the telemetry already being emitted (unknown unknowns). The test: during an investigation, can you answer a new question by querying existing data, or do you have to add instrumentation and deploy?
2. A structured record is key-value data, so a log store can filter, group and aggregate by any field without parsing prose, and rewording a message breaks nothing. A correlation ID is a unique value attached to every record written for one request across all services, so one request's story can be pulled out of interleaved output. The logger reads it from context that follows the request implicitly (in Python, a `ContextVar`, which holds a separate value per thread and per async task).
3. Mean $(99 \times 10 + 2000)/100 = 29.9$ ms; median 10 ms. The mean describes no real request. p99 shows what the slowest 1% experience, which the mean and median hide. With fan-out, a user request that makes 100 backend calls sees at least one p99-slow call with probability $1 - 0.99^{100} \approx 63\%$, so the backend tail becomes the common case.
4. A percentile is a rank in a sorted list, and the rank of a value in the merged list cannot be recovered from ranks in the parts. It depends on how many requests each server handled and on the shapes of both distributions. Each server should export a histogram (bucket counts with identical boundaries). Counts add, so the merged histogram is exactly the fleet's histogram, and the percentile is computed from that.
5. $5 \times 40 \times 8 \times 12 = 19{,}200$ series. With a 200,000-value customer label it becomes up to 3.84 billion, which will exhaust the metrics database. Per-customer detail belongs in logs and traces, which handle high-cardinality fields, or in a metric restricted to a bounded attribute such as customer tier.
6. RED: Rate, Errors, Duration, measured for every request-serving service; it describes what users experience. USE: Utilization, Saturation, Errors, checked for every resource (CPU, memory, disk, network, pools); it explains why a service is struggling. The golden signals are latency, traffic, errors and saturation: RED's three plus saturation as a leading indicator.
7. Version (`00`), trace ID (32 hex characters), parent ID (16 hex characters, the caller's span ID) and trace flags (2 hex characters, whose lowest bit means sampled). On receipt, the service keeps the trace ID and creates its span with the header's parent ID as its parent. When calling onward, it sends a new header with the same trace ID and its own current span's ID as the parent ID. If the header is missing or invalid, it starts a new trace.
8. A is on the critical path: the parent was waiting for A until 90 ms. B finished at 40 ms while A was still running, so making B instant saves nothing. The path is 10 ms of parent time, 80 ms of A, and 10 ms of parent time.
9. Head sampling decides at the start of the trace and propagates the decision, so it is cheap and consistent but cannot favor errors or slow requests, since it does not know the outcome yet. Tail sampling decides after the trace completes, so it can keep all errors and slow traces, but every span must be collected and buffered first and all spans of a trace must reach the same decision point. Teams combine them: light head sampling to bound volume, then tail sampling in a collector, always keeping errors.
10. Budget fraction $1 - 0.9995 = 0.0005$, or 0.05%. Downtime: $0.0005 \times 43{,}200 = 21.6$ minutes. Requests: $0.0005 \times 20{,}000{,}000 = 10{,}000$ failed requests.
11. Burn rate is the observed error ratio divided by the budgeted error ratio, $1 - \text{SLO}$: how many times faster than "exactly on budget" the service is spending. Burning at rate $b$ for $w$ hours of a 720-hour period consumes $b \cdot w / 720$ of the budget, so $0.02 = b \times 1/720$ gives $b = 14.4$. The triggering error ratio is $14.4 \times 0.1\% = 1.44\%$ over one hour. The 5-minute window must also exceed the threshold so the alert fires only while the budget is still being burned and clears within minutes of recovery, since the 1-hour average stays high long after a short outage ends.
12. Stop the user harm first with the fastest safe action (roll back, flip a flag, shift traffic, shed load) even without understanding the cause, and investigate once users are safe, preserving evidence where that is cheap. The incident commander coordinates: holds the overall picture, sets priorities, assigns roles and work, makes sure communication happens. The IC does not do hands-on debugging or change production. A postmortem is blameless when it assumes people acted reasonably on what they knew and looks for the contributing factors in tools, process and system design that made the mistake possible and its effects large, so that people report honestly and the fixes land on the system.
:::

## Further reading

- Rob Ewaschuk, ["Monitoring Distributed Systems"](https://sre.google/sre-book/monitoring-distributed-systems/), chapter 6 of *Site Reliability Engineering* (Google, 2016), free online. Symptoms versus causes and the four golden signals.
- Google, ["Alerting on SLOs"](https://sre.google/workbook/alerting-on-slos/), chapter 5 of *The Site Reliability Workbook* (2018), free online. Works through six alerting designs, ending with multiwindow, multi-burn-rate alerts.
- Google, ["Implementing SLOs"](https://sre.google/workbook/implementing-slos/) and the ["Example Error Budget Policy"](https://sre.google/workbook/error-budget-policy/), *The Site Reliability Workbook* (2018), free online.
- Andrew Stribblehill, ["Managing Incidents"](https://sre.google/sre-book/incident-response/), chapter 14 of *Site Reliability Engineering* (Google, 2016), free online. The incident roles and when to declare.
- Google, ["Postmortem Culture: Learning from Failure"](https://sre.google/sre-book/postmortem-culture/) and ["Eliminating Toil"](https://sre.google/sre-book/eliminating-toil/), chapters 15 and 5 of *Site Reliability Engineering* (2016), free online.
- Brendan Gregg, ["The USE Method"](https://www.brendangregg.com/usemethod.html), free online, with per-operating-system checklists.
- W3C, ["Trace Context"](https://www.w3.org/TR/trace-context/), W3C Recommendation. The specification of the `traceparent` and `tracestate` headers.
- OpenTelemetry, ["Components"](https://opentelemetry.io/docs/concepts/components/) and ["Sampling"](https://opentelemetry.io/docs/concepts/sampling/), official documentation, CC BY 4.0, and the ["Specification Status Summary"](https://opentelemetry.io/docs/specs/status/) for the state of each signal.
- Prometheus, ["Histograms and summaries"](https://prometheus.io/docs/practices/histograms/), official documentation. Choosing buckets and why histograms aggregate when precomputed quantiles do not.
