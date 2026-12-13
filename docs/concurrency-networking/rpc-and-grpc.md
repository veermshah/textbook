---
title: "RPC and gRPC"
description: "Remote procedure calls, REST compared with RPC, protocol buffers and gRPC, and the failure handling every remote call needs."
---

# RPC and gRPC

A **remote procedure call (RPC)** lets a program call a function that runs on another machine as if it were local. **gRPC** is a widely used RPC framework built on HTTP/2 and protocol buffers; this chapter also covers the timeouts, retries and idempotency every remote call needs.

## Where this fits

[HTTP and TLS](./http-and-tls) explained how one request and one response travel between two machines. This chapter is about the level above: how programs use that to call each other. There are two dominant styles. **REST** models an API as resources manipulated with HTTP's own verbs. **RPC** (remote procedure call) models it as functions you call on another machine, and **gRPC** is the most widely used modern RPC system. The chapter compares them and then spends most of its time on the part that matters regardless of style: a remote call can fail in ways a local call cannot, and timeouts, retries and idempotency are how you survive that.

These ideas reappear in [System design fundamentals](../system-design/fundamentals) and in agent tooling: the [Model Context Protocol](../agents/mcp) is an RPC protocol, and every tool call an agent makes is a remote call with all the failure modes below.

## The idea of a remote procedure call

Calling a function on another machine takes a fixed sequence of steps, and an RPC framework exists to hide them:

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 640 200" width="640" role="img" aria-label="An RPC call. The caller invokes a client stub, which serializes the arguments and sends them over the network. The server skeleton deserializes them and calls the real function. The result returns along the same path.">
  <defs>
    <marker id="rpc-arrow" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0 0 L10 4 L0 8 z" fill="currentColor"/></marker>
  </defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="60" width="100" height="60" rx="6"/>
    <rect x="150" y="60" width="110" height="60" rx="6"/>
    <rect x="380" y="60" width="110" height="60" rx="6"/>
    <rect x="530" y="60" width="100" height="60" rx="6"/>
    <path d="M110 78 L150 78" marker-end="url(#rpc-arrow)"/><path d="M150 104 L110 104" marker-end="url(#rpc-arrow)"/>
    <path d="M260 78 L380 78" marker-end="url(#rpc-arrow)"/><path d="M380 104 L260 104" marker-end="url(#rpc-arrow)"/>
    <path d="M490 78 L530 78" marker-end="url(#rpc-arrow)"/><path d="M530 104 L490 104" marker-end="url(#rpc-arrow)"/>
    <path d="M320 20 L320 180" stroke-dasharray="4 4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="60" y="86">caller</text><text x="60" y="104" font-size="12">get_user(7)</text>
    <text x="205" y="86">client stub</text><text x="205" y="104" font-size="12">serialize</text>
    <text x="435" y="86">server stub</text><text x="435" y="104" font-size="12">deserialize</text>
    <text x="585" y="86">handler</text><text x="585" y="104" font-size="12">real function</text>
    <g font-size="12">
      <text x="320" y="70">request bytes</text><text x="320" y="124">response bytes</text>
      <text x="160" y="160">client process</text><text x="480" y="160">server process</text>
      <text x="320" y="196">network: may lose, delay or duplicate</text>
    </g>
  </g>
</svg>
</div>
<figcaption>A remote call. The stub makes it look like a local function. The dashed line is where the resemblance ends.</figcaption>
</figure>

1. The caller invokes a **stub**: a local function with the same signature as the remote one.
2. The stub **serializes** (marshals) the method name and arguments into bytes.
3. The bytes travel over a transport to the server.
4. Server-side code deserializes them, **dispatches** to the real function and serializes the result.
5. The result travels back and the stub returns it to the caller.

The whole mechanism fits in a few lines. Here the "network" is a function call, which makes it easy to see each step:

```python
import json


class Dispatcher:
    """Server side: maps method names to real functions."""
    def __init__(self):
        self.methods = {}

    def register(self, fn):
        self.methods[fn.__name__] = fn
        return fn

    def handle(self, request_bytes):
        request = json.loads(request_bytes)                      # deserialize
        try:
            fn = self.methods[request["method"]]                 # dispatch
            reply = {"id": request["id"], "result": fn(**request["params"])}
        except KeyError:
            reply = {"id": request["id"], "error": "method not found"}
        return json.dumps(reply).encode()                        # serialize the reply


class Stub:
    """Client side: turns attribute access into remote calls."""
    def __init__(self, transport):
        self.transport = transport                               # bytes -> bytes
        self.next_id = 0

    def __getattr__(self, method):
        def call(**params):
            self.next_id += 1
            request = {"id": self.next_id, "method": method, "params": params}
            reply = json.loads(self.transport(json.dumps(request).encode()))
            if "error" in reply:
                raise RuntimeError(reply["error"])
            return reply["result"]
        return call


server = Dispatcher()


@server.register
def add(a, b):
    return a + b


client = Stub(transport=server.handle)       # in real life: an HTTP or TCP round trip
assert client.add(a=2, b=3) == 5             # reads like a local call
try:
    client.subtract(a=2, b=3)
    raise AssertionError("expected an error")
except RuntimeError as err:
    assert str(err) == "method not found"
```

The request shape used here, a method name, parameters and an ID that matches the reply to the request, is essentially **JSON-RPC**, the simple protocol that the [Model Context Protocol](../agents/mcp) and language servers in editors are built on.

### A remote call is not a local call

The stub hides the mechanics. It cannot hide the differences, and forgetting them is the classic distributed-systems mistake:

| | Local call | Remote call |
|---|---|---|
| Latency | nanoseconds | milliseconds, and highly variable |
| Failure | the whole program fails together | the callee, the network or just the reply can fail independently |
| Outcome on error | known | may be unknown: did it run or not? |
| Arguments | references, shared memory | copied and serialized, no shared objects |
| Compatibility | compiled together | client and server are deployed at different times |

The second and third rows are the important ones. They get their own section below.

## REST: resources and verbs

REST is a style for HTTP APIs. The API exposes **resources** (nouns), each identified by a URL, and clients act on them with the standard HTTP methods.

```http
GET    /users/7            fetch user 7
GET    /users?team=ml      list or search
POST   /users              create a user (server assigns the ID)
PUT    /users/7            replace user 7
PATCH  /users/7            modify part of user 7
DELETE /users/7            remove user 7
```

What you get by going along with HTTP instead of tunneling through it:

- **Uniform semantics.** Anyone, and any tool, knows that GET is safe, PUT and DELETE are idempotent, 404 means missing and 429 means slow down ([HTTP and TLS](./http-and-tls)).
- **Infrastructure for free.** Caches, CDNs, load balancers, browsers, `curl` and every programming language understand it.
- **Statelessness.** Each request stands alone, which makes scaling out simple.
- **Human-readable payloads,** usually JSON.

Where it strains:

- **Actions that are not CRUD.** "Cancel this order" or "run this report" do not map naturally onto a noun and five verbs, and end up as `POST /orders/7/cancel`, which is an RPC wearing a REST costume.
- **Loose contracts.** JSON has no built-in schema. Contracts live in documentation or in a separate description such as OpenAPI, and can drift from the code.
- **Chatty or mismatched fetching.** A screen that needs a user, their orders and each order's items may take many requests, or receive far more data than it needs. GraphQL is a third style built to address that: the client sends a query describing exactly the shape of data it wants.

## Protocol buffers

RPC systems usually start from a **schema**. Protocol buffers (protobuf) is the one gRPC uses. You describe messages and services in a `.proto` file:

```proto
syntax = "proto3";

message GetUserRequest {
  int64 user_id = 1;
}

message WatchRequest {}

message User {
  int64 id = 1;
  string name = 2;
  repeated string teams = 3;
}

service UserService {
  rpc GetUser (GetUserRequest) returns (User);
  rpc WatchUsers (WatchRequest) returns (stream User);   // server streaming
}
```

A compiler generates, for each language you need, the message classes, the client stub and the server interface. The schema is the single source of truth, and mismatches are compile errors instead of production surprises. It is an executable specification in the sense of [Writing specifications](../software-engineering/specifications).

### The wire format

The numbers after each field (`= 1`, `= 2`) are **field tags**, and they are what goes on the wire. Field names do not. An encoded message is a sequence of (tag, value) pairs:

- Each pair starts with a key: `(field_number << 3) | wire_type`. Wire type 0 is a varint, wire type 2 is length-delimited bytes (strings, nested messages).
- Integers are **varints**: 7 bits of the number per byte, least significant group first, with the top bit of each byte set when more bytes follow. Small numbers take one byte.

```python
def encode_varint(n):
    out = bytearray()
    while True:
        low7, n = n & 0x7F, n >> 7
        out.append(low7 | (0x80 if n else 0))        # top bit: "more bytes follow"
        if not n:
            return bytes(out)


def decode_varint(data, pos=0):
    result = shift = 0
    while True:
        byte = data[pos]
        result |= (byte & 0x7F) << shift
        pos += 1
        if not byte & 0x80:
            return result, pos
        shift += 7


def encode_int_field(field_number, value):
    return encode_varint((field_number << 3) | 0) + encode_varint(value)


def encode_string_field(field_number, text):
    raw = text.encode("utf-8")
    return encode_varint((field_number << 3) | 2) + encode_varint(len(raw)) + raw


assert encode_varint(1) == b"\x01"
assert encode_varint(150) == b"\x96\x01"             # 150 = 0b1_0010110 -> 0x96, 0x01
assert decode_varint(b"\x96\x01") == (150, 2)

# A message with field 1 = 150 encodes to three bytes.
assert encode_int_field(1, 150).hex() == "089601"
# A User with id = 7 and name = "Ada":
user_bytes = encode_int_field(1, 7) + encode_string_field(2, "Ada")
assert user_bytes.hex() == "08071203416461"
assert len(user_bytes) == 7 and len(json.dumps({"id": 7, "name": "Ada"})) == 24
```

Seven bytes against twenty-four for the JSON equivalent, and parsing is a simple loop with no text scanning.

### Schema evolution

Clients and servers are never upgraded at the same instant, so old and new code must understand each other's messages. The tag-based format makes this work as long as you follow the rules:

- **Adding a field is safe.** Old readers skip tags they do not recognize (the wire type tells them how many bytes to skip). New readers see a default value when an old writer omitted the field.
- **Never reuse or renumber a tag.** Old data would be misread as the new field. When you delete a field, mark its number `reserved`.
- **Never change a field's type** in an incompatible way.
- Renaming a field is free on the wire, because names are not transmitted.

Two kinds of compatibility are worth naming. **Backward compatible**: new code can read old data. **Forward compatible**: old code can read new data. Rolling deployments need both.

## gRPC

gRPC combines protocol buffers with HTTP/2 as the transport. Each call is one HTTP/2 stream, so many calls multiplex over a single long-lived connection. On top of that it provides:

- **Four call shapes.** Unary (one request, one response). Server streaming (one request, a stream of responses, such as watching for updates or streaming tokens from a model). Client streaming (a stream of requests, one response, such as an upload). Bidirectional streaming (both, independently, such as chat or voice).
- **Deadlines** as a first-class concept, propagated from caller to callee.
- **Status codes** of its own: `OK`, `INVALID_ARGUMENT`, `NOT_FOUND`, `DEADLINE_EXCEEDED`, `UNAVAILABLE`, `RESOURCE_EXHAUSTED` and so on.
- **Metadata** (key-value headers) for authentication tokens and tracing IDs, cancellation, and interceptors for cross-cutting concerns such as logging.

Using generated code looks like this (it needs the `grpcio` package and generated modules, so it is not run here):

```python-norun
import grpc
import user_pb2, user_pb2_grpc                       # generated from the .proto file

with grpc.insecure_channel("users.internal:50051") as channel:
    stub = user_pb2_grpc.UserServiceStub(channel)
    user = stub.GetUser(user_pb2.GetUserRequest(user_id=7), timeout=0.5)    # deadline: 500 ms
    print(user.name)
```

### REST or gRPC?

| | REST with JSON | gRPC |
|---|---|---|
| Model | resources and HTTP verbs | services and methods |
| Contract | optional (OpenAPI) | required (`.proto`), code generated |
| Payload | text, self-describing, larger | binary, compact, needs the schema to read |
| Streaming | limited (server-sent events, WebSockets) | built in, both directions |
| Browsers and third parties | native, universal | needs a proxy layer (gRPC-Web) |
| Debugging | `curl` and your eyes | needs tooling |
| HTTP caching | works | does not apply |

A common, reasonable split: **REST for public APIs** consumed by browsers and outside developers, where reach and readability matter, and **gRPC for internal service-to-service calls**, where both ends are yours, performance matters and a strict contract across many teams and languages is valuable. Neither is more "correct". The reliability concerns in the next section are identical for both.

## Handling failure: the part that matters

### Partial failure and the unknown outcome

A client sends a request and hears nothing. Three different things may have happened:

1. The request never reached the server.
2. The server crashed while processing it, at some unknown point.
3. The server finished, and the reply was lost.

**The client cannot tell these apart.** From its side, all three look like silence. This single fact drives everything that follows: timeouts to bound the silence, retries to recover from it, and idempotency so that a retry after case 3 does no harm.

### Timeouts and deadlines

Every remote call needs a timeout. Without one, a hung server holds the caller's thread, connection and memory forever, and when enough callers are stuck the caller is down too. Failures spread upstream this way.

A **deadline** is the better form: an absolute time by which the whole operation must finish, passed along the call chain. If a user request has 1 second in total and the first downstream call used 300 ms, the next call gets a budget of at most 700 ms. A server that receives a request whose deadline has already passed should not start the work, since nobody is waiting for the answer.

```python
def remaining_budget_ms(deadline_ms, now_ms):
    return max(deadline_ms - now_ms, 0)


request_deadline = 100_000 + 1_000                       # arrived at t = 100.000 s with 1 s to live
assert remaining_budget_ms(request_deadline, now_ms=100_300) == 700    # budget for the next hop
assert remaining_budget_ms(request_deadline, now_ms=101_200) == 0      # expired: fail fast, do no work
```

### Retries, backoff and jitter

A retry turns a transient failure into a success, and done carelessly turns a brief overload into an outage: if every client instantly retries a struggling server, its load multiplies at the worst moment (a **retry storm**).

The rules:

- **Retry only what is retryable.** Timeouts, connection failures, "unavailable" responses. Never "invalid argument" or "not found", which will fail identically.
- **Retry only what is safe to repeat.** Idempotent operations, or operations made idempotent with a key (next section).
- **Cap the attempts,** and respect the overall deadline.
- **Back off exponentially:** wait 1 unit, then 2, then 4, giving the server room to recover.
- **Add jitter:** randomize each wait. Without it, all the clients that failed together retry together, again and again, in synchronized waves.
- **Retry at one layer.** If three layers each retry three times, one failure at the bottom becomes 27 calls.

```python
import random


class Unavailable(Exception):
    pass


def call_with_retries(operation, max_attempts=4, base_delay=0.1, rng=None, sleep=None):
    rng = rng or random.Random()
    waits = []
    for attempt in range(max_attempts):
        try:
            return operation(), waits
        except Unavailable:
            if attempt == max_attempts - 1:
                raise
            cap = base_delay * 2 ** attempt              # 0.1, 0.2, 0.4, ...
            wait = rng.uniform(0, cap)                   # "full jitter": anywhere up to the cap
            waits.append(wait)
            if sleep:
                sleep(wait)


def make_flaky(failures_before_success):
    state = {"calls": 0}

    def operation():
        state["calls"] += 1
        if state["calls"] <= failures_before_success:
            raise Unavailable()
        return "ok"
    return operation, state


flaky, flaky_state = make_flaky(failures_before_success=2)
result, waits = call_with_retries(flaky, rng=random.Random(1))
assert result == "ok" and flaky_state["calls"] == 3
assert len(waits) == 2 and waits[0] <= 0.1 and waits[1] <= 0.2

always_down, _ = make_flaky(failures_before_success=99)
try:
    call_with_retries(always_down, rng=random.Random(1))
    raise AssertionError("expected Unavailable")
except Unavailable:
    pass                                                 # gave up after max_attempts
```

A **circuit breaker** is the complementary tool: after enough consecutive failures, stop calling the failing service for a while and fail immediately, then let a trial request through to see whether it has recovered. It protects both the caller's resources and the struggling callee.

### Idempotency keys

Retrying is only safe if a duplicate does no harm. Reads are naturally idempotent, and so is "set the address to X". "Charge 10 dollars" and "append this message" are not. The standard fix is an **idempotency key**: the client generates a unique ID for the logical operation and sends the same ID with every attempt. The server records the result under that key and, if it sees the key again, returns the stored result instead of doing the work twice.

```python
class PaymentServer:
    def __init__(self):
        self.balance = 0
        self.completed = {}                      # idempotency key -> stored response

    def charge(self, amount, idempotency_key=None):
        if idempotency_key in self.completed:
            return self.completed[idempotency_key]       # a retry: replay the first answer
        self.balance += amount
        response = {"status": "charged", "amount": amount}
        if idempotency_key is not None:
            self.completed[idempotency_key] = response
        return response


def charge_with_lost_reply(server, amount, key):
    server.charge(amount, key)                   # succeeds, but the reply is lost on the way back
    return server.charge(amount, key)            # the client times out and retries


naive = PaymentServer()
charge_with_lost_reply(naive, 10, key=None)
assert naive.balance == 20                       # charged twice

careful = PaymentServer()
charge_with_lost_reply(careful, 10, key="order-881-attempt")
assert careful.balance == 10                     # exactly one charge, however many retries
```

In a real server the check and the insert must be atomic (a unique constraint in the database, or a lock), or two concurrent retries could both pass the check. That is the check-then-act race from [Threads, processes and shared state](./threads-and-processes).

This is where the phrase **delivery semantics** comes from. Without retries you get *at-most-once* execution: possibly zero. With retries you get *at-least-once*: possibly two. *Exactly-once* execution cannot be guaranteed by the network. What you can build is at-least-once delivery plus idempotent processing, which has the same effect.

### Other things a production API needs

- **Pagination.** Never return an unbounded list. Return a page and a cursor for the next one.
- **Versioning.** Evolve by adding. When a breaking change is unavoidable, run both versions side by side (`/v1`, `/v2`, or a new protobuf package) until clients have moved.
- **Rate limiting and load shedding.** Reject excess work early with a clear signal (429, `RESOURCE_EXHAUSTED`) instead of collapsing.
- **Authentication and authorization** on every call. See [Security fundamentals](../software-engineering/security-fundamentals) for the principles.
- **Observability.** A request ID or trace ID passed through every hop, so one user action can be followed across services when [debugging](../software-engineering/debugging).

## Common traps

- **Treating a remote call like a local one.** Calling a service inside a loop, once per item, is the network version of an accidentally quadratic algorithm. Batch.
- **No timeout.** The default in many client libraries is to wait forever.
- **Retrying non-idempotent operations** without an idempotency key.
- **Retrying without backoff and jitter,** or at every layer of the stack.
- **Timeouts longer than the caller's.** If the caller gives up after 1 second and the callee keeps working for 30, the work is wasted and the capacity is gone.
- **Reusing or renumbering protobuf tags.** Old and new binaries silently misread each other's data.
- **Breaking JSON consumers** by renaming or removing fields, or changing a field's type. Add, do not change.
- **Returning 200 with an error in the body.** Monitoring, retries and caches all read the status code.
- **Assuming "the request failed" means "nothing happened".**

## Explain it simply

An RPC is asking a colleague in another building to do something for you by letter, while pretending you just called a function. The letter needs an agreed format, and that is what protocol buffers are: a strict form with numbered boxes, compact and unambiguous. REST is a different convention, where every thing has an address and you can only read it, replace it, add to it or delete it. Either way, the hard part is that letters get lost. If no reply comes, you cannot know whether your colleague never got the request or did the job and the answer went missing. So you set a time limit, you ask again a little later each time, and you put a reference number on the request so that if it arrives twice the job is only done once.

## Practice questions

1. List the steps that happen between a caller invoking a stub and receiving the result.
2. Name three ways a remote call differs from a local call.
3. A client times out waiting for a response. What are the three possible states of the server-side operation, and why does this matter?
4. What is an idempotency key and how does the server use it? What concurrency bug must the implementation avoid?
5. Why do retries need exponential backoff, and why jitter on top of that?
6. Encode the integer 300 as a varint. Then give the bytes of a protobuf message whose field 2 is the integer 300.
7. Which protobuf schema changes are safe, and which break compatibility?
8. Compare REST and gRPC on contract, payload, streaming and browser support. When would you pick each?
9. A request arrives with 800 ms left on its deadline. The handler makes two sequential downstream calls. How should timeouts be set?
10. Why is "exactly-once delivery" not something a network can offer, and what is used instead?

::: details Answers
1. The stub serializes the method and arguments, the bytes are sent over the transport, the server deserializes them and dispatches to the real function, the result is serialized and sent back, and the stub deserializes it and returns it (or raises an error).
2. It is orders of magnitude slower and more variable. It can fail partially: the network or callee can fail while the caller survives, leaving the outcome unknown. Arguments are copied and serialized, with no shared memory. Caller and callee are deployed separately, so versions can differ.
3. The request never arrived, the server failed part-way through, or the server completed and the reply was lost. The client cannot distinguish them, so it cannot know whether retrying will repeat a completed operation.
4. A unique identifier for one logical operation, generated by the client and sent with every attempt. The server stores the outcome under the key and returns the stored outcome for any repeat instead of re-executing. The lookup and the insert must be atomic, or two simultaneous retries can both find no record and both execute.
5. Backoff gives an overloaded server progressively more time to recover instead of adding load. Jitter spreads retries out in time. Without it, clients that failed together retry at the same instants and produce repeated synchronized spikes.
6. 300 is `100101100` in binary. Low seven bits `0101100` with the continuation bit set give `0xAC`. The remaining bits `10` give `0x02`. So `AC 02`. The key for field 2, wire type 0 is `(2 << 3) | 0 = 0x10`, so the message is `10 AC 02`.
7. Safe: adding new fields with new tag numbers, renaming fields, removing a field if its tag is reserved and never reused. Breaking: reusing or changing a tag number, changing a field to an incompatible type.
8. REST: optional contract, JSON text, limited streaming, works natively in browsers and with every HTTP tool and cache. gRPC: mandatory schema with generated code, compact binary, streaming in both directions, needs a proxy for browsers. REST suits public and browser-facing APIs. gRPC suits internal service-to-service calls where performance and strict contracts matter.
9. Propagate the deadline. The first call gets at most the remaining budget (a little under 800 ms, or a smaller per-call cap). The second gets whatever remains after the first returns. If the budget is exhausted, fail immediately instead of calling. Neither downstream timeout should exceed the time the original caller is still willing to wait.
10. A sender that hears no acknowledgment cannot know whether the message was processed, so it must either risk not delivering (at-most-once) or resend and risk a duplicate (at-least-once). The practical solution is at-least-once delivery combined with idempotent processing, which gives the effect of exactly-once.
:::

## Further reading

- [Protocol Buffers documentation: Encoding](https://protobuf.dev/programming-guides/encoding/) and [Language Guide (proto 3)](https://protobuf.dev/programming-guides/proto3/).
- [gRPC documentation: Core concepts, architecture and lifecycle](https://grpc.io/docs/what-is-grpc/core-concepts/) and [Deadlines](https://grpc.io/docs/guides/deadlines/).
- [JSON-RPC 2.0 Specification](https://www.jsonrpc.org/specification).
- Roy Fielding, [Architectural Styles and the Design of Network-based Software Architectures](https://ics.uci.edu/~fielding/pubs/dissertation/top.htm), chapter 5. The dissertation that defined REST.
- Andrew Birrell and Bruce Nelson, "Implementing Remote Procedure Calls", ACM Transactions on Computer Systems, 1984. The original RPC paper.
- Marc Brooker, [Exponential Backoff And Jitter](https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/), AWS Architecture Blog.
- Betsy Beyer and others (editors), [Site Reliability Engineering](https://sre.google/sre-book/table-of-contents/), free online. Chapters "Handling Overload" and "Addressing Cascading Failures".
