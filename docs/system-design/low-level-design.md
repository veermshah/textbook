---
title: "Low-level and object-oriented design"
description: "How to design classes for a concrete problem: a six-step method, SOLID with examples, the patterns that matter, and six worked designs in Python."
seoTitle: "Low-level design: SOLID, patterns, parking lot, LRU"
---

# Low-level and object-oriented design

**Low-level design** (also called object-oriented design) turns a small, concrete problem such as "a parking lot" or "an LRU cache" into classes, their responsibilities, the methods they expose and the rules they keep. This chapter gives a method for doing it, explains SOLID and the useful design patterns with working code, and then works through six designs end to end in Python.

## Where this fits

[Software engineering and object-oriented design](../systems-and-theory/software-engineering#object-oriented-design) introduced the vocabulary: encapsulation, coupling and cohesion, composition over inheritance, a one-line summary of SOLID, [UML class and sequence diagrams](../systems-and-theory/software-engineering#uml-in-brief), and the [strategy](../systems-and-theory/software-engineering#strategy) and [observer](../systems-and-theory/software-engineering#observer) patterns. This chapter puts that vocabulary to work on whole problems.

High-level design ([the design method](./interview-framework), [worked designs](./worked-designs), [more worked designs](./more-worked-designs)) draws boxes for services, databases and queues. Low-level design zooms into one box and decides what code goes inside it:

| | High-level design | Low-level design |
|---|---|---|
| Unit | Services, stores, queues | Classes, interfaces, methods |
| Typical question | Which database, and how is it partitioned? | Which object owns this rule, and what does it expose? |
| Main risks | Bottlenecks, data loss, outages | Tangled code, bugs at boundaries, races |
| Output | An architecture diagram | A class diagram and working code |

The two meet constantly. The [rate limiter case study](./worked-designs#case-study-4-a-rate-limiter) chose a shared store and an algorithm; somebody still has to write the limiter class with a clean interface, an injectable clock and correct locking. That class is designed below.

## A method for low-level design

A low-level design problem arrives as a sentence, "design a parking lot", with almost everything left unsaid. The same discipline as high-level design applies: understand before you build. Six steps, in order:

<figure>
<svg viewBox="0 0 360 190" width="360" role="img" aria-label="Six steps of low-level design in two rows: requirements, entities, relationships; then interfaces, patterns, extensibility">
  <defs><marker id="ah-lld-method" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="30" width="104" height="44" rx="4"/>
    <rect x="128" y="30" width="104" height="44" rx="4"/>
    <rect x="246" y="30" width="104" height="44" rx="4"/>
    <rect x="10" y="130" width="104" height="44" rx="4"/>
    <rect x="128" y="130" width="104" height="44" rx="4"/>
    <rect x="246" y="130" width="104" height="44" rx="4"/>
    <path d="M114 52 L126 52" marker-end="url(#ah-lld-method)"/>
    <path d="M232 52 L244 52" marker-end="url(#ah-lld-method)"/>
    <path d="M298 74 L62 128" marker-end="url(#ah-lld-method)"/>
    <path d="M114 152 L126 152" marker-end="url(#ah-lld-method)"/>
    <path d="M232 152 L244 152" marker-end="url(#ah-lld-method)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="62" y="49" font-weight="600">1 Use cases</text>
    <text x="62" y="65" font-size="12">requirements</text>
    <text x="180" y="49" font-weight="600">2 Entities</text>
    <text x="180" y="65" font-size="12">the nouns</text>
    <text x="298" y="49" font-weight="600">3 Relations</text>
    <text x="298" y="65" font-size="12">has-a, is-a</text>
    <text x="62" y="149" font-weight="600">4 Interfaces</text>
    <text x="62" y="165" font-size="12">the verbs</text>
    <text x="180" y="149" font-weight="600">5 Patterns</text>
    <text x="180" y="165" font-size="12">where it varies</text>
    <text x="298" y="149" font-weight="600">6 Extend</text>
    <text x="298" y="165" font-size="12">what will change</text>
    <text x="10" y="18" font-size="12" text-anchor="start">From a vague prompt to classes and methods</text>
  </g>
</svg>
<figcaption>The low-level design method. The first three steps are about understanding the domain, the last three about code that will survive the next requirement.</figcaption>
</figure>

1. **Requirements and use cases.** Ask what the system must do, phrased as actions by actors: "a driver parks a car", "a driver pays and leaves", "the attendant checks how many spots are free". Ask about scale only where it changes the code (one level or many? one entrance or several, at the same time?). Say what is out of scope.
2. **Entities.** Underline the nouns: lot, level, spot, vehicle, ticket, payment. Each candidate becomes a class, an enum, a plain value, or nothing. A noun with no behavior and no identity (a color, a size) is usually an enum or a field, not a class.
3. **Relationships.** For each pair: does one **own** the other (a level owns its spots; composition), merely **refer** to it (a ticket refers to a spot; association), or **is** it a kind of the other (inheritance, used sparingly)? Note the multiplicities: one lot has many levels.
4. **Interfaces.** Underline the verbs. Each use case becomes a method on the object that owns the data it needs: `park(vehicle) -> Ticket`, `leave(ticket_id) -> fee`. Decide inputs, outputs and errors. The public surface should be small; everything else is private.
5. **Patterns.** Look for what **varies**. The fee rule varies by lot and by season: put it behind an interface (strategy). Displays must update when spots change: let them subscribe (observer). The lot behaves differently when full: maybe a state. Patterns are answers to "this part will change", not decorations.
6. **Extensibility, concurrency and failure.** Walk through likely changes (electric-vehicle charging spots, reservations, monthly passes) and check each needs new code rather than edits to working code. Ask which data is shared between threads and protect it. Ask what each method does on bad input.

Then write the code, with tests that exercise every use case. A design is not finished until it runs.

## SOLID with concrete examples

SOLID is five guidelines for keeping classes easy to change. Each one is easiest to understand as the fix for a specific pain.

### S: single responsibility

**A class should have one reason to change.** "Reason" means a person or a requirement that can ask for a change. An `Invoice` class that computes totals, formats a printable page and sends email changes when tax rules change, when the design team restyles the page, and when the company switches email providers. Three unrelated groups edit the same file, and a change to the email code can break totals.

Split it along those lines: the invoice knows its lines and total; a renderer formats it; a mailer delivers whatever text it is given.

```python
import math
from dataclasses import dataclass, field


@dataclass
class Invoice:
    customer: str
    lines: list = field(default_factory=list)        # (description, cents)

    def total(self):
        return sum(cents for _, cents in self.lines)


def render_invoice_text(invoice):
    rows = [f"{desc:<12}{cents / 100:>8.2f}" for desc, cents in invoice.lines]
    return "\n".join([f"Invoice for {invoice.customer}", *rows, f"{'Total':<12}{invoice.total() / 100:>8.2f}"])


class InvoiceMailer:
    def __init__(self, send):            # send(to, body): an SMTP client in production
        self.send = send

    def mail(self, invoice, to):
        self.send(to, render_invoice_text(invoice))


def test_single_responsibility():
    invoice = Invoice("Ada", [("Widget", 1250), ("Gadget", 750)])
    assert invoice.total() == 2000
    outbox = []
    InvoiceMailer(lambda to, body: outbox.append((to, body))).mail(invoice, "ada@example.com")
    assert outbox[0][1].splitlines()[-1] == "Total          20.00"
```

The test shows the payoff: the mailer is checked without any email server, because sending is a parameter.

### O: open for extension, closed for modification

**Add behavior by adding code, not by editing code that works.** A `shipping_cost` function built as an `if`/`elif` chain over methods must be edited, and retested, every time a method is added. A registry lets each method register itself, so a new one is a new function and nothing else changes.

```python
SHIPPING_RULES = {}


def shipping_rule(name):
    def register(fn):
        SHIPPING_RULES[name] = fn
        return fn
    return register


@shipping_rule("standard")
def standard_shipping(weight_kg):
    return 500 + 100 * math.ceil(weight_kg)


@shipping_rule("express")
def express_shipping(weight_kg):
    return 1500 + 200 * math.ceil(weight_kg)


def shipping_cost(method, weight_kg):
    if method not in SHIPPING_RULES:
        raise ValueError(f"unknown shipping method {method!r}")
    return SHIPPING_RULES[method](weight_kg)


def test_open_closed():
    assert shipping_cost("standard", 2.2) == 800
    assert shipping_cost("express", 1.0) == 1700

    @shipping_rule("pickup")                     # a new method: no existing code edited
    def pickup(weight_kg):
        return 0

    assert shipping_cost("pickup", 30) == 0
```

### L: Liskov substitution

**A subclass must work anywhere its base class works.** Code written against `Account` is entitled to rely on what `Account` promises. If a subclass quietly changes the promise, that code breaks even though it never mentioned the subclass.

```python
class Account:
    def __init__(self, balance):
        self.balance = balance

    def withdraw(self, amount):
        """Promise: if amount <= balance, the withdrawal succeeds."""
        if amount > self.balance:
            raise ValueError("insufficient funds")
        self.balance -= amount


class FixedTermDeposit(Account):                 # breaks the promise
    def withdraw(self, amount):
        raise PermissionError("locked until maturity")


def pay_rent(account, rent):
    if account.balance >= rent:                  # relies on Account's promise
        account.withdraw(rent)
        return True
    return False


def test_liskov_violation():
    assert pay_rent(Account(1000), 800)
    try:
        pay_rent(FixedTermDeposit(1000), 800)
        assert False, "should have raised"
    except PermissionError:
        pass                                     # code written for Account just broke
```

A fixed-term deposit **is** an account in everyday language, but it does not **behave** like this `Account`. The fix is to model the capability honestly: a base class with what every account can do (report a balance), and a separate `WithdrawableAccount` for the ones that can pay rent. The rule of thumb: a subclass may accept more and promise more than its parent, never accept less or promise less.

### I: interface segregation

**Depend on the smallest interface that does the job.** A function that only reads from storage should not require an object that can also write, delete and list. Small interfaces make fakes trivial and make it obvious from the signature what a function can do. Python's `typing.Protocol` describes an interface by its methods, and any class with those methods satisfies it without inheriting anything.

```python
import hashlib
from typing import Protocol, runtime_checkable


@runtime_checkable
class Reader(Protocol):
    def read(self, key: str) -> bytes: ...


@runtime_checkable
class Writer(Protocol):
    def write(self, key: str, data: bytes) -> None: ...


def fingerprint(store: Reader, keys):
    """Needs only reading, so it asks only for a Reader."""
    digest = hashlib.sha256()
    for key in sorted(keys):
        digest.update(store.read(key))
    return digest.hexdigest()[:12]


class ReadOnlySnapshot:
    def __init__(self, files):
        self.files = dict(files)

    def read(self, key):
        return self.files[key]


def test_interface_segregation():
    snapshot = ReadOnlySnapshot({"a": b"1", "b": b"2"})
    assert isinstance(snapshot, Reader) and not isinstance(snapshot, Writer)
    assert fingerprint(snapshot, ["b", "a"]) == fingerprint(snapshot, ["a", "b"])
```

### D: dependency inversion

**High-level policy should depend on abstractions, not on concrete details.** A `Checkout` that constructs a specific payment client inside itself cannot be tested without that provider, and cannot switch providers without being edited. Instead it declares what it needs (something with `charge`) and receives it from outside. This handing-in is called **dependency injection**, and it is the single most useful habit in this chapter: clocks, random number generators, network clients and stores should all arrive as parameters.

```python
class PaymentGateway(Protocol):
    def charge(self, customer: str, cents: int) -> str: ...


class Checkout:
    def __init__(self, gateway: PaymentGateway):
        self.gateway = gateway

    def place_order(self, customer, cart_cents):
        if cart_cents <= 0:
            raise ValueError("empty cart")
        return {"customer": customer, "charge_id": self.gateway.charge(customer, cart_cents)}


class FakeGateway:
    def __init__(self):
        self.charges = []

    def charge(self, customer, cents):
        self.charges.append((customer, cents))
        return f"fake-{len(self.charges)}"


def test_dependency_inversion():
    gateway = FakeGateway()
    order = Checkout(gateway).place_order("ada", 2500)
    assert order == {"customer": "ada", "charge_id": "fake-1"}
    assert gateway.charges == [("ada", 2500)]
```

SOLID is a set of tendencies, not laws. Applied everywhere, it produces a fog of one-method classes and interfaces with a single implementation. Apply each principle where change is actually expected, which is exactly what step 6 of the method asks you to predict.

## The patterns that actually come up

[Strategy](../systems-and-theory/software-engineering#strategy) (swap an algorithm behind an interface) and [observer](../systems-and-theory/software-engineering#observer) (notify subscribers of changes) are covered with code in the software engineering chapter, and both appear in the worked designs below: fee policies and dispatch rules are strategies, and eviction callbacks are observers. Five more cover most of what low-level problems need.

### Factory

**Problem:** code must create one of several related classes chosen at run time, often from configuration, and should not be littered with `if kind == ...` decisions. **Solution:** one function (or class method) maps a description to the right constructor. Callers depend only on the factory and the shared interface.

```python
class EmailChannel:
    def __init__(self, sender="noreply@example.com"):
        self.sender = sender

    def send(self, user, text):
        return f"email from {self.sender} to {user}: {text}"


class SmsChannel:
    def __init__(self, max_length=160):
        self.max_length = max_length

    def send(self, user, text):
        return f"sms to {user}: {text[:self.max_length]}"


CHANNEL_TYPES = {"email": EmailChannel, "sms": SmsChannel}


def make_channel(config):
    kind = config.get("kind")
    if kind not in CHANNEL_TYPES:
        raise ValueError(f"unknown channel {kind!r}")
    return CHANNEL_TYPES[kind](**config.get("options", {}))


def test_factory():
    sms = make_channel({"kind": "sms", "options": {"max_length": 5}})
    assert sms.send("ada", "hello world") == "sms to ada: hello"
    assert make_channel({"kind": "email"}).send("ada", "hi").startswith("email from noreply")
```

### State

**Problem:** an object behaves differently depending on its mode, and every method grows the same `if self.mode == ...` chain. **Solution:** make each mode an object with the same methods; the main object delegates to its current state, and each state decides what the next state is. A turnstile is the classic example: a coin unlocks it, a push locks it again.

```python
class Locked:
    def coin(self, turnstile):
        turnstile.actions.append("unlock")
        return Unlocked()

    def push(self, turnstile):
        turnstile.actions.append("blocked")
        return self


class Unlocked:
    def coin(self, turnstile):
        turnstile.actions.append("refund")
        return self

    def push(self, turnstile):
        turnstile.actions.append("lock")
        return Locked()


class Turnstile:
    def __init__(self):
        self.state, self.actions = Locked(), []

    def coin(self):
        self.state = self.state.coin(self)

    def push(self):
        self.state = self.state.push(self)


# The same machine as data: (state, event) -> (next state, action).
TURNSTILE_TABLE = {
    ("locked", "coin"): ("unlocked", "unlock"), ("locked", "push"): ("locked", "blocked"),
    ("unlocked", "coin"): ("unlocked", "refund"), ("unlocked", "push"): ("locked", "lock"),
}


def run_turnstile_table(events):
    state, actions = "locked", []
    for event in events:
        state, action = TURNSTILE_TABLE[(state, event)]
        actions.append(action)
    return actions


def test_state_pattern_and_table_agree():
    events = ["push", "coin", "coin", "push", "push"]
    t = Turnstile()
    for e in events:
        getattr(t, e)()
    assert t.actions == run_turnstile_table(events) == ["blocked", "unlock", "refund", "lock", "blocked"]
```

Both versions are the same state machine. The table is shorter and easy to check for completeness (every state and event pair has a row). The classes win when each state carries real behavior or data of its own. Either way, the design step that matters is writing down the states and transitions first, as the elevator design below does.

### Decorator

**Problem:** add behavior (retries, caching, logging, timing) to an object without changing it and without a subclass for every combination. **Solution:** a wrapper with the **same interface** that holds the original and adds its behavior around each call. Wrappers stack in any order.

```python
class RetryingFetcher:
    def __init__(self, inner, attempts=3):
        self.inner, self.attempts = inner, attempts

    def fetch(self, url):
        for attempt in range(self.attempts):
            try:
                return self.inner.fetch(url)
            except ConnectionError:
                if attempt == self.attempts - 1:
                    raise


class CachingFetcher:
    def __init__(self, inner):
        self.inner, self.cache = inner, {}

    def fetch(self, url):
        if url not in self.cache:
            self.cache[url] = self.inner.fetch(url)
        return self.cache[url]


class FlakyFetcher:
    def __init__(self):
        self.calls = 0

    def fetch(self, url):
        self.calls += 1
        if self.calls == 1:
            raise ConnectionError("first call fails")
        return f"<html>{url}</html>"


def test_decorators_stack():
    flaky = FlakyFetcher()
    fetcher = CachingFetcher(RetryingFetcher(flaky))
    assert fetcher.fetch("/a") == "<html>/a</html>"      # retried once inside
    assert fetcher.fetch("/a") == "<html>/a</html>"      # served from cache
    assert flaky.calls == 2
```

Python's `@decorator` syntax applies the same idea to functions, and `functools.lru_cache` is a caching decorator in the standard library.

### Builder

**Problem:** an object needs many optional parts, some combinations are invalid, and a constructor with ten parameters is unreadable. **Solution:** a builder collects the parts step by step through readable method calls, then `build()` validates the whole and produces the result. A query builder is a natural example, and it shows a security point: values go in as parameters, never pasted into SQL text, and identifiers (which cannot be parameters) are checked against a strict pattern.

```python
import re
import sqlite3

IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


class QueryBuilder:
    def __init__(self, table):
        self._table = self._identifier(table)
        self._columns, self._where, self._params = ["*"], [], []
        self._order, self._limit = None, None

    @staticmethod
    def _identifier(name):
        if not IDENTIFIER.match(name):
            raise ValueError(f"bad identifier {name!r}")
        return name

    def select(self, *columns):
        self._columns = [self._identifier(c) for c in columns]
        return self

    def where(self, column, op, value):
        if op not in {"=", "!=", "<", "<=", ">", ">="}:
            raise ValueError(f"bad operator {op!r}")
        self._where.append(f"{self._identifier(column)} {op} ?")
        self._params.append(value)
        return self

    def order_by(self, column, descending=False):
        self._order = f"{self._identifier(column)} {'DESC' if descending else 'ASC'}"
        return self

    def limit(self, n):
        if n < 1:
            raise ValueError("limit must be positive")
        self._limit = n
        return self

    def build(self):
        sql = f"SELECT {', '.join(self._columns)} FROM {self._table}"
        if self._where:
            sql += " WHERE " + " AND ".join(self._where)
        if self._order:
            sql += f" ORDER BY {self._order}"
        if self._limit:
            sql += f" LIMIT {self._limit}"
        return sql, tuple(self._params)


def test_builder_produces_safe_runnable_sql():
    sql, params = (QueryBuilder("orders").select("id", "total")
                   .where("total", ">=", 100).where("status", "=", "paid")
                   .order_by("total", descending=True).limit(2).build())
    assert sql == "SELECT id, total FROM orders WHERE total >= ? AND status = ? ORDER BY total DESC LIMIT 2"
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE orders (id INTEGER, total INTEGER, status TEXT)")
    db.executemany("INSERT INTO orders VALUES (?, ?, ?)",
                   [(1, 50, "paid"), (2, 300, "paid"), (3, 200, "paid"), (4, 999, "void"), (5, 150, "paid")])
    assert db.execute(sql, params).fetchall() == [(2, 300), (3, 200)]
    try:
        QueryBuilder("orders").where("total; DROP TABLE orders", "=", 1)
        assert False
    except ValueError:
        pass
```

### Singleton, and why to avoid it

A **singleton** guarantees exactly one instance of a class and gives global access to it. It is the most recognized pattern and the one most often regretted, because a singleton is a global variable in disguise:

- Any code anywhere can read and change it, so the dependencies between modules no longer show in their signatures.
- Tests leak into each other: state set by one test is still there in the next.
- "There will only ever be one" is a prediction that breaks often: a second database, a per-tenant configuration, a test with two instances side by side.

```python
class SettingsSingleton:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.values = {}
        return cls._instance


def test_singleton_shares_hidden_state():
    SettingsSingleton().values["debug"] = True        # set in one place...
    assert SettingsSingleton().values["debug"] is True  # ...silently visible everywhere
    SettingsSingleton._instance = None                # tests must remember to reset it


class Settings:                                       # the alternative: an ordinary class
    def __init__(self, **values):
        self.values = values


def make_app(settings):                               # the dependency is visible and replaceable
    return {"debug": settings.values.get("debug", False)}


def test_explicit_dependency():
    assert make_app(Settings(debug=True)) == {"debug": True}
    assert make_app(Settings()) == {"debug": False}   # two configurations, side by side
```

The better habit is to **create one instance at startup and pass it to whoever needs it**. If something truly must be process-wide (a logger, a connection pool), a module-level object is Python's natural form of it, since a module is imported once; keep it free of mutable business state.

## Worked design: an LRU cache class

The data structure (a hash map plus a doubly linked list, giving $O(1)$ `get` and `put`) is derived in [Linked lists](../dsa/linked-lists#doubly-linked-lists-and-the-lru-cache). Here the question is different: what does it take to turn that structure into a class other people can safely use?

**Requirements.** A fixed-capacity map. `get(key)` returns the value and marks it most recently used; `put(key, value)` inserts or updates and evicts the least recently used entry when over capacity. Both $O(1)$. Callers may want to know when something is evicted (to write it back somewhere). It will be used from several threads.

**Interface decisions.**

- `get(key, default=None)`: a missing key returns `default` instead of raising, because a miss is normal for a cache. Taking a `default` avoids the ambiguity of a stored value that is itself `None`.
- `key in cache` checks membership **without** counting as a use, since looking is not using.
- `on_evict(key, value)` is an optional callback: the observer pattern, so the cache does not need to know who cares.
- Hit and miss counters, because the first question anyone asks about a cache is its hit rate.

**Invariants** the class must keep, which the tests check: the map and the list hold exactly the same keys; the list is correctly linked in both directions; the size never exceeds capacity.

```python
import random
import threading


class _Node:
    __slots__ = ("key", "value", "prev", "next")

    def __init__(self, key=None, value=None):
        self.key, self.value, self.prev, self.next = key, value, None, None


class LRUCache:
    """A fixed-capacity map that evicts the least recently used entry. get and put are O(1)."""

    def __init__(self, capacity, on_evict=None):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity, self.on_evict = capacity, on_evict
        self._map = {}
        self._head, self._tail = _Node(), _Node()      # sentinels: head.next is least recent
        self._head.next, self._tail.prev = self._tail, self._head
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    def _unlink(self, node):
        node.prev.next, node.next.prev = node.next, node.prev

    def _push_back(self, node):                        # make it the most recent
        node.prev, node.next = self._tail.prev, self._tail
        self._tail.prev.next = node
        self._tail.prev = node

    def get(self, key, default=None):
        with self._lock:
            node = self._map.get(key)
            if node is None:
                self.misses += 1
                return default
            self.hits += 1
            self._unlink(node)
            self._push_back(node)
            return node.value

    def put(self, key, value):
        evicted = None
        with self._lock:
            node = self._map.get(key)
            if node is not None:
                node.value = value
                self._unlink(node)
                self._push_back(node)
                return
            node = self._map[key] = _Node(key, value)
            self._push_back(node)
            if len(self._map) > self.capacity:
                oldest = self._head.next
                self._unlink(oldest)
                del self._map[oldest.key]
                evicted = (oldest.key, oldest.value)
        if evicted and self.on_evict:                  # outside the lock: the callback may call us
            self.on_evict(*evicted)

    def __contains__(self, key):
        with self._lock:
            return key in self._map

    def __len__(self):
        with self._lock:
            return len(self._map)

    def keys_by_recency(self):
        with self._lock:
            keys, node = [], self._head.next
            while node is not self._tail:
                keys.append(node.key)
                node = node.next
            return keys

    def check_invariants(self):
        with self._lock:
            forward, node = [], self._head.next
            while node is not self._tail:
                assert node.next.prev is node, "broken back link"
                forward.append(node.key)
                node = node.next
            assert len(forward) == len(set(forward)) == len(self._map) <= self.capacity
            assert set(forward) == set(self._map)
```

The lock makes each method atomic, which matters because `get` changes the list: two threads interleaving inside `_unlink` and `_push_back` would corrupt the links. One lock around everything is the simplest correct choice; a cache under heavy contention would be split into several independent shards by key hash, each with its own lock. The eviction callback runs after the lock is released, so a callback that calls back into the cache cannot deadlock.

The standard library already has the structure: `collections.OrderedDict` keeps insertion order and can move a key to the end in $O(1)$. It makes a compact reference implementation to test against.

```python
from collections import OrderedDict


class LRUByOrderedDict:
    def __init__(self, capacity):
        self.capacity, self.data = capacity, OrderedDict()

    def get(self, key, default=None):
        if key not in self.data:
            return default
        self.data.move_to_end(key)
        return self.data[key]

    def put(self, key, value):
        self.data[key] = value
        self.data.move_to_end(key)
        if len(self.data) > self.capacity:
            self.data.popitem(last=False)


def test_lru_basic_and_eviction_callback():
    evicted = []
    cache = LRUCache(2, on_evict=lambda k, v: evicted.append(k))
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1                       # "a" becomes most recent
    cache.put("c", 3)                                # evicts "b"
    assert evicted == ["b"] and "b" not in cache
    assert cache.get("b", "missing") == "missing"
    assert "a" in cache and cache.keys_by_recency() == ["a", "c"]
    assert (cache.hits, cache.misses) == (1, 1)


def test_lru_matches_reference_on_random_operations():
    rng = random.Random(5)
    ours, reference = LRUCache(8), LRUByOrderedDict(8)
    for _ in range(3000):
        key = rng.randrange(20)
        if rng.random() < 0.5:
            assert ours.get(key) == reference.get(key)
        else:
            ours.put(key, key * 10)
            reference.put(key, key * 10)
    assert ours.keys_by_recency() == list(reference.data)
    ours.check_invariants()


def test_lru_survives_concurrent_use():
    cache = LRUCache(50)

    def worker(seed):
        rng = random.Random(seed)
        for _ in range(2000):
            key = rng.randrange(100)
            if rng.random() < 0.5:
                cache.get(key)
            else:
                cache.put(key, seed)

    threads = [threading.Thread(target=worker, args=(s,)) for s in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    cache.check_invariants()
    assert len(cache) == 50
```

The random comparison against a reference is worth copying as a technique: when a fast implementation and an obviously correct slow one must agree on thousands of random operations, most bugs have nowhere to hide. [Testing strategy and verification](../software-engineering/testing-and-verification) covers this property-based style in depth.

## Worked design: a parking lot

**Requirements.** A lot has several levels. Spots come in three sizes: motorcycle, compact and large. A vehicle fits any spot at least its size, and should get the smallest spot that fits (so large spots stay free for large vehicles). Entering issues a ticket; leaving returns the fee, computed by a pricing rule that differs between lots. Staff can see how many spots of each size are free. Two entrance gates operate at the same time. Out of scope: payment processing, reservations.

**Entities and relationships** (step 2 and 3), as a class diagram:

<figure>
<svg viewBox="0 0 360 300" width="360" role="img" aria-label="Class diagram of the parking lot: ParkingLot has many Levels, each Level has many Spots; a Ticket refers to one Spot and one Vehicle; ParkingLot uses a FeePolicy interface implemented by HourlyFee and FlatDailyFee">
  <defs>
    <marker id="pl-tri" markerWidth="12" markerHeight="12" refX="11" refY="6" orient="auto"><path d="M0 0 L11 6 L0 12 z" fill="none" stroke="currentColor"/></marker>
    <marker id="pl-dia" markerWidth="14" markerHeight="10" refX="1" refY="5" orient="auto"><path d="M1 5 L7 1 L13 5 L7 9 z" fill="currentColor"/></marker>
    <marker id="pl-open" markerWidth="10" markerHeight="10" refX="9" refY="5" orient="auto"><path d="M0 0 L9 5 L0 10" fill="none" stroke="currentColor"/></marker>
  </defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="10" width="120" height="58"/><path d="M10 32 h120"/>
    <rect x="10" y="118" width="120" height="58"/><path d="M10 140 h120"/>
    <rect x="10" y="226" width="120" height="58"/><path d="M10 248 h120"/>
    <rect x="200" y="10" width="150" height="58"/><path d="M200 46 h150"/>
    <rect x="200" y="118" width="70" height="34"/><rect x="280" y="118" width="70" height="34"/>
    <rect x="200" y="226" width="150" height="58"/><path d="M200 248 h150"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.2">
    <path d="M70 69 L70 116" marker-start="url(#pl-dia)"/>
    <path d="M70 177 L70 224" marker-start="url(#pl-dia)"/>
    <path d="M130 30 L198 30" marker-end="url(#pl-open)"/>
    <path d="M235 118 L260 70" stroke-dasharray="5 3" marker-end="url(#pl-tri)"/>
    <path d="M315 118 L290 70" stroke-dasharray="5 3" marker-end="url(#pl-tri)"/>
    <path d="M200 255 L132 255" marker-end="url(#pl-open)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="70" y="26" font-weight="600">ParkingLot</text><text x="70" y="54" font-size="12">park(), leave()</text>
    <text x="70" y="134" font-weight="600">Level</text><text x="70" y="162" font-size="12">find_spot(size)</text>
    <text x="70" y="242" font-weight="600">Spot</text><text x="70" y="270" font-size="12">size, vehicle</text>
    <text x="275" y="25" font-size="12">«interface»</text><text x="275" y="40" font-weight="600">FeePolicy</text><text x="275" y="62" font-size="12">fee(minutes)</text>
    <text x="235" y="139" font-size="12">Hourly</text><text x="315" y="139" font-size="12">FlatDaily</text>
    <text x="275" y="242" font-weight="600">Ticket</text><text x="275" y="270" font-size="12">spot, plate, time</text>
    <text x="82" y="100" font-size="12" text-anchor="start">1 to many</text>
    <text x="82" y="208" font-size="12" text-anchor="start">1 to many</text>
    <text x="164" y="22" font-size="12">uses</text>
    <text x="166" y="246" font-size="12">refers to</text>
  </g>
</svg>
<figcaption>The parking lot as a UML class diagram. A filled diamond is composition (a level owns its spots), the open arrow is a dependency, and the dashed line with a hollow triangle means "implements". The lot depends on the FeePolicy interface, never on a concrete pricing rule.</figcaption>
</figure>

Two decisions are worth explaining:

- **Vehicle size is data, not a class hierarchy.** It is tempting to write `Car`, `Motorcycle` and `Truck` subclasses of `Vehicle`. But they would contain no behavior, only a size, and adding a vehicle type would mean a new class. An enum of sizes plus a `Vehicle` with a plate and a size captures everything the lot needs. Subclasses earn their place when behavior differs, not when a label differs.
- **The fee rule is a strategy.** Every lot prices differently and prices change, so `ParkingLot` depends on a `FeePolicy` interface with one method, `fee(minutes)`, and is handed a concrete policy. Changing the price structure never touches the lot.

Finding the smallest free spot quickly: each level keeps, for each size, a [heap](../dsa/heaps) of free spot numbers. Parking takes the smallest free spot of the smallest size that fits, $O(\log n)$; leaving pushes the spot back, $O(\log n)$.

```python
import heapq
import itertools
from enum import IntEnum


class Size(IntEnum):
    MOTORCYCLE = 1
    COMPACT = 2
    LARGE = 3


@dataclass(frozen=True)
class Vehicle:
    plate: str
    size: Size


@dataclass
class Spot:
    number: int
    level: str
    size: Size
    vehicle: Vehicle | None = None

    @property
    def spot_id(self):
        return f"{self.level}-{self.number}"


class Level:
    def __init__(self, name, sizes):
        self.name = name
        self.spots = [Spot(i, name, size) for i, size in enumerate(sizes)]
        self.free = {size: [] for size in Size}            # size -> heap of free spot numbers
        for spot in self.spots:
            heapq.heappush(self.free[spot.size], spot.number)

    def take_spot(self, size):
        """Best fit: the smallest size that fits, then the lowest-numbered spot."""
        for spot_size in Size:
            if spot_size >= size and self.free[spot_size]:
                return self.spots[heapq.heappop(self.free[spot_size])]
        return None

    def release(self, spot):
        heapq.heappush(self.free[spot.size], spot.number)


@dataclass(frozen=True)
class Ticket:
    ticket_id: int
    plate: str
    spot_id: str
    entered_at: float


class FeePolicy(Protocol):
    def fee(self, minutes: float) -> int: ...


class HourlyFee:
    """Each started hour costs `rate`; each day of 24 hours costs at most `daily_cap`."""

    def __init__(self, rate, daily_cap):
        self.rate, self.daily_cap = rate, daily_cap

    def fee(self, minutes):
        days, rest = divmod(math.ceil(minutes), 24 * 60)
        return days * self.daily_cap + min(math.ceil(rest / 60) * self.rate, self.daily_cap)


class FlatDailyFee:
    def __init__(self, per_day):
        self.per_day = per_day

    def fee(self, minutes):
        return max(1, math.ceil(minutes / (24 * 60))) * self.per_day


class LotFull(Exception):
    pass


class ParkingLot:
    def __init__(self, levels, fee_policy, clock):
        self.levels, self.fee_policy, self.clock = levels, fee_policy, clock
        self._ticket_ids = itertools.count(1)
        self._active = {}                    # ticket_id -> (ticket, spot, level)
        self._parked_plates = set()
        self._lock = threading.Lock()        # both gates share this state

    def park(self, vehicle):
        with self._lock:
            if vehicle.plate in self._parked_plates:
                raise ValueError(f"{vehicle.plate} is already parked")
            for level in self.levels:
                spot = level.take_spot(vehicle.size)
                if spot is not None:
                    break
            else:
                raise LotFull(f"no spot for size {vehicle.size.name}")
            spot.vehicle = vehicle
            ticket = Ticket(next(self._ticket_ids), vehicle.plate, spot.spot_id, self.clock())
            self._active[ticket.ticket_id] = (ticket, spot, level)
            self._parked_plates.add(vehicle.plate)
            return ticket

    def leave(self, ticket_id):
        with self._lock:
            if ticket_id not in self._active:
                raise KeyError(f"unknown or already used ticket {ticket_id}")
            ticket, spot, level = self._active.pop(ticket_id)
            spot.vehicle = None
            level.release(spot)
            self._parked_plates.discard(ticket.plate)
        return self.fee_policy.fee((self.clock() - ticket.entered_at) / 60)

    def availability(self):
        with self._lock:
            return {size.name: sum(len(level.free[size]) for level in self.levels) for size in Size}


def make_test_lot(clock, fee_policy=None):
    levels = [Level("L1", [Size.MOTORCYCLE, Size.COMPACT, Size.COMPACT, Size.LARGE]),
              Level("L2", [Size.COMPACT, Size.LARGE])]
    return ParkingLot(levels, fee_policy or HourlyFee(rate=300, daily_cap=2000), clock)


def test_best_fit_and_overflow_to_larger_spots():
    lot = make_test_lot(clock=lambda: 0)
    assert lot.park(Vehicle("M1", Size.MOTORCYCLE)).spot_id == "L1-0"
    assert lot.park(Vehicle("M2", Size.MOTORCYCLE)).spot_id == "L1-1"     # motorcycle spots full
    assert lot.park(Vehicle("T1", Size.LARGE)).spot_id == "L1-3"
    assert lot.availability() == {"MOTORCYCLE": 0, "COMPACT": 2, "LARGE": 1}
    try:
        lot.park(Vehicle("M1", Size.MOTORCYCLE))
        assert False
    except ValueError:
        pass                                                             # same plate twice


def test_fees_and_swapping_the_policy():
    now = {"t": 0}
    lot = make_test_lot(clock=lambda: now["t"])
    ticket = lot.park(Vehicle("C1", Size.COMPACT))
    now["t"] = 61 * 60
    assert lot.leave(ticket.ticket_id) == 600              # 61 minutes: two started hours
    for minutes, expected in [(10 * 60, 2000), (25 * 60, 2300)]:
        t = lot.park(Vehicle("C2", Size.COMPACT))
        now["t"] += minutes * 60
        assert lot.leave(t.ticket_id) == expected          # capped per day
    flat = make_test_lot(clock=lambda: now["t"], fee_policy=FlatDailyFee(1500))
    t = flat.park(Vehicle("C3", Size.COMPACT))
    now["t"] += 30 * 60
    assert flat.leave(t.ticket_id) == 1500                 # the lot class did not change


def test_two_gates_never_assign_one_spot_twice():
    levels = [Level(f"L{i}", [Size.COMPACT] * 30) for i in range(2)]
    lot = ParkingLot(levels, HourlyFee(300, 2000), clock=lambda: 0)
    tickets, full = [], []

    def gate(g):
        for i in range(5):
            try:
                tickets.append(lot.park(Vehicle(f"G{g}-{i}", Size.COMPACT)))
            except LotFull:
                full.append(g)

    threads = [threading.Thread(target=gate, args=(g,)) for g in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(tickets) == 60 and len(full) == 40
    assert len({t.spot_id for t in tickets}) == 60
```

**Extensibility check** (step 6). Electric-vehicle charging spots: add a `features` set to `Spot` and a requirement to `Vehicle`, and make `take_spot` filter on it; the lot, tickets and fees are untouched. Display boards on each floor: let `ParkingLot` accept observers and notify them after `park` and `leave`. Monthly passes: a `FeePolicy` that looks up the plate. Each change adds code in one place.

## Worked design: an elevator controller

**Requirements.** A building has several elevator cars. People press a hall button (a floor and a direction) or a car button (a destination floor). The controller assigns each hall call to a car and moves the cars. A car must never move with its doors open, should not reverse direction while it still has stops ahead, and should serve calls in a sensible order. Out of scope: weight limits, emergency modes, door sensors.

**States first.** Before writing any code, write the states of one car and what moves it between them:

<figure>
<svg viewBox="0 0 360 230" width="360" role="img" aria-label="State diagram of one elevator car: Idle goes to Moving when a request arrives; Moving goes to Doors open when it reaches a requested floor; Doors open goes back to Moving if requests remain or to Idle if none remain">
  <defs><marker id="ah-elev" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="90" width="90" height="40" rx="20"/>
    <rect x="210" y="20" width="90" height="40" rx="20"/>
    <rect x="210" y="160" width="90" height="40" rx="20"/>
    <path d="M100 100 L208 44" marker-end="url(#ah-elev)"/>
    <path d="M265 60 L265 158" marker-end="url(#ah-elev)"/>
    <path d="M245 158 L245 62" marker-end="url(#ah-elev)"/>
    <path d="M208 182 L102 122" marker-end="url(#ah-elev)"/>
    <path d="M300 34 C 334 20, 334 60, 302 50" marker-end="url(#ah-elev)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="55" y="114.5">Idle</text>
    <text x="255" y="44.5">Moving</text>
    <text x="255" y="184.5">Doors open</text>
    <text x="140" y="56" font-size="12">request</text>
    <text x="274" y="104" font-size="12" text-anchor="start">arrive at</text>
    <text x="274" y="120" font-size="12" text-anchor="start">a stop</text>
    <text x="236" y="104" font-size="12" text-anchor="end">more stops</text>
    <text x="130" y="180" font-size="12">no stops left</text>
    <text x="350" y="12" font-size="12" text-anchor="end">pass a floor</text>
  </g>
</svg>
<figcaption>One elevator car as a state machine. Writing the states down first makes the rules explicit: a car only moves with its doors closed, and only opens its doors at a floor someone asked for.</figcaption>
</figure>

**The scheduling rule** for one car is the **LOOK** algorithm, the same one disk schedulers use for disk heads: keep going in the current direction while there are stops ahead, then turn around. A car going up to floors 5 and 8 that receives a call to floor 2 finishes 5 and 8 first. That feels slow to the person on floor 2 but avoids the far worse behavior of a car bouncing between nearby requests forever while someone at the top waits.

**Assigning hall calls** across cars is a strategy with a cost function: how many floors must this car travel before it can stop at the caller's floor going the caller's way? An idle car's cost is its distance. A car already moving toward the caller in the caller's direction costs the distance. Any other car must first finish its run, so its cost is the distance to the far end of its run plus the distance back. Better policies exist (they weigh waiting times and load), which is exactly why the cost function is passed in rather than written into the dispatcher.

Simulation runs in discrete **ticks**: each call to `step()` moves a car one floor, or opens or closes its doors. A tick-based design is deterministic, so it can be tested exactly, and a real controller drives the same `step` from a timer.

```python
from enum import Enum


class CarState(Enum):
    IDLE = "idle"
    MOVING = "moving"
    DOORS_OPEN = "doors open"


class Car:
    def __init__(self, car_id, floor=0):
        self.car_id, self.floor = car_id, floor
        self.state, self.direction = CarState.IDLE, 0      # direction: +1 up, -1 down, 0 none
        self.stops = set()
        self.served = []                                    # floors where the doors opened, in order

    def add_stop(self, floor):
        self.stops.add(floor)

    def step(self):
        if self.state is CarState.DOORS_OPEN:               # doors close after one tick
            self.state = CarState.MOVING if self.stops else CarState.IDLE
            if not self.stops:
                self.direction = 0
            return
        if self.floor in self.stops:                        # arrived at a requested floor
            self.stops.discard(self.floor)
            self.served.append(self.floor)
            self.state = CarState.DOORS_OPEN
            return
        if not self.stops:
            self.state, self.direction = CarState.IDLE, 0
            return
        ahead = [s for s in self.stops if (s - self.floor) * self.direction > 0]
        if not ahead:                                       # LOOK: nothing further this way
            nearest = min(self.stops, key=lambda s: (abs(s - self.floor), s))
            self.direction = 1 if nearest > self.floor else -1
        self.state = CarState.MOVING
        self.floor += self.direction


def look_cost(car, floor, direction):
    """Floors the car travels before it can stop at `floor` heading `direction`."""
    if car.direction == 0:
        return abs(car.floor - floor)
    on_the_way = (floor - car.floor) * car.direction >= 0 and direction == car.direction
    if on_the_way:
        return abs(floor - car.floor)
    run = car.stops | {car.floor}
    far_end = max(run) if car.direction > 0 else min(run)
    return abs(far_end - car.floor) + abs(far_end - floor)


class Dispatcher:
    def __init__(self, cars, cost=look_cost):
        self.cars, self.cost = cars, cost

    def hall_call(self, floor, direction):
        car = min(self.cars, key=lambda c: (self.cost(c, floor, direction), c.car_id))
        car.add_stop(floor)
        return car.car_id

    def car_call(self, car_id, floor):
        self.cars[car_id].add_stop(floor)

    def step(self):
        for car in self.cars:
            car.step()


def test_look_order_with_a_call_arriving_mid_trip():
    car = Car(0, floor=0)
    for f in (5, 2, 8):
        car.add_stop(f)
    added = False
    for _ in range(100):
        car.step()
        if car.floor == 3 and not added:
            car.add_stop(1)                  # someone below calls while the car goes up
            added = True
        if car.state is CarState.IDLE:
            break
    assert car.served == [2, 5, 8, 1]        # no reversal until the upward stops are done


def test_doors_never_open_while_moving():
    car = Car(0, floor=4)
    for f in (0, 7, 3):
        car.add_stop(f)
    previous = (car.floor, car.state)
    for _ in range(60):
        car.step()
        if car.floor != previous[0]:
            assert previous[1] is not CarState.DOORS_OPEN and car.state is CarState.MOVING
            assert abs(car.floor - previous[0]) == 1
        previous = (car.floor, car.state)
    assert sorted(car.served) == [0, 3, 7]


def test_dispatcher_prefers_a_car_already_on_the_way():
    a, b = Car(0, floor=0), Car(1, floor=12)
    dispatcher = Dispatcher([a, b])
    dispatcher.car_call(1, 0)                # car B is heading down to the lobby
    dispatcher.step()
    dispatcher.step()                        # B is now at floor 10, going down; A idles at 0
    assert (b.floor, b.direction) == (10, -1)
    assert dispatcher.hall_call(9, -1) == 1  # B passes 9 going down: cost 1, A would need 9
    assert dispatcher.hall_call(1, +1) == 0  # B is going the wrong way: A is 1 floor away
```

The state names are not just documentation. Every rule in the requirements maps to one place in `step`: doors close before moving (the first branch), doors only open at requested floors (the second), no reversal while stops remain ahead (the `ahead` check). When someone asks "can a car ever move with its doors open?", the answer is found by reading one method, and the second test checks it.

## Worked design: a rate limiter class

The algorithms are explained in [Rate limiting](./fundamentals#rate-limiting), and the [distributed version](./worked-designs#case-study-4-a-rate-limiter) shares counters across servers. This is the in-process class that an API server or a client library would use.

**Requirements.** `allow(key)` answers whether a request from `key` (a user, an API key) may proceed. The algorithm is chosen by configuration: a token bucket (allows bursts up to a capacity, refills at a steady rate) or a sliding log (exact count over the last window). Thread-safe. Memory must stay bounded even with millions of distinct keys.

**Design decisions.**

- **A common interface**, `allow(key) -> bool`, with one class per algorithm, and a **factory** that reads configuration. Callers never know which algorithm they hold.
- **An injected clock.** Rate limiting is all about time, and a test that has to `sleep` is slow and flaky. With `clock` as a parameter, tests move time explicitly.
- **Bounded per-key state.** Each key's state lives in the `LRUCache` from above, so keys that have been idle longest are evicted when the limit on keys is reached. Evicting a token bucket's state is nearly harmless: an idle key's bucket would have refilled anyway. (A key evicted after only a short idle gets a full bucket early, a small and bounded leak.)
- **One lock per limiter** around the read-modify-write, for the same reason the distributed version needed an atomic operation: two threads reading the same token count would both spend the last token.

```python
from collections import deque


class TokenBucketLimiter:
    def __init__(self, capacity, refill_per_s, clock, max_keys=100_000):
        self.capacity, self.rate, self.clock = capacity, refill_per_s, clock
        self._buckets = LRUCache(max_keys)                  # key -> (tokens, time of last update)
        self._lock = threading.Lock()

    def allow(self, key, cost=1):
        with self._lock:
            now = self.clock()
            tokens, last = self._buckets.get(key, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.rate)
            allowed = tokens >= cost
            if allowed:
                tokens -= cost
            self._buckets.put(key, (tokens, now))
            return allowed


class SlidingLogLimiter:
    def __init__(self, limit, window_s, clock, max_keys=100_000):
        self.limit, self.window, self.clock = limit, window_s, clock
        self._logs = LRUCache(max_keys)                     # key -> deque of request times
        self._lock = threading.Lock()

    def allow(self, key):
        with self._lock:
            now = self.clock()
            log = self._logs.get(key)
            if log is None:
                log = deque()
                self._logs.put(key, log)
            while log and log[0] <= now - self.window:
                log.popleft()
            if len(log) < self.limit:
                log.append(now)
                return True
            return False


def make_limiter(config, clock):
    algorithm = config.get("algorithm")
    if algorithm == "token_bucket":
        return TokenBucketLimiter(config["capacity"], config["refill_per_s"], clock)
    if algorithm == "sliding_log":
        return SlidingLogLimiter(config["limit"], config["window_s"], clock)
    raise ValueError(f"unknown algorithm {algorithm!r}")


def test_token_bucket_burst_then_refill():
    now = {"t": 0.0}
    limiter = make_limiter({"algorithm": "token_bucket", "capacity": 5, "refill_per_s": 2},
                           clock=lambda: now["t"])
    assert [limiter.allow("ada") for _ in range(6)] == [True] * 5 + [False]
    assert limiter.allow("bob")                             # keys are independent
    now["t"] = 1.0                                          # two tokens come back
    assert [limiter.allow("ada") for _ in range(3)] == [True, True, False]


def test_sliding_log_is_exact():
    now = {"t": 0.0}
    limiter = make_limiter({"algorithm": "sliding_log", "limit": 3, "window_s": 10},
                           clock=lambda: now["t"])
    results = []
    for t in (0, 1, 2, 3, 9.9, 10.0, 10.5):
        now["t"] = t
        results.append(limiter.allow("ada"))
    assert results == [True, True, True, False, False, True, False]


def test_limiter_is_exact_under_threads():
    limiter = TokenBucketLimiter(capacity=100, refill_per_s=0, clock=lambda: 0.0)
    allowed = []

    def client():
        allowed.extend(limiter.allow("shared") for _ in range(50))

    threads = [threading.Thread(target=client) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(allowed) == 100                              # never more than the capacity


def test_limiter_memory_is_bounded():
    limiter = TokenBucketLimiter(capacity=1, refill_per_s=1, clock=lambda: 0.0, max_keys=1000)
    for i in range(5000):
        limiter.allow(f"user-{i}")
    assert len(limiter._buckets) == 1000
```

In the sliding log test, the request at 10.0 is allowed because the one at 0 has just left the 10-second window, and the one at 10.5 is refused because those at 1, 2 and 10.0 are still inside it.

## Worked design: an in-memory key-value store with TTL and transactions

**Requirements.** `get`, `set` and `delete` on string keys. A `set` may carry a time to live (TTL), after which the key behaves as if deleted. Transactions: `begin` starts one, `rollback` discards everything since the matching `begin`, `commit` keeps it. Transactions **nest**: a `rollback` undoes only the innermost one. Expired keys must not occupy memory forever even if nobody reads them.

**Representing transactions.** Two designs work. An **undo log** applies writes immediately and records how to reverse each one. **Layers** (chosen here) keep each open transaction's writes in its own dictionary on a stack, on top of the committed data. A read looks from the top layer down and takes the first layer that mentions the key. Deletion inside a transaction must hide the key in lower layers, so it writes a special **tombstone** value rather than removing anything. `rollback` pops the top layer; `commit` merges it into the layer below.

<figure>
<svg viewBox="0 0 360 230" width="360" role="img" aria-label="Nested transactions as a stack of layers: the committed store at the bottom, transaction 1 above it and transaction 2 on top; a read looks from the top layer down and takes the first layer that has the key">
  <defs><marker id="ah-kv-layers" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="80" y="20" width="180" height="40" rx="4"/>
    <rect x="80" y="90" width="180" height="40" rx="4"/>
    <rect x="80" y="160" width="180" height="44" rx="14" fill="currentColor" fill-opacity="0.08"/>
    <path d="M282 30 L282 190" marker-end="url(#ah-kv-layers)"/>
    <path d="M170 60 L170 88" marker-end="url(#ah-kv-layers)"/>
    <path d="M170 130 L170 158" marker-end="url(#ah-kv-layers)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="170" y="37" font-weight="600">Transaction 2</text>
    <text x="170" y="53" font-size="12">b = deleted</text>
    <text x="170" y="107" font-weight="600">Transaction 1</text>
    <text x="170" y="123" font-size="12">a = 5</text>
    <text x="170" y="179" font-weight="600">Committed store</text>
    <text x="170" y="195" font-size="12">a = 1, b = 2</text>
    <text x="290" y="110" font-size="12" text-anchor="start">get looks</text>
    <text x="290" y="126" font-size="12" text-anchor="start">top down</text>
    <text x="72" y="44" font-size="12" text-anchor="end">top</text>
    <text x="178" y="78" font-size="12" text-anchor="start">commit</text>
    <text x="178" y="148" font-size="12" text-anchor="start">commit</text>
  </g>
</svg>
<figcaption>Nested transactions as layers. Writes go to the top layer. A read takes the value from the highest layer that mentions the key. Rollback discards the top layer, and commit merges it into the layer below.</figcaption>
</figure>

**Expiry.** Each entry stores its expiry time. Expiry happens two ways, as in Redis: **lazily**, when a read finds an expired entry, and **actively**, by `sweep()`, which pops a heap of `(expires_at, key)` pairs until the earliest is in the future. The heap can hold stale pairs for keys that were overwritten or deleted since; `sweep` checks that the stored entry still has that expiry before deleting.

```python
class NoTransaction(Exception):
    pass


_TOMBSTONE = object()      # "deleted in this transaction"


class KVStore:
    def __init__(self, clock):
        self.clock = clock
        self._data = {}            # committed: key -> (value, expires_at or None)
        self._layers = []          # open transactions, innermost last: key -> entry or _TOMBSTONE
        self._expiry_heap = []     # (expires_at, key) for committed entries with a TTL

    def _entry(self, key):
        for layer in reversed(self._layers):
            if key in layer:
                return None if layer[key] is _TOMBSTONE else layer[key]
        return self._data.get(key)

    def get(self, key, default=None):
        entry = self._entry(key)
        if entry is None:
            return default
        value, expires_at = entry
        if expires_at is not None and expires_at <= self.clock():
            if not self._layers and self._data.get(key) is entry:
                del self._data[key]                     # lazy expiry
            return default
        return value

    def set(self, key, value, ttl=None):
        entry = (value, None if ttl is None else self.clock() + ttl)
        if self._layers:
            self._layers[-1][key] = entry
        else:
            self._write_committed(key, entry)

    def delete(self, key):
        if self._layers:
            self._layers[-1][key] = _TOMBSTONE
        else:
            self._data.pop(key, None)

    def _write_committed(self, key, entry):
        self._data[key] = entry
        if entry[1] is not None:
            heapq.heappush(self._expiry_heap, (entry[1], key))

    def begin(self):
        self._layers.append({})

    def rollback(self):
        if not self._layers:
            raise NoTransaction("rollback without begin")
        self._layers.pop()

    def commit(self):
        if not self._layers:
            raise NoTransaction("commit without begin")
        top = self._layers.pop()
        for key, entry in top.items():
            if self._layers:
                self._layers[-1][key] = entry           # merge into the enclosing transaction
            elif entry is _TOMBSTONE:
                self._data.pop(key, None)
            else:
                self._write_committed(key, entry)

    def sweep(self):
        """Delete every committed entry whose time has come. Returns how many."""
        now, removed = self.clock(), 0
        while self._expiry_heap and self._expiry_heap[0][0] <= now:
            expires_at, key = heapq.heappop(self._expiry_heap)
            entry = self._data.get(key)
            if entry is not None and entry[1] == expires_at:    # skip stale heap pairs
                del self._data[key]
                removed += 1
        return removed


def test_ttl_and_lazy_expiry():
    now = {"t": 0.0}
    kv = KVStore(clock=lambda: now["t"])
    kv.set("session", "abc", ttl=10)
    now["t"] = 9.9
    assert kv.get("session") == "abc"
    now["t"] = 10.0
    assert kv.get("session") is None and "session" not in kv._data


def test_nested_transactions():
    kv = KVStore(clock=lambda: 0.0)
    kv.set("a", 1)
    kv.set("b", 2)
    kv.begin()
    kv.set("a", 5)
    kv.begin()
    kv.delete("b")
    assert kv.get("b") is None and kv.get("a") == 5     # inner layer sees outer writes
    kv.rollback()                                       # undo only the delete
    assert kv.get("b") == 2
    kv.commit()
    assert kv.get("a") == 5 and kv._layers == []
    try:
        kv.commit()
        assert False
    except NoTransaction:
        pass


def test_commit_of_inner_transaction_still_rolls_back_with_outer():
    kv = KVStore(clock=lambda: 0.0)
    kv.set("x", "original")
    kv.begin()
    kv.begin()
    kv.set("x", "inner")
    kv.commit()                                         # merged into the outer transaction only
    assert kv.get("x") == "inner"
    kv.rollback()
    assert kv.get("x") == "original"


def test_sweep_removes_unread_keys_and_ignores_stale_heap_pairs():
    now = {"t": 0.0}
    kv = KVStore(clock=lambda: now["t"])
    for i in range(1000):
        kv.set(f"k{i}", i, ttl=1 + i % 10)
    kv.set("k0", "kept", ttl=None)                      # overwritten without a TTL
    now["t"] = 5.0
    assert kv.sweep() == 499                            # TTLs 1 to 5, minus the overwritten k0
    assert len(kv._data) == 501 and kv.get("k0") == "kept"
    now["t"] = 100.0
    kv.sweep()
    assert list(kv._data) == ["k0"]
```

`get`, `set` and `delete` cost $O(d)$ for $d$ open transactions (usually 0 or 1), `commit` costs the size of the top layer, and `sweep` costs $O(\log n)$ per expired entry.

**What this design does not do.** It has one transaction stack, so it serves **one client**. With many clients, each session needs its own layers, and commits can conflict: two sessions both read `x` and both write it. The common answer is **optimistic concurrency**: remember the version of every key a transaction read, and at commit, refuse (and let the client retry) if any of those versions changed. That is a small version of how databases provide [isolation](./sql-in-practice#isolation-levels).

## Worked design: splitting expenses

A Splitwise-style app records who paid for what in a group, and tells everyone who owes whom.

**Requirements.** Add an expense: a payer, an amount, the people sharing it and how it is split (equally, by exact amounts, or by percentages). Show each person's net balance. Suggest a short list of payments that settles everyone. Amounts are in cents and nothing may be lost to rounding.

**Design decisions.**

- **Split rules are strategies.** `EqualSplit`, `ExactSplit` and `PercentSplit` each turn an amount and a list of people into shares. Adding "split by shares" (2 parts for one person, 1 for another) is a new class.
- **The group keeps net balances, not a list of debts.** Each person has one integer: positive if the group owes them, negative if they owe the group. Paying adds the amount to the payer; each share subtracts from its person. So every expense changes the balances by $+\text{amount} - \sum \text{shares} = 0$, and **the balances always sum to zero**. That is the same invariant as the [double-entry ledger](./more-worked-designs#deep-dive-the-double-entry-ledger-and-reconciliation), and it is what the tests check.
- **Rounding is explicit.** $10.00 split three ways is 334, 333 and 333 cents, never 333.33 each. For percentages, the **largest remainder method** gives each person the floor of their exact share, then hands the leftover cents to those with the largest fractional parts.

```python
from collections import defaultdict


class EqualSplit:
    def shares(self, amount, people):
        base, extra = divmod(amount, len(people))
        return {p: base + (1 if i < extra else 0) for i, p in enumerate(people)}


class ExactSplit:
    def __init__(self, amounts):
        self.amounts = amounts

    def shares(self, amount, people):
        if set(self.amounts) != set(people) or sum(self.amounts.values()) != amount:
            raise ValueError("exact amounts must cover everyone and add up to the total")
        return dict(self.amounts)


class PercentSplit:
    def __init__(self, percents):
        if sum(percents.values()) != 100:
            raise ValueError("percentages must add up to 100")
        self.percents = percents

    def shares(self, amount, people):
        exact = {p: amount * self.percents[p] for p in people}      # in hundredths of a cent
        result = {p: exact[p] // 100 for p in people}
        leftover = amount - sum(result.values())
        by_remainder = sorted(people, key=lambda p: (-(exact[p] % 100), p))
        for p in by_remainder[:leftover]:
            result[p] += 1
        return result


class Group:
    def __init__(self):
        self.balances = defaultdict(int)          # positive: is owed money

    def add_expense(self, payer, amount, people, split):
        shares = split.shares(amount, people)
        assert sum(shares.values()) == amount
        self.balances[payer] += amount
        for person, share in shares.items():
            self.balances[person] -= share

    def settle_up(self):
        """Greedy: the largest debtor pays the largest creditor. At most n - 1 payments."""
        creditors = [(-b, p) for p, b in self.balances.items() if b > 0]
        debtors = [(b, p) for p, b in self.balances.items() if b < 0]
        heapq.heapify(creditors)
        heapq.heapify(debtors)
        payments = []
        while creditors and debtors:
            owed, creditor = heapq.heappop(creditors)
            owes, debtor = heapq.heappop(debtors)
            amount = min(-owed, -owes)
            payments.append((debtor, creditor, amount))
            if -owed > amount:
                heapq.heappush(creditors, (owed + amount, creditor))
            if -owes > amount:
                heapq.heappush(debtors, (owes + amount, debtor))
        return payments


def test_splits_never_lose_a_cent():
    assert EqualSplit().shares(1000, ["a", "b", "c"]) == {"a": 334, "b": 333, "c": 333}
    assert PercentSplit({"a": 50, "b": 25, "c": 25}).shares(999, ["a", "b", "c"]) == {"a": 499, "b": 250, "c": 250}
    rng = random.Random(6)
    for _ in range(200):
        amount = rng.randrange(1, 100_000)
        p = rng.randrange(0, 101)
        q = rng.randrange(0, 101 - p)
        shares = PercentSplit({"a": p, "b": q, "c": 100 - p - q}).shares(amount, ["a", "b", "c"])
        assert sum(shares.values()) == amount


def test_settle_up_clears_every_balance():
    group = Group()
    group.add_expense("ana", 9000, ["ana", "ben", "cy"], EqualSplit())          # dinner
    group.add_expense("ben", 4000, ["ben", "cy"], ExactSplit({"ben": 1000, "cy": 3000}))
    group.add_expense("cy", 2000, ["ana", "ben", "cy", "dee"], PercentSplit({"ana": 25, "ben": 25, "cy": 25, "dee": 25}))
    assert sum(group.balances.values()) == 0                                    # the invariant
    payments = group.settle_up()
    assert len(payments) <= len(group.balances) - 1
    after = dict(group.balances)
    for debtor, creditor, amount in payments:
        after[debtor] += amount
        after[creditor] -= amount
    assert all(balance == 0 for balance in after.values())
```

Each greedy payment settles at least one person completely (whichever of the two had the smaller amount), so $n$ people need at most $n - 1$ payments. Finding the true **minimum** number of payments is much harder: it requires finding subgroups whose balances cancel exactly, which is NP-hard in general. The greedy answer is good and fast, and the app can say "at most $n - 1$ payments", which users find perfectly reasonable.

## Common traps

- **Starting with classes.** Without use cases, you cannot tell which nouns matter or which object should own each rule.
- **Inheritance for labels.** A subclass per vehicle type, account type or user role, each with no behavior of its own. Use an enum or a field.
- **Subclasses that break the base class's promises**, such as a subclass whose method always raises. Code that worked with the base class stops working.
- **Hidden dependencies**: constructing clocks, network clients or databases inside a class, or reading a singleton. The class cannot be tested in isolation and cannot be reused.
- **Patterns as decoration.** A factory with one product, a strategy with one strategy. Each pattern costs a layer of indirection; it must buy flexibility you expect to need.
- **Forgetting concurrency.** Any object shared between threads (a lot with two gates, a cache, a limiter) needs its read-modify-write sequences protected. Calling user callbacks while holding a lock invites deadlock.
- **Floats and money**, and rounding that silently loses or invents a cent.
- **No invariants.** The best designs name the rule that must always hold (balances sum to zero, map and list hold the same keys, doors closed while moving) and test it.

## Explain it simply

Designing classes is like organizing a restaurant kitchen. First list what has to happen (take orders, cook, plate, wash up), then decide who does each job and what they need to be handed, so that the chef does not also wash dishes and the waiter never walks into the walk-in fridge. Give every station a clear counter where work is passed in and out. Where things change often, like the daily specials, keep them on a card that can be swapped without rebuilding the kitchen. And write down the rules that must never break, like "raw chicken never touches the salad board", then check them every day.

## Practice questions

1. List the six steps of the low-level design method and say what each produces for a library-management system.
2. An `Order` class validates input, computes tax, saves to the database and sends a confirmation email. Which SOLID principle does it violate, and how would you split it?
3. Why does `FixedTermDeposit.withdraw` raising an exception violate Liskov substitution even though a deposit "is an" account? How would you restructure the classes?
4. What does dependency injection buy you when testing a class that needs the current time?
5. When is a state machine table preferable to the state pattern with one class per state, and vice versa?
6. Give two reasons to avoid a singleton and say what to do instead.
7. In the LRU cache, why must `get` take the lock even though it only reads a value? Why does the eviction callback run outside the lock?
8. In the parking lot, why is vehicle size an enum and not a hierarchy of `Car`, `Motorcycle` and `Truck` classes? Which part of the design is a strategy, and what does that make easy?
9. An elevator going up to floors 6 and 9 is at floor 4 when someone on floor 2 calls. Under LOOK, in what order are floors 2, 6 and 9 served, and why is that preferable to always going to the nearest request?
10. Why does the rate limiter store per-key state in an LRU cache, and what is the small inaccuracy that causes?
11. In the key-value store, why does a delete inside a transaction write a tombstone instead of removing the key? What does `commit` do with a tombstone when there is no enclosing transaction?
12. In the expense-sharing design, why do balances always sum to zero, and why does greedy settling need at most $n - 1$ payments?

::: details Answers
1. Requirements (use cases: borrow, return, reserve, search; out of scope: purchasing). Entities (Book, Copy, Member, Loan, Reservation). Relationships (a Book has many Copies; a Loan refers to one Copy and one Member). Interfaces (`borrow(member, copy) -> Loan`, `return_copy(loan) -> fine`). Patterns (fine rules as a strategy; notify a member when a reserved book returns, an observer). Extensibility (e-books, different loan periods per member type), plus concurrency (two members reserving the last copy).
2. Single responsibility: four unrelated reasons to change. Keep `Order` for the data and its rules (totals), and move tax calculation to a tax policy, persistence to a repository, and email to a notifier, each passed in.
3. Code written against `Account` relies on the promise that a withdrawal within the balance succeeds; the subclass breaks it, so that code fails when handed a deposit. Put only shared behavior (balance) in the base class and give withdrawing its own type, so a deposit never claims an ability it lacks.
4. The test can control time exactly, making time-dependent behavior (fees, expiry, rate limits) deterministic and fast, with no sleeping and no flakiness.
5. A table is preferable when states carry no data or complex behavior: it is short and easy to check for missing transitions. Classes per state are preferable when each state has substantial behavior or its own data, which would otherwise be spread across `if` chains.
6. It is hidden global state (dependencies do not show in signatures, and tests leak into each other), and the assumption of exactly one instance often breaks later. Create the object once at startup and pass it to whoever needs it.
7. `get` moves the node to the most recent end of the list, which rewrites links; two threads doing that at once can corrupt the list. The callback runs outside the lock so that a callback which calls the cache again cannot deadlock, and so slow callbacks do not block other threads.
8. The vehicle types differ only in size, not behavior, so classes would add code without adding meaning. The fee rule is a strategy, so pricing can change or differ per lot without editing `ParkingLot`.
9. 6, then 9, then 2. The car keeps going up while stops remain above. Always serving the nearest request can starve a far floor indefinitely if new nearby requests keep arriving.
10. To bound memory with millions of keys: the least recently active keys are evicted. A key evicted after only a short idle period starts again with a full bucket, so it can get slightly more than its allowance.
11. A lower layer or the committed data may hold the key; removing it from the top layer would let the old value show through. A tombstone hides it. On a final commit, the tombstone deletes the key from the committed data.
12. Each expense adds the amount to the payer and subtracts shares that sum to the same amount, a net change of zero. Each greedy payment fully settles at least one of the two people involved, and when only one person is left unsettled their balance must be zero, so at most $n - 1$ payments occur.
:::

## Further reading

- [Refactoring.Guru: Design Patterns](https://refactoring.guru/design-patterns). A free illustrated catalog of the classic patterns, with code in many languages.
- [Python Design Patterns](https://python-patterns.guide/) by Brandon Rhodes. Which classic patterns matter in Python, and which the language already provides.
- [Game Programming Patterns](https://gameprogrammingpatterns.com/) by Robert Nystrom, free to read online. The chapters on [State](https://gameprogrammingpatterns.com/state.html) and [Singleton](https://gameprogrammingpatterns.com/singleton.html) are the clearest explanations of when the first helps and why the second hurts.
- [MIT OpenCourseWare 6.031 Software Construction](https://web.mit.edu/6.031/www/sp22/). Free readings on specifications, abstraction functions and representation invariants, the formal side of "name the rule and test it".
