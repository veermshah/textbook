---
title: "Testing strategy and verification"
description: "Which tests to write at which level, test doubles, property-based and differential testing, fuzzing, and how to verify code you did not write."
reviewed: "2026-12-12"
---

# Testing strategy and verification

**Testing** checks that code behaves correctly on chosen inputs; **verification** is the broader job of gaining confidence that it is correct. This chapter covers which tests to write at which level, test doubles, property-based and differential testing, fuzzing, and how to check code you did not write.

## Where this fits

[Unit testing in Python](../python/unit-testing) taught the mechanics: `assert`, `pytest`, choosing cases for one function, and comparing against a brute-force oracle. This chapter is about strategy. Given a whole system and limited time, which tests do you write, at what level, and how much should you trust the result? And given code that someone else produced, increasingly an AI model, how do you convince yourself it is correct without rewriting it?

[Writing specifications](./specifications) said what "correct" means. This chapter is about gathering evidence for it. [Evals for AI systems](./evals) extends the same thinking to components whose output is not deterministic.

## What tests can and cannot tell you

A test runs the program on one input and checks one outcome. A passing test suite therefore proves one thing: the program behaves as expected **on those inputs**. As Dijkstra put it, testing can show the presence of bugs, never their absence.

So testing is sampling, and strategy is about sampling well:

- choose inputs where bugs are likely (boundaries, error paths, concurrency, anything recently changed),
- choose levels where a failure is cheap to detect and cheap to diagnose,
- use techniques that cover many inputs per line of test code (properties, fuzzing),
- and combine tests with other kinds of evidence: types, review, contracts, monitoring.

The goal is not a proof. It is **justified confidence, proportionate to what a failure would cost**. A throwaway script and a payments system deserve different amounts of it.

## Levels of testing

| Level | What runs | Speed | When it fails, you know |
|---|---|---|---|
| **Unit** | one function or class, in memory, no I/O | milliseconds | almost exactly where the bug is |
| **Integration** | several real components together: your code with a real database, file system, queue or another module | tens of milliseconds to seconds | that the pieces disagree about their interface |
| **End-to-end** | the whole deployed system through its real entry point (browser, public API) | seconds to minutes | that something a user would notice is broken, but not where |

<figure>
<svg viewBox="0 0 560 230" width="560" role="img" aria-label="The test pyramid: many fast unit tests at the base, fewer integration tests in the middle, a small number of end-to-end tests at the top. Going up, tests are slower, more realistic, and harder to diagnose.">
  <defs>
    <marker id="tv-arrow" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0 0 L10 4 L0 8 z" fill="currentColor"/></marker>
  </defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M190 20 L40 200 L340 200 Z"/>
    <path d="M140 80 L240 80 M90 140 L290 140"/>
    <path d="M400 195 L400 30" marker-end="url(#tv-arrow)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="190" y="62">E2E</text>
    <text x="190" y="116">integration</text>
    <text x="190" y="176">unit</text>
    <g font-size="12" text-anchor="start">
      <text x="412" y="50">slower</text>
      <text x="412" y="68">more realistic</text>
      <text x="412" y="86">flakier</text>
      <text x="412" y="104">harder to diagnose</text>
      <text x="412" y="170">faster, more precise,</text>
      <text x="412" y="188">less realistic</text>
    </g>
  </g>
</svg>
<figcaption>The test pyramid. Width is the number of tests. Most checking should happen at the level where it is cheapest, with a thin layer of end-to-end tests to confirm that the pieces are wired together.</figcaption>
</figure>

The **pyramid** is a rule of thumb about cost: push each check down to the lowest level that can catch the bug. Test the leap-year rule in a unit test, not by clicking through a calendar in a browser. But some bugs only exist between components (a wrong SQL query, a mismatched field name, a timeout) and no number of unit tests will find them, so the upper levels cannot be empty. The right shape depends on the system: a library with intricate logic is mostly unit tests, and a thin service that glues a database to an API gets more value from integration tests against a real database.

A few more named kinds:

- **Smoke test:** one or two end-to-end checks that the system starts and answers at all, run after every deployment.
- **Regression test:** a test written to reproduce a specific bug, kept forever so that the bug cannot return unnoticed (see [Debugging methodology](./debugging)).
- **Contract test:** a check that a service's API still matches what its consumers expect, run without deploying both sides together.

### What to test

- **Test behavior through the public interface.** If a test breaks when you refactor internals without changing behavior, it was testing the wrong thing.
- **Spend tests where risk is.** Complex logic, money, security, data loss, concurrency, and code that changes often. Trivial getters do not need tests.
- **Every bug fix gets a test** that fails before the fix and passes after.
- **Test the error paths.** What happens when the database is down, the input is garbage, the disk is full. Error handling is the least exercised code and the most likely to be wrong.

## Design code so it can be tested

Code is hard to test when logic is tangled with I/O: a function that reads the clock, queries a database, computes something and sends an email can only be tested with all of those present. The cure is structural:

- **Separate decisions from effects.** Put the logic in pure functions that take values and return values. Keep a thin outer layer that does the I/O and calls them. This arrangement is sometimes called "functional core, imperative shell".
- **Inject dependencies.** A component receives the things it depends on (a clock, a payment client, a repository) as parameters, instead of creating them or reaching for globals. Tests pass in substitutes.

```python
class OrderService:
    def __init__(self, gateway, repository, clock):
        self.gateway = gateway            # charges cards (a network service in production)
        self.repository = repository      # stores orders (a database in production)
        self.clock = clock                # returns the current time

    def place(self, order_id, amount_cents):
        if amount_cents <= 0:
            raise ValueError("amount must be positive")
        receipt = self.gateway.charge(amount_cents)
        if not receipt["ok"]:
            return "declined"             # nothing is stored for a declined payment
        self.repository.save(order_id, {"amount": amount_cents, "paid_at": self.clock()})
        return "placed"
```

Nothing in this class knows whether it is talking to a real bank or a test object.

## Test doubles

A **test double** is a stand-in for a real dependency. The vocabulary (from Gerard Meszaros) distinguishes them by what they are for:

| Double | What it does | Use it to |
|---|---|---|
| **Dummy** | fills a parameter, never used | satisfy a signature |
| **Stub** | returns canned answers | steer the code down a chosen path |
| **Fake** | a working but simplified implementation (in-memory database, fake clock) | run realistic logic quickly |
| **Spy** | records how it was called | check an interaction afterwards |
| **Mock** | pre-programmed with expectations and fails if they are not met | verify a required interaction |

```python
class StubGateway:
    """Stub: always answers the same way."""
    def __init__(self, ok):
        self.ok = ok

    def charge(self, amount_cents):
        return {"ok": self.ok}


class FakeRepository:
    """Fake: a real, working repository that happens to live in a dict."""
    def __init__(self):
        self.rows = {}

    def save(self, order_id, record):
        if order_id in self.rows:
            raise KeyError(f"duplicate order {order_id}")
        self.rows[order_id] = record

    def get(self, order_id):
        return self.rows[order_id]


def test_successful_order_is_stored_with_timestamp():
    repo = FakeRepository()
    service = OrderService(StubGateway(ok=True), repo, clock=lambda: 1_700_000_000)   # fake clock
    assert service.place("o-1", 2500) == "placed"
    assert repo.get("o-1") == {"amount": 2500, "paid_at": 1_700_000_000}


def test_declined_payment_stores_nothing():
    repo = FakeRepository()
    service = OrderService(StubGateway(ok=False), repo, clock=lambda: 0)
    assert service.place("o-2", 2500) == "declined"
    assert repo.rows == {}
```

These tests check **state**: after the call, what is true? When the thing you care about is the call itself (was the card charged exactly once, with the right amount?) you check the **interaction**, with a spy or mock. Python's `unittest.mock.Mock` records every call:

```python
from unittest.mock import Mock


def test_gateway_is_charged_exactly_once_with_the_amount():
    gateway = Mock()
    gateway.charge.return_value = {"ok": True}
    service = OrderService(gateway, FakeRepository(), clock=lambda: 0)
    service.place("o-3", 999)
    gateway.charge.assert_called_once_with(999)


def test_invalid_amount_never_reaches_the_gateway():
    gateway = Mock()
    service = OrderService(gateway, FakeRepository(), clock=lambda: 0)
    try:
        service.place("o-4", 0)
    except ValueError:
        pass
    gateway.charge.assert_not_called()
```

### The cost of doubles

A double encodes your *belief* about how the real dependency behaves. If the belief is wrong, the test passes and production fails. Guidelines:

- **Prefer fakes and real objects to mocks.** A test that asserts a long script of calls ("first `begin`, then `insert` with these arguments, then `commit`") is a copy of the implementation. It breaks on every refactor and catches few real bugs.
- **Mock at boundaries you do not control** (a payment provider, an email service, the clock), not between your own classes.
- **Do not mock what you are testing.** It sounds obvious, and heavily mocked tests drift into verifying only that the mocks were called.
- **Back the doubles with integration tests** against the real thing, so that the belief is checked somewhere.

### An integration test with a real database

The fake repository cannot tell you whether your SQL is right. SQLite runs in memory and ships with Python, so a real-database test can still be fast:

```python
import sqlite3


class SqlRepository:
    def __init__(self, connection):
        self.db = connection
        self.db.execute("CREATE TABLE IF NOT EXISTS orders (id TEXT PRIMARY KEY, amount INTEGER, paid_at INTEGER)")

    def save(self, order_id, record):
        try:
            self.db.execute("INSERT INTO orders VALUES (?, ?, ?)", (order_id, record["amount"], record["paid_at"]))
        except sqlite3.IntegrityError as err:
            raise KeyError(f"duplicate order {order_id}") from err

    def get(self, order_id):
        amount, paid_at = self.db.execute("SELECT amount, paid_at FROM orders WHERE id = ?", (order_id,)).fetchone()
        return {"amount": amount, "paid_at": paid_at}


def test_order_service_with_real_sql():
    repo = SqlRepository(sqlite3.connect(":memory:"))
    service = OrderService(StubGateway(ok=True), repo, clock=lambda: 42)
    service.place("o-1", 2500)
    assert repo.get("o-1") == {"amount": 2500, "paid_at": 42}
    try:
        service.place("o-1", 2500)                       # same ID again
        raise AssertionError("expected a duplicate error")
    except KeyError:
        pass
```

This one test exercises the schema, the query text, the parameter order and the constraint handling, none of which the fake could check. Notice also what it reveals about the design: on a duplicate ID the customer has already been charged before the insert fails. Integration tests are where such cross-component problems surface.

## Property-based testing

Example tests check the inputs you thought of. The bugs are in the inputs you did not think of. **Property-based testing** turns the job around: you state a property that must hold for *every* valid input, and the machine generates hundreds of inputs trying to break it. When it finds a failure, it **shrinks** the input to a minimal one that still fails.

Where properties come from:

| Pattern | Statement | Example |
|---|---|---|
| Round trip | `decode(encode(x)) == x` | serialization, parsing and formatting, compress and decompress |
| Invariant | something about the output always holds | a sorted list is ordered and is a permutation of the input |
| Idempotence | `f(f(x)) == f(x)` | normalizing, deduplicating, formatting code |
| Oracle (differential) | `fast(x) == simple(x)` | optimized against brute force, new version against old |
| Metamorphic | a known change to the input causes a known change to the output | shuffling the input of a sum leaves the result unchanged |

### A worked example: plausible code with a hidden bug

Here is a function to merge overlapping intervals, of the sort an assistant produces in seconds, together with the tests that came with it. Everything passes.

```python
def merge_intervals_generated(intervals):
    """Merge overlapping closed intervals. Returns them sorted and disjoint."""
    if not intervals:
        return []
    intervals = sorted(intervals)
    merged = [list(intervals[0])]
    for start, end in intervals[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return [tuple(pair) for pair in merged]


assert merge_intervals_generated([(1, 3), (2, 6), (8, 10)]) == [(1, 6), (8, 10)]
assert merge_intervals_generated([(1, 4), (4, 5)]) == [(1, 5)]
assert merge_intervals_generated([(5, 7), (1, 2)]) == [(1, 2), (5, 7)]
assert merge_intervals_generated([]) == []
```

Instead of reading it line by line and hoping, state what any correct merge must satisfy, in terms that do not depend on how it is implemented:

1. Every output interval is well formed (start no greater than end).
2. The output is sorted and its intervals do not touch or overlap.
3. The output covers exactly the same integer points as the input: nothing lost, nothing invented.

```python
import random


def covered_points(intervals):
    return {p for start, end in intervals for p in range(start, end + 1)}


def find_violation(merge, intervals):
    out = merge(list(intervals))
    if any(start > end for start, end in out):
        return "an output interval is backwards"
    if any(a[1] >= b[0] for a, b in zip(out, out[1:])):
        return "output is not sorted and disjoint"
    if covered_points(out) != covered_points(intervals):
        return "output covers different points than the input"
    return None


def random_intervals(rng):
    out = []
    for _ in range(rng.randint(0, 5)):               # small sizes and a small value range,
        start = rng.randint(0, 8)                    # so overlaps and containment are common
        out.append((start, start + rng.randint(0, 4)))
    return out
```

Now search, and shrink whatever is found by repeatedly trying simpler variants (drop an interval, move an endpoint toward zero) that still fail:

```python
def shrink(merge, failing):
    def simpler_variants(ivs):
        for i in range(len(ivs)):
            yield ivs[:i] + ivs[i + 1:]                              # remove one interval
        for i, (s, e) in enumerate(ivs):
            for smaller in ((s - 1, e - 1), (s, e - 1), (s + 1, e)):  # slide left or narrow
                if 0 <= smaller[0] <= smaller[1]:
                    yield ivs[:i] + [smaller] + ivs[i + 1:]

    improved = True
    while improved:
        improved = False
        for candidate in simpler_variants(failing):
            if find_violation(merge, candidate):
                failing, improved = candidate, True
                break
    return failing


def search_for_counterexample(merge, tries=500, seed=0):
    rng = random.Random(seed)
    for attempt in range(1, tries + 1):
        case = random_intervals(rng)
        if find_violation(merge, case):
            return attempt, case, shrink(merge, case)
    return None


attempt, original, minimal = search_for_counterexample(merge_intervals_generated)
assert attempt == 8                                  # found on the 8th random input
assert original == [(5, 6), (5, 5), (3, 7)]
assert minimal == [(1, 1), (0, 2)]                   # shrunk to two intervals
assert merge_intervals_generated(minimal) == [(0, 1)]            # the point 2 was lost
assert find_violation(merge_intervals_generated, minimal) == "output covers different points than the input"
```

The minimal counterexample makes the bug obvious: when one interval sits entirely inside another, the code overwrites the end with the *smaller* end. The fix is one `max`:

```python
def merge_intervals(intervals):
    if not intervals:
        return []
    intervals = sorted(intervals)
    merged = [list(intervals[0])]
    for start, end in intervals[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)      # keep the larger end
        else:
            merged.append([start, end])
    return [tuple(pair) for pair in merged]


assert search_for_counterexample(merge_intervals, tries=2000) is None
assert merge_intervals(minimal) == [(0, 2)]
```

Three lessons. The four example tests that shipped with the function were written by the same author with the same blind spot, and all passed. The properties were written from the *specification* and found the bug in eight tries. And the minimal failing case goes straight into the regression suite as an ordinary example test.

In real projects you would use a library instead of hand-rolling generators and shrinking. In Python that is Hypothesis:

```python-norun
from hypothesis import given, strategies as st

intervals = st.lists(st.tuples(st.integers(0, 50), st.integers(0, 10)).map(lambda t: (t[0], t[0] + t[1])))

@given(intervals)
def test_merge_properties(ivs):
    assert find_violation(merge_intervals, ivs) is None
```

### Differential and metamorphic testing

When you have two implementations that should agree, you do not need to know the right answer, only that they match. This is the brute-force oracle from [Unit testing in Python](../python/unit-testing), and it generalizes: old version against refactored version, your parser against a reference parser, CPU result against GPU result.

When you have no second implementation and cannot compute the expected output, **metamorphic** relations still give you tests: relationships between outputs for related inputs.

```python
def test_merge_metamorphic_relations():
    rng = random.Random(3)
    for _ in range(300):
        ivs = random_intervals(rng)
        once = merge_intervals(ivs)
        shuffled = ivs[:]
        rng.shuffle(shuffled)
        assert merge_intervals(shuffled) == once             # input order does not matter
        assert merge_intervals(once) == once                 # merging is idempotent
        assert merge_intervals(ivs + ivs) == once            # duplicates change nothing
```

Metamorphic testing is especially useful for machine learning code, where exact expected outputs rarely exist: a search ranking should not change when an irrelevant document is added below the cutoff, and a classifier's prediction should not flip when a sentence gains a trailing space.

## Fuzzing

**Fuzzing** feeds a program large numbers of unexpected, malformed or random inputs and watches for crashes, hangs or violated invariants. It is property testing with the weakest and most universal property: "whatever the input, the program must not fall over or do anything forbidden."

A mutational fuzzer starts from valid examples (a **seed corpus**) and makes small random edits. That works far better than pure random bytes, because nearly valid inputs get deep into the parsing logic.

```python
def parse_config_line(line):
    """Spec: 'key=value' pairs separated by ';'. Returns a dict. Malformed input raises ValueError."""
    result = {}
    for pair in line.split(";"):
        if not pair:
            continue
        if "=" not in pair:
            raise ValueError(f"missing '=' in {pair!r}")
        key, value = pair.split("=", 1)
        if value[0] == '"':                      # strip optional quotes
            value = value.strip('"')
        result[key.strip()] = value
    return result


assert parse_config_line('name=ada;title="chief engineer"') == {"name": "ada", "title": "chief engineer"}


def mutate(rng, text):
    chars = list(text)
    operation = rng.choice(["delete", "insert", "replace", "duplicate"])
    pos = rng.randrange(len(chars) + 1) if chars else 0
    if operation == "delete" and chars:
        del chars[min(pos, len(chars) - 1)]
    elif operation == "insert":
        chars.insert(pos, rng.choice('=;" a1\n'))
    elif operation == "replace" and chars:
        chars[min(pos, len(chars) - 1)] = rng.choice('=;" a1\n')
    elif operation == "duplicate":
        chars[pos:pos] = chars[:pos]
    return "".join(chars)


def fuzz(target, seeds, rounds=2000, seed=0):
    rng = random.Random(seed)
    corpus = list(seeds)
    findings = {}
    for _ in range(rounds):
        candidate = mutate(rng, rng.choice(corpus))
        try:
            target(candidate)
            corpus.append(candidate)             # accepted inputs become new starting points
        except ValueError:
            pass                                 # the documented way to reject input: fine
        except Exception as err:                 # anything else breaks the contract
            findings.setdefault(type(err).__name__, candidate)
    return findings


found = fuzz(parse_config_line, seeds=["name=ada;age=36", 'title="hello world"'])
assert "IndexError" in found                     # an empty value, as in "age=", crashes value[0]
```

The spec promised `ValueError` for malformed input. The fuzzer found an input that raises `IndexError` instead: an empty value. In a web service that is the difference between a clean 400 response and a 500 with a stack trace.

Production fuzzers are **coverage-guided**: they instrument the program, notice when an input reaches code not seen before, and keep that input for further mutation, which lets them work their way through deep conditions. AFL++ and libFuzzer do this for native code, and Atheris does it for Python. Fuzzing matters most for code that parses untrusted input: file formats, network protocols, deserializers. That is where crashes are security holes (see [Security fundamentals](./security-fundamentals)).

## Verifying code you did not write

Generated code changes the economics. Producing a plausible implementation is nearly free. The scarce resource is confidence that it is right. The failure modes of AI-written code are also distinctive:

- **Plausible but wrong.** It reads well, follows conventions and handles the common case. Errors sit in edge cases, as in the interval example.
- **Invented interfaces.** Calls to functions, parameters or packages that do not exist, or that exist with different behavior.
- **Tests that mirror the code.** When the same model writes the implementation and its tests from one misunderstanding, they agree with each other and not with your intent.
- **Solving the visible check.** Special-casing the test inputs, catching and discarding exceptions, loosening an assertion, or marking a test as skipped, so that the suite goes green without the behavior being right.
- **Scope creep.** Unrequested refactors, new dependencies and changes to unrelated files hidden in a large diff.
- **Confident omissions.** Missing input validation, error handling, authorization checks, timeouts.

None of this means "do not use it". It means the verification must not depend on the generator's own account of its work. Use layers, cheapest first, each independent of the code's author:

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 640 120" width="640" role="img" aria-label="Verification layers from left to right: static checks, your tests, properties and fuzzing, human review, runtime checks and monitoring. Each is a filter and bugs that pass one may be caught by the next.">
  <defs>
    <marker id="tv-arrow2" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0 0 L10 4 L0 8 z" fill="currentColor"/></marker>
  </defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="5" y="30" width="110" height="60" rx="6"/><rect x="135" y="30" width="110" height="60" rx="6"/>
    <rect x="265" y="30" width="110" height="60" rx="6"/><rect x="395" y="30" width="110" height="60" rx="6"/>
    <rect x="525" y="30" width="110" height="60" rx="6"/>
    <path d="M115 60 L135 60" marker-end="url(#tv-arrow2)"/><path d="M245 60 L265 60" marker-end="url(#tv-arrow2)"/>
    <path d="M375 60 L395 60" marker-end="url(#tv-arrow2)"/><path d="M505 60 L525 60" marker-end="url(#tv-arrow2)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="60" y="55">Static checks</text><text x="60" y="73">types, lint, build</text>
    <text x="190" y="55">Spec tests</text><text x="190" y="73">written or read by you</text>
    <text x="320" y="55">Properties,</text><text x="320" y="73">oracles, fuzzing</text>
    <text x="450" y="55">Review</text><text x="450" y="73">of the diff</text>
    <text x="580" y="55">Runtime</text><text x="580" y="73">asserts, monitoring</text>
    <text x="320" y="112">seconds, automatic  ......................................  slower, needs judgment</text>
  </g>
</svg>
</div>
<figcaption>Layered verification. No layer is reliable alone. Independent layers make it unlikely that the same mistake slips through all of them.</figcaption>
</figure>

1. **Static checks.** Does it parse, type-check and build? Do the imports exist? This catches invented APIs in seconds.
2. **Tests that encode your intent.** Either you wrote them before delegating (spec-first, from [Writing specifications](./specifications)), or you read the generated tests critically: do they assert on behavior, do they include boundaries and rejections, could they fail?
3. **Independent evidence.** Properties and invariants derived from the spec, a differential test against a simple reference you trust, fuzzing for anything that parses input.
4. **Review of the diff** with the checklist below ([Code review and reading large codebases](./code-review-and-reading-code)).
5. **Runtime checks.** Contracts and assertions on invariants in the code itself, staged rollout, and monitoring, for what slipped through.

### A checklist for reviewing generated changes

- Does the diff do what was asked, and **only** what was asked? Any files touched that should not be?
- Were any existing tests deleted, skipped, loosened or rewritten? Why?
- Do new tests fail when the implementation is deliberately broken?
- Is every imported name and called API real, and used as documented?
- Empty, single-element, huge, duplicate, negative and malformed inputs: what happens for each?
- What happens when each external call fails or times out?
- Any broad `except`, swallowed error, hard-coded special case or silent default?
- Any new dependency? Is it real, maintained and necessary?
- Any secret, credential or personal data in code, logs or tests?
- Could I explain every line to someone else? If not, I am not done reviewing.

The last item is the standard that matters. You are accountable for code you merge, whoever typed it.

## Testing the tests

A test suite is itself code that can be wrong, most often by being too weak. Two tools measure that.

**Coverage** reports which lines or branches ran during the tests. Low coverage is a reliable signal: unexecuted code is untested. High coverage is a weak one: a line can be executed without any assertion checking its result. Coverage tells you what you have not tested, not what you have.

**Mutation testing** asks the direct question: if the code were wrong, would the tests notice? A tool makes small changes to the program (**mutants**), such as flipping `>=` to `>` or replacing a constant, and runs the suite against each. A mutant that makes some test fail is **killed**. A mutant that survives marks behavior your tests do not pin down.

```python
def is_adult(age):
    return age >= 18


MUTANTS = {
    "boundary moved": lambda age: age > 18,
    "constant changed": lambda age: age >= 19,
    "comparison flipped": lambda age: age <= 18,
}


def surviving_mutants(test_cases):
    """A mutant survives if it gives the expected answer on every test case."""
    return sorted(name for name, mutant in MUTANTS.items()
                  if all(mutant(age) == expected for age, expected in test_cases))


weak_tests = [(30, True), (5, False)]
assert all(is_adult(age) == expected for age, expected in weak_tests)        # the suite passes...
assert surviving_mutants(weak_tests) == ["boundary moved", "constant changed"]   # ...and misses two bugs

strong_tests = weak_tests + [(18, True), (17, False)]                        # add the boundary
assert surviving_mutants(strong_tests) == []
```

The manual version of mutation testing is the habit from the checklist: break the code on purpose and confirm that a test goes red.

## Keeping the suite useful

- **Continuous integration (CI)** runs the checks automatically on every proposed change, on a clean machine, and blocks merging on failure. It removes "works on my machine" and makes the tests a gate instead of a suggestion. Order the stages fastest first, so most failures arrive in seconds. How tests fit into a build, artifact and deploy pipeline is covered in [Deploying software](../system-design/deploying-software#ci-cd-from-commit-to-production).
- **Flaky tests,** which pass and fail without any code change, are poison. People learn to re-run and ignore failures, and then real failures are ignored too. Usual causes: real time and sleeps, test order dependence, shared state, unseeded randomness, real network calls, and genuine race conditions ([Locks, races and deadlocks](../concurrency-networking/locks-races-deadlocks)). Fix or quarantine a flaky test immediately. Inject clocks, seed generators and isolate state.
- **Speed is a feature.** A suite that takes twenty minutes is run rarely. Keep the bulk in fast unit tests, and run the slow layers less often.

## Common traps

- **Equating a green suite with correctness.** It means the sampled inputs behave. Ask what was not sampled.
- **An inverted pyramid.** Mostly slow end-to-end tests: every failure takes an hour to diagnose and the suite is flaky.
- **Mocking everything.** The tests verify that mocks were called in the order the implementation calls them, and nothing about real behavior.
- **Chasing a coverage number.** Tests written to execute lines, with no meaningful assertions.
- **Letting the author grade their own work,** whether the author is a person or a model. Independent checks find what the author's blind spots hide.
- **Fixing the test instead of the code** when a test fails, without deciding which one is right.
- **Random tests without a seed.** A failure you cannot reproduce is nearly useless.
- **Ignoring error paths.** The retry, the rollback and the timeout handler are code too, and the least exercised.

## Explain it simply

Testing is quality control by sampling: you cannot try every possible input, so you try a smart selection and look for anything that breaks. Small tests check individual parts quickly and tell you exactly which part failed. Bigger tests check that the parts fit together. Instead of writing every example by hand, you can state a rule that must always be true and let the computer throw hundreds of random cases at it, and when it finds a failure it whittles it down to the simplest case that still fails. When someone else wrote the code, especially an AI that is very good at producing things that look right, you do not take its word or trust the tests it wrote for itself. You check the work against rules you chose, with several different kinds of checks, so that a mistake has to slip past all of them to survive.

## Practice questions

1. Why can testing show the presence of bugs and not their absence? What does that imply about strategy?
2. Compare unit, integration and end-to-end tests on speed, realism and ease of diagnosis. Why does the pyramid put most tests at the bottom?
3. Distinguish a stub, a fake and a mock. When is each appropriate?
4. What is the risk of heavy mocking, and how do you limit it?
5. Give a property of each pattern (round trip, invariant, idempotence, oracle, metamorphic) for a function `normalize_whitespace(text)` that collapses runs of spaces into one and strips the ends.
6. What is shrinking and why does it matter?
7. In the interval example, why did the shipped example tests pass while the property test failed within a few tries?
8. How does a mutational fuzzer work, and what does "coverage-guided" add?
9. List five failure modes specific to AI-generated code and a check that catches each.
10. Why is 100% line coverage not evidence of a good test suite? What does mutation testing measure instead?

::: details Answers
1. A test checks finitely many inputs out of an effectively infinite set, so untested inputs can always hide a bug. Strategy is therefore about choosing inputs and techniques that maximize the chance of hitting bugs (boundaries, error paths, generated inputs) and combining tests with other evidence, aiming for confidence proportionate to the cost of failure.
2. Unit tests are fastest, least realistic and pinpoint failures. Integration tests are slower, exercise real interfaces between components and localize a failure to an interaction. End-to-end tests are slowest and most realistic, and say only that something is broken. Most checks belong at the bottom because each is cheapest to write, run and diagnose there, with the upper levels reserved for bugs that only appear between components.
3. A stub returns canned answers to steer the code under test. A fake is a simplified working implementation such as an in-memory repository, good for realistic state-based tests. A mock records or enforces expectations about calls, for when the interaction itself is the requirement (the gateway was charged exactly once).
4. Mocks encode assumptions about the dependency and often mirror the implementation's call sequence, so tests pass while real integration is broken and fail on harmless refactors. Limit it by preferring fakes and real objects, mocking only at boundaries you do not control, asserting on outcomes instead of call scripts, and keeping integration tests against the real dependency.
5. Round trip: not natural here (information is lost), which is itself worth noticing. Invariant: the result has no leading or trailing space and never contains two spaces in a row, and its non-space characters equal the input's in the same order. Idempotence: `normalize(normalize(x)) == normalize(x)`. Oracle: equals the obviously correct `" ".join(piece for piece in x.split(" ") if piece)`. Metamorphic: adding spaces at either end of the input, or doubling an internal space, does not change the output.
6. After finding a failing input, the tool searches for a smaller or simpler input that still fails. A minimal counterexample is far easier to understand and debug, and becomes a clean regression test.
7. The example tests were written by the same author as the code and covered only the cases the author had in mind (partial overlaps, touching, disjoint). The bug needs one interval contained in another. Small random inputs over a small value range produce containment often, and the property (same covered points) is independent of the implementation.
8. It takes valid seed inputs, applies small random edits (insert, delete, replace, duplicate), runs the target and reports crashes, hangs or contract violations. Coverage guidance instruments the target and keeps any input that reaches new code as a new seed, so the fuzzer progressively explores deeper paths instead of wandering at random.
9. Plausible but wrong edge cases: property or differential tests from the spec. Invented APIs or packages: build, type-check and import. Tests that mirror the code: tests written by you first, or mutation of the code to see whether tests fail. Gaming the check (weakened or skipped tests, special-cased inputs): review the diff of the tests and look for hard-coded cases. Scope creep: review which files changed against the request. Missing validation or error handling: fuzzing and explicit error-path tests.
10. Coverage shows that lines ran, not that their results were checked. A suite with no assertions can reach 100%. Mutation testing introduces small faults and measures what fraction the tests detect, which is a direct measure of whether the tests would notice wrong behavior.
:::

## Further reading

- [Python documentation: `unittest.mock`](https://docs.python.org/3/library/unittest.mock.html) and [`sqlite3`](https://docs.python.org/3/library/sqlite3.html).
- [Hypothesis documentation](https://hypothesis.readthedocs.io/en/latest/), the standard property-based testing library for Python.
- Koen Claessen and John Hughes, "QuickCheck: A Lightweight Tool for Random Testing of Haskell Programs", ICFP 2000. The paper that started property-based testing.
- Andreas Zeller and others, [The Fuzzing Book](https://www.fuzzingbook.org/), free online under CC BY-NC-SA 4.0. Interactive chapters on fuzzing, mutation analysis and metamorphic testing.
- Martin Fowler, [Mocks Aren't Stubs](https://martinfowler.com/articles/mocksArentStubs.html) and [The Practical Test Pyramid](https://martinfowler.com/articles/practical-test-pyramid.html) (by Ham Vocke), free articles.
- Titus Winters, Tom Manshreck and Hyrum Wright (editors), [Software Engineering at Google](https://abseil.io/resources/swe-book), free to read online. The chapters on testing, test doubles and larger testing.
- Edsger W. Dijkstra, [Notes on Structured Programming (EWD249)](https://www.cs.utexas.edu/~EWD/ewd02xx/EWD249.PDF), the source of the remark about testing and the presence of bugs.
