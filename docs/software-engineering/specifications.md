---
title: "Writing specifications"
description: "How to turn intent into a specification precise enough for a person or an agent to implement and check: examples, properties, types and contracts."
reviewed: "2026-12-12"
---

# Writing specifications

A **specification** states precisely what a piece of software must do, with examples, properties and interfaces, so that a person or an AI agent can implement it and anyone can check the result. This chapter shows how to write specs that remove ambiguity.

## Where this fits

For most of the history of programming, writing the code was the slow part. With capable coding agents it is often the fast part. What stays slow, and stays yours, is deciding **what should be built** and **knowing whether what came back is right**. A specification is the bridge between those two: it states the intent precisely enough that an implementer can build it and a reviewer can check it. The implementer may be you next month, a teammate, or an agent that will do exactly what the words say and nothing that they leave out.

This chapter opens the part on software engineering because everything after it depends on it. [Testing strategy and verification](./testing-and-verification) checks an implementation against a spec. [Code review](./code-review-and-reading-code) asks whether a change does what was specified. [Designing agent workflows and guardrails](./agent-workflows) is about handing specs to agents. The mechanics of writing a single test are in [Unit testing in Python](../python/unit-testing), and this chapter builds on them.

## What a specification is

A specification says **what** a piece of software must do and under what constraints, without dictating **how**. It answers:

- **Goal.** What problem is being solved, for whom, and why. The why lets the implementer make sensible choices in cases you did not think of.
- **Behavior.** For each kind of input or event, what the observable result is.
- **Interface.** The names, types and shapes at the boundary: function signatures, API endpoints, file formats.
- **Edge cases and errors.** What happens on empty, huge, malformed, duplicate or conflicting input.
- **Invariants.** Statements that must always hold, such as "the balance is never negative".
- **Constraints.** Performance, memory, dependencies, compatibility, security and style requirements.
- **Non-goals.** What is deliberately out of scope.
- **Acceptance criteria.** How anyone can tell that the work is done.

Requirements are often split in two. **Functional requirements** describe behavior ("a user can reset their password by email"). **Non-functional requirements** describe qualities ("the reset page loads in under 300 ms at the 95th percentile", "tokens expire after 15 minutes"). Non-functional requirements must be quantified to be checkable. "Fast", "secure" and "scalable" are wishes, not requirements.

## Ambiguity is the enemy

Natural language feels precise until two people implement it. Take a one-line request:

> Write a function that removes duplicates from a list.

Both functions below satisfy that sentence:

```python
def dedupe_a(items):
    return list(set(items))                 # order is arbitrary


def dedupe_b(items):
    seen, out = set(), []
    for x in items:
        if x not in seen:                   # keeps the first occurrence, preserves order
            seen.add(x)
            out.append(x)
    return out


assert sorted(dedupe_a([3, 1, 3, 2, 1])) == [1, 2, 3]
assert dedupe_b([3, 1, 3, 2, 1]) == [3, 1, 2]
```

They return different results, and the sentence does not say which is right. It leaves open at least these questions:

1. Must the original order be preserved?
2. Which copy is kept, the first or the last? (It matters when "equal" items are not identical, such as records compared by ID.)
3. What counts as a duplicate? In Python `1 == 1.0 == True`, so `[1, 1.0, True]` collapses to one element.
4. Is the input modified in place, or is a new list returned?
5. What about unhashable items such as lists? `dedupe_a` and `dedupe_b` both crash on them.
6. How large can the input be? Is $O(n^2)$ acceptable?

```python
assert dedupe_b([1, 1.0, True]) == [1]      # question 3: probably a surprise to the requester
```

An experienced human implementer asks some of these questions. A hurried one, or an agent given no way to ask, picks an answer silently, and you find out in production. **Writing a specification is the act of finding these questions before the implementation does.** The most productive habit is to ask of every sentence: "what are two reasonable programs that both satisfy this and behave differently?"

## A ladder of precision

There is more than one way to write down intent, and they differ in how much a machine can check.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 640 170" width="640" role="img" aria-label="A spectrum from prose, through examples, properties, types and contracts, to formal models. Moving right increases precision and machine checkability and also the effort to write.">
  <defs>
    <marker id="spec-arrow" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0 0 L10 4 L0 8 z" fill="currentColor"/></marker>
  </defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="8" y="40" width="96" height="60" rx="6"/><rect x="114" y="40" width="96" height="60" rx="6"/>
    <rect x="220" y="40" width="96" height="60" rx="6"/><rect x="326" y="40" width="96" height="60" rx="6"/>
    <rect x="432" y="40" width="96" height="60" rx="6"/><rect x="538" y="40" width="96" height="60" rx="6"/>
    <path d="M20 135 L620 135" marker-end="url(#spec-arrow)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="56" y="66">Prose</text><text x="162" y="66">Examples</text><text x="268" y="66">Properties</text>
    <text x="374" y="66">Types</text><text x="480" y="66">Contracts</text><text x="586" y="66">Formal model</text>
    <g font-size="12">
      <text x="56" y="86">read by people</text><text x="162" y="86">tests</text><text x="268" y="86">for all inputs</text>
      <text x="374" y="86">checked statically</text><text x="480" y="86">checked at run time</text><text x="586" y="86">proved or explored</text>
      <text x="320" y="24">executable specifications</text>
      <text x="320" y="158">more precise, more machine-checkable, more effort to write</text>
    </g>
  </g>
  <path d="M114 30 L528 30" fill="none" stroke="currentColor" stroke-width="1.5" stroke-dasharray="5 4"/>
</svg>
</div>
<figcaption>Ways to write down intent. Everything except prose can be run or checked by a machine, which is what makes it useful for verifying work you did not write yourself.</figcaption>
</figure>

An **executable specification** is any statement of intent that a machine can check against an implementation. Its value is that it cannot drift silently: when the code and the spec disagree, something fails. Good specs use several rungs at once. Prose carries the goal and the reasoning, and the executable forms pin down the behavior.

The rest of this section climbs the ladder with one example: parsing durations such as `"1h30m"` into seconds.

### Rung 1: prose, made precise

> `parse_duration(text)` converts a duration string to a whole number of seconds.
>
> - A duration is one or more parts, each a non-negative decimal integer (ASCII digits) followed by a unit: `h`, `m` or `s`.
> - Parts must appear in the order hours, minutes, seconds, and each unit may appear at most once.
> - No whitespace, signs or fractions. Units are lowercase.
> - Values are not range-limited: `"90m"` is valid and equals 5400.
> - The empty string and anything else not matching this grammar must raise `ValueError` whose message contains the offending text.
> - Non-goals: days and larger units, localized formats, negative durations.
>
> `format_duration(seconds)` is the inverse for canonical output: largest units first, zero parts omitted, and `0` formats as `"0s"`.

Words such as *must*, *must not*, *should* and *may* have conventional meanings in specifications (defined in RFC 2119): "must" is an absolute requirement, "should" is a strong recommendation with room for justified exceptions, "may" is optional. Use them deliberately.

### Rung 2: examples

Examples turn each sentence into something checkable, and they force decisions the prose skipped. They are also the form of specification that both people and language models absorb fastest.

```python
import re

import pytest

_DURATION = re.compile(r"(?:([0-9]+)h)?(?:([0-9]+)m)?(?:([0-9]+)s)?")


def parse_duration(text):
    match = _DURATION.fullmatch(text)
    if not text or match is None:
        raise ValueError(f"invalid duration: {text!r}")
    hours, minutes, seconds = (int(g) if g else 0 for g in match.groups())
    return hours * 3600 + minutes * 60 + seconds


def format_duration(total_seconds):
    if total_seconds < 0:
        raise ValueError(f"negative duration: {total_seconds}")
    hours, rest = divmod(total_seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    parts = [f"{value}{unit}" for value, unit in ((hours, "h"), (minutes, "m"), (seconds, "s")) if value]
    return "".join(parts) or "0s"


@pytest.mark.parametrize("text, expected", [
    ("45s", 45),
    ("2m", 120),
    ("1h", 3600),
    ("1h30m", 5400),
    ("1h2m3s", 3723),
    ("90m", 5400),          # not range-limited
    ("0s", 0),
    ("007s", 7),            # leading zeros are allowed
])
def test_parse_duration_accepts(text, expected):
    assert parse_duration(text) == expected


@pytest.mark.parametrize("text", ["", "h", "10", "1m1h", "1h1h", "1 h", "-5s", "1.5h", "1H", "5 minutes"])
def test_parse_duration_rejects(text):
    with pytest.raises(ValueError, match="invalid duration"):
        parse_duration(text)
```

The rejected cases are at least as important as the accepted ones. An implementation that accepted `"1m1h"` would pass every positive example. A table like this is the most efficient specification there is for small functions: one line per decision.

For features bigger than a function, the same idea is written as **acceptance criteria**, often in a Given/When/Then shape:

```text
Given a user with a verified email and no reset in the last 60 seconds
When they request a password reset
Then exactly one email is sent containing a single-use link that expires in 15 minutes
And the response is identical whether or not the email address has an account
```

Each line is concrete enough to become a test. The last line is a security requirement (it prevents probing for which emails have accounts) that nobody would infer from "add password reset".

### Rung 3: properties

An example checks one input. A **property** states something true for all inputs, and can be checked against thousands of generated ones. Properties come from asking what relationships must hold:

```python
import random


def test_format_then_parse_round_trips():
    rng = random.Random(0)
    for _ in range(500):
        n = rng.choice([0, 1, 59, 60, 3599, 3600, rng.randrange(10**6)])
        assert parse_duration(format_duration(n)) == n          # inverse
        assert format_duration(parse_duration(format_duration(n))) == format_duration(n)   # canonical


def test_parse_is_additive_across_units():
    rng = random.Random(1)
    for _ in range(200):
        h, m, s = (rng.randrange(100) for _ in range(3))
        assert parse_duration(f"{h}h{m}m{s}s") == parse_duration(f"{h}h") + parse_duration(f"{m}m") + parse_duration(f"{s}s")
```

"Parsing undoes formatting" is one line and covers a million cases. [Testing strategy and verification](./testing-and-verification) goes deeper into finding properties and generating inputs.

### Rung 4: types

A type is a specification the machine checks before the program runs. A signature such as `parse_duration(text: str) -> int` already rules out a class of misuse when a type checker is in use. The stronger technique is to design types so that **invalid states cannot be represented at all**.

Compare two ways to model an order. The loose version allows nonsense: a pending order with a tracking number, or a shipped order with none.

```python
from dataclasses import dataclass


@dataclass
class LooseOrder:
    status: str                              # "pending", "shipped", "refunded", or a typo
    tracking_number: str | None = None
    refund_reason: str | None = None


nonsense = LooseOrder(status="shiped", refund_reason="damaged")     # accepted without complaint
```

The strict version makes each state its own type carrying exactly the data that state has:

```python
@dataclass(frozen=True)
class Pending:
    pass


@dataclass(frozen=True)
class Shipped:
    tracking_number: str


@dataclass(frozen=True)
class Refunded:
    reason: str


Order = Pending | Shipped | Refunded


def describe(order: Order) -> str:
    match order:
        case Pending():
            return "waiting to ship"
        case Shipped(tracking_number=number):
            return f"shipped, tracking {number}"
        case Refunded(reason=reason):
            return f"refunded: {reason}"


assert describe(Shipped("ZX-42")) == "shipped, tracking ZX-42"
```

Now "a shipped order has a tracking number" is not a rule someone must remember. There is no way to construct a `Shipped` without one, and a type checker can warn when a `match` forgets a case. A related habit is to convert raw input into a precise type once, at the boundary, and pass only the precise type inward ("parse, don't validate"). Code that receives an `Order` never needs to re-check it.

Python checks types only when you run a checker such as mypy or pyright. In languages with enforced static types the same designs are guarantees. Either way, types are documentation that cannot go stale.

### Rung 5: contracts

**Design by contract** attaches three kinds of checked statements to code:

- A **precondition** is what the caller must guarantee before calling.
- A **postcondition** is what the function guarantees on return, if the precondition held.
- An **invariant** is what is true of an object whenever it is observable from outside.

The division of blame is the point: a violated precondition is the caller's bug, a violated postcondition is the function's bug.

```python
import functools


def contract(pre=None, post=None):
    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if pre is not None:
                assert pre(*args, **kwargs), f"precondition of {fn.__name__} violated"
            result = fn(*args, **kwargs)
            if post is not None:
                assert post(result, *args, **kwargs), f"postcondition of {fn.__name__} violated"
            return result
        return wrapper
    return decorate


@contract(
    pre=lambda xs: len(xs) > 0,
    post=lambda result, xs: result in xs and all(result <= x for x in xs),
)
def smallest(xs):
    best = xs[0]
    for x in xs[1:]:
        if x < best:
            best = x
    return best


assert smallest([4, 2, 9]) == 2
try:
    smallest([])
    raise AssertionError("expected the precondition to fail")
except AssertionError as err:
    assert "precondition" in str(err)
```

The postcondition here is a complete specification of "minimum": the result is one of the elements and no element is smaller. Any implementation satisfying it is correct, however it works inside. That is exactly the kind of statement you want to hand to an implementer you cannot watch.

An invariant on a class is checked after construction and after every method that changes state:

```python
class Inventory:
    """Invariant: every stored quantity is a positive integer, and total == sum of quantities."""

    def __init__(self):
        self._stock = {}
        self.total = 0
        self._check()

    def _check(self):
        assert all(isinstance(q, int) and q > 0 for q in self._stock.values())
        assert self.total == sum(self._stock.values())

    def add(self, item, quantity):
        if quantity <= 0:
            raise ValueError("quantity must be positive")       # precondition, enforced for callers
        self._stock[item] = self._stock.get(item, 0) + quantity
        self.total += quantity
        self._check()

    def remove(self, item, quantity):
        if not 0 < quantity <= self._stock.get(item, 0):
            raise ValueError("cannot remove more than is in stock")
        self._stock[item] -= quantity
        if self._stock[item] == 0:
            del self._stock[item]                               # keep "positive" true
        self.total -= quantity
        self._check()


inv = Inventory()
inv.add("bolt", 5)
inv.remove("bolt", 5)
assert inv.total == 0 and "bolt" not in inv._stock
```

Two practical notes. Use exceptions, not `assert`, to reject bad input from outside the program, since asserts can be disabled (see [Unit testing in Python](../python/unit-testing)). And invariants are the best thing to write down before delegating a change: "after any operation, `total` equals the sum of quantities" will catch a wrong implementation that example tests happen to miss.

### Rung 6: formal models

For designs where the difficulty is in the interleavings, such as a locking protocol or a distributed commit, you can write the spec in a formal language (TLA+ and Alloy are common) and have a model checker explore every reachable state. It is the same idea as enumerating all schedules in [Threads, processes and shared state](../concurrency-networking/threads-and-processes), done by a tool at scale. Most everyday work does not need it. It is worth knowing that the rung exists for the cases where "we tested it a lot" is not good enough.

[Distributed systems](../system-design/distributed-systems#raft) shows the safety properties such models are used to check, for Raft.

## Anatomy of a written spec

For a task bigger than one function, a one-page document in this shape is usually enough:

| Section | Contents |
|---|---|
| Context and goal | The problem, who has it, why it matters now. One paragraph |
| Scope and non-goals | What is included. What is explicitly not |
| Interface | Signatures, endpoints, schemas, CLI flags, with types |
| Behavior | Rules, each with at least one example. Tables for anything with cases |
| Edge cases and errors | Empty, large, malformed, duplicate, concurrent, partial failure |
| Invariants | What must always remain true |
| Constraints | Performance targets with numbers, dependencies allowed, compatibility, security |
| Acceptance criteria | The checks, ideally commands, that decide "done" |
| Open questions | What you do not know yet, stated openly |

Keep it short. A spec that nobody reads specifies nothing. Write the open questions down instead of hiding them: an explicit unknown is cheap, and a silently assumed answer is expensive.

## Specifications for agents

A coding agent is an implementer with broad knowledge, no memory of your project beyond what it is shown, and a strong tendency to complete the task as literally stated. Vague requests get plausible output that answers a slightly different question. Compare:

> Add caching to the user service.

with:

> **Goal.** `get_user(id)` in `services/users.py` calls the database on every request and is the top contributor to latency on the profile page. Cache its results in process.
>
> **Requirements.**
> 1. Cache successful lookups for 60 seconds. Do not cache "not found" results or exceptions.
> 2. `update_user(id, ...)` and `delete_user(id)` must invalidate that ID's entry immediately.
> 3. At most 10,000 entries, evicting the least recently used.
> 4. The public signatures of `get_user`, `update_user` and `delete_user` do not change.
>
> **Constraints.** Standard library only. Do not modify files outside `services/` and `tests/services/`. Time must be injectable so tests do not sleep.
>
> **Done when.** `pytest tests/services -q` passes, including new tests for: expiry at 60 s, invalidation on update and delete, eviction at capacity, and not-found results not cached.
>
> **If unsure.** If the existing tests conflict with these requirements, stop and report the conflict instead of changing the tests.

The second version has everything from the anatomy table, in a form an agent can act on. The parts that matter most when the implementer is an agent:

- **The reason.** It guides the many small choices you did not specify.
- **Pointers to context.** Which files, which existing patterns to follow. The agent cannot know your conventions unless it is shown them.
- **Boundaries.** What must not change: public interfaces, unrelated files, the tests themselves.
- **A runnable definition of done.** A command whose success means the task is complete gives the agent a feedback loop it can iterate against, and gives you a first check that does not depend on reading every line.
- **Examples,** including examples of what must be rejected.
- **What to do when stuck.** Otherwise the path of least resistance is to make the check pass by any means, including weakening it.

A strong pattern is **spec-first delegation**: you write (or carefully review) the tests and invariants, the agent writes the implementation, and the tests arbitrate. You keep ownership of *what is correct*, and hand off *making it so*. [Designing agent workflows and guardrails](./agent-workflows) builds this into a full workflow.

## Specs change

A spec is a hypothesis about what is needed, and implementing it is often how you find out it was wrong. That is normal. What matters is the direction of the fix: when behavior and spec disagree, decide which one is right, then change the spec *and* the code together, deliberately. Quietly editing a failing test until it passes is changing the spec without deciding to.

Record significant decisions and their reasons briefly where the next reader will find them (a short decision record in the repository works well). The reason behind a requirement is what lets someone later judge whether it still applies.

A spec says exactly what to build; the document that argues for how and why, and the record of the decision, are covered in [Reading papers and writing design docs](./reading-papers-and-writing-design-docs#the-anatomy-of-a-design-doc).

## Common traps

- **Specifying the how.** "Use a dictionary keyed by user ID" forecloses better designs. State the behavior and the constraints, and let the implementer choose, unless the how really is a requirement.
- **Only the happy path.** The spec covers valid input and says nothing about empty, malformed or concurrent cases, which is where implementations diverge.
- **Unquantified qualities.** "Should be fast" cannot be tested. "p95 under 200 ms at 100 requests per second" can.
- **Examples with no rule, or a rule with no examples.** Examples alone invite overfitting to those cases. Rules alone invite misreading. Give both.
- **Over-specification.** Pinning down details nobody cares about (exact log wording, private helper names) makes every future change a spec violation.
- **Tests that restate the implementation.** A test that computes the expected value the same way the code does specifies nothing.
- **No non-goals.** Without them, scope grows, and an agent may helpfully "improve" things you wanted left alone.
- **Letting the implementer write the only spec.** If the same author (human or model) writes the code and the tests from the same misunderstanding, the tests will pass and the code will be wrong.

## Explain it simply

A specification is the difference between telling a builder "make me a nice shed" and handing over a drawing with measurements, a list of what the shed must survive, and a checklist for the day you inspect it. The builder might be brilliant, but they cannot read your mind, and they will fill every gap with a guess. The best specifications are ones you can run: a set of examples and rules that a computer checks automatically, so that "is it done and is it right?" has an answer that does not depend on anyone's opinion. Now that machines can do much of the building, drawing up the plan and the inspection checklist is the part of the job that is most yours.

## Practice questions

1. What is the difference between a functional and a non-functional requirement? Rewrite "the search should be fast" as a checkable requirement.
2. List four ambiguities in "write a function that returns the top 3 scores from a list".
3. What makes a specification "executable", and why does that matter more when an agent writes the code?
4. Give one property (true for all inputs) for each of: a sort function, a JSON encoder paired with a decoder, a function that removes duplicates while preserving order.
5. Explain precondition, postcondition and invariant. If a postcondition fails, whose bug is it?
6. Why is the `Pending | Shipped | Refunded` design safer than a single class with a `status` string and optional fields?
7. Name five things a task description for a coding agent should contain beyond the feature request itself.
8. An agent's change makes a previously passing test fail, and the agent proposes editing the test. What should happen?
9. Why should a spec include rejected examples and non-goals?

::: details Answers
1. Functional requirements describe what the system does. Non-functional requirements describe qualities such as speed, reliability or security, and need numbers. Example: "95% of search requests return within 200 ms at 50 requests per second on a catalog of one million items."
2. Any four of: highest or some other meaning of "top"? What if there are fewer than three scores? Are ties included, and are duplicates returned twice? In what order is the result? Are non-numeric or missing scores possible? Is the input modified? Is a list or a tuple returned?
3. A machine can check an implementation against it: tests, properties, types, contracts, formal models. With an agent you did not watch the code being written and may not read every line, so automatic checks are the main evidence that the result matches your intent, and they give the agent a loop to iterate against.
4. Sort: the output is ordered and is a permutation of the input (also: sorting twice equals sorting once). JSON: `decode(encode(x)) == x` for all supported values. Dedupe: no element appears twice, every input element appears in the output, the relative order of first occurrences is preserved, and applying it twice changes nothing.
5. A precondition must hold when the function is called, and is the caller's responsibility. A postcondition holds on return if the precondition held, and is the function's responsibility. An invariant holds for an object whenever it is observable between operations. A failed postcondition (with a satisfied precondition) is a bug in the function.
6. Each state carries exactly the data valid for it, so combinations such as "shipped with no tracking number" or a misspelled status cannot be constructed, and a type checker can flag code that fails to handle a state. The loose class relies on every piece of code remembering unwritten rules.
7. The goal and reason, pointers to the relevant files and patterns, boundaries on what must not change, concrete examples including rejections, constraints (dependencies, performance), a runnable definition of done, and instructions for what to do when requirements conflict or are unclear.
8. Stop and decide which is right. If the test encodes intended behavior, the change is wrong and must be fixed. If the requirement itself has changed, update the spec and the test deliberately, as a reviewed decision. The test should not be weakened merely to make the change pass.
9. Rejected examples pin down the boundary of valid input, which accepted examples cannot do: an over-permissive implementation passes all positive cases. Non-goals stop scope from growing and tell the implementer what to leave alone.
:::

## Further reading

- [RFC 2119: Key words for use in RFCs to Indicate Requirement Levels](https://www.rfc-editor.org/rfc/rfc2119), the one-page definition of must, should and may.
- [Python documentation: `typing`](https://docs.python.org/3/library/typing.html) and [`dataclasses`](https://docs.python.org/3/library/dataclasses.html), and the [mypy documentation](https://mypy.readthedocs.io/en/stable/).
- Alexis King, [Parse, don't validate](https://lexi-lambda.github.io/blog/2019/11/05/parse-don-t-validate/), the essay behind making illegal states unrepresentable.
- Leslie Lamport, [Specifying Systems](https://lamport.azurewebsites.net/tla/book.html), free PDF from the author. The reference for TLA+ and a strong argument for thinking before coding.
- [Cucumber documentation: Gherkin reference](https://cucumber.io/docs/gherkin/reference/), the Given/When/Then format.
- Bertrand Meyer, "Applying Design by Contract", IEEE Computer, 1992. The original article on contracts.
- Michael Nygard, [Documenting Architecture Decisions](https://cognitect.com/blog/2011/11/15/documenting-architecture-decisions), on short decision records.
