---
title: "Python language features"
description: "How Python's core machinery works: iterators and generators, decorators, context managers, dunder methods, dataclasses, exceptions and type hints."
---

# Python language features

Python has a small set of protocols, agreements about which special methods an object provides, that the language itself calls for you. A `for` loop calls `__iter__` and `__next__`, a `with` block calls `__enter__` and `__exit__`, `==` calls `__eq__`, and `@something` above a function just passes that function to another function. This chapter builds each of these from the ground up so that decorators, generators, context managers and dataclasses stop looking like magic syntax and start looking like ordinary objects and function calls.

## Where this fits

The earlier chapters of this part covered what Python's values are and how they behave: [names and references](./references-and-copies), [numbers and equality](./numbers-and-truthiness), [loops, scope and closures](./iteration-and-scope), and the [standard library](./standard-library). This chapter covers the mechanisms you use to build your own abstractions on top of those values. It explains how `functools.cache` (a decorator) works, why `zip` and `map` are lazy (iterators), how `asyncio` grew out of generators (see [Async and event loops](../concurrency-networking/async-and-event-loops)), and why a dictionary key must keep the same hash (the data model). Almost every Python library you read, from pytest to PyTorch, leans on these features.

One idea runs through the whole chapter: **Python syntax is translated into method calls on objects.** Once you know which method a piece of syntax calls, you can predict what it does and make your own objects take part.

| Syntax | What Python calls |
|---|---|
| `for x in obj` | `iter(obj)`, then `next(...)` repeatedly |
| `with obj as v` | `obj.__enter__()`, later `obj.__exit__(...)` |
| `@deco` above `def f` | `f = deco(f)` |
| `a == b`, `a + b`, `len(a)`, `a[i]` | `a.__eq__(b)`, `a.__add__(b)`, `a.__len__()`, `a.__getitem__(i)` |
| `obj.attr` where `attr` is a property | `type(obj).__dict__["attr"].__get__(obj, type(obj))` |

## Iterators: the protocol behind `for`

### Iterables and iterators are different things

An **iterable** is anything you can loop over: a list, a string, a dict, a file, a range. An **iterator** is the object that does the walking. It remembers a position and hands out one item each time you ask.

- An iterable has `__iter__`, which returns a fresh iterator.
- An iterator has `__next__`, which returns the next item or raises `StopIteration` when it is done. An iterator also has `__iter__`, which returns itself, so an iterator is iterable too.

The built-ins `iter(x)` and `next(it)` call those two methods.

<figure>
<svg viewBox="0 0 360 160" width="360" role="img" aria-label="An iterable produces an iterator via iter; calling next on the iterator yields 1, 2, 3, then raises StopIteration">
  <defs><marker id="lfArrA" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="15" width="120" height="46" rx="4"/>
    <rect x="210" y="15" width="140" height="46" rx="4"/>
    <path d="M130 38 L205 38" marker-end="url(#lfArrA)"/>
    <path d="M280 61 L280 97" marker-end="url(#lfArrA)"/>
    <rect x="10" y="102" width="340" height="40" rx="4" stroke-dasharray="4 3"/>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle">
    <text x="70" y="35">iterable</text>
    <text x="70" y="52" font-size="12">[1, 2, 3]</text>
    <text x="168" y="31" font-size="12">iter()</text>
    <text x="280" y="35">iterator</text>
    <text x="280" y="52" font-size="12">holds a position</text>
    <text x="318" y="84" font-size="12">next()</text>
    <text x="180" y="127">1, 2, 3, StopIteration</text>
  </g>
</svg>
<figcaption>The list never changes and can hand out any number of iterators. Each iterator walks once and then is used up.</figcaption>
</figure>

A `for` loop is a `while` loop over this protocol:

```python
def manual_for(iterable, body):
    """What `for x in iterable: body(x)` does."""
    it = iter(iterable)              # calls iterable.__iter__()
    while True:
        try:
            x = next(it)             # calls it.__next__()
        except StopIteration:
            break
        body(x)


seen = []
manual_for("abc", seen.append)
assert seen == ["a", "b", "c"]

it = iter([1, 2, 3])
assert next(it) == 1
assert next(it) == 2
assert list(it) == [3]               # the rest
assert list(it) == []                # used up: an iterator walks once
assert next(it, "done") == "done"    # a default instead of StopIteration
assert iter(it) is it                # an iterator is its own iterator
```

The split matters because the container and the walk are separate. You can have two loops over the same list at the same time (say, nested loops comparing all pairs) because each gets its own iterator. An iterator, by contrast, is single-use.

### Writing an iterator by hand

A class becomes an iterator by implementing both methods:

```python
class Countdown:
    """Iterator over n, n-1, ..., 1."""

    def __init__(self, n):
        self.current = n

    def __iter__(self):
        return self

    def __next__(self):
        if self.current <= 0:
            raise StopIteration
        value = self.current
        self.current -= 1
        return value


cd = Countdown(3)
assert list(cd) == [3, 2, 1]
assert list(cd) == []                # it is an iterator, so it is used up
```

Usually you want an iterable that can be looped over many times. Then `__iter__` should return a **new** iterator each time, and the simplest way to write that iterator is a generator (next section):

```python
class CountdownRange:
    """Iterable: every loop starts a fresh countdown."""

    def __init__(self, n):
        self.n = n

    def __iter__(self):
        current = self.n
        while current > 0:
            yield current
            current -= 1


r = CountdownRange(3)
assert list(r) == [3, 2, 1]
assert list(r) == [3, 2, 1]          # works again
```

`iter` has a second form worth knowing: `iter(callable, sentinel)` calls the function repeatedly until it returns the sentinel. It turns "read until empty" loops into iterators.

```python
chunks = ["ab", "cd", ""]
read_chunk = iter(chunks).__next__           # stands in for something like f.read(2)
assert list(iter(read_chunk, "")) == ["ab", "cd"]
```

## Generators

### `yield` pauses a function

Writing `__next__` by hand means saving your position in attributes. A **generator function** lets Python save it for you. Any function containing `yield` is a generator function. Calling it does not run the body. It returns a **generator object**, which is an iterator. Each `next()` runs the body until the next `yield`, hands out that value, and freezes the whole frame (local variables and the current line) until the next call. When the body returns, the generator raises `StopIteration`.

```python
log = []


def countdown_gen(n):
    log.append("start")
    while n > 0:
        log.append(f"yield {n}")
        yield n
        n -= 1
    log.append("end")


g = countdown_gen(2)
assert log == []                     # calling it ran nothing
assert next(g) == 2
assert log == ["start", "yield 2"]   # ran up to the first yield, then paused
assert next(g) == 1
try:
    next(g)
    finished = False
except StopIteration:
    finished = True
assert finished and log[-1] == "end"
```

The generator version of `Countdown` is four lines with no class and no explicit `StopIteration`. That is the usual reason to reach for `yield`: it is the easiest way to write an iterator.

### Laziness: work happens only when someone asks

Because a generator computes one item per `next()`, it can describe sequences that would be too large, or infinite, to build as a list. The consumer decides how much work happens.

```python
from itertools import islice


def naturals():
    n = 0
    while True:                      # infinite, and that is fine
        yield n
        n += 1


def squares_of(numbers):
    for n in numbers:
        yield n * n


def evens_only(numbers):
    for n in numbers:
        if n % 2 == 0:
            yield n


pipeline = evens_only(squares_of(naturals()))
assert list(islice(pipeline, 4)) == [0, 4, 16, 36]
```

Each stage pulls one item at a time from the stage before it. No intermediate list exists, so memory stays constant no matter how much data flows through. This is the same shape as a Unix pipe, and it is how you process a log file larger than memory: one generator reads lines, the next parses them, the next filters them.

The order of work interleaves, which surprises people the first time:

```python
trace = []


def produce():
    for i in range(2):
        trace.append(f"produce {i}")
        yield i


def consume(items):
    for x in items:
        trace.append(f"consume {x}")


consume(produce())
assert trace == ["produce 0", "consume 0", "produce 1", "consume 1"]
```

With lists, all producing would happen before any consuming. With generators, each item travels the whole pipeline before the next one is made. One consequence: if the producer raises an error halfway through, the consumer has already handled the earlier items.

A **generator expression** is the one-line form, `(x * x for x in xs)`, covered in [Iteration, scope and containers](./iteration-and-scope#generator-expressions). Use it when the body is a single expression.

### `yield from`: delegating to another iterable

`yield from iterable` yields every item of another iterable, as if you had written the loop yourself. It shines in recursive generators:

```python
def flatten(nested):
    """Yield the leaves of arbitrarily nested lists, left to right."""
    for item in nested:
        if isinstance(item, list):
            yield from flatten(item)
        else:
            yield item


assert list(flatten([1, [2, [3, 4]], [], 5])) == [1, 2, 3, 4, 5]


def inorder(node):
    """In-order traversal of a tree stored as (left, value, right) tuples."""
    if node is None:
        return
    left, value, right = node
    yield from inorder(left)
    yield value
    yield from inorder(right)


tree = ((None, 1, None), 2, ((None, 3, None), 4, None))
assert list(inorder(tree)) == [1, 2, 3, 4]
```

`yield from` does more than the loop: it also forwards `send()` and `close()` to the inner generator, and it evaluates to the inner generator's `return` value. That last part is how the original generator-based coroutines passed results back up, before `async` and `await` gave them their own syntax.

```python
def inner():
    yield 1
    return "inner result"            # becomes StopIteration.value


def outer():
    result = yield from inner()
    yield result


assert list(outer()) == [1, "inner result"]
```

### `send` and `close`, briefly

A generator can also receive values. `yield` is an expression, and `gen.send(value)` resumes the generator with `value` as the result of the paused `yield`. You must first advance to the first `yield` with `next(gen)`, which is called priming.

```python
def running_average():
    total, count, average = 0.0, 0, None
    while True:
        value = yield average        # hand out average, receive the next value
        total += value
        count += 1
        average = total / count


avg = running_average()
next(avg)                            # prime: run to the first yield
assert avg.send(10) == 10.0
assert avg.send(20) == 15.0
assert avg.send(30) == 20.0
```

`gen.close()` raises `GeneratorExit` at the paused `yield`, so `finally` blocks inside the generator run. That makes cleanup reliable even when the consumer stops early.

```python
cleanup = []


def numbered_lines():
    try:
        for i in range(1000):
            yield f"line {i}"
    finally:
        cleanup.append("closed")


lines = numbered_lines()
assert next(lines) == "line 0"
lines.close()                        # stop early
assert cleanup == ["closed"]
```

Plain iteration never needs `send`. Today it matters mainly because it explains where `async def` coroutines came from: a coroutine is a generator-like object that the event loop resumes with `send`.

### `itertools` patterns

The [standard-library chapter](./standard-library#itertools) covers `itertools` functions one by one. Here are the patterns that come from thinking of them as lazy pipeline stages:

```python
from itertools import chain, count, islice, takewhile, tee


# Take the first n items of anything, even an infinite iterator.
assert list(islice(count(10, 5), 3)) == [10, 15, 20]

# Stop at the first item that fails a test (unlike filter, which keeps going).
assert list(takewhile(lambda x: x < 10, count(1, 4))) == [1, 5, 9]

# Process several sources as one stream without concatenating them.
assert sum(chain(range(3), [10], (x for x in [100]))) == 113


def chunked(iterable, size):
    """Groups of `size` (the last may be short). itertools.batched does this in 3.12+."""
    it = iter(iterable)
    while batch := list(islice(it, size)):
        yield batch


assert list(chunked(range(7), 3)) == [[0, 1, 2], [3, 4, 5], [6]]


# Sliding windows over a one-pass iterator: tee makes independent copies.
a, b = tee(iter([1, 2, 3, 4]))
next(b)
assert list(zip(a, b)) == [(1, 2), (2, 3), (3, 4)]
```

`chunked` relies on a fact from the protocol: `islice(it, size)` keeps advancing the **same** iterator `it`, so each call starts where the last one stopped. If you passed the list itself, every call would start over at the beginning.

## Decorators

### Functions are objects

A function in Python is an ordinary object. You can store it in a variable, put it in a dict, pass it to another function, and return it from a function. A function defined inside another function can read the outer function's variables even after the outer function has returned; that combination of function plus captured variables is a **closure** ([Iteration, scope and containers](./iteration-and-scope#closures-capture-variables-not-values) covers the capture rules).

```python
def make_multiplier(k):
    def multiply(x):
        return k * x                 # k is captured from the enclosing call
    return multiply


triple = make_multiplier(3)
assert triple(5) == 15
assert triple.__closure__[0].cell_contents == 3     # the captured variable
ops = {"double": make_multiplier(2), "triple": triple}
assert ops["double"](7) == 14
```

### A decorator is a function that takes a function and returns one

Put those two ideas together. A decorator takes a function, builds a closure around it that adds some behavior, and returns the closure. The `@` line is shorthand for reassigning the name:

```python
def shout(func):
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs).upper()
    return wrapper


@shout
def greet(name):
    return f"hello, {name}"


# Exactly the same as:  greet = shout(greet)
assert greet("ada") == "HELLO, ADA"
```

<figure>
<svg viewBox="0 0 360 160" width="360" role="img" aria-label="Before decorating, the name greet points to the original function. After decorating, greet points to wrapper, which holds the original in its closure">
  <defs><marker id="lfArrB" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="30" width="60" height="30" rx="4"/>
    <rect x="120" y="30" width="120" height="30" rx="4"/>
    <path d="M70 45 L115 45" marker-end="url(#lfArrB)"/>
    <rect x="10" y="112" width="60" height="30" rx="4"/>
    <rect x="110" y="112" width="90" height="30" rx="4"/>
    <rect x="250" y="112" width="100" height="30" rx="4"/>
    <path d="M70 127 L105 127" marker-end="url(#lfArrB)"/>
    <path d="M200 127 L245 127" marker-end="url(#lfArrB)"/>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle">
    <text x="10" y="20" text-anchor="start" font-size="12">before</text>
    <text x="40" y="50">greet</text>
    <text x="180" y="50">original greet</text>
    <text x="10" y="102" text-anchor="start" font-size="12">after greet = shout(greet)</text>
    <text x="40" y="132">greet</text>
    <text x="155" y="132">wrapper</text>
    <text x="300" y="132">original</text>
    <text x="225" y="156" font-size="12">func</text>
  </g>
</svg>
<figcaption>Decorating rebinds the name to the wrapper. The original function still exists, reachable only through the wrapper's closure variable <code>func</code>.</figcaption>
</figure>

Three details make the pattern work in general:

- **`*args, **kwargs`** lets the wrapper accept any arguments and forward them unchanged, so one decorator fits any function (see [Parameters](#parameters-args-kwargs-and-markers) below).
- **The wrapper returns the result** of `func(...)`. Forgetting `return` is the most common decorator bug: the decorated function silently returns `None`.
- **The decorator runs once, at definition time.** `shout(greet)` executes when Python reaches the `def`, usually at import. The wrapper runs on every call.

### `functools.wraps`: keep the function's identity

The wrapper replaces the original, so the decorated function reports the wrapper's name and docstring. That breaks debugging output, documentation tools and anything that looks functions up by name. `functools.wraps(func)` copies `__name__`, `__doc__`, `__module__` and friends onto the wrapper, and stores the original as `__wrapped__`.

```python
import functools


def plain_deco(func):
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)
    return wrapper


def careful_deco(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)
    return wrapper


@plain_deco
def area(r):
    """Area of a circle."""
    return 3.14159 * r * r


@careful_deco
def perimeter(r):
    """Perimeter of a circle."""
    return 2 * 3.14159 * r


assert area.__name__ == "wrapper" and area.__doc__ is None       # identity lost
assert perimeter.__name__ == "perimeter"
assert perimeter.__doc__ == "Perimeter of a circle."
assert perimeter.__wrapped__(1) == 2 * 3.14159                   # the undecorated original
```

Use `@functools.wraps` in every decorator you write. It costs one line.

### Decorators with arguments

`@retry(times=3)` has a call in it. Python evaluates `retry(times=3)` first, and whatever that returns is the actual decorator. So a decorator with arguments is a function that **returns a decorator**: three nested levels.

```python
import functools


def retry(times, exceptions=(Exception,)):
    """Call the function up to `times` times while it raises one of `exceptions`."""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(1, times + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions:
                    if attempt == times:
                        raise                # out of attempts: re-raise the last error
        return wrapper
    return decorator


calls = {"n": 0}


@retry(times=3, exceptions=(ConnectionError,))
def flaky_fetch():
    calls["n"] += 1
    if calls["n"] < 3:
        raise ConnectionError("temporary")
    return "data"


assert flaky_fetch() == "data" and calls["n"] == 3


@retry(times=2, exceptions=(ConnectionError,))
def always_fails():
    raise ConnectionError("down")


try:
    always_fails()
    gave_up = False
except ConnectionError:
    gave_up = True
assert gave_up
```

Read the levels from the outside in: `retry` receives the settings, `decorator` receives the function, `wrapper` receives each call's arguments. Each inner level can see everything from the levels outside it. A real retry adds a delay between attempts (often exponential backoff with jitter) and retries only errors that are actually temporary; retrying a `ValueError` from bad input just fails three times.

### Stacking decorators

Stacked decorators apply bottom-up: the one nearest the `def` wraps first.

```python
def tag(name):
    def decorator(func):
        @functools.wraps(func)
        def wrapper():
            return f"<{name}>{func()}</{name}>"
        return wrapper
    return decorator


@tag("b")
@tag("i")
def word():
    return "hi"


# Same as: word = tag("b")(tag("i")(word))
assert word() == "<b><i>hi</i></b>"
```

Order matters when the behaviors interact. A cache placed outside a timer skips the timing on cache hits; placed inside, every call is timed.

### Common uses

Decorators fit any behavior that wraps a call without caring what the call does. Four standard ones:

```python
import functools
import time

# 1. Timing: measure each call.
timings = []


def timed(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:                                   # record even if func raises
            timings.append((func.__name__, time.perf_counter() - start))
    return wrapper


@timed
def busy(n):
    return sum(range(n))


assert busy(1000) == 499500
assert timings[0][0] == "busy" and timings[0][1] >= 0


# 2. Caching: remember results by argument (functools.cache does this for real).
def memoize(func):
    memo = {}

    @functools.wraps(func)
    def wrapper(*args):
        if args not in memo:
            memo[args] = func(*args)
        return memo[args]
    return wrapper


@memoize
def slow_fib(n):
    return n if n < 2 else slow_fib(n - 1) + slow_fib(n - 2)


assert slow_fib(60) == 1548008755920      # fast because the recursive calls hit the memo


# 3. Registration: record the function somewhere and return it unchanged.
HANDLERS = {}


def handles(event):
    def decorator(func):
        HANDLERS[event] = func
        return func                         # no wrapper needed
    return decorator


@handles("signup")
def send_welcome(user):
    return f"welcome {user}"


assert HANDLERS["signup"]("ada") == "welcome ada"


# 4. Validation or access control: check before calling.
def require_positive(func):
    @functools.wraps(func)
    def wrapper(x):
        if x <= 0:
            raise ValueError(f"{func.__name__} needs a positive number, got {x}")
        return func(x)
    return wrapper


@require_positive
def log2_floor(x):
    return x.bit_length() - 1


assert log2_floor(8) == 3
```

The `memoize` example works on recursion because the recursive call `slow_fib(n - 1)` looks up the global name `slow_fib`, which now refers to the wrapper. Registration is how web frameworks map URLs to handler functions (`@app.route("/users")`) and how pytest finds fixtures.

`functools.cache` is the production version of `memoize`; the [standard-library chapter](./standard-library#functools-cache-memoization-in-one-line) covers its rules.

### Class decorators and classes as decorators

Two different ideas share the name.

A **class decorator** is a decorator applied to a class: `@deco` above `class C` means `C = deco(C)`. It usually modifies the class and returns it. `@dataclass` is the famous one.

A **class used as a decorator** is a class whose instances are callable (they define `__call__`, covered [below](#callable-objects-call)). This is handy when the wrapper needs state you want to inspect.

```python
def add_describe(cls):
    """Class decorator: add a method to the class and return it."""
    def describe(self):
        return f"{cls.__name__} with {vars(self)}"
    cls.describe = describe
    return cls


@add_describe
class Robot:
    def __init__(self, name):
        self.name = name


assert Robot("r2").describe() == "Robot with {'name': 'r2'}"


class CountCalls:
    """A class used as a decorator: each instance wraps one function."""

    def __init__(self, func):
        functools.update_wrapper(self, func)   # the wraps equivalent for an object
        self.func = func
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.func(*args, **kwargs)


@CountCalls
def ping():
    return "pong"


ping()
ping()
assert ping.calls == 2 and ping.__name__ == "ping"
```

### `@property`, `@staticmethod` and `@classmethod`

Three built-in decorators change how a function behaves when it lives in a class.

**`@property`** turns a method into an attribute that runs code when read. A setter, declared with `@name.setter`, runs code when assigned. Use it to compute derived values or to validate, without changing how callers write `obj.attr`. That last point is why Python code starts with plain public attributes: you can turn one into a property later without breaking anyone.

```python
class Temperature:
    def __init__(self, celsius):
        self.celsius = celsius               # goes through the setter below

    @property
    def celsius(self):
        return self._celsius

    @celsius.setter
    def celsius(self, value):
        if value < -273.15:
            raise ValueError("below absolute zero")
        self._celsius = value

    @property
    def fahrenheit(self):                    # computed, read-only
        return self._celsius * 9 / 5 + 32


t = Temperature(100)
assert t.fahrenheit == 212.0
t.celsius = 0
assert t.fahrenheit == 32.0
try:
    t.celsius = -300
    rejected = False
except ValueError:
    rejected = True
assert rejected
try:
    t.fahrenheit = 50                        # no setter defined
    read_only = False
except AttributeError:
    read_only = True
assert read_only
```

**`@classmethod`** receives the class as its first argument (`cls`) instead of an instance. Its main use is **alternative constructors**: different ways to build an object. Because it receives the actual class it was called on, a subclass calling it gets a subclass instance.

**`@staticmethod`** receives neither. It is a plain function that lives in the class's namespace because it belongs there logically.

```python
class Date:
    def __init__(self, year, month, day):
        self.year, self.month, self.day = year, month, day

    @classmethod
    def from_iso(cls, text):
        year, month, day = map(int, text.split("-"))
        return cls(year, month, day)         # cls, not Date: subclasses work

    @staticmethod
    def is_leap(year):
        return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


class HolidayDate(Date):
    pass


d = HolidayDate.from_iso("2024-12-25")
assert type(d) is HolidayDate and d.day == 25
assert Date.is_leap(2000) and not Date.is_leap(1900)
```

How these three work underneath is the [descriptor protocol](#descriptors-how-properties-and-methods-work), at the end of the chapter.

## Context managers

### The `with` protocol

Many resources must be released no matter how a block of code ends: a file must be closed, a lock released, a database transaction committed or rolled back. A `with` statement guarantees this. It calls `__enter__` at the start and `__exit__` at the end, whether the block finishes normally, returns early, or raises.

The translation is roughly:

```text
manager = EXPR
value = manager.__enter__()
try:
    BODY                      # with `as value` bound to the result of __enter__
except BaseException as exc:
    if not manager.__exit__(type(exc), exc, exc.__traceback__):
        raise                 # __exit__ returned false: let the error propagate
else:
    manager.__exit__(None, None, None)
```

Three points fall out of it:

- **`as` binds the return value of `__enter__`**, not the manager itself. Files return themselves, so the difference rarely shows; a lock's `__enter__` returns `True`.
- **`__exit__` receives the exception** (or three `None`s if there was none), so it can decide what to do: commit or roll back, log, translate the error.
- **If `__exit__` returns a true value, the exception is suppressed.** Returning `None` (the default) lets it propagate. Suppression is rarely what you want, so most `__exit__` methods return nothing.

```python
class Transaction:
    """Apply changes to a dict only if the whole block succeeds."""

    def __init__(self, store):
        self.store = store

    def __enter__(self):
        self.pending = dict(self.store)      # work on a copy
        return self.pending

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.store.clear()
            self.store.update(self.pending)  # commit
        # on error: drop the copy (rollback) and return None so the error propagates


accounts = {"a": 100, "b": 0}
with Transaction(accounts) as tx:
    tx["a"] -= 30
    tx["b"] += 30
assert accounts == {"a": 70, "b": 30}

try:
    with Transaction(accounts) as tx:
        tx["a"] -= 500
        raise RuntimeError("transfer failed halfway")
except RuntimeError:
    pass
assert accounts == {"a": 70, "b": 30}       # untouched: rolled back


class Ignore:
    """Suppress the given exception types (contextlib.suppress does this)."""

    def __init__(self, *types):
        self.types = types

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return exc_type is not None and issubclass(exc_type, self.types)


with Ignore(KeyError):
    {}["missing"]
# execution continues here: the KeyError was swallowed
```

### `contextlib.contextmanager`: a context manager from a generator

Writing a class with two methods is verbose for simple cases. `@contextmanager` turns a generator with exactly one `yield` into a context manager: the code before `yield` is `__enter__`, the yielded value is what `as` binds, and the code after is `__exit__`. If the block raises, the exception is re-raised **at the `yield`**, so you need `try`/`finally` for the cleanup to run.

```python
from contextlib import contextmanager


@contextmanager
def temporarily_set(obj, attr, value):
    old = getattr(obj, attr)
    setattr(obj, attr, value)
    try:
        yield obj
    finally:
        setattr(obj, attr, old)              # runs on success and on error


@contextmanager
def temporarily_set_buggy(obj, attr, value):
    old = getattr(obj, attr)
    setattr(obj, attr, value)
    yield obj                                # an error here skips the next line
    setattr(obj, attr, old)


class Config:
    debug = False


with temporarily_set(Config, "debug", True):
    assert Config.debug is True
assert Config.debug is False

try:
    with temporarily_set(Config, "debug", True):
        raise ValueError("boom")
except ValueError:
    pass
assert Config.debug is False                 # restored despite the error

try:
    with temporarily_set_buggy(Config, "debug", True):
        raise ValueError("boom")
except ValueError:
    pass
assert Config.debug is True                  # leaked: the restore never ran
Config.debug = False
```

This is where generators and context managers meet: the generator's ability to pause in the middle of a function is exactly what "run setup, let the caller do something, then run teardown" needs.

### `ExitStack`: a variable number of context managers

`with a, b, c:` works when you know the managers in advance. When you do not, say a list of files or connections whose length comes from data, `contextlib.ExitStack` collects them at run time and unwinds them in reverse order. If entering the fifth one fails, the first four are still cleaned up.

```python
from contextlib import ExitStack

events = []


@contextmanager
def resource(name, fail=False):
    if fail:
        raise OSError(f"cannot open {name}")
    events.append(f"open {name}")
    try:
        yield name
    finally:
        events.append(f"close {name}")


with ExitStack() as stack:
    handles = [stack.enter_context(resource(n)) for n in ["a", "b", "c"]]
    stack.callback(events.append, "callback")    # any cleanup function
    assert handles == ["a", "b", "c"]
assert events == ["open a", "open b", "open c", "callback", "close c", "close b", "close a"]

events.clear()
try:
    with ExitStack() as stack:
        for name, fail in [("a", False), ("b", False), ("c", True)]:
            stack.enter_context(resource(name, fail))
except OSError:
    pass
assert events == ["open a", "open b", "close b", "close a"]   # partial setup unwound
```

`stack.pop_all()` moves the registered cleanups to a new stack, which is how a function can acquire several resources and hand them to its caller only if every acquisition succeeded.

Async code has the same protocol with `__aenter__` and `__aexit__`, used through `async with`; see [Async and event loops](../concurrency-networking/async-and-event-loops).

## The data model: dunder methods

The **data model** is the list of special methods, named with double underscores ("dunder"), that Python calls to implement its syntax and built-in functions. Defining them lets your objects behave like built-in ones: print readably, compare, hash, add, index, loop. You never call them directly; you write `len(x)`, and Python calls `x.__len__()`.

### `__repr__` versus `__str__`

- **`__repr__`** is the unambiguous, developer-facing form. The interactive prompt, debuggers, containers and f-strings with `!r` use it. A good one looks like the expression that rebuilds the object.
- **`__str__`** is the readable, end-user form, used by `print` and `str()`. If you do not define it, Python falls back to `__repr__`.

Always define `__repr__`; define `__str__` only when a different user-facing form is useful.

```python
class Money:
    def __init__(self, cents, currency="USD"):
        self.cents, self.currency = cents, currency

    def __repr__(self):
        return f"Money({self.cents!r}, {self.currency!r})"

    def __str__(self):
        return f"{self.cents / 100:.2f} {self.currency}"


m = Money(1999)
assert repr(m) == "Money(1999, 'USD')"
assert str(m) == "19.99 USD"
assert f"{m}" == "19.99 USD" and f"{m!r}" == "Money(1999, 'USD')"
assert repr([m]) == "[Money(1999, 'USD')]"   # containers show the repr of their items
```

### `__eq__` and `__hash__` go together

By default, `==` on your objects means identity: two objects are equal only if they are the same object, and the hash comes from the object's identity too. Defining `__eq__` to compare by value changes the first part, and that creates an obligation for the second.

The rule a dict or set relies on is:

$$
a == b \;\Rightarrow\; \operatorname{hash}(a) = \operatorname{hash}(b)
$$

A dict finds a key by hashing it to pick a bucket and then comparing with `==` only inside that bucket. If two equal objects had different hashes, the dict would look in the wrong bucket and report the key missing, even though an equal key is stored. (The converse is not required: unequal objects may share a hash; that is a collision, which costs time but not correctness.)

So Python protects you: **a class that defines `__eq__` without `__hash__` gets `__hash__ = None` and becomes unhashable.** To make it hashable again, define `__hash__` from the same fields `__eq__` compares, usually by hashing a tuple of them.

```python
class PointEqOnly:
    def __init__(self, x, y):
        self.x, self.y = x, y

    def __eq__(self, other):
        if not isinstance(other, PointEqOnly):
            return NotImplemented
        return (self.x, self.y) == (other.x, other.y)


assert PointEqOnly(1, 2) == PointEqOnly(1, 2)
try:
    {PointEqOnly(1, 2)}
    hashable = True
except TypeError:
    hashable = False
assert not hashable                          # __eq__ alone disables hashing


class Point:
    def __init__(self, x, y):
        self.x, self.y = x, y

    def __eq__(self, other):
        if not isinstance(other, Point):
            return NotImplemented
        return (self.x, self.y) == (other.x, other.y)

    def __hash__(self):
        return hash((self.x, self.y))        # same fields as __eq__


assert len({Point(1, 2), Point(1, 2), Point(3, 4)}) == 2
assert Point(1, 2) in {Point(1, 2)}
```

The second obligation: **the fields that feed the hash must not change while the object is in a dict or set.** If they do, the object sits in the bucket for its old hash, and lookups go to the bucket for the new one.

```python
p = Point(1, 2)
places = {p}
p.x = 99                                     # mutate a hashed field
assert Point(99, 2) not in places            # searched the new bucket: not found
assert Point(1, 2) not in places             # right bucket, but no longer equal
assert p not in places                       # even the same object is lost
```

That is why Python's built-in mutable types (list, dict, set) are unhashable and why [hashable keys](./iteration-and-scope#hashable-keys) are in practice immutable ones. For your own classes, either make the hashed fields immutable (a frozen dataclass, below) or leave the class unhashable.

Returning `NotImplemented` (a special constant, not the exception `NotImplementedError`) from `__eq__` says "I do not know how to compare with that type." Python then tries the other operand's method, and if both decline, falls back to identity, so `Point(1, 2) == "hello"` is simply `False`.

### Ordering with `functools.total_ordering`

Sorting and `min`/`max` need `<`. A full set of comparisons is six methods. `functools.total_ordering` fills in `<=`, `>`, `>=` from `__eq__` and one of them, usually `__lt__`. Comparing tuples of fields gives lexicographic order for free.

```python
from functools import total_ordering


@total_ordering
class Version:
    def __init__(self, text):
        self.parts = tuple(int(p) for p in text.split("."))

    def __eq__(self, other):
        return self.parts == other.parts

    def __lt__(self, other):
        return self.parts < other.parts

    def __hash__(self):
        return hash(self.parts)

    def __repr__(self):
        return f"Version({'.'.join(map(str, self.parts))!r})"


v = [Version("1.10.0"), Version("1.2.0"), Version("1.9.3")]
assert sorted(v) == [Version("1.2.0"), Version("1.9.3"), Version("1.10.0")]   # not string order
assert Version("2.0") >= Version("1.99")
assert max(v) == Version("1.10.0")
```

The generated methods are slightly slower than handwritten ones; it rarely matters. For sorting alone you often do not need any of this: `sorted(items, key=lambda v: v.parts)` sorts by a key without the class defining order.

### Containers: `__len__`, `__getitem__`, `__contains__`

A class with `__len__` and `__getitem__` (taking indexes 0, 1, 2, ...) acts like a sequence. Python derives a lot from those two methods: `len()`, indexing, and even iteration and `in`, by calling `__getitem__` with 0, 1, 2, ... until it raises `IndexError`. Passing a slice through gives slicing as well.

```python
class Playlist:
    def __init__(self, songs):
        self._songs = list(songs)

    def __len__(self):
        return len(self._songs)

    def __getitem__(self, index):            # index may be an int or a slice
        result = self._songs[index]
        return Playlist(result) if isinstance(index, slice) else result

    def __repr__(self):
        return f"Playlist({self._songs!r})"


pl = Playlist(["intro", "verse", "chorus", "outro"])
assert len(pl) == 4 and pl[-1] == "outro"
assert list(pl) == ["intro", "verse", "chorus", "outro"]    # iteration from __getitem__
assert "chorus" in pl                                      # `in` from iteration: O(n)
assert list(pl[1:3]) == ["verse", "chorus"]
assert list(reversed(pl)) == ["outro", "chorus", "verse", "intro"]
assert bool(Playlist([])) is False                         # truthiness from __len__
```

`in` falls back to a linear scan. Define `__contains__` when you can answer faster, for example from a set:

```python
class Tags:
    def __init__(self, *names):
        self._names = set(names)

    def __contains__(self, name):            # O(1) instead of a scan
        return name.lower() in self._names

    def __iter__(self):
        return iter(sorted(self._names))


t = Tags("python", "data")
assert "PYTHON" in t                         # custom rule: case-insensitive
assert list(t) == ["data", "python"]
```

Python looks for `__contains__` first, then `__iter__`, then `__getitem__`. The `collections.abc` module offers base classes (`Sequence`, `Mapping`, `Set`) that fill in the remaining methods once you write the core ones.

### Callable objects: `__call__`

An object with `__call__` can be called like a function. It is the object-oriented version of a closure: a function with state you can inspect. `CountCalls` above used it, and PyTorch's `nn.Module` uses it so that `model(x)` runs the forward pass.

```python
class Polynomial:
    def __init__(self, *coeffs):             # coefficients, constant term first
        self.coeffs = coeffs

    def __call__(self, x):
        return sum(c * x ** i for i, c in enumerate(self.coeffs))


p = Polynomial(1, 0, 2)                      # 1 + 2x^2
assert p(3) == 19
assert callable(p) and list(map(p, [0, 1])) == [1, 3]
```

### Operator overloading

Arithmetic operators map to methods: `a + b` calls `a.__add__(b)`, `a * b` calls `a.__mul__(b)`, `-a` calls `a.__neg__()`, `abs(a)` calls `a.__abs__()`. When the left operand's method returns `NotImplemented` (it does not know the right operand's type), Python tries the **reflected** method on the right operand: `b.__radd__(a)`. That is how `2 * v` works when only `v` knows about vectors, and how `sum(vectors)` works even though it starts from the integer `0`.

```python
import math


class Vec:
    def __init__(self, x, y):
        self.x, self.y = x, y

    def __repr__(self):
        return f"Vec({self.x}, {self.y})"

    def __eq__(self, other):
        return isinstance(other, Vec) and (self.x, self.y) == (other.x, other.y)

    __hash__ = None                          # mutable fields: deliberately unhashable

    def __add__(self, other):
        if not isinstance(other, Vec):
            return NotImplemented
        return Vec(self.x + other.x, self.y + other.y)

    def __radd__(self, other):               # lets sum() start from 0
        if other == 0:
            return self
        return self.__add__(other)

    def __mul__(self, k):
        if not isinstance(k, (int, float)):
            return NotImplemented
        return Vec(self.x * k, self.y * k)

    __rmul__ = __mul__                       # k * v means the same as v * k

    def __neg__(self):
        return Vec(-self.x, -self.y)

    def __abs__(self):
        return math.hypot(self.x, self.y)

    def __bool__(self):
        return bool(self.x or self.y)


assert Vec(1, 2) + Vec(3, 4) == Vec(4, 6)
assert 2 * Vec(1, 2) == Vec(1, 2) * 2 == Vec(2, 4)
assert sum([Vec(1, 0), Vec(0, 1), Vec(1, 1)]) == Vec(2, 2)
assert abs(Vec(3, 4)) == 5.0 and -Vec(1, 1) == Vec(-1, -1)
assert not Vec(0, 0)
try:
    Vec(1, 2) + 5
    added = True
except TypeError:                            # both sides returned NotImplemented
    added = False
assert not added
```

In-place operators (`+=`) look for `__iadd__` first and fall back to `__add__` plus rebinding, which is the mutation-versus-rebinding difference from [References, copies and mutation](./references-and-copies). Overload operators only where the meaning is obvious to a reader (vectors, money, matrices, paths: `pathlib` overloads `/` to join paths); a clever `+` that does something surprising is worse than a named method.

### `__slots__`

Normally every instance stores its attributes in its own dict, `obj.__dict__`, which is flexible (you can add any attribute at any time) but costs memory. Declaring `__slots__` replaces the per-instance dict with fixed storage for the named attributes. Instances get smaller and attribute access slightly faster, and assigning an attribute that is not listed raises `AttributeError`, which also catches typos.

```python
class SlotPoint:
    __slots__ = ("x", "y")

    def __init__(self, x, y):
        self.x, self.y = x, y


sp = SlotPoint(1, 2)
assert not hasattr(sp, "__dict__")
try:
    sp.z = 3
    added_attr = True
except AttributeError:
    added_attr = False
assert not added_attr
```

It pays off when you create millions of small objects. For a handful of objects it is noise. A dataclass can generate it with `slots=True`.

## Dataclasses versus NamedTuple versus plain classes

Writing `__init__`, `__repr__` and `__eq__` by hand for a class that mostly holds data is repetitive and easy to get subtly wrong (forget a field in `__eq__` and two different objects compare equal). The `dataclasses` module generates them from type-annotated class attributes.

```python
from dataclasses import FrozenInstanceError, asdict, dataclass, field, replace


@dataclass
class Item:
    name: str
    price: float
    tags: list[str] = field(default_factory=list)   # a new list per instance
    internal_id: int = field(default=0, compare=False, repr=False)


a = Item("pen", 1.5)
b = Item("pen", 1.5, internal_id=42)
assert a == b                                # internal_id excluded from ==
assert repr(a) == "Item(name='pen', price=1.5, tags=[])"
a.tags.append("office")
assert b.tags == []                          # each instance got its own list
assert asdict(a) == {"name": "pen", "price": 1.5, "tags": ["office"], "internal_id": 0}
assert replace(a, price=2.0).price == 2.0    # a modified copy
```

`default_factory` exists because of the [mutable default argument](./references-and-copies#mutable-default-arguments) problem: the generated `__init__` would share one list among all instances. Dataclasses refuse the dangerous form outright:

```python
def define_bad_dataclass():
    @dataclass
    class Bad:
        tags: list = []                      # one list shared by every instance
    return Bad


try:
    define_bad_dataclass()
    accepted = False
except ValueError:                           # "mutable default ... use default_factory"
    accepted = True
assert accepted
```

The decorator's options switch on more generated methods:

| Option | What it adds |
|---|---|
| `eq=True` (default) | `__eq__` comparing fields as a tuple; also sets `__hash__ = None` unless frozen |
| `order=True` | `<`, `<=`, `>`, `>=` comparing fields as tuples, in declaration order |
| `frozen=True` | assignment raises `FrozenInstanceError`; with `eq`, also a `__hash__` |
| `slots=True` | `__slots__` for the fields (Python 3.10+) |
| `kw_only=True` | all fields must be passed by keyword (Python 3.10+) |

```python
@dataclass(frozen=True, order=True, slots=True)
class Card:
    rank: int
    suit: str


hand = [Card(10, "hearts"), Card(2, "spades"), Card(10, "clubs")]
assert sorted(hand)[0] == Card(2, "spades")
assert Card(10, "clubs") < Card(10, "hearts")       # ties on rank broken by suit
assert len({Card(2, "spades"), Card(2, "spades")}) == 1   # frozen + eq: hashable
try:
    hand[0].rank = 11
    mutated = True
except FrozenInstanceError:
    mutated = False
assert not mutated


@dataclass
class Interval:
    start: int
    end: int

    def __post_init__(self):                 # runs after the generated __init__
        if self.start > self.end:
            raise ValueError("start must not exceed end")


try:
    Interval(5, 1)
    valid = True
except ValueError:
    valid = False
assert not valid
```

Frozen plus `eq` is the combination that safely satisfies both hash obligations from the data model section: equal objects hash alike, and the hashed fields cannot change. Note that `order=True` compares field by field in declaration order, so put the fields in the order you want to sort by, or write `__lt__` yourself.

`typing.NamedTuple` is the other common choice. It makes a tuple subclass with named fields: immutable, hashable, unpackable and indexable.

```python
from typing import NamedTuple


class Coord(NamedTuple):
    lat: float
    lon: float


c = Coord(30.27, -97.74)
lat, lon = c                                 # unpacks like a tuple
assert c.lat == c[0] == 30.27
assert c == (30.27, -97.74)                  # equal to a plain tuple!


class Size(NamedTuple):
    width: float
    height: float


assert Coord(1, 2) == Size(1, 2)             # different types, still equal
```

Those last two lines are the reason not to use a NamedTuple for everything: it **is** a tuple, so it compares equal to any tuple with the same values and can be indexed and iterated by accident.

| | Plain class | `@dataclass` | `NamedTuple` |
|---|---|---|---|
| Boilerplate | write it all | generated | generated |
| Mutable | yes | yes, or `frozen=True` | no |
| Equality | identity by default | by fields, same class only | by values, like any tuple |
| Best for | behavior-heavy objects with invariants | records with some methods | small immutable records, function return values |

A reasonable default: a dataclass for a record, `frozen=True` if it will be a dict key or should never change, a NamedTuple when tuple behavior (unpacking, returning several values from a function) is the point, and a plain class when the object is mainly behavior with private state.

## Exceptions

### The hierarchy

Exceptions are classes, arranged in an inheritance tree. `except SomeError` catches that class **and all its subclasses**, so where a class sits in the tree decides what a handler catches.

<figure>
<svg viewBox="0 0 300 268" width="300" role="img" aria-label="Python built-in exception hierarchy: BaseException at the root, Exception beneath it with common errors">
  <g fill="none" stroke="currentColor" stroke-width="1">
    <path d="M20 36 L34 36"/>
    <path d="M20 54 L34 54"/>
    <path d="M20 72 L34 72"/>
    <path d="M20 90 L34 90"/>
    <path d="M44 108 L58 108"/>
    <path d="M68 126 L82 126"/>
    <path d="M44 144 L58 144"/>
    <path d="M68 162 L82 162"/>
    <path d="M68 180 L82 180"/>
    <path d="M44 198 L58 198"/>
    <path d="M44 216 L58 216"/>
    <path d="M44 234 L58 234"/>
    <path d="M44 252 L58 252"/>
    <path d="M20 26 L20 90"/>
    <path d="M44 98 L44 252"/>
    <path d="M68 116 L68 126"/>
    <path d="M68 152 L68 180"/>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="13">
    <text x="14" y="22" font-weight="bold">BaseException</text>
    <text x="38" y="40">SystemExit</text>
    <text x="38" y="58">KeyboardInterrupt</text>
    <text x="38" y="76">GeneratorExit</text>
    <text x="38" y="94" font-weight="bold">Exception</text>
    <text x="62" y="112">ArithmeticError</text>
    <text x="86" y="130">ZeroDivisionError</text>
    <text x="62" y="148">LookupError</text>
    <text x="86" y="166">IndexError</text>
    <text x="86" y="184">KeyError</text>
    <text x="62" y="202">ValueError</text>
    <text x="62" y="220">TypeError</text>
    <text x="62" y="238">OSError</text>
    <text x="62" y="256">StopIteration</text>
  </g>
</svg>
<figcaption>A slice of the built-in hierarchy. Ordinary errors live under <code>Exception</code>; the three siblings above it are signals to stop the program or a generator, not errors.</figcaption>
</figure>

The split at the top is deliberate. `SystemExit` (from `sys.exit()`), `KeyboardInterrupt` (Ctrl+C) and `GeneratorExit` (from `close()`) inherit from `BaseException` but not from `Exception`, so `except Exception` lets them through and the program can still be stopped. A bare `except:` catches `BaseException`, including Ctrl+C, which is why it is almost always a bug.

```python
assert issubclass(KeyError, LookupError) and issubclass(LookupError, Exception)
assert not issubclass(KeyboardInterrupt, Exception)

try:
    [1, 2][5]
except LookupError as e:                     # catches IndexError and KeyError alike
    caught = type(e).__name__
assert caught == "IndexError"
```

### `try`, `except`, `else`, `finally`

Each clause has one job:

| Clause | Runs when | Use it for |
|---|---|---|
| `try` | always, first | only the code that might raise the error you handle |
| `except E` | the `try` body raised `E` (or a subclass) | handling that error |
| `else` | the `try` body finished without raising | follow-up code whose own errors you do **not** want caught |
| `finally` | always, last, even after `return` or an uncaught error | cleanup |

```python
def parse_and_invert(text, trace):
    try:
        n = int(text)
    except ValueError:
        trace.append("bad number")
        return None
    else:
        trace.append("parsed")
        return 1 / n                         # a ZeroDivisionError here is NOT caught above
    finally:
        trace.append("finally")


t = []
assert parse_and_invert("4", t) == 0.25 and t == ["parsed", "finally"]
t = []
assert parse_and_invert("x", t) is None and t == ["bad number", "finally"]
t = []
try:
    parse_and_invert("0", t)
except ZeroDivisionError:
    pass
assert t == ["parsed", "finally"]            # finally ran even as the error escaped
```

`else` keeps the `try` body small. If `return 1 / n` sat inside `try`, an `except` clause written for parse errors might also swallow division errors you did not intend to handle.

List `except` clauses from most specific to most general. Python uses the first clause that matches, so `except Exception` before `except KeyError` makes the second unreachable. One clause can catch several types: `except (KeyError, IndexError):`.

A `return` inside `finally` overrides whatever the `try` was doing, including discarding an exception in flight. Never return from `finally` (Python 3.14 warns about it).

```python
def swallowed():
    try:
        raise RuntimeError("lost")
    finally:
        return "finally wins"                # discards the exception


assert swallowed() == "finally wins"
```

### Raising, re-raising and `raise ... from`

`raise SomeError("message")` raises a new exception. A bare `raise` inside an `except` block re-raises the current one with its original traceback, which is what you want after logging or partial cleanup.

When you catch one error and raise a different one (translating a low-level error into one that makes sense to your caller), Python records the link. Writing `raise NewError(...) from original` sets `__cause__` and the traceback reads "The above exception was the direct cause of the following exception." Without `from`, Python still sets `__context__` and prints "During handling of the above exception, another exception occurred," which reads like a bug in your handler. `from None` hides the original when it is pure noise.

```python
class ConfigError(Exception):
    """Raised when configuration is missing or invalid."""


def read_port(settings):
    try:
        return int(settings["port"])
    except KeyError as e:
        raise ConfigError("port is not set") from e
    except ValueError:
        raise ConfigError(f"port must be a number, got {settings['port']!r}") from None


try:
    read_port({})
except ConfigError as e:
    assert isinstance(e.__cause__, KeyError)          # the chain is kept

try:
    read_port({"port": "eighty"})
except ConfigError as e:
    assert e.__cause__ is None and e.__suppress_context__
```

### Custom exceptions

Define your own exception classes when callers need to tell your errors apart from everything else. The usual shape is one base class for your library or module, subclasses for the distinct failure cases, and attributes for the data a handler needs. Inherit from `Exception` (or a fitting built-in such as `ValueError`), never from `BaseException`.

```python
class PaymentError(Exception):
    """Base class: `except PaymentError` catches every payment failure."""


class CardDeclined(PaymentError):
    def __init__(self, reason, retry_allowed=False):
        super().__init__(f"card declined: {reason}")
        self.reason = reason
        self.retry_allowed = retry_allowed


class InsufficientFunds(PaymentError):
    pass


try:
    raise CardDeclined("expired", retry_allowed=False)
except PaymentError as e:
    assert isinstance(e, CardDeclined)
    assert str(e) == "card declined: expired" and e.reason == "expired"
```

Python 3.11 added `e.add_note("...")` to attach context to an exception as it passes through, and exception groups (`except*`) for code like `asyncio.TaskGroup` that can fail in several places at once.

### EAFP versus LBYL

Two styles for handling a situation that might fail:

- **LBYL**, "look before you leap": check first, then act. `if key in d: use(d[key])`.
- **EAFP**, "easier to ask forgiveness than permission": act, and handle the exception. `try: use(d[key]) except KeyError: ...`.

Idiomatic Python leans toward EAFP, for three reasons. The check and the action can disagree: a file can be deleted between `os.path.exists(path)` and `open(path)` (a time-of-check to time-of-use race), while `try: open(path)` asks the operation itself. The check often duplicates the work (look up the key, then look it up again). And a hand-written check is often subtly wrong, as here:

```python
def to_int_lbyl(text):
    return int(text) if text.isdigit() else None


def to_int_eafp(text):
    try:
        return int(text)
    except ValueError:
        return None


assert to_int_lbyl("-5") is None             # wrong: isdigit rejects the minus sign
assert to_int_eafp("-5") == -5               # int() knows its own rules
assert to_int_eafp(" 7 ") == 7 and to_int_eafp("7.5") is None
```

LBYL is still right when failure is the common case and exceptions would be slow in a hot loop, when a check is much cheaper than a failed attempt (do not start a long upload to discover a bad argument), or when a built-in already does it cleanly: `d.get(key, default)` is better than either style.

## Parameters: `*args`, `**kwargs` and markers

A function signature can mix several kinds of parameter, in this order:

```python
def signature_demo(a, b, /, c, *args, d, e=5, **kwargs):
    return a, b, c, args, d, e, kwargs


assert signature_demo(1, 2, 3, 4, d=6, z=9) == (1, 2, 3, (4,), 6, 5, {"z": 9})
assert signature_demo(1, 2, c=3, d=4) == (1, 2, 3, (), 4, 5, {})
```

| Part | Meaning |
|---|---|
| `a, b, /` | positional-only: cannot be passed as `a=1` |
| `c` | positional or keyword |
| `*args` | extra positional arguments, collected into a tuple |
| `d, e=5` after `*args` (or after a bare `*`) | keyword-only: must be passed as `d=...` |
| `**kwargs` | extra keyword arguments, collected into a dict |

Why the markers exist:

- **Keyword-only** parameters make call sites readable and safe to extend. `sort_records(rows, reverse=True)` is clear; `sort_records(rows, True)` is not. A bare `*` makes everything after it keyword-only without accepting extra positionals.
- **Positional-only** parameters let the function rename them later without breaking callers, and leave the names free for `**kwargs`. Many built-ins are positional-only, which is why `len(obj=[1])` fails.

The same stars work in reverse at the call site: `*xs` spreads a sequence into positional arguments and `**d` spreads a dict into keyword arguments. That pairing is what lets a decorator's wrapper forward any call unchanged.

```python
def connect(host, port, *, timeout=10, retries=3):
    return f"{host}:{port} t={timeout} r={retries}"


try:
    connect("db", 5432, 30)                  # timeout must be named
    positional_ok = True
except TypeError:
    positional_ok = False
assert not positional_ok

args = ("db", 5432)
options = {"timeout": 30}
assert connect(*args, **options) == "db:5432 t=30 r=3"
try:
    len(obj=[1])
    keyword_len = True
except TypeError:
    keyword_len = False
assert not keyword_len
```

## Type hints, briefly

Type hints annotate what types a function expects and returns. **Python does not check them at run time.** They are read by separate tools (type checkers such as mypy and pyright, and editors), and by libraries that choose to inspect them, like `dataclasses`. A wrong call still runs:

```python
def add_ints(a: int, b: int) -> int:
    return a + b


assert add_ints("x", "y") == "xy"            # no runtime error: hints are not enforced
assert add_ints.__annotations__ == {"a": int, "b": int, "return": int}
```

The basics:

```python
from typing import Callable, Optional, Protocol, TypeVar, Union, runtime_checkable


def find_user(user_id: int) -> Optional[str]:     # str or None; same as `str | None`
    return {1: "ada"}.get(user_id)


def describe_value(x: Union[int, str]) -> str:   # int or str; same as `int | str` (3.10+)
    return f"{type(x).__name__}:{x}"


T = TypeVar("T")                                 # a placeholder type


def first(items: list[T]) -> T:                  # returns the element type of the list
    return items[0]
# Python 3.12+ can write the same thing as:  def first[T](items: list[T]) -> T


def apply_twice(f: Callable[[int], int], x: int) -> int:
    return f(f(x))


assert find_user(2) is None and describe_value(3) == "int:3"
assert first(["a", "b"]) == "a" and apply_twice(lambda n: n + 1, 0) == 2
```

`Optional[X]` does not mean "optional argument"; it means "X or None". Built-in containers take type parameters directly since Python 3.9: `list[int]`, `dict[str, float]`, `tuple[int, ...]`.

A **generic** like `first` says how types relate: whatever element type goes in comes out, so a checker knows `first(["a"])` is a `str`. Without the `TypeVar` you would have to write `list[object] -> object` and lose that information.

**`Protocol`** describes a type by what it can do rather than what it inherits from. It is duck typing made checkable: any class with the right methods matches, with no inheritance needed. This is called structural typing, as opposed to nominal typing, where a class matches only by explicitly subclassing.

```python
@runtime_checkable
class SupportsClose(Protocol):
    def close(self) -> None: ...


class Socket:                                # never mentions SupportsClose
    def close(self) -> None:
        pass


def close_all(things: list[SupportsClose]) -> int:
    for thing in things:
        thing.close()
    return len(things)


assert close_all([Socket()]) == 1
assert isinstance(Socket(), SupportsClose)       # checks only that close exists
assert not isinstance(42, SupportsClose)
```

`@runtime_checkable` allows `isinstance` checks, but those check only that the methods exist, not their signatures. The real value of a Protocol is in the static checker, which verifies the signatures before the code runs.

## Descriptors: how properties and methods work

`@property` looked like special syntax. It is not: `property` is a class, and a property object stored on a class is a **descriptor**, an object that defines `__get__` (and optionally `__set__` and `__delete__`). When you read `obj.attr` and Python finds a descriptor named `attr` on the **class**, it calls the descriptor's `__get__(obj, type(obj))` instead of returning the descriptor itself. Assignments call `__set__`.

That one hook is how properties, methods, `classmethod`, `staticmethod`, `functools.cached_property` and `__slots__` all work. Here is a reusable validated attribute built directly on it:

```python
class Positive:
    """A descriptor: an attribute that must stay positive."""

    def __set_name__(self, owner, name):     # called when the class is created
        self.storage = "_" + name

    def __get__(self, obj, objtype=None):
        if obj is None:                      # accessed on the class itself
            return self
        return getattr(obj, self.storage)

    def __set__(self, obj, value):
        if value <= 0:
            raise ValueError(f"{self.storage[1:]} must be positive, got {value}")
        setattr(obj, self.storage, value)


class Order:
    quantity = Positive()                    # descriptors live on the class
    price = Positive()

    def __init__(self, quantity, price):
        self.quantity = quantity             # calls Positive.__set__
        self.price = price


o = Order(3, 9.5)
assert o.quantity * o.price == 28.5
try:
    o.price = -1
    allowed = True
except ValueError:
    allowed = False
assert not allowed
assert isinstance(Order.__dict__["price"], Positive)
```

Writing `@property` for each validated field would repeat the same getter and setter; one descriptor class serves them all. This is the mechanism ORMs and validation libraries use for their field declarations.

Lookup order explains the rest. A descriptor with `__set__` is a **data descriptor**, and it takes priority over the instance's own `__dict__` (that is why `t.fahrenheit = 50` hit the property and failed, instead of creating an instance attribute). A descriptor with only `__get__` is a **non-data descriptor**, and the instance `__dict__` wins over it. Plain functions are non-data descriptors: `Function.__get__(obj)` returns a **bound method** with `obj` filled in as `self`. That is where `self` comes from.

```python
class Account:
    def __init__(self):
        self.balance = 0

    def deposit(self, amount):
        self.balance += amount


acct = Account()
bound = Account.__dict__["deposit"].__get__(acct, Account)   # what acct.deposit does
bound(10)
assert acct.balance == 10
assert acct.deposit.__self__ is acct                         # the bound instance

from functools import cached_property


class Report:
    computed = 0

    @cached_property                          # non-data descriptor
    def summary(self):
        Report.computed += 1
        return "expensive result"


r = Report()
assert r.summary == r.summary == "expensive result"
assert Report.computed == 1                   # stored in r.__dict__ after the first read
assert "summary" in vars(r)
```

`cached_property` works precisely because it is non-data: the first read runs the function and stores the result in the instance dict under the same name, and from then on the instance dict wins and the descriptor is never consulted again. `classmethod.__get__` binds the class instead of the instance, and `staticmethod.__get__` binds nothing.

## Common traps

- **Looping over an iterator twice.** The second loop sees nothing. If you need several passes, keep a list or an iterable whose `__iter__` returns a fresh iterator.
- **`x in iterator` consumes items.** It advances the iterator up to the match (or to the end).
- **Expecting a generator function to run when called.** It only builds the generator object; nothing happens until something iterates it.
- **`@contextmanager` without `try`/`finally`.** Cleanup after `yield` is skipped when the block raises.
- **A wrapper that forgets `return func(...)`.** The decorated function returns `None`.
- **Skipping `functools.wraps`.** Names, docstrings and introspection break.
- **`@retry(3)` versus `@retry`.** A decorator with arguments must be called; a decorator without them must not.
- **Defining `__eq__` and being surprised that instances are unhashable**, or defining `__hash__` from fields that later change.
- **Raising `NotImplementedError` from `__eq__` or `__add__` instead of returning `NotImplemented`.** The first is an error; the second tells Python to try the other operand.
- **A NamedTuple comparing equal to an unrelated tuple.** Use a dataclass when type matters for equality.
- **Mutable defaults in a dataclass.** Use `field(default_factory=list)`.
- **`except:` or `except BaseException:`** catching Ctrl+C and `sys.exit()`.
- **`except Exception` placed before more specific handlers,** making them unreachable.
- **`return` inside `finally`,** which silently discards exceptions.
- **Raising a new exception in an `except` block without `from`,** producing a confusing "during handling" traceback.
- **Believing type hints are enforced at run time.** They are documentation for tools unless something checks them.

## Explain it simply

Python's special syntax is a set of agreements. A `for` loop asks an object for a walker and keeps asking the walker for the next thing until it says "done"; a generator is a function that can pause in the middle to hand out each thing. A decorator is like a gift wrapper: you hand over a function, and you get back the same function wrapped in extra behavior, such as timing it or retrying it. A `with` block is a promise to tidy up, like a library that checks your book back in whether you finish reading it or drop it and run. Dunder methods are how your own objects learn to answer questions like "are you equal to that?", "how long are you?" and "what do you get when added to that?". Exceptions are organized like a family tree, so catching a parent catches all its children.

## Practice questions

1. What is the difference between an iterable and an iterator? Which methods does each have?
2. Write the `while` loop that a `for x in xs:` loop is equivalent to.
3. What does `list(g)` return the second time, if `g` is a generator? Why?
4. A pipeline is `evens(squares(numbers()))`, all generators, and you take the first 3 results. How many items does `numbers()` produce, and when?
5. Write a decorator `call_limit(n)` that raises `RuntimeError` after a function has been called `n` times. How many levels of nested functions does it need, and why?
6. What does `functools.wraps` do, and what goes wrong without it?
7. In a class-based context manager, what happens if `__exit__` returns `True`? What if it returns `None`?
8. Why must a `@contextmanager` generator wrap its `yield` in `try`/`finally`?
9. You define `__eq__` on a class and suddenly `{obj}` raises `TypeError`. Why, and how do you fix it correctly?
10. Why does `sum([Vec(1, 2), Vec(3, 4)])` need `__radd__`?
11. When would you choose a frozen dataclass over a NamedTuple, and the reverse?
12. Explain the roles of `else` and `finally` in a `try` statement, and what `raise ... from e` adds.
13. Why can `cached_property` store its result in the instance dict while `property` cannot be bypassed that way?

::: details Answers
1. An iterable can produce an iterator: it has `__iter__`, which returns a new iterator. An iterator walks once: it has `__next__`, which returns the next item or raises `StopIteration`, and `__iter__`, which returns itself. A list is iterable but not an iterator; `iter(list)` is an iterator.
2. `it = iter(xs)`, then `while True: try: x = next(it) except StopIteration: break` followed by the loop body.
3. `[]`. A generator is an iterator, so the first `list(g)` ran it to the end; it keeps no copy of its items and cannot restart.
4. Exactly as many as needed to find three even squares: 0, 1, 2, 3, 4, so five items (squares 0, 1, 4, 9, 16; the evens are 0, 4, 16). They are produced one at a time, interleaved with the downstream stages, only as the consumer asks.
5. Three levels: `call_limit(n)` returns `decorator(func)`, which returns `wrapper(*args, **kwargs)`. The outer level receives the argument, the middle one the function, the inner one each call. A counter kept in the middle level (updated with `nonlocal`) or in a mutable object tracks calls; the wrapper raises once the count exceeds `n` and otherwise returns `func(*args, **kwargs)`.
6. It copies the original function's `__name__`, `__doc__`, `__module__`, `__qualname__` and `__dict__` onto the wrapper and sets `__wrapped__` to the original. Without it, the decorated function reports the wrapper's name and no docstring, which confuses logs, debuggers, documentation tools and anything that looks functions up by name.
7. A true return value suppresses the exception: execution continues after the `with` block as if nothing happened. `None` (or any false value) lets the exception propagate after `__exit__` finishes.
8. If the `with` body raises, the exception is re-raised inside the generator at the `yield`. Without `try`/`finally`, the code after `yield` never runs, so the cleanup is skipped.
9. Defining `__eq__` without `__hash__` sets `__hash__` to `None`, because the default identity-based hash would break the rule that equal objects have equal hashes. Fix it by defining `__hash__` from the same fields `__eq__` compares (for example `hash((self.x, self.y))`), and keep those fields from changing while the object is in a set or dict. A frozen dataclass does both.
10. `sum` starts from the integer `0`, so its first step is `0 + Vec(1, 2)`. `int.__add__` returns `NotImplemented` for a `Vec`, so Python tries `Vec.__radd__(0)`, which must handle the zero (by returning `self`).
11. Choose a frozen dataclass when the record's type should matter for equality, when you want validation in `__post_init__`, defaults with factories or extra options like `slots`. Choose a NamedTuple when tuple behavior is the point: unpacking `x, y = point`, indexing, or returning a lightweight group of values from a function, and you accept that it compares equal to plain tuples.
12. `else` runs only if the `try` body raised nothing, which keeps code that should not be covered by the `except` clauses out of the `try`. `finally` always runs last, on success, on error and on `return`, so it is for cleanup. `raise New(...) from e` sets `__cause__` to the original exception, so the traceback shows both and says the first directly caused the second.
13. `property` defines `__set__`, which makes it a data descriptor, and data descriptors on the class take priority over the instance dict. `cached_property` defines only `__get__`, a non-data descriptor, so once it stores the result in the instance dict under the same name, the instance dict wins on every later read.
:::

## Further reading

- [Functional programming guide](https://docs.python.org/3/howto/functional.html), A. M. Kuchling, Python documentation (PSF License): iterators, generators, `send` and `close`, and `itertools`.
- [PEP 380: Syntax for Delegating to a Subgenerator](https://peps.python.org/pep-0380/), Gregory Ewing: the design of `yield from`.
- [The Python data model](https://docs.python.org/3/reference/datamodel.html), Python language reference (PSF License): every special method, including the rules for `__hash__`.
- [Descriptor guide](https://docs.python.org/3/howto/descriptor.html), Python documentation (PSF License): how properties, methods, `classmethod` and `staticmethod` are built from `__get__` and `__set__`.
- [`contextlib`: utilities for with-statement contexts](https://docs.python.org/3/library/contextlib.html), Python documentation: `contextmanager`, `ExitStack`, `suppress`.
- [`dataclasses`](https://docs.python.org/3/library/dataclasses.html), Python documentation: all the field and decorator options.
- [Errors and exceptions](https://docs.python.org/3/tutorial/errors.html), Python tutorial: `else`, `finally`, exception chaining and custom exceptions.
- [Built-in exceptions](https://docs.python.org/3/library/exceptions.html), Python documentation: the full exception hierarchy.
- [`typing`: support for type hints](https://docs.python.org/3/library/typing.html), Python documentation: `Optional`, `Union`, `TypeVar`, `Protocol`.
- [PEP 544: Protocols, structural subtyping (static duck typing)](https://peps.python.org/pep-0544/), Ivan Levkivskyi, Jukka Lehtosalo and Łukasz Langa.
