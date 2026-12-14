---
title: "Async, await and event loops"
description: "How an event loop runs many tasks on one thread, what a coroutine is, how asyncio works under the hood, and when async helps."
---

# Async, await and event loops

**Async programming** runs many tasks on a single thread: each task is a coroutine that pauses at `await` while it waits for I/O, and an **event loop** resumes whichever task is ready. It helps when a program spends most of its time waiting on the network or disk.

## Where this fits

[Threads, processes and shared state](./threads-and-processes) gave one way to do many things at once: let the operating system switch between threads whenever it likes. This chapter covers the other major way: run everything on **one thread**, and have each task hand control back voluntarily whenever it would otherwise wait. That is what `async`/`await` means in Python, JavaScript, Rust, C# and others, and the piece of machinery in the middle is called an **event loop**.

The chapter first builds a tiny event loop from scratch, so that nothing about `asyncio` is magic, and then shows the real thing. [Concurrency in Python](./python-concurrency) compares async with threads and processes and says when to use which.

## The problem: most of a server's life is waiting

Consider a server handling a request that needs a database query. The CPU work is microseconds. The query takes 20 milliseconds, during which the thread handling the request does nothing but wait. Work like this is **I/O-bound**: its speed is limited by waiting for the network or disk, not by computation.

With one thread per connection, ten thousand slow clients need ten thousand threads. Each has a stack, each costs a context switch to wake, and the kernel's scheduler does the juggling. It works up to a point, then memory and switching overhead dominate.

The alternative observation: a waiting thread is not using the CPU, so one thread could serve everyone if it never actually blocked. It would start a request's I/O, set that request aside, work on whichever other request is ready to continue, and come back when the I/O finishes. To do that you need two things:

1. A way to ask the operating system "which of these thousand sockets has something for me?" without blocking on any single one.
2. A way to pause a function in the middle and resume it later.

## Ingredient one: readiness notification

A normal `recv` call on a socket blocks until data arrives. A socket can instead be put in **non-blocking** mode, where `recv` returns immediately, with data or with a "nothing yet" error. Polling every socket in a loop would burn the CPU, so operating systems provide a call that takes a whole set of sockets and sleeps until at least one is ready: `select` and `poll` everywhere, `epoll` on Linux, `kqueue` on macOS and BSD. Python wraps them in the `selectors` module.

```python
import selectors
import socket

sel = selectors.DefaultSelector()
left, right = socket.socketpair()          # two connected local sockets, no network involved
left.setblocking(False)
sel.register(left, selectors.EVENT_READ, data="left has bytes")

assert sel.select(timeout=0) == []         # nothing to read yet, and we did not block

right.send(b"ping")
events = sel.select(timeout=1)             # sleeps until something is ready
key, _ = events[0]
assert key.data == "left has bytes" and left.recv(100) == b"ping"

sel.unregister(left); left.close(); right.close(); sel.close()
```

One thread calling `select` over ten thousand sockets replaces ten thousand blocked threads.

## Ingredient two: functions that can pause

Python generators already pause: a `yield` suspends the function, keeping its local variables, and `next()` resumes it. That is enough to build a cooperative scheduler. Each task is a generator. When a task wants to wait, it yields a request describing what it is waiting for, and the loop decides who runs next.

The toy below supports one request, sleeping, and uses a fake clock so that the example is instant and deterministic:

```python
import heapq
from collections import deque


class ToyLoop:
    def __init__(self):
        self.ready = deque()         # tasks that can run right now
        self.timers = []             # heap of (wake_time, sequence, task)
        self.now = 0
        self._seq = 0                # tie-breaker so the heap never compares tasks

    def spawn(self, task):
        self.ready.append(task)

    def run(self):
        while self.ready or self.timers:
            if not self.ready:                           # nothing runnable: wait for the next timer
                wake, _, task = heapq.heappop(self.timers)
                self.now = wake                          # a real loop would sleep in select() here
                self.ready.append(task)
                continue
            task = self.ready.popleft()
            try:
                delay = next(task)                       # run the task until its next yield
            except StopIteration:
                continue                                 # task finished
            self._seq += 1
            heapq.heappush(self.timers, (self.now + delay, self._seq, task))


toy_log = []


def toy_worker(loop, name, delay, repeats):
    for i in range(repeats):
        toy_log.append((loop.now, name, i))
        yield delay                                      # "wake me after this long"


toy = ToyLoop()
toy.spawn(toy_worker(toy, "fast", 1, 3))
toy.spawn(toy_worker(toy, "slow", 2, 2))
toy.run()

assert toy_log == [(0, "fast", 0), (0, "slow", 0), (1, "fast", 1), (2, "slow", 1), (2, "fast", 2)]
assert toy.now == 4          # total time is the longest task, not the sum (3 + 4 = 7)
```

Read the log: two tasks made progress in overlapping time, on one thread, with no locks. Everything else in this chapter is this idea with more features.

Three properties to notice, because they are true of every event loop:

- **Scheduling is cooperative.** A task runs until it yields. Nothing interrupts it. If a task never yields, nothing else ever runs.
- **Switches happen only at yields.** Between two yields a task has the world to itself, which removes most (not all) races.
- **It is concurrency, not parallelism.** One thread, one core. The win is in overlapping waits, never in computing faster.

## Coroutines and `await`

Python has dedicated syntax for pausable functions. An `async def` function is a **coroutine function**. Calling it does not run it. It returns a **coroutine object**, which is driven with `.send()` just like a generator. `await x` means: run `x` to completion, and whenever `x` needs to pause, pause me too, passing the pause upward to whoever is driving. Coroutines grew out of generators that can receive values with `send`; see [Python language features](../python/language-features#generators).

To see the mechanism, define the simplest possible awaitable, one that pauses once, and drive a coroutine by hand:

```python
class PauseOnce:
    def __await__(self):
        received = yield "paused"        # suspends the whole chain of awaits above us
        return received                  # becomes the value of the await expression


async def inner():
    value = await PauseOnce()
    return value * 2


async def outer():
    result = await inner()               # nested awaits form one suspended stack
    return f"result is {result}"


coro = outer()                           # nothing has run yet
assert coro.send(None) == "paused"       # run until the first pause; the yield surfaces here
try:
    coro.send(21)                        # resume, delivering 21 into the paused yield
except StopIteration as finished:
    assert finished.value == "result is 42"
```

The driver saw a `yield` from two levels down, and its `send` delivered a value back to that exact spot. The event loop is the driver. What surfaces at the top is "what I am waiting for", and what gets sent back is the result.

## How asyncio works under the hood

`asyncio` is built from three objects.

**A Future** is a box for a result that does not exist yet. It has a state (pending or done), a slot for a result or exception, and a list of callbacks to run when it becomes done. Its `__await__` is essentially: "if I am not done, yield myself, then return my result".

**A Task** is a Future that drives a coroutine. Its core is a step function:

1. Call `coro.send(None)`. The coroutine runs until some `await` deep inside reaches a pending Future, which is yielded all the way up to the Task.
2. The Task registers a callback on that Future: "when you are done, schedule my step function again".
3. The step function returns. The Task is now suspended, taking no thread, just an object in memory.
4. If `send` raised `StopIteration` instead, the coroutine finished, and the Task stores the return value as its own result, which wakes whoever awaited the Task.

**The event loop** holds a queue of ready callbacks, a heap of timers, and a selector. It repeats one cycle forever:

<figure>
<svg viewBox="0 0 600 250" width="600" role="img" aria-label="The event loop cycle: run all ready callbacks, compute how long until the next timer, wait in select for I/O or that timeout, queue callbacks for ready sockets and due timers, repeat.">
  <defs>
    <marker id="ev-arrow" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0 0 L10 4 L0 8 z" fill="currentColor"/></marker>
  </defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="20" y="30" width="230" height="56" rx="6"/>
    <rect x="350" y="30" width="230" height="56" rx="6"/>
    <rect x="350" y="160" width="230" height="56" rx="6"/>
    <rect x="20" y="160" width="230" height="56" rx="6"/>
    <path d="M250 58 L350 58" marker-end="url(#ev-arrow)"/>
    <path d="M465 86 L465 160" marker-end="url(#ev-arrow)"/>
    <path d="M350 188 L250 188" marker-end="url(#ev-arrow)"/>
    <path d="M135 160 L135 86" marker-end="url(#ev-arrow)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="135" y="52">1. Run every callback in the</text><text x="135" y="70">ready queue (task steps)</text>
    <text x="465" y="52">2. Timeout = time until the</text><text x="465" y="70">earliest timer (0 if work is ready)</text>
    <text x="465" y="182">3. select(timeout): sleep until a</text><text x="465" y="200">socket is ready or time is up</text>
    <text x="135" y="182">4. Queue callbacks for ready</text><text x="135" y="200">sockets and for due timers</text>
    <text x="300" y="128" font-size="12">one iteration of the loop</text>
  </g>
</svg>
<figcaption>One iteration of an event loop. The only place the thread sleeps is step 3, and it sleeps on everything at once.</figcaption>
</figure>

Trace `await asyncio.sleep(1)` through this:

1. `sleep` creates a Future and asks the loop to call "set this Future's result" one second from now. That goes on the timer heap.
2. `sleep` awaits the Future. It is pending, so it is yielded up to the Task, which attaches its wake-up callback and returns to the loop.
3. The loop runs other ready callbacks, then sleeps in `select` for up to one second.
4. The timer comes due. The loop runs "set result", which marks the Future done and puts the Task's wake-up callback on the ready queue.
5. On the next cycle the Task's step runs, `send` resumes the coroutine right after the `await`, and it continues.

Reading from a socket is the same story with step 1 replaced by "register this socket with the selector, and when it is readable, read and set the Future's result".

## Using asyncio

`asyncio.run(main())` creates a loop, runs `main` to completion and closes the loop. Inside, the key operations are creating tasks and awaiting them.

```python
import asyncio


async def fetch(name, delay, log):
    log.append(f"start {name}")
    await asyncio.sleep(delay)               # stands in for a network call
    log.append(f"done {name}")
    return name.upper()


async def fetch_all():
    log = []
    results = await asyncio.gather(          # run three coroutines concurrently
        fetch("a", 0.03, log),
        fetch("b", 0.01, log),
        fetch("c", 0.02, log),
    )
    return results, log


results, order = asyncio.run(fetch_all())
assert results == ["A", "B", "C"]            # gather returns results in argument order
assert order == ["start a", "start b", "start c", "done b", "done c", "done a"]
```

All three start before any finishes, and they finish in order of delay. The total time is about the longest delay, not the sum.

### Awaiting is not the same as running concurrently

`await coro()` runs that coroutine to completion before the next line. Two awaits in a row are sequential. To overlap work you must create tasks, either explicitly with `asyncio.create_task` or through `gather` or a `TaskGroup`.

```python
async def sequential_vs_concurrent():
    log = []
    await fetch("x", 0.01, log)              # finishes completely...
    await fetch("y", 0.01, log)              # ...before this starts
    sequential = list(log)

    log.clear()
    async with asyncio.TaskGroup() as group:             # Python 3.11+
        group.create_task(fetch("x", 0.01, log))
        group.create_task(fetch("y", 0.01, log))
    return sequential, log                               # the block exits when both are done


seq, conc = asyncio.run(sequential_vs_concurrent())
assert seq == ["start x", "done x", "start y", "done y"]
assert conc[:2] == ["start x", "start y"]
```

A `TaskGroup` is **structured concurrency**: tasks cannot outlive the block that started them, and if one fails the rest are cancelled and the error propagates. Prefer it to loose `create_task` calls, whose exceptions are easy to lose.

### Timeouts and cancellation

Because a suspended task is just an object waiting for a callback, cancelling it is clean: the loop resumes it by throwing `asyncio.CancelledError` into the coroutine at the `await` where it is paused. `try`/`finally` blocks and context managers run, so resources are released.

```python
async def cancel_demo():
    cleanup = []

    async def slow():
        try:
            await asyncio.sleep(10)
        finally:
            cleanup.append("released")       # runs when cancellation arrives

    try:
        await asyncio.wait_for(slow(), timeout=0.01)
    except asyncio.TimeoutError:
        return cleanup


assert asyncio.run(cancel_demo()) == ["released"]
```

Threads have no equivalent. You cannot safely kill a thread from outside, which is one of async's real advantages for network code where every operation needs a timeout.

### Coordination tools

`asyncio` has its own `Lock`, `Semaphore`, `Event`, `Condition` and `Queue`, with the same meaning as the thread versions in [Locks, races and deadlocks](./locks-races-deadlocks) except that waiting suspends the task instead of blocking the thread. A semaphore that caps concurrent requests is the one you will use most:

```python
async def limited_fetches(n, limit):
    slots = asyncio.Semaphore(limit)
    running = peak = 0

    async def one():
        nonlocal running, peak
        async with slots:
            running += 1
            peak = max(peak, running)        # no lock needed: no await between read and write
            await asyncio.sleep(0.005)
            running -= 1

    await asyncio.gather(*(one() for _ in range(n)))
    return peak


assert asyncio.run(limited_fetches(n=10, limit=3)) == 3
```

## Races still exist, at await points

On one thread, code between two awaits cannot be interleaved, so `running += 1` above is safe. But every `await` is a point where other tasks run. A check-then-act that spans an `await` is a race exactly like the threaded one:

```python
async def race_across_await():
    balance = 100

    async def withdraw(amount):
        nonlocal balance
        if balance >= amount:                # check
            await asyncio.sleep(0)           # any await lets the other task run
            balance -= amount                # act on a stale check

    await asyncio.gather(withdraw(80), withdraw(80))
    return balance


assert asyncio.run(race_across_await()) == -60
```

The fix is the same as with threads: hold an `asyncio.Lock` across the check and the act, or restructure so that no `await` sits inside the invariant. The advantage of async is that the dangerous points are visible in the source: they are exactly the `await` keywords.

## The cardinal rule: never block the loop

There is one thread. Any call that blocks it, `time.sleep`, a synchronous HTTP library, a long CPU computation, a blocking database driver, freezes every task in the program until it returns. Symptoms are timeouts everywhere and latency that grows with load.

- For blocking I/O with no async library, push it to a thread: `await asyncio.to_thread(blocking_function, args)`.
- For CPU-heavy work, push it to a process pool with `loop.run_in_executor` (see [Concurrency in Python](./python-concurrency)).
- Long loops that are pure computation should be moved out, not sprinkled with `await asyncio.sleep(0)`.

```python
import time


async def offload_demo():
    started = time.perf_counter()
    await asyncio.gather(
        *(asyncio.to_thread(time.sleep, 0.05) for _ in range(5))    # blocking calls, each in a worker thread
    )
    return time.perf_counter() - started


assert asyncio.run(offload_demo()) < 0.2         # overlapped: about 0.05 s, not the 0.25 s sequential time
```

## When async helps and when it does not

| Situation | Async? |
|---|---|
| Many network connections, mostly waiting (servers, crawlers, chat, proxies, calling several APIs or LLM endpoints at once) | Yes, this is what it is for |
| Needing timeouts and cancellation on everything | Yes |
| CPU-bound work (parsing, numeric loops, image processing) | No. One thread, one core. Use processes |
| A script making three requests | Not worth it. Threads or plain sequential code are simpler |
| Libraries you depend on are synchronous only | Painful. Use threads, or wrap calls with `to_thread` |

One structural cost deserves a name: **function coloring**. An `async` function can only be awaited from another `async` function, so making one low-level function async tends to force everything above it to become async too. Codebases end up with two worlds and adapters between them.

The same design appears across languages. JavaScript in the browser and Node.js is a single-threaded event loop with promises as its futures. Go takes a different route: it has lightweight threads (goroutines) scheduled by its runtime over an internal event loop, so code looks blocking but behaves like async.

## Common traps

- **Calling a coroutine function without `await`.** `fetch("a", 1, log)` alone creates a coroutine object and runs nothing. Python warns "coroutine was never awaited".
- **Blocking calls inside `async def`.** `time.sleep(1)` instead of `await asyncio.sleep(1)` stalls the whole program.
- **Sequential awaits when you meant concurrent.** Awaiting in a `for` loop runs one at a time. Use `gather` or a `TaskGroup`.
- **Fire-and-forget tasks.** A task created with `create_task` and never awaited can fail silently, and the loop keeps only a weak reference, so it may even be garbage collected mid-flight. Keep a reference or use a `TaskGroup`.
- **Swallowing `CancelledError`.** A bare `except:` that catches it and carries on makes the task uncancellable. Catch specific exceptions, or re-raise.
- **Unbounded concurrency.** `gather` over 50,000 requests opens 50,000 connections at once. Cap it with a semaphore.
- **Assuming no races.** State checked before an `await` may be different after it.

## Explain it simply

Picture one waiter serving a whole restaurant. The waiter never stands at a table watching people chew. They take an order, hand it to the kitchen, and immediately go to whichever table needs something next. When the kitchen rings the bell, they pick up that table's food. One person serves fifty tables because most of serving a table is waiting. An event loop is that waiter, each `async` function is a table, and `await` is the moment the waiter says "this will take a while, I'll come back when it's ready". The one thing that ruins it is a task that refuses to let go of the waiter: if they stop to cook a dish themselves, every table waits.

## Practice questions

1. What two capabilities does a single-threaded program need in order to serve many connections concurrently?
2. What does calling an `async def` function return, and when does its body start running?
3. In the hand-driven example, what does `coro.send(None)` return and why?
4. Describe the roles of a Future, a Task and the event loop in `asyncio`.
5. Trace what happens, in terms of the timer heap and ready queue, when a task executes `await asyncio.sleep(1)`.
6. Why do `await f(); await g()` and `await asyncio.gather(f(), g())` behave differently?
7. An async web server becomes unresponsive whenever one endpoint resizes a large image. Why, and what are two fixes?
8. Can an `asyncio` program have race conditions? Where exactly can they occur?
9. How is a task cancelled, and why can the same thing not be done safely to a thread?

::: details Answers
1. A way to wait on many I/O sources at once without blocking on any single one (readiness notification such as `epoll`), and a way to suspend a function mid-way and resume it later (coroutines or callbacks).
2. A coroutine object. The body does not run until something drives it: awaiting it, wrapping it in a Task, or passing it to `asyncio.run`.
3. It returns `"paused"`, the value yielded by `PauseOnce.__await__`. `send` runs the coroutine until the innermost awaitable yields, and that yielded value passes up through every `await` to the driver.
4. A Future holds a result that will arrive later, plus callbacks to run when it does. A Task is a Future that drives a coroutine: it steps it with `send`, and when the coroutine yields a pending Future, the Task registers itself to be stepped again when that Future completes. The loop runs ready callbacks, waits in `select` for I/O or the next timer, and queues the callbacks that become ready.
5. `sleep` creates a Future and puts "set its result" on the timer heap for one second ahead, then awaits it. The pending Future is yielded to the Task, which adds a wake-up callback and returns control to the loop. The loop runs other work and sleeps in `select` with a timeout of at most one second. When the timer is due, the loop runs the callback that completes the Future, which puts the Task's step on the ready queue. On the next iteration the coroutine resumes after the `await`.
6. The first runs `f` to completion before starting `g`, so the waits add up. `gather` wraps each in a Task, so both are started and their waits overlap.
7. Image resizing is CPU-bound and runs on the loop's only thread, so no other task runs until it finishes. Fixes: run it in a process pool through `run_in_executor`, or move it to a separate worker service or job queue. (`to_thread` helps only if the library releases the GIL during the work.)
8. Yes. Tasks interleave only at `await` points, so any invariant that spans an `await`, such as a check before and an update after, can be broken by another task that runs in between. Code with no `await` in it runs atomically with respect to other tasks.
9. The loop throws `CancelledError` into the coroutine at the `await` where it is suspended. Cleanup handlers run, and the task ends at a known point. A thread can be anywhere, including halfway through updating a data structure or while holding a lock, so stopping it from outside could leave shared state corrupted.
:::

## Further reading

- [Python documentation: `asyncio`](https://docs.python.org/3/library/asyncio.html), especially "Coroutines and Tasks" and "Developing with asyncio".
- [Python documentation: A Conceptual Overview of asyncio](https://docs.python.org/3/howto/a-conceptual-overview-of-asyncio.html), a HOWTO that explains futures, tasks and the loop from the inside.
- [PEP 492: Coroutines with async and await syntax](https://peps.python.org/pep-0492/) and [PEP 3156: Asynchronous IO Support Rebooted](https://peps.python.org/pep-3156/), the design documents.
- [Python documentation: `selectors`](https://docs.python.org/3/library/selectors.html).
- Dan Kegel, [The C10K problem](http://www.kegel.com/c10k.html), the essay that framed the many-connections problem.
- Nathaniel J. Smith, [Notes on structured concurrency, or: Go statement considered harmful](https://vorpus.org/blog/notes-on-structured-concurrency-or-go-statement-considered-harmful/), the argument behind task groups.
