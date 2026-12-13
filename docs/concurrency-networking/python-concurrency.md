---
title: "Concurrency in Python"
description: "The GIL, threading, multiprocessing and asyncio compared, with thread pools, process pools and the producer-consumer pattern."
---

# Concurrency in Python

Python offers three ways to do work concurrently: **threads** (limited by the GIL for CPU-bound code), **processes** (true parallelism, at the cost of copying data) and **asyncio** (one thread, many coroutines). This chapter compares them and shows when to pick each.

## Where this fits

The earlier chapters in this part were about ideas that apply everywhere: [threads and processes](./threads-and-processes), [locks](./locks-races-deadlocks) and [event loops](./async-and-event-loops). Python adds one fact of its own that changes which tool you pick: in the standard interpreter, only one thread executes Python code at a time. This chapter explains that fact, then turns the three models into a decision you can make quickly, and covers the two patterns you will use most: worker pools and producer-consumer queues.

## The Global Interpreter Lock

CPython, the standard Python interpreter, has a **Global Interpreter Lock** (GIL): a single mutex that a thread must hold to execute Python bytecode. Many threads can exist, but at any instant only one is running Python code.

**Why it exists.** CPython manages memory with reference counting: every object carries a count of references to it, updated constantly (see [References, copies and mutation](../python/references-and-copies)). If two threads changed a count at the same time without protection, updates would be lost and objects would be freed while still in use. One big lock protects every reference count and every internal structure at once, keeps single-threaded code fast, and makes C extensions simple to write. The price is paid by multi-threaded, CPU-heavy programs.

**How threads take turns.** A running thread gives up the GIL in two situations:

- It is about to **block**: reading a socket or file, `time.sleep`, waiting for a lock, waiting for a subprocess. The thread releases the GIL before the blocking call and re-acquires it afterwards.
- Another thread is waiting and the **switch interval** (5 milliseconds by default, see `sys.getswitchinterval()`) has passed. The interpreter asks the running thread to release the GIL between bytecode instructions.

C extensions can also release the GIL around long computations that do not touch Python objects. NumPy does this for many array operations, and so do compression and hashing functions in the standard library on large inputs.

<figure>
<svg viewBox="0 0 600 190" width="600" role="img" aria-label="Two timelines. For CPU-bound work, two threads alternate holding the GIL and the total time equals the sum. For I/O-bound work, each thread holds the GIL briefly and their waits overlap.">
  <g fill="currentColor" stroke="none" fill-opacity="0.75">
    <rect x="120" y="30" width="80" height="16"/><rect x="280" y="30" width="80" height="16"/><rect x="440" y="30" width="80" height="16"/>
    <rect x="200" y="54" width="80" height="16"/><rect x="360" y="54" width="80" height="16"/><rect x="520" y="54" width="60" height="16"/>
    <rect x="120" y="120" width="18" height="16"/><rect x="330" y="120" width="18" height="16"/>
    <rect x="138" y="144" width="18" height="16"/><rect x="348" y="144" width="18" height="16"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.2" stroke-dasharray="4 3">
    <rect x="138" y="120" width="192" height="16"/><rect x="156" y="144" width="192" height="16"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="10" y="18" font-size="13">CPU-bound: threads take turns, no speedup</text>
    <text x="10" y="43">thread 1</text><text x="10" y="67">thread 2</text>
    <text x="10" y="108" font-size="13">I/O-bound: the GIL is released while waiting, so waits overlap</text>
    <text x="10" y="133">thread 1</text><text x="10" y="157">thread 2</text>
    <text x="120" y="182">solid = holding the GIL and running Python code, dashed = blocked on I/O with the GIL released</text>
  </g>
</svg>
<figcaption>The GIL serializes computation, not waiting.</figcaption>
</figure>

**What follows from this:**

- Threads do **not** speed up CPU-bound pure-Python code. Two threads each counting to fifty million take about as long as one thread doing both, sometimes longer because of switching.
- Threads **do** speed up I/O-bound code, because a thread waiting on the network is not holding the GIL.
- The GIL does **not** make your code thread-safe. It protects the interpreter's internals. A switch can happen between any two bytecode instructions, and `counter += 1` is several instructions, so every race from the earlier chapters is still possible. Some single operations on built-in types (such as `list.append` or `d[k] = v`) happen to be atomic, because each is one call into C that holds the GIL throughout. Treat that as an implementation detail, and use a lock or a queue for anything that involves more than one step.

**The GIL is becoming optional.** [PEP 703](https://peps.python.org/pep-0703/) defines a free-threaded build of CPython without the GIL. It shipped as an experimental build in Python 3.13, and [PEP 779](https://peps.python.org/pep-0779/) made it an officially supported, still optional, build in 3.14. The default interpreter you get from `python3` still has the GIL. On a free-threaded build, threads run Python code in parallel, and correct locking becomes more important, not less. Everything in this chapter about choosing by workload still describes the default build, and the reasoning about correctness applies to both.

## Three models, one decision

| | `threading` | `multiprocessing` | `asyncio` |
|---|---|---|---|
| Unit | OS thread | OS process | coroutine (task) on one thread |
| Switching | preemptive, by the OS and interpreter | preemptive, by the OS | cooperative, at `await` |
| Parallel CPU work | no (default build) | yes | no |
| Memory | shared | separate, data is pickled across | shared, single thread |
| Cost per unit | moderate (a stack, a kernel thread) | high (an interpreter per process) | tiny (an object) |
| Good for | blocking I/O, modest concurrency, wrapping sync libraries | CPU-bound work | very many connections, timeouts, cancellation |

The decision has two questions:

<figure>
<svg viewBox="0 0 600 240" width="600" role="img" aria-label="Decision tree. If the work is CPU-bound, use processes or a native library that releases the GIL. If it is I/O-bound and there are very many concurrent operations or async libraries are in use, use asyncio. Otherwise use a thread pool.">
  <defs>
    <marker id="py-arrow" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0 0 L10 4 L0 8 z" fill="currentColor"/></marker>
  </defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="190" y="10" width="220" height="40" rx="6"/>
    <rect x="10" y="100" width="230" height="52" rx="6"/>
    <rect x="320" y="100" width="270" height="52" rx="6"/>
    <rect x="270" y="190" width="150" height="40" rx="6"/>
    <rect x="440" y="190" width="150" height="40" rx="6"/>
    <path d="M240 50 L140 100" marker-end="url(#py-arrow)"/>
    <path d="M360 50 L450 100" marker-end="url(#py-arrow)"/>
    <path d="M410 152 L360 190" marker-end="url(#py-arrow)"/>
    <path d="M500 152 L515 190" marker-end="url(#py-arrow)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="300" y="35">Is the time spent computing or waiting?</text>
    <text x="125" y="122">Process pool, or a library that</text><text x="125" y="140">releases the GIL (NumPy)</text>
    <text x="455" y="122">Thousands of connections, or an</text><text x="455" y="140">async stack already in use?</text>
    <text x="345" y="215">Thread pool</text><text x="515" y="215">asyncio</text>
    <g font-size="12">
      <text x="160" y="78">computing</text><text x="430" y="78">waiting</text>
      <text x="368" y="176">no</text><text x="522" y="176">yes</text>
    </g>
  </g>
</svg>
<figcaption>Classify the workload first. CPU-bound work needs more cores. I/O-bound work needs overlapped waiting.</figcaption>
</figure>

If you do not know which kind of work you have, measure. A profiler, or just watching CPU usage, tells you: a process pinned at 100% of one core is CPU-bound, and one that is mostly idle while slow is I/O-bound.

## Thread pools with `concurrent.futures`

Creating a thread per task is wasteful and unbounded. A **pool** keeps a fixed number of worker threads alive and feeds them tasks from a queue. `concurrent.futures` is the standard high-level interface.

```python
import time
from concurrent.futures import ThreadPoolExecutor, as_completed


def slow_io(n):
    time.sleep(0.05)                 # stands in for a network call; the GIL is released
    return n * n


def pooled_squares():
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(slow_io, range(8)))      # results in input order
    return results, time.perf_counter() - started


squares, elapsed = pooled_squares()
assert squares == [0, 1, 4, 9, 16, 25, 36, 49]
assert elapsed < 0.3                 # 8 waits of 0.05 s overlapped, not 0.4 s in a row
```

The pieces:

- `pool.submit(fn, *args)` schedules one call and immediately returns a **Future**, a handle to a result that will exist later. `future.result()` blocks until it is ready and re-raises any exception the task raised.
- `pool.map(fn, iterable)` submits one call per item and yields results in input order.
- `as_completed(futures)` yields futures as they finish, whatever order that is. Use it to handle results as soon as they are ready.
- The `with` block waits for all submitted work and then shuts the workers down.

```python
def risky(n):
    if n == 3:
        raise ValueError("bad input 3")
    return n


def collect_results():
    good, bad = [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(risky, n): n for n in range(5)}
        for fut in as_completed(futures):
            try:
                good.append(fut.result())            # the exception surfaces here, in the caller
            except ValueError as err:
                bad.append((futures[fut], str(err)))
    return sorted(good), bad


assert collect_results() == ([0, 1, 2, 4], [(3, "bad input 3")])
```

An exception inside a worker does not crash the program or print anything. It waits inside the Future. If you never call `result()`, you never learn about it.

## Process pools for CPU-bound work

`ProcessPoolExecutor` has the same interface, but the workers are separate processes, each with its own interpreter and its own GIL. That gives real parallelism across cores.

```python
import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor


def parallel_factorial_digits(numbers):
    context = multiprocessing.get_context("spawn")       # start fresh interpreters
    with ProcessPoolExecutor(max_workers=2, mp_context=context) as pool:
        return [len(str(f)) for f in pool.map(math.factorial, numbers)]


assert parallel_factorial_digits([10, 100, 1000]) == [7, 158, 2568]
```

Processes share nothing, so everything that crosses the boundary is **pickled**, sent through a pipe and unpickled on the other side. That has consequences:

- **Arguments and results must be picklable.** Module-level functions, numbers, strings, lists and dicts are. Lambdas, nested functions, open files, locks and database connections are not.
- **Transfer costs time.** Sending a large array to a worker copies it. If the task is small, the copying can cost more than the computation saves. Send work in chunks (`pool.map(fn, items, chunksize=1000)`), send a file name instead of the file's contents, or use `multiprocessing.shared_memory` for large arrays.
- **Global state is not shared.** A worker that appends to a global list changes its own copy. The parent sees nothing.
- **Start methods differ.** `fork` copies the parent process as it is, which is fast but unsafe in a process that already has threads. `spawn` starts a fresh interpreter and re-imports your main module, which is why scripts need the `if __name__ == "__main__":` guard: without it each child would re-run the code that creates the pool. `forkserver` is a middle path. The default has moved away from `fork` over time (macOS since Python 3.8, Linux in 3.14), so write code that works under `spawn`.

Before reaching for processes, check whether a native library already does the heavy part. A NumPy matrix product runs in optimized C, often on several cores, with the GIL released. Vectorizing a loop usually beats parallelizing it.

### How much faster can it get?

If a fraction $p$ of a program's time can be parallelized and you have $n$ workers, **Amdahl's law** gives the best possible speedup:

$$
S(n) = \frac{1}{(1 - p) + \frac{p}{n}}
$$

```python
def amdahl_speedup(p, n):
    return 1 / ((1 - p) + p / n)


assert round(amdahl_speedup(0.9, 8), 2) == 4.71          # 90% parallel, 8 cores: under 5x
assert round(amdahl_speedup(0.9, 10**9), 1) == 10.0      # limit is 1 / (1 - p)
```

The serial part dominates quickly. With 10% serial work, no number of cores gives more than 10x. Pickling, process start-up and merging results all count as serial work.

## Producer-consumer with queues

The most useful concurrency pattern has almost no visible locking. **Producers** put work items on a queue. **Consumers** take items off and process them. The queue is the only shared object, and it is thread-safe: `queue.Queue` is a monitor like the bounded buffer built in [Locks, races and deadlocks](./locks-races-deadlocks).

```python
import queue
import threading

STOP = object()                              # a unique sentinel meaning "no more work"


def run_pipeline(items, num_workers):
    tasks = queue.Queue(maxsize=4)           # bounded: a full queue blocks the producer
    results = queue.Queue()

    def producer():
        for item in items:
            tasks.put(item)                  # blocks while the queue is full
        for _ in range(num_workers):
            tasks.put(STOP)                  # one sentinel per consumer

    def consumer():
        while True:
            item = tasks.get()               # blocks while the queue is empty
            if item is STOP:
                break
            results.put(item * 2)

    threads = [threading.Thread(target=producer)]
    threads += [threading.Thread(target=consumer) for _ in range(num_workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return sorted(results.get() for _ in range(results.qsize()))


assert run_pipeline(range(20), num_workers=3) == [2 * i for i in range(20)]
```

Why this design is so common:

- **Decoupling.** Producers and consumers do not know about each other. You can change the number of either.
- **Backpressure.** The bound on the queue is a feature. If consumers fall behind, `put` blocks and the producer slows down. An unbounded queue hides the problem until memory runs out.
- **Ownership.** Each item is touched by one thread at a time, so the items themselves need no locks.
- **Clean shutdown.** A sentinel value per consumer tells each one to exit after finishing the real work ahead of it in the queue.

The same shape scales beyond one machine: replace the in-memory queue with a message broker and the threads with services, and you have the queue-based architecture described in [System design fundamentals](../system-design/fundamentals).

### A thread pool is producer-consumer

A thread pool is this pattern with functions as the items. Here is a minimal one, to show there is nothing more inside `ThreadPoolExecutor` than a queue, some workers and a way to hand back results:

```python
class TinyFuture:
    def __init__(self):
        self._done = threading.Event()
        self._value = None
        self._error = None

    def _set(self, value=None, error=None):
        self._value, self._error = value, error
        self._done.set()

    def result(self):
        self._done.wait()                    # block until a worker has finished the task
        if self._error is not None:
            raise self._error
        return self._value


class TinyPool:
    def __init__(self, num_workers):
        self._tasks = queue.Queue()
        self._threads = [threading.Thread(target=self._work) for _ in range(num_workers)]
        for t in self._threads:
            t.start()

    def _work(self):
        while True:
            job = self._tasks.get()
            if job is None:
                return
            fn, args, future = job
            try:
                future._set(value=fn(*args))
            except Exception as err:         # hand the error to whoever asks for the result
                future._set(error=err)

    def submit(self, fn, *args):
        future = TinyFuture()
        self._tasks.put((fn, args, future))
        return future

    def shutdown(self):
        for _ in self._threads:
            self._tasks.put(None)
        for t in self._threads:
            t.join()


tiny = TinyPool(num_workers=3)
futs = [tiny.submit(pow, 2, n) for n in range(10)]
assert [f.result() for f in futs] == [2 ** n for n in range(10)]
failing = tiny.submit(int, "not a number")
try:
    failing.result()
    raise AssertionError("expected ValueError")
except ValueError:
    pass
tiny.shutdown()
```

### Sizing a pool

- **CPU-bound process pool:** about the number of cores (`os.cpu_count()`). More workers than cores only adds switching.
- **I/O-bound thread pool:** can be much larger than the core count, since threads mostly wait. The real limit is what the other side tolerates: a database's connection limit, an API's rate limit, your own memory. Start small, measure, raise.
- **Always bounded.** An unbounded number of threads, tasks or queued items turns a slow dependency into an out-of-memory crash.

## Combining the models

Real programs mix them, with one rule: keep each kind of work in the place suited to it.

- An `asyncio` server handles connections on the event loop, sends blocking library calls to threads with `asyncio.to_thread`, and sends CPU-heavy work to a process pool with `loop.run_in_executor`.
- A data pipeline uses a process pool for parsing and a thread pool for uploads.
- A machine learning data loader uses worker processes to decode and augment samples while the main process feeds the GPU.

## Other useful tools

- `threading.local()` gives each thread its own copy of an attribute, which is useful for per-thread connections.
- `threading.Event` is a flag threads can wait on, the simple way to tell a worker loop to stop.
- A **daemon thread** (`Thread(daemon=True)`) does not keep the program alive. It is killed abruptly at exit, so never let one hold data that must be flushed.
- `multiprocessing.Queue` and `Pipe` pass pickled messages between processes.

## Common traps

- **Threads for CPU-bound work.** No speedup on the default build. Use processes or vectorize.
- **Believing the GIL removes races.** It does not. Compound operations still interleave.
- **Processes for tiny tasks.** Pickling and scheduling overhead can make the parallel version slower than a plain loop. Batch the work.
- **Forgetting the `__main__` guard** in a script that starts processes. Under `spawn` the children re-import the script.
- **Unpicklable work.** Passing a lambda or a method of an object holding a socket to a process pool fails with a pickling error.
- **Ignoring futures.** An exception in a worker stays hidden until `result()` is called.
- **Unbounded queues and pools.** They convert overload into memory exhaustion instead of backpressure.
- **One sentinel for many consumers.** The first consumer to see it exits and the rest wait forever. Send one per consumer.
- **Mutating shared objects from pool workers.** A thread pool does not make your functions thread-safe. Return results instead of writing to shared state.

## Explain it simply

Python's interpreter has one talking stick, and only the thread holding it may run Python code. Threads pass the stick around quickly, and a thread that is waiting for the network or disk puts the stick down while it waits. So threads are great when the work is mostly waiting, and useless when everybody wants to compute at once. For heavy computing you start several separate Python programs, each with its own stick, and mail data between them. For enormous numbers of waiting tasks you use one thread that hops between them, which is asyncio. In all three, the tidy way to organize things is a conveyor belt: some workers put jobs on the belt, others take jobs off, and nobody reaches into anybody else's hands.

## Practice questions

1. What is the GIL and why does CPython have one?
2. In which two situations does a thread give up the GIL?
3. You have 10,000 URLs to download and then a CPU-heavy parse of each page. Which tools would you use for each stage, and why?
4. Why can `counter += 1` still lose updates under the GIL?
5. Why must arguments to a process pool be picklable, and why does a script that uses `spawn` need `if __name__ == "__main__":`?
6. A program is 80% parallelizable. What is the maximum speedup on 4 cores, and with unlimited cores?
7. In the producer-consumer pipeline, what does `maxsize=4` buy you? What breaks if the producer sends only one sentinel to three consumers?
8. A worker function in a `ThreadPoolExecutor` raises an exception. What happens, and how do you see it?
9. What changes on a free-threaded (no-GIL) build of Python, and what does not?

::: details Answers
1. A mutex inside CPython that a thread must hold to execute Python bytecode, so only one thread runs Python code at a time. It protects reference counts and other interpreter internals cheaply, keeping single-threaded code fast and C extensions simple.
2. When it is about to block (I/O, sleep, waiting on a lock), and when another thread is waiting and the switch interval (5 ms by default) has elapsed. C extensions can also release it around long native computations.
3. Downloads are I/O-bound: a thread pool, or `asyncio` with a semaphore to cap concurrency, since the waits overlap and the GIL is released while waiting. Parsing is CPU-bound: a process pool sized to the core count, so each parse runs on its own interpreter in parallel.
4. It compiles to several bytecode instructions (load, add, store), and the interpreter can switch threads between them. Two threads can both load the old value before either stores.
5. Processes have separate memory, so arguments and results are serialized with pickle and sent through a pipe. Under `spawn`, each child starts a fresh interpreter and imports the main module, and without the guard that import would execute the pool-creating code again in every child.
6. $1 / (0.2 + 0.8/4) = 2.5$ on 4 cores. With unlimited cores the limit is $1 / 0.2 = 5$.
7. Backpressure: when consumers are slower than the producer, `put` blocks and memory stays bounded. With one sentinel, one consumer exits and the other two block forever in `get`, so `join` never returns.
8. The exception is captured in the task's Future. Nothing is printed and other tasks continue. It is re-raised in the caller when `future.result()` is called (or when iterating `pool.map` reaches that item).
9. Threads can execute Python code in parallel on several cores, so CPU-bound threaded code can speed up. Race conditions are not removed: more interleavings become possible in practice, so locks, queues and avoiding shared state matter at least as much.
:::

## Further reading

- [Python documentation: `concurrent.futures`](https://docs.python.org/3/library/concurrent.futures.html), [`threading`](https://docs.python.org/3/library/threading.html), [`multiprocessing`](https://docs.python.org/3/library/multiprocessing.html) and [`queue`](https://docs.python.org/3/library/queue.html).
- [Python glossary: global interpreter lock](https://docs.python.org/3/glossary.html#term-global-interpreter-lock) and [Python FAQ: What kinds of global value mutation are thread-safe?](https://docs.python.org/3/faq/library.html#what-kinds-of-global-value-mutation-are-thread-safe)
- [PEP 703: Making the Global Interpreter Lock Optional in CPython](https://peps.python.org/pep-0703/) and [PEP 779: Criteria for supported status for free-threaded Python](https://peps.python.org/pep-0779/).
- [Python documentation: Python support for free threading](https://docs.python.org/3/howto/free-threading-python.html).
- Remzi and Andrea Arpaci-Dusseau, [Operating Systems: Three Easy Pieces](https://pages.cs.wisc.edu/~remzi/OSTEP/), free online. The "Condition Variables" chapter develops the producer-consumer problem in detail.
