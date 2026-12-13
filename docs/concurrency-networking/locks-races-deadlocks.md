---
title: "Locks, races and deadlocks"
description: "Mutexes, semaphores and condition variables, how they fix race conditions, and the four conditions that produce deadlock."
---

# Locks, races and deadlocks

A **race condition** is a bug where the result depends on how threads happen to interleave. Locks (mutexes), semaphores and condition variables prevent races by controlling who may run a critical section, and a **deadlock** is what happens when threads wait on each other forever.

## Where this fits

[Threads, processes and shared state](./threads-and-processes) showed the problem: when threads share memory, an unlucky interleaving can break an invariant. This chapter is the toolbox for preventing that. There are three classic synchronization primitives, and each answers a different question:

| Primitive | Question it answers |
|---|---|
| Mutex (lock) | How do I make sure only one thread is in this code at a time? |
| Semaphore | How do I let at most `k` threads in, or count available resources? |
| Condition variable | How do I sleep until some condition about shared state becomes true? |

Then comes the price of locking: deadlock, where threads wait on each other forever. The examples use Python's `threading` module, but the ideas are the same in every language and inside database engines (see [Database internals](../coursework/cs-6360-database-design) for locks on rows and tables).

## Mutexes

A **mutex** (mutual exclusion lock) has two operations. `acquire` takes the lock if it is free, and otherwise blocks the calling thread until it is. `release` frees it and lets one waiting thread proceed. Code between the two is a critical section: at most one thread runs it at a time.

```python
import threading


class Counter:
    def __init__(self):
        self.value = 0
        self._lock = threading.Lock()

    def increment(self):
        with self._lock:                 # acquire; released on exit, even on an exception
            self.value += 1              # read-modify-write is now a critical section


def hammer(counter, times):
    for _ in range(times):
        counter.increment()


shared_counter = Counter()
workers = [threading.Thread(target=hammer, args=(shared_counter, 2000)) for _ in range(4)]
for w in workers:
    w.start()
for w in workers:
    w.join()
assert shared_counter.value == 8000      # correct under every schedule
```

Rules that make locks work:

- **A lock protects data, not code.** Decide which lock guards which variables, write it down, and hold that lock for every read and every write of them. One unprotected access anywhere breaks the guarantee.
- **Always release.** Use `with lock:` (or `try`/`finally`) so an exception cannot leave the lock held forever.
- **Hold the lock across the whole invariant.** In the check-then-act example from the previous chapter, the check and the act must be inside one critical section. Locking each separately fixes nothing.
- **Keep critical sections short.** While you hold a lock, every other thread that needs it is stopped. Never hold a lock across slow I/O if you can avoid it.

```python
class Account:
    def __init__(self, balance):
        self.balance = balance
        self.lock = threading.Lock()

    def withdraw(self, amount):
        with self.lock:                          # check and act together
            if self.balance >= amount:
                self.balance -= amount
                return True
            return False


acct = Account(100)
results = []
ts = [threading.Thread(target=lambda: results.append(acct.withdraw(80))) for _ in range(2)]
for t in ts:
    t.start()
for t in ts:
    t.join()
assert sorted(results) == [False, True] and acct.balance == 20
```

### How a lock is built

A lock cannot be built from ordinary reads and writes, because "check that it is free, then mark it taken" is itself a check-then-act race. Hardware provides atomic instructions for exactly this purpose, such as **test-and-set** and **compare-and-swap** (CAS): "if this memory word equals `expected`, set it to `new`, and tell me whether you did", all as one indivisible step.

With CAS, the simplest lock is a **spinlock**: loop on `CAS(flag, 0, 1)` until it succeeds. Spinning burns CPU while waiting, which is fine for critical sections of a few instructions on a multi-core machine and terrible otherwise. General-purpose mutexes are hybrids. The uncontended path is a single atomic instruction in user space. If the lock is taken, the thread asks the kernel to put it to sleep on a wait queue (on Linux through the `futex` system call) and the releasing thread asks the kernel to wake one sleeper. So an uncontended lock is cheap, and a contended one costs system calls and context switches.

### Reentrant locks and read-write locks

A plain lock is not **reentrant**: if a thread that holds it tries to acquire it again, it waits for itself forever. A reentrant lock (`threading.RLock`) records its owner and a count, so the owner may re-acquire. It helps when one locked method calls another locked method on the same object. It can also hide a confused design, so reach for it deliberately.

A **read-write lock** allows many readers at once or one writer alone. It pays off only when reads are frequent, long and far more common than writes.

## Semaphores

A **semaphore** is a non-negative integer counter with two atomic operations, originally named P and V by Dijkstra:

- `acquire` (P, wait, down): if the counter is positive, decrement it and continue. Otherwise block until it is.
- `release` (V, signal, up): increment the counter and wake one waiter if there is one.

A semaphore initialized to 1 behaves like a mutex, with one difference: any thread may release it, not only the one that acquired it. A semaphore initialized to `k` admits at most `k` threads at once, which is the standard way to cap concurrency: at most 3 simultaneous downloads, at most 10 database connections.

```python
def run_limited(num_tasks, limit):
    slots = threading.Semaphore(limit)
    state_lock = threading.Lock()
    state = {"inside": 0, "peak": 0}

    def task():
        with slots:                              # at most `limit` threads past this line
            with state_lock:
                state["inside"] += 1
                state["peak"] = max(state["peak"], state["inside"])
            threading.Event().wait(0.005)        # pretend to work
            with state_lock:
                state["inside"] -= 1

    threads = [threading.Thread(target=task) for _ in range(num_tasks)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return state["peak"]


assert run_limited(num_tasks=12, limit=3) <= 3
```

Semaphores can also be used for signaling: a semaphore starting at 0 lets one thread wait until another has finished something, by having the first acquire and the second release.

## Condition variables

Locks keep threads out. Often a thread needs the opposite: to wait until something is true. A consumer must wait until the queue is non-empty. A producer must wait until a bounded queue has room. Checking in a loop (`while queue is empty: pass`) is **busy waiting**: it burns a core and, if it holds the lock while checking, prevents the condition from ever becoming true.

A **condition variable** is a waiting room attached to a lock. It has three operations, all called while holding the lock:

- `wait()`: atomically release the lock and go to sleep. When woken, re-acquire the lock before returning.
- `notify()`: wake one waiting thread.
- `notify_all()`: wake all of them.

The word "atomically" matters. If releasing the lock and going to sleep were two steps, a notify could arrive between them and be lost, and the waiter would sleep forever.

Here is a bounded buffer, the core of the producer-consumer pattern:

```python
from collections import deque


class BoundedBuffer:
    def __init__(self, capacity):
        self.items = deque()
        self.capacity = capacity
        self.lock = threading.Lock()
        self.not_empty = threading.Condition(self.lock)   # two waiting rooms, one lock
        self.not_full = threading.Condition(self.lock)

    def put(self, item):
        with self.lock:
            while len(self.items) == self.capacity:       # while, not if
                self.not_full.wait()
            self.items.append(item)
            self.not_empty.notify()

    def get(self):
        with self.lock:
            while not self.items:
                self.not_empty.wait()
            item = self.items.popleft()
            self.not_full.notify()
            return item


def bounded_buffer_demo():
    buf = BoundedBuffer(capacity=2)
    received = []

    def producer(start):
        for i in range(start, start + 50):
            buf.put(i)

    def consumer():
        for _ in range(50):
            received.append(buf.get())           # list.append is safe here; see the Python chapter

    threads = [threading.Thread(target=producer, args=(s,)) for s in (0, 50)]
    threads += [threading.Thread(target=consumer) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return received


assert sorted(bounded_buffer_demo()) == list(range(100))    # nothing lost, nothing duplicated
```

### Always wait in a `while` loop

The single most important rule for condition variables: re-check the condition after waking.

```text
with lock:
    while not condition_is_true():
        cond.wait()
    # here the condition is true AND we hold the lock
```

Three reasons an `if` is wrong:

1. **Wake-up is a hint, not a guarantee.** In nearly every modern system (so-called Mesa semantics), `notify` only moves a waiter to the ready queue. Before it gets the lock back, another thread may run and consume the item. When the waiter finally runs, the condition is false again.
2. **Spurious wake-ups.** Implementations are permitted to return from `wait` with no notify at all.
3. **`notify_all`** wakes several waiters when only some can proceed.

A lock plus the condition variables that go with it, wrapped up with the data they protect, is called a **monitor**. The `BoundedBuffer` class above is one. Java's `synchronized` methods and Python's `queue.Queue` are monitors too. In practice you should use a ready-made thread-safe queue rather than build your own; building one once is how you understand what it does.

## Deadlock

A **deadlock** is a state in which every thread in a set is waiting for something that only another thread in the set can provide. Nobody can move, forever.

The smallest example needs two locks and two threads that take them in opposite orders. The demo below makes the bad schedule happen every time with a barrier, and uses timeouts so that the test finishes instead of hanging:

```python
def opposite_order_demo():
    lock_a, lock_b = threading.Lock(), threading.Lock()
    both_hold_first = threading.Barrier(2)
    both_tried = threading.Barrier(2)
    got_second = {}

    def worker(name, first, second):
        with first:
            both_hold_first.wait()                   # now each thread holds one lock
            got_second[name] = second.acquire(timeout=0.05)
            both_tried.wait()                        # keep holding `first` until both have tried
            if got_second[name]:
                second.release()

    t1 = threading.Thread(target=worker, args=("t1", lock_a, lock_b))
    t2 = threading.Thread(target=worker, args=("t2", lock_b, lock_a))
    t1.start(); t2.start(); t1.join(); t2.join()
    return got_second


assert opposite_order_demo() == {"t1": False, "t2": False}   # each waited for the other
```

Without the timeout, both `acquire` calls would block forever.

<figure>
<svg viewBox="0 0 440 210" width="440" role="img" aria-label="A cycle: thread 1 holds lock A and waits for lock B, thread 2 holds lock B and waits for lock A.">
  <defs>
    <marker id="dl-arrow" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0 0 L10 4 L0 8 z" fill="currentColor"/></marker>
  </defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <circle cx="80" cy="105" r="38"/>
    <circle cx="360" cy="105" r="38"/>
    <rect x="180" y="20" width="80" height="40"/>
    <rect x="180" y="150" width="80" height="40"/>
    <path d="M180 40 L112 82" marker-end="url(#dl-arrow)"/>
    <path d="M112 128 L180 168" marker-end="url(#dl-arrow)" stroke-dasharray="6 4"/>
    <path d="M260 170 L328 128" marker-end="url(#dl-arrow)"/>
    <path d="M328 82 L260 42" marker-end="url(#dl-arrow)" stroke-dasharray="6 4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="80" y="110">thread 1</text><text x="360" y="110">thread 2</text>
    <text x="220" y="45">lock A</text><text x="220" y="175">lock B</text>
    <g font-size="12">
      <text x="128" y="50">held by</text><text x="126" y="166">waits for</text>
      <text x="312" y="166">held by</text><text x="314" y="50">waits for</text>
    </g>
  </g>
</svg>
<figcaption>A resource allocation graph. Solid arrows mean "is held by", dashed arrows mean "is waiting for". A cycle in this graph is a deadlock.</figcaption>
</figure>

### The four necessary conditions

Deadlock can occur only if all four of these hold at once (the Coffman conditions):

1. **Mutual exclusion.** A resource can be held by only one thread at a time.
2. **Hold and wait.** A thread holds one resource while waiting for another.
3. **No preemption.** A resource cannot be taken away from its holder. Only the holder can release it.
4. **Circular wait.** There is a cycle of threads, each waiting for a resource held by the next.

Because all four are necessary, breaking any one prevents deadlock. That gives a menu:

| Break | How | Cost |
|---|---|---|
| Mutual exclusion | Do not share, use immutable data, or use lock-free atomic operations | Not always possible |
| Hold and wait | Acquire everything you need in one step, or release what you hold before waiting | Lower concurrency, you must know your needs in advance |
| No preemption | Use `acquire(timeout=...)` or try-lock. On failure, release everything, back off, retry | Risk of livelock, retry logic is easy to get wrong |
| Circular wait | Define a global order on locks and always acquire in that order | Needs discipline across the whole codebase |

**Lock ordering** is the workhorse. If every thread acquires locks in increasing rank, no cycle can form: a cycle would need some thread to hold a higher lock while waiting for a lower one. For the classic bank transfer, order by account ID:

```python
class BankAccount:
    def __init__(self, account_id, balance):
        self.id = account_id
        self.balance = balance
        self.lock = threading.Lock()


def transfer(src, dst, amount):
    first, second = sorted((src, dst), key=lambda a: a.id)   # global order: lower id first
    with first.lock:
        with second.lock:
            if src.balance >= amount:
                src.balance -= amount
                dst.balance += amount


def transfer_demo():
    x, y = BankAccount(1, 1000), BankAccount(2, 1000)
    t1 = threading.Thread(target=lambda: [transfer(x, y, 1) for _ in range(500)])
    t2 = threading.Thread(target=lambda: [transfer(y, x, 1) for _ in range(500)])
    t1.start(); t2.start(); t1.join(); t2.join()
    return x.balance, y.balance


assert transfer_demo() == (1000, 1000)       # opposite directions, no deadlock, money conserved
```

Without the `sorted` line, `transfer(x, y)` and `transfer(y, x)` running together are exactly the opposite-order demo above.

The same reasoning solves the **dining philosophers** problem: five philosophers sit around a table with one fork between each pair, and each needs both neighbors' forks to eat. If everyone picks up the left fork first, all five can hold one fork and wait forever. Number the forks and have everyone pick up the lower-numbered one first, and one philosopher reaches the other way, which breaks the cycle.

### Detecting deadlock

Systems that cannot prevent deadlock, databases in particular, detect it instead. Build a **wait-for graph** with an edge from each waiting thread (or transaction) to the one holding what it wants. A cycle means deadlock. The system then picks a victim, aborts it to release its locks, and lets it retry.

```python
def find_deadlock(wait_for):
    """wait_for maps each thread to the threads it is waiting on. Returns True if there is a cycle."""
    WHITE, GRAY, BLACK = 0, 1, 2
    color = {t: WHITE for t in wait_for}

    def visit(t):
        color[t] = GRAY                          # on the current path
        for nxt in wait_for.get(t, ()):
            if color.get(nxt, WHITE) == GRAY:
                return True                      # back edge: a cycle
            if color.get(nxt, WHITE) == WHITE and visit(nxt):
                return True
        color[t] = BLACK
        return False

    return any(color[t] == WHITE and visit(t) for t in list(wait_for))


assert find_deadlock({"T1": ["T2"], "T2": ["T1"]}) is True
assert find_deadlock({"T1": ["T2"], "T2": ["T3"], "T3": []}) is False
assert find_deadlock({"T1": ["T2"], "T2": ["T3"], "T3": ["T1"], "T4": ["T1"]}) is True
```

This is depth-first search for a back edge, $O(V + E)$ time (see [Graph traversal](../dsa/graph-traversal)). A third strategy, **avoidance**, has the system check before granting each request that some safe completion order still exists (the Banker's algorithm). It requires knowing every thread's maximum needs in advance, so it is rare outside textbooks.

### Relatives of deadlock

- **Livelock.** Threads are not blocked, but they keep reacting to each other and make no progress: two people in a corridor who both step aside the same way, again and again. Try-lock with immediate retry can do this. The cure is randomized backoff.
- **Starvation.** One thread never gets the resource because others always get in first. Fair (queue-ordered) locks prevent it at some cost in throughput.
- **Priority inversion.** A high-priority thread waits for a lock held by a low-priority thread, which never runs because medium-priority threads keep the CPU. The fix is priority inheritance: the lock holder temporarily runs at the priority of the highest waiter.

## Choosing granularity

One big lock around everything (a **coarse-grained** lock) is simple and hard to get wrong, but it serializes all work. Many small locks (**fine-grained**) allow more parallelism and bring lock-ordering problems and more overhead. Start coarse. Split a lock only when measurement shows it is contended. Better yet, avoid the shared state: a queue between threads replaces most hand-written locking.

## Common traps

- **Using `if` instead of `while` around `wait()`.** The condition may be false again by the time the thread runs.
- **Forgetting to notify,** or notifying the wrong condition variable. The waiter sleeps forever. When in doubt, `notify_all` is slower and safer.
- **Calling unknown code while holding a lock.** A callback or an overridable method may take other locks, block on I/O or call back into you. This is how lock-order cycles sneak in.
- **Locking the wrong thing.** Creating a new `Lock()` inside the function gives each call its own lock, which protects nothing.
- **Different locks for the same data.** Two methods guarding the same list with two different locks do not exclude each other.
- **Atomic pieces, non-atomic whole.** A thread-safe dictionary does not make `if k not in d: d[k] = v` safe. The compound action needs its own lock.
- **Releasing a lock you do not hold,** for example in a `finally` that runs even though `acquire` failed.

## Explain it simply

A lock is the key to a single-person bathroom: whoever has the key is inside, everyone else waits in line, and when you leave you hand the key on. A semaphore is a parking garage counter that lets a car in only while spaces remain. A condition variable is a waiting room: you sit down and are called when what you are waiting for might be ready, and you check for yourself before going in. Deadlock is two people each holding one of the two keys the other needs, each politely waiting for the other to go first, forever. The usual cure is a house rule that everybody always picks up the keys in the same order.

## Practice questions

1. Why must the check and the update in `withdraw` be inside the same critical section?
2. What is the difference between a mutex and a semaphore initialized to 1?
3. A thread calls `cond.wait()`. What happens to the lock, and what is true when `wait` returns?
4. Give two reasons a waiter must re-check its condition in a `while` loop.
5. State the four conditions for deadlock. Which one does lock ordering break, and why does it work?
6. Thread 1 runs `lock(A); lock(B)`. Thread 2 runs `lock(B); lock(C)`. Thread 3 runs `lock(C); lock(A)`. Can this deadlock? Describe the schedule and a fix.
7. What is the difference between deadlock, livelock and starvation?
8. Why is a spinlock a poor choice on a single-core machine?
9. A bounded buffer uses one condition variable for both "not full" and "not empty" and calls `notify()`. What can go wrong?

::: details Answers
1. Otherwise another thread can change the balance between the check and the update, so the update acts on a stale check and can overdraw. The invariant spans both steps, so both must be atomic together.
2. Ownership. A mutex must be released by the thread that acquired it. A semaphore is a counter that any thread may increment, which makes it usable for signaling between threads but also easier to misuse.
3. `wait` atomically releases the lock and blocks the thread. When it returns, the thread holds the lock again. The condition it was waiting for may or may not be true.
4. Another thread may have run between the notify and the waiter re-acquiring the lock and made the condition false again. Spurious wake-ups are permitted. `notify_all` wakes more waiters than can proceed.
5. Mutual exclusion, hold and wait, no preemption, circular wait. Lock ordering breaks circular wait: if locks are always taken in increasing rank, a cycle would require some thread to hold a higher-ranked lock while waiting for a lower one, which the rule forbids.
6. Yes. Each thread takes its first lock (1 holds A, 2 holds B, 3 holds C), then each waits for the next: 1 for B, 2 for C, 3 for A. That is a cycle of three. Fix: rank the locks A, B, C and make thread 3 take A before C.
7. Deadlock: threads are blocked forever waiting on each other. Livelock: threads keep running and reacting to each other but make no progress. Starvation: the system as a whole progresses, but one thread never gets its turn.
8. If the lock is held, the holder is not running (there is only one core), so spinning cannot see the lock released until the spinner's time slice ends. The spin is pure waste. Blocking lets the holder run.
9. A `notify()` meant for a consumer can wake another producer (or the reverse). That thread re-checks, finds its condition false and goes back to sleep, and the wake-up is consumed with nobody able to proceed. Every thread can end up asleep. Use two condition variables or `notify_all()`.
:::

## Further reading

- Remzi and Andrea Arpaci-Dusseau, [Operating Systems: Three Easy Pieces](https://pages.cs.wisc.edu/~remzi/OSTEP/), free online. Chapters "Locks", "Condition Variables", "Semaphores" and "Common Concurrency Problems".
- [Python documentation: `threading`](https://docs.python.org/3/library/threading.html), sections on Lock, RLock, Condition, Semaphore and Barrier.
- Allen B. Downey, [The Little Book of Semaphores](https://greenteapress.com/wp/semaphores/), free under CC BY-NC-SA 4.0. A large collection of synchronization puzzles.
- E. G. Coffman, M. Elphick and A. Shoshani, "System Deadlocks", ACM Computing Surveys, 1971. The origin of the four conditions.
