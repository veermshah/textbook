---
title: "Threads, processes and shared state"
description: "What processes and threads are, what they share, why shared memory causes race conditions, and what a memory model promises."
---

# Threads, processes and shared state

A **process** is a running program with its own memory; a **thread** is a separate line of execution inside a process that shares that memory with the other threads. Sharing makes threads cheap to communicate and also causes race conditions, which this chapter explains.

## Where this fits

Every program you have written so far in this book runs one instruction after another. Real systems do many things at once: a web server handles thousands of requests, a training job loads data while the GPU computes, a phone keeps its screen responsive while it downloads. This chapter introduces the two units the operating system gives you for that, the process and the thread, and the central problem that appears the moment two of them touch the same data: the race condition.

The rest of this part builds on it. [Locks, races and deadlocks](./locks-races-deadlocks) gives the tools for fixing races. [Async, await and event loops](./async-and-event-loops) shows a way to get concurrency on a single thread. [Concurrency in Python](./python-concurrency) applies all of it to one language. The operating system's side of the story (scheduling, virtual memory) is in [Operating systems](../systems-and-theory/operating-systems).

## Concurrency and parallelism are different words

- **Concurrency** is about structure: a program is concurrent when it has several tasks in progress at the same time, whose steps may interleave. One cook making three dishes by switching between them is concurrent.
- **Parallelism** is about execution: two things literally run at the same instant, which needs more than one CPU core. Three cooks making three dishes is parallel.

A single core can run a concurrent program by switching between tasks quickly. Parallelism is one way to execute a concurrent program faster. The bugs in this chapter come from concurrency, so they can appear even on one core.

## Processes

A **process** is a running program together with everything the operating system keeps for it:

- its own **virtual address space**: code, global data, heap and stacks, mapped so that address `0x1000` in one process has nothing to do with address `0x1000` in another;
- open **file descriptors** (files, sockets, pipes);
- identity and bookkeeping: process ID, owner, working directory, environment variables, signal handlers.

The key property is **isolation**. One process cannot read or corrupt another's memory, because the hardware's memory management unit translates every address through per-process page tables and the kernel controls those tables. If a process crashes, the others keep running. To cooperate, processes must use explicit channels that the kernel provides: pipes, sockets, files, or a region of memory that both ask to share.

## Threads

A **thread** is one sequence of execution inside a process. Every process starts with one thread and can create more. All threads in a process share the address space and the open files. Each thread has only a small private part:

- its own **stack** (local variables and the chain of function calls in progress),
- its own **registers**, including the program counter that says which instruction it is on,
- a little kernel bookkeeping (thread ID, scheduling state).

<figure>
<svg viewBox="0 0 620 250" width="620" role="img" aria-label="Two processes. The first has three threads sharing one heap, globals and code but each with its own stack and registers. The second is isolated with its own memory.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="30" width="380" height="210" rx="6"/>
    <rect x="430" y="30" width="180" height="210" rx="6"/>
    <rect x="25" y="55" width="350" height="34"/>
    <rect x="25" y="97" width="350" height="34"/>
    <rect x="25" y="150" width="105" height="78"/>
    <rect x="147" y="150" width="105" height="78"/>
    <rect x="270" y="150" width="105" height="78"/>
    <rect x="445" y="55" width="150" height="34"/>
    <rect x="445" y="97" width="150" height="34"/>
    <rect x="445" y="150" width="150" height="78"/>
    <path d="M400 20 L400 248 M420 20 L420 248" stroke-dasharray="4 4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="200" y="20">Process A (one address space)</text>
    <text x="520" y="20">Process B</text>
    <text x="200" y="77">code and global variables (shared)</text>
    <text x="200" y="119">heap: objects, open files (shared)</text>
    <text x="77" y="172">thread 1</text><text x="199" y="172">thread 2</text><text x="322" y="172">thread 3</text>
    <g font-size="12">
      <text x="77" y="194">own stack</text><text x="199" y="194">own stack</text><text x="322" y="194">own stack</text>
      <text x="77" y="212">own registers</text><text x="199" y="212">own registers</text><text x="322" y="212">own registers</text>
      <text x="520" y="77">code, globals</text>
      <text x="520" y="119">heap</text>
      <text x="520" y="180">thread 1</text>
      <text x="520" y="200">own stack, registers</text>
    </g>
  </g>
</svg>
<figcaption>Threads of one process share code, globals and the heap, and each keeps a private stack and registers. A different process shares nothing unless both ask the kernel for a channel.</figcaption>
</figure>

Because the heap is shared, two threads can hold references to the same object, and communicating is as cheap as writing to a variable. That is the attraction of threads and the source of every problem below.

### Comparing the two

| | Processes | Threads (in one process) |
|---|---|---|
| Memory | separate address spaces | one shared address space |
| Communication | pipes, sockets, shared memory regions; data is usually copied or serialized | read and write the same objects directly |
| Creation and switching cost | higher | lower |
| A crash or memory corruption | contained in that process | takes down or corrupts the whole process |
| Main risk | overhead, complexity of passing data | races on shared state |

### What a context switch costs

A core runs one thread at a time. To give another thread a turn, the kernel performs a **context switch**: save the running thread's registers, pick the next thread, restore its registers and continue. A switch happens when a thread blocks (waiting for I/O, a lock or a timer), when it uses up its time slice and a timer interrupt fires (**preemption**), or when it yields voluntarily.

The direct cost is small, on the order of microseconds. The indirect cost is often larger: the new thread's data is not in the CPU caches, so it runs slowly for a while. Switching between threads of different processes also changes the address space, which invalidates cached address translations. This is why a design with tens of thousands of threads that are constantly switching spends much of its time not doing useful work, a problem the event loop in [Async, await and event loops](./async-and-event-loops) was invented to avoid.

The crucial fact for correctness: **with preemption, a switch can happen between any two machine instructions**, and you do not control when.

## The lost update: a race in slow motion

Take the statement `counter = counter + 1`. It looks like one step. The machine does three:

1. **read** the current value of `counter` into a register,
2. **add** one to the register,
3. **write** the register back to `counter`.

Now run that statement in two threads, starting from `counter == 0`. If the threads take turns, the result is 2. But this interleaving is also possible:

<figure>
<svg viewBox="0 0 560 210" width="560" role="img" aria-label="A timeline. Thread A reads 0, thread B reads 0, thread A writes 1, thread B writes 1. The final value is 1 even though two increments ran.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M110 55 L540 55 M110 115 L540 115 M110 175 L540 175" stroke-dasharray="3 5"/>
    <rect x="130" y="40" width="80" height="30" rx="4"/>
    <rect x="330" y="40" width="80" height="30" rx="4"/>
    <rect x="230" y="100" width="80" height="30" rx="4"/>
    <rect x="430" y="100" width="80" height="30" rx="4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13">
    <text x="10" y="60">thread A</text>
    <text x="10" y="120">thread B</text>
    <text x="10" y="180">counter</text>
    <g text-anchor="middle">
      <text x="170" y="60">read 0</text><text x="370" y="60">write 1</text>
      <text x="270" y="120">read 0</text><text x="470" y="120">write 1</text>
      <g font-family="ui-monospace, monospace">
        <text x="170" y="180">0</text><text x="270" y="180">0</text><text x="370" y="180">1</text><text x="470" y="180">1</text>
      </g>
      <text x="325" y="20">time goes right</text>
    </g>
  </g>
</svg>
<figcaption>Both threads read 0 before either writes. Each computes 1 and writes 1. One increment is lost.</figcaption>
</figure>

We can check every possible interleaving by brute force. Model each thread as two atomic steps, a read and a write, and enumerate all orders that keep each thread's own steps in sequence:

```python
from itertools import permutations


def run_schedule(schedule):
    """schedule is a sequence of thread names; each thread does read, then write."""
    counter = 0
    local = {}                       # each thread's private register
    progress = {"A": 0, "B": 0}
    for t in schedule:
        if progress[t] == 0:
            local[t] = counter       # read
        else:
            counter = local[t] + 1   # write
        progress[t] += 1
    return counter


schedules = set(permutations("AABB"))            # 6 distinct interleavings
outcomes = {"".join(s): run_schedule(s) for s in sorted(schedules)}

assert outcomes["AABB"] == 2 and outcomes["BBAA"] == 2      # one after the other
assert outcomes["ABAB"] == 1 and outcomes["ABBA"] == 1      # overlapped
assert sorted(outcomes.values()) == [1, 1, 1, 1, 2, 2]      # 4 of 6 lose an update
```

Four of the six interleavings give the wrong answer. In a real program the wrong ones are usually much rarer, because the window between the read and the write is tiny. That makes the bug worse, not better: it passes every test and then appears once a week in production.

### A real race, made deterministic

Here is the same bug with real threads. To make it happen every time instead of once in a million runs, a `Barrier` forces both threads to finish reading before either is allowed to write.

```python
import threading


def racy_increment(state, both_have_read):
    value = state["counter"]            # read
    both_have_read.wait()               # widen the window: wait for the other thread
    state["counter"] = value + 1        # write a value based on a stale read


def run_two_racy_threads():
    state = {"counter": 0}
    barrier = threading.Barrier(2)
    threads = [threading.Thread(target=racy_increment, args=(state, barrier)) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return state["counter"]


assert run_two_racy_threads() == 1      # two increments ran, the counter went up by one
```

The barrier does not create the bug. It only forces the unlucky schedule that the operating system is always free to choose. Code is correct only if it is correct under every schedule.

## Vocabulary: race conditions, data races, critical sections

- A **race condition** is any bug where the result depends on the timing or interleaving of concurrent operations.
- A **data race** is a specific, low-level situation: two threads access the same memory location at the same time, at least one access is a write, and nothing synchronizes them. Data races are one cause of race conditions.
- A **critical section** is a stretch of code that touches shared state and must not be interleaved with other code touching the same state.
- An operation is **atomic** if it appears to happen all at once: no other thread can observe it half done.

The lost update is a **read-modify-write** race. The other classic shape is **check-then-act**: you test a condition and then act on it, but the condition changes in between.

```python
def withdraw_unsafe(account, amount):
    if account["balance"] >= amount:        # check
        # another thread can withdraw here
        account["balance"] -= amount        # act on a check that may be stale
        return True
    return False
```

Two threads each withdrawing 80 from a balance of 100 can both pass the check, and the balance ends at -60. The same shape appears outside threads: two web requests that both see "username is free" and both insert it, or a script that checks that a file does not exist and then creates it. The name for the file-system and security version is TOCTOU, time of check to time of use.

Notice that a program can have a race condition with no data race. If every individual read and write of `balance` were atomic, the check-then-act bug would still be there, because the invariant "balance never goes negative" spans two operations. Race freedom is about protecting **invariants**, not single variables.

## Four ways to make shared state safe

1. **Do not share.** Give each thread its own data (thread confinement) and combine results at the end. Local variables are confined automatically because each thread has its own stack.
2. **Share only immutable data.** If nobody writes, any number of threads can read. This is why immutable values and pure functions matter so much in concurrent code.
3. **Pass messages instead of sharing.** Threads or processes communicate through queues. Only one owner touches a piece of data at a time. See the producer-consumer pattern in [Concurrency in Python](./python-concurrency).
4. **Synchronize.** Use a lock or another primitive so that only one thread at a time runs the critical section. That is the subject of [Locks, races and deadlocks](./locks-races-deadlocks).

Prefer them in that order. Each step down the list adds more ways to go wrong.

## Memory models: what the machine actually promises

The interleaving picture above assumed that threads take turns executing whole instructions against one shared memory, and that every thread immediately sees every write. That assumption has a name, **sequential consistency**: the result of any execution is the same as if all operations of all threads ran in some single order, with each thread's operations in program order.

Real hardware and compilers do not give you sequential consistency by default, because breaking it makes single-threaded code much faster:

- **Store buffers.** A core does not write to memory directly. It queues the write in a private buffer and moves on. Until the buffer drains, other cores still see the old value.
- **Caches and registers.** A compiler may keep a variable in a register through a whole loop. A loop like `while (!done) {}` can be compiled into a check done once, followed by an infinite loop, if the compiler sees nothing in the loop that changes `done`.
- **Reordering.** Compilers and CPUs reorder independent operations as long as a single thread cannot tell the difference.

Each of these is invisible to one thread and visible to two. A classic test, the store-buffer test, shows it. Two shared variables `x` and `y` start at 0:

```text
thread 1:  x = 1;  r1 = y          thread 2:  y = 1;  r2 = x
```

Under sequential consistency at least one thread must see the other's write, so `r1 == 0 and r2 == 0` is impossible. We can confirm that by enumerating every interleaving:

```python
def store_buffer_outcomes():
    ops = {
        "T1": [("write", "x"), ("read", "y")],
        "T2": [("write", "y"), ("read", "x")],
    }
    results = set()
    for schedule in set(permutations(["T1", "T1", "T2", "T2"])):
        memory = {"x": 0, "y": 0}
        seen = {}
        pos = {"T1": 0, "T2": 0}
        for t in schedule:
            kind, var = ops[t][pos[t]]
            if kind == "write":
                memory[var] = 1
            else:
                seen[t] = memory[var]
            pos[t] += 1
        results.add((seen["T1"], seen["T2"]))
    return results


assert store_buffer_outcomes() == {(0, 1), (1, 0), (1, 1)}     # (0, 0) never happens
```

On a real multi-core x86 or ARM processor, without synchronization, `(0, 0)` does happen: both writes are sitting in store buffers when both reads run.

A **memory model** is the contract that settles this. It is the part of a language or hardware specification that says which values a read is allowed to see when several threads are involved. The modern ones (Java since version 5, C and C++ since 2011, Go, Rust) share the same shape:

- They define a **happens-before** relation. Within one thread, earlier statements happen before later ones. Across threads, only synchronization creates happens-before edges: releasing a lock happens before the next acquisition of that lock, starting a thread happens before its first action, a write to an atomic or `volatile` variable happens before later reads of it.
- If a write happens before a read, the read is guaranteed to see it (or a later write). If two conflicting accesses are **not** ordered by happens-before, that is a data race.
- **Programs with no data races behave as if they were sequentially consistent.** This is the deal: use synchronization correctly and you may reason with the simple interleaving picture.
- What a data race means differs. In C and C++ it is undefined behavior: the program may do anything. In Java the result is a limited but still surprising set of values. In Go it is also an error that the race detector is built to find.

The practical lessons are short. Locks do two jobs: they give **mutual exclusion** and they give **visibility**, so even code that only reads shared mutable state needs synchronization. And "it worked when I tested it" tells you nothing, because a different compiler, optimization level or CPU can legally produce a different outcome.

Python is a partial exception that [Concurrency in Python](./python-concurrency) covers in detail: the standard interpreter's global lock means threads interleave between bytecode instructions and never observe torn or stale values of a single variable. Compound operations such as `counter += 1` are still not atomic, so the race conditions in this chapter all still apply.

## Common traps

- **"It is only one line, so it is atomic."** One line of source is many machine steps. `x += 1`, `d[k] = d.get(k, 0) + 1` and `if k not in d: d[k] = v` are all read-modify-write or check-then-act.
- **Testing for races by running the code many times.** Passing a million runs on your laptop does not show the absence of a schedule that fails on another machine.
- **Protecting writes but not reads.** A reader can see a half-updated structure, or, in languages with weaker memory models, a stale value forever.
- **Confusing concurrency with speed.** Threads on one core, or threads fighting over a lock, can be slower than a single thread.
- **Sharing by accident.** A global, a class attribute, a default argument, a cached object or a module-level list is shared by every thread, whether you intended it or not.
- **Assuming processes are immune.** Processes do not share memory, but they share files, databases and network services. Check-then-act races between processes are common.

## Explain it simply

A process is a program that is running, with its own private memory that no other program can touch. A thread is a worker inside that program. A program can have several workers, and they all share the same memory, like roommates sharing one whiteboard. Sharing makes working together easy, but if two roommates read the number on the board, each add one in their head, and each write the answer back, the board goes up by one instead of two. That is a race condition: the result depends on who happened to go when. The fixes are to give everyone their own notebook, to make the board read-only, to pass notes instead, or to agree that only one person may be at the board at a time.

## Practice questions

1. What do threads of the same process share, and what does each have privately?
2. Explain the difference between concurrency and parallelism with an example of a program that is concurrent but not parallel.
3. Why is `counter += 1` not safe to run from two threads without synchronization? Show an interleaving that loses an update.
4. What is the difference between a data race and a race condition? Give an example of a race condition that has no data race.
5. Two threads run the store-buffer test from this chapter. Under sequential consistency, which outcomes for `(r1, r2)` are possible? Why can real hardware produce another one?
6. What does a memory model's "happens-before" relation give you, and what creates a happens-before edge between two threads?
7. A crawler uses 200 threads and a profiler shows the CPU mostly busy in the kernel. What might be happening?
8. List four strategies for making shared state safe, from most to least preferred, and say why that order.

::: details Answers
1. Shared: the address space (code, globals, heap) and process resources such as open files and sockets. Private: the stack, the registers including the program counter, and thread-specific kernel state.
2. Concurrency is having several tasks in progress with interleaved steps. Parallelism is executing at the same instant on several cores. A single-core machine running a web server that switches between ten requests is concurrent and not parallel. So is a Python `asyncio` program.
3. It is a read, an add and a write. Thread A reads 0, thread B reads 0, A writes 1, B writes 1. Two increments ran and the counter is 1.
4. A data race is unsynchronized concurrent access to one memory location with at least one write. A race condition is any timing-dependent bug. A check-then-act on a bank balance where each read and write is individually atomic has no data race, yet two withdrawals can both pass the check and overdraw the account.
5. `(0, 1)`, `(1, 0)` and `(1, 1)`. `(0, 0)` would need each read to run before the other thread's write, which contradicts each thread writing before it reads. Real hardware buffers writes in per-core store buffers, so both reads can run while both writes are still invisible to the other core.
6. If a write happens before a read, the read must see that write or a later one. Edges across threads come only from synchronization: unlocking then locking the same lock, starting or joining a thread, writes and reads of atomic or volatile variables, sending and receiving on a channel.
7. Excessive context switching, or contention on a lock. The threads spend their time being switched in and out and refilling caches instead of doing work. Fewer threads, a thread pool, or an event loop would help.
8. Do not share (confinement), share only immutable data, pass messages through queues, synchronize with locks. Each later option leaves more ways to make a mistake: confinement and immutability make races impossible by construction, while locks rely on every access site getting it right.
:::

## Further reading

- Remzi and Andrea Arpaci-Dusseau, [Operating Systems: Three Easy Pieces](https://pages.cs.wisc.edu/~remzi/OSTEP/), free online. Chapters "The Abstraction: The Process", "Concurrency: An Introduction" and "Interlude: Thread API".
- [Python documentation: `threading`](https://docs.python.org/3/library/threading.html).
- [The Java Language Specification, chapter 17: Threads and Locks](https://docs.oracle.com/javase/specs/jls/se21/html/jls-17.html), the reference definition of a happens-before memory model.
- [The Go Memory Model](https://go.dev/ref/mem), a short and readable statement of the same ideas.
- Russ Cox, [Hardware Memory Models](https://research.swtch.com/hwmm) and [Programming Language Memory Models](https://research.swtch.com/plmm), free essays that walk through store buffers and the litmus tests.
