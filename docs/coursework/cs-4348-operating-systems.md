---
title: "CS 4348 Operating Systems Concepts (UT Dallas): exam review"
description: "UT Dallas CS 4348 Operating Systems exam review: scheduling metrics, semaphores, banker's algorithm, paging math, page replacement and disk scheduling."
---

# CS 4348 Operating Systems Concepts (UT Dallas): exam review

CS 4348 Operating Systems Concepts is the undergraduate operating systems course at UT Dallas. This page is a finals-week review: the definitions you must state, the calculations you must carry out by hand (Gantt charts, safety checks, address translation, page fault counts, head movement), and a practice exam with worked answers.

## Where this fits

The catalog lists process management, main memory, virtual memory, I/O and device drivers, file systems and secondary storage, with an introduction to critical sections and deadlocks. Public syllabi follow Silberschatz, Galvin and Gagne's *Operating System Concepts* in roughly this order: processes, threads, synchronization, CPU scheduling, deadlocks, main memory, virtual memory, mass storage, file systems and I/O. The prerequisites are computer architecture (CS 2340), systems programming (CS 3377) and data structures (CS 3345).

The ideas are taught in the [Operating systems](../systems-and-theory/operating-systems) chapter, which you should read first. This page adds the exam drills on top.

| Course topic | Taught in depth | Exam drill on this page |
|---|---|---|
| Processes, `fork`, threads | [Operating systems](../systems-and-theory/operating-systems), [Threads, processes and shared state](../concurrency-networking/threads-and-processes), [Systems programming in Unix](../systems-and-theory/systems-programming) | Counting processes after `fork`, state diagram |
| CPU scheduling | [Operating systems](../systems-and-theory/operating-systems) | Gantt charts with arrival times, all metrics, burst prediction |
| Synchronization | [Locks, races and deadlocks](../concurrency-networking/locks-races-deadlocks) | Critical-section requirements, Peterson, semaphore patterns |
| Deadlock | [Operating systems](../systems-and-theory/operating-systems), [Locks, races and deadlocks](../concurrency-networking/locks-races-deadlocks) | Banker's safety and request algorithms, resource graphs |
| Main memory | [Operating systems](../systems-and-theory/operating-systems), [Computer architecture](../systems-and-theory/computer-architecture-and-digital-logic) | Fit strategies, address splitting, page table sizes, TLB math |
| Virtual memory | [Operating systems](../systems-and-theory/operating-systems) | Fault-rate math, FIFO, LRU and OPT traces |
| Mass storage | This page | Disk scheduling head movement, RAID |
| File systems | [Operating systems](../systems-and-theory/operating-systems) | Allocation methods, maximum file size with an inode |

## Processes and threads

A **process** is a program in execution: its address space (code, data, heap, stack), its open files, and its CPU state, all recorded in a **process control block** (PCB). A **thread** is one flow of control inside a process; threads share the address space and files but each has its own registers and stack. A **context switch** saves one PCB's CPU state and loads another's; it is pure overhead.

<figure>
<svg viewBox="0 0 360 190" width="360" role="img" aria-label="Process state diagram. new goes to ready on admit. ready goes to running on dispatch. running goes back to ready on interrupt. running goes to waiting on I/O or event wait. waiting goes to ready on I/O completion. running goes to terminated on exit.">
  <defs><marker id="os48-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="20" width="70" height="30" rx="14"/>
    <rect x="70" y="90" width="80" height="30" rx="14"/>
    <rect x="210" y="90" width="80" height="30" rx="14"/>
    <rect x="280" y="20" width="74" height="30" rx="14"/>
    <rect x="140" y="150" width="80" height="30" rx="14"/>
    <path d="M50 50 L95 88" marker-end="url(#os48-arr)"/>
    <path d="M150 98 L208 98" marker-end="url(#os48-arr)"/>
    <path d="M210 113 L152 113" marker-end="url(#os48-arr)"/>
    <path d="M270 90 L305 52" marker-end="url(#os48-arr)"/>
    <path d="M240 120 L205 150" marker-end="url(#os48-arr)"/>
    <path d="M155 150 L118 122" marker-end="url(#os48-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="45" y="40">new</text><text x="110" y="110">ready</text><text x="250" y="110">running</text>
    <text x="317" y="40">terminated</text><text x="180" y="170">waiting</text>
    <text x="180" y="90">dispatch</text><text x="180" y="130">interrupt</text>
    <text x="50" y="76">admit</text><text x="310" y="76">exit</text>
    <text x="262" y="148">I/O wait</text><text x="100" y="148">I/O done</text>
  </g>
</svg>
<figcaption>The five process states. Only one process per core is running; a process that blocks on I/O goes to waiting, never straight back to running.</figcaption>
</figure>

**Counting `fork`.** `fork()` returns 0 in the child and the child's PID in the parent, and both continue from the same point. Each call that every process executes doubles the count, so a loop of $n$ unconditional forks yields $2^n$ processes ($2^n - 1$ of them new). Conditional forks need a tree:

```c
fork();               /* 2 processes */
if (fork() == 0)      /* 4 processes now, but only the 2 children ... */
    fork();           /* ... fork again: 6 processes total */
printf("x\n");        /* printed 6 times */
```

```python
def count_after_loop(n):
    """Processes alive after `for (i = 0; i < n; i++) fork();`: each round doubles."""
    procs = 1
    for _ in range(n):
        procs *= 2
    return procs


def count_conditional():
    procs = 2                       # after the first fork()
    procs *= 2                      # every process runs the second fork()
    children = procs // 2           # half of them got 0 back
    return procs + children         # each child forks once more


def test_fork_counts():
    assert count_after_loop(3) == 8
    assert count_conditional() == 6
```

A **zombie** has exited but its parent has not called `wait()` yet; an **orphan**'s parent exited first, and it is adopted by `init`. Multithreading models: many-to-one (user threads, one blocking call blocks all), one-to-one (Linux and Windows), many-to-many.

## CPU scheduling

For each process, with arrival time $a$, CPU burst $b$, completion time $c$ and first time on the CPU $s$:

$$
\text{turnaround} = c - a, \qquad \text{waiting} = \text{turnaround} - b, \qquad \text{response} = s - a
$$

Waiting time is time spent in the ready queue only; this formula holds when each process has a single CPU burst, which is the exam setting. The policies are explained in the [Operating systems](../systems-and-theory/operating-systems) chapter; the exam adds arrival times, which is where marks go missing.

**Worked example.** Four processes:

| Process | Arrival | Burst |
|---|---|---|
| P1 | 0 | 7 |
| P2 | 2 | 4 |
| P3 | 4 | 1 |
| P4 | 5 | 4 |

- **FCFS:** P1 0 to 7, P2 7 to 11, P3 11 to 12, P4 12 to 16. Waits 0, 5, 7, 7: average 4.75.
- **SJF (non-preemptive):** P1 runs to 7 because nothing else has arrived at 0. At 7 the shortest waiting job is P3, then P2 and P4 tie at 4 and P2 wins by arrival. Waits 0, 6, 3, 7: average 4.
- **SRTF (preemptive SJF):** at each arrival, compare the newcomer's burst with the running process's *remaining* time.
- **RR, quantum 3:** when a quantum expires at the same moment a process arrives, the arriving process enters the queue first (the usual convention; state it if you use another).

<figure>
<svg viewBox="0 0 360 110" width="360" role="img" aria-label="Gantt chart for SRTF. P1 from 0 to 2, P2 from 2 to 4, P3 from 4 to 5, P2 from 5 to 7, P4 from 7 to 11, P1 from 11 to 16.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="20" y="30" width="40" height="34"/><rect x="60" y="30" width="40" height="34"/>
    <rect x="100" y="30" width="20" height="34"/><rect x="120" y="30" width="40" height="34"/>
    <rect x="160" y="30" width="80" height="34"/><rect x="240" y="30" width="100" height="34"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="40" y="52">P1</text><text x="80" y="52">P2</text><text x="110" y="52">P3</text>
    <text x="140" y="52">P2</text><text x="200" y="52">P4</text><text x="290" y="52">P1</text>
    <text x="20" y="82">0</text><text x="60" y="82">2</text><text x="100" y="82">4</text><text x="122" y="82">5</text>
    <text x="160" y="82">7</text><text x="240" y="82">11</text><text x="340" y="82">16</text>
    <text x="180" y="20">SRTF</text>
  </g>
</svg>
<figcaption>SRTF on the example. P2 preempts P1 at 2 (4 is less than P1's remaining 5), P3 preempts P2 at 4, and P1 finishes last.</figcaption>
</figure>

| Policy | Average waiting | Average turnaround | Average response |
|---|---|---|---|
| FCFS | 4.75 | 8.75 | 4.75 |
| SJF | 4 | 8 | 4 |
| SRTF | 3 | 7 | 0.5 |
| RR (q = 3) | 7 | 11 | 2.75 |

The simulator below steps one time unit at a time, which makes preemption and tie rules easy to check.

```python
from collections import deque


def schedule(procs, policy, quantum=None):
    """procs: list of (name, arrival, burst). Returns {name: (completion, first_run)}."""
    remaining = {n: b for n, _, b in procs}
    arrival = {n: a for n, a, _ in procs}
    rank = {n: i for i, (n, _, _) in enumerate(procs)}
    ready, done, first = deque(), {}, {}
    running, used, t = None, 0, 0
    while len(done) < len(procs):
        for n, a, _ in procs:                              # arrivals join before a preempted job
            if a == t:
                ready.append(n)
        if running is not None and policy == "rr" and used == quantum:
            ready.append(running)
            running = None
        if running is not None and policy == "srtf":
            ready.append(running)                          # re-decide every tick
            running = None
        if running is None and ready:
            if policy in ("sjf", "srtf"):
                running = min(ready, key=lambda n: (remaining[n], arrival[n], rank[n]))
                ready.remove(running)
            else:                                          # fcfs and rr take the queue head
                running = ready.popleft()
            used = 0
        if running is not None:
            first.setdefault(running, t)
            remaining[running] -= 1
            used += 1
            if remaining[running] == 0:
                done[running] = t + 1
                running = None
        t += 1
    return {n: (done[n], first[n]) for n in done}


def averages(procs, result):
    k = len(procs)
    wait = sum(result[n][0] - a - b for n, a, b in procs) / k
    tat = sum(result[n][0] - a for n, a, _ in procs) / k
    resp = sum(result[n][1] - a for n, a, _ in procs) / k
    return wait, tat, resp


def test_scheduling_with_arrivals():
    procs = [("P1", 0, 7), ("P2", 2, 4), ("P3", 4, 1), ("P4", 5, 4)]
    assert averages(procs, schedule(procs, "fcfs")) == (4.75, 8.75, 4.75)
    assert averages(procs, schedule(procs, "sjf")) == (4.0, 8.0, 4.0)
    assert averages(procs, schedule(procs, "srtf")) == (3.0, 7.0, 0.5)
    assert averages(procs, schedule(procs, "rr", quantum=3)) == (7.0, 11.0, 2.75)
    assert schedule(procs, "srtf")["P1"] == (16, 0)
```

The simulation runs in $O(T \cdot n)$ for total time $T$ and $n$ processes, which is fine for exam-sized inputs.

**Predicting the next burst.** SJF needs burst lengths the OS cannot know, so it estimates them with an **exponential average** of measured bursts $t_n$:

$$
\tau_{n+1} = \alpha \, t_n + (1 - \alpha) \, \tau_n
$$

With $\alpha = 0.5$, $\tau_0 = 10$ and measured bursts 6, 4, 6: $\tau_1 = 8$, $\tau_2 = 6$, $\tau_3 = 6$. $\alpha = 0$ ignores the measurements and never changes the estimate; $\alpha = 1$ trusts only the last burst.

**Other scheduling vocabulary.** Priority scheduling (lower number usually means higher priority, but read the question) starves low-priority work unless **aging** raises waiting processes' priority. Multilevel feedback queues demote CPU-bound processes. On multiprocessors, **processor affinity** keeps a process on the core whose cache it has warmed, and **load balancing** pushes or pulls work between run queues. Real-time systems use rate-monotonic (static priority by period) or earliest-deadline-first scheduling.

## Synchronization

A solution to the **critical-section problem** must provide three things:

1. **Mutual exclusion**: at most one process is in its critical section.
2. **Progress**: if nobody is inside, the choice of who enters next cannot be postponed forever, and only processes trying to enter take part in it.
3. **Bounded waiting**: after a process asks to enter, there is a limit on how many times others can enter first.

**Peterson's solution** for two processes uses a shared `turn` and two `flag`s. It satisfies all three requirements on paper, though modern CPUs reorder memory operations, so it needs memory barriers to work on real hardware.

```c
/* process i; the other process is j = 1 - i */
flag[i] = true;
turn = j;                             /* politely let the other go first */
while (flag[j] && turn == j) ;        /* busy wait */
/* critical section */
flag[i] = false;
```

Hardware provides atomic **test-and-set** and **compare-and-swap**, from which spinlocks are built. A **semaphore** is an integer with two atomic operations: `wait` (P) decrements and blocks if the result is negative, `signal` (V) increments and wakes a waiter. The three classic problems and their semaphore solutions:

```c
/* Bounded buffer: n slots. empty = n, full = 0, mutex = 1 */
producer: wait(empty); wait(mutex); add item;    signal(mutex); signal(full);
consumer: wait(full);  wait(mutex); remove item; signal(mutex); signal(empty);

/* Readers-writers (readers first): rw = 1, mutex = 1, readcount = 0 */
reader: wait(mutex); if (++readcount == 1) wait(rw); signal(mutex);
        read;
        wait(mutex); if (--readcount == 0) signal(rw); signal(mutex);
writer: wait(rw); write; signal(rw);

/* Dining philosophers: chopstick[5] all 1. Picking up left then right can deadlock;
   fixes: allow at most 4 at the table, pick up both or neither, or odd/even ordering. */
```

The order of the two `wait` calls in the producer matters: swapping to `wait(mutex); wait(empty)` deadlocks when the buffer is full, because the producer sleeps holding the mutex the consumer needs. A **monitor** packages shared data with procedures that run under one implicit lock, plus **condition variables** whose `wait` releases that lock; see [Locks, races and deadlocks](../concurrency-networking/locks-races-deadlocks) for why `wait` belongs in a `while` loop.

## Deadlock

The four necessary conditions, prevention by lock ordering and detection by cycle-finding are in [Locks, races and deadlocks](../concurrency-networking/locks-races-deadlocks). Exams add two tools.

**Resource-allocation graphs.** A request edge runs from a process to a resource type, an assignment edge from a resource instance to a process. With **one instance per resource type**, a cycle means deadlock. With several instances, a cycle means deadlock is *possible*, and you must run the detection algorithm to know.

**The banker's algorithm.** Each process declares a maximum claim. Keep, for $n$ processes and $m$ resource types, the vectors and matrices `Available`, `Max`, `Allocation` and `Need = Max - Allocation`.

- **Safety algorithm.** Set `Work = Available`. Repeatedly find an unfinished process with `Need` at most `Work` in every component, and add its `Allocation` to `Work`. The state is safe if every process finishes; the order found is a **safe sequence**. Cost $O(m n^2)$.
- **Resource-request algorithm.** For a request from process $i$: error if it exceeds $\text{Need}_i$; wait if it exceeds `Available`; otherwise pretend to grant it (subtract from `Available` and $\text{Need}_i$, add to $\text{Allocation}_i$), run the safety algorithm, and grant only if the result is safe.
- **Detection** (no maximum claims) is the same loop with the current `Request` matrix in place of `Need`; processes left unfinished are deadlocked.

**Worked example.** Three resource types A, B, C, 8, 5 and 5 instances in total.

| Process | Allocation | Max | Need |
|---|---|---|---|
| P0 | 1 0 1 | 3 2 2 | 2 2 1 |
| P1 | 2 1 0 | 3 2 2 | 1 1 2 |
| P2 | 1 1 1 | 2 2 4 | 1 1 3 |
| P3 | 0 2 1 | 1 4 2 | 1 2 1 |
| P4 | 2 0 0 | 4 1 2 | 2 1 2 |

Allocations sum to (6, 4, 3), so `Available` = (2, 1, 2). Scanning in index order: P0's need (2, 2, 1) is too big for B; P1 fits, Work becomes (4, 2, 2); P2 needs 3 of C, no; P3 fits, (4, 4, 3); P4 fits, (6, 4, 3); second pass P0 fits, (7, 4, 4); P2 fits, (8, 5, 5). Safe, with sequence P1, P3, P4, P0, P2. Other safe sequences exist and are equally correct.

Now P4 requests (1, 0, 1). It is within Need (2, 1, 2) and Available (2, 1, 2). Pretend: Available (1, 1, 1), P4's Need (1, 1, 1). P4 can finish right away and return (3, 0, 1), and the rest follows, so the request is granted. If instead P0 requests (1, 1, 0), pretending leaves Available (1, 0, 2); every process needs at least one B, so nobody can finish: unsafe, and P0 must wait even though the resources are free.

```python
def safe_sequence(available, allocation, need):
    """Banker's safety algorithm. Returns a safe sequence of indices, or None."""
    work, finished, order = list(available), [False] * len(allocation), []
    progress = True
    while progress:
        progress = False
        for i, done in enumerate(finished):
            if not done and all(n <= w for n, w in zip(need[i], work)):
                work = [w + a for w, a in zip(work, allocation[i])]
                finished[i], progress = True, True
                order.append(i)
    return order if all(finished) else None


def request(i, req, available, allocation, need):
    """Resource-request algorithm: 'granted', 'wait' or 'unsafe'."""
    if any(r > n for r, n in zip(req, need[i])):
        raise ValueError("request exceeds declared maximum")
    if any(r > a for r, a in zip(req, available)):
        return "wait"
    avail = [a - r for a, r in zip(available, req)]
    alloc = [row[:] for row in allocation]
    nd = [row[:] for row in need]
    alloc[i] = [a + r for a, r in zip(alloc[i], req)]
    nd[i] = [n - r for n, r in zip(nd[i], req)]
    return "granted" if safe_sequence(avail, alloc, nd) is not None else "unsafe"


ALLOC = [[1, 0, 1], [2, 1, 0], [1, 1, 1], [0, 2, 1], [2, 0, 0]]
MAX = [[3, 2, 2], [3, 2, 2], [2, 2, 4], [1, 4, 2], [4, 1, 2]]
NEED = [[m - a for m, a in zip(mr, ar)] for mr, ar in zip(MAX, ALLOC)]


def test_bankers_example():
    total = [8, 5, 5]
    avail = [t - sum(col) for t, col in zip(total, zip(*ALLOC))]
    assert avail == [2, 1, 2]
    assert safe_sequence(avail, ALLOC, NEED) == [1, 3, 4, 0, 2]
    assert request(4, [1, 0, 1], avail, ALLOC, NEED) == "granted"
    assert request(0, [1, 1, 0], avail, ALLOC, NEED) == "unsafe"
    assert request(3, [0, 2, 0], avail, ALLOC, NEED) == "wait"     # only 1 B is free


def test_bankers_practice_state():
    alloc = [[0, 1, 0], [2, 0, 0], [3, 0, 2], [2, 1, 1]]
    mx = [[1, 3, 1], [3, 2, 2], [3, 0, 2], [2, 2, 2]]
    need = [[m - a for m, a in zip(mr, ar)] for mr, ar in zip(mx, alloc)]
    assert safe_sequence([1, 2, 0], alloc, need) == [2, 3, 0, 1]
    assert request(1, [1, 0, 0], [1, 2, 0], alloc, need) == "granted"
    assert request(0, [0, 2, 0], [1, 2, 0], alloc, need) == "granted"
```

An unsafe state is not a deadlock; it is a state from which the OS can no longer guarantee to avoid one.

## Main memory

**Contiguous allocation.** Each process occupies one block. Given free holes, **first fit** takes the first hole big enough, **best fit** the smallest big-enough hole, **worst fit** the largest. With holes of 120, 480, 220, 330 and 580 KB and requests 240, 410, 130, 440 KB in that order:

| Request | First fit | Best fit | Worst fit |
|---|---|---|---|
| 240 | 480 (240 left) | 330 (90 left) | 580 (340 left) |
| 410 | 580 (170 left) | 480 (70 left) | 480 (70 left) |
| 130 | 240 (110 left) | 220 (90 left) | 340 (210 left) |
| 440 | fails | 580 (140 left) | fails |

Leftover pieces too small to use are **external fragmentation**; space wasted inside an allocated unit is **internal fragmentation**. Compaction fixes external fragmentation at the cost of moving processes.

```python
def place(holes, requests, rule):
    holes, placed = list(holes), []
    for size in requests:
        fits = [i for i, h in enumerate(holes) if h >= size]
        if not fits:
            placed.append(None)
            continue
        if rule == "first":
            i = fits[0]
        elif rule == "best":
            i = min(fits, key=lambda k: holes[k])
        else:
            i = max(fits, key=lambda k: holes[k])
        placed.append(holes[i])
        holes[i] -= size
    return placed


def test_fit_strategies():
    holes, reqs = [120, 480, 220, 330, 580], [240, 410, 130, 440]
    assert place(holes, reqs, "first") == [480, 580, 240, None]
    assert place(holes, reqs, "best") == [330, 480, 220, 580]
    assert place(holes, reqs, "worst") == [580, 480, 340, None]
```

**Paging arithmetic.** With page size $2^d$ bytes, a logical address splits into page number $p$ (high bits) and offset $d$ (low $d$ bits). In decimal, $p = \lfloor \text{address} / \text{page size} \rfloor$ and offset $= \text{address} \bmod \text{page size}$; the physical address is $\text{frame} \times \text{page size} + \text{offset}$.

<figure>
<svg viewBox="0 0 360 120" width="360" role="img" aria-label="A 32-bit logical address split into a 20-bit page number and a 12-bit offset. The page number indexes the page table, which gives a frame number. The frame number and the unchanged offset form the physical address.">
  <defs><marker id="os48-arr2" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="20" width="110" height="30"/><rect x="120" y="20" width="60" height="30"/>
    <rect x="10" y="80" width="110" height="30"/><rect x="120" y="80" width="60" height="30"/>
    <rect x="240" y="15" width="110" height="95"/>
    <path d="M65 50 C 65 65, 230 40, 238 55" marker-end="url(#os48-arr2)"/>
    <path d="M240 75 C 200 80, 130 75, 90 80" marker-end="url(#os48-arr2)"/>
    <path d="M150 50 L150 78" marker-end="url(#os48-arr2)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="65" y="40">page p (20)</text><text x="150" y="40">offset (12)</text>
    <text x="65" y="100">frame f</text><text x="150" y="100">offset</text>
    <text x="295" y="35">page table</text><text x="295" y="65">entry p:</text><text x="295" y="82">frame f</text>
  </g>
</svg>
<figcaption>Address translation with 4 KiB pages. Only the page number is translated; the offset is copied.</figcaption>
</figure>

- **Flat table size**: a 32-bit address with 4 KiB pages has $2^{20}$ pages; at 4 bytes per entry the table is 4 MiB per process.
- **Two-level paging** splits the 20-bit page number into 10 + 10. Each inner table holds 1024 entries in exactly one 4 KiB page. A process using only its first 8 MiB (2048 pages) needs 1 outer page plus 2 inner pages: 12 KiB instead of 4 MiB.
- **Effective access time with a TLB.** With TLB hit ratio $h$, TLB lookup $\epsilon$ and memory access $m$, for a one-level table: $\text{EAT} = h(\epsilon + m) + (1 - h)(\epsilon + 2m)$. With $h = 0.9$, $\epsilon = 10$ ns, $m = 80$ ns: $0.9 \cdot 90 + 0.1 \cdot 170 = 98$ ns.

```python
def split(address, page_size):
    return address // page_size, address % page_size


def eat_tlb(hit, tlb_ns, mem_ns, levels=1):
    return hit * (tlb_ns + mem_ns) + (1 - hit) * (tlb_ns + (levels + 1) * mem_ns)


def test_paging_math():
    assert split(0x3A7C, 4096) == (3, 0xA7C)
    page, off = split(9000, 2048)
    assert (page, off) == (4, 808) and 7 * 2048 + off == 15144     # page 4 lives in frame 7
    assert abs(eat_tlb(0.9, 10, 80) - 98) < 1e-9
```

**Segmentation** divides the address space into variable-size logical units (code, stack, heap). A logical address is (segment, offset); the offset is checked against the segment's **limit** and added to its **base**. Offsets at or beyond the limit trap.

## Virtual memory

Demand paging, the page-fault steps, the clock algorithm and Belady's anomaly are in the [Operating systems](../systems-and-theory/operating-systems) chapter.

**Effective access time with page faults.** With fault rate $p$, memory access $m$ and fault service time $s$: $\text{EAT} = (1 - p)\,m + p\,s$. With $m = 100$ ns and $s = 5$ ms, $\text{EAT} = 100 + p \cdot 4{,}999{,}900$ ns. To stay within 10 percent of $m$ (110 ns) requires $p < 10 / 4{,}999{,}900 \approx 2 \times 10^{-6}$: fewer than one fault per 500,000 accesses. That is why a little thrashing destroys performance.

**Replacement traces.** Reference string 2 5 2 1 4 2 5 3 2 4 1 2 with three frames. The LRU trace (frames listed least recent first, F marks a fault):

| Ref | 2 | 5 | 2 | 1 | 4 | 2 | 5 | 3 | 2 | 4 | 1 | 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Frames | 2 | 2 5 | 5 2 | 5 2 1 | 2 1 4 | 1 4 2 | 4 2 5 | 2 5 3 | 5 3 2 | 3 2 4 | 2 4 1 | 4 1 2 |
| Fault | F | F | | F | F | | F | F | | F | F | |

LRU: 8 faults. FIFO: 10. OPT: 6. The code below reproduces all three and the anomaly that LRU is not always better than FIFO on a given string.

```python
def page_faults(refs, n_frames, policy):
    frames, faults = [], 0
    for i, page in enumerate(refs):
        if page in frames:
            if policy == "lru":                            # move to most-recent end
                frames.remove(page)
                frames.append(page)
            continue
        faults += 1
        if len(frames) == n_frames:
            if policy in ("fifo", "lru"):
                frames.pop(0)                              # oldest load or least recent use
            else:                                          # opt: next use furthest away
                future = refs[i + 1:]
                victim = max(frames, key=lambda q: future.index(q) if q in future else len(refs))
                frames.remove(victim)
        frames.append(page)
    return faults


def test_replacement_traces():
    refs = [2, 5, 2, 1, 4, 2, 5, 3, 2, 4, 1, 2]
    assert [page_faults(refs, 3, p) for p in ("fifo", "lru", "opt")] == [10, 8, 6]
    other = [4, 1, 2, 4, 3, 1, 5, 2, 4, 1, 3, 5]
    assert [page_faults(other, 3, p) for p in ("fifo", "lru", "opt")] == [9, 11, 7]
    belady = [1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5]
    assert page_faults(belady, 3, "fifo") == 9 and page_faults(belady, 4, "fifo") == 10
```

Each simulation is $O(n k)$ for $n$ references and $k$ frames (OPT is $O(n^2)$ as written).

**Allocation and thrashing.** Global replacement takes frames from any process; local replacement only from the faulting one. The **working set** $W(t, \Delta)$ is the set of pages referenced in the last $\Delta$ references. If the sum of working-set sizes exceeds the frames available, the system thrashes: suspend a process. **Page-fault frequency** control gives a process more frames when its fault rate is high and takes some away when it is low.

**Copy-on-write** lets `fork` share the parent's pages read-only and copy a page only when one side writes it, which is why `fork` followed by `exec` is cheap.

## Mass storage and I/O

A hard disk access costs **seek time** (moving the arm), **rotational latency** (on average half a revolution: 4.17 ms at 7200 RPM) and transfer time. Disk scheduling orders pending requests to cut seek distance. Example: cylinders 0 to 199, head at 70 moving toward higher numbers, queue 120, 30, 185, 64, 10, 142, 99.

| Algorithm | Service order | Head movement |
|---|---|---|
| FCFS | 120, 30, 185, 64, 10, 142, 99 | 645 |
| SSTF | 64, 30, 10, 99, 120, 142, 185 | 235 |
| SCAN | 99, 120, 142, 185, (199), 64, 30, 10 | 318 |
| LOOK | 99, 120, 142, 185, 64, 30, 10 | 290 |
| C-SCAN | 99, 120, 142, 185, (199, 0), 10, 30, 64 | 392 |
| C-LOOK | 99, 120, 142, 185, 10, 30, 64 | 344 |

Conventions vary on whether the return sweep of C-SCAN and C-LOOK is counted; this table counts it, as most exams do. State your convention. SSTF can starve requests far from the head; SCAN and C-SCAN bound the wait, and C-SCAN gives more uniform waits because every request sees the same sweep direction.

```python
def head_movement(head, queue, algo, max_cyl=199):
    up = sorted(r for r in queue if r >= head)
    down = sorted((r for r in queue if r < head), reverse=True)
    if algo == "fcfs":
        path = list(queue)
    elif algo == "sstf":
        path, pos, left = [], head, list(queue)
        while left:
            nxt = min(left, key=lambda r: (abs(r - pos), r))
            left.remove(nxt)
            path.append(nxt)
            pos = nxt
    elif algo == "scan":
        path = up + [max_cyl] + down
    elif algo == "look":
        path = up + down
    elif algo == "cscan":
        path = up + [max_cyl, 0] + sorted(down)
    else:                                                  # clook
        path = up + sorted(down)
    stops = [head] + path
    return sum(abs(a - b) for a, b in zip(stops, stops[1:]))


def test_disk_scheduling():
    q = [120, 30, 185, 64, 10, 142, 99]
    got = {a: head_movement(70, q, a) for a in ("fcfs", "sstf", "scan", "look", "cscan", "clook")}
    assert got == {"fcfs": 645, "sstf": 235, "scan": 318, "look": 290, "cscan": 392, "clook": 344}
```

Solid-state drives have no seek, so they usually run FCFS-like schedulers; their issue is wear and garbage collection instead.

**RAID** in one table:

| Level | Idea | Survives |
|---|---|---|
| 0 | Striping, no redundancy | Nothing |
| 1 | Mirroring | One disk per mirror pair |
| 5 | Striping with distributed parity | Any one disk |
| 6 | Two independent parity blocks | Any two disks |

**I/O.** Polling (busy-wait on a status bit), interrupts (the device signals completion) and **DMA** (the controller copies a whole block to memory and interrupts once) trade CPU time for complexity.

## File systems

**Allocation methods.** **Contiguous** (fast sequential and direct access, external fragmentation, hard to grow), **linked** (no fragmentation, direct access requires walking the chain; FAT keeps the chain in a table), **indexed** (an index block of pointers per file; Unix inodes combine direct and indirect pointers).

**Maximum file size with an inode.** With block size $B$ and pointer size $P$, an index block holds $k = B / P$ pointers. A file with $D$ direct pointers and single, double and triple indirect pointers can reach $(D + k + k^2 + k^3) B$ bytes. With 1 KiB blocks, 4-byte pointers, 10 direct pointers and one single and one double indirect: $k = 256$ and the maximum is $(10 + 256 + 65{,}536) \times 1024 = 67{,}381{,}248$ bytes, about 64.3 MiB.

```python
def max_file_size(block, ptr, direct, indirect_levels):
    k = block // ptr
    return (direct + sum(k**i for i in range(1, indirect_levels + 1))) * block


def test_inode_size():
    assert max_file_size(1024, 4, 10, 2) == 67_381_248
    assert max_file_size(4096, 4, 12, 3) == (12 + 1024 + 1024**2 + 1024**3) * 4096
```

**Free-space management**: a bitmap (one bit per block; easy to find contiguous runs), a free list, or grouping and counting. **Directories**: single-level, two-level, tree, acyclic graph (hard and soft links). **Consistency**: journaling writes metadata changes to a log first; see the [Operating systems](../systems-and-theory/operating-systems) chapter.

## Common exam mistakes

- **Waiting time that includes the burst**, or forgetting to subtract the arrival time. Waiting $=$ completion $-$ arrival $-$ burst.
- **Letting SJF preempt.** Plain SJF is non-preemptive; only SRTF compares against the running process's remaining time.
- **Ignoring arrivals.** A process that has not arrived cannot be scheduled, even if it is shortest. If the CPU is idle, the next process starts at its arrival time.
- **Inconsistent round-robin tie rule** when an arrival and a quantum expiry coincide. Pick one, state it, apply it everywhere.
- **Calling an unsafe state a deadlock**, or a cycle in a multi-instance resource graph a deadlock.
- **Granting a banker's request because the resources are free** without running the safety check.
- **Swapping the semaphore waits** in bounded buffer, which deadlocks on a full buffer.
- **Mixing powers of two and ten** in page math. KB in OS questions means $2^{10}$ unless stated.
- **Forgetting the page-table access** in EAT: a TLB miss costs two memory accesses with a one-level table, three with two levels.
- **Counting LRU hits as no change.** A hit moves the page to the most-recent end; FIFO's order changes only on faults.
- **Not stating whether C-SCAN's return sweep counts** in head movement.

## Explain it simply

An operating system is the building manager for a computer. It decides whose turn it is to use the one shared workshop (scheduling), hands out tools so that no two people grab the same one at once and nobody ends up waiting forever for tools held by each other (synchronization and deadlock), gives each tenant an apartment that looks private and roomy even though the real building is crowded (virtual memory), and keeps a filing cabinet whose labels still make sense after a power cut (file systems). The exam math is just bookkeeping for those decisions: who waited how long, which tool request is safe to grant, which page to move out, and how far the disk arm had to travel.

## Practice questions

1. How many times is `x` printed by `for (int i = 0; i < 3; i++) fork(); printf("x\n");`? How many by `if (fork() == 0) fork(); printf("x\n");`?
2. Processes P1 (arrival 0, burst 5), P2 (1, 3), P3 (2, 1), P4 (4, 2). Draw the Gantt chart and give the average waiting time under SRTF and under round robin with quantum 2.
3. Why does SJF give the minimum average waiting time, and why can the OS not run it directly?
4. With $\alpha = 0.25$ and $\tau_0 = 12$, measured bursts are 8 and 16. Compute $\tau_1$ and $\tau_2$.
5. Name the three requirements for a critical-section solution. Why is disabling interrupts not a solution on a multiprocessor?
6. In the bounded-buffer solution, what goes wrong if the producer calls `wait(mutex)` before `wait(empty)`?
7. Four processes, resources A, B, C with Available = (1, 2, 0). Allocation: P0 (0, 1, 0), P1 (2, 0, 0), P2 (3, 0, 2), P3 (2, 1, 1). Max: P0 (1, 3, 1), P1 (3, 2, 2), P2 (3, 0, 2), P3 (2, 2, 2). Is the state safe? Give a safe sequence if so.
8. In the state of question 7, can P1's request for (1, 0, 0) be granted? Can P0's request for (0, 2, 0)?
9. A resource-allocation graph has a cycle. When does that prove deadlock?
10. Pages are 2 KiB. Logical address 9000 is in page 4, which is in frame 7. Give the page number, offset and physical address.
11. A 32-bit machine uses 8 KiB pages and 4-byte page table entries. How many bits are the offset and page number, and how large is a flat page table?
12. TLB lookup 5 ns, memory 100 ns, two-level page table, TLB hit ratio 95 percent. Compute the effective access time.
13. Memory access 100 ns, page-fault service 5 ms. What fault rate keeps the effective access time within 20 percent of 100 ns?
14. Reference string 4 1 2 4 3 1 5 2 4 1 3 5 with 3 frames. Count faults under FIFO, LRU and OPT. What is surprising?
15. Cylinders 0 to 199, head at 100 moving up, queue 23, 89, 132, 42, 187. Give total head movement for SSTF and C-LOOK (counting the return jump).
16. With 1 KiB blocks, 4-byte pointers, 10 direct pointers, one single indirect and one double indirect pointer, what is the largest file? How many disk reads to fetch byte 300,000, assuming the inode is in memory?
17. Why does adding more processes to a thrashing system lower CPU utilization?
18. Does paging suffer from internal fragmentation, external fragmentation, or both? What about segmentation?

::: details Answers
1. The loop: $2^3 = 8$ processes, so 8 lines. The conditional: the first `fork` makes 2 processes; only the child (return value 0) forks again, giving 3 processes and 3 lines.
2. SRTF: P1 0 to 1, P2 1 to 2, P3 2 to 3, P2 3 to 5, P4 5 to 7, P1 7 to 11. P2 preempts P1 at 1 (3 is less than 4), P3 preempts P2 at 2, P4 arriving at 4 does not preempt P2 (remaining 1). Waits: P1 $11 - 0 - 5 = 6$, P2 $5 - 1 - 3 = 1$, P3 0, P4 $7 - 4 - 2 = 1$; average 2. RR q = 2 (arrivals queued before a preempted process): P1 0 to 2, P2 2 to 4, P3 4 to 5, P1 5 to 7, P4 7 to 9, P2 9 to 10, P1 10 to 11. Waits 6, 6, 2, 3; average 4.25.
3. Exchange argument: if a longer job runs just before a shorter one, swapping them reduces the shorter job's wait by the longer burst and increases the longer job's wait by the shorter burst, a net gain. So shortest-first is optimal. The OS does not know future burst lengths, so it predicts them with exponential averaging.
4. $\tau_1 = 0.25 \cdot 8 + 0.75 \cdot 12 = 11$. $\tau_2 = 0.25 \cdot 16 + 0.75 \cdot 11 = 12.25$.
5. Mutual exclusion, progress, bounded waiting. Disabling interrupts stops preemption only on the local CPU; a thread on another core can still enter the critical section. It is also unsafe to hand to user code.
6. When the buffer is full, the producer acquires `mutex` and then blocks on `empty`. The consumer then blocks on `mutex` and can never free a slot: deadlock.
7. Need = Max $-$ Allocation: P0 (1, 2, 1), P1 (1, 2, 2), P2 (0, 0, 0), P3 (0, 1, 1). Work = (1, 2, 0). P0 needs 1 of C: no. P1: no. P2: yes, Work = (4, 2, 2). P3: yes, (6, 3, 3). Second pass: P0 yes, (6, 4, 3). P1 yes, (8, 4, 3). Safe; sequence P2, P3, P0, P1.
8. P1 (1, 0, 0): within Need and Available. Pretend: Available (0, 2, 0), P1 Need (0, 2, 2). P2 still needs nothing and finishes, Work (3, 2, 2); then P3, (5, 3, 3); P0, (5, 4, 3); P1, (8, 4, 3). Safe: grant. P0 (0, 2, 0): within Need (1, 2, 1) and Available. Pretend: Available (1, 0, 0), P0 Allocation (0, 3, 0), Need (1, 0, 1). P0 cannot go yet (no C free) and neither can P1; P2 finishes, Work (4, 0, 2); P3 needs a B, none free. Second pass: P0 fits, Work (4, 3, 2); P1 fits, (6, 3, 2); P3 fits, (8, 4, 3). Safe: grant. Sequence P2, P0, P1, P3.
9. When every resource type in the cycle has exactly one instance. With multiple instances, another process outside the cycle may release an instance and break it.
10. $9000 = 4 \cdot 2048 + 808$, so page 4, offset 808. Physical address $7 \cdot 2048 + 808 = 15{,}144$.
11. $8 \text{ KiB} = 2^{13}$, so a 13-bit offset and a 19-bit page number. The table has $2^{19}$ entries of 4 bytes: 2 MiB.
12. Hit: $5 + 100 = 105$ ns. Miss: $5 + 3 \cdot 100 = 305$ ns (two table levels, then the data). EAT $= 0.95 \cdot 105 + 0.05 \cdot 305 = 99.75 + 15.25 = 115$ ns.
13. Need $100 + p \cdot (5{,}000{,}000 - 100) \le 120$, so $p \le 20 / 4{,}999{,}900 \approx 4 \times 10^{-6}$: at most about one fault per 250,000 accesses.
14. FIFO 9, LRU 11, OPT 7. LRU does worse than FIFO here: the string keeps returning to the page LRU has just evicted. LRU is better on typical programs because of locality, not on every string. OPT is always the minimum.
15. SSTF: 100 to 89 (11), 132 (43), 187 (55), 42 (145), 23 (19): total 273. C-LOOK: 132 (32), 187 (55), jump to 23 (164), 42 (19), 89 (47): total 317.
16. $k = 256$; maximum $(10 + 256 + 65{,}536) \times 1024 = 67{,}381{,}248$ bytes. Byte 300,000 is in logical block $\lfloor 300000 / 1024 \rfloor = 292$. Blocks 0 to 9 are direct and 10 to 265 single indirect, so block 292 is in the double indirect range: read the double indirect block, one single indirect block, then the data block, 3 reads.
17. Each new process takes frames from processes that need them. Everyone faults more, processes spend their time waiting on the paging disk, the ready queue empties, and CPU utilization falls; a naive scheduler then sees low utilization and admits even more processes.
18. Paging has internal fragmentation only (the unused tail of a process's last page), never external, because any frame fits any page. Segmentation has external fragmentation (variable-size segments leave holes) and essentially no internal fragmentation.
:::

## Further reading

- [Operating Systems: Three Easy Pieces](https://pages.cs.wisc.edu/~remzi/OSTEP/) by Remzi and Andrea Arpaci-Dusseau. Free online textbook covering scheduling, virtual memory, concurrency and file systems.
- [Operating System Concepts companion site](https://www.os-book.com/) by Silberschatz, Galvin and Gagne. Free slides that follow the course textbook chapter by chapter.
- [xv6: a simple, Unix-like teaching operating system](https://pdos.csail.mit.edu/6.828/2023/xv6.html) from MIT. Free book and source code for a small real kernel.
- [MIT OpenCourseWare 6.828 Operating System Engineering](https://ocw.mit.edu/courses/6-828-operating-system-engineering-fall-2012/). Free lectures and labs.
- In this book: [Operating systems](../systems-and-theory/operating-systems), [Locks, races and deadlocks](../concurrency-networking/locks-races-deadlocks), [Threads, processes and shared state](../concurrency-networking/threads-and-processes).
