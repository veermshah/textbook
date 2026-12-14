---
title: "Operating systems"
description: "What an operating system does: processes and threads, CPU scheduling, synchronization and deadlock, virtual memory and paging, and file systems."
---

# Operating systems

## Where this fits

A computer has one set of hardware and many programs that all want it. The **operating system (OS)** is the software layer that sits between them. It does two jobs:

- **It creates illusions.** Each program behaves as if it had its own processor, its own private memory, and a tidy set of named files, although the real machine has a few cores, one pool of RAM and a disk full of numbered blocks.
- **It manages resources.** It decides who runs, who gets memory and who waits, and it keeps programs from damaging each other.

This chapter maps to CS 4348 Operating Systems Concepts at UT Dallas: processes and threads, scheduling, synchronization, deadlock, memory management and file systems. It builds on [Computer architecture and digital logic](./computer-architecture-and-digital-logic) (registers, memory, caches). The programmer's side of the same ideas, the actual system calls, is in [Systems programming in Unix](./systems-programming). Concurrency gets its own part of the book; this chapter gives the OS view and links there for depth: [Threads and processes](../concurrency-networking/threads-and-processes) and [Locks, races and deadlocks](../concurrency-networking/locks-races-deadlocks).

## The kernel and system calls

The **kernel** is the core of the OS. It runs in a privileged processor mode (**kernel mode**) in which it can execute any instruction and touch any memory or device. Everything else runs in **user mode**, where those operations are blocked by the hardware.

A user program that needs something privileged (read a file, create a process, send a packet) asks for it with a **system call**. A system call is a controlled jump into the kernel: the processor switches to kernel mode, runs a fixed kernel routine chosen by a call number, and returns to user mode with the result. The hardware also forces entry into the kernel on **interrupts** (a device needs attention, or the timer fired) and **exceptions** (division by zero, an invalid memory access).

The timer interrupt is what keeps the OS in charge. Without it, a program stuck in an infinite loop would hold the processor forever.

## Processes and threads

### Processes

A **program** is a file of instructions. A **process** is a program in execution: the instructions plus everything about one run of them. That includes its **address space** (code, global data, heap and stack), the values in the processor's registers, and its open files. The kernel records all of this in a **process control block**.

A process moves between states:

<figure>
<svg viewBox="0 0 520 170" width="520" role="img" aria-label="Process state diagram: new, ready, running, waiting, terminated">
  <defs><marker id="os-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="30" width="70" height="34" rx="6"/>
    <rect x="140" y="30" width="80" height="34" rx="6"/>
    <rect x="300" y="30" width="90" height="34" rx="6"/>
    <rect x="440" y="30" width="70" height="34" rx="6"/>
    <rect x="215" y="120" width="90" height="34" rx="6"/>
    <path d="M80 47 L136 47" marker-end="url(#os-arr)"/>
    <path d="M220 40 L296 40" marker-end="url(#os-arr)"/>
    <path d="M300 56 L224 56" marker-end="url(#os-arr)"/>
    <path d="M390 47 L436 47" marker-end="url(#os-arr)"/>
    <path d="M345 64 L300 118" marker-end="url(#os-arr)"/>
    <path d="M220 118 L180 68" marker-end="url(#os-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="45" y="52">new</text><text x="180" y="52">ready</text><text x="345" y="52">running</text><text x="475" y="52">done</text><text x="260" y="142">waiting</text>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="258" y="32">dispatch</text><text x="260" y="74">preempt</text><text x="372" y="100">I/O request</text><text x="150" y="100">I/O done</text>
  </g>
</svg>
<figcaption>A process is ready (could run), running (on a core), or waiting (blocked until some event, such as I/O finishing).</figcaption>
</figure>

A **context switch** is how the kernel moves a core from one process to another: save the registers of the outgoing process into its control block, load the saved registers of the incoming one, and switch address spaces. It costs microseconds of direct work and more in indirect cost, because the new process finds the caches full of someone else's data.

A container is an ordinary process isolated with namespaces and cgroups; see [Deploying software](../system-design/deploying-software#containers).

### Threads

A **thread** is one path of execution inside a process. Threads of the same process **share** the address space (code, globals, heap) and open files. Each thread has its **own** stack and registers.

| | Process | Thread |
|---|---|---|
| Memory | Private address space | Shared with sibling threads |
| Creation and switching | Slower | Faster |
| Communication | Needs pipes, sockets or shared memory | Read and write shared variables |
| Failure | Isolated: one crash does not take down others | One bad thread can corrupt the whole process |

Sharing memory is what makes threads both useful and dangerous. See [Threads and processes](../concurrency-networking/threads-and-processes).

## CPU scheduling

When more processes are ready than there are cores, the **scheduler** picks who runs. Different goals pull in different directions:

- **Turnaround time:** from arrival to completion. Matters for batch jobs.
- **Waiting time:** time spent in the ready queue.
- **Response time:** from arrival to first run. Matters for interactive use.
- **Throughput** and **fairness.**

A scheduler is **preemptive** if it can take the CPU away from a running process (using the timer interrupt), and non-preemptive if it waits for the process to block or finish.

### The classic policies

- **First come, first served (FCFS).** Run in arrival order. Simple, but one long job at the front makes every short job behind it wait (the **convoy effect**).
- **Shortest job first (SJF).** Run the job with the shortest CPU burst. It gives the minimum possible average waiting time, because moving a short job ahead of a long one saves the short job more waiting than it costs the long one. Its preemptive form is **shortest remaining time first**. Two problems: the OS does not know burst lengths in advance (it estimates them from past behavior), and long jobs can **starve**.
- **Round robin (RR).** Give each process a fixed **time quantum** (say 10 ms) in turn; a process that uses up its quantum goes to the back of the queue. Response time is excellent. The quantum is a trade-off: too long and it degenerates into FCFS, too short and the machine spends its time context switching.
- **Priority scheduling.** Run the highest-priority ready process. Low-priority processes can starve; **aging** (raising priority the longer a process waits) fixes that.
- **Multilevel feedback queue (MLFQ).** Several round-robin queues with different priorities. A new process starts at the top. If it uses its whole quantum it is CPU-bound and drops a level; if it gives up the CPU early it is interactive and stays high. The scheduler thus *learns* which jobs are short without being told, approximating SJF. Variants of this idea run in real operating systems.

### A worked example

Three jobs arrive at time 0 with CPU bursts A = 18, B = 3, C = 5 (milliseconds).

- **FCFS** in order A, B, C: waits are 0, 18, 21. Average $= 13$.
- **SJF** runs B, C, A: waits are 0, 3, 8. Average $\approx 3.7$.
- **RR** with quantum 4: A runs 0 to 4, B 4 to 7 (done), C 7 to 11, A 11 to 15, C 15 to 16 (done), A 16 to 26. Each job's wait is its finish time minus its burst: A = 8, B = 4, C = 11. Average $\approx 7.7$.

Round robin's average wait is worse than SJF's, but look at when each job *first* runs: by time 7 all three have had a turn. Under FCFS, job C sees nothing for 21 ms.

```python
from collections import deque


def fcfs_waits(bursts):
    waits, clock = [], 0
    for burst in bursts:
        waits.append(clock)
        clock += burst
    return waits


def round_robin_waits(bursts, quantum):
    """All jobs arrive at time 0. Wait = completion time - burst."""
    remaining = list(bursts)
    queue = deque(range(len(bursts)))
    clock, finish = 0, [0] * len(bursts)
    while queue:
        job = queue.popleft()
        run = min(quantum, remaining[job])
        clock += run
        remaining[job] -= run
        if remaining[job]:
            queue.append(job)              # not done: back of the line
        else:
            finish[job] = clock
    return [finish[i] - bursts[i] for i in range(len(bursts))]


def test_scheduling():
    bursts = [18, 3, 5]
    assert fcfs_waits(bursts) == [0, 18, 21]                       # average 13
    assert fcfs_waits(sorted(bursts)) == [0, 3, 8]                 # SJF order: average 3.7
    assert round_robin_waits(bursts, quantum=4) == [8, 4, 11]
    assert round_robin_waits(bursts, quantum=100) == fcfs_waits(bursts)   # huge quantum is FCFS
```

## Synchronization

### The problem

Two threads run `count = count + 1` on a shared variable. The statement is really three machine steps: load `count`, add 1, store it. If both threads load the old value before either stores, one update is lost. The result depends on timing. That is a **race condition**, and the code that touches the shared data is a **critical section**.

The fix is **mutual exclusion**: at most one thread in the critical section at a time.

### The tools

- A **mutex** (lock) has two operations. `acquire` waits until the lock is free and takes it; `release` frees it. Wrap every critical section in an acquire and a release.
- A **semaphore** is an integer counter with two atomic operations. `wait` (historically P) decrements it, blocking while it is 0. `signal` (V) increments it and wakes a waiter. Initialized to 1 it acts as a lock; initialized to $n$ it admits up to $n$ threads, which suits counting resources such as free buffer slots.
- A **condition variable** lets a thread sleep, releasing its lock, until another thread signals that some condition may now hold. A lock plus condition variables packaged with the data they protect is a **monitor**.

Underneath, locks rely on hardware support: an atomic instruction such as compare-and-swap, or briefly disabling interrupts inside the kernel.

The classic exercise is the **bounded buffer** (producer-consumer): producers must wait when the buffer is full and consumers when it is empty. Worked code for locks, semaphores and this problem is in [Locks, races and deadlocks](../concurrency-networking/locks-races-deadlocks).

## Deadlock

### Intuition

Thread 1 holds lock A and waits for lock B. Thread 2 holds lock B and waits for lock A. Neither can ever proceed. That is **deadlock**: a set of threads each waiting for something only another member of the set can provide.

### The four conditions

Deadlock can occur only if all four of these hold at once:

1. **Mutual exclusion.** A resource is held by one thread at a time.
2. **Hold and wait.** A thread holds some resources while waiting for others.
3. **No preemption.** Resources cannot be taken away; they are only released voluntarily.
4. **Circular wait.** There is a cycle of threads, each waiting for a resource held by the next.

Because all four are necessary, breaking any one prevents deadlock. In practice the one to break is circular wait: **always acquire locks in one fixed global order**. If every thread takes A before B, the cycle above cannot form.

### Avoidance: the banker's algorithm

Prevention restricts how programs are written. **Avoidance** instead has the OS examine each request and grant it only if the system stays in a **safe state**: a state from which there is *some* order in which every process can obtain its maximum remaining need and finish.

The safety check simulates that order. Repeatedly find a process whose remaining need can be met by what is currently free; pretend it runs to completion and returns everything it holds; repeat. If every process can be finished this way, the state is safe.

```python
def is_safe(available, allocation, max_need):
    """Banker's safety check. Returns a safe completion order, or None if the state is unsafe."""
    free = list(available)
    need = [[m - a for m, a in zip(max_row, alloc_row)] for max_row, alloc_row in zip(max_need, allocation)]
    done, order = [False] * len(allocation), []
    progressed = True
    while progressed:
        progressed = False
        for p in range(len(allocation)):
            if not done[p] and all(n <= f for n, f in zip(need[p], free)):
                free = [f + a for f, a in zip(free, allocation[p])]   # p finishes and releases everything
                done[p] = True
                order.append(p)
                progressed = True
    return order if all(done) else None


def test_bankers_algorithm():
    allocation = [[1, 0], [0, 1], [1, 1]]            # two resource types, three processes
    max_need = [[2, 1], [1, 2], [1, 1]]
    assert is_safe([1, 0], allocation, max_need) == [2, 0, 1]   # P2 needs nothing more; it frees enough for the rest
    # If P2 could also still ask for more, nobody is guaranteed to finish: unsafe.
    assert is_safe([0, 0], [[1, 0], [0, 1], [1, 1]], [[2, 1], [1, 2], [2, 1]]) is None
```

An unsafe state is not yet a deadlock; it means deadlock can no longer be ruled out. The banker's algorithm is rarely used in general-purpose systems, because processes do not declare maximum needs in advance. Real systems mostly use lock ordering, timeouts, or **detection and recovery** (look for a cycle in the wait-for graph and abort a victim, as databases do; see [transactions](../coursework/cs-6360-database-design)).

## Virtual memory

### Intuition

Every process is written as if memory were one private array starting at address 0. In reality, many processes share one physical RAM, they must not see each other's data, and together they may want more memory than exists. **Virtual memory** resolves all three with one mechanism: each process uses **virtual addresses**, and on every memory access the hardware translates them to **physical addresses** using a per-process table that the OS controls.

### Paging

Divide virtual memory into fixed-size **pages** and physical memory into **frames** of the same size, typically 4 KiB. A **page table** maps each virtual page number to the frame that holds it. A virtual address splits into two parts:

$$
\text{virtual address} = (\text{virtual page number}, \; \text{offset}) \quad \longrightarrow \quad \text{physical address} = (\text{frame number}, \; \text{offset})
$$

The offset is unchanged; only the page number is looked up. With 4 KiB pages the offset is the low 12 bits.

Each **page table entry** holds the frame number and a few bits: **valid** (is this page in memory?), protection (read, write, execute), **dirty** (has it been written?) and **referenced** (has it been used recently?).

```python
PAGE_SIZE = 4096


def translate(virtual_address, page_table):
    """page_table maps virtual page number -> frame number. Missing pages raise a fault."""
    page, offset = divmod(virtual_address, PAGE_SIZE)
    if page not in page_table:
        raise KeyError(f"page fault on page {page}")
    return page_table[page] * PAGE_SIZE + offset


def test_translation():
    page_table = {0: 5, 1: 2}
    assert translate(0x0010, page_table) == 5 * 4096 + 0x10
    assert translate(0x1ABC, page_table) == 2 * 4096 + 0xABC       # page 1, offset 0xABC
    try:
        translate(0x3000, page_table)
    except KeyError as fault:
        assert "page 3" in str(fault)
```

Paging gives three things at once:

- **Isolation.** A process can only name addresses its own page table maps.
- **No external fragmentation.** Any free frame can back any page, so memory never becomes unusable because free space is in pieces of the wrong size.
- **Sharing.** Two page tables can point at the same frame, which is how shared libraries are loaded once.

Two practical problems follow, each with a standard fix.

**Translation is slow.** A table lookup on every memory access would at least double the cost of each one. The **translation lookaside buffer (TLB)** is a small hardware cache of recent page-to-frame translations. Because of [locality](./computer-architecture-and-digital-logic), most accesses hit the TLB and skip the page table.

**The table is huge.** A flat table for a 48-bit address space would need $2^{36}$ entries per process. **Multi-level page tables** turn the table into a tree: the top bits of the page number index a top-level table whose entries point to second-level tables, and so on. Subtrees for unused regions of the address space are simply not allocated.

### Demand paging

Pages do not all have to be in RAM. With **demand paging**, a page is loaded only when it is first touched:

1. The program accesses a page whose entry is marked invalid.
2. The hardware raises a **page fault**, which traps into the kernel.
3. The kernel finds a free frame (evicting another page if there is none), reads the page from disk, and updates the page table.
4. The faulting instruction is restarted and now succeeds.

The program never notices, except that the access took milliseconds instead of nanoseconds.

### Page replacement

When memory is full, which page should be evicted?

- **Optimal (OPT).** Evict the page whose next use is furthest in the future. It needs knowledge of the future, so it is only a yardstick for the others.
- **FIFO.** Evict the page that was loaded longest ago. Simple, but it may throw out a page that is in constant use.
- **LRU (least recently used).** Evict the page unused for the longest time, on the bet that the recent past predicts the near future. It performs close to optimal on typical workloads but is costly to track exactly.
- **Clock (second chance).** A cheap approximation of LRU. Frames sit in a circle with a hand. Each frame has a referenced bit that the hardware sets on use. The hand sweeps: a frame with the bit set gets it cleared and is spared; the first frame found with the bit clear is evicted.

```python
def count_faults(references, frames, policy):
    """Count page faults for 'fifo' or 'lru' with the given number of frames."""
    memory, faults = [], 0                       # front of the list is the next eviction victim
    for page in references:
        if page in memory:
            if policy == "lru":
                memory.remove(page)
                memory.append(page)              # a hit refreshes recency under LRU only
            continue
        faults += 1
        if len(memory) == frames:
            memory.pop(0)
        memory.append(page)
    return faults


def test_page_replacement():
    references = [1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5]
    assert count_faults(references, 3, "fifo") == 9
    assert count_faults(references, 4, "fifo") == 10      # more memory, MORE faults: Belady's anomaly
    assert count_faults(references, 3, "lru") == 10
    assert count_faults(references, 4, "lru") == 8        # LRU never gets worse with more frames
```

The FIFO result is **Belady's anomaly**: on this reference string, giving FIFO a fourth frame *increases* the number of faults. LRU and OPT cannot behave this way, because the set of pages they keep with $n$ frames is always a subset of what they would keep with $n + 1$.

**Thrashing** is what happens when processes together need more pages than there are frames: every process keeps faulting, each fault evicts a page some other process is about to need, and the machine spends its time on disk I/O with almost no useful work. The cure is to give each process at least its **working set** (the pages it has used in the recent past) or to run fewer processes.

### NUMA

Everything above treats RAM as one uniform pool. On a server with two or more processor sockets it is not. Each socket has its own memory controller and its own banks of memory, and the sockets are joined by a slower interconnect. One socket plus the memory attached to it is a **NUMA node** (non-uniform memory access). A core can use any frame in the machine, but a frame on its own node is a short trip, while a frame on another node means a request across the interconnect: higher latency for every [cache](./computer-architecture-and-digital-logic#caches-and-the-memory-hierarchy) miss, and all the cores doing it share that link's bandwidth.

So for every page the kernel has a second decision besides *which frame*: *which node*. Linux's default answer is **first touch**. Recall from demand paging that allocating memory only reserves addresses; a frame is assigned at the first access. Under first touch, that frame comes from the node of the core that caused the fault, on the reasonable guess that whoever touches a page first will keep using it.

The guess fails in one classic way. A program allocates a large array, the main thread fills it with zeros, and then 32 worker threads spread over two sockets process it. Every page was first touched by the main thread, so the whole array lives on one node. Half the workers now make only remote accesses, and all 32 compete for one node's memory channels while the other node's sit idle. The program is correct and scales badly, and nothing in the code looks wrong. The fix is to initialize in parallel with the same split of the data that the workers will use, so each page is first touched by the thread that will own it.

The other controls are explicit:

- **Pin threads.** If the scheduler moves a thread to another socket, its memory stays behind. Binding a thread to the cores of one node keeps it next to its pages. (Linux can also migrate pages toward the threads that use them, called automatic NUMA balancing, but that is a slow background correction.)
- **Bind memory.** Force a process's allocations onto chosen nodes.
- **Interleave.** Spread pages round-robin across nodes. No thread gets the best case, but no node becomes the bottleneck. This suits one big structure that every thread reads at random, such as a shared hash table or a database buffer pool.

```bash
numactl --hardware                              # nodes, their cores, free memory, distance table
numactl --cpunodebind=0 --membind=0 ./server    # run on node 0's cores with node 0's memory
numactl --interleave=all ./server               # spread pages evenly over all nodes
numastat -p 12345                               # per-node memory of process 12345
cat /sys/bus/pci/devices/0000:3b:00.0/numa_node # which node a PCI device (a GPU, a NIC) hangs off
```

In the distance table, 10 means local and larger numbers mean proportionally more expensive, as estimated by the firmware.

The last command matters for machine learning hosts. A GPU is plugged into PCIe lanes that belong to one particular socket. If the data-loading workers decode batches into memory on the other node, every batch crosses the interconnect on its way to the device, and the [host-to-device copy](../gpu-performance/gpu-architecture#host-to-device-transfer) slows down. On a multi-GPU, multi-socket host, the usual layout is to run each GPU's loader processes on the cores and memory of the socket that GPU is attached to.

## File systems

### Intuition

A disk is an array of numbered fixed-size **blocks**. People want named files of any length, arranged in folders, that survive power loss. A **file system** is the data structure, stored on the disk itself, that bridges the two.

### Mechanism

In Unix-style file systems, each file is described by an **inode**, which holds the file's metadata (size, owner, permissions, timestamps) and the locations of its data blocks. The inode does **not** contain the file's name.

A **directory** is a special file that holds a list of (name, inode number) pairs. Looking up `/home/ada/notes.txt` means: read the root directory to find the inode for `home`, read that directory to find `ada`, and so on. Because names live in directories, one inode can have several names (**hard links**), and a file is deleted only when its link count drops to zero and no process has it open.

How an inode locates data blocks has to work for both tiny and huge files. The classic scheme keeps about a dozen **direct pointers** in the inode (enough for small files with no extra lookups), then a **single indirect** pointer to a block full of pointers, then **double** and **triple indirect** pointers for very large files. Many modern file systems store **extents** (start block plus length) instead, which is compact when a file is contiguous.

Free space is tracked with a bitmap, one bit per block.

### Crash consistency

Creating a file changes several structures: the inode, the directory, the free-space bitmap. If power fails after some of those writes but not others, the file system is inconsistent. A **journaling** file system first writes a description of the intended changes to a log (the journal), then applies them. After a crash, recovery replays any complete log entries and discards incomplete ones, so every operation either fully happened or did not happen at all. This is the same **write-ahead logging** idea that databases use for [recovery](../coursework/cs-6360-database-design).

The OS also keeps recently used disk blocks in memory (the **page cache**), so most reads never touch the disk, and writes are batched. That is why data is not guaranteed to be on disk until the program asks for it to be flushed.

### The page cache and mmap

The paragraph above deserves a closer look, because the page cache decides how fast file I/O is, when data is actually safe, and what the memory numbers on a healthy machine look like.

**Buffered I/O.** RAM that no process is using is wasted, so the kernel fills it with pages of recently used files. A `read` first looks in the cache. On a hit, the kernel copies bytes from the cached page into the buffer the program supplied, and no device is involved. On a miss, it reads the block from disk into a new cache page and then copies. A `write` goes the other way: bytes are copied from the user buffer into the cache page, the page is marked **dirty**, and the call returns. Nothing has reached the disk yet.

**Writeback.** Kernel threads write dirty pages out in the background: once a page has been dirty for a while (about 30 seconds with Linux's default settings), or sooner if dirty pages take up too large a share of memory. Batching lets the kernel merge neighboring writes and skip work entirely for a temporary file that is deleted before its turn comes. The price is that a power failure loses whatever was still dirty.

**What durability requires.** `fsync(fd)` blocks until the file's dirty pages and its metadata are on the device, and asks the device to empty its own volatile write cache. Only after it returns successfully may a program tell anyone "saved". Two details catch people. A newly created or renamed file also needs an `fsync` on its *directory*, since the name lives there, not in the inode. And if `fsync` reports an error, Linux may already have marked the failed pages clean, so calling it again can return success without the data being on disk. Careful software treats an `fsync` failure as fatal and recovers from its log. `fsync` is slow, a device round trip each time, which is why databases group many transactions into one flush ([Storage engines](../system-design/storage-engines#write-ahead-logging-and-crash-recovery) has the details).

**Read-ahead.** When the kernel sees a file being read sequentially, it fetches the next blocks before they are asked for, in growing windows. A sequential scan therefore mostly finds its pages already cached. Random access gets no such help.

**Why "free" memory looks low.** A machine that has been up for a day shows almost no free memory, because the cache has grown to fill it. That is the intended state. Clean cache pages can be dropped instantly when a process needs the frames, so the number to watch is "available" (free plus reclaimable), not "free". Typical output looks like this (illustrative numbers):

```text
$ free -h
               total        used        free      shared  buff/cache   available
Mem:            62Gi        11Gi       1.2Gi       0.4Gi        50Gi        50Gi
```

A file opened with `O_DIRECT` skips the cache and transfers straight between the device and an aligned user buffer. It is for programs that do their own caching.

**mmap.** Buffered I/O always copies between the cache and a user buffer. `mmap` removes the copy by using the virtual memory machinery from earlier in this chapter. It maps a file into a range of the process's addresses and returns at once, without reading anything. The first touch of each page faults. The kernel finds or loads the page in the page cache and points the process's page table entry *at that same frame*. From then on, the page cache is the process's memory, and reading the file is reading an array.

<figure>
<svg viewBox="0 0 360 290" width="360" role="img" aria-label="A read call copies between a user buffer and a page-cache page; an mmap region is mapped onto a page-cache page with no copy; the page cache is loaded from and written back to disk">
  <defs><marker id="os-pc-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto-start-reverse"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="20" width="340" height="70" rx="6"/>
    <rect x="20" y="45" width="140" height="30" rx="4"/>
    <rect x="200" y="45" width="140" height="30" rx="4"/>
    <rect x="10" y="130" width="340" height="70" rx="6"/>
    <rect x="20" y="155" width="140" height="30" rx="4"/>
    <rect x="200" y="155" width="140" height="30" rx="4"/>
    <rect x="10" y="240" width="340" height="40" rx="6"/>
    <path d="M60 79 L60 151" marker-start="url(#os-pc-arr)" marker-end="url(#os-pc-arr)"/>
    <path d="M215 75 L215 151" stroke-dasharray="5 4" marker-end="url(#os-pc-arr)"/>
    <path d="M60 236 L60 189" marker-end="url(#os-pc-arr)"/>
    <path d="M215 185 L215 236" marker-end="url(#os-pc-arr)"/>
  </g>
  <g fill="currentColor" font-size="12">
    <text x="20" y="37">Process address space</text>
    <text x="90" y="64" text-anchor="middle">read/write buffer</text>
    <text x="270" y="64" text-anchor="middle">mmap region</text>
    <text x="68" y="114">copy bytes</text>
    <text x="223" y="114">page table entry</text>
    <text x="20" y="147">Page cache (kernel RAM)</text>
    <text x="90" y="174" text-anchor="middle">cached file page</text>
    <text x="270" y="174" text-anchor="middle">cached file page</text>
    <text x="68" y="224">load on miss</text>
    <text x="223" y="224">writeback if dirty</text>
    <text x="180" y="265" text-anchor="middle">Disk: the file's blocks</text>
  </g>
</svg>
<figcaption>Buffered I/O copies between a user buffer and the page cache. A mapping points the process's page table at the cached page itself.</figcaption>
</figure>

The fault comes in two kinds. A **minor fault** means the page was already in RAM (another process or an earlier read cached it) and only the page table entry had to be filled in: microseconds. A **major fault** means a device read: far longer, with the thread blocked meanwhile.

A mapping is **shared** or **private**. In a shared mapping, a store dirties the cached page, every process mapping the file sees it, and writeback carries it to the file. In a private mapping the first store to a page triggers **copy-on-write**: the process gets its own copy of that page and the file never changes. Program code and shared libraries are loaded as private mappings, which is why a hundred processes running the same binary hold one copy of it.

A mapping does not need a file. An **anonymous** mapping is plain zero-filled memory, and it is what large `malloc` calls use underneath. Python exposes it directly:

```python
import mmap
import struct


def test_anonymous_mapping():
    size = 4 * mmap.PAGESIZE
    m = mmap.mmap(-1, size)                    # -1: no file behind it, so no disk I/O
    assert len(m) == size
    assert m[:16] == bytes(16)                 # fresh pages read as zeros
    assert m[size - 1] == 0                    # touching the last page is what allocates it
    m[0:5] = b"hello"                          # a slice assignment is a store into the mapped pages
    struct.pack_into("<q", m, mmap.PAGESIZE, 123456789)       # an integer on the second page
    assert m[:5] == b"hello"
    assert struct.unpack_from("<q", m, mmap.PAGESIZE)[0] == 123456789
    m.close()
```

**Where mmap is great.** Read-mostly random access to a file larger than you want to copy: only the touched pages are ever loaded. Sharing between processes: ten workers mapping one index file cost one copy of physical memory. Loading large model weights: mapping the file makes "loading" instant, pages arrive as layers are first used, and a second process serving the same model pays nothing extra.

**Where it bites.**

- **I/O becomes invisible.** Any memory access might block on a major fault, and you cannot give it a timeout or run it asynchronously. A disk error has no return code to arrive in, so it is delivered as a signal (`SIGBUS`) that kills an unprepared process.
- **Overhead per page.** Each first touch is a trap into the kernel, and each mapped page needs a TLB entry. When the kernel evicts a mapped page, it must also invalidate that translation on every core running the process, which gets expensive with many threads.
- **Eviction you cannot steer.** The kernel decides which pages to drop and when dirty pages are written. A database must not let a modified page reach disk before the log record describing the change, and it knows which pages it will need next. The page cache knows neither.

That last point is why most database engines keep their own [buffer pool](../system-design/storage-engines#buffer-pools) rather than mapping their files.

## Common traps

- **Confusing a program with a process.** One program can be running as many processes.
- **Thinking threads have separate memory.** They share everything except their stacks and registers.
- **Believing round robin minimizes waiting time.** It optimizes response time. SJF minimizes average waiting.
- **Treating unsafe as deadlocked.** An unsafe state means deadlock is possible, not certain.
- **Forgetting that all four deadlock conditions are needed.** Breaking any one is enough.
- **Mixing up TLB misses and page faults.** A TLB miss means the translation is not cached; the page may well be in memory. A page fault means the page is not in memory.
- **Assuming more memory always means fewer page faults.** Not under FIFO.
- **Thinking the file name is stored in the inode.** It is stored in the directory.
- **Treating a returned `write` as saved.** The bytes are in the page cache. They are durable only after a successful `fsync`, and a new file also needs its directory synced.
- **Reading low "free" memory as memory pressure.** The page cache is supposed to fill spare RAM. Look at "available".
- **Initializing a big array on one thread of a multi-socket machine.** First touch puts every page on that thread's NUMA node, and the workers on other sockets pay for it on every access.

## Explain it simply

An operating system is the manager of a shared machine. Many programs want to use the same processor, memory and disk at the same time, and none of them was written to cooperate with the others. The OS makes each one believe it has the whole computer. It does this by switching between programs so fast that they all seem to run at once, by giving each a private view of memory that it secretly maps onto the real thing, and by turning a disk full of numbered blocks into named files and folders.

**Analogy.** Think of a busy restaurant kitchen with one head chef (the OS), a few stoves (processor cores), limited counter space (memory) and a big pantry (the disk). The chef decides which dish gets a stove right now and for how long (scheduling). Each cook thinks they have their own counter, but the chef is constantly clearing away ingredients nobody has touched lately and fetching them back from the pantry when asked (virtual memory). Two cooks cannot use the same knife at once, so they take turns (locks). And if one cook is holding the knife while waiting for the cutting board, and another holds the board while waiting for the knife, the kitchen stops until someone steps in (deadlock). The simple house rule that prevents it: always pick up the knife first.

## Practice questions

1. What is the difference between user mode and kernel mode, and how does a program cross from one to the other?
2. What do threads of one process share, and what does each have privately?
3. Jobs with bursts 8, 4 and 1 arrive together. What is the average waiting time under FCFS (in that order) and under SJF?
4. What happens to round robin as the quantum becomes very large? Very small?
5. What is a race condition, and what is a critical section?
6. State the four necessary conditions for deadlock. Which one does lock ordering break?
7. A system uses 4 KiB pages. Virtual address `0x2A7F` is in which page and at what offset?
8. What is the TLB for? What is the difference between a TLB miss and a page fault?
9. Why can FIFO suffer from Belady's anomaly while LRU cannot?
10. What does an inode store, and where is the file's name kept?
11. What problem does journaling solve?
12. A program calls `write`, gets a success return, and the machine loses power one second later. Is the data on disk? What must the program do to be sure, and what extra step does a newly created file need?
13. Process A has just read a 1 GiB file with `read`. Process B now maps the same file and touches every page. Are B's faults minor or major, and how much additional physical memory does B's mapping use?
14. Why do most database engines manage their own buffer pool instead of mapping their data files?
15. On a two-socket machine, the main thread allocates and zero-fills a 64 GiB array, then 32 threads spread over both sockets process it. Where do the pages live, why is this slow, and what are two fixes?

::: details Answers
1. Kernel mode can execute privileged instructions and access all memory and devices; user mode cannot. A program enters the kernel through a system call (or an interrupt or exception), which switches modes and runs a fixed kernel routine.
2. Shared: code, global data, heap, open files. Private: stack, registers (including the program counter).
3. FCFS: waits 0, 8, 12, average $20/3 \approx 6.7$. SJF runs 1, 4, 8: waits 0, 1, 5, average 2.
4. Very large: every job finishes within its quantum, so it becomes FCFS. Very small: context-switch overhead dominates and little useful work is done.
5. A race condition is a bug where the result depends on the timing of threads accessing shared data. A critical section is the code that accesses the shared data and must not run in two threads at once.
6. Mutual exclusion, hold and wait, no preemption, circular wait. A fixed lock order breaks circular wait.
7. $\texttt{0x2A7F} = 2 \times 4096 + \texttt{0xA7F}$, so page 2, offset `0xA7F`.
8. The TLB caches recent virtual-to-physical page translations so that most accesses avoid walking the page table. A TLB miss means the translation was not cached and must be looked up; a page fault means the page itself is not in physical memory and must be loaded.
9. LRU has the stack property: the pages kept with $n$ frames are always a subset of those kept with $n + 1$, so more frames can only turn faults into hits. FIFO's contents depend on load order and lack that property.
10. Metadata (size, owner, permissions, timestamps, link count) and the locations of the data blocks. The name is stored in the directory entry that points to the inode.
11. A crash in the middle of a multi-step update could leave the on-disk structures inconsistent. Journaling logs the intended changes first so that recovery can complete or discard each operation as a whole.
12. Not necessarily. `write` copied the bytes into the page cache and marked the pages dirty; writeback may not have run yet. The program must call `fsync` and see it succeed before treating the data as saved. For a new file it must also `fsync` the containing directory, because the directory entry that names the file is a separate piece of data.
13. Minor, as long as the pages are still cached: A's reads already brought them into the page cache, so each fault only fills in a page table entry. The mapping uses almost no additional memory (just page table entries), because B's pages are the same frames the cache already holds.
14. With a mapping the kernel chooses what to evict and when dirty pages reach disk, which conflicts with write-ahead logging (a page must not be written before its log record). I/O errors arrive as signals, any access can block on a hidden major fault, and page-table and TLB maintenance becomes a bottleneck with many threads. A buffer pool gives the engine control of all of these.
15. All on the main thread's node, because first touch assigns each frame on the node of the core that faults it in. Threads on the other socket make only remote accesses, and all 32 threads share one node's memory bandwidth. Fixes: initialize in parallel so each thread first touches the part it will process (with threads pinned), or interleave the array across nodes (for example `numactl --interleave=all`) when every thread reads all of it.
:::

## Suggested problems

- [146. LRU Cache](https://leetcode.com/problems/lru-cache/)
- [621. Task Scheduler](https://leetcode.com/problems/task-scheduler/)
- [1114. Print in Order](https://leetcode.com/problems/print-in-order/)
- [1226. The Dining Philosophers](https://leetcode.com/problems/the-dining-philosophers/)

## Further reading

- [Operating Systems: Three Easy Pieces](https://pages.cs.wisc.edu/~remzi/OSTEP/) by Remzi and Andrea Arpaci-Dusseau. Free online textbook covering virtualization, concurrency and persistence.
- [MIT 6.1810 Operating System Engineering and the xv6 book](https://pdos.csail.mit.edu/6.828/). A small teaching Unix with a free commentary that shows how the ideas are implemented.
- [Linux kernel documentation](https://docs.kernel.org/). Primary source for scheduling, memory management and file systems in a real kernel.
- [MIT OpenCourseWare 6.033 Computer System Engineering](https://ocw.mit.edu/courses/6-033-computer-system-engineering-spring-2018/). Lectures on virtual memory, threads and fault tolerance.
- [mmap(2), Linux manual page](https://www.man7.org/linux/man-pages/man2/mmap.2.html). The reference for shared, private and anonymous mappings and their flags.
- Andrew Crotty, Viktor Leis and Andrew Pavlo, [Are You Sure You Want to Use MMAP in Your Database Management System?](https://db.cs.cmu.edu/mmap-cidr2022/), CIDR 2022. Paper and talk on the correctness and performance problems of building a database on file mappings.
- [NUMA memory policy](https://docs.kernel.org/6.8/admin-guide/mm/numa_memory_policy.html), Linux kernel documentation. The default (local, first-touch) policy and the bind, preferred and interleave alternatives.
- [numactl(8), Linux manual page](https://man7.org/linux/man-pages/man8/numactl.8.html). Running a program with a chosen CPU and memory placement.
- Ulrich Drepper, [What every programmer should know about memory](https://lwn.net/Articles/250967/), LWN, 2007. A long free series on caches, virtual memory and NUMA from the programmer's side.
