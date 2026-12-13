---
title: "Distributed systems: time, agreement and failure"
description: "Partial failure, clocks, Lamport and vector clocks, Raft and Paxos, linearizability, 2PC, sagas, fencing tokens and distributed locks, with runnable code."
seoTitle: "Distributed systems: clocks, Raft, consensus, 2PC"
---

# Distributed systems: time, agreement and failure

A **distributed system** is a set of computers that cooperate over a network and must behave like one system even though any of them, and any message between them, can fail independently. This chapter is about the three problems that make that hard: parts fail while the rest keep running, there is no shared clock, and the machines must still agree on what happened.

## Where this fits

[System design fundamentals](./fundamentals) introduced replication, [quorums](./fundamentals#quorums), [partitioning](./fundamentals#partitioning-and-sharding), [consistent hashing](./fundamentals#consistent-hashing) and [CAP and PACELC](./fundamentals#consistency-models-cap-and-pacelc) as building blocks. It said things like "failover is harder than it sounds" and "exactly once is built from at-least-once plus idempotency" and moved on. This chapter opens those boxes. It explains why failover can create two leaders, how a cluster elects one leader safely, what a commit actually means in a replicated log, and why a lock held by a paused process can corrupt data.

Single-machine concurrency ([locks, races and deadlocks](../concurrency-networking/locks-races-deadlocks)) is the warm-up: there, threads share memory and a mutex is reliable. Here nothing is shared but messages, and every guarantee has to be rebuilt from them. [Storage engines](./storage-engines) is the companion chapter for what happens inside one database node, and [scaling and fault tolerance](../distributed-training/scaling-and-fault-tolerance) applies the same failure thinking to training jobs.

The chapter moves from the ground up:

1. What can fail, and how a node decides that another node has failed.
2. Time: why physical clocks cannot order events, and the logical clocks that can.
3. Agreement: consensus, why it is hard in theory, and how Raft and Paxos achieve it in practice.
4. What the guarantees mean to a client: linearizability, serializability and weaker models.
5. Work that spans services: two-phase commit, sagas, idempotency.
6. Mutual exclusion across machines: leases, fencing tokens and distributed locks.
7. Where real systems (etcd, ZooKeeper, Spanner, Kafka) use each idea.

## Partial failure

On one computer, failure is mostly all or nothing. If the power goes, every thread stops together. A distributed system has **partial failure**: one node crashes while the others run, one link drops messages while the others work, one disk slows down. Worse, the parts that still work usually cannot tell exactly what failed.

Consider a client that sends a request and hears nothing back.

<figure>
<svg viewBox="0 0 360 230" width="360" role="img" aria-label="Three panels. In the first the request is lost. In the second the server processes the request but the response is lost. In the third the server is slow and the response arrives late. The client sees silence in all three.">
  <defs><marker id="ds-arr-silence" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="30" width="60" height="30" rx="4"/>
    <rect x="290" y="30" width="60" height="30" rx="4"/>
    <path d="M70 40 L165 40" marker-end="url(#ds-arr-silence)"/>
    <rect x="10" y="100" width="60" height="30" rx="4"/>
    <rect x="290" y="100" width="60" height="30" rx="4"/>
    <path d="M70 108 L288 108" marker-end="url(#ds-arr-silence)"/>
    <path d="M290 122 L195 122" marker-end="url(#ds-arr-silence)"/>
    <rect x="10" y="170" width="60" height="30" rx="4"/>
    <rect x="290" y="170" width="60" height="30" rx="4" fill="currentColor" fill-opacity="0.1"/>
    <path d="M70 178 L288 178" marker-end="url(#ds-arr-silence)"/>
    <path d="M290 192 L72 192" stroke-dasharray="5 4" marker-end="url(#ds-arr-silence)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="40" y="50">client</text><text x="320" y="50">server</text>
    <text x="40" y="120">client</text><text x="320" y="120">server</text>
    <text x="40" y="190">client</text><text x="320" y="190">busy</text>
    <text x="178" y="45" font-weight="600">X</text>
    <text x="185" y="127" font-weight="600">X</text>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="10" y="20">1. request lost: nothing happened</text>
    <text x="10" y="90">2. response lost: the work was done</text>
    <text x="10" y="160">3. server slow: the answer comes later</text>
  </g>
</svg>
<figcaption>Three different failures that look identical to the client. Until a timeout fires it sees only silence, and even then it cannot tell which case it is in.</figcaption>
</figure>

In case 1 the request should be retried. In case 2 a retry repeats work that already happened, which is harmless for a read and a disaster for a payment. In case 3 the answer is still coming. The client cannot distinguish them, and nothing it can do will let it. This single fact explains most of the chapter: timeouts, idempotency keys, fencing tokens and consensus protocols are all ways of acting correctly without knowing which case you are in.

A classic puzzle captures the limit. In the **two generals problem**, two armies must attack at the same time, and their messengers cross a valley where they may be captured. General A sends "attack at dawn". To be sure B got it, A needs an acknowledgment. But then B does not know whether its acknowledgment arrived, so B needs an acknowledgment of the acknowledgment, and so on forever. No finite exchange of messages over an unreliable link can make both sides certain. Real systems therefore never aim for certainty. They aim for a protocol that stays correct whatever the network does, and makes progress when the network behaves.

## Failure models

To reason about a protocol you must state what failures it tolerates. A **failure model** is that statement.

| Model | What a faulty node may do | Example |
|---|---|---|
| Crash-stop | Stop, and never come back | A machine is decommissioned after a hardware fault |
| Crash-recovery | Stop, then restart with whatever it wrote to disk | A process is killed and restarted, losing memory but keeping disk |
| Omission | Fail to send or receive some messages | A full network buffer drops packets |
| Byzantine | Anything, including lying and sending conflicting messages | A compromised node, corrupted memory, a malicious participant |

Each row includes the ones above it in difficulty. Most datacenter systems assume **crash-recovery with omission**: nodes can crash and restart, messages can be lost, delayed, duplicated or reordered, but nodes do not lie. Byzantine tolerance is needed when participants do not trust each other, as in blockchains, and costs far more.

The model fixes how many nodes you need. To tolerate $f$ crashed nodes, a protocol that decides by majority needs $n \ge 2f + 1$ nodes: any two majorities of $2f + 1$ nodes share at least one node, which is the same overlap argument as the [quorum rule](./fundamentals#quorums) $W + R > N$. To tolerate $f$ Byzantine nodes you need $n \ge 3f + 1$, because a liar can tell different stories to different nodes, and the honest nodes need enough overlap to outvote it. That is why a five-node etcd or ZooKeeper cluster survives two crashes, and why Byzantine systems are rarely used inside one company.

Timing needs a model too:

- **Synchronous**: message delay and processing time have known upper bounds. Easy to reason about, and false for real networks.
- **Asynchronous**: no bounds at all. A message may take any finite time. Safe to assume, but as the [FLP result](#why-consensus-is-hard-flp) shows, too weak for some problems to be solvable.
- **Partially synchronous**: the system behaves asynchronously for unknown stretches, but eventually there are periods when bounds hold. This is the realistic model, and the one Raft and Paxos are designed for.

## Timeouts and failure detection

Since silence is ambiguous, every distributed system declares a node dead by timeout. A **failure detector** is the component that does this, usually by expecting periodic **heartbeats**.

The choice of timeout is a direct trade:

- **Short timeout**: real crashes are detected quickly, but a node that is merely slow (a long garbage-collection pause, a congested link, a busy disk) is declared dead. That triggers failover, which moves load onto the remaining nodes and can make them slow too, a cascade.
- **Long timeout**: few false alarms, but a real crash leaves the system waiting, unavailable, for the whole timeout.

```python
import statistics


def false_alarms(gaps, timeout):
    """How many times a fixed timeout would wrongly declare a live node dead."""
    return sum(gap > timeout for gap in gaps)


gaps = [1.0] * 95 + [2.5] * 5          # heartbeats every second, plus five 2.5 s pauses
assert false_alarms(gaps, timeout=1.5) == 5
assert false_alarms(gaps, timeout=3.0) == 0
# The price of the safe timeout: a node that really crashed is noticed 3.0 s after
# its last heartbeat instead of 1.5 s.
```

A fixed timeout ignores what normal looks like on this network. An **adaptive** detector learns the distribution of heartbeat gaps and suspects a node only when the current silence is unusual for that distribution. The **phi accrual failure detector**, used by Cassandra and Akka, outputs a suspicion level (phi) computed from how unlikely the current silence is, and lets each user of it choose a threshold. The simplified version below suspects a node once the silence exceeds the mean gap plus $k$ standard deviations.

```python
class AdaptiveDetector:
    """Suspect a node once the silence is far outside the gaps seen so far."""

    def __init__(self, k=4.0, window=50):
        self.k, self.window = k, window
        self.gaps, self.last = [], None

    def heartbeat(self, now):
        if self.last is not None:
            self.gaps = (self.gaps + [now - self.last])[-self.window:]
        self.last = now

    def timeout(self):
        return statistics.mean(self.gaps) + self.k * statistics.stdev(self.gaps)

    def suspects(self, now):
        return now - self.last > self.timeout()


def test_adaptive_detector_learns_the_normal_gap():
    steady, jittery = AdaptiveDetector(), AdaptiveDetector()
    t1 = t2 = 0.0
    for i in range(50):
        t1 += 1.0 + 0.01 * (i % 3)              # very regular heartbeats
        t2 += 1.0 + 0.4 * (i % 3)               # noisy network
        steady.heartbeat(t1)
        jittery.heartbeat(t2)
    assert steady.timeout() < 1.1 < jittery.timeout()
    assert steady.suspects(t1 + 1.5) and not jittery.suspects(t2 + 1.5)
```

On the steady link, 1.5 seconds of silence is wildly abnormal and the node is suspected. On the noisy link the same silence is routine.

No detector can be perfect, because a slow node and a dead node send exactly the same thing: nothing. The consequence is the most important design rule in this chapter: **a protocol must stay correct even when its failure detector is wrong.** A detector may decide when to try something (start an election, retry a request). It must never be the only thing that keeps two nodes from both believing they are in charge. The sections on [Raft terms](#terms) and [fencing tokens](#leases-and-fencing-tokens) show how real systems make wrong suspicions harmless.

## Physical clocks and skew

Every machine has a quartz crystal oscillator and a clock built on it. There are two kinds of clock, and confusing them causes real bugs.

- A **time-of-day clock** (`time.time()` in Python, wall-clock time) returns the date and time. It is synchronized with other machines by **NTP** (the Network Time Protocol), which means it can **jump**: backward when NTP corrects a clock that ran fast, or by a second during a leap second.
- A **monotonic clock** (`time.monotonic()`) only moves forward, at a roughly steady rate. Its absolute value means nothing, and values from two machines cannot be compared. It is the right tool for measuring a duration on one machine, such as a timeout.

Quartz drifts. Its rate depends on temperature and manufacturing, and a drift of 200 parts per million is a common worst-case assumption (Google's Spanner paper uses it). That sounds tiny:

```python
assert round(200e-6 * 86_400, 1) == 17.3     # 200 ppm of drift is 17 s per day
```

NTP pulls clocks back toward a reference, but over the internet it typically keeps them within milliseconds to tens of milliseconds, and much worse if the network is congested or the NTP server is wrong. The difference between two machines' clocks at one moment is called **clock skew**.

Skew makes timestamps from different machines unreliable for ordering events. The textbook failure is **last-write-wins** (LWW) conflict resolution, which Cassandra and many caches use: when two replicas hold different values, keep the one with the largest timestamp.

```python
def last_write_wins(writes):
    """Each write is (timestamp, node, value). Keep the one with the largest timestamp."""
    return max(writes)[2]


# Real order: A writes 1 at 10.0 s, then B writes 2 at 11.0 s. A's clock is 2 s fast.
a_write = (10.0 + 2.0, "A", 1)
b_write = (11.0, "B", 2)
assert last_write_wins([a_write, b_write]) == 1     # the later write is silently discarded
```

Nothing reports an error. B's write was acknowledged and then vanished. Any data whose correctness depends on the order of writes from different machines cannot rely on physical timestamps alone. There are three ways out: do not order across machines (send all writes for a key through one leader), use **logical clocks** that capture causality, or bound the clock error explicitly as Spanner does with [TrueTime](#spanner-and-truetime).

## Happens-before and Lamport clocks

Leslie Lamport's 1978 insight was that for most purposes we do not need to know *when* events happened, only *which could have influenced which*. He defined the **happens-before** relation, written $a \to b$:

1. If $a$ and $b$ are events in the same process and $a$ comes first, then $a \to b$.
2. If $a$ is sending a message and $b$ is receiving that message, then $a \to b$.
3. If $a \to b$ and $b \to c$, then $a \to c$.

If neither $a \to b$ nor $b \to a$, the events are **concurrent**, written $a \parallel b$. Concurrent does not mean "at the same instant". It means neither could have known about the other, so no causal story connects them.

A **Lamport clock** assigns a number to each event such that $a \to b$ implies $L(a) < L(b)$. Each process keeps one counter:

- Before each local event or send, increment the counter. A message carries the counter value.
- On receiving a message with value $t$, set the counter to $\max(\text{counter}, t) + 1$.

Why the guarantee holds: within one process the counter only grows, and a receive is always stamped above the send it received, so every step of every happens-before chain strictly increases the number.

```python
class LamportProcess:
    def __init__(self, pid):
        self.pid, self.time = pid, 0

    def event(self):                      # a local step, or sending a message
        self.time += 1
        return (self.time, self.pid)

    def receive(self, stamp):
        self.time = max(self.time, stamp[0]) + 1
        return (self.time, self.pid)


def test_lamport_clocks_respect_happens_before():
    p1, p2, p3 = LamportProcess(1), LamportProcess(2), LamportProcess(3)
    a = p1.event()                # P1 local step
    m1 = p1.event()               # P1 sends m1 to P2
    b = p2.event()                # P2 local step, concurrent with a and m1
    r1 = p2.receive(m1)           # P2 receives m1
    m2 = p2.event()               # P2 sends m2 to P3
    c = p3.event()                # P3 local step
    r2 = p3.receive(m2)
    # Every happens-before chain has increasing timestamps.
    assert a < m1 < r1 < m2 < r2
    assert b < r1 and c < r2
    # The converse fails: b has a smaller stamp than m1, yet neither caused the other.
    assert b < m1
    # (time, pid) pairs give every event a place in one total order with no ties.
    stamps = [a, m1, b, r1, m2, c, r2]
    assert len(set(stamps)) == len(stamps)
```

Two properties to take away. First, the pair (counter, process id) gives a **total order** of all events that is consistent with causality. Lamport used it to build a distributed mutual-exclusion algorithm: every process sees requests in the same order, so all agree on who goes next. Second, the converse is false. $L(b) < L(m_1)$ but $b \parallel m_1$. A Lamport timestamp cannot tell you whether two events were concurrent, which is exactly what you need to detect a conflict.

## Vector clocks

A **vector clock** fixes that by keeping one counter per process. Process $i$ holds a vector $V$:

- Before each local event or send, increment $V[i]$. Messages carry the whole vector.
- On receive, take the elementwise maximum of the local vector and the message's vector, then increment $V[i]$.

Compare two stamps elementwise. $u \to v$ exactly when $u \le v$ in every position and $u \ne v$. If neither dominates the other, the events are concurrent. Unlike Lamport clocks, this is an "if and only if": entry $j$ of an event's vector counts how many events of process $j$ are in its causal past, so one event happened before another exactly when its whole past is contained in the other's.

<figure>
<svg viewBox="0 0 360 240" width="360" role="img" aria-label="Space-time diagram of three processes with vector timestamps. P0 has events (1,0,0) and a send (2,0,0). P1 has (0,1,0), a receive (2,2,0) and a send (2,3,0). P2 has (0,0,1) and a receive (2,3,2).">
  <defs><marker id="ds-arr-vc" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M40 40 L350 40"/><path d="M40 120 L350 120"/><path d="M40 200 L350 200"/>
    <path d="M130 40 L167 115" marker-end="url(#ds-arr-vc)"/>
    <path d="M240 120 L287 195" marker-end="url(#ds-arr-vc)"/>
  </g>
  <g fill="currentColor">
    <circle cx="70" cy="40" r="4"/><circle cx="130" cy="40" r="4"/>
    <circle cx="70" cy="120" r="4"/><circle cx="170" cy="120" r="4"/><circle cx="240" cy="120" r="4"/>
    <circle cx="110" cy="200" r="4"/><circle cx="290" cy="200" r="4"/>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle">
    <text x="70" y="28">(1,0,0)</text><text x="130" y="28">(2,0,0)</text>
    <text x="70" y="108">(0,1,0)</text><text x="170" y="142">(2,2,0)</text><text x="240" y="108">(2,3,0)</text>
    <text x="110" y="188">(0,0,1)</text><text x="290" y="222">(2,3,2)</text>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13">
    <text x="10" y="45">P0</text><text x="10" y="125">P1</text><text x="10" y="205">P2</text>
  </g>
</svg>
<figcaption>Vector timestamps for the events in the code below. P1's first event (0,1,0) and P0's send (2,0,0) are concurrent: neither vector is below the other.</figcaption>
</figure>

```python
class VectorProcess:
    def __init__(self, pid, n):
        self.pid, self.clock = pid, [0] * n

    def event(self):
        self.clock[self.pid] += 1
        return tuple(self.clock)

    def receive(self, stamp):
        self.clock = [max(mine, theirs) for mine, theirs in zip(self.clock, stamp)]
        return self.event()


def happened_before(u, v):
    return all(x <= y for x, y in zip(u, v)) and u != v


def concurrent(u, v):
    return u != v and not happened_before(u, v) and not happened_before(v, u)


def test_vector_clocks_detect_concurrency_exactly():
    p0, p1, p2 = VectorProcess(0, 3), VectorProcess(1, 3), VectorProcess(2, 3)
    a = p0.event()
    m1 = p0.event()
    b = p1.event()
    r1 = p1.receive(m1)
    m2 = p1.event()
    c = p2.event()
    r2 = p2.receive(m2)
    assert (a, m1, b, r1, m2, c, r2) == (
        (1, 0, 0), (2, 0, 0), (0, 1, 0), (2, 2, 0), (2, 3, 0), (0, 0, 1), (2, 3, 2))
    assert happened_before(a, r2) and happened_before(b, r2)
    assert concurrent(b, m1)          # Lamport could not tell; vectors can
    assert concurrent(c, m2)
```

The practical use is **conflict detection** in replicated data. Dynamo-style stores attach a **version vector** (a vector clock with one entry per replica, not per client) to each value. When a write arrives, any stored version that happened before it is obsolete and can be dropped. A stored version that is concurrent with it is a genuine conflict: two clients changed the same data without seeing each other's change. The store keeps both as **siblings** and lets the application, or the next reader, merge them, instead of discarding one by timestamp as last-write-wins would.

```python
def surviving_versions(versions):
    """Drop every version that some other version supersedes. The rest are siblings."""
    return [(clock, value) for clock, value in versions
            if not any(happened_before(clock, other) for other, _ in versions)]


def test_concurrent_writes_are_kept_as_siblings():
    # Two clients both read the cart at version (1, 0) and write through different replicas.
    base = ((1, 0), ["milk"])
    via_r0 = ((2, 0), ["milk", "eggs"])
    via_r1 = ((1, 1), ["milk", "flour"])
    assert surviving_versions([base, via_r0, via_r1]) == [via_r0, via_r1]
    # A later write that has seen both (merged clock (2, 1), then a tick) replaces them.
    merged = ((3, 1), ["milk", "eggs", "flour"])
    assert surviving_versions([via_r0, via_r1, merged]) == [merged]
```

The cost is size: a vector has one entry per participant, which is why systems keep one entry per replica and prune old entries. Many systems that need conflict-free merging go one step further and use **CRDTs** (conflict-free replicated data types), data structures such as counters and sets whose merge operation is commutative, associative and idempotent, so replicas converge whatever order updates arrive in.

A third kind of clock is worth knowing by name. A **hybrid logical clock** (HLC) pairs the physical time with a Lamport-style counter. It stays close to wall-clock time, so it is meaningful to humans and to TTLs, while still respecting causality. CockroachDB and several other databases use one.

## Leader election

Many of the problems above disappear if one node is in charge. A **leader** can order all writes (so timestamps from different machines never need comparing), assign IDs, and coordinate the others. Leader-follower replication in [fundamentals](./fundamentals#leader-and-followers) is the everyday example.

The difficulty is replacing a leader that seems to have failed. The naive approach is: followers watch heartbeats, and when the leader goes quiet, the follower with the highest ID takes over (the **bully algorithm**). It fails in exactly the ways the previous sections predict:

- The failure detector can be wrong. The old leader was only paused, and when it resumes it still believes it is the leader. Now there are two: **split brain**. Both accept writes and the data diverges.
- A network partition can split the followers. Each side elects its own leader.
- The new leader may be missing writes the old leader had acknowledged, so acknowledged data is lost.

Electing a leader safely is therefore not a separate problem from agreement. "Who is the leader for this period" is a value that all nodes must agree on, despite crashes and lost messages, and that is the **consensus** problem.

## Consensus

In **consensus**, each node may propose a value and all nodes must decide on one. A correct algorithm guarantees:

- **Agreement**: no two nodes decide differently.
- **Validity**: the decided value was proposed by some node (the algorithm cannot invent an answer).
- **Integrity**: each node decides at most once.
- **Termination**: every node that does not crash eventually decides.

The first three are **safety** properties: nothing bad ever happens. Termination is a **liveness** property: something good eventually happens. Keep the distinction in mind, because the theory says you cannot have both unconditionally, and real algorithms choose which one to give up and when.

Deciding one value sounds narrow, but it is enough for almost everything. Decide the value for slot 1 of a log, then slot 2, then slot 3, and every node ends up with the same sequence of commands. Feed that sequence into the same deterministic program on every node and every node computes the same state. This is **state machine replication**, and it is how etcd, ZooKeeper, Consul, and the metadata layers of Kafka, CockroachDB and many other systems keep replicas identical. Leader election, distributed locks, unique ID assignment and atomic commit can all be built on it.

### Why consensus is hard: FLP

In 1985 Fischer, Lynch and Paterson proved that in a fully **asynchronous** system, no deterministic algorithm can guarantee consensus if even one node may crash. This is the **FLP impossibility** result.

The intuition is the ambiguity from the start of the chapter. Suppose the algorithm is waiting on node X. If X has crashed, the others must eventually decide without it, or they would wait forever and violate termination. But if X is merely slow, it may be holding the information that tips the decision one way, and deciding without it risks a disagreement. Since an asynchronous system gives no way to tell slow from dead, an adversarial schedule of message delays can always keep the algorithm in an undecided state, where the outcome could still go either way: each time it is about to decide, the one message that would settle it is delayed a little longer.

The proof does not say consensus is impossible in practice. It says the guarantee must be weakened somewhere. Practical algorithms make this choice:

- **Safety always.** No matter how messages are delayed, lost or reordered, and no matter how wrong the failure detector is, two nodes never decide differently.
- **Liveness only when the network behaves.** Progress needs a majority of nodes up and talking with bounded delays for long enough. That is the partially synchronous model, and in a healthy datacenter it holds almost all the time.

Raft and Paxos both work this way. Timeouts and randomness are used only to make progress, never to keep things safe.

### Majorities are what make it work

Both algorithms decide by **majority quorum**: a value is chosen once a majority of the $n$ nodes accept it. Any two majorities intersect in at least one node, so any later majority, including the one that elects a future leader, contains at least one node that knows what was chosen. That one overlapping node is how a decision outlives the leader who made it. It is the same arithmetic as the quorum rule in fundamentals, with $W = R = \lfloor n/2 \rfloor + 1$.

| Cluster size $n$ | Majority | Crashes tolerated |
|---|---|---|
| 3 | 2 | 1 |
| 4 | 3 | 1 |
| 5 | 3 | 2 |
| 7 | 4 | 3 |

Even sizes buy nothing: four nodes tolerate the same single failure as three, and need one more acknowledgment per write. Clusters are almost always 3 or 5 nodes. More nodes add fault tolerance but make every write wait for more replies.

## Raft

**Raft**, published by Diego Ongaro and John Ousterhout in 2014, was designed to be understandable. It solves the same problem as Multi-Paxos with the same fault tolerance, and it is the algorithm inside etcd, Consul, CockroachDB, TiKV and Kafka's KRaft controller. Raft splits consensus into three subproblems: electing a leader, replicating a log from the leader, and the rules that keep both safe.

### Roles

Every node is in one of three states.

<figure>
<svg viewBox="0 0 360 200" width="360" role="img" aria-label="Raft state machine. A node starts as follower. On election timeout it becomes candidate. A candidate with a majority of votes becomes leader. A candidate or leader that sees a higher term becomes follower.">
  <defs><marker id="ds-arr-roles" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="110" width="100" height="36" rx="16"/>
    <rect x="130" y="20" width="100" height="36" rx="16"/>
    <rect x="250" y="110" width="100" height="36" rx="16" fill="currentColor" fill-opacity="0.1"/>
    <path d="M50 110 L133 59" marker-end="url(#ds-arr-roles)"/>
    <path d="M165 57 L87 108" marker-end="url(#ds-arr-roles)"/>
    <path d="M225 57 L288 108" marker-end="url(#ds-arr-roles)"/>
    <path d="M250 136 L113 136" marker-end="url(#ds-arr-roles)"/>
    <path d="M60 190 L60 149" marker-end="url(#ds-arr-roles)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="60" y="133">Follower</text><text x="180" y="43">Candidate</text><text x="300" y="133">Leader</text>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="88" y="80" text-anchor="end">timeout</text>
    <text x="122" y="100">higher term</text>
    <text x="262" y="78">majority</text>
    <text x="181" y="156" text-anchor="middle">higher term</text>
    <text x="70" y="186">start</text>
  </g>
</svg>
<figcaption>Raft roles. A follower that hears nothing from a leader before its election timeout becomes a candidate. A candidate that wins a majority becomes leader. Any node that sees a message with a higher term becomes a follower. A candidate whose election times out starts another one in a new term.</figcaption>
</figure>

- A **follower** is passive. It answers requests from leaders and candidates.
- A **candidate** is trying to become leader.
- A **leader** handles all client requests and replicates its log to the followers.

### Terms

Time in Raft is divided into **terms**, numbered 1, 2, 3 and so on. Each term begins with an election, and at most one leader can win it. Some terms end with no winner (a split vote), and a new term begins.

The term is a logical clock, and it is Raft's answer to the unreliable failure detector:

- Every message carries the sender's term.
- A node that sees a higher term than its own adopts it immediately and becomes a follower.
- A node rejects any request that carries a lower term than its own.

So when a paused leader wakes up and sends messages from term 4 to a cluster that has moved on to term 5, those messages are rejected, and the reply tells it about term 5, so it steps down. A wrong suspicion causes an unnecessary election, which costs time, but it cannot produce two leaders that both get work done. The term is also persisted to disk, along with the node's vote, before the node answers any message, so a restart cannot make a node forget what it promised.

### Elections

Each follower has an **election timeout**, chosen at random from a range (the paper suggests 150 to 300 milliseconds). If it hears nothing from a leader within that time, it:

1. Increments its term and becomes a candidate.
2. Votes for itself.
3. Sends a `RequestVote` message to every other node, including the index and term of its last log entry.

A node grants its vote only if all of these hold:

- The candidate's term is at least the node's own term.
- The node has not already voted for someone else in this term. **One vote per term** means two candidates cannot both collect a majority in the same term, so there is at most one leader per term. This is **election safety**.
- The candidate's log is **at least as up to date** as the voter's: its last entry has a higher term, or the same last term and at least the same length. This rule is what keeps committed entries from being lost, as the safety section explains.

A candidate that collects votes from a majority becomes leader and immediately sends heartbeats to assert itself. If two candidates split the vote, both time out and try again in a new term. Because the timeouts are random, one of them usually times out first and wins the next round before the other even starts. Randomness here only affects liveness. Safety never depends on it.

### Log replication

The leader appends each client command to its log as a new entry tagged with the current term, then sends `AppendEntries` messages to the followers. The same message, with no entries, is the heartbeat.

The key mechanism is a **consistency check**. Each `AppendEntries` includes the index and term of the entry that immediately precedes the new ones (`prev_index` and `prev_term`). A follower accepts the new entries only if its own log has an entry at `prev_index` with term `prev_term`. If not, it refuses, and the leader backs up one entry and tries again, until it finds the point where the two logs agree. Then the follower deletes everything after that point and appends the leader's entries.

This gives the **log matching property**: if two logs have an entry with the same index and term, then the logs are identical in all entries up to that index. By induction, each accepted append extends a prefix that already matched. The practical result is that the leader never needs to compare whole logs. One `(index, term)` pair stands for the entire history before it.

<figure>
<svg viewBox="0 0 360 230" width="360" role="img" aria-label="Logs of five nodes, with the term of each entry. The leader, follower 1 and follower 2 hold entries 1 to 5 or 6, follower 3 is behind at entry 3, and follower 4 has two conflicting entries from term 2. A commit line is drawn after entry 5.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="80" y="40" width="34" height="28"/><rect x="114" y="40" width="34" height="28"/><rect x="148" y="40" width="34" height="28"/><rect x="182" y="40" width="34" height="28"/><rect x="216" y="40" width="34" height="28"/><rect x="250" y="40" width="34" height="28"/>
    <rect x="80" y="74" width="34" height="28"/><rect x="114" y="74" width="34" height="28"/><rect x="148" y="74" width="34" height="28"/><rect x="182" y="74" width="34" height="28"/><rect x="216" y="74" width="34" height="28"/><rect x="250" y="74" width="34" height="28"/>
    <rect x="80" y="108" width="34" height="28"/><rect x="114" y="108" width="34" height="28"/><rect x="148" y="108" width="34" height="28"/><rect x="182" y="108" width="34" height="28"/><rect x="216" y="108" width="34" height="28"/>
    <rect x="80" y="142" width="34" height="28"/><rect x="114" y="142" width="34" height="28"/><rect x="148" y="142" width="34" height="28"/>
    <rect x="80" y="176" width="34" height="28"/><rect x="114" y="176" width="34" height="28"/><rect x="148" y="176" width="34" height="28"/>
    <rect x="182" y="176" width="34" height="28" stroke-dasharray="4 3"/><rect x="216" y="176" width="34" height="28" stroke-dasharray="4 3"/>
    <path d="M250 32 L250 212" stroke-dasharray="6 4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="97" y="28">1</text><text x="131" y="28">2</text><text x="165" y="28">3</text><text x="199" y="28">4</text><text x="233" y="28">5</text><text x="267" y="28">6</text>
    <text x="250" y="226">commit index 5</text>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="97" y="59">1</text><text x="131" y="59">1</text><text x="165" y="59">2</text><text x="199" y="59">3</text><text x="233" y="59">3</text><text x="267" y="59">3</text>
    <text x="97" y="93">1</text><text x="131" y="93">1</text><text x="165" y="93">2</text><text x="199" y="93">3</text><text x="233" y="93">3</text><text x="267" y="93">3</text>
    <text x="97" y="127">1</text><text x="131" y="127">1</text><text x="165" y="127">2</text><text x="199" y="127">3</text><text x="233" y="127">3</text>
    <text x="97" y="161">1</text><text x="131" y="161">1</text><text x="165" y="161">2</text>
    <text x="97" y="195">1</text><text x="131" y="195">1</text><text x="165" y="195">2</text><text x="199" y="195">2</text><text x="233" y="195">2</text>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="8" y="28">index</text>
    <text x="8" y="59" font-weight="600">leader</text><text x="8" y="93">follower 1</text><text x="8" y="127">follower 2</text><text x="8" y="161">follower 3</text><text x="8" y="195">follower 4</text>
    <text x="290" y="161">behind</text><text x="290" y="195">conflict</text>
  </g>
</svg>
<figcaption>Logs during term 3. Each box shows the term in which the entry was created. Entry 5 is on the leader and two followers, a majority of five, so it is committed. Follower 3 is behind and will be filled in. Follower 4 holds two entries from a term 2 leader that never committed them; the consistency check fails at index 4, and they will be overwritten.</figcaption>
</figure>

### Commit rules

An entry is **committed** once the leader that created it has stored it on a majority of nodes. Committed means durable: Raft guarantees the entry will be in the log of every future leader, so it is safe to apply to the state machine and to answer the client. The leader tracks the highest committed index and includes it in every `AppendEntries`, so followers learn what they may apply.

There is one subtle restriction. **A leader only counts replicas to commit entries from its own current term.** Entries from earlier terms become committed indirectly, when a later entry from the current term commits on top of them (by log matching, everything before it is then on the same majority).

The reason is a scenario the Raft paper illustrates in its Figure 8. Suppose a leader of term 2 wrote an entry to a minority and crashed. A leader of term 3 wrote a different entry at the same index on one node and crashed. Now the term 2 leader returns, wins term 4, and copies its old term 2 entry to a majority. If it declared that entry committed by counting, the term 3 node could still win a later election (its last term, 3, beats 2) and overwrite the "committed" entry. Waiting until an entry of the current term reaches a majority closes the hole: once that happens, no node with the older conflicting entry can win an election, because a majority now has a log that is more up to date than its own.

### Why Raft is safe

The paper states five properties and proves that the rules above maintain them:

| Property | What it says | What enforces it |
|---|---|---|
| Election safety | At most one leader per term | One vote per node per term, majority needed |
| Leader append-only | A leader never overwrites or deletes its own entries | Only followers truncate |
| Log matching | Same index and term means identical prefixes | The consistency check on every append |
| Leader completeness | A committed entry is in the log of every later leader | The up-to-date vote rule plus majority overlap |
| State machine safety | No two nodes apply different commands at one index | Follows from the four above |

Leader completeness is the heart of it. An entry is committed on a majority. A future candidate needs votes from a majority. The two majorities share a node, and that node has the committed entry, so it refuses to vote for any candidate whose log is less up to date than its own. A candidate missing the entry therefore cannot win.

### A runnable simulation

The code below is a compact Raft with elections and log replication, run over a simulated network in which messages take 1 or 2 ticks, can be lost, and never cross a partition. It leaves out snapshots, membership changes and client deduplication, which the next subsection describes. It is split into parts so each can be read on its own. First, the state every node keeps:

```python
import random
from collections import defaultdict

FOLLOWER, CANDIDATE, LEADER = "follower", "candidate", "leader"
HEARTBEAT_EVERY = 3                # ticks between leader heartbeats
ELECTION_TIMEOUT = (10, 20)        # each node picks a random timeout in this range


class RaftState:
    def __init__(self, node_id, peers, cluster):
        self.id, self.peers, self.cluster = node_id, peers, cluster
        # Persistent state: survives a crash (real Raft writes it to disk before replying).
        self.term = 0
        self.voted_for = None
        self.log = []              # list of (term, command); log index i is self.log[i - 1]
        self.restart()

    def restart(self):
        # Volatile state: lost on a crash.
        self.state = FOLLOWER
        self.commit_index = 0
        self.applied = []          # the state machine: commands applied in log order
        self.votes = set()
        self.next_index, self.match_index = {}, {}
        self.reset_election_timer()

    def reset_election_timer(self):
        self.election_deadline = self.cluster.time + self.cluster.rng.randint(*ELECTION_TIMEOUT)

    def last_log(self):
        return len(self.log), (self.log[-1][0] if self.log else 0)

    def majority(self):
        return (len(self.peers) + 1) // 2 + 1

    def send(self, to, **msg):
        self.cluster.send(self.id, to, msg)

    def on_message(self, frm, m):
        if m["term"] > self.term:              # a higher term always wins
            self.term, self.voted_for, self.state = m["term"], None, FOLLOWER
        getattr(self, "on_" + m["type"])(frm, m)
```

Elections: the timer, `RequestVote`, and counting votes.

```python
class RaftElections:
    def on_tick(self):
        if self.state == LEADER:
            if self.cluster.time % HEARTBEAT_EVERY == 0:
                self.broadcast_append()
        elif self.cluster.time >= self.election_deadline:
            self.start_election()

    def start_election(self):
        self.term += 1
        self.state, self.voted_for, self.votes = CANDIDATE, self.id, {self.id}
        self.reset_election_timer()
        last_index, last_term = self.last_log()
        for p in self.peers:
            self.send(p, type="vote", term=self.term, last_index=last_index, last_term=last_term)

    def on_vote(self, frm, m):
        my_index, my_term = self.last_log()
        up_to_date = (m["last_term"], m["last_index"]) >= (my_term, my_index)
        grant = (m["term"] == self.term and self.voted_for in (None, frm) and up_to_date)
        if grant:
            self.voted_for = frm
            self.reset_election_timer()
        self.send(frm, type="vote_reply", term=self.term, granted=grant)

    def on_vote_reply(self, frm, m):
        if self.state == CANDIDATE and m["term"] == self.term and m["granted"]:
            self.votes.add(frm)
            if len(self.votes) >= self.majority():
                self.become_leader()

    def become_leader(self):
        self.state = LEADER
        self.cluster.record_leader(self.term, self.id)
        self.next_index = {p: len(self.log) + 1 for p in self.peers}
        self.match_index = {p: 0 for p in self.peers}
        self.broadcast_append()
```

Log replication: the consistency check on the follower, and the commit rule on the leader.

```python
class RaftReplication:
    def broadcast_append(self):
        for p in self.peers:
            prev = self.next_index[p] - 1
            self.send(p, type="append", term=self.term, prev_index=prev,
                      prev_term=self.log[prev - 1][0] if prev else 0,
                      entries=self.log[prev:], leader_commit=self.commit_index)

    def on_append(self, frm, m):
        if m["term"] < self.term:              # a stale leader: refuse, and tell it our term
            self.send(frm, type="append_reply", term=self.term, ok=False, match=0)
            return
        self.state = FOLLOWER                  # a valid leader exists for this term
        self.reset_election_timer()
        prev = m["prev_index"]
        if prev > len(self.log) or (prev and self.log[prev - 1][0] != m["prev_term"]):
            self.send(frm, type="append_reply", term=self.term, ok=False, match=0)
            return                             # consistency check failed
        for k, entry in enumerate(m["entries"]):
            i = prev + k + 1
            if i <= len(self.log) and self.log[i - 1][0] != entry[0]:
                del self.log[i - 1:]           # conflict: drop this entry and everything after
            if i > len(self.log):
                self.log.append(entry)
        match = prev + len(m["entries"])
        self.advance_commit(min(m["leader_commit"], match))
        self.send(frm, type="append_reply", term=self.term, ok=True, match=match)

    def on_append_reply(self, frm, m):
        if self.state != LEADER or m["term"] != self.term:
            return
        if not m["ok"]:
            self.next_index[frm] = max(1, self.next_index[frm] - 1)   # back up and retry
            return
        self.match_index[frm] = max(self.match_index[frm], m["match"])
        self.next_index[frm] = self.match_index[frm] + 1
        for n in range(len(self.log), self.commit_index, -1):
            replicas = 1 + sum(self.match_index[p] >= n for p in self.peers)
            if self.log[n - 1][0] == self.term and replicas >= self.majority():
                self.advance_commit(n)         # only current-term entries are counted
                break

    def advance_commit(self, index):
        while self.commit_index < index:
            self.commit_index += 1
            command = self.log[self.commit_index - 1][1]
            self.cluster.record_apply(self.commit_index, command)
            self.applied.append(command)

    def propose(self, command):
        if self.state != LEADER:
            return False
        self.log.append((self.term, command))
        return True


class RaftNode(RaftState, RaftElections, RaftReplication):
    pass
```

The simulated cluster. It delivers messages after a random delay, drops those that cross a partition or reach a crashed node, and records two safety facts as it runs: which node led each term, and which command each log index was applied with.

```python
class Cluster:
    def __init__(self, n=5, seed=0):
        self.rng, self.time = random.Random(seed), 0
        ids = list(range(n))
        self.nodes = {i: RaftNode(i, [p for p in ids if p != i], self) for i in ids}
        self.up = set(ids)
        self.cut = set()                     # pairs of nodes that cannot talk
        self.in_flight = []                  # (deliver_at, frm, to, msg)
        self.leaders_by_term = defaultdict(set)
        self.chosen = {}                     # log index -> command, across all nodes

    def send(self, frm, to, msg):
        self.in_flight.append((self.time + self.rng.randint(1, 2), frm, to, msg))

    def connected(self, a, b):
        return a in self.up and b in self.up and frozenset((a, b)) not in self.cut

    def tick(self):
        self.time += 1
        due = [x for x in self.in_flight if x[0] <= self.time]
        self.in_flight = [x for x in self.in_flight if x[0] > self.time]
        for _, frm, to, msg in due:
            if self.connected(frm, to):      # otherwise the message is lost
                self.nodes[to].on_message(frm, msg)
        for i in sorted(self.up):
            self.nodes[i].on_tick()

    def run(self, ticks):
        for _ in range(ticks):
            self.tick()

    def leader(self):
        live = [n for n in self.nodes.values() if n.id in self.up and n.state == LEADER]
        return max(live, key=lambda n: n.term) if live else None

    def crash(self, i):
        self.up.discard(i)

    def recover(self, i):
        self.up.add(i)
        self.nodes[i].restart()              # keeps term, vote and log; loses the rest

    def partition(self, group_a, group_b):
        self.cut = {frozenset((a, b)) for a in group_a for b in group_b}

    def heal(self):
        self.cut = set()

    def record_leader(self, term, node_id):
        self.leaders_by_term[term].add(node_id)

    def record_apply(self, index, command):
        assert self.chosen.setdefault(index, command) == command, "two commands at one index"
```

Now the experiments. The first is the happy path. The second crashes the leader. The third is the interesting one: the leader is cut off with one follower, accepts a command it can never commit, and the majority side moves on without it.

```python
def test_raft_elects_one_leader_and_replicates():
    c = Cluster(seed=1)
    c.run(60)
    leader = c.leader()
    assert leader is not None
    for cmd in ["x=1", "y=2", "x=3"]:
        assert leader.propose(cmd)
    c.run(30)
    assert all(n.applied == ["x=1", "y=2", "x=3"] for n in c.nodes.values())
    assert all(len(ids) == 1 for ids in c.leaders_by_term.values())   # election safety


def test_raft_survives_leader_crash_and_old_leader_catches_up():
    c = Cluster(seed=2)
    c.run(60)
    old = c.leader()
    old.propose("a")
    c.run(30)
    c.crash(old.id)
    c.run(60)
    new = c.leader()
    assert new is not None and new.id != old.id and new.term > old.term
    new.propose("b")
    c.run(30)
    c.recover(old.id)
    c.run(60)
    assert all(n.applied == ["a", "b"] for n in c.nodes.values())


def test_raft_minority_leader_cannot_commit_and_its_entry_is_overwritten():
    c = Cluster(seed=3)
    c.run(60)
    old = c.leader()
    others = [i for i in c.nodes if i != old.id]
    minority, majority = {old.id, others[0]}, set(others[1:])
    c.partition(minority, majority)
    old.propose("lost")                    # reaches at most 2 of 5 nodes
    c.run(80)
    assert old.commit_index == 0           # no majority, no commit, no reply to the client
    new = c.leader()
    assert new.id in majority and new.term > old.term
    new.propose("kept")
    c.run(30)
    c.heal()                               # the old leader sees term > its own and steps down
    c.run(80)
    c.leader().propose("after")
    c.run(40)
    for n in c.nodes.values():
        assert n.applied == ["kept", "after"]
        assert [cmd for _, cmd in n.log] == ["kept", "after"]   # "lost" was erased everywhere
    assert all(len(ids) == 1 for ids in c.leaders_by_term.values())
```

The last experiment is a randomized stress test: twenty runs, each with forty rounds of random crashes, recoveries and partitions while commands keep arriving. The bookkeeping in `record_apply` raises an error the moment two nodes apply different commands at the same index.

```python
def test_raft_random_faults_never_break_safety():
    for seed in range(20):
        c = Cluster(seed=seed)
        rng = random.Random(100 + seed)
        for step in range(40):
            c.run(15)
            leader = c.leader()
            if leader:
                leader.propose(f"cmd{step}")
            r = rng.random()
            if r < 0.25 and len(c.up) > 3:
                c.crash(rng.choice(sorted(c.up)))
            elif r < 0.5:
                ids = sorted(c.nodes)
                rng.shuffle(ids)
                c.partition(ids[:2], ids[2:])
            elif r < 0.7:
                c.heal()
            elif len(c.up) < 5:
                c.recover(rng.choice(sorted(set(c.nodes) - c.up)))
        assert all(len(ids) <= 1 for ids in c.leaders_by_term.values())
```

Two experiments worth running by hand. Delete `and up_to_date` from `on_vote`, and the randomized test soon fails: a node with a stale log wins an election and overwrites committed entries. Delete `self.voted_for in (None, frm) and`, and two leaders appear in one term. Each rule exists because a specific schedule of failures breaks the algorithm without it. (The current-term commit rule is harder to break by random testing, because it needs the precise sequence described above.)

### What production Raft adds

- **Persistence.** The term, the vote and the log must be on disk (with `fsync`) before a node replies. A node that forgets its vote after a restart could vote twice in one term.
- **Snapshots.** Logs cannot grow forever. Each node periodically saves its state machine to a snapshot and discards the log before it. A follower that is too far behind receives the snapshot (`InstallSnapshot`) and not the old entries.
- **Membership changes.** Adding or removing nodes while running must not create a moment where an old majority and a new majority can decide independently. Raft changes membership through a special log entry, either one server at a time or through a "joint consensus" configuration that needs majorities of both the old and new sets.
- **Client semantics.** If a leader crashes after committing a command but before replying, the client retries and the command could run twice. Clients attach a unique ID and sequence number to each command, and the state machine remembers the last one it applied per client, which is the [idempotency](#idempotency-keys-and-the-exactly-once-myth) idea inside the consensus layer.
- **Linearizable reads.** A leader cannot simply answer a read from its own state: it may have been deposed a moment ago without knowing. It must either confirm it is still leader by hearing from a majority before answering (the "read index" method, which etcd uses by default) or rely on a **leader lease**, which assumes bounded clock drift. Reading from a follower is cheaper and may be stale.

## Paxos, at the intuition level

**Paxos**, by Leslie Lamport, is the older and more general algorithm, and Raft's ideas map onto it closely. Single-decree Paxos chooses one value among nodes in three roles (one machine usually plays all three): **proposers** suggest values, **acceptors** vote, and **learners** find out what was chosen.

Every proposal carries a unique, increasing **proposal number**. The algorithm has two phases:

1. **Prepare.** A proposer picks a number $n$ and asks the acceptors: "promise to ignore any proposal numbered below $n$, and tell me the highest-numbered value you have already accepted, if any." An acceptor makes that promise only if it has not already promised a higher number.
2. **Accept.** If a majority promised, the proposer asks them to accept the pair $(n, v)$. Here is the key rule: if any of the promises reported an already accepted value, $v$ must be the value from the highest-numbered one. Only if none did may the proposer use its own value. An acceptor accepts unless it has since promised a higher number.

A value is **chosen** once a majority has accepted it. Why it cannot later change: a later proposer with a higher number must collect promises from a majority, that majority overlaps the one that accepted the chosen value, and the overlapping acceptor reports it. The proposer is then forced to propose the same value. Phase 1 is how a new proposer learns the past, which is the same job Raft's up-to-date vote rule does.

```python
class Acceptor:
    def __init__(self):
        self.promised = 0          # highest proposal number promised
        self.accepted = None       # (number, value) or None

    def prepare(self, n):
        if n > self.promised:
            self.promised = n
            return True, self.accepted
        return False, None

    def accept(self, n, value):
        if n >= self.promised:
            self.promised = n
            self.accepted = (n, value)
            return True
        return False


def propose(acceptors, n, value, reachable=None):
    """Run both phases with proposal number n against the reachable acceptors.
    Returns the value chosen, or None if this proposer failed to get a majority."""
    reachable = acceptors if reachable is None else reachable
    majority = len(acceptors) // 2 + 1
    promises = [acc for ok, acc in (a.prepare(n) for a in reachable) if ok]
    if len(promises) < majority:
        return None
    earlier = [acc for acc in promises if acc is not None]
    if earlier:
        value = max(earlier)[1]    # must adopt the highest-numbered value already accepted
    accepted = sum(a.accept(n, value) for a in reachable)
    return value if accepted >= majority else None


def test_paxos_later_proposer_adopts_the_chosen_value():
    acc = [Acceptor() for _ in range(5)]
    assert propose(acc, n=1, value="blue", reachable=acc[:3]) == "blue"   # chosen by 3 of 5
    # A second proposer with a higher number and a different wish reaches a different
    # majority. It overlaps the first majority in acceptor 2, learns "blue", and keeps it.
    assert propose(acc, n=2, value="red", reachable=acc[2:]) == "blue"
    assert all(a.accepted[1] == "blue" for a in acc)


def test_paxos_a_stale_proposer_is_rejected():
    acc = [Acceptor() for _ in range(3)]
    assert acc[0].prepare(5)[0] and acc[1].prepare(5)[0]     # proposer B promised n=5
    assert propose(acc, n=4, value="late") is None           # proposer A, n=4, loses
```

Two competing proposers can keep pre-empting each other with ever higher numbers and never finish, which is FLP showing up in practice. The fix is the same as in Raft: elect a **distinguished proposer** (a leader) and let only it propose. **Multi-Paxos** runs one Paxos instance per log slot, but a stable leader runs phase 1 once for all future slots and then needs only one round trip per command. At that point it looks very much like Raft, where the term plays the role of the proposal number and the election plays the role of phase 1. Raft's main simplification is that only a node with an up-to-date log can become leader, so log entries only ever flow from leader to followers.

Google's Chubby and Spanner use Paxos. ZooKeeper uses ZAB, a related atomic broadcast protocol. etcd and Consul use Raft.

## Consistency models: what clients are promised

Consensus is a mechanism. Clients care about the guarantee it provides. [Fundamentals](./fundamentals#consistency-models-cap-and-pacelc) gave the short table. Here are the precise definitions, because three of these terms are constantly confused.

### Linearizability

A system is **linearizable** if every operation appears to take effect atomically at some single instant between its start and its end, and those instants are consistent with real time. In other words, the system behaves as if there were one copy of the data and every operation hit it at one moment.

The real-time part is what gives it teeth. If a write finishes before a read starts, by any wall clock, the read must see that write or a later one. Once any client has seen a new value, no client may later see the old one.

Linearizability is a property of single objects (one key, one register) and has nothing to do with transactions. It is what you need for a lock, a leader lease, a unique username check, or any place where "the latest value" must mean the latest.

A linearizability checker for a single register can be written by brute force: try every order of the operations that respects real time, and see whether one of them explains every value read.

```python
from itertools import permutations


def is_linearizable(history, initial=0):
    """history: list of (start, end, op, value) on one register, op is 'w' or 'r'.
    Tries every order that respects real time: if a ends before b starts, a goes first."""
    for order in permutations(history):
        pos = {op: i for i, op in enumerate(order)}
        if any(a[1] < b[0] and pos[a] > pos[b] for a in history for b in history):
            continue                           # violates real-time order
        value, ok = initial, True
        for _, _, kind, v in order:
            if kind == "w":
                value = v
            elif v != value:
                ok = False
                break
        if ok:
            return True
    return False


def test_stale_read_after_a_completed_write_is_not_linearizable():
    write = (0, 2, "w", 1)
    assert is_linearizable([write, (1, 3, "r", 0)])      # overlaps the write: old value is fine
    assert is_linearizable([write, (1, 3, "r", 1)])      # or the new one
    assert not is_linearizable([write, (3, 4, "r", 0)])  # starts after the write ended
    # Once any reader has seen the new value, a later reader may not see the old one.
    assert not is_linearizable([(0, 10, "w", 1), (1, 2, "r", 1), (3, 4, "r", 0)])
```

Real checkers such as Jepsen's Knossos use the same definition with much cleverer search, since the number of orders grows factorially.

### Serializability

**Serializability** is about **transactions**: groups of reads and writes over many objects. A schedule of concurrent transactions is serializable if its result equals the result of running the same transactions one at a time in *some* order. It is the I in ACID, and the [SQL chapter](./sql-in-practice#isolation-levels) shows what goes wrong below it.

Serializability says nothing about real time. The serial order may put a transaction "in the past". A read-only transaction served from a replica that is an hour stale is perfectly serializable: it is ordered before everything that happened in the last hour.

### The two together, and the weaker models

| Model | Scope | Guarantee |
|---|---|---|
| Linearizable | Single object | One copy, real-time order |
| Serializable | Multi-object transactions | Equivalent to some serial order, no real-time promise |
| Strict serializable | Multi-object transactions | Serializable, and the serial order respects real time |
| Sequential | Single object | One global order consistent with each client's own order, not with real time |
| Causal | Any operations | Everyone sees causally related operations in causal order; concurrent ones may differ |
| Eventual | Any operations | If writes stop, replicas converge |

**Strict serializability** is what people intuitively expect from a database: transactions behave as if run one at a time, in the order they actually happened. Spanner provides it and calls it external consistency. **Causal consistency** is notable because it is the strongest model that can stay available during a network partition: it never requires waiting for a distant replica, only for the causal past, which the local replica already has. Vector clocks are the tool for tracking it.

Linearizability is costly for the reason PACELC names: every operation that must see the latest value has to coordinate with a majority, and during a partition the minority side must refuse to serve, as the Raft simulation's isolated leader did. Systems that do not need it choose weaker models for lower latency and higher availability.

## Two-phase commit

Consensus makes several replicas of the *same* data agree. A different problem arises when one transaction touches *different* data on different nodes: an order is written in one database shard and the payment in another, and both must happen or neither. This is **atomic commit**, and the classic protocol is **two-phase commit** (2PC).

One node acts as **coordinator**:

1. **Prepare phase.** The coordinator asks every participant, "can you commit?" A participant that answers yes must first make its changes durable and hold its locks, because a yes is a promise: it gives up the right to abort on its own.
2. **Commit phase.** If every participant voted yes, the coordinator writes "commit" to its own log (this write is the moment the transaction is decided) and tells everyone to commit. If any voted no or timed out, it decides abort.

<figure>
<svg viewBox="0 0 360 250" width="360" role="img" aria-label="Two-phase commit. The coordinator sends prepare to two participants, both reply yes, the coordinator writes its decision to its log, then sends commit. A bracket marks the window after the votes where a coordinator crash leaves participants blocked.">
  <defs><marker id="ds-arr-2pc" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M60 40 L60 240" stroke-dasharray="3 3"/><path d="M200 40 L200 240" stroke-dasharray="3 3"/><path d="M310 40 L310 240" stroke-dasharray="3 3"/>
    <path d="M60 50 L197 68" marker-end="url(#ds-arr-2pc)"/>
    <path d="M60 62 L307 86" marker-end="url(#ds-arr-2pc)"/>
    <path d="M200 98 L63 114" marker-end="url(#ds-arr-2pc)"/>
    <path d="M310 106 L63 128" marker-end="url(#ds-arr-2pc)"/>
    <rect x="20" y="138" width="80" height="26" fill="currentColor" fill-opacity="0.1"/>
    <path d="M60 178 L197 196" marker-end="url(#ds-arr-2pc)"/>
    <path d="M60 190 L307 214" marker-end="url(#ds-arr-2pc)"/>
    <path d="M335 100 L345 100 L345 180 L335 180"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="60" y="30">coordinator</text><text x="200" y="30">orders</text><text x="310" y="30">payments</text>
    <text x="128" y="50">prepare</text>
    <text x="128" y="96">yes</text>
    <text x="60" y="156">log: commit</text>
    <text x="128" y="178">commit</text>
    <text x="255" y="146">both prepared,</text>
    <text x="255" y="162">locks held</text>
  </g>
</svg>
<figcaption>Two-phase commit. The bracket marks the danger window: after voting yes and before hearing the decision, a participant can neither commit nor abort on its own.</figcaption>
</figure>

The protocol is correct, but it has a famous weakness. Suppose the coordinator crashes after the participants vote yes and before they hear the decision. A participant in this **in-doubt** state cannot commit, because the decision might have been abort (perhaps another participant voted no). It cannot abort either, because the decision might have been commit and other participants may already have committed. It must wait, holding its locks, until the coordinator comes back. **2PC is a blocking protocol.**

```python
class Participant:
    def __init__(self, name, will_vote_yes=True):
        self.name, self.will_vote_yes = name, will_vote_yes
        self.state = "working"           # working -> prepared -> committed / aborted

    def prepare(self):
        self.state = "prepared" if self.will_vote_yes else "aborted"
        return self.will_vote_yes

    def finish(self, decision):
        self.state = decision


def two_phase_commit(participants, coordinator_log, crash_after_votes=False):
    votes = [p.prepare() for p in participants]           # phase 1
    decision = "committed" if all(votes) else "aborted"
    coordinator_log.append(decision)                       # the decision point
    if crash_after_votes:
        return None                                        # coordinator dies here
    for p in participants:                                 # phase 2
        p.finish(decision)
    return decision


def test_two_phase_commit_blocks_when_the_coordinator_dies():
    ps = [Participant("orders"), Participant("payments"), Participant("stock")]
    assert two_phase_commit(ps, []) == "committed"
    assert all(p.state == "committed" for p in ps)

    ps = [Participant("orders"), Participant("payments", will_vote_yes=False)]
    assert two_phase_commit(ps, []) == "aborted"

    log = []
    ps = [Participant("orders"), Participant("payments")]
    two_phase_commit(ps, log, crash_after_votes=True)
    # Both voted yes and are stuck: they may not commit (the decision might be abort,
    # if some vote never arrived) and may not abort (it might be commit). They wait,
    # holding their locks, until the coordinator recovers and reads its log.
    assert [p.state for p in ps] == ["prepared", "prepared"]
    for p in ps:
        p.finish(log[-1])                                  # coordinator back: resend decision
    assert [p.state for p in ps] == ["committed", "committed"]
```

While they wait, every other transaction that needs the locked rows waits too, so one dead coordinator can stall a large part of a system. **Three-phase commit** adds a round to avoid blocking, but it relies on bounded network delays and is unsafe under partitions, so it is rarely used.

The robust fix is to stop the coordinator from being a single machine. If the coordinator's decision is written through consensus to a replicated log, a new coordinator can read the decision and finish the protocol. Spanner does exactly this: each participant in 2PC is itself a Paxos-replicated group, so no single crash leaves the transaction in doubt. Databases that support cross-database transactions through the XA standard use plain 2PC, and operators of such systems learn to watch for in-doubt transactions.

2PC is also slow even when nothing fails: two round trips, forced log writes on every participant, and locks held across the network for the whole time. Across independent services owned by different teams, it is usually a poor fit, which is what sagas are for.

## Sagas and compensations

A **saga**, a term from a 1987 paper by Hector Garcia-Molina and Kenneth Salem, replaces one long distributed transaction with a sequence of local transactions, each committed on its own. For every step there is a **compensating action** that semantically undoes it. If step $k$ fails, the saga runs the compensations for steps $k-1$ down to 1.

Booking a trip: reserve a flight, then a hotel, then a car. If the car fails, cancel the hotel, then cancel the flight.

```python
def run_saga(steps):
    """steps: list of (name, action, compensation). Actions raise to signal failure.
    On failure, run the compensations of completed steps in reverse order."""
    done = []
    for name, action, compensate in steps:
        try:
            action()
        except Exception:
            for _, _, undo in reversed(done):
                undo()
            return f"failed at {name}, compensated"
        done.append((name, action, compensate))
    return "completed"


def test_saga_compensates_completed_steps_in_reverse():
    events = []

    def step(name, fail=False):
        def action():
            if fail:
                raise RuntimeError(name)
            events.append(f"do {name}")
        return (name, action, lambda: events.append(f"undo {name}"))

    trip = [step("flight"), step("hotel"), step("car", fail=True)]
    assert run_saga(trip) == "failed at car, compensated"
    assert events == ["do flight", "do hotel", "undo hotel", "undo flight"]
```

What a saga gives up, and how real systems cope:

- **No isolation.** Between steps, other transactions see the intermediate state: the flight is booked while the hotel is not. Designs counter this with **semantic locks** (mark a record `PENDING` so others treat it carefully), by ordering steps so the ones most likely to fail run first, and by making updates commutative where possible.
- **Compensation is not rollback.** Some actions cannot be undone. A sent email can only be followed by an apology email. A refund is a new transaction, not the deletion of the charge, and it may itself have fees. Each compensation has to be designed as a business operation.
- **Every step and every compensation must be idempotent and retryable**, because the saga coordinator can crash mid-way and replay. Once a saga has passed its point of no return, compensations are no longer an option, and the remaining steps must be retried until they succeed.

Sagas come in two styles. In **orchestration**, a coordinator service (often a durable workflow engine) drives the steps and records progress in its own database. In **choreography**, each service reacts to the previous service's events with no central coordinator. Orchestration is easier to follow and debug. Choreography has fewer moving parts until there are many steps, at which point nobody can say what the overall flow is.

## Idempotency keys and the exactly-once myth

[Fundamentals](./fundamentals#idempotency) introduced idempotency keys. Here is the detail that makes them work, and why "exactly once" is a statement about effects, not about delivery.

**Exactly-once delivery is impossible** over an unreliable network. Go back to the opening figure: when an acknowledgment is lost, the sender must choose between resending (risking a duplicate) and not resending (risking a loss). No protocol removes that choice. What systems can provide is **exactly-once effect**: messages are delivered at least once, and the receiver makes duplicates harmless.

The precise requirement is that **recording "I have processed message X" and applying the effect of X must be atomic.** If the dedup record and the effect are written separately, a crash between them recreates the problem. Put both in one database transaction:

```python
import sqlite3


class Crash(Exception):
    pass


def make_ledger():
    db = sqlite3.connect(":memory:", isolation_level=None)
    db.executescript("""
        CREATE TABLE balance (account TEXT PRIMARY KEY, cents INTEGER);
        CREATE TABLE processed (message_id TEXT PRIMARY KEY);
        INSERT INTO balance VALUES ('alice', 0);
    """)
    return db


def handle_naive(db, msg, crash_before_ack=False):
    db.execute("UPDATE balance SET cents = cents + ? WHERE account = 'alice'", (msg["cents"],))
    if crash_before_ack:
        raise Crash()                       # the broker never hears the ack, so it redelivers


def handle_dedup(db, msg, crash_before_ack=False):
    db.execute("BEGIN")
    try:
        db.execute("INSERT INTO processed VALUES (?)", (msg["id"],))
    except sqlite3.IntegrityError:          # seen before: do nothing, just ack again
        db.execute("ROLLBACK")
        return
    db.execute("UPDATE balance SET cents = cents + ? WHERE account = 'alice'", (msg["cents"],))
    db.execute("COMMIT")                    # effect and dedup record commit together
    if crash_before_ack:
        raise Crash()


def deliver_at_least_once(handler, db, msg):
    try:
        handler(db, msg, crash_before_ack=True)    # first delivery: worker dies before acking
    except Crash:
        pass
    handler(db, msg)                               # redelivery


def test_dedup_in_the_same_transaction_gives_effectively_once():
    msg = {"id": "deposit-7f3a", "cents": 500}
    naive, dedup = make_ledger(), make_ledger()
    deliver_at_least_once(handle_naive, naive, msg)
    deliver_at_least_once(handle_dedup, dedup, msg)
    assert naive.execute("SELECT cents FROM balance").fetchone() == (1000,)   # paid twice
    assert dedup.execute("SELECT cents FROM balance").fetchone() == (500,)
```

The details that production idempotency keys need:

- **Who makes the key.** The client, before the first attempt, so every retry carries the same key. A key generated by the server on each request deduplicates nothing.
- **Same key, different request.** Store a hash of the request with the key. A retry whose body differs is a client bug and should be rejected, not silently answered with the first result.
- **Concurrent duplicates.** Two copies of a request can arrive at once. The unique constraint on the key decides which one proceeds. The other should wait or get a "request in progress" response, not run in parallel.
- **Return the stored response.** A retry should get the same answer as the original, including the same error.
- **Expiry.** Keys are kept for a bounded period, such as a day, which bounds the storage and defines how late a retry may arrive.
- **Side effects outside the database.** If processing must also publish an event or call another service, write the outgoing message to an **outbox** table in the same transaction, and have a separate relay publish it at least once. The receiver deduplicates in turn. This **transactional outbox** pattern is how exactly-once effect is chained across services.

Kafka's "exactly-once semantics" is this pattern built into the broker. An **idempotent producer** gets a producer ID and numbers its messages per partition, so the broker discards a resent duplicate. **Transactions** let a consumer that reads from Kafka and writes back to Kafka commit its output messages and its input offsets atomically. The guarantee covers effects inside Kafka. An external side effect, such as charging a card, still needs its own idempotency.

## Leases and fencing tokens

Sometimes exactly one node must do something: be the leader, own a shard, write a file. The usual tool is a **lease**, a lock that expires. A node acquires a lease for, say, 10 seconds and must renew it before it expires. If the node dies, the lease runs out and someone else can take over without waiting forever.

Leases are safe only if the holder stops acting once its lease expires, and it cannot always know that it has. The classic failure:

1. Client 1 acquires the lease.
2. Client 1 pauses: a long garbage collection, a virtual machine migration, the process swapped out. Pauses of many seconds happen in practice.
3. The lease expires. Client 2 acquires it and writes to storage.
4. Client 1 resumes. From its point of view no time has passed. It still believes it holds the lease, and it writes too, overwriting client 2's work.

Checking the lease immediately before writing does not help, because the pause can happen between the check and the write. The fix has to be on the side of the resource being protected. A **fencing token** is a number that the lock service increases with every grant. Every write to the storage carries the token, and the storage rejects any token lower than the highest it has seen.

<figure>
<svg viewBox="0 0 360 230" width="360" role="img" aria-label="Client 1 gets lease with token 33 and pauses. Its lease expires. Client 2 gets token 34 and writes. Client 1 wakes and writes with token 33, which storage rejects.">
  <defs><marker id="ds-arr-fence" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M80 50 L350 50"/><path d="M80 110 L350 110"/><path d="M80 190 L350 190"/>
    <rect x="110" y="40" width="160" height="20" fill="currentColor" fill-opacity="0.12"/>
    <path d="M175 30 L175 200" stroke-dasharray="5 4"/>
    <path d="M220 110 L220 187" marker-end="url(#ds-arr-fence)"/>
    <path d="M290 50 L290 187" marker-end="url(#ds-arr-fence)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="8" y="54">client 1</text><text x="8" y="114">client 2</text><text x="8" y="194">storage</text>
    <text x="84" y="34">token 33</text>
    <text x="190" y="76">paused</text>
    <text x="178" y="24">lease 33 expires</text>
    <text x="196" y="100">token 34</text>
    <text x="224" y="150">write(34)</text>
    <text x="224" y="166">ok</text>
    <text x="296" y="150">write(33)</text>
    <text x="296" y="166">rejected</text>
    <text x="10" y="218">storage keeps the highest token seen: 34</text>
  </g>
</svg>
<figcaption>Fencing. The lock service hands out increasing tokens. Storage refuses a write whose token is older than one it has already accepted, so a holder that slept through its lease cannot do damage.</figcaption>
</figure>

```python
class LockService:
    """Grants a lease with an expiry and a token that grows with every grant."""

    def __init__(self, lease_seconds):
        self.lease_seconds, self.token, self.holder, self.expires = lease_seconds, 0, None, 0

    def acquire(self, client, now):
        if self.holder is not None and now < self.expires:
            return None
        self.token += 1
        self.holder, self.expires = client, now + self.lease_seconds
        return self.token


class Storage:
    def __init__(self, check_tokens):
        self.check_tokens, self.highest_token, self.data = check_tokens, 0, []

    def write(self, token, value):
        if self.check_tokens and token < self.highest_token:
            return False                         # fenced off: a newer holder exists
        self.highest_token = max(self.highest_token, token)
        self.data.append(value)
        return True


def paused_client_scenario(storage):
    locks = LockService(lease_seconds=10)
    t1 = locks.acquire("client1", now=0)       # client1 gets the lease...
    # ...and freezes in a 15 s garbage-collection pause. Its lease expires at 10.
    t2 = locks.acquire("client2", now=12)
    storage.write(t2, "client2's write")
    storage.write(t1, "client1's stale write")  # client1 wakes up, still believes it holds the lock
    return t1, t2


def test_fencing_tokens_stop_a_paused_lock_holder():
    unsafe = Storage(check_tokens=False)
    paused_client_scenario(unsafe)
    assert unsafe.data == ["client2's write", "client1's stale write"]    # corrupted

    safe = Storage(check_tokens=True)
    t1, t2 = paused_client_scenario(safe)
    assert (t1, t2) == (1, 2)
    assert safe.data == ["client2's write"]
```

This is the same idea as Raft's term, applied at the edge of the system. A Raft follower rejects messages from an old term. The storage rejects writes from an old token. In both cases, an actor that does not know it has been replaced is stopped by the first party that does know.

Fencing needs a lock service that produces a strictly increasing number with each grant, which a consensus system provides for free: ZooKeeper's transaction ID (`zxid`) or a node's version, or etcd's revision number. It also needs the protected resource to check the token, which means the resource must support a conditional write. Many do: a database row with a version column, an object store with conditional puts, a Raft-backed key-value store with compare-and-swap.

## Distributed locks, and why Redlock is debated

A **distributed lock** is a lease used for mutual exclusion across machines. Before building one, ask why you need it, because the answer decides the design:

- **Efficiency.** The lock only prevents duplicate work, such as two workers generating the same report. If it fails now and then, some work is done twice. A single Redis instance with `SET key value NX PX 30000` (set if absent, with a 30 second expiry) is a fine lock for this.
- **Correctness.** The lock prevents corruption, such as two writers interleaving updates to one file. If it fails, data is damaged. This needs a lock built on consensus, plus fencing at the resource.

**Redlock** is an algorithm proposed by Salvatore Sanfilippo (antirez), the author of Redis, for a lock that survives the failure of individual Redis nodes. The client tries to acquire the same key with a random value and an expiry on $N$ independent Redis masters (typically five). It holds the lock if it succeeds on a majority and the whole acquisition took less than the expiry time. The time left on the lock is the expiry minus the time spent acquiring it, minus an allowance for clock drift.

In 2016 Martin Kleppmann published a critique, and antirez replied. The disagreement is instructive because both sides are reasoning carefully.

Kleppmann's argument:

- Redlock produces **no fencing token**. Its random values are unique but not ordered, so a resource cannot tell an old holder from a new one.
- Its safety depends on **timing assumptions**: bounded network delay, bounded process pauses and bounded clock error. A client can pause after acquiring the lock and wake after it expired, as in the fencing example. A Redis node whose clock jumps forward can expire a key early and grant it to a second client.
- So it is heavier than needed for efficiency locks, and not safe enough for correctness locks. For correctness, use ZooKeeper or etcd with fencing tokens.

antirez's reply:

- If the protected resource can check tokens, it can do a check-and-set with the random value instead, and in any case a system with a linearizable resource barely needs a lock.
- Redlock does not need synchronized clocks, only clocks that advance at roughly the right rate. With monotonic time and a check of elapsed time after acquisition, network delay during acquisition cannot make an expired lock look valid.
- He agreed that implementations should use monotonic clocks and that clock jumps must be prevented by configuration.

The practical consensus that came out of the debate:

1. Decide whether the lock is for efficiency or correctness.
2. For efficiency, use the simplest thing that works.
3. For correctness, no lock based on leases and timeouts alone is safe against process pauses. The protected resource must take part, by checking a fencing token or by doing its own compare-and-swap. Given that, get the token from a consensus system where it is strictly increasing.

A lock does not make a non-atomic operation atomic across machines. It narrows the window. Fencing closes it.

## Where real systems use these ideas

### etcd and ZooKeeper: coordination services

Most systems do not implement consensus themselves. They delegate the small amount of data that must be agreed on (who is leader, which node owns which shard, the current configuration) to a **coordination service**, a small replicated store built on consensus. The two most common are etcd and ZooKeeper.

**etcd** is a key-value store replicated with Raft, typically on 3 or 5 nodes. Kubernetes keeps all of its cluster state in etcd. The features that make it a coordination service:

- **Revisions.** A 64-bit cluster-wide counter increases on every modification, and every key records the revision that last changed it. It is a logical clock for the whole store, and a ready-made fencing token.
- **Leases.** A key can be attached to a lease with a time to live, which the client keeps alive. If the client dies, the lease expires and its keys are deleted. That is how liveness is tracked.
- **Watches.** A client can subscribe to changes on a key or prefix from a given revision, so it learns about a leadership change without polling.
- **Transactions.** Compare-and-swap on one or more keys: "create this key only if it does not exist", which is the primitive for elections and locks.

**ZooKeeper** stores a tree of small nodes (**znodes**) and replicates it with ZAB, its own atomic broadcast protocol. Writes go through the leader and are linearizable. Reads are served by whichever server the client is connected to, so they can be slightly stale unless the client calls `sync` first. Two special node types make the coordination recipes possible:

- An **ephemeral** znode is deleted automatically when the session of the client that created it ends. A live process is represented by the existence of its node.
- A **sequential** znode gets a monotonically increasing number appended to its name by the server.

The standard lock and election recipe combines them. Every contender creates an ephemeral sequential node under `/election`. The one with the lowest number is the leader. Each other contender watches only the node just below its own, so when a node disappears exactly one waiter wakes up and checks whether it is now the lowest. Watching only the predecessor avoids the **herd effect** of waking every waiter on every change.

### Spanner and TrueTime

Google's **Spanner** is a globally distributed SQL database that offers strict serializability (external consistency) across datacenters. Data is split into ranges, each replicated by its own Paxos group. Transactions that span ranges use two-phase commit, with each participant being a Paxos group, so a coordinator failure does not leave the transaction in doubt.

The unusual part is time. Spanner gives each transaction a timestamp and wants timestamp order to agree with real-time order: if transaction 1 commits before transaction 2 starts, 1 must get the smaller timestamp. With skewed clocks, a naive scheme gets this wrong, as last-write-wins did earlier.

**TrueTime** is Google's clock API, backed by GPS receivers and atomic clocks in every datacenter. It does not return a time. It returns an interval $[\text{earliest}, \text{latest}]$ that is guaranteed to contain the true time. The width of the interval, $2\varepsilon$, is the current uncertainty, and the Spanner paper reports $\varepsilon$ is usually a few milliseconds.

Spanner then uses **commit wait**: it chooses the commit timestamp $s = \text{latest}$ at commit time, and before reporting the commit, waits until TrueTime's $\text{earliest}$ is past $s$. When the wait ends, the true time is certainly later than $s$. Any transaction that starts afterwards will read a $\text{latest}$ that is at least the true time, so it chooses a larger timestamp. The cost is about $2\varepsilon$ of added latency per write, which is why shrinking clock uncertainty is worth atomic clocks.

```python
EPSILON = 0.004                                  # assumed clock uncertainty, seconds
STEP = 0.0001


def tt_now(true_time, error):
    """A clock reading off by `error` (never more than EPSILON), reported as an interval."""
    reading = true_time + error
    return (reading - EPSILON, reading + EPSILON)


def commit(true_start, error):
    """Pick timestamp s = latest possible now, then wait until s has surely passed."""
    s = tt_now(true_start, error)[1]
    t = true_start
    while tt_now(t, error)[0] <= s:              # commit wait: until earliest > s
        t += STEP
    return s, t                                  # timestamp, true time the commit returns


def test_commit_wait_orders_transactions_by_real_time():
    rng = random.Random(0)
    for _ in range(200):
        start, error = rng.uniform(0, 1), rng.uniform(-EPSILON, EPSILON)
        s1, done1 = commit(start, error)
        assert 2 * EPSILON - STEP <= done1 - start <= 2 * EPSILON + 2 * STEP  # the wait is 2 epsilon
        # A second transaction starts after the first returned, on a machine whose
        # clock errs as far in the slow direction as allowed.
        s2, _ = commit(done1 + 1e-6, error=-EPSILON)
        assert s2 > s1
```

Databases without atomic clocks borrow the idea in weaker forms. CockroachDB, for example, uses hybrid logical clocks with a configured maximum clock offset and handles reads that fall inside the uncertainty window by restarting them at a later timestamp.

### Kafka

Apache Kafka is a replicated log, and nearly every idea in this chapter appears in it.

- **Replication.** Each partition has a leader and followers. The followers that are fully caught up form the **in-sync replica set** (ISR). A producer that sets `acks=all` gets an acknowledgment only when every member of the ISR has the message, and the setting `min.insync.replicas` refuses writes when too few replicas are in sync. That pair is a tunable quorum.
- **Leader election and fencing.** When a partition leader fails, the controller picks a new leader from the ISR and bumps the partition's **leader epoch**, Kafka's term. Requests carrying an old epoch are rejected, which fences a deposed leader exactly as Raft's term does.
- **Consensus for metadata.** The controller's own state, such as which broker leads which partition, used to live in ZooKeeper. In **KRaft** mode it lives in a Raft-replicated metadata log among controller nodes. Kafka 4.0, released in March 2025, was the first major release to run entirely without ZooKeeper.
- **Exactly-once.** As described above, idempotent producers and transactions give exactly-once effect for read-process-write pipelines within Kafka.

Checkpoints and transactional sinks in stream processors are in [Batch and stream processing](./batch-and-stream-processing#what-exactly-once-really-means).

## Common traps

- **Treating a timeout as proof of death.** It only means "no answer yet". Design so that a wrongly suspected node cannot do harm when it comes back.
- **Ordering events by wall-clock timestamps from different machines.** Clocks skew and jump. Use a single leader, logical clocks, or bounded-uncertainty time.
- **Measuring durations with the time-of-day clock.** Use the monotonic clock. Wall time can go backward.
- **Running consensus on an even number of nodes.** Four nodes tolerate one failure, the same as three, and every write waits for more replies.
- **Counting old-term entries toward commit in Raft.** Only current-term entries are committed by counting; earlier ones commit underneath them.
- **Reading from a Raft leader without confirming leadership.** A deposed leader serves stale data. Use read index or a lease, or accept that the read is not linearizable.
- **Confusing linearizability with serializability.** One is about single objects and real time; the other is about transactions and some serial order. Strict serializability is both.
- **Believing exactly-once delivery exists.** Build exactly-once effect: at-least-once delivery plus a dedup record written atomically with the effect.
- **Writing the dedup record and the effect in separate steps.** A crash between them reintroduces duplicates or losses.
- **Assuming a saga's compensations restore the old state.** They perform new actions. Design them, make them idempotent, and remember other transactions saw the intermediate state.
- **Protecting a correctness-critical resource with a lease and no fencing.** Any process pause longer than the lease breaks mutual exclusion.
- **Using 2PC across services without planning for in-doubt transactions.** A coordinator crash leaves locks held until it recovers.

## Explain it simply

Imagine running a company where everyone works from home, the only way to communicate is by letters, letters sometimes get lost or arrive late, and nobody's watch agrees with anybody else's.

If you write to a colleague and hear nothing, you cannot tell whether your letter was lost, their reply was lost, or they are just slow. So you set a deadline and act when it passes, knowing you might be wrong. You stop trusting the times written on letters, and instead number your letters and note which letters each one replied to; that tells you what could have caused what. To make decisions, you agree that nothing counts until more than half the staff have signed it, because any two majorities share at least one person who remembers what was decided. You appoint a manager to propose decisions, and every manager gets a new, higher term number, so letters from a manager who was replaced while on holiday are recognized and ignored. When a job needs several departments, you either have one person collect everyone's "ready" and then say "go" (two-phase commit, which stalls if that person disappears), or you let each department act and plan an undo for each step (a saga). And when you hand someone the key to the storeroom, you number the keys, and the storeroom refuses any key older than the newest it has seen.

## Practice questions

1. A client sends a payment request and its timeout fires. List the three things that could have happened, and say what the client must do so that retrying is safe.
2. Why does a cluster of $2f + 1$ nodes tolerate $f$ crash failures when deciding by majority? Why does a fourth node in a three-node cluster not improve fault tolerance?
3. Node A's clock is 300 ms ahead of node B's. A writes `x = 1`, and 100 ms later (in real time) B writes `x = 2`. Under last-write-wins, which value survives, and why?
4. Process P sends a message to Q. Before receiving it, Q performs a local event $e$. Give Lamport timestamps that are consistent with the rules, and explain why $L(\text{send}) < L(e)$ or the reverse tells you nothing about causality here.
5. Two replicas hold versions of a key with vector clocks (3, 1, 0) and (2, 2, 0). Which happened first, or are they concurrent? What should the store do with them? What about (3, 1, 0) and (3, 2, 1)?
6. State the FLP result informally. If consensus is impossible in an asynchronous system, how do Raft and Paxos work in practice?
7. In Raft, a follower with an empty log times out and asks for votes. Why will a node that holds committed entries refuse to vote for it? Which property does this protect?
8. A Raft leader of term 4 finds that an entry from term 2 is now stored on a majority. Why may it not mark that entry committed by counting replicas, and when does the entry become committed?
9. Give a history of operations on one register that is serializable but not linearizable, and name a model that rules it out.
10. In two-phase commit, why can a participant that voted yes not decide on its own when the coordinator disappears? How does Spanner avoid this problem?
11. A message consumer updates a balance and then records the message ID in a separate table, in a separate transaction. Describe the failure this allows and the fix.
12. A service holds a 10 second lease from a lock service and checks that the lease is still valid immediately before every write. Show how it can still corrupt data, and what a fencing token changes.

::: details Answers
1. The request was lost (nothing happened), the request was processed and the response was lost (the payment happened), or the server is slow (it may still happen). The client must send the same idempotency key on every retry, and the server must store the key atomically with the effect and return the stored result for a repeat, so that a retry of a request that succeeded does not charge twice.
2. A majority of $2f + 1$ is $f + 1$, which is still available after $f$ crashes, and any two majorities overlap in at least one node, so decisions are never lost. With 4 nodes a majority is 3, so only one crash is tolerated, the same as with 3 nodes, while every operation needs one more reply.
3. `x = 1` survives. A's timestamp is (its real time + 300 ms), which is larger than B's timestamp (A's real time + 100 ms). The later write by B is silently discarded.
4. For example, P's send gets $L = 1$, Q's local event $e$ gets $L = 1$, and the receive gets $\max(1, 1) + 1 = 2$. Ties are broken by process ID, so one of send and $e$ is ordered first, but the two are concurrent: neither happened before the other. Lamport timestamps only guarantee that causally ordered events have increasing stamps. They cannot reveal concurrency.
5. (3, 1, 0) and (2, 2, 0) are concurrent: the first is larger in position 0, the second in position 1. The store must keep both as siblings and let the application or the next writer merge them. (3, 1, 0) happened before (3, 2, 1), because it is less than or equal in every position, so the older version can be discarded.
6. In an asynchronous system where even one process may crash, no deterministic algorithm guarantees that all correct processes eventually agree, because a crashed process cannot be told apart from a slow one. Raft and Paxos never violate safety (agreement) under any timing, and use timeouts and randomization to make progress during periods when the network is well behaved (partial synchrony). Under sustained bad timing they may stall but never disagree.
7. The vote rule requires the candidate's log to be at least as up to date as the voter's (higher last term, or equal last term and at least equal length). Committed entries are on a majority, and any winning candidate needs votes from a majority, so at least one voter has the committed entries and refuses. This protects leader completeness: every leader has every committed entry.
8. Because a node holding a conflicting entry from term 3 at that index could still win a later election (its last term, 3, is higher than 2) and overwrite it. The term 2 entry becomes committed when the term 4 leader replicates an entry of its own term to a majority after it. By log matching, the term 2 entry is then on that majority too, and no node with the conflicting entry can win.
9. A write `x = 1` completes, and afterwards a read on a lagging replica returns `x = 0`. Ordering the read before the write gives a valid serial order, so it is serializable, but the read started after the write finished in real time, so it is not linearizable. Strict serializability (or linearizability, for this single object) rules it out.
10. Having voted yes, it has promised to commit if the coordinator decides so, but it does not know the decision. Another participant may have voted no (so the outcome is abort) or everyone may have voted yes and others may already have committed. Either unilateral choice could contradict the real decision, so it waits. Spanner makes the coordinator and the participants Paxos-replicated groups, so the decision is stored on a majority of replicas and a new leader can complete the protocol.
11. A crash after the balance update and before the dedup record is written means the message is redelivered and applied again: a double credit. The fix is to insert the message ID and update the balance in one transaction, with a unique constraint on the ID, so either both happen or neither does.
12. The process checks the lease, then pauses (for example a long garbage collection) for more than the remaining lease time. Meanwhile another client acquires the lease and writes. The first process resumes and writes, believing the check it already made still holds. With a fencing token, each lease grant has a larger number, the second client's write raises the storage's highest seen token, and the first client's write carries the older token, so the storage rejects it.
:::

## Further reading

- Martin Kleppmann, [Distributed Systems lecture notes](https://www.cl.cam.ac.uk/teaching/2122/ConcDisSys/dist-sys-notes.pdf) (University of Cambridge, free PDF). A compact course covering system models, clocks, logical time, Raft, two-phase commit, linearizability and Spanner. The best free companion to this chapter.
- Diego Ongaro and John Ousterhout, [In Search of an Understandable Consensus Algorithm (extended version)](https://raft.github.io/raft.pdf). The Raft paper, including the five safety properties and the Figure 8 commit scenario. The [Raft website](https://raft.github.io/) has a visualization and a list of implementations.
- Leslie Lamport, [Time, Clocks, and the Ordering of Events in a Distributed System](https://lamport.azurewebsites.net/pubs/time-clocks.pdf) (1978). Happens-before and logical clocks, from the source.
- Leslie Lamport, [Paxos Made Simple](https://lamport.azurewebsites.net/pubs/paxos-simple.pdf) (2001). The two-phase Paxos argument in a few pages.
- Michael Fischer, Nancy Lynch and Michael Paterson, [Impossibility of Distributed Consensus with One Faulty Process](https://groups.csail.mit.edu/tds/papers/Lynch/jacm85.pdf) (Journal of the ACM, 1985). The FLP result.
- Hector Garcia-Molina and Kenneth Salem, [Sagas](https://www.cs.cornell.edu/andru/cs711/2002fa/reading/sagas.pdf) (1987). The original description of sagas and compensating transactions.
- James Corbett et al., [Spanner: Google's Globally-Distributed Database](https://research.google/pubs/spanner-googles-globally-distributed-database-2/) (OSDI 2012). TrueTime, commit wait, and 2PC over Paxos groups.
- Martin Kleppmann, [How to do distributed locking](https://martin.kleppmann.com/2016/02/08/how-to-do-distributed-locking.html), and Salvatore Sanfilippo, [Is Redlock safe?](http://antirez.com/news/101). The two sides of the Redlock debate; read both.
- [Jepsen: consistency models](https://jepsen.io/consistency). A map of consistency models with a page for each, from the project that tests real databases against their claims.
- [etcd API guide](https://etcd.io/docs/v3.5/learning/api/). Revisions, leases, watches and transactions as a coordination service exposes them.
- [Apache Kafka 4.0 release announcement](https://kafka.apache.org/blog/2025/03/18/apache-kafka-4.0.0-release-announcement/). The move to KRaft and away from ZooKeeper.
- [MIT 6.5840 (formerly 6.824) Distributed Systems](https://pdos.csail.mit.edu/6.824/). Course materials and labs, including implementing Raft yourself, which is the best way to learn it.
