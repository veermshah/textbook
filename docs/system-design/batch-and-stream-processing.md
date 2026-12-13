---
title: "Batch and stream processing"
description: "How batch and stream systems build derived data: MapReduce, Spark, joins and skew, windows and watermarks, checkpoints, exactly-once, Lambda and Kappa."
seoTitle: "Batch vs stream processing: MapReduce, Spark, watermarks"
---

# Batch and stream processing

**Batch processing** runs a program over a fixed, finished set of input and produces an output. **Stream processing** runs a program over input that never ends and keeps its output up to date as events arrive. Both exist for the same reason: to turn the raw record of what happened into the indexes, aggregates, caches and tables that the rest of a system reads.

## Where this fits

[System design fundamentals](./fundamentals#message-queues-and-streams) introduced queues and logs as a way to decouple services. [Distributed systems](./distributed-systems) explained how a replicated log such as [Kafka](./distributed-systems#kafka) stays consistent, and why "exactly once" is a statement about effects ([idempotency keys and the exactly-once myth](./distributed-systems#idempotency-keys-and-the-exactly-once-myth)). [Storage engines](./storage-engines) covered how one node stores data, including the [column stores](./storage-engines#column-stores-and-analytics) that analytics queries read. This chapter is about the machinery in between: the jobs that read events or tables at one end and write search indexes, dashboards, recommendation features and warehouse tables at the other.

The course notes for [CS 6350: Big Data](../coursework/cs-6350-big-data) introduce HDFS, MapReduce, Spark's API and the vocabulary of streaming at study-guide level. This chapter does not repeat the API tour. It opens the engines: what a shuffle physically does, how joins are executed and why skew breaks them, what a watermark is and what it costs, how a streaming job survives a crash without counting anything twice, and how to choose between batch, microbatch and streaming.

The order:

1. Why derived data exists, and bounded versus unbounded input.
2. Batch: MapReduce, then the dataflow engines (Spark) that replaced it, then joins and skew.
3. Streams: logs, change data capture and event sourcing.
4. Time: event time, windows, watermarks, lateness and triggers.
5. Stream joins.
6. State, checkpoints and what exactly-once really means.
7. Backpressure.
8. Lambda versus Kappa, and a decision table.

## Systems of record and derived data

Every fact in a system should have one authoritative home. That home is the **system of record**: the orders table, the ledger, the log of user events. When two copies disagree, the system of record is right by definition.

Almost everything else is **derived data**: something computed from the system of record that could be deleted and rebuilt. A search index is derived from documents. A cache is derived from a database. A "revenue by country by day" table is derived from orders. A recommendation model is derived from clicks. Derived data is redundant on purpose. The same facts are laid out again in a shape that makes one kind of read fast.

The distinction is about how data flows, not about which product stores it. It gives you a rule that removes a whole class of bugs: **writes go to the system of record, and derived views are updated only by a process that reads the system of record.** Application code that writes to the database and then separately writes to the search index (a "dual write") will eventually leave them inconsistent, because one write can fail or two requests can interleave differently at the two stores. A pipeline that derives the index from the database's own ordered history cannot disagree with it for long.

Batch and stream processing are the two families of machinery for "a process that reads the system of record and maintains derived views". If the derivation is a pure function of its input, three good things follow:

- **Rebuild.** A bug in the derivation is fixed by correcting the code and running it again. The input was never modified, so nothing is lost.
- **Evolve.** A new view (a new index, a new feature for a model) is one more job over the same input.
- **Reason.** The output is defined by the input and the code, not by the history of which machine did what when.

### Bounded and unbounded input

The useful line between batch and stream is not speed. It is whether the input has an end.

| | Batch | Stream |
|---|---|---|
| Input | Bounded: a known, finished set | Unbounded: more always arrives |
| The job | Starts, reads everything, finishes | Runs forever |
| "Done" | Well defined: end of input | Never; results are provisional or per window |
| Main measure | Throughput: records per hour | Latency: delay from event to result |
| On failure | Run the task again | Restore state and replay recent input |

A batch job can do things a streaming job cannot: sort all of its input, look at the last record before deciding what to do with the first, or scan a table twice. A streaming job must produce answers while knowing that more data is coming, some of it about the past. Most of the difficulty in the second half of this chapter comes from that one fact.

In practice the same data is often both. Yesterday's events are a bounded file. The same events as they happen are a stream. A batch job is then a streaming job whose input happened to stop, and several modern engines are built on that idea.

## MapReduce

MapReduce, published by Google in 2004 and reimplemented as Hadoop, was the first widely used system for running one computation across thousands of unreliable machines. Few new pipelines are written against it today, but every later engine keeps its central mechanism, the **shuffle**, so it is worth understanding exactly.

The input is a set of large files in a distributed file system (see [HDFS](../coursework/cs-6350-big-data#hdfs-storing-files-across-machines)), cut into **splits** of roughly one file block each. The programmer supplies two functions:

- `map(record)` emits zero or more `(key, value)` pairs.
- `reduce(key, values)` receives one key with every value that any mapper emitted for it, and emits output.

The framework's job is to make the second function's contract true: **all values for a key arrive at one place, together.** That is the shuffle.

### The shuffle: partition, sort, merge

Say there are $M$ map tasks and $R$ reduce tasks.

1. **Partition.** Each map task routes every pair it emits to one of $R$ buckets, chosen by `hash(key) mod R`. Every map task uses the same hash function, so a given key lands in the same bucket number on every machine. This is the same idea as [hash partitioning](./fundamentals#partitioning-and-sharding) in a database.
2. **Sort.** Each map task sorts each bucket by key and writes it to its local disk as a sorted run. When a bucket is too big for memory, it is sorted in memory-sized chunks that are spilled to disk and then merged: an external merge sort, the disk-based form of the merge sort in [Sorting](../dsa/sorting).
3. **Fetch and merge.** Reduce task $r$ downloads bucket $r$ from all $M$ map tasks. It now has $M$ sorted runs. A $k$-way merge with a [heap](../dsa/heaps) turns them into one sorted stream without ever holding them all in memory.
4. **Reduce.** In a sorted stream, equal keys are adjacent. The reducer walks the stream, hands each run of equal keys to `reduce`, and writes the results to the distributed file system.

<figure>
<svg viewBox="0 0 360 236" width="360" role="img" aria-label="Two map tasks each write two sorted buckets to local disk: bucket 0 for keys a and c, bucket 1 for keys b and d. Reduce task 0 fetches bucket 0 from both map tasks and merges them; reduce task 1 does the same with bucket 1.">
  <defs><marker id="bs-arr-shuffle" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="6" y="44" width="62" height="40" rx="4"/>
    <rect x="6" y="150" width="62" height="40" rx="4"/>
    <rect x="100" y="34" width="92" height="26" fill="currentColor" fill-opacity="0.08"/>
    <rect x="100" y="68" width="92" height="26"/>
    <rect x="100" y="140" width="92" height="26" fill="currentColor" fill-opacity="0.08"/>
    <rect x="100" y="174" width="92" height="26"/>
    <rect x="256" y="44" width="98" height="44" rx="4" fill="currentColor" fill-opacity="0.08"/>
    <rect x="256" y="150" width="98" height="44" rx="4"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1" marker-end="url(#bs-arr-shuffle)">
    <path d="M68 58 L98 48"/><path d="M68 70 L98 80"/>
    <path d="M68 164 L98 154"/><path d="M68 176 L98 186"/>
    <path d="M192 47 L254 60"/><path d="M192 153 L254 76"/>
    <path d="M192 81 L254 164"/><path d="M192 187 L254 178"/>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle">
    <text x="146" y="52">a:1 a:1 c:1</text>
    <text x="146" y="86">b:1</text>
    <text x="146" y="158">c:1</text>
    <text x="146" y="192">b:1 d:1</text>
    <text x="305" y="80">a:2 c:2</text>
    <text x="305" y="186">b:2 d:1</text>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="37" y="68">map 1</text>
    <text x="37" y="174">map 2</text>
    <text x="305" y="62">reduce 0</text>
    <text x="305" y="168">reduce 1</text>
    <text x="37" y="16">map</text>
    <text x="146" y="16">partition + sort</text>
    <text x="305" y="16">merge + reduce</text>
    <text x="146" y="222">local disk</text>
    <text x="224" y="222">network</text>
  </g>
</svg>
<figcaption>The shuffle for a word count with two map tasks and two reduce tasks. Each map task splits its output into one bucket per reducer (here bucket 0 holds keys a and c) and sorts each bucket. Each reducer fetches its bucket from every map task and merges the sorted runs, so equal keys arrive next to each other.</figcaption>
</figure>

The code below is that algorithm on one machine, with lists standing in for files. [CS 6350](../coursework/cs-6350-big-data#mapreduce) has a shorter model that groups with a dictionary; this one keeps the partition, sort and merge steps separate because they are what a real cluster does.

```python
import bisect
import heapq
import random
import zlib
from collections import Counter, defaultdict
from itertools import groupby


def stable_hash(key):
    """Same answer on every machine and every run. Python's built-in hash() of a str is not."""
    return zlib.crc32(repr(key).encode())


def run_map_task(split, mapper, num_reducers):
    """One map task. Returns num_reducers sorted runs: the files it leaves on its local disk."""
    buckets = [[] for _ in range(num_reducers)]
    for record in split:
        for key, value in mapper(record):
            buckets[stable_hash(key) % num_reducers].append((key, value))     # partition
    return [sorted(bucket, key=lambda kv: kv[0]) for bucket in buckets]       # sort


def run_reduce_task(sorted_runs, reducer):
    """One reduce task. Merges its bucket from every map task, then reduces each key group."""
    merged = heapq.merge(*sorted_runs, key=lambda kv: kv[0])                  # k-way merge
    return [(key, reducer(key, [value for _, value in group]))
            for key, group in groupby(merged, key=lambda kv: kv[0])]


def mapreduce(splits, mapper, reducer, num_reducers=2):
    map_outputs = [run_map_task(split, mapper, num_reducers) for split in splits]
    return [run_reduce_task([output[r] for output in map_outputs], reducer)
            for r in range(num_reducers)]


def word_mapper(line):
    return [(word, 1) for word in line.split()]


def sum_reducer(key, values):
    return sum(values)


WORD_SPLITS = [["the cat saw the dog", "a dog barked"], ["the end", "a cat a dog"], ["dog dog dog"]]


def test_mapreduce_word_count():
    output_files = mapreduce(WORD_SPLITS, word_mapper, sum_reducer, num_reducers=3)
    truth = Counter(word for split in WORD_SPLITS for line in split for word in line.split())
    assert dict(pair for part in output_files for pair in part) == truth
    assert sum(len(part) for part in output_files) == len(truth)       # each key is in exactly one output file
    for part in output_files:
        assert part == sorted(part)                                    # and each file is sorted by key
```

Costs, for $n$ emitted pairs: partitioning is $O(n)$, the map-side sorts are $O(n \log n)$ in total, and each reducer's merge is $O(n_r \log M)$ for its $n_r$ pairs. The sort is not decoration. It is what lets a reducer group a bucket far larger than its memory using only sequential I/O.

### Fault tolerance by re-running tasks

A job on a thousand machines for an hour should expect to lose some. MapReduce handles this with one idea: **a task is a deterministic function of immutable input, so a failed task can be thrown away and run again.**

- A map task reads a split that never changes. If its machine dies, the coordinator starts the same task on another machine and gets the same buckets.
- Map output lives on the mapper's local disk. So if a machine dies after its map task finished but before every reducer fetched from it, the map task must be re-run too. Reduce output lives in the replicated file system, so a finished reduce task never needs re-running.
- A task writes to a temporary file and renames it into place only on success. Readers therefore see all of a task's output or none of it. The output of a half-finished attempt is simply never visible.
- Because re-running is safe, the framework can also run a **backup copy** of a slow task on another machine and take whichever finishes first. This "speculative execution" is how it tolerates machines that are slow, not dead.

```python
def mapreduce_on_flaky_cluster(splits, mapper, reducer, num_reducers, failure_rate, rng):
    """Every task attempt may die. A dead attempt leaves nothing visible; the task is simply run again."""
    attempts = 0

    def run_until_success(task):
        nonlocal attempts
        while True:
            attempts += 1
            result = task()                      # the attempt does its work in a private temp location...
            if rng.random() >= failure_rate:
                return result                    # ...and it is published only if the attempt survives

    map_outputs = [run_until_success(lambda s=split: run_map_task(s, mapper, num_reducers))
                   for split in splits]
    output = [run_until_success(lambda r=r: run_reduce_task([m[r] for m in map_outputs], reducer))
              for r in range(num_reducers)]
    return output, attempts


def test_reexecution_gives_the_same_answer():
    clean = mapreduce(WORD_SPLITS, word_mapper, sum_reducer, num_reducers=3)
    flaky, attempts = mapreduce_on_flaky_cluster(WORD_SPLITS, word_mapper, sum_reducer, 3,
                                                 failure_rate=0.4, rng=random.Random(7))
    assert flaky == clean
    assert attempts > len(WORD_SPLITS) + 3       # some of the 6 tasks really were run more than once
```

The guarantee depends on determinism. A mapper that draws random numbers, reads the clock, or iterates over a hash table in memory order can emit different pairs on a second attempt. If one reducer already consumed the first attempt's output and another consumes the second's, the job's result corresponds to no single run. The same goes for side effects: a mapper that sends an email sends it again on retry. Tasks must be pure functions that communicate only through the framework's files.

### Why materializing every step is slow

Real pipelines are rarely one job. A recommendation pipeline might be fifty MapReduce jobs chained together, each reading the previous one's output. In plain MapReduce the only way to pass data between jobs is a file in the distributed file system, which costs more than it first appears:

- **Replication of data nobody keeps.** The file system writes each block to three machines for durability. Intermediate output is deleted when the pipeline ends, so most of that I/O protected nothing of value.
- **No pipelining.** Job 2 cannot start until job 1 has finished completely, even if its first records were ready in the first second. One slow task at the end of job 1 delays everything downstream.
- **Sorting whether needed or not.** Every shuffle sorts, even when the next step only needs grouping, or nothing at all.
- **Redundant map phases.** A job that only needs to regroup the previous job's output still runs a map phase that reads every record back off disk just to hand it to the shuffle.
- **Iteration multiplies all of it.** An algorithm that makes 20 passes over the same data (gradient descent, PageRank) reads the input from disk 20 times and writes 20 intermediate results.

## Dataflow engines: Spark and its relatives

Spark, Flink and similar systems keep the shuffle and drop the rigid shape around it. The whole pipeline is one job, described as a **directed acyclic graph** (DAG) of operators. Data flows along the edges, and the engine decides how. [CS 6350](../coursework/cs-6350-big-data#spark) covers Spark's API (RDDs, DataFrames, transformations and actions). Here is what the engine does with a program written in it.

### Lazy evaluation and the plan

Calling `map` or `filter` on a Spark dataset computes nothing. It adds a node to a graph. Only an **action** that needs a result (`count`, `collect`, a write) makes the engine look at the whole graph, plan it and run it. Because it sees the entire pipeline before doing any work, it can avoid reading columns that are never used, apply filters before joins, and choose a join algorithm from the sizes of the inputs.

### Narrow and wide dependencies, and stages

Each dataset in the graph is split into partitions. The key question about an operator is how its output partitions depend on its input partitions.

- **Narrow dependency.** Each output partition is computed from one input partition (`map`, `filter`, `flatMap`). Nothing moves between machines.
- **Wide dependency.** An output partition needs records from many input partitions, because records with equal keys must meet (`groupByKey`, `reduceByKey`, `join`, `sort`). This needs a shuffle.

The planner cuts the graph at every wide dependency. Each piece between cuts is a **stage**. Inside a stage, all the narrow operators are fused: one task reads one input partition and pushes each record through the whole chain of functions before touching the next record. No intermediate dataset is ever stored. A chain of ten maps and filters costs one pass, not ten.

So the number of shuffles in a job is the number of stage boundaries, and it is the main thing to look at in a query plan. Everything else is cheap by comparison.

### Lineage-based recovery

Spark does not replicate intermediate data. Each dataset remembers its **lineage**: which parent datasets and which function produced it. If a machine dies and takes some partitions with it, the engine recomputes exactly those partitions from their parents.

How expensive that is depends on the dependency type, which is the real reason the narrow and wide distinction matters:

- A lost partition behind **narrow** dependencies needs one input partition, re-read and pushed through the chain again.
- A lost partition after a **wide** dependency needs every partition of the parent, unless the shuffle's output files survived. Spark writes shuffle output to local disk for exactly this reason: a failed downstream task can re-fetch it without re-running the upstream stage. If the machine holding those files died, the upstream stage is re-run for the missing pieces.

The model below is small enough to read in full and shows all three behaviors: laziness, stages, and the two recovery costs.

```python
class SourceDataset:
    def __init__(self, partitions):
        self.partitions, self.num_partitions, self.reads = partitions, len(partitions), []

    def compute(self, i):
        self.reads.append(i)                       # record which input partitions were actually read
        return list(self.partitions[i])

    def stages(self):
        return 1


class NarrowDataset:
    """Output partition i depends only on parent partition i (map, filter, flatMap)."""

    def __init__(self, parent, fn):
        self.parent, self.fn, self.num_partitions = parent, fn, parent.num_partitions

    def compute(self, i):
        return [out for record in self.parent.compute(i) for out in self.fn(record)]

    def stages(self):
        return self.parent.stages()                # fused into the parent's stage


class WideDataset:
    """Output partition i needs records from every parent partition (group by key)."""

    def __init__(self, parent, num_partitions):
        self.parent, self.num_partitions = parent, num_partitions
        self.shuffle_files = None                  # written once by the upstream stage

    def compute(self, i):
        if self.shuffle_files is None:             # run the upstream stage: every parent partition
            self.shuffle_files = [[] for _ in range(self.num_partitions)]
            for p in range(self.parent.num_partitions):
                for key, value in self.parent.compute(p):
                    self.shuffle_files[stable_hash(key) % self.num_partitions].append((key, value))
        groups = defaultdict(list)
        for key, value in self.shuffle_files[i]:
            groups[key].append(value)
        return sorted(groups.items())

    def stages(self):
        return self.parent.stages() + 1            # a shuffle is a stage boundary


def test_lineage_and_stages():
    source = SourceDataset([["a b", "a"], ["b c"], ["c c a"], ["d"]])
    pairs = NarrowDataset(source, lambda line: [(word, 1) for word in line.split()])
    upper = NarrowDataset(pairs, lambda kv: [(kv[0].upper(), kv[1])])
    grouped = WideDataset(upper, num_partitions=2)
    counts = NarrowDataset(grouped, lambda kv: [(kv[0], sum(kv[1]))])

    assert source.reads == []                      # lazy: building the graph read nothing
    assert counts.stages() == 2                    # one shuffle, so two stages

    result = dict(pair for i in range(counts.num_partitions) for pair in counts.compute(i))
    assert result == {"A": 3, "B": 2, "C": 3, "D": 1}
    assert sorted(source.reads) == [0, 1, 2, 3]    # each input partition read once, despite two reduce tasks

    source.reads.clear()                           # lose partition 2 of `upper`: narrow lineage
    upper.compute(2)
    assert source.reads == [2]                     # only one input partition is needed

    counts.compute(0)                              # lose a result partition; shuffle files survived
    assert source.reads == [2]                     # nothing upstream is re-read

    grouped.shuffle_files = None                   # the machine holding the shuffle files died
    counts.compute(0)
    assert sorted(source.reads) == [0, 1, 2, 2, 3]   # the whole upstream stage runs again
```

Lineage recovery has the same precondition as MapReduce retries: operators must be deterministic. It also has a cost that grows with the length of the lineage, so long iterative jobs periodically **checkpoint** a dataset to durable storage and cut the lineage there.

### Why this beats MapReduce

The speedup is often summarized as "Spark is in memory". That is only part of it, and it hides the real reasons:

- **Only the shuffles materialize anything**, and shuffle data goes to local disk or memory, not to a replicated file system. Fused narrow operators pass records as function calls.
- **Sorting happens only where an operator needs it.** Grouping can use a hash table.
- **One planner sees the whole job.** It can reorder and combine steps, and it knows which partitions are needed downstream.
- **Reused data can be cached.** An iterative algorithm keeps its training set in memory across passes instead of re-reading it.
- **Long-lived worker processes.** Executors stay up for the whole job, where classic Hadoop paid process start-up for each task.

The price is more exposure to memory pressure (a stage that does not fit must spill, and tuning that is a real operational skill) and recovery that is recomputation, not a file read.

## Joins in batch

A join brings together records from two datasets that share a key: each order with its customer, each click with the ad that was shown. On one machine, a database picks a join algorithm from its statistics (see [SQL in practice](./sql-in-practice)). In a cluster the same three algorithms exist, and the choice is mostly about **how many records must cross the network**.

The reference implementation compares every pair. It is $O(nm)$ and useless at scale, but it is obviously correct, so everything else is tested against it.

```python
def nested_loop_join(left, right):
    """Reference: every (key, a) in left with every (key, b) in right. O(n * m)."""
    return sorted((key, a, b) for key, a in left for other, b in right if key == other)
```

### Sort-merge join

Shuffle both datasets with the same partitioner, so that matching keys land in the same partition number on both sides. Within each partition, sort both sides by key and walk them with two pointers. When the keys match, emit the cross product of the two runs of equal keys.

This is what MapReduce's shuffle gives you for free (the mapper tags each record with its source, and the reducer sees both sides of a key together). It is also Spark's default for joining two large tables, because it degrades gracefully: sorted runs can spill to disk, so neither side has to fit in memory.

```python
def sort_merge_join(left, right):
    """O(n log n + m log m + output). Needs only sequential passes once both sides are sorted."""
    left, right = sorted(left), sorted(right)
    out, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        if left[i][0] < right[j][0]:
            i += 1
        elif left[i][0] > right[j][0]:
            j += 1
        else:
            key, i_end, j_end = left[i][0], i, j
            while i_end < len(left) and left[i_end][0] == key:
                i_end += 1
            while j_end < len(right) and right[j_end][0] == key:
                j_end += 1
            out.extend((key, a, b) for _, a in left[i:i_end] for _, b in right[j:j_end])
            i, j = i_end, j_end
    return sorted(out)
```

### Broadcast hash join

If one side is small (a table of 200 countries, 50,000 products), do not shuffle anything. Send a full copy of the small table to every worker, build an in-memory hash table from it there, and let each worker probe it with the records of the large table that it already holds. The large table never moves. The join becomes a narrow operation.

The condition is strict: the small side must fit in the memory of every worker, with room to spare. Spark does this automatically when it estimates one side to be under a configurable threshold (10 MB by default), and a wrong estimate in either direction is a common cause of slow or failing joins.

```python
def hash_join(left, right):
    """Build a hash table on `right`, probe it with `left`. O(n + m + output); `right` must fit in memory."""
    table = defaultdict(list)
    for key, b in right:
        table[key].append(b)
    return [(key, a, b) for key, a in left for b in table.get(key, ())]


def broadcast_hash_join(large_partitions, small):
    """Each partition of the large side joins against its own full copy of the small side. No shuffle."""
    return sorted(row for partition in large_partitions for row in hash_join(partition, small))
```

### Partitioned hash join

When both sides are large, partition both by `hash(key) mod P`, exactly as a shuffle does. Matching keys can now only be in the same partition number, so the join is $P$ independent small joins. If each partition's smaller side fits in memory, use a hash join inside each one and skip the sort.

If the two datasets are *already* partitioned the same way on the join key (because an earlier step shuffled them, or because they were written to storage that way), the partitioning step can be skipped entirely. Laying out tables so that frequent joins need no shuffle is one of the highest-value optimizations in a warehouse.

```python
def partition_by_key(records, num_partitions):
    parts = [[] for _ in range(num_partitions)]
    for record in records:
        parts[stable_hash(record[0]) % num_partitions].append(record)
    return parts


def partitioned_hash_join(left, right, num_partitions):
    """Returns the joined rows and the load (input records) each of the partitions had to handle."""
    left_parts = partition_by_key(left, num_partitions)
    right_parts = partition_by_key(right, num_partitions)
    rows = [row for p in range(num_partitions) for row in hash_join(left_parts[p], right_parts[p])]
    loads = [len(a) + len(b) for a, b in zip(left_parts, right_parts)]
    return sorted(rows), loads


def make_join_inputs(rng, num_orders=400, num_users=40, hot_share=0.0):
    users = [(user, f"name{user}") for user in range(num_users)]
    orders = [(0 if rng.random() < hot_share else rng.randrange(num_users), order_id)
              for order_id in range(num_orders)]
    return orders, users


def test_all_joins_agree_with_nested_loop():
    orders, users = make_join_inputs(random.Random(1))
    users = users[:30] + [(7, "second account")]         # some keys unmatched, one key duplicated
    truth = nested_loop_join(orders, users)
    assert 0 < len(truth) != len(orders)
    assert sort_merge_join(orders, users) == truth
    assert sorted(hash_join(orders, users)) == truth
    assert broadcast_hash_join(partition_by_key(orders, 5), users) == truth
    assert partitioned_hash_join(orders, users, 8)[0] == truth
```

| Join | Network cost | Memory need | Use when |
|---|---|---|---|
| Broadcast hash | Small side, copied to every worker | Small side fits on each worker | One side is small |
| Partitioned hash | Both sides shuffled | One side of each partition fits | Both large, keys spread evenly |
| Sort-merge | Both sides shuffled | Little; spills to disk | Both large; the safe default |

### Skew and hot keys

Hash partitioning spreads *keys* evenly. It says nothing about *records*. If 60% of all orders belong to one customer ID (a reseller, a test account, or the classic culprit, `NULL`), then 60% of the records hash to one partition. One task gets most of the work while the others finish in seconds and wait. The job is as slow as its largest partition, and that partition may not fit in memory at all. Adding machines does not help, because one key cannot be split by a hash function.

The ways out all break the rule "one key, one partition" in a controlled way:

- **Broadcast instead.** If the other side is small enough to broadcast, there is no shuffle and therefore no skew.
- **Handle hot keys separately.** Find the hot keys (a sample is enough), join their records with a broadcast of just the matching rows from the other side, join everything else normally, and union the results.
- **Salting.** Append a random number from $0$ to $S-1$ (the **salt**) to the hot key on the skewed side, so its records spread over $S$ sub-keys. On the other side, replicate each matching row $S$ times, once for each salt value, so every sub-key still finds its partner. The join key becomes `(key, salt)`.
- **Let the engine do it.** Spark's adaptive query execution measures partition sizes after the shuffle and splits oversized partitions into several tasks, duplicating the matching partition from the other side. It is the same trick, applied at run time.

For aggregations (not joins), the equivalent is two-stage aggregation: aggregate by `(key, salt)` first, then by `key`. It works for sums, counts, minima and anything else that can be combined from partial results.

```python
def salted_join(left, right, num_partitions, hot_keys, num_salts, rng):
    """Spread each hot key on the left over num_salts sub-keys; replicate its right rows to match."""
    salted_left = [((key, rng.randrange(num_salts) if key in hot_keys else 0), a) for key, a in left]
    salted_right = [((key, salt), b) for key, b in right
                    for salt in (range(num_salts) if key in hot_keys else (0,))]
    rows, loads = partitioned_hash_join(salted_left, salted_right, num_partitions)
    return sorted((key, a, b) for (key, _), a, b in rows), loads


def test_salting_fixes_skew_without_changing_the_answer():
    orders, users = make_join_inputs(random.Random(2), num_orders=2000, hot_share=0.6)
    truth = nested_loop_join(orders, users)

    plain_rows, plain_loads = partitioned_hash_join(orders, users, 8)
    salted_rows, salted_loads = salted_join(orders, users, 8, hot_keys={0}, num_salts=16,
                                            rng=random.Random(3))
    assert plain_rows == truth and salted_rows == truth
    assert max(plain_loads) > 0.6 * len(orders)          # one partition holds every hot record
    assert max(salted_loads) < 0.5 * max(plain_loads)    # salting more than halves the worst partition
```

Salting is not free. The replicated side grows by a factor of $S$ for the hot keys, so it only makes sense when the hot key is heavy on one side and light on the other. If a key is hot on *both* sides, the output itself is enormous (the cross product of the two runs), and the right question is whether that join was intended.

## Streams: an unbounded log of events

A stream is a sequence of **events**: small, immutable records that say something happened at some time. To process a stream, something has to carry events from the producers to the processors. [Fundamentals](./fundamentals#queues-and-logs) compares the two designs for that:

- A **message queue** hands each message to one worker and deletes it once acknowledged. It is built for distributing tasks.
- A **log** appends each message to a durable, ordered file and never hands it to anyone. Consumers read at their own position and can read again.

Stream processing is built on logs, for reasons that come straight from the first section of this chapter. A derived view must be rebuildable, which requires **replay**. Several independent views need the same events, which requires that reading does not consume. And deterministic processing requires a **fixed order**, which a queue with competing workers and redeliveries does not give.

The vocabulary, briefly (the replication and leadership mechanics are in [Distributed systems](./distributed-systems#kafka)):

- A topic is split into **partitions**. Each partition is one totally ordered, append-only sequence. There is no order between partitions.
- An event's position in its partition is its **offset**, an integer that only grows.
- The producer chooses the partition, normally by hashing a key, so all events for one key (one user, one account) are in one partition and therefore in order relative to each other.
- A **consumer group** is a set of processes that share the work of one logical reader. Each partition is assigned to one member of the group. The group's progress is one committed offset per partition, and that is all the broker needs to remember about it.

That last point is what makes recovery simple: "where was I" is one number per partition, and "start again from there" is always possible as long as the log still retains the data.

### Change data capture

Most systems of record are databases, not logs. But every database already contains a log: the [write-ahead log](./storage-engines#write-ahead-logging-and-crash-recovery) or replication log that records every committed change in commit order. **Change data capture** (CDC) reads that log and publishes each row change as an event. Tools such as Debezium do this for PostgreSQL and MySQL by connecting as if they were a replica.

CDC turns the database into the leader and every derived system (search index, cache, warehouse) into a follower that applies the same changes in the same order. It is the fix for the dual-write problem: the application writes only to the database, and nothing else can disagree about the order of writes because there is only one order.

Two practical details:

- A new consumer cannot replay changes from the beginning of time, because databases discard old log segments. It starts from a **consistent snapshot** of the tables tied to a known log position, then applies changes from that position on.
- A changelog keyed by primary key can be **compacted**: for each key, only the most recent record needs to be kept, with a **tombstone** record marking a deletion. A compacted log stays proportional to the size of the table, not to its history, yet a new consumer reading it from the start still ends up with the full current table.

```python
def apply_changelog(changes):
    """Replay (key, value) changes in order. A value of None is a tombstone: the key was deleted."""
    table = {}
    for key, value in changes:
        if value is None:
            table.pop(key, None)
        else:
            table[key] = value
    return table


def compact_changelog(changes):
    """Keep only the latest record for each key, in log order."""
    latest = {}
    for offset, (key, value) in enumerate(changes):
        latest[key] = (offset, value)
    return [(key, value) for key, (offset, value) in sorted(latest.items(), key=lambda kv: kv[1][0])]


def test_compaction_preserves_the_table():
    changes = [("u1", "ann@a.com"), ("u2", "bob@b.com"), ("u1", "ann@new.com"), ("u2", None), ("u3", "cy@c.com")]
    assert apply_changelog(changes) == {"u1": "ann@new.com", "u3": "cy@c.com"}
    compacted = compact_changelog(changes)
    assert len(compacted) == 3 and apply_changelog(compacted) == apply_changelog(changes)
```

This is the **stream-table duality**: a table is what you get by replaying a changelog, and a changelog is what you get by watching a table. Each can be turned into the other, and the rest of this chapter moves between them freely.

### Event sourcing

CDC extracts events from a database that was designed around mutable rows. **Event sourcing** makes the events the design. The application's system of record is an append-only log of things that happened in the domain's own terms ("item added to cart", "item removed", "order placed"), and the current state is derived by folding over them.

The difference from CDC is the level of the events. A CDC record says "row 17's quantity column changed from 2 to 0". An event-sourced record says "the customer removed the item". The second keeps the intent, so new views can answer questions nobody thought of when the schema was designed.

```python
def cart_contents(events):
    cart = Counter()
    for kind, item, quantity in events:
        cart[item] += quantity if kind == "added" else -quantity
    return {item: n for item, n in cart.items() if n > 0}


def removed_items(events):
    """A second view of the same events. A database holding only the current cart cannot answer this."""
    return sorted({item for kind, item, _ in events if kind == "removed"})


def test_event_sourcing_views():
    events = [("added", "book", 1), ("added", "pen", 3), ("removed", "pen", 3), ("added", "lamp", 1)]
    assert cart_contents(events) == {"book": 1, "lamp": 1}
    assert removed_items(events) == ["pen"]
```

The tradeoffs are real. Reads see a derived view that lags the log slightly, so "read your own write" needs care. Rebuilding state from millions of events is slow without periodic snapshots. Events are forever, so their schema must be evolved with discipline. And an immutable log is awkward when data must truly be deleted, for example for privacy law. Event sourcing earns its place where the history itself is valuable: ledgers, orders, audit trails.

## Time

A batch job that computes "orders per hour" reads the timestamp inside each record. It does not matter when the job runs. A streaming job has a second clock available, its own, and using the wrong one is the most common way streaming results go wrong.

- **Event time** is when the thing happened, according to the device or service where it happened. It is a field in the event.
- **Processing time** is when the stream processor handles the event, according to the processor's own clock.

The gap between them is not constant. A phone records taps while in a tunnel and uploads them twenty minutes later. A consumer falls behind during an outage and then processes an hour of backlog in five minutes. Partitions are read at different rates. So events arrive **out of order** with respect to event time, and sometimes very late.

Windows defined on processing time are simple and almost always wrong for analytics. Replaying yesterday's events through a processing-time window puts them all in today's window. A backlog processed quickly shows up as a traffic spike that never happened. Results differ on every run. Processing time is the right choice only when the question is about the pipeline itself ("how many events did we handle in the last minute?"). Event time also has a weakness: device clocks can be wrong (see [physical clocks and skew](./distributed-systems#physical-clocks-and-skew)), so careful pipelines record both the device's timestamp and the server's receive time.

### Windows

An aggregate over an unbounded stream never finishes, so streams are cut into **windows**: finite ranges of event time over which an aggregate is computed. A window is written `[start, end)`: the start is included, the end is not.

- **Tumbling windows** have a fixed size and do not overlap. Every event belongs to exactly one. With size 10, time 12 belongs to `[10, 20)`.
- **Hopping windows** (many systems call these sliding windows) have a fixed size and start every `hop` units, with `hop` smaller than the size, so they overlap. An event belongs to `size / hop` windows. With size 10 and hop 5, time 12 belongs to `[5, 15)` and `[10, 20)`. They give a smoothed, more frequently updated view ("the last 10 minutes, refreshed every 5").
- **Session windows** have no fixed size. A session is a burst of activity for one key, closed by a gap with no events. They are data-dependent: two sessions can merge into one when an event arrives that bridges the gap between them.

```python
def tumbling_window(t, size):
    """Start of the single window [start, start + size) containing t."""
    return (t // size) * size


def hopping_windows(t, size, hop):
    """Starts of every window [start, start + size) containing t; windows begin at multiples of hop."""
    newest = (t // hop) * hop
    return list(range(newest, t - size, -hop))[::-1]


def session_windows(times, gap):
    """Group event times into sessions; a pause of `gap` or more with no event ends a session."""
    sessions = []
    for t in sorted(times):
        if sessions and t - sessions[-1][1] < gap:
            sessions[-1][1] = t
        else:
            sessions.append([t, t])
    return [tuple(session) for session in sessions]


def test_window_assignment():
    assert tumbling_window(12, 10) == 10 and tumbling_window(20, 10) == 20
    assert hopping_windows(12, size=10, hop=5) == [5, 10]
    for t in range(40):                                    # brute-force check of the hopping formula
        expected = [s for s in range(-10, 45, 5) if s <= t < s + 10]
        assert hopping_windows(t, 10, 5) == expected
    assert session_windows([1, 3, 20, 22], gap=10) == [(1, 3), (20, 22)]
    assert session_windows([1, 3, 20, 22, 11], gap=10) == [(1, 22)]   # one late event merges two sessions
```

### Watermarks

A batch job knows window `[0, 10)` is complete because it has read all the input. A streaming job never has. It has seen an event at time 12, but an event at time 7 may still be in a tunnel. When can it publish the count for `[0, 10)`?

It cannot know. It can only adopt a policy, and the policy is called a **watermark**: a timestamp $W$, carried along with the stream, that means "I expect no more events with event time earlier than $W$". When the watermark reaches the end of a window, the window is considered complete and its result is emitted.

A watermark is an estimate produced at the source. The most common heuristic assumes that disorder is bounded:

$$
W = (\text{largest event time seen so far}) - (\text{maximum expected delay})
$$

Two properties matter. A watermark never moves backward. And when an operator has several inputs (several partitions, or two joined streams), its watermark is the *minimum* of theirs, because the slowest input decides what might still arrive. One idle partition can therefore hold back the watermark of an entire job, which is a frequent operational surprise.

The delay is a dial with no correct setting:

- **Too small:** windows close early. Results are fast, but events arriving after their window closed are **late** and, by default, missing from the result.
- **Too large:** results are complete but slow, and the operator must hold more open windows in memory.

### Allowed lateness and triggers

Two more controls soften that tradeoff.

**Allowed lateness** keeps a window's state for an extra period after the watermark passes its end. A late event that arrives during that period updates the window and causes a second, corrected result to be emitted. Only after the watermark passes `end + allowed lateness` is the state discarded, and events later than that are dropped (or, better, diverted to a side output where they can be counted and inspected).

**Triggers** decide *when* a window emits. Firing once when the watermark passes the end is only the default. A window can also fire early, for instance every minute of processing time, to give a provisional running total, then fire on time at the watermark, then fire again for each late event. Whatever consumes the output must then know how to treat several results for the same window: typically each one replaces the previous (an upsert keyed by window), which is a natural fit for a table and a poor fit for something like an email alert.

Together these three give the full picture: **windows say where in event time results belong, watermarks say when a result is believed complete, triggers say when to emit, and allowed lateness says how long to keep correcting.**

### A worked example

Ten events arrive in this order, labeled by event time: 1, 4, 8, 11, 9, 15, 7, 21, 6, 27. Windows are tumbling with size 10. The watermark trails the largest event time seen by 3.

<figure>
<svg viewBox="0 0 360 244" width="360" role="img" aria-label="Scatter plot of ten events. Horizontal axis: arrival order. Vertical axis: event time, divided into windows 0 to 10, 10 to 20 and 20 to 30. A step line shows the watermark rising behind the largest event time. Two hollow points, event times 7 and 6, lie below the watermark after it has passed 10: they are late.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M60 20 L60 210 L352 210"/>
    <path d="M88 210 L116 210 L116 204 L144 204 L144 180 L172 180 L172 162 L228 162 L228 138 L284 138 L284 102 L340 102 L340 66 L352 66" stroke-width="2"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1" stroke-dasharray="4 4" opacity="0.6">
    <path d="M60 150 L352 150"/><path d="M60 90 L352 90"/><path d="M60 30 L352 30"/>
  </g>
  <g fill="currentColor">
    <circle cx="88" cy="204" r="4"/><circle cx="116" cy="186" r="4"/><circle cx="144" cy="162" r="4"/>
    <circle cx="172" cy="144" r="4"/><circle cx="200" cy="156" r="4"/><circle cx="228" cy="120" r="4"/>
    <circle cx="284" cy="84" r="4"/><circle cx="340" cy="48" r="4"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <circle cx="256" cy="168" r="4"/><circle cx="312" cy="174" r="4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="4" y="14">event time</text>
    <text x="4" y="184">[0,10)</text>
    <text x="4" y="124">[10,20)</text>
    <text x="4" y="64">[20,30)</text>
    <text x="206" y="232" text-anchor="middle">arrival order (processing time)</text>
    <text x="236" y="190">7: late</text>
    <text x="296" y="194">6: late</text>
    <text x="290" y="120">watermark</text>
  </g>
</svg>
<figcaption>Event time against arrival order. The thick step line is the watermark, 3 behind the largest event time seen. Event 9 arrives after event 11 but before the watermark reaches 10, so it is merely out of order. Events 7 and 6 (hollow) arrive after the watermark has passed the end of their window: they are late.</figcaption>
</figure>

Follow the watermark. After 1, 4, 8 and 11 it is at 8. Event 9 arrives out of order but window `[0, 10)` is still open, so it is counted normally. Event 15 moves the watermark to 12, past 10: the window fires with a count of 4. Then event 7 arrives. Its window has already fired. What happens next depends on the allowed lateness, and the simulator below runs all the cases.

```python
def run_event_time_windows(arrivals, size, watermark_delay, allowed_lateness=0):
    """Count events in tumbling event-time windows. `arrivals` are event times in arrival order.

    Returns (emissions, dropped). An emission is (arrival_index, window_start, count, kind):
    kind "on-time" is the firing when the watermark passes the window's end, and "late" is a
    corrected count caused by a late event that arrived within the allowed lateness.
    """
    counts, fired, emissions, dropped = {}, set(), [], []
    watermark, max_seen = float("-inf"), float("-inf")

    def advance(new_watermark, index):
        for start in sorted(counts):
            if start not in fired and new_watermark >= start + size:
                fired.add(start)
                emissions.append((index, start, counts[start], "on-time"))
        for start in [s for s in counts if new_watermark >= s + size + allowed_lateness]:
            del counts[start]                                  # the window's state is discarded

    for index, t in enumerate(arrivals):
        start = tumbling_window(t, size)
        if watermark >= start + size + allowed_lateness:
            dropped.append(t)                                  # too late: the state is already gone
        else:
            counts[start] = counts.get(start, 0) + 1
            if watermark >= start + size:                      # window already fired: emit a correction
                fired.add(start)
                emissions.append((index, start, counts[start], "late"))
        max_seen = max(max_seen, t)
        watermark = max_seen - watermark_delay                 # never decreases
        advance(watermark, index)
    advance(float("inf"), len(arrivals))                       # end of input: close everything
    return emissions, dropped


def final_window_counts(emissions):
    final = {}
    for _, start, count, _ in emissions:
        final[start] = count                                   # a later emission replaces an earlier one
    return final


ARRIVALS = [1, 4, 8, 11, 9, 15, 7, 21, 6, 27]
BATCH_TRUTH = dict(Counter(tumbling_window(t, 10) for t in ARRIVALS))     # what a batch job would report


def test_watermark_drops_late_data():
    emissions, dropped = run_event_time_windows(ARRIVALS, size=10, watermark_delay=3)
    assert BATCH_TRUTH == {0: 6, 10: 2, 20: 2}
    assert emissions == [(5, 0, 4, "on-time"), (9, 10, 2, "on-time"), (10, 20, 2, "on-time")]
    assert dropped == [7, 6]                                   # window [0, 10) reports 4; the truth is 6


def test_allowed_lateness_corrects_results():
    emissions, dropped = run_event_time_windows(ARRIVALS, 10, watermark_delay=3, allowed_lateness=5)
    assert (6, 0, 5, "late") in emissions                      # event 7 produced a corrected count of 5
    assert dropped == [6]                                      # event 6 came after the state was purged
    assert final_window_counts(emissions)[0] == 5

    emissions, dropped = run_event_time_windows(ARRIVALS, 10, watermark_delay=3, allowed_lateness=10)
    assert dropped == [] and final_window_counts(emissions) == BATCH_TRUTH


def test_larger_watermark_delay_trades_latency_for_completeness():
    emissions, dropped = run_event_time_windows(ARRIVALS, 10, watermark_delay=15)
    assert dropped == [] and final_window_counts(emissions) == BATCH_TRUTH
    assert all(kind == "on-time" for *_, kind in emissions)    # one result per window, never revised
    first_result_at = min(index for index, start, _, _ in emissions if start == 0)
    assert first_result_at == 9                                # but it appears at arrival 9, not arrival 5
```

Read the four runs as the tradeoff in miniature:

| Watermark delay | Allowed lateness | Window `[0, 10)` reports | First result at arrival |
|---|---|---|---|
| 3 | 0 | 4 (two events dropped) | 5 |
| 3 | 5 | 4, then corrected to 5 (one dropped) | 5 |
| 3 | 10 | 4, then 5, then 6 (correct) | 5 |
| 15 | 0 | 6 (correct, emitted once) | 9 |

No setting is fast, complete, single-shot and cheap at once. A small delay with lateness gives an early answer that is later revised, so the consumer must accept revisions and the operator must keep state longer. A large delay gives one correct answer, late. And no finite setting protects against the phone that comes back online after a week. A streaming result over event time is always "complete as far as we chose to wait".

## Stream joins

Joins on streams are harder than batch joins for one reason: either side can change at any moment, and the join must say which version of each side a result is based on. There are three cases, distinguished by whether each input is a stream of events or a table that changes.

### Stream-stream joins need a window

Join ad impressions with clicks to measure click-through. A click can come seconds or minutes after its impression, or never. To match them, the operator must remember impressions until their click arrives. Remembering them forever is impossible on an unbounded stream, so the join is given a **window**: match an impression and a click with the same ad ID whose timestamps are within, say, one hour.

The operator keeps a buffer for each side, indexed by join key. When an event arrives on one side, it probes the other side's buffer for partners, then adds itself to its own buffer. Events older than the window are evicted, since nothing can match them any more. In a real engine the eviction is driven by the watermark, which is how out-of-order arrivals are tolerated.

```python
def stream_stream_join(events, window):
    """events: (time, side, key, payload) in time order, side "L" or "R".
    Emits (key, left_payload, right_payload) for pairs whose times differ by at most `window`."""
    buffers = {"L": defaultdict(list), "R": defaultdict(list)}
    out, peak_state = [], 0
    for t, side, key, payload in events:
        for buffer in buffers.values():                        # evict what can no longer match
            for k in list(buffer):
                buffer[k] = [(u, p) for u, p in buffer[k] if u >= t - window]
                if not buffer[k]:
                    del buffer[k]
        other = "R" if side == "L" else "L"
        for _, partner in buffers[other].get(key, ()):         # probe the other side
            out.append((key, payload, partner) if side == "L" else (key, partner, payload))
        buffers[side][key].append((t, payload))                # then remember this event
        peak_state = max(peak_state, sum(len(v) for b in buffers.values() for v in b.values()))
    return sorted(out), peak_state


def test_stream_stream_join_matches_brute_force():
    rng = random.Random(4)
    events = sorted((rng.randrange(1000), rng.choice("LR"), rng.randrange(20), i) for i in range(400))
    joined, peak_state = stream_stream_join(events, window=30)
    truth = sorted((k1, p1, p2) for t1, s1, k1, p1 in events for t2, s2, k2, p2 in events
                   if s1 == "L" and s2 == "R" and k1 == k2 and abs(t1 - t2) <= 30)
    assert joined == truth and len(truth) > 0
    assert peak_state < len(events) / 4                        # state is bounded by the window, not the stream
```

State size is proportional to (event rate) times (window length). A one-day join window on a high-volume stream is a large stateful system in its own right.

### Stream-table joins: enrichment

Each order event carries a user ID, and the output should include that user's membership tier. Calling the user database for every event is slow and couples the pipeline to that database's availability. The streaming approach keeps a **local copy of the table inside the operator**, kept up to date by subscribing to the table's changelog (CDC again). Each stream event is then enriched with a local lookup. Only the stream side triggers output. A table update changes what later events will see.

The subtle part is time. If an order at 10:00 and a tier upgrade at 10:01 are processed in whichever order they happen to arrive, then replaying the same inputs can give a different answer. The join has become nondeterministic, which breaks the recovery-by-replay that the next section depends on. The fix is to make the lookup temporal: keep versions of each table row and join each event with the version that was valid at the event's own timestamp.

```python
def enrich_on_arrival(arrivals):
    """Join each order with whatever tier the local table holds at the moment the order is processed."""
    tiers, out = {}, []
    for kind, t, user, value in arrivals:
        if kind == "tier":
            tiers[user] = value
        else:
            out.append((t, user, value, tiers.get(user, "none")))
    return sorted(out)


def enrich_as_of_event_time(arrivals):
    """Join each order with the tier that was valid at the order's event time."""
    history = defaultdict(list)
    for kind, t, user, value in arrivals:
        if kind == "tier":
            bisect.insort(history[user], (t, value))
    out = []
    for kind, t, user, value in arrivals:
        if kind == "order":
            versions = history[user]
            i = bisect.bisect_right(versions, (t, chr(0x10FFFF)))        # last version with time <= t
            out.append((t, user, value, versions[i - 1][1] if i else "none"))
    return sorted(out)


def test_stream_table_join_depends_on_time_semantics():
    facts = [("tier", 5, "ann", "basic"), ("order", 10, "ann", 30), ("tier", 11, "ann", "gold"), ("order", 12, "ann", 99)]
    in_order = facts
    delayed = [facts[0], facts[2], facts[1], facts[3]]        # the order at time 10 arrives after the upgrade
    assert enrich_on_arrival(in_order) == [(10, "ann", 30, "basic"), (12, "ann", 99, "gold")]
    assert enrich_on_arrival(delayed) == [(10, "ann", 30, "gold"), (12, "ann", 99, "gold")]      # differs
    assert enrich_as_of_event_time(in_order) == enrich_as_of_event_time(delayed) == enrich_on_arrival(in_order)
```

The function above cheats by reading all table changes first. A live operator gets the same effect by holding each stream event until the watermark of the table's changelog has passed the event's timestamp, and by keeping old row versions for as long as late events are accepted.

### Table-table joins: materialized views

Both inputs are changelogs, and the output is a table: the join of the two current tables, kept up to date. This is **materialized view maintenance**. Suppose a user's timeline is defined as "posts joined with follows". When a new post arrives, it is joined against the current follows to add timeline entries. When a new follow arrives, it is joined against the current posts. When a follow is deleted, the entries it produced are retracted. The operator stores both input tables in full and emits changes to the result, so its output is again a changelog that another operator can consume.

| Join | Inputs | State kept | Output |
|---|---|---|---|
| Stream-stream | Two event streams | Both sides, for the window | Matched pairs |
| Stream-table | Events and a changelog | The whole table (with versions) | Enriched events |
| Table-table | Two changelogs | Both whole tables | Changes to a derived table |

## State and fault tolerance

A filter or a field projection is **stateless**: each event is handled alone. Everything interesting in the last three sections is **stateful**: window counts, join buffers, a local copy of a table. That state is the accumulated result of every event the operator has ever seen, and it lives in the memory and local disk of a process that will eventually crash.

A batch job recovers by re-running the task. A streaming job cannot re-run "the task": its input began months ago. It needs a way to resume from the recent past.

### Checkpoints

The mechanism is the same one a database uses (compare [WAL and crash recovery](./storage-engines#write-ahead-logging-and-crash-recovery)): periodically save a consistent picture, and after a crash, restore the picture and redo what came after it. For a single operator reading one log partition, a **checkpoint** is two things saved together:

1. the operator's **state**, and
2. the **input offset** up to which that state reflects the input.

After a crash, load the state, seek the input to the saved offset, and continue. Events after the checkpoint are processed a second time, but against the restored state, so the state ends up exactly where it would have been. The two parts must describe the same instant. Restoring a recent offset with older state skips events. Restoring recent state with an older offset counts events twice.

This is why streaming needs a replayable log as its source: recovery is "go back to offset 5,000 and read again".

### Consistent snapshots across many operators

A real job is a graph of operators on different machines, with events in flight between them. Stopping everything to take a snapshot would work and would be far too slow. Saving each operator's state whenever convenient would be fast and wrong: operator A's saved state might include the effect of an event that operator B's saved state has not seen yet, or the reverse.

The solution used by Flink goes back to a 1985 algorithm by Chandy and Lamport for snapshotting a running distributed system. In plain terms:

1. A coordinator tells every source to start checkpoint $n$. Each source records its current input offset and inserts a special marker, a **barrier**, into its output stream at exactly that point. The barrier flows along with the data and never overtakes or is overtaken by a record.
2. When an operator receives barrier $n$, it has processed exactly the records that came before the barrier and none after. It saves its state, then forwards the barrier downstream.
3. An operator with several inputs receives barrier $n$ on each input at different moments. After the barrier arrives on one input, the operator stops reading from that input and keeps processing the others until their barriers arrive too. This is **alignment**. Only then does it save its state and forward the barrier.
4. When the barrier has passed through every sink, checkpoint $n$ is complete: a set of source offsets plus one saved state per operator, all describing the same logical instant.

Why alignment? Suppose a counting operator reads sources A and B. Barrier $n$ arrives from A (inserted at A's offset 100) while B's barrier (at B's offset 250) is still on its way. If the operator kept consuming A, its state would soon include A's record 101. When it finally saved its state, the checkpoint would claim "A is at offset 100" while holding a count that already includes record 101. After a restore, A replays from 100 and record 101 is counted twice. Pausing the input that has already delivered its barrier prevents exactly this.

The barrier does the job of stopping the world without stopping it. Each operator pauses only briefly, and the saving of state can happen in the background from a copy. The cost of alignment is that a paused input builds up a queue, which hurts when the job is already under load. Flink therefore also offers unaligned checkpoints, which avoid the pause by saving the in-flight records as part of the snapshot.

### Microbatching

There is another way to get consistent snapshots: do not process a continuous stream at all. Chop the input into small batches, for instance everything that arrived in the last second, and run each as a tiny batch job. State is carried from one batch to the next, and the boundary between batches is a natural consistent point at which to record "offsets consumed so far" and "state so far". Recovery reuses batch recovery: re-run the failed batch from the recorded offsets. This is the default engine of Spark Structured Streaming.

The tradeoff is latency and flexibility. Nothing is emitted faster than the batch interval plus scheduling overhead, so end-to-end latency is typically around a second or more, where a record-at-a-time engine can reach milliseconds. Windows that do not line up with batch boundaries need extra state to carry across batches. In exchange, the engine is simpler, throughput is high, and the same code and optimizer serve batch and streaming.

### What exactly-once really means

After a restore, some events are processed a second time. So no engine processes each event exactly once, and the phrase "exactly-once processing" is a claim about something else: **the visible result is the same as if each event had been processed once.** A better name is *effectively once*. The underlying argument is the one in [Distributed systems](./distributed-systems#idempotency-keys-and-the-exactly-once-myth); here is how it applies to a pipeline.

There are three places an event's effect can land, and each needs its own argument:

1. **Internal state.** Covered by checkpoints. State is rolled back to the checkpoint and the replay rebuilds it, so each event is reflected once. This requires deterministic operators.
2. **The source position.** Covered by storing offsets inside the checkpoint, not acknowledging messages one at a time.
3. **Output to the outside world.** This is the hard one. Records emitted between the last checkpoint and the crash have already left. The replay will emit them again.

For the output, there are two workable answers:

- **Idempotent sink.** Make writing twice the same as writing once. Write each result with a deterministic key (for a window count, the key is the window and the grouping key) as an upsert. The replay overwrites each row with the same value. This requires that the replay computes the same values, which is determinism again.
- **Transactional sink.** Hold the output back and make it visible atomically with the checkpoint. Output produced since the last checkpoint is written into an open transaction on the sink. When the checkpoint completes, the transaction commits. If the job crashes first, the transaction is aborted and the replay writes the records afresh. This is a [two-phase commit](./distributed-systems#two-phase-commit) between the checkpoint and the sink, and it is how Flink writes to Kafka with exactly-once guarantees. Its price is latency: consumers that read only committed data see output once per checkpoint interval.

Anything else is at-least-once and will show duplicates after a failure. And some effects cannot be made idempotent or transactional at all: an email, a push notification, a call to a payment API without an idempotency key. No stream processor can extend exactly-once to those. The guarantee ends at the boundary of the systems that take part in the protocol.

The demonstration below is a counting job that reads a log, checkpoints every 5 events, and writes each updated count to a sink. It is crashed at event 7 and restarted, so events 5 and 6 are processed twice.

```python
class CrashNow(Exception):
    pass


class AppendSink:
    """Every write is visible immediately and forever (a plain append to a file or topic)."""

    def __init__(self):
        self.rows = []

    def write(self, key, count):
        self.rows.append((key, count))

    def on_checkpoint(self):
        pass

    def on_recover(self):
        pass


class UpsertSink(AppendSink):
    """Idempotent: writing the same (key, count) again changes nothing."""

    def __init__(self):
        self.table = {}

    def write(self, key, count):
        self.table[key] = count


class TransactionalSink(AppendSink):
    """Writes stay invisible until the checkpoint that covers them commits."""

    def __init__(self):
        self.committed, self.pending = [], []

    def write(self, key, count):
        self.pending.append((key, count))

    def on_checkpoint(self):
        self.committed += self.pending
        self.pending = []

    def on_recover(self):
        self.pending = []                          # abort whatever the crashed run left uncommitted


def run_counting_job(log, sink, store, checkpoint_every, crash_at=None):
    """Count events by key. `store` is durable checkpoint storage; `sink` is the outside world."""
    offset, saved_state = store.get("checkpoint", (0, {}))
    state = dict(saved_state)                      # restore state and input position together
    sink.on_recover()
    while offset < len(log):
        if offset == crash_at:
            raise CrashNow()                       # everything in memory (offset, state) is lost
        key = log[offset]
        state[key] = state.get(key, 0) + 1
        sink.write(key, state[key])
        offset += 1
        if offset % checkpoint_every == 0:
            store["checkpoint"] = (offset, dict(state))
            sink.on_checkpoint()
    store["checkpoint"] = (offset, dict(state))
    sink.on_checkpoint()


def run_with_one_crash(log, sink, crash_at, checkpoint_every=5):
    store = {}
    try:
        run_counting_job(log, sink, store, checkpoint_every, crash_at=crash_at)
    except CrashNow:
        pass
    run_counting_job(log, sink, store, checkpoint_every)       # restart from the last checkpoint
    return sink


EVENT_LOG = ["a", "b", "a", "c", "a", "b", "b", "a", "c", "a", "b", "a"]


def test_replay_after_crash_gives_the_same_result():
    truth = dict(Counter(EVENT_LOG))

    clean = AppendSink()
    run_counting_job(EVENT_LOG, clean, {}, checkpoint_every=5)
    assert len(clean.rows) == len(EVENT_LOG)

    appended = run_with_one_crash(EVENT_LOG, AppendSink(), crash_at=7)
    assert len(appended.rows) == len(EVENT_LOG) + 2            # events 5 and 6 were emitted twice
    assert appended.rows != clean.rows                         # at-least-once: duplicates are visible

    upserted = run_with_one_crash(EVENT_LOG, UpsertSink(), crash_at=7)
    assert upserted.table == truth                             # effectively once, by idempotence

    transactional = run_with_one_crash(EVENT_LOG, TransactionalSink(), crash_at=7)
    assert transactional.committed == clean.rows               # effectively once, by atomic commit


def test_offset_and_state_must_be_saved_together():
    truth = dict(Counter(EVENT_LOG))

    store = {"checkpoint": (5, {})}                            # recent offset, stale (empty) state
    sink = UpsertSink()
    run_counting_job(EVENT_LOG, sink, store, checkpoint_every=5)
    assert sink.table != truth and sink.table["a"] < truth["a"]      # the first five events are lost

    store = {"checkpoint": (0, dict(Counter(EVENT_LOG[:5])))}  # recent state, stale offset
    sink = UpsertSink()
    run_counting_job(EVENT_LOG, sink, store, checkpoint_every=5)
    assert sink.table["a"] > truth["a"]                        # the first five events are counted twice
```

In this toy, saving the checkpoint and committing the sink are two adjacent lines, and the crash never lands between them. A real system must survive a crash at that exact point, which is what the prepare and commit phases of the two-phase protocol are for.

## Backpressure

A pipeline is a chain of stages with buffers between them. If a stage receives faster than it can process, its input buffer grows. There are only three things that can happen next:

- **Buffer without limit.** Memory fills and the process dies, usually at the worst moment, since load is what caused the problem.
- **Drop.** Discard what does not fit. Acceptable for some metrics and for sampling, wrong for anything that must be complete.
- **Backpressure.** Make the buffer bounded, and when it is full, stop accepting. The upstream stage then fills its own output buffer and stops too, and the slowdown travels stage by stage back to the source.

Backpressure is flow control: the slowest stage sets the pace of the whole pipeline. TCP does the same thing on a single connection with its receive window (see [TCP/IP and DNS](../concurrency-networking/tcp-ip-and-dns)). Stream processors do it between operators with bounded network buffers, and Flink makes it explicit with credits: a receiver tells the sender how many buffers it has free, and the sender sends no more than that.

```python
def simulate_pipeline_buffer(produce_rate, consume_rate, ticks, capacity=None, on_full="block"):
    queued = accepted = dropped = peak = 0
    for _ in range(ticks):
        room = produce_rate if capacity is None else min(produce_rate, capacity - queued)
        if on_full == "drop":
            dropped += produce_rate - room
        queued += room                              # with "block", the producer simply waits
        accepted += room
        peak = max(peak, queued)
        queued -= min(queued, consume_rate)
    return {"accepted": accepted, "peak": peak, "dropped": dropped}


def test_backpressure_bounds_memory():
    unbounded = simulate_pipeline_buffer(10, 6, ticks=100)
    assert unbounded["peak"] == 406                 # grows by 4 every tick, without limit

    blocking = simulate_pipeline_buffer(10, 6, ticks=100, capacity=50)
    assert blocking["peak"] <= 50 and blocking["dropped"] == 0
    assert blocking["accepted"] < 0.7 * unbounded["accepted"]      # the producer was slowed to about 6 per tick

    dropping = simulate_pipeline_buffer(10, 6, ticks=100, capacity=50, on_full="drop")
    assert dropping["peak"] <= 50 and dropping["dropped"] > 300    # bounded memory, lost data
```

Where does the pressure finally go? If the source is a durable log, the answer is benign: the consumer just reads more slowly, and the unread events wait on the broker's disk. The log is a very large buffer that was built for the purpose. The visible symptom is **consumer lag**, the distance between the newest offset in the log and the consumer's offset, and it is the single most important metric of a streaming job (see [Observability](../software-engineering/observability)). Lag that grows without recovering means the job is under-provisioned, and if it grows past the log's retention, data is lost. If the source cannot wait, as with a user-facing request, backpressure has to end in a rejection, and the options are the load-shedding ones from [rate limiting](./fundamentals#rate-limiting).

Backpressure also interacts with everything above. A backpressured job has events sitting in buffers, so its watermark advances slowly, windows close late, and aligned checkpoints take longer because barriers queue behind data.

## Lambda and Kappa architectures

Early stream processors were fast but could not be trusted: they lost or duplicated events on failure and had no event-time support. Batch systems were trusted but hours behind. The **Lambda architecture**, proposed by Nathan Marz, combined them:

- A **batch layer** periodically recomputes views from the complete, immutable master dataset. It is slow and correct.
- A **speed layer** processes the same events as they arrive and maintains views covering only the time since the last batch run. It is fast and approximate.
- A **serving layer** answers queries by merging the two: the batch view for everything up to the last batch run, the speed view for after it.

Each batch run replaces the speed layer's results for the period it covers, so errors in the streaming path are temporary.

<figure>
<svg viewBox="0 0 360 284" width="360" role="img" aria-label="Top: Lambda architecture. An event log feeds a batch layer and a speed layer, whose views are merged by a serving layer. Bottom: Kappa architecture. An event log feeds one stream job that maintains a view. To change the logic, a second version of the job replays the log from the start into a new view, and readers switch over.">
  <defs><marker id="bs-arr-lk" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="6" y="52" width="72" height="36" rx="4" fill="currentColor" fill-opacity="0.08"/>
    <rect x="118" y="26" width="112" height="32" rx="4"/>
    <rect x="118" y="86" width="112" height="32" rx="4"/>
    <rect x="270" y="50" width="84" height="40" rx="4"/>
    <rect x="6" y="198" width="72" height="36" rx="4" fill="currentColor" fill-opacity="0.08"/>
    <rect x="118" y="176" width="112" height="32" rx="4"/>
    <rect x="118" y="224" width="112" height="32" rx="4" stroke-dasharray="5 4"/>
    <rect x="270" y="176" width="84" height="32" rx="4"/>
    <rect x="270" y="224" width="84" height="32" rx="4" stroke-dasharray="5 4"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1" marker-end="url(#bs-arr-lk)">
    <path d="M78 62 L116 44"/><path d="M78 78 L116 100"/>
    <path d="M230 42 L268 60"/><path d="M230 102 L268 80"/>
    <path d="M78 208 L116 194"/><path d="M230 192 L268 192"/>
    <path d="M78 224 L116 238" stroke-dasharray="5 4"/><path d="M230 240 L268 240" stroke-dasharray="5 4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="42" y="74">event log</text>
    <text x="174" y="46">batch layer</text>
    <text x="174" y="106">speed layer</text>
    <text x="312" y="67">serving:</text>
    <text x="312" y="82">merge views</text>
    <text x="174" y="76">all history, hours behind</text>
    <text x="174" y="136">recent events only, fast</text>
    <text x="42" y="220">event log</text>
    <text x="174" y="196">stream job v1</text>
    <text x="174" y="244">job v2 (replay)</text>
    <text x="312" y="196">view v1</text>
    <text x="312" y="244">view v2</text>
    <text x="6" y="14" text-anchor="start" font-weight="600">Lambda: two code paths, merged on read</text>
    <text x="6" y="164" text-anchor="start" font-weight="600">Kappa: one code path, reprocess by replay</text>
    <text x="354" y="276" text-anchor="end">when v2 catches up, switch readers and drop v1</text>
  </g>
</svg>
<figcaption>Lambda runs the same logic twice, in a batch engine and a stream engine, and merges the results when queried. Kappa keeps one streaming job. To change the logic, it starts a second copy that replays the retained log from the beginning into a new view, then switches readers over.</figcaption>
</figure>

Lambda worked, and it has a real cost:

- **Two implementations of the same logic** in two engines with different APIs and different semantics. They must agree, and in practice they drift.
- **A merge step** that has to stitch two differently shaped views together at a moving boundary.
- **Twice the operations:** two clusters, two sets of failure modes, two things to debug when numbers disagree.

The **Kappa architecture**, proposed by Jay Kreps in 2014, starts from the observation that reprocessing does not require a batch engine. It requires replay, and a log provides replay. Keep one streaming job. When the logic changes, start a second instance of the new code reading the log from the beginning and writing to a new output table. When it has caught up, point readers at the new table and delete the old job and table. There is one code path, and "batch" is the same job run over old data at full speed.

Kappa became practical because stream processors gained exactly the features this chapter has covered: event-time windows (so replaying old data gives the same windows as the first time), checkpointed state and effectively-once output (so the streaming result can be trusted as the final answer).

The honest tradeoffs:

| | Lambda | Kappa |
|---|---|---|
| Code paths | Two, must be kept in agreement | One |
| Reprocessing | Batch engine over files: cheap, well understood | Replay the log through the stream job |
| Needs | A batch store of all history | A log that retains (or can reload) all history |
| Weak spot | Duplicated logic and merge complexity | Replaying years of history can be slow and costly; while it runs, two copies of the job and output exist |

Neither is a law. A few points keep the choice grounded:

- Kappa's requirement, long log retention, is expensive. Many deployments keep days or weeks in the log and archive older events to cheap object storage, then replay from the archive. That is a batch read by another name.
- Some work is batch by nature: training a model on a year of data, an ad hoc query across everything, a backfill after a schema change. These exist in every organization, whatever the architecture diagram says.
- The strongest argument against Lambda, duplicated logic, has been weakened by engines that run one program in either mode. Spark and Flink both execute the same query as a batch job over bounded input or as a streaming job over unbounded input. With that, "batch for backfill, streaming for live" needs one codebase, which keeps Lambda's operational robustness without most of its pain.

## Choosing: batch, microbatch or streaming

Start from how fresh the result needs to be, because the cost and difficulty rise steeply as latency drops. A nightly batch job that is retried on failure is the simplest reliable system there is. A streaming job is a service that runs forever, holds state, and must be upgraded without losing it.

| Question | Batch | Microbatch | Streaming |
|---|---|---|---|
| Result freshness needed | Hours to a day | Seconds to minutes | Milliseconds to seconds |
| Typical work | Reports, model training, backfills, large joins | Near-real-time dashboards, incremental warehouse loads | Fraud checks, alerting, live features, CDC to indexes |
| Handling late data | Trivial: wait, then run | Watermarks | Watermarks, lateness, triggers |
| Failure recovery | Re-run the task or the job | Re-run the batch | Restore a checkpoint, replay |
| State | None between runs | Carried between batches | Large, long-lived, checkpointed |
| Operations | Scheduler and retries | A long-running job | A long-running stateful service; lag, checkpoints and upgrades to manage |
| Cost shape | Pay only while running | Always on, bursty | Always on |

Some rules that follow from the table:

- If nobody will act on the result within the hour, use batch. Freshness that is not used is pure cost.
- If the input is a bounded dataset, use batch even when it is large. Streaming machinery adds nothing when the input has an end.
- If the need is "minutes, not hours", an incremental batch job run every few minutes or a microbatch engine is usually enough, and far easier to operate than record-at-a-time streaming.
- Choose true streaming when a decision must be made per event within about a second, or when the output is itself a continuously maintained view that other systems read (an index, a cache, a feature store).
- Whatever you choose, keep the raw events. With the input retained, every mistake in every derived view can be fixed by running the derivation again.

## Common traps

- **Dual writes.** Writing to a database and a derived store from application code, hoping both succeed in the same order. Derive the second from the first's log.
- **Non-deterministic tasks.** Random numbers, the wall clock, or unordered iteration inside a map function or operator. Retries, lineage recovery and replay all assume the same input gives the same output.
- **Counting shuffles as free.** A job's cost is mostly its wide dependencies. An extra `groupBy` or an unnecessary re-partition is an extra pass of all the data over the network.
- **Believing "Spark is in memory" means no disk.** Shuffles write to local disk and oversized stages spill. Memory is an optimization, not a guarantee.
- **Ignoring skew.** One hot key, often `NULL` or a default value, sends most records to one task. Check the distribution of the join key before blaming cluster size.
- **Broadcasting a table that is not small.** A stale size estimate can broadcast gigabytes to every executor and run them out of memory.
- **Windowing by processing time.** The results change whenever the pipeline is slow, restarted or replayed.
- **Treating the watermark as a fact.** It is a guess. Decide explicitly what happens to data that arrives after it, and measure how much does.
- **An idle partition stalling the job.** An operator's watermark is the minimum over its inputs, so one input with no traffic freezes every window. Engines have an idleness setting for this.
- **Unbounded state.** A stream-stream join with no window, a `distinct` over all time, or session windows for keys that never go quiet will grow until the job fails. Every piece of state needs an expiry rule.
- **Assuming exactly-once covers side effects.** It covers state and the sinks that take part in the protocol. An HTTP call or an email made from an operator is repeated on replay.
- **Checkpointing state and offsets separately.** Committing the consumer offset on a timer while state is saved elsewhere gives lost or doubled events after a crash.
- **Running out of log.** Consumer lag that exceeds the log's retention means events are deleted before they are read. Alert on lag, not only on errors.
- **Building Lambda by default.** Two pipelines that must agree are a permanent tax. See whether one engine in two modes, or batch alone, meets the need.

## Explain it simply

A business keeps a diary of everything that happens: every sale, every click. The diary is the truth. But nobody can answer "how much did we sell in Texas last week?" by reading a diary of a billion lines, so the business also keeps summaries: totals, indexes, lists. Those summaries are just the diary, rearranged. This chapter is about the two ways to keep them.

The first way is to sit down once a night with the whole diary and write the summaries from scratch. That is batch. When the diary is too big for one person, you hand out chunks to a thousand clerks. Each clerk writes notes on slips of paper, and the slips are sorted into pigeonholes by topic, so that every slip about Texas ends up in the same pigeonhole and one clerk can add them up. The sorting into pigeonholes is the expensive part. If a clerk falls ill, someone else redoes that clerk's chunk, and because the instructions are exact, the result is the same.

The second way is to update the summaries the moment each line is written in the diary. That is streaming. It is fresher, and harder, mostly because of the mail. Some diary lines come by slow post: a sale from 9:58 might arrive at 10:20. If you are counting sales per hour, when do you close the nine o'clock box? You pick a rule, such as "ten minutes after the hour as far as I can tell from the letters I am seeing", and that rule is the watermark. Letters that come after the box is closed are either used to send out a correction or thrown away, and you have to decide which.

**Analogy for crash recovery.** A cashier counts a long line of coins and, every hundred coins, writes "counted up to coin 300, total so far 41 dollars" on a card. If the cashier is interrupted and loses count, they go back to the card, not to the beginning, and recount from coin 301. Some coins are touched twice, but each is *counted* once, because the total and the position were written down together. That is a checkpoint, and it is all that "exactly once" means.

## Practice questions

1. What distinguishes a system of record from derived data, and why are "dual writes" from application code a problem that a pipeline reading the database's log does not have?
2. In a MapReduce job with 4 map tasks and 3 reduce tasks, how many sorted runs does each reducer merge, and how does a map task decide which reducer receives a pair? Why does the shuffle sort at all?
3. A machine fails after its map task completed but while reducers were still fetching from it. What must be re-run, and why does a completed reduce task never need re-running? What property of user code does this recovery rely on?
4. A Spark job is `read → map → filter → groupByKey → map → join(other) → write`, where `other` is a large dataset not partitioned on the join key. How many shuffles and stages are there at minimum? What changes if `other` is 2 MB?
5. A partition of a dataset is lost. Compare the recovery cost when it sits behind only narrow dependencies with the cost when it sits just after a wide dependency.
6. Two tables of 500 GB and 40 MB are joined on `country_code`. Which join strategy fits, and what is its requirement? Which would you use for 500 GB joined with 300 GB?
7. 70% of the rows in a 1-billion-row fact table have `customer_id = 0`. Describe what happens in a partitioned join on `customer_id` with 200 partitions, and explain how salting with 50 salts changes the picture and what it costs.
8. Give two reasons event time and processing time differ, and one concrete way a processing-time window gives a misleading result.
9. Tumbling windows of 60 seconds, watermark = largest event time seen minus 10 seconds, no allowed lateness. Events arrive with event times 5, 50, 62, 58, 71, 40. Which events are counted in `[0, 60)`, when does that window fire, and which events are dropped?
10. Explain why a multi-input operator must stop reading an input after that input's checkpoint barrier arrives, until the barriers of its other inputs arrive.
11. A streaming job is said to provide exactly-once processing. After a crash, are any events processed more than once? State precisely what is guaranteed, the three things that must be coordinated, and one kind of output that cannot be covered.
12. A team wants a revenue dashboard updated "in real time" and also needs to recompute two years of history whenever the revenue definition changes. Compare a Lambda design, a Kappa design, and a single engine run in both batch and streaming mode.

::: details Answers
1. The system of record is the authoritative home of a fact. Derived data is computed from it and can be rebuilt. With dual writes, either write can fail on its own, and two concurrent requests can reach the two stores in different orders, so the stores drift apart with no way to tell which is right. A pipeline that consumes the database's change log applies every committed change, in the one order the database chose, and can be re-run from a known position after a failure.
2. Each reducer merges 4 sorted runs, one from every map task. A map task sends a pair to reducer `hash(key) mod 3`, using the same hash function as every other map task, so a key always goes to the same reducer. Sorting makes equal keys adjacent, so a reducer can group a bucket much larger than memory with a streaming $k$-way merge, using only sequential I/O.
3. The completed map task must be re-run on another machine, because its output was on the failed machine's local disk and is no longer reachable. Reducers that had not finished fetching read from the new attempt. A completed reduce task wrote its output to the replicated file system, where it survives the machine. The recovery relies on map and reduce functions being deterministic and free of side effects, so a second attempt produces the same output as the first.
4. `groupByKey` needs a shuffle, and the join needs both sides partitioned on the join key. In the worst case that is three shuffles (one for the grouping, one for each side of the join), giving four stages. If the grouping key is also the join key and the `map` in between keeps the key unchanged (and tells the engine so, as `mapValues` does), the grouped side is already partitioned correctly and only `other` must be shuffled: two shuffles, three stages. If `other` is 2 MB it is broadcast to every executor and the join becomes a narrow operation, leaving only the `groupByKey` shuffle: one shuffle, two stages.
5. Behind narrow dependencies, only the one corresponding input partition is re-read and pushed through the fused chain of functions. After a wide dependency, the partition depends on every partition of the parent. If the shuffle's output files still exist, the task just fetches them again. If the machine holding them was lost, the missing map-side tasks of the upstream stage must be re-run first.
6. 500 GB with 40 MB: a broadcast hash join. The small table is copied to every worker and held as a hash table, and the large table is joined in place with no shuffle. The requirement is that the small side fits comfortably in each worker's memory (the automatic threshold may need raising for 40 MB). 500 GB with 300 GB: a shuffle of both sides followed by a sort-merge join, which can spill to disk, or a partitioned hash join if each partition's smaller side is known to fit in memory.
7. All 700 million rows with `customer_id = 0` hash to one partition. That task handles 70% of the data while 199 tasks handle the remaining 30% and finish quickly. The job's run time is that one task's, and it may fail for lack of memory or disk. With salting, the key on the fact side becomes `(0, s)` for a random $s$ in 0 to 49, so the hot rows spread over 50 sub-keys of about 14 million rows each, landing in many partitions. The cost: the matching row for customer 0 on the other side must be replicated 50 times (once per salt), the join key is wider, and the hot keys have to be identified first.
8. Reasons: devices buffer events while offline and upload later; network and queueing delays vary; a consumer that fell behind processes a backlog much later than it occurred; partitions are read at different speeds. Example: after a 30-minute outage, the consumer catches up in 2 minutes, and a processing-time window reports a 15-fold traffic spike in those 2 minutes and zero traffic for the 30 before, neither of which happened.
9. Watermarks after each arrival: 5 gives $-5$, 50 gives 40, 62 gives 52, 58 leaves it at 52 (the largest seen is still 62), 71 gives 61. The window `[0, 60)` fires when the watermark reaches 60 or more, which is on the arrival of 71. At that point it contains 5, 50 and 58 (58 arrived out of order but before the watermark passed 60), so it reports 3. The event at time 40 arrives after the window fired and, with no allowed lateness, is dropped. A batch job would report 4.
10. The saved state must reflect exactly the records before the barrier on every input, because the checkpoint records each source's offset at its barrier. If the operator kept processing an input whose barrier had already arrived, its state would include records after that source's recorded offset. On restore, the source replays from the recorded offset and those records would be applied a second time. Pausing the input (alignment) keeps the state and all recorded offsets describing the same instant.
11. Yes: after a restore, every event between the last checkpoint and the crash is processed again. The guarantee is about effects: the state and the output are the same as if each event had been processed once. Three things must be coordinated: operator state (checkpointed), source position (stored in the same checkpoint, with a replayable source), and the sink (either idempotent writes with deterministic keys, or a transaction committed atomically with the checkpoint). Outputs that are neither idempotent nor transactional, such as sending an email or calling an external API without an idempotency key, are repeated on replay.
12. Lambda: a streaming job gives live numbers and a batch job over the full history gives authoritative ones, merged at query time. A definition change means editing and redeploying both, and the two must agree, which is the lasting cost. Kappa: one streaming job. A definition change means deploying a second copy that replays two years of log into a new table and then switching over. This needs two years of replayable history (long retention or an archive that can be fed back) and the replay may take a long time and double resource use while it runs. Single engine in two modes: the definition is written once. It runs as a streaming job for live data and as a batch job over archived history for the recomputation. This keeps one codebase while using cheap batch execution for the backfill, and is usually the most practical of the three, provided the engine's batch and streaming semantics really do match for the operators used.
:::

## Further reading

- Jeffrey Dean and Sanjay Ghemawat, [MapReduce: Simplified Data Processing on Large Clusters](https://research.google/pubs/mapreduce-simplified-data-processing-on-large-clusters/) (OSDI 2004). The original paper; the sections on fault tolerance and backup tasks are short and clear.
- Matei Zaharia et al., [Resilient Distributed Datasets: A Fault-Tolerant Abstraction for In-Memory Cluster Computing](https://www.usenix.org/conference/nsdi12/technical-sessions/presentation/zaharia) (NSDI 2012, open access). Lineage, narrow and wide dependencies, and stages, from the authors of Spark.
- Apache Spark documentation, [Performance Tuning](https://spark.apache.org/docs/3.5.6/sql-performance-tuning.html). Join strategy hints, the broadcast threshold, and how adaptive query execution handles skewed joins.
- Tyler Akidau, [Streaming 101: The world beyond batch](https://www.oreilly.com/radar/the-world-beyond-batch-streaming-101) and [Streaming 102](https://www.oreilly.com/radar/the-world-beyond-batch-streaming-102) (O'Reilly Radar, 2015 and 2016). The clearest free introduction to event time, windows, watermarks and triggers.
- Tyler Akidau et al., [The Dataflow Model](https://research.google/pubs/the-dataflow-model-a-practical-approach-to-balancing-correctness-latency-and-cost-in-massive-scale-unbounded-out-of-order-data-processing/) (VLDB 2015). The paper that framed stream processing as a tradeoff between correctness, latency and cost.
- K. Mani Chandy and Leslie Lamport, [Distributed Snapshots: Determining Global States of a Distributed System](https://www.microsoft.com/en-us/research/publication/distributed-snapshots-determining-global-states-distributed-system/) (ACM Transactions on Computer Systems, 1985). The marker algorithm behind consistent checkpoints.
- Paris Carbone, Gyula Fóra, Stephan Ewen, Seif Haridi and Kostas Tzoumas, [Lightweight Asynchronous Snapshots for Distributed Dataflows](https://arxiv.org/abs/1506.08603) (arXiv, 2015). How Flink adapts that algorithm with barriers.
- Apache Flink documentation, [Stateful Stream Processing](https://ci.apache.org/projects/flink/flink-docs-master/docs/concepts/stateful-stream-processing/). Barriers, alignment, unaligned checkpoints and exactly-once versus at-least-once, with diagrams.
- Jay Kreps, [The Log: What every software engineer should know about real-time data's unifying abstraction](https://engineering.linkedin.com/distributed-systems/log-what-every-software-engineer-should-know-about-real-time-datas-unifying) (LinkedIn Engineering, 2013). Why the log sits at the center of data integration.
- Jay Kreps, [Questioning the Lambda Architecture](https://www.oreilly.com/radar/questioning-the-lambda-architecture/) (O'Reilly Radar, 2014). The article that proposed the Kappa alternative.
- Martin Kleppmann, [Turning the database inside-out](https://martin.kleppmann.com/2015/03/04/turning-the-database-inside-out.html) (talk transcript, 2015). Derived data, change capture and materialized views as one idea, by the author of Designing Data-Intensive Applications.
