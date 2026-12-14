---
title: "CS 6350: Big Data Management and Analytics"
description: "UT Dallas CS 6350 Big Data study guide: HDFS, MapReduce, Spark RDDs, DataFrames and Spark SQL, partitioning, stream processing and large-scale ML."
seoTitle: "CS 6350 Big Data (UT Dallas): study guide"
---

# CS 6350: Big Data Management and Analytics

## Where this fits

CS 6350 at UT Dallas is about data too large for one machine: scalable storage and processing (the Hadoop file system, MapReduce, Spark), NoSQL systems, mining algorithms that scale, and data streams.

The distributed-systems principles behind these tools are taught in the system design chapters. This page links to them and teaches the processing frameworks themselves, which no other chapter covers.

| Course topic | Where it is taught |
|---|---|
| Replication, partitioning, consistent hashing, CAP | [System design fundamentals](../system-design/fundamentals) |
| NoSQL families and when to use them | [System design fundamentals](../system-design/fundamentals) |
| SQL | [SQL in practice](../system-design/sql-in-practice) |
| Message queues and logs | [System design fundamentals](../system-design/fundamentals) |
| HDFS and MapReduce | This page |
| Spark: RDDs, DataFrames, Spark SQL | This page |
| Stream processing | This page |
| Clustering, classification, recommendation at scale | This page (how they are distributed); the algorithms are in [Clustering](../ml/clustering) and [Linear and logistic regression](../ml/linear-models) |
| Data pipelines for ML | [ML system design](../system-design/ml-system-design) |

One idea runs through all of it. When data outgrows a machine, you stop moving the data to the program and **move the program to the data**: split the data across many cheap machines, run the same small piece of code next to each piece, and combine the results. Everything else is a consequence of making that reliable when machines fail all the time.

## HDFS: storing files across machines

### Intuition

A cluster of a thousand commodity machines has a disk failure most days. A file system for it must treat failure as normal. HDFS (the Hadoop Distributed File System) does this by cutting every file into large blocks and keeping several copies of each block on different machines.

### Mechanism

- Files are split into **blocks**, 128 MB by default. Large blocks keep the bookkeeping small and suit workloads that read whole files in sequence.
- Each block is **replicated**, three copies by default, placed on different machines and, where possible, different racks, so that losing a machine or a rack loses no data.
- One **NameNode** holds the metadata: the directory tree and which blocks make up each file and where the replicas are. It keeps this in memory.
- Many **DataNodes** hold the blocks. They send regular heartbeats to the NameNode. When heartbeats stop, the NameNode schedules new copies of the blocks that machine held.
- Clients ask the NameNode *where* a block is, then read or write the data **directly** with the DataNodes. Data never flows through the NameNode.

HDFS is built for **write once, read many times** and for high-throughput sequential scans. It is a poor fit for low-latency random reads and for huge numbers of tiny files, because every file costs NameNode memory. In cloud deployments, object stores such as Amazon S3 now often play the same role.

## MapReduce

### Intuition

Many large computations have the same shape: go through every record and pull out something of interest, group what you pulled out by a key, and summarize each group. **MapReduce** asks the programmer for just two functions and takes care of everything else: splitting the input, running the code on many machines, moving data between them, and redoing work when a machine dies.

### Mechanism

- **map**(record) emits zero or more (key, value) pairs.
- **shuffle** is done by the framework: it sorts and groups all pairs by key, and sends all pairs with the same key to the same reducer. The destination is chosen by hashing the key.
- **reduce**(key, list of values) emits the result for that key.

Word count is the standard example:

```text
map("the cat saw the dog")  -> (the,1) (cat,1) (saw,1) (the,1) (dog,1)
shuffle                     -> the:[1,1]  cat:[1]  saw:[1]  dog:[1]
reduce(the, [1,1])          -> (the, 2)
```

```python
from collections import defaultdict
from functools import reduce as fold


def map_reduce(records, mapper, reducer):
    """A single-machine model of MapReduce: map every record, group by key, reduce each group."""
    groups = defaultdict(list)
    for record in records:
        for key, value in mapper(record):          # map phase
            groups[key].append(value)              # shuffle: group values by key
    return {key: reducer(key, values) for key, values in groups.items()}   # reduce phase


def test_word_count():
    lines = ["the cat saw the dog", "the dog barked"]
    counts = map_reduce(lines, lambda line: [(word, 1) for word in line.split()], lambda word, ones: sum(ones))
    assert counts == {"the": 3, "cat": 1, "saw": 1, "dog": 2, "barked": 1}


def test_inverted_index():
    docs = [("d1", "big data"), ("d2", "big compute")]
    index = map_reduce(docs, lambda doc: [(word, doc[0]) for word in doc[1].split()],
                       lambda word, ids: sorted(set(ids)))
    assert index == {"big": ["d1", "d2"], "data": ["d1"], "compute": ["d2"]}
```

<figure>
<svg viewBox="0 0 360 210" width="360" role="img" aria-label="MapReduce dataflow. Three input splits each feed a map task. Every map task sends data to every one of two reduce tasks in the shuffle. Each reduce task writes one output file.">
  <defs><marker id="mr-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="8" y="30" width="62" height="34"/><rect x="8" y="85" width="62" height="34"/><rect x="8" y="140" width="62" height="34"/>
    <rect x="96" y="30" width="56" height="34"/><rect x="96" y="85" width="56" height="34"/><rect x="96" y="140" width="56" height="34"/>
    <rect x="220" y="55" width="66" height="34"/><rect x="220" y="115" width="66" height="34"/>
    <rect x="310" y="55" width="44" height="34"/><rect x="310" y="115" width="44" height="34"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1" marker-end="url(#mr-arr)">
    <path d="M70 47 L94 47 M70 102 L94 102 M70 157 L94 157"/>
    <path d="M152 47 L218 72 M152 47 L218 132 M152 102 L218 72 M152 102 L218 132 M152 157 L218 72 M152 157 L218 132"/>
    <path d="M286 72 L308 72 M286 132 L308 132"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="39" y="52">split 1</text><text x="39" y="107">split 2</text><text x="39" y="162">split 3</text>
    <text x="124" y="52">map</text><text x="124" y="107">map</text><text x="124" y="162">map</text>
    <text x="253" y="77">reduce</text><text x="253" y="137">reduce</text>
    <text x="332" y="77">out</text><text x="332" y="137">out</text>
    <text x="185" y="20">shuffle</text>
    <text x="39" y="198">input</text><text x="124" y="198">local</text><text x="185" y="198">network</text><text x="253" y="198">by key</text>
  </g>
</svg>
<figcaption>MapReduce as a dataflow. Map tasks run next to their input splits. The shuffle sends every pair to the reducer chosen by hashing its key, so each map task may talk to every reducer; this all-to-all step is the only one that crosses the network.</figcaption>
</figure>

What the framework provides:

- **Data locality.** Map tasks are scheduled on the machines that already hold the input block.
- **Fault tolerance by re-execution.** Map and reduce functions have no side effects, so if a machine dies its tasks are simply run again elsewhere.
- **Combiners.** A local mini-reduce on each mapper's output (summing the 1s for each word before sending) cuts the data sent over the network. It is valid only when the reduce operation is associative and commutative.

The shuffle is the expensive part: it is the only step where data crosses the network. Two further weaknesses led to Spark. Every job writes its output to disk, so multi-step pipelines and iterative algorithms (most machine learning) pay for disk I/O at every step. And expressing everything as map and reduce is awkward.

## Spark

### Intuition

Spark keeps the MapReduce idea of parallel operations over partitioned data and changes two things: intermediate results stay **in memory**, and the programmer gets a rich set of operations that are chained into one pipeline, which Spark plans as a whole before running anything.

### RDDs

The core abstraction is the **resilient distributed dataset (RDD)**: an immutable collection of records split into **partitions** spread over the cluster. There are two kinds of operations.

- **Transformations** (`map`, `filter`, `flatMap`, `reduceByKey`, `join`) define a new RDD from an existing one. They are **lazy**: nothing is computed. Spark only records the recipe.
- **Actions** (`count`, `collect`, `take`, `saveAsTextFile`) ask for a result. An action triggers execution of everything it depends on.

```python-norun
# PySpark. Runs on a cluster or locally with `pip install pyspark`.
lines = spark.sparkContext.textFile("hdfs:///logs/*.txt")       # an RDD of lines; nothing is read yet
counts = (lines.flatMap(lambda line: line.split())              # transformation (lazy)
               .map(lambda word: (word, 1))                     # transformation (lazy)
               .reduceByKey(lambda a, b: a + b))                # transformation (lazy), needs a shuffle
top = counts.takeOrdered(10, key=lambda pair: -pair[1])         # action: now the whole pipeline runs
```

Laziness is what lets Spark optimize. It sees the entire chain before running it, so it can fuse consecutive steps into one pass over each partition and skip work whose result is never used. The model below shows the behavior:

```python
class LazyDataset:
    """A tiny model of an RDD: transformations build a recipe; only an action runs it."""

    def __init__(self, source, steps=()):
        self.source, self.steps = source, steps

    def map(self, fn):
        return LazyDataset(self.source, self.steps + (("map", fn),))

    def filter(self, fn):
        return LazyDataset(self.source, self.steps + (("filter", fn),))

    def collect(self):                                   # the action
        out = []
        for record in self.source():                     # one pass; all steps are applied per record
            keep = True
            for kind, fn in self.steps:
                if kind == "map":
                    record = fn(record)
                elif not fn(record):
                    keep = False
                    break
            if keep:
                out.append(record)
        return out


def test_lazy_evaluation_and_lineage():
    reads = []

    def source():
        reads.append("read")
        return iter(range(6))

    squares_of_evens = LazyDataset(source).filter(lambda x: x % 2 == 0).map(lambda x: x * x)
    assert reads == []                                   # defining the pipeline did no work
    assert squares_of_evens.collect() == [0, 4, 16]
    assert reads == ["read"]
    assert squares_of_evens.collect() == [0, 4, 16]      # recomputed from the recipe (the lineage)
    assert reads == ["read", "read"]
```

That last point is also how Spark tolerates failure. Each RDD remembers its **lineage**: the chain of transformations that produced it. If a machine is lost, Spark recomputes only the lost partitions from their lineage. No replication of intermediate data is needed. The flip side is that an RDD used twice is computed twice, unless you call `cache()` (or `persist()`) to keep it in memory. Caching the training set is what makes iterative algorithms fast.

### Narrow and wide transformations

- A **narrow** transformation (`map`, `filter`) computes each output partition from one input partition. No data moves between machines.
- A **wide** transformation (`groupByKey`, `reduceByKey`, `join`, `distinct`, `sort`) needs records with the same key to meet, so data must be **shuffled** across the network.

Spark turns the recipe into a graph, cuts it into **stages** at every shuffle, and runs each stage as parallel **tasks**, one per partition. A **driver** process plans the job and **executors** on the worker machines run the tasks. Performance tuning in Spark is mostly about shuffles:

- Prefer `reduceByKey` over `groupByKey`. The first combines values on each machine before the shuffle, like a MapReduce combiner; the second ships every value across the network.
- Filter and drop columns as early as possible.
- Watch for **skew**: if one key holds a large share of the records, one task gets most of the work while the others sit idle.
- For a join of a large table with a small one, **broadcast** the small one to every executor so the large one need not be shuffled.

### DataFrames and Spark SQL

An RDD is a collection of opaque objects: Spark cannot look inside your lambda functions. A **DataFrame** is a distributed table with named, typed columns, and operations on it are **declarative**: you say what you want in terms of columns.

```python-norun
orders = spark.read.parquet("s3://bucket/orders/")
result = (orders.filter(orders.status == "shipped")
                .groupBy("country")
                .agg({"amount": "sum"}))

orders.createOrReplaceTempView("orders")                # the same query in SQL
result = spark.sql("SELECT country, SUM(amount) FROM orders WHERE status = 'shipped' GROUP BY country")
```

Because Spark can see which columns and conditions are used, its optimizer (**Catalyst**) rewrites the query the way a database optimizer does (see [CS 6360: Database Design](./cs-6360-database-design)): it pushes filters down, reads only the needed columns, and picks join strategies. With a columnar file format such as **Parquet**, it can skip entire columns and blocks on disk. The DataFrame API and SQL compile to the same plan, and both usually beat hand-written RDD code. Use DataFrames by default and RDDs only for logic that does not fit a table.

| | MapReduce | Spark RDD | Spark DataFrame |
|---|---|---|---|
| Intermediate data | Disk | Memory | Memory |
| Programming model | map and reduce functions | Many transformations on objects | Columns, SQL |
| Optimized by | Programmer | Programmer | Catalyst optimizer |
| Iterative algorithms | Slow | Fast with caching | Fast with caching |

## Stream processing

Batch processing answers questions about data that has already arrived. **Stream processing** computes over data that never stops arriving: clicks, sensor readings, transactions.

- The usual front door is a distributed log such as **Apache Kafka**, which stores events durably in order and lets consumers read at their own pace (see queues and logs in [System design fundamentals](../system-design/fundamentals)).
- Spark's **Structured Streaming** treats a stream as a table that keeps growing and runs the same DataFrame query incrementally, in small **micro-batches**. Engines such as Apache Flink process one event at a time for lower latency.
- Aggregations over an endless stream need **windows**: **tumbling** (fixed, non-overlapping, such as every 5 minutes), **sliding** (overlapping) or **session** (closed by a gap in activity).
- **Event time** is when something happened; **processing time** is when the system saw it. Events arrive late and out of order, so a **watermark** declares how long to wait for stragglers before a window is finalized.
- Delivery guarantees are **at most once**, **at least once** or **exactly once**. Exactly-once results are achieved with checkpointed state plus outputs that are safe to repeat (idempotent).

```python
def tumbling_window_counts(events, width):
    """events: (event_time_seconds, key). Count per key in fixed windows of `width` seconds."""
    counts = defaultdict(int)
    for timestamp, key in events:
        window_start = timestamp - timestamp % width
        counts[(window_start, key)] += 1
    return dict(counts)


def test_windows_use_event_time():
    events = [(3, "a"), (7, "a"), (12, "b"), (4, "a")]       # the last event arrived late, out of order
    assert tumbling_window_counts(events, 10) == {(0, "a"): 3, (10, "b"): 1}
```

For streams too large to store, the course also covers **sketches**, small summaries that answer approximately in tiny memory: Bloom filters (have I seen this before?), Count-Min (how often?) and HyperLogLog (how many distinct?).

Watermarks, lateness and checkpoints are worked through in [Batch and stream processing](../system-design/batch-and-stream-processing#time).

## Machine learning at scale

Algorithms that fit the "process every record, then combine" shape distribute well:

- **Gradient descent.** The gradient of a sum is the sum of gradients, so each partition computes the gradient on its own data, the driver adds them and updates the model. One pass over the data per step is why caching matters.
- **k-means.** Assigning each point to its nearest center is a map; recomputing each center as a mean is a reduce. See [Clustering](../ml/clustering).
- **Recommendation.** Collaborative filtering by alternating least squares factorizes the user-item matrix, solving for user factors and item factors in turn, each in parallel.
- **Association rules.** Frequent itemsets (Apriori and its successors) rely on the fact that every subset of a frequent itemset is frequent, which prunes the candidates.
- **PageRank.** Repeated multiplication of a rank vector by the link matrix, a join plus a `reduceByKey` per iteration.

Spark's **MLlib** packages these. Training large neural networks is a different problem with different tools; see [Parallelism strategies](../distributed-training/parallelism-strategies).

## Common traps

- **Expecting a transformation to run.** Nothing executes until an action. Errors in a lambda surface only then.
- **Recomputing an RDD.** Using a dataset in two actions computes it twice unless it is cached.
- **Calling `collect()` on a large dataset.** It pulls everything into the driver's memory.
- **Using `groupByKey` for aggregation.** `reduceByKey` or DataFrame aggregations combine before the shuffle.
- **Ignoring skew.** One hot key can make a job take hours while most executors are idle.
- **Many small files on HDFS.** Each costs NameNode memory and a separate task.
- **Assuming a combiner is always valid.** It is only for associative, commutative operations. An average needs sums and counts carried separately.
- **Mixing up event time and processing time.** Windows over processing time give wrong answers when events arrive late.

## Explain it simply

When you have more data than one computer can hold, you spread it across many computers. Then, instead of hauling all the data to one place to work on it, you send a small set of instructions to every computer, each does its share on the data it already holds, and the answers are combined. Because some computer is always breaking when you have thousands of them, every piece of data is stored several times, and any piece of work can simply be redone somewhere else.

MapReduce is the original, simple version of this recipe. Spark is the faster successor: it keeps data in memory between steps, and it waits until you actually ask for an answer before doing anything, so it can plan the cheapest way to get there.

**Analogy.** Counting votes in a national election. Nobody ships every ballot to the capital. Each polling station counts its own ballots (map), the tallies for each candidate are brought together (shuffle), and someone adds them up (reduce). If a station's count is lost, that one station counts again. Spark's laziness is like a contractor who listens to your whole list of renovations before picking up a tool, so that the walls are opened once instead of once per job.

## Practice questions

1. Why does HDFS use large blocks and three replicas? What does the NameNode do?
2. Describe the three phases of a MapReduce job using word count.
3. What is a combiner and when is it safe to use?
4. Why is MapReduce slow for iterative algorithms, and how does Spark fix that?
5. What is the difference between a transformation and an action? Why is lazy evaluation useful?
6. How does Spark recover a lost partition without replicating intermediate data?
7. What is the difference between narrow and wide transformations? Why does it matter?
8. Why is `reduceByKey` preferred over `groupByKey` for sums?
9. Why are DataFrames usually faster than RDDs?
10. What are tumbling windows, event time and watermarks?
11. How is gradient descent distributed across a cluster?

::: details Answers
1. Large blocks keep the metadata small and suit sequential scans of big files. Three replicas on different machines and racks survive failures, which are routine at cluster scale. The NameNode holds the directory tree and the block-to-DataNode map; clients ask it where blocks are and then talk to DataNodes directly.
2. Map: each line emits (word, 1) for every word. Shuffle: the framework groups all pairs by word, sending each word to one reducer. Reduce: each word's list of ones is summed to give its count.
3. A reduce-like function applied to each mapper's output before the shuffle to shrink the data sent over the network. It is safe when the operation is associative and commutative, such as sum, max or count.
4. Each MapReduce job reads its input from disk and writes its output to disk, so every iteration pays full I/O. Spark keeps datasets in memory across steps and lets you cache the data reused by each iteration.
5. A transformation defines a new dataset and does no work. An action requests a result and triggers execution. Laziness lets Spark see the whole pipeline first, fuse steps, and avoid computing things that are not needed.
6. Each RDD records its lineage, the transformations that produced it from stable input. Spark reruns those transformations for just the lost partitions.
7. Narrow: each output partition depends on one input partition, so no data moves. Wide: records with the same key must be brought together, which requires a shuffle across the network. Shuffles dominate cost and define stage boundaries.
8. `reduceByKey` combines values for each key within every partition before the shuffle, so far less data crosses the network. `groupByKey` sends every individual value.
9. DataFrame operations are declarative and expose their column structure, so the Catalyst optimizer can push filters down, prune columns, choose join strategies and generate efficient code. RDD lambdas are opaque to the optimizer.
10. Tumbling windows are fixed-size, non-overlapping time buckets. Event time is when an event actually occurred, as opposed to when it was processed. A watermark is the system's bound on how late events may still arrive, after which a window's result is finalized.
11. Each partition computes the gradient of the loss on its own records, the partial gradients are summed, and the driver applies the update and sends the new parameters out for the next pass.
:::

## Further reading

- [Apache Spark documentation](https://spark.apache.org/docs/latest/): the [RDD Programming Guide](https://spark.apache.org/docs/latest/rdd-programming-guide.html), the [Spark SQL, DataFrames and Datasets Guide](https://spark.apache.org/docs/latest/sql-programming-guide.html) and the [Structured Streaming Programming Guide](https://spark.apache.org/docs/latest/structured-streaming-programming-guide.html). The official source.
- [Apache Hadoop documentation: HDFS Architecture](https://hadoop.apache.org/docs/stable/hadoop-project-dist/hadoop-hdfs/HdfsDesign.html). Official description of blocks, replication and the NameNode.
- [MapReduce: Simplified Data Processing on Large Clusters](https://research.google/pubs/mapreduce-simplified-data-processing-on-large-clusters/) by Dean and Ghemawat. The original paper.
- [Resilient Distributed Datasets: A Fault-Tolerant Abstraction for In-Memory Cluster Computing](https://www.usenix.org/conference/nsdi12/technical-sessions/presentation/zaharia) by Zaharia et al. The Spark paper, open access.
- [Mining of Massive Datasets](http://www.mmds.org/) by Leskovec, Rajaraman and Ullman. Free textbook on MapReduce, streams, recommendation, frequent itemsets and PageRank.
