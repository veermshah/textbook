---
title: "Storage engines and database internals"
description: "How databases store data: logs, LSM trees, B-trees, WAL and recovery, MVCC, indexes, column stores and buffer pools, with runnable toy engines."
seoTitle: "Storage engines: LSM trees vs B-trees, WAL, MVCC"
---

# Storage engines and database internals

A **storage engine** is the part of a database that decides how data is laid out on disk and in memory, how it is found again, how concurrent transactions see it, and how it survives a crash. This chapter builds the main designs from the ground up, from an append-only log to LSM trees and B-trees, and then covers the machinery around them: write-ahead logging, multi-version concurrency control, indexes, column stores and buffer pools.

## Where this fits

[System design fundamentals](./fundamentals#indexes) summarized B-trees and LSM trees in three bullet points. [SQL in practice](./sql-in-practice) used indexes, `EXPLAIN` and isolation levels from the outside. The course notes for [Database Design](../coursework/cs-6360-database-design) cover the B+ tree shape and the ARIES recovery passes at exam level. This chapter opens the engine and explains why it is built the way it is, so that choices such as "B-tree or LSM", "why is this query not using my index" or "why does this transaction abort" can be reasoned about and not memorized.

It is also the single-node half of a pair. [Distributed systems](./distributed-systems) deals with many machines agreeing. Here we deal with one machine not losing or corrupting data. The two meet in the log: the write-ahead log that protects one node is the same stream that replication ships to others.

The order of the chapter:

1. The hardware facts that shape everything.
2. Log-structured storage: an append-only log, then SSTables and LSM trees, Bloom filters, compaction.
3. Page-oriented storage: B-trees, splits, and why they stay shallow.
4. The amplification trade-off between the two families.
5. Durability: write-ahead logging and crash recovery.
6. Concurrency: MVCC and how isolation levels are actually implemented.
7. Indexes in depth, and when the planner ignores them.
8. Column stores, compression and vectorized execution for analytics.
9. The buffer pool that sits between all of this and the disk.

## How a database uses the disk

Three hardware facts drive every design in this chapter.

**The unit of I/O is a block or page.** Disks and SSDs read and write fixed-size blocks, and databases organize their files into **pages**, typically 4 to 16 KiB (PostgreSQL uses 8 KiB, InnoDB 16 KiB). Reading one byte costs a whole page. So the cost model is "how many pages does this touch", not "how many bytes".

**Sequential access is much cheaper than random access.** On a spinning disk, each random access pays for a seek of several milliseconds, while sequential reads stream at full speed. SSDs have no seek, but the [latency table](./fundamentals#numbers-to-know) still shows a random 4 KB read costing far more per byte than a sequential megabyte. SSDs have a further quirk: flash cannot be overwritten in place. It is erased in large blocks, so the drive's firmware writes new data elsewhere and garbage-collects old blocks. Many small random writes therefore cause extra internal copying and wear. Writing large sequential chunks is kinder to an SSD too.

**Data is not durable until it is flushed.** A `write` call usually just copies data into the operating system's page cache. It reaches the device later. Only `fsync` (or an equivalent) waits until the device confirms the data is stored. A database that acknowledges a commit before an `fsync` can lose that commit in a power failure. `fsync` is slow, often a large fraction of a millisecond even on fast SSDs, so engines work hard to do few of them.

These facts split storage engines into two families:

- **Update in place.** Keep data in pages organized as a tree, and modify a page where it lives. This is the **B-tree** family: PostgreSQL, MySQL's InnoDB, SQLite, SQL Server, Oracle.
- **Log-structured.** Never modify data in place. Append changes to files, and merge files in the background. This is the **LSM tree** family: RocksDB, LevelDB, Cassandra, HBase, ScyllaDB, and the storage layers of CockroachDB and TiKV.

We start with the second family, because its simplest member is the simplest database there is.

## The simplest database: an append-only log

Imagine a key-value store that appends every `set key value` to the end of a file, and answers `get key` by scanning the file for the last line with that key. Writes are as fast as the disk can append. Reads are $O(n)$ in the size of the file, which is useless.

Add one in-memory structure: a hash map from each key to the byte offset of its latest record in the file. Now a read is one map lookup and one disk read. This is exactly the design of **Bitcask**, the original storage engine of the Riak database.

<figure>
<svg viewBox="0 0 360 218" width="360" role="img" aria-label="An in-memory hash index maps dog to offset 48, cat to 96 and eel to 144. Below, an append-only file holds cat=1 at 0, dog=7 at 48, cat=2 at 96 and eel=3 at 144. The first cat record is stale.">
  <defs><marker id="se-arr-hash" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="100" y="24" width="160" height="78" rx="4"/>
    <rect x="10" y="140" width="80" height="34" stroke-dasharray="4 3"/>
    <rect x="95" y="140" width="80" height="34"/>
    <rect x="180" y="140" width="80" height="34"/>
    <rect x="265" y="140" width="80" height="34"/>
    <path d="M135 102 L135 137" marker-end="url(#se-arr-hash)"/>
    <path d="M190 102 L218 137" marker-end="url(#se-arr-hash)"/>
    <path d="M240 102 L298 137" marker-end="url(#se-arr-hash)"/>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="13">
    <text x="112" y="52">dog → 48</text>
    <text x="112" y="72">cat → 96</text>
    <text x="112" y="92">eel → 144</text>
    <text x="50" y="162" text-anchor="middle">cat=1</text>
    <text x="135" y="162" text-anchor="middle">dog=7</text>
    <text x="220" y="162" text-anchor="middle">cat=2</text>
    <text x="305" y="162" text-anchor="middle">eel=3</text>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="180" y="16" text-anchor="middle">hash index (in memory)</text>
    <text x="10" y="134">0</text><text x="95" y="134">48</text><text x="180" y="134">96</text><text x="265" y="134">144</text>
    <text x="10" y="196">append-only data file: new records go at the end;</text>
    <text x="10" y="210">cat=1 is stale and will be dropped by compaction</text>
  </g>
</svg>
<figcaption>A log-structured hash store. The file only grows at the end. The in-memory index points at the newest record for each key, so a read is one seek.</figcaption>
</figure>

Three problems follow, and each one's fix is a building block of real engines:

- **The file grows forever**, since old versions are never overwritten. Fix: split the log into **segments**, and periodically **compact** them, rewriting only the newest value of each key into a new segment.
- **Deletes.** A delete cannot remove anything from an append-only file. It appends a special **tombstone** record. Compaction drops the key and the tombstone together.
- **Restart.** The hash map lives in memory and is lost on restart. Rebuilding it means scanning every segment. (Bitcask writes a small **hint file** per segment so it does not have to read the values.)

```python
import bisect
import hashlib
import math
import random
import struct
import zlib


class LogKV:
    """A Bitcask-style store: every write appends to a log; a dict maps key -> offset."""

    TOMBSTONE = b"\x00<deleted>"

    def __init__(self):
        self.log = bytearray()          # stands in for the data file
        self.index = {}                 # key -> offset of its latest record

    def _append(self, key, value):
        k = key.encode()
        offset = len(self.log)
        self.log += struct.pack(">II", len(k), len(value)) + k + value
        return offset

    def put(self, key, value):
        self.index[key] = self._append(key, value.encode())

    def delete(self, key):
        self._append(key, self.TOMBSTONE)      # the delete must be logged too
        self.index.pop(key, None)

    def _read_at(self, offset):
        klen, vlen = struct.unpack_from(">II", self.log, offset)
        start = offset + 8
        key = self.log[start:start + klen].decode()
        value = bytes(self.log[start + klen:start + klen + vlen])
        return key, value, start + klen + vlen

    def get(self, key):
        if key not in self.index:
            return None
        return self._read_at(self.index[key])[1].decode()   # one seek, one read

    def compact(self):
        """Rewrite only the live records. Old versions and tombstones disappear."""
        live = {key: self.get(key) for key in self.index}
        self.log, self.index = bytearray(), {}
        for key, value in live.items():
            self.put(key, value)

    def rebuild_index(self):
        """After a restart the dict is gone: scan the whole log to rebuild it."""
        self.index, offset = {}, 0
        while offset < len(self.log):
            key, value, nxt = self._read_at(offset)
            if value == self.TOMBSTONE:
                self.index.pop(key, None)
            else:
                self.index[key] = offset
            offset = nxt


def test_log_structured_hash_store():
    db = LogKV()
    for i in range(100):
        db.put("counter", str(i))           # 100 versions of one key
    db.put("user:1", "ada")
    db.delete("user:1")
    assert db.get("counter") == "99" and db.get("user:1") is None
    before = len(db.log)
    db.rebuild_index()                      # simulate a restart
    assert db.get("counter") == "99" and db.get("user:1") is None
    db.compact()
    assert db.get("counter") == "99"
    assert len(db.log) < before / 50        # 101 dead records reclaimed
```

Why is appending a good idea at all, when overwriting in place would save space? Appends are sequential writes, the fastest thing a disk does. Crash recovery is simple, because only the very end of the file can be half written. And there is no risk of a crash leaving a page that is half old and half new.

The hash index has two limits that the next design removes: **every key must fit in memory**, and **range queries are impossible**, since a hash map has no order. "All keys between `user:100` and `user:200`" means scanning everything.

## SSTables and LSM trees

Change one thing: keep each segment **sorted by key**. A sorted segment file is called a **Sorted String Table** or **SSTable**. Sorting buys three things at once:

- **Merging segments is cheap.** Compaction becomes the merge step of merge sort: read the input files side by side, always take the smallest key, and when the same key appears in several files keep the value from the newest. It is sequential I/O even when files are larger than memory.
- **The index can be sparse.** If the file is sorted, you do not need every key in memory, only the first key of each block of a few kilobytes. To find `handbag`, look up the block whose range covers it and scan that one block.
- **Range queries work.** Seek to the start of the range and read forward.

How do you produce sorted files when writes arrive in random key order? Buffer them in memory in a sorted structure (a balanced tree or a skip list) called the **memtable**. When the memtable reaches a size limit, typically tens of megabytes, write it out in key order as a new SSTable and start a fresh memtable. Every write is also appended to a **write-ahead log** first, so a crash does not lose the memtable. The log can be deleted once the memtable has been flushed.

This design is the **log-structured merge tree** (LSM tree), named in a 1996 paper by Patrick O'Neil and colleagues, and used by Google's Bigtable and its descendants.

<figure>
<svg viewBox="0 0 360 300" width="360" role="img" aria-label="LSM tree. A write goes to the write-ahead log on disk and to the memtable in memory. A full memtable is flushed to an SSTable in level 0. Compaction merges level 0 into level 1, which holds non-overlapping key ranges, and level 1 into the larger level 2.">
  <defs><marker id="se-arr-lsm" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M180 14 L180 26"/>
    <path d="M180 26 L85 26 L85 38" marker-end="url(#se-arr-lsm)"/>
    <path d="M180 26 L275 26 L275 38" marker-end="url(#se-arr-lsm)"/>
    <rect x="10" y="40" width="150" height="34" rx="4"/>
    <rect x="200" y="40" width="150" height="34" rx="16" fill="currentColor" fill-opacity="0.1"/>
    <path d="M275 74 L275 112" marker-end="url(#se-arr-lsm)"/>
    <rect x="200" y="116" width="44" height="26"/><rect x="250" y="116" width="44" height="26"/><rect x="300" y="116" width="44" height="26"/>
    <path d="M272 142 L230 184" marker-end="url(#se-arr-lsm)"/>
    <rect x="60" y="188" width="70" height="26"/><rect x="130" y="188" width="70" height="26"/><rect x="200" y="188" width="70" height="26"/><rect x="270" y="188" width="70" height="26"/>
    <path d="M200 214 L200 244" marker-end="url(#se-arr-lsm)"/>
    <rect x="60" y="248" width="280" height="26"/>
    <path d="M95 248 L95 274"/><path d="M130 248 L130 274"/><path d="M165 248 L165 274"/><path d="M200 248 L200 274"/><path d="M235 248 L235 274"/><path d="M270 248 L270 274"/><path d="M305 248 L305 274"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="85" y="62">WAL (disk)</text>
    <text x="275" y="62">memtable (RAM)</text>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="190" y="12">write</text>
    <text x="268" y="98" text-anchor="end">flush when full</text>
    <text x="10" y="134">L0: overlapping</text>
    <text x="10" y="148">SSTables</text>
    <text x="252" y="170">compact</text>
    <text x="10" y="206">L1</text>
    <text x="95" y="206" text-anchor="middle">a-f</text><text x="165" y="206" text-anchor="middle">g-m</text><text x="235" y="206" text-anchor="middle">n-s</text><text x="305" y="206" text-anchor="middle">t-z</text>
    <text x="208" y="236">compact</text>
    <text x="10" y="266">L2</text>
    <text x="10" y="292">each level is about 10 times larger than the last</text>
  </g>
</svg>
<figcaption>An LSM tree with leveled compaction. Writes touch only the log and memory. Flushes and compactions write whole sorted files sequentially. A read checks the memtable, then L0 from newest to oldest, then at most one file per deeper level.</figcaption>
</figure>

The read path is: check the memtable; then each SSTable from newest to oldest, stopping at the first one that has the key. A tombstone found first means the key is deleted. The worry is that a key that does not exist must be looked for in every file. That is what Bloom filters are for.

### Bloom filters

A **Bloom filter** is a small bit array that answers "is this key possibly in the set?" with either **definitely not** or **maybe**. It never gives a false "definitely not", and gives a false "maybe" at a rate you choose. Each SSTable carries one, and a read skips any file whose filter says definitely not.

How it works: an array of $m$ bits, all zero, and $k$ hash functions. To add a key, set the $k$ bits its hashes point to. To query, check those $k$ bits: if any is zero, the key was never added.

The false-positive rate follows from a short calculation. After inserting $n$ keys, each with $k$ hashes, a particular bit is still zero with probability

$$\left(1 - \frac{1}{m}\right)^{kn} \approx e^{-kn/m}.$$

An absent key is a false positive when all $k$ of its bits happen to be set:

$$p \approx \left(1 - e^{-kn/m}\right)^k.$$

Minimizing over $k$ gives $k = \frac{m}{n} \ln 2$, and at that optimum $p \approx 0.6185^{m/n}$. So **about 10 bits per key gives a false-positive rate under 1%**, whatever the size of the keys, and each extra 4.8 bits per key cuts it by another factor of 10.

```python
class BloomFilter:
    def __init__(self, n_items, bits_per_item=10):
        self.m = n_items * bits_per_item
        self.k = max(1, round(bits_per_item * math.log(2)))   # the optimal number of hashes
        self.bits = bytearray((self.m + 7) // 8)

    def _positions(self, key):
        digest = hashlib.blake2b(key.encode(), digest_size=16).digest()
        h1, h2 = int.from_bytes(digest[:8], "big"), int.from_bytes(digest[8:], "big")
        return [(h1 + i * h2) % self.m for i in range(self.k)]   # k hashes from two

    def add(self, key):
        for p in self._positions(key):
            self.bits[p // 8] |= 1 << (p % 8)

    def might_contain(self, key):
        return all(self.bits[p // 8] >> (p % 8) & 1 for p in self._positions(key))


def bloom_false_positive_rate(bits_per_item, k):
    return (1 - math.exp(-k / bits_per_item)) ** k


def test_bloom_filter_matches_the_formula():
    n = 5_000
    bf = BloomFilter(n, bits_per_item=10)
    for i in range(n):
        bf.add(f"key{i}")
    assert all(bf.might_contain(f"key{i}") for i in range(n))       # no false negatives
    trials = 20_000
    fp = sum(bf.might_contain(f"absent{i}") for i in range(trials)) / trials
    predicted = bloom_false_positive_rate(10, bf.k)
    assert bf.k == 7 and abs(predicted - 0.0082) < 0.0005
    assert 0.004 < fp < 0.014                                       # measured matches
```

The trick in `_positions` (deriving $k$ hash values as $h_1 + i h_2$ from two real ones) is standard and loses almost nothing in accuracy. Bloom filters only answer point lookups. A range query still has to consult every file whose key range overlaps the range.

The optimal number of hash functions is derived, and counting variants are covered, in [Randomized algorithms and probabilistic data structures](../dsa/randomized-algorithms#bloom-filters).

### A toy LSM tree

The code below puts the pieces together: a memtable, flushes to immutable sorted tables, Bloom filters, tombstones, and a compaction that merges everything into one table.

```python
TOMB = None                                  # a deletion marker


class SSTable:
    def __init__(self, items):
        self.keys = [k for k, _ in items]         # sorted, immutable once written
        self.values = [v for _, v in items]
        self.bloom = BloomFilter(max(1, len(items)))
        for k in self.keys:
            self.bloom.add(k)

    def get(self, key):
        i = bisect.bisect_left(self.keys, key)
        if i < len(self.keys) and self.keys[i] == key:
            return True, self.values[i]
        return False, None


class LSMTree:
    def __init__(self, memtable_limit=4, use_bloom=True):
        self.memtable, self.limit, self.use_bloom = {}, memtable_limit, use_bloom
        self.tables = []                          # newest last
        self.keys_written = 0                     # counts every key written to "disk"
        self.tables_probed = 0

    def put(self, key, value):
        self.memtable[key] = value                # a real engine appends to its WAL first
        if len(self.memtable) >= self.limit:
            self.flush()

    def delete(self, key):
        self.put(key, TOMB)

    def flush(self):
        if not self.memtable:
            return
        items = sorted(self.memtable.items())
        self.tables.append(SSTable(items))
        self.keys_written += len(items)
        self.memtable = {}

    def get(self, key):
        if key in self.memtable:
            return self.memtable[key]
        for table in reversed(self.tables):       # newest first: the first hit wins
            if self.use_bloom and not table.bloom.might_contain(key):
                continue
            self.tables_probed += 1
            found, value = table.get(key)
            if found:
                return value
        return None

    def compact(self):
        """Merge all tables into one. Newer values win; tombstones can now be dropped."""
        merged = {}
        for table in self.tables:                 # oldest to newest, so newer overwrite
            merged.update(zip(table.keys, table.values))
        live = sorted((k, v) for k, v in merged.items() if v is not TOMB)
        self.tables = [SSTable(live)]
        self.keys_written += len(live)


def test_lsm_reads_newest_version_and_honours_deletes():
    lsm = LSMTree()
    for i in range(20):
        lsm.put(f"k{i:02d}", f"v{i}")
    lsm.put("k03", "updated")
    lsm.delete("k05")
    lsm.flush()
    assert len(lsm.tables) == 6
    assert lsm.get("k03") == "updated" and lsm.get("k05") is None and lsm.get("k19") == "v19"
    lsm.compact()
    assert len(lsm.tables) == 1 and "k05" not in lsm.tables[0].keys
    assert lsm.get("k03") == "updated"


def test_bloom_filters_save_lsm_reads():
    probes = {}
    for use_bloom in (False, True):
        lsm = LSMTree(memtable_limit=100, use_bloom=use_bloom)
        for i in range(2_000):
            lsm.put(f"user{i}", "x")
        lsm.flush()
        for i in range(1_000):
            lsm.get(f"missing{i}")                # keys that are nowhere
        probes[use_bloom] = lsm.tables_probed
    assert probes[False] == 1_000 * 20            # every table searched for every miss
    assert probes[True] < 1_000 * 20 * 0.02       # about 1% of those
```

One detail in `compact` matters in real engines: a tombstone may only be dropped when the merge includes the oldest data. If an older file not in this merge still holds the key, dropping the tombstone would make the deleted value reappear. Here the merge includes every table, so it is safe.

### Compaction strategies

Merging everything into one file every time would rewrite the whole database constantly. Real engines merge incrementally, and the strategy is the main tuning knob of an LSM tree.

- **Size-tiered compaction** waits until there are several files of similar size and merges them into one larger file. Data is rewritten only a few times, so writes are cheap. But at any moment a key may exist in several overlapping files of each size tier, so reads may check more files, and a merge temporarily needs extra disk space for both inputs and output. Cassandra and ScyllaDB offer it, and it suits write-heavy workloads.
- **Leveled compaction**, from LevelDB and used by default in RocksDB, organizes files into levels. Level 0 holds freshly flushed files, which may overlap. From level 1 down, each level is split into files with **non-overlapping** key ranges, and each level is a fixed multiple larger than the one above (10 is the usual example). When a level exceeds its size target, one of its files is merged into the overlapping files of the next level. A point read checks at most one file per level, and little space is wasted, at the cost of rewriting data more often.

## B-trees

The B-tree, invented by Rudolf Bayer and Edward McCreight in the early 1970s, is the most widely used index structure in databases, and it takes the opposite approach: data lives in fixed-size pages arranged as a balanced tree, and pages are updated in place.

Each page is a node. An internal page holds sorted keys and pointers to child pages, and the keys divide the key space: everything less than the first key is in the first child, and so on. In a **B+ tree**, the variant databases use, internal pages only route, all the data (or pointers to rows) is in the leaves, and leaves are linked left to right so a range query can walk along them. The course notes on [B+ trees](../coursework/cs-6360-database-design#b-trees) show the shape. Here is what makes the design work.

### Fan-out, and why the tree stays shallow

A page holds many keys. With 8 KiB pages and about 16 bytes per entry (an 8-byte key and a page pointer), one internal page has a **fan-out** of about 500 children. The number of leaves grows by that factor at each level:

| Height | Leaf pages reachable with fan-out 500 |
|---|---|
| 2 | 500 |
| 3 | 250,000 |
| 4 | 125 million |
| 5 | 62.5 billion |

The guarantee that keeps the height that small, whatever order keys arrive in, comes from two rules. Every node except the root is at least half full, so each internal node below the root has at least $\lceil f/2 \rceil$ children. And the tree only grows taller at the root, so every leaf is always at the same depth. Together they give

$$h \le 1 + \log_{\lceil f/2 \rceil} \frac{n}{2},$$

so even in the worst case the height grows with the logarithm to base 250, not base 2.

There is a second, practical reason B-trees are fast: the internal levels are small. Almost all pages are leaves.

```python
def internal_page_fraction(fanout, height):
    leaves = fanout ** (height - 1)
    internal = sum(fanout ** level for level in range(height - 1))
    return internal / leaves


assert internal_page_fraction(500, 4) < 0.0021      # about 0.2% of the pages
```

A 4-level tree over 125 million leaf pages (a terabyte of 8 KiB pages) has only about 250,000 internal pages, around 2 GB, which fits in memory. So a lookup usually costs **one disk read**, for the leaf, with the path to it already cached.

### Splits

When an insert reaches a full leaf, the leaf **splits**: a new page is allocated, the upper half of the keys move to it, and a separator key is inserted into the parent to point at the new page. If the parent is full too, it splits as well, and so on upward. If the root splits, a new root is created above it, and that is the only way the tree gains a level.

<figure>
<svg viewBox="0 0 360 200" width="360" role="img" aria-label="A full leaf with keys 10, 20, 30, 40 receives 50. It splits into leaves 10, 20 and 30, 40, 50, and a new root with key 30 points to both.">
  <defs><marker id="se-arr-split" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="100" y="20" width="160" height="30"/>
    <path d="M140 20 L140 50"/><path d="M180 20 L180 50"/><path d="M220 20 L220 50"/>
    <rect x="150" y="100" width="60" height="30" fill="currentColor" fill-opacity="0.1"/>
    <rect x="30" y="160" width="100" height="30"/><path d="M80 160 L80 190"/>
    <rect x="200" y="160" width="140" height="30"/><path d="M246 160 L246 190"/><path d="M292 160 L292 190"/>
    <path d="M165 130 L100 157" marker-end="url(#se-arr-split)"/>
    <path d="M195 130 L255 157" marker-end="url(#se-arr-split)"/>
    <path d="M130 175 L197 175" marker-end="url(#se-arr-split)"/>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle">
    <text x="120" y="40">10</text><text x="160" y="40">20</text><text x="200" y="40">30</text><text x="240" y="40">40</text>
    <text x="180" y="120">30</text>
    <text x="55" y="180">10</text><text x="105" y="180">20</text>
    <text x="223" y="180">30</text><text x="269" y="180">40</text><text x="316" y="180">50</text>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="270" y="40">+ 50</text>
    <text x="10" y="14">before: a full leaf (at most 4 keys)</text>
    <text x="10" y="80">after: split, and 30 is copied up into a new root</text>
  </g>
</svg>
<figcaption>A leaf split. The new right leaf takes the upper half, and its first key is copied into the parent as the separator. Internal nodes split the same way, except the middle key moves up and does not stay below.</figcaption>
</figure>

A toy B+ tree with a maximum of 4 keys per node, small so that splits happen often:

```python
class Node:
    def __init__(self, leaf):
        self.leaf, self.keys, self.children, self.values, self.next = leaf, [], [], [], None


class BPlusTree:
    def __init__(self, max_keys=4):
        self.max_keys = max_keys
        self.root = Node(leaf=True)

    def search(self, key):
        node = self.root
        while not node.leaf:
            node = node.children[bisect.bisect_right(node.keys, key)]
        i = bisect.bisect_left(node.keys, key)
        return node.values[i] if i < len(node.keys) and node.keys[i] == key else None

    def insert(self, key, value):
        split = self._insert(self.root, key, value)
        if split:                                 # the root split: the tree grows a level
            sep, right = split
            new_root = Node(leaf=False)
            new_root.keys, new_root.children = [sep], [self.root, right]
            self.root = new_root

    def _insert(self, node, key, value):
        if node.leaf:
            i = bisect.bisect_left(node.keys, key)
            if i < len(node.keys) and node.keys[i] == key:
                node.values[i] = value
                return None
            node.keys.insert(i, key)
            node.values.insert(i, value)
        else:
            i = bisect.bisect_right(node.keys, key)
            split = self._insert(node.children[i], key, value)
            if split is None:
                return None
            sep, right = split
            node.keys.insert(i, sep)
            node.children.insert(i + 1, right)
        return self._split(node) if len(node.keys) > self.max_keys else None

    def _split(self, node):
        mid = len(node.keys) // 2
        right = Node(node.leaf)
        if node.leaf:                             # the separator is copied up
            right.keys, node.keys = node.keys[mid:], node.keys[:mid]
            right.values, node.values = node.values[mid:], node.values[:mid]
            right.next, node.next = node.next, right
            return right.keys[0], right
        sep = node.keys[mid]                      # in an internal node it moves up
        right.keys, node.keys = node.keys[mid + 1:], node.keys[:mid]
        right.children, node.children = node.children[mid + 1:], node.children[:mid + 1]
        return sep, right

    def range(self, lo, hi):
        node = self.root
        while not node.leaf:
            node = node.children[bisect.bisect_right(node.keys, lo)]
        out = []
        while node:
            for k, v in zip(node.keys, node.values):
                if k > hi:
                    return out
                if k >= lo:
                    out.append((k, v))
            node = node.next                      # follow the leaf chain
        return out

    def height(self):
        h, node = 1, self.root
        while not node.leaf:
            h, node = h + 1, node.children[0]
        return h

    def check(self):
        """Invariants: all leaves at one depth, keys sorted and in range, nodes half full."""
        depths = set()

        def walk(node, depth, lo, hi):
            assert node.keys == sorted(node.keys)
            assert all((lo is None or k >= lo) and (hi is None or k < hi) for k in node.keys)
            if node is not self.root:
                assert len(node.keys) >= self.max_keys // 2
            if node.leaf:
                depths.add(depth)
                return
            assert len(node.children) == len(node.keys) + 1
            bounds = [lo] + node.keys + [hi]
            for i, child in enumerate(node.children):
                walk(child, depth + 1, bounds[i], bounds[i + 1])

        walk(self.root, 1, None, None)
        assert len(depths) == 1


def test_first_split_by_hand():
    tree = BPlusTree(max_keys=4)
    for k in [10, 20, 30, 40, 50]:
        tree.insert(k, k)
    assert tree.root.keys == [30]
    assert [c.keys for c in tree.root.children] == [[10, 20], [30, 40, 50]]


def test_bplus_tree_splits_and_stays_shallow():
    tree = BPlusTree(max_keys=4)
    keys = list(range(1_000))
    random.Random(0).shuffle(keys)
    for k in keys:
        tree.insert(k, f"row{k}")
    tree.check()
    assert tree.search(123) == "row123" and tree.search(5_000) is None
    assert tree.range(10, 14) == [(k, f"row{k}") for k in range(10, 15)]
    # Every non-root internal node has at least 3 children, so height <= 1 + log_3(n).
    assert tree.height() <= 1 + math.log(1_000, 3)
```

Lookups, inserts and deletes are $O(\log_f n)$ page accesses. A range query is one descent plus a walk along the leaves, $O(\log_f n + r/b)$ for $r$ results with $b$ per page. Deletion (not shown) is the mirror image: a node that falls below half full borrows a key from a sibling or merges with it. Many real engines are lazy about this and let pages stay sparse until a rebuild.

### The costs of updating in place

Overwriting pages raises problems the log-structured family avoids:

- **Torn pages.** A database page (8 or 16 KiB) is larger than the unit the device writes atomically (often 4 KiB). A crash mid-write can leave a page that is half old and half new, which no log record can be applied to. PostgreSQL handles this by writing the full image of each page into the write-ahead log the first time it is modified after a checkpoint (`full_page_writes`). InnoDB writes pages to a separate **doublewrite buffer** first and copies them into place afterwards.
- **Multi-page changes.** A split modifies several pages that must all change together, so B-tree changes go through the write-ahead log described below.
- **Concurrency.** Threads traversing the tree while another splits a node need short-term locks on pages, called **latches**. A common protocol, **latch crabbing**, holds the latch on a parent only until the child is known to be safe from splitting. Variants such as the B-link tree add right-sibling pointers so readers can recover if a split happens under them.
- **Fragmentation.** After random inserts, pages are on average only about 69% full (the fraction $\ln 2$ is the classic result), so a B-tree has some empty space built in.

One alternative avoids in-place updates entirely: a **copy-on-write B-tree**, as in LMDB, never overwrites a page. A change writes new copies of the modified leaf and every page on the path up to the root, then atomically switches the root pointer. Readers holding the old root keep a consistent snapshot for free, and no write-ahead log is needed, at the cost of rewriting a whole path per transaction.

## Write, read and space amplification

The two families make different trades, and three ratios measure them:

- **Write amplification**: bytes written to the device per byte of data the application wrote.
- **Read amplification**: pages (or files) read per logical read.
- **Space amplification**: bytes stored on disk per byte of live data.

A rough estimate for leveled compaction: with a memtable of size $M$, total data $D$ and a size ratio $T$ between levels, there are about $L = \lceil \log_T (D/M) \rceil$ levels. Each byte is written once to the log and once when flushed, and then, each time it moves down a level, it is merged with roughly $T$ times as much data from the level below, which is rewritten too. That gives a write amplification on the order of $1 + L \cdot T$. Real measurements are usually lower because levels are not always full, but the order of magnitude is right.

```python
def leveled_write_amplification(total_bytes, memtable_bytes, fanout):
    levels = math.ceil(math.log(total_bytes / memtable_bytes, fanout))
    return levels, 1 + levels * fanout            # WAL + flush, then ~fanout rewrites per level


assert leveled_write_amplification(1e12, 64e6, 10) == (5, 51)
```

A terabyte with 64 MB memtables and a ratio of 10 has 5 levels, and every byte the application writes may cost tens of bytes of device writes, though all of them are large and sequential.

A B-tree's write amplification comes from a different place. Changing one 100-byte row means writing the log record and, eventually, the whole 8 KiB page: an 80-fold amplification per change, unless several changes to the same page are batched between flushes. And those page writes are random.

| | B-tree | LSM tree (leveled) | LSM tree (size-tiered) |
|---|---|---|---|
| Write cost | Random page writes, high amplification for small updates | Sequential, moderate to high amplification | Sequential, lowest amplification |
| Point read | One path, usually one disk read | Memtable plus about one file per level, Bloom filters skip most | More files to check |
| Range scan | One descent, then sequential leaves | Merge across levels | Merge across more overlapping files |
| Space | About 30% free space in pages | Low overhead | Temporary 2x during merges, more duplicates |
| Predictability | Steady | Compaction can compete with foreground work | Compaction can compete with foreground work |

You cannot minimize all three amplifications at once: lowering one raises another. That observation has been called the **RUM conjecture** (Read, Update, Memory). The practical guidance:

- **Write-heavy workloads** with many small updates (event logging, time series, messaging, metrics) favor LSM trees.
- **Read-heavy workloads** with point lookups and range scans, and a need for predictable latency, favor B-trees.
- Either is fine for most applications. Measure with your own workload: results depend heavily on key distribution, value size and hardware.

The two families also mix. MyRocks runs MySQL on RocksDB. CockroachDB stores data in Pebble, an LSM engine, under a SQL layer. And LSM engines use small B-tree-like index blocks inside each SSTable.

## Write-ahead logging and crash recovery

A database keeps recently used pages in memory (the [buffer pool](#buffer-pools)) and changes them there. Writing every changed page to disk at every commit would be slow: random writes, and many of them. But memory is lost in a crash. The **write-ahead log** (WAL) resolves this, and the [course notes](../coursework/cs-6360-database-design#write-ahead-logging) state its two rules:

1. A log record describing a change must reach disk before the changed page does.
2. All of a transaction's log records, including a commit record, must reach disk before the commit is acknowledged.

Commit then costs one sequential append and one `fsync`, and the data pages can be written lazily, in the background, in any order.

### The pieces

- **Log sequence numbers.** Every log record has an LSN, its position in the log. Each page stores the LSN of the last change applied to it. During recovery, a log record is reapplied to a page only if the page's LSN is older, which makes replay **idempotent**: running recovery twice, or crashing during recovery, is harmless.
- **Group commit.** `fsync` is expensive, so a busy database collects the commit records of many concurrent transactions and flushes them together. One `fsync` acknowledges dozens of commits. This is why throughput can be far higher than one commit per `fsync` latency.
- **Checkpoints.** Periodically, the database records which pages are dirty and how far back in the log recovery would need to start, and writes dirty pages out. The log before that point can then be recycled.
- **Redo and undo.** A database may write a dirty page from an uncommitted transaction to disk (called **steal**), and need not write a committed transaction's pages at commit (called **no-force**). Steal means recovery may need to **undo** changes on disk from transactions that never committed. No-force means it may need to **redo** committed changes that never reached their pages. ARIES, the classic algorithm, does both, in analysis, redo and undo passes. PostgreSQL's log is redo-only: because of [MVCC](#mvcc-and-how-isolation-levels-are-implemented), an aborted transaction's row versions are simply never visible, so there is nothing to undo.

The same log does more than recovery. **Physical replication** ships it to a standby that replays it continuously, which is how PostgreSQL streaming replication works and is the change log in [leader and follower replication](./fundamentals#leader-and-followers). **Point-in-time recovery** replays archived log onto a backup up to a chosen moment.

### Torn writes in the log itself

A crash can cut off the last log record half written. Every log record therefore carries its length and a checksum, and recovery stops at the first record that is incomplete or fails its checksum. Since a transaction is acknowledged only after its records are flushed, a torn record at the tail can only belong to an unacknowledged transaction, and discarding it is correct.

```python
def wal_record(key, value):
    body = f"{key}={value}".encode()
    return struct.pack(">II", len(body), zlib.crc32(body)) + body


def wal_replay(log):
    """Apply every complete, intact record; stop at the first torn or corrupt one."""
    state, offset = {}, 0
    while offset + 8 <= len(log):
        length, crc = struct.unpack_from(">II", log, offset)
        body = log[offset + 8:offset + 8 + length]
        if len(body) < length or zlib.crc32(body) != crc:
            break                                  # the tail of a write cut off by the crash
        key, value = body.decode().split("=", 1)
        state[key] = value
        offset += 8 + length
    return state


def test_wal_recovery_ignores_a_torn_tail():
    log = wal_record("a", "1") + wal_record("b", "2") + wal_record("a", "3")
    assert wal_replay(log) == {"a": "3", "b": "2"}
    torn = log + wal_record("c", "4")[:-2]         # power lost mid-append
    assert wal_replay(torn) == {"a": "3", "b": "2"}
    flipped = bytearray(log)
    flipped[-1] ^= 0xFF                            # a corrupted last record
    assert wal_replay(bytes(flipped)) == {"a": "1", "b": "2"}
```

In an LSM tree the WAL plays a narrower role: it only protects the memtable. Once the memtable is flushed as an SSTable, which is itself written and synced, that stretch of log can be deleted.

Durability also depends on the layers below the database telling the truth. In 2018 PostgreSQL developers found that on Linux, a failed `fsync` could report its error once and then mark the pages clean, so a retried `fsync` would succeed even though the data never reached the disk. PostgreSQL now treats a failed `fsync` as fatal and recovers from its log. The lesson generalizes: an engine's guarantees are only as strong as its assumptions about the file system and the device.

## MVCC and how isolation levels are implemented

The [SQL chapter](./sql-in-practice#what-goes-wrong-when-transactions-overlap) lists the anomalies that concurrent transactions can produce, and the [isolation levels](./sql-in-practice#isolation-levels) that prevent them. Here is how an engine actually provides those levels.

The classic approach is locking. Under **two-phase locking** (covered in the [course notes](../coursework/cs-6360-database-design#two-phase-locking)), a transaction takes shared locks to read and exclusive locks to write and holds them until it commits. It is serializable, but readers block writers and writers block readers, so one long report can stall every update to the rows it reads.

**Multi-version concurrency control** (MVCC) removes that conflict. A write does not overwrite a row. It creates a **new version** of it, and old versions stay around for as long as some transaction might still need them. Each transaction reads from a **snapshot**: the database as of a single moment. Readers never block writers and writers never block readers.

### Versions and visibility

PostgreSQL's design is the easiest to see. Every transaction gets an increasing ID. Every row version carries two IDs in its header:

- `xmin`: the transaction that created this version.
- `xmax`: the transaction that deleted or replaced it, or empty if it is current.

An update sets `xmax` on the old version and inserts a new version with `xmin` set to the updater. When a transaction starts (or, at read committed, when each statement starts), it takes a snapshot: in effect, the set of transactions that had committed by then. A version is **visible** to that snapshot if its creator is in the set and its deleter is not.

<figure>
<svg viewBox="0 0 360 200" width="360" role="img" aria-label="Two versions of row x. Version 1: value 1, xmin 1, xmax 3. Version 2: value 2, xmin 3, no xmax. Transaction 2, whose snapshot contains only transaction 1, sees value 1. Transaction 4, whose snapshot contains 1 and 3, sees value 2.">
  <defs><marker id="se-arr-mvcc" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="20" y="30" width="140" height="64" rx="4"/>
    <rect x="200" y="30" width="140" height="64" rx="4" fill="currentColor" fill-opacity="0.1"/>
    <path d="M160 62 L197 62" marker-end="url(#se-arr-mvcc)"/>
    <path d="M90 142 L90 97" marker-end="url(#se-arr-mvcc)"/>
    <path d="M270 142 L270 97" marker-end="url(#se-arr-mvcc)"/>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="13">
    <text x="32" y="52">x = 1</text><text x="32" y="70">xmin 1</text><text x="32" y="88">xmax 3</text>
    <text x="212" y="52">x = 2</text><text x="212" y="70">xmin 3</text><text x="212" y="88">xmax -</text>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="180" y="20">versions of row x</text>
    <text x="90" y="160">T2, snapshot {1}</text><text x="90" y="176">sees x = 1</text>
    <text x="270" y="160">T4, snapshot {1, 3}</text><text x="270" y="176">sees x = 2</text>
  </g>
</svg>
<figcaption>MVCC visibility. Transaction 3 replaced x. T2 started before T3 committed, so T3 is not in its snapshot: it still sees the old version. T4 started later and sees the new one. Both read without waiting.</figcaption>
</figure>

Other engines store versions differently with the same effect. InnoDB and Oracle update the row in place and keep the previous values in an **undo log**. A reader whose snapshot is older than the row follows the undo chain backward to rebuild the version it should see.

The toy below keeps versions per key with `xmin` and `xmax`. To keep it short, a transaction buffers its writes and installs them when it commits.

```python
class Abort(Exception):
    pass


class Version:
    def __init__(self, value, xmin):
        self.value, self.xmin, self.xmax = value, xmin, None   # created by xmin, ended by xmax


class MVCCStore:
    def __init__(self):
        self.versions = {}          # key -> list of Version, oldest first
        self.committed = set()      # ids of committed transactions
        self.active = {}            # id -> Transaction
        self.next_id = 1

    def begin(self, serializable=False):
        txn = Transaction(self, self.next_id, serializable)
        self.next_id += 1
        self.active[txn.id] = txn
        return txn

    def vacuum(self):
        """Drop versions that no running or future transaction can ever see."""
        snapshots = [t.snapshot for t in self.active.values()] or [self.committed]
        removed = 0
        for key, chain in self.versions.items():
            keep = [v for v in chain
                    if v.xmax is None or not all(v.xmax in s for s in snapshots)]
            removed += len(chain) - len(keep)
            self.versions[key] = keep
        return removed


class Transaction:
    def __init__(self, store, txid, serializable):
        self.store, self.id, self.serializable = store, txid, serializable
        self.snapshot = frozenset(store.committed)     # who had committed when I began
        self.writes, self.reads = {}, set()

    def visible(self, v):
        return v.xmin in self.snapshot and (v.xmax is None or v.xmax not in self.snapshot)

    def read(self, key):
        self.reads.add(key)
        if key in self.writes:
            return self.writes[key]
        for v in reversed(self.store.versions.get(key, [])):
            if self.visible(v):
                return v.value
        return None

    def write(self, key, value):
        self.writes[key] = value                       # buffered until commit

    def changed_since_snapshot(self, key):
        return any(v.xmin not in self.snapshot for v in self.store.versions.get(key, []))

    def commit(self):
        store = self.store
        del store.active[self.id]
        # Snapshot isolation: first committer wins on write-write conflicts.
        if any(self.changed_since_snapshot(k) for k in self.writes):
            raise Abort("write-write conflict")
        # Serializable (by validation): also abort if anything I read has changed.
        if self.serializable and any(self.changed_since_snapshot(k) for k in self.reads):
            raise Abort("read set changed")
        for key, value in self.writes.items():
            chain = store.versions.setdefault(key, [])
            for v in chain:
                if v.xmax is None:
                    v.xmax = self.id                   # the old version ends here
            chain.append(Version(value, xmin=self.id))
        store.committed.add(self.id)


def mvcc_with(**rows):
    store = MVCCStore()
    setup = store.begin()
    for k, v in rows.items():
        setup.write(k, v)
    setup.commit()
    return store


def test_readers_see_a_stable_snapshot():
    store = mvcc_with(x=1)
    reader = store.begin()
    writer = store.begin()
    writer.write("x", 2)
    writer.commit()
    assert reader.read("x") == 1                   # still the snapshot from its start
    assert store.begin().read("x") == 2            # a new transaction sees the new value
    assert [(v.value, v.xmin, v.xmax) for v in store.versions["x"]] == [(1, 1, 3), (2, 3, None)]
```

### Snapshot isolation and lost updates

Reading from a snapshot prevents dirty reads, non-repeatable reads and (for a whole transaction) phantoms in what it reads. Add one rule for writes and you get **snapshot isolation**: if two concurrent transactions write the same row, only the first to commit succeeds, and the other aborts. That rule prevents the **lost update**:

```python
def test_snapshot_isolation_prevents_lost_updates():
    store = mvcc_with(stock=5)
    a, b = store.begin(), store.begin()
    a.write("stock", a.read("stock") - 1)
    b.write("stock", b.read("stock") - 1)
    a.commit()
    try:
        b.commit()
        assert False, "b should abort"
    except Abort:
        pass
    assert store.begin().read("stock") == 4        # b retries and will read 4
```

This is what PostgreSQL's **repeatable read** level is. (PostgreSQL detects the conflict slightly earlier: the second writer waits for the first, and gets the error "could not serialize access due to concurrent update" if the first commits.) Its **read committed** level, the default, takes a fresh snapshot for every statement, so each statement sees the latest committed data, and an `UPDATE` that finds its row changed by a concurrent commit re-checks its `WHERE` condition against the new version and carries on.

MySQL's InnoDB uses the same words for different behavior. Its repeatable read gives plain `SELECT`s a snapshot, but `UPDATE`, `DELETE` and locking reads act on the latest committed version of the row, and it does not abort on the lost-update pattern the way PostgreSQL does. The name of an isolation level is not enough: read the database's own documentation of what it does.

### Write skew

Snapshot isolation is still not serializable. Its classic failure is **write skew**: two transactions read the same data, each decides based on it, and each writes a *different* row, so the first-committer rule never fires. Two doctors are on call, the rule is that at least one must stay, and both ask to go off call at the same moment:

```python
def oncall_scenario(serializable):
    store = mvcc_with(alice=True, bob=True)        # rule: at least one doctor on call
    t1, t2 = store.begin(serializable), store.begin(serializable)
    for t, me in ((t1, "alice"), (t2, "bob")):
        if t.read("alice") + t.read("bob") >= 2:   # "someone else is on call, I can leave"
            t.write(me, False)
    outcomes = []
    for t in (t1, t2):
        try:
            t.commit()
            outcomes.append("committed")
        except Abort:
            outcomes.append("aborted")
    final = store.begin()
    return outcomes, final.read("alice") + final.read("bob")


def test_write_skew_under_snapshot_isolation_and_its_fix():
    assert oncall_scenario(serializable=False) == (["committed", "committed"], 0)  # rule broken
    assert oncall_scenario(serializable=True) == (["committed", "aborted"], 1)
```

Under snapshot isolation both commit and nobody is on call. No serial order could produce that: whichever ran second would have seen only one doctor and stayed.

How engines reach real **serializability**:

- **Validation**, as in the toy: at commit, abort if anything the transaction *read* has been changed by a transaction that committed since its snapshot. This is optimistic concurrency control. It is correct but conservative, aborting some transactions that were actually harmless.
- **Serializable snapshot isolation** (SSI), which PostgreSQL uses for its serializable level. It runs transactions under snapshot isolation and additionally tracks read-write dependencies between concurrent transactions ("T1 read something T2 then overwrote"). Every anomaly snapshot isolation allows involves a cycle containing two consecutive such dependencies, so the engine aborts a transaction when that pattern appears. It aborts far fewer transactions than plain validation, and readers still never block.
- **Two-phase locking**, which MySQL uses at serializable by turning plain reads into locking reads.
- **Actual serial execution**: SQLite allows one writer at a time, and some in-memory databases run all transactions on one thread.

Without serializable isolation, the application can fix write skew itself. If the rows the decision depends on exist, lock them with `SELECT ... FOR UPDATE` so the second transaction waits for the first. If the conflict is about rows that do not exist yet (two bookings for the same room and time, each checking that no booking exists), there is nothing to lock: that is write skew through a **phantom**. Then use a unique constraint, or create a row that represents the thing being contended for so it can be locked, or use serializable isolation and retry aborted transactions. The [SQL chapter's practice questions](./sql-in-practice#practice-questions) walk through the seat-booking version.

### Garbage: vacuum

Old versions must eventually be removed, and that is only safe once no running transaction's snapshot can see them.

```python
def test_vacuum_reclaims_dead_versions():
    store = mvcc_with(x=0)
    old_reader = store.begin()
    for i in range(1, 6):
        t = store.begin()
        t.write("x", i)
        t.commit()
    assert len(store.versions["x"]) == 6
    assert store.vacuum() == 0                 # the old reader can still see version 0
    assert old_reader.read("x") == 0
    old_reader.commit()
    assert store.vacuum() == 5                 # now only the newest version is needed
    assert store.begin().read("x") == 5
```

The test shows the operational consequence: **one long-running transaction prevents cleanup for the whole database.** Tables and indexes fill with dead versions (bloat), and every scan reads past them. PostgreSQL runs `VACUUM` (usually automatically) to reclaim them, and InnoDB runs a purge thread over its undo log. PostgreSQL also uses vacuum to "freeze" old rows, because its transaction IDs are 32-bit and would otherwise wrap around.

## Indexes in depth

[Fundamentals](./fundamentals#indexes) and [SQL in practice](./sql-in-practice#indexes-and-explain) cover what an index is and how to read a plan. This section explains the mechanics that decide what an index can and cannot do.

### Where the rows live

There are two ways to organize a table, and they change what an index lookup costs.

- **Heap table** (PostgreSQL). Rows live in an unordered heap of pages. Every index, including the primary key, is a separate B-tree whose entries point at a row's physical location (page number and slot). A lookup is an index descent plus one heap page read. An update that moves a row to a new location would have to update every index. PostgreSQL avoids this in the common case with **heap-only tuples**: if no indexed column changed and the new version fits on the same page, the indexes keep pointing at the old slot, which forwards to the new version.
- **Clustered table** (InnoDB, and SQL Server's clustered indexes). The table *is* a B+ tree on the primary key, with the full rows in its leaves. A primary-key lookup is a single descent, and primary-key range scans read rows in order. Secondary index entries store the **primary key**, not a physical location, so a secondary lookup is two descents: one in the secondary index to find the key, one in the table to find the row. This is why a long primary key makes every secondary index larger, and why random primary keys (such as UUIDv4) scatter inserts across the whole tree.

### Covering indexes

If an index contains every column a query needs, the engine can answer from the index alone, an **index-only scan**. SQL in practice showed SQLite reporting a `COVERING INDEX`. Some databases let you add non-key columns to an index purely for this purpose (`INCLUDE` in PostgreSQL and SQL Server), so they are stored in the leaves but do not affect the sort order.

In PostgreSQL there is a twist that follows from MVCC: index entries do not record which transactions can see them. An index-only scan must still check visibility, which it can skip only for heap pages marked all-visible in the **visibility map**, which vacuum maintains. On a table with many recent changes, an "index-only" scan may still visit the heap.

### Composite indexes are sorted tuples

The leading-column rule stops being a rule to memorize once you see a composite index as what it is: a sorted list of tuples. An index on `(user_id, day)` is sorted by `user_id`, and by `day` only within each user.

```python
def test_composite_index_is_a_sorted_list_of_tuples():
    posts = [(user, day, f"post{user}-{day}") for user in range(100) for day in range(50)]
    index = sorted(posts)                                   # INDEX ON (user_id, day)

    # user_id = 42 AND day >= 45: one binary search, then read a contiguous run.
    lo = bisect.bisect_left(index, (42, 45))
    hi = bisect.bisect_left(index, (43,))
    assert [pid for _, _, pid in index[lo:hi]] == [f"post42-{d}" for d in range(45, 50)]
    assert hi - lo == 5

    # day = 7 alone: matching entries are scattered through the whole index.
    matches = [i for i, (_, day, _) in enumerate(index) if day == 7]
    assert len(matches) == 100 and matches[-1] - matches[0] > 4_900
```

The general rule that falls out: an index can serve **equality conditions on a prefix of its columns, then at most one range condition on the next column**, and it returns rows sorted by the remaining columns. After a range condition, later columns are no longer sorted within the matching run, so they can only be filtered, not searched. Some databases can do a **skip scan** (jump to each distinct value of the leading column and search within it), which helps when the leading column has few distinct values, but it is not something to design around.

### When the planner does not use an index

| Situation | Why the index does not help | Typical fix |
|---|---|---|
| The condition applies a function to the column (`lower(email) = ...`) | The index is sorted by `email`, not by `lower(email)` | An expression index on `lower(email)` |
| The column is compared with a value of another type | An implicit cast is applied to the column, which is the previous row in disguise | Compare with the right type |
| `LIKE '%term'` | The pattern does not fix a prefix, so there is no place to start in sorted order | A trigram or full-text index |
| The leading column of a composite index is not constrained | See the tuples above | A different column order, or a second index |
| `OR` across different columns | One sorted order cannot serve both conditions | Separate indexes combined (bitmap OR), or `UNION` |
| The condition matches a large fraction of the table | Many random page reads cost more than one sequential scan | None needed: the scan is the right plan |
| The table statistics are stale | The planner misjudges how many rows match | `ANALYZE` |

The first and a related case, a partial index, in SQLite:

```python
import sqlite3


def test_expression_and_partial_indexes_in_sqlite():
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT, status TEXT);
        CREATE INDEX users_email ON users (email);
    """)

    def plan(sql):
        return " | ".join(row[3] for row in db.execute("EXPLAIN QUERY PLAN " + sql))

    by_lower = "SELECT id FROM users WHERE lower(email) = 'ada@example.com'"
    assert plan(by_lower).startswith("SCAN")              # the function hides the column
    db.execute("CREATE INDEX users_email_lower ON users (lower(email))")
    assert plan(by_lower).startswith("SEARCH") and "users_email_lower" in plan(by_lower)

    # A partial index covers only the rows that match its WHERE clause: if 1% of users
    # are pending, it is about 1% of the size, and the query reads only that.
    pending = "SELECT id FROM users WHERE status = 'pending'"
    db.execute("CREATE INDEX users_pending ON users (id) WHERE status = 'pending'")
    assert "users_pending" in plan(pending)
```

The large-fraction row deserves a number, because it surprises people. A planner compares estimated costs. PostgreSQL's defaults price a random page read at 4 units and a sequential one at 1. Take a table of a million rows, 100 rows per page, so 10,000 pages. A full scan costs about 10,000 units. Fetching each matching row through an index costs a random page read per row in the worst case. The index stops paying off at about 2,500 rows, a quarter of one percent of the table.

```python
def crossover_rows(n_rows, rows_per_page, seq_page_cost=1.0, random_page_cost=4.0):
    scan_cost = n_rows / rows_per_page * seq_page_cost
    return scan_cost / random_page_cost             # rows at which index cost equals scan cost


assert crossover_rows(1_000_000, 100) == 2_500      # 0.25% of the table
```

Real planners refine this: if the table is physically sorted like the index (high **correlation**), consecutive matches share pages and the index stays cheap for much larger fractions, and PostgreSQL's bitmap scans sort the row locations before fetching them. But the shape of the answer holds: an index is for finding a small fraction of rows.

### Other kinds of index

B-trees serve equality, ranges and sorting on scalar values. Other data needs other structures:

- An **inverted index** maps each word (or array element, or JSON key) to the list of rows containing it. It powers full-text search (PostgreSQL's GIN, Elasticsearch's Lucene segments, which are themselves log-structured).
- **Spatial indexes** such as R-trees group nearby objects into nested bounding rectangles, for "everything within this map area".
- A **block range index** (PostgreSQL's BRIN) stores only the minimum and maximum value for each range of, say, 128 pages. It is tiny and very effective when the column is correlated with the physical order, such as an insert timestamp. It is the same idea as the zone maps of column stores, below.
- Vector indexes for nearest-neighbor search over embeddings are covered in [retrieval and vector search](../llms/retrieval-and-vector-search).

## Column stores and analytics

Everything so far was designed for **OLTP** (online transaction processing): many small transactions, each touching a few rows by key. Analytics is a different workload, **OLAP** (online analytical processing): few large queries, each scanning millions of rows but only a few columns, and aggregating them.

| | OLTP | OLAP |
|---|---|---|
| Typical query | Fetch or update a few rows by key | Aggregate over millions of rows |
| Columns touched | Most columns of a few rows | A few columns of many rows |
| Writes | Many small, concurrent | Bulk loads, append-mostly |
| Bottleneck | Seek latency, concurrency | Bytes scanned, CPU per row |
| Layout | Rows together (row store) | Columns together (column store) |
| Examples | PostgreSQL, MySQL, DynamoDB | ClickHouse, DuckDB, Snowflake, BigQuery, Parquet files |

### Storing columns, not rows

A **column store** keeps all the values of one column together, in the same row order in every column file. A query that sums `amount` over a date range reads only the `day` and `amount` columns and never touches the rest.

<figure>
<svg viewBox="0 0 360 180" width="360" role="img" aria-label="The same three rows stored two ways. In the row store, day, country and amount of row 1 come first, then row 2, then row 3; the amount cells are scattered. In the column store, all days come first, then all countries, then all amounts; the amount cells are contiguous.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="40" width="36" height="30"/><rect x="46" y="40" width="36" height="30"/><rect x="82" y="40" width="36" height="30" fill="currentColor" fill-opacity="0.18"/>
    <rect x="124" y="40" width="36" height="30"/><rect x="160" y="40" width="36" height="30"/><rect x="196" y="40" width="36" height="30" fill="currentColor" fill-opacity="0.18"/>
    <rect x="238" y="40" width="36" height="30"/><rect x="274" y="40" width="36" height="30"/><rect x="310" y="40" width="36" height="30" fill="currentColor" fill-opacity="0.18"/>
    <rect x="10" y="120" width="36" height="30"/><rect x="46" y="120" width="36" height="30"/><rect x="82" y="120" width="36" height="30"/>
    <rect x="124" y="120" width="36" height="30"/><rect x="160" y="120" width="36" height="30"/><rect x="196" y="120" width="36" height="30"/>
    <rect x="238" y="120" width="36" height="30" fill="currentColor" fill-opacity="0.18"/><rect x="274" y="120" width="36" height="30" fill="currentColor" fill-opacity="0.18"/><rect x="310" y="120" width="36" height="30" fill="currentColor" fill-opacity="0.18"/>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle">
    <text x="28" y="60">d1</text><text x="64" y="60">c1</text><text x="100" y="60">a1</text>
    <text x="142" y="60">d2</text><text x="178" y="60">c2</text><text x="214" y="60">a2</text>
    <text x="256" y="60">d3</text><text x="292" y="60">c3</text><text x="328" y="60">a3</text>
    <text x="28" y="140">d1</text><text x="64" y="140">d2</text><text x="100" y="140">d3</text>
    <text x="142" y="140">c1</text><text x="178" y="140">c2</text><text x="214" y="140">c3</text>
    <text x="256" y="140">a1</text><text x="292" y="140">a2</text><text x="328" y="140">a3</text>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="10" y="30">row store: row 1, then row 2, then row 3</text>
    <text x="10" y="110">column store: all days, all countries, all amounts</text>
    <text x="10" y="172">shaded: the bytes SUM(amount) must read</text>
  </g>
</svg>
<figcaption>The same table laid out by row and by column. A query over one column reads scattered pieces of every page in a row store, and one contiguous run in a column store.</figcaption>
</figure>

For a fact table with 100 columns where a query uses 3, the saving is direct:

```python
def bytes_scanned(n_rows, n_columns, columns_used, bytes_per_value=8):
    row_store = n_rows * n_columns * bytes_per_value
    column_store = n_rows * columns_used * bytes_per_value
    return row_store, column_store


assert bytes_scanned(1_000_000_000, 100, 3) == (800 * 10**9, 24 * 10**9)
```

800 GB against 24 GB, before any compression.

### Compression

A column holds values of one type, often with few distinct values or long runs, so it compresses far better than rows do. The standard encodings:

- **Dictionary encoding**: replace each value with a small integer code into a table of distinct values. Five country codes need 3 bits, not a string each.
- **Run-length encoding** (RLE): store (value, count) pairs. Excellent when the table is sorted by that column.
- **Bit packing** and **frame of reference**: store integers in only as many bits as their range needs, relative to a base value.
- **Delta encoding**: store differences between consecutive values, which are small for sorted columns such as timestamps.

Sort order is therefore a design decision: sorting a table by the column most often filtered on makes that column compress into a handful of runs and makes range filters cheap.

```python
import numpy as np

rng = np.random.default_rng(0)
N_ROWS = 200_000
day = np.sort(rng.integers(0, 365, N_ROWS)).astype(np.int32)        # table sorted by day
country = rng.choice(np.array(["BR", "DE", "IN", "JP", "US"]), N_ROWS)
amount = rng.integers(1, 10_000, N_ROWS).astype(np.int64)


def rle_encode(column):
    starts = np.concatenate(([0], np.flatnonzero(np.diff(column)) + 1))
    lengths = np.diff(np.concatenate((starts, [len(column)])))
    return column[starts], lengths


def test_run_length_and_dictionary_encoding():
    values, lengths = rle_encode(day)
    assert np.array_equal(np.repeat(values, lengths), day)            # lossless
    assert len(values) == 365
    assert day.nbytes / (values.nbytes + lengths.nbytes) > 50          # 800 KB to about 4 KB

    dictionary, codes = np.unique(country, return_inverse=True)
    codes = codes.astype(np.uint8)
    assert list(dictionary) == ["BR", "DE", "IN", "JP", "US"]
    assert np.array_equal(dictionary[codes], country)
    assert country.nbytes / codes.nbytes == 8                          # 8-byte strings to 1 byte
```

Compression also speeds up queries, not just storage: fewer bytes come off disk, more data fits in memory and cache, and some operations run directly on compressed data. A filter `country = 'IN'` becomes "code equals 2", an integer comparison. A sum over an RLE column is the sum of value times count.

Column files also keep small summaries per block, such as the minimum and maximum value (**zone maps**, or row-group statistics in Parquet). A query for `day BETWEEN 90 AND 180` skips every block whose range does not overlap, without reading it.

### Vectorized execution

Reading fewer bytes moves the bottleneck to the CPU. The traditional query engine uses the **iterator** (or Volcano) model: each operator has a `next()` method that returns one row, so a plan of scan, filter and sum makes several function calls and branches per row. For OLTP queries that touch ten rows, that overhead is irrelevant. For a billion rows it dominates.

**Vectorized execution**, introduced in the MonetDB/X100 research system, makes each operator process a batch of values at a time, typically around a thousand from one column. The inner loop is then a tight loop over an array of one type: no per-row function calls, few unpredictable branches, data that fits in the CPU cache, and loops the compiler can turn into SIMD instructions. NumPy is the same idea in Python, which makes the contrast easy to see:

```python
def revenue_tuple_at_a_time(rows, first_day, last_day, where_country):
    total = 0
    for d, c, a in rows:                       # one row flows through the plan at a time
        if first_day <= d <= last_day and c == where_country:
            total += a
    return total


def revenue_vectorized(first_day, last_day, where_country):
    mask = (day >= first_day) & (day <= last_day) & (country == where_country)
    return int(amount[mask].sum())             # whole columns per operation


def test_vectorized_and_row_at_a_time_agree():
    rows = list(zip(day.tolist(), country.tolist(), amount.tolist()))
    assert revenue_tuple_at_a_time(rows, 90, 180, "IN") == revenue_vectorized(90, 180, "IN")
```

Time the two with `timeit` on your own machine: the vectorized version is typically faster by more than an order of magnitude, for the same reasons a vectorized engine beats a row-at-a-time one. The other main approach, used by HyPer and Umbra, is to **compile** each query plan into machine code that fuses the operators into one loop. Both aim to spend the CPU on data, not on interpretation.

### Writing to a column store

Column layout makes single-row inserts expensive: one new row touches every column file, and compressed, sorted files cannot be modified in place. Column stores therefore borrow the LSM idea. New rows go into a small write-optimized store (in memory, or row-oriented), and are periodically sorted, compressed and merged into the column files in large batches. This is why analytics systems prefer bulk loads and why their updates and deletes are often implemented as appended markers merged later.

Many organizations run both kinds of system: OLTP databases serve the application, and their data is copied (by batch extract jobs or by streaming the change log) into a column-oriented warehouse for analysis. The [Big Data course notes](../coursework/cs-6350-big-data) cover the distributed processing engines, such as Spark, that sit on top of columnar files like Parquet.

## Buffer pools

Between the storage structures and the disk sits the **buffer pool**: a fixed region of memory divided into page-sized **frames**, plus a table mapping page IDs to frames. Every page access goes through it.

- **Fetch.** If the page is in a frame, return it (a hit). Otherwise choose a frame to reuse, read the page from disk into it, and return it.
- **Pin.** While a thread is using a page, its **pin count** is above zero, and the page must not be evicted under it.
- **Dirty.** A modified page is marked dirty. Before its frame is reused, it must be written back, and, by the WAL rule, only after the log records for its changes are on disk.

Choosing a victim is a cache eviction problem, and the [LRU cache](./fundamentals#eviction) from fundamentals is the starting point. Most engines use an approximation called **clock**: frames sit in a circle, each with a reference bit set on access. A "hand" sweeps the circle. A frame whose bit is set gets a second chance (the bit is cleared and the hand moves on). A frame whose bit is clear, and which is not pinned, is evicted. It gives LRU-like behavior without reordering a list on every access.

```python
class BufferPool:
    """Caches disk pages in a fixed number of frames, evicting with the clock algorithm."""

    def __init__(self, n_frames, disk):
        self.n_frames, self.disk = n_frames, disk
        self.frames = []                  # list of dicts: page, data, pins, dirty, ref
        self.hand = 0
        self.hits = self.disk_reads = self.disk_writes = 0

    def _find(self, page):
        return next((f for f in self.frames if f["page"] == page), None)

    def fetch(self, page):
        frame = self._find(page)
        if frame:
            self.hits += 1
        else:
            if len(self.frames) == self.n_frames:
                self._evict()
            self.disk_reads += 1
            frame = {"page": page, "data": self.disk[page], "pins": 0, "dirty": False, "ref": False}
            self.frames.append(frame)
        frame["pins"] += 1               # in use: must not be evicted
        frame["ref"] = True
        return frame

    def unpin(self, frame, dirty=False):
        frame["pins"] -= 1
        frame["dirty"] |= dirty

    def _evict(self):
        for _ in range(2 * len(self.frames)):           # at most two sweeps of the clock
            self.hand %= len(self.frames)
            frame = self.frames[self.hand]
            if frame["pins"] == 0 and not frame["ref"]:
                if frame["dirty"]:
                    self.disk[frame["page"]] = frame["data"]   # write back before reuse
                    self.disk_writes += 1
                self.frames.pop(self.hand)
                return
            frame["ref"] = False                        # second chance
            self.hand += 1
        raise RuntimeError("every frame is pinned")


def test_buffer_pool_pins_and_writes_back():
    disk = {p: f"page {p}" for p in range(10)}
    pool = BufferPool(3, disk)
    f0 = pool.fetch(0)
    f0["data"] = "page 0, edited"
    pool.unpin(f0, dirty=True)
    pinned = pool.fetch(1)                              # held by a running query
    for p in (2, 3, 4, 5):
        pool.unpin(pool.fetch(p))
    assert disk[0] == "page 0, edited" and pool.disk_writes == 1
    assert pool._find(1) is pinned                      # never evicted while pinned
    pool.unpin(pool.fetch(5))
    assert pool.hits == 1
```

A real buffer pool uses a hash table for `_find` and latches for concurrent access. The policy question it must also answer is **sequential flooding**. A large table scan reads each page once and never again, yet plain LRU treats every page it reads as the most valuable thing in memory, and evicts the hot pages that other queries need. Worse, a scan that loops over slightly more pages than the pool holds gets no hits at all:

```python
from collections import OrderedDict


def lru_hit_rate(capacity, accesses):
    cache, hits = OrderedDict(), 0
    for page in accesses:
        if page in cache:
            hits += 1
            cache.move_to_end(page)
        else:
            cache[page] = True
            if len(cache) > capacity:
                cache.popitem(last=False)
    return hits / len(accesses)


def test_sequential_flooding():
    loop_of_11 = list(range(11)) * 20
    assert lru_hit_rate(10, loop_of_11) == 0.0          # each page evicted just before reuse
    assert lru_hit_rate(10, list(range(10)) * 20) == 0.95
```

Engines defend against this in several ways. PostgreSQL gives large sequential scans a small private ring of buffers, so a scan recycles its own few frames. InnoDB inserts newly read pages into the middle of its LRU list, not the head, so a page must be accessed again before it can displace established hot pages. Policies such as **LRU-K** rank pages by the time of their $K$-th most recent access, which a once-read scan page never has.

A last design question is whether to use the operating system's page cache at all. InnoDB is usually configured with direct I/O and manages all of its memory itself. PostgreSQL deliberately uses buffered I/O and relies on the OS cache as a second level. Mapping the database file into memory with `mmap` and letting the OS do everything is tempting and simple, but it takes away control of when pages are written (which the WAL rule needs) and which are evicted, and most engine designers avoid it for that reason. LMDB is the notable exception, made workable by its copy-on-write design.

The operating-system side of this choice is in [The page cache and mmap](../systems-and-theory/operating-systems#the-page-cache-and-mmap).

## Putting it together

The life of one `UPDATE accounts SET balance = balance - 30 WHERE id = 7` in a B-tree engine like PostgreSQL:

1. The planner chooses the primary-key index. The executor descends it through the buffer pool (internal pages are cached, the leaf may need one read) and finds the row's location.
2. The heap page is fetched and pinned. Under MVCC, a new row version is written with `xmin` set to this transaction, and the old version's `xmax` is set.
3. A WAL record describing the change is appended to the in-memory log buffer, and the page is marked dirty with that record's LSN.
4. At `COMMIT`, the log is flushed up to the commit record, possibly in one group `fsync` with other transactions, and only then is success returned.
5. Later, a checkpoint or the background writer writes the dirty page. Later still, vacuum removes the old version once no snapshot can see it.

The same write in an LSM engine like RocksDB: append to the WAL, insert into the memtable, acknowledge. Some time later, flush the memtable as an SSTable with its Bloom filter. Later still, compaction merges it down the levels, and the old value disappears in the merge.

## Common traps

- **Assuming `write` means durable.** Only `fsync` (or an equivalent) is. And the engine must handle `fsync` failure correctly.
- **Choosing LSM or B-tree by slogan.** "LSM for writes, B-tree for reads" is a starting point. Key distribution, value size, update pattern and hardware all change the answer. Benchmark the real workload.
- **Ignoring compaction.** An LSM store that cannot compact as fast as data arrives accumulates files, reads slow down, and eventually writes are throttled. Leave I/O headroom.
- **Dropping tombstones too early.** A tombstone may only be removed once no older file can still contain the deleted key, or the data comes back.
- **Long-running transactions under MVCC.** They hold back vacuum or purge for the whole database and cause bloat.
- **Trusting isolation level names.** Repeatable read means snapshot isolation in PostgreSQL and something different in InnoDB. Neither prevents write skew.
- **Forgetting to retry.** Serializable and snapshot isolation abort transactions by design. Code that does not retry turns correctness into errors.
- **Random primary keys on a clustered table.** UUIDv4 keys scatter inserts across the B-tree, splitting pages everywhere and filling the buffer pool with half-empty pages. A time-ordered key keeps inserts at the right edge.
- **Expecting an index to help a query that returns much of the table.** Past a small fraction of rows, a sequential scan is cheaper.
- **Wrapping an indexed column in a function or cast.** The index is sorted by the column, not by the expression. Use an expression index or rewrite the condition.
- **Running analytics on the OLTP database.** Full scans pollute the buffer pool and compete for I/O with user traffic. Use a replica or a column store.

## Explain it simply

Think of a database as a very organized office that has to file papers fast, find them fast, and never lose one even if the power goes out.

One kind of office (the B-tree) keeps a perfectly organized filing cabinet, with a few index drawers that tell you which drawer holds which range of names. Finding anything takes a couple of drawer openings, but filing a new paper means opening the right drawer and squeezing it in, and when a drawer overflows it has to be split in two. The other kind of office (the LSM tree) just stacks new papers in an inbox tray, and when the tray is full someone sorts it and puts the sorted pile on a shelf. Filing is instant. Finding something means checking the tray and then several sorted piles, so each pile gets a sticky note saying "definitely not in here" for most names (the Bloom filter), and at night someone merges the piles into fewer, bigger ones (compaction).

Both offices keep a diary by the door where every change is written down before it is made (the write-ahead log), so after a blackout they can replay the diary and get back to exactly where they were. When many clerks work at once, instead of erasing old papers the office keeps old copies with a date stamp, so each clerk sees the files as they were when they started their task (MVCC). And for the yearly report, which needs one number from every paper, a separate office keeps all the "amount" figures on one long sheet, so it can add them up without opening every file (a column store).

## Practice questions

1. Why does an append-only log with an in-memory hash index give fast writes and fast point reads? Name two limitations of the design and what fixes each.
2. Describe the read path in an LSM tree for a key that does not exist. How do Bloom filters change its cost?
3. A Bloom filter uses 10 bits per key and the optimal number of hash functions. Roughly what is its false-positive rate, and what happens to the rate if you use 15 bits per key?
4. Compare size-tiered and leveled compaction in terms of write, read and space amplification.
5. A B+ tree has 16 KiB pages and 32-byte entries in internal pages. Roughly how many keys can a tree of height 4 index, and why does a lookup usually cost only one disk read?
6. Insert 10, 20, 30, 40, 50, 60, 70 into an empty B+ tree whose nodes hold at most 4 keys. Draw the tree after each split.
7. State the two rules of write-ahead logging. Why does PostgreSQL's log need only redo, while ARIES needs both redo and undo?
8. How does a recovering database know that the last record of its log is incomplete, and why is it safe to discard it?
9. Under MVCC, transaction A starts, then B updates row x and commits, then A reads x. What does A see under read committed and under repeatable read in PostgreSQL? Explain using `xmin`, `xmax` and snapshots.
10. Give an example of write skew and explain why snapshot isolation allows it. Name two ways to prevent it.
11. In InnoDB, why is a lookup through a secondary index slower than a primary-key lookup, and why do random UUID primary keys hurt insert performance?
12. A query filters `WHERE created_at >= now() - interval '1 day'` on a 100-million-row table and the planner chooses a sequential scan although an index on `created_at` exists. Give two possible reasons.

::: details Answers
1. Every write is a sequential append, and a point read is one hash lookup plus one disk read at a known offset. Limitations: the log grows forever (fixed by segmenting and compacting, with tombstones for deletes), all keys must fit in memory (fixed by sorting segments into SSTables with a sparse index), and range queries are impossible (also fixed by sorted SSTables). Restart requires rebuilding the index (fixed by hint files or snapshots of the index).
2. Check the memtable, then every L0 SSTable from newest to oldest, then the one file in each deeper level whose key range covers the key, and find it nowhere. Without filters that is one search per file. With a Bloom filter per file, each file is skipped unless its filter gives a false positive, so on average only about 1% of files (at 10 bits per key) are actually searched.
3. About $0.6185^{10} \approx 0.8\%$. With 15 bits per key it is about $0.6185^{15} \approx 0.07\%$, roughly 11 times lower. Each additional 4.8 bits per key divides the rate by 10.
4. Size-tiered rewrites each byte fewer times (lower write amplification) but leaves several overlapping files per tier, so reads check more files (higher read amplification), and merges need room for inputs and outputs plus duplicate versions (higher space amplification). Leveled keeps non-overlapping files per level, so a point read checks about one file per level and space overhead is low, but data is rewritten roughly the level size ratio times per level (higher write amplification).
5. Fan-out is about $16{,}384 / 32 = 512$. Height 4 gives about $512^3 \approx 134$ million leaf pages, each with hundreds of entries, so tens of billions of keys. The internal pages are a fraction of about $1/512$ of the tree, small enough to stay in the buffer pool, so only the leaf normally has to be read from disk.
6. Inserting 50 overflows the leaf [10 20 30 40 50]: it splits into [10 20] and [30 40 50], and 30 is copied into a new root [30]. 60 goes to the right leaf: [30 40 50 60]. 70 overflows it: [30 40] and [50 60 70], and 50 is copied up. Final tree: root [30 50], leaves [10 20], [30 40], [50 60 70].
7. A change's log record must be on disk before the changed page, and all of a transaction's log records (with its commit record) must be on disk before the commit is acknowledged. ARIES allows uncommitted changes to reach disk (steal), so after a crash it must undo them, and does not force committed pages at commit (no-force), so it must redo them. PostgreSQL also uses no-force, so it needs redo, but under its MVCC an uncommitted transaction's row versions are simply invisible once the transaction is known not to have committed, so nothing needs to be undone.
8. Each record carries its length and a checksum. If the remaining bytes are fewer than the length, or the checksum does not match, the record is torn or corrupt and replay stops there. Commits are acknowledged only after their records are fully flushed, so a torn record can only belong to a transaction that was never told it committed.
9. B's update set `xmax = B` on the old version and created a new version with `xmin = B`. Under read committed, A takes a new snapshot for each statement. B has committed by the time A's read starts, so B is in the snapshot: the new version is visible, the old one is not, and A sees B's value. Under repeatable read, A's snapshot was taken at its first statement, before B committed, so B is not in it: the old version is still visible to A (its `xmax`, B, is not in the snapshot) and the new one is not, so A sees the old value.
10. Two doctors are on call and each, in a separate transaction, checks that two are on call and takes themself off. Each transaction reads a snapshot where both are on call and writes a different row, so there is no write-write conflict and snapshot isolation commits both, leaving nobody on call. Prevent it with serializable isolation (for example PostgreSQL's SSI, retrying aborted transactions), or by locking the rows the decision depends on with `SELECT ... FOR UPDATE`. If the conflict is about rows that do not exist yet, materialize the conflict as a lockable row or use a unique constraint.
11. InnoDB secondary index entries store the primary key, so a secondary lookup descends the secondary index and then the clustered primary-key tree: two descents. Random UUID keys mean each insert lands at a random leaf of the clustered tree, causing page splits throughout, half-empty pages, and a working set that is the whole tree instead of its right edge.
12. The planner may estimate that many rows match (for example, if most rows are recent, or if statistics are stale and it misjudges the distribution), in which case a sequential scan is cheaper than many random page reads. Or the condition may not be usable by the index as written, for example if the column's type differs from the expression's type and a cast is applied to the column. Running `ANALYZE` and checking `EXPLAIN` estimates against actual row counts would tell which.
:::

## Further reading

- Joseph Hellerstein, Michael Stonebraker and James Hamilton, [Architecture of a Database System](https://dsf.berkeley.edu/papers/fntdb07-architecture.pdf) (Foundations and Trends in Databases, 2007, free PDF). How the pieces of a relational engine fit together: process model, buffer management, storage, transactions and recovery.
- [CMU 15-445/645 Database Systems](https://15445.courses.cs.cmu.edu/) by Andy Pavlo and colleagues. Lecture material on storage, buffer pools, B+ trees, concurrency control and recovery, in the same order as this chapter.
- Patrick O'Neil, Edward Cheng, Dieter Gawlick and Elizabeth O'Neil, [The Log-Structured Merge-Tree](https://www.cs.umb.edu/~poneil/lsmtree.pdf) (Acta Informatica, 1996). The paper that introduced the LSM tree.
- Justin Sheehy and David Smith, [Bitcask: A Log-Structured Hash Table for Fast Key/Value Data](https://riak.com/assets/bitcask-intro.pdf) (Basho). The append-only hash store from the start of this chapter, in six pages.
- [RocksDB wiki: Leveled Compaction](https://github.com/facebook/rocksdb/wiki/Leveled-Compaction). How a production LSM engine organizes and compacts its levels; the rest of the wiki covers Bloom filters, the WAL and tuning.
- PostgreSQL documentation (PostgreSQL License): [Concurrency Control: Introduction](https://www.postgresql.org/docs/current/mvcc-intro.html) and the following pages on isolation levels, and [Write-Ahead Logging](https://www.postgresql.org/docs/current/wal-intro.html).
- Dan Ports and Kevin Grittner, [Serializable Snapshot Isolation in PostgreSQL](https://arxiv.org/abs/1208.4179) (VLDB 2012). How PostgreSQL turns snapshot isolation into serializability, with the write-skew examples it was built to catch.
- Peter Boncz, Marcin Zukowski and Niels Nes, [MonetDB/X100: Hyper-Pipelining Query Execution](https://www.cidrdb.org/cidr2005/papers/P19.pdf) (CIDR 2005). The paper behind vectorized execution in column stores.
- Markus Winand, [Use The Index, Luke](https://use-the-index-luke.com/). A free book on how B-tree indexes serve queries, with many examples of when they cannot.
