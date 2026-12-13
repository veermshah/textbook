---
title: "CS 6360: Database Design"
description: "UT Dallas CS 6360 Database Design study guide: ER modeling, relational algebra, normal forms, B+ trees, query optimization, locking and recovery."
seoTitle: "CS 6360 Database Design (UT Dallas): study guide"
---

# CS 6360: Database Design

## Where this fits

CS 6360 Database Design at UT Dallas covers the relational database from both sides: how to **design** a schema (entity-relationship modeling, the relational model, normalization) and how the system **implements** it (index structures, query processing, transactions, concurrency control, recovery).

Writing SQL and the practical view of databases are taught in the system design chapters. This page links to them and teaches the theory and internals that only this course covers.

| Course topic | Where it is taught |
|---|---|
| SQL: joins, grouping, subqueries, window functions | [SQL in practice](../system-design/sql-in-practice) |
| ACID, isolation levels and their anomalies | [SQL in practice](../system-design/sql-in-practice) |
| SQL vs NoSQL, replication, partitioning | [System design fundamentals](../system-design/fundamentals) |
| ER modeling and mapping to tables | This page |
| Relational algebra | This page |
| Functional dependencies and normal forms | This page |
| B+ trees and hashing | This page |
| Query processing and optimization | This page |
| Concurrency control and recovery | This page |

The idea that organizes everything: a relational database separates **what** you ask for from **how** it is computed. You describe data as tables and questions as declarative queries; the system picks the storage layout, the indexes to use and the order of operations. Design theory keeps the tables free of contradictions, and the internals make the declarative promise fast and safe.

## Entity-relationship modeling

### Intuition

Before writing `CREATE TABLE`, decide what things exist in the problem and how they are related. An **ER diagram** is that decision on paper, in terms a non-programmer can check.

### Mechanism

- An **entity type** is a kind of thing (Student, Course). Its **attributes** are its properties; the **key** attribute identifies one instance.
- A **relationship type** connects entity types (Student *enrolls in* Course) and may have attributes of its own (grade).
- **Cardinality** says how many: one-to-one, one-to-many, or many-to-many. **Participation** says whether every entity must take part (total) or may not (partial).
- A **weak entity** has no key of its own and is identified through its owner (a Dependent of an Employee).

Mapping an ER diagram to tables is mechanical:

| ER construct | Becomes |
|---|---|
| Entity type | A table; the key becomes the primary key |
| One-to-many relationship | A foreign key on the "many" side |
| Many-to-many relationship | A separate table whose primary key combines both foreign keys, plus the relationship's attributes |
| Multivalued attribute | A separate table |
| Weak entity | A table whose key includes the owner's key |

So Student and Course with a many-to-many enrollment become three tables: `student(sid, name)`, `course(code, title)` and `enrollment(sid, code, grade)`.

## Relational algebra

SQL says what you want. **Relational algebra** is the small set of operators that a database uses internally to say how. Every operator takes relations (tables, as sets of rows) and returns a relation, so they compose.

| Operator | Symbol | Meaning |
|---|---|---|
| Selection | $\sigma_{\text{cond}}(R)$ | Keep the rows that satisfy a condition (SQL `WHERE`) |
| Projection | $\pi_{\text{cols}}(R)$ | Keep some columns (SQL `SELECT` list) |
| Join | $R \bowtie_{\text{cond}} S$ | Pair up rows of $R$ and $S$ that satisfy the condition |
| Union, difference | $R \cup S$, $R - S$ | Set operations on compatible relations |
| Cartesian product | $R \times S$ | Every row of $R$ with every row of $S$ |
| Rename | $\rho$ | Rename a relation or its columns |

"Names of students enrolled in CS 6360", using the three tables above (a join with no condition written is a **natural join**, which matches on the columns the two tables share, here `sid`):

$$
\pi_{\text{name}} \left( \text{student} \bowtie \; \sigma_{\text{code} = \text{'CS 6360'}}(\text{enrollment}) \right)
$$

The value of the algebra is that it has **equivalence laws**. For example, a selection can be pushed below a join when it mentions only one side: $\sigma_c(R \bowtie S) = \sigma_c(R) \bowtie S$. Both sides give the same answer, but the right side joins far fewer rows. A query optimizer is a program that applies such laws to find a cheap equivalent expression.

## Functional dependencies and normalization

### Intuition

A badly designed table stores the same fact in many rows. Consider one wide table `enrollment(sid, sname, code, title, grade)`. A student's name is repeated for every course they take, which causes three **anomalies**:

- **Update anomaly:** change the name in one row and not the others, and the database contradicts itself.
- **Insertion anomaly:** a new course with no students yet cannot be recorded.
- **Deletion anomaly:** when the last student drops a course, the course's title is lost.

**Normalization** removes this redundancy by splitting tables, guided by a precise notion of "this determines that".

### Functional dependencies

A **functional dependency** $X \to Y$ says: any two rows that agree on the columns $X$ must agree on the columns $Y$. In the table above, $\text{sid} \to \text{sname}$ and $\text{code} \to \text{title}$, and $\{\text{sid}, \text{code}\} \to \text{grade}$.

Dependencies are statements about the meaning of the data, not about the rows that happen to be present. New ones follow from old ones by **Armstrong's axioms**: reflexivity (if $Y \subseteq X$ then $X \to Y$), augmentation (if $X \to Y$ then $XZ \to YZ$) and transitivity (if $X \to Y$ and $Y \to Z$ then $X \to Z$).

The workhorse computation is the **attribute closure** $X^+$: everything determined by $X$. Start with $X$ and keep adding the right side of any dependency whose left side is already included. Then:

- $X$ is a **superkey** if $X^+$ is all the columns.
- $X$ is a **candidate key** if it is a superkey and no proper subset of it is.

```python
def closure(attributes, dependencies):
    """Attribute closure. dependencies: list of (left_set, right_set)."""
    result = set(attributes)
    changed = True
    while changed:
        changed = False
        for left, right in dependencies:
            if left <= result and not right <= result:
                result |= right
                changed = True
    return result


def is_superkey(attributes, all_columns, dependencies):
    return closure(attributes, dependencies) == set(all_columns)


def bcnf_violations(all_columns, dependencies):
    """Dependencies whose left side is not a superkey (and that are not trivial)."""
    return [(l, r) for l, r in dependencies if not r <= l and not is_superkey(l, all_columns, dependencies)]


COLUMNS = {"sid", "sname", "code", "title", "grade"}
FDS = [({"sid"}, {"sname"}), ({"code"}, {"title"}), ({"sid", "code"}, {"grade"})]


def test_closure_and_keys():
    assert closure({"sid"}, FDS) == {"sid", "sname"}
    assert is_superkey({"sid", "code"}, COLUMNS, FDS)            # the only candidate key
    assert not is_superkey({"sid"}, COLUMNS, FDS)
    assert bcnf_violations(COLUMNS, FDS) == FDS[:2]              # sid -> sname and code -> title violate BCNF
    # After decomposition, each table's dependencies have a key on the left.
    assert bcnf_violations({"sid", "sname"}, FDS[:1]) == []
    assert bcnf_violations({"sid", "code", "grade"}, FDS[2:]) == []
```

### Normal forms

Each normal form forbids one more kind of redundancy. An attribute is **prime** if it belongs to some candidate key.

| Form | Requirement | What it forbids |
|---|---|---|
| 1NF | Every cell holds a single atomic value | Lists or repeating groups in a cell |
| 2NF | 1NF, and no non-prime attribute depends on only *part* of a candidate key | Partial dependencies: `sid -> sname` when the key is `(sid, code)` |
| 3NF | For every dependency $X \to A$: $X$ is a superkey, or $A$ is prime | Transitive dependencies: `emp -> dept -> dept_city` |
| BCNF | For every non-trivial dependency $X \to A$: $X$ is a superkey | Every dependency whose left side is not a key |

A compact way to remember 3NF and BCNF: every non-key fact must depend on **the key, the whole key, and nothing but the key**.

To fix a violation $X \to Y$, **decompose**: split the table into one with $X \cup Y$ and one with everything except $Y$ (keeping $X$ as the link). The example table becomes `student(sid, sname)`, `course(code, title)` and `enrollment(sid, code, grade)`, which is exactly what the ER mapping produced. A good decomposition has two properties:

- **Lossless join.** Joining the pieces gives back exactly the original rows. Splitting on a violating dependency always has this property, because $X$ is a key of the piece that holds $Y$.
- **Dependency preservation.** Every dependency can be checked inside a single table.

BCNF decomposition is always lossless but may fail to preserve a dependency. 3NF can always achieve both, which is why 3NF is the usual practical target. And normalization has a cost: more joins. Read-heavy systems sometimes **denormalize** deliberately and accept the redundancy.

## Storage and indexes

### Intuition

Data lives on disk in fixed-size **pages** (commonly 4 to 16 KiB), and reading a page from disk is thousands of times slower than touching memory. So the cost that matters is the **number of pages read**. A table scan reads all of them. An **index** is an extra structure that finds the page holding a given key in a handful of reads.

### B+ trees

A binary search tree would need about $\log_2 n$ reads, around 30 for a billion rows. The fix is to make each node as wide as a page. A **B+ tree** node holds hundreds of keys and child pointers, so the tree is very shallow.

<figure>
<svg viewBox="0 0 560 170" width="560" role="img" aria-label="A B+ tree with a root holding keys 20 and 40, and three leaves holding sorted keys, linked left to right">
  <defs><marker id="bp-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="220" y="15" width="120" height="30"/><path d="M280 15 L280 45"/>
    <rect x="20" y="105" width="150" height="30"/><rect x="205" y="105" width="150" height="30"/><rect x="390" y="105" width="150" height="30"/>
    <path d="M225 45 L100 102" marker-end="url(#bp-arr)"/><path d="M280 45 L280 102" marker-end="url(#bp-arr)"/><path d="M335 45 L460 102" marker-end="url(#bp-arr)"/>
    <path d="M170 120 L202 120" marker-end="url(#bp-arr)"/><path d="M355 120 L387 120" marker-end="url(#bp-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle">
    <text x="250" y="35">20</text><text x="310" y="35">40</text>
    <text x="95" y="125">5   12   17</text><text x="280" y="125">20   28   33</text><text x="465" y="125">40   51   60</text>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="130" y="72">keys below 20</text><text x="430" y="72">keys 40 and up</text>
    <text x="280" y="158">leaves hold every key (with row pointers) and are linked in sorted order</text>
  </g>
</svg>
<figcaption>Internal nodes only route. All data pointers are in the leaves, and the leaf chain makes range scans a walk to the right.</figcaption>
</figure>

Properties to remember:

- **Internal nodes hold only keys and child pointers**, which maximizes fan-out. **Leaves** hold every key with a pointer to its row (or the row itself).
- **Leaves are linked** in key order, so a range query (`BETWEEN 20 AND 45`) finds the start with one descent and then follows the chain.
- The tree is **balanced**: every leaf is at the same depth, and every node except the root is at least half full.
- **Insertion** into a full node **splits** it in two and pushes a separator key up to the parent; a split can cascade to the root, which is the only way the tree gets taller. **Deletion** merges or borrows from a sibling when a node falls under half full.

With fan-out $f$, the height is about $\log_f n$:

```python
import math


def btree_height(num_keys, fanout):
    """Levels needed to index num_keys with the given fan-out (each level multiplies capacity by fanout)."""
    return max(1, math.ceil(math.log(num_keys) / math.log(fanout)))


def test_btree_is_shallow():
    assert btree_height(1_000_000_000, 2) == 30          # a binary tree: 30 page reads
    assert btree_height(1_000_000_000, 200) == 4         # a B+ tree with 200 keys per page: 4 reads
    assert btree_height(10_000, 100) == 2
```

A **clustered** index stores the table's rows in key order, so there can be only one per table. A **secondary** index is a separate structure pointing at the rows. Indexes speed up reads and slow down writes, since every insert must update each one.

### Hash indexes

A **hash index** applies a hash function to the key to pick a bucket. An equality lookup costs about one page read, which beats a B+ tree. It cannot answer range queries at all, because hashing destroys order. Since the table must grow with the data, disk-based schemes (**extendible** and **linear hashing**) grow by splitting one bucket at a time instead of rehashing everything. The in-memory version is the hash table of [Arrays, strings and hashing](../dsa/arrays-and-hashing).

## Query processing and optimization

A SQL query goes through four steps: **parse** it, translate it to a relational algebra tree (the **logical plan**), choose an algorithm for each operator and an order for the joins (the **physical plan**), and **execute**.

### Join algorithms

Let $R$ and $S$ occupy $B_R$ and $B_S$ pages.

| Algorithm | How it works | Approximate cost in page reads | Good when |
|---|---|---|---|
| Nested loop | For each row of $R$, scan $S$ | $B_R \times B_S$ (block version) | One side is tiny |
| Index nested loop | For each row of $R$, look up matches in an index on $S$ | $B_R$ + (rows of $R$) × lookup cost | $R$ is small and $S$ is indexed on the join key |
| Sort-merge | Sort both on the join key, then merge | Cost of sorting + $B_R + B_S$ | Inputs already sorted, or output must be |
| Hash join | Build a hash table on the smaller input, probe with the larger | About $3(B_R + B_S)$ | Equality joins on large unsorted inputs |

### What the optimizer does

- **Rule-based rewrites** apply algebra laws that almost always help: push selections and projections down toward the tables so that less data flows upward.
- **Cost-based search** enumerates alternative plans and estimates each one's cost from **statistics** the database keeps: table sizes, number of distinct values per column, histograms. The key estimate is **selectivity**, the fraction of rows a condition keeps.
- **Join ordering** matters most. Joining three tables can be done in several orders with costs that differ by orders of magnitude, because the size of the intermediate result changes. The number of orders grows factorially, so optimizers use [dynamic programming](../dsa/dynamic-programming) over subsets of tables, or heuristics for large queries.

When a query is slow, the cause is usually a bad estimate that led to a bad plan. `EXPLAIN` shows the plan chosen; see [SQL in practice](../system-design/sql-in-practice).

## Transactions: concurrency control

A **transaction** is a group of operations that must behave as one indivisible unit. The ACID properties and isolation levels are covered in [SQL in practice](../system-design/sql-in-practice). The course asks the question underneath: how does the system let transactions run at the same time and still get correct results?

### Serializability

Running transactions one after another (a **serial** schedule) is always correct and far too slow. The standard of correctness for interleaved execution is **serializability**: the result must equal that of *some* serial order.

The checkable version is **conflict serializability**. Two operations **conflict** if they come from different transactions, touch the same item, and at least one is a write. Build a **precedence graph**: a node per transaction, and an edge $T_i \to T_j$ whenever an operation of $T_i$ conflicts with and comes before one of $T_j$. The schedule is conflict serializable exactly when this graph has **no cycle**, and any [topological order](../dsa/graph-algorithms) of it is an equivalent serial order.

```python
def is_conflict_serializable(schedule):
    """schedule: list of (transaction, 'R' or 'W', item). True if the precedence graph is acyclic."""
    edges = set()
    for i, (t1, op1, item1) in enumerate(schedule):
        for t2, op2, item2 in schedule[i + 1:]:
            if t1 != t2 and item1 == item2 and "W" in (op1, op2):
                edges.add((t1, t2))
    nodes = {t for t, _, _ in schedule}
    while nodes:                                              # repeatedly remove a node with no incoming edge
        free = [n for n in nodes if not any(b == n and a in nodes for a, b in edges)]
        if not free:
            return False                                      # every remaining node is on a cycle
        nodes.remove(free[0])
    return True


def test_serializability():
    lost_update = [("T1", "R", "x"), ("T2", "R", "x"), ("T1", "W", "x"), ("T2", "W", "x")]
    assert not is_conflict_serializable(lost_update)          # T1 -> T2 and T2 -> T1: a cycle
    fine = [("T1", "R", "x"), ("T1", "W", "x"), ("T2", "R", "x"), ("T2", "W", "x")]
    assert is_conflict_serializable(fine)
    different_items = [("T1", "W", "x"), ("T2", "W", "y"), ("T1", "R", "y")]
    assert is_conflict_serializable(different_items)          # only T2 -> T1
```

### Two-phase locking

The classic way to guarantee serializability is locking. A transaction takes a **shared (S) lock** to read an item and an **exclusive (X) lock** to write it; many transactions may share an S lock, but an X lock excludes everyone else.

Locking alone is not enough. **Two-phase locking (2PL)** adds one rule: a transaction has a **growing phase** in which it only acquires locks, followed by a **shrinking phase** in which it only releases them. Once it has released any lock, it may never take another. That rule is what makes every resulting schedule conflict serializable. **Strict 2PL** holds all exclusive locks until commit or abort, so that no other transaction ever reads uncommitted data and one abort cannot force others to abort.

Locks bring [deadlock](../systems-and-theory/operating-systems). Databases usually let it happen, detect a cycle in the **waits-for graph**, and abort one transaction, which the application retries.

The main alternative is **multiversion concurrency control (MVCC)**: keep several versions of each row so that readers see a consistent snapshot from the moment they started and never block writers. Most modern databases use MVCC, sometimes combined with locks for writes.

## Recovery

For the engineering view (group commit, torn pages, LSM vs B-tree), see [Storage engines](../system-design/storage-engines#write-ahead-logging-and-crash-recovery).

### Intuition

Two things must survive a crash. A committed transaction's changes must not be lost (durability), and an unfinished transaction's changes must not remain (atomicity). But for speed, the database keeps modified pages in memory and writes them to disk whenever convenient. At the moment of a crash, the disk may be missing committed changes and may contain uncommitted ones.

### Write-ahead logging

The solution is a **log**: an append-only file recording every change, with the old and new values. The **write-ahead logging (WAL)** rule has two parts:

1. The log record for a change must reach disk **before** the changed data page does.
2. All of a transaction's log records must reach disk **before** the transaction is reported as committed.

Appending to a log is sequential and fast, so commit is cheap even though data pages are written lazily.

After a crash, recovery reads the log. The **ARIES** method does it in three passes:

- **Analysis:** find which transactions were active at the crash and which pages might be out of date.
- **Redo:** replay the log forward, reapplying every change, including those of transactions that will be undone. This restores the exact state at the moment of the crash.
- **Undo:** walk backward, reversing the changes of every transaction that never committed.

A **checkpoint** periodically records what is already safely on disk, so recovery starts from there instead of from the beginning of the log. The same write-ahead idea protects [file systems](../systems-and-theory/operating-systems) (journaling) and is the basis of replication: ship the log to another machine and replay it.

## Common traps

- **Confusing a superkey with a candidate key.** A candidate key is a *minimal* superkey.
- **Inferring dependencies from sample rows.** A functional dependency is a rule about all possible data, not a pattern in today's rows.
- **Mixing up 3NF and BCNF.** 3NF allows a dependency whose right side is a prime attribute; BCNF does not.
- **Decomposing without checking lossless join.** Splitting on arbitrary columns can create rows that were never there when you join back.
- **Indexing everything.** Each index slows every write and takes space.
- **Expecting a hash index to help a range query.** It cannot.
- **Thinking locks alone give serializability.** The two-phase rule is what does it.
- **Assuming committed means "data pages are on disk".** It means the log records are.

## Explain it simply

A database is a filing system with two promises. The first is that you can ask for what you want without saying how to find it, and it will work out a fast way. The second is that it will not lose or scramble your data, even if many people use it at once or the power goes out halfway through.

Good design means writing each fact down in exactly one place. If a customer's address is copied into every order, sooner or later two copies disagree. Normalization is the discipline of splitting tables until every fact lives in one spot. Speed comes from indexes, and safety comes from keeping a diary of every change before making it.

**Analogy.** An index is the index at the back of a textbook: instead of reading every page to find "photosynthesis", you look it up and jump to the page. A B+ tree is an index with its own index, a few levels deep. Locking is a single-occupancy fitting room: others wait until you are done. And the write-ahead log is a ship's logbook: the captain writes "turning north" *before* turning the wheel, so that if anything goes wrong, whoever picks up the logbook can work out exactly where the ship is and finish or reverse the maneuver.

## Practice questions

1. How do you map a many-to-many relationship from an ER diagram to tables?
2. Express "titles of courses that student 7 is enrolled in" in relational algebra.
3. What are the three anomalies that redundancy causes?
4. Given $R(A, B, C, D)$ with $A \to B$ and $B \to C$, compute $\{A\}^+$ and $\{A, D\}^+$. What is the candidate key?
5. Is that relation in 2NF? 3NF? BCNF? Decompose it into BCNF.
6. What two properties should a decomposition have?
7. Why is a B+ tree shallow, and why are its leaves linked?
8. When is a hash index better than a B+ tree, and when is it useless?
9. Why does an optimizer push selections below joins? What information does a cost-based optimizer need?
10. What makes a schedule conflict serializable, and how do you test it?
11. State the two-phase locking rule. What does strict 2PL add?
12. State the write-ahead logging rule and the three passes of ARIES recovery.

::: details Answers
1. Create a separate table whose columns are the two foreign keys (together forming the primary key) plus any attributes of the relationship.
2. $\pi_{\text{title}}(\text{course} \bowtie \sigma_{\text{sid} = 7}(\text{enrollment}))$.
3. Update anomalies (copies of a fact get out of sync), insertion anomalies (a fact cannot be stored without an unrelated one), and deletion anomalies (deleting one fact loses another).
4. $\{A\}^+ = \{A, B, C\}$ and $\{A, D\}^+ = \{A, B, C, D\}$. The candidate key is $\{A, D\}$.
5. Not 2NF: $B$ depends on $A$, which is only part of the key. So it is not 3NF or BCNF either. Decompose into $R_1(A, B)$, $R_2(B, C)$ and $R_3(A, D)$; in each, every non-trivial dependency has a key on its left side.
6. Lossless join (joining the pieces reproduces exactly the original relation) and dependency preservation (each dependency can be checked within one table).
7. Each node fills a disk page and holds hundreds of keys, so the height is $\log_f n$ with a large fan-out $f$. Linked leaves let a range scan read consecutive keys without going back up the tree.
8. Better for exact-match lookups, at about one page read. Useless for range queries, ordering and prefix searches, because hashing does not preserve key order.
9. Filtering early shrinks the inputs to the join, which is the expensive operator. A cost-based optimizer needs statistics: table sizes, distinct value counts and histograms, to estimate selectivities and intermediate result sizes.
10. It is conflict-equivalent to some serial schedule. Build the precedence graph from pairs of conflicting operations; the schedule is conflict serializable if and only if the graph is acyclic.
11. A transaction must acquire all the locks it will ever take before it releases any lock. Strict 2PL also holds exclusive locks until commit or abort, which prevents dirty reads and cascading aborts.
12. A change's log record must be on disk before the changed page is written, and all of a transaction's log records must be on disk before it commits. ARIES: analysis (find active transactions and dirty pages), redo (replay all logged changes), undo (reverse the changes of uncommitted transactions).
:::

## Suggested problems

- [175. Combine Two Tables](https://leetcode.com/problems/combine-two-tables/) and [181. Employees Earning More Than Their Managers](https://leetcode.com/problems/employees-earning-more-than-their-managers/) (joins)
- [176. Second Highest Salary](https://leetcode.com/problems/second-highest-salary/)
- [207. Course Schedule](https://leetcode.com/problems/course-schedule/) (cycle detection, the same test as serializability)
- [146. LRU Cache](https://leetcode.com/problems/lru-cache/) (how a buffer pool decides which page to evict)

## Further reading

- [CMU 15-445/645 Database Systems](https://15445.courses.cs.cmu.edu/) by Andy Pavlo. Free lecture videos, slides and notes covering storage, indexes, query execution, concurrency control and recovery.
- [Database Design, 2nd Edition](https://opentextbc.ca/dbdesign01/) by Adrienne Watt (Creative Commons). Free textbook on ER modeling, the relational model and normalization.
- [Architecture of a Database System](https://dsf.berkeley.edu/papers/fntdb07-architecture.pdf) by Hellerstein, Stonebraker and Hamilton. A free survey of how the components fit together.
- [PostgreSQL documentation: Indexes, Concurrency Control and Reliability and the Write-Ahead Log](https://www.postgresql.org/docs/current/). The official description of a real system's B-trees, MVCC and WAL.
- [Use The Index, Luke](https://use-the-index-luke.com/) by Markus Winand. Free online guide to how B-tree indexes affect query performance.
