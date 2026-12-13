---
title: "CS 4347 Database Systems (UT Dallas): exam review"
description: "UT Dallas CS 4347 Database Systems exam review: ER mapping, relational algebra, SQL, normalization and BCNF, indexing math, joins and concurrency."
---

# CS 4347 Database Systems (UT Dallas): exam review

## Where this fits

CS 4347 Database Systems is the undergraduate database course at UT Dallas. The catalog lists data models, normalization, data description languages, query facilities, file and index organization, security, integrity and reliability. Public syllabi follow Elmasri and Navathe's *Fundamentals of Database Systems* in roughly this order: ER and EER modeling, the relational model, ER-to-relational mapping, relational algebra and calculus, SQL, normalization, storage, indexing, query processing, transactions and concurrency control, then security.

The graduate course [CS 6360: Database Design](./cs-6360-database-design) covers the same theory with more on internals, and its page already teaches the basics: ER mapping rules, relational algebra operators, functional dependencies, normal forms, B+ trees, serializability, two-phase locking and recovery. Read that page first. This page is the exam layer on top: the computations instructors ask you to carry out by hand, with worked examples, code that checks them, and a practice exam.

| Course topic | Taught in depth | Exam drill on this page |
|---|---|---|
| ER and EER diagrams, mapping to tables | [CS 6360](./cs-6360-database-design) | EER specialization mapping, cardinality traps |
| Relational model and constraints | [CS 6360](./cs-6360-database-design) | Key and integrity vocabulary |
| Relational algebra and calculus | [CS 6360](./cs-6360-database-design) | Division, tuple calculus, writing queries |
| SQL | [SQL in practice](../system-design/sql-in-practice) | Exam query patterns run in sqlite3 |
| Functional dependencies and normal forms | [CS 6360](./cs-6360-database-design) | Closure, keys, minimal cover, 3NF synthesis, BCNF decomposition |
| File organization and indexing | [CS 6360](./cs-6360-database-design), [Trees](../dsa/trees) | Blocking factor, index levels, B+ tree order |
| Query processing | [CS 6360](./cs-6360-database-design) | Join cost formulas, heuristic optimization |
| Transactions and concurrency | [SQL in practice](../system-design/sql-in-practice), [CS 6360](./cs-6360-database-design) | Precedence graphs, 2PL variants, wait-die and wound-wait, timestamp ordering |
| Recovery | [CS 6360](./cs-6360-database-design) | Undo and redo from a log with a checkpoint |
| Security | This page | GRANT and REVOKE, SQL injection |

## ER and EER modeling

The mapping rules are in [CS 6360](./cs-6360-database-design). On exams the marks are lost on reading the diagram, so fix the notation first.

- **Cardinality ratio** (1:1, 1:N, M:N) says how many entities on the other side one entity can relate to. In Elmasri's notation the label sits next to the entity on the *far* side: in EMPLOYEE N, WORKS_FOR, 1 DEPARTMENT, each employee works for one department and a department has many employees.
- **Participation** is total (double line: every entity must take part) or partial (single line). Total participation on the "many" side of a 1:N becomes a `NOT NULL` foreign key.
- **(min, max) notation** is the alternative. It is written next to the entity it constrains, so it reads the opposite way from cardinality ratios. (1,1) on EMPLOYEE's side means each employee takes part exactly once.
- A **weak entity** (double rectangle) is identified by its owner plus a **partial key** (dashed underline); its table's primary key is the owner's key plus the partial key, and it has total participation in its identifying relationship.

<figure>
<svg viewBox="0 0 360 150" width="360" role="img" aria-label="ER diagram. EMPLOYEE rectangle on the left, WORKS_FOR diamond in the middle, DEPARTMENT rectangle on the right. The line from EMPLOYEE to the diamond is double, labeled N. The line from the diamond to DEPARTMENT is single, labeled 1.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="55" width="90" height="36"/>
    <path d="M180 45 L225 73 L180 101 L135 73 Z"/>
    <rect x="260" y="55" width="92" height="36"/>
    <path d="M100 70 L135 70 M100 76 L135 76"/>
    <path d="M225 73 L260 73"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="55" y="78">EMPLOYEE</text>
    <text x="180" y="77">WORKS_FOR</text>
    <text x="306" y="78">DEPARTMENT</text>
    <text x="118" y="62">N</text>
    <text x="242" y="65">1</text>
    <text x="180" y="130">double line: every employee must work for a department</text>
  </g>
</svg>
<figcaption>A 1:N relationship with total participation on the employee side. It maps to a NOT NULL foreign key dno in the EMPLOYEE table.</figcaption>
</figure>

**EER specialization.** A superclass (EMPLOYEE) specializes into subclasses (ENGINEER, SECRETARY). Two constraints: **disjoint** (d, an entity is in at most one subclass) or **overlapping** (o), and **total** or **partial** (must every superclass entity belong to some subclass?). Four mapping options:

| Option | Tables | Works for |
|---|---|---|
| Superclass table plus one table per subclass | EMPLOYEE(ssn, ...), ENGINEER(ssn, eng_type) | Any specialization |
| Subclass tables only, each repeating the superclass attributes | ENGINEER(ssn, name, ..., eng_type) | Total, preferably disjoint |
| One table, a type attribute, nullable subclass columns | EMPLOYEE(ssn, ..., job_type, eng_type) | Disjoint |
| One table with one boolean flag per subclass | EMPLOYEE(ssn, ..., is_eng, is_sec, ...) | Overlapping |

The second option loses entities that belong to no subclass, which is why it needs total specialization.

## Relational model, algebra and calculus

**Keys.** A **superkey** is any set of attributes that no two tuples share. A **candidate key** is a minimal superkey. One candidate key is chosen as the **primary key**; attributes in any candidate key are **prime**. **Entity integrity**: no primary key attribute is NULL. **Referential integrity**: a foreign key value is NULL or matches an existing primary key in the referenced table.

**Algebra.** The operators are in [CS 6360](./cs-6360-database-design). The one that needs practice is **division**: $R(A, B) \div S(B)$ returns the $A$ values paired in $R$ with *every* $B$ in $S$. It is the algebra for "for all" questions, such as employees who work on all projects of department 5:

$$
\text{DEPT5} \leftarrow \pi_{\text{pnumber}}(\sigma_{\text{dnum}=5}(\text{PROJECT})), \qquad \text{RESULT} \leftarrow \pi_{\text{essn}, \text{pno}}(\text{WORKS\_ON}) \div \rho_{(\text{pno})}(\text{DEPT5})
$$

Division is not primitive. In terms of the basic operators, $R \div S = \pi_A(R) - \pi_A\big((\pi_A(R) \times S) - R\big)$: take every candidate $A$, pair it with every required $B$, subtract what $R$ actually has, and remove the candidates with something missing.

**Tuple relational calculus** says *what* to return, with a variable ranging over tuples. Names of employees in department 5 earning over 50000:

$$
\{\, t.\text{name} \mid \text{EMPLOYEE}(t) \land t.\text{dno} = 5 \land t.\text{salary} > 50000 \,\}
$$

"For all" in calculus uses $\forall$, or more safely $\lnot \exists \ldots \lnot$, which is exactly the double `NOT EXISTS` pattern in SQL below. A calculus expression is **safe** if it can only return values that appear in the database; $\{ t \mid \lnot \text{EMPLOYEE}(t) \}$ is unsafe.

## SQL patterns that exams test

The language itself is taught in [SQL in practice](../system-design/sql-in-practice). These are the five patterns that recur on exams, run against a small company schema in the style of the course textbook.

```python
import sqlite3


def make_company_db():
    db = sqlite3.connect(":memory:")
    db.executescript("""
    CREATE TABLE department (dnumber INTEGER PRIMARY KEY, dname TEXT);
    CREATE TABLE employee (ssn TEXT PRIMARY KEY, name TEXT, salary INTEGER,
                           dno INTEGER REFERENCES department(dnumber), super_ssn TEXT);
    CREATE TABLE project (pnumber INTEGER PRIMARY KEY, pname TEXT, dnum INTEGER);
    CREATE TABLE works_on (essn TEXT, pno INTEGER, hours REAL, PRIMARY KEY (essn, pno));
    INSERT INTO department VALUES (1, 'HQ'), (4, 'Admin'), (5, 'Research');
    INSERT INTO employee VALUES
      ('e1', 'Ana',   90000, 1, NULL), ('e2', 'Ben',   60000, 5, 'e1'),
      ('e3', 'Cai',   45000, 5, 'e2'), ('e4', 'Dee',   70000, 5, 'e2'),
      ('e5', 'Eli',   40000, 4, 'e1'), ('e6', 'Fay',   52000, 4, 'e5');
    INSERT INTO project VALUES (10, 'X', 5), (20, 'Y', 5), (30, 'Z', 4);
    INSERT INTO works_on VALUES
      ('e2', 10, 20), ('e2', 20, 10), ('e3', 10, 40), ('e4', 10, 5), ('e4', 20, 30),
      ('e5', 30, 40), ('e6', 30, 20);
    """)
    return db


def rows(db, sql):
    return sorted(db.execute(sql).fetchall())


def test_exam_sql_patterns():
    db = make_company_db()
    # 1. Correlated subquery: employees paid more than their own department's average.
    assert rows(db, """
        SELECT name FROM employee e
        WHERE salary > (SELECT AVG(salary) FROM employee WHERE dno = e.dno)""") == [("Ben",), ("Dee",), ("Fay",)]
    # 2. Division with double NOT EXISTS: employees on every department-5 project.
    #    Ana works on nothing, so project 10 is "missing" for her and she is excluded.
    assert rows(db, """
        SELECT name FROM employee e WHERE NOT EXISTS (
          SELECT * FROM project p WHERE p.dnum = 5 AND NOT EXISTS (
            SELECT * FROM works_on w WHERE w.essn = e.ssn AND w.pno = p.pnumber))""") == [("Ben",), ("Dee",)]
    # With an empty divisor ("every project of department 9") the condition is vacuously true.
    assert len(rows(db, """
        SELECT name FROM employee e WHERE NOT EXISTS (
          SELECT * FROM project p WHERE p.dnum = 9 AND NOT EXISTS (
            SELECT * FROM works_on w WHERE w.essn = e.ssn AND w.pno = p.pnumber))""")) == 6
    # 3. GROUP BY with HAVING: departments with at least 2 employees earning over 50000.
    assert rows(db, """
        SELECT dno, COUNT(*) FROM employee WHERE salary > 50000
        GROUP BY dno HAVING COUNT(*) >= 2""") == [(5, 2)]
    # 4. Outer join to find employees on no project.
    assert rows(db, """
        SELECT e.name FROM employee e LEFT JOIN works_on w ON w.essn = e.ssn
        WHERE w.essn IS NULL""") == [("Ana",)]
    # 5. NOT IN against a column holding NULL returns nothing at all.
    assert rows(db, "SELECT name FROM employee WHERE ssn NOT IN (SELECT super_ssn FROM employee)") == []
    assert rows(db, """SELECT name FROM employee WHERE ssn NOT IN
                       (SELECT super_ssn FROM employee WHERE super_ssn IS NOT NULL)""") == [
        ("Cai",), ("Dee",), ("Fay",)]
```

Read each assertion as the answer to an exam question. The lessons, in exam form:

- **`WHERE` filters rows before grouping; `HAVING` filters groups after.** "Departments with at least two employees earning over 50000" needs the salary test in `WHERE`. Moving it to `HAVING` is a syntax error or a different question.
- **Division is double negation**: "no required project exists that this employee does not work on". An empty divisor makes every candidate qualify.
- **`NOT IN` and NULL**: if the subquery returns a NULL, `x NOT IN (...)` is never true, so the query returns nothing. Use `NOT EXISTS` or filter the NULLs.
- **Outer join plus `IS NULL`** is the anti-join: rows with no partner.
- **`COUNT(*)` counts rows, `COUNT(col)` counts non-NULL values**, and aggregates other than `COUNT(*)` ignore NULLs.

## Functional dependencies and normalization

Definitions of the normal forms and the closure algorithm are in [CS 6360](./cs-6360-database-design). Exams ask you to run four algorithms by hand: closure, finding all candidate keys, a minimal cover, and a decomposition.

**Finding candidate keys quickly.** Sort attributes into three groups. Attributes that appear on no right-hand side must be in every key. Attributes that appear only on right-hand sides are in no key. Test closures of the "must" set, then add "both sides" attributes one at a time.

**Minimal (canonical) cover.** Three steps, in order:

1. Split right-hand sides so each has one attribute.
2. Remove **extraneous** left-side attributes: in $XB \to A$, $B$ is extraneous if $A \in X^+$.
3. Remove **redundant** dependencies: $X \to A$ is redundant if $A \in X^+$ computed without it.

**3NF synthesis.** From a minimal cover, make one table per left-hand side (merging dependencies with the same left side). If no table contains a candidate key, add one table that is a key. Drop any table contained in another. The result is lossless, dependency preserving and in 3NF.

**BCNF decomposition.** While some table $R_i$ has a non-trivial $X \to Y$ (holding on $R_i$) with $X$ not a superkey of $R_i$, replace $R_i$ by $X^+ \cap R_i$ and $R_i - (X^+ - X)$. Always lossless; may lose dependencies.

**Lossless test for two pieces.** $R_1, R_2$ is lossless if and only if $R_1 \cap R_2 \to R_1$ or $R_1 \cap R_2 \to R_2$: the shared attributes are a key of one side.

**Worked example.** $R(A, B, C, D, E)$ with $F = \{AB \to C,\; C \to D,\; D \to E\}$.

- $A$ and $B$ never appear on a right side, so both are in every key. $\{A, B\}^+ = ABCDE$, so $AB$ is the only candidate key.
- 2NF holds (no attribute depends on just $A$ or just $B$). 3NF fails: $C \to D$ has a non-key left side and $D$ is not prime.
- BCNF decomposition on $C \to D$: $C^+ = CDE$, so $R_1 = CDE$ and $R_2 = ABC$. In $R_1$, $D \to E$ violates ($D^+ \cap R_1 = DE$), giving $DE$ and $CD$. Final: $\{ABC, CD, DE\}$, which here also preserves every dependency.

**The classic BCNF loss.** $R(S, C, I)$ for student, course, instructor, with $SC \to I$ and $I \to C$ (each instructor teaches one course). Keys are $SC$ and $SI$, so every attribute is prime and $R$ is in 3NF. It is not in BCNF ($I$ is not a key). Decomposing on $I \to C$ gives $IC$ and $SI$: lossless, but $SC \to I$ can no longer be checked in one table.

```python
from itertools import combinations


def fd_closure(attrs, fds):
    """fds: list of (lhs, rhs) as strings of single-letter attributes."""
    result = set(attrs)
    changed = True
    while changed:
        changed = False
        for lhs, rhs in fds:
            if set(lhs) <= result and not set(rhs) <= result:
                result |= set(rhs)
                changed = True
    return result


def candidate_keys(schema, fds):
    keys = []
    for size in range(1, len(schema) + 1):
        for combo in combinations(sorted(schema), size):
            if any(set(k) <= set(combo) for k in keys):
                continue                                   # a superset of a key is not minimal
            if fd_closure(combo, fds) >= set(schema):
                keys.append("".join(combo))
    return keys


def minimal_cover(fds):
    split = [(lhs, a) for lhs, rhs in fds for a in rhs]
    reduced = []
    for lhs, a in split:                                   # drop extraneous left-side attributes
        lhs = set(lhs)
        for b in sorted(lhs):
            if len(lhs) > 1 and a in fd_closure(lhs - {b}, split):
                lhs = lhs - {b}
        reduced.append(("".join(sorted(lhs)), a))
    cover = list(dict.fromkeys(reduced))                   # dedupe, keep order
    for fd in list(cover):                                 # drop redundant dependencies
        rest = [g for g in cover if g != fd]
        if fd[1] in fd_closure(fd[0], rest):
            cover = rest
    return cover


def bcnf_decompose(schema, fds):
    tables, done = [set(schema)], []
    while tables:
        r = tables.pop()
        violation = None
        for size in range(1, len(r)):
            for x in combinations(sorted(r), size):
                xplus = fd_closure(x, fds) & r
                if xplus != set(x) and xplus != r:         # non-trivial and x is not a superkey of r
                    violation = (set(x), xplus)
                    break
            if violation:
                break
        if violation is None:
            done.append("".join(sorted(r)))
        else:
            x, xplus = violation
            tables += [xplus, r - (xplus - x)]
    return sorted(done)


def test_normalization_examples():
    f = [("AB", "C"), ("C", "D"), ("D", "E")]
    assert candidate_keys("ABCDE", f) == ["AB"]
    assert bcnf_decompose("ABCDE", f) == ["ABC", "CD", "DE"]
    sci = [("SC", "I"), ("I", "C")]
    assert candidate_keys("SCI", sci) == ["CS", "IS"]
    assert bcnf_decompose("SCI", sci) == ["CI", "IS"]          # SC -> I is lost
    assert minimal_cover([("A", "BC"), ("B", "C"), ("A", "B"), ("AB", "C")]) == [("A", "B"), ("B", "C")]
```

Exponential subset loops are fine here: exam relations have five or six attributes. Closure itself is polynomial in the number of dependencies.

## File organization and indexing math

Disks transfer whole **blocks**, so cost is counted in block accesses. The vocabulary, with record size $R$, block size $B$, $r$ records:

- **Blocking factor** $\text{bfr} = \lfloor B / R \rfloor$ records per block (unspanned), and the file needs $b = \lceil r / \text{bfr} \rceil$ blocks.
- **Linear search** on a key costs $b/2$ block reads on average, $b$ if the value is absent or not a key. **Binary search** on a file sorted by the key costs about $\lceil \log_2 b \rceil$.
- A **primary index** is on the ordering key field: one entry per *block* (sparse). A **clustering index** is on an ordering non-key field: one entry per distinct value. A **secondary index** is on any other field: one entry per *record* (dense) for a key field. A file has at most one primary or clustering index, and any number of secondary ones.
- A **multilevel index** indexes the index. The fan-out is the index blocking factor $\text{fo} = \text{bfr}_i$, and the number of levels is $t = \lceil \log_{\text{fo}} b_1 \rceil$ for $b_1$ first-level blocks. A lookup reads $t + 1$ blocks.

**Worked example.** $r = 30{,}000$ records of $R = 100$ bytes, $B = 1024$, key field $V = 9$ bytes, block pointer $P = 6$ bytes.

| Quantity | Computation | Result |
|---|---|---|
| Data file | bfr $= \lfloor 1024/100 \rfloor$, $b = \lceil 30000/10 \rceil$ | 10 per block, 3000 blocks |
| Linear search (key) | $b / 2$ | 1500 reads |
| Binary search | $\lceil \log_2 3000 \rceil$ | 12 reads |
| Primary index | entry $9 + 6 = 15$ bytes, $\text{bfr}_i = 68$, 3000 entries, $\lceil 3000/68 \rceil$ blocks | 45 blocks, $\lceil \log_2 45 \rceil + 1 = 7$ reads |
| Multilevel primary | level 2 has $\lceil 45/68 \rceil = 1$ block | $t = 2$, so 3 reads |
| Secondary (dense) | 30000 entries, $\lceil 30000/68 \rceil$ blocks | 442 blocks, $9 + 1 = 10$ reads |

**B+ tree order.** With a record pointer of $P_r$ bytes, an internal node of order $p$ holds $p$ tree pointers and $p - 1$ keys; a leaf holds $p_{\text{leaf}}$ key-pointer pairs plus one next-leaf pointer:

$$
p P + (p - 1) V \le B, \qquad p_{\text{leaf}} (V + P_r) + P \le B
$$

With $B = 1024$, $V = 9$, $P = 6$, $P_r = 7$: $15p - 9 \le 1024$ gives $p = 68$, and $16 p_{\text{leaf}} + 6 \le 1024$ gives $p_{\text{leaf}} = 63$.

```python
import math


def blocking(record_size, block_size, n_records):
    bfr = block_size // record_size
    return bfr, math.ceil(n_records / bfr)


def index_levels(first_level_blocks, fanout):
    levels, blocks = 1, first_level_blocks
    while blocks > 1:
        blocks = math.ceil(blocks / fanout)
        levels += 1
    return levels


def bplus_orders(block, key, tree_ptr, rec_ptr):
    p = (block + key) // (tree_ptr + key)                  # p*P + (p-1)*V <= B
    p_leaf = (block - tree_ptr) // (key + rec_ptr)          # p_leaf*(V+Pr) + P <= B
    return p, p_leaf


def test_index_math():
    bfr, b = blocking(100, 1024, 30_000)
    assert (bfr, b) == (10, 3000)
    assert math.ceil(math.log2(b)) == 12
    bfr_i, b1 = blocking(15, 1024, b)                      # primary index: one entry per data block
    assert (bfr_i, b1) == (68, 45)
    assert index_levels(b1, bfr_i) == 2                     # 2 index levels + 1 data block = 3 reads
    assert blocking(15, 1024, 30_000)[1] == 442             # dense secondary index
    assert bplus_orders(1024, 9, 6, 7) == (68, 63)
```

**Hashing.** Static hashing maps a key to one of $M$ buckets; overflow chains grow as the file grows. **Extendible hashing** keeps a directory of $2^d$ pointers (global depth $d$); a full bucket with local depth $d' < d$ splits without touching the directory size, and a full bucket with $d' = d$ doubles the directory. **Linear hashing** splits buckets in a fixed round-robin order with no directory.

## Query processing and optimization

**Join algorithms** for $R \bowtie S$ with $b_R$, $b_S$ blocks and $n_B$ buffer blocks (costs exclude writing the result):

| Algorithm | Cost in block reads | Notes |
|---|---|---|
| Block nested loop | $b_R + \lceil b_R / (n_B - 2) \rceil \, b_S$ | Put the **smaller** file in the outer loop |
| Index nested loop | $b_R + \lvert R \rvert \cdot (\text{index lookup cost})$ | Needs an index on the inner join attribute |
| Sort-merge | sort costs $+ \; b_R + b_S$ | Free if both are already sorted on the join attribute |
| Partition hash join | about $3(b_R + b_S)$ | Partition both, then join matching partitions |

**Example.** EMPLOYEE has 2000 blocks, DEPARTMENT 10 blocks, $n_B = 7$. Department outer: $10 + \lceil 10/5 \rceil \cdot 2000 = 4010$. Employee outer: $2000 + \lceil 2000/5 \rceil \cdot 10 = 6000$. The smaller outer file wins because the inner file is rescanned once per outer chunk.

**Heuristic optimization** rewrites the query tree before costing it:

1. Break conjunctive selections into a cascade of single selections.
2. Push each selection as far down the tree as it can go.
3. Order the leaves so the most restrictive selections and joins run first, and avoid Cartesian products.
4. Combine a Cartesian product followed by a selection into a join.
5. Push projections down, keeping only attributes needed later.

Cost-based optimization then compares plans using catalog statistics: number of tuples, blocks, distinct values per attribute and selectivities. Selectivity of an equality on a key is $1/r$; on a non-key with $d$ distinct values, about $1/d$.

## Transactions and concurrency control

**Schedules.** Two operations **conflict** if they belong to different transactions, touch the same item, and at least one is a write. A schedule is **conflict serializable** if and only if its **precedence graph** (edge $T_i \to T_j$ when an operation of $T_i$ conflicts with and precedes one of $T_j$) has no cycle; any topological order of the graph is an equivalent serial order.

Recoverability is a separate property, about commits:

- **Recoverable**: a transaction commits only after every transaction it read from has committed.
- **Cascadeless**: transactions read only committed data, so one abort never forces another.
- **Strict**: no item is read *or* written until the last transaction that wrote it has ended. Strict implies cascadeless implies recoverable.

<figure>
<svg viewBox="0 0 360 140" width="360" role="img" aria-label="Precedence graph with three nodes T1, T2, T3. Arrows from T1 to T2, from T2 to T3, and from T3 back to T1 form a cycle.">
  <defs><marker id="db47-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <circle cx="60" cy="40" r="20"/><circle cx="300" cy="40" r="20"/><circle cx="180" cy="110" r="20"/>
    <path d="M80 40 L278 40" marker-end="url(#db47-arr)"/>
    <path d="M290 58 L200 100" marker-end="url(#db47-arr)"/>
    <path d="M160 102 L72 58" marker-end="url(#db47-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="60" y="45">T1</text><text x="300" y="45">T2</text><text x="180" y="115">T3</text>
    <text x="180" y="32">r1(X) before w2(X)</text>
    <text x="275" y="95">w2(Y) before r3(Y)</text>
    <text x="85" y="95">w3(Z) before w1(Z)</text>
  </g>
</svg>
<figcaption>A cycle in the precedence graph: no serial order can satisfy all three conflicts, so the schedule is not conflict serializable.</figcaption>
</figure>

```python
def precedence_graph(schedule):
    """schedule: list of (txn, op, item) with op in 'r', 'w'. Returns a set of edges."""
    edges = set()
    for i, (ti, oi, xi) in enumerate(schedule):
        for tj, oj, xj in schedule[i + 1:]:
            if ti != tj and xi == xj and "w" in (oi, oj):
                edges.add((ti, tj))
    return edges


def serial_order(schedule):
    """A topological order of the precedence graph, or None if it has a cycle."""
    edges = precedence_graph(schedule)
    nodes = sorted({t for t, _, _ in schedule})
    indegree = {n: sum(1 for _, v in edges if v == n) for n in nodes}
    order, ready = [], [n for n in nodes if indegree[n] == 0]
    while ready:
        n = ready.pop(0)
        order.append(n)
        for u, v in sorted(edges):
            if u == n:
                indegree[v] -= 1
                if indegree[v] == 0:
                    ready.append(v)
    return order if len(order) == len(nodes) else None


def test_conflict_serializability():
    cyclic = [(1, "r", "X"), (2, "w", "X"), (2, "w", "Y"), (3, "r", "Y"), (3, "w", "Z"), (1, "w", "Z")]
    assert precedence_graph(cyclic) == {(1, 2), (2, 3), (3, 1)}
    assert serial_order(cyclic) is None
    ok = [(1, "r", "X"), (2, "r", "X"), (1, "w", "X"), (2, "w", "Y"), (1, "r", "Y")]
    assert serial_order(ok) == [2, 1]                       # r2(X) before w1(X), and w2(Y) before r1(Y)
```

**Two-phase locking (2PL)**: every transaction acquires all its locks before releasing any (growing phase, then shrinking phase). It guarantees conflict serializability but allows deadlock. Variants:

- **Conservative**: lock everything up front. No deadlock, but you must know the read and write sets.
- **Strict**: hold write locks until commit or abort. Gives strict schedules; the usual choice.
- **Rigorous**: hold all locks until commit or abort. Serial order equals commit order.

**Deadlock prevention with timestamps** (smaller timestamp means older). When $T_i$ requests an item held by $T_j$:

| Scheme | $T_i$ older than $T_j$ | $T_i$ younger than $T_j$ |
|---|---|---|
| Wait-die | $T_i$ waits | $T_i$ dies (aborts, restarts with its old timestamp) |
| Wound-wait | $T_i$ wounds $T_j$ ($T_j$ aborts) | $T_i$ waits |

In both, the older transaction is never the one aborted, so it eventually finishes and no starvation occurs. Detection instead builds a **wait-for graph** and aborts a victim on a cycle.

**Basic timestamp ordering** needs no locks. Each item keeps $\text{read\_TS}(X)$ and $\text{write\_TS}(X)$:

- $T$ reads $X$: abort $T$ if $\text{write\_TS}(X) > \text{TS}(T)$ (a younger transaction already overwrote it); otherwise read and set $\text{read\_TS}(X)$ to the larger of the two.
- $T$ writes $X$: abort $T$ if $\text{read\_TS}(X) > \text{TS}(T)$ or $\text{write\_TS}(X) > \text{TS}(T)$; otherwise write and set $\text{write\_TS}(X) = \text{TS}(T)$.
- **Thomas's write rule** relaxes the last check: if only $\text{write\_TS}(X) > \text{TS}(T)$, skip the obsolete write instead of aborting.

## Recovery from a log

Write-ahead logging and ARIES are explained in [CS 6360](./cs-6360-database-design). The undergraduate exam question is narrower: given a log and a crash point, say which transactions are redone, which are undone, and what each item's value ends up as.

The log records are `[start, T]`, `[write, T, X, old, new]` (old value is the before image, new is the after image), `[commit, T]` and `[checkpoint]`. Two policies:

| Policy | When writes reach the database | After a crash |
|---|---|---|
| Deferred update (NO-UNDO/REDO) | Only after the transaction commits | Redo committed transactions; ignore the rest |
| Immediate update (UNDO/REDO) | Any time, as long as the log record is written first | Undo uncommitted transactions, redo committed ones |

A **checkpoint** forces all dirty buffers to disk, so a transaction that committed *before* the last checkpoint needs nothing. The rules for immediate update, then:

1. **Winners** are transactions with a commit record after the last checkpoint: redo their writes in forward log order, setting each item to the *new* value.
2. **Losers** have a start record and no commit: undo their writes in *backward* log order, setting each item to the *old* value.
3. Transactions that committed before the checkpoint are left alone.

**Worked example.** Immediate update; the system crashes after the last record.

```text
1  [start, T1]
2  [write, T1, A, 10, 20]
3  [start, T2]
4  [write, T2, B, 5, 6]
5  [commit, T1]
6  [checkpoint]
7  [start, T3]
8  [write, T3, C, 1, 2]
9  [write, T2, A, 20, 30]
10 [commit, T3]
   crash
```

T1 committed before the checkpoint: nothing to do. T3 committed after it: redo, so C = 2. T2 never committed: undo backward, record 9 sets A = 20 and record 4 sets B = 5. Final state A = 20, B = 5, C = 2. Under deferred update the same log needs only the redo of T3, because T2's writes never reached the database.

```python
def recover(log, policy="immediate"):
    """log: list of tuples. Returns (redo set, undo set, final values set by recovery)."""
    last_cp = max((i for i, rec in enumerate(log) if rec[0] == "checkpoint"), default=-1)
    started = {rec[1] for rec in log if rec[0] == "start"}
    committed = {rec[1] for rec in log if rec[0] == "commit"}
    winners = {rec[1] for i, rec in enumerate(log) if rec[0] == "commit" and i > last_cp}
    losers = started - committed if policy == "immediate" else set()
    values = {}
    for rec in reversed(log):                              # undo pass, backward
        if rec[0] == "write" and rec[1] in losers:
            values[rec[2]] = rec[3]
    for rec in log:                                        # redo pass, forward
        if rec[0] == "write" and rec[1] in winners:
            values[rec[2]] = rec[4]
    return winners, losers, values


def test_log_recovery():
    log = [("start", "T1"), ("write", "T1", "A", 10, 20), ("start", "T2"),
           ("write", "T2", "B", 5, 6), ("commit", "T1"), ("checkpoint",),
           ("start", "T3"), ("write", "T3", "C", 1, 2), ("write", "T2", "A", 20, 30),
           ("commit", "T3")]
    assert recover(log) == ({"T3"}, {"T2"}, {"A": 20, "B": 5, "C": 2})
    assert recover(log, policy="deferred") == ({"T3"}, set(), {"C": 2})
    q19 = [("start", "T1"), ("write", "T1", "X", 3, 4), ("start", "T2"), ("write", "T2", "Y", 7, 8),
           ("checkpoint",), ("commit", "T1"), ("write", "T2", "X", 4, 9), ("start", "T3"),
           ("write", "T3", "Z", 0, 5), ("commit", "T3")]
    assert recover(q19) == ({"T1", "T3"}, {"T2"}, {"X": 4, "Y": 7, "Z": 5})
```

Redo must be **idempotent**: writing the after image twice gives the same result as writing it once, which is why a crash during recovery is harmless. That is also why the log stores values and not operations such as "add 10".

## Security

- **Discretionary access control** is SQL's `GRANT` and `REVOKE`. `GRANT SELECT ON employee TO alice WITH GRANT OPTION` lets Alice pass the privilege on; revoking from Alice with `CASCADE` also revokes what she granted.
- **Views** restrict access to rows and columns: grant on a view, not the base table.
- **Role-based access control** grants privileges to roles and roles to users.
- **SQL injection** happens when user input is pasted into SQL text. The fix is parameterized queries, where the database never parses input as SQL:

```python
def test_parameterized_query_blocks_injection():
    db = make_company_db()
    evil = "x' OR '1'='1"
    unsafe = db.execute(f"SELECT name FROM employee WHERE ssn = '{evil}'").fetchall()
    safe = db.execute("SELECT name FROM employee WHERE ssn = ?", (evil,)).fetchall()
    assert len(unsafe) == 6 and safe == []
```

## Common exam mistakes

- **Reading cardinality on the wrong side.** In ratio notation the label next to an entity describes the *other* side's count; (min, max) is the reverse.
- **Putting a group condition in `WHERE` or a row condition in `HAVING`.** Rows are filtered, then grouped, then groups are filtered.
- **Using `NOT IN` with a nullable subquery.** One NULL empties the result.
- **Forgetting that division over an empty divisor returns every candidate.**
- **Declaring a relation not in 3NF because of a dependency into a prime attribute.** $X \to A$ with $A$ prime is allowed in 3NF; that is the whole difference from BCNF.
- **Stopping BCNF decomposition early.** Check every new table again, using dependencies implied on that table, not just the original list.
- **Skipping the key table in 3NF synthesis.** Without a table containing a candidate key the decomposition can be lossy.
- **Counting a primary index as dense.** It has one entry per data block, not per record.
- **Forgetting the $+1$ for the data block** after an index search.
- **Putting the larger file in the outer loop** of a block nested loop join.
- **Drawing precedence edges for read-read pairs.** Only pairs with at least one write conflict.
- **Mixing up wait-die and wound-wait.** In both, only the younger transaction is ever aborted.
- **Redoing transactions that committed before the checkpoint**, or undoing in forward order. Undo walks the log backward so the oldest before image wins.

## Explain it simply

A database course is about keeping a big shared notebook correct and fast. Correct means each fact is written in exactly one place, so it can never disagree with itself; normalization is the set of rules for deciding which page each fact belongs on. Fast means finding a fact without reading the whole notebook; indexes are the tabs and the table of contents, and the math on this page counts how many pages you flip. Shared means many people write at once; locking and timestamps are the rules about who waits for whom so nobody's edits are silently lost.

## Practice questions

1. An ER diagram shows STUDENT M, ADVISED_BY, 1 PROFESSOR with a double line from STUDENT. Write the tables and say which column is `NOT NULL`.
2. Using the company schema on this page (employee, department, project, works_on), write SQL for: the names of departments where every employee earns more than 45000.
3. Write SQL for: for each project, its name and the total hours worked on it, listing only projects with more than 30 total hours.
4. Write relational algebra for: names of employees who work on at least one project controlled by department 5.
5. $R(A, B, C, D)$ with $F = \{A \to B,\; B \to C,\; C \to A\}$. Find all candidate keys and the highest normal form.
6. $R(A, B, C, D, E, G)$ with $F = \{A \to BC,\; CD \to E,\; E \to G,\; B \to D\}$. Compute $A^+$ and find the candidate keys.
7. Find a minimal cover of $F = \{A \to BC,\; B \to C,\; AB \to D,\; D \to A\}$ over $R(A, B, C, D)$.
8. Decompose $R(A, B, C, D, E)$ with $F = \{A \to B,\; BC \to D,\; D \to E\}$ into BCNF. Is the result dependency preserving?
9. Is the decomposition of $R(A, B, C)$ with $F = \{A \to B\}$ into $R_1(A, B)$ and $R_2(B, C)$ lossless? Justify with the test.
10. A file has 50,000 records of 200 bytes; blocks are 2048 bytes. How many blocks does the file use, and what does a binary search on the ordering key cost?
11. For the file in question 10, build a primary index with 10-byte keys and 6-byte block pointers. How many first-level index blocks are there, how many levels does a multilevel index need, and how many block reads does a lookup take?
12. Block size 512 bytes, key 10 bytes, tree pointer 6 bytes, record pointer 8 bytes. Find the order of internal nodes and leaves of a B+ tree.
13. $b_R = 400$, $b_S = 100$, $n_B = 12$. Compute block nested loop join cost with each file as the outer file.
14. Is the schedule $r_1(X), r_2(Y), w_1(Y), r_3(Y), w_2(X), w_3(Z)$ conflict serializable? If so, give an equivalent serial order.
15. Is the schedule $w_1(X), r_2(X), c_2, c_1$ recoverable? What about $w_1(X), r_2(X), c_1, c_2$?
16. Under wait-die and under wound-wait, what happens when $T_5$ (timestamp 5) requests a lock held by $T_9$, and when $T_9$ requests a lock held by $T_5$?
17. Under basic timestamp ordering, $\text{read\_TS}(X) = 8$ and $\text{write\_TS}(X) = 4$. What happens when a transaction with timestamp 6 tries to write $X$? With timestamp 10? What does Thomas's write rule change, if anything?
18. Why does a parameterized query stop SQL injection while escaping quotes by hand is fragile?
19. Immediate update with checkpoints. The log is `[start, T1] [write, T1, X, 3, 4] [start, T2] [write, T2, Y, 7, 8] [checkpoint] [commit, T1] [write, T2, X, 4, 9] [start, T3] [write, T3, Z, 0, 5] [commit, T3]`, then a crash. Which transactions are redone and undone, and what are X, Y and Z after recovery?
20. Why does a deferred-update system never need before images in its log?

::: details Answers
1. `professor(pid, ...)` and `student(sid, ..., advisor_pid)` with `advisor_pid REFERENCES professor(pid) NOT NULL`. The relationship is 1:N with each student advised by one professor, so the foreign key goes on the student side, and total participation of STUDENT makes it NOT NULL.
2. `SELECT d.dname FROM department d WHERE NOT EXISTS (SELECT * FROM employee e WHERE e.dno = d.dnumber AND e.salary <= 45000);` On the sample data the answer is HQ only: Admin has Eli at 40000 and Research has Cai at exactly 45000. Note that a department with no employees would also qualify (vacuous truth); add `AND EXISTS (SELECT * FROM employee e WHERE e.dno = d.dnumber)` if that is not wanted. `SELECT dname ... GROUP BY ... HAVING MIN(salary) > 45000` is an equivalent answer that excludes empty departments automatically.
3. `SELECT p.pname, SUM(w.hours) FROM project p JOIN works_on w ON w.pno = p.pnumber GROUP BY p.pnumber, p.pname HAVING SUM(w.hours) > 30;` On the sample data: X has 65 hours, Y 40, Z 60, so all three qualify.
4. $\pi_{\text{name}}\big(\text{EMPLOYEE} \bowtie_{\text{ssn}=\text{essn}} (\text{WORKS\_ON} \bowtie_{\text{pno}=\text{pnumber}} \sigma_{\text{dnum}=5}(\text{PROJECT}))\big)$. Pushing the selection onto PROJECT first is the efficient form.
5. $D$ appears on no right side, so it is in every key. $A$, $B$, $C$ are mutually determined, so the keys are $AD$, $BD$ and $CD$. Every attribute is prime, so 3NF holds trivially; BCNF fails because $A \to B$ has a left side that is not a superkey. The relation is in 3NF.
6. $A^+$: start $\{A\}$, add $B, C$ (from $A \to BC$), add $D$ (from $B \to D$), add $E$ (from $CD \to E$), add $G$. So $A^+ = ABCDEG$. $A$ appears on no right side, so it is in every key, and $A$ alone is a key. The only candidate key is $A$.
7. Split: $A \to B, A \to C, B \to C, AB \to D, D \to A$. In $AB \to D$, $B$ is extraneous because $A^+ \supseteq \{D\}$ (from $A \to B$ we get $AB$, so $AB \to D$ fires), giving $A \to D$. $A \to C$ is redundant via $A \to B \to C$. Minimal cover: $\{A \to B,\; B \to C,\; A \to D,\; D \to A\}$.
8. Key: $A$ and $C$ appear on no right side; $\{A, C\}^+ = ABCDE$, so $AC$ is the key. $A \to B$ violates: $A^+ = AB$, split into $R_1(A, B)$ and $R_2(A, C, D, E)$. In $R_2$, $D \to E$ violates ($D^+ \cap R_2 = DE$): split into $R_3(D, E)$ and $R_4(A, C, D)$. In $R_4$, $AC \to D$ holds (via $B$) and $AC$ is its key, so it is in BCNF. Result $\{AB, DE, ACD\}$. $BC \to D$ is not preserved: no table contains $B$, $C$ and $D$ together, and it cannot be derived from the projected dependencies $A \to B$, $D \to E$, $AC \to D$.
9. No. $R_1 \cap R_2 = \{B\}$, and $B$ determines neither $R_1$ (needs $A$) nor $R_2$ (needs $C$). Rows $(1, b, 1)$ and $(2, b, 2)$ split and rejoin into four rows, two of them spurious.
10. bfr $= \lfloor 2048/200 \rfloor = 10$, so $b = 50000/10 = 5000$ blocks. Binary search costs $\lceil \log_2 5000 \rceil = 13$ block reads.
11. Entry size 16 bytes, $\text{bfr}_i = 2048/16 = 128$. One entry per data block gives 5000 entries in $\lceil 5000/128 \rceil = 40$ blocks. Level 2 needs $\lceil 40/128 \rceil = 1$ block, so $t = 2$ levels, and a lookup reads $2 + 1 = 3$ blocks. (Binary search on the single-level index would cost $\lceil \log_2 40 \rceil + 1 = 7$.)
12. Internal: $6p + 10(p - 1) \le 512$ gives $16p \le 522$, $p = 32$. Leaf: $18 p_{\text{leaf}} + 6 \le 512$ gives $p_{\text{leaf}} = 28$ (since $18 \cdot 28 = 504$ and $504 + 6 = 510$; 29 would need 528).
13. $n_B - 2 = 10$. $R$ outer: $400 + \lceil 400/10 \rceil \cdot 100 = 400 + 4000 = 4400$. $S$ outer: $100 + \lceil 100/10 \rceil \cdot 400 = 100 + 4000 = 4100$. The smaller file outside is cheaper.
14. Conflicts: $r_1(X)$ before $w_2(X)$ gives $T_1 \to T_2$; $r_2(Y)$ before $w_1(Y)$ gives $T_2 \to T_1$. That is a cycle, so the schedule is not conflict serializable (the $T_1 \to T_3$ edge from $w_1(Y), r_3(Y)$ does not matter).
15. The first is not recoverable: $T_2$ read $X$ written by $T_1$ and committed before $T_1$; if $T_1$ then aborts, $T_2$ committed on data that never existed. The second is recoverable because $T_2$ commits after $T_1$. It is still not cascadeless, since $T_2$ read uncommitted data.
16. $T_5$ is older. Wait-die: $T_5$ requesting from $T_9$ waits; $T_9$ requesting from $T_5$ dies. Wound-wait: $T_5$ requesting from $T_9$ wounds $T_9$, which aborts; $T_9$ requesting from $T_5$ waits.
17. Timestamp 6: $\text{read\_TS}(X) = 8 > 6$, so a younger transaction has already read the old value; the write is rejected and the transaction aborts. Thomas's rule does not help, because the failing check is the read timestamp. Timestamp 10: both timestamps are smaller than 10, so the write succeeds and $\text{write\_TS}(X)$ becomes 10.
18. With a parameter, the SQL text is parsed once with a placeholder and the input is sent separately as a value, so it can never change the query's structure. Hand escaping depends on getting every quoting rule, encoding and context right for every input, and one missed case is an injection.
19. T1 commits *after* the checkpoint, so it is a winner and is redone (X = 4), even though its write happened before the checkpoint. T3 committed: redo, Z = 5. T2 never committed: undo backward, so its write of X is reversed to 4 and its write of Y to 7. Order matters for X: undo pass sets X = 4 (T2's before image), redo pass sets X = 4 (T1's after image), agreeing. Final X = 4, Y = 7, Z = 5.
20. Under deferred update an uncommitted transaction's writes never reach the database, so there is never anything to undo. Only after images, used for redo, are needed.
:::

## Further reading

- [CMU 15-445/645 Database Systems](https://15445.courses.cs.cmu.edu/) by Andy Pavlo. Free lecture videos and notes on storage, indexing, joins, concurrency control and recovery.
- [Database Design, 2nd edition](https://opentextbc.ca/dbdesign01/) by Adrienne Watt (BCcampus Open Education, CC BY 4.0). Free textbook on ER modeling, functional dependencies and normalization.
- [SQLite documentation: SELECT](https://www.sqlite.org/lang_select.html). The exact semantics of the SQL used in the examples above.
- [Use The Index, Luke](https://use-the-index-luke.com/) by Markus Winand. Free guide to how indexes serve real SQL queries.
- [CS 6360: Database Design](./cs-6360-database-design) and [SQL in practice](../system-design/sql-in-practice) in this book.
