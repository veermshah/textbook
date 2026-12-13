---
title: "SQL in practice"
description: "Runnable SQL: joins, GROUP BY and HAVING, subqueries and CTEs, window functions, NULL logic, indexes and EXPLAIN, transactions and isolation levels."
---

# SQL in practice

**SQL** is the language for querying relational databases. This chapter works through it with runnable examples: joins, `GROUP BY`, subqueries and CTEs, window functions, `NULL` logic, indexes and query plans, and transactions with their isolation levels.

## Where this fits

[System design fundamentals](./fundamentals#databases-sql-and-nosql) treats a relational database as a box with properties: transactions, indexes, replicas. This chapter opens the box from the user's side. It is about writing queries that return the right rows, reading a query plan to see why one is slow, and using transactions so that concurrent users do not corrupt each other's work.

The theory behind tables (keys, normal forms, relational algebra) and the machinery underneath (B+ trees, query optimizers, recovery) belong to [CS 6360: Database Design](../coursework/cs-6360-database-design). This chapter is the practical side: enough of a mental model to write and debug SQL every day.

Every example runs against SQLite through Python's built-in `sqlite3` module, so you can paste the code and change it. The SQL is standard and works with small changes in PostgreSQL and MySQL. Differences that matter are pointed out.

## The mental model: a query is a pipeline over rows

A table is a set of rows. A query describes a new table in terms of existing ones. You say **what** rows you want and the database decides **how** to find them. That split is why the same query can take a millisecond or a minute depending on indexes, without a word of it changing.

The clauses of a `SELECT` are written in one order and evaluated in another.

<figure>
<svg viewBox="15 6 410 240" width="410" role="img" aria-label="Eight steps in order: FROM and JOIN, WHERE, GROUP BY, HAVING, window functions, SELECT, ORDER BY, LIMIT">
  <defs><marker id="ah-sql-order" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="20" y="12" width="185" height="44" rx="4" fill="currentColor" fill-opacity="0.08"/>
    <rect x="235" y="12" width="185" height="44" rx="4"/>
    <rect x="20" y="74" width="185" height="44" rx="4" fill="currentColor" fill-opacity="0.08"/>
    <rect x="235" y="74" width="185" height="44" rx="4"/>
    <rect x="20" y="136" width="185" height="44" rx="4" fill="currentColor" fill-opacity="0.08"/>
    <rect x="235" y="136" width="185" height="44" rx="4"/>
    <rect x="20" y="198" width="185" height="44" rx="4" fill="currentColor" fill-opacity="0.08"/>
    <rect x="235" y="198" width="185" height="44" rx="4"/>
    <path d="M205 34 L233 34" marker-end="url(#ah-sql-order)"/>
    <path d="M327 56 L114 72" marker-end="url(#ah-sql-order)"/>
    <path d="M205 96 L233 96" marker-end="url(#ah-sql-order)"/>
    <path d="M327 118 L114 134" marker-end="url(#ah-sql-order)"/>
    <path d="M205 158 L233 158" marker-end="url(#ah-sql-order)"/>
    <path d="M327 180 L114 196" marker-end="url(#ah-sql-order)"/>
    <path d="M205 220 L233 220" marker-end="url(#ah-sql-order)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="112.5" y="30.5" font-weight="600">1. FROM, JOIN</text>
    <text x="112.5" y="46.5" font-size="12">build rows</text>
    <text x="327.5" y="30.5" font-weight="600">2. WHERE</text>
    <text x="327.5" y="46.5" font-size="12">filter rows</text>
    <text x="112.5" y="92.5" font-weight="600">3. GROUP BY</text>
    <text x="112.5" y="108.5" font-size="12">form groups</text>
    <text x="327.5" y="92.5" font-weight="600">4. HAVING</text>
    <text x="327.5" y="108.5" font-size="12">filter groups</text>
    <text x="112.5" y="154.5" font-weight="600">5. Windows</text>
    <text x="112.5" y="170.5" font-size="12">per-row over a set</text>
    <text x="327.5" y="154.5" font-weight="600">6. SELECT</text>
    <text x="327.5" y="170.5" font-size="12">pick columns</text>
    <text x="112.5" y="216.5" font-weight="600">7. ORDER BY</text>
    <text x="112.5" y="232.5" font-size="12">sort</text>
    <text x="327.5" y="216.5" font-weight="600">8. LIMIT</text>
    <text x="327.5" y="232.5" font-size="12">cut</text>
  </g>
</svg>
<figcaption>The logical order in which a query is evaluated. It differs from the order in which it is written, which explains most rules about what can be referenced where.</figcaption>
</figure>

This order explains rules that otherwise look arbitrary:

- `WHERE` cannot use an aggregate such as `SUM(amount)`, because groups do not exist yet at step 2. That is what `HAVING` is for.
- `WHERE` cannot use a column alias defined in `SELECT`, because `SELECT` runs later.
- `ORDER BY` can use a `SELECT` alias, because it runs after.
- A window function cannot appear in `WHERE`, because windows are computed after filtering and grouping.

### The example data

Four customers and six orders. Dee has no orders. Order 6 was placed by a guest and has no customer. Those two rows exist to make joins and NULLs interesting.

```python
import sqlite3

db = sqlite3.connect(":memory:", isolation_level=None)   # autocommit; transactions are explicit
db.executescript("""
CREATE TABLE customers (
    id   INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT                          -- may be NULL
);
CREATE TABLE orders (
    id          INTEGER PRIMARY KEY,
    customer_id INTEGER REFERENCES customers(id),   -- NULL for guest orders
    amount      INTEGER NOT NULL,
    status      TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
INSERT INTO customers VALUES (1,'Ada','Austin'), (2,'Ben','Boston'), (3,'Cy','Austin'), (4,'Dee',NULL);
INSERT INTO orders VALUES
    (1, 1,    50, 'paid',     '2026-01-05'),
    (2, 1,    30, 'paid',     '2026-01-20'),
    (3, 2,    20, 'refunded', '2026-01-07'),
    (4, 2,    70, 'paid',     '2026-02-02'),
    (5, 3,    40, 'paid',     '2026-02-10'),
    (6, NULL, 15, 'paid',     '2026-02-11');
""")


def q(sql, *params):
    """Run a query and return all rows as a list of tuples."""
    return db.execute(sql, params).fetchall()


assert q("SELECT name FROM customers WHERE city = ? ORDER BY name", "Austin") == [("Ada",), ("Cy",)]
```

The `?` is a **parameter placeholder**. The value travels separately from the SQL text, so it can never be mistaken for SQL. Building queries by gluing strings together is how SQL injection happens, which [Security fundamentals](../software-engineering/security-fundamentals#injection) demonstrates.

## Joins

A join combines rows from two tables that satisfy a condition. Think of it as: take every pair of one row from A and one row from B, and keep the pairs where the `ON` condition is true. The join types differ only in what happens to rows that found no partner.

<figure>
<svg viewBox="15 12 410 112" width="410" role="img" aria-label="Three Venn diagrams: inner join keeps the overlap, left join keeps all of A, full join keeps everything">
  <defs><marker id="ah-joins" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <circle cx="57" cy="56" r="34" fill="currentColor" fill-opacity="0"/>
    <circle cx="93" cy="56" r="34" fill="currentColor" fill-opacity="0"/>
    <path d="M75 27.2 A34 34 0 0 1 75 84.8 A34 34 0 0 1 75 27.2 z" fill="currentColor" fill-opacity="0.3" stroke="none"/>
    <circle cx="202" cy="56" r="34" fill="currentColor" fill-opacity="0.18"/>
    <circle cx="238" cy="56" r="34" fill="currentColor" fill-opacity="0"/>
    <path d="M220 27.2 A34 34 0 0 1 220 84.8 A34 34 0 0 1 220 27.2 z" fill="currentColor" fill-opacity="0.3" stroke="none"/>
    <circle cx="347" cy="56" r="34" fill="currentColor" fill-opacity="0.18"/>
    <circle cx="383" cy="56" r="34" fill="currentColor" fill-opacity="0.18"/>
    <path d="M365 27.2 A34 34 0 0 1 365 84.8 A34 34 0 0 1 365 27.2 z" fill="currentColor" fill-opacity="0.3" stroke="none"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="75" y="112" text-anchor="middle" font-size="13" font-weight="600">INNER JOIN</text>
    <text x="39" y="60" text-anchor="middle" font-size="12">A</text>
    <text x="111" y="60" text-anchor="middle" font-size="12">B</text>
    <text x="220" y="112" text-anchor="middle" font-size="13" font-weight="600">LEFT JOIN</text>
    <text x="184" y="60" text-anchor="middle" font-size="12">A</text>
    <text x="256" y="60" text-anchor="middle" font-size="12">B</text>
    <text x="365" y="112" text-anchor="middle" font-size="13" font-weight="600">FULL JOIN</text>
    <text x="329" y="60" text-anchor="middle" font-size="12">A</text>
    <text x="401" y="60" text-anchor="middle" font-size="12">B</text>
  </g>
</svg>
<figcaption>Which rows survive each join. Shaded regions are kept. Rows kept from only one side get NULL in the other side's columns.</figcaption>
</figure>

| Join | Keeps |
|---|---|
| `INNER JOIN` | Only matching pairs |
| `LEFT JOIN` | Matching pairs, plus every unmatched left row with NULLs on the right |
| `RIGHT JOIN` | The mirror image. Rarely needed: swap the tables and use `LEFT`. |
| `FULL JOIN` | Matching pairs plus unmatched rows from both sides |
| `CROSS JOIN` | Every pair, with no condition |

```python
# INNER JOIN: only orders that have a customer, only customers that have orders.
inner = q("""
    SELECT c.name, o.id
    FROM customers AS c
    JOIN orders AS o ON o.customer_id = c.id
    ORDER BY o.id
""")
assert inner == [("Ada", 1), ("Ada", 2), ("Ben", 3), ("Ben", 4), ("Cy", 5)]   # no Dee, no order 6

# LEFT JOIN: every customer appears, even with no orders.
left = q("""
    SELECT c.name, COUNT(o.id)
    FROM customers AS c
    LEFT JOIN orders AS o ON o.customer_id = c.id
    GROUP BY c.id
    ORDER BY c.id
""")
assert left == [("Ada", 2), ("Ben", 2), ("Cy", 1), ("Dee", 0)]
```

`COUNT(o.id)` counts non-NULL values, so Dee's single all-NULL row counts as zero. `COUNT(*)` would have reported 1 for Dee, which is wrong.

### Finding rows with no match

A left join followed by `IS NULL` on the right side's key finds rows that have no partner. This is called an anti-join.

```python
no_orders = q("""
    SELECT c.name
    FROM customers AS c
    LEFT JOIN orders AS o ON o.customer_id = c.id
    WHERE o.id IS NULL
""")
assert no_orders == [("Dee",)]
```

### The filter that quietly turns a left join into an inner join

A condition on the right table behaves differently depending on where it is written. In `ON` it decides which rows count as matches. In `WHERE` it runs after the join and throws away the NULL-padded rows, because `NULL = 'paid'` is not true.

```python
in_where = q("""
    SELECT c.name, COUNT(o.id)
    FROM customers AS c
    LEFT JOIN orders AS o ON o.customer_id = c.id
    WHERE o.status = 'paid'
    GROUP BY c.id ORDER BY c.id
""")
assert in_where == [("Ada", 2), ("Ben", 1), ("Cy", 1)]            # Dee has vanished

in_on = q("""
    SELECT c.name, COUNT(o.id)
    FROM customers AS c
    LEFT JOIN orders AS o ON o.customer_id = c.id AND o.status = 'paid'
    GROUP BY c.id ORDER BY c.id
""")
assert in_on == [("Ada", 2), ("Ben", 1), ("Cy", 1), ("Dee", 0)]   # Dee kept, with zero paid orders
```

### Joins multiply rows

If a customer has 2 orders and 3 support tickets, joining both tables to `customers` produces $2 \times 3 = 6$ rows for that customer, and any `SUM` over them is inflated. The symptom is totals that are too large by a whole-number factor. The fix is to aggregate each table to one row per customer first, in a subquery or CTE, and then join the results.

## Grouping and aggregates

`GROUP BY` collapses rows that share a value into one output row per group. Aggregate functions (`COUNT`, `SUM`, `AVG`, `MIN`, `MAX`) compute one value per group.

```python
paid_totals = q("""
    SELECT c.name, SUM(o.amount) AS total, COUNT(*) AS n
    FROM orders AS o
    JOIN customers AS c ON c.id = o.customer_id
    WHERE o.status = 'paid'            -- filters rows, before grouping
    GROUP BY c.id
    HAVING SUM(o.amount) >= 70         -- filters groups, after grouping
    ORDER BY total DESC
""")
assert paid_totals == [("Ada", 80, 2), ("Ben", 70, 1)]             # Cy's 40 is filtered out by HAVING
```

**`WHERE` filters rows. `HAVING` filters groups.** A condition that does not involve an aggregate belongs in `WHERE`, where it also lets the database skip rows early.

**The single-value rule.** Every column in the `SELECT` list of a grouped query must either appear in `GROUP BY` or be inside an aggregate. Otherwise the database has many values for the group and no rule for picking one. PostgreSQL rejects such a query. SQLite and older MySQL settings accept it and return an arbitrary row's value, which is worse than an error. The one exception is a column that the grouped columns fully determine: the example above selects `c.name` while grouping by `c.id`, and since `id` is the primary key there is only one name per group. PostgreSQL recognizes this case and accepts it.

Conditional aggregation answers several questions in one pass:

```python
by_status = q("""
    SELECT COUNT(*),
           SUM(CASE WHEN status = 'paid' THEN amount ELSE 0 END),
           SUM(CASE WHEN status = 'refunded' THEN 1 ELSE 0 END)
    FROM orders
""")
assert by_status == [(6, 205, 1)]
```

## Subqueries and CTEs

A **subquery** is a query inside another query. It can stand wherever its result shape fits.

| Shape | Returns | Used as |
|---|---|---|
| Scalar | One row, one column | A value: `amount > (SELECT AVG(...))` |
| Column | Many rows, one column | A list: `id IN (SELECT ...)` |
| Table | Many rows, many columns | A table in `FROM` |
| Existence | Whether any row exists | `EXISTS (SELECT ...)` |

```python
# Scalar subquery: orders above the average amount (the average is 37.5).
assert q("SELECT id FROM orders WHERE amount > (SELECT AVG(amount) FROM orders) ORDER BY id") == [(1,), (4,), (5,)]

# Correlated subquery: it refers to the outer row, so it is evaluated per outer row.
biggest = q("""
    SELECT o.customer_id, o.id
    FROM orders AS o
    WHERE o.amount = (SELECT MAX(amount) FROM orders WHERE customer_id = o.customer_id)
    ORDER BY o.customer_id
""")
assert biggest == [(1, 1), (2, 4), (3, 5)]

# EXISTS: customers with at least one refunded order.
assert q("""
    SELECT name FROM customers AS c
    WHERE EXISTS (SELECT 1 FROM orders WHERE customer_id = c.id AND status = 'refunded')
""") == [("Ben",)]
```

### Common table expressions

A **CTE** names a subquery with `WITH` so the main query can read top to bottom. Use one whenever a query has more than one logical step.

```python
monthly = q("""
    WITH paid AS (
        SELECT substr(created_at, 1, 7) AS month, amount
        FROM orders
        WHERE status = 'paid'
    ),
    by_month AS (
        SELECT month, SUM(amount) AS revenue FROM paid GROUP BY month
    )
    SELECT month, revenue FROM by_month ORDER BY month
""")
assert monthly == [("2026-01", 80), ("2026-02", 125)]
```

A **recursive CTE** refers to itself. It has a starting query, then a step that is applied repeatedly to the rows produced so far until it produces nothing new. It is the standard way to walk a hierarchy of unknown depth.

```python
db.executescript("""
CREATE TABLE staff (id INTEGER PRIMARY KEY, name TEXT, manager_id INTEGER);
INSERT INTO staff VALUES (1,'Root',NULL), (2,'Mia',1), (3,'Noor',2), (4,'Omar',2), (5,'Pat',1);
""")
reports = q("""
    WITH RECURSIVE under(id, name, depth) AS (
        SELECT id, name, 0 FROM staff WHERE name = 'Mia'            -- start
        UNION ALL
        SELECT s.id, s.name, u.depth + 1                             -- step
        FROM staff AS s JOIN under AS u ON s.manager_id = u.id
    )
    SELECT name, depth FROM under ORDER BY depth, name
""")
assert reports == [("Mia", 0), ("Noor", 1), ("Omar", 1)]
```

## Window functions

`GROUP BY` answers "one number per group" and loses the individual rows. A **window function** computes a value for each row from a set of related rows, and keeps every row. It is what you need for rankings, running totals, and comparisons with the previous row.

The syntax is a function followed by `OVER (...)`:

- `PARTITION BY` splits rows into independent groups, like `GROUP BY` without the collapse.
- `ORDER BY` inside `OVER` orders rows within each partition.
- An optional **frame** says which rows around the current one take part.

```python
running = q("""
    SELECT id, amount,
           SUM(amount) OVER (ORDER BY created_at, id) AS running_total,
           amount - LAG(amount) OVER (ORDER BY created_at, id) AS change
    FROM orders
    WHERE status = 'paid'
    ORDER BY created_at, id
""")
assert running == [
    (1, 50, 50, None),      # no previous row, so LAG is NULL
    (2, 30, 80, -20),
    (4, 70, 150, 40),
    (5, 40, 190, -30),
    (6, 15, 205, -25),
]
```

### Top N per group

"The largest order for each customer" and "the latest event for each user" are the same pattern: number the rows within each partition, then keep number 1. The window function has to be computed in a CTE or subquery first, because `WHERE` runs before windows.

```python
top_order = q("""
    WITH ranked AS (
        SELECT customer_id, id, amount,
               ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY amount DESC, id) AS rn
        FROM orders
        WHERE customer_id IS NOT NULL
    )
    SELECT customer_id, id, amount FROM ranked WHERE rn = 1 ORDER BY customer_id
""")
assert top_order == [(1, 1, 50), (2, 4, 70), (3, 5, 40)]
```

### Three ways to number rows

They differ only in how they treat ties.

```python
ranks = q("""
    SELECT score,
           ROW_NUMBER() OVER (ORDER BY score DESC),
           RANK()       OVER (ORDER BY score DESC),
           DENSE_RANK() OVER (ORDER BY score DESC)
    FROM (SELECT 90 AS score UNION ALL SELECT 80 UNION ALL SELECT 80 UNION ALL SELECT 70)
    ORDER BY score DESC
""")
assert [r[1] for r in ranks] == [1, 2, 3, 4]     # ROW_NUMBER: always distinct, ties broken arbitrarily
assert [r[2] for r in ranks] == [1, 2, 2, 4]     # RANK: ties share a rank, then a gap
assert [r[3] for r in ranks] == [1, 2, 2, 3]     # DENSE_RANK: ties share a rank, no gap
```

### Frames

With an `ORDER BY` and no explicit frame, an aggregate window covers everything from the start of the partition to the current row, which gives a running total. One detail surprises people: that default frame also includes all rows that tie with the current row in the ordering. A frame written with `ROWS` counts physical rows and has no such surprise. A moving average over the current and two previous rows is:

```python
moving = q("""
    SELECT id, AVG(amount) OVER (ORDER BY id ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)
    FROM orders ORDER BY id
""")
assert moving[0] == (1, 50.0)                    # only one row available
assert moving[2] == (3, (50 + 30 + 20) / 3)
assert moving[5] == (6, (70 + 40 + 15) / 3)
```

## NULL and three-valued logic

`NULL` means "no value here". It is not zero and not an empty string. Any comparison with NULL yields neither true nor false but a third result, **unknown**, and `WHERE` keeps a row only when the condition is true.

| Expression | Result |
|---|---|
| `NULL = NULL` | unknown |
| `NULL <> 1` | unknown |
| `NULL AND FALSE` | false |
| `NULL OR TRUE` | true |
| `NOT NULL` | unknown |
| `x IS NULL` | true or false, never unknown |

```python
assert q("SELECT NULL = NULL, NULL <> 1, NULL IS NULL") == [(None, None, 1)]

# A filter and its opposite do not cover all rows: Dee's city is NULL.
assert q("SELECT COUNT(*) FROM customers WHERE city = 'Austin'") == [(2,)]
assert q("SELECT COUNT(*) FROM customers WHERE city <> 'Austin'") == [(1,)]      # 2 + 1 is not 4

# Aggregates skip NULLs. COUNT(*) counts rows; COUNT(column) counts non-NULL values.
assert q("SELECT COUNT(*), COUNT(city) FROM customers") == [(4, 3)]

# COALESCE returns its first non-NULL argument.
assert q("SELECT COALESCE(city, 'unknown') FROM customers WHERE name = 'Dee'") == [("unknown",)]
```

### The NOT IN trap

`x NOT IN (a, b, NULL)` means `x <> a AND x <> b AND x <> NULL`. The last term is unknown, so the whole expression can never be true. If the subquery returns a single NULL, `NOT IN` returns no rows at all.

```python
# "Customers with no orders", written with NOT IN. Order 6 has a NULL customer_id.
assert q("SELECT name FROM customers WHERE id NOT IN (SELECT customer_id FROM orders)") == []

# NOT EXISTS has no such problem.
assert q("""
    SELECT name FROM customers AS c
    WHERE NOT EXISTS (SELECT 1 FROM orders WHERE customer_id = c.id)
""") == [("Dee",)]
```

Prefer `NOT EXISTS` over `NOT IN` whenever the inner column can be NULL.

## Indexes and EXPLAIN

[Fundamentals](./fundamentals#indexes) explains what an index is. Here is how to see whether a query uses one. Every database has a command that shows its plan for a query without running it. In SQLite it is `EXPLAIN QUERY PLAN`. In PostgreSQL and MySQL it is `EXPLAIN`.

```python
def plan(sql):
    return " | ".join(row[3] for row in db.execute("EXPLAIN QUERY PLAN " + sql))


lookup = "SELECT id, amount FROM orders WHERE customer_id = 2"
assert plan(lookup).startswith("SCAN")                      # reads every row of the table

db.execute("CREATE INDEX orders_by_customer ON orders (customer_id, created_at)")
assert "SEARCH" in plan(lookup)
assert "USING INDEX orders_by_customer" in plan(lookup)     # jumps to the matching rows
```

A **scan** reads the whole table: $O(n)$. A **search** descends the index: $O(\log n)$ plus the rows returned. On six rows the difference is nothing. On sixty million it is the difference between milliseconds and minutes.

What the plan teaches about writing queries:

```python
# The leading column rule: this index starts with customer_id, so a filter on
# created_at alone cannot use it.
assert plan("SELECT id FROM orders WHERE created_at >= '2026-02-01'").startswith("SCAN")

# A function applied to the indexed column hides it from the index.
assert plan("SELECT id FROM orders WHERE abs(customer_id) = 2").startswith("SCAN")

# If the index contains every column the query needs, the table is never touched.
covering = plan("SELECT created_at FROM orders WHERE customer_id = 2")
assert "USING COVERING INDEX orders_by_customer" in covering

# An index also provides order: equality on the first column, sorted by the second.
ordered = plan("SELECT created_at FROM orders WHERE customer_id = 2 ORDER BY created_at")
assert "TEMP B-TREE" not in ordered                         # no separate sort step
```

Rules that follow:

- **Index the columns in `WHERE`, `JOIN ... ON` and `ORDER BY`** of your frequent queries.
- **In a composite index, put equality columns first**, then the range or sort column.
- **Keep indexed columns bare in conditions.** `WHERE created_at >= '2026-02-01'` can use an index. `WHERE substr(created_at, 1, 7) = '2026-02'` cannot.
- **Low-selectivity columns make poor indexes.** If half the rows have `status = 'paid'`, reading half the table through an index is slower than scanning it.
- **Every index slows writes.** Each insert and update must maintain all of them.
- **Measure.** In PostgreSQL, `EXPLAIN ANALYZE` runs the query and reports actual row counts and times next to the estimates. A large gap between estimated and actual rows is the usual sign of a bad plan.

### The N+1 query problem

A common performance bug is not one slow query but hundreds of fast ones. Code loads a list of 100 customers and then, in a loop, runs one query per customer to fetch their orders: 101 round trips. Each costs [network latency](./fundamentals#numbers-to-know). One join, or one `WHERE customer_id IN (...)`, replaces all of them. Object-relational mappers make this bug easy to write, because the loop does not look like a query.

## Transactions

A **transaction** groups statements so that they succeed or fail as a unit. The standard example is a transfer: money must not leave one account without arriving in the other.

```python
db.executescript("""
CREATE TABLE accounts (id INTEGER PRIMARY KEY, balance INTEGER NOT NULL CHECK (balance >= 0));
INSERT INTO accounts VALUES (1, 100), (2, 50);
""")


def transfer(src, dst, amount):
    db.execute("BEGIN")
    try:
        db.execute("UPDATE accounts SET balance = balance + ? WHERE id = ?", (amount, dst))
        db.execute("UPDATE accounts SET balance = balance - ? WHERE id = ?", (amount, src))
        db.execute("COMMIT")
        return True
    except sqlite3.IntegrityError:
        db.execute("ROLLBACK")          # undo the credit that already happened
        return False


assert transfer(1, 2, 30) is True
assert q("SELECT balance FROM accounts ORDER BY id") == [(70,), (80,)]

assert transfer(1, 2, 500) is False     # the debit would break CHECK (balance >= 0)
assert q("SELECT balance FROM accounts ORDER BY id") == [(70,), (80,)]   # nothing changed
```

In the failed transfer the credit to account 2 had already been applied when the debit was rejected. `ROLLBACK` removed it. That is atomicity, the A in [ACID](./fundamentals#databases-sql-and-nosql).

### What goes wrong when transactions overlap

Isolation is about transactions that run at the same time. Without it, these anomalies appear:

| Anomaly | What happens |
|---|---|
| Dirty read | You read a change another transaction has not committed, and it then rolls back |
| Non-repeatable read | You read a row twice and get different values, because another transaction committed in between |
| Phantom | You run the same search twice and new rows appear |
| Lost update | Two transactions read a value, both compute a new one, and the second write erases the first |
| Write skew | Two transactions each check a rule, each makes a change that is fine alone, and together they break the rule |

The lost update is the one most often written by accident:

| Step | Transaction A | Transaction B |
|---|---|---|
| 1 | Reads stock = 5 | |
| 2 | | Reads stock = 5 |
| 3 | Writes stock = 4 | |
| 4 | | Writes stock = 4 |

Two items were sold and the stock went down by one. It is the same race as the [rate limiter counter](./worked-designs#deep-dive-the-race). Three fixes, from simplest to heaviest:

1. **Let the database do the arithmetic.** `UPDATE items SET stock = stock - 1 WHERE id = ? AND stock > 0` reads and writes in one atomic statement. Check the number of affected rows to see whether it succeeded.
2. **Lock the row while you think.** `SELECT ... FOR UPDATE` (PostgreSQL, MySQL) makes other writers wait until you commit.
3. **Optimistic concurrency.** Keep a `version` column. Write with `WHERE id = ? AND version = ?` and bump the version. If no row was affected, someone else got there first: reload and retry.

```python
db.executescript("""
CREATE TABLE items (id INTEGER PRIMARY KEY, stock INTEGER NOT NULL, version INTEGER NOT NULL);
INSERT INTO items VALUES (1, 5, 1);
""")


def sell_with_version(seen_stock, seen_version):
    cur = db.execute(
        "UPDATE items SET stock = ?, version = version + 1 WHERE id = 1 AND version = ?",
        (seen_stock - 1, seen_version),
    )
    return cur.rowcount == 1


# Both sellers read (stock=5, version=1) before either writes.
assert sell_with_version(5, 1) is True       # first writer wins
assert sell_with_version(5, 1) is False      # second is told to retry; no update is lost
assert q("SELECT stock, version FROM items") == [(4, 2)]
```

### Isolation levels

The SQL standard defines four levels. Each stronger level prevents more anomalies and costs more in waiting or retries.

| Level | Dirty read | Non-repeatable read | Phantom |
|---|---|---|---|
| Read uncommitted | possible | possible | possible |
| Read committed | prevented | possible | possible |
| Repeatable read | prevented | prevented | possible |
| Serializable | prevented | prevented | prevented |

**Serializable** means the outcome is the same as if the transactions had run one at a time in some order. It is the only level at which you can reason about each transaction alone.

Things worth knowing about real systems:

- **Defaults are not serializable.** PostgreSQL defaults to read committed and MySQL's InnoDB to repeatable read. SQLite allows one writer at a time, so its transactions are serializable.
- **The names hide differences.** Most modern databases implement these levels with **multi-version concurrency control**: each transaction reads from a consistent snapshot, so readers and writers do not block each other. PostgreSQL's repeatable read is such a snapshot. It prevents phantoms too, but still allows write skew, which the standard's table does not mention at all.
- **Stronger levels can fail your transaction.** At serializable, the database may abort a transaction it cannot fit into a serial order. The application must be ready to retry it.
- **Keep transactions short.** A transaction that waits for a user or a network call holds locks and old row versions the whole time.

[Storage engines](./storage-engines#mvcc-and-how-isolation-levels-are-implemented) shows how MVCC, snapshot isolation and serializable snapshot isolation are implemented, with runnable write-skew code.

## Common traps

- **A condition on the right table in `WHERE`** after a `LEFT JOIN`. It removes the unmatched rows you joined to keep.
- **`NOT IN` with a subquery that can return NULL.** Use `NOT EXISTS`.
- **`= NULL`.** It is never true. Write `IS NULL`.
- **`COUNT(*)` after a `LEFT JOIN`** when you meant `COUNT(right.id)`.
- **Double counting** after joining two one-to-many tables. Aggregate first, then join.
- **Selecting columns that are neither grouped nor aggregated.**
- **Assuming an order without `ORDER BY`.** A table has no inherent order, and the order you happen to see can change with the plan.
- **`SELECT *` in application code.** It fetches columns you do not need, defeats covering indexes, and breaks when columns are added.
- **A function wrapped around an indexed column** in a condition.
- **Read, compute in application code, write back** without a lock, a version check or an atomic update.
- **Building SQL by string concatenation** with user input.

## Explain it simply

A database is a set of very large, very strict spreadsheets, and SQL is how you ask questions of them. A join looks up matching rows in another sheet, like finding each order's customer by ID. Grouping makes subtotals. A window function adds a column such as "running total" or "rank within my group" without collapsing any rows. NULL is a blank cell, and the database refuses to guess what a blank equals, so any comparison with it comes out as "I don't know". An index is the alphabetical tab down the side of a phone book: with it you flip straight to the right page, and without it you read every page. A transaction is a promise that a set of changes happens completely or not at all, the way a bank transfer must never take money out of one account without putting it in the other.

## Practice questions

1. In what logical order are the clauses of a `SELECT` evaluated, and why can `WHERE` not contain `SUM(amount) > 100`?
2. You want every customer with their number of paid orders, including customers with none. Why does `LEFT JOIN orders ... WHERE orders.status = 'paid'` give the wrong answer, and what is the fix?
3. What is the difference between `COUNT(*)`, `COUNT(city)` and `COUNT(DISTINCT city)`?
4. A query with `WHERE id NOT IN (SELECT customer_id FROM orders)` returns zero rows although some customers clearly have no orders. Why?
5. Write the pattern for "the most recent order of each customer" using a window function. Why must it use a subquery or CTE?
6. Scores are 90, 80, 80, 70. What do `ROW_NUMBER`, `RANK` and `DENSE_RANK` give for the row with 70?
7. A table has an index on `(customer_id, created_at)`. For each query, say whether the index helps: (a) `WHERE customer_id = 7 ORDER BY created_at DESC`, (b) `WHERE created_at > '2026-01-01'`, (c) `WHERE customer_id + 0 = 7`.
8. A report sums `orders.amount` after joining `customers` to both `orders` and `tickets`. The totals are too high. What happened?
9. Two requests each read a seat as free and both book it. Name the anomaly and give two ways to prevent it.
10. What does the serializable isolation level guarantee, and what must an application do when using it?

::: details Answers
1. `FROM` and joins, `WHERE`, `GROUP BY`, `HAVING`, window functions, `SELECT`, `ORDER BY`, `LIMIT`. `WHERE` runs before rows are grouped, so there is no sum yet. A condition on an aggregate goes in `HAVING`.
2. The unmatched customers have NULL in `orders.status`. `NULL = 'paid'` is unknown, so `WHERE` discards them and the left join behaves like an inner join. Move the condition into the `ON` clause and count `orders.id`.
3. `COUNT(*)` counts rows. `COUNT(city)` counts rows where `city` is not NULL. `COUNT(DISTINCT city)` counts the different non-NULL values.
4. The subquery returns at least one NULL. `id NOT IN (..., NULL)` includes the comparison `id <> NULL`, which is unknown, so the condition is never true. Use `NOT EXISTS`, or filter NULLs out of the subquery.
5. `WITH r AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY created_at DESC) AS rn FROM orders) SELECT * FROM r WHERE rn = 1`. Window functions are computed after `WHERE`, so the row number does not exist yet at the point where a plain `WHERE rn = 1` would run.
6. `ROW_NUMBER` gives 4, `RANK` gives 4 (after a gap at 3), `DENSE_RANK` gives 3.
7. (a) Yes: equality on the leading column, and the index is already sorted by the second. (b) No: the filter does not use the leading column. (c) No: the expression hides the column from the index.
8. Row multiplication. A customer with $m$ orders and $n$ tickets produces $m \times n$ joined rows, so each order amount is counted $n$ times. Aggregate orders per customer in a subquery first, then join.
9. A lost update (a read-modify-write race). Prevent it with a single atomic conditional update such as `UPDATE seats SET taken = 1 WHERE id = ? AND taken = 0` and a check of the affected row count, with `SELECT ... FOR UPDATE`, or with a version column. If bookings are inserted as new rows in a separate table instead of updating the seat, both transactions check that no booking exists and both insert: that is write skew through a phantom row, and the clean fix is a unique constraint on the seat in the bookings table, or serializable isolation.
10. The result is equivalent to running the transactions one after another in some order, so no concurrency anomaly is possible. The database may abort transactions to guarantee this, so the application must catch the failure and retry.
:::

## Further reading

- [SQLite documentation](https://www.sqlite.org/docs.html) (public domain), especially [Window Functions](https://www.sqlite.org/windowfunctions.html), [The WITH Clause](https://www.sqlite.org/lang_with.html) and [EXPLAIN QUERY PLAN](https://www.sqlite.org/eqp.html).
- [PostgreSQL documentation](https://www.postgresql.org/docs/current/) (PostgreSQL License): [the SQL tutorial](https://www.postgresql.org/docs/current/tutorial.html), [Using EXPLAIN](https://www.postgresql.org/docs/current/using-explain.html) and [Transaction Isolation](https://www.postgresql.org/docs/current/transaction-iso.html).
- [Use The Index, Luke](https://use-the-index-luke.com/) by Markus Winand. A free online book on indexing and reading plans, written for developers.
- [A Critique of ANSI SQL Isolation Levels](https://www.microsoft.com/en-us/research/publication/a-critique-of-ansi-sql-isolation-levels/) by Berenson et al. The paper that named snapshot isolation, lost updates and write skew.
- [CMU 15-445 Database Systems](https://15445.courses.cs.cmu.edu/) by Andy Pavlo. Free lectures for what happens beneath the queries.
- [Python documentation: `sqlite3`](https://docs.python.org/3/library/sqlite3.html).
