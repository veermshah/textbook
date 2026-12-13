---
title: "CS 3345 Data Structures (UT Dallas): exam review"
description: "UT Dallas CS 3345 exam review: Big-O, stacks and queues, BSTs and AVL trees, heaps, hashing, sorting, union-find and graphs, with a practice exam."
---

# CS 3345 Data Structures (UT Dallas): exam review

## Where this fits

CS 3345 is the undergraduate data structures course at UT Dallas. The current catalog title is *Data Structures and Foundations of Algorithmic Analysis* (catalogs through 2024 called it *Data Structures and Introduction to Algorithmic Analysis*). The catalog description lists algorithm analysis with Big-O notation, stacks, queues, trees including B-trees, heaps, hashing, advanced sorting, disjoint sets and graphs, all with an emphasis on design and implementation. Public syllabi use Weiss's or Goodrich and Tamassia's Java data structures books, and group the learning objectives as: analysis and recurrences; lists, stacks, queues, hashing and priority queues; binary search trees and balanced trees; graphs with depth-first search and topological order; breadth-first search and Dijkstra; Prim, Kruskal and union-find.

This page is a finals-week review. Each section gives the definitions, costs and one worked example, then links to the chapter that teaches the topic properly. It assumes CS 2336 (see the [CS 2336 review](./cs-2336-computer-science-ii)) and the proof tools of [CS 2305](./cs-2305-discrete-math-i).

| Course topic | Where it is taught in depth |
|---|---|
| Big-O, growth rates, reading cost off code | [Big-O and complexity analysis](../dsa/big-o) |
| Recurrences and the master theorem | [Discrete math and proofs](../math/discrete-math), [CS 6363](./cs-6363-algorithms) |
| Recursion | [Recursion and the call stack](../dsa/recursion) |
| Lists, stacks, queues | [Linked lists](../dsa/linked-lists), [Stacks and queues](../dsa/stacks-and-queues) |
| Trees, traversals, binary search trees | [Trees and binary search trees](../dsa/trees) |
| AVL trees, B-trees | This page; B+ trees in [CS 6360](./cs-6360-database-design) |
| Heaps and priority queues | [Heaps and top-k](../dsa/heaps) |
| Hashing | [Arrays, strings and hashing](../dsa/arrays-and-hashing); open addressing on this page |
| Sorting | [Sorting](../dsa/sorting) |
| Disjoint sets, Kruskal, Prim, Dijkstra, topological sort | [Graphs: shortest paths, ordering and connectivity](../dsa/graph-algorithms) |
| Graph representations, BFS, DFS | [Graphs: BFS, DFS and grids](../dsa/graph-traversal) |

## Algorithm analysis

The three bounds, stated as the course states them. For positive functions $T$ and $f$:

- $T(n) = O(f(n))$ if there are constants $c > 0$ and $n_0$ with $T(n) \le c f(n)$ for all $n \ge n_0$ (upper bound).
- $T(n) = \Omega(f(n))$ if $T(n) \ge c f(n)$ for all $n \ge n_0$ (lower bound).
- $T(n) = \Theta(f(n))$ if both hold (tight bound).

To prove $3n^2 + 10n = O(n^2)$, pick $c = 13$ and $n_0 = 1$: for $n \ge 1$, $10n \le 10n^2$, so $3n^2 + 10n \le 13n^2$. Exams ask for exactly this: name $c$ and $n_0$ and show the inequality.

**Reading cost off code.** Count how many times the innermost statement runs. Sequential blocks add; nested loops multiply only when the inner bound does not depend on the outer variable. A loop that doubles or halves its variable runs $\log n$ times.

The recurrences worth knowing on sight:

| Recurrence | Solution | Example |
|---|---|---|
| $T(n) = T(n/2) + O(1)$ | $O(\log n)$ | binary search |
| $T(n) = T(n-1) + O(1)$ | $O(n)$ | recursive list length |
| $T(n) = 2T(n/2) + O(n)$ | $O(n \log n)$ | mergesort |
| $T(n) = T(n-1) + O(n)$ | $O(n^2)$ | quicksort, worst case |
| $T(n) = 2T(n/2) + O(1)$ | $O(n)$ | tree traversal |
| $T(n) = 2T(n-1) + O(1)$ | $O(2^n)$ | naive Fibonacci (roughly) |

For $T(n) = aT(n/b) + \Theta(n^d)$ the master theorem compares $d$ with $\log_b a$: if $d$ is larger the answer is $\Theta(n^d)$, if equal $\Theta(n^d \log n)$, if smaller $\Theta(n^{\log_b a})$. The [CS 6363 page](./cs-6363-algorithms) proves it.

## Lists, stacks and queues

| Operation | Array list | Singly linked (head and tail) | Doubly linked |
|---|---|---|---|
| get or set by index | $O(1)$ | $O(n)$ | $O(n)$ |
| add or remove at front | $O(n)$ | $O(1)$ | $O(1)$ |
| add at end | $O(1)$ amortized | $O(1)$ | $O(1)$ |
| remove at end | $O(1)$ | $O(n)$ | $O(1)$ |

A **stack** (push, pop, top: all $O(1)$) is last in, first out. A **queue** (enqueue, dequeue: $O(1)$) is first in, first out. An array queue is made **circular** by advancing `front` and `back` with `(i + 1) % capacity`, so dequeuing never shifts elements.

Two stack algorithms appear on almost every exam:

- **Evaluating postfix.** Scan left to right. Push operands. On an operator, pop the right operand, then the left, apply, push the result. `5 1 2 + 4 * + 3 -` gives $5 + (1 + 2) \cdot 4 - 3 = 14$.
- **Infix to postfix.** Output operands immediately. On an operator, pop to the output every stacked operator of higher or equal precedence (for left-associative operators), then push it. Push `(`; on `)` pop until `(`. At the end pop everything. `a * (b + c) - d` becomes `a b c + * d -`.

## Trees and binary search trees

A tree with $n$ nodes has $n - 1$ edges. **Depth** counts edges from the root down to a node; **height** counts edges on the longest path from a node down to a leaf. A binary tree of height $h$ has at most $2^{h+1} - 1$ nodes, so $n$ nodes need height at least $\lfloor \log_2 n \rfloor$.

Traversals: **preorder** (node, left, right), **inorder** (left, node, right), **postorder** (left, right, node), **level order** (breadth-first with a queue). Inorder on a BST visits keys in sorted order.

In a **binary search tree** every key in a node's left subtree is smaller and every key in its right subtree is larger. Search, insert and delete cost $O(h)$, which is $O(\log n)$ only if the tree stays balanced; inserting sorted keys builds a path of height $n - 1$.

**Deletion has three cases.** A leaf is removed. A node with one child is replaced by that child. A node with two children takes the key of its **inorder successor** (smallest key in the right subtree), and the successor, which has no left child, is deleted from the right subtree instead.

## Balanced trees

### AVL trees

An **AVL tree** is a BST in which, at every node, the heights of the two subtrees differ by at most 1 (an empty subtree has height $-1$). That guarantees height at most about $1.44 \log_2 n$, so every operation is $O(\log n)$.

The minimum number of nodes in an AVL tree of height $h$ obeys $N(h) = N(h-1) + N(h-2) + 1$ with $N(0) = 1$ and $N(1) = 2$: the sparsest tree of height $h$ has one subtree of height $h - 1$ and one of height $h - 2$. This grows like the Fibonacci numbers, which is where the logarithmic height comes from.

After an insertion, walk back up toward the root. The first node whose balance is broken is fixed by a rotation, chosen by where the new key went relative to that node:

- **Left-left** or **right-right** (the new key is in the outer grandchild subtree): one **single rotation**.
- **Left-right** or **right-left** (inner grandchild subtree): a **double rotation**, which is two single rotations, first at the child, then at the node.

<figure>
<svg viewBox="0 0 360 170" width="360" role="img" aria-label="Single right rotation. On the left, node k2 has left child k1, and k1 has left subtree X and right subtree Y, while k2 has right subtree Z. On the right, k1 is the root with left subtree X and right child k2, and k2 has subtrees Y and Z.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <circle cx="100" cy="30" r="15"/><circle cx="60" cy="80" r="15"/>
    <path d="M90 42 L70 68 M110 42 L135 110 M50 92 L30 110 M70 92 L85 110"/>
    <path d="M18 110 L42 110 L30 145 Z M73 110 L97 110 L85 138 Z M123 110 L147 110 L135 138 Z"/>
    <circle cx="260" cy="30" r="15"/><circle cx="300" cy="80" r="15"/>
    <path d="M250 42 L225 110 M270 42 L290 68 M290 92 L275 110 M310 92 L330 110"/>
    <path d="M213 110 L237 110 L225 145 Z M263 110 L287 110 L275 138 Z M318 110 L342 110 L330 138 Z"/>
    <path d="M160 70 L200 70 M192 64 L200 70 L192 76"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="100" y="35">k2</text><text x="60" y="85">k1</text>
    <text x="30" y="162">X</text><text x="85" y="155">Y</text><text x="135" y="155">Z</text>
    <text x="260" y="35">k1</text><text x="300" y="85">k2</text>
    <text x="225" y="162">X</text><text x="275" y="155">Y</text><text x="330" y="155">Z</text>
  </g>
</svg>
<figcaption>A single rotation fixes a left-left imbalance at k2. The tall subtree X moves up one level, Z moves down one, and Y changes parent. The inorder order X, k1, Y, k2, Z is unchanged, so the result is still a BST.</figcaption>
</figure>

**Worked example.** Insert 1 through 7 in order. After 3, node 1 is right-right heavy: rotate, root 2. After 5, node 3 is right-right heavy: rotate, giving 2 with children 1 and 4. After 6, the root 2 is right-right heavy: rotate, root 4 with children 2 and 5. After 7, node 5 is right-right heavy: rotate. The final tree is perfect: root 4, children 2 and 6, leaves 1, 3, 5, 7. Sorted input, which ruins a plain BST, ends up perfectly balanced.

Weiss also covers **splay trees**: no balance condition, but every access rotates the accessed node to the root, giving $O(\log n)$ amortized cost per operation.

### B-trees

A **B-tree of order $M$** keeps all data at the same depth and lets each internal node hold up to $M - 1$ keys and $M$ children (at least $\lceil M/2 \rceil$ children, except the root). Nodes are sized to a disk block, so the height, about $\log_{M/2} n$, counts disk reads. Insertion goes into a leaf; a full leaf **splits** into two halves and pushes its middle key up to the parent, which may split in turn. The tree grows only at the root. The [CS 6360 page](./cs-6360-database-design) covers the B+ tree variant used by databases.

## Priority queues: binary heaps

A **binary heap** is a complete binary tree stored in an array, with the **heap order** property: every parent is at most its children (min-heap). With the root at index 1 (Weiss's convention), node $i$ has children $2i$ and $2i + 1$ and parent $\lfloor i/2 \rfloor$. With the root at index 0, children are $2i + 1$ and $2i + 2$ and the parent is $\lfloor (i-1)/2 \rfloor$.

| Operation | How | Cost |
|---|---|---|
| insert | add at the end, **percolate up** while smaller than parent | $O(\log n)$ |
| findMin | read the root | $O(1)$ |
| deleteMin | move the last element to the root, **percolate down** swapping with the smaller child | $O(\log n)$ |
| buildHeap | percolate down every non-leaf, last to first | $O(n)$ |

buildHeap is linear because most nodes are near the bottom and move only a short distance: the sum of all node heights in a complete tree is $O(n)$. Inserting $n$ items one at a time costs $O(n \log n)$ in the worst case. **Heapsort** is buildHeap followed by $n$ deleteMins: $O(n \log n)$ time, $O(1)$ extra space, not stable. The [Heaps](../dsa/heaps) chapter has the top-k and merge patterns.

## Hashing

A hash table maps a key to a slot with a hash function, here $h(x) = x \bmod m$ for table size $m$. The **load factor** is $\lambda = n/m$.

- **Separate chaining**: each slot holds a list. An unsuccessful search examines about $\lambda$ entries, a successful one about $1 + \lambda/2$. Keep $\lambda \le 1$.
- **Open addressing**: every key lives in the table itself. Probe slots $h(x) + f(i) \bmod m$ for $i = 0, 1, 2, \dots$ until an empty one is found.
  - **Linear probing**, $f(i) = i$. Simple, but causes **primary clustering**: runs of full slots grow and slow every key that lands in them.
  - **Quadratic probing**, $f(i) = i^2$. Avoids primary clustering but has **secondary clustering** (keys with the same hash follow the same sequence). If $m$ is prime and $\lambda \le 1/2$, an empty slot is always found.
  - **Double hashing**, $f(i) = i \cdot h_2(x)$ with, for example, $h_2(x) = R - (x \bmod R)$ for a prime $R < m$. $h_2$ must never be 0.
- **Deletion** in open addressing must be **lazy** (mark the slot deleted), or later searches stop early at the hole.
- **Rehashing**: when $\lambda$ passes the threshold (often 0.5 for probing), allocate a table about twice as large (next prime) and reinsert every key. $O(n)$ for that insert, $O(1)$ amortized.

<figure>
<svg viewBox="0 0 360 80" width="360" role="img" aria-label="A hash table with 10 slots numbered 0 to 9. Slot 3 holds 23, slot 4 holds 43, slot 5 holds 13, slot 7 holds 27, slot 8 holds 37. The rest are empty.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="20" width="340" height="34"/>
    <path d="M44 20 L44 54 M78 20 L78 54 M112 20 L112 54 M146 20 L146 54 M180 20 L180 54 M214 20 L214 54 M248 20 L248 54 M282 20 L282 54 M316 20 L316 54"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="27" y="14">0</text><text x="61" y="14">1</text><text x="95" y="14">2</text><text x="129" y="14">3</text><text x="163" y="14">4</text>
    <text x="197" y="14">5</text><text x="231" y="14">6</text><text x="265" y="14">7</text><text x="299" y="14">8</text><text x="333" y="14">9</text>
    <text x="129" y="42">23</text><text x="163" y="42">43</text><text x="197" y="42">13</text><text x="265" y="42">27</text><text x="299" y="42">37</text>
    <text x="180" y="74">h(x) = x mod 10, linear probing</text>
  </g>
</svg>
<figcaption>Insert 23, 43, 13, 27, 37. 23 lands in slot 3. 43 also hashes to 3 and moves to 4; 13 hashes to 3 and walks to 5. 27 takes 7 and 37 walks to 8. The cluster at 3 to 5 is primary clustering in miniature.</figcaption>
</figure>

```python
from collections import deque
import heapq


def probe_insert(keys, m, mode="linear"):
    """Open addressing with h(x) = x mod m. Returns the table as a list (None = empty)."""
    table = [None] * m
    for x in keys:
        for i in range(m):
            step = i if mode == "linear" else i * i
            slot = (x % m + step) % m
            if table[slot] is None:
                table[slot] = x
                break
        else:
            raise RuntimeError(f"no empty slot for {x}")
    return table


assert probe_insert([23, 43, 13, 27, 37], 10) == [None, None, None, 23, 43, 13, None, 27, 37, None]
```

## Sorting

| Algorithm | Worst | Average | Extra space | Stable |
|---|---|---|---|---|
| Insertion sort | $O(n^2)$ | $O(n^2)$, best $O(n)$ | $O(1)$ | yes |
| Shellsort | depends on gaps; $O(n^{3/2})$ with Hibbard's | subquadratic | $O(1)$ | no |
| Heapsort | $O(n \log n)$ | $O(n \log n)$ | $O(1)$ | no |
| Mergesort | $O(n \log n)$ | $O(n \log n)$ | $O(n)$ | yes |
| Quicksort | $O(n^2)$ | $O(n \log n)$ | $O(\log n)$ stack | no |
| Radix sort ($d$ digits, base $k$) | $O(d(n + k))$ | same | $O(n + k)$ | yes, and it must be |

Facts that get examined:

- Insertion sort does exactly one swap per **inversion** (a pair out of order), so it runs in $O(n + I)$ for $I$ inversions. A random array has $n(n-1)/4$ inversions on average, so any algorithm that only swaps adjacent elements is $\Omega(n^2)$ on average.
- Quicksort's worst case comes from pivots that split badly, for example the first element of sorted input. **Median-of-three** (median of first, middle, last) avoids that common case. Small subarrays (about 10 elements) are finished with insertion sort.
- Any comparison sort needs $\Omega(n \log n)$ comparisons in the worst case: a decision tree must have at least $n!$ leaves, so its height is at least $\log_2 n! = \Theta(n \log n)$.
- Radix sort beats that bound because it never compares keys; it needs bounded-size keys and a stable sort per digit.

The [Sorting](../dsa/sorting) chapter derives each of these.

## Disjoint sets (union-find)

Maintain a partition of $\{0, \dots, n-1\}$ under **union** (merge two sets) and **find** (name the set holding $x$). Store a forest as one array: `s[x]` is the parent of `x`, and a root stores a negative number. Weiss uses the root's entry to hold minus the tree size (or minus the height for union by rank).

- **Union by size**: hang the smaller tree under the root of the larger. Depth stays $O(\log n)$.
- **Path compression**: during find, point every node on the path directly at the root.
- With both, any sequence of $m$ operations costs $O(m \, \alpha(n))$, where the inverse Ackermann function $\alpha$ is at most 4 for any practical $n$.

```python
def uf_make(n):
    return [-1] * n                      # every element is a root of size 1


def uf_find(s, x):
    if s[x] < 0:
        return x
    s[x] = uf_find(s, s[x])              # path compression
    return s[x]


def uf_union(s, a, b):
    """Union by size. On a tie, the second root goes under the first."""
    ra, rb = uf_find(s, a), uf_find(s, b)
    if ra == rb:
        return
    if s[rb] < s[ra]:                    # rb's tree is larger (more negative)
        ra, rb = rb, ra
    s[ra] += s[rb]
    s[rb] = ra
```

## Graphs

A graph $G = (V, E)$ is stored as an **adjacency matrix** ($O(V^2)$ space, $O(1)$ edge test, good for dense graphs) or **adjacency lists** ($O(V + E)$ space, the default). The table gives the course's graph algorithms with adjacency lists.

| Problem | Algorithm | Cost |
|---|---|---|
| Order a DAG by dependencies | Topological sort (repeatedly remove an indegree-0 vertex) | $O(V + E)$ |
| Shortest paths, unweighted | Breadth-first search | $O(V + E)$ |
| Shortest paths, weights at least 0 | Dijkstra with a binary heap | $O(E \log V)$ |
| Minimum spanning tree | Prim (grow one tree with a heap) | $O(E \log V)$ |
| Minimum spanning tree | Kruskal (sort edges, skip those joining one set) | $O(E \log E)$ |
| Reachability, cycles, components | Depth-first search | $O(V + E)$ |

Dijkstra finalizes vertices in order of distance; that greedy step is only safe when no edge is negative. A directed graph has a cycle exactly when DFS finds a **back edge** (an edge to a vertex still on the recursion stack), and a topological sort exists exactly when there is no cycle.

<figure>
<svg viewBox="0 0 360 170" width="360" role="img" aria-label="Weighted undirected graph. A connects to B with weight 4 and to C with weight 1. C connects to B with weight 2, to D with weight 8 and to E with weight 10. B connects to D with weight 5. D connects to E with weight 2.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M57.6 76.9 L117.4 38.1 M57.6 93.1 L117.4 131.9 M130.0 125.0 L130.0 45.0 M145.0 30.0 L235.0 30.0 M141.1 129.9 L238.9 40.1 M145.0 140.0 L305.0 140.0 M258.1 42.7 L311.9 127.3"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <circle cx="45" cy="85" r="15"/><circle cx="130" cy="30" r="15"/><circle cx="130" cy="140" r="15"/><circle cx="250" cy="30" r="15"/><circle cx="320" cy="140" r="15"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="78" y="50">4</text><text x="78" y="128">1</text><text x="120" y="90">2</text><text x="190" y="22">5</text>
    <text x="205" y="102">8</text><text x="225" y="157">10</text><text x="296" y="82">2</text>
    <text x="45" y="90">A</text><text x="130" y="35">B</text><text x="130" y="145">C</text><text x="250" y="35">D</text><text x="320" y="145">E</text>
  </g>
</svg>
<figcaption>The graph used in the practice exam. Dijkstra from A finalizes A (0), C (1), B (3, through C), D (8) and E (10, through D). Its minimum spanning tree uses A-C, B-C, D-E and B-D, total weight 10.</figcaption>
</figure>

```python
GRAPH_3345 = {
    "A": {"B": 4, "C": 1},
    "B": {"A": 4, "C": 2, "D": 5},
    "C": {"A": 1, "B": 2, "D": 8, "E": 10},
    "D": {"B": 5, "C": 8, "E": 2},
    "E": {"C": 10, "D": 2},
}


def dijkstra_3345(graph, src):
    """Returns (distances, order in which vertices were finalized). O(E log V)."""
    dist, order, heap = {src: 0}, [], [(0, src)]
    while heap:
        d, u = heapq.heappop(heap)
        if u in order:
            continue                                   # stale heap entry
        order.append(u)
        for v, w in graph[u].items():
            if d + w < dist.get(v, float("inf")):
                dist[v] = d + w
                heapq.heappush(heap, (d + w, v))
    return dist, order


def kruskal_3345(graph):
    names = sorted(graph)
    idx = {v: i for i, v in enumerate(names)}
    edges = sorted({(w, min(u, v), max(u, v)) for u in graph for v, w in graph[u].items()})
    s, tree = uf_make(len(names)), []
    for w, u, v in edges:
        if uf_find(s, idx[u]) != uf_find(s, idx[v]):
            uf_union(s, idx[u], idx[v])
            tree.append((u, v, w))
    return tree


def topo_sort_smallest_first(n, edges):
    """Kahn's algorithm, always removing the smallest-numbered indegree-0 vertex."""
    out, indeg = {v: [] for v in range(1, n + 1)}, {v: 0 for v in range(1, n + 1)}
    for a, b in edges:
        out[a].append(b)
        indeg[b] += 1
    ready = [v for v in indeg if indeg[v] == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        u = heapq.heappop(ready)
        order.append(u)
        for v in out[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(ready, v)
    return order


dist, order = dijkstra_3345(GRAPH_3345, "A")
assert dist == {"A": 0, "C": 1, "B": 3, "D": 8, "E": 10} and order == ["A", "C", "B", "D", "E"]
assert sum(w for _, _, w in kruskal_3345(GRAPH_3345)) == 10
```

## Common exam mistakes

- **Mixing up height and depth**, or counting nodes instead of edges. State your convention; Weiss counts edges, and an empty tree has height $-1$.
- **Rotating at the wrong node in an AVL tree.** Fix the *deepest* unbalanced node on the path from the new leaf, not the root.
- **Using a single rotation for a zig-zag case.** Left-right and right-left need a double rotation; a single rotation leaves the tree unbalanced the other way.
- **Using the wrong heap index formulas** for the array convention in the question (root at 0 versus root at 1).
- **Saying buildHeap is $O(n \log n)$.** It is $O(n)$; inserting one at a time is $O(n \log n)$.
- **Deleting from an open-addressing table by emptying the slot.** Searches stop at the first empty slot, so keys past it become unreachable.
- **Forgetting the wraparound** (`mod m`) when probing past the last slot.
- **Calling quicksort $O(n \log n)$ without qualification.** That is the average; the worst case is $O(n^2)$.
- **Running Dijkstra with a negative edge**, or calling BFS a shortest-path algorithm on a weighted graph.
- **Forgetting that union operates on roots.** Always find both roots first; linking non-root nodes corrupts the forest.

## Explain it simply

Data structures are ways of arranging things so the question you ask most often is cheap to answer. A stack is a pile of plates: you only touch the top. A queue is a line at a counter. A binary search tree is a guessing game where every answer halves the possibilities, as long as the tree stays bushy; AVL trees rotate branches to keep it bushy. A heap is a tournament bracket that always knows its current winner. A hash table is a coat check: the ticket number tells you exactly which hook to look at. Union-find is a club-merging registry that can tell you instantly whether two people are in the same club. Graph algorithms are about maps: Dijkstra explores outward from home in order of distance, and a spanning tree connects every town with the least total road.

## Practice questions

A practice exam in the style of a CS 3345 final. Work each one on paper before opening the answers.

1. Give a tight Big-O bound for `for (i = 1; i < n; i *= 2) for (j = 0; j < i; j++) count++;` and explain.
2. Solve $T(n) = 2T(n/2) + n$, $T(n) = T(n/2) + 1$ and $T(n) = T(n-1) + n$.
3. Evaluate the postfix expression `6 2 3 + * 4 -`.
4. Convert the infix expression `a + b * c - d` to postfix.
5. Insert 50, 30, 70, 20, 40, 60, 80 into an empty BST, then delete 50 using the inorder successor. Give the preorder traversal of the result.
6. Insert 1, 2, 3, 4, 5, 6, 7 in that order into an empty AVL tree. Give the final tree's preorder traversal.
7. Insert 10, 20, 15 into an empty AVL tree. Which kind of rotation is needed, and what is the root afterward?
8. What is the minimum number of nodes in an AVL tree of height 4?
9. Insert 5, 3, 8, 1, 9, 2 one at a time into an empty min-heap. Give the array (level order) after all inserts, then after one deleteMin.
10. Run the linear-time buildHeap on the array `[9, 7, 5, 3, 1, 8, 6, 4, 2]` (min-heap, root at index 0). Give the resulting array.
11. A table of size 11 uses $h(x) = x \bmod 11$. Insert 22, 33, 44, 15, 26 with linear probing, then (in a fresh table) with quadratic probing. Give the slot of each key in both cases.
12. Why does quadratic probing need a prime table size and a load factor of at most 1/2?
13. How many swaps does insertion sort perform on `[5, 2, 4, 6, 1, 3]`? Why is that number predictable without running it?
14. Show the array after each level of merges when bottom-up mergesort runs on `[38, 27, 43, 3, 9, 82, 10, 1]`.
15. Which of insertion sort, mergesort, quicksort and heapsort are stable? Which input makes first-element-pivot quicksort take $O(n^2)$ time?
16. On elements 0 to 7, run union(0,1), union(2,3), union(0,2), union(4,5), union(4,6), union(0,4) with union by size (ties: the second root goes under the first), then find(3) with path compression. Give the array `s` before and after the find, with roots storing minus their size.
17. A DAG on vertices 1 to 6 has edges 1→2, 1→3, 2→4, 3→4, 4→5, 6→5. Give the topological order produced by Kahn's algorithm when it always removes the smallest-numbered available vertex.
18. Run Dijkstra from A on the graph in the figure above. Give the final distances and the order in which vertices are finalized.
19. Run Kruskal's algorithm on the same graph. List the edges accepted, in order, and the total weight.
20. Explain why every comparison-based sort needs $\Omega(n \log n)$ comparisons in the worst case.

::: details Answers
1. $O(n)$. The inner loop runs $i$ times for $i = 1, 2, 4, \dots$ up to below $n$, so the total is $1 + 2 + 4 + \cdots + 2^k$ with $2^k < n$, which is less than $2^{k+1} < 2n$. Multiplying the loop counts ($\log n$ times $n$) overestimates because the inner bound depends on $i$.
2. $\Theta(n \log n)$ ($\log_2 2 = 1 = d$, the equal case); $\Theta(\log n)$ ($\log_2 1 = 0 = d$, equal case with $d = 0$); $\Theta(n^2)$ (unroll: $n + (n-1) + \cdots + 1 = n(n+1)/2$).
3. Push 6, 2, 3. `+` pops 3 and 2 and pushes 5. `*` pops 5 and 6 and pushes 30. Push 4. `-` pops 4 and 30 and pushes $30 - 4 = 26$. The answer is 26.
4. `a b c * + d -`. When `-` arrives, the stack holds `+` and `*`, both of precedence at least that of `-`, so both are popped to the output first.
5. The tree before deletion has root 50, children 30 and 70, leaves 20, 40, 60, 80. The successor of 50 is 60 (leftmost in the right subtree); copy 60 into the root and delete the leaf 60. Preorder: 60 30 20 40 70 80.
6. 4 2 1 3 6 5 7. Four single left rotations happen (after inserting 3, 5, 6 and 7), and the final tree is perfect with root 4.
7. 15 goes left of 20, which is right of 10: a right-left case at 10. A double rotation (rotate right at 20, then left at 10) makes 15 the root with children 10 and 20.
8. $N(0) = 1$, $N(1) = 2$, $N(2) = 4$, $N(3) = 7$, $N(4) = N(3) + N(2) + 1 = 12$.
9. After inserts: `[1, 3, 2, 5, 9, 8]` (1 percolates up past 5 and 3; 2 percolates up past 8). After deleteMin: 8 moves to the root and percolates down past 2, giving `[2, 3, 8, 5, 9]`.
10. `[1, 2, 5, 3, 7, 8, 6, 4, 9]`. Percolate down indices 3, 2, 1, 0 in that order: 3 swaps with 2; 5 stays; 7 swaps with 1; 9 swaps with 1, then with 2, then with 3.
11. Linear: 22→0, 33→1, 44→2, 15→4, 26→5. Quadratic: 22→0, 33→1 (0 + 1), 44→4 (0, 1 are full, 0 + 4), 15→5 (4 is full, 4 + 1), 26→8 (4 and 5 are full, 4 + 4).
12. With a prime size $m$, the first $\lceil m/2 \rceil$ probes $h, h + 1, h + 4, \dots$ land in distinct slots (if two coincided, $m$ would divide $(i - j)(i + j)$, impossible for small distinct $i, j$). If at most half the table is full, one of those distinct slots must be empty, so the insertion succeeds. With a composite size or a fuller table, the probe sequence can cycle through only full slots.
13. 9 swaps, one per inversion: (5,2), (5,4), (5,1), (5,3), (2,1), (4,1), (4,3), (6,1), (6,3). Each adjacent swap in insertion sort removes exactly one inversion, and the sorted array has none.
14. `[27, 38, 3, 43, 9, 82, 1, 10]`, then `[3, 27, 38, 43, 1, 9, 10, 82]`, then `[1, 3, 9, 10, 27, 38, 43, 82]`.
15. Insertion sort and mergesort are stable; quicksort and heapsort are not (in their usual array versions). Already sorted or reverse-sorted input makes the first element the minimum or maximum every time, so each partition peels off one element and the total work is $n + (n-1) + \cdots = O(n^2)$.
16. Before find: `[-7, 0, 0, 2, 0, 4, 4, -1]`. Union(0,2) put root 2 under 0; union(0,4) put root 4 (size 3) under root 0 (size 4). Find(3) follows 3→2→0 and compresses, so after: `[-7, 0, 0, 0, 0, 4, 4, -1]`.
17. 1, 2, 3, 4, 6, 5. Initially 1 and 6 have indegree 0; 1 goes first, freeing 2 and 3; then 2, then 3 (freeing 4); 4 is smaller than 6; then 6 frees 5.
18. A = 0, C = 1, B = 3 (A to C to B beats the direct 4), D = 8 (through B), E = 10 (through D, beating 11 through C). Finalized in the order A, C, B, D, E.
19. A-C (1), B-C (2), D-E (2), then A-B (4) is rejected because A and B are already connected, then B-D (5). Total weight $1 + 2 + 2 + 5 = 10$. The tie between B-C and D-E can be broken either way.
20. Model the algorithm as a binary decision tree whose internal nodes are comparisons and whose leaves are output orders. It must be able to produce all $n!$ orderings, so it has at least $n!$ leaves and height at least $\log_2 n!$. Since $n! \ge (n/2)^{n/2}$, $\log_2 n! \ge (n/2)\log_2(n/2) = \Omega(n \log n)$.
:::

```python
class AVLNode3345:
    def __init__(self, key):
        self.key, self.left, self.right, self.height = key, None, None, 0


def _h(node):
    return node.height if node else -1


def _fix(node):
    node.height = 1 + max(_h(node.left), _h(node.right))
    return node


def _rot_right(k2):
    k1 = k2.left
    k2.left, k1.right = k1.right, k2
    _fix(k2)
    return _fix(k1)


def _rot_left(k1):
    k2 = k1.right
    k1.right, k2.left = k2.left, k1
    _fix(k1)
    return _fix(k2)


def avl_insert(node, key):
    if node is None:
        return AVLNode3345(key)
    if key < node.key:
        node.left = avl_insert(node.left, key)
    else:
        node.right = avl_insert(node.right, key)
    _fix(node)
    if _h(node.left) - _h(node.right) == 2:
        if key > node.left.key:                      # left-right: double rotation
            node.left = _rot_left(node.left)
        return _rot_right(node)
    if _h(node.right) - _h(node.left) == 2:
        if key < node.right.key:                     # right-left: double rotation
            node.right = _rot_right(node.right)
        return _rot_left(node)
    return node


def preorder_3345(node):
    return [] if node is None else [node.key] + preorder_3345(node.left) + preorder_3345(node.right)


def heap_insert(a, x):
    a.append(x)
    i = len(a) - 1
    while i > 0 and a[(i - 1) // 2] > a[i]:          # percolate up
        a[(i - 1) // 2], a[i] = a[i], a[(i - 1) // 2]
        i = (i - 1) // 2


def heap_percolate_down(a, i):
    n = len(a)
    while 2 * i + 1 < n:
        c = 2 * i + 1
        if c + 1 < n and a[c + 1] < a[c]:
            c += 1
        if a[c] >= a[i]:
            break
        a[c], a[i] = a[i], a[c]
        i = c


def heap_delete_min(a):
    top, last = a[0], a.pop()
    if a:
        a[0] = last
        heap_percolate_down(a, 0)
    return top


def build_heap(a):
    for i in range(len(a) // 2 - 1, -1, -1):
        heap_percolate_down(a, i)
    return a


def test_practice_answers_3345():
    root = None
    for k in range(1, 8):
        root = avl_insert(root, k)
    assert preorder_3345(root) == [4, 2, 1, 3, 6, 5, 7]
    root = None
    for k in (10, 20, 15):
        root = avl_insert(root, k)
    assert root.key == 15
    n_min = [1, 2]
    for h in range(2, 5):
        n_min.append(n_min[-1] + n_min[-2] + 1)
    assert n_min[4] == 12
    heap = []
    for x in (5, 3, 8, 1, 9, 2):
        heap_insert(heap, x)
    assert heap == [1, 3, 2, 5, 9, 8]
    assert heap_delete_min(heap) == 1 and heap == [2, 3, 8, 5, 9]
    assert build_heap([9, 7, 5, 3, 1, 8, 6, 4, 2]) == [1, 2, 5, 3, 7, 8, 6, 4, 9]
    lin = probe_insert([22, 33, 44, 15, 26], 11)
    quad = probe_insert([22, 33, 44, 15, 26], 11, mode="quadratic")
    assert [lin.index(k) for k in (22, 33, 44, 15, 26)] == [0, 1, 2, 4, 5]
    assert [quad.index(k) for k in (22, 33, 44, 15, 26)] == [0, 1, 4, 5, 8]
    a = [5, 2, 4, 6, 1, 3]
    assert sum(a[i] > a[j] for i in range(6) for j in range(i + 1, 6)) == 9
    s = uf_make(8)
    for x, y in [(0, 1), (2, 3), (0, 2), (4, 5), (4, 6), (0, 4)]:
        uf_union(s, x, y)
    assert s == [-7, 0, 0, 2, 0, 4, 4, -1]
    uf_find(s, 3)
    assert s == [-7, 0, 0, 0, 0, 4, 4, -1]
    assert topo_sort_smallest_first(6, [(1, 2), (1, 3), (2, 4), (3, 4), (4, 5), (6, 5)]) == [1, 2, 3, 4, 6, 5]
    count, i = 0, 1
    while i < 1000:
        count += i
        i *= 2
    assert count < 2 * 1000
```

## Further reading

- [Open Data Structures](https://opendatastructures.org/) by Pat Morin (Creative Commons). A free textbook with Java and C++ editions covering every structure in the course, including hashing analysis and B-trees.
- [Algorithms, 4th edition booksite](https://algs4.cs.princeton.edu/home/) by Robert Sedgewick and Kevin Wayne. Free Java code and lecture notes on sorting, priority queues, symbol tables, union-find and graphs.
- [VisuAlgo](https://visualgo.net/) by Steven Halim and team. Free step-by-step animations of AVL rotations, heaps, hash table probing and graph algorithms; useful for checking hand traces.
- [MIT OpenCourseWare 6.006 Introduction to Algorithms](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/) (CC BY-NC-SA). Free lectures and problem sets on the same material.
- [Data Structures and Algorithm Analysis](https://people.cs.vt.edu/shaffer/Book/) by Clifford Shaffer. A free textbook (Java and C++ versions) with chapters on B-trees and disjoint sets.
- [UT Dallas undergraduate catalog: CS 3345](https://catalog.utdallas.edu/2025/undergraduate/courses/cs3345). The official course description.
