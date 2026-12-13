---
title: "Graphs: shortest paths, ordering and connectivity"
description: "Dijkstra, topological sort, union-find and minimum spanning trees, each with the invariant or proof that explains why it works."
---

# Graphs: shortest paths, ordering and connectivity

Beyond traversal, four classic graph algorithms come up constantly: **Dijkstra's algorithm** for shortest paths with nonnegative weights, **topological sort** for ordering tasks with dependencies, **union-find** for tracking connected components, and **minimum spanning trees** for connecting all nodes at least cost.

## Where this fits

[Graphs: BFS, DFS and grids](./graph-traversal) answered "what can I reach?" and "how many edges away is it?". Real graphs carry more structure, and four classic algorithms handle it:

- Edges have **costs**: Dijkstra's algorithm finds cheapest paths.
- Edges mean **"must come before"**: topological sort finds a valid order.
- Edges **arrive over time** and you keep asking "are these two connected yet?": union-find.
- You want the **cheapest set of edges that connects everything**: minimum spanning trees.

Each one reuses something from earlier chapters. Dijkstra is BFS with a [heap](./heaps) instead of a queue. Topological sort is BFS or DFS with bookkeeping. Kruskal's spanning tree algorithm is [sorting](./sorting) plus union-find, and it is one of the cleanest examples of a [greedy algorithm](./greedy-and-intervals) with a proof. Topological order is also the order in which a [dynamic programming](./dynamic-programming) table has to be filled.

## Dijkstra's algorithm: shortest paths with weights

BFS finds shortest paths when every edge counts as 1. With weights, the path with the fewest edges may not be the cheapest.

<!--FIG:dijkstra-example-->
<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 310 160" width="310" role="img" aria-label="A weighted directed graph where the cheapest path from A to D goes through B and C">
<defs><marker id="arrdij1" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
<g fill="none" stroke="currentColor" stroke-width="1.5">
<path d="M54.6 73.4 L133.6 37.4" marker-end="url(#arrdij1)" stroke-width="3"/>
<path d="M54.6 86.6 L133.6 122.6" marker-end="url(#arrdij1)"/>
<path d="M150.0 46.0 L150.0 112.0" marker-end="url(#arrdij1)" stroke-width="3"/>
<path d="M164.8 36.2 L253.4 73.1" marker-end="url(#arrdij1)"/>
<path d="M164.8 123.8 L253.4 86.9" marker-end="url(#arrdij1)" stroke-width="3"/>
<circle cx="40" cy="80" r="16"/>
<circle cx="150" cy="30" r="16"/>
<circle cx="150" cy="130" r="16"/>
<circle cx="270" cy="80" r="16"/>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle">
<text x="40" y="84.5">A</text>
<text x="150" y="34.5">B</text>
<text x="150" y="134.6">C</text>
<text x="270" y="84.5">D</text>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" opacity="0.85">
<text x="99.6" y="69.0">1</text>
<text x="90.4" y="119.0">5</text>
<text x="139.0" y="84.0">2</text>
<text x="205.8" y="69.2">6</text>
<text x="214.2" y="119.2">2</text>
</g>

</svg>
</div>
<figcaption>Edge weights are costs. The bold edges form the cheapest routes from A: B costs 1, C costs 3, D costs 5.</figcaption>
</figure>
<!--/FIG-->

In the figure the direct edge from A to C costs 5, but the route through B costs 1 + 2 = 3.

**The idea.** Keep a set of vertices whose shortest distance is **final**. Repeatedly pick the non-final vertex with the smallest tentative distance, declare it final, and use its outgoing edges to improve its neighbors' tentative distances (this improvement step is called **relaxing** an edge). A min-heap supplies "the smallest tentative distance" quickly.

```python
import heapq


def dijkstra(graph, source):
    """graph: {u: [(v, weight), ...]} with non-negative weights.
    Returns the cheapest distance from source to every reachable vertex."""
    dist = {source: 0}
    heap = [(0, source)]
    done = set()
    while heap:
        d, u = heapq.heappop(heap)
        if u in done:
            continue                          # a stale entry: u was finalized with a smaller d
        done.add(u)
        for v, w in graph.get(u, []):
            nd = d + w
            if nd < dist.get(v, float("inf")):
                dist[v] = nd                  # relax the edge u -> v
                heapq.heappush(heap, (nd, v))
    return dist


ROADS = {
    "A": [("B", 1), ("C", 5)],
    "B": [("C", 2), ("D", 6)],
    "C": [("D", 2)],
    "D": [],
}
assert dijkstra(ROADS, "A") == {"A": 0, "B": 1, "C": 3, "D": 5}
```

`heapq` has no "decrease the priority of this entry" operation, so the code uses lazy deletion from [Heaps and top-k](./heaps): push a new, better entry and skip the outdated one when it surfaces.

### Why it is correct

Claim: when a vertex $u$ is popped for the first time, with value $d$, then $d$ is the true shortest distance to $u$.

Suppose not. Then some real path $P$ to $u$ costs less than $d$. Walk along $P$ from the source and stop at the first vertex $y$ that is not yet final. The vertex before it, $x$, is final, and by induction its distance is correct. When $x$ was finalized the edge from $x$ to $y$ was relaxed, so $y$'s tentative distance is at most the cost of $P$ up to $y$. The rest of $P$, from $y$ to $u$, costs **at least zero**. So

$$\text{tentative}(y) \le \text{cost of } P \text{ up to } y \le \text{cost of } P < d.$$

But then $y$ has a smaller key than $u$ and the heap would have popped $y$ first. Contradiction.

The words "at least zero" are the whole reason Dijkstra requires **non-negative weights**. With a negative edge, a vertex that looks far now could become cheaper later through a path that dips below, and "final" would be a lie.

```python
NEGATIVE = {"A": [("B", 2), ("C", 3)], "B": [("D", 1)], "C": [("B", -2)], "D": []}
assert dijkstra(NEGATIVE, "A")["D"] == 3      # wrong: A -> C -> B -> D costs 3 - 2 + 1 = 2
```

B is finalized at cost 2 and its edge to D is relaxed with that value. The cheaper route to B through C is discovered afterward, too late for D.

### Cost and relatives

Each edge causes at most one push, so the heap holds at most $E$ entries, and each push or pop costs $O(\log E) = O(\log V)$. Total: $O((V + E) \log V)$ time, $O(V + E)$ space.

| Situation | Algorithm | Time |
|---|---|---|
| All edges cost the same | BFS | $O(V + E)$ |
| Edges cost 0 or 1 | 0-1 BFS with a deque | $O(V + E)$ |
| Non-negative weights | Dijkstra | $O((V + E) \log V)$ |
| Negative weights allowed | Bellman-Ford | $O(V \cdot E)$ |
| Directed acyclic graph, any weights | Relax edges in topological order | $O(V + E)$ |
| All pairs, small $V$ | Floyd-Warshall | $O(V^3)$ |

**Bellman-Ford** relaxes every edge, $V - 1$ times over. After round $k$, every shortest path that uses at most $k$ edges is correct, and a shortest path never needs more than $V - 1$ edges. If a further round still improves something, the graph has a negative cycle. Stopping after $k$ rounds gives "cheapest path with at most $k$ edges", which is [787. Cheapest Flights Within K Stops](https://leetcode.com/problems/cheapest-flights-within-k-stops/).

To recover the path itself and not only its cost, record `parent[v] = u` whenever an edge is relaxed, exactly as with BFS.

Bellman-Ford, 0-1 BFS and A* are taught in full in [Advanced graph algorithms](./advanced-graphs).

## Topological sort: ordering by dependencies

Given a directed graph where an edge $u \to v$ means "$u$ must come before $v$", a **topological order** lists the vertices so that every edge points forward. Build systems, course prerequisites and spreadsheet recalculation all need one.

**A topological order exists exactly when the graph has no directed cycle.** If there is a cycle, no vertex on it can go first. If there is no cycle, some vertex must have no incoming edges (otherwise you could walk backward along incoming edges forever, and in a finite graph that walk would have to repeat a vertex, which is a cycle). Put that vertex first, remove it, and repeat on what is left, which is still acyclic.

That existence proof is already an algorithm, known as **Kahn's algorithm**. The **in-degree** of a vertex is its number of incoming edges, which here means its number of unmet prerequisites.

```python
from collections import deque


def topological_order(n, edges):
    """Vertices 0..n-1, edges (u, v) meaning u before v. Returns an order, or None if cyclic."""
    graph = [[] for _ in range(n)]
    indegree = [0] * n
    for u, v in edges:
        graph[u].append(v)
        indegree[v] += 1
    ready = deque(v for v in range(n) if indegree[v] == 0)
    order = []
    while ready:
        u = ready.popleft()
        order.append(u)
        for v in graph[u]:
            indegree[v] -= 1                  # u is done: one fewer prerequisite for v
            if indegree[v] == 0:
                ready.append(v)
    return order if len(order) == n else None


order = topological_order(4, [(0, 1), (0, 2), (1, 3), (2, 3)])
assert order == [0, 1, 2, 3]
assert topological_order(3, [(0, 1), (1, 2), (2, 0)]) is None
```

**Why the length check detects cycles.** A vertex on a cycle can never reach in-degree 0, because its predecessor on the cycle is waiting on it in turn. So cycle vertices are never output and the order comes up short. Conversely, if no cycle remains among the unprocessed vertices, the argument above says one of them has in-degree 0 and the loop continues.

Time $O(V + E)$: each vertex is queued once and each edge decrements once. This solves [207. Course Schedule](https://leetcode.com/problems/course-schedule/) (is the result `None`?) and [210. Course Schedule II](https://leetcode.com/problems/course-schedule-ii/) (return the order).

The DFS alternative: run a depth-first search and record each vertex when its call **finishes**. A vertex finishes only after everything reachable from it has finished, so the reverse of the finishing order is a topological order.

```python
def topological_order_dfs(n, edges):
    graph = [[] for _ in range(n)]
    for u, v in edges:
        graph[u].append(v)
    state = [0] * n                           # 0 unvisited, 1 on the current path, 2 finished
    finished = []

    def visit(u):
        state[u] = 1
        for v in graph[u]:
            if state[v] == 1:
                return False                  # edge back into the current path: a cycle
            if state[v] == 0 and not visit(v):
                return False
        state[u] = 2
        finished.append(u)
        return True

    for s in range(n):
        if state[s] == 0 and not visit(s):
            return None
    return finished[::-1]


def is_valid_order(order, n, edges):
    position = {v: i for i, v in enumerate(order)}
    return len(order) == n and all(position[u] < position[v] for u, v in edges)


DAG_EDGES = [(0, 1), (0, 2), (1, 3), (2, 3)]
assert is_valid_order(topological_order_dfs(4, DAG_EDGES), 4, DAG_EDGES)
assert topological_order_dfs(3, [(0, 1), (1, 2), (2, 0)]) is None
```

A graph can have many valid orders, so a test should check the property (every edge points forward), not one specific list.

## Union-find: connectivity under updates

Suppose edges are added one at a time and, in between, you are asked whether two vertices are connected. Rerunning BFS for each question costs $O(V + E)$ each time. **Union-find** (also called a **disjoint set union**, DSU) answers in nearly constant time.

It maintains a collection of disjoint groups with two operations:

- `find(x)`: return the **representative** of the group containing `x`. Two elements are in the same group exactly when their representatives are equal.
- `union(a, b)`: merge the groups containing `a` and `b`.

Each group is stored as a tree in which every element points to a parent and the root is the representative. All of it lives in one array, `parent`.

<!--FIG:uf-forest-->
<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 240 130" width="240" role="img" aria-label="Two union-find trees: elements 1 and 2 point to root 0, element 4 points to root 3">
<defs><marker id="arruf1" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
<g fill="none" stroke="currentColor" stroke-width="1.5">
<path d="M36.3 85.3 L52.9 46.5" marker-end="url(#arruf1)"/>
<path d="M83.7 85.3 L67.1 46.5" marker-end="url(#arruf1)"/>
<path d="M190.0 84.0 L190.0 48.0" marker-end="url(#arruf1)"/>
<circle cx="60" cy="30" r="16"/>
<circle cx="30" cy="100" r="16"/>
<circle cx="90" cy="100" r="16"/>
<circle cx="190" cy="30" r="16"/>
<circle cx="190" cy="100" r="16"/>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle">
<text x="60" y="34.5">0</text>
<text x="30" y="104.5">1</text>
<text x="90" y="104.5">2</text>
<text x="190" y="34.5">3</text>
<text x="190" y="104.5">4</text>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" opacity="0.85">
</g>

</svg>
</div>
<figcaption>Two groups stored as trees. Arrows point to parents: <code>parent = [0, 0, 0, 3, 3]</code>. The roots 0 and 3 are the representatives.</figcaption>
</figure>
<!--/FIG-->

```python
class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))          # every element starts as its own root
        self.size = [1] * n
        self.groups = n

    def find(self, x):
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:         # path compression: point everything at the root
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False                      # already connected
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra                  # union by size: smaller tree under larger
        self.size[ra] += self.size[rb]
        self.groups -= 1
        return True


uf = UnionFind(5)
assert uf.union(0, 1) and uf.union(3, 4) and uf.union(1, 2)
assert uf.find(0) == uf.find(2) and uf.find(0) != uf.find(3)
assert uf.groups == 2
assert uf.union(0, 2) is False                # already in one group
```

### Why the two optimizations matter

Without them, unions can build a long chain and `find` degrades to $O(n)$.

**Union by size** hangs the smaller tree under the root of the larger. Claim: a tree of height $h$ then has at least $2^h$ elements. Proof by induction: an element's depth increases only when its tree is merged under a tree that is at least as big, so each time its depth grows by one, the size of its tree at least doubles. A tree of $n$ elements can double at most $\log_2 n$ times, so heights stay $O(\log n)$.

**Path compression** makes every element visited by a `find` point straight at the root, so later finds on them are a single step.

Together they give an amortized cost per operation of $O(\alpha(n))$, where $\alpha$ is the inverse Ackermann function, which is at most 4 for any $n$ that could ever arise in practice. The proof (due to Tarjan) is long. It is enough to know the result and to be able to prove the $O(\log n)$ bound above.

### What it is good for, and what it is not

A classic use is detecting the edge that closes a cycle in an undirected graph: an edge whose endpoints are already connected ([684. Redundant Connection](https://leetcode.com/problems/redundant-connection/)).

```python
def find_redundant_edge(n, edges):
    """Vertices 1..n. Returns the first edge that joins two already-connected vertices."""
    uf = UnionFind(n + 1)
    for u, v in edges:
        if not uf.union(u, v):
            return (u, v)
    return None


assert find_redundant_edge(3, [(1, 2), (1, 3), (2, 3)]) == (2, 3)
```

Limits: union-find cannot **remove** an edge, and it knows nothing about paths or distances, only whether a connection exists. It also does not handle directed reachability.

## Minimum spanning trees

Given a connected, undirected graph with edge weights, a **spanning tree** is a subset of edges that connects all the vertices with no cycle. It always has exactly $V - 1$ edges. A **minimum spanning tree (MST)** is one with the smallest total weight: the cheapest way to wire everything together.

### The cut property

Every MST algorithm rests on one fact. A **cut** splits the vertices into two non-empty sides. An edge **crosses** the cut if its ends are on different sides.

> **Cut property.** For any cut, a lightest edge crossing it belongs to some minimum spanning tree.

Proof (an exchange argument). Let $e$ be a lightest crossing edge, and take any MST $T$. If $T$ contains $e$ we are done. Otherwise add $e$ to $T$. A tree plus one edge contains exactly one cycle, and that cycle passes through $e$. A cycle that crosses the cut once must cross back, so it contains another crossing edge $f$. Remove $f$. The result is again a spanning tree, and its weight changed by $w(e) - w(f) \le 0$ because $e$ is a lightest crossing edge. So it is also minimum, and it contains $e$.

### Kruskal's algorithm

Sort the edges by weight. Go through them from lightest to heaviest, adding an edge whenever it joins two different components and skipping it otherwise. Union-find does the component check.

```python
def kruskal(n, edges):
    """edges: (weight, u, v). Returns (total weight, chosen edges), or None if disconnected."""
    uf = UnionFind(n)
    total, chosen = 0, []
    for w, u, v in sorted(edges):
        if uf.union(u, v):                    # different components: keep the edge
            total += w
            chosen.append((u, v))
    return (total, chosen) if len(chosen) == n - 1 else None


MST_EDGES = [(1, 0, 1), (4, 0, 2), (3, 1, 2), (2, 1, 3), (5, 2, 3)]
assert kruskal(4, MST_EDGES) == (6, [(0, 1), (1, 3), (1, 2)])
assert kruskal(3, [(1, 0, 1)]) is None
```

**Why it is correct.** When Kruskal accepts an edge $(u, v)$, consider the cut with $u$'s current component on one side and everything else on the other. Every lighter edge was already examined and either accepted (so it lies inside a component) or rejected (same). So no lighter edge crosses this cut, the accepted edge is a lightest crossing edge, and the cut property says it is safe. A skipped edge would close a cycle, which a tree cannot contain.

Time $O(E \log E)$, dominated by the sort.

### Prim's algorithm

Grow a single tree from any start vertex. At every step add the lightest edge leaving the tree. That is the cut property applied to the cut "tree versus the rest". The code is Dijkstra with one change: the key is the weight of the single connecting edge, not the distance from the source.

```python
def prim(graph, start):
    """graph: {u: [(v, weight), ...]}, undirected and connected. Returns the MST weight."""
    visited = set()
    heap = [(0, start)]
    total = 0
    while heap:
        w, u = heapq.heappop(heap)
        if u in visited:
            continue
        visited.add(u)
        total += w
        for v, weight in graph[u]:
            if v not in visited:
                heapq.heappush(heap, (weight, v))
    return total


def to_adjacency(n, edges):
    graph = {v: [] for v in range(n)}
    for w, u, v in edges:
        graph[u].append((v, w))
        graph[v].append((u, w))
    return graph


assert prim(to_adjacency(4, MST_EDGES), 0) == 6


def test_kruskal_and_prim_agree():
    import random
    rng = random.Random(9)
    for _ in range(100):
        n = rng.randint(2, 8)
        edges = [(rng.randint(1, 20), i, rng.randrange(i)) for i in range(1, n)]     # a random spanning tree
        edges += [(rng.randint(1, 20), rng.randrange(n), rng.randrange(n)) for _ in range(rng.randint(0, 8))]
        edges = [(w, u, v) for w, u, v in edges if u != v]
        assert kruskal(n, edges)[0] == prim(to_adjacency(n, edges), 0)
```

Time $O(E \log V)$. Kruskal is the natural choice when you have an edge list. Prim suits adjacency lists and dense graphs. Both are greedy algorithms that are provably optimal, which is rarer than it sounds: see [Greedy algorithms and intervals](./greedy-and-intervals).

## Choosing the tool

| The problem says | Think |
|---|---|
| Fewest steps, all moves cost the same | BFS |
| Cheapest route, non-negative costs | Dijkstra |
| Costs can be negative, or at most $k$ edges | Bellman-Ford |
| Prerequisites, "must come before", build order | Topological sort |
| Is there a circular dependency? | Topological sort or DFS coloring |
| Groups merging over time, "are these connected?" | Union-find |
| Cheapest way to connect everything | Minimum spanning tree |

## Common traps

- **Dijkstra with negative edges.** It returns wrong answers without any error.
- **No stale-entry check.** Without `if u in done: continue` (or comparing the popped distance with `dist[u]`), vertices are processed repeatedly and the running time degrades.
- **Finalizing on push instead of on pop.** In BFS you mark a vertex when it is enqueued. In Dijkstra a vertex is final only when it is **popped**, because a cheaper route may still be pushed later.
- **Heap entries in the wrong order.** The distance must be the first tuple element. If two entries can tie and the second elements are not comparable, add a counter (see [Heaps and top-k](./heaps)).
- **Using BFS on a weighted graph**, or Dijkstra where BFS would do.
- **Edge direction in prerequisite problems.** "To take A you need B" is an edge from B to A. Getting it backward reverses the order.
- **Forgetting that a topological order is not unique**, and testing against one specific order.
- **Calling `parent[x]` instead of `find(x)`** when comparing groups. Only roots identify a group.
- **Union-find without union by size or path compression**, which can be linear per operation.
- **Assuming the graph is connected** in MST code. Check that exactly $V - 1$ edges were chosen.

## Explain it simply

**Cheapest routes.** Imagine pouring water onto the starting town and letting it flow along the roads at one kilometer per minute. The moment water first reaches a town is its shortest travel distance, because any slower route arrives later. Dijkstra's algorithm simulates that flood, always handling the town the water reaches next. It breaks if some road could take you "backward in time", which is what a negative cost would be.

**Ordering.** Getting dressed has rules: socks before shoes, shirt before jacket. A topological sort is just a full order that breaks no rule. You find one by repeatedly picking something that has nothing left to wait for. If you ever find that everything left is waiting on something else, the rules are circular and no order exists.

**Connectivity.** Picture people at a party forming clubs. Each club has one captain. To check whether two people are in the same club, ask each for their captain. When two clubs merge, one captain starts reporting to the other. Union-find is that, with the small club always joining the big one so the chain of command stays short.

**Cheapest network.** To connect a set of villages with the least road, keep building the cheapest road that links two groups not yet linked. A road between villages that are already connected is wasted, so skip it.

## Practice questions

1. Why does BFS fail to find cheapest paths in a weighted graph?
2. In Dijkstra's algorithm, when does a vertex's distance become final, and where does the proof use non-negative weights?
3. Why can a vertex appear in the heap more than once, and how does the code deal with it?
4. What is Dijkstra's running time with a binary heap, and where does each factor come from?
5. Which graphs have a topological order? Give the argument for the "if" direction.
6. How does Kahn's algorithm detect a cycle?
7. What do `find` and `union` do, and what are the two optimizations?
8. Prove that union by size keeps tree height at most $\log_2 n$.
9. State the cut property and explain how Kruskal's algorithm uses it.
10. How many edges does a spanning tree of a connected graph with $V$ vertices have, and why?

::: details Answers
1. BFS orders vertices by number of edges. A path with more edges can have a smaller total weight.
2. When it is popped from the heap for the first time. The proof says the remainder of any alternative path costs at least zero, so an alternative cannot end up cheaper than a vertex that currently has the smallest key.
3. Each time a cheaper route to it is found, a new entry is pushed, because `heapq` cannot update an entry in place. Older entries are skipped when popped, using a finalized set.
4. $O((V + E) \log V)$. There are up to $E$ pushes and pops, each $O(\log E)$, and $\log E \le 2 \log V$.
5. Exactly the directed acyclic graphs. An acyclic graph has a vertex with no incoming edge (otherwise walking backward would eventually repeat a vertex, giving a cycle). Place it first, remove it, and repeat on the smaller acyclic graph.
6. Vertices on a cycle never reach in-degree 0, so they are never output. If the order has fewer than $V$ vertices, there is a cycle.
7. `find` returns the root (representative) of an element's group. `union` links one group's root under the other's. Union by size (or rank) attaches the smaller tree under the larger, and path compression repoints visited elements at the root.
8. An element's depth grows by one only when its tree is attached under a tree at least as large, which at least doubles the size of the tree containing it. Size cannot exceed $n$, so this happens at most $\log_2 n$ times.
9. For any split of the vertices into two sides, a lightest edge crossing it is in some MST. When Kruskal accepts an edge, no lighter edge crosses the cut around one endpoint's component, since all lighter edges already lie inside components. So the edge is a lightest crossing edge and is safe.
10. $V - 1$. Starting from $V$ separate vertices, each edge that does not create a cycle merges two components into one, and going from $V$ components to 1 takes $V - 1$ merges.
:::

## Suggested problems

Shortest paths:

- [743. Network Delay Time](https://leetcode.com/problems/network-delay-time/)
- [1631. Path With Minimum Effort](https://leetcode.com/problems/path-with-minimum-effort/)
- [778. Swim in Rising Water](https://leetcode.com/problems/swim-in-rising-water/)
- [787. Cheapest Flights Within K Stops](https://leetcode.com/problems/cheapest-flights-within-k-stops/)

Ordering:

- [207. Course Schedule](https://leetcode.com/problems/course-schedule/)
- [210. Course Schedule II](https://leetcode.com/problems/course-schedule-ii/)
- [269. Alien Dictionary](https://leetcode.com/problems/alien-dictionary/) (premium)

Connectivity and spanning trees:

- [684. Redundant Connection](https://leetcode.com/problems/redundant-connection/)
- [547. Number of Provinces](https://leetcode.com/problems/number-of-provinces/)
- [721. Accounts Merge](https://leetcode.com/problems/accounts-merge/)
- [261. Graph Valid Tree](https://leetcode.com/problems/graph-valid-tree/) (premium)
- [1584. Min Cost to Connect All Points](https://leetcode.com/problems/min-cost-to-connect-all-points/)

## Further reading

- [MIT OpenCourseWare 6.006, Introduction to Algorithms (Spring 2020)](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/). Lectures 11 to 14 cover weighted shortest paths, Bellman-Ford and Dijkstra.
- [CP-Algorithms: Dijkstra on sparse graphs](https://cp-algorithms.com/graph/dijkstra_sparse.html), [Topological sorting](https://cp-algorithms.com/graph/topological-sort.html), [Disjoint Set Union](https://cp-algorithms.com/data_structures/disjoint_set_union.html) and [Kruskal's algorithm](https://cp-algorithms.com/graph/mst_kruskal.html).
- [Jeff Erickson, *Algorithms*](https://jeffe.cs.illinois.edu/teaching/algorithms/). Free textbook. Chapters 6 to 8 cover depth-first search and topological sort, minimum spanning trees and shortest paths.
- [Tech Interview Handbook: Graph](https://www.techinterviewhandbook.org/algorithms/graph/) by Yangshun Tay (MIT license).
