---
title: "Advanced graph algorithms"
description: "Bellman-Ford, 0-1 BFS, A* search, strongly connected components, bridges and articulation points, max flow, min cut and bipartite matching, with proofs."
seoTitle: "Bellman-Ford, A*, SCC, bridges, max flow and matching"
---

# Advanced graph algorithms

This chapter covers the graph algorithms that come after Dijkstra and topological sort: shortest paths when weights are negative, tiny or guided by an estimate (**Bellman-Ford**, **0-1 BFS**, **A\***), the structure of directed and undirected graphs (**strongly connected components**, **bridges** and **articulation points**), and moving as much as possible through a network (**maximum flow**, **minimum cut** and **bipartite matching**).

## Where this fits

[Graphs: BFS, DFS and grids](./graph-traversal) taught traversal. [Graphs: shortest paths, ordering and connectivity](./graph-algorithms) added Dijkstra, topological sort, union-find and minimum spanning trees, and this chapter assumes all four. Each algorithm here starts where one of those stops working:

| Earlier tool | Where it stops | What this chapter adds |
|---|---|---|
| Dijkstra | A negative edge breaks the proof | Bellman-Ford |
| Dijkstra | The heap is wasted when weights are only 0 or 1 | 0-1 BFS |
| Dijkstra | It explores in every direction, even away from the target | A\* |
| Connected components, topological sort | Directed graphs with cycles have neither | Strongly connected components |
| Union-find | It cannot say which single edge or vertex is critical | Bridges and articulation points |
| Paths | One path is not enough: how much can move in total? | Max flow, min cut, matching |

Almost everything below is built from two primitives you already have: **relaxing an edge** and **depth-first search with timestamps**. The flow algorithms add one new idea, the **residual graph**, which lets a greedy algorithm undo its own mistakes.

All code uses vertices numbered `0` to `n - 1` unless stated otherwise.

```python
import heapq
import itertools
import random
from collections import deque

INF = float("inf")
```

## Bellman-Ford: shortest paths with negative edges

### Why Dijkstra is not enough

Dijkstra declares a vertex **final** the moment it is popped, and the proof of that step needs "the rest of any other path costs at least zero". One negative edge makes that false.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 310 160" width="310" role="img" aria-label="A directed graph with edges A to B weight 2, A to C weight 3, C to B weight minus 2 and B to D weight 1">
<defs><marker id="arradv1" markerUnits="userSpaceOnUse" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
<g fill="none" stroke="currentColor" stroke-width="1.5">
<path d="M54.6 73.4 L133.6 37.4" marker-end="url(#arradv1)"/>
<path d="M54.6 86.6 L133.6 122.6" marker-end="url(#arradv1)" stroke-width="3"/>
<path d="M150.0 114.0 L150.0 48.0" marker-end="url(#arradv1)" stroke-width="3"/>
<path d="M164.8 36.2 L253.4 73.1" marker-end="url(#arradv1)" stroke-width="3"/>
<circle cx="40" cy="80" r="16"/>
<circle cx="150" cy="30" r="16"/>
<circle cx="150" cy="130" r="16"/>
<circle cx="270" cy="80" r="16"/>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle">
<text x="40" y="84.5">A</text>
<text x="150" y="34.5">B</text>
<text x="150" y="134.5">C</text>
<text x="270" y="84.5">D</text>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" opacity="0.85">
<text x="88" y="46">2</text>
<text x="88" y="122">3</text>
<text x="166" y="84">-2</text>
<text x="218" y="46">1</text>
</g>
</svg>
</div>
<figcaption>One negative edge. The cheapest route to D is A, C, B, D with cost 3 - 2 + 1 = 2 (bold). Dijkstra finalizes B at cost 2 too early and reports 3.</figcaption>
</figure>

Negative weights are not exotic. They appear whenever an edge can be a gain instead of a cost: a road with a toll refund, a job step that earns money, the logarithm of an exchange rate. They also appear inside other algorithms (minimum-cost flow, and Johnson's all-pairs algorithm, both use Bellman-Ford to deal with them).

### Relaxation, repeated

Keep a tentative distance `dist[v]` for every vertex, starting at 0 for the source and infinity elsewhere. To **relax** an edge $u \to v$ of weight $w$ is to ask "is going to $u$ and then taking this edge better than what I have for $v$?":

$$\text{if } \operatorname{dist}[u] + w < \operatorname{dist}[v] \text{ then } \operatorname{dist}[v] \leftarrow \operatorname{dist}[u] + w.$$

Relaxing can never make `dist[v]` smaller than the true shortest distance, because `dist[v]` is always the cost of some real walk from the source. The only question is whether you have relaxed enough edges, in a good enough order, to get all the way down to the true value. Dijkstra finds a clever order. Bellman-Ford does not try: it relaxes **every edge**, then does it again, for $n - 1$ rounds.

```python
def relax_all(dist, parent, edges):
    """One round: relax every edge once. Returns the last vertex improved, or None."""
    last = None
    for u, v, w in edges:
        if dist[u] + w < dist[v]:             # inf + w is still inf, so unreachable u never fires
            dist[v] = dist[u] + w
            parent[v] = u
            last = v
    return last


def bellman_ford(n, edges, source):
    """edges: (u, v, weight), any sign. Returns (dist, parent, None) if no negative cycle is
    reachable from source, otherwise (None, None, cycle) with the cycle as a vertex list."""
    dist = [INF] * n
    parent = [None] * n
    dist[source] = 0
    last = None
    for _ in range(n):                        # n - 1 rounds to converge, 1 more to check
        last = relax_all(dist, parent, edges)
        if last is None:
            return dist, parent, None         # a full round changed nothing: done
    x = last                                  # still improving in round n: a negative cycle
    for _ in range(n):
        x = parent[x]                         # walk back n steps to land inside the cycle
    cycle = [x]
    y = parent[x]
    while y != x:
        cycle.append(y)
        y = parent[y]
    return None, None, cycle[::-1]


def path_from_parents(parent, target):
    path = []
    while target is not None:
        path.append(target)
        target = parent[target]
    return path[::-1]
```

Here is the graph from the figure with A, B, C, D numbered 0 to 3. The edges are listed in a deliberately unhelpful order so that every round is needed.

```python
BF_EDGES = [(1, 3, 1), (2, 1, -2), (0, 1, 2), (0, 2, 3)]      # B->D, C->B, A->B, A->C


def distances_after(rounds):
    dist, parent = [0, INF, INF, INF], [None] * 4
    for _ in range(rounds):
        relax_all(dist, parent, BF_EDGES)
    return dist


assert distances_after(1) == [0, 2, 3, INF]
assert distances_after(2) == [0, 1, 3, 3]
assert distances_after(3) == [0, 1, 3, 2]
assert distances_after(4) == [0, 1, 3, 2]                     # nothing left to improve

bf_dist, bf_parent, bf_cycle = bellman_ford(4, BF_EDGES, 0)
assert bf_dist == [0, 1, 3, 2] and bf_cycle is None
assert path_from_parents(bf_parent, 3) == [0, 2, 1, 3]        # A, C, B, D
```

| After round | A, B, C, D | What happened |
|---|---|---|
| 0 | 0, $\infty$, $\infty$, $\infty$ | Start |
| 1 | 0, 2, 3, $\infty$ | A's two edges fire. B to D came first in the list, when B was still unreachable |
| 2 | 0, 1, 3, 3 | D is reached through B at B's old cost 2, then C improves B to 1 |
| 3 | 0, 1, 3, 2 | B's improvement reaches D |

The correct value for D needs the three-edge path A, C, B, D, and it arrived in round 3. That is not a coincidence.

### Why n - 1 rounds suffice

**Claim.** After round $k$, `dist[v]` is at most the cost of the cheapest walk from the source to $v$ that uses **at most $k$ edges**.

**Proof by induction on $k$.** For $k = 0$ the only walk with zero edges is the source standing still, and `dist[source]` is 0. Assume the claim after round $k - 1$, and take the cheapest walk to $v$ with at most $k$ edges. If it has fewer than $k$ edges the claim already held. Otherwise let its last edge be $u \to v$ with weight $w$. The part before that edge is a walk to $u$ with at most $k - 1$ edges, so before round $k$ began, `dist[u]` was at most its cost. Round $k$ relaxes $u \to v$ at some point, and distances only ever decrease, so afterward `dist[v]` is at most `dist[u] + w`, which is at most the cost of the whole walk.

Now the count. If no negative cycle is reachable, some shortest route to each vertex is a **simple path**: any cycle on a route has cost at least zero, so cutting it out never hurts. A simple path visits each vertex at most once, so it has at most $n - 1$ edges. By the claim, after $n - 1$ rounds every `dist[v]` is at most the true shortest distance, and it can never be below it, so it is exact.

The code relaxes in place, so a value improved early in a round can be used again later in the same round. That only makes distances drop sooner. The claim says "at most", so it still holds, and with a lucky edge order the algorithm converges in fewer rounds. The early exit (`if last is None`) takes advantage of this: a round that changes nothing proves every edge already satisfies `dist[v] <= dist[u] + w`, and no further round can do anything.

**Cost.** At most $n$ rounds of $E$ relaxations: $O(V \cdot E)$ time and $O(V)$ extra space. For a sparse graph that is roughly $V^2$, far worse than Dijkstra's $O((V + E)\log V)$. A popular variant keeps a queue of vertices whose distance just changed and relaxes only their outgoing edges (often called SPFA). It is fast on typical inputs but has the same $O(V \cdot E)$ worst case.

### Detecting and reporting a negative cycle

If a cycle with negative total weight is reachable from the source, "shortest path" stops making sense for everything past it: go around once more and the cost drops again, forever. Then some vertex has walks of unboundedly low cost, distances can never settle, and round $n$ must still improve something. Conversely, if nothing is reachable with negative total, the previous section says round $n$ changes nothing. So:

> A negative cycle is reachable from the source **exactly when** round $n$ still relaxes an edge.

To report the cycle and not only its existence, the code takes the last vertex improved in round $n$ and follows `parent` pointers backward. Two facts make that work.

**Any cycle of parent pointers is a negative cycle.** When `parent[v] = u` is set, `dist[v] = dist[u] + w` holds with equality, and afterward `dist[u]` can only decrease, so `dist[v] >= dist[u] + w` holds along every parent edge from then on. Look at the moment a relaxation closes a cycle of parent pointers: just before it, the inequality for the closing edge was strict the other way (`dist[v] > dist[u] + w`, which is why it fired). Add the inequalities around the cycle and the distances cancel, leaving the statement that the cycle's total weight is below 0.

**The chain from a vertex improved in round $n$ never reaches the source's `None`.** Suppose it did. Then the source was never improved, so `dist[source]` is still 0, and the chain is a simple path with at most $n - 1$ edges. Adding the inequalities along it gives `dist[v]` $\ge$ its cost. But after round $n - 1$, `dist[v]` was already at most the cost of every walk with at most $n - 1$ edges, and round $n$ lowered it further. Contradiction. So the chain runs forever inside $n$ vertices, which means that after $n$ steps back you are standing on a cycle.

```python
BF_CYCLE_EDGES = BF_EDGES + [(3, 2, -1)]                      # D -> C closes C, B, D: -2 + 1 - 1 = -2
_, _, bf_found = bellman_ford(4, BF_CYCLE_EDGES, 0)
assert bf_found is not None and sorted(bf_found) == [1, 2, 3]
```

Two limits are worth stating. The algorithm only sees cycles **reachable from the source**. To find a negative cycle anywhere, start every vertex at distance 0 (which is the same as adding a new source with a zero-weight edge to everything). And the vertices on a negative cycle are not the only ones without a shortest distance: everything reachable from the cycle is affected too.

A classic use is **arbitrage detection**. Make each currency a vertex and give the edge from currency $a$ to $b$ the weight $-\log(\text{rate}_{ab})$. A loop of trades multiplies your money by the product of its rates, and that product exceeds 1 exactly when the sum of the weights is negative.

The test below checks distances, parents and reported cycles against brute-force enumeration of every simple path and simple cycle on small random graphs.

```python
def simple_paths_from(adj, start):
    """Yield (path, weight) for every simple path that starts at start."""
    stack = [([start], 0)]
    while stack:
        path, weight = stack.pop()
        yield path, weight
        for v, w in adj[path[-1]]:
            if v not in path:
                stack.append((path + [v], weight + w))


def brute_force_shortest(n, edges, source):
    """Returns (dist, has_negative_cycle) by enumerating simple paths and simple cycles."""
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    dist = [INF] * n
    for path, weight in simple_paths_from(adj, source):
        dist[path[-1]] = min(dist[path[-1]], weight)
    negative = any(
        v == start and weight + w < 0
        for start in range(n) if dist[start] < INF
        for path, weight in simple_paths_from(adj, start)
        for v, w in adj[path[-1]]
    )
    return dist, negative


def test_bellman_ford_against_brute_force():
    rng = random.Random(1)
    with_cycle = 0
    for _ in range(300):
        n = rng.randint(1, 6)
        edges = [(rng.randrange(n), rng.randrange(n), rng.randint(-3, 9))
                 for _ in range(rng.randint(0, 10))]
        want, negative = brute_force_shortest(n, edges, 0)
        dist, parent, cycle = bellman_ford(n, edges, 0)
        assert (cycle is not None) == negative
        if negative:
            with_cycle += 1
            cheapest = {}
            for u, v, w in edges:
                cheapest[u, v] = min(w, cheapest.get((u, v), INF))
            hops = list(zip(cycle, cycle[1:] + cycle[:1]))
            assert sum(cheapest[hop] for hop in hops) < 0     # a real cycle, and negative
            assert all(want[v] < INF for v in cycle)          # reachable from the source
        else:
            assert dist == want
            for v in range(n):
                if dist[v] < INF:                             # parents spell out a real path
                    path = path_from_parents(parent, v)
                    assert path[0] == 0 and len(set(path)) == len(path)
    assert 20 < with_cycle < 280                              # both outcomes were exercised
```

### When to use it instead of Dijkstra

- **Some edge is negative.** This is the main reason. If all weights are non-negative, Dijkstra is correct and much faster.
- **You need to know whether a negative cycle exists**, as in arbitrage or checking that a system of constraints of the form $x_j - x_i \le c$ is satisfiable.
- **The limit is on the number of edges**, not only the cost (next section).
- **The computation is spread across machines.** A round only needs each vertex to hear its neighbors' current distances, with no global priority queue. Distance-vector routing protocols are built on this idea.

If the graph is a DAG, neither is needed: relax the edges once in topological order, in $O(V + E)$, with any weights. See [topological sort](./graph-algorithms).

### Bounded rounds: cheapest route with at most k stops

The claim "after round $k$, walks of at most $k$ edges are accounted for" is a feature, not just a proof device. [787. Cheapest Flights Within K Stops](https://leetcode.com/problems/cheapest-flights-within-k-stops/) asks for the cheapest route with at most $k$ intermediate stops, which is at most $k + 1$ edges. Run exactly $k + 1$ rounds.

There is one catch. In-place relaxation lets a value improved earlier in the round be reused later in the same round, so a single round may account for walks of several edges. That was a harmless bonus before. Here it breaks the edge limit. Each round must read only the **previous** round's values:

```python
def cheapest_with_stops(n, flights, src, dst, k):
    """Cheapest cost from src to dst using at most k + 1 flights, or -1."""
    dist = [INF] * n
    dist[src] = 0
    for _ in range(k + 1):
        previous = dist[:]                    # freeze last round's answers
        for u, v, price in flights:
            if previous[u] + price < dist[v]:
                dist[v] = previous[u] + price
    return dist[dst] if dist[dst] < INF else -1


FLIGHTS = [(0, 1, 100), (1, 2, 100), (2, 0, 100), (1, 3, 600), (2, 3, 200)]
assert cheapest_with_stops(4, FLIGHTS, 0, 3, 1) == 700        # 0 -> 1 -> 3
assert cheapest_with_stops(4, FLIGHTS, 0, 3, 2) == 400        # 0 -> 1 -> 2 -> 3 needs two stops
assert cheapest_with_stops(4, FLIGHTS, 3, 0, 5) == -1


def test_cheapest_with_stops_against_brute_force():
    rng = random.Random(2)

    def brute(adj, u, dst, flights_left):
        best = 0 if u == dst else INF
        if flights_left:
            for v, price in adj[u]:
                best = min(best, price + brute(adj, v, dst, flights_left - 1))
        return best

    for _ in range(200):
        n = rng.randint(2, 6)
        flights = [(rng.randrange(n), rng.randrange(n), rng.randint(1, 20)) for _ in range(rng.randint(0, 10))]
        adj = [[] for _ in range(n)]
        for u, v, price in flights:
            adj[u].append((v, price))
        k = rng.randint(0, 4)
        want = brute(adj, 0, n - 1, k + 1)
        assert cheapest_with_stops(n, flights, 0, n - 1, k) == (want if want < INF else -1)
```

This costs $O(k \cdot E)$ time. It is the same computation as a [dynamic programming](./dynamic-programming) table indexed by (edges used, vertex), with only the last row kept. Plain Dijkstra does not solve this problem, because the cheapest route to a city may use too many stops, and a more expensive route with fewer stops has to be kept alive as well.

## 0-1 BFS: when every weight is 0 or 1

Many problems have only two kinds of move: free ones and ones that cost 1. Walking through an open cell is free and breaking a wall costs 1. Following the arrow printed on a cell is free and ignoring it costs 1. Dijkstra works, but its heap is solving a harder problem than necessary. A **double-ended queue** is enough.

The rule: when relaxing an edge of weight 0, put the neighbor at the **front** of the deque. When relaxing an edge of weight 1, put it at the **back**.

```python
def zero_one_bfs(graph, source):
    """graph: {u: [(v, w), ...]} with every w equal to 0 or 1. Returns {vertex: distance}."""
    dist = {source: 0}
    queue = deque([(0, source)])
    while queue:
        d, u = queue.popleft()
        if d > dist[u]:
            continue                          # a stale entry: u was reached more cheaply since
        for v, w in graph.get(u, []):
            if d + w < dist.get(v, INF):
                dist[v] = d + w
                if w == 0:
                    queue.appendleft((d, v))          # same distance as u: goes to the front
                else:
                    queue.append((d + 1, v))          # one more than u: goes to the back
    return dist


ZERO_ONE = {"a": [("b", 1), ("c", 0)], "c": [("b", 0), ("d", 1)], "b": [("d", 0)]}
assert zero_one_bfs(ZERO_ONE, "a") == {"a": 0, "b": 0, "c": 0, "d": 0}
```

In that example `b` is first reached at cost 1 (pushed to the back), then again at cost 0 through `c` (pushed to the front). The cost-0 entry is processed first, and the cost-1 entry is skipped as stale when it finally surfaces.

### Why it is correct

Because the code pushes a vertex again whenever its distance improves, it would reach the right distances eventually with almost any queue order. That would be the queue-based Bellman-Ford mentioned earlier, with its $O(V \cdot E)$ worst case. What the front/back rule buys is Dijkstra's guarantee: a vertex's distance is **final when it is first popped**, so each vertex is expanded once and you may stop the moment the target is popped.

Dijkstra has that guarantee because it always processes the entry with the smallest distance. So it is enough to show that **the front of the deque is always a smallest entry**. That follows from an invariant:

> Reading the deque from front to back, the distances never decrease, and the last one is at most 1 more than the first. So the deque holds at most two distinct values, $d$ then $d + 1$.

It is true at the start (one entry). Suppose it holds and the front entry, with distance $d$, is popped. What remains is still sorted, with values in $\{d, d + 1\}$. A weight-0 relaxation adds an entry with distance $d$ at the front: it is no larger than anything behind it. A weight-1 relaxation adds $d + 1$ at the back: it is no smaller than anything before it, and at most 1 more than the front. The invariant survives, so the deque is a priority queue that happens to need no comparisons.

This is ordinary BFS generalized by one step. Plain BFS has the same "at most two distinct levels in the queue" invariant with only back-pushes.

**Cost.** $O(V + E)$ time and $O(V)$ space. A vertex is pushed only when its distance strictly drops, and after its first push with value $d + 1$ it can drop only once more (to $d$), so each vertex enters the deque at most twice.

### A grid example

In [1368. Minimum Cost to Make at Least One Valid Path in a Grid](https://leetcode.com/problems/minimum-cost-to-make-at-least-one-valid-path-in-a-grid/) every cell holds an arrow (1 right, 2 left, 3 down, 4 up). You may repaint arrows at cost 1 each, and want a path from the top-left to the bottom-right that follows arrows. Model it as a graph: from each cell, moving in the direction of its arrow costs 0, and moving in any other direction costs 1 (you repaint that cell). The answer is a shortest path.

```python
ARROWS = {1: (0, 1), 2: (0, -1), 3: (1, 0), 4: (-1, 0)}


def arrow_graph(grid):
    rows, cols = len(grid), len(grid[0])
    graph = {}
    for r in range(rows):
        for c in range(cols):
            graph[r, c] = [
                ((r + dr, c + dc), 0 if grid[r][c] == sign else 1)
                for sign, (dr, dc) in ARROWS.items()
                if 0 <= r + dr < rows and 0 <= c + dc < cols
            ]
    return graph


def min_repaints(grid):
    return zero_one_bfs(arrow_graph(grid), (0, 0))[len(grid) - 1, len(grid[0]) - 1]


assert min_repaints([[1, 1, 1, 1], [2, 2, 2, 2], [1, 1, 1, 1], [2, 2, 2, 2]]) == 3
assert min_repaints([[1, 1, 3], [3, 2, 2], [1, 1, 4]]) == 0
assert min_repaints([[1, 2], [4, 3]]) == 1
```

The test compares against a reference Dijkstra (the one from [the previous chapter](./graph-algorithms), repeated so that this page's code stands alone).

```python
def dijkstra_reference(graph, source):
    dist = {source: 0}
    heap = [(0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        for v, w in graph.get(u, []):
            if d + w < dist.get(v, INF):
                dist[v] = d + w
                heapq.heappush(heap, (d + w, v))
    return dist


class CountingGraph(dict):
    """A graph dict that counts how many times each vertex's edge list is requested."""

    def __init__(self, *args):
        super().__init__(*args)
        self.expansions = {}

    def get(self, u, default=None):
        self.expansions[u] = self.expansions.get(u, 0) + 1
        return super().get(u, default)


def test_zero_one_bfs_matches_dijkstra():
    rng = random.Random(3)
    for _ in range(300):
        n = rng.randint(1, 9)
        graph = CountingGraph({u: [] for u in range(n)})
        for _ in range(rng.randint(0, 20)):
            graph[rng.randrange(n)].append((rng.randrange(n), rng.randint(0, 1)))
        assert zero_one_bfs(graph, 0) == dijkstra_reference(dict(graph), 0)
        assert max(graph.expansions.values()) == 1            # final on first pop: no vertex expanded twice
    for _ in range(50):
        rows, cols = rng.randint(1, 5), rng.randint(1, 5)
        grid = [[rng.randint(1, 4) for _ in range(cols)] for _ in range(rows)]
        graph = arrow_graph(grid)
        assert zero_one_bfs(graph, (0, 0)) == dijkstra_reference(graph, (0, 0))
```

The same idea stretches a little. If weights are small integers from 0 to $C$, keep $C + 1$ buckets in a circular array instead of two ends of a deque (Dial's algorithm), for $O(V \cdot C + E)$ time. Beyond that, use a heap.

## A\* search: Dijkstra with a sense of direction

Dijkstra computes the distance from the source to **everything**, expanding outward in order of distance like a ripple. If you only want one target, most of that ripple is wasted: half of it is moving away from where you are going. **A\*** (read "A star") aims the search using an estimate of the remaining distance.

When the priority queue of A* no longer fits in memory, IDA* trades it for repeated depth-first passes with a rising cost limit; see [Game tree search](./game-tree-search#iterative-deepening).

### f = g + h

For each vertex $n$, A\* tracks:

- $g(n)$: the cost of the best route found so far from the start to $n$. This is Dijkstra's tentative distance.
- $h(n)$: a **heuristic**, a quick estimate of the cost from $n$ to the goal. You supply this function. It never looks at the graph's edges, only at the vertex (for example its coordinates).
- $f(n) = g(n) + h(n)$: an estimate of the cost of the best complete route **through** $n$.

A\* is Dijkstra with one change: the heap is ordered by $f$ instead of $g$. A vertex that is cheap to reach but obviously far from the goal waits. With $h = 0$ everywhere it is exactly Dijkstra.

```python
def a_star(start, goal, neighbors, h):
    """neighbors(u) yields (v, cost) with cost >= 0. h(u) estimates the cost from u to goal.
    Returns (cost, path, expanded) where expanded lists vertices in the order they were expanded."""
    g = {start: 0}
    parent = {start: None}
    heap = [(h(start), h(start), start)]      # (f, h, vertex): ties on f prefer the smaller h
    expanded = []
    while heap:
        f, hu, u = heapq.heappop(heap)
        gu = f - hu
        if gu > g[u]:
            continue                          # stale: a cheaper route to u was found later
        if u == goal:
            return gu, path_from_parents(parent, goal), expanded
        expanded.append(u)
        for v, cost in neighbors(u):
            if gu + cost < g.get(v, INF):
                g[v] = gu + cost
                parent[v] = u
                hv = h(v)
                heapq.heappush(heap, (g[v] + hv, hv, v))
    return INF, None, expanded
```

Two details. The goal test happens when the goal is **popped**, not when it is first seen, for the same reason Dijkstra finalizes on pop. And among entries with equal $f$ the code prefers the smaller $h$, meaning the one closer to the goal. On open grids many cells share the same $f$, and this tie-break stops A\* from exploring all of them.

### A grid with Manhattan distance

On a grid where you move up, down, left or right at cost 1, the **Manhattan distance** $\lvert r - r_g \rvert + \lvert c - c_g \rvert$ is the natural estimate: it is the exact distance if there were no walls.

```python
ROOM = [
    "..........G.",
    ".##########.",
    "..S.......#.",
    ".########.#.",
    "............",
]


def grid_moves(grid):
    rows, cols = len(grid), len(grid[0])

    def neighbors(cell):
        r, c = cell
        for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            if 0 <= r + dr < rows and 0 <= c + dc < cols and grid[r + dr][c + dc] != "#":
                yield (r + dr, c + dc), 1

    return neighbors


def locate(grid, mark):
    return next((r, row.index(mark)) for r, row in enumerate(grid) if mark in row)


def manhattan_to(goal, scale=1):
    return lambda cell: scale * (abs(cell[0] - goal[0]) + abs(cell[1] - goal[1]))


ROOM_START, ROOM_GOAL = locate(ROOM, "S"), locate(ROOM, "G")
blind = a_star(ROOM_START, ROOM_GOAL, grid_moves(ROOM), lambda cell: 0)
guided = a_star(ROOM_START, ROOM_GOAL, grid_moves(ROOM), manhattan_to(ROOM_GOAL))
assert blind[0] == guided[0] == 14                            # same optimal cost
assert (len(blind[2]), len(guided[2])) == (37, 24)            # fewer vertices expanded
```

`S` sits in a corridor. The goal is up and to the right, but the corridor's right-hand exit leads the long way round (16 steps), while leaving to the left, away from the goal, gives the optimal 14. With $h = 0$ the search expands 37 cells, nearly all of the grid. With Manhattan distance it expands 24 and returns the same optimal cost. It does look down the tempting right-hand corridor, then correctly gives up on it once $g + h$ there exceeds 14.

### Admissible and consistent heuristics

How good must $h$ be for the answer to stay optimal? Write $h^*(n)$ for the true cheapest cost from $n$ to the goal.

- $h$ is **admissible** if it never overestimates: $h(n) \le h^*(n)$ for every $n$. It is optimistic.
- $h$ is **consistent** (also called **monotone**) if $h(\text{goal}) = 0$ and for every edge $u \to v$ of cost $w$,

$$h(u) \le w + h(v).$$

Consistency is a triangle inequality: your estimate from $u$ may not exceed "take one step, then use the estimate from there". Put differently, a single step of cost $w$ may not make the estimate drop by more than $w$.

**Consistent implies admissible.** Take a cheapest path from $n$ to the goal and apply the inequality along each of its edges: $h(n) \le w_1 + h(n_1) \le w_1 + w_2 + h(n_2) \le \dots \le h^*(n) + h(\text{goal}) = h^*(n)$.

Manhattan distance on a 4-connected unit grid is consistent: one move changes it by exactly 1, so it never drops by more than the step cost. Straight-line distance is consistent for road networks. A standard way to invent such a heuristic is to delete a rule of the problem (here, "walls block you") and use the exact cost of the easier problem. [The AI course notes](../coursework/cs-6364-artificial-intelligence) cover heuristic design and give the direct proof that an admissible heuristic makes A\* return an optimal path. This chapter takes a different route to the same result, one that explains what A\* is really doing.

### Consistency turns A\* into Dijkstra on reweighted edges

Given a consistent $h$, define a new weight for every edge $u \to v$:

$$w'(u, v) = w(u, v) + h(v) - h(u).$$

Three observations.

1. **The new weights are non-negative.** $w' \ge 0$ is the consistency inequality rearranged. So Dijkstra is valid on the reweighted graph.
2. **Every path's cost shifts by the same amount.** Along a path $s = v_0, v_1, \dots, v_k$ the $h$ terms telescope: each $+h(v_i)$ from one edge cancels the $-h(v_i)$ from the next. What is left is

$$\text{cost}'(P) = \text{cost}(P) + h(v_k) - h(s).$$

   All paths from $s$ to the same endpoint are shifted by the same constant, so the cheapest one under $w'$ is the cheapest one under $w$.
3. **Dijkstra's key on the new graph is A\*'s $f$, up to a constant.** Dijkstra on $w'$ orders vertices by $g'(v) = g(v) + h(v) - h(s) = f(v) - h(s)$. Subtracting the constant $h(s)$ from every key does not change the order of a heap.

So A\* with a consistent heuristic **is** Dijkstra, run on a graph whose edges have been made cheaper when they head toward the goal and more expensive when they head away. Everything proved about Dijkstra transfers: the first time a vertex is popped its $g$ is final, no vertex is expanded twice, and the goal comes out with its true shortest distance. The picture also explains the speedup. An edge pointing straight at the goal on an open grid gets weight $1 + (h - 1) - h = 0$, and an edge pointing away gets weight 2. The "ripple" is no longer a circle: it is stretched toward the goal.

The same reweighting trick, with potentials computed by Bellman-Ford, is how Johnson's algorithm removes negative edges so that Dijkstra can be used for all-pairs shortest paths.

```python
def test_a_star_is_dijkstra_on_reweighted_edges():
    rng = random.Random(4)
    for _ in range(200):
        n = rng.randint(2, 9)
        edges = [(rng.randrange(n), rng.randrange(n), rng.randint(0, 9)) for _ in range(rng.randint(0, 24))]
        graph = {u: [] for u in range(n)}
        backward = {u: [] for u in range(n)}
        for u, v, w in edges:
            graph[u].append((v, w))
            backward[v].append((u, w))
        goal = n - 1
        to_goal = dijkstra_reference(backward, goal)          # true remaining cost h*
        h = {u: to_goal.get(u, 10**6) // 2 for u in range(n)}  # half the truth: consistent
        assert h[goal] == 0 and all(h[u] <= w + h[v] for u, v, w in edges)

        reweighted = {u: [(v, w + h[v] - h[u]) for v, w in graph[u]] for u in range(n)}
        assert all(w >= 0 for u in range(n) for _, w in reweighted[u])
        plain = dijkstra_reference(graph, 0)
        shifted = dijkstra_reference(reweighted, 0)
        assert shifted == {v: d + h[v] - h[0] for v, d in plain.items()}      # the telescoping sum

        cost, path, expanded = a_star(0, goal, lambda u: graph[u], h.get)
        assert cost == plain.get(goal, INF)
        assert len(expanded) == len(set(expanded))            # nothing expanded twice
        if path is not None:
            assert path[0] == 0 and path[-1] == goal

        optimist = {u: rng.randint(0, min(to_goal.get(u, 50), 50)) for u in range(n)}
        optimist[goal] = 0                                    # admissible, usually not consistent
        assert a_star(0, goal, lambda u: graph[u], optimist.get)[0] == plain.get(goal, INF)
```

The last lines of the test use a heuristic that is only admissible. The answer is still optimal, but for a different reason and at a price: the reweighted edges can now be negative, a popped vertex is no longer guaranteed final, and A\* may have to expand the same vertex again when a cheaper route to it shows up. The implementation above allows that (it compares against `g`, and has no permanent "closed" set). An implementation that closes vertices forever is only correct with a consistent heuristic.

### What a bad heuristic costs

A heuristic can be bad in two directions, and they cost different things.

**Too low costs time.** The weaker $h$ is, the closer A\* is to Dijkstra, and at $h = 0$ it is Dijkstra. You still get the optimal answer. A useful way to compare two heuristics: if both are consistent and $h_2(n) \ge h_1(n)$ everywhere, then $h_2$ is at least as informed, and (ties aside) A\* with $h_2$ expands no vertex that A\* with $h_1$ would skip. The ideal is $h = h^*$, which walks straight down an optimal path, but computing $h^*$ is the problem you were trying to solve.

**Too high costs correctness.** If $h$ overestimates, A\* can pop the goal through a worse route before it ever looks at the better one, because the better route passes through vertices whose inflated $f$ makes them look hopeless.

```python
greedy = a_star(ROOM_START, ROOM_GOAL, grid_moves(ROOM), manhattan_to(ROOM_GOAL, scale=2))
assert greedy[0] == 16 and len(greedy[2]) == 16               # faster, but 16 is not the optimum 14
```

Doubling the Manhattan distance makes the search charge down the corridor toward the goal and around the long way. It expands only 16 cells, and returns a path of cost 16 when 14 was possible. The first step of the optimal route moves away from the goal, and the doubled estimate makes that step look too expensive to try.

This trade is sometimes made on purpose. **Weighted A\*** uses $f = g + \varepsilon \cdot h$ with $\varepsilon > 1$ and a consistent $h$. It usually expands far fewer vertices, and the path it returns costs at most $\varepsilon$ times the optimum. Games and robots often prefer a slightly longer path now over the best path late.

```python
def test_weighted_a_star_bound():
    rng = random.Random(5)
    worse = 0
    for _ in range(300):
        rows, cols = rng.randint(2, 7), rng.randint(2, 7)
        grid = [["#" if rng.random() < 0.3 else "." for _ in range(cols)] for _ in range(rows)]
        start, goal = (rng.randrange(rows), 0), (rng.randrange(rows), cols - 1)
        grid[start[0]][start[1]] = grid[goal[0]][goal[1]] = "."
        moves = grid_moves(grid)
        best = a_star(start, goal, moves, lambda cell: 0)[0]
        assert a_star(start, goal, moves, manhattan_to(goal))[0] == best
        for scale in (2, 3):
            cost = a_star(start, goal, moves, manhattan_to(goal, scale))[0]
            assert best <= cost <= scale * best               # never worse than the stated factor
            worse += cost > best
    assert worse > 0                                          # and the loss does really happen
```

**Cost.** With a heap, A\* costs $O(\log V)$ per push and pop like Dijkstra, and its worst case is no better than Dijkstra's: $O((V + E) \log V)$ on an explicit graph. The gain is in how few vertices get expanded, which depends entirely on the heuristic. On implicit graphs (puzzle states, for instance) the limiting resource is usually memory, since every generated state is stored.

## Strongly connected components

### Mutual reachability

In an undirected graph, "connected" is simple: if you can get from $a$ to $b$ you can get back. In a directed graph you may not be able to. Two vertices are **strongly connected** when each can reach the other. A **strongly connected component** (SCC) is a maximal set of vertices that are pairwise strongly connected.

Mutual reachability is an equivalence relation (every vertex reaches itself, the definition is symmetric, and paths can be glued end to end), so the SCCs **partition** the vertices: every vertex is in exactly one. A vertex on no cycle is a component by itself.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 300 180" width="300" role="img" aria-label="A directed graph on vertices 0 to 6 whose strongly connected components are 0 1 2, then 3 4, then 5 6">
<defs><marker id="arradv2" markerUnits="userSpaceOnUse" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
<g fill="none" stroke="currentColor" stroke-width="1.5">
<rect x="8" y="18" width="100" height="144" rx="12" stroke-dasharray="4 4" opacity="0.6"/>
<rect x="153" y="118" width="114" height="44" rx="12" stroke-dasharray="4 4" opacity="0.6"/>
<rect x="168" y="23" width="114" height="44" rx="12" stroke-dasharray="4 4" opacity="0.6"/>
<path d="M40.4 80.6 L73.2 50.8" marker-end="url(#arradv2)"/>
<path d="M85.0 54.0 L85.0 124.0" marker-end="url(#arradv2)"/>
<path d="M74.6 130.6 L41.8 100.8" marker-end="url(#arradv2)"/>
<path d="M99.0 140.0 L159.0 140.0" marker-end="url(#arradv2)"/>
<path d="M189.0 144.0 L229.0 144.0" marker-end="url(#arradv2)"/>
<path d="M231.0 136.0 L191.0 136.0" marker-end="url(#arradv2)"/>
<path d="M99.0 40.7 L174.0 44.2" marker-end="url(#arradv2)"/>
<path d="M204.0 49.0 L244.0 49.0" marker-end="url(#arradv2)"/>
<path d="M246.0 41.0 L206.0 41.0" marker-end="url(#arradv2)"/>
<path d="M238.0 127.9 L198.0 58.8" marker-end="url(#arradv2)"/>
<circle cx="30" cy="90" r="14"/>
<circle cx="85" cy="40" r="14"/>
<circle cx="85" cy="140" r="14"/>
<circle cx="175" cy="140" r="14"/>
<circle cx="245" cy="140" r="14"/>
<circle cx="190" cy="45" r="14"/>
<circle cx="260" cy="45" r="14"/>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle">
<text x="30" y="94.5">0</text>
<text x="85" y="44.5">1</text>
<text x="85" y="144.5">2</text>
<text x="175" y="144.5">3</text>
<text x="245" y="144.5">4</text>
<text x="190" y="49.5">5</text>
<text x="260" y="49.5">6</text>
</g>
</svg>
</div>
<figcaption>Three strongly connected components (dashed boxes). Shrinking each box to a single node leaves the condensation: {0, 1, 2} points to {3, 4} and to {5, 6}, and {3, 4} points to {5, 6}. It has no cycle.</figcaption>
</figure>

### The condensation is a DAG

Shrink every SCC to a single node, and keep an edge between two nodes when some original edge goes from one component to the other. The result is the **condensation** (or component graph).

**The condensation has no cycle.** If components $C_1, C_2, \dots, C_k$ formed a cycle, then every vertex in $C_1$ could reach every vertex in $C_2$ and get back again around the cycle. They would be mutually reachable and so in the same component, contradicting that $C_1$ and $C_2$ are different.

This is why SCCs matter. Every directed graph is a DAG of strongly connected blobs. Inside a blob everything reaches everything. Between blobs you have a DAG, so you can [topologically sort](./graph-algorithms) it and run dynamic programming over it. "Find the SCCs, condense, then solve the DAG" turns many problems on general directed graphs into problems on DAGs: which pages can reach which, which modules form a dependency cycle that must be compiled together, which states of a program can loop forever.

```python
def condensation_edges(edges, comp):
    return {(comp[u], comp[v]) for u, v in edges if comp[u] != comp[v]}
```

Two linear-time algorithms find the components. Both are depth-first search with a clever piece of bookkeeping.

### Kosaraju's algorithm: two passes

1. Run DFS on the graph and record vertices in the order they **finish** (the order in which their calls return).
2. Reverse every edge.
3. Take vertices in **decreasing** finish order. From each one that is still unassigned, traverse the reversed graph. Everything newly reached is one SCC.

```python
def kosaraju_scc(n, edges):
    """Returns (comp, count). comp[v] is the component number of v. Components are
    numbered in topological order of the condensation: every edge has comp[u] <= comp[v]."""
    graph = [[] for _ in range(n)]
    reverse = [[] for _ in range(n)]
    for u, v in edges:
        graph[u].append(v)
        reverse[v].append(u)

    seen = [False] * n
    finish_order = []
    for s in range(n):                        # pass 1: iterative DFS recording finish order
        if seen[s]:
            continue
        seen[s] = True
        stack = [(s, 0)]
        while stack:
            u, i = stack.pop()
            if i < len(graph[u]):
                stack.append((u, i + 1))      # come back to u for its next edge
                v = graph[u][i]
                if not seen[v]:
                    seen[v] = True
                    stack.append((v, 0))
            else:
                finish_order.append(u)        # all of u's edges are done: u finishes

    comp = [-1] * n
    count = 0
    for s in reversed(finish_order):          # pass 2: reversed graph, latest finisher first
        if comp[s] != -1:
            continue
        comp[s] = count
        stack = [s]
        while stack:
            u = stack.pop()
            for v in reverse[u]:
                if comp[v] == -1:
                    comp[v] = count
                    stack.append(v)
        count += 1
    return comp, count


SCC_EDGES = [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 3), (1, 5), (5, 6), (6, 5), (4, 5)]
assert kosaraju_scc(7, SCC_EDGES) == ([0, 0, 0, 1, 1, 2, 2], 3)
assert condensation_edges(SCC_EDGES, [0, 0, 0, 1, 1, 2, 2]) == {(0, 1), (0, 2), (1, 2)}
```

### Why reversing works

Think about the condensation. A traversal started inside a **sink** component (one with no edges leaving it) cannot escape, so it visits exactly that component. If you could always start in a sink component, peel it off, and start again in a sink of what remains, you would find every SCC cleanly. The difficulty is finding a vertex in a sink component without already knowing the components.

Finish times solve the mirror image of that problem.

**Lemma.** If the condensation has an edge from component $C$ to component $C'$, then the latest finish time in $C$ is later than the latest finish time in $C'$.

*Proof.* Consider the first vertex that DFS discovers in $C \cup C'$.

- If it is some $x$ in $C$: at that moment everything in $C$ and $C'$ is undiscovered and reachable from $x$, so all of it is discovered and finished inside $x$'s call. $x$ finishes last of them all, and $x$ is in $C$.
- If it is some $y$ in $C'$: all of $C'$ finishes inside $y$'s call. Nothing in $C$ is reachable from $y$ (otherwise the condensation would have a cycle), so $C$ is still wholly undiscovered when $y$ finishes, and every vertex of $C$ finishes later.

So the vertex with the largest finish time overall lies in a component with **no incoming edge** from another component: a **source** of the condensation. (If some component pointed into it, that component would contain an even later finisher.)

Now reverse all edges. Reversal does not change the SCCs, because "each reaches the other" is symmetric. But it reverses the condensation, so sources become sinks. The latest finisher is therefore in a sink component of the reversed graph, and a traversal from it visits exactly its own component. Mark those vertices and take the latest finisher among the rest: by the same lemma it lies in a source of what remains, so in the reversed graph its traversal can only leak into already-marked components, which the code skips. Repeat.

A side effect: components come out in topological order of the condensation, sources first.

**Cost.** Two traversals: $O(V + E)$ time and $O(V + E)$ space (the reversed graph is a second copy of the edges).

### Tarjan's algorithm: one pass with low-link values

Tarjan's algorithm finds the same components in a single DFS, with no reversed graph. It numbers vertices in discovery order (`disc`) and keeps every visited vertex on an explicit **stack** until its component is complete.

The key quantity is the **low-link** value:

> `low[u]` is the smallest discovery number among `u` itself and the vertices reachable from `u`'s DFS subtree by one edge that lands on a vertex **still on the stack**.

Intuitively, `low[u]` answers "how far back up toward the start of the search can my subtree climb?". If the subtree of `u` can climb to something discovered before `u`, then `u` lies on a cycle with an earlier vertex and is not the first-discovered vertex of its component. If it cannot (`low[u] == disc[u]`), then `u` is the **root** of a component: the first vertex of that component that the search met. At that moment, the component is exactly `u` and everything above it on the stack.

```python
def tarjan_scc(n, edges):
    """Returns (comp, count). Components are numbered in the order they are completed,
    which is reverse topological order of the condensation: every edge has comp[u] >= comp[v]."""
    graph = [[] for _ in range(n)]
    for u, v in edges:
        graph[u].append(v)
    disc = [-1] * n
    low = [0] * n
    on_stack = [False] * n
    stack = []
    comp = [-1] * n
    clock = 0
    count = 0

    def visit(u):
        nonlocal clock, count
        disc[u] = low[u] = clock
        clock += 1
        stack.append(u)
        on_stack[u] = True
        for v in graph[u]:
            if disc[v] == -1:                 # tree edge: explore, then inherit what v can reach
                visit(v)
                low[u] = min(low[u], low[v])
            elif on_stack[v]:                 # edge to a vertex whose component is still open
                low[u] = min(low[u], disc[v])
        if low[u] == disc[u]:                 # u is the root of a component: pop it off
            while True:
                v = stack.pop()
                on_stack[v] = False
                comp[v] = count
                if v == u:
                    break
            count += 1

    for s in range(n):
        if disc[s] == -1:
            visit(s)
    return comp, count


assert tarjan_scc(7, SCC_EDGES) == ([2, 2, 2, 1, 1, 0, 0], 3)
```

On the figure's graph, starting at 0, the search goes 0, 1, 2, 3, 4, 5, 6. Vertex 6 has an edge back to 5, so `low[6] = disc[5]`. Back at 5, `low[5] == disc[5]`: pop 6 and 5 as the first component. Vertex 4 has an edge to 3 (on the stack), so `low[4] = disc[3]`, and 3 becomes a root: pop 4 and 3. Vertex 2 has an edge to 0, so `low[2] = 0`, which flows up to 1 and 0, and 0 is the last root. The edge from 1 to 5 is ignored: 5 has already left the stack.

### The stack invariant

Why is it right to use only edges into vertices on the stack, and to pop everything above the root? Because of this invariant:

> The stack holds exactly the visited vertices whose component is not finished yet, in discovery order. Every vertex on the stack can reach the vertex currently being explored.

*Why it holds.* Argue by induction, assuming every component popped so far was correct. A vertex leaves the stack only when the root of its component finishes. So if $v$ is on the stack, its root $r$ (the first-discovered vertex of its component) was visited before $v$ and has not finished, which means $r$ is on the current DFS path, an ancestor of the current vertex $u$. Then $v$ reaches $r$ (same component), and $r$ reaches $u$ (tree edges). So $v$ reaches $u$.

Now look at the two kinds of non-tree edge $u \to v$:

- **$v$ is on the stack.** By the invariant $v$ reaches $u$, and $u$ reaches $v$ by the edge. So they are in the same component, and $u$'s subtree really can climb to `disc[v]`. Updating `low[u]` is justified.
- **$v$ was visited and is off the stack.** Its component is complete. If $v$ could reach $u$, the two would be mutually reachable and $u$ would have been in that finished component. So $v$ cannot reach $u$: the edge leads out of $u$'s component and says nothing about cycles through $u$. Ignoring it is justified. This is the check people leave out, and without it separate components get merged.

When `low[u] == disc[u]`, nothing in $u$'s subtree climbs above $u$, so no vertex above $u$ on the stack shares a component with anything below $u$. Everything above $u$ on the stack is in $u$'s subtree, has not been claimed by a deeper root, and reaches $u$ by the invariant, while $u$ reaches it by tree edges. That block is $u$'s component.

Components complete deepest-first, so Tarjan emits them in **reverse** topological order of the condensation (sinks first), the opposite of Kosaraju.

**Cost.** $O(V + E)$ time, $O(V)$ extra space, one pass. The version above is recursive, so on a path-shaped graph with 100,000 vertices it will exceed Python's default recursion limit. Either raise the limit or convert to an explicit stack as in the Kosaraju code.

```python
def brute_force_same_component(n, edges):
    """reach[u][v] by transitive closure; same component iff each reaches the other."""
    reach = [[u == v for v in range(n)] for u in range(n)]
    for u, v in edges:
        reach[u][v] = True
    for k in range(n):
        for i in range(n):
            for j in range(n):
                if reach[i][k] and reach[k][j]:
                    reach[i][j] = True
    return [[reach[u][v] and reach[v][u] for v in range(n)] for u in range(n)]


def test_scc_against_brute_force():
    rng = random.Random(6)
    for _ in range(300):
        n = rng.randint(1, 9)
        edges = [(rng.randrange(n), rng.randrange(n)) for _ in range(rng.randint(0, 16))]
        same = brute_force_same_component(n, edges)
        k_comp, k_count = kosaraju_scc(n, edges)
        t_comp, t_count = tarjan_scc(n, edges)
        assert k_count == t_count == len(set(k_comp))
        for u in range(n):
            for v in range(n):
                assert (k_comp[u] == k_comp[v]) == (t_comp[u] == t_comp[v]) == same[u][v]
        assert all(k_comp[u] <= k_comp[v] for u, v in edges)          # topological numbering
        assert all(t_comp[u] >= t_comp[v] for u, v in edges)          # reverse topological
        assert all(a < b for a, b in condensation_edges(edges, k_comp))   # so the condensation is a DAG
```

### An application: 2-SAT

A **2-SAT** instance is a list of clauses, each an OR of two literals, such as $(x_1 \lor \lnot x_2)$. Find true/false values that satisfy every clause, or report that none exist. With three literals per clause the problem is [NP-complete](./np-hard). With two it is solved in linear time by SCCs.

The trick is that a clause $(a \lor b)$ is equivalent to two **implications**: "if $a$ is false then $b$ must be true", and "if $b$ is false then $a$ must be true". Build a graph with two vertices per variable, one for $x$ and one for $\lnot x$, and add the edges $\lnot a \to b$ and $\lnot b \to a$ for every clause. A path in this graph is a chain of forced consequences.

- If $x$ and $\lnot x$ are in the **same SCC**, each forces the other, so $x$ can be neither true nor false: unsatisfiable.
- Otherwise a solution exists: set $x$ to true exactly when the component of $x$ comes **later** in topological order than the component of $\lnot x$. Choosing the later one means you never set a literal true and then follow an implication into a literal you set false.

Tarjan numbers components in reverse topological order, so "later" means a **smaller** component number.

```python
def solve_2sat(num_vars, clauses):
    """Each clause is ((i, want_i), (j, want_j)): variable i equals want_i OR variable j equals want_j.
    Returns a list of booleans, or None if unsatisfiable."""
    def node(var, value):
        return 2 * var + (0 if value else 1)  # 2i is "x_i is true", 2i + 1 is "x_i is false"

    edges = []
    for (i, want_i), (j, want_j) in clauses:
        edges.append((node(i, not want_i), node(j, want_j)))      # not a  ->  b
        edges.append((node(j, not want_j), node(i, want_i)))      # not b  ->  a
    comp, _ = tarjan_scc(2 * num_vars, edges)
    if any(comp[2 * i] == comp[2 * i + 1] for i in range(num_vars)):
        return None
    return [comp[2 * i] < comp[2 * i + 1] for i in range(num_vars)]


def test_2sat_against_brute_force():
    rng = random.Random(7)
    satisfiable = 0
    for _ in range(300):
        num_vars = rng.randint(1, 5)
        clauses = [((rng.randrange(num_vars), rng.random() < 0.5), (rng.randrange(num_vars), rng.random() < 0.5))
                   for _ in range(rng.randint(1, 10))]

        def satisfied(values):
            return all(values[i] == wi or values[j] == wj for (i, wi), (j, wj) in clauses)

        exists = any(satisfied(values) for values in itertools.product([False, True], repeat=num_vars))
        answer = solve_2sat(num_vars, clauses)
        assert (answer is not None) == exists
        if answer is not None:
            satisfiable += 1
            assert satisfied(answer)
    assert 30 < satisfiable < 270
```

## Bridges and articulation points

Back to **undirected** graphs. A network is connected, and you want to know its single points of failure:

- A **bridge** is an edge whose removal disconnects the graph (increases the number of connected components).
- An **articulation point** (or **cut vertex**) is a vertex whose removal, along with its edges, disconnects the graph.

The brute-force method removes each edge or vertex in turn and recounts components, for $O(E \cdot (V + E))$. One DFS does it in $O(V + E)$.

### The DFS tree of an undirected graph

Run DFS and call the edges along which it discovers new vertices **tree edges**. They form a spanning tree of each component. Every other edge is a **back edge**, and in an undirected graph a back edge always joins a vertex to one of its **ancestors** in the DFS tree. It can never join two different branches: if $u$ and $v$ are adjacent and $u$ is discovered first, then $v$ is undiscovered and adjacent while $u$'s call is running, so $v$ ends up inside $u$'s subtree.

So the picture is a tree plus some extra edges that jump from a vertex straight up to an ancestor. Each such jump is an alternative route that bypasses the tree edges beneath it. A tree edge is a bridge exactly when no jump bypasses it.

Record two numbers per vertex:

- `disc[u]`: the time `u` was discovered (0, 1, 2, ...).
- `low[u]`: the smallest `disc` value reachable from `u` by going **down** tree edges any number of times and then **up** at most one back edge.

`low[u]` is the highest point in the tree (earliest discovery) that the subtree of `u` can reach without using the tree edge to `u`'s parent. It is computed on the way back up: `low[u]` is the minimum of `disc[u]`, the `disc` of every back-edge neighbor, and the `low` of every child.

### The exact conditions

Let $v$ be a child of $u$ in the DFS tree.

> **Bridge.** The tree edge $u - v$ is a bridge exactly when `low[v] > disc[u]`.

`low[v] > disc[u]` says nothing in $v$'s subtree has an edge to $u$ or to anything above $u$. The subtree's only link to the rest of the graph is the tree edge itself, so cutting it isolates the subtree. Conversely, if `low[v] <= disc[u]`, some back edge from the subtree lands on $u$ or higher, and together with the tree path it forms a cycle through $u - v$, so the edge is not critical. Back edges are never bridges: each lies on a cycle with tree edges.

> **Articulation point, non-root.** A non-root vertex $u$ is an articulation point exactly when it has a child $v$ with `low[v] >= disc[u]`.

Now the subtree is allowed to reach $u$ itself, since $u$ is the thing being removed. `low[v] >= disc[u]` says the subtree cannot get **strictly above** $u$. Delete $u$ and that subtree is cut off from $u$'s parent, which exists because $u$ is not the root.

> **Articulation point, root.** The root of the DFS tree is an articulation point exactly when it has **two or more children** in the DFS tree.

The root needs its own rule because the inequality is always true for it: nothing has a smaller `disc` than the root, so every child satisfies `low[v] >= disc[root]`, yet a root with one child is not a cut vertex (removing it leaves the child's subtree intact and nothing else). With two or more children it is one: there are no edges between different branches, so the children's subtrees can only communicate through the root. Note that the count is of DFS **children**, not neighbors. A root in a triangle has two neighbors but one child.

The only difference between the two inequalities is `>` versus `>=`, and it is exactly the difference between removing an edge and removing a vertex.

```python
def bridges_and_articulation_points(n, edges):
    """Undirected graph, edges as (u, v) pairs; parallel edges allowed.
    Returns (bridges, articulation points, disc, low)."""
    graph = [[] for _ in range(n)]
    for i, (u, v) in enumerate(edges):
        graph[u].append((v, i))
        graph[v].append((u, i))
    disc = [-1] * n
    low = [0] * n
    bridges = []
    cut_vertices = set()
    clock = 0

    def visit(u, parent_edge):
        nonlocal clock
        disc[u] = low[u] = clock
        clock += 1
        children = 0
        for v, i in graph[u]:
            if i == parent_edge:
                continue                      # do not go straight back along the edge we came by
            if disc[v] != -1:
                low[u] = min(low[u], disc[v])         # back edge: one jump up
            else:
                children += 1
                visit(v, i)
                low[u] = min(low[u], low[v])          # whatever the child's subtree can reach
                if low[v] > disc[u]:
                    bridges.append(edges[i])
                if parent_edge is not None and low[v] >= disc[u]:
                    cut_vertices.add(u)
        if parent_edge is None and children >= 2:     # the root rule
            cut_vertices.add(u)

    for s in range(n):
        if disc[s] == -1:
            visit(s, None)
    return bridges, cut_vertices, disc, low
```

### Worked example

Two triangles joined by an edge, with one extra vertex hanging off.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 340 160" width="340" role="img" aria-label="An undirected graph: triangle 0 1 2, edge 1 3, triangle 3 4 5, edge 5 6. Each vertex is labeled with discovery time and low value">
<g fill="none" stroke="currentColor" stroke-width="1.5">
<path d="M41.9 47.3 L83.1 72.7"/>
<path d="M83.1 87.3 L41.9 112.7"/>
<path d="M30.0 106.0 L30.0 54.0"/>
<path d="M109.0 80.0 L151.0 80.0" stroke-width="3"/>
<path d="M176.9 72.7 L218.1 47.3"/>
<path d="M230.0 54.0 L230.0 106.0"/>
<path d="M218.1 112.7 L176.9 87.3"/>
<path d="M244.0 120.0 L296.0 120.0" stroke-width="3"/>
<circle cx="30" cy="40" r="14"/>
<circle cx="30" cy="120" r="14"/>
<circle cx="95" cy="80" r="14"/>
<circle cx="165" cy="80" r="14"/>
<circle cx="230" cy="40" r="14"/>
<circle cx="230" cy="120" r="14"/>
<circle cx="310" cy="120" r="14"/>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle">
<text x="30" y="44.5">0</text>
<text x="30" y="124.5">2</text>
<text x="95" y="84.5">1</text>
<text x="165" y="84.5">3</text>
<text x="230" y="44.5">4</text>
<text x="230" y="124.5">5</text>
<text x="310" y="124.5">6</text>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" opacity="0.85">
<text x="30" y="17">0/0</text>
<text x="30" y="150">2/0</text>
<text x="95" y="56">1/0</text>
<text x="165" y="56">3/3</text>
<text x="230" y="17">4/3</text>
<text x="230" y="150">5/3</text>
<text x="310" y="150">6/6</text>
</g>
</svg>
</div>
<figcaption>Each vertex is labeled <code>disc/low</code> for a DFS started at 0. The bold edges 1-3 and 5-6 are bridges. Vertices 1, 3 and 5 are articulation points.</figcaption>
</figure>

```python
TWO_TRIANGLES = [(0, 1), (1, 2), (2, 0), (1, 3), (3, 4), (4, 5), (5, 3), (5, 6)]
tt_bridges, tt_cuts, tt_disc, tt_low = bridges_and_articulation_points(7, TWO_TRIANGLES)
assert tt_disc == [0, 1, 2, 3, 4, 5, 6]
assert tt_low == [0, 0, 0, 3, 3, 3, 6]
assert sorted(tt_bridges) == [(1, 3), (5, 6)]
assert tt_cuts == {1, 3, 5}
```

DFS from 0 visits 0, 1, 2. Vertex 2 has a back edge to 0, so `low[2] = 0`, and that flows up to `low[1] = 0`. Then from 1 the search continues to 3, 4, 5. Vertex 5 has a back edge to 3, so `low[5] = 3`, then goes on to 6, a dead end with `low[6] = 6`. Returning: `low[4] = 3`, `low[3] = 3`.

| Tree edge $u - v$ | `disc[u]`, `low[v]` | Bridge? | Makes $u$ a cut vertex? |
|---|---|---|---|
| 0 - 1 | 0, 0 | no ($0 > 0$ fails) | no: 0 is the root and has one child |
| 1 - 2 | 1, 0 | no | no ($0 \ge 1$ fails) |
| 1 - 3 | 1, 3 | yes ($3 > 1$) | yes ($3 \ge 1$) |
| 3 - 4 | 3, 3 | no ($3 > 3$ fails) | yes ($3 \ge 3$) |
| 4 - 5 | 4, 3 | no | no ($3 \ge 4$ fails) |
| 5 - 6 | 5, 6 | yes ($6 > 5$) | yes ($6 \ge 5$) |

The row for 3 - 4 shows the two conditions separating. The subtree under 4 can climb back to 3 through the triangle, so the edge 3 - 4 is not a bridge. But it cannot climb above 3, so removing vertex 3 strands it.

To see the root rule, start a DFS in the middle of a path. The code starts at vertex 0, so number the middle vertex 0:

```python
assert bridges_and_articulation_points(3, [(0, 1), (0, 2)])[1] == {0}     # path 1 - 0 - 2: the root has two children
assert bridges_and_articulation_points(3, [(0, 1), (1, 2), (2, 0)])[1] == set()   # a triangle has none
assert bridges_and_articulation_points(2, [(0, 1), (0, 1)])[0] == []      # a doubled edge is not a bridge
```

The last line is why the code skips the parent by **edge id** and not by vertex. With two parallel edges between 0 and 1, the second one is a perfectly good back edge. Code that says "skip the neighbor equal to my parent" would ignore it and wrongly report a bridge.

```python
def count_components(n, edges, removed_vertex=None):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        if removed_vertex not in (u, v):
            parent[find(u)] = find(v)
    return len({find(v) for v in range(n) if v != removed_vertex})


def test_bridges_and_articulation_points_against_brute_force():
    rng = random.Random(8)
    for _ in range(300):
        n = rng.randint(1, 8)
        edges = [(rng.randrange(n), rng.randrange(n)) for _ in range(rng.randint(0, 12))]
        bridges, cuts, _, _ = bridges_and_articulation_points(n, edges)
        base = count_components(n, edges)
        want_bridges = [e for i, e in enumerate(edges) if count_components(n, edges[:i] + edges[i + 1:]) > base]
        want_cuts = {v for v in range(n) if count_components(n, edges, removed_vertex=v) > base}
        assert sorted(bridges) == sorted(want_bridges)
        assert cuts == want_cuts
```

**Cost.** One DFS: $O(V + E)$ time, $O(V)$ extra space. The recursion-depth warning from Tarjan's algorithm applies here too. This is the whole solution to [1192. Critical Connections in a Network](https://leetcode.com/problems/critical-connections-in-a-network/). The two algorithms are close relatives: Tarjan's SCC algorithm is the same `disc` and `low` bookkeeping adapted to directed graphs, where the stack is needed because non-tree edges are no longer guaranteed to point at ancestors.

## Maximum flow and minimum cut

### Flow networks

A **flow network** is a directed graph in which every edge has a **capacity**, with two special vertices: a **source** $s$ and a **sink** $t$. Think of pipes with maximum rates, roads with lanes, or network links with bandwidth. A **flow** assigns each edge a number $f(u, v)$ obeying two rules:

- **Capacity:** $0 \le f(u, v) \le c(u, v)$ on every edge.
- **Conservation:** at every vertex other than $s$ and $t$, the total flow in equals the total flow out. Nothing leaks and nothing is stored.

The **value** of a flow is the net amount leaving $s$, which by conservation is the net amount arriving at $t$. The **maximum flow problem** asks for a flow of the largest value. [The algorithms course notes](../coursework/cs-6363-algorithms) introduce the same definitions with a dictionary-based implementation. This section goes further into why the algorithms work and how fast they are.

### Why greedy fails, and the residual graph

The obvious approach: find any path from $s$ to $t$ with spare capacity, push as much as fits, repeat until no such path exists. It can get stuck below the optimum.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 360 170" width="360" role="img" aria-label="Left: a network where one unit of flow follows s, a, b, t. Right: its residual graph, in which s, b, a, t is an augmenting path that uses the backward edge from b to a">
<defs><marker id="arradv4" markerUnits="userSpaceOnUse" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
<g fill="none" stroke="currentColor" stroke-width="1.5">
<path d="M30.7 67.6 L72.7 38.5" marker-end="url(#arradv4)" stroke-width="3"/>
<path d="M30.7 82.4 L72.7 111.5" marker-end="url(#arradv4)"/>
<path d="M85.0 43.0 L85.0 105.0" marker-end="url(#arradv4)" stroke-width="3"/>
<path d="M95.7 37.4 L137.7 66.5" marker-end="url(#arradv4)"/>
<path d="M95.7 112.6 L137.7 83.5" marker-end="url(#arradv4)" stroke-width="3"/>
<path d="M264.3 37.4 L222.3 66.5" marker-end="url(#arradv4)" stroke-dasharray="5 4"/>
<path d="M220.7 82.4 L262.7 111.5" marker-end="url(#arradv4)" stroke-width="3"/>
<path d="M275.0 107.0 L275.0 45.0" marker-end="url(#arradv4)" stroke-width="3" stroke-dasharray="5 4"/>
<path d="M285.7 37.4 L327.7 66.5" marker-end="url(#arradv4)" stroke-width="3"/>
<path d="M329.3 82.4 L287.3 111.5" marker-end="url(#arradv4)" stroke-dasharray="5 4"/>
<circle cx="20" cy="75" r="13"/>
<circle cx="85" cy="30" r="13"/>
<circle cx="85" cy="120" r="13"/>
<circle cx="150" cy="75" r="13"/>
<circle cx="210" cy="75" r="13"/>
<circle cx="275" cy="30" r="13"/>
<circle cx="275" cy="120" r="13"/>
<circle cx="340" cy="75" r="13"/>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle">
<text x="20" y="79.5">s</text>
<text x="85" y="34.5">a</text>
<text x="85" y="124.5">b</text>
<text x="150" y="79.5">t</text>
<text x="210" y="79.5">s</text>
<text x="275" y="34.5">a</text>
<text x="275" y="124.5">b</text>
<text x="340" y="79.5">t</text>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" opacity="0.85">
<text x="85" y="163">flow after one path</text>
<text x="275" y="163">residual graph</text>
</g>
</svg>
</div>
<figcaption>Every capacity is 1. Left: a first path s, a, b, t (bold) carries one unit and blocks both remaining routes. Right: the residual graph. Dashed edges are backward edges that undo flow. The bold path s, b, a, t uses the backward edge from b to a, cancelling the unit on a to b and raising the total to 2.</figcaption>
</figure>

In the left panel, the first path took the diagonal edge from $a$ to $b$. Now both remaining routes are blocked: $s \to a$ is full and so is $b \to t$. The flow has value 1, but 2 is clearly possible (send one unit along the top and one along the bottom). The greedy choice was a mistake, and plain greedy has no way to take it back.

The **residual graph** gives it one. For the current flow, it contains, for every original edge $u \to v$ with capacity $c$ and flow $f$:

- a **forward** edge $u \to v$ with residual capacity $c - f$: how much more could be sent;
- a **backward** edge $v \to u$ with residual capacity $f$: how much of the current flow could be **cancelled**.

Edges with residual capacity 0 are treated as absent. An **augmenting path** is any path from $s$ to $t$ in the residual graph. Pushing $\delta$ units along it means adding $\delta$ to the flow on its forward edges and subtracting $\delta$ on its backward edges, where $\delta$ is the path's **bottleneck**, the smallest residual capacity on it.

Pushing along a backward edge $b \to a$ does not send anything physically backward. It is a rerouting. In the right panel, the augmenting path $s, b, a, t$ says: "the unit that currently goes $a \to b \to t$ should go $a \to t$ instead, which frees up $b \to t$ for a new unit arriving from $s \to b$." The result is still a valid flow. Capacity holds because no edge goes above $c$ or below 0, and conservation holds at each inner vertex of the path because the change coming in equals the change going out.

### Ford-Fulkerson and Edmonds-Karp

The **Ford-Fulkerson method** is: start with zero flow, and while an augmenting path exists, push its bottleneck along it. It is called a method because it does not say **which** path to pick.

A compact way to store the residual graph is to add edges in pairs. Edge number `i` and edge number `i ^ 1` (flip the last bit, so 0 and 1, 2 and 3, and so on) are a forward edge and its backward partner. Pushing flow subtracts from one and adds to the other.

```python
class FlowNetwork:
    """Residual graph in flat arrays. Edges i and i ^ 1 are a forward/backward pair."""

    def __init__(self, n):
        self.n = n
        self.head = []                        # head[i]: the vertex edge i points to
        self.residual = []                    # residual[i]: capacity still available on edge i
        self.out = [[] for _ in range(n)]     # out[u]: ids of the edges leaving u

    def add_edge(self, u, v, capacity):
        self.out[u].append(len(self.head))
        self.head.append(v)
        self.residual.append(capacity)        # forward edge: all of its capacity is free
        self.out[v].append(len(self.head))
        self.head.append(u)
        self.residual.append(0)               # backward edge: nothing to cancel yet

    def push(self, edge_ids):
        bottleneck = min(self.residual[i] for i in edge_ids)
        for i in edge_ids:
            self.residual[i] -= bottleneck
            self.residual[i ^ 1] += bottleneck
        return bottleneck

    def flow_on(self, k):
        """Current flow on the k-th edge that was added."""
        return self.residual[2 * k + 1]


def shortest_augmenting_path(net, s, t):
    """BFS in the residual graph. Returns the edge ids of a fewest-edges path, or None."""
    via = [-1] * net.n                        # via[v]: the edge used to reach v
    seen = [False] * net.n
    seen[s] = True
    queue = deque([s])
    while queue:
        u = queue.popleft()
        for i in net.out[u]:
            v = net.head[i]
            if net.residual[i] > 0 and not seen[v]:
                seen[v] = True
                via[v] = i
                queue.append(v)
    if not seen[t]:
        return None
    path = []
    v = t
    while v != s:
        path.append(via[v])
        v = net.head[via[v] ^ 1]              # the tail of an edge is the head of its partner
    return path[::-1]


def edmonds_karp(net, s, t):
    """Returns (max flow value, list of augmenting path lengths). Leaves net holding the final residual graph."""
    total = 0
    lengths = []
    while True:
        path = shortest_augmenting_path(net, s, t)
        if path is None:
            return total, lengths
        total += net.push(path)
        lengths.append(len(path))
```

**Edmonds-Karp** is Ford-Fulkerson with one rule: always augment along a path with the **fewest edges**, found by BFS. Here it is repairing the greedy mistake from the figure ($s, a, b, t$ are vertices 0, 1, 2, 3):

```python
def path_edges(net, vertices):
    """Edge ids of the residual path that visits the given vertices in order."""
    return [next(i for i in net.out[u] if net.head[i] == v and net.residual[i] > 0)
            for u, v in zip(vertices, vertices[1:])]


def diamond(capacity_outer, capacity_middle):
    net = FlowNetwork(4)
    for u, v, c in [(0, 1, capacity_outer), (0, 2, capacity_outer), (1, 2, capacity_middle),
                    (1, 3, capacity_outer), (2, 3, capacity_outer)]:
        net.add_edge(u, v, c)
    return net


net = diamond(1, 1)
assert net.push(path_edges(net, [0, 1, 2, 3])) == 1           # the greedy mistake: s, a, b, t
assert net.flow_on(2) == 1                                    # the middle edge a -> b carries a unit
assert edmonds_karp(net, 0, 3) == (1, [3])                    # one more unit, along s, b, a, t
assert net.flow_on(2) == 0                                    # and the middle edge is empty again
assert [net.flow_on(k) for k in range(5)] == [1, 1, 0, 1, 1]
```

### Why the choice of path matters

With integer capacities, every augmentation raises the value by at least 1, so Ford-Fulkerson with any path choice stops after at most $\lvert f^* \rvert$ augmentations, where $\lvert f^* \rvert$ is the maximum flow value. Each one costs $O(E)$ to find, giving $O(E \cdot \lvert f^* \rvert)$. That bound depends on the **numbers** in the input, not only on its size, and it can really be that bad. Take the diamond with outer capacities 100 and middle capacity 1. An unlucky choice alternates between the two paths that cross the middle edge, each time pushing 1 and flipping that edge:

```python
net = diamond(100, 1)
pushes = 0
while True:
    zigzag = [0, 1, 2, 3] if pushes % 2 == 0 else [0, 2, 1, 3]
    try:
        net.push(path_edges(net, zigzag))
    except StopIteration:                     # that path no longer exists in the residual graph
        break
    pushes += 1
assert pushes == 200                          # one unit per augmentation

assert edmonds_karp(diamond(100, 1), 0, 3) == (200, [2, 2])   # shortest paths first: two augmentations
```

Replace 100 by a billion and the unlucky version takes two billion steps on a four-vertex graph. With irrational capacities, badly chosen paths can even go on forever without reaching the maximum. Shortest-first avoids all of this.

### Why Edmonds-Karp is O(VE²)

The claim: Edmonds-Karp performs $O(V \cdot E)$ augmentations no matter what the capacities are. Each is one BFS, $O(E)$, for a total of $O(V \cdot E^2)$.

Let $d(v)$ be the number of edges on a shortest path from $s$ to $v$ in the current residual graph.

**Step 1: distances never decrease.** An augmentation changes the residual graph in two ways. It may delete edges (those that became saturated), and deleting edges cannot shorten any path. It may also create edges: the partner $v \to u$ of each path edge $u \to v$. But the path was a shortest path, so $d(v) = d(u) + 1$, and the new edge goes from level $d(u) + 1$ **back** to level $d(u)$. A shortcut would have to jump forward by two or more levels. A backward-pointing edge is no help.

To make this airtight, suppose some distances did decrease, and among the affected vertices pick $v$ with the smallest **new** distance $d'(v)$. Let $u$ come just before $v$ on a new shortest path, so $d'(u) = d'(v) - 1$, and $u$ is unaffected: $d'(u) \ge d(u)$. If $u \to v$ was already a residual edge before, then $d(v) \le d(u) + 1 \le d'(u) + 1 = d'(v)$, contradicting that $v$ got closer. If $u \to v$ is new, the augmenting path used $v \to u$, so $d(u) = d(v) + 1$, giving $d(v) = d(u) - 1 \le d'(u) - 1 = d'(v) - 2$, a contradiction again.

**Step 2: each edge is the bottleneck only $V/2$ times.** Call a residual edge **critical** in an augmentation if it is a bottleneck of the path, so it is saturated and disappears. Say $u \to v$ is critical at a moment when $d(u) = k$, so $d(v) = k + 1$. For $u \to v$ to reappear, flow must later be pushed along its partner $v \to u$, on some shortest path, which requires $d(u) = d(v) + 1$ at that time. Since distances never decrease, $d(v) \ge k + 1$ then, so $d(u) \ge k + 2$. Between two times that the same edge is critical, the distance of $u$ grows by at least 2. Distances are below $V$ (or infinite, in which case the edge is never used again), so each edge is critical at most about $V / 2$ times.

**Step 3: count.** There are $2E$ residual edges, each critical $O(V)$ times, and every augmentation has at least one critical edge. So there are $O(V \cdot E)$ augmentations.

A consequence the tests below check directly: the lengths of successive augmenting paths never decrease.

Space is $O(V + E)$.

### Cuts, and the max-flow min-cut theorem

An **$s$-$t$ cut** splits the vertices into a set $S$ containing $s$ and the rest, $T$, containing $t$. Its **capacity** is the total capacity of the edges going from $S$ to $T$. Edges from $T$ back to $S$ do not count.

Every unit of flow starts in $S$ and ends in $T$, so it must cross the boundary. That gives **weak duality**:

> For any flow and any cut, the flow's value is at most the cut's capacity.

More precisely, adding the conservation equations over all vertices of $S$ shows that the value equals (flow on edges from $S$ to $T$) minus (flow on edges from $T$ to $S$). The first term is at most the cut's capacity and the second is at least zero.

So every cut is an upper bound on every flow. The theorem says the best bound is achieved:

> **Max-flow min-cut theorem.** The maximum value of a flow equals the minimum capacity of an $s$-$t$ cut.

**Proof sketch.** Show that these three statements about a flow $f$ are equivalent:

1. $f$ is a maximum flow.
2. The residual graph of $f$ has no augmenting path.
3. The value of $f$ equals the capacity of some cut.

(1) implies (2): if there were an augmenting path, pushing along it would give a larger flow.

(2) implies (3): let $S$ be the set of vertices reachable from $s$ in the residual graph. By assumption $t$ is not in it, so this is a cut. Take an original edge $u \to v$ from $S$ to $T$. Its forward residual edge must be absent, or $v$ would be reachable, so the edge is **full**: $f = c$. Take an original edge $v \to u$ from $T$ to $S$. Its backward residual edge $u \to v$ must be absent, so the edge is **empty**: $f = 0$. Plug both into the formula above: the value is (all of the capacity from $S$ to $T$) minus zero, which is the capacity of this cut.

(3) implies (1): by weak duality no flow can exceed any cut's capacity, so a flow that equals one is maximum. For the same reason that cut is minimum.

Any Ford-Fulkerson run that terminates therefore ends with a maximum flow, and with a certificate that it is one: a cut of the same size. That is a rare and valuable thing in an optimization problem. You do not have to trust the algorithm, because the cut proves that nothing better exists.

When all capacities are integers, every bottleneck is an integer, so the algorithm ends with an **integer** flow on every edge. This integrality property is what makes flow useful for discrete problems such as matching.

Balanced cuts, unlike minimum cuts, are NP-hard, and are relaxed to an eigenvector problem in [Spectral graph theory](../math/spectral-graph-theory#the-fiedler-vector-and-graph-partitioning).

### Reading the minimum cut off the residual graph

The proof is constructive. After the algorithm finishes, traverse the residual graph from $s$ once more. The reached vertices are the source side $S$, and the minimum cut consists of the original edges that leave $S$.

```python
def min_cut(net, s):
    """After a max flow has been computed: (source side, ids of the original edges crossing the cut)."""
    side = {s}
    stack = [s]
    while stack:
        u = stack.pop()
        for i in net.out[u]:
            if net.residual[i] > 0 and net.head[i] not in side:
                side.add(net.head[i])
                stack.append(net.head[i])
    crossing = [k for k in range(len(net.head) // 2)
                if net.head[2 * k + 1] in side and net.head[2 * k] not in side]
    return side, crossing


PIPES = [(0, 1, 9), (0, 2, 8), (1, 2, 2), (1, 3, 4), (2, 4, 5), (3, 4, 3), (3, 5, 10), (4, 5, 10)]
pipes = FlowNetwork(6)
for u, v, c in PIPES:
    pipes.add_edge(u, v, c)
assert edmonds_karp(pipes, 0, 5)[0] == 9
pipes_side, pipes_cut = min_cut(pipes, 0)
assert pipes_side == {0, 1, 2}
assert [PIPES[k] for k in pipes_cut] == [(1, 3, 4), (2, 4, 5)]            # capacities 4 + 5 = 9
```

The source can send $9 + 8 = 17$ and the sink can absorb 20, but the two edges $1 \to 3$ and $2 \to 4$ in the middle carry at most 9 between them, and they are the bottleneck. The minimum cut is exactly "the set of edges to widen if you want more throughput", and equally "the cheapest set of edges to destroy to separate $s$ from $t$".

The test checks the theorem itself: the algorithm's value against the smallest cut found by trying every subset.

```python
def test_max_flow_equals_brute_force_min_cut():
    rng = random.Random(9)
    for _ in range(200):
        n = rng.randint(2, 7)
        edge_list = [(rng.randrange(n), rng.randrange(n), rng.randint(0, 6)) for _ in range(rng.randint(0, 14))]
        edge_list = [(u, v, c) for u, v, c in edge_list if u != v]
        s, t = 0, n - 1
        net = FlowNetwork(n)
        for u, v, c in edge_list:
            net.add_edge(u, v, c)
        value, lengths = edmonds_karp(net, s, t)

        def capacity_of(side):
            return sum(c for u, v, c in edge_list if u in side and v not in side)

        inner = list(range(1, n - 1))
        smallest = min(capacity_of({s, *subset})
                       for size in range(len(inner) + 1)
                       for subset in itertools.combinations(inner, size))
        assert value == smallest                                          # max flow = min cut

        flows = [net.flow_on(k) for k in range(len(edge_list))]
        assert all(0 <= f <= c for f, (_, _, c) in zip(flows, edge_list))             # capacity
        for x in range(n):
            net_out = sum(f for f, (u, _, _) in zip(flows, edge_list) if u == x) \
                    - sum(f for f, (_, v, _) in zip(flows, edge_list) if v == x)
            assert net_out == (value if x == s else -value if x == t else 0)          # conservation

        side, crossing = min_cut(net, s)
        assert t not in side and capacity_of(side) == value               # the cut read off the residual graph
        assert all(flows[k] == edge_list[k][2] for k in crossing)         # every crossing edge is full
        assert lengths == sorted(lengths)                                 # distances never decrease
        assert len(lengths) <= n * max(1, len(edge_list))                 # O(VE) augmentations
```

### Dinic's algorithm

Edmonds-Karp runs a whole BFS to find one path, then throws the BFS away. **Dinic's algorithm** reuses it. Each **phase** runs one BFS from $s$ to label every vertex with its level, keeps only residual edges that go from a level to the next (the **level graph**, which contains every shortest augmenting path), and then uses DFS to push flow along many of those paths until none is left, which is called a **blocking flow**. A per-vertex "current edge" pointer makes sure a dead-end edge is never tried twice within a phase. After a phase the shortest augmenting path is strictly longer than before, so there are at most $V - 1$ phases, and each costs $O(V \cdot E)$, for $O(V^2 \cdot E)$ overall. In practice it is far faster than that bound suggests, and on networks where every capacity is 1 it is provably better: $O(E \sqrt{V})$ for the networks that arise from bipartite matching. Dinic is the usual default when Edmonds-Karp is too slow.

## Bipartite matching

A graph is **bipartite** when its vertices split into a left side and a right side with every edge going across ([two-coloring](./graph-traversal) tests for this). Workers and jobs, students and project slots, rows and columns. A **matching** is a set of edges that share no endpoints: each worker gets at most one job and each job at most one worker. A **maximum matching** has as many edges as possible.

Matching predictions to ground-truth boxes is how DETR trains an object detector; see [DETR and set prediction](../computer-vision/cnns-detection-and-segmentation#detr-and-set-prediction).

### Reduction to flow

Add a source $s$ with an edge of capacity 1 to every left vertex. Direct every original edge from left to right with capacity 1. Add a sink $t$ with an edge of capacity 1 from every right vertex.

A matching of size $k$ gives a flow of value $k$: send one unit along $s \to \ell \to r \to t$ for each matched pair. In the other direction, take an **integer** maximum flow (integrality guarantees one, and Edmonds-Karp finds it). Every edge carries 0 or 1. The capacity-1 edge from $s$ means each left vertex forwards at most one unit, and the capacity-1 edge to $t$ means each right vertex accepts at most one. So the middle edges carrying flow form a matching, and its size is the flow value. Maximum flow equals maximum matching.

```python
def matching_by_flow(n_left, n_right, adj):
    """adj[u]: right vertices adjacent to left vertex u. Returns the maximum matching size."""
    s, t = n_left + n_right, n_left + n_right + 1
    net = FlowNetwork(n_left + n_right + 2)
    for u in range(n_left):
        net.add_edge(s, u, 1)
        for v in adj[u]:
            net.add_edge(u, n_left + v, 1)
    for v in range(n_right):
        net.add_edge(n_left + v, t, 1)
    return edmonds_karp(net, s, t)[0]
```

### Kuhn's algorithm: augmenting paths without the network

Building a flow network is more machinery than this special case needs. Look at what an augmenting path is in this network. It leaves $s$ to an **unmatched** left vertex, crosses to the right on an unused edge, and then either goes to $t$ (the right vertex is free: done) or must leave that right vertex by the only residual edge available, the backward edge to the left vertex it is currently matched with. From there it crosses to the right on another unused edge, and so on.

So an augmenting path alternates: an edge **not** in the matching, then an edge **in** the matching, then not, then in, starting at a free left vertex and ending at a free right vertex. Flipping every edge along it (in becomes out, out becomes in) increases the matching by one. In words: "I would like job $v$. It is taken by worker $w$. Can $w$ move to a different job? That one is taken too, so can its holder move?" and so on down the chain.

**Kuhn's algorithm** runs that search directly, by DFS, once from each left vertex.

```python
def kuhn_matching(n_left, n_right, adj):
    """Returns (size, match_right) where match_right[v] is the left partner of right vertex v, or -1."""
    match_right = [-1] * n_right

    def try_to_place(u, visited):
        for v in adj[u]:
            if v in visited:
                continue
            visited.add(v)                    # each right vertex is considered once per search
            if match_right[v] == -1 or try_to_place(match_right[v], visited):
                match_right[v] = u            # v was free, or its old partner found another place
                return True
        return False

    size = sum(try_to_place(u, set()) for u in range(n_left))
    return size, match_right


JOBS = [[0, 1], [0], [1, 2]]                  # worker 0 can do jobs 0 and 1, worker 1 only job 0, ...
assert kuhn_matching(3, 3, JOBS) == (3, [1, 0, 2])
assert kuhn_matching(3, 1, [[0], [0], [0]])[0] == 1           # three workers, one job
```

In the first example worker 0 initially takes job 0. Worker 1 can only do job 0, so the search asks worker 0 to move, and worker 0 moves to job 1. Worker 2 then wants job 1, cannot dislodge worker 0 (whose only alternative, job 0, leads back to worker 1, who has no alternative), and takes job 2 instead.

**Why one search per left vertex is enough.** Two facts, both standard. First (Berge's lemma), a matching is maximum exactly when it has no augmenting path, which is statement (2) of the max-flow min-cut proof specialized to this network. Second, if the search from a left vertex $u$ fails at some point, no later augmentation can create an augmenting path from $u$, so $u$ never needs to be retried. And a vertex that got matched stays matched: augmenting changes its partner, never frees it.

**Cost.** Each search is one DFS, $O(E)$, and there are $V$ of them: $O(V \cdot E)$ time and $O(V)$ extra space. A simple speedup that helps a lot in practice is to first match greedily (give each left vertex any free neighbor) and then run the searches only for the leftovers.

### König's theorem and Hopcroft-Karp

A **vertex cover** is a set of vertices that touches every edge. In any graph a vertex cover needs at least as many vertices as a matching has edges, since the matching's edges share no endpoints and each needs its own cover vertex. **König's theorem** says that in a bipartite graph this is tight: the size of a maximum matching equals the size of a minimum vertex cover. It is the max-flow min-cut theorem applied to the matching network, and it makes minimum vertex cover (and so maximum independent set, its complement) easy on bipartite graphs although both are [NP-hard](./np-hard) in general.

**Hopcroft-Karp** speeds matching up the same way Dinic speeds up flow. Each phase uses one BFS to find the length of the shortest augmenting paths and then augments along a maximal set of vertex-disjoint shortest ones at once. Only $O(\sqrt{V})$ phases are needed, for $O(E \sqrt{V})$ in total. It is, in effect, Dinic's algorithm run on the unit-capacity matching network.

```python
def test_matching_against_brute_force():
    rng = random.Random(10)

    def brute_matching(adj, u, used):
        if u == len(adj):
            return 0
        best = brute_matching(adj, u + 1, used)               # leave u unmatched
        for v in adj[u]:
            if v not in used:
                best = max(best, 1 + brute_matching(adj, u + 1, used | {v}))
        return best

    for _ in range(200):
        n_left, n_right = rng.randint(1, 5), rng.randint(1, 5)
        adj = [sorted({rng.randrange(n_right) for _ in range(rng.randint(0, 3))}) for _ in range(n_left)]
        want = brute_matching(adj, 0, frozenset())
        size, match_right = kuhn_matching(n_left, n_right, adj)
        assert size == want == matching_by_flow(n_left, n_right, adj)
        pairs = [(u, v) for v, u in enumerate(match_right) if u != -1]
        assert len(pairs) == size and all(v in adj[u] for u, v in pairs)      # real edges
        assert len({u for u, _ in pairs}) == size                             # no left vertex used twice

        edges = [(("L", u), ("R", v)) for u in range(n_left) for v in adj[u]]
        vertices = [("L", u) for u in range(n_left)] + [("R", v) for v in range(n_right)]
        smallest_cover = next(k for k in range(len(vertices) + 1)
                              if any(all(a in cover or b in cover for a, b in edges)
                                     for cover in map(set, itertools.combinations(vertices, k))))
        assert smallest_cover == size                                         # Konig's theorem
```

## Which algorithm when

| You need | Use | Time |
|---|---|---|
| Shortest paths, some weights negative | Bellman-Ford | $O(V \cdot E)$ |
| Does a negative cycle exist, and where | Bellman-Ford, one extra round | $O(V \cdot E)$ |
| Cheapest path with at most $k$ edges | Bellman-Ford with $k$ frozen rounds | $O(k \cdot E)$ |
| Shortest paths, weights only 0 or 1 | 0-1 BFS with a deque | $O(V + E)$ |
| One source, one target, and a good estimate of remaining cost | A\* with a consistent heuristic | $O((V + E) \log V)$ worst case, usually far fewer expansions |
| Groups of mutually reachable vertices in a directed graph; turn a cyclic graph into a DAG | SCC (Kosaraju or Tarjan) | $O(V + E)$ |
| Satisfy clauses of two literals each | 2-SAT through SCC | $O(V + E)$ |
| Edges or vertices whose failure disconnects an undirected graph | Bridges and articulation points (`disc` and `low`) | $O(V + E)$ |
| Most that can be shipped from $s$ to $t$; cheapest way to separate them | Max flow and min cut: Edmonds-Karp, or Dinic when it is too slow | $O(V \cdot E^2)$, or $O(V^2 \cdot E)$ |
| Largest set of disjoint pairs across two groups | Bipartite matching: Kuhn, or Hopcroft-Karp | $O(V \cdot E)$, or $O(E \sqrt{V})$ |

For non-negative weights use [Dijkstra](./graph-algorithms), for unweighted graphs [BFS](./graph-traversal), and for undirected connectivity under edge insertions [union-find](./graph-algorithms).

## Common traps

- **Bellman-Ford on an undirected graph with a negative edge.** An undirected edge is two directed edges, so a single negative undirected edge is already a negative cycle of length 2 (cross it and come back).
- **Reporting "negative cycle" for one the source cannot reach**, or missing one for the same reason. The standard algorithm only sees what the source reaches. Start all distances at 0 to search the whole graph.
- **In-place relaxation in the "at most k edges" variant.** Without the frozen copy of the previous round, a single round can chain several edges and the edge limit is silently violated.
- **Running 0-1 BFS with other weights.** Pushing a weight-2 edge to the back breaks the sorted invariant. A popped vertex is then no longer final, so code that stops at the target or marks vertices done on pop returns wrong answers with no error, and code that keeps re-relaxing loses its linear running time.
- **Using a `visited` set in 0-1 BFS that marks vertices when pushed.** As with Dijkstra, a vertex can be pushed at distance $d + 1$ and later improved to $d$. Finalize on pop, or compare against `dist`.
- **A\* with an overestimating heuristic and an expectation of optimality.** Mismatched units are the usual cause: a heuristic in cells when edges cost in meters, or Manhattan distance on a grid that allows diagonal moves (it overestimates there).
- **A\* with a closed set and a heuristic that is admissible but not consistent.** A vertex may need to be expanded again. Either allow re-expansion or make sure the heuristic is consistent.
- **Stopping A\* when the goal is first pushed** instead of when it is popped.
- **Tarjan without the `on_stack` test.** Updating `low[u]` from any visited neighbor merges components that are only connected one way.
- **Applying SCC code to an undirected graph, or bridge code to a directed one.** In an undirected graph every connected component is trivially "strongly connected". The question you want there is about bridges or biconnectivity.
- **Skipping the parent by vertex in bridge finding** when parallel edges are possible. Skip by edge id.
- **Applying the non-root articulation test to the root.** It is always true there. Count the root's DFS children, not its neighbors.
- **Forgetting backward edges in max flow.** Without them the algorithm is plain greedy and can stop below the maximum.
- **Counting edges from $T$ to $S$ in a cut's capacity.** Only edges leaving the source side count.
- **Vertex capacities.** Flow networks limit edges. To limit a vertex, split it into an "in" copy and an "out" copy joined by an edge with that capacity.
- **Deep recursion.** The recursive DFS in Tarjan, bridge finding and Kuhn's algorithm can exceed Python's recursion limit on long paths.

## Explain it simply

**Bellman-Ford.** Imagine a rumor about the cheapest known price to reach each town, spreading along roads. Every morning each town tells its neighbors "you can get to me for this much, so through me you can get there for this much plus the road". After one morning, news has traveled one road. After two mornings, two roads. The best route to anywhere never needs to pass through a town twice, so after as many mornings as there are towns (minus one), everyone knows the truth. If prices are still dropping after that, somewhere there is a loop of roads that pays you to drive around it.

**0-1 BFS.** You are standing in a queue where some people have a free pass. People with a pass join at the front, everyone else at the back. The queue stays in order of how much each person has paid, without anyone ever sorting it.

**A\*.** Dijkstra searches like spilled water, evenly in all directions. A\* searches like a person who can see a mountain peak in the distance: they still have to follow the trails, but they try the trails that head toward the peak first. As long as their guess of the remaining distance is never too pessimistic, they cannot be fooled into taking a worse route.

**Strongly connected components.** In a city of one-way streets, a neighborhood is a set of intersections where you can drive from any one to any other and back. Between neighborhoods traffic only ever goes one way (otherwise they would be one neighborhood), so the map of neighborhoods has no loops.

**Bridges and articulation points.** Walk through a cave system unrolling a rope and noting the order in which you enter each chamber. A passage is critical if the caves beyond it have no other tunnel leading back to a chamber you entered earlier. A chamber is critical if some group of caves beyond it can get back to that chamber at best, never past it.

**Max flow and min cut.** Water from a reservoir runs through a web of pipes to a city. The most the city can receive equals the capacity of the narrowest "wall" you could draw across the pipes between reservoir and city. To find the best plumbing, keep finding a route with spare room and send more, and allow yourself to say "send a little less through that pipe" when an earlier choice is in the way.

**Matching.** Seating guests who each like only certain chairs. A new guest picks a chair they like. If someone is in it, that person is asked to move to another chair they like, which may bump someone else, and so on. If the chain ends at an empty chair, everyone shifts and one more guest is seated.

## Practice questions

1. Run Bellman-Ford by hand from vertex 0 on the edges, in this order: $(1, 2, -3)$, $(0, 1, 4)$, $(0, 2, 2)$, $(2, 3, 1)$. Give the distances after each round. How many rounds change something?
2. State the invariant that holds after round $k$ of Bellman-Ford, and use it to explain both the $n - 1$ bound and the negative-cycle test.
3. In the "at most $k$ stops" variant, why must each round read from a copy of the previous round's distances? Give a three-vertex example where in-place updates return a wrong answer.
4. In 0-1 BFS, what is the invariant on the deque, and which step would break it if an edge of weight 2 were pushed to the back?
5. Define admissible and consistent. On a grid with unit-cost moves in 8 directions (diagonals allowed), is Manhattan distance admissible? What would you use instead?
6. Given a consistent heuristic $h$, what are the reweighted edge costs, and why does every path from $s$ to $t$ change by the same amount?
7. Why is the condensation of a directed graph always acyclic?
8. In Kosaraju's algorithm, why does the vertex with the latest finish time lie in a source component, and why is the second pass run on the reversed graph?
9. In Tarjan's algorithm, why is an edge to a visited vertex that is no longer on the stack ignored?
10. For the path graph 1 - 0 - 2 - 3 with DFS started at vertex 0 (visiting neighbor 1 first), list `disc`, `low`, the bridges and the articulation points. Which rule identifies vertex 0?
11. A network has edges $s \to a$ (3), $s \to b$ (2), $a \to b$ (1), $a \to t$ (2), $b \to t$ (3). Find the maximum flow and a minimum cut.
12. Explain why Kuhn's "ask the current holder to move" search is the same thing as finding an augmenting path in the flow network for matching.

::: details Answers
1. Start: $[0, \infty, \infty, \infty]$. Round 1: $(1,2)$ does nothing (1 is unreachable), then 1 becomes 4, 2 becomes 2, 3 becomes 3: $[0, 4, 2, 3]$. Round 2: $(1, 2, -3)$ improves 2 to 1, then 3 becomes 2: $[0, 4, 1, 2]$. Round 3 changes nothing. Two rounds change something.
2. After round $k$, `dist[v]` is at most the cost of the cheapest walk to $v$ with at most $k$ edges. Without a reachable negative cycle a shortest route can be taken to be a simple path, with at most $n - 1$ edges, so $n - 1$ rounds reach the true distances and round $n$ changes nothing. If round $n$ does change something, some walk with $n$ or more edges beats every simple path, which requires a negative cycle.
3. In-place updates let a distance improved earlier in a round be extended again in the same round, so one round can account for several edges. Example: flights $(0, 1, 1)$, $(1, 2, 1)$, $(0, 2, 10)$ processed in that order with $k = 0$ (one flight allowed). In place, vertex 1 becomes 1 and then vertex 2 becomes 2 in the same round, but the right answer is 10.
4. The distances in the deque are non-decreasing from front to back and span at most 1, so they are $d$ and $d + 1$ only, and the front is a minimum. With a weight-2 edge, the step "a back push is at most 1 more than the front" fails: the deque can hold $d$ followed by $d + 2$, and a later weight-1 push from another vertex at distance $d$ puts $d + 1$ behind the $d + 2$. The deque is no longer sorted, so the front is not guaranteed to be the minimum and a popped vertex is not guaranteed to be final.
5. Admissible: $h(n) \le$ the true remaining cost for every $n$. Consistent: $h(\text{goal}) = 0$ and $h(u) \le w(u, v) + h(v)$ for every edge. With diagonal moves of cost 1, Manhattan distance overestimates (a diagonal step covers Manhattan distance 2 at cost 1), so it is not admissible. Use the Chebyshev distance $\max(\lvert \Delta r \rvert, \lvert \Delta c \rvert)$.
6. $w'(u, v) = w(u, v) + h(v) - h(u) \ge 0$. Along a path the $h$ terms of consecutive edges cancel, leaving $\text{cost}' = \text{cost} + h(t) - h(s)$, which does not depend on the path. So the ordering of paths is unchanged and Dijkstra on $w'$ finds the same shortest paths, with keys equal to $f - h(s)$.
7. If the components on a cycle of the condensation were distinct, every vertex in one could reach every vertex in the next and continue around back to itself, so they would all be mutually reachable and belong to one component.
8. If component $C$ has an edge into $C'$, the latest finish in $C$ is later than the latest in $C'$. So the overall latest finisher cannot be in a component that something else points into: it is in a source. Reversing the edges keeps the components but turns that source into a sink, and a traversal started in a sink component cannot leave it, so it marks exactly one component.
9. Its component is already complete. If it could reach the current vertex, the two would be mutually reachable and the current vertex would have been part of that finished component. So the edge leaves the current component and is not evidence of a cycle through the current vertex.
10. `disc` is 0, 1, 2, 3 for vertices 0, 1, 2, 3, and `low` equals `disc` everywhere because there are no back edges. Every edge is a bridge. Articulation points: 0 by the root rule (two DFS children, 1 and 2), and 2 by the non-root rule (its child 3 has `low` 3, and $3 \ge 2$). Vertices 1 and 3 are leaves and are not.
11. Maximum flow 5: send 2 along $s, a, t$, 2 along $s, b, t$ and 1 along $s, a, b, t$. A minimum cut is $S = \{s\}$ with capacity $3 + 2 = 5$. Another is $T = \{t\}$ with capacity $2 + 3 = 5$.
12. In the matching network a residual path from $s$ enters a free left vertex, crosses an unused edge to a right vertex, and from a matched right vertex the only residual edge is the backward edge to its current partner. Following that backward edge is "ask the holder to move", and cancelling its flow is the holder giving up the job. Reaching $t$ means reaching a free right vertex. Pushing one unit along the path flips matched and unmatched edges exactly as Kuhn's search does.
:::

```python
def test_practice_answers():
    q1 = [(1, 2, -3), (0, 1, 4), (0, 2, 2), (2, 3, 1)]
    dist, parent = [0, INF, INF, INF], [None] * 4
    relax_all(dist, parent, q1)
    assert dist == [0, 4, 2, 3]
    relax_all(dist, parent, q1)
    assert dist == [0, 4, 1, 2]
    assert relax_all(dist, parent, q1) is None

    q3 = [(0, 1, 1), (1, 2, 1), (0, 2, 10)]
    assert cheapest_with_stops(3, q3, 0, 2, 0) == 10
    in_place = [0, INF, INF]
    relax_all(in_place, [None] * 3, q3)
    assert in_place[2] == 2                                   # the wrong answer

    bridges, cuts, disc, low = bridges_and_articulation_points(4, [(0, 1), (0, 2), (2, 3)])
    assert disc == low == [0, 1, 2, 3] and len(bridges) == 3 and cuts == {0, 2}

    q11 = FlowNetwork(4)                                      # s, a, b, t = 0, 1, 2, 3
    for u, v, c in [(0, 1, 3), (0, 2, 2), (1, 2, 1), (1, 3, 2), (2, 3, 3)]:
        q11.add_edge(u, v, c)
    assert edmonds_karp(q11, 0, 3)[0] == 5
```

## Suggested problems

Shortest paths:

- [743. Network Delay Time](https://leetcode.com/problems/network-delay-time/): solve it with Dijkstra, then again with Bellman-Ford, and compare.
- [787. Cheapest Flights Within K Stops](https://leetcode.com/problems/cheapest-flights-within-k-stops/): bounded-round Bellman-Ford with a frozen copy.
- [1368. Minimum Cost to Make at Least One Valid Path in a Grid](https://leetcode.com/problems/minimum-cost-to-make-at-least-one-valid-path-in-a-grid/): 0-1 BFS.
- [1091. Shortest Path in Binary Matrix](https://leetcode.com/problems/shortest-path-in-binary-matrix/): BFS first, then A\* with a heuristic that is admissible for 8-direction moves.
- [773. Sliding Puzzle](https://leetcode.com/problems/sliding-puzzle/): a state graph where A\* with summed Manhattan distances beats plain BFS.

Structure:

- [1192. Critical Connections in a Network](https://leetcode.com/problems/critical-connections-in-a-network/): bridges.
- [1568. Minimum Number of Days to Disconnect Island](https://leetcode.com/problems/minimum-number-of-days-to-disconnect-island/): the answer is 0, 1 or 2, and articulation points decide between 1 and 2.

Flow and matching:

- [1349. Maximum Students Taking Exam](https://leetcode.com/problems/maximum-students-taking-exam/): seats form a bipartite conflict graph (by column parity), and the answer is a maximum independent set, which König's theorem turns into a matching.

## Further reading

- [CP-Algorithms](https://cp-algorithms.com/navigation.html) (CC BY-SA 4.0): [Bellman-Ford](https://cp-algorithms.com/graph/bellman_ford.html), [Finding a negative cycle](https://cp-algorithms.com/graph/finding-negative-cycle-in-graph.html), [0-1 BFS](https://cp-algorithms.com/graph/01_bfs.html), [Strongly connected components and the condensation graph](https://cp-algorithms.com/graph/strongly-connected-components.html), [2-SAT](https://cp-algorithms.com/graph/2SAT.html), [Finding bridges](https://cp-algorithms.com/graph/bridge-searching.html), [Finding articulation points](https://cp-algorithms.com/graph/cutpoints.html), [Ford-Fulkerson and Edmonds-Karp](https://cp-algorithms.com/graph/edmonds_karp.html), [Dinic's algorithm](https://cp-algorithms.com/graph/dinic.html) and [Kuhn's algorithm](https://cp-algorithms.com/graph/kuhn_maximum_bipartite_matching.html). Each has proofs and a reference implementation.
- [Jeff Erickson, *Algorithms*](https://jeffe.cs.illinois.edu/teaching/algorithms/) (free textbook, CC BY 4.0). Chapter 6 covers depth-first search, chapter 8 shortest paths, chapter 10 maximum flows and minimum cuts, and chapter 11 applications of flows and cuts.
- [Amit Patel, *Heuristics* (Amit's Thoughts on Pathfinding)](https://theory.stanford.edu/~amitp/GameProgramming/Heuristics.html) and [*Introduction to the A\* Algorithm*](https://www.redblobgames.com/pathfinding/a-star/introduction.html) from Red Blob Games. Practical advice on heuristic scale, grid distances and tie-breaking, with interactive diagrams.
- Robert Tarjan, "Depth-first search and linear graph algorithms", *SIAM Journal on Computing*, 1972. The source of the low-link technique for both strongly connected components and biconnectivity.
- Jack Edmonds and Richard Karp, "Theoretical improvements in algorithmic efficiency for network flow problems", *Journal of the ACM*, 1972. The shortest-augmenting-path analysis.
