---
title: "Graphs: BFS, DFS and grids"
description: "Graphs from the ground up: representations, breadth-first and depth-first search with correctness arguments, components, cycles, grids and bipartite checks."
---

# Graphs: BFS, DFS and grids

**Graph traversal** means visiting every node reachable from a start node. **Breadth-first search (BFS)** explores level by level and finds shortest paths in unweighted graphs; **depth-first search (DFS)** follows one path as deep as it can before backing up.

## Where this fits

A **graph** is a set of things and a set of connections between pairs of them. It is the most general structure in this book: a [linked list](./linked-lists) is a graph where each node points to one other, and a [tree](./trees) is a connected graph with no cycles. Road maps, social networks, web links, course prerequisites, the squares of a game board and even the states of a puzzle are all graphs.

Most graph problems are solved by **traversal**: start somewhere and systematically visit everything reachable. There are two ways to do it, and they are the same algorithm with a different container. A queue gives **breadth-first search (BFS)**. A stack, or [recursion](./recursion), gives **depth-first search (DFS)**. This chapter covers both and the questions they answer directly. [Graphs: shortest paths, ordering and connectivity](./graph-algorithms) builds on them for weighted edges, dependency ordering and connectivity under updates. The search trees of [backtracking](./backtracking) and the state tables of [dynamic programming](./dynamic-programming) are graphs too, explored by the same two strategies.

## Vocabulary

- A graph has **vertices** (also called nodes) and **edges**. Write $V$ and $E$ for how many of each.
- **Undirected** edges go both ways (friendship). **Directed** edges go one way (follows, prerequisite).
- **Weighted** edges carry a number (distance, cost). This chapter is about unweighted graphs.
- The **degree** of a vertex is its number of edges. Directed graphs have in-degree and out-degree.
- A **path** is a sequence of vertices joined by edges. A **cycle** is a path that returns to its start.
- An undirected graph is **connected** if every vertex can reach every other. Its maximal connected pieces are its **connected components**.
- A **DAG** is a directed acyclic graph: directed edges, no cycles.

One fact that is used constantly: in an undirected graph the degrees add up to $2E$, because every edge contributes to the degree of both of its endpoints. This is why "look at every neighbor of every vertex" costs $O(V + E)$ and not $O(V^2)$.

<!--FIG:graph-example-->
<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 440 140" width="440" role="img" aria-label="An undirected graph with two connected components">
<defs><marker id="arrgr1" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
<g fill="none" stroke="currentColor" stroke-width="1.5">
<path d="M54.6 63.5 L115.4 36.5"/>
<path d="M54.6 76.5 L115.4 103.5"/>
<path d="M144.6 36.5 L205.4 63.5"/>
<path d="M144.6 103.5 L205.4 76.5"/>
<path d="M236.0 70.0 L294.0 70.0"/>
<path d="M400.0 46.0 L400.0 94.0"/>
<circle cx="40" cy="70" r="16"/>
<circle cx="130" cy="30" r="16"/>
<circle cx="130" cy="110" r="16"/>
<circle cx="220" cy="70" r="16"/>
<circle cx="310" cy="70" r="16"/>
<circle cx="400" cy="30" r="16"/>
<circle cx="400" cy="110" r="16"/>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle">
<text x="40" y="74.5">A</text>
<text x="130" y="34.5">B</text>
<text x="130" y="114.5">C</text>
<text x="220" y="74.5">D</text>
<text x="310" y="74.5">E</text>
<text x="400" y="34.5">F</text>
<text x="400" y="114.5">G</text>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" opacity="0.85">
</g>

</svg>
</div>
<figcaption>The example graph: seven vertices, six edges, two connected components. A, B, D, C form a cycle.</figcaption>
</figure>
<!--/FIG-->

## Representing a graph

| Representation | Space | "Is there an edge u to v?" | "List the neighbors of u" |
|---|---|---|---|
| Adjacency list: each vertex maps to its neighbors | $O(V + E)$ | $O(\deg u)$, or $O(1)$ with sets | $O(\deg u)$ |
| Adjacency matrix: `m[u][v]` is 1 or 0 | $O(V^2)$ | $O(1)$ | $O(V)$ |
| Edge list: a list of pairs | $O(E)$ | $O(E)$ | $O(E)$ |

Traversal needs "list the neighbors" to be fast, so the **adjacency list** is the default. Problems usually hand you an edge list, and the first step is to convert it:

```python
from collections import defaultdict, deque


def build_graph(edges, directed=False):
    graph = defaultdict(list)
    for u, v in edges:
        graph[u].append(v)
        if not directed:
            graph[v].append(u)        # an undirected edge is stored in both directions
    return graph


EDGES = [("A", "B"), ("A", "C"), ("B", "D"), ("C", "D"), ("D", "E"), ("F", "G")]
GRAPH = build_graph(EDGES)            # the graph in the figure
assert GRAPH["D"] == ["B", "C", "E"]
```

Some graphs are never stored at all. In a grid, the neighbors of a cell are computed from its coordinates. In a puzzle, the neighbors of a state are the states one move away. These are **implicit graphs**, and everything below applies to them unchanged.

## Breadth-first search

BFS explores in **layers**: first the start vertex, then everything one edge away, then everything two edges away, and so on. A queue produces that order, because vertices are taken out in the order they were discovered.

```python
def bfs_distances(graph, source):
    """Number of edges on a shortest path from source to every reachable vertex."""
    dist = {source: 0}                # doubles as the visited set
    queue = deque([source])
    while queue:
        u = queue.popleft()
        for v in graph[u]:
            if v not in dist:         # first time v is seen
                dist[v] = dist[u] + 1
                queue.append(v)
    return dist


assert bfs_distances(GRAPH, "A") == {"A": 0, "B": 1, "C": 1, "D": 2, "E": 3}
assert "F" not in bfs_distances(GRAPH, "A")       # a different component
```

In a graph neural network, k layers let a node see exactly its first k BFS levels; see [Graph neural networks](../deep-learning/graph-neural-networks#k-layers-see-k-hops).

### Why BFS finds shortest paths

Claim: when BFS assigns `dist[v]`, it is the length of a shortest path from the source to `v`.

The key is an invariant about the queue: **the distances of the vertices in the queue are in non-decreasing order, and they differ by at most 1 from front to back.** It holds at the start (one vertex). Each step removes the front vertex, with distance $d$, and appends vertices with distance $d + 1$ to the back, which keeps both parts of the invariant.

So vertices leave the queue in order of distance: all of distance 0, then all of distance 1, and so on. Now take any vertex $v$ whose true shortest distance is $k$, and let $u$ be the vertex just before it on a shortest path, at distance $k - 1$. By induction $u$ gets the correct distance and is dequeued before any vertex of distance $k$ or more. When $u$ is dequeued, $v$ is either discovered right then with distance $k$, or was already discovered by another vertex of distance $k - 1$. Either way `dist[v] = k`. It can never be assigned less than $k$, since each assignment corresponds to a real path.

This argument needs every edge to count the same. With weights it breaks, and the fix is [Dijkstra's algorithm](./graph-algorithms).

### Cost

Each vertex enters the queue at most once, because it is added to `dist` at that moment and never again. When a vertex is dequeued, its neighbor list is scanned once. So the total work is $O(V)$ for the queue operations plus the sum of all neighbor-list lengths, which is $O(E)$: **$O(V + E)$** time and $O(V)$ extra space.

### Mark vertices when they enter the queue

The code records `v` in `dist` **when it is appended**, not when it is popped. If you wait until the pop, the same vertex can be appended many times by different neighbors before its turn comes. The answer is usually still right, but the queue can grow to $O(E)$ and the running time can blow up on dense graphs.

### Recovering the path

To get the path itself, remember for each vertex which vertex discovered it, and walk those links backward from the target:

```python
def shortest_path(graph, source, target):
    parent = {source: None}
    queue = deque([source])
    while queue:
        u = queue.popleft()
        if u == target:
            break
        for v in graph[u]:
            if v not in parent:
                parent[v] = u
                queue.append(v)
    if target not in parent:
        return None
    path = []
    node = target
    while node is not None:
        path.append(node)
        node = parent[node]
    return path[::-1]


assert shortest_path(GRAPH, "A", "E") == ["A", "B", "D", "E"]
assert shortest_path(GRAPH, "A", "G") is None
```

## Depth-first search

DFS goes as far as it can along one path, and backs up only when it is stuck. Recursion expresses that directly:

```python
def dfs_order(graph, source):
    """Vertices in the order DFS first visits them."""
    visited = set()
    order = []

    def visit(u):
        visited.add(u)
        order.append(u)
        for v in graph[u]:
            if v not in visited:
                visit(v)

    visit(source)
    return order


assert dfs_order(GRAPH, "A") == ["A", "B", "D", "C", "E"]
```

**Why DFS visits exactly the reachable vertices.** Everything visited is reachable, since each call follows an edge from a visited vertex. Conversely, suppose some reachable vertex were never visited. Take a path from the source to it, and look at the first unvisited vertex on that path. The vertex before it was visited, and `visit` checks every neighbor, so it would have been visited too. Contradiction.

The cost is the same as BFS, $O(V + E)$, for the same reason: each vertex is visited once and each neighbor list is scanned once.

Deep graphs can exceed Python's recursion limit: a path of 10,000 vertices needs 10,000 nested calls. The iterative version replaces the call stack with a list:

```python
def dfs_reachable(graph, source):
    visited = {source}
    stack = [source]
    while stack:
        u = stack.pop()
        for v in graph[u]:
            if v not in visited:
                visited.add(v)
                stack.append(v)
    return visited


assert dfs_reachable(GRAPH, "A") == {"A", "B", "C", "D", "E"}
assert dfs_reachable(GRAPH, "F") == {"F", "G"}
```

Compare this with `bfs_distances`. The only real difference is `stack.pop()` against `queue.popleft()`. Taking the **newest** discovery next dives deep. Taking the **oldest** sweeps wide.

DFS does **not** find shortest paths. In the example it reaches `C` through `A, B, D, C`, three edges, even though `C` is a direct neighbor of `A`.

Depth-first search can also be run with a depth limit that is raised one level at a time. That variant, iterative deepening, finds shortest paths like BFS while keeping the small memory of DFS, and is covered in [Game tree search](./game-tree-search#iterative-deepening).

### BFS or DFS?

| Question | Use | Why |
|---|---|---|
| Fewest edges between two vertices | BFS | Layers are distances |
| Is it reachable? Count or label components | Either | Both visit exactly the reachable set |
| Detect a cycle, order dependencies | DFS (or Kahn's BFS) | The recursion stack is the current path |
| Explore all paths or configurations | DFS | It is backtracking |
| The graph is very deep | BFS or iterative DFS | Avoids the recursion limit |
| The graph is very wide | DFS | The BFS queue holds a whole layer |

## Connected components

Start a traversal from every vertex that has not been visited yet. Each start discovers exactly one component.

```python
def count_components(n, edges):
    """Vertices are 0 .. n-1."""
    graph = build_graph(edges)
    visited = set()
    components = 0
    for start in range(n):
        if start in visited:
            continue
        components += 1
        visited.add(start)
        stack = [start]
        while stack:
            u = stack.pop()
            for v in graph[u]:
                if v not in visited:
                    visited.add(v)
                    stack.append(v)
    return components


assert count_components(5, [(0, 1), (1, 2), (3, 4)]) == 2
assert count_components(4, []) == 4
```

The outer loop does not make this quadratic. The `visited` set is shared across all the traversals, so every vertex and edge is still handled once in total: $O(V + E)$.

The number of components also equals the number of zero eigenvalues of the graph Laplacian; see [Spectral graph theory](../math/spectral-graph-theory#zero-eigenvalues-count-components).

## Detecting cycles

**Undirected graphs.** During DFS, finding an already-visited neighbor means there are two different routes to it, which is a cycle. The one exception is the vertex you just came from, since every undirected edge appears in both adjacency lists.

```python
def has_cycle_undirected(n, edges):
    graph = build_graph(edges)
    visited = set()

    def visit(u, came_from):
        visited.add(u)
        for v in graph[u]:
            if v == came_from:
                continue                      # the edge we arrived by
            if v in visited or visit(v, u):
                return True
        return False

    return any(visit(s, None) for s in range(n) if s not in visited)


assert has_cycle_undirected(4, [(0, 1), (1, 2), (2, 0)]) is True
assert has_cycle_undirected(4, [(0, 1), (1, 2), (2, 3)]) is False
```

(This assumes no duplicate edges between the same pair. With duplicates, skip the specific edge you arrived by, not the vertex.)

**Directed graphs.** Reaching a visited vertex is no longer enough: two different routes to the same vertex are fine in a directed graph. A cycle exists exactly when DFS finds an edge to a vertex that is **still on the current recursion path**. Track three states:

- white: not visited yet,
- gray: visit started and not finished, meaning it is on the current path,
- black: completely finished.

```python
def has_cycle_directed(graph, vertices):
    WHITE, GRAY, BLACK = 0, 1, 2
    color = {v: WHITE for v in vertices}

    def visit(u):
        color[u] = GRAY
        for v in graph.get(u, []):
            if color[v] == GRAY:
                return True                   # an edge back into the current path
            if color[v] == WHITE and visit(v):
                return True
        color[u] = BLACK
        return False

    return any(color[v] == WHITE and visit(v) for v in vertices)


diamond = {"a": ["b", "c"], "b": ["d"], "c": ["d"], "d": []}     # two routes to d, no cycle
assert has_cycle_directed(diamond, "abcd") is False
assert has_cycle_directed({"a": ["b"], "b": ["c"], "c": ["a"]}, "abc") is True
```

Why gray is the right test: if `v` is gray when we look at edge `u -> v`, then `v` is an ancestor of `u` in the recursion, so there is a path from `v` down to `u`, and the edge closes it into a cycle. Conversely, if a cycle exists, consider the first of its vertices that DFS visits. Everything else on the cycle is reachable from it and unvisited, so DFS will walk around the cycle and arrive back while that first vertex is still gray.

For strongly connected components, bridges and articulation points, see [Advanced graph algorithms](./advanced-graphs).

## Grids are graphs

A grid of cells is a graph whose vertices are cells and whose edges join cells that share a side. Nothing is built. The neighbors of `(r, c)` are computed on the spot, with a bounds check.

[200. Number of Islands](https://leetcode.com/problems/number-of-islands/) is connected components on a grid: land cells are vertices, and each traversal started from unvisited land discovers one island.

```python
def num_islands(grid):
    rows, cols = len(grid), len(grid[0])
    seen = set()
    islands = 0
    for r0 in range(rows):
        for c0 in range(cols):
            if grid[r0][c0] != "1" or (r0, c0) in seen:
                continue
            islands += 1
            seen.add((r0, c0))
            stack = [(r0, c0)]
            while stack:
                r, c = stack.pop()
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    rr, cc = r + dr, c + dc
                    if (0 <= rr < rows and 0 <= cc < cols
                            and grid[rr][cc] == "1" and (rr, cc) not in seen):
                        seen.add((rr, cc))
                        stack.append((rr, cc))
    return islands


assert num_islands(["11000", "11000", "00100", "00011"]) == 3
```

Time and space are $O(\text{rows} \times \text{cols})$: each cell is a vertex with at most four edges. A common alternative to the `seen` set is to overwrite visited cells in the grid itself, which saves memory but modifies the input.

### Multi-source BFS

[994. Rotting Oranges](https://leetcode.com/problems/rotting-oranges/): rot spreads from every rotten orange to adjacent fresh ones each minute. How long until none are fresh? Running a BFS from each rotten orange separately would be slow and awkward to combine. Instead, put **all** the sources in the queue at distance 0 and run one BFS.

Why this is correct: imagine an extra vertex connected to every source. A normal BFS from that vertex would put all the sources in the queue as its first layer, and from then on behave exactly like the multi-source BFS. So each cell gets its distance to the **nearest** source.

```python
def oranges_rotting(grid):
    rows, cols = len(grid), len(grid[0])
    grid = [list(row) for row in grid]            # work on a copy
    queue = deque()
    fresh = 0
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == 2:
                queue.append((r, c, 0))           # every rotten orange is a source
            elif grid[r][c] == 1:
                fresh += 1
    minutes = 0
    while queue:
        r, c, t = queue.popleft()
        minutes = t
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < rows and 0 <= cc < cols and grid[rr][cc] == 1:
                grid[rr][cc] = 2                  # mark when enqueued
                fresh -= 1
                queue.append((rr, cc, t + 1))
    return minutes if fresh == 0 else -1


assert oranges_rotting([[2, 1, 1], [1, 1, 0], [0, 1, 1]]) == 4
assert oranges_rotting([[2, 1, 1], [0, 1, 1], [1, 0, 1]]) == -1
assert oranges_rotting([[0, 2]]) == 0
```

## Two-coloring: bipartite graphs

A graph is **bipartite** if its vertices can be split into two groups so that every edge joins the two groups. Equivalently, you can color the vertices with two colors so that no edge has both ends the same color. Traverse, giving each newly discovered vertex the opposite color of the vertex that discovered it. If you ever find an edge whose ends already have the same color, it is impossible.

```python
def is_bipartite(graph, vertices):
    color = {}
    for start in vertices:
        if start in color:
            continue
        color[start] = 0
        queue = deque([start])
        while queue:
            u = queue.popleft()
            for v in graph[u]:
                if v not in color:
                    color[v] = 1 - color[u]
                    queue.append(v)
                elif color[v] == color[u]:
                    return False
    return True


square = build_graph([(0, 1), (1, 2), (2, 3), (3, 0)])
triangle = build_graph([(0, 1), (1, 2), (2, 0)])
assert is_bipartite(square, range(4)) is True
assert is_bipartite(triangle, range(3)) is False
```

Why it works: within a component, once the start vertex has a color, every other color is forced, so the traversal's coloring is the only candidate (up to swapping the two colors). A conflict means the two ends of some edge are at distances of the same parity from the start, which closes a cycle of **odd** length, and an odd cycle can never be two-colored. So a graph is bipartite exactly when it has no odd cycle. This is [785. Is Graph Bipartite?](https://leetcode.com/problems/is-graph-bipartite/).

## State graphs

The vertices of a graph do not have to be places. In [127. Word Ladder](https://leetcode.com/problems/word-ladder/) a vertex is a word, with an edge between words that differ in one letter, and the answer is a BFS distance. In sliding puzzles a vertex is a whole board. In "shortest path with keys and doors" a vertex is a pair (position, set of keys held). Whenever a problem asks for the **fewest moves** to get from one configuration to another, and every move costs the same, it is BFS over configurations. The work is in defining what a state is and generating its neighbors.

## Common traps

- **No visited set.** On any graph with a cycle the traversal never ends.
- **Marking visited when popping** instead of when pushing. Vertices get queued many times.
- **Using `list.pop(0)` as a queue.** It is $O(n)$ per call. Use `collections.deque` and `popleft()` (see [What common operations cost](../python/operation-costs)).
- **Using DFS for shortest paths.** DFS finds a path, not the shortest one.
- **Forgetting disconnected parts.** One traversal covers one component. Loop over all vertices as starting points.
- **Storing an undirected edge in only one direction.**
- **Treating "already visited" as a cycle in a directed graph.** Only an edge to a vertex on the current path (gray) is a cycle.
- **Grid bounds.** Check `0 <= r < rows and 0 <= c < cols` **before** indexing. In Python a negative index silently wraps around to the other side instead of failing.
- **Recursive DFS on large inputs.** A 300 by 300 grid can produce a path of 90,000 cells. Use an explicit stack.
- **`visited = [[False] * cols] * rows`.** All rows are the same list (see [References, copies and mutation](../python/references-and-copies)).

## Explain it simply

Imagine dropping a stone into a still pond. Ripples spread outward in rings: first the water right next to the stone moves, then the water a little further out, and so on. Breadth-first search explores a network the same way, ring by ring, which is why the ring a place belongs to tells you how many steps it is from the start.

Depth-first search is how you would explore a maze alone with a ball of string. You keep walking forward, unrolling string, taking any passage you have not seen. When you hit a dead end you follow the string back to the last junction that still has an unexplored passage and try that. You will eventually see everything, but the order has nothing to do with how close things are to the entrance. In both cases the one essential habit is marking where you have been, or you will walk in circles forever.

## Practice questions

1. Why is traversal on an adjacency list $O(V + E)$ rather than $O(V^2)$?
2. What single change turns iterative DFS into BFS?
3. State the queue invariant that makes BFS distances correct.
4. Why should a vertex be marked visited when it is enqueued, not when it is dequeued?
5. Give a small example where DFS reaches a vertex by a longer path than the shortest one.
6. How do you count connected components, and why is the total cost still linear?
7. In a directed graph, why is reaching an already-visited vertex not proof of a cycle? What is?
8. Why does putting all sources in the queue at the start give each cell its distance to the nearest source?
9. What structural property makes a graph fail the two-coloring test?
10. A puzzle asks for the minimum number of moves between two configurations. What are the vertices and edges, and which traversal applies?

::: details Answers
1. Each vertex is processed once and each adjacency list is scanned once. The lists have total length $E$ (directed) or $2E$ (undirected).
2. Take the oldest discovered vertex (`popleft` from a queue) instead of the newest (`pop` from a stack).
3. The distances of the queued vertices are non-decreasing from front to back and span at most two consecutive values, so vertices are dequeued in order of distance.
4. Otherwise several neighbors can enqueue the same vertex before it is processed, growing the queue up to $O(E)$ and repeating work.
5. A triangle A, B, C with neighbors listed so that DFS from A goes to B first and then to C: it reaches C in two steps though A and C are adjacent.
6. Loop over all vertices and start a traversal from each one not yet visited, counting the starts. The visited set is shared, so each vertex and edge is processed once overall.
7. Two different directed routes can lead to the same vertex without any cycle (a diamond). A cycle exists exactly when an edge leads to a vertex still on the current recursion path (gray).
8. It behaves exactly like a BFS from an imaginary extra vertex joined to every source, whose first layer is the set of sources.
9. A cycle of odd length.
10. Vertices are configurations and edges are single moves. All moves cost the same, so BFS gives the minimum.
:::

## Suggested problems

- [200. Number of Islands](https://leetcode.com/problems/number-of-islands/)
- [695. Max Area of Island](https://leetcode.com/problems/max-area-of-island/)
- [133. Clone Graph](https://leetcode.com/problems/clone-graph/)
- [994. Rotting Oranges](https://leetcode.com/problems/rotting-oranges/)
- [417. Pacific Atlantic Water Flow](https://leetcode.com/problems/pacific-atlantic-water-flow/) (search backward from the oceans)
- [130. Surrounded Regions](https://leetcode.com/problems/surrounded-regions/) (search from the border)
- [1091. Shortest Path in Binary Matrix](https://leetcode.com/problems/shortest-path-in-binary-matrix/)
- [785. Is Graph Bipartite?](https://leetcode.com/problems/is-graph-bipartite/)
- [127. Word Ladder](https://leetcode.com/problems/word-ladder/)

## Further reading

- [MIT OpenCourseWare 6.006, Introduction to Algorithms (Spring 2020)](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/). Lectures 9 and 10 cover breadth-first and depth-first search with proofs.
- [CP-Algorithms: Breadth-first search](https://cp-algorithms.com/graph/breadth-first-search.html) and [Depth-first search](https://cp-algorithms.com/graph/depth-first-search.html), including edge classification.
- [Jeff Erickson, *Algorithms*, chapter 5: Basic Graph Algorithms](https://jeffe.cs.illinois.edu/teaching/algorithms/book/05-graphs.pdf). Free textbook chapter that treats BFS and DFS as one algorithm with different bags.
- [Tech Interview Handbook: Graph](https://www.techinterviewhandbook.org/algorithms/graph/) by Yangshun Tay (MIT license).
