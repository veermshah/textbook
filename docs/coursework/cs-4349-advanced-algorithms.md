---
title: "CS 4349 Advanced Algorithm Design and Analysis (UT Dallas): exam review"
description: "UT Dallas CS 4349 algorithms exam review: master theorem, DP and greedy proofs, graph algorithms, network flow and NP-completeness reductions."
---

# CS 4349 Advanced Algorithm Design and Analysis (UT Dallas): exam review

CS 4349 Advanced Algorithm Design and Analysis is the undergraduate algorithms course at UT Dallas. It is a proof course: exams ask you to design an algorithm, prove it correct and bound its running time, not just to code it. This page reviews each topic in exam form, with worked examples, checking code and a practice exam.

## Where this fits

The catalog lists asymptotic analysis, recurrences, graph algorithms, the greedy method, dynamic programming, divide and conquer, and computational complexity, taken from a theoretical point of view. Public syllabi use Cormen, Leiserson, Rivest and Stein's *Introduction to Algorithms* and Jeff Erickson's free *Algorithms*, in this order: asymptotic notation and recurrences, divide and conquer, dynamic programming, greedy algorithms, graph algorithms and network flow, then NP-completeness. It builds on discrete math (CS 2305) and data structures (CS 3345).

The graduate course [CS 6363](./cs-6363-algorithms) covers the same ground in more depth, and its page already teaches proving bounds, amortized analysis, network flow and NP-completeness. This page drills the undergraduate exam versions and links out for the full treatment.

| Course topic | Taught in depth | Exam drill on this page |
|---|---|---|
| Asymptotic notation | [Big-O and complexity analysis](../dsa/big-o), [CS 6363](./cs-6363-algorithms) | Ranking functions, constant-and-threshold proofs |
| Recurrences, master theorem | [Discrete math and proofs](../math/discrete-math), [CS 6363](./cs-6363-algorithms) | A table of exam recurrences, including ones the master theorem misses |
| Divide and conquer | [Sorting](../dsa/sorting), [Binary search](../dsa/binary-search) | Counting inversions, linear-time selection |
| Dynamic programming | [Dynamic programming](../dsa/dynamic-programming) | Writing a DP answer, weighted interval scheduling, correctness by induction |
| Greedy algorithms | [Greedy algorithms and intervals](../dsa/greedy-and-intervals) | Exchange proofs, Huffman codes, counterexamples |
| Graph algorithms | [Graphs: BFS, DFS and grids](../dsa/graph-traversal), [Graphs: shortest paths, ordering and connectivity](../dsa/graph-algorithms) | Edge classification, choosing a shortest-path algorithm, why Dijkstra fails on negative edges |
| Network flow | [CS 6363](./cs-6363-algorithms) | Tracing Ford-Fulkerson, reading off a minimum cut |
| NP-completeness | [CS 6363](./cs-6363-algorithms), [NP-hard problem families](../dsa/np-hard) | The 3-SAT to independent set reduction, proof template |

## Asymptotic notation

$f(n) = O(g(n))$ means there are constants $c > 0$ and $n_0$ with $0 \le f(n) \le c\,g(n)$ for all $n \ge n_0$; $\Omega$ flips the inequality; $\Theta$ is both. A proof names the constants. To show $5n^2 - 3n + 2 = \Theta(n^2)$: for the upper bound, $5n^2 - 3n + 2 \le 5n^2 + 2n^2 = 7n^2$ for $n \ge 1$; for the lower bound, $5n^2 - 3n + 2 \ge 5n^2 - 3n^2 = 2n^2$ for $n \ge 1$. So $c_1 = 2$, $c_2 = 7$, $n_0 = 1$.

**Ranking functions.** The limit test settles most comparisons: if $f(n)/g(n) \to 0$ then $f = o(g)$, if it tends to a positive constant then $f = \Theta(g)$. Useful facts: every polylogarithm is smaller than every polynomial ($(\log n)^k = o(n^\varepsilon)$), every polynomial is smaller than every exponential with base above 1, $\log(n!) = \Theta(n \log n)$ by Stirling, and $a^{\log_b n} = n^{\log_b a}$, so $4^{\log_2 n} = n^2$. Bases of logarithms do not matter inside $O$; bases of exponentials do ($2^n = o(3^n)$).

## Recurrences

The three methods (recursion tree, substitution, master theorem) and the general master theorem with its regularity condition are in [CS 6363](./cs-6363-algorithms). For $T(n) = a\,T(n/b) + f(n)$, compare $f(n)$ against the leaf work $n^{\log_b a}$: smaller by a polynomial factor gives $\Theta(n^{\log_b a})$, equal gives $\Theta(n^{\log_b a} \log n)$, larger by a polynomial factor (and regular) gives $\Theta(f(n))$.

The recurrences that appear on exams, with the method that solves each:

| Recurrence | Method | Answer |
|---|---|---|
| $2T(n/2) + n$ | Master, balanced | $\Theta(n \log n)$ |
| $9T(n/3) + n$ | Master, leaves dominate ($n^2$ vs $n$) | $\Theta(n^2)$ |
| $3T(n/4) + n \log n$ | Master, root dominates; regularity $3 \cdot \frac{n}{4}\log\frac{n}{4} \le \frac{3}{4} n \log n$ | $\Theta(n \log n)$ |
| $3T(n/2) + n$ | Master, leaves dominate (Karatsuba) | $\Theta(n^{\log_2 3}) \approx \Theta(n^{1.585})$ |
| $2T(n/2) + n \log n$ | Not the basic master theorem; tree: level $i$ costs $n \log(n/2^i)$ | $\Theta(n \log^2 n)$ |
| $T(n/3) + T(2n/3) + n$ | Recursion tree, uneven | $\Theta(n \log n)$ |
| $T(n/5) + T(7n/10) + n$ | Substitution ($\frac{1}{5} + \frac{7}{10} < 1$) | $\Theta(n)$ |
| $T(n - 1) + n$ | Unroll | $\Theta(n^2)$ |
| $2T(n - 1) + 1$ | Unroll | $\Theta(2^n)$ |
| $2T(\sqrt{n}) + \log n$ | Substitute $m = \log n$: $S(m) = 2S(m/2) + m$ | $\Theta(\log n \log \log n)$ |

<figure>
<svg viewBox="0 0 360 200" width="360" role="img" aria-label="Uneven recursion tree for T of n equals T of n over 3 plus T of 2n over 3 plus n. Root n. Children n over 3 and 2n over 3. Grandchildren n over 9, 2n over 9, 2n over 9 and 4n over 9. Each full level sums to n. The shortest branch ends after log base 3 of n levels, the longest after log base 3 over 2 of n levels.">
  <g fill="none" stroke="currentColor" stroke-width="1.2">
    <path d="M140 30 L70 68 M140 30 L210 68 M70 84 L35 122 M70 84 L105 122 M210 84 L175 122 M210 84 L245 122"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="140" y="24">n</text>
    <text x="70" y="80">n/3</text><text x="210" y="80">2n/3</text>
    <text x="35" y="138">n/9</text><text x="105" y="138">2n/9</text><text x="175" y="138">2n/9</text><text x="245" y="138">4n/9</text>
    <text x="315" y="12">level sum</text>
    <text x="315" y="28">n</text><text x="315" y="82">n</text><text x="315" y="138">n</text>
    <text x="140" y="172">shortest path: log base 3 of n levels</text>
    <text x="140" y="192">longest path: log base 1.5 of n levels</text>
  </g>
</svg>
<figcaption>Each full level costs n, and there are between log3 n and log1.5 n levels, so the total is Theta(n log n) from both sides.</figcaption>
</figure>

Exact solutions at powers of two make a quick sanity check. With $T(1) = 0$, $T(n) = 2T(n/2) + n \log_2 n$ solves to $n \cdot k(k+1)/2$ for $n = 2^k$, which is $\Theta(n \log^2 n)$.

```python
import math


def t_nlogn_extra(n):
    """T(1) = 0, T(n) = 2T(n/2) + n log2 n, for n a power of two."""
    return 0 if n == 1 else 2 * t_nlogn_extra(n // 2) + n * int(math.log2(n))


def t_linear_minus_one(n):
    """T(0) = 0, T(n) = T(n-1) + n."""
    return sum(range(n + 1))


def t_doubling(n):
    """T(0) = 0, T(n) = 2T(n-1) + 1 (towers of Hanoi)."""
    t = 0
    for _ in range(n):
        t = 2 * t + 1
    return t


def test_recurrence_closed_forms():
    for k in range(1, 16):
        assert t_nlogn_extra(2**k) == 2**k * k * (k + 1) // 2
    assert t_linear_minus_one(100) == 100 * 101 // 2
    assert all(t_doubling(n) == 2**n - 1 for n in range(20))
```

## Divide and conquer

Split into subproblems, solve them recursively, combine. The proof of correctness is induction on the input size; the running time is a recurrence.

**Counting inversions.** An inversion is a pair $i < j$ with $A[i] > A[j]$. Brute force is $O(n^2)$. Merge sort counts them in $O(n \log n)$: inversions are those inside the left half, those inside the right half, and those *across*, and during the merge, each time an element of the right half is taken before the remaining left elements, it forms an inversion with every one of them. $T(n) = 2T(n/2) + O(n)$.

```python
def sort_and_count(a):
    """Returns (sorted copy, number of inversions). O(n log n)."""
    if len(a) <= 1:
        return list(a), 0
    mid = len(a) // 2
    left, x = sort_and_count(a[:mid])
    right, y = sort_and_count(a[mid:])
    merged, across, i, j = [], 0, 0, 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            across += len(left) - i            # right[j] is smaller than every left[i:]
            j += 1
    merged += left[i:] + right[j:]
    return merged, x + y + across


def test_inversions():
    assert sort_and_count([2, 4, 1, 3, 5])[1] == 3             # (2,1), (4,1), (4,3)
    assert sort_and_count([4, 1, 3, 2, 5])[1] == 4
    data = [5, 3, 8, 1, 9, 2, 7]
    brute = sum(1 for i in range(len(data)) for j in range(i + 1, len(data)) if data[i] > data[j])
    assert sort_and_count(data) == (sorted(data), brute)
```

**Selection in linear time.** Median of medians splits the input into groups of 5, finds each group's median, recursively finds the median of those medians, and partitions around it. At least $3n/10$ elements fall on each side, so the recursion is $T(n) \le T(n/5) + T(7n/10) + O(n) = O(n)$. Randomized quickselect is expected $O(n)$ and is what people run in practice (see [Sorting](../dsa/sorting)).

Other standard examples: Karatsuba multiplication (three half-size products instead of four), Strassen ($7T(n/2) + O(n^2) = O(n^{2.81})$), closest pair of points ($O(n \log n)$, checking a strip of constant-many neighbors).

## Dynamic programming

The technique is taught in [Dynamic programming](../dsa/dynamic-programming). On an exam, a full DP answer has five parts, and graders look for each:

1. **Subproblem, in words.** "$\text{OPT}(j)$ is the maximum weight of compatible jobs among the first $j$ jobs in finish-time order." Without this sentence the recurrence means nothing.
2. **Recurrence**, with a one-line justification for each case.
3. **Base cases.**
4. **Evaluation order**, so every subproblem is computed before it is used, and where the final answer is.
5. **Running time and space**: number of subproblems times work per subproblem.

**Correctness** is proved by induction over the evaluation order: assuming every smaller subproblem's value is correct, the recurrence considers every possible last decision (the optimal solution either uses job $j$ or does not), so it computes the optimum.

**Worked example: weighted interval scheduling.** Jobs $(s, f, w)$ sorted by finish time; $p(j)$ is the largest index $i < j$ with $f_i \le s_j$ (the last job compatible with $j$).

$$
\text{OPT}(j) = \max\big(\text{OPT}(j - 1),\; w_j + \text{OPT}(p(j))\big), \qquad \text{OPT}(0) = 0
$$

Jobs (0, 3, 4), (1, 5, 6), (4, 6, 3), (2, 8, 9), (5, 9, 4), (7, 10, 5), (9, 12, 3), already in finish order:

| $j$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| $w_j$ | 4 | 6 | 3 | 9 | 4 | 5 | 3 |
| $p(j)$ | 0 | 0 | 1 | 0 | 2 | 3 | 5 |
| $\text{OPT}(j)$ | 4 | 6 | 7 | 9 | 10 | 12 | 13 |

The optimum is 13. Tracing back: at $j = 7$, $3 + \text{OPT}(5) = 13$ beats 12, so take job 7; at $j = 5$, $4 + \text{OPT}(2) = 10$ beats 9, take job 5; at $j = 2$, take job 2. The schedule is (1, 5), (5, 9), (9, 12). Sorting and binary search for $p$ cost $O(n \log n)$; the table is $O(n)$.

```python
import bisect


def weighted_interval_scheduling(jobs):
    """jobs: list of (start, finish, weight). Returns (best weight, chosen jobs). O(n log n)."""
    jobs = sorted(jobs, key=lambda j: j[1])
    finishes = [f for _, f, _ in jobs]
    p = [bisect.bisect_right(finishes, s, 0, i) for i, (s, _, _) in enumerate(jobs)]
    opt = [0] * (len(jobs) + 1)
    for j in range(1, len(jobs) + 1):
        opt[j] = max(opt[j - 1], jobs[j - 1][2] + opt[p[j - 1]])
    chosen, j = [], len(jobs)
    while j > 0:                                          # trace back the decisions
        if jobs[j - 1][2] + opt[p[j - 1]] >= opt[j - 1]:
            chosen.append(jobs[j - 1])
            j = p[j - 1]
        else:
            j -= 1
    return opt[-1], chosen[::-1]


def test_weighted_interval_scheduling():
    jobs = [(0, 3, 4), (1, 5, 6), (4, 6, 3), (2, 8, 9), (5, 9, 4), (7, 10, 5), (9, 12, 3)]
    assert weighted_interval_scheduling(jobs) == (13, [(1, 5, 6), (5, 9, 4), (9, 12, 3)])
    practice = [(0, 4, 3), (1, 3, 2), (3, 7, 4), (5, 8, 6), (6, 9, 3), (8, 11, 5)]
    assert weighted_interval_scheduling(practice) == (14, [(0, 4, 3), (5, 8, 6), (8, 11, 5)])
```

The other recurrences to know cold (each taught in [Dynamic programming](../dsa/dynamic-programming) or [CS 6363](./cs-6363-algorithms)):

| Problem | Subproblem | Recurrence | Time |
|---|---|---|---|
| LCS | $L(i, j)$ on prefixes | match: $L(i-1, j-1) + 1$; else $\max(L(i-1, j), L(i, j-1))$ | $O(mn)$ |
| Edit distance | $E(i, j)$ on prefixes | $\min$ of delete, insert, replace or match | $O(mn)$ |
| 0/1 knapsack | $K(i, c)$: first $i$ items, capacity $c$ | $\max(K(i-1, c), v_i + K(i-1, c - w_i))$ | $O(nW)$, pseudo-polynomial |
| Matrix chain | $M(i, j)$: cost of $A_i \cdots A_j$ | $\min_k M(i, k) + M(k+1, j) + d_{i-1} d_k d_j$ | $O(n^3)$ |
| Bellman-Ford | $d_k(v)$: at most $k$ edges | $\min(d_{k-1}(v), \min_u d_{k-1}(u) + w(u, v))$ | $O(VE)$ |
| Floyd-Warshall | $d_k(i, j)$: intermediates in $1..k$ | $\min(d_{k-1}(i, j), d_{k-1}(i, k) + d_{k-1}(k, j))$ | $O(V^3)$ |

```python
def lcs_length(a, b):
    prev = [0] * (len(b) + 1)
    for ch in a:
        cur = [0]
        for j, other in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if ch == other else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def knapsack_01(items, capacity):
    """items: list of (weight, value). One row, capacities scanned downward."""
    best = [0] * (capacity + 1)
    for w, v in items:
        for c in range(capacity, w - 1, -1):
            best[c] = max(best[c], best[c - w] + v)
    return best[capacity]


def test_classic_dps():
    assert lcs_length("ALGORITHM", "LOGARITHM") == 7       # e.g. LORITHM
    assert lcs_length("STONE", "LONGEST") == 3             # e.g. ONE
    assert knapsack_01([(2, 3), (3, 4), (4, 8), (5, 8), (9, 10)], 10) == 16
```

## Greedy algorithms and their proofs

A greedy algorithm needs a proof; most plausible greedy rules are wrong. The two proof templates (greedy stays ahead, and the exchange argument) are taught with interval scheduling in [Greedy algorithms and intervals](../dsa/greedy-and-intervals). The exchange argument, written out as exams expect:

1. Let $G$ be the greedy solution and $O$ an optimal solution that agrees with $G$ for as long as possible.
2. Find the first place they differ, and modify $O$ to make the same choice $G$ made there.
3. Show the modified $O'$ is still feasible and no worse than $O$.
4. $O'$ is optimal and agrees with $G$ for longer, contradicting the choice of $O$ (or, repeat until $O$ becomes $G$).

**Example: minimizing maximum lateness.** Jobs have lengths $t_j$ and deadlines $d_j$; schedule them back to back to minimize the largest lateness $\max(0, f_j - d_j)$. Greedy: earliest deadline first. Proof: any schedule with an **inversion** (a job scheduled before another with an earlier deadline) has an adjacent inverted pair $i, j$ with $d_j < d_i$. Swapping them leaves every other job's finish time unchanged, makes $j$ finish earlier, and makes $i$ finish at the time $j$ used to finish, $f$. Then $i$'s new lateness $f - d_i$ is less than $j$'s old lateness $f - d_j$, so the maximum does not increase. Repeating removes all inversions without making things worse, and the only schedule with no inversions (up to ties) is the greedy one.

**Huffman codes.** Build an optimal prefix code by repeatedly merging the two least frequent symbols. The key lemma is an exchange argument: in some optimal tree the two least frequent symbols are siblings at the deepest level, because swapping a deeper, more frequent symbol with a shallower, less frequent one never increases the cost $\sum f_s \cdot \text{depth}(s)$.

Worked example: frequencies A 12, B 4, C 7, D 2, E 20, F 5. Merges: D + B = 6, F + 6 = 11, C + 11 = 18, A + 18 = 30, E + 30 = 50. The total encoded length equals the sum of the merge weights, $6 + 11 + 18 + 30 + 50 = 115$ bits, against $50 \times 3 = 150$ for a fixed 3-bit code. Code lengths: E 1, A 2, C 3, F 4, D 5, B 5.

```python
import heapq
from itertools import count


def huffman_lengths(freq):
    """Returns {symbol: code length}. O(n log n) with a heap."""
    tie = count()
    heap = [(f, next(tie), {s: 0}) for s, f in freq.items()]
    heapq.heapify(heap)
    while len(heap) > 1:
        f1, _, a = heapq.heappop(heap)
        f2, _, b = heapq.heappop(heap)
        merged = {s: d + 1 for s, d in {**a, **b}.items()}    # everything moves one level deeper
        heapq.heappush(heap, (f1 + f2, next(tie), merged))
    return heap[0][2]


def test_huffman():
    freq = {"A": 12, "B": 4, "C": 7, "D": 2, "E": 20, "F": 5}
    lengths = huffman_lengths(freq)
    assert sum(freq[s] * lengths[s] for s in freq) == 115
    assert lengths == {"E": 1, "A": 2, "C": 3, "F": 4, "D": 5, "B": 5}
    practice = {"a": 10, "b": 15, "c": 30, "d": 16, "e": 29}
    assert sum(practice[s] * n for s, n in huffman_lengths(practice).items()) == 225
```

**Disproving a greedy rule** takes one counterexample. Coins {1, 3, 4} and amount 6: largest-coin-first gives 4 + 1 + 1, three coins, but 3 + 3 uses two. Interval scheduling by shortest duration fails on (0, 5), (4, 7), (6, 11): the short middle job blocks both others.

## Graph algorithms

Traversals are in [Graphs: BFS, DFS and grids](../dsa/graph-traversal); Dijkstra, topological sort, union-find and minimum spanning trees in [Graphs: shortest paths, ordering and connectivity](../dsa/graph-algorithms). What the exam adds:

- **DFS edge classification** (directed graph, by discovery and finish times): **tree** edges, **back** edges to an ancestor, **forward** edges to a descendant already finished, **cross** edges to anything else. A directed graph has a cycle if and only if DFS finds a back edge. Reverse finishing order is a topological order of a DAG.
- **Strongly connected components** in $O(V + E)$ (Kosaraju): DFS to get finish order, then DFS on the reversed graph in decreasing finish order; each tree of the second pass is one component. The component graph is a DAG.
- **MST cut property**: the lightest edge crossing any cut belongs to some MST. With distinct weights the MST is unique. Kruskal is $O(E \log E)$; Prim with a binary heap is $O(E \log V)$.

| Situation | Algorithm | Time |
|---|---|---|
| Unweighted shortest paths | BFS | $O(V + E)$ |
| Nonnegative weights, one source | Dijkstra (binary heap) | $O((V + E) \log V)$ |
| DAG, any weights | Relax in topological order | $O(V + E)$ |
| Negative weights, one source | Bellman-Ford; extra round detects a negative cycle | $O(VE)$ |
| All pairs | Floyd-Warshall | $O(V^3)$ |

**Why Dijkstra fails with a negative edge.** It finalizes the closest unfinished vertex, assuming no later path can be shorter. With $s \to a$ (1), $s \to b$ (4), $b \to a$ ($-4$), it finalizes $a$ at distance 1, but the path through $b$ costs 0.

```python
def dijkstra_finalizing(graph, source):
    """Textbook Dijkstra: a vertex is final once popped. graph: {u: [(v, w), ...]}."""
    dist, done = {source: 0}, set()
    heap = [(0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u)
        for v, w in graph.get(u, []):
            if v not in done and d + w < dist.get(v, math.inf):
                dist[v] = d + w
                heapq.heappush(heap, (d + w, v))
    return dist


def bellman_ford(graph, source):
    vertices = set(graph) | {v for edges in graph.values() for v, _ in edges}
    dist = {v: math.inf for v in vertices}
    dist[source] = 0
    for _ in range(len(vertices) - 1):
        for u, edges in graph.items():
            for v, w in edges:
                dist[v] = min(dist[v], dist[u] + w)
    for u, edges in graph.items():                           # one more round: any improvement
        for v, w in edges:                                   # means a negative cycle
            if dist[u] + w < dist[v]:
                raise ValueError("negative cycle reachable from source")
    return dist


def test_negative_edge():
    g = {"s": [("a", 1), ("b", 4)], "b": [("a", -4)]}
    assert dijkstra_finalizing(g, "s")["a"] == 1              # wrong
    assert bellman_ford(g, "s")["a"] == 0                     # right
```

Adding a constant to every edge to make weights nonnegative does not fix this: it penalizes paths with more edges and changes which path is shortest.

## Network flow

Definitions, the residual graph, Ford-Fulkerson, Edmonds-Karp and the max-flow min-cut theorem are taught in [CS 6363](./cs-6363-algorithms). On an exam you trace the algorithm and read off a cut.

<figure>
<svg viewBox="0 0 360 190" width="360" role="img" aria-label="Flow network. s to a capacity 9, s to b capacity 8, a to b capacity 2, a to c capacity 4, b to d capacity 5, c to d capacity 3, c to t capacity 10, d to t capacity 10. A dashed line separates s, a, b on the left from c, d, t on the right.">
  <defs><marker id="alg49-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <circle cx="30" cy="95" r="16"/><circle cx="115" cy="40" r="16"/><circle cx="115" cy="150" r="16"/>
    <circle cx="245" cy="40" r="16"/><circle cx="245" cy="150" r="16"/><circle cx="330" cy="95" r="16"/>
    <path d="M44 86 L100 50" marker-end="url(#alg49-arr)"/>
    <path d="M44 104 L100 140" marker-end="url(#alg49-arr)"/>
    <path d="M115 56 L115 132" marker-end="url(#alg49-arr)"/>
    <path d="M131 40 L227 40" marker-end="url(#alg49-arr)"/>
    <path d="M131 150 L227 150" marker-end="url(#alg49-arr)"/>
    <path d="M245 56 L245 132" marker-end="url(#alg49-arr)"/>
    <path d="M260 48 L316 84" marker-end="url(#alg49-arr)"/>
    <path d="M260 142 L316 106" marker-end="url(#alg49-arr)"/>
    <path d="M180 10 L180 180" stroke-dasharray="5 4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="30" y="100">s</text><text x="115" y="45">a</text><text x="115" y="155">b</text>
    <text x="245" y="45">c</text><text x="245" y="155">d</text><text x="330" y="100">t</text>
    <text x="62" y="58">9</text><text x="62" y="140">8</text><text x="125" y="98">2</text>
    <text x="160" y="32">4</text><text x="160" y="142">5</text><text x="255" y="98">3</text>
    <text x="298" y="56">10</text><text x="298" y="140">10</text>
  </g>
</svg>
<figcaption>Maximum flow 9. The dashed minimum cut separates s, a, b from c, d, t; it crosses a to c (4) and b to d (5).</figcaption>
</figure>

**Trace (Edmonds-Karp, shortest augmenting paths).** Path s, a, c, t has bottleneck 4 (edge a to c). Path s, b, d, t has bottleneck 5. Now a to c and b to d are saturated; in the residual graph, $s$ can still reach $a$ and $b$ (and $a$ reaches $b$), but nothing else. Flow value 9; the reachable set $\{s, a, b\}$ is the source side of a minimum cut, with capacity $4 + 5 = 9$. Equal values certify optimality.

```python
from collections import defaultdict, deque


def max_flow_min_cut(capacity, s, t):
    """Edmonds-Karp. capacity: {(u, v): c}. Returns (flow value, source side of a min cut). O(V E^2)."""
    residual, adj = defaultdict(int), defaultdict(set)
    for (u, v), c in capacity.items():
        residual[u, v] += c
        adj[u].add(v)
        adj[v].add(u)                                        # backward residual edge
    flow = 0
    while True:
        parent, queue = {s: None}, deque([s])
        while queue:
            u = queue.popleft()
            for v in sorted(adj[u]):
                if v not in parent and residual[u, v] > 0:
                    parent[v] = u
                    queue.append(v)
        if t not in parent:
            return flow, set(parent)                         # reachable set = min cut side
        path, v = [], t
        while parent[v] is not None:
            path.append((parent[v], v))
            v = parent[v]
        bottleneck = min(residual[e] for e in path)
        for u, v in path:
            residual[u, v] -= bottleneck
            residual[v, u] += bottleneck
        flow += bottleneck


def test_flow_examples():
    cap = {("s", "a"): 9, ("s", "b"): 8, ("a", "b"): 2, ("a", "c"): 4, ("b", "d"): 5,
           ("c", "d"): 3, ("c", "t"): 10, ("d", "t"): 10}
    assert max_flow_min_cut(cap, "s", "t") == (9, {"s", "a", "b"})
    practice = {("s", "a"): 7, ("s", "b"): 4, ("a", "b"): 3, ("a", "t"): 2, ("b", "c"): 6, ("c", "t"): 8}
    assert max_flow_min_cut(practice, "s", "t") == (8, {"s", "a", "b"})
```

**Modeling** is the other half of flow questions: bipartite matching (unit capacities from a source to the left side and from the right side to a sink), edge-disjoint paths (unit capacities, flow value equals the number of paths), vertex capacities (split each vertex into an in-node and an out-node joined by an edge of that capacity), and project selection (a minimum cut separates chosen from unchosen). Integrality: with integer capacities Ford-Fulkerson finds an integer maximum flow.

## NP-completeness

Definitions of P, NP, NP-hard and NP-complete, the Cook-Levin theorem, and the independent set to vertex cover reduction are in [CS 6363](./cs-6363-algorithms). The exam template for "prove $B$ is NP-complete":

1. **$B \in$ NP**: name the certificate and give a polynomial-time verifier.
2. **Choose a known NP-complete $A$** and give a polynomial-time construction mapping each instance of $A$ to an instance of $B$. The direction is *from* the known hard problem *to* $B$.
3. **Prove both directions**: a yes instance of $A$ gives a yes instance of $B$, and a yes instance of $B$ gives back a yes instance of $A$.

**Worked reduction: 3-SAT to independent set.** Given a formula with $m$ clauses, build a graph with one vertex per literal occurrence. Join the three vertices of each clause in a triangle, and join every pair of vertices labeled $x$ and $\lnot x$. Ask for an independent set of size $m$.

<figure>
<svg viewBox="0 0 360 170" width="360" role="img" aria-label="Three triangles, one per clause. Clause 1 has x1, x2, not x3. Clause 2 has not x1, x2, x3. Clause 3 has x1, not x2, x3. Dashed lines join complementary literals across triangles.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M60 30 L25 95 L95 95 Z"/><path d="M180 30 L145 95 L215 95 Z"/><path d="M300 30 L265 95 L335 95 Z"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1" stroke-dasharray="4 3">
    <path d="M60 30 Q120 0 180 30"/>
    <path d="M95 95 Q180 150 335 95"/>
    <path d="M95 95 Q140 120 215 95"/>
    <path d="M180 30 Q240 0 300 30"/>
    <path d="M145 95 Q205 125 265 95"/>
    <path d="M25 95 Q145 165 265 95"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="60" y="24">x1</text><text x="20" y="112">x2</text><text x="100" y="112">¬x3</text>
    <text x="180" y="24">¬x1</text><text x="140" y="112">x2</text><text x="222" y="112">x3</text>
    <text x="300" y="24">x1</text><text x="260" y="112">¬x2</text><text x="340" y="112">x3</text>
    <text x="180" y="162">pick one vertex per triangle, never both x and ¬x</text>
  </g>
</svg>
<figcaption>The graph for (x1 or x2 or not x3) and (not x1 or x2 or x3) and (x1 or not x2 or x3). Solid triangles force at most one vertex per clause; dashed edges forbid choosing a literal and its negation.</figcaption>
</figure>

- **Satisfying assignment to independent set**: in each clause pick one true literal. No two picks share a triangle, and no two are $x$ and $\lnot x$ since both cannot be true. That is $m$ independent vertices.
- **Independent set to assignment**: an independent set of size $m$ has exactly one vertex per triangle. Set each chosen literal true; this is consistent because complementary literals are adjacent. Variables not chosen can be set arbitrarily. Every clause has a true literal.
- The graph has $3m$ vertices and $O(m^2)$ edges, built in polynomial time.

```python
from itertools import combinations, product


def sat_to_graph(clauses):
    """clauses: list of tuples of nonzero ints (k means x_k, -k means not x_k)."""
    nodes = [(ci, lit) for ci, clause in enumerate(clauses) for lit in clause]
    edges = {(u, v) for u, v in combinations(nodes, 2)
             if u[0] == v[0] or u[1] == -v[1]}                # same clause, or complementary
    return nodes, edges


def has_independent_set(nodes, edges, k):
    return any(not any((u, v) in edges or (v, u) in edges for u, v in combinations(sub, 2))
               for sub in combinations(nodes, k))


def satisfiable(clauses):
    n = max(abs(l) for c in clauses for l in c)
    return any(all(any((lit > 0) == bits[abs(lit) - 1] for lit in c) for c in clauses)
               for bits in product([False, True], repeat=n))


def test_three_sat_to_independent_set():
    formulas = [
        [(1, 2, -3), (-1, 2, 3), (1, -2, 3)],                 # satisfiable
        [(1, 2), (-1, 2), (1, -2), (-1, -2)],                 # unsatisfiable (the reduction works for any CNF)
    ]
    for clauses in formulas:
        nodes, edges = sat_to_graph(clauses)
        assert satisfiable(clauses) == has_independent_set(nodes, edges, len(clauses))
```

The tests brute-force both sides, which takes exponential time; the point of the reduction is that the *construction* is polynomial. From independent set, one-line reductions reach **clique** (the same set in the complement graph) and **vertex cover** (the complement set). Other standard chains: 3-SAT to 3-coloring, vertex cover to set cover, 3-SAT to subset sum, Hamiltonian cycle to traveling salesperson.

## Common exam mistakes

- **Forgetting the regularity condition** in the root-dominates case, or applying the master theorem when $f(n)$ is not polynomially separated (such as $n \log n$ against $n$).
- **Unrolling $T(n - 1)$ recurrences with the master theorem.** It applies only to $T(n/b)$ forms.
- **A DP without the subproblem sentence**, or with a recurrence that refers to a subproblem not yet computed in the stated order.
- **Calling knapsack's $O(nW)$ polynomial.** It is pseudo-polynomial: $W$ takes $\log W$ bits.
- **A greedy proof that only shows the greedy choice is "reasonable"**. It must show an optimal solution can be transformed into the greedy one without getting worse.
- **Running Dijkstra with negative edges**, or "fixing" them by adding a constant.
- **Reading the minimum cut from the original graph** instead of from reachability in the final residual graph.
- **Reducing in the wrong direction.** Reducing your problem to SAT proves nothing about its hardness.
- **Proving only one direction** of a reduction. Both "yes maps to yes" and "yes comes back from yes" are needed.
- **Forgetting to show membership in NP** when asked for NP-completeness rather than NP-hardness.

## Explain it simply

This course is about solving problems in a way you can defend. Divide and conquer cuts a big job into halves and glues the answers back; recurrences count how much work that takes. Dynamic programming notices that the same small questions keep being asked and writes each answer down once. Greedy algorithms grab the best-looking option every time, and the proof explains why that never backfires for this particular problem. Network flow asks how much can pass through a system of pipes and finds that the answer is the tightest bottleneck. NP-completeness is the honest admission that some problems seem to have no shortcut, together with a way of showing that a new problem belongs to that club.

## Practice questions

1. Rank by growth, smallest first, marking ties: $n^2$, $2^n$, $n \log n$, $\log(n!)$, $n^{\log_2 3}$, $\sqrt{n}$, $(\log n)^3$, $n!$, $4^{\log_2 n}$.
2. Prove $n^3 - 100n^2 = \Omega(n^3)$ by giving constants.
3. Solve with the master theorem, naming the case: (a) $T(n) = 9T(n/3) + n$, (b) $T(n) = T(2n/3) + 1$, (c) $T(n) = 3T(n/4) + n \log n$.
4. Solve $T(n) = T(n - 1) + n$ and $T(n) = 2T(n - 1) + 1$.
5. Use a recursion tree to bound $T(n) = T(n/3) + T(2n/3) + n$.
6. How many inversions does [4, 1, 3, 2, 5] have? Describe how merge sort counts them and give its running time.
7. Jobs $(s, f, w)$: (0, 4, 3), (1, 3, 2), (3, 7, 4), (5, 8, 6), (6, 9, 3), (8, 11, 5). Find the maximum-weight compatible set with the weighted interval scheduling DP; show $p(j)$ and the table.
8. Give the length of the LCS of STONE and LONGEST and one LCS.
9. Knapsack capacity 10 with items (weight, value): (2, 3), (3, 4), (4, 8), (5, 8), (9, 10). What is the best value, and why is the DP for this problem not polynomial time?
10. Show that scheduling intervals by shortest duration first is not optimal for maximizing the number of non-overlapping intervals.
11. Build a Huffman code for frequencies a 10, b 15, c 30, d 16, e 29 and give the total number of bits.
12. Prove that scheduling jobs in order of increasing length minimizes the sum of completion times on one machine.
13. Give a three-vertex graph on which Dijkstra's algorithm returns a wrong distance. What does Bellman-Ford do differently?
14. If all edge weights are distinct, why is the minimum spanning tree unique?
15. Network: s to a 7, s to b 4, a to b 3, a to t 2, b to c 6, c to t 8. Find a maximum flow and a minimum cut.
16. Reduce independent set to clique and conclude that clique is NP-complete.
17. A classmate shows that a new problem X reduces to 3-SAT. What has been proved about X?
18. In the 3-SAT to independent set reduction, why are the clause triangles needed?

::: details Answers
1. $(\log n)^3 < \sqrt{n} < n \log n = \Theta(\log(n!)) < n^{\log_2 3} < n^2 = 4^{\log_2 n} < 2^n < n!$. The ties: $\log(n!) = \Theta(n \log n)$ by Stirling, and $4^{\log_2 n} = n^{\log_2 4} = n^2$.
2. For $n \ge 200$, $100 n^2 \le n^3 / 2$, so $n^3 - 100n^2 \ge n^3/2$. Constants $c = 1/2$, $n_0 = 200$.
3. (a) $n^{\log_3 9} = n^2$ dominates $n$ polynomially: case 1, $\Theta(n^2)$. (b) $a = 1$, $b = 3/2$, $n^{\log_b a} = n^0 = 1 = f(n)$: case 2, $\Theta(\log n)$. (c) $n^{\log_4 3} \approx n^{0.79}$, and $n \log n$ is larger by a polynomial factor; regularity: $3 \cdot (n/4)\log(n/4) \le (3/4) n \log n$. Case 3, $\Theta(n \log n)$.
4. $T(n) = n + (n-1) + \cdots + 1 + T(0) = \Theta(n^2)$. $T(n) = 2^n - 1$ with $T(0) = 0$, so $\Theta(2^n)$; each level of unrolling doubles the count.
5. The root costs $n$; each complete level below costs $n$ (the pieces always sum to the parent's size). The shallowest leaf is at depth $\log_3 n$ and the deepest at $\log_{3/2} n$. So the total is at least $n \log_3 n$ and at most $n \log_{3/2} n$: $\Theta(n \log n)$.
6. Four: (4, 1), (4, 3), (4, 2), (3, 2). Recursively count inversions in each half while sorting it; when merging, every time an element is taken from the right half, add the number of elements still waiting in the left half. $T(n) = 2T(n/2) + O(n) = O(n \log n)$.
7. Sorted by finish: 1 (1, 3, 2), 2 (0, 4, 3), 3 (3, 7, 4), 4 (5, 8, 6), 5 (6, 9, 3), 6 (8, 11, 5). $p = 0, 0, 1, 2, 2, 4$. OPT: 2, 3, 6, 9, 9, 14. Trace back: job 6 ($5 + \text{OPT}(4) = 14$), job 4 ($6 + \text{OPT}(2) = 9$), job 2. Schedule (0, 4), (5, 8), (8, 11), weight 14.
8. Length 3. One LCS is ONE: in STONE the letters O, N, E sit at positions 3, 4, 5, and in LONGEST at positions 2, 3, 5. No common subsequence of length 4 exists (the code above confirms the length).
9. 16, from items (4, 8) and (5, 8) with total weight 9. The table has $n \cdot W$ cells, and $W$ is a number written in $\log W$ bits, so the time is exponential in the input length: pseudo-polynomial.
10. Intervals (0, 5), (4, 7), (6, 11). Shortest first picks (4, 7), which overlaps both others, for a total of 1. Picking (0, 5) and (6, 11) gives 2.
11. Merges: a + b = 25, d + 25 = 41, e + c = 59, 41 + 59 = 100. Lengths: c 2, e 2, d 2, a 3, b 3. Total $30 \cdot 2 + 29 \cdot 2 + 16 \cdot 2 + 10 \cdot 3 + 15 \cdot 3 = 225$ bits, which also equals the sum of merge weights $25 + 41 + 59 + 100$.
12. Exchange argument. Suppose an optimal order has adjacent jobs $i$ then $j$ with $t_i > t_j$. Swapping them leaves all other completion times unchanged. Before, their completion times sum to $(S + t_i) + (S + t_i + t_j)$; after, $(S + t_j) + (S + t_j + t_i)$, which is smaller by $t_i - t_j > 0$. So an optimal order has no such pair, which means it is sorted by length.
13. $s \to a$ weight 1, $s \to b$ weight 4, $b \to a$ weight $-4$. Dijkstra finalizes $a$ at 1; the true distance is 0. Bellman-Ford never finalizes early: it relaxes every edge $V - 1$ times, so the path through $b$ is found in the second round.
14. Suppose two different MSTs $T_1$ and $T_2$ and let $e$ be the lightest edge in one but not the other, say in $T_1$. Adding $e$ to $T_2$ makes a cycle, which contains an edge $e'$ not in $T_1$; $e'$ is heavier than $e$ by the choice of $e$ and distinctness. Then $T_2 + e - e'$ is a lighter spanning tree, contradicting that $T_2$ is minimum.
15. Augment s, a, t by 2; s, b, c, t by 4; s, a, b, c, t by 2. Flow value 8. In the residual graph $s$ reaches $a$ (capacity 1 left) and $b$ (via $a$ to $b$, 1 left), but $a \to t$ and $b \to c$ are saturated. Minimum cut $\{s, a, b\}$ versus $\{c, t\}$, capacity $2 + 6 = 8$.
16. $S$ is independent in $G$ if and only if $S$ is a clique in the complement graph $\bar{G}$. Map $(G, k)$ to $(\bar{G}, k)$ in $O(V^2)$ time. Clique is in NP (check all pairs of the given set), and independent set is NP-complete, so clique is NP-complete.
17. Only that X is in NP (or at least no harder than 3-SAT). Hardness would need a reduction from 3-SAT, or another NP-complete problem, to X.
18. They limit the independent set to one literal per clause, so a set of size $m$ must use every clause exactly once. Without them, an independent set could take several literals from one clause and none from another, and its size would no longer certify that every clause is satisfied.
:::

## Further reading

- [Algorithms](https://jeffe.cs.illinois.edu/teaching/algorithms/) by Jeff Erickson (Creative Commons). Free textbook used by UT Dallas sections; strong chapters on recursion, DP, greedy proofs, flow and NP-hardness.
- [MIT OpenCourseWare 6.046J Design and Analysis of Algorithms](https://ocw.mit.edu/courses/6-046j-design-and-analysis-of-algorithms-spring-2015/). Free lectures on divide and conquer, greedy, flow and complexity.
- [MIT OpenCourseWare 6.006 Introduction to Algorithms](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/). Free lectures on graph algorithms and dynamic programming.
- [Open Data Structures](https://opendatastructures.org/) by Pat Morin (Creative Commons). Analysis of the data structures that the algorithms rely on.
- In this book: [CS 6363](./cs-6363-algorithms), [Dynamic programming](../dsa/dynamic-programming), [Greedy algorithms and intervals](../dsa/greedy-and-intervals), [NP-hard problem families](../dsa/np-hard).
