---
title: "CS 6363: Design and Analysis of Computer Algorithms"
description: "UT Dallas CS 6363 Algorithms study guide: recurrences, divide and conquer, DP and greedy, amortized analysis, network flow and NP-completeness."
seoTitle: "CS 6363 Algorithms (UT Dallas): study guide"
---

# CS 6363: Design and Analysis of Computer Algorithms

## Where this fits

CS 6363 at UT Dallas is the graduate algorithms course: asymptotic notation and recurrences, divide and conquer, dynamic programming, greedy algorithms, graph algorithms including network flow, and NP-completeness. Compared with interview preparation, the emphasis shifts from "find an algorithm" to "**prove** it is correct and **prove** how fast it is".

Most of the techniques are taught in the data structures and algorithms chapters. This page maps the course onto them and teaches the topics that live only here: proving bounds, amortized analysis, network flow and NP-completeness.

| Course topic | Where it is taught |
|---|---|
| Asymptotic notation, proofs of bounds | [Big-O and complexity analysis](../dsa/big-o); proof technique on this page |
| Induction and proof techniques | [Discrete math and proofs](../math/discrete-math) |
| Recurrences, recursion trees, the master theorem | [Discrete math and proofs](../math/discrete-math); substitution and the general master theorem on this page |
| Divide and conquer | [Sorting](../dsa/sorting), [Binary search](../dsa/binary-search), [Recursion and the call stack](../dsa/recursion) |
| Dynamic programming | [Dynamic programming](../dsa/dynamic-programming) |
| Greedy algorithms and exchange arguments | [Greedy algorithms and intervals](../dsa/greedy-and-intervals) |
| Shortest paths, MSTs, topological sort, union-find | [Graphs: shortest paths, ordering and connectivity](../dsa/graph-algorithms) |
| Amortized analysis (the three methods) | This page, after the intuition in [Big-O](../dsa/big-o) |
| Network flow | This page |
| NP-completeness and reductions | This page; problem families in [NP-hard problem families](../dsa/np-hard) |

## Proving bounds

### The definitions, used as proof obligations

The [Big-O chapter](../dsa/big-o) gives the definitions. In this course they are things you must *prove*, so it helps to read each one as a game against a skeptic.

- $f(n) = O(g(n))$: there exist constants $c > 0$ and $n_0$ such that $f(n) \le c\,g(n)$ for all $n \ge n_0$. To prove it, **you** pick $c$ and $n_0$, then show the inequality for every larger $n$.
- $f(n) = \Omega(g(n))$: there exist $c > 0$ and $n_0$ with $f(n) \ge c\,g(n)$ for all $n \ge n_0$.
- $f(n) = \Theta(g(n))$: both. The function is sandwiched between two multiples of $g$.

**Example.** Claim: $3n^2 + 10n + 5 = \Theta(n^2)$. Upper bound: for $n \ge 1$, $10n \le 10n^2$ and $5 \le 5n^2$, so the sum is at most $18n^2$; take $c = 18$, $n_0 = 1$. Lower bound: the sum is at least $3n^2$ for all $n \ge 1$. Done. To *disprove* a bound, show that no constant works: $n^2 \ne O(n)$ because $n^2 \le cn$ fails as soon as $n > c$, whatever $c$ the skeptic picks.

A useful shortcut: if $\lim_{n \to \infty} f(n)/g(n)$ is a positive constant, then $f = \Theta(g)$; if it is 0, then $f = O(g)$ but not $\Omega(g)$. This is how you show, for instance, that $\log n = O(n^{\varepsilon})$ for every $\varepsilon > 0$.

### Recurrences: three methods

A divide-and-conquer algorithm's running time is a recurrence. [Discrete math and proofs](../math/discrete-math) shows how to unroll one and states the master theorem for polynomial $f$. The full toolkit has three methods.

**1. Recursion tree.** Draw the calls, write the work done outside the recursive calls at each node, sum each level, then sum the levels. It is how you *guess* the answer.

<figure>
<svg viewBox="0 0 360 200" width="360" role="img" aria-label="Recursion tree for T of n equals 2 T of n over 2 plus n. The root does n work. Two children each do n over 2. Four grandchildren each do n over 4. Every level sums to n, and there are log n levels.">
  <g fill="none" stroke="currentColor" stroke-width="1.2">
    <path d="M130 34 L70 70 M130 34 L190 70 M70 86 L40 122 M70 86 L100 122 M190 86 L160 122 M190 86 L220 122"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="130" y="28">n</text>
    <text x="70" y="82">n/2</text><text x="190" y="82">n/2</text>
    <text x="40" y="138">n/4</text><text x="100" y="138">n/4</text><text x="160" y="138">n/4</text><text x="220" y="138">n/4</text>
    <text x="130" y="166">…</text>
    <text x="130" y="192">n leaves of size 1</text>
    <text x="310" y="12">level sum</text>
    <text x="310" y="28">n</text><text x="310" y="82">n</text><text x="310" y="138">n</text><text x="310" y="192">n</text>
  </g>
</svg>
<figcaption>The recursion tree of T(n) = 2T(n/2) + n. Every level does n work in total and there are log2 n levels, which suggests a total of n log n.</figcaption>
</figure>

**2. Substitution (induction).** Guess the form, then prove it by induction, choosing constants as the proof demands. Claim: $T(n) = 2T(\lfloor n/2 \rfloor) + n$ satisfies $T(n) \le c\,n \log_2 n$ for $n \ge 2$. Assume it holds for $\lfloor n/2 \rfloor$. Then

$$
T(n) \le 2c \tfrac{n}{2} \log_2 \tfrac{n}{2} + n = c\,n \log_2 n - c\,n + n \le c\,n \log_2 n \quad \text{whenever } c \ge 1 .
$$

The base cases fix how large $c$ must be. Two classic pitfalls: proving $T(n) \le cn + n$ and concluding $O(n)$ (the inductive hypothesis must be proved in *exactly* the form assumed, and $cn + n$ is not $\le cn$), and forgetting the base cases.

**3. The master theorem.** For $T(n) = a\,T(n/b) + f(n)$ with $a \ge 1$ and $b > 1$, compare $f(n)$ with $n^{\log_b a}$, the total work at the leaves:

| Case | Condition | Result |
|---|---|---|
| Leaves dominate | $f(n) = O(n^{\log_b a - \varepsilon})$ for some $\varepsilon > 0$ | $\Theta(n^{\log_b a})$ |
| Balanced | $f(n) = \Theta(n^{\log_b a})$ | $\Theta(n^{\log_b a} \log n)$ |
| Root dominates | $f(n) = \Omega(n^{\log_b a + \varepsilon})$ and $a f(n/b) \le k f(n)$ for some $k < 1$ | $\Theta(f(n))$ |

The general form adds two things to the polynomial version. The gap must be **polynomial** (by a factor $n^{\varepsilon}$), so $T(n) = 2T(n/2) + n \log n$ falls between cases and the basic theorem does not apply (its answer, $\Theta(n \log^2 n)$, comes from the tree). And case 3 needs the **regularity condition**, which says the work really does shrink going down the tree.

```python
import math


def master_theorem(a, b, d):
    """Solve T(n) = a T(n/b) + Theta(n^d). Returns the Theta bound as a string."""
    critical = math.log(a, b)
    if math.isclose(d, critical):
        return f"n^{d} log n"
    return f"n^{critical:g}" if d < critical else f"n^{d}"


def exact_merge_cost(n):
    """T(1) = 0, T(n) = 2 T(n/2) + n for n a power of two."""
    return 0 if n == 1 else 2 * exact_merge_cost(n // 2) + n


def test_recurrences():
    assert master_theorem(2, 2, 1) == "n^1 log n"          # merge sort
    assert master_theorem(1, 2, 0) == "n^0 log n"          # binary search: Theta(log n)
    assert master_theorem(8, 2, 2) == "n^3"                # naive recursive matrix multiply
    assert master_theorem(7, 2, 2).startswith("n^2.807")   # Strassen
    assert master_theorem(2, 2, 2) == "n^2"                # root dominates
    for k in range(1, 15):
        n = 2 ** k
        assert exact_merge_cost(n) == n * k                # exactly n log2 n, as the tree predicted
```

## Amortized analysis

### Intuition

Some operations are usually cheap and occasionally expensive. Appending to a dynamic array is $O(1)$ until the array is full, and then it copies everything. Calling that "$O(n)$ per append" is true and useless. **Amortized analysis** bounds the total cost of *any sequence* of $n$ operations and divides by $n$. It is a worst-case guarantee about the sequence, with no probability involved, which makes it different from average-case analysis.

### Three methods, one example

The example: a dynamic array that doubles its capacity when full. Inserting into a full array of size $k$ costs $k$ copies plus 1.

**Aggregate method.** Add up everything. Over $n$ appends, copies happen at sizes $1, 2, 4, \dots$, which sum to less than $2n$. Add $n$ for the writes themselves: total under $3n$, so $O(1)$ amortized per append.

**Accounting method.** Charge each operation a fixed fee that may exceed its real cost, and bank the surplus as credit stored on the data structure. Charge 3 per append: 1 pays for writing the element, 1 is saved to pay for moving that element at the next resize, and 1 is saved to pay for moving one of the older elements that has no credit left. When the array of size $k$ fills, the $k/2$ elements added since the last resize hold 2 credits each, which is exactly the $k$ needed. The bank balance never goes negative, so the total real cost is at most $3n$.

**Potential method.** Define a function $\Phi$ from the state of the data structure to a non-negative number, the "stored energy". The amortized cost of an operation is its real cost plus the change in potential:

$$
\hat{c}_i = c_i + \Phi(D_i) - \Phi(D_{i-1})
$$

Summing over a sequence, the potential terms telescope, so if $\Phi$ starts at 0 and never goes negative, the total amortized cost is an upper bound on the total real cost. For the array take $\Phi = 2 \cdot \text{size} - \text{capacity}$. (Define $\Phi = 0$ for the empty array; after that the array is always at least half full, so $\Phi \ge 0$.) An ordinary append costs 1 and raises $\Phi$ by 2: amortized 3. A resizing append at size $k$ costs $k + 1$, and $\Phi$ goes from $k$ to $2$, a drop of $k - 2$: amortized $(k + 1) - (k - 2) = 3$. The expensive operation is paid for by the potential that cheap operations built up.

```python
def total_append_cost(n):
    """Real cost of n appends to a doubling array: 1 per write plus 1 per element copied."""
    size, capacity, cost = 0, 1, 0
    for _ in range(n):
        if size == capacity:
            cost += size                 # copy everything into the new array
            capacity *= 2
        cost += 1
        size += 1
    return cost


def test_amortized_constant():
    for n in [1, 2, 3, 100, 1000, 12345]:
        assert total_append_cost(n) <= 3 * n          # the bound all three methods prove
    assert total_append_cost(1025) - total_append_cost(1024) == 1025   # yet one append can cost Theta(n)
```

The same reasoning shows that [union-find](../dsa/graph-algorithms) operations are nearly constant amortized and that a queue built from two stacks has $O(1)$ amortized operations.

## Network flow

[Advanced graph algorithms](../dsa/advanced-graphs) proves the Edmonds-Karp bound and covers Dinic and bipartite matching with code.

### Intuition

Picture a network of pipes, each with a maximum rate, connecting a **source** $s$ to a **sink** $t$. How much can flow from $s$ to $t$ per second? The question looks narrow, and it is one of the most reusable tools in algorithms: matching people to jobs, routing, scheduling and image segmentation all reduce to it.

### Definitions

A **flow network** is a directed graph where each edge $(u, v)$ has a **capacity** $c(u, v) \ge 0$. A **flow** assigns each edge a value $f(u, v)$ such that:

- **Capacity:** $0 \le f(u, v) \le c(u, v)$.
- **Conservation:** at every vertex except $s$ and $t$, flow in equals flow out.

The **value** of the flow is the net amount leaving $s$.

### Ford-Fulkerson and the residual graph

The obvious greedy idea, "find a path with spare capacity and push flow along it, repeat", gets stuck, because an early choice can block a better one. The fix is to allow flow to be **undone**.

The **residual graph** records what changes are still possible. For each edge with capacity $c$ and current flow $f$ it contains:

- a forward edge with residual capacity $c - f$ (room to push more), and
- a backward edge with residual capacity $f$ (flow that could be cancelled).

An **augmenting path** is any path from $s$ to $t$ in the residual graph. The **Ford-Fulkerson method** is: while an augmenting path exists, find its bottleneck (the smallest residual capacity on it) and push that much flow along it. Pushing along a backward edge reduces the flow on the original edge, which is how earlier mistakes get corrected.

With integer capacities each augmentation raises the flow by at least 1, so the method stops after at most $|f^*|$ rounds, giving $O(E \cdot |f^*|)$. That depends on the size of the numbers, which is bad. **Edmonds-Karp** is Ford-Fulkerson with one rule added: always pick the *shortest* augmenting path, found by [BFS](../dsa/graph-traversal). That bounds the number of augmentations by $O(VE)$, for a total of $O(VE^2)$ regardless of capacities.

<figure>
<svg viewBox="0 0 360 200" width="360" role="img" aria-label="Flow network. Source s has edges to a with capacity 10 and to b with capacity 5. Edge a to b has capacity 15. Edge a to t has capacity 5 and edge b to t has capacity 10.">
  <defs><marker id="flow-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <circle cx="30" cy="100" r="16"/><circle cx="180" cy="40" r="16"/><circle cx="180" cy="160" r="16"/><circle cx="330" cy="100" r="16"/>
    <path d="M45 92 L163 47 M45 108 L163 153 M180 56 L180 142 M195 47 L313 92 M195 153 L313 108" marker-end="url(#flow-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="14" text-anchor="middle">
    <text x="30" y="105">s</text><text x="180" y="45">a</text><text x="180" y="165">b</text><text x="330" y="105">t</text>
    <text x="96" y="58">10</text><text x="96" y="152">5</text><text x="196" y="104">15</text><text x="264" y="58">5</text><text x="264" y="152">10</text>
  </g>
</svg>
<figcaption>The network used in the code below. The maximum flow is 15: 5 along s, a, t and 10 into b (5 from s directly, 5 from a) and on to t. Two cuts have capacity 15 and so are minimum: the one with only s on the source side (10 + 5), and the one with s, a and b on the source side (5 + 10). Putting s and a on the source side gives a cut of capacity 5 + 15 + 5 = 25.</figcaption>
</figure>

```python
from collections import deque


def max_flow(capacity, source, sink):
    """Edmonds-Karp. capacity: dict of dicts, capacity[u][v] = c. Returns (value, residual graph)."""
    residual = {u: dict(edges) for u, edges in capacity.items()}
    for u, edges in capacity.items():
        for v in edges:
            residual.setdefault(v, {}).setdefault(u, 0)       # backward edges start at 0
    total = 0
    while True:
        parent, queue = {source: None}, deque([source])
        while queue and sink not in parent:                   # BFS for a shortest augmenting path
            u = queue.popleft()
            for v, room in residual[u].items():
                if room > 0 and v not in parent:
                    parent[v] = u
                    queue.append(v)
        if sink not in parent:
            return total, residual
        path, v = [], sink
        while parent[v] is not None:
            path.append((parent[v], v))
            v = parent[v]
        bottleneck = min(residual[u][v] for u, v in path)
        for u, v in path:
            residual[u][v] -= bottleneck                      # use up forward capacity
            residual[v][u] += bottleneck                      # and allow it to be undone later
        total += bottleneck


def min_cut_side(residual, source):
    """Vertices still reachable from the source in the final residual graph."""
    seen, stack = {source}, [source]
    while stack:
        u = stack.pop()
        for v, room in residual[u].items():
            if room > 0 and v not in seen:
                seen.add(v)
                stack.append(v)
    return seen


NETWORK = {"s": {"a": 10, "b": 5}, "a": {"b": 15, "t": 5}, "b": {"t": 10}, "t": {}}


def test_max_flow_equals_min_cut():
    value, residual = max_flow(NETWORK, "s", "t")
    assert value == 15
    side = min_cut_side(residual, "s")
    cut_capacity = sum(c for u in side for v, c in NETWORK[u].items() if v not in side)
    assert cut_capacity == value                              # max-flow min-cut theorem
```

### The max-flow min-cut theorem

An **$s$-$t$ cut** splits the vertices into a set $S$ containing $s$ and a set $T$ containing $t$. Its **capacity** is the total capacity of edges going from $S$ to $T$.

Every unit of flow has to cross from $S$ to $T$ somewhere, so the value of *any* flow is at most the capacity of *any* cut. The theorem says the bound is tight:

> The maximum value of a flow equals the minimum capacity of a cut.

**Why.** When Ford-Fulkerson stops, there is no augmenting path. Let $S$ be the set of vertices reachable from $s$ in the residual graph, so $t \notin S$. Every original edge from $S$ to $T$ must be full (otherwise its forward residual edge would extend $S$), and every edge from $T$ to $S$ must carry zero flow (otherwise its backward residual edge would extend $S$). So the net flow across this cut equals its capacity. A flow that equals a cut's capacity cannot be improved, and no cut can be smaller. The proof also shows the algorithm is correct, and tells you how to *find* a minimum cut: it is the set the test above computes.

A further consequence, the **integrality theorem**: if all capacities are integers, there is a maximum flow in which every edge carries an integer amount.

### Modeling with flow: bipartite matching

Given applicants, jobs, and a list of which applicant can do which job, assign as many applicants as possible, one job each. Build a network: source to every applicant with capacity 1, applicant to each job they can do with capacity 1, every job to the sink with capacity 1. An integer flow picks a set of applicant-job edges in which no applicant and no job is used twice, which is a matching, so the maximum flow equals the maximum matching.

```python
def max_bipartite_matching(can_do):
    """can_do: applicant -> list of jobs. Returns the size of a maximum matching."""
    network = {"source": {}, "sink": {}}
    for applicant, jobs in can_do.items():
        network["source"][("A", applicant)] = 1
        network[("A", applicant)] = {("J", job): 1 for job in jobs}
        for job in jobs:
            network.setdefault(("J", job), {})["sink"] = 1
    return max_flow(network, "source", "sink")[0]


def test_matching():
    assert max_bipartite_matching({"ann": ["x", "y"], "bob": ["x"], "cy": ["y", "z"]}) == 3
    assert max_bipartite_matching({"ann": ["x"], "bob": ["x"], "cy": ["x"]}) == 1    # three people, one job
```

This is the general pattern for flow problems: the work is in building the network so that flows correspond to solutions. Other standard reductions include edge-disjoint paths, project selection and image segmentation (both as minimum cuts).

## NP-completeness

### Intuition

Sorting, shortest paths and maximum flow have fast algorithms. For thousands of other natural problems, such as scheduling with conflicts, optimal routing through many cities, or packing, nobody has found one, despite decades of trying. NP-completeness theory does not prove these problems are hard. It proves something almost as useful: **they are all the same problem in disguise.** A fast algorithm for any one of them would give a fast algorithm for all of them. Recognizing that a problem belongs to this family tells you to stop looking for an exact polynomial algorithm and change strategy.

### The classes

The theory is stated for **decision problems** (yes or no answers). "Is there a tour of length at most $k$?" stands in for "find the shortest tour".

- **P**: problems solvable in polynomial time.
- **NP**: problems where a yes answer can be **verified** in polynomial time, given a suitable **certificate**. For "is this formula satisfiable?" the certificate is a satisfying assignment, which is easy to check. NP stands for nondeterministic polynomial time, not "non-polynomial".
- **NP-hard**: at least as hard as every problem in NP.
- **NP-complete**: in NP *and* NP-hard. The hardest problems in NP.

P is contained in NP, since solving a problem is one way of verifying it. Whether **P = NP**, that is, whether every problem whose solutions can be checked quickly can also be solved quickly, is the central open question of computer science. Almost everyone believes the answer is no.

### Reductions

A **polynomial-time reduction** from problem $A$ to problem $B$, written $A \le_p B$, is a polynomial-time function that converts any instance of $A$ into an instance of $B$ with the same yes or no answer. It means "$A$ is no harder than $B$": a fast algorithm for $B$ would give one for $A$.

Reductions are used in the contrapositive direction. If $A$ is known to be hard and $A \le_p B$, then $B$ is hard too. To prove a new problem $B$ is NP-complete:

1. Show $B$ is in NP: describe a certificate and a polynomial-time check.
2. Pick a known NP-complete problem $A$ and give a polynomial-time reduction **from $A$ to $B$**.
3. Prove the reduction is correct in both directions: yes instances map to yes instances, and no instances to no instances.

The direction in step 2 is the most common mistake in the subject. Reducing your problem *to* SAT shows only that your problem is no harder than SAT, which is true of everything in NP.

The chain has to start somewhere. The **Cook-Levin theorem** proves from first principles that **SAT** (is a Boolean formula satisfiable?) is NP-complete, by encoding the computation of any polynomial-time verifier as a formula. From SAT, reductions fan out: 3-SAT, independent set, vertex cover, clique, Hamiltonian cycle, traveling salesman, subset sum, knapsack, graph 3-coloring, and many more.

### A complete example

An **independent set** is a set of vertices with no edge between any two. A **vertex cover** is a set of vertices that touches every edge. The decision problems ask for an independent set of size at least $k$, or a vertex cover of size at most $k$.

**Claim.** In a graph with vertex set $V$, a set $S$ is independent if and only if $V - S$ is a vertex cover.

**Proof.** $S$ is independent means no edge has both ends in $S$, which means every edge has at least one end in $V - S$, which means $V - S$ covers every edge.

So "does $G$ have an independent set of size at least $k$?" has the same answer as "does $G$ have a vertex cover of size at most $|V| - k$?". The reduction leaves the graph alone and changes only the number. It runs in polynomial time and is correct in both directions, so Independent Set $\le_p$ Vertex Cover. Since Independent Set is NP-complete and Vertex Cover is clearly in NP (the certificate is the cover), Vertex Cover is NP-complete.

```python
from itertools import combinations


def is_independent(edges, chosen):
    return not any(u in chosen and v in chosen for u, v in edges)


def is_vertex_cover(edges, chosen):
    return all(u in chosen or v in chosen for u, v in edges)       # a polynomial-time verifier


def test_independent_set_reduces_to_vertex_cover():
    vertices = set("abcde")
    edges = [("a", "b"), ("b", "c"), ("c", "d"), ("d", "e"), ("e", "a"), ("a", "c")]
    for size in range(len(vertices) + 1):
        for subset in map(set, combinations(sorted(vertices), size)):
            assert is_independent(edges, subset) == is_vertex_cover(edges, vertices - subset)
    best_independent = max(len(s) for r in range(6) for s in map(set, combinations(sorted(vertices), r))
                           if is_independent(edges, s))
    best_cover = min(len(s) for r in range(6) for s in map(set, combinations(sorted(vertices), r))
                     if is_vertex_cover(edges, s))
    assert best_independent + best_cover == len(vertices)          # 2 + 3 = 5
```

Notice the asymmetry in that code: *checking* a proposed cover is one pass over the edges, while *finding* the best one tried every subset. That gap between verifying and solving is what the P versus NP question is about.

### What to do with an NP-hard problem

Proving hardness is the start of the engineering, not the end.

- **Exploit small inputs.** Exponential algorithms are fine for small $n$: backtracking with pruning, [branch and bound](../dsa/branch-and-bound), bitmask DP.
- **Exploit special structure.** Many hard problems are easy on trees, on bipartite graphs, or when some parameter is small. Knapsack has an $O(nW)$ dynamic program, which is **pseudo-polynomial**: polynomial in the *value* $W$ but exponential in the number of bits needed to write it.
- **Approximate.** An **approximation algorithm** runs in polynomial time with a provable guarantee. Taking both endpoints of every edge in a maximal matching gives a vertex cover at most twice the optimum.
- **Use heuristics or solvers.** Local search, simulated annealing, and industrial SAT and integer programming solvers handle enormous practical instances with no worst-case guarantee.

The interview-facing view of these problem families is in [NP-hard problem families](../dsa/np-hard). What lies beyond NP-hardness, problems that no algorithm can solve at all, is in [Automata and computability](../systems-and-theory/automata-theory).

## Common traps

- **Reading amortized as average-case.** Amortized bounds hold for every sequence of operations, with no randomness assumed.
- **Applying the master theorem where it does not fit.** It needs equal-size subproblems of the form $aT(n/b) + f(n)$.
- **Forgetting backward edges.** Without the residual graph, greedy path-pushing gets stuck below the maximum.
- **Quoting Ford-Fulkerson as polynomial.** Its bound depends on the flow value. Edmonds-Karp's $O(VE^2)$ does not.
- **Saying NP means "not polynomial".** It means verifiable in polynomial time. Everything in P is in NP.
- **Reducing in the wrong direction.** To show $B$ is hard, reduce a known hard problem *to* $B$.
- **Proving only one direction of a reduction.** Yes must map to yes *and* no to no.
- **Calling an $O(nW)$ algorithm polynomial.** It is pseudo-polynomial.
- **Confusing NP-hard with undecidable.** NP-hard problems can be solved, just not quickly as far as anyone knows.

## Explain it simply

This course is about being certain. It is one thing to write a program that seems fast and seems right, and another to prove it will be fast and right on every input. Three ideas stand out.

First, some operations are cheap almost always and expensive once in a while, and it is fair to spread the occasional big cost over the many cheap ones. Second, a surprising number of problems, such as assigning people to jobs, are secretly questions about how much water can get through a network of pipes, and that question has an efficient answer. Third, there is a large family of puzzles for which checking a proposed answer is easy and finding one seems to need trying a huge number of possibilities, and all of them are linked: crack one and you have cracked them all.

**Analogy.** Amortized cost is a transit pass: one large payment at the start of the month, then every ride is free, so the cost *per ride* is small even though one moment was expensive. Max-flow min-cut is traffic leaving a city: no matter how many roads there are, the number of cars that can get out per hour is set by the narrowest set of bridges you must cross, and that bottleneck is exactly the limit. NP-completeness is a jigsaw puzzle: if someone hands you a finished one you can confirm it is right at a glance, but that says nothing about how long it would take you to assemble it.

## Practice questions

1. Solve $T(n) = 4T(n/2) + n$ and $T(n) = 2T(n/2) + n$ with the master theorem.
2. What is the difference between amortized and average-case analysis?
3. Use the accounting method to argue that appending to a doubling array is $O(1)$ amortized.
4. In the potential method, why must the potential never fall below its starting value?
5. What is the residual graph, and what do its backward edges allow?
6. What does Edmonds-Karp change about Ford-Fulkerson, and what running time results?
7. State the max-flow min-cut theorem and explain how to find a minimum cut after computing a maximum flow.
8. How do you reduce bipartite matching to maximum flow?
9. Define P, NP, NP-hard and NP-complete.
10. What are the steps of an NP-completeness proof? In which direction does the reduction go?
11. Show that Independent Set reduces to Vertex Cover.
12. Why is the $O(nW)$ knapsack algorithm not a polynomial-time algorithm?

::: details Answers
1. First: $n^{\log_2 4} = n^2$ dominates $f(n) = n$, so $T(n) = \Theta(n^2)$. Second: $n^{\log_2 2} = n$ matches $f(n)$, so $T(n) = \Theta(n \log n)$.
2. Amortized analysis bounds the total cost of the worst possible sequence of operations, divided by the number of operations. Average-case analysis takes an expectation over a probability distribution on inputs.
3. Charge 3 per append: 1 for the write, 2 saved as credit. When an array of size $k$ fills, the $k/2$ elements added since the last resize carry 2 credits each, totaling $k$, which pays for copying all $k$ elements. Credit never goes negative, so $n$ appends cost at most $3n$.
4. The total real cost equals the total amortized cost minus the net change in potential. If the potential ends at least as high as it started, the amortized total is an upper bound on the real total.
5. A graph with, for each edge, a forward edge of capacity $c - f$ and a backward edge of capacity $f$. Backward edges let an augmenting path cancel flow that was sent earlier, so early choices can be corrected.
6. It always augments along a shortest path (fewest edges), found by BFS. That limits the number of augmentations to $O(VE)$, giving $O(VE^2)$ independent of the capacities.
7. The maximum flow value equals the minimum cut capacity. After the algorithm ends, the set of vertices reachable from the source in the residual graph is the source side of a minimum cut.
8. Add a source with a capacity-1 edge to every left vertex, a capacity-1 edge from every right vertex to a sink, and capacity 1 on the original edges directed left to right. The maximum flow value equals the maximum matching size, and by integrality the saturated middle edges form the matching.
9. P: solvable in polynomial time. NP: yes answers verifiable in polynomial time with a certificate. NP-hard: every problem in NP reduces to it in polynomial time. NP-complete: both in NP and NP-hard.
10. Show the problem is in NP; choose a known NP-complete problem and give a polynomial-time reduction from it to the new problem; prove yes instances map to yes instances and no to no. The reduction goes *from* the known hard problem *to* the new one.
11. $S$ is independent exactly when $V - S$ is a vertex cover, so $G$ has an independent set of size at least $k$ if and only if it has a vertex cover of size at most $|V| - k$. Map $(G, k)$ to $(G, |V| - k)$.
12. The input size of $W$ is $\log W$ bits, so $W$ itself is exponential in the input length. The running time is polynomial in the numeric value but not in the size of the input.
:::

## Suggested problems

- [1947. Maximum Compatibility Score Sum](https://leetcode.com/problems/maximum-compatibility-score-sum/) (assignment; small enough for bitmask DP)
- [232. Implement Queue using Stacks](https://leetcode.com/problems/implement-queue-using-stacks/) (amortized $O(1)$)
- [785. Is Graph Bipartite?](https://leetcode.com/problems/is-graph-bipartite/)
- [416. Partition Equal Subset Sum](https://leetcode.com/problems/partition-equal-subset-sum/) (pseudo-polynomial DP for an NP-complete problem)
- [1349. Maximum Students Taking Exam](https://leetcode.com/problems/maximum-students-taking-exam/) (solvable by bipartite matching)

## Further reading

- [Algorithms](https://jeffe.cs.illinois.edu/teaching/algorithms/) by Jeff Erickson (Creative Commons). Free textbook with excellent chapters on maximum flow, applications of flow, and NP-hardness.
- [MIT OpenCourseWare 6.046J Design and Analysis of Algorithms](https://ocw.mit.edu/courses/6-046j-design-and-analysis-of-algorithms-spring-2015/). Free lectures on amortization, network flow and complexity.
- [MIT OpenCourseWare 6.006 Introduction to Algorithms](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/). Free lectures covering the prerequisite material.
- [Open Data Structures](https://opendatastructures.org/) by Pat Morin (Creative Commons). Amortized analysis of array-based structures worked out in detail.
- [A compendium of NP optimization problems](https://www.csc.kth.se/~viggo/problemlist/) edited by Crescenzi and Kann. A catalog of known hard problems and their approximability.
