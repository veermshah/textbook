---
title: "NP-hard problem families"
description: "What NP-hard means, how reductions work, the set packing, set cover, exact cover and knapsack families, and the practical options when you meet one."
---

# NP-hard problem families

A problem is **NP-hard** if every problem in NP can be reduced to it in polynomial time, so a fast algorithm for it would give fast algorithms for all of them; none is known. This chapter covers the common NP-hard families (set packing, set cover, exact cover, knapsack) and what to do in practice when you meet one.

## Where this fits

Every chapter so far ended with an efficient algorithm. This one is about problems for which nobody has ever found one, and for which there is strong reason to think none exists. Knowing about them is practical knowledge. It tells you when to stop searching for a clever polynomial algorithm and choose a different goal: small inputs, special structure, or an approximate answer.

The tools for coping come from earlier chapters: [backtracking](./backtracking) and [branch and bound](./branch-and-bound) for exact answers on small inputs, [bitmasks](./bit-manipulation) and [dynamic programming](./dynamic-programming) over subsets, and [greedy algorithms](./greedy-and-intervals) for approximations. The theory behind the definitions is developed in the [CS 6363 algorithms course notes](../coursework/cs-6363-algorithms) and [Automata theory](../systems-and-theory/automata-theory). This chapter is the working programmer's version.

## Easy to check, hard to find

Take a filled-in Sudoku grid. Checking that it is valid takes a moment: scan each row, column and box. Finding the solution from a blank grid is far harder. That gap between **checking** an answer and **finding** one is what the theory is about.

To make it precise, complexity theory works with **decision problems**, whose answer is yes or no. Optimization problems are converted by adding a threshold: "is there a selection worth at least $k$?" instead of "what is the best selection?". If you can answer the threshold question quickly you can find the optimum by [binary search](./binary-search) on $k$, so little is lost.

- **P** is the class of decision problems that can be **solved** in polynomial time, meaning $O(n^c)$ for some constant $c$, where $n$ is the size of the input.
- **NP** is the class of decision problems where a "yes" answer can be **verified** in polynomial time, given a suitable piece of evidence called a **certificate**. For Sudoku the certificate is the filled grid. For "is there a selection worth at least $k$?" it is the selection.

NP does **not** stand for "not polynomial". It stands for nondeterministic polynomial time. Every problem in P is also in NP: if you can solve it quickly, you can verify by solving. Whether P and NP are actually the same class is the famous open question. Almost everyone expects that they differ, but no proof exists.

### Reductions: comparing difficulty

A **reduction** from problem A to problem B is a polynomial-time translation that turns any instance of A into an instance of B with the same yes-or-no answer. If such a translation exists, then B is **at least as hard as** A: any fast algorithm for B would give a fast algorithm for A (translate, then solve).

- A problem is **NP-hard** if **every** problem in NP reduces to it. It is at least as hard as everything in NP.
- A problem is **NP-complete** if it is NP-hard and also in NP itself.

<!--FIG:np-classes-->
<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 370 170" width="370" role="img" aria-label="Diagram of the classes P, NP, NP-complete and NP-hard">
<defs><marker id="arrnp1" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
<g fill="none" stroke="currentColor" stroke-width="1.5"><rect x="10" y="10" width="250" height="150" rx="14"/><rect x="24" y="64" width="96" height="82" rx="10"/><rect x="150" y="10" width="210" height="150" rx="14" stroke-dasharray="5 4"/></g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle"><text x="72" y="110">P</text><text x="80" y="36">NP</text><text x="205" y="82">NP-</text><text x="205" y="100">complete</text><text x="310" y="36">NP-hard</text></g>
</svg>
</div>
<figcaption>The usual picture, assuming P and NP differ. NP-complete problems are the overlap of NP (solid) and NP-hard (dashed): the hardest problems whose answers can still be checked quickly.</figcaption>
</figure>
<!--/FIG-->

The consequence: if any single NP-hard problem had a polynomial algorithm, every problem in NP would, and P would equal NP. Thousands of NP-complete problems are known, from many fields, and decades of effort on all of them have produced no polynomial algorithm for any. That is the evidence. It is strong, and it is not a proof.

The Cook-Levin theorem (1971) showed that a first NP-complete problem exists: Boolean satisfiability, SAT. Since then, proving a new problem NP-hard only requires reducing one **known** NP-hard problem to it.

**Mind the direction.** To show that your problem X is hard, reduce a known hard problem **to** X. Reducing X to a hard problem shows nothing, since easy problems reduce to hard ones all the time.

## Four families worth recognizing

Most NP-hard problems you will meet in practice are one of a few shapes wearing a costume. The first three are all about a **universe** of elements and a collection of **subsets** of it.

| Family | Choose subsets so that | Each element is covered |
|---|---|---|
| Set packing | as many as possible, pairwise disjoint | at most once |
| Set cover | as few as possible, together containing everything | at least once |
| Exact cover | they partition the universe | exactly once |

<!--FIG:np-sets-->
<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 264 220" width="264" role="img" aria-label="Five subsets of a six-element universe shown as rows of a table">
<defs><marker id="arrnp2" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
<g fill="none" stroke="currentColor" stroke-width="1.5">
<rect x="50" y="28" width="34" height="30"/>
<rect x="84" y="28" width="34" height="30"/>
<rect x="118" y="28" width="34" height="30"/>
<rect x="152" y="28" width="34" height="30"/>
<rect x="186" y="28" width="34" height="30"/>
<rect x="220" y="28" width="34" height="30"/>
<rect x="50" y="66" width="34" height="30"/>
<rect x="84" y="66" width="34" height="30"/>
<rect x="118" y="66" width="34" height="30"/>
<rect x="152" y="66" width="34" height="30"/>
<rect x="186" y="66" width="34" height="30"/>
<rect x="220" y="66" width="34" height="30"/>
<rect x="50" y="104" width="34" height="30"/>
<rect x="84" y="104" width="34" height="30"/>
<rect x="118" y="104" width="34" height="30"/>
<rect x="152" y="104" width="34" height="30"/>
<rect x="186" y="104" width="34" height="30"/>
<rect x="220" y="104" width="34" height="30"/>
<rect x="50" y="142" width="34" height="30"/>
<rect x="84" y="142" width="34" height="30"/>
<rect x="118" y="142" width="34" height="30"/>
<rect x="152" y="142" width="34" height="30"/>
<rect x="186" y="142" width="34" height="30"/>
<rect x="220" y="142" width="34" height="30"/>
<rect x="50" y="180" width="34" height="30"/>
<rect x="84" y="180" width="34" height="30"/>
<rect x="118" y="180" width="34" height="30"/>
<rect x="152" y="180" width="34" height="30"/>
<rect x="186" y="180" width="34" height="30"/>
<rect x="220" y="180" width="34" height="30"/>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle">
<text x="42" y="47.5" text-anchor="end">S1</text>
<text x="67.0" y="47.5">x</text>
<text x="101.0" y="47.5">x</text>
<text x="135.0" y="47.5"></text>
<text x="169.0" y="47.5"></text>
<text x="203.0" y="47.5"></text>
<text x="237.0" y="47.5"></text>
<text x="42" y="85.5" text-anchor="end">S2</text>
<text x="67.0" y="85.5"></text>
<text x="101.0" y="85.5"></text>
<text x="135.0" y="85.5">x</text>
<text x="169.0" y="85.5">x</text>
<text x="203.0" y="85.5"></text>
<text x="237.0" y="85.5"></text>
<text x="42" y="123.5" text-anchor="end">S3</text>
<text x="67.0" y="123.5"></text>
<text x="101.0" y="123.5"></text>
<text x="135.0" y="123.5"></text>
<text x="169.0" y="123.5"></text>
<text x="203.0" y="123.5">x</text>
<text x="237.0" y="123.5">x</text>
<text x="42" y="161.6" text-anchor="end">S4</text>
<text x="67.0" y="161.6">x</text>
<text x="101.0" y="161.6"></text>
<text x="135.0" y="161.6">x</text>
<text x="169.0" y="161.6"></text>
<text x="203.0" y="161.6">x</text>
<text x="237.0" y="161.6"></text>
<text x="42" y="199.6" text-anchor="end">S5</text>
<text x="67.0" y="199.6"></text>
<text x="101.0" y="199.6">x</text>
<text x="135.0" y="199.6"></text>
<text x="169.0" y="199.6">x</text>
<text x="203.0" y="199.6"></text>
<text x="237.0" y="199.6"></text>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" opacity="0.8">
<text x="67.0" y="20">1</text>
<text x="101.0" y="20">2</text>
<text x="135.0" y="20">3</text>
<text x="169.0" y="20">4</text>
<text x="203.0" y="20">5</text>
<text x="237.0" y="20">6</text>
</g>
</svg>
</div>
<figcaption>Five subsets of the universe 1 to 6. S1, S2, S3 are pairwise disjoint (a packing) and cover everything exactly once (an exact cover). S4 and S5 are disjoint but miss element 6.</figcaption>
</figure>
<!--/FIG-->

All the code below stores a subset as a [bitmask](./bit-manipulation), so "disjoint" is `a & b == 0` and "union" is `a | b`.

### Set packing

**Problem.** Given a collection of sets, choose as many as possible so that no two share an element. In the weighted version each set has a value and you maximize the total.

**Where it hides.** Scheduling jobs that each need several exclusive resources. Choosing non-conflicting bids in an auction. And [1239. Maximum Length of a Concatenated String with Unique Characters](https://leetcode.com/problems/maximum-length-of-a-concatenated-string-with-unique-characters/): each word is a set of letters, chosen words must be pairwise disjoint, and the weight of a word is its length. That problem is weighted set packing, which is why its input is limited to 16 words and why the solution in [Branch and bound and pruning](./branch-and-bound) is a pruned exponential search.

```python
def max_set_packing(sets):
    """sets: list of bitmasks. Largest number of pairwise disjoint sets."""
    n = len(sets)

    def go(start, used):
        best = 0
        for j in range(start, n):
            if sets[j] & used == 0:
                best = max(best, 1 + go(j + 1, used | sets[j]))
        return best

    return go(0, 0)


PACK = [0b00011, 0b00110, 0b01100, 0b11000]       # {0,1} {1,2} {2,3} {3,4}
assert max_set_packing(PACK) == 2                 # for example {0,1} and {2,3}
```

**Why it is hard.** The **independent set** problem (choose as many vertices of a graph as possible with no edge between any two) is a classic NP-complete problem, and it reduces to set packing: turn each vertex into the set of edges that touch it. Two vertices are non-adjacent exactly when their edge sets are disjoint. So a fast set packing algorithm would solve independent set.

**The easy special case.** When the elements are points on a line and every set is a contiguous **interval**, set packing is interval scheduling, solved greedily in $O(n \log n)$ in [Greedy algorithms and intervals](./greedy-and-intervals). Structure makes the difference.

### Set cover

**Problem.** Given a universe and a collection of subsets, choose as few subsets as possible whose union is the whole universe.

**Where it hides.** Choosing the fewest people who together have all required skills ([1125. Smallest Sufficient Team](https://leetcode.com/problems/smallest-sufficient-team/)). Placing the fewest facilities so every customer is near one. Picking the fewest test cases that exercise every line.

The natural heuristic is greedy: repeatedly take the subset that covers the most still-uncovered elements.

```python
def greedy_set_cover(universe, sets):
    """Returns indices of chosen sets, or None if the universe cannot be covered."""
    uncovered = universe
    chosen = []
    while uncovered:
        j = max(range(len(sets)), key=lambda i: (sets[i] & uncovered).bit_count())
        if sets[j] & uncovered == 0:
            return None
        chosen.append(j)
        uncovered &= ~sets[j]
    return chosen


def min_set_cover(universe, sets):
    """Exact answer by trying every combination: the fewest sets covering the universe."""
    best = None
    for mask in range(1 << len(sets)):
        covered = 0
        for i in range(len(sets)):
            if mask >> i & 1:
                covered |= sets[i]
        if covered & universe == universe and (best is None or mask.bit_count() < best):
            best = mask.bit_count()
    return best


# universe {0..5}; the first set looks best to greedy, but the other two cover everything
COVER = [0b001111, 0b010101, 0b101010]
assert len(greedy_set_cover(0b111111, COVER)) == 3
assert min_set_cover(0b111111, COVER) == 2
```

Greedy is not optimal, as the example shows, but it is not arbitrarily bad either. It never uses more than about $\ln n$ times the optimal number of sets, where $n$ is the size of the universe.

**Why $\ln n$.** Suppose the optimum uses $k$ sets. At any moment, those $k$ sets together cover all the uncovered elements, so at least one of them covers at least a $1/k$ fraction of what is uncovered. Greedy picks a set at least that good. So each step shrinks the uncovered count by a factor of at least $(1 - 1/k)$. After $t$ steps at most $n(1 - 1/k)^t \le n e^{-t/k}$ elements remain, which drops below 1 once $t > k \ln n$.

It is also known that no polynomial algorithm can guarantee a substantially better ratio unless P = NP, so this simple greedy is essentially the best possible in general.

**The easy special cases.** When each element can be covered by at most two sets, it becomes vertex cover, which has a simple factor-2 approximation. When the sets are intervals on a line and the universe is a range, a greedy sweep is exact.

### Exact cover

**Problem.** Choose subsets so that every element of the universe is in **exactly one** chosen subset. It is packing and covering at the same time.

**Where it hides.** Sudoku: every cell must hold exactly one digit, every row must contain each digit exactly once, and likewise for columns and boxes. Each candidate placement "digit $d$ in cell $(r, c)$" is a subset that covers four of those requirements. N-Queens, tiling a board with pentominoes, and assigning shifts so each is staffed exactly once are the same shape.

The standard exact method is backtracking with one sharp idea: **always branch on the element that has the fewest sets able to cover it**. That element must be covered by someone, so trying its few candidates is exhaustive, and choosing the most constrained element keeps the tree narrow. If some element has zero candidates, the branch dies immediately.

```python
def exact_cover(universe, sets):
    """Returns indices of sets that partition the universe, or None."""
    def go(uncovered, available):
        if uncovered == 0:
            return []
        best_candidates = None
        rest = uncovered
        while rest:                                   # find the most constrained element
            bit = rest & -rest
            rest ^= bit
            candidates = [i for i in available if sets[i] & bit]
            if best_candidates is None or len(candidates) < len(best_candidates):
                best_candidates = candidates
                if not candidates:
                    return None                       # an element nobody can cover
        for i in best_candidates:
            remaining = [k for k in available if sets[k] & sets[i] == 0]    # must stay disjoint
            sub = go(uncovered & ~sets[i], remaining)
            if sub is not None:
                return [i] + sub
        return None

    usable = [i for i in range(len(sets)) if sets[i] & ~universe == 0]
    return go(universe, usable)


# Knuth's example over elements 1..7 (bit 0 is element 1)
def bits(*elements):
    return sum(1 << (e - 1) for e in elements)


KNUTH = [bits(1, 4, 7), bits(1, 4), bits(4, 5, 7), bits(3, 5, 6), bits(2, 3, 6, 7), bits(2, 7)]
assert sorted(exact_cover(bits(1, 2, 3, 4, 5, 6, 7), KNUTH)) == [1, 3, 5]    # {1,4} {3,5,6} {2,7}
assert exact_cover(bits(1, 2, 3), [bits(1, 2), bits(2, 3)]) is None
```

Donald Knuth's **Algorithm X** is this search, and his **dancing links** technique is a linked-list representation that makes removing and restoring sets very cheap. Fast Sudoku solvers are built on it.

### Knapsack and its relatives

**Problem.** Items have weights and values. Choose items with total weight at most the capacity and maximum total value. Close relatives: **subset sum** (is there a subset adding up to exactly $T$?), **partition** (can the items be split into two halves of equal sum?) and **bin packing** (fit the items into the fewest bins of a given size).

But [Dynamic programming](./dynamic-programming) solved knapsack in $O(n \cdot W)$. How can it be NP-hard?

Because complexity is measured against the **length of the input**, and a number $W$ is written with only about $\log_2 W$ bits. An algorithm that takes $W$ steps is exponential in that length: add one more bit to the capacity and the running time doubles. Such an algorithm is called **pseudo-polynomial**. It is fast when the numbers are small and useless when they are 60-bit integers.

```python
def subset_sum(nums, target):
    """Is there a subset of the non-negative integers nums that sums to target?"""
    reachable = 1                         # bit s is set when sum s is reachable; sum 0 always is
    for x in nums:
        reachable |= reachable << x       # every old sum s also gives s + x
    return bool(reachable >> target & 1)


assert subset_sum([3, 34, 4, 12, 5, 2], 9) is True
assert subset_sum([3, 34, 4, 12, 5, 2], 30) is False
```

That function is the knapsack DP with the whole table packed into one Python integer. Its cost still grows with the size of the target, not with the number of digits in it.

| Property | Knapsack, subset sum, partition | Set cover, set packing, bin packing |
|---|---|---|
| Hard when numbers are huge | Yes | Yes |
| Hard even when all numbers are small | No: the DP is fast | Yes |
| Name | Weakly NP-hard | Strongly NP-hard |

Knapsack is also unusually friendly to approximation: by rounding the values and running the DP, you can get within any chosen percentage of the optimum in polynomial time (a fully polynomial-time approximation scheme). For the fractional version a greedy by value density is exact.

### Other names to recognize

| Problem | Statement | Notes |
|---|---|---|
| SAT, 3-SAT | Can a Boolean formula be made true? | The original NP-complete problem. 2-SAT is polynomial. |
| Travelling salesman | Shortest tour visiting every city once | Held-Karp DP in $O(2^n n^2)$ |
| Hamiltonian path | A path visiting every vertex once | An Euler path (every **edge** once) is easy |
| Longest simple path | Longest path with no repeated vertex | Shortest path is easy. Longest path in a DAG is easy. |
| Graph coloring | Color vertices with $k$ colors, no edge same-colored | 2 colors is easy (bipartite check). 3 is NP-complete. |
| Clique, independent set, vertex cover | Largest mutually adjacent set, largest mutually non-adjacent set, smallest set touching every edge | Three views of one problem |

The right-hand column makes a point worth remembering: **a small change in the statement can move a problem across the line**. 2-SAT to 3-SAT, two colors to three, shortest to longest, edges to vertices, intervals to arbitrary sets.

## What to do when you meet one

First, recognize it. Warning signs: "choose a subset" or "find an ordering" with constraints that interact globally, no evident optimal substructure with a small state, and input limits that are suspiciously small (15, 20, 40). Then pick a strategy:

**1. Use the small size.** If $n$ is at most about 20, exponential is the intended answer.

| Technique | Typical cost | Reach |
|---|---|---|
| Try all subsets or backtrack | $O(2^n \cdot n)$ | $n$ up to about 20 to 25 |
| Bitmask DP over subsets | $O(2^n \cdot n)$ or $O(2^n \cdot n^2)$ | $n$ up to about 15 to 20 |
| Try all orderings | $O(n! \cdot n)$ | $n$ up to about 10 |
| Meet in the middle | $O(2^{n/2} \cdot n)$ | $n$ up to about 40 |
| Branch and bound | Exponential worst case, often far less | Depends on the bound |

**Meet in the middle** deserves a look because it doubles the reachable size. Split the items into two halves, list all subset sums of each half ($2^{n/2}$ each), and then look for a pair, one from each side, that combines to the target.

```python
from bisect import bisect_right


def best_sum_at_most(nums, limit):
    """Largest subset sum not exceeding limit. Meet in the middle: O(2^(n/2) * n)."""
    def all_sums(items):
        sums = [0]
        for x in items:
            sums += [s + x for s in sums]
        return sums

    half = len(nums) // 2
    left = all_sums(nums[:half])
    right = sorted(all_sums(nums[half:]))
    best = None
    for s in left:
        k = bisect_right(right, limit - s)        # largest right-hand sum that still fits
        if k:
            total = s + right[k - 1]
            if best is None or total > best:
                best = total
    return best


def test_meet_in_the_middle():
    import random
    from itertools import combinations
    rng = random.Random(21)
    for _ in range(100):
        nums = [rng.randint(1, 50) for _ in range(rng.randint(0, 10))]
        limit = rng.randint(0, 150)
        brute = max(sum(c) for r in range(len(nums) + 1) for c in combinations(nums, r) if sum(c) <= limit)
        assert best_sum_at_most(nums, limit) == brute
```

**2. Use the small numbers.** If weights or sums are bounded, a pseudo-polynomial DP may be perfectly good.

**3. Use special structure.** Intervals instead of arbitrary sets, trees instead of general graphs, DAGs instead of graphs with cycles, two of something instead of three. Many NP-hard problems are easy on trees by DP.

**4. Accept an approximation.** A greedy with a proven guarantee (set cover's $\ln n$, vertex cover's factor 2), or a heuristic such as local search when no guarantee is needed.

**5. Hand it to a solver.** For real-world instances, SAT solvers and integer linear programming solvers routinely handle problems with many thousands of variables. They are branch and bound with decades of engineering. Modelling your problem for a solver is often the most productive option.

"NP-hard" is a statement about the **worst case** as the input grows without bound. It does not say your instances are hard, and it does not say small instances are hard.

## Common traps

- **Reading NP as "not polynomial".** Every problem in P is in NP.
- **Reducing in the wrong direction.** To prove X hard, reduce a known hard problem to X.
- **"The DP is polynomial, so knapsack is in P."** The DP is polynomial in the numeric value of the capacity, which is exponential in the input length.
- **Concluding that NP-hard means unsolvable.** It means no known algorithm is fast on all inputs as they grow. Small, structured or typical instances are solved every day.
- **Confusing a hard problem with its easy neighbor.** Hamiltonian versus Eulerian, longest versus shortest path, 3-coloring versus 2-coloring, set packing versus interval scheduling.
- **Trusting a greedy on an NP-hard problem to be optimal.** It is a heuristic unless a proof says otherwise. Know its guarantee, if it has one.
- **Claiming a problem is NP-hard because you could not find a fast algorithm.** That needs a reduction. Without one, say "I suspect".
- **Saying "this is exponential, therefore NP-hard".** Hardness is about the problem, not about one algorithm for it. Naive Fibonacci is exponential and the problem is trivial.

## Explain it simply

Think of a jigsaw puzzle. If someone hands you a finished one, you can tell at a glance that it is right. Doing it yourself from a pile of pieces takes far longer, and nobody knows a method that is dramatically faster than trying pieces. Problems like that, quick to check and apparently slow to solve, are everywhere: fitting packages into trucks, building timetables, seating wedding guests so that feuding relatives are apart.

The surprising discovery is that thousands of these problems are secretly the same problem. A fast method for any one of them could be translated into a fast method for all the others. So far nobody has found one, and nobody has managed to prove that none exists. In practice that means: when you recognize one of these problems, stop hunting for a perfect fast method. Solve small cases by organized trial and error, look for something special about your particular case, or settle for an answer that is good and provably not far from the best.

## Practice questions

1. Define P and NP. What does a certificate have to do with NP?
2. What does it mean to reduce problem A to problem B, and what does that say about their relative difficulty?
3. What is the difference between NP-hard and NP-complete?
4. State set packing, set cover and exact cover in terms of how many times each element may be covered.
5. Which family does LeetCode 1239 belong to, and what are the sets and weights?
6. Why does greedy set cover use at most about $k \ln n$ sets when the optimum is $k$?
7. Why is the $O(n \cdot W)$ knapsack algorithm not a polynomial-time algorithm?
8. In exact cover search, why branch on the element with the fewest candidate sets?
9. How does meet in the middle reduce $2^n$ to about $2^{n/2}$?
10. Name three different strategies for dealing with an NP-hard problem in practice.

::: details Answers
1. P: decision problems solvable in polynomial time. NP: decision problems whose "yes" answers can be verified in polynomial time given a certificate, a piece of evidence such as the solution itself.
2. A polynomial-time translation of any instance of A into an instance of B with the same answer. It shows B is at least as hard as A, since a fast algorithm for B gives one for A.
3. NP-hard: every problem in NP reduces to it. NP-complete: NP-hard and also itself in NP.
4. Packing: at most once (chosen sets are disjoint), maximize the number or weight chosen. Cover: at least once, minimize the number chosen. Exact cover: exactly once.
5. Weighted set packing. Each word is the set of its letters, chosen words must be pairwise disjoint, and a word's weight is its length.
6. The optimal $k$ sets cover everything still uncovered, so one of them covers at least a $1/k$ fraction of it, and greedy does at least that well. The uncovered count shrinks by a factor $(1 - 1/k)$ per step, falling below 1 after about $k \ln n$ steps.
7. $W$ is a number whose representation has only $\log W$ bits, so a running time proportional to $W$ is exponential in the input length. It is pseudo-polynomial.
8. That element must be covered by one of its candidates, so trying them all is exhaustive, and the fewest candidates gives the smallest branching factor. Zero candidates ends the branch at once.
9. Split the items in two halves and enumerate the $2^{n/2}$ subset sums of each. Then for each sum on one side, find the best matching sum on the other with sorting and binary search (or a hash set).
10. Any three of: exhaustive search or bitmask DP for small inputs, branch and bound, meet in the middle, pseudo-polynomial DP when numbers are small, exploiting special structure, approximation algorithms and heuristics, SAT or integer programming solvers.
:::

## Suggested problems

All of these have small limits because the underlying problem is hard in general:

- [1239. Maximum Length of a Concatenated String with Unique Characters](https://leetcode.com/problems/maximum-length-of-a-concatenated-string-with-unique-characters/) (set packing)
- [1125. Smallest Sufficient Team](https://leetcode.com/problems/smallest-sufficient-team/) (set cover, bitmask DP)
- [37. Sudoku Solver](https://leetcode.com/problems/sudoku-solver/) and [51. N-Queens](https://leetcode.com/problems/n-queens/) (exact cover)
- [416. Partition Equal Subset Sum](https://leetcode.com/problems/partition-equal-subset-sum/) and [494. Target Sum](https://leetcode.com/problems/target-sum/) (subset sum with small numbers)
- [698. Partition to K Equal Sum Subsets](https://leetcode.com/problems/partition-to-k-equal-sum-subsets/) and [473. Matchsticks to Square](https://leetcode.com/problems/matchsticks-to-square/) (bin packing flavor)
- [847. Shortest Path Visiting All Nodes](https://leetcode.com/problems/shortest-path-visiting-all-nodes/) and [943. Find the Shortest Superstring](https://leetcode.com/problems/find-the-shortest-superstring/) (travelling salesman flavor)
- [1755. Closest Subsequence Sum](https://leetcode.com/problems/closest-subsequence-sum/) (meet in the middle)

## Further reading

- [Jeff Erickson, *Algorithms*, chapter 12: NP-Hardness](https://jeffe.cs.illinois.edu/teaching/algorithms/book/12-nphard.pdf). Free textbook chapter with many reductions worked in full.
- [MIT OpenCourseWare 6.046J, Design and Analysis of Algorithms (Spring 2015)](https://ocw.mit.edu/courses/6-046j-design-and-analysis-of-algorithms-spring-2015/). Lectures on complexity, reductions and approximation algorithms.
- Richard Karp, "Reducibility among combinatorial problems", 1972. The paper that established 21 NP-complete problems, including set packing, set cover, exact cover and knapsack.
- Donald Knuth, ["Dancing Links"](https://arxiv.org/abs/cs/0011047), 2000. Algorithm X for exact cover.
- [Wikipedia: List of NP-complete problems](https://en.wikipedia.org/wiki/List_of_NP-complete_problems). Useful for checking whether a problem you have met is a known one.
