---
title: "Dynamic programming"
description: "Why caching subproblem answers turns exponential recursion into polynomial time: memoization, tabulation, state design, and the classic patterns with proofs."
---

# Dynamic programming

**Dynamic programming (DP)** solves a problem by breaking it into overlapping subproblems and storing each subproblem's answer so it is computed only once. It turns many exponential recursive searches into polynomial-time algorithms, written either top-down with memoization or bottom-up as a table.

## Where this fits

[Backtracking](./backtracking) explores a tree of decisions. Often that tree contains the same sub-question again and again: "what is the best I can do with the items from index 5 onward and 7 units of capacity left?" is the same question no matter which decisions led there. **Dynamic programming (DP)** is the observation that you only need to answer each distinct sub-question once. Store the answer, and the exponential tree collapses into a table whose size is the number of distinct sub-questions.

DP builds on [recursion](./recursion), and it is the "repeated work" fix from [Optimizing unfamiliar code](./optimizing-code) taken to its conclusion. It connects forward to [graphs](./graph-algorithms) (a DP is a shortest or longest path computation on a graph of states that has no cycles), to [greedy algorithms](./greedy-and-intervals) (a greedy algorithm is a DP where one choice can be proven best without looking at the others), and to [NP-hard problem families](./np-hard) (knapsack and travelling salesman have DP solutions that are exponential or depend on the size of the numbers).

The name is historical. Richard Bellman chose it in the 1950s, and "programming" meant planning, as in "linear programming". Think of it as "solving by filling in a table".

## The problem DP solves

The Fibonacci numbers are defined by $F(n) = F(n-1) + F(n-2)$, with $F(0) = 0$ and $F(1) = 1$. Translating the definition directly gives a correct but very slow function:

```python
def fib_naive(n):
    if n < 2:
        return n
    return fib_naive(n - 1) + fib_naive(n - 2)


def fib_naive_calls(n):
    """How many calls does fib_naive(n) make in total?"""
    if n < 2:
        return 1
    return 1 + fib_naive_calls(n - 1) + fib_naive_calls(n - 2)


assert fib_naive(10) == 55
assert fib_naive_calls(25) == 242_785       # to compute one number
```

<!--FIG:dp-fib-->
<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 320 258" width="320" role="img" aria-label="Call tree of the naive Fibonacci function for n equals 5">
<defs><marker id="arrdp1" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
<g fill="none" stroke="currentColor" stroke-width="1.5">
<path d="M190.9 38.0 L117.2 64.0"/>
<path d="M117.2 90.0 L74.5 116.0"/>
<path d="M74.5 142.0 L46.0 168.0"/>
<path d="M46.0 194.0 L27.0 220.0"/>
<path d="M46.0 194.0 L65.0 220.0"/>
<path d="M74.5 142.0 L103.0 168.0"/>
<path d="M117.2 90.0 L160.0 116.0"/>
<path d="M160.0 142.0 L141.0 168.0"/>
<path d="M160.0 142.0 L179.0 168.0"/>
<path d="M190.9 38.0 L264.5 64.0"/>
<path d="M264.5 90.0 L236.0 116.0"/>
<path d="M236.0 142.0 L217.0 168.0"/>
<path d="M236.0 142.0 L255.0 168.0"/>
<path d="M264.5 90.0 L293.0 116.0"/>
<rect x="175.9" y="12.0" width="30" height="26" rx="4"/>
<rect x="102.2" y="64.0" width="30" height="26" rx="4"/>
<rect x="59.5" y="116.0" width="30" height="26" rx="4"/>
<rect x="31.0" y="168.0" width="30" height="26" rx="4"/>
<rect x="12.0" y="220.0" width="30" height="26" rx="4"/>
<rect x="50.0" y="220.0" width="30" height="26" rx="4"/>
<rect x="88.0" y="168.0" width="30" height="26" rx="4"/>
<rect x="145.0" y="116.0" width="30" height="26" rx="4"/>
<rect x="126.0" y="168.0" width="30" height="26" rx="4"/>
<rect x="164.0" y="168.0" width="30" height="26" rx="4"/>
<rect x="249.5" y="64.0" width="30" height="26" rx="4"/>
<rect x="221.0" y="116.0" width="30" height="26" rx="4"/>
<rect x="202.0" y="168.0" width="30" height="26" rx="4"/>
<rect x="240.0" y="168.0" width="30" height="26" rx="4"/>
<rect x="278.0" y="116.0" width="30" height="26" rx="4"/>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle">
<text x="190.9" y="29.6">f5</text>
<text x="117.2" y="81.5">f4</text>
<text x="74.5" y="133.6">f3</text>
<text x="46.0" y="185.6">f2</text>
<text x="27.0" y="237.6">f1</text>
<text x="65.0" y="237.6">f0</text>
<text x="103.0" y="185.6">f1</text>
<text x="160.0" y="133.6">f2</text>
<text x="141.0" y="185.6">f1</text>
<text x="179.0" y="185.6">f0</text>
<text x="264.5" y="81.5">f3</text>
<text x="236.0" y="133.6">f2</text>
<text x="217.0" y="185.6">f1</text>
<text x="255.0" y="185.6">f0</text>
<text x="293.0" y="133.6">f1</text>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" opacity="0.8">
</g>
</svg>
</div>
<figcaption>The calls made by <code>fib_naive(5)</code>. <code>f3</code> is computed twice, <code>f2</code> three times and <code>f1</code> five times. Memoization computes each label once.</figcaption>
</figure>
<!--/FIG-->

The tree for `fib(5)` has 15 calls, but only 6 **distinct** ones: `fib(0)` through `fib(5)`. The number of calls grows like $F(n)$ itself, roughly $1.618^n$, while the number of distinct questions is just $n + 1$. Everything in this chapter is about closing that gap.

### Fix 1: memoization (top-down)

Keep the recursive function, and add a cache: before computing, look the argument up; after computing, store the result.

```python
def fib_memo(n, memo=None):
    if memo is None:
        memo = {}
    if n < 2:
        return n
    if n not in memo:
        memo[n] = fib_memo(n - 1, memo) + fib_memo(n - 2, memo)
    return memo[n]


assert fib_memo(90) == 2880067194370816120
```

Python's standard library does the bookkeeping for you:

```python
from functools import cache


@cache
def fib_cached(n):
    return n if n < 2 else fib_cached(n - 1) + fib_cached(n - 2)


assert fib_cached(90) == fib_memo(90)
```

Each distinct `n` is computed once, and each computation does $O(1)$ work besides its recursive calls, so the time is $O(n)$.

### Fix 2: tabulation (bottom-up)

Turn it around. Instead of starting from the question you want and recursing down, start from the base cases and fill a table upward, in an order that guarantees every value is ready before it is needed.

```python
def fib_table(n):
    if n < 2:
        return n
    table = [0] * (n + 1)
    table[1] = 1
    for i in range(2, n + 1):
        table[i] = table[i - 1] + table[i - 2]
    return table[n]


def fib_two_variables(n):
    prev, cur = 0, 1                  # F(0), F(1)
    for _ in range(n):
        prev, cur = cur, prev + cur
    return prev


assert fib_table(90) == fib_two_variables(90) == fib_memo(90)
```

The second version notices that each entry only needs the previous two, so the table can shrink to two variables: $O(1)$ space.

### Memoization or tabulation?

They compute the same values. The difference is who decides the order.

| | Memoization (top-down) | Tabulation (bottom-up) |
|---|---|---|
| Order of evaluation | Decided by the recursion, automatically | You must choose a valid order |
| Which states are computed | Only those actually reached | Usually all of them |
| Overhead | Function calls, hashing, recursion depth limit | Plain loops, fastest in practice |
| Space optimization | Hard | Easy: keep only the rows you still need |
| Best when | The state space is sparse or the order is awkward | The order is obvious and speed or memory matters |

A sensible way to work: write the recurrence as a memoized function first, because it is closest to the way you think about the problem. Convert to a table when you need the speed, the memory savings or freedom from the recursion limit.

## When DP applies: two properties

**Overlapping subproblems.** The same sub-question is asked many times. Without this, caching saves nothing. Merge sort is recursive but its subproblems never repeat, so it is divide and conquer, not DP.

**Optimal substructure.** An optimal answer to the whole problem is built from optimal answers to its sub-questions. This is what makes the recurrence true. The usual proof is **cut and paste**: suppose an optimal solution used a non-optimal solution to a sub-question. Cut that part out, paste in a better one, and the whole gets better, which contradicts optimality.

Optimal substructure can fail. The shortest path from A to C through B consists of a shortest A-to-B path and a shortest B-to-C path. The **longest simple path** (no repeated vertices) does not split that way: the two longest halves may reuse a vertex, so they cannot be glued together. That is one reason longest simple path is NP-hard while shortest path is easy.

## A DP is a graph of states

Here is the picture that explains every DP. Make one node per distinct sub-question (a **state**). Draw an arrow from state $a$ to state $b$ if computing $a$ needs the answer to $b$. For a correct recurrence this graph has **no cycles**: every sub-question depends only on strictly "smaller" ones.

- Memoization is a depth-first search of that graph that remembers visited nodes.
- Tabulation processes the nodes in a [topological order](./graph-algorithms), dependencies first.
- The running time is the number of arrows: **states multiplied by the work per state**.

If you ever write a recurrence where a state depends on itself through a cycle, it is not a DP, and the memoized version will recurse forever.

## The recipe

1. **Define the state in one precise sentence.** "`dp[i]` is the ... of the first `i` items." Most mistakes are vague definitions.
2. **Write the recurrence** by asking: what was the **last decision**? Each option for the last decision leaves a smaller sub-question.
3. **Base cases:** the smallest states, answered directly.
4. **Order:** make sure every state is computed after the states it depends on.
5. **Where is the answer?** Often `dp[n]`, sometimes the max over all states.
6. **Complexity:** number of states times work per state. Space: the size of the table, or less if you only keep recent rows.

The rest of the chapter applies this recipe to the standard families.

## One-dimensional DP

### House Robber: take or skip

[198. House Robber](https://leetcode.com/problems/house-robber/): choose numbers from a list to maximize the sum, never choosing two adjacent ones.

1. State: `best[i]` is the maximum sum using only the first `i` houses.
2. Last decision: is house `i` (the last of those) robbed? If not, the answer is `best[i - 1]`. If so, house `i - 1` is out, and the rest is `best[i - 2]` plus this house.
3. Base: `best[0] = 0`.

$$\text{best}[i] = \max(\text{best}[i-1],\ \text{best}[i-2] + \text{value}_i)$$

Why is it right? Every valid plan for the first `i` houses either leaves out the last house or includes it, so the two cases cover everything. Within each case the remaining houses form an independent sub-question, and by cut and paste it must be solved optimally.

```python
def rob(nums):
    skip_prev, best = 0, 0            # best[i-2], best[i-1]
    for value in nums:
        skip_prev, best = best, max(best, skip_prev + value)
    return best


def rob_all_subsets(nums):
    """Oracle: try every non-adjacent subset."""
    n, top = len(nums), 0
    for mask in range(1 << n):
        if mask & (mask << 1) == 0:   # no two adjacent bits
            top = max(top, sum(nums[i] for i in range(n) if mask >> i & 1))
    return top


assert rob([2, 7, 9, 3, 1]) == 12
assert all(rob(list(c)) == rob_all_subsets(list(c)) for c in [(1,), (2, 1, 1, 2), (5, 1, 1, 5, 9), ()])
```

Time $O(n)$, space $O(1)$.

### Coin Change: try every last coin

[322. Coin Change](https://leetcode.com/problems/coin-change/): the fewest coins that sum to an amount, with unlimited coins of each kind.

A natural first idea is greedy: always take the largest coin that fits. With coins 1, 3, 4 and amount 6, greedy takes 4 + 1 + 1 (three coins), but 3 + 3 is two. The greedy choice cannot be proven safe, so try **every** possibility for the last coin and keep the best:

$$\text{fewest}[a] = 1 + \min_{c \,\le\, a} \text{fewest}[a - c], \qquad \text{fewest}[0] = 0$$

```python
def coin_change(coins, amount):
    INF = float("inf")
    fewest = [0] + [INF] * amount
    for a in range(1, amount + 1):
        for c in coins:
            if c <= a and fewest[a - c] + 1 < fewest[a]:
                fewest[a] = fewest[a - c] + 1
    return fewest[amount] if fewest[amount] != INF else -1


assert coin_change([1, 3, 4], 6) == 2
assert coin_change([2], 3) == -1
assert coin_change([1, 2, 5], 11) == 3
```

Time $O(\text{amount} \times \text{coins})$, space $O(\text{amount})$. Unreachable amounts stay at infinity, which correctly loses every `min`.

### Longest Increasing Subsequence: "ending at i"

[300. Longest Increasing Subsequence](https://leetcode.com/problems/longest-increasing-subsequence/). The obvious state, "the LIS of the first `i` numbers", does not work: to extend a subsequence you need to know its last value, and that state does not say. The fix is a standard trick: **put the missing information into the state**. Let `length[i]` be the LIS that **ends exactly at index `i`**.

$$\text{length}[i] = 1 + \max\{\text{length}[j] : j < i,\ \text{nums}[j] < \text{nums}[i]\}$$

(or 1 if there is no such `j`). The answer is the maximum over all `i`, not `length[n - 1]`.

```python
def lis_quadratic(nums):
    length = [1] * len(nums)
    for i in range(len(nums)):
        for j in range(i):
            if nums[j] < nums[i]:
                length[i] = max(length[i], length[j] + 1)
    return max(length, default=0)


assert lis_quadratic([10, 9, 2, 5, 3, 7, 101, 18]) == 4      # 2, 3, 7, 18
```

That is $O(n^2)$. There is an $O(n \log n)$ method based on a different invariant: keep `tails[k]`, the smallest possible last value of any increasing subsequence of length `k + 1` seen so far. `tails` is always sorted, so each new number finds its place by [binary search](./binary-search). A smaller tail is never worse, because anything that can extend a subsequence ending in a larger value can also extend one ending in a smaller value.

```python
from bisect import bisect_left


def lis_fast(nums):
    tails = []
    for x in nums:
        k = bisect_left(tails, x)     # first tail >= x
        if k == len(tails):
            tails.append(x)           # x extends the longest subsequence
        else:
            tails[k] = x              # x is a better (smaller) tail for length k + 1
    return len(tails)


def test_lis_versions_agree():
    import random
    rng = random.Random(5)
    for _ in range(300):
        nums = [rng.randint(0, 9) for _ in range(rng.randint(0, 12))]
        assert lis_fast(nums) == lis_quadratic(nums)
```

`tails` is not itself a valid subsequence. Only its length is meaningful.

### Maximum Subarray: Kadane's algorithm

[53. Maximum Subarray](https://leetcode.com/problems/maximum-subarray/) uses the same "ending at `i`" idea. The best subarray ending at `i` either extends the best one ending at `i - 1` or starts fresh at `i`:

```python
def max_subarray(nums):
    best = ending_here = nums[0]
    for x in nums[1:]:
        ending_here = max(x, ending_here + x)
        best = max(best, ending_here)
    return best


assert max_subarray([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6    # 4, -1, 2, 1
```

### Word Break: a prefix is solvable if a shorter prefix is

[139. Word Break](https://leetcode.com/problems/word-break/): can a string be cut into dictionary words? State: `ok[i]` is true when the first `i` characters can be cut up. The last decision is where the final word starts.

```python
def word_break(s, words):
    words = set(words)
    ok = [True] + [False] * len(s)            # the empty prefix is fine
    for i in range(1, len(s) + 1):
        ok[i] = any(ok[j] and s[j:i] in words for j in range(i))
    return ok[len(s)]


assert word_break("leetcode", ["leet", "code"]) is True
assert word_break("catsandog", ["cats", "dog", "sand", "and", "cat"]) is False
```

Time $O(n^2)$ substring checks, each up to $O(n)$ to slice and hash, so $O(n^3)$ in the worst case.

## Two-dimensional DP: two sequences

When the input is two strings, the state is almost always a pair of prefix lengths.

### Longest Common Subsequence

[1143. Longest Common Subsequence](https://leetcode.com/problems/longest-common-subsequence/). State: `L[i][j]` is the LCS length of the first `i` characters of `a` and the first `j` characters of `b`. Look at the last characters:

- If `a[i-1] == b[j-1]`, some optimal answer matches them with each other, so `L[i][j] = L[i-1][j-1] + 1`. (If an optimal answer matched neither, adding the pair would make it longer. If it matched one of them elsewhere, re-pointing that match to this pair keeps the length.)
- Otherwise at least one of the two last characters is unused, so `L[i][j] = max(L[i-1][j], L[i][j-1])`.

For `a = "abcde"` and `b = "ace"`:

| | "" | a | c | e |
|---|---|---|---|---|
| **""** | 0 | 0 | 0 | 0 |
| **a** | 0 | 1 | 1 | 1 |
| **b** | 0 | 1 | 1 | 1 |
| **c** | 0 | 1 | 2 | 2 |
| **d** | 0 | 1 | 2 | 2 |
| **e** | 0 | 1 | 2 | 3 |

Row 0 and column 0 are the base cases: an empty prefix has an LCS of 0 with anything. Each other cell looks up-left (on a match) or takes the larger of up and left.

```python
def lcs_table(a, b):
    L = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                L[i][j] = L[i - 1][j - 1] + 1
            else:
                L[i][j] = max(L[i - 1][j], L[i][j - 1])
    return L


def lcs(a, b):
    """Length and one actual longest common subsequence."""
    L = lcs_table(a, b)
    i, j, out = len(a), len(b), []
    while i > 0 and j > 0:                    # walk back from the corner
        if a[i - 1] == b[j - 1]:
            out.append(a[i - 1])
            i, j = i - 1, j - 1
        elif L[i - 1][j] >= L[i][j - 1]:
            i -= 1
        else:
            j -= 1
    return L[len(a)][len(b)], "".join(reversed(out))


assert lcs("abcde", "ace") == (3, "ace")
assert lcs("abc", "def") == (0, "")
```

Time and space $O(mn)$. The second function shows **reconstruction**: the table stores values, and the actual answer is recovered by walking backward from the final cell, at each step re-asking "which case produced this value?".

### Edit Distance

[72. Edit Distance](https://leetcode.com/problems/edit-distance/): the fewest single-character insertions, deletions and replacements that turn `a` into `b`. Same state shape. The last step of an optimal edit script handles the last characters in one of four ways:

```python
def edit_distance(a, b):
    D = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        D[i][0] = i                           # delete all i characters
    for j in range(len(b) + 1):
        D[0][j] = j                           # insert all j characters
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                D[i][j] = D[i - 1][j - 1]     # last characters already match
            else:
                D[i][j] = 1 + min(D[i - 1][j],        # delete a's last character
                                  D[i][j - 1],        # insert b's last character
                                  D[i - 1][j - 1])    # replace
    return D[len(a)][len(b)]


assert edit_distance("horse", "ros") == 3
assert edit_distance("", "abc") == 3
assert edit_distance("kitten", "sitting") == 3
```

Edit distance is the basis of spell checking and sequence alignment. It appears again in [Text processing and n-gram language models](../nlp/pre-transformer-nlp).

## Knapsack: items and a budget

The second great family: decide for each item, subject to a capacity.

### 0/1 knapsack

Each item has a weight and a value and can be used at most once. State: `best[i][c]` is the most value using the first `i` items with capacity `c`. Last decision: is item `i` used?

$$\text{best}[i][c] = \max(\text{best}[i-1][c],\ \text{best}[i-1][c - w_i] + v_i)$$

Row `i` depends only on row `i - 1`, so one row is enough, **if the capacities are processed from high to low**. Here is why. `best[c - w]` must still hold the value from the previous row, meaning "without item `i`". Going downward, the smaller index `c - w` has not been touched yet in this round. Going upward, it would already include item `i`, and the item could be used twice.

```python
def knapsack_01(weights, values, capacity):
    best = [0] * (capacity + 1)
    for w, v in zip(weights, values):
        for c in range(capacity, w - 1, -1):      # high to low: each item at most once
            best[c] = max(best[c], best[c - w] + v)
    return best[capacity]


def knapsack_oracle(weights, values, capacity):
    n, top = len(weights), 0
    for mask in range(1 << n):
        if sum(weights[i] for i in range(n) if mask >> i & 1) <= capacity:
            top = max(top, sum(values[i] for i in range(n) if mask >> i & 1))
    return top


assert knapsack_01([1, 3, 4, 5], [1, 4, 5, 7], 7) == 9


def test_knapsack_matches_oracle():
    import random
    rng = random.Random(11)
    for _ in range(200):
        n = rng.randint(0, 8)
        ws = [rng.randint(1, 9) for _ in range(n)]
        vs = [rng.randint(1, 20) for _ in range(n)]
        cap = rng.randint(0, 20)
        assert knapsack_01(ws, vs, cap) == knapsack_oracle(ws, vs, cap)
```

Time $O(n \cdot \text{capacity})$, space $O(\text{capacity})$. That looks polynomial, but the capacity is a **number** in the input, not the length of the input. Doubling the number of digits in the capacity squares the running time. Such algorithms are called **pseudo-polynomial**, and [NP-hard problem families](./np-hard) explains why that distinction matters.

[416. Partition Equal Subset Sum](https://leetcode.com/problems/partition-equal-subset-sum/) is the same loop with booleans: can some subset reach exactly half the total?

```python
def can_partition(nums):
    total = sum(nums)
    if total % 2:
        return False
    half = total // 2
    reachable = [True] + [False] * half
    for x in nums:
        for s in range(half, x - 1, -1):
            reachable[s] = reachable[s] or reachable[s - x]
    return reachable[half]


assert can_partition([1, 5, 11, 5]) is True
assert can_partition([1, 2, 3, 5]) is False
```

### Unbounded knapsack and the meaning of loop order

If items may be reused, loop the capacities **upward**, so that `ways[s - c]` already includes the current coin. [518. Coin Change II](https://leetcode.com/problems/coin-change-ii/) counts the combinations of coins that make an amount:

```python
def count_combinations(coins, amount):
    ways = [1] + [0] * amount
    for c in coins:                           # coins outside: each combination counted once
        for s in range(c, amount + 1):        # low to high: a coin may be reused
            ways[s] += ways[s - c]
    return ways[amount]


def count_ordered_sequences(coins, amount):
    ways = [1] + [0] * amount
    for s in range(1, amount + 1):            # amounts outside: order of coins matters
        for c in coins:
            if c <= s:
                ways[s] += ways[s - c]
    return ways[amount]


assert count_combinations([1, 2, 5], 5) == 4          # 5, 2+2+1, 2+1+1+1, 1+1+1+1+1
assert count_ordered_sequences([1, 2, 5], 5) == 9     # 2+2+1, 2+1+2 and 1+2+2 count separately
```

The two functions differ only in which loop is outside, and they count different things. With coins outside, all uses of coin 1 are decided before coin 2 is ever considered, so each multiset is built in one fixed order. With amounts outside, every coin is a candidate for the **last** coin at every amount, so each ordering is counted.

| Variant | Inner loop over capacity | Outer loop |
|---|---|---|
| Each item at most once | High to low | Items |
| Unlimited reuse, count or optimize combinations | Low to high | Items |
| Unlimited reuse, count ordered sequences | Any | Capacities |

## Interval DP

Some problems are about a contiguous range and are solved from the inside out. State: `dp[i][j]` for the range from `i` to `j`. Since a range depends on shorter ranges, fill the table **by increasing length**.

[516. Longest Palindromic Subsequence](https://leetcode.com/problems/longest-palindromic-subsequence/): if the two end characters match they can wrap the best palindrome inside, otherwise one of them is dropped.

```python
def longest_palindromic_subsequence(s):
    n = len(s)
    if n == 0:
        return 0
    P = [[0] * n for _ in range(n)]
    for i in range(n):
        P[i][i] = 1
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            if s[i] == s[j]:
                P[i][j] = P[i + 1][j - 1] + 2     # for length 2 the inside is empty: 0
            else:
                P[i][j] = max(P[i + 1][j], P[i][j - 1])
    return P[0][n - 1]


assert longest_palindromic_subsequence("bbbab") == 4
assert longest_palindromic_subsequence("cbbd") == 2
```

Time and space $O(n^2)$. Harder interval problems such as [312. Burst Balloons](https://leetcode.com/problems/burst-balloons/) add a loop over a split point inside the range, giving $O(n^3)$.

## Bitmask DP: subsets as states

When the sub-question is "which items have been used so far?", the state is a set, stored as a [bitmask](./bit-manipulation). There are $2^n$ sets, so this only works for small $n$, but it turns $n!$ orderings into $2^n \cdot n$ states.

The standard example is the travelling salesman problem: the shortest tour that visits every city once and returns to the start. State: `(visited, last)` is the cheapest way to start at city 0, visit exactly the cities in `visited`, and currently stand at `last`. The key insight is that the **order** in which the earlier cities were visited no longer matters, only the set and the current position. This is the Held-Karp algorithm.

```python
def shortest_tour(dist):
    """dist[i][j] is the cost from city i to city j. Returns the cheapest round trip from 0."""
    n = len(dist)
    INF = float("inf")
    cost = [[INF] * n for _ in range(1 << n)]
    cost[1][0] = 0                                    # only city 0 visited, standing at 0
    for visited in range(1 << n):                     # numeric order: subsets before supersets
        for last in range(n):
            here = cost[visited][last]
            if here == INF:
                continue
            for nxt in range(n):
                if visited >> nxt & 1:
                    continue                          # already visited
                bigger = visited | (1 << nxt)
                if here + dist[last][nxt] < cost[bigger][nxt]:
                    cost[bigger][nxt] = here + dist[last][nxt]
    full = (1 << n) - 1
    return min(cost[full][last] + dist[last][0] for last in range(n))


def shortest_tour_brute(dist):
    from itertools import permutations
    n = len(dist)
    return min(
        sum(dist[a][b] for a, b in zip((0,) + p, p + (0,)))
        for p in permutations(range(1, n))
    )


def test_tour_matches_brute_force():
    import random
    rng = random.Random(2)
    for _ in range(30):
        n = rng.randint(2, 6)
        dist = [[0 if i == j else rng.randint(1, 20) for j in range(n)] for i in range(n)]
        assert shortest_tour(dist) == shortest_tour_brute(dist)
```

Time $O(2^n \cdot n^2)$, space $O(2^n \cdot n)$. For 15 cities that is about 7 million steps, compared with $14! \approx 8.7 \times 10^{10}$ orderings.

## Common traps

- **A vague state.** If you cannot say in one sentence what `dp[i]` means, the recurrence will be wrong. Write the sentence as a comment first.
- **Missing information in the state.** If the next decision depends on something the state does not record (the last value taken, whether you hold a stock), add it to the state.
- **Returning the wrong cell.** For "ending at `i`" states the answer is the max over all cells, not the last one.
- **Off-by-one between prefix lengths and indices.** With `dp[i]` meaning "the first `i` items", item `i` is `nums[i - 1]` and the table has `n + 1` entries.
- **Wrong loop direction in 1D knapsack.** High to low for "at most once", low to high for "unlimited".
- **Greedy where DP is needed.** Coin change with arbitrary coins is the classic case. If you cannot prove the greedy choice safe, try all choices.
- **A shared or stale cache.** `def solve(i, memo={})` shares the dict between calls (see [References, copies and mutation](../python/references-and-copies)). A module-level `@cache` function that reads a global keeps answers from a previous input. Define the cached helper inside the solving function.
- **Unhashable arguments.** `@cache` needs hashable arguments: tuples, not lists. Pass indices into the data instead of slices of it, which also avoids $O(n)$ copying per call.
- **Recursion depth.** A memoized function over 10,000 states in a chain exceeds Python's default limit. Tabulate.
- **Building the table with `[[0] * m] * n`.** Every row is the same list. Use a comprehension.
- **Initializing a minimization with 0** instead of infinity, or forgetting that unreachable states must stay unreachable.

## Explain it simply

Suppose someone asks you what 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 is. You count and say 8. Then they write one more "+ 1" at the end and ask again. You answer 9 immediately. You did not recount, because you remembered the earlier answer and built on it.

Dynamic programming is doing that on purpose. A big problem is broken into smaller questions, and many of those smaller questions turn out to be the same question asked again. So you keep a notebook: every time you work out an answer you write it down, and before working anything out you check the notebook first. The art is choosing what the questions should be, so that there are not too many different ones and each can be answered quickly from answers already in the notebook.

## Practice questions

1. What two properties must a problem have for DP to apply? Give a recursive algorithm that has one but not the other.
2. What is the difference between memoization and tabulation? Name one advantage of each.
3. How do you estimate the running time of a DP?
4. For House Robber, state the meaning of `best[i]` and justify the recurrence.
5. Why does greedy fail for Coin Change with coins 1, 3, 4 and amount 6?
6. Why is the LIS state "ending at index `i`" and not "among the first `i` elements"?
7. In the 1D 0/1 knapsack, why must the capacity loop run from high to low?
8. In Coin Change II, what changes if the loop over amounts is outside the loop over coins?
9. In what order must an interval DP table be filled, and why?
10. Why is knapsack's $O(n \cdot \text{capacity})$ running time called pseudo-polynomial?

::: details Answers
1. Overlapping subproblems and optimal substructure. Merge sort has optimal substructure (sorted halves give a sorted whole) but no overlap, so caching does nothing for it.
2. Memoization is recursion plus a cache and computes only the states that are reached, in an order the recursion works out. Tabulation fills a table with loops in an order you choose, which is faster, has no recursion limit and makes it easy to keep only recent rows.
3. Number of distinct states multiplied by the work to compute one state from its dependencies.
4. `best[i]` is the largest sum from the first `i` houses with no two adjacent. Either house `i` is left out, giving `best[i-1]`, or it is taken, which excludes house `i-1` and leaves `best[i-2]` plus its value. The cases cover every valid plan and each remainder must itself be optimal.
5. Greedy takes 4, then 1, then 1: three coins. The optimum is 3 + 3: two coins. Taking the largest coin first is not always part of an optimal answer.
6. To decide whether a new element can extend a subsequence you must know its last value. "Ending at `i`" fixes the last value as `nums[i]`.
7. So that `best[c - w]` still refers to the previous item row (without the current item). Low to high would let the same item be added repeatedly.
8. It counts ordered sequences (permutations of coins) instead of combinations, because every coin can be the last coin at every amount.
9. By increasing range length, because `dp[i][j]` depends on shorter ranges inside it.
10. Capacity is a numeric value, and its size in the input is its number of digits. The running time is polynomial in the value but exponential in the number of digits.
:::

## Suggested problems

One dimension:

- [70. Climbing Stairs](https://leetcode.com/problems/climbing-stairs/)
- [198. House Robber](https://leetcode.com/problems/house-robber/) and [213. House Robber II](https://leetcode.com/problems/house-robber-ii/)
- [322. Coin Change](https://leetcode.com/problems/coin-change/)
- [300. Longest Increasing Subsequence](https://leetcode.com/problems/longest-increasing-subsequence/)
- [139. Word Break](https://leetcode.com/problems/word-break/)
- [91. Decode Ways](https://leetcode.com/problems/decode-ways/)
- [53. Maximum Subarray](https://leetcode.com/problems/maximum-subarray/) and [152. Maximum Product Subarray](https://leetcode.com/problems/maximum-product-subarray/)

Two dimensions and knapsack:

- [62. Unique Paths](https://leetcode.com/problems/unique-paths/)
- [1143. Longest Common Subsequence](https://leetcode.com/problems/longest-common-subsequence/)
- [72. Edit Distance](https://leetcode.com/problems/edit-distance/)
- [416. Partition Equal Subset Sum](https://leetcode.com/problems/partition-equal-subset-sum/)
- [518. Coin Change II](https://leetcode.com/problems/coin-change-ii/)
- [494. Target Sum](https://leetcode.com/problems/target-sum/)

Intervals, states and masks:

- [5. Longest Palindromic Substring](https://leetcode.com/problems/longest-palindromic-substring/)
- [516. Longest Palindromic Subsequence](https://leetcode.com/problems/longest-palindromic-subsequence/)
- [309. Best Time to Buy and Sell Stock with Cooldown](https://leetcode.com/problems/best-time-to-buy-and-sell-stock-with-cooldown/)
- [312. Burst Balloons](https://leetcode.com/problems/burst-balloons/)
- [847. Shortest Path Visiting All Nodes](https://leetcode.com/problems/shortest-path-visiting-all-nodes/)

## Further reading

- [MIT OpenCourseWare 6.006, Introduction to Algorithms (Spring 2020)](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/). Lectures 15 to 18 develop dynamic programming with a subproblem, relation, topological order, base case framework.
- [Jeff Erickson, *Algorithms*, chapter 3: Dynamic Programming](https://jeffe.cs.illinois.edu/teaching/algorithms/book/03-dynprog.pdf). Free textbook chapter, strong on how to find recurrences.
- [CP-Algorithms: Introduction to Dynamic Programming](https://cp-algorithms.com/dynamic_programming/intro-to-dp.html) and [Knapsack Problem](https://cp-algorithms.com/dynamic_programming/knapsack.html).
- [Tech Interview Handbook: Dynamic programming](https://www.techinterviewhandbook.org/algorithms/dynamic-programming/) by Yangshun Tay (MIT license).
- [Python documentation: `functools.cache`](https://docs.python.org/3/library/functools.html#functools.cache)
