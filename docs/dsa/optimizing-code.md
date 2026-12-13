---
title: "Optimizing unfamiliar code"
description: "A six-step checklist for making slow code fast: complexity budget, repeated work, pointless work, data structure, input size and algorithm."
---

# Optimizing unfamiliar code

**Optimizing code** means making a correct program fast enough by removing the work it does not need to do. This chapter turns complexity analysis into a six-step checklist for finding and fixing the slow part of unfamiliar code.

## Where this fits

[Big-O and complexity analysis](./big-o) gave you a way to measure how code scales. This chapter turns that into a working method. Most real performance work, and most algorithm problems, start from something that is correct but slow: a brute force you wrote yourself, or code someone else wrote that you have never seen. You need a systematic way to find the improvement, because inspiration is unreliable.

This chapter gives a checklist of six questions, in the order you should ask them. The rest of this part supplies the tools each question points to, so treat this chapter as a map of what is coming.

## The checklist

1. **What is the complexity budget?** Input size tells you which complexities can pass.
2. **Is there repeated work?** Precompute or cache it.
3. **Is there pointless work?** Prune it or exit early.
4. **Is it the wrong data structure?** Swap it for one whose cheap operations match what the code does most.
5. **Can the input be shrunk?** Deduplicate, filter, compress or sort it first.
6. **Is it the wrong algorithm?** Replace the approach altogether.

The order matters. The first question tells you how far you have to go. Questions 2 to 5 are cheap edits that keep the structure of the code. Question 6 is a rewrite, so it comes last.

## 1. Input size gives you a complexity budget

A simple Python loop does very roughly 10 million basic steps per second. Compiled languages are 10 to 100 times faster, but the table below is safe for any language. Given the maximum input size $n$, it shows which complexities are realistic:

| Maximum $n$ | Complexity that usually passes | Typical techniques |
|---|---|---|
| up to about 10 | $O(n!)$, $O(n \cdot 2^n)$ | Permutations, brute-force backtracking |
| up to about 20 | $O(2^n)$, $O(n \cdot 2^n)$ | Subsets, bitmask DP |
| up to about 40 | $O(2^{n/2})$ | Meet in the middle |
| up to about 500 | $O(n^3)$ | Triple loops, Floyd-Warshall, interval DP |
| up to about 5,000 | $O(n^2)$ | Double loops, 2D DP |
| up to about $10^5$ to $10^6$ | $O(n \log n)$ | Sorting, heaps, binary search |
| up to about $10^7$ to $10^8$ | $O(n)$ | One pass, hashing, two pointers, prefix sums |
| larger than $10^9$ | $O(\log n)$ or $O(1)$ | Binary search on the answer, math |

Use the table in both directions:

- **Forward:** "n is up to 100,000, so my $O(n^2)$ idea is 10 billion steps. Too slow. I need $O(n \log n)$ or better."
- **Backward:** "n is at most 20. Nobody sets a limit of 20 unless the intended solution is exponential. This is probably subsets or bitmasks."

When the limits are not stated, ask or measure. In real systems, find out how large the input actually gets before choosing an approach.

### Measure before you optimize

The budget table is for reasoning before you run anything. Once code exists, measure it. Two standard-library tools cover most needs: `timeit` times a small piece of code, and `cProfile` shows where a whole program spends its time.

```python
import cProfile
import io
import pstats
import timeit


def slow_unique(items):
    out = []
    for x in items:
        if x not in out:          # linear scan of a list
            out.append(x)
    return out


def fast_unique(items):
    return list(dict.fromkeys(items))    # dicts keep insertion order


data = list(range(2000)) * 2
assert slow_unique(data) == fast_unique(data)

t_slow = timeit.timeit(lambda: slow_unique(data), number=3)
t_fast = timeit.timeit(lambda: fast_unique(data), number=3)
assert t_fast < t_slow

profiler = cProfile.Profile()
profiler.enable()
slow_unique(data)
profiler.disable()
report = io.StringIO()
pstats.Stats(profiler, stream=report).sort_stats("cumulative").print_stats(5)
assert "slow_unique" in report.getvalue()     # the report names the hot function
```

Three habits make measurements trustworthy:

- **Measure at more than one size.** Doubling the input and seeing the time double suggests $O(n)$; seeing it quadruple suggests $O(n^2)$. One measurement tells you nothing about growth.
- **Profile before guessing.** The slow part is often not where you expect. Fix the function at the top of the profile first.
- **Keep the old version** so you can check that the fast one still gives the same answers (see the end of this chapter).

## 2. Repeated work: precompute or cache

Look for the same value being computed more than once. The fix is to compute it once and store it.

**Slow version.** For each query, sum a range of the list. Each query costs $O(n)$.

```python
def range_sums_slow(nums, queries):
    return [sum(nums[lo:hi]) for lo, hi in queries]   # O(n) per query
```

**Fixed with precomputation.** A [prefix sum](./prefix-sums) array stores the running total, so any range sum is one subtraction.

```python
def range_sums_fast(nums, queries):
    prefix = [0]
    for x in nums:
        prefix.append(prefix[-1] + x)                 # prefix[i] = sum of nums[:i]
    return [prefix[hi] - prefix[lo] for lo, hi in queries]   # O(1) per query


def test_range_sums():
    nums = [5, -2, 7, 1, 4]
    queries = [(0, 5), (1, 3), (2, 2), (4, 5)]
    assert range_sums_slow(nums, queries) == range_sums_fast(nums, queries) == [15, 5, 0, 4]
```

Forms that repeated work takes, and their fixes:

| Symptom | Fix |
|---|---|
| The same function call with the same arguments | Cache the result (`functools.cache`), which is [memoization](./dynamic-programming) |
| Recomputing a sum, min, max or count over overlapping ranges | Prefix sums, a [sliding window](./two-pointers-and-sliding-window), or a running value |
| A computation inside a loop that does not depend on the loop variable | Move it outside the loop |
| Searching for the same kind of thing many times | Build an index once: a dict, a set or a sorted list |
| Sorting inside a loop | Sort once outside, or keep a heap |

## 3. Pointless work: prune and exit early

Look for work whose result cannot matter.

- **Early exit.** If you only need to know whether something exists, return at the first hit. `any(...)` and `all(...)` do this for you.
- **Stop when the answer cannot improve.** If the list is sorted and the current value already exceeds the target, the rest are larger too. Break.
- **Prune a search.** In [backtracking](./backtracking), abandon a partial solution as soon as it violates a constraint or provably cannot beat the best answer so far. That second idea is [branch and bound](./branch-and-bound).
- **Skip symmetric cases.** If `(i, j)` and `(j, i)` are equivalent, loop over `j > i` only.

```python
def has_pair_with_sum_sorted(nums, target):
    """nums is sorted ascending. Is there a pair summing to target?"""
    for i, x in enumerate(nums):
        if x + x > target and x >= 0:
            break                     # every later pair is even larger: stop
        for y in nums[i + 1:]:
            if x + y == target:
                return True           # early exit at the first hit
            if x + y > target:
                break                 # rest of the row is larger too
    return False


def test_has_pair():
    assert has_pair_with_sum_sorted([1, 2, 4, 9], 6) is True
    assert has_pair_with_sum_sorted([1, 2, 4, 9], 7) is False
    assert has_pair_with_sum_sorted([-5, -1, 0, 3], -6) is True
    assert has_pair_with_sum_sorted([], 3) is False
```

Pruning usually leaves the worst-case complexity unchanged but can make typical cases far faster. This particular function is still $O(n^2)$ in the worst case. The real fix is a different algorithm (two pointers, question 6), which shows why pruning is not the last step of the checklist.

## 4. Wrong data structure

Ask what operation the code performs most, and whether the current structure makes that operation cheap. This table covers most cases. The Python costs are in [What common operations cost](../python/operation-costs).

| The code keeps doing this | With this structure | Cost | Use instead | Cost |
|---|---|---|---|---|
| `x in items` | list | $O(n)$ | set or dict | $O(1)$ average |
| Remove or insert at the front | list (`pop(0)`, `insert(0, x)`) | $O(n)$ | `collections.deque` | $O(1)$ |
| Repeatedly take the smallest | list with `min` or re-sorting | $O(n)$ or $O(n \log n)$ | [heap](./heaps) | $O(\log n)$ |
| Count occurrences | nested loops or `list.count` | $O(n)$ each | `collections.Counter` | $O(1)$ average |
| Find the insert position in sorted data | linear scan | $O(n)$ | [binary search](./binary-search) (`bisect`) | $O(\log n)$ |
| Prefix lookups over many words | scanning every word | $O(\text{total length})$ | [trie](./tries) | $O(\text{prefix length})$ |
| "Are these two things connected?" repeatedly | BFS each time | $O(V + E)$ | [union-find](./graph-algorithms) | nearly $O(1)$ |
| Build a string piece by piece | `s += piece` | up to $O(n^2)$ total | list and `"".join` | $O(n)$ total |

A classic one-line fix:

```python
def common_items_slow(a, b):
    return [x for x in a if x in b]          # b is a list: O(len(a) * len(b))


def common_items_fast(a, b):
    b_set = set(b)                           # one O(len(b)) pass
    return [x for x in a if x in b_set]      # O(len(a)) on average


def test_common_items():
    a, b = [1, 2, 3, 4, 2], [2, 4, 6]
    assert common_items_slow(a, b) == common_items_fast(a, b) == [2, 4, 2]
```

## 5. Shrink the input

Sometimes the algorithm is fine but it is being fed more than it needs.

- **Deduplicate.** If duplicates cannot change the answer, convert to a set first.
- **Filter early.** Drop items that can never be part of an answer before the expensive step. For example, in "longest concatenation with unique characters", a word that repeats a letter internally can never be used, so remove it before the search.
- **Compress.** Replace each item with a smaller representation. A word made of lowercase letters can become a 26-bit integer (see [bit manipulation](./bit-manipulation)). Large coordinate values can be replaced by their rank.
- **Sort first.** Sorting costs $O(n \log n)$ once and often unlocks two pointers, binary search, greedy choices and early exits.
- **Bound the range.** If only the last $k$ items or the top $k$ items matter, keep only those.

## 6. Wrong algorithm

If the code is still over budget after questions 2 to 5, the approach itself has to change. The budget table tells you the target complexity, and the target suggests the tool:

| From | To | Usual move |
|---|---|---|
| $O(n^2)$ pairs | $O(n)$ | Hash map of what you have seen, or two pointers on sorted data |
| $O(n^2)$ over all subarrays | $O(n)$ | Sliding window or prefix sums with a hash map |
| $O(n)$ search per query | $O(\log n)$ | Sort once, then binary search |
| $O(2^n)$ recursion with repeated subproblems | polynomial | Dynamic programming |
| $O(n \cdot k)$ repeated minimum | $O(n \log k)$ | Heap |
| $O(n^2)$ "next greater element" scans | $O(n)$ | Monotonic stack |
| Repeated graph searches | one search | BFS from all sources at once, or union-find |

Here is the pair-sum function from question 3 with the algorithm changed. Because the input is sorted, two pointers find the answer in one pass:

```python
def has_pair_two_pointers(nums, target):
    lo, hi = 0, len(nums) - 1
    while lo < hi:
        s = nums[lo] + nums[hi]
        if s == target:
            return True
        if s < target:
            lo += 1        # need a bigger sum: move the small end up
        else:
            hi -= 1        # need a smaller sum: move the big end down
    return False


def test_two_pointers_agrees():
    import random
    rng = random.Random(1)
    for _ in range(300):
        nums = sorted(rng.randint(-10, 10) for _ in range(rng.randint(0, 8)))
        target = rng.randint(-20, 20)
        assert has_pair_two_pointers(nums, target) == has_pair_with_sum_sorted(nums, target)
```

That test is worth noticing. When you optimize code, keep the slow version and check the fast version against it on random small inputs. This is the most reliable way to catch a broken optimization. [Unit testing in Python](../python/unit-testing) covers the technique in more detail.

## Working through the checklist

Suppose you are handed this function and told it is too slow for 200,000 words:

```python
def count_anagram_pairs_slow(words):
    count = 0
    for i in range(len(words)):
        for j in range(len(words)):
            if i < j and sorted(words[i]) == sorted(words[j]):
                count += 1
    return count
```

1. **Budget.** $n$ = 200,000, so $O(n^2)$ is 40 billion comparisons. The target is about $O(n \log n)$ or $O(n)$ times the word length.
2. **Repeated work.** `sorted(words[i])` is recomputed for every pair. Compute each word's sorted form once.
3. **Pointless work.** Half the loop iterations fail `i < j`. Start `j` at `i + 1`. Still quadratic.
4. **Data structure.** We are grouping equal keys. That is what a dict or `Counter` does.
5. **Shrink.** Not needed here.
6. **Algorithm.** Group words by sorted form. A group of size $g$ contributes $g(g-1)/2$ pairs.

```python
from collections import Counter


def count_anagram_pairs_fast(words):
    groups = Counter("".join(sorted(w)) for w in words)
    return sum(g * (g - 1) // 2 for g in groups.values())


def test_anagram_pairs():
    words = ["listen", "silent", "enlist", "google", "gogole", "cat"]
    assert count_anagram_pairs_slow(words) == count_anagram_pairs_fast(words) == 4
    assert count_anagram_pairs_fast([]) == 0
```

The result is $O(n \cdot L \log L)$ for word length $L$, down from $O(n^2 \cdot L \log L)$.

## Common traps

- **Optimizing before measuring the budget.** If $n \le 100$, the $O(n^2)$ solution is already fine. Say so and move on.
- **Micro-optimizing.** Replacing `x * 2` with `x << 1` changes nothing that matters. Change the complexity class first.
- **Trading time for memory without noticing.** A cache or index costs space. State the new space complexity.
- **Breaking correctness.** Every optimization is a chance to introduce a bug. Keep the slow version as a test oracle.
- **Hidden linear operations.** `in` on a list, `list.pop(0)`, slicing, `min`, `max`, `sum`, `count`, `index`, and string concatenation all hide a loop. A single innocent-looking line inside a loop can make the code quadratic.
- **Assuming hashing is free.** Hash map operations are $O(1)$ on average, but hashing a long string or tuple costs time proportional to its length.

## Explain it simply

Slow code is slow for a small number of reasons. It does the same work twice, it does work nobody needs, it uses a container that makes its most common operation expensive, it is fed more data than necessary, or the whole approach is wrong for the size of the problem. First find out how fast it needs to be, from the size of the input. Then check those reasons in order, cheapest fix first, and keep the slow version around to prove the fast one still gives the same answers.

## Practice questions

1. The input size is at most 18. What does that suggest about the intended solution?
2. $n$ is up to 200,000 and you have an $O(n^2)$ solution. Roughly how many steps is that, and what complexity should you aim for?
3. Name three symptoms of repeated work and the fix for each.
4. Why does pruning usually not change the worst-case complexity?
5. A loop calls `queue.pop(0)` on a list. What is the cost and the fix?
6. What is the purpose of keeping the brute-force version after you optimize?
7. In what order should you ask the six checklist questions, and why is "wrong algorithm" last?

::: details Answers
1. An exponential solution is expected, such as trying all $2^{18} \approx 262{,}000$ subsets, backtracking, or bitmask DP.
2. About $4 \times 10^{10}$ steps, which is far too slow. Aim for $O(n \log n)$ or $O(n)$.
3. Same function call repeated: memoize. Overlapping range sums: prefix sums or a sliding window. Loop-invariant computation inside a loop: hoist it out. (Also: repeated searches, fixed by building a dict or set.)
4. An adversarial input can be built where the pruning condition never fires, so the full search still runs. Pruning improves typical cases.
5. `pop(0)` shifts every remaining element, so it is $O(n)$ per call and $O(n^2)$ over the loop. Use `collections.deque` and `popleft()`, which is $O(1)$.
6. It is a test oracle: run both on many small random inputs and compare. It also stays available as a fallback.
7. Budget, repeated work, pointless work, data structure, shrink the input, algorithm. The first sets the target, the middle four are cheap local edits, and changing the algorithm is a rewrite, so try it only when the cheaper fixes are not enough.
:::

## Suggested problems

- [303. Range Sum Query - Immutable](https://leetcode.com/problems/range-sum-query-immutable/) (repeated work)
- [49. Group Anagrams](https://leetcode.com/problems/group-anagrams/) (data structure)
- [167. Two Sum II - Input Array Is Sorted](https://leetcode.com/problems/two-sum-ii-input-array-is-sorted/) (algorithm change)
- [1239. Maximum Length of a Concatenated String with Unique Characters](https://leetcode.com/problems/maximum-length-of-a-concatenated-string-with-unique-characters/) (shrink the input, compress, prune)
- [70. Climbing Stairs](https://leetcode.com/problems/climbing-stairs/) (cache repeated subproblems)

## Further reading

- [Python wiki: TimeComplexity](https://wiki.python.org/moin/TimeComplexity). The cost of built-in list, dict, set and deque operations.
- [Tech Interview Handbook: algorithms study cheatsheet](https://www.techinterviewhandbook.org/algorithms/study-cheatsheet/) by Yangshun Tay (MIT license). Per-topic techniques and things to look out for.
- [MIT OpenCourseWare 6.006](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/). The first lectures cover the cost model behind these estimates.
