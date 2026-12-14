---
title: "Prefix sums"
description: "Running totals that make any range sum one subtraction: prefix arrays, subarray sum equals k, difference arrays and 2D prefix sums."
---

# Prefix sums

A **prefix sum** array stores the running total of a list, so the sum of any range is one subtraction instead of a loop. The same idea gives difference arrays for range updates and 2D prefix sums for rectangles.

## Where this fits

The [sliding window](./two-pointers-and-sliding-window) handles "best contiguous range" problems as long as growing the window always pushes its summary in one direction. It breaks for sums when numbers can be negative, and it does nothing for answering many unrelated range queries. Prefix sums cover both gaps.

The idea is an instance of "precompute to avoid repeated work" from [Optimizing unfamiliar code](./optimizing-code): spend $O(n)$ once to build an array of running totals, and then the sum of **any** contiguous range is the difference of two entries. Combined with the complement-lookup pattern from [Arrays, strings and hashing](./arrays-and-hashing#_2-complement-lookup-is-my-partner-already-here), it solves a family of subarray problems in one pass.

## The prefix array

Given `nums`, define `prefix[i]` as the sum of the **first `i` elements**, `nums[0] + ... + nums[i-1]`. So `prefix[0] = 0` (the sum of nothing) and `prefix` has length $n + 1$.

<figure>
<svg viewBox="0 0 400 170" width="400" role="img" aria-label="An array of five numbers and its prefix array of six numbers, with one range sum highlighted">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="80" y="30" width="56" height="34"/><rect x="136" y="30" width="56" height="34"/><rect x="192" y="30" width="56" height="34"/><rect x="248" y="30" width="56" height="34"/><rect x="304" y="30" width="56" height="34"/>
    <rect x="52" y="110" width="56" height="34"/><rect x="108" y="110" width="56" height="34"/><rect x="164" y="110" width="56" height="34"/><rect x="220" y="110" width="56" height="34"/><rect x="276" y="110" width="56" height="34"/><rect x="332" y="110" width="56" height="34"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="3.5">
    <rect x="136" y="30" width="168" height="34" rx="2"/>
    <rect x="108" y="110" width="56" height="34" rx="2"/>
    <rect x="276" y="110" width="56" height="34" rx="2"/>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="14" text-anchor="middle">
    <text x="108" y="52">3</text><text x="164" y="52">1</text><text x="220" y="52">4</text><text x="276" y="52">1</text><text x="332" y="52">5</text>
    <text x="80" y="132">0</text><text x="136" y="132">3</text><text x="192" y="132">4</text><text x="248" y="132">8</text><text x="304" y="132">9</text><text x="360" y="132">14</text>
    <g font-size="11">
      <text x="108" y="22">0</text><text x="164" y="22">1</text><text x="220" y="22">2</text><text x="276" y="22">3</text><text x="332" y="22">4</text>
      <text x="80" y="160">0</text><text x="136" y="160">1</text><text x="192" y="160">2</text><text x="248" y="160">3</text><text x="304" y="160">4</text><text x="360" y="160">5</text>
    </g>
    <g font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
      <text x="34" y="52">nums</text><text x="22" y="132">prefix</text>
      <text x="220" y="90">1 + 4 + 1 = prefix[4] - prefix[1] = 9 - 3 = 6</text>
    </g>
  </g>
</svg>
<figcaption>The prefix array is one longer than the input and sits "between" the elements: <code>prefix[i]</code> is the total of everything to the left of position <code>i</code>.</figcaption>
</figure>

The sum of `nums[lo:hi]` (index `lo` up to but not including `hi`) is everything before `hi` minus everything before `lo`:

$$
\text{sum}(\texttt{nums[lo:hi]}) = \texttt{prefix[hi]} - \texttt{prefix[lo]}
$$

```python
def build_prefix(nums):
    prefix = [0]
    for x in nums:
        prefix.append(prefix[-1] + x)
    return prefix


nums = [3, 1, 4, 1, 5]
prefix = build_prefix(nums)
assert prefix == [0, 3, 4, 8, 9, 14]
assert prefix[4] - prefix[1] == sum(nums[1:4]) == 6
assert prefix[5] - prefix[0] == sum(nums) == 14

# Every range agrees with the direct sum.
for lo in range(len(nums) + 1):
    for hi in range(lo, len(nums) + 1):
        assert prefix[hi] - prefix[lo] == sum(nums[lo:hi])
```

Building is $O(n)$ time and space. Each query is then $O(1)$ instead of $O(n)$.

Why the formula holds: `prefix[hi]` is the sum of the first `hi` elements. Split those into the first `lo` elements and the rest, which are exactly `nums[lo:hi]`. So `prefix[hi] = prefix[lo] + sum(nums[lo:hi])`, and rearranging gives the formula. Nothing in that argument cares whether the numbers are positive, which is why prefix sums keep working where the sliding window fails.

If you have taken calculus, this is the discrete version of a familiar fact. The prefix array plays the role of an antiderivative: the "area" of a range is the antiderivative at the right end minus its value at the left end. The difference array later in this chapter plays the role of the derivative, and the two operations undo each other.

The leading zero is what keeps the formula free of special cases. Without it, a range starting at index 0 needs its own branch. Using the same half-open convention as Python slices also means there is no `+ 1` or `- 1` to remember. If a problem gives an **inclusive** range `[left, right]`, the sum is `prefix[right + 1] - prefix[left]`.

The standard library builds the same array:

```python
from itertools import accumulate

assert list(accumulate([3, 1, 4, 1, 5], initial=0)) == [0, 3, 4, 8, 9, 14]
```

### A first application: the pivot index

Find an index where the sum of the elements to its left equals the sum of the elements to its right. With the total known, a running left sum is all you need. This is a prefix sum kept in one variable.

```python
def pivot_index(nums):
    total = sum(nums)
    left = 0
    for i, x in enumerate(nums):
        if left == total - left - x:     # right side = total - left - nums[i]
            return i
        left += x
    return -1


assert pivot_index([1, 7, 3, 6, 5, 6]) == 3      # 1 + 7 + 3 == 5 + 6
assert pivot_index([1, 2, 3]) == -1
```

## Subarray sum equals k

**Problem:** count the contiguous subarrays whose sum is exactly `k`. The numbers may be negative, so a sliding window does not work.

Brute force with a prefix array checks every pair `(lo, hi)`: $O(n^2)$. To do better, rewrite the condition. The subarray `nums[lo:hi]` sums to `k` exactly when

$$
\texttt{prefix[hi]} - \texttt{prefix[lo]} = k
\quad\Longleftrightarrow\quad
\texttt{prefix[lo]} = \texttt{prefix[hi]} - k .
$$

So, standing at position `hi` with running sum `prefix[hi]`, the number of subarrays that **end here** and sum to `k` equals the number of **earlier** prefix sums equal to `prefix[hi] - k`. That is a complement lookup, exactly like Two Sum, with a hash map from prefix-sum value to how many times it has occurred.

```python
from collections import defaultdict


def subarray_sum_count(nums, k):
    seen = defaultdict(int)     # prefix-sum value -> how many times seen so far
    seen[0] = 1                 # the empty prefix
    running = count = 0
    for x in nums:
        running += x
        count += seen[running - k]     # earlier prefixes that complete a sum of k
        seen[running] += 1             # only now record the current prefix
    return count


assert subarray_sum_count([1, 1, 1], 2) == 2
assert subarray_sum_count([1, 2, 3], 3) == 2            # [1, 2] and [3]
assert subarray_sum_count([1, -1, 0], 0) == 3           # [1, -1], [0], [1, -1, 0]
assert subarray_sum_count([3], 3) == 1
```

Trace for `[1, 2, 3]`, `k = 3`:

| `x` | `running` | `running - k` | `seen` before | `count` |
|---|---|---|---|---|
| 1 | 1 | -2 | `{0: 1}` | 0 |
| 2 | 3 | 0 | `{0: 1, 1: 1}` | 1 |
| 3 | 6 | 3 | `{0: 1, 1: 1, 3: 1}` | 2 |

Time $O(n)$, space $O(n)$. Two details carry all the bugs:

- **`seen[0] = 1`.** It stands for the empty prefix, `prefix[0]`. Without it, subarrays that start at index 0 are never counted (in the trace, `[1, 2]` is found through it).
- **Look up before you record.** If you add the current prefix to the map first and `k` is 0, the current prefix matches itself and you count an empty subarray.

### Variations on the same idea

The pattern is always: decide what must be true of two prefix values for the range between them to be an answer, then store what you need about earlier prefixes in a hash map.

**Longest subarray with sum `k`.** Store the **first** index at which each prefix value occurs. The earliest occurrence gives the longest range.

```python
def longest_subarray_with_sum(nums, k):
    first_index = {0: 0}        # prefix value -> smallest i with prefix[i] equal to it
    running = best = 0
    for i, x in enumerate(nums, start=1):
        running += x
        if running - k in first_index:
            best = max(best, i - first_index[running - k])
        first_index.setdefault(running, i)      # keep the earliest occurrence only
    return best


assert longest_subarray_with_sum([1, -1, 5, -2, 3], 3) == 4     # [1, -1, 5, -2]
assert longest_subarray_with_sum([-2, -1, 2, 1], 1) == 2        # [-1, 2]
```

**Equal numbers of 0s and 1s.** Treat each 0 as $-1$. A range has equally many of each exactly when its sum is 0, which is the previous function with `k = 0`.

```python
def longest_balanced(bits):
    return longest_subarray_with_sum([1 if b == 1 else -1 for b in bits], 0)


assert longest_balanced([0, 1, 0]) == 2
assert longest_balanced([0, 0, 1, 1, 0]) == 4
```

**Sums divisible by `k`.** `prefix[hi] - prefix[lo]` is divisible by `k` exactly when the two prefixes have the **same remainder** modulo `k`. Count remainders.

```python
def subarrays_divisible_by(nums, k):
    seen = defaultdict(int)
    seen[0] = 1
    running = count = 0
    for x in nums:
        running += x
        r = running % k          # Python's % is never negative for positive k
        count += seen[r]
        seen[r] += 1
    return count


assert subarrays_divisible_by([4, 5, 0, -2, -3, 1], 5) == 7
assert subarrays_divisible_by([5], 9) == 0
```

In Python, `-7 % 5` is `3`, so remainders are already in the range `0..k-1`. In languages where `%` can return a negative number you must normalize it.

## Difference arrays: many range updates

Prefix sums answer many range **queries** on an array that does not change. The mirror problem is many range **updates** followed by one read of the final array: "add `v` to every element from `lo` to `hi`", repeated $q$ times. Doing each update directly is $O(n)$, so $O(q \cdot n)$ in total.

A **difference array** `diff` records only where the values change: `diff[i]` is how much element `i` differs from element `i - 1`. Adding `v` to a whole range changes just two differences: the step up at `lo` and the step back down just past `hi`. Afterwards, a prefix sum of `diff` rebuilds the array.

```python
def apply_range_updates(n, updates):
    """updates: list of (lo, hi, v) meaning add v to positions lo..hi inclusive."""
    diff = [0] * (n + 1)               # one extra slot so hi + 1 never overflows
    for lo, hi, v in updates:
        diff[lo] += v                  # values rise by v starting at lo
        diff[hi + 1] -= v              # and fall back after hi
    result, running = [], 0
    for i in range(n):
        running += diff[i]
        result.append(running)
    return result


assert apply_range_updates(5, [(1, 3, 2), (2, 4, 3), (0, 2, -1)]) == [-1, 1, 4, 5, 3]
```

Each update is $O(1)$ and the final sweep is $O(n)$: $O(n + q)$ in total.

The same idea solves "how many things are active at each moment" problems. To check whether a car with `capacity` seats can serve trips given as `(passengers, start, end)`, add passengers at each start and remove them at each end, then sweep:

```python
def can_carpool(trips, capacity):
    last_stop = max(end for _, _, end in trips)
    change = [0] * (last_stop + 1)
    for passengers, start, end in trips:
        change[start] += passengers
        change[end] -= passengers          # they get out AT end, so no + 1 here
    load = 0
    for delta in change:
        load += delta
        if load > capacity:
            return False
    return True


assert not can_carpool([(2, 1, 5), (3, 3, 7)], 4)
assert can_carpool([(2, 1, 5), (3, 3, 7)], 5)
assert can_carpool([(2, 1, 5), (3, 5, 7)], 3)
```

Whether the "stop" goes at `hi + 1` or at `end` depends on whether the right end of the range is included. Decide that deliberately each time. When positions are huge or sparse, keep the changes in a dictionary and sweep the sorted keys. That sweep-line form returns in [Greedy algorithms and intervals](./greedy-and-intervals).

## Prefix sums in two dimensions

For a grid, define `P[r][c]` as the sum of the rectangle from the top-left corner down to, but not including, row `r` and column `c`. Again there is one extra row and one extra column of zeros.

<figure>
<svg viewBox="0 0 400 200" width="400" role="img" aria-label="A rectangle query computed from four overlapping corner rectangles">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="60" y="20" width="240" height="160"/>
    <path d="M60 80 L300 80 M150 20 L150 180" stroke-dasharray="5 4"/>
  </g>
  <rect x="150" y="80" width="150" height="100" fill="currentColor" fill-opacity="0.15" stroke="currentColor" stroke-width="3"/>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="105" y="55">A</text><text x="225" y="55">B</text><text x="105" y="135">C</text><text x="225" y="135">D</text>
    <g font-family="ui-monospace, monospace" font-size="11">
      <text x="45" y="24">0</text><text x="45" y="84">r1</text><text x="45" y="184">r2</text>
      <text x="60" y="14">0</text><text x="150" y="14">c1</text><text x="300" y="14">c2</text>
    </g>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="312" y="60">D = whole</text>
    <text x="312" y="78">- (A + B)</text>
    <text x="312" y="96">- (A + C)</text>
    <text x="312" y="114">+ A</text>
  </g>
</svg>
<figcaption>The shaded rectangle D is the whole area minus the strip above it and the strip to its left. The corner A was subtracted twice, so it is added back once.</figcaption>
</figure>

That is inclusion-exclusion, and it gives both the build rule and the query rule:

$$
\begin{aligned}
P[r+1][c+1] &= \text{grid}[r][c] + P[r][c+1] + P[r+1][c] - P[r][c] \\
\text{sum of rows } r_1..r_2{-}1,\ \text{cols } c_1..c_2{-}1 &= P[r_2][c_2] - P[r_1][c_2] - P[r_2][c_1] + P[r_1][c_1]
\end{aligned}
$$

```python
def build_prefix_2d(grid):
    rows, cols = len(grid), len(grid[0])
    P = [[0] * (cols + 1) for _ in range(rows + 1)]
    for r in range(rows):
        for c in range(cols):
            P[r + 1][c + 1] = grid[r][c] + P[r][c + 1] + P[r + 1][c] - P[r][c]
    return P


def region_sum(P, r1, c1, r2, c2):
    """Sum of grid[r1:r2] restricted to columns c1:c2 (ends excluded)."""
    return P[r2][c2] - P[r1][c2] - P[r2][c1] + P[r1][c1]


grid = [[1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]]
P = build_prefix_2d(grid)
assert region_sum(P, 0, 0, 3, 3) == 45
assert region_sum(P, 1, 1, 3, 3) == 5 + 6 + 8 + 9
assert region_sum(P, 0, 1, 2, 2) == 2 + 5
assert region_sum(P, 2, 2, 2, 2) == 0            # empty region
```

Building is $O(r \cdot c)$. Each rectangle query is $O(1)$.

## Beyond sums

The trick works for any operation that can be **undone**: if you know the combined value of a long prefix and of a short prefix, you can recover the value of the range between them.

| Operation | Combine | Undo |
|---|---|---|
| Sum | `+` | `-` |
| XOR | `^` | `^` (XOR is its own inverse) |
| Product (no zeros) | `*` | `/` |
| Count of items with a property | `+` | `-` |

It does **not** work for `min` or `max`: knowing the minimum of a prefix tells you nothing about the minimum of a range inside it. Running prefix maximums and suffix maximums are still useful (for example in Trapping Rain Water), but only for ranges that touch one end of the array.

```python
def count_vowels_in_ranges(s, queries):
    """For each (lo, hi), the number of vowels in s[lo:hi]."""
    prefix = [0]
    for ch in s:
        prefix.append(prefix[-1] + (ch in "aeiou"))
    return [prefix[hi] - prefix[lo] for lo, hi in queries]


assert count_vowels_in_ranges("leetcode", [(0, 4), (4, 8), (0, 8)]) == [2, 2, 4]
```

A reminder of when **not** to reach for this: if the array is modified between queries, each change invalidates $O(n)$ prefix entries. Mixed updates and queries need a Fenwick tree or a segment tree, which have their own chapter: [Segment trees, Fenwick trees and sparse tables](./segment-and-fenwick-trees).

## Complexity summary

| Technique | Build | Per operation | Space |
|---|---|---|---|
| Prefix array | $O(n)$ | $O(1)$ query | $O(n)$ |
| Prefix sum with hash map | one $O(n)$ pass | | $O(n)$ |
| Difference array | $O(n)$ final sweep | $O(1)$ update | $O(n)$ |
| 2D prefix | $O(r \cdot c)$ | $O(1)$ query | $O(r \cdot c)$ |

## Common traps

- **Off-by-one in the prefix array.** Use length $n + 1$ with `prefix[0] = 0`, and half-open ranges. For an inclusive `[left, right]`, the sum is `prefix[right + 1] - prefix[left]`.
- **Forgetting `seen[0] = 1`** (or `first_index = {0: 0}`). Subarrays starting at index 0 go missing.
- **Recording the current prefix before looking up.** With `k = 0` this counts empty subarrays.
- **Overwriting the first index** in "longest" problems. Use `setdefault` so the earliest occurrence survives.
- **Using a sliding window for sums with negative numbers.** Use the hash map version.
- **Negative remainders** in languages other than Python.
- **Difference array too short.** Allocate `n + 1` so that writing at `hi + 1` is always in range.
- **Getting the signs wrong in 2D.** Subtract two strips, add the corner back. Draw the picture.
- **Using prefix sums on an array that changes.** Every update costs $O(n)$ to repair.

## Explain it simply

Picture the distance markers along a motorway. Each marker shows the total distance from the start of the road. To find how far it is between two towns, you do not measure the road again. You subtract one marker from the other.

A prefix sum array is that set of markers for a list of numbers: at every position it records the total of everything so far. Writing the markers takes one pass. After that, the total of any stretch is one subtraction, however long the stretch is.

The cleverer trick in this chapter uses the markers backwards. Suppose you want a stretch of road exactly 50 km long. Standing at the marker that reads 180, the question becomes "was there a marker that read 130?". If you have been jotting down every marker you passed, you can answer that immediately. That is all the hash map version does.

A difference array is the opposite kind of note. Instead of writing the height of every step of a staircase, you write only where the height changes and by how much. Raising a whole section then means changing two notes, one where the rise starts and one where it ends.

## Practice questions

1. For `nums = [2, -1, 3, 4]`, write out the prefix array and use it to compute the sum of `nums[1:3]`.
2. Why does the prefix array have $n + 1$ entries?
3. In `subarray_sum_count`, what does the entry `seen[0] = 1` represent?
4. Why does the hash map solution work with negative numbers when a sliding window does not?
5. For the longest subarray with sum `k`, why do we store only the first index of each prefix value?
6. How do you count subarrays whose sum is divisible by `k`, and why does it work?
7. You must apply 100,000 "add `v` to positions `lo..hi`" updates to an array of length 100,000 and then print it. What is the cost of the direct approach and of a difference array?
8. Write the formula for the sum of a rectangle from a 2D prefix array and explain the `+` term.
9. Why can you not answer range-minimum queries with a prefix-minimum array?

::: details Answers
1. `prefix = [0, 2, 1, 4, 8]`. `sum(nums[1:3]) = prefix[3] - prefix[1] = 4 - 2 = 2`, which is `-1 + 3`.
2. There are $n + 1$ prefixes of an array of length $n$, including the empty one. The entry `prefix[0] = 0` makes ranges that start at index 0 follow the same formula as all the others.
3. The empty prefix, whose sum is 0. It lets a subarray that starts at index 0 and sums to `k` be counted, because then `running - k` is 0.
4. It never assumes that extending a range increases its sum. It uses only the identity `sum(lo:hi) = prefix[hi] - prefix[lo]`, which holds for any numbers, and looks up the needed earlier prefix directly.
5. For a fixed end, the range is longest when its start is as early as possible. Later occurrences of the same prefix value could only give shorter ranges.
6. Keep a count of each remainder `running % k` seen so far (starting with remainder 0 seen once). At each position, add the count of the current remainder. Two prefixes with equal remainders differ by a multiple of `k`, so the range between them is divisible by `k`.
7. Direct: up to $10^5 \times 10^5 = 10^{10}$ element updates. Difference array: $10^5$ constant-time updates plus one $O(n)$ sweep, about $2 \times 10^5$ steps.
8. `P[r2][c2] - P[r1][c2] - P[r2][c1] + P[r1][c1]`. The two subtracted strips overlap in the top-left corner rectangle, which therefore gets subtracted twice and has to be added back once.
9. Minimum has no inverse. Subtraction lets you remove a prefix from a longer prefix, but the minimum of a prefix does not determine the minimum of a range inside it: the smallest element may lie in the part you want to exclude.
:::

## Suggested problems

- [303. Range Sum Query - Immutable](https://leetcode.com/problems/range-sum-query-immutable/)
- [724. Find Pivot Index](https://leetcode.com/problems/find-pivot-index/)
- [560. Subarray Sum Equals K](https://leetcode.com/problems/subarray-sum-equals-k/)
- [525. Contiguous Array](https://leetcode.com/problems/contiguous-array/)
- [974. Subarray Sums Divisible by K](https://leetcode.com/problems/subarray-sums-divisible-by-k/)
- [523. Continuous Subarray Sum](https://leetcode.com/problems/continuous-subarray-sum/)
- [238. Product of Array Except Self](https://leetcode.com/problems/product-of-array-except-self/)
- [1109. Corporate Flight Bookings](https://leetcode.com/problems/corporate-flight-bookings/): difference array.
- [1094. Car Pooling](https://leetcode.com/problems/car-pooling/): difference array.
- [304. Range Sum Query 2D - Immutable](https://leetcode.com/problems/range-sum-query-2d-immutable/)

## Further reading

- [Tech Interview Handbook: Array cheatsheet](https://www.techinterviewhandbook.org/algorithms/array/) (MIT license), which lists precomputation with prefix and suffix sums among the array techniques.
- [Python documentation: `itertools.accumulate`](https://docs.python.org/3/library/itertools.html#itertools.accumulate)
- In this book: [Optimizing unfamiliar code](./optimizing-code) for the general "precompute repeated work" idea.
