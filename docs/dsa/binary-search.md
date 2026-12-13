---
title: "Binary search"
description: "Halving the search space with an invariant: exact search, leftmost and rightmost positions, the first-true view, searching on the answer, and rotated arrays."
---

# Binary search

**Binary search** finds a target in a sorted array by comparing with the middle element and discarding the half that cannot contain it, which takes $O(\log n)$ steps. The same idea works on any yes-or-no condition that flips once, including searching for the answer to an optimization problem.

## Where this fits

Searching an unsorted list means looking at every element: $O(n)$. If the list is **sorted** (see [Sorting](./sorting)), one comparison with the middle element tells you which half the target must be in, and the other half can be discarded without looking at it. Repeating that takes $O(\log n)$ steps. [Big-O](./big-o#growth-rates) showed what that means: about 20 steps for a million elements, about 30 for a billion.

Binary search has a reputation for being easy to describe and hard to get right. The off-by-one errors and infinite loops come from writing the loop by pattern-matching instead of from a clear statement of what the two boundaries mean. This chapter therefore leans on **invariants**: for each variant we state what is always true of `lo` and `hi`, and the code follows from that.

The chapter also makes a bigger point. Binary search is not really about sorted arrays. It works on any yes-or-no question whose answers go "no, no, ..., no, yes, yes, ..., yes". Finding where the answers flip is the real algorithm, and it applies to problems with no array in sight.

## The idea

Looking for 23 in a sorted list of 10 numbers:

<figure>
<svg viewBox="0 0 410 200" width="410" role="img" aria-label="Three steps of binary search for 23, each halving the range under consideration">
  <defs>
    <g id="bsrow">
      <rect x="10" y="0" width="38" height="28"/><rect x="48" y="0" width="38" height="28"/><rect x="86" y="0" width="38" height="28"/><rect x="124" y="0" width="38" height="28"/><rect x="162" y="0" width="38" height="28"/><rect x="200" y="0" width="38" height="28"/><rect x="238" y="0" width="38" height="28"/><rect x="276" y="0" width="38" height="28"/><rect x="314" y="0" width="38" height="28"/><rect x="352" y="0" width="38" height="28"/>
    </g>
    <g id="bsnums">
      <text x="29" y="19">2</text><text x="67" y="19">5</text><text x="105" y="19">8</text><text x="143" y="19">12</text><text x="181" y="19">16</text><text x="219" y="19">23</text><text x="257" y="19">38</text><text x="295" y="19">56</text><text x="333" y="19">72</text><text x="371" y="19">91</text>
    </g>
  </defs>
  <g fill="none" stroke="currentColor" stroke-width="1">
    <use href="#bsrow" y="20"/><use href="#bsrow" y="84"/><use href="#bsrow" y="148"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="3.5">
    <rect x="10" y="20" width="380" height="28"/>
    <rect x="200" y="84" width="190" height="28"/>
    <rect x="200" y="148" width="76" height="28"/>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle">
    <use href="#bsnums" y="20"/><use href="#bsnums" y="84"/><use href="#bsnums" y="148"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="10" y="64">mid is 16. Too small: discard it and everything left.</text>
    <text x="10" y="128">mid is 56. Too big: discard it and everything right.</text>
    <text x="10" y="192">mid is 23. Found, after 3 comparisons.</text>
  </g>
</svg>
<figcaption>The thick box is the range that could still contain the target. Each comparison halves it.</figcaption>
</figure>

**Why $\log n$ steps.** Each step at least halves the number of candidates. Starting from $n$, after $k$ steps at most $n / 2^k$ remain. That drops below 1 when $2^k > n$, so $k \approx \log_2 n$.

**Why sortedness is essential.** The step "the middle is too small, so everything to its left is too small as well" is only valid because the list is sorted. Sorted order lets one comparison tell you something about half the elements at once.

**It is also optimal.** Any algorithm that finds things by comparisons gets a yes-or-no answer each time, so $k$ comparisons can tell apart at most $2^k$ outcomes. With $n$ possible positions you need $2^k \ge n$, so at least $\log_2 n$ comparisons. This is the same counting argument as the [sorting lower bound](./sorting#why-comparison-sorts-cannot-beat-n-log-n).

## Exact search

```python
def binary_search(nums, target):
    """Returns an index of target in sorted nums, or -1."""
    lo, hi = 0, len(nums) - 1          # candidates are nums[lo..hi], both ends INCLUDED
    while lo <= hi:                    # while at least one candidate remains
        mid = (lo + hi) // 2
        if nums[mid] == target:
            return mid
        if nums[mid] < target:
            lo = mid + 1               # mid and everything left of it are too small
        else:
            hi = mid - 1               # mid and everything right of it are too big
    return -1


data = [2, 5, 8, 12, 16, 23, 38, 56, 72, 91]
assert binary_search(data, 23) == 5
assert binary_search(data, 2) == 0 and binary_search(data, 91) == 9
assert binary_search(data, 7) == -1
assert binary_search([], 1) == -1
```

**The invariant:** if `target` is in the list at all, its index is in the closed range `[lo, hi]`.

Every line can be checked against it:

- **Initialization.** The range is the whole list, so the invariant holds trivially.
- **`lo = mid + 1`.** We just saw `nums[mid] < target`. Because the list is sorted, indices up to and including `mid` hold values that are too small. Excluding them keeps the invariant.
- **`hi = mid - 1`.** The mirror argument.
- **Loop condition `lo <= hi`.** The closed range `[lo, hi]` is non-empty exactly when `lo <= hi`. With `lo == hi` there is still one candidate to check.
- **Termination.** `mid` is always within `[lo, hi]`, and each branch removes `mid` from the range. So the range shrinks every iteration and the loop must end.
- **Return `-1`.** The loop ended with an empty range. By the invariant, the target is not in the list.

Time $O(\log n)$, space $O(1)$.

::: tip About overflow
In languages with fixed-size integers, `lo + hi` can overflow for huge arrays, so the midpoint is written `lo + (hi - lo) // 2`. Python integers do not overflow, so `(lo + hi) // 2` is safe here.
:::

## Leftmost and rightmost positions

Exact search has two weaknesses. With duplicates it returns **some** matching index, not a predictable one. And when the target is absent it reports only `-1`, not where the target would belong. A more useful question is:

> What is the first index whose value is at least `target`?

This is called the **lower bound** or leftmost insertion point. If the target is present, it is the index of its first occurrence. If not, it is where the target would have to be inserted to keep the list sorted.

Think of each index as answering the question "is `nums[i] >= target`?". Because the list is sorted, the answers look like this, for target 4:

```text
index:        0   1   2   3   4   5
value:        1   3   4   4   4   9
>= 4 ?        no  no  yes yes yes yes
                      ^ first yes: index 2
```

We are searching for the boundary between the no's and the yes's. The answer can be any index from `0` to `n` (it is `n` when every answer is "no"), so the search range has $n + 1$ possibilities and it is natural to let `hi` start at `len(nums)`.

```python
def lower_bound(nums, target):
    """First index i with nums[i] >= target. Returns len(nums) if there is none."""
    lo, hi = 0, len(nums)
    while lo < hi:
        mid = (lo + hi) // 2
        if nums[mid] < target:
            lo = mid + 1           # mid answers "no": the boundary is to its right
        else:
            hi = mid               # mid answers "yes": it might be the first yes, keep it
    return lo


values = [1, 3, 4, 4, 4, 9]
assert lower_bound(values, 4) == 2       # first occurrence
assert lower_bound(values, 5) == 5       # absent: where it would go
assert lower_bound(values, 0) == 0
assert lower_bound(values, 10) == 6      # larger than everything
assert lower_bound([], 7) == 0
```

**The invariant:** every index before `lo` answers "no", and every index from `hi` onwards answers "yes" (treating index `n` as an automatic "yes"). The unknown region is `[lo, hi)`.

- `nums[mid] < target` means `mid` is a "no", so `lo = mid + 1` keeps "everything before `lo` is no".
- Otherwise `mid` is a "yes", so `hi = mid` keeps "everything from `hi` on is yes". We must **not** write `hi = mid - 1` here: `mid` may be the answer.
- The loop runs while the unknown region is non-empty (`lo < hi`). Because `mid < hi` whenever `lo < hi`, both branches shrink the region, so it terminates.
- When `lo == hi`, everything before that index is "no" and everything from it on is "yes". It is the boundary.

The **upper bound** asks for the first index whose value is **strictly greater** than the target. Only the comparison changes.

```python
def upper_bound(nums, target):
    """First index i with nums[i] > target."""
    lo, hi = 0, len(nums)
    while lo < hi:
        mid = (lo + hi) // 2
        if nums[mid] <= target:
            lo = mid + 1
        else:
            hi = mid
    return lo


assert upper_bound(values, 4) == 5
assert upper_bound(values, 4) - lower_bound(values, 4) == 3       # how many 4s there are
assert upper_bound(values, 2) == lower_bound(values, 2) == 1      # absent: both agree
```

Together they answer every question about a sorted list:

| Question | Answer |
|---|---|
| Is `x` present? | `i = lower_bound(x)`; check `i < n and nums[i] == x` |
| First occurrence of `x` | `lower_bound(x)` |
| Last occurrence of `x` | `upper_bound(x) - 1` |
| How many equal `x`? | `upper_bound(x) - lower_bound(x)` |
| How many less than `x`? | `lower_bound(x)` |
| Largest value at most `x` | index `upper_bound(x) - 1` (if not `-1`) |

Python provides both in the `bisect` module:

```python
from bisect import bisect_left, bisect_right, insort

assert bisect_left(values, 4) == lower_bound(values, 4) == 2
assert bisect_right(values, 4) == upper_bound(values, 4) == 5

scores = [10, 20, 40]
insort(scores, 30)                     # insert keeping sorted order
assert scores == [10, 20, 30, 40]
```

`insort` finds the position in $O(\log n)$, but the insertion itself shifts elements, so it is $O(n)$. A sorted list maintained with `insort` does not give $O(\log n)$ updates.

## The general form: first true

Nothing in `lower_bound` actually used the array except to answer one yes-or-no question about `mid`. Pull that question out into a function and you have the general algorithm:

> Given a predicate that is `False` for a while and then `True` from some point on, find the first value where it is `True`.

```python
def first_true(lo, hi, pred):
    """Smallest x in [lo, hi) with pred(x) True, or hi if there is none.
    Requires pred to be monotonic: once True, True for every larger x."""
    while lo < hi:
        mid = (lo + hi) // 2
        if pred(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


assert first_true(0, len(values), lambda i: values[i] >= 4) == 2
assert first_true(0, 100, lambda x: x * x >= 50) == 8          # smallest x with x*x >= 50
```

The only requirement is that the predicate is **monotonic**: it never switches back from true to false. A sorted array is just one way of getting a monotonic predicate. Whenever a problem says "find the smallest value such that..." or "the largest value such that...", check whether the condition is monotonic. If it is, binary search applies.

For example, the integer square root (the largest $r$ with $r^2 \le x$) is one less than the first $r$ with $r^2 > x$:

```python
def integer_sqrt(x):
    return first_true(0, x + 2, lambda r: r * r > x) - 1


assert [integer_sqrt(x) for x in (0, 1, 8, 9, 15, 16, 10**12)] == [0, 1, 2, 3, 3, 4, 10**6]
```

## Searching on the answer

Many optimization problems have this shape: "what is the smallest capacity (or speed, or size) for which the task can be done in time?". Two facts make binary search work:

1. **Checking a given answer is easy.** Given a candidate capacity, simulate and see whether it works.
2. **Feasibility is monotonic.** If capacity $c$ works, any larger capacity works too.

So the predicate `feasible(c)` is "no, no, ..., yes, yes", and the smallest feasible value is the first true.

**Example.** Packages with given weights must be shipped in order within `days` days. Each day the ship is loaded with consecutive packages up to its capacity. What is the smallest capacity that works?

```python
def ship_within_days(weights, days):
    def feasible(capacity):
        used, load = 1, 0
        for w in weights:
            if load + w > capacity:        # this package starts a new day
                used += 1
                load = 0
            load += w
        return used <= days

    lo = max(weights)                      # must be able to carry the heaviest package
    hi = sum(weights)                      # carries everything in one day: certainly feasible
    return first_true(lo, hi, feasible)    # if nothing below hi works, the answer is hi


assert ship_within_days([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 5) == 15
assert ship_within_days([3, 2, 2, 4, 1, 4], 3) == 6
assert ship_within_days([5], 1) == 5
```

The recipe has four parts, and each needs a moment's thought:

1. **What is being searched?** The answer itself (a capacity), not an index.
2. **What are the bounds?** `lo` must be at or below the smallest possibly feasible value, and `hi` must be a value known to be feasible. Wrong bounds are the usual bug.
3. **Is the predicate monotonic, and why?** Here: more capacity never needs more days.
4. **What does one check cost?** Here $O(n)$.

Total time is $O(n \log R)$, where $R$ is the size of the answer range (`sum - max`). The simulation is cheap and the logarithm makes even a range of billions take about 30 checks.

The same recipe, searching for a **minimum eating speed** so that all piles are finished within `h` hours:

```python
def min_eating_speed(piles, h):
    def hours_needed(speed):
        return sum((p + speed - 1) // speed for p in piles)    # ceiling division

    return first_true(1, max(piles), lambda s: hours_needed(s) <= h)


assert min_eating_speed([3, 6, 7, 11], 8) == 4
assert min_eating_speed([30, 11, 23, 4, 20], 5) == 30
```

To find the **largest** value for which something holds (the predicate is "yes, yes, ..., no, no"), search for the first value where it **fails** and subtract one, as `integer_sqrt` did.

## Rotated sorted arrays

A sorted array is **rotated** when some front portion has been moved to the back: `[4, 5, 6, 7, 0, 1, 2]`. It is no longer sorted, but it has enough structure for binary search, which makes it a good test of whether you understand the invariant or only the template.

### Finding the minimum

Assume distinct values. Compare each element with the **last** element. Elements in the moved front portion are all greater than the last element. Elements from the minimum onwards are all less than or equal to it.

```text
value:          4    5    6    7    0    1    2
<= last (2)?    no   no   no   no   yes  yes  yes
```

That is a monotonic predicate, and the minimum is its first true.

```python
def find_min_rotated(nums):
    return nums[first_true(0, len(nums) - 1, lambda i: nums[i] <= nums[-1])]


assert find_min_rotated([4, 5, 6, 7, 0, 1, 2]) == 0
assert find_min_rotated([1, 2, 3]) == 1          # not rotated at all
assert find_min_rotated([2, 1]) == 1
assert find_min_rotated([7]) == 7
```

### Searching for a target

Cut a rotated array anywhere and **at least one of the two halves is sorted**, because the rotation point (the single place where the order breaks) can only be in one of them. You can tell which half is sorted by comparing its two ends. And for a sorted half, checking whether the target lies inside it is a simple range test. So each step still discards half.

```python
def search_rotated(nums, target):
    lo, hi = 0, len(nums) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if nums[mid] == target:
            return mid
        if nums[lo] <= nums[mid]:                    # left half nums[lo..mid] is sorted
            if nums[lo] <= target < nums[mid]:
                hi = mid - 1                         # target is inside the sorted left half
            else:
                lo = mid + 1
        else:                                        # right half nums[mid..hi] is sorted
            if nums[mid] < target <= nums[hi]:
                lo = mid + 1                         # target is inside the sorted right half
            else:
                hi = mid - 1
    return -1


rotated = [4, 5, 6, 7, 0, 1, 2]
assert [search_rotated(rotated, x) for x in rotated] == [0, 1, 2, 3, 4, 5, 6]
assert search_rotated(rotated, 3) == -1
assert search_rotated([1], 1) == 0 and search_rotated([3, 1], 1) == 1
```

The invariant is the same as for exact search ("if the target exists, it is in `[lo, hi]`"). What changed is how we decide which half to keep. With duplicates, `nums[lo] <= nums[mid]` no longer identifies a sorted half reliably (consider `[1, 0, 1, 1, 1]`), and the worst case becomes $O(n)$.

## Other places the idea appears

- **A sorted matrix.** If each row is sorted and each row starts after the previous one ends, the matrix is one long sorted list. Search index `i` in `0..rows*cols-1` and read cell `(i // cols, i % cols)`.
- **A peak element.** In an array where neighbours differ, if `nums[mid] < nums[mid + 1]` then there is a peak somewhere to the right (keep climbing and you must stop at a peak or the end). That is enough to discard a half, even though the array is not sorted at all. The lesson: binary search needs a reason to discard half, not sortedness as such.
- **Real numbers.** For a continuous monotonic function, repeat the halving a fixed number of times (say 60 to 100) or until the interval is smaller than the tolerance. There is no `+ 1` because there is no "next" real number.
- **Search trees.** A [binary search tree](./trees) is binary search turned into a data structure: each node is a "middle" and its subtrees are the halves. It keeps the $O(\log n)$ search and adds cheap insertion, which a sorted array lacks.

## Choosing between the two loop styles

This chapter used two shapes. They are both correct. What matters is not mixing their parts.

| | Closed range `[lo, hi]` | Half-open range `[lo, hi)` |
|---|---|---|
| Start | `lo, hi = 0, n - 1` | `lo, hi = 0, n` |
| Loop | `while lo <= hi` | `while lo < hi` |
| Updates | `lo = mid + 1`, `hi = mid - 1` | `lo = mid + 1`, `hi = mid` |
| Ends with | empty range, return inside loop | `lo == hi`, the boundary |
| Best for | finding an exact match | finding a boundary (first true) |

If you remember one, remember the half-open "first true" form. Exact search is `lower_bound` plus one equality check.

## Common traps

- **Infinite loop from `lo = mid`.** With `mid = (lo + hi) // 2`, when `hi == lo + 1` the midpoint equals `lo`, so `lo = mid` makes no progress. Either use `lo = mid + 1`, or if you truly need `lo = mid`, round the midpoint up: `mid = (lo + hi + 1) // 2`.
- **Mixing the two styles,** such as `while lo < hi` with `hi = mid - 1`. Write down what `lo` and `hi` mean and derive each line.
- **`hi = mid - 1` when `mid` could be the answer** in a boundary search.
- **Wrong initial bounds.** In `lower_bound`, `hi` must start at `n`, not `n - 1`, or the "insert at the end" answer is unreachable. In answer search, `hi` must be a value that is certainly feasible.
- **Binary search on unsorted data,** or with a predicate that is not monotonic. The algorithm runs and returns nonsense.
- **Not checking the result.** `lower_bound` returns a position, not proof of presence. Check `i < n and nums[i] == target`.
- **Forgetting empty and single-element inputs.** Trace them by hand.
- **Thinking `insort` is $O(\log n)$.** The search is. The insertion is $O(n)$.
- **Off-by-one in ceiling division.** Use `(a + b - 1) // b` for positive integers. Float division can round wrongly for large values.

## Explain it simply

Think of the guessing game where a friend picks a number between 1 and 100 and tells you "higher" or "lower" after each guess. Nobody sensible guesses 1, 2, 3 in order. You guess 50. Whatever the reply, half the numbers are ruled out. Then you guess the middle of what is left. Seven guesses are always enough for 100 numbers, and only twenty for a million, because every guess cuts the possibilities in half.

That works because the numbers are in order, so a single reply tells you something about a whole half at once. If the feedback were only "wrong", you would be back to trying every number.

The deeper version is that you do not need a list of numbers at all. You just need a question whose answer flips once. "Is a truck that carries this much big enough to deliver everything in five days?" If the answer is no for small trucks and yes for every truck past some size, you can find the exact size where it flips by guessing in the middle, the same way as in the game. That turns "what is the smallest truck that works?", which sounds hard, into a series of easy "does this truck work?" checks.

The part that trips people up is the edges: when to stop, and whether the middle guess is thrown away or kept. The cure is to say precisely what you know at every moment ("everything left of here is too small, everything from there on is big enough") and make sure each step keeps that statement true.

## Practice questions

1. Why does binary search take $O(\log n)$ steps? Why does it require sorted input?
2. In exact search with a closed range, why is the loop condition `lo <= hi` and not `lo < hi`?
3. State the invariant for `lower_bound` and explain why the update is `hi = mid` and not `hi = mid - 1`.
4. How do you count the occurrences of `x` in a sorted list in $O(\log n)$?
5. What goes wrong with `lo = mid` when `mid = (lo + hi) // 2`? Give a concrete `lo` and `hi`.
6. What two properties must a problem have for "binary search on the answer" to apply?
7. In `ship_within_days`, why are the bounds `max(weights)` and `sum(weights)`?
8. In a rotated sorted array with distinct values, how do you know which half around `mid` is sorted?
9. What is the cost of `bisect.insort` and why?
10. What is the time complexity of `min_eating_speed` for $n$ piles with largest pile $m$?

::: details Answers
1. Each comparison halves the number of remaining candidates, and $n$ can be halved about $\log_2 n$ times before reaching 1. Sorted order is what allows one comparison at the middle to rule out an entire half.
2. The closed range `[lo, hi]` still contains one candidate when `lo == hi`. Stopping at `lo < hi` would skip checking it (for example, searching a one-element list).
3. Every index before `lo` has a value less than the target, and every index from `hi` on has a value at least the target. When `nums[mid] >= target`, `mid` itself may be the first such index, so it must stay in play: `hi = mid`.
4. `upper_bound(x) - lower_bound(x)`, or `bisect_right(nums, x) - bisect_left(nums, x)`.
5. With `lo = 3`, `hi = 4`: `mid = 3`, and `lo = mid` leaves `lo = 3` unchanged, so the loop never ends. Rounding the midpoint up, `(lo + hi + 1) // 2`, fixes it.
6. A candidate answer can be checked efficiently, and feasibility is monotonic in the answer (if one value works, so do all larger ones, or all smaller ones).
7. A capacity below the heaviest package can never ship that package, so nothing smaller can be feasible. A capacity equal to the total ships everything in one day, so it is always feasible. The answer lies between them.
8. Compare the ends: if `nums[lo] <= nums[mid]`, the left half is sorted. Otherwise the break in order is in the left half, so the right half is sorted.
9. $O(n)$. Finding the position is $O(\log n)$, but inserting into a Python list shifts all later elements.
10. $O(n \log m)$: the search range is `1..m`, so about $\log_2 m$ checks, each summing over $n$ piles.
:::

## Suggested problems

Classic:

- [704. Binary Search](https://leetcode.com/problems/binary-search/)
- [35. Search Insert Position](https://leetcode.com/problems/search-insert-position/)
- [34. Find First and Last Position of Element in Sorted Array](https://leetcode.com/problems/find-first-and-last-position-of-element-in-sorted-array/)
- [278. First Bad Version](https://leetcode.com/problems/first-bad-version/): first true, exactly.
- [69. Sqrt(x)](https://leetcode.com/problems/sqrtx/)
- [74. Search a 2D Matrix](https://leetcode.com/problems/search-a-2d-matrix/)

Rotated arrays and other structure:

- [153. Find Minimum in Rotated Sorted Array](https://leetcode.com/problems/find-minimum-in-rotated-sorted-array/)
- [33. Search in Rotated Sorted Array](https://leetcode.com/problems/search-in-rotated-sorted-array/)
- [162. Find Peak Element](https://leetcode.com/problems/find-peak-element/)
- [981. Time Based Key-Value Store](https://leetcode.com/problems/time-based-key-value-store/)

Searching on the answer:

- [875. Koko Eating Bananas](https://leetcode.com/problems/koko-eating-bananas/)
- [1011. Capacity To Ship Packages Within D Days](https://leetcode.com/problems/capacity-to-ship-packages-within-d-days/)
- [410. Split Array Largest Sum](https://leetcode.com/problems/split-array-largest-sum/) (hard)
- [4. Median of Two Sorted Arrays](https://leetcode.com/problems/median-of-two-sorted-arrays/) (hard)

## Further reading

- [Python documentation: `bisect`](https://docs.python.org/3/library/bisect.html)
- [Tech Interview Handbook: Sorting and searching cheatsheet](https://www.techinterviewhandbook.org/algorithms/sorting-searching/) (MIT license).
- [MIT OpenCourseWare 6.006, Spring 2020](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/): lecture 1 uses search as an early example, and lectures 6 and 7 turn the idea into binary search trees.
- [Wikipedia: Binary search](https://en.wikipedia.org/wiki/Binary_search), which also covers the history of bugs in published implementations.
