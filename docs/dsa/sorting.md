---
title: "Sorting"
description: "How insertion sort, merge sort, quicksort, quickselect and counting sort work and why, the n log n lower bound, stability, and sort keys in Python."
seoTitle: "Sorting algorithms: merge sort, quicksort, quickselect"
---

# Sorting

A **sorting algorithm** puts items in order. This chapter explains how insertion sort, merge sort, quicksort and counting sort work, why comparison sorting cannot beat $O(n \log n)$, and how quickselect finds the k-th smallest item without a full sort.

## Where this fits

Sorting is the most common preprocessing step in computing. Once data is in order, problems that looked hard become easy: duplicates sit next to each other, the smallest and largest are at the ends, [two pointers](./two-pointers-and-sliding-window) can walk inward, and [binary search](./binary-search) can find anything in $O(\log n)$. Question 5 of the checklist in [Optimizing unfamiliar code](./optimizing-code), "can the input be shrunk or rearranged first?", is very often answered by "sort it".

Sorting algorithms are also the classic place to learn three ideas that run through the rest of this book:

- **Divide and conquer** (merge sort, quicksort), which depends on [recursion](./recursion).
- **Invariants** as a way to argue that a loop is correct.
- **Lower bounds:** a proof that no algorithm of a certain kind can do better.

In practice you will call the built-in sort. The reason to study the algorithms is that their ideas get reused: the merge step, the partition step and quickselect all solve problems that are not about sorting at all.

## What sorting gives you, and what it costs

Python's built-in sort takes $O(n \log n)$ time in the worst case and $O(n)$ extra space. Treat sorting as an $O(n \log n)$ purchase. It is worth making when what you do afterwards is cheaper than $O(n^2)$ would have been.

```python
nums = [5, 2, 9, 1]
assert sorted(nums) == [1, 2, 5, 9]      # returns a NEW list
assert nums == [5, 2, 9, 1]              # original untouched
result = nums.sort()                     # sorts IN PLACE ...
assert result is None                    # ... and returns None
assert nums == [1, 2, 5, 9]
```

## Insertion sort: the simple baseline

Insertion sort is how most people sort a hand of cards. Keep the left part sorted. Take the next card and slide it left past every larger card until it is in place.

```python
def insertion_sort(nums):
    nums = nums[:]                           # work on a copy
    for i in range(1, len(nums)):
        x = nums[i]
        j = i - 1
        while j >= 0 and nums[j] > x:        # shift larger elements one step right
            nums[j + 1] = nums[j]
            j -= 1
        nums[j + 1] = x
    return nums


assert insertion_sort([5, 2, 9, 1, 5]) == [1, 2, 5, 5, 9]
assert insertion_sort([]) == []
```

Trace for `[5, 2, 9, 1]`, with the sorted part before the bar:

| Step | State |
|---|---|
| start | `5 ❘ 2 9 1` |
| insert 2 | `2 5 ❘ 9 1` |
| insert 9 | `2 5 9 ❘ 1` |
| insert 1 | `1 2 5 9 ❘` |

**Why it is correct.** The invariant is: before iteration `i`, the first `i` elements are the original first `i` elements in sorted order. The inner loop puts element `i` into its place among them, so the invariant holds for `i + 1`. When `i` reaches $n$, the whole array is sorted.

**Cost.** Each element may slide past all the elements before it, so the worst case (reverse-sorted input) is $1 + 2 + \dots + (n-1) = O(n^2)$. On input that is already sorted, the inner loop never runs and the cost is $O(n)$. More precisely, the number of shifts equals the number of **inversions**: pairs that are in the wrong order relative to each other. That makes insertion sort good for small or nearly sorted inputs, which is why real library sorts use it on small pieces. Space is $O(1)$ if done in place.

To do better than $O(n^2)$ in general, an algorithm has to fix many inversions with one comparison. Divide and conquer does that.

## Merge sort

**Idea:** split the list in half, sort each half (recursively), and **merge** the two sorted halves into one sorted list.

Merging is the two-pointer walk from the [previous chapter](./two-pointers-and-sliding-window#one-pointer-per-sequence): look at the front of each half, take the smaller, repeat. It is $O(n)$ because every comparison places one element.

```python
def merge(left, right):
    out = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:          # <= keeps equal elements in original order
            out.append(left[i])
            i += 1
        else:
            out.append(right[j])
            j += 1
    out.extend(left[i:])
    out.extend(right[j:])
    return out


def merge_sort(nums):
    if len(nums) <= 1:                   # base case: nothing to sort
        return nums[:]
    mid = len(nums) // 2
    return merge(merge_sort(nums[:mid]), merge_sort(nums[mid:]))


assert merge([1, 4, 9], [2, 3, 10]) == [1, 2, 3, 4, 9, 10]
assert merge_sort([5, 2, 9, 1, 5, 6]) == [1, 2, 5, 5, 6, 9]
assert merge_sort([]) == [] and merge_sort([7]) == [7]
```

<figure>
<svg viewBox="0 0 400 250" width="400" role="img" aria-label="Merge sort splitting eight numbers down to single elements and merging them back in sorted order">
  <g fill="none" stroke="currentColor" stroke-width="1.2">
    <path d="M200 32 L110 58 M200 32 L290 58 M110 80 L60 106 M110 80 L160 106 M290 80 L240 106 M290 80 L340 106"/>
    <path d="M60 128 L110 164 M160 128 L110 164 M240 128 L290 164 M340 128 L290 164 M110 186 L200 214 M290 186 L200 214" stroke-dasharray="4 3"/>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle">
    <text x="200" y="26">5 2 9 1 7 3 8 6</text>
    <text x="110" y="74">5 2 9 1</text><text x="290" y="74">7 3 8 6</text>
    <text x="60" y="122">5 2</text><text x="160" y="122">9 1</text><text x="240" y="122">7 3</text><text x="340" y="122">8 6</text>
    <text x="110" y="180">1 2 5 9</text><text x="290" y="180">3 6 7 8</text>
    <text x="200" y="232">1 2 3 5 6 7 8 9</text>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="6" y="74">split</text><text x="6" y="180">merge</text>
  </g>
</svg>
<figcaption>Solid lines split, dashed lines merge. (The levels that split pairs into single elements and merge them back are not drawn.) Each level handles all n elements once, and there are about log n levels.</figcaption>
</figure>

**Why it is correct.** By induction on the length. Lists of length 0 or 1 are sorted. For a longer list, assume both recursive calls return sorted halves. The merge always takes the smallest element not yet taken (it must be at the front of one of the halves, since both are sorted), so its output is sorted.

**Why it is $O(n \log n)$.** Each level of the picture does $O(n)$ work in total across its merges. The list is halved at each level, so there are about $\log_2 n$ levels. As a recurrence: $T(n) = 2T(n/2) + O(n)$, which solves to $O(n \log n)$. This holds for every input: merge sort has no bad cases.

**Space.** $O(n)$ for the merged output, plus $O(\log n)$ call stack.

### The merge step is useful on its own

Because a merge compares elements across two halves in sorted order, it can count things about pairs in $O(n \log n)$ that would take $O(n^2)$ directly. The standard example is counting inversions, pairs $i < j$ with `nums[i] > nums[j]`. When the merge takes an element from the right half, every element still waiting in the left half is larger than it and sits before it in the original order, so each of them forms an inversion with it.

```python
def count_inversions(nums):
    """Returns (sorted copy, number of pairs i < j with nums[i] > nums[j])."""
    if len(nums) <= 1:
        return nums[:], 0
    mid = len(nums) // 2
    left, a = count_inversions(nums[:mid])
    right, b = count_inversions(nums[mid:])
    out, i, j, cross = [], 0, 0, 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            out.append(left[i])
            i += 1
        else:
            out.append(right[j])
            j += 1
            cross += len(left) - i       # everything left in `left` is bigger
    out.extend(left[i:])
    out.extend(right[j:])
    return out, a + b + cross


assert count_inversions([2, 4, 1, 3, 5]) == ([1, 2, 3, 4, 5], 3)
assert count_inversions([3, 2, 1])[1] == 3
assert count_inversions([1, 2, 3])[1] == 0
```

Inversions can also be counted with a Fenwick tree; see [Segment trees, Fenwick trees and sparse tables](./segment-and-fenwick-trees#coordinate-compression-and-counting).

## Quicksort

Merge sort does the easy part first (split down the middle) and the real work afterwards (merge). Quicksort does the work first: **partition** the list around a chosen **pivot** so that smaller elements are on the left and larger ones on the right. The pivot is then in its final position, and the two sides can be sorted independently with nothing to merge.

The clearest version builds new lists:

```python
import random


def quicksort_simple(nums):
    if len(nums) <= 1:
        return nums[:]
    pivot = random.choice(nums)
    smaller = [x for x in nums if x < pivot]
    equal = [x for x in nums if x == pivot]
    larger = [x for x in nums if x > pivot]
    return quicksort_simple(smaller) + equal + quicksort_simple(larger)


assert quicksort_simple([5, 2, 9, 1, 5, 6]) == [1, 2, 5, 5, 6, 9]
```

The practical version partitions **in place** with swaps. This is the Lomuto scheme: `store` marks the boundary of the "less than pivot" region.

```python
def partition(nums, lo, hi):
    """Partitions nums[lo..hi] around a random pivot. Returns the pivot's final index."""
    p = random.randint(lo, hi)
    nums[p], nums[hi] = nums[hi], nums[p]        # park the pivot at the end
    pivot = nums[hi]
    store = lo
    for i in range(lo, hi):
        if nums[i] < pivot:
            nums[store], nums[i] = nums[i], nums[store]
            store += 1
    nums[store], nums[hi] = nums[hi], nums[store]   # pivot into its final slot
    return store


def quicksort(nums, lo=0, hi=None):
    if hi is None:
        hi = len(nums) - 1
    if lo >= hi:
        return
    p = partition(nums, lo, hi)
    quicksort(nums, lo, p - 1)
    quicksort(nums, p + 1, hi)


data = [5, 2, 9, 1, 5, 6, 0]
quicksort(data)
assert data == [0, 1, 2, 5, 5, 6, 9]
```

**Why partition is correct.** The loop keeps this invariant: everything in `nums[lo..store-1]` is less than the pivot, and everything in `nums[store..i-1]` is greater than or equal to it. Each new element either extends the second region (do nothing) or is swapped to the end of the first region. At the end, swapping the pivot into `store` puts it between the two regions.

**Cost.** Partition is $O(n)$. What happens next depends on the pivot:

- If the pivot lands near the middle every time, the sizes halve, and the picture is the same as merge sort: $O(n \log n)$.
- If the pivot is always the smallest or largest element, one side is empty and the other has $n - 1$ elements. The levels cost $n + (n-1) + \dots + 1 = O(n^2)$.

With a fixed pivot rule such as "always the last element", the bad case is triggered by ordinary input: an already sorted list. Choosing the pivot **at random** means no particular input is bad. The expected cost is $O(n \log n)$ for every input, and the quadratic case requires a long run of bad luck. An intuition for why: a random pivot lands in the middle half of the values half of the time, and a pivot in the middle half shrinks the problem to at most three quarters of its size. So about every second level makes real progress, and the depth stays $O(\log n)$.

**Space.** In place, apart from the call stack: $O(\log n)$ expected depth.

One weakness of the Lomuto scheme: with many equal elements, everything equal to the pivot goes to one side, and an all-equal array degrades to $O(n^2)$. The fix is a three-way partition.

### Three-way partition (Dutch national flag)

Split into three regions: less than, equal to, and greater than the pivot. One pass, three pointers.

```python
def three_way_partition(nums, pivot):
    """Rearranges nums in place into  < pivot | == pivot | > pivot."""
    low, mid, high = 0, 0, len(nums) - 1
    while mid <= high:
        if nums[mid] < pivot:
            nums[low], nums[mid] = nums[mid], nums[low]
            low += 1
            mid += 1
        elif nums[mid] > pivot:
            nums[mid], nums[high] = nums[high], nums[mid]
            high -= 1                    # do NOT advance mid: the swapped-in value is unchecked
        else:
            mid += 1


colors = [2, 0, 2, 1, 1, 0]
three_way_partition(colors, 1)
assert colors == [0, 0, 1, 1, 2, 2]
```

The invariant: `nums[:low]` is less than the pivot, `nums[low:mid]` equals it, `nums[high+1:]` is greater, and `nums[mid:high+1]` is not yet examined. The loop ends when the unexamined region is empty.

## Quickselect: the k-th smallest without sorting

To find only the element that **would** be at index `k` after sorting (the median, the k-th largest), you do not need to sort everything. Partition once. The pivot lands at its final index `p`. If `p == k`, you are done. Otherwise the answer is on one known side, and the other side can be ignored completely.

```python
def quickselect(nums, k):
    """Returns the element that would be at index k if nums were sorted."""
    nums = nums[:]
    lo, hi = 0, len(nums) - 1
    while True:
        p = partition(nums, lo, hi)
        if p == k:
            return nums[p]
        if p < k:
            lo = p + 1
        else:
            hi = p - 1


def kth_largest(nums, k):
    return quickselect(nums, len(nums) - k)


sample = [3, 2, 1, 5, 6, 4]
assert [quickselect(sample, i) for i in range(6)] == [1, 2, 3, 4, 5, 6]
assert kth_largest(sample, 2) == 5
```

**Why it is $O(n)$ on average.** Quicksort recurses into both sides. Quickselect continues into one. With reasonable pivots the sizes go $n, n/2, n/4, \dots$, and

$$
n + \frac{n}{2} + \frac{n}{4} + \dots < 2n .
$$

A geometric series again, as in the [amortized analysis of dynamic arrays](./big-o#amortized-cost). The worst case is still $O(n^2)$ with unlucky pivots. The alternative for top-k problems is a [heap](./heaps), at $O(n \log k)$.

The expected-time bounds are proved in [Randomized algorithms](./randomized-algorithms#analyzing-randomized-quickselect-and-quicksort).

## Why comparison sorts cannot beat n log n

Insertion sort, merge sort and quicksort learn about the input only by **comparing** two elements. Any such algorithm needs at least about $n \log_2 n$ comparisons in the worst case. The argument is short and worth knowing, because it is a rare example of proving that something is impossible.

1. An input of $n$ distinct elements could be in any of $n!$ orders, and the algorithm has to behave differently for each (it must apply a different rearrangement to each).
2. Each comparison has two outcomes. After $c$ comparisons, the algorithm has seen one of at most $2^c$ possible sequences of outcomes, so it can distinguish at most $2^c$ cases.
3. Therefore $2^c \ge n!$, which means $c \ge \log_2(n!)$.
4. $n!$ is at least $(n/2)^{n/2}$, because the largest $n/2$ factors are each at least $n/2$. So $\log_2(n!) \ge \frac{n}{2}\log_2\frac{n}{2}$, which is $\Omega(n \log n)$.

```python
import math

# For 8 elements, at least 16 comparisons are needed in the worst case.
assert math.ceil(math.log2(math.factorial(8))) == 16
```

So merge sort is optimal among comparison sorts, up to a constant factor. The only way to go faster is to use more than comparisons.

## Sorting without comparisons

If the keys are integers in a small range, you can use them as **array indices**, as in the counting pattern from [Arrays, strings and hashing](./arrays-and-hashing#_3-counting-how-many-of-each). **Counting sort** counts how many times each value occurs and then writes the values out in order.

```python
def counting_sort(nums, max_value):
    """Sorts non-negative integers no larger than max_value."""
    counts = [0] * (max_value + 1)
    for x in nums:
        counts[x] += 1
    out = []
    for value, c in enumerate(counts):
        out.extend([value] * c)
    return out


assert counting_sort([3, 1, 4, 1, 5, 0, 3], 5) == [0, 1, 1, 3, 3, 4, 5]
```

With $n$ elements and $k$ possible values this is $O(n + k)$ time and $O(k)$ extra space. It does not contradict the lower bound, because it never compares two elements. It is only a win when $k$ is not much larger than $n$. Sorting a million 64-bit integers this way would need an impossible count array.

Two relatives, in one sentence each: **radix sort** runs a stable counting sort on one digit at a time, from the least significant digit up, to handle large integers in $O(d \cdot (n + b))$ for $d$ digits in base $b$. **Bucket sort** spreads values into ranges, sorts each range, and concatenates. The `top_k_frequent` function in the hashing chapter was a bucket sort by frequency.

## Stability

A sort is **stable** if elements with equal keys keep their original relative order. It only matters when elements carry more than the key.

```python
people = [("Ana", 30), ("Bo", 25), ("Cy", 30), ("Di", 25)]
by_age = sorted(people, key=lambda p: p[1])
assert by_age == [("Bo", 25), ("Di", 25), ("Ana", 30), ("Cy", 30)]   # ties keep input order
```

Stability is what lets you sort by several keys with several passes: sort by the secondary key first, then by the primary key. The second sort keeps ties in the order the first sort left them. It is also what makes radix sort work.

Merge sort is stable if the merge takes from the left half on ties (the `<=` in `merge`). Insertion sort is stable because it only moves an element past strictly larger ones. In-place quicksort is **not** stable: the long-distance swaps in partition can reorder equal elements. Python's `sort` and `sorted` are guaranteed stable.

## Summary of the algorithms

| Algorithm | Time | Extra space | Stable |
|---|---|---|---|
| Insertion sort | $O(n^2)$, $O(n)$ if nearly sorted | $O(1)$ | Yes |
| Merge sort | $O(n \log n)$ always | $O(n)$ | Yes |
| Quicksort | $O(n \log n)$ expected, $O(n^2)$ worst | $O(\log n)$ | No |
| Quickselect | $O(n)$ expected, $O(n^2)$ worst | $O(1)$ | n/a |
| Counting sort | $O(n + k)$ | $O(k)$ | Can be |
| Python's `sort` | $O(n \log n)$ worst, $O(n)$ on sorted input | $O(n)$ | Yes |

Python's built-in algorithm is a hybrid of merge sort and insertion sort designed by Tim Peters and known as Timsort. It looks for stretches of the input that are already in order ("runs") and merges them, which is why it is so fast on partly sorted data.

## Sorting in Python

The `key` argument is a function applied once to each element. Elements are ordered by comparing their keys.

```python
words = ["banana", "Kiwi", "apple", "fig"]
assert sorted(words) == ["Kiwi", "apple", "banana", "fig"]            # uppercase sorts first
assert sorted(words, key=str.lower) == ["apple", "banana", "fig", "Kiwi"]
assert sorted(words, key=len) == ["fig", "Kiwi", "apple", "banana"]   # stable on ties
assert sorted([3, 1, 2], reverse=True) == [3, 2, 1]
```

Tuples compare element by element, so a tuple key sorts by several criteria at once. Negate a number to reverse just that criterion.

```python
scores = [("ana", 90), ("bo", 85), ("cy", 90)]
ranked = sorted(scores, key=lambda s: (-s[1], s[0]))     # score descending, then name
assert ranked == [("ana", 90), ("cy", 90), ("bo", 85)]

intervals = [[5, 8], [1, 4], [2, 3]]
intervals.sort()                                         # lists compare like tuples
assert intervals == [[1, 4], [2, 3], [5, 8]]
intervals.sort(key=lambda iv: iv[1])                     # by end point
assert intervals == [[2, 3], [1, 4], [5, 8]]
```

Occasionally the order cannot be expressed as a key, only as a rule for comparing two elements. `functools.cmp_to_key` adapts a comparison function (negative means "first argument goes first"). Example: arrange numbers to form the largest possible concatenation. `a` should come before `b` when the string `a + b` is larger than `b + a`.

```python
from functools import cmp_to_key


def largest_number(nums):
    strs = [str(x) for x in nums]

    def compare(a, b):
        if a + b > b + a:
            return -1                  # a first
        if a + b < b + a:
            return 1
        return 0

    strs.sort(key=cmp_to_key(compare))
    return "0" if strs[0] == "0" else "".join(strs)


assert largest_number([3, 30, 34, 5, 9]) == "9534330"
assert largest_number([0, 0]) == "0"
```

Sorting $n$ strings of length $k$ costs $O(n \log n)$ comparisons, each up to $O(k)$, so $O(k \cdot n \log n)$.

## When to reach for sorting

- **Adjacent after sorting:** duplicates, closest pair of values, anagram keys.
- **Order enables a greedy or two-pointer pass:** pair sums, merging intervals ([Greedy algorithms and intervals](./greedy-and-intervals)).
- **Rank questions:** k-th largest, median, top-k (or use quickselect or a heap).
- **Enabling binary search** over the data afterwards.

And when not to: if a hash table solves it in $O(n)$ and order is not needed, sorting is slower. If you need the original positions, sort `(value, index)` pairs or sort a list of indices with a key.

## Common traps

- **`nums = nums.sort()`** sets `nums` to `None`. Use `nums.sort()` alone or `nums = sorted(nums)`.
- **Sorting destroys the original indices.** Keep them alongside the values if the answer needs them.
- **Forgetting that sorting costs $O(n \log n)$** when quoting the complexity of the whole solution.
- **Sorting numbers that are strings.** `sorted(["10", "9"])` gives `["10", "9"]`, because strings compare character by character. Convert with `key=int`.
- **Quicksort with a fixed pivot** on sorted input: $O(n^2)$ time and recursion depth $n$.
- **Advancing `mid` after swapping with `high`** in the three-way partition. The value swapped in has not been examined yet.
- **Using `<` instead of `<=` in merge,** which silently makes merge sort unstable.
- **Assuming stability from an unstable sort,** or relying on multi-pass sorting in a language whose default sort is not stable.
- **Counting sort with a huge value range.** Its cost includes $k$, the size of the range.
- **Mutating a list inside its own `key` function or while it is being sorted.**

## Explain it simply

Sorting means putting things in order, like arranging books by title. The obvious way, which is how most people sort playing cards in their hand, is to take one item at a time and slide it into the right place among the ones already arranged. It works, but with a thousand books each one may have to pass hundreds of others, so the effort grows with the square of the number of books.

Merge sort is the trick you would use with a friend. Split the pile in two and each sort one half. Then combine them by repeatedly looking at the top book of each sorted pile and taking whichever comes first. Combining is quick because you only ever look at two books. Each of you can use the same trick on your own half, splitting again, until the piles are single books, which need no sorting. Halving a pile of a thousand only takes about ten rounds, so the total effort is "a thousand books, handled ten times" instead of "a thousand books times a thousand".

Quicksort is the other natural approach. Pick one book, put everything that comes before it on the left and everything after it on the right, and then deal with each side the same way.

There is also a proof that no method based on asking "which of these two comes first?" can do fundamentally better than merge sort. Each question has two possible answers, and there are so many possible starting orders that you need about $n \log n$ questions just to tell them all apart. It is the same reason twenty yes-or-no questions can only single out one thing among about a million.

## Practice questions

1. What invariant does insertion sort maintain, and when does it run in $O(n)$?
2. Explain why merge sort is $O(n \log n)$ using the levels of its recursion.
3. Why does merge sort need $O(n)$ extra space while quicksort can work in place?
4. What input makes quicksort with "last element as pivot" quadratic, and how does a random pivot help?
5. Why is quickselect $O(n)$ on average when quicksort is $O(n \log n)$?
6. Outline the argument that comparison sorting needs $\Omega(n \log n)$ comparisons.
7. Why does counting sort not violate that lower bound? When is it a bad choice?
8. What does it mean for a sort to be stable? Give a situation where it matters.
9. Write a `key` that sorts a list of `(name, score)` tuples by score descending, breaking ties by name ascending.
10. In the merge-based inversion count, why do we add `len(left) - i` when taking an element from the right half?

::: details Answers
1. Before iteration `i`, the first `i` elements are sorted. It runs in $O(n)$ when the input is already sorted or nearly sorted, because each element moves past very few others. The number of shifts equals the number of inversions.
2. Each level of recursion splits the lists in half, so there are about $\log_2 n$ levels. At each level, all the merges together touch each of the $n$ elements once, costing $O(n)$. Total: $O(n)$ per level times $O(\log n)$ levels.
3. Merging two sorted halves needs somewhere to write the output while both inputs are still being read. Partitioning only swaps elements within the array, so it needs no second array. Quicksort still uses stack space for its recursion.
4. An already sorted (or reverse-sorted) array: the last element is the maximum, so one side of the partition is empty and the problem shrinks by one each time, giving $n + (n-1) + \dots = O(n^2)$. A random pivot makes the split sizes independent of the input order, so no specific input is bad and the expected cost is $O(n \log n)$.
5. After partitioning, quickselect continues into one side only. With decent pivots the sizes shrink geometrically, $n + n/2 + n/4 + \dots < 2n$. Quicksort processes both sides, so every level costs $n$.
6. There are $n!$ possible input orders and each needs a different rearrangement. Each comparison has two outcomes, so $c$ comparisons distinguish at most $2^c$ cases. Hence $2^c \ge n!$ and $c \ge \log_2 n!$, which is $\Omega(n \log n)$.
7. The bound applies only to algorithms that learn about the input through comparisons. Counting sort uses the values as array indices instead. It is a bad choice when the range of values $k$ is much larger than $n$, or the keys are not small integers.
8. Elements with equal keys keep their original relative order. It matters when sorting records by one field after having sorted by another, for example sorting a spreadsheet by department while keeping the earlier ordering by name within each department.
9. `key=lambda t: (-t[1], t[0])`.
10. Both halves are sorted. If `right[j]` is smaller than `left[i]`, it is also smaller than every element after `left[i]` in the left half. All of those came before it in the original array, so each one forms an inversion with it. There are `len(left) - i` of them.
:::

## Suggested problems

- [912. Sort an Array](https://leetcode.com/problems/sort-an-array/): implement merge sort or quicksort yourself.
- [75. Sort Colors](https://leetcode.com/problems/sort-colors/): three-way partition.
- [215. Kth Largest Element in an Array](https://leetcode.com/problems/kth-largest-element-in-an-array/): quickselect or a heap.
- [973. K Closest Points to Origin](https://leetcode.com/problems/k-closest-points-to-origin/)
- [56. Merge Intervals](https://leetcode.com/problems/merge-intervals/): sort, then one pass.
- [179. Largest Number](https://leetcode.com/problems/largest-number/): custom comparison.
- [148. Sort List](https://leetcode.com/problems/sort-list/): merge sort on a linked list.
- [274. H-Index](https://leetcode.com/problems/h-index/): sorting or counting.
- [493. Reverse Pairs](https://leetcode.com/problems/reverse-pairs/) (hard): counting during a merge.

## Further reading

- [MIT OpenCourseWare 6.006, Spring 2020](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/): lecture 3 (sorting) and lecture 5 (linear sorting, including the comparison lower bound).
- [Python documentation: Sorting techniques](https://docs.python.org/3/howto/sorting.html), covering `key`, `reverse`, stability and `cmp_to_key`.
- [Tech Interview Handbook: Sorting and searching cheatsheet](https://www.techinterviewhandbook.org/algorithms/sorting-searching/) (MIT license).
- [CPython source: listsort.txt](https://github.com/python/cpython/blob/main/Objects/listsort.txt), Tim Peters's own description of Timsort.
