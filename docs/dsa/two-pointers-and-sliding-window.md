---
title: "Two pointers and sliding window"
description: "Replacing nested loops with two indices that only move forward: opposite ends, read and write pointers, and fixed and variable sliding windows."
---

# Two pointers and sliding window

The **two pointers** technique walks two indices through an array instead of using nested loops, and a **sliding window** is the special case where the two indices mark the ends of a contiguous range. Both turn many $O(n^2)$ searches into $O(n)$ scans.

## Where this fits

[Arrays, strings and hashing](./arrays-and-hashing) removed an inner loop by remembering things in a hash table. This chapter removes an inner loop a different way: by keeping **two indices** into the array and moving them so that neither ever goes backwards. Since each index can advance at most $n$ times, the whole loop is $O(n)$, usually with $O(1)$ extra space. That is the counting argument from [Big-O](./big-o#not-every-nested-loop-is-quadratic).

The technique shows up in four shapes:

1. **Opposite ends:** one pointer at each end, moving inward. Needs sorted input or symmetry.
2. **Read and write:** both start at the left; one scans, one marks where to put kept elements.
3. **Fast and slow:** both move the same direction at different speeds. Mostly used on [linked lists](./linked-lists).
4. **Sliding window:** the two pointers are the edges of a contiguous range that grows on the right and shrinks on the left.

For each, the question to ask is the same: **what lets me move a pointer and know I have not skipped an answer?**

## Opposite ends

### Warm-up: palindromes

A string is a palindrome if it reads the same in both directions. Compare the outermost pair, then move both pointers inward.

```python
def is_palindrome(s):
    left, right = 0, len(s) - 1
    while left < right:
        if s[left] != s[right]:
            return False
        left += 1
        right -= 1
    return True


assert is_palindrome("racecar") and is_palindrome("abba") and is_palindrome("")
assert not is_palindrome("abca")
```

The loop condition is `left < right`. When the pointers meet in the middle (odd length) the middle character has nothing to compare against, so there is no need for `<=`.

A common variant ignores punctuation and case. Skip the characters that do not count:

```python
def is_palindrome_alnum(s):
    left, right = 0, len(s) - 1
    while left < right:
        if not s[left].isalnum():
            left += 1
        elif not s[right].isalnum():
            right -= 1
        elif s[left].lower() != s[right].lower():
            return False
        else:
            left += 1
            right -= 1
    return True


assert is_palindrome_alnum("A man, a plan, a canal: Panama")
assert not is_palindrome_alnum("race a car")
```

### Pair with a target sum in a sorted array

Given a **sorted** array, find two elements that add up to `target`. Put one pointer at the smallest element and one at the largest, and look at their sum:

- Sum too small: the left element is too small to pair with **anything**, because its largest possible partner is the one at `right`. Move `left` forward.
- Sum too large: by the mirror argument, the right element is too large for anything. Move `right` back.
- Equal: done.

Each step permanently rules out one element, so after at most $n$ steps the pointers meet.

Stated as an invariant: **if a valid pair exists, both of its elements lie in `nums[left..right]`.** It is true at the start, when the range is the whole array. Each move preserves it, because the element we drop has just been shown to pair with nothing that remains. So if the loop ends with the pointers meeting, no pair existed. Another way to see it: picture the $n \times n$ grid of all pairs. Each step crosses out an entire row or column of that grid, which is how $n$ steps manage to cover $n^2$ candidates.

```python
def pair_sum_sorted(nums, target):
    left, right = 0, len(nums) - 1
    while left < right:
        total = nums[left] + nums[right]
        if total == target:
            return [left, right]
        if total < target:
            left += 1
        else:
            right -= 1
    return []


assert pair_sum_sorted([1, 3, 4, 6, 8, 11], 10) == [2, 3]
assert pair_sum_sorted([1, 2, 3], 7) == []
```

Trace for `[1, 3, 4, 6, 8, 11]`, target 10:

| `left` | `right` | Sum | Move |
|---|---|---|---|
| 0 (1) | 5 (11) | 12 | too big, `right` back |
| 0 (1) | 4 (8) | 9 | too small, `left` forward |
| 1 (3) | 4 (8) | 11 | too big, `right` back |
| 1 (3) | 3 (6) | 9 | too small, `left` forward |
| 2 (4) | 3 (6) | 10 | found |

Compared with the hash map solution from the last chapter, this needs the array to be sorted but uses $O(1)$ extra space. If the input is not sorted, sorting first costs $O(n \log n)$ and loses the original indices.

### Three numbers that sum to zero

To find all unique triples that sum to zero, sort, fix the first number with a loop, and run the pair search on the rest. That is $O(n^2)$ instead of the brute-force $O(n^3)$. The work is in skipping duplicates so that each triple is reported once.

```python
def three_sum(nums):
    nums = sorted(nums)
    result = []
    for i in range(len(nums) - 2):
        if i > 0 and nums[i] == nums[i - 1]:
            continue                              # same first number as last time
        left, right = i + 1, len(nums) - 1
        while left < right:
            total = nums[i] + nums[left] + nums[right]
            if total < 0:
                left += 1
            elif total > 0:
                right -= 1
            else:
                result.append([nums[i], nums[left], nums[right]])
                left += 1
                right -= 1
                while left < right and nums[left] == nums[left - 1]:
                    left += 1                     # skip repeated second numbers
    return result


assert three_sum([-1, 0, 1, 2, -1, -4]) == [[-1, -1, 2], [-1, 0, 1]]
assert three_sum([0, 0, 0, 0]) == [[0, 0, 0]]
assert three_sum([1, 2, 3]) == []
```

### Moving the pointer that limits you

Sometimes the array is not sorted but a different argument tells you which pointer to move. Given heights of vertical lines, choose two so that the container they form with the x-axis holds the most water. The area is `width * min(height[left], height[right])`.

Start with the widest container. Any other container is narrower, so it can only be better if its shorter side is taller. Moving the pointer at the **taller** line cannot help: the width shrinks and the height is still capped by the shorter line. So move the pointer at the shorter line.

```python
def max_area(height):
    left, right = 0, len(height) - 1
    best = 0
    while left < right:
        width = right - left
        best = max(best, width * min(height[left], height[right]))
        if height[left] < height[right]:
            left += 1
        else:
            right -= 1
    return best


assert max_area([1, 8, 6, 2, 5, 4, 8, 3, 7]) == 49
assert max_area([1, 1]) == 1
```

This is the template for every opposite-ends problem: find an argument that one of the two current elements can be discarded for good.

## Read and write pointers

To filter or compact an array **in place**, use one pointer to read every element and another to mark where the next kept element goes. The write pointer never overtakes the read pointer, so nothing is overwritten before it is read.

```python
def remove_duplicates_sorted(nums):
    """Keeps one copy of each value in a sorted list, in place. Returns the new length."""
    if not nums:
        return 0
    write = 1
    for read in range(1, len(nums)):
        if nums[read] != nums[write - 1]:     # a value we have not kept yet
            nums[write] = nums[read]
            write += 1
    return write


data = [1, 1, 2, 2, 2, 3]
k = remove_duplicates_sorted(data)
assert k == 3 and data[:k] == [1, 2, 3]


def move_zeroes(nums):
    """Moves all zeros to the end, keeping the order of the other elements."""
    write = 0
    for read in range(len(nums)):
        if nums[read] != 0:
            nums[write], nums[read] = nums[read], nums[write]
            write += 1


data = [0, 1, 0, 3, 12]
move_zeroes(data)
assert data == [1, 3, 12, 0, 0]
```

The invariant to say aloud: "everything before `write` is final output".

## One pointer per sequence

With two sorted sequences, keep a pointer in each and always advance the one pointing at the smaller element. This is the merge step of merge sort ([Sorting](./sorting)).

```python
def merge_sorted(a, b):
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            out.append(a[i])
            i += 1
        else:
            out.append(b[j])
            j += 1
    out.extend(a[i:])        # at most one of these has anything left
    out.extend(b[j:])
    return out


assert merge_sorted([1, 4, 9], [2, 3, 10, 11]) == [1, 2, 3, 4, 9, 10, 11]


def is_subsequence(small, big):
    """True if small can be formed by deleting characters from big."""
    i = 0
    for ch in big:
        if i < len(small) and small[i] == ch:
            i += 1
    return i == len(small)


assert is_subsequence("ace", "abcde") and not is_subsequence("aec", "abcde")
```

Both are $O(n + m)$.

## Fast and slow pointers

If two pointers move in the same direction at different speeds, their distance apart carries information. When the fast one moves two steps for each step of the slow one, the slow pointer is at the middle when the fast one reaches the end, and if the structure loops back on itself the fast pointer eventually catches the slow one. Both uses belong to [linked lists](./linked-lists#fast-and-slow-pointers), where they are covered with diagrams.

## Sliding window

A **window** is a contiguous range `[left, right]` of the array. Many problems ask for the best subarray or substring satisfying some condition. Brute force tries every start and end: $O(n^2)$ windows, and $O(n)$ more to evaluate each one. The sliding-window idea is that moving an edge by one position changes the window by **one element**, so you can update a summary of the window (a sum, a count, a dictionary) in $O(1)$ instead of recomputing it.

<figure>
<svg viewBox="0 0 400 150" width="400" role="img" aria-label="A window of three elements sliding one position to the right">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="20" y="20" width="60" height="34"/><rect x="80" y="20" width="60" height="34"/><rect x="140" y="20" width="60" height="34"/><rect x="200" y="20" width="60" height="34"/><rect x="260" y="20" width="60" height="34"/><rect x="320" y="20" width="60" height="34"/>
    <rect x="20" y="92" width="60" height="34"/><rect x="80" y="92" width="60" height="34"/><rect x="140" y="92" width="60" height="34"/><rect x="200" y="92" width="60" height="34"/><rect x="260" y="92" width="60" height="34"/><rect x="320" y="92" width="60" height="34"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="3.5">
    <rect x="80" y="20" width="180" height="34" rx="2"/>
    <rect x="140" y="92" width="180" height="34" rx="2"/>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="14" text-anchor="middle">
    <text x="50" y="42">2</text><text x="110" y="42">1</text><text x="170" y="42">5</text><text x="230" y="42">1</text><text x="290" y="42">3</text><text x="350" y="42">2</text>
    <text x="50" y="114">2</text><text x="110" y="114">1</text><text x="170" y="114">5</text><text x="230" y="114">1</text><text x="290" y="114">3</text><text x="350" y="114">2</text>
    <g font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
      <text x="170" y="70">sum = 7</text>
      <text x="230" y="142">sum = 7 - 1 + 3 = 9</text>
    </g>
  </g>
</svg>
<figcaption>Sliding a window of size 3 one step right: subtract the element that leaves, add the element that enters.</figcaption>
</figure>

### Fixed-size window

Maximum sum of any `k` consecutive elements:

```python
def max_sum_of_size(nums, k):
    window = sum(nums[:k])
    best = window
    for right in range(k, len(nums)):
        window += nums[right] - nums[right - k]   # one in, one out
        best = max(best, window)
    return best


assert max_sum_of_size([2, 1, 5, 1, 3, 2], 3) == 9
assert max_sum_of_size([4], 1) == 4
```

$O(n)$ time instead of $O(n \cdot k)$.

### Variable-size window: the template

When the window size is not given, the right edge advances one step per iteration and the left edge advances only as far as needed to make the window valid again:

```python-norun
left = 0
for right in range(len(items)):
    add items[right] to the window state
    while the window is invalid:
        remove items[left] from the window state
        left += 1
    # the window [left, right] is now valid: update the answer
```

The `while` loop looks like it makes this quadratic, but `left` only moves forward, so across the whole run it executes at most $n$ times in total. Time is $O(n)$.

Why is it safe never to move `left` backwards? For "longest valid window" problems where shrinking a valid window keeps it valid, the invariant is: **after the `while` loop, `left` is the smallest start that makes a valid window ending at `right`.** When `right` advances, the best start for the new end cannot be earlier than the old `left`: a window that starts earlier and ends at the new `right` contains a window that we already know is invalid, and a window containing an invalid window is invalid. So the best start only ever moves right, and no candidate is skipped.

**Longest substring without repeated characters.** The window state is the set of characters inside it. The window is invalid when the character we just added was already there.

```python
def longest_unique_substring(s):
    in_window = set()
    left = best = 0
    for right, ch in enumerate(s):
        while ch in in_window:               # shrink until ch is no longer duplicated
            in_window.remove(s[left])
            left += 1
        in_window.add(ch)
        best = max(best, right - left + 1)
    return best


assert longest_unique_substring("abcabcbb") == 3     # "abc"
assert longest_unique_substring("bbbbb") == 1
assert longest_unique_substring("pwwkew") == 3       # "wke"
assert longest_unique_substring("") == 0
```

Trace for `"abcab"`:

| `right` | `ch` | Shrink | Window | `best` |
|---|---|---|---|---|
| 0 | a | none | `a` | 1 |
| 1 | b | none | `ab` | 2 |
| 2 | c | none | `abc` | 3 |
| 3 | a | drop `a` | `bca` | 3 |
| 4 | b | drop `b` | `cab` | 3 |

The window length is `right - left + 1`. Forgetting the `+ 1` is the most common bug in this pattern.

**Longest window with at most `k` distinct values.** Same template with a count dictionary as the state:

```python
from collections import defaultdict


def longest_with_k_distinct(s, k):
    counts = defaultdict(int)
    left = best = 0
    for right, ch in enumerate(s):
        counts[ch] += 1
        while len(counts) > k:
            counts[s[left]] -= 1
            if counts[s[left]] == 0:
                del counts[s[left]]          # keep len(counts) equal to the distinct count
            left += 1
        best = max(best, right - left + 1)
    return best


assert longest_with_k_distinct("eceba", 2) == 3      # "ece"
assert longest_with_k_distinct("aa", 1) == 2
```

### Shortest valid window

For "shortest window that satisfies a condition", flip the template: grow until the window is valid, then shrink **while it stays valid**, recording the answer inside the shrinking loop.

```python
def min_subarray_len(target, nums):
    """Shortest subarray of positive numbers with sum >= target, or 0 if none."""
    left = total = 0
    best = float("inf")
    for right, x in enumerate(nums):
        total += x
        while total >= target:
            best = min(best, right - left + 1)
            total -= nums[left]
            left += 1
    return 0 if best == float("inf") else best


assert min_subarray_len(7, [2, 3, 1, 2, 4, 3]) == 2      # [4, 3]
assert min_subarray_len(100, [1, 2, 3]) == 0
```

A harder example with the same skeleton is the minimum window of `s` that contains every character of `t`, counting repeats. Track how many required characters are still missing:

```python
from collections import Counter


def min_window(s, t):
    need = Counter(t)            # how many of each character the window still needs
    missing = len(t)             # total characters still needed
    best = ""
    left = 0
    for right, ch in enumerate(s):
        if need[ch] > 0:
            missing -= 1
        need[ch] -= 1            # goes negative for surplus characters
        while missing == 0:      # valid: try to shrink
            if best == "" or right - left + 1 < len(best):
                best = s[left:right + 1]
            need[s[left]] += 1
            if need[s[left]] > 0:
                missing += 1     # we just gave up a character we needed
            left += 1
    return best


assert min_window("ADOBECODEBANC", "ABC") == "BANC"
assert min_window("a", "aa") == ""
```

### When a sliding window is valid

The variable window relies on **monotonicity**: growing the window can only push it in one direction (towards invalid, or towards valid) and shrinking can only push it the other way. That is true for:

- sums of **non-negative** numbers compared against a threshold,
- counts of distinct elements, counts of a character, "no duplicates".

It is false for sums when numbers can be negative. With `[1, -1, 5]` and target 5, growing the window can lower the sum, so "sum too big, shrink" stops being a safe move. For subarray sums with negative numbers use [prefix sums](./prefix-sums) with a hash map.

### Counting windows

To **count** subarrays instead of finding the longest, use the fact that if `[left, right]` is the longest valid window ending at `right`, then every window ending at `right` that starts at or after `left` is also valid. There are `right - left + 1` of them.

```python
def count_subarrays_product_less_than(nums, k):
    """Number of contiguous subarrays of positive numbers with product < k."""
    if k <= 1:
        return 0
    product, left, count = 1, 0, 0
    for right, x in enumerate(nums):
        product *= x
        while product >= k:
            product //= nums[left]
            left += 1
        count += right - left + 1
    return count


assert count_subarrays_product_less_than([10, 5, 2, 6], 100) == 8
```

"Exactly $k$" is usually handled as "at most $k$" minus "at most $k - 1$".

## Complexity summary

| Pattern | Time | Extra space |
|---|---|---|
| Opposite ends | $O(n)$, plus sorting if needed | $O(1)$ |
| Read and write | $O(n)$ | $O(1)$ |
| Merge two sequences | $O(n + m)$ | $O(1)$ besides output |
| Fixed window | $O(n)$ | $O(1)$ |
| Variable window | $O(n)$ | $O(\text{window state})$ |

## Common traps

- **Using opposite-end pointers on unsorted input.** The "too small, move left" argument needs sorted order.
- **Sorting when the answer needs original indices.** Sort `(value, index)` pairs, or use the hash map approach.
- **`left <= right` versus `left < right`.** For pairs you need two different elements, so `<`. Decide from what the loop body needs.
- **Window length off by one.** It is `right - left + 1`.
- **Shrinking with `if` when it needs `while`.** One removal may not be enough to restore validity.
- **Leaving zero counts in the dictionary** when the logic depends on `len(counts)`.
- **Applying a sliding window to sums with negative numbers.** The window stops being monotonic. Use prefix sums.
- **Recomputing the window from scratch** (`sum(nums[left:right + 1])`, `len(set(window))`) inside the loop. That brings the $O(n)$ factor back.
- **Not skipping duplicates in 3Sum,** or skipping them before recording the first occurrence.
- **Infinite loops:** every branch of a two-pointer loop must move at least one pointer.

## Explain it simply

Imagine looking for two people in a line, sorted by height, whose heights add up to exactly four metres. You could try every possible pair, which takes ages. Or you could stand the shortest and the tallest together. If they are too short in total, the shortest person can never work with anyone, since they were already paired with the tallest, so send them away and take the next shortest. If the two are too tall, send the tallest away. Each check removes one person for good, so you finish after about as many checks as there are people.

A sliding window is like looking at a long wall through a picture frame that can stretch. To find the longest stretch of wall with no repeated colour, you pull the right edge of the frame along, and whenever a repeated colour appears inside, you pull the left edge in until it is gone. You never push either edge backwards. And you do not re-examine the whole frame each time. You only note what just came in on the right and what just left on the left.

Both ideas save time for the same reason: the two markers only ever move forward, so the total work is roughly two walks along the wall, however many windows that represents.

## Practice questions

1. In the sorted pair-sum search, why is it safe to discard `nums[left]` when the sum is too small?
2. Why is the variable sliding window $O(n)$ even though it has a `while` loop inside a `for` loop?
3. What is the length of the window `[left, right]`, and how many subarrays end at `right` and start at or after `left`?
4. Why does the sliding window for "shortest subarray with sum at least target" fail if the array contains negative numbers?
5. In the container problem, why do we move the pointer at the shorter line?
6. What invariant does the write pointer maintain in `remove_duplicates_sorted`?
7. How does the template differ between "longest valid window" and "shortest valid window"?
8. What is the time complexity of the 3Sum solution, and where does each factor come from?
9. How would you count the subarrays with **exactly** `k` distinct values using a window?

::: details Answers
1. The array is sorted, so `nums[right]` is the largest partner still available. If `nums[left] + nums[right]` is too small, `nums[left]` plus any other remaining element is too small as well, so `nums[left]` cannot be part of an answer.
2. `left` only ever increases and never passes `right`, so the inner loop body runs at most $n$ times over the entire run. Total work is at most $2n$ pointer moves.
3. `right - left + 1` for both.
4. With negatives, adding an element can lower the sum and removing one can raise it, so the window is no longer monotonic. Shrinking when the sum is large enough might skip a shorter valid window that appears later, and growing does not reliably move towards validity.
5. The area is limited by the shorter line. Keeping it and moving the taller one gives a narrower container whose height is still at most the shorter line, so it cannot be better. The only chance of improvement is replacing the shorter line.
6. Everything in `nums[:write]` is the deduplicated output for the part of the array read so far, in order.
7. For longest: shrink while the window is **invalid**, then record the answer after the loop. For shortest: shrink while the window is **valid**, recording the answer inside the loop before each removal.
8. $O(n^2)$: sorting is $O(n \log n)$, then for each of the $n$ choices of first element the two-pointer scan is $O(n)$.
9. Count windows with at most `k` distinct values and subtract the count with at most `k - 1`. Each "at most" count uses the `count += right - left + 1` technique.
:::

## Suggested problems

Opposite ends and read/write:

- [125. Valid Palindrome](https://leetcode.com/problems/valid-palindrome/)
- [167. Two Sum II - Input Array Is Sorted](https://leetcode.com/problems/two-sum-ii-input-array-is-sorted/)
- [15. 3Sum](https://leetcode.com/problems/3sum/)
- [11. Container With Most Water](https://leetcode.com/problems/container-with-most-water/)
- [26. Remove Duplicates from Sorted Array](https://leetcode.com/problems/remove-duplicates-from-sorted-array/)
- [283. Move Zeroes](https://leetcode.com/problems/move-zeroes/)
- [42. Trapping Rain Water](https://leetcode.com/problems/trapping-rain-water/) (hard)

Sliding window:

- [121. Best Time to Buy and Sell Stock](https://leetcode.com/problems/best-time-to-buy-and-sell-stock/)
- [3. Longest Substring Without Repeating Characters](https://leetcode.com/problems/longest-substring-without-repeating-characters/)
- [209. Minimum Size Subarray Sum](https://leetcode.com/problems/minimum-size-subarray-sum/)
- [424. Longest Repeating Character Replacement](https://leetcode.com/problems/longest-repeating-character-replacement/)
- [567. Permutation in String](https://leetcode.com/problems/permutation-in-string/)
- [713. Subarray Product Less Than K](https://leetcode.com/problems/subarray-product-less-than-k/)
- [76. Minimum Window Substring](https://leetcode.com/problems/minimum-window-substring/) (hard)

## Further reading

- [Tech Interview Handbook: Array cheatsheet](https://www.techinterviewhandbook.org/algorithms/array/) (MIT license), which lists sliding window and two pointers among the techniques to know.
- [Tech Interview Handbook: String cheatsheet](https://www.techinterviewhandbook.org/algorithms/string/) (MIT license).
- In this book: [Prefix sums](./prefix-sums) for subarray problems where the window argument does not hold.
