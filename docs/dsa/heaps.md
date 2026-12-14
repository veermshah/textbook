---
title: "Heaps and top-k"
description: "Priority queues and the binary heap: why a nearly sorted tree in an array gives logarithmic push and pop, plus top-k, k-way merge and the two-heap median."
seoTitle: "Heaps, priority queues and top-k problems (heapq)"
---

# Heaps and top-k

A **heap** is a tree stored in an array where every parent is no larger than its children (a min-heap), so the smallest item is always at the top. It implements a **priority queue** with $O(\log n)$ push and pop, which is the tool for top-k, k-way merge and running median problems.

## Where this fits

Many algorithms repeat one request: "give me the smallest thing you are holding, and let me add more things as I go". A structure that supports that is a **priority queue**. It is what [Dijkstra's algorithm](./graph-algorithms) uses to pick the next closest vertex, what a scheduler uses to pick the next job, what best-first [branch and bound](./branch-and-bound) uses to pick the most promising node, and the tool behind every "k largest", "k closest" and "merge k sorted things" question.

A **heap** is the standard way to build a priority queue. It is a [tree](./trees) stored in an array, and its design is a lesson in doing just enough work: it keeps the data only partly ordered, because the smallest element is all anyone asked for.

## Why not a list?

Two obvious implementations each make one operation slow:

| | Add an item | Remove the smallest |
|---|---|---|
| Unsorted list | $O(1)$ | $O(n)$: scan for it |
| Sorted list | $O(n)$: shift to make room | $O(1)$ |
| Binary heap | $O(\log n)$ | $O(\log n)$ |

If you do $n$ adds and $n$ removals, both list versions cost $O(n^2)$ in total and the heap costs $O(n \log n)$. A sorted list maintains far more order than "what is the smallest?" requires, and pays for it on every insert. The heap maintains a weaker order that is cheap to repair.

## The binary heap

A **binary min-heap** is a binary tree with two properties:

1. **Shape:** the tree is **complete**. Every level is full except possibly the last, which is filled from the left with no gaps.
2. **Order (the heap property):** every node's key is less than or equal to its children's keys.

<!--FIG:heap-tree-->
<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 230 170" width="230" role="img" aria-label="A binary min-heap drawn as a tree with 1 at the root">
<defs><marker id="arrheap1" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
<g fill="none" stroke="currentColor" stroke-width="1.5">
<path d="M104.4 39.6 L69.6 74.4"/>
<path d="M52.3 98.4 L37.7 127.6"/>
<path d="M65.7 98.4 L80.3 127.6"/>
<path d="M125.6 39.6 L160.4 74.4"/>
<path d="M164.3 98.4 L149.7 127.6"/>
<circle cx="115.0" cy="29.0" r="15"/>
<circle cx="59.0" cy="85.0" r="15"/>
<circle cx="31.0" cy="141.0" r="15"/>
<circle cx="87.0" cy="141.0" r="15"/>
<circle cx="171.0" cy="85.0" r="15"/>
<circle cx="143.0" cy="141.0" r="15"/>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle">
<text x="115.0" y="33.5">1</text>
<text x="59.0" y="89.5">5</text>
<text x="31.0" y="145.6">7</text>
<text x="87.0" y="145.6">6</text>
<text x="171.0" y="89.5">2</text>
<text x="143.0" y="145.6">3</text>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" opacity="0.8">
</g>
</svg>
</div>
<figcaption>A min-heap with six items. Every parent is at most its children, and the last level is filled from the left.</figcaption>
</figure>
<!--/FIG-->

The heap property is much weaker than the binary search tree rule. It says nothing about left versus right, and nothing about nodes in different branches: in the figure, 5 sits one level above 3 even though it is larger. All it promises is that **every root-to-leaf path is non-decreasing**. That is enough for the one thing we want:

**The minimum is at the root.** Take any node. Walking up from it to the root, keys can only stay equal or decrease, so the root is less than or equal to every node.

### Stored in an array, no pointers

Because the shape is complete, the tree can be written level by level into an array with no gaps, and parent and child positions follow from arithmetic. With 0-based indices:

$$\text{left}(i) = 2i + 1, \qquad \text{right}(i) = 2i + 2, \qquad \text{parent}(i) = \lfloor (i - 1) / 2 \rfloor$$

<!--FIG:heap-array-->
<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 310 68" width="310" role="img" aria-label="The same heap stored as the array 1, 5, 2, 7, 6, 3">
<defs><marker id="arrheap2" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
<g fill="none" stroke="currentColor" stroke-width="1.5">
<rect x="60" y="28" width="40" height="30"/>
<rect x="100" y="28" width="40" height="30"/>
<rect x="140" y="28" width="40" height="30"/>
<rect x="180" y="28" width="40" height="30"/>
<rect x="220" y="28" width="40" height="30"/>
<rect x="260" y="28" width="40" height="30"/>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle">
<text x="52" y="47.5" text-anchor="end">heap</text>
<text x="80.0" y="47.5">1</text>
<text x="120.0" y="47.5">5</text>
<text x="160.0" y="47.5">2</text>
<text x="200.0" y="47.5">7</text>
<text x="240.0" y="47.5">6</text>
<text x="280.0" y="47.5">3</text>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" opacity="0.8">
<text x="80.0" y="20">0</text>
<text x="120.0" y="20">1</text>
<text x="160.0" y="20">2</text>
<text x="200.0" y="20">3</text>
<text x="240.0" y="20">4</text>
<text x="280.0" y="20">5</text>
</g>
</svg>
</div>
<figcaption>The same heap as an array, read level by level. The children of index 1 (value 5) are at indices 3 and 4 (values 7 and 6).</figcaption>
</figure>
<!--/FIG-->

Why the formulas hold: level $d$ occupies indices $2^d - 1$ to $2^{d+1} - 2$. The node at position $k$ within level $d$ (index $2^d - 1 + k$) has its children at positions $2k$ and $2k + 1$ of the next level, which are indices $2^{d+1} - 1 + 2k$ and one more. Substituting $i = 2^d - 1 + k$ gives $2i + 1$ and $2i + 2$.

The complete shape also fixes the height: a complete tree with $n$ nodes has height $\lfloor \log_2 n \rfloor$. Both operations below walk one root-to-leaf path, so that height is their cost.

Segment trees reuse this array layout; see [Segment trees, Fenwick trees and sparse tables](./segment-and-fenwick-trees#array-layout).

### Push: add at the end, sift up

Put the new item in the next free slot (the end of the array), which keeps the shape. It may now be smaller than its parent. Swap it upward until it is not.

### Pop: move the last item to the root, sift down

The minimum is at index 0. Removing it would leave a hole, so move the **last** item into the root (the shape stays complete) and swap it downward with its **smaller** child until neither child is smaller.

Why the smaller child: after the swap, that child becomes the parent of the other child, so it has to be less than or equal to it.

```python
class MinHeap:
    def __init__(self):
        self.a = []

    def __len__(self):
        return len(self.a)

    def peek(self):
        return self.a[0]

    def push(self, x):
        a = self.a
        a.append(x)
        i = len(a) - 1
        while i > 0:
            parent = (i - 1) // 2
            if a[parent] <= a[i]:
                break                         # heap property holds: done
            a[parent], a[i] = a[i], a[parent]
            i = parent

    def pop(self):
        a = self.a
        top = a[0]
        last = a.pop()                        # remove the last slot
        if a:
            a[0] = last                       # move it to the root
            i, n = 0, len(a)
            while True:
                smallest = i
                for child in (2 * i + 1, 2 * i + 2):
                    if child < n and a[child] < a[smallest]:
                        smallest = child
                if smallest == i:
                    break                     # neither child is smaller: done
                a[i], a[smallest] = a[smallest], a[i]
                i = smallest
        return top


def test_min_heap_sorts():
    import random
    rng = random.Random(8)
    for _ in range(100):
        data = [rng.randint(-20, 20) for _ in range(rng.randint(0, 30))]
        heap = MinHeap()
        for x in data:
            heap.push(x)
            assert heap.peek() == min(heap.a)
        assert [heap.pop() for _ in range(len(data))] == sorted(data)
```

**Why sift-up is correct.** Before the push, the heap property holds everywhere. After appending, the only possible violation is between the new item and its parent. A swap fixes that pair. The old parent moves down to a position whose other child was already greater than or equal to it, and whose new subtree root (the new item) is smaller, so nothing below breaks. The only possible violation is now one level higher. Repeat until it disappears or the root is reached. Sift-down is the mirror image, with the single possible violation moving downward.

Both loops move one level per step: $O(\log n)$ time, $O(1)$ extra space. `peek` is $O(1)$.

### Building a heap in linear time

Pushing $n$ items one at a time costs $O(n \log n)$. There is a faster way to turn an existing array into a heap: sift down every non-leaf node, starting from the last one and moving backward to the root.

```python
def build_heap(a):
    """Rearrange list a into a min-heap in place, in O(n)."""
    n = len(a)
    for start in range(n // 2 - 1, -1, -1):   # last parent down to the root
        i = start
        while True:
            smallest = i
            for child in (2 * i + 1, 2 * i + 2):
                if child < n and a[child] < a[smallest]:
                    smallest = child
            if smallest == i:
                break
            a[i], a[smallest] = a[smallest], a[i]
            i = smallest


def is_min_heap(a):
    return all(a[(i - 1) // 2] <= a[i] for i in range(1, len(a)))


data = [9, 4, 7, 1, 8, 2, 6, 3, 5]
build_heap(data)
assert is_min_heap(data) and data[0] == 1
```

Why this is $O(n)$ and not $O(n \log n)$: a node at height $h$ sifts down at most $h$ levels, and most nodes are near the bottom. About $n/2$ nodes are leaves (height 0, no work), $n/4$ have height 1, $n/8$ have height 2, and so on. The total is at most

$$\sum_{h \ge 1} \frac{n}{2^{h+1}} \cdot h = \frac{n}{2} \sum_{h \ge 1} \frac{h}{2^h} = \frac{n}{2} \cdot 2 = n.$$

Going backward matters: when a node is sifted down, both of its subtrees are already heaps.

## Heaps in Python: `heapq`

Python's `heapq` module provides these operations on a plain list. There is no heap class. The list **is** the heap.

```python
import heapq

h = []
for x in [5, 1, 8, 3]:
    heapq.heappush(h, x)              # O(log n)
assert h[0] == 1                      # peek: the smallest is always h[0]
assert heapq.heappop(h) == 1          # O(log n)

nums = [9, 4, 7, 1]
heapq.heapify(nums)                   # in place, O(n)
assert nums[0] == 1

assert heapq.nlargest(2, [9, 4, 7, 1]) == [9, 7]
assert heapq.nsmallest(2, [9, 4, 7, 1]) == [1, 4]
assert list(heapq.merge([1, 4, 9], [2, 3, 10])) == [1, 2, 3, 4, 9, 10]
```

Three facts about `heapq`:

**It is a min-heap only.** For a max-heap, store negated keys and negate again when you pop.

```python
max_heap = [-x for x in [5, 1, 8, 3]]
heapq.heapify(max_heap)
assert -heapq.heappop(max_heap) == 8
```

**Entries are compared as wholes.** To order items by a priority, push tuples `(priority, item)`. Tuples compare element by element, so equal priorities fall through to comparing the items, which fails if the items cannot be compared (two dicts, two custom objects). Add a unique counter as a tie-breaker:

```python
import itertools

counter = itertools.count()
tasks = []
heapq.heappush(tasks, (2, next(counter), {"name": "write"}))
heapq.heappush(tasks, (1, next(counter), {"name": "plan"}))
heapq.heappush(tasks, (2, next(counter), {"name": "review"}))     # same priority as "write"
order = [heapq.heappop(tasks)[2]["name"] for _ in range(3)]
assert order == ["plan", "write", "review"]                       # ties come out in insertion order
```

**A heap is not sorted.** Only `h[0]` is meaningful. Iterating over the list does not give sorted order, and `h[-1]` is not the maximum. To read everything in order, pop repeatedly.

## Pattern 1: top-k

To find the $k$ largest of $n$ items, sorting costs $O(n \log n)$. A heap of size $k$ does it in $O(n \log k)$ and $O(k)$ memory, and works on a stream you cannot hold in memory.

The idea that feels backward at first: to keep the $k$ **largest**, use a **min**-heap. The heap holds the current top $k$. Its root is the smallest of them, which is exactly the one that should be thrown out when something better arrives. The element you need fast access to is the weakest member of the club, not the strongest.

```python
def k_largest(nums, k):
    heap = []
    for x in nums:
        if len(heap) < k:
            heapq.heappush(heap, x)
        elif x > heap[0]:
            heapq.heapreplace(heap, x)        # pop the smallest and push x, in one sift
    return sorted(heap, reverse=True)


assert k_largest([3, 2, 1, 5, 6, 4], 2) == [6, 5]
assert k_largest([3, 2, 3, 1, 2, 4, 5, 5, 6], 4) == [6, 5, 5, 4]
```

The invariant: after processing each item, the heap holds the $k$ largest items seen so far. An item smaller than the root cannot be in the top $k$, because $k$ items at least as large are already known.

The kth largest element ([215. Kth Largest Element in an Array](https://leetcode.com/problems/kth-largest-element-in-an-array/)) is the root of that heap at the end. [347. Top K Frequent Elements](https://leetcode.com/problems/top-k-frequent-elements/) is the same pattern keyed on counts:

```python
from collections import Counter


def top_k_frequent(nums, k):
    counts = Counter(nums)
    return heapq.nlargest(k, counts, key=counts.get)


assert sorted(top_k_frequent([1, 1, 1, 2, 2, 3], 2)) == [1, 2]
```

| Method for top-k | Time | Notes |
|---|---|---|
| Sort everything | $O(n \log n)$ | Simplest. Fine for small inputs. |
| Size-$k$ heap | $O(n \log k)$ | Works on streams, $O(k)$ memory |
| Heapify, then pop $k$ times | $O(n + k \log n)$ | Good when $k$ is small |
| Quickselect ([Sorting](./sorting)) | $O(n)$ average, $O(n^2)$ worst | Needs all data in memory, reorders it |

## Pattern 2: k-way merge

To merge $k$ sorted lists, repeatedly take the smallest of the $k$ current front elements. A heap holding one entry per list finds that smallest in $O(\log k)$.

```python
def merge_sorted_lists(lists):
    heap = [(lst[0], i, 0) for i, lst in enumerate(lists) if lst]   # (value, which list, position)
    heapq.heapify(heap)
    merged = []
    while heap:
        value, i, pos = heapq.heappop(heap)
        merged.append(value)
        if pos + 1 < len(lists[i]):
            heapq.heappush(heap, (lists[i][pos + 1], i, pos + 1))
    return merged


assert merge_sorted_lists([[1, 4, 5], [1, 3, 4], [2, 6], []]) == [1, 1, 2, 3, 4, 4, 5, 6]
```

Correctness: the smallest remaining element overall must be at the front of its own list, since each list is sorted, so it is always among the heap's entries. With $N$ elements in total the time is $O(N \log k)$ and the heap holds at most $k$ entries. This is [23. Merge k Sorted Lists](https://leetcode.com/problems/merge-k-sorted-lists/), and the same idea drives external sorting of files too large for memory. The list index in the tuple doubles as a tie-breaker.

## Pattern 3: two heaps for a running median

[295. Find Median from Data Stream](https://leetcode.com/problems/find-median-from-data-stream/): numbers arrive one at a time and you must report the median at any moment. The median is the boundary between the lower half and the upper half, so keep each half in its own heap with the boundary elements on top:

- `low`: a max-heap of the smaller half (stored negated).
- `high`: a min-heap of the larger half.

Two invariants: every element of `low` is less than or equal to every element of `high`, and `low` has the same number of elements as `high` or exactly one more.

```python
class MedianFinder:
    def __init__(self):
        self.low = []                 # max-heap via negation: the smaller half
        self.high = []                # min-heap: the larger half

    def add(self, x):
        heapq.heappush(self.low, -x)                          # 1. goes into low
        heapq.heappush(self.high, -heapq.heappop(self.low))   # 2. low's largest moves to high
        if len(self.high) > len(self.low):                    # 3. rebalance sizes
            heapq.heappush(self.low, -heapq.heappop(self.high))

    def median(self):
        if len(self.low) > len(self.high):
            return -self.low[0]
        return (-self.low[0] + self.high[0]) / 2


def test_median_finder():
    import random
    import statistics
    rng = random.Random(6)
    finder, seen = MedianFinder(), []
    for _ in range(200):
        x = rng.randint(-50, 50)
        finder.add(x)
        seen.append(x)
        assert finder.median() == statistics.median(seen)
```

Why the three steps keep the invariants: pushing into `low` and then moving `low`'s maximum to `high` guarantees the moved element is at least as large as everything left in `low`, so the ordering invariant holds whatever `x` was. That leaves `high` possibly one too large, which step 3 fixes by moving `high`'s minimum back. `add` is $O(\log n)$ and `median` is $O(1)$.

## Changing or removing entries: lazy deletion

A binary heap cannot find an arbitrary element quickly, so it has no efficient "remove this item" or "lower this item's priority". The standard workaround is **lazy deletion**: push a new entry with the new priority, leave the old one in place, and when an entry is popped check whether it is still current. Stale entries are discarded at that point.

```python
def process_with_updates(updates):
    """updates: list of (name, priority). Later entries override earlier ones.
    Returns names in order of their final priority."""
    current = {}
    heap = []
    for name, priority in updates:
        current[name] = priority
        heapq.heappush(heap, (priority, name))       # the old entry, if any, stays in the heap
    order = []
    while heap:
        priority, name = heapq.heappop(heap)
        if current.get(name) != priority:
            continue                                 # stale entry: skip it
        order.append(name)
        del current[name]
    return order


assert process_with_updates([("a", 5), ("b", 3), ("a", 1)]) == ["a", "b"]
```

The heap may grow to the number of pushes instead of the number of live items, which changes $\log n$ by a constant factor at most. This is exactly how Dijkstra's algorithm is written with `heapq`.

## Common traps

- **Expecting the list to be sorted.** Only index 0 is special.
- **Forgetting `heapq` is a min-heap.** Negate for a max-heap, and remember to negate back.
- **Tuples with uncomparable payloads.** Equal priorities make Python compare the next field. Add a counter.
- **Using a max-heap for "k largest".** Keep a min-heap of size $k$. A max-heap of everything works but costs $O(n)$ memory.
- **Modifying heap entries in place.** Changing `h[3]` breaks the invariant silently. Push a new entry and skip the stale one, or call `heapify` again.
- **`heapq.heappush(h, x)` on a list that is not a heap.** The functions assume the invariant already holds. Start from `[]` or call `heapify` first.
- **`nlargest` with large `k`.** It is designed for small `k`. For `k` close to `n`, sorting is faster.
- **Using `min(list)` or `list.sort()` inside a loop** where a heap was the point. That is the $O(n)$ or $O(n \log n)$ per step the heap exists to avoid.

## Explain it simply

Picture a company where the only rule is that every manager is more senior than the people directly under them. The rule says nothing about how two people in different departments compare. Even so, one thing is certain: the most senior person in the whole company is at the very top.

When the top person leaves, you do not reorganize everyone. Someone is dropped into the top seat, and they trade places downward with their more senior report until the rule holds again, which takes only as many trades as the company has levels. When someone joins, they start at the bottom and trade places upward the same way. A heap is that company. It stays just organized enough to always know who is at the top, and fixing it after a change touches one chain of command instead of the whole staff.

## Practice questions

1. State the two properties of a binary min-heap.
2. Why is the minimum always at the root?
3. In a 0-based array, where are the children and the parent of index `i`? What are they for index 4?
4. Describe push and pop in one sentence each, with their costs.
5. In sift-down, why must you swap with the smaller child?
6. Why does building a heap from an array take $O(n)$ rather than $O(n \log n)$?
7. To keep the $k$ largest elements of a stream, which kind of heap do you use and why?
8. How do you get max-heap behavior from `heapq`?
9. Why add a counter to `(priority, counter, item)` tuples?
10. In the two-heap median, what are the two invariants?

::: details Answers
1. Shape: a complete binary tree (all levels full, the last filled from the left). Order: every node is less than or equal to its children.
2. Along any path from a node up to the root the keys never increase, so the root is less than or equal to every node.
3. Children at `2i + 1` and `2i + 2`, parent at `(i - 1) // 2`. For index 4: children 9 and 10, parent 1.
4. Push appends at the end and swaps upward while smaller than the parent. Pop takes the root, moves the last element to the root and swaps it downward with its smaller child. Both are $O(\log n)$.
5. The child that moves up becomes the parent of the other child, so it must be the smaller of the two.
6. Sift-down costs the height of the node, and most nodes are near the bottom: half have height 0, a quarter height 1, and so on. The sum of $n h / 2^{h+1}$ over all heights is at most $n$.
7. A min-heap of size $k$. Its root is the smallest of the current top $k$, which is the one to evict when a larger element arrives.
8. Push negated values and negate what you pop (or negate the priority field of a tuple).
9. When priorities tie, tuple comparison moves to the next field. A unique counter settles the tie before Python tries to compare items that may not be comparable, and it keeps insertion order among ties.
10. Every element in the low half is less than or equal to every element in the high half, and the low half has either the same number of elements as the high half or one more.
:::

## Suggested problems

- [703. Kth Largest Element in a Stream](https://leetcode.com/problems/kth-largest-element-in-a-stream/)
- [1046. Last Stone Weight](https://leetcode.com/problems/last-stone-weight/)
- [215. Kth Largest Element in an Array](https://leetcode.com/problems/kth-largest-element-in-an-array/)
- [347. Top K Frequent Elements](https://leetcode.com/problems/top-k-frequent-elements/)
- [973. K Closest Points to Origin](https://leetcode.com/problems/k-closest-points-to-origin/)
- [23. Merge k Sorted Lists](https://leetcode.com/problems/merge-k-sorted-lists/)
- [621. Task Scheduler](https://leetcode.com/problems/task-scheduler/)
- [295. Find Median from Data Stream](https://leetcode.com/problems/find-median-from-data-stream/)
- [253. Meeting Rooms II](https://leetcode.com/problems/meeting-rooms-ii/) (premium; a heap of end times, see [Greedy algorithms and intervals](./greedy-and-intervals))

## Further reading

- [Python documentation: `heapq`](https://docs.python.org/3/library/heapq.html). Includes the priority queue implementation notes on tie-breaking and lazy deletion.
- [MIT OpenCourseWare 6.006, Introduction to Algorithms (Spring 2020)](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/). Lecture 8 covers binary heaps, the array representation and linear-time build.
- [Tech Interview Handbook: Heap](https://www.techinterviewhandbook.org/algorithms/heap/) by Yangshun Tay (MIT license).
- [Open Data Structures](https://opendatastructures.org/) by Pat Morin (CC BY). The chapter on heaps gives the implicit binary tree in full.
