---
title: "The standard-library toolkit"
description: "The Python standard library tools worth knowing well: Counter, defaultdict, deque, itertools, functools.cache, heapq and bisect, with costs and traps."
---

# The standard-library toolkit

Python's **standard library** ships tools that replace a lot of hand-written code: `collections` (Counter, defaultdict, deque), `itertools`, `functools.cache`, `heapq` and `bisect`. This chapter explains what each does, what it costs and its common traps.

## Where this fits

The [previous chapter](./operation-costs) listed what built-in operations cost. This chapter covers the five standard-library modules that most often replace hand-written code: `collections`, `itertools`, `functools`, `heapq` and `bisect`. Each one maps onto a technique from the algorithms part:

| Module | What it gives you | Where it is used |
|---|---|---|
| `collections` | Counter, defaultdict, deque | [hashing](../dsa/arrays-and-hashing), [queues and BFS](../dsa/stacks-and-queues) |
| `itertools` | combinations, permutations, product, accumulate | [backtracking](../dsa/backtracking), [prefix sums](../dsa/prefix-sums) |
| `functools` | cache | [dynamic programming](../dsa/dynamic-programming) |
| `heapq` | a binary min-heap | [heaps and top-k](../dsa/heaps), [Dijkstra](../dsa/graph-algorithms) |
| `bisect` | binary search on sorted lists | [binary search](../dsa/binary-search) |

Knowing these saves time and removes whole classes of bugs. You should still be able to explain how each works underneath; the linked chapters cover that.

## `collections`

### `Counter`: counting things

A `Counter` is a dict from item to count. Missing keys read as 0 instead of raising `KeyError`.

```python
from collections import Counter

counts = Counter("mississippi")
assert counts["s"] == 4
assert counts["z"] == 0                              # missing key: 0, no error
assert counts.most_common(2) == [("i", 4), ("s", 4)]

counts["m"] -= 1
assert counts["m"] == 0 and "m" in counts            # a zero count is still a key
assert Counter("listen") == Counter("silent")        # anagram check in O(n)

need = Counter("aab")
have = Counter("abca")
assert not (need - have)                             # subtraction drops counts <= 0: everything needed is present
assert sum(have.values()) == 4
```

Costs: building is $O(n)$, lookup and update are $O(1)$ average, `most_common(k)` is $O(n \log k)$ and `most_common()` with no argument sorts everything in $O(n \log n)$.

Traps: a count that falls to 0 stays in the dict, so `len(counter)` may overcount distinct items in a sliding window. Delete the key when it hits 0 (`del counts[x]`), or compare with `+counter`, which strips non-positive entries.

### `defaultdict`: grouping without key checks

A `defaultdict(factory)` calls `factory()` to create a value the first time a missing key is accessed.

```python
from collections import defaultdict

groups = defaultdict(list)
for word in ["eat", "tea", "tan", "ate", "nat", "bat"]:
    groups["".join(sorted(word))].append(word)
assert sorted(groups.values()) == [["bat"], ["eat", "tea", "ate"], ["tan", "nat"]]

graph = defaultdict(list)                 # adjacency list
for a, b in [(1, 2), (1, 3), (2, 3)]:
    graph[a].append(b)
    graph[b].append(a)
assert graph[1] == [2, 3]

totals = defaultdict(int)                 # int() is 0
totals["x"] += 5
assert totals["x"] == 5
```

Trap: **reading a missing key creates it.** `if graph[node]:` inserts `node` with an empty list. That changes `len(graph)` and raises `RuntimeError` if it happens while iterating over the dict. Use `node in graph` or `graph.get(node, [])` for a pure lookup.

```python
d = defaultdict(list)
_ = d["ghost"]                            # a read...
assert "ghost" in d                       # ...that inserted a key
```

Plain dicts have two helpers worth knowing as alternatives: `d.get(k, default)` reads without inserting, and `d.setdefault(k, []).append(x)` inserts if missing.

### `deque`: queues and sliding windows

`deque` gives $O(1)$ appends and pops at both ends (see [What common operations cost](./operation-costs)). It is the queue for BFS and the container for monotonic-queue problems.

```python
from collections import deque


def bfs_distances(graph, start):
    """Shortest number of edges from start to every reachable node. O(V + E)."""
    dist = {start: 0}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for nxt in graph[node]:
            if nxt not in dist:
                dist[nxt] = dist[node] + 1
                queue.append(nxt)
    return dist


assert bfs_distances({1: [2, 3], 2: [4], 3: [4], 4: []}, 1) == {1: 0, 2: 1, 3: 1, 4: 2}

window = deque(maxlen=3)                  # keeps only the last 3 items
for x in range(5):
    window.append(x)
assert list(window) == [2, 3, 4]
```

## `itertools`

`itertools` functions return lazy iterators. Wrap them in `list(...)` to see the values.

For lazy pipelines built from generators, see [Python language features](./language-features#generators).

### Combinatorial generators

```python
from itertools import combinations, permutations, product

assert list(combinations([1, 2, 3], 2)) == [(1, 2), (1, 3), (2, 3)]
assert len(list(permutations([1, 2, 3]))) == 6
assert list(permutations("ab", 2)) == [("a", "b"), ("b", "a")]
assert list(product([0, 1], repeat=2)) == [(0, 0), (0, 1), (1, 0), (1, 1)]
assert list(product("ab", [1, 2])) == [("a", 1), ("a", 2), ("b", 1), ("b", 2)]


def all_subsets(items):
    """Every subset, smallest first. 2^n subsets."""
    return [combo for r in range(len(items) + 1) for combo in combinations(items, r)]


assert all_subsets([1, 2]) == [(), (1,), (2,), (1, 2)]
```

| Function | Produces | How many |
|---|---|---|
| `combinations(xs, r)` | $r$-element subsets, order ignored | $\binom{n}{r}$ |
| `permutations(xs, r)` | ordered arrangements of $r$ items | $n!/(n-r)!$ |
| `product(xs, repeat=r)` | all $r$-tuples with repetition | $n^r$ |
| `combinations_with_replacement(xs, r)` | $r$-element multisets | $\binom{n+r-1}{r}$ |

These are perfect for brute-force oracles in tests and for problems with tiny inputs. Two cautions:

- They work by **position,** not value. `permutations([1, 1, 2])` yields duplicates.
- When generating subsets or permutations **is** the problem, you should be able to write the [backtracking](../dsa/backtracking) yourself. `itertools` is the shortcut, not the understanding.

### Everyday helpers

```python
from itertools import accumulate, chain, groupby, pairwise, zip_longest

assert list(accumulate([1, 2, 3, 4])) == [1, 3, 6, 10]                 # running sums (prefix sums)
assert list(accumulate([3, 1, 4, 1], max)) == [3, 3, 4, 4]             # running max
assert list(accumulate([1, 2, 3], initial=0)) == [0, 1, 3, 6]          # prefix array with leading 0
assert list(chain([1, 2], [3])) == [1, 2, 3]                           # flatten one level
assert list(pairwise([1, 2, 3])) == [(1, 2), (2, 3)]                   # adjacent pairs (Python 3.10+)
assert list(zip_longest("ab", "xyz", fillvalue="-")) == [("a", "x"), ("b", "y"), ("-", "z")]

runs = [(ch, len(list(group))) for ch, group in groupby("aaabccdd")]   # run-length encoding
assert runs == [("a", 3), ("b", 1), ("c", 2), ("d", 2)]
```

Trap: `groupby` only groups **adjacent** equal items. To group all equal items, sort by the same key first, or use a `defaultdict(list)`.

## `functools.cache`: memoization in one line

`@cache` stores a function's results keyed by its arguments. A recursive function with overlapping subproblems becomes a top-down [dynamic program](../dsa/dynamic-programming).

```python
from functools import cache


@cache
def fib(n):
    return n if n < 2 else fib(n - 1) + fib(n - 2)


assert fib(80) == 23416728348467685          # instant; without the cache this takes ~2^80 steps


def count_paths(rows, cols):
    """Paths from the top-left to the bottom-right cell moving only right or down."""

    @cache
    def go(r, c):
        if r == rows - 1 or c == cols - 1:
            return 1
        return go(r + 1, c) + go(r, c + 1)

    return go(0, 0)


assert count_paths(3, 7) == 28
```

How to analyze it: time is (number of distinct argument tuples) times (work per call outside the recursive calls). For `count_paths` that is $O(\text{rows} \cdot \text{cols}) \times O(1)$.

Rules and traps:

- **Arguments must be hashable.** Pass tuples, strings, ints or frozensets, never lists, dicts or sets. Convert first: `go(tuple(nums))`.
- **Only the arguments identify the state.** If the function also reads a variable that changes between calls, the cache returns stale answers. Defining the cached function **inside** the solving function, as in `count_paths`, gives each top-level call a fresh cache and makes it safe to read that call's inputs from the enclosing scope.
- **The function must be pure:** same arguments, same result, no side effects that matter. Do not cache a function that appends to a result list.
- **Keep the state small.** Pass an index `i`, not the remaining slice `nums[i:]`. A slice is $O(n)$ to build and hash, and it multiplies the number of distinct states.
- **Recursion depth still applies.** A cached linear recursion over $n = 10^5$ hits the [recursion limit](./iteration-and-scope).
- `@cache` exists from Python 3.9. On older versions use `@lru_cache(maxsize=None)`, which is the same thing. `fib.cache_clear()` empties the cache.

`functools.reduce(f, xs, start)` folds a sequence into one value and is occasionally handy, for example `reduce(operator.xor, nums, 0)`. `functools.cmp_to_key` adapts an old-style comparison function for `sorted`, which is needed for custom orders like [179. Largest Number](https://leetcode.com/problems/largest-number/).

How decorators like `@cache` are built is explained in [Python language features](./language-features#decorators).

## `heapq`: priority queues

`heapq` turns a plain list into a **binary min-heap:** the smallest item is always at index 0.

```python
import heapq

heap = []
for x in [5, 1, 8, 3]:
    heapq.heappush(heap, x)               # O(log n)
assert heap[0] == 1                       # peek: O(1)
assert heapq.heappop(heap) == 1           # O(log n)
assert heapq.heappop(heap) == 3

nums = [9, 4, 7, 1]
heapq.heapify(nums)                       # O(n), in place
assert nums[0] == 1

assert heapq.nlargest(2, [5, 1, 8, 3]) == [8, 5]            # O(n log k)
assert heapq.nsmallest(2, [5, 1, 8, 3]) == [1, 3]
```

Things `heapq` does not do for you:

**There is no max-heap.** Push negated values and negate again when popping.

```python
max_heap = []
for x in [5, 1, 8]:
    heapq.heappush(max_heap, -x)
assert -heapq.heappop(max_heap) == 8
```

**Priorities go first in a tuple.** Tuples compare element by element, so `(priority, item)` orders by priority. If two priorities tie, Python compares the items next. When the items cannot be compared (dicts, custom objects), that raises `TypeError`. Add a unique counter as a tiebreaker:

```python
import itertools

counter = itertools.count()
tasks = []
heapq.heappush(tasks, (2, next(counter), {"name": "write"}))
heapq.heappush(tasks, (1, next(counter), {"name": "plan"}))
heapq.heappush(tasks, (1, next(counter), {"name": "test"}))     # same priority as "plan"
order = [heapq.heappop(tasks)[2]["name"] for _ in range(3)]
assert order == ["plan", "test", "write"]                        # ties broken by insertion order
```

**The list is not sorted.** Only `heap[0]` is guaranteed to be the minimum. Iterating over the list does not visit items in order.

**There is no decrease-key or remove.** The standard workaround is lazy deletion: push a new entry and skip stale ones when they are popped. Dijkstra's algorithm in Python is written this way.

The **top-k pattern** keeps a min-heap of size $k$ holding the $k$ largest items seen so far, for $O(n \log k)$ time and $O(k)$ space:

```python
def k_largest(nums, k):
    heap = []
    for x in nums:
        heapq.heappush(heap, x)
        if len(heap) > k:
            heapq.heappop(heap)           # drop the smallest of the k+1
    return sorted(heap, reverse=True)


assert k_largest([3, 2, 1, 5, 6, 4], 2) == [6, 5]
assert k_largest([1], 3) == [1]
```

## `bisect`: binary search on a sorted list

`bisect` finds positions in a list that is **already sorted.**

- `bisect_left(a, x)`: the first index `i` where `a[i] >= x`. Equivalently, the number of elements strictly less than `x`.
- `bisect_right(a, x)`: the first index `i` where `a[i] > x`. Equivalently, the number of elements less than or equal to `x`.

```python
from bisect import bisect_left, bisect_right, insort

a = [1, 3, 3, 3, 7]
assert bisect_left(a, 3) == 1             # before the run of 3s
assert bisect_right(a, 3) == 4            # after the run of 3s
assert bisect_right(a, 3) - bisect_left(a, 3) == 3      # how many 3s
assert bisect_left(a, 4) == bisect_right(a, 4) == 4     # where 4 would go
assert bisect_left(a, 0) == 0 and bisect_left(a, 99) == 5


def contains(sorted_list, x):
    i = bisect_left(sorted_list, x)
    return i < len(sorted_list) and sorted_list[i] == x


assert contains(a, 7) and not contains(a, 4)

insort(a, 4)                              # insert keeping order: O(n) because of the shift
assert a == [1, 3, 3, 3, 4, 7]
```

<figure>
<svg viewBox="0 0 440 130" width="440" role="img" aria-label="bisect_left and bisect_right positions for the value 3 in the list 1, 3, 3, 3, 7">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="60" y="40" width="60" height="36"/>
    <rect x="120" y="40" width="60" height="36"/>
    <rect x="180" y="40" width="60" height="36"/>
    <rect x="240" y="40" width="60" height="36"/>
    <rect x="300" y="40" width="60" height="36"/>
    <path d="M120 112 L120 82" marker-end="url(#bisArrow)"/>
    <path d="M300 112 L300 82" marker-end="url(#bisArrow)"/>
  </g>
  <defs><marker id="bisArrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="15" text-anchor="middle">
    <text x="90" y="64">1</text><text x="150" y="64">3</text><text x="210" y="64">3</text><text x="270" y="64">3</text><text x="330" y="64">7</text>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="90" y="30">0</text><text x="150" y="30">1</text><text x="210" y="30">2</text><text x="270" y="30">3</text><text x="330" y="30">4</text>
    <text x="120" y="126">bisect_left(a, 3) = 1</text>
    <text x="300" y="126">bisect_right(a, 3) = 4</text>
  </g>
</svg>
<figcaption>Both functions return an insertion point. Left lands before equal elements, right lands after them.</figcaption>
</figure>

Useful translations:

| Question about sorted `a` | Expression |
|---|---|
| How many elements are less than `x`? | `bisect_left(a, x)` |
| How many are at most `x`? | `bisect_right(a, x)` |
| How many are at least `x`? | `len(a) - bisect_left(a, x)` |
| Largest element less than `x` | `a[bisect_left(a, x) - 1]`, if that index is at least 0 |
| Smallest element at least `x` | `a[bisect_left(a, x)]`, if that index is less than `len(a)` |

From Python 3.10, both functions accept `key=`, applied to the list elements (the value you search for is compared as is).

Traps: the list must be sorted, or the result is meaningless with no error. Always check the returned index against the bounds before using it. And remember `insort` is $O(n)$.

`bisect` handles "find a position in a sorted list". For "binary search on the answer", where you search over a range of candidate values with a yes or no test, you write the loop yourself. See [Binary search](../dsa/binary-search).

## Small built-ins that pull their weight

```python
import math
import string

assert math.gcd(12, 18) == 6 and math.lcm(4, 6) == 12
assert math.comb(5, 2) == 10 and math.perm(5, 2) == 20 and math.factorial(5) == 120
assert math.isqrt(17) == 4                                  # exact integer square root
assert string.ascii_lowercase[:5] == "abcde"
assert ord("c") - ord("a") == 2 and chr(ord("a") + 2) == "c"
assert divmod(17, 5) == (3, 2)
assert list(map(int, "3 1 4".split())) == [3, 1, 4]
assert sorted([(1, "b"), (0, "z"), (1, "a")]) == [(0, "z"), (1, "a"), (1, "b")]
assert max(["aa", "b", "cccc"], key=len) == "cccc"
assert "".join(reversed("abc")) == "cba"
assert all(x > 0 for x in []) and not any(x > 0 for x in [])   # empty: all is True, any is False
```

## Common traps

- **A Counter key with count 0 still exists.** Delete it when the number of distinct keys matters.
- **Reading a missing `defaultdict` key inserts it.**
- **`groupby` without sorting first** only groups adjacent runs.
- **`permutations` and `combinations` on input with duplicate values** produce duplicate results.
- **`@cache` with list arguments** raises `TypeError`. Use tuples.
- **`@cache` on a function that depends on outside state** returns stale results. Define it inside the solver.
- **Treating a heap list as sorted.** Only index 0 is meaningful.
- **Heap tuples that tie on priority and then compare uncomparable items.** Add a counter.
- **Forgetting to negate** on the way out of a simulated max-heap.
- **`bisect` on an unsorted list.** No error, wrong answer.
- **Using the result of `bisect_left` as an index without a bounds check.**

## Explain it simply

Python ships with ready-made tools for the jobs that come up constantly. Counter counts things. defaultdict groups things without checking whether a key exists yet. deque is a line you can join or leave at either end. itertools lists every combination or ordering. cache remembers answers a function has already worked out. heapq always hands you the smallest item next. bisect finds where something belongs in a sorted list.

## Practice questions

1. What does `Counter("hello")["z"]` return? What does `{}`-style `d["z"]` do on a plain dict?
2. How would you group words by their anagram signature in a few lines?
3. What surprising thing happens when you read `d[k]` on a `defaultdict` for a missing `k`?
4. How many tuples do `combinations(range(5), 2)`, `permutations(range(3))` and `product([0, 1], repeat=3)` produce?
5. What must be true of the arguments of a `@cache` function? Why pass an index instead of a slice?
6. How do you get max-heap behavior from `heapq`?
7. Why push `(priority, counter, item)` instead of `(priority, item)`?
8. What is the time and space complexity of the size-$k$ heap approach to "k largest elements"?
9. For `a = [2, 4, 4, 9]`, what are `bisect_left(a, 4)`, `bisect_right(a, 4)` and `bisect_left(a, 5)`?
10. How do you count the elements of a sorted list that fall in the closed range from `lo` to `hi`?

::: details Answers
1. `0`. A plain dict raises `KeyError`.
2. `groups = defaultdict(list)`, then for each word `groups["".join(sorted(word))].append(word)`, and the answer is `list(groups.values())`.
3. The key is inserted with the default value, which changes the dict's size and can break iteration over it.
4. 10, 6 and 8.
5. They must be hashable. A slice is $O(n)$ to create and hash, and distinct slices multiply the state space, while an index is a single small int into data that does not change.
6. Push the negated value and negate again after popping (or negate the priority field of a tuple).
7. If two entries have equal priority, Python compares the next tuple element. A unique counter settles the tie before the items are compared, which avoids a `TypeError` for uncomparable items and gives first-in, first-out order among ties.
8. $O(n \log k)$ time and $O(k)$ space.
9. `1`, `3` and `3`.
10. `bisect_right(a, hi) - bisect_left(a, lo)`.
:::

## Suggested problems

- [347. Top K Frequent Elements](https://leetcode.com/problems/top-k-frequent-elements/) (Counter and heapq)
- [49. Group Anagrams](https://leetcode.com/problems/group-anagrams/) (defaultdict)
- [215. Kth Largest Element in an Array](https://leetcode.com/problems/kth-largest-element-in-an-array/) (heapq)
- [35. Search Insert Position](https://leetcode.com/problems/search-insert-position/) (bisect_left)
- [34. Find First and Last Position of Element in Sorted Array](https://leetcode.com/problems/find-first-and-last-position-of-element-in-sorted-array/) (bisect_left and bisect_right)
- [70. Climbing Stairs](https://leetcode.com/problems/climbing-stairs/) (functools.cache)
- [994. Rotting Oranges](https://leetcode.com/problems/rotting-oranges/) (deque for BFS)

## Further reading

- [Python documentation: `collections`](https://docs.python.org/3/library/collections.html)
- [Python documentation: `itertools`](https://docs.python.org/3/library/itertools.html), including the recipes section
- [Python documentation: `functools`](https://docs.python.org/3/library/functools.html)
- [Python documentation: `heapq`](https://docs.python.org/3/library/heapq.html), including the priority queue implementation notes
- [Python documentation: `bisect`](https://docs.python.org/3/library/bisect.html)
