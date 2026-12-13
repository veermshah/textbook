---
title: "What common operations cost"
description: "Time complexity of everyday Python operations on lists, dicts, sets, deques, heaps and strings, with the hidden linear costs that make code quadratic."
---

# What common operations cost

Every Python operation has a time cost, and some that look cheap are linear, such as `x in list`, `list.pop(0)` and repeated string concatenation. This chapter lists the costs of common operations on lists, dicts, sets, deques and strings so you can analyze real code.

## Where this fits

Complexity analysis ([Big-O and complexity analysis](../dsa/big-o)) counts steps. To count them you need to know what a line of Python actually costs, and Python hides a lot behind short syntax: `x in items`, `items.pop(0)` and `s += ch` each look like one step and can each be a full pass over the data. This chapter is the price list. It is the reference behind question 4, "wrong data structure", of the [optimization checklist](../dsa/optimizing-code).

Throughout, $n$ is the size of the container and $k$ is the size of a slice or second argument.

## The summary table

| Operation | list | deque | set / dict | Notes |
|---|---|---|---|---|
| Index `a[i]` | $O(1)$ | $O(n)$ in the middle | n/a | deque is $O(1)$ only at the ends |
| Append at the end | $O(1)$ amortized | $O(1)$ | n/a | |
| Pop from the end | $O(1)$ | $O(1)$ | n/a | |
| Insert or pop at the front | $O(n)$ | $O(1)$ | n/a | the reason deque exists |
| Insert or delete in the middle | $O(n)$ | $O(n)$ | n/a | |
| `x in c` | $O(n)$ | $O(n)$ | $O(1)$ average | the most common hidden cost |
| Add, remove, look up by key | n/a | n/a | $O(1)$ average | |
| `min`, `max`, `sum` | $O(n)$ | $O(n)$ | $O(n)$ | |
| `len` | $O(1)$ | $O(1)$ | $O(1)$ | stored, not counted |
| Copy | $O(n)$ | $O(n)$ | $O(n)$ | |
| Sort | $O(n \log n)$ | n/a | n/a | `sorted(c)` works on anything iterable |

The rest of the chapter explains the rows that matter most.

## Lists

A Python list is a **dynamic array**: a contiguous block of references with spare room at the end.

- **Indexing is $O(1)$** because the position of element `i` is computed directly.
- **`append` is $O(1)$ amortized.** When the block is full, Python allocates a larger one and copies everything, which costs $O(n)$. Because the capacity grows geometrically, those copies are rare enough that $n$ appends cost $O(n)$ in total. "Amortized" means averaged over the sequence.
- **Anything at the front or middle is $O(n)$** because later elements must shift.

| Operation | Cost |
|---|---|
| `a[i]`, `a[i] = x`, `len(a)`, `a.append(x)`, `a.pop()` | $O(1)$ |
| `a.insert(0, x)`, `a.pop(0)`, `del a[0]` | $O(n)$ |
| `a.insert(i, x)`, `a.pop(i)`, `del a[i]` | $O(n - i)$ |
| `x in a`, `a.index(x)`, `a.count(x)`, `a.remove(x)` | $O(n)$ |
| `a[i:j]` (slice) | $O(j - i)$: it copies |
| `a + b` | $O(\text{len}(a) + \text{len}(b))$: a new list |
| `a.extend(b)`, `a += b` | $O(\text{len}(b))$ |
| `a.reverse()`, `a[::-1]`, `a.copy()` | $O(n)$ |
| `a == b` | $O(n)$ |
| `a.sort()`, `sorted(a)` | $O(n \log n)$ |
| `min(a)`, `max(a)`, `sum(a)` | $O(n)$ |

### `in` on a list versus a set

`x in some_list` checks elements one by one. `x in some_set` hashes `x` and looks in one bucket.

```python
import timeit

n = 20_000
as_list = list(range(n))
as_set = set(as_list)

slow = timeit.timeit(lambda: (n - 1) in as_list, number=200)
fast = timeit.timeit(lambda: (n - 1) in as_set, number=200)
assert slow > 20 * fast          # in practice the gap is far larger and grows with n
```

One `in` on a list is harmless. Inside a loop it turns $O(n)$ code into $O(n^2)$:

```python
def has_duplicate_slow(nums):
    seen = []
    for x in nums:
        if x in seen:            # O(len(seen)) each time
            return True
        seen.append(x)
    return False


def has_duplicate_fast(nums):
    seen = set()
    for x in nums:
        if x in seen:            # O(1) average
            return True
        seen.add(x)
    return False


assert has_duplicate_slow([1, 2, 3, 1]) and has_duplicate_fast([1, 2, 3, 1])
assert not has_duplicate_slow([1, 2, 3]) and not has_duplicate_fast([1, 2, 3])
```

### `pop(0)` versus `deque.popleft()`

Removing the first element of a list shifts every other element. A queue built on a list therefore costs $O(n)$ per dequeue, and a BFS built on it becomes $O(V^2)$. `collections.deque` is a double-ended queue with $O(1)$ operations at both ends.

```python
from collections import deque

q = deque([1, 2, 3])
q.append(4)                # right end
q.appendleft(0)            # left end
assert q.popleft() == 0
assert q.pop() == 4
assert list(q) == [1, 2, 3]

big = 100_000
lst = list(range(big))
dq = deque(range(big))
slow = timeit.timeit(lambda: lst.pop(0), number=20_000)
fast = timeit.timeit(lambda: dq.popleft(), number=20_000)
assert slow > 3 * fast     # the gap widens as the list grows
```

The tradeoff: indexing into the middle of a deque is $O(n)$, and deques do not support slicing. Use a list as a stack (`append` and `pop`), a deque as a queue.

### Slicing copies

`a[1:]` creates a new list of $n - 1$ elements. A recursive function that passes `nums[1:]` at each level does $O(n)$ extra work per call and $O(n^2)$ in total. Pass an index instead:

```python
def total_slicing(nums):
    return 0 if not nums else nums[0] + total_slicing(nums[1:])      # O(n^2) time and space


def total_index(nums, i=0):
    return 0 if i == len(nums) else nums[i] + total_index(nums, i + 1)   # O(n)


assert total_slicing([1, 2, 3]) == total_index([1, 2, 3]) == 6
```

The same applies to strings: `s[1:]` and `s[::-1]` copy.

## Dicts and sets

Dicts and sets are **hash tables**. The key is hashed to choose a slot, so lookup, insert and delete are $O(1)$ on average.

| Operation | Average cost |
|---|---|
| `d[k]`, `d[k] = v`, `k in d`, `d.get(k)`, `del d[k]`, `d.pop(k)` | $O(1)$ |
| `s.add(x)`, `s.remove(x)`, `s.discard(x)`, `x in s` | $O(1)$ |
| Iterating over `d`, `d.items()`, `s` | $O(n)$ |
| `s | t` (union), `s - t` (difference) | $O(\text{len}(s) + \text{len}(t))$ |
| `s & t` (intersection) | $O(\min(\text{len}(s), \text{len}(t)))$ |
| `len(d)`, `len(s)` | $O(1)$ |

Three caveats:

1. **"Average" assumes hashes spread out well.** With many collisions the worst case is $O(n)$ per operation. For built-in types on ordinary input you can state $O(1)$ average and move on.
2. **Hashing the key is not free.** Hashing a string or tuple of length $L$ takes $O(L)$, and comparing keys on a match takes $O(L)$ as well. A dict keyed by long strings costs $O(L)$ per operation. (Python caches a string's hash after the first computation, but a newly built string must be hashed once.)
3. **Dicts keep insertion order** (guaranteed since Python 3.7). Sets have no useful order. Neither is sorted. Finding the smallest key is $O(n)$; if you need order, sort the keys or use a heap.

`collections.Counter` and `defaultdict` are dicts and cost the same. Building `Counter(items)` is $O(n)$.

## Strings

Strings are **immutable.** Any operation that "changes" a string builds a new one.

| Operation | Cost |
|---|---|
| `s[i]`, `len(s)` | $O(1)$ |
| `s + t` | $O(\text{len}(s) + \text{len}(t))$ |
| `s[i:j]`, `s[::-1]` | $O(j - i)$ |
| `s == t` | $O(n)$ worst case |
| `sub in s`, `s.find(sub)` | $O(n \cdot m)$ worst case, usually close to $O(n)$ |
| `s.split()`, `s.lower()`, `s.replace(a, b)`, `s.strip()` | $O(n)$ |
| `sep.join(parts)` | $O(\text{total length})$ |
| `sorted(s)` | $O(n \log n)$ |

### String concatenation in a loop

Because each `s += piece` may copy everything built so far, building a string of length $n$ one character at a time can cost $1 + 2 + \dots + n = O(n^2)$.

The reliable pattern is to collect pieces in a list and join once:

```python
def build_slow(n):
    s = ""
    for i in range(n):
        s += str(i % 10)        # may copy the whole string each time
    return s


def build_fast(n):
    parts = []
    for i in range(n):
        parts.append(str(i % 10))
    return "".join(parts)       # one pass, O(total length)


assert build_slow(25) == build_fast(25) == "0123456789012345678901234"
```

CPython has an optimization that often makes `s += piece` run in place when no other reference to `s` exists, so a timing test may not show the quadratic behavior. It is an implementation detail and it does not apply in every situation. Strings are immutable, so append to a list and join at the end for guaranteed linear time.

For the same reason, treat "modify one character" as $O(n)$. If you need many in-place edits, convert to a list of characters first (`chars = list(s)`), edit, then `"".join(chars)`.

## Sorting

`list.sort()` and `sorted()` use Timsort: $O(n \log n)$ worst case, $O(n)$ on already sorted input, **stable** (equal items keep their relative order), with $O(n)$ extra space.

- `a.sort()` sorts in place and returns `None`. `sorted(a)` returns a new list.
- `key=` is called once per element, so an expensive key costs $O(n)$ key calls, not $O(n \log n)$.
- Comparing two elements is not always $O(1)$: sorting $n$ strings of length $L$ is $O(L \cdot n \log n)$ in the worst case.
- Stability lets you sort by several fields with tuple keys: `key=lambda p: (-p.score, p.name)`.

```python
words = ["pear", "fig", "apple", "kiwi"]
assert sorted(words, key=len) == ["fig", "pear", "kiwi", "apple"]     # stable: pear stays before kiwi
assert sorted(words, key=lambda w: (-len(w), w)) == ["apple", "kiwi", "pear", "fig"]
```

## Heaps and binary search

| Operation | Cost |
|---|---|
| `heapq.heappush(h, x)`, `heapq.heappop(h)` | $O(\log n)$ |
| `h[0]` (peek at the smallest) | $O(1)$ |
| `heapq.heapify(a)` | $O(n)$ |
| `heapq.nlargest(k, a)`, `heapq.nsmallest(k, a)` | $O(n \log k)$ |
| `bisect.bisect_left(a, x)` on a sorted list | $O(\log n)$ |
| `bisect.insort(a, x)` | $O(n)$: the search is $O(\log n)$ but the insert shifts elements |

Both are covered in [The standard-library toolkit](./standard-library), and in depth in [Heaps and top-k](../dsa/heaps) and [Binary search](../dsa/binary-search).

## Other costs worth knowing

- **`len(x)` is $O(1)$** for all built-in containers. Calling it in a loop condition is fine.
- **`range(n)` is $O(1)$ to create** and uses constant memory. `x in range(n)` is $O(1)$ for ints.
- **`list(x)`, `set(x)`, `tuple(x)`, `dict(x)` are $O(n)$.** `set(nums)` inside a loop is a hidden linear cost.
- **Unpacking and argument passing** copy references, not objects: passing a list to a function is $O(1)$.
- **`reversed(a)` and `enumerate(a)`** are lazy iterators: $O(1)$ to create. `a[::-1]` copies.
- **`any` and `all`** stop at the first decisive element.
- **`max(d, key=d.get)`** is $O(n)$ per call.
- **Integer arithmetic is $O(1)$ for machine-sized numbers.** For very large ints (hundreds of digits) the cost grows with the number of digits.
- **`copy.deepcopy`** costs time proportional to everything reachable from the object.

## Reading code for hidden costs

When you work out a complexity, scan each line inside your loops for hidden passes:

```python
def first_unique_slow(s):
    for i, ch in enumerate(s):
        if s.count(ch) == 1:          # O(n) inside an O(n) loop: O(n^2)
            return i
    return -1


def first_unique_fast(s):
    from collections import Counter
    counts = Counter(s)               # one O(n) pass
    for i, ch in enumerate(s):
        if counts[ch] == 1:           # O(1)
            return i
    return -1


for word, want in [("leetcode", 0), ("loveleetcode", 2), ("aabb", -1), ("", -1)]:
    assert first_unique_slow(word) == first_unique_fast(word) == want
```

The slow version reads as a single loop but is quadratic. Whenever a built-in is called inside a loop, ask what that built-in costs.

## Common traps

- **`x in list` inside a loop.** Convert to a set first.
- **`list.pop(0)` or `list.insert(0, x)` as a queue.** Use `deque`.
- **`s += piece` in a loop.** Collect and join.
- **`nums[1:]` in recursion.** Pass an index.
- **`min(lst)`, `max(lst)`, `sum(lst)`, `lst.count(x)`, `lst.index(x)` inside a loop.** Each is a full pass. Maintain a running value or a Counter.
- **Sorting inside a loop.** Sort once, or use a heap.
- **`sorted(d)` to get the smallest key repeatedly.** Use a heap.
- **Claiming dict operations are $O(1)$ worst case.** They are $O(1)$ on average.
- **Ignoring key length.** Hashing and comparing long strings or tuples costs their length.
- **`bisect.insort` is $O(n)$,** not $O(\log n)$.
- **Forgetting space.** Slices, `sorted`, `set(...)` and comprehensions all allocate $O(n)$.

## Explain it simply

Short Python lines can hide long loops. Asking whether something is in a list checks every element; asking a set or dictionary jumps almost straight to the answer. Taking from the end of a list is instant, but taking from the front makes everything shuffle down, which is why queues use a deque. Strings cannot be changed, so gluing one together piece by piece keeps recopying it; collect the pieces and join them once.

## Practice questions

1. What is the cost of `x in a` when `a` is a list? A set? A dict?
2. Why is `append` described as "amortized" $O(1)$?
3. A BFS uses `queue.pop(0)` on a list. What is the cost per dequeue and what should be used instead?
4. Why can building a string with `+=` in a loop be $O(n^2)$? What is the standard fix?
5. What does `nums[1:]` cost, and why does it matter in recursion?
6. What are the costs of `heappush`, `heappop`, `heapify` and peeking at `h[0]`?
7. Is `bisect.insort` logarithmic? Explain.
8. What is the complexity of sorting $n$ strings of length $L$?
9. Which of these are $O(1)$: `len(a)`, `min(a)`, `a[-1]`, `a.index(x)`, `d.get(k)`, `a.insert(0, x)`?
10. Is Python's sort stable, and why does that matter?

::: details Answers
1. $O(n)$ for a list, $O(1)$ on average for a set or dict (dict membership checks keys).
2. Most appends write into spare capacity in $O(1)$, but occasionally the array is full and all elements are copied to a bigger block. Geometric growth makes the total for $n$ appends $O(n)$, so the average per append is $O(1)$.
3. $O(n)$ per dequeue, because all remaining elements shift. Use `collections.deque` with `popleft()`.
4. Strings are immutable, so each concatenation can copy the whole string built so far, giving $1 + 2 + \dots + n$ work. Append pieces to a list and call `"".join(parts)` once.
5. $O(n)$ time and space because it copies. A recursion that slices at each level does $O(n^2)$ total work. Pass an index instead.
6. $O(\log n)$, $O(\log n)$, $O(n)$ and $O(1)$.
7. No. Finding the position is $O(\log n)$, but inserting into a list shifts elements, which is $O(n)$.
8. $O(L \cdot n \log n)$ in the worst case, because each comparison can take $O(L)$.
9. `len(a)`, `a[-1]` and `d.get(k)` (average). `min(a)`, `a.index(x)` and `a.insert(0, x)` are $O(n)$.
10. Yes. Equal elements keep their original order, which lets you sort by one key and then another, and makes multi-field tuple keys behave predictably.
:::

## Suggested problems

- [217. Contains Duplicate](https://leetcode.com/problems/contains-duplicate/) (list vs set membership)
- [387. First Unique Character in a String](https://leetcode.com/problems/first-unique-character-in-a-string/) (hidden `count` in a loop)
- [232. Implement Queue using Stacks](https://leetcode.com/problems/implement-queue-using-stacks/) (amortized cost)
- [933. Number of Recent Calls](https://leetcode.com/problems/number-of-recent-calls/) (deque as a queue)
- [344. Reverse String](https://leetcode.com/problems/reverse-string/) (in place vs slicing)

## Further reading

- [Python wiki: TimeComplexity](https://wiki.python.org/moin/TimeComplexity). The reference table for CPython's built-in types.
- [Python documentation: `collections.deque`](https://docs.python.org/3/library/collections.html#collections.deque)
- [Python documentation: Sorting Techniques](https://docs.python.org/3/howto/sorting.html)
- [Python FAQ: What is the most efficient way to concatenate many strings together?](https://docs.python.org/3/faq/programming.html#what-is-the-most-efficient-way-to-concatenate-many-strings-together)
- [Python FAQ: How are lists implemented in CPython?](https://docs.python.org/3/faq/design.html#how-are-lists-implemented-in-cpython)
