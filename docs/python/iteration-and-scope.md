---
title: "Iteration, scope and containers"
description: "Python loops and functions in depth: modifying while iterating, the recursion limit, nonlocal vs global vs self, hashable keys, and comprehensions."
---

# Iteration, scope and containers

This chapter covers how Python loops and functions really behave: what goes wrong when you modify a collection while iterating over it, how the recursion limit works, how **scope** decides which variable a name refers to (local, `nonlocal`, `global`), and which objects can be dictionary keys.

## Where this fits

The first two chapters of this part covered [references](./references-and-copies) and [values](./numbers-and-truthiness). This chapter covers control: how loops interact with the containers they walk over, how nested functions see variables, and how deep recursion can go. These are the rules behind the helper functions in almost every algorithm later in the book: a DFS that updates a counter, a backtracking function that records results, a loop that filters a list.

## Modifying a container while iterating over it

A `for` loop over a list keeps an internal index. If you remove an element during the loop, everything after it shifts left, and the loop skips the element that moved into the current slot.

```python
nums = [1, 2, 2, 3]
for x in nums:
    if x == 2:
        nums.remove(x)        # BUG: shifts the list under the loop
assert nums == [1, 2, 3]      # one 2 survived
```

For a dict or set, Python refuses outright: adding or removing keys during iteration raises `RuntimeError`.

```python
counts = {"a": 1, "b": 0}
try:
    for key in counts:
        if counts[key] == 0:
            del counts[key]
    raised = False
except RuntimeError:
    raised = True
assert raised
```

Safe patterns:

```python
nums = [1, 2, 2, 3]

# 1. Build a new list (the usual answer).
kept = [x for x in nums if x != 2]
assert kept == [1, 3]

# 2. Replace the contents in place, if other names refer to this list.
alias = nums
nums[:] = [x for x in nums if x != 2]
assert alias == [1, 3]

# 3. Iterate over a snapshot when you must mutate the original.
counts = {"a": 1, "b": 0}
for key in list(counts):
    if counts[key] == 0:
        del counts[key]
assert counts == {"a": 1}

# 4. Walk backwards when deleting by index: earlier positions do not move.
nums = [1, 2, 2, 3]
for i in range(len(nums) - 1, -1, -1):
    if nums[i] == 2:
        del nums[i]
assert nums == [1, 3]
```

For in-place problems ("remove duplicates from a sorted array in $O(1)$ extra space"), the right tool is a write pointer, covered in [Two pointers and sliding window](../dsa/two-pointers-and-sliding-window):

```python
def remove_value(nums, val):
    """Move kept elements to the front; return how many were kept. O(n), O(1) space."""
    write = 0
    for x in nums:
        if x != val:
            nums[write] = x
            write += 1
    return write


data = [3, 2, 2, 3, 4]
k = remove_value(data, 3)
assert k == 3 and data[:k] == [2, 2, 4]
```

Appending to a list while looping over it is legal and occasionally intended (the loop will reach the new items), but it is easy to create an infinite loop. A BFS queue is clearer with `while queue:`.

### Loop variables

- **`range(len(nums))` is evaluated once.** Changing the list's length inside the loop does not change the range.
- **Reassigning the loop variable does nothing to the container.** `for x in nums: x = 0` leaves `nums` unchanged. Assign through an index: `nums[i] = 0`.
- **Use `enumerate` and `zip`** instead of manual indexing when you can. `zip` stops at the shorter input.

```python
nums = [1, 2, 3]
for x in nums:
    x = 0                      # rebinds the name only
assert nums == [1, 2, 3]

for i, x in enumerate(nums):
    nums[i] = x * 2
assert nums == [2, 4, 6]

pairs = list(zip(nums, nums[1:]))    # adjacent pairs
assert pairs == [(2, 4), (4, 6)]
```

## The recursion limit

Python caps the depth of the call stack, by default at 1000 frames. Exceeding it raises `RecursionError`. Python does not optimize tail calls, so even a simple linear recursion hits the cap.

```python
import sys


def depth(n):
    return 0 if n == 0 else 1 + depth(n - 1)


assert depth(500) == 500
try:
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(1000)
    depth(5000)
    overflowed = False
except RecursionError:
    overflowed = True
finally:
    sys.setrecursionlimit(old)
assert overflowed
```

What this means in practice:

| Recursion shape | Depth | Safe with the default limit? |
|---|---|---|
| Binary search, divide and conquer | $O(\log n)$ | Yes |
| Backtracking over $n \le 20$ items | $O(n)$ with tiny $n$ | Yes |
| DFS on a balanced tree | $O(\log n)$ | Yes |
| DFS on a tree that may be a chain | up to $n$ | No, if $n$ can reach thousands |
| DFS on a grid or graph | up to the number of cells or nodes | No, for example a 300 by 300 grid |
| Linear DP written recursively | $n$ | No, if $n$ can reach thousands |

Options when depth can be large:

1. **Raise the limit** at the top of the program: `sys.setrecursionlimit(10**6)`. This is common in online judges. Very deep recursion can still crash the interpreter at the operating-system level, so treat it as a workaround.
2. **Convert to iteration** with an explicit stack (DFS) or a queue (BFS), or write the DP bottom-up. This is the robust answer whenever the recursion depth could reach $n$.

```python
def depth_iterative(n):
    count = 0
    while n > 0:
        count += 1
        n -= 1
    return count


assert depth_iterative(10**5) == 10**5
```

[Recursion and the call stack](../dsa/recursion) covers the conversion in detail.

## Scope: `nonlocal`, `global` and `self`

### How Python finds a name

When code reads a name, Python searches four scopes in order, known as LEGB:

1. **Local:** the current function.
2. **Enclosing:** any functions this one is defined inside.
3. **Global:** the module.
4. **Built-in:** names like `len` and `print`.

Reading an outer variable just works. The trap is assignment: **assigning to a name anywhere in a function makes that name local to the function for its whole body,** unless you declare otherwise.

```python
def count_evens_buggy(nums):
    count = 0

    def visit(x):
        if x % 2 == 0:
            count += 1        # assignment makes `count` local to visit

    for x in nums:
        visit(x)
    return count


try:
    count_evens_buggy([1, 2, 4])
    failed = False
except UnboundLocalError:
    failed = True
assert failed
```

`count += 1` means `count = count + 1`. The assignment makes `count` a local variable of `visit`, and the read on the right side happens before that local has a value.

### `nonlocal`

`nonlocal name` says: this name belongs to the nearest enclosing function, and assignments should rebind it there.

```python
def count_evens(nums):
    count = 0

    def visit(x):
        nonlocal count
        if x % 2 == 0:
            count += 1

    for x in nums:
        visit(x)
    return count


assert count_evens([1, 2, 4]) == 2
```

### Mutation needs no declaration

`nonlocal` is only needed to **rebind** a name. **Mutating** an object the outer name refers to is not an assignment to the name, so it needs nothing (this is the rebinding and mutating distinction from [References, copies and mutation](./references-and-copies)).

```python
def collect_evens(nums):
    result = []               # mutated, never rebound

    def visit(x):
        if x % 2 == 0:
            result.append(x)  # fine without nonlocal

    for x in nums:
        visit(x)
    return result


assert collect_evens([1, 2, 4]) == [2, 4]
```

That is why backtracking code can do `result.append(path[:])` freely but needs `nonlocal best` for `best = max(best, total)`.

| Operation inside the inner function | Needs `nonlocal`? |
|---|---|
| `result.append(x)`, `seen.add(x)`, `memo[k] = v`, `grid[r][c] = 0` | No (mutation) |
| `count += 1`, `best = max(best, x)`, `found = True` | Yes (rebinding) |
| `result += [x]` on a list | Yes. It mutates in place, but `+=` is still an assignment to the name |

### `global`

`global name` does the same for module-level variables. It is rarely the right choice: state that lives in module globals survives between calls, so a second test case starts with the first one's leftovers. Keep state inside the function (with `nonlocal`) or on an object.

### `self`

Inside a class, per-object state lives on `self`. LeetCode wraps solutions in `class Solution:`, which gives a third way to share state with a helper:

```python
class Solution:
    def diameter(self, edges_from, root):
        """Longest path (in edges) in a tree given as {node: [children]}."""
        self.best = 0                         # reset per call

        def height(node):
            heights = sorted((height(c) + 1 for c in edges_from.get(node, [])), reverse=True)
            top_two = heights[:2]
            self.best = max(self.best, sum(top_two))   # attribute assignment: no nonlocal needed
            return top_two[0] if top_two else 0

        height(root)
        return self.best


tree = {1: [2, 3], 2: [4, 5], 4: [6]}
assert Solution().diameter(tree, 1) == 4      # path 6-4-2-1-3
```

`self.best = ...` is attribute assignment on an object, which is mutation, so it needs no declaration. Two cautions: initialize the attribute inside the method, not only in `__init__`, so repeated calls start clean; and remember that methods must be called through `self` (`self.helper(x)`), and must list `self` as the first parameter.

### Closures capture variables, not values

A nested function or lambda looks up outer variables when it **runs**, not when it is defined.

```python
callbacks = [lambda: i for i in range(3)]
assert [f() for f in callbacks] == [2, 2, 2]          # all see the final i

callbacks = [lambda i=i: i for i in range(3)]         # default argument freezes the value
assert [f() for f in callbacks] == [0, 1, 2]
```

Closures are the building block of decorators; see [Python language features](./language-features#decorators).

## Hashable keys

Dict keys and set elements must be **hashable**: their hash must never change, which in practice means immutable.

| Hashable | Not hashable |
|---|---|
| `int`, `float`, `str`, `bool`, `None` | `list` |
| `tuple` of hashable items | `dict` |
| `frozenset` | `set` |

```python
seen = set()
seen.add((1, 2))                    # tuple: fine
try:
    seen.add([1, 2])                # list: TypeError
    ok = True
except TypeError:
    ok = False
assert not ok
```

Standard conversions:

```python
# Grid cell or (node, state) pair: use a tuple.
visited = {(0, 0), (0, 1)}
assert (0, 1) in visited

# A list as a key: convert to a tuple.
memo = {}
path = [1, 2, 3]
memo[tuple(path)] = True

# An unordered group as a key: frozenset, or a sorted tuple.
assert frozenset([3, 1]) == frozenset([1, 3])
assert tuple(sorted([3, 1])) == (1, 3)

# Anagram signature: sorted letters joined into a string, or a tuple of 26 counts.
assert "".join(sorted("listen")) == "".join(sorted("silent"))

# A tuple containing a list is still unhashable.
try:
    hash((1, [2]))
    ok = True
except TypeError:
    ok = False
assert not ok
```

This matters for `functools.cache` too: every argument of a cached function must be hashable, so pass tuples, not lists.

Hashing a tuple or string costs time proportional to its length. A memo keyed by long tuples adds that factor to every lookup. When the state is a set of small integers, a [bitmask](../dsa/bit-manipulation) is a faster key.

To make your own class usable as a key, see [`__eq__` and `__hash__` go together](./language-features#eq-and-hash-go-together).

## `pop(index)` versus `remove(value)`

Both delete from a list, and both names look interchangeable. They are not.

| Call | Argument is | Returns | If missing | Cost |
|---|---|---|---|---|
| `lst.pop()` | nothing (last item) | the item | `IndexError` on empty | $O(1)$ |
| `lst.pop(i)` | an **index** | the item | `IndexError` | $O(n - i)$ |
| `lst.remove(x)` | a **value** | `None` | `ValueError` | $O(n)$ |
| `del lst[i]` | an index | nothing | `IndexError` | $O(n - i)$ |

`remove` deletes only the **first** matching value. The confusion is worst with lists of ints, where an index and a value look the same:

```python
nums = [10, 20, 30, 1]
nums.pop(1)                    # removes the item AT INDEX 1
assert nums == [10, 30, 1]
nums.remove(1)                 # removes the VALUE 1
assert nums == [10, 30]

letters = ["a", "b", "a"]
letters.remove("a")            # only the first match
assert letters == ["b", "a"]
```

Sets and dicts have their own versions:

```python
s = {1, 2}
s.discard(99)                  # no error if missing
try:
    s.remove(99)               # KeyError if missing
    ok = True
except KeyError:
    ok = False
assert not ok

d = {"a": 1}
assert d.pop("a") == 1         # dict.pop takes a KEY
assert d.pop("zzz", None) is None   # default avoids KeyError
```

Note that `set.pop()` removes an arbitrary element, and `dict.popitem()` removes the most recently inserted pair.

## Comprehensions

A comprehension builds a container from a loop in one expression. The parts read left to right in the same order as the equivalent nested loops:

```python
squares = [x * x for x in range(5)]
evens = [x for x in range(10) if x % 2 == 0]
labels = ["even" if x % 2 == 0 else "odd" for x in range(3)]      # if/else goes BEFORE the for
pairs = [(i, j) for i in range(3) for j in range(i + 1, 3)]       # outer loop first
flat = [x for row in [[1, 2], [3]] for x in row]
grid = [[0] * 3 for _ in range(2)]                                # safe 2D grid
index_of = {ch: i for i, ch in enumerate("abc")}                  # dict comprehension
unique_lengths = {len(w) for w in ["a", "bb", "cc"]}              # set comprehension

assert squares == [0, 1, 4, 9, 16]
assert evens == [0, 2, 4, 6, 8]
assert labels == ["even", "odd", "even"]
assert pairs == [(0, 1), (0, 2), (1, 2)]
assert flat == [1, 2, 3]
assert index_of == {"a": 0, "b": 1, "c": 2}
assert unique_lengths == {1, 2}
```

Two positions for `if`, with different meanings:

- `[x for x in xs if cond]`: a **filter**. Items failing the condition are dropped.
- `[a if cond else b for x in xs]`: a **choice**. Every item produces a value.

### Generator expressions

Parentheses instead of brackets give a generator: it produces items one at a time and stores nothing. Use it when the result is consumed once by `sum`, `any`, `all`, `max`, `min` or `"".join`.

```python
nums = [3, -1, 4]
assert sum(x * x for x in nums) == 26
assert any(x < 0 for x in nums)             # stops at the first hit
assert max(abs(x) for x in nums) == 4

gen = (x for x in nums)
assert list(gen) == [3, -1, 4]
assert list(gen) == []                      # a generator can only be consumed once
```

A comprehension has its own scope, so its loop variable does not leak out. Keep them simple: if it needs more than one `for` and one `if`, or it has side effects, write a normal loop.

Generators in full, including `yield`, `yield from` and lazy pipelines, are covered in [Python language features](./language-features#generators).

## Common traps

- **Removing from a list inside `for x in lst`.** Build a new list or use a write pointer.
- **Adding or deleting dict keys during iteration.** Iterate over `list(d)`.
- **Deep recursion on a path-shaped tree, big grid or long linked list.** Raise the limit or go iterative.
- **`count += 1` in a nested function without `nonlocal`.** `UnboundLocalError`.
- **Thinking `nonlocal` is needed for `result.append`.** It is not.
- **State in globals or class attributes that is not reset** between calls.
- **Forgetting `self.`** when calling another method or reading an attribute.
- **Using a list as a dict key or set element.** Convert to a tuple.
- **`pop(x)` when you meant `remove(x)`,** or the reverse, on a list of ints.
- **`[a if c for x in xs]`.** A choice needs `else`. A filter goes after the `for`.
- **Reusing a generator** after it has been consumed.
- **Lambdas in a loop all seeing the last value** of the loop variable.

## Explain it simply

Do not change the size of a container while a loop is walking over it; build a new one instead. Python only lets function calls nest about a thousand deep, so recursion that goes as deep as the input is large needs a loop and your own stack. A function inside another function can read the outer variables freely, but to reassign one it must say `nonlocal`. And anything used as a dictionary key has to be something that can never change, like a number, a string or a tuple.

## Practice questions

1. What does this leave in `nums`? `nums = [2, 2, 3]`, then `for x in nums: if x == 2: nums.remove(x)`.
2. Give two safe ways to delete all zeros from a list.
3. What is Python's default recursion limit, and which kinds of recursion are at risk?
4. Why does `count += 1` inside a nested function raise `UnboundLocalError`? Give two fixes.
5. Does `result.append(x)` in a nested function need `nonlocal result`? Why?
6. Which of these can be dict keys: `(1, 2)`, `[1, 2]`, `"12"`, `{1, 2}`, `frozenset({1, 2})`, `(1, [2])`?
7. For `nums = [5, 6, 7]`, what do `nums.pop(1)` and `nums.remove(5)` each do?
8. Write a comprehension that returns `"fizz"` for multiples of 3 and the number otherwise, for 1 to 6.
9. What does `[f() for f in [lambda: i for i in range(3)]]` return and why?

::: details Answers
1. `[2, 3]`. After the first removal the second 2 shifts into index 0, the loop moves on to index 1 (which is now 3), and the second 2 is never examined.
2. Build a new list, `nums = [x for x in nums if x != 0]` (or `nums[:] = ...` to keep the same object); or use a write pointer that copies kept elements forward; or delete by index while walking backwards.
3. 1000 frames. Recursion whose depth grows with input size is at risk: DFS on grids, graphs and unbalanced trees, recursive linked-list code and top-down linear DP. Logarithmic-depth recursion is fine.
4. Assignment makes `count` local to the inner function, so the read in `count + 1` happens before the local is assigned. Fix with `nonlocal count`, or keep the state in a mutable object or on `self` (for example `self.count += 1` or `count[0] += 1`).
5. No. It mutates the list that the outer name refers to and does not rebind the name.
6. `(1, 2)`, `"12"` and `frozenset({1, 2})`. Lists and sets are unhashable, and a tuple containing a list is unhashable too.
7. `pop(1)` removes and returns the item at index 1, which is 6. `remove(5)` deletes the first element equal to 5 and returns `None`.
8. `["fizz" if n % 3 == 0 else n for n in range(1, 7)]`.
9. `[2, 2, 2]`. Each lambda looks up `i` when called, after the loop has finished with `i` equal to 2.
:::

## Suggested problems

- [27. Remove Element](https://leetcode.com/problems/remove-element/) (write pointer instead of deleting while iterating)
- [26. Remove Duplicates from Sorted Array](https://leetcode.com/problems/remove-duplicates-from-sorted-array/)
- [543. Diameter of Binary Tree](https://leetcode.com/problems/diameter-of-binary-tree/) (a helper that updates outer state)
- [200. Number of Islands](https://leetcode.com/problems/number-of-islands/) (recursion depth on a grid; tuples as visited keys)
- [49. Group Anagrams](https://leetcode.com/problems/group-anagrams/) (hashable signatures)

## Further reading

- [Python tutorial: Python Scopes and Namespaces](https://docs.python.org/3/tutorial/classes.html#python-scopes-and-namespaces)
- [Python FAQ: Why am I getting an UnboundLocalError?](https://docs.python.org/3/faq/programming.html#why-am-i-getting-an-unboundlocalerror-when-the-variable-has-a-value)
- [Python documentation: `sys.setrecursionlimit`](https://docs.python.org/3/library/sys.html#sys.setrecursionlimit)
- [Python glossary: hashable](https://docs.python.org/3/glossary.html#term-hashable)
- [Python tutorial: List Comprehensions](https://docs.python.org/3/tutorial/datastructures.html#list-comprehensions)
