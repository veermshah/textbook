---
title: "References, copies and mutation"
description: "How Python names refer to objects, why path[:] matters in backtracking, shallow vs deep copies, mutable default arguments and augmented assignment."
---

# References, copies and mutation

In Python, assignment binds a name to an object and never copies it. Two names can therefore share one list, and a change made through either name is visible through both. This chapter explains references, shallow and deep copies, and the bugs they cause.

## Where this fits

This part is about the language the rest of the book is written in. Python is short and readable, but a handful of its rules cause bugs that are hard to see, even for experienced programmers. Most of those bugs come from one idea: **a variable in Python is a name that refers to an object, and several names can refer to the same object.** This chapter builds that model and then uses it to explain four classic traps: aliasing, forgetting to copy a path in backtracking, mutable default arguments, and augmented assignment.

Every algorithm later in the book that builds a list of results, especially [backtracking](../dsa/backtracking), depends on this chapter.

## Names refer to objects

Assignment never copies an object. It makes a name refer to an object.

```python
a = [1, 2, 3]
b = a            # b refers to the SAME list as a
b.append(4)
assert a == [1, 2, 3, 4]
assert a is b    # one object, two names
```

<figure>
<svg viewBox="0 0 420 120" width="420" role="img" aria-label="Two names a and b pointing at one list object">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="20" y="20" width="60" height="30" rx="4"/>
    <rect x="20" y="70" width="60" height="30" rx="4"/>
    <rect x="220" y="40" width="180" height="40" rx="4"/>
    <path d="M80 35 L215 55" marker-end="url(#arr1)"/>
    <path d="M80 85 L215 67" marker-end="url(#arr1)"/>
  </g>
  <defs><marker id="arr1" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="14" text-anchor="middle">
    <text x="50" y="40">a</text>
    <text x="50" y="90">b</text>
    <text x="310" y="65">[1, 2, 3, 4]</text>
  </g>
</svg>
<figcaption>After <code>b = a</code>, both names refer to one list. A change through either name is visible through both.</figcaption>
</figure>

Two operators are easy to confuse:

- `==` asks whether two objects have **equal values**.
- `is` asks whether two names refer to **the same object**.

```python
x = [1, 2]
y = [1, 2]
assert x == y        # equal values
assert x is not y    # different objects
```

Use `is` only for `None`, `True` and `False`. Use `==` for everything else.

NumPy has the same aliasing problem at array level: slices are views, see [Views versus copies](../deep-learning/numpy-and-pytorch#views-versus-copies).

### Mutable and immutable types

An object is **mutable** if it can be changed in place.

| Immutable | Mutable |
|---|---|
| `int`, `float`, `bool`, `str`, `tuple`, `frozenset`, `None` | `list`, `dict`, `set`, `collections.deque`, most class instances |

Aliasing only causes surprises with mutable objects. With immutable objects, every "change" creates a new object, so another name can never see it:

```python
s = "abc"
t = s
t += "d"             # builds a new string and rebinds t
assert s == "abc" and t == "abcd"
```

### Rebinding versus mutating

There are two different things you can do with a name:

- **Rebind** it: `name = something_else`. Only that name changes. Other names for the old object are unaffected.
- **Mutate** the object it refers to: `name.append(x)`, `name[0] = x`, `name.sort()`. Every name for that object sees the change.

```python
def rebind(items):
    items = [99]          # rebinding the local name: caller is unaffected


def mutate(items):
    items.append(99)      # mutating the shared object: caller sees it


data = [1]
rebind(data)
assert data == [1]
mutate(data)
assert data == [1, 99]
```

Function arguments work exactly like assignment: the parameter becomes another name for the caller's object. Python does not copy arguments.

## Copies: `path[:]`, `list(path)` and `copy.deepcopy`

To get an independent list you must ask for a copy. These are equivalent for lists:

```python
path = [1, 2, 3]
c1 = path[:]          # slice copy
c2 = list(path)       # constructor copy
c3 = path.copy()      # method copy
assert c1 == c2 == c3 == path
assert c1 is not path and c2 is not path and c3 is not path
```

All three cost $O(n)$ time and space.

### Why `path[:]` matters in backtracking

Backtracking builds one list, `path`, and keeps changing it: append a choice, recurse, pop it. When you record a result, you must record a **copy**. If you append `path` itself, every entry in your results is the same list, and that list is empty by the time the search finishes.

```python
def subsets_buggy(nums):
    result, path = [], []

    def go(i):
        if i == len(nums):
            result.append(path)        # BUG: stores a reference to the one shared list
            return
        path.append(nums[i])
        go(i + 1)
        path.pop()
        go(i + 1)

    go(0)
    return result


def subsets_fixed(nums):
    result, path = [], []

    def go(i):
        if i == len(nums):
            result.append(path[:])     # snapshot of path at this moment
            return
        path.append(nums[i])
        go(i + 1)
        path.pop()
        go(i + 1)

    go(0)
    return result


assert subsets_buggy([1, 2]) == [[], [], [], []]            # four references to one empty list
assert subsets_fixed([1, 2]) == [[1, 2], [1], [2], []]
```

The buggy version is one of the most common bugs in recursive Python code. The symptom is always the same: the right number of results, all empty or all identical.

### Shallow versus deep copies

`path[:]` is a **shallow** copy: a new outer list whose elements are the same objects as before. That is fine when the elements are immutable (numbers, strings, tuples). It is not enough for a list of lists:

```python
import copy

grid = [[0, 0], [0, 0]]
shallow = grid[:]                 # new outer list, same inner lists
shallow[0][0] = 7
assert grid[0][0] == 7            # the inner list is shared

deep = copy.deepcopy(grid)        # copies every level
deep[0][0] = 1
assert grid[0][0] == 7            # unaffected

rows_copied = [row[:] for row in grid]   # the usual way to copy a 2D grid
rows_copied[1][1] = 5
assert grid[1][1] == 0
```

### The `[[0] * n] * m` trap

Multiplying a list repeats **references** to its elements. For a list of numbers that is harmless. For a list of lists, every row is the same list:

```python
bad = [[0] * 3] * 2
bad[0][0] = 1
assert bad == [[1, 0, 0], [1, 0, 0]]     # both rows changed: they are one list

good = [[0] * 3 for _ in range(2)]       # a new inner list per row
good[0][0] = 1
assert good == [[1, 0, 0], [0, 0, 0]]
```

Always build 2D grids with a comprehension.

## Mutable default arguments

A default argument value is created **once**, when the `def` statement runs, not each time the function is called. If the default is mutable, every call that uses the default shares it.

```python
def add_item_buggy(item, bucket=[]):
    bucket.append(item)
    return bucket


assert add_item_buggy("a") == ["a"]
assert add_item_buggy("b") == ["a", "b"]     # the list from the first call is still there
```

The fix is to default to `None` and create the object inside the function:

```python
def add_item(item, bucket=None):
    if bucket is None:
        bucket = []
    bucket.append(item)
    return bucket


assert add_item("a") == ["a"]
assert add_item("b") == ["b"]
```

This matters for recursive helpers written like `def dfs(node, path=[])` or `def solve(i, memo={})`. A shared `memo` default silently keeps results between separate top-level calls, which can produce wrong answers when the function is called again with different input. Test harnesses that call your function many times will expose it.

Dataclasses guard against this with `field(default_factory=list)`; see [Python language features](./language-features#dataclasses-versus-namedtuple-versus-plain-classes).

## Augmented assignment: `+=` is not always `= ... +`

`x += y` looks like shorthand for `x = x + y`. For immutable types it is. For lists it is not:

- `a = a + b` builds a **new** list and rebinds `a`.
- `a += b` calls `a.extend(b)`: it **mutates** the existing list in place.

```python
a = [1, 2]
alias = a
a = a + [3]              # new list; alias still refers to the old one
assert alias == [1, 2] and a == [1, 2, 3]

b = [1, 2]
alias = b
b += [3]                 # in place; alias sees it
assert alias == [1, 2, 3] and b is alias
```

Two places this shows up:

**Inside functions.** `+=` on a list parameter changes the caller's list. `=` with `+` does not.

```python
def extend_in_place(items):
    items += [0]           # mutates the caller's list


def extend_copy(items):
    items = items + [0]    # local rebinding only
    return items


nums = [1]
extend_in_place(nums)
assert nums == [1, 0]
extend_copy(nums)
assert nums == [1, 0]
```

**In recursion.** Passing `path + [x]` to a recursive call creates a fresh list per call, so no undo step and no copy at the end are needed, at the cost of $O(n)$ per call. Using `path.append(x)` or `path += [x]` shares one list, so you must undo and copy. Mixing the two styles is where bugs come from. Pick one:

```python
def subsets_new_list_style(nums):
    result = []

    def go(i, path):
        if i == len(nums):
            result.append(path)          # safe: this list is never mutated afterwards
            return
        go(i + 1, path + [nums[i]])      # new list for the callee
        go(i + 1, path)

    go(0, [])
    return result


assert subsets_new_list_style([1, 2]) == [[1, 2], [1], [2], []]
```

Integers and strings are immutable, so `count += 1` and `s += "x"` always rebind. That leads to a different trap, covered in [Iteration, scope and containers](./iteration-and-scope): rebinding an outer variable from inside a nested function needs `nonlocal`.

## Common traps

- **Appending `path` instead of `path[:]`** when recording a backtracking result.
- **`grid = [[0] * n] * m`.** All rows are the same list. Use a comprehension.
- **Mutable default arguments** such as `def f(x, seen=set())`. Default to `None`.
- **Assuming a function cannot change your list.** If it mutates its parameter, it changes yours. If you need the original, pass a copy.
- **Shallow-copying nested data** and then modifying the inner lists.
- **Sorting surprises.** `nums.sort()` mutates and returns `None`. `sorted(nums)` returns a new list and leaves `nums` alone. Writing `nums = nums.sort()` sets `nums` to `None`.
- **Using `is` to compare values.** `a is b` can be `False` for equal lists, and its result for small integers and strings depends on interpreter details. Use `==`.

## Explain it simply

A Python variable is a name tag, not a box. Assignment sticks a tag on an object; it never copies the object. If two tags are on the same list, a change made through one tag is seen through the other. So when you want an independent list, you have to ask for a copy, and when your list contains other lists, a simple copy still shares the inner ones.

## Practice questions

1. After `a = [1, 2]; b = a; b.append(3)`, what is `a`?
2. After `a = [1, 2]; b = a; b = b + [3]`, what is `a`? What if the last statement were `b += [3]`?
3. Why must a backtracking solution append `path[:]` rather than `path`?
4. What does `[[0] * 2] * 3` create, and what is the correct way to build a 3 by 2 grid of zeros?
5. What is wrong with `def dfs(node, visited=set()):`?
6. What is the difference between a shallow copy and a deep copy?
7. What does `x = nums.sort()` assign to `x`?
8. What is the time cost of `path[:]`?

::: details Answers
1. `[1, 2, 3]`. Both names refer to the same list.
2. `[1, 2]` in the first case, because `b + [3]` builds a new list and only `b` is rebound. With `b += [3]` the list is extended in place, so `a` is `[1, 2, 3]`.
3. `path` is a single list that keeps being mutated. Appending it stores a reference, so all results end up showing its final state. `path[:]` stores a snapshot.
4. A list containing three references to the same inner list, so changing one row changes all of them. Use `[[0] * 2 for _ in range(3)]`.
5. The default set is created once and shared by every call that does not pass `visited`, so state leaks between separate top-level calls. Default to `None` and create the set inside.
6. A shallow copy creates a new outer container that shares the inner objects. A deep copy recursively copies the inner objects too.
7. `None`. `list.sort` sorts in place and returns `None`. Use `sorted(nums)` to get a new sorted list.
8. $O(n)$ in the length of the list.
:::

## Suggested problems

These are short problems where copying and aliasing decide whether the answer is right:

- [78. Subsets](https://leetcode.com/problems/subsets/)
- [46. Permutations](https://leetcode.com/problems/permutations/)
- [73. Set Matrix Zeroes](https://leetcode.com/problems/set-matrix-zeroes/)
- [48. Rotate Image](https://leetcode.com/problems/rotate-image/)

## Further reading

- [Python documentation: Data model, "Objects, values and types"](https://docs.python.org/3/reference/datamodel.html#objects-values-and-types)
- [Python FAQ: Why are default values shared between objects?](https://docs.python.org/3/faq/programming.html#why-are-default-values-shared-between-objects)
- [Python FAQ: How do I create a multidimensional list?](https://docs.python.org/3/faq/programming.html#how-do-i-create-a-multidimensional-list)
- [Python documentation: `copy`](https://docs.python.org/3/library/copy.html)
