---
title: "Numbers, truthiness and equality"
description: "How Python treats truth values and numbers: truthiness of 0 and empty containers, floor vs true division, rounding, and comparing floats."
---

# Numbers, truthiness and equality

Python decides whether a value counts as true with **truthiness** rules: zero, empty containers and `None` are false. This chapter covers those rules along with floor versus true division, rounding and why floats should not be compared with `==`.

## Where this fits

The [previous chapter](./references-and-copies) covered how names refer to objects. This one covers values: which values count as true, how division and rounding really behave, and when two numbers are equal. These rules look too basic to matter, and that is why they cause bugs. A memoized function that recomputes forever, a binary search that returns the wrong midpoint for negatives, an average that is off by one: each comes from a rule in this chapter.

## Truthiness

Any object can be used in `if` or `while`. Python decides whether it is "truthy" or "falsy".

**Falsy values:** `False`, `None`, `0`, `0.0`, `""`, `[]`, `()`, `{}`, `set()`, `range(0)`.

**Everything else is truthy,** including `"0"`, `" "`, `[0]`, `[[]]`, `-1` and `0.1`.

```python
falsy = [False, None, 0, 0.0, "", [], (), {}, set(), range(0)]
assert not any(falsy)

truthy = ["0", " ", [0], [[]], -1, 0.1, (None,)]
assert all(truthy)
```

This allows short idioms such as `if not stack:` for "stack is empty" and `while queue:`.

### The trap: 0 is a valid answer

`if x:` means "x is truthy". It does not mean "x exists". When 0, an empty string or an empty list is a legitimate value, a truthiness test treats it as missing.

The classic case is memoization. Here the cached value for some inputs is 0:

```python
calls = {"buggy": 0, "fixed": 0}


def zeros_buggy(n, memo):
    """Counts something whose answer is often 0. The cache check is wrong."""
    calls["buggy"] += 1
    if memo.get(n):               # BUG: a cached 0 looks like "not cached"
        return memo[n]
    result = 0 if n < 10 else 1 + zeros_buggy(n // 10, memo)
    memo[n] = result
    return result


def zeros_fixed(n, memo):
    calls["fixed"] += 1
    if n in memo:                 # membership, not truthiness
        return memo[n]
    result = 0 if n < 10 else 1 + zeros_fixed(n // 10, memo)
    memo[n] = result
    return result


memo_a, memo_b = {}, {}
for _ in range(3):
    zeros_buggy(5, memo_a)
    zeros_fixed(5, memo_b)
assert calls == {"buggy": 3, "fixed": 3}     # same number of calls here...
assert memo_a == memo_b == {5: 0}
```

Both versions return correct values, so the bug hides. The damage is in running time: in a real recursion, every subproblem whose answer is 0 gets recomputed each time it is reached, and a polynomial DP can become exponential. Three correct ways to check a cache:

```python
memo = {3: 0}
assert 3 in memo                       # 1. membership
assert memo.get(3) is not None         # 2. compare with None explicitly
assert memo.get(3, -1) != -1           # 3. a sentinel that cannot be a real answer
```

The same trap in other forms:

| Code | Intended meaning | What goes wrong |
|---|---|---|
| `if not index:` | "nothing was found" | index 0 is a valid position |
| `best = best or candidate` | "use candidate if best is unset" | replaces a legitimate `best` of 0 |
| `if node.val:` | "node has a value" | a value of 0 is skipped |
| `return left or right` | "whichever is not None" | returns `right` when `left` is 0 or `""` |

When the question is "is this `None`?", write `is None` or `is not None`.

### `and` and `or` return operands

`a or b` returns `a` if it is truthy, otherwise `b`. `a and b` returns `a` if it is falsy, otherwise `b`. Neither necessarily returns a `bool`.

```python
assert (0 or 5) == 5
assert ("" or "default") == "default"
assert ([] and 1) == []
assert (3 and 4) == 4
```

Both short-circuit: the right side is not evaluated if the left side decides the result. That makes `if i < len(a) and a[i] == x:` safe, because the index is only used when it is in range.

### `bool` is an `int`

`True == 1` and `False == 0`, so you can sum a list of booleans to count matches:

```python
nums = [3, -1, 4, -1, 5]
assert sum(x > 0 for x in nums) == 3
assert True + True == 2
```

## Division: `/` versus `//`

- `/` is **true division.** It always returns a `float`, even when the result is whole: `6 / 2` is `3.0`.
- `//` is **floor division.** It rounds **down toward negative infinity**. With two ints it returns an int.
- `%` is the matching remainder: `a == (a // b) * b + a % b`, and the result of `a % b` has the same sign as `b`.

```python
assert 7 / 2 == 3.5
assert 6 / 2 == 3.0 and isinstance(6 / 2, float)
assert 7 // 2 == 3
assert -7 // 2 == -4          # floors down, not toward zero
assert -7 % 2 == 1            # sign follows the divisor
assert 7 % -2 == -1
assert int(-7 / 2) == -3      # int() truncates toward zero
```

Two consequences:

**Indices must be ints.** `mid = (lo + hi) / 2` produces a float and `nums[mid]` raises `TypeError`. Use `//`.

**Negative numbers differ from C, Java and JavaScript.** Those languages truncate toward zero, so `-7 / 2` is `-3` there. If a problem says "truncate toward zero" (for example [150. Evaluate Reverse Polish Notation](https://leetcode.com/problems/evaluate-reverse-polish-notation/)), use `int(a / b)`, not `a // b`.

Python's `%` always landing in `[0, b)` for positive `b` is useful: `(i - 1) % n` wraps correctly to `n - 1` when `i` is 0, which is what you want for circular arrays.

```python
n = 5
assert (0 - 1) % n == 4       # wraps around; no special case needed
```

`divmod(a, b)` returns `(a // b, a % b)` in one call.

### Integers never overflow

Python ints have arbitrary precision. `2 ** 100` is exact. You do not need the `lo + (hi - lo) // 2` trick to avoid overflow, though it does no harm. When a problem asks for an answer "modulo $10^9 + 7$", apply `% MOD` as you go to keep the numbers small and fast, not to prevent overflow.

Floats are different: they are 64-bit IEEE 754 doubles and are only exact for integers up to $2^{53}$.

```python
assert 2 ** 100 == 1267650600228229401496703205376
assert float(2 ** 53) == float(2 ** 53 + 1)      # precision is gone
```

This is why `int(a / b)` can be wrong for very large ints, and why integer math (`//`, `%`, `divmod`, `math.isqrt`) is preferred whenever the inputs are ints.

## Rounding

There are four different ways to turn a float into a whole number:

| Function | Rule | 2.5 | -2.5 | 2.7 | -2.7 |
|---|---|---|---|---|---|
| `int(x)` | truncate toward zero | 2 | -2 | 2 | -2 |
| `math.floor(x)` | round down | 2 | -3 | 2 | -3 |
| `math.ceil(x)` | round up | 3 | -2 | 3 | -2 |
| `round(x)` | nearest, ties go to the **even** neighbor | 2 | -2 | 3 | -3 |

```python
import math

assert [int(2.5), int(-2.5)] == [2, -2]
assert [math.floor(2.5), math.floor(-2.5)] == [2, -3]
assert [math.ceil(2.5), math.ceil(-2.5)] == [3, -2]
assert [round(0.5), round(1.5), round(2.5), round(3.5)] == [0, 2, 2, 4]
```

`round` uses "banker's rounding": exact halves go to the nearest even number. This surprises people who expect 2.5 to round to 3. And because most decimal fractions are not exact in binary, `round(2.675, 2)` gives `2.67`, since the stored value is slightly below 2.675.

To round half up for non-negative numbers, use `math.floor(x + 0.5)`, or better, stay in integers.

### Ceiling division without floats

To compute $\lceil a / b \rceil$ for positive integers, do not write `math.ceil(a / b)`: the float division can be inexact for large values. Use one of these:

```python
def ceil_div(a, b):
    return (a + b - 1) // b       # for positive b and non-negative a


assert ceil_div(7, 2) == 4
assert ceil_div(8, 2) == 4
assert ceil_div(0, 3) == 0
assert -(-7 // 2) == 4            # the negation trick works for any sign of a
big = 10 ** 18 + 1
assert ceil_div(big, 1) == big
assert math.ceil(big / 1) != big  # the float version loses the +1
```

This shows up in problems like "how many trips of capacity `b` are needed for `a` items" ([875. Koko Eating Bananas](https://leetcode.com/problems/koko-eating-bananas/)).

## Float equality

Most decimal fractions cannot be stored exactly in binary floating point, so arithmetic leaves tiny errors.

```python
assert 0.1 + 0.2 != 0.3
assert abs((0.1 + 0.2) - 0.3) < 1e-15
assert math.isclose(0.1 + 0.2, 0.3)
```

Rules:

1. **Never compare computed floats with `==`.** Use `math.isclose(a, b)`, which by default checks relative closeness (`rel_tol=1e-09`).
2. **Near zero, give an absolute tolerance.** Relative tolerance is useless when one side is 0: `math.isclose(1e-12, 0.0)` is `False`. Use `math.isclose(x, 0.0, abs_tol=1e-9)`.
3. **Prefer integers.** Compare slopes by cross-multiplying instead of dividing. Store money as cents. Compare `a * d == b * c` instead of `a / b == c / d`.
4. **Use `fractions.Fraction` when you need exact rationals** and speed is not critical.

```python
from fractions import Fraction

assert not math.isclose(1e-12, 0.0)
assert math.isclose(1e-12, 0.0, abs_tol=1e-9)
assert Fraction(1, 10) + Fraction(2, 10) == Fraction(3, 10)


def same_slope(p, q, r):
    """Are points p, q, r on one line? Integer-only, no division."""
    (x1, y1), (x2, y2), (x3, y3) = p, q, r
    return (y2 - y1) * (x3 - x1) == (y3 - y1) * (x2 - x1)


assert same_slope((0, 0), (1, 3), (2, 6))
assert not same_slope((0, 0), (1, 3), (2, 7))
```

### Infinity and NaN

`float("inf")` and `float("-inf")` are convenient initial values for a running minimum or maximum, and they compare correctly with ints. `math.inf` is the same value.

`float("nan")` is not equal to anything, including itself. Check for it with `math.isnan`.

```python
best = float("inf")
for x in [7, 3, 9]:
    best = min(best, x)
assert best == 3

nan = float("nan")
assert nan != nan
assert math.isnan(nan)
```

## Equality and comparison details

- `==` compares values across numeric types: `1 == 1.0 == True`. As dict keys these collide: `{1: "a", 1.0: "b", True: "c"}` has one entry.
- Sequences compare **lexicographically,** element by element. This makes tuples good sort keys and heap entries: `(priority, tiebreak, item)`.
- Chained comparisons work as in math: `0 <= i < n` means `0 <= i and i < n`.
- Strings compare by code point, so all uppercase letters come before lowercase, and `"10" < "9"`. Convert to `int` before comparing numbers.

```python
assert {1: "a", 1.0: "b", True: "c"} == {1: "c"}
assert (1, "b") < (2, "a") and (1, "a") < (1, "b")
assert [1, 2] < [1, 2, 0]              # a prefix is smaller
assert "Z" < "a" and "10" < "9"
i, n = 3, 5
assert 0 <= i < n
```

## Common traps

- **`if memo.get(key):` or `if value:` when 0 is a valid value.** Use `in` or `is not None`.
- **`x or default` when `x` may legitimately be 0 or empty.**
- **`/` where an index is needed.** Use `//`.
- **Assuming `//` truncates toward zero.** `-7 // 2` is `-4`. Use `int(a / b)` when the problem wants truncation.
- **Expecting `round(2.5)` to be 3.** It is 2.
- **`math.ceil(a / b)` on large ints.** Use `(a + b - 1) // b`.
- **`==` on floats.** Use `math.isclose`, with `abs_tol` near zero.
- **`math.sqrt` for perfect-square tests on big ints.** Use `math.isqrt(n) ** 2 == n`.
- **Comparing numeric strings.** `"10" < "9"` is `True`.
- **Initializing a maximum with 0** when all values can be negative. Use `float("-inf")` or the first element.

## Explain it simply

Python treats zero and anything empty as false, so "is it false?" and "is it missing?" are different questions; when zero is a real answer, ask "is it None?" instead. Division comes in two kinds: one slash gives a decimal, two slashes round down, even for negative numbers. And decimals in a computer are slightly off, so never ask whether two computed decimals are exactly equal; ask whether they are close.

## Practice questions

1. Which of these are falsy: `0`, `"0"`, `[]`, `[0]`, `None`, `0.0`, `" "`?
2. Why is `if memo.get(n):` a bug when some answers are 0? Does it give wrong results?
3. What are `7 // 2`, `-7 // 2`, `-7 % 2` and `int(-7 / 2)`?
4. What does `round(2.5)` return? What about `round(3.5)`?
5. Write ceiling division of positive ints without floats.
6. Why is `0.1 + 0.2 == 0.3` false, and what should you write instead?
7. What does `0 or 5` evaluate to? `[] and 1`?
8. How do you test whether three integer points are collinear without division?
9. What is `float("nan") == float("nan")`?

::: details Answers
1. `0`, `[]`, `None` and `0.0` are falsy. `"0"`, `[0]` and `" "` are truthy.
2. A cached value of 0 is falsy, so the check fails and the value is recomputed. Results stay correct, but subproblems with answer 0 are never served from the cache, which can make the running time blow up. Use `if n in memo:`.
3. `3`, `-4`, `1` and `-3`.
4. `2` and `4`. Ties go to the even neighbor.
5. `(a + b - 1) // b`, or `-(-a // b)`.
6. 0.1, 0.2 and 0.3 are not exactly representable in binary floating point, so the sum differs from 0.3 by a tiny error. Use `math.isclose(0.1 + 0.2, 0.3)`.
7. `5` and `[]`. `or` and `and` return one of their operands.
8. Cross-multiply: `(y2 - y1) * (x3 - x1) == (y3 - y1) * (x2 - x1)`.
9. `False`. NaN is not equal to anything. Use `math.isnan`.
:::

## Suggested problems

- [150. Evaluate Reverse Polish Notation](https://leetcode.com/problems/evaluate-reverse-polish-notation/) (truncating division)
- [875. Koko Eating Bananas](https://leetcode.com/problems/koko-eating-bananas/) (ceiling division)
- [69. Sqrt(x)](https://leetcode.com/problems/sqrtx/) (integer math instead of floats)
- [149. Max Points on a Line](https://leetcode.com/problems/max-points-on-a-line/) (slopes without float equality)
- [7. Reverse Integer](https://leetcode.com/problems/reverse-integer/) (sign handling with `//` and `%`)

## Further reading

- [Python documentation: Truth Value Testing](https://docs.python.org/3/library/stdtypes.html#truth-value-testing)
- [Python tutorial: Floating-Point Arithmetic: Issues and Limitations](https://docs.python.org/3/tutorial/floatingpoint.html)
- [Python documentation: `round`](https://docs.python.org/3/library/functions.html#round) and [`math.isclose`](https://docs.python.org/3/library/math.html#math.isclose)
- [Python FAQ: Why does -22 // 10 return -3?](https://docs.python.org/3/faq/programming.html#why-does-22-10-return-3)
