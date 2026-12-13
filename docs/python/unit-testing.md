---
title: "Unit testing in Python"
description: "Testing in Python: plain assert, unittest and pytest, how to choose test cases, and how to test against a brute-force oracle."
---

# Unit testing in Python

A **unit test** is a small piece of code that checks one function's behavior on chosen inputs. This chapter covers plain `assert`, `unittest` and `pytest`, how to choose test cases, and how to test a fast solution against a slow brute-force one.

## Where this fits

The earlier chapters in this part explained how Python behaves. This one is about proving that your own code behaves the way you think it does. Every code sample in this book is checked by tests, and the same habit is what makes real software safe to change. A unit test is verification written down: a small piece of code that calls your function with a known input and checks the output. This chapter covers the three tools you will meet in Python, from lightest to heaviest: the `assert` statement, the `unittest` module and `pytest`. It also covers the harder skill, which is choosing what to test.

## `assert`: the 20-second test

`assert condition` does nothing if the condition is true and raises `AssertionError` if it is false. An optional message follows a comma.

```python
def clamp(x, low, high):
    """Limit x to the range [low, high]."""
    return max(low, min(x, high))


assert clamp(5, 0, 10) == 5
assert clamp(-3, 0, 10) == 0
assert clamp(99, 0, 10) == 10
assert clamp(10, 0, 10) == 10, "upper boundary should be included"
```

This is the right tool for a quick check in a script, a notebook or a shared editor: no imports, no setup, and each line documents a case.

Three things to know:

- **Use `==` for values and `is` for `None`, `True`, `False`.** Write `assert result is None`, not `assert result == None`.
- **Do not put parentheses around the condition and message together.** `assert (x == 1, "msg")` asserts a non-empty tuple, which is always true. Python warns about it, but the test can never fail.
- **Asserts are for tests and internal sanity checks, not for validating user input.** Running Python with the `-O` flag removes all `assert` statements.

For floating-point results, do not use `==` (see [Numbers, truthiness and equality](./numbers-and-truthiness)). Use `math.isclose`:

```python
import math

assert math.isclose(0.1 + 0.2, 0.3)
assert 0.1 + 0.2 != 0.3            # the reason isclose exists
```

## `unittest`: the standard library framework

`unittest` ships with Python. Tests are methods whose names start with `test` on a class that inherits from `unittest.TestCase`.

```python
import unittest


class ClampTests(unittest.TestCase):
    def test_inside_range(self):
        self.assertEqual(clamp(5, 0, 10), 5)

    def test_below_range(self):
        self.assertEqual(clamp(-3, 0, 10), 0)

    def test_above_range(self):
        self.assertEqual(clamp(99, 0, 10), 10)

    def test_boundaries_are_included(self):
        self.assertEqual(clamp(0, 0, 10), 0)
        self.assertEqual(clamp(10, 0, 10), 10)
```

In a file you would end with `if __name__ == "__main__": unittest.main()` and run `python test_clamp.py`, or run `python -m unittest` to discover every `test*.py` file. To run a test class from code, for example in a notebook:

```python
suite = unittest.defaultTestLoader.loadTestsFromTestCase(ClampTests)
result = unittest.TextTestRunner(stream=open("/dev/null", "w")).run(suite)
assert result.wasSuccessful() and result.testsRun == 4
```

The most useful assertion methods:

| Method | Checks |
|---|---|
| `assertEqual(a, b)` | `a == b` |
| `assertTrue(x)`, `assertFalse(x)` | truthiness |
| `assertIsNone(x)` | `x is None` |
| `assertIn(a, b)` | `a in b` |
| `assertAlmostEqual(a, b)` | equal to 7 decimal places (for floats) |
| `assertRaises(Error)` | the block raises that exception |
| `assertCountEqual(a, b)` | same elements, any order |

`setUp(self)` runs before every test method and is where shared fixtures go. Testing that an error is raised uses a `with` block:

```python
def safe_divide(a, b):
    if b == 0:
        raise ValueError("division by zero")
    return a / b


class DivideTests(unittest.TestCase):
    def test_raises_on_zero(self):
        with self.assertRaises(ValueError):
            safe_divide(1, 0)


suite = unittest.defaultTestLoader.loadTestsFromTestCase(DivideTests)
assert unittest.TextTestRunner(stream=open("/dev/null", "w")).run(suite).wasSuccessful()
```

## `pytest`: what most teams use

`pytest` is a third-party package (`pip install pytest`). Tests are plain functions named `test_*` in files named `test_*.py`, and they use plain `assert`. When an assert fails, pytest shows the values on both sides.

```python
# test_clamp.py
def test_inside_range():
    assert clamp(5, 0, 10) == 5


def test_below_and_above():
    assert clamp(-3, 0, 10) == 0
    assert clamp(99, 0, 10) == 10
```

Run it with `pytest` in the project directory, `pytest test_clamp.py` for one file, or `pytest -k below` for tests whose names contain "below". Useful flags: `-x` stops at the first failure, `-q` is quieter, `-v` lists every test.

Three pytest features cover most needs.

**Parametrize** runs one test over a table of cases:

```python
import pytest


@pytest.mark.parametrize(
    "x, low, high, expected",
    [
        (5, 0, 10, 5),
        (-3, 0, 10, 0),
        (99, 0, 10, 10),
        (0, 0, 10, 0),
        (10, 0, 10, 10),
    ],
)
def test_clamp_table(x, low, high, expected):
    assert clamp(x, low, high) == expected
```

**`pytest.raises`** checks for exceptions, and **`pytest.approx`** compares floats:

```python
def test_divide_raises():
    with pytest.raises(ValueError, match="division by zero"):
        safe_divide(1, 0)


def test_divide_float():
    assert safe_divide(1, 3) == pytest.approx(0.3333333333)
    assert 0.1 + 0.2 == pytest.approx(0.3)
```

**Fixtures** provide shared setup. A test asks for a fixture by naming it as a parameter:

```python
@pytest.fixture
def sample_scores():
    return {"alice": 90, "bob": 72}


def test_top_scorer(sample_scores):
    assert max(sample_scores, key=sample_scores.get) == "alice"
```

### Which one to use

| Situation | Use |
|---|---|
| Quick check in a script or shared editor, no test runner | plain `assert` lines |
| The codebase already uses one framework | that framework |
| New project, your choice | `pytest` |
| Cannot install packages | `unittest` |

## Choosing test cases

The tools are the easy part. The skill is picking a small set of cases that would catch real bugs. Go through these categories every time:

1. **A normal case.** The example you worked by hand.
2. **Empty and minimal input.** Empty list, empty string, zero, a single element.
3. **Boundaries.** The first and last index, a value exactly at a limit, `k` equal to 0, 1 and `n`.
4. **Duplicates and ties.** All elements equal, two equal best answers.
5. **Special values.** Negative numbers, zero, very large numbers, already-sorted and reverse-sorted input.
6. **No valid answer.** What the function returns when nothing matches.
7. **Invalid input,** if the problem says to handle it.

Each test should check one behavior and have a name that says which. `test_empty_list_returns_zero` is a good name. `test_1` is not.

### Worked example

Function: return the length of the longest run of equal adjacent values.

```python
def longest_run(values):
    if not values:
        return 0
    best = current = 1
    for prev, cur in zip(values, values[1:]):
        if cur == prev:
            current += 1
            best = max(best, current)
        else:
            current = 1
    return best


def test_longest_run():
    assert longest_run([1, 1, 2, 2, 2, 3]) == 3     # normal
    assert longest_run([]) == 0                     # empty
    assert longest_run([7]) == 1                    # single element
    assert longest_run([4, 4, 4, 4]) == 4           # all equal
    assert longest_run([1, 2, 3]) == 1              # no repeats
    assert longest_run([5, 5, 1, 2]) == 2           # run at the start
    assert longest_run([1, 2, 5, 5]) == 2           # run at the end
    assert longest_run("aabbbb") == 4               # works on strings too
```

The "run at the end" case is there because a common bug is to update `best` only when a run ends, which misses a run that reaches the end of the input.

## Testing against a brute-force oracle

When you have a slow, obviously correct solution and a fast, clever one, compare them on many small random inputs. This is sometimes called a differential test or stress test.

```python
import random


def max_subarray_brute(nums):
    """O(n^2): try every non-empty subarray."""
    best = nums[0]
    for i in range(len(nums)):
        total = 0
        for j in range(i, len(nums)):
            total += nums[j]
            best = max(best, total)
    return best


def max_subarray_fast(nums):
    """Kadane's algorithm, O(n)."""
    best = current = nums[0]
    for x in nums[1:]:
        current = max(x, current + x)   # extend the run or start fresh at x
        best = max(best, current)
    return best


def test_fast_matches_brute():
    rng = random.Random(42)             # fixed seed: failures are reproducible
    for _ in range(500):
        nums = [rng.randint(-5, 5) for _ in range(rng.randint(1, 8))]
        assert max_subarray_fast(nums) == max_subarray_brute(nums), nums
```

Why it works well:

- **Small inputs find bugs fastest.** Most bugs show up on inputs of length 0 to 8, and a small failing case is easy to debug.
- **Small value ranges force duplicates, zeros and negatives** to appear often.
- **A fixed seed** makes a failure repeatable.
- **The failing input goes in the assert message,** so you see it immediately.

## What makes a test good

- **Deterministic.** Same result every run. Seed random generators, and avoid depending on the current time or network.
- **Independent.** Tests do not depend on each other or on run order.
- **Fast.** Unit tests should run in milliseconds so you run them constantly.
- **Tests behavior, not implementation.** Check what the function returns, not how it does it, so you can rewrite the inside without rewriting the tests.
- **Expected values come from somewhere independent.** Computed by hand, or by a brute force. Never copied from the output of the code under test.

## Common traps

- **`assert (condition, "message")`.** Always true. Remove the parentheses.
- **Comparing floats with `==`.** Use `math.isclose`, `pytest.approx` or `assertAlmostEqual`.
- **Tests that cannot fail.** If a test has never failed, break the code on purpose once and check that the test notices.
- **Only testing the happy path.** Bugs live at the boundaries.
- **Mutating shared test data.** If a function modifies its input in place and two tests share the same list, the second test sees changed data. Build fresh input in each test.
- **Comparing order when order does not matter.** Compare `sorted(result)` or sets when the function may return items in any order.
- **A `unittest` method not starting with `test`.** It is silently never run.
- **Catching the exception yourself.** A `try/except` that swallows the error makes the test pass when it should fail. Use `assertRaises` or `pytest.raises`.

## Explain it simply

A test is a small program that calls your code with an input you chose and checks that the output is what you worked out by hand. One test proves little. A handful that cover the normal case, the empty case, the boundaries and the weird values catches most bugs. When you have a slow but obviously correct version and a fast clever one, run both on lots of small random inputs and make sure they always agree.

## Practice questions

1. What does `assert x == 3, "x should be 3"` do when `x` is 4?
2. Why does `assert (x == 3, "x should be 3")` never fail?
3. How do you check that a function raises `ValueError` in `unittest`? In `pytest`?
4. List five categories of test cases to consider for any function.
5. Why use a fixed seed in a randomized test?
6. Why keep inputs small in a randomized comparison against a brute force?
7. What does `@pytest.mark.parametrize` do?
8. Where should the expected values in a test come from?

::: details Answers
1. It raises `AssertionError: x should be 3`.
2. The parentheses create a two-element tuple, and a non-empty tuple is truthy, so the assert always passes.
3. `with self.assertRaises(ValueError): ...` in `unittest`, and `with pytest.raises(ValueError): ...` in `pytest`.
4. Any five of: normal case, empty or minimal input, boundaries, duplicates and ties, special values such as negatives and zero, no valid answer, invalid input.
5. So that a failure can be reproduced exactly and debugged.
6. Bugs usually appear on small inputs, the brute force stays fast, and a small failing case is easy to trace by hand.
7. It runs the same test function once for each row in a table of arguments, reporting each row as a separate test.
8. From an independent source: worked out by hand, or produced by a simpler trusted implementation. Not copied from the function being tested.
:::

## Further reading

- [Python documentation: `unittest`](https://docs.python.org/3/library/unittest.html)
- [Python documentation: the `assert` statement](https://docs.python.org/3/reference/simple_stmts.html#the-assert-statement)
- [pytest documentation](https://docs.pytest.org/en/stable/), especially "How to parametrize fixtures and test functions" and "How to use fixtures".
