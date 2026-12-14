---
title: "Bit manipulation and bitmasks"
description: "Binary from the ground up: the bit operators and why the classic tricks work, XOR, counting bits, Python's unbounded integers, and integers as sets."
seoTitle: "Bit manipulation and bitmasks (with LeetCode examples)"
---

# Bit manipulation and bitmasks

**Bit manipulation** works directly on the binary digits of integers with operators such as AND, OR, XOR and shifts. A **bitmask** uses the bits of one integer as a set of small numbers, so set operations become single machine instructions.

## Where this fits

Every integer is stored as a row of bits, and the processor can combine two such rows in a single step. That gives you two things. The first is a small family of problems that are about bits directly (count the ones, find the number that appears once). The second, and the more useful, is the **bitmask**: one integer used as a compact set of small numbers. Bitmasks make a [backtracking](./backtracking) search fast, they are what [branch and bound](./branch-and-bound) computes its ceilings on, and they are the state in the "bitmask DP" pattern from [Dynamic programming](./dynamic-programming).

The budget table in [Optimizing unfamiliar code](./optimizing-code) is the cue: when $n$ is at most about 20, the intended solution often enumerates subsets, and a subset of 20 items is a 20-bit integer.

## Binary in two minutes

A binary number is a sum of powers of two. Bit positions are numbered from the right, starting at 0. Bit $i$ is worth $2^i$.

$$13 = 8 + 4 + 0 + 1 = 1101_2$$

```python
x = 0b1101                      # a binary literal
assert x == 13
assert bin(13) == "0b1101"      # int -> binary string
assert format(13, "08b") == "00001101"   # padded to 8 digits, no prefix
assert int("1101", 2) == 13     # binary string -> int
assert (13).bit_length() == 4   # bits needed, ignoring leading zeros
```

The rightmost bit (bit 0) is the **least significant bit**. It is 1 exactly when the number is odd.

## The six operators

| Operator | Name | Result bit is 1 when | `5 op 3` (0101, 0011) |
|---|---|---|---|
| `a & b` | AND | both bits are 1 | `0001` = 1 |
| `a \| b` | OR | at least one bit is 1 | `0111` = 7 |
| `a ^ b` | XOR | the bits differ | `0110` = 6 |
| `~a` | NOT | the bit is 0 | `~5` = -6 (explained below) |
| `a << k` | left shift | moves bits left by `k`, filling with zeros | `5 << 1` = 10 |
| `a >> k` | right shift | moves bits right by `k`, dropping the low bits | `5 >> 1` = 2 |

```python
assert 5 & 3 == 1
assert 5 | 3 == 7
assert 5 ^ 3 == 6
assert 5 << 1 == 10 and 5 >> 1 == 2
assert 1 << 4 == 16             # 1 << k is 2 to the power k
assert 13 >> 2 == 13 // 4       # x >> k is floor division by 2 to the power k
```

`^` is XOR, not exponentiation. Powers are `**` in Python.

## Working with a single bit

Almost every bit problem is built from four idioms. Each one uses `1 << i`, the number with only bit `i` set.

| Goal | Expression | Why it works |
|---|---|---|
| Test bit `i` | `(x >> i) & 1` or `x & (1 << i) != 0` | AND keeps only that bit |
| Set bit `i` | `x \| (1 << i)` | OR with 1 forces a 1 |
| Clear bit `i` | `x & ~(1 << i)` | AND with 0 forces a 0 |
| Toggle bit `i` | `x ^ (1 << i)` | XOR with 1 flips |

```python
x = 0b1010
assert (x >> 1) & 1 == 1 and (x >> 0) & 1 == 0     # test
assert x | (1 << 0) == 0b1011                      # set bit 0
assert x & ~(1 << 1) == 0b1000                     # clear bit 1
assert x ^ (1 << 3) == 0b0010                      # toggle bit 3
```

`a & ~b` as a whole is worth naming: **AND NOT** keeps the bits of `a` that are not in `b`. It is "subtract these bits".

### Two tricks with the lowest set bit

Subtracting 1 from a number flips its lowest 1 to 0 and turns every 0 below it into 1. Everything above stays the same:

```text
x      = 1011000
x - 1  = 1010111
```

Two idioms follow from that.

- `x & (x - 1)` **clears the lowest set bit**. The bits above the lowest 1 are equal in `x` and `x - 1`, so AND keeps them. At the lowest 1 and below it, the two numbers are opposite everywhere, so AND gives 0.
- `x & -x` **isolates the lowest set bit** (it keeps that one bit and nothing else). Negation in two's complement is "flip every bit, then add 1" (see below). Flipping makes every bit differ from `x`. Adding 1 then ripples through the low 1s (which were `x`'s trailing zeros) and stops at the position of `x`'s lowest 1, setting it. So `-x` agrees with `x` at that one position and differs at every position above it, and is 0 below it.

```python
x = 0b1011000
assert x & (x - 1) == 0b1010000
assert x & -x == 0b0001000


def is_power_of_two(x):
    return x > 0 and x & (x - 1) == 0      # exactly one bit set


assert [n for n in range(1, 20) if is_power_of_two(n)] == [1, 2, 4, 8, 16]
```

The `x & -x` trick drives the Fenwick tree; see [Segment trees, Fenwick trees and sparse tables](./segment-and-fenwick-trees#fenwick-trees).

## Counting set bits

[191. Number of 1 Bits](https://leetcode.com/problems/number-of-1-bits/) asks how many bits of a number are 1. This count is called the **population count** or **Hamming weight**.

The simple way looks at every bit. The better way uses `x & (x - 1)`, which removes one set bit per step, so the loop runs once per 1 bit instead of once per bit.

```python
def count_bits_simple(x):
    count = 0
    while x:
        count += x & 1          # is the lowest bit set?
        x >>= 1                 # drop it
    return count


def count_bits_fast(x):
    count = 0
    while x:
        x &= x - 1              # clear the lowest set bit
        count += 1
    return count


for value in (0, 1, 0b1011, 255, 2**31 - 1):
    assert count_bits_simple(value) == count_bits_fast(value) == value.bit_count() == bin(value).count("1")
```

In real Python code use `x.bit_count()` (Python 3.10 and later) or `bin(x).count("1")`. Know the loop for interviews, because "do it without the built-in" is the usual follow-up.

[338. Counting Bits](https://leetcode.com/problems/counting-bits/) wants the count for every number from 0 to $n$. Calling the loop for each number costs $O(n \log n)$. A one-line recurrence does it in $O(n)$: a number has the same bits as itself shifted right by one, plus its lowest bit.

```python
def counting_bits(n):
    bits = [0] * (n + 1)
    for i in range(1, n + 1):
        bits[i] = bits[i >> 1] + (i & 1)
    return bits


assert counting_bits(5) == [0, 1, 1, 2, 1, 2]
```

That is a first taste of [dynamic programming](./dynamic-programming): each answer is built from an earlier one.

## XOR

XOR has three properties that solve a whole class of problems:

- `a ^ a == 0`: a value cancels itself.
- `a ^ 0 == a`: zero changes nothing.
- Order does not matter: `a ^ b ^ c` is the same in any order.

Why they hold: XOR works on each bit position independently, and on one bit it is addition modulo 2 (1 + 1 = 0 with the carry thrown away). Addition modulo 2 can be reordered freely, adding 0 changes nothing, and adding a bit to itself gives 0.

So if you XOR a whole list together, every value that appears an even number of times disappears.

```python
def single_number(nums):
    """Every value appears twice except one. Find it in O(1) extra space."""
    result = 0
    for x in nums:
        result ^= x
    return result


assert single_number([4, 1, 2, 1, 2]) == 4


def missing_number(nums):
    """nums holds n distinct values from 0..n. Which one is missing?"""
    result = len(nums)
    for i, x in enumerate(nums):
        result ^= i ^ x          # every index and every value; pairs cancel
    return result


assert missing_number([3, 0, 1]) == 2
```

Those are [136. Single Number](https://leetcode.com/problems/single-number/) and [268. Missing Number](https://leetcode.com/problems/missing-number/). Both run in $O(n)$ time and $O(1)$ space.

## How Python integers differ from fixed-width integers

Most languages store an `int` in 32 or 64 bits. Negative numbers use **two's complement**: to negate, flip every bit and add 1. In 8 bits, 5 is `00000101` and -5 is `11111011`. The top bit acts as the sign.

Python integers have **no fixed width**. They grow as needed and never overflow. A negative number behaves as if it had infinitely many 1 bits on the left. Consequences:

- `~x` equals `-x - 1` for every integer. `~5` is `-6`, not a large positive number.
- `-1 >> 100` is still `-1`. Right-shifting a negative number never reaches 0, so a `while x:` loop that shifts a negative number runs forever.
- There is no unsigned right shift.

When a problem is defined on 32-bit integers, cut the value down to 32 bits yourself with a mask:

```python
MASK32 = 0xFFFFFFFF                    # thirty-two 1 bits

assert ~5 == -6
assert -1 >> 100 == -1
assert -5 & 0xFF == 0b11111011         # the 8-bit two's complement pattern of -5
assert -1 & MASK32 == 2**32 - 1


def to_signed32(x):
    """Read the low 32 bits of x as a signed 32-bit value."""
    x &= MASK32
    return x - (1 << 32) if x & (1 << 31) else x


assert to_signed32(0xFFFFFFFF) == -1
assert to_signed32(7) == 7
```

[371. Sum of Two Integers](https://leetcode.com/problems/sum-of-two-integers/) (add without `+`) shows why this matters. Think of adding two bits by hand: the sum bit is 1 when exactly one input is 1 (that is XOR), and a carry goes to the next position when both are 1 (that is AND, shifted left by one). So `a + b` equals `(a ^ b) + ((a & b) << 1)`. That is a new addition, but each round pushes the carries at least one position left, so within 32 bits the carry term reaches 0 after at most 32 rounds. In Python the loop only terminates for negative inputs if you mask to 32 bits on every step.

```python
def add_without_plus(a, b):
    a &= MASK32
    b &= MASK32
    while b:
        carry = (a & b) << 1           # positions that produce a carry
        a = (a ^ b) & MASK32           # sum without the carries
        b = carry & MASK32
    return to_signed32(a)


for a, b in [(1, 2), (-1, 1), (-5, -7), (100, -30), (2**31 - 1, -(2**31))]:
    assert add_without_plus(a, b) == a + b
```

[190. Reverse Bits](https://leetcode.com/problems/reverse-bits/) is another fixed-width problem. Process exactly 32 bits, not "until the number is 0", so leading zeros are reversed too:

```python
def reverse_bits(n):
    result = 0
    for _ in range(32):
        result = (result << 1) | (n & 1)   # push n's lowest bit onto result
        n >>= 1
    return result


assert reverse_bits(0b1011) == 0b1101 << 28
```

## Bitmasks: an integer as a set

If the things you care about can be numbered 0 to $n - 1$, with $n$ small, then a set of them fits in one integer: bit $i$ is 1 when item $i$ is in the set. Lowercase letters are the classic case (`a` is 0, `z` is 25).

```python
def letter_mask(word):
    mask = 0
    for ch in word:
        mask |= 1 << (ord(ch) - ord("a"))
    return mask


ace, bed = letter_mask("ace"), letter_mask("bed")
assert ace == 0b10101 and bed == 0b11010
assert ace & bed == 0b10000            # shared letters: just "e"
assert ace | bed == 0b11111            # union: a, b, c, d, e
assert ace & ~bed == 0b00101           # in ace but not in bed: a, c
```

<!--FIG:bits-ace-->
<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 362 220" width="362" role="img" aria-label="Letter masks for ace and bed and the results of AND, OR and AND NOT">
<defs><marker id="arrbit1" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
<g fill="none" stroke="currentColor" stroke-width="1.5">
<rect x="112" y="28" width="30" height="30"/>
<rect x="142" y="28" width="30" height="30"/>
<rect x="172" y="28" width="30" height="30"/>
<rect x="202" y="28" width="30" height="30"/>
<rect x="232" y="28" width="30" height="30"/>
<rect x="262" y="28" width="30" height="30"/>
<rect x="292" y="28" width="30" height="30"/>
<rect x="322" y="28" width="30" height="30"/>
<rect x="112" y="66" width="30" height="30"/>
<rect x="142" y="66" width="30" height="30"/>
<rect x="172" y="66" width="30" height="30"/>
<rect x="202" y="66" width="30" height="30"/>
<rect x="232" y="66" width="30" height="30"/>
<rect x="262" y="66" width="30" height="30"/>
<rect x="292" y="66" width="30" height="30"/>
<rect x="322" y="66" width="30" height="30"/>
<rect x="112" y="104" width="30" height="30"/>
<rect x="142" y="104" width="30" height="30"/>
<rect x="172" y="104" width="30" height="30"/>
<rect x="202" y="104" width="30" height="30"/>
<rect x="232" y="104" width="30" height="30"/>
<rect x="262" y="104" width="30" height="30"/>
<rect x="292" y="104" width="30" height="30"/>
<rect x="322" y="104" width="30" height="30"/>
<rect x="112" y="142" width="30" height="30"/>
<rect x="142" y="142" width="30" height="30"/>
<rect x="172" y="142" width="30" height="30"/>
<rect x="202" y="142" width="30" height="30"/>
<rect x="232" y="142" width="30" height="30"/>
<rect x="262" y="142" width="30" height="30"/>
<rect x="292" y="142" width="30" height="30"/>
<rect x="322" y="142" width="30" height="30"/>
<rect x="112" y="180" width="30" height="30"/>
<rect x="142" y="180" width="30" height="30"/>
<rect x="172" y="180" width="30" height="30"/>
<rect x="202" y="180" width="30" height="30"/>
<rect x="232" y="180" width="30" height="30"/>
<rect x="262" y="180" width="30" height="30"/>
<rect x="292" y="180" width="30" height="30"/>
<rect x="322" y="180" width="30" height="30"/>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle">
<text x="104" y="47.5" text-anchor="end">&quot;ace&quot;</text>
<text x="127.0" y="47.5">0</text>
<text x="157.0" y="47.5">0</text>
<text x="187.0" y="47.5">0</text>
<text x="217.0" y="47.5">1</text>
<text x="247.0" y="47.5">0</text>
<text x="277.0" y="47.5">1</text>
<text x="307.0" y="47.5">0</text>
<text x="337.0" y="47.5">1</text>
<text x="104" y="85.5" text-anchor="end">&quot;bed&quot;</text>
<text x="127.0" y="85.5">0</text>
<text x="157.0" y="85.5">0</text>
<text x="187.0" y="85.5">0</text>
<text x="217.0" y="85.5">1</text>
<text x="247.0" y="85.5">1</text>
<text x="277.0" y="85.5">0</text>
<text x="307.0" y="85.5">1</text>
<text x="337.0" y="85.5">0</text>
<text x="104" y="123.5" text-anchor="end">ace &amp; bed</text>
<text x="127.0" y="123.5">0</text>
<text x="157.0" y="123.5">0</text>
<text x="187.0" y="123.5">0</text>
<text x="217.0" y="123.5">1</text>
<text x="247.0" y="123.5">0</text>
<text x="277.0" y="123.5">0</text>
<text x="307.0" y="123.5">0</text>
<text x="337.0" y="123.5">0</text>
<text x="104" y="161.6" text-anchor="end">ace | bed</text>
<text x="127.0" y="161.6">0</text>
<text x="157.0" y="161.6">0</text>
<text x="187.0" y="161.6">0</text>
<text x="217.0" y="161.6">1</text>
<text x="247.0" y="161.6">1</text>
<text x="277.0" y="161.6">1</text>
<text x="307.0" y="161.6">1</text>
<text x="337.0" y="161.6">1</text>
<text x="104" y="199.6" text-anchor="end">ace &amp; ~bed</text>
<text x="127.0" y="199.6">0</text>
<text x="157.0" y="199.6">0</text>
<text x="187.0" y="199.6">0</text>
<text x="217.0" y="199.6">0</text>
<text x="247.0" y="199.6">0</text>
<text x="277.0" y="199.6">1</text>
<text x="307.0" y="199.6">0</text>
<text x="337.0" y="199.6">1</text>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" opacity="0.8">
<text x="127.0" y="20">h</text>
<text x="157.0" y="20">g</text>
<text x="187.0" y="20">f</text>
<text x="217.0" y="20">e</text>
<text x="247.0" y="20">d</text>
<text x="277.0" y="20">c</text>
<text x="307.0" y="20">b</text>
<text x="337.0" y="20">a</text>
</g>
</svg>
</div>
<figcaption>Each column is one letter. AND keeps the shared letter <code>e</code>, OR merges the two sets, and AND NOT removes <code>bed</code>'s letters from <code>ace</code>.</figcaption>
</figure>
<!--/FIG-->

Every set operation has a bit operation:

| Set operation | With a mask | Cost |
|---|---|---|
| Empty set | `0` | |
| Set of all $n$ items | `(1 << n) - 1` | |
| Add item `i` | `s \| (1 << i)` | $O(1)$ |
| Remove item `i` | `s & ~(1 << i)` | $O(1)$ |
| Is `i` in the set? | `s >> i & 1` | $O(1)$ |
| Union | `a \| b` | $O(1)$ |
| Intersection | `a & b` | $O(1)$ |
| Difference (in `a`, not in `b`) | `a & ~b` | $O(1)$ |
| Do they overlap? | `a & b != 0` | $O(1)$ |
| Is `a` a subset of `b`? | `a & b == a` | $O(1)$ |
| Size | `s.bit_count()` | $O(1)$ for machine-sized values |

Compared with a Python `set`, a mask is smaller, hashable (so it can be a dict key or a `functools.cache` argument), immutable (so it needs no undo step in backtracking), and its operations are single machine instructions when the mask fits in 64 bits. The limit is the size of the universe: masks work when items map to small indices.

### Walking the bits of a mask

```python
def items_of(mask):
    """Indices of the set bits, lowest first."""
    items = []
    while mask:
        low = mask & -mask                     # isolate the lowest set bit
        items.append(low.bit_length() - 1)     # its index
        mask ^= low                            # remove it
    return items


assert items_of(0b101001) == [0, 3, 5]
```

### Every subset is a number

The integers from 0 to $2^n - 1$ are exactly the $2^n$ subsets of $n$ items. That gives a third way to write [78. Subsets](https://leetcode.com/problems/subsets/), with no recursion at all:

```python
def subsets_by_mask(nums):
    n = len(nums)
    return [[nums[i] for i in range(n) if mask >> i & 1] for mask in range(1 << n)]


assert subsets_by_mask([1, 2, 3]) == [[], [1], [2], [1, 2], [3], [1, 3], [2, 3], [1, 2, 3]]
```

Time is $O(n \cdot 2^n)$, the same as backtracking. The loop over `range(1 << n)` is also the outer loop of every bitmask DP.

### Every subset of a subset

To enumerate only the subsets of a given mask, step downward with `sub = (sub - 1) & mask`. Subtracting 1 moves to the next smaller number, and the AND throws away any bits outside the mask.

```python
def submasks(mask):
    result = []
    sub = mask
    while True:
        result.append(sub)
        if sub == 0:
            break
        sub = (sub - 1) & mask
    return result


assert submasks(0b101) == [0b101, 0b100, 0b001, 0b000]
```

Doing this for every mask of $n$ bits costs $O(3^n)$ in total, not $O(4^n)$, because each item is in one of three states: outside the mask, in the mask but not the submask, or in both.

## Complexity

Bit operations on values that fit in a machine word are $O(1)$. Python integers can be arbitrarily long, and operations on a $b$-bit integer cost $O(b / 64)$, which only matters for masks with thousands of bits. Enumerating all masks of $n$ items is $O(2^n)$, so the technique is for $n$ up to about 20 to 25.

## Common traps

**Operator precedence.** Three rules cover Python:

- Arithmetic binds tighter than shifts: `1 << n - 1` is `1 << (n - 1)`, not `(1 << n) - 1`.
- Shifts bind tighter than `&`, which binds tighter than `^`, which binds tighter than `|`.
- All of those bind tighter than comparisons, so `x & 1 == 0` means `(x & 1) == 0` in Python. **This is the opposite of C, C++, Java and JavaScript**, where `==` binds tighter than `&` and the same text means `x & (1 == 0)`. If you move between languages, always parenthesize.

The Python-specific accident is using `&` where you meant `and`. Because `&` binds tighter than the comparisons around it, the expression is regrouped:

```python
n = 3
assert 1 << n - 1 == 4            # 1 << (n - 1)
assert (1 << n) - 1 == 7          # the low n bits set

x = 6
assert (x & 1 == 0) is True       # Python: (x & 1) == 0, so "x is even"

a, b = 5, 3
assert (a > 0 and b > 0) is True
assert (a > 0 & b > 0) is False   # parsed as a > (0 & b) > 0, that is 5 > 0 > 0
```

When in doubt, add parentheses. They cost nothing.

- **`^` for powers.** `2 ^ 10` is 8. Use `2 ** 10` or `1 << 10`.
- **`~x` on Python integers** gives `-x - 1`. To flip the low $n$ bits only, use `x ^ ((1 << n) - 1)`.
- **Looping until a negative number becomes 0.** It never does under `>>`. Mask to a fixed width first.
- **Off-by-one in masks.** The mask with the low $n$ bits set is `(1 << n) - 1`, not `1 << n`.
- **Testing a bit with `== 1`.** `x & (1 << i)` is either 0 or `1 << i`, not 0 or 1. Compare with `!= 0`, or shift first: `x >> i & 1`.
- **Using a mask when the universe is large.** A mask over 10,000 items works in Python but loses the $O(1)$ advantage. Use a `set`.

## Explain it simply

Picture a row of light switches on a wall. A number is just one particular pattern of on and off. The bit operators are ways to combine two rows of switches, position by position: AND leaves a light on only where both rows had it on, OR where either did, and XOR where exactly one did. Shifting slides the whole pattern left or right.

The useful trick is to let each switch stand for something. If switch 0 means "apple", switch 1 "bread" and switch 2 "milk", then one row of switches is a shopping list, and comparing two lists (what do we both need? what do I need that you do not?) is a single flick of all the switches at once instead of reading through both lists item by item. That is a bitmask: a small set packed into one number, so that set operations become single arithmetic steps.

## Practice questions

1. What are `6 & 3`, `6 | 3`, `6 ^ 3` and `6 >> 1`?
2. Write the expressions that test, set, clear and toggle bit `i` of `x`.
3. What does `x & (x - 1)` do, and how does it test for a power of two?
4. Why does XOR-ing all elements find the one value that appears once when the others appear twice?
5. What is `~0` in Python, and why?
6. What does `1 << n - 1` compute, and how does Python parse `x & 1 == 0` compared with C or Java?
7. Two words are stored as letter masks `a` and `b`. How do you check that they share no letter? How do you get the number of distinct letters in both together?
8. How many subsets does a 16-item set have, and how would you loop over all of them without recursion?
9. What does `a & ~b` compute when `a` and `b` are sets stored as masks?
10. Why is the loop `while x: x >>= 1` dangerous in Python?

::: details Answers
1. `6` is `110` and `3` is `011`. AND is `010` = 2, OR is `111` = 7, XOR is `101` = 5, and `6 >> 1` is 3.
2. Test: `x >> i & 1`. Set: `x | (1 << i)`. Clear: `x & ~(1 << i)`. Toggle: `x ^ (1 << i)`.
3. It clears the lowest set bit. A power of two has exactly one set bit, so `x > 0 and x & (x - 1) == 0`.
4. XOR is order-independent, `a ^ a == 0` and `a ^ 0 == a`, so every pair cancels and only the unpaired value remains.
5. `-1`. Python integers behave like infinitely wide two's complement, and `~x` is always `-x - 1`.
6. `1 << (n - 1)`, because arithmetic binds tighter than shifts. Python parses `x & 1 == 0` as `(x & 1) == 0`. C and Java parse it as `x & (1 == 0)`, which is why parenthesizing is the safe habit.
7. `a & b == 0`. `(a | b).bit_count()`.
8. $2^{16} = 65{,}536$. `for mask in range(1 << 16)`, testing membership of item `i` with `mask >> i & 1`.
9. Set difference: the items in `a` that are not in `b`.
10. If `x` is negative it never becomes 0, because right shift keeps filling with the sign. Mask to a fixed width first.
:::

## Suggested problems

- [191. Number of 1 Bits](https://leetcode.com/problems/number-of-1-bits/)
- [338. Counting Bits](https://leetcode.com/problems/counting-bits/)
- [136. Single Number](https://leetcode.com/problems/single-number/)
- [268. Missing Number](https://leetcode.com/problems/missing-number/)
- [190. Reverse Bits](https://leetcode.com/problems/reverse-bits/)
- [371. Sum of Two Integers](https://leetcode.com/problems/sum-of-two-integers/)
- [78. Subsets](https://leetcode.com/problems/subsets/) (solve it with a mask loop)
- [1239. Maximum Length of a Concatenated String with Unique Characters](https://leetcode.com/problems/maximum-length-of-a-concatenated-string-with-unique-characters/) (letters as a mask; worked in [Branch and bound and pruning](./branch-and-bound))

## Further reading

- [Tech Interview Handbook: Binary](https://www.techinterviewhandbook.org/algorithms/binary/) by Yangshun Tay (MIT license). Techniques and corner cases for bit problems.
- [CP-Algorithms: Bit manipulation](https://cp-algorithms.com/algebra/bit-manipulation.html) and [Enumerating submasks of a bitmask](https://cp-algorithms.com/algebra/all-submasks.html), including the $O(3^n)$ argument.
- [Python documentation: Bitwise operations on integer types](https://docs.python.org/3/library/stdtypes.html#bitwise-operations-on-integer-types) and [operator precedence](https://docs.python.org/3/reference/expressions.html#operator-precedence).
- [Sean Eron Anderson, Bit Twiddling Hacks](https://graphics.stanford.edu/~seander/bithacks.html). A large public-domain collection of bit tricks.
