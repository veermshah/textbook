---
title: "Big-O and complexity analysis"
description: "How to measure the cost of code: growth rates, what Big-O means, reading complexity off loops and recursion, amortized cost, and space."
---

# Big-O and complexity analysis

## Where this fits

Two programs can both be correct and still differ by a factor of a million in how long they take. Complexity analysis is the tool for predicting that difference before running anything, and for explaining it afterwards. It comes first among the data structure and algorithm chapters because every later one uses it: a data structure is worth learning only because some operation on it is cheaper than the obvious alternative, and "cheaper" needs a unit. The next chapter, [Optimizing unfamiliar code](./optimizing-code), turns the unit into a practical budget.

The plan: decide what to count, see why only the growth rate matters, learn to read the growth rate off code, then deal with the cases where one number is not enough (best, worst, average, amortized) and with memory.

## What we count

Wall-clock time is a bad measure of an algorithm. It depends on the machine, the language and what else is running. Instead we count **basic steps** (a comparison, an addition, reading one list slot) as a function of the **input size** $n$.

Here is a function instrumented to count its own steps:

```python
def contains(nums, target):
    """Linear search. Returns (found, number_of_comparisons)."""
    steps = 0
    for x in nums:
        steps += 1
        if x == target:
            return True, steps
    return False, steps


assert contains([4, 8, 15, 16], 4) == (True, 1)     # lucky: first slot
assert contains([4, 8, 15, 16], 99) == (False, 4)   # unlucky: every slot
```

The number of steps depends on $n$ and on luck. When the target is missing we do exactly $n$ comparisons. Now a second function, which checks whether any two elements are equal by comparing all pairs:

```python
def has_duplicate_pairs(nums):
    """Compares every pair. Returns (answer, number_of_comparisons)."""
    steps = 0
    n = len(nums)
    for i in range(n):
        for j in range(i + 1, n):
            steps += 1
            if nums[i] == nums[j]:
                return True, steps
    return False, steps


for n in (10, 100, 1000):
    _, steps = has_duplicate_pairs(list(range(n)))   # no duplicates: worst case
    assert steps == n * (n - 1) // 2
```

With no duplicates the count is $n(n-1)/2$: 45 steps for 10 elements, 4,950 for 100 and 499,500 for 1,000. Multiplying the input by 10 multiplied the work by about 100. For linear search, multiplying the input by 10 multiplies the work by 10. That difference, how the cost **scales**, is what complexity analysis is about.

## Growth rates

For large $n$, the exact step count matters much less than the shape of the function. Compare $n(n-1)/2 = 0.5n^2 - 0.5n$ with $n^2$. At $n = 1000$ they are 499,500 and 1,000,000: a factor of two apart, and the factor stays two forever. Compare either with $100n$, which is 100,000 at $n = 1000$ and falls further behind every time $n$ grows. So we keep the fastest-growing term and drop its constant:

$$
0.5n^2 - 0.5n \;\longrightarrow\; n^2
$$

The common growth rates, from best to worst:

| Name | Big-O | Typical source |
|---|---|---|
| Constant | $O(1)$ | Index a list, hash lookup |
| Logarithmic | $O(\log n)$ | Halving: binary search |
| Linear | $O(n)$ | One pass |
| Linearithmic | $O(n \log n)$ | Sorting, divide and conquer |
| Quadratic | $O(n^2)$ | All pairs, nested loops |
| Cubic | $O(n^3)$ | All triples |
| Exponential | $O(2^n)$ | All subsets |
| Factorial | $O(n!)$ | All orderings |

<figure>
<svg viewBox="0 0 400 250" width="400" role="img" aria-label="Plot of log n, n, n log n, n squared and 2 to the n for n from 1 to 20">
 <g fill="none" stroke="currentColor" stroke-width="1.5">
  <path d="M40 15 L40 215 L340 215"/>
  <path d="M40.0 215.0 L47.6 213.9 L55.3 213.1 L62.9 212.4 L70.5 211.9 L78.2 211.5 L85.8 211.1 L93.4 210.8 L101.1 210.5 L108.7 210.2 L116.3 210.0 L123.9 209.7 L131.6 209.5 L139.2 209.3 L146.8 209.2 L154.5 209.0 L162.1 208.8 L169.7 208.7 L177.4 208.5 L185.0 208.4 L192.6 208.3 L200.3 208.1 L207.9 208.0 L215.5 207.9 L223.2 207.8 L230.8 207.7 L238.4 207.6 L246.1 207.5 L253.7 207.4 L261.3 207.3 L268.9 207.2 L276.6 207.1 L284.2 207.0 L291.8 206.9 L299.5 206.9 L307.1 206.8 L314.7 206.7 L322.4 206.6 L330.0 206.6"/>
  <path d="M40.0 213.1 L47.6 212.1 L55.3 211.1 L62.9 210.1 L70.5 209.2 L78.2 208.2 L85.8 207.2 L93.4 206.2 L101.1 205.2 L108.7 204.3 L116.3 203.3 L123.9 202.3 L131.6 201.3 L139.2 200.4 L146.8 199.4 L154.5 198.4 L162.1 197.4 L169.7 196.5 L177.4 195.5 L185.0 194.5 L192.6 193.6 L200.3 192.6 L207.9 191.6 L215.5 190.6 L223.2 189.7 L230.8 188.7 L238.4 187.7 L246.1 186.7 L253.7 185.8 L261.3 184.8 L268.9 183.8 L276.6 182.8 L284.2 181.8 L291.8 180.9 L299.5 179.9 L307.1 178.9 L314.7 177.9 L322.4 177.0 L330.0 176.0"/>
  <path d="M40.0 215.0 L47.6 213.3 L55.3 211.1 L62.9 208.6 L70.5 205.7 L78.2 202.7 L85.8 199.4 L93.4 196.0 L101.1 192.4 L108.7 188.6 L116.3 184.8 L123.9 180.8 L131.6 176.7 L139.2 172.5 L146.8 168.2 L154.5 163.8 L162.1 159.4 L169.7 154.8 L177.4 150.2 L185.0 145.5 L192.6 140.8 L200.3 136.0 L207.9 131.1 L215.5 126.2 L223.2 121.2 L230.8 116.2 L238.4 111.1 L246.1 105.9 L253.7 100.7 L261.3 95.5 L268.9 90.2 L276.6 84.9 L284.2 79.5 L291.8 74.1 L299.5 68.6 L307.1 63.1 L314.7 57.6 L322.4 52.0 L330.0 46.4" stroke-dasharray="6 3"/>
  <path d="M40.0 213.1 L47.6 210.6 L55.3 207.2 L62.9 202.8 L70.5 197.4 L78.2 191.1 L85.8 183.8 L93.4 175.5 L101.1 166.2 L108.7 156.0 L116.3 144.8 L123.9 132.6 L131.6 119.5 L139.2 105.3 L146.8 90.2 L154.5 74.1 L162.1 57.1 L169.7 39.0 L177.4 20.0" stroke-dasharray="2 3"/>
  <path d="M40.0 211.1 L47.6 209.5 L55.3 207.2 L62.9 204.0 L70.5 199.4 L78.2 192.9 L85.8 183.8 L93.4 170.9 L101.1 152.6 L108.7 126.8 L116.3 90.2 L123.9 38.5" stroke-dasharray="8 3 2 3"/>
 </g>
 <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13">
  <text x="336" y="211">log n</text>
  <text x="336" y="180">n</text>
  <text x="336" y="50">n log n</text>
  <text x="181" y="24">n²</text>
  <text x="130" y="43">2ⁿ</text>
  <text x="34" y="24" text-anchor="end">100</text>
  <text x="34" y="219" text-anchor="end">0</text>
  <text x="330" y="233" text-anchor="middle">n = 20</text>
  <text x="40" y="233" text-anchor="middle">1</text>
  <text x="185" y="247" text-anchor="middle">input size n</text>
 </g>
</svg>
<figcaption>Steps against input size, for n up to 20. The exponential and the quadratic leave the chart almost immediately. The logarithm barely leaves the axis.</figcaption>
</figure>

To feel the differences, here is the step count for each rate at three input sizes. The block checks the numbers quoted in the table below it.

```python
import math

assert round(math.log2(1_000)) == 10
assert round(math.log2(1_000_000)) == 20
assert round(1_000_000 * math.log2(1_000_000)) == 19_931_569
assert 2 ** 20 == 1_048_576
assert math.factorial(10) == 3_628_800
assert math.factorial(20) > 2 * 10 ** 18
```

| Rate | $n = 20$ | $n = 1000$ | $n = 10^6$ |
|---|---|---|---|
| $\log_2 n$ | 4 | 10 | 20 |
| $n$ | 20 | 1,000 | $10^6$ |
| $n \log_2 n$ | 86 | 10,000 | $2 \times 10^7$ |
| $n^2$ | 400 | $10^6$ | $10^{12}$ |
| $2^n$ | $10^6$ | $10^{301}$ | hopeless |
| $n!$ | $2 \times 10^{18}$ | hopeless | hopeless |

Two facts worth memorizing from this table: $\log_2$ of a million is about 20, and $2^{10} \approx 10^3$ (so $2^{20} \approx 10^6$ and $2^{30} \approx 10^9$). Logarithmic cost is almost free. Exponential cost is unusable past $n$ of a few dozen.

## What Big-O means formally

$f(n) = O(g(n))$ means that beyond some input size, $f$ is at most a constant multiple of $g$:

$$
\text{there exist } c > 0 \text{ and } n_0 \text{ such that } f(n) \le c \cdot g(n) \text{ for all } n \ge n_0 .
$$

Example: $3n^2 + 5n + 2 = O(n^2)$. Take $c = 4$ and $n_0 = 6$. For $n \ge 6$ we have $5n + 2 \le n^2$, so $3n^2 + 5n + 2 \le 4n^2$.

Three consequences of the definition are the working rules:

1. **Drop constant factors.** $O(2n)$ and $O(n/2)$ are both $O(n)$.
2. **Drop lower-order terms.** $O(n^2 + n)$ is $O(n^2)$.
3. **The base of a logarithm does not matter.** $\log_2 n = \log_{10} n / \log_{10} 2$, a constant factor apart, so we write $O(\log n)$.

Big-O is an **upper bound**. Strictly speaking, linear search is also $O(n^2)$, because $n \le n^2$. Two related symbols make statements precise:

- $\Omega(g)$ is a lower bound: at least a constant multiple of $g$.
- $\Theta(g)$ is both at once: a tight bound.

In everyday use people say "O" and mean the tightest bound they can give. Do the same, but know that "$O(n^2)$" is technically a ceiling, not a description.

A caution: Big-O hides constants, and constants are real. An $O(n)$ pass written as a Python loop can be slower than an $O(n \log n)$ call to the built-in `sorted`, which runs in C, for every input you will meet. Big-O tells you how cost scales, not which program wins at one particular size.

## Reading complexity off code

Most analysis is done by looking at loops. A few rules cover nearly everything.

### Sequential blocks add, nested blocks multiply

```python
def sequential(nums):
    total = 0
    for x in nums:        # n steps
        total += x
    for x in nums:        # n more steps
        total += x * x
    return total          # n + n = 2n, which is O(n)


def nested(nums):
    count = 0
    for x in nums:        # n times ...
        for y in nums:    # ... n steps each
            count += 1
    return count          # n * n, which is O(n^2)


assert nested([1, 2, 3]) == 9
```

### An inner loop that depends on the outer loop

The pair loop in `has_duplicate_pairs` runs its inner loop $n-1$ times, then $n-2$, down to 0. The total is the arithmetic series

$$
(n-1) + (n-2) + \dots + 1 + 0 = \frac{n(n-1)}{2} = O(n^2).
$$

Half of $n^2$ is still quadratic. A "triangular" loop does not escape $O(n^2)$.

### Loops that halve or double are logarithmic

If the remaining work is cut in half each iteration, the loop runs about $\log_2 n$ times, because that is how many times you can halve $n$ before reaching 1.

```python
def halvings(n):
    steps = 0
    while n > 1:
        n //= 2
        steps += 1
    return steps


assert halvings(8) == 3
assert halvings(1_000_000) == 19      # floor(log2(1,000,000))
```

The same holds for `i *= 2` counting up to $n$. A loop that runs $n$ times around a halving loop is $O(n \log n)$.

### Not every nested loop is quadratic

Count how many times the innermost line runs in total, instead of multiplying loop bounds blindly. In this loop the inner pointer `j` never moves backwards, so across the whole run it advances at most $n$ times:

```python
def count_runs(nums):
    """Number of maximal runs of equal adjacent values."""
    runs, i, n = 0, 0, len(nums)
    while i < n:
        j = i
        while j < n and nums[j] == nums[i]:   # j only moves forward
            j += 1
        runs += 1
        i = j
    return runs                               # total work O(n), not O(n^2)


assert count_runs([1, 1, 2, 2, 2, 3]) == 3
```

This "each pointer moves forward at most $n$ times" argument is the reason [two pointers and sliding windows](./two-pointers-and-sliding-window) are linear.

### Two different inputs need two variables

If a function takes a list of length $n$ and another of length $m$, do not call both $n$. A loop over one nested in a loop over the other is $O(n \cdot m)$. One loop after the other is $O(n + m)$. For a grid, use rows $r$ and columns $c$: visiting every cell is $O(r \cdot c)$. For strings in a list, a useful pair is the number of strings $n$ and the longest length $k$.

### Hidden costs inside one line

A line of Python is not always one step. These are the ones that most often turn an intended $O(n)$ into $O(n^2)$:

| Code | Cost |
|---|---|
| `x in some_list` | $O(n)$ |
| `x in some_set` or `some_dict` | $O(1)$ average |
| `nums[a:b]` | $O(b - a)$, it copies |
| `nums.pop(0)`, `nums.insert(0, x)` | $O(n)$ |
| `s += "x"` in a loop | up to $O(n)$ each |
| `sorted(nums)`, `nums.sort()` | $O(n \log n)$ |
| `min`, `max`, `sum` | $O(n)$ |

[What common operations cost](../python/operation-costs) goes through these in detail. The habit to build now: when you see a loop, ask what each line inside it costs.

```python
def common_slow(a, b):
    return [x for x in a if x in b]          # O(len(a) * len(b)) when b is a list


def common_fast(a, b):
    b_set = set(b)                           # O(len(b)) once
    return [x for x in a if x in b_set]      # O(len(a)) lookups, O(1) each


assert common_slow([1, 2, 3], [2, 3, 4]) == common_fast([1, 2, 3], [2, 3, 4]) == [2, 3]
```

### Recursion

For a recursive function, the total cost is the number of calls times the work per call, when each call does the same amount of work. When calls do different amounts, write a recurrence. The four that cover most interview code:

| Recurrence | Solution | Example |
|---|---|---|
| $T(n) = T(n-1) + O(1)$ | $O(n)$ | Factorial |
| $T(n) = T(n/2) + O(1)$ | $O(\log n)$ | Binary search |
| $T(n) = 2T(n/2) + O(n)$ | $O(n \log n)$ | Merge sort |
| $T(n) = 2T(n-1) + O(1)$ | $O(2^n)$ | Naive subsets |

[Recursion and the call stack](./recursion) shows where each of these comes from by drawing the tree of calls.

## Best, worst and average case

The cost of linear search depended on where the target was. One function can have several complexities depending on the input:

- **Worst case:** the maximum cost over all inputs of size $n$. For linear search, $n$ comparisons.
- **Best case:** the minimum. For linear search, 1.
- **Average case:** the expected cost over some assumed distribution of inputs. If the target is equally likely to be in any position, about $n/2$, which is still $O(n)$.

Unless told otherwise, **quote the worst case.** It is a guarantee. Mention the average when it differs and matters. The two famous examples:

- **Hash tables.** Lookup is $O(1)$ on average and $O(n)$ in the worst case, when many keys collide ([Arrays, strings and hashing](./arrays-and-hashing)). Everyone says "$O(1)$", meaning average.
- **Quicksort.** $O(n \log n)$ on average, $O(n^2)$ in the worst case with unlucky pivots ([Sorting](./sorting)).

Best case and Big-O are different axes. "Best case" picks which inputs you are talking about. $O$, $\Omega$ and $\Theta$ are ways to bound the cost function you then get. It is perfectly meaningful to say "the worst case is $\Theta(n)$".

## Amortized cost

Sometimes an operation is usually cheap and occasionally expensive, in a way that is guaranteed to balance out. **Amortized cost** is the average cost per operation over any long sequence of operations, in the worst case. There is no probability involved.

The standard example is appending to a dynamic array, which is what a Python `list` is. The array has a fixed capacity. When it is full, an append allocates a bigger block and copies everything over, which costs $O(n)$. If the capacity doubles each time, those expensive appends are rare enough that the total stays linear.

```python
class DynamicArray:
    """A toy dynamic array that counts how many element copies it performs."""

    def __init__(self):
        self.capacity = 1
        self.size = 0
        self.slots = [None]
        self.copies = 0

    def append(self, value):
        if self.size == self.capacity:           # full: grow to double
            self.capacity *= 2
            new_slots = [None] * self.capacity
            for i in range(self.size):
                new_slots[i] = self.slots[i]
                self.copies += 1
            self.slots = new_slots
        self.slots[self.size] = value
        self.size += 1


arr = DynamicArray()
for i in range(1000):
    arr.append(i)
assert arr.copies == 1 + 2 + 4 + 8 + 16 + 32 + 64 + 128 + 256 + 512 == 1023
assert arr.copies < 2 * 1000
```

A thousand appends caused 1,023 copies in total, about one per append. In general, resizes happen at sizes 1, 2, 4, 8 and so on, and the copies form a geometric series:

$$
1 + 2 + 4 + \dots + 2^k = 2^{k+1} - 1 < 2n \quad \text{when } 2^k < n .
$$

So $n$ appends cost $O(n)$ in total, and each append is **amortized $O(1)$**, even though a single append can cost $O(n)$. If the array grew by a fixed amount instead (say 10 slots each time), the copies would form an arithmetic series and $n$ appends would cost $O(n^2)$. The geometric growth is what makes it work. (CPython grows lists by roughly an eighth instead of doubling. That is still geometric, so the same argument holds with a different constant.)

Amortized is different from average case. Average case says "typical inputs are cheap, some inputs are expensive". Amortized says "no sequence of operations, however unlucky, costs more than this per operation in total".

You will meet amortized arguments again for the two-stack queue and the monotonic stack in [Stacks and queues](./stacks-and-queues).

## Space complexity

Space is analyzed the same way: memory used as a function of $n$. What usually gets counted is **auxiliary space**, the extra memory beyond the input itself. Say which one you mean if it is unclear.

Things that use space:

- **Data structures you build:** a set of everything seen so far is $O(n)$.
- **Copies:** `nums[:]`, `sorted(nums)` and slices are $O(n)$ each.
- **The call stack:** every active recursive call holds a frame. Recursion that goes $d$ levels deep uses $O(d)$ space even if it allocates nothing.
- **The output**, if you are asked to return something large. People often quote space "not counting the output".

```python
def sum_iterative(nums):          # O(1) extra space
    total = 0
    for x in nums:
        total += x
    return total


def sum_recursive(nums, i=0):     # O(n) extra space: n frames on the call stack
    if i == len(nums):
        return 0
    return nums[i] + sum_recursive(nums, i + 1)


assert sum_iterative([1, 2, 3]) == sum_recursive([1, 2, 3]) == 6
```

Time and space trade against each other. The classic move is spending $O(n)$ space on a hash set or hash map to bring time down from $O(n^2)$ to $O(n)$.

## Complexity as a budget

Given the largest input size, you can tell which complexities are fast enough before writing any code. The full table is in [Optimizing unfamiliar code](./optimizing-code#_1-input-size-gives-you-a-complexity-budget). The short version: $n$ up to about 20 allows $O(2^n)$, a few thousand allows $O(n^2)$, $10^5$ needs $O(n \log n)$ or better, and beyond $10^9$ needs $O(\log n)$ or $O(1)$.

## Why these rules are the right ones

It is fair to ask why we throw away constants and small terms, given that they affect real running time. Three reasons:

- **Constants are not a property of the algorithm.** They depend on the machine, the language and how you define a "step". Is `total += x * x` one step or three? Any answer changes the count by a constant factor, and Big-O is exactly the part of the count that survives every such choice.
- **For large inputs the growth rate wins anyway.** Suppose algorithm A takes $100n$ steps and B takes $n^2$. B is faster only while $n$ is below 100. From then on A wins by a margin that keeps growing. Whatever constants you pick, a slower-growing function eventually ends up below a faster-growing one, and large inputs are where running time matters.
- **It composes.** Sequential code adds, nested code multiplies, and the simplification rules keep the result short. An exact count for a 50-line function would be unreadable. Its growth rate is one expression.

The cost of the abstraction is that it says nothing about small inputs or about two algorithms with the same growth rate. For those, you measure.

::: tip Stating complexity out loud
Name the variables, give time then space, say which case you mean if it matters, and give a one-sentence reason: "Let $n$ be the number of words and $k$ the longest length. Sorting each word is $O(k \log k)$, so time is $O(n \cdot k \log k)$, and the dictionary holds every word, so space is $O(n \cdot k)$."
:::

## Common traps

- **Calling everything $n$.** Two inputs, or a grid, need two variables.
- **Multiplying loop bounds without thinking.** Count how often the innermost line runs in total. Pointer loops are often linear.
- **Forgetting hidden costs.** `in` on a list, slicing, `pop(0)`, string concatenation and sorting inside a loop.
- **Forgetting the call stack** when stating space for recursive code.
- **Confusing best case with a lower bound,** or average case with amortized.
- **Dropping the wrong term.** $O(n + m)$ cannot be simplified unless you know which is bigger. $O(n^2 + m)$ cannot either.
- **Treating $O(1)$ as "fast" and $O(n)$ as "slow".** A constant can be huge. For the sizes you run, measure if it matters.
- **Saying $O(\log n)$ for a loop that only looks like halving.** `i -= 2` is linear. `i //= 2` is logarithmic.
- **Thinking exponential is fine "with pruning".** Pruning usually improves the constant or the typical case. The worst case stays exponential unless you can prove otherwise.

## Explain it simply

Big-O answers one question: **if the input gets bigger, how much more work is there?** It ignores how fast your computer is and looks only at the shape of the growth.

Think about ways of finding a name. If the names are on a shuffled stack of cards, you check them one at a time, so twice as many cards means twice as long. That is linear, $O(n)$. If they are in a sorted phone book, you open it in the middle, see which half the name is in and throw the other half away. Doubling the size of the book adds just one extra step. That is logarithmic, $O(\log n)$. If you had to compare every card against every other card to find two that match, doubling the stack makes four times the work. That is quadratic, $O(n^2)$.

We deliberately ignore details like "my steps are twice as fast as yours", because for big inputs the shape swamps them: a slow reader with a phone book beats a fast reader with a shuffled stack once there are enough names.

"Amortized" is the idea behind a bus pass. Most days the ride costs nothing extra, and once a month you pay a large amount. Averaged over the month, each ride is cheap, and that average is guaranteed, not a matter of luck.

## Practice questions

1. Simplify $O(3n^2 + 10n \log n + 500)$.
2. What is the time complexity of this loop in terms of $n$?
   ```python-norun
   i = 1
   while i < n:
       i *= 3
   ```
3. A function loops over a list of $n$ items and, for each item, checks `item in other`, where `other` is a list of $m$ items. What is the time complexity, and how do you improve it?
4. A loop runs `for i in range(n)` and inside it `for j in range(i)`. How many times does the inner body run, and what is the Big-O?
5. What is the difference between average-case $O(1)$ and amortized $O(1)$? Give an example of each.
6. Why does doubling a dynamic array give amortized $O(1)$ append, while growing by a fixed 100 slots does not?
7. A recursive function calls itself once on an input one smaller and does constant work per call, with no extra data structures. What are its time and space complexities?
8. An algorithm is $O(n^2)$ and $n$ can be 200,000. Roughly how many steps is that, and is it fast enough?
9. True or false: if an algorithm is $O(n)$, it is also $O(n^2)$.
10. For a list of $n$ strings, each of length at most $k$, what does it cost to sort every string individually?

::: details Answers
1. $O(n^2)$. The $n^2$ term dominates $n \log n$ and constants.
2. $O(\log n)$. `i` triples each time, so the loop runs about $\log_3 n$ times, and the base of a logarithm is a constant factor.
3. $O(n \cdot m)$, because `in` on a list is a linear scan. Convert `other` to a set first: $O(m)$ to build, then $O(1)$ average per lookup, for $O(n + m)$ total.
4. $0 + 1 + \dots + (n-1) = n(n-1)/2$ times, which is $O(n^2)$.
5. Average case is an expectation over inputs (or over random choices): a hash table lookup is $O(1)$ on average but a bad set of keys can make it $O(n)$. Amortized is a guarantee over any sequence of operations: list append is occasionally $O(n)$, but $n$ appends always cost $O(n)$ in total.
6. With doubling, the copy costs are $1 + 2 + 4 + \dots$, a geometric series that sums to less than $2n$. With a fixed increment, a resize happens every 100 appends and copies everything, so the copies sum to roughly $n^2 / 200$, which is $O(n^2)$ in total and $O(n)$ per append.
7. $O(n)$ time and $O(n)$ space. The space is the call stack: $n$ frames are active at the deepest point.
8. $4 \times 10^{10}$ steps. Far too slow. At roughly $10^7$ simple Python steps per second that is over an hour. Aim for $O(n \log n)$.
9. True. Big-O is an upper bound, and anything bounded by a multiple of $n$ is bounded by a multiple of $n^2$. It is just not the tightest bound.
10. $O(n \cdot k \log k)$: each sort is $O(k \log k)$ and there are $n$ of them.
:::

## Suggested problems

These are easy problems where the interesting part is comparing the brute-force complexity with the better one:

- [217. Contains Duplicate](https://leetcode.com/problems/contains-duplicate/): $O(n^2)$ pairs, $O(n \log n)$ sorting, $O(n)$ hashing.
- [1. Two Sum](https://leetcode.com/problems/two-sum/): trade space for time.
- [50. Pow(x, n)](https://leetcode.com/problems/powx-n/): $O(n)$ versus $O(\log n)$ multiplications.
- [69. Sqrt(x)](https://leetcode.com/problems/sqrtx/): linear scan versus halving.
- [204. Count Primes](https://leetcode.com/problems/count-primes/): a nested loop whose total cost is much less than the product of its bounds.

## Further reading

- [MIT OpenCourseWare 6.006 Introduction to Algorithms, Spring 2020](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/): lecture 1 covers the model of computation and asymptotic notation.
- [Tech Interview Handbook: algorithms study cheatsheet](https://www.techinterviewhandbook.org/algorithms/study-cheatsheet/) (MIT license), used here for coverage of what interviews expect.
- [Python wiki: TimeComplexity](https://wiki.python.org/moin/TimeComplexity): the cost of every built-in list, dict, set and deque operation.
- In this book: [algorithm analysis for CS 6363](../coursework/cs-6363-algorithms) covers formal proofs, the master theorem and amortized analysis methods.
