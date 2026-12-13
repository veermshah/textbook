---
title: "Recursion and the call stack"
description: "How a function can call itself: base cases, the call stack, why recursion is induction, recursion trees and their cost, and converting to iteration."
---

# Recursion and the call stack

**Recursion** is when a function solves a problem by calling itself on smaller versions of the same problem until it reaches a base case. This chapter explains how the call stack makes that work, how to reason about it with induction, and how to estimate its cost.

## Where this fits

Several earlier chapters already used recursion without stopping to explain it: [merge sort and quicksort](./sorting), and the recursive [linked list reversal](./linked-lists#reversing-a-list). This chapter is the explanation. It also prepares the ground for much of what follows: [backtracking](./backtracking), [dynamic programming](./dynamic-programming), [trees](./trees) and [depth-first search](./graph-traversal) are all recursion with something added.

Recursion means solving a problem by solving **smaller copies of the same problem**. Three things have to be understood to use it well:

1. **Mechanics:** what the computer actually does when a function calls itself. This is the **call stack**, a real [stack](./stacks-and-queues).
2. **Correctness:** why you are allowed to assume the recursive call works. This is **mathematical induction**.
3. **Cost:** how to count the work. This is the **recursion tree**.

## A function that calls itself

The factorial of $n$ is $n! = n \times (n-1) \times \dots \times 1$. Notice that $n! = n \times (n-1)!$: the definition contains a smaller copy of itself. Code can follow the definition directly.

```python
def factorial(n):
    if n <= 1:                         # base case: answered directly
        return 1
    return n * factorial(n - 1)        # recursive case: a smaller problem, plus a little work


assert factorial(1) == 1
assert factorial(4) == 24
assert factorial(10) == 3_628_800
```

Every recursive function has two parts:

- A **base case**: an input small enough to answer without recursing. It is what stops the process.
- A **recursive case**: reduce the problem to one or more **smaller** instances, call the function on them, and combine the results.

Two rules follow. There must be a base case, and every recursive call must move **towards** it. If either fails, the function never stops.

## What happens when a function calls itself

There is no magic in a function calling itself. It is an ordinary call. To see why it works, look at what any call does.

Each time a function is called, the interpreter creates a **stack frame**: a record holding that call's parameters, its local variables and the place to return to. Frames are kept on the **call stack**. A call pushes a frame. A return pops it and hands the return value to the frame below, which carries on where it left off.

The key fact is that **each call gets its own frame**. The `n` in `factorial(4)` and the `n` in `factorial(3)` are separate variables in separate frames. They do not interfere, even though they share a name.

<figure>
<svg viewBox="0 0 400 220" width="400" role="img" aria-label="The call stack for factorial of 4 at its deepest point, with four frames, and the values returned as the frames pop">
  <defs><marker id="rc1" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="40" y="30" width="150" height="34"/>
    <rect x="40" y="64" width="150" height="34"/>
    <rect x="40" y="98" width="150" height="34"/>
    <rect x="40" y="132" width="150" height="34"/>
    <path d="M212 150 L212 44" marker-end="url(#rc1)"/>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="13">
    <text x="50" y="52">factorial(1)</text>
    <text x="50" y="86">factorial(2)</text>
    <text x="50" y="120">factorial(3)</text>
    <text x="50" y="154">factorial(4)</text>
    <text x="228" y="52">returns 1</text>
    <text x="228" y="86">returns 2 * 1 = 2</text>
    <text x="228" y="120">returns 3 * 2 = 6</text>
    <text x="228" y="154">returns 4 * 6 = 24</text>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="40" y="20">top of the stack (most recent call)</text>
    <text x="40" y="186">bottom (first call, waiting the longest)</text>
    <text x="204" y="210" text-anchor="middle">calls go up the stack, results come back down</text>
  </g>
</svg>
<figcaption>The call stack at the deepest point of <code>factorial(4)</code>. The three lower frames are paused in the middle of a multiplication, each waiting for the frame above it.</figcaption>
</figure>

The computation has two phases. On the way **down**, calls pile up and nothing is multiplied yet: `factorial(4)` cannot finish until `factorial(3)` returns. On the way **back**, each frame receives its answer, does its multiplication and returns. You can watch both phases by logging:

```python
def factorial_logged(n, log, depth=0):
    log.append("  " * depth + f"call factorial({n})")
    result = 1 if n <= 1 else n * factorial_logged(n - 1, log, depth + 1)
    log.append("  " * depth + f"return {result}")
    return result


trace = []
assert factorial_logged(3, trace) == 6
assert trace == [
    "call factorial(3)",
    "  call factorial(2)",
    "    call factorial(1)",
    "    return 1",
    "  return 2",
    "return 6",
]
```

The call stack is why a [stack](./stacks-and-queues#why-stacks-fit-nested-structure) is the natural structure for nested things: the most recently started call is always the first to finish.

### Work before the call and work after the call

Where you put the work relative to the recursive call decides the order in which it happens. Code **before** the call runs on the way down. Code **after** the call runs on the way back, in reverse order.

```python
def count_down_then_up(n, out):
    if n == 0:
        return
    out.append(f"down {n}")            # before the recursive call
    count_down_then_up(n - 1, out)
    out.append(f"up {n}")              # after it


events = []
count_down_then_up(3, events)
assert events == ["down 3", "down 2", "down 1", "up 1", "up 2", "up 3"]
```

This is the whole reason recursion can reverse things for free, and it is the difference between the preorder and postorder traversals in [Trees](./trees).

### The stack is finite

Every frame uses memory, so the depth of recursion is limited. Python refuses to go deeper than a set limit (1,000 frames by default) and raises `RecursionError`.

```python
import sys


def depth_probe(n):
    return 0 if n == 0 else 1 + depth_probe(n - 1)


old_limit = sys.getrecursionlimit()
sys.setrecursionlimit(200)             # lowered here just to show the error quickly
try:
    depth_probe(10_000)
    hit_limit = False
except RecursionError:
    hit_limit = True
finally:
    sys.setrecursionlimit(old_limit)
assert hit_limit
```

So **recursion depth is a space cost**: a recursion $d$ levels deep uses $O(d)$ memory even if it creates no data structures. You can raise the limit with `sys.setrecursionlimit`, but for depths in the hundreds of thousands an iterative version is the robust answer. More on that below.

## Why you can trust the recursive call

Tracing every call works for `factorial(4)` and is hopeless for anything bigger. The way to write and read recursive code is different: **assume the recursive call correctly solves the smaller problem, and check only that your code uses that answer correctly.** This is sometimes called the recursive leap of faith. It is not faith. It is induction.

**Mathematical induction** proves a statement for all $n$ in two steps:

1. Show it is true for the smallest case.
2. Show that **if** it is true for everything smaller than $n$, **then** it is true for $n$.

Step 1 gets the process started and step 2 carries it forward forever, like a row of dominoes. A recursive function has the same shape. The base case is step 1. The recursive case is step 2: "given correct answers to the smaller problems, I produce a correct answer to this one".

For `factorial`: the base case returns $1 = 1!$, which is right. For $n > 1$, assume `factorial(n - 1)` returns $(n-1)!$. Then the function returns $n \times (n-1)! = n!$. So it is right for all $n \ge 1$.

This gives a recipe for **designing** a recursive function:

1. **Define precisely what the function returns** for a given input. Write it as a sentence.
2. **Find the base cases:** the smallest inputs, answered directly.
3. **Assume the function already works on smaller inputs.** Ask: how would that help me answer the current input?
4. **Check that every call is on a strictly smaller input,** so the base case is always reached.

Applied to "sum the numbers in a nested list of any depth":

```python
def nested_sum(item):
    """Returns the sum of all integers inside item, which is an int or a list of items."""
    if isinstance(item, int):          # base case: a single number
        return item
    return sum(nested_sum(child) for child in item)   # trust it on each smaller piece


assert nested_sum(5) == 5
assert nested_sum([1, [2, 3], [[4], 5], []]) == 15
```

A loop cannot easily do this, because the depth of nesting is unknown in advance. The data is defined recursively ("a list of things that may themselves be lists"), so the code that handles it is recursive too. This is the general rule for when recursion is the natural tool: **recursive code fits recursively defined data.** Nested lists, linked lists ("a node followed by a linked list"), trees ("a node with subtrees") and expressions ("an operator applied to sub-expressions") all qualify.

## More than one recursive call

When a function makes two or more recursive calls, the calls form a **tree**, not a line. The Fibonacci numbers are the standard example: $F(0) = 0$, $F(1) = 1$ and $F(n) = F(n-1) + F(n-2)$.

```python
def fib_slow(n):
    if n < 2:
        return n
    return fib_slow(n - 1) + fib_slow(n - 2)


assert [fib_slow(i) for i in range(10)] == [0, 1, 1, 2, 3, 5, 8, 13, 21, 34]
```

<figure>
<svg viewBox="0 0 400 210" width="400" role="img" aria-label="The recursion tree for fib of 5, showing fib of 3 computed twice and fib of 2 three times">
  <g fill="none" stroke="currentColor" stroke-width="1.2">
    <path d="M200 30 L110 62 M200 30 L300 62"/>
    <path d="M110 78 L60 110 M110 78 L160 110 M300 78 L260 110 M300 78 L345 110"/>
    <path d="M60 126 L35 158 M60 126 L90 158 M160 126 L140 158 M160 126 L185 158 M260 126 L240 158 M260 126 L285 158"/>
    <path d="M35 174 L20 196 M35 174 L55 196"/>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle">
    <text x="200" y="26">f(5)</text>
    <text x="110" y="76">f(4)</text><text x="300" y="76" font-weight="bold">f(3)</text>
    <text x="60" y="124" font-weight="bold">f(3)</text><text x="160" y="124">f(2)</text><text x="260" y="124">f(2)</text><text x="345" y="124">f(1)</text>
    <text x="35" y="172">f(2)</text><text x="90" y="172">f(1)</text><text x="140" y="172">f(1)</text><text x="185" y="172">f(0)</text><text x="240" y="172">f(1)</text><text x="285" y="172">f(0)</text>
    <text x="20" y="208">f(1)</text><text x="55" y="208">f(0)</text>
  </g>
</svg>
<figcaption>The recursion tree of <code>fib_slow(5)</code>: 15 calls. The subtree for f(3) appears twice in full, and f(2) three times.</figcaption>
</figure>

Two things to read from the tree:

- **Time is the total number of nodes** (times the work per node). The same subproblems are recomputed over and over, and the tree roughly doubles at each level, so the count grows exponentially. To be exact, it grows like $\varphi^n$ where $\varphi \approx 1.618$, which is $O(2^n)$ as an upper bound.
- **Space is the height of the tree,** not its size. The call stack only ever holds one root-to-leaf path at a time, because a call finishes and pops before its sibling starts. Here that is $O(n)$.

```python
def fib_calls(n):
    """Number of calls fib_slow(n) makes in total."""
    return 1 if n < 2 else 1 + fib_calls(n - 1) + fib_calls(n - 2)


assert fib_calls(5) == 15
assert fib_calls(20) == 21_891         # for an answer that is only 6,765
```

### Memoization: remember what you have computed

`fib_slow` is slow because it solves identical subproblems repeatedly, not because recursion is slow. There are only $n + 1$ **different** calls, `fib(0)` through `fib(n)`. Store each result the first time it is computed and the tree collapses to a line.

```python
from functools import cache


@cache
def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)


assert fib(90) == 2_880_067_194_370_816_120      # instant; fib_slow(90) would never finish
```

`functools.cache` wraps the function in a [hash map](./arrays-and-hashing) from arguments to results. Time drops from exponential to $O(n)$. This one change, "recursion plus remembering", is the entire idea of [dynamic programming](./dynamic-programming), which studies when subproblems overlap and how to organize them.

## How to work out the cost

For recursive code, **time = (number of calls) × (work per call)** when calls do similar amounts of work, and **space = (maximum depth) × (space per frame)** plus anything allocated.

When calls do different amounts of work, draw the recursion tree and add up the work level by level. The common shapes:

| Shape of the recursion | Recurrence | Time | Depth |
|---|---|---|---|
| One call, input smaller by 1 | $T(n) = T(n-1) + O(1)$ | $O(n)$ | $n$ |
| One call, input halved | $T(n) = T(n/2) + O(1)$ | $O(\log n)$ | $\log n$ |
| Two calls on halves, linear work | $T(n) = 2T(n/2) + O(n)$ | $O(n \log n)$ | $\log n$ |
| Two calls, input smaller by 1 | $T(n) = 2T(n-1) + O(1)$ | $O(2^n)$ | $n$ |

Where each comes from:

- **Row 1.** A chain of $n$ calls, constant work each. `factorial`.
- **Row 2.** A chain of $\log n$ calls. Recursive binary search, and fast exponentiation below.
- **Row 3.** A tree with $\log n$ levels where every level does $O(n)$ work in total. [Merge sort](./sorting#merge-sort).
- **Row 4.** A full binary tree of height $n$: $1 + 2 + 4 + \dots + 2^n$ nodes. Generating all subsets.

The general tool for recurrences of the form $T(n) = aT(n/b) + f(n)$ is the master theorem, covered in [algorithm analysis](../coursework/cs-6363-algorithms). The tree picture is enough for nearly everything you will meet.

### A worked example: fast exponentiation

Computing $x^n$ by multiplying $n$ times is $O(n)$. Use the identity $x^n = (x^{n/2})^2$ for even $n$, and $x^n = x \cdot x^{n-1}$ for odd $n$:

```python
def power(x, n):
    """x to the power n, for integer n >= 0, using O(log n) multiplications."""
    if n == 0:
        return 1
    if n % 2 == 1:
        return x * power(x, n - 1)
    half = power(x, n // 2)            # compute ONCE and reuse
    return half * half


assert power(2, 10) == 1024
assert power(3, 13) == 3 ** 13
assert power(7, 0) == 1
```

The exponent at least halves every two calls, so there are $O(\log n)$ calls. Note the variable `half`. Writing `power(x, n // 2) * power(x, n // 2)` would make two recursive calls, turning the chain back into a tree with $O(n)$ nodes and throwing away the entire benefit. Whenever the same recursive call appears twice, compute it once.

### A worked example: the Tower of Hanoi

Move $n$ discs from peg A to peg C using peg B, one disc at a time, never placing a larger disc on a smaller one. It looks hard until you take the leap of faith: suppose you already know how to move $n - 1$ discs. Then move the top $n - 1$ out of the way to the spare peg, move the largest disc to the target, and move the $n - 1$ back on top.

```python
def hanoi(n, source, target, spare, moves):
    if n == 0:
        return
    hanoi(n - 1, source, spare, target, moves)     # clear the way
    moves.append((source, target))                 # move the largest disc
    hanoi(n - 1, spare, target, source, moves)     # put the rest back on top


moves = []
hanoi(3, "A", "C", "B", moves)
assert len(moves) == 7
assert moves[3] == ("A", "C")          # the middle move is the largest disc
```

The number of moves satisfies $M(n) = 2M(n-1) + 1$ with $M(0) = 0$, which gives $M(n) = 2^n - 1$. (Check by induction: $2(2^{n-1} - 1) + 1 = 2^n - 1$.) The recursion depth is only $n$, so the space is $O(n)$ even though the time is $O(2^n)$. That is the "time is the size of the tree, space is its height" distinction once more.

## How information moves through a recursion

There are three ways to get results out of a recursive computation. Knowing which one you are using prevents a lot of confusion.

**1. Return values (results flow up).** Each call returns its answer and the caller combines them. This is the cleanest form and it is the one that memoizes.

```python
def max_depth(item):
    """Nesting depth of a nested list. An int has depth 0."""
    if isinstance(item, int):
        return 0
    return 1 + max((max_depth(child) for child in item), default=0)


assert max_depth([1, [2, [3]], 4]) == 3
assert max_depth([]) == 1
```

**2. Parameters (context flows down).** Pass information about the path so far into each call.

```python
def flatten_with_depth(item, depth=0):
    """Returns (value, depth) pairs for every integer in a nested list."""
    if isinstance(item, int):
        return [(item, depth)]
    pairs = []
    for child in item:
        pairs.extend(flatten_with_depth(child, depth + 1))
    return pairs


assert flatten_with_depth([1, [2, [3]]]) == [(1, 1), (2, 2), (3, 3)]
```

**3. Shared mutable state (results are collected on the side).** One list or variable outside the recursion that every call adds to. Convenient for gathering many results, as `hanoi` did with `moves`, but the function is no longer self-contained, and rebinding an outer variable needs `nonlocal` ([Iteration, scope and containers](../python/iteration-and-scope)).

```python
def flatten(item):
    out = []

    def visit(x):
        if isinstance(x, int):
            out.append(x)              # mutating the shared list: no nonlocal needed
        else:
            for child in x:
                visit(child)

    visit(item)
    return out


assert flatten([1, [2, [3, 4]], [], 5]) == [1, 2, 3, 4, 5]
```

## Converting recursion to iteration

Anything recursive can be written with loops, because the interpreter itself implements recursion with a stack and a loop. There are two cases.

### A single trailing call becomes a loop

If the recursive call is the very last thing the function does (a **tail call**), the frame has nothing left to do afterwards, so the recursion is a loop in disguise. Replace "call with new arguments" by "update the variables and go round again".

```python
def gcd_recursive(a, b):
    if b == 0:
        return a
    return gcd_recursive(b, a % b)     # nothing happens after the call returns


def gcd_iterative(a, b):
    while b != 0:
        a, b = b, a % b
    return a


assert gcd_recursive(48, 18) == gcd_iterative(48, 18) == 6
```

Some languages perform this conversion automatically (tail-call optimization). **Python does not**, so even a tail-recursive function uses one frame per call and can hit the recursion limit.

`factorial` as written is not tail-recursive, since the multiplication happens after the call returns. But a running accumulator gives a loop directly:

```python
def factorial_iterative(n):
    result = 1
    for k in range(2, n + 1):
        result *= k
    return result


assert factorial_iterative(10) == factorial(10)
```

### Branching recursion needs an explicit stack

When there are several recursive calls, the function has to remember what remains to be done after each one returns. The call stack was doing that. To remove the recursion, keep your own stack of pending work.

```python
def flatten_iterative(item):
    out = []
    stack = [item]                         # work still to do
    while stack:
        x = stack.pop()
        if isinstance(x, int):
            out.append(x)
        else:
            stack.extend(reversed(x))      # reversed, so the first child is popped first
    return out


assert flatten_iterative([1, [2, [3, 4]], [], 5]) == [1, 2, 3, 4, 5]
big = 0
for _ in range(50_000):                    # 50,000 levels of nesting
    big = [big]
assert flatten_iterative(big) == [0]       # the recursive version would overflow the call stack
```

The explicit stack lives in ordinary memory, so it is not subject to the recursion limit. The total space is the same order. It has only moved. This conversion is exactly how iterative depth-first search is written in [Graphs: BFS, DFS and grids](./graph-traversal).

### Which to use

- Use recursion when the data or the problem is recursive and the depth is modest (trees of reasonable height, divide and conquer with $\log n$ depth, backtracking). The code mirrors the definition and is easier to get right.
- Use iteration when the recursion would just be a loop, or when the depth can be large (a linked list of 100,000 nodes, a path through a big grid).

## Common traps

- **No base case, or a base case that is never reached.** `factorial(-1)` with the test `if n == 1` recurses forever. Make base cases cover everything at or below the smallest size (`n <= 1`).
- **Not making the problem smaller.** Calling `f(n)` from `f(n)`, or halving with `mid` in a way that can leave the range unchanged.
- **Forgetting to return the recursive result.** `helper(n - 1)` without `return` computes the answer and discards it. The function returns `None`.
- **Calling the same recursion twice** when once would do, as in `power(x, n // 2) * power(x, n // 2)`.
- **Recomputing overlapping subproblems.** If the same arguments recur, memoize.
- **Hidden $O(n)$ work per call.** Passing `nums[1:]` copies the list on every call, turning an $O(n)$ recursion into $O(n^2)$ time and space. Pass an index instead.
- **Ignoring stack space.** Recursion $d$ levels deep costs $O(d)$ memory. A linear-depth recursion in Python fails beyond about a thousand levels by default.
- **Mutable default arguments** such as `def f(n, memo={})`. The default is shared across top-level calls ([References, copies and mutation](../python/references-and-copies#mutable-default-arguments)).
- **Trying to trace the whole thing in your head.** Check the base case, then check one step assuming the smaller calls are right.
- **Assuming Python optimizes tail calls.** It does not.

## Explain it simply

Recursion is solving a problem by handing a slightly smaller version of the same problem to someone else, who does the same thing.

Imagine you are in a long cinema queue and want to know your position, but you cannot see the front. You ask the person ahead, "what number are you?". They do not know either, so they ask the person ahead of them, and so on. Eventually the question reaches the person at the very front, who knows without asking: "I am number 1". That answer travels back: "I am 2", "I am 3", until the person in front of you says their number and you add one.

Three things made that work. Everyone followed the **same rule** (ask ahead, add one). Each question went to a **shorter** queue. And there was **someone who could answer without asking**. Take any of those away and it fails: with no front of the queue, the question is passed along forever.

Notice that everyone in the queue is waiting, holding their place in the conversation, until the answer comes back. That is the "call stack": the pile of people who have asked a question and are waiting for the reply. If the queue is extremely long, that is a lot of people waiting at once, which is why very deep recursion can run out of room.

And the reason you can trust it is the domino argument. The front person is right. Anyone whose neighbour ahead is right will also be right. So everyone is right, all the way back to you.

## Practice questions

1. What are the two parts of every recursive function, and what happens if either is missing or wrong?
2. What is a stack frame, and why do two calls to the same function not overwrite each other's variables?
3. Explain why reasoning about a recursive function is a proof by induction.
4. `fib_slow(n)` takes exponential time but only $O(n)$ space. Explain both.
5. Why does memoization make Fibonacci $O(n)$?
6. What is the time complexity of `power(x, n)`? What does it become if the last line is `return power(x, n // 2) * power(x, n // 2)`?
7. A recursive function on a list calls itself with `nums[1:]`. What does that do to the time and space complexity?
8. In `count_down_then_up`, why do the "up" lines come out in reverse order?
9. When can a recursive function be turned into a simple loop, and when do you need an explicit stack?
10. How many moves does the Tower of Hanoi take for $n$ discs, and how deep does the recursion go?

::: details Answers
1. A base case that answers the smallest inputs directly, and a recursive case that reduces the problem to strictly smaller instances. Without a reachable base case, or if the calls do not get smaller, the recursion never stops and Python raises `RecursionError`.
2. A stack frame is the record created for one call: its parameters, local variables and return point. Every call gets a new frame, so each call's variables are separate even though they have the same names.
3. The base case shows the function is correct for the smallest inputs. The recursive case shows that if the function is correct on all smaller inputs, it is correct on the current one. Those are exactly the two steps of induction, so it is correct for all inputs.
4. Time is the number of nodes in the recursion tree, which roughly doubles per level because each call makes two more. Space is the deepest chain of unfinished calls, which is the height of the tree, $n$, because one branch completes and pops before the next begins.
5. There are only $n + 1$ distinct arguments. With a cache each is computed once, with constant work, and every repeat call is a lookup.
6. $O(\log n)$ multiplications. With two recursive calls per level it satisfies $T(n) = 2T(n/2) + O(1)$, a tree with about $n$ nodes, so $O(n)$.
7. Each slice copies the remaining elements, costing $O(n)$ per call. Over $n$ calls that is $O(n^2)$ time, and since the copies are alive on the stack at the same time, $O(n^2)$ space. Passing an index avoids it.
8. The "up" line of each call runs only after its recursive call has completely finished. The deepest call finishes first, so the lines appear from the innermost call outwards.
9. A loop is enough when there is a single recursive call and nothing is done after it (a tail call), or the pending work can be carried in an accumulator. With several recursive calls, or work that must happen after a call returns, you need a stack to remember what is left to do.
10. $2^n - 1$ moves. The recursion depth is $n$.
:::

## Suggested problems

- [509. Fibonacci Number](https://leetcode.com/problems/fibonacci-number/): write it recursively, memoized and iteratively.
- [344. Reverse String](https://leetcode.com/problems/reverse-string/)
- [206. Reverse Linked List](https://leetcode.com/problems/reverse-linked-list/): both ways.
- [21. Merge Two Sorted Lists](https://leetcode.com/problems/merge-two-sorted-lists/): the recursive version is three lines.
- [50. Pow(x, n)](https://leetcode.com/problems/powx-n/)
- [70. Climbing Stairs](https://leetcode.com/problems/climbing-stairs/)
- [24. Swap Nodes in Pairs](https://leetcode.com/problems/swap-nodes-in-pairs/)
- [394. Decode String](https://leetcode.com/problems/decode-string/): recursion on nested structure, or an explicit stack.
- [779. K-th Symbol in Grammar](https://leetcode.com/problems/k-th-symbol-in-grammar/)
- [341. Flatten Nested List Iterator](https://leetcode.com/problems/flatten-nested-list-iterator/)

## Further reading

- [Tech Interview Handbook: Recursion cheatsheet](https://www.techinterviewhandbook.org/algorithms/recursion/) (MIT license).
- [MIT OpenCourseWare 6.006, Spring 2020](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/): lecture 15 presents recursive algorithm design as a framework, starting from Fibonacci.
- [Python documentation: `sys.setrecursionlimit`](https://docs.python.org/3/library/sys.html#sys.setrecursionlimit) and [`functools.cache`](https://docs.python.org/3/library/functools.html#functools.cache).
