---
title: "Stacks and queues"
description: "Last-in-first-out and first-in-first-out: how stacks and queues work, why they fit nesting and waiting problems, and the monotonic stack and monotonic deque."
---

# Stacks and queues

A **stack** is last in, first out: you add and remove at the same end. A **queue** is first in, first out: you add at the back and remove from the front. Stacks fit nested structure such as brackets and recursion, queues fit waiting and breadth-first order.

## Where this fits

An [array](./arrays-and-hashing) lets you read and write anywhere. Stacks and queues are what you get when you deliberately **take that freedom away** and allow access at the ends only. That sounds like a loss, but the restriction is the point: it gives every operation $O(1)$ cost, and the order in which items come back out carries meaning.

- A **stack** returns the most recent item first. That is the right order for anything **nested**: brackets, function calls, undo.
- A **queue** returns the oldest item first. That is the right order for anything that **waits its turn**: tasks, requests, and exploring a graph level by level.

Both ideas run through the rest of the book. The call stack in [Recursion](./recursion) is a stack. Depth-first search uses a stack and breadth-first search uses a queue ([Graphs: BFS, DFS and grids](./graph-traversal)). The second half of this chapter covers the **monotonic** stack and deque, which answer "nearest larger element" and "maximum of a sliding window" in linear time, extending the [sliding window](./two-pointers-and-sliding-window) to summaries that cannot be updated by simple subtraction.

## Stacks

A stack supports three operations, all at one end called the **top**:

- **push:** put an item on top.
- **pop:** remove and return the top item.
- **peek:** look at the top item without removing it.

The order is **LIFO**: last in, first out.

<figure>
<svg viewBox="0 0 400 170" width="400" role="img" aria-label="A stack where items are pushed and popped at the top, and a queue where items enter at the back and leave at the front">
  <defs><marker id="sq1" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="50" y="60" width="70" height="28"/><rect x="50" y="88" width="70" height="28"/><rect x="50" y="116" width="70" height="28"/>
    <path d="M30 30 C30 55 45 60 60 58" marker-end="url(#sq1)"/>
    <path d="M110 58 C125 60 140 55 140 30" marker-end="url(#sq1)"/>
    <rect x="215" y="88" width="46" height="28"/><rect x="261" y="88" width="46" height="28"/><rect x="307" y="88" width="46" height="28"/>
    <path d="M395 102 L358 102" marker-end="url(#sq1)"/>
    <path d="M212 102 L180 102" marker-end="url(#sq1)"/>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="14" text-anchor="middle">
    <text x="85" y="79">c</text><text x="85" y="107">b</text><text x="85" y="135">a</text>
    <text x="238" y="107">a</text><text x="284" y="107">b</text><text x="330" y="107">c</text>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="30" y="22">push</text><text x="140" y="22">pop</text><text x="85" y="162">stack</text>
    <text x="378" y="92">in</text><text x="194" y="92">out</text><text x="284" y="162">queue</text>
    <text x="238" y="80">front</text><text x="330" y="80">back</text>
  </g>
</svg>
<figcaption>Both were filled with a, then b, then c. The stack gives back c first. The queue gives back a first.</figcaption>
</figure>

In Python a `list` is a stack. The end of the list is the top, so push and pop are the $O(1)$ operations from [Arrays, strings and hashing](./arrays-and-hashing#arrays).

```python
stack = []
stack.append("a")          # push
stack.append("b")
stack.append("c")
assert stack[-1] == "c"    # peek
assert stack.pop() == "c"  # pop: last in, first out
assert stack.pop() == "b"
assert stack == ["a"]
assert not []              # an empty list is falsy: `while stack:` loops until empty
```

### Why stacks fit nested structure

Consider checking that brackets are balanced: `([]{})` is fine, `([)]` is not. The rule is that a closing bracket must match the **most recent** opening bracket that is still unclosed. "Most recent still-open thing" is exactly what the top of a stack holds, as long as you push each opener and pop when it is closed.

```python
def is_balanced(s):
    closes = {")": "(", "]": "[", "}": "{"}
    stack = []
    for ch in s:
        if ch in closes:                              # a closing bracket
            if not stack or stack.pop() != closes[ch]:
                return False                          # nothing open, or the wrong kind
        else:
            stack.append(ch)                          # an opening bracket
    return not stack                                  # leftovers were never closed


assert is_balanced("([]{})") and is_balanced("")
assert not is_balanced("([)]")
assert not is_balanced("((")          # unclosed
assert not is_balanced(")")           # closes nothing
```

Trace for `([)]`:

| Char | Action | Stack after |
|---|---|---|
| `(` | push | `(` |
| `[` | push | `( [` |
| `)` | pop `[`, expected `(` | mismatch: return `False` |

Three separate things can go wrong, and the code has one check for each: a closer with an empty stack, a closer that does not match the top, and openers left over at the end.

The same reasoning explains why evaluating expressions uses a stack. In **postfix** notation (also called reverse Polish notation) each operator comes after its operands: `3 4 + 2 *` means $(3 + 4) \times 2$. An operator always applies to the two most recently completed values, so keep completed values on a stack.

```python
def eval_postfix(tokens):
    stack = []
    for tok in tokens:
        if tok in ("+", "-", "*", "/"):
            b = stack.pop()                 # the right operand was pushed last
            a = stack.pop()
            if tok == "+":
                stack.append(a + b)
            elif tok == "-":
                stack.append(a - b)
            elif tok == "*":
                stack.append(a * b)
            else:
                stack.append(int(a / b))    # divide, truncating toward zero
        else:
            stack.append(int(tok))
    return stack[0]


assert eval_postfix(["3", "4", "+", "2", "*"]) == 14
assert eval_postfix(["4", "13", "5", "/", "+"]) == 6
assert eval_postfix(["7", "-2", "/"]) == -3
```

And it is why programs themselves run on a stack: when function `f` calls `g`, `g` must finish before `f` can continue, so the most recently called function is always the first to return. [Recursion and the call stack](./recursion) builds on this.

### A stack that also knows its minimum

Can a stack report its smallest element in $O(1)$? Scanning is $O(n)$. Keeping one "current minimum" variable fails when the minimum is popped, because you would not know the next smallest.

The insight is that a stack only changes at the top, so **the minimum of everything below a given element never changes while that element is on the stack.** Store, with each element, the minimum of the stack at the moment it was pushed.

```python
class MinStack:
    def __init__(self):
        self.items = []            # (value, minimum of the stack up to here)

    def push(self, x):
        current_min = min(x, self.items[-1][1]) if self.items else x
        self.items.append((x, current_min))

    def pop(self):
        return self.items.pop()[0]

    def top(self):
        return self.items[-1][0]

    def get_min(self):
        return self.items[-1][1]


s = MinStack()
for x in (5, 3, 7, 3, 8):
    s.push(x)
assert s.get_min() == 3
s.pop(); s.pop()
assert s.get_min() == 3 and s.top() == 7
s.pop(); s.pop()
assert s.get_min() == 5
```

All operations are $O(1)$, for $O(n)$ extra space. The general lesson: a restricted structure makes it possible to cache extra information that would be impossible to maintain in a general one.

## Queues

A queue adds at the **back** and removes from the **front**: **FIFO**, first in, first out.

A Python `list` is a poor queue. Removing from the front with `pop(0)` shifts every remaining element, so it is $O(n)$. Use `collections.deque` (a double-ended queue, pronounced "deck"), which has $O(1)$ operations at both ends.

```python
from collections import deque

queue = deque()
queue.append("a")              # enqueue at the back
queue.append("b")
queue.append("c")
assert queue[0] == "a"         # peek at the front
assert queue.popleft() == "a"  # dequeue from the front: first in, first out
assert queue.popleft() == "b"
assert list(queue) == ["c"]

d = deque([1, 2, 3])
d.appendleft(0)                # a deque works at both ends
assert d.pop() == 3 and list(d) == [0, 1, 2]
```

| Operation | `list` | `deque` |
|---|---|---|
| Add or remove at the right end | $O(1)$ | $O(1)$ |
| Add or remove at the left end | $O(n)$ | $O(1)$ |
| Index in the middle | $O(1)$ | $O(n)$ |

**How a deque manages both ends.** A plain array has spare room only at its right end. A deque is built so that it has room at both: CPython uses a doubly linked chain of fixed-size blocks. Another classic design is a **circular buffer**, an array with a `head` index where "the next slot after the last" wraps around to slot 0, so removing from the front just moves `head` forward. Either way nothing has to shift. The price is slower access to the middle. Linked structures are the subject of [Linked lists](./linked-lists).

The main use of a queue in algorithms is **breadth-first search**: process things in the order they were discovered, so that everything one step away is handled before anything two steps away. That is covered in [Graphs: BFS, DFS and grids](./graph-traversal).

### A queue from two stacks

A stack reverses order. Reversing twice restores it. So two stacks make a queue: push onto an `inbox`, and when you need the oldest item, pour the inbox into an `outbox`, which leaves the oldest on top.

```python
class QueueFromStacks:
    def __init__(self):
        self.inbox = []
        self.outbox = []

    def enqueue(self, x):
        self.inbox.append(x)

    def dequeue(self):
        if not self.outbox:                    # refill only when empty
            while self.inbox:
                self.outbox.append(self.inbox.pop())
        return self.outbox.pop()


q = QueueFromStacks()
q.enqueue(1); q.enqueue(2); q.enqueue(3)
assert q.dequeue() == 1
q.enqueue(4)
assert [q.dequeue(), q.dequeue(), q.dequeue()] == [2, 3, 4]
```

A single `dequeue` can take $O(n)$ when it pours. But each element is pushed to the inbox once, moved to the outbox once and popped once: at most three stack operations in its whole life. So $n$ operations cost $O(n)$ in total, and each one is [amortized](./big-o#amortized-cost) $O(1)$. The refill must only happen when the outbox is empty. Pouring onto a non-empty outbox would put newer items above older ones.

## The monotonic stack

**Problem:** for each element, find the next element to its right that is larger. For `[2, 1, 5, 3]` the answers are `[5, 5, none, none]`. Brute force scans right from every position: $O(n^2)$.

Walk left to right and think about which elements are still **waiting** for their answer. Suppose two waiting elements are `a` and then, later, `b`, with `a < b`. That cannot happen: `b` is a larger element to the right of `a`, so `a` would already have its answer. Therefore the waiting elements, in order of position, are always **decreasing** (or equal). Now a new element `x` arrives:

- It is the answer for every waiting element smaller than `x`. Since the waiting elements are decreasing, those are exactly the most recent ones, at the top of a stack. Pop them all.
- Then `x` itself starts waiting. Push it. The stack is still decreasing.

```python
def next_greater(nums):
    """result[i] = the first value to the right of i that is larger than nums[i], or -1."""
    result = [-1] * len(nums)
    stack = []                                   # indices still waiting; their values decrease
    for i, x in enumerate(nums):
        while stack and nums[stack[-1]] < x:
            result[stack.pop()] = x              # x is the answer for that index
        stack.append(i)
    return result


assert next_greater([2, 1, 5, 3]) == [5, 5, -1, -1]
assert next_greater([4, 3, 2, 1]) == [-1, -1, -1, -1]
assert next_greater([1, 2, 3]) == [2, 3, -1]
```

Trace for `[2, 1, 5, 3]` (the stack is shown as values):

| `x` | Pops | Stack after | Answers set |
|---|---|---|---|
| 2 | none | `2` | |
| 1 | none | `2 1` | |
| 5 | 1, then 2 | `5` | both get 5 |
| 3 | none | `5 3` | |

**Why it is $O(n)$.** There is a `while` inside a `for`, but each index is pushed exactly once and popped at most once. Total work is at most $2n$ stack operations. This is the same accounting as the two-stack queue.

The stack stores **indices**, not values, because indices give you both the value (`nums[i]`) and the distance. Distance is what this variant needs: how many days until a warmer day?

```python
def days_until_warmer(temps):
    result = [0] * len(temps)
    stack = []
    for i, t in enumerate(temps):
        while stack and temps[stack[-1]] < t:
            j = stack.pop()
            result[j] = i - j
        stack.append(i)
    return result


assert days_until_warmer([73, 74, 75, 71, 69, 72, 76, 73]) == [1, 1, 4, 2, 1, 1, 0, 0]
```

The four variants (next or previous, greater or smaller) differ only in the comparison and the direction. A decreasing stack finds next greater elements. An increasing stack finds next smaller ones. And whatever remains under an element when it is pushed is its **previous** greater (or smaller) element, so one pass can produce both sides.

### Largest rectangle in a histogram

A harder problem that reduces to "nearest smaller on both sides". Given bar heights, find the largest rectangle that fits under the bars. A rectangle that uses bar `i` at its full height can extend left and right until it meets a **shorter** bar. So for each bar we need the nearest shorter bar on each side.

With an increasing stack, both are available at the moment a bar is popped: the bar that pops it is the nearest shorter bar on its right, and the bar beneath it on the stack is the nearest shorter bar on its left.

```python
def largest_rectangle(heights):
    best = 0
    stack = []                                   # indices of bars with increasing heights
    for i, h in enumerate(heights + [0]):        # the final 0 pops everything left
        while stack and heights[stack[-1]] >= h:
            height = heights[stack.pop()]
            left = stack[-1] if stack else -1    # nearest shorter bar on the left
            best = max(best, height * (i - left - 1))
        stack.append(i)
    return best


assert largest_rectangle([2, 1, 5, 6, 2, 3]) == 10      # the bars 5 and 6, height 5, width 2
assert largest_rectangle([2, 4]) == 4
assert largest_rectangle([3, 3, 3]) == 9
assert largest_rectangle([]) == 0
```

The appended `0` is a **sentinel**: a fake last bar shorter than everything, which forces every remaining bar to be popped and measured so that no separate clean-up loop is needed.

## The monotonic deque: sliding window maximum

**Problem:** report the maximum of every window of size `k` as it slides across the array. A sliding window sum is easy because you can subtract what leaves. A maximum cannot be "un-maxed": when the maximum leaves the window, you need the runner-up.

Ask which elements could **ever** be a maximum in the future. If a newer element is at least as large as an older one, the older one is finished: the newer element will be in every future window that contains the older one, and it is at least as big. So keep only candidates that are **decreasing** from oldest to newest. Then:

- A new element removes smaller candidates from the **back** (they are now useless).
- The oldest candidate leaves from the **front** when it slides out of the window.
- The front is always the maximum of the current window.

Removal at both ends is why this needs a deque and not a stack.

```python
def sliding_window_max(nums, k):
    result = []
    window = deque()                              # indices; their values decrease
    for i, x in enumerate(nums):
        while window and nums[window[-1]] <= x:   # back: beaten by the newcomer
            window.pop()
        window.append(i)
        if window[0] <= i - k:                    # front: slid out of the window
            window.popleft()
        if i >= k - 1:
            result.append(nums[window[0]])
    return result


assert sliding_window_max([1, 3, -1, -3, 5, 3, 6, 7], 3) == [3, 3, 5, 5, 6, 7]
assert sliding_window_max([4], 1) == [4]
assert sliding_window_max([9, 8, 7, 6], 2) == [9, 8, 7]
```

Each index enters and leaves the deque at most once, so the whole thing is $O(n)$ time, with $O(k)$ space.

## Complexity summary

| Structure or technique | Operation cost | Notes |
|---|---|---|
| Stack (`list`) | push, pop, peek $O(1)$ | amortized for push |
| Queue (`deque`) | enqueue, dequeue $O(1)$ | |
| Min stack | all $O(1)$ | $O(n)$ extra space |
| Queue from two stacks | amortized $O(1)$ | worst single op $O(n)$ |
| Monotonic stack or deque | $O(n)$ for the whole pass | each index in and out once |

## Common traps

- **Popping from an empty stack.** `[].pop()` raises `IndexError`. Check `if stack` first, as in the `not stack or ...` test in `is_balanced`.
- **Forgetting the final check.** After the loop, a non-empty stack means unclosed openers.
- **Operand order.** For `a - b` and `a / b` the first value popped is the right operand.
- **Using `list.pop(0)` as a queue.** It is $O(n)$. Use `deque.popleft()`.
- **Storing values when you need indices** in a monotonic stack. Indices give you positions and distances, and the value is one lookup away.
- **`<` versus `<=` in monotonic structures.** It decides how ties behave. For "strictly greater", pop while the top is strictly smaller. Decide deliberately and test with equal elements.
- **Forgetting the leftovers.** Elements still on the stack at the end have no answer (keep the default) or need a sentinel to flush them.
- **Pouring into a non-empty outbox** in the two-stack queue, which scrambles the order.
- **Assuming the nested loop is quadratic,** or assuming it is not without the "each element is pushed and popped once" argument.
- **Python's division.** `//` floors toward negative infinity. If a problem wants truncation toward zero, use `int(a / b)`.

## Explain it simply

A **stack** is a pile of plates. You put a plate on top and you take a plate from the top. The last plate you put down is the first one you pick up. A **queue** is the line at a shop: you join at the back, and whoever has waited longest is served first.

Why would anyone want a pile that only lets you reach the top? Because some things naturally finish in the reverse of the order they started. Open a book, then open a second book to look something up, then a third: you have to close the third before going back to the second. The "back" button in a browser works the same way. Whenever tasks nest inside each other like that, a stack remembers exactly what to return to.

A queue is for fairness and for doing things in waves: handle everything that arrived first, then everything that arrived next.

The "monotonic" trick is about keeping only the candidates that could still matter. Picture people standing in a line, all looking to the right, each wanting to know who is the first taller person in front of them. When a very tall person arrives, everyone shorter who was still wondering gets their answer at once and can stop waiting. The people still waiting are always arranged tallest to shortest, so you only ever need to check the most recent of them. Each person joins the waiting group once and leaves it once, which is why the whole thing takes one pass.

## Practice questions

1. What do LIFO and FIFO mean, and which structure has which?
2. Why is a stack the right structure for matching brackets?
3. Name the three ways a bracket string can be invalid and where `is_balanced` catches each.
4. Why is `list.pop(0)` slow, and what should you use for a queue in Python?
5. In the two-stack queue, why is `dequeue` amortized $O(1)$ even though one call can take $O(n)$?
6. In `next_greater`, why are the waiting elements always in decreasing order?
7. Why is the monotonic stack pass $O(n)$ despite the nested loop?
8. Why does the sliding window maximum need a deque and not a stack?
9. In `MinStack`, why is it enough to store the minimum at the time of each push?
10. What does the appended `0` do in `largest_rectangle`?

::: details Answers
1. LIFO is last in, first out: a stack. FIFO is first in, first out: a queue.
2. A closing bracket must match the most recent opening bracket that is still open. A stack's top is always the most recent item not yet removed.
3. A closing bracket when nothing is open (`not stack`), a closing bracket of the wrong kind (`stack.pop() != closes[ch]`), and opening brackets never closed (`return not stack` at the end).
4. A list is a contiguous array, so removing index 0 shifts every other element left, $O(n)$. Use `collections.deque` with `popleft()`, which is $O(1)$.
5. Each element is pushed onto the inbox once, moved to the outbox once, and popped once. So $n$ enqueues and dequeues perform at most $3n$ stack operations in total, which is $O(1)$ per operation on average over any sequence.
6. If a waiting element were followed by a larger waiting element, the larger one would be a greater element to its right, so it would already have been answered and removed. Hence no waiting element is smaller than a later one.
7. Each index is pushed exactly once and popped at most once, so the inner loop runs at most $n$ times in total across the whole pass.
8. Candidates must be removed from the back (when a newer, larger element makes them useless) and from the front (when the oldest slides out of the window). A stack only allows removal at one end.
9. Elements below a given element cannot change while it is on the stack, so the minimum of the stack up to and including that element is fixed for as long as it is there. After a pop, the new top already holds the right minimum.
10. It is a sentinel bar shorter than all others. It forces every bar still on the stack to be popped and have its rectangle measured, so no extra loop is needed after the main one.
:::

## Suggested problems

Stacks and queues:

- [20. Valid Parentheses](https://leetcode.com/problems/valid-parentheses/)
- [155. Min Stack](https://leetcode.com/problems/min-stack/)
- [150. Evaluate Reverse Polish Notation](https://leetcode.com/problems/evaluate-reverse-polish-notation/)
- [232. Implement Queue using Stacks](https://leetcode.com/problems/implement-queue-using-stacks/)
- [394. Decode String](https://leetcode.com/problems/decode-string/)
- [71. Simplify Path](https://leetcode.com/problems/simplify-path/)

Monotonic stack and deque:

- [496. Next Greater Element I](https://leetcode.com/problems/next-greater-element-i/)
- [739. Daily Temperatures](https://leetcode.com/problems/daily-temperatures/)
- [901. Online Stock Span](https://leetcode.com/problems/online-stock-span/)
- [853. Car Fleet](https://leetcode.com/problems/car-fleet/)
- [84. Largest Rectangle in Histogram](https://leetcode.com/problems/largest-rectangle-in-histogram/) (hard)
- [239. Sliding Window Maximum](https://leetcode.com/problems/sliding-window-maximum/) (hard)

## Further reading

- [Tech Interview Handbook: Stack](https://www.techinterviewhandbook.org/algorithms/stack/) and [Queue](https://www.techinterviewhandbook.org/algorithms/queue/) cheatsheets (MIT license).
- [Python documentation: `collections.deque`](https://docs.python.org/3/library/collections.html#collections.deque)
- [Python tutorial: Using lists as stacks and queues](https://docs.python.org/3/tutorial/datastructures.html#using-lists-as-stacks)
- [MIT OpenCourseWare 6.006, Spring 2020](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/): lecture 2 covers sequence data structures and amortization.
