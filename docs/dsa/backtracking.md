---
title: "Backtracking"
description: "Systematic search over a tree of choices: choose, explore, undo. Subsets, permutations, combinations, duplicates, pruning and constraint problems."
seoTitle: "Backtracking: subsets, permutations and pruning"
---

# Backtracking

**Backtracking** is a search technique that builds a solution one choice at a time, explores each choice recursively and undoes it before trying the next (choose, explore, undo). It generates subsets, permutations and combinations and solves constraint problems such as N-Queens.

## Where this fits

Some problems ask for **every** arrangement of something, or for **one** arrangement that satisfies a set of rules: all subsets of a set, all orderings of a list, a valid placement of queens, a path through a grid that spells a word. Usually no formula produces the answers directly. What you can do is build a candidate one decision at a time and, the moment a partial candidate cannot possibly work, abandon it and try the next option. That is **backtracking**.

It is [recursion](./recursion) applied to a **tree of choices**. Everything from that chapter is used here: the call stack remembers where you are, the recursion tree is the search space, and "time is the size of the tree, space is its height" gives the cost. It also depends on [References, copies and mutation](../python/references-and-copies#why-path-matters-in-backtracking), because the search keeps one partial solution and edits it in place.

Backtracking is the general-purpose tool of last resort. It is exponential, and often nothing better exists: [NP-hard problem families](./np-hard) explains why. The chapters after this one are largely about doing better when the problem has extra structure. [Dynamic programming](./dynamic-programming) removes repeated subproblems, [greedy algorithms](./greedy-and-intervals) avoid searching at all, and [branch and bound](./branch-and-bound) prunes the same tree far more aggressively.

## The decision tree

Take the problem of listing all subsets of `[1, 2, 3]`. Building a subset means making one decision per element: is it in or out? Draw the decisions as a tree. Each level handles one element, each branch is one choice, and each leaf is a finished subset.

<figure>
<svg viewBox="0 0 410 230" width="410" role="img" aria-label="Binary decision tree for the subsets of 1, 2, 3 with eight leaves">
  <g fill="none" stroke="currentColor" stroke-width="1.2">
    <path d="M205 28 L105 66 M205 28 L305 66"/>
    <path d="M105 82 L55 124 M105 82 L155 124 M305 82 L255 124 M305 82 L355 124"/>
    <path d="M55 140 L30 186 M55 140 L80 186 M155 140 L130 186 M155 140 L180 186 M255 140 L230 186 M255 140 L280 186 M355 140 L330 186 M355 140 L380 186"/>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle">
    <text x="205" y="24">[ ]</text>
    <text x="105" y="80">[1]</text><text x="305" y="80">[ ]</text>
    <text x="55" y="138">[1,2]</text><text x="155" y="138">[1]</text><text x="255" y="138">[2]</text><text x="355" y="138">[ ]</text>
    <text x="30" y="200">[1,2,3]</text><text x="80" y="214">[1,2]</text><text x="130" y="200">[1,3]</text><text x="180" y="214">[1]</text><text x="230" y="200">[2,3]</text><text x="280" y="214">[2]</text><text x="330" y="200">[3]</text><text x="380" y="214">[ ]</text>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="11" text-anchor="middle">
    <text x="140" y="44">take 1</text><text x="272" y="44">skip 1</text>
    <text x="24" y="104" text-anchor="start">2?</text><text x="24" y="164" text-anchor="start">3?</text>
  </g>
</svg>
<figcaption>Each level decides one element: left branch takes it, right branch skips it. Three decisions with two options each give 2 × 2 × 2 = 8 leaves, one per subset.</figcaption>
</figure>

Backtracking is a **depth-first walk of this tree**. Go down one branch as far as possible, record the result at the leaf, step back up one level, and take the next branch. The tree is never built in memory. It exists only as the pattern of recursive calls, and at any moment the program holds just the current root-to-node path.

## Choose, explore, undo

The walk keeps a single list, `path`, holding the choices made so far. Each recursive call does three things for each option available to it:

1. **Choose:** add the option to `path`.
2. **Explore:** recurse to make the remaining decisions.
3. **Undo:** remove the option from `path`, so the next option starts from a clean state.

```python
def subsets(nums):
    result, path = [], []

    def decide(i):
        if i == len(nums):                 # every element decided: a leaf
            result.append(path[:])         # record a COPY
            return
        path.append(nums[i])               # choose: take nums[i]
        decide(i + 1)                      # explore
        path.pop()                         # undo
        decide(i + 1)                      # the other option: skip nums[i]

    decide(0)
    return result


assert subsets([1, 2, 3]) == [[1, 2, 3], [1, 2], [1, 3], [1], [2, 3], [2], [3], []]
assert subsets([]) == [[]]
```

The output order is exactly the leaves of the figure from left to right.

**Why the undo step is needed.** There is one `path` list shared by all the calls. When `decide(i + 1)` returns, `path` must look exactly as it did before the "choose" step, or the "skip" branch would start with `nums[i]` still in it. The invariant that makes the whole technique work is:

> When a call returns, it has left `path` exactly as it found it.

If every call keeps that promise, then by induction every call can rely on it for the calls it makes. The undo is what keeps the promise.

**Why the copy is needed.** `result.append(path)` would store a reference to the one shared list, which is empty again by the time the search finishes. `path[:]` stores a snapshot. This is the bug described in [References, copies and mutation](../python/references-and-copies#why-path-matters-in-backtracking), and its symptom is a result full of empty or identical lists.

**Why it finds everything exactly once.** Each subset corresponds to exactly one sequence of take-or-skip decisions, which is exactly one root-to-leaf path. A depth-first walk visits every leaf once. So nothing is missed and nothing is repeated.

## The two loop forms

There are two standard ways to organize the recursion for subset-like problems. They produce the same answers with differently shaped trees, and knowing both matters because each extends naturally to different problems.

### Form 1: one decision per element (take or skip)

This is the `subsets` function above. The call `decide(i)` settles element `i` and makes at most two recursive calls. Results are recorded only at the leaves. The recursion depth is always exactly $n$, however small the subset.

### Form 2: choose the next element with a loop

Here the question each call asks is different: "which element do I add **next**?". The call receives a `start` index and loops over the candidates from `start` onwards. Every node of the tree is a valid subset, so the result is recorded on entry, at every call.

```python
def subsets_loop(nums):
    result, path = [], []

    def extend(start):
        result.append(path[:])             # every node is an answer
        for i in range(start, len(nums)):
            path.append(nums[i])           # choose nums[i] as the next element
            extend(i + 1)                  # later picks must come from after i
            path.pop()                     # undo

    extend(0)
    return result


assert subsets_loop([1, 2, 3]) == [[], [1], [1, 2], [1, 2, 3], [1, 3], [2], [2, 3], [3]]
assert sorted(subsets_loop([1, 2, 3])) == sorted(subsets([1, 2, 3]))
```

<figure>
<svg viewBox="0 0 410 190" width="410" role="img" aria-label="Loop-form tree for subsets of 1, 2, 3 where every node is a subset">
  <g fill="none" stroke="currentColor" stroke-width="1.2">
    <path d="M205 28 L85 66 M205 28 L245 66 M205 28 L350 66"/>
    <path d="M85 82 L50 120 M85 82 L130 120 M245 82 L245 120"/>
    <path d="M50 136 L50 168"/>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle">
    <text x="205" y="24">[ ]</text>
    <text x="85" y="80">[1]</text><text x="245" y="80">[2]</text><text x="350" y="80">[3]</text>
    <text x="50" y="134">[1,2]</text><text x="130" y="134">[1,3]</text><text x="245" y="134">[2,3]</text>
    <text x="50" y="182">[1,2,3]</text>
  </g>
</svg>
<figcaption>The same eight subsets with the loop form. Every node is an answer, and the depth of a node equals the size of its subset.</figcaption>
</figure>

**Why `start` prevents duplicates.** Passing `i + 1` means elements are always added in increasing index order. The subset `{1, 3}` can therefore be built only as "1 then 3", never as "3 then 1". Each subset has exactly one increasing order, so it appears exactly once.

### Comparing the two

| | Form 1: take or skip | Form 2: loop from `start` |
|---|---|---|
| A call decides | whether element `i` is in | which element comes next |
| Branches per call | 2 | up to $n$ |
| Answers recorded | at leaves | at every node |
| Recursion depth | always $n$ | size of the current subset |
| Tree nodes for subsets | $2^{n+1} - 1$ | $2^n$ |

Both do the same order of work. The practical differences:

- **Depth.** Form 1 always goes $n$ levels deep. Form 2 goes only as deep as the number of elements chosen. When you are choosing 3 items out of 5,000, form 1 needs 5,000 stack frames and hits Python's [recursion limit](./recursion#the-stack-is-finite), while form 2 needs 3.
- **Fit.** Form 1 is the natural shape when each item has a small fixed set of options (in or out, one of several groups) and it converts directly into dynamic programming over "index and state". Form 2 is the natural shape for combinations, for skipping duplicates and for anything where you pick "the next piece".

## Combinations

Choosing `k` items out of `n`, where order does not matter, is form 2 with a size limit. It also shows the first example of **pruning**: stopping a branch early because it cannot lead to an answer.

```python
def combinations(n, k):
    """All k-element subsets of 1..n."""
    result, path = [], []

    def extend(start):
        if len(path) == k:
            result.append(path[:])
            return
        need = k - len(path)
        for x in range(start, n - need + 2):   # stop while enough numbers remain
            path.append(x)
            extend(x + 1)
            path.pop()

    extend(1)
    return result


assert combinations(4, 2) == [[1, 2], [1, 3], [1, 4], [2, 3], [2, 4], [3, 4]]
assert len(combinations(6, 3)) == 20
assert combinations(3, 3) == [[1, 2, 3]]
```

The loop bound `n - need + 2` is the pruning. If we still need `need` numbers, the next one can be at most `n - need + 1`, or there will not be enough larger numbers left to finish. Looping all the way to `n` would still give correct output, but it would explore branches that are certain to die. The number of answers is the binomial coefficient $\binom{n}{k}$.

## Permutations

A permutation uses every element, and order matters. Now any unused element may come next, not only later ones, so there is no `start`. Instead we track which elements are already in the path.

```python
def permutations(nums):
    result, path = [], []
    used = [False] * len(nums)

    def extend():
        if len(path) == len(nums):
            result.append(path[:])
            return
        for i in range(len(nums)):
            if used[i]:
                continue
            used[i] = True                 # choose
            path.append(nums[i])
            extend()                       # explore
            path.pop()                     # undo, in reverse order
            used[i] = False

    extend()
    return result


assert permutations([1, 2, 3]) == [
    [1, 2, 3], [1, 3, 2], [2, 1, 3], [2, 3, 1], [3, 1, 2], [3, 2, 1]]
assert permutations([]) == [[]]
```

The state now has two parts, `path` and `used`, and **both** must be restored. The undo step has to reverse everything the choose step did. The first level has $n$ options, the next $n - 1$, and so on, giving $n \times (n-1) \times \dots \times 1 = n!$ leaves.

The difference between the three classic problems is only in which candidates a call may pick from:

| Problem | Candidates at each step | Number of results |
|---|---|---|
| Subsets | elements after the last one chosen | $2^n$ |
| Combinations of size $k$ | the same, stop at size $k$ | $\binom{n}{k}$ |
| Permutations | any element not yet used | $n!$ |

## Reusing elements, and a target

Find all combinations of numbers from `candidates` that add up to `target`, where a number may be used any number of times. Two changes to form 2: recurse with `i` instead of `i + 1` (so the same number can be chosen again), and carry the remaining total.

```python
def combination_sum(candidates, target):
    candidates = sorted(candidates)
    result, path = [], []

    def extend(start, remaining):
        if remaining == 0:
            result.append(path[:])
            return
        for i in range(start, len(candidates)):
            if candidates[i] > remaining:
                break                      # sorted: every later candidate is too big as well
            path.append(candidates[i])
            extend(i, remaining - candidates[i])   # i, not i + 1: reuse allowed
            path.pop()

    extend(0, target)
    return result


assert combination_sum([2, 3, 6, 7], 7) == [[2, 2, 3], [7]]
assert combination_sum([2, 3, 5], 8) == [[2, 2, 2, 2], [2, 3, 3], [3, 5]]
assert combination_sum([5], 3) == []
```

Sorting first makes the pruning stronger: once one candidate exceeds what remains, all later ones do too, so `break` ends the whole loop where `continue` would only skip one option. Passing `remaining` down as a parameter means there is nothing to undo for it. Each call has its own copy in its own stack frame.

## Handling duplicate values

If the input contains repeated values, the methods above produce repeated results. For `[1, 2, 2]`, the subset `[1, 2]` would appear twice, once for each 2. Collecting results in a set would hide the problem while still doing all the wasted work. The better fix prevents duplicates from being generated.

**Sort, then at each level of the tree, never start two branches with the same value.**

```python
def subsets_with_duplicates(nums):
    nums = sorted(nums)                    # equal values become adjacent
    result, path = [], []

    def extend(start):
        result.append(path[:])
        for i in range(start, len(nums)):
            if i > start and nums[i] == nums[i - 1]:
                continue                   # same value already tried at this level
            path.append(nums[i])
            extend(i + 1)
            path.pop()

    extend(0)
    return result


assert subsets_with_duplicates([2, 1, 2]) == [[], [1], [1, 2], [1, 2, 2], [2], [2, 2]]
```

**Why the condition is `i > start` and not `i > 0`.** The check must only block a repeated value as a **sibling** choice (a second branch from the same node), not as a **child** choice (going deeper). With `nums = [1, 2, 2]`, the subset `[1, 2, 2]` needs the second 2 to be added in a deeper call, where it is the first candidate of its loop (`i == start`). That is allowed. What is blocked is starting a second branch with 2 at the same level, after the branch starting with the first 2 has already explored everything a 2 in that position can lead to.

**Why it is correct.** Among several equal values, this rule always uses the leftmost available copies. A result with two 2s is built only from the first two copies, in order. Every distinct multiset has exactly one such "leftmost" construction, so each appears once.

The same idea works for permutations of a list with repeats:

```python
def unique_permutations(nums):
    nums = sorted(nums)
    result, path = [], []
    used = [False] * len(nums)

    def extend():
        if len(path) == len(nums):
            result.append(path[:])
            return
        for i in range(len(nums)):
            if used[i]:
                continue
            if i > 0 and nums[i] == nums[i - 1] and not used[i - 1]:
                continue                   # use equal values only in left-to-right order
            used[i] = True
            path.append(nums[i])
            extend()
            path.pop()
            used[i] = False

    extend()
    return result


assert unique_permutations([1, 1, 2]) == [[1, 1, 2], [1, 2, 1], [2, 1, 1]]
```

## Pruning with constraints

So far almost every branch led to an answer. Backtracking earns its name on problems with **constraints**, where most branches are dead ends. The rule is to check constraints **as early as possible**: a partial solution that already breaks a rule cannot be repaired by adding more to it, so the entire subtree below it can be skipped. Cutting a branch near the root removes an exponential amount of work.

### Generating balanced parentheses

List every valid arrangement of `n` pairs of parentheses. There are $2^{2n}$ strings of length $2n$, and most are invalid. Do not generate them and filter. Build only prefixes that can still be completed, using two rules:

- An opening bracket may be added while fewer than `n` have been used.
- A closing bracket may be added only if it has an unmatched opener to close.

```python
def generate_parentheses(n):
    result, path = [], []

    def extend(opened, closed):
        if len(path) == 2 * n:
            result.append("".join(path))
            return
        if opened < n:
            path.append("(")
            extend(opened + 1, closed)
            path.pop()
        if closed < opened:
            path.append(")")
            extend(opened, closed + 1)
            path.pop()

    extend(0, 0)
    return result


assert generate_parentheses(1) == ["()"]
assert generate_parentheses(3) == ["((()))", "(()())", "(())()", "()(())", "()()()"]
assert len(generate_parentheses(4)) == 14
```

Because both rules are enforced at every step, every path that reaches length $2n$ is valid. No dead ends are explored at all. For $n = 4$ that is 14 results out of 256 raw strings.

### N-Queens

Place `n` queens on an `n` by `n` board so that no two share a row, column or diagonal. Place one queen per row, which settles the row rule by construction. For each row, try each column, and reject it immediately if the column or either diagonal is already taken.

Diagonals have a neat description: on a diagonal running down and to the right, `row - col` is the same for every square, and on one running down and to the left, `row + col` is. So three [sets](./arrays-and-hashing) give $O(1)$ conflict checks.

```python
def solve_n_queens(n):
    """Returns every solution as a list where solution[row] is the queen's column."""
    result, cols_in_path = [], []
    cols, diag, anti = set(), set(), set()

    def place(row):
        if row == n:
            result.append(cols_in_path[:])
            return
        for col in range(n):
            if col in cols or (row - col) in diag or (row + col) in anti:
                continue                             # attacked: prune this branch
            cols.add(col); diag.add(row - col); anti.add(row + col)     # choose
            cols_in_path.append(col)
            place(row + 1)                                              # explore
            cols_in_path.pop()                                          # undo all four
            cols.remove(col); diag.remove(row - col); anti.remove(row + col)

    place(0)
    return result


assert solve_n_queens(4) == [[1, 3, 0, 2], [2, 0, 3, 1]]
assert len(solve_n_queens(6)) == 4
assert len(solve_n_queens(8)) == 92
assert solve_n_queens(2) == [] and solve_n_queens(3) == []
```

Without pruning there are $8^8 \approx 16.8$ million ways to put one queen in each row of a chessboard. With pruning, the search visits a few thousand partial placements to find all 92 solutions.

### Searching a grid

Does a word appear in a grid of letters as a path of adjacent cells (up, down, left, right), using no cell twice? The "choice" at each step is which neighbour to move to. The "undo" is unmarking the cell so that other paths may use it.

```python
def word_exists(board, word):
    rows, cols = len(board), len(board[0])

    def search(r, c, k):
        """Can word[k:] be traced starting at cell (r, c)?"""
        if k == len(word):
            return True
        if not (0 <= r < rows and 0 <= c < cols) or board[r][c] != word[k]:
            return False
        saved = board[r][c]
        board[r][c] = "#"                            # choose: mark as used on this path
        found = (search(r + 1, c, k + 1) or search(r - 1, c, k + 1)
                 or search(r, c + 1, k + 1) or search(r, c - 1, k + 1))
        board[r][c] = saved                          # undo
        return found

    return any(search(r, c, 0) for r in range(rows) for c in range(cols))


letters = [list("ABCE"), list("SFCS"), list("ADEE")]
assert word_exists(letters, "ABCCED")
assert word_exists(letters, "SEE")
assert not word_exists(letters, "ABCB")              # would need to reuse the B
assert letters[0] == list("ABCE")                    # the board was restored
```

This is a **decision** problem ("is there any solution?") instead of an enumeration, so it returns as soon as one path succeeds. The `or` chain stops at the first `True`. Note that the undo still runs before returning, so the board is left as it was found.

## The general template

```python-norun
def backtrack(state):
    if state is a complete solution:
        record a copy of it (or return True)
        return
    for choice in choices available from state:
        if choice breaks a constraint:
            continue                 # prune
        apply choice to state        # choose
        backtrack(state)             # explore
        remove choice from state     # undo
```

To design a backtracking solution, answer four questions:

1. **What is a partial solution?** What does `path` (and any helper state) hold?
2. **What are the choices** from a given partial solution? This determines the loop.
3. **When is it complete?** That is the base case.
4. **What can be rejected early?** That is the pruning, and it decides whether the search is practical.

There is an alternative to "choose then undo": pass a **new** value to each call (`path + [x]`, a new string, a new tuple) and never mutate. Then there is nothing to undo and nothing to copy at the end, at the cost of $O(n)$ copying per call. Either style is fine. Mixing them in one function is how bugs appear.

## What it costs

Time is the number of nodes in the search tree multiplied by the work per node, plus the cost of copying each result.

| Problem | Results | Time |
|---|---|---|
| Subsets | $2^n$ | $O(n \cdot 2^n)$ |
| Combinations | $\binom{n}{k}$ | $O(k \cdot \binom{n}{k})$ |
| Permutations | $n!$ | $O(n \cdot n!)$ |

The extra factor of $n$ (or $k$) is the copy made for each result. Auxiliary space is $O(n)$: the recursion depth plus the path. The output itself is of course exponential.

**These costs cannot be improved for enumeration,** because the output is that large: there really are $2^n$ subsets, and writing each one down takes time. An algorithm cannot run faster than it takes to print its answer. For $n = 20$, $2^n$ is about a million, which is fine. $20!$ is about $2.4 \times 10^{18}$, which is not. The [complexity budget](./optimizing-code#_1-input-size-gives-you-a-complexity-budget) reflects this: exponential methods are for inputs of a few dozen at most.

For constraint problems the worst case is still exponential, but pruning often makes typical instances fast. Pruning changes how much of the tree you visit. It does not change the size of the tree.

When a problem asks only to **count** the solutions or find the **best** one, and different paths lead to the same remaining subproblem, enumeration is wasteful. That is the signal for [dynamic programming](./dynamic-programming). Counting the subsets that sum to a target does not require listing them.

## Common traps

- **Recording `path` instead of a copy.** Every stored result ends up as the same, finally empty, list.
- **Forgetting to undo,** or undoing only part of the state. Whatever "choose" changed (`path`, `used`, sets, a board cell), "undo" must restore, including on early-return paths.
- **Recursing with `start + 1` instead of `i + 1`** in form 2. This produces duplicates and wrong results. The next start depends on the element just chosen.
- **`i + 1` versus `i`.** `i + 1` means each element is used at most once. `i` allows reuse.
- **The duplicate-skip condition.** It is `i > start` for combinations and subsets, and it only works on **sorted** input.
- **Deduplicating with a set afterwards.** It gives the right output and still does all the redundant work.
- **Checking constraints only at the leaves.** Generate-then-filter explores the full tree. Check as soon as a choice is made.
- **Rebinding instead of mutating.** `path = path + [x]` inside a nested function creates a new local and leaves the shared list alone. Then the `pop()` that follows removes the wrong thing.
- **Recursion depth with form 1** on long inputs. The depth is always $n$.
- **Expecting it to scale.** If $n$ can be 1,000, exponential search is the wrong approach, and the problem has structure you have not used yet.

## Explain it simply

Backtracking is how you solve a maze with a pencil. At each junction you pick a corridor and walk down it. If you hit a dead end, you walk back to the last junction and try the next corridor. You keep doing that until you find the exit or have tried everything. The crucial habit is **going back to the junction** exactly as you left it, so that the next attempt starts fresh.

A combination lock with three dials works the same way. To try every code, you set the first dial, then for that setting try every position of the second dial, and for each of those every position of the third. When the third dial has been through all its positions, you step the second dial on by one and start the third again. You are walking through a branching tree of choices, one branch at a time, and never need to remember more than the current setting.

The clever part is giving up early. If you are filling in a sudoku and the number you just wrote already clashes with its row, there is no point filling in the rest of the grid to find out it fails. You erase it at once and try the next number. One early "this cannot work" saves you from checking the millions of ways the rest of the grid could have been completed.

It is still slow for big problems, because the number of possibilities multiplies with every extra choice: ten yes-or-no decisions give about a thousand combinations, twenty give about a million, and sixty give more than you could check in a lifetime. Backtracking does not make that number smaller. It makes sure you look at each possibility at most once and skip the ones that are obviously hopeless.

## Practice questions

1. What are the three steps performed for each option in backtracking, and why is the third one necessary?
2. Why must a result be recorded as `path[:]` and not `path`?
3. Describe the two loop forms for generating subsets. What is the recursion depth of each?
4. In the loop form, why does passing `i + 1` to the recursive call prevent `[1, 3]` and `[3, 1]` from both appearing?
5. How do the candidate sets differ between subsets, combinations and permutations?
6. Explain the condition `if i > start and nums[i] == nums[i - 1]: continue`. Why `i > start` and not `i > 0`?
7. In `combination_sum`, why does sorting allow `break` where otherwise only `continue` would be valid?
8. How many subsets and how many permutations does a list of 10 distinct elements have? What is the time complexity of generating each?
9. In N-Queens, why can each diagonal be identified by `row - col` or `row + col`?
10. Why does pruning near the root of the tree matter more than pruning near the leaves?

::: details Answers
1. Choose (add the option to the partial solution), explore (recurse), undo (remove it). The undo is needed because a single shared `path` is mutated in place, and the next option must start from the same state the previous one started from.
2. `path` is one list that keeps changing. Appending it stores a reference, so every stored result reflects its final state, which is empty. `path[:]` stores a snapshot of its contents at that moment.
3. Form 1 decides for each element in turn whether to take or skip it: two branches per call, answers at the leaves, depth always $n$. Form 2 loops over which element to add next, starting after the last one chosen: every node is an answer, and the depth equals the size of the current subset.
4. Elements can then only be added in increasing index order. `[1, 3]` is reachable (3 comes after 1), while `[3, 1]` would require choosing an earlier index after a later one, which the `start` bound forbids.
5. Subsets and combinations pick from elements after the last one chosen (combinations stop at size $k$). Permutations pick from any element not already in the path, tracked with a `used` array.
6. After sorting, equal values are adjacent. The condition skips a value equal to the previous candidate at the same level, because the branch starting with that value has already been explored. `i > start` restricts the check to siblings within one loop. With `i > 0` it would also block taking the second of two equal values in a deeper call, losing results such as `[1, 2, 2]`.
7. With candidates in increasing order, once one candidate exceeds the remaining target, every later candidate does too, so the rest of the loop is useless. Unsorted, a later candidate might still be small enough.
8. $2^{10} = 1024$ subsets and $10! = 3{,}628{,}800$ permutations. Generating them costs $O(n \cdot 2^n)$ and $O(n \cdot n!)$, the extra $n$ being the copy of each result.
9. Moving one step down-right adds 1 to both row and column, so their difference is unchanged along that diagonal. Moving one step down-left adds 1 to the row and subtracts 1 from the column, so their sum is unchanged.
10. A node near the root has an exponentially large subtree beneath it. Cutting it removes all of that work at once. Cutting near a leaf saves only a few nodes.
:::

## Suggested problems

Enumeration:

- [78. Subsets](https://leetcode.com/problems/subsets/)
- [77. Combinations](https://leetcode.com/problems/combinations/)
- [46. Permutations](https://leetcode.com/problems/permutations/)
- [17. Letter Combinations of a Phone Number](https://leetcode.com/problems/letter-combinations-of-a-phone-number/)
- [39. Combination Sum](https://leetcode.com/problems/combination-sum/)

Duplicates:

- [90. Subsets II](https://leetcode.com/problems/subsets-ii/)
- [40. Combination Sum II](https://leetcode.com/problems/combination-sum-ii/)
- [47. Permutations II](https://leetcode.com/problems/permutations-ii/)

Constraints and pruning:

- [22. Generate Parentheses](https://leetcode.com/problems/generate-parentheses/)
- [131. Palindrome Partitioning](https://leetcode.com/problems/palindrome-partitioning/)
- [79. Word Search](https://leetcode.com/problems/word-search/)
- [51. N-Queens](https://leetcode.com/problems/n-queens/) (hard)
- [37. Sudoku Solver](https://leetcode.com/problems/sudoku-solver/) (hard)

## Further reading

- [Tech Interview Handbook: Recursion cheatsheet](https://www.techinterviewhandbook.org/algorithms/recursion/) (MIT license), which covers generating permutations, combinations and subsets.
- [Python documentation: `itertools`](https://docs.python.org/3/library/itertools.html): `combinations`, `permutations` and `product` are the library versions of the enumerations in this chapter.
- [Wikipedia: Backtracking](https://en.wikipedia.org/wiki/Backtracking), for the general formulation and its history.
- [Wikipedia: Eight queens puzzle](https://en.wikipedia.org/wiki/Eight_queens_puzzle), including the counts of solutions for each board size.
- In this book: [Branch and bound and pruning](./branch-and-bound) for stronger pruning, and [NP-hard problem families](./np-hard) for why exponential search is sometimes the best available.
