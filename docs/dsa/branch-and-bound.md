---
title: "Branch and bound and pruning"
description: "Skipping most of an exponential search without losing the best answer: optimistic bounds, why they are safe, ordering, and LeetCode 1239 worked in full."
---

# Branch and bound and pruning

**Branch and bound** finds the exact best answer to an optimization problem without exploring every possibility. It searches a tree of partial solutions, bounds the best result each subtree could still contain, and discards any subtree whose bound cannot beat the best complete answer found so far.

## Where this fits

[Backtracking](./backtracking) walks a tree of decisions. For "find the best ..." problems that tree usually has an exponential number of nodes, and most of them are hopeless long before they are complete. **Pruning** means not walking into a subtree at all. **Branch and bound** is the most important kind of pruning for optimization problems: keep the best complete answer found so far, compute an optimistic estimate of what a subtree could achieve, and skip the subtree when even the optimistic estimate cannot beat what you already have.

This is step 3 of the checklist in [Optimizing unfamiliar code](./optimizing-code), "is there pointless work?", applied to search. It uses [bitmasks](./bit-manipulation) for cheap estimates, it is the practical tool for the problems in [NP-hard problem families](./np-hard), and its core idea reappears as the admissible heuristic of A* search in [AI: search](../coursework/cs-6364-artificial-intelligence).

## The four kinds of pruning

All pruning answers the same question, "can this subtree contain something I need?", with different evidence.

| Kind | Cut the branch when | Example |
|---|---|---|
| Feasibility | the partial answer already breaks a rule | two queens attack each other; the running sum passed the target |
| Bound | the best conceivable completion cannot beat the best answer so far | this chapter |
| Symmetry | an equivalent branch was already explored | skipping equal values at one node in [Subsets II](./backtracking) |
| Dominance | the same situation was reached before in an equal or better way | memoization, which leads to [dynamic programming](./dynamic-programming) |

Feasibility pruning needs no cleverness: check constraints as early as possible instead of at the leaves. The rest of this chapter is about bound pruning.

## The idea

Take a maximization problem. Three ingredients turn backtracking into branch and bound:

1. **Branch.** Split the problem into sub-searches, exactly as backtracking does: each choice is a branch.
2. **Incumbent.** Remember the value of the best complete answer seen so far. Call it `best`.
3. **Bound.** For any node, compute a number `ceiling(node)` that is **at least as large** as the value of every complete answer in that node's subtree.

The pruning rule is one line:

```text
if ceiling(node) <= best:
    skip this subtree
```

### Why this never loses the optimum

Let $v^*$ be the true optimal value. Suppose the rule skips a subtree $T$ at a moment when the incumbent is `best`. Every complete answer in $T$ has value at most `ceiling(T)`, which is at most `best`. So nothing in $T$ is strictly better than an answer the search has **already found**. Skipping $T$ can therefore never discard the only way of reaching a value above `best`. At the end, either the optimum was found directly, or every subtree that contained an optimal answer was skipped at a time when `best` was already $v^*$. In both cases the final `best` is $v^*$.

The proof uses exactly one property of the ceiling: it is never **below** the true best of the subtree. Such a bound is called **valid**, **optimistic** or **admissible**. A ceiling that is sometimes too low makes the algorithm return wrong answers. A ceiling that is too high is always safe, just less useful.

For a minimization problem everything flips: the bound is a **floor** (never above the true best of the subtree), and you prune when `floor(node) >= best`.

## Worked example: LeetCode 1239, from brute force to branch and bound

[1239. Maximum Length of a Concatenated String with Unique Characters](https://leetcode.com/problems/maximum-length-of-a-concatenated-string-with-unique-characters/). In short: from a list of lowercase words, choose some of them so that no letter appears twice across everything you chose, and make the total length as large as possible. The list has at most 16 words, which signals that an exponential search is expected.

This one problem uses every idea from [Backtracking](./backtracking), [Bit manipulation and bitmasks](./bit-manipulation) and this chapter, so it is worth building up in four steps.

### Step 1: plain backtracking with sets

Decide each word in turn: take it or skip it. The state is the index and the set of letters used so far. A word can be taken if it has no repeated letter of its own and shares no letter with what is already used.

```python
def max_length_sets(arr):
    best = 0

    def go(i, used):
        nonlocal best
        if i == len(arr):
            best = max(best, len(used))
            return
        letters = set(arr[i])
        if len(letters) == len(arr[i]) and not (letters & used):
            go(i + 1, used | letters)     # take: a NEW set, so there is nothing to undo
        go(i + 1, used)                   # skip: always tried, outside the if

    go(0, set())
    return best


assert max_length_sets(["un", "iq", "ue"]) == 4               # "uniq" or "ique"
assert max_length_sets(["cha", "r", "act", "ers"]) == 6       # "chaers" or "acters"
assert max_length_sets(["aa", "bb"]) == 0                     # both words repeat a letter
```

Two details:

- `used | letters` builds a new set for the callee, so the caller's `used` is never modified and no undo step is needed (see [References, copies and mutation](../python/references-and-copies)).
- The skip call is **not** inside an `else`. Skipping a word that fits is sometimes the right move.

Time: up to $2^n$ leaves, with set work proportional to the word length at each step, so roughly $O(2^n \cdot L)$.

### Step 2: shrink the input and switch to bitmasks

There are only 26 possible letters, so a set of letters fits in one integer: bit 0 means `a` is present, bit 1 means `b`, and so on. Then:

- `mask & other == 0` means the two sets share nothing.
- `mask | other` is the union.
- `mask.bit_count()` is the number of letters (Python 3.10+; `bin(mask).count("1")` before that).

Converting each word once, before the search, also lets us discard useless words. A word with a repeated letter can never be chosen. Two words with the same letters are interchangeable, so one copy is enough.

```python
def word_mask(word):
    """Bitmask of the word's letters, or 0 if a letter repeats."""
    mask = 0
    for ch in word:
        bit = 1 << (ord(ch) - ord("a"))
        if mask & bit:
            return 0                  # repeated letter: unusable
        mask |= bit
    return mask


assert word_mask("ace") == 0b10101
assert word_mask("aa") == 0


def max_length_masks(arr):
    masks = list({word_mask(w) for w in arr} - {0})   # dedupe, drop unusable words
    best = 0

    def go(start, used):
        nonlocal best
        best = max(best, used.bit_count())    # every node is a valid selection
        for j in range(start, len(masks)):    # which word do I add next?
            if masks[j] & used == 0:          # no shared letter
                go(j + 1, used | masks[j])

    go(0, 0)
    return best


assert max_length_masks(["un", "iq", "ue"]) == 4
assert max_length_masks(["cha", "r", "act", "ers"]) == 6
assert max_length_masks(["aa", "bb"]) == 0
```

This version uses the "pick the next item" loop form from [Backtracking](./backtracking) instead of take-or-skip. In the loop form, skipping a word is one more turn of the `for` loop, and a recursive call happens only when a word is **taken**. So the recursion depth is the number of words chosen, and that can never exceed 26 here, because every chosen word uses at least one new letter. The take-or-skip form would recurse once per word in the list, however few can be chosen. With 16 words either is fine. With thousands of words only the loop form stays under Python's recursion limit.

### Step 3: prune with a suffix-OR ceiling

Now the bound. At a node we know `used` (the letters taken so far) and that only words from index `j` on may still be added. A valid ceiling: pretend **every** remaining word can be added. The letters gained would be the union of the remaining masks, minus what is already used. Precompute `suffix[j]`, the OR of `masks[j:]`. Then

$$\text{ceiling} = \text{letters used} + \text{letters in } \texttt{suffix[j]} \text{ not yet used}$$

which is `used.bit_count() + (suffix[j] & ~used).bit_count()`, or more simply `(used | suffix[j]).bit_count()`. It is valid because any real completion adds a subset of the remaining words, and so a subset of those letters. In the language of the next section it is a relaxation: the rule "the remaining words must not overlap each other" has been dropped. It costs $O(1)$ per node after $O(n)$ setup.

```python
def max_length_pruned(arr):
    masks = sorted({word_mask(w) for w in arr} - {0}, key=int.bit_count, reverse=True)
    n = len(masks)
    suffix = [0] * (n + 1)                    # suffix[j] = OR of masks[j:]
    for j in range(n - 1, -1, -1):
        suffix[j] = suffix[j + 1] | masks[j]
    best = 0

    def go(start, used):
        nonlocal best
        best = max(best, used.bit_count())    # update the incumbent first
        for j in range(start, n):
            if (used | suffix[j]).bit_count() <= best:
                break                         # ceiling too low, and it only drops as j grows
            if masks[j] & used == 0:
                go(j + 1, used | masks[j])

    go(0, 0)
    return best


assert max_length_pruned(["un", "iq", "ue"]) == 4
assert max_length_pruned(["cha", "r", "act", "ers"]) == 6
assert max_length_pruned(["abcdefghijklmnopqrstuvwxyz"]) == 26
```

Three things make this work well:

- **The bound is optimistic**, so by the argument above pruning never removes the true answer.
- **`break`, not `continue`.** `suffix[j]` covers fewer words as `j` grows, so once the ceiling fails at `j` it fails for every later `j` at this node.
- **Sorting by bit count, largest first.** Long words are tried first, so a large `best` is found early, and a large `best` makes the ceiling test fail more often. Sorting does not change the answer, only how fast the search reaches it.

<!--FIG:bnb-tree-->
<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 326 236" width="326" role="img" aria-label="Search tree for four words where seven of ten nodes are pruned">
<defs><marker id="arrbnb1" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
<g fill="none" stroke="currentColor" stroke-width="1.5">
<path d="M171.0 38.0 L43.0 74.0"/>
<path d="M43.0 100.0 L43.0 136.0"/>
<path d="M171.0 38.0 L153.0 74.0" stroke-dasharray="4 3"/>
<path d="M153.0 100.0 L119.0 136.0" stroke-dasharray="4 3"/>
<path d="M119.0 162.0 L119.0 198.0" stroke-dasharray="4 3"/>
<path d="M153.0 100.0 L187.0 136.0" stroke-dasharray="4 3"/>
<path d="M171.0 38.0 L247.0 74.0" stroke-dasharray="4 3"/>
<path d="M247.0 100.0 L247.0 136.0" stroke-dasharray="4 3"/>
<path d="M171.0 38.0 L299.0 74.0" stroke-dasharray="4 3"/>
<rect x="156.0" y="12.0" width="30" height="26" rx="4"/>
<rect x="20.0" y="74.0" width="46" height="26" rx="4"/>
<rect x="12.0" y="136.0" width="62" height="26" rx="4" stroke-width="2.6"/>
<rect x="138.0" y="74.0" width="30" height="26" rx="4" stroke-dasharray="4 3"/>
<rect x="96.0" y="136.0" width="46" height="26" rx="4" stroke-dasharray="4 3"/>
<rect x="88.0" y="198.0" width="62" height="26" rx="4" stroke-dasharray="4 3"/>
<rect x="164.0" y="136.0" width="46" height="26" rx="4" stroke-dasharray="4 3"/>
<rect x="232.0" y="74.0" width="30" height="26" rx="4" stroke-dasharray="4 3"/>
<rect x="224.0" y="136.0" width="46" height="26" rx="4" stroke-dasharray="4 3"/>
<rect x="284.0" y="74.0" width="30" height="26" rx="4" stroke-dasharray="4 3"/>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle">
<text x="171.0" y="29.6">{}</text>
<text x="43.0" y="91.5">abcd</text>
<text x="43.0" y="153.6">abcdef</text>
<text x="153.0" y="91.5">ab</text>
<text x="119.0" y="153.6">abcd</text>
<text x="119.0" y="215.6">abcdef</text>
<text x="187.0" y="153.6">abef</text>
<text x="247.0" y="91.5">cd</text>
<text x="247.0" y="153.6">cdef</text>
<text x="299.0" y="91.5">ef</text>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" opacity="0.8">
</g>
</svg>
</div>
<figcaption>Words sorted largest first: <code>abcd</code>, <code>ab</code>, <code>cd</code>, <code>ef</code>. The first dive finds 6 letters (bold). All remaining words together hold only 6 distinct letters, so the dashed nodes are never visited.</figcaption>
</figure>
<!--/FIG-->

On the input `["ab", "cd", "abcd", "ef"]` the plain search visits all 10 compatible selections. With the bound and the largest word first it visits 3: it dives to `abcd` + `ef` = 6 letters, and then every other branch at the root has a ceiling of at most 6.

### Step 4: return the chosen words

A natural follow-up is "which words?". Keep each word next to its mask, track the current selection in `path`, and snapshot it whenever `best` improves.

```python
def best_selection(arr):
    by_mask = {}
    for w in arr:
        m = word_mask(w)
        if m:
            by_mask.setdefault(m, w)          # one representative word per letter set
    items = sorted(by_mask.items(), key=lambda item: item[0].bit_count(), reverse=True)
    n = len(items)
    suffix = [0] * (n + 1)
    for j in range(n - 1, -1, -1):
        suffix[j] = suffix[j + 1] | items[j][0]

    best = 0
    best_words = []
    path = []

    def go(start, used):
        nonlocal best, best_words
        if used.bit_count() > best:
            best = used.bit_count()
            best_words = path[:]              # snapshot, not a reference
        for j in range(start, n):
            if (used | suffix[j]).bit_count() <= best:
                break
            mask, word = items[j]
            if mask & used == 0:
                path.append(word)             # choose
                go(j + 1, used | mask)        # explore
                path.pop()                    # undo

    go(0, 0)
    return best, best_words


length, words = best_selection(["cha", "r", "act", "ers"])
assert length == 6 and len("".join(words)) == 6
assert len(set("".join(words))) == 6          # no repeated letter
```

`used` is an integer, which is immutable, so it needs no undo. `path` is a shared list, so it does. Mixing the two styles in one function is fine as long as you know which is which.

All four versions must agree on every input. Random small inputs find disagreements quickly (see [Unit testing in Python](../python/unit-testing)):

```python
def test_1239_versions_agree():
    import random
    rng = random.Random(7)
    for _ in range(300):
        arr = ["".join(rng.choice("abcdefgh") for _ in range(rng.randint(1, 4)))
               for _ in range(rng.randint(0, 9))]
        expected = max_length_sets(arr)
        assert max_length_masks(arr) == expected
        assert max_length_pruned(arr) == expected
        length, words = best_selection(arr)
        assert length == expected == len("".join(words)) == len(set("".join(words)))
```

### Measured effect of the bound and the ordering

Here is the search again with a node counter and switches for the bound and for the ordering, so the effect of each can be measured separately.

```python
def unique_letters_search(arr, use_bound, big_first):
    """Returns (best length, number of search nodes visited)."""
    masks = [m for m in dict.fromkeys(word_mask(w) for w in arr) if m]   # dedupe, keep order
    if big_first:
        masks.sort(key=int.bit_count, reverse=True)
    n = len(masks)
    suffix = [0] * (n + 1)
    for j in range(n - 1, -1, -1):
        suffix[j] = suffix[j + 1] | masks[j]
    best = 0
    nodes = 0

    def go(start, used):
        nonlocal best, nodes
        nodes += 1
        best = max(best, used.bit_count())
        for j in range(start, n):
            if use_bound and (used | suffix[j]).bit_count() <= best:
                break
            if masks[j] & used == 0:
                go(j + 1, used | masks[j])

    go(0, 0)
    return best, nodes


assert unique_letters_search(["ab", "cd", "abcd", "ef"], False, False) == (6, 10)
assert unique_letters_search(["ab", "cd", "abcd", "ef"], True, True) == (6, 3)
```

The test below builds random word lists and counts nodes. I ran it with Python 3.13 and these are the node counts it produced (seed 1239, words of 1 to 6 distinct letters):

| Words | No bound | Bound, input order | Bound, largest first |
|---|---|---|---|
| 16 | 298 | 188 | 38 |
| 40 | 11,826 | 1,440 | 173 |
| 60 | 208,063 | 24,724 | 438 |

The answers are identical in every column. Only the amount of work changes. The numbers are for these particular inputs. They are not a guarantee, and other inputs will prune more or less.

```python
def random_words(count, seed=1239):
    import random
    rng = random.Random(seed)
    letters = "abcdefghijklmnopqrstuvwxyz"
    return ["".join(rng.sample(letters, rng.randint(1, 6))) for _ in range(count)]


def test_bound_and_order_reduce_nodes():
    for count in (16, 40, 60):
        arr = random_words(count)
        plain = unique_letters_search(arr, False, False)
        bounded = unique_letters_search(arr, True, False)
        ordered = unique_letters_search(arr, True, True)
        assert plain[0] == bounded[0] == ordered[0]          # same answer
        assert ordered[1] <= bounded[1] <= plain[1]          # less work
```

### Bugs this kind of search invites

Each of these is easy to write and hard to see. They apply to any search written in this style.

**A guarded skip branch.** In the take-or-skip form, the skip call must not sit in the `else` of the "can I take it?" test. That turns the search into "take whenever possible", which is a greedy algorithm and is wrong here.

```python
def max_length_guarded_skip(arr):
    best = 0

    def go(i, used):
        nonlocal best
        if i == len(arr):
            best = max(best, len(used))
            return
        letters = set(arr[i])
        if len(letters) == len(arr[i]) and not (letters & used):
            go(i + 1, used | letters)
        else:
            go(i + 1, used)           # BUG: skip is only tried when take is impossible

    go(0, set())
    return best


assert max_length_guarded_skip(["a", "abc"]) == 1     # took "a", which blocked "abc"
assert max_length_sets(["a", "abc"]) == 3
```

**An unmatched pop.** With a shared `path`, the pop must run exactly when the append ran. If the append is inside an `if` and the pop is outside, the pop removes an item that some other call appended.

```python
def small_subsets_buggy(nums, limit):
    """Subsets whose sum is at most limit. Wrong."""
    result, path = [], []

    def go(i, total):
        if i == len(nums):
            result.append(path[:])
            return
        if total + nums[i] <= limit:
            path.append(nums[i])
            go(i + 1, total + nums[i])
        path.pop()                    # BUG: also runs when nothing was appended
        go(i + 1, total)

    go(0, 0)
    return result


def small_subsets(nums, limit):
    result, path = [], []

    def go(i, total):
        if i == len(nums):
            result.append(path[:])
            return
        if total + nums[i] <= limit:
            path.append(nums[i])
            go(i + 1, total + nums[i])
            path.pop()                # inside the if, paired with the append
        go(i + 1, total)

    go(0, 0)
    return result


assert small_subsets([1, 5, 2], 3) == [[1, 2], [1], [2], []]

try:
    small_subsets_buggy([1, 5, 2], 3)
    crashed = False
except IndexError:                    # "pop from empty list"
    crashed = True
assert crashed
```

Here the bug is loud: skipping 5 pops the 1 that an earlier call appended, and that call later pops an empty list. With other inputs the same bug stays silent and returns wrong subsets.

**A missing `return` in the base case.** Recording the answer and then falling through runs the recursive part with an index past the end.

```python-norun
def go(i):
    if i == len(arr):
        best = max(best, len(used))   # BUG: no return
    letters = set(arr[i])             # IndexError when i == len(arr)
```

**Forgetting `nonlocal`.** Assigning to an outer variable inside a nested function makes Python treat it as a new local variable, so `best = max(best, x)` fails before it starts.

```python-norun
def solve(arr):
    best = 0

    def go(i):
        best = max(best, i)           # UnboundLocalError: best is local here
```

Declare `nonlocal best` in the inner function, or have `go` return its result, or keep the value in a mutable object such as `best = [0]`. Mutating a list (`path.append(...)`) never needs `nonlocal`, because that is not an assignment to the name. [Iteration, scope and containers](../python/iteration-and-scope) covers the scoping rules.

**`remove(value)` when you meant `pop()`.** `path.pop()` removes the last element in $O(1)$. `path.pop(i)` removes the element at **index** `i`. `path.remove(x)` searches for the first element **equal to** `x`, which costs $O(n)$ and removes the wrong one when values repeat.

```python
path = [2, 1, 2]
path.remove(2)                # removes the FIRST 2
assert path == [1, 2]

path = [2, 1, 2]
path.pop()                    # removes the last element
assert path == [2, 1]

path = [2, 1, 2]
path.pop(0)                   # removes index 0
assert path == [1, 2]
```

**Saving `path` instead of `path[:]`** when the best selection improves. The saved list would keep changing as the search continues and would be empty at the end.

## What makes a bound good

A bound is judged on three things, and they pull against each other.

- **Valid.** Never pessimistic. This is not negotiable.
- **Tight.** Close to the true best of the subtree. The tighter it is, the earlier branches are cut.
- **Cheap.** It is computed at every node. A bound that costs $O(n^2)$ can lose to a looser one that costs $O(1)$.

### Relaxation: a recipe for valid bounds

How do you invent a bound that is guaranteed valid? **Remove a constraint.** Solve an easier version of the problem in which some rule is dropped. Every answer to the real problem is also an answer to the easier one, so the easier problem's optimum can only be as good or better. That makes it a valid bound automatically, with no separate proof needed.

- In the 1239 example, the dropped rule is "the remaining words must not overlap each other".
- For knapsack, below, the dropped rule is "items cannot be cut into pieces".
- Integer programming solvers drop "variables must be whole numbers" and solve a linear program.

## The incumbent matters as much as the bound

The test is `ceiling <= best`. A better `best` prunes more, so you want a good complete answer **early**. Two standard ways to get one:

- **Order the choices so the first dive is greedy.** Try the most promising choice first at every node. In the 1239 example, largest words first. Sorting does not change which answers exist, only the order in which they are met.
- **Seed the incumbent.** Run a fast heuristic (often a [greedy algorithm](./greedy-and-intervals)) before the search and start with its value as `best`.

The table above shows how much this matters: the same bound visited between 5 and 56 times fewer nodes with a good order.

## Second example: 0/1 knapsack with a fractional bound

Given items with weights and values and a capacity, choose items to maximize total value without exceeding the capacity. Each item is taken whole or not at all.

**The relaxation.** Allow fractions of items. The fractional problem is easy: sort by value per unit of weight and fill the knapsack greedily, cutting the last item to fit. That greedy rule is optimal for the fractional problem by an exchange argument: if a solution leaves out some of a denser item while holding some of a less dense one, swapping an equal weight of the two raises the value. (See [Greedy algorithms and intervals](./greedy-and-intervals).) Its result is a valid ceiling for the 0/1 problem.

```python
def knapsack_branch_and_bound(weights, values, capacity):
    """Returns (best value, nodes visited). Weights must be positive."""
    items = sorted(zip(weights, values), key=lambda wv: wv[1] / wv[0], reverse=True)
    n = len(items)
    best = 0
    nodes = 0

    def ceiling(i, room, value):
        """Best value if items[i:] could be cut into fractions."""
        for w, v in items[i:]:
            if w <= room:
                room -= w
                value += v
            else:
                return value + v * room / w      # a fraction of the first item that does not fit
        return value

    def go(i, room, value):
        nonlocal best, nodes
        nodes += 1
        best = max(best, value)
        if i == n or ceiling(i, room, value) <= best:
            return
        w, v = items[i]
        if w <= room:
            go(i + 1, room - w, value + v)       # take first: the first dive is the greedy answer
        go(i + 1, room, value)                   # skip

    go(0, capacity, 0)
    return best, nodes


def knapsack_all_subsets(weights, values, capacity):
    """Oracle: try every subset."""
    n = len(weights)
    best = 0
    for mask in range(1 << n):
        w = sum(weights[i] for i in range(n) if mask >> i & 1)
        if w <= capacity:
            best = max(best, sum(values[i] for i in range(n) if mask >> i & 1))
    return best


assert knapsack_branch_and_bound([1, 3, 4, 5], [1, 4, 5, 7], 7) == (9, 11)
assert knapsack_all_subsets([1, 3, 4, 5], [1, 4, 5, 7], 7) == 9


def test_knapsack_bnb_matches_oracle():
    import random
    rng = random.Random(3)
    for _ in range(200):
        n = rng.randint(0, 10)
        weights = [rng.randint(1, 12) for _ in range(n)]
        values = [rng.randint(1, 30) for _ in range(n)]
        capacity = rng.randint(0, 30)
        best, nodes = knapsack_branch_and_bound(weights, values, capacity)
        assert best == knapsack_all_subsets(weights, values, capacity)
        assert nodes <= 2 ** (n + 1) - 1         # never more than the full decision tree


def test_knapsack_bnb_on_thirty_items():
    import random
    rng = random.Random(30)
    weights = [rng.randint(1, 40) for _ in range(30)]
    values = [rng.randint(1, 100) for _ in range(30)]
    best, nodes = knapsack_branch_and_bound(weights, values, sum(weights) // 3)
    assert nodes < 10_000                        # the full tree has 2**31 - 1 nodes
```

On the four-item example the full decision tree has 31 nodes and the bounded search visits 11. On the 30-item random instance in the last test (weights 1 to 40, values 1 to 100, capacity a third of the total weight) I measured 135 nodes with Python 3.13, against a full tree of about $2 \times 10^9$. Again, that is one input, not a guarantee.

When capacities are small integers, the [dynamic programming](./dynamic-programming) solution in $O(n \cdot \text{capacity})$ is the better tool. Branch and bound is for when the capacity is huge or the weights are not integers.

## Search order: depth-first or best-first

The code above explores depth-first, which is what recursion gives you. It reaches complete answers quickly and uses $O(\text{depth})$ memory.

The alternative is **best-first**: keep all open nodes in a [heap](./heaps) keyed by their ceiling, and always expand the most promising one. Best-first never expands a node whose ceiling is below the optimum, which is the least work possible for a given bound, but the heap can grow exponentially large. A* search is best-first branch and bound on a path-finding problem, with "cost so far plus an admissible estimate of the rest" as the floor.

When the tree is a two-player game, the same bounding idea becomes alpha-beta pruning, covered in [Game tree search](./game-tree-search#alpha-beta-pruning).

## What pruning does not do

Pruning does not change the worst case. For any bound there are inputs where it never fires and the whole tree is searched, so the worst-case time stays exponential. What it changes is the typical case, often by many orders of magnitude. State the complexity honestly: "$O(2^n)$ worst case, usually far less because of the bound".

## Common traps

- **A bound that is not optimistic.** If the ceiling can be lower than what the subtree really contains, the search silently returns a wrong answer on some inputs. Test against a brute-force oracle on many small random inputs, as the tests in this chapter do.
- **Pruning before updating the incumbent.** Record the current node's value first, then test the ceiling. The other order can discard the node that held the best answer.
- **`<` versus `<=`.** For "find the best value", prune on `ceiling <= best`: a tie cannot improve anything. For "find all best answers", you must use `ceiling < best`.
- **Flipping the direction.** In a minimization problem the bound is a floor and the test is `floor >= best`. Initialize `best` to infinity, not 0.
- **A bound that costs more than it saves.** Measure nodes visited and time. A tighter bound that is 100 times slower per node can lose.
- **`break` where only `continue` is justified.** In the suffix-OR example `break` is right because the ceiling can only fall as `j` grows. If your bound is not monotonic across the loop, one failed test says nothing about the next choice.
- **Float bounds.** The fractional knapsack ceiling is a float, and float arithmetic has tiny rounding errors. A ceiling that comes out a hair too low could wrongly prune. With integer values you can round the ceiling down to an integer safely only after adding a small tolerance, and with float values you should prune on `ceiling <= best - tolerance` or avoid floats by comparing cross-multiplied integers.

## Explain it simply

You are looking for the tallest person in a large office building, floor by floor. So far the tallest person you have measured is 198 cm. At the next floor, a sign on the door says "ceiling height on this floor: 190 cm". You do not need to go in. Nobody standing upright in there can beat 198 cm, so you skip the whole floor and lose nothing.

Branch and bound is that sign on the door. Before exploring a group of possibilities, you work out a quick, generous estimate of the best that group could possibly contain. If even the generous estimate loses to something you have already found, you skip the group. Two things make it work well: the estimate must never be too low (or you might skip the floor with the tallest person), and it helps to find a tall person early, because then more doors can be skipped.

## Practice questions

1. What three ingredients does branch and bound add to or reuse from backtracking?
2. State the pruning rule for a maximization problem and for a minimization problem.
3. What does it mean for a bound to be valid, and what goes wrong if it is not?
4. Give the short argument for why pruning with a valid bound never loses the optimal value.
5. What is a relaxation, and why does it always produce a valid bound?
6. Why does sorting the choices change the running time but not the answer?
7. In the 1239 example, why is `(used | suffix[j]).bit_count()` a valid ceiling, and why can the loop `break` when it fails?
8. Why is the fractional knapsack value a valid ceiling for 0/1 knapsack?
9. Does branch and bound improve the worst-case complexity? Explain.
10. What is the trade-off between depth-first and best-first branch and bound?

::: details Answers
1. Branching (the choices of the backtracking tree), an incumbent (the best complete answer so far) and a bound (an optimistic estimate for each subtree).
2. Maximization: skip when `ceiling(node) <= best`. Minimization: skip when `floor(node) >= best`.
3. Valid means never worse than optimistic: a ceiling is at least the true best of the subtree. If a ceiling can be too low, a subtree containing the optimum can be skipped and the result is wrong.
4. A skipped subtree only contains answers with value at most its ceiling, which is at most the incumbent at that time. So nothing skipped is strictly better than something already found, and the final incumbent is the optimum.
5. The same problem with a constraint removed. Every real answer is still allowed in the relaxed problem, so the relaxed optimum is at least as good as the real one.
6. The set of complete answers is the same in any order. A good order finds strong answers early, which raises the incumbent and lets the bound cut more.
7. Any completion adds some of the remaining words, so its letters are a subset of `used` plus the union of the remaining masks. Counting that whole union can only overestimate. `suffix[j]` only loses letters as `j` grows, so once the ceiling fails it fails for every later `j` at that node.
8. Allowing fractions removes a constraint, so the fractional optimum is at least the 0/1 optimum. The greedy fill by value density computes the fractional optimum exactly.
9. No. On inputs where the bound never fires the full tree is explored. It improves typical running time, often enormously.
10. Depth-first uses little memory and finds complete answers fast but may explore nodes that best-first would not. Best-first expands the fewest nodes for a given bound but stores a frontier that can grow exponentially.
:::

## Suggested problems

These have small limits and reward pruning and ordering:

- [1239. Maximum Length of a Concatenated String with Unique Characters](https://leetcode.com/problems/maximum-length-of-a-concatenated-string-with-unique-characters/)
- [39. Combination Sum](https://leetcode.com/problems/combination-sum/) and [40. Combination Sum II](https://leetcode.com/problems/combination-sum-ii/) (sort, then stop when the candidate exceeds what remains)
- [473. Matchsticks to Square](https://leetcode.com/problems/matchsticks-to-square/) (largest first; skip equal bucket states)
- [698. Partition to K Equal Sum Subsets](https://leetcode.com/problems/partition-to-k-equal-sum-subsets/)
- [51. N-Queens](https://leetcode.com/problems/n-queens/) (feasibility pruning with column and diagonal sets)
- [37. Sudoku Solver](https://leetcode.com/problems/sudoku-solver/)
- [1723. Find Minimum Time to Finish All Jobs](https://leetcode.com/problems/find-minimum-time-to-finish-all-jobs/) (a minimization bound and symmetry between workers)

## Further reading

- [Jeff Erickson, *Algorithms*, chapter 2: Backtracking](https://jeffe.cs.illinois.edu/teaching/algorithms/book/02-backtracking.pdf). Free textbook chapter on recursive search.
- [MIT OpenCourseWare 15.053, Optimization Methods in Management Science](https://ocw.mit.edu/courses/15-053-optimization-methods-in-management-science-spring-2013/). The integer programming lectures cover branch and bound with linear programming relaxations.
- [Steven Skiena, *The Algorithm Design Manual*](https://www.algorist.com/). The combinatorial search chapter discusses pruning and search order.
- [Wikipedia: Branch and bound](https://en.wikipedia.org/wiki/Branch_and_bound). History (Land and Doig, 1960) and the generic algorithm.
