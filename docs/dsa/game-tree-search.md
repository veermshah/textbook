---
title: "Game tree search: minimax, alpha-beta and iterative deepening"
description: "How programs choose moves in two-player games: minimax, alpha-beta pruning and why move order matters, iterative deepening and transposition tables."
---

# Game tree search: minimax, alpha-beta and iterative deepening

Game tree search picks a move in a two-player game by looking ahead: it considers each move, each reply to it, each reply to the reply, and assumes both sides play as well as they can. **Minimax** defines the right answer, **alpha-beta pruning** finds the same answer while skipping most of the tree, and **iterative deepening** runs the search in growing depths so there is always an answer ready when time runs out.

## Where this fits

This chapter builds on three earlier ones. The search is a recursive walk over a tree of choices, exactly as in [Recursion](./recursion) and [Backtracking](./backtracking). Alpha-beta is a close relative of [Branch and bound](./branch-and-bound): both keep the best result found so far and refuse to enter a subtree that provably cannot beat it. Iterative deepening combines the two traversals from [Graph traversal](./graph-traversal), getting the small memory of depth-first search and the shallowest-first guarantee of breadth-first search. Storing positions that have already been searched is memoization from [Dynamic programming](./dynamic-programming).

What is new is the opponent. In backtracking you control every choice. In a game you control every other choice, and someone who wants the opposite outcome controls the rest.

These three ideas were the core of game-playing programs for chess, checkers and Othello for decades, and they remain the standard answer whenever a game is small enough to search exactly. Where the tree is too wide for them, [Monte Carlo tree search](../reinforcement-learning/model-based-and-search#monte-carlo-tree-search) takes over, and that chapter picks up where this one stops. [Game theory](../math/game-theory) covers the wider theory, including games where players move at the same time.

## Games as trees

The games in this chapter share four properties:

- **Two players** who take turns.
- **Zero-sum**: one player's gain is exactly the other's loss, so a single number describes the outcome for both. A win for one is a loss for the other.
- **Perfect information**: both players see the whole position. Chess qualifies; poker does not.
- **Deterministic**: no dice. (Chance is covered briefly [near the end](#chance-nodes).)

A **game tree** is the tree whose root is the current position, whose edges are legal moves and whose children are the positions those moves lead to. A **terminal position** is one where the game is over, and its **utility** is the numeric result, by convention from the first player's point of view: for example $+1$ for a win, $0$ for a draw, $-1$ for a loss.

Two numbers describe the size of the tree. The **branching factor** $b$ is the number of legal moves in a typical position. One move by one player is called a **ply**, so a tree searched to depth $m$ looks $m$ plies ahead. A tree with branching factor $b$ and depth $m$ has about $b^m$ leaves, and that exponential is the whole difficulty: chess has roughly 35 legal moves per position, so looking just 6 plies ahead already means about $35^6 \approx 1.8$ billion positions.

## Minimax

### The idea

Call the two players MAX and MIN. MAX wants the final utility to be as large as possible and MIN wants it as small as possible. You cannot plan a path to a win the way you plan a route on a map, because the opponent chooses half of the steps. The question that makes sense is:

> What is the best result I can guarantee, no matter what my opponent does?

The **minimax value** of a position answers it, and it is defined from the bottom of the tree up:

$$
\operatorname{value}(s) =
\begin{cases}
\operatorname{utility}(s) & \text{if } s \text{ is terminal} \\
\max_{c \,\in\, \operatorname{children}(s)} \operatorname{value}(c) & \text{if MAX moves at } s \\
\min_{c \,\in\, \operatorname{children}(s)} \operatorname{value}(c) & \text{if MIN moves at } s
\end{cases}
$$

At a MAX position the value is that of the best child, since MAX will pick it. At a MIN position the value is that of the lowest child, since MIN will pick that one. The value at the root is the outcome when both sides play perfectly, and MAX's best move is any child that has that value.

### A worked example

Here is a tree two plies deep. MAX moves at the root and has three moves. After each, MIN has three replies, and the nine leaves show the result for MAX.

<figure>
<svg viewBox="0 0 360 180" width="360" role="img" aria-label="A two-ply game tree. The root is a MAX node with value 5. Its three MIN children have values 5, at most 3 and at most 4. The leaves are 5 9 7, then 3 8 6, then 11 4 2. Leaves 8, 6 and 2 are dimmed because alpha-beta never looks at them.">
<text x="2" y="28" font-size="12" fill="currentColor">MAX</text>
<text x="2" y="90" font-size="12" fill="currentColor">MIN</text>
<line x1="180" y1="36" x2="60" y2="72" stroke="currentColor"/>
<line x1="180" y1="36" x2="180" y2="72" stroke="currentColor"/>
<line x1="180" y1="36" x2="300" y2="72" stroke="currentColor"/>
<line x1="60" y1="100" x2="24" y2="142" stroke="currentColor"/>
<line x1="60" y1="100" x2="60" y2="142" stroke="currentColor"/>
<line x1="60" y1="100" x2="96" y2="142" stroke="currentColor"/>
<line x1="180" y1="100" x2="144" y2="142" stroke="currentColor"/>
<line x1="180" y1="100" x2="180" y2="142" stroke="currentColor" stroke-dasharray="3 3" opacity="0.4"/>
<line x1="180" y1="100" x2="216" y2="142" stroke="currentColor" stroke-dasharray="3 3" opacity="0.4"/>
<line x1="300" y1="100" x2="264" y2="142" stroke="currentColor"/>
<line x1="300" y1="100" x2="300" y2="142" stroke="currentColor"/>
<line x1="300" y1="100" x2="336" y2="142" stroke="currentColor" stroke-dasharray="3 3" opacity="0.4"/>
<rect x="160" y="8" width="40" height="28" rx="6" fill="none" stroke="currentColor"/>
<text x="180" y="27" font-size="13" text-anchor="middle" fill="currentColor">5</text>
<rect x="40" y="72" width="40" height="28" rx="6" fill="none" stroke="currentColor"/>
<text x="60" y="91" font-size="13" text-anchor="middle" fill="currentColor">5</text>
<rect x="160" y="72" width="40" height="28" rx="6" fill="none" stroke="currentColor"/>
<text x="180" y="91" font-size="13" text-anchor="middle" fill="currentColor">≤ 3</text>
<rect x="280" y="72" width="40" height="28" rx="6" fill="none" stroke="currentColor"/>
<text x="300" y="91" font-size="13" text-anchor="middle" fill="currentColor">≤ 4</text>
<text x="24" y="158" font-size="13" text-anchor="middle" fill="currentColor">5</text>
<text x="60" y="158" font-size="13" text-anchor="middle" fill="currentColor">9</text>
<text x="96" y="158" font-size="13" text-anchor="middle" fill="currentColor">7</text>
<text x="144" y="158" font-size="13" text-anchor="middle" fill="currentColor">3</text>
<text x="180" y="158" font-size="13" text-anchor="middle" fill="currentColor" opacity="0.4">8</text>
<text x="216" y="158" font-size="13" text-anchor="middle" fill="currentColor" opacity="0.4">6</text>
<text x="264" y="158" font-size="13" text-anchor="middle" fill="currentColor">11</text>
<text x="300" y="158" font-size="13" text-anchor="middle" fill="currentColor">4</text>
<text x="336" y="158" font-size="13" text-anchor="middle" fill="currentColor" opacity="0.4">2</text>
</svg>
<figcaption>MAX moves at the root, MIN replies. Plain minimax reads all nine leaves. The three dimmed leaves are the ones alpha-beta skips, explained below.</figcaption>
</figure>

Working upward: the left MIN node is worth $\min(5, 9, 7) = 5$, the middle one $\min(3, 8, 6) = 3$, and the right one $\min(11, 4, 2) = 2$. The root is worth $\max(5, 3, 2) = 5$, so MAX should play the left move. Notice that the right move contains the tempting 11. Minimax ignores it, correctly: MIN would never allow it.

```python
import math


def minimax(node, maximizing):
    """Minimax value of a tree given as nested lists. A number is a leaf."""
    if not isinstance(node, list):
        return node
    values = [minimax(child, not maximizing) for child in node]
    return max(values) if maximizing else min(values)


TREE = [[5, 9, 7], [3, 8, 6], [11, 4, 2]]
assert minimax(TREE, True) == 5      # MAX to move at the root
assert minimax(TREE, False) == 8     # the same tree with MIN to move: min(9, 8, 11)
```

### Cost

Minimax is a depth-first traversal that visits every node once. With branching factor $b$ and depth $m$ it takes $O(b^m)$ time. Memory is only $O(m)$ for the recursion stack if moves are generated one at a time, or $O(bm)$ if each level holds its full list of moves.

### Negamax: one function instead of two cases

The max and min cases are mirror images, and a small change of viewpoint removes the duplication. Measure every value **from the point of view of the player about to move**. Then every player maximizes, and a child's value (measured from the opponent's view) just needs its sign flipped:

$$
\operatorname{value}(s) = \max_{c} \bigl(-\operatorname{value}(c)\bigr)
$$

This form is called **negamax**. It is the same algorithm and it is how most real programs are written.

Here it is on a small game. There are $n$ sticks on the table, players alternate taking 1, 2 or 3, and whoever takes the last stick wins. The value is $+1$ if the player to move can force a win and $-1$ otherwise.

```python
def sticks_value(n):
    """+1 if the player to move wins the take-1-2-or-3 game with n sticks, else -1."""
    if n == 0:
        return -1                      # the opponent just took the last stick
    return max(-sticks_value(n - take) for take in (1, 2, 3) if take <= n)


# The player to move loses exactly when n is a multiple of 4.
assert [sticks_value(n) for n in range(1, 13)] == [1, 1, 1, -1, 1, 1, 1, -1, 1, 1, 1, -1]
```

The pattern has a simple explanation: from a multiple of 4, whatever you take (1, 2 or 3), the opponent takes the rest of the four and hands you a multiple of 4 again, down to zero.

## Alpha-beta pruning

### Intuition

Suppose you are choosing between two restaurants. You know the first one well and rate it a 5. A friend starts describing the second: "their best dish is a 3." You can stop listening. You do not need the rest of the menu, because nothing on it can lift that restaurant above the one you already have.

Look at the middle branch of the tree above. MAX has already searched the left move and knows it guarantees 5. In the middle branch, the first reply MIN could make leads to 3. MIN picks the lowest reply, so the middle move is worth 3 **or less**. That is already worse for MAX than 5, so the remaining replies (8 and 6) are irrelevant. Whatever they are, MAX will not play the middle move.

### The two bounds

Alpha-beta makes that argument at every node by carrying two numbers down the tree:

- $\alpha$ is the best value MAX can already guarantee from choices made higher up on the current path. MAX will never accept less.
- $\beta$ is the best (lowest) value MIN can already guarantee from choices higher up. MIN will never accept more.

Together they form a **window** $(\alpha, \beta)$: the range of values that could still change the decision at the root. The search starts with the widest possible window, $(-\infty, +\infty)$. A MAX node raises $\alpha$ as it finds better children, a MIN node lowers $\beta$, and each passes the current window down to its children.

When $\alpha \ge \beta$, the window is empty. One of the two players already has an alternative elsewhere that is at least as good as anything this node can still produce, so the rest of this node's children are skipped. That skip is called a **cutoff**.

```python
def alphabeta(node, maximizing, alpha=-math.inf, beta=math.inf, seen=None):
    """Same value as minimax. `seen`, if given, collects the leaves actually read."""
    if not isinstance(node, list):
        if seen is not None:
            seen.append(node)
        return node
    if maximizing:
        best = -math.inf
        for child in node:
            best = max(best, alphabeta(child, False, alpha, beta, seen))
            alpha = max(alpha, best)
            if alpha >= beta:
                break                  # MIN has a better option elsewhere
        return best
    best = math.inf
    for child in node:
        best = min(best, alphabeta(child, True, alpha, beta, seen))
        beta = min(beta, best)
        if alpha >= beta:
            break                      # MAX has a better option elsewhere
    return best


leaves_read = []
assert alphabeta(TREE, True, seen=leaves_read) == 5
assert leaves_read == [5, 9, 7, 3, 11, 4]     # 8, 6 and 2 were never looked at
```

Trace it on the example tree:

1. Left MIN node: reads 5, 9, 7 and returns 5. At the root, $\alpha$ becomes 5.
2. Middle MIN node, entered with window $(5, +\infty)$: reads 3, so $\beta$ becomes 3. Now $\alpha = 5 \ge \beta = 3$: cutoff. Leaves 8 and 6 are skipped.
3. Right MIN node, entered with $(5, +\infty)$: reads 11, and $\beta$ becomes 11, which is not a cutoff. Reads 4, $\beta$ becomes 4, and $5 \ge 4$: cutoff. Leaf 2 is skipped.

Six leaves read instead of nine, and the same answer.

### Why it is safe

Alpha-beta never changes the value at the root. The precise guarantee, for a node searched with window $(\alpha, \beta)$ that returns $v$:

- If $\alpha < v < \beta$, then $v$ is the node's exact minimax value.
- If $v \le \alpha$, the true value is at most $v$. The search **failed low**: this node is no better than something MAX already has.
- If $v \ge \beta$, the true value is at least $v$. The search **failed high**: this node is too good, and MIN will steer away from it.

<figure>
<svg viewBox="0 0 360 96" width="360" role="img" aria-label="A number line with marks at alpha and beta. A result at or below alpha is only an upper bound, a result strictly between them is exact, and a result at or above beta is only a lower bound.">
<line x1="16" y1="40" x2="344" y2="40" stroke="currentColor"/>
<line x1="124" y1="30" x2="124" y2="50" stroke="currentColor" stroke-width="2"/>
<line x1="236" y1="30" x2="236" y2="50" stroke="currentColor" stroke-width="2"/>
<text x="124" y="22" font-size="14" text-anchor="middle" fill="currentColor">α</text>
<text x="236" y="22" font-size="14" text-anchor="middle" fill="currentColor">β</text>
<text x="66" y="66" font-size="12" text-anchor="middle" fill="currentColor">fail low</text>
<text x="66" y="84" font-size="12" text-anchor="middle" fill="currentColor">upper bound</text>
<text x="180" y="66" font-size="12" text-anchor="middle" fill="currentColor">inside the window</text>
<text x="180" y="84" font-size="12" text-anchor="middle" fill="currentColor">exact value</text>
<text x="292" y="66" font-size="12" text-anchor="middle" fill="currentColor">fail high</text>
<text x="292" y="84" font-size="12" text-anchor="middle" fill="currentColor">lower bound</text>
</svg>
<figcaption>What the number returned by an alpha-beta search means depends on where it falls relative to the window it was searched with.</figcaption>
</figure>

In the two outer cases the returned number is only a bound, and that is fine, because in both cases the parent does not need more: it will not choose this node. The root is searched with the infinite window, so its result always lands inside and is exact.

One practical consequence: the values alpha-beta reports for the root's children are not all exact. Only the best one is. In the example the middle and right moves come back as 3 and 4, while their true values are 3 and 2. If you need exact scores for every move (to rank them, say), each must be searched with a full window.

The assertion below checks the main claim on a few hundred random trees.

```python
import random


def random_tree(branching, depth, rng):
    if depth == 0:
        return rng.random()
    return [random_tree(branching, depth - 1, rng) for _ in range(branching)]


def test_alphabeta_matches_minimax():
    rng = random.Random(0)
    for _ in range(300):
        tree = random_tree(rng.randint(2, 4), rng.randint(1, 5), rng)
        for maximizing in (True, False):
            assert alphabeta(tree, maximizing) == minimax(tree, maximizing)
```

### Move order decides how much is pruned

A cutoff happens when a good move for the player at a node is found. The earlier it is found, the more siblings are skipped. So the amount of pruning depends entirely on the order in which moves are tried.

- **Worst order** (weakest moves first): nothing is ever good enough to cut, and alpha-beta reads nearly all $b^m$ leaves, the same as minimax.
- **Best order** (strongest move first at every node): the number of leaves read drops to

$$
b^{\lceil m/2 \rceil} + b^{\lfloor m/2 \rfloor} - 1 ,
$$

which is about $2\,b^{m/2}$. This is the classical result studied in Knuth and Moore's 1975 analysis of the algorithm.

The best case deserves a second look, because it is the reason alpha-beta matters. Reading $b^{m/2}$ leaves instead of $b^m$ means that **in the same time, a well-ordered alpha-beta search sees twice as deep** as minimax. Equivalently, the effective branching factor falls from $b$ to $\sqrt{b}$: for chess, from about 35 to about 6.

Why the square root? To prove a move is the best, you must examine every reply to it (the opponent might have a refutation anywhere). To prove another move is worse, you need just one good reply to it. With perfect ordering the search alternates between "look at everything" levels and "look at one thing" levels, so only every other level multiplies the work by $b$.

The experiment below builds random trees, then reorders each one so that the best child always comes first (cheating by using minimax to find it), and counts leaves.

```python
def order_children(node, maximizing, best_first=True):
    """Reorder every node's children by their true minimax value."""
    if not isinstance(node, list):
        return node
    children = [order_children(child, not maximizing, best_first) for child in node]
    return sorted(children, key=lambda child: minimax(child, not maximizing),
                  reverse=(maximizing == best_first))


def leaves_visited(tree):
    seen = []
    alphabeta(tree, True, seen=seen)
    return len(seen)


def test_move_ordering_controls_pruning():
    rng = random.Random(7)
    for b, m in [(3, 4), (3, 5), (4, 4), (2, 8), (5, 4)]:
        tree = random_tree(b, m, rng)
        best = leaves_visited(order_children(tree, True))
        worst = leaves_visited(order_children(tree, True, best_first=False))
        unordered = leaves_visited(tree)
        assert best == b ** math.ceil(m / 2) + b ** (m // 2) - 1    # the formula above
        assert best < unordered < worst <= b ** m
        assert worst > 0.85 * b ** m
```

For $b = 5$, $m = 4$ the tree has 625 leaves. In one run the random order read 193 of them, the best order 49 (the formula gives $25 + 25 - 1$), and the worst order 591.

Of course a real program cannot sort moves by their true value: computing that value is the problem being solved. It needs cheap guesses that are often right. Common ones are trying captures before quiet moves, trying a move that caused a cutoff in a sibling position, and, best of all, trying the move that was best in a previous, shallower search of the same position. That last source is what iterative deepening supplies.

## Depth limits and evaluation functions

Tic-tac-toe can be searched to the end. Chess cannot: its tree is far too deep. So a practical search stops at a fixed depth and scores the positions it reaches with an **evaluation function**, a cheap estimate of the position's value that does not look ahead. A chess evaluation might count material (a pawn is 1, a knight 3 and so on) and add smaller terms for piece activity and king safety.

The search then computes the minimax value of the depth-limited tree with estimates at the leaves:

```text
search(position, depth, alpha, beta):
    if the game is over:   return the exact result
    if depth == 0:         return evaluate(position)
    otherwise:             alpha-beta over the moves, calling search(child, depth - 1, ...)
```

Everything about alpha-beta still holds: it returns the same value plain minimax would for that depth and that evaluation function. What changes is what the value means. It is no longer the true outcome of the game, only the best outcome the program can see within its depth, judged by its estimate.

Two consequences follow.

- **Deeper is stronger.** A deeper search sees consequences that a static estimate misses, which is why pruning that buys extra depth translates directly into better play.
- **The horizon effect.** A fixed depth creates a horizon. If something bad is inevitable but can be pushed past the horizon with delaying moves, the search will play those delaying moves and believe the problem is solved. Stopping in the middle of an exchange of pieces is the classic case: the search sees itself capture a piece and not the recapture one ply later. The usual remedy is **quiescence search**: at depth 0, instead of evaluating immediately, keep searching only the forcing moves (such as captures) until the position is quiet, and evaluate there.

## Iterative deepening

Iterative deepening is an idea from ordinary single-player search that turned out to be even more useful in games. It is easiest to understand in its original setting first.

### The problem it solves

You want the shortest sequence of moves from a start state to a goal. [Graph traversal](./graph-traversal) gives two options, and each has a serious flaw on a large or infinite state space:

- **Breadth-first search** finds the shallowest goal, but it stores an entire level of the tree at once. With branching factor $b$ and the goal at depth $d$, that is $O(b^d)$ memory, and memory runs out long before time does.
- **Depth-first search** needs only $O(d)$ memory, but it dives down the first branch as far as it goes. It may return a very long solution when a short one exists, and on an infinite space it may never return at all.

**Iterative deepening depth-first search** (IDDFS) gets the good half of each. Run a depth-first search that refuses to go deeper than a limit of 1. If it finds nothing, throw everything away and run it again with limit 2, then 3, and so on. The first limit at which a goal appears is the shallowest depth at which one exists, so the solution is a shortest one, and each pass is a depth-first search, so memory stays $O(d)$.

```python
from collections import deque


def depth_limited(state, goal, limit, moves, path):
    """Depth-first search that never goes more than `limit` moves past `state`."""
    if state == goal:
        return path
    if limit == 0:
        return None
    for nxt in moves(state):
        found = depth_limited(nxt, goal, limit - 1, moves, path + [nxt])
        if found is not None:
            return found
    return None


def iddfs(start, goal, moves, max_depth=50):
    for limit in range(max_depth + 1):
        found = depth_limited(start, goal, limit, moves, [start])
        if found is not None:
            return found
    return None


def bfs_distance(start, goal, moves, cap):
    """Reference answer: fewest moves, by breadth-first search over states up to `cap`."""
    distance = {start: 0}
    queue = deque([start])
    while queue:
        state = queue.popleft()
        if state == goal:
            return distance[state]
        for nxt in moves(state):
            if nxt <= cap and nxt not in distance:
                distance[nxt] = distance[state] + 1
                queue.append(nxt)
    return None


def double_or_add_one(x):
    return (2 * x, x + 1)


def test_iddfs_finds_shortest_paths():
    for goal in range(1, 80):
        path = iddfs(1, goal, double_or_add_one)
        assert path[0] == 1 and path[-1] == goal
        assert all(b in double_or_add_one(a) for a, b in zip(path, path[1:]))
        assert len(path) - 1 == bfs_distance(1, goal, double_or_add_one, cap=2 * goal)


assert iddfs(1, 11, double_or_add_one) == [1, 2, 4, 5, 10, 11]
```

The puzzle here is "starting from 1, reach the goal using the fewest steps, where a step doubles the number or adds one". The state space is infinite (you can keep doubling forever), so a plain depth-first search would never come back, yet the depth-limited version needs no visited set and no bound on the numbers.

### Is repeating the work wasteful?

It looks wasteful: the pass with limit 3 redoes everything the passes with limits 1 and 2 did. The surprise is how little this costs, and the reason is the shape of an exponential tree. **Most of the nodes are in the bottom level.** With $b = 10$, the bottom level holds about nine tenths of the whole tree, so all the shallower passes together are a small fraction of the last one.

<figure>
<svg viewBox="0 0 360 150" width="360" role="img" aria-label="Three triangles of growing height for depth limits 1, 2 and 3. In each, the bottom band, which is the level searched for the first time, is shaded and is larger than everything above it.">
<polygon points="60,20 40,50 80,50" fill="currentColor" fill-opacity="0.25" stroke="currentColor"/>
<polygon points="180,20 140,80 220,80" fill="none" stroke="currentColor"/>
<polygon points="160,50 200,50 220,80 140,80" fill="currentColor" fill-opacity="0.25" stroke="none"/>
<polygon points="300,20 250,110 350,110" fill="none" stroke="currentColor"/>
<polygon points="266.7,80 333.3,80 350,110 250,110" fill="currentColor" fill-opacity="0.25" stroke="none"/>
<text x="60" y="136" font-size="12" text-anchor="middle" fill="currentColor">limit 1</text>
<text x="180" y="136" font-size="12" text-anchor="middle" fill="currentColor">limit 2</text>
<text x="300" y="136" font-size="12" text-anchor="middle" fill="currentColor">limit 3</text>
</svg>
<figcaption>Each pass repeats the unshaded part and adds one new level (shaded). Because levels grow by a factor of b, the new level outweighs all the repeated work.</figcaption>
</figure>

Count it exactly. A node at depth $i$ is visited once by every pass whose limit is at least $i$, which is $d + 1 - i$ passes when the goal is at depth $d$:

$$
N_{\text{IDDFS}} = \sum_{i=0}^{d} (d + 1 - i)\, b^i
\qquad \text{versus} \qquad
N_{\text{BFS}} = \sum_{i=0}^{d} b^i .
$$

```python
def bfs_nodes(b, d):
    return sum(b ** i for i in range(d + 1))


def iddfs_nodes(b, d):
    return sum((d + 1 - i) * b ** i for i in range(d + 1))


assert bfs_nodes(10, 5) == 111_111
assert iddfs_nodes(10, 5) == 123_456          # only 11% more work
assert iddfs_nodes(2, 10) / bfs_nodes(2, 10) < 2.0   # the worst common case: about double
```

For large $d$ the ratio approaches $b / (b - 1)$: 11% extra for $b = 10$, 50% for $b = 3$, and a factor of 2 for a binary tree. That is a constant factor, so IDDFS has the same $O(b^d)$ running time as breadth-first search with exponentially less memory.

| | Time | Memory | Finds a shortest solution |
|---|---|---|---|
| Breadth-first search | $O(b^d)$ | $O(b^d)$ | yes |
| Depth-first search | unbounded on infinite spaces | $O(\text{depth})$ | no |
| Iterative deepening | $O(b^d)$ | $O(d)$ | yes |

"Shortest" here means fewest moves, so it is the cheapest solution only when every move costs the same.

One caveat. The code above searches a tree and does not remember visited states. On a graph where many different paths reach the same state, it will re-explore that state once per path, which can cost far more than breadth-first search with a visited set. Checking that a state is not already on the current path removes loops for free; removing all duplicates needs a table of seen states, which gives back the memory that was saved.

The same trick works with a heuristic. **IDA*** replaces the depth limit with a limit on $f = g + h$, the cost so far plus an estimate of the cost to go, as in A* from [Advanced graph algorithms](./advanced-graphs), and raises the limit each pass to the smallest $f$ that exceeded it. Richard Korf introduced it in 1985 together with the analysis above, and reported that it was the only algorithm known at the time able to find optimal solutions to random instances of the 15-puzzle within practical limits.

### Iterative deepening in games

In a game there is no goal to find, so shortest paths are beside the point. Iterative deepening earns its place for two different reasons.

**It makes the search stoppable.** A game program usually has a time budget, not a depth budget, and nobody can predict how long a depth-9 search of an arbitrary position will take. With iterative deepening the program searches to depth 1, then 2, then 3, keeping the best move from the last pass that finished. When the clock runs out it plays that move. It always has an answer, and the answer is the deepest one that fit in the time. An algorithm with this property is called an **anytime algorithm**.

**It makes alpha-beta faster.** The best move at depth $k$ is usually also a very good move at depth $k + 1$. Trying it first gives alpha-beta the near-best ordering it needs for early cutoffs. So the shallow passes are not wasted work repeated; they are the cheapest available way to order moves for the deep pass. According to Korf's paper, the first documented use of iterative deepening was for exactly this setting, in Slate and Atkin's chess program Chess 4.5.

The next block puts the pieces together for tic-tac-toe: a depth-limited negamax with alpha-beta, a simple evaluation function, a node budget standing in for a clock, and a table that remembers the best move found in each position so the next pass can try it first.

```python
LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
WIN = 100


def other(player):
    return "O" if player == "X" else "X"


def winner(board):
    for a, b, c in LINES:
        if board[a] != "." and board[a] == board[b] == board[c]:
            return board[a]
    return None


def legal_moves(board):
    return [i for i, cell in enumerate(board) if cell == "."]


def play(board, square, player):
    return board[:square] + player + board[square + 1:]


def evaluate(board, player):
    """Lines still open for `player` minus lines still open for the opponent."""
    def open_lines(who):
        return sum(1 for line in LINES if all(board[i] != other(who) for i in line))
    return open_lines(player) - open_lines(other(player))


class OutOfTime(Exception):
    pass


def limited_search(board, player, depth, alpha, beta, first_move, budget):
    """Depth-limited negamax with alpha-beta. Returns (value for `player`, best move)."""
    budget[0] -= 1
    if budget[0] < 0:
        raise OutOfTime
    if winner(board) == other(player):
        return -WIN, None                       # the opponent's last move won
    moves = legal_moves(board)
    if not moves:
        return 0, None                          # board full: a draw
    if depth == 0:
        return evaluate(board, player), None
    hint = first_move.get(board)                # best move from an earlier, shallower pass
    if hint in moves:
        moves.remove(hint)
        moves.insert(0, hint)
    best, best_move = -math.inf, None
    for square in moves:
        child = play(board, square, player)
        score = -limited_search(child, other(player), depth - 1, -beta, -alpha, first_move, budget)[0]
        if score > best:
            best, best_move = score, square
        alpha = max(alpha, best)
        if alpha >= beta:
            break
    first_move[board] = best_move
    return best, best_move


def iterative_deepening(board, player, max_depth, node_budget):
    """Search depth 1, 2, ... and return (move, value, depth) from the last pass that finished."""
    first_move, budget, result, nodes_per_pass = {}, [node_budget], None, []
    for depth in range(1, max_depth + 1):
        before = budget[0]
        try:
            value, move = limited_search(board, player, depth, -math.inf, math.inf, first_move, budget)
        except OutOfTime:
            break
        result = (move, value, depth)
        nodes_per_pass.append(before - budget[0])
    return result, nodes_per_pass
```

Two details in `limited_search` are worth slowing down for. First, the recursive call passes the window as `-beta, -alpha`. In negamax the child's values are measured from the opponent's side, so the window has to be negated and its ends swapped, just as the returned score is negated. Second, the function returns as soon as `OutOfTime` is raised anywhere below it, abandoning the unfinished pass. A half-finished pass has only looked at some of the root's moves, so its "best so far" cannot be trusted over the completed pass before it. (Real engines do salvage part of it, but only when the first move searched in the new pass was the previous best.)

```python
EMPTY = "." * 9

# Searched to the end, tic-tac-toe is a draw, and the center is a best first move.
(move, value, depth), per_pass = iterative_deepening(EMPTY, "X", 9, node_budget=10 ** 9)
assert (move, value, depth) == (4, 0, 9)

# A win in one is found by the very first pass.
(move, value, depth), _ = iterative_deepening("XX.OO....", "X", 1, node_budget=10 ** 9)
assert (move, value) == (2, WIN)

# With a small budget the search stops early but still returns a move from a finished pass.
(move, value, depth), _ = iterative_deepening(EMPTY, "X", 9, node_budget=3000)
assert move in legal_moves(EMPTY) and 1 <= depth < 9

# The final pass, helped by the earlier ones, is cheaper than a cold search to the same depth.
cold_budget = [10 ** 9]
assert limited_search(EMPTY, "X", 9, -math.inf, math.inf, {}, cold_budget) == (0, 0)
cold_nodes = 10 ** 9 - cold_budget[0]
assert per_pass[-1] < cold_nodes / 2
```

On this game the last pass visits 3,417 positions, against 10,436 for a depth-9 search started cold, so move ordering from the earlier passes cuts the deep search to a third. The honest total is less flattering: all nine passes together visit 14,043 positions, more than the cold search. Tic-tac-toe is too small and too shallow for the saving to outweigh the repetition. In games with a large branching factor the deep pass dominates the total, as computed above, and the better ordering usually pays for the shallow passes; and in every game, small or large, the ability to stop on time is worth having by itself.

A further refinement uses the previous pass's value, not just its move. The next pass can be started with a narrow window around that value, called an **aspiration window**, which produces more cutoffs. If the result falls outside the window, the search failed low or high, the true value is only bounded, and the pass must be repeated with a wider window.

## Transposition tables

Different move orders often reach the same position: in tic-tac-toe, X in the corner then O in the center then X on an edge gives the same board as playing the edge first and the corner second. Such a repeat is called a **transposition**. A game "tree" is really a graph, and a search that does not notice this evaluates the same position many times.

A **transposition table** is a hash table from positions to search results, which is memoization applied to game search. Tic-tac-toe shows the scale of the saving: the full game tree has 549,946 nodes, but only a few thousand distinct positions are reachable.

There is one subtlety, and it is the most common source of bugs in game programs. An alpha-beta result is not always exact: as the previous section showed, a search that fails low returns an upper bound and one that fails high returns a lower bound. The table must store **which kind of result it holds**, and a later search may only use it in a way that kind allows:

- an **exact** value can be returned directly;
- a **lower bound** can raise $\alpha$ (and cause a cutoff if it reaches $\beta$);
- an **upper bound** can lower $\beta$ (likewise).

```python
EXACT, LOWER, UPPER = 0, 1, 2


def negamax(board, player, alpha, beta, counter, prune=True):
    """Full-depth negamax: +1 win, 0 draw, -1 loss for the player to move."""
    counter[0] += 1
    if winner(board) == other(player):
        return -1
    moves = legal_moves(board)
    if not moves:
        return 0
    best = -math.inf
    for square in moves:
        best = max(best, -negamax(play(board, square, player), other(player), -beta, -alpha, counter, prune))
        alpha = max(alpha, best)
        if prune and alpha >= beta:
            break
    return best


def negamax_tt(board, player, alpha, beta, table, counter):
    """The same search with a transposition table that records the kind of each result."""
    counter[0] += 1
    alpha_at_entry = alpha
    entry = table.get(board)
    if entry is not None:
        kind, value = entry
        if kind == EXACT:
            return value
        if kind == LOWER:
            alpha = max(alpha, value)
        else:
            beta = min(beta, value)
        if alpha >= beta:
            return value
    if winner(board) == other(player):
        return -1
    moves = legal_moves(board)
    if not moves:
        return 0
    best = -math.inf
    for square in moves:
        best = max(best, -negamax_tt(play(board, square, player), other(player), -beta, -alpha, table, counter))
        alpha = max(alpha, best)
        if alpha >= beta:
            break
    if best <= alpha_at_entry:
        kind = UPPER                  # failed low: the true value is at most `best`
    elif best >= beta:
        kind = LOWER                  # failed high: the true value is at least `best`
    else:
        kind = EXACT
    table[board] = (kind, best)
    return best


def test_three_searches_agree_and_shrink():
    plain, pruned, tabled, table = [0], [0], [0], {}
    assert negamax(EMPTY, "X", -math.inf, math.inf, plain, prune=False) == 0
    assert negamax(EMPTY, "X", -math.inf, math.inf, pruned) == 0
    assert negamax_tt(EMPTY, "X", -math.inf, math.inf, table, tabled) == 0
    assert plain[0] == 549_946                  # every node of the tic-tac-toe tree
    assert pruned[0] < plain[0] / 25            # alpha-beta alone
    assert tabled[0] < pruned[0] / 3            # alpha-beta with a transposition table
```

On the empty board, plain negamax visits 549,946 nodes, alpha-beta 18,297 and alpha-beta with the table 4,777. The board string is enough of a key here because it determines whose turn it is. In a depth-limited search each entry must also record the depth it was searched to, because a result from a shallow search cannot stand in for a deeper one, although its best move is still a good ordering hint. That last use is how real programs connect the pieces: the transposition table carries move-ordering information from one iterative deepening pass to the next, which is what the `first_move` dictionary did above.

Real programs also bound the table's size, overwrite old entries, and compute keys incrementally with Zobrist hashing (a random number per piece-and-square pair, combined with XOR), so that updating the key after a move costs a couple of operations.

## Chance nodes

Games with dice, such as backgammon, add a third kind of node. At a **chance node** nobody chooses; the value is the probability-weighted average of the children. The resulting algorithm is called **expectiminimax**:

$$
\operatorname{value}(s) = \sum_{c} P(c)\, \operatorname{value}(c) \quad \text{at a chance node,}
$$

with max and min nodes as before. Two things change. The exact numbers now matter and not just their order: with only max and min, replacing every leaf value $x$ by $x^3$ keeps every decision the same, but an average is changed by such a rescaling. And alpha-beta loses most of its power, because an average cannot be bounded from a few children unless the leaf values are known to lie in a fixed range.

## Where these methods stop working

Alpha-beta with iterative deepening needs two things: a branching factor small enough that $\sqrt{b}$ per ply is affordable, and an evaluation function good enough to trust at the horizon. Go has neither, with a few hundred legal moves and positions that resist simple scoring, and programs built this way stayed weak there. [Monte Carlo tree search](../reinforcement-learning/model-based-and-search#monte-carlo-tree-search) replaces the uniform depth limit with a tree that grows toward promising lines, and learned evaluation replaces the handwritten one. The same chapter describes how AlphaZero applied that combination to chess as well.

For small games the opposite end is reachable: the tree can be searched completely, and then game search is just dynamic programming over positions. Many "two players play optimally" problems are exactly that, as the suggested problems show.

## Common traps

- **Mixing up whose point of view a value is from.** Either always score for MAX (and alternate max and min), or always score for the player to move (and negate at each level). Mixing the two conventions gives a search that plays well for one side and helps the opponent on the other.
- **Forgetting to swap the window in negamax.** The child must be searched with $(-\beta, -\alpha)$. Passing $(\alpha, \beta)$ unchanged, or negating without swapping, still returns numbers, and they are wrong.
- **Treating a cutoff result as exact.** A value returned after a cutoff is a bound. Storing it in a table as exact, or using it to rank the root's moves, silently corrupts later decisions.
- **Believing alpha-beta is an approximation.** It returns exactly the minimax value. The approximation in a real program comes from the depth limit and the evaluation function, not from pruning.
- **Expecting pruning without ordering.** With poor move order alpha-beta saves little. If a search is slow, improving the order of moves is usually worth more than optimizing the code.
- **Using the result of an unfinished iterative deepening pass.** If time ran out partway through depth $k$, play the move from depth $k - 1$ unless you have handled the partial pass deliberately.
- **Assuming iterative deepening finds the cheapest path.** It finds the path with the fewest steps. With unequal step costs, raise a cost limit instead of a depth limit, as IDA* does.
- **Using IDDFS on a graph with many routes to each state.** Without a visited set it re-explores a state once per route, which can be exponentially worse than breadth-first search.
- **Trusting the opponent model too far.** Minimax assumes a perfect opponent. Against a weak one it is still safe (it never does worse than the value it computed), but it will not set traps that only a mistake would fall into.

## Explain it simply

Picking a move in a game is like planning an argument with someone who disagrees with you. For each thing you could say, you imagine their best comeback, then your best answer to that, and you choose the opening that leaves you best off even if they reply perfectly. That is minimax. Alpha-beta is noticing that once you have thought of one good comeback to an opening line, you can stop thinking about that line: you will not use it, so it does not matter whether they have an even better comeback. Iterative deepening is planning one step ahead first, then two, then three, so that whenever someone says "time is up, speak now" you already have the best plan you could finish. The quick shallow plans also tell you which lines to think about first in the deeper ones, and that is what makes the stopping-early trick work so well.

## Practice questions

1. MAX moves at the root of the tree `[[4, 6], [2, 9], [7, 3]]` and MIN replies. What is the minimax value and which move should MAX play?
2. Alpha-beta searches that tree left to right. Which leaves does it never read, and why?
3. In negamax, the recursive call is `-search(child, -beta, -alpha)`. Explain why the window is both negated and swapped.
4. A game has branching factor 10 and is searched 6 plies deep. How many leaves does minimax read, and how many does alpha-beta read with perfect move ordering?
5. An alpha-beta search of a position with window $(2, 7)$ returns 9. What do you know about the position's true minimax value? What if it had returned 5?
6. Compute how many nodes breadth-first search and iterative deepening each visit for $b = 3$ and a goal at depth $d = 4$ (count every level from 0 to 4). What is the ratio?
7. Why does iterative deepening need only $O(d)$ memory, and what does it give up to get that?
8. Give the two separate reasons game programs use iterative deepening.
9. A transposition table entry says "lower bound, 3" for a position. The position is reached again with window $(1, 6)$. How may the entry be used? What if the window is $(1, 3)$?
10. A friend's alpha-beta program returns different root values when the order of moves is shuffled. Is that expected? Name two likely bugs.

::: details Answers
1. The MIN nodes are worth $\min(4, 6) = 4$, $\min(2, 9) = 2$ and $\min(7, 3) = 3$. The root is $\max(4, 2, 3) = 4$, so MAX plays the first move.
2. Only the 9. After the first move, $\alpha = 4$. In the second branch the first reply gives 2, so that move is worth at most 2, which is below 4, and its other reply (9) is skipped. In the third branch the first reply is 7, which does not cut off; the second reply, 3, would cut off but it is the last child, so nothing is saved.
3. Values in negamax are from the viewpoint of the player to move, so the child's values are the negatives of the parent's. The parent cares about values $v$ with $\alpha < v < \beta$; in the child's terms those are values $w = -v$ with $-\beta < w < -\alpha$. The lower end of the child's window is therefore $-\beta$ and the upper end $-\alpha$.
4. Minimax reads $10^6 = 1{,}000{,}000$ leaves. Perfectly ordered alpha-beta reads $10^3 + 10^3 - 1 = 1{,}999$.
5. Returning 9 means the search failed high ($9 \ge \beta = 7$): the true value is at least 9, but it is only a lower bound. Returning 5 lies strictly inside the window, so the true value is exactly 5.
6. Breadth-first: $1 + 3 + 9 + 27 + 81 = 121$. Iterative deepening: $5 \cdot 1 + 4 \cdot 3 + 3 \cdot 9 + 2 \cdot 27 + 1 \cdot 81 = 179$. The ratio is about 1.48, close to the limit $b / (b - 1) = 1.5$.
7. Each pass is a depth-first search, which stores only the current path. It gives up remembering anything between passes (so shallow levels are searched again) and, without a visited set, it may reach the same state by many routes and explore it each time.
8. It makes the search stoppable at any moment with the best completed result (time control), and the best move from each pass is tried first in the next, which improves alpha-beta's move ordering and so its pruning.
9. With window $(1, 6)$: raise $\alpha$ to 3 and search with $(3, 6)$, since the value is known to be at least 3. With window $(1, 3)$: the lower bound 3 already meets $\beta = 3$, so the search can return 3 immediately as a fail-high.
10. No. Move order changes how many nodes are searched and never the root value. Likely bugs: not negating or not swapping the window in negamax, storing or reusing cutoff results as if they were exact (for example in a transposition table without bound kinds), or mixing the two point-of-view conventions.
:::

## Suggested problems

On these, the game is small enough to search to the end, so minimax with memoization is the intended tool. The last one is single-player shortest-path search, a natural fit for breadth-first search or iterative deepening.

- [292. Nim Game](https://leetcode.com/problems/nim-game/) (the sticks game from this chapter)
- [486. Predict the Winner](https://leetcode.com/problems/predict-the-winner/) (negamax over the score difference)
- [877. Stone Game](https://leetcode.com/problems/stone-game/)
- [464. Can I Win](https://leetcode.com/problems/can-i-win/) (memoize on the set of used numbers)
- [1140. Stone Game II](https://leetcode.com/problems/stone-game-ii/)
- [1406. Stone Game III](https://leetcode.com/problems/stone-game-iii/)
- [375. Guess Number Higher or Lower II](https://leetcode.com/problems/guess-number-higher-or-lower-ii/) (minimize the worst case: min over guesses of max over answers)
- [913. Cat and Mouse](https://leetcode.com/problems/cat-and-mouse/) (a game graph with cycles, where plain recursion is not enough)
- [773. Sliding Puzzle](https://leetcode.com/problems/sliding-puzzle/)

## Further reading

- [CS 188 Note 5: Games](https://inst.eecs.berkeley.edu/~cs188/sp24/assets/notes/cs188-sp24-note05.pdf) by Nikhil Sharma and the UC Berkeley CS 188 staff. Free course notes on minimax, alpha-beta, evaluation functions and expectimax.
- [Depth-First Iterative-Deepening: An Optimal Admissible Tree Search](https://academiccommons.columbia.edu/doi/10.7916/D8HQ46X1) by Richard E. Korf (Columbia University technical report, 1985; published in Artificial Intelligence 27). The source for the overhead analysis and for IDA*.
- [A Review of Game-Tree Pruning](https://webdocs.cs.ualberta.ca/~tony/OldPapers/icca.Mar1986.pp3-18.pdf) by T. A. Marsland (ICCA Journal, 1986). A survey of alpha-beta and its refinements, including aspiration windows, transposition tables and move ordering.
