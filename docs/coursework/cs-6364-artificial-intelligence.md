---
title: "CS 6364: Artificial Intelligence"
description: "UT Dallas CS 6364 AI study guide: A* search, alpha-beta pruning, constraint satisfaction, logic, planning and Bayesian networks, linked to each chapter."
seoTitle: "CS 6364 Artificial Intelligence (UT Dallas): study guide"
---

# CS 6364: Artificial Intelligence

## Where this fits

CS 6364 Artificial Intelligence at UT Dallas is the classical AI course: agents, search, games, logical reasoning, reasoning under uncertainty, and an introduction to learning. This page does two jobs. It maps each course topic to the chapter of this book that teaches it, and it teaches the topics that no other chapter covers.

| Course topic | Where it is taught |
|---|---|
| Uninformed search (BFS, DFS, uniform-cost) | [Graphs: BFS, DFS and grids](../dsa/graph-traversal), [Dijkstra](../dsa/graph-algorithms) |
| Heuristic search, A* | This page |
| Adversarial search, minimax, alpha-beta | This page |
| Constraint satisfaction | This page, building on [Backtracking](../dsa/backtracking) |
| Propositional and first-order logic, inference | This page, building on [Discrete math and proofs](../math/discrete-math) |
| Probability and Bayes' rule | [Probability](../math/probability) |
| Bayesian networks | This page |
| Hidden Markov models, filtering, Viterbi | [Pre-transformer NLP](../nlp/pre-transformer-nlp) |
| MDPs, value iteration, Q-learning | [Markov decision processes](../reinforcement-learning/mdps), [Dynamic programming](../reinforcement-learning/dynamic-programming), [TD and Q-learning](../reinforcement-learning/td-and-q-learning) |
| Machine learning introduction | [Supervised learning](../ml/supervised-learning) |

The thread that ties the course together: an intelligent agent is something that **searches** for a good action. Early units search over states with certainty. Later units keep the search but add an opponent, then constraints, then logical knowledge, then probabilities.

## Search problems in one paragraph

A **search problem** has states, an initial state, actions with a transition model, a goal test and step costs. A solution is a sequence of actions; an optimal one has the lowest total cost. The graph is usually far too large to build (the 15-puzzle has about $10^{13}$ states), so the algorithm generates successors as it goes. Every search algorithm keeps a **frontier** of discovered states and differs only in which one it expands next: BFS the shallowest, DFS the deepest, uniform-cost search the cheapest so far (this is Dijkstra's algorithm). With branching factor $b$ and solution depth $d$, BFS needs $O(b^d)$ memory, which is what makes it impractical; **iterative deepening** (depth-limited DFS with limits 0, 1, 2, ...) gets the same guarantees in $O(bd)$ memory.

## Informed search and A*

### Intuition

Uniform-cost search spreads out evenly in every direction, like a ripple. If you are driving from Dallas to Houston, exploring roads toward Oklahoma is wasted effort, and you know that because you know roughly which direction Houston is. A **heuristic** $h(n)$ puts that knowledge into the search: it is an estimate of the cost of the cheapest path from $n$ to a goal.

### Greedy best-first search

Expand the state with the smallest $h(n)$, the one that *looks* closest to the goal. It is often fast and can be badly wrong, because it ignores the cost already paid: it will happily follow a route that looks close but is long.

### A*

A* expands the state with the smallest

$$
f(n) = g(n) + h(n)
$$

where $g(n)$ is the cost of the path found so far from the start to $n$, and $h(n)$ is the estimated cost from $n$ to the goal. So $f(n)$ estimates the total cost of the best solution that passes through $n$. Uniform-cost search is A* with $h = 0$. Greedy search is A* with $g$ ignored.

### When A* is optimal

A heuristic is **admissible** if it never overestimates: $h(n) \le h^*(n)$, where $h^*$ is the true cost to the goal. Straight-line distance is admissible for road travel because no road is shorter than a straight line.

**Why admissibility gives optimality.** Suppose A* is about to return a goal reached by a suboptimal path, with cost $C > C^*$. Some state $n$ on an optimal path must still be on the frontier. For it, $f(n) = g(n) + h(n) \le g(n) + h^*(n) = C^*$, because $h$ does not overestimate. So $f(n) \le C^* < C$, which means A* would have expanded $n$ before the suboptimal goal. Contradiction.

A stronger property is **consistency** (monotonicity): for every action from $n$ to $n'$ with cost $c$,

$$
h(n) \le c(n, n') + h(n')
$$

This is a triangle inequality: the estimate cannot drop by more than the step cost. Consistency implies admissibility, and it guarantees that the first time A* expands a state it has already found the cheapest path to it, so graph search never needs to reopen a state. Most natural heuristics are consistent.

```python
import heapq


def a_star(start, goal, neighbors, heuristic):
    """neighbors(state) -> iterable of (next_state, step_cost). Returns (cost, path, states_expanded)."""
    frontier = [(heuristic(start), 0, start, [start])]         # entries are (f, g, state, path)
    best_g = {start: 0}
    expanded = 0
    while frontier:
        f, g, state, path = heapq.heappop(frontier)
        if state == goal:
            return g, path, expanded
        if g > best_g.get(state, float("inf")):
            continue                                           # stale entry: a cheaper path was found later
        expanded += 1
        for nxt, cost in neighbors(state):
            new_g = g + cost
            if new_g < best_g.get(nxt, float("inf")):
                best_g[nxt] = new_g
                heapq.heappush(frontier, (new_g + heuristic(nxt), new_g, nxt, path + [nxt]))
    return None


def grid_neighbors(walls, size):
    def neighbors(cell):
        r, c = cell
        for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= nr < size and 0 <= nc < size and (nr, nc) not in walls:
                yield (nr, nc), 1
    return neighbors


def test_a_star_is_optimal_and_expands_fewer_states():
    size, start, goal = 9, (4, 4), (4, 8)                      # start in the middle, goal at the right edge
    walls = {(3, 6), (4, 6), (5, 6)}                           # a short wall in the way
    neighbors = grid_neighbors(walls, size)
    manhattan = lambda cell: abs(cell[0] - goal[0]) + abs(cell[1] - goal[1])

    ucs_cost, _, ucs_expanded = a_star(start, goal, neighbors, lambda cell: 0)      # h = 0 is uniform-cost search
    cost, path, expanded = a_star(start, goal, neighbors, manhattan)
    assert cost == ucs_cost == 8                               # same optimal cost: 4 across plus a 4-step detour
    assert path[0] == start and path[-1] == goal and len(path) == cost + 1
    assert expanded < ucs_expanded / 2                         # the heuristic keeps the search pointed at the goal
```

With a priority queue, each push and pop costs $O(\log n)$ for a frontier of size $n$. In the worst case A* still expands exponentially many states, and its real limit is memory, since it keeps every generated state. **IDA*** applies iterative deepening to the $f$ value to cut memory to linear in the depth.

Iterative deepening itself, with the count of how little the repeated passes cost, is worked through in [Game tree search](../dsa/game-tree-search#iterative-deepening).

### Designing heuristics

The standard way to invent an admissible heuristic is to **relax the problem**: drop a rule and use the exact cost of the easier problem. Removing constraints can only make the solution cheaper, so the relaxed cost never overestimates. For the 8-puzzle, "a tile can jump anywhere" gives the number of misplaced tiles, and "a tile can slide onto an occupied square" gives the sum of Manhattan distances. The second is never smaller than the first, so it **dominates**: it expands no more states.

## Adversarial search: games

### Intuition

In a two-player game such as chess you cannot simply plan a path to a win, because the opponent chooses half the moves and will choose the ones worst for you. The right question is: **what is the best outcome I can guarantee, assuming my opponent plays perfectly?**

### Minimax

Consider a two-player, turn-taking, zero-sum game with perfect information. Call the players MAX and MIN. Build the **game tree**: nodes are positions, edges are moves, and the leaves are finished games with a numeric value from MAX's point of view. Values are propagated upward:

$$
\text{minimax}(s) = \begin{cases}
\text{utility}(s) & \text{if } s \text{ is terminal} \\
\max_{a} \; \text{minimax}(\text{result}(s, a)) & \text{if MAX moves at } s \\
\min_{a} \; \text{minimax}(\text{result}(s, a)) & \text{if MIN moves at } s
\end{cases}
$$

MAX picks the child with the highest value and MIN the lowest. The value at the root is the outcome under perfect play by both sides. Minimax is a depth-first traversal: $O(b^m)$ time and $O(bm)$ space for branching factor $b$ and depth $m$.

### Alpha-beta pruning

**Intuition.** You are comparing two job offers. You have fully evaluated the first and it is worth 5 to you. While looking into the second, you learn one thing about it that caps its value at 3. You can stop looking into the second offer immediately. Nothing else you could learn about it would change your decision.

Alpha-beta applies that reasoning throughout the tree. It carries two bounds down the search:

- $\alpha$: the best value MAX can already guarantee along the path to the root.
- $\beta$: the best (lowest) value MIN can already guarantee along that path.

Whenever $\alpha \ge \beta$ at a node, the player who moves higher up would never let play reach it, so its remaining children are skipped.

<figure>
<svg viewBox="0 0 520 220" width="520" role="img" aria-label="A minimax tree. The root is a MAX node with three MIN children. The first MIN node has leaves 3, 12, 8 and value 3. The second MIN node has leaves 2, 4, 6; after seeing 2 the remaining two leaves are pruned.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M260 40 L100 100 M260 40 L260 100 M260 40 L420 100"/>
    <path d="M100 124 L50 180 M100 124 L100 180 M100 124 L150 180"/>
    <path d="M260 124 L210 180"/>
    <path d="M260 124 L260 180 M260 124 L310 180" stroke-dasharray="4 4"/>
    <path d="M420 124 L370 180 M420 124 L420 180 M420 124 L470 180"/>
    <rect x="240" y="16" width="40" height="24"/>
    <circle cx="100" cy="112" r="13"/><circle cx="260" cy="112" r="13"/><circle cx="420" cy="112" r="13"/>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle">
    <text x="260" y="33">3</text>
    <text x="100" y="117">3</text><text x="260" y="117">2</text><text x="420" y="117">2</text>
    <text x="50" y="196">3</text><text x="100" y="196">12</text><text x="150" y="196">8</text>
    <text x="210" y="196">2</text><text x="260" y="196">4</text><text x="310" y="196">6</text>
    <text x="370" y="196">14</text><text x="420" y="196">5</text><text x="470" y="196">2</text>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="290" y="33">MAX</text><text x="442" y="100">MIN</text>
    <text x="230" y="214">pruned</text>
  </g>
</svg>
<figcaption>After the first MIN node returns 3, MAX is guaranteed at least 3. At the second MIN node the first leaf is 2, so that node is worth at most 2 and MAX will never choose it. Its other two leaves (dashed) are never examined.</figcaption>
</figure>

```python
def minimax(node, maximizing, counter):
    """A tree is a nested list; a leaf is a number. counter[0] counts leaves evaluated."""
    if not isinstance(node, list):
        counter[0] += 1
        return node
    values = [minimax(child, not maximizing, counter) for child in node]
    return max(values) if maximizing else min(values)


def alpha_beta(node, maximizing, counter, alpha=float("-inf"), beta=float("inf")):
    if not isinstance(node, list):
        counter[0] += 1
        return node
    if maximizing:
        value = float("-inf")
        for child in node:
            value = max(value, alpha_beta(child, False, counter, alpha, beta))
            alpha = max(alpha, value)
            if alpha >= beta:
                break                      # MIN above already has a better option: prune
        return value
    value = float("inf")
    for child in node:
        value = min(value, alpha_beta(child, True, counter, alpha, beta))
        beta = min(beta, value)
        if alpha >= beta:
            break                          # MAX above already has a better option: prune
    return value


def test_alpha_beta_matches_minimax_with_less_work():
    tree = [[3, 12, 8], [2, 4, 6], [14, 5, 2]]
    full, pruned = [0], [0]
    assert minimax(tree, True, full) == 3
    assert alpha_beta(tree, True, pruned) == 3     # pruning never changes the answer
    assert full[0] == 9 and pruned[0] == 7         # the leaves 4 and 6 were skipped
```

Two facts to remember:

- **Pruning never changes the result.** It only skips branches that provably cannot affect the root's value.
- **Move ordering decides how much is pruned.** If the best move is examined first at every node, alpha-beta examines about $O(b^{m/2})$ nodes, which lets it search **twice as deep** in the same time. With the worst ordering it prunes nothing. In the figure, the third MIN node's leaves arrive in a bad order (14, then 5, then 2), so nothing there can be skipped. Real engines try captures and previously good moves first.

Real game programs cannot reach the leaves, so they cut the search off at a depth limit and apply an **evaluation function**, a heuristic score for the position. Games with chance add nodes that average over outcomes (**expectiminimax**), and games with huge branching factors such as Go use **Monte Carlo tree search** guided by networks trained with [reinforcement learning](../reinforcement-learning/mdps).

Monte Carlo tree search, the alternative when no good evaluation function exists, is built in [Model-based RL and search](../reinforcement-learning/model-based-and-search#monte-carlo-tree-search).

The full treatment, with negamax, move ordering experiments, depth limits, iterative deepening and transposition tables, is in [Game tree search](../dsa/game-tree-search).

## Constraint satisfaction

### Intuition

In a search problem a state is a black box. In a **constraint satisfaction problem (CSP)** a state has structure: a set of **variables**, each with a **domain** of possible values, and **constraints** saying which combinations are allowed. Sudoku, map coloring, class scheduling and seating charts all have this shape. The structure lets a general-purpose solver rule out huge parts of the search without any problem-specific heuristic.

### Mechanism

The base algorithm is [backtracking](../dsa/backtracking): assign one variable at a time and undo when a constraint is violated. Three general ideas make it fast.

- **Which variable next?** The one with the fewest legal values left (**minimum remaining values**, or "most constrained variable"). If a variable is going to fail, find out now, not after a thousand other assignments.
- **Which value first?** The one that rules out the fewest options for the neighbors (**least constraining value**). Variables are chosen to fail fast; values are chosen to succeed.
- **Inference.** After each assignment, shrink the domains of the other variables. **Forward checking** removes values that conflict with the new assignment. **Arc consistency** (the AC-3 algorithm) goes further: an arc $X \to Y$ is consistent if every value of $X$ has some compatible value of $Y$; values without support are deleted, and each deletion can trigger more. If any domain becomes empty, backtrack immediately.

```python
def solve_csp(domains, neighbors, assignment=None):
    """Map coloring style CSP: neighboring variables must differ. Backtracking + MRV + forward checking."""
    assignment = assignment or {}
    if len(assignment) == len(domains):
        return assignment
    var = min((v for v in domains if v not in assignment), key=lambda v: len(domains[v]))   # MRV
    for value in sorted(domains[var]):
        pruned = {n: domains[n] - {value} for n in neighbors[var] if n not in assignment}   # forward checking
        if all(pruned.values()):                                    # no neighbor is left with an empty domain
            result = solve_csp({**domains, **pruned, var: {value}}, neighbors, {**assignment, var: value})
            if result:
                return result
    return None


def test_map_coloring():
    neighbors = {"WA": ["NT", "SA"], "NT": ["WA", "SA", "Q"], "SA": ["WA", "NT", "Q", "NSW", "V"],
                 "Q": ["NT", "SA", "NSW"], "NSW": ["Q", "SA", "V"], "V": ["SA", "NSW"], "T": []}
    colors = {"red", "green", "blue"}
    solution = solve_csp({v: set(colors) for v in neighbors}, neighbors)
    assert all(solution[a] != solution[b] for a in neighbors for b in neighbors[a])
    assert solve_csp({v: {"red", "green"} for v in neighbors}, neighbors) is None   # two colors are not enough
```

## Logic and inference

### Intuition

A search agent knows only what its state says. A **knowledge-based agent** holds a set of sentences it believes (a **knowledge base**) and derives new facts from them. The central question is **entailment**: does the knowledge base $KB$ force a sentence $\alpha$ to be true? Written $KB \models \alpha$, it means $\alpha$ is true in every world where $KB$ is true.

### Propositional logic

Sentences are built from true-or-false symbols with $\lnot, \land, \lor, \Rightarrow$ (see [Discrete math and proofs](../math/discrete-math)). Two ways to decide entailment:

- **Model checking.** Enumerate every assignment of truth values and check. Always correct, and exponential in the number of symbols.
- **Proof by inference rules.** Apply rules that produce new sentences. A procedure is **sound** if it derives only entailed sentences and **complete** if it can derive every entailed sentence.

**Resolution** is a single rule that is both, for sentences in **conjunctive normal form** (an AND of clauses, each an OR of literals). From $(A \lor B)$ and $(\lnot B \lor C)$ it derives $(A \lor C)$: whichever way $B$ goes, one of the others must hold. To prove $KB \models \alpha$, add $\lnot\alpha$ to the knowledge base and resolve until the empty clause (a contradiction) appears. This is proof by contradiction, mechanized.

When every clause has at most one positive literal (rules of the form "if $A$ and $B$ then $C$", called Horn clauses), simpler methods run in linear time: **forward chaining** fires rules from known facts until the query appears, and **backward chaining** works from the query back to the facts. Prolog is backward chaining; see [Programming language paradigms](../systems-and-theory/programming-language-paradigms).

```python
def forward_chain(rules, facts, query):
    """rules: list of (set_of_premises, conclusion). Returns True if query can be derived."""
    known, changed = set(facts), True
    while changed:
        changed = False
        for premises, conclusion in rules:
            if premises <= known and conclusion not in known:
                known.add(conclusion)
                changed = True
    return query in known


def test_forward_chaining():
    rules = [({"rain"}, "wet"), ({"wet", "cold"}, "ice"), ({"ice"}, "slippery")]
    assert forward_chain(rules, {"rain", "cold"}, "slippery")
    assert not forward_chain(rules, {"rain"}, "slippery")        # without "cold" there is no ice
```

### First-order logic

Propositional logic cannot say "every student takes some course" without one symbol per student. **First-order logic** adds objects, **predicates** over them such as $\text{Takes}(x, c)$, and the **quantifiers** $\forall$ and $\exists$. Inference works as before after one extra step: **unification** finds a substitution for variables that makes two expressions identical, so that a general rule can be applied to specific facts. (A small unifier is implemented in [Programming language paradigms](../systems-and-theory/programming-language-paradigms).) Resolution with unification is complete for first-order logic, but entailment is only semi-decidable: a proof will be found if one exists, and the search may run forever if not.

**Planning** applies the same machinery to action. A classical planner describes each action by its preconditions and effects on a set of logical facts, then searches (forward from the start or backward from the goal) for a sequence of actions that makes the goal true.

## Bayesian networks

### Intuition

Logic cannot express "probably". The world is uncertain, and the full way to describe uncertainty over $n$ yes-or-no variables is a joint probability table with $2^n$ entries, which is impossible to write down or to learn. A **Bayesian network** exploits the fact that most variables directly influence only a few others.

### Mechanism

A Bayesian network is a directed acyclic graph with one node per random variable. Each node stores a **conditional probability table**: its distribution given each combination of values of its parents. The network defines the joint distribution as a product of these local tables:

$$
P(x_1, \dots, x_n) = \prod_{i=1}^{n} P(x_i \mid \text{parents}(X_i))
$$

The saving is large: 30 binary variables with at most 3 parents each need at most $30 \times 8 = 240$ numbers instead of $2^{30}$.

The graph also encodes **conditional independence**. Each variable is independent of its non-descendants given its parents. Three patterns cover most reasoning:

- **Chain** $A \to B \to C$: $A$ and $C$ are independent once $B$ is known.
- **Common cause** $A \leftarrow B \to C$: the same. Knowing the cause explains the correlation.
- **Common effect** $A \to B \leftarrow C$: $A$ and $C$ are independent *until* $B$ is observed, and then they become dependent. If the grass is wet and you learn the sprinkler was on, rain becomes less likely. This is **explaining away**.

**Inference** means computing $P(\text{query} \mid \text{evidence})$. The direct method, **enumeration**, sums the joint over every hidden variable and normalizes. It is exponential in the worst case. **Variable elimination** does the same sums in a smart order and caches intermediate results; for large networks, **sampling** methods approximate the answer.

```python
import itertools

# Rain and Sprinkler both cause WetGrass.
P_RAIN, P_SPRINKLER = 0.2, 0.1
P_WET = {(True, True): 0.99, (True, False): 0.9, (False, True): 0.8, (False, False): 0.0}   # keyed by (rain, sprinkler)


def joint(rain, sprinkler, wet):
    p = (P_RAIN if rain else 1 - P_RAIN) * (P_SPRINKLER if sprinkler else 1 - P_SPRINKLER)
    return p * (P_WET[(rain, sprinkler)] if wet else 1 - P_WET[(rain, sprinkler)])


def prob_rain_given(wet, sprinkler=None):
    """Inference by enumeration: sum the joint over the hidden variables, then normalize."""
    totals = {True: 0.0, False: 0.0}
    for rain, spr in itertools.product([True, False], repeat=2):
        if sprinkler is None or spr == sprinkler:
            totals[rain] += joint(rain, spr, wet)
    return totals[True] / (totals[True] + totals[False])


def test_explaining_away():
    assert abs(sum(joint(*values) for values in itertools.product([True, False], repeat=3)) - 1) < 1e-12
    wet_only = prob_rain_given(wet=True)
    wet_and_sprinkler = prob_rain_given(wet=True, sprinkler=True)
    assert wet_only > P_RAIN                    # wet grass is evidence for rain
    assert wet_and_sprinkler < wet_only         # the sprinkler explains the wet grass away
```

A **hidden Markov model** is a Bayesian network unrolled over time: a chain of hidden states, each emitting an observation. Its two standard inference tasks are both dynamic programs over a trellis of (time, state) pairs: **filtering**, the belief about the current state given everything observed so far, computed by the forward algorithm (a sum over previous states), and **most likely explanation**, the single best state sequence, computed by Viterbi (a max). Both are implemented with code, using part-of-speech tags as the hidden states, in [Pre-transformer NLP](../nlp/pre-transformer-nlp).

## Decisions over time

The last unit of the course adds actions and rewards to uncertainty. A **Markov decision process** has states, actions, transition probabilities, rewards and a discount factor $\gamma$. The value of a state under the best behavior satisfies the **Bellman optimality equation**:

$$
V^*(s) = \max_a \sum_{s'} P(s' \mid s, a) \left[ R(s, a, s') + \gamma V^*(s') \right]
$$

**Value iteration** turns that equation into an update and repeats it until the values stop changing. It needs the transition model. **Q-learning** learns the same values from experience alone, one observed transition at a time. Both are taught in the reinforcement learning chapters: [Markov decision processes](../reinforcement-learning/mdps), [Dynamic programming](../reinforcement-learning/dynamic-programming) and [TD and Q-learning](../reinforcement-learning/td-and-q-learning).

## Common traps

- **Testing for the goal too early.** Uniform-cost search and A* must test a state when it is removed from the frontier, not when it is generated.
- **Expecting optimality from an inadmissible heuristic.** If $h$ overestimates even once, A* can return a worse path.
- **Thinking alpha-beta is an approximation.** It returns exactly the minimax value.
- **Mixing up the two CSP orderings.** Pick the *most* constrained variable and the *least* constraining value.
- **Confusing sound and complete.** Sound: never proves something false. Complete: can prove everything true.
- **Reading arrows in a Bayesian network as causation.** They encode conditional independence; a causal reading is an extra assumption.
- **Forgetting explaining away.** Two independent causes become dependent once their common effect is observed.

## Explain it simply

Classical AI is organized trial and error. To solve a puzzle the computer imagines every next move, then every move after that, and looks for a sequence that reaches the goal. Since the possibilities explode, the craft is in choosing what to try first. A* uses a rule of thumb for how far there is left to go. In games, the computer assumes its opponent will always make the most annoying reply and plans for that. In scheduling-type puzzles, it works on the most boxed-in decision first. When it has facts and rules, it chains them together the way a detective does. And when things are uncertain, it keeps a diagram of what influences what, so that a piece of evidence updates only the beliefs it should.

**Analogy.** A* is looking for the exit of a building when you can see daylight at the far end: you still walk the corridors, but you try the ones heading toward the light first. Minimax is cutting a cake under the rule "one cuts, the other chooses": you plan for the other person taking the bigger piece. Alpha-beta is realizing halfway through considering a cut that it is already worse than one you thought of earlier, and dropping it. A Bayesian network is a doctor's reasoning: a cough raises the chance of a cold, but once you learn the patient smokes, the cough is explained and a cold seems less likely again.

## Practice questions

1. Define $f(n)$, $g(n)$ and $h(n)$ in A*. What does setting $h = 0$ give?
2. Define admissible and consistent heuristics. Sketch why admissibility makes A* optimal.
3. How does relaxing a problem give an admissible heuristic?
4. What do $\alpha$ and $\beta$ mean in alpha-beta pruning, and when is a branch cut?
5. How does move ordering affect alpha-beta?
6. In a CSP, what are the minimum-remaining-values and least-constraining-value heuristics?
7. What does forward checking do, and how is arc consistency stronger?
8. What is the resolution rule, and how is it used to prove that $KB$ entails $\alpha$?
9. Write the joint distribution that a Bayesian network represents. Why is that compact?
10. In the network Rain $\to$ WetGrass $\leftarrow$ Sprinkler, are Rain and Sprinkler independent? What changes when WetGrass is observed?
11. What is the Bellman optimality equation?

::: details Answers
1. $g(n)$ is the cost from the start to $n$, $h(n)$ the estimated cost from $n$ to the goal, and $f(n) = g(n) + h(n)$. With $h = 0$, A* is uniform-cost search.
2. Admissible: $h(n)$ never exceeds the true remaining cost. Consistent: $h(n) \le c(n, n') + h(n')$. If a suboptimal goal of cost $C > C^*$ were about to be returned, some frontier state on an optimal path would have $f \le C^* < C$ and would be expanded first.
3. Dropping a restriction makes the problem easier, so its optimal cost is a lower bound on the true cost.
4. $\alpha$ is the best value MAX can already guarantee on the path to the root, and $\beta$ the best MIN can guarantee. When $\alpha \ge \beta$, the remaining children are skipped.
5. Trying the best moves first causes cutoffs earliest. With perfect ordering the cost drops to about $O(b^{m/2})$, doubling the searchable depth; with the worst ordering nothing is pruned.
6. MRV picks the unassigned variable with the fewest legal values left. LCV tries first the value that removes the fewest options from neighboring variables.
7. Forward checking removes from neighbors' domains the values that conflict with the variable just assigned. Arc consistency also propagates: when a domain shrinks, it rechecks the arcs into that variable, repeatedly, until nothing changes.
8. From $(A \lor B)$ and $(\lnot B \lor C)$ infer $(A \lor C)$. Add $\lnot\alpha$ to $KB$ in conjunctive normal form and resolve until the empty clause appears, which shows $KB \land \lnot\alpha$ is contradictory.
9. $P(x_1, \dots, x_n) = \prod_i P(x_i \mid \text{parents}(X_i))$. Each table is exponential only in the number of parents of one node, not in the total number of variables.
10. They are independent with nothing observed. Once WetGrass is observed they become dependent: learning one cause was present lowers the probability of the other (explaining away).
11. $V^*(s) = \max_a \sum_{s'} P(s' \mid s, a)[R(s, a, s') + \gamma V^*(s')]$: the value of a state is the best expected immediate reward plus discounted value of the next state.
:::

## Suggested problems

- [773. Sliding Puzzle](https://leetcode.com/problems/sliding-puzzle/) (state-space search)
- [1091. Shortest Path in Binary Matrix](https://leetcode.com/problems/shortest-path-in-binary-matrix/) (BFS, then try A*)
- [486. Predict the Winner](https://leetcode.com/problems/predict-the-winner/) (minimax)
- [37. Sudoku Solver](https://leetcode.com/problems/sudoku-solver/) (a CSP)

## Further reading

- [UC Berkeley CS 188: Introduction to Artificial Intelligence](https://inst.eecs.berkeley.edu/~cs188/). Free public notes and slides covering search, games, CSPs, logic, Bayes nets and MDPs.
- [Artificial Intelligence: Foundations of Computational Agents](https://artint.info/) by David Poole and Alan Mackworth. Free online textbook.
- [MIT OpenCourseWare 6.034 Artificial Intelligence](https://ocw.mit.edu/courses/6-034-artificial-intelligence-fall-2010/). Free video lectures on search, games and constraints.
- [Red Blob Games: Introduction to A*](https://www.redblobgames.com/pathfinding/a-star/introduction.html) by Amit Patel. Interactive diagrams of BFS, Dijkstra and A*.
- [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html) by Sutton and Barto. Free from the authors; the reference for MDPs and Q-learning.
