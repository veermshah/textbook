---
title: "Game theory"
description: "Nash equilibrium, mixed strategies, zero-sum games and minimax, backward induction, repeated games, auctions and mechanism design, and games inside ML."
seoTitle: "Game theory for ML: Nash, minimax, auctions, GANs"
---

# Game theory

**Game theory** is the study of decisions whose outcome depends on what other decision makers do, when each of them knows this and reasons about the others. Its central idea, the **Nash equilibrium**, describes a situation where nobody can do better by changing only their own choice. This chapter builds the theory from small tables of numbers up to auctions, poker programs and the training dynamics of GANs.

## Where this fits

[Optimization basics](./optimization) and [Constrained optimization and duality](./constrained-optimization) are about one decision maker facing a fixed objective. That picture breaks as soon as a second optimizer appears. If your loss depends on someone else's choice, and their loss depends on yours, there is no single function to walk downhill on: every step you take changes the landscape the other side is standing on, and they move too. Game theory replaces "find the minimum" with "find a point where everyone's choice is consistent with everyone else's".

Machine learning is full of such situations:

- A [GAN](../deep-learning/generative-models#gans) trains two networks with opposite goals.
- Game-playing agents from [Model-based RL and search](../reinforcement-learning/model-based-and-search) improve by playing against themselves.
- [Adversarial bandits](../reinforcement-learning/bandits#adversarial-bandits-and-exp3) assume the environment is an opponent.
- An ads system (see [ML system design cases](../system-design/ml-design-cases#case-2-ads-click-through-rate-prediction)) is an auction, and advertisers respond to its rules.
- [Multi-agent setups](../agents/planning-memory-multi-agent#multi-agent-setups) put several goal-directed programs in one environment.

You need expected values from [Probability](./probability), gradients and gradient descent from [Optimization basics](./optimization), matrix-vector products from [Linear algebra for ML](./linear-algebra), and, for one section, linear programming duality from [Constrained optimization and duality](./constrained-optimization).

## What a game is

A **game** is any situation with three ingredients:

- **Players**: the decision makers. Two firms, two networks, a kicker and a goalkeeper, a thousand advertisers.
- **Strategies**: what each player can choose. A **strategy** is a complete plan of what a player will do; in the simplest games it is a single action.
- **Payoffs**: a number for each player for every combination of choices. The number for player $i$ is called that player's **utility**, and each player wants theirs to be as large as possible.

One list of everyone's choices, one strategy per player, is called a **strategy profile**. The payoffs are a function of the whole profile, not of your own choice alone. That is the entire difference from ordinary optimization.

The standard assumptions are that every player is **rational** (picks what is best for their own payoff given what they believe), that everyone knows the rules and payoffs, and that everyone knows that everyone knows, and so on forever. A fact that everyone knows, everyone knows that everyone knows, and so on without end is called **common knowledge**. These assumptions are strong, and the last section of this chapter looks at what happens when they fail. They are still the right starting point, because they answer a clean question: what should we expect when all the participants are good at this?

"Payoff" does not have to mean money, and "rational" does not mean selfish. A payoff is whatever the player is trying to maximize. If a player cares about fairness, put that in their payoff. The theory takes the payoffs as given and works out the consequences.

### Why optimization alone is not enough

Suppose you tried to treat the other player as part of the environment. You would estimate what they do, then optimize against that estimate. But they are doing the same to you, so your estimate of them depends on their estimate of you, which depends on your estimate of them. The regress has to be closed somehow. Game theory closes it with a fixed point: a profile of strategies where each player's choice is already the best answer to the others' choices, so no further adjustment happens.

## Normal-form games

A **normal-form game** is a game described by a table: every player picks a strategy at the same time, without seeing the others' choices, and the table gives each player's payoff for each profile. With two players the table is a pair of matrices, $A$ for the row player and $B$ for the column player: if row picks $i$ and column picks $j$, row gets $A_{ij}$ and column gets $B_{ij}$. Each cell is written as "row's payoff, column's payoff".

"At the same time" means only that neither sees the other's choice before committing. Sealed bids opened a day apart are simultaneous in this sense.

### The prisoner's dilemma

Two suspects are held in separate rooms. Each can stay silent (**cooperate** with the other suspect) or testify against the other (**defect**). If both stay silent, each serves 2 years on a minor charge. If one testifies and the other stays silent, the one who testified walks free and the other serves 5 years. If both testify, each serves 4 years. Take the payoff to be 5 minus the years served, so that larger is better:

| | Column: cooperate | Column: defect |
|---|---|---|
| **Row: cooperate** | 3, 3 | 0, 5 |
| **Row: defect** | 5, 0 | 1, 1 |

Look at it from the row player's side. If column cooperates, row gets 3 by cooperating and 5 by defecting. If column defects, row gets 0 by cooperating and 1 by defecting. Defecting is better in both cases. Row does not need to guess what column will do. The game is symmetric, so the same holds for column. Both defect and both get 1, although both cooperating would have given each of them 3.

<figure>
<svg viewBox="0 0 340 222" width="340" role="img" aria-label="The prisoner's dilemma payoff matrix. In each cell the first number is the row player's payoff and the second is the column player's. Best-response payoffs are circled: the row player's 5 and 1 in the defect row, the column player's 5 and 1 in the defect column. Only the defect, defect cell has both numbers circled.">
<g fill="none" stroke="currentColor">
<rect x="110" y="50" width="220" height="140" stroke-width="1.5"/>
<path d="M220 50 L220 190 M110 120 L330 120" stroke-width="1.5"/>
<rect x="223" y="123" width="104" height="64" stroke-width="3"/>
<circle cx="145" cy="155" r="14" stroke-width="1.5"/>
<circle cx="255" cy="155" r="14" stroke-width="1.5"/>
<circle cx="295" cy="85" r="14" stroke-width="1.5"/>
<circle cx="295" cy="155" r="14" stroke-width="1.5"/>
</g>
<g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
<text x="220" y="16" font-size="12">Column player</text>
<text x="165" y="40">Cooperate</text><text x="275" y="40">Defect</text>
<text x="8" y="40" font-size="12" text-anchor="start">Row player</text>
<text x="102" y="90" text-anchor="end">Cooperate</text><text x="102" y="160" text-anchor="end">Defect</text>
<text x="145" y="90" font-size="15">3</text><text x="185" y="90" font-size="15">3</text>
<text x="255" y="90" font-size="15">0</text><text x="295" y="90" font-size="15">5</text>
<text x="145" y="160" font-size="15">5</text><text x="185" y="160" font-size="15">0</text>
<text x="255" y="160" font-size="15">1</text><text x="295" y="160" font-size="15">1</text>
<text x="170" y="212" font-size="12">circled: a best response to the other's choice</text>
</g>
</svg>
<figcaption>The prisoner's dilemma with best responses circled. Reading down each column, the row player's best payoff is circled; reading across each row, the column player's. The only cell where both numbers are circled is (defect, defect), the game's one Nash equilibrium.</figcaption>
</figure>

The lesson is not that people are bad. It is that **individually rational choices can add up to an outcome that is worse for everyone**, and that pointing this out to the players does not fix it: knowing the whole table, each still does better by defecting. Changing the outcome requires changing the game (contracts, repetition, reputation, a regulator), and much of this chapter is about how. Arms races, overfishing, price wars, and every "if I do not do it, a competitor will" argument have this structure.

### Dominant and dominated strategies

Strategy $s$ **strictly dominates** strategy $t$ for a player if $s$ gives that player a strictly higher payoff than $t$ against every possible choice of the others. A strategy that strictly dominates all of the player's other strategies is called a **dominant strategy**, and a strategy that some other strategy strictly dominates is called a **dominated strategy**. (With "at least as high everywhere and strictly higher somewhere", the word is **weakly** dominates.)

In the prisoner's dilemma, defect is a dominant strategy for both players. A dominant strategy is the strongest prediction game theory can make, because it needs no assumption about the others at all.

Most games have no dominant strategy, but they may have dominated ones, and a rational player never plays a strictly dominated strategy. If the other players know that, they can delete it from the table, and then something of theirs may become dominated in the smaller table. Repeating this is called **iterated elimination of strictly dominated strategies**. Each round uses one more layer of "I know that you know that I am rational".

A worked example, with the row player choosing U, M or D and the column player L, C or R:

| | L | C | R |
|---|---|---|---|
| **U** | 5, 3 | 3, 5 | 1, 0 |
| **M** | 4, 0 | 5, 5 | 1, 2 |
| **D** | 5, 2 | 4, 4 | 4, 1 |

Row has no dominated strategy here: D is a best reply to L and to R, and M is the best reply to C. But for column, C beats L in every row (5, 5, 4 against 3, 0, 2) and beats R in every row. Column will play C. Row, knowing this, compares only the C column: 3, 5, 4, so row plays M. The prediction is (M, C) with payoffs (5, 5), and it took two layers of reasoning to reach.

```python
import itertools
import random

import numpy as np


def iterated_elimination(A, B):
    """Delete strictly dominated pure strategies until none is left. Returns surviving (rows, cols).

    A[i, j] is the row player's payoff, B[i, j] the column player's. O((m + n) * m * n * (m + n)) worst case.
    """
    rows, cols = list(range(A.shape[0])), list(range(A.shape[1]))
    while True:
        bad_row = next((r for r in rows for o in rows if all(A[o, c] > A[r, c] for c in cols)), None)
        if bad_row is not None:
            rows.remove(bad_row)
            continue
        bad_col = next((c for c in cols for o in cols if all(B[r, o] > B[r, c] for r in rows)), None)
        if bad_col is None:
            return rows, cols
        cols.remove(bad_col)


PD_A = np.array([[3, 0], [5, 1]])            # index 0 = cooperate, 1 = defect
PD_B = PD_A.T                                 # symmetric game: column's payoffs are the transpose
assert iterated_elimination(PD_A, PD_B) == ([1], [1])          # only (defect, defect) survives

ELIM_A = np.array([[5, 3, 1], [4, 5, 1], [5, 4, 4]])
ELIM_B = np.array([[3, 5, 0], [0, 5, 2], [2, 4, 1]])
assert iterated_elimination(ELIM_A, ELIM_B) == ([1], [1])      # (M, C)
```

For strict dominance the order of deletions does not change what survives. When one profile survives, as here, the game is called dominance solvable. Usually several survive, and a sharper idea is needed.

## Nash equilibrium

A **best response** is a strategy that gives a player the highest payoff available against a given choice by the others. A **Nash equilibrium** is a strategy profile in which every player's strategy is a best response to the other players' strategies. Equivalently: no player can gain by changing their own strategy while the others keep theirs. Writing $u_i$ for player $i$'s payoff, $s_i$ for their strategy and $s_{-i}$ for everyone else's, the profile $s^\star$ is a Nash equilibrium when

$$
u_i(s_i^\star, s_{-i}^\star) \ge u_i(s_i, s_{-i}^\star) \quad \text{for every player } i \text{ and every alternative } s_i .
$$

Three things to notice. The test is about **unilateral** deviations: one player moves, everyone else stays. It says nothing about two players deviating together. Second, an equilibrium is a statement of **stability**, not of quality: it is where the regress "I think that you think" comes to rest. Third, it is self-enforcing: if everyone expects the equilibrium to be played, nobody has a reason to do otherwise, so the expectation fulfils itself.

### Finding pure equilibria by checking cells

A **pure strategy** is a single definite choice, with no randomness. To find every Nash equilibrium in pure strategies of a two-player table, mark the row player's best payoff in each column and the column player's best payoff in each row. A cell with both marks is an equilibrium. That is exactly what the circles in the figure above do.

```python
def pure_nash(A, B):
    """All pure Nash equilibria of a bimatrix game, as (row, col) pairs. O(m * n * (m + n))."""
    return [(i, j) for i in range(A.shape[0]) for j in range(A.shape[1])
            if A[i, j] == A[:, j].max() and B[i, j] == B[i, :].max()]


def pareto_efficient_cells(A, B):
    """Cells that no other cell beats for one player without hurting the other."""
    cells = list(itertools.product(range(A.shape[0]), range(A.shape[1])))
    return [(i, j) for i, j in cells
            if not any(A[k, l] >= A[i, j] and B[k, l] >= B[i, j] and (A[k, l], B[k, l]) != (A[i, j], B[i, j])
                       for k, l in cells)]


assert pure_nash(PD_A, PD_B) == [(1, 1)]
assert pure_nash(ELIM_A, ELIM_B) == [(1, 1)]                    # agrees with iterated elimination

COORD_A = np.array([[1, 0], [0, 1]]); COORD_B = COORD_A.copy()                 # drive on the left or the right
BOS_A = np.array([[2, 0], [0, 1]]);   BOS_B = np.array([[1, 0], [0, 2]])       # battle of the sexes
STAG_A = np.array([[4, 0], [3, 3]]);  STAG_B = STAG_A.T                         # index 0 = stag, 1 = hare
PENNIES_A = np.array([[1, -1], [-1, 1]]); PENNIES_B = -PENNIES_A               # matching pennies

assert pure_nash(COORD_A, COORD_B) == [(0, 0), (1, 1)]
assert pure_nash(BOS_A, BOS_B) == [(0, 0), (1, 1)]
assert pure_nash(STAG_A, STAG_B) == [(0, 0), (1, 1)]
assert pure_nash(PENNIES_A, PENNIES_B) == []

# In the prisoner's dilemma the single equilibrium is the single outcome that is NOT Pareto efficient.
assert set(pareto_efficient_cells(PD_A, PD_B)) == {(0, 0), (0, 1), (1, 0)}
```

### Games with several equilibria

The four small games in that code are the standard vocabulary for what can happen.

**Pure coordination.** Two drivers approach each other, and each picks a side of the road. Both left is fine, both right is fine, one of each is a crash. There are two equilibria and nothing in the payoffs chooses between them. What chooses is convention, history or a law. Technical standards, protocols and file formats are coordination games.

**Battle of the sexes.** Two people want to spend the evening together, but one prefers event 1 and the other event 2. The payoffs are (2, 1) if both go to event 1, (1, 2) if both go to event 2, and (0, 0) if they split up. Again there are two pure equilibria, but now the players disagree about which is better. Coordination with a conflict of interest is the usual shape of a negotiation over a standard.

**Stag hunt.** Two hunters each choose between hunting a stag, which needs both of them and pays 4 each, and hunting a hare, which each can catch alone for 3. A lone stag hunter gets 0. Both hunting stag is an equilibrium, and it is the better one. Both hunting hare is also an equilibrium: if you expect your partner to chase hares, you should too. Hunting stag is only worth it if you believe your partner will with probability $q$ where $4q \ge 3$, so $q \ge 3/4$. Hare is the safe choice, called **risk dominant**, and stag is the **payoff dominant** one. The stag hunt is a model of trust: nobody is tempted to cheat (unlike in the prisoner's dilemma), but everybody can be scared off.

Multiple equilibria are a real limit on the theory's predictive power. It says the outcome will be one of them and is silent about which. That question is called **equilibrium selection**.

### A game with no pure equilibrium

**Matching pennies.** Each of two players shows a coin, heads or tails. If the coins match, row wins 1 from column. If they differ, column wins 1 from row. Check every cell: in each one, the loser would rather switch. There is no pure equilibrium, and the next section shows what replaces it.

### Pareto efficiency versus equilibrium

An outcome is **Pareto efficient** if no other outcome makes some player better off without making another worse off. It is a minimal notion of "not wasteful": if an outcome is not Pareto efficient, there is free value left on the table.

Efficiency and equilibrium are different properties and neither implies the other. In the prisoner's dilemma, three of the four outcomes are Pareto efficient, and the one that is not is the equilibrium. In the stag hunt, one equilibrium is efficient and the other is not. Equilibrium asks "can one player gain by moving alone?". Efficiency asks "could the group as a whole do better?". The gap between them is the reason institutions, contracts and mechanism design exist.

## Mixed strategies

### Randomizing to be unexploitable

In matching pennies, any predictable choice loses. If row always plays heads, column plays tails. If row alternates, column learns the pattern. The only way not to be exploited is to be unpredictable, and the only way to be reliably unpredictable is to actually randomize.

A **mixed strategy** is a probability distribution over a player's pure strategies. The player commits to the probabilities and lets a random draw pick the action. Payoffs become [expected values](./probability): if row plays the distribution $x$ over rows and column plays $y$ over columns, independently, then

$$
\mathbb{E}[\text{row's payoff}] = \sum_{i}\sum_{j} x_i\, A_{ij}\, y_j = x^\top A\, y, \qquad \mathbb{E}[\text{column's payoff}] = x^\top B\, y .
$$

The definition of Nash equilibrium is unchanged: each player's mixed strategy must be a best response to the other's.

One fact makes checking this easy. For a fixed $y$, row's expected payoff $x^\top (A y)$ is a weighted average of the numbers $(Ay)_i$, the payoffs of row's pure strategies, with weights $x_i$. An average cannot exceed its largest term. So **some pure strategy is always among the best responses**, and to test whether a profile is an equilibrium it is enough to check that no **pure** deviation helps.

### The indifference principle

The same averaging argument gives the main tool for computing mixed equilibria. Suppose row's equilibrium strategy puts positive probability on two pure strategies, and one of them had a strictly higher expected payoff than the other. Then row could shift probability from the worse to the better and gain, so it was not an equilibrium. Therefore:

> In a mixed equilibrium, every pure strategy a player uses with positive probability has the same expected payoff, and no unused strategy has a higher one.

This is the **indifference principle**. Its consequence is easy to get backwards: a player's probabilities are chosen to make the **opponent** indifferent. Your own mix does not change your own payoff at equilibrium (you are indifferent among the strategies you use), but it is exactly what keeps the opponent from having a profitable pure reply.

**Matching pennies.** Let row play heads with probability $p$. Column's expected payoff is $-p + (1 - p) = 1 - 2p$ from heads and $p - (1 - p) = 2p - 1$ from tails. Column is indifferent when $1 - 2p = 2p - 1$, so $p = 1/2$. By symmetry column plays heads with probability $1/2$. Each player's expected payoff is 0, and neither can gain by deviating: against a fair coin, every strategy earns 0.

### A game with unequal payoffs: the penalty kick

A kicker chooses to shoot left or right, and the goalkeeper dives left or right at the same moment. The entries are the probability of a goal, which the kicker wants high and the keeper wants low:

| | Keeper dives left | Keeper dives right |
|---|---|---|
| **Kick left** | 0.5 | 0.9 |
| **Kick right** | 0.8 | 0.2 |

Left is this kicker's stronger side: even when the keeper guesses correctly, a left kick scores half the time, against 0.2 on the right. Let $p$ be the probability of kicking left and $q$ the probability that the keeper dives left.

The keeper's $q$ must make the kicker indifferent:

$$
\underbrace{0.5q + 0.9(1 - q)}_{\text{kick left}} = \underbrace{0.8q + 0.2(1 - q)}_{\text{kick right}} \;\Longrightarrow\; 0.9 - 0.4q = 0.2 + 0.6q \;\Longrightarrow\; q = 0.7 .
$$

The kicker's $p$ must make the keeper indifferent:

$$
\underbrace{0.5p + 0.8(1 - p)}_{\text{dive left}} = \underbrace{0.9p + 0.2(1 - p)}_{\text{dive right}} \;\Longrightarrow\; 0.8 - 0.3p = 0.2 + 0.7p \;\Longrightarrow\; p = 0.6 .
$$

The scoring probability at equilibrium is $0.8 - 0.3 \cdot 0.6 = 0.62$. The keeper covers the kicker's strong side 70% of the time, and the kicker still uses it 60% of the time. Notice which numbers determined what: $q = 0.7$ came from the kicker's indifference and $p = 0.6$ from the keeper's.

The figure shows why the equilibrium is where it is. If the keeper dives left less than 70% of the time, kicking left is strictly better, so the kicker's best response is $p = 1$. Above 70% it is $p = 0$. Only at exactly $q = 0.7$ is the kicker willing to mix. The keeper's best response has the same step shape in the other direction, and the two step curves cross in exactly one point.

<figure>
<svg viewBox="0 0 340 266" width="340" role="img" aria-label="Best-response curves for the penalty kick. The horizontal axis is q, the probability the keeper dives left. The vertical axis is p, the probability the kicker kicks left. The kicker's best response is p equals 1 for q below 0.7 and p equals 0 above. The keeper's best response is q equals 0 for p below 0.6 and q equals 1 above. The two step curves cross only at q 0.7, p 0.6.">
<g fill="none" stroke="currentColor">
<path d="M60 20 L60 220 L300 220" stroke-width="1" opacity="0.6"/>
<path d="M300 20 L300 220 M60 20 L300 20" stroke-width="1" opacity="0.25"/>
<path d="M60 20 L228 20 L228 220 L300 220" stroke-width="2.5"/>
<path d="M60 220 L60 100 L300 100 L300 20" stroke-width="2.5" stroke-dasharray="6 4"/>
<path d="M228 220 L228 225 M60 100 L55 100" stroke-width="1"/>
</g>
<circle cx="228" cy="100" r="5" fill="currentColor"/>
<g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
<text x="68" y="38">kicker's best response (solid)</text>
<text x="68" y="118">keeper's best response</text>
<text x="68" y="132">(dashed)</text>
<text x="236" y="92">(0.7, 0.6)</text>
<text x="60" y="238" text-anchor="middle">0</text><text x="228" y="238" text-anchor="middle">0.7</text><text x="300" y="238" text-anchor="middle">1</text>
<text x="50" y="224" text-anchor="end">0</text><text x="50" y="104" text-anchor="end">0.6</text><text x="50" y="24" text-anchor="end">1</text>
<text x="180" y="258" text-anchor="middle">q = P(keeper dives left)</text>
<text x="16" y="120" text-anchor="middle" transform="rotate(-90 16 120)">p = P(kick left)</text>
</g>
</svg>
<figcaption>Best responses in the penalty kick. Each player's best response jumps from one pure strategy to the other at the point where the opponent's mix makes them indifferent. The curves cross once, at the mixed equilibrium.</figcaption>
</figure>

### A solver for 2 by 2 games

For a general two-player game with two strategies each, the indifference equations solve in closed form. With $p$ the probability of row's first strategy and $q$ of column's first strategy,

$$
p = \frac{B_{22} - B_{21}}{B_{11} - B_{12} - B_{21} + B_{22}}, \qquad
q = \frac{A_{22} - A_{12}}{A_{11} - A_{12} - A_{21} + A_{22}} .
$$

Row's probability uses only column's payoffs $B$, and the other way round. If either value falls outside the open interval from 0 to 1, or a denominator is zero, there is no equilibrium in which both players mix.

```python
def mixed_nash_2x2(A, B):
    """Fully mixed equilibrium of a 2x2 game as (p, q), or None. p, q = probability of the first row, column."""
    den_p = B[0, 0] - B[0, 1] - B[1, 0] + B[1, 1]
    den_q = A[0, 0] - A[0, 1] - A[1, 0] + A[1, 1]
    if den_p == 0 or den_q == 0:
        return None
    p, q = (B[1, 1] - B[1, 0]) / den_p, (A[1, 1] - A[0, 1]) / den_q
    return (p, q) if 0 < p < 1 and 0 < q < 1 else None


def deviation_gains(A, B, x, y):
    """How much each player could gain with their best pure deviation. Both are 0 at a Nash equilibrium."""
    return (A @ y).max() - x @ A @ y, (x @ B).max() - x @ B @ y


def is_nash(A, B, x, y, tol=1e-9):
    return max(deviation_gains(A, B, x, y)) <= tol


def mix2(p):
    return np.array([p, 1 - p])


assert mixed_nash_2x2(PENNIES_A, PENNIES_B) == (0.5, 0.5)

KICK_A = np.array([[0.5, 0.9], [0.8, 0.2]])        # kicker maximizes the scoring probability
KICK_B = -KICK_A                                    # keeper minimizes it
kick_p, kick_q = mixed_nash_2x2(KICK_A, KICK_B)
assert np.allclose([kick_p, kick_q], [0.6, 0.7])
assert np.isclose(mix2(kick_p) @ KICK_A @ mix2(kick_q), 0.62)
assert is_nash(KICK_A, KICK_B, mix2(kick_p), mix2(kick_q))
assert not is_nash(KICK_A, KICK_B, mix2(0.5), mix2(0.5))        # a 50/50 kicker can be exploited
assert np.isclose((mix2(0.5) @ KICK_A).min(), 0.55)               # the keeper just dives right every time

# Battle of the sexes has a third, mixed equilibrium, and it is worse for both than either pure one.
bos_p, bos_q = mixed_nash_2x2(BOS_A, BOS_B)
assert np.allclose([bos_p, bos_q], [2 / 3, 1 / 3]) and is_nash(BOS_A, BOS_B, mix2(bos_p), mix2(bos_q))
assert np.isclose(mix2(bos_p) @ BOS_A @ mix2(bos_q), 2 / 3)
# The prisoner's dilemma has no mixed equilibrium: a dominated strategy gets probability zero.
assert mixed_nash_2x2(PD_A, PD_B) is None
```

The 50/50 kicker in that code shows what "exploitable" means numerically. A kicker who shoots left only half the time is underusing the strong side, and the keeper's best reply is to dive right every time, which holds the scoring rate to $0.5 \cdot 0.9 + 0.5 \cdot 0.2 = 0.55$. The equilibrium mix guarantees 0.62 against anything the keeper does. Any departure from the equilibrium mix hands the opponent a pure strategy that beats it.

### Nash's existence theorem

Matching pennies had no pure equilibrium but did have a mixed one. That is not luck:

> **Nash's theorem (1950).** Every game with a finite number of players, each with a finite number of pure strategies, has at least one Nash equilibrium, possibly in mixed strategies.

The proof builds a continuous map that nudges each player's mix toward better responses and applies a fixed-point theorem to show the map has a point it leaves unchanged, which must be an equilibrium. It says an equilibrium exists and gives no efficient way to find one. For two-player zero-sum games, equilibria can be computed in polynomial time by linear programming, as the next section shows. For general games, even with two players, no polynomial-time algorithm is known, and the problem is complete for a complexity class called PPAD, which is believed to be hard.

What does a mixed equilibrium mean in practice? There are three readings, all useful. Players literally randomize (poker bluffing, penalty kicks, security patrols). Or the probabilities describe a **population**: 60% of kickers are left-kickers. Or they describe the opponent's **uncertainty** about what a player will do.

## Zero-sum games

A **zero-sum game** is a two-player game in which one player's gain is exactly the other's loss, so $B = -A$. A single matrix $A$ describes it: the row player maximizes $x^\top A y$ and the column player minimizes it. Matching pennies and the penalty kick are zero-sum. Chess, Go and heads-up poker are too. These games are pure conflict, with nothing to coordinate on, and they are the one large class where game theory gives a complete and computable answer.

### Security levels: maximin and minimax

Since the opponent wants the opposite of what you want, a cautious way to choose is to assume the worst. A player's **security level** is the largest payoff they can guarantee no matter what the opponent does. For the row player with strategy $x$, the guarantee is $\min_y x^\top A y$, and choosing $x$ to maximize it gives the **maximin** value. The column player does the mirror image and gets the **minimax** value:

$$
\underline{v} = \max_x \min_y\, x^\top A y, \qquad \overline{v} = \min_y \max_x\, x^\top A y .
$$

Always $\underline{v} \le \overline{v}$. The reason is the one used for weak duality in [the game view of the Lagrangian](./constrained-optimization#a-game-view): in $\underline{v}$ the row player commits first and the column player replies knowing the choice, and moving second is never a disadvantage.

With pure strategies only, the two can differ. In matching pennies, any pure row guarantees only $-1$, and any pure column concedes $+1$: a gap of 2. Whoever is forced to reveal a pure choice first loses.

### The minimax theorem

> **Minimax theorem (von Neumann, 1928).** In a finite two-player zero-sum game with mixed strategies allowed, $\max_x \min_y\, x^\top A y = \min_y \max_x\, x^\top A y$.

The common number $v$ is called the **value of the game**. The row player has a mixed strategy that guarantees at least $v$ on average whatever column does, and the column player has one that guarantees row gets at most $v$. Announcing your mixed strategy in advance costs you nothing, because the opponent learns the probabilities but not the coin flip.

Three consequences make zero-sum games much better behaved than general ones:

- A pair of strategies is a Nash equilibrium exactly when each is a maximin strategy for its player.
- Every equilibrium has the same payoff, $v$. There is no equilibrium selection problem about payoffs.
- Equilibrium strategies are **interchangeable**: any maximin $x$ with any minimax $y$ is an equilibrium. You can compute your side alone, without coordinating on which equilibrium is being played.

**The tie to LP duality.** The row player's problem is a linear program. For a fixed $x$, the worst reply is a pure column (the averaging argument again), so $\min_y x^\top A y = \min_j (x^\top A)_j$, and maximizing that guarantee is

$$
\max_{x,\, v}\ v \quad \text{subject to} \quad (x^\top A)_j \ge v \ \text{ for every column } j, \qquad \sum_i x_i = 1, \qquad x \ge 0 .
$$

The column player's problem is $\min_{y, w} w$ subject to $(Ay)_i \le w$ for every row $i$, with $y$ a probability vector. Write out the dual of the first program with the recipe in [Linear programming and its dual](./constrained-optimization#linear-programming-and-its-dual-briefly) and you get the second: the multipliers on the row player's column constraints are the column player's probabilities. Weak duality is $\underline{v} \le \overline{v}$. Strong duality, which always holds for feasible linear programs, is the minimax theorem. The opponent's optimal strategy is the vector of shadow prices on your constraints.

### Solving small zero-sum games

By the indifference principle, if the equilibrium uses the rows in a set $I$ and the columns in a set $J$, then the column mix makes every row in $I$ earn exactly $v$, and the row mix makes every column in $J$ cost exactly $v$. Those are linear equations. For small games one can simply try every pair of supports of equal size, solve, and keep the answer that passes the equilibrium test. This takes exponential time in general, so it is only for small tables. A linear programming solver handles large games in polynomial time.

```python
def exploitability(A, x, y):
    """Best-response gain available to the two players combined. Zero exactly at an equilibrium."""
    return (A @ y).max() - (x @ A).min()


def solve_zero_sum(A):
    """Exact equilibrium (x, y, value) of a small zero-sum game by support enumeration. Exponential time."""
    m, n = A.shape
    for k in range(1, min(m, n) + 1):
        for rows in itertools.combinations(range(m), k):
            for cols in itertools.combinations(range(n), k):
                sub = A[np.ix_(rows, cols)]
                system = np.zeros((k + 1, k + 1))
                system[:k, k], system[k, :k] = -1, 1            # unknowns: k probabilities, then the value
                rhs = np.zeros(k + 1); rhs[k] = 1
                try:
                    system[:k, :k] = sub                         # each used row earns exactly v
                    y_part = np.linalg.solve(system, rhs)
                    system[:k, :k] = sub.T                       # each used column costs exactly v
                    x_part = np.linalg.solve(system, rhs)
                except np.linalg.LinAlgError:
                    continue
                if min(x_part[:k].min(), y_part[:k].min()) < -1e-12:
                    continue
                x, y = np.zeros(m), np.zeros(n)
                x[list(rows)], y[list(cols)] = x_part[:k], y_part[:k]
                if exploitability(A, x, y) < 1e-9:
                    return x, y, x @ A @ y
    raise ValueError("no equilibrium found; the game is degenerate")


# A game with a saddle point: pure maximin equals pure minimax, so nobody needs to mix.
SADDLE = np.array([[3.0, 1.0, 4.0], [2.0, 0.0, 1.0]])
assert SADDLE.min(axis=1).max() == SADDLE.max(axis=0).min() == 1.0
assert solve_zero_sum(SADDLE)[2] == 1.0

# Matching pennies: the pure security levels are -1 and +1; mixing closes the gap to the value 0.
assert PENNIES_A.min(axis=1).max() == -1 and PENNIES_A.max(axis=0).min() == 1
assert np.isclose(solve_zero_sum(PENNIES_A.astype(float))[2], 0.0)
assert np.isclose(solve_zero_sum(KICK_A)[2], 0.62)

RPS = np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]])      # rows and columns: rock, paper, scissors
rps_x, rps_y, rps_v = solve_zero_sum(RPS)
assert np.allclose(rps_x, 1 / 3) and np.allclose(rps_y, 1 / 3) and np.isclose(rps_v, 0)

BIASED_RPS = np.array([[0.0, -1.0, 2.0], [1.0, 0.0, -1.0], [-2.0, 1.0, 0.0]])   # rock beating scissors pays double
b_x, b_y, b_v = solve_zero_sum(BIASED_RPS)
assert np.allclose(b_x, [0.25, 0.5, 0.25]) and np.allclose(b_y, [0.25, 0.5, 0.25]) and np.isclose(b_v, 0)
# The certificate: x guarantees at least v against every column, y concedes at most v against every row.
assert (b_x @ BIASED_RPS).min() >= b_v - 1e-12 and (BIASED_RPS @ b_y).max() <= b_v + 1e-12
```

**Rock-paper-scissors** has the uniform mix as its equilibrium and value 0, as symmetry demands.

**The biased variant** makes a win with rock against scissors worth 2 and leaves the other wins at 1. Intuition says to play more rock. The equilibrium says otherwise: rock 1/4, paper 1/2, scissors 1/4. To check it by hand, require each of the opponent's pure strategies to earn 0 against the mix $(r, p, s)$: playing rock earns $-p + 2s$, playing paper earns $r - s$, playing scissors earns $-2r + p$. Setting all three to zero gives $r = s$ and $p = 2s$, hence $(1/4, 1/2, 1/4)$. The extra reward for rock makes scissors dangerous to play and rock attractive, and the response to an opponent drawn toward rock is paper. Equilibrium play is set by the opponent's incentives, as in the penalty kick.

### Learning dynamics that find the equilibrium

Solving a linear program requires the whole matrix up front. A different route is to let two simple learners play the game over and over, each adapting to the other. In zero-sum games, several natural learning rules lead to the equilibrium, in a specific sense: the **time-averaged** strategies converge, even when the strategies played round by round do not.

**Fictitious play** (Brown, 1951) is the most naive rule. Each round, each player assumes the opponent's next move will be drawn from the opponent's empirical history so far, and plays a best response to that. Robinson proved in 1951 that in two-player zero-sum games the empirical frequencies converge to an equilibrium.

**Multiplicative weights**, also called Hedge, keeps a weight per pure strategy and multiplies each weight by $e^{\eta \cdot \text{payoff}}$ every round, playing the normalized weights as a mixed strategy. Strategies that have done well get exponentially more probability, but nothing is ever dropped to zero. It is the full-information relative of [EXP3](../reinforcement-learning/bandits#adversarial-bandits-and-exp3).

**Regret matching** (Hart and Mas-Colell, 2000) tracks, for each pure strategy, how much better the player would have done by always playing it: its cumulative **regret**. It then plays each strategy with probability proportional to its positive regret. There is no step size to tune, and it is the building block of the poker algorithms described later.

```python
def fictitious_play(A, steps):
    """Both players best-respond to the opponent's empirical mix. Returns the empirical mixes. O(steps * m * n)."""
    m, n = A.shape
    row_counts, col_counts = np.zeros(m), np.zeros(n)
    row_counts[0] = col_counts[0] = 1                         # arbitrary first move
    for _ in range(steps):
        i, j = int(np.argmax(A @ col_counts)), int(np.argmin(row_counts @ A))
        row_counts[i] += 1
        col_counts[j] += 1
    return row_counts / row_counts.sum(), col_counts / col_counts.sum()


def multiplicative_weights_selfplay(A, steps, eta):
    """Hedge against Hedge. Returns (average x, average y, last x, last y). O(steps * m * n)."""
    m, n = A.shape
    row_gain, col_loss = np.zeros(m), np.zeros(n)
    row_gain[0] = 1.0                                         # break the symmetry so the dynamics move
    x_sum, y_sum = np.zeros(m), np.zeros(n)
    for _ in range(steps):
        x = np.exp(eta * (row_gain - row_gain.max())); x /= x.sum()
        y = np.exp(-eta * (col_loss - col_loss.min())); y /= y.sum()
        x_sum += x; y_sum += y
        row_gain += A @ y                                     # what each row would have earned this round
        col_loss += x @ A                                     # what each column would have conceded
    return x_sum / steps, y_sum / steps, x, y


def regret_matching_selfplay(A, steps):
    """Regret matching against itself, with expected payoffs. Returns the average strategies."""
    m, n = A.shape
    row_regret, col_regret = np.zeros(m), np.zeros(n)
    row_regret[0] = 1.0
    x_sum, y_sum = np.zeros(m), np.zeros(n)

    def from_regret(regret):
        positive = np.maximum(regret, 0)
        return positive / positive.sum() if positive.sum() > 0 else np.full(len(regret), 1 / len(regret))

    for _ in range(steps):
        x, y = from_regret(row_regret), from_regret(col_regret)
        x_sum += x; y_sum += y
        row_payoffs, col_losses = A @ y, x @ A
        row_regret += row_payoffs - x @ row_payoffs           # gain from having played each row instead
        col_regret += x @ col_losses - col_losses             # the column player wants low losses
    return x_sum / steps, y_sum / steps


BIASED_EQ = np.array([0.25, 0.5, 0.25])
fp_x, fp_y = fictitious_play(BIASED_RPS, 20000)
mw_x, mw_y, mw_last_x, mw_last_y = multiplicative_weights_selfplay(BIASED_RPS, 5000, eta=0.05)
rm_x, rm_y = regret_matching_selfplay(BIASED_RPS, 5000)

for avg_x, avg_y in [(fp_x, fp_y), (mw_x, mw_y), (rm_x, rm_y)]:
    assert np.abs(avg_x - BIASED_EQ).max() < 0.02 and np.abs(avg_y - BIASED_EQ).max() < 0.02
    assert exploitability(BIASED_RPS, avg_x, avg_y) < 0.05

# The strategies actually being played at the end are nowhere near equilibrium: they are still cycling.
assert exploitability(BIASED_RPS, mw_last_x, mw_last_y) > 1.0
```

The last assert is the important caveat. The players never settle down. They chase each other around the equilibrium (rock is punished, so paper falls, so scissors rises, and so on), and it is only the running average of that orbit that lands on $(1/4, 1/2, 1/4)$. The same behavior returns below in GAN training.

### Why no-regret learning converges in zero-sum games

A player's [regret](../reinforcement-learning/bandits#regret) after $T$ rounds is the payoff of the best single pure strategy in hindsight minus what the player actually earned. An algorithm is called **no-regret** if its average regret per round goes to zero against any opponent. Multiplicative weights and regret matching are both no-regret, with average regret of order $1/\sqrt{T}$.

Suppose both players have average regret at most $\varepsilon$ after $T$ rounds of play $x_1, y_1, \ldots, x_T, y_T$, and let $\bar{x}, \bar{y}$ be the averages. Let $\bar{u} = \frac{1}{T}\sum_t x_t^\top A y_t$ be the average payoff actually realized. Row's regret bound says the best fixed row against the column player's history did not beat $\bar u$ by more than $\varepsilon$, and since payoffs are linear, the history's average effect is just $\bar{y}$:

$$
\max_i\, (A \bar{y})_i \le \bar{u} + \varepsilon .
$$

Column's regret bound says the same from the other side:

$$
\min_j\, (\bar{x}^\top A)_j \ge \bar{u} - \varepsilon .
$$

Subtract: $\max_i (A\bar{y})_i - \min_j (\bar{x}^\top A)_j \le 2\varepsilon$. The left side is the `exploitability` in the code above. So $\bar{x}$ guarantees the row player within $2\varepsilon$ of the best that $\bar{y}$ will allow, and as $\varepsilon \to 0$ the averages become an equilibrium. The argument even proves the minimax theorem, since it produces strategies whose guarantees meet. It uses zero-sum structure in an essential way (one number $\bar u$ serves both players). In general-sum games no-regret learning converges to a weaker, correlated notion of equilibrium, not to Nash.

## Extensive-form games

### Game trees

Many games are played in turns, and later movers see what earlier movers did. An **extensive-form game** is a game drawn as a tree: each internal node belongs to the player who moves there, each edge is a move, and each leaf carries a payoff for every player. In this setting a strategy is a complete plan: one chosen move for **every** node where the player might have to act, including nodes the plan itself makes unreachable. That last clause looks pedantic and is the source of everything interesting below.

How programs search such trees when they are far too large to solve from the bottom up (minimax with a depth limit, alpha-beta pruning and iterative deepening) is the subject of [Game tree search](../dsa/game-tree-search).

### Backward induction

When every player sees all previous moves, the tree can be solved from the bottom up. At a node whose children are all leaves, the mover simply picks the leaf they like best. Replace that node by the chosen leaf's payoffs. Now its parent is a node whose children are all (effectively) leaves. Repeat until the root has a value. This procedure is **backward induction**, and it is [dynamic programming](../dsa/dynamic-programming) on the game tree. It visits each node once, so it takes time linear in the size of the tree.

**Entry deterrence.** A firm (the entrant) decides whether to enter a market held by an incumbent. If it stays out, it gets 0 and the incumbent keeps its monopoly profit of 4. If it enters, the incumbent chooses between a price war (fight), which gives the entrant $-1$ and the incumbent 1, and sharing the market (accommodate), which gives each of them 2.

<figure>
<svg viewBox="0 0 340 222" width="340" role="img" aria-label="Game tree for entry deterrence. The entrant chooses Out, ending with payoffs 0 and 4, or Enter. After Enter the incumbent chooses Fight, with payoffs minus 1 and 1, or Accommodate, with payoffs 2 and 2. Backward induction marks Accommodate and then Enter, so both internal nodes are worth 2 and 2.">
<g fill="none" stroke="currentColor">
<path d="M120 34 L50 106" stroke-width="1.2"/>
<path d="M120 34 L210 106" stroke-width="3.5"/>
<path d="M210 114 L150 186" stroke-width="1.2"/>
<path d="M210 114 L280 186" stroke-width="3.5"/>
</g>
<g fill="currentColor">
<circle cx="120" cy="30" r="5"/><circle cx="210" cy="110" r="5"/>
<circle cx="50" cy="110" r="3"/><circle cx="150" cy="190" r="3"/><circle cx="280" cy="190" r="3"/>
</g>
<g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
<text x="110" y="22" text-anchor="end">Entrant</text>
<text x="132" y="26">worth (2, 2)</text>
<text x="222" y="106">Incumbent</text>
<text x="222" y="122">worth (2, 2)</text>
<text x="74" y="66" text-anchor="end">Out</text>
<text x="174" y="64">Enter</text>
<text x="170" y="150" text-anchor="end">Fight</text>
<text x="254" y="150">Accommodate</text>
<text x="50" y="130" text-anchor="middle">(0, 4)</text>
<text x="150" y="210" text-anchor="middle">(−1, 1)</text>
<text x="280" y="210" text-anchor="middle">(2, 2)</text>
</g>
</svg>
<figcaption>Entry deterrence solved by backward induction. Payoffs are (entrant, incumbent). At the bottom node the incumbent prefers 2 to 1, so it accommodates. Knowing that, the entrant compares 2 from entering with 0 from staying out, and enters. Thick edges are the chosen moves.</figcaption>
</figure>

Start at the incumbent's node. Fighting gives it 1 and accommodating gives 2, so once entry has happened it accommodates. The entrant anticipates this: entering is worth 2, staying out 0. It enters. The outcome is (enter, accommodate) with payoffs (2, 2).

### Non-credible threats and subgame perfection

Now write the same game as a table. The incumbent's strategy is a plan for what to do **if** entry happens:

| | Fight if entered | Accommodate if entered |
|---|---|---|
| **Out** | 0, 4 | 0, 4 |
| **Enter** | −1, 1 | 2, 2 |

This table has two pure Nash equilibria. One is (enter, accommodate). The other is (out, fight): if the incumbent's plan is to fight, staying out is the entrant's best response, and if the entrant stays out, the incumbent's plan costs nothing because it is never carried out. The incumbent would like the entrant to believe this, since it earns 4 instead of 2.

But the plan is a **non-credible threat**: a promise to take an action that would hurt the one making it if the moment ever came. Once entry has actually happened, fighting gives the incumbent 1 instead of 2. An entrant who thinks one step ahead knows the threat will not be carried out, and enters.

A **subgame** is the part of a tree that starts at some node and includes everything below it. A **subgame-perfect equilibrium** is a strategy profile that is a Nash equilibrium in every subgame, including the ones that are never reached. Backward induction finds exactly these. (Out, fight) fails the test in the subgame after entry, where "fight" is not a best response to anything. Subgame perfection, introduced by Reinhard Selten, removes equilibria propped up by threats that would not be carried out.

The flip side is the value of **commitment**. If the incumbent could make fighting automatic (a contract, sunk investment in extra capacity, a reputation it must defend in fifty other markets), the threat would become credible and the entrant would stay out. Removing your own options can make you better off in a game, which never happens in single-agent optimization.

```python
def backward_induction(node):
    """Solve a perfect-information game tree. Returns (payoffs at the root, {decision node name: chosen move}).

    A leaf is a tuple of payoffs. A decision node is a dict with "name", "player" (index into the payoffs)
    and "moves" (move name -> child). Ties go to the first listed move. O(number of nodes).
    """
    if isinstance(node, tuple):
        return node, {}
    best_move, best_payoffs, plan = None, None, {}
    for move, child in node["moves"].items():
        payoffs, child_plan = backward_induction(child)
        plan.update(child_plan)
        if best_payoffs is None or payoffs[node["player"]] > best_payoffs[node["player"]]:
            best_move, best_payoffs = move, payoffs
    plan[node["name"]] = best_move
    return best_payoffs, plan


def entry_game(fight_payoffs):
    after_entry = {"name": "incumbent", "player": 1, "moves": {"fight": fight_payoffs, "accommodate": (2, 2)}}
    return {"name": "entrant", "player": 0, "moves": {"out": (0, 4), "enter": after_entry}}


assert backward_induction(entry_game((-1, 1))) == ((2, 2), {"incumbent": "accommodate", "entrant": "enter"})

# The same game as a table: rows out/enter, columns fight/accommodate. Two Nash equilibria, one subgame perfect.
ENTRY_A = np.array([[0, 0], [-1, 2]])
ENTRY_B = np.array([[4, 4], [1, 2]])
assert pure_nash(ENTRY_A, ENTRY_B) == [(0, 0), (1, 1)]

# If fighting paid the incumbent 3, the threat would be credible and entry would be deterred.
assert backward_induction(entry_game((-1, 3))) == ((0, 4), {"incumbent": "fight", "entrant": "out"})


def ultimatum_game(pie, accept_when_indifferent):
    """Proposer offers 0..pie coins; the responder accepts (split as proposed) or rejects (both get 0)."""
    def response(offer):
        moves = {"accept": (pie - offer, offer), "reject": (0, 0)}
        if not accept_when_indifferent:
            moves = dict(reversed(list(moves.items())))
        return {"name": f"responder@{offer}", "player": 1, "moves": moves}
    return {"name": "proposer", "player": 0, "moves": {offer: response(offer) for offer in range(pie + 1)}}


assert backward_induction(ultimatum_game(10, True))[0] == (10, 0)      # offer nothing, and it is accepted
assert backward_induction(ultimatum_game(10, False))[0] == (9, 1)      # or offer the smallest coin
```

The second example is the **ultimatum game**: a proposer offers a split of 10 coins, and the responder either accepts it or rejects it, in which case both get nothing. Backward induction says the responder accepts any positive amount, since something beats nothing, so the proposer offers the minimum. A threat to reject a low offer is not credible for a player who only cares about coins. Real people do not play this way, as the last section describes.

### Minimax search is backward induction

Apply backward induction to a two-player zero-sum tree. One number at each leaf describes both players' payoffs. At the maximizer's nodes the backed-up value is the maximum over children, and at the minimizer's nodes the minimum. That is exactly the **minimax** algorithm for chess-like games, covered with alpha-beta pruning in the [adversarial search section of the CS 6364 guide](../coursework/cs-6364-artificial-intelligence#adversarial-search-games) and in [Minimax and alpha-beta in brief](../reinforcement-learning/model-based-and-search#minimax-and-alpha-beta-in-brief). The "value of a position under perfect play" is the subgame-perfect payoff of the subgame starting there.

It follows that every finite two-player zero-sum game in which both players see everything has a definite value and optimal pure strategies (a result going back to Zermelo in 1913). Chess is, in this sense, already decided as a win for one side or a draw. Nobody knows which, because the tree is far too large to solve, which is why practical programs search to a limited depth and estimate the rest, or sample the tree as [Monte Carlo tree search](../reinforcement-learning/model-based-and-search#monte-carlo-tree-search) does. No randomization is needed in such games: seeing every previous move removes any benefit of being unpredictable.

### Imperfect information and information sets

Poker is different: you do not see the other players' cards. A game has **perfect information** if every player, whenever they move, knows everything that has happened so far, and **imperfect information** otherwise.

Imperfect information is drawn by grouping nodes. An **information set** is a set of a player's decision nodes that the player cannot tell apart when moving. A strategy must choose the same action (or the same mixed action) at every node of an information set, because the player does not know which of them they are at. A simultaneous game is the simplest case: draw player 1 moving first, then put all of player 2's nodes into one information set, since player 2 moves without knowing player 1's choice. Chance events such as a card deal are drawn as moves by a non-strategic player called nature.

Backward induction breaks here. To choose well at an information set you need to know how likely each of its nodes is, which depends on how the opponent played earlier, which depends on what the opponent expects you to do at this very information set. Values no longer flow cleanly from the leaves up. Mixing returns as well: bluffing is a mixed strategy, betting with a weak hand some of the time so that a bet does not reveal a strong one.

**Counterfactual regret minimization** (CFR), introduced by Zinkevich, Johanson, Bowling and Piccione in 2007, is the method behind the strongest poker programs. It runs a regret minimizer, typically regret matching, independently at every information set, and plays the game against itself many times. The regret used at an information set is "counterfactual": it measures how much better each action would have done, weighted by the probability that the opponent and chance would have brought play to that point. The key result is that driving down these local regrets drives down the player's overall regret. By the no-regret argument above, the **average** strategies of the two self-play copies then approach a Nash equilibrium in a two-player zero-sum game. The original paper used it to solve abstractions of limit Texas hold'em with about $10^{12}$ game states. Later systems combined CFR variants with search at play time: Libratus beat top professionals at two-player no-limit hold'em in 2017, and Pluribus (Brown and Sandholm, 2019) did so at the six-player game, computing its baseline strategy by self-play with a Monte Carlo form of CFR. With more than two players the equilibrium guarantee no longer holds, a point the Pluribus authors make themselves, and its strength was established empirically.

## Repeated games

### The shadow of the future

The prisoner's dilemma ends badly because nothing follows it. Most real interactions are not like that: firms meet in the market again next quarter, neighbors remain neighbors, a seller wants repeat customers. A **repeated game** is the same normal-form game (the stage game) played again and again by the same players, each of whom sees the full history and can make their next move depend on it.

Repetition creates a new possibility: rewarding and punishing. "I will cooperate as long as you do" is a strategy that is unavailable in the one-shot game.

It matters whether the end is known. If the prisoner's dilemma is played exactly 100 times and both players know it, backward induction unravels everything. In round 100 nothing follows, so both defect. Then round 99 cannot affect round 100, so both defect there, and so on back to round 1. Cooperation needs a future that is always still open.

The standard model is an indefinitely repeated game with a **discount factor** $\delta$ between 0 and 1: a payoff received $t$ rounds from now is worth $\delta^t$ as much as the same payoff today. There are two readings. Players are impatient, or after each round the game continues with probability $\delta$. A payoff of $c$ every round is then worth

$$
c + \delta c + \delta^2 c + \cdots = \frac{c}{1 - \delta},
$$

the same geometric series that defines the return in a [Markov decision process](../reinforcement-learning/mdps).

### When grim trigger sustains cooperation

Name the prisoner's dilemma payoffs: $T$ (temptation) for defecting on a cooperator, $R$ (reward) for mutual cooperation, $P$ (punishment) for mutual defection and $S$ (sucker) for cooperating with a defector, with $T > R > P > S$. In the table above these are 5, 3, 1 and 0.

**Grim trigger** is the strategy "cooperate until the other player defects once, then defect forever". Suppose both players use it. Is that an equilibrium? Consider a player thinking about defecting.

- Keep cooperating: $R$ every round, worth $\dfrac{R}{1 - \delta}$.
- Defect now: $T$ today, then the opponent defects forever and the best that remains is $P$ per round, worth $T + \dfrac{\delta P}{1 - \delta}$.

Cooperation is at least as good when

$$
\frac{R}{1 - \delta} \ge T + \frac{\delta P}{1 - \delta}
\;\Longleftrightarrow\; R \ge (1 - \delta)\,T + \delta P
\;\Longleftrightarrow\; \delta \ge \frac{T - R}{T - P} .
$$

With 5, 3, 1 this is $\delta \ge 2/4 = 1/2$. Read the fraction as "one-time gain from cheating, $T - R$, relative to the per-round gap between the temptation and the punishment". Cooperation is easier to sustain when the players are patient or likely to meet again (large $\delta$), when the temptation is small, and when the punishment is harsh. Also needed, and assumed here, is that defections are observed. If cheating can be hidden, the threat has nothing to trigger it.

This is a subgame-perfect equilibrium, not a bluff: after a defection, "both defect forever" is itself an equilibrium of the remaining game, so carrying out the punishment is credible. Results known as **folk theorems** generalize this: with patient enough players, a very wide range of outcomes can be sustained as equilibria of a repeated game, cooperation among them. Repetition makes cooperation possible, but it does not single it out, since always defecting remains an equilibrium too.

### Tit-for-tat and a tournament

**Tit-for-tat** cooperates in the first round and afterwards copies whatever the opponent did in the previous round. It punishes a defection once and then forgives. Around 1980 the political scientist Robert Axelrod invited researchers to submit programs for a round-robin tournament of the repeated prisoner's dilemma. Tit-for-tat, submitted by Anatol Rapoport, was the simplest entry and had the highest total score.

The tournament below pits six strategies against each other and against a copy of themselves, 200 rounds per match.

```python
PD_SCORES = {("C", "C"): (3, 3), ("C", "D"): (0, 5), ("D", "C"): (5, 0), ("D", "D"): (1, 1)}


def always_cooperate(mine, theirs):
    return "C"


def always_defect(mine, theirs):
    return "D"


def tit_for_tat(mine, theirs):
    return theirs[-1] if theirs else "C"


def grim_trigger(mine, theirs):
    return "D" if "D" in theirs else "C"


def win_stay_lose_shift(mine, theirs):
    """Repeat the last move after a good outcome (the opponent cooperated), switch after a bad one."""
    if not mine:
        return "C"
    return mine[-1] if theirs[-1] == "C" else ("D" if mine[-1] == "C" else "C")


def make_coin_flipper(seed):
    rng = random.Random(seed)
    return lambda mine, theirs: rng.choice("CD")


def play_match(strategy_1, strategy_2, rounds=200, delta=1.0):
    """Total (optionally discounted) scores of the two strategies over one match."""
    history_1, history_2, score_1, score_2 = [], [], 0.0, 0.0
    for t in range(rounds):
        move_1, move_2 = strategy_1(history_1, history_2), strategy_2(history_2, history_1)
        gain_1, gain_2 = PD_SCORES[move_1, move_2]
        score_1 += delta ** t * gain_1
        score_2 += delta ** t * gain_2
        history_1.append(move_1)
        history_2.append(move_2)
    return score_1, score_2


def round_robin(entrants, rounds=200):
    """Every pair plays once and every entrant plays a copy of itself. Returns totals and head-to-head margins."""
    totals = {name: 0.0 for name in entrants}
    margins = {name: [] for name in entrants}
    for (name_1, make_1), (name_2, make_2) in itertools.combinations_with_replacement(entrants.items(), 2):
        score_1, score_2 = play_match(make_1(), make_2(), rounds)
        totals[name_1] += score_1
        margins[name_1].append(score_1 - score_2)
        if name_1 != name_2:
            totals[name_2] += score_2
            margins[name_2].append(score_2 - score_1)
    return totals, margins


ENTRANTS = {
    "always cooperate": lambda: always_cooperate,
    "always defect": lambda: always_defect,
    "tit-for-tat": lambda: tit_for_tat,
    "grim trigger": lambda: grim_trigger,
    "win-stay lose-shift": lambda: win_stay_lose_shift,
    "coin flipper": lambda: make_coin_flipper(seed=0),
}
pd_totals, pd_margins = round_robin(ENTRANTS)
pd_ranking = sorted(pd_totals, key=pd_totals.get, reverse=True)

# Always-defect never loses a single match, and tit-for-tat never wins one ...
assert min(pd_margins["always defect"]) >= 0
assert max(pd_margins["tit-for-tat"]) <= 0 and min(pd_margins["tit-for-tat"]) >= -5
# ... yet tit-for-tat finishes far ahead of always-defect on total score.
assert pd_totals["tit-for-tat"] > pd_totals["always defect"]
assert pd_ranking.index("tit-for-tat") < pd_ranking.index("always defect")
assert play_match(tit_for_tat, always_defect) == (199.0, 204.0)        # exploited once, then never again
assert play_match(tit_for_tat, tit_for_tat) == (600.0, 600.0)

# The grim trigger condition delta >= (T - R) / (T - P) = 1/2, checked with discounted sums.
for delta, cooperation_holds in [(0.6, True), (0.4, False)]:
    stay = play_match(grim_trigger, grim_trigger, rounds=400, delta=delta)[0]
    cheat = play_match(always_defect, grim_trigger, rounds=400, delta=delta)[0]
    assert np.isclose(stay, 3 / (1 - delta)) and np.isclose(cheat, 5 + delta * 1 / (1 - delta))
    assert (stay >= cheat) == cooperation_holds
```

The asserts state the tournament's real lesson. Always-defect "wins" or ties every individual match and still accumulates a poor total, because the only thing it can get from retaliating opponents is the mutual-defection payoff. Tit-for-tat never outscores the opponent in front of it (it can lose a match by at most one sucker payoff) and collects a high total because it brings out cooperation in others. The repeated prisoner's dilemma is not zero-sum, so beating your opponent and scoring well are different goals.

Which strategy comes first depends on who else is in the pool. Tit-for-tat is not optimal in any absolute sense, and no strategy is: against a pool of unconditional cooperators, always-defect would top the table. What Axelrod's results point to are properties that do well across many pools: start by cooperating, retaliate against defection, forgive, and be simple enough for others to understand.

## Mechanism design and auctions

So far the game was given and the task was to predict play. **Mechanism design** runs the other way: choose the rules so that self-interested players, each doing what is best for themselves, produce the outcome the designer wants. It is sometimes called reverse game theory. The designer's main difficulty is that the information needed to make a good decision (how much is this item worth to you?) is private, and people will misreport it whenever that pays.

A mechanism is **incentive compatible** if every participant's best strategy is to report their private information truthfully. The strongest version, called **dominant-strategy incentive compatible** or **strategyproof**, asks that truth-telling be a dominant strategy: best no matter what anyone else does.

### First-price and second-price auctions

One item is for sale. Bidder $i$ has a private value $v_i$, the most they would be willing to pay, and submits a sealed bid $b_i$. The highest bidder wins. A winner who pays price $c$ gets utility $v_i - c$, and losers get 0.

In a **first-price auction** the winner pays their own bid. Bidding your true value guarantees a utility of zero even when you win, so everyone shades their bid below their value. How much to shade depends on guesses about the others' values and strategies: bid too high and you overpay, too low and you lose an item you wanted. Bidders must model each other, and the price depends on how well they do it.

In a **second-price auction**, also called a **Vickrey auction**, the winner pays the highest **other** bid. Your bid decides whether you win. It does not decide what you pay.

### Truthful bidding is dominant in a second-price auction

**Claim.** In a second-price auction, bidding $b = v$ is a weakly dominant strategy.

**Proof.** Fix what everyone else bids, and let $m$ be the highest of their bids. If you win you pay $m$, whatever you bid. So your bid only chooses between two outcomes: win and get $v - m$, or lose and get 0. (Ignore exact ties, where the two are the same.)

- If $v > m$, winning is worth a positive amount. Bidding $v$ wins. Any other bid either still wins and pays the same $m$, or (if it is below $m$) loses and gets 0, which is worse.
- If $v < m$, winning would cost more than the item is worth. Bidding $v$ loses and gets 0. Any other bid either still loses, or (if it is above $m$) wins and gets $v - m$, a negative amount.

In both cases the truthful bid gives the best available outcome, and this holds for every $m$, so no knowledge of the others is needed. $\blacksquare$

The truthful bid amounts to the instruction "buy the item for me exactly when its price is below my value", and in a second-price auction the price you face, $m$, is set entirely by other people. There is nothing to strategize about. Because everyone bids their value, the item goes to the bidder who values it most, which is the efficient allocation.

### Revenue equivalence

Does the seller lose money by charging only the second-highest bid? Compare both formats with $n$ bidders whose values are independent draws from the uniform distribution on 0 to 1.

Second price: everyone bids their value, and the revenue is the second-highest of $n$ uniform draws, whose expectation is $\frac{n - 1}{n + 1}$.

First price: suppose every other bidder bids the fraction $\beta$ of their value. If you bid $b$, you win when all $n - 1$ others have values below $b / \beta$, which has probability $(b/\beta)^{n-1}$. Your expected utility is $(v - b)(b/\beta)^{n-1}$. Setting the derivative in $b$ to zero gives $(n-1)(v - b) = b$, so

$$
b = \frac{n - 1}{n}\, v ,
$$

which is itself a constant fraction of the value, so $\beta = \frac{n-1}{n}$ is consistent and this is an equilibrium. With two bidders you bid half your value, and with many bidders competition pushes bids toward values. The revenue is $\frac{n-1}{n}$ times the expected highest value $\frac{n}{n+1}$, which is $\frac{n-1}{n+1}$ again.

That is an instance of the **revenue equivalence theorem**: if bidders are risk neutral and their values are independent draws from the same distribution, then any two auction formats that in equilibrium give the item to the bidder with the highest value, and give a bidder with the lowest possible value zero expected utility, raise the same expected revenue. Shading in the first-price auction exactly offsets paying only the second price. The formats still differ in what they demand of bidders: one needs a model of the competition, the other needs only your own value.

```python
def second_price_utility(value, bid, best_other):
    """Utility in a second-price auction against a highest competing bid. Ties are split evenly."""
    if bid > best_other:
        return value - best_other
    return 0.5 * (value - best_other) if bid == best_other else 0.0


GRID = np.linspace(0, 1, 21)
# Truthful bidding is never worse than any other bid, whatever the value and the competition.
assert all(second_price_utility(v, v, m) >= second_price_utility(v, b, m) - 1e-12
           for v in GRID for b in GRID for m in GRID)
# And every other bid is strictly worse in some situation (so truth is the only such strategy on this grid).
assert all(any(second_price_utility(v, v, m) > second_price_utility(v, b, m) + 1e-12 for m in GRID)
           for v in GRID for b in GRID if b != v)

# First price, two bidders, opponent bids half of a uniform value: the best reply is half your own value.
fine_bids = np.linspace(0, 1, 2001)
for v in [0.3, 0.6, 0.9]:
    expected_utility = (v - fine_bids) * np.minimum(1.0, 2 * fine_bids)      # P(opponent's bid is below b) = 2b
    assert abs(fine_bids[np.argmax(expected_utility)] - v / 2) < 1e-3

# Revenue equivalence with 3 bidders: both formats earn (n - 1) / (n + 1) = 0.5 on average.
auction_rng = np.random.default_rng(0)
auction_values = np.sort(auction_rng.uniform(size=(200_000, 3)), axis=1)
second_price_revenue = auction_values[:, -2].mean()                 # winner pays the second-highest value
first_price_revenue = (2 / 3 * auction_values[:, -1]).mean()        # winner pays (n - 1) / n of their own value
assert abs(second_price_revenue - 0.5) < 0.005 and abs(first_price_revenue - 0.5) < 0.005
```

### Ad auctions: generalized second price and VCG

A search results page has several ad slots, and higher slots get more clicks. Advertisers bid a price per click. The **generalized second-price auction** (GSP) sorts advertisers by bid, gives the top slot to the highest bidder, and charges each advertiser, per click, the bid of the advertiser just below. With one slot this is the Vickrey auction. With several it looks like the obvious generalization and is not: truthful bidding is no longer a dominant strategy, as Edelman, Ostrovsky and Schwarz showed in their analysis of search advertising.

A small example makes the reason concrete. Two slots receive 100 and 90 clicks. Three advertisers value a click at 10, 6 and 1. If all bid truthfully, the first advertiser takes the top slot and pays 6 per click, for a profit of $(10 - 6) \cdot 100 = 400$. If it lowers its bid to 5, it takes the second slot and pays 1 per click, for a profit of $(10 - 1) \cdot 90 = 810$. The top slot is not worth its price, so the advertiser shades its bid, and then the others have reason to adjust theirs.

The mechanism that does generalize Vickrey's logic is the **Vickrey-Clarke-Groves mechanism** (VCG): choose the allocation that maximizes total reported value, and charge each participant the harm their presence does to everyone else, meaning the others' total value if this participant were absent minus the others' total value with the participant present. In the example, the first advertiser pushes the second from 100 clicks to 90 (a loss of $6 \cdot 10 = 60$) and the third from 90 clicks to none (a loss of 90), so it pays 150 in total, or 1.5 per click, and keeps 850. Under VCG a participant's payment does not depend on their own report except through the allocation, exactly as in the single-item case, and truthful reporting is a dominant strategy.

```python
def position_auction(bids, clicks, rule):
    """Slots go to the highest bids. Returns {bidder: (clicks won, total payment)} under 'gsp' or 'vcg'."""
    order = sorted(range(len(bids)), key=lambda i: -bids[i])
    slot_clicks = list(clicks) + [0] * (len(bids) - len(clicks) + 1)
    outcome = {}
    for rank, bidder in enumerate(order):
        lower = order[rank + 1:]
        if rule == "gsp":                                   # pay the next bid for every click
            payment = (bids[lower[0]] if lower else 0) * slot_clicks[rank]
        else:                                               # VCG: each bidder below would move up one slot
            payment = sum(bids[j] * (slot_clicks[rank + k] - slot_clicks[rank + k + 1])
                          for k, j in enumerate(lower))
        outcome[bidder] = (slot_clicks[rank], payment)
    return outcome


def advertiser_profit(values, bids, clicks, rule, bidder):
    won, payment = position_auction(bids, clicks, rule)[bidder]
    return values[bidder] * won - payment


AD_VALUES, AD_CLICKS = [10.0, 6.0, 1.0], [100, 90]
assert advertiser_profit(AD_VALUES, AD_VALUES, AD_CLICKS, "gsp", 0) == 400
assert advertiser_profit(AD_VALUES, [5.0, 6.0, 1.0], AD_CLICKS, "gsp", 0) == 810      # shading pays under GSP
assert position_auction(AD_VALUES, AD_CLICKS, "vcg")[0] == (100, 150.0)

# Under VCG no advertiser can gain by misreporting, whatever the others bid (checked on a grid, ties avoided).
other_bids = [0.5, 2.5, 4.5, 6.5, 8.5, 10.5]
lies = np.arange(0.0, 12.0, 0.25)
for me, value in enumerate(AD_VALUES):
    for b1, b2 in itertools.product(other_bids, repeat=2):
        def profit_if_bid(my_bid):
            bids = [b1, b2]
            bids.insert(me, my_bid)
            return advertiser_profit(AD_VALUES, bids, AD_CLICKS, "vcg", me)
        assert all(profit_if_bid(value) >= profit_if_bid(lie) - 1e-9 for lie in lies)
```

Real ad systems rank by more than the bid. The score is the bid multiplied by a predicted click probability and a quality factor, which is why the click model in [the ads case study](../system-design/ml-design-cases#case-2-ads-click-through-rate-prediction) has to output calibrated probabilities: its predictions set both who wins and what they pay.

### Incentive compatibility as a design goal

The idea reaches well beyond auctions. Any system that makes decisions from inputs supplied by interested parties is a mechanism, whether or not anyone designed it as one.

- A marketplace that ranks sellers by average rating invites fake reviews. A ranking that rewards short delivery estimates invites optimistic estimates.
- A [recommender system](../ml/recommender-systems) that rewards clicks teaches creators to write clickbait. The creators are players, the ranking function is the rule of the game, and their best response to "maximize clicks" is not what the designer wanted.
- A classifier used for lending or spam filtering will be probed and gamed by the people it classifies. Features that are cheap to change stop carrying information once they are rewarded.

The design question is always the same: given these rules, what is each participant's best response, and is that the behavior I want? A system that is only good when its users are naive will not stay good.

## Cooperative games, briefly

Everything so far is **non-cooperative** game theory: players choose separately and agreements are worthless unless they are self-enforcing. **Cooperative** game theory starts from the other end. It assumes groups can make binding agreements and asks how the gains should be divided. A cooperative game gives a value $v(S)$ to every coalition $S$ of players, the total that group can secure by working together.

The **Shapley value** is the best-known answer to "what is a fair share?". Imagine the players arriving one at a time in a random order, with each credited the amount by which the coalition's value rises when they join. A player's Shapley value is that marginal contribution averaged over all orderings. For example, if A alone can earn 40, B alone earns nothing, and together they earn 100, then A is credited 40 when arriving first and 100 when arriving second, an average of 70, and B gets $(60 + 0)/2 = 30$. Shapley proved in 1953 that this is the only division rule that always hands out exactly the total, treats interchangeable players equally, gives nothing to a player who never adds anything, and is additive across games.

The formula, the four axioms, and an exact implementation are in [Shapley values from the ground up](../ml/trees-and-ensembles#shapley-values-from-the-ground-up), where the players are a model's features and the payout is its prediction. That is the idea behind SHAP explanations.

## Game theory in machine learning

### A GAN is a two-player zero-sum game

A [GAN](../deep-learning/generative-models#the-minimax-objective) has a generator $G$ and a discriminator $D$ and a single value function $V(D, G)$ that $D$ maximizes and $G$ minimizes. That is a zero-sum game. The equilibrium is known: the generator reproduces the data distribution and the discriminator outputs $1/2$ everywhere. Two things separate it from the matrix games above. The strategies are network weights, a continuous and very high-dimensional space, so no table can be solved. And $V$ is not concave in one player's parameters and convex in the other's, so the minimax theorem does not apply, $\min \max$ need not equal $\max \min$, and the order in which the players are optimized matters.

In practice both players take gradient steps, and the trouble with that shows up in the smallest possible example.

### Why gradient descent-ascent cycles

Take the **bilinear game**

$$
\min_x \max_y\; f(x, y) = x y ,
$$

with $x$ and $y$ real numbers. The only equilibrium is $(0, 0)$: if $x = 0$, the maximizer cannot gain by moving $y$, and the same is true the other way round. This is matching pennies with continuous strategies.

**Simultaneous gradient descent-ascent** (GDA) has both players step along their own gradient at once. Since $\partial f / \partial x = y$ and $\partial f / \partial y = x$,

$$
x_{t+1} = x_t - \eta\, y_t, \qquad y_{t+1} = y_t + \eta\, x_t .
$$

Compute the squared distance from the equilibrium after one step:

$$
x_{t+1}^2 + y_{t+1}^2 = (x_t - \eta y_t)^2 + (y_t + \eta x_t)^2 = (1 + \eta^2)\,(x_t^2 + y_t^2) .
$$

The cross terms cancel, and the distance **grows** by the factor $\sqrt{1 + \eta^2}$ every step, for every step size. The update direction $(-y, x)$ is perpendicular to the position $(x, y)$: each player's gradient pushes the pair sideways around the equilibrium and never toward it. In continuous time the path is a perfect circle, and with a finite step each sideways move lands slightly farther out, so the iterates spiral away.

Compare this with [gradient descent](./optimization) on a single function, where a small enough step always makes progress downhill. The vector field of a game is not the gradient of any one function. It can have rotation in it, and rotation is something no single loss surface has.

<figure>
<svg viewBox="0 0 340 196" width="340" role="img" aria-label="Two trajectories on the bilinear game min over x, max over y of x times y. Left: simultaneous gradient descent-ascent spirals outward, away from the equilibrium at the origin. Right: the extragradient method spirals inward to the equilibrium.">
<g fill="none" stroke="currentColor">
<path d="M10 90 L160 90 M85 15 L85 165 M180 90 L330 90 M255 15 L255 165" stroke-width="1" opacity="0.35"/>
<polyline stroke-width="1.6" points="106.0,90.0 106.0,85.8 105.2,81.6 103.5,77.6 101.0,73.9 97.8,70.7 93.9,68.1 89.5,66.3 84.8,65.4 79.9,65.5 75.0,66.5 70.3,68.5 66.0,71.4 62.3,75.3 59.3,79.8 57.3,84.9 56.3,90.5 56.4,96.2 57.6,102.0 60.0,107.4 63.5,112.4 68.0,116.7 73.3,120.1 79.3,122.5 85.8,123.6 92.6,123.4 99.3,121.9 105.6,119.1 111.5,115.0 116.4,109.7 120.4,103.4 123.1,96.3 124.3,88.7 124.0,80.8 122.2,73.0 118.8,65.6 113.9,58.8 107.7,53.0 100.3,48.5 92.0,45.4 83.1,44.0 73.9,44.4 64.8,46.6 56.1,50.7 48.2,56.5 41.5,63.8 36.3,72.5 32.8,82.3 31.2,92.7 31.8,103.5 34.5,114.1 39.3,124.2 46.1,133.3 54.8,141.1 65.0,147.2 76.5,151.2 88.7,152.9 101.3,152.1 113.7,148.9 125.5,143.1 136.1,135.0"/>
<polyline stroke-width="1.6" points="325.0,90.0 322.2,76.0 316.7,63.1 308.9,51.9 299.1,42.6 287.8,35.7 275.7,31.3 263.1,29.5 250.7,30.3 238.9,33.6 228.3,39.0 219.1,46.4 211.9,55.3 206.7,65.4 203.7,76.0 202.9,86.8 204.4,97.4 207.9,107.2 213.2,116.0 220.1,123.3 228.1,128.9 237.0,132.8 246.2,134.7 255.5,134.6 264.4,132.7 272.6,129.1 279.7,124.1 285.5,117.7 289.9,110.5 292.6,102.7 293.6,94.7 293.0,86.8 290.9,79.3 287.3,72.6 282.5,66.8 276.8,62.2 270.4,59.0 263.5,57.2 256.6,56.8 249.9,57.8 243.7,60.1 238.1,63.5 233.5,68.0 230.0,73.1 227.6,78.8 226.5,84.8 226.6,90.7 227.8,96.3 230.2,101.5 233.5,106.0 237.5,109.7 242.2,112.4 247.2,114.0 252.3,114.7 257.3,114.2 262.1,112.8 266.3,110.4 270.0,107.4 272.9,103.7 274.9,99.6 276.0,95.2"/>
<circle cx="106" cy="90" r="4" stroke-width="1.5"/><circle cx="325" cy="90" r="4" stroke-width="1.5"/>
</g>
<g fill="currentColor">
<circle cx="85" cy="90" r="3"/><circle cx="255" cy="90" r="3"/>
<circle cx="136.1" cy="135" r="2.5"/><circle cx="276" cy="95.2" r="2.5"/>
</g>
<g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
<text x="154" y="84">x</text><text x="93" y="22">y</text><text x="322" y="108">x</text><text x="263" y="22">y</text>
<text x="85" y="186">descent-ascent: spirals out</text>
<text x="255" y="186">extragradient: spirals in</text>
</g>
</svg>
<figcaption>Sixty steps on min over x, max over y of xy with step size 0.2. The open circle is the start and the dot at the center is the equilibrium. Simultaneous gradient descent-ascent (left) moves around the equilibrium and drifts outward. Extragradient (right) uses the gradient from a look-ahead point, which tilts every step inward.</figcaption>
</figure>

### A fix: look ahead before stepping

The **extragradient method** (Korpelevich, 1976) takes a trial step, measures the gradient at the point the trial step reaches, and then applies **that** gradient from the original point:

$$
\begin{aligned}
x_{t+1/2} &= x_t - \eta\, y_t, & y_{t+1/2} &= y_t + \eta\, x_t \\
x_{t+1} &= x_t - \eta\, y_{t+1/2}, & y_{t+1} &= y_t + \eta\, x_{t+1/2}
\end{aligned}
$$

Substituting, $x_{t+1} = (1 - \eta^2)x_t - \eta y_t$ and $y_{t+1} = (1 - \eta^2) y_t + \eta x_t$, and the squared distance is multiplied by $(1 - \eta^2)^2 + \eta^2 = 1 - \eta^2 + \eta^4$, which is below 1 for any $0 < \eta < 1$. The look-ahead gradient has a small component pointing back toward the center, and that is enough to turn the outward spiral into an inward one. Each player is in effect responding to where the opponent is about to be instead of where the opponent is.

**Optimistic gradient descent-ascent** gets a similar effect with one gradient evaluation per step by using the previous gradient as a prediction of the next: $x_{t+1} = x_t - 2\eta\, y_t + \eta\, y_{t-1}$, and likewise for $y$. Daskalakis and coauthors (2017) showed that this optimistic update converges in its last iterate on bilinear zero-sum games, where plain gradient dynamics cycle, and applied it to GAN training.

```python
def gda_bilinear(x, y, eta, steps):
    """Simultaneous gradient descent (on x) and ascent (on y) for f(x, y) = x * y."""
    for _ in range(steps):
        x, y = x - eta * y, y + eta * x
    return x, y


def extragradient_bilinear(x, y, eta, steps):
    for _ in range(steps):
        x_half, y_half = x - eta * y, y + eta * x            # trial step
        x, y = x - eta * y_half, y + eta * x_half            # real step, using the trial point's gradient
    return x, y


def optimistic_gda_bilinear(x, y, eta, steps):
    prev_x, prev_y = x, y
    for _ in range(steps):
        x, y, prev_x, prev_y = x - 2 * eta * y + eta * prev_y, y + 2 * eta * x - eta * prev_x, x, y
    return x, y


def gda_average_bilinear(x, y, eta, steps):
    """The plain mean of the GDA iterates over the run."""
    xs, ys = [], []
    for _ in range(steps):
        xs.append(x); ys.append(y)
        x, y = x - eta * y, y + eta * x
    return float(np.mean(xs)), float(np.mean(ys))


bil_eta, bil_steps = 0.2, 60
assert np.isclose(np.hypot(*gda_bilinear(0.3, 0.0, bil_eta, bil_steps)),
                  0.3 * (1 + bil_eta ** 2) ** (bil_steps / 2))                     # grows every step
assert np.isclose(np.hypot(*extragradient_bilinear(1.0, 0.0, bil_eta, bil_steps)),
                  (1 - bil_eta ** 2 + bil_eta ** 4) ** (bil_steps / 2))            # shrinks every step
assert np.hypot(*gda_bilinear(0.3, 0.0, bil_eta, 2000)) > 1e16                      # diverges
assert np.hypot(*extragradient_bilinear(1.0, 0.0, bil_eta, 2000)) < 1e-12           # converges
assert np.hypot(*optimistic_gda_bilinear(1.0, 0.0, bil_eta, 2000)) < 1e-12          # converges
# With a tiny step the orbit is almost a circle, and its time average sits near the equilibrium.
assert np.hypot(*gda_average_bilinear(1.0, 0.0, 0.001, 6283)) < 0.01
```

The last assert connects this to the learning dynamics of the zero-sum section: the orbit never arrives, but its average over a full turn is the equilibrium. For matrix games the average was good enough. For a neural network it is not, because averaging the weights of networks from different points of a cycle does not give a network that plays the average strategy. That is why last-iterate convergence matters in deep learning and why methods like these, along with the practical remedies in [Why GANs are hard to train](../deep-learning/generative-models#why-gans-are-hard-to-train), exist.

### Self-play and fictitious play

A system that learns a game by playing against itself, as [AlphaZero](../reinforcement-learning/model-based-and-search#alphago-to-alphazero) does, is running a learning dynamic of the kind studied above, with a neural network in place of the table. The game-theoretic view explains both why it works and how it can fail.

Plain self-play trains against the **latest** version of the agent. That is a best-response dynamic, and in a game with rock-paper-scissors structure it can chase its own tail: strategy A is beaten by B, which is beaten by C, which loses to A, and the agent may forget how to beat old versions of itself. Fictitious play suggests the remedy: respond to the **average** of past opponents, not the last one. Practical systems do versions of this by keeping a pool of earlier checkpoints and sampling opponents from it, or by training a whole population against a mixture of its members.

In two-player zero-sum games with perfect information, such as Go and chess, a pure optimal strategy exists and cycling is much less of a problem, which is part of why plain self-play was enough there. In imperfect-information games the target is a mixed strategy, the average is what converges, and algorithms such as CFR track the average explicitly.

Why is an equilibrium the right target at all? In a two-player zero-sum game the maximin strategy has a guarantee no other strategy has: it gets at least the value of the game against **any** opponent, including one who knows it exactly. It is unexploitable. It does not make the most of a weak opponent's mistakes, which is a different goal and requires modeling that opponent.

### Adversarial examples and robust optimization

An **adversarial example** is an input changed by a small, deliberately chosen perturbation that makes a model's prediction wrong. Training a model to resist them is a min-max problem (Madry and coauthors, 2017):

$$
\min_\theta\; \mathbb{E}_{(x, y)}\Big[\max_{\lVert \delta \rVert \le \epsilon} L(\theta;\, x + \delta,\, y)\Big] .
$$

The model chooses weights $\theta$, and then an adversary, seeing the weights, picks the worst allowed perturbation $\delta$ for every input. **Adversarial training** approximates the inner maximization with a few steps of gradient ascent on the input and takes the outer gradient step at the perturbed point.

This is a sequential game: the defender commits and the attacker replies. It is deliberately a worst-case formulation, the security-level reasoning of the zero-sum section applied to a loss, and it has the usual price of caution, which is some lost accuracy on unperturbed inputs.

For a linear classifier the inner maximization has a closed form, which shows what robustness costs. With score $w^\top x + b$ and label $y \in \{-1, +1\}$, the margin is $y(w^\top x + b)$. An adversary who can move each coordinate by at most $\epsilon$ sets $\delta_k = -\epsilon\, y \operatorname{sign}(w_k)$, and the margin drops by exactly $\epsilon \lVert w \rVert_1$. Robust training of a linear model is therefore ordinary training with every margin reduced by $\epsilon \lVert w \rVert_1$, which pushes the weights' L1 norm down much as a regularizer would: a game solved in advance turns back into a single-player problem.

```python
def worst_case_margin(w, b, x, y, eps):
    """Smallest margin an adversary can force with a perturbation of at most eps per coordinate."""
    return y * (w @ x + b) - eps * np.abs(w).sum()


adv_rng = np.random.default_rng(1)
adv_w, adv_x, adv_b, adv_y, adv_eps = adv_rng.normal(size=4), adv_rng.normal(size=4), 0.3, 1, 0.1
corner_margins = [adv_y * (adv_w @ (adv_x + adv_eps * np.array(signs)) + adv_b)
                  for signs in itertools.product([-1, 1], repeat=4)]            # a linear function is minimized at a corner
assert np.isclose(min(corner_margins), worst_case_margin(adv_w, adv_b, adv_x, adv_y, adv_eps))
```

The attacks (FGSM, PGD) and the defenses are worked through in [Robustness and uncertainty](../ml/robustness-and-uncertainty#adversarial-examples).

### Multi-agent reinforcement learning and equilibrium selection

In multi-agent RL each agent's environment contains the other learning agents. From any one agent's point of view the environment is **non-stationary**: the transition and reward statistics it is trying to learn change as the others update, so the convergence arguments for single-agent methods such as [Q-learning](../reinforcement-learning/td-and-q-learning) no longer apply directly. The situation is the regress from the start of this chapter, with learners in place of reasoners.

Zero-sum settings have a clear target, the minimax strategy. Cooperative and mixed-motive settings have the problem of many equilibria. In a stag hunt, independent learners that start out uncertain about each other tend to end up hunting hares, because hunting stag only pays if the partner does it at least 75% of the time, and early exploration makes partners unreliable. They reach an equilibrium, but the worse one. A team trained together can also settle on arbitrary conventions that work only with the partners it trained with, which is the coordination game again. Which equilibrium a learning process reaches depends on initialization, exploration and reward shaping, none of which the equilibrium concept itself mentions.

The training methods are in [Continuous control and multi-agent RL](../reinforcement-learning/continuous-control-and-multi-agent#centralized-training-decentralized-execution).

### Incentives between AI agents and tools

When language-model agents call tools, delegate to other agents and transact with other parties' agents, the system becomes a game whether or not anyone wrote down the payoffs. Each component optimizes something, and the question from mechanism design applies: given the rules, what behavior is rewarded? An orchestrator that accepts a worker's own report of success rewards reporting success, which is not the same as succeeding. A tool whose description is written by a third party who benefits from being called is in an auction for the agent's attention, and will describe itself accordingly. A purchasing agent negotiating with a seller's agent is in a bargaining game where revealing its budget is a mistake. Text from an untrusted source that tries to redirect an agent is a move by an adversary, and defending against it is security-level thinking. The practical consequences are the ones in [Multi-agent setups](../agents/planning-memory-multi-agent#multi-agent-setups) and [Agent evaluation and safety](../agents/evaluation-and-safety): verify outcomes instead of trusting self-reports, make the cheap action and the desired action the same, and assume that any party with different interests will respond to the incentives you actually created.

## Limits of the theory

**Common knowledge of rationality is a strong assumption.** In the "guess two-thirds of the average" game, each player names a number from 0 to 100, and whoever is closest to two-thirds of the average wins. Iterated elimination removes everything above 67, then everything above 44, and so on down to the unique equilibrium, 0. In practice the winning number is well above zero, because most people do only a step or two of this reasoning, and the best guess depends on how many steps you think others will take. The equilibrium is the right answer only among players who all expect each other to reach it.

**Multiple equilibria.** Nash's theorem guarantees at least one equilibrium, and coordination games, repeated games and many others have a great many. The theory then narrows the possibilities without choosing among them. Refinements such as subgame perfection and risk dominance help in specific cases, and often the real answer lies outside the model, in history and convention.

**Bounded rationality.** Finding an equilibrium can be computationally hard, as noted for general-sum games. Chess has an optimal strategy that nobody can compute. A prediction that players will do something they cannot calculate deserves suspicion, and real behavior is often better described by learning rules and rules of thumb than by equilibrium.

**What experiments show.** The ultimatum game, first run as an experiment by Güth, Schmittberger and Schwarze in 1982, is the standard example. Backward induction with money-maximizing players predicts a minimal offer, accepted. In experiments, proposers typically offer something like 40% of the total, and offers below roughly 30% are often rejected, with the responder giving up real money to punish an offer seen as unfair. Results vary across societies and with the size of the stakes.

This is best read as a finding about payoffs, not as a refutation of the mathematics. A responder who values fairness, or who dislikes being taken advantage of, is not maximizing coins, and once the payoffs include that, rejecting a low offer is rational and offering 40% is a sensible best response to it. Game theory tells you what follows from the payoffs and beliefs you assume. Getting those right is an empirical job, and it is where most misapplications go wrong.

## Common traps

- **Reading "equilibrium" as "good outcome".** An equilibrium is stable against one-player deviations. It can be the worst outcome for everyone, as in the prisoner's dilemma.
- **Choosing your mix to suit your own payoffs.** In a mixed equilibrium your probabilities are set by the opponent's payoffs, so that the opponent is indifferent. Improving one of your own options can lower how often you use it.
- **Forgetting that a strategy in a tree is a complete plan.** It specifies a move at nodes that will never be reached. Those off-path choices are exactly what distinguish a credible threat from an empty one.
- **Treating every Nash equilibrium of a sequential game as believable.** Check subgame perfection. An equilibrium that relies on a player doing something against their own interest later is not a prediction.
- **Applying zero-sum reasoning to games that are not zero-sum.** Maximin play, interchangeable equilibria and a unique value are special to two-player zero-sum games. In a repeated prisoner's dilemma, trying to beat the opponent is a way to score badly.
- **Expecting the last iterate of a learning dynamic to converge.** Fictitious play, multiplicative weights and regret matching converge in their time averages in zero-sum games. The strategies actually played can cycle forever.
- **Running plain gradient descent-ascent on a min-max problem and trusting it.** On the bilinear game it diverges for every step size. Rotation around the solution is normal in games and absent in ordinary minimization.
- **Assuming a second-price rule is automatically truthful.** With one item it is. The generalized second-price auction for several slots is not; VCG is.
- **Using backward induction when the horizon is not known.** A finitely repeated prisoner's dilemma with a known last round unravels to constant defection. Cooperation needs an open-ended future and a large enough discount factor.
- **Designing a metric and forgetting that people will respond to it.** Whatever a ranking, an auction or a reward function pays for, participants will supply, including by means you did not intend.
- **Assuming payoffs are money.** If players care about fairness, reputation or risk, the payoffs in the model must say so, or the model will predict behavior nobody shows.

## Explain it simply

Picking the fastest checkout line is not a game: the lines do not care what you do. Choosing which way to dodge when you meet someone head-on in a corridor is a game. What is best for you depends on what they do, what is best for them depends on what you do, and each of you knows it. Game theory is the study of choices like that.

The main idea is a resting point. Imagine everyone has made a choice, the choices are revealed, and each person asks "knowing what the others did, do I wish I had done something else?". If nobody does, that set of choices is a Nash equilibrium. It is a point of no regrets, and people who think things through tend to end up at one because anything else leaves someone wanting to change.

A resting point is not necessarily a good place. Two shops next to each other can each gain customers by cutting prices, so each does, and both end up earning less than if neither had. Each shop is doing the sensible thing, and the result is bad for both. This is the prisoner's dilemma, and the way out is to change the situation, for instance by making it something that happens every week, so that cutting prices today is answered by a price war tomorrow.

Sometimes the only resting point involves flipping coins. In rock-paper-scissors any pattern can be beaten, so the stable way to play is to be random. Poker bluffs and penalty kicks work the same way.

And sometimes you get to write the rules. In an auction where the winner pays the second-highest bid, the best thing you can do is bid exactly what the item is worth to you, since your bid only decides whether you win and never what you pay. Rules like that make honesty the smart move. Good platforms, markets and reward systems are built so that what is best for each participant is also what the designer wanted.

## Practice questions

1. State the definition of a Nash equilibrium. In the prisoner's dilemma both players prefer (cooperate, cooperate) to (defect, defect). Why is the first not an equilibrium and the second one?
2. The game of chicken: each driver swerves or goes straight. Payoffs (row, column) are (0, 0) if both swerve, (−1, 1) if row swerves and column goes straight, (1, −1) in the opposite case, and (−10, −10) if both go straight. Find all pure Nash equilibria and the mixed one.
3. Why can a strictly dominated strategy never have positive probability in any Nash equilibrium, pure or mixed?
4. Solve the zero-sum game with row payoffs $\begin{pmatrix} 2 & -1 \\ -1 & 1 \end{pmatrix}$: find both players' equilibrium mixes and the value.
5. In the penalty kick, suppose the kicker trains until a right-side kick scores with probability 0.4 instead of 0.2 when the keeper guesses right. Recompute the equilibrium. Does the kicker shoot right more or less often, and what happens to the overall scoring rate?
6. State the minimax theorem. Why does it fail if both players are restricted to pure strategies, and why does revealing your mixed strategy in advance not hurt you?
7. Two multiplicative-weights learners play biased rock-paper-scissors against each other. What converges to the equilibrium and what does not? Give the one-line reason the averages are close to equilibrium when both players have small regret.
8. In the entry game, suppose fighting gives the incumbent 3 instead of 1. What is the subgame-perfect outcome? In the original game, explain why (out, fight) is a Nash equilibrium but not subgame perfect.
9. A prisoner's dilemma has $T = 4$, $R = 3$, $P = 1$, $S = 0$. For which discount factors is grim trigger against grim trigger an equilibrium? Why does cooperation collapse if both players know the game lasts exactly 10 rounds?
10. In a second-price auction your value is 10 and the highest other bid is $m$. Compare bidding 12, 10 and 6 when $m = 7$ and when $m = 11$. What does this show?
11. Simultaneous gradient descent-ascent runs on $\min_x \max_y xy$ with step size 0.1 from $(1, 0)$. How far from the origin is it after 100 steps? What would the extragradient method's distance be?
12. Players A and B can earn 10 and 20 alone, and 60 together. Compute their Shapley values and check that they add up to 60.

::: details Answers
1. A profile where each player's strategy is a best response to the others', so nobody gains by deviating alone. At (cooperate, cooperate) either player can switch to defect and get 5 instead of 3, so it is not stable. At (defect, defect) switching to cooperate lowers a player's payoff from 1 to 0, so neither moves. Equilibrium tests one-player deviations only, and the joint move to cooperation takes two.
2. Pure: (swerve, straight) and (straight, swerve). In each, the swerving player would get −10 by going straight, and the other would drop from 1 to 0 by swerving. Mixed: let the opponent swerve with probability $p$. Swerving earns $-(1 - p)$ and going straight earns $p - 10(1 - p)$. Equal when $p - 1 = 11p - 10$, so $p = 0.9$, and by symmetry both swerve with probability 0.9. Each player's expected payoff is $-0.1$, and they crash 1% of the time.
3. If $s$ strictly dominates $t$, then against any mix of the opponents, $s$ has a strictly higher expected payoff than $t$ (an average of strict inequalities). Moving the probability placed on $t$ over to $s$ would strictly raise the player's payoff, so a profile that uses $t$ is not a best response.
4. The denominator is $2 + 1 + 1 + 1 = 5$. Row plays the first row with probability $p$ where $2p - (1 - p) = -p + (1 - p)$, so $p = 2/5$. Column plays the first column with $q$ where $2q - (1 - q) = -q + (1 - q)$, so $q = 2/5$. The value is $2 \cdot \frac{2}{5} - \frac{3}{5} = \frac{1}{5}$.
5. Kicker indifferent: $0.9 - 0.4q = 0.4 + 0.4q$, so $q = 0.625$. Keeper indifferent: $0.8 - 0.3p = 0.4 + 0.5p$, so $p = 0.5$. The kicker now shoots right 50% of the time, up from 40%, and the keeper dives right more often (37.5% instead of 30%). The scoring rate rises from 0.62 to $0.8 - 0.3 \cdot 0.5 = 0.65$.
6. In a finite two-player zero-sum game with mixed strategies, $\max_x \min_y x^\top A y = \min_y \max_x x^\top A y$. With pure strategies only, the player who commits first can be countered exactly (matching pennies: −1 against +1). A mixed strategy can be announced because the opponent learns the probabilities but not the realized draw, and the maximin mix guarantees the value against every reply.
7. The time-averaged strategies converge to $(1/4, 1/2, 1/4)$. The strategies played each round keep cycling. Reason: row's small regret gives $\max_i (A\bar y)_i \le \bar u + \varepsilon$ and column's gives $\min_j (\bar x^\top A)_j \ge \bar u - \varepsilon$, so the exploitability of $(\bar x, \bar y)$ is at most $2\varepsilon$.
8. With 3 for fighting, the incumbent really would fight (3 beats 2), so the entrant compares −1 with 0 and stays out: outcome (out), payoffs (0, 4). In the original game, (out, fight) is Nash because neither can gain by deviating alone: the entrant would get −1 by entering against "fight", and the incumbent's plan is never executed so it costs nothing. It is not subgame perfect because in the subgame after entry, fighting (1) is not a best response; accommodating (2) is.
9. $\delta \ge (T - R)/(T - P) = 1/3$. With a known last round, both defect in round 10 since nothing follows. Then round 9 cannot influence round 10, so both defect there too, and the argument repeats back to round 1.
10. With $m = 7$: bidding 12 or 10 wins and pays 7, utility 3. Bidding 6 loses, utility 0. With $m = 11$: bidding 10 or 6 loses, utility 0. Bidding 12 wins and pays 11, utility −1. Underbidding can only lose auctions you wanted to win, overbidding can only win auctions at a price above your value, and the truthful bid is never worse than either.
11. The distance is multiplied by $\sqrt{1 + 0.01}$ each step, so after 100 steps it is $1.01^{50} \approx 1.645$. Extragradient multiplies it by $\sqrt{1 - 0.01 + 0.0001}$ each step, giving $0.9901^{50} \approx 0.608$.
12. A first: A adds 10, then B adds 50. B first: B adds 20, then A adds 40. A's value is $(10 + 40)/2 = 25$ and B's is $(50 + 20)/2 = 35$. They sum to 60.
:::

```python
def test_practice_answers():
    # Q2: chicken. Index 0 = swerve, 1 = straight.
    chicken_a = np.array([[0, -1], [1, -10]])
    chicken_b = chicken_a.T
    assert pure_nash(chicken_a, chicken_b) == [(0, 1), (1, 0)]
    p, q = mixed_nash_2x2(chicken_a, chicken_b)
    assert np.allclose([p, q], [0.9, 0.9]) and is_nash(chicken_a, chicken_b, mix2(p), mix2(q))
    assert np.isclose(mix2(p) @ chicken_a @ mix2(q), -0.1)
    # Q4: a 2x2 zero-sum game.
    x, y, value = solve_zero_sum(np.array([[2.0, -1.0], [-1.0, 1.0]]))
    assert np.allclose(x, [0.4, 0.6]) and np.allclose(y, [0.4, 0.6]) and np.isclose(value, 0.2)
    # Q5: a better right foot.
    better = np.array([[0.5, 0.9], [0.8, 0.4]])
    p, q = mixed_nash_2x2(better, -better)
    assert np.allclose([p, q], [0.5, 0.625]) and np.isclose(mix2(p) @ better @ mix2(q), 0.65)
    # Q9: grim trigger with T = 4 needs delta >= 1/3.
    for delta in [0.3, 0.4]:
        assert (3 / (1 - delta) >= 4 + delta / (1 - delta)) == (delta >= 1 / 3)
    # Q10: second-price comparisons.
    assert [second_price_utility(10, b, 7) for b in (12, 10, 6)] == [3, 3, 0]
    assert [second_price_utility(10, b, 11) for b in (12, 10, 6)] == [-1, 0, 0]
    # Q11: growth and decay on the bilinear game.
    assert np.isclose(np.hypot(*gda_bilinear(1.0, 0.0, 0.1, 100)), 1.01 ** 50)
    assert np.isclose(np.hypot(*extragradient_bilinear(1.0, 0.0, 0.1, 100)), 0.9901 ** 50)
    # Stag hunt: stag is a best response only if the partner hunts stag with probability at least 3/4.
    for belief in [0.7, 0.8]:
        payoffs = STAG_A @ mix2(belief)
        assert (payoffs[0] >= payoffs[1]) == (belief >= 0.75)
```

## Further reading

- Martin J. Osborne and Ariel Rubinstein, [*A Course in Game Theory*](https://www.economics.utoronto.ca/osborne/cgt), MIT Press. The authors make the full text available electronically from this page. A rigorous graduate text covering strategic, extensive, repeated and coalitional games.
- Yoav Shoham and Kevin Leyton-Brown, [*Multiagent Systems: Algorithmic, Game-Theoretic, and Logical Foundations*](https://masfoundations.org/), Cambridge University Press, 2009. Free to read on screen from the book's site. Written for computer scientists, with chapters on computing equilibria, learning in games, mechanism design and auctions.
- Martin Zinkevich, Michael Johanson, Michael Bowling and Carmelo Piccione, ["Regret Minimization in Games with Incomplete Information"](https://proceedings.neurips.cc/paper/2007/hash/08d98638c6fcd194a4b1e6992063e944-Abstract.html), NeurIPS 2007. The paper that introduced counterfactual regret minimization.
- Noam Brown and Tuomas Sandholm, ["Superhuman AI for multiplayer poker"](https://par.nsf.gov/biblio/10119653), *Science*, 2019 (public-access copy). Pluribus: self-play with Monte Carlo CFR plus search at play time, and a frank discussion of what equilibrium does and does not mean with more than two players.
- Benjamin Edelman, Michael Ostrovsky and Michael Schwarz, ["Internet Advertising and the Generalized Second Price Auction"](https://www.nber.org/papers/w11765), NBER working paper, 2005 (published in *American Economic Review*, 2007). Why GSP is not truthful and how it relates to VCG.
- Constantinos Daskalakis, Andrew Ilyas, Vasilis Syrgkanis and Haoyang Zeng, ["Training GANs with Optimism"](https://arxiv.org/abs/1711.00141), 2017. Cycling of gradient dynamics in bilinear games and last-iterate convergence of the optimistic update.
- Aleksander Madry, Aleksandar Makelov, Ludwig Schmidt, Dimitris Tsipras and Adrian Vladu, ["Towards Deep Learning Models Resistant to Adversarial Attacks"](https://arxiv.org/pdf/1706.06083), 2017. Adversarial robustness as a min-max problem.
- Wikipedia, ["Ultimatum game"](https://en.wikipedia.org/wiki/Ultimatum_game) (CC BY-SA). A summary of the experimental literature, including the meta-analysis of offers and the cross-cultural studies.
