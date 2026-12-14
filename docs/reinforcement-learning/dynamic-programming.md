---
title: "Dynamic programming: policy and value iteration"
description: "Solving a known MDP exactly: policy evaluation, the policy improvement theorem, policy iteration, value iteration, why they converge, and a runnable gridworld."
---

# Dynamic programming: policy and value iteration

In reinforcement learning, **dynamic programming** means computing the best policy exactly when the environment's transition probabilities and rewards are known. **Policy iteration** alternates evaluating and improving a policy; **value iteration** repeatedly applies the Bellman optimality update.

## Where this fits

[Markov decision processes](./mdps) defined the problem and ended with two sets of equations. The Bellman expectation equation gives the value of a fixed policy. The Bellman optimality equation characterizes the best possible values. This chapter turns those equations into algorithms, under one strong assumption: **the model is known**. We have the transition probabilities $P$ and rewards $R$ as tables and can compute with them directly.

That assumption rarely holds in practice, so why study this? Because every method later in this part is an approximation of what happens here. [Temporal-difference learning and Q-learning](./td-and-q-learning) performs the same updates using samples in place of the model. [Actor-critic methods and PPO](./actor-critic-and-ppo) alternates evaluation and improvement with neural networks. If the exact version is clear, the approximate versions read as variations on it.

The name is shared with [Dynamic programming](../dsa/dynamic-programming) in algorithms for a reason. Both solve a problem by combining stored solutions to subproblems. Here the subproblems are "the value of each successor state", and the Bellman equation is the recurrence.

## The test problem: a gridworld

A 4 by 4 grid. The agent starts anywhere and moves up, right, down or left.

```text
. . . .
. # . X
. . . .
. . . G
```

- `G` is the goal: entering it gives +1 and ends the episode.
- `X` is a pit: entering it gives -1 and ends the episode.
- `#` is a wall. Moving into a wall or off the grid leaves the agent where it is.
- Every move costs 0.04, so shorter paths are better.
- The floor is slippery. The agent moves in the intended direction with probability 0.8 and slips to each side with probability 0.1.

The slipperiness is what makes this more than a shortest-path problem. Walking beside the pit risks slipping into it, so the best route may be the longer one.

```python
import numpy as np

ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]          # up, right, down, left
ARROWS = "^>v<"
LAYOUT = ["....",
          ".#.X",
          "....",
          "...G"]


def make_gridworld(layout, step_reward=-0.04, slip=0.1):
    """Build P[s, a, s'] and R[s, a] from a text layout. States are numbered row by row."""
    rows, cols = len(layout), len(layout[0])
    n = rows * cols
    P, R = np.zeros((n, 4, n)), np.zeros((n, 4))
    for r in range(rows):
        for c in range(cols):
            s = r * cols + c
            if layout[r][c] in "GX#":
                P[s, :, s] = 1.0                     # terminal (or wall): absorbing, zero reward
                continue
            for a in range(4):
                for direction, prob in ((a, 1 - 2 * slip), ((a - 1) % 4, slip), ((a + 1) % 4, slip)):
                    dr, dc = ACTIONS[direction]
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < rows and 0 <= nc < cols) or layout[nr][nc] == "#":
                        nr, nc = r, c                # bumped: stay put
                    P[s, a, nr * cols + nc] += prob
                    R[s, a] += prob * (step_reward + {"G": 1.0, "X": -1.0}.get(layout[nr][nc], 0.0))
    return P, R


P, R = make_gridworld(LAYOUT)
GAMMA = 0.95
FREE = np.array([ch == "." for row in LAYOUT for ch in row])    # the cells where a decision is made

assert P.shape == (16, 4, 16) and np.allclose(P.sum(axis=2), 1.0)
```

Terminal states are modeled as **absorbing**: they loop to themselves forever with zero reward, so their value is 0. This trick lets episodic tasks use the same formulas as continuing ones.

## The Bellman backup

Both algorithms in this chapter are built from one operation. Given any estimate $v$ of the state values, compute for each state and action the one-step lookahead:

$$
q(s, a) = R(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, v(s')
$$

This is called a **backup**, because value information flows backward from successor states to their predecessors.

```python
def bellman_backup(P, R, v, gamma):
    """One-step lookahead for every state and action. Returns q with shape (states, actions)."""
    return R + gamma * P @ v
```

Averaging the result over a policy's actions gives the **expectation backup**. Taking the maximum over actions gives the **optimality backup**. Each is $O(\lvert \mathcal{S} \rvert^2 \lvert \mathcal{A} \rvert)$ time with dense tables, since every state-action pair sums over all successors. In sparse problems like the grid, where each move reaches at most three cells, the real cost is proportional to the number of nonzero transitions.

## Policy evaluation

**Problem.** Given a policy $\pi$, find $v_\pi$.

The previous chapter solved the linear system directly with a matrix inverse, which costs $O(\lvert \mathcal{S} \rvert^3)$. The iterative alternative starts from any guess, usually zeros, and repeatedly applies the expectation backup:

$$
v_{k+1}(s) = \sum_a \pi(a \mid s) \Big[ R(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, v_k(s') \Big]
$$

Each pass over all states is a **sweep**. The true $v_\pi$ is a fixed point of this update, because it satisfies the Bellman expectation equation, and the iterates converge to it.

An intuitive reading: $v_k$ is the expected return of following $\pi$ for exactly $k$ steps and then stopping. Each sweep extends the horizon by one step. Since rewards $k$ steps away are discounted by $\gamma^k$, the infinite-horizon answer is approached geometrically.

```python
def policy_evaluation(P, R, policy, gamma, tol=1e-10):
    """Iterative evaluation of a deterministic policy (one action index per state)."""
    v = np.zeros(P.shape[0])
    states = np.arange(P.shape[0])
    sweeps = 0
    while True:
        new_v = bellman_backup(P, R, v, gamma)[states, policy]
        sweeps += 1
        if np.max(np.abs(new_v - v)) < tol:
            return new_v, sweeps
        v = new_v


def test_policy_evaluation_matches_linear_solve():
    always_right = np.full(16, 1)
    v, _ = policy_evaluation(P, R, always_right, GAMMA)
    P_pi, r_pi = P[np.arange(16), always_right], R[np.arange(16), always_right]
    exact = np.linalg.solve(np.eye(16) - GAMMA * P_pi, r_pi)
    assert np.allclose(v, exact, atol=1e-8)
```

## Policy improvement

**Problem.** Given $v_\pi$, find a better policy.

Compute $q_\pi$ with one backup and act greedily:

$$
\pi'(s) = \arg\max_a q_\pi(s, a)
$$

The **policy improvement theorem** says this never makes things worse: $v_{\pi'}(s) \ge v_\pi(s)$ in every state. Here is why. By construction, in every state

$$
q_\pi(s, \pi'(s)) = \max_a q_\pi(s, a) \ge \sum_a \pi(a \mid s)\, q_\pi(s, a) = v_\pi(s)
$$

So taking $\pi'$'s action for **one** step and then reverting to $\pi$ is at least as good as following $\pi$ throughout. Now apply the same argument at the next state: taking $\pi'$'s action for two steps and then reverting is at least as good again. Repeating forever, following $\pi'$ always is at least as good as following $\pi$.

And if the greedy policy is **no better**, so that $v_{\pi'} = v_\pi$, then $v_\pi(s) = \max_a q_\pi(s, a)$ everywhere. That is the Bellman optimality equation, so $\pi$ was already optimal. Improvement stalls only at the optimum.

## Policy iteration

Alternate the two steps:

$$
\pi_0 \xrightarrow{\text{evaluate}} v_{\pi_0} \xrightarrow{\text{improve}} \pi_1 \xrightarrow{\text{evaluate}} v_{\pi_1} \xrightarrow{\text{improve}} \pi_2 \;\cdots\; \pi_*
$$

Each policy is strictly better than the last until the optimum is reached. A finite MDP has finitely many deterministic policies, at most $\lvert \mathcal{A} \rvert^{\lvert \mathcal{S} \rvert}$, and none can repeat, so the loop terminates. In practice it terminates in a handful of iterations, far fewer than that bound suggests.

```python
def policy_iteration(P, R, gamma):
    policy = np.zeros(P.shape[0], dtype=int)
    iterations = 0
    while True:
        v, _ = policy_evaluation(P, R, policy, gamma)
        greedy = bellman_backup(P, R, v, gamma).argmax(axis=1)
        iterations += 1
        if np.array_equal(greedy, policy):
            return v, policy, iterations
        policy = greedy
```

## Value iteration

Policy iteration evaluates each intermediate policy to convergence, which is wasted precision: the policy is about to be replaced. **Value iteration** goes to the other extreme. It does a single sweep of evaluation and improves immediately, which collapses into one update, the optimality backup:

$$
v_{k+1}(s) = \max_a \Big[ R(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, v_k(s') \Big]
$$

This is the Bellman optimality equation turned into an assignment. No policy is stored during the loop. One is extracted at the end by acting greedily.

```python
def value_iteration(P, R, gamma, tol=1e-10):
    v = np.zeros(P.shape[0])
    sweeps = 0
    while True:
        q = bellman_backup(P, R, v, gamma)
        new_v = q.max(axis=1)
        sweeps += 1
        if np.max(np.abs(new_v - v)) < tol:
            return new_v, q.argmax(axis=1), sweeps
        v = new_v


def render_policy(policy, layout=LAYOUT):
    cols = len(layout[0])
    return ["".join(ch if ch in "#GX" else ARROWS[policy[r * cols + c]] for c, ch in enumerate(row))
            for r, row in enumerate(layout)]


def test_value_and_policy_iteration_agree():
    v_vi, pi_vi, sweeps = value_iteration(P, R, GAMMA)
    v_pi, pi_pi, iterations = policy_iteration(P, R, GAMMA)
    assert np.allclose(v_vi, v_pi, atol=1e-8)
    assert np.array_equal(pi_vi[FREE], pi_pi[FREE])
    assert iterations <= 6 and sweeps < 60
    assert render_policy(pi_vi) == ["v<v<",
                                    "v#vX",
                                    ">>vv",
                                    ">>>G"]
    # Values rise toward the goal along the bottom row.
    assert v_vi[12] < v_vi[13] < v_vi[14]
```

### Reading the result

The optimal policy and the optimal values, rounded:

<figure>
<svg viewBox="0 0 308 308" width="308" role="img" aria-label="The 4 by 4 gridworld solved. Each free cell shows its optimal action as an arrow and its optimal value. Top row: down 0.45, left 0.38, down 0.42, left 0.20. Second row: down 0.55, wall, down 0.53, pit. Third row: right 0.63, right 0.73, down 0.82, down 0.93. Bottom row: right 0.70, right 0.81, right 0.93, goal.">
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" text-anchor="middle">
    <rect x="10" y="10" width="72" height="72" fill="none" stroke="currentColor"/>
    <text x="46" y="42" font-size="22">↓</text>
    <text x="46" y="66" font-size="13">0.45</text>
    <rect x="82" y="10" width="72" height="72" fill="none" stroke="currentColor"/>
    <text x="118" y="42" font-size="22">←</text>
    <text x="118" y="66" font-size="13">0.38</text>
    <rect x="154" y="10" width="72" height="72" fill="none" stroke="currentColor"/>
    <text x="190" y="42" font-size="22">↓</text>
    <text x="190" y="66" font-size="13">0.42</text>
    <rect x="226" y="10" width="72" height="72" fill="none" stroke="currentColor"/>
    <text x="262" y="42" font-size="22">←</text>
    <text x="262" y="66" font-size="13">0.20</text>
    <rect x="10" y="82" width="72" height="72" fill="none" stroke="currentColor"/>
    <text x="46" y="114" font-size="22">↓</text>
    <text x="46" y="138" font-size="13">0.55</text>
    <rect x="82" y="82" width="72" height="72" fill="currentColor" fill-opacity="0.25" stroke="currentColor"/>
    <text x="118" y="123" font-size="13">wall</text>
    <rect x="154" y="82" width="72" height="72" fill="none" stroke="currentColor"/>
    <text x="190" y="114" font-size="22">↓</text>
    <text x="190" y="138" font-size="13">0.53</text>
    <rect x="226" y="82" width="72" height="72" fill="none" stroke="currentColor" stroke-width="2.5"/>
    <text x="262" y="112" font-size="14" font-weight="bold">pit</text>
    <text x="262" y="132" font-size="13">-1</text>
    <rect x="10" y="154" width="72" height="72" fill="none" stroke="currentColor"/>
    <text x="46" y="186" font-size="22">→</text>
    <text x="46" y="210" font-size="13">0.63</text>
    <rect x="82" y="154" width="72" height="72" fill="none" stroke="currentColor"/>
    <text x="118" y="186" font-size="22">→</text>
    <text x="118" y="210" font-size="13">0.73</text>
    <rect x="154" y="154" width="72" height="72" fill="none" stroke="currentColor"/>
    <text x="190" y="186" font-size="22">↓</text>
    <text x="190" y="210" font-size="13">0.82</text>
    <rect x="226" y="154" width="72" height="72" fill="none" stroke="currentColor"/>
    <text x="262" y="186" font-size="22">↓</text>
    <text x="262" y="210" font-size="13">0.93</text>
    <rect x="10" y="226" width="72" height="72" fill="none" stroke="currentColor"/>
    <text x="46" y="258" font-size="22">→</text>
    <text x="46" y="282" font-size="13">0.70</text>
    <rect x="82" y="226" width="72" height="72" fill="none" stroke="currentColor"/>
    <text x="118" y="258" font-size="22">→</text>
    <text x="118" y="282" font-size="13">0.81</text>
    <rect x="154" y="226" width="72" height="72" fill="none" stroke="currentColor"/>
    <text x="190" y="258" font-size="22">→</text>
    <text x="190" y="282" font-size="13">0.93</text>
    <rect x="226" y="226" width="72" height="72" fill="none" stroke="currentColor" stroke-width="2.5"/>
    <text x="262" y="256" font-size="14" font-weight="bold">goal</text>
    <text x="262" y="276" font-size="13">+1</text>
  </g>
</svg>
<figcaption>The solved gridworld. Each arrow is the optimal action in that cell and each number is the optimal value. The test above checks this same policy, written row by row as text.</figcaption>
</figure>

Two details show the algorithm reasoning about risk. In the top-right corner, the cell directly above the pit, the best action is **left**: moving down would enter the pit, and the cell is the least valuable free cell on the board. And the top row drains toward the columns that lead down away from the pit. Nothing told the agent to fear the pit's neighbors. It follows from backing up a -1 through slippery transitions.

Policy iteration reaches the same answer in 5 improvement rounds. Value iteration takes 39 sweeps to reach a tolerance of $10^{-10}$, though the greedy policy is correct long before the values have converged: acting greedily on the estimate after 10 sweeps already gives the optimal policy in every cell.

It is worth checking the top-right cell by hand, because the arrow there looks wrong at first. With the optimal values, one backup gives action values of about 0.17 for up (bump into the edge and stay, with a small chance of sliding left), 0.20 for left, 0.03 for right, and -0.78 for down. Down is the direct route and the worst choice by far. Left wins over up because the 10% risk of slipping into the pit is worth paying to make progress toward the safer column.

```python
def test_reading_the_result():
    v_star, pi_star, _ = value_iteration(P, R, GAMMA)
    q_corner = bellman_backup(P, R, v_star, GAMMA)[3]          # the cell above the pit
    assert np.allclose(q_corner, [0.170, 0.030, -0.781, 0.199], atol=1e-3)   # up, right, down, left
    # The greedy policy is already optimal after 10 sweeps, long before the values converge.
    v = np.zeros(16)
    for _ in range(10):
        v = bellman_backup(P, R, v, GAMMA).max(axis=1)
    assert np.array_equal(bellman_backup(P, R, v, GAMMA).argmax(axis=1)[FREE], pi_star[FREE])
    assert np.max(np.abs(v - v_star)) > 0.01
```

## Why it converges

The convergence of both evaluation and value iteration rests on one property. Write $T$ for the optimality backup as an operator on value vectors. For any two value vectors $u$ and $v$:

$$
\max_s \big\lvert (Tu)(s) - (Tv)(s) \big\rvert \;\le\; \gamma \, \max_s \big\lvert u(s) - v(s) \big\rvert
$$

$T$ is a **contraction**: applying it to two estimates brings them closer by a factor of at least $\gamma$. The reason is short. In the backup, $u$ and $v$ appear only inside $\gamma \sum_{s'} P(s' \mid s, a)(\cdot)$, a discounted weighted average, and an average of differences cannot exceed the largest difference. Taking a maximum over actions on both sides cannot increase the gap either.

Since $v_*$ is a fixed point ($Tv_* = v_*$), setting $u = v_*$ gives

$$
\max_s \lvert v_{k+1}(s) - v_*(s) \rvert \le \gamma \max_s \lvert v_k(s) - v_*(s) \rvert
$$

The error shrinks by at least $\gamma$ per sweep, so after $k$ sweeps it is at most $\gamma^k$ times the initial error. Two consequences:

- Convergence is guaranteed from **any** starting point, and the fixed point is unique.
- The number of sweeps to reach a given accuracy grows like $1/(1-\gamma)$. Long horizons are slow.

```python
def test_contraction():
    v_star, _, _ = value_iteration(P, R, GAMMA)
    v = np.zeros(16)
    errors = []
    for _ in range(25):
        v = bellman_backup(P, R, v, GAMMA).max(axis=1)
        errors.append(np.max(np.abs(v - v_star)))
    ratios = np.array(errors[1:]) / np.array(errors[:-1])
    assert np.all(ratios <= GAMMA + 1e-9)            # never worse than the guaranteed rate

    # The contraction property itself, for two arbitrary value vectors.
    rng = np.random.default_rng(0)
    u, w = rng.normal(size=16), rng.normal(size=16)
    gap_after = np.max(np.abs(bellman_backup(P, R, u, GAMMA).max(1) - bellman_backup(P, R, w, GAMMA).max(1)))
    assert gap_after <= GAMMA * np.max(np.abs(u - w)) + 1e-12
```

## Generalized policy iteration

Policy iteration and value iteration are two points on a spectrum. Between them are variants that run a few evaluation sweeps per improvement. Other variants update states one at a time, in place, in any order (**asynchronous** dynamic programming), or concentrate updates on the states that matter.

All of them are instances of one pattern, which Sutton and Barto call **generalized policy iteration**: two processes interacting.

- **Evaluation** pushes the value estimate toward the true value of the current policy.
- **Improvement** pushes the policy toward greedy with respect to the current value estimate.

Each process moves the other's target. Improvement makes the values stale. Evaluation reveals that the policy is no longer greedy. They stabilize only when both are satisfied at once: a policy that is greedy with respect to its own value function. That is the Bellman optimality equation, so the stable point is optimal.

Almost every RL algorithm fits this pattern. They differ in how evaluation is done (exact backups, sampled backups, a trained network) and how improvement is done (argmax, epsilon-greedy, a gradient step on a policy network).

| | Policy iteration | Value iteration |
|---|---|---|
| Evaluation per round | To convergence | One sweep |
| Rounds needed | Few | Many |
| Cost per round | High | One backup |
| Stores a policy during the loop | Yes | No |

## Checking the shaping theorem

The previous chapter claimed that adding $F(s, s') = \gamma \Phi(s') - \Phi(s)$ to the reward leaves the optimal policy unchanged, and that other bonuses can change it. With an exact solver this can be verified.

Take the potential $\Phi(s) = -0.1 \times$ (Manhattan distance to the goal), with $\Phi = 0$ at terminal states. The shaped reward pays for moving closer and charges for moving away.

```python
def shaped_rewards(P, R, phi, gamma):
    """Add the potential-based term: expected gamma * phi(s') minus phi(s)."""
    shaped = R + P @ (gamma * phi) - phi[:, None]
    shaped[~FREE] = 0.0                               # terminal and wall states keep zero reward
    return shaped


def test_potential_shaping_preserves_the_optimal_policy():
    v, policy, _ = value_iteration(P, R, GAMMA)
    phi = np.array([-0.1 * (abs(3 - r) + abs(3 - c)) for r in range(4) for c in range(4)])
    phi[~FREE] = 0.0
    v_shaped, policy_shaped, _ = value_iteration(P, shaped_rewards(P, R, phi, GAMMA), GAMMA)
    assert np.array_equal(policy[FREE], policy_shaped[FREE])       # same behavior
    assert np.allclose(v_shaped[FREE], (v - phi)[FREE])            # values shift by exactly -phi


def test_naive_bonus_changes_the_optimal_policy():
    v, policy, _ = value_iteration(P, R, GAMMA)
    bonus = np.zeros(16)
    bonus[14] = 0.3                                   # "encourage" reaching the cell left of the goal
    R_bonus = R + P @ bonus
    R_bonus[~FREE] = 0.0
    v_bonus, policy_bonus, _ = value_iteration(P, R_bonus, GAMMA)
    assert not np.array_equal(policy[FREE], policy_bonus[FREE])
    assert render_policy(policy_bonus)[3][2] != ">"   # at that cell, it no longer steps into the goal
    assert v_bonus[0] > 1.0                           # worth more than the goal itself: farming
```

The first test confirms the theorem and shows its mechanism: shaped values equal the original values minus the potential, $v'(s) = v(s) - \Phi(s)$. Every action's value in a state shifts by the same amount, so the ranking of actions is untouched.

The second test pays 0.3 for entering the cell beside the goal. The intent was a breadcrumb. The result is an agent that reaches that cell and then **keeps pushing against the edge of the grid**, staying in place and collecting 0.3 each time, because that is worth more than the single +1 for finishing. The optimal policy for the reward as written is not the one the designer wanted.

## Limits

Dynamic programming is exact, and it needs two things that real problems rarely grant.

- **A model.** $P$ and $R$ must be known. For a robot, a market or a conversation, they are not.
- **A small state space.** Each sweep touches every state. The number of states grows exponentially with the number of variables describing a state, which Bellman named the **curse of dimensionality**. A board game or an image-based task has more states than can be enumerated.

The rest of this part removes these requirements one at a time. Sampling replaces the model. Function approximation replaces the table.

[Model-based RL and search](./model-based-and-search) returns to planning, this time with a model that is learned.

## Common traps

- **Stopping when the values stop changing much and assuming the policy is still improving.** The greedy policy usually stabilizes far earlier than the values. Conversely, a loose tolerance can leave a wrong action where two actions are nearly tied.
- **Forgetting that terminal states have value 0.** Backing up through a terminal state as if it continued inflates values.
- **Thinking value iteration's intermediate $v_k$ is the value of some policy.** In general it is not. Only the limit is.
- **Confusing the two backups.** The expectation backup averages over the policy and evaluates it. The optimality backup maximizes and finds the optimum.
- **Applying the contraction argument with $\gamma = 1$.** It needs $\gamma < 1$, or an episodic task where every policy eventually terminates.
- **Expecting this to scale.** A sweep is at least linear in the number of states.

## Explain it simply

Suppose you want to label every square of a board game with how good it is to be standing there. Start by writing 0 everywhere. Then go round the board, and for each square ask: "if I take my best move from here, what do I get right away, plus what does the label say on the square I land on?" Write that number down. Do the whole board again and again. At first only squares next to the prize get good labels. Each pass, the good news spreads one square farther, and bad news spreads from the trap the same way. After enough passes the labels stop changing, and they are correct.

Now playing well is easy: from any square, step toward the best label, allowing for the chance of slipping. That is value iteration. Policy iteration is the same idea organized differently: pick a plan, work out exactly how good it is, improve the plan wherever a better move is visible, and repeat until no improvement is left.

## Practice questions

1. What does dynamic programming assume that later RL methods do not?
2. Write the update rule for iterative policy evaluation. What does $v_k$ represent?
3. State the policy improvement theorem and outline why it holds.
4. Describe policy iteration and explain why it must terminate in a finite MDP.
5. Write the value iteration update. How does it relate to the Bellman optimality equation?
6. A two-state MDP has one action per state. State A gives reward 1 and moves to B. State B gives reward 0 and moves to A. With $\gamma = 0.5$ and $v_0 = 0$, compute $v_1$, $v_2$ and $v_3$ by policy evaluation, and the exact values.
7. What does it mean for the Bellman backup to be a contraction, and what two things follow?
8. Roughly how does the number of sweeps to converge depend on $\gamma$?
9. What is generalized policy iteration?
10. In the gridworld, why is the optimal action in the cell above the pit to move away sideways, when the goal lies below?

::: details Answers
1. A complete, known model of the environment (transition probabilities and rewards as tables) and a state space small enough to sweep over.
2. $v_{k+1}(s) = \sum_a \pi(a \mid s)[R(s,a) + \gamma \sum_{s'} P(s' \mid s,a)\, v_k(s')]$. Starting from zeros, $v_k$ is the expected discounted return of following $\pi$ for $k$ steps.
3. If $\pi'$ is greedy with respect to $q_\pi$, then $v_{\pi'}(s) \ge v_\pi(s)$ for all $s$. Reason: $q_\pi(s, \pi'(s)) \ge v_\pi(s)$ by the definition of greedy, so using $\pi'$ for one step then $\pi$ is no worse than $\pi$. Applying this repeatedly at each subsequent step extends it to using $\pi'$ forever.
4. Alternate full policy evaluation with greedy improvement until the policy stops changing. Each new policy is strictly better unless already optimal, there are finitely many deterministic policies, and none can recur, so it stops. It stops only when the policy is greedy with respect to its own values, which is optimality.
5. $v_{k+1}(s) = \max_a [R(s,a) + \gamma \sum_{s'} P(s' \mid s,a)\, v_k(s')]$. It is the Bellman optimality equation used as an assignment, and $v_*$ is its fixed point.
6. $v_1 = (1, 0)$. $v_2 = (1 + 0.5 \times 0,\ 0 + 0.5 \times 1) = (1, 0.5)$. $v_3 = (1 + 0.25,\ 0.5) = (1.25, 0.5)$. Exact: $v_A = 1 + 0.5\, v_B$ and $v_B = 0.5\, v_A$, so $v_A = 4/3$ and $v_B = 2/3$.
7. Applying it to two value vectors shrinks the largest difference between them by a factor of at least $\gamma$. It follows that there is a unique fixed point, and that iteration converges to it from any start with error shrinking like $\gamma^k$.
8. The error falls by $\gamma$ per sweep, so reaching a fixed accuracy takes on the order of $1/(1-\gamma)$ sweeps (times a logarithm of the accuracy). $\gamma = 0.99$ needs about ten times as many as $\gamma = 0.9$.
9. The general pattern of interleaving some amount of policy evaluation with some amount of policy improvement, in any granularity. The two processes stabilize only at a policy that is greedy for its own value function, which is optimal.
10. Moving down from that cell enters the pit with probability 0.8. Moving left can only reach the pit through a sideways slip, with probability 0.1, because slips go perpendicular to the intended direction. The expected cost of the direct move far outweighs the longer route around. (Moving up has no pit risk at all, but it mostly bumps the edge and wastes steps, and its value comes out slightly lower than left's.)
:::

## Further reading

- Sutton and Barto, "Reinforcement Learning: An Introduction", 2nd edition (2018), chapter 4. Free from the authors: http://incompleteideas.net/book/the-book-2nd.html
- David Silver, "Reinforcement Learning" lecture course (UCL, 2015), lecture 3, including the contraction mapping argument. Free at https://davidsilver.uk/teaching/
- Bertsekas, "Reinforcement Learning and Optimal Control" (2019). Selected chapters and lecture slides are free on the author's page: https://web.mit.edu/dimitrib/www/RLbook.html
- Szepesvari, "Algorithms for Reinforcement Learning" (2010), appendix on contraction mappings and dynamic programming. Free: https://sites.ualberta.ca/~szepesva/rlbook.html
- Ng, Harada and Russell, "Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping" (ICML 1999).
- Bellman, "Dynamic Programming" (1957), the origin of the method and of the phrase "curse of dimensionality". Not free, listed for the historical record.
