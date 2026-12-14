---
title: "Model-based RL and search"
description: "n-step returns and TD(lambda), Dyna, Monte Carlo tree search and UCT, AlphaZero and MuZero, world models, and tree search over language model outputs."
seoTitle: "Model-based RL, MCTS, AlphaZero and MuZero explained"
---

# Model-based RL and search

**Model-based reinforcement learning** gives the agent a model of its environment, either supplied or learned, and uses it to plan: to work out the consequences of actions by computation instead of by trying them. **Search** is planning done at the moment of decision, growing a tree of possible futures from the current state, and Monte Carlo tree search is the form of it behind AlphaGo, AlphaZero and MuZero.

## Where this fits

[Dynamic programming: policy and value iteration](./dynamic-programming) planned with a perfect model handed over as tables, and then [stopped at two walls](./dynamic-programming#limits): nobody hands you the model, and real state spaces are too large to sweep. [Temporal-difference learning and Q-learning](./td-and-q-learning), [Policy gradients](./policy-gradients) and [Actor-critic methods and PPO](./actor-critic-and-ppo) answered by throwing the model away and learning from sampled experience alone.

This chapter goes back for the model. It follows one question through several settings: **how far ahead should an update or a decision look, and with what?**

- Looking ahead with **real experience**: $n$-step returns and TD($\lambda$), which sit between one-step TD and Monte Carlo.
- Looking ahead with a **learned model**: Dyna, which replays imagined transitions to squeeze more out of every real one.
- Looking ahead with a **search tree** at decision time: rollouts, minimax, and Monte Carlo tree search (MCTS).
- Looking ahead with a **search tree guided by neural networks**: AlphaGo, AlphaZero and MuZero, where search and learning improve each other.
- The same ideas outside games: world models for control, and tree search over the outputs of a language model.

Two neighbors are assumed in places. The exploration rule inside MCTS is UCB from [Multi-armed bandits](./bandits). The classical game-tree algorithms, minimax and alpha-beta, are worked through in the [CS 6364 study guide](../coursework/cs-6364-artificial-intelligence#minimax), and this chapter only recaps them.

## What a model is

A **model** is anything the agent can use to predict how the environment responds to an action. For an MDP ([Markov decision processes](./mdps)) that means two functions:

- the **transition model** $p(s' \mid s, a)$: where the action leads,
- the **reward model** $r(s, a)$: what it pays.

There are two strengths of model. A **distribution model** gives the full probabilities, which is what dynamic programming needs to compute an expectation. A **sample model** only produces one possible next state and reward when asked, like a simulator. A chess program's move generator is a perfect model. A physics simulator is a good one. A neural network trained on logged transitions to predict the next observation is a learned and imperfect one.

**Planning** is any computation that takes a model and produces or improves a policy. Value iteration is planning. So is a chess engine's search.

| | Model-free | Model-based |
|---|---|---|
| Learns | Values or a policy, directly from experience | A model, then values or a policy by planning with it |
| Each real transition is used | Once, or a few times from a replay buffer | Many times: it trains the model, and the model generates more data |
| Main cost | Real experience | Computation, and errors in the model |
| Fails when | Experience is expensive or dangerous | The model is wrong in ways the planner can exploit |

The case for a model is **sample efficiency**. A real transition is expensive: a robot arm takes seconds to move and can break, a clinical decision cannot be retried. A transition imagined inside a model costs only computation. A model also turns one observed fact ("this corridor is blocked") into changes in the value of every state whose best route went through it, without the agent having to walk each of those routes again.

The case against is **model bias**. A learned model is wrong somewhere, and a planner is an optimizer, so it actively looks for the places where the model is wrong in its favor. A model that mistakenly believes a wall can be walked through will produce a plan that walks into the wall. The whole design space of this chapter is a negotiation between those two facts.

One more distinction organizes the chapter. **Background planning** uses the model between decisions to improve a global value function or policy (Dyna). **Decision-time planning** uses the model when an action is needed, to improve the choice at the one state the agent is in right now (tree search). AlphaZero does both.

## n-step returns

Before bringing in a model, there is a way to look further ahead using nothing but the experience already collected. [The TD chapter](./td-and-q-learning#between-the-two) introduced it in one paragraph. Here it is in full, because the same dial appears again in every later section as "how deep to search before trusting the value estimate".

### The spectrum

One-step TD updates $V(S_t)$ toward one real reward plus the estimated value of the next state. Monte Carlo updates it toward the whole real return. The **$n$-step return** takes $n$ real rewards and then bootstraps:

$$
G_{t:t+n} = R_{t+1} + \gamma R_{t+2} + \dots + \gamma^{n-1} R_{t+n} + \gamma^{n}\, V(S_{t+n})
$$

If the episode ends before step $t+n$, the sum just stops at the end and there is nothing to bootstrap from. So $n = 1$ is TD(0) and any $n$ at least as long as the episode is Monte Carlo.

<figure>
<svg viewBox="0 0 360 262" width="360" role="img" aria-label="Four backup diagrams side by side. The 1-step target takes one real step and then bootstraps from the value estimate. The 2-step target takes two real steps, the 4-step target four. The Monte Carlo target follows real steps all the way to the terminal state and never bootstraps. An arrow underneath runs from left to right, labeled more real rewards, less bias, more variance.">
  <defs><marker id="nstep-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M48 47 V69 M128 47 V69 M128 83 V105 M208 47 V69 M208 83 V105 M208 119 V141 M208 155 V177 M300 47 V69 M300 83 V105 M300 119 V128 M300 168 V177"/>
    <circle cx="48" cy="40" r="7"/>
    <circle cx="128" cy="40" r="7"/>
    <circle cx="128" cy="76" r="7"/>
    <circle cx="208" cy="40" r="7"/>
    <circle cx="208" cy="76" r="7"/>
    <circle cx="208" cy="112" r="7"/>
    <circle cx="208" cy="148" r="7"/>
    <circle cx="300" cy="40" r="7"/>
    <circle cx="300" cy="76" r="7"/>
    <circle cx="300" cy="112" r="7"/>
    <path d="M300 134 V162" stroke-dasharray="2 5"/>
    <path d="M40 216 H318" marker-end="url(#nstep-arr)"/>
  </g>
  <g fill="currentColor" stroke="none">
    <circle cx="48" cy="76" r="7"/>
    <circle cx="128" cy="112" r="7"/>
    <circle cx="208" cy="184" r="7"/>
    <rect x="293" y="177" width="14" height="14"/>
    <circle cx="62" cy="252" r="6"/>
    <rect x="218" y="246" width="12" height="12"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="48" y="18">1-step</text>
    <text x="128" y="18">2-step</text>
    <text x="208" y="18">4-step</text>
    <text x="300" y="18">Monte Carlo</text>
    <text x="180" y="234">more real rewards: less bias, more variance</text>
    <text x="74" y="257" text-anchor="start">bootstrap from V</text>
    <text x="236" y="257" text-anchor="start">terminal state</text>
  </g>
</svg>
<figcaption>Backup diagrams for the spectrum of targets. Open circles are states passed through with real rewards. The target stops at the filled node and uses its estimated value, or runs to the end of the episode.</figcaption>
</figure>

A worked example. Suppose $\gamma = 0.9$, the next three rewards are $1, 0, 2$, and the current estimates of the three states that follow are $V(S_{t+1}) = 4$, $V(S_{t+2}) = 3$, $V(S_{t+3}) = 5$. Then:

- $G_{t:t+1} = 1 + 0.9 \times 4 = 4.6$
- $G_{t:t+2} = 1 + 0.9 \times 0 + 0.81 \times 3 = 3.43$
- $G_{t:t+3} = 1 + 0 + 0.81 \times 2 + 0.729 \times 5 = 6.265$

Three different targets for the same state from the same experience. They differ in how much they trust real rewards and how much they trust the estimates.

### Bias and variance

- **Bias** comes from the bootstrap term. $V(S_{t+n})$ is an estimate and is wrong while learning is in progress. But it is multiplied by $\gamma^n$, and $n$ real rewards stand in front of it, so its influence shrinks as $n$ grows.
- **Variance** comes from the real rewards. Each one is a random draw depending on a random action and a random transition, and the target adds $n$ of them.

This can be made precise. Take the expectation of the $n$-step return under the policy. Its worst-case error over states is at most $\gamma^n$ times the worst-case error of $V$ itself:

$$
\max_s \Big| \mathbb{E}_\pi\big[G_{t:t+n} \mid S_t = s\big] - v_\pi(s) \Big| \;\le\; \gamma^{n} \max_s \big| V(s) - v_\pi(s) \big|
$$

The reason is that the first $n$ rewards are exactly right in expectation, so the only error is the discounted error of the bootstrap value. This is the same contraction argument as in [why dynamic programming converges](./dynamic-programming#why-it-converges), applied $n$ times in one step.

There is also a plain speed argument. With one-step TD, information travels backward one state per visit. If a reward sits at the end of a 20-step corridor, the state at the start hears about it only after roughly 20 passes. With $n = 5$ it takes about four.

### The update

The $n$-step TD update is the familiar one with the new target:

$$
V(S_t) \leftarrow V(S_t) + \alpha\,\big[G_{t:t+n} - V(S_t)\big]
$$

The only practical change is a delay: the update for time $t$ cannot be made until time $t+n$, when the rewards and $S_{t+n}$ are known. The control versions follow the same pattern. $n$-step SARSA bootstraps from $Q(S_{t+n}, A_{t+n})$. Off-policy versions need care, because the $n$ real rewards were produced by the behavior policy, not the target policy. That is why the multi-step targets used with DQN are either kept short or corrected with importance weights.

### An experiment

The standard test is a longer version of the random walk from the TD chapter: 19 states in a row, start in the middle, step left or right with equal probability, reward $-1$ for falling off the left end and $+1$ for the right. The true values run from $-0.9$ to $0.9$ in steps of $0.1$. The code measures the error averaged over the first 10 episodes, which rewards methods that learn quickly.

```python
import math
import random
from functools import lru_cache

import numpy as np

# The three targets from the worked example above.
_r, _v, _g = [1.0, 0.0, 2.0], [4.0, 3.0, 5.0], 0.9
assert abs(_r[0] + _g * _v[0] - 4.6) < 1e-12
assert abs(_r[0] + _g * _r[1] + _g**2 * _v[1] - 3.43) < 1e-12
assert abs(_r[0] + _g * _r[1] + _g**2 * _r[2] + _g**3 * _v[2] - 6.265) < 1e-12

WALK_STATES = 19
WALK_TRUE = (np.arange(1, WALK_STATES + 1) - 10) / 10        # -0.9, -0.8, ..., 0.9


def long_walk(rng):
    """States 0..20; 0 and 20 are terminal. Returns (states visited, rewards received)."""
    s, states, rewards = 10, [10], []
    while 0 < s < WALK_STATES + 1:
        s += 1 if rng.random() < 0.5 else -1
        states.append(s)
        rewards.append(1.0 if s == WALK_STATES + 1 else (-1.0 if s == 0 else 0.0))
    return states, rewards


def n_step_td_error(n, alpha, runs=30, episodes=10, seed=0):
    """RMS error of n-step TD against the true values, averaged over the first episodes."""
    rng = random.Random(seed)
    total = 0.0
    for _ in range(runs):
        v = np.zeros(WALK_STATES + 2)
        for _ in range(episodes):
            states, rewards = long_walk(rng)
            T = len(rewards)
            for t in range(T):
                end = min(t + n, T)
                g = sum(rewards[t:end])                # up to n real rewards (gamma = 1)
                if end < T:
                    g += v[states[end]]                # then bootstrap, unless the episode ended
                v[states[t]] += alpha * (g - v[states[t]])
            total += math.sqrt(np.mean((v[1:-1] - WALK_TRUE) ** 2))
    return total / (runs * episodes)


def best_over_step_sizes(n):
    return min(n_step_td_error(n, alpha) for alpha in (0.05, 0.1, 0.2, 0.4, 0.8))


def test_intermediate_n_is_best_on_the_long_walk():
    one_step = best_over_step_sizes(1)
    four_step = best_over_step_sizes(4)
    monte_carlo = best_over_step_sizes(1000)           # longer than any episode: never bootstraps
    assert four_step < one_step < monte_carlo
    assert four_step < 0.8 * one_step
```

With each method given its best step size from the grid, the errors come out near $0.35$ for one-step TD, $0.27$ for 4-step TD and $0.50$ for Monte Carlo. The curve is U-shaped in $n$: too little lookahead and learning crawls backward one state at a time, too much and every target is a noisy coin flip between $-1$ and $+1$. The best $n$ depends on the problem. It grows with the length of the delays between actions and their consequences, and shrinks as the returns get noisier.

### Lambda-returns and TD(lambda)

Choosing one $n$ is awkward, and there is no need to. Any weighted average of $n$-step returns is also a valid target, as long as the weights sum to one. The **$\lambda$-return** uses weights that decay geometrically:

$$
G_t^{\lambda} = (1 - \lambda) \sum_{n=1}^{\infty} \lambda^{n-1}\, G_{t:t+n}
$$

The one-step return gets weight $1 - \lambda$, the two-step return $(1-\lambda)\lambda$, and so on. The factor $1 - \lambda$ makes the weights sum to one. In an episodic task every $n$-step return that reaches past the end equals the Monte Carlo return, so all the leftover weight lands on it. $\lambda = 0$ puts all the weight on the one-step return (TD(0)). $\lambda = 1$ puts it all on the Monte Carlo return. A value such as $\lambda = 0.9$ weights returns out to a horizon of roughly $1/(1-\lambda) = 10$ steps.

Computed literally, the $\lambda$-return needs the whole future of the episode. **TD($\lambda$)** gets nearly the same result online with a mechanism called an **eligibility trace**: a short-term memory $z(s)$ of how recently each state was visited.

$$
\begin{aligned}
\delta_t &= R_{t+1} + \gamma V(S_{t+1}) - V(S_t) \\
z(s) &\leftarrow \gamma \lambda\, z(s) + \mathbf{1}[s = S_t] \quad \text{for all } s \\
V(s) &\leftarrow V(s) + \alpha\, \delta_t\, z(s) \quad \text{for all } s
\end{aligned}
$$

At every step the ordinary one-step TD error is computed, and then **every recently visited state** is updated by it, in proportion to its trace. A state visited one step ago gets $\gamma\lambda$ of the error, two steps ago $(\gamma\lambda)^2$, and so on. The $\lambda$-return looks forward from a state and asks which future targets it should learn from. The trace looks backward from an error and asks which past states deserve the credit. The two views describe the same total update when the changes are accumulated and applied at the end of the episode, and nearly the same when applied online.

```python
def td_lambda_error(lam, alpha, runs=30, episodes=10, seed=0):
    """TD(lambda) with accumulating eligibility traces on the same 19-state walk."""
    rng = random.Random(seed)
    total = 0.0
    for _ in range(runs):
        v = np.zeros(WALK_STATES + 2)
        for _ in range(episodes):
            states, rewards = long_walk(rng)
            z = np.zeros_like(v)                       # one trace per state, reset each episode
            for s, r, s_next in zip(states, rewards, states[1:]):
                delta = r + v[s_next] - v[s]           # the ordinary one-step TD error
                z *= lam                               # every trace fades (gamma = 1 here)
                z[s] += 1.0                            # the state just left becomes eligible
                v += alpha * delta * z                 # all recently visited states share the error
            total += math.sqrt(np.mean((v[1:-1] - WALK_TRUE) ** 2))
    return total / (runs * episodes)


def test_td_lambda():
    # lambda = 0 is exactly one-step TD: same walks, same updates.
    assert abs(td_lambda_error(0.0, 0.4) - n_step_td_error(1, 0.4)) < 1e-12
    # An intermediate lambda beats both ends, as an intermediate n did.
    middle = td_lambda_error(0.8, 0.4)
    assert middle < td_lambda_error(0.0, 0.8) and middle < td_lambda_error(1.0, 0.05)
    # The weights of the lambda-return sum to one.
    assert abs(sum((1 - 0.9) * 0.9 ** (n - 1) for n in range(1, 2000)) - 1.0) < 1e-9
```

The policy-gradient world uses the identical idea under another name. **Generalized advantage estimation** is the $\lambda$-return minus the baseline, computed backward over a stored batch as a discounted sum of TD errors with decay $\gamma\lambda$. It is derived in [Actor-critic methods and PPO](./actor-critic-and-ppo#generalized-advantage-estimation), so it is not repeated here. The trace above is that same sum, run forward in time.

## Learning a model and planning with it

$n$-step methods reuse nothing: each transition contributes to a few targets and is gone. A model lets the agent keep what it has seen and think about it between steps.

### Dyna

Dyna (Sutton, 1990) is the simplest architecture that does this, and nearly every later model-based method is a variation on it. Each real transition $(s, a, r, s')$ is used for two things:

1. **Direct RL**: an ordinary Q-learning update from the real transition.
2. **Model learning**: record what happened. In a deterministic environment the model is a table: $\text{Model}(s, a) = (r, s')$.

Then, before the next real step, the agent does **planning**: $k$ times, pick a state-action pair it has seen before, ask the model what would happen, and apply the same Q-learning update to that imagined transition.

<figure>
<svg viewBox="0 0 360 222" width="360" role="img" aria-label="The Dyna loop. The environment sends real experience to two places: directly to the value function by a direct RL update, and to the model by model learning. The model sends simulated experience to the value function by planning updates. The value function chooses actions that go back to the environment.">
  <defs><marker id="dyna-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="120" y="14" width="120" height="36" rx="6"/>
    <rect x="14" y="150" width="130" height="44" rx="6"/>
    <rect x="216" y="150" width="130" height="44" rx="6"/>
    <path d="M40 150 V32 H117" marker-end="url(#dyna-arr)"/>
    <path d="M160 50 L111 148" marker-end="url(#dyna-arr)"/>
    <path d="M200 50 L249 148" marker-end="url(#dyna-arr)"/>
    <path d="M216 172 H147" stroke-dasharray="5 3" marker-end="url(#dyna-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="180" y="37">Environment</text>
    <text x="79" y="177">Values Q, policy</text>
    <text x="281" y="177">Model</text>
    <text x="78" y="26" font-size="12">act</text>
    <text x="58" y="104" font-size="12" text-anchor="start">direct RL</text>
    <text x="238" y="104" font-size="12" text-anchor="start">model learning</text>
    <text x="180" y="163" font-size="12">planning</text>
    <text x="180" y="214" font-size="12">dashed: simulated experience</text>
  </g>
</svg>
<figcaption>The Dyna architecture. Real experience is used twice, once to update values directly and once to improve the model. The model then produces simulated experience for extra updates between real steps.</figcaption>
</figure>

```text
Dyna-Q, one real time step:
    a  <- epsilon-greedy action from Q(s, .)
    take a; observe r, s'
    Q(s, a)     <- Q(s, a) + alpha [ r + gamma max_a' Q(s', a') - Q(s, a) ]     (direct RL)
    Model(s, a) <- (r, s')                                                       (model learning)
    repeat k times:                                                              (planning)
        pick a previously seen (s~, a~) at random
        (r~, s~') <- Model(s~, a~)
        Q(s~, a~) <- Q(s~, a~) + alpha [ r~ + gamma max_a' Q(s~', a') - Q(s~, a~) ]
    s <- s'
```

The point to notice is that learning and planning are the **same update** applied to two sources of experience, real and simulated. Nothing about Q-learning had to change. With $k = 0$ this is plain Q-learning. Experience replay in DQN is a close relative: a replay buffer is a model that can only repeat transitions exactly as they happened.

Cost: each real step does $1 + k$ updates of $O(\lvert A \rvert)$ each for the max, and the table model takes $O(\lvert S \rvert \lvert A \rvert)$ memory.

### Dyna in a maze

The test is the maze used by Sutton and Barto: a 6 by 9 grid with a few walls, start on the left, goal in the top right corner, reward 1 on reaching the goal and 0 otherwise. The shortest path is 14 steps. Until the goal is first reached there is nothing to learn, so the first episode is a long random wander for every agent. The difference shows up afterward.

```python
MAZE_ROWS, MAZE_COLS = 6, 9
MAZE_START, MAZE_GOAL = (2, 0), (0, 8)
MAZE_WALLS = frozenset({(1, 2), (2, 2), (3, 2), (4, 5), (0, 7), (1, 7), (2, 7)})
MAZE_MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]              # up, right, down, left


def grid_step(state, action, walls, goal):
    """Deterministic move. Bumping into a wall or the edge leaves the agent where it was."""
    r, c = state[0] + MAZE_MOVES[action][0], state[1] + MAZE_MOVES[action][1]
    if not (0 <= r < MAZE_ROWS and 0 <= c < MAZE_COLS) or (r, c) in walls:
        r, c = state
    return (r, c), (1.0 if (r, c) == goal else 0.0), (r, c) == goal


def maze_action(q, state, epsilon, rng):
    if rng.random() < epsilon:
        return rng.randrange(4)
    best = max(q[state])
    return rng.choice([a for a in range(4) if q[state][a] == best])      # break ties at random


def dyna_q(planning_steps, episodes=30, alpha=0.1, gamma=0.95, epsilon=0.1, seed=0):
    """Returns the number of real steps taken in each episode."""
    rng = random.Random(seed)
    q = {(r, c): [0.0] * 4 for r in range(MAZE_ROWS) for c in range(MAZE_COLS)}
    model, seen = {}, []                               # the learned model, and its keys as a list
    steps_per_episode = []
    for _ in range(episodes):
        s, done, steps = MAZE_START, False, 0
        while not done:
            a = maze_action(q, s, epsilon, rng)
            s2, reward, done = grid_step(s, a, MAZE_WALLS, MAZE_GOAL)
            steps += 1
            q[s][a] += alpha * (reward + gamma * max(q[s2]) * (not done) - q[s][a])     # direct RL
            if (s, a) not in model:
                seen.append((s, a))
            model[(s, a)] = (s2, reward, done)                                          # model learning
            for _ in range(planning_steps):                                             # planning
                ps, pa = seen[rng.randrange(len(seen))]
                ps2, pr, pdone = model[(ps, pa)]
                q[ps][pa] += alpha * (pr + gamma * max(q[ps2]) * (not pdone) - q[ps][pa])
            s = s2
        steps_per_episode.append(steps)
    return steps_per_episode


def real_steps_after_first_episode(planning_steps, seeds=10):
    runs = [dyna_q(planning_steps, seed=seed) for seed in range(seeds)]
    second_episode = sum(run[1] for run in runs) / seeds
    episodes_2_to_30 = sum(sum(run[1:]) for run in runs) / seeds
    return second_episode, episodes_2_to_30


def test_dyna_needs_fewer_real_steps():
    second_0, total_0 = real_steps_after_first_episode(0)
    second_5, total_5 = real_steps_after_first_episode(5)
    second_50, total_50 = real_steps_after_first_episode(50)
    assert total_50 < total_5 < total_0                # more planning, less real experience needed
    assert total_5 < 0.5 * total_0
    assert second_50 < 0.25 * second_0                 # the gap is widest right after the first success
```

Averaged over ten seeds, the second episode takes about 950 real steps with no planning, about 150 with 5 planning updates per step, and about 45 with 50. Episodes 2 through 30 together cost about 4,300, 680 and 530 real steps.

Why the second episode is so different: when plain Q-learning first reaches the goal, exactly one entry of the table changes, the one for the last move. The next episode is another long wander until the agent stumbles next to that one informed state. The Dyna agent, during that same first success and the steps right after it, replays its remembered transitions and pushes the goal's value backward through the whole explored part of the maze. By the start of episode 2 it already has a usable policy from the start state. The real experience was the same. The difference is how thoroughly it was used.

### Prioritized sweeping

Choosing planning updates uniformly at random wastes most of them. Early on, almost every remembered transition leads from a zero-valued state to another zero-valued state, and updating it changes nothing. The updates that matter are the ones next to a value that just changed. **Prioritized sweeping** (Moore and Atkeson, 1993; Peng and Williams, 1993) keeps a priority queue of state-action pairs keyed by the size of the change their update would make. It pops the largest, applies the update, and then pushes every **predecessor** of that state (every pair the model says leads into it) with its own new priority. Value changes propagate backward from where they originate, like a search frontier expanding from the goal. On mazes this typically cuts the planning updates needed by a large factor. It is the same idea as prioritized experience replay for DQN: spend computation where the TD error is large.

### When the model is wrong

A model can be wrong because the environment is stochastic and few samples have been seen, because a function approximator generalized badly, or because the world changed. Two cases behave very differently.

**The model is too optimistic.** It predicts reward the world does not deliver. Planning sends the agent there, the agent goes, sees the truth, and the model is corrected. Optimistic errors fix themselves, because the policy visits exactly the places where the model promised too much. This is the usual optimism-drives-exploration effect.

**The model is too pessimistic, or the world got better.** A shortcut opens that the model does not know about. Now nothing sends the agent to look. The greedy policy keeps following the old route, the model keeps confirming that the old route works, and epsilon-greedy noise would have to produce a long specific sequence of exploratory moves to stumble on the change. The model's error is never corrected, because the agent never tests it.

**Dyna-Q+** addresses the second case with a bonus for staleness. For each state-action pair it tracks $\tau$, the number of time steps since the pair was last tried for real. During planning, the simulated reward is raised to

$$
r + \kappa \sqrt{\tau}
$$

for a small constant $\kappa$. An action not tried for a long time looks slightly better than its recorded reward, the bonus grows the longer it is ignored, and planning propagates that optimism back to wherever the agent is, so that eventually it walks over and checks. The agent pays a small steady cost in curiosity trips and in exchange cannot stay wrong forever. The square root, like the bonus in UCB, makes the pressure grow without bound but ever more slowly.

The experiment below is the "shortcut maze". A wall spans the grid with one gap on the far left. After 3,000 steps a second gap opens on the right, next to the goal side. Both agents use 10 planning updates per step.

```python
SHORT_START, SHORT_GOAL = (5, 3), (0, 8)
WALLS_BEFORE = frozenset((3, c) for c in range(1, 9))        # one gap, far left
WALLS_AFTER = frozenset((3, c) for c in range(1, 8))         # a second gap opens on the right


def shortcut_experiment(kappa, total_steps=6000, change_at=3000, planning_steps=10,
                        alpha=0.5, gamma=0.95, epsilon=0.1, seed=0):
    """Dyna-Q (kappa = 0) or Dyna-Q+ (kappa > 0). Returns the reward collected after the change."""
    rng = random.Random(seed)
    q = {(r, c): [0.0] * 4 for r in range(MAZE_ROWS) for c in range(MAZE_COLS)}
    model, last_tried, known = {}, {}, []
    s, reward_after_change = SHORT_START, 0.0
    for t in range(total_steps):
        walls = WALLS_BEFORE if t < change_at else WALLS_AFTER
        a = maze_action(q, s, epsilon, rng)
        s2, reward, done = grid_step(s, a, walls, SHORT_GOAL)
        if t >= change_at:
            reward_after_change += reward
        q[s][a] += alpha * (reward + gamma * max(q[s2]) * (not done) - q[s][a])
        if s not in known:                             # first visit: untried actions are modeled as
            known.append(s)                            # "stay put, reward 0" so planning can consider them
            for b in range(4):
                model[(s, b)] = (s, 0.0, False)
                last_tried[(s, b)] = 0
        model[(s, a)] = (s2, reward, done)
        last_tried[(s, a)] = t
        for _ in range(planning_steps):
            ps, pa = known[rng.randrange(len(known))], rng.randrange(4)
            ps2, pr, pdone = model[(ps, pa)]
            pr += kappa * math.sqrt(t - last_tried[(ps, pa)])            # the staleness bonus
            q[ps][pa] += alpha * (pr + gamma * max(q[ps2]) * (not pdone) - q[ps][pa])
        s = SHORT_START if done else s2
    return reward_after_change


def test_dyna_q_plus_finds_the_shortcut():
    plain = [shortcut_experiment(0.0, seed=seed) for seed in range(2)]
    plus = [shortcut_experiment(1e-3, seed=seed) for seed in range(2)]
    assert min(plus) > 1.15 * max(plain)
```

After the change, plain Dyna-Q keeps walking the long way around and collects about 165 goal rewards in the remaining 3,000 steps. Dyna-Q+ finds the new gap and collects about 225. The bonus has to be tuned. With $\kappa$ ten times smaller the agent behaves like plain Dyna-Q, and with $\kappa$ five times larger in this maze it spends nearly all its time visiting stale corners and almost never reaches the goal.

## Planning at decision time

Dyna plans in the background to improve a value table for all states. The other way to use a model is to wait until an action is needed and then spend the computation on **this state only**. The result of the planning is one decision. Most of it is thrown away afterward.

Decision-time planning makes sense when the state space is enormous and the agent will probably never see the same state twice (any board game past the opening), when there is time to think per move, and when mistakes are costly enough to justify the thinking.

### Rollouts

The simplest decision-time planner: for each legal action, take that action in the model and then play out the rest of the episode with some fixed, cheap **rollout policy** (even a uniformly random one), many times. Average the returns. Pick the action with the best average.

This is Monte Carlo estimation of $q_\pi(s, a)$ for the rollout policy $\pi$, at the current state only, followed by acting greedily. By the [policy improvement theorem](./dynamic-programming#policy-improvement), acting greedily with respect to $q_\pi$ gives a policy at least as good as $\pi$. So a rollout planner is **one step of policy improvement applied to the rollout policy**, computed on demand. It can play far better than the policy it rolls out with, and it never stores a value function. That sentence, "search is a policy improvement operator", is the key to AlphaZero later.

Its weakness is that it looks one move deep with care and is blind beyond that. Everything after the first action is the rollout policy's fault.

### Lookahead trees and the branching factor

To look deeper carefully, build a **tree**: the root is the current state, each edge is an action (and, in a stochastic environment, an outcome), each node is the state reached. A full tree of depth $d$ gives the exact $d$-step optimal decision by backing values up from the leaves, a Bellman optimality backup at each node.

The obstacle is size. If each state has $b$ legal actions (the **branching factor**), the tree has $b^d$ leaves at depth $d$. The AlphaGo paper quotes $b \approx 35$ and $d \approx 80$ for chess and $b \approx 250$, $d \approx 150$ for Go. That is about $10^{123}$ and $10^{360}$ move sequences. For scale, there are roughly $10^{80}$ atoms in the observable universe. No hardware improvement touches this. The only options are to make the tree **shallower** or **narrower**:

- **Reduce depth** by stopping early and substituting an estimate of the value for the subtree below. That estimate is exactly a value function $v(s)$, hand-written (classical chess engines) or learned (TD methods, AlphaGo). This is $n$-step bootstrapping again, with a tree in place of a single trajectory.
- **Reduce breadth** by not expanding every action: prune moves that provably cannot matter (alpha-beta), or sample moves in proportion to how promising they look (a policy, MCTS).

Every game-playing program is some combination of the two.

### Minimax and alpha-beta in brief

In a two-player zero-sum game the environment includes an opponent who is trying to minimize your return. **Minimax** handles this by alternating: at your nodes take the maximum over children, at the opponent's nodes the minimum. The value at the root is the outcome under best play by both sides. A compact way to write it, called negamax, uses the fact that a position's value for one player is the negative of its value for the other:

$$
v(s) = \max_a \big[ -v(\operatorname{result}(s, a)) \big]
$$

with $v$ always measured for the player about to move. Minimax visits $O(b^d)$ nodes in $O(bd)$ memory.

**Alpha-beta pruning** computes the same answer while skipping branches that cannot change it: once one reply is found that makes a move worse than an alternative already examined, the move's other replies need not be looked at. With good move ordering it examines about $b^{d/2}$ nodes, which doubles the depth reachable in the same time. Both algorithms, with a traced example and code, are in the [CS 6364 study guide](../coursework/cs-6364-artificial-intelligence#alpha-beta-pruning).

Alpha-beta with a strong hand-tuned evaluation function was the recipe that beat the world chess champion in 1997. It did not work for Go, for two reasons: the branching factor is far larger, and nobody could write a good evaluation function for Go positions by hand. The method that broke through replaces both ingredients with statistics.

Tic-tac-toe is small enough to solve outright, which makes it a good test bed: the exact minimax values below will referee the search algorithm of the next section.

```python
LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
EMPTY_BOARD = (0,) * 9                                 # cells 0..8, row by row; +1 is X, -1 is O


def ttt_winner(board):
    """+1 or -1 if that player has three in a row, 0 for a draw, None if the game is still going."""
    for a, b, c in LINES:
        if board[a] != 0 and board[a] == board[b] == board[c]:
            return board[a]
    return 0 if 0 not in board else None


def ttt_moves(board):
    return [i for i in range(9) if board[i] == 0]


def ttt_play(board, move, player):
    return board[:move] + (player,) + board[move + 1:]


@lru_cache(maxsize=None)
def ttt_minimax(board, player):
    """Exact value for the player about to move: +1 win, 0 draw, -1 loss (negamax)."""
    w = ttt_winner(board)
    if w is not None:
        return w * player
    return max(-ttt_minimax(ttt_play(board, m, player), -player) for m in ttt_moves(board))


def ttt_best_moves(board, player):
    """Every move that preserves the minimax value of the position."""
    values = {m: -ttt_minimax(ttt_play(board, m, player), -player) for m in ttt_moves(board)}
    return [m for m in values if values[m] == max(values.values())]


assert ttt_minimax(EMPTY_BOARD, 1) == 0                # perfect play from the start is a draw
assert ttt_minimax.cache_info().currsize == 5478       # every reachable position, each solved once
# After X opens in a corner, O has exactly one reply that does not lose: the center.
assert ttt_best_moves(ttt_play(EMPTY_BOARD, 0, 1), -1) == [4]
```

The memoization (`lru_cache`) is what makes this instant: tic-tac-toe has 5,478 reachable positions but 255,168 distinct complete games, because many move orders reach the same position. A table of solved positions is called a transposition table, and it is the game-tree version of [dynamic programming](../dsa/dynamic-programming).

Minimax search is backward induction on a zero-sum game tree; see [Game theory](../math/game-theory#minimax-search-is-backward-induction).

## Monte Carlo tree search

**Monte Carlo tree search (MCTS)** builds a lookahead tree **incrementally and selectively**, one simulated game at a time, and it needs no evaluation function: positions are valued by the average outcome of simulations that passed through them. The name is due to Coulom (2006), and the variant described here, UCT, to Kocsis and Szepesvari (2006).

### The four phases

The tree starts as a single root node for the current state. Each node stores two numbers: $N$, how many simulations have passed through it, and $W$, the total reward of those simulations. One **simulation** (also called an iteration or playout) has four phases.

<figure>
<svg viewBox="0 0 360 226" width="360" role="img" aria-label="Four small copies of the same search tree, one per phase. Selection: a path from the root down to a leaf is highlighted. Expansion: one new child is added below that leaf. Simulation: a dashed line runs from the new child down to a terminal outcome. Backup: arrows carry the outcome back up the highlighted path to the root.">
  <defs><marker id="mcts-arr" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0 0 L7 3.5 L0 7 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor">
    <path d="M90 8 V218 M180 8 V218 M270 8 V218" stroke-opacity="0.25"/>
    <path d="M48.1 46.3 L61.9 73.7 M22.8 86.7 L14.2 113.3 M138.1 46.3 L151.9 73.7 M112.8 86.7 L104.2 113.3 M228.1 46.3 L241.9 73.7 M202.8 86.7 L194.2 113.3 M318.1 46.3 L331.9 73.7 M292.8 86.7 L284.2 113.3" stroke-opacity="0.6"/>
    <path d="M41.9 46.3 L28.1 73.7 M27.2 86.7 L35.8 113.3 M131.9 46.3 L118.1 73.7 M117.2 86.7 L125.8 113.3 M128.0 127.0 L128.0 153.0 M221.9 46.3 L208.1 73.7 M207.2 86.7 L215.8 113.3 M218.0 127.0 L218.0 153.0" stroke-width="2.5"/>
    <circle cx="45" cy="40" r="7"/>
    <circle cx="25" cy="80" r="7"/>
    <circle cx="65" cy="80" r="7"/>
    <circle cx="12" cy="120" r="7"/>
    <circle cx="38" cy="120" r="7"/>
    <circle cx="135" cy="40" r="7"/>
    <circle cx="115" cy="80" r="7"/>
    <circle cx="155" cy="80" r="7"/>
    <circle cx="102" cy="120" r="7"/>
    <circle cx="128" cy="120" r="7"/>
    <circle cx="128" cy="160" r="7"/>
    <circle cx="225" cy="40" r="7"/>
    <circle cx="205" cy="80" r="7"/>
    <circle cx="245" cy="80" r="7"/>
    <circle cx="192" cy="120" r="7"/>
    <circle cx="218" cy="120" r="7"/>
    <circle cx="218" cy="160" r="7"/>
    <circle cx="315" cy="40" r="7"/>
    <circle cx="295" cy="80" r="7"/>
    <circle cx="335" cy="80" r="7"/>
    <circle cx="282" cy="120" r="7"/>
    <circle cx="308" cy="120" r="7"/>
    <circle cx="308" cy="160" r="7"/>
    <circle cx="128" cy="160" r="7" stroke-width="2.5"/>
    <path d="M218 167 V195" stroke-dasharray="3 3" stroke-width="1.5"/>
    <path d="M308 167 V195" stroke-dasharray="3 3" stroke-opacity="0.6"/>
    <path d="M299.0 72.0 L311.0 48.0" stroke-width="2" marker-end="url(#mcts-arr)"/>
    <path d="M305.2 111.4 L297.8 88.6" stroke-width="2" marker-end="url(#mcts-arr)"/>
    <path d="M308.0 151.0 L308.0 129.0" stroke-width="2" marker-end="url(#mcts-arr)"/>
  </g>
  <g fill="currentColor" stroke="none">
    <rect x="212" y="195" width="12" height="12"/>
    <rect x="302" y="195" width="12" height="12"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="45" y="18">Selection</text>
    <text x="135" y="18">Expansion</text>
    <text x="225" y="18">Simulation</text>
    <text x="315" y="18">Backup</text>
    <text x="116" y="164" text-anchor="end">new</text>
    <text x="230" y="205" text-anchor="start">result</text>
  </g>
</svg>
<figcaption>One MCTS simulation. Selection follows the tree policy down to a leaf, expansion adds one node, a simulation from that node produces a result, and the backup updates the statistics of every node on the path.</figcaption>
</figure>

1. **Selection.** Start at the root. While the current node has had all of its children added to the tree, pick one child by a rule that balances how good it looks against how little it has been tried, and move down. Stop on reaching a node with an untried move, or a terminal position.
2. **Expansion.** Add one new child to the tree for one of the untried moves.
3. **Simulation.** From the new child, play the game out to the end with a cheap default policy, typically uniformly random moves. Nothing from this playout is stored except its result.
4. **Backup.** Walk back up the path from the new child to the root. At every node on the path, add one to $N$ and add the result to $W$, counted from the point of view of the player who chose to move into that node.

Repeat for as many simulations as the time budget allows. Then play the move at the root with the **most visits**.

Two policies are at work. Inside the tree, where statistics exist, the **tree policy** (selection) uses them. Beyond the frontier, where nothing is known, the **default policy** (rollout) takes over. Every simulation pushes the frontier out by one node, and the node is added where the tree policy chose to go.

### UCT: a bandit at every node

The selection rule is the heart of the algorithm. At a node, choosing which child to descend into is a [multi-armed bandit](./bandits) problem: each child is an arm, pulling it means running one more simulation through it, and the payoff is the simulation's result. Descending always into the child with the best average so far would be the greedy mistake from [the exploration discussion](./td-and-q-learning#exploration): a good move with two unlucky early playouts would never be tried again.

**UCT** (upper confidence bounds applied to trees) applies the UCB rule at every node. From a parent with $N_p$ visits, pick the child $i$ maximizing

$$
\frac{W_i}{N_i} + c \sqrt{\frac{\ln N_p}{N_i}}
$$

The first term is the child's average result: exploitation. The second is an uncertainty bonus that is large for rarely tried children and shrinks as $N_i$ grows: exploration. The constant $c$ sets the balance. Children with $N_i = 0$ are tried first, which is the expansion phase.

Numbers make the tradeoff concrete. A parent has been visited 100 times. Child A has 60 visits and an average of 0.55. Child B has 5 visits and an average of 0.40. With $c = 1$:

- A: $0.55 + \sqrt{\ln 100 / 60} = 0.55 + 0.28 = 0.83$
- B: $0.40 + \sqrt{\ln 100 / 5} = 0.40 + 0.96 = 1.36$

B is selected even though its average is worse, because five playouts are not enough to trust that average. If B keeps returning 0.40 its bonus decays and A takes over again. Because of the $\ln N_p$ in the numerator, no child is ever abandoned completely: every move's bonus grows slowly while its siblings are being visited.

There is one difference from a plain bandit. The payoff distribution of each arm **changes over time**, because the subtree below the child is itself learning to choose better moves. Kocsis and Szepesvari showed that UCB still works under this drift: as simulations go to infinity, the probability of choosing a suboptimal move at the root goes to zero, and the root value converges to the minimax value. In practice convergence can be slow in positions with deep tactical traps, as the tests below show.

### Why the tree grows asymmetrically

Minimax to depth $d$ spends equal effort on every line, including the absurd ones. UCT's visit counts act as a budget allocation. A move that keeps producing good results gets selected more often, so more nodes are added beneath it, so the tree under it grows deeper, so its value estimate becomes more accurate. A bad move gets visited only at the slow logarithmic rate of the exploration bonus and its subtree stays shallow.

The same thing happens one level down, with the roles reversed: at the opponent's nodes the selection favors the replies that are best **for the opponent**. So the tree concentrates on the lines where both sides play well, which are the only lines that matter for the minimax value. The effective branching factor of the search is much smaller than $b$, without any explicit pruning rule and without a hand-written evaluation function.

Three other properties follow from the design. MCTS is **anytime**: stop it whenever the clock runs out and it has an answer, and more time gives a better one. It needs only a **sample model**: a way to apply a move and detect the end of the game. And it averages instead of taking a hard max or min, which makes it tolerant of noisy evaluations in a way minimax is not, at the price of being slow to see a single refuting line among many harmless ones.

### A complete implementation

MCTS with UCT for tic-tac-toe, with uniformly random rollouts. Rewards are 1 for a win, 0.5 for a draw and 0 for a loss, stored from the point of view of the player who moved into each node, so that a parent can simply maximize over its children.

```python
class SearchNode:
    __slots__ = ("board", "player", "parent", "move", "children", "untried", "visits", "wins")

    def __init__(self, board, player, parent=None, move=None):
        self.board, self.player = board, player        # player = who moves next from this position
        self.parent, self.move = parent, move          # move = the move that led here
        self.children = []
        self.untried = ttt_moves(board) if ttt_winner(board) is None else []
        self.visits = 0                                # N
        self.wins = 0.0                                # W, for the player who moved INTO this node


def uct_select(node, c):
    log_parent = math.log(node.visits)
    return max(node.children,
               key=lambda ch: ch.wins / ch.visits + c * math.sqrt(log_parent / ch.visits))


def mcts(board, player, simulations, rng, c=1.0):
    """Runs UCT from the given position and returns the root of the search tree."""
    root = SearchNode(board, player)
    for _ in range(simulations):
        node = root
        # 1. Selection: descend while every move here has already been expanded.
        while not node.untried and node.children:
            node = uct_select(node, c)
        # 2. Expansion: add one new child (skipped if the node is a finished game).
        if node.untried:
            move = node.untried.pop(rng.randrange(len(node.untried)))
            child = SearchNode(ttt_play(node.board, move, node.player), -node.player, node, move)
            node.children.append(child)
            node = child
        # 3. Simulation: uniformly random moves to the end of the game.
        sim_board, sim_player = node.board, node.player
        result = ttt_winner(sim_board)
        while result is None:
            sim_board = ttt_play(sim_board, rng.choice(ttt_moves(sim_board)), sim_player)
            sim_player = -sim_player
            result = ttt_winner(sim_board)
        # 4. Backup: credit every node on the path, each from its own mover's point of view.
        while node is not None:
            node.visits += 1
            mover = -node.player
            node.wins += 1.0 if result == mover else (0.5 if result == 0 else 0.0)
            node = node.parent
    return root


def mcts_move(board, player, simulations, rng):
    root = mcts(board, player, simulations, rng)
    return max(root.children, key=lambda ch: ch.visits).move       # most visited, not highest average


# The worked UCT example: the rarely tried child wins the selection.
_a = 0.55 + math.sqrt(math.log(100) / 60)
_b = 0.40 + math.sqrt(math.log(100) / 5)
assert round(_a, 2) == 0.83 and round(_b, 2) == 1.36 and _b > _a
```

Each simulation costs $O(d \cdot b)$ for selection (a scan over at most $b$ children at each of at most $d$ levels) plus the rollout, and adds at most one node, so memory is $O(\text{simulations})$.

The final move is the most visited child, not the child with the highest average. A child with 3 visits and a lucky average of 0.9 is not better than one with 800 visits and 0.7, and the visit count is the search's own verdict on where it was worth looking.

Now the tests. The exact solver from the previous section acts as referee.

```python
def play_mcts_vs_perfect(mcts_side, simulations, rng):
    """One game: MCTS against an opponent that plays a random minimax-optimal move."""
    board, player = EMPTY_BOARD, 1
    while ttt_winner(board) is None:
        if player == mcts_side:
            move = mcts_move(board, player, simulations, rng)
        else:
            move = rng.choice(ttt_best_moves(board, player))
        board, player = ttt_play(board, move, player), -player
    return ttt_winner(board) * mcts_side               # +1 MCTS won, 0 draw, -1 MCTS lost


def test_mcts_finds_tactics():
    rng = random.Random(0)
    # X to move can win at once by completing the top row at cell 2.
    win_now = (1, 1, 0,
               -1, -1, 0,
               0, 0, 0)
    assert mcts_move(win_now, 1, 300, rng) == 2
    # O to move must block the same threat at cell 2, or lose immediately.
    must_block = (1, 1, 0,
                  0, -1, 0,
                  0, 0, 0)
    assert mcts_move(must_block, -1, 300, rng) == 2
    # The hardest decisions are the replies to X's first move: several look fine to random
    # playouts but lose to a trap a few moves deep. With enough simulations MCTS avoids them.
    for opening in (0, 1, 4):                          # corner, edge, center
        after = ttt_play(EMPTY_BOARD, opening, 1)
        assert mcts_move(after, -1, 3000, rng) in ttt_best_moves(after, -1)


def test_mcts_never_loses_to_perfect_play():
    rng = random.Random(1)
    results = [play_mcts_vs_perfect(side, 2500, rng) for side in (1, -1, 1, -1)]
    assert results == [0, 0, 0, 0]                     # the best possible against a perfect opponent


def test_mcts_tree_is_asymmetric():
    rng = random.Random(0)
    after = ttt_play(EMPTY_BOARD, 0, 1)                # X took a corner; only the center holds for O
    root = mcts(after, -1, 3000, rng)
    visits = {ch.move: ch.visits for ch in root.children}
    assert max(visits, key=visits.get) == 4
    assert visits[4] > 5 * min(visits.values())        # effort is concentrated, not spread evenly
    assert visits[4] > 3000 / 8                        # far more than an even share of the budget
```

In the last test, 1,910 of the 3,000 simulations went through the one correct reply and 74 through the least promising one. A uniform search would have given each of the eight replies 375.

The simulation counts in the tests are not arbitrary. With a few hundred simulations per move this implementation wins tactical positions reliably but sometimes chooses a losing reply to the opening move, because uniformly random playouts rate the losing replies within a few percent of the correct one and the trap that separates them is several moves deep. Two lessons generalize from that. The quality of MCTS depends heavily on the quality of what happens below the frontier. And random rollouts are a weak, noisy evaluator. Replacing them is where the next section starts.

## AlphaGo to AlphaZero

Plain UCT with random rollouts took computer Go from weak to strong amateur level between 2006 and 2015. Two things limited it. Selection treats every untried move as equally worth trying, which wastes simulations when there are 250 moves and three of them are sensible. And random playouts are a crude estimate of who is winning. AlphaGo replaced both with neural networks.

### AlphaGo: networks inside the search

AlphaGo (Silver et al., 2016) used:

- A **policy network** $p(a \mid s)$: a convolutional network that takes the board and outputs a probability for each move. It was first trained by supervised learning to predict expert moves on about 30 million positions from human games, reaching 57% accuracy, and then improved by policy-gradient self-play ([Policy gradients](./policy-gradients)).
- A **value network** $v(s)$: a network that takes the board and outputs the expected outcome. It was trained by regression on 30 million positions, each taken from a different self-play game so that the training examples were not correlated.
- A **fast rollout policy**: a small linear model, far less accurate than the policy network but about a thousand times faster, for playing simulations to the end.

These slot into MCTS at exactly the two weak points:

- **The policy network becomes a prior for selection.** Each edge stores a prior probability $P(s, a)$ from the network, and moves the network likes are explored first and most.
- **The value network evaluates leaves.** A newly expanded position is scored by a mix of the value network's output and the result of one fast rollout, weighted equally in the published version.

The distributed version beat the European champion Fan Hui 5 games to 0 in October 2015, the first time a program had beaten a professional at even strength on a full board, and a later version beat Lee Sedol 4 games to 1 in March 2016.

### PUCT: selection with a prior

The selection rule that uses the prior is usually called **PUCT**. At a node $s$, choose the action maximizing

$$
Q(s, a) + c_{\text{puct}}\; P(s, a)\; \frac{\sqrt{\sum_b N(s, b)}}{1 + N(s, a)}
$$

$Q(s, a)$ is the mean value of simulations that took action $a$ from $s$. The bonus has the same shape as UCT's (large when the edge has few visits relative to its parent) with two changes. It is **multiplied by the prior**, so at equal visit counts a move the policy network gives 40% gets a bonus forty times that of a move it gives 1%. And it decays as $1/(1 + N)$ instead of $1/\sqrt{N}$, so the prior dominates early and the measured value $Q$ dominates once an edge has real evidence. Because of the $1 + N$ in the denominator, the rule is defined for unvisited edges, so there is no "try everything once" phase. With 250 legal moves and a few hundred simulations, most moves are never tried at all, which is the point.

The prior narrows the tree. The value network cuts it short. Together they make a search of tens of thousands of positions per second competitive, where classical engines examine tens of millions. For AlphaZero in chess the paper reports about 80 thousand positions per second against roughly 70 million for the alpha-beta engine Stockfish.

### AlphaGo Zero and AlphaZero: search as the teacher

AlphaGo Zero (Silver et al., 2017) removed everything human and most of the machinery:

- **No human games.** Training starts from random play.
- **One network with two heads**, $f_\theta(s) = (\mathbf{p}, v)$: a move distribution and a value.
- **No rollouts.** Leaves are evaluated by the value head alone.
- Raw stone positions as input, with no hand-designed features.

What replaced the human data is the loop this chapter has been building toward. Recall generalized policy iteration from [Dynamic programming](./dynamic-programming#generalized-policy-iteration): alternate evaluating a policy and improving it. In AlphaGo Zero:

- **Search is the improvement operator.** Given the network's prior $\mathbf{p}$ and value $v$, running MCTS produces visit counts at the root. Normalized, they form a distribution $\boldsymbol{\pi}$ over moves that is **better than $\mathbf{p}$**: it is what the raw policy becomes after looking ahead. This is the rollout-improves-the-rollout-policy fact from earlier, with a much stronger search.
- **Self-play is the evaluation.** Playing a game to the end with moves drawn from $\boldsymbol{\pi}$ produces the outcome $z \in \{-1, +1\}$, a Monte Carlo sample of the value of every position in the game.
- **The network distills both.** It is trained so that $\mathbf{p}$ moves toward $\boldsymbol{\pi}$ and $v$ moves toward $z$:

$$
\ell = (z - v)^2 \;-\; \boldsymbol{\pi}^{\top} \log \mathbf{p} \;+\; c\,\lVert \theta \rVert^2
$$

Squared error for the value, [cross-entropy](../math/information-theory) for the policy, and weight decay. Then the improved network guides the next round of search, which is stronger because its prior and value are better, which yields better targets.

```text
AlphaZero training loop:
    initialize network f with random weights
    repeat:
        self-play: for each move of each game,
            run MCTS from the current position (PUCT; leaves evaluated by f, no rollouts)
            pi <- root visit counts, normalized
            store (position, pi); play a move sampled from pi
        at the end of each game, label every stored position with the outcome z
            (from the point of view of the player to move there)
        train f on stored (position, pi, z): policy head toward pi, value head toward z
```

The search does two different jobs here. During training it is a **teacher**: it produces targets better than the network's own output, and the network learns to produce them directly. What took 1,600 simulations to find becomes something the network sees at a glance, so the next search starts from a higher floor. At play time it is an **amplifier**: the final system still searches, and is much stronger with search than the raw network alone.

To keep self-play from collapsing into one line of play, moves in the opening are sampled in proportion to visit counts instead of picking the maximum, and random noise drawn from a [Dirichlet distribution](../math/distributions) is mixed into the prior at the root so that every move has some chance of being examined.

Results: AlphaGo Zero used 1,600 simulations per move in self-play and, after 72 hours of training, beat the version that had defeated Lee Sedol by 100 games to 0. **AlphaZero** (Silver et al., 2017 preprint, published in Science in 2018) applied the same algorithm, with 800 simulations per move and no game-specific tuning, to chess, shogi and Go, and within a day of training defeated a champion program in each. It also simplified the loop: there is no separate "best player" that new networks must beat, only one network updated continually.

### AlphaZero in miniature

The loop is small enough to run on a toy. The game is single-pile Nim: 14 stones, each player in turn takes 1, 2 or 3, and whoever takes the last stone wins. The known solution is to leave the opponent a multiple of 4, so a pile that is a multiple of 4 is lost for the player to move. The "network" is two tables: policy logits and a value per pile size. Everything else is the real algorithm: PUCT search with the value table at the leaves and no rollouts, self-play with moves sampled from the visit counts, a cross-entropy step toward the search distribution and a squared-error step toward the outcome.

```python
NIM_PILE = 14


def nim_policy(logits, pile):
    """Softmax over taking 1, 2 or 3 stones, with illegal moves masked out."""
    z = np.exp(logits - logits.max())
    z[pile:] = 0.0                                     # cannot take more stones than remain
    return z / z.sum()


def puct_search(pile, logits, value, simulations, c_puct=1.5):
    """AlphaZero-style search. Returns the root visit distribution over taking 1, 2 or 3."""
    visits, total_value, expanded = {}, {}, set()

    def simulate(s):
        """Value of pile s for the player about to move; updates statistics on the way back up."""
        if s == 0:
            return -1.0                                # the opponent just took the last stone
        if s not in expanded:
            expanded.add(s)
            return float(value[s])                     # leaf: ask the value table, no rollout
        prior = nim_policy(logits[s], s)
        n_parent = sum(visits.get((s, a), 0) for a in range(3))
        best, best_score = 0, -math.inf
        for a in range(min(3, s)):
            n = visits.get((s, a), 0)
            q = total_value[(s, a)] / n if n else 0.0
            score = q + c_puct * prior[a] * math.sqrt(n_parent + 1) / (1 + n)       # PUCT
            if score > best_score:
                best, best_score = a, score
        v = -simulate(s - (best + 1))                  # the child's value belongs to the opponent
        visits[(s, best)] = visits.get((s, best), 0) + 1
        total_value[(s, best)] = total_value.get((s, best), 0.0) + v
        return v

    for _ in range(simulations):
        simulate(pile)
    counts = np.array([visits.get((pile, a), 0) for a in range(3)], dtype=float)
    return counts / counts.sum()


def nim_self_play_training(games=200, simulations=30, lr=0.3, seed=0):
    rng = np.random.default_rng(seed)
    logits = np.zeros((NIM_PILE + 1, 3))               # the "policy head": uniform to begin with
    value = np.zeros(NIM_PILE + 1)                     # the "value head": knows nothing
    for _ in range(games):
        pile, history = int(rng.integers(1, NIM_PILE + 1)), []
        while pile > 0:
            pi = puct_search(pile, logits, value, simulations)
            history.append((pile, pi))
            pile -= int(rng.choice(3, p=pi)) + 1       # play a move sampled from the search
        z = 1.0                                        # whoever moved last took the last stone and won
        for s, pi in reversed(history):
            logits[s] += lr * (pi - nim_policy(logits[s], s))      # cross-entropy step toward pi
            value[s] += lr * (z - value[s])                        # squared-error step toward z
            z = -z                                                 # the other player moved before that
    return logits, value


def test_search_improves_on_the_prior():
    # Untrained tables: the prior is uniform and the value is 0 everywhere. With 3 stones left,
    # taking all 3 wins on the spot, and search alone finds that from the rules of the game.
    pi = puct_search(3, np.zeros((NIM_PILE + 1, 3)), np.zeros(NIM_PILE + 1), simulations=30)
    assert pi[2] > 0.6 > 1 / 3


def test_self_play_distills_search_into_the_policy():
    logits, value = nim_self_play_training()
    for pile in range(1, NIM_PILE + 1):
        if pile % 4:                                   # winnable: the raw policy, with NO search,
            best = int(np.argmax(nim_policy(logits[pile], pile))) + 1      # leaves a multiple of 4
            assert best == pile % 4
            assert value[pile] > 0.5
        else:                                          # lost against best play, and the value knows it
            assert value[pile] < -0.5
```

After 200 self-play games the policy table alone, with no search at all, plays every winnable pile correctly, and the value table has the right sign everywhere. Watching the order in which it learns is instructive. At first search only helps near the end of the game, where simulations hit real terminal outcomes. Those results train the values of small piles. Searches from larger piles then bottom out on accurate values of small piles, and so on upward. Knowledge flows backward from the end of the game exactly as in the Dyna maze, carried by search instead of by replayed transitions.

### MuZero: planning in a learned model

AlphaZero needs the rules: every step of its search asks a perfect simulator for the next position. **MuZero** (Schrittwieser et al., published in Nature in 2020) removes that requirement by learning the model too, and plans inside it. It has three learned functions:

- **Representation** $h$: maps the observations so far to a hidden state $s^0$.
- **Dynamics** $g$: maps a hidden state and an action to the next hidden state and a predicted reward, $(s^{k-1}, a^k) \mapsto (r^k, s^k)$.
- **Prediction** $f$: maps a hidden state to a policy and a value, $s^k \mapsto (\mathbf{p}^k, v^k)$.

The search is AlphaZero's, with $g$ in place of the simulator: the root is $h(\text{observations})$, each edge applies $g$, and each new node is evaluated with $f$. The tree is built entirely from hidden states. The real environment is consulted only at the root.

The important design choice is **what the model is trained to predict**. It is not trained to reconstruct the next observation. The model is unrolled for a few steps (five in the paper) along the actions that were really taken, and at each step its outputs are trained to match three things: the reward that was observed, the policy that search produced at that point, and the value target (the final outcome in board games, an $n$-step return in Atari). The hidden state is free to represent anything that makes those predictions come out right. A model of Atari that had to predict every pixel would spend its capacity on backgrounds and score digits. MuZero's model only has to be right about what matters for planning: rewards, values and good moves. This is sometimes called a **value-equivalent** model.

With no knowledge of the rules, MuZero matched AlphaZero in chess and shogi and slightly exceeded it in Go (using 800 simulations per move), and with 50 simulations per move it set a new state of the art across the 57-game Atari benchmark, a visually complex domain where earlier model-based methods had lagged behind model-free ones.

## World models for continuous control

Board games have discrete moves and a search tree. A robot has continuous actions (torques), continuous states, and no rules to consult. Model-based control there takes a different shape, but the two ingredients are the same: learn a model, then plan with it at decision time or in the background.

**Model-predictive control (MPC)** is decision-time planning for continuous actions. At every step: use the model to find a good sequence of the next $H$ actions, execute only the **first** one, observe the real next state, and plan again from there. Replanning at every step is what makes it robust. The model's errors only have $H$ steps in which to accumulate, and each new plan starts from where the system really is, not from where the model predicted it would be.

**The cross-entropy method (CEM)** is a simple way to find that action sequence when the model is a black box. Keep a Gaussian distribution over action sequences. Sample a population of sequences, score each by simulating it in the model, keep the best few (the elites), refit the Gaussian to the elites, and repeat a few times. It is a search that narrows a distribution instead of growing a tree. PETS (Chua et al., 2018) combined CEM-based MPC with an ensemble of probabilistic neural network models, so that plans are scored under the model's uncertainty instead of one confident guess, and reached the performance of model-free methods on several control benchmarks with far fewer environment steps.

**Dreamer** (Hafner et al., 2020) is the background-planning counterpart, a deep descendant of Dyna. It learns a world model that compresses images into a compact latent state and predicts forward in that latent space. An actor and a critic are then trained entirely on trajectories **imagined** by the model, and because the model is a differentiable network, gradients of the predicted values can be propagated back through the imagined steps into the actor. The real environment is used only to collect data for the model. At decision time the agent just runs its actor, with no planning cost.

The example below puts the pieces together with NumPy on a toy system. A cart is pushed along a track against air drag, which is quadratic in speed. The agent fits a **linear** model to random transitions by [least squares](../ml/linear-models). The model is deliberately too simple: accurate for one step, wrong about drag at speed. The code then measures how the error compounds, and compares executing one long plan blindly against MPC.

```python
CART_DT = 0.1


def cart_true_dynamics(x, u):
    """The real system: x = (position, velocity), force u in [-1, 1], quadratic drag. Batched."""
    pos, vel = x[..., 0], x[..., 1]
    new_vel = vel + CART_DT * (2.0 * u - 1.5 * vel * np.abs(vel))
    return np.stack([pos + CART_DT * vel, new_vel], axis=-1)


def fit_cart_model(samples=500, seed=0):
    """Least-squares fit of next_state = [position, velocity, force, 1] @ W from random transitions."""
    rng = np.random.default_rng(seed)
    x = rng.uniform([-2, -1.5], [2, 1.5], size=(samples, 2))
    u = rng.uniform(-1, 1, size=samples)
    inputs = np.column_stack([x, u, np.ones(samples)])
    W, *_ = np.linalg.lstsq(inputs, cart_true_dynamics(x, u), rcond=None)
    return W


def cart_model_dynamics(W, x, u):
    u = np.asarray(u, dtype=float)
    return np.concatenate([x, u[..., None], np.ones_like(u)[..., None]], axis=-1) @ W


def model_rollout_error(W, horizon, trials=200, seed=1):
    """Average gap between model and reality after `horizon` steps of the same random actions."""
    rng = np.random.default_rng(seed)
    x_true = x_model = np.zeros((trials, 2))
    for u in rng.uniform(-1, 1, size=(horizon, trials)):
        x_true, x_model = cart_true_dynamics(x_true, u), cart_model_dynamics(W, x_model, u)
    return float(np.linalg.norm(x_true - x_model, axis=1).mean())


def cem_plan(W, x0, horizon, rng, target=1.0, population=64, elites=8, iterations=4):
    """Cross-entropy method over action sequences, scored inside the learned model."""
    mean, std = np.zeros(horizon), np.ones(horizon)
    for _ in range(iterations):
        plans = np.clip(mean + std * rng.normal(size=(population, horizon)), -1, 1)
        x, cost = np.tile(x0, (population, 1)), np.zeros(population)
        for t in range(horizon):
            x = cart_model_dynamics(W, x, plans[:, t])             # imagine all plans at once
            cost += (x[:, 0] - target) ** 2 + 0.1 * x[:, 1] ** 2   # be at the target, and at rest
        best = plans[np.argsort(cost)[:elites]]
        mean, std = best.mean(axis=0), best.std(axis=0) + 1e-3     # refit to the elites
    return np.clip(mean, -1, 1)


def drive_cart_open_loop(W, steps=60, seed=0):
    """Plan all 60 steps once in the model, then execute blindly. Returns (imagined, real) end states."""
    rng = np.random.default_rng(seed)
    plan = cem_plan(W, np.zeros(2), steps, rng, population=256, elites=16, iterations=10)
    x_model = x_real = np.zeros(2)
    for u in plan:
        x_model, x_real = cart_model_dynamics(W, x_model, u), cart_true_dynamics(x_real, u)
    return x_model, x_real


def drive_cart_mpc(W, steps=60, horizon=15, seed=0):
    """Replan a short horizon at every step from the real state; execute only the first action."""
    rng = np.random.default_rng(seed)
    x = np.zeros(2)
    for _ in range(steps):
        x = cart_true_dynamics(x, cem_plan(W, x, horizon, rng)[0])
    return x


def test_model_error_compounds_and_mpc_contains_it():
    W = fit_cart_model()
    one, forty = model_rollout_error(W, 1), model_rollout_error(W, 40)
    assert one < 0.01 and forty > 0.3 and forty > 100 * one      # tiny per step, large over 40 steps
    imagined, real = drive_cart_open_loop(W)
    assert abs(imagined[0] - 1.0) < 0.1                # in the model, the long plan arrives on target
    assert abs(real[0] - 1.0) > 0.5                    # in reality, it misses by a wide margin
    assert abs(drive_cart_mpc(W)[0] - 1.0) < 0.05      # the same wrong model, replanned every step
```

The one-step prediction error is under 0.002, and the same model is off by about 0.4 after 40 steps. The 60-step plan looks perfect to the model, which imagines the cart parked at position 1.0. Executed for real, the cart ends up near 1.9: the plan drove hard, the model overestimated drag at that speed, and the cart overshot. MPC with the identical model ends within 0.05 of the target, because every 15-step plan begins from the true state and only its first action is ever trusted.

## Tree search over language model outputs

The same structure appears when a language model solves a multi-step problem, and seeing it as search explains both why it helps and why it is expensive. [RL for language models](./rl-for-llms#text-generation-is-an-mdp) set up the MDP: the state is the text so far, an action extends it, and the transition is deterministic and known. So the **model of the environment is free**. Appending text is the simulator, and any earlier state can be restored exactly by keeping its text. What is missing is the other half of AlphaZero: a good value function.

| Search concept | Board game | Language model reasoning |
|---|---|---|
| State | Board position | A partial solution: the problem plus the steps written so far |
| Action | A move | The next "thought": a reasoning step, an equation, a line of code, a tool call |
| Policy prior | Policy network | The LLM itself, sampled several times to propose candidate next steps |
| Value | Value network or rollout | A verifier, a process reward model, or the LLM asked to rate the partial solution |
| Terminal reward | Win or loss | The final answer checked: tests pass, the proof checks, the answer matches |

A single chain of reasoning is a greedy rollout of the policy with no lookahead. If each step is right with probability $p$, a chain of $L$ steps is right with probability about $p^L$: with $p = 0.9$ and $L = 20$, about 12%. An early mistake cannot be undone, because left-to-right generation never backtracks.

**Tree of Thoughts** (Yao et al., 2023) makes the tree explicit. At each node the model proposes several candidate next steps, a second prompt asks the model to evaluate each resulting partial solution, and a classical search (breadth-first with a beam, or depth-first with backtracking) decides which to extend. On the Game of 24 puzzle the paper reports 74% of problems solved against 4% for chain-of-thought prompting with the same model. Later methods such as RAP (Hao et al., 2023) and LATS (Zhou et al., 2023) use MCTS itself, with UCT selection over thoughts and with value estimates from the language model's own judgment or from feedback from an external environment.

The evaluator is the crux. A **process reward model** (PRM) is a model trained to score partial solutions step by step, the direct analog of a value network. A **verifier** such as a test suite or proof checker gives a trustworthy signal but usually only at the end. Both, and the simpler alternatives that need no tree (sampling many complete answers and voting or picking the best), are covered in [Prompting, reasoning and test-time compute](../llms/prompting-and-test-time-compute). [Planning, memory and multi-agent setups](../agents/planning-memory-multi-agent) discusses where such search sits inside an agent loop.

The toy below isolates the role of the evaluator. A solution needs 10 steps. The "LLM" gets each step right with probability 0.7. Two strategies spend the same budget of 90 step generations: nine independent complete attempts with a perfect check at the end, or a beam search that keeps the 3 best partial solutions and tries 3 extensions of each, guided by a value estimate with adjustable noise.

```python
def independent_chains(chains, length, p_step, rng):
    """Sample whole solutions separately; succeed if any one is correct from start to finish."""
    return any(all(rng.random() < p_step for _ in range(length)) for _ in range(chains))


def beam_search_with_value(width, branch, length, p_step, noise, rng):
    """Keep `width` partial solutions, extend each `branch` ways, keep those the evaluator scores highest."""
    beam = [True]                                      # True = this partial solution is still correct
    for _ in range(length):
        candidates = [ok and rng.random() < p_step for ok in beam for _ in range(branch)]
        candidates.sort(key=lambda ok: (1.0 if ok else 0.0) + rng.gauss(0, noise), reverse=True)
        beam = candidates[:width]
    return any(beam)


def search_success_rate(strategy, trials=1000, seed=0, **settings):
    rng = random.Random(seed)
    return sum(strategy(rng=rng, **settings) for _ in range(trials)) / trials


def test_tree_search_is_only_as_good_as_its_evaluator():
    single = search_success_rate(independent_chains, chains=1, length=10, p_step=0.7)
    nine = search_success_rate(independent_chains, chains=9, length=10, p_step=0.7)
    beam = {noise: search_success_rate(beam_search_with_value, width=3, branch=3, length=10,
                                       p_step=0.7, noise=noise)
            for noise in (0.3, 1.0, 5.0)}
    assert single < 0.06                               # 0.7 ** 10 is about 0.03
    assert 0.15 < nine < 0.32                          # nine tries with a final check: about 0.23
    assert beam[0.3] > 0.9                             # a sharp evaluator turns 3% into over 90%
    assert beam[0.3] > beam[1.0] > beam[5.0]           # and the advantage decays with evaluator noise
    assert beam[5.0] < nine                            # a useless evaluator is worse than not searching
```

With an accurate evaluator, the tree catches each error at the step where it happens and solves over 90% of problems from a policy that solves 3% in one pass. With a useless evaluator the same search does worse than nine independent tries, since it has no final check to fall back on and spent its budget on guidance that was noise.

**Why it is expensive.** In a board game a node evaluation is one forward pass of a network, and a rollout policy can be microseconds per move. Here every node costs at least one LLM call to propose a step and often another to evaluate it, each of which is hundreds or thousands of tokens generated ([Inference](../llms/inference)). A search with a few hundred nodes can cost a few hundred times a single answer, and there is no cheap default policy to run playouts with: the cheapest rollout is the model itself.

**When it pays:**

- The problem decomposes into steps and partial solutions can be judged before the end.
- The evaluator is reliable. An exact verifier is ideal. A learned or self-assessed value is the weak link, and search will exploit its mistakes exactly as a planner exploits a wrong model.
- A single pass has a low success rate, so there is a lot to gain.
- The answer is worth far more than the compute: a proof, a hard bug, a long plan. For questions a model answers correctly in one pass, search adds cost and nothing else.

There is also a training-time version of the story, parallel to AlphaZero's distillation. Search or heavy sampling finds solutions the raw model would not produce in one pass, a verifier confirms them, and the model is trained on the successes so that next time it finds them without the search. Training reasoning models with [verifiable rewards](./rl-for-llms#verifiable-rewards-for-reasoning) follows that pattern, with sampling in place of an explicit tree.

## Tradeoffs

**When model-based methods win.**

- Real experience is expensive, slow or risky, and computation is cheap: robotics, healthcare, industrial control.
- A perfect model already exists: board games, puzzles, anything with rules or a fast exact simulator. Then there is no model bias at all and the only question is how to search.
- The dynamics are simpler than the optimal policy. Physics is often easier to learn than the control law that exploits it, and one learned model can serve many reward functions.
- The task or the world changes. Replanning with an updated model is immediate, while a model-free value function has to be relearned from new experience.

**When model-free methods win.**

- The dynamics are harder to predict than the right action is to learn. Predicting every pixel of a cluttered scene is hard. "Move toward the door" is easy.
- A cheap simulator makes experience nearly free, so sample efficiency is not the bottleneck.
- Actions must be chosen in microseconds with no time to plan.

**Compounding model error.** A model with a small one-step error does not have a small $H$-step error. Each predicted state is fed back in as the next input, so the errors accumulate, and after a few steps the model is being queried on states slightly unlike anything it was trained on, where it is less accurate still. The cart example showed a factor of about 250 between 1 step and 40. The same mechanism makes behavior cloning drift, as discussed in [Imitation learning and offline RL](./imitation-and-offline-rl). The standard defenses all appeared above:

- **Keep rollouts short** and bootstrap from a learned value at the end. MBPO (Janner et al., 2019) generates only short imagined rollouts branching from real states, for exactly this reason. This is the $n$-step tradeoff again: a short model rollout plus a value estimate trades model error against value error.
- **Replan often** from the true state (MPC).
- **Know what the model does not know.** Ensembles, and penalties or bonuses based on their disagreement.
- **Model only what matters** for decisions (MuZero), instead of everything observable.

**Compute at decision time.** Background planning (Dyna, Dreamer) moves cost to training and leaves a fast reactive policy. Decision-time planning (MPC, MCTS) pays at every single action and in exchange gets a better decision at the states that occur. AlphaZero-style systems do both, and the published results use hundreds to thousands of network evaluations per move. Whether that is affordable depends entirely on how much time a move is allowed and what a mistake costs.

| Method | Model | When it plans | What limits it |
|---|---|---|---|
| Q-learning, PPO | None | Never | Real experience |
| Dyna | Learned table or network | Background | Model error |
| MPC with CEM | Learned or given | Decision time | Model error, compute per action |
| UCT | Given | Decision time | Rollout quality, compute per move |
| AlphaZero | Given | Both | Training compute |
| MuZero | Learned latent | Both | Training compute |

## Common traps

- **Thinking model-based means the model is given.** Dynamic programming and AlphaZero are given one. Dyna, Dreamer and MuZero learn theirs.
- **Assuming a larger $n$ or $\lambda$ is always better.** The error curve is U-shaped. Longer returns reduce bias and add variance, and with eligibility traces a step size that was stable at $\lambda = 0$ can diverge at $\lambda$ near 1.
- **Using $n$-step targets off-policy without correction.** The intermediate rewards came from the behavior policy's actions. Q-learning's one-step target avoids the issue, and multi-step targets reintroduce it.
- **Trusting a model far from its data.** A planner optimizes against the model and will find its errors. Long imagined rollouts and unvisited regions are where the plan looks best and is worth least.
- **Believing a stale model.** Without a reason to re-check, an agent never discovers that the world improved. Exploration must be aimed at the model's blind spots, not only at uncertain values.
- **Picking the MCTS move by highest average instead of most visits.** A barely explored child can have a lucky average.
- **Getting the sign wrong in the backup.** In a two-player game the result must be credited from the point of view of the player who made the move into each node. Flipping it makes the search look for the opponent's best moves and play them.
- **Expecting UCT with random rollouts to be tactically sharp.** It converges to minimax in the limit, but a narrow refutation hidden among many harmless replies is averaged away for a long time.
- **Calling AlphaZero "MCTS plus a neural network" and stopping there.** The essential part is the loop: search produces better targets than the network, and the network is trained toward them.
- **Thinking MuZero learns to predict observations.** Its model is trained only to predict rewards, values and search policies.
- **Running tree search over LLM outputs with a weak evaluator.** The search amplifies whatever the value signal says, including its mistakes, and costs many times a single answer.

## Explain it simply

Think about how you would learn your way around a new city. One way is pure habit: walk around for months, and remember which turns tended to get you home quickly. That works and takes a long time. The other way is to draw a map as you go. Once you have a map, a single discovery ("this bridge is closed") changes many routes at once without walking any of them, and you can sit at home in the evening tracing routes with your finger to get better while your feet rest. That evening practice on the map is Dyna. The danger is a wrong map: if it shows a bridge that is not there, your careful plan walks you into the river, and the longer the route you plan without looking up, the more wrong it gets. So you plan a short way, take a step, look around and plan again.

A chess player thinking "if I go here, she goes there, then I go there" is doing the other kind of planning: using the rules to look ahead from the position on the board right now. Nobody can look at every possibility, since there are more chess games than atoms in the universe. Monte Carlo tree search looks ahead the way a sensible person does: try many quick imagined games, keep count of which first moves tend to work out, spend more of your thinking on the moves that are looking good, and still check on the neglected ones now and then in case you misjudged them. AlphaZero adds intuition. A neural network suggests which moves are worth considering and judges positions at a glance, so the search wastes little time. Then the trick that makes it improve: after thinking hard about a position, it trains its intuition to match the conclusion it reached by thinking. Next time the intuition is better, so the thinking goes further. Repeated millions of times against itself, starting from random moves, that loop reaches superhuman play. A language model working on a hard problem can do the same thing with steps of reasoning in place of moves, as long as something reliable can tell it which partial solutions are promising.

## Practice questions

1. What two functions make up a model of an MDP? What is the difference between a distribution model and a sample model, and which does MCTS need?
2. Write the $n$-step return. With $\gamma = 0.5$, rewards $R_{t+1} = 2$, $R_{t+2} = 4$, and estimates $V(S_{t+1}) = 10$, $V(S_{t+2}) = 8$, compute the one-step and two-step targets.
3. Explain why increasing $n$ lowers the bias of the target and raises its variance. Why is the best $n$ usually intermediate?
4. What does an eligibility trace store, and how does TD($\lambda$) use it? What do $\lambda = 0$ and $\lambda = 1$ correspond to?
5. In Dyna-Q, what three things happen on each real time step? Why does a Dyna agent need far fewer real steps than Q-learning in the second episode of a maze task?
6. A shortcut opens in an environment a Dyna-Q agent has already solved. Why might it never find the shortcut, and what does Dyna-Q+ change?
7. Name the four phases of one MCTS simulation and say what each does.
8. A node has 200 visits. Child A has 150 visits with mean 0.60 and child B has 10 visits with mean 0.45. Using UCT with $c = 1$, which child is selected? Why is the final move chosen by visit count?
9. How does PUCT differ from UCT, and what do the policy network and value network each replace in plain MCTS?
10. In what sense is MCTS a "policy improvement operator" in AlphaZero? State what the policy head and value head are trained toward.
11. What are MuZero's three functions, and what is its model trained to predict? Why does it not reconstruct observations?
12. A learned model has a one-step error of 1%. Why can a 50-step plan made with it be badly wrong, and what are three ways to limit the damage? How does the same reasoning apply to tree search over LLM outputs with a learned evaluator?

::: details Answers
1. A transition model $p(s' \mid s, a)$ and a reward model $r(s, a)$. A distribution model returns the full probabilities of every outcome. A sample model returns one sampled outcome, like a simulator. MCTS needs only a sample model: it must be able to apply a move and tell when the game is over.
2. $G_{t:t+n} = R_{t+1} + \gamma R_{t+2} + \dots + \gamma^{n-1} R_{t+n} + \gamma^n V(S_{t+n})$. One-step: $2 + 0.5 \times 10 = 7$. Two-step: $2 + 0.5 \times 4 + 0.25 \times 8 = 6$.
3. Bias comes from the bootstrapped estimate $V(S_{t+n})$, which is multiplied by $\gamma^n$ and preceded by $n$ real rewards, so its influence shrinks with $n$. Variance comes from the real rewards, each a random draw, and there are $n$ of them. Small $n$ learns slowly because information moves back only $n$ states per update and the targets inherit the estimates' errors. Large $n$ gives noisy targets. The total error is lowest in between.
4. A trace $z(s)$ records how recently and how often each state was visited: it is bumped by 1 on a visit and decays by $\gamma\lambda$ every step. TD($\lambda$) computes the one-step TD error at each step and updates every state in proportion to its trace, so recent states share credit for the surprise. $\lambda = 0$ is one-step TD(0). $\lambda = 1$ is Monte Carlo.
5. A direct Q-learning update from the real transition, an update of the model with that transition, and $k$ planning updates on transitions drawn from the model. After the first episode, Q-learning has changed only the value of the last state-action pair before the goal. Dyna replays remembered transitions and spreads the goal's value back through all the explored states, so it already has a path from the start.
6. Its greedy policy follows the old route, the model has no record of the new transition, and epsilon-greedy exploration is unlikely to produce the specific sequence of moves needed to find it. The model's error is pessimistic, so nothing prompts a test of it. Dyna-Q+ adds a bonus $\kappa\sqrt{\tau}$ to the simulated reward of pairs not tried for $\tau$ steps, so planning makes long-untested actions attractive and the agent eventually goes and checks.
7. Selection: descend from the root through fully expanded nodes using the tree policy (UCT). Expansion: add one new child node. Simulation: play out from the new node to the end with a default policy. Backup: add the result and a visit to every node on the path, from the right player's perspective.
8. $\ln 200 \approx 5.30$. A: $0.60 + \sqrt{5.30/150} = 0.60 + 0.19 = 0.79$. B: $0.45 + \sqrt{5.30/10} = 0.45 + 0.73 = 1.18$. B is selected. The final move uses visit counts because they are robust: a child's high average over few visits may be luck, while a high visit count means the search repeatedly found it worth returning to.
9. PUCT multiplies the exploration bonus by a prior probability $P(s, a)$ and uses $\sqrt{\sum_b N(s,b)} / (1 + N(s,a))$, so moves are explored in proportion to how promising the policy network thinks they are, and unlikely moves may never be tried. The policy network replaces uniform treatment of untried moves in selection and expansion. The value network replaces the random rollout as the evaluation of a leaf.
10. The network's policy $\mathbf{p}$ goes into the search as a prior, and the search returns a visit distribution $\boldsymbol{\pi}$ that reflects lookahead and is stronger than $\mathbf{p}$. Training the policy head toward $\boldsymbol{\pi}$ (cross-entropy) distills the improvement into the network. The value head is trained toward the game outcome $z$ (squared error), which is the policy evaluation step.
11. Representation (observations to a hidden state), dynamics (hidden state and action to next hidden state and reward), and prediction (hidden state to policy and value). The model is trained so that, unrolled along real action sequences, it predicts the observed rewards, the search policies and the value targets. Reconstructing observations would spend capacity on details irrelevant to decisions. Planning only needs rewards, values and policies to be right.
12. Each predicted state becomes the next input, so errors accumulate, and the model is soon queried on states unlike its training data where it is less accurate. A planner also seeks out sequences where the model's error is favorable. Defenses: short rollouts with a value estimate at the end, replanning from the real state at every step (MPC), uncertainty estimates such as ensembles, and modeling only decision-relevant quantities. For LLM tree search the learned evaluator plays the role of the fallible model: the search optimizes its score and will find partial solutions it overrates, so a noisy evaluator can make search worse than independent sampling with a final check.
:::

## Further reading

- Sutton and Barto, "Reinforcement Learning: An Introduction", 2nd edition (2018): chapter 7 ($n$-step bootstrapping and the 19-state random walk), chapter 8 (Dyna, the Dyna maze, Dyna-Q+, prioritized sweeping, rollouts and MCTS), chapter 12 (eligibility traces), chapter 16 (AlphaGo and AlphaGo Zero). Free from the authors: http://incompleteideas.net/book/the-book-2nd.html
- Kocsis and Szepesvari, "Bandit Based Monte-Carlo Planning" (ECML 2006), the UCT paper: https://mlanthology.org/ecmlpkdd/2006/kocsis2006ecml-bandit
- Browne et al., "A Survey of Monte Carlo Tree Search Methods" (IEEE Transactions on Computational Intelligence and AI in Games, 2012). University of Essex repository record: https://repository.essex.ac.uk/4117/
- Silver et al., "Mastering the game of Go with deep neural networks and tree search" (Nature, 2016), the AlphaGo paper. Publication page: https://research.google/pubs/mastering-the-game-of-go-with-deep-neural-networks-and-tree-search/
- Silver et al., "Mastering the game of Go without human knowledge" (Nature, 2017), AlphaGo Zero. DeepMind's summary: https://deepmind.google/blog/alphago-zero-starting-from-scratch/
- Silver et al., "Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm" (2017; Science, 2018), AlphaZero. Free on arXiv: https://arxiv.org/abs/1712.01815
- Schrittwieser et al., "Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model" (Nature, 2020), MuZero. Free on arXiv: https://arxiv.org/abs/1911.08265
- Chua et al., "Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models" (NeurIPS 2018), PETS. Free on arXiv: https://arxiv.org/abs/1805.12114
- Janner et al., "When to Trust Your Model: Model-Based Policy Optimization" (NeurIPS 2019), MBPO. Free on arXiv: https://arxiv.org/abs/1906.08253
- Hafner et al., "Dream to Control: Learning Behaviors by Latent Imagination" (ICLR 2020), Dreamer. Free on arXiv: https://arxiv.org/abs/1912.01603
- Yao et al., "Tree of Thoughts: Deliberate Problem Solving with Large Language Models" (NeurIPS 2023). Free on arXiv: https://arxiv.org/abs/2305.10601
- Hao et al., "Reasoning with Language Model is Planning with World Model" (2023), RAP. Free on arXiv: https://arxiv.org/abs/2305.14992
- Zhou et al., "Language Agent Tree Search Unifies Reasoning Acting and Planning in Language Models" (2023), LATS. Free on arXiv: https://arxiv.org/abs/2310.04406
