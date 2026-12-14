---
title: "Markov decision processes"
description: "The formal language of reinforcement learning: states, actions, rewards, returns, policies, value functions, the Bellman equations and reward design."
---

# Markov decision processes

A **Markov decision process (MDP)** is the mathematical model of a reinforcement learning problem: an agent in a state picks an action, receives a reward and moves to a new state. The goal is a **policy** that maximizes total future reward, and the Bellman equations describe the value of each state under it.

## Where this fits

Supervised learning ([Supervised learning, bias-variance and regularization](../ml/supervised-learning)) learns from examples that come with the right answer. Reinforcement learning (RL) is for problems where nobody can supply the right answer for each decision, but something can score how things turned out: the game was won, the robot stayed upright, the user preferred this response. The learner has to work out which of its many decisions deserved the credit.

Before any learning algorithm, the problem needs a precise statement. That statement is the **Markov decision process** (MDP). Every later chapter in this part is a method for solving an MDP under different assumptions:

- [Dynamic programming: policy and value iteration](./dynamic-programming) solves one exactly when the rules are known.
- [Temporal-difference learning and Q-learning](./td-and-q-learning) solves one from experience, without knowing the rules.
- [Policy gradients](./policy-gradients) and [Actor-critic methods and PPO](./actor-critic-and-ppo) optimize the decision rule directly.
- [RL for language models](./rl-for-llms) shows that text generation is an MDP too, and what follows from that.

The coursework page [CS 6364: Artificial Intelligence](../coursework/cs-6364-artificial-intelligence) places these basics in the context of the course. This part goes deeper and carries them through to modern methods. The math needed is expectation and conditional probability from [Probability](../math/probability) and a little [Linear algebra for ML](../math/linear-algebra).

The one-state special case, where only exploration matters, is covered in [Multi-armed bandits](./bandits#from-bandits-to-mdps).

## The agent and the environment

RL splits the world into two parts. The **agent** is the decision maker. The **environment** is everything else. They interact in a loop:

<figure>
<svg viewBox="0 0 460 190" width="460" role="img" aria-label="Agent and environment loop. The agent sends an action to the environment. The environment returns the next state and a reward to the agent.">
  <defs><marker id="mdp-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="160" y="20" width="140" height="44" rx="6"/>
    <rect x="160" y="126" width="140" height="44" rx="6"/>
    <path d="M300 42 H400 V148 H302" marker-end="url(#mdp-arr)"/>
    <path d="M160 148 H60 V42 H158" marker-end="url(#mdp-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="14" text-anchor="middle">
    <text x="230" y="47">Agent (policy)</text>
    <text x="230" y="153">Environment</text>
    <text x="400" y="100" font-size="13" dx="-8" text-anchor="end">action</text>
    <text x="68" y="92" font-size="13" text-anchor="start">next state</text>
    <text x="68" y="110" font-size="13" text-anchor="start">and reward</text>
  </g>
</svg>
<figcaption>At each step the agent observes the state and chooses an action. The environment responds with a reward and a new state.</figcaption>
</figure>

At each time step $t$:

1. The agent observes the state $S_t$.
2. It chooses an action $A_t$.
3. The environment returns a reward $R_{t+1}$, a single number, and moves to a new state $S_{t+1}$.

The sequence $S_0, A_0, R_1, S_1, A_1, R_2, \dots$ is a **trajectory**. The agent's goal is to choose actions that make the total reward large. Three things make this hard and distinguish it from supervised learning:

- **Evaluative feedback.** The reward says how good the chosen action was. It does not say what the best action would have been.
- **Delayed consequences.** An action can change which states and rewards are reachable much later. A move that looks bad now can be the one that wins.
- **The agent shapes its own data.** What it sees depends on what it does. A policy that never tries something never learns about it.

## The definition

An MDP is a tuple $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$:

- $\mathcal{S}$: the set of **states**.
- $\mathcal{A}$: the set of **actions**.
- $P(s' \mid s, a)$: the **transition probability** of landing in $s'$ after taking action $a$ in state $s$.
- $R(s, a)$: the expected **reward** for taking $a$ in $s$. (Some texts write $R(s, a, s')$ or fold reward into the transition distribution. The theory is the same.)
- $\gamma \in [0, 1]$: the **discount factor**.

### The Markov property

The name comes from the assumption that the next state and reward depend only on the **current** state and action, not on the history before it:

$$
P(S_{t+1} \mid S_t, A_t) = P(S_{t+1} \mid S_0, A_0, \dots, S_t, A_t)
$$

This is a property of how the state is defined, not a law of nature. A chess position is Markov: it holds everything relevant to the future. A single frame of a video game is not, because velocity cannot be read off one frame. The fix is to put more into the state, such as the last few frames. When the agent cannot observe the full state at all, the problem is a **partially observable** MDP, and the practical remedy is the same: build a state from the history of observations. For a language model, the "state" is the entire text so far, which is Markov by construction.

### A running example

A machine can be **cool** or **hot**. At each step it can run **slow** or **fast**.

| State | Action | Reward | Next state |
|---|---|---|---|
| cool | slow | 1 | cool |
| cool | fast | 2 | cool or hot, 50% each |
| hot | slow | 1 | cool or hot, 50% each |
| hot | fast | -3 | hot |

Running fast earns more when cool but risks overheating. Running fast while hot is costly and keeps the machine hot. The question an MDP poses is: what rule for choosing actions earns the most in the long run?

```python
import numpy as np

COOL, HOT = 0, 1
SLOW, FAST = 0, 1

# P[s, a, s'] = transition probability, R[s, a] = expected reward
P = np.zeros((2, 2, 2))
R = np.zeros((2, 2))
P[COOL, SLOW] = [1.0, 0.0]; R[COOL, SLOW] = 1.0
P[COOL, FAST] = [0.5, 0.5]; R[COOL, FAST] = 2.0
P[HOT, SLOW] = [0.5, 0.5];  R[HOT, SLOW] = 1.0
P[HOT, FAST] = [0.0, 1.0];  R[HOT, FAST] = -3.0
GAMMA = 0.9

assert np.allclose(P.sum(axis=2), 1.0)      # every (state, action) row is a distribution
```

## Returns and discounting

"Long run" needs a definition. The **return** $G_t$ is the total reward from time $t$ onward, with later rewards weighted less:

$$
G_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \dots = \sum_{k=0}^{\infty} \gamma^k R_{t+k+1}
$$

The discount factor does several jobs:

- **Keeps the sum finite.** With rewards bounded by $R_{\max}$ and $\gamma < 1$, the return is at most $R_{\max} / (1 - \gamma)$.
- **Sets a horizon.** Rewards more than about $1/(1-\gamma)$ steps away contribute little. $\gamma = 0.9$ looks roughly 10 steps ahead, $\gamma = 0.99$ roughly 100.
- **Encodes preference for sooner.** $\gamma = 0$ is fully myopic. $\gamma$ near 1 is patient.

The return obeys a recursion that everything else in RL is built on:

$$
G_t = R_{t+1} + \gamma\, G_{t+1}
$$

The return from now is the next reward plus the discounted return from the next step.

Tasks come in two kinds. **Episodic** tasks end: a game finishes, a response is complete. They have a terminal state, after which all rewards are zero, and $\gamma = 1$ is allowed. **Continuing** tasks go on forever, and need $\gamma < 1$ (or an average-reward formulation). The machine example is continuing.

**Worked example.** Rewards of 1 forever with $\gamma = 0.9$ give $G = 1 + 0.9 + 0.81 + \dots = 1/(1 - 0.9) = 10$.

## Policies

A **policy** $\pi$ is the agent's rule for acting. In general it is a distribution over actions for each state:

$$
\pi(a \mid s) = P(A_t = a \mid S_t = s)
$$

A **deterministic** policy puts all probability on one action per state. Stochastic policies matter for exploration and are what policy-gradient methods optimize.

For the machine there are four deterministic policies. Two are worth naming: "always slow", and "fast when cool, slow when hot".

## Value functions

A policy is judged by the return it earns. Because transitions and policies are random, the return is a random variable, so we judge by its expectation.

The **state-value function** of a policy is the expected return when starting in $s$ and following $\pi$:

$$
v_\pi(s) = \mathbb{E}_\pi\big[\, G_t \mid S_t = s \,\big]
$$

The **action-value function** is the expected return when starting in $s$, taking action $a$ first, and following $\pi$ afterward:

$$
q_\pi(s, a) = \mathbb{E}_\pi\big[\, G_t \mid S_t = s, A_t = a \,\big]
$$

The two are tied together. Averaging $q$ over the policy's action choice gives $v$:

$$
v_\pi(s) = \sum_a \pi(a \mid s)\, q_\pi(s, a)
$$

And $q$ is one step of reward plus the value of wherever you land:

$$
q_\pi(s, a) = R(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, v_\pi(s')
$$

Why keep both? $v$ is smaller, one number per state. But to choose an action using $v$ you need the model $P$ to look one step ahead. $q$ stores the answer per action, so the best action is just the largest entry, with no model needed. That is why model-free control methods learn $q$.

A third quantity appears constantly in later chapters. The **advantage** measures how much better an action is than the policy's average behavior in that state:

$$
A_\pi(s, a) = q_\pi(s, a) - v_\pi(s)
$$

## The Bellman expectation equation

Substitute the second relation into the first and $v_\pi$ is expressed in terms of itself:

$$
v_\pi(s) = \sum_a \pi(a \mid s) \Big[ R(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, v_\pi(s') \Big]
$$

This is the **Bellman expectation equation**. It is the recursion $G_t = R_{t+1} + \gamma G_{t+1}$ with expectations taken on both sides. In words: the value of a state is the expected immediate reward plus the discounted expected value of the next state.

It is a system of linear equations, one per state, with the values as unknowns. In matrix form, with $P_\pi$ the state-to-state transition matrix under the policy and $r_\pi$ the vector of expected one-step rewards:

$$
v_\pi = r_\pi + \gamma P_\pi v_\pi \quad\Longrightarrow\quad v_\pi = (I - \gamma P_\pi)^{-1} r_\pi
$$

### Worked example by hand

Evaluate the policy "fast when cool, slow when hot" with $\gamma = 0.9$. From cool, fast pays 2 and lands in cool or hot equally. From hot, slow pays 1 and lands in cool or hot equally.

$$
\begin{aligned}
v(\text{cool}) &= 2 + 0.9\,\big(0.5\, v(\text{cool}) + 0.5\, v(\text{hot})\big) \\
v(\text{hot}) &= 1 + 0.9\,\big(0.5\, v(\text{cool}) + 0.5\, v(\text{hot})\big)
\end{aligned}
$$

Subtract the second from the first: $v(\text{cool}) - v(\text{hot}) = 1$. Substitute $v(\text{cool}) = v(\text{hot}) + 1$ into the second: $v(\text{hot}) = 1 + 0.9\,(v(\text{hot}) + 0.5)$, so $0.1\, v(\text{hot}) = 1.45$. Therefore $v(\text{hot}) = 14.5$ and $v(\text{cool}) = 15.5$.

Compare "always slow": from cool it earns 1 forever, so $v(\text{cool}) = 10$. The riskier policy is worth more than half again as much.

```python
def policy_value(P, R, policy, gamma):
    """Solve the Bellman expectation equation exactly. policy[s, a] = pi(a | s)."""
    n = P.shape[0]
    P_pi = np.einsum("sa,sat->st", policy, P)       # state-to-state transitions under the policy
    r_pi = np.einsum("sa,sa->s", policy, R)         # expected one-step reward under the policy
    return np.linalg.solve(np.eye(n) - gamma * P_pi, r_pi)


def q_from_v(P, R, v, gamma):
    return R + gamma * P @ v                        # q[s, a] = R[s, a] + gamma * sum_s' P[s, a, s'] v[s']


ALWAYS_SLOW = np.array([[1.0, 0.0], [1.0, 0.0]])
FAST_WHEN_COOL = np.array([[0.0, 1.0], [1.0, 0.0]])


def test_policy_values():
    assert np.allclose(policy_value(P, R, ALWAYS_SLOW, GAMMA), [10.0, 10.0])
    v = policy_value(P, R, FAST_WHEN_COOL, GAMMA)
    assert np.allclose(v, [15.5, 14.5])             # matches the hand calculation
    q = q_from_v(P, R, v, GAMMA)
    assert np.allclose(q, [[14.95, 15.5], [14.5, 10.05]])
    # v is the policy-weighted average of q.
    assert np.allclose((FAST_WHEN_COOL * q).sum(axis=1), v)
```

Values are expectations, so they can also be checked by brute force: simulate many trajectories and average the returns.

```python
def sample_return(P, R, policy, start, gamma, steps, rng):
    s, g, discount = start, 0.0, 1.0
    for _ in range(steps):
        a = int(np.searchsorted(np.cumsum(policy[s]), rng.random()))      # sample an action
        g += discount * R[s, a]
        discount *= gamma
        s = int(np.searchsorted(np.cumsum(P[s, a]), rng.random()))        # sample the next state
    return g


def test_value_is_expected_return():
    rng = np.random.default_rng(0)
    # 150 steps is enough: 0.9 ** 150 is about 1e-7.
    returns = [sample_return(P, R, FAST_WHEN_COOL, COOL, GAMMA, 150, rng) for _ in range(1000)]
    assert abs(np.mean(returns) - 15.5) < 0.25
```

## Optimality

### Optimal value functions

A policy $\pi$ is at least as good as $\pi'$ if $v_\pi(s) \ge v_{\pi'}(s)$ in **every** state. A basic theorem says that every finite MDP has at least one policy that is at least as good as all others, an **optimal policy** $\pi_*$, and that there is always a deterministic one. All optimal policies share the same value functions:

$$
v_*(s) = \max_\pi v_\pi(s), \qquad q_*(s, a) = \max_\pi q_\pi(s, a)
$$

### The Bellman optimality equation

The optimal values satisfy their own recursion. An optimal agent takes the best action, so the average over the policy becomes a maximum:

$$
v_*(s) = \max_a \Big[ R(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, v_*(s') \Big]
$$

$$
q_*(s, a) = R(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, \max_{a'} q_*(s', a')
$$

The maximum makes these equations **nonlinear**, so there is no one-line matrix solution. Solving them iteratively is the subject of [Dynamic programming: policy and value iteration](./dynamic-programming).

### From values to behavior

Once $q_*$ is known, acting optimally is trivial: in each state take $\arg\max_a q_*(s, a)$. This is called acting **greedily** with respect to $q_*$. The long-term consequences are already folded into the values, so a one-step greedy choice is globally optimal. That is the whole point of value functions: they convert a long-horizon problem into a local one.

In the machine example, the values of "fast when cool, slow when hot" satisfy the optimality equation: in each state, the action the policy takes has the highest $q$. So that policy is optimal and its values are $v_*$.

```python
def satisfies_bellman_optimality(P, R, v, gamma):
    return np.allclose(v, q_from_v(P, R, v, gamma).max(axis=1))


def test_optimality():
    v_best = policy_value(P, R, FAST_WHEN_COOL, GAMMA)
    assert satisfies_bellman_optimality(P, R, v_best, GAMMA)
    assert not satisfies_bellman_optimality(P, R, policy_value(P, R, ALWAYS_SLOW, GAMMA), GAMMA)
    # Acting greedily on the optimal q recovers the optimal policy.
    assert q_from_v(P, R, v_best, GAMMA).argmax(axis=1).tolist() == [FAST, SLOW]
    # It beats every other deterministic policy in every state.
    for a_cool in (SLOW, FAST):
        for a_hot in (SLOW, FAST):
            pi = np.zeros((2, 2)); pi[COOL, a_cool] = 1; pi[HOT, a_hot] = 1
            assert np.all(policy_value(P, R, pi, GAMMA) <= v_best + 1e-9)
```

## Designing the reward

The MDP treats the reward as given. In practice someone has to write it, and it is the only channel through which the designer tells the agent what is wanted. The working assumption of the field, sometimes called the reward hypothesis, is that any goal can be expressed as maximizing the expected sum of a scalar signal. The difficulty is writing a signal whose maximum is what you actually meant.

### Reward the outcome, not your guess at the method

The agent maximizes the reward as written. If the reward pays for steps you believe lead to the goal, the agent may collect those payments without reaching the goal. Well-known examples include a simulated boat that circles forever collecting respawning bonus targets instead of finishing the race. This is called **specification gaming** or **reward hacking**: the behavior is optimal for the stated reward and useless for the intended one. It returns with force when the reward is itself a learned model, as in [RL for language models](./rl-for-llms).

A sound default: reward the thing you can verify you want (the game won, the test passed), and be suspicious of every additional term.

### Sparse and dense rewards

- A **sparse** reward is zero almost everywhere, such as +1 for winning. It states the goal exactly and cannot be gamed in small ways, but a beginner agent acting randomly may never see a nonzero reward, so there is nothing to learn from.
- A **dense** reward gives feedback at most steps, such as distance to the goal. It is much easier to learn from and much easier to get subtly wrong.

### Shaping without changing the goal

**Reward shaping** adds extra reward to guide learning. Done carelessly it changes which policy is optimal. Ng, Harada and Russell (1999) identified the safe form. Choose any function $\Phi(s)$ on states, a **potential**, and add

$$
F(s, s') = \gamma\, \Phi(s') - \Phi(s)
$$

to the reward for each transition. The shaped MDP has exactly the same optimal policies as the original. The intuition is that the extra reward along any trajectory telescopes: what you gain by entering a high-potential state you pay back on leaving it, so no loop or detour can farm it. Concretely, along a trajectory that starts in $s_0$ and ends in a terminal state $s_T$, the added rewards sum (with discounting) to $\gamma^T \Phi(s_T) - \Phi(s_0)$. In an episodic task, set the potential of terminal states to zero, and this is just $-\Phi(s_0)$: a constant that depends only on where you started, the same for every policy, so it cannot change which policy is best. Paying for progress as a **difference** of potentials is safe. Paying for **being** somewhere is not. The next chapter verifies this on a gridworld.

### Other choices that are part of the reward

- **Scale.** Multiplying all rewards by a positive constant does not change the optimal policy, but it changes gradient magnitudes and so the behavior of learning algorithms.
- **Adding a constant** is harmless in continuing tasks and **not** harmless in episodic ones. A positive bonus per step rewards prolonging the episode. A negative one rewards ending it quickly, even by failing.
- **The discount** is part of the objective. A small $\gamma$ makes the agent ignore distant consequences.
- **Termination versus truncation.** An episode cut off by a time limit is not the same as one that reached a terminal state. Treating a time-out as terminal teaches the agent that the future is worth nothing at that point.

## Common traps

- **Confusing reward with value.** Reward is immediate and given by the environment. Value is long-term and must be computed or learned. A state with low reward can have high value.
- **Assuming the Markov property without checking the state.** If the state leaves out something that affects the future, every method that follows is solving the wrong problem.
- **Forgetting that $v_\pi$ depends on the policy.** There is no "value of a state" in isolation, except under the optimal policy.
- **Treating $\gamma$ as a tuning knob only.** It changes what "optimal" means.
- **Expecting a greedy policy on $v$ to work without a model.** Choosing actions from $v$ requires $P$. Choosing from $q$ does not.
- **Rewarding the method instead of the outcome**, then being surprised by behavior that maximizes the reward as written.

## Explain it simply

Imagine training a dog. The dog (the agent) is in some situation (the state), does something (an action), and sometimes gets a treat (the reward). Then the situation changes. The dog's goal is to get as many treats as possible over time, not just right now, and it slightly prefers treats sooner. A Markov decision process is just a precise description of that game: what situations exist, what the dog can do, how the world responds, and what earns a treat.

The key idea is the **value** of a situation: how many treats the dog can expect from here on if it behaves a certain way. Values obey a simple rule, the Bellman equation: the value of where you are equals the treat you get now plus the value of where you end up. Once you know the true values, being smart is easy. You just pick the action that leads to the best immediate treat plus next value. And the whole thing only works if the treats are given for the right thing. Reward a dog for sitting near the door and it will learn to sit near the door, whether or not that was the point.

## Practice questions

1. Name the five components of an MDP and say what each is.
2. What does the Markov property require? Give an example of a state representation that violates it and a fix.
3. With $\gamma = 0.5$ and rewards $4, 2, 8$ followed by zeros, compute $G_0$, $G_1$ and $G_2$, and check the recursion $G_t = R_{t+1} + \gamma G_{t+1}$.
4. Write the Bellman expectation equation for $v_\pi$ and explain each term.
5. In the machine example, compute $v$ for the policy "always fast" with $\gamma = 0.9$.
6. Why do model-free control methods learn $q$ and not $v$?
7. How does the Bellman optimality equation differ from the expectation equation, and why does that make it harder to solve?
8. What is the advantage function, and what does a positive advantage mean?
9. An episodic maze task gives +1 at the exit. Someone adds +0.01 per step "to encourage exploration". What goes wrong? What would potential-based shaping do differently?
10. Why can rewards more than about $1/(1-\gamma)$ steps away be mostly ignored?

::: details Answers
1. States $\mathcal{S}$ (the situations), actions $\mathcal{A}$ (the choices), transition probabilities $P(s' \mid s, a)$ (how the world responds), rewards $R(s, a)$ (the immediate score), and the discount factor $\gamma$ (how much the future counts).
2. The next state and reward must depend only on the current state and action. A single video frame violates it because velocity is not visible. Stacking the last few frames, or including velocity, restores it.
3. $G_2 = 8$. $G_1 = 2 + 0.5 \times 8 = 6$. $G_0 = 4 + 0.5 \times 6 = 7$. Directly: $4 + 0.5 \times 2 + 0.25 \times 8 = 7$.
4. $v_\pi(s) = \sum_a \pi(a \mid s)\,[R(s,a) + \gamma \sum_{s'} P(s' \mid s,a)\, v_\pi(s')]$. The outer sum averages over the policy's action choice. Inside is the immediate reward plus the discounted value of the next state, averaged over where the environment sends you.
5. From hot, fast pays $-3$ and stays hot: $v(\text{hot}) = -3 / (1 - 0.9) = -30$. From cool: $v(\text{cool}) = 2 + 0.9\,(0.5\, v(\text{cool}) + 0.5 \times (-30))$, so $0.55\, v(\text{cool}) = 2 - 13.5 = -11.5$ and $v(\text{cool}) \approx -20.9$.
6. Picking the best action from $v$ requires a one-step lookahead through the transition model. $q$ already stores the value of each action, so the greedy action is an argmax with no model.
7. The average over the policy's actions is replaced by a maximum over actions. The maximum is nonlinear, so the system cannot be solved by one matrix inversion and needs iterative methods.
8. $A_\pi(s,a) = q_\pi(s,a) - v_\pi(s)$. Positive means taking $a$ in $s$ and then following the policy is better than the policy's average behavior in $s$.
9. With no discount (or a mild one), wandering forever collects unbounded step bonuses, so the optimal policy is to never exit. Potential-based shaping pays $\gamma \Phi(s') - \Phi(s)$, for example with $\Phi$ as negative distance to the exit, which rewards progress and takes it back on retreat. The extra reward telescopes along any path, so the optimal policy is unchanged.
10. A reward $k$ steps away is weighted by $\gamma^k$. Since $\gamma^{1/(1-\gamma)} \approx 1/e$, weights decay by a factor of about $e$ every $1/(1-\gamma)$ steps, and the total weight of everything beyond a few such horizons is small.
:::

## Further reading

- Sutton and Barto, "Reinforcement Learning: An Introduction", 2nd edition (2018), chapter 3. The standard text, free from the authors: http://incompleteideas.net/book/the-book-2nd.html
- David Silver, "Reinforcement Learning" lecture course (UCL, 2015), lectures 1 and 2. Slides and videos free at https://davidsilver.uk/teaching/
- Szepesvari, "Algorithms for Reinforcement Learning" (2010), chapter 1 for a compact formal treatment. Free from the author: https://sites.ualberta.ca/~szepesva/rlbook.html
- Ng, Harada and Russell, "Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping" (ICML 1999). Free from the authors' pages.
- Krakovna et al., "Specification gaming: the flip side of AI ingenuity" (DeepMind, 2020), a catalog of reward design failures. Free online.
- Amodei et al., "Concrete Problems in AI Safety" (2016), sections on reward hacking and side effects. Free on arXiv: https://arxiv.org/abs/1606.06565
