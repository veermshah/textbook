---
title: "Continuous control and multi-agent RL"
description: "Deterministic policy gradients, DDPG, TD3 and SAC for continuous actions, then Markov games, independent learners, centralized critics and self-play."
seoTitle: "DDPG, TD3, SAC and multi-agent RL explained"
---

# Continuous control and multi-agent RL

Continuous control is reinforcement learning where the action is a vector of real numbers, such as the torques on a robot's joints, instead of a choice from a short list. Multi-agent RL is reinforcement learning where several learners share one environment, so each one's best behavior depends on what the others are learning to do. This chapter builds the standard algorithms for the first (DDPG, TD3, SAC) and the core ideas of the second.

## Where this fits

[Temporal-difference learning and Q-learning](./td-and-q-learning) ended with a warning: Q-learning needs $\max_a Q(s, a)$ at every step, which is trivial with four actions and awkward with a joint torque. [Policy gradients](./policy-gradients) and [Actor-critic methods and PPO](./actor-critic-and-ppo) avoided the max by learning a policy directly, at the price of being on-policy: every batch of experience is used a few times and thrown away.

The first two thirds of this chapter are about getting both things at once for continuous actions: a policy that outputs real-valued actions, trained from a replay buffer the way [DQN](./td-and-q-learning#from-tables-to-networks-dqn) is. The setting is still the single-agent [Markov decision process](./mdps).

The last third removes the assumption that the agent is alone. With several learners the environment stops being a fixed MDP, and the right notion of "optimal" comes from [Game theory](../math/game-theory). That chapter derives Nash equilibria, zero-sum games and learning dynamics; here they are used, not re-derived. The chapter closes by connecting these ideas to the [multi-agent systems built from language models](../agents/planning-memory-multi-agent).

## Why continuous actions break Q-learning

Q-learning uses the maximum over actions in two places: to act, $a = \arg\max_a Q(s, a)$, and to build the target, $r + \gamma \max_{a'} Q(s', a')$. With a handful of discrete actions the network outputs one number per action and the max is a comparison. When the action is a real vector, $Q(s, \cdot)$ is a function over a continuous space, and finding its maximum is an **optimization problem in its own right**, to be solved for every state in every minibatch and at every control step.

### Discretizing does not scale

The obvious repair is to chop each action dimension into a few levels. One dimension with 11 levels is 11 actions, which is fine. But a joint action picks a level for every dimension at once, so $d$ dimensions with $k$ levels each make $k^d$ distinct actions.

```python
import numpy as np


def grid_actions(levels, dims):
    """Number of joint actions when each of `dims` action dimensions gets `levels` values."""
    return levels ** dims


assert grid_actions(11, 1) == 11
assert grid_actions(11, 3) == 1331
assert grid_actions(11, 7) == 19_487_171            # a 7-joint arm: 19 million output units
assert grid_actions(11, 20) > 10 ** 20              # 20 joints: hopeless
assert grid_actions(3, 20) > 3 * 10 ** 9            # even 3 levels per joint is billions
```

This is the curse of dimensionality: the number of actions grows exponentially in the number of actuators. A grid also throws away what makes control problems easy, which is that nearby torques have nearby effects.

### Two ways out

Both ways out keep a parameterized policy network that outputs the action directly, so nobody ever searches over actions.

1. **A stochastic policy trained by the policy gradient.** The network outputs the parameters of a distribution over actions, almost always a Gaussian. Sampling is cheap, and the score-function gradient from [Policy gradients](./policy-gradients#step-1-the-log-derivative-trick) needs only $\log \pi_\theta(a \mid s)$. This is how PPO handles continuous actions.
2. **A deterministic actor that outputs the maximizing action.** Train a network $\mu_\theta(s)$ whose job is to approximate $\arg\max_a Q(s, a)$. Then $Q(s, \mu_\theta(s))$ stands in for $\max_a Q(s, a)$ everywhere Q-learning needs it. The max has been **amortized**: one forward pass replaces an optimization. This leads to DDPG, TD3 and, with a stochastic twist, SAC.

## Gaussian policies

For a $d$-dimensional action, the policy network outputs a mean vector $\mu_\theta(s)$ and a log standard deviation vector $\log \sigma_\theta(s)$, one entry of each per action dimension. The dimensions are treated as independent given the state. The network outputs the **log** of $\sigma$ so that any real output is a valid (positive) standard deviation after exponentiating. In PPO implementations $\log \sigma$ is often a free parameter vector that does not depend on the state at all.

**Sampling.** Draw $\epsilon \sim \mathcal{N}(0, I)$ and set $a = \mu + \sigma \odot \epsilon$.

**Log-probability.** The density of a [Gaussian](../math/distributions) with independent dimensions factorizes, so the log-probability is a sum over dimensions:

$$
\log \pi_\theta(a \mid s) = \sum_{i=1}^{d} \Big[ -\frac{(a_i - \mu_i)^2}{2 \sigma_i^2} - \log \sigma_i - \tfrac{1}{2} \log 2\pi \Big]
$$

That is all an on-policy method needs. The policy gradient $\nabla_\theta \log \pi_\theta(a \mid s)\, \hat{A}$ moves the mean toward actions that turned out better than expected and away from worse ones, and widens or narrows $\sigma$ depending on whether surprising actions were good. Exploration comes from $\sigma$, and at evaluation time the usual choice is to act with the mean.

### Action bounds and tanh squashing

Real actuators have limits, say $[-1, 1]$ after rescaling, and a Gaussian has none. There are two common treatments.

**Clip.** Sample from the Gaussian and clip the action to the bounds before sending it to the environment. This is simple and common with PPO, but the policy can waste probability mass outside the bounds, where every action behaves like the boundary action.

**Squash.** Sample $u$ from the Gaussian and send $a = \tanh(u)$, which always lies in $(-1, 1)$. Then scale to the real limits. This is what SAC does, and it needs one correction, because the log-probability of $a$ is **not** the Gaussian log-probability of $u$.

Here is the derivation in one dimension. Let $u$ have density $p_U$ and let $a = \tanh(u)$, an increasing function. The probability that $a$ lands in a small interval must equal the probability that $u$ lands in the matching interval:

$$
p_A(a)\, \lvert da \rvert = p_U(u)\, \lvert du \rvert \quad\Longrightarrow\quad p_A(a) = p_U(u) \Big/ \Big\lvert \frac{da}{du} \Big\rvert
$$

Since $\frac{d}{du}\tanh(u) = 1 - \tanh^2(u)$, taking logs gives the change-of-variables correction, summed over independent dimensions:

$$
\log \pi(a \mid s) = \log p_U(u) - \sum_{i=1}^{d} \log\big(1 - \tanh^2(u_i)\big)
$$

The intuition: tanh compresses the far tails of the Gaussian into thin slivers near $\pm 1$. The same probability packed into a shorter interval means a higher density, and $1 - \tanh^2(u)$ is exactly the compression factor. It is below 1 everywhere except $u = 0$, so the correction always **raises** the log-density.

Computed naively, $\log(1 - \tanh^2(u))$ becomes $\log 0$ for large $\lvert u \rvert$. Using $1 - \tanh^2(u) = 4 / (e^{u} + e^{-u})^2$, it can be rewritten in a form that never underflows:

$$
\log\big(1 - \tanh^2(u)\big) = 2\big(\log 2 - u - \operatorname{softplus}(-2u)\big), \qquad \operatorname{softplus}(x) = \log(1 + e^x)
$$

The code checks three things: the stable form agrees with the naive one, the corrected density integrates to 1 over $(-1, 1)$ while the uncorrected one does not, and the corrected density predicts how often samples land in an interval.

```python
def gaussian_log_prob(u, mean, log_std):
    """Log-density of a diagonal Gaussian, per dimension."""
    return -0.5 * ((u - mean) / np.exp(log_std)) ** 2 - log_std - 0.5 * np.log(2 * np.pi)


def log_tanh_jacobian(u):
    """log(1 - tanh(u)^2), written so it stays finite for large |u|."""
    return 2.0 * (np.log(2.0) - u - np.logaddexp(0.0, -2.0 * u))


def squashed_gaussian_sample(mean, log_std, rng, size=None):
    """Sample a = tanh(u), u ~ N(mean, std^2). Returns the action and its log-probability."""
    u = mean + np.exp(log_std) * rng.normal(size=size)
    return np.tanh(u), gaussian_log_prob(u, mean, log_std) - log_tanh_jacobian(u)


def trapezoid(y, x):
    return float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)))


def test_tanh_change_of_variables():
    u = np.linspace(-6, 6, 25)
    assert np.allclose(log_tanh_jacobian(u), np.log(1 - np.tanh(u) ** 2))      # same function
    assert np.isfinite(log_tanh_jacobian(np.array([-500.0, 500.0]))).all()    # where the naive form gives -inf

    mean, log_std = 0.8, -0.3
    a = np.linspace(-0.999999, 0.999999, 400_001)
    u = np.arctanh(a)
    corrected = np.exp(gaussian_log_prob(u, mean, log_std) - log_tanh_jacobian(u))
    uncorrected = np.exp(gaussian_log_prob(u, mean, log_std))
    assert abs(trapezoid(corrected, a) - 1.0) < 1e-3          # a real density over (-1, 1)
    assert trapezoid(uncorrected, a) < 0.6                    # the Gaussian density of u is not

    rng = np.random.default_rng(0)
    samples, log_probs = squashed_gaussian_sample(mean, log_std, rng, size=200_000)
    assert np.all(np.abs(samples) <= 1.0)                     # tanh keeps every action in bounds
    inside = (a > 0.5) & (a < 0.9)
    assert abs(np.mean((samples > 0.5) & (samples < 0.9)) - trapezoid(corrected[inside], a[inside])) < 0.01
    assert np.all(log_probs >= gaussian_log_prob(np.arctanh(samples), mean, log_std) - 1e-6)   # the correction only raises it
```

Forgetting the correction does not crash anything. It silently changes the objective, which matters most for SAC, whose objective contains $\log \pi$ explicitly.

## The deterministic policy gradient

Now the second way out. Suppose a critic $Q(s, a)$ is available that is differentiable in the action. A deterministic actor $\mu_\theta(s)$ proposes an action. To improve it, ask the critic which direction in action space is uphill at that action, and change $\theta$ so the actor's output moves that way.

<figure>
<svg viewBox="0 0 360 225" width="360" role="img" aria-label="A hill-shaped curve of the critic's value against the action. A dot on the left slope marks the actor's current action, with an arrow along the slope pointing uphill toward the peak.">
  <defs><marker id="cc-arr1" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.2">
    <path d="M40 185 H340"/><path d="M40 185 V20"/>
    <path d="M120 109 V185" stroke-dasharray="3 4"/><path d="M190 85 V185" stroke-dasharray="3 4"/>
  </g>
  <path d="M50 180 Q190 -10 330 180" fill="none" stroke="currentColor" stroke-width="2.2"/>
  <path d="M120 109 L162 80" fill="none" stroke="currentColor" stroke-width="2" marker-end="url(#cc-arr1)"/>
  <path d="M124 198 H160" fill="none" stroke="currentColor" stroke-width="1.5" marker-end="url(#cc-arr1)"/>
  <circle cx="120" cy="109" r="4.5" fill="currentColor"/>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="100" y="202">μ(s)</text>
    <text x="205" y="202">best a</text>
    <text x="305" y="202">action a</text>
    <text x="78" y="30">Q(s, a)</text>
    <text x="92" y="76">slope ∂Q/∂a</text>
    <text x="262" y="60">critic's surface</text>
    <text x="180" y="218">actor step</text>
  </g>
</svg>
<figcaption>For one state, the critic is a surface over actions. The actor's output is a point on it. The critic's slope at that point says which way to move the action, and the chain rule turns that into a change in the actor's weights.</figcaption>
</figure>

The objective for the actor is the critic's opinion of the actor's own actions, averaged over states:

$$
J(\theta) = \mathbb{E}_{s}\big[ Q(s, \mu_\theta(s)) \big]
$$

Differentiate with the [chain rule](../math/calculus). $Q$ depends on $\theta$ only through the action, so

$$
\nabla_\theta Q(s, \mu_\theta(s)) = \nabla_\theta \mu_\theta(s)\; \nabla_a Q(s, a) \big\rvert_{a = \mu_\theta(s)}
$$

The second factor is a vector in action space: the direction in which the action should move. The first factor is the Jacobian of the actor: how each weight moves the action. In an autodiff framework this is one line: feed the actor's output into the critic, call backward on $-Q$, and step only the actor's parameters.

That argument treats $Q$ as fixed, while the true $Q^\mu$ and the distribution of visited states both change with the policy. A **deterministic policy gradient** is the exact gradient of expected return for a deterministic policy, and the theorem of Silver, Lever, Heess, Degris, Wierstra and Riedmiller (ICML 2014) says those extra dependencies do not add terms:

$$
\nabla_\theta J(\mu_\theta) = \mathbb{E}_{s \sim \rho^\mu}\Big[ \nabla_\theta \mu_\theta(s)\; \nabla_a Q^\mu(s, a) \big\rvert_{a = \mu_\theta(s)} \Big]
$$

where $\rho^\mu$ is the discounted distribution of states visited under $\mu$. It is the deterministic counterpart of the [policy gradient theorem](./policy-gradients#the-policy-gradient-theorem), and the same paper shows it is the limit of the stochastic policy gradient as the policy's variance shrinks to zero.

### Why it can be off-policy

Compare the two gradients. The stochastic one is an expectation over states **and actions** drawn from the current policy, $\mathbb{E}_{s, a \sim \pi}[\nabla \log \pi(a \mid s)\, Q(s, a)]$. If the actions in the data came from a different policy, each sample needs an importance weight $\pi(a \mid s) / \pi_{\text{old}}(a \mid s)$, which is what PPO's ratio is.

The deterministic gradient has no expectation over actions. For each state, the action is **recomputed** as $\mu_\theta(s)$ at update time. The action that was actually taken when the state was recorded plays no role in the actor's update. So there is no action distribution to correct for and no importance weight.

The critic can be off-policy too, for the same reason Q-learning can. Its target for a stored transition $(s, a, r, s')$ is $r + \gamma Q(s', \mu(s'))$. The stored action $a$ only says which entry of $Q$ is being updated. The next action is the current actor's choice, not whatever the old behavior did next.

One approximation remains. The states in a replay buffer come from old, noisy policies, not from $\rho^\mu$. The gradient is averaged over the buffer's states anyway: each state's contribution is still an improvement direction for that state, and only the weighting across states differs.

### A problem with a known answer

To check all of this, use a problem whose optimum can be computed exactly: a scalar **linear-quadratic** problem. The state is a position error $s$, the action is a push $a$, and

$$
s' = A s + B a, \qquad r = -(q s^2 + \lambda a^2)
$$

with discount $\gamma$, where $\lambda$ prices effort. For a linear policy $a = -k s$, the state shrinks by the factor $c = A - Bk$ each step, and the value function is $V(s) = -P_k s^2$ where $P_k$ solves $P = q + \lambda k^2 + \gamma c^2 P$. The best gain $k^\ast$ comes from iterating the scalar Riccati recursion. And the action-value function has a closed form, quadratic in the action:

$$
Q^k(s, a) = -\big(q s^2 + \lambda a^2 + \gamma P_k (A s + B a)^2\big)
$$

With an exact critic available, the theorem can be tested directly: compute the deterministic policy gradient from rollouts, and compare it with a finite-difference derivative of the true return.

```python
A_LQ, B_LQ, Q_COST, R_COST, GAMMA_LQ = 1.0, 0.5, 1.0, 0.1, 0.9


def lq_policy_cost(k):
    """P_k with V(s) = -P_k s^2 for the policy a = -k s."""
    c = A_LQ - B_LQ * k
    assert GAMMA_LQ * c * c < 1, "this gain does not give a finite return"
    return (Q_COST + R_COST * k * k) / (1 - GAMMA_LQ * c * c)


def lq_optimal_gain(iterations=500):
    """Value iteration on the scalar Riccati recursion. Returns (k*, P*)."""
    P, k = 0.0, 0.0
    for _ in range(iterations):
        k = GAMMA_LQ * A_LQ * B_LQ * P / (R_COST + GAMMA_LQ * B_LQ ** 2 * P)
        P = Q_COST + R_COST * k * k + GAMMA_LQ * (A_LQ - B_LQ * k) ** 2 * P
    return k, P


def lq_dq_da(k, s, a):
    """Slope of the exact critic Q^k(s, a) in the action."""
    return -2 * R_COST * a - 2 * GAMMA_LQ * lq_policy_cost(k) * B_LQ * (A_LQ * s + B_LQ * a)


def lq_deterministic_policy_gradient(k, starts, horizon=300):
    """E over the discounted state distribution of (d mu / d k) * (dQ/da at a = mu(s))."""
    s, total = starts.copy(), 0.0
    for t in range(horizon):
        a = -k * s
        dmu_dk = -s                                    # mu(s) = -k s
        total += GAMMA_LQ ** t * np.mean(dmu_dk * lq_dq_da(k, s, a))
        s = A_LQ * s + B_LQ * a
    return total


def test_deterministic_policy_gradient_theorem():
    starts = np.random.default_rng(0).uniform(-1, 1, size=1000)
    J = lambda k: -lq_policy_cost(k) * np.mean(starts ** 2)     # true expected return
    for k in (0.4, 1.0, 2.0):
        finite_difference = (J(k + 1e-5) - J(k - 1e-5)) / 2e-5
        assert np.isclose(lq_deterministic_policy_gradient(k, starts), finite_difference, rtol=1e-4)

    k_star, _ = lq_optimal_gain()
    grid = np.linspace(0.3, 3.0, 2701)
    assert abs(grid[np.argmax([J(k) for k in grid])] - k_star) < 2e-3   # Riccati agrees with brute force
    assert abs(lq_deterministic_policy_gradient(k_star, starts)) < 1e-6  # zero slope at the optimum

    k = 0.4                                            # the actor climbs the exact critic
    for _ in range(300):
        k += 0.2 * lq_deterministic_policy_gradient(k, starts)
    assert abs(k - k_star) < 1e-3
```

With these constants $k^\ast \approx 1.49$: push back with about one and a half times the error. The gradient from the theorem matches the true derivative, vanishes at the optimum, and following it finds the optimum.

## DDPG

The theorem assumes the true $Q^\mu$. **Deep deterministic policy gradient** (DDPG; Lillicrap et al., ICLR 2016) replaces it with a learned network and borrows DQN's two stabilizers to train that network. The paper showed one architecture and one set of hyperparameters learning more than 20 simulated physics tasks, some directly from pixels.

The parts:

- **Actor** $\mu_\theta(s)$: a network from state to action, usually ending in tanh to respect bounds.
- **Critic** $Q_\phi(s, a)$: a network that takes the state and the action as **inputs** and outputs one number. This is different from DQN, whose network takes the state and outputs one value per action.
- **Replay buffer**: every transition is stored and reused many times, exactly as in [DQN](./td-and-q-learning#the-two-fixes).
- **Target networks** $\mu_{\theta'}$ and $Q_{\phi'}$: slow copies used only to compute targets.
- **Exploration noise**: a deterministic actor never tries anything new, so noise is added to its actions while collecting data.

Each update draws a minibatch from the buffer and does three things.

**Critic step.** Regress toward the one-step target built from the target networks:

$$
y = r + \gamma\, (1 - \text{done})\; Q_{\phi'}\big(s', \mu_{\theta'}(s')\big), \qquad L(\phi) = \big(Q_\phi(s, a) - y\big)^2
$$

**Actor step.** Ascend $Q_\phi(s, \mu_\theta(s))$ over the batch's states, the deterministic policy gradient with the learned critic in place of the true one.

**Soft target update.** DQN copies its online network into the target network every few thousand steps. DDPG instead moves the targets a small fraction of the way after every update:

$$
\phi' \leftarrow (1 - \tau)\, \phi' + \tau\, \phi, \qquad \theta' \leftarrow (1 - \tau)\, \theta' + \tau\, \theta
$$

with $\tau$ around 0.005. This is called a **Polyak update**, and it makes the target an exponential moving average of recent networks. The targets change at every step, but slowly and smoothly, which suits actor-critic training where the critic's gradient is being used continuously.

**Exploration.** The behavior action is $\mu_\theta(s) + \text{noise}$. The original paper used temporally correlated (Ornstein-Uhlenbeck) noise, and later practice found that independent Gaussian noise works as well. Implementations also commonly take uniformly random actions for the first few thousand steps to seed the buffer. Because learning is off-policy, the noise affects only which data is collected, not what is being learned about. Evaluation uses the actor without noise.

The code runs DDPG on the linear-quadratic problem. The actor is the single gain $k$. The critic is linear in the features $(s^2, sa, a^2)$, which is exactly the right family, so anything that goes wrong would be the algorithm's fault and not the function class's. Everything else is as described: noisy behavior, a buffer, minibatches, target copies with Polyak updates.

```python
def lq_features(s, a):
    return np.stack([s * s, s * a, a * a], axis=-1)


def ddpg_on_lq(steps=6000, batch=32, actor_lr=0.02, critic_lr=0.1, tau=0.02, noise=0.3, seed=0):
    rng = np.random.default_rng(seed)
    k, w = 0.5, np.zeros(3)                        # actor a = -k s, critic Q = w . features
    k_target, w_target = k, w.copy()
    buffer = np.zeros((steps, 4))
    s = rng.uniform(-1, 1)
    for t in range(steps):
        a = -k * s + noise * rng.normal()                           # exploration noise on the action
        s_next = A_LQ * s + B_LQ * a
        buffer[t] = (s, a, -(Q_COST * s * s + R_COST * a * a), s_next)
        s = s_next if (t + 1) % 20 else rng.uniform(-1, 1)          # 20-step episodes
        if t < batch:
            continue
        S, A, R, S_next = buffer[rng.integers(t + 1, size=batch)].T  # replay: a random minibatch
        # Critic: regress toward targets computed with the slow copies of both networks.
        y = R + GAMMA_LQ * lq_features(S_next, -k_target * S_next) @ w_target
        phi = lq_features(S, A)
        w += critic_lr * ((y - phi @ w)[:, None] * phi).mean(axis=0)
        # Actor: recompute the action for each stored state and push it uphill on the critic.
        dq_da = w[1] * S + 2 * w[2] * (-k * S)
        k += actor_lr * np.mean(-S * dq_da)                         # d mu / d k = -s
        # Polyak (soft) target updates.
        k_target += tau * (k - k_target)
        w_target += tau * (w - w_target)
    return k, w


def test_ddpg_finds_the_optimal_gain():
    k_star, p_star = lq_optimal_gain()
    true_w = -np.array([Q_COST + GAMMA_LQ * p_star * A_LQ ** 2,       # exact Q* in the same features
                        2 * GAMMA_LQ * p_star * A_LQ * B_LQ,
                        R_COST + GAMMA_LQ * p_star * B_LQ ** 2])
    for seed in (0, 1, 2):
        k, w = ddpg_on_lq(seed=seed)
        assert abs(k - k_star) < 0.05
        assert np.allclose(w, true_w, atol=0.05)
```

Note the actor line. The stored actions `A` are used only by the critic. The actor's update recomputes $-kS$ for the stored states, which is why no importance weights appear.

### Sample-efficient and brittle

**Why it is sample-efficient.** Every transition goes into the buffer and can be used in hundreds of gradient steps, while an on-policy method uses it for a handful. The actor's gradient comes through the critic's slope instead of from noisy returns, so it has low variance. On tasks where each environment step is expensive, such as a physical robot, this is decisive.

**Why it is brittle.** The actor's entire learning signal is the critic's slope $\nabla_a Q_\phi$ at one point per state, and the critic is a neural network fitted to bootstrapped targets.

- **The actor exploits critic errors.** The actor is an optimizer pointed at the critic. If the critic has a spurious bump, the actor climbs it. The target then evaluates the critic at exactly that action, so the error feeds into the next round of targets. This is [maximization bias](./td-and-q-learning#maximization-bias-and-double-q-learning) in continuous form, and nothing in DDPG counteracts it.
- **Actor and critic chase each other.** A wrong critic produces a wrong actor, which changes the data and the targets.
- **Exploration is undirected.** Fixed-size noise around a deterministic action explores poorly when the noise scale is wrong for the task, and it must be tuned per problem.
- **All three ingredients of the [deadly triad](./td-and-q-learning#why-the-naive-version-fails) are present**: function approximation, bootstrapping and off-policy data.

The toy above is immune to most of this, because its three-parameter critic class contains the truth. With deep networks, DDPG's results vary a lot with hyperparameters and seeds. The next two algorithms are largely answers to that list.

## TD3: three fixes

**Twin delayed DDPG** (TD3; Fujimoto, van Hoof and Meger, ICML 2018) keeps DDPG's structure and makes three changes. Each one targets a specific failure.

### Fix 1: clipped double Q-learning

**The failure: overestimation.** The actor picks, by design, an action where the critic's value is high. The critic's value there is high partly because the action is good and partly because the critic's error happens to be positive there. Selecting on a noisy quantity and then reading off the same quantity gives a number that is too high on average. Bootstrapping then copies the inflated number into the targets of earlier states, and the bias accumulates.

In the discrete case, [double Q-learning](./td-and-q-learning#maximization-bias-and-double-q-learning) fixes this by selecting with one estimate and evaluating with an independent one. In actor-critic training the two critics are never really independent: they learn from the same buffer, and the actor is trained against one of them. So the second critic's value at the chosen action can still be too high. TD3 takes the more pessimistic route. Train two critics $Q_{\phi_1}, Q_{\phi_2}$ with different initializations, and use the **smaller** of their target values for both:

$$
y = r + \gamma\, (1 - \text{done})\, \min_{j = 1, 2} Q_{\phi_j'}(s', a')
$$

<figure>
<svg viewBox="0 0 360 232" width="360" role="img" aria-label="The target actor with clipped noise feeds an action to two target critics. Their two values go into a minimum, which forms the shared target for both critics.">
  <defs><marker id="cc-arr2" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.4">
    <rect x="95" y="10" width="170" height="36" rx="6"/>
    <rect x="25" y="84" width="140" height="36" rx="6"/>
    <rect x="195" y="84" width="140" height="36" rx="6"/>
    <rect x="130" y="156" width="100" height="34" rx="6"/>
    <path d="M150 46 L100 82" marker-end="url(#cc-arr2)"/>
    <path d="M210 46 L260 82" marker-end="url(#cc-arr2)"/>
    <path d="M100 120 L158 154" marker-end="url(#cc-arr2)"/>
    <path d="M260 120 L202 154" marker-end="url(#cc-arr2)"/>
    <path d="M180 190 V206" marker-end="url(#cc-arr2)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="180" y="33">target actor + clipped noise</text>
    <text x="95" y="107">target critic 1</text>
    <text x="265" y="107">target critic 2</text>
    <text x="180" y="178">take the min</text>
    <text x="180" y="224">y = r + γ · min, the target for both critics</text>
    <text x="96" y="68">a′</text>
    <text x="264" y="68">a′</text>
  </g>
</svg>
<figcaption>TD3's target. The smoothed target action is scored by two target critics, and both online critics regress toward the reward plus the discounted smaller score.</figcaption>
</figure>

The minimum of two noisy estimates is biased **downward**. That is the intended trade. An overestimated action attracts the actor, gets selected, and feeds its inflated value back into the targets: a self-reinforcing loop. An underestimated action is simply avoided, so its error is not propagated. Underestimation is the safer of the two mistakes.

### Fix 2: delayed policy updates

**The failure: the actor chases a critic that has not settled.** Updating the actor against a poor critic produces a poor actor, which changes the targets the critic is trying to fit. TD3 updates the actor and all target networks less often than the critics, once for every two critic updates in the paper's setup. The critic gets a chance to reduce its error on the current policy before the policy moves again.

### Fix 3: target policy smoothing

**The failure: sharp peaks.** A deterministic target policy evaluates the target critic at a single point. If the critic has a narrow incorrect peak, the target lands exactly on it. TD3 adds a small clipped noise to the **target** action, then clips to the action bounds:

$$
a' = \operatorname{clip}\big(\mu_{\theta'}(s') + \operatorname{clip}(\epsilon, -c, c),\ a_{\text{low}},\ a_{\text{high}}\big), \qquad \epsilon \sim \mathcal{N}(0, \sigma^2)
$$

Over many updates the target becomes an average of the critic over a small neighborhood of the action. This encodes a reasonable prior: similar actions should have similar values. It is a regularizer on the critic and is separate from exploration noise, which is added to the action sent to the environment.

### Seeing the overestimation

The experiment below strips the problem down to one state. The true value of action $a$ is $-a^2$, so the best action is 0 with value 0. A "critic" is the truth plus a smooth random error, standing in for a network's approximation error. The "actor" picks the action that maximizes critic 1.

```python
def noisy_critic(actions, rng, scale=0.3, waves=8):
    """The true value -a^2 plus a smooth random error, as a fitted critic would have."""
    freq = rng.uniform(1, 6, size=waves)
    phase = rng.uniform(0, 2 * np.pi, size=waves)
    amp = rng.normal(size=waves) * scale / np.sqrt(waves / 2)
    return -actions ** 2 + (amp * np.sin(np.outer(actions, freq) + phase)).sum(axis=1)


def overestimation_experiment(trials=2000, seed=0):
    rng = np.random.default_rng(seed)
    actions = np.linspace(-1, 1, 201)
    single, clipped, smoothed, truth = [], [], [], []
    for _ in range(trials):
        q1, q2 = noisy_critic(actions, rng), noisy_critic(actions, rng)
        i = int(q1.argmax())                               # the actor climbs critic 1
        truth.append(-actions[i] ** 2)                     # what that action is really worth
        single.append(q1[i])                               # DDPG's estimate of it
        clipped.append(min(q1[i], q2[i]))                  # TD3's clipped double-Q estimate
        smoothed.append(q1[max(i - 20, 0): i + 21].mean()) # critic 1 averaged over nearby actions
    return np.mean(single), np.mean(clipped), np.mean(smoothed), np.mean(truth)


def test_min_of_two_critics_removes_overestimation():
    single, clipped, smoothed, truth = overestimation_experiment()
    assert truth < 0                          # the chosen action is never better than the best action
    assert single > 0.15                      # one critic: above even the best achievable value, 0
    assert single - truth > 0.25              # a large overestimate of the chosen action
    assert clipped < truth                    # min of two: errs on the low side instead
    assert abs(clipped - truth) < 0.3 * (single - truth)
    assert truth < smoothed < single          # smoothing the target removes part of the bias
```

With one critic, the estimated value of the chosen action averages about $+0.21$, although no action is worth more than 0 and the chosen action is really worth about $-0.09$. The minimum of two critics averages about $-0.14$: slightly pessimistic, and several times closer to the truth. Averaging the single critic over neighboring actions, as target smoothing does over many updates, also pulls the estimate down. In a real agent the single-critic error is not a one-time 0.3. It enters every target and is multiplied through the bootstrap at every step.

## Maximum-entropy RL and SAC

TD3 patches a deterministic actor. **Soft actor-critic** (SAC; Haarnoja, Zhou, Abbeel and Levine, ICML 2018) changes the objective so that a stochastic actor, and with it exploration, comes out of the mathematics.

### The entropy-augmented objective

Standard RL maximizes expected return. **Maximum-entropy RL** is a formulation in which the agent is also paid, at every step, for the entropy of its policy at the state it is in:

$$
J(\pi) = \mathbb{E}_\pi\Big[ \sum_t \gamma^t \big( r_t + \alpha\, H(\pi(\cdot \mid s_t)) \big) \Big], \qquad H(\pi(\cdot \mid s)) = \mathbb{E}_{a \sim \pi}\big[ -\log \pi(a \mid s) \big]
$$

[Entropy](../math/information-theory) measures how spread out the action distribution is. The **temperature** $\alpha$ is the exchange rate between reward and randomness: the agent will give up to $\alpha$ units of reward to gain one unit of entropy. As $\alpha \to 0$ this is ordinary RL. With large $\alpha$ the agent acts almost uniformly at random.

This differs from the entropy bonus in [PPO's loss](./actor-critic-and-ppo#the-full-algorithm), which regularizes the current update. Here entropy is part of the return, so the agent is also rewarded for reaching **states** from which it can keep acting randomly without losing reward. Two things follow:

- **Exploration is built in and state-dependent.** Where the critic says actions differ little, the policy stays wide. Where one action is clearly better, it narrows. No noise scale to tune by hand.
- **Ties are not broken arbitrarily.** If two ways of doing the task are equally good, the optimal policy keeps both, instead of committing to one and forgetting the other.

### Soft value functions

The value functions are redefined to include the entropy payments. The **soft** state value of a policy is

$$
V(s) = \mathbb{E}_{a \sim \pi}\big[ Q(s, a) - \alpha \log \pi(a \mid s) \big]
$$

the expected Q-value plus $\alpha$ times the entropy at $s$, and the soft Q-function satisfies the usual Bellman equation with that $V$: $Q(s, a) = r + \gamma\, \mathbb{E}_{s'}[V(s')]$.

Which policy maximizes $\mathbb{E}_{a \sim \pi}[Q(s, a)] + \alpha H(\pi)$ at a state? With a finite set of actions the answer has a closed form, the **Boltzmann policy**, and the maximum it achieves is a log-sum-exp:

$$
\pi(a \mid s) = \frac{e^{Q(s, a) / \alpha}}{\sum_{b} e^{Q(s, b) / \alpha}}, \qquad V(s) = \alpha \log \sum_a e^{Q(s, a) / \alpha}
$$

So "soft" has a precise meaning: the hard max of Q-learning becomes a smooth maximum, and the greedy policy becomes a softmax over Q-values with temperature $\alpha$.

```python
def soft_value(q, alpha):
    """alpha * log sum exp(q / alpha), computed stably."""
    m = q.max()
    return m + alpha * np.log(np.sum(np.exp((q - m) / alpha)))


def boltzmann_policy(q, alpha):
    z = np.exp((q - q.max()) / alpha)
    return z / z.sum()


def entropy_regularized_objective(pi, q, alpha):
    return float(np.sum(pi * q) - alpha * np.sum(pi * np.log(pi)))


def test_boltzmann_policy_maximizes_the_soft_objective():
    rng = np.random.default_rng(0)
    q, alpha = np.array([1.0, 2.0, 0.0, 1.9]), 0.5
    best = boltzmann_policy(q, alpha)
    assert np.isclose(entropy_regularized_objective(best, q, alpha), soft_value(q, alpha))
    for _ in range(500):                                        # no other distribution does better
        other = rng.dirichlet(np.ones(4))
        assert entropy_regularized_objective(other, q, alpha) <= soft_value(q, alpha) + 1e-12
    assert best[1] > best[3] > best[0] > best[2] > 0            # ordered by value, never zero
    assert np.isclose(soft_value(q, 1e-3), q.max(), atol=1e-2)  # alpha -> 0 recovers the hard max
    assert np.allclose(boltzmann_policy(q, 100.0), 0.25, atol=0.01)   # large alpha: near uniform
```

With continuous actions the sum becomes an integral that cannot be computed, and sampling from $e^{Q/\alpha}$ directly is hard. SAC's answer is the same amortization as before: train a network policy to be as close as possible to that Boltzmann distribution.

### The actor update and reparameterization

The actor is a tanh-squashed Gaussian. It should maximize, over states from the buffer,

$$
J_\pi(\theta) = \mathbb{E}_{s \sim \mathcal{D}}\; \mathbb{E}_{a \sim \pi_\theta(\cdot \mid s)}\big[ Q_\phi(s, a) - \alpha \log \pi_\theta(a \mid s) \big]
$$

The parameters $\theta$ appear in the distribution the expectation is taken over. There are two ways to differentiate such an expectation.

**The score-function estimator** is the log-derivative trick from [Policy gradients](./policy-gradients#step-1-the-log-derivative-trick): $\nabla_\theta \mathbb{E}_{a \sim \pi_\theta}[f(a)] = \mathbb{E}[f(a)\, \nabla_\theta \log \pi_\theta(a)]$. It only needs the **value** of $f$ at sampled actions.

**The reparameterization estimator** rewrites the sample as a deterministic function of the parameters and independent noise, $a = g_\theta(s, \epsilon) = \tanh(\mu_\theta(s) + \sigma_\theta(s)\, \epsilon)$ with $\epsilon \sim \mathcal{N}(0, I)$. The expectation is now over $\epsilon$, whose distribution does not depend on $\theta$, so the gradient moves inside:

$$
\nabla_\theta\, \mathbb{E}_{\epsilon}\big[ f(g_\theta(s, \epsilon)) \big] = \mathbb{E}_{\epsilon}\big[ \nabla_a f(a)\, \nabla_\theta g_\theta(s, \epsilon) \big]
$$

This is the same trick that trains a VAE's encoder ([Generative models](../deep-learning/generative-models#the-reparameterization-trick)), and it is the deterministic policy gradient again, with noise as an extra input to the actor. It needs the **slope** of $f$, which is available here because $f$ is a differentiable critic.

**Why reparameterization has lower variance.** Take one dimension, $a = \mu + \sigma \epsilon$, and the gradient with respect to $\mu$. The two single-sample estimates are

$$
\text{score: } f(a)\, \frac{a - \mu}{\sigma^2} = \frac{f(\mu + \sigma\epsilon)\, \epsilon}{\sigma}, \qquad \text{reparameterized: } f'(\mu + \sigma \epsilon)
$$

Suppose $f$ is a constant $C$. The true gradient is zero. The reparameterized estimate is exactly zero for every sample. The score estimate is $C \epsilon / \sigma$: zero only on average, with variance $C^2 / \sigma^2$ that **grows** as the policy becomes more precise. The score estimator learns the slope of $f$ indirectly, by correlating noisy values of $f$ with the noise that produced them. The reparameterized estimator is handed the slope. Its variance comes only from how much the slope itself varies across the policy's width.

For the quadratic $f(a) = -(a - 2)^2$ this can be computed by hand: the reparameterized estimate is $-2(\mu + \sigma\epsilon - 2)$, with mean $-2(\mu - 2)$ and variance $4\sigma^2$.

```python
def mean_gradient_estimates(mu=0.0, sigma=1.0, samples=100_000, seed=0):
    """Single-sample estimates of d/dmu and d/dsigma of E[f(a)], f(a) = -(a - 2)^2, a ~ N(mu, sigma^2)."""
    eps = np.random.default_rng(seed).normal(size=samples)
    a = mu + sigma * eps
    f, df = -(a - 2) ** 2, -2 * (a - 2)
    score_mu = f * (a - mu) / sigma ** 2                         # f(a) * d log p / d mu
    score_sigma = f * ((a - mu) ** 2 / sigma ** 3 - 1 / sigma)   # f(a) * d log p / d sigma
    return score_mu, df, score_sigma, df * eps                   # reparameterized: f'(a) * da/dparam


def test_reparameterization_has_lower_variance():
    score_mu, reparam_mu, score_sigma, reparam_sigma = mean_gradient_estimates()
    # E[f] = -((mu - 2)^2 + sigma^2), so the true gradients at mu = 0, sigma = 1 are 4 and -2.
    assert abs(score_mu.mean() - 4.0) < 0.1 and abs(reparam_mu.mean() - 4.0) < 0.05     # both unbiased
    assert abs(score_sigma.mean() + 2.0) < 0.2 and abs(reparam_sigma.mean() + 2.0) < 0.05
    assert abs(reparam_mu.var() - 4.0) < 0.1                     # 4 sigma^2, as derived
    assert score_mu.var() > 15 * reparam_mu.var()                # about 88 against 4
    assert score_sigma.var() > 10 * reparam_sigma.var()
```

The cost of the low variance is a dependence on the critic's slope being right. The score-function estimator works with any black-box return, including discrete actions and non-differentiable rewards. The reparameterized one is only as good as $\nabla_a Q_\phi$.

### The full algorithm

SAC combines the pieces already built.

- **Twin critics with the minimum**, as in TD3, against overestimation. The target also carries the entropy term, and the next action is **sampled from the current policy**:

$$
y = r + \gamma\, (1 - \text{done}) \Big( \min_{j=1,2} Q_{\phi_j'}(s', a') - \alpha \log \pi_\theta(a' \mid s') \Big), \qquad a' \sim \pi_\theta(\cdot \mid s')
$$

- **A reparameterized actor update**: ascend $\min_j Q_{\phi_j}(s, a_\theta) - \alpha \log \pi_\theta(a_\theta \mid s)$ with $a_\theta = \tanh(\mu_\theta(s) + \sigma_\theta(s)\epsilon)$, using the tanh-corrected log-probability from earlier.
- **Polyak-averaged target critics**. There is no target actor: sampling the next action from a stochastic policy already smooths the target, which is the job target policy smoothing does in TD3.
- **A replay buffer**. The algorithm is fully off-policy.

<figure>
<svg viewBox="0 0 360 250" width="360" role="img" aria-label="The SAC loop. The actor acts in the environment, transitions go to a replay buffer, minibatches train twin critics, the critics' action gradient trains the actor, and a temperature term supplies an entropy bonus to both actor and critics.">
  <defs><marker id="cc-arr3" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.4">
    <rect x="15" y="12" width="140" height="34" rx="6"/>
    <rect x="205" y="12" width="140" height="34" rx="6"/>
    <rect x="15" y="108" width="140" height="48" rx="6"/>
    <rect x="205" y="108" width="140" height="48" rx="6"/>
    <rect x="95" y="204" width="170" height="34" rx="6" stroke-dasharray="5 4"/>
    <path d="M85 108 V48" marker-end="url(#cc-arr3)"/>
    <path d="M155 29 H203" marker-end="url(#cc-arr3)"/>
    <path d="M275 46 V106" marker-end="url(#cc-arr3)"/>
    <path d="M205 132 H157" marker-end="url(#cc-arr3)"/>
    <path d="M130 204 L95 158" marker-end="url(#cc-arr3)"/>
    <path d="M230 204 L265 158" marker-end="url(#cc-arr3)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="85" y="33">environment</text>
    <text x="275" y="33">replay buffer</text>
    <text x="85" y="128">actor</text>
    <text x="85" y="145">a = tanh(μ + σε)</text>
    <text x="275" y="128">twin critics</text>
    <text x="275" y="145">min(Q1, Q2)</text>
    <text x="180" y="225">entropy term: −α log π</text>
    <text x="112" y="82">action</text>
    <text x="316" y="82">minibatch</text>
    <text x="180" y="124">∂Q/∂a</text>
  </g>
</svg>
<figcaption>Soft actor-critic. Data flows from the actor through the environment into the buffer. The critics learn from minibatches, the actor learns from the critics' slope through the reparameterized action, and the entropy term, weighted by the temperature α, enters both the critics' target and the actor's objective.</figcaption>
</figure>

### What the temperature does, and tuning it automatically

A one-state problem makes the trade visible. Let $Q(a) = -(a - 1)^2$ and let the policy be an unsquashed Gaussian $\mathcal{N}(\mu, \sigma^2)$, whose entropy is $\log \sigma + \tfrac12 \log(2\pi e)$. The objective is

$$
\mathbb{E}[Q(a)] + \alpha H = -(\mu - 1)^2 - \sigma^2 + \alpha \log \sigma + \text{const}
$$

The best mean is $\mu = 1$ regardless of $\alpha$. Setting the derivative in $\sigma$ to zero, $-2\sigma + \alpha / \sigma = 0$, gives $\sigma^2 = \alpha / 2$. The temperature directly sets how wide the policy stays: wider when $\alpha$ is large, and wider when $Q$ is flatter (a flatter $Q$ would have a smaller coefficient on $\sigma^2$).

That also exposes the problem with a fixed $\alpha$. Its meaning depends on the scale of the rewards. Multiply every reward by 10 and the same $\alpha$ buys a tenth of the randomness. The follow-up paper (Haarnoja et al., "Soft Actor-Critic Algorithms and Applications", 2018) therefore specifies the desired **entropy** instead and lets $\alpha$ adjust. Formally, maximize return subject to the constraint that the policy's average entropy is at least a target $\bar{H}$. Then $\alpha$ is the dual variable of that constraint ([Constrained optimization and duality](../math/constrained-optimization)), updated by gradient descent on

$$
J(\alpha) = \mathbb{E}_{a \sim \pi}\big[ -\alpha \big( \log \pi(a \mid s) + \bar{H} \big) \big]
$$

The gradient with respect to $\alpha$ is (current entropy) minus (target entropy). If the policy is more random than the target, $\alpha$ falls and the actor is allowed to sharpen. If the policy has become too narrow, $\alpha$ rises and pushes it back out. A common default for the target is minus the number of action dimensions. The same paper demonstrates SAC on real robots: locomotion for a quadruped and manipulation with a dexterous hand.

```python
def sac_on_one_state(alpha=0.5, target_entropy=None, steps=4000, lr=0.02, batch=16, seed=0):
    """Reparameterized ascent on E[Q(a)] + alpha * entropy for Q(a) = -(a - 1)^2, a ~ N(mu, sigma^2)."""
    rng = np.random.default_rng(seed)
    mu, log_std, log_alpha = -1.0, 0.0, np.log(alpha)
    tail = []                                                # average the last 1000 noisy iterates
    for step in range(steps):
        eps = rng.normal(size=batch)
        std = np.exp(log_std)
        a = mu + std * eps                                   # the reparameterized action
        dq_da = -2 * (a - 1)
        mu += lr * dq_da.mean()                              # da/dmu = 1
        log_std += lr * ((dq_da * eps * std).mean() + np.exp(log_alpha))   # critic slope + entropy slope
        if target_entropy is not None:
            log_prob = -0.5 * eps ** 2 - log_std - 0.5 * np.log(2 * np.pi)
            log_alpha += lr * (log_prob.mean() + target_entropy)          # descend J(alpha)
        if step >= steps - 1000:
            tail.append((mu, log_std, log_alpha))
    mu, log_std, log_alpha = np.mean(tail, axis=0)
    entropy = log_std + 0.5 * np.log(2 * np.pi * np.e)
    return mu, np.exp(log_std), np.exp(log_alpha), entropy


def test_temperature_sets_the_policy_width():
    for alpha in (0.5, 0.02):
        mu, std, _, _ = sac_on_one_state(alpha=alpha)
        assert abs(mu - 1.0) < 0.03                          # the mean finds the best action
        assert abs(std - np.sqrt(alpha / 2)) < 0.02          # the width is sqrt(alpha / 2)


def test_automatic_temperature_reaches_the_target_entropy():
    mu, std, alpha, entropy = sac_on_one_state(alpha=0.5, target_entropy=0.0, steps=8000)
    assert abs(entropy) < 0.05                               # entropy held at the target
    assert abs(mu - 1.0) < 0.03
    assert abs(alpha - 2 * std ** 2) < 0.02                  # alpha settled where sigma^2 = alpha / 2 holds
```

In the second test nobody chose $\alpha$. The entropy target fixed the width, and $\alpha$ moved until the actor's own optimum produced that width.

### Why SAC became a default

- **It is as sample-efficient as DDPG and TD3**, being off-policy with a replay buffer.
- **Exploration needs no schedule.** The policy's own stochasticity explores, and automatic temperature tuning adapts it during training.
- **It is less sensitive to hyperparameters and seeds** than DDPG. The SAC papers report consistent results across random seeds, which was the main complaint about its predecessors.

Both SAC and TD3 are also the base that offline methods build on: [TD3+BC](./imitation-and-offline-rl#policy-constraint) is TD3 with one extra term.

## On-policy or off-policy for control

PPO and SAC both train Gaussian policies with a critic. They sit at opposite ends of one trade.

| | PPO (on-policy) | SAC (off-policy) |
|---|---|---|
| Use of each transition | A few epochs, then discarded | Many updates from a replay buffer |
| Environment steps needed | Many | Far fewer |
| Compute per environment step | Low | High: often one or more gradient steps per step |
| Stability | Policy change is bounded each iteration | Bootstrapping from off-policy data, so more can go wrong |
| Scaling to parallel environments | Natural: bigger, fresher batches | Less direct benefit |

**Sample efficiency is not wall-clock time.** If environment steps are the scarce resource (a real robot, a slow simulator, a paid API), reuse matters most and off-policy methods win. If steps are nearly free, the question becomes how much improvement each second of computation buys. A GPU physics simulator can step thousands of copies of a robot at once. PPO turns that directly into large, decorrelated, perfectly on-policy batches and takes a few cheap gradient steps on each. Rudin, Hoeller, Reist and Hutter (CoRL 2021) trained quadruped walking policies in minutes on a single workstation GPU this way, with a PPO implementation and thousands of simulated robots in parallel, and transferred them to the real robot. That recipe, massively parallel simulation plus PPO, is the common one for legged locomotion in simulation.

**Stability and simplicity.** PPO has no replay buffer, no target networks and no bootstrapped max, and it mostly fails by learning slowly. Off-policy methods have more interacting parts, and their failures (diverging critics, collapsing entropy) can be abrupt.

In practice: SAC or TD3 when data is expensive, PPO when simulation is cheap and parallel or when a simple, robust baseline is wanted.

## Practical matters

**Normalize observations.** Joint angles, velocities and distances arrive on wildly different scales, and networks train poorly on such inputs. Keep a running mean and standard deviation per observation dimension, and feed the network standardized values. Stop updating the statistics at evaluation time, and save them with the policy: a policy without its normalizer is a different policy.

**Mind the reward scale.** It sets the size of the critic's regression targets and gradients. On-policy code often divides rewards by a running estimate of the standard deviation of returns. In SAC with a fixed $\alpha$, rescaling rewards changes the entropy trade, as shown above.

**Action repeat.** Simulators often step far faster than decisions need to change. Holding each chosen action for several simulator steps shortens the horizon the agent must reason over and makes exploration noise persist long enough to move the system. Too much repeat makes fine control impossible, so the control frequency is a consequential hyperparameter.

**Time limits are not terminations.** Control episodes are usually cut off by a step limit, and the target at a cutoff must still bootstrap from the next state, as [the TD chapter's traps](./td-and-q-learning#common-traps) warn.

**The deadly triad, in brief.** DDPG, TD3 and SAC all combine function approximation, bootstrapping and off-policy data, the combination that [can make value estimates diverge](./td-and-q-learning#why-the-naive-version-fails). Target networks, twin critics, and modest ratios of gradient steps to environment steps are mitigations, not guarantees. Watch the critic's predicted values during training. Q-values that keep growing past any return the agent has actually achieved are the classic sign of trouble.

**Evaluate with several seeds.** Deep RL results vary a great deal from run to run with identical settings. Henderson et al. (AAAI 2018) showed that seeds, implementation details and hyperparameters can change conclusions about which algorithm is better. Report a mean and a spread over several independent runs, evaluate the policy without exploration noise, and be suspicious of any comparison made on one or two seeds.

**Sim-to-real.** Policies are usually trained in simulation and deployed on hardware, and no simulator matches the real world's friction, delays, sensor noise or motor response. **Domain randomization** is a technique that trains over many randomly perturbed versions of the simulator (masses, friction, latencies, lighting and textures for vision) so that the real world looks like one more variation. Tobin et al. (2017) introduced the term for vision, training an object detector on non-realistic randomized renderings that then worked on real camera images. Too little randomization overfits to the simulator, and too much makes the policy overly cautious.

Two neighbors of this chapter's methods are covered elsewhere. If a model of the dynamics is known or learnable, planning with it can be far more sample-efficient: see [model-predictive control and world models](./model-based-and-search#world-models-for-continuous-control). If there is a log of past behavior and no ability to interact, see [offline RL](./imitation-and-offline-rl#offline-rl), where the overestimation problem of this chapter becomes the central obstacle.

### The four algorithms side by side

| Algorithm | Policy and data | Key mechanisms | Main weakness |
|---|---|---|---|
| DDPG | Deterministic actor, off-policy replay | Deterministic policy gradient, one critic, target networks with Polyak updates, action noise | Overestimation, sensitive to hyperparameters and seeds |
| TD3 | Deterministic actor, off-policy replay | Minimum of two critics, delayed actor updates, target policy smoothing | Exploration noise still hand-tuned |
| SAC | Stochastic (squashed Gaussian) actor, off-policy replay | Entropy-augmented objective, twin critics, reparameterized actor, automatic temperature | More compute per step, depends on the critic's slope |
| PPO | Stochastic (Gaussian) actor, on-policy batches | Clipped surrogate objective, GAE, several epochs per batch | Needs many environment steps |

## From one agent to many

Everything so far assumed one learner in a fixed environment. Put two learning agents in the same world and the foundations shift.

### Markov games

A **Markov game** is the multi-agent generalization of an MDP, also called a **stochastic game**. Shapley defined stochastic games in 1953, and Littman (1994) proposed them as the framework for multi-agent RL. A Markov game has:

- a set of $N$ agents and a set of states $S$,
- an action set $A_i$ for each agent, with the **joint action** $\mathbf{a} = (a_1, \dots, a_N)$,
- a transition function $P(s' \mid s, \mathbf{a})$ that depends on everyone's actions,
- a reward function $R_i(s, \mathbf{a})$ **for each agent**, and a discount $\gamma$.

With $N = 1$ this is an MDP. With one state and one step it is a [normal-form game](../math/game-theory#normal-form-games). Often each agent sees only its own observation $o_i$ instead of the full state.

The reward structure decides what kind of problem it is:

| Setting | Rewards | Example | Target |
|---|---|---|---|
| Cooperative | All agents share one reward | A team of warehouse robots | The best joint policy |
| Competitive | Two players, rewards sum to zero | Board games, one-on-one video games | A minimax ([zero-sum](../math/game-theory#zero-sum-games)) strategy |
| Mixed (general-sum) | Partly aligned, partly opposed | Traffic, negotiation, team sports | Some equilibrium, and which one matters |

### What breaks

**Non-stationarity.** Pick one agent and fold the others into its environment. The transition it experiences is

$$
P_i(s' \mid s, a_i) = \sum_{\mathbf{a}_{-i}} \Big( \prod_{j \ne i} \pi_j(a_j \mid s) \Big)\, P(s' \mid s, a_i, \mathbf{a}_{-i})
$$

where $\mathbf{a}_{-i}$ are the other agents' actions. This depends on the other agents' policies $\pi_j$, and those are **changing** as they learn. From agent $i$'s point of view the same state and action lead to different outcomes this week than last week, for reasons not contained in the state. The [Markov property](./mdps#the-markov-property) fails for the single-agent view, and with it the convergence arguments behind Q-learning. A replay buffer makes this worse: old transitions were generated against opponents or teammates that no longer exist.

**Credit assignment across agents.** In a cooperative game one team reward arrives for the joint action. Each agent must work out whether **its** action helped. An agent can be rewarded for doing nothing useful because its teammates did well, or punished for a good action because a teammate explored. Single-agent RL has credit assignment across time. Multi-agent RL has it across agents as well.

**No single notion of optimal.** A lone agent has an optimal value function. In a game, the best policy for one agent depends on the others' policies, and the natural target is an equilibrium: a set of policies where nobody gains by changing alone ([Nash equilibrium](../math/game-theory#nash-equilibrium)). Zero-sum games have a well-defined value. Cooperative and mixed games can have many equilibria of very different quality, and which one learning reaches depends on initialization and exploration. That is the [equilibrium-selection problem](../math/game-theory#multi-agent-reinforcement-learning-and-equilibrium-selection).

**Scale.** The joint action space is the product of the individual ones, so treating the team as one big agent meets the exponential growth from the start of this chapter, with agents in place of joints.

## Independent learners

The simplest approach ignores all of that. Give each agent its own single-agent algorithm (Q-learning, PPO, anything) and let it treat everyone else as part of the environment. With Q-learning this is known as independent Q-learning, studied by Tan (1993).

It has real advantages: no extra machinery, no communication, and it scales to many agents. It often works in practice, particularly in cooperative tasks where agents share parameters. Yu et al. (2021) found that PPO-based methods with little multi-agent-specific design performed strongly on several standard cooperative benchmarks. But there is no guarantee behind it, and the two-action games below show both outcomes. Each agent is an independent policy-gradient learner with a single logit, following the exact expected gradient of its own payoff.

```python
def logistic(x):
    return 1.0 / (1.0 + np.exp(-x))


def independent_policy_gradient(R1, R2, init, steps=6000, lr=0.05, seed=None):
    """Two independent learners in a 2x2 game. Each keeps one logit; p, q = P(action 0).

    R1[a, b], R2[a, b] are the payoffs to agents 1 and 2. With seed=None each follows the exact
    expected gradient of its own payoff; with a seed, a one-sample REINFORCE estimate.
    """
    rng = None if seed is None else np.random.default_rng(seed)
    z = np.array(init, dtype=float)
    history = np.zeros((steps, 2))
    for t in range(steps):
        p, q = logistic(z)
        history[t] = p, q
        if rng is None:
            g1 = p * (1 - p) * (q * (R1[0, 0] - R1[1, 0]) + (1 - q) * (R1[0, 1] - R1[1, 1]))
            g2 = q * (1 - q) * (p * (R2[0, 0] - R2[0, 1]) + (1 - p) * (R2[1, 0] - R2[1, 1]))
        else:
            a, b = int(rng.random() > p), int(rng.random() > q)
            g1 = R1[a, b] * ((1 - p) if a == 0 else -p)          # reward * d log pi / d logit
            g2 = R2[a, b] * ((1 - q) if b == 0 else -q)
        z += lr * np.array([g1, g2])
    return history


MATCHING_PENNIES = np.array([[1.0, -1.0], [-1.0, 1.0]])        # agent 1 wants to match
COORDINATION = np.array([[2.0, 0.0], [0.0, 1.0]])               # both get 2 at (0, 0), 1 at (1, 1)


def test_independent_learners_cycle_in_matching_pennies():
    h = independent_policy_gradient(MATCHING_PENNIES, -MATCHING_PENNIES, init=(0.3, -0.2), steps=20000)
    distance = np.abs(h - 0.5).max(axis=1)                      # distance from the equilibrium (1/2, 1/2)
    assert distance[:200].mean() < 0.1 and distance[-2000:].mean() > 0.2   # spirals away, not in
    crossings = np.sum(np.diff(np.sign(h[:, 0] - 0.5)) != 0)
    assert crossings > 30                                       # keeps swinging from one side to the other
    assert np.allclose(h.mean(axis=0), 0.5, atol=0.02)          # yet the time average is the equilibrium


def test_independent_learners_converge_in_a_coordination_game():
    good = independent_policy_gradient(COORDINATION, COORDINATION, init=(0.3, -0.2))
    assert np.all(good[-1] > 0.99)                              # both settle on action 0: payoff 2
    bad = independent_policy_gradient(COORDINATION, COORDINATION, init=(-1.0, -1.0))
    assert np.all(bad[-1] < 0.01)                               # both settle on action 1: payoff 1
    # With sampled gradients, the same start can end at either equilibrium depending on the seed.
    ends = [independent_policy_gradient(COORDINATION, COORDINATION, init=(-0.8, -0.8), steps=8000, seed=s)[-1, 0]
            for s in range(6)]
    assert min(ends) < 0.01 and max(ends) > 0.99
```

**Matching pennies** is zero-sum with a single equilibrium: both players randomize 50/50 ([derived here](../math/game-theory#a-game-with-no-pure-equilibrium)). The independent learners never settle there. Whenever one leans toward heads, the other's best move is to exploit it, which makes the first want to switch, and so on. The policies orbit the equilibrium and drift outward. This is the rotation analyzed in [why gradient descent-ascent cycles](../math/game-theory#why-gradient-descent-ascent-cycles). The time **average** of the policies is close to the equilibrium, which is the general pattern for [no-regret dynamics in zero-sum games](../math/game-theory#learning-dynamics-that-find-the-equilibrium): averages converge even when the current policies do not.

**The coordination game** has two pure equilibria, and here independent learning converges. Each agent's improvement helps the other, so the feedback reinforces instead of rotating. Which equilibrium it converges to is another matter. Action 0 is worth playing only if the partner plays it more than a third of the time. Starting below that threshold, both agents rationally retreat to the worse convention and stay there, and with sampling noise the outcome from one starting point varies by seed. Independent learners find **an** equilibrium of a cooperative game, not necessarily the good one.

## Centralized training, decentralized execution

Most deployed multi-agent systems must act on local information: each robot has its own sensors. But training usually happens in a simulator where everything is visible. **Centralized training with decentralized execution** (CTDE) is the design principle that uses global information during training to produce policies that need only local observations at run time.

### A centralized critic

In an actor-critic method the critic exists only during training. So the critic can be given everything, while the actors stay local. **MADDPG** (Lowe et al., NeurIPS 2017) does this with DDPG: each agent $i$ has an actor $\mu_i(o_i)$ on its own observation and a critic $Q_i(s, a_1, \dots, a_N)$ that sees the state and **every agent's action**.

<figure>
<svg viewBox="0 0 360 236" width="360" role="img" aria-label="One centralized critic at the top receives the observations and actions of three actors. Each actor at the bottom sees only its own observation. The critic is used in training only.">
  <defs><marker id="cc-arr4" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.4">
    <rect x="50" y="12" width="260" height="48" rx="6" stroke-dasharray="6 4"/>
    <rect x="12" y="130" width="104" height="48" rx="6"/>
    <rect x="128" y="130" width="104" height="48" rx="6"/>
    <rect x="244" y="130" width="104" height="48" rx="6"/>
    <path d="M64 130 L120 62" marker-end="url(#cc-arr4)"/>
    <path d="M180 130 V62" marker-end="url(#cc-arr4)"/>
    <path d="M296 130 L240 62" marker-end="url(#cc-arr4)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="180" y="32">centralized critic (training only)</text>
    <text x="180" y="49">Q(all observations, all actions)</text>
    <text x="64" y="150">actor 1</text>
    <text x="64" y="167">sees o1 only</text>
    <text x="180" y="150">actor 2</text>
    <text x="180" y="167">sees o2 only</text>
    <text x="296" y="150">actor 3</text>
    <text x="296" y="167">sees o3 only</text>
    <text x="56" y="98">a1</text>
    <text x="194" y="98">a2</text>
    <text x="304" y="98">a3</text>
    <text x="180" y="204">At execution the critic is discarded:</text>
    <text x="180" y="222">each actor runs on its own observation.</text>
  </g>
</svg>
<figcaption>Centralized training with decentralized execution. The dashed critic sees everything and exists only to train the actors. The deployed system is the row of actors.</figcaption>
</figure>

Why this helps: the non-stationarity came from the other agents' changing policies being hidden inside the environment. Once the critic conditions on all actions, the hidden part is gone. Given the state and the full joint action, the next state and reward follow the game's fixed $P$ and $R$, however the other policies change. The critic's learning problem is stationary again. Each agent may have its own critic and its own reward, so the method applies to cooperative, competitive and mixed games. The cost is that the critic's input grows with the number of agents.

### Value decomposition for teams

Cooperative teams with a shared reward want a single joint value $Q_{\text{tot}}(s, \mathbf{a})$. Learning it directly needs a max over exponentially many joint actions, and it leaves no per-agent function to act on at execution. Value decomposition methods build $Q_{\text{tot}}$ out of per-agent utilities $Q_i(o_i, a_i)$ in a way that keeps one property: **the joint action that maximizes $Q_{\text{tot}}$ is the one where each agent maximizes its own $Q_i$**. Then every agent can act greedily and locally, and the team's max is computed in time linear in the number of agents.

**VDN** (value decomposition networks; Sunehag et al., 2017) uses a plain sum:

$$
Q_{\text{tot}}(s, \mathbf{a}) = \sum_{i} Q_i(o_i, a_i)
$$

Only $Q_{\text{tot}}$ is trained, by ordinary Q-learning on the team reward. Gradients flow through the sum into each $Q_i$, so each agent learns a utility that reflects its share. A sum is maximized by maximizing each term, so the property holds. The limitation is that an additive function cannot represent any interaction between agents' actions.

**QMIX** (Rashid et al., ICML 2018) observes that a sum is more than the property needs. It is enough for $Q_{\text{tot}}$ to be **monotonic** in each agent's utility:

$$
\frac{\partial Q_{\text{tot}}}{\partial Q_i} \ge 0 \quad \text{for every agent } i
$$

If raising any agent's utility never lowers the total, each agent's own argmax is still the joint argmax. QMIX enforces this with a mixing network whose weights are constrained to be non-negative. Those weights are produced from the global state by a second network, so the way utilities combine can change from state to state. The constraint buys cheap, consistent decentralized action selection. What it costs is the ability to represent payoffs where one agent's best action flips depending on what another does.

```python
def additive_fit(Q):
    """Least-squares fit of Q[a1, a2] by u[a1] + v[a2] (uniform weight on all joint actions)."""
    grand = Q.mean()
    return Q.mean(axis=1) - grand / 2, Q.mean(axis=0) - grand / 2


def decentralized_greedy(u, v):
    return int(u.argmax()), int(v.argmax())


def test_value_decomposition_limits():
    easy = np.array([[1.0, 2.0, 3.0], [2.0, 3.0, 5.0], [3.0, 5.0, 9.0]])
    assert decentralized_greedy(*additive_fit(easy)) == (2, 2)          # finds the best joint action
    # A team game where the best joint action is risky: miscoordinating on action 0 is very costly.
    risky = np.array([[10.0, -20.0, -20.0], [-20.0, 4.0, 4.0], [-20.0, 4.0, 5.0]])
    pick = decentralized_greedy(*additive_fit(risky))
    assert pick == (2, 2) and risky[pick] == 5.0 and risky.max() == 10.0  # settles for 5, misses 10

    # AND-like payoff: not additive, but an exact monotonic mix (the min) of per-agent utilities exists.
    both = np.array([[0.0, 0.0], [0.0, 1.0]])
    u, v = additive_fit(both)
    assert np.abs(u[:, None] + v[None, :] - both).max() > 0.2            # VDN cannot represent it
    q1 = q2 = np.array([0.0, 1.0])
    assert np.array_equal(np.minimum(q1[:, None], q2[None, :]), both)    # a monotonic mixer can

    # Any mixer that is increasing in each utility keeps local argmax = joint argmax.
    rng = np.random.default_rng(0)
    for _ in range(200):
        q1, q2 = rng.normal(size=4), rng.normal(size=5)
        W1, b1, w2 = np.abs(rng.normal(size=(3, 2))), rng.normal(size=3), np.abs(rng.normal(size=3))
        mix = lambda x, y: w2 @ np.maximum(W1 @ np.array([x, y]) + b1, 0.0) + 0.01 * (x + y)
        joint = np.array([[mix(x, y) for y in q2] for x in q1])
        assert np.isclose(joint[q1.argmax(), q2.argmax()], joint.max())
```

The `risky` matrix cannot be represented by **any** monotonic mixing either. To rank the joint action (2, 2) above (0, 2), monotonicity forces agent 1's utility for action 2 above its utility for action 0. By symmetry the same holds for agent 2. But then (2, 2) must be valued at least as high as (0, 0), which contradicts 10 being the largest payoff. Decomposition methods trade expressiveness for tractability, and games that punish miscoordination near the optimum are where the trade hurts.

### Counterfactual baselines

For policy-gradient teams, the credit problem can be attacked directly. **COMA** (counterfactual multi-agent policy gradients; Foerster et al., AAAI 2018) uses a centralized critic to ask, for each agent: how much better was the action you took than your average action would have been, **holding everyone else's actions fixed**?

$$
A_i(s, \mathbf{a}) = Q(s, \mathbf{a}) - \sum_{a_i'} \pi_i(a_i' \mid o_i)\, Q\big(s, (a_i', \mathbf{a}_{-i})\big)
$$

The subtracted term is a baseline that depends on the other agents' actions and not on agent $i$'s, so, as with any [baseline](./policy-gradients#why-it-adds-no-bias), it adds no bias to agent $i$'s gradient. It removes the part of the team's outcome that agent $i$ had nothing to do with.

```python
def counterfactual_advantage(Q, pi_1, a1, a2):
    """Agent 1's advantage: its action against its own policy's average, with agent 2's action fixed."""
    return Q[a1, a2] - pi_1 @ Q[:, a2]


def test_counterfactual_baseline_isolates_one_agents_contribution():
    pi_1 = np.array([0.5, 0.5])
    only_agent_2_matters = np.array([[1.0, 5.0], [1.0, 5.0]])
    # The team got 5, but agent 1's choice made no difference: its advantage is exactly 0.
    assert counterfactual_advantage(only_agent_2_matters, pi_1, a1=0, a2=1) == 0.0
    both_matter = np.array([[1.0, 5.0], [3.0, 9.0]])
    assert counterfactual_advantage(both_matter, pi_1, a1=1, a2=1) == 2.0     # 9 against an average of 7
    assert counterfactual_advantage(both_matter, pi_1, a1=0, a2=1) == -2.0
```

## Competitive settings and self-play

In a two-player zero-sum game there is no teammate to coordinate with and no reward designer to supply an opponent. The standard source of opponents is the agent itself.

**Self-play** is a training scheme in which the agent's opponents are copies of itself. Its appeal is an automatic curriculum: the opponent is always about as strong as the learner, so the games are neither hopeless nor trivial, and every weakness the learner has is one its opponent can find. [AlphaZero](./model-based-and-search#alphago-to-alphazero) learned Go, chess and shogi this way with no human games.

**Why naive self-play can cycle or forget.** Training only against the **latest** copy is a best-response dynamic. In a game with rock-paper-scissors structure it goes around in circles: the agent learns paper to beat its rock-playing self, then scissors to beat paper, then rock again. Each step is an improvement against the current opponent and no progress overall. A neural network adds forgetting to this: the skills for beating strategy A decay while training against B, so old strategies beat the new agent again.

**Playing against a population.** The remedy is to train against a mixture of past selves. Best-responding to the **average** of all past opponents is exactly [fictitious play](../math/game-theory#learning-dynamics-that-find-the-equilibrium), whose averages converge to equilibrium in two-player zero-sum games, and [the game theory chapter](../math/game-theory#self-play-and-fictitious-play) explains why the average is the right object. The sketch below measures the difference using **exploitability**: how much a best-responding opponent gains against a strategy, compared with the value of the game. It is zero exactly at an equilibrium.

```python
ROCK_PAPER_SCISSORS = np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]])   # row player's payoff


def exploitability(A, x):
    """How much a best response wins against mixed strategy x in a symmetric zero-sum game (value 0)."""
    return float(np.max(A @ x))


def self_play(A, rounds, against_population):
    counts = np.zeros(len(A))
    counts[0] = 1.0                                   # start by always playing rock
    latest = counts.copy()
    for _ in range(rounds):
        opponent = counts / counts.sum() if against_population else latest
        latest = np.eye(len(A))[int(np.argmax(A @ opponent))]     # best response
        counts += latest
    return latest, counts / counts.sum()


def test_population_self_play_beats_latest_only():
    latest, _ = self_play(ROCK_PAPER_SCISSORS, 3000, against_population=False)
    assert exploitability(ROCK_PAPER_SCISSORS, latest) == 1.0          # always a pure strategy: fully exploitable
    _, average = self_play(ROCK_PAPER_SCISSORS, 3000, against_population=True)
    assert exploitability(ROCK_PAPER_SCISSORS, average) < 0.05         # the population mixture is near equilibrium
    assert np.allclose(average, 1 / 3, atol=0.05)
```

Large systems apply the same idea with networks in place of tables. AlphaStar (Vinyals et al., Nature 2019) reached Grandmaster level in StarCraft II, ranking above 99.8% of officially ranked human players, by training a **league**: a diverse population of agents that keep adapting strategies and counter-strategies against one another, initialized with the help of human game data. OpenAI Five (2019) defeated the reigning Dota 2 world champions after ten months of large-scale self-play. Lanctot et al. (2017) gave a general formulation: repeatedly train a new policy as a best response to a mixture over the existing population, then add it to the population. They also showed that independently trained RL policies can overfit to the specific partners and opponents they trained with.

One caution about scope. The equilibrium guarantee is for **two-player zero-sum** games, where an equilibrium strategy is safe against any opponent. With more players or general-sum rewards, playing your part of a Nash equilibrium guarantees nothing if the others play a different one.

## Communication, emergent behavior and evaluation

**Communication.** Agents with partial views can benefit from sharing information. A channel can be treated as one more action: the agent emits a message vector that others receive in their next observation, trained by the same reward. Under centralized training, gradients can even flow through the messages from listener to speaker. Protocols learned this way are tuned to the training partners and are rarely interpretable.

**Emergent behavior.** Competitive pressure can produce skills nobody put in the reward: an agent finds a strategy, its opponents find a counter, and the sequence of counters is a curriculum generated by the game itself. The same mechanism also produces exploits of simulator bugs and brittle conventions, so emergence is something to inspect, not assume beneficial.

**Evaluation is hard.** A single-agent score is a property of the agent. A multi-agent score is a property of the agent **and** who it played with.

- **Win rate against a fixed opponent** says little, since the opponent may share the agent's blind spots. Win rate against the agent's own past versions can rise while the agent merely cycles.
- **Exploitability** is the principled measure in zero-sum games, as computed above. It requires a best response, which in a large game means training a new adversary specifically against the frozen agent.
- **Cross-play** is the test for cooperation: pair agents from **independent** training runs. Teams that trained together often score well with each other (self-play score) and poorly with strangers, because they converged to private conventions. Hu et al. (ICML 2020) call coordinating with partners never seen in training zero-shot coordination and show that self-play alone often fails at it.
- **Seeds** matter even more than in single-agent RL, since the seed also selects the equilibrium.

## The bridge to LLM agents

A system of several language-model agents, such as an [orchestrator with workers](../agents/planning-memory-multi-agent#multi-agent-setups), is a multi-agent system in exactly the sense of this chapter: several decision-makers with their own observations (context windows) acting in a shared environment. The difference is that nobody is taking gradient steps. The policies are frozen models, and "learning" happens through prompts, shared notes and memory.

**What carries over.**

- **Partial observability.** Each agent sees its own context, not the full state. Most multi-agent failures in practice are information failures: a worker lacked something the orchestrator knew.
- **Non-stationary teammates.** An agent's teammates change whenever a prompt, a tool or a model version changes. A workflow tuned against one worker's behavior is a convention that can break when the partner is swapped: the cross-play problem.
- **Credit assignment.** When a pipeline of agents produces a bad result, which agent's step caused it? Counterfactual reasoning is the same tool: rerun with one agent's output replaced and see whether the outcome changes.
- **Incentives.** Each agent optimizes what its instructions and its evaluator reward. An orchestrator that accepts a worker's self-reported success rewards reporting success. Agents acting for different parties are in a general-sum game, and [mechanism-design thinking applies](../math/game-theory#incentives-between-ai-agents-and-tools).

**What does not carry over.**

- **The algorithms.** There is no critic, no replay buffer and no per-agent gradient in a deployed agent system. MADDPG and QMIX are not what coordinates LLM agents.
- **The communication problem.** RL agents must invent a protocol from scratch. LLM agents share natural language from the start, which removes the hardest part of learned communication and replaces it with ordinary problems of clarity and context.
- **Convergence concerns.** Cycling and equilibrium selection are properties of learning dynamics. Prompted agents do not drift between episodes unless a memory mechanism makes them.
- **The cost model.** RL assumes millions of cheap episodes. Each LLM-agent step is slow and costly, so coordination is designed and tested, not learned by trial and error.

When language models are trained with RL, the single-agent story of [RL for language models](./rl-for-llms) applies, and training them against each other or against themselves brings the self-play material of this chapter back into play.

## Common traps

- **Forgetting the tanh correction.** The log-probability of a squashed action is the Gaussian log-probability minus $\sum \log(1 - \tanh^2 u)$. Leaving it out silently corrupts SAC's entropy term.
- **Computing the squashed log-probability from the action.** Recovering $u$ with $\operatorname{arctanh}(a)$ is numerically unstable near the bounds. Keep the pre-squash sample $u$.
- **Letting the actor's loss update the critic.** The actor step differentiates through the critic to reach the actor's weights. Only the actor's parameters should be stepped.
- **Confusing exploration noise with target smoothing noise.** One is added to the action sent to the environment. The other is added to the target action inside the critic's target, and is clipped.
- **Treating the minimum of two critics as unbiased.** It underestimates on purpose. The claim is that underestimates do less damage than overestimates.
- **Reading a fixed temperature as meaningful across tasks.** Its effect depends on the reward scale.
- **Using a single-agent replay buffer naively with independent learners.** Old transitions reflect other agents' old policies.
- **Judging a self-play agent by its win rate against itself.** It can cycle while that number looks fine. Measure against a fixed, diverse pool or by exploitability.
- **Assuming a cooperative team that scores well together can work with new partners.** Test cross-play.
- **Expecting independent learners to find the best equilibrium.** They find one that their starting point and noise lead to.

## Explain it simply

Imagine learning to pour water into a glass, where the choice is not "left or right" but exactly how far to tilt the jug. You cannot try every angle, so you keep two things in your head. One is a habit: for this glass and this jug, tilt about this much. The other is a judge that predicts how well any particular tilt would go. To improve, you ask the judge "if I tilted slightly more, would that be better or worse?" and nudge the habit that way. That is the whole trick of DDPG. Its weakness is that the habit trusts the judge completely, and a judge who is wrong in an optimistic direction gets believed exactly where it is most wrong. TD3 hires two judges and believes the more pessimistic one. SAC also tells you not to become too predictable: among tilts that work about equally well, keep varying, because the variation is how you find out what you did not know.

Now put a second person at the table, also learning, and both of you reach for the same jug. What works for you depends on what they do, and they are changing as fast as you are. If you both just adapt to each other you may go around in circles, or settle into a clumsy routine that neither of you alone can improve. It helps to practice with a coach who can watch both of you at once, even though during the real meal each of you sees only your own side. And if you are competing, practicing only against your most recent self teaches you to beat last week's tricks. Practicing against everyone you have ever been is what makes you hard to beat.

## Practice questions

1. Why is Q-learning awkward with continuous actions, and why does discretizing each action dimension not solve it for a robot with many joints?
2. A policy samples $u \sim \mathcal{N}(0, 1)$ and outputs $a = \tanh(u)$. For the sample $u = 1$, compute $\log \pi(a)$. (Use $\tanh(1) \approx 0.762$.)
3. State the deterministic policy gradient and explain each of its two factors.
4. Why does the deterministic policy gradient need no importance weights when trained from a replay buffer, while PPO needs a probability ratio?
5. What is a Polyak (soft) target update, and how does it differ from DQN's target update?
6. Name TD3's three changes to DDPG and the failure each one addresses.
7. In the scalar linear-quadratic problem with $A = 1$, $B = 0.5$, $q = 1$, $\lambda = 0.1$, $\gamma = 0.9$, compute $P_k$ for the gain $k = 2$, and the value of starting at $s = 1$.
8. Write the maximum-entropy objective. For $Q(a) = -(a - 1)^2$ and a Gaussian policy, what standard deviation is optimal when $\alpha = 0.08$?
9. For a constant function $f(a) = C$ and $a \sim \mathcal{N}(\mu, \sigma^2)$, give the single-sample score-function and reparameterized estimates of $\frac{d}{d\mu}\mathbb{E}[f(a)]$ and their variances.
10. Give one situation where PPO is the better choice than SAC and one where SAC is better, with the reason.
11. Why does the Markov property fail from the point of view of one independent learner in a multi-agent environment? How does a centralized critic repair this?
12. What property must a value decomposition preserve, and how do VDN and QMIX each guarantee it? Give the structure of a payoff neither can represent.

::: details Answers
1. Q-learning needs $\max_a Q(s, a)$ to act and to build every target. Over a continuous action space that maximum is an optimization problem with no closed form in general. Discretizing $d$ dimensions into $k$ levels each gives $k^d$ joint actions: 11 levels on 7 joints is already about 19 million outputs, and the grid ignores the fact that nearby actions have similar values.
2. $\log p_U(1) = -\tfrac12 - \tfrac12 \log 2\pi \approx -0.5 - 0.919 = -1.419$. The correction is $\log(1 - 0.762^2) = \log(0.420) \approx -0.868$. So $\log \pi(a) = -1.419 - (-0.868) \approx -0.551$. The density of $a$ is higher than the density of $u$ because tanh compressed the interval.
3. $\nabla_\theta J = \mathbb{E}_{s \sim \rho^\mu}\big[\nabla_\theta \mu_\theta(s)\, \nabla_a Q^\mu(s, a) \rvert_{a = \mu_\theta(s)}\big]$ (Silver et al., 2014). $\nabla_a Q$ is the direction in action space that increases the critic's value at the actor's current action. $\nabla_\theta \mu_\theta$ is the Jacobian that converts a desired change in the action into a change in the actor's parameters.
4. The deterministic gradient contains no expectation over actions. For each stored state the action is recomputed from the current actor, so the action the old policy took does not enter the actor's update and there is no action distribution to reweight. The critic's target also uses the current actor's next action. PPO's gradient is an expectation over actions sampled from the policy, so samples from an older policy must be reweighted by $\pi_\theta / \pi_{\text{old}}$.
5. After every update, move the target parameters a small fraction toward the online ones: $\phi' \leftarrow (1 - \tau)\phi' + \tau \phi$ with small $\tau$. The target is an exponential moving average and changes smoothly. DQN leaves the target fixed for thousands of steps and then copies the online network all at once.
6. Clipped double Q-learning: use the minimum of two critics in the target, against overestimation caused by the actor selecting actions where the critic's error is positive. Delayed policy updates: update the actor and targets less often than the critics, so the actor is not trained against a critic that has not yet settled. Target policy smoothing: add clipped noise to the target action, so the target does not exploit narrow incorrect peaks in the critic.
7. $c = A - Bk = 1 - 1 = 0$, so $P_k = (q + \lambda k^2) / (1 - \gamma c^2) = (1 + 0.4) / 1 = 1.4$. The value is $V(1) = -1.4$: this gain cancels the error in one step, at the cost of a large action. (The optimal gain, about 1.49, has $P \approx 1.30$.)
8. $J(\pi) = \mathbb{E}\big[\sum_t \gamma^t (r_t + \alpha H(\pi(\cdot \mid s_t)))\big]$. For this $Q$, the objective in $\sigma$ is $-\sigma^2 + \alpha \log \sigma$, maximized at $\sigma^2 = \alpha / 2 = 0.04$, so $\sigma = 0.2$.
9. Score function: $C (a - \mu) / \sigma^2 = C \epsilon / \sigma$, with mean 0 and variance $C^2 / \sigma^2$. Reparameterized: $f'(a) = 0$, with mean 0 and variance 0. The score estimator's variance grows with the size of $f$ and as $\sigma$ shrinks. The reparameterized one depends only on how much the slope of $f$ varies.
10. PPO: a fast, massively parallel simulator, where samples are nearly free and large fresh batches make on-policy updates cheap and stable (also discrete or mixed action spaces). SAC: a real robot or slow simulator, where each environment step is expensive and reusing every transition many times from a replay buffer matters most.
11. The single agent's effective transition and reward functions average over the other agents' policies, which change as they learn. So the outcome of a state-action pair depends on something outside the state (the others' current policies), and the dynamics are not stationary. A centralized critic takes the state and all agents' actions as input. Given those, the next state and reward follow the game's fixed transition and reward functions regardless of how the other policies change, so the critic's target is stationary.
12. The joint action that maximizes $Q_{\text{tot}}$ must be the one in which each agent maximizes its own utility, so that agents can act greedily on local information. VDN makes $Q_{\text{tot}}$ a sum of the utilities, and a sum is maximized termwise. QMIX makes $Q_{\text{tot}}$ a monotonically non-decreasing function of each utility, using a mixing network with non-negative weights generated from the state. Neither can represent a payoff where the best joint action is surrounded by heavy penalties for miscoordination, for example 10 when both choose action 0, $-20$ when exactly one does, and about 5 otherwise. Ranking the safe joint action above the mixed ones forces each agent to prefer the safe action, and then the safe joint action must be valued at least as high as the risky optimum.
:::

## Further reading

- Silver, Lever, Heess, Degris, Wierstra and Riedmiller, "Deterministic Policy Gradient Algorithms" (ICML 2014). Free from PMLR: https://proceedings.mlr.press/v32/silver14.html
- Lillicrap et al., "Continuous Control with Deep Reinforcement Learning" (ICLR 2016), the DDPG paper. Free on arXiv: https://arxiv.org/abs/1509.02971
- Fujimoto, van Hoof and Meger, "Addressing Function Approximation Error in Actor-Critic Methods" (ICML 2018), the TD3 paper. Free on arXiv: https://arxiv.org/abs/1802.09477
- Haarnoja, Zhou, Abbeel and Levine, "Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor" (ICML 2018). Free on arXiv: https://arxiv.org/abs/1801.01290
- Haarnoja et al., "Soft Actor-Critic Algorithms and Applications" (2018), with automatic temperature tuning and real-robot experiments. Free on arXiv: https://arxiv.org/abs/1812.05905
- OpenAI, "Spinning Up in Deep RL", the DDPG, TD3 and SAC pages. MIT license: https://spinningup.openai.com/en/latest/algorithms/ddpg.html , https://spinningup.openai.com/en/latest/algorithms/td3.html , https://spinningup.openai.com/en/latest/algorithms/sac.html
- Henderson, Islam, Bachman, Pineau, Precup and Meger, "Deep Reinforcement Learning that Matters" (AAAI 2018), on seeds and reproducibility. Free on arXiv: https://arxiv.org/abs/1709.06560
- Rudin, Hoeller, Reist and Hutter, "Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning" (CoRL 2021). Free on arXiv: https://arxiv.org/abs/2109.11978
- Tobin, Fong, Ray, Schneider, Zaremba and Abbeel, "Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World" (2017). Free on arXiv: https://arxiv.org/abs/1703.06907
- Littman, "Markov Games as a Framework for Multi-Agent Reinforcement Learning" (ICML 1994). Listing with a free PDF: https://mlanthology.org/icml/1994/littman1994icml-markov
- Lowe, Wu, Tamar, Harb, Abbeel and Mordatch, "Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments" (NeurIPS 2017), the MADDPG paper. Free on arXiv: https://arxiv.org/abs/1706.02275
- Sunehag et al., "Value-Decomposition Networks For Cooperative Multi-Agent Learning" (2017). Free on arXiv: https://arxiv.org/abs/1706.05296
- Rashid, Samvelyan, Schroeder de Witt, Farquhar, Foerster and Whiteson, "QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning" (ICML 2018). Free on arXiv: https://arxiv.org/abs/1803.11485
- Foerster, Farquhar, Afouras, Nardelli and Whiteson, "Counterfactual Multi-Agent Policy Gradients" (AAAI 2018). Free on arXiv: https://arxiv.org/abs/1705.08926
- Yu, Velu, Vinitsky, Gao, Wang, Bayen and Wu, "The Surprising Effectiveness of PPO in Cooperative, Multi-Agent Games" (2021). Free on arXiv: https://arxiv.org/abs/2103.01955
- Lanctot et al., "A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning" (2017). Free on arXiv: https://arxiv.org/abs/1711.00832
- Hu, Lerer, Peysakhovich and Foerster, "Other-Play for Zero-Shot Coordination" (ICML 2020). Free from PMLR: https://proceedings.mlr.press/v119/hu20a.html
- OpenAI, "Dota 2 with Large Scale Deep Reinforcement Learning" (2019). Free on arXiv: https://arxiv.org/abs/1912.06680
- Vinyals et al., "Grandmaster level in StarCraft II using multi-agent reinforcement learning" (Nature, 2019). The publisher's page is https://www.nature.com/articles/s41586-019-1724-z and DeepMind's free summary is https://deepmind.google/discover/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning/
