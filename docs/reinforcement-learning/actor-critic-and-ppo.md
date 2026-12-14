---
title: "Actor-critic methods and PPO"
description: "Advantage estimation with a learned critic, GAE, the step-size problem, trust regions, and PPO's clipped objective with a case-by-case account of why it works."
seoTitle: "Actor-critic methods and PPO explained"
---

# Actor-critic methods and PPO

An **actor-critic** method pairs a policy (the actor) with a learned value function (the critic) that estimates how much better each action was than expected. **PPO (Proximal Policy Optimization)** is the most widely used actor-critic algorithm: its clipped objective keeps each update small so training stays stable.

## Where this fits

[Policy gradients](./policy-gradients) ended with an estimator that is correct on average and noisy in practice:

$$
\nabla_\theta J(\theta) = \mathbb{E}\Big[ \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, \big(G_t - b(s_t)\big) \Big]
$$

Two problems were left open. The weight $G_t - b(s_t)$ is still a noisy Monte Carlo quantity. And a single bad update can wreck the policy, which then collects bad data.

This chapter solves both. **Actor-critic** methods bring in the value-learning machinery of [Temporal-difference learning and Q-learning](./td-and-q-learning) to produce better weights. **Proximal policy optimization** (PPO) controls how far each update may move the policy, which makes it safe to reuse each batch of data for several gradient steps. PPO has been the default policy-gradient algorithm for years, and it is the algorithm behind classic RLHF, which [RL for language models](./rl-for-llms) covers next.

## Actor and critic

The best baseline is the state value $v_\pi(s)$, and with it the weight on each action becomes the advantage $A_\pi(s, a) = q_\pi(s, a) - v_\pi(s)$. Nobody hands us $v_\pi$, so learn it:

- The **actor** is the policy $\pi_\theta(a \mid s)$. It chooses actions.
- The **critic** is a value function $V_\phi(s)$ with its own parameters. It estimates how good states are under the current actor, and its estimates are used to judge the actor's actions.

The critic is trained by regression toward observed returns or TD targets. The actor is trained by the policy gradient with the critic's advantage estimates as weights. This is generalized policy iteration from [Dynamic programming: policy and value iteration](./dynamic-programming) once more: the critic evaluates and the actor improves, each a little at a time. In deep RL the two usually share most of a network and have separate output heads.

## Estimating the advantage

Everything turns on the estimate $\hat{A}_t$ of how much better action $a_t$ was than average. There is a family of choices, and they trade bias against variance exactly as Monte Carlo and TD did.

### Monte Carlo

$$
\hat{A}_t = G_t - V_\phi(s_t)
$$

The actual return minus the critic's prediction. Unbiased as an estimate of the advantage, whatever the critic's quality, and high variance because $G_t$ sums the randomness of the whole remaining episode.

### One-step TD

Use the critic for the future as well:

$$
\hat{A}_t = \delta_t = r_{t+1} + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)
$$

This is the TD error. If the critic were exact, its expectation given $s_t, a_t$ would be $q_\pi(s_t, a_t) - v_\pi(s_t)$, exactly the advantage. It has low variance, since it involves one reward and one transition. It is biased whenever the critic is wrong, and early in training the critic is very wrong.

### Generalized advantage estimation

Between those two are the $n$-step estimators, which use $n$ real rewards before bootstrapping. **Generalized advantage estimation** (GAE, Schulman et al., 2016) takes an exponentially weighted average of all of them, which simplifies to a discounted sum of TD errors:

$$
\hat{A}_t^{\text{GAE}(\gamma, \lambda)} = \sum_{l=0}^{\infty} (\gamma \lambda)^l\, \delta_{t+l}
$$

- $\lambda = 0$ gives $\delta_t$: one-step TD, low variance, high bias.
- $\lambda = 1$ gives $G_t - V_\phi(s_t)$: Monte Carlo, no bias from the critic, high variance.
- Values such as $\lambda = 0.95$ keep most of the variance reduction while letting real rewards correct the critic over a horizon of about $1/(1-\lambda)$ steps.

It is computed in one backward pass with the recursion $\hat{A}_t = \delta_t + \gamma \lambda\, \hat{A}_{t+1}$.

**Where the formula comes from.** The $n$-step advantage estimate uses $n$ real rewards, then the critic:

$$
\hat{A}_t^{(n)} = r_{t+1} + \gamma r_{t+2} + \dots + \gamma^{n-1} r_{t+n} + \gamma^n V(s_{t+n}) - V(s_t)
$$

The first step is to see that this is a sum of TD errors. Write out $\delta_t + \gamma \delta_{t+1}$:

$$
\big[r_{t+1} + \gamma V(s_{t+1}) - V(s_t)\big] + \gamma\big[r_{t+2} + \gamma V(s_{t+2}) - V(s_{t+1})\big] = r_{t+1} + \gamma r_{t+2} + \gamma^2 V(s_{t+2}) - V(s_t)
$$

The $\gamma V(s_{t+1})$ terms cancel. The same telescoping works for any $n$, so $\hat{A}_t^{(n)} = \sum_{l=0}^{n-1} \gamma^l \delta_{t+l}$.

Now average the $n$-step estimates with weights $(1 - \lambda)\lambda^{n-1}$, which are positive and sum to 1, exactly as TD($\lambda$) does for value targets:

$$
(1-\lambda) \sum_{n=1}^{\infty} \lambda^{n-1} \hat{A}_t^{(n)} = (1-\lambda) \sum_{n=1}^{\infty} \lambda^{n-1} \sum_{l=0}^{n-1} \gamma^l \delta_{t+l}
$$

Swap the order of summation. A given $\delta_{t+l}$ appears in every estimate with $n > l$, so its total weight is $\gamma^l (1-\lambda)(\lambda^l + \lambda^{l+1} + \dots) = \gamma^l \lambda^l$. That is the GAE formula. In a finite episode the TD errors after the end are zero, and the weight that would have gone to longer estimates lands on the full Monte Carlo estimate, so the same formula holds.

**Worked example.** Rewards $(1, 0, 2)$, then the episode ends. Critic values $V = (0.5, 1.0, 1.5)$ for the three states and 0 for the terminal state. $\gamma = 0.9$.

TD errors: $\delta_0 = 1 + 0.9 \times 1.0 - 0.5 = 1.4$, $\delta_1 = 0 + 0.9 \times 1.5 - 1.0 = 0.35$, $\delta_2 = 2 + 0 - 1.5 = 0.5$.

- $\lambda = 0$: $\hat{A} = (1.4,\ 0.35,\ 0.5)$.
- $\lambda = 1$: backward, $\hat{A}_2 = 0.5$, $\hat{A}_1 = 0.35 + 0.9 \times 0.5 = 0.8$, $\hat{A}_0 = 1.4 + 0.9 \times 0.8 = 2.12$. Check against Monte Carlo: $G_0 = 1 + 0 + 0.81 \times 2 = 2.62$ and $2.62 - 0.5 = 2.12$.

```python
import numpy as np


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def gae(rewards, values, gamma, lam):
    """Generalized advantage estimation for one episode.

    values has one more entry than rewards: the value of the state after the last step
    (0 if that state is terminal, the critic's estimate if the episode was cut off).
    """
    advantages = np.zeros(len(rewards))
    running = 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        running = delta + gamma * lam * running
        advantages[t] = running
    return advantages


def test_gae_worked_example():
    rewards = np.array([1.0, 0.0, 2.0])
    values = np.array([0.5, 1.0, 1.5, 0.0])
    assert np.allclose(gae(rewards, values, 0.9, lam=0.0), [1.4, 0.35, 0.5])       # TD errors
    assert np.allclose(gae(rewards, values, 0.9, lam=1.0), [2.12, 0.8, 0.5])       # Monte Carlo
    middle = gae(rewards, values, 0.9, lam=0.95)
    assert 1.4 < middle[0] < 2.12                                                  # in between


def n_step_advantage(rewards, values, gamma, t, n):
    """n real rewards, then bootstrap from the critic (or stop at the end of the episode)."""
    T = len(rewards)
    end = min(t + n, T)
    ret = sum(gamma ** (k - t) * rewards[k] for k in range(t, end))
    return ret + gamma ** (end - t) * values[end] - values[t]


def test_gae_is_a_weighted_average_of_n_step_estimates():
    rng = np.random.default_rng(0)
    rewards, values = rng.normal(size=6), np.append(rng.normal(size=6), 0.0)   # terminal at the end
    gamma, lam = 0.9, 0.7
    for t in range(6):
        horizon = 6 - t                                    # n >= horizon is the Monte Carlo estimate
        weights = [(1 - lam) * lam ** (n - 1) for n in range(1, horizon)]
        estimates = [n_step_advantage(rewards, values, gamma, t, n) for n in range(1, horizon)]
        mixture = np.dot(weights, estimates) + lam ** (horizon - 1) * n_step_advantage(rewards, values, gamma, t, horizon)
        assert np.isclose(mixture, gae(rewards, values, gamma, lam)[t])
```

The critic's own regression target falls out of the same computation: $\hat{A}_t + V_\phi(s_t)$ is an estimate of the return from $s_t$.

### The basic actor-critic loop

1. Run the actor for some steps, recording states, actions, rewards and the actor's log-probabilities.
2. Compute advantages $\hat{A}_t$ with the critic (GAE).
3. Actor step: ascend $\sum_t \log \pi_\theta(a_t \mid s_t)\, \hat{A}_t$.
4. Critic step: descend $\sum_t \big(V_\phi(s_t) - \hat{R}_t\big)^2$ where $\hat{R}_t = \hat{A}_t + V_\phi(s_t)$.
5. Discard the data and repeat.

Run synchronously over several parallel environments, this is the algorithm known as A2C. It works, and it has the weakness flagged at the end of the last chapter.

## The step-size problem

Step 5 is wasteful: every batch of experience, which may be expensive to collect, is used for exactly one gradient step. Why not take several?

Because the policy gradient is only valid for data from the **current** policy. After one step the policy has changed and the batch is slightly off-policy. After many steps it is badly off-policy and the "gradient" points somewhere meaningless. And even a single step can be too large: gradient methods measure distance in parameter space, while what matters is distance in **behavior**. A small change in parameters can change action probabilities enormously in some states. Since the policy collects its own data, a step that collapses it may be unrecoverable.

What is needed is a way to improve the policy using a batch from the old policy $\pi_{\text{old}}$, with a guarantee that the new policy stays close to the old one.

### The surrogate objective

Importance sampling corrects for data drawn from a different distribution. Define the **probability ratio**

$$
r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{old}}(a_t \mid s_t)}
$$

It is 1 when the new policy agrees with the old on that action, above 1 when the new policy makes the action more likely, below 1 when less. The **surrogate objective** is

$$
L^{\text{PG}}(\theta) = \mathbb{E}_t\big[\, r_t(\theta)\, \hat{A}_t \,\big]
$$

with states, actions and advantages from the old policy. Its gradient at $\theta = \theta_{\text{old}}$ equals the ordinary policy gradient, because $\nabla r_t = \nabla \pi_\theta / \pi_{\text{old}} = \nabla \log \pi_\theta$ there. So near the old policy, increasing the surrogate increases true performance. Far from it, the surrogate is unreliable: the advantages were estimated for the old policy, and the state distribution has shifted. Maximized without restraint, it pushes ratios for positive-advantage actions as high as possible and overshoots.

### Trust regions

**Trust region policy optimization** (TRPO, Schulman et al., 2015) makes the restraint explicit: maximize the surrogate subject to a bound on the average KL divergence ([Information theory basics](../math/information-theory)) between old and new policies.

$$
\max_\theta\; L^{\text{PG}}(\theta) \quad \text{subject to} \quad \mathbb{E}_s\big[ D_{\text{KL}}(\pi_{\text{old}}(\cdot \mid s) \,\Vert\, \pi_\theta(\cdot \mid s)) \big] \le \delta
$$

The constraint is on behavior, not parameters, and it comes with theory: a bound showing that performance improves if the surrogate improves by more than a penalty proportional to the policy change. TRPO works well and is complicated. Solving the constrained problem needs second-order machinery (conjugate gradients and a line search), which does not combine easily with shared networks, dropout or standard optimizers.

Why the solution of the linearized problem is the natural gradient is derived in [Constrained optimization and duality](../math/constrained-optimization#where-constrained-optimization-shows-up-in-ml).

## PPO

Proximal policy optimization (Schulman et al., 2017) asks for the benefit of a trust region using only first-order gradient steps on a modified objective.

### The clipped objective

$$
L^{\text{CLIP}}(\theta) = \mathbb{E}_t\Big[ \min\big(\, r_t(\theta)\, \hat{A}_t,\ \ \text{clip}(r_t(\theta),\, 1 - \epsilon,\, 1 + \epsilon)\, \hat{A}_t \,\big) \Big]
$$

with $\epsilon$ around 0.1 to 0.2. Two terms: the plain surrogate, and the surrogate with the ratio clamped to $[1 - \epsilon, 1 + \epsilon]$. Take the smaller.

The cleanest way to understand it is to go through the cases for a single sample.

| Advantage | Ratio | Objective for this sample | Gradient |
|---|---|---|---|
| $\hat{A} > 0$ (good action) | $r \le 1 + \epsilon$ | $r \hat{A}$ | Push $r$ up |
| $\hat{A} > 0$ | $r > 1 + \epsilon$ | $(1 + \epsilon) \hat{A}$, constant | Zero: already increased enough |
| $\hat{A} < 0$ (bad action) | $r \ge 1 - \epsilon$ | $r \hat{A}$ | Push $r$ down |
| $\hat{A} < 0$ | $r < 1 - \epsilon$ | $(1 - \epsilon) \hat{A}$, constant | Zero: already decreased enough |

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 620 230" width="620" role="img" aria-label="Two plots of the clipped objective against the probability ratio. For positive advantage the objective rises linearly and becomes flat above one plus epsilon. For negative advantage it is flat below one minus epsilon and then falls linearly.">
  <g fill="none" stroke="currentColor" stroke-width="1.2">
    <path d="M40 190 H290"/><path d="M40 190 V30"/>
    <path d="M350 60 H600"/><path d="M350 200 V30"/>
    <path d="M165 190 V184"/><path d="M475 60 V66"/>
    <path d="M190 40 V190" stroke-dasharray="3 4"/><path d="M450 60 V200" stroke-dasharray="3 4"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="2.5">
    <path d="M40 190 L190 94 H290"/>
    <path d="M350 108 H450 L600 180"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.2" stroke-dasharray="6 4">
    <path d="M190 94 L290 30"/>
    <path d="M350 60 L450 108"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="165" y="20">Positive advantage</text>
    <text x="475" y="20">Negative advantage</text>
    <text x="160" y="207" font-size="12">1</text>
    <text x="203" y="207" font-size="12">1 + ε</text>
    <text x="285" y="207" font-size="12">r</text>
    <text x="45" y="207" font-size="12">0</text>
    <text x="484" y="52" font-size="12">1</text>
    <text x="440" y="52" font-size="12">1 - ε</text>
    <text x="598" y="52" font-size="12">r</text>
    <text x="356" y="52" font-size="12">0</text>
    <text x="240" y="114" font-size="12">flat: no gradient</text>
    <text x="400" y="126" font-size="12">flat</text>
  </g>
</svg>
</div>
<figcaption>The clipped objective for one sample as a function of the ratio r (solid). The dashed lines show the unclipped surrogate where the two differ. The objective stops rewarding movement in the direction the advantage favors once the ratio leaves the band.</figcaption>
</figure>

### Why it is built this way

- **It removes the incentive to move far.** Once an action's probability has changed by a factor of $1 \pm \epsilon$ in the direction the advantage suggests, the objective is flat for that sample. Further change earns nothing, so the optimizer stops pushing. There is no hard constraint. The reward for violating it has simply been taken away.
- **It is pessimistic.** The $\min$ makes $L^{\text{CLIP}}$ a lower bound on the unclipped surrogate. Clipping only ever removes **gains**. Look at the cases the table leaves out: if a good action ($\hat{A} > 0$) has become **less** likely ($r < 1 - \epsilon$), or a bad action has become **more** likely ($r > 1 + \epsilon$), the unclipped term is the smaller one, so it is used, and its full gradient pushes the policy back. Mistakes are penalized without limit. Only improvements are capped.
- **It distrusts the advantages.** $\hat{A}_t$ is a noisy estimate valid near the old policy. Clipping limits how much any single estimate can move the policy before fresh data is collected.
- **It needs nothing special.** It is an ordinary loss for an ordinary optimizer.

```python
def clipped_objective(ratio, advantage, eps=0.2):
    return np.minimum(ratio * advantage, np.clip(ratio, 1 - eps, 1 + eps) * advantage)


def test_clipped_objective_cases():
    # Good action: gains are capped once the ratio passes 1 + eps.
    assert np.isclose(clipped_objective(1.1, 2.0), 2.2)
    assert np.isclose(clipped_objective(1.5, 2.0), 2.4) and np.isclose(clipped_objective(3.0, 2.0), 2.4)
    # Bad action: gains from lowering its probability are capped below 1 - eps.
    assert np.isclose(clipped_objective(0.9, -2.0), -1.8)
    assert np.isclose(clipped_objective(0.5, -2.0), -1.6) and np.isclose(clipped_objective(0.1, -2.0), -1.6)
    # Mistakes are NOT capped: a bad action made much more likely is penalized in full.
    assert np.isclose(clipped_objective(3.0, -2.0), -6.0)
    # A good action made much less likely is also penalized in full.
    assert np.isclose(clipped_objective(0.2, 2.0), 0.4)
    # It is a lower bound on the unclipped surrogate everywhere.
    r = np.linspace(0.05, 4, 200)
    for adv in (2.0, -2.0):
        assert np.all(clipped_objective(r, adv) <= r * adv + 1e-12)
```

### What clipping buys: many epochs on one batch

The experiment below takes one batch of 64 samples from a uniform policy over four actions and assigns **pure noise** as advantages, so there is nothing real to learn. It then runs 200 gradient steps on that one batch.

```python
def epochs_on_one_batch(clip, epochs=200, lr=0.5, eps=0.2, seed=0):
    rng = np.random.default_rng(seed)
    theta = np.zeros(4)
    old = softmax(theta)
    actions = rng.choice(4, size=64, p=old)
    advantages = rng.normal(size=64)                       # noise: there is no signal here
    for _ in range(epochs):
        pi = softmax(theta)
        ratio = pi[actions] / old[actions]
        if clip:       # samples on the flat part of the clipped objective contribute no gradient
            flat = ((ratio > 1 + eps) & (advantages > 0)) | ((ratio < 1 - eps) & (advantages < 0))
        else:
            flat = np.zeros(64, dtype=bool)
        grad = np.zeros(4)
        for a, weight in zip(actions, ratio * advantages * ~flat):
            g = -pi.copy(); g[a] += 1.0                    # gradient of log pi(a)
            grad += weight * g
        theta += lr * grad / 64
    new = softmax(theta)
    kl = float(np.sum(old * np.log(old / new)))
    return new, kl


def test_clipping_limits_policy_change():
    clipped_policy, kl_clipped = epochs_on_one_batch(clip=True)
    unclipped_policy, kl_unclipped = epochs_on_one_batch(clip=False)
    assert kl_clipped < 0.05 and clipped_policy.max() < 0.35     # stays near uniform
    assert kl_unclipped > 1.0 and unclipped_policy.max() > 0.9   # collapsed onto one action, from noise
```

Without clipping, the policy fits the noise and collapses to 97% on one action (KL divergence about 2 from where it started). With clipping, every action's probability stays within about a factor of $1 \pm \epsilon$ of its starting value (KL about 0.02), no matter how many steps are taken. That is the property that makes reusing a batch safe.

### The full algorithm

PPO's loss combines three terms, usually computed from one network with a policy head and a value head:

$$
L(\theta) = \mathbb{E}_t\Big[ L^{\text{CLIP}}_t(\theta) \;-\; c_1 \big(V_\theta(s_t) - \hat{R}_t\big)^2 \;+\; c_2\, H\big(\pi_\theta(\cdot \mid s_t)\big) \Big]
$$

the clipped policy objective, the critic's regression loss, and an **entropy bonus** that keeps the policy from becoming deterministic too early (the exploration mechanism introduced in [Policy gradients](./policy-gradients)).

The loop:

1. Run the current policy in several parallel environments for a fixed number of steps. Store states, actions, rewards, the log-probabilities under this policy and the critic's values.
2. Compute advantages with GAE and return targets $\hat{R}_t = \hat{A}_t + V(s_t)$. Freeze them.
3. For $K$ epochs, shuffle the batch into minibatches and take a gradient step on $L$ for each. The ratio is recomputed from the current policy at every step. The stored log-probabilities, advantages and targets stay fixed.
4. Discard the batch. Go to 1.

The paper's reference settings give a sense of scale: $\epsilon = 0.2$, $\gamma = 0.99$, $\lambda = 0.95$, and between 3 and 10 epochs per batch.

PPO is still **on-policy**. It reuses data for a few epochs within the trust region, then throws it away. It is not a replay-buffer method.

Implementation details matter more than the description suggests. Common ones: normalizing advantages within each batch to zero mean and unit variance, stopping the epoch loop early if the measured KL divergence exceeds a threshold, clipping gradient norms, and annealing the learning rate. Studies have found that such choices account for a large share of PPO's measured performance (see Further reading), so compare implementations with care.

A second variant in the paper, **PPO-penalty**, adds a KL penalty $\beta\, D_{\text{KL}}(\pi_{\text{old}} \Vert \pi_\theta)$ to the surrogate and adapts $\beta$ to keep the KL near a target. The clipped version became the standard. The penalty idea returns, in a different role, in RLHF.

### PPO from scratch

A small complete PPO: a windy corridor where the chosen move is reversed 10% of the time, a table of logits as the actor, a table of values as the critic, GAE, advantage normalization, and several clipped epochs per batch.

```python
CELLS = 8                                # cells 0..7, start at 0, goal at 7


def windy_step(s, a, rng):
    if rng.random() < 0.1:
        a = 1 - a                        # the wind reverses the move
    s_next = max(s - 1, 0) if a == 0 else s + 1
    return s_next, -1.0, s_next == CELLS - 1


def collect_batch(theta, rng, episodes=8, max_steps=60):
    batch = []                           # (state, action, reward, next_state, terminal, episode_over, logp)
    for _ in range(episodes):
        s = 0
        for t in range(max_steps):
            pi = softmax(theta[s])
            a = int(rng.random() < pi[1])
            s_next, reward, terminal = windy_step(s, a, rng)
            over = terminal or t == max_steps - 1
            batch.append((s, a, reward, s_next, terminal, over, np.log(pi[a])))
            s = s_next
            if over:
                break
    return batch


def ppo(iterations=40, epochs=4, lr=0.5, value_lr=0.3, gamma=0.99, lam=0.95, eps=0.2, seed=0):
    rng = np.random.default_rng(seed)
    theta, values = np.zeros((CELLS, 2)), np.zeros(CELLS)
    episode_lengths = []
    for _ in range(iterations):
        batch = collect_batch(theta, rng)
        S = np.array([b[0] for b in batch]); A = np.array([b[1] for b in batch])
        old_logp = np.array([b[6] for b in batch])

        # GAE, computed backward. Bootstrap from the critic unless the state was terminal.
        adv, running = np.zeros(len(batch)), 0.0
        for t in reversed(range(len(batch))):
            _, _, reward, s_next, terminal, over, _ = batch[t]
            if over:
                running = 0.0            # do not leak advantage across episode boundaries
            next_value = 0.0 if terminal else values[s_next]
            delta = reward + gamma * next_value - values[S[t]]
            running = delta + gamma * lam * running
            adv[t] = running
        returns = adv + values[S]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        episode_lengths.append(len(batch) / sum(b[5] for b in batch))

        for _ in range(epochs):
            pi = softmax(theta)
            ratio = np.exp(np.log(pi[S, A]) - old_logp)
            flat = ((ratio > 1 + eps) & (adv > 0)) | ((ratio < 1 - eps) & (adv < 0))
            grad = np.zeros_like(theta)
            for s, a, weight in zip(S, A, ratio * adv * ~flat):
                g = -pi[s].copy(); g[a] += 1.0
                grad[s] += weight * g
            theta += lr * grad / len(batch)                       # actor: ascend the clipped objective
            for s in np.unique(S):
                values[s] += value_lr * (returns[S == s].mean() - values[s])   # critic: regress to returns
    return theta, values, np.array(episode_lengths)


def test_ppo_learns_the_windy_corridor():
    theta, values, lengths = ppo()
    assert lengths[:3].mean() > 30                 # starts out wandering
    assert lengths[-5:].mean() < 12                # ends near the best possible (about 8.75 steps)
    assert np.all(softmax(theta)[:-1, 1] > 0.8)    # prefers "right" in every cell
    assert np.all(np.diff(values[:-1]) > 0)        # the critic learned that cells nearer the goal are better
```

The best possible average is $7 / 0.8 = 8.75$ steps, because each step makes net progress of 0.8 cells. The learner starts above 30 steps per episode and ends near 10. With a neural network, the two tables become network outputs and the hand-written gradient becomes backpropagation through the loss above. Nothing else changes.

## Where PPO sits

| | DQN | REINFORCE | A2C | PPO |
|---|---|---|---|---|
| Learns | $Q$ | Policy | Policy and $V$ | Policy and $V$ |
| Data use | Off-policy, replay | On-policy, one step | On-policy, one step | On-policy, several epochs |
| Action spaces | Small discrete | Any | Any | Any |
| Update safety | Target network | None | None | Clipping |

PPO is not the most sample-efficient method. Off-policy actor-critic algorithms that use replay buffers get more from each interaction. PPO's reputation rests on being robust: it tends to work across many problems with little tuning, scales to parallel data collection, and fails gently. Those are the properties that made it the first choice when RL was applied to large language models.

How PPO compares with off-policy methods for continuous control is covered in [Continuous control and multi-agent RL](./continuous-control-and-multi-agent#on-policy-or-off-policy-for-control).

## Common traps

- **Recomputing advantages or old log-probabilities inside the epoch loop.** Both are fixed at collection time. Only the new policy's log-probabilities change.
- **Bootstrapping across a terminal state, or failing to bootstrap at a time-limit cutoff.** Terminal means the future is worth 0. Truncated means it is worth $V(s)$.
- **Too many epochs.** Clipping bounds each sample's incentive, not the whole policy's drift. With enough passes the policy still moves too far. Watch the KL divergence.
- **Thinking the clip is a hard constraint.** Ratios can leave the band, because other samples and shared parameters move them.
- **Mixing up GAE's $\lambda$ and the clip range $\epsilon$.** $\lambda$ trades bias and variance in the advantage. Clipping controls the size of the policy step. They solve different problems.
- **A critic that lags far behind the actor.** Advantages from a poor critic are mostly noise, and PPO will faithfully fit them within the clip range.
- **Calling PPO off-policy** because it takes several gradient steps. It needs fresh data from the current policy every iteration.

## Explain it simply

Picture a player and a coach. The player (the actor) decides what to do. The coach (the critic) watches and keeps a running opinion of how well things usually go from each situation. After each move the coach says "that went better than I expected" or "worse than I expected", and the player does a bit more of the former and less of the latter. Comparing against the coach's expectation is far more useful than only hearing the final score, because it tells the player which specific moves were surprising.

PPO adds one rule of caution. After each practice session, the player may adjust their habits, but only a little: no move may become much more or much less common than it was. Once a habit has shifted by the allowed amount, there is no more credit for shifting it further until the next session provides fresh evidence. If an adjustment turns out to be a mistake, though, it is corrected at full strength. Small, capped improvements and uncapped corrections are why PPO rarely falls apart.

## Practice questions

1. What are the actor and the critic, and what is each trained to do?
2. Write the one-step TD error and explain why it is an estimate of the advantage.
3. Rewards are $(0, 0, 10)$ and the episode ends. The critic predicts $V = (2, 4, 6)$. With $\gamma = 1$, compute the GAE advantages for $\lambda = 0$ and $\lambda = 1$.
4. What does $\lambda$ control in GAE?
5. Why is it unsafe to take many gradient steps on one batch with the plain policy-gradient objective?
6. Define the probability ratio and the surrogate objective. What is the surrogate's gradient at the old parameters?
7. Write PPO's clipped objective. For $\epsilon = 0.2$, compute it for one sample with (a) $\hat{A} = 3, r = 1.5$, (b) $\hat{A} = -3, r = 0.5$, (c) $\hat{A} = -3, r = 1.5$.
8. Explain why case (c) above is not clipped and why that is desirable.
9. What are the three terms in PPO's full loss, and what does each do?
10. How does PPO differ from TRPO in how it limits policy change?
11. Show that the two-step advantage estimate $r_{t+1} + \gamma r_{t+2} + \gamma^2 V(s_{t+2}) - V(s_t)$ equals $\delta_t + \gamma \delta_{t+1}$. Why does this make GAE a sum of TD errors?

::: details Answers
1. The actor is the policy $\pi_\theta(a \mid s)$, trained by the policy gradient to choose better actions. The critic is a value function $V_\phi(s)$, trained by regression toward returns or TD targets to predict expected return under the current actor. Its predictions are used to compute advantages for the actor.
2. $\delta_t = r_{t+1} + \gamma V(s_{t+1}) - V(s_t)$. If $V = v_\pi$, then $\mathbb{E}[r_{t+1} + \gamma v_\pi(s_{t+1}) \mid s_t, a_t] = q_\pi(s_t, a_t)$, so $\mathbb{E}[\delta_t \mid s_t, a_t] = q_\pi(s_t, a_t) - v_\pi(s_t)$, the advantage.
3. TD errors: $\delta_0 = 0 + 4 - 2 = 2$, $\delta_1 = 0 + 6 - 4 = 2$, $\delta_2 = 10 + 0 - 6 = 4$. $\lambda = 0$: $(2, 2, 4)$. $\lambda = 1$: $\hat{A}_2 = 4$, $\hat{A}_1 = 2 + 4 = 6$, $\hat{A}_0 = 2 + 6 = 8$. Check: $G_0 - V_0 = 10 - 2 = 8$.
4. The trade between bias and variance in the advantage estimate. $\lambda = 0$ trusts the critic after one step (low variance, biased by critic error). $\lambda = 1$ uses the full observed return (no critic bias, high variance).
5. The gradient is valid only for data sampled from the current policy. After the first step the data is off-policy, and repeated steps follow a stale signal, which can move the policy arbitrarily far and collapse it. A collapsed policy collects poor data, so it may not recover.
6. $r_t(\theta) = \pi_\theta(a_t \mid s_t) / \pi_{\text{old}}(a_t \mid s_t)$. $L^{\text{PG}}(\theta) = \mathbb{E}_t[r_t(\theta) \hat{A}_t]$. At $\theta_{\text{old}}$ its gradient equals the ordinary policy gradient $\mathbb{E}_t[\nabla \log \pi_\theta(a_t \mid s_t) \hat{A}_t]$.
7. $L^{\text{CLIP}} = \mathbb{E}_t[\min(r_t \hat{A}_t, \text{clip}(r_t, 1-\epsilon, 1+\epsilon) \hat{A}_t)]$. (a) $\min(4.5, 3.6) = 3.6$. (b) $\min(-1.5, -2.4) = -2.4$. (c) $\min(-4.5, -3.6) = -4.5$.
8. The action is bad and the new policy has made it more likely. The unclipped term $-4.5$ is smaller than the clipped term $-3.6$, so the min selects it and its gradient pushes $r$ back down. Clipping here would hide a mistake. The objective caps gains and never caps penalties.
9. The clipped policy objective (improve the policy within a band around the old one), the value loss (train the critic toward return targets), and the entropy bonus (keep the policy stochastic for exploration).
10. TRPO imposes an explicit constraint on the average KL divergence and solves the constrained problem with second-order methods and a line search. PPO uses plain first-order steps on an objective that removes the benefit of moving a sample's ratio outside $[1-\epsilon, 1+\epsilon]$, with no hard constraint.
11. Expanding, $\delta_t + \gamma \delta_{t+1} = r_{t+1} + \gamma V(s_{t+1}) - V(s_t) + \gamma r_{t+2} + \gamma^2 V(s_{t+2}) - \gamma V(s_{t+1})$, and the $\gamma V(s_{t+1})$ terms cancel. In general every $n$-step estimate is $\sum_{l < n} \gamma^l \delta_{t+l}$, so any weighted average of them is also a weighted sum of TD errors. With weights $(1-\lambda)\lambda^{n-1}$, the total weight on $\delta_{t+l}$ works out to $(\gamma\lambda)^l$.
:::

## Further reading

- Schulman, Wolski, Dhariwal, Radford and Klimov, "Proximal Policy Optimization Algorithms" (2017). Free on arXiv: https://arxiv.org/abs/1707.06347
- Schulman, Levine, Moritz, Jordan and Abbeel, "Trust Region Policy Optimization" (ICML 2015). Free on arXiv: https://arxiv.org/abs/1502.05477
- Schulman, Moritz, Levine, Jordan and Abbeel, "High-Dimensional Continuous Control Using Generalized Advantage Estimation" (ICLR 2016). Free on arXiv: https://arxiv.org/abs/1506.02438
- Mnih et al., "Asynchronous Methods for Deep Reinforcement Learning" (ICML 2016), the A3C paper from which A2C derives. Free on arXiv: https://arxiv.org/abs/1602.01783
- Engstrom et al., "Implementation Matters in Deep Policy Gradients: A Case Study on PPO and TRPO" (ICLR 2020). Free on arXiv: https://arxiv.org/abs/2005.12729
- Huang et al., "The 37 Implementation Details of Proximal Policy Optimization" (ICLR Blog Track, 2022). Free online: https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/
- OpenAI, "Spinning Up in Deep RL", the PPO and TRPO pages. MIT license: https://spinningup.openai.com/en/latest/algorithms/ppo.html
- Sutton and Barto, "Reinforcement Learning: An Introduction", 2nd edition (2018), section 13.5 on actor-critic methods. Free: http://incompleteideas.net/book/the-book-2nd.html
