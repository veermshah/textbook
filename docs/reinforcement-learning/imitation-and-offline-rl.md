---
title: "Imitation learning and offline RL"
description: "Behavior cloning and why its errors compound, DAgger, inverse RL, and offline RL from a fixed dataset: extrapolation error, CQL, IQL and stitching."
---

# Imitation learning and offline RL

**Imitation learning** trains a policy to copy an expert's demonstrations instead of maximizing a reward. **Offline reinforcement learning** trains a policy to maximize reward using only a fixed dataset of past experience, with no new interaction. Both learn from logged data, and both fail in the same place: the states and actions the data does not cover.

## Where this fits

Every method so far in these chapters learned by acting. [Temporal-difference learning and Q-learning](./td-and-q-learning) and [Actor-critic methods and PPO](./actor-critic-and-ppo) both assume the agent can try an action, see what happens, and try again millions of times. [Model-based RL and search](./model-based-and-search) reduces the amount of real interaction by planning in a model, but still collects its own experience.

Often that loop is not available. A hospital will not let an untrained policy choose doses to see what happens. A robot arm breaks. A language model cannot have a person grade each of a billion sampled tokens. What exists instead is a log: recordings of people (or an older system) doing the task. This chapter is about what can be learned from a log alone.

There are two questions to ask of any such dataset, and they split the chapter in two:

| | Imitation learning | Offline RL |
|---|---|---|
| The data contains | States and the expert's actions | States, actions and rewards |
| Who generated it | Someone good at the task | Anyone, including poor or mixed policies |
| The goal | Do what the demonstrator did | Do the best the data can support |
| Ceiling | The demonstrator | Can exceed every trajectory in the data |

The reason to study them together, and directly before [RL for language models](./rl-for-llms), is that pretraining and supervised fine-tuning of a language model are imitation learning in exactly this sense. The weaknesses derived here for a toy corridor are the reasons [Fine-tuning](../llms/fine-tuning#why-imitation-is-not-enough) says imitation is not enough.

## Demonstrations or rewards

A reward function and a set of demonstrations are two different ways to tell a learner what you want.

A **reward** says how good an outcome is and leaves the method to the learner. It suits tasks where outcomes are easy to score (the game was won, the tests pass) and trying things is cheap. It is hard to use when the score is hard to write down: nobody has a formula for "drives politely", and [Markov decision processes](./mdps#designing-the-reward) covers how a slightly wrong reward gets exploited.

A **demonstration** shows the method and leaves the goal implicit. It suits tasks where experts exist and exploring from scratch would be hopeless or dangerous. Its weakness is that it says what to do only in the situations the expert happened to be in, and nothing about how much worse the alternatives are. A logged dataset with rewards sits between the two: it has scores, but only for the actions someone already chose.

## Behavior cloning

**Behavior cloning** (BC) is the simplest imitation method: treat the demonstrations as a supervised learning dataset. Each time step of each demonstration gives one training example, with the state as the input and the expert's action as the label.

Given a dataset $\mathcal{D} = \{(s_i, a_i)\}$ of expert state-action pairs, fit a policy $\pi_\theta(a \mid s)$ by maximum likelihood:

$$
\max_\theta \; \sum_{(s, a) \in \mathcal{D}} \log \pi_\theta(a \mid s)
$$

For discrete actions this is cross-entropy classification, the loss from [Linear models](../ml/linear-models). For continuous actions with a Gaussian policy of fixed variance it becomes squared error between the predicted and the demonstrated action. Nothing about the environment enters: no rewards, no transitions, no rollouts. That is the appeal. Any supervised learning pipeline can do it.

For a small table of states, the maximum-likelihood policy is simply the normalized counts: in each state, the fraction of times the expert chose each action.

### Supervised fine-tuning is behavior cloning

[RL for language models](./rl-for-llms#text-generation-is-an-mdp) sets up text generation as an MDP: the state is the prompt plus the tokens so far, the action is the next token, and the transition appends it. Under that mapping, a human-written response $y_1, \dots, y_m$ to a prompt $x$ is an expert trajectory. It visits the states $(x)$, $(x, y_1)$, $(x, y_1, y_2)$ and so on, and in each one the expert's action is the next token it wrote.

Behavior cloning on those pairs maximizes $\sum_t \log \pi_\theta(y_t \mid x, y_{<t})$. That is, term for term, the [supervised fine-tuning](../llms/fine-tuning#supervised-fine-tuning) loss. The identity depends on one detail of how language models are trained. **Teacher forcing** means that at every position the model is fed the true previous tokens, not its own earlier predictions. In imitation terms, the learner is always evaluated in states the expert visited. Pretraining is the same objective with the whole internet as the expert.

The code below makes the correspondence literal: build the state-action pairs from a token sequence, compute the cloning loss on them, and check that it equals the masked teacher-forced loss.

```python
import numpy as np


def bc_pairs(tokens, prompt_len):
    """Turn one expert sequence into (state, action) pairs: state = prefix, action = next token."""
    return [(tuple(tokens[:t]), tokens[t]) for t in range(prompt_len, len(tokens))]


def toy_next_token_probs(prefix, vocab=6):
    """A stand-in policy: any function from a prefix to a distribution over the next token."""
    rng = np.random.default_rng(sum((i + 1) * tok for i, tok in enumerate(prefix)))
    logits = rng.normal(size=vocab)
    return np.exp(logits) / np.exp(logits).sum()


def test_teacher_forcing_is_behavior_cloning():
    tokens, prompt_len = [3, 1, 4, 1, 5], 2                 # two prompt tokens, three response tokens
    pairs = bc_pairs(tokens, prompt_len)
    assert pairs[0] == ((3, 1), 4) and pairs[-1] == ((3, 1, 4, 1), 5)

    # Behavior cloning loss: average negative log-likelihood of the expert action in each expert state.
    bc_loss = -np.mean([np.log(toy_next_token_probs(s)[a]) for s, a in pairs])

    # SFT loss: feed the TRUE prefix at every position (teacher forcing), score the true next token,
    # and mask out the prompt positions.
    token_losses = [-np.log(toy_next_token_probs(tuple(tokens[:t]))[tokens[t]]) for t in range(len(tokens))]
    mask = [t >= prompt_len for t in range(len(tokens))]
    sft_loss = sum(l for l, m in zip(token_losses, mask) if m) / sum(mask)

    assert np.isclose(bc_loss, sft_loss)
```

Everything in the next section therefore applies to language models, with "state the expert never visited" read as "prefix no human would have written".

## Why behavior cloning fails

Supervised learning rests on one assumption: test inputs come from the same distribution as training inputs. Behavior cloning breaks it by construction.

The training states come from the expert's state distribution, $d_{\pi^*}$: the situations that arise when the expert is in control. At test time the learner is in control, and the states come from its own distribution $d_{\pi_\theta}$. The policy's outputs determine its future inputs. One slightly wrong action leads to a state slightly off the expert's path. The expert was rarely or never there, so the policy has little or no data for it and is more likely to err again, which moves it further away. This mismatch is called **covariate shift**, and the feedback loop is called **compounding error**.

<figure>
<svg viewBox="0 0 360 170" width="360" role="img" aria-label="A shaded horizontal band marks the states covered by demonstrations, with the expert's path running through its middle. The learner's path starts on the expert's path, makes a small error, drifts to the edge of the band, then leaves it and diverges steeply where there is no data.">
  <rect x="20" y="60" width="320" height="36" fill="currentColor" fill-opacity="0.12" stroke="none"/>
  <line x1="20" y1="78" x2="340" y2="78" stroke="currentColor" stroke-width="1.5" stroke-dasharray="6 4"/>
  <polyline points="20,78 90,80 140,86 180,94 220,108 260,126 300,146 335,160" fill="none" stroke="currentColor" stroke-width="2"/>
  <circle cx="140" cy="86" r="4" fill="currentColor"/>
  <text x="24" y="52" font-size="12" fill="currentColor">states covered by the demonstrations</text>
  <text x="296" y="73" font-size="12" fill="currentColor">expert</text>
  <text x="104" y="114" font-size="12" fill="currentColor">small error</text>
  <text x="40" y="142" font-size="12" fill="currentColor">no data here: errors compound</text>
  <text x="290" y="128" font-size="12" fill="currentColor">learner</text>
</svg>
<figcaption>Drifting off the expert's state distribution. Inside the band the cloned policy is accurate. One small error moves it toward the edge, and outside the band nothing in the training data says how to get back.</figcaption>
</figure>

Driving is the standard example. Human drivers stay in the middle of the lane, so recordings contain almost no examples of a car angled toward the shoulder. A cloned policy that drifts a little is in exactly that unrecorded situation.

### The quadratic bound

Ross and Bagnell (2010) made this precise. Take a task of $T$ steps with a cost between 0 and 1 at each step, and let $J(\pi)$ be the expected total cost of policy $\pi$. Suppose the learned policy $\hat\pi$ disagrees with the expert with probability $\epsilon$ on states drawn from the expert's distribution, which is what a supervised learner's held-out error measures. Then

$$
J(\hat\pi) \;\le\; J(\pi^*) + T^2 \epsilon
$$

and there are problems where the bound is reached. In ordinary supervised learning, an error rate of $\epsilon$ over $T$ predictions costs about $T\epsilon$. Here the cost grows with the **square** of the horizon.

The intuition takes three lines. The learner's first mistake happens at any given step with probability at most $\epsilon$. Before that mistake it is on the expert's distribution, where its error rate is known. After it, the learner may be somewhere it has no data, and in the worst case it pays cost 1 on every remaining step. A first mistake at step $t$ therefore costs up to $T - t$, and

$$
\sum_{t=1}^{T} \epsilon\,(T - t) \;\approx\; \frac{\epsilon T^2}{2}
$$

The quadratic comes from multiplying two things that each grow with $T$: the number of chances to make a first mistake, and the price of each one.

The bound is a worst case. If the learner can recover from a mistake in a few steps, the price of each mistake is a constant and the total goes back to linear. How bad cloning is in practice depends on how unforgiving the task is and how well the function approximator generalizes just outside the data.

### A corridor experiment

A car drives down a corridor. The state is its distance $d$ from the center line, from 0 to 6. There are four steering controls, and which one is correct depends on $d$. The correct control moves the car one step back toward the center (or keeps it there). Any other control moves it one step further out. Independently of the action, a gust of wind pushes the car outward with probability 0.05 at each step. The cost is 1 for every step spent off the center line.

The expert always picks the correct control. Because of the gusts it does leave the center line, so the demonstrations contain some recovery examples at $d = 1$, a few at $d = 2$, and almost none further out.

```python
DEPTH, N_ACTIONS, GUST = 6, 4, 0.05
RIGHT_ACTION = np.arange(DEPTH + 1) % N_ACTIONS        # the expert's action at each distance


def expert_table():
    pi = np.zeros((DEPTH + 1, N_ACTIONS))
    pi[np.arange(DEPTH + 1), RIGHT_ACTION] = 1.0
    return pi


def corridor_step(d, action, u):
    """u is a uniform random number; a gust happens when u < GUST."""
    if action == RIGHT_ACTION[d] and u >= GUST:
        return max(d - 1, 0)
    return min(d + 1, DEPTH)


def corridor_rollout(pi, steps, rng):
    """States visited when policy table pi drives for `steps` steps from the center line."""
    d, visited = 0, []
    for u_action, u_gust in rng.random((steps, 2)):
        visited.append(d)
        action = min(int(np.searchsorted(np.cumsum(pi[d]), u_action)), N_ACTIONS - 1)
        d = corridor_step(d, action, u_gust)
    return visited


def add_expert_labels(counts, states):
    for d in states:
        counts[d, RIGHT_ACTION[d]] += 1


def fit_policy(counts):
    """Maximum likelihood for a table is normalized counts. One pseudo-count per action
    keeps unseen states uniform and rarely seen states uncertain."""
    return (counts + 1.0) / (counts.sum(axis=1, keepdims=True) + N_ACTIONS)


def behavior_cloning(n_labels, rng):
    counts = np.zeros((DEPTH + 1, N_ACTIONS))
    add_expert_labels(counts, corridor_rollout(expert_table(), n_labels, rng))
    return fit_policy(counts)
```

The learner is a table fit by maximum likelihood, and it acts by sampling from that table. At $d = 0$, where it has about 190 examples, it is right about 98% of the time. At $d = 2$ it may have one example or none, and with none it is guessing among four controls.

Because the model is known and tiny, the expected cost of any policy table can be computed exactly by pushing the state distribution forward one step at a time. That removes sampling noise from the evaluation. The same computation gives $\epsilon$, the learner's error rate on the expert's own state distribution, so the bound can be checked directly.

```python
def state_distributions(pi, horizon):
    """Row t is the exact distribution over distances at step t under policy table pi."""
    P = np.zeros((DEPTH + 1, DEPTH + 1))
    for d in range(DEPTH + 1):
        p_back = pi[d, RIGHT_ACTION[d]] * (1 - GUST)
        P[d, max(d - 1, 0)] += p_back
        P[d, min(d + 1, DEPTH)] += 1 - p_back
    mu, rows = np.eye(DEPTH + 1)[0], []
    for _ in range(horizon):
        rows.append(mu)
        mu = mu @ P
    return np.array(rows)


def expected_cost(pi, horizon):
    """Expected number of steps spent off the center line."""
    return float(state_distributions(pi, horizon)[:, 1:].sum())


def error_on_expert_states(pi, horizon):
    """Epsilon: probability of deviating from the expert, on the expert's own state distribution."""
    d_expert = state_distributions(expert_table(), horizon).mean(axis=0)
    return float(d_expert @ (1 - pi[np.arange(DEPTH + 1), RIGHT_ACTION]))


def bc_regret_by_horizon(horizons, n_labels=200, n_learners=60):
    rng = np.random.default_rng(0)
    learners = [behavior_cloning(n_labels, rng) for _ in range(n_learners)]
    regrets = []
    for T in horizons:
        expert_cost = expected_cost(expert_table(), T)
        gaps = [expected_cost(pi, T) - expert_cost for pi in learners]
        for pi, gap in zip(learners, gaps):
            assert gap <= T * T * error_on_expert_states(pi, T) + 1e-9      # the Ross-Bagnell bound
        regrets.append(float(np.mean(gaps)))
    return regrets


def test_bc_regret_grows_faster_than_linearly():
    r25, r50, r100 = bc_regret_by_horizon([25, 50, 100])
    assert r50 > 3 * r25 and r100 > 3 * r50          # doubling the horizon more than triples the regret
    rng = np.random.default_rng(0)
```

Averaged over 60 learners, each trained on 200 expert steps, the **regret** (cost above the expert's) is:

| Horizon $T$ | Expert's cost | BC regret | Ratio to previous row |
|---|---|---|---|
| 25 | 1.3 | 3.1 | |
| 50 | 2.6 | 11.1 | 3.6 |
| 100 | 5.2 | 36.6 | 3.3 |
| 200 | 10.5 | 107.2 | 2.9 |
| 400 | 21.0 | 271.7 | 2.5 |

The expert's cost doubles when the horizon doubles, as any per-step cost would. The learner's regret more than triples. Its error rate on the expert's states is under 3%, a number that would look fine on a validation set. Its cost at $T = 100$ is eight times the expert's. The held-out error measures the learner where the expert goes, and the learner does not stay there.

The ratio falls toward 2 at long horizons because the corridor has a wall. Once the car is pinned at $d = 6$ it cannot get any worse, so regret can grow no faster than one per step. Quadratic growth is the regime where mistakes are still accumulating.

### Exposure bias

In language modeling the same problem is called **exposure bias**. During training with teacher forcing, the model only ever sees human-written prefixes. During generation it conditions on its own output. An odd token early on produces a prefix unlike any in the training data, and the continuation is predicted from a region the model was never trained on.

For a long output the arithmetic is unforgiving. A process that goes wrong irrecoverably with probability 1% per step completes 100 steps cleanly with probability $0.99^{100} \approx 0.37$. This is why per-step accuracy says little about whether a model can finish a long task. Large pretrained models suffer less than the worst case, because their data is broad enough that most off-path prefixes still resemble something they have seen, and because text often allows recovery: the next sentence can correct the last. The cases that hurt are the unrecoverable ones, such as an arithmetic slip that every later line builds on.

## DAgger: ask the expert about your own mistakes

The diagnosis suggests the cure. The learner needs labels on the states **it** visits, not the states the expert visits. **DAgger** (dataset aggregation), from Ross, Gordon and Bagnell (2011), gets them by keeping the expert in the loop:

1. Train a first policy by behavior cloning on expert demonstrations.
2. Run the **current learner** in the environment and record the states it visits.
3. Ask the expert what it would have done in each of those states. The learner's own actions are discarded. Only the states are kept.
4. Add the newly labeled pairs to one growing dataset and retrain on all of it.
5. Repeat from step 2.

The original paper also allows mixing: early on, let the expert take the controls on some fraction of steps so the first rollouts are not hopeless, and decay that fraction to zero. The simplest version, used below, hands control to the learner entirely after the first round.

Aggregating matters. Training only on the latest round would make the policy forget how to behave in states it has since learned to avoid, and it could oscillate. Training on everything makes each new policy the best one in hindsight on all the states any earlier policy reached.

### Why the bound becomes linear

After enough rounds, the training distribution is the learner's own state distribution, so the covariate shift is gone. Let $\epsilon_N$ be the error rate the policy class can achieve on those aggregated states. The learner now makes about $T\epsilon_N$ mistakes in an episode, and each mistake is made in a state where the dataset holds the expert's corrections for what follows. If $u$ is the most that a single wrong action can add to the total cost when the expert drives afterward, the paper's guarantee is that some policy in the sequence satisfies

$$
J(\hat\pi) \;\le\; J(\pi^*) + u\,T\,\epsilon_N + O(1)
$$

after a number of rounds on the order of $uT$. That is linear in $T$ whenever a single slip is recoverable ($u$ is a constant). In the corridor one wrong control leaves the car two positions further out than the right one would have, which the expert undoes in about two steps, so $u \approx 2$. If one wrong action is fatal even for the expert, $u$ is on the order of $T$ and no method can avoid the quadratic.

Two cautions. $\epsilon_N$ is measured on a harder distribution than the $\epsilon$ of behavior cloning, since it includes all the strange states the learner wandered into. And the guarantee needs a policy class that can fit the expert there.

```python
def dagger(n_labels_per_round, rounds, rng):
    counts = np.zeros((DEPTH + 1, N_ACTIONS))
    add_expert_labels(counts, corridor_rollout(expert_table(), n_labels_per_round, rng))   # round 0 is plain BC
    pi = fit_policy(counts)
    for _ in range(rounds):
        visited = corridor_rollout(pi, n_labels_per_round, rng)    # the LEARNER drives
        add_expert_labels(counts, visited)                         # the expert says what it would have done
        pi = fit_policy(counts)                                    # retrain on everything so far
    return pi


def test_dagger_beats_bc_with_the_same_number_of_expert_labels():
    T, rounds, per_round, trials = 100, 4, 200, 60
    expert_cost = expected_cost(expert_table(), T)
    rng = np.random.default_rng(1)
    bc = np.mean([expected_cost(behavior_cloning(per_round * (rounds + 1), rng), T) for _ in range(trials)])
    dag = np.mean([expected_cost(dagger(per_round, rounds, rng), T) for _ in range(trials)])
    assert dag - expert_cost < 0.3 * (bc - expert_cost)
```

Both methods get 1,000 expert labels. Behavior cloning spends them all on states the expert visits and ends with a regret of about 9.9 at $T = 100$. DAgger spends 800 of them on states the learner visits and ends at about 1.6. Extra demonstrations mostly add more examples of driving straight down the middle, which the learner already knew.

### The cost of an interactive expert

DAgger needs an expert who can be queried on demand, on arbitrary states chosen by a flawed learner. That is a heavy requirement:

- **The learner drives.** A partially trained policy controls the real system during data collection, which for a car or a patient is the very danger imitation was meant to avoid. Practical variants let the expert take over when things look unsafe.
- **Labeling without control is unnatural.** A human asked "what would you do here?" about a state they did not cause gives worse labels than one who is actually driving.
- **It needs many rounds**, each a deploy, collect, label, retrain cycle.

It works best when the expert is a program: a slow planner, a search procedure or a larger model whose answers a fast policy is trained to reproduce. Then queries are cheap and unlimited. For sequence models, the related idea of feeding the model its own predictions during training is called scheduled sampling (Bengio and coauthors, 2015).

## Inverse RL and adversarial imitation

Behavior cloning copies actions. A different reading of a demonstration is that the expert is optimizing something, and the thing worth learning is **what**.

**Inverse reinforcement learning** (IRL) takes the demonstrations and the environment and looks for a reward function under which the expert's behavior is optimal. A policy is then trained by ordinary RL on the recovered reward. The attraction is transfer. A reward such as "reach the goal and avoid collisions" is a more compact and more portable description of the task than a table of actions, and a policy optimizing it knows what to do in states the expert never visited.

The difficulty is that the problem is badly underdetermined. Ng and Russell (2000) pointed out that the reward that is zero everywhere makes every policy optimal, so it "explains" any demonstrations. More generally, many rewards share the same optimal policy: scaling a reward changes nothing, and neither does adding a potential-based shaping term, as shown in [Markov decision processes](./mdps#shaping-without-changing-the-goal). IRL methods differ mainly in the extra principle they use to pick one answer, such as a margin (the expert should beat other policies by as much as possible) or maximum entropy (among behaviors consistent with the demonstrations, assume the least committed one). Classic IRL is also expensive: every candidate reward is tested by solving an RL problem.

**Generative adversarial imitation learning** (GAIL), from Ho and Ermon (2016), skips the explicit reward. It trains two networks against each other in the manner of a GAN. A discriminator learns to tell the expert's state-action pairs from the learner's. The policy is trained by a policy-gradient method, with "the discriminator thinks this came from the expert" as its reward. At the equilibrium, the learner's distribution over state-action pairs matches the expert's. Because the learner is rewarded for staying on the expert's distribution across whole rollouts, it learns to return when it drifts, which is what cloning lacks.

The trade is different from DAgger's. GAIL needs no reward and no further access to the expert, but it needs a great deal of interaction with the environment, and it inherits the instability of adversarial training.

| Method | Needs expert queries | Needs environment interaction | Handles its own drift |
|---|---|---|---|
| Behavior cloning | No | No | No |
| DAgger | Yes | Yes | Yes |
| IRL, GAIL | No | Yes, a lot | Yes |

## Offline RL

Now add rewards to the log and drop the assumption that the data came from an expert. **Offline RL** (also called batch RL) asks for the best policy that can be learned from a fixed dataset of transitions $(s, a, r, s')$ collected by some **behavior policy** $\pi_\beta$, with no further interaction.

This looks like something already solved. Q-learning is **off-policy**: [its update](./td-and-q-learning#q-learning-off-policy-td-control) uses any transition, whoever chose the action. DQN trains from a replay buffer of old data. So fill the buffer with the dataset, never add to it, and run the usual algorithm. In practice this often fails badly, with value estimates that grow without limit and a policy worse than the one that collected the data.

### Why the max breaks

The Q-learning target is

$$
y = r + \gamma \max_{a'} Q(s', a')
$$

The dataset contains the next state $s'$, but the max ranges over **every** action in it, including ones the data never shows being taken there. For those **out-of-distribution** actions, $Q(s', a')$ was never trained toward anything. Its value is whatever the function approximator extrapolates. Fujimoto and coauthors (2019) named this **extrapolation error**.

Extrapolation alone would be noise. The max turns it into bias. Some of the untrained values will be too high and some too low, and the max selects the ones that are too high. This is the [maximization bias](./td-and-q-learning#maximization-bias-and-double-q-learning) of ordinary Q-learning, with the safety net removed. Online, an overestimated action gets chosen, the real return disappoints, and the estimate is corrected. Offline, the agent never tries it, so the fiction is never tested. It is instead copied backward through the Bellman backup into the values of earlier states, where the next max adds to it.

<figure>
<svg viewBox="0 0 360 190" width="360" role="img" aria-label="A plot of value against action. A shaded region in the middle marks the actions present in the data, with four data points on the true value curve. The learned curve matches the true curve inside the shaded region but rises steeply to the right of it, so its maximum is at an action far outside the data, where the true value is low.">
  <rect x="110" y="20" width="100" height="140" fill="currentColor" fill-opacity="0.1" stroke="none"/>
  <line x1="30" y1="160" x2="340" y2="160" stroke="currentColor" stroke-width="1"/>
  <line x1="30" y1="160" x2="30" y2="20" stroke="currentColor" stroke-width="1"/>
  <path d="M30 130 Q 160 40 340 140" fill="none" stroke="currentColor" stroke-width="2"/>
  <path d="M34 150 Q 80 100 112.5 93 L 142 88.4 L 172.5 87.5 L 204 90.4 Q 260 96 330 34" fill="none" stroke="currentColor" stroke-width="1.5" stroke-dasharray="5 4"/>
  <circle cx="112.5" cy="93" r="3.5" fill="currentColor"/>
  <circle cx="142" cy="88.4" r="3.5" fill="currentColor"/>
  <circle cx="172.5" cy="87.5" r="3.5" fill="currentColor"/>
  <circle cx="204" cy="90.4" r="3.5" fill="currentColor"/>
  <circle cx="330" cy="34" r="5" fill="none" stroke="currentColor" stroke-width="1.5"/>
  <text x="36" y="30" font-size="12" fill="currentColor">value</text>
  <text x="298" y="178" font-size="12" fill="currentColor">action</text>
  <text x="160" y="178" font-size="12" text-anchor="middle" fill="currentColor">actions in the data</text>
  <text x="222" y="42" font-size="12" fill="currentColor">learned Q</text>
  <text x="296" y="20" font-size="12" fill="currentColor">argmax</text>
  <text x="262" y="146" font-size="12" fill="currentColor">true Q</text>
</svg>
<figcaption>In-distribution and out-of-distribution actions. The learned Q (dashed) is pinned to the truth only where there is data. Outside that region it is free to be wrong, and the argmax goes looking for the place where it is most wrong upward.</figcaption>
</figure>

### Overestimation in a chain

The demo strips the problem to its core. A chain of 20 states, 5 actions per state, and every action moves one step forward. The only reward is 1 on the final step, so with no discounting the true value of every state-action pair is exactly 1. The dataset contains action 0 only. For the four unseen actions, the "network" returns its value for the seen action plus a zero-mean error with standard deviation 0.1, which stands in for a function approximator that generalizes reasonably but imperfectly.

```python
def offline_chain_values(in_sample, n_states=20, n_actions=5, noise=0.1, seed=0):
    """A chain s0 -> s1 -> ... -> end. Every action moves forward, and the only reward is 1 on the
    last step, so the true value of every state-action pair is exactly 1 (no discounting).
    The dataset contains action 0 only. For an unseen action the 'network' guesses the value
    of the seen action plus a small zero-mean error."""
    rng = np.random.default_rng(seed)
    error = rng.normal(0.0, noise, size=(n_states, n_actions))
    error[:, 0] = 0.0                                   # action 0 is in the data
    q_seen = np.zeros(n_states)
    q_seen[-1] = 1.0                                    # last step: reward 1, then the episode ends
    greedy_is_unseen = 0
    for s in range(n_states - 2, -1, -1):               # back up from the end of the chain
        guesses = q_seen[s + 1] + error[s + 1]          # Q(s', a') for every a'
        greedy_is_unseen += int(guesses.argmax() != 0)
        q_seen[s] = guesses[0] if in_sample else guesses.max()
    return q_seen, greedy_is_unseen


def test_max_over_unseen_actions_overestimates():
    starts = [offline_chain_values(in_sample=False, seed=s)[0][0] for s in range(200)]
    assert np.mean(starts) > 2.5                        # true value is 1.0
    assert min(starts) >= 1.0                           # the error is never downward
    _, n_unseen = offline_chain_values(in_sample=False)
    assert n_unseen >= 15                               # the greedy policy leaves the data in most states
    q_in_sample, _ = offline_chain_values(in_sample=True)
    assert np.allclose(q_in_sample, 1.0)                # backing up only the dataset action is exact
```

Each individual guess is off by about 0.1 in a random direction. After 19 backups through the max, the estimated value of the start state averages about 3.0 where the truth is 1.0, and across 200 random seeds it is never below the truth. The greedy policy picks an action that was never tried in 18 of 19 states. In this toy every action is actually fine. In a real problem the unseen action the policy has been talked into might steer off the road.

The last assertion is the hint for everything that follows. Back up through the action the dataset actually took at $s'$, as SARSA does, and no unseen action is ever queried. The result is exact, but it is the value of the behavior policy, not of anything better. The methods below are different ways to improve on the behavior policy while staying where the data can vouch for the values.

## Four families of offline methods

### Policy constraint

Keep the learned policy close to the behavior policy, so that the actions it chooses, and therefore the actions in the max, are ones the data covers.

- **BCQ** (Fujimoto and coauthors, 2019) fits a generative model of which actions the dataset takes in each state and lets the max range only over actions that model proposes.
- **Behavior-regularized** methods add a penalty for divergence between the learned policy and the behavior policy to the actor's objective.
- **TD3+BC** (Fujimoto and Gu, 2021) is the minimal version: take an ordinary off-policy actor-critic and add a behavior cloning term to the policy's loss.

The tension is built in. Constrain tightly and the result is behavior cloning, which cannot beat the data. Constrain loosely and extrapolation error returns. These methods also need an estimate of $\pi_\beta$ or a distance to it, which is itself hard when the data mixes several policies.

TD3 itself is explained in [Continuous control and multi-agent RL](./continuous-control-and-multi-agent#td3-three-fixes).

### Conservative value estimation

Leave the policy alone and fix the values. **Conservative Q-learning** (CQL), from Kumar and coauthors (2020), adds a regularizer to the usual Bellman error loss:

$$
\min_Q \;\; \alpha \Big( \mathbb{E}_{s \sim \mathcal{D}} \Big[ \log \sum_a \exp Q(s, a) \Big] - \mathbb{E}_{(s, a) \sim \mathcal{D}} \big[ Q(s, a) \big] \Big) + \tfrac{1}{2}\, \mathbb{E}_{\mathcal{D}} \Big[ \big( Q(s, a) - y \big)^2 \Big]
$$

Read the two terms inside the parentheses separately. The log-sum-exp is a soft maximum over all actions, so minimizing it **pushes down** on the Q-values in each state, hardest on whichever are largest. Its gradient with respect to $Q(s, a)$ is the softmax probability of $a$. The second term **pushes up** on the actions that are in the data. For a well-covered action the two roughly cancel and the Bellman term decides its value. For an unseen action only the push down acts. An erroneous peak outside the data is therefore flattened, with no need to model the behavior policy or to identify which actions are out of distribution.

What this buys is a guarantee in the safe direction: the paper proves that, for a large enough $\alpha$, the expected value of a policy under the learned Q-function is a **lower bound** on that policy's true value. A policy that maximizes a lower bound cannot be led on by imaginary value. The price is pessimism. Too large an $\alpha$ undervalues good actions that are thinly covered, and the policy collapses toward the behavior policy.

```python
def cql_one_state(alpha, steps=3000, lr=0.1):
    """One state, six actions. Actions 0-2 are in the data with known rewards.
    Actions 3-5 are not, and start with optimistic errors."""
    rewards = np.array([1.0, 0.5, 0.8])
    q = np.array([1.0, 0.5, 0.8, 2.0, 1.5, 3.0])
    for _ in range(steps):
        grad = np.zeros(6)
        grad[:3] += (q[:3] - rewards) / 3               # Bellman error (here just regression on reward)
        grad += alpha * np.exp(q) / np.exp(q).sum()     # push down: gradient of log-sum-exp is softmax
        grad[:3] -= alpha / 3                           # push up on dataset actions
        q -= lr * grad
    return q


def test_cql_regularizer_pushes_unseen_actions_down():
    q_plain = cql_one_state(alpha=0.0)
    assert q_plain.argmax() == 5                        # no regularizer: the greedy action is one never tried
    q = cql_one_state(alpha=1.0)
    assert q.argmax() == 0                              # greedy action is now the best one in the data
    assert q[3:].max() < q[:3].min()                    # every unseen action sits below every seen one
    assert q[0] <= 1.0                                  # and the value of the chosen action is not overestimated
```

Without the regularizer the greedy action is one that was never tried. With it, every unseen action ends up far below every seen one, and the greedy action is the best in the data with a value slightly under its true reward (0.89 against 1.0). One detail is worth noticing: the value of action 1 ends at 0.64, above its true 0.5, because the push-up term raises every dataset action. The lower bound holds for the value of the policy, in expectation, not for each entry separately.

### In-sample learning with expectiles

The third family asks whether the max over actions can be approximated **without ever evaluating an action outside the dataset**. **Implicit Q-learning** (IQL), from Kostrikov, Nair and Levine (2021), does it with a statistical tool called an expectile.

The mean of a set of numbers is the value $m$ that minimizes the sum of squared distances to them. An **expectile** tilts that: numbers above $m$ get weight $\tau$ and numbers below get weight $1 - \tau$.

$$
m_\tau = \arg\min_m \sum_i w_i\,(x_i - m)^2, \qquad w_i = \begin{cases} \tau & \text{if } x_i > m \\ 1 - \tau & \text{otherwise} \end{cases}
$$

With $\tau = 0.5$ it is the mean. As $\tau$ rises toward 1, falling below a sample is penalized much more than rising above one, so $m_\tau$ climbs toward the largest sample. It can never pass the largest sample, since moving beyond it would increase every term.

A hand example: the numbers 0 and 5 with $\tau = 0.9$. Setting the derivative to zero gives $0.9\,(5 - m) = 0.1\,(m - 0)$, so $m = 4.5$. For the numbers 1, 2, 3, 4, 10, the expectiles at $\tau = 0.5, 0.7, 0.9, 0.99$ are 4.0, 5.3, 7.7 and 9.7.

```python
def expectile(values, tau, iters=200):
    """The m minimizing sum_i w_i (x_i - m)^2 with w_i = tau above m and 1 - tau below."""
    x = np.asarray(values, dtype=float)
    m = x.mean()
    for _ in range(iters):
        w = np.where(x > m, tau, 1 - tau)
        m = (w * x).sum() / w.sum()                     # a weighted mean, with weights that depend on m
    return float(m)


def test_expectiles():
    x = [1.0, 2.0, 3.0, 4.0, 10.0]
    assert np.isclose(expectile(x, 0.5), 4.0)                        # tau = 0.5 is the ordinary mean
    assert np.isclose(expectile([0.0, 5.0], 0.9), 4.5)               # the hand calculation above
    levels = [expectile(x, t) for t in (0.5, 0.7, 0.9, 0.99, 0.999)]
    assert all(a < b for a, b in zip(levels, levels[1:]))            # increasing in tau
    assert levels[-1] < 10.0 and 10.0 - levels[-1] < 0.05            # approaches the max, never passes it

    grid, xs = np.linspace(0, 10, 1001), np.array(x)                 # brute force on the definition
    loss = [(np.where(xs > m, 0.9, 0.1) * (xs - m) ** 2).sum() for m in grid]
    assert abs(grid[int(np.argmin(loss))] - expectile(x, 0.9)) < 0.01
```

IQL uses this as follows. Learn two functions from the dataset:

- $V(s)$, by expectile regression toward $Q(s, a)$ over the actions $a$ **that appear in the data** at $s$. With $\tau$ near 1, $V(s)$ approximates the value of the best action the dataset contains in that state.
- $Q(s, a)$, by ordinary squared error toward $r + \gamma V(s')$. There is no max in this target, and no action is ever sampled from a policy.

The max of Q-learning has been replaced by "a high expectile of what the data did". $\tau$ is the dial: at 0.5 the method evaluates the behavior policy (the SARSA backup from the chain demo), and as it approaches 1 it approaches Q-learning restricted to dataset actions. The paper uses values such as 0.7 and 0.9. The policy is extracted at the end by **advantage-weighted** behavior cloning: clone the dataset's actions, weighting each by $\exp\big(\beta\,(Q(s, a) - V(s))\big)$, so actions the critic rates above average are imitated more.

In a stochastic environment a high expectile has a side effect: it also favors lucky outcomes of the same action, not only better actions. That is one reason not to push $\tau$ all the way to 1.

### Return-conditioned supervised learning

The fourth family abandons value functions. Label each time step of each trajectory with its **return-to-go**, the sum of rewards from that step to the end. Then train a policy by plain supervised learning to predict the action from the state **and** the return-to-go. At test time, feed in a high target return and let the model produce the actions that, in the data, went with such returns.

Schmidhuber (2019) called this **upside-down RL**: instead of predicting rewards from actions, take the desired reward as an input and predict the action. The **Decision Transformer** (Chen and coauthors, 2021) implements it with a causal transformer over a sequence of return-to-go, state and action tokens, trained like a language model. There are no Bellman backups, no max and so no extrapolation error in the Q-learning sense, and it reuses the most reliable machinery in deep learning.

The limits come from the same simplicity:

- **Conditioning is not optimizing.** Asking for a return higher than anything in the data is itself an out-of-distribution input, with no guarantee about what comes out.
- **Luck looks like skill.** In a stochastic environment, some high-return trajectories are high because the dice fell well. Conditioning on a high return asks the model to imitate the actions that preceded good luck.
- **No stitching**, which is the subject of the next section.

## Stitching

Here is the property that separates offline RL from every form of imitation. Suppose the dataset contains a trajectory that starts well and ends badly, and another that starts badly and ends well, and the two pass through a common state. No single trajectory is good. The optimal behavior, the good start followed by the good ending, is nowhere in the data as a whole, yet every piece of it is.

<figure>
<svg viewBox="0 0 360 150" width="360" role="img" aria-label="Three nodes in a row labeled start, mid and end. Two arcs go from start to mid and two from mid to end. Upper arcs pay 5 and lower arcs pay 0. Trajectory one, drawn solid, takes the upper arc and then the lower arc. Trajectory two, drawn dashed, takes the lower arc and then the upper arc.">
  <defs><marker id="stitch-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <circle cx="50" cy="72" r="22" fill="none" stroke="currentColor" stroke-width="1.5"/>
  <circle cx="180" cy="72" r="22" fill="none" stroke="currentColor" stroke-width="1.5"/>
  <circle cx="310" cy="72" r="22" fill="none" stroke="currentColor" stroke-width="1.5"/>
  <text x="50" y="76" font-size="12" text-anchor="middle" fill="currentColor">start</text>
  <text x="180" y="76" font-size="12" text-anchor="middle" fill="currentColor">mid</text>
  <text x="310" y="76" font-size="12" text-anchor="middle" fill="currentColor">end</text>
  <path d="M68 58 Q 115 24 161 57" fill="none" stroke="currentColor" stroke-width="2" marker-end="url(#stitch-arr)"/>
  <path d="M198 86 Q 245 120 291 87" fill="none" stroke="currentColor" stroke-width="2" marker-end="url(#stitch-arr)"/>
  <path d="M68 86 Q 115 120 161 87" fill="none" stroke="currentColor" stroke-width="1.5" stroke-dasharray="5 4" marker-end="url(#stitch-arr)"/>
  <path d="M198 58 Q 245 24 291 57" fill="none" stroke="currentColor" stroke-width="1.5" stroke-dasharray="5 4" marker-end="url(#stitch-arr)"/>
  <text x="115" y="30" font-size="12" text-anchor="middle" fill="currentColor">+5</text>
  <text x="245" y="30" font-size="12" text-anchor="middle" fill="currentColor">+5</text>
  <text x="115" y="120" font-size="12" text-anchor="middle" fill="currentColor">0</text>
  <text x="245" y="120" font-size="12" text-anchor="middle" fill="currentColor">0</text>
  <text x="180" y="144" font-size="12" text-anchor="middle" fill="currentColor">solid: trajectory 1, dashed: trajectory 2</text>
</svg>
<figcaption>Two logged trajectories, each with return 5. The best policy takes both upper arcs for a return of 10, a path that neither trajectory follows.</figcaption>
</figure>

Dynamic programming finds it. The Bellman backup at the middle state learns that the upper arc is worth 5, from trajectory 2. The backup at the start then learns that trajectory 1's first action leads to a state worth about 5, so it is worth about 10. Values are attached to **states**, not to trajectories, so information from one trajectory flows into another wherever they meet. This is the same mechanism that made TD learning more data-efficient than Monte Carlo.

Now go through what each method does with this dataset:

- **Behavior cloning** sees each action half the time in each state and reproduces that mix. Its expected return is 5.
- **Return conditioning** sees a return-to-go of 5 at the start for both trajectories, so a request for 5 can be met, by either route. A request for 10 matches nothing in the table. A neural network would produce something for that input, but nothing in training tied it to the stitched path.
- **In-sample value learning** computes $V(\text{mid}) = 4.5$ (the 0.9-expectile of 0 and 5, as in the hand example), then $Q(\text{start}, \text{upper}) = 5 + 4.5 = 9.5$ against $Q(\text{start}, \text{lower}) = 4.5$, and picks the upper arc both times.

```python
START, MIDDLE, END = 0, 1, None


def two_step_env(state, action):
    """Action 1 pays 5 in either state; action 0 pays nothing. START leads to MIDDLE, MIDDLE ends."""
    return (5.0 if action == 1 else 0.0), (MIDDLE if state == START else END)


TRAJECTORIES = [
    [(START, 1, 5.0, MIDDLE), (MIDDLE, 0, 0.0, END)],      # good first half, bad second half: return 5
    [(START, 0, 0.0, MIDDLE), (MIDDLE, 1, 5.0, END)],      # bad first half, good second half: return 5
]
TRANSITIONS = [step for traj in TRAJECTORIES for step in traj]


def run_policy(act):
    """act(state, return_so_far) -> action. Returns the total reward in the real environment."""
    state, total = START, 0.0
    while state is not END:
        reward, state = two_step_env(state, act(state, total))
        total += reward
    return total


def return_conditioned_table():
    """Supervised learning of action given (state, return-to-go), as a lookup table."""
    table = {}
    for traj in TRAJECTORIES:
        to_go = sum(r for _, _, r, _ in traj)
        for s, a, r, _ in traj:
            table.setdefault((s, to_go), set()).add(a)
            to_go -= r
    return table


def iql_tabular(tau=0.9, sweeps=50):
    q = {(s, a): 0.0 for s, a, _, _ in TRANSITIONS}
    v = {START: 0.0, MIDDLE: 0.0}
    for _ in range(sweeps):
        for s in v:                                         # V(s): expectile over DATASET actions only
            v[s] = expectile([q[s2, a] for (s2, a) in q if s2 == s], tau)
        for s, a, r, s_next in TRANSITIONS:                 # Q(s, a): a backup with no max in it
            q[s, a] = r + (0.0 if s_next is END else v[s_next])
    return q, v


def test_stitching():
    best_in_data = max(sum(r for _, _, r, _ in traj) for traj in TRAJECTORIES)
    assert best_in_data == 5.0

    # Behavior cloning copies the 50/50 mix at each state: average return 5.
    bc_returns = [run_policy(lambda s, g, plan=plan: plan[s]) for plan in [(0, 0), (0, 1), (1, 0), (1, 1)]]
    assert np.mean(bc_returns) == 5.0

    # Return conditioning: asking for 5 works, asking for 10 has no matching example.
    table = return_conditioned_table()
    assert (START, 10.0) not in table
    for first_action in table[START, 5.0]:
        act = lambda s, got: first_action if s == START else min(table[s, 5.0 - got])
        assert run_policy(act) == 5.0

    # In-sample value learning stitches the two good halves together.
    q, v = iql_tabular()
    assert np.isclose(v[MIDDLE], 4.5) and np.isclose(q[START, 1], 9.5)
    greedy = lambda s, got: max((a for (s2, a) in q if s2 == s), key=lambda a: q[s, a])
    assert run_policy(greedy) == 10.0 > best_in_data
```

Stitching is why offline RL can return a policy better than the best trajectory it was shown, and why adding mediocre, exploratory data can help it where it would only dilute a cloning dataset. It also sets the rule for choosing between them. If the data is uniformly expert, cloning is simple, stable and hard to beat. If the data is mixed, with good behavior scattered across imperfect trajectories, methods with a value function are the ones that can assemble it.

## Evaluating without running the policy

There is one more obstacle, and it is easy to overlook: in a truly offline setting you cannot measure how good your learned policy is. Online RL evaluates by running the policy. Supervised learning evaluates on a held-out set, which works because held-out examples carry the right answer for the question being asked. A held-out set of logged transitions answers "what happened when the behavior policy acted", not "what would happen if my policy acted".

Estimating the second from the first is **off-policy evaluation**. The basic tool is importance weighting, developed for the one-step case as inverse propensity scoring in [Multi-armed bandits](./bandits). For sequences, each logged trajectory is reweighted by the product of the per-step ratios $\pi(a_t \mid s_t) / \pi_\beta(a_t \mid s_t)$. The estimate is unbiased, but the product is the problem: its variance grows exponentially with the horizon. If the behavior policy picks between two actions uniformly and the new policy picks one of them 90% of the time, each ratio is 1.8 or 0.2, and the variance of a 20-step weight is $1.64^{20} - 1$, about 20,000. It also requires knowing $\pi_\beta$, and it gives nothing at all for a deterministic policy that takes an action the log never took.

The alternatives bring back a familiar risk. Fitting a Q-function for the new policy on the dataset (fitted Q evaluation) is exposed to the same extrapolation error as offline training, and simulating in a learned model trusts the model outside its data. The learned Q-values of an offline algorithm are the worst choice of all, since inflated values are precisely the failure being checked for.

One consequence is that hyperparameters such as CQL's $\alpha$ or IQL's $\tau$ cannot be tuned honestly without some way to evaluate. Benchmark results usually tune them with online rollouts in a simulator, which a real offline application does not have. In deployment, offline RL is typically followed by a small, careful online test.

## The language-model connections

The vocabulary of this chapter maps onto how language models are built.

**Pretraining and SFT are behavior cloning**, as shown above. The inheritance is complete: the ceiling at the demonstrator's level, the absence of any signal about which unshown answers are worse, and exposure bias on long generations. Those are the three gaps listed under [Why imitation is not enough](../llms/fine-tuning#why-imitation-is-not-enough). Distilling a large model into a small one is behavior cloning with a program as the expert, the setting where DAgger-style relabeling is affordable.

**Preference methods go beyond imitation.** RLHF fits a reward model to human comparisons and then optimizes it. Structurally that is the inverse-RL recipe: recover a reward that explains human judgments, then run RL on it. It carries the same weakness, a learned reward that is only trustworthy near its training data, and the KL penalty that [RL for language models](./rl-for-llms#why-the-kl-penalty-is-not-optional) insists on is a policy constraint in the sense of this chapter. It keeps the policy where the reward model's scores mean something.

**DPO is the offline case.** It learns from a fixed set of preference pairs and never samples from the policy during training. As [RL for language models](./rl-for-llms#dpo-the-rl-free-alternative) notes, that is its convenience and its limit: like any offline method, it cannot learn about behavior its dataset does not cover.

**Logged conversations are an offline RL dataset.** A deployed model produces a log of prompts, responses and feedback signals such as ratings, edits or whether the user's task succeeded. The deployed model is the behavior policy. Each option for using the log is one of this chapter's methods:

- Fine-tuning on all logged responses is behavior cloning of your own previous model. It teaches nothing new.
- Fine-tuning only on highly rated responses is **filtered behavior cloning**, a close relative of return conditioning. It moves toward the better end of what the old model already did, cannot stitch, and mistakes lucky outcomes for good decisions.
- Judging a candidate new model from the old model's logs is off-policy evaluation, with all the difficulty of the previous section. Responses the new model would give that the old one never gave have no feedback attached.

## Common traps

- **Judging a cloned policy by held-out accuracy.** That measures error on the expert's states. Performance depends on error on the learner's states, which only a rollout reveals.
- **Fixing compounding errors with more demonstrations.** More expert data mostly adds more examples of the expert not making mistakes. What is missing is recovery data.
- **Thinking "off-policy" means "works offline".** Off-policy algorithms tolerate data from older versions of the policy while still collecting new data that corrects their errors. With collection switched off, the errors stay.
- **Trusting the Q-values of an offline agent as an estimate of its performance.** Overestimation is the characteristic failure, so high predicted value is not evidence.
- **Reading CQL's guarantee as pointwise.** The bound is on the policy's expected value under the learned Q, not on each state-action entry.
- **Expecting a return-conditioned model to deliver any return you type in.** It can reproduce return levels seen in training. It has no mechanism for combining pieces of different trajectories.
- **Treating feedback on logged responses as feedback on a new model's responses.** It covers only what the old model said.

## Explain it simply

Imagine learning to drive only by watching dashcam footage of excellent drivers. You would learn what to do when everything is going well, because that is all the footage shows. The first time you drift toward the kerb you are in a situation that never appeared on tape, so you guess, and a bad guess puts you somewhere even less familiar. Small slips snowball. That is behavior cloning and its weakness. The fix is an instructor in the passenger seat while **you** drive, telling you what they would do in the messes you get yourself into. That is DAgger, and it works as long as you can afford the instructor.

Offline RL is like planning a road trip using only other people's trip diaries, where each diary also records how each leg went. You may not test-drive anything. If you rate roads nobody took by guessing, you will convince yourself that some untried shortcut is wonderful, simply because out of many guesses the most optimistic one wins. So good methods stay humble about untried roads. What the diaries do allow is combining: one traveler had a great morning route and a terrible afternoon, another the reverse, and they both passed through the same town at noon. You can take the first one's morning and the second one's afternoon and have a better trip than either of them did.

## Practice questions

1. Explain precisely in what sense supervised fine-tuning of a language model is behavior cloning. What are the states, the actions and the expert, and what role does teacher forcing play?
2. A cloned policy has 1% error on held-out expert states. Why does this not imply about 1% excess cost per step when the policy is deployed?
3. State the Ross and Bagnell bound for behavior cloning and give the argument for the $T^2$. Under what condition does the cost go back to linear in $T$?
4. Describe one round of DAgger. Which policy chooses the states, and which chooses the labels? Why is the dataset aggregated instead of replaced?
5. Why is the reward recovered by inverse RL not unique? Give two different rewards that explain the same expert.
6. The Q-learning update is off-policy. Why does running it on a fixed dataset still fail, and what does the max operator have to do with it?
7. Compute the 0.8-expectile of the numbers 0 and 10. What does IQL use an expectile for, and what does $\tau$ control?
8. What do the two terms of the CQL regularizer do, and what quantity does the resulting Q-function lower-bound?
9. A dataset has trajectory A with rewards (8, 0) and trajectory B with rewards (1, 6). Both pass through the same state after the first step. What is the best return in the data, what return can stitching achieve, and which of behavior cloning, a return-conditioned policy and offline Q-learning can find it?
10. Your team has a year of chat logs with thumbs-up and thumbs-down ratings from a deployed model. Describe fine-tuning on the thumbs-up responses in this chapter's terms, and name two things it cannot do.

::: details Answers
1. The state is the prompt plus the response tokens so far, the action is the next token, and the expert is the human who wrote the response. A demonstration of $m$ tokens gives $m$ state-action pairs, and the log-likelihood of the expert action in each is the per-token cross-entropy that SFT minimizes. Teacher forcing feeds the true prefix at every position, which means every training state is one the expert visited: exactly the behavior cloning setup, including its blind spot.
2. The 1% is measured on the expert's state distribution. Once deployed, the policy's own actions determine its states. After an error it can be in states absent from the training data, where its error rate is much higher, and errors there lead further away. The deployed error rate is not 1%, and the cost of one error can last many steps.
3. If the policy errs with probability $\epsilon$ on the expert's state distribution and per-step cost is at most 1, then $J(\hat\pi) \le J(\pi^*) + T^2\epsilon$. A first mistake occurs at each step with probability at most $\epsilon$, and afterward the learner may pay cost 1 for all remaining steps, so the total is about $\sum_t \epsilon (T - t) \approx \epsilon T^2 / 2$. If the learner recovers from each mistake within a bounded number of steps, each mistake costs a constant and the total is linear.
4. Run the current learner, record the states it visits, ask the expert for its action in each, add those pairs to the dataset and retrain on the whole dataset. The learner chooses the states and the expert chooses all labels. Aggregating keeps the policy accurate on states reached by earlier policies as well as the current one. Training on the latest round alone could forget those and oscillate.
5. Many rewards have the same optimal policy. The all-zero reward makes every policy optimal, so it is consistent with any expert. Any positive multiple of a valid reward is also valid, as is a valid reward plus a potential-based shaping term.
6. Off-policy means the update can use transitions chosen by another policy. It does not make the targets safe. The target takes a max over all actions at the next state, including actions the dataset never took there, whose Q-values are unconstrained extrapolations. The max preferentially selects the ones that are too high, bootstrapping copies that error into earlier states, and with no new data the error is never corrected.
7. Solve $0.8\,(10 - m) = 0.2\,(m - 0)$: $8 = m$, so the expectile is 8. IQL fits $V(s)$ as a high expectile of $Q(s, a)$ over the actions in the dataset, as a stand-in for the max that never evaluates an unseen action. $\tau = 0.5$ gives the mean (evaluating the behavior policy), and $\tau$ near 1 approaches the best action in the data.
8. The log-sum-exp term lowers Q-values across all actions in each state, most strongly the largest. The dataset term raises the Q-values of actions that were actually taken. Unseen actions are only pushed down. The paper shows that the expected value of a policy under the learned Q-function lower-bounds its true value.
9. The best return in the data is 8 (trajectory A, against 7 for B). Stitching takes A's first step and B's second: $8 + 6 = 14$. Offline Q-learning can find it, because the backup at the shared state learns that B's second action is worth 6 and passes that to A's first action. Behavior cloning reproduces the mix. A return-conditioned policy never saw a return-to-go of 14 at the start, so it has no example to follow.
10. It is filtered behavior cloning on data from the old model as the behavior policy, a close relative of return-conditioned learning. It cannot exceed the best of what the old model already produced or stitch good parts of different conversations, it cannot tell a good response from one that was rated well by luck, and it gives no information about responses the old model never produced. It also provides no way to evaluate the new model, since the ratings belong to the old model's outputs.
:::

## Further reading

- Ross and Bagnell, "Efficient Reductions for Imitation Learning" (AISTATS 2010), the quadratic bound for behavior cloning. Free: https://proceedings.mlr.press/v9/ross10a.html
- Ross, Gordon and Bagnell, "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning" (AISTATS 2011), the DAgger paper. Free: https://proceedings.mlr.press/v15/ross11a.html
- Ng and Russell, "Algorithms for Inverse Reinforcement Learning" (ICML 2000), including the degeneracy of the problem. Free: https://aima.eecs.berkeley.edu/~russell/papers/ml00-irl.pdf
- Ho and Ermon, "Generative Adversarial Imitation Learning" (NeurIPS 2016). Free on arXiv: https://arxiv.org/pdf/1606.03476
- Levine, Kumar, Tucker and Fu, "Offline Reinforcement Learning: Tutorial, Review, and Perspectives on Open Problems" (2020), the standard survey. Free on arXiv: https://arxiv.org/pdf/2005.01643
- Fujimoto, Meger and Precup, "Off-Policy Deep Reinforcement Learning without Exploration" (ICML 2019), extrapolation error and BCQ. Free: https://proceedings.mlr.press/v97/fujimoto19a.html
- Fujimoto and Gu, "A Minimalist Approach to Offline Reinforcement Learning" (NeurIPS 2021), TD3+BC. Free on arXiv: https://arxiv.org/abs/2106.06860
- Kumar, Zhou, Tucker and Levine, "Conservative Q-Learning for Offline Reinforcement Learning" (NeurIPS 2020). Free on arXiv: https://arxiv.org/abs/2006.04779
- Kostrikov, Nair and Levine, "Offline Reinforcement Learning with Implicit Q-Learning" (2021). Free on arXiv: https://arxiv.org/abs/2110.06169
- Chen et al., "Decision Transformer: Reinforcement Learning via Sequence Modeling" (NeurIPS 2021). Free on arXiv: https://arxiv.org/pdf/2106.01345
- Schmidhuber, "Reinforcement Learning Upside Down: Don't Predict Rewards, Just Map Them to Actions" (2019). Free on arXiv: https://arxiv.org/abs/1912.02875v1
- Bengio, Vinyals, Jaitly and Shazeer, "Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks" (NeurIPS 2015), on exposure bias. Free on arXiv: https://arxiv.org/abs/1506.03099
