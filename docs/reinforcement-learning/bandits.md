---
title: "Multi-armed bandits"
description: "Explore versus exploit from the ground up: regret, epsilon-greedy, UCB1, Thompson sampling, the Lai-Robbins bound, LinUCB and off-policy evaluation."
---

# Multi-armed bandits

A **multi-armed bandit** is the simplest problem in which a learner must act to find out what is good: there are $k$ options with unknown average payoffs, you may try one per round, and you only see the payoff of the one you tried. The whole subject is about one tension. Trying options teaches you about them (**exploration**), and choosing the option that looks best earns the most right now (**exploitation**).

## Where this fits

This is the first chapter on reinforcement learning, and it deliberately leaves out most of what makes reinforcement learning hard. There are no states, no delayed consequences and no planning. What remains is the one feature that separates learning by doing from [supervised learning](../ml/supervised-learning): the feedback is **evaluative**. A reward tells you how good your choice was. It does not tell you what the best choice would have been, and you get no information at all about the options you did not pick.

That single feature already forces a new kind of algorithm, and the ideas built here are reused everywhere later:

- [Markov decision processes](./mdps) add states and long-term consequences. A bandit is the special case with exactly one state.
- [Temporal-difference learning and Q-learning](./td-and-q-learning#exploration) uses epsilon-greedy and upper confidence bounds, both introduced here, to keep an agent exploring.
- [Model-based RL and search](./model-based-and-search) runs a bandit algorithm at every node of a search tree.
- [Imitation learning and offline RL](./imitation-and-offline-rl) extends the off-policy evaluation at the end of this chapter to full sequential problems.

The mathematics is expectation, variance and independence from [Probability](../math/probability), confidence intervals from [Statistics](../math/statistics), and, for one algorithm, the Beta posterior from [Bayesian inference, Markov chains and MCMC](../math/bayesian-inference).

## The problem

The name comes from slot machines, once called one-armed bandits. Picture a row of $k$ machines. Machine $a$ pays out according to some fixed probability distribution with mean $\mu_a$, and you do not know any of the means. In each round $t = 1, 2, \dots, T$:

1. You choose an arm $A_t \in \{1, \dots, k\}$.
2. You receive a reward $R_t$ drawn from that arm's distribution, independently of everything before.
3. You see nothing about the other arms.

The goal is to make the total reward $\sum_t R_t$ as large as possible. If you knew the means, you would pull the arm with the largest one, $\mu^* = \max_a \mu_a$, every round. You do not, so you have to estimate them from the pulls you make, and every pull spent on estimating an arm that turns out to be bad is reward lost.

Replace "machine" with "headline shown to a visitor", "price offered", "treatment given to a patient" or "prompt template used", and "payout" with "click", "purchase", "recovery" or "thumbs up", and the same structure appears. This chapter uses one running instance: five arms that pay 1 with probabilities 0.10, 0.25, 0.40, 0.45 and 0.60, and 0 otherwise. The best arm is the last one. The hardest part is telling it apart from the 0.45 arm.

The simulator below runs many independent copies of the experiment at once, one per row, so that averages are stable. A **policy** is a function that looks at the round number and, for each arm, the number of pulls `n` and the total reward `s`, and returns the arm to pull.

```python
import numpy as np

MEANS = np.array([0.10, 0.25, 0.40, 0.45, 0.60])
GAPS = MEANS.max() - MEANS                  # how much worse each arm is than the best
HORIZON, RUNS = 10_000, 100


def run_bandit(policy, means=MEANS, horizon=HORIZON, runs=RUNS, seed=0):
    """Play `runs` independent Bernoulli bandits for `horizon` rounds each.

    Returns the average cumulative regret after every round, and the final
    pull counts (one row per run, one column per arm).
    """
    rng = np.random.default_rng(seed)
    k = len(means)
    n = np.zeros((runs, k))                 # pulls of each arm so far
    s = np.zeros((runs, k))                 # total reward from each arm so far
    rows = np.arange(runs)
    gaps = means.max() - means
    curve, total = np.zeros(horizon), 0.0
    for t in range(1, horizon + 1):
        arms = policy(t, n, s, rng)         # one arm per run
        rewards = (rng.random(runs) < means[arms]).astype(float)
        n[rows, arms] += 1
        s[rows, arms] += rewards
        total += gaps[arms].mean()
        curve[t - 1] = total
    return curve, n


def uniform_policy(t, n, s, rng):
    """Ignore everything and pull a uniformly random arm."""
    return rng.integers(n.shape[1], size=n.shape[0])
```

Each round costs $O(k)$ work per run and the state is two numbers per arm, so a bandit algorithm of this kind uses $O(k)$ memory and $O(kT)$ time in total.

### Bandits versus A/B tests

An [A/B test](../math/statistics#a-b-testing) faces the same unknown means and handles them differently. It fixes the allocation in advance (say, half the users to each variant), waits until a planned sample size is reached, and then makes one decision with a controlled error rate. During the test, half of the traffic goes to the worse variant no matter how obvious the difference becomes.

A bandit algorithm shifts traffic toward the better arm while the experiment is still running. The two approaches optimize different things:

| | A/B test | Bandit |
|---|---|---|
| Allocation | fixed in advance | adapts to the data |
| Optimizes | a clean final decision | reward earned during the experiment |
| Output | an estimate with an error rate | a stream of choices |
| Cost of a bad arm | paid for the whole test | shrinks as evidence grows |

Neither dominates. If the point is to learn a number you will act on for years (is the new checkout page better, and by how much), the A/B test's balanced sample and simple statistics are worth the cost. If the choices are short-lived or there are many of them (which of 40 headlines to show today), the decision is the experiment, and wasting half of the traffic is the larger cost. Adaptive allocation also has a statistical price: the arms end up with very unequal sample sizes, and the plain sample mean of an adaptively sampled arm is biased, so the usual test formulas do not apply directly. The [Bayesian A/B testing](../math/bayesian-inference#bayesian-a-b-testing) section of the Bayesian chapter sits between the two views.

## Regret

Total reward is an awkward yardstick because it depends on how generous the arms happen to be. **Regret** measures the same thing relative to the best you could have done. It is the expected reward lost by not pulling the best arm in every round:

$$
\operatorname{Regret}(T) = T\mu^* - \mathbb{E}\Big[\sum_{t=1}^{T} \mu_{A_t}\Big]
$$

Maximizing reward and minimizing regret are the same goal. Regret is just easier to reason about, because of a decomposition. Define the **gap** of arm $a$ as $\Delta_a = \mu^* - \mu_a$, and let $N_a(T)$ be the number of times arm $a$ is pulled in $T$ rounds. Each pull of arm $a$ costs exactly $\Delta_a$ in expectation, so grouping the rounds by which arm was pulled gives

$$
\operatorname{Regret}(T) = \sum_{a} \Delta_a \, \mathbb{E}[N_a(T)]
$$

Regret is the sum over arms of gap times expected pulls. This turns every question about regret into a counting question: **how many times does the algorithm pull each suboptimal arm?** In the running example the gaps are 0.50, 0.35, 0.20, 0.15 and 0. A policy that pulls arms uniformly at random pulls each one $T/5$ times, so its regret is $T \times (0.50 + 0.35 + 0.20 + 0.15)/5 = 0.24\,T$: 2,400 after 10,000 rounds.

```python
uniform_curve, uniform_pulls = run_bandit(uniform_policy)

# The gap decomposition: regret = sum over arms of gap * expected pulls.
assert np.isclose(uniform_curve[-1], (GAPS * uniform_pulls.mean(axis=0)).sum())
assert abs(uniform_curve[-1] - 0.24 * HORIZON) < 20
# Linear growth: the second half of the run costs as much as the first half.
assert abs((uniform_curve[-1] - uniform_curve[HORIZON // 2 - 1]) - 0.12 * HORIZON) < 20
```

### Linear, sublinear and logarithmic regret

The shape of the regret curve as $T$ grows says whether the algorithm learned anything.

- **Linear regret**, $\operatorname{Regret}(T) \approx cT$, means the algorithm loses a constant amount per round forever. Its average reward per round never approaches $\mu^*$. In the sense that matters, it never learned which arm is best, or it learned and kept ignoring the answer.
- **Sublinear regret**, $\operatorname{Regret}(T)/T \to 0$, means the average reward per round converges to the best arm's. All acceptable algorithms are sublinear.
- **Logarithmic regret**, $\operatorname{Regret}(T) \approx c \ln T$, means the losses nearly stop. Going from round 1,000 to round 1,000,000 multiplies the regret by 2, not by 1,000.

<figure>
<svg viewBox="0 0 360 210" width="360" role="img" aria-label="Sketch of cumulative regret against rounds. A straight line labeled linear rises steadily. A dashed line with a smaller slope starts below the logarithmic curve and crosses above it. A curve labeled logarithmic rises quickly at first and then flattens.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M50 20 V175 H345"/>
    <path d="M50 175 L330 40"/>
    <path d="M50 175 C70 130 110 118 170 110 S290 100 330 97"/>
    <path d="M50 175 L330 75" stroke-dasharray="5 4" opacity="0.6"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="197" y="200" text-anchor="middle">rounds T</text>
    <text x="56" y="30">cumulative regret</text>
    <text x="240" y="72" text-anchor="end">linear: never learns</text>
    <text x="340" y="165" text-anchor="end">dashed: smaller slope, still linear</text>
    <text x="340" y="117" text-anchor="end">logarithmic</text>
  </g>
</svg>
<figcaption>Cumulative regret over time. A straight line of any slope means a fixed loss per round forever. A logarithmic curve flattens: mistakes become rarer and rarer. A lower straight line starts out ahead of the logarithmic curve and always ends up behind it.</figcaption>
</figure>

### The best possible: the Lai-Robbins lower bound

Can regret be driven to a constant, so that after some point the algorithm never errs again? No. Lai and Robbins proved in 1985 that logarithmic growth is unavoidable for any algorithm that is good across the board. In the form relevant to the running example (arms with Bernoulli rewards), their result says that any **consistent** algorithm satisfies

$$
\liminf_{T \to \infty} \frac{\operatorname{Regret}(T)}{\ln T} \;\ge\; \sum_{a:\,\Delta_a > 0} \frac{\Delta_a}{\operatorname{KL}(\mu_a, \mu^*)}
$$

where $\operatorname{KL}(p, q) = p \ln\frac{p}{q} + (1-p) \ln\frac{1-p}{1-q}$ is the [KL divergence](../math/information-theory) between two coins with heads probabilities $p$ and $q$. The original theorem covers more general one-parameter reward families under regularity conditions, with the KL divergence between the arm's distribution and the best arm's.

"Consistent" (also called uniformly good) is the condition that rules out cheating. It requires the regret to grow more slowly than any power $T^\alpha$, $\alpha > 0$, on **every** bandit instance in the family. Without it the bound would be false: the algorithm "always pull arm 5" has zero regret on the running example, but linear regret on any instance where arm 5 is not the best.

The meaning is clearest per arm. The bound is equivalent to saying that each suboptimal arm must be pulled at least about

$$
\frac{\ln T}{\operatorname{KL}(\mu_a, \mu^*)}
$$

times. Here is why something like that must be true. Suppose arm $a$ truly has mean 0.45 and the best arm has 0.60. There is another possible world, identical except that arm $a$ has mean slightly above 0.60 and is therefore the best. A consistent algorithm must do well in both worlds, so it must be able to tell them apart, and the only way to tell them apart is to pull arm $a$. The KL divergence measures how fast samples from a 0.45 coin rule out a 0.60 coin: after $n$ pulls, the evidence against the alternative world is about $n \cdot \operatorname{KL}$, and the chance of still being fooled is about $e^{-n \operatorname{KL}}$. Being fooled costs up to $T$ rounds of linear regret, so the algorithm needs $e^{-n \operatorname{KL}} \lesssim 1/T$, which is $n \gtrsim \ln T / \operatorname{KL}$. Similar arms have a small KL divergence and need many pulls, but each such pull costs little. The two effects combine into the ratio $\Delta_a / \operatorname{KL}$.

```python
def bernoulli_kl(p, q):
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


LAI_ROBBINS = sum(g / bernoulli_kl(m, MEANS.max()) for m, g in zip(MEANS, GAPS) if g > 0)

assert abs(bernoulli_kl(0.45, 0.60) - 0.0460) < 1e-3
assert abs(LAI_ROBBINS - 8.04) < 0.01
# The 0.45 arm alone accounts for a large share: it must be pulled about ln(T) / 0.046 times.
assert abs(np.log(HORIZON) / bernoulli_kl(0.45, 0.60) - 200) < 2
# Pinsker's inequality, KL >= 2 * gap^2, turns the bound into the simpler form gap / KL <= 1 / (2 * gap).
assert all(bernoulli_kl(m, 0.6) >= 2 * g * g for m, g in zip(MEANS[:-1], GAPS[:-1]))
```

For the running example the constant is about 8.0, so no consistent algorithm can have regret growing more slowly than about $8 \ln T$ in the long run. The bound is asymptotic. It describes the eventual slope of the regret curve against $\ln T$, not a floor at every finite $T$, and a good algorithm's regret at $T = 10{,}000$ can sit below $8 \ln T \approx 74$.

One more fact puts "logarithmic" in perspective. The constant blows up as gaps shrink, so for a fixed horizon the hardest instances are those whose gaps are around $\sqrt{k/T}$: too small to detect reliably in $T$ rounds, large enough to hurt. On such instances every algorithm suffers regret of order $\sqrt{kT}$. Logarithmic regret is the instance-dependent rate (for a fixed bandit, as $T$ grows), and $\sqrt{kT}$ is the worst-case rate (for a fixed $T$, over all bandits).

## Greedy and why it gets stuck

The obvious algorithm estimates each arm by its sample mean

$$
\hat{\mu}_a = \frac{\text{total reward from arm } a}{N_a}
$$

and always pulls the arm with the highest estimate, after trying each arm once. This is the **greedy** policy. It never explores on purpose.

The failure is easy to see in the running example. The best arm pays 0 on its first pull with probability 0.40. Its estimate is then exactly 0. As soon as any other arm has paid 1 even once, that arm's estimate is positive forever, the best arm is never the argmax again, it is never pulled again, and its wrong estimate is never corrected. So greedy locks onto a suboptimal arm with probability at least 0.4, and in those runs it loses at least 0.15 per round for the rest of time. The general principle: **an estimate can only be corrected by pulling the arm, and greedy only pulls arms whose estimates are already high.** Low estimates of good arms are self-perpetuating.

```python
def sample_means(n, s):
    return np.where(n > 0, s / np.maximum(n, 1), 0.0)


def greedy_policy(t, n, s, rng):
    runs, k = n.shape
    if t <= k:                              # pull each arm once to start
        return np.full(runs, t - 1)
    return sample_means(n, s).argmax(axis=1)


greedy_curve, greedy_pulls = run_bandit(greedy_policy)
greedy_stuck = (greedy_pulls.argmax(axis=1) != MEANS.argmax()).mean()

assert greedy_stuck >= 0.35                 # a large fraction of runs never find the best arm
assert greedy_curve[-1] > 0.3 * uniform_curve[-1]
# Linear regret: the second half of the run costs about as much as the first.
assert greedy_curve[-1] - greedy_curve[HORIZON // 2 - 1] > 0.8 * greedy_curve[HORIZON // 2 - 1]
```

In this run about half of the 100 copies end up committed to a wrong arm, and the average regret is around 1,340 after 10,000 rounds, more than half as bad as choosing at random.

## Epsilon-greedy

The smallest repair is to force some exploration. **Epsilon-greedy** flips a biased coin each round: with probability $\varepsilon$ it pulls a uniformly random arm, and otherwise it pulls the greedy one.

Every arm now gets pulled infinitely often, so every estimate converges to the truth and the greedy choice eventually becomes the best arm. That fixes the lock-in. But with a constant $\varepsilon$ the regret is still linear, and the decomposition shows why. A fraction $\varepsilon$ of all rounds is spent on a uniformly random arm, forever, so

$$
\operatorname{Regret}(T) \;\ge\; \varepsilon\, T \cdot \frac{1}{k}\sum_a \Delta_a
$$

With $\varepsilon = 0.1$ and the average gap of 0.24, that is $0.024\,T$: 240 lost in 10,000 rounds purely to exploration, however much the algorithm has learned. The slope is ten times smaller than uniform play, but it is a slope. Epsilon-greedy also explores **blindly**: it tries the hopeless 0.10 arm exactly as often as the plausible 0.45 arm.

### Decaying epsilon

If exploration is needed less as estimates sharpen, let $\varepsilon$ shrink. With $\varepsilon_t = \min(1, c\,k/t)$, the expected number of exploratory pulls up to round $T$ is about $\sum_t c\,k/t \approx c\,k \ln T$, which is logarithmic. Auer, Cesa-Bianchi and Fischer showed that a schedule of this $1/t$ form gives logarithmic regret, provided the constant is chosen large enough relative to the smallest gap. That proviso is the catch: the right $c$ depends on a quantity you do not know. Too small, and the algorithm stops exploring before it has separated the top arms, which brings back greedy's lock-in. Too large, and it wastes pulls for a long time.

### Optimistic initialization

A different trick gets exploration out of the greedy rule itself: start every estimate unrealistically high. Rewards here are at most 1, so pretend each arm has already been pulled a few times and paid 1 every time. The greedy choice is then whichever arm has disappointed least so far. Every arm gets tried until real data wash out its phantom successes, and bad arms are washed out quickly.

This often works well early and needs no randomness. Its weakness is that the exploration happens once, at the start, with a fixed budget. If the best arm has an unlucky early streak, nothing ever brings the algorithm back to it, so the regret is still linear in the worst case, just with a small probability attached to the bad event.

```python
def make_epsilon_greedy(epsilon=None, c=None):
    """Constant epsilon, or the decaying schedule min(1, c * k / t)."""
    def policy(t, n, s, rng):
        runs, k = n.shape
        if t <= k:
            return np.full(runs, t - 1)
        eps = epsilon if c is None else min(1.0, c * k / t)
        explore = rng.random(runs) < eps
        return np.where(explore, rng.integers(k, size=runs), sample_means(n, s).argmax(axis=1))
    return policy


def optimistic_greedy_policy(t, n, s, rng, phantom=3):
    """Greedy, but every arm starts with `phantom` imaginary pulls that paid 1."""
    return ((s + phantom) / (n + phantom)).argmax(axis=1)


eps_curve, eps_pulls = run_bandit(make_epsilon_greedy(epsilon=0.1))
decay_curve, decay_pulls = run_bandit(make_epsilon_greedy(c=20))
optimistic_curve, optimistic_pulls = run_bandit(optimistic_greedy_policy)

half = HORIZON // 2
# Constant epsilon: no run is stuck, but the regret keeps growing at about 0.024 per round.
assert (eps_pulls.argmax(axis=1) == MEANS.argmax()).all()
assert abs((eps_curve[-1] - eps_curve[half - 1]) - 0.1 * GAPS.mean() * half) < 15
# Decaying epsilon: the second half of the run adds far less than the first half did.
assert decay_curve[-1] - decay_curve[half - 1] < 0.25 * decay_curve[half - 1]
assert decay_curve[-1] < eps_curve[-1] < greedy_curve[-1]
# Optimistic start: low average regret, but a few runs are stuck on the wrong arm for good.
optimistic_stuck = (optimistic_pulls.argmax(axis=1) != MEANS.argmax()).mean()
assert optimistic_curve[-1] < eps_curve[-1] and 0 < optimistic_stuck < 0.15
```

In this run, constant epsilon-greedy ends near 270 and is still climbing by 120 every 5,000 rounds. The decaying schedule ends near 140 with a curve that has almost flattened, but $c = 20$ was chosen with knowledge of the gaps. The optimistic start has the lowest average of the three (about 70), and that average hides a few copies out of 100 that will lose 0.15 per round forever.

All three variants share one flaw. Their exploration does not depend on what has been learned about each arm. The next two algorithms explore in a **directed** way: they spend pulls where the uncertainty is.

## UCB1: optimism in the face of uncertainty

### The idea

For each arm, compute not just an estimate but an interval of means that are still plausible given the data. Then act as if every arm were as good as the top of its interval, and pull the arm whose top is highest. This rule is called **optimism in the face of uncertainty**, and the index it maximizes is an **upper confidence bound (UCB)**.

Optimism works because both ways of having a high upper bound are reasons to pull an arm:

- The estimate is high. Then the arm is probably good, and pulling it is exploitation.
- The interval is wide. Then the arm has been pulled rarely and might be good, and pulling it is exploration that narrows the interval.

If the optimistic guess is wrong, the pull itself supplies the data that corrects it. The opposite mistake, pessimism about a good arm, is the one that can never be corrected, and optimism rules it out.

### Deriving the bonus from Hoeffding's inequality

How wide should the interval be? [Chebyshev's inequality](../math/probability#two-useful-inequalities) bounds tail probabilities using the variance, but its $1/k^2$ decay is too weak here. For bounded variables there is a much sharper tool. **Hoeffding's inequality** says that if $X_1, \dots, X_n$ are independent with values in $[0, 1]$ and common mean $\mu$, then the sample mean $\hat{\mu}$ satisfies

$$
P(\hat{\mu} \le \mu - \epsilon) \;\le\; e^{-2n\epsilon^2}
$$

and the same bound holds for the other tail. The probability that an average of $n$ bounded samples is off by $\epsilon$ falls exponentially in $n\epsilon^2$.

Turn this around. Pick a small failure probability $\delta$ and solve $e^{-2n\epsilon^2} = \delta$ for $\epsilon$:

$$
\epsilon = \sqrt{\frac{\ln(1/\delta)}{2n}}
$$

So with probability at least $1 - \delta$, the true mean is below $\hat{\mu} + \sqrt{\ln(1/\delta)/(2n)}$. That is an upper confidence bound. The remaining choice is $\delta$. A fixed $\delta$ would mean a fixed chance per round of underestimating the best arm, and those chances would add up to linear regret. The failure probability must shrink over time. UCB1 uses $\delta = t^{-4}$ at round $t$, which gives $\ln(1/\delta) = 4 \ln t$ and therefore

$$
\operatorname{UCB}_a(t) = \hat{\mu}_a + \sqrt{\frac{2 \ln t}{N_a}}
$$

The algorithm, due to Auer, Cesa-Bianchi and Fischer (2002): pull each arm once, then in every round pull the arm with the largest $\operatorname{UCB}_a(t)$.

The bonus has exactly the behavior the idea calls for. It shrinks like $1/\sqrt{N_a}$ as an arm is pulled. It grows, slowly, like $\sqrt{\ln t}$ while an arm is ignored, so no arm is abandoned forever: an arm that has been left alone long enough will eventually have the highest index again. The constant 2 comes from the choice $\delta = t^{-4}$ and rewards in $[0, 1]$. Rewards with a different range, or noise with a different scale, need the bonus scaled to match, which is why the form $c\sqrt{\ln t / N_a}$ with a tunable $c$ is common in practice, as in the [Q-learning chapter](./td-and-q-learning#exploration).

```python
def test_hoeffding_bound_holds():
    rng = np.random.default_rng(1)
    n, eps, mu = 50, 0.15, 0.6
    sample_avgs = (rng.random((200_000, n)) < mu).mean(axis=1)
    observed = (sample_avgs <= mu - eps).mean()
    bound = np.exp(-2 * n * eps ** 2)
    assert observed <= bound                # about 0.016 observed against a bound of 0.105
    assert abs(bound - 0.105) < 1e-3
    # Inverting the bound at delta = t^-4 gives the UCB1 bonus.
    t, pulls = 100, 10
    delta = t ** -4.0
    assert np.isclose(np.sqrt(np.log(1 / delta) / (2 * pulls)), np.sqrt(2 * np.log(t) / pulls))
```

The inequality itself is proved in [Probability](../math/probability#concentration-markov-chebyshev-and-hoeffding).

### A worked step

It is round $t = 100$ and there are three arms:

| Arm | Pulls | Sample mean | Bonus $\sqrt{2 \ln 100 / N}$ | UCB |
|---|---|---|---|---|
| A | 60 | 0.55 | 0.392 | 0.942 |
| B | 30 | 0.50 | 0.554 | 1.054 |
| C | 10 | 0.40 | 0.960 | 1.360 |

With $\ln 100 = 4.605$, the numerator $2 \ln t$ is 9.21, and the bonuses are $\sqrt{9.21/60}$, $\sqrt{9.21/30}$ and $\sqrt{9.21/10}$. Greedy would pull A. UCB1 pulls C, the arm with the lowest estimate, because ten pulls are not enough to rule out that C is the best. Suppose C is pulled 30 more times over the following rounds and its mean stays at 0.40. At $t = 130$ its bonus is $\sqrt{2 \ln 130 / 40} = 0.493$ and its index is 0.893, now below A's ($0.55 + \sqrt{2 \ln 130/60} = 0.953$). C has been examined enough for now, and attention moves back to the others.

<figure>
<svg viewBox="0 0 360 215" width="360" role="img" aria-label="Three arms shown as vertical confidence intervals. Arm A has 60 pulls, a mean of 0.55 and a short interval. Arm B has 30 pulls and a medium interval. Arm C has 10 pulls, the lowest mean of 0.40 and the tallest interval, so its upper bound is highest and it is pulled next.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M50 14 V180 H345"/>
    <path d="M46 123 H50 M46 66 H50"/>
    <path d="M110 162 V72 M100 72 H120 M100 162 H120"/>
    <path d="M200 180 V60 M190 60 H210"/>
    <path d="M290 180 V25 M280 25 H300"/>
    <path d="M50 66 H345" stroke-dasharray="3 4" opacity="0.4"/>
  </g>
  <g fill="currentColor">
    <circle cx="110" cy="117" r="4"/>
    <circle cx="200" cy="123" r="4"/>
    <circle cx="290" cy="134" r="4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="110" y="198">A: 60 pulls</text>
    <text x="200" y="198">B: 30 pulls</text>
    <text x="290" y="198">C: 10 pulls</text>
    <text x="40" y="184" text-anchor="end">0</text>
    <text x="40" y="127" text-anchor="end">0.5</text>
    <text x="40" y="70" text-anchor="end">1.0</text>
    <text x="110" y="64">0.94</text>
    <text x="200" y="52">1.05</text>
    <text x="232" y="24" text-anchor="middle">1.36: pull C</text>
  </g>
</svg>
<figcaption>The worked step at round 100. Dots are sample means and bars run from the lower to the upper confidence bound (cut off at 0). Arm C has the lowest mean and the fewest pulls, so its interval is the widest and its upper bound the highest. Bounds above 1 are harmless: only their order matters.</figcaption>
</figure>

```python
def ucb1_index(mean, pulls, t):
    return mean + np.sqrt(2 * np.log(t) / pulls)


step_means, step_pulls = np.array([0.55, 0.50, 0.40]), np.array([60, 30, 10])
step_index = ucb1_index(step_means, step_pulls, t=100)
assert np.allclose(step_index, [0.942, 1.054, 1.360], atol=1e-3)
assert step_index.argmax() == 2 and step_means.argmax() == 0     # UCB1 picks C, greedy picks A
assert ucb1_index(0.40, 40, 130) < ucb1_index(0.55, 60, 130)     # after 30 more pulls of C


def ucb1_policy(t, n, s, rng):
    runs, k = n.shape
    if t <= k:
        return np.full(runs, t - 1)
    return (s / n + np.sqrt(2 * np.log(t) / n)).argmax(axis=1)
```

### Why the regret is logarithmic

By the decomposition, it is enough to bound how often a suboptimal arm $a$ is pulled. Assume for the moment that all the confidence bounds are valid, meaning each true mean lies within the bonus of its estimate. UCB1 pulls arm $a$ at round $t$ only if its index is at least the best arm's. Chain three facts together:

$$
\mu^* \;\le\; \operatorname{UCB}_*(t) \;\le\; \operatorname{UCB}_a(t) = \hat{\mu}_a + \sqrt{\frac{2 \ln t}{N_a}} \;\le\; \mu_a + 2\sqrt{\frac{2 \ln t}{N_a}}
$$

The first inequality is validity of the best arm's upper bound, the second is the fact that $a$ was chosen, and the third is validity of arm $a$'s lower bound ($\hat{\mu}_a$ is at most one bonus above $\mu_a$). Comparing the two ends, $\Delta_a = \mu^* - \mu_a \le 2\sqrt{2 \ln t / N_a}$, and solving for $N_a$:

$$
N_a \;\le\; \frac{8 \ln t}{\Delta_a^2}
$$

So once arm $a$ has been pulled more than $8 \ln T / \Delta_a^2$ times, it can only be pulled again when some confidence bound fails. The choice $\delta = t^{-4}$ makes those failures so rare that their total expected number over all rounds is a constant. Multiplying the pull count by the gap gives the theorem of Auer, Cesa-Bianchi and Fischer: for rewards in $[0, 1]$, after any number of rounds $T$,

$$
\operatorname{Regret}(T) \;\le\; \sum_{a:\,\Delta_a > 0} \frac{8 \ln T}{\Delta_a} + \Big(1 + \frac{\pi^2}{3}\Big) \sum_a \Delta_a
$$

Three things to notice. First, the bound holds at every finite $T$, with no tuning and no knowledge of the gaps. Second, each arm's cost scales as $1/\Delta_a$: nearly optimal arms are the expensive ones, because they take the longest to rule out. Third, compare with the lower bound. By Pinsker's inequality the Lai-Robbins term $\Delta_a / \operatorname{KL}$ is at most $1/(2\Delta_a)$, so UCB1 has the right dependence on $T$ and on the gaps but a constant that is too large, by a factor of at least 16 (the two sums are 132 and 8.04 in the running example). Refinements such as KL-UCB replace the Hoeffding interval with one built from the KL divergence and match the lower bound's constant.

## Thompson sampling

**Thompson sampling** reaches the same goal by a different route. It is Bayesian: keep a posterior distribution over each arm's mean, and in each round

1. draw one sample from each arm's posterior,
2. pull the arm whose sample is largest,
3. update that arm's posterior with the observed reward.

For rewards that are 0 or 1, the posterior is a Beta distribution and the update is a pair of counters. Starting from a uniform Beta(1, 1) prior, an arm with $S$ successes and $F$ failures has posterior $\operatorname{Beta}(1 + S,\, 1 + F)$. The derivation of that conjugate update, and a single-run implementation, are in the Bayesian chapter under [conjugate updating](../math/bayesian-inference#conjugate-updating) and [where this shows up in ML](../math/bayesian-inference#where-this-shows-up-in-ml). In the simulator's interface the whole algorithm is one line:

```python
def thompson_policy(t, n, s, rng):
    """Beta-Bernoulli Thompson sampling: n - s failures, s successes per arm."""
    return rng.beta(1 + s, 1 + n - s).argmax(axis=1)
```

### Probability matching

Why should sampling work? The chance that arm $a$'s sample is the largest is exactly the posterior probability that arm $a$ is the best arm. So Thompson sampling pulls each arm with the probability that it is optimal given everything seen so far. This is called **probability matching**.

That gives exploration in proportion to warranted doubt, with no parameter to set:

- An arm with few pulls has a wide posterior. Its samples are sometimes very high, so it is sometimes pulled, and each pull narrows the posterior.
- An arm with many pulls and a low mean has a narrow posterior far below the leader's. The chance that its sample wins is tiny and keeps falling, so it is all but abandoned, though never with probability exactly zero.
- Two arms with close means keep overlapping posteriors for a long time, so both keep getting pulled until the data separate them. That is where the pulls should go.

Compare with the worked UCB step. UCB1 deterministically pulls the arm with the highest upper bound. Thompson sampling is randomized: it would usually pull A, sometimes B, and occasionally C, in proportions that track how likely each is to be the best. Where epsilon-greedy spreads exploration evenly over all arms, Thompson sampling concentrates it on the arms that could still plausibly win.

### Regret

Thompson proposed the rule in 1933. It was long treated as a heuristic until analyses in 2012 settled the matter: Agrawal and Goyal proved logarithmic regret, and Kaufmann, Korda and Munos proved that for Bernoulli rewards its regret matches the Lai-Robbins lower bound asymptotically, constant included. So Thompson sampling is not just a convenient heuristic. On this problem it is as good as any algorithm can be in the long run.

Its practical advantages are separate from the theory. Randomization makes it robust to **delayed feedback**: if rewards arrive in batches, a deterministic rule like UCB1 pulls the same arm for the whole batch, while Thompson sampling keeps spreading its pulls. It extends to any model with a posterior you can sample from. Its cost is that it needs a model, and a badly wrong prior or likelihood (for instance, treating heavy-tailed revenue as Bernoulli) undermines the guarantee.

## The algorithms compared

Run everything on the same five arms for 10,000 rounds, averaged over 100 independent copies.

```python
ucb_curve, ucb_pulls = run_bandit(ucb1_policy)
thompson_curve, thompson_pulls = run_bandit(thompson_policy)

final = {
    "uniform": uniform_curve[-1], "greedy": greedy_curve[-1], "epsilon 0.1": eps_curve[-1],
    "ucb1": ucb_curve[-1], "thompson": thompson_curve[-1],
}
# The ordering that theory predicts at a long enough horizon.
assert final["thompson"] < final["ucb1"] < final["epsilon 0.1"] < final["greedy"] < final["uniform"]

# UCB1 respects its finite-time bound (which is loose) ...
ucb_bound = sum(8 * np.log(HORIZON) / g for g in GAPS if g > 0) + (1 + np.pi ** 2 / 3) * GAPS.sum()
assert ucb_curve[-1] < ucb_bound
# ... and both directed methods have flattening curves, unlike constant epsilon.
late_growth = lambda curve: curve[-1] - curve[half - 1]
assert late_growth(thompson_curve) < late_growth(ucb_curve) < 0.5 * late_growth(eps_curve)
# Directed exploration: pulls fall with the gap. Epsilon-greedy spreads them almost evenly.
ucb_mean_pulls = ucb_pulls.mean(axis=0)
assert ucb_mean_pulls[0] < ucb_mean_pulls[1] < ucb_mean_pulls[2] < ucb_mean_pulls[3]
assert ucb_mean_pulls[0] < 0.5 * eps_pulls.mean(axis=0)[0]
assert thompson_pulls.mean(axis=0)[-1] > 0.97 * HORIZON
```

| Policy | Regret at 5,000 | Regret at 10,000 | Shape |
|---|---|---|---|
| Uniform random | 1,200 | 2,400 | linear |
| Greedy | about 670 | about 1,340 | linear |
| Epsilon-greedy, 0.1 | about 145 | about 265 | linear, small slope |
| UCB1 | about 165 | about 205 | logarithmic |
| Thompson sampling | about 37 | about 42 | logarithmic |

A few honest readings of this table:

- At 5,000 rounds epsilon-greedy is still ahead of UCB1. UCB1's wide Hoeffding intervals make it explore heavily at first. Its curve then flattens while epsilon-greedy's keeps its slope, and the lines cross before 10,000. Whether "linear with a small slope" or "logarithmic with a big constant" is better depends on the horizon, which is the point of the earlier figure.
- UCB1's bound for this instance is about 1,220. The actual regret is six times smaller. Worst-case bounds are guides to shape, not predictions.
- Thompson sampling is well ahead, and its regret at this horizon is below $8.04 \ln T \approx 74$. That does not contradict the lower bound, which constrains the long-run slope and not the value at one finite $T$.
- UCB1 averages about 60 pulls of the worst arm and about 480 of the 0.45 arm. Epsilon-greedy pulls both roughly 200 to 300 times. Directed exploration spends its pulls where the question is still open.

## When the world changes

Everything so far assumed **stationary** arms: fixed distributions, independent draws. Real payoffs drift. A headline goes stale, a competitor changes prices, weekday users differ from weekend users. Two further settings relax the assumption in different ways.

### Non-stationary bandits

If the means change over time, old observations describe a world that no longer exists, and an estimate built from the whole history is the wrong one. The algorithms above fail in a specific way: the better they have learned, the less they look. After thousands of rounds, Thompson sampling's posterior for a poor arm is narrow and far below the leader's, so that arm is essentially never sampled. If it then becomes the best arm, nothing in the algorithm's data can reveal the change. UCB1 is somewhat better off, because its bonus on a neglected arm keeps growing, but only like $\sqrt{\ln t}$, and an arm with a long history has a sample mean pinned by thousands of stale rewards.

The remedy is to forget:

- **Sliding window.** Compute counts and means from the last $W$ rounds only. Arms not pulled within the window have no data, so they look uncertain again and are re-explored.
- **Discounting.** Multiply all counts and reward sums by a factor $\gamma < 1$ each round before adding the new observation. Recent rewards count fully, and a reward from $j$ rounds ago has weight $\gamma^j$. The effective memory is about $1/(1 - \gamma)$ rounds, the same arithmetic as the discount horizon in an MDP.

Both make every arm's effective sample size shrink while it is not pulled, so its uncertainty grows back and it gets re-tested at a steady rate. That is the price: a forgetting algorithm must keep exploring forever, so in a world that turns out to be stationary it has linear regret. The window or discount sets the trade between tracking speed and steady-state loss, and it should match how fast the world actually changes.

```python
def discounted_thompson_regret(discount, horizon=6000, seed=3):
    """Three arms; the worst arm becomes the best halfway through. discount=1 never forgets.

    Returns the regret before and after the change.
    """
    rng = np.random.default_rng(seed)
    before, after = np.array([0.7, 0.5, 0.3]), np.array([0.7, 0.5, 0.9])
    wins, losses = np.zeros(3), np.zeros(3)
    regret = [0.0, 0.0]
    for t in range(1, horizon + 1):
        phase = int(t > horizon // 2)
        means = after if phase else before
        arm = int(np.argmax(rng.beta(1 + wins, 1 + losses)))
        reward = float(rng.random() < means[arm])
        wins *= discount
        losses *= discount                  # forget a little of everything, every round
        wins[arm] += reward
        losses[arm] += 1 - reward
        regret[phase] += means.max() - means[arm]
    return regret


plain_before, plain_after = discounted_thompson_regret(1.0)
forget_before, forget_after = discounted_thompson_regret(0.998)      # memory of about 500 rounds
assert plain_before < forget_before         # forgetting costs something while nothing changes
assert plain_after > 0.9 * 0.2 * 3000       # without it, the change is never noticed
assert forget_after < 0.2 * plain_after
```

In this run, ordinary Thompson sampling loses about 16 in the first 3,000 rounds and then 600 in the next 3,000, which is the full 0.2 per round: it never pulls the improved arm enough to notice. The discounted version pays more while the world is stable (about 46) and recovers quickly after the change (about 48).

### Adversarial bandits and EXP3

A harsher model drops probability from the environment altogether. In the **adversarial** setting, an opponent fixes a table of rewards in $[0, 1]$ for every arm and every round, with no pattern guaranteed. There may be no "best arm" at each moment in any useful sense, so regret is measured against the **best single arm in hindsight**: the total reward of the best fixed arm minus the algorithm's.

Any deterministic algorithm fails here. An adversary who knows the algorithm can simulate it, see which arm it will pull next, and put a reward of 0 on that arm and 1 on all the others. The algorithm earns nothing, while some fixed arm earns at least $T(1 - 1/k)$. The only defense is to randomize, so that the adversary cannot predict the pull.

**EXP3** (exponential weights for exploration and exploitation, from Auer, Cesa-Bianchi, Freund and Schapire) keeps a weight per arm and samples arms in proportion to the weights, mixed with a little uniform exploration:

$$
p_a = (1 - \gamma)\frac{w_a}{\sum_b w_b} + \frac{\gamma}{k}
$$

After pulling arm $A$ and seeing reward $r$, it forms the estimate $\hat{r}_A = r / p_A$ for the pulled arm and 0 for all the others, and updates $w_A \leftarrow w_A \exp(\gamma \hat{r}_A / k)$. Dividing by the probability is the key step. An arm that is rarely pulled gets a large credit when it is pulled, and in expectation the estimate equals the true reward for every arm: $p_a \cdot (r_a / p_a) + (1 - p_a) \cdot 0 = r_a$. The same reweighting returns in the off-policy evaluation section. With $\gamma$ tuned to the horizon, EXP3's regret is of order $\sqrt{kT \ln k}$ against any reward table at all.

```python
def exp3(reward_table, gamma, seed=0):
    """Run EXP3 on a fixed table (rounds x arms). Returns its total reward. O(k) per round."""
    rng = np.random.default_rng(seed)
    horizon, k = reward_table.shape
    log_w, total = np.zeros(k), 0.0
    for t in range(horizon):
        w = np.exp(log_w - log_w.max())
        p = (1 - gamma) * w / w.sum() + gamma / k
        arm = rng.choice(k, p=p)
        reward = reward_table[t, arm]
        log_w[arm] += gamma * (reward / p[arm]) / k     # importance-weighted estimate
        total += reward
    return total


def adversarial_table_against_ucb(horizon, k):
    """Build the table that gives 0 to whatever deterministic UCB1 pulls and 1 to the rest."""
    n, s = np.zeros(k), np.zeros(k)
    table = np.ones((horizon, k))
    for t in range(1, horizon + 1):
        arm = t - 1 if t <= k else int(np.argmax(s / n + np.sqrt(2 * np.log(t) / n)))
        table[t - 1, arm] = 0.0
        n[arm] += 1                          # s never grows: UCB1 earns nothing at all
    return table


adv_table = adversarial_table_against_ucb(horizon=3000, k=4)
best_fixed_arm = adv_table.sum(axis=0).max()
exp3_gamma = np.sqrt(4 * np.log(4) / (2 * 3000))
exp3_total = exp3(adv_table, gamma=exp3_gamma)
assert best_fixed_arm >= 3000 * (1 - 1 / 4) - 1          # UCB1 earns 0: its regret is about 0.75 T
assert exp3_total > 0.7 * 3000                           # EXP3 cannot be predicted, so it cannot be starved
assert best_fixed_arm - exp3_total < 2 * np.sqrt(4 * 3000 * np.log(4))
```

The cost of this robustness is the rate: $\sqrt{T}$, not $\ln T$. On a benign stochastic problem EXP3 is much worse than UCB1 or Thompson sampling. Use the weakest assumptions that are actually true.

Two such learners playing each other reach equilibrium on average; see [Game theory](../math/game-theory#why-no-regret-learning-converges-in-zero-sum-games).

## Best-arm identification

Regret charges for every pull of a bad arm. Sometimes that is the wrong accounting. In a clinical trial phase, a hyperparameter search or an offline simulation, the pulls made during the experiment are free or have a fixed cost, and all that matters is the quality of the final recommendation. This is **pure exploration**, or **best-arm identification**: find the best arm with probability at least $1 - \delta$ using as few samples as possible (the fixed-confidence version), or with as high a probability as possible within a fixed budget (the fixed-budget version).

The two goals lead to different behavior. A regret minimizer pulls the apparent leader almost all the time, and samples the runner-up only logarithmically often, so its confidence about which of the top two is best grows slowly. A best-arm algorithm does the opposite: it splits its samples among the arms that are still contenders, because pulling a clear winner teaches nothing about whether it is really the winner. An algorithm that is optimal for one goal is provably poor for the other.

**Successive elimination** is the simplest fixed-confidence method. Keep a set of active arms. In each round pull every active arm once, compute a Hoeffding interval for each, and eliminate any arm whose upper bound is below the lower bound of some other arm. Stop when one arm is left.

```python
def successive_elimination(means, delta, rng):
    """Return (chosen arm, rounds used). Pulls every surviving arm once per round."""
    k = len(means)
    active = np.arange(k)
    sums, rounds = np.zeros(k), 0
    while len(active) > 1:
        rounds += 1
        sums[active] += rng.random(len(active)) < means[active]
        mean = sums[active] / rounds
        # Union bound over k arms and all rounds: failure probability at most delta in total.
        radius = np.sqrt(np.log(4 * k * rounds ** 2 / delta) / (2 * rounds))
        active = active[mean + radius >= (mean - radius).max()]
    return int(active[0]), rounds


def test_successive_elimination_finds_best_arm():
    rng = np.random.default_rng(5)
    results = [successive_elimination(MEANS, delta=0.05, rng=rng) for _ in range(20)]
    assert all(arm == MEANS.argmax() for arm, _ in results)
    rounds_needed = np.mean([r for _, r in results])
    # The last rival (gap 0.15) survives until the radius is about gap / 2: on the order of
    # (1 / gap^2) * log terms rounds, a couple of thousand here.
    assert 500 < rounds_needed < 5000
```

An arm with gap $\Delta_a$ is eliminated once the interval radius falls below about $\Delta_a / 2$, which takes on the order of $\frac{1}{\Delta_a^2} \ln \frac{k}{\delta}$ rounds (up to a slowly growing log factor). Bad arms leave early and the samples concentrate on the close contest at the top. The total cost is driven by $\sum_a 1/\Delta_a^2$. Compare this with the regret setting, where each arm cost $1/\Delta_a$: there, a nearly optimal arm was cheap to keep pulling. Here it is the most expensive arm to rule out.

This is also the honest way to describe the relationship with A/B tests. A classical A/B test is a best-arm identification procedure with a fixed, equal allocation. Successive elimination is the adaptive version: same goal, a clean decision, but it stops sampling arms that are clearly out.

## Contextual bandits

So far each arm has a single mean. In most applications the right choice depends on the situation: the best article differs by reader, the best treatment by patient. A **contextual bandit** adds side information to each round:

1. The environment reveals a **context** $x_t$ (features of the user, the query, the time of day).
2. The learner picks an action $a_t$.
3. It sees the reward for that action only.

The target is now a **policy**, a mapping from contexts to actions, and regret is measured against the best policy in some class. If there were a handful of distinct contexts, you could run a separate bandit for each one. With rich features that is hopeless, because the same context never occurs twice. The learner must **generalize**: use rewards observed in one context to predict rewards in similar ones. That means a model, and the exploration bonus has to come from the model's uncertainty, not from a pull count.

A contextual bandit still has no state that the action influences. The next context arrives regardless of what you did. That is the line between this and a full [Markov decision process](./mdps).

### The linear model and ridge regression

The simplest useful model assumes the expected reward is linear in a feature vector. For each context and action there is a known feature vector $x_{t,a} \in \mathbb{R}^d$ (built from user features, action features and their interactions), and an unknown weight vector $\theta^*$ with

$$
\mathbb{E}[r_t \mid x_{t,a}] = x_{t,a}^\top \theta^*
$$

After $t$ rounds the learner has seen pairs of chosen feature vector and reward, $(x_1, r_1), \dots, (x_t, r_t)$. The natural estimate is [ridge regression](../ml/supervised-learning#l2-regularization-ridge), least squares with an L2 penalty $\lambda$:

$$
A = \lambda I + \sum_{i=1}^{t} x_i x_i^\top, \qquad b = \sum_{i=1}^{t} r_i x_i, \qquad \hat{\theta} = A^{-1} b
$$

The matrix $A$ is the generalization of a pull count. In the direction of a feature vector that has been chosen many times, $A$ is large. In a direction never explored, it is just $\lambda$. (With one-hot features, one coordinate per arm, $A$ is diagonal with entries $\lambda + N_a$ and everything below reduces to the $k$-armed case.)

### The confidence ellipsoid and the LinUCB bonus

How uncertain is the predicted reward $x^\top \hat{\theta}$ for a new feature vector $x$? In ordinary least squares with noise variance $\sigma^2$, the estimate $\hat{\theta}$ has covariance $\sigma^2 (X^\top X)^{-1}$, and ridge has the same form with $A$ in place of $X^\top X$ (exactly so in the Bayesian reading, where $\sigma^2 A^{-1}$ is the posterior covariance, as shown in the section on [regularization as a prior](../math/bayesian-inference#regularization-is-a-prior)). The prediction $x^\top \hat{\theta}$ is a linear function of $\hat{\theta}$, so its variance is

$$
\operatorname{Var}(x^\top \hat{\theta}) = \sigma^2\, x^\top A^{-1} x
$$

The quantity $\sqrt{x^\top A^{-1} x}$ is the contextual replacement for $1/\sqrt{N_a}$. It is small when $x$ lies along directions that have been tried often, and large when $x$ points somewhere new.

There is a geometric way to say the same thing, which is where optimism comes in. With high probability the true $\theta^*$ lies in a **confidence ellipsoid** centered at the estimate:

$$
\mathcal{C} = \{\theta : (\theta - \hat{\theta})^\top A\, (\theta - \hat{\theta}) \le \beta^2\}
$$

The ellipsoid is narrow in well-explored directions (large eigenvalues of $A$) and wide in unexplored ones. Optimism says: score each action by the largest reward that any plausible $\theta$ could give it. That maximum has a closed form. Write $\theta = \hat{\theta} + v$ with $v^\top A v \le \beta^2$. By the Cauchy-Schwarz inequality applied to $A^{1/2} v$ and $A^{-1/2} x$,

$$
x^\top v = (A^{-1/2} x)^\top (A^{1/2} v) \;\le\; \sqrt{x^\top A^{-1} x}\,\sqrt{v^\top A v} \;\le\; \beta \sqrt{x^\top A^{-1} x}
$$

with equality when $v$ points along $A^{-1} x$. So

$$
\max_{\theta \in \mathcal{C}} x^\top \theta = x^\top \hat{\theta} + \beta \sqrt{x^\top A^{-1} x}
$$

<figure>
<svg viewBox="0 0 360 200" width="360" role="img" aria-label="An ellipse of plausible weight vectors centered on the ridge estimate. A tangent line perpendicular to the feature direction x touches the ellipse at the most optimistic weight vector. The distance from the center to the tangent line is the exploration bonus.">
  <defs><marker id="bandit-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <ellipse cx="150" cy="110" rx="90" ry="40"/>
    <path d="M187 60 L267 120"/>
    <path d="M150 110 L187.7 59.8" stroke-dasharray="4 4"/>
    <path d="M290 60 L314 28" marker-end="url(#bandit-arr)"/>
  </g>
  <g fill="currentColor">
    <circle cx="150" cy="110" r="3.5"/>
    <circle cx="227.4" cy="89.6" r="3.5"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="150" y="130" text-anchor="middle">ridge estimate</text>
    <text x="150" y="172" text-anchor="middle">confidence ellipsoid</text>
    <text x="236" y="84">optimistic θ</text>
    <text x="150" y="62" text-anchor="end">bonus</text>
    <text x="322" y="50">x</text>
  </g>
</svg>
<figcaption>Plausible weight vectors form an ellipsoid around the ridge estimate. For an action with feature direction x, the most optimistic plausible weights are where a line perpendicular to x last touches the ellipsoid. How far that point lies beyond the estimate, measured along x, is the exploration bonus. An ellipsoid that is long in the direction of x gives a large bonus.</figcaption>
</figure>

### LinUCB

**LinUCB** (Li, Chu, Langford and Schapire, 2010, who used it for news article recommendation) is UCB with this index. In each round, for every available action compute

$$
\operatorname{UCB}_{t,a} = x_{t,a}^\top \hat{\theta} + \alpha \sqrt{x_{t,a}^\top A^{-1} x_{t,a}}
$$

pull the action with the largest value, and update $A$ and $b$ with the chosen feature vector and the reward. The width $\alpha$ plays the role of $\beta$. Theory gives a value that grows slowly with $t$ and $d$, and in practice it is tuned. The original paper also describes a "disjoint" variant with a separate $\theta_a$, $A_a$ and $b_a$ for each action, which fits a small fixed set of actions with shared context features.

Inverting $A$ from scratch costs $O(d^3)$ per round. Because each update adds a rank-one term $x x^\top$, the Sherman-Morrison formula updates the inverse directly in $O(d^2)$:

$$
(A + x x^\top)^{-1} = A^{-1} - \frac{A^{-1} x\, x^\top A^{-1}}{1 + x^\top A^{-1} x}
$$

That makes a round cost $O(k d^2)$ time for $k$ candidate actions, with $O(d^2)$ memory.

The demo below keeps the code short by giving each action a fixed feature vector, so `X` is the same in every round. In a contextual problem `X` would be rebuilt from the context at the start of each round and nothing else would change. The comparison uses $\alpha = 2$ with unit-variance noise. A width that is too small for the noise level under-explores and can lock onto a wrong action, exactly as greedy does.

```python
def linear_bandit_regret(alpha, epsilon=0.0, horizon=3000, dim=6, actions=10, lam=1.0, seed=0):
    """A fixed set of actions with feature vectors; reward = x . theta + noise.

    alpha > 0 is LinUCB, alpha = 0 with epsilon = 0 is greedy on the ridge estimate.
    """
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=dim)
    theta /= np.linalg.norm(theta)
    X = rng.normal(size=(actions, dim))
    X /= np.linalg.norm(X, axis=1, keepdims=True)       # unit feature vectors
    expected = X @ theta
    A_inv, b, regret = np.eye(dim) / lam, np.zeros(dim), 0.0
    for t in range(horizon):
        theta_hat = A_inv @ b                           # ridge estimate
        width = np.sqrt(np.einsum("ij,jk,ik->i", X, A_inv, X))
        if rng.random() < epsilon:
            a = int(rng.integers(actions))
        else:
            a = int(np.argmax(X @ theta_hat + alpha * width))
        x = X[a]
        reward = expected[a] + rng.normal()
        Ax = A_inv @ x
        A_inv -= np.outer(Ax, Ax) / (1 + x @ Ax)        # Sherman-Morrison rank-one update
        b += reward * x
        regret += expected.max() - expected[a]
    return regret


def test_linucb_pieces():
    rng = np.random.default_rng(2)
    dim = 4
    chosen = rng.normal(size=(30, dim))
    A = np.eye(dim) + chosen.T @ chosen
    # Sherman-Morrison agrees with direct inversion.
    A_inv = np.eye(dim)
    for x in chosen:
        Ax = A_inv @ x
        A_inv -= np.outer(Ax, Ax) / (1 + x @ Ax)
    assert np.allclose(A_inv, np.linalg.inv(A))
    # The closed-form optimistic value equals a brute-force maximum over the ellipsoid.
    theta_hat, x, beta = rng.normal(size=dim), rng.normal(size=dim), 1.5
    closed_form = x @ theta_hat + beta * np.sqrt(x @ A_inv @ x)
    L = np.linalg.cholesky(A_inv)                       # v = beta * L u, |u| = 1, is the boundary
    u = rng.normal(size=(200_000, dim))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    brute = (theta_hat + beta * u @ L.T) @ x
    assert brute.max() <= closed_form + 1e-9
    assert closed_form - brute.max() < 0.01
    # With one-hot features the width is 1 / sqrt(lambda + pulls): the k-armed bonus.
    pulls = np.array([3.0, 10.0, 50.0])
    assert np.allclose(np.sqrt(np.diag(np.linalg.inv(np.eye(3) + np.diag(pulls)))), 1 / np.sqrt(1 + pulls))


def test_linucb_beats_undirected_exploration():
    seeds = range(8)                                    # average regret: about 57, 780 and 260
    linucb = np.mean([linear_bandit_regret(alpha=2.0, seed=s) for s in seeds])
    greedy = np.mean([linear_bandit_regret(alpha=0.0, seed=s) for s in seeds])
    eps = np.mean([linear_bandit_regret(alpha=0.0, epsilon=0.1, seed=s) for s in seeds])
    assert linucb < 0.5 * eps and eps < greedy
```

The payoff of the linear structure is that pulling one action teaches something about every action whose features overlap with it. The regret of this family of algorithms scales with the dimension $d$ and $\sqrt{T}$ (up to log factors), not with the number of actions, so it copes with thousands of actions as long as their features live in a modest number of dimensions.

### Linear Thompson sampling and neural variants

**Linear Thompson sampling** uses the same $A$ and $b$ differently. Treat $\mathcal{N}(\hat{\theta},\, v^2 A^{-1})$ as the posterior over the weights, draw one weight vector $\tilde{\theta}$ from it each round, and pull the action that maximizes $x_{t,a}^\top \tilde{\theta}$. One sample replaces the per-action bonus computation, and the randomization brings the same robustness to delayed and batched feedback as in the $k$-armed case.

When a linear model is too weak, the model is replaced by a neural network and the uncertainty has to be approximated. Common recipes: keep the network as a feature extractor and run LinUCB or linear Thompson sampling on its last layer (often called neural-linear); train a small ensemble or use bootstrapped heads and treat their disagreement as uncertainty; or use dropout samples as approximate posterior draws. Methods such as NeuralUCB build the bonus from the network's gradients. None of these has the clean guarantees of the linear case, and in production many systems fall back on epsilon-greedy over a learned model precisely because it needs no uncertainty estimate. [Gaussian processes](../ml/gaussian-processes) give another route to calibrated uncertainty for nonlinear rewards, and using UCB or Thompson sampling on a Gaussian process posterior is the basis of Bayesian optimization.

## Off-policy evaluation

A bandit system that has been running produces a log: for each round, a context, the action taken and the reward received. Suppose you have a new policy in mind. Could you tell from the log how it would have performed, without deploying it? This is **off-policy evaluation**, and it is the bandit version of a counterfactual question: what would have happened under different choices?

For sequences of decisions the weights multiply; see [Imitation learning and offline RL](./imitation-and-offline-rl#evaluating-without-running-the-policy).

### Why the naive answer is wrong

The log is **bandit feedback**: it holds the reward for the action that was taken and nothing for the others. The policy that produced it, the **logging policy** $\mu$, chose which rewards got observed. Two shortcuts fail:

- Averaging the logged rewards estimates the value of the logging policy, not the new one.
- Averaging the rewards on the rows where the new policy agrees with the logged action is biased, because those rows are not a random sample of contexts. If the logging policy mostly showed sports articles to sports fans, the rows where "show sports" was logged are full of sports fans, and tell you little about showing sports to everyone.

This is selection bias, the same problem as confounding in observational studies, which [Causal inference](../ml/causal-inference) treats in general.

### Inverse propensity scoring

The fix needs one extra logged quantity: the **propensity** $\mu(a_i \mid x_i)$, the probability with which the logging policy chose the action it took. Given that, **inverse propensity scoring (IPS)** estimates the value of a target policy $\pi$ as

$$
\hat{V}_{\text{IPS}}(\pi) = \frac{1}{n}\sum_{i=1}^{n} \frac{\pi(a_i \mid x_i)}{\mu(a_i \mid x_i)}\, r_i
$$

Each logged reward is reweighted by how much more (or less) likely the target policy was to take that action than the logging policy was. This is [importance sampling](../math/bayesian-inference#importance-sampling) applied to actions. To see that it is unbiased, fix a context $x$ and take the expectation over the logged action:

$$
\mathbb{E}_{a \sim \mu}\Big[\frac{\pi(a \mid x)}{\mu(a \mid x)}\, r(x, a)\Big] = \sum_a \mu(a \mid x)\, \frac{\pi(a \mid x)}{\mu(a \mid x)}\, r(x, a) = \sum_a \pi(a \mid x)\, r(x, a)
$$

The logging probabilities cancel, leaving exactly the expected reward of $\pi$ in that context. The cancellation needs $\mu(a \mid x) > 0$ wherever $\pi(a \mid x) > 0$: the logging policy must have had some chance of taking every action the target policy would take. A deterministic logging policy fails this completely, and nothing can be learned from its logs about actions it never took.

This is the practical reason exploration matters even to people who do not care about regret, and the reason behind a rule worth memorizing: **log the propensity at decision time.** It cannot be reconstructed later. The model that produced it will have been retrained, the features will have changed, and a propensity estimated after the fact from the data is a different and much shakier quantity. A randomized policy (epsilon-greedy, Thompson sampling, a softmax over scores) with its probabilities recorded turns every day of production traffic into an experiment on all future policies. The [exploration section of the recommender systems chapter](../ml/recommender-systems#exploration) makes the same point from the product side.

### The variance problem

Unbiased does not mean accurate. If the target policy likes an action that the logging policy took 1% of the time, each matching row is multiplied by 100. The estimate then rests on a handful of rows with enormous weights, and its variance scales with $1/\mu$. Two standard patches trade a little bias for much less variance:

- **Clipping**: cap the weights at some maximum $M$. This biases the estimate (downward, for nonnegative rewards) but bounds the damage any one row can do.
- **Self-normalization (SNIPS)**: divide the weighted sum by the sum of the weights, not by $n$. The weights average to 1 in expectation, so this is consistent, and it removes the sensitivity to adding a constant to all rewards.

### Doubly robust estimation

The alternative to reweighting is the **direct method**: fit a reward model $\hat{q}(x, a)$ by regression on the log and evaluate $\pi$ by averaging the model's predictions for the actions $\pi$ would take. It has low variance and no weights, but it is biased wherever the model is wrong, and the model is least reliable exactly on the actions the logging policy rarely took.

The **doubly robust** estimator combines the two. It uses the model's prediction as a baseline and applies the importance weight only to the model's error on the logged action:

$$
\hat{V}_{\text{DR}}(\pi) = \frac{1}{n}\sum_{i=1}^{n}\Big[\sum_a \pi(a \mid x_i)\, \hat{q}(x_i, a) + \frac{\pi(a_i \mid x_i)}{\mu(a_i \mid x_i)}\big(r_i - \hat{q}(x_i, a_i)\big)\Big]
$$

If the propensities are correct, the second term corrects whatever bias the model has, so the estimator is unbiased for any $\hat{q}$ at all. If the model is correct, the second term has mean zero and the first term is already right, even with wrong propensities. Hence the name: it is consistent if either ingredient is right. And when both are roughly right, the weights multiply small residuals instead of whole rewards, so the variance is lower than that of IPS. It is the same idea as a control variate, and the same idea as subtracting a baseline in [policy gradients](./policy-gradients).

```python
OPE_CONTEXT_PROBS = np.array([0.5, 0.3, 0.2])            # three user types
OPE_REWARD = np.array([[0.10, 0.30, 0.20, 0.05],         # P(reward = 1 | type, action)
                       [0.40, 0.10, 0.15, 0.30],
                       [0.20, 0.25, 0.60, 0.10]])
OPE_LOGGING = np.array([[0.70, 0.10, 0.10, 0.10],        # logging policy mu(a | x)
                        [0.10, 0.10, 0.10, 0.70],
                        [0.25, 0.25, 0.25, 0.25]])
OPE_TARGET = np.array([[0.05, 0.85, 0.05, 0.05],         # target policy pi(a | x)
                       [0.85, 0.05, 0.05, 0.05],
                       [0.05, 0.05, 0.85, 0.05]])


def policy_value(policy):
    return float(OPE_CONTEXT_PROBS @ (policy * OPE_REWARD).sum(axis=1))


def logged_dataset(n, rng, logging=OPE_LOGGING):
    x = rng.choice(3, size=n, p=OPE_CONTEXT_PROBS)
    cdf = logging[x].cumsum(axis=1)
    a = (rng.random(n)[:, None] > cdf).sum(axis=1)       # sample an action per row
    r = (rng.random(n) < OPE_REWARD[x, a]).astype(float)
    return x, a, r, logging[x, a]                         # the propensity is logged with the row


def ope_estimates(x, a, r, propensity, q_hat):
    weight = OPE_TARGET[x, a] / propensity
    ips = (weight * r).mean()
    snips = (weight * r).sum() / weight.sum()
    direct = (OPE_TARGET[x] * q_hat[x]).sum(axis=1).mean()
    dr = ((OPE_TARGET[x] * q_hat[x]).sum(axis=1) + weight * (r - q_hat[x, a])).mean()
    matching = r[a == OPE_TARGET[x].argmax(axis=1)].mean()     # rows where the policies agree
    return ips, snips, direct, dr, matching


def test_off_policy_estimators():
    rng = np.random.default_rng(8)
    truth = policy_value(OPE_TARGET)
    assert abs(truth - 0.354) < 1e-9 and abs(policy_value(OPE_LOGGING) - 0.2025) < 1e-9
    crude_model = np.full((3, 4), 0.2)                   # a deliberately poor reward model
    est = np.array([ope_estimates(*logged_dataset(2000, rng), crude_model) for _ in range(400)])
    ips, snips, direct, dr, matching = est.T
    stderr = lambda v: v.std() / np.sqrt(len(v))
    # IPS and DR are unbiased: their averages over many datasets sit on the truth.
    assert abs(ips.mean() - truth) < 3 * stderr(ips)
    assert abs(dr.mean() - truth) < 3 * stderr(dr)
    # The shortcuts are biased: the model alone (0.20) and the matching rows (0.44).
    assert abs(direct.mean() - truth) > 0.1
    assert abs(matching.mean() - truth) > 20 * stderr(matching)
    # Even a crude model reduces variance; SNIPS is close to unbiased and tighter than IPS.
    assert dr.std() < ips.std()
    assert abs(snips.mean() - truth) < 0.01 and snips.std() < ips.std()
    # Rare logged actions blow up the variance: drop the propensity of the target's
    # favorite actions to 2 percent and the spread of IPS more than doubles.
    rare = np.array([[0.94, 0.02, 0.02, 0.02], [0.02, 0.02, 0.02, 0.94], [0.48, 0.48, 0.02, 0.02]])
    ips_rare = np.array([ope_estimates(*logged_dataset(2000, rng, rare), crude_model)[0]
                         for _ in range(400)])
    assert abs(ips_rare.mean() - truth) < 3 * stderr(ips_rare)   # still unbiased
    assert ips_rare.std() > 2 * ips.std()                        # but far noisier
```

Here the target policy is worth 0.354 per round and the logging policy 0.2025. IPS and the doubly robust estimator recover 0.354 on average from logs generated by a quite different policy. The crude model alone says 0.20, and averaging the rows where the two policies agree says 0.44, because those rows over-represent the contexts in which the logging policy happened to like the target's action. With 2,000 logged rows the standard deviation of IPS is about 0.03, and it rises to about 0.08 when the relevant propensities drop to 2%. Off-policy evaluation for sequences of decisions multiplies one weight per step, which makes the variance problem far worse, and is taken up in [Imitation learning and offline RL](./imitation-and-offline-rl).

## Where bandits are used

- **Recommendation and advertising.** Which item, ad or notification to show is a contextual bandit with a huge action set. Pure exploitation creates a feedback loop: items that are never shown never collect the data that would justify showing them. Exploration slots, Thompson sampling over click-rate posteriors and logged propensities are the standard countermeasures. See [Recommender systems and learning to rank](../ml/recommender-systems#exploration) and the ads case in [ML system design cases](../system-design/ml-design-cases).
- **Adaptive experiments.** Website tests with many variants, dose-finding trials and pricing experiments use bandit allocation to send fewer users to bad options, or best-arm identification to reach a decision with fewer samples. The price is harder inference afterward, as discussed in the comparison with A/B tests above.
- **Hyperparameter search.** Each configuration is an arm, and a "pull" is a slice of training budget. This is pure exploration with a twist: pulling an arm more means training it longer. **Successive halving** starts $n$ configurations on a small budget, keeps the best half, doubles the budget for the survivors and repeats. With 64 configurations and 1 epoch each to start, the rungs cost $64 \times 1$, $32 \times 2$, $16 \times 4$ and so on: 64 epochs per rung, 7 rungs, 448 epochs in total, against $64 \times 64 = 4{,}096$ to train every configuration for the 64 epochs that the last survivor reaches. Hyperband runs several successive-halving brackets with different trade-offs between the number of configurations and the starting budget, since it is not known in advance how early a bad configuration can be recognized.
- **Tree search.** In Monte Carlo tree search, each node must decide which child move to simulate next. Treating the children as arms and applying UCB1 to their average simulation results gives the UCT rule, which focuses simulations on promising moves while never starving the others. [Model-based RL and search](./model-based-and-search) builds this up, through to AlphaZero.
- **Reinforcement learning at large.** Epsilon-greedy and UCB-style bonuses reappear as the exploration mechanisms of [Q-learning](./td-and-q-learning#exploration), and the bandit is the cleanest test bed for [policy-gradient](./policy-gradients) ideas such as baselines.

```python
def successive_halving_budget(configs, start_budget=1):
    """Total budget when half the configurations are dropped and the budget doubles each rung."""
    total, budget = 0, start_budget
    while configs >= 1:
        total += configs * budget
        if configs == 1:
            break
        configs, budget = configs // 2, budget * 2
    return total, budget


assert successive_halving_budget(64) == (448, 64)        # 7 rungs of 64 epochs each
assert 64 * 64 == 4096                                   # training all 64 to the final budget
```

## From bandits to MDPs

A bandit has one situation and the same choices every round, and an action affects only the immediate reward. A contextual bandit adds situations, but the next situation does not depend on what you did. The step to full reinforcement learning is to let actions change the situation: pull a lever and you are moved to a different room with different levers. Then a choice with a poor immediate payoff can be right because of where it leads, and "how good is this action" has to account for everything that follows.

That model is the [Markov decision process](./mdps). In its terms, a $k$-armed bandit is an MDP with a single state, $k$ actions, and a transition that always returns to that state. Everything in this chapter carries over as the exploration half of the problem. What the MDP adds is the other half: assigning credit to actions whose consequences arrive later.

## Common traps

- **Judging an algorithm by a short run.** Greedy and epsilon-greedy often lead early. Linear and logarithmic curves separate only at longer horizons, so compare shapes, not single numbers.
- **Calling constant epsilon-greedy "converged".** Its estimates converge, and its behavior keeps wasting a fraction $\varepsilon$ of rounds forever. Its regret is linear.
- **Averaging away greedy's failure.** Greedy has acceptable average regret in some simulations because most runs do well and a few are catastrophic. Look at the distribution across runs, not only the mean.
- **Using a UCB bonus with the wrong scale.** The $\sqrt{2 \ln t / N}$ bonus assumes rewards in $[0, 1]$. Rewards in dollars or with heavy tails need a rescaled or different bonus, or the algorithm explores far too little or far too much.
- **Reading the Lai-Robbins bound as a floor at every $T$.** It is an asymptotic statement about consistent algorithms. Finite-horizon regret can be below $c \ln T$.
- **Running a regret minimizer when you need a decision.** A bandit that has shifted 98% of traffic to one arm has very little data on the rest. If the goal is a confident answer, use a best-arm identification method or a fixed allocation.
- **Applying ordinary test statistics to adaptively collected data.** Sample means of arms chosen by a bandit are biased, and stopping when the leader looks good inflates error rates.
- **Assuming stationarity without checking.** A stationary algorithm with a long history adapts very slowly when payoffs drift.
- **Not logging propensities, or logging from a deterministic policy.** Without action probabilities recorded at decision time, the log cannot be used for unbiased off-policy evaluation.
- **Trusting an unbiased IPS estimate with huge weights.** Check the effective sample size. A few rows with weights in the hundreds make the estimate nearly worthless regardless of how many rows there are.
- **Treating a problem with lasting consequences as a bandit.** If today's action changes tomorrow's context (showing an ad now changes whether the user returns), the bandit model ignores exactly the effect that matters.

## Explain it simply

You have moved to a new town with twenty restaurants and you eat out every night. Each restaurant has good nights and bad nights, so one visit does not settle how good it is. If you always go back to the best place you have found so far, you might spend years at a decent diner because the excellent place down the street happened to have an off night the one time you tried it. If you pick at random every night, you learn everything and eat badly half the time. The bandit problem is how to split your evenings between the favorite you know and the places you are unsure about.

The good strategies all give uncertain places the benefit of the doubt. One way is to rate each restaurant by the best it could plausibly be given how few times you have been: a place you have tried once could still be wonderful, so you go back, and after a few more visits you know. Another is to follow your hunches in proportion: if you think there is a one in ten chance that the new place is the best in town, go there about one night in ten. Either way, you stop visiting bad places quickly, keep checking close calls for a while, and end up at the truly best restaurant almost every night. You can never be completely done checking, but the checks get rarer and rarer, and that is the best anyone can do.

## Practice questions

1. What is the difference between the feedback in a bandit problem and the feedback in supervised learning, and why does it force exploration?
2. A three-armed bandit has means 0.8, 0.6 and 0.3. In 1,000 rounds an algorithm pulls the arms 700, 200 and 100 times. What is its regret?
3. Why does constant epsilon-greedy have linear regret even though its estimates of every arm converge to the true means?
4. Starting from Hoeffding's inequality, derive the UCB1 bonus $\sqrt{2 \ln t / N_a}$. Which choice of failure probability produces the constant 2?
5. At round $t = 200$, arm A has 150 pulls and mean 0.62, and arm B has 50 pulls and mean 0.50. Which arm does UCB1 pull? How many pulls would B need (at the same $t$ and the same mean) for A to be preferred?
6. State the Lai-Robbins lower bound in words. What does the consistency condition exclude, and why is the bound false without it?
7. Explain "probability matching" in Thompson sampling. Why does it explore less and less without any decaying parameter?
8. You must choose the best of 30 prompt templates using an offline evaluation that costs the same per sample no matter which template is tested. Is UCB1 the right tool? What would you use?
9. In LinUCB, what plays the role of the pull count, and why does the bonus $\sqrt{x^\top A^{-1} x}$ shrink for an action that has never been tried?
10. A log contains three rows with rewards 1, 0 and 1. The logging propensities of the logged actions were 0.5, 0.25 and 0.1, and the target policy's probabilities for those actions are 0.2, 0.5 and 0.6. Compute the IPS estimate. What does the third row tell you about its reliability?
11. Why must propensities be logged at decision time, and what goes wrong for off-policy evaluation if the logging policy is deterministic?
12. In what precise sense is a bandit a special case of a Markov decision process, and what does the general case add?

::: details Answers
1. Supervised learning gives the correct answer for each example, so the data do not depend on the learner's choices. A bandit gives only the reward of the chosen arm and says nothing about the others. An arm's estimate can only improve by pulling it, so an algorithm that never tries an arm can never find out it was the best.
2. The gaps are 0, 0.2 and 0.5. Regret is $0 \times 700 + 0.2 \times 200 + 0.5 \times 100 = 90$.
3. Convergence of the estimates makes the greedy choice correct, but in a fraction $\varepsilon$ of rounds the algorithm ignores the greedy choice and pulls a uniformly random arm. That costs $\varepsilon$ times the average gap per round, forever, which is linear in $T$.
4. Hoeffding gives $P(\mu \ge \hat{\mu} + \epsilon) \le e^{-2n\epsilon^2}$ for $n$ samples in $[0, 1]$. Setting the right side to $\delta$ gives $\epsilon = \sqrt{\ln(1/\delta)/(2n)}$. Choosing $\delta = t^{-4}$ gives $\ln(1/\delta) = 4 \ln t$ and $\epsilon = \sqrt{2 \ln t / n}$.
5. $2 \ln 200 = 10.60$. A: $0.62 + \sqrt{10.60/150} = 0.62 + 0.266 = 0.886$. B: $0.50 + \sqrt{10.60/50} = 0.50 + 0.460 = 0.960$. UCB1 pulls B. For A to win, B's bonus must be below $0.386$, so $N_B > 10.60 / 0.386^2 \approx 71.1$: B needs 72 pulls.
6. For any consistent algorithm, regret eventually grows at least like $\ln T$ times the sum over suboptimal arms of gap divided by the KL divergence between that arm and the best one. Equivalently, each suboptimal arm must be pulled about $\ln T / \operatorname{KL}$ times. Consistency requires sub-polynomial regret on every instance. Without it, an algorithm hard-wired to one arm has zero regret on instances where that arm is best, which would violate the bound, but it has linear regret elsewhere.
7. Thompson sampling pulls each arm with the posterior probability that it is the best arm, because the arm whose posterior sample is largest is a draw from that distribution. As data accumulate, posteriors narrow, the probability that a clearly worse arm is best shrinks toward zero, and so does the rate at which it is pulled.
8. No. UCB1 minimizes regret, so it would spend nearly all samples on the leader and little on its close rivals, and there is no cost to "pulling a bad arm" here. This is best-arm identification. Use successive elimination or successive halving, which spread samples across the remaining contenders and drop arms once they are clearly beaten.
9. The matrix $A = \lambda I + \sum x x^\top$ generalizes the count: it records how much has been observed in each direction of feature space. The bonus for $x$ depends on how well its direction has been covered, not on whether that exact action was tried. If other chosen actions had similar feature vectors, $A$ is already large along $x$ and the model can predict its reward by generalizing.
10. The weights are $0.2/0.5 = 0.4$, $0.5/0.25 = 2$ and $0.6/0.1 = 6$. The estimate is $(0.4 \times 1 + 2 \times 0 + 6 \times 1)/3 = 2.13$. A value above 1 for rewards in $[0, 1]$ shows the estimate is dominated by the single row with weight 6. With rare logged actions the variance is large, and clipping, self-normalization or a doubly robust estimator is needed.
11. The propensity is a property of the policy at the moment it acted, and that policy (its model, features and randomization) usually no longer exists later, so it cannot be recomputed. A deterministic logging policy gives probability 0 to every action it did not take. The IPS weight is undefined for those actions, and the log holds no information about any target policy that would have chosen differently.
12. A $k$-armed bandit is an MDP with one state, $k$ actions and transitions that always return to that state, so an action affects only the immediate reward. The general MDP has many states and lets actions change which state comes next, which introduces delayed consequences and the need to value actions by their long-term effect.
:::

## Further reading

- Sutton and Barto, "Reinforcement Learning: An Introduction", 2nd edition (2018), chapter 2 on multi-armed bandits. Free from the authors: http://incompleteideas.net/book/the-book-2nd.html
- Lattimore and Szepesvari, "Bandit Algorithms" (Cambridge University Press, 2020). The full theory, including the lower bounds, linear bandits and EXP3. Free PDF from the authors: https://tor-lattimore.com/downloads/book/book.pdf
- Slivkins, "Introduction to Multi-Armed Bandits" (Foundations and Trends in Machine Learning, 2019). A shorter book-length treatment. Free on arXiv: https://arxiv.org/abs/1904.07272
- Lai and Robbins, "Asymptotically Efficient Adaptive Allocation Rules" (Advances in Applied Mathematics, 1985), the lower bound. A free summary of the result: https://en.wikipedia.org/wiki/Lai%E2%80%93Robbins_lower_bound
- Bartlett, lecture notes on the bandit lower bound (UC Berkeley CS294/Stat260, 2014), with a proof of the Lai-Robbins theorem: https://www.stat.berkeley.edu/~bartlett/courses/2014fall-cs294stat260/lectures/bandit-lower-bound-notes.pdf
- Auer, Cesa-Bianchi and Fischer, "Finite-time Analysis of the Multiarmed Bandit Problem" (Machine Learning, 2002). UCB1 and the decaying epsilon-greedy analysis. Free from an author's page: https://homes.di.unimi.it/~cesabian/Pubblicazioni/ml-02.pdf
- Russo, Van Roy, Kazerouni, Osband and Wen, "A Tutorial on Thompson Sampling" (2017). Free on arXiv: https://arxiv.org/abs/1707.02038
- Kaufmann, Korda and Munos, "Thompson Sampling: An Asymptotically Optimal Finite Time Analysis" (ALT 2012). Free on arXiv: https://arxiv.org/abs/1205.4217
- Agrawal and Goyal, "Analysis of Thompson Sampling for the Multi-armed Bandit Problem" (COLT 2012). Free in the proceedings: https://proceedings.mlr.press/v23/agrawal12.html
- Auer, Cesa-Bianchi, Freund and Schapire, "The Nonstochastic Multiarmed Bandit Problem" (SIAM Journal on Computing, 2002), the EXP3 paper. Free copy: https://homepages.math.uic.edu/~lreyzin/papers/auer02.pdf
- Li, Chu, Langford and Schapire, "A Contextual-Bandit Approach to Personalized News Article Recommendation" (WWW 2010), the LinUCB paper. Free on arXiv: https://arxiv.org/abs/1003.0146
- Dudik, Langford and Li, "Doubly Robust Policy Evaluation and Learning" (ICML 2011). Free on arXiv: https://arxiv.org/abs/1103.4601
- Jamieson and Talwalkar, "Non-stochastic Best Arm Identification and Hyperparameter Optimization" (AISTATS 2016), successive halving for hyperparameter search: https://proceedings.mlr.press/v51/jamieson16.html
- Li, Jamieson, DeSalvo, Rostamizadeh and Talwalkar, "Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization" (2016). Free on arXiv: https://arxiv.org/abs/1603.06560
