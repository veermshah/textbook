---
title: "Stochastic processes and queues"
description: "Random walks, Poisson processes, continuous-time Markov chains, M/M/1 and M/M/c queues, martingales, Brownian motion and SDEs, derived and simulated."
---

# Stochastic processes and queues

A **stochastic process** is a collection of random variables indexed by time: a random quantity that you watch evolve, such as a gambler's fortune, the number of requests waiting at a server, or the position of a particle being knocked about. This chapter builds the standard processes from the ground up (random walks, the Poisson process, continuous-time Markov chains, queues, martingales, Brownian motion and stochastic differential equations) and checks every formula against a simulation.

## Where this fits

[Probability](./probability) studied one random variable, or a few, at a time, and ended with what happens to sums of many independent ones: the [law of large numbers and the central limit theorem](./probability#the-law-of-large-numbers-and-the-central-limit-theorem). [Probability distributions](./distributions) cataloged the [Poisson](./distributions#poisson) and [exponential](./distributions#exponential) distributions and showed that the exponential is memoryless. [Bayesian inference, Markov chains and MCMC](./bayesian-inference#markov-chains) covered Markov chains in discrete time: transition matrices, stationary distributions, detailed balance and absorbing chains. This chapter starts where those stop and adds the time dimension properly:

1. **Random walks.** The simplest process, and the one every other process here is built from or compared with.
2. **The Poisson process.** The model of "events arriving at random", which is what requests, failures and clicks look like from far away.
3. **Continuous-time Markov chains.** Markov chains whose jumps happen at random times, not on a clock tick.
4. **Queues.** What happens when random arrivals meet a server of finite speed. The serving chapters, [Latency and throughput models](../inference-serving/latency-and-throughput) and [Continuous batching and scheduling](../inference-serving/batching-and-scheduling), use these results; here they are derived.
5. **Martingales.** The mathematics of a fair game, which gives short proofs of facts that are long by other routes.
6. **Brownian motion and stochastic differential equations.** The continuous limit of a random walk, and the language in which [diffusion models](../deep-learning/generative-models#diffusion-models) and Langevin samplers are written.

You need expectation, variance and [conditional expectation](./probability#conditional-expectation) from the probability chapter, and derivatives and integrals from [Calculus for ML](./calculus). For the short exam-review version of the Markov chain and queue material, see the [CS 3341 course page](../coursework/cs-3341-probability-and-statistics#stochastic-processes).

## What a stochastic process is

A single random variable is one uncertain number. A stochastic process is a whole family $\{X_t\}$ of them, one for each time $t$, all defined on the same underlying experiment so that it makes sense to ask how $X_3$ and $X_7$ are related. Two choices classify a process:

| | Discrete state | Continuous state |
|---|---|---|
| **Discrete time** ($t = 0, 1, 2, \ldots$) | random walk, Markov chain | AR(1) time series, SGD iterates |
| **Continuous time** ($t \ge 0$) | Poisson process, queue length | Brownian motion, diffusions |

Run the experiment once and you get one whole function of time. A **sample path** is that single realized trajectory $t \mapsto X_t(\omega)$: one evening at the casino, one day of traffic. There are two ways to look at a process, and most confusion comes from mixing them. Fix a time and look across many runs, and you see a distribution (where is it at time $t$?). Fix a run and look along time, and you see a path (what did this one do?). When averages along one long path agree with averages across runs, the process is called ergodic, and that is what lets you measure a server for a day and call the result its expected behavior.

Three kinds of question come up again and again, and the chapter answers each for every process it meets:

- **Where is it at time $t$?** The distribution of $X_t$: its mean, its spread, sometimes its exact law.
- **How long until it hits something?** A hitting time: the time until the gambler is broke, the queue is empty, the walk returns home.
- **What does it do in the long run?** Does it settle into a stationary distribution, drift off to infinity, or get absorbed?

The whole chapter's code shares one seeded generator, so every number below is reproducible.

```python
import bisect
import heapq
import math
from collections import deque
from itertools import product

import numpy as np

rng = np.random.default_rng(0)


def normal_cdf(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))
```

## Random walks

### The simple symmetric walk

Flip a fair coin each second. Step up 1 on heads, down 1 on tails. A **random walk** is the running total of independent, identically distributed steps: $S_n = X_1 + X_2 + \cdots + X_n$, with $S_0 = 0$. In the simple symmetric walk each $X_i$ is $+1$ or $-1$ with probability $1/2$.

Where is it at time $n$? Each step has mean 0 and variance $E[X_i^2] - 0^2 = 1$. Expectations add, and variances of independent variables add, so

$$
E[S_n] = 0, \qquad \operatorname{Var}(S_n) = n, \qquad \operatorname{sd}(S_n) = \sqrt{n} .
$$

The walk has no tendency to go anywhere, yet it does not stay near 0. Its typical distance from the start grows like $\sqrt{n}$: about 10 after 100 steps, about 100 after 10,000. This is much less than $n$ (the steps mostly cancel) and much more than 0 (they do not cancel exactly). By the central limit theorem $S_n / \sqrt{n}$ is close to a standard normal for large $n$, so about 95% of walks end within $2\sqrt{n}$ of the origin, and the average distance is $E\lvert S_n \rvert \approx \sqrt{2n/\pi} \approx 0.8\sqrt{n}$.

<figure>
<svg viewBox="0 0 360 232" width="360" role="img" aria-label="Five sample paths of a simple symmetric random walk over 100 steps, with curves at plus and minus the square root of n and twice that. The paths wander but mostly stay inside the wider pair of curves.">
  <g fill="none" stroke="currentColor">
    <path d="M30 16 L30 208 M30 112 L320 112" stroke-width="1"/>
    <polyline points="30.0,112.0 35.8,106.1 41.6,103.6 47.4,101.7 53.2,100.1 59.0,98.7 64.8,97.5 70.6,96.3 76.4,95.2 82.2,94.2 88.0,93.2 93.8,92.3 99.6,91.4 105.4,90.6 111.2,89.8 117.0,89.0 122.8,88.2 128.6,87.5 134.4,86.8 140.2,86.1 146.0,85.4 151.8,84.8 157.6,84.1 163.4,83.5 169.2,82.9 175.0,82.3 180.8,81.7 186.6,81.1 192.4,80.6 198.2,80.0 204.0,79.5 209.8,78.9 215.6,78.4 221.4,77.9 227.2,77.4 233.0,76.9 238.8,76.4 244.6,75.9 250.4,75.4 256.2,74.9 262.0,74.4 267.8,74.0 273.6,73.5 279.4,73.1 285.2,72.6 291.0,72.2 296.8,71.7 302.6,71.3 308.4,70.8 314.2,70.4 320.0,70.0" stroke-width="1.3" stroke-dasharray="4 3"/>
    <polyline points="30.0,112.0 35.8,117.9 41.6,120.4 47.4,122.3 53.2,123.9 59.0,125.3 64.8,126.5 70.6,127.7 76.4,128.8 82.2,129.8 88.0,130.8 93.8,131.7 99.6,132.6 105.4,133.4 111.2,134.2 117.0,135.0 122.8,135.8 128.6,136.5 134.4,137.2 140.2,137.9 146.0,138.6 151.8,139.2 157.6,139.9 163.4,140.5 169.2,141.1 175.0,141.7 180.8,142.3 186.6,142.9 192.4,143.4 198.2,144.0 204.0,144.5 209.8,145.1 215.6,145.6 221.4,146.1 227.2,146.6 233.0,147.1 238.8,147.6 244.6,148.1 250.4,148.6 256.2,149.1 262.0,149.6 267.8,150.0 273.6,150.5 279.4,150.9 285.2,151.4 291.0,151.8 296.8,152.3 302.6,152.7 308.4,153.2 314.2,153.6 320.0,154.0" stroke-width="1.3" stroke-dasharray="4 3"/>
    <polyline points="30.0,112.0 35.8,100.1 41.6,95.2 47.4,91.4 53.2,88.2 59.0,85.4 64.8,82.9 70.6,80.6 76.4,78.4 82.2,76.4 88.0,74.4 93.8,72.6 99.6,70.8 105.4,69.2 111.2,67.6 117.0,66.0 122.8,64.5 128.6,63.0 134.4,61.6 140.2,60.2 146.0,58.9 151.8,57.6 157.6,56.3 163.4,55.0 169.2,53.8 175.0,52.6 180.8,51.4 186.6,50.3 192.4,49.1 198.2,48.0 204.0,46.9 209.8,45.9 215.6,44.8 221.4,43.8 227.2,42.7 233.0,41.7 238.8,40.7 244.6,39.7 250.4,38.8 256.2,37.8 262.0,36.9 267.8,35.9 273.6,35.0 279.4,34.1 285.2,33.2 291.0,32.3 296.8,31.4 302.6,30.6 308.4,29.7 314.2,28.8 320.0,28.0" stroke-width="1.3" stroke-dasharray="2 4"/>
    <polyline points="30.0,112.0 35.8,123.9 41.6,128.8 47.4,132.6 53.2,135.8 59.0,138.6 64.8,141.1 70.6,143.4 76.4,145.6 82.2,147.6 88.0,149.6 93.8,151.4 99.6,153.2 105.4,154.8 111.2,156.4 117.0,158.0 122.8,159.5 128.6,161.0 134.4,162.4 140.2,163.8 146.0,165.1 151.8,166.4 157.6,167.7 163.4,169.0 169.2,170.2 175.0,171.4 180.8,172.6 186.6,173.7 192.4,174.9 198.2,176.0 204.0,177.1 209.8,178.1 215.6,179.2 221.4,180.2 227.2,181.3 233.0,182.3 238.8,183.3 244.6,184.3 250.4,185.2 256.2,186.2 262.0,187.1 267.8,188.1 273.6,189.0 279.4,189.9 285.2,190.8 291.0,191.7 296.8,192.6 302.6,193.4 308.4,194.3 314.2,195.2 320.0,196.0" stroke-width="1.3" stroke-dasharray="2 4"/>
    <polyline points="30.0,112.0 32.9,107.8 35.8,103.6 38.7,99.4 41.6,103.6 44.5,107.8 47.4,112.0 50.3,116.2 53.2,120.4 56.1,124.6 59.0,120.4 61.9,116.2 64.8,112.0 67.7,107.8 70.6,103.6 73.5,99.4 76.4,95.2 79.3,91.0 82.2,86.8 85.1,82.6 88.0,78.4 90.9,82.6 93.8,78.4 96.7,74.2 99.6,78.4 102.5,82.6 105.4,78.4 108.3,74.2 111.2,78.4 114.1,74.2 117.0,70.0 119.9,65.8 122.8,70.0 125.7,74.2 128.6,70.0 131.5,74.2 134.4,70.0 137.3,74.2 140.2,78.4 143.1,82.6 146.0,86.8 148.9,91.0 151.8,95.2 154.7,99.4 157.6,103.6 160.5,107.8 163.4,103.6 166.3,99.4 169.2,95.2 172.1,99.4 175.0,95.2 177.9,91.0 180.8,95.2 183.7,99.4 186.6,95.2 189.5,91.0 192.4,86.8 195.3,91.0 198.2,86.8 201.1,82.6 204.0,78.4 206.9,74.2 209.8,70.0 212.7,65.8 215.6,70.0 218.5,65.8 221.4,70.0 224.3,65.8 227.2,61.6 230.1,57.4 233.0,53.2 235.9,57.4 238.8,61.6 241.7,65.8 244.6,70.0 247.5,65.8 250.4,61.6 253.3,65.8 256.2,61.6 259.1,57.4 262.0,61.6 264.9,57.4 267.8,53.2 270.7,57.4 273.6,61.6 276.5,57.4 279.4,53.2 282.3,49.0 285.2,53.2 288.1,49.0 291.0,53.2 293.9,57.4 296.8,53.2 299.7,57.4 302.6,61.6 305.5,57.4 308.4,53.2 311.3,57.4 314.2,61.6 317.1,65.8 320.0,61.6" stroke-width="1.1" opacity="1"/>
    <polyline points="30.0,112.0 32.9,107.8 35.8,103.6 38.7,107.8 41.6,103.6 44.5,107.8 47.4,103.6 50.3,99.4 53.2,103.6 56.1,99.4 59.0,103.6 61.9,107.8 64.8,112.0 67.7,107.8 70.6,112.0 73.5,116.2 76.4,120.4 79.3,124.6 82.2,128.8 85.1,133.0 88.0,128.8 90.9,133.0 93.8,128.8 96.7,124.6 99.6,128.8 102.5,133.0 105.4,137.2 108.3,141.4 111.2,137.2 114.1,141.4 117.0,137.2 119.9,133.0 122.8,128.8 125.7,133.0 128.6,137.2 131.5,133.0 134.4,137.2 137.3,133.0 140.2,128.8 143.1,124.6 146.0,128.8 148.9,124.6 151.8,120.4 154.7,116.2 157.6,120.4 160.5,124.6 163.4,120.4 166.3,124.6 169.2,128.8 172.1,133.0 175.0,128.8 177.9,133.0 180.8,128.8 183.7,133.0 186.6,137.2 189.5,133.0 192.4,128.8 195.3,124.6 198.2,120.4 201.1,124.6 204.0,128.8 206.9,124.6 209.8,120.4 212.7,116.2 215.6,120.4 218.5,124.6 221.4,120.4 224.3,124.6 227.2,128.8 230.1,124.6 233.0,128.8 235.9,124.6 238.8,128.8 241.7,133.0 244.6,128.8 247.5,133.0 250.4,137.2 253.3,141.4 256.2,145.6 259.1,149.8 262.0,145.6 264.9,141.4 267.8,145.6 270.7,149.8 273.6,145.6 276.5,141.4 279.4,145.6 282.3,149.8 285.2,154.0 288.1,158.2 291.0,154.0 293.9,149.8 296.8,145.6 299.7,149.8 302.6,145.6 305.5,141.4 308.4,145.6 311.3,141.4 314.2,145.6 317.1,149.8 320.0,145.6" stroke-width="1.1" opacity="0.75"/>
    <polyline points="30.0,112.0 32.9,107.8 35.8,112.0 38.7,116.2 41.6,120.4 44.5,124.6 47.4,120.4 50.3,124.6 53.2,128.8 56.1,133.0 59.0,128.8 61.9,124.6 64.8,120.4 67.7,116.2 70.6,120.4 73.5,116.2 76.4,120.4 79.3,116.2 82.2,120.4 85.1,124.6 88.0,120.4 90.9,124.6 93.8,120.4 96.7,124.6 99.6,128.8 102.5,124.6 105.4,128.8 108.3,124.6 111.2,120.4 114.1,116.2 117.0,120.4 119.9,124.6 122.8,120.4 125.7,116.2 128.6,112.0 131.5,107.8 134.4,103.6 137.3,107.8 140.2,112.0 143.1,116.2 146.0,120.4 148.9,124.6 151.8,128.8 154.7,124.6 157.6,120.4 160.5,116.2 163.4,112.0 166.3,107.8 169.2,103.6 172.1,99.4 175.0,103.6 177.9,99.4 180.8,95.2 183.7,99.4 186.6,103.6 189.5,99.4 192.4,95.2 195.3,91.0 198.2,95.2 201.1,99.4 204.0,103.6 206.9,99.4 209.8,103.6 212.7,107.8 215.6,103.6 218.5,99.4 221.4,95.2 224.3,99.4 227.2,95.2 230.1,91.0 233.0,86.8 235.9,91.0 238.8,95.2 241.7,91.0 244.6,86.8 247.5,82.6 250.4,78.4 253.3,82.6 256.2,78.4 259.1,82.6 262.0,86.8 264.9,91.0 267.8,86.8 270.7,91.0 273.6,86.8 276.5,91.0 279.4,86.8 282.3,91.0 285.2,95.2 288.1,99.4 291.0,95.2 293.9,91.0 296.8,95.2 299.7,91.0 302.6,86.8 305.5,91.0 308.4,95.2 311.3,99.4 314.2,103.6 317.1,99.4 320.0,103.6" stroke-width="1.1" opacity="0.55"/>
    <polyline points="30.0,112.0 32.9,116.2 35.8,120.4 38.7,124.6 41.6,128.8 44.5,133.0 47.4,128.8 50.3,124.6 53.2,128.8 56.1,124.6 59.0,120.4 61.9,124.6 64.8,120.4 67.7,116.2 70.6,112.0 73.5,116.2 76.4,112.0 79.3,116.2 82.2,120.4 85.1,124.6 88.0,128.8 90.9,124.6 93.8,128.8 96.7,133.0 99.6,137.2 102.5,141.4 105.4,137.2 108.3,133.0 111.2,128.8 114.1,133.0 117.0,137.2 119.9,141.4 122.8,145.6 125.7,149.8 128.6,154.0 131.5,158.2 134.4,162.4 137.3,158.2 140.2,162.4 143.1,166.6 146.0,162.4 148.9,158.2 151.8,154.0 154.7,149.8 157.6,145.6 160.5,141.4 163.4,145.6 166.3,149.8 169.2,154.0 172.1,149.8 175.0,145.6 177.9,141.4 180.8,145.6 183.7,149.8 186.6,154.0 189.5,149.8 192.4,154.0 195.3,158.2 198.2,162.4 201.1,166.6 204.0,170.8 206.9,166.6 209.8,170.8 212.7,175.0 215.6,170.8 218.5,166.6 221.4,170.8 224.3,166.6 227.2,162.4 230.1,166.6 233.0,170.8 235.9,166.6 238.8,162.4 241.7,166.6 244.6,162.4 247.5,158.2 250.4,154.0 253.3,149.8 256.2,154.0 259.1,158.2 262.0,162.4 264.9,158.2 267.8,162.4 270.7,166.6 273.6,170.8 276.5,175.0 279.4,179.2 282.3,175.0 285.2,170.8 288.1,175.0 291.0,170.8 293.9,175.0 296.8,170.8 299.7,166.6 302.6,170.8 305.5,166.6 308.4,170.8 311.3,166.6 314.2,162.4 317.1,166.6 320.0,170.8" stroke-width="1.1" opacity="0.75"/>
    <polyline points="30.0,112.0 32.9,107.8 35.8,103.6 38.7,99.4 41.6,95.2 44.5,99.4 47.4,95.2 50.3,91.0 53.2,95.2 56.1,99.4 59.0,103.6 61.9,99.4 64.8,95.2 67.7,91.0 70.6,86.8 73.5,82.6 76.4,86.8 79.3,82.6 82.2,78.4 85.1,82.6 88.0,78.4 90.9,74.2 93.8,78.4 96.7,82.6 99.6,78.4 102.5,74.2 105.4,78.4 108.3,74.2 111.2,78.4 114.1,82.6 117.0,78.4 119.9,74.2 122.8,78.4 125.7,74.2 128.6,70.0 131.5,65.8 134.4,70.0 137.3,65.8 140.2,61.6 143.1,57.4 146.0,61.6 148.9,65.8 151.8,70.0 154.7,74.2 157.6,70.0 160.5,74.2 163.4,70.0 166.3,74.2 169.2,70.0 172.1,74.2 175.0,70.0 177.9,74.2 180.8,70.0 183.7,65.8 186.6,70.0 189.5,65.8 192.4,61.6 195.3,57.4 198.2,53.2 201.1,57.4 204.0,61.6 206.9,57.4 209.8,61.6 212.7,65.8 215.6,61.6 218.5,57.4 221.4,53.2 224.3,49.0 227.2,44.8 230.1,49.0 233.0,44.8 235.9,49.0 238.8,53.2 241.7,57.4 244.6,53.2 247.5,49.0 250.4,53.2 253.3,57.4 256.2,61.6 259.1,65.8 262.0,61.6 264.9,65.8 267.8,61.6 270.7,57.4 273.6,61.6 276.5,65.8 279.4,61.6 282.3,57.4 285.2,61.6 288.1,57.4 291.0,61.6 293.9,57.4 296.8,53.2 299.7,49.0 302.6,44.8 305.5,49.0 308.4,44.8 311.3,40.6 314.2,36.4 317.1,40.6 320.0,36.4" stroke-width="1.1" opacity="0.55"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="324" y="32">+2√n</text><text x="324" y="74">+√n</text><text x="324" y="158">−√n</text><text x="324" y="200">−2√n</text>
    <text x="24" y="116" text-anchor="end">0</text><text x="30" y="226" text-anchor="middle">0</text><text x="320" y="226" text-anchor="middle">100</text><text x="175" y="226" text-anchor="middle">steps n</text>
  </g>
</svg>
<figcaption>Five sample paths of the simple symmetric walk. The dashed curves are one and two standard deviations, plus and minus the square root of n and twice that. The spread widens, but ever more slowly.</figcaption>
</figure>

The $\sqrt{n}$ law is the same fact as "the error of an average of $n$ samples shrinks like $1/\sqrt{n}$": divide $S_n$ by $n$ and the spread $\sqrt{n}$ becomes $1/\sqrt{n}$. It is also why the noise in a sum of $n$ independent errors grows more slowly than the signal.

### The reflection principle

How high does the walk get along the way, not just at the end? Fix a level $a > 0$. Take any path that touches $a$ at some point and ends below $a$. Flip every step after the first touch: ups become downs. The flipped path still touches $a$ at the same moment, but now ends the same distance above $a$. Flipping is a one-to-one match between "touched $a$, ended below" and "ended above $a$", and both kinds of path have the same probability because the coin is fair. So

$$
P\!\left(\max_{k \le n} S_k \ge a\right) = P(S_n = a) + 2\,P(S_n > a) .
$$

The maximum of the walk up to time $n$ is therefore about twice as likely to exceed a level as the endpoint is. A walk that ends near 0 has usually been somewhere far from 0 in between.

### Gambler's ruin by first-step equations

You hold $i$ dollars and bet 1 dollar per round, winning with probability $p$ and losing with probability $q = 1 - p$, until you reach $N$ dollars or go broke. This is a random walk with two absorbing barriers. The [absorbing-chain treatment](./bayesian-inference#absorbing-chains) solves it with the fundamental matrix; here is the same answer from a recurrence, which gives closed forms.

Let $w_i$ be the probability of reaching $N$ before 0 from $i$. Condition on the first bet:

$$
w_i = p\, w_{i+1} + q\, w_{i-1}, \qquad w_0 = 0, \quad w_N = 1 .
$$

Write $w_i = p\,w_i + q\,w_i$ and rearrange to $p\,(w_{i+1} - w_i) = q\,(w_i - w_{i-1})$. Each gap between neighbors is $r = q/p$ times the previous gap.

- **Fair game** ($r = 1$). All gaps are equal, so $w_i$ is a straight line from 0 to 1: $w_i = i/N$.
- **Unfair game** ($r \ne 1$). The gaps form a geometric series, and summing it gives the formula below.

$$
w_i = \frac{1 - r^i}{1 - r^N}, \qquad r = \frac{q}{p} .
$$

The expected number of bets $d_i$ satisfies $d_i = 1 + p\,d_{i+1} + q\,d_{i-1}$ with $d_0 = d_N = 0$. For the fair game the solution is $d_i = i\,(N - i)$; check it by substituting.

**Worked example.** Start with 50 dollars and aim for 100. With a fair coin you succeed with probability $50/100 = 1/2$, after $50 \times 50 = 2500$ bets on average. Now shave the odds to $p = 0.49$. Then $r = 0.51/0.49 \approx 1.041$, and $w_{50} = (1 - r^{50})/(1 - r^{100}) \approx 0.119$. A 1% edge per bet, compounded over thousands of bets, turns an even chance into less than one in eight. Small biases dominate long games, which is the whole business model of a casino.

### Recurrence and transience

Does the walk come back to where it started? In one dimension, yes, with probability 1, and therefore infinitely often. Such a walk is called **recurrent**. The same holds for the walk on a 2-D grid (step north, south, east or west with probability $1/4$ each). In three dimensions the walk is **transient**: it returns to the origin with probability only about 0.34, and with probability 0.66 it never comes back. This is Pólya's theorem (1921).

The intuition is a counting argument. The number of returns is geometric: each time the walk is home, it either escapes for good or returns again, with the same odds each time. So the walk is recurrent exactly when the *expected* number of returns is infinite, and that expected number is $\sum_n P(S_n = 0)$. After $n$ steps a $d$-dimensional walk is spread over a region about $\sqrt{n}$ wide in each direction, which holds roughly $n^{d/2}$ grid points, so the chance of sitting on any particular one is about $n^{-d/2}$. The sum $\sum n^{-1/2}$ diverges, $\sum n^{-1}$ diverges (barely), and $\sum n^{-3/2}$ converges. One and two dimensions do not have enough room to get lost in; three do.

Recurrent does not mean prompt. The expected time for the 1-D walk to return to 0 is infinite: returns are certain, but the waiting time has such a heavy tail that its mean diverges.

```python
# 20,000 walks of 400 steps each.
walk_steps = rng.choice([-1, 1], size=(20_000, 400))
walk_paths = walk_steps.cumsum(axis=1)
S_end = walk_paths[:, -1]
assert abs(S_end.mean()) < 0.5                                   # E[S_n] = 0
assert abs(S_end.var() / 400 - 1) < 0.03                         # Var(S_n) = n
assert 0.94 < np.mean(np.abs(S_end) <= 2 * math.sqrt(400)) < 0.97
assert abs(np.abs(S_end).mean() / math.sqrt(2 * 400 / math.pi) - 1) < 0.03


def reflection_counts(n, a):
    """Brute force over all 2^n paths: (max >= a, end == a, end > a)."""
    hit = at = above = 0
    for path in product((-1, 1), repeat=n):
        s = top = 0
        for x in path:
            s += x
            top = max(top, s)
        hit += top >= a
        at += s == a
        above += s > a
    return hit, at, above


hit, at, above = reflection_counts(12, 4)
assert hit == at + 2 * above                                     # exact, path by path


def ruin_win_prob(i, N, p):
    if p == 0.5:
        return i / N
    r = (1 - p) / p
    return (1 - r**i) / (1 - r**N)


def ruin_first_step(N, p):
    """Solve the first-step equations directly. O(N^3) time, O(N^2) space."""
    A = np.zeros((N + 1, N + 1))
    b_win = np.zeros(N + 1)
    b_dur = np.zeros(N + 1)
    A[0, 0] = A[N, N] = 1.0
    b_win[N] = 1.0
    for i in range(1, N):
        A[i, i], A[i, i + 1], A[i, i - 1] = 1.0, -p, -(1 - p)
        b_dur[i] = 1.0
    return np.linalg.solve(A, b_win), np.linalg.solve(A, b_dur)


win_fair, dur_fair = ruin_first_step(20, 0.5)
assert np.allclose(win_fair, np.arange(21) / 20)                 # i / N
assert np.allclose(dur_fair, np.arange(21) * (20 - np.arange(21)))  # i (N - i)
win_unfair, _ = ruin_first_step(20, 0.45)
assert np.allclose(win_unfair, [ruin_win_prob(i, 20, 0.45) for i in range(21)])
assert round(ruin_win_prob(50, 100, 0.49), 3) == 0.119


def return_fraction(dim, n_walks, n_steps, rng):
    """Fraction of d-dimensional walks that revisit the origin within n_steps."""
    axis = rng.integers(0, dim, size=(n_walks, n_steps))
    sign = rng.choice(np.array([-1, 1], dtype=np.int16), size=(n_walks, n_steps))
    home = np.ones((n_walks, n_steps), dtype=bool)
    for d in range(dim):
        coord = np.where(axis == d, sign, 0).cumsum(axis=1)
        home &= coord == 0
    return home.any(axis=1).mean()


back_1d = return_fraction(1, 2000, 2000, rng)
back_2d = return_fraction(2, 2000, 2000, rng)
back_3d = return_fraction(3, 2000, 2000, rng)
assert back_1d > 0.97                    # heading to 1
assert 0.6 < back_2d < back_1d           # also heading to 1, but very slowly
assert 0.30 < back_3d < 0.37             # stuck near 0.34 forever
```

## The Poisson process

### Three definitions of the same thing

Requests reach a server "at random, about 3 per second". The **Poisson process** with rate $\lambda$ is the precise version of that phrase. Let $N(t)$ be the number of arrivals in $[0, t]$. There are three ways to define the process, and they describe the same object.

1. **By counts.** The numbers of arrivals in disjoint time intervals are independent, and the number in any interval of length $t$ is Poisson with mean $\lambda t$.
2. **By gaps.** The times between consecutive arrivals are independent Exponential($\lambda$) variables, each with mean $1/\lambda$.
3. **By rare trials.** Chop time into tiny slots of width $\delta$. In each slot, independently, an arrival occurs with probability $\lambda\delta$. Let $\delta \to 0$.

Why they agree. Start from 3. The count in a window of length $t$ is Binomial($t/\delta, \lambda\delta$), which tends to Poisson($\lambda t$): that is the [limit derived in the distributions chapter](./distributions#poisson). Slots do not overlap, so disjoint windows are independent, which gives 1. The wait for the first arrival exceeds $t$ exactly when all $t/\delta$ slots are empty, with probability $(1 - \lambda\delta)^{t/\delta} \to e^{-\lambda t}$, the exponential survival function. And because the slots are independent, the process starts afresh after every arrival, so each gap is a new independent exponential, which gives 2.

Definition 3 also says when to expect a Poisson process in the wild: whenever a very large number of independent sources each have a tiny chance of acting in any given moment. A million users each rarely clicking, a thousand disks each rarely failing, a lump of atoms each rarely decaying.

<figure>
<svg viewBox="0 0 360 200" width="360" role="img" aria-label="A timeline with eight arrivals at irregular times. Above it, a staircase counts arrivals so far, rising by one at each arrival. Some gaps are long, and three arrivals come in a tight burst.">
  <g fill="none" stroke="currentColor">
    <path d="M20 160 L340 160 M333 155 L340 160 L333 165" stroke-width="1.2"/>
    <path d="M20 130 H52 V118 H78 V106 H140 V94 H156 V82 H166 V70 H240 V58 H268 V46 H322 V34 H340" stroke-width="1.8"/>
    <path d="M52 118 V160 M78 106 V160 M140 94 V160 M156 82 V160 M166 70 V160 M240 58 V160 M268 46 V160 M322 34 V160" stroke-width="1" stroke-dasharray="2 4" opacity="0.5"/>
    <path d="M78 170 V176 H140 V170 M166 170 V176 H240 V170" stroke-width="1"/>
  </g>
  <g fill="currentColor">
    <circle cx="52" cy="160" r="3.5"/><circle cx="78" cy="160" r="3.5"/><circle cx="140" cy="160" r="3.5"/><circle cx="156" cy="160" r="3.5"/><circle cx="166" cy="160" r="3.5"/><circle cx="240" cy="160" r="3.5"/><circle cx="268" cy="160" r="3.5"/><circle cx="322" cy="160" r="3.5"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="24" y="30" text-anchor="start">N(t): arrivals so far</text>
    <text x="109" y="192">gap</text><text x="156" y="192">burst</text><text x="203" y="192">gap</text>
    <text x="340" y="192" text-anchor="end">time</text>
    <text x="12" y="134">0</text><text x="350" y="38">8</text>
  </g>
</svg>
<figcaption>One sample path of a Poisson process. The dots are arrivals, the staircase counts them, and the gaps between dots are independent exponentials. Bursts and long silences are both normal.</figcaption>
</figure>

Random arrivals do not look evenly spaced. The exponential density is highest at 0, so short gaps are the most common kind, and clumps appear with no cause behind them. People routinely read a Poisson burst as an incident.

### Superposition and thinning

Two operations keep a Poisson process Poisson, and between them they explain why the model survives in real systems.

- **Superposition.** Merge independent Poisson streams with rates $\lambda_1$ and $\lambda_2$ and the result is a Poisson process with rate $\lambda_1 + \lambda_2$. In the slot picture, a slot has an arrival with probability about $(\lambda_1 + \lambda_2)\delta$. Each arrival in the merged stream came from stream 1 with probability $\lambda_1 / (\lambda_1 + \lambda_2)$, independently of everything else (this is the [competing exponentials](./distributions#exponential) fact).
- **Thinning.** Keep each arrival independently with probability $q$. The kept arrivals form a Poisson process with rate $q\lambda$, the dropped ones a Poisson process with rate $(1 - q)\lambda$, and the two are *independent* of each other. In the slot picture, a slot has a kept arrival with probability $q\lambda\delta$.

So a load balancer that routes each request to one of $c$ servers at random hands each server a Poisson stream of rate $\lambda / c$. Sampling 1% of requests for tracing leaves a Poisson stream. And traffic from many independent clients, each a small part of the total, adds up to something close to Poisson even when no single client is.

### The inspection paradox

Buses arrive as a Poisson process, one every 10 minutes on average. You walk up at a random moment. How long do you wait?

The tempting answer is 5 minutes: on average you land in the middle of a 10-minute gap. The right answer is 10 minutes. Memorylessness says it directly: the time to the next arrival is Exponential with mean 10 no matter when you start watching. The same holds looking backward, so the gap you landed in has expected length $10 + 10 = 20$ minutes, twice the average gap.

There is no contradiction. You are not sampling a gap uniformly from the list of gaps. You are sampling a *moment in time*, and a long gap covers more moments than a short one. A gap of length $x$ is chosen with probability proportional to $x$ times how common it is. This is called length-biased sampling, and it gives, for gaps $X$ with any distribution,

$$
E[\text{length of the gap you land in}] = \frac{E[X^2]}{E[X]}, \qquad
E[\text{wait}] = \frac{E[X^2]}{2\,E[X]} = \frac{E[X]}{2}\left(1 + \frac{\operatorname{Var}(X)}{E[X]^2}\right) .
$$

The wait is half the mean gap *only* when the gaps have no variance. Variability always makes it worse.

**Worked example.** Three bus schedules, all with a mean gap of 10 minutes:

| Gaps | $E[X^2]$ | Mean wait |
|---|---|---|
| exactly 10 | 100 | $100/20 = 5$ |
| 5 or 15, equally likely | $(25 + 225)/2 = 125$ | $125/20 = 6.25$ |
| Exponential, mean 10 | $2 \times 10^2 = 200$ | $200/20 = 10$ |

The same effect appears whenever you sample by time or by size. A profiler that samples a running program at random instants mostly lands inside long function calls. The average class size experienced by students is larger than the average class size on the registrar's list. And a request that arrives at a busy server finds, on average, an unusually long job in service, which is the heart of the Pollaczek-Khinchine formula below.

### Rates that change with time

Real traffic has a daily rhythm. A **non-homogeneous Poisson process** is a Poisson process whose rate is a function $\lambda(t)$: counts in disjoint intervals are still independent, and the count in $[a, b]$ is Poisson with mean $\int_a^b \lambda(t)\,dt$. The gaps are no longer identically distributed or exponential. To simulate one, generate a homogeneous process at the peak rate $\lambda_{\max}$ and keep an arrival at time $t$ with probability $\lambda(t)/\lambda_{\max}$; this is thinning with a time-varying coin.

```python
def poisson_arrivals(lam, horizon, rng):
    """Arrival times of a rate-lam Poisson process on [0, horizon], built from exponential gaps."""
    n = int(lam * horizon + 10 * math.sqrt(lam * horizon) + 10)
    times = rng.exponential(1 / lam, size=n).cumsum()
    assert times[-1] > horizon
    return times[times <= horizon]


# Definition 2 implies definition 1: counts in unit windows are Poisson(3) and independent.
arr = poisson_arrivals(3.0, 50_000.0, rng)
window_counts = np.histogram(arr, bins=np.arange(0, 50_001))[0]
assert abs(window_counts.mean() - 3.0) < 0.03
assert abs(window_counts.var() - 3.0) < 0.08                     # mean = variance
assert abs(np.mean(window_counts == 0) - math.exp(-3)) < 0.004
assert abs(np.corrcoef(window_counts[:-1], window_counts[1:])[0, 1]) < 0.015

# Definition 3 implies definition 2: Bernoulli slots of width 0.001 give exponential gaps.
slot_hits = np.flatnonzero(rng.random(4_000_000) < 3.0 * 0.001) * 0.001
slot_gaps = np.diff(slot_hits)
assert abs(slot_gaps.mean() - 1 / 3) < 0.01
assert abs(slot_gaps.std() - 1 / 3) < 0.01                       # exponential: sd = mean
assert abs(np.mean(slot_gaps > 1.0) - math.exp(-3)) < 0.005

# Superposition: rates add, and each merged arrival is from stream 1 with probability 2/7.
s1, s2 = poisson_arrivals(2.0, 20_000.0, rng), poisson_arrivals(5.0, 20_000.0, rng)
merged_gaps = np.diff(np.sort(np.concatenate([s1, s2])))
assert abs(merged_gaps.mean() - 1 / 7) < 0.002 and abs(merged_gaps.std() - 1 / 7) < 0.002
assert abs(len(s1) / (len(s1) + len(s2)) - 2 / 7) < 0.005

# Thinning: keep 30% of a rate-3 stream. Kept and dropped are independent Poisson streams.
keep = rng.random(len(arr)) < 0.3
kept_gaps = np.diff(arr[keep])
assert abs(kept_gaps.mean() - 1 / 0.9) < 0.02 and abs(kept_gaps.std() - 1 / 0.9) < 0.02
kept_counts = np.histogram(arr[keep], bins=np.arange(0, 50_001))[0]
drop_counts = np.histogram(arr[~keep], bins=np.arange(0, 50_001))[0]
assert abs(np.corrcoef(kept_counts, drop_counts)[0, 1]) < 0.015


def inspect(arrival_times, n_probes, rng):
    """Show up at random moments. Returns (mean wait, mean length of the gap landed in)."""
    probes = rng.uniform(arrival_times[0], arrival_times[-1], size=n_probes)
    nxt = np.searchsorted(arrival_times, probes)
    return (arrival_times[nxt] - probes).mean(), (arrival_times[nxt] - arrival_times[nxt - 1]).mean()


def mean_wait_formula(mean_gap, var_gap):
    return (var_gap + mean_gap**2) / (2 * mean_gap)


n_bus = 200_000
bus_schedules = {
    "regular": (np.full(n_bus, 10.0), 0.0),
    "5 or 15": (rng.choice([5.0, 15.0], size=n_bus), 25.0),
    "poisson": (rng.exponential(10.0, size=n_bus), 100.0),
}
bus_waits = {}
for name, (gaps, var_gap) in bus_schedules.items():
    wait, landed = inspect(gaps.cumsum(), 200_000, rng)
    bus_waits[name] = wait
    assert abs(wait / mean_wait_formula(10.0, var_gap) - 1) < 0.02
    assert abs(landed / (2 * mean_wait_formula(10.0, var_gap)) - 1) < 0.02
assert round(bus_waits["regular"]) == 5 and round(bus_waits["poisson"]) == 10
assert mean_wait_formula(10.0, 25.0) == 6.25

# Non-homogeneous process by thinning: rate 10 + 8 sin(2 pi t / 24) per hour, 2000 days.
cand = poisson_arrivals(18.0, 24.0 * 2000, rng)
real = cand[rng.random(len(cand)) < (10 + 8 * np.sin(2 * math.pi * cand / 24)) / 18]
morning = np.histogram(real[(real % 24) < 6] // 24, bins=np.arange(0, 2001))[0]
expected_morning = 60 + 8 * 24 / (2 * math.pi)                   # integral of the rate over [0, 6]
assert abs(morning.mean() / expected_morning - 1) < 0.01
assert abs(morning.var() / expected_morning - 1) < 0.1           # still Poisson: variance = mean
```

## Continuous-time Markov chains

### Holding times must be exponential

A discrete-time Markov chain moves on a clock tick. Many systems do not: a machine runs until it fails, a queue sits at length 3 until someone arrives or leaves. A **continuous-time Markov chain** (CTMC) is a process on a discrete set of states that stays in each state for a random time and then jumps, such that the future depends only on the current state.

That last clause is stronger than it looks. "Only on the current state" means not on how long the process has already been there either. If the chain has sat in state $i$ for 5 minutes, the remaining time must have the same distribution as when it first arrived:

$$
P(\text{stay} > s + t \mid \text{stay} > s) = P(\text{stay} > t) .
$$

This is memorylessness, and the [exponential is the only continuous distribution that has it](./distributions#exponential). So the Markov property *forces* the holding time in every state to be exponential. The rate may differ from state to state, but the shape may not. Model a service time as "always exactly 2 seconds" and the process is no longer Markov on the same states, because you would also need to know how long the job has been running.

### Rate matrices and the embedded jump chain

A CTMC is specified by rates. For $i \ne j$, $q_{ij} \ge 0$ is the rate of jumping from $i$ to $j$: over a tiny time $\delta$, the jump happens with probability about $q_{ij}\,\delta$. The **rate matrix** (or generator) $Q$ collects these, with diagonal entries $q_{ii} = -\sum_{j \ne i} q_{ij}$ so that **every row sums to 0**. Write $q_i = -q_{ii}$ for the total rate of leaving $i$.

The mechanics follow from competing exponentials. In state $i$, imagine one exponential alarm clock per destination, clock $j$ with rate $q_{ij}$. The first to ring decides the jump. The minimum of independent exponentials is exponential with the summed rate, and the winner is chosen in proportion to its rate, so:

- the holding time in $i$ is Exponential($q_i$), with mean $1/q_i$;
- the next state is $j$ with probability $q_{ij}/q_i$, independent of the holding time.

Those jump probabilities define an ordinary discrete-time Markov chain called the **embedded jump chain**: the sequence of states visited, with the timing thrown away. A CTMC is its jump chain plus an exponential stopwatch in each state.

**Worked example.** A server is Healthy (0), Degraded (1) or Down (2), with rates per day

$$
Q = \begin{pmatrix} -2 & 2 & 0 \\ 3 & -4 & 1 \\ 6 & 0 & -6 \end{pmatrix} .
$$

A healthy server degrades at rate 2, so it stays healthy for half a day on average. A degraded one leaves at rate 4 (mean stay a quarter day), recovering with probability $3/4$ and crashing with probability $1/4$. A down server is restored at rate 6 (mean 4 hours).

### Stationary distribution: balance the flows

Over a tiny time $\delta$ the chain behaves like a discrete chain with transition matrix $I + Q\delta$. A distribution $\pi$ is stationary when $\pi(I + Q\delta) = \pi$, that is

$$
\pi Q = 0, \qquad \sum_i \pi_i = 1 .
$$

Written out for state $j$, this is a **balance equation**: $\pi_j q_j = \sum_{i \ne j} \pi_i q_{ij}$. The left side is the long-run rate of jumps out of $j$ (fraction of time there, times the rate of leaving). The right side is the rate of jumps into $j$. In steady state, what flows out must equal what flows in. For an irreducible chain on finitely many states the solution exists, is unique, and $\pi_i$ is the long-run fraction of *time* spent in $i$. Periodicity, the nuisance of [discrete chains](./bayesian-inference#stationary-distributions), cannot occur, because the random holding times smear out any rhythm.

For the server, the equation for Down reads $6\pi_2 = 1 \cdot \pi_1$, and for Healthy $2\pi_0 = 3\pi_1 + 6\pi_2$. So $\pi_1 = 6\pi_2$, $\pi_0 = 12\pi_2$, and normalizing gives $\pi = (12, 6, 1)/19$. The server is down $1/19 \approx 5.3\%$ of the time.

Time fractions are not visit fractions. The jump chain here has stationary distribution $\psi = (4, 4, 1)/9$: it visits Healthy and Degraded equally often. But each healthy visit lasts twice as long, so Healthy gets twice the time. In general $\pi_i \propto \psi_i / q_i$: weight each visit by its mean duration.

### Birth-death processes

A **birth-death process** is a CTMC on the states $0, 1, 2, \ldots$ that only moves between neighbors: up from $n$ at rate $\lambda_n$ (a birth) and down from $n$ at rate $\mu_n$ (a death). Queue lengths, population sizes and the number of working machines in a cluster all have this shape.

The balance equations collapse to something simple. Draw a cut between states $n$ and $n + 1$. In steady state the chain crosses the cut upward exactly as often as downward, since every up-crossing must be undone before the next one:

$$
\pi_n \lambda_n = \pi_{n+1}\, \mu_{n+1}
\quad\Longrightarrow\quad
\pi_n = \pi_0 \prod_{k=1}^{n} \frac{\lambda_{k-1}}{\mu_k} .
$$

Then $\pi_0$ is whatever makes the total 1. If the sum of the products is infinite, no stationary distribution exists: births outrun deaths and the state drifts to infinity. Every queueing formula in the next section is this product with a particular choice of $\lambda_n$ and $\mu_n$.

The smallest case has two states. A machine fails at rate $\lambda$ and is repaired at rate $\mu$, so $\pi_{\text{up}}\lambda = \pi_{\text{down}}\mu$ and its long-run availability is $\mu/(\lambda + \mu)$, the mean time to failure divided by the mean length of a full failure-repair cycle.

```python
def ctmc_stationary(Q):
    """Solve pi Q = 0 with sum(pi) = 1. O(n^3) time."""
    n = len(Q)
    A = np.vstack([Q.T, np.ones(n)])
    b = np.zeros(n + 1)
    b[-1] = 1.0
    return np.linalg.lstsq(A, b, rcond=None)[0]


def simulate_ctmc(Q, x0, n_jumps, rng):
    """Jump chain plus exponential holding times. Returns (fraction of time, fraction of visits)."""
    n = len(Q)
    leave = -np.diag(Q)
    jump = Q / leave[:, None]
    np.fill_diagonal(jump, 0.0)
    cum = [list(row) for row in jump.cumsum(axis=1)]
    u = rng.random(n_jumps)
    hold = rng.exponential(size=n_jumps)
    time_in, visits, x = np.zeros(n), np.zeros(n), x0
    for k in range(n_jumps):
        time_in[x] += hold[k] / leave[x]
        visits[x] += 1
        x = min(bisect.bisect_right(cum[x], u[k]), n - 1)
    return time_in / time_in.sum(), visits / n_jumps


Q_server = np.array([[-2.0, 2.0, 0.0],
                     [3.0, -4.0, 1.0],
                     [6.0, 0.0, -6.0]])
assert np.allclose(Q_server.sum(axis=1), 0.0)                    # rows of a rate matrix sum to 0
pi_server = ctmc_stationary(Q_server)
assert np.allclose(pi_server, np.array([12, 6, 1]) / 19)
time_frac, visit_frac = simulate_ctmc(Q_server, 0, 150_000, rng)
assert np.allclose(time_frac, pi_server, atol=0.01)              # fraction of TIME is pi
assert np.allclose(visit_frac, np.array([4, 4, 1]) / 9, atol=0.01)  # fraction of VISITS is psi
psi_over_q = visit_frac / -np.diag(Q_server)
assert np.allclose(psi_over_q / psi_over_q.sum(), pi_server, atol=0.01)


def birth_death_stationary(births, deaths):
    """births[n] = rate n -> n+1, deaths[n] = rate n+1 -> n. Product formula, O(n)."""
    weights = np.concatenate([[1.0], np.cumprod(np.asarray(births) / np.asarray(deaths))])
    return weights / weights.sum()


def birth_death_Q(births, deaths):
    n = len(births) + 1
    Q = np.zeros((n, n))
    for k in range(n - 1):
        Q[k, k + 1], Q[k + 1, k] = births[k], deaths[k]
    np.fill_diagonal(Q, -Q.sum(axis=1))
    return Q


bd_births, bd_deaths = [3.0, 2.0, 1.0, 0.5], [1.0, 2.0, 3.0, 4.0]
assert np.allclose(birth_death_stationary(bd_births, bd_deaths),
                   ctmc_stationary(birth_death_Q(bd_births, bd_deaths)))
# Two-state machine: fails at rate 0.01 per hour, repaired at rate 0.5 per hour.
assert np.isclose(birth_death_stationary([0.5], [0.01])[1], 0.5 / 0.51)
```

## Queueing theory

A queue forms whenever work arrives at random and the server has finite speed. The surprise of the subject is how badly a system behaves *before* it is overloaded: a server that is busy 90% of the time already makes the average job wait many times its own length. This section derives that from the birth-death formula.

### Vocabulary and Kendall notation

- The **arrival rate** $\lambda$ is the average number of jobs arriving per unit time.
- The **service rate** $\mu$ is the average number of jobs one server completes per unit time when it is busy, so the mean service time is $E[S] = 1/\mu$.
- **Utilization** is the fraction of the system's capacity that the arriving work demands: $\rho = \lambda/\mu$ for one server, $\rho = \lambda/(c\mu)$ for $c$ servers. A queue that does not drop work is stable only if $\rho < 1$.

Four averages describe performance: $L$, the mean number of jobs in the system (waiting or in service); $L_q$, the mean number waiting; $W$, the mean time a job spends in the system (its response time); and $W_q$, the mean time it waits before service starts. Always $W = W_q + 1/\mu$.

**Kendall notation** names a queue as A/S/c: the arrival process, the service-time distribution and the number of servers. M stands for Markov (memoryless): Poisson arrivals, or exponential service times. D means deterministic and G means general (any distribution). So M/M/1 is Poisson arrivals, exponential service, one server; M/G/1 allows any service distribution; M/M/c has $c$ servers sharing one queue. An optional fourth symbol gives the capacity: M/M/1/K holds at most $K$ jobs and rejects the rest.

### The M/M/1 queue, derived

Let $N(t)$ be the number of jobs in the system. Arrivals are Poisson, so from any state $N$ rises by 1 at rate $\lambda$. Service is exponential, so whenever the server is busy $N$ falls by 1 at rate $\mu$. Both are memoryless, so $N(t)$ is a birth-death process with $\lambda_n = \lambda$ and $\mu_n = \mu$.

<figure>
<svg viewBox="0 0 360 132" width="360" role="img" aria-label="Birth-death chain for the M/M/1 queue. States 0, 1, 2, 3 and onward in a row. Each state has an arrow to the next state labeled lambda and an arrow back to the previous state labeled mu.">
  <defs><marker id="sp-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.4">
    <circle cx="44" cy="66" r="20"/><circle cx="124" cy="66" r="20"/><circle cx="204" cy="66" r="20"/><circle cx="284" cy="66" r="20"/>
    <path d="M58 51 Q84 28 110 51" marker-end="url(#sp-arr)"/>
    <path d="M138 51 Q164 28 190 51" marker-end="url(#sp-arr)"/>
    <path d="M218 51 Q244 28 270 51" marker-end="url(#sp-arr)"/>
    <path d="M298 51 Q317 34 334 48" marker-end="url(#sp-arr)"/>
    <path d="M110 81 Q84 104 58 81" marker-end="url(#sp-arr)"/>
    <path d="M190 81 Q164 104 138 81" marker-end="url(#sp-arr)"/>
    <path d="M270 81 Q244 104 218 81" marker-end="url(#sp-arr)"/>
    <path d="M334 84 Q317 98 298 81" marker-end="url(#sp-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="44" y="71">0</text><text x="124" y="71">1</text><text x="204" y="71">2</text><text x="284" y="71">3</text><text x="344" y="71">. . .</text>
    <text x="84" y="30">λ</text><text x="164" y="30">λ</text><text x="244" y="30">λ</text>
    <text x="84" y="114">μ</text><text x="164" y="114">μ</text><text x="244" y="114">μ</text>
  </g>
</svg>
<figcaption>The M/M/1 queue as a birth-death chain on the number of jobs in the system. Arrivals push right at rate λ, completions push left at rate μ.</figcaption>
</figure>

The cut equation $\pi_n \lambda = \pi_{n+1}\mu$ says each state is $\rho$ times as likely as the one before it, so $\pi_n = \pi_0 \rho^n$. The geometric series $\sum_n \rho^n = 1/(1 - \rho)$ converges only when $\rho < 1$, and then $\pi_0 = 1 - \rho$:

$$
\pi_n = (1 - \rho)\,\rho^n, \qquad n = 0, 1, 2, \ldots
$$

The number in the system is geometric. Three results follow.

**The server is idle with probability $1 - \rho$**, so it is busy a fraction $\rho$ of the time. That is why $\rho$ is called utilization.

**Mean number in system.** The mean of this geometric distribution is

$$
L = \sum_{n \ge 0} n\,(1 - \rho)\,\rho^n = \frac{\rho}{1 - \rho} .
$$

**Mean time in system.** A Poisson arrival finds the system in its time-average state (arrivals in the next instant are independent of the past, so they cannot be biased toward busy or quiet moments; this property is known as PASTA, "Poisson arrivals see time averages"). An arriving job that finds $n$ jobs ahead of it must wait for $n$ service completions and then its own. The job in service is partway through, but by memorylessness its remaining time is a fresh Exponential($\mu$). So the mean time in system is

$$
W = \frac{E[N] + 1}{\mu} = \frac{1}{\mu}\left(\frac{\rho}{1 - \rho} + 1\right) = \frac{1}{\mu\,(1 - \rho)} = \frac{1}{\mu - \lambda} .
$$

Subtracting the job's own service time, $W_q = W - 1/\mu = \rho/(\mu - \lambda)$, which is $\rho/(1 - \rho)$ service times: the expression quoted in [Latency and throughput models](../inference-serving/latency-and-throughput#queueing-why-latency-explodes-near-capacity).

**Worked example.** Requests arrive at $\lambda = 8$ per second and the server completes $\mu = 10$ per second, so $\rho = 0.8$. On average $L = 0.8/0.2 = 4$ requests are in the system, and a request spends $W = 1/(10 - 8) = 0.5$ seconds there, of which only 0.1 seconds is service. The other 0.4 seconds is waiting behind other people's work, on a server that is idle a fifth of the time.

### The blow-up near full utilization

Everything is divided by $1 - \rho$, the *spare* capacity. Halving the spare capacity doubles the delay.

| Utilization $\rho$ | Jobs in system $L$ | Time in system $W$ | Wait $W_q$ |
|---|---|---|---|
| 0.50 | 1 | 2 | 1 |
| 0.70 | 2.33 | 3.33 | 2.33 |
| 0.80 | 4 | 5 | 4 |
| 0.90 | 9 | 10 | 9 |
| 0.95 | 19 | 20 | 19 |
| 0.99 | 99 | 100 | 99 |

Times are in units of the mean service time $1/\mu$. Going from 50% to 80% busy costs a factor of 2.5 in response time. Going from 90% to 99% costs a factor of 10 for a 10% gain in throughput.

<figure>
<svg viewBox="0 0 360 232" width="360" role="img" aria-label="Mean time in an M/M/1 system, in units of the mean service time, plotted against utilization. It is 2 at 50 percent, 5 at 80 percent, 10 at 90 percent and 20 at 95 percent, rising toward a vertical asymptote at 100 percent.">
  <g fill="none" stroke="currentColor">
    <path d="M44 22 L44 190 L340 190" stroke-width="1"/>
    <path d="M334 22 L334 190" stroke-width="1" stroke-dasharray="3 4" opacity="0.6"/>
    <path d="M44 190 L44 195 M189 190 L189 195 M276 190 L276 195 M305 190 L305 195 M334 190 L334 195 M39 150 L44 150 M39 110 L44 110 M39 70 L44 70 M39 30 L44 30" stroke-width="1"/>
    <polyline points="44.0,182.0 45.5,182.0 46.9,181.9 48.4,181.9 49.8,181.8 51.2,181.8 52.7,181.8 54.1,181.7 55.6,181.7 57.0,181.6 58.5,181.6 60.0,181.5 61.4,181.5 62.9,181.4 64.3,181.4 65.8,181.4 67.2,181.3 68.7,181.3 70.1,181.2 71.5,181.2 73.0,181.1 74.5,181.1 75.9,181.0 77.3,181.0 78.8,180.9 80.2,180.9 81.7,180.8 83.2,180.8 84.6,180.7 86.0,180.6 87.5,180.6 89.0,180.5 90.4,180.5 91.8,180.4 93.3,180.4 94.8,180.3 96.2,180.2 97.7,180.2 99.1,180.1 100.6,180.1 102.0,180.0 103.4,179.9 104.9,179.9 106.3,179.8 107.8,179.7 109.2,179.7 110.7,179.6 112.1,179.5 113.6,179.5 115.0,179.4 116.5,179.3 118.0,179.3 119.4,179.2 120.9,179.1 122.3,179.0 123.8,179.0 125.2,178.9 126.6,178.8 128.1,178.7 129.6,178.7 131.0,178.6 132.4,178.5 133.9,178.4 135.3,178.3 136.8,178.2 138.2,178.1 139.7,178.1 141.2,178.0 142.6,177.9 144.1,177.8 145.5,177.7 146.9,177.6 148.4,177.5 149.8,177.4 151.3,177.3 152.8,177.2 154.2,177.1 155.7,177.0 157.1,176.9 158.6,176.8 160.0,176.7 161.4,176.6 162.9,176.4 164.3,176.3 165.8,176.2 167.2,176.1 168.7,176.0 170.2,175.8 171.6,175.7 173.1,175.6 174.5,175.5 176.0,175.3 177.4,175.2 178.8,175.0 180.3,174.9 181.8,174.8 183.2,174.6 184.7,174.5 186.1,174.3 187.6,174.2 189.0,174.0 190.4,173.8 191.9,173.7 193.3,173.5 194.8,173.3 196.2,173.2 197.7,173.0 199.2,172.8 200.6,172.6 202.1,172.4 203.5,172.2 205.0,172.0 206.4,171.8 207.8,171.6 209.3,171.4 210.8,171.2 212.2,171.0 213.6,170.7 215.1,170.5 216.5,170.2 218.0,170.0 219.4,169.7 220.9,169.5 222.3,169.2 223.8,168.9 225.2,168.7 226.7,168.4 228.2,168.1 229.6,167.8 231.1,167.5 232.5,167.1 234.0,166.8 235.4,166.5 236.9,166.1 238.3,165.8 239.8,165.4 241.2,165.0 242.7,164.6 244.1,164.2 245.5,163.8 247.0,163.3 248.4,162.9 249.9,162.4 251.3,161.9 252.8,161.4 254.2,160.9 255.7,160.4 257.1,159.8 258.6,159.2 260.1,158.6 261.5,158.0 262.9,157.3 264.4,156.7 265.9,156.0 267.3,155.2 268.8,154.4 270.2,153.6 271.6,152.8 273.1,151.9 274.6,151.0 276.0,150.0 277.5,149.0 278.9,147.9 280.4,146.8 281.8,145.6 283.2,144.3 284.7,142.9 286.1,141.5 287.6,140.0 289.0,138.4 290.5,136.7 291.9,134.8 293.4,132.9 294.9,130.7 296.3,128.5 297.8,126.0 299.2,123.3 300.6,120.4 302.1,117.3 303.6,113.8 305.0,110.0 306.4,105.8 307.9,101.1 309.4,95.9 310.8,90.0 312.2,83.3 313.7,75.7 315.2,66.9 316.6,56.7 318.1,44.5 319.5,30.0" stroke-width="1.8"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <circle cx="189.0" cy="174.0" r="3"/>
    <circle cx="276.0" cy="150.0" r="3"/>
    <circle cx="305.0" cy="110.0" r="3"/>
    <circle cx="319.5" cy="30.0" r="3"/>
    <text x="189" y="165" text-anchor="middle">2</text><text x="268" y="144" text-anchor="end">5</text><text x="297" y="112" text-anchor="end">10</text><text x="312" y="34" text-anchor="end">20</text>
    <g text-anchor="middle"><text x="44" y="209">0</text><text x="189" y="209">0.5</text><text x="276" y="209">0.8</text><text x="305" y="209">0.9</text><text x="334" y="209">1</text><text x="170" y="227">utilization ρ</text></g>
    <g text-anchor="end"><text x="35" y="154">5</text><text x="35" y="114">10</text><text x="35" y="74">15</text><text x="35" y="34">20</text></g>
    <text x="52" y="30">mean time in system, in service times</text>
  </g>
</svg>
<figcaption>Mean time in an M/M/1 system against utilization. The curve is flat, then nearly vertical. Operating points are chosen on the flat part on purpose.</figcaption>
</figure>

Why does a server with spare capacity have a queue at all? Because both arrivals and service are random, and idle time cannot be saved up. When a burst arrives, work piles up. When a lull follows, the server catches up and then sits idle, and that idle capacity is lost. At $\rho$ near 1 there is almost no slack to clear a backlog, so each burst's backlog lingers long enough to be hit by the next burst. With perfectly regular arrivals and service (D/D/1) there would be no queue at any $\rho < 1$. **Queues are caused by variability, and amplified by utilization.**

### Little's law

**Little's law** says that for any system in steady state

$$
L = \lambda\, W :
$$

the average number of jobs inside equals the arrival rate times the average time each spends inside. For M/M/1, $\lambda W = \lambda/(\mu - \lambda) = \rho/(1 - \rho) = L$, as derived.

The law is far more general than M/M/1, and the reason is bookkeeping. Charge every job 1 dollar per second while it is in the system. Over a long time $T$, the system collects money at the rate of $N(t)$ dollars per second, for a total of $\int_0^T N(t)\,dt \approx L\,T$. Counted per job instead, about $\lambda T$ jobs pass through and each pays its own time in system, $W$ on average, for a total of $\lambda T\, W$. The two totals are the same money. Nothing in the argument used Poisson arrivals, exponential service, the number of servers, or the order of service. It needs only that the averages exist and that jobs are not created or lost inside the boundary.

You may draw the boundary anywhere:

- Around the waiting line only: $L_q = \lambda W_q$.
- Around the server only: the mean number in service is $\lambda \cdot E[S] = \rho$. Utilization is Little's law.
- Around a whole service: if 40 requests per second arrive and each takes 2.5 seconds on average, then $40 \times 2.5 = 100$ requests are in flight at any moment. That number sizes connection pools, thread pools and, for an LLM server, the memory needed for concurrent sequences.

It also works backward. If a dashboard shows 30 requests in flight and 200 arriving per second, the mean latency is $30/200 = 150$ ms, whether or not anyone measured latency.

### Tail latency versus the mean

The formulas so far are means, and users feel the tail (see [percentiles, not averages](../system-design/fundamentals#percentiles-not-averages)). For M/M/1 with first-come-first-served order, the whole distribution is known: the time in system is Exponential with rate $\mu - \lambda$. The reason is thinning in disguise. A job's time in system is a sum of $n + 1$ exponential service stages, where $n$ is geometric. A geometric number of Exp($\mu$) stages is the wait for the first *kept* arrival in a rate-$\mu$ Poisson process thinned with probability $1 - \rho$, which is Exponential($\mu(1 - \rho)$).

An exponential's quantiles are multiples of its mean: the $p$-quantile is $-\ln(1 - p)$ times $W$. So

$$
\text{p50} = 0.69\,W, \qquad \text{p99} = \ln(100)\,W \approx 4.6\,W, \qquad \text{p99.9} \approx 6.9\,W .
$$

In the worked example the mean is 0.5 seconds and the p99 is 2.3 seconds, 23 times the service time. And the tail blows up with utilization exactly as the mean does, from a higher starting point. Real service times are usually more variable than exponential, which makes the tail heavier still.

### An event-driven simulator

The simulator below keeps a clock and two pending events, the next arrival and the next departure, and always jumps to whichever is sooner. That is the standard design for simulating any queueing system: time advances from event to event, never in fixed ticks. It records the area under $N(t)$, so $L$ is measured as a time average and $W$ as a per-job average, independently, and Little's law can be checked and not assumed.

```python
def mm1_metrics(lam, mu):
    rho = lam / mu
    assert rho < 1, "unstable: no steady state"
    return {"rho": rho, "L": rho / (1 - rho), "W": 1 / (mu - lam),
            "Lq": rho**2 / (1 - rho), "Wq": rho / (mu - lam)}


def simulate_mm1(lam, mu, n_jobs, rng):
    """Event-driven M/M/1, first come first served. O(n_jobs) time."""
    t = 0.0
    next_arrival = rng.exponential(1 / lam)
    next_departure = math.inf
    in_system = deque()                       # arrival times; the head is the job in service
    area = 0.0                                # integral of N(t) dt
    time_in_state = [0.0] * 200
    responses = []
    n_arrivals = 0
    while len(responses) < n_jobs:
        t_next = min(next_arrival, next_departure)
        n = len(in_system)
        area += n * (t_next - t)
        time_in_state[min(n, 199)] += t_next - t
        t = t_next
        if next_arrival <= next_departure:    # an arrival
            in_system.append(t)
            n_arrivals += 1
            next_arrival = t + rng.exponential(1 / lam)
            if len(in_system) == 1:           # server was idle: start service now
                next_departure = t + rng.exponential(1 / mu)
        else:                                 # a departure
            responses.append(t - in_system.popleft())
            next_departure = t + rng.exponential(1 / mu) if in_system else math.inf
    return {"L": area / t, "W": float(np.mean(responses)), "lam": n_arrivals / t,
            "pi": np.array(time_in_state) / t, "responses": np.array(responses)}


theory = mm1_metrics(8.0, 10.0)
assert np.isclose(theory["L"], 4.0) and np.isclose(theory["W"], 0.5) and np.isclose(theory["Wq"], 0.4)
sim = simulate_mm1(8.0, 10.0, 200_000, rng)
assert abs(sim["L"] / theory["L"] - 1) < 0.05                    # L = rho / (1 - rho)
assert abs(sim["W"] / theory["W"] - 1) < 0.05                    # W = 1 / (mu - lam)
assert abs(sim["L"] / (sim["lam"] * sim["W"]) - 1) < 0.002       # Little's law, measured both ways
assert np.allclose(sim["pi"][:6], 0.2 * 0.8 ** np.arange(6), atol=0.01)   # pi_n = (1 - rho) rho^n
assert abs(sim["pi"][0] - 0.2) < 0.01                            # idle 20% of the time
assert abs(np.quantile(sim["responses"], 0.99) / (math.log(100) * 0.5) - 1) < 0.08   # p99 = 4.6 W
assert abs(np.quantile(sim["responses"], 0.5) / (math.log(2) * 0.5) - 1) < 0.05

# The table: time in system, in service times, is 1 / (1 - rho).
for rho_row, w_row in [(0.5, 2), (0.7, 3.33), (0.8, 5), (0.9, 10), (0.95, 20), (0.99, 100)]:
    assert abs(mm1_metrics(rho_row, 1.0)["W"] - w_row) < 0.01
```

### Many servers and pooling

With $c$ identical servers fed by one shared queue (M/M/c), the birth-death rates are $\lambda_n = \lambda$ and $\mu_n = \min(n, c)\,\mu$: completions happen faster when more servers are busy, up to $c$. Let $a = \lambda/\mu$ be the **offered load** (the average number of servers' worth of work arriving) and $\rho = a/c$. Running the product formula and summing the states with all servers busy gives the probability that an arriving job has to wait, the **Erlang C formula**:

$$
C(c, a) = \frac{\dfrac{a^c}{c!}\,\dfrac{1}{1 - \rho}}{\displaystyle\sum_{k=0}^{c-1} \frac{a^k}{k!} + \frac{a^c}{c!}\,\frac{1}{1 - \rho}},
\qquad
W_q = \frac{C(c, a)}{c\mu - \lambda}, \qquad W = W_q + \frac{1}{\mu} .
$$

For $c = 1$ it reduces to $C = \rho$ and $W_q = \rho/(\mu - \lambda)$, the M/M/1 result. Given that a job waits, its wait is exponential with rate $c\mu - \lambda$, the pooled spare capacity.

**Worked example: four servers, three ways.** Total arrivals $\lambda = 3.2$ per second, and each of four servers completes $\mu = 1$ per second, so $\rho = 0.8$ in every design.

| Design | Mean wait $W_q$ | Mean time in system $W$ |
|---|---|---|
| Four separate queues, random routing | 4.00 | 5.00 |
| One shared queue, four servers (M/M/4) | 0.75 | 1.75 |
| One server four times as fast | 1.00 | 1.25 |

With separate queues, thinning makes each server an independent M/M/1 at $\rho = 0.8$, and the answer is the table row from before. The shared queue cuts the wait by more than a factor of 5 with the same hardware and the same load. The reason is that separate queues waste capacity: it happens constantly that one server sits idle while a job waits in another server's line. A shared queue never idles a server while any job is waiting. This is the **pooling** effect, and it is why one line feeding many tellers beats one line per teller.

Pooling also gets stronger with scale. At the same 90% utilization, a job has to wait with probability 0.90 with 1 server, 0.67 with 10 servers and 0.22 with 100 servers. Random fluctuations in a big pool are small relative to its total capacity (the $\sqrt{n}$ law again), so big pools can run hotter. It is the statistical argument for shared clusters over per-team hardware.

The single fast server has the best mean time in system, because a job never runs at quarter speed, and the worst behavior when service times vary a lot: one huge job blocks everyone, whereas with four servers, short jobs slip past it. When a truly shared queue is impractical, sending each job to the shorter of two randomly chosen queues recovers most of the benefit.

### Service-time variability: the Pollaczek-Khinchine formula

Exponential service is a modeling convenience. For M/G/1, with Poisson arrivals and service times $S$ of *any* distribution, the mean wait is given by the **Pollaczek-Khinchine formula**:

$$
W_q = \frac{\lambda\, E[S^2]}{2\,(1 - \rho)} = \frac{\rho}{1 - \rho} \cdot E[S] \cdot \frac{1 + C_s^2}{2},
\qquad C_s^2 = \frac{\operatorname{Var}(S)}{E[S]^2} .
$$

$C_s^2$ is the squared coefficient of variation of the service time: 0 for constant service, 1 for exponential.

The derivation is three lines once you have the inspection paradox. An arriving job waits for the job in service to finish, plus a full service time for each job queued ahead. By PASTA it finds the server busy with probability $\rho$, and then the remaining service time has mean $E[S^2]/(2E[S])$, the length-biased formula. It finds $L_q = \lambda W_q$ jobs waiting (Little's law). So

$$
W_q = \rho \cdot \frac{E[S^2]}{2\,E[S]} + \lambda W_q \cdot E[S]
\quad\Longrightarrow\quad
W_q\,(1 - \rho) = \frac{\lambda\, E[S^2]}{2} .
$$

How to read it: the wait is the M/M/1 wait scaled by $(1 + C_s^2)/2$. **Variance hurts, at every utilization, and it multiplies the $1/(1 - \rho)$ blow-up.**

- Constant service ($C_s^2 = 0$) halves the wait compared with exponential service.
- A workload where 90% of jobs take 0.2 seconds and 10% take 8.2 seconds has mean 1 second and $C_s^2 = 5.76$. Its mean wait is 3.4 times the exponential case, and the many short jobs pay that wait, stuck behind the few long ones.

This is the quantitative reason to separate short and long work (different pools, priority for short jobs, shortest-job-first scheduling), to cap the length of any one unit of work, and to preempt. For LLM serving, where output lengths vary by orders of magnitude, it is why [continuous batching and scheduling](../inference-serving/batching-and-scheduling) does not make a short request wait for a long one to finish. When arrivals are also not Poisson, Kingman's approximation replaces $(1 + C_s^2)/2$ by $(C_a^2 + C_s^2)/2$, with $C_a^2$ the squared coefficient of variation of the gaps between arrivals: burstier arrivals hurt in the same way.

### Why real systems bound their queues

Every formula above assumed $\rho < 1$ and a queue that can grow without limit. Real load crosses 1, at least briefly, and then the steady-state theory has nothing to say because there is no steady state.

**Overload is a deterministic backlog.** With $\lambda > \mu$ the queue grows at rate $\lambda - \mu$. A service that handles 100 requests per second and receives 110 for an hour ends the hour with 36,000 requests queued, and the newest has six minutes of work ahead of it. If traffic then falls to 80 per second, draining takes another $36{,}000 / 20 = 1800$ seconds. A short overload buys a long recovery.

**Clients do not wait.** A user or calling service gives up after a timeout. A request that has been queued longer than its client's timeout still gets served, for nobody. Past that point the server is at 100% utilization and 0% useful work. Worse, clients retry, which raises $\lambda$ exactly when the system can least afford it.

The remedies all make the queue finite on purpose:

- **Bounded queues.** In M/M/1/K the birth-death chain stops at $K$, so $\pi_n \propto \rho^n$ for $n \le K$ and an arrival is rejected with probability $\pi_K = (1 - \rho)\rho^K / (1 - \rho^{K+1})$. A stationary distribution now exists at *any* load, the wait is at most about $K$ service times, and rejected clients learn immediately that they should go elsewhere. With $K = 10$ this drops 5% of requests at $\rho = 0.9$ and 19% at $\rho = 1.2$, and everyone admitted gets a bounded delay.
- **Admission control and rate limiting.** Reject or shed work at the door when the queue or the estimated wait exceeds a threshold, and cap each client's rate ([rate limiting](../system-design/fundamentals#rate-limiting), [admission control](../inference-serving/batching-and-scheduling#admission-control) for LLM servers).
- **Deadlines and timeouts.** Carry the client's deadline with the request and drop it once the deadline has passed, at dequeue time, before spending service on it.
- **Backoff with jitter and retry budgets**, so that retries do not synchronize into bursts or multiply the load.
- **Headroom.** Plan capacity for a utilization on the flat part of the curve, and add servers before the knee, not after.

```python
def erlang_c(c, a):
    """Probability an arrival must wait in M/M/c with offered load a = lam / mu. O(c)."""
    rho = a / c
    assert rho < 1
    tail = a**c / math.factorial(c) / (1 - rho)
    return tail / (sum(a**k / math.factorial(k) for k in range(c)) + tail)


def mmc_metrics(lam, mu, c):
    wq = erlang_c(c, lam / mu) / (c * mu - lam)
    return {"Wq": wq, "W": wq + 1 / mu}


assert np.isclose(erlang_c(1, 0.8), 0.8)                         # c = 1 is M/M/1
assert np.isclose(mmc_metrics(0.8, 1.0, 1)["W"], mm1_metrics(0.8, 1.0)["W"])
# Erlang C is the birth-death product formula: P(all 4 servers busy), truncated far out.
pi_mm4 = birth_death_stationary([3.2] * 400, [min(n, 4) * 1.0 for n in range(1, 401)])
assert np.isclose(pi_mm4[4:].sum(), erlang_c(4, 3.2))
assert round(mmc_metrics(3.2, 1.0, 4)["Wq"], 2) == 0.75
assert round(mm1_metrics(3.2, 4.0)["W"], 2) == 1.25              # one server, four times as fast
assert [round(erlang_c(c, 0.9 * c), 2) for c in (1, 10, 100)] == [0.9, 0.67, 0.22]


def fcfs_waits(arrival_times, service_times, c):
    """Time each job waits before service with c servers and one FCFS queue. O(n log c)."""
    free_at = [0.0] * c
    waits = np.empty(len(arrival_times))
    for k, (a, s) in enumerate(zip(arrival_times.tolist(), service_times.tolist())):
        start = max(a, heapq.heappop(free_at))                   # earliest-free server takes the job
        heapq.heappush(free_at, start + s)
        waits[k] = start - a
    return waits


# Pooling: the same arrivals and the same jobs, shared queue versus four random queues.
pool_arr = poisson_arrivals(3.2, 50_000.0, rng)
pool_svc = rng.exponential(1.0, size=len(pool_arr))
shared_wq = fcfs_waits(pool_arr, pool_svc, 4).mean()
route = rng.integers(0, 4, size=len(pool_arr))
split_wq = np.concatenate([fcfs_waits(pool_arr[route == j], pool_svc[route == j], 1)
                           for j in range(4)]).mean()
assert abs(shared_wq / 0.7455 - 1) < 0.08                        # Erlang C
assert abs(split_wq / 4.0 - 1) < 0.10                            # four M/M/1 queues at rho = 0.8
assert split_wq > 4.5 * shared_wq


def pk_wait(lam, mean_s, var_s):
    """Pollaczek-Khinchine mean wait in queue for M/G/1."""
    return lam * (var_s + mean_s**2) / (2 * (1 - lam * mean_s))


mg1_arr = poisson_arrivals(0.8, 250_000.0, rng)
n_mg1 = len(mg1_arr)
mg1_services = {
    "constant": (np.ones(n_mg1), 0.0),
    "exponential": (rng.exponential(1.0, size=n_mg1), 1.0),
    "mixed": (np.where(rng.random(n_mg1) < 0.9, 0.2, 8.2), 5.76),
}
mg1_wq = {}
for name, (svc, var_s) in mg1_services.items():
    assert abs(svc.mean() - 1.0) < 0.02                          # all three have mean 1
    mg1_wq[name] = fcfs_waits(mg1_arr, svc, 1).mean()
    assert abs(mg1_wq[name] / pk_wait(0.8, 1.0, var_s) - 1) < 0.08
assert np.isclose(pk_wait(0.8, 1.0, 1.0), mm1_metrics(0.8, 1.0)["Wq"])   # exponential recovers M/M/1
assert np.isclose(pk_wait(0.8, 1.0, 0.0), 2.0) and np.isclose(pk_wait(0.8, 1.0, 5.76), 13.52)
assert mg1_wq["constant"] < mg1_wq["exponential"] < mg1_wq["mixed"]


def mm1k_blocking(rho, K):
    weights = rho ** np.arange(K + 1)
    return weights[-1] / weights.sum()


assert round(mm1k_blocking(0.9, 10), 3) == 0.051
assert round(mm1k_blocking(1.2, 10), 3) == 0.193                 # stable even when overloaded
assert np.isclose(mm1k_blocking(0.9, 10), birth_death_stationary([0.9] * 10, [1.0] * 10)[-1])
```

## Martingales

### Fair games, formally

A **martingale** is a process whose expected next value, given everything seen so far, is its current value:

$$
E[M_{n+1} \mid M_0, M_1, \ldots, M_n] = M_n .
$$

(More generally the conditioning is on all information available at time $n$, and $E\lvert M_n \rvert$ must be finite.) Think of $M_n$ as your fortune after $n$ rounds of a game. The definition says the game is fair at every moment and from every position: whatever has happened, your expected gain on the next round is zero. Taking expectations of both sides repeatedly gives $E[M_n] = E[M_0]$ for every fixed $n$.

A martingale is not the same as a Markov chain and not the same as independent increments. The increments can depend on the past in complicated ways (you may choose your bet size using the whole history), as long as their conditional mean is zero.

Three examples, each a pattern that recurs.

- **Sums of fair bets.** The symmetric random walk $S_n$ is a martingale, since $E[S_n + X_{n+1} \mid \text{past}] = S_n + 0$. So is $S_n^2 - n$: expanding, $E[(S_n + X_{n+1})^2 \mid \text{past}] = S_n^2 + 2S_n \cdot 0 + 1$, so $S_n^2$ grows by exactly 1 per step on average, and subtracting $n$ removes that drift.
- **A likelihood ratio.** Data $x_1, x_2, \ldots$ come independently from density $p$. Someone proposes a different density $q$, and tracks $L_n = \prod_{i \le n} q(x_i)/p(x_i)$. Each new factor has mean $\int \frac{q(x)}{p(x)}\,p(x)\,dx = \int q = 1$ under $p$, so $L_n$ is a martingale with $E[L_n] = 1$. Under the true model the evidence for the wrong one is a fair game, and this is the basis of sequential tests that stay valid however often you look at the data.
- **A running conditional expectation.** Fix any random quantity $Y$ that will be revealed in the future, and let $M_n = E[Y \mid \text{information at time } n]$, your best forecast so far. Then $M_n$ is a martingale by the tower rule: today's forecast of tomorrow's forecast is today's forecast. If your forecasts drift predictably, they were not best forecasts. This construction is called a Doob martingale.

### The optional stopping theorem

Fixed times cannot beat a fair game. Can a clever *stopping rule*? A **stopping time** is a random time $T$ whose occurrence can be decided from the information available at that moment: "stop the first time I am 10 dollars ahead" qualifies, "stop one round before my fortune peaks" does not, because it requires seeing the future.

**Optional stopping theorem.** Let $M_n$ be a martingale and $T$ a stopping time. Then $E[M_T] = E[M_0]$ provided any one of these holds:

1. $T$ is bounded: there is a fixed $n$ with $T \le n$ always.
2. $E[T]$ is finite and the increments $\lvert M_{n+1} - M_n \rvert$ are bounded by a constant.
3. $T$ is finite with probability 1 and $\lvert M_n \rvert$ is bounded by a constant up to time $T$.

No stopping rule that respects one of these conditions changes the expected outcome of a fair game. The conditions are not decoration, as the doubling strategy will show.

**Gambler's ruin again.** Let the symmetric walk start at 0 and stop at $T$, the first time it hits $-a$ or $+b$. Up to $T$ the walk is trapped in $[-a, b]$, so condition 3 applies to $S_n$:

$$
0 = E[S_T] = b \cdot P(\text{hit } b) - a \cdot \bigl(1 - P(\text{hit } b)\bigr)
\quad\Longrightarrow\quad
P(\text{hit } b \text{ first}) = \frac{a}{a + b} .
$$

One line, no recurrence. Now use the second martingale, $S_n^2 - n$ (a short limiting argument justifies stopping it):

$$
0 = E[S_T^2 - T] \quad\Longrightarrow\quad E[T] = E[S_T^2] = b^2 \cdot \frac{a}{a + b} + a^2 \cdot \frac{b}{a + b} = ab .
$$

With $i$ dollars and a target of $N$, set $a = i$ and $b = N - i$: you win with probability $i/N$ after $i(N - i)$ bets on average, matching the first-step equations. For the unfair game, $(q/p)^{S_n}$ is a martingale (its one-step factor has mean $p \cdot \frac{q}{p} + q \cdot \frac{p}{q} = 1$), and optional stopping on it yields the $(1 - r^i)/(1 - r^N)$ formula.

### Why doubling strategies fail

The classic system: bet 1 dollar on a fair coin. If you lose, double the bet. Stop at the first win. After $k$ losses and then a win you have lost $1 + 2 + \cdots + 2^{k-1} = 2^k - 1$ and won $2^k$, so you finish exactly 1 dollar ahead, and a win comes eventually with probability 1. A fair game, and a guaranteed profit?

The stopping time is legitimate and finite, with $E[T] = 2$. But the theorem's conditions all fail: $T$ is not bounded, the bets are not bounded, and your fortune before the win is not bounded. And indeed $E[M_T] = 1 \ne 0$. The price is hidden in what you must be able to lose first. Your debt just before the winning flip is $2^{T-1} - 1$, whose expectation is $\sum_{k \ge 1} 2^{-k}(2^{k-1} - 1) = \infty$. The strategy needs unlimited credit and unlimited table stakes.

Put any limit on it and fairness returns exactly. With a bankroll that covers $k$ bets, $2^k - 1$ dollars, you win 1 dollar with probability $1 - 2^{-k}$ and lose the whole bankroll with probability $2^{-k}$:

$$
E[\text{gain}] = 1 \cdot (1 - 2^{-k}) - (2^k - 1) \cdot 2^{-k} = 0 .
$$

Doubling does not create an edge. It reshapes a fair bet into many small wins and one rare ruinous loss. Any strategy that "always works in backtests" by adding to losing positions has this shape.

### Azuma-Hoeffding

[Hoeffding's inequality](./probability#concentration-markov-chebyshev-and-hoeffding) bounds the tail of a sum of independent bounded variables. Its proof never really uses independence, only that each new term has conditional mean zero. So it extends to martingales.

**Azuma-Hoeffding inequality.** If $M_n$ is a martingale with bounded steps, $\lvert M_i - M_{i-1} \rvert \le c_i$, then for every $t > 0$

$$
P(M_n - M_0 \ge t) \le \exp\!\left(-\frac{t^2}{2 \sum_{i=1}^{n} c_i^2}\right),
$$

and the same bound holds for the lower tail. For the $\pm 1$ walk, $c_i = 1$ and the bound is $e^{-t^2/2n}$, exactly what Hoeffding gives for $n$ variables in an interval of width 2. A martingale with steps of size at most $c$ strays at most a few multiples of $c\sqrt{n}$ from where it started, however cleverly its increments depend on the past.

The usual way to apply it is through a Doob martingale. If a function of $n$ independent inputs changes by at most $c_i$ when input $i$ alone changes, reveal the inputs one at a time; the running conditional expectation is a martingale with bounded steps, so the function concentrates around its mean. That is how concentration is proved for quantities that are not sums at all, such as the generalization gap of a learning algorithm or the regret of a bandit strategy whose choices depend on its own past.

```python
# Optional stopping on the 20,000 walks from earlier: exit the interval (-5, 7).
a_exit, b_exit = 5, 7
outside = (walk_paths <= -a_exit) | (walk_paths >= b_exit)
assert outside.any(axis=1).mean() > 0.9999                       # 400 steps is plenty
exit_step = outside.argmax(axis=1)
exit_value = walk_paths[np.arange(len(walk_paths)), exit_step]
assert abs(np.mean(exit_value == b_exit) - a_exit / (a_exit + b_exit)) < 0.01   # a / (a + b)
assert abs(exit_value.mean()) < 0.1                              # E[S_T] = 0
assert abs((exit_step + 1).mean() / (a_exit * b_exit) - 1) < 0.02   # E[T] = a b

# Likelihood ratio of N(0.5, 1) against the truth N(0, 1): mean 1 at every n, yet it collapses.
x_null = rng.standard_normal(size=(200_000, 40))
lr_paths = np.exp((0.5 * x_null - 0.125).cumsum(axis=1))
assert abs(lr_paths[:, 9].mean() - 1.0) < 0.03                   # E[L_10] = 1
assert np.median(lr_paths[:, -1]) < 0.01                         # the typical path heads to 0
assert np.mean(lr_paths.max(axis=1) >= 20) <= 1 / 20             # it rarely ever reaches 20


def doubling_expected_gain(k):
    """Exact expected gain of 'double until you win' with a bankroll of 2^k - 1."""
    return 1 * (1 - 2.0**-k) - (2**k - 1) * 2.0**-k


assert all(doubling_expected_gain(k) == 0 for k in range(1, 40))

# The same thing by simulation, bankroll 2^6 - 1 = 63: usually +1, occasionally -63.
first_win = rng.geometric(0.5, size=400_000)                     # flip on which the first win comes
gain = np.where(first_win <= 6, 1, -63)
assert abs(gain.mean()) < 0.05
assert abs(np.mean(gain == 1) - (1 - 2.0**-6)) < 0.001

# Azuma-Hoeffding for a martingale whose bet size depends on its own past (steps bounded by 1).
coin = rng.choice([-1.0, 1.0], size=(20_000, 400))
fortune = np.zeros(20_000)
for step_k in range(400):
    bet = np.where(fortune < 0, 1.0, 0.5)                        # bet more when behind
    fortune += bet * coin[:, step_k]
assert abs(fortune.mean()) < 0.3                                 # still a fair game
for t_dev in (20, 40, 60):
    assert np.mean(fortune >= t_dev) <= math.exp(-t_dev**2 / (2 * 400))
    assert np.mean(S_end >= t_dev) <= math.exp(-t_dev**2 / (2 * 400))
```

## Brownian motion

### The random walk, zoomed out

Look at a random walk from far away. Take steps every $1/n$ seconds instead of every second, and make each step $1/\sqrt{n}$ instead of 1, so that the position at time $t$ is

$$
W^{(n)}_t = \frac{S_{\lfloor nt \rfloor}}{\sqrt{n}} .
$$

The scaling is forced by the $\sqrt{n}$ law: by time $t$ the walk has taken $nt$ steps, its variance is $nt$, and dividing by $\sqrt{n}$ leaves variance $t$, whatever $n$ is. Any other scaling would collapse to zero or blow up. As $n \to \infty$ the jagged staircase converges, as a whole random path and not just at one time, to a limiting process. That limit is **Brownian motion**, also called the Wiener process, and the convergence statement is **Donsker's theorem**. It is the central limit theorem for entire paths, and like the CLT it is universal: the limit is the same for any step distribution with mean 0 and variance 1. Coin flips, dice or Gaussian steps all blur into the same thing.

### Defining properties

Standard Brownian motion $W_t$ is the process with:

1. $W_0 = 0$.
2. **Independent increments**: changes over disjoint time intervals are independent.
3. **Gaussian increments**: $W_t - W_s \sim \mathcal{N}(0,\, t - s)$ for $s < t$. The variance is the elapsed time.
4. **Continuous paths**: $t \mapsto W_t$ has no jumps.

Each is inherited from the walk: independent steps, the CLT, and steps that shrink to nothing. Consequences worth knowing: $E[W_t] = 0$, $\operatorname{Var}(W_t) = t$, and for $s < t$, $\operatorname{Cov}(W_s, W_t) = s$, the length of the shared history (write $W_t = W_s + (W_t - W_s)$ and use independence). Brownian motion is a martingale, it is a Markov process, and the reflection principle carries over exactly: $P(\max_{s \le t} W_s \ge a) = 2\,P(W_t \ge a)$.

### Continuous but nowhere smooth

Over a short time $h$, a smooth function changes by about $f'(t)\,h$: proportional to $h$. Brownian motion changes by $W_{t+h} - W_t \sim \mathcal{N}(0, h)$, which has typical size $\sqrt{h}$. For small $h$, $\sqrt{h}$ is enormously larger than $h$. The path is continuous, since $\sqrt{h} \to 0$, but the slope $(W_{t+h} - W_t)/h$ has typical size $1/\sqrt{h}$, which diverges. With probability 1 a Brownian path has no derivative at any point. Zoom in on it and it looks exactly as rough as before; it never straightens out the way a smooth curve does.

One consequence: its length is infinite. Chop $[0, T]$ into $n$ pieces. The sum of the absolute changes is about $n \cdot \sqrt{T/n} = \sqrt{nT}$, which grows without bound as the mesh is refined.

### Quadratic variation

Sum the *squared* changes instead:

$$
\sum_{k=0}^{n-1} \bigl(W_{t_{k+1}} - W_{t_k}\bigr)^2, \qquad t_k = kT/n .
$$

Each term has mean $T/n$ (the variance of the increment) and variance $2(T/n)^2$ (the variance of a squared Gaussian). The $n$ terms are independent, so the sum has mean $T$ and variance $2T^2/n$, which goes to 0. The sum is not random in the limit: it equals $T$ on every path. This is the **quadratic variation** of Brownian motion. For a smooth function the same sum is about $n \cdot (f' \, T/n)^2 \to 0$.

The informal shorthand is

$$
(dW)^2 = dt .
$$

It is a statement about sums, not about a single increment: one squared increment is random, but add up many and the randomness averages out by the law of large numbers, leaving exactly the elapsed time. This one rule is what makes calculus with Brownian motion different from ordinary calculus. In a Taylor expansion you normally discard second-order terms because $(dx)^2$ is negligible next to $dx$. Here the second-order term $(dW)^2$ is of size $dt$, first order, and must be kept.

### Geometric Brownian motion

Brownian motion can go negative and has additive noise, which is wrong for quantities that change by percentages, such as prices. **Geometric Brownian motion** is the process $S_t = S_0 \exp\bigl((\mu - \tfrac{1}{2}\sigma^2)\,t + \sigma W_t\bigr)$: its logarithm is a Brownian motion with drift, so $S_t$ is [log-normal](./distributions#log-normal), always positive, and its percentage changes over disjoint intervals are independent. Its mean is $S_0 e^{\mu t}$, but its median is $S_0 e^{(\mu - \sigma^2/2)t}$. With $\mu = 0.05$ and $\sigma = 0.4$ the average grows 5% a year while the typical path *shrinks* 3% a year; the mean is carried by rare large paths. The $-\sigma^2/2$ is the first appearance of the $(dW)^2 = dt$ correction, derived below.

```python
def brownian_paths(n_paths, n_steps, T, rng):
    """W at times T/n, 2T/n, ..., T, built from independent N(0, dt) increments."""
    dW = rng.normal(0.0, math.sqrt(T / n_steps), size=(n_paths, n_steps))
    return dW.cumsum(axis=1), dW


W, dW = brownian_paths(20_000, 500, 2.0, rng)
assert abs(W[:, -1].var() / 2.0 - 1) < 0.03                      # Var(W_t) = t
assert abs(np.mean(W[:, 124] * W[:, -1]) / 0.5 - 1) < 0.05       # Cov(W_0.5, W_2) = 0.5
assert abs(np.corrcoef(W[:, 124], W[:, -1] - W[:, 124])[0, 1]) < 0.02   # independent increments

# Quadratic variation concentrates on T; total variation grows like sqrt(n).
qv = (dW**2).sum(axis=1)
assert abs(qv.mean() - 2.0) < 0.01 and abs(qv.var() / (2 * 2.0**2 / 500) - 1) < 0.05
tv_fine = np.abs(dW).sum(axis=1).mean()
tv_coarse = np.abs(dW.reshape(20_000, 125, 4).sum(axis=2)).sum(axis=1).mean()   # same paths, 4x coarser
assert abs(tv_fine / tv_coarse - 2.0) < 0.02                     # 4x finer mesh: twice the length

# Donsker: the rescaled coin-flip walk has the Brownian running maximum, 2 P(W_1 >= a).
walk_max = walk_paths.max(axis=1) / math.sqrt(400)
assert abs(np.mean(walk_max >= 1.0) - 2 * (1 - normal_cdf(1.0))) < 0.02
assert abs(np.mean(W.max(axis=1) >= 1.5) - 2 * (1 - normal_cdf(1.5 / math.sqrt(2.0)))) < 0.02

# Geometric Brownian motion at t = 4 with mu = 0.05, sigma = 0.4: mean up, median down.
gbm = np.exp((0.05 - 0.5 * 0.4**2) * 4 + 0.4 * rng.normal(0, 2.0, size=400_000))
assert abs(gbm.mean() / math.exp(0.05 * 4) - 1) < 0.01
assert abs(np.median(gbm) / math.exp(-0.03 * 4) - 1) < 0.01
```

## Stochastic differential equations

### Drift plus diffusion

An ordinary differential equation $dx = a(x)\,dt$ says: over a short time, move by the velocity times the time. A **stochastic differential equation** (SDE) adds a random kick on top:

$$
dX_t = \underbrace{a(X_t, t)\,dt}_{\text{drift}} + \underbrace{b(X_t, t)\,dW_t}_{\text{diffusion}} .
$$

Read it as a recipe for a tiny time step $h$: $X_{t+h} \approx X_t + a\,h + b\,\sqrt{h}\,Z$ with $Z$ a fresh standard normal. The drift is where the process tends to go; the diffusion coefficient $b$ is how hard it is shaken. Since paths of $W$ have no derivative, the equation is really shorthand for an integral equation, with the $dW$ integral defined (by Itô) as a limit of sums that evaluate $b$ at the *start* of each small interval. That convention is what makes the noise term a martingale: the kick cannot depend on itself.

### Itô's formula

How does a function of a diffusion move? Expand $f(X_t)$ to second order and apply $(dW)^2 = dt$. With $dX = a\,dt + b\,dW$, the square $(dX)^2 = b^2 (dW)^2 + \cdots = b^2\,dt$ to leading order, so

$$
df(X_t) = f'(X_t)\,dX_t + \tfrac{1}{2} f''(X_t)\,b^2\,dt
= \Bigl(a\,f' + \tfrac{1}{2} b^2 f''\Bigr)dt + b\,f'\,dW_t .
$$

This is **Itô's formula**: the ordinary chain rule plus an extra drift of $\tfrac{1}{2} b^2 f''$. Noise pushes a convex function up on average (Jensen's inequality, in differential form). The quickest check is $f(x) = x^2$ on $X = W$: $d(W^2) = 2W\,dW + dt$. The $dW$ term is a martingale with mean 0, so $E[W_t^2] = t$, as it must be. Ordinary calculus would have given $d(W^2) = 2W\,dW$ and the absurd $E[W_t^2] = 0$.

**Worked example: solving geometric Brownian motion.** Let $dS = \mu S\,dt + \sigma S\,dW$: growth and noise both proportional to the current level. Take $f(s) = \ln s$, so $f' = 1/s$ and $f'' = -1/s^2$, with $a = \mu S$ and $b = \sigma S$:

$$
d(\ln S) = \Bigl(\mu S \cdot \frac{1}{S} - \frac{1}{2}\sigma^2 S^2 \cdot \frac{1}{S^2}\Bigr)dt + \sigma S \cdot \frac{1}{S}\,dW
= \bigl(\mu - \tfrac{1}{2}\sigma^2\bigr)\,dt + \sigma\,dW .
$$

The right side has constant coefficients, so it integrates directly: $\ln S_t = \ln S_0 + (\mu - \tfrac{1}{2}\sigma^2)\,t + \sigma W_t$, the formula of the previous section. The $-\tfrac12\sigma^2$ is the Itô correction for the concave logarithm.

### The Ornstein-Uhlenbeck process

Brownian motion wanders off; its variance grows forever. Add a spring pulling it back toward a level $m$:

$$
dX_t = -\theta\,(X_t - m)\,dt + \sigma\,dW_t, \qquad \theta > 0 .
$$

This is the **Ornstein-Uhlenbeck (OU) process**, the simplest mean-reverting process and the continuous-time version of an AR(1) time series. The further it is from $m$, the harder the pull. Its mean obeys the noise-free equation and decays exponentially to $m$: $E[X_t] = m + (x_0 - m)\,e^{-\theta t}$. For the variance, take $m = 0$ and apply Itô's formula to $X^2$: $d(X^2) = (-2\theta X^2 + \sigma^2)\,dt + 2\sigma X\,dW$. Taking expectations kills the $dW$ term and leaves $v' = -2\theta v + \sigma^2$ for $v = E[X_t^2]$, whose solution starting from a fixed point is

$$
\operatorname{Var}(X_t) = \frac{\sigma^2}{2\theta}\bigl(1 - e^{-2\theta t}\bigr) \;\longrightarrow\; \frac{\sigma^2}{2\theta} .
$$

The equation is linear with Gaussian noise, so $X_t$ is Gaussian at every time, and the process settles into the **stationary distribution** $\mathcal{N}\bigl(m,\ \sigma^2/2\theta\bigr)$. The stationary variance is a balance: noise injects variance at rate $\sigma^2$, the spring removes it at rate $2\theta$ times the current variance. Stronger noise widens the cloud; a stiffer spring narrows it.

### Simulating with Euler-Maruyama

The recipe reading of an SDE is already an algorithm. The **Euler-Maruyama method** steps

$$
X_{k+1} = X_k + a(X_k, t_k)\,h + b(X_k, t_k)\,\sqrt{h}\,Z_k, \qquad Z_k \sim \mathcal{N}(0, 1) .
$$

It is Euler's method for ODEs (see [Numerical methods](./numerical-methods)) with a noise term scaled by $\sqrt{h}$, not $h$. Forgetting the square root is the most common bug. Each step costs one evaluation of $a$ and $b$, so $n$ steps cost $O(n)$ time per path. Accuracy is weaker than for ODEs: individual paths converge at rate $\sqrt{h}$ (strong order $1/2$), while expectations of smooth functions converge at rate $h$ (weak order 1). For the OU process the discretization error can be computed exactly, because the scheme is an AR(1) recursion $X_{k+1} = (1 - \theta h)X_k + \theta h\,m + \sigma\sqrt{h}\,Z_k$ with stationary variance $\sigma^2 / (2\theta - \theta^2 h)$: slightly too large, and correct as $h \to 0$.

### Langevin dynamics

Choose the drift to be the downhill direction of an energy function $U$ and fix the noise level at $\sqrt{2}$:

$$
dX_t = -\nabla U(X_t)\,dt + \sqrt{2}\,dW_t .
$$

This is **Langevin dynamics**, and its stationary density is $p(x) \propto e^{-U(x)}$. Sanity check with $U(x) = x^2 / 2s^2$: the equation is an OU process with $\theta = 1/s^2$ and $\sigma^2 = 2$, whose stationary variance $\sigma^2/2\theta = s^2$ is exactly that of $e^{-U}$. In general, drift alone would carry every particle to a minimum of $U$, noise alone would spread them without limit, and the two balance when particles are distributed as $e^{-U}$.

Turn it around: to sample from a density $p$, set $U = -\log p$. Discretizing gives the unadjusted Langevin algorithm,

$$
x_{k+1} = x_k + h\,\nabla \log p(x_k) + \sqrt{2h}\,Z_k ,
$$

which is **gradient ascent on the log-density with noise injected at each step**. Drop the noise and you get an optimizer that finds the mode. Keep it, at exactly this scale, and you get a sampler for the whole distribution. Like Metropolis-Hastings it needs $p$ only up to a constant, because the gradient of $\log p$ does not see the normalizer. The finite step size introduces a small bias; using the Langevin step as the proposal inside a Metropolis-Hastings accept/reject test (MALA) removes it. Compared with the random-walk proposals of [MCMC](./bayesian-inference#mcmc-sampling-from-the-posterior), the gradient steers proposals toward high-probability regions, and [Hamiltonian Monte Carlo](./bayesian-inference#hamiltonian-monte-carlo) pushes the same idea further by adding momentum. Stochastic gradient Langevin dynamics (Welling and Teh, 2011) uses mini-batch gradients in the same update to sample from a Bayesian posterior at the cost of SGD.

### Diffusion models as SDEs

The [forward noising process](../deep-learning/generative-models#forward-noising) of a diffusion model is the discrete step $x_t = \sqrt{1 - \beta_t}\,x_{t-1} + \sqrt{\beta_t}\,\epsilon$. For small $\beta$, $\sqrt{1 - \beta} \approx 1 - \beta/2$, so the step is $x_t - x_{t-1} \approx -\tfrac{1}{2}\beta_t\,x_{t-1} + \sqrt{\beta_t}\,\epsilon$: one Euler-Maruyama step of

$$
dX_t = -\tfrac{1}{2}\beta(t)\,X_t\,dt + \sqrt{\beta(t)}\,dW_t .
$$

That is an OU process with a time-varying clock, pulling toward 0 with stationary variance $\beta / (2 \cdot \beta/2) = 1$. So the forward process forgets the data and converges to standard Gaussian noise because it is an OU process and $\mathcal{N}(0, 1)$ is where OU processes go. Song et al. (2021) call this the variance-preserving SDE and show that DDPM is a discretization of it.

Generation needs to run the process backward, from noise to data. A result of Anderson (1982) says the time-reversal of a diffusion is again a diffusion. For a forward SDE $dX = f\,dt + g\,dW$ whose marginal density at time $t$ is $p_t$, the reverse-time process follows

$$
dX_t = \bigl[f(X_t, t) - g(t)^2\,\nabla_x \log p_t(X_t)\bigr]\,dt + g(t)\,d\bar{W}_t ,
$$

run from $t = T$ down to 0, with $\bar{W}$ a Brownian motion in reversed time. In words: undo the forward drift, and add a push toward regions where noisy data is denser. The only unknown is $\nabla_x \log p_t$, the **score** of the noised data distribution at each noise level. That is the single thing a diffusion model learns; predicting the added noise, as in the [denoising objective](../deep-learning/generative-models#the-denoising-objective), is predicting the score up to a known scale factor. The reverse drift is a Langevin-style term: it climbs the log-density of noisy data while the noise level is turned down.

There is also a noise-free way back. The **probability-flow ODE**

$$
\frac{dX_t}{dt} = f(X_t, t) - \tfrac{1}{2}\,g(t)^2\,\nabla_x \log p_t(X_t)
$$

has no random term, yet if its starting point is drawn from $p_T$, its solution has the same marginal distribution $p_t$ at every time as the SDE. Individual trajectories differ (one is jagged, one is smooth); the cloud of particles is the same. Deterministic samplers for diffusion models are numerical solvers for this ODE, and it is the bridge to [flow matching](../deep-learning/generative-models#flow-matching), which learns such an ODE directly. The code below checks both reverse processes on a case where the score is known in closed form: the two-Gaussian mixture used in the generative models chapter.

```python
def euler_maruyama(drift, diffusion, x0, T, n_steps, rng):
    """Simulate dX = drift(x, t) dt + diffusion(x, t) dW for an array of paths. O(n_steps) per path."""
    h = T / n_steps
    x = np.array(x0, dtype=float)
    for k in range(n_steps):
        t = k * h
        x = x + drift(x, t) * h + diffusion(x, t) * math.sqrt(h) * rng.standard_normal(x.shape)
    return x


# Ito's formula for W^2, as an identity on each simulated path: W_T^2 = sum 2 W dW + sum dW^2.
W_left = np.hstack([np.zeros((len(W), 1)), W[:, :-1]])          # W at the START of each step
ito_integral = (2 * W_left * dW).sum(axis=1)
assert np.allclose(W[:, -1] ** 2, ito_integral + qv)
assert abs(ito_integral.mean()) < 0.05                          # the dW integral is a martingale
assert abs((W[:, -1] ** 2).mean() - 2.0) < 0.06                 # so E[W_T^2] = T, from the dt term

# Ornstein-Uhlenbeck: theta = 2, m = 1, sigma = 1, started at x0 = 3.
theta, m_ou, sigma_ou = 2.0, 1.0, 1.0
ou_T1 = euler_maruyama(lambda x, t: -theta * (x - m_ou), lambda x, t: sigma_ou,
                       np.full(50_000, 3.0), 1.0, 200, rng)
assert abs(ou_T1.mean() - (1 + 2 * math.exp(-2.0))) < 0.01      # m + (x0 - m) e^{-theta t}
assert abs(ou_T1.var() / (0.25 * (1 - math.exp(-4.0))) - 1) < 0.03
ou_long = euler_maruyama(lambda x, t: -theta * (x - m_ou), lambda x, t: sigma_ou,
                         np.full(50_000, 3.0), 4.0, 400, rng)
assert abs(ou_long.mean() - 1.0) < 0.01                         # stationary N(m, sigma^2 / (2 theta))
assert abs(ou_long.var() / 0.25 - 1) < 0.03
# The scheme's own stationary variance: sigma^2 / (2 theta - theta^2 h), a bit above 0.25.
h_ou = 0.01
ar_var = sigma_ou**2 * h_ou / (1 - (1 - theta * h_ou) ** 2)
assert np.isclose(ar_var, sigma_ou**2 / (2 * theta - theta**2 * h_ou)) and 0.25 < ar_var < 0.2526


# Langevin sampling from the double well p(x) proportional to exp(-(x^4/4 - x^2/2)).
def well_grad_log_p(x):
    return -(x**3 - x)


x_lang = rng.standard_normal(20_000)
h_lang = 0.01
for _ in range(800):
    x_lang = x_lang + h_lang * well_grad_log_p(x_lang) + math.sqrt(2 * h_lang) * rng.standard_normal(20_000)
grid = np.linspace(-5, 5, 20_001)
dens = np.exp(-(grid**4 / 4 - grid**2 / 2))
dens /= dens.sum()
assert abs(x_lang.mean()) < 0.03
assert abs((x_lang**2).mean() / (grid**2 * dens).sum() - 1) < 0.03     # second moment matches
assert abs((x_lang**4).mean() / (grid**4 * dens).sum() - 1) < 0.05     # fourth moment matches
x_descent = rng.standard_normal(1000)
for _ in range(1500):
    x_descent = x_descent + h_lang * well_grad_log_p(x_descent)        # no noise: an optimizer
assert np.allclose(np.abs(x_descent), 1.0, atol=1e-3)                  # everything sits at a mode


# Reverse-time SDE and probability-flow ODE for dX = -X/2 dt + dW (beta = 1), exact score.
mix_w, mix_mu, mix_sd = np.array([0.3, 0.7]), np.array([-2.0, 2.0]), 0.3


def mixture_score(x, t):
    """d/dx log p_t(x) when the data is the two-Gaussian mixture and the forward SDE has run for time t."""
    shrink = math.exp(-t / 2)
    means = mix_mu * shrink
    var = mix_sd**2 * shrink**2 + 1 - shrink**2
    log_resp = np.log(mix_w) - (x[:, None] - means) ** 2 / (2 * var)
    resp = np.exp(log_resp - log_resp.max(axis=1, keepdims=True))
    resp /= resp.sum(axis=1, keepdims=True)
    return (resp * (means - x[:, None])).sum(axis=1) / var


T_rev, n_rev = 10.0, 1000
h_rev = T_rev / n_rev
x_sde = rng.standard_normal(20_000)                              # start from the prior N(0, 1)
x_ode = x_sde.copy()
for k in range(n_rev):
    t = T_rev - k * h_rev
    x_sde = x_sde + (x_sde / 2 + mixture_score(x_sde, t)) * h_rev + math.sqrt(h_rev) * rng.standard_normal(20_000)
    x_ode = x_ode + (x_ode / 2 + 0.5 * mixture_score(x_ode, t)) * h_rev
data_mean = float(mix_w @ mix_mu)
data_var = float(mix_w @ (mix_sd**2 + mix_mu**2)) - data_mean**2
for samples in (x_sde, x_ode):                                   # both recover the data distribution
    assert abs(samples.mean() - data_mean) < 0.06
    assert abs(samples.var() / data_var - 1) < 0.04
    assert abs(np.mean(samples > 0) - 0.7) < 0.015
    assert abs(samples[samples > 0].std() - mix_sd) < 0.03
assert np.corrcoef(x_sde, x_ode)[0, 1] < 0.9                     # same cloud, different paths
```

## Where these show up

**SGD noise as a diffusion.** A [mini-batch gradient](./optimization#stochastic-and-mini-batch-gradient-descent) is the true gradient plus zero-mean noise whose variance shrinks like one over the batch size $B$. One SGD step with learning rate $\eta$ is then $\theta \leftarrow \theta - \eta\,\nabla L(\theta) + \eta \cdot \text{noise}$, which looks like an Euler-Maruyama step with time step $\eta$ and a diffusion coefficient proportional to $\sqrt{\eta / B}$. Near a minimum where the loss is roughly quadratic, this is an OU process: the iterates do not converge to the minimum but hover around it in a cloud whose variance is proportional to $\eta / B$ (Mandt, Hoffman and Blei, 2017). That one picture explains why the loss plateaus at a level set by the learning rate, why decaying the learning rate or growing the batch both shrink the cloud, and why the ratio $\eta / B$ behaves like a temperature. It is an approximation: real gradient noise is neither Gaussian nor the same in every direction.

**Convergence of reinforcement learning.** TD learning and Q-learning update an estimate by a small step toward a noisy target. Such schemes are instances of stochastic approximation (Robbins and Monro, 1951): $x_{k+1} = x_k + \alpha_k\,(h(x_k) + \text{noise}_{k+1})$ converges to a root of $h$ when the noise has conditional mean zero and the step sizes satisfy $\sum_k \alpha_k = \infty$ and $\sum_k \alpha_k^2 < \infty$. The accumulated noise $\sum_k \alpha_k\,\text{noise}_k$ is a martingale, and the second condition is what makes it converge. That is the meaning of "the step sizes decrease appropriately" in [TD and Q-learning](../reinforcement-learning/td-and-q-learning).

**Streaming estimates.** Measuring a rate from a Poisson stream is counting: $\hat\lambda = N(t)/t$ has standard deviation $\sqrt{\lambda / t}$, so the relative error is $1/\sqrt{\text{count}}$, and 1% accuracy needs about 10,000 events no matter how fast they arrive. Thinning says a sampled stream (keep 1 in 100) is still Poisson, so sampled counts scale up without bias, with the error set by the number of events kept. [Reservoir sampling](../dsa/randomized-algorithms#reservoir-sampling) maintains a uniform sample of a stream of unknown length by keeping one invariant true after every arrival, which is the same "condition on the past, check one step" reasoning that defines a martingale.

**Reliability.** Failures of components that do not wear out form a Poisson process, and superposition makes fleets predictable: 10,000 disks that each fail at 2% per year produce 200 failures a year, one every 44 hours on average, with exponential gaps. A repairable machine is the two-state CTMC from earlier, with availability equal to mean time to failure over mean time to failure plus mean time to repair. Redundant systems are birth-death chains on the number of working replicas. When parts do age, the failure rate changes with time and the right model is a non-homogeneous Poisson process, or a [Weibull](./distributions#weibull) lifetime.

**Serving and capacity planning.** The queueing results size every service: [Latency and throughput models](../inference-serving/latency-and-throughput) uses the $1/(1 - \rho)$ curve to choose operating points, [Continuous batching and scheduling](../inference-serving/batching-and-scheduling) deals with the service-time variance that Pollaczek-Khinchine penalizes, and [System design fundamentals](../system-design/fundamentals) builds load balancers, queues and rate limiters on the same ideas.

## Common traps

- **Mixing up the two averages.** An average over many runs at one time and an average along one run over time are different objects. They agree only for ergodic processes in steady state. A walk's time average never settles.
- **"The walk has mean zero, so it stays near zero."** Its spread grows like $\sqrt{n}$, and its running maximum is larger still. Mean zero says nothing about where a single path is.
- **Reading a Poisson burst as a cause.** Exponential gaps are most often short. Clusters of arrivals and long quiet spells are what randomness looks like.
- **Expecting to wait half the average gap.** That holds only for perfectly regular arrivals. Sampling at a random time favors long gaps; the mean wait is $E[X^2]/(2E[X])$.
- **Treating the stationary distribution of the jump chain as time fractions.** Weight each state by its mean holding time: $\pi_i \propto \psi_i / q_i$.
- **Confusing a rate matrix with a transition matrix.** Rows of $Q$ sum to 0 and its off-diagonal entries are rates that can exceed 1. Rows of $P$ sum to 1.
- **Planning for the mean at high utilization.** At $\rho = 0.9$ an M/M/1 queue's mean response is 10 service times and its p99 is 46. Capacity targets belong on the flat part of the curve.
- **Using steady-state formulas when $\rho \ge 1$.** There is no steady state. The backlog grows linearly, and only dropping work or adding capacity stops it.
- **Forgetting service-time variance.** Two workloads with the same mean service time can differ in wait by a large factor. Check $C_s^2$, not just the mean.
- **Applying Little's law with mismatched boundaries.** $L$, $\lambda$ and $W$ must describe the same box, and $\lambda$ must be the rate of jobs that actually enter it (not the rejected ones).
- **Believing a stopping rule can beat a fair game.** Optional stopping forbids it unless you have unbounded time, credit or stakes. Strategies that seem to win have a rare catastrophic loss that the sample has not yet shown.
- **Scaling the noise by $h$ in Euler-Maruyama.** The noise term is $b\sqrt{h}\,Z$. With $h$ in place of $\sqrt{h}$ the noise vanishes as the step shrinks and you have simulated an ODE.
- **Using the ordinary chain rule on an SDE.** A function of a diffusion picks up the extra drift $\tfrac{1}{2} b^2 f''$. Leaving it out is what gets the median and the mean of geometric Brownian motion confused.

## Explain it simply

A stochastic process is a story that chance writes one moment at a time. You cannot say what will happen, but you can say a lot about what kinds of stories are likely. If a drunk takes random steps left and right, you cannot say where he will be, but you can say he will be roughly the square root of the number of steps from where he started. If customers show up at random, you cannot say when the next one will come, but you can say that knowing how long you have already waited does not help.

**An analogy: a checkout line at a grocery store.** Customers wander up at unpredictable moments (a Poisson process). Each takes an unpredictable time to ring up (the service time). If the cashier can handle 10 customers an hour and 5 show up, the line is usually empty. If 9 show up, the cashier is still fast enough on paper, but any small run of bad luck (three people at once, one person with a full cart) creates a line, and there is so little spare time that the line barely clears before the next bit of bad luck. The line is not caused by the cashier being too slow on average. It is caused by randomness, plus too little slack to absorb it. That is why stores open a new register before the cashiers are fully busy, why one line feeding all the registers moves better than a line per register, and why an express lane exists: one full cart ahead of you hurts more than several small baskets.

The rest of the chapter is the same story at different zoom levels. A fair bet stays fair no matter how cleverly you decide when to walk away, unless you can borrow without limit. Zoom far out on the drunk's walk and it becomes a smooth-looking but infinitely jittery curve called Brownian motion. Attach a spring to that jittery particle and it hovers in a bell-shaped cloud. And an image generator works by learning to run such a jittery process in reverse: from a cloud of pure static, step by step, back to something that looks like a picture.

## Practice questions

1. A simple symmetric random walk takes 10,000 steps. What are the mean and standard deviation of its final position? Roughly how likely is it to end more than 300 from the start?
2. You have 30 dollars and bet 1 dollar per round until you reach 40 or go broke. With a fair coin, what is the probability of reaching 40 and the expected number of rounds? What is the probability if each bet wins with probability 0.49?
3. Requests arrive as a Poisson process at 120 per minute. What is the probability that no request arrives in the next second? A second independent Poisson stream of 60 per minute is merged in, and 10% of the merged requests are sampled for tracing. What kind of process do the traced requests form, and what is the mean gap between them?
4. A server runs jobs back to back. 90% of jobs take 1 second and 10% take 11 seconds. A monitoring probe looks at the server at a random instant. What is the probability that it sees a long job, and what is the expected total length of the job it sees? Why is that not the mean job length?
5. Why must the holding times of a continuous-time Markov chain be exponential? A machine fails at rate 0.01 per hour and is repaired at rate 0.5 per hour. What fraction of the time is it up?
6. An M/M/1 queue has $\lambda = 8$ and $\mu = 10$ jobs per second. Find $\rho$, $L$, $W$, $W_q$ and the 99th percentile of time in system. What happens to $W$ if $\lambda$ rises to 9?
7. A service receives 200 requests per second and its dashboard shows 30 requests in flight on average. What is the mean latency? A cache holds 1,000,000 entries in steady state and 500 new entries are inserted per second. How long does an entry live on average? What assumptions did you use?
8. Two servers each complete 1 job per second. Jobs arrive at 1.6 per second in total. Compare the mean time in system when each server has its own queue (jobs routed at random) with one shared queue. Explain the difference without formulas.
9. An M/G/1 queue has $\lambda = 0.5$ and mean service time 1. Compute the mean wait in queue when service times are constant, exponential, and have squared coefficient of variation 9. What does this say about mixing short and long jobs?
10. For the symmetric walk, is $S_n^2$ a martingale? A gambler stops the first time the walk reaches $+1$, which happens with probability 1. Then $S_T = 1$ always, so $E[S_T] = 1 \ne 0$. Why does this not contradict the optional stopping theorem?
11. For standard Brownian motion, find $\operatorname{Var}(W_3 - W_1)$, $\operatorname{Cov}(W_1, W_3)$ and the quadratic variation over $[0, 5]$. Use Itô's formula to find $d(W_t^3)$, and from it $\frac{d}{dt}E[W_t^3]$.
12. The process $dX = -3X\,dt + 2\,dW$ runs for a long time. What is its distribution? In Langevin sampling from a density $p$, what happens if you leave out the noise term, and what happens if you use noise $\sqrt{h}\,Z$ where $\sqrt{2h}\,Z$ belongs?

::: details Answers
1. Mean 0, variance 10,000, standard deviation 100. Ending more than 300 away is a 3-standard-deviation event for an approximately normal variable: about 0.27%. The walk is typically about 100 from the start, nowhere near 10,000 and not at 0 either.
2. Fair: $i/N = 30/40 = 0.75$, with $i(N - i) = 30 \times 10 = 300$ rounds on average. With $p = 0.49$, $r = 0.51/0.49$ and $(1 - r^{30})/(1 - r^{40}) \approx 0.587$. A 1% disadvantage per bet costs about 16 percentage points over a few hundred bets.
3. The rate is 2 per second, so $P(\text{none in 1 s}) = e^{-2} \approx 0.135$. Merging gives a Poisson process at 180 per minute (superposition), and keeping 10% gives a Poisson process at 18 per minute (thinning), with exponential gaps of mean $60/18 \approx 3.3$ seconds.
4. The mean job is $0.9 \times 1 + 0.1 \times 11 = 2$ seconds. Long jobs occupy $0.1 \times 11 / 2 = 55\%$ of the time, so the probe sees a long job with probability 0.55. The expected length of the job it sees is $E[S^2]/E[S] = (0.9 + 12.1)/2 = 6.5$ seconds, more than three times the mean. The probe samples a moment in time, and long jobs cover more moments: length-biased sampling, the inspection paradox.
5. The Markov property says the future depends only on the current state, not on how long the chain has been there. So the remaining holding time must have the same distribution however much time has passed, which is memorylessness, and the exponential is the only continuous memoryless distribution. Availability: balance gives $\pi_{\text{up}} \times 0.01 = \pi_{\text{down}} \times 0.5$, so $\pi_{\text{up}} = 0.5/0.51 \approx 98.04\%$ (mean time to failure 100 hours, mean repair 2 hours, $100/102$).
6. $\rho = 0.8$; $L = \rho/(1 - \rho) = 4$; $W = 1/(\mu - \lambda) = 0.5$ s; $W_q = W - 1/\mu = 0.4$ s; the time in system is exponential with mean 0.5, so p99 $= 0.5 \ln 100 \approx 2.3$ s. At $\lambda = 9$, $W = 1$ s: 12.5% more load doubles the response time.
7. Little's law, $W = L/\lambda$: $30/200 = 0.15$ s. For the cache, $W = 1{,}000{,}000/500 = 2000$ s, about 33 minutes. The assumptions are only that the system is in steady state (not filling or draining) and that $\lambda$ counts the items that actually enter. No distributional assumptions are needed.
8. Separate queues: each is M/M/1 with $\lambda = 0.8$, $\mu = 1$, so $W = 1/(1 - 0.8) = 5$ s. Shared queue (M/M/2): Erlang C gives $P(\text{wait}) \approx 0.711$, $W_q = 0.711/(2 - 1.6) \approx 1.78$ s, $W \approx 2.78$ s. With separate queues, one server is often idle while jobs wait in the other line, and that capacity is wasted. A shared queue never leaves a server idle while a job is waiting.
9. $\rho = 0.5$, so $W_q = \frac{\rho}{1 - \rho} E[S]\,\frac{1 + C_s^2}{2} = \frac{1 + C_s^2}{2}$: 0.5 for constant, 1 for exponential, 5 for $C_s^2 = 9$. Same load and same mean, ten times the wait. When short and long jobs share a server, the short ones spend most of their time waiting behind long ones, so separating them or prioritizing short jobs pays.
10. $S_n^2$ is not a martingale; it grows by 1 per step on average, and $S_n^2 - n$ is the martingale. For the stopping rule, every condition of the theorem fails: $T$ is not bounded, the walk is not bounded before $T$ (it can go arbitrarily far negative first), and although the increments are bounded, $E[T]$ is infinite. The theorem does not apply, and the gambler needs unlimited time and credit, like the doubler.
11. $\operatorname{Var}(W_3 - W_1) = 2$. $\operatorname{Cov}(W_1, W_3) = \min(1, 3) = 1$. Quadratic variation over $[0, 5]$ is 5. With $f(x) = x^3$, $f' = 3x^2$ and $f'' = 6x$: $d(W^3) = 3W^2\,dW + 3W\,dt$. Taking expectations, $\frac{d}{dt}E[W_t^3] = 3E[W_t] = 0$, consistent with the symmetry of $W_t$.
12. It is an OU process with $\theta = 3$, $\sigma = 2$, $m = 0$: stationary distribution $\mathcal{N}(0, \sigma^2/2\theta) = \mathcal{N}(0, 2/3)$. Without noise, Langevin dynamics is plain gradient ascent on $\log p$ and every particle converges to a local mode: you get a point estimate, not samples. With noise $\sqrt{h}\,Z$ the particles sample from a distribution proportional to $p^2$ (the "temperature" is halved), which is too narrow: for a Gaussian target the variance comes out half what it should be.
:::

```python
def test_practice_answers():
    # 1. Three standard deviations.
    assert round(2 * (1 - normal_cdf(3.0)), 4) == 0.0027
    # 2. Gambler's ruin.
    assert ruin_win_prob(30, 40, 0.5) == 0.75 and 30 * (40 - 30) == 300
    assert round(ruin_win_prob(30, 40, 0.49), 3) == 0.587
    # 3. Poisson arithmetic.
    assert round(math.exp(-2), 3) == 0.135 and (120 + 60) * 0.1 == 18
    # 4. Length-biased sampling.
    mean_s, mean_s2 = 0.9 * 1 + 0.1 * 11, 0.9 * 1 + 0.1 * 121
    assert math.isclose(0.1 * 11 / mean_s, 0.55) and math.isclose(mean_s2 / mean_s, 6.5)
    # 5. Availability.
    assert math.isclose(0.5 / 0.51, 100 / 102)
    # 6. M/M/1.
    m = mm1_metrics(8.0, 10.0)
    assert math.isclose(m["L"], 4.0) and math.isclose(m["W"], 0.5) and math.isclose(m["Wq"], 0.4)
    assert round(0.5 * math.log(100), 1) == 2.3 and math.isclose(mm1_metrics(9.0, 10.0)["W"], 1.0)
    # 7. Little's law.
    assert 30 / 200 == 0.15 and 1_000_000 / 500 == 2000
    # 8. Pooling.
    assert round(erlang_c(2, 1.6), 3) == 0.711
    assert round(mmc_metrics(1.6, 1.0, 2)["W"], 2) == 2.78 and math.isclose(mm1_metrics(0.8, 1.0)["W"], 5.0)
    # 9. Pollaczek-Khinchine.
    assert [pk_wait(0.5, 1.0, v) for v in (0.0, 1.0, 9.0)] == [0.5, 1.0, 5.0]
    # 12. OU stationary variance, and Langevin with the wrong noise scale on a N(0, 1) target.
    assert math.isclose(2.0**2 / (2 * 3.0), 2 / 3)
    local_rng = np.random.default_rng(1)
    x = local_rng.standard_normal(20_000)
    for _ in range(1000):
        x = x - 0.01 * x + math.sqrt(0.01) * local_rng.standard_normal(20_000)   # sqrt(h), not sqrt(2h)
    assert abs(x.var() - 0.5) < 0.03
```

## Further reading

- Robert G. Gallager, [course notes for MIT 6.262 Discrete Stochastic Processes](https://www.ocw.mit.edu/courses/6-262-discrete-stochastic-processes-spring-2011/pages/course-notes) (MIT OpenCourseWare, Spring 2011, CC BY-NC-SA): chapters on Poisson processes, countable-state Markov chains and Markov processes (including queues), and random walks and martingales, with full proofs.
- Peter Doyle's edition of [Grinstead and Snell, *Introduction to Probability*](https://math.dartmouth.edu/~prob/prob/prob.pdf) (GNU Free Documentation License): Chapter 12 covers random walks, gambler's ruin and the arc sine laws.
- Eric W. Weisstein, [Pólya's Random Walk Constants](https://mathworld.wolfram.com/PolyasRandomWalkConstants.html) (MathWorld): the return probabilities in each dimension, including 0.3405 in three dimensions.
- Mor Harchol-Balter, [*Performance Modeling and Design of Computer Systems: Queueing Theory in Action*](https://www.cs.cmu.edu/~harchol/PerformanceModeling/book.html) (Cambridge University Press, 2013): the author's page has the first chapter and tutorial slides free; the book is the standard treatment of queueing for computer systems.
- Jeffrey Dean and Luiz André Barroso, [The Tail at Scale](https://research.google/pubs/pub40801/) (Communications of the ACM, 2013): why tail latency dominates in large services and how to design around it.
- Yang Song, Jascha Sohl-Dickstein, Diederik P. Kingma, Abhishek Kumar, Stefano Ermon and Ben Poole, [Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/abs/2011.13456) (ICLR 2021): the forward SDE, the reverse-time SDE and the probability-flow ODE for diffusion models.
- Max Welling and Yee Whye Teh, [Bayesian Learning via Stochastic Gradient Langevin Dynamics](https://icml.cc/imls/conferences/2011/papers/398_icmlpaper.pdf) (ICML 2011): Langevin sampling with mini-batch gradients.
- Stephan Mandt, Matthew D. Hoffman and David M. Blei, [Stochastic Gradient Descent as Approximate Bayesian Inference](https://arxiv.org/abs/1704.04289v2) (JMLR, 2017): constant-step SGD modeled as an Ornstein-Uhlenbeck process.
