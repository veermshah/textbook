---
title: "Randomized algorithms and probabilistic data structures"
description: "Shuffling, reservoir sampling, weighted picks, quicksort analysis, Bloom filters, Count-Min and HyperLogLog, each with its proof and a seeded test."
seoTitle: "Randomized algorithms, Bloom filters, HyperLogLog"
---

# Randomized algorithms and probabilistic data structures

A **randomized algorithm** flips coins while it runs, and its guarantees are statements about those coin flips: "expected $O(n)$ time on every input" or "wrong with probability at most $2^{-30}$". A **probabilistic data structure** (a sketch) uses the same idea to answer questions about huge data sets in tiny memory, at the price of a small, quantified error.

## Where this fits

[Sorting](./sorting) used a random pivot in quicksort and quickselect and promised good expected running time. [Arrays, strings and hashing](./arrays-and-hashing) said a hash table is fast "on average". [String algorithms](./string-algorithms#how-likely-is-a-collision) picked a random base for a rolling hash. This chapter is where those promises get proved, and where the same tools are pushed further: sampling fairly from a stream you can only read once, and summarizing a billion events in a few kilobytes.

The mathematics needed is small. Almost every proof below uses one of three facts from [Probability](../math/probability): [linearity of expectation](../math/probability#linearity-of-expectation) (the expected value of a sum is the sum of expected values, even for dependent variables), independence (probabilities multiply), and [Markov's inequality](../math/probability#two-useful-inequalities) (a non-negative quantity rarely exceeds a large multiple of its mean).

The chapter has three movements:

| Part | Topics | What randomness buys |
|---|---|---|
| Sampling | Fisher-Yates shuffle, reservoir sampling, weighted picks | Provably fair choices |
| Analysis | Quickselect, quicksort, universal hashing | Good expected time on every input |
| Sketches | Bloom filter, Count-Min, HyperLogLog | Tiny memory for a bounded error |

All code uses these imports. Every random generator is seeded, so each test is reproducible.

```python
import bisect
import hashlib
import heapq
import math
import random
from collections import Counter
from fractions import Fraction
from itertools import product

import numpy as np
```

## Why randomness helps

A deterministic algorithm does the same thing every time, so it has fixed weak spots. Quicksort that always picks the last element as pivot takes quadratic time on sorted input, and sorted input is common. You can change the rule (first element, middle element, median of three), but any fixed rule has some input that defeats it, and an adversary who knows the rule can construct it.

Picking the pivot at random changes the kind of guarantee. There is no longer a bad **input**. There are only bad **coin flips**, and they are equally unlikely whatever the input is. The statement "expected $O(n \log n)$" is an average over the algorithm's own random choices, and it holds for every input, including the worst one an adversary can find. This is different from average-case analysis, which assumes the input itself is random, an assumption real inputs rarely honor.

Randomness helps in three recurring ways:

- **Dodging worst cases.** Random pivots, random hash functions. The adversary cannot aim at a target it cannot see.
- **Fair sampling.** A uniformly random sample represents the whole, so you can estimate properties of a billion items from a thousand.
- **Fingerprinting.** A short random hash stands in for a large object. Two different objects rarely share a fingerprint, so comparing fingerprints is almost as good as comparing objects. Rolling hashes, Bloom filters and all the sketches in this chapter rest on this.

One condition applies throughout: the adversary must not see the coins. A random pivot chosen from a seed the attacker knows is a fixed rule again.

## Las Vegas and Monte Carlo

Randomized algorithms come in two kinds, named after two gambling towns.

- A **Las Vegas** algorithm is always correct. What is random is how long it takes. Randomized quicksort is the standard example: the output is always sorted, and the running time is a random variable with expectation $O(n \log n)$.
- A **Monte Carlo** algorithm always finishes within a fixed time bound. What is random is whether the answer is right, and the probability of error is bounded. A Bloom filter query is Monte Carlo: it takes exactly $k$ probes and is occasionally wrong.

A tiny example shows both. An array of length $n$ has ones in half its positions, and you want the index of any one. A deterministic scan may read $n/2$ zeros first. Probing random positions finds a one on each try with probability $1/2$, so the number of probes is geometric with mean 2, independent of $n$.

```python
def find_a_one_las_vegas(bits, rng):
    """Always returns the index of a 1. The number of probes is random (mean 2)."""
    probes = 0
    while True:
        probes += 1
        i = rng.randrange(len(bits))
        if bits[i] == 1:
            return i, probes


def find_a_one_monte_carlo(bits, rng, budget):
    """At most `budget` probes. Returns None (a failure) with probability 2^-budget."""
    for _ in range(budget):
        i = rng.randrange(len(bits))
        if bits[i] == 1:
            return i
    return None


def test_las_vegas_and_monte_carlo():
    rng = random.Random(1)
    bits = [0] * 500 + [1] * 500                 # worst case for a left-to-right scan
    probe_counts = []
    for _ in range(4000):
        i, probes = find_a_one_las_vegas(bits, rng)
        assert bits[i] == 1                      # never wrong
        probe_counts.append(probes)
    assert 1.9 < sum(probe_counts) / len(probe_counts) < 2.1
    failures = sum(find_a_one_monte_carlo(bits, rng, budget=5) is None for _ in range(8000))
    assert 0.02 < failures / 8000 < 0.045        # predicted 2^-5 = 0.03125
```

### Converting between the two

The second function above is the first one with a cap on the loop, and that is the general recipe.

**Las Vegas to Monte Carlo: stop early.** If a Las Vegas algorithm has expected running time $T$, run it for at most $cT$ steps and give up if it has not finished. Running time is non-negative, so Markov's inequality says it exceeds $c$ times its mean with probability at most $1/c$. The result is a Monte Carlo algorithm with time bound $cT$ and failure probability at most $1/c$.

**Monte Carlo to Las Vegas: check and retry.** This direction needs something extra: a fast way to **verify** an answer. If you can check, run the Monte Carlo algorithm, test its answer, and repeat until the test passes. If each run succeeds with probability $p$, the expected number of runs is $1/p$. Without a verifier there is no general conversion, because you cannot tell which runs to throw away.

**Rejection sampling** is a Las Vegas technique worth knowing by name. To get a uniform integer in $[0, n)$ from random bits, draw enough bits to cover the next power of two and throw away any value that is $n$ or larger. Every accepted value is exactly uniform, and fewer than two draws are needed on average. The tempting shortcut, taking a random 32-bit number modulo $n$, is biased whenever $2^{32}$ is not a multiple of $n$: the low residues get one extra preimage each. This is called **modulo bias**. Python's `randrange` uses rejection for this reason.

### One-sided error and amplification

Many Monte Carlo algorithms can only be wrong in one direction, and that makes their error easy to drive down.

**Freivalds' algorithm** checks a claimed matrix product. Given $n \times n$ matrices $A$, $B$ and $C$, is $AB = C$? Multiplying takes about $n^3$ steps with the schoolbook method. Instead, pick a random vector $r$ of zeros and ones and compare $A(Br)$ with $Cr$, which takes three matrix-vector products, $O(n^2)$ in total.

- If $AB = C$, the two sides are equal for every $r$. The test never raises a false alarm.
- If $AB \ne C$, let $D = AB - C$, which has some nonzero entry $D_{ij}$. Fix all coordinates of $r$ except $r_j$. Row $i$ of $Dr$ is $D_{ij} r_j$ plus a fixed number, and at most one of the two values of $r_j$ can make that zero. So the test catches the error with probability at least $1/2$.

The answer "different" is always right. The answer "equal" is wrong with probability at most $1/2$. That is **one-sided error**. Now repeat with $t$ independent vectors and report "equal" only if every round says so. A wrong product survives all $t$ rounds with probability at most $2^{-t}$: 30 rounds bring the error below one in a billion, still for $O(n^2)$ work per round. This is **amplification by repetition**.

```python
def freivalds_says_equal(A, B, C, rng, rounds=1):
    """True if no round finds a difference. Never wrong when AB == C."""
    n = C.shape[1]
    for _ in range(rounds):
        r = rng.integers(0, 2, size=n)
        if not np.array_equal(A @ (B @ r), C @ r):
            return False
    return True


def test_freivalds_one_sided_error():
    rng = np.random.default_rng(2)
    A = rng.integers(-5, 6, size=(30, 30))
    B = rng.integers(-5, 6, size=(30, 30))
    C = A @ B
    assert all(freivalds_says_equal(A, B, C, rng) for _ in range(200))    # no false alarms
    wrong = C.copy()
    wrong[4, 7] += 1                                                      # one bad entry
    fooled_once = sum(freivalds_says_equal(A, B, wrong, rng) for _ in range(4000)) / 4000
    assert 0.46 < fooled_once < 0.54                                      # exactly 1/2 here
    fooled_ten = sum(freivalds_says_equal(A, B, wrong, rng, rounds=10) for _ in range(4000))
    assert fooled_ten <= 15                                               # predicted 4000 / 1024, about 4
```

The Miller-Rabin primality test has the same shape: "composite" is always right, "probably prime" is wrong with probability at most $1/4$ per round, and rounds multiply.

When an algorithm can err in **both** directions with probability below $1/2$, repetition still works, but you combine the runs by **majority vote** for yes/no answers or by taking the **median** for numeric answers. The chance that most runs are wrong falls exponentially in the number of runs. The sketches later in the chapter use both forms: Count-Min has one-sided error and takes a minimum, while HyperLogLog averages many noisy estimates.

The Miller-Rabin primality test, the standard example, is derived in [Number theory and cryptography](../math/number-theory-and-cryptography#primality-finding-large-primes).

## The Fisher-Yates shuffle

Shuffling means producing a uniformly random permutation: each of the $n!$ orderings with probability exactly $1/n!$. The standard algorithm, due to Fisher and Yates and put in its modern in-place form by Durstenfeld (Knuth calls it Algorithm P), mimics drawing names from a hat. Walk from the last position to the first. At position $i$, pick a random index $j$ from $0$ to $i$ **inclusive** and swap the two. Position $i$ is now final.

```python
def fisher_yates(items, rng):
    """Uniformly random permutation. O(n) time, O(1) extra space beyond the copy."""
    a = list(items)
    for i in range(len(a) - 1, 0, -1):
        j = rng.randint(0, i)          # inclusive on both ends: j == i is allowed
        a[i], a[j] = a[j], a[i]
    return a


assert sorted(fisher_yates(range(10), random.Random(3))) == list(range(10))
```

At every moment the array is split in two: positions above $i$ hold the part already shuffled, and positions $0$ to $i$ hold the elements still "in the hat". Each step draws one element from the hat uniformly and places it.

### Why every permutation is equally likely

Count the algorithm's possible runs. The first step has $n$ choices for $j$, the next has $n - 1$, and so on down to 2 (and trivially 1). A run is a sequence of choices, so there are

$$
n \cdot (n-1) \cdots 2 \cdot 1 = n!
$$

runs, and each has the same probability $\frac{1}{n} \cdot \frac{1}{n-1} \cdots \frac{1}{2} = \frac{1}{n!}$.

Different runs produce different permutations. The first choice decides which element ends up in the last position, and nothing later touches that position. Given the first choice, the second decides which element lands in position $n - 2$, and so on. So you can read the whole sequence of choices back from the output, which means no two runs give the same output.

There are $n!$ equally likely runs, each producing a different permutation, and exactly $n!$ permutations exist. So every permutation is produced by exactly one run and has probability $1/n!$.

### Why "swap with any index" is biased

A common wrong version lets $j$ range over the whole array at every step:

```python
def naive_shuffle(items, rng):
    """BIASED: j ranges over the whole array at every step."""
    a = list(items)
    for i in range(len(a)):
        j = rng.randrange(len(a))
        a[i], a[j] = a[j], a[i]
    return a
```

It looks more random, since every element can move many times. Count runs again. Each of the $n$ steps has $n$ choices, so there are $n^n$ equally likely runs, spread over $n!$ permutations. For the result to be uniform, every permutation would need the same number of runs, $n^n / n!$, and that has to be a whole number.

It is not, for any $n \ge 3$. The number $n - 1$ divides $n!$. But $n - 1$ and $n$ share no common factor, so no prime factor of $n - 1$ divides $n^n$, and $n - 1 \ge 2$ has at least one prime factor. So $n!$ does not divide $n^n$, and some permutations must get more runs than others.

For $n = 3$ there are $27$ runs and $6$ permutations, and $27 / 6 = 4.5$. Enumerating all runs shows three permutations get 4 runs each and three get 5: probabilities $4/27 \approx 0.148$ and $5/27 \approx 0.185$ where $1/6 \approx 0.167$ was wanted. The code below replays every possible run of each algorithm, then repeats the comparison empirically with a chi-square statistic, which sums (observed $-$ expected)$^2$ / expected over all outcomes and should be near the number of outcomes when the sampler is fair.

```python
def replay_shuffle(n, choices, biased):
    a = list(range(n))
    steps = range(n) if biased else range(n - 1, 0, -1)
    for i, j in zip(steps, choices):
        a[i], a[j] = a[j], a[i]
    return tuple(a)


def run_counts(n, biased):
    """How many of the algorithm's possible runs produce each permutation."""
    ranges = [range(n)] * n if biased else [range(i + 1) for i in range(n - 1, 0, -1)]
    return Counter(replay_shuffle(n, choices, biased) for choices in product(*ranges))


assert sorted(run_counts(3, biased=False).values()) == [1] * 6              # one run each
assert sorted(run_counts(3, biased=True).values()) == [4, 4, 4, 5, 5, 5]    # 27 runs, uneven
assert sorted(run_counts(4, biased=False).values()) == [1] * 24
assert len(set(run_counts(4, biased=True).values())) > 1
assert all((n ** n) % math.factorial(n) != 0 for n in range(3, 12))


def chi_square(observed, expected):
    return sum((observed.get(key, 0) - e) ** 2 / e for key, e in expected.items())


def test_shuffle_uniformity():
    rng = random.Random(4)
    trials = 48_000
    expected = {perm: trials / 24 for perm in run_counts(4, biased=False)}
    fair = Counter(tuple(fisher_yates(range(4), rng)) for _ in range(trials))
    naive = Counter(tuple(naive_shuffle(range(4), rng)) for _ in range(trials))
    # With 23 degrees of freedom, a fair sampler exceeds 49.7 only once in 1000 experiments.
    assert chi_square(fair, expected) < 49.7
    assert chi_square(naive, expected) > 500
```

Other ways to get a shuffle wrong:

- **Sorting with a comparator that returns a coin flip.** Such a comparator is inconsistent, so the result depends on the sort's internals and is not uniform.
- **Off by one in the range**, choosing $j$ from $0$ to $i - 1$. That never leaves an element in place and generates only permutations that form a single cycle (Sattolo's algorithm, which is useful, but is not a shuffle).
- **A generator with too little state.** A generator seeded with 32 bits can produce at most $2^{32}$ different shuffles, while a deck of cards has $52! \approx 2^{226}$ orderings. For games with money at stake, use a cryptographic source.

Sorting by independent random keys (`sorted(items, key=lambda _: rng.random())`) **is** a valid shuffle as long as keys do not tie, but it costs $O(n \log n)$. In Python, `random.shuffle` is Fisher-Yates.

## Reservoir sampling

Fisher-Yates needs the whole array. Suppose the items arrive as a **stream**: you see each once, you do not know how many there will be, and you cannot store them all. You want $k$ of them chosen uniformly at random. Reading a huge log file, sampling from a linked list without knowing its length, and picking a random matching line all have this shape.

### One item

Keep one candidate. When the $t$-th item arrives (counting from 1), replace the candidate with it with probability $1/t$.

The first item is kept with probability 1. The second replaces it with probability $1/2$, so each of the two is the candidate with probability $1/2$. In general, item $i$ is the final answer if it was chosen when it arrived and never replaced afterwards:

$$
\frac{1}{i} \cdot \frac{i}{i+1} \cdot \frac{i+1}{i+2} \cdots \frac{n-1}{n} = \frac{1}{n}.
$$

The product telescopes: every numerator cancels the previous denominator. Early items are chosen easily and must survive many rounds. Late items are chosen rarely and face few rounds. The two effects balance exactly.

### k items

Keep a **reservoir** of $k$ items. The first $k$ items fill it. For each later item $t$, draw a uniform integer $j$ in $[0, t)$. If $j < k$, the new item overwrites slot $j$. Otherwise it is discarded. This is known as Algorithm R.

```python
def reservoir_sample(stream, k, rng):
    """k uniformly random items from a stream of unknown length. O(n) time, O(k) space."""
    reservoir = []
    for t, item in enumerate(stream, start=1):
        if t <= k:
            reservoir.append(item)
        else:
            j = rng.randrange(t)       # uniform in 0 .. t-1
            if j < k:                  # happens with probability k / t
                reservoir[j] = item
    return reservoir
```

**Claim.** After $t \ge k$ items have been read, each of them is in the reservoir with probability $k/t$.

**Proof by induction on $t$.** For $t = k$ all $k$ items are in the reservoir, and $k/k = 1$. Suppose the claim holds after $t$ items, and item $t + 1$ arrives.

- The **new** item enters when $j < k$, which has probability $\frac{k}{t+1}$. That is the claim for it.
- An **old** item is in the reservoir with probability $\frac{k}{t}$ by assumption. It is evicted only if the new item enters **and** lands on its slot, which has probability $\frac{k}{t+1} \cdot \frac{1}{k} = \frac{1}{t+1}$. So it survives with probability $\frac{t}{t+1}$, and

$$
\frac{k}{t} \cdot \frac{t}{t+1} = \frac{k}{t+1}.
$$

Both cases match the claim for $t + 1$. A slightly longer induction shows the stronger fact that every $k$-element subset is equally likely, which the test below checks along with the per-item probability.

```python
def test_reservoir_sampling_is_uniform():
    rng = random.Random(5)
    trials = 30_000
    # k = 1 over 8 items: each should win 1/8 of the time.
    singles = Counter(reservoir_sample(range(8), 1, rng)[0] for _ in range(trials))
    assert all(abs(singles[i] / trials - 1 / 8) < 0.01 for i in range(8))
    # k = 2 over 6 items: each item appears with probability 2/6, each of the 15 pairs with 1/15.
    pairs = Counter(frozenset(reservoir_sample(range(6), 2, rng)) for _ in range(trials))
    for i in range(6):
        inclusion = sum(c for pair, c in pairs.items() if i in pair) / trials
        assert abs(inclusion - 2 / 6) < 0.01
    expected = {frozenset((a, b)): trials / 15 for a in range(6) for b in range(a + 1, 6)}
    assert chi_square(pairs, expected) < 36.1      # 14 degrees of freedom, 99.9th percentile
    assert reservoir_sample(range(3), 5, rng) == [0, 1, 2]   # short stream: keep everything
```

Algorithm R draws one random number per item. When $n$ is far larger than $k$, almost all of those draws end in "discard", and faster variants (Vitter's and Li's) compute how many items to skip before the next replacement instead.

### Weighted reservoir sampling

Now each item has a positive weight $w_i$, and heavier items should be more likely to be chosen. Efraimidis and Spirakis found a strikingly simple method: give every item a random **key**

$$
\text{key}_i = u_i^{1/w_i}, \qquad u_i \text{ uniform in } (0, 1),
$$

and keep the $k$ items with the **largest** keys. A size-$k$ min-heap does that in one pass, exactly as in the top-k pattern from [Heaps](./heaps).

Raising $u$ to the power $1/w$ pushes it toward 1 when $w$ is large, so heavy items tend to get big keys. Why are the probabilities exactly right? Take $k = 1$. Maximizing $u_i^{1/w_i}$ is the same as minimizing $E_i = -\ln(u_i) / w_i$, and $E_i$ is an exponential random variable with rate $w_i$. Among independent exponentials, the one with rate $w_i$ is the smallest with probability $w_i / \sum_j w_j$. So item $i$ wins with probability proportional to its weight. For larger $k$, the memoryless property of the exponential shows the result is the same as drawing $k$ times **without replacement**, each time with probability proportional to weight among the items still remaining.

```python
def weighted_reservoir(stream, k, rng):
    """stream yields (item, weight). Keeps the k largest keys u^(1/w). O(n log k) time, O(k) space."""
    heap = []                                        # (key, arrival index, item)
    for index, (item, weight) in enumerate(stream):
        key = rng.random() ** (1.0 / weight)
        if len(heap) < k:
            heapq.heappush(heap, (key, index, item))
        elif key > heap[0][0]:
            heapq.heapreplace(heap, (key, index, item))
    return [item for _, _, item in heap]


def test_weighted_reservoir_matches_weights():
    rng = random.Random(6)
    weighted_items = [("a", 1), ("b", 2), ("c", 3), ("d", 4)]
    trials = 30_000
    wins = Counter(weighted_reservoir(weighted_items, 1, rng)[0] for _ in range(trials))
    for item, weight in weighted_items:
        assert abs(wins[item] / trials - weight / 10) < 0.012
    assert sorted(weighted_reservoir(weighted_items, 4, rng)) == ["a", "b", "c", "d"]
```

## Weighted random pick

A different setting: the weights are known in advance and you will draw **many** times, with replacement. Think of choosing a server in proportion to its capacity, or sampling the next token from a probability vector.

### Prefix sums and binary search

Lay the weights end to end on a line. Weights $1, 1, 2, 4$ occupy the intervals $[0,1)$, $[1,2)$, $[2,4)$ and $[4,8)$. Throw a dart uniformly at $[0, 8)$ and return whichever interval it hits. An interval's length is its weight, so the probabilities are right by construction.

The right endpoints of the intervals are the [prefix sums](./prefix-sums) $1, 2, 4, 8$, and they are sorted, so finding the interval is a [binary search](./binary-search#leftmost-and-rightmost-positions) for the first prefix sum strictly greater than the dart.

```python
class PrefixPicker:
    """O(n) to build, O(log n) per draw."""

    def __init__(self, weights):
        self.prefix = []
        total = 0
        for w in weights:
            total += w
            self.prefix.append(total)
        self.total = total

    def pick(self, rng):
        x = rng.random() * self.total                 # uniform in [0, total)
        return bisect.bisect_right(self.prefix, x)    # first prefix sum > x


picker = PrefixPicker([1, 1, 2, 4])
assert picker.prefix == [1, 2, 4, 8]
assert bisect.bisect_right(picker.prefix, 3.2) == 2          # 3.2 lies in [2, 4)
assert bisect.bisect_right([1, 1, 3], 1.0) == 2              # a zero-weight item is never chosen
```

### The alias method: constant time per draw

With millions of draws, $O(\log n)$ each adds up. The **alias method** (Walker, with a linear-time construction by Vose) answers each draw with one random column, one biased coin flip and no search.

Picture the weights as water. Scale them so they average 1 and pour them into $n$ columns of height exactly 1. Each column holds at most **two** colors: its own item at the bottom and one other item, its **alias**, on top. To draw, pick a column uniformly, then pick a height uniformly: below the dividing line you return the column's own item, above it the alias.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 330 150" width="330" role="img" aria-label="Alias table for weights 1, 1, 2, 4. Four columns of equal height. Column 0 is half item 0 and half item 3. Column 1 is half item 1 and half item 3. Column 2 is entirely item 2. Column 3 is entirely item 3.">
<g fill="none" stroke="currentColor" stroke-width="1.2">
<rect x="60" y="20" width="50" height="80"/><rect x="120" y="20" width="50" height="80"/><rect x="180" y="20" width="50" height="80"/><rect x="240" y="20" width="50" height="80"/>
<path d="M60 60 L110 60 M120 60 L170 60" stroke-dasharray="4 3"/>
</g>
<g fill="currentColor" opacity="0.15">
<rect x="60" y="20" width="50" height="40"/><rect x="120" y="20" width="50" height="40"/><rect x="240" y="20" width="50" height="80"/>
</g>
<g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
<text x="85" y="44">item 3</text><text x="85" y="84">item 0</text>
<text x="145" y="44">item 3</text><text x="145" y="84">item 1</text>
<text x="205" y="64">item 2</text>
<text x="265" y="64">item 3</text>
<text x="85" y="118">col 0</text><text x="145" y="118">col 1</text><text x="205" y="118">col 2</text><text x="265" y="118">col 3</text>
<text x="30" y="64">height 1</text>
<text x="165" y="140">weights 1, 1, 2, 4 scaled to 0.5, 0.5, 1, 2</text>
</g>
</svg>
</div>
<figcaption>The alias table for weights 1, 1, 2, 4. Item 3 owns half of column 0, half of column 1 and all of column 3: (0.5 + 0.5 + 1) / 4 = 1/2, which is 4/8.</figcaption>
</figure>

Building the table is a matching game. After scaling, sort items into **small** (less than 1) and **large** (at least 1). Take one of each. The small item cannot fill its column, so the large item donates exactly enough to top it up and becomes that column's alias. The large item's remainder goes back into whichever group it now belongs to. Each step finishes one column, so construction is $O(n)$.

It can never get stuck: the unfinished items always average exactly 1, so whenever a small one exists a large one exists too. In the example, the scaled weights are $0.5, 0.5, 1, 2$. Item 0 takes $0.5$ from item 3 (leaving $1.5$). Item 1 takes $0.5$ from item 3 (leaving $1$). Items 2 and 3 then fill their own columns.

```python
def build_alias(weights):
    """Returns (prob, alias). prob[i] is the share of column i that belongs to item i."""
    n, total = len(weights), sum(weights)
    scaled = [Fraction(w) * n / total for w in weights]      # exact arithmetic; average is 1
    prob, alias = [Fraction(1)] * n, list(range(n))
    small = [i for i, s in enumerate(scaled) if s < 1]
    large = [i for i, s in enumerate(scaled) if s >= 1]
    while small and large:
        s, l = small.pop(), large.pop()
        prob[s], alias[s] = scaled[s], l
        scaled[l] -= 1 - scaled[s]                           # l donated the rest of column s
        (small if scaled[l] < 1 else large).append(l)
    return prob, alias


def alias_draw(prob, alias, rng):
    i = rng.randrange(len(prob))                             # a uniform column
    return i if rng.random() < prob[i] else alias[i]         # one biased coin


def alias_probabilities(prob, alias):
    """The exact probability of each outcome implied by a table."""
    n = len(prob)
    out = [p / n for p in prob]
    for i in range(n):
        out[alias[i]] += (1 - prob[i]) / n
    return out


def test_alias_method():
    prob, alias = build_alias([1, 1, 2, 4])
    assert prob == [Fraction(1, 2), Fraction(1, 2), 1, 1] and alias[:2] == [3, 3]
    table_rng = random.Random(7)
    for _ in range(50):                                      # exact check on random weight vectors
        weights = [table_rng.randint(1, 20) for _ in range(table_rng.randint(1, 12))]
        implied = alias_probabilities(*build_alias(weights))
        assert implied == [Fraction(w, sum(weights)) for w in weights]
    draws = Counter(alias_draw(prob, alias, table_rng) for _ in range(40_000))
    picks = Counter(picker.pick(table_rng) for _ in range(40_000))
    for i, w in enumerate([1, 1, 2, 4]):
        assert abs(draws[i] / 40_000 - w / 8) < 0.01
        assert abs(picks[i] / 40_000 - w / 8) < 0.01
```

The code uses exact fractions so the test can demand equality. Production versions use floats and treat whatever is left over at the end as exactly 1, which absorbs rounding error.

| Method | Build | Per draw | Weights can change? |
|---|---|---|---|
| Prefix sums and binary search | $O(n)$ | $O(\log n)$ | Rebuild, or use a [Fenwick tree](./segment-and-fenwick-trees) |
| Alias method | $O(n)$ | $O(1)$ | Rebuild from scratch |
| Weighted reservoir | none | one pass, $O(n \log k)$ | Streaming, without replacement |

## Analyzing randomized quickselect and quicksort

[Sorting](./sorting#quickselect-the-k-th-smallest-without-sorting) gave the code for both algorithms and an informal reason they are fast. Here are the proofs. Assume the elements are distinct, and count comparisons with the pivot, since everything else the algorithms do is proportional to that.

### Quickselect: expected linear time from good pivots

Each round of quickselect partitions the current subarray around a random pivot (size $s$ costs $s - 1$ comparisons) and continues into one side.

Call a pivot **good** if it falls in the middle half of the current subarray by rank: at least a quarter of the elements are smaller and at least a quarter are larger. Two facts:

1. **A random pivot is good with probability at least $1/2$**, because the middle half is half of the elements.
2. **A good pivot leaves at most $\tfrac{3}{4}$ of the elements**, whichever side the answer is on, because the discarded side has at least a quarter of them.

Group the rounds into **phases**. Phase $j$ is the stretch of rounds during which the subarray size is at most $(3/4)^j n$ but more than $(3/4)^{j+1} n$. A good pivot ends the current phase, so the number of rounds in a phase is at most the number of coin flips needed to see a head: 2 in expectation. Each round in phase $j$ costs at most $(3/4)^j n$. By linearity of expectation, the expected total is at most

$$
\sum_{j \ge 0} 2 \cdot \left(\tfrac{3}{4}\right)^j n = 2n \cdot \frac{1}{1 - 3/4} = 8n.
$$

So quickselect uses $O(n)$ expected comparisons on every input. The constant 8 comes from a deliberately crude argument. A careful calculation gives about $3.39n$ for the median and less for other ranks. The worst case is still $O(n^2)$, but it requires bad pivots round after round, and no input can force that.

```python
def quickselect_comparisons(nums, k, rng):
    """Returns (k-th smallest, 0-indexed; number of comparisons). Assumes distinct values."""
    a, comparisons = list(nums), 0
    while True:
        pivot = a[rng.randrange(len(a))]
        smaller = [x for x in a if x < pivot]
        larger = [x for x in a if x > pivot]
        comparisons += len(a) - 1
        if k < len(smaller):
            a = smaller
        elif k >= len(a) - len(larger):
            k -= len(a) - len(larger)
            a = larger
        else:
            return pivot, comparisons


def test_quickselect_is_linear_in_expectation():
    rng = random.Random(8)
    n = 2000
    data = list(range(n))                       # sorted input: fatal for a fixed last-element pivot
    counts = []
    for _ in range(200):
        value, comparisons = quickselect_comparisons(data, n // 2, rng)
        assert value == n // 2
        counts.append(comparisons)
    mean = sum(counts) / len(counts)
    assert mean < 8 * n                         # the bound just proved
    assert 3.0 * n < mean < 3.8 * n             # the true constant for the median is about 3.39
```

The good-pivot argument is worth remembering as a pattern: show that each step makes constant-factor progress with constant probability, then sum a geometric series. The same reasoning gives randomized quicksort its $O(\log n)$ expected recursion depth.

### Quicksort: 2n ln n comparisons from indicator variables

For quicksort the neatest proof counts comparisons pair by pair.

Name the elements by their sorted order: $z_1 < z_2 < \dots < z_n$. For each pair $i < j$, let $X_{ij}$ be 1 if $z_i$ and $z_j$ are ever compared and 0 otherwise. Quicksort only compares elements to a pivot, and a pivot is never compared again after its round, so each pair is compared at most once. The total number of comparisons is $X = \sum_{i < j} X_{ij}$, and by linearity of expectation

$$
E[X] = \sum_{i < j} \Pr[z_i \text{ and } z_j \text{ are compared}].
$$

No independence is needed, which is fortunate, because these events are heavily dependent.

Now the key question: when are $z_i$ and $z_j$ compared? Look at the block of $j - i + 1$ elements $z_i, z_{i+1}, \dots, z_j$. As long as pivots come from outside this block, the whole block lands on the same side of each partition and stays together. The first time a pivot comes from **inside** the block, the story ends in one of two ways:

- the pivot is $z_i$ or $z_j$: it is compared with everything in its subarray, including the other one, so the pair is compared;
- the pivot is strictly between them: $z_i$ goes left, $z_j$ goes right, and they are never in the same subarray again.

Every element of the block is equally likely to be the first one chosen as a pivot, so

$$
\Pr[z_i \text{ and } z_j \text{ are compared}] = \frac{2}{j - i + 1}.
$$

Neighbors in sorted order ($j = i + 1$) are compared with probability 1, which makes sense: nothing else can separate them. The smallest and largest elements are compared with probability only $2/n$.

Summing over pairs, grouped by the gap $d = j - i$ (there are $n - d$ pairs with gap $d$):

$$
E[X] = \sum_{d=1}^{n-1} \frac{2(n - d)}{d + 1} = 2(n+1) H_n - 4n,
$$

where $H_n = 1 + \tfrac12 + \dots + \tfrac1n \approx \ln n + 0.577$ is the harmonic number. So

$$
E[X] \approx 2 n \ln n \approx 1.39\, n \log_2 n .
$$

Randomized quicksort does about 39% more comparisons than the [information-theoretic minimum](./sorting#why-comparison-sorts-cannot-beat-n-log-n) of roughly $n \log_2 n$, and it does them with a tight inner loop and no extra array, which is why it competes well in practice. For moderate $n$ the lower-order term matters: the exact formula is close to $2n \ln n - 2.85n$, which for $n = 1000$ is about 10,986 rather than 13,816.

```python
def quicksort_comparisons(nums, rng):
    """Comparisons made by randomized quicksort on distinct values."""
    if len(nums) <= 1:
        return 0
    pivot = nums[rng.randrange(len(nums))]
    smaller = [x for x in nums if x < pivot]
    larger = [x for x in nums if x > pivot]
    return len(nums) - 1 + quicksort_comparisons(smaller, rng) + quicksort_comparisons(larger, rng)


def harmonic(n):
    return sum(Fraction(1, i) for i in range(1, n + 1))


def expected_quicksort_comparisons(n):
    return 2 * (n + 1) * harmonic(n) - 4 * n


# The pair-by-pair sum equals the closed form, exactly.
for n_small in range(1, 30):
    pair_sum = sum(Fraction(2, j - i + 1) for i in range(n_small) for j in range(i + 1, n_small))
    assert pair_sum == expected_quicksort_comparisons(n_small)

# So does the textbook recurrence C(n) = n - 1 + (2/n) * (C(0) + ... + C(n-1)).
recurrence = [Fraction(0)]
for n_small in range(1, 30):
    recurrence.append(n_small - 1 + Fraction(2, n_small) * sum(recurrence))
    assert recurrence[n_small] == expected_quicksort_comparisons(n_small)


def test_quicksort_expected_comparisons():
    rng = random.Random(9)
    n = 1000
    exact = float(expected_quicksort_comparisons(n))
    assert abs(exact - 10_986) < 1
    assert abs(exact - (2 * n * math.log(n) - 2.85 * n)) < 0.01 * exact
    data = list(range(n))                                   # sorted input, on purpose
    mean = sum(quicksort_comparisons(data, rng) for _ in range(40)) / 40
    assert abs(mean - exact) < 0.03 * exact
    # The probability that the 3rd and 7th smallest of 9 are compared is 2/5.
    compared = 0
    for _ in range(20_000):
        block = list(range(9))
        while True:
            pivot = block[rng.randrange(len(block))]
            if pivot in (2, 6):
                compared += 1
                break
            if 2 < pivot < 6:
                break
            block = [x for x in block if x != pivot and (x < pivot) == (2 < pivot)]   # the side holding both
    assert abs(compared / 20_000 - 2 / 5) < 0.012
```

## Hashing as randomness

A hash table spreads keys over $m$ buckets. [Arrays, strings and hashing](./arrays-and-hashing#why-lookup-takes-constant-time-on-average) argued that lookups are fast when the hash "scrambles well". For any **fixed** hash function, though, there are more possible keys than buckets, so some large set of keys all lands in one bucket, and an attacker who knows the function can send exactly those keys. This is a real denial-of-service technique known as hash flooding.

The fix is the same as for quicksort: move the randomness out of the input and into the algorithm. Do not pick a hash function. Pick a **family** of them and choose one at random when the table is created.

A family $\mathcal{H}$ of functions into $\{0, \dots, m-1\}$ is **universal** if any two different keys collide under at most a $1/m$ fraction of its members:

$$
\Pr_{h \in \mathcal{H}}[h(x) = h(y)] \le \frac{1}{m} \qquad \text{for all } x \ne y .
$$

That is as good as assigning buckets completely at random, for the purpose of pairwise collisions, and it is all that the standard analysis needs. Put $n$ keys in the table and look up a key $x$. The cost is the number of keys sharing its bucket. Let $C_y$ be 1 if $y$ collides with $x$. Then by linearity of expectation

$$
E[\text{keys colliding with } x] = \sum_{y \ne x} E[C_y] \le \frac{n - 1}{m},
$$

so with $m$ proportional to $n$, the expected chain length is constant **for every set of keys**, with the expectation taken over the choice of $h$.

The classic universal family, from Carter and Wegman, works on integer keys below a prime $p$:

$$
h_{a,b}(x) = \big((a x + b) \bmod p\big) \bmod m, \qquad a \in \{1, \dots, p-1\},\ b \in \{0, \dots, p-1\}.
$$

Why it works: for $x \ne y$, the map $(a, b) \mapsto (ax + b \bmod p,\ ay + b \bmod p)$ is a bijection onto pairs $(r, s)$ with $r \ne s$, because two linear equations modulo a prime determine $a$ and $b$. So the pair $(r, s)$ is uniform over unequal pairs, and for each $r$ at most $(p-1)/m$ of the other values $s$ are congruent to it modulo $m$. The family is small enough to verify by brute force:

```python
def carter_wegman(a, b, p, m):
    return lambda x: ((a * x + b) % p) % m


def test_universal_family_exhaustively():
    p, m = 17, 5
    family = [carter_wegman(a, b, p, m) for a in range(1, p) for b in range(p)]
    worst = max(
        sum(h(x) == h(y) for h in family)
        for x in range(p) for y in range(x + 1, p)
    )
    assert worst <= len(family) / m                 # every pair collides under at most 1/m of the family
    # A fixed function has no such guarantee: these keys all collide under x mod 5.
    assert len({x % 5 for x in (0, 5, 10, 15)}) == 1
```

Practical notes. Python randomizes the hash of strings and bytes with a per-process secret for exactly this reason. The proofs for the sketches below assume hash functions that are at least **pairwise independent** (the family above has that property before the final reduction modulo $m$, once $a = 0$ is allowed too). The code in this chapter uses a salted cryptographic hash and treats it as random, which is slower than necessary but simple and safe:

```python
def hash64(item, seed=0):
    """A 64-bit hash of any printable item. Different seeds act as independent hash functions."""
    digest = hashlib.blake2b(repr(item).encode(), digest_size=8, salt=seed.to_bytes(8, "little"))
    return int.from_bytes(digest.digest(), "little")


assert hash64("cat", 1) != hash64("cat", 2) and hash64("cat", 1) == hash64("cat", 1)
```

## Bloom filters

A **Bloom filter** is a set that can only answer "definitely not present" or "possibly present", in a few bits per element no matter how large the elements are. [Storage engines](../system-design/storage-engines#bloom-filters) uses one per file to skip disk reads in an LSM tree, the web crawler in [More worked designs](../system-design/more-worked-designs) uses one as its "seen URL" set, and [Pretraining data](../llms/pretraining-data) mentions one for exact deduplication. Those chapters show the structure in use. This section derives its numbers.

### Mechanics

Start with $m$ bits, all zero, and $k$ hash functions. To **add** an item, set the $k$ bits its hashes select. To **query**, look at the same $k$ bits: if any is 0 the item was never added, and if all are 1 it probably was.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 330 150" width="330" role="img" aria-label="A row of twelve bits. Adding cat sets bits 1, 4 and 9. Adding dog sets bits 4, 7 and 10. A query for eel checks bits 1, 7 and 10, finds all three set, and reports a false positive.">
<g fill="none" stroke="currentColor" stroke-width="1.2">
<rect x="21" y="60" width="24" height="24"/><rect x="45" y="60" width="24" height="24"/><rect x="69" y="60" width="24" height="24"/><rect x="93" y="60" width="24" height="24"/><rect x="117" y="60" width="24" height="24"/><rect x="141" y="60" width="24" height="24"/><rect x="165" y="60" width="24" height="24"/><rect x="189" y="60" width="24" height="24"/><rect x="213" y="60" width="24" height="24"/><rect x="237" y="60" width="24" height="24"/><rect x="261" y="60" width="24" height="24"/><rect x="285" y="60" width="24" height="24"/>
<path d="M90 24 L57 60 M90 24 L129 60 M90 24 L249 60"/>
<path d="M250 24 L129 60 M250 24 L201 60 M250 24 L273 60"/>
<path d="M165 126 L57 84 M165 126 L201 84 M165 126 L273 84" stroke-dasharray="4 3"/>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="14" text-anchor="middle">
<text x="33" y="77">0</text><text x="57" y="77">1</text><text x="81" y="77">0</text><text x="105" y="77">0</text><text x="129" y="77">1</text><text x="153" y="77">0</text><text x="177" y="77">0</text><text x="201" y="77">1</text><text x="225" y="77">0</text><text x="249" y="77">1</text><text x="273" y="77">1</text><text x="297" y="77">0</text>
</g>
<g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
<text x="90" y="18">add "cat"</text><text x="250" y="18">add "dog"</text>
<text x="165" y="142">query "eel": all three bits set, a false positive</text>
</g>
</svg>
</div>
<figcaption>A 12-bit Bloom filter with k = 3. Two insertions set five distinct bits (bit 4 is shared). An item that was never added can still find all of its bits set.</figcaption>
</figure>

Two properties follow immediately:

- **No false negatives.** Bits are only ever set, never cleared, so an added item always finds its $k$ bits set.
- **False positives are possible.** Bits set by **other** items can cover all $k$ positions of an item that was never added.

The error is one-sided, exactly like Freivalds' test: "no" is certain, "yes" is probable.

### The false-positive rate

Insert $n$ items into $m$ bits with $k$ hashes, and treat each hash as a uniformly random position. A given bit is missed by one hash with probability $1 - \frac1m$, and there are $kn$ hashes in total, so

$$
\Pr[\text{a given bit is still } 0] = \left(1 - \frac{1}{m}\right)^{kn} \approx e^{-kn/m}.
$$

A query for an absent item hits $k$ positions and is fooled when all are 1:

$$
p \approx \left(1 - e^{-kn/m}\right)^{k}.
$$

(The step from one bit to $k$ bits treats the bits as independent, which is not exactly true but is an excellent approximation for realistic sizes.)

### The best number of hash functions

More hash functions give a query more chances to find a 0, but they also fill the array faster. Somewhere between lies an optimum. Write $q = e^{-kn/m}$ for the fraction of bits that are still 0, so that $k = -\frac{m}{n} \ln q$ and

$$
\ln p = k \ln(1 - q) = -\frac{m}{n} \, \ln q \, \ln(1 - q).
$$

The product $\ln q \cdot \ln(1 - q)$ is symmetric in $q$ and $1 - q$ and is largest at $q = \tfrac12$. So the false-positive rate is smallest when **exactly half the bits are set**. That is the memorable form of the result: a half-full bit array carries the most information per bit. A mostly empty one wastes space, and a mostly full one says "yes" to everything. Setting $e^{-kn/m} = \tfrac12$ gives

$$
k = \frac{m}{n} \ln 2 \approx 0.693\, \frac{m}{n}, \qquad p = \left(\tfrac12\right)^{k} = 2^{-(m/n) \ln 2} \approx 0.6185^{\,m/n}.
$$

### Bits per element for a target rate

Solve the last formula for the space needed to reach a false-positive rate $p$:

$$
\frac{m}{n} = \frac{\ln(1/p)}{(\ln 2)^2} \approx 1.44 \, \log_2 \frac{1}{p}, \qquad k = \log_2 \frac{1}{p}.
$$

| Target false-positive rate | Bits per element | Hash functions |
|---|---|---|
| 10% | 4.8 | 3 |
| 1% | 9.6 | 7 |
| 0.1% | 14.4 | 10 |
| 0.01% | 19.2 | 13 |

Every factor of 10 in accuracy costs another 4.8 bits per element. The size of the elements never appears: a filter over 100-byte URLs at 1% needs the same 9.6 bits each, about 1% of the space of storing them. It is known that **any** structure with false-positive rate $p$ and no false negatives needs at least $\log_2(1/p)$ bits per element, so the Bloom filter is within a factor of 1.44 of the best possible.

```python
def bloom_parameters(n, p):
    """Bits and hash count for n elements at target false-positive rate p."""
    m = math.ceil(n * math.log(1 / p) / math.log(2) ** 2)
    k = max(1, round(m / n * math.log(2)))
    return m, k


def bloom_predicted_rate(n, m, k):
    return (1 - math.exp(-k * n / m)) ** k


class Bloom:
    def __init__(self, m, k):
        self.m, self.k = m, k
        self.bits = bytearray(m)            # one byte per bit for readability; pack 8 per byte in real use

    def _positions(self, item):
        h1, h2 = hash64(item, 1), hash64(item, 2) | 1
        return [(h1 + i * h2) % self.m for i in range(self.k)]    # k positions from two hashes

    def add(self, item):
        for pos in self._positions(item):
            self.bits[pos] = 1

    def __contains__(self, item):
        return all(self.bits[pos] for pos in self._positions(item))


assert [bloom_parameters(1000, p)[1] for p in (0.1, 0.01, 0.001, 0.0001)] == [3, 7, 10, 13]
assert [round(bloom_parameters(10 ** 6, p)[0] / 10 ** 6, 1) for p in (0.1, 0.01, 0.001)] == [4.8, 9.6, 14.4]


def test_bloom_filter_rates_and_optimal_k():
    n, m = 4000, 40_000                                # 10 bits per element
    measured = {}
    for k in (2, 7, 14):
        bloom = Bloom(m, k)
        for i in range(n):
            bloom.add(("member", i))
        assert all(("member", i) in bloom for i in range(n))            # no false negatives, ever
        measured[k] = sum(("absent", i) in bloom for i in range(20_000)) / 20_000
        assert abs(measured[k] - bloom_predicted_rate(n, m, k)) < 0.006   # 0.033, 0.008, 0.019
        if k == 7:
            assert 0.47 < sum(bloom.bits) / m < 0.53                    # optimal k: half the bits set
    assert measured[7] < measured[2] and measured[7] < measured[14]     # k = (m/n) ln 2 is the best
```

### What a Bloom filter cannot do

- **No deletions.** Clearing an item's bits would also clear bits that other items depend on, creating false negatives. The filter has no way to know whether a bit is shared.
- **No listing and no counting.** You cannot enumerate the members or ask how many times something was added.
- **No resizing in place.** The positions depend on $m$, and the original items are gone. If more than the planned $n$ items arrive, the false-positive rate climbs steadily toward 1. Size for the expected count, or chain several filters of growing size.

One thing it does well: two filters built with the same $m$ and hash functions can be **merged** with a bitwise OR, and the result is exactly the filter of the union.

A **counting Bloom filter** restores deletion by replacing each bit with a small counter. Adding increments the $k$ counters, removing decrements them, and a query checks that all are nonzero. Four bits per counter is the usual choice, so the structure is four times larger. The catch is that you may only remove items that were really added: removing an item that was a false positive decrements other items' counters and introduces false negatives. Newer designs such as cuckoo filters store short fingerprints in a cuckoo hash table and support deletion in less space than a counting Bloom filter at low false-positive rates.

```python
class CountingBloom(Bloom):
    def __init__(self, m, k):
        super().__init__(m, k)
        self.bits = [0] * m                  # counters in place of bits

    def add(self, item):
        for pos in self._positions(item):
            self.bits[pos] += 1

    def remove(self, item):                  # only legal for items that were added
        for pos in self._positions(item):
            self.bits[pos] -= 1


def test_counting_bloom_supports_deletion():
    cb = CountingBloom(*bloom_parameters(500, 0.001))
    for i in range(500):
        cb.add(i)
    for i in range(250):
        cb.remove(i)
    assert all(i in cb for i in range(250, 500))             # survivors are all still present
    assert sum(i in cb for i in range(250)) <= 2             # removed items are gone (up to false positives)
```

## The Count-Min sketch

A Bloom filter answers "have I seen this?". The **Count-Min sketch** answers "how many times have I seen this?" for a stream of items too varied to give each its own counter: search queries, IP addresses, word pairs.

### Structure

Take a table of counters with $d$ rows and $w$ columns, and one hash function per row. To record an item, increment one counter in each row, the one its row hash selects. To estimate an item's count, read its $d$ counters and return the **minimum**.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 330 150" width="330" role="img" aria-label="A table of three rows and eight columns of counters. Item x maps to column 2 in row one with value 9, column 6 in row two with value 5, and column 0 in row three with value 12. The estimate is the minimum, 5.">
<g fill="none" stroke="currentColor" stroke-width="1">
<path d="M75 22 H315 V46 H75 Z M105 22 V46 M135 22 V46 M165 22 V46 M195 22 V46 M225 22 V46 M255 22 V46 M285 22 V46"/>
<path d="M75 54 H315 V78 H75 Z M105 54 V78 M135 54 V78 M165 54 V78 M195 54 V78 M225 54 V78 M255 54 V78 M285 54 V78"/>
<path d="M75 86 H315 V110 H75 Z M105 86 V110 M135 86 V110 M165 86 V110 M195 86 V110 M225 86 V110 M255 86 V110 M285 86 V110"/>
</g>
<g fill="none" stroke="currentColor" stroke-width="2.6">
<rect x="135" y="22" width="30" height="24"/><rect x="255" y="54" width="30" height="24"/><rect x="75" y="86" width="30" height="24"/>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle">
<text x="150" y="39">9</text><text x="270" y="71">5</text><text x="90" y="103">12</text>
</g>
<g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
<text x="6" y="39">h1(x) = 2</text><text x="6" y="71">h2(x) = 6</text><text x="6" y="103">h3(x) = 0</text>
<text x="165" y="138" text-anchor="middle">estimate(x) = min(9, 5, 12) = 5</text>
</g>
</svg>
</div>
<figcaption>A Count-Min sketch with d = 3 rows and w = 8 columns. Each row gives one overestimate of x's count, and the smallest is the least polluted.</figcaption>
</figure>

### Why it only overestimates

Counters are only ever incremented (assuming counts are non-negative). Every occurrence of $x$ increments all $d$ of $x$'s counters, so each of them is at least the true count $f_x$. Other items that hash to the same cell add to it and never subtract. So every row's counter is $f_x$ plus some non-negative **noise**, and

$$
\hat f_x = \min_{r} \text{table}[r][h_r(x)] \ \ge\ f_x .
$$

The error is one-sided, and that is why the minimum is the right way to combine rows: every row is an overestimate, so the smallest one is the closest to the truth. One lucky row with no heavy collisions is enough.

### The guarantee and its proof

Let $N$ be the total count of the stream (the sum of all increments). Choose

$$
w = \left\lceil \frac{e}{\varepsilon} \right\rceil, \qquad d = \left\lceil \ln \frac{1}{\delta} \right\rceil .
$$

**Claim.** For any item $x$, with probability at least $1 - \delta$,

$$
f_x \ \le\ \hat f_x \ \le\ f_x + \varepsilon N .
$$

**Proof.** The left inequality was shown above and always holds. For the right one, fix a row $r$ and let $Z_r$ be the noise in $x$'s cell: the total count of other items that collide with $x$ in that row. Each other item $y$ collides with $x$ with probability at most $1/w$ (this is where a universal hash family is needed), so by linearity of expectation

$$
E[Z_r] \le \sum_{y \ne x} \frac{f_y}{w} \le \frac{N}{w} \le \frac{\varepsilon N}{e}.
$$

The noise is non-negative, so Markov's inequality applies:

$$
\Pr[Z_r \ge \varepsilon N] \le \frac{E[Z_r]}{\varepsilon N} \le \frac{1}{e}.
$$

One row is "bad" with probability at most $1/e$, which is not impressive. But the estimate is wrong by more than $\varepsilon N$ only if **every** row is bad, and the rows use independent hash functions:

$$
\Pr[\hat f_x > f_x + \varepsilon N] \le \left(\frac{1}{e}\right)^{d} \le \delta .
$$

This is amplification by repetition again, in space instead of time. The width $w$ controls how large the error can be, and the depth $d$ controls how often that bound fails. Halving $\varepsilon$ doubles the memory. Squaring $\delta$ only doubles it too, because the depth is logarithmic.

Notice what the guarantee is relative to: the error is $\varepsilon N$, a fraction of the **whole stream**, not of the item's own count. For an item that makes up 5% of the stream, an error of 0.1% of the stream is excellent. For an item seen twice, the same error swamps the answer. Count-Min is a tool for the big items.

```python
class CountMin:
    def __init__(self, epsilon, delta):
        self.w = math.ceil(math.e / epsilon)
        self.d = math.ceil(math.log(1 / delta))
        self.table = [[0] * self.w for _ in range(self.d)]
        self.total = 0

    def add(self, item, count=1):
        self.total += count
        for r in range(self.d):
            self.table[r][hash64(item, r) % self.w] += count

    def estimate(self, item):
        return min(self.table[r][hash64(item, r) % self.w] for r in range(self.d))


def skewed_stream(n_items, length, rng):
    """Item i appears with probability proportional to 1 / (i + 1): a few heavy items, a long tail."""
    return rng.choices(range(n_items), weights=[1 / (i + 1) for i in range(n_items)], k=length)


def test_count_min_guarantee():
    rng = random.Random(10)
    epsilon, delta = 0.002, 0.01
    cm = CountMin(epsilon, delta)
    assert (cm.w, cm.d) == (1360, 5)                     # 6,800 counters for 5,000 possible items
    truth = Counter(skewed_stream(5000, 40_000, rng))
    for item, count in truth.items():
        cm.add(item, count)
    errors = [cm.estimate(item) - truth[item] for item in range(5000)]   # includes unseen items
    assert min(errors) >= 0                              # never an underestimate
    bad = sum(e > epsilon * cm.total for e in errors) / len(errors)
    assert bad <= delta                                  # the (epsilon, delta) guarantee
    assert cm.estimate(0) - truth[0] <= epsilon * cm.total and truth[0] > 4000
```

A few refinements are common. **Conservative update** increments only the counters that currently equal the minimum, which keeps the no-underestimate property and reduces noise. If the stream has deletions (negative updates), the minimum is no longer safe and the related Count sketch, which uses random signs and a median, is the usual choice. Two Count-Min sketches with the same dimensions and hash functions merge by adding their tables cell by cell.

### Heavy hitters

The classic use is finding the **heavy hitters**: all items whose count is at least a fraction $\varphi$ of the stream, such as every query making up at least 1% of traffic. The sketch cannot list its contents, so you keep a small set of candidates alongside it. On each arrival, update the sketch, ask for the item's estimate, and remember the item if the estimate is at least $\varphi$ times the stream so far.

Two guarantees come straight from the bounds above:

- **Nothing heavy is missed.** A true heavy hitter has $f_x \ge \varphi N$, and its estimate is never below $f_x$. At its last occurrence its estimate was already at least $\varphi$ times the stream length at that moment, so it was a candidate then, and the final check keeps it.
- **Little that is light gets in.** An item with $f_x < (\varphi - \varepsilon) N$ is reported only if its estimate is off by more than $\varepsilon N$, which has probability at most $\delta$.

```python
def heavy_hitters(stream, phi, epsilon, delta):
    """All items with frequency >= phi * N, plus (rarely) some with frequency >= (phi - epsilon) * N."""
    cm = CountMin(epsilon, delta)
    candidates = set()
    for item in stream:
        cm.add(item)
        if cm.estimate(item) >= phi * cm.total:
            candidates.add(item)
            if len(candidates) > 4 / phi:                # prune stale candidates now and then
                candidates = {c for c in candidates if cm.estimate(c) >= phi * cm.total}
    return {c for c in candidates if cm.estimate(c) >= phi * cm.total}


def test_heavy_hitters():
    rng = random.Random(11)
    stream = skewed_stream(3000, 20_000, rng)
    truth, n = Counter(stream), len(stream)
    phi, epsilon = 0.02, 0.004
    found = heavy_hitters(stream, phi, epsilon, delta=0.01)
    assert {x for x, c in truth.items() if c >= phi * n} <= found          # none missed
    assert all(truth[x] >= (phi - epsilon) * n for x in found)             # nothing light reported
    assert 3 <= len(found) <= 12
```

Pruning is safe for the same reason nothing heavy is missed: a pruned item that later becomes heavy must occur again, and it re-enters the candidate set at that occurrence.

## HyperLogLog

The third question is "how many **distinct** items have I seen?": unique visitors, distinct search queries, the cardinality of a column. The exact answer needs a set of everything seen, which is memory proportional to the answer. **HyperLogLog** estimates it to within a couple of percent using a few kilobytes, for cardinalities into the billions.

### The leading-zeros intuition

Hash every item to a string of random-looking bits. Duplicates hash to the same string, so they cannot affect anything that depends only on the **set** of hash values. That takes care of "distinct" for free.

Now think of each hash as a sequence of coin flips. A hash starts with a 0 half the time, with 00 a quarter of the time, and with $r - 1$ zeros followed by a 1 with probability $2^{-r}$. Long runs of leading zeros are rare events, and rare events are evidence of many attempts. If the longest run you have seen is 10 zeros, an event with probability about one in a thousand, you have probably hashed something like a thousand distinct items. If someone tells you their best streak of heads was 3, they did not flip many coins. If it was 20, they flipped around a million.

So define $\rho(h)$ as the position of the first 1 bit of $h$ (1 if the hash starts with 1, 2 if it starts with 01, and so on), keep only $R = \max \rho$ over the stream, and estimate the number of distinct items as roughly $2^R$. The whole state is one small integer. With 64-bit hashes it never exceeds 64, so it fits in 6 or 7 bits: about $\log_2 \log_2$ of the largest cardinality that can be counted. That double logarithm is where the name comes from.

### Why one estimator is too noisy

The estimate $2^R$ can only ever be a power of two, so it is off by up to a factor of two before any randomness enters. Worse, $R$ has a heavy upper tail. A single item with an unusually long run of zeros inflates the estimate permanently, and the chance that $R$ overshoots by $c$ extra bits is about $2^{-c}$: a 4-fold overestimate happens about a quarter of the time. In fact, with unlimited hash bits the **expected value** of $2^R$ is infinite, because each larger value of $R$ is half as likely and twice as costly.

```python
def rho(value, bits):
    """Position of the leftmost 1 in a `bits`-bit value (1-based); bits + 1 if the value is 0."""
    return bits - value.bit_length() + 1


assert [rho(v, 4) for v in (0b1000, 0b0100, 0b0011, 0b0001, 0)] == [1, 2, 3, 4, 5]


def test_single_estimator_is_noisy():
    rng = random.Random(12)
    n = 1000
    estimates = sorted(
        2 ** max(rho(rng.getrandbits(64), 64) for _ in range(n))     # n distinct items, one register
        for _ in range(300)
    )
    assert all(e & (e - 1) == 0 for e in estimates)                  # only powers of two
    assert estimates[270] / estimates[30] >= 8                       # 10th to 90th percentile: 8x apart
    assert estimates[-1] >= 16 * n                                   # and occasional huge overshoots
```

### Stochastic averaging and the harmonic mean

The cure for a noisy estimator is to average many of them. The obvious way, $m$ different hash functions, would cost $m$ hash evaluations per item. HyperLogLog uses a cheaper trick called **stochastic averaging**: one hash, split in two. The first $b$ bits choose one of $m = 2^b$ **registers**. The remaining bits supply the run of zeros, and the chosen register keeps the maximum $\rho$ it has seen.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 330 124" width="330" role="img" aria-label="A hash value shown as sixteen bits. The first four bits, 0110, select register 6. The remaining bits begin 0001, so the first one bit is at position 4. Register 6 is updated to the maximum of its old value and 4.">
<g fill="none" stroke="currentColor" stroke-width="1.2">
<rect x="21" y="44" width="18" height="24"/><rect x="39" y="44" width="18" height="24"/><rect x="57" y="44" width="18" height="24"/><rect x="75" y="44" width="18" height="24"/><rect x="93" y="44" width="18" height="24"/><rect x="111" y="44" width="18" height="24"/><rect x="129" y="44" width="18" height="24"/><rect x="147" y="44" width="18" height="24"/><rect x="165" y="44" width="18" height="24"/><rect x="183" y="44" width="18" height="24"/><rect x="201" y="44" width="18" height="24"/><rect x="219" y="44" width="18" height="24"/><rect x="237" y="44" width="18" height="24"/><rect x="255" y="44" width="18" height="24"/><rect x="273" y="44" width="18" height="24"/><rect x="291" y="44" width="18" height="24"/>
<path d="M21 36 L21 28 L93 28 L93 36" stroke-width="1.8"/>
<path d="M95 36 L95 28 L165 28 L165 36" stroke-width="1.8" stroke-dasharray="5 3"/>
<path d="M93 40 L93 72" stroke-width="2.6"/>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle">
<text x="30" y="61">0</text><text x="48" y="61">1</text><text x="66" y="61">1</text><text x="84" y="61">0</text><text x="102" y="61">0</text><text x="120" y="61">0</text><text x="138" y="61">0</text><text x="156" y="61">1</text><text x="174" y="61">0</text><text x="192" y="61">1</text><text x="210" y="61">1</text><text x="228" y="61">0</text><text x="246" y="61">1</text><text x="264" y="61">0</text><text x="282" y="61">0</text><text x="300" y="61">1</text>
<text x="165" y="100">reg[6] = max(reg[6], 4)</text>
</g>
<g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
<text x="57" y="20">register 6</text><text x="140" y="20">first 1 at position 4</text>
<text x="165" y="118">b = 4 index bits, the rest feed the zero run</text>
</g>
</svg>
</div>
<figcaption>One hash does two jobs. The first b bits pick a register, and the position of the first 1 among the remaining bits is that register's candidate value.</figcaption>
</figure>

Each register sees about $n/m$ of the distinct items, so each $2^{M_j}$ is a rough estimate of $n/m$. The remaining question is how to combine them. The ordinary average is the wrong tool, for the reason just seen: the values $2^{M_j}$ have a heavy upper tail, and one inflated register would drag the mean up. HyperLogLog uses the **harmonic mean** instead, the reciprocal of the average of reciprocals. A register with a huge $2^{M_j}$ contributes a reciprocal near zero, which barely moves the sum, so outliers on the high side are tamed. The estimate is

$$
E = \alpha_m \, m^2 \left( \sum_{j=1}^{m} 2^{-M_j} \right)^{-1},
$$

which is $m$ (to scale a per-register estimate up to the whole stream) times the harmonic mean $m / \sum_j 2^{-M_j}$, times a constant $\alpha_m$ that removes a systematic bias. For $m \ge 128$, $\alpha_m = 0.7213 / (1 + 1.079 / m)$.

**How accurate is it?** Flajolet, Fusy, Gandouet and Meunier showed that the relative standard error is about

$$
\frac{1.04}{\sqrt{m}} .
$$

The $1/\sqrt{m}$ is the usual gain from averaging $m$ estimates. With $m = 2^{14} = 16{,}384$ registers of 6 bits each, that is 12 kilobytes of memory for a standard error of 0.81%, whether the true count is fifty thousand or five billion. To halve the error you need four times the registers.

One correction is needed at the low end. When $n$ is small compared with $m$, many registers are still empty and the formula above overestimates. In that range the number of empty registers $V$ is itself a good gauge, and the algorithm switches to **linear counting**: $m \ln(m / V)$, which comes from the same "probability a cell is still empty" calculation as the Bloom filter. The original paper makes the switch when $E \le 2.5m$.

```python
class HyperLogLog:
    def __init__(self, b, seed=0):
        self.b, self.m, self.seed = b, 1 << b, seed
        self.registers = [0] * self.m

    def add(self, item):
        h = hash64(item, self.seed)
        j = h >> (64 - self.b)                          # first b bits choose the register
        rest = h & ((1 << (64 - self.b)) - 1)           # the other 64 - b bits
        self.registers[j] = max(self.registers[j], rho(rest, 64 - self.b))

    def count(self):
        m = self.m
        alpha = 0.7213 / (1 + 1.079 / m)                # valid for m >= 128
        raw = alpha * m * m / sum(2.0 ** -r for r in self.registers)
        empty = self.registers.count(0)
        if raw <= 2.5 * m and empty:
            return m * math.log(m / empty)              # small range: linear counting
        return raw

    def merge(self, other):
        assert (self.b, self.seed) == (other.b, other.seed)
        self.registers = [max(x, y) for x, y in zip(self.registers, other.registers)]


def test_hyperloglog_error_matches_theory():
    b = 10                                              # m = 1024 registers
    predicted = 1.04 / math.sqrt(1 << b)                # 3.25%
    for n in (300, 20_000):                             # linear-counting range, then the main range
        relative_errors = []
        for seed in range(16):
            hll = HyperLogLog(b, seed)
            for i in range(n):
                hll.add(i)
                if i % 4 == 0:
                    hll.add(i)                          # duplicates must not matter
            relative_errors.append(hll.count() / n - 1)
        rms = math.sqrt(sum(e * e for e in relative_errors) / len(relative_errors))
        assert rms < 1.6 * predicted
        assert max(abs(e) for e in relative_errors) < 4 * predicted
        if n == 20_000:
            assert rms > 0.4 * predicted                # the error is real, and of the predicted size
```

### Mergeability

A register holds a maximum, and the maximum over a union is the maximum of the maxima. So two HyperLogLog sketches built with the same hash function and the same $m$ combine by taking the register-wise maximum, and the result is **identical** to the sketch you would have built from the combined stream. No accuracy is lost, however many sketches are merged.

This is what makes the structure so useful in practice. Each server, or each hour of data, keeps its own 12 kilobyte sketch. "Distinct users this week" is a merge of seven daily sketches, with users who appeared on several days counted once, and nobody has to ship or rescan raw data. Exact distinct counts do not combine this way: knowing Monday had 1,000 users and Tuesday 1,200 tells you nothing about the union without the sets themselves.

```python
def test_hyperloglog_merge_is_lossless():
    monday, tuesday, both = HyperLogLog(10), HyperLogLog(10), HyperLogLog(10)
    for user in range(0, 6000):
        monday.add(user)
        both.add(user)
    for user in range(4000, 12_000):                    # 2,000 users overlap
        tuesday.add(user)
        both.add(user)
    monday.merge(tuesday)
    assert monday.registers == both.registers           # exactly the sketch of the union
    assert abs(monday.count() / 12_000 - 1) < 0.13      # within 4 standard errors of 12,000
```

Intersections do not come for free. You can estimate $\lvert A \cap B \rvert$ as $\lvert A \rvert + \lvert B \rvert - \lvert A \cup B \rvert$, but the errors of three estimates add, so the result is unreliable when the intersection is small relative to the sets. For set **similarity**, the right sketch is [MinHash](../llms/pretraining-data#minhash-a-sketch-that-preserves-jaccard).

## Choosing a structure

| Structure | Question it answers | Memory | Error |
|---|---|---|---|
| Bloom filter | Is $x$ in the set? | About $1.44 \log_2(1/p)$ bits per element | False positives at rate $p$, no false negatives |
| Count-Min sketch | How often did $x$ occur? | $\lceil e/\varepsilon \rceil \times \lceil \ln(1/\delta) \rceil$ counters | Overestimates by at most $\varepsilon N$ with probability $1 - \delta$ |
| HyperLogLog | How many distinct items? | $m$ registers of 6 bits | Standard error about $1.04/\sqrt{m}$, both directions |
| MinHash | How similar are two sets? | $k$ hash values per set | Standard error about $1/\sqrt{k}$ on Jaccard similarity |
| Reservoir sample | What does a typical item look like? | $k$ items | Sampling error, shrinking like $1/\sqrt{k}$ |

All of these appear together in stream processing, where data arrives faster than it can be stored; see [Batch and stream processing](../system-design/batch-and-stream-processing) and the sketches unit of [CS 6350 Big Data](../coursework/cs-6350-big-data).

### When exact structures are still right

Sketches are impressive enough that it is tempting to use them everywhere. Most of the time a plain hash set, hash map or sorted array is the better choice.

- **The data fits in memory.** A few million keys in a `set` or `dict` is not a problem on ordinary hardware. An exact answer with no parameters to tune beats an approximate one unless memory or network transfer is truly the constraint.
- **An error has a real cost.** Billing by usage, enforcing a uniqueness constraint, deciding whether a password has been revoked: a 1% false-positive rate means 1% of customers get a wrong outcome. Sketches are for dashboards, planning and filtering, not for ledgers.
- **You need more than the one question.** A Bloom filter cannot list its members or delete. A Count-Min sketch cannot list its keys. HyperLogLog cannot tell you **which** users were distinct. If the next feature request is "show me the items", you need the items.
- **The interesting items are small.** Count-Min's error is a fraction of the whole stream, so counts for rare items are mostly noise.
- **A filter would not filter.** A Bloom filter saves work only when most lookups are for absent keys. If nearly every query is for a key that exists, every query passes the filter and then does the real lookup anyway.

The most common production pattern combines both: a sketch in memory in front of an exact structure on disk. The Bloom filter says "definitely not here" cheaply for most misses, and the exact structure settles the rest. The sketch never has the final word on a "yes".

## Common traps

- **Confusing expected time with average-case time.** "Expected $O(n \log n)$" for randomized quicksort holds for every input. It is not a statement about typical inputs.
- **Using the wrong range in a shuffle.** `j` must be drawn from $0$ to $i$ inclusive. Drawing from the whole array is biased, and excluding $i$ produces only cycles.
- **Random numbers modulo $n$.** Reducing a fixed-width random integer modulo $n$ is biased unless $n$ divides the range. Use the library's bounded generator, which rejects and redraws.
- **Seeding with something guessable** (the time, a constant) when an adversary is involved. A random pivot or hash seed protects you only while it is secret.
- **Reservoir sampling with probability $1/k$ or $k/n$.** The replacement probability at step $t$ is $k/t$, where $t$ counts items seen so far. You do not know $n$, which is the whole point.
- **Binary search off by one in a weighted pick.** With a real-valued dart in $[0, W)$, search for the first prefix sum strictly greater than it. With an integer in $1..W$, search for the first prefix sum greater than or equal to it. Mixing the two gives zero-weight items a chance or shifts probability to a neighbor.
- **Deleting from a plain Bloom filter**, or removing an item from a counting filter that was never added. Both create false negatives, which breaks the one promise the structure makes.
- **Overfilling a Bloom filter.** The false-positive rate is set by $n/m$. Inserting ten times the planned number of items silently makes the filter nearly useless.
- **Reading Count-Min's guarantee as relative error.** The bound is $\varepsilon N$, not $\varepsilon f_x$. It says little about rare items.
- **Taking the minimum when counts can go down.** With negative updates a Count-Min row can underestimate, so the minimum is no longer an upper-bounded overestimate.
- **Merging sketches built with different hash functions or sizes.** Bloom filters, Count-Min sketches and HyperLogLogs only merge when their parameters and seeds match exactly.
- **Subtracting HyperLogLog estimates to get an intersection** and trusting the result when the intersection is small.

## Explain it simply

Imagine you run the door at a huge festival and someone asks three questions: has this person been in before, how many times has this person come through, and how many different people came in total. Writing down every name would answer all three, but you only have an index card.

For the first question, you give every person three numbered stamps chosen by their name, and you ink those three squares on a grid. When someone arrives, you look at their three squares. If one is blank, they have certainly never been in. If all three are inked, they probably have, though it could be that other people's stamps happened to cover them. That is a Bloom filter.

For the second, you keep a few rows of tally marks and each person's name picks one tally in each row. Tallies get shared, so each one may be too high but never too low, and you trust the smallest. That is Count-Min.

For the third, you ask everyone to flip a coin until it lands tails and tell you how many heads they got first, the same number every time for the same person. You only remember the longest streak. A streak of ten heads is a one-in-a-thousand event, so seeing one suggests about a thousand different people. To steady the guess, you split people into many groups, remember each group's record, and combine them. That is HyperLogLog.

The rest of the chapter is about being fair with dice: shuffling a deck so every order is equally likely, picking a winner from a line of unknown length by letting each newcomer take the prize with a shrinking chance, and choosing pivots at random so that no one can hand you a deck arranged to make you slow.

## Practice questions

1. Classify each as Las Vegas or Monte Carlo and say what is random: randomized quicksort, a Bloom filter query, Freivalds' check, rejection sampling for a uniform integer.
2. A Monte Carlo test never raises a false alarm and misses a real problem with probability at most $1/2$. How many independent repetitions bring the miss probability below $10^{-9}$? How would you turn a Las Vegas algorithm with expected time $T$ into a Monte Carlo one that fails at most 1% of the time?
3. Explain, by counting, why the shuffle that swaps each position with a uniformly random index of the whole array cannot be uniform for $n = 3$. What are the actual probabilities?
4. In reservoir sampling with $k = 1$ over 10 items, write the product that gives the probability that the third item is the final answer, and evaluate it.
5. For weights $1, 1, 2, 4$: give the prefix array, say which index a dart at $3.2$ selects, and describe the alias table.
6. In randomized quicksort on 9 distinct elements, what is the probability that the 3rd and 7th smallest are compared? Why are the smallest and second smallest always compared?
7. Roughly how many comparisons does randomized quicksort make on 1,000 elements in expectation? Why does the "good pivot" argument give $O(n)$ for quickselect?
8. You need a Bloom filter for 1,000,000 keys with a 1% false-positive rate. How many bits and how many hash functions? What fraction of the bits will be set when it is full?
9. A Count-Min sketch must estimate counts to within 0.1% of the stream length with 99% confidence. Give $w$ and $d$. Why can the estimate never be too low?
10. A HyperLogLog has 4,096 registers. What is its standard error? How many registers would you need for about 0.5%? How do you combine sketches from two servers?
11. Why does HyperLogLog use a harmonic mean instead of an ordinary average of the per-register estimates?
12. Give two situations where a hash set is a better choice than a Bloom filter.

::: details Answers
1. Quicksort: Las Vegas (always sorted, random running time). Bloom filter query: Monte Carlo with one-sided error (fixed $k$ probes, false positives only). Freivalds: Monte Carlo with one-sided error (fixed time, may accept a wrong product). Rejection sampling: Las Vegas (the output is exactly uniform, the number of draws is random).
2. $2^{-t} < 10^{-9}$ needs $t = 30$, since $2^{30} \approx 1.07 \times 10^9$. For the conversion, stop after $100T$ steps: by Markov's inequality the running time exceeds 100 times its mean with probability at most $1/100$. (Or run $\lceil \log_2 100 \rceil = 7$ independent attempts of $2T$ steps each, which is cheaper.)
3. There are $3^3 = 27$ equally likely runs and $3! = 6$ permutations. A uniform result would need $27/6 = 4.5$ runs per permutation, which is impossible. Three permutations get 4 runs ($4/27 \approx 0.148$) and three get 5 ($5/27 \approx 0.185$).
4. Chosen at step 3 with probability $\frac13$, then survives steps 4 to 10: $\frac13 \cdot \frac34 \cdot \frac45 \cdot \frac56 \cdot \frac67 \cdot \frac78 \cdot \frac89 \cdot \frac{9}{10} = \frac{1}{10}$.
5. Prefix sums $[1, 2, 4, 8]$. The first prefix sum greater than $3.2$ is 4, at index 2. Alias table: scaled weights $0.5, 0.5, 1, 2$. Columns 0 and 1 are half their own item and half item 3. Columns 2 and 3 are entirely their own items.
6. $\frac{2}{7 - 3 + 1} = \frac25$: of the five elements ranked 3 to 7, the pair is compared exactly when the first of them chosen as a pivot is one of the two ends. Adjacent ranks form a block of two, so whichever is picked first is one of the pair and is compared with the other: probability $\frac22 = 1$.
7. $2(n+1)H_n - 4n \approx 10{,}986$ for $n = 1000$ (the leading term $2n \ln n \approx 13{,}816$ overshoots because of the $-2.85n$ correction). Quickselect: a random pivot is in the middle half with probability at least $\frac12$, and such a pivot shrinks the problem to at most $\frac34$ of its size. So each size class lasts 2 rounds in expectation, and the costs form a geometric series $2n(1 + \frac34 + \frac{9}{16} + \dots) = 8n$.
8. $m/n = \ln(100) / (\ln 2)^2 \approx 9.59$ bits per key, so about 9.59 million bits, roughly 1.2 megabytes. $k = 9.59 \times \ln 2 \approx 6.6$, so 7 hash functions. At the optimum about half the bits are set.
9. $w = \lceil e / 0.001 \rceil = 2719$ and $d = \lceil \ln 100 \rceil = 5$, so 13,595 counters. Every occurrence of an item increments all of its own counters, and collisions only add, so each counter is at least the true count and so is their minimum.
10. $1.04 / \sqrt{4096} = 1.625\%$. For 0.5%: $m \ge (1.04 / 0.005)^2 \approx 43{,}264$, so the next power of two, $2^{16} = 65{,}536$ (which gives about 0.41%). Merge by taking the maximum of each pair of corresponding registers, provided both sketches use the same hash function and size.
11. The per-register estimates $2^{M_j}$ have a heavy upper tail: a register overshoots by a factor $2^c$ with probability about $2^{-c}$, so a few registers are far too large and would dominate an ordinary mean. In a harmonic mean those registers contribute tiny reciprocals and have little effect.
12. Any two of: the keys fit comfortably in memory; a false positive is unacceptable (uniqueness, security or money); you need to delete, enumerate or count members; most queries are for keys that are present, so the filter rejects almost nothing.
:::

```python
def test_practice_answers():
    assert 2 ** 30 > 10 ** 9 > 2 ** 29
    survive = Fraction(1, 3)
    for t in range(4, 11):
        survive *= Fraction(t - 1, t)
    assert survive == Fraction(1, 10)
    m_bits, k_hashes = bloom_parameters(10 ** 6, 0.01)
    assert round(m_bits / 10 ** 6, 2) == 9.59 and k_hashes == 7
    sketch = CountMin(0.001, 0.01)
    assert (sketch.w, sketch.d, sketch.w * sketch.d) == (2719, 5, 13_595)
    assert abs(1.04 / math.sqrt(4096) - 0.01625) < 1e-9
    assert 2 ** 15 < (1.04 / 0.005) ** 2 < 2 ** 16
```

## Suggested problems

- [384. Shuffle an Array](https://leetcode.com/problems/shuffle-an-array/): Fisher-Yates, with the inclusive range.
- [382. Linked List Random Node](https://leetcode.com/problems/linked-list-random-node/): reservoir sampling with $k = 1$.
- [398. Random Pick Index](https://leetcode.com/problems/random-pick-index/): reservoir sampling over the matching positions only.
- [528. Random Pick with Weight](https://leetcode.com/problems/random-pick-with-weight/): prefix sums and binary search, then try the alias method.
- [215. Kth Largest Element in an Array](https://leetcode.com/problems/kth-largest-element-in-an-array/): randomized quickselect.
- [380. Insert Delete GetRandom O(1)](https://leetcode.com/problems/insert-delete-getrandom-o1/): a uniform pick needs an array, and deletion needs a swap with the last slot.
- [470. Implement Rand10() Using Rand7()](https://leetcode.com/problems/implement-rand10-using-rand7/): rejection sampling.
- [478. Generate Random Point in a Circle](https://leetcode.com/problems/generate-random-point-in-a-circle/): rejection sampling from the bounding square, or a square-root transform.

## Further reading

- Jeff Erickson, [lecture notes on randomized algorithms: nuts and bolts](https://courses.grainger.illinois.edu/cs473/sp2017/notes/02-nutsbolts.pdf) (University of Illinois, CS 473). Expected-comparison analysis of randomized quicksort by way of the nuts-and-bolts matching problem. Free.
- Andrei Broder and Michael Mitzenmacher, ["Network Applications of Bloom Filters: A Survey"](https://projecteuclid.org/euclid.im/1109191032), *Internet Mathematics*, 2004. The standard derivation of the false-positive rate, counting filters and many uses. Open access.
- Graham Cormode and S. Muthukrishnan, ["An improved data stream summary: the count-min sketch and its applications"](https://www.cs.ox.ac.uk/people/graham.cormode/pubs/html/CormodeMuthukrishnan04CMJalg.html), *Journal of Algorithms*, 2005. The original paper, with the Markov-inequality proof and the heavy-hitters application. Linked from the author's publication page.
- Philippe Flajolet, Éric Fusy, Olivier Gandouet and Frédéric Meunier, ["HyperLogLog: the analysis of a near-optimal cardinality estimation algorithm"](https://dmtcs.episciences.org/3545/pdf), *Discrete Mathematics and Theoretical Computer Science* (AofA proceedings), 2007. The source of the estimator, the constant $\alpha_m$ and the $1.04/\sqrt{m}$ error. Open access.
- Pavlos Efraimidis, ["Weighted Random Sampling over Data Streams"](https://arxiv.org/pdf/1012.0256), arXiv, 2010. A survey by one of the authors of the $u^{1/w}$ key method for weighted reservoir sampling.
- Wikipedia, [Alias method](https://en.wikipedia.org/wiki/Alias_method) (CC BY-SA). Walker's table and Vose's linear-time construction, with references to the original papers.
- Jeffrey Vitter, "Random sampling with a reservoir", *ACM Transactions on Mathematical Software*, 1985. Algorithm R and the faster skipping variants.
- Burton Bloom, "Space/time trade-offs in hash coding with allowable errors", *Communications of the ACM*, 1970, and Larry Carter and Mark Wegman, "Universal classes of hash functions", *Journal of Computer and System Sciences*, 1979. The original Bloom filter and universal hashing papers.
