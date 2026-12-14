---
title: "Probabilistic graphical models"
description: "Bayesian networks, Markov random fields, variable elimination, belief propagation, hidden Markov models, Kalman and particle filters, with runnable code."
seoTitle: "Probabilistic graphical models, HMMs and Kalman filters"
---

# Probabilistic graphical models

A **probabilistic graphical model** is a joint probability distribution over many variables, written as a product of small pieces, with a graph that records which variables each piece touches. The graph says which variables are independent of which, and the same graph tells an algorithm how to compute answers without ever writing the full distribution down.

## Where this fits

Almost every model in this book is a probability distribution over several variables at once: words in a sentence, pixels in an image, the hidden position of a robot and its noisy sensor readings. [Probability](../math/probability) gives the rules (the product rule, the sum rule, Bayes' theorem), and those rules are enough to answer any question in principle. On their own they do not scale, because a distribution over many variables is too large to store or sum over. Graphical models are the bookkeeping that makes the rules usable.

This chapter builds on several earlier ones and tries not to repeat them:

- [Bayesian inference](../math/bayesian-inference) for [conjugate updating](../math/bayesian-inference#conjugate-updating), [Markov chains](../math/bayesian-inference#markov-chains), [MCMC](../math/bayesian-inference#mcmc-sampling-from-the-posterior) and [variational inference](../math/bayesian-inference#variational-inference).
- [Causal inference](./causal-inference#causal-graphs) for directed acyclic graphs, the chain, fork and collider, and d-separation. The same graphs appear here with a weaker meaning, and the difference matters.
- [The multivariate normal](../math/distributions#the-multivariate-normal) and its conditioning rule, which is the whole content of the Kalman filter.
- [Gaussian mixtures and EM](./clustering#gaussian-mixture-models-and-em), the simplest model with a hidden variable. Hidden Markov models are a mixture model whose hidden labels form a chain.
- [Dynamic programming](../dsa/dynamic-programming), because every exact algorithm in this chapter is a dynamic program over a graph.

Several chapters already use special cases: [naive Bayes](./svm-and-knn#naive-bayes), the [HMM tagger](../nlp/pre-transformer-nlp#hidden-markov-models) and the [linear-chain CRF](../nlp/transformer-era-nlp#crfs-for-sequence-labeling). This chapter is the general theory those are instances of, plus the continuous-state case used in [time series](./time-series) and tracking.

## Why a graph

### The cost of a joint distribution

Take $n$ binary variables. Their joint distribution assigns a probability to each of the $2^n$ possible assignments, and since the probabilities sum to one, it has $2^n - 1$ free numbers. For 5 variables that is 31. For 30 it is about a billion. For the 784 pixels of a small black-and-white image it is a number with 237 digits.

Storage is only the first problem. Every number has to be estimated from data, and every question requires a sum over the table: the probability that variable 1 is true is a sum of $2^{n-1}$ entries. A model with no structure can be neither stored, learned nor queried.

### Conditional independence is the saving

The way out is that most variables do not interact directly. Two variables $X$ and $Y$ are **conditionally independent** given $Z$, written $X \perp Y \mid Z$, when

$$
P(X, Y \mid Z) = P(X \mid Z)\, P(Y \mid Z),
$$

or equivalently $P(X \mid Y, Z) = P(X \mid Z)$: once you know $Z$, learning $Y$ tells you nothing further about $X$. Whether your neighbor phones you depends on whether your alarm is ringing, but given that it is ringing, not on why.

Each such statement removes numbers from the table. In the extreme case where all $n$ variables are fully independent, the joint is a product of $n$ one-variable distributions and needs $n$ numbers. Real problems sit in between: each variable depends directly on a few others, and on everything else only through them.

A graph states which direct dependencies exist: one node per variable, with an edge between variables that interact directly. The picture then does three jobs:

1. **Representation.** It defines the distribution as a product of small tables, one per node or per group of connected nodes.
2. **Independence.** It lets you read off which conditional independences hold, without touching a number.
3. **Computation.** It tells inference algorithms in which order to do sums so that no large table is ever built.

There are two families. **Directed** models (Bayesian networks) use arrows and conditional probability tables. **Undirected** models (Markov random fields) use plain edges and unnormalized compatibility scores. We start with the directed kind.

## Bayesian networks

### The factorization

The chain rule of probability writes any joint distribution as a product of conditionals, in any order you like:

$$
P(x_1, \ldots, x_n) = \prod_{i=1}^{n} P(x_i \mid x_1, \ldots, x_{i-1}).
$$

This is always true and saves nothing: the last factor is as big as the original table. The saving comes from an assumption. Suppose each variable, given a small set of earlier variables called its **parents**, is independent of all the other earlier ones. Then every factor shrinks to

$$
P(x_1, \ldots, x_n) = \prod_{i=1}^{n} P\big(x_i \mid \operatorname{pa}(x_i)\big).
$$

A **Bayesian network** is a directed acyclic graph with one node per variable, together with one conditional distribution $P(x_i \mid \operatorname{pa}(x_i))$ per node, where the parents are the nodes with arrows into $x_i$. The joint distribution is defined to be the product above. For discrete variables each conditional is a table with one row per setting of the parents, called a **conditional probability table** (CPT).

The graph must be acyclic so that an ordering with parents before children exists. That ordering is what makes the product a valid application of the chain rule, and so guarantees that the product of locally normalized tables sums to one with no further work. Undirected models lack this property and pay for it.

**Counting parameters.** A binary node with $k$ binary parents needs $2^k$ numbers (one probability for each parent setting). A network of $n$ binary nodes with at most $k$ parents each needs at most $n\, 2^k$ numbers instead of $2^n - 1$: linear in $n$ and exponential only in the number of parents.

### A network built by hand

A house has an alarm. A burglary ($B$) sets it off, and so, less reliably, does an earthquake ($E$). When the alarm ($A$) rings, a neighbor usually calls ($C$). Independently of all that, earthquakes are reported on the radio ($R$).

Writing down what directly influences what gives five small tables:

<figure>
<svg viewBox="0 0 360 280" width="360" role="img" aria-label="A Bayesian network with five nodes. Burglary and earthquake both point to alarm, alarm points to call, earthquake points to radio. Each node has its conditional probability table beside it.">
  <defs><marker id="ah-pgm-bn" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <circle cx="70" cy="60" r="16"/><circle cx="230" cy="60" r="16"/><circle cx="150" cy="150" r="16"/><circle cx="150" cy="248" r="16"/><circle cx="310" cy="150" r="16"/>
    <path d="M80.6 72 L138 136.5" marker-end="url(#ah-pgm-bn)"/>
    <path d="M219.4 72 L162 136.5" marker-end="url(#ah-pgm-bn)"/>
    <path d="M240.6 72 L298 136.5" marker-end="url(#ah-pgm-bn)"/>
    <path d="M150 166 L150 230" marker-end="url(#ah-pgm-bn)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="70" y="65">B</text><text x="230" y="65">E</text><text x="150" y="155">A</text><text x="150" y="253">C</text><text x="310" y="155">R</text>
    <g font-size="12">
      <text x="70" y="30">P(b) = 0.01</text>
      <text x="230" y="30">P(e) = 0.02</text>
      <g text-anchor="start">
        <text x="6" y="130">P(a | B, E)</text>
        <text x="6" y="148">b, e: 0.95</text>
        <text x="6" y="164">b, ¬e: 0.90</text>
        <text x="6" y="180">¬b, e: 0.30</text>
        <text x="6" y="196">¬b, ¬e: 0.01</text>
        <text x="176" y="244">P(c | a) = 0.80</text>
        <text x="176" y="260">P(c | ¬a) = 0.05</text>
      </g>
      <text x="296" y="190">P(r | e) = 0.90</text>
      <text x="296" y="206">P(r | ¬e) = 0.001</text>
    </g>
  </g>
</svg>
<figcaption>The alarm network. B is burglary, E earthquake, A alarm, C the neighbor's call, R a radio report. Each node stores only the probability of being true for each setting of its parents: 1 + 1 + 4 + 2 + 2 = 10 numbers define a distribution over 32 outcomes.</figcaption>
</figure>

The joint probability of any complete assignment is one entry from each table, multiplied. For "burglary, no earthquake, alarm rings, neighbor calls, nothing on the radio":

$$
P(b, \lnot e, a, c, \lnot r) = \underbrace{0.01}_{P(b)} \times \underbrace{0.98}_{P(\lnot e)} \times \underbrace{0.90}_{P(a \mid b, \lnot e)} \times \underbrace{0.80}_{P(c \mid a)} \times \underbrace{0.999}_{P(\lnot r \mid \lnot e)} \approx 0.00705.
$$

In code a network is a dictionary of tables. The function `enumerate_posterior` answers any question by brute force, and is the reference every faster algorithm in this chapter is checked against.

```python
import itertools
import math
import numpy as np

# Each node: (parents, table). The table has one axis per parent, then one
# axis for the node itself, so table[parent values..., value] is a probability.
ALARM_NET = {
    "B": ((), np.array([0.99, 0.01])),                       # burglary
    "E": ((), np.array([0.98, 0.02])),                       # earthquake
    "A": (("B", "E"), np.array([[[0.99, 0.01], [0.70, 0.30]],
                                [[0.10, 0.90], [0.05, 0.95]]])),  # alarm
    "C": (("A",), np.array([[0.95, 0.05], [0.20, 0.80]])),   # neighbor calls
    "R": (("E",), np.array([[0.999, 0.001], [0.10, 0.90]])), # radio report
}
ALARM_ORDER = ["B", "E", "A", "C", "R"]   # a topological order: parents first


def joint_probability(net, assignment):
    """P(assignment) as the product of one table entry per node."""
    p = 1.0
    for var, (parents, table) in net.items():
        index = tuple(assignment[q] for q in parents) + (assignment[var],)
        p *= table[index]
    return p


def enumerate_posterior(net, order, query, evidence):
    """P(query | evidence) by summing the joint over every assignment."""
    scores = np.zeros(2)
    for values in itertools.product([0, 1], repeat=len(order)):
        assignment = dict(zip(order, values))
        if all(assignment[v] == x for v, x in evidence.items()):
            scores[assignment[query]] += joint_probability(net, assignment)
    return scores / scores.sum()


# The factorization defines a proper distribution: the 32 products sum to 1.
total = sum(joint_probability(ALARM_NET, dict(zip(ALARM_ORDER, v)))
            for v in itertools.product([0, 1], repeat=5))
assert abs(total - 1.0) < 1e-12

# One entry by hand: burglary, no earthquake, alarm, call, no radio report.
p_hand = 0.01 * 0.98 * 0.90 * 0.80 * 0.999
assert abs(joint_probability(ALARM_NET, dict(B=1, E=0, A=1, C=1, R=0)) - p_hand) < 1e-15

# 10 free parameters instead of 2^5 - 1 = 31.
n_params = sum(table.size // 2 for _, table in ALARM_NET.values())
assert n_params == 10
```

### Reading independence off the graph

The factorization implies many more independences than the ones used to build it. They can all be read from the graph with the rule taught in [Causal inference](./causal-inference#three-building-blocks), which carries over unchanged because it is a fact about factorizations, not about causation.

In two sentences: a path between two variables carries dependence through a chain $X \to M \to Y$ or a fork $X \leftarrow Z \to Y$ unless the middle variable is observed, in which case it is blocked. A collider $X \to C \leftarrow Y$ is the reverse: it blocks the path unless $C$ or one of its descendants is observed, in which case it opens. Two variables are [d-separated](./causal-inference#d-separation-in-plain-terms) by a set of observed variables when every path between them is blocked, and d-separation in the graph guarantees conditional independence in every distribution that factorizes over it.

Applied to the alarm network:

- $B$ and $E$ are independent with nothing observed: the only paths between them run through the collider $A$.
- $B$ and $C$ are dependent (chain through $A$), but independent given $A$.
- $R$ and $A$ are dependent (fork at $E$), but independent given $E$.
- $B$ and $R$ are independent, until $A$ or $C$ is observed.

One local summary is worth remembering. Each node is independent of the entire rest of the network given its **Markov blanket**: its parents, its children and its children's other parents. These are exactly the variables that share a table with the node, which is why the blanket reappears in Gibbs sampling.

### Explaining away

Here is the collider with numbers. Before any evidence, a burglary has probability 0.01. Suppose the alarm rings. The alarm has four ways to be ringing, and their joint probabilities with $B$ and $E$ are

$$
\begin{aligned}
P(b, e, a) &= 0.01 \times 0.02 \times 0.95 = 0.00019, &\quad P(b, \lnot e, a) &= 0.01 \times 0.98 \times 0.90 = 0.00882, \\
P(\lnot b, e, a) &= 0.99 \times 0.02 \times 0.30 = 0.00594, &\quad P(\lnot b, \lnot e, a) &= 0.99 \times 0.98 \times 0.01 = 0.00970.
\end{aligned}
$$

They sum to $P(a) = 0.02465$, so

$$
P(b \mid a) = \frac{0.00019 + 0.00882}{0.02465} = 0.366.
$$

The alarm raised the probability of a burglary from 1% to 37%. Now the radio confirms an earthquake. Restricting to the two rows with $e$,

$$
P(b \mid a, e) = \frac{0.00019}{0.00019 + 0.00594} = 0.031.
$$

The burglary probability drops from 37% to 3%, although earthquakes and burglaries have nothing to do with each other: the earthquake accounts for the alarm, so the alarm is no longer evidence for anything else. This pattern is called **explaining away**: two independent causes of a common effect become negatively dependent once the effect is observed. It is the same mechanism as the selection bias described in [Causal inference](./causal-inference#selection-bias-is-collider-conditioning).

```python
def prob_burglary(evidence):
    return enumerate_posterior(ALARM_NET, ALARM_ORDER, "B", evidence)[1]


assert abs(prob_burglary({}) - 0.01) < 1e-12
assert abs(prob_burglary({"A": 1}) - 0.3655) < 1e-4            # the alarm makes burglary likely
assert abs(prob_burglary({"A": 1, "E": 1}) - 0.0310) < 1e-4    # the earthquake explains it away
# Burglary and earthquake are independent until their common effect is observed.
assert abs(prob_burglary({"E": 1}) - 0.01) < 1e-12
# Evidence on descendants works the same way: a call suggests an alarm, a radio report an earthquake.
assert abs(prob_burglary({"C": 1}) - 0.1060) < 1e-4
assert abs(prob_burglary({"C": 1, "R": 1}) - 0.0283) < 1e-4
# A chain blocks when its middle is observed: given the alarm, the call says nothing more.
assert abs(prob_burglary({"A": 1, "C": 1}) - prob_burglary({"A": 1})) < 1e-12
```

The last assertions show evidence arriving through descendants: a call is weaker evidence than hearing the alarm yourself (11% against 37%), and a radio report explains it away just the same.

### Naive Bayes is the simplest network

The smallest useful Bayesian network has one class node $Y$ with an arrow to each feature $X_1, \ldots, X_d$, and nothing else. Every pair of features is joined by a fork at $Y$, so the features are conditionally independent given the class, and the joint is $P(y) \prod_j P(x_j \mid y)$. That is [naive Bayes](./svm-and-knn#naive-bayes), stated as a graph. With $d$ binary features it needs $2d + 1$ numbers instead of $2^{d+1} - 1$, and it double counts evidence whenever two features are in truth connected by a path that avoids $Y$.

### A Bayesian network is not a causal graph

The alarm network was drawn with arrows from causes to effects, and looks identical to the [causal DAGs](./causal-inference#causal-graphs) of the causal inference chapter. The two make different claims.

A Bayesian network claims only that the joint distribution factorizes in a certain way, which is a claim about conditional independences in observed data. The same distribution usually factorizes over several graphs. For two dependent variables, $P(x, y) = P(x)\,P(y \mid x) = P(y)\,P(x \mid y)$, so $X \to Y$ and $Y \to X$ are equally valid Bayesian networks.

A causal DAG claims more: each arrow is a mechanism, so forcing a node's value from outside replaces that node's table and leaves every other table intact. That is a statement about the distribution after an intervention, and observational data cannot confirm it. A network with the arrow drawn from call to alarm can answer "what is the probability of a burglary given a call?" correctly, and answers "what happens if I make the neighbor call?" wrongly.

Arrows in the causal direction are still the right default, because mechanisms are local: the causal ordering tends to give the fewest parents and the tables that are easiest to state. Just do not read a causal conclusion off a graph that was only justified as a factorization.

## Exact inference

### The question

**Inference** means computing a posterior: the distribution of some query variables $Q$ given observed values $e$ of some evidence variables $E$, with every other variable $H$ summed out:

$$
P(Q \mid E = e) = \frac{P(Q, e)}{P(e)} = \frac{\sum_{h} P(Q, e, h)}{\sum_{q} \sum_{h} P(q, e, h)}.
$$

Diagnosis (disease given symptoms), decoding (words given audio) and tracking (position given sensor readings) all have this shape. Since the denominator is the numerator summed over $Q$, the whole job is computing the numerator: fix the evidence, sum out everything that is neither query nor evidence, normalize at the end.

### Enumeration

The direct method is what `enumerate_posterior` did: loop over all assignments, multiply one entry per table, add up. It is correct for any model and costs $O(n\, 2^n)$ for $n$ binary variables.

### Variable elimination: push the sums inside

The fix is the distributive law, $ab + ac = a(b + c)$: a factor that does not depend on the variable being summed can be pulled outside the sum. Take the query $P(B \mid c)$ in the alarm network. The radio node can be dropped immediately (summing an unobserved leaf out gives $\sum_r P(r \mid e) = 1$), leaving

$$
P(B, c) = \sum_{e} \sum_{a} P(B)\, P(e)\, P(a \mid B, e)\, P(c \mid a).
$$

Now move each factor as far left as it will go:

$$
P(B, c) = P(B) \sum_{e} P(e) \underbrace{\sum_{a} P(a \mid B, e)\, P(c \mid a)}_{\tau_1(B,\, e)}.
$$

The inner sum is computed once per value of $(B, e)$ and stored as a small table $\tau_1$. The outer sum then produces $\tau_2(B) = \sum_e P(e)\, \tau_1(B, e)$, and the answer is $P(B)\, \tau_2(B)$, normalized. With numbers:

- $\tau_1(b, e) = 0.95 \times 0.8 + 0.05 \times 0.05 = 0.7625$, and likewise $\tau_1(b, \lnot e) = 0.725$, $\tau_1(\lnot b, e) = 0.275$, $\tau_1(\lnot b, \lnot e) = 0.0575$.
- $\tau_2(b) = 0.02 \times 0.7625 + 0.98 \times 0.725 = 0.72575$ and $\tau_2(\lnot b) = 0.02 \times 0.275 + 0.98 \times 0.0575 = 0.06185$.
- $P(b, c) = 0.01 \times 0.72575 = 0.00726$ and $P(\lnot b, c) = 0.99 \times 0.06185 = 0.06123$, so $P(b \mid c) = 0.00726 / 0.06849 = 0.106$.

That matches enumeration. On a chain $X_1 \to X_2 \to \cdots \to X_n$ it is the difference between $2^n$ and $4n$ operations, because each inner sum involves only two neighboring variables.

This procedure is **variable elimination**: pick an unobserved, non-query variable, multiply together all the factors that mention it, sum it out of the product, and put the resulting factor back. Repeat until only the query is left. It is [dynamic programming](../dsa/dynamic-programming): $\tau_1$ is a memo table of subproblem answers that enumeration would recompute for every setting of the outer variables.

<figure>
<svg viewBox="0 0 360 226" width="360" role="img" aria-label="Two panels. Before: nodes B, E, A and C, with A connected to B, E and C, and B connected to E. After summing out A: nodes B, E and C form a triangle joined by one new factor.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M56 60 L124 60 M51 72 L79 103 M129 72 L101 103 M90 131 L90 164"/>
    <circle cx="40" cy="60" r="16"/><circle cx="140" cy="60" r="16"/><circle cx="90" cy="115" r="16"/><circle cx="90" cy="180" r="16"/>
    <path d="M236 60 L304 60 M226 75 L264 165 M314 75 L276 165"/>
    <circle cx="220" cy="60" r="16"/><circle cx="320" cy="60" r="16"/><circle cx="270" cy="180" r="16"/>
    <path d="M160 115 L196 115 M188 109 L196 115 L188 121"/>
  </g>
  <circle cx="90" cy="115" r="16" fill="currentColor" fill-opacity="0.2"/>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="40" y="65">B</text><text x="140" y="65">E</text><text x="90" y="120">A</text><text x="90" y="185">C</text>
    <text x="220" y="65">B</text><text x="320" y="65">E</text><text x="270" y="185">C</text>
    <g font-size="12">
      <text x="90" y="24">before</text><text x="270" y="24">after summing out A</text>
      <text x="270" y="112">τ(B, E, C)</text>
      <text x="180" y="218">the new factor joins all of A's neighbors</text>
    </g>
  </g>
</svg>
<figcaption>Eliminating a variable, drawn on the graph of which variables share a factor. Every factor that mentions A (here the tables for A given B and E, and for C given A) is multiplied into one table and A is summed out. The result is a single factor over all of A's former neighbors, so they become mutually connected. When C is observed, as in the worked example, the new factor is the smaller table over B and E.</figcaption>
</figure>

### Factors

The data structure behind all of this is the factor. A **factor** is a table that assigns a non-negative number to every joint setting of a small set of variables, called its scope. A CPT is a factor. So is $\tau_1$, which is not a probability distribution of anything. Three operations are enough:

- **Product.** $f(A, B) \cdot g(B, C)$ is a factor over the union $(A, B, C)$ whose entry is $f(a, b)\, g(b, c)$.
- **Marginalization.** Summing $B$ out of $h(A, B, C)$ leaves a factor over $(A, C)$.
- **Reduction.** Fixing evidence $B = b$ keeps the matching slice and drops $B$ from the scope.

```python
def make_factor(variables, table):
    return (tuple(variables), np.asarray(table, dtype=float))


def factor_product(f, g):
    """Multiply two factors. The result ranges over the union of their variables."""
    (fv, ft), (gv, gt) = f, g
    out = fv + tuple(v for v in gv if v not in fv)
    letter = {v: chr(ord("a") + i) for i, v in enumerate(out)}
    spec = "{},{}->{}".format("".join(letter[v] for v in fv),
                              "".join(letter[v] for v in gv),
                              "".join(letter[v] for v in out))
    return (out, np.einsum(spec, ft, gt))


def factor_marginalize(f, var):
    """Sum a variable out of a factor."""
    fv, ft = f
    axis = fv.index(var)
    return (fv[:axis] + fv[axis + 1:], ft.sum(axis=axis))


def factor_reduce(f, var, value):
    """Keep only the slice of the factor that agrees with the evidence var = value."""
    fv, ft = f
    if var not in fv:
        return f
    axis = fv.index(var)
    return (fv[:axis] + fv[axis + 1:], np.take(ft, value, axis=axis))


def network_factors(net):
    """One factor per node, over the node and its parents."""
    return [make_factor(parents + (var,), table) for var, (parents, table) in net.items()]


def variable_elimination(factors, query, evidence, order):
    """P(query | evidence). Returns the posterior and the largest factor size created."""
    for var, value in evidence.items():
        factors = [factor_reduce(f, var, value) for f in factors]
    largest = 1
    for var in order:
        if var == query or var in evidence:
            continue
        touching = [f for f in factors if var in f[0]]
        if not touching:
            continue
        product = touching[0]
        for f in touching[1:]:
            product = factor_product(product, f)
        largest = max(largest, product[1].size)
        rest = [f for f in factors if var not in f[0]]
        factors = rest + [factor_marginalize(product, var)]
    result = factors[0]
    for f in factors[1:]:
        result = factor_product(result, f)
    assert result[0] == (query,)
    return result[1] / result[1].sum(), largest


# A product by hand: f(A, B) times g(B, C) is a table over (A, B, C).
f_ab = make_factor(("A", "B"), [[1.0, 2.0], [3.0, 4.0]])
g_bc = make_factor(("B", "C"), [[5.0, 6.0], [7.0, 8.0]])
h_abc = factor_product(f_ab, g_bc)
assert h_abc[0] == ("A", "B", "C") and h_abc[1][1, 0, 1] == 3.0 * 6.0
assert np.allclose(factor_marginalize(h_abc, "B")[1], [[19.0, 22.0], [43.0, 50.0]])

# Variable elimination agrees with enumeration for every query, evidence set and order.
for query_var in ALARM_ORDER:
    for ev in [{}, {"C": 1}, {"C": 1, "R": 1}, {"A": 0, "R": 1}]:
        if query_var in ev:
            continue
        exact = enumerate_posterior(ALARM_NET, ALARM_ORDER, query_var, ev)
        for elim_order in [ALARM_ORDER, ALARM_ORDER[::-1], ["A", "R", "B", "C", "E"]]:
            got, _ = variable_elimination(network_factors(ALARM_NET), query_var, ev, elim_order)
            assert np.allclose(got, exact)


def star_factors(n_leaves):
    """A hub H with n binary children: P(H) and one P(leaf | H) per leaf."""
    factors = [make_factor(("H",), [0.6, 0.4])]
    for i in range(n_leaves):
        factors.append(make_factor(("H", f"L{i}"), [[0.9, 0.1], [0.3, 0.7]]))
    return factors


leaves = [f"L{i}" for i in range(10)]
# Query the last leaf. Leaves first: no factor ever has more than 2 variables.
post_good, size_good = variable_elimination(star_factors(10), "L9", {}, leaves + ["H"])
# Hub first: multiplying everything that mentions H builds a table over all 11 variables.
post_bad, size_bad = variable_elimination(star_factors(10), "L9", {}, ["H"] + leaves)
assert np.allclose(post_good, post_bad)
assert np.allclose(post_good, [0.6 * 0.9 + 0.4 * 0.3, 0.6 * 0.1 + 0.4 * 0.7])
assert size_good == 4 and size_bad == 2 ** 11
```

The algorithm never asks whether its factors came from a directed model, so the same code serves undirected models later in the chapter.

### Elimination order and treewidth

Every order gives the same answer, but the cost can differ exponentially, as the last lines of the code show. In a star (a hub with ten children), eliminating the leaves first never builds a table over more than two variables. Eliminating the hub first multiplies all eleven factors together, because they all mention the hub, and builds a table with $2^{11}$ entries.

The figure shows the general rule: eliminating a variable creates a factor over all of its current neighbors. Time and memory are exponential in the size of the largest factor created. Minimized over all orders, that size (minus one) is a property of the graph called its **treewidth**. If the largest scope has $w + 1$ variables with $d$ values each, variable elimination costs $O(n\, d^{\,w+1})$.

- Chains and trees have treewidth 1. Inference is linear in the number of variables. Hidden Markov models live here.
- An $m \times m$ grid has treewidth $m$. Exact inference on a $30 \times 30$ grid of binary pixels needs tables of about $2^{30}$ entries whatever the order.
- A fully connected graph has treewidth $n - 1$, and nothing is saved.

Finding the best order is itself NP-hard, so implementations use greedy rules such as "eliminate the variable with the fewest neighbors next" (min-degree) or "the one whose elimination adds the fewest new edges" (min-fill).

### Why exact inference is hard in general

The exponential cost is not a weakness of this particular algorithm. Any Boolean formula in 3-CNF can be encoded as a Bayesian network: one root node per variable with probability one half, one node per clause that is deterministically true when its three parents satisfy the clause, and a chain of AND nodes ending in a node $S$ that is true exactly when every clause is. Then $P(S = 1) > 0$ if and only if the formula is satisfiable. An efficient algorithm for inference in arbitrary networks would solve 3-SAT, so exact inference is [NP-hard](../dsa/np-hard). In fact $P(S = 1) \times 2^n$ counts the satisfying assignments, so the problem is at least as hard as counting solutions.

So models are designed to have low treewidth (chains, trees, small clusters) when exact answers are needed, and otherwise you approximate.

## Approximate inference

Sampling replaces sums with averages. If you can draw assignments from a distribution, the fraction of draws in which an event occurs estimates its probability, with error shrinking like $1/\sqrt{N}$ whatever the number of variables (the [Monte Carlo](../math/bayesian-inference#monte-carlo-integration) argument). The four methods below differ only in how they deal with evidence.

### Forward sampling

A Bayesian network is a recipe for generating data. Visit the nodes in an order with parents before children, and draw each node from the row of its table selected by the parent values already drawn. This is **forward sampling**, also called **ancestral sampling**. The results are exact, independent draws from the joint distribution. That settles queries with no evidence. With evidence, we need draws from the posterior, and the recipe only runs forward.

### Rejection sampling

The simplest fix: sample from the joint, then throw away every sample that disagrees with the evidence. What survives is an exact sample from the posterior. The price is that the surviving fraction equals $P(e)$, the probability of the evidence. In the alarm network, a call together with a radio report has probability about 0.005, so 99.5% of the work is discarded. Evidence probabilities fall quickly as more variables are observed, so with twenty observed symptoms essentially nothing survives.

### Likelihood weighting

Instead of generating evidence and hoping it matches, force it. In **likelihood weighting**, evidence variables are not sampled: they are set to their observed values, and the sample's weight is multiplied by the probability the table assigns to that observed value given the sampled parents. A sample in which the alarm rang gets weight 0.8 for the observed call, and one in which it did not gets 0.05. Estimates are weighted averages.

No sample is rejected, and this is [importance sampling](../math/bayesian-inference#importance-sampling) with the network itself, evidence clamped, as the proposal. It has the usual importance-sampling weakness. Evidence only influences variables sampled after it. When the evidence sits at the leaves, as symptoms usually do, the upstream variables are drawn from the prior with no regard to it, and a few samples carry the estimate. The **effective sample size** $(\sum w)^2 / \sum w^2$ measures how many equally weighted samples the weighted set is worth.

### Gibbs sampling

[Gibbs sampling](../math/bayesian-inference#gibbs-sampling) starts from any assignment consistent with the evidence and repeatedly resamples one unobserved variable from its distribution given the current values of all the others. In a graphical model that conditional is cheap, because it only involves the factors that mention the variable:

$$
P(x_i \mid \text{everything else}) \;\propto\; P\big(x_i \mid \operatorname{pa}(x_i)\big) \prod_{k \,\in\, \text{children of } i} P\big(x_k \mid \operatorname{pa}(x_k)\big).
$$

Those factors mention exactly the node's Markov blanket, so each update is local regardless of the size of the network. Evidence influences every variable, upstream and downstream, because information travels both ways along edges as the chain runs. The cost is that successive states are correlated, and the chain can get stuck when variables are tightly coupled or when zeros in the tables cut the state space into regions it cannot move between. Why the chain converges and how to diagnose it is covered in [Bayesian inference](../math/bayesian-inference#mcmc-sampling-from-the-posterior).

```python
def cpt_lookup(net, var, samples, col):
    """For each sample, the row of var's table picked out by its parents' values: shape (N, 2)."""
    parents, table = net[var]
    rows = table[tuple(samples[:, col[q]] for q in parents)]
    return np.broadcast_to(rows, (len(samples), 2))


def forward_sample(net, order, n, rng, evidence=None):
    """Ancestral sampling. With evidence, clamp those variables and return likelihood weights."""
    evidence = evidence or {}
    col = {v: i for i, v in enumerate(order)}
    samples = np.zeros((n, len(order)), dtype=int)
    weights = np.ones(n)
    for var in order:                                  # parents are always filled in first
        probs = cpt_lookup(net, var, samples, col)
        if var in evidence:
            samples[:, col[var]] = evidence[var]
            weights *= probs[:, evidence[var]]         # how well this sample predicted the evidence
        else:
            samples[:, col[var]] = rng.random(n) < probs[:, 1]
    return samples, weights


def rejection_sampling(net, order, query, evidence, n, rng):
    samples, _ = forward_sample(net, order, n, rng)
    col = {v: i for i, v in enumerate(order)}
    keep = np.ones(n, dtype=bool)
    for var, value in evidence.items():
        keep &= samples[:, col[var]] == value
    return samples[keep, col[query]].mean(), int(keep.sum())


def likelihood_weighting(net, order, query, evidence, n, rng):
    samples, weights = forward_sample(net, order, n, rng, evidence)
    col = {v: i for i, v in enumerate(order)}
    estimate = np.sum(weights * samples[:, col[query]]) / np.sum(weights)
    ess = np.sum(weights) ** 2 / np.sum(weights ** 2)   # effective sample size
    return estimate, ess


def joint_probability_rows(net, order, samples):
    """The joint probability of every row of an (N, n_vars) array of assignments."""
    col = {v: i for i, v in enumerate(order)}
    p = np.ones(len(samples))
    for var in order:
        probs = cpt_lookup(net, var, samples, col)
        p *= probs[np.arange(len(samples)), samples[:, col[var]]]
    return p


def gibbs_sampling(net, order, query, evidence, n_chains, n_sweeps, rng):
    """Run many independent Gibbs chains at once; return the estimate from their final states."""
    col = {v: i for i, v in enumerate(order)}
    state = rng.integers(0, 2, size=(n_chains, len(order)))
    for var, value in evidence.items():
        state[:, col[var]] = value
    free = [v for v in order if v not in evidence]
    for _ in range(n_sweeps):
        for var in free:
            state[:, col[var]] = 1
            p1 = joint_probability_rows(net, order, state)
            state[:, col[var]] = 0
            p0 = joint_probability_rows(net, order, state)
            state[:, col[var]] = rng.random(n_chains) < p1 / (p0 + p1)
    return state[:, col[query]].mean()


rng = np.random.default_rng(0)
evidence_cr = {"C": 1, "R": 1}
exact_b = enumerate_posterior(ALARM_NET, ALARM_ORDER, "B", evidence_cr)[1]

# Forward samples reproduce the marginals of the network.
fs, _ = forward_sample(ALARM_NET, ALARM_ORDER, 200_000, rng)
assert abs(fs[:, 2].mean() - 0.024652) < 0.002          # P(alarm)

rej_estimate, rej_kept = rejection_sampling(ALARM_NET, ALARM_ORDER, "B", evidence_cr, 200_000, rng)
lw_estimate, lw_ess = likelihood_weighting(ALARM_NET, ALARM_ORDER, "B", evidence_cr, 200_000, rng)
gibbs_estimate = gibbs_sampling(ALARM_NET, ALARM_ORDER, "B", evidence_cr, 20_000, 30, rng)

assert rej_kept < 0.005 * 200_000                        # over 99.5% of the samples were thrown away
assert abs(rej_estimate - exact_b) < 0.03
assert lw_ess > rej_kept                                 # no sample is thrown away
assert abs(lw_estimate - exact_b) < 0.02
assert abs(gibbs_estimate - exact_b) < 0.01
```

Of 200,000 forward samples, 999 matched the evidence. Likelihood weighting used all 200,000 and ended with an effective sample size of about 1,600: better, and still a 99% loss, because both pieces of evidence are leaves. The Gibbs sampler spends all of its samples in the region that agrees with the evidence (for clarity the code recomputes the whole joint where a real implementation would touch only the Markov blanket).

### Loopy belief propagation and variational methods

**Loopy belief propagation.** The message-passing algorithm described below is exact on trees. Nothing stops you from running the same local update rule on a graph with cycles, repeating until the messages stop changing. This is **loopy belief propagation**. It has no general guarantee: evidence can travel around a cycle and be counted twice, the iteration may not converge, and when it does the marginals are approximate. It is often accurate when cycles are long or interactions weak, and it is the standard decoder for the low-density parity-check and turbo codes used in modern communication systems.

**Variational methods.** Instead of sampling, choose a family of simple distributions $q$ and find the member closest to the true posterior in KL divergence, which turns inference into optimization. The classic choice is **mean field**: $q$ treats all hidden variables as independent, and each variable's factor is updated in turn from the current expectations of its Markov blanket. It is fast and gives a lower bound on $\log P(e)$ (the ELBO), at the price of understating posterior uncertainty. The derivation is in [Bayesian inference](../math/bayesian-inference#variational-inference).

## Undirected models

### Markov random fields

Some dependencies have no natural direction. Neighboring pixels in an image tend to have similar labels, but neither pixel is the parent of the other. Forcing arrows onto such a system gives a graph that is misleading to read.

A **Markov random field** (MRF), or Markov network, is an undirected graph together with one non-negative factor, called a **potential**, for each clique of the graph (a **clique** is a set of nodes that are all connected to each other). The joint distribution is the normalized product of the potentials:

$$
P(x) = \frac{1}{Z} \prod_{c} \psi_c(x_c), \qquad Z = \sum_{x} \prod_{c} \psi_c(x_c).
$$

A potential is a compatibility score: large values mark the joint settings its variables prefer. It is not a probability and does not have to sum to anything. Potentials are usually kept strictly positive and written as $\psi_c = \exp(-E_c)$, which turns the product into a sum, $P(x) = \exp(-E(x)) / Z$ with $E(x) = \sum_c E_c(x_c)$. The function $E$ is called the **energy**: low energy means high probability.

Independence is simpler to read than in the directed case. Two sets of variables are conditionally independent given a third set whenever every path between them passes through the third set. There are no colliders. A node's Markov blanket is just its neighbors.

### The partition function

The constant $Z$ is the **partition function**. It is the price of dropping local normalization: $Z$ is a sum over every joint assignment, as expensive as the hardest inference query.

It gets in the way twice:

- **Evaluation.** You cannot state the probability of even a single configuration without $Z$. Ratios of probabilities are fine, since $Z$ cancels.
- **Learning.** The gradient of the log-likelihood with respect to a parameter is the difference between an average over the data and the same average under the model. The second term comes from differentiating $\log Z$ and needs inference at every training step.

Algorithms that only need ratios or local conditionals avoid it altogether. Gibbs sampling is one, and finding the most probable assignment is another.

### The Ising model

The standard example comes from physics. Each node of a grid holds a spin $s_i \in \{-1, +1\}$. Neighbors prefer to agree, and an external field can favor one sign:

$$
E(s) = -J \sum_{(i, j)} s_i s_j \;-\; h \sum_i s_i, \qquad P(s) = \frac{e^{-E(s)}}{Z}.
$$

The first sum runs over edges of the grid. With $J > 0$, each agreeing pair lowers the energy by $J$ and each disagreeing pair raises it, so smooth configurations are more probable. The cliques are single nodes and edges, with potentials $e^{h s_i}$ and $e^{J s_i s_j}$. With the field at each pixel set by a noisy observation, this is the classic image denoising model: agree with your observation, and agree with your neighbors.

On a 3 by 3 grid there are 512 states and $Z$ can be summed directly. The factor code from the directed case computes it too, since $Z$ is what is left when every variable has been eliminated.

```python
def ising_factors(rows, cols, coupling, field):
    """Pairwise factors exp(J s_i s_j) on grid edges and exp(h s_i) on nodes; index 0 is spin -1."""
    spin = np.array([-1.0, 1.0])
    edge_table = np.exp(coupling * np.outer(spin, spin))
    factors = []
    for r in range(rows):
        for c in range(cols):
            factors.append(make_factor(((r, c),), np.exp(field * spin)))
            if c + 1 < cols:
                factors.append(make_factor(((r, c), (r, c + 1)), edge_table))
            if r + 1 < rows:
                factors.append(make_factor(((r, c), (r + 1, c)), edge_table))
    return factors


def ising_brute_force(rows, cols, coupling, field):
    """Partition function and P(spin at (0,0) = +1) by summing over all 2^(rows*cols) states."""
    z, z_up = 0.0, 0.0
    for bits in itertools.product([-1, 1], repeat=rows * cols):
        s = np.array(bits).reshape(rows, cols)
        energy = -coupling * (np.sum(s[:, :-1] * s[:, 1:]) + np.sum(s[:-1, :] * s[1:, :])) - field * s.sum()
        weight = math.exp(-energy)
        z += weight
        if s[0, 0] == 1:
            z_up += weight
    return z, z_up / z


def partition_function(factors, order):
    """Sum the product of all factors over every variable, by elimination."""
    for var in order:
        touching = [f for f in factors if var in f[0]]
        product = touching[0]
        for f in touching[1:]:
            product = factor_product(product, f)
        factors = [f for f in factors if var not in f[0]] + [factor_marginalize(product, var)]
    return float(np.prod([f[1] for f in factors]))


grid_order = [(r, c) for r in range(3) for c in range(3)]
z_brute, p_up_brute = ising_brute_force(3, 3, coupling=0.5, field=0.1)
z_elim = partition_function(ising_factors(3, 3, 0.5, 0.1), grid_order)
assert abs(z_elim - z_brute) < 1e-9 * z_brute

# The same factor code answers queries on the undirected model.
p_up, _ = variable_elimination(ising_factors(3, 3, 0.5, 0.1), (0, 0), {}, grid_order)
assert abs(p_up[1] - p_up_brute) < 1e-12
# A small field of 0.1 moves a lone spin to 55% up; neighbors that agree amplify it.
assert abs(math.exp(0.1) / (2 * math.cosh(0.1)) - 0.55) < 0.001 and p_up[1] > 0.6
```

A field of 0.1 would tilt an isolated spin to 55% up. Embedded in a grid whose neighbors like to agree, the same spin is up 69% of the time: the weak local preference is amplified through the couplings. On a large grid with strong coupling almost all spins agree, which is also the regime where Gibbs sampling mixes very slowly.

### Directed versus undirected

Neither family contains the other.

- A collider $X \to C \leftarrow Y$ says $X$ and $Y$ are independent, and dependent given $C$. No undirected graph over three nodes says exactly that. Leaving $X$ and $Y$ unconnected claims they are independent given $C$, which is false. Connecting them loses the marginal independence.
- A square $A - B - C - D - A$ says $A \perp C \mid \{B, D\}$ and $B \perp D \mid \{A, C\}$. No directed acyclic graph over those four nodes has exactly those two independences, because any orientation of a cycle without a directed loop must contain a collider.

Converting a Bayesian network to an MRF is mechanical and is called **moralization**: connect every pair of parents that share a child, then drop the arrowheads. Each table $P(x_i \mid \operatorname{pa}(x_i))$ becomes a potential over a clique, which is why the parents had to be joined. The result represents the same distribution with $Z = 1$, but the graph no longer shows the collider independences. The "before" panel of the elimination figure is the moralized alarm network, with its added $B - E$ edge.

In practice the choice is about convenience. Directed models normalize automatically, can be sampled in one forward pass and are learned from complete data by counting, which suits generative stories, mechanisms and time. Undirected models accept any non-negative potentials, which suits symmetric constraints and grids, and pay with a global partition function, MCMC for sampling and inference inside the learning loop.

### Conditional random fields and energy-based models

A **conditional random field** (CRF) is an MRF over the output variables only, whose potentials are allowed to depend on the input $x$ in any way:

$$
P(y \mid x) = \frac{1}{Z(x)} \prod_c \psi_c(y_c, x).
$$

The inputs are never modeled, so features of $x$ can overlap and correlate freely. The partition function now depends on the input and must be recomputed for every example, which is affordable when the outputs form a chain. The linear-chain CRF, with its forward recursion for $Z(x)$ and Viterbi decoding, is developed with code in [Transformer-era NLP](../nlp/transformer-era-nlp#crfs-for-sequence-labeling). It stands to the hidden Markov model below as logistic regression stands to naive Bayes.

Push the idea to its limit and you get an **energy-based model**: a neural network outputs a single energy $E_\theta(x)$, and the distribution is $\exp(-E_\theta(x)) / Z$ with no graph structure to make $Z$ tractable at all.

## Message passing on trees

### Sum-product

Variable elimination answers one query. Getting the marginal of every variable would take $n$ runs that recompute mostly the same intermediate factors. On a tree, that work can be shared.

Take a tree-shaped MRF with node potentials $\phi_i(x_i)$ and edge potentials $\psi_{ij}(x_i, x_j)$. (A tree-shaped Bayesian network fits the same mold after moralization, and evidence is a node potential that is zero on the unobserved values.) Pick a node $j$ and one of its neighbors $i$. Removing the edge between them splits the tree in two. Eliminating everything on $i$'s side, leaves first, ends with a factor over $x_j$ alone. Call it the **message** from $i$ to $j$:

$$
m_{i \to j}(x_j) = \sum_{x_i} \phi_i(x_i)\, \psi_{ij}(x_i, x_j) \prod_{k \in N(i) \setminus j} m_{k \to i}(x_i).
$$

Node $i$ collects what its other neighbors have told it, multiplies in its own potential, and summarizes the result in terms of $j$'s variable. A leaf has no other neighbors, so its message can be computed immediately. The marginal of any node is its own potential times all incoming messages, normalized:

$$
P(x_j) \;\propto\; \phi_j(x_j) \prod_{i \in N(j)} m_{i \to j}(x_j).
$$

The message from $i$ to $j$ depends only on $i$'s side of the tree, never on which query is being asked. So compute each message once. Pick any root, send messages from the leaves up to the root, then from the root back down to the leaves. After these two passes every edge carries a message in each direction, and every marginal is available. This is the **sum-product algorithm**, or **belief propagation**. A tree with $n$ nodes has $n - 1$ edges and therefore $2(n - 1)$ messages, each costing $O(K^2)$ for $K$ states: $O(n K^2)$ in total for all marginals.

For graphs that are not trees, the exact version of this idea groups variables into clusters that do form a tree (the junction tree algorithm), at a cost exponential in the treewidth, just as for variable elimination.

### Max-product

A different question: what is the single most probable joint assignment, $\arg\max_x P(x)$? This is called the **MAP assignment** (maximum a posteriori). The derivation above used only one property of addition, that multiplication distributes over it. Multiplication also distributes over maximum for non-negative numbers: $\max(ab, ac) = a \max(b, c)$. So replace every sum by a max and everything goes through:

$$
m_{i \to j}(x_j) = \max_{x_i} \; \phi_i(x_i)\, \psi_{ij}(x_i, x_j) \prod_{k \in N(i) \setminus j} m_{k \to i}(x_i).
$$

The resulting node beliefs are **max-marginals**: for each value of $x_j$, the probability (up to a constant) of the best complete assignment that has $x_j$ at that value. If the best assignment is unique, taking the top value of each max-marginal recovers it. With ties, you must instead keep backpointers during the upward pass and trace them down from the root, which is what Viterbi does on a chain. In practice the products become sums of logs, giving **max-sum**.

```python
def tree_messages(n, edges, unary, pairwise, combine):
    """Two passes of message passing on a tree. combine is np.sum or np.max.

    unary[i] is a length-K vector, pairwise[(i, j)] a K x K table indexed [x_i, x_j].
    Returns messages[(i, j)]: what node i tells neighbor j, a vector over x_j.
    """
    neighbors = {i: [] for i in range(n)}
    for i, j in edges:
        neighbors[i].append(j)
        neighbors[j].append(i)

    def table(i, j):                       # the edge potential as [x_i, x_j]
        return pairwise[(i, j)] if (i, j) in pairwise else pairwise[(j, i)].T

    # Order the nodes so that every node appears after its parent (root = 0).
    parent, visit = {0: None}, [0]
    for i in visit:
        for j in neighbors[i]:
            if j not in parent:
                parent[j] = i
                visit.append(j)

    messages = {}

    def send(i, j):
        incoming = unary[i].copy()
        for k in neighbors[i]:
            if k != j:
                incoming = incoming * messages[(k, i)]
        m = combine(incoming[:, None] * table(i, j), axis=0)
        messages[(i, j)] = m / m.sum()     # rescale to avoid underflow; beliefs are normalized anyway

    for i in reversed(visit[1:]):          # pass 1: leaves to root
        send(i, parent[i])
    for i in visit[1:]:                    # pass 2: root to leaves
        send(parent[i], i)
    return messages, neighbors


def tree_beliefs(n, edges, unary, pairwise, combine=np.sum):
    """Node beliefs: marginals for sum-product, max-marginals for max-product."""
    messages, neighbors = tree_messages(n, edges, unary, pairwise, combine)
    beliefs = []
    for i in range(n):
        b = unary[i].copy()
        for k in neighbors[i]:
            b = b * messages[(k, i)]
        beliefs.append(b / b.sum())
    return np.array(beliefs)


def tree_brute_force(n, edges, unary, pairwise):
    """Exact marginals and the single most probable assignment, by enumeration."""
    k = len(unary[0])
    marginals = np.zeros((n, k))
    best, best_weight = None, -1.0
    for x in itertools.product(range(k), repeat=n):
        w = math.prod(unary[i][x[i]] for i in range(n))
        w *= math.prod(pairwise[(i, j)][x[i], x[j]] for i, j in edges)
        for i in range(n):
            marginals[i, x[i]] += w
        if w > best_weight:
            best, best_weight = x, w
    return marginals / marginals.sum(axis=1, keepdims=True), best


rng = np.random.default_rng(1)
tree_edges = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (5, 6)]     # 7 nodes, 3 states each
tree_unary = [rng.random(3) + 0.1 for _ in range(7)]
tree_pair = {e: rng.random((3, 3)) + 0.1 for e in tree_edges}

exact_marginals, exact_map = tree_brute_force(7, tree_edges, tree_unary, tree_pair)

# Sum-product: 12 messages give all 7 marginals exactly.
assert np.allclose(tree_beliefs(7, tree_edges, tree_unary, tree_pair), exact_marginals)

# Max-product: the argmax of each max-marginal is the most probable joint assignment.
max_marginals = tree_beliefs(7, tree_edges, tree_unary, tree_pair, combine=np.max)
assert tuple(max_marginals.argmax(axis=1)) == exact_map
```

One function serves both algorithms, because (sum, product) and (max, product) both obey the distributive law, and that is all the derivation needs.

## Hidden Markov models

The most important tree is a chain, and the most important chain model is the hidden Markov model. Every idea so far shows up in it in its simplest form.

### The model

A system moves through hidden states $z_1, z_2, \ldots, z_T$, each one of $K$ values. You never see the states. At each step you see an observation $x_t$ that depends on the current state alone. A **hidden Markov model** (HMM) is the Bayesian network

$$
z_1 \to z_2 \to \cdots \to z_T, \qquad z_t \to x_t \text{ for every } t,
$$

with joint distribution

$$
P(x_{1:T}, z_{1:T}) = P(z_1)\, P(x_1 \mid z_1) \prod_{t=2}^{T} P(z_t \mid z_{t-1})\, P(x_t \mid z_t).
$$

It has three sets of parameters, shared across time: the initial distribution $\pi_i = P(z_1 = i)$, the **transition matrix** $A_{ij} = P(z_t = j \mid z_{t-1} = i)$, and the **emission** distribution $B_j(x) = P(x_t = x \mid z_t = j)$, which is a table when observations are discrete and, for example, a Gaussian per state when they are continuous.

The graph states two independence assumptions. The hidden states form a [Markov chain](../math/bayesian-inference#markov-chains): given $z_{t-1}$, the state $z_t$ is independent of everything earlier. And given $z_t$, the observation $x_t$ is independent of everything else. The observations themselves are not a Markov chain: every path between $x_1$ and $x_T$ runs through unobserved states, so each observation can depend on the entire observed past. The hidden layer gives a sequence long-range dependence with only $K^2$ transition parameters.

In a [Gaussian mixture](./clustering#gaussian-mixture-models-and-em) each point has a hidden label drawn independently. An HMM is a mixture model in which each label depends on the previous one.

In the running example the weather is sunny (state 0) or rainy (state 1), starts sunny with probability 0.6, and tends to persist: sunny stays sunny with probability 0.7, rainy stays rainy with probability 0.6. A friend reports each day whether they walked, shopped or cleaned. On sunny days the probabilities are 0.6, 0.3 and 0.1, on rainy days 0.1, 0.4 and 0.5.

### Three problems

Everything done with an HMM is one of three computations.

1. **Evaluation.** How probable is an observation sequence under the model, $P(x_{1:T})$? This compares models and is the objective for learning.
2. **State inference.** What do the observations say about the hidden states? This comes in three kinds. **Filtering** asks for $P(z_t \mid x_{1:t})$, the current state given everything so far. **Smoothing** asks for $P(z_t \mid x_{1:T})$, a past state given everything, including what came later. **Decoding** asks for the single most probable path $\arg\max_{z_{1:T}} P(z_{1:T} \mid x_{1:T})$.
3. **Learning.** Given only observation sequences, what parameters $\pi, A, B$ make them most probable?

Each is a sum or a max over all $K^T$ hidden paths, computed in $O(T K^2)$ time by message passing on the chain.

### Filtering: the forward algorithm

Define the filtered belief $\alpha_t(j) = P(z_t = j \mid x_{1:t})$. Getting from $\alpha_{t-1}$ to $\alpha_t$ takes two steps, the same two that drive every filter in this chapter.

**Predict.** Before seeing $x_t$, where is the state likely to be? Push the old belief through the transition matrix:

$$
P(z_t = j \mid x_{1:t-1}) = \sum_i \alpha_{t-1}(i)\, A_{ij}.
$$

**Update.** Multiply each state's predicted probability by how well it explains the new observation, and normalize:

$$
\alpha_t(j) = \frac{1}{c_t}\, B_j(x_t) \sum_i \alpha_{t-1}(i)\, A_{ij}, \qquad c_t = \sum_j B_j(x_t) \sum_i \alpha_{t-1}(i)\, A_{ij}.
$$

This is Bayes' rule with the prediction as the prior, and it is variable elimination along the chain with $\alpha$ as the message passed to the right.

By hand, for the observations walk, then shop. On day 1 the prior is $(0.6, 0.4)$ and walking has likelihood $(0.6, 0.1)$. The products are $(0.36, 0.04)$, which sum to $0.40$, so $\alpha_1 = (0.9, 0.1)$. For day 2, predict: sunny gets $0.9 \times 0.7 + 0.1 \times 0.4 = 0.67$ and rainy $0.33$. Update with the likelihood of shopping, $(0.3, 0.4)$: the products are $(0.201, 0.132)$, summing to $0.333$, so $\alpha_2 = (0.604, 0.396)$.

The normalizers are useful. Each one is a conditional probability of the data, $c_t = P(x_t \mid x_{1:t-1})$: the walk had probability 0.40, and shopping, given the walk, 0.333. By the chain rule their product answers the evaluation problem:

$$
P(x_{1:T}) = \prod_{t=1}^{T} c_t, \qquad \log P(x_{1:T}) = \sum_{t=1}^{T} \log c_t.
$$

**Numerical stability.** Textbooks often define the forward variable without normalizing, as the joint $P(z_t = j, x_{1:t})$. That quantity is the probability of an ever longer sequence, so it shrinks geometrically with $t$ and underflows double precision (anything below about $10^{-308}$ becomes zero) after a few hundred to a few thousand steps. There are two standard cures. **Scaling** is what was just described: normalize at every step and accumulate $\log c_t$. **Log space** stores log probabilities and replaces each sum by a log-sum-exp, as the [CRF code](../nlp/transformer-era-nlp#the-partition-function-by-the-forward-algorithm) does.

Cost: $O(K^2)$ per step, so $O(T K^2)$ time. Filtering needs only the previous belief, $O(K)$ memory, which is why it can run forever on a stream.

### Smoothing: forward-backward

If the whole sequence is available, later observations also carry information about $z_t$: yesterday was more likely rainy if today the streets are flooded. Smoothing combines both directions.

Split the evidence at time $t$. Because $z_t$ separates the past from the future in the graph,

$$
P(z_t = i \mid x_{1:T}) \;\propto\; \underbrace{P(z_t = i \mid x_{1:t})}_{\alpha_t(i)} \;\cdot\; \underbrace{P(x_{t+1:T} \mid z_t = i)}_{\beta_t(i)}.
$$

The backward message $\beta_t(i)$ is the probability of all future observations given that the state at time $t$ is $i$. It satisfies a recursion that runs right to left, starting from $\beta_T(i) = 1$:

$$
\beta_t(i) = \sum_j A_{ij}\, B_j(x_{t+1})\, \beta_{t+1}(j).
$$

In words: move to some state $j$, emit $x_{t+1}$ there, and explain the rest from $j$. In code $\beta$ is divided by the same $c_{t+1}$ as the forward pass, which keeps it in range and makes the product $\gamma_t(i) = \alpha_t(i)\, \beta_t(i)$ come out already normalized.

This is the two-pass sum-product algorithm on a chain: $\alpha$ is the message flowing rightward, $\beta$ the message flowing leftward, and the marginal at each node is their product. The same two messages give the posterior over each consecutive pair of states, which learning will need:

$$
\xi_t(i, j) = P(z_t = i, z_{t+1} = j \mid x_{1:T}) \;\propto\; \alpha_t(i)\, A_{ij}\, B_j(x_{t+1})\, \beta_{t+1}(j),
$$

normalized to sum to one over all pairs $(i, j)$. With the scaled messages used in the code, the normalizer is exactly $c_{t+1}$.

Cost: $O(T K^2)$ time and $O(T K)$ memory, since the forward messages must be kept until the backward pass reaches them.

### Decoding: Viterbi

For the single best path, switch from sum-product to max-product. Let $\delta_t(j)$ be the probability of the best path that ends in state $j$ at time $t$, together with the observations so far. The best path into $j$ extends the best path into some previous state $i$:

$$
\delta_1(j) = \pi_j\, B_j(x_1), \qquad \delta_t(j) = B_j(x_t)\, \max_i \; \delta_{t-1}(i)\, A_{ij}.
$$

Record the maximizing $i$ for each $(t, j)$ as a backpointer. At the end, pick the best final state and follow the backpointers to the start. This is the **Viterbi algorithm**: the forward recursion with max in place of sum. It runs in log space, since a max, unlike a sum, passes straight through the logarithm. It costs $O(T K^2)$ time and $O(T K)$ memory for the backpointers.

<figure>
<svg viewBox="0 0 360 210" width="360" role="img" aria-label="A trellis with five columns for the observations walk, shop, clean, clean, walk and two rows for the hidden states sunny and rainy. Faint lines connect every state to every state in the next column. A bold path runs sunny, rainy, rainy, rainy, sunny.">
  <g fill="none" stroke="currentColor">
    <path stroke-width="1" stroke-opacity="0.35" d="M104 80 L136 80 M104 150 L136 150 M100 90 L140 140 M100 140 L140 90 M164 80 L196 80 M164 150 L196 150 M160 90 L200 140 M160 140 L200 90 M224 80 L256 80 M224 150 L256 150 M220 90 L260 140 M220 140 L260 90 M284 80 L316 80 M284 150 L316 150 M280 90 L320 140 M280 140 L320 90"/>
    <path stroke-width="3" d="M99 91 L141 139 M164 150 L196 150 M224 150 L256 150 M279 139 L321 91"/>
    <g stroke-width="1.5">
      <circle cx="90" cy="80" r="14"/><circle cx="150" cy="80" r="14"/><circle cx="210" cy="80" r="14"/><circle cx="270" cy="80" r="14"/><circle cx="330" cy="80" r="14"/>
      <circle cx="90" cy="150" r="14"/><circle cx="150" cy="150" r="14"/><circle cx="210" cy="150" r="14"/><circle cx="270" cy="150" r="14"/><circle cx="330" cy="150" r="14"/>
    </g>
  </g>
  <g fill="currentColor" fill-opacity="0.2">
    <circle cx="90" cy="80" r="14"/><circle cx="150" cy="150" r="14"/><circle cx="210" cy="150" r="14"/><circle cx="270" cy="150" r="14"/><circle cx="330" cy="80" r="14"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="90" y="24">t = 1</text><text x="150" y="24">2</text><text x="210" y="24">3</text><text x="270" y="24">4</text><text x="330" y="24">5</text>
    <text x="90" y="46">walk</text><text x="150" y="46">shop</text><text x="210" y="46">clean</text><text x="270" y="46">clean</text><text x="330" y="46">walk</text>
    <text x="8" y="84" text-anchor="start">sunny</text><text x="8" y="154" text-anchor="start">rainy</text>
    <text x="180" y="196">bold: the most probable hidden path</text>
  </g>
</svg>
<figcaption>The trellis for five days of the weather model. Each column is a time step, each row a hidden state, and a hidden path is a left-to-right walk. The forward algorithm sums over all of them and Viterbi finds the best one (bold), both by processing one column at a time.</figcaption>
</figure>

The code checks each algorithm against a function that enumerates every hidden path.

```python
def hmm_brute_force(pi, A, B, obs):
    """Enumerate every hidden path. Returns the likelihood, the smoothed and filtered
    marginals, and the most probable path."""
    K, T = len(pi), len(obs)
    likelihood = 0.0
    smoothed = np.zeros((T, K))
    best_path, best_p = None, -1.0
    for path in itertools.product(range(K), repeat=T):
        p = pi[path[0]] * B[path[0], obs[0]]
        for t in range(1, T):
            p *= A[path[t - 1], path[t]] * B[path[t], obs[t]]
        likelihood += p
        for t in range(T):
            smoothed[t, path[t]] += p
        if p > best_p:
            best_path, best_p = path, p
    return likelihood, smoothed / likelihood, list(best_path)


def hmm_forward(pi, A, B, obs):
    """Scaled forward pass. alpha[t] = P(z_t | x_1..x_t); c[t] = P(x_t | x_1..x_{t-1})."""
    T, K = len(obs), len(pi)
    alpha, c = np.zeros((T, K)), np.zeros(T)
    for t in range(T):
        predicted = pi if t == 0 else alpha[t - 1] @ A      # predict
        unnormalized = predicted * B[:, obs[t]]             # weigh by the evidence
        c[t] = unnormalized.sum()
        alpha[t] = unnormalized / c[t]                      # normalize
    return alpha, c, float(np.log(c).sum())


def hmm_backward(A, B, obs, c):
    """Scaled backward pass, using the same scale factors as the forward pass."""
    T, K = len(obs), A.shape[0]
    beta = np.ones((T, K))
    for t in range(T - 2, -1, -1):
        beta[t] = A @ (B[:, obs[t + 1]] * beta[t + 1]) / c[t + 1]
    return beta


def hmm_smooth(pi, A, B, obs):
    """Forward-backward. gamma[t] = P(z_t | all x); xi[t] = P(z_t, z_{t+1} | all x)."""
    alpha, c, loglik = hmm_forward(pi, A, B, obs)
    beta = hmm_backward(A, B, obs, c)
    gamma = alpha * beta
    arriving = B[:, obs[1:]].T * beta[1:] / c[1:, None]          # evidence from t+1 onward
    xi = alpha[:-1, :, None] * A[None, :, :] * arriving[:, None, :]
    return gamma, xi, loglik


def hmm_viterbi(pi, A, B, obs):
    """The most probable hidden path, in log space."""
    with np.errstate(divide="ignore"):                      # log 0 = -inf is what we want
        log_pi, log_A, log_B = np.log(pi), np.log(A), np.log(B)
    T, K = len(obs), len(pi)
    score = log_pi + log_B[:, obs[0]]
    back = np.zeros((T, K), dtype=int)
    for t in range(1, T):
        candidates = score[:, None] + log_A                 # [previous state, next state]
        back[t] = candidates.argmax(axis=0)
        score = candidates.max(axis=0) + log_B[:, obs[t]]
    path = [int(score.argmax())]
    for t in range(T - 1, 0, -1):
        path.append(int(back[t, path[-1]]))
    return path[::-1], float(score.max())


# A weather model: hidden state 0 = sunny, 1 = rainy; observation 0 = walk, 1 = shop, 2 = clean.
wx_pi = np.array([0.6, 0.4])
wx_A = np.array([[0.7, 0.3],
                 [0.4, 0.6]])
wx_B = np.array([[0.6, 0.3, 0.1],
                 [0.1, 0.4, 0.5]])
wx_obs = [0, 1, 2, 2, 0, 1, 2]

bf_lik, bf_smoothed, bf_path = hmm_brute_force(wx_pi, wx_A, wx_B, wx_obs)
alpha, scale, loglik = hmm_forward(wx_pi, wx_A, wx_B, wx_obs)
gamma, xi, _ = hmm_smooth(wx_pi, wx_A, wx_B, wx_obs)
vit_path, vit_score = hmm_viterbi(wx_pi, wx_A, wx_B, wx_obs)

assert abs(math.exp(loglik) - bf_lik) < 1e-15                 # evaluation
assert np.allclose(gamma, bf_smoothed)                        # smoothing
assert vit_path == bf_path                                    # decoding
# Filtering at time t is smoothing on the prefix x_1..x_t.
for t in range(len(wx_obs)):
    prefix_smoothed = hmm_brute_force(wx_pi, wx_A, wx_B, wx_obs[:t + 1])[1]
    assert np.allclose(alpha[t], prefix_smoothed[-1])
# The first two steps by hand.
assert np.allclose(alpha[0], [0.9, 0.1]) and np.allclose(alpha[1], [0.201 / 0.333, 0.132 / 0.333])
# The pairwise posteriors are consistent with the single-step ones.
assert np.allclose(xi.sum(axis=2), gamma[:-1]) and np.allclose(xi.sum(axis=1), gamma[1:])

# Scaling matters: the raw likelihood of a long sequence underflows, the log does not.
long_obs = list(np.random.default_rng(2).integers(0, 3, size=2000))
assert math.isfinite(hmm_forward(wx_pi, wx_A, wx_B, long_obs)[2])
assert math.exp(hmm_forward(wx_pi, wx_A, wx_B, long_obs)[2]) == 0.0
```

### The best path is not the best states

Choosing the most probable state at each time separately (the argmax of each $\gamma_t$) maximizes the expected number of correct states. Viterbi maximizes the probability that the whole path is correct. The first can produce a sequence that the model considers impossible.

Here is a three-state example. Let the observations carry no information, so the posterior over paths is the prior. Start in state 0 with probability 0.6 and in state 1 with probability 0.4. From state 0 the chain moves to state 1 or state 2, half the time each, and never stays. From state 1 it always moves to state 0. Over two steps there are three possible paths:

| Path | Probability |
|---|---|
| 0 then 1 | $0.6 \times 0.5 = 0.3$ |
| 0 then 2 | $0.6 \times 0.5 = 0.3$ |
| 1 then 0 | $0.4 \times 1 = 0.4$ |

The most probable path is "1 then 0". Now look at each time step separately. At step 1, state 0 has probability 0.6. At step 2, state 0 has probability 0.4 against 0.3 each for the others. The individually most likely states are "0 then 0", a path with probability zero, because state 0 never follows itself.

```python
# Three states, and an observation that carries no information (one symbol),
# so the posterior over paths is just the prior over paths.
tr_pi = np.array([0.6, 0.4, 0.0])
tr_A = np.array([[0.0, 0.5, 0.5],
                 [1.0, 0.0, 0.0],
                 [1 / 3, 1 / 3, 1 / 3]])
tr_B = np.ones((3, 1))
tr_obs = [0, 0]

tr_gamma, _, _ = hmm_smooth(tr_pi, tr_A, tr_B, tr_obs)
pointwise = [int(k) for k in tr_gamma.argmax(axis=1)]
best, _ = hmm_viterbi(tr_pi, tr_A, tr_B, tr_obs)

assert np.allclose(tr_gamma, [[0.6, 0.4, 0.0], [0.4, 0.3, 0.3]])
assert pointwise == [0, 0] and best == [1, 0]
assert tr_pi[0] * tr_A[0, 0] == 0.0          # the pointwise answer is an impossible path
assert tr_pi[1] * tr_A[1, 0] == 0.4          # the Viterbi path has probability 0.4
```

Use Viterbi when the output must be a coherent sequence (a sentence of tags, a decoded message). Use the smoothed marginals when you care about each position on its own or need per-step probabilities.

### Learning: Baum-Welch

If the hidden states were observed, learning would be counting: $A_{ij}$ is the fraction of visits to state $i$ followed by state $j$, and $B_j(x)$ the fraction of visits to $j$ that emitted $x$. That is how the supervised [HMM tagger](../nlp/pre-transformer-nlp#hidden-markov-models) is trained from a hand-tagged corpus.

When the states are hidden there is nothing to count. This is the situation [EM](./clustering#the-em-algorithm) was designed for, and the HMM version is called **Baum-Welch**:

- **E-step.** With the current parameters, run forward-backward to get $\gamma_t(i)$ and $\xi_t(i, j)$. These are expected counts: $\sum_t \gamma_t(i)$ is the expected number of visits to state $i$, and $\sum_t \xi_t(i, j)$ the expected number of transitions from $i$ to $j$.
- **M-step.** Apply the counting formulas to the expected counts:

$$
\pi_i = \gamma_1(i), \qquad
A_{ij} = \frac{\sum_{t=1}^{T-1} \xi_t(i, j)}{\sum_{t=1}^{T-1} \gamma_t(i)}, \qquad
B_j(x) = \frac{\sum_{t \,:\, x_t = x} \gamma_t(j)}{\sum_{t=1}^{T} \gamma_t(j)}.
$$

For a Gaussian mixture the E-step computed each point's responsibilities independently. Here the labels are coupled along the chain, so it needs forward-backward. Nothing else changes, including the [guarantee](./clustering#why-em-works) that the likelihood of the data never decreases from one iteration to the next.

```python
def hmm_sample(pi, A, B, T, rng):
    states, obs = [], []
    for t in range(T):
        dist = pi if t == 0 else A[states[-1]]
        states.append(int(rng.choice(len(pi), p=dist)))
        obs.append(int(rng.choice(B.shape[1], p=B[states[-1]])))
    return states, obs


def baum_welch(obs, K, M, n_iter, rng):
    """EM for an HMM with K states and M symbols. Returns the parameters and the log-likelihood trace."""
    pi = rng.dirichlet(np.ones(K))
    A = rng.dirichlet(np.ones(K), size=K)
    B = rng.dirichlet(np.ones(M), size=K)
    obs = np.asarray(obs)
    one_hot = np.eye(M)[obs]                        # (T, M)
    trace = []
    for _ in range(n_iter):
        # E-step: posterior over hidden states and transitions under the current parameters.
        gamma, xi, loglik = hmm_smooth(pi, A, B, obs)
        trace.append(loglik)
        # M-step: the counting estimates, with expected counts in place of counts.
        pi = gamma[0]
        A = xi.sum(axis=0)
        A /= A.sum(axis=1, keepdims=True)
        B = gamma.T @ one_hot
        B /= B.sum(axis=1, keepdims=True)
    trace.append(hmm_forward(pi, A, B, obs)[2])
    return pi, A, B, trace


rng = np.random.default_rng(3)
true_pi = np.array([0.5, 0.5])
true_A = np.array([[0.9, 0.1],
                   [0.2, 0.8]])
true_B = np.array([[0.8, 0.15, 0.05],
                   [0.1, 0.2, 0.7]])
_, bw_obs = hmm_sample(true_pi, true_A, true_B, 800, rng)

fit_pi, fit_A, fit_B, bw_trace = baum_welch(bw_obs, K=2, M=3, n_iter=40, rng=rng)

# EM never decreases the likelihood of the data.
assert all(later >= earlier - 1e-9 for earlier, later in zip(bw_trace, bw_trace[1:]))
assert bw_trace[-1] > bw_trace[0] + 50
# Fitted to this sequence, the learned model explains it at least as well as the true one.
true_loglik = hmm_forward(true_pi, true_A, true_B, bw_obs)[2]
assert bw_trace[-1] > true_loglik - 1.0
# The states come back in arbitrary order; match them to the truth before comparing.
perm = [0, 1] if fit_B[0, 0] > fit_B[1, 0] else [1, 0]
assert np.abs(fit_A[perm][:, perm] - true_A).max() < 0.1
assert np.abs(fit_B[perm] - true_B).max() < 0.1
```

Two practical points carry over from mixtures. EM finds a local maximum, so run it from several starting points. And the states have no inherent identity, so they come back in arbitrary order (the code matches them to the truth before comparing).

### The same recursions elsewhere

- A [linear-chain CRF](../nlp/transformer-era-nlp#crfs-for-sequence-labeling) is the undirected, discriminative version of an HMM. Its forward algorithm computes the partition function $Z(x)$, and its Viterbi is the same max recursion over arbitrary scores where the HMM has log probabilities.
- **CTC**, the loss that trains speech recognizers without frame-level alignments, sums the probability of every alignment between audio frames and an output string with a forward-backward recursion over a trellis of frames and labels. It is covered in [Speech and audio models](../nlp/speech-and-audio).

The CTC version is worked through in [Speech and audio models](../nlp/speech-and-audio#ctc).

## Continuous state: the Kalman filter

### The linear-Gaussian state-space model

Keep the HMM graph and change the variables. Let the hidden state be a real vector (a position and a velocity, say) and let every conditional be linear with Gaussian noise:

$$
\begin{aligned}
x_t &= F x_{t-1} + w_t, & w_t &\sim \mathcal{N}(0, Q), \\
y_t &= H x_t + v_t, & v_t &\sim \mathcal{N}(0, R),
\end{aligned}
$$

with a Gaussian prior on the first state. (Notation switches here to the convention of the tracking literature: $x$ is the hidden state and $y$ the measurement.) $F$ is the dynamics, $Q$ the **process noise** (how far the state can stray from the dynamics per step), $H$ says which combination of state components a sensor reads, and $R$ is the **measurement noise**. This is a **linear-Gaussian state-space model**.

Here the belief is a density, and the sum over previous states becomes an integral. What makes the problem tractable is that every belief stays Gaussian. A Gaussian pushed through a linear map is Gaussian, a sum of independent Gaussians is Gaussian, and a Gaussian conditioned on a linear observation is Gaussian. So the belief at every step is described completely by a mean vector $m$ and a covariance matrix $P$, and filtering is a recursion on those two objects. That recursion is the **Kalman filter**. It is not an approximation: for this model it computes the exact posterior.

### Predict

Suppose the belief after step $t - 1$ is $x_{t-1} \sim \mathcal{N}(m, P)$. The next state is $F x_{t-1}$ plus independent noise. By the [affine rule for Gaussians](../math/distributions#the-multivariate-normal), $F x_{t-1} \sim \mathcal{N}(F m, F P F^\top)$, and adding independent noise adds its covariance:

$$
m^- = F m, \qquad P^- = F P F^\top + Q.
$$

The mean follows the dynamics. The uncertainty is reshaped by the dynamics and then grows by $Q$.

### Update

Now a measurement $y = H x + v$ arrives. Before seeing it, the state and the measurement are jointly Gaussian. The measurement has mean $H m^-$, its covariance is $S = H P^- H^\top + R$, and its covariance with the state is $\operatorname{Cov}(x, y) = P^- H^\top$:

$$
\begin{pmatrix} x \\ y \end{pmatrix} \sim \mathcal{N}\left( \begin{pmatrix} m^- \\ H m^- \end{pmatrix}, \begin{pmatrix} P^- & P^- H^\top \\ H P^- & S \end{pmatrix} \right).
$$

The update is the [conditioning formula for a joint Gaussian](../math/distributions#the-multivariate-normal), applied to this block matrix with $\Sigma_{12} = P^- H^\top$ and $\Sigma_{22} = S$:

$$
K = P^- H^\top S^{-1}, \qquad
m = m^- + K\,(y - H m^-), \qquad
P = P^- - K S K^\top = (I - K H)\, P^-.
$$

That is the whole derivation. The matrix $K$ is the **Kalman gain**. The vector $y - H m^-$ is the **innovation**: the part of the measurement that the prediction did not anticipate. The new mean is the predicted mean plus the gain times the surprise.

The new covariance does not depend on the measured value $y$, only on the model matrices, so the filter's accuracy can be computed before any data arrives. And it is never larger than the predicted covariance: a measurement cannot increase uncertainty.

### The gain is a precision-weighted average

In one dimension with $H = 1$, write $p = P^-$ and $r = R$. Then

$$
K = \frac{p}{p + r}, \qquad m = (1 - K)\, m^- + K\, y, \qquad P = \frac{p\, r}{p + r}.
$$

The gain says how far to move from the prediction toward the measurement. A precise sensor ($r$ small) gives $K$ near 1: believe the measurement. A confident prediction ($p$ small) gives $K$ near 0: ignore it. In terms of **precision**, the reciprocal of variance, the same update reads

$$
\frac{1}{P} = \frac{1}{p} + \frac{1}{r}, \qquad m = \frac{\tfrac{1}{p}\, m^- + \tfrac{1}{r}\, y}{\tfrac{1}{p} + \tfrac{1}{r}}.
$$

Precisions add, and the mean is the precision-weighted average of the two estimates. This is the [normal-normal conjugate update](../math/bayesian-inference#normal-normal-learning-a-mean-with-known-noise) with the prediction as the prior.

### One step by hand

A boat drifts along a line. The current belief about its position is $\mathcal{N}(10, 4)$. Between readings it drifts as a random walk with variance $Q = 1$ (so $F = 1$), and a GPS reads position with noise variance $R = 5$. The next reading is $y = 13$.

- **Predict.** Mean $10$, variance $4 + 1 = 5$.
- **Gain.** $K = 5 / (5 + 5) = 0.5$.
- **Update.** Innovation $13 - 10 = 3$. Mean $10 + 0.5 \times 3 = 11.5$. Variance $(1 - 0.5) \times 5 = 2.5$.

Prediction and measurement were equally uncertain (variance 5 each), so the answer lands halfway between them with half the variance.

<figure>
<svg viewBox="0 0 360 200" width="360" role="img" aria-label="Three bell curves on one axis. A wide dashed curve centered at 10 is the prediction. A wide thin curve centered at 13 is the measurement. A taller, narrower bold curve centered at 11.5 is the posterior that combines them.">
  <g fill="none" stroke="currentColor">
    <path stroke-width="1" d="M20 150 L340 150 M155 150 L155 155 M180 150 L180 155 M205 150 L205 155"/>
    <path stroke-width="1.5" stroke-dasharray="5 4" d="M20 149.8 L36 149.4 L52 147.8 L64 144.9 L76 139.6 L88 130.7 L100 117.7 L112 101.3 L124 83.5 L136 68.0 L144 60.9 L152 57.5 L156 57.3 L160 58.1 L168 62.8 L176 70.9 L188 87.2 L200 104.9 L212 120.8 L224 132.9 L236 141.0 L248 145.7 L260 148.1 L276 149.5 L300 149.9 L340 150.0"/>
    <path stroke-width="1" d="M20 150.0 L60 149.9 L84 149.5 L100 148.1 L112 145.7 L124 141.0 L136 132.9 L148 120.8 L160 104.9 L172 87.2 L184 70.9 L192 62.8 L200 58.1 L204 57.3 L208 57.5 L216 60.9 L224 68.0 L236 83.5 L248 101.3 L260 117.7 L272 130.7 L284 139.6 L296 144.9 L308 147.8 L324 149.4 L340 149.8"/>
    <path stroke-width="3" d="M20 150.0 L84 149.8 L96 149.1 L104 147.8 L112 145.0 L120 139.6 L128 130.5 L136 116.5 L144 97.4 L152 74.5 L160 51.0 L168 31.5 L172 24.6 L176 20.3 L180 18.8 L184 20.3 L188 24.6 L192 31.5 L200 51.0 L208 74.5 L216 97.4 L224 116.5 L232 130.5 L240 139.6 L248 145.0 L256 147.8 L264 149.1 L276 149.8 L340 150.0"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="180" y="12">posterior N(11.5, 2.5)</text>
    <text x="134" y="46" text-anchor="end">prediction N(10, 5)</text>
    <text x="226" y="46" text-anchor="start">measurement 13, noise 5</text>
    <text x="155" y="168">10</text><text x="180" y="168">11.5</text><text x="205" y="168">13</text>
    <text x="180" y="190">predict widens the belief, update narrows it</text>
  </g>
</svg>
<figcaption>The update step of the worked example. The prediction (dashed) and the measurement likelihood (thin) are multiplied and renormalized. The product of two Gaussians is a Gaussian whose precision is the sum of theirs, so the posterior (bold) is narrower than either and sits between them, closer to whichever was more precise.</figcaption>
</figure>

Keep cycling and the variance settles. After an update with variance $P$, the next prediction has variance $P + 1$, and the next update gives $5(P + 1)/(P + 6)$. Setting that equal to $P$ gives $P^2 + P - 5 = 0$, so $P = 1.79$ and the gain converges to $2.79 / 7.79 = 0.358$. In steady state the Kalman filter for this model is an exponential moving average with smoothing constant 0.358, which is the precise sense in which [exponential smoothing](./time-series#simple-exponential-smoothing) is the optimal filter for a random walk observed in noise.

### A 2D constant-velocity tracker

The standard first tracking model has state $(x, y, v_x, v_y)$. Position advances by velocity times the time step $\Delta t$, velocity persists, a small random acceleration perturbs both, and the sensor measures position only:

$$
F = \begin{pmatrix} 1 & 0 & \Delta t & 0 \\ 0 & 1 & 0 & \Delta t \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{pmatrix}, \qquad
H = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \end{pmatrix}.
$$

The code checks the hand example and then checks the recursion against brute force, which for a linear-Gaussian model means writing down the joint Gaussian of every state and every measurement at once and conditioning a single time.

```python
def kalman_predict(m, P, F, Q):
    """Push N(m, P) through x' = F x + noise, noise ~ N(0, Q)."""
    return F @ m, F @ P @ F.T + Q


def kalman_update(m, P, y, H, R):
    """Condition N(m, P) on a measurement y = H x + noise, noise ~ N(0, R)."""
    S = H @ P @ H.T + R                      # covariance of the predicted measurement
    K = P @ H.T @ np.linalg.inv(S)           # Kalman gain
    m_new = m + K @ (y - H @ m)              # correct by the gain times the surprise
    P_new = (np.eye(len(m)) - K @ H) @ P
    return m_new, P_new, K


def kalman_filter(m0, P0, F, Q, H, R, ys):
    """x_1 ~ N(m0, P0). Returns the filtered means and covariances for every step."""
    m, P = m0, P0
    means, covs = [], []
    for t, y in enumerate(ys):
        if t > 0:
            m, P = kalman_predict(m, P, F, Q)
        m, P, _ = kalman_update(m, P, y, H, R)
        means.append(m)
        covs.append(P)
    return np.array(means), np.array(covs)


# The worked example: belief N(10, 4), random-walk noise 1, measurement noise 5, reading 13.
one = np.eye(1)
m_pred, P_pred = kalman_predict(np.array([10.0]), 4.0 * one, one, 1.0 * one)
m_post, P_post, gain = kalman_update(m_pred, P_pred, np.array([13.0]), one, 5.0 * one)
assert np.allclose([m_pred[0], P_pred[0, 0]], [10.0, 5.0])
assert np.allclose([gain[0, 0], m_post[0], P_post[0, 0]], [0.5, 11.5, 2.5])
# The same update as a precision-weighted average of prediction and measurement.
precision = 1 / 5.0 + 1 / 5.0
assert np.isclose(P_post[0, 0], 1 / precision)
assert np.isclose(m_post[0], (10.0 / 5.0 + 13.0 / 5.0) / precision)
# Iterating predict and update drives the variance to a fixed point: P^2 + P - 5 = 0.
P_iter = 4.0 * one
for _ in range(50):
    _, P_iter = kalman_predict(np.zeros(1), P_iter, one, one)
    _, P_iter, gain = kalman_update(np.zeros(1), P_iter, np.zeros(1), one, 5.0 * one)
assert np.isclose(P_iter[0, 0], (math.sqrt(21) - 1) / 2) and np.isclose(gain[0, 0], 0.3583, atol=1e-4)


def lgssm_brute_force(m0, P0, F, Q, H, R, ys):
    """Build the joint Gaussian of all states and all measurements, then condition once.
    Returns the posterior mean and covariance of the last state."""
    T, d, k = len(ys), len(m0), H.shape[0]
    mean_x = np.zeros(T * d)
    cov_x = np.zeros((T * d, T * d))
    m, P = m0, P0
    for t in range(T):
        if t > 0:
            m, P = F @ m, F @ P @ F.T + Q
            # Cov(x_s, x_t) = Cov(x_s, x_{t-1}) F^T for every earlier s.
            cov_x[:t * d, t * d:(t + 1) * d] = cov_x[:t * d, (t - 1) * d:t * d] @ F.T
            cov_x[t * d:(t + 1) * d, :t * d] = cov_x[:t * d, t * d:(t + 1) * d].T
        mean_x[t * d:(t + 1) * d] = m
        cov_x[t * d:(t + 1) * d, t * d:(t + 1) * d] = P
    H_all = np.kron(np.eye(T), H)
    cov_y = H_all @ cov_x @ H_all.T + np.kron(np.eye(T), R)
    cov_xy = cov_x @ H_all.T
    solve = cov_xy @ np.linalg.inv(cov_y)
    post_mean = mean_x + solve @ (np.concatenate(ys) - H_all @ mean_x)
    post_cov = cov_x - solve @ cov_xy.T
    return post_mean[-d:], post_cov[-d:, -d:]


def constant_velocity_model(dt, accel_std, meas_std):
    """State (x, y, vx, vy); position is measured, velocity is not."""
    F = np.array([[1, 0, dt, 0],
                  [0, 1, 0, dt],
                  [0, 0, 1, 0],
                  [0, 0, 0, 1]], dtype=float)
    G = np.array([[dt ** 2 / 2, 0], [0, dt ** 2 / 2], [dt, 0], [0, dt]])   # effect of a random acceleration
    Q = accel_std ** 2 * G @ G.T
    H = np.array([[1, 0, 0, 0],
                  [0, 1, 0, 0]], dtype=float)
    R = meas_std ** 2 * np.eye(2)
    return F, Q, H, R


def simulate_lgssm(m0, P0, F, Q, H, R, T, rng):
    x = rng.multivariate_normal(m0, P0)
    xs, ys = [], []
    for t in range(T):
        if t > 0:
            x = F @ x + rng.multivariate_normal(np.zeros(len(m0)), Q)
        xs.append(x)
        ys.append(H @ x + rng.multivariate_normal(np.zeros(H.shape[0]), R))
    return np.array(xs), np.array(ys)


rng = np.random.default_rng(4)
cv_F, cv_Q, cv_H, cv_R = constant_velocity_model(dt=1.0, accel_std=0.2, meas_std=3.0)
cv_m0, cv_P0 = np.zeros(4), np.diag([25.0, 25.0, 4.0, 4.0])
cv_x, cv_y = simulate_lgssm(cv_m0, cv_P0, cv_F, cv_Q, cv_H, cv_R, 200, rng)
cv_means, cv_covs = kalman_filter(cv_m0, cv_P0, cv_F, cv_Q, cv_H, cv_R, cv_y)

# The recursion gives exactly what one big Gaussian conditioning gives, at every prefix length.
for T in [1, 2, 5, 8]:
    bf_mean, bf_cov = lgssm_brute_force(cv_m0, cv_P0, cv_F, cv_Q, cv_H, cv_R, cv_y[:T])
    assert np.allclose(cv_means[T - 1], bf_mean) and np.allclose(cv_covs[T - 1], bf_cov)

# The filtered positions are much closer to the truth than the raw measurements.
mse_raw = np.mean((cv_y - cv_x[:, :2]) ** 2)
mse_filtered = np.mean((cv_means[:, :2] - cv_x[:, :2]) ** 2)
assert mse_filtered < 0.4 * mse_raw
# Velocity was never measured, yet it is recovered from how the positions move.
assert np.mean((cv_means[20:, 2:] - cv_x[20:, 2:]) ** 2) < 0.5
```

The measurements have error variance 9 per coordinate. The filtered positions have a mean squared error of about 3, close to the 2.75 the filter's own covariance reports. Velocity, which no sensor measured, is estimated with variance about 0.2, purely from the correlation between position and velocity that the dynamics write into $P$.

Each step costs $O(d^3)$ for a state of dimension $d$ (matrix products and one inverse of the measurement-sized matrix $S$), independent of how long the filter has been running. Production code replaces the explicit inverse with a linear solve.

### Smoothing and nonlinear systems

**Smoothing.** The Kalman filter is the forward pass. The backward pass that turns filtered beliefs into smoothed ones, the counterpart of $\beta$ in an HMM, is the **Rauch-Tung-Striebel (RTS) smoother**, another recursion on means and covariances.

**Nonlinear systems.** Real dynamics and sensors are rarely linear: a radar measures range and bearing, which are a square root and an arctangent of the position. Push a Gaussian through a nonlinear function and the result is no longer Gaussian, so the exact recursion is lost. Two approximations keep the Kalman structure by forcing the belief back into Gaussian form at every step:

- The **extended Kalman filter** (EKF) replaces each nonlinear function by its first-order Taylor expansion around the current mean, and uses the Jacobian matrices in place of $F$ and $H$. It is cheap, and wrong when the function curves noticeably over the width of the belief.
- The **unscented Kalman filter** (UKF) picks a small deterministic set of points ($2d + 1$ of them) that match the belief's mean and covariance, pushes each through the true nonlinear function, and fits a Gaussian to the results. It needs no derivatives and captures curvature better.

Both still assume a single bump, which cannot describe a posterior with two modes (a robot in one of two identical corridors).

### The particle filter

The **particle filter** drops the Gaussian assumption and represents the belief by a cloud of $N$ weighted samples, called particles. It is likelihood weighting run along the chain, with one addition. Each step does three things:

1. **Sample.** Move every particle forward by sampling from the transition model. This is the predict step, done by simulation, and the dynamics can be any function you can simulate.
2. **Weight.** Multiply each particle's weight by the likelihood of the new measurement at that particle. This is the update step.
3. **Resample.** Draw $N$ new particles from the current ones with probability proportional to weight, and reset all weights to equal. Particles in good regions are duplicated, and particles in bad regions vanish.

Step 3 addresses the method's built-in failure. Without it, weights are multiplied by a new likelihood at every step, their spread grows without bound, and after a few dozen steps one particle holds nearly all the weight while the rest contribute nothing. This is **weight degeneracy**, the same collapse of effective sample size that hurt likelihood weighting. Because resampling itself adds noise, the usual rule is to do it only when the effective sample size falls below a threshold such as $N/2$.

To check the implementation, run it on the one-dimensional boat model, where the Kalman filter gives the exact answer.

```python
def gaussian_log_pdf(x, mean, var):
    return -0.5 * (np.log(2 * np.pi * var) + (x - mean) ** 2 / var)


def particle_filter(ys, n, sample_initial, sample_transition, log_likelihood, rng, resample=True):
    """Bootstrap particle filter. Returns the posterior mean and effective sample size per step."""
    particles = sample_initial(n)
    log_w = np.zeros(n)
    means, ess_trace = [], []
    for t, y in enumerate(ys):
        if t > 0:
            particles = sample_transition(particles)          # sample: move each particle
        log_w = log_w + log_likelihood(y, particles)          # weight: score against the measurement
        w = np.exp(log_w - log_w.max())
        w /= w.sum()
        means.append(np.sum(w * particles))
        ess = 1.0 / np.sum(w ** 2)
        ess_trace.append(ess)
        if resample and ess < n / 2:                          # resample: clone heavy, drop light
            particles = particles[rng.choice(n, size=n, p=w)]
            log_w = np.zeros(n)
        else:
            log_w = np.log(w + 1e-300)
    return np.array(means), np.array(ess_trace)


# The 1D model from the worked example: random walk with variance 1, measurement variance 5.
rng = np.random.default_rng(5)
pf_x, pf_y = simulate_lgssm(np.array([10.0]), 4.0 * one, one, one, one, 5.0 * one, 60, rng)
exact_means, _ = kalman_filter(np.array([10.0]), 4.0 * one, one, one, one, 5.0 * one, pf_y)

pf_args = dict(
    ys=pf_y[:, 0], n=5000,
    sample_initial=lambda n: 10.0 + 2.0 * rng.standard_normal(n),
    sample_transition=lambda p: p + rng.standard_normal(len(p)),
    log_likelihood=lambda y, p: gaussian_log_pdf(y, p, 5.0),
    rng=rng,
)
pf_means, pf_ess = particle_filter(**pf_args)
raw_means, raw_ess = particle_filter(**pf_args, resample=False)

# With resampling the particles track the exact (Kalman) posterior mean.
assert np.max(np.abs(pf_means - exact_means[:, 0])) < 0.2
assert pf_ess.min() > 1000
# Without it the weights degenerate: a handful of particles carry everything.
assert raw_ess[-1] < 0.02 * 5000
assert np.max(np.abs(raw_means - exact_means[:, 0])) > np.max(np.abs(pf_means - exact_means[:, 0]))
```

The cost is $O(N)$ per step. The catch is dimension: the number of particles needed to cover the state space grows exponentially with the dimension of the state, so particle filters are practical for a handful of dimensions (a robot's pose on a map) and not for hundreds.

The three filters are one algorithm, predict then update on the same graph, with different representations of the belief: a vector of $K$ probabilities, a mean and covariance, or a cloud of samples.

## Learning the model

### Complete data: counting

Suppose every variable is observed in every training example. The log-likelihood of a Bayesian network is a sum over examples of a sum over nodes of $\log P(x_i \mid \operatorname{pa}(x_i))$. Each table appears in its own group of terms, so the tables can be fitted separately, and the maximum-likelihood estimate of each entry is a ratio of counts:

$$
\hat{P}(x_i = v \mid \operatorname{pa}(x_i) = u) = \frac{N(v, u)}{N(u)},
$$

the number of examples with that parent setting and that value, over the number with that parent setting. Learning a directed model from complete data needs no optimization and no inference.

Raw counts have a known flaw. A parent setting with few examples gives a noisy estimate, and a combination never seen gives a probability of exactly zero, which then vetoes every joint assignment containing it. The Bayesian fix is to put a [Dirichlet prior](../math/distributions#dirichlet) on each row of each table. The Dirichlet is conjugate to the categorical distribution (the multi-valued version of the [beta-binomial update](../math/bayesian-inference#beta-binomial-learning-a-probability)), so the posterior mean has a closed form that amounts to adding a pseudo-count $\alpha$ to every cell:

$$
\hat{P}(x_i = v \mid u) = \frac{N(v, u) + \alpha}{N(u) + \alpha V},
$$

where $V$ is the number of values of $x_i$. With $\alpha = 1$ this is Laplace smoothing, the same device used for [n-gram language models](../nlp/pre-transformer-nlp#smoothing).

```python
def fit_tables(net, order, samples, pseudo_count):
    """Estimate every conditional table from complete data: counts plus a Dirichlet pseudo-count."""
    col = {v: i for i, v in enumerate(order)}
    fitted, counts_seen = {}, {}
    for var, (parents, table) in net.items():
        counts = np.zeros(table.shape)
        index = tuple(samples[:, col[q]] for q in parents) + (samples[:, col[var]],)
        np.add.at(counts, index, 1)
        fitted[var] = (parents, (counts + pseudo_count) / (counts + pseudo_count).sum(axis=-1, keepdims=True))
        counts_seen[var] = counts.sum(axis=-1)
    return fitted, counts_seen


rng = np.random.default_rng(6)
data, _ = forward_sample(ALARM_NET, ALARM_ORDER, 100_000, rng)
learned, seen = fit_tables(ALARM_NET, ALARM_ORDER, data, pseudo_count=1.0)

for var, (parents, table) in ALARM_NET.items():
    learned_table = learned[var][1]
    assert np.allclose(learned_table.sum(axis=-1), 1.0)
    well_observed = seen[var] > 1000                 # parent settings with plenty of data
    assert np.abs(learned_table - table)[well_observed].max() < 0.03
    assert learned_table.min() > 0                   # smoothing: nothing is ever declared impossible

# Burglary and earthquake together is a 1-in-5000 event: about 20 rows out of 100,000.
assert seen["A"][1, 1] < 60
# The learned network answers queries almost as the true one does.
learned_answer = enumerate_posterior(learned, ALARM_ORDER, "B", {"C": 1})[1]
assert abs(learned_answer - enumerate_posterior(ALARM_NET, ALARM_ORDER, "B", {"C": 1})[1]) < 0.03
```

The row for "burglary and earthquake" shows why the number of parents has to stay small. That parent setting occurs in about 1 example in 5,000, so even 100,000 examples leave its entry poorly determined. Every added parent doubles the number of rows and halves the data per row.

### Hidden variables: EM

When some variables are never observed (the states of an HMM, the cluster labels of a mixture, a disease that is never confirmed), the likelihood sums over them and the per-table decomposition is lost. [EM](./clustering#the-em-algorithm) restores it: the E-step runs inference to compute the posterior over hidden variables for each example, and the M-step applies the counting formulas above with expected counts in place of observed ones. Baum-Welch was exactly this. Learning with hidden variables calls inference as a subroutine, so models with cheap inference are also the ones that are easy to train.

### Learning the structure

Sometimes the graph itself is unknown. There are two families of methods. **Score-based** methods define a score for a candidate graph, typically the fitted log-likelihood minus a penalty on the number of parameters such as [BIC](../math/bayesian-inference#comparing-models), and search over graphs by adding, deleting and reversing edges. The penalty is essential, because adding an edge never lowers the likelihood, and the search is heuristic because the number of acyclic graphs is enormous. **Constraint-based** methods, of which the PC algorithm is the best known, run statistical tests of conditional independence on the data and assemble a graph consistent with the results.

Both face the same limit. Different graphs can encode exactly the same set of conditional independences: the chain $X \to Y \to Z$, its reverse, and the fork $X \leftarrow Y \to Z$ all say only that $X \perp Z \mid Y$. Such graphs form a **Markov equivalence class**, characterized by having the same edges ignoring direction and the same colliders. Observational data can at best identify the class, never the member. So arrows in a learned Bayesian network are not causal claims, and orienting them takes interventions or assumptions of the kind discussed in [Causal inference](./causal-inference#causal-graphs).

## Where these ideas live now

Neural networks have replaced hand-built graphical models in most perception and language tasks. The framework remains the language in which the neural models are described.

**Autoregressive models are fully connected Bayesian networks.** A language model factorizes the probability of a sequence by the chain rule, $P(x_1, \ldots, x_T) = \prod_t P(x_t \mid x_1, \ldots, x_{t-1})$, and assumes no independences whatever: every token has every earlier token as a parent. The neural network is a way to share parameters across all those tables by computing each conditional with one function of the context. Sampling from a language model is forward sampling in this network, which is why it is easy.

**Latent-variable deep models.** A [variational autoencoder](../deep-learning/generative-models#from-autoencoders-to-vaes) is the two-node network $z \to x$: a Gaussian prior on a latent vector and a likelihood $P(x \mid z)$ whose parameters are produced by a neural network. The posterior $P(z \mid x)$ is intractable, so a second network is trained to output a variational approximation to it, and both are fitted by maximizing the ELBO. A [diffusion model](../deep-learning/generative-models#diffusion-models) is a long Markov chain $x_T \to \cdots \to x_1 \to x_0$ from noise to data, with every transition a learned Gaussian. Its forward noising process is a fixed linear-Gaussian chain, which is why so many of its formulas are closed-form Gaussian conditionals.

**Probabilistic programming.** Languages such as Stan, PyMC and NumPyro let you write a generative model as a program (draw this parameter from that prior, draw the data from this likelihood) and then run inference automatically, usually with [Hamiltonian Monte Carlo](../math/bayesian-inference#hamiltonian-monte-carlo) or variational inference. The program is a Bayesian network described by code.

**Tracking and sensor fusion.** Kalman filters and their extended and unscented variants remain the default for combining inertial sensors, GPS, radar and cameras into one state estimate in aircraft, phones, robots and vehicles. Many video trackers run a neural detector on each frame and link its boxes over time with a constant-velocity Kalman filter like the one above. Particle filters are a standard tool for robot localization on a known map.

**Speech and biology.** HMMs with Gaussian-mixture emissions were the core of speech recognition for decades: states were pieces of phonemes, Baum-Welch trained them and Viterbi decoded. Neural networks first replaced the emission model and later the whole pipeline. In computational biology, HMMs that model families of related sequences are still used to find genes and classify proteins.

## Which model, which algorithm

| Situation | Model | Inference |
|---|---|---|
| A few discrete variables with known mechanisms | Bayesian network | Variable elimination |
| Tree-structured model | Tree BN or MRF | Sum-product for marginals, max-product for the best assignment |
| Discrete hidden state over time | HMM | Forward (online), forward-backward (offline), Viterbi (best path), Baum-Welch (learning) |
| Continuous state, linear dynamics, Gaussian noise | Linear-Gaussian state space | Kalman filter, RTS smoother |
| Continuous state, mildly nonlinear | Nonlinear state space | Extended or unscented Kalman filter |
| Nonlinear or multimodal, low-dimensional state | Any state space you can simulate | Particle filter |
| Labeling a sequence given rich input features | Linear-chain CRF | Forward for $Z(x)$, Viterbi to decode |
| Grid or other loopy graph, large | MRF | Gibbs sampling, loopy BP, mean field |
| Large directed model, evidence near the roots | Bayesian network | Likelihood weighting |
| Large directed model, evidence at the leaves | Bayesian network | Gibbs sampling or variational inference |

The first question is always treewidth. If the graph is a chain, a tree, or close to one, use an exact algorithm. If not, choose between sampling (asymptotically exact, slow) and an optimization-based approximation (fast, biased).

## Common traps

- **Reading arrows as causes.** A Bayesian network encodes conditional independences. Graphs with different arrows can represent the same distribution, and only a causal model licenses conclusions about interventions.
- **Treating potentials as probabilities.** The entries of an MRF potential are compatibility scores. They do not sum to one, and unnormalized scores from two different models are not comparable.
- **Multiplying raw probabilities along a sequence.** Unscaled forward variables underflow after a few hundred steps. Normalize each step and sum the logs, or work in log space.
- **Decoding by per-position argmax.** The most likely state at each step can form an impossible path. Use Viterbi when the sequence must be coherent.
- **Assuming elimination order is a detail.** A poor order can turn a linear-time computation into an exponential one on the very same graph.
- **Trusting a sampler without checking it.** Rejection sampling and likelihood weighting waste nearly everything when the evidence is unlikely, so look at the acceptance rate or the effective sample size. Gibbs sampling can sit in one mode indefinitely, so run several chains.
- **Zeros in learned tables.** An unsmoothed count of zero makes every assignment containing that combination impossible and can disconnect a Gibbs sampler. Add pseudo-counts.
- **Tuning a Kalman filter by the wrong knob.** Only the ratio of process noise to measurement noise sets the gain. With $Q$ too small the filter becomes overconfident and ignores measurements, so it lags behind a maneuvering target. With $Q$ too large it just follows the noise.

## Explain it simply

Imagine trying to describe everything that could happen in a town: who is home, whose alarm is ringing, who is phoning whom. Listing every combination is hopeless, so you write a short card for each thing, saying only what it directly depends on: "the alarm rings if there is a burglar or an earthquake", "the neighbor calls if the alarm rings". A graphical model is that stack of cards, plus a map with a line between any two things that share a card. The map tells you what can be ignored: once you know the alarm is ringing, the neighbor's call adds nothing about burglars.

To answer a question such as "the neighbor called, was there a burglary?", you do not consider every state of the whole town. You work along the map, combining cards and summarizing as you go, like a message passed along a line of people, each telling the next only what they need to know. When the map is a line or a tree, this is quick and exact. When it is a tangle, you simulate many random towns instead and count.

A hidden Markov model is the special case where the map is a timeline: something you cannot see changes step by step, and you get a clue at each step. A Kalman filter is the same thing when the hidden quantity is a number, such as position. It is how you would navigate a boat in fog: guess where you are from your speed and heading, and when a blurry reading arrives, move your guess part of the way toward it, further if you trust the reading more.

## Practice questions

1. A joint distribution over 20 binary variables is represented by a Bayesian network in which every node has at most 2 parents. At most how many free parameters does the network have, and how many does an unstructured joint table have? What assumption buys the difference?
2. In the alarm network, state whether each pair is independent: (a) $B$ and $E$; (b) $B$ and $E$ given $C$; (c) $C$ and $R$; (d) $C$ and $R$ given $E$; (e) $B$ and $C$ given $A$. Justify each with the junction rules.
3. Using the alarm network's tables, compute $P(e \mid a)$, and explain in words why learning that a burglary also occurred would lower it.
4. Variable elimination on a chain of $n$ variables with $K$ states costs $O(n K^2)$. What does it cost on an $m \times m$ grid, and why? What does "elimination order" change, and what does it not change?
5. You need $P(Q \mid e)$ in a large network where the evidence consists of 15 observed leaf nodes with a joint probability of about $10^{-6}$. Compare rejection sampling, likelihood weighting and Gibbs sampling for this query.
6. For the weather HMM with observations (walk, clean), compute the filtered distribution after each day and the probability of the observation sequence.
7. A Kalman filter has predicted mean 20 and predicted variance 9. A measurement of 26 arrives with noise variance 3 (and $H = 1$). Compute the gain, the updated mean and the updated variance, and verify the variance by adding precisions.
8. Describe one step of a particle filter. What is weight degeneracy, how is it detected, and what does resampling do about it? When is a particle filter the wrong tool?

::: details Answers
1. Each node needs at most $2^2 = 4$ numbers, so at most $20 \times 4 = 80$, against $2^{20} - 1 = 1{,}048{,}575$. The assumption is that each variable, given its parents, is conditionally independent of its other non-descendants.
2. (a) Independent: the only connecting paths pass through the collider $A$, which is unobserved along with its descendant. (b) Dependent: $C$ is a descendant of the collider $A$, so observing it opens the path. (c) Dependent: the path $C \leftarrow A \leftarrow E \to R$ is a chain followed by a fork, with nothing observed. (d) Independent: observing $E$ blocks that path at the fork. (e) Independent: the chain $B \to A \to C$ is blocked by observing $A$.
3. $P(e, a) = 0.00019 + 0.00594 = 0.00613$ and $P(a) = 0.02465$, so $P(e \mid a) = 0.249$. A burglary would account for the alarm by itself, so the alarm would stop being evidence for an earthquake: $P(e \mid a, b) = 0.00019 / (0.00019 + 0.00882) = 0.021$, back to almost the prior of 0.02.
4. About $O(m^2 K^{m+1})$, exponential in the side length: whatever the order, at some point a factor is created over a full row or column of about $m$ variables, because the grid's treewidth is $m$. The order changes the sizes of the intermediate factors and therefore the time and memory, possibly exponentially. It never changes the answer.
5. Rejection sampling keeps about one sample in a million, so it is useless. Likelihood weighting keeps every sample, but with all evidence at the leaves the non-evidence variables are sampled from the prior and almost all weights are tiny, so the effective sample size is a small fraction of the nominal one. Gibbs sampling conditions on the evidence at every step and only ever visits states consistent with it. It is the best of the three here, provided the chain mixes.
6. Day 1 (walk): $(0.6 \times 0.6,\ 0.4 \times 0.1) = (0.36, 0.04)$, sum $0.40$, filtered $(0.9, 0.1)$. Predict day 2: $(0.67, 0.33)$. Update with clean, likelihood $(0.1, 0.5)$: $(0.067, 0.165)$, sum $0.232$, filtered $(0.289, 0.711)$. The sequence probability is $0.40 \times 0.232 = 0.0928$.
7. $K = 9 / (9 + 3) = 0.75$. Mean $= 20 + 0.75 \times (26 - 20) = 24.5$. Variance $= (1 - 0.75) \times 9 = 2.25$. Check: $1/9 + 1/3 = 4/9$, and its reciprocal is $2.25$.
8. Move each particle by sampling from the transition model, multiply its weight by the likelihood of the new measurement, and normalize. Degeneracy is the concentration of nearly all weight on a few particles, which happens because weights are multiplied at every step. It is detected by a small effective sample size, $1 / \sum_i w_i^2$ for normalized weights. Resampling duplicates heavy particles, discards light ones and resets the weights, so computation is spent where the posterior mass is. A particle filter is the wrong tool when the model is linear and Gaussian (the Kalman filter is exact and cheaper) and when the state has many dimensions, because the number of particles required grows exponentially with dimension.
:::

## Further reading

- Volodymyr Kuleshov and Stefano Ermon, [CS228 Probabilistic Graphical Models lecture notes](https://ermongroup.github.io/cs228-notes/) (Stanford): free notes on representation, inference and learning, in more depth than this chapter.
- Kevin P. Murphy, [Probabilistic Machine Learning: Advanced Topics](https://probml.github.io/pml-book/book2) (MIT Press, 2023), free PDF from the author. The comprehensive reference for graphical models, HMMs and state-space models.
- Lawrence R. Rabiner, [A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition](https://www.biostat.wisc.edu/~kbroman/teaching/statgen/2004/refs/rabiner.pdf) (Proceedings of the IEEE, 1989): the classic statement of the three problems, forward-backward, Viterbi, Baum-Welch and scaling.
- Daniel Jurafsky and James H. Martin, [Speech and Language Processing, Appendix A: Hidden Markov Models](https://web.stanford.edu/~jurafsky/slp3/A.pdf) (draft, 3rd edition): a gentler walk through the same algorithms with worked trellises.
- Greg Welch and Gary Bishop, [An Introduction to the Kalman Filter](https://www.cs.unc.edu/~welch/kalman/kalmanIntro.html) (University of North Carolina technical report TR 95-041): a short derivation of the discrete Kalman filter and the extended Kalman filter with a worked example.
- Arnaud Doucet and Adam M. Johansen, [A Tutorial on Particle Filtering and Smoothing: Fifteen Years Later](https://wrap.warwick.ac.uk/37961) (The Oxford Handbook of Nonlinear Filtering, 2011): sequential importance sampling, degeneracy and resampling treated carefully.
