---
title: "Discrete math and proofs"
description: "Logic, proofs, induction, sets, counting, sums and recurrences: the math behind algorithm analysis and correctness arguments."
---

# Discrete math and proofs

**Discrete math** is the math of separate, countable things: logic, sets, counting, sums and recurrences, plus the proof techniques (such as induction) used to show that an algorithm is correct and to analyze its running time.

## Where this fits

The [data structures and algorithms chapters](../dsa/big-o) ask you to make two kinds of claims about code: "this is correct" and "this takes $O(n \log n)$ time". Both are mathematical claims, and discrete math is the toolkit for making them precisely. Logic tells you what a statement actually says and what its negation is. Induction is how you prove that a loop or a recursion works for every input size. Counting tells you how many subsets, permutations or paths a search might visit, which is where bounds such as $2^n$ and $n!$ come from. Recurrences turn "this function calls itself twice on half the input" into a running time.

In interviews this shows up constantly but quietly: explaining why a backtracking search visits $2^n$ states, why binary search needs $\log_2 n$ steps, why a loop invariant holds, or how many ways there are to do something (a favorite warm-up for [probability](./probability) questions).

**Course map.** This chapter covers the core of CS 2305 (Discrete Mathematics for Computing I): logic, proofs, sets, functions, induction, counting and recurrences. Asymptotic proofs and the master theorem are taken further in [the CS 6363 chapter on algorithm analysis](../coursework/cs-6363-algorithms).

## Propositional logic

A **proposition** is a statement that is either true or false. Logic builds bigger statements from smaller ones with connectives.

| Name | Symbol | Read as | True when |
|---|---|---|---|
| Negation | $\lnot p$ | not $p$ | $p$ is false |
| Conjunction | $p \land q$ | $p$ and $q$ | both are true |
| Disjunction | $p \lor q$ | $p$ or $q$ | at least one is true |
| Implication | $p \to q$ | if $p$ then $q$ | $p$ is false, or $q$ is true |
| Biconditional | $p \leftrightarrow q$ | $p$ if and only if $q$ | both have the same truth value |

### Implication is the one that trips people up

$p \to q$ is only false in one situation: $p$ is true and $q$ is false. In particular, if $p$ is false the implication is true no matter what $q$ is. "If it rains, I carry an umbrella" is not broken by a dry day.

| $p$ | $q$ | $p \to q$ |
|---|---|---|
| T | T | T |
| T | F | **F** |
| F | T | T |
| F | F | T |

So $p \to q$ means exactly the same thing as $\lnot p \lor q$. Three statements are related to an implication, and only one of them is equivalent to it:

| Statement | Form | Equivalent to $p \to q$? |
|---|---|---|
| Contrapositive | $\lnot q \to \lnot p$ | Yes, always |
| Converse | $q \to p$ | No |
| Inverse | $\lnot p \to \lnot q$ | No (it is the contrapositive of the converse) |

"If a number is divisible by 4 then it is even" is true. Its contrapositive, "if a number is odd then it is not divisible by 4", is also true. Its converse, "if a number is even then it is divisible by 4", is false (try 6).

### De Morgan's laws

Negation flips "and" and "or":

$$
\lnot(p \land q) \equiv \lnot p \lor \lnot q
\qquad\qquad
\lnot(p \lor q) \equiv \lnot p \land \lnot q
$$

You use this every time you invert a loop condition. A loop that runs `while i < n and arr[i] != target` stops when `i >= n or arr[i] == target`.

Because there are only finitely many truth assignments, a computer can check any of these laws by trying all of them:

```python
from itertools import product


def implies(p, q):
    return (not p) or q


for p, q in product([False, True], repeat=2):
    assert implies(p, q) == implies(not q, not p)            # contrapositive
    assert (not (p and q)) == ((not p) or (not q))           # De Morgan
    assert (not (p or q)) == ((not p) and (not q))           # De Morgan

# The converse is NOT equivalent: they differ for at least one assignment.
assert any(implies(p, q) != implies(q, p) for p, q in product([False, True], repeat=2))
```

### Quantifiers

Most real claims are about all members of a set or about the existence of one.

- $\forall x \, P(x)$: "for all $x$, $P(x)$ holds". One counterexample makes it false.
- $\exists x \, P(x)$: "there exists an $x$ such that $P(x)$ holds". One example makes it true.

Negation swaps the quantifier and negates the inside:

$$
\lnot \forall x \, P(x) \equiv \exists x \, \lnot P(x)
\qquad\qquad
\lnot \exists x \, P(x) \equiv \forall x \, \lnot P(x)
$$

In Python, `all(...)` is $\forall$ and `any(...)` is $\exists$, and they obey the same rule: `not all(P(x) for x in xs)` equals `any(not P(x) for x in xs)`. A consequence worth remembering: a "for all" claim about an empty set is true (`all([])` is `True`). This is called being **vacuously true**.

The order of mixed quantifiers matters. "For every person there is a day that is their birthday" ($\forall p \, \exists d$) is true. "There is a day that is everyone's birthday" ($\exists d \, \forall p$) is false. The definition of big-O is a statement of this kind: $f(n) = O(g(n))$ means $\exists c > 0 \; \exists n_0 \; \forall n \ge n_0 : f(n) \le c \cdot g(n)$.

## Proof techniques

A proof is a chain of statements where each one follows from definitions, assumptions or earlier statements. There are a handful of standard shapes.

### Direct proof

Assume the hypothesis, unpack definitions, and compute until you reach the conclusion.

**Claim.** The sum of two odd integers is even.

**Proof.** Let the integers be $a = 2j + 1$ and $b = 2k + 1$ for integers $j, k$. Then

$$
a + b = (2j + 1) + (2k + 1) = 2(j + k + 1),
$$

which is 2 times an integer, so it is even. $\blacksquare$

### Proof by contrapositive

To prove $p \to q$, prove $\lnot q \to \lnot p$ instead. Use it when "not $q$" gives you something concrete to work with.

**Claim.** If $n^2$ is even then $n$ is even.

**Proof.** We prove the contrapositive: if $n$ is odd then $n^2$ is odd. Let $n = 2k + 1$. Then $n^2 = 4k^2 + 4k + 1 = 2(2k^2 + 2k) + 1$, which is odd. $\blacksquare$

### Proof by contradiction

Assume the claim is false and derive something impossible.

**Claim.** $\sqrt{2}$ is irrational.

**Proof.** Suppose $\sqrt{2} = a/b$ where $a, b$ are integers with no common factor. Squaring gives $a^2 = 2b^2$, so $a^2$ is even, so $a$ is even (by the previous claim). Write $a = 2c$. Then $4c^2 = 2b^2$, so $b^2 = 2c^2$, so $b$ is even too. Now $a$ and $b$ share the factor 2, contradicting the assumption. $\blacksquare$

Many algorithm correctness proofs are contradiction proofs in disguise: "suppose the greedy choice were not part of any optimal solution..." (see [Greedy algorithms and intervals](../dsa/greedy-and-intervals)).

### Proof by cases, and disproof by counterexample

If the possibilities split into a few cases, prove each one. Example: $n^2 + n$ is always even, because if $n$ is even the product $n(n+1)$ has an even factor $n$, and if $n$ is odd it has an even factor $n + 1$.

To **disprove** a "for all" claim you need exactly one counterexample. "Every prime is odd" is killed by 2. In interviews, hunting for a counterexample is the fastest way to test a greedy idea before you code it.

## Mathematical induction

Induction proves a statement $P(n)$ for every integer $n \ge n_0$. It has two parts:

1. **Base case.** Show $P(n_0)$ is true.
2. **Inductive step.** Assume $P(k)$ is true for an arbitrary $k \ge n_0$ (the **inductive hypothesis**) and show $P(k + 1)$ follows.

The picture is a row of dominoes: the first one falls, and each one knocks over the next.

### Worked example: the sum of the first $n$ integers

**Claim.** For all $n \ge 1$,

$$
1 + 2 + \cdots + n = \frac{n(n+1)}{2}.
$$

**Base case** ($n = 1$): the left side is 1 and the right side is $\frac{1 \cdot 2}{2} = 1$.

**Inductive step.** Assume $1 + 2 + \cdots + k = \frac{k(k+1)}{2}$. Then

$$
\begin{aligned}
1 + 2 + \cdots + k + (k+1)
  &= \frac{k(k+1)}{2} + (k+1) && \text{inductive hypothesis} \\
  &= \frac{k(k+1) + 2(k+1)}{2} \\
  &= \frac{(k+1)(k+2)}{2},
\end{aligned}
$$

which is the formula with $n = k + 1$. $\blacksquare$

This sum is the reason a pair of nested loops where the inner loop runs $1, 2, \ldots, n$ times costs $\Theta(n^2)$.

### Strong induction

Sometimes $P(k+1)$ depends on more than just $P(k)$. In **strong induction** the hypothesis is that $P(j)$ holds for **all** $n_0 \le j \le k$.

**Claim.** Every integer $n \ge 2$ can be written as a product of primes.

**Proof.** Base case: 2 is prime. Inductive step: assume every integer from 2 to $k$ is a product of primes and consider $k + 1$. If $k + 1$ is prime we are done. Otherwise $k + 1 = a \cdot b$ with $2 \le a, b \le k$. Both $a$ and $b$ are products of primes by the hypothesis, so their product is too. $\blacksquare$

Strong induction is the natural proof for divide-and-conquer algorithms, because a call on size $n$ relies on calls of size $n/2$, not $n - 1$.

### Induction and code

Recursion and induction are the same idea. To argue a recursive function is correct: show the base case returns the right answer, then assume the recursive calls are correct (the inductive hypothesis) and show the function combines them correctly.

For loops, the equivalent is a **loop invariant**: a statement that is true before the loop starts (base case), stays true after each iteration (inductive step), and gives you the result when the loop ends.

```python
def total(nums):
    s = 0
    # Invariant: before iteration i, s == sum(nums[:i]).
    for i, x in enumerate(nums):
        assert s == sum(nums[:i])
        s += x
    return s


assert total([3, 1, 4, 1, 5]) == 14
assert all(sum(range(1, n + 1)) == n * (n + 1) // 2 for n in range(1, 200))
```

The last line is not a proof (it checks 199 cases, not all of them) but it is a cheap way to catch a wrong formula before you try to prove it.

## Sets, functions and the pigeonhole principle

A **set** is an unordered collection of distinct elements. $x \in A$ means $x$ is an element of $A$. $\lvert A \rvert$ is the number of elements (the **cardinality**).

| Operation | Notation | Meaning | Python |
|---|---|---|---|
| Union | $A \cup B$ | in $A$ or $B$ | `A \| B` |
| Intersection | $A \cap B$ | in both | `A & B` |
| Difference | $A \setminus B$ | in $A$ but not $B$ | `A - B` |
| Complement | $\overline{A}$ | everything (in the universe) not in $A$ | `U - A` |
| Subset | $A \subseteq B$ | every element of $A$ is in $B$ | `A <= B` |
| Cartesian product | $A \times B$ | all ordered pairs $(a, b)$ | `itertools.product(A, B)` |
| Power set | $\mathcal{P}(A)$ | the set of all subsets of $A$ | see below |

Two sizes to memorize: $\lvert A \times B \rvert = \lvert A \rvert \cdot \lvert B \rvert$, and $\lvert \mathcal{P}(A) \rvert = 2^{\lvert A \rvert}$. The second holds because building a subset means making an independent in-or-out choice for each element. That is exactly why the "subsets" backtracking problem has $2^n$ answers, and why a bitmask of $n$ bits can represent any subset.

De Morgan's laws hold for sets too: $\overline{A \cup B} = \overline{A} \cap \overline{B}$ and $\overline{A \cap B} = \overline{A} \cup \overline{B}$.

### Inclusion-exclusion

If you add $\lvert A \rvert + \lvert B \rvert$ you count the overlap twice, so subtract it once:

$$
\lvert A \cup B \rvert = \lvert A \rvert + \lvert B \rvert - \lvert A \cap B \rvert
$$

<figure>
<svg viewBox="0 0 360 170" width="360" role="img" aria-label="Two overlapping circles A and B; the overlap is counted twice when the sizes are added">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <circle cx="135" cy="85" r="70"/>
    <circle cx="225" cy="85" r="70"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="14" text-anchor="middle">
    <text x="100" y="90">only A</text>
    <text x="260" y="90">only B</text>
    <text x="180" y="82">A ∩ B</text>
    <text x="180" y="100" font-size="12">counted twice</text>
  </g>
</svg>
<figcaption>Adding the two circle sizes counts the lens in the middle twice. Subtracting it once fixes the count.</figcaption>
</figure>

For three sets, subtract the pairwise overlaps and then add back the triple overlap, which was added three times and subtracted three times:

$$
\begin{aligned}
\lvert A \cup B \cup C \rvert = {} & \lvert A \rvert + \lvert B \rvert + \lvert C \rvert \\
 & - \lvert A \cap B \rvert - \lvert A \cap C \rvert - \lvert B \cap C \rvert \\
 & + \lvert A \cap B \cap C \rvert
\end{aligned}
$$

**Worked example.** How many integers from 1 to 100 are divisible by 2, 3 or 5? Count multiples: 50 of 2, 33 of 3, 20 of 5. Pairwise overlaps are multiples of 6, 10 and 15: 16, 10 and 6. The triple overlap is multiples of 30: 3. So the answer is $50 + 33 + 20 - 16 - 10 - 6 + 3 = 74$.

```python
from itertools import combinations

assert sum(1 for n in range(1, 101) if n % 2 == 0 or n % 3 == 0 or n % 5 == 0) == 74
assert 50 + 33 + 20 - 16 - 10 - 6 + 3 == 74


def power_set(items):
    return [set(c) for r in range(len(items) + 1) for c in combinations(items, r)]


assert len(power_set(["a", "b", "c"])) == 2 ** 3
```

### Functions

A function $f : A \to B$ assigns each element of $A$ exactly one element of $B$.

- **Injective** (one-to-one): different inputs give different outputs.
- **Surjective** (onto): every element of $B$ is hit by some input.
- **Bijective**: both. A bijection pairs the elements of $A$ and $B$ perfectly, so $\lvert A \rvert = \lvert B \rvert$.

Bijections are a counting tool: if you can pair the things you want to count with things you already know how to count, you are done. Subsets of an $n$-element set pair up with $n$-bit strings, so there are $2^n$ of them.

### The pigeonhole principle

If $n + 1$ items go into $n$ boxes, some box holds at least two items. More generally, if $N$ items go into $k$ boxes, some box holds at least $\lceil N / k \rceil$.

It sounds too obvious to be useful, and yet:

- A hash function mapping a larger key space into $m$ buckets **must** have collisions. No clever design avoids them.
- Among 13 people, two share a birth month.
- An array of $n + 1$ integers with values in $1..n$ must contain a duplicate (the setup for LeetCode 287, Find the Duplicate Number).
- No lossless compressor can shrink every input: there are $2^n$ inputs of length $n$ but only $2^n - 1$ strings that are shorter.

## Counting

Counting questions ask "how many ways?". Two rules generate almost everything.

- **Product rule.** If a task is a sequence of steps with $a$ choices for the first and $b$ choices for the second (whatever the first choice was), there are $a \cdot b$ ways in total.
- **Sum rule.** If a task can be done in one of two **non-overlapping** ways, with $a$ options for the first way and $b$ for the second, there are $a + b$ ways. If they overlap, use inclusion-exclusion.

### Permutations: order matters

The number of ways to arrange $n$ distinct items in a row is

$$
n! = n \cdot (n-1) \cdot (n-2) \cdots 2 \cdot 1,
$$

by the product rule: $n$ choices for the first position, $n - 1$ for the second, and so on. By convention $0! = 1$.

The number of ordered arrangements of $k$ items chosen from $n$ is

$$
P(n, k) = n \cdot (n-1) \cdots (n-k+1) = \frac{n!}{(n-k)!}.
$$

### Combinations: order does not matter

The number of ways to choose a **set** of $k$ items from $n$ is the binomial coefficient, read "$n$ choose $k$":

$$
\binom{n}{k} = \frac{n!}{k! \, (n-k)!}
$$

The reasoning: there are $P(n, k)$ ordered selections, and every unordered set of $k$ items was counted $k!$ times (once per ordering), so divide by $k!$.

**Worked example.** From 5 people, how many ways to pick a president and then a vice president? Order matters: $P(5, 2) = 5 \cdot 4 = 20$. How many ways to pick a 2-person committee? Order does not matter: $\binom{5}{2} = \frac{20}{2} = 10$.

Useful facts about binomial coefficients:

- **Symmetry.** $\binom{n}{k} = \binom{n}{n-k}$: choosing which $k$ to take is the same as choosing which $n - k$ to leave.
- **Pascal's rule.** $\binom{n}{k} = \binom{n-1}{k-1} + \binom{n-1}{k}$: a particular item is either in the chosen set (pick $k - 1$ more from the rest) or not (pick all $k$ from the rest). This recurrence is the dynamic program behind Pascal's triangle and "unique paths" on a grid.
- **Row sum.** $\sum_{k=0}^{n} \binom{n}{k} = 2^n$: both sides count all subsets of an $n$-element set.
- **Binomial theorem.** $(x + y)^n = \sum_{k=0}^{n} \binom{n}{k} x^{k} y^{n-k}$.
- **Pairs.** $\binom{n}{2} = \frac{n(n-1)}{2}$ is the number of pairs among $n$ items: the number of edges in a complete graph, of comparisons in a brute-force "check every pair" loop, and of handshakes in a room.

### With repetition: the four cases

Choosing $k$ things from $n$ kinds splits into four cases depending on whether order matters and whether repeats are allowed.

| | Order matters | Order does not matter |
|---|---|---|
| **No repetition** | $\dfrac{n!}{(n-k)!}$ | $\dbinom{n}{k}$ |
| **Repetition allowed** | $n^k$ | $\dbinom{n+k-1}{k}$ |

The bottom-right entry is the **stars and bars** formula. Picture $k$ identical stars (the items you pick) split into $n$ groups (the kinds) by $n - 1$ bars. Every arrangement of the $k$ stars and $n - 1$ bars in a row is one selection, and there are $\binom{n+k-1}{k}$ ways to decide which positions hold stars. For example, buying 3 donuts from 4 flavors: `**|*||` means two of flavor 1, one of flavor 2, none of flavors 3 and 4, and there are $\binom{6}{3} = 20$ possibilities. The same formula counts non-negative integer solutions of $x_1 + x_2 + \cdots + x_n = k$.

**Arrangements with identical items.** The letters of `BANANA` can be arranged in $\frac{6!}{3! \, 2! \, 1!} = 60$ distinct ways: $6!$ orderings, divided by the orderings of the three identical A's and the two identical N's.

Python's standard library has all four cases, which makes it easy to check a formula by brute force on a small input:

```python
import math
from itertools import (
    combinations,
    combinations_with_replacement,
    permutations,
    product,
)

n, k = 5, 2
people = range(n)
assert len(list(permutations(people, k))) == math.perm(n, k) == 20
assert len(list(combinations(people, k))) == math.comb(n, k) == 10
assert len(list(product(people, repeat=k))) == n ** k == 25
assert len(list(combinations_with_replacement(people, k))) == math.comb(n + k - 1, k) == 15

# Stars and bars: 3 donuts from 4 flavors.
assert len(list(combinations_with_replacement(range(4), 3))) == math.comb(6, 3) == 20

# Distinct arrangements of BANANA.
assert len(set(permutations("BANANA"))) == 60
assert math.factorial(6) // (math.factorial(3) * math.factorial(2)) == 60

# Pascal's rule and the row sum.
assert all(
    math.comb(m, j) == math.comb(m - 1, j - 1) + math.comb(m - 1, j)
    for m in range(2, 12)
    for j in range(1, m)
)
assert sum(math.comb(10, j) for j in range(11)) == 2 ** 10
```

### A method for counting problems

1. Decide what one outcome looks like. Write down one concrete example.
2. Ask: does order matter? Are repeats allowed?
3. Break the outcome into independent steps (product rule) or disjoint cases (sum rule).
4. If "at least one" appears, count the complement instead: total minus "none".
5. Sanity-check with a tiny case you can list by hand.

**Example.** How many 4-character strings over the 26 lowercase letters contain at least one vowel? Total strings: $26^4$. Strings with no vowel: $21^4$. Answer: $26^4 - 21^4 = 456976 - 194481 = 262495$.

## Sums, logarithms and growth

A few sums cover nearly every loop you will analyze.

| Sum | Closed form | Growth |
|---|---|---|
| $1 + 2 + \cdots + n$ | $\dfrac{n(n+1)}{2}$ | $\Theta(n^2)$ |
| $1^2 + 2^2 + \cdots + n^2$ | $\dfrac{n(n+1)(2n+1)}{6}$ | $\Theta(n^3)$ |
| $1 + r + r^2 + \cdots + r^{n}$, $r \ne 1$ | $\dfrac{r^{n+1} - 1}{r - 1}$ | $\Theta(r^n)$ if $r > 1$ |
| $1 + 2 + 4 + \cdots + 2^{k}$ | $2^{k+1} - 1$ | dominated by the last term |
| $1 + \frac12 + \frac14 + \cdots$ | approaches $2$ | $\Theta(1)$ |
| $1 + \frac12 + \frac13 + \cdots + \frac1n$ | about $\ln n + 0.577$ | $\Theta(\log n)$ |

The geometric sums explain two facts that seem surprising at first. A dynamic array that doubles when full does $1 + 2 + 4 + \cdots + n \approx 2n$ total copying work for $n$ appends, so each append is $O(1)$ amortized. And a complete binary tree with $n$ leaves has only $n - 1$ internal nodes, because $1 + 2 + 4 + \cdots + \frac{n}{2} = n - 1$.

The last row is the **harmonic series**. It appears in the average-case analysis of quicksort, in the coupon collector problem in the [probability chapter](./probability), and in the cost of the sieve of Eratosthenes.

**Logarithms.** $\log_b n$ is the number of times you must divide $n$ by $b$ to get down to 1, which is why halving algorithms take $\log_2 n$ steps. The rules:

$$
\begin{aligned}
\log(xy) &= \log x + \log y \\
\log(x^k) &= k \log x \\
\log_b x &= \frac{\log_c x}{\log_c b}
\end{aligned}
$$

The last rule (change of base) says logs in different bases differ by a constant factor, which is why big-O never mentions the base.

## Recurrences

A **recurrence** defines a sequence in terms of earlier values. The running time of a recursive function is naturally a recurrence: the time for size $n$ is the time for the recursive calls plus the work done outside them.

### Method 1: unroll it

Take $T(n) = T(n-1) + n$ with $T(0) = 0$ (for example, a recursion that does linear work and then recurses on one fewer element). Substitute repeatedly:

$$
\begin{aligned}
T(n) &= T(n-1) + n \\
     &= T(n-2) + (n-1) + n \\
     &= T(n-3) + (n-2) + (n-1) + n \\
     &\;\;\vdots \\
     &= 0 + 1 + 2 + \cdots + n = \frac{n(n+1)}{2}
\end{aligned}
$$

So $T(n) = \Theta(n^2)$. To be rigorous you would then prove the closed form by induction, but unrolling is how you find it.

Binary search is $T(n) = T(n/2) + 1$. Unrolling adds 1 for each halving, and there are $\log_2 n$ halvings, so $T(n) = \Theta(\log n)$.

### Method 2: draw the recursion tree

Merge sort is $T(n) = 2T(n/2) + n$: two half-size calls plus a linear merge. Draw the calls as a tree and add up the non-recursive work on each level.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 520 220" width="520" role="img" aria-label="Recursion tree for T(n) = 2T(n/2) + n. Every level does n total work and there are log n levels.">
  <g fill="none" stroke="currentColor" stroke-width="1.2">
    <path d="M180 38 L100 78 M180 38 L260 78"/>
    <path d="M100 98 L60 138 M100 98 L140 138 M260 98 L220 138 M260 98 L300 138"/>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="14" text-anchor="middle">
    <text x="180" y="32">n</text>
    <text x="100" y="94">n/2</text>
    <text x="260" y="94">n/2</text>
    <text x="60" y="154">n/4</text>
    <text x="140" y="154">n/4</text>
    <text x="220" y="154">n/4</text>
    <text x="300" y="154">n/4</text>
    <text x="180" y="184">...</text>
    <text x="180" y="208">1  1  1  ...  1  1</text>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="start">
    <text x="360" y="32">level work: n</text>
    <text x="360" y="94">2 × n/2 = n</text>
    <text x="360" y="154">4 × n/4 = n</text>
    <text x="360" y="208">n × 1 = n</text>
  </g>
</svg>
</div>
<figcaption>Each level of the merge sort recursion tree does $n$ total work. The problem size halves each level, so there are about $\log_2 n$ levels and the total is $n \log_2 n$.</figcaption>
</figure>

### Method 3: the master theorem

For recurrences of the form

$$
T(n) = a \, T\!\left(\frac{n}{b}\right) + \Theta(n^d)
\qquad a \ge 1, \; b > 1, \; d \ge 0,
$$

compare $d$ with the **critical exponent** $\log_b a$:

| Case | Condition | Result | Intuition |
|---|---|---|---|
| 1 | $d > \log_b a$ | $\Theta(n^d)$ | the root's work dominates |
| 2 | $d = \log_b a$ | $\Theta(n^d \log n)$ | every level does equal work |
| 3 | $d < \log_b a$ | $\Theta(n^{\log_b a})$ | the leaves dominate |

| Algorithm | Recurrence | $\log_b a$ vs $d$ | Result |
|---|---|---|---|
| Binary search | $T(n) = T(n/2) + 1$ | $0 = 0$ | $\Theta(\log n)$ |
| Merge sort | $T(n) = 2T(n/2) + n$ | $1 = 1$ | $\Theta(n \log n)$ |
| Tree traversal | $T(n) = 2T(n/2) + 1$ | $1 > 0$ | $\Theta(n)$ |
| Karatsuba multiplication | $T(n) = 3T(n/2) + n$ | $1.58 > 1$ | $\Theta(n^{1.58})$ |
| Quickselect (average split) | $T(n) = T(n/2) + n$ | $0 < 1$ | $\Theta(n)$ |

The master theorem does not apply to recurrences such as $T(n) = T(n-1) + T(n-2) + 1$, where the subproblems shrink by subtraction rather than division. Those are usually exponential.

The [fast Fourier transform](./fourier-analysis#the-running-time) has the same recurrence as merge sort.

### Linear recurrences: Fibonacci

The Fibonacci numbers satisfy $F_n = F_{n-1} + F_{n-2}$ with $F_0 = 0$, $F_1 = 1$. To solve a recurrence of this kind, guess $F_n = r^n$. Substituting and dividing by $r^{n-2}$ gives the **characteristic equation** $r^2 = r + 1$, with roots

$$
\varphi = \frac{1 + \sqrt{5}}{2} \approx 1.618
\qquad\text{and}\qquad
\psi = \frac{1 - \sqrt{5}}{2} \approx -0.618.
$$

Fitting the two starting values gives the closed form

$$
F_n = \frac{\varphi^n - \psi^n}{\sqrt{5}}.
$$

Since $\lvert \psi \rvert < 1$, the second term vanishes and $F_n$ grows like $\varphi^n$. That is the precise reason the naive recursive Fibonacci function takes exponential time (its call count satisfies the same recurrence), and why memoization, which computes each of the $n$ values once, turns it into $O(n)$.

```python
import math


def merge_sort_work(n):
    """T(n) = 2 T(n/2) + n with T(1) = 0, for n a power of two."""
    return 0 if n == 1 else 2 * merge_sort_work(n // 2) + n


for exp in range(1, 12):
    n = 2 ** exp
    assert merge_sort_work(n) == n * exp          # exactly n log2 n


def fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


phi = (1 + math.sqrt(5)) / 2
psi = (1 - math.sqrt(5)) / 2
assert all(fib(n) == round((phi ** n - psi ** n) / math.sqrt(5)) for n in range(40))
```

## Modular arithmetic in one page

$a \bmod m$ is the remainder when $a$ is divided by $m$. Two integers are **congruent** modulo $m$, written $a \equiv b \pmod{m}$, when $m$ divides $a - b$. The key property is that you can reduce at any time without changing the final remainder:

$$
\begin{aligned}
(a + b) \bmod m &= \big((a \bmod m) + (b \bmod m)\big) \bmod m \\
(a \cdot b) \bmod m &= \big((a \bmod m) \cdot (b \bmod m)\big) \bmod m
\end{aligned}
$$

This is why problems that say "return the answer modulo $10^9 + 7$" let you reduce after every addition and multiplication, and it is the basis of hash functions and rolling hashes (worked out, with collision bounds, in [String algorithms](../dsa/string-algorithms#rabin-karp-and-rolling-hashes)). Division does not work this way; it needs a modular inverse.

The **greatest common divisor** is computed by Euclid's algorithm, which rests on the fact that $\gcd(a, b) = \gcd(b, a \bmod b)$:

```python
def gcd(a, b):
    while b:
        a, b = b, a % b
    return a


assert gcd(48, 18) == 6          # (48, 18) -> (18, 12) -> (12, 6) -> (6, 0)
assert gcd(17, 5) == 1
assert (123456789 * 987654321) % 1_000_000_007 == ((123456789 % 1_000_000_007) * (987654321 % 1_000_000_007)) % 1_000_000_007
assert pow(3, 200, 13) == (3 ** 200) % 13    # three-argument pow: fast modular exponentiation
assert -7 % 3 == 2                           # Python's % takes the sign of the divisor
```

Inverses, Fermat, Euler, the Chinese remainder theorem and the cryptography built on them are in [Number theory and cryptography](./number-theory-and-cryptography).

## Common traps

- **Confusing an implication with its converse.** "If it is sorted then binary search works" does not say "if binary search works then it is sorted". Only the contrapositive is equivalent.
- **Thinking $p \to q$ is false when $p$ is false.** It is true. A promise about what happens when it rains is not broken on a dry day.
- **Negating "for all" as "for none".** The negation of "all tests pass" is "at least one test fails", not "all tests fail".
- **Treating examples as a proof.** Checking $n = 1, \ldots, 100$ supports a "for all" claim but does not prove it. A single counterexample does disprove it.
- **Assuming what you are proving.** In an inductive step you may assume $P(k)$. You may not assume $P(k+1)$, and you may not skip the base case. (With no base case you can "prove" false statements such as $n = n + 1$ for all $n$.)
- **Mixing up permutations and combinations.** Ask whether swapping two chosen items gives a different outcome. If yes, order matters.
- **Adding counts for overlapping cases.** The sum rule needs disjoint cases. Otherwise subtract the overlap.
- **Applying the master theorem to subtractive recurrences** such as $T(n) = 2T(n-1) + 1$ (which is $\Theta(2^n)$).
- **Assuming % behaves the same in every language.** In Python, `-7 % 3` is `2`. In C, Java and JavaScript it is `-1`.

## Explain it simply

Discrete math is the math of things you can count one at a time: yes-or-no statements, steps, items, choices. It gives you three everyday tools.

**Logic** is being exact about what a sentence claims. "If it rains, the game is cancelled" promises nothing about sunny days, and the only way to break the promise is rain with the game still on.

**Counting** is working out how many possibilities there are without listing them. If an outfit is one of 3 shirts and one of 4 pants, there are 12 outfits, because every shirt pairs with every pant. Most counting is that idea used carefully: multiply independent choices, and divide when you have counted the same thing several times.

**Induction** is how you prove something for infinitely many cases with a finite argument. **The analogy:** a line of dominoes. If you show that the first domino falls, and that any falling domino knocks over the next, then every domino falls, even though you never checked them one by one. A recursive function is the same picture run in reverse: it trusts the smaller case to be right and builds on it, all the way down to a base case that is obviously right.

**Recurrences** describe the cost of a process in terms of smaller versions of itself. Cutting a phone book in half repeatedly reaches one page in about 10 cuts for 1,000 pages and 20 cuts for 1,000,000. That is why halving is so powerful, and a recurrence is the equation that says so.

## Practice questions

1. Write the contrapositive, converse and negation of "if the array is sorted, then the algorithm returns the right answer".
2. Negate: "for every input there exists a test that catches the bug".
3. Prove by induction that $1 + 2 + 4 + \cdots + 2^n = 2^{n+1} - 1$ for all $n \ge 0$.
4. How many subsets does a set of 10 elements have? How many of them have exactly 3 elements?
5. A password is 6 characters, each a lowercase letter or a digit. How many passwords contain at least one digit?
6. How many distinct arrangements of the letters in `LEVEL` are there?
7. How many shortest paths go from the top-left to the bottom-right corner of a grid that is 3 moves wide and 2 moves tall, moving only right or down?
8. How many integers from 1 to 1000 are divisible by 3 or 7?
9. Solve $T(n) = T(n/2) + n$ and $T(n) = 4T(n/2) + n$.
10. Why can no hash function from 64-bit keys to 32-bit hashes be collision-free?

::: details Answers
1. Contrapositive: "if the algorithm returns a wrong answer, then the array is not sorted" (equivalent to the original). Converse: "if the algorithm returns the right answer, then the array is sorted" (not equivalent). Negation: "the array is sorted **and** the algorithm returns a wrong answer". The negation of $p \to q$ is $p \land \lnot q$, not another implication.
2. "There exists an input such that every test fails to catch the bug." Swap each quantifier and negate the inner statement.
3. Base case $n = 0$: the left side is $1$ and the right side is $2^1 - 1 = 1$. Inductive step: assume $1 + 2 + \cdots + 2^k = 2^{k+1} - 1$. Adding $2^{k+1}$ to both sides gives $2^{k+1} - 1 + 2^{k+1} = 2 \cdot 2^{k+1} - 1 = 2^{k+2} - 1$, which is the formula for $n = k + 1$.
4. $2^{10} = 1024$ subsets, and $\binom{10}{3} = \frac{10 \cdot 9 \cdot 8}{3 \cdot 2 \cdot 1} = 120$ of them have exactly 3 elements.
5. Total minus none: $36^6 - 26^6 = 2176782336 - 308915776 = 1867866560$.
6. Five letters with two L's and two E's: $\frac{5!}{2! \, 2!} = \frac{120}{4} = 30$.
7. Every shortest path is a sequence of 3 rights and 2 downs in some order. Choose which 2 of the 5 moves are downs: $\binom{5}{2} = 10$.
8. Multiples of 3: 333. Multiples of 7: 142. Multiples of 21: 47. By inclusion-exclusion, $333 + 142 - 47 = 428$.
9. For $T(n) = T(n/2) + n$: $a = 1$, $b = 2$, $d = 1$, and $\log_2 1 = 0 < 1$, so case 1 gives $\Theta(n)$ (unrolling also works: $n + n/2 + n/4 + \cdots \le 2n$). For $T(n) = 4T(n/2) + n$: $\log_2 4 = 2 > 1$, so case 3 gives $\Theta(n^2)$.
10. Pigeonhole: there are $2^{64}$ keys and only $2^{32}$ hash values, so some hash value is shared by at least $2^{64} / 2^{32} = 2^{32}$ keys.
:::

```python
def test_practice_answers():
    """Checks for the numeric answers above."""
    assert math.comb(10, 3) == 120
    assert 36 ** 6 - 26 ** 6 == 1867866560
    assert len(set(permutations("LEVEL"))) == 30
    assert math.comb(5, 2) == 10
    assert sum(1 for n in range(1, 1001) if n % 3 == 0 or n % 7 == 0) == 428
    assert 26 ** 4 - 21 ** 4 == 262495
```

## Further reading

- [Lehman, Leighton and Meyer, *Mathematics for Computer Science*](https://ocw.mit.edu/courses/6-042j-mathematics-for-computer-science-spring-2015/resources/mit6_042js15_textbook/) (MIT OpenCourseWare 6.042J, free textbook): proofs, induction, counting and recurrences in depth.
- [MIT OpenCourseWare 6.042J, Mathematics for Computer Science](https://ocw.mit.edu/courses/6-042j-mathematics-for-computer-science-spring-2015/): lectures and problem sets.
- [Oscar Levin, *Discrete Mathematics: An Open Introduction*](https://discrete.openmathbooks.org/dmoi4.html): a free, gentler textbook covering logic, counting, sequences and graph theory.
- [Python documentation: `itertools`](https://docs.python.org/3/library/itertools.html) and [`math.comb`, `math.perm`](https://docs.python.org/3/library/math.html): the counting tools used in the checks above.
