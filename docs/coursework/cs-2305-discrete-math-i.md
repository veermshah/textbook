---
title: "CS 2305 Discrete Mathematics for Computing I (UT Dallas): exam review"
description: "UT Dallas CS 2305 exam review: logic, proofs, sets and functions, number theory, induction, counting, relations, graphs and trees, with a practice exam."
seoTitle: "CS 2305 Discrete Math I (UT Dallas): exam review"
---

# CS 2305 Discrete Mathematics for Computing I (UT Dallas): exam review

## Where this fits

CS 2305 *Discrete Mathematics for Computing I* (cross-listed as MATH 2305 and CE 2305) is the first proof-based math course in the UT Dallas computer science degree. The catalog description lists counting principles, Boolean operations, logic and proof methods, recurrence relations, sets, relations and functions, elementary graph theory and elementary number theory. Public syllabi use Rosen's *Discrete Mathematics and Its Applications* (8th edition) and walk through its chapters on foundations (logic and proofs), basic structures (sets, functions, sums), algorithms and growth, number theory, induction, counting, relations, graphs and trees. Exams are usually closed-book with a one-page note sheet, so the formulas below are the ones worth writing on it.

This page is a finals-week review. Each section condenses one topic and links to the chapter that teaches it properly. The course feeds directly into [CS 3305](./cs-3305-discrete-math-ii) (advanced counting, recurrences, posets, number theory and algebra), [CS 3341](./cs-3341-probability-and-statistics) (probability builds on counting) and [CS 3345](./cs-3345-data-structures) (proofs about running time).

| Course topic | Where it is taught in depth |
|---|---|
| Propositional and predicate logic, proof methods | [Discrete math and proofs](../math/discrete-math) |
| Induction and strong induction | [Discrete math and proofs](../math/discrete-math), [Recursion and the call stack](../dsa/recursion) |
| Sets, functions, inclusion-exclusion, pigeonhole | [Discrete math and proofs](../math/discrete-math) |
| Counting: permutations, combinations, the binomial theorem | [Discrete math and proofs](../math/discrete-math); [Probability](../math/probability) uses it |
| Growth of functions and Big-O | [Big-O and complexity analysis](../dsa/big-o) |
| Divisibility, modular arithmetic, gcd | [Discrete math and proofs](../math/discrete-math); Euclid and inverses on this page |
| Recurrence relations | [Discrete math and proofs](../math/discrete-math), [CS 3305 review](./cs-3305-discrete-math-ii) |
| Relations, equivalence relations, partial orders | This page |
| Graphs and trees | [Graphs: BFS, DFS and grids](../dsa/graph-traversal), [Trees and binary search trees](../dsa/trees); Euler and Hamilton paths on this page |
| Boolean operations | [Computer architecture and digital logic](../systems-and-theory/computer-architecture-and-digital-logic), [Bit manipulation](../dsa/bit-manipulation) |

## Logic

### Connectives and the implication

| $p$, $q$ | $p \land q$ | $p \lor q$ | $p \to q$ |
|---|---|---|---|
| T, T | T | T | T |
| T, F | F | T | F |
| F, T | F | T | T |
| F, F | F | F | T |

$p \to q$ is false only when $p$ is true and $q$ is false. Exclusive or $p \oplus q$ is true when exactly one is true; the biconditional $p \leftrightarrow q$ is true when they agree. A compound proposition with $n$ variables has a truth table with $2^n$ rows.

From $p \to q$ come three relatives. The **contrapositive** $\neg q \to \neg p$ is equivalent to it. The **converse** $q \to p$ and the **inverse** $\neg p \to \neg q$ are equivalent to each other but not to the original. "Only if" points forward: "$p$ only if $q$" is $p \to q$. "$q$ is necessary for $p$" is also $p \to q$; "$p$ is sufficient for $q$" is the same statement again.

### Equivalences worth memorizing

- $p \to q \equiv \neg p \lor q$ (the one that unlocks most algebraic proofs)
- De Morgan: $\neg(p \land q) \equiv \neg p \lor \neg q$ and $\neg(p \lor q) \equiv \neg p \land \neg q$
- Distributive: $p \lor (q \land r) \equiv (p \lor q) \land (p \lor r)$, and the same with $\land$ and $\lor$ swapped
- Absorption: $p \lor (p \land q) \equiv p$; double negation; $p \lor \neg p \equiv \mathbf{T}$
- $p \leftrightarrow q \equiv (p \to q) \land (q \to p)$

**Worked example.** Show $(p \to q) \land (p \to r) \equiv p \to (q \land r)$. Rewrite each implication: $(\neg p \lor q) \land (\neg p \lor r)$. By the distributive law this is $\neg p \lor (q \land r)$, which is $p \to (q \land r)$.

### Quantifiers

$\forall x\, P(x)$ is true when $P$ holds for every element of the domain; $\exists x\, P(x)$ when it holds for at least one. Negation flips the quantifier and pushes inward: $\neg \forall x\, P(x) \equiv \exists x\, \neg P(x)$. To negate a nested statement, flip every quantifier left to right and negate the inside: $\neg \forall x\, \exists y\, (P(x, y) \to Q(y))$ is $\exists x\, \forall y\, (P(x, y) \land \neg Q(y))$, using $\neg(p \to q) \equiv p \land \neg q$.

Order matters when quantifiers differ. Over the integers, $\forall x\, \exists y\, (x + y = 0)$ is true (choose $y = -x$, which depends on $x$), while $\exists y\, \forall x\, (x + y = 0)$ is false (no single $y$ works for every $x$).

### Rules of inference

| Rule | From | Conclude |
|---|---|---|
| Modus ponens | $p$, $p \to q$ | $q$ |
| Modus tollens | $\neg q$, $p \to q$ | $\neg p$ |
| Hypothetical syllogism | $p \to q$, $q \to r$ | $p \to r$ |
| Disjunctive syllogism | $p \lor q$, $\neg p$ | $q$ |
| Resolution | $p \lor q$, $\neg p \lor r$ | $q \lor r$ |
| Universal instantiation | $\forall x\, P(x)$ | $P(c)$ for any $c$ |
| Existential generalization | $P(c)$ for some $c$ | $\exists x\, P(x)$ |

Two **fallacies** are the usual exam traps: *affirming the conclusion* ($q$ and $p \to q$, so $p$) and *denying the hypothesis* ($\neg p$ and $p \to q$, so $\neg q$). Both are invalid because the truth table has a row where the premises hold and the conclusion fails.

## Proof methods

The [Discrete math and proofs](../math/discrete-math) chapter teaches each method with examples. A quick decision guide:

- **Direct**: assume $p$, derive $q$. Use it when the hypothesis gives you something to compute with ("$n$ is odd" means $n = 2k + 1$).
- **Contrapositive**: assume $\neg q$, derive $\neg p$. Use it when the conclusion is the easier thing to write down. To show "if $n^2$ is even then $n$ is even", assume $n$ is odd, $n = 2k + 1$, then $n^2 = 2(2k^2 + 2k) + 1$ is odd.
- **Contradiction**: assume the statement is false and derive something impossible. The standard examples are $\sqrt{2}$ irrational and infinitely many primes.
- **Cases**: split the domain (even and odd, positive and negative) and prove each case.
- **Existence**: constructive (exhibit one) or nonconstructive (show one must exist).
- **Disproof**: one counterexample defeats a universal claim.

An **if and only if** needs both directions. Write two separate proofs and label them.

## Sets and functions

The power set $\mathcal{P}(A)$ of a set with $n$ elements has $2^n$ elements, and $\lvert A \times B \rvert = \lvert A \rvert \cdot \lvert B \rvert$. Set identities mirror the logic equivalences ($\overline{A \cup B} = \overline{A} \cap \overline{B}$ is De Morgan). Prove an identity either by a **membership table** (the set version of a truth table) or by showing each side is a subset of the other: take an arbitrary $x$ in the left side and show it lies in the right side, then the reverse.

A function $f: A \to B$ is

- **one-to-one (injective)** if $f(a) = f(b)$ implies $a = b$;
- **onto (surjective)** if every $b \in B$ equals $f(a)$ for some $a$;
- a **bijection** if both, and then it has an inverse $f^{-1}$.

To prove injective, assume $f(a) = f(b)$ and solve for $a = b$. To disprove it, find two inputs with the same output. To prove onto, take an arbitrary $b$ and solve for an $a$, checking that $a$ is in the domain. The domain matters: $f(x) = 2x + 1$ is a bijection from $\mathbb{R}$ to $\mathbb{R}$ but from $\mathbb{Z}$ to $\mathbb{Z}$ it is injective and not onto, since even numbers are never hit.

Useful facts: $\lfloor -2.5 \rfloor = -3$ and $\lceil -2.5 \rceil = -2$. The geometric sum is $\sum_{k=0}^{n} a r^k = a\frac{r^{n+1} - 1}{r - 1}$ for $r \ne 1$, and $\sum_{k=1}^{n} k = n(n+1)/2$.

**Cardinality.** Two sets have the same cardinality when there is a bijection between them. A set is **countable** if it is finite or has the same cardinality as $\mathbb{Z}^+$. The integers and the rationals are countable; the reals are not (Cantor's diagonal argument: any list of reals in $(0, 1)$ misses the number whose $i$-th digit differs from the $i$-th digit of the $i$-th entry).

## Number theory

**Division algorithm.** For integers $a$ and $d > 0$ there are unique $q$ and $r$ with $a = dq + r$ and $0 \le r < d$. The remainder is never negative: $-17 = 5 \cdot (-4) + 3$, so $-17 \text{ div } 5 = -4$ and $-17 \bmod 5 = 3$.

**Congruence.** $a \equiv b \pmod m$ means $m \mid (a - b)$. Congruences can be added and multiplied: if $a \equiv b$ and $c \equiv d$ then $a + c \equiv b + d$ and $ac \equiv bd \pmod m$. Division is not allowed in general; it is replaced by multiplying by an inverse.

**Primes and gcd.** Every integer greater than 1 factors uniquely into primes. To test whether $n$ is prime, it is enough to try primes up to $\sqrt{n}$. $\gcd(a, b) \cdot \operatorname{lcm}(a, b) = ab$.

**The Euclidean algorithm** uses $\gcd(a, b) = \gcd(b, a \bmod b)$:

$$
\begin{aligned}
252 &= 1 \cdot 198 + 54 \\
198 &= 3 \cdot 54 + 36 \\
54 &= 1 \cdot 36 + 18 \\
36 &= 2 \cdot 18 + 0
\end{aligned}
$$

so $\gcd(252, 198) = 18$. **Bezout's theorem** says $\gcd(a, b) = sa + tb$ for some integers $s, t$. Find them by substituting back up the table: $18 = 54 - 36 = 54 - (198 - 3 \cdot 54) = 4 \cdot 54 - 198 = 4(252 - 198) - 198 = 4 \cdot 252 - 5 \cdot 198$.

**Inverses.** If $\gcd(a, m) = 1$, then $a$ has an inverse $\bar{a}$ modulo $m$, and Bezout's $s$ is one: $sa + tm = 1$ gives $sa \equiv 1 \pmod m$. To solve $ax \equiv b \pmod m$, multiply both sides by $\bar{a}$.

```python
def egcd_2305(a, b):
    """Returns (g, s, t) with g = gcd(a, b) = s*a + t*b. O(log min(a, b)) steps."""
    if b == 0:
        return a, 1, 0
    g, s, t = egcd_2305(b, a % b)
    return g, t, s - (a // b) * t


def inverse_mod_2305(a, m):
    g, s, _ = egcd_2305(a % m, m)
    if g != 1:
        raise ValueError("no inverse: gcd is not 1")
    return s % m


assert egcd_2305(252, 198) == (18, 4, -5)
assert inverse_mod_2305(7, 26) == 15 and (7 * 15) % 26 == 1
assert divmod(-17, 5) == (-4, 3)          # Python's // and % match the math definition
```

## Induction

To prove $P(n)$ for all $n \ge b$:

1. **Basis**: show $P(b)$.
2. **Inductive step**: assume $P(k)$ for an arbitrary $k \ge b$ (the inductive hypothesis) and show $P(k+1)$. Say exactly where the hypothesis is used.

**Worked example.** Claim: $2^n > n^2$ for all $n \ge 5$. Basis: $2^5 = 32 > 25$. Step: assume $2^k > k^2$ with $k \ge 5$. Then $2^{k+1} = 2 \cdot 2^k > 2k^2$. It remains to show $2k^2 \ge (k+1)^2$, which is $k^2 \ge 2k + 1$, true for $k \ge 3$. So $2^{k+1} > (k+1)^2$.

**Strong induction** assumes $P(b), \dots, P(k)$ all hold and proves $P(k+1)$. It needs as many basis cases as the step reaches back. Postage example: every amount of at least 12 cents can be made from 4-cent and 5-cent stamps. Basis: $12 = 4+4+4$, $13 = 4+4+5$, $14 = 4+5+5$, $15 = 5+5+5$. Step: for $k \ge 15$, make $k - 3$ (at least 12, so covered by the hypothesis) and add one 4-cent stamp.

**Recursive definitions and structural induction.** A set defined by a basis and recursive rules (for example, well-formed parenthesis strings, or full binary trees) is proved about by structural induction: show the property for the basis elements, then show each rule preserves it.

## Counting

The [Discrete math and proofs](../math/discrete-math) chapter derives these; here is the sheet.

| Situation | Count |
|---|---|
| $k$ independent choices with $n_1, \dots, n_k$ options (product rule) | $n_1 n_2 \cdots n_k$ |
| Ordered selection of $r$ from $n$, no repeats | $P(n, r) = \dfrac{n!}{(n-r)!}$ |
| Unordered selection of $r$ from $n$, no repeats | $\dbinom{n}{r} = \dfrac{n!}{r!(n-r)!}$ |
| Ordered, repeats allowed | $n^r$ |
| Unordered, repeats allowed (stars and bars) | $\dbinom{n + r - 1}{r}$ |
| Arrangements of a word with repeated letters | $\dfrac{n!}{n_1! \, n_2! \cdots n_k!}$ |

- **Sum rule**: if a task can be done one way from a set of $n_1$ or one from a disjoint set of $n_2$, there are $n_1 + n_2$ ways. **Subtraction rule** (two-set inclusion-exclusion): $\lvert A \cup B \rvert = \lvert A \rvert + \lvert B \rvert - \lvert A \cap B \rvert$.
- **"At least one"** is usually easiest as total minus none.
- **Pigeonhole**: $N$ objects in $k$ boxes put at least $\lceil N/k \rceil$ in some box.
- **Binomial theorem**: $(x + y)^n = \sum_{j=0}^{n} \binom{n}{j} x^{n-j} y^j$. **Pascal's identity**: $\binom{n+1}{k} = \binom{n}{k-1} + \binom{n}{k}$. Setting $x = y = 1$ gives $\sum_j \binom{n}{j} = 2^n$.

**Worked example.** The number of nonnegative integer solutions of $x_1 + x_2 + x_3 + x_4 = 10$ is the number of ways to place 3 bars among 10 stars: $\binom{13}{3} = 286$. With the extra condition $x_1 \ge 2$, give $x_1$ its 2 first and count solutions of a sum of 8: $\binom{11}{3} = 165$.

## Relations

A relation $R$ on a set $A$ is a subset of $A \times A$. Its properties:

| Property | Definition | In the 0-1 matrix |
|---|---|---|
| Reflexive | $(a, a) \in R$ for every $a$ | all 1s on the diagonal |
| Symmetric | $(a, b) \in R$ implies $(b, a) \in R$ | matrix equals its transpose |
| Antisymmetric | $(a, b)$ and $(b, a)$ in $R$ imply $a = b$ | no 1s mirrored across the diagonal |
| Transitive | $(a, b)$ and $(b, c)$ in $R$ imply $(a, c) \in R$ | $M \odot M \le M$ (Boolean product) |

Symmetric and antisymmetric are not opposites: the equality relation is both, and some relations are neither.

An **equivalence relation** is reflexive, symmetric and transitive. It splits $A$ into disjoint **equivalence classes**, a partition. Congruence modulo $m$ is the standard example, with the $m$ classes $[0], [1], \dots, [m-1]$.

A **partial order** is reflexive, antisymmetric and transitive; $(A, \preceq)$ is a poset. Draw it as a **Hasse diagram**: put larger elements higher, and draw only the edges that are not implied by transitivity, with no self-loops.

<figure>
<svg viewBox="0 0 300 230" width="300" role="img" aria-label="Hasse diagram of the divisors of 12 under divisibility. 1 is at the bottom. 2 and 3 are above it. 4 is above 2, and 6 is above both 2 and 3. 12 is at the top, above 4 and 6.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M150 196 L95 146 M150 196 L205 146 M95 124 L95 74 M95 124 L205 74 M205 124 L205 74 M95 52 L150 30 M205 52 L150 30"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="15" text-anchor="middle">
    <text x="150" y="214">1</text>
    <text x="95" y="140">2</text><text x="205" y="140">3</text>
    <text x="95" y="68">4</text><text x="205" y="68">6</text>
    <text x="150" y="24">12</text>
  </g>
</svg>
<figcaption>The divisors of 12 ordered by divisibility. 2 and 3 are incomparable (neither divides the other), so this is a partial order, not a total one. 1 is the least element and 12 the greatest.</figcaption>
</figure>

## Graphs and trees

**Vocabulary.** A simple graph has no loops or repeated edges. The degree of a vertex counts its edges. The **handshake theorem**: $\sum_v \deg(v) = 2\lvert E \rvert$, so every graph has an even number of odd-degree vertices. Special graphs: $K_n$ (complete, $n(n-1)/2$ edges), $C_n$ (cycle), $Q_n$ (hypercube, $2^n$ vertices, $n 2^{n-1}$ edges) and $K_{m,n}$ (complete bipartite, $mn$ edges). A graph is **bipartite** exactly when it can be 2-colored, which happens exactly when it has no odd cycle. Representations and traversals are in [Graphs: BFS, DFS and grids](../dsa/graph-traversal).

**Isomorphism.** Two graphs are isomorphic if a bijection between their vertices preserves adjacency. To show they are *not*, find an **invariant** that differs: number of vertices or edges, the degree sequence, a cycle of some length, or the degrees of a vertex's neighbors. Matching invariants never prove isomorphism; for that, exhibit the bijection.

**Euler and Hamilton.** An **Euler circuit** uses every edge exactly once and returns to the start; a connected graph has one exactly when every vertex has even degree. An **Euler path** that is not a circuit exists exactly when exactly two vertices have odd degree, and it runs between them. A **Hamilton circuit** visits every *vertex* exactly once. No simple test is known; Dirac's theorem gives a sufficient condition (simple graph, $n \ge 3$, every degree at least $n/2$).

<figure>
<svg viewBox="0 0 260 190" width="260" role="img" aria-label="A graph with four vertices A, B, C, D arranged in a square: A top left, B top right, C bottom right, D bottom left. Edges A-B, B-C, C-D, D-A and the diagonal A-C.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <circle cx="60" cy="40" r="16"/><circle cx="200" cy="40" r="16"/><circle cx="200" cy="150" r="16"/><circle cx="60" cy="150" r="16"/>
    <path d="M76 40 L184 40 M200 56 L200 134 M184 150 L76 150 M60 134 L60 56 M72 51 L188 139"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="15" text-anchor="middle">
    <text x="60" y="45">A</text><text x="200" y="45">B</text><text x="200" y="155">C</text><text x="60" y="155">D</text>
  </g>
</svg>
<figcaption>Degrees are A 3, B 2, C 3, D 2. Exactly two vertices are odd, so there is an Euler path from A to C (A, B, C, A, D, C) but no Euler circuit. A, B, C, D, A is a Hamilton circuit.</figcaption>
</figure>

**Trees.** A tree is a connected graph with no cycles. A tree with $n$ vertices has exactly $n - 1$ edges, and there is exactly one simple path between any two vertices. In a rooted tree, an **$m$-ary** tree gives each internal vertex at most $m$ children, and a **full** $m$-ary tree gives each exactly $m$. A full $m$-ary tree with $i$ internal vertices has $n = mi + 1$ vertices and $(m - 1)i + 1$ leaves. An $m$-ary tree of height $h$ has at most $m^h$ leaves. Traversals (preorder, inorder, postorder) and binary search trees are in [Trees and binary search trees](../dsa/trees). A **spanning tree** of a connected graph is a subgraph that is a tree containing every vertex; DFS or BFS builds one.

## Common exam mistakes

- **Treating the converse as equivalent.** Only the contrapositive is. "$p$ only if $q$" is $p \to q$, not $q \to p$.
- **Negating a quantified statement without flipping the quantifiers**, or negating $p \to q$ as $\neg p \to \neg q$. The negation is $p \land \neg q$.
- **Assuming what you want to prove.** In a proof by contrapositive, the starting assumption is $\neg q$, not $q$.
- **An induction step that never uses the hypothesis**, or a strong induction proof with too few basis cases for how far back the step reaches.
- **A negative remainder.** $-17 \bmod 5$ is 3, not $-2$.
- **Dividing a congruence by a number** that is not coprime to the modulus. Multiply by an inverse instead, and only if the gcd is 1.
- **Counting ordered selections with $\binom{n}{r}$** (or unordered ones with $P(n, r)$). Ask "does swapping two chosen items give a new outcome?"
- **Double counting in "at least one" problems.** Choosing one woman first and then any four others counts some committees several times; use total minus none.
- **Confusing Euler (every edge) with Hamilton (every vertex).**
- **Calling a relation "not symmetric, so antisymmetric".** They are independent properties.
- **Proving isomorphism by matching invariants.** Invariants can only prove two graphs are different.

## Explain it simply

Discrete math is the math of things you can count one by one, and of airtight arguments about them. Logic is the grammar for saying exactly what you mean. A proof is a chain of steps where each one follows from the last, and induction is a row of dominoes: knock over the first and make sure each one knocks over the next. Counting is organized bookkeeping: decide whether order matters and whether repeats are allowed, and the right formula falls out. Number theory is clock arithmetic. Relations describe which things are related to which, and graphs draw those relations as dots and lines.

## Practice questions

A practice exam in the style of a CS 2305 final. Write full answers before opening the solutions.

1. Use logical equivalences (no truth table) to show $(p \to q) \land (p \to r) \equiv p \to (q \land r)$.
2. Negate $\forall x\, \exists y\, (P(x, y) \to Q(y))$ so that no negation sign appears in front of a quantifier.
3. Is this argument valid? "If $n$ is divisible by 4, then $n$ is even. $n$ is even. Therefore $n$ is divisible by 4." Name the rule or fallacy.
4. Prove: for every integer $n$, if $7n + 4$ is odd then $n$ is odd.
5. Prove that $\sqrt{3}$ is irrational.
6. Prove by induction that $2^n > n^2$ for every integer $n \ge 5$.
7. Prove by strong induction that every amount of postage of 12 cents or more can be formed with 4-cent and 5-cent stamps.
8. Let $f: \mathbb{Z} \to \mathbb{Z}$ be $f(x) = \lfloor x/2 \rfloor$. Is $f$ one-to-one? Onto? Prove your answers.
9. Use the Euclidean algorithm to find $\gcd(252, 198)$, and write it as $252s + 198t$.
10. Find the inverse of 7 modulo 26, then solve $7x \equiv 3 \pmod{26}$.
11. Find $-17 \text{ div } 5$, $-17 \bmod 5$, and $3^{100} \bmod 7$.
12. How many bit strings of length 10 contain exactly three 1s? At least three 1s?
13. A committee of 5 is chosen from 7 women and 6 men. How many committees contain at least one woman?
14. How many distinct arrangements of the letters of MISSISSIPPI are there?
15. How many nonnegative integer solutions does $x_1 + x_2 + x_3 + x_4 = 10$ have? How many with $x_1 \ge 2$?
16. What is the coefficient of $x^5 y^3$ in $(2x - y)^8$?
17. How many people must be in a room to guarantee that at least three share a birth month?
18. On $A = \{1, 2, 3, 4\}$, let $R = \{(1,1), (2,2), (3,3), (4,4), (1,2), (2,1), (3,4), (4,3)\}$. Is $R$ an equivalence relation? If so, give its classes. Is "$a$ divides $b$" on the positive integers an equivalence relation, a partial order, or neither?
19. Can a simple graph have degree sequence 3, 3, 2, 2, 2, 1? A graph in which every vertex has degree 4 has 10 edges: how many vertices does it have, and does it have an Euler circuit?
20. A full 3-ary tree has 13 internal vertices. How many vertices and how many leaves does it have?

::: details Answers
1. $(p \to q) \land (p \to r) \equiv (\neg p \lor q) \land (\neg p \lor r)$ by the implication law, $\equiv \neg p \lor (q \land r)$ by the distributive law, $\equiv p \to (q \land r)$ by the implication law again.
2. $\exists x\, \forall y\, (P(x, y) \land \neg Q(y))$. Each quantifier flips, and $\neg(P \to Q) \equiv P \land \neg Q$.
3. Invalid: it is the fallacy of affirming the conclusion. $n = 6$ makes both premises true and the conclusion false.
4. Contrapositive: assume $n$ is even, $n = 2k$. Then $7n + 4 = 14k + 4 = 2(7k + 2)$, which is even. So if $7n + 4$ is odd, $n$ cannot be even.
5. Suppose $\sqrt{3} = a/b$ with integers $a, b$, $b \ne 0$, in lowest terms. Then $a^2 = 3b^2$, so $3 \mid a^2$, and since 3 is prime, $3 \mid a$. Write $a = 3c$: $9c^2 = 3b^2$, so $b^2 = 3c^2$ and $3 \mid b$. Then 3 divides both $a$ and $b$, contradicting lowest terms.
6. Basis $n = 5$: $32 > 25$. Step: assume $2^k > k^2$ for some $k \ge 5$. Then $2^{k+1} = 2 \cdot 2^k > 2k^2$ by the hypothesis. Since $k \ge 5$, $k^2 - 2k - 1 = (k-1)^2 - 2 > 0$, so $2k^2 = k^2 + k^2 > k^2 + 2k + 1 = (k+1)^2$. Hence $2^{k+1} > (k+1)^2$.
7. Basis: $12 = 4+4+4$, $13 = 4+4+5$, $14 = 4+5+5$, $15 = 5+5+5$. Step: let $k \ge 15$ and assume every amount from 12 to $k$ can be formed. Then $k + 1 - 4 = k - 3 \ge 12$ can be formed, and adding a 4-cent stamp forms $k + 1$. Four basis cases are needed because the step reaches back 4.
8. Not one-to-one: $f(0) = f(1) = 0$. Onto: for any integer $m$, $f(2m) = \lfloor m \rfloor = m$, and $2m$ is an integer.
9. The division steps are $252 = 198 + 54$, $198 = 3 \cdot 54 + 36$, $54 = 36 + 18$, $36 = 2 \cdot 18$, so the gcd is 18. Back-substituting: $18 = 54 - 36 = 4 \cdot 54 - 198 = 4 \cdot 252 - 5 \cdot 198$. So $s = 4$, $t = -5$ (check: $1008 - 990 = 18$).
10. Euclid: $26 = 3 \cdot 7 + 5$, $7 = 5 + 2$, $5 = 2 \cdot 2 + 1$. Back-substituting gives $1 = 3 \cdot 26 - 11 \cdot 7$, so the inverse is $-11 \equiv 15$ (check: $7 \cdot 15 = 105 = 4 \cdot 26 + 1$). Then $x \equiv 15 \cdot 3 = 45 \equiv 19 \pmod{26}$ (check: $7 \cdot 19 = 133 = 5 \cdot 26 + 3$).
11. $-17 = 5 \cdot (-4) + 3$ with $0 \le 3 < 5$, so div is $-4$ and mod is 3. Powers of 3 mod 7 cycle with period 6: 3, 2, 6, 4, 5, 1. Since $100 = 6 \cdot 16 + 4$, $3^{100} \equiv 3^4 \equiv 4 \pmod 7$.
12. Exactly three: $\binom{10}{3} = 120$. At least three: $2^{10} - \binom{10}{0} - \binom{10}{1} - \binom{10}{2} = 1024 - 1 - 10 - 45 = 968$.
13. All committees minus all-male ones: $\binom{13}{5} - \binom{6}{5} = 1287 - 6 = 1281$.
14. 11 letters with M once, I four times, S four times, P twice: $\dfrac{11!}{4! \, 4! \, 2!} = 34650$.
15. Stars and bars: $\binom{10 + 3}{3} = 286$. With $x_1 = 2 + y_1$, the sum of the $y$'s and the other $x$'s is 8: $\binom{11}{3} = 165$.
16. The term with $y^3$ is $\binom{8}{3}(2x)^5(-y)^3$, so the coefficient is $56 \cdot 32 \cdot (-1) = -1792$.
17. 25. With 24 people, two per month is possible; the 25th forces a third in some month, since $\lceil 25/12 \rceil = 3$.
18. Yes: it is reflexive (all four pairs $(a, a)$), symmetric (each pair's mirror is present) and transitive (no pair chains outside its block). The classes are $\{1, 2\}$ and $\{3, 4\}$. Divisibility is reflexive, antisymmetric (on positive integers, $a \mid b$ and $b \mid a$ force $a = b$) and transitive, but not symmetric ($1 \mid 2$, $2 \nmid 1$): a partial order, not an equivalence relation.
19. No: the degrees sum to 13, but the handshake theorem requires an even sum. For the second graph, $4n = 2 \cdot 10$, so $n = 5$ (it is $K_5$). Every degree is even and $K_5$ is connected, so it has an Euler circuit.
20. $n = mi + 1 = 3 \cdot 13 + 1 = 40$ vertices, and $40 - 13 = 27$ leaves.
:::

```python
from itertools import product
from math import comb, factorial


def equivalent_2305(f, g, nvars):
    """True if two Boolean functions agree on every row of the truth table."""
    return all(f(*row) == g(*row) for row in product([False, True], repeat=nvars))


def implies_2305(p, q):
    return (not p) or q


def test_cs2305_practice_answers():
    # Q1: (p -> q) and (p -> r)  ==  p -> (q and r)
    assert equivalent_2305(
        lambda p, q, r: implies_2305(p, q) and implies_2305(p, r),
        lambda p, q, r: implies_2305(p, q and r), 3)
    # Q3: affirming the conclusion is not a tautology
    assert not equivalent_2305(lambda p, q: implies_2305(implies_2305(p, q) and q, p), lambda p, q: True, 2)
    # Q4, Q6, Q7 checked on a range of values
    assert all((7 * n + 4) % 2 == 0 for n in range(-50, 51, 2))
    assert all(2 ** n > n * n for n in range(5, 60))
    assert all(any(4 * a + 5 * b == amt for a in range(amt // 4 + 1) for b in range(amt // 5 + 1))
               for amt in range(12, 200))
    # Q9 to Q11
    assert egcd_2305(252, 198) == (18, 4, -5)
    assert inverse_mod_2305(7, 26) == 15 and (15 * 3) % 26 == 19
    assert pow(3, 100, 7) == 4
    # Q12 to Q17
    assert comb(10, 3) == 120 and 2 ** 10 - comb(10, 0) - comb(10, 1) - comb(10, 2) == 968
    assert comb(13, 5) - comb(6, 5) == 1281
    assert factorial(11) // (factorial(4) ** 2 * factorial(2)) == 34650
    sols = [s for s in product(range(11), repeat=4) if sum(s) == 10]
    assert len(sols) == 286 and sum(1 for s in sols if s[0] >= 2) == 165
    assert comb(8, 3) * 2 ** 5 * (-1) ** 3 == -1792
    assert -(-25 // 12) == 3 and -(-24 // 12) == 2
    # Q18: equivalence classes
    rel = {(1, 1), (2, 2), (3, 3), (4, 4), (1, 2), (2, 1), (3, 4), (4, 3)}
    assert all((b, a) in rel for a, b in rel)
    assert all((a, d) in rel for a, b in rel for c, d in rel if b == c)
    # Q19 and Q20
    assert sum([3, 3, 2, 2, 2, 1]) % 2 == 1
    assert 3 * 13 + 1 == 40 and (3 - 1) * 13 + 1 == 27
```

## Further reading

- [Discrete Mathematics: An Open Introduction](https://discrete.openmathbooks.org/dmoi3.html) by Oscar Levin (CC BY-SA). A free textbook covering logic, proofs, counting, sequences, graph theory and trees at exactly this level, with many exercises and hints.
- [Book of Proof](https://www.people.vcu.edu/~rhammack/BookOfProof/) by Richard Hammack. Free to download; the clearest source for direct, contrapositive and contradiction proofs, sets, functions, relations and cardinality.
- [Mathematics for Computer Science](https://ocw.mit.edu/courses/6-1200j-mathematics-for-computer-science-spring-2024/) by Eric Lehman, F. Thomson Leighton and Albert Meyer, with MIT OpenCourseWare lectures (CC BY-NC-SA). A deeper treatment of every topic in the course.
- [Applied Combinatorics](https://www.appliedcombinatorics.org/) by Mitchel Keller and William Trotter (CC BY-SA). Free; strong on counting, the pigeonhole principle and graph theory.
- [UT Dallas undergraduate catalog: CS 2305](https://catalog.utdallas.edu/2025/undergraduate/courses/cs2305). The official course description.
