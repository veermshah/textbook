---
title: "CS 3305 Discrete Mathematics for Computing II (UT Dallas): exam review"
description: "UT Dallas CS 3305 exam review: recurrences, generating functions, inclusion-exclusion, posets and lattices, graphs, languages, number theory and groups."
seoTitle: "CS 3305 Discrete Math II (UT Dallas): exam review"
---

# CS 3305 Discrete Mathematics for Computing II (UT Dallas): exam review

## Where this fits

CS 3305 *Discrete Mathematics for Computing II* is the second discrete math course at UT Dallas, taken after [CS 2305](./cs-2305-discrete-math-i). The catalog description lists advanced counting methods, recurrence relations, divide-and-conquer algorithms, the inclusion-exclusion principle, partial orders and lattices, algorithmic complexity, graph theory, strings and languages, number theory and elements of modern algebra. (Software engineering majors take SE 3306 instead; credit is not given for both.) Public syllabi use Rosen's *Discrete Mathematics and Its Applications* (8th edition) plus class notes, with pop quizzes, a midterm and a final.

The course is where discrete math turns toward computer science: recurrences describe running times, languages and automata describe what programs can recognize, and number theory and group theory are the machinery under RSA. This page condenses each topic for review and links to the chapters that teach the overlapping material. It assumes the CS 2305 material: logic, proofs, induction, basic counting, relations and basic graph vocabulary.

| Course topic | Where it is taught in depth |
|---|---|
| Recurrence relations, the master theorem | [Discrete math and proofs](../math/discrete-math), [CS 6363](./cs-6363-algorithms); characteristic roots and generating functions on this page |
| Inclusion-exclusion | [Discrete math and proofs](../math/discrete-math); onto functions and derangements on this page |
| Partial orders and lattices | This page; the basics on the [CS 2305 review](./cs-2305-discrete-math-i) |
| Algorithmic complexity | [Big-O and complexity analysis](../dsa/big-o), [NP-hard problem families](../dsa/np-hard) |
| Graph theory: paths, planarity, coloring, trees | [Graphs: BFS, DFS and grids](../dsa/graph-traversal), [Graphs: shortest paths, ordering and connectivity](../dsa/graph-algorithms); planarity and coloring on this page |
| Strings, grammars, finite automata, regular expressions | [Automata and computability](../systems-and-theory/automata-theory) |
| Number theory and RSA | [Discrete math and proofs](../math/discrete-math); Chinese remainder theorem, Fermat and RSA on this page |
| Groups, rings and fields | This page |

## Recurrence relations

### Modeling

A recurrence expresses $a_n$ in terms of earlier terms, plus enough initial conditions to start it. To set one up, split the objects of size $n$ by how they begin or end.

**Example.** Let $a_n$ count bit strings of length $n$ with no two consecutive 0s. A valid string either ends in 1 (anything valid of length $n - 1$, then 1) or ends in 10 (anything valid of length $n - 2$, then 10). So $a_n = a_{n-1} + a_{n-2}$ with $a_1 = 2$ and $a_2 = 3$: the Fibonacci recurrence, shifted. Similarly, the Tower of Hanoi gives $H_n = 2H_{n-1} + 1$, $H_1 = 1$, which unrolls to $H_n = 2^n - 1$.

### Linear homogeneous recurrences with constant coefficients

For $a_n = c_1 a_{n-1} + c_2 a_{n-2}$, try $a_n = r^n$. Dividing by $r^{n-2}$ gives the **characteristic equation** $r^2 - c_1 r - c_2 = 0$.

- **Two distinct roots** $r_1, r_2$: $a_n = \alpha_1 r_1^n + \alpha_2 r_2^n$.
- **One repeated root** $r_0$: $a_n = (\alpha_1 + \alpha_2 n) r_0^n$.

Solve for the $\alpha$'s with the initial conditions. The same idea works for higher degree: each root contributes a term, and a root of multiplicity $m$ contributes a polynomial of degree $m - 1$ times $r^n$.

**Worked example.** $a_n = 5a_{n-1} - 6a_{n-2}$, $a_0 = 1$, $a_1 = 0$. The characteristic equation $r^2 - 5r + 6 = 0$ has roots 2 and 3, so $a_n = \alpha_1 2^n + \alpha_2 3^n$. The initial conditions give $\alpha_1 + \alpha_2 = 1$ and $2\alpha_1 + 3\alpha_2 = 0$, so $\alpha_2 = -2$ and $\alpha_1 = 3$: $a_n = 3 \cdot 2^n - 2 \cdot 3^n$. Check: the recurrence gives $a_2 = 0 - 6 = -6$, and the formula gives $12 - 18 = -6$.

### Nonhomogeneous recurrences

For $a_n = c_1 a_{n-1} + \cdots + F(n)$, the general solution is a particular solution plus the general solution of the homogeneous part. Guess the particular solution from the shape of $F$:

| $F(n)$ | Guess for the particular solution |
|---|---|
| a polynomial of degree $t$ | a general polynomial of degree $t$ |
| $s^n$, with $s$ not a characteristic root | $A s^n$ |
| $s^n$, with $s$ a root of multiplicity $m$ | $A n^m s^n$ |
| polynomial times $s^n$ | general polynomial times $s^n$ (times $n^m$ if $s$ is a root) |

Find the particular solution first, then fit the constants of the homogeneous part to the initial conditions using the *whole* solution.

**Worked example.** $a_n = 2a_{n-1} + 3^n$, $a_0 = 1$. The homogeneous part gives $c \cdot 2^n$. Try $A \cdot 3^n$: $A \cdot 3^n = 2A \cdot 3^{n-1} + 3^n$; divide by $3^{n-1}$ to get $3A = 2A + 3$, so $A = 3$. Then $a_n = c \cdot 2^n + 3^{n+1}$, and $a_0 = c + 3 = 1$ gives $c = -2$: $a_n = 3^{n+1} - 2^{n+1}$.

### Generating functions

The generating function of a sequence is $G(x) = \sum_{k \ge 0} a_k x^k$, a formal power series: the coefficients carry the information and convergence does not matter. The identities to know:

$$
\frac{1}{1 - x} = \sum_{k \ge 0} x^k, \qquad \frac{1}{1 - ax} = \sum_{k \ge 0} a^k x^k, \qquad \frac{1}{(1 - x)^n} = \sum_{k \ge 0} \binom{n + k - 1}{k} x^k.
$$

**Counting with them.** Each kind of item becomes a factor listing the allowed amounts as exponents; the number of selections of total size $r$ is the coefficient of $x^r$ in the product. Choosing 6 pieces of fruit with any number of apples, at most 2 bananas and at least one cherry is the coefficient of $x^6$ in $\frac{1}{1-x}(1 + x + x^2)\frac{x}{1-x}$, which is 15. **Solving recurrences with them**: multiply the recurrence by $x^n$, sum over $n$, solve for $G(x)$, then expand by partial fractions.

### Divide-and-conquer recurrences

A divide-and-conquer algorithm that splits a problem of size $n$ into $a$ subproblems of size $n/b$ with $g(n)$ extra work has running time $f(n) = a f(n/b) + g(n)$. Rosen's **master theorem** handles $g(n) = c n^d$ with $a \ge 1$, $b > 1$, $c > 0$, $d \ge 0$:

$$
f(n) = \begin{cases} O(n^d) & \text{if } a < b^d \\ O(n^d \log n) & \text{if } a = b^d \\ O(n^{\log_b a}) & \text{if } a > b^d \end{cases}
$$

| Algorithm | Recurrence | Result |
|---|---|---|
| Binary search | $f(n) = f(n/2) + 2$ | $O(\log n)$ |
| Merge sort | $f(n) = 2f(n/2) + n$ | $O(n \log n)$ |
| Karatsuba multiplication | $f(n) = 3f(n/2) + Cn$ | $O(n^{\log_2 3}) \approx O(n^{1.585})$ |
| Strassen matrix multiplication | $f(n) = 7f(n/2) + Cn^2$ | $O(n^{\log_2 7}) \approx O(n^{2.81})$ |

The [CS 6363 page](./cs-6363-algorithms) proves the theorem with a recursion tree.

## Inclusion-exclusion

For any finite sets,

$$
\lvert A_1 \cup \cdots \cup A_n \rvert = \sum_i \lvert A_i \rvert - \sum_{i < j} \lvert A_i \cap A_j \rvert + \sum_{i < j < k} \lvert A_i \cap A_j \cap A_k \rvert - \cdots + (-1)^{n+1} \lvert A_1 \cap \cdots \cap A_n \rvert.
$$

The usual form on exams counts elements with **none** of $n$ properties: $N(\overline{P_1} \cdots \overline{P_n}) = N - \sum N(P_i) + \sum N(P_i P_j) - \cdots$.

**Worked example.** Integers from 1 to 1000 divisible by none of 2, 3, 5: $1000 - (500 + 333 + 200) + (166 + 100 + 66) - 33 = 266$, using $\lfloor 1000/6 \rfloor = 166$, $\lfloor 1000/10 \rfloor = 100$, $\lfloor 1000/15 \rfloor = 66$, $\lfloor 1000/30 \rfloor = 33$.

Two standard applications:

- **Onto functions.** The number of onto functions from an $m$-element set to an $n$-element set is $\sum_{i=0}^{n} (-1)^i \binom{n}{i}(n - i)^m$. Each term removes the functions that miss $i$ chosen targets. From 6 elements onto 3: $3^6 - 3 \cdot 2^6 + 3 \cdot 1^6 = 540$.
- **Derangements** (permutations with no fixed point): $D_n = n!\left(1 - \frac{1}{1!} + \frac{1}{2!} - \cdots + (-1)^n \frac{1}{n!}\right)$. $D_3 = 2$, $D_4 = 9$, $D_5 = 44$. The fraction $D_n / n!$ approaches $1/e \approx 0.368$ quickly.

## Partial orders and lattices

A **partial order** is reflexive, antisymmetric and transitive. Elements $a, b$ are **comparable** if $a \preceq b$ or $b \preceq a$; a **total order** makes every pair comparable. Vocabulary in a poset:

- **Maximal**: nothing is strictly above it. **Greatest**: above everything. A poset can have several maximal elements but at most one greatest, and a greatest element exists only if it is the unique maximal one *and* every element is below it.
- **Minimal** and **least** are the mirror images.
- An **upper bound** of a subset $S$ is an element above every element of $S$. The **least upper bound** (lub, or join) is an upper bound below all the others; the **greatest lower bound** (glb, or meet) is defined dually.
- A **lattice** is a poset in which every pair of elements has both a lub and a glb. $(\mathcal{P}(S), \subseteq)$ is a lattice with join $\cup$ and meet $\cap$; the positive divisors of $n$ under divisibility form a lattice with join lcm and meet gcd.

<figure>
<svg viewBox="0 0 220 190" width="220" role="img" aria-label="Hasse diagram with two minimal elements a and b at the bottom and two maximal elements c and d at the top. Each of a and b is below both c and d, so the edges form a bowtie.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M60 140 L60 52 M60 140 L160 52 M160 140 L60 52 M160 140 L160 52"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="15" text-anchor="middle">
    <text x="60" y="160">a</text><text x="160" y="160">b</text>
    <text x="60" y="44">c</text><text x="160" y="44">d</text>
  </g>
</svg>
<figcaption>Not a lattice. The pair a, b has two upper bounds, c and d, and neither is below the other, so there is no least upper bound. Likewise c and d have no greatest lower bound.</figcaption>
</figure>

A **topological sort** extends a partial order on a finite set to a compatible total order: repeatedly remove a minimal element. It is the algorithm behind build systems and course prerequisites; the code is in [Graphs: shortest paths, ordering and connectivity](../dsa/graph-algorithms). The **lexicographic order** on pairs, $(a_1, a_2) \prec (b_1, b_2)$ if $a_1 \prec b_1$ or ($a_1 = b_1$ and $a_2 \prec b_2$), extends to strings and is how dictionaries are ordered.

## Algorithmic complexity

The definitions of $O$, $\Omega$ and $\Theta$, and how to prove a bound by naming witnesses $C$ and $k$, are in [Big-O and complexity analysis](../dsa/big-o) and on the [CS 6363 page](./cs-6363-algorithms). The facts this course examines:

- The growth hierarchy: $1 \prec \log n \prec n \prec n \log n \prec n^2 \prec 2^n \prec n!$, and $\log_a n = \Theta(\log_b n)$ for any bases greater than 1.
- Worst-case comparison counts: linear search $n$, binary search about $\log_2 n$, bubble and insertion sort $\Theta(n^2)$, merge sort $\Theta(n \log n)$.
- A problem is **tractable** if some polynomial-time algorithm solves it. **P** is the class of decision problems solvable in polynomial time, **NP** the class whose yes-answers can be *checked* in polynomial time. Whether P equals NP is open. See [NP-hard problem families](../dsa/np-hard).

## Graph theory

The CS 2305 vocabulary (degrees, the handshake theorem, Euler and Hamilton paths, trees) is reviewed on the [CS 2305 page](./cs-2305-discrete-math-i). This course adds:

**Planarity.** A graph is planar if it can be drawn with no crossing edges. For a connected planar simple graph, **Euler's formula** says $v - e + f = 2$, where $f$ counts regions including the outer one. Because every region is bounded by at least 3 edges and each edge borders at most 2 regions, $2e \ge 3f$, which gives the corollary $e \le 3v - 6$ (for $v \ge 3$). If the graph has no triangles, every region has at least 4 edges and $e \le 2v - 4$. These prove that $K_5$ ($e = 10 > 9$) and $K_{3,3}$ ($e = 9 > 8$) are not planar. **Kuratowski's theorem**: a graph is planar exactly when it contains no subdivision of $K_5$ or $K_{3,3}$.

**Coloring.** The chromatic number $\chi(G)$ is the fewest colors needed so adjacent vertices differ. $\chi(K_n) = n$; $\chi(C_n)$ is 2 for even $n$ and 3 for odd $n$; a graph with at least one edge has $\chi = 2$ exactly when it is bipartite. The four color theorem says every planar graph has $\chi \le 4$. To prove $\chi(G) = k$, show a $k$-coloring and argue that $k - 1$ colors are impossible (usually by finding $K_k$ or an odd cycle). Coloring models scheduling: exams are vertices, a shared student is an edge, and colors are time slots.

**Paths and trees.** Dijkstra's algorithm finds shortest paths with nonnegative weights; Prim and Kruskal find minimum spanning trees ([Graphs: shortest paths, ordering and connectivity](../dsa/graph-algorithms)). A **cut vertex** or **bridge** is one whose removal disconnects the graph. **Huffman coding** builds an optimal prefix code by repeatedly merging the two least frequent symbols into a subtree.

## Strings, grammars and automata

An **alphabet** $\Sigma$ is a finite set of symbols; $\Sigma^*$ is the set of all finite strings over it, including the empty string $\lambda$. For languages $A$ and $B$, the concatenation $AB$ is every string $xy$ with $x \in A$, $y \in B$, and the **Kleene star** $A^*$ is every concatenation of zero or more strings from $A$.

A **phrase-structure grammar** has terminals, nonterminals, a start symbol $S$ and productions. The Chomsky hierarchy by the form of productions:

| Type | Name | Productions | Recognized by |
|---|---|---|---|
| 3 | regular | $A \to aB$, $A \to a$, $S \to \lambda$ | finite automata |
| 2 | context-free | one nonterminal on the left | pushdown automata |
| 1 | context-sensitive | $lAr \to lwr$, $w$ nonempty | linear-bounded automata |
| 0 | unrestricted | anything | Turing machines |

A **deterministic finite automaton** (DFA) reads a string one symbol at a time, moving between states by a transition function, and accepts if it stops in an accepting state. A **nondeterministic** one (NFA) may have several possible moves; the **subset construction** turns any NFA into an equivalent DFA whose states are sets of NFA states. **Finite-state machines with output** (Mealy machines, output on transitions, and Moore machines, output on states) model circuits such as a vending machine or a unit-delay machine. **Regular expressions** are built from $\emptyset$, $\lambda$, single symbols, union, concatenation and star. **Kleene's theorem**: a language is regular exactly when a finite automaton recognizes it.

<figure>
<svg viewBox="0 0 360 185" width="360" role="img" aria-label="A three-state DFA over 0 and 1. State q0 is the start. From q0, 1 loops back and 0 goes to q1. From q1, 0 loops back and 1 goes to q2. q2 is accepting; from q2, 0 goes to q1 and 1 goes to q0.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <circle cx="60" cy="90" r="22"/><circle cx="180" cy="90" r="22"/><circle cx="300" cy="90" r="22"/><circle cx="300" cy="90" r="17"/>
    <path d="M8 90 L38 90 M30 85 L38 90 L30 95"/>
    <path d="M82 84 L158 84 M150 79 L158 84 L150 89"/>
    <path d="M202 84 L278 84 M270 79 L278 84 L270 89"/>
    <path d="M285 107 Q240 135 195 107 M204 108 L195 107 L200 115"/>
    <path d="M290 110 Q180 200 70 110 M79 112 L70 110 L74 118"/>
    <path d="M50 70 C40 35, 80 35, 70 70 M76 63 L70 70 L68 61"/>
    <path d="M170 70 C160 35, 200 35, 190 70 M196 63 L190 70 L188 61"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="60" y="95">q0</text><text x="180" y="95">q1</text><text x="300" y="95">q2</text>
    <text x="120" y="76">0</text><text x="240" y="76">1</text>
    <text x="240" y="138">0</text><text x="180" y="172">1</text>
    <text x="60" y="30">1</text><text x="180" y="30">0</text>
  </g>
</svg>
<figcaption>A DFA for binary strings ending in 01, the language of the regular expression (0 ∪ 1)*01. Each state remembers how much of the suffix 01 has just been seen: nothing, a 0, or the whole 01.</figcaption>
</figure>

**What finite automata cannot do.** $\{0^n 1^n : n \ge 0\}$ is not regular. If a DFA with $k$ states accepted it, then among $0^0, 0^1, \dots, 0^k$ two prefixes $0^i$ and $0^j$ ($i \ne j$) would end in the same state (pigeonhole), so $0^j 1^i$ would be accepted along with $0^i 1^i$. The context-free grammar $S \to 0S1 \mid \lambda$ generates it. The [Automata and computability](../systems-and-theory/automata-theory) chapter covers the pumping lemma, pushdown automata and Turing machines.

## Number theory

**Fast modular exponentiation.** Compute $b^n \bmod m$ by repeated squaring: write $n$ in binary, square at each step, and multiply in the powers whose bit is 1, reducing mod $m$ each time. It takes $O(\log n)$ multiplications.

**Fermat's little theorem.** If $p$ is prime and $p \nmid a$, then $a^{p-1} \equiv 1 \pmod p$. Use it to shrink exponents: $7^{222} \bmod 11$. Since $7^{10} \equiv 1$ and $222 = 22 \cdot 10 + 2$, the answer is $7^2 = 49 \equiv 5$. Its generalization is **Euler's theorem**: $a^{\varphi(m)} \equiv 1 \pmod m$ when $\gcd(a, m) = 1$, where $\varphi(m)$ counts the integers in $1, \dots, m$ coprime to $m$; $\varphi(p) = p - 1$ and $\varphi(pq) = (p-1)(q-1)$ for distinct primes.

**Chinese remainder theorem.** If $m_1, \dots, m_n$ are pairwise coprime, the system $x \equiv a_i \pmod{m_i}$ has a unique solution modulo $M = m_1 m_2 \cdots m_n$. Construct it as $x = \sum a_i M_i y_i$, where $M_i = M/m_i$ and $y_i$ is the inverse of $M_i$ modulo $m_i$.

**Worked example.** Solve $x \equiv 1 \pmod 4$, $x \equiv 2 \pmod 3$, $x \equiv 3 \pmod 5$. $M = 60$; $M_1 = 15 \equiv 3 \pmod 4$ with inverse 3; $M_2 = 20 \equiv 2 \pmod 3$ with inverse 2; $M_3 = 12 \equiv 2 \pmod 5$ with inverse 3. So $x = 1 \cdot 15 \cdot 3 + 2 \cdot 20 \cdot 2 + 3 \cdot 12 \cdot 3 = 45 + 80 + 108 = 233 \equiv 53 \pmod{60}$. Check: $53 = 13 \cdot 4 + 1 = 17 \cdot 3 + 2 = 10 \cdot 5 + 3$.

**RSA.** Pick primes $p, q$; let $n = pq$ and choose $e$ coprime to $(p-1)(q-1)$. The private key $d$ is the inverse of $e$ modulo $(p-1)(q-1)$. Encrypt $C = M^e \bmod n$; decrypt $M = C^d \bmod n$. It works because $ed = 1 + k(p-1)(q-1)$, so $C^d = M^{ed} \equiv M$ modulo both $p$ and $q$ by Fermat, hence modulo $n$ by the CRT. Security rests on factoring $n$ being hard.

```python
def egcd_3305(a, b):
    if b == 0:
        return a, 1, 0
    g, s, t = egcd_3305(b, a % b)
    return g, t, s - (a // b) * t


def crt_3305(residues, moduli):
    """Chinese remainder theorem for pairwise coprime moduli."""
    big_m = 1
    for m in moduli:
        big_m *= m
    x = 0
    for a, m in zip(residues, moduli):
        mi = big_m // m
        _, inv, _ = egcd_3305(mi % m, m)
        x += a * mi * (inv % m)
    return x % big_m


def power_mod_3305(b, n, m):
    """Repeated squaring, O(log n) multiplications. Same as pow(b, n, m)."""
    result, b = 1, b % m
    while n:
        if n & 1:
            result = result * b % m
        b = b * b % m
        n >>= 1
    return result


assert crt_3305([1, 2, 3], [4, 3, 5]) == 53
assert power_mod_3305(7, 222, 11) == 5 == pow(7, 222, 11)
p_, q_, e_ = 5, 11, 3
d_ = egcd_3305(e_, (p_ - 1) * (q_ - 1))[1] % ((p_ - 1) * (q_ - 1))
assert d_ == 27 and power_mod_3305(9, e_, 55) == 14 and power_mod_3305(14, d_, 55) == 9
```

## Groups, rings and fields

A **group** $(G, \ast)$ is a set with an operation that is closed and associative, has an identity $e$, and gives every element an inverse. It is **abelian** if the operation is commutative.

- $\mathbb{Z}_n = \{0, \dots, n-1\}$ under addition mod $n$ is an abelian group with identity 0.
- $\mathbb{Z}_n^*$, the residues coprime to $n$ under multiplication mod $n$, is an abelian group of order $\varphi(n)$. $\mathbb{Z}_n$ under multiplication is *not* a group: 0 has no inverse.

The **order** of an element $a$ is the least $k \ge 1$ with $a^k = e$. A group is **cyclic** if some element (a **generator**) has order $\lvert G \rvert$. A **subgroup** is a subset that is itself a group under the same operation. **Lagrange's theorem**: in a finite group, the order of every subgroup, and so of every element, divides the order of the group. Fermat's little theorem is a corollary: in $\mathbb{Z}_p^*$, which has order $p - 1$, every element's order divides $p - 1$.

**Example.** In $\mathbb{Z}_7^*$ the powers of 3 are 3, 2, 6, 4, 5, 1, so 3 has order 6 and generates the group: it is cyclic. In $\mathbb{Z}_8^* = \{1, 3, 5, 7\}$, every element squares to 1, so no element has order 4 and the group is not cyclic.

A **ring** has two operations: it is an abelian group under addition, multiplication is associative and distributes over addition ($\mathbb{Z}$, $\mathbb{Z}_n$, polynomials). A **field** is a commutative ring in which every nonzero element has a multiplicative inverse. $\mathbb{Z}_n$ is a field exactly when $n$ is prime; in $\mathbb{Z}_6$, $2 \cdot 3 = 0$, so 2 cannot have an inverse.

## Common exam mistakes

- **Fitting initial conditions to the homogeneous part only.** In a nonhomogeneous recurrence, find the particular solution first and fit the constants to the full sum.
- **Guessing $A s^n$ when $s$ is a characteristic root.** The guess must be multiplied by $n^m$, or the equations have no solution.
- **Writing $(\alpha_1 + \alpha_2) r^n$ for a repeated root.** The second term needs the factor $n$.
- **Master theorem with the wrong comparison.** Compare $a$ with $b^d$, not $a$ with $b$. In $f(n) = 2f(n/4) + n$, $a = 2 < 4^1$, so the answer is $O(n)$.
- **Stopping inclusion-exclusion after the pairwise terms**, or getting a sign wrong. The sign of the $k$-fold intersections is $(-1)^{k+1}$ in the union form.
- **Confusing maximal with greatest.** A poset with two maximal elements has no greatest element.
- **Applying $e \le 3v - 6$ in reverse.** It can prove a graph is *not* planar; a graph that satisfies it may still be nonplanar ($K_{3,3}$ needs the triangle-free bound).
- **Proving a lower bound on $\chi$ with a coloring.** A coloring proves an upper bound; the lower bound needs a clique or an odd cycle.
- **Using the CRT with moduli that share a factor.** Then a solution may not exist, and if it does it is unique only modulo the lcm.
- **Calling $\mathbb{Z}_n$ under multiplication a group,** or assuming every element of a cyclic group is a generator.

## Explain it simply

This course takes the tools from the first discrete math class and points them at computing. A recurrence is a recipe that builds each answer from the previous ones, and solving it means finding a shortcut formula. Inclusion-exclusion counts by adding up groups and then fixing the overlaps you counted twice. A partial order is a family tree of "comes before". Graph theory asks whether a map can be drawn flat and how few colors it needs. Grammars and automata are tiny machines that decide whether a string fits a pattern. Number theory and groups are clock arithmetic taken seriously, and RSA uses them to make a lock anyone can close but only you can open.

## Practice questions

A practice exam in the style of a CS 3305 final. Show every step; partial credit lives in the setup.

1. Find a recurrence and initial conditions for the number $a_n$ of bit strings of length $n$ with no two consecutive 0s. Compute $a_5$.
2. Solve $a_n = 5a_{n-1} - 6a_{n-2}$ with $a_0 = 1$, $a_1 = 0$.
3. Solve $a_n = 6a_{n-1} - 9a_{n-2}$ with $a_0 = 1$, $a_1 = 6$.
4. Solve $a_n = 2a_{n-1} + 3^n$ with $a_0 = 1$.
5. Use a generating function to count the ways to choose 6 pieces of fruit from apples, bananas and cherries with at most 2 bananas and at least 1 cherry.
6. Give big-O estimates for $f(n) = 4f(n/2) + n^2$, $f(n) = 7f(n/2) + n^2$ and $f(n) = 2f(n/4) + n$.
7. How many integers from 1 to 1000 are divisible by none of 2, 3 and 5?
8. How many onto functions are there from a 6-element set to a 3-element set?
9. Five letters are put into five addressed envelopes at random. How many ways put no letter in its correct envelope? What fraction of all arrangements is that?
10. In the poset $(\{2, 4, 5, 10, 12, 20, 25\}, \mid)$, find the maximal, minimal, greatest and least elements, and the least upper bound of $\{2, 5\}$.
11. Is the poset in the bowtie figure above a lattice? Is the set of positive divisors of 30 under divisibility a lattice?
12. A connected planar simple graph has 20 vertices, each of degree 3. How many regions does a planar drawing have?
13. Prove that $K_5$ and $K_{3,3}$ are not planar.
14. Find the chromatic numbers of $C_5$, $K_{3,4}$ and the wheel $W_5$ (a 5-cycle plus a hub adjacent to all five).
15. Trace the DFA in the figure on 1101 and on 0110. Which does it accept? Write a regular expression for its language.
16. What language does the grammar with productions $S \to 0S1 \mid \lambda$ generate, and what is its type? Explain why no finite automaton recognizes it.
17. Solve $x \equiv 1 \pmod 4$, $x \equiv 2 \pmod 3$, $x \equiv 3 \pmod 5$.
18. Compute $7^{222} \bmod 11$ without a calculator.
19. RSA with $p = 5$, $q = 11$, $e = 3$: find $d$, encrypt $M = 9$, and show decryption recovers it.
20. Is $\mathbb{Z}_7^*$ cyclic? Is $\mathbb{Z}_8^*$? Can $\mathbb{Z}_7^*$ have a subgroup of order 4?

::: details Answers
1. Split on the last symbol: a valid string ends in 1 (valid string of length $n-1$ plus 1) or in 10 (valid string of length $n-2$ plus 10). So $a_n = a_{n-1} + a_{n-2}$ for $n \ge 3$, with $a_1 = 2$, $a_2 = 3$. Then $a_3 = 5$, $a_4 = 8$, $a_5 = 13$.
2. Roots of $r^2 - 5r + 6$ are 2 and 3. From $\alpha_1 + \alpha_2 = 1$ and $2\alpha_1 + 3\alpha_2 = 0$: $a_n = 3 \cdot 2^n - 2 \cdot 3^n$.
3. $r^2 - 6r + 9 = (r - 3)^2$, a repeated root, so $a_n = (\alpha_1 + \alpha_2 n)3^n$. $a_0 = \alpha_1 = 1$; $a_1 = 3(1 + \alpha_2) = 6$ gives $\alpha_2 = 1$. So $a_n = (n + 1)3^n$. Check: $a_2 = 36 - 9 = 27 = 3 \cdot 9$.
4. Homogeneous part $c \cdot 2^n$. Since 3 is not a root, try $A \cdot 3^n$: $3A = 2A + 3$, $A = 3$. Then $a_0 = c + 3 = 1$, so $c = -2$ and $a_n = 3^{n+1} - 2^{n+1}$. Check: $a_1 = 2 + 3 = 5 = 9 - 4$.
5. The coefficient of $x^6$ in $\frac{1}{1-x}(1 + x + x^2)\frac{x}{1-x} = (x + x^2 + x^3)\frac{1}{(1-x)^2}$. The coefficient of $x^k$ in $\frac{1}{(1-x)^2}$ is $k + 1$, so the answer is $(5 + 1) + (4 + 1) + (3 + 1) = 15$. Directly: with 0, 1 or 2 bananas there are 6, 5 or 4 choices for the number of cherries.
6. $a = 4 = 2^2 = b^d$: $O(n^2 \log n)$. $a = 7 > 2^2$: $O(n^{\log_2 7}) \approx O(n^{2.81})$. $a = 2 < 4^1$: $O(n)$.
7. $1000 - (500 + 333 + 200) + (166 + 100 + 66) - 33 = 266$.
8. $3^6 - \binom{3}{1}2^6 + \binom{3}{2}1^6 - \binom{3}{3}0^6 = 729 - 192 + 3 - 0 = 540$.
9. $D_5 = 5!\left(1 - 1 + \frac{1}{2} - \frac{1}{6} + \frac{1}{24} - \frac{1}{120}\right) = 60 - 20 + 5 - 1 = 44$. The fraction is $44/120 \approx 0.367$, close to $1/e$.
10. Minimal: 2 and 5 (no other element divides them). Maximal: 12, 20 and 25 (they divide no other element). With three maximal elements there is no greatest, and with two minimal elements no least. Upper bounds of $\{2, 5\}$ are the multiples of 10 in the set, 10 and 20; since $10 \mid 20$, the lub is 10.
11. The bowtie is not a lattice: a and b have upper bounds c and d but no least one. The divisors of 30 form a lattice: any two divisors have lub $\operatorname{lcm}$ and glb $\gcd$, both again divisors of 30. (Its Hasse diagram is a cube.)
12. Handshake: $2e = 20 \cdot 3$, so $e = 30$. Euler: $f = 2 - v + e = 2 - 20 + 30 = 12$.
13. $K_5$: $v = 5$, $e = 10$, but a planar simple graph needs $e \le 3v - 6 = 9$. $K_{3,3}$: $v = 6$, $e = 9$; it is bipartite, so it has no triangles, and a planar triangle-free graph needs $e \le 2v - 4 = 8$. Both bounds fail, so neither graph is planar.
14. $\chi(C_5) = 3$: it is an odd cycle, so 2 colors fail, and 3 suffice. $\chi(K_{3,4}) = 2$: it is bipartite with at least one edge. $\chi(W_5) = 4$: the rim is an odd cycle needing 3 colors, and the hub is adjacent to all of them, so it needs a fourth.
15. On 1101: q0 (1) q0 (1) q0 (0) q1 (1) q2. It ends in q2, so 1101 is accepted. On 0110: q0 (0) q1 (1) q2 (1) q0 (0) q1, rejected. The language is $(0 \cup 1)^* 01$, the strings ending in 01.
16. $\{0^n 1^n : n \ge 0\}$. Every production has a single nonterminal on the left, so the grammar is context-free (type 2), and it is not regular: a DFA with $k$ states would send two of $0^0, \dots, 0^k$, say $0^i$ and $0^j$ with $i \ne j$, to the same state, and then it would accept $0^j 1^i$ whenever it accepts $0^i 1^i$.
17. $M = 60$. $M_1 = 15$, inverse of $15 \equiv 3$ modulo 4 is 3. $M_2 = 20$, inverse of $20 \equiv 2$ modulo 3 is 2. $M_3 = 12$, inverse of $12 \equiv 2$ modulo 5 is 3. $x = 45 + 80 + 108 = 233 \equiv 53 \pmod{60}$.
18. 11 is prime and does not divide 7, so $7^{10} \equiv 1 \pmod{11}$ by Fermat. $222 = 22 \cdot 10 + 2$, so $7^{222} \equiv 7^2 = 49 = 4 \cdot 11 + 5$, giving 5.
19. $n = 55$ and $(p-1)(q-1) = 40$. $d$ is the inverse of 3 mod 40: $3 \cdot 27 = 81 = 2 \cdot 40 + 1$, so $d = 27$. $C = 9^3 \bmod 55 = 729 - 13 \cdot 55 = 14$. Decrypting, $14^{27} \bmod 55 = 9$ (by repeated squaring, or by noting $14^{27} \bmod 5 = 4^{27} \bmod 5 = 4 \equiv 9$ and $14^{27} \bmod 11 = 3^{27} \bmod 11 = 3^7 \bmod 11 = 9$, then combining with the CRT).
20. $\mathbb{Z}_7^*$ is cyclic: 3 has order 6 (powers 3, 2, 6, 4, 5, 1). $\mathbb{Z}_8^* = \{1, 3, 5, 7\}$ is not: $3^2 = 9 \equiv 1$, $5^2 = 25 \equiv 1$, $7^2 = 49 \equiv 1$, so no element has order 4. $\mathbb{Z}_7^*$ has order 6, and by Lagrange's theorem a subgroup's order must divide 6, so no subgroup of order 4 exists.
:::

```python
from itertools import permutations, product
from math import comb, factorial, gcd


def solve_linear_rec_3305(coeffs, init, n, extra=lambda k: 0):
    """Iterates a_k = sum(c_i * a_{k-i}) + extra(k); returns a_0..a_n."""
    a = list(init)
    for k in range(len(init), n + 1):
        a.append(sum(c * a[k - 1 - i] for i, c in enumerate(coeffs)) + extra(k))
    return a


def element_order_3305(a, n):
    k, x = 1, a % n
    while x != 1:
        x, k = x * a % n, k + 1
    return k


def dfa_ends_01_3305(s):
    delta = {("q0", "0"): "q1", ("q0", "1"): "q0", ("q1", "0"): "q1", ("q1", "1"): "q2",
             ("q2", "0"): "q1", ("q2", "1"): "q0"}
    state = "q0"
    for ch in s:
        state = delta[(state, ch)]
    return state == "q2"


def test_cs3305_practice_answers():
    no00 = [sum(1 for s in product("01", repeat=n) if "00" not in "".join(s)) for n in range(1, 6)]
    assert no00 == [2, 3, 5, 8, 13]
    assert solve_linear_rec_3305([5, -6], [1, 0], 10) == [3 * 2 ** n - 2 * 3 ** n for n in range(11)]
    assert solve_linear_rec_3305([6, -9], [1, 6], 10) == [(n + 1) * 3 ** n for n in range(11)]
    assert solve_linear_rec_3305([2], [1], 10, lambda k: 3 ** k) == [3 ** (n + 1) - 2 ** (n + 1) for n in range(11)]
    assert sum(1 for a in range(7) for b in range(3) for c in range(1, 7) if a + b + c == 6) == 15
    assert sum(1 for n in range(1, 1001) if n % 2 and n % 3 and n % 5) == 266
    assert sum(1 for f in product(range(3), repeat=6) if len(set(f)) == 3) == 540
    assert sum(1 for p in permutations(range(5)) if all(p[i] != i for i in range(5))) == 44
    poset = [2, 4, 5, 10, 12, 20, 25]
    assert [x for x in poset if not any(y != x and x % y == 0 for y in poset)] == [2, 5]
    assert [x for x in poset if not any(y != x and y % x == 0 for y in poset)] == [12, 20, 25]
    assert min(x for x in poset if x % 2 == 0 and x % 5 == 0) == 10
    assert 2 - 20 + 30 == 12 and comb(5, 2) > 3 * 5 - 6 and 3 * 3 > 2 * 6 - 4
    assert dfa_ends_01_3305("1101") and not dfa_ends_01_3305("0110")
    assert all(dfa_ends_01_3305("".join(s)) == "".join(s).endswith("01")
               for n in range(8) for s in product("01", repeat=n))
    assert crt_3305([1, 2, 3], [4, 3, 5]) == 53 and pow(7, 222, 11) == 5
    assert element_order_3305(3, 7) == 6
    units8 = [a for a in range(1, 8) if gcd(a, 8) == 1]
    assert max(element_order_3305(a, 8) for a in units8) == 2
    assert sum((-1) ** i * factorial(5) // factorial(i) for i in range(6)) == 44
```

## Further reading

- [Discrete Mathematics: An Open Introduction](https://discrete.openmathbooks.org/dmoi3.html) by Oscar Levin (CC BY-SA). Free; its chapters on recurrences, generating functions and graph theory (planarity and coloring) match this course.
- [Applied Combinatorics](https://www.appliedcombinatorics.org/) by Mitchel Keller and William Trotter (CC BY-SA). Free; strong chapters on inclusion-exclusion, generating functions, recurrences, partially ordered sets and graph coloring.
- [Mathematics for Computer Science](https://ocw.mit.edu/courses/6-1200j-mathematics-for-computer-science-spring-2024/) by Eric Lehman, F. Thomson Leighton and Albert Meyer, with MIT OpenCourseWare lectures (CC BY-NC-SA). Covers number theory and RSA, recurrences, partial orders and planar graphs with full proofs.
- [Abstract Algebra: Theory and Applications](http://abstract.ups.edu/) by Thomas Judson (GNU FDL). Free; the first chapters on groups, cyclic groups and Lagrange's theorem, and a chapter on RSA.
- [Automata and computability](../systems-and-theory/automata-theory) in this book, for the strings and languages unit.
- [UT Dallas undergraduate catalog: CS 3305](https://catalog.utdallas.edu/2025/undergraduate/courses/cs3305). The official course description.
