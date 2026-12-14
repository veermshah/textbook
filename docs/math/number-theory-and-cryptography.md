---
title: "Number theory and cryptography"
description: "Divisibility, modular arithmetic, Fermat, Euler and the Chinese remainder theorem, built up into Diffie-Hellman, RSA, elliptic curves, hashes and signatures."
reviewed: "2026-12-13"
---

# Number theory and cryptography

**Number theory** is the study of the integers: divisibility, primes and remainders. **Cryptography** is the practice of keeping messages secret and unforgeable, and its public-key half is built almost entirely from number theory: a few operations on remainders that are easy to compute and, as far as anyone knows, infeasible to undo.

## Where this fits

[Discrete math and proofs](./discrete-math#modular-arithmetic-in-one-page) ends with one page on modular arithmetic: congruence, "reduce whenever you like", and Euclid's algorithm in four lines. This chapter starts there and keeps going until the lock icon in a browser is fully explained. The proofs use induction and counting from that chapter, the running times use [Big-O](../dsa/big-o), and two arguments (the birthday bound and the error of a randomized primality test) use [Probability](./probability).

Other chapters describe the same tools from the outside. [Security fundamentals](../software-engineering/security-fundamentals#cryptography-you-will-actually-use) says what each cryptographic tool guarantees and how to store passwords, and [HTTP and TLS](../concurrency-networking/http-and-tls#tls-making-the-channel-trustworthy) shows the handshake that uses them. Neither says why any of it works. That is the job here: why two strangers can agree on a secret in public, why knowing $n = pq$ does not reveal $p$ and $q$, and why a 256-bit elliptic curve key is trusted as much as a 3072-bit RSA key.

**A warning that applies to every line of code below.** The code in this chapter exists so that you can watch the mathematics run. It is not safe to use for protecting anything. It leaks secrets through timing, it uses a predictable random number generator, its numbers are too small, and "textbook RSA" as written here is insecure even with large numbers. Real systems must use a vetted library and standard parameter sizes, as [Security fundamentals](../software-engineering/security-fundamentals#cryptography-you-will-actually-use) insists. The traps section returns to this.

**Course map.** The first half overlaps the number theory units of [CS 2305](../coursework/cs-2305-discrete-math-i#number-theory) and [CS 3305](../coursework/cs-3305-discrete-math-ii#number-theory), which are compact exam reviews of the same definitions. This chapter derives the results they state.

## Divisibility and primes

For integers $a$ and $d$ with $d \ne 0$, we say $d$ **divides** $a$, written $d \mid a$, when $a = dk$ for some integer $k$. So $3 \mid 12$, $7 \nmid 12$, and every nonzero integer divides 0. Two facts follow straight from the definition and get used constantly:

- If $d \mid a$ and $d \mid b$, then $d \mid (xa + yb)$ for any integers $x$ and $y$. A common divisor of two numbers divides every combination of them.
- If $d \mid a$ and $a \mid b$, then $d \mid b$.

When $d$ does not divide $a$ there is something left over, and the next statement pins it down.

**The division algorithm.** For any integer $a$ and any integer $d > 0$ there is exactly one pair of integers $q$ (the quotient) and $r$ (the remainder) with

$$
a = qd + r, \qquad 0 \le r < d.
$$

Why it exists: among the numbers $a - qd$ pick the smallest one that is not negative. If it were $d$ or more, subtracting one more $d$ would give a smaller non-negative one. Why it is unique: if $a = qd + r = q'd + r'$ then $d$ divides $r - r'$, and two numbers in the range $0$ to $d - 1$ differ by less than $d$, so $r = r'$. We write $r = a \bmod d$. Python's `divmod(a, d)` returns exactly this pair for positive $d$, including for negative $a$: `divmod(-17, 5)` is `(-4, 3)`.

A **prime** is an integer greater than 1 whose only positive divisors are 1 and itself. An integer greater than 1 that is not prime is called **composite**. The primes are the atoms of multiplication:

**The fundamental theorem of arithmetic.** Every integer greater than 1 can be written as a product of primes, and the product is unique apart from the order of the factors. For example $360 = 2^3 \cdot 3^2 \cdot 5$ and there is no other way.

Existence is a [strong induction](./discrete-math#strong-induction): if $n$ is prime we are done, and otherwise $n = ab$ with both factors smaller, each of which factors by the induction hypothesis. Uniqueness is the deep half. It needs the fact that a prime dividing a product must divide one of the factors, which is proved [below](#the-extended-algorithm-and-bezout-s-identity) once Euclid's algorithm is in hand.

There are infinitely many primes. If $p_1, \dots, p_k$ were all of them, the number $p_1 p_2 \cdots p_k + 1$ would leave remainder 1 when divided by each, so its prime factors would be missing from the list.

```python
import hashlib
import hmac
import math
import random


def factorize(n):
    """Prime factorization by trial division, as {prime: exponent}. O(sqrt(n)) divisions."""
    factors = {}
    d = 2
    while d * d <= n:
        while n % d == 0:
            factors[d] = factors.get(d, 0) + 1
            n //= d
        d += 1
    if n > 1:                      # whatever is left has no divisor up to its square root: it is prime
        factors[n] = factors.get(n, 0) + 1
    return factors


assert divmod(17, 5) == (3, 2) and divmod(-17, 5) == (-4, 3)
assert factorize(360) == {2: 3, 3: 2, 5: 1}
assert factorize(97) == {97: 1}
assert factorize(2 * 3 * 5 * 7 * 11 * 13 + 1) == {59: 1, 509: 1}   # not prime itself, but its factors are new primes


def test_factorize_multiplies_back():
    for n in range(2, 3000):
        product = 1
        for p, k in factorize(n).items():
            assert factorize(p) == {p: 1}          # every listed factor is prime
            product *= p ** k
        assert product == n
```

Notice the asymmetry already. Multiplying the primes back together is instant. Finding them took a loop of about $\sqrt{n}$ steps, and for a number with 600 digits $\sqrt{n}$ has 300 digits. Better factoring methods exist, but none is fast, and that gap is what RSA is built on.

## The Euclidean algorithm

The **greatest common divisor** $\gcd(a, b)$ is the largest integer that divides both $a$ and $b$. Two integers are called **coprime** when their gcd is 1. You could compute a gcd by factoring both numbers, but factoring is the slow thing. Euclid's method avoids it completely.

### Why the remainder trick works

The whole algorithm is one identity:

$$
\gcd(a, b) = \gcd(b, a \bmod b).
$$

Write $a = qb + r$. Any number that divides both $a$ and $b$ also divides $r = a - qb$, by the combination rule above. Any number that divides both $b$ and $r$ also divides $a = qb + r$. So the pair $(a, b)$ and the pair $(b, r)$ have exactly the same set of common divisors, and therefore the same greatest one. Repeat until the remainder is 0, and use $\gcd(g, 0) = g$.

Take $a = 1071$ and $b = 462$:

$$
\begin{aligned}
1071 &= 2 \cdot 462 + 147 \\
462 &= 3 \cdot 147 + 21 \\
147 &= 7 \cdot 21 + 0
\end{aligned}
$$

The last nonzero remainder is the answer: $\gcd(1071, 462) = 21$.

There is a picture of this. Take a $1071 \times 462$ rectangle and cut off the largest squares that fit, then do the same to the strip that is left. A square tile fits the whole rectangle exactly when its side divides both dimensions, and the final, smallest squares are the largest such tile.

<figure>
<svg viewBox="0 0 360 186" width="360" role="img" aria-label="A 1071 by 462 rectangle cut into two squares of side 462, then three squares of side 147, then seven squares of side 21">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="34" y="20" width="321.3" height="138.6"/>
    <path d="M172.6 20 L172.6 158.6 M311.2 20 L311.2 158.6"/>
    <path d="M311.2 64.1 L355.3 64.1 M311.2 108.2 L355.3 108.2 M311.2 152.3 L355.3 152.3"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="0.8">
    <path d="M317.5 152.3 L317.5 158.6 M323.8 152.3 L323.8 158.6 M330.1 152.3 L330.1 158.6 M336.4 152.3 L336.4 158.6 M342.7 152.3 L342.7 158.6 M349 152.3 L349 158.6"/>
  </g>
  <rect x="311.2" y="152.3" width="44.1" height="6.3" fill="currentColor" fill-opacity="0.25" stroke="none"/>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="194" y="14">1071</text>
    <text x="16" y="94">462</text>
    <text x="103" y="94">462 × 462</text>
    <text x="242" y="94">462 × 462</text>
    <text x="333" y="46" font-size="12">147</text>
    <text x="333" y="90" font-size="12">147</text>
    <text x="333" y="134" font-size="12">147</text>
    <text x="355" y="178" font-size="12" text-anchor="end">last strip: seven 21 × 21 squares, so gcd = 21</text>
  </g>
</svg>
<figcaption>Euclid's algorithm as tiling. Two 462-squares leave a 147-wide strip, three 147-squares leave a 21-tall strip, and seven 21-squares finish it exactly.</figcaption>
</figure>

### Why it is fast: the Fibonacci worst case

Each step replaces $(a, b)$ by $(b, a \bmod b)$. How many steps can that take?

A quick bound first. If $b \le a/2$ then $a \bmod b < b \le a/2$. If $b > a/2$ then $a \bmod b = a - b < a/2$. Either way the remainder is less than half of $a$, so after two steps the larger number has at least halved. That gives at most about $2 \log_2 a$ steps.

The exact worst case is prettier. The algorithm is slowest when every quotient is 1, because then each step subtracts as little as possible. Running the recurrence backwards with all quotients equal to 1 means each number is the sum of the next two, which is the definition of the [Fibonacci numbers](./discrete-math#linear-recurrences-fibonacci) $F_1 = F_2 = 1$, $F_{k+2} = F_{k+1} + F_k$.

**Claim (Lamé, 1844).** If $a > b \ge 1$ and Euclid's algorithm takes $k$ steps on $(a, b)$, then $a \ge F_{k+2}$ and $b \ge F_{k+1}$.

Proof by induction on $k$. One step needs $b \ge 1 = F_2$ and $a \ge 2 = F_3$. If $(a, b)$ takes $k \ge 2$ steps, then the first step produces $(b, r)$ with $b > r \ge 1$, which takes $k - 1$ steps, so $b \ge F_{k+1}$ and $r \ge F_k$ by the hypothesis. And $a = qb + r \ge b + r \ge F_{k+1} + F_k = F_{k+2}$.

Since $F_k$ grows like $1.618^k$, the number of steps is at most about $1.44 \log_2 b$: **$O(\log \min(a, b))$ divisions and $O(1)$ extra space**. Two numbers with 600 digits each need a few thousand steps, not $10^{300}$.

```python
def euclid_gcd(a, b):
    while b:
        a, b = b, a % b
    return a


def euclid_steps(a, b):
    steps = 0
    while b:
        a, b = b, a % b
        steps += 1
    return steps


assert euclid_gcd(1071, 462) == 21 and euclid_steps(1071, 462) == 3
assert euclid_gcd(17, 5) == 1 and euclid_gcd(12, 0) == 12


def test_euclid_matches_library_and_lame_bound():
    fib = [0, 1, 1]
    while len(fib) < 40:
        fib.append(fib[-1] + fib[-2])
    for a in range(1, 300):
        for b in range(1, a):
            assert euclid_gcd(a, b) == math.gcd(a, b)
            k = euclid_steps(a, b)
            assert a >= fib[k + 2] and b >= fib[k + 1]          # Lame's claim
    for k in range(1, 30):                                      # consecutive Fibonacci numbers meet the bound
        assert euclid_steps(fib[k + 2], fib[k + 1]) == k
```

### The extended algorithm and Bezout's identity

Euclid's algorithm computes more than it admits. Every remainder it produces is a combination of the two original numbers, and keeping track of the coefficients proves one of the most useful facts in the subject.

**Bezout's identity.** For any integers $a$ and $b$, not both zero, there are integers $s$ and $t$ with

$$
sa + tb = \gcd(a, b).
$$

By hand, run the algorithm forwards and then substitute backwards. From the example, the second line gives $21 = 462 - 3 \cdot 147$, and the first gives $147 = 1071 - 2 \cdot 462$. Substituting:

$$
21 = 462 - 3 \cdot (1071 - 2 \cdot 462) = 7 \cdot 462 - 3 \cdot 1071.
$$

So $s = -3$, $t = 7$. Check: $-3213 + 3234 = 21$.

The **extended Euclidean algorithm** does the same bookkeeping forwards. It keeps, next to each remainder $r$, a pair $(s, t)$ with $r = sa + tb$. The starting rows are $a = 1 \cdot a + 0 \cdot b$ and $b = 0 \cdot a + 1 \cdot b$, and each new row is the row two back minus $q$ times the previous row, exactly as the remainders are.

| Remainder $r$ | Quotient $q$ | $s$ | $t$ |
|---|---|---|---|
| 1071 | | 1 | 0 |
| 462 | | 0 | 1 |
| 147 | 2 | 1 | $-2$ |
| 21 | 3 | $-3$ | 7 |
| 0 | 7 | | |

The invariant "$r = sa + tb$ on every row" holds for the first two rows and is preserved by subtracting a multiple of one row from another, so it holds for the last nonzero row, which is the gcd.

```python
def ext_gcd(a, b):
    """Returns (g, s, t) with g = gcd(a, b) = s*a + t*b. O(log min(a, b)) divisions."""
    old_r, r = a, b
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    return old_r, old_s, old_t


assert ext_gcd(1071, 462) == (21, -3, 7)


def test_bezout_identity():
    rng = random.Random(1)
    for _ in range(2000):
        a, b = rng.randrange(1, 10**12), rng.randrange(1, 10**12)
        g, s, t = ext_gcd(a, b)
        assert g == math.gcd(a, b) and s * a + t * b == g
```

Bezout's identity pays off immediately.

**Euclid's lemma.** If a prime $p$ divides $ab$, then $p$ divides $a$ or $p$ divides $b$. Suppose $p \nmid a$. Then $\gcd(p, a) = 1$, since the only divisors of $p$ are 1 and $p$. So $sp + ta = 1$ for some $s, t$. Multiply by $b$: $spb + tab = b$. Both terms on the left are divisible by $p$ (the second because $p \mid ab$), so $p \mid b$.

That lemma is what makes prime factorizations unique: if two products of primes are equal, any prime on the left divides the product on the right, so it divides (and therefore equals) one of the primes there. Cancel it and repeat. The lemma is false for composites: 6 divides $4 \cdot 9$ but divides neither 4 nor 9.

## Modular arithmetic

### Arithmetic on a clock

Five hours after 9 o'clock it is 2 o'clock. A clock keeps only the remainder after dividing by 12, and [congruence](./discrete-math#modular-arithmetic-in-one-page) is the notation for that: $a \equiv b \pmod{m}$ means $m \mid (a - b)$, which is the same as saying $a$ and $b$ leave the same remainder when divided by $m$. So $14 \equiv 2 \pmod{12}$.

<figure>
<svg viewBox="0 0 360 180" width="360" role="img" aria-label="A clock face numbered 0 to 11 with an arrow from 9 moving 5 steps clockwise to 2">
  <defs><marker id="nt-arrow-clock" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <circle cx="90" cy="90" r="68"/>
    <path d="M14 90 A76 76 0 0 1 148.2 41.1" marker-end="url(#nt-arrow-clock)"/>
    <circle cx="34" cy="90" r="10" stroke-width="1"/>
    <circle cx="138.5" cy="62" r="10" stroke-width="1"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="90" y="38">0</text><text x="118" y="45.5">1</text><text x="138.5" y="66.5">2</text>
    <text x="146" y="94.5">3</text><text x="138.5" y="122.5">4</text><text x="118" y="143">5</text>
    <text x="90" y="150.5">6</text><text x="62" y="143">7</text><text x="41.5" y="122.5">8</text>
    <text x="34" y="94.5">9</text><text x="41.5" y="66.5">10</text><text x="62" y="45.5">11</text>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="start">
    <text x="190" y="62">start at 9, move 5 steps</text>
    <text x="190" y="86">9 + 5 = 14 = 1 · 12 + 2</text>
    <text x="190" y="110">so 9 + 5 ≡ 2 (mod 12)</text>
    <text x="190" y="134" font-size="12">the lap count is forgotten</text>
  </g>
</svg>
<figcaption>Arithmetic modulo 12. Only the position on the dial matters, not how many times you went round.</figcaption>
</figure>

Congruence modulo $m$ sorts the integers into $m$ bins. A **congruence class** is the set of all integers that leave a given remainder modulo $m$: for $m = 12$, the class of 2 is $\{\dots, -10, 2, 14, 26, \dots\}$. We name each class by its remainder, and the set of classes is written $\mathbb{Z}_m = \{0, 1, \dots, m - 1\}$.

### Why addition and multiplication are well defined

To add two classes, pick any member of each, add them, and see which class the answer lands in. For this to make sense the result must not depend on which members you picked. It does not. Suppose $a' \equiv a$ and $b' \equiv b$, so $a' = a + km$ and $b' = b + lm$. Then

$$
\begin{aligned}
a' + b' &= (a + b) + (k + l)m, \\
a'b' &= ab + (al + bk + klm)m.
\end{aligned}
$$

Both differ from the unprimed versions by a multiple of $m$. So sums and products of congruent numbers are congruent, which is the "reduce at any time" rule from the earlier chapter, now with its reason. Subtraction works the same way. This is also why a computation with enormous intermediate values can be done entirely with numbers below $m$.

Division is the exception, and so is reducing an exponent. $2 \cdot 3 \equiv 2 \cdot 0 \pmod{6}$ but you cannot cancel the 2, and $2^{5} \not\equiv 2^{5 \bmod 3} \pmod{3}$ in general. Both get their own rules below.

### Fast modular exponentiation

Cryptography needs $b^e \bmod m$ where $e$ has hundreds of digits. Multiplying $b$ by itself $e$ times is hopeless, and computing $b^e$ first is worse, since the result would not fit in the universe. **Repeated squaring** fixes both: square to get $b, b^2, b^4, b^8, \dots$, reducing modulo $m$ after each step, and multiply together the powers that correspond to the 1 bits in the binary form of $e$.

For $3^{13} \bmod 17$: $13$ is `1101` in binary, so $3^{13} = 3^8 \cdot 3^4 \cdot 3^1$.

$$
3^1 = 3, \quad 3^2 = 9, \quad 3^4 = 81 \equiv 13, \quad 3^8 \equiv 13^2 = 169 \equiv 16 \pmod{17}
$$

Then $3^{13} \equiv 16 \cdot 13 \cdot 3 = 624 \equiv 12 \pmod{17}$. Three squarings and two multiplications, not twelve multiplications.

The loop reads the exponent from its lowest bit upward with the shift and mask idioms from [Bit manipulation](../dsa/bit-manipulation#working-with-a-single-bit). It performs at most $2 \log_2 e$ multiplications of numbers smaller than $m$, so **$O(\log e)$ multiplications and $O(1)$ extra numbers stored**. With schoolbook multiplication an $n$-bit modular multiplication costs $O(n^2)$ bit operations, so an $n$-bit exponent costs $O(n^3)$.

```python
def power_mod(base, exponent, modulus):
    """base**exponent mod modulus by repeated squaring. Same result as pow(base, exponent, modulus)."""
    result = 1 % modulus
    base %= modulus
    while exponent > 0:
        if exponent & 1:                 # lowest bit set: this power of two is part of the exponent
            result = result * base % modulus
        base = base * base % modulus     # base, base^2, base^4, base^8, ...
        exponent >>= 1
    return result


assert power_mod(3, 13, 17) == 12


def test_power_mod_against_builtin():
    rng = random.Random(2)
    for _ in range(500):
        b, e, m = rng.randrange(10**30), rng.randrange(10**30), rng.randrange(1, 10**30)
        assert power_mod(b, e, m) == pow(b, e, m)
```

Python's built-in three-argument `pow` does the same thing and is what the rest of the chapter uses.

### Modular inverses

A **modular inverse** of $a$ modulo $m$ is a number $x$ with $ax \equiv 1 \pmod{m}$; it is written $a^{-1}$. "Dividing by $a$" modulo $m$ means multiplying by $a^{-1}$.

**An inverse of $a$ modulo $m$ exists exactly when $\gcd(a, m) = 1$.** Both directions come from Bezout:

- If $\gcd(a, m) = 1$, there are $s, t$ with $sa + tm = 1$. Reduce modulo $m$: the $tm$ term vanishes and $sa \equiv 1$. So $s$ is the inverse, and the extended Euclidean algorithm computes it.
- If $ax \equiv 1 \pmod{m}$, then $ax - km = 1$ for some $k$. Any common divisor of $a$ and $m$ divides the left side, so it divides 1.

The inverse is unique modulo $m$: if $x$ and $y$ are both inverses, then $x \equiv x(ay) = (xa)y \equiv y$.

By hand, the inverse of 17 modulo 43. Forwards:

$$
43 = 2 \cdot 17 + 9, \qquad 17 = 1 \cdot 9 + 8, \qquad 9 = 1 \cdot 8 + 1
$$

Backwards: $1 = 9 - 8 = 9 - (17 - 9) = 2 \cdot 9 - 17 = 2 \cdot (43 - 2 \cdot 17) - 17 = 2 \cdot 43 - 5 \cdot 17$. So $17 \cdot (-5) \equiv 1$, and $-5 \equiv 38 \pmod{43}$. Check: $17 \cdot 38 = 646 = 15 \cdot 43 + 1$.

### Solving linear congruences

To solve $ax \equiv b \pmod{m}$, let $g = \gcd(a, m)$.

- If $g = 1$, multiply both sides by $a^{-1}$: the unique solution is $x \equiv a^{-1} b$.
- If $g \nmid b$, there is no solution, because $ax - km$ is always a multiple of $g$ and $b$ is not.
- If $g \mid b$, divide everything by $g$ to get $\frac{a}{g} x \equiv \frac{b}{g} \pmod{\frac{m}{g}}$, which now has coprime coefficient and modulus and one solution $x_0$ modulo $m/g$. Modulo the original $m$ that is $g$ solutions: $x_0, x_0 + \frac{m}{g}, \dots$

Example: $6x \equiv 4 \pmod{10}$. Here $g = 2$ divides 4, so reduce to $3x \equiv 2 \pmod{5}$. The inverse of 3 modulo 5 is 2, so $x \equiv 4 \pmod{5}$, giving $x = 4$ and $x = 9$ modulo 10. And $6x \equiv 3 \pmod{10}$ has no solution: the left side is always even.

```python
def mod_inverse(a, m):
    """The x in [0, m) with a*x = 1 (mod m). Raises if gcd(a, m) != 1."""
    g, s, _ = ext_gcd(a % m, m)
    if g != 1:
        raise ValueError("no inverse: gcd(a, m) is not 1")
    return s % m


def solve_linear_congruence(a, b, m):
    """All x in [0, m) with a*x = b (mod m), in increasing order."""
    g = math.gcd(a, m)
    if b % g != 0:
        return []
    a, b, m_small = a // g, b // g, m // g
    x0 = (b * mod_inverse(a, m_small)) % m_small
    return [x0 + k * m_small for k in range(g)]


assert mod_inverse(17, 43) == 38
assert solve_linear_congruence(6, 4, 10) == [4, 9]
assert solve_linear_congruence(6, 3, 10) == []


def test_inverses_and_congruences_by_brute_force():
    for m in range(2, 60):
        for a in range(m):
            brute_inverse = [x for x in range(m) if a * x % m == 1]
            if math.gcd(a, m) == 1:
                assert brute_inverse == [mod_inverse(a, m)] == [pow(a, -1, m)]
            else:
                assert brute_inverse == []
            for b in range(m):
                assert solve_linear_congruence(a, b, m) == [x for x in range(m) if (a * x - b) % m == 0]
```

## Fermat, Euler and the totient

Exponents are the part of modular arithmetic that cryptography leans on hardest, and they obey a rule of their own: modulo $m$, the exponent can be reduced, but modulo a different number.

### Fermat's little theorem

**Theorem.** If $p$ is prime and $p \nmid a$, then $a^{p-1} \equiv 1 \pmod{p}$.

The proof is a rearrangement. Take $p = 7$ and $a = 3$, and multiply each of $1, 2, \dots, 6$ by 3:

$$
3, \; 6, \; 9, \; 12, \; 15, \; 18 \quad \equiv \quad 3, \; 6, \; 2, \; 5, \; 1, \; 4 \pmod{7}
$$

The same six numbers come back in a different order. That is not luck. Multiplying by $a$ never produces 0 (Euclid's lemma: $p \nmid a$ and $p \nmid x$ imply $p \nmid ax$), and it never sends two different numbers to the same place, because $ax \equiv ay$ can be multiplied by $a^{-1}$ to give $x \equiv y$. A map from a finite set to itself that never collides is a rearrangement of the set.

Now multiply the list together in both orders. The product of $a \cdot 1, a \cdot 2, \dots, a \cdot (p-1)$ is $a^{p-1} (p-1)!$, and it is congruent to the product of the rearranged list, which is $(p-1)!$:

$$
a^{p-1} \, (p-1)! \equiv (p-1)! \pmod{p}
$$

Each of $1, \dots, p-1$ is coprime to $p$, so $(p-1)!$ has an inverse. Multiply both sides by it and the theorem is what remains.

Two consequences. First, exponents modulo a prime can be reduced modulo $p - 1$: $2^{1000} \bmod 13$ is $2^{1000 \bmod 12} = 2^4 = 16 \equiv 3$. Second, $a^{p-2}$ is the inverse of $a$ modulo $p$, since $a \cdot a^{p-2} = a^{p-1} \equiv 1$. That gives a one-line inverse, `pow(a, p - 2, p)`, used at the [end of the chapter](#number-theory-elsewhere-in-computing).

### Euler's totient and Euler's theorem

For a composite modulus the same argument works if you restrict attention to the numbers that have inverses.

**Euler's totient function** $\varphi(n)$ is the number of integers in $1, \dots, n$ that are coprime to $n$. For $n = 10$ those are $1, 3, 7, 9$, so $\varphi(10) = 4$. For a prime, everything from 1 to $p - 1$ qualifies, so $\varphi(p) = p - 1$.

**Euler's theorem.** If $\gcd(a, n) = 1$, then $a^{\varphi(n)} \equiv 1 \pmod{n}$.

The proof is the rearrangement argument again, run on the $\varphi(n)$ numbers coprime to $n$. Multiplying by $a$ keeps a number coprime to $n$ (a product of two invertible numbers is invertible) and never collides, so it rearranges that set. Multiply the set together both ways, cancel the product (it is invertible), and $a^{\varphi(n)} \equiv 1$ is left. Fermat's theorem is the special case $n = p$.

Example: $7^{222} \bmod 10$. Since $\varphi(10) = 4$ and $222 = 55 \cdot 4 + 2$, the answer is $7^2 = 49 \equiv 9$.

### Computing the totient from the factorization

Two facts give a formula.

- For a prime power, the numbers up to $p^k$ that are *not* coprime to it are the multiples of $p$, and there are $p^{k-1}$ of them. So $\varphi(p^k) = p^k - p^{k-1} = p^k (1 - \frac{1}{p})$.
- If $\gcd(m, n) = 1$ then $\varphi(mn) = \varphi(m) \varphi(n)$. This comes from the Chinese remainder theorem and is proved in the [next section](#the-chinese-remainder-theorem).

Together, for $n = p_1^{k_1} \cdots p_r^{k_r}$:

$$
\varphi(n) = n \prod_{i=1}^{r} \left(1 - \frac{1}{p_i}\right)
$$

So $\varphi(360) = 360 \cdot \frac{1}{2} \cdot \frac{2}{3} \cdot \frac{4}{5} = 96$. The case that matters most later is a product of two different primes: $\varphi(pq) = (p-1)(q-1)$.

Read that formula as a statement about difficulty. With the factorization, $\varphi(n)$ is one line. Without it, nobody knows a way to compute $\varphi(n)$ that is easier than factoring $n$. In fact for $n = pq$, knowing $\varphi(n)$ gives the factors: $p + q = n - \varphi(n) + 1$ and $pq = n$, so $p$ and $q$ are the roots of a quadratic. RSA hides its private key behind exactly this.

```python
def totient(n):
    """Euler's phi from the prime factorization. Cost is dominated by factoring: O(sqrt(n))."""
    result = n
    for p in factorize(n):
        result = result // p * (p - 1)
    return result


assert sorted(3 * x % 7 for x in range(1, 7)) == [1, 2, 3, 4, 5, 6]     # the rearrangement
assert pow(2, 1000, 13) == pow(2, 1000 % 12, 13) == 3
assert totient(10) == 4 and totient(360) == 96 and totient(11 * 23) == 10 * 22
assert pow(7, 222, 10) == 9


def test_totient_and_euler_theorem():
    for n in range(1, 400):
        units = [a for a in range(1, n + 1) if math.gcd(a, n) == 1]
        assert totient(n) == len(units)
        for a in units:
            assert pow(a, totient(n), n) == 1 % n
    for p in (5, 7, 11, 13, 101):
        for a in range(1, p):
            assert pow(a, p - 1, p) == 1 and a * pow(a, p - 2, p) % p == 1


def test_phi_reveals_the_factors_of_a_semiprime():
    p, q = 1009, 2003
    n, phi = p * q, (p - 1) * (q - 1)
    total = n - phi + 1                                  # p + q
    root = math.isqrt(total * total - 4 * n)             # p - q, up to sign
    assert {(total - root) // 2, (total + root) // 2} == {p, q}
```

## The Chinese remainder theorem

A number modulo 15 can be described by two smaller pieces of information: its remainder modulo 3 and its remainder modulo 5. The Chinese remainder theorem says this description loses nothing.

**Theorem.** Let $m_1, m_2, \dots, m_k$ be pairwise coprime and $M = m_1 m_2 \cdots m_k$. For any remainders $a_1, \dots, a_k$ the system

$$
x \equiv a_1 \pmod{m_1}, \quad x \equiv a_2 \pmod{m_2}, \quad \dots, \quad x \equiv a_k \pmod{m_k}
$$

has a solution, and the solution is unique modulo $M$.

**Constructive proof for two moduli.** Every solution of the first congruence has the form $x = a_1 + m_1 t$. Substitute into the second: $a_1 + m_1 t \equiv a_2 \pmod{m_2}$, that is, $m_1 t \equiv a_2 - a_1 \pmod{m_2}$. Because $\gcd(m_1, m_2) = 1$, $m_1$ has an inverse modulo $m_2$ and this linear congruence has exactly one solution $t \equiv (a_2 - a_1) \, m_1^{-1} \pmod{m_2}$. So

$$
x = a_1 + m_1 \cdot \big( (a_2 - a_1) \, m_1^{-1} \bmod m_2 \big)
$$

works, and it lies between 0 and $m_1 m_2 - 1$ when $0 \le a_1 < m_1$. For uniqueness, if $x$ and $y$ both solve the system then $m_1$ and $m_2$ both divide $x - y$, and since they share no prime factor their product divides $x - y$. For more moduli, merge two congruences into one modulo $m_1 m_2$ and repeat; the merged modulus stays coprime to the rest.

**Worked example.** Find $x$ with $x \equiv 2 \pmod 3$, $x \equiv 3 \pmod 5$, $x \equiv 2 \pmod 7$.

- Merge the first two. $x = 2 + 3t$ with $3t \equiv 3 - 2 = 1 \pmod 5$. The inverse of 3 modulo 5 is 2, so $t = 2$ and $x = 8$. Now $x \equiv 8 \pmod{15}$.
- Merge with the third. $x = 8 + 15t$ with $15t \equiv 2 - 8 = -6 \equiv 1 \pmod 7$. Since $15 \equiv 1 \pmod 7$, $t = 1$ and $x = 23$.

Check: $23 = 7 \cdot 3 + 2 = 4 \cdot 5 + 3 = 3 \cdot 7 + 2$. The answer is $x \equiv 23 \pmod{105}$.

```python
def crt_pair(a1, m1, a2, m2):
    """The x in [0, m1*m2) with x = a1 (mod m1) and x = a2 (mod m2), for coprime m1 and m2."""
    t = ((a2 - a1) * mod_inverse(m1, m2)) % m2
    return a1 % m1 + m1 * t


def crt(residues, moduli):
    """Merge congruences two at a time. One extended-Euclid call per modulus."""
    x, m = 0, 1
    for a_i, m_i in zip(residues, moduli):
        x = crt_pair(x, m, a_i, m_i)
        m *= m_i
    return x


assert crt_pair(2, 3, 3, 5) == 8
assert crt([2, 3, 2], [3, 5, 7]) == 23


def test_crt_is_a_bijection():
    moduli = [4, 9, 5, 7]
    big = 4 * 9 * 5 * 7
    seen = set()
    for x in range(big):
        residues = [x % m for m in moduli]
        assert crt(residues, moduli) == x              # the remainders determine x
        seen.add(tuple(residues))
    assert len(seen) == big                            # and every combination of remainders occurs
```

### What the theorem is for

The map $x \mapsto (x \bmod m_1, x \bmod m_2)$ is a perfect dictionary between $\mathbb{Z}_{m_1 m_2}$ and pairs of remainders, and by the "well defined" argument it respects addition and multiplication: you can do arithmetic on the pairs, coordinate by coordinate, and translate back at the end. Three uses:

- **The totient is multiplicative.** $x$ is coprime to $m_1 m_2$ exactly when it is coprime to both $m_1$ and $m_2$, that is, when both coordinates of its pair are invertible. There are $\varphi(m_1) \varphi(m_2)$ such pairs, so $\varphi(m_1 m_2) = \varphi(m_1) \varphi(m_2)$. This fills the gap left in the last section.
- **Speeding up RSA.** A private-key operation modulo $n = pq$ can be done as two operations modulo $p$ and modulo $q$ on numbers half the size, then recombined. This is worked out [in the RSA section](#correctness-through-the-chinese-remainder-theorem).
- **Working modulo several small primes.** An exact integer answer that would need big-number arithmetic can be computed modulo a few machine-word primes, each computation cheap and independent, and reconstructed at the end as long as the product of the primes exceeds the answer. Computer algebra systems do this for determinants and polynomial arithmetic. The [last section](#number-theory-elsewhere-in-computing) reconstructs a 17-digit binomial coefficient from three remainders.

## Just enough group theory

Fermat, Euler and the rearrangement argument are all the same fact about a structure. Naming the structure makes the rest of the chapter, including elliptic curves, one idea used several times.

A **group** is a set with an operation that combines two elements into a third, where the operation is associative, there is an identity element that changes nothing, and every element has an inverse that takes it back to the identity. The integers under addition are a group. So is $\mathbb{Z}_m$ under addition modulo $m$.

Under multiplication, $\mathbb{Z}_m$ is not a group, because 0 has no inverse and neither does anything sharing a factor with $m$. Throw those out and what is left is one:

The **multiplicative group modulo $n$**, written $\mathbb{Z}_n^*$, is the set of numbers in $1, \dots, n - 1$ coprime to $n$, under multiplication modulo $n$. It has $\varphi(n)$ elements. It is closed because a product of invertible numbers is invertible, the identity is 1, and inverses exist by the Bezout argument.

When $n = p$ is prime, every nonzero remainder is coprime to $p$, so $\mathbb{Z}_p^* = \{1, \dots, p-1\}$ and every nonzero element has an inverse. A number system where you can add, subtract, multiply and divide by anything nonzero is called a **field**, and $\mathbb{Z}_p$ is one, often written $\mathbb{F}_p$. Modulo a composite this fails: in $\mathbb{Z}_6$, $2 \cdot 3 = 0$, so 2 cannot have an inverse. This is why cryptographic constructions that need division work modulo a prime.

### Order, generators and Lagrange's theorem

Take an element $a$ of a finite group and keep multiplying by it: $a, a^2, a^3, \dots$. The list must eventually repeat, and the first repeat is always a return to the identity. The **order** of an element $a$ is the smallest positive $k$ with $a^k$ equal to the identity.

In $\mathbb{Z}_{11}^*$, which has 10 elements:

| Element | Its powers | Order |
|---|---|---|
| 2 | 2, 4, 8, 5, 10, 9, 7, 3, 6, 1 | 10 |
| 3 | 3, 9, 5, 4, 1 | 5 |
| 10 | 10, 1 | 2 |

Every order in the table divides 10. That is a theorem.

**Lagrange's theorem (stated without proof).** In a finite group with $N$ elements, the order of every element divides $N$. More generally, the size of any subgroup divides $N$.

Lagrange's theorem contains Euler's: the group $\mathbb{Z}_n^*$ has $\varphi(n)$ elements, the order $k$ of $a$ divides $\varphi(n)$, so $a^{\varphi(n)} = (a^k)^{\varphi(n)/k} = 1$. It also explains the rule for exponents: $a^x$ depends only on $x$ modulo the order of $a$.

The element 2 in the table visits every member of the group. An element whose powers produce the whole group is called a **generator**, and a generator of $\mathbb{Z}_p^*$ is called a **primitive root** modulo $p$. Every prime has one (a theorem this chapter does not prove), so $\mathbb{Z}_p^*$ is always a single cycle of length $p - 1$. Not every group is: in $\mathbb{Z}_8^* = \{1, 3, 5, 7\}$ every element squares to 1, so nothing has order 4.

A generator turns multiplication into addition of exponents: if $x = g^i$ and $y = g^j$ then $xy = g^{i + j}$. Going from $i$ to $g^i$ is fast modular exponentiation. Going back from $g^i$ to $i$ is the hard problem that Diffie-Hellman rests on.

```python
def element_order(a, n):
    """Order of a in the multiplicative group mod n, by direct search. O(order) multiplications."""
    assert math.gcd(a, n) == 1
    k, x = 1, a % n
    while x != 1:
        x = x * a % n
        k += 1
    return k


def primitive_roots(p):
    return [g for g in range(1, p) if element_order(g, p) == p - 1]


assert [element_order(a, 11) for a in (2, 3, 10)] == [10, 5, 2]
assert primitive_roots(11) == [2, 6, 7, 8]
assert all(x * x % 8 == 1 for x in (1, 3, 5, 7))                 # mod 8 has no generator


def test_lagrange_for_units():
    for n in range(2, 200):
        for a in range(1, n):
            if math.gcd(a, n) == 1:
                assert totient(n) % element_order(a, n) == 0
    for p in (3, 5, 7, 11, 13, 17, 19, 23, 101):
        assert len(primitive_roots(p)) == totient(p - 1) > 0     # every prime has primitive roots
```

## Primality: finding large primes

RSA needs two secret primes of a thousand bits or more each. Where do they come from? Nobody has a formula for primes. The method is: pick a random odd number of the right size, test whether it is prime, and repeat until one passes. That needs two things to be true: primes must be common enough, and the test must be fast.

### Trial division and the density of primes

**Trial division** tests $n$ by trying every possible divisor up to $\sqrt{n}$. It is enough to stop there, because if $n = ab$ then the smaller factor is at most $\sqrt{n}$. It takes $O(\sqrt{n})$ divisions, which is fine for a 12-digit number and impossible for a 300-digit one: the running time is exponential in the *number of digits*, which is the true input size.

How common are primes?

**The prime number theorem (stated).** Let $\pi(x)$ be the number of primes up to $x$. Then $\pi(x)$ is approximately $x / \ln x$, in the sense that the ratio of the two tends to 1.

So near $x$, about one number in $\ln x$ is prime. For a 1024-bit number, $\ln 2^{1024} = 1024 \ln 2 \approx 710$. One in 710 random 1024-bit numbers is prime, or one in 355 if you only try odd ones. A few hundred attempts is nothing for a computer, provided each attempt is cheap.

```python
def is_prime_trial(n):
    """Deterministic. O(sqrt(n)) divisions."""
    if n < 2:
        return False
    d = 2
    while d * d <= n:
        if n % d == 0:
            return False
        d += 1
    return True


def primes_below(limit):
    """Sieve of Eratosthenes. O(limit log log limit) time, O(limit) space."""
    sieve = bytearray([1]) * limit
    sieve[0:2] = b"\x00\x00"
    for i in range(2, math.isqrt(limit) + 1):
        if sieve[i]:
            sieve[i * i::i] = bytearray(len(range(i * i, limit, i)))
    return [i for i in range(limit) if sieve[i]]


PRIMES_BELOW_MILLION = primes_below(10**6)
assert PRIMES_BELOW_MILLION[:8] == [2, 3, 5, 7, 11, 13, 17, 19]
assert len(PRIMES_BELOW_MILLION) == 78498
assert 1.0 < 78498 / (10**6 / math.log(10**6)) < 1.1      # pi(x) is close to x / ln x
assert all(is_prime_trial(p) for p in PRIMES_BELOW_MILLION[:2000])
```

### The Fermat test and Carmichael numbers

Fermat's little theorem gives a property every prime has: $a^{n-1} \equiv 1 \pmod{n}$ for every $a$ not divisible by $n$. Turn it around into a test. Pick some $a$ and compute $a^{n-1} \bmod n$, which is fast. If the result is not 1, then $n$ is certainly composite, and you know that without knowing any factor. For example $2^{90} \bmod 91 = 64$, so 91 is composite.

If the result is 1, $n$ might be prime, or $a$ might just be an unlucky choice. For most composites a few random bases would settle it, because at least half of the coprime bases expose such a number. But there are composites that fool the test for every base coprime to them. A **Carmichael number** is a composite $n$ with $a^{n-1} \equiv 1 \pmod{n}$ for every $a$ coprime to $n$. The smallest is $561 = 3 \cdot 11 \cdot 17$, and there are infinitely many (Alford, Granville and Pomerance, 1994). The Fermat test alone is not good enough.

### Miller-Rabin

The fix uses a second property of primes. Modulo a prime $p$, the equation $x^2 \equiv 1$ has only the solutions $x \equiv 1$ and $x \equiv -1$. Reason: $p$ divides $x^2 - 1 = (x - 1)(x + 1)$, so by Euclid's lemma it divides one of the two factors. Modulo a composite there are usually other square roots of 1: modulo 15, $4^2 = 16 \equiv 1$. Finding one proves compositeness.

Now combine the two properties. Let $n$ be odd and write $n - 1 = 2^s d$ with $d$ odd. For a base $a$, look at the sequence

$$
a^{d}, \; a^{2d}, \; a^{4d}, \; \dots, \; a^{2^s d} = a^{n-1} \pmod{n}
$$

in which each term is the square of the one before. If $n$ is prime, the last term is 1 by Fermat. Walk backwards from it: each term is a square root of the next, so as long as the next one is 1, this one must be $1$ or $-1$. Therefore the sequence either starts at 1, or contains a $-1$ somewhere before the end (after which everything is 1). A base $a$ for which neither happens proves that $n$ is composite. Such a base is called a **witness**.

Try the Carmichael number 561 with $a = 2$. Here $560 = 2^4 \cdot 35$, and the sequence is

$$
2^{35} \equiv 263, \quad 2^{70} \equiv 166, \quad 2^{140} \equiv 67, \quad 2^{280} \equiv 1, \quad 2^{560} \equiv 1 \pmod{561}.
$$

It does not start at 1, and the 1 at $2^{280}$ is preceded by 67, not by $-1 \equiv 560$. So 67 is a square root of 1 that is neither $1$ nor $-1$, and 561 is composite. The Fermat test saw only the final 1.

**The error bound.** For an odd composite $n$, at most one quarter of the bases $a$ in $1, \dots, n - 1$ fail to be witnesses (Rabin, 1980; this chapter states the bound without proving it). So one round with a random base wrongly reports "probably prime" with probability at most $\frac{1}{4}$, and $k$ independent rounds with probability at most $4^{-k}$. A prime is never reported composite. This is a [Monte Carlo algorithm with one-sided error](../dsa/randomized-algorithms#one-sided-error-and-amplification): "composite" is always right, and the chance of a wrong "prime" can be pushed below the chance of a hardware fault by repeating. Forty rounds give at most $2^{-80}$.

Each round is one modular exponentiation: $O(\log n)$ multiplications, so **$O(k \log n)$ multiplications for $k$ rounds and $O(1)$ extra space**.

```python
def is_strong_probable_prime(n, a):
    """One Miller-Rabin round for odd n > 2: False means a is a witness that n is composite."""
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    x = pow(a, d, n)
    if x == 1 or x == n - 1:
        return True
    for _ in range(s - 1):
        x = x * x % n
        if x == n - 1:
            return True
    return False


def miller_rabin(n, rounds=40, rng=None):
    """Probabilistic primality test. Wrong with probability at most 4**-rounds, and only for composites."""
    rng = rng or random.Random(0)
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):      # cheap filter, and handles small n
        if n % p == 0:
            return n == p
    return all(is_strong_probable_prime(n, rng.randrange(2, n - 1)) for _ in range(rounds))


assert pow(2, 90, 91) == 64                                      # Fermat test: 91 is composite
assert all(pow(a, 560, 561) == 1 for a in range(1, 561) if math.gcd(a, 561) == 1)   # 561 fools it
assert [pow(2, 35 * 2**i, 561) for i in range(5)] == [263, 166, 67, 1, 1]
assert not is_strong_probable_prime(561, 2)
assert miller_rabin(2**127 - 1) and not miller_rabin(2**127 + 1)


def test_miller_rabin_against_trial_division():
    rng = random.Random(3)
    for n in range(1, 5000):
        assert miller_rabin(n, rng=rng) == is_prime_trial(n)


def test_at_most_a_quarter_of_bases_are_strong_liars():
    for n in range(9, 1200, 2):
        if not is_prime_trial(n):
            liars = sum(is_strong_probable_prime(n, a) for a in range(1, n))
            assert 4 * liars <= n - 1
```

### Generating a large random prime

Put the pieces together: draw a random odd number with the top bit set (so it has the intended size), reject it quickly if a small prime divides it, and otherwise run Miller-Rabin. By the prime number theorem the expected number of candidates is a few hundred for a 1024-bit prime. NIST's digital signature standard, FIPS 186-5 (2023), allows RSA primes to be generated this way, as probable primes checked with the Miller-Rabin test.

```python
def random_prime(bits, rng):
    """A random prime with exactly `bits` bits. Expected O(bits) candidates by the prime number theorem."""
    while True:
        candidate = rng.getrandbits(bits) | (1 << (bits - 1)) | 1     # force the top bit and oddness
        if miller_rabin(candidate, rng=rng):
            return candidate


def test_random_prime():
    rng = random.Random(4)        # a real key generator must use the operating system's secure randomness
    p = random_prime(256, rng)
    assert p.bit_length() == 256 and miller_rabin(p)
    assert pow(3, p - 1, p) == 1
    assert all(is_prime_trial(random_prime(20, rng)) for _ in range(50))
```

The seeded `random.Random` makes the examples reproducible, and it is exactly what must not be used for real keys. A generator whose output can be predicted produces primes that can be predicted. Real code draws from the operating system's secure source, which in Python is the `secrets` module ([Security fundamentals](../software-engineering/security-fundamentals#randomness-and-keys)).

## One-way functions and the hard problems

Everything so far has been easy: gcds, inverses, powers, primality tests and the Chinese remainder theorem all run in time polynomial in the number of digits. Public-key cryptography needs the opposite as well. A **one-way function** is a function that is cheap to compute and infeasible to invert on typical outputs. Two candidates come out of the last few sections.

- **Multiplication versus factoring.** Given primes $p$ and $q$, computing $n = pq$ is one multiplication. Given $n$, recovering $p$ and $q$ is the **factoring problem**.
- **Exponentiation versus discrete logarithm.** Given a prime $p$, a generator $g$ and an exponent $x$, computing $h = g^x \bmod p$ is repeated squaring. Given $p$, $g$ and $h$, recovering $x$ is the **discrete logarithm problem**. The name is by analogy with real logarithms, but the real one is easy because $g^x$ grows steadily; modulo $p$ the powers of $g$ jump around with no usable order (the powers of 2 modulo 11 were $2, 4, 8, 5, 10, 9, 7, 3, 6, 1$).

### What "hard" means

It does not mean "proved impossible". It means that after decades of public effort, nobody has published an algorithm that solves these problems in a reasonable time at the sizes in use. No proof exists that factoring is hard, and a proof that any one-way function exists would settle the [P versus NP](../dsa/np-hard) question as a side effect. The belief is empirical: many strong people have tried, and the best known methods are still far too slow.

"Far too slow" has numbers attached. The obvious attacks take time proportional to the size of the search space, about $\sqrt{n}$ for trial division and about $p$ for trying every exponent. Smarter attacks exist, and the sizes of keys are chosen against the smartest one known:

- For a discrete logarithm in *any* group with $N$ elements, there are generic methods that take about $\sqrt{N}$ steps. The baby-step giant-step method below is the simplest: write the unknown as $x = im + j$ with $m \approx \sqrt{N}$, tabulate $g^j$ for all $j$, and look for $h \cdot g^{-im}$ in the table.
- For factoring, and for discrete logarithms modulo a prime specifically, the **number field sieve** does much better than $\sqrt{N}$. Its running time is sub-exponential: slower than any polynomial in the number of digits, but much faster than $2^{\text{digits}}$. In 2020 a team used it to factor an 829-bit RSA modulus (the challenge number RSA-250).

```python
def discrete_log_bsgs(g, h, p):
    """Smallest x >= 0 with g**x = h (mod p), or None. About sqrt(p) time and space."""
    m = math.isqrt(p - 1) + 1
    baby = {}
    value = 1
    for j in range(m):                       # baby steps: g^0, g^1, ..., g^(m-1)
        baby.setdefault(value, j)
        value = value * g % p
    giant_step = pow(g, -m, p)               # multiply by g^(-m) to peel off m from the exponent
    gamma = h
    for i in range(m):
        if gamma in baby:
            return i * m + baby[gamma]
        gamma = gamma * giant_step % p
    return None


assert discrete_log_bsgs(5, 11, 23) == 9


def test_discrete_log_bsgs():
    for h in range(1, 23):                                    # 5 generates everything nonzero mod 23
        x = discrete_log_bsgs(5, h, 23)
        assert pow(5, x, 23) == h
        assert x == min(k for k in range(22) if pow(5, k, 23) == h)
    p = 1_000_003
    assert is_prime_trial(p)
    h = pow(2, 654_321, p)
    x = discrete_log_bsgs(2, h, p)                            # about 1000 steps, not a million
    assert pow(2, x, p) == h
    assert discrete_log_bsgs(10, 3, 11) is None               # 10 has order 2: its powers are only 10 and 1
```

### Security measured in bits

A scheme is said to have **$k$-bit security** when the best known attack needs about $2^k$ basic operations. A 128-bit symmetric key searched by brute force is the reference point: $2^{128}$ trials is far beyond all the computing power that exists.

Because the best attacks differ, the key sizes that reach a given level differ enormously. This table is from NIST Special Publication 800-57 (part 1, revision 5, 2020), Table 2, which lists sizes NIST considers comparable in strength.

| Security strength | Symmetric cipher | RSA modulus or DH prime | Elliptic curve group size |
|---|---|---|---|
| 112 bits | 3-key triple DES | 2048 bits | 224 to 255 bits |
| 128 bits | AES-128 | 3072 bits | 256 to 383 bits |
| 192 bits | AES-192 | 7680 bits | 384 to 511 bits |
| 256 bits | AES-256 | 15360 bits | 512 bits or more |

Read the columns as a statement about attacks. RSA and modular Diffie-Hellman need thousands of bits because the number field sieve exists. Elliptic curve groups need only twice the security level because, for well-chosen curves, nothing better than the generic $\sqrt{N}$ attack is known: $\sqrt{2^{256}} = 2^{128}$. The same NIST document treats 112-bit strength as acceptable for protecting data only through 2030, and FIPS 186-5 sets 2048 bits as the minimum RSA modulus. These numbers are recommendations that move over time, so check the current guidance and let your library's defaults choose.

## Diffie-Hellman key exchange

Two people who have never met want a shared secret key, and every message between them can be read by an eavesdropper. Diffie and Hellman showed in 1976 that this is possible. It is the first step of nearly every secure connection made today.

### The protocol

Everyone agrees, in public, on a prime $p$ and an element $g$ of large order modulo $p$.

1. Alice picks a secret number $a$ and sends $A = g^a \bmod p$.
2. Bob picks a secret number $b$ and sends $B = g^b \bmod p$.
3. Alice computes $B^a \bmod p$. Bob computes $A^b \bmod p$.

They get the same number, because exponents multiply and multiplication commutes:

$$
B^a = (g^b)^a = g^{ab} = (g^a)^b = A^b \pmod{p}.
$$

A small example with $p = 23$ and $g = 5$ (a primitive root of 23). Alice picks $a = 9$ and sends $A = 5^9 \bmod 23 = 11$. Bob picks $b = 13$ and sends $B = 5^{13} \bmod 23 = 21$. Alice computes $21^9 \bmod 23 = 17$ and Bob computes $11^{13} \bmod 23 = 17$.

<figure>
<svg viewBox="0 0 360 236" width="360" role="img" aria-label="Diffie-Hellman exchange: Alice sends A equals 11, Bob sends B equals 21, an eavesdropper sees both, and each side computes the shared secret 17">
  <defs><marker id="nt-arrow-dh" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M40 48 L40 205 M320 48 L320 205" stroke-opacity="0.5"/>
    <path d="M40 100 L318 100" marker-end="url(#nt-arrow-dh)"/>
    <path d="M320 140 L42 140" marker-end="url(#nt-arrow-dh)"/>
    <rect x="76" y="150" width="208" height="22" rx="4" stroke-dasharray="5 4" stroke-width="1"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="180" y="16">public: p = 23, g = 5</text>
    <text x="40" y="40" font-weight="600">Alice</text>
    <text x="320" y="40" font-weight="600">Bob</text>
    <text x="48" y="70" text-anchor="start" font-size="12">picks secret a = 9</text>
    <text x="312" y="70" text-anchor="end" font-size="12">picks secret b = 13</text>
    <text x="180" y="93">A = 5⁹ mod 23 = 11</text>
    <text x="180" y="133">B = 5¹³ mod 23 = 21</text>
    <text x="180" y="166" font-size="12">Eve sees p, g, A = 11, B = 21</text>
    <text x="48" y="196" text-anchor="start" font-size="12">21⁹ mod 23 = 17</text>
    <text x="312" y="196" text-anchor="end" font-size="12">11¹³ mod 23 = 17</text>
    <text x="180" y="226">both now hold the secret 17</text>
  </g>
</svg>
<figcaption>Diffie-Hellman with toy numbers. The secrets a and b never leave their owners, and the shared value 17 is never sent.</figcaption>
</figure>

```python
DH_P, DH_G = 23, 5
assert element_order(DH_G, DH_P) == 22                     # 5 is a primitive root of 23

alice_secret, bob_secret = 9, 13
alice_public = pow(DH_G, alice_secret, DH_P)               # sent in the clear
bob_public = pow(DH_G, bob_secret, DH_P)                   # sent in the clear
assert (alice_public, bob_public) == (11, 21)
assert pow(bob_public, alice_secret, DH_P) == pow(alice_public, bob_secret, DH_P) == 17

# With numbers this small, the eavesdropper just solves the discrete logarithm.
assert discrete_log_bsgs(DH_G, alice_public, DH_P) == alice_secret


def test_diffie_hellman_with_a_larger_prime():
    rng = random.Random(5)
    p = 2**127 - 1                       # a prime, still far too small for real use
    a, b = rng.randrange(2, p - 1), rng.randrange(2, p - 1)
    assert pow(pow(3, a, p), b, p) == pow(pow(3, b, p), a, p)
```

### Why an eavesdropper is stuck

Eve sees $p$, $g$, $g^a$ and $g^b$ and wants $g^{ab}$. Multiplying what she has gives $g^a \cdot g^b = g^{a+b}$, which is the wrong thing. The only known general way to get $g^{ab}$ is to recover $a$ or $b$ first, which is the discrete logarithm problem. With a 23-element toy group she tries all exponents in a blink. With a properly chosen 3072-bit prime, or a 256-bit elliptic curve group, the best known attacks cost around $2^{128}$ operations.

Parameter choice matters more than it looks. By Lagrange's theorem the order of $g$ divides $p - 1$, and if that order has only small prime factors the discrete logarithm can be assembled piece by piece with the Chinese remainder theorem. Real deployments therefore use standardized groups in which $g$ has a large prime order, for instance a prime of the form $p = 2q + 1$ with $q$ also prime ($23 = 2 \cdot 11 + 1$ is a toy instance). Choosing such groups is a job for standards, not for application code.

### Why it needs authentication

Diffie-Hellman protects against someone who only listens. It does nothing against someone who can change messages. In a **man-in-the-middle attack**, Mallory intercepts Alice's $A$ and sends Bob her own $M = g^m$ in its place, and does the same in the other direction. Alice now shares a key with Mallory while believing it is Bob's, and so does Bob. Mallory decrypts, reads, re-encrypts and forwards everything. Neither side can tell, because a number like 21 carries no evidence of who sent it.

The fix is to bind the exchanged values to an identity. In TLS the server signs the handshake, including both public values, with a long-term private key, and a [certificate chain](../concurrency-networking/http-and-tls#certificates-and-the-chain-of-trust) ties the matching public key to the domain name. Signatures come from RSA or elliptic curves, covered next.

### Ephemeral keys and forward secrecy

If Alice and Bob generate fresh secrets $a$ and $b$ for every session and delete them afterwards, the exchange is called **ephemeral**. The long-term signing key is then used only to authenticate, never to encrypt. Someone who records today's traffic and steals the server's long-term key next year can impersonate the server from then on, but cannot recover the old session keys, because the numbers needed to compute them no longer exist anywhere. This property is called **forward secrecy**. [HTTP and TLS](../concurrency-networking/http-and-tls#key-exchange-in-miniature) shows where it sits in the TLS 1.3 handshake, where the certificate-based handshake always uses an ephemeral exchange.

## RSA

Diffie-Hellman lets two parties compute a shared secret. RSA (Rivest, Shamir and Adleman, 1977) does something different: it gives one party a pair of keys such that anyone can perform an operation with the public key and only the owner can undo it.

### Key generation, encryption and decryption

1. Pick two large random primes $p$ and $q$. Compute $n = pq$ and $\varphi(n) = (p-1)(q-1)$.
2. Pick a public exponent $e$ coprime to $\varphi(n)$. In practice $e = 65537$ almost always.
3. Compute $d = e^{-1} \bmod \varphi(n)$ with the extended Euclidean algorithm.

The **public key** is $(n, e)$. The **private key** is $d$, and $p$, $q$ and $\varphi(n)$ must stay secret or be destroyed, since any of them reveals $d$.

- Encrypt a message $m$ with $0 \le m < n$: $c = m^e \bmod n$.
- Decrypt: $m = c^d \bmod n$.

Each step is something built earlier: random primes from Miller-Rabin, the inverse from Bezout, the powers from repeated squaring. An attacker who could factor $n$ would compute $\varphi(n)$ and $d$ exactly as the owner did. Nobody knows a way to decrypt in general that avoids something as hard as factoring, though that too is unproved.

### A full small example

Take $p = 11$ and $q = 23$. Then $n = 253$ and $\varphi(n) = 10 \cdot 22 = 220$. Choose $e = 7$, which is coprime to 220.

Find $d$ by extended Euclid: $220 = 31 \cdot 7 + 3$ and $7 = 2 \cdot 3 + 1$, so $1 = 7 - 2 \cdot 3 = 7 - 2 \cdot (220 - 31 \cdot 7) = 63 \cdot 7 - 2 \cdot 220$. So $d = 63$. Check: $7 \cdot 63 = 441 = 2 \cdot 220 + 1$.

Encrypt $m = 42$. By repeated squaring modulo 253: $42^2 = 1764 \equiv 246 \equiv -7$, and $42^4 \equiv (-7)^2 = 49$. Since $7 = 4 + 2 + 1$,

$$
42^7 = 42^4 \cdot 42^2 \cdot 42 \equiv 49 \cdot (-7) \cdot 42 = -14406 \equiv 15 \pmod{253}.
$$

The ciphertext is $c = 15$. Decrypting computes $15^{63} \bmod 253$, which is 42 again.

### Why decryption works: Euler's theorem

By construction $ed \equiv 1 \pmod{\varphi(n)}$, so $ed = 1 + k \varphi(n)$ for some integer $k$. If $m$ is coprime to $n$, Euler's theorem gives

$$
c^d = m^{ed} = m^{1 + k\varphi(n)} = m \cdot \big(m^{\varphi(n)}\big)^k \equiv m \cdot 1^k = m \pmod{n}.
$$

That covers almost every message, but not one that happens to be a multiple of $p$ or $q$. The Chinese remainder theorem closes the gap.

### Correctness through the Chinese remainder theorem

It is enough to show $m^{ed} \equiv m$ modulo $p$ and modulo $q$ separately, because two numbers that agree modulo both coprime factors agree modulo their product.

Modulo $p$ there are two cases. If $p \mid m$, both sides are 0. Otherwise Fermat's little theorem gives $m^{p-1} \equiv 1 \pmod{p}$, and $\varphi(n) = (p-1)(q-1)$ is a multiple of $p - 1$, so

$$
m^{ed} = m \cdot \big(m^{p-1}\big)^{k(q-1)} \equiv m \pmod{p}.
$$

The same holds modulo $q$. So $m^{ed} \equiv m \pmod{n}$ for every $m$, with no exceptions.

The same idea makes decryption faster. Compute $m_p = c^{d \bmod (p-1)} \bmod p$ and $m_q = c^{d \bmod (q-1)} \bmod q$ (the exponents can be reduced by Fermat), then recombine with the theorem. In the example, $c = 15$:

- $15 \equiv 4 \pmod{11}$ and $63 \bmod 10 = 3$, so $m_p = 4^3 = 64 \equiv 9$.
- $15 \bmod 23 = 15$ and $63 \bmod 22 = 19$, so $m_q = 15^{19} \bmod 23 = 19$.
- Recombine: $x \equiv 9 \pmod{11}$ and $x \equiv 19 \pmod{23}$ gives $x = 42$.

Both the modulus and the exponent are half as long. With schoolbook arithmetic an exponentiation costs about the cube of the bit length, so each half costs an eighth and the two together a quarter: roughly a fourfold speedup. The standard RSA private key format in RFC 8017 stores $p$, $q$, the two reduced exponents and the inverse of $q$ modulo $p$ for this reason.

```python
RSA_P, RSA_Q, RSA_E = 11, 23, 7
RSA_N = RSA_P * RSA_Q
RSA_PHI = (RSA_P - 1) * (RSA_Q - 1)
RSA_D = mod_inverse(RSA_E, RSA_PHI)
assert (RSA_N, RSA_PHI, RSA_D) == (253, 220, 63)
assert ext_gcd(7, 220) == (1, 63, -2)

assert pow(42, 2, 253) == 246 and pow(42, 4, 253) == 49
rsa_ciphertext = pow(42, RSA_E, RSA_N)
assert rsa_ciphertext == 15
assert pow(rsa_ciphertext, RSA_D, RSA_N) == 42
assert all(pow(pow(m, RSA_E, RSA_N), RSA_D, RSA_N) == m for m in range(RSA_N))   # every m, even multiples of 11 or 23


def rsa_decrypt_crt(c, d, p, q):
    """Decrypt modulo p and q separately, then recombine. About 4x fewer bit operations."""
    m_p = pow(c % p, d % (p - 1), p)
    m_q = pow(c % q, d % (q - 1), q)
    return crt_pair(m_p, p, m_q, q)


assert (pow(4, 3, 11), pow(15, 19, 23)) == (9, 19)
assert rsa_decrypt_crt(15, 63, 11, 23) == 42


def rsa_keygen(bits, rng, e=65537):
    """Textbook RSA key generation: returns (n, e, d, p, q). For study only."""
    while True:
        p = random_prime(bits // 2, rng)
        q = random_prime(bits // 2, rng)
        phi = (p - 1) * (q - 1)
        if p != q and math.gcd(e, phi) == 1:
            return p * q, e, mod_inverse(e, phi), p, q


def test_rsa_round_trip_with_512_bit_modulus():
    rng = random.Random(6)
    n, e, d, p, q = rsa_keygen(512, rng)
    assert n.bit_length() in (511, 512) and e * d % ((p - 1) * (q - 1)) == 1
    for _ in range(20):
        m = rng.randrange(n)
        c = pow(m, e, n)
        assert pow(c, d, n) == m == rsa_decrypt_crt(c, d, p, q)
```

### Signing is the same operation in the other order

Since $(m^d)^e = m^{ed} = (m^e)^d$, the two keys can be applied in either order. To sign, the owner applies the private exponent: $s = m^d \bmod n$. Anyone can verify by checking that $s^e \bmod n$ equals $m$. Producing an $s$ that passes for a chosen $m$ means computing an $e$-th root modulo $n$, which is what the private key is for.

In the example, signing $m = 100$ gives $s = 100^{63} \bmod 253 = 188$, and $188^7 \bmod 253 = 100$. Real signatures never sign the message itself. They sign a padded [hash](#hash-functions-and-what-they-add) of it, for reasons the next subsection makes clear.

### Why textbook RSA is insecure

The scheme above, applied directly to messages, is called textbook RSA. Its mathematics is correct and it must never be used, even with 4096-bit keys. Four concrete failures:

- **It is deterministic.** The same message always encrypts to the same ciphertext. An eavesdropper who suspects the message is "yes" or "no" encrypts both with the public key and compares. Any scheme where encryption involves no randomness has this flaw.
- **It is malleable.** Because $(m_1 m_2)^e = m_1^e m_2^e$, an attacker can multiply a ciphertext by $2^e$ and the result decrypts to $2m$, without ever learning $m$. A bid, a balance or a key can be altered in a controlled way.
- **Small messages with small exponents leak.** If $e = 3$ and $m < n^{1/3}$, then $m^3$ never wraps around the modulus, and $m$ is the ordinary integer cube root of $c$. Relatedly, the same message sent with $e = 3$ to three different moduli can be recovered by combining the three ciphertexts with the Chinese remainder theorem and taking a cube root.
- **Signatures can be forged.** Pick any $s$, compute $m = s^e \bmod n$, and $(m, s)$ is a valid pair that the owner never signed. Two valid signatures multiply into a valid signature of the product.

```python
def integer_root(x, k):
    """Largest r with r**k <= x, by binary search. O(log x) multiplications."""
    lo, hi = 0, 1 << (x.bit_length() // k + 1)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if mid ** k <= x:
            lo = mid
        else:
            hi = mid - 1
    return lo


def test_textbook_rsa_failures():
    rng = random.Random(7)
    n, e, d, p, q = rsa_keygen(512, rng)

    # 1. Determinism: the attacker confirms a guess by encrypting it.
    intercepted = pow(int.from_bytes(b"yes", "big"), e, n)
    guesses = [w for w in (b"no", b"yes", b"maybe") if pow(int.from_bytes(w, "big"), e, n) == intercepted]
    assert guesses == [b"yes"]

    # 2. Malleability: double the hidden plaintext without knowing it.
    m = 1000
    tampered = pow(m, e, n) * pow(2, e, n) % n
    assert pow(tampered, d, n) == 2000

    # 3. Small exponent, small message: no modular reduction ever happens.
    n3, e3, d3, _, _ = rsa_keygen(512, rng, e=3)
    secret = int.from_bytes(b"attack at dawn", "big")
    assert secret ** 3 < n3
    assert integer_root(pow(secret, e3, n3), 3) == secret

    # 4. Forgery: a signature for a message nobody chose to sign, and a product of signatures.
    forged_signature = 123456789
    forged_message = pow(forged_signature, e, n)
    assert pow(forged_message, d, n) == forged_signature        # it is exactly what the owner would produce
    s1, s2 = pow(111, d, n), pow(222, d, n)
    assert pow(s1 * s2 % n, e, n) == 111 * 222


assert pow(100, RSA_D, RSA_N) == 188 and pow(188, RSA_E, RSA_N) == 100
```

### What padding fixes

Real RSA never applies the raw operation to a message. It first transforms the message with a **padding scheme**, a reversible encoding that adds randomness and structure, and applies the RSA operation to the result.

- **OAEP** (optimal asymmetric encryption padding) is for encryption. It mixes the message with fresh random bytes through hash functions before exponentiation, so encrypting the same message twice gives unrelated ciphertexts, the input is never small, and a tampered ciphertext decrypts to something that fails the structure check and is rejected. That removes determinism, the small-message leak and useful malleability together.
- **PSS** (probabilistic signature scheme) is for signatures. It signs a randomized encoding of the message's hash, so the multiplicative trick produces values that do not decode to any valid encoding.

RFC 8017 (PKCS #1 version 2.2, 2016) specifies both and says they are the ones required in new applications; the older PKCS #1 v1.5 paddings are kept there only for compatibility. The older encryption padding is the target of Bleichenbacher's 1998 attack, in which a server that merely reveals whether a decrypted padding was well formed can be used to decrypt a message one query at a time. The lesson generalizes: the security of a public-key scheme lives in the encoding and the error handling as much as in the number theory.

Two more facts put RSA in its place. It can only handle a message smaller than $n$, and it is slow, so it is used to protect a short symmetric key or a hash, never bulk data. And since encrypting a session key to a long-term RSA key gives no forward secrecy, TLS 1.3 dropped that mode of key exchange; RSA's remaining job there is signing.

## Elliptic curves in brief

Diffie-Hellman never used the fact that its elements were numbers modulo $p$. It used a group in which exponentiation is easy and the discrete logarithm is hard. Any other group with those properties would do, and if the discrete logarithm were *harder* in it, keys could be shorter. Elliptic curves are such a group.

### The group law as a picture

An **elliptic curve** is the set of points $(x, y)$ satisfying an equation of the form $y^2 = x^3 + ax + b$, together with one extra point "at infinity" written $O$. Over the real numbers it is a smooth curve, symmetric about the x-axis.

Points on the curve can be added, by a geometric rule. To add $P$ and $Q$, draw the line through them. A line meets a cubic curve in three points (counted suitably), so it hits the curve at one more point $R$. Reflect $R$ across the x-axis. The reflection is defined to be $P + Q$.

<figure>
<svg viewBox="0 0 360 220" width="360" role="img" aria-label="An elliptic curve with a line through points P and Q meeting the curve again at R, and R reflected across the x-axis to give P plus Q">
  <g fill="none" stroke="currentColor">
    <path d="M24 110 L352 110" stroke-width="0.8" stroke-opacity="0.4"/>
    <path stroke-width="1.8" stroke-linejoin="round" d="M348 200 L326 180 L304 162 L283 148 L263 137 L244 132 L225 134 L207 139 L190 145 L174 150 L159 154 L144 157 L131 159 L118 159 L106 158 L96 156 L86 153 L77 149 L70 144 L64 137 L59 130 L55 121 L54 110 L55 99 L59 90 L64 83 L70 76 L77 71 L86 67 L96 64 L106 62 L118 61 L131 61 L144 63 L159 66 L174 70 L190 75 L207 81 L225 86 L244 88 L263 83 L283 72 L304 58 L326 40 L348 20"/>
    <path d="M30 92 L342 50" stroke-width="1.2"/>
    <path d="M308 55 L308 165" stroke-width="1.2" stroke-dasharray="5 4"/>
  </g>
  <g fill="currentColor" stroke="none">
    <circle cx="60" cy="88" r="4"/>
    <circle cx="180" cy="72" r="4"/>
    <circle cx="308" cy="55" r="4"/>
    <circle cx="308" cy="165" r="5"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="14" text-anchor="middle">
    <text x="42" y="84">P</text>
    <text x="180" y="60">Q</text>
    <text x="298" y="42">R</text>
    <text x="298" y="184" text-anchor="end">P + Q</text>
    <text x="314" y="134" text-anchor="start" font-size="12">reflect</text>
    <text x="20" y="208" text-anchor="start" font-size="13">y² = x³ − 3x + 3</text>
  </g>
</svg>
<figcaption>Adding two points on an elliptic curve over the real numbers. The line through P and Q meets the curve at a third point R, and its mirror image is P + Q.</figcaption>
</figure>

Special cases complete the rule. To add $P$ to itself, use the tangent line at $P$. If the line is vertical (adding $P$ to its own mirror image), there is no third point, and the sum is defined to be $O$. And $O$ acts as zero: $P + O = P$. With these rules the points form a group: the identity is $O$, the inverse of $(x, y)$ is $(x, -y)$, the operation is clearly commutative, and it is associative, which is true but not obvious and is spot-checked rather than proved below.

Turning the picture into algebra gives formulas with only additions, multiplications and one division. For $P = (x_1, y_1)$ and $Q = (x_2, y_2)$, let $\lambda$ be the slope of the line:

$$
\lambda = \begin{cases} \dfrac{y_2 - y_1}{x_2 - x_1} & \text{if } P \ne Q \\[2ex] \dfrac{3x_1^2 + a}{2y_1} & \text{if } P = Q \end{cases}
\qquad
x_3 = \lambda^2 - x_1 - x_2, \quad y_3 = \lambda(x_1 - x_3) - y_1.
$$

Formulas made of field operations work in any field. Cryptography uses the same equation and the same formulas over $\mathbb{F}_p$: coordinates are integers modulo a prime, and "divide" means "multiply by the modular inverse". The picture disappears (the points become a scatter of dots) but the group remains, now finite.

### Scalar multiplication is the one-way function

Write $kP$ for $P + P + \cdots + P$ with $k$ terms. This is called **scalar multiplication**, and it is the elliptic curve version of $g^k$: the notation is additive where modular arithmetic was multiplicative, and nothing else changes. Repeated squaring becomes **double-and-add**: read the bits of $k$, doubling a running point each step and adding it in where a bit is 1, for $O(\log k)$ group operations.

Given $P$ and $Q = kP$, finding $k$ is the **elliptic curve discrete logarithm problem**. Elliptic curve Diffie-Hellman (ECDH) is the same protocol as before: Alice sends $aG$, Bob sends $bG$ for a public base point $G$, and both compute $abG$.

### A toy curve

The curve $y^2 = x^3 + x + 4$ over $\mathbb{F}_{97}$ has 89 points including $O$. Since 89 is prime, Lagrange's theorem says every point other than $O$ has order 89 and generates the whole group.

```python
EC_P, EC_A, EC_B = 97, 1, 4          # the curve y^2 = x^3 + x + 4 over the field of integers mod 97
EC_INFINITY = None                   # the identity element O


def ec_on_curve(point):
    if point is EC_INFINITY:
        return True
    x, y = point
    return (y * y - (x * x * x + EC_A * x + EC_B)) % EC_P == 0


def ec_add(p1, p2):
    """Group law on the toy curve. One modular inversion per addition."""
    if p1 is EC_INFINITY:
        return p2
    if p2 is EC_INFINITY:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2 and (y1 + y2) % EC_P == 0:          # vertical line: P + (-P) = O
        return EC_INFINITY
    if p1 == p2:
        slope = (3 * x1 * x1 + EC_A) * mod_inverse(2 * y1, EC_P) % EC_P      # tangent
    else:
        slope = (y2 - y1) * mod_inverse(x2 - x1, EC_P) % EC_P                # chord
    x3 = (slope * slope - x1 - x2) % EC_P
    y3 = (slope * (x1 - x3) - y1) % EC_P
    return (x3, y3)


def ec_mul(k, point):
    """k * point by double-and-add: O(log k) group operations."""
    result = EC_INFINITY
    addend = point
    while k > 0:
        if k & 1:
            result = ec_add(result, addend)
        addend = ec_add(addend, addend)
        k >>= 1
    return result


EC_POINTS = [(x, y) for x in range(EC_P) for y in range(EC_P) if ec_on_curve((x, y))]
EC_ORDER = len(EC_POINTS) + 1                                   # plus the point at infinity
assert EC_ORDER == 89 and is_prime_trial(EC_ORDER)
assert abs(EC_ORDER - (EC_P + 1)) <= 2 * math.sqrt(EC_P)        # Hasse: the count is always near p + 1
EC_G = EC_POINTS[0]


def test_toy_curve_is_a_group():
    rng = random.Random(8)
    everything = EC_POINTS + [EC_INFINITY]
    for _ in range(3000):
        a, b, c = rng.choice(everything), rng.choice(everything), rng.choice(everything)
        assert ec_on_curve(ec_add(a, b))                                          # closed
        assert ec_add(a, b) == ec_add(b, a)                                       # commutative
        assert ec_add(ec_add(a, b), c) == ec_add(a, ec_add(b, c))                 # associative (spot-check)
    for point in EC_POINTS:
        x, y = point
        assert ec_add(point, (x, -y % EC_P)) is EC_INFINITY                       # inverses
        assert ec_mul(EC_ORDER, point) is EC_INFINITY                             # Lagrange
    multiples = {ec_mul(k, EC_G) for k in range(EC_ORDER)}
    assert multiples == set(everything)                                           # G generates the group
    step = EC_INFINITY
    for k in range(1, 60):                                                        # double-and-add = repeated add
        step = ec_add(step, EC_G)
        assert ec_mul(k, EC_G) == step


def test_toy_ecdh():
    alice_secret, bob_secret = 23, 57
    alice_public = ec_mul(alice_secret, EC_G)
    bob_public = ec_mul(bob_secret, EC_G)
    shared = ec_mul(alice_secret, bob_public)
    assert shared == ec_mul(bob_secret, alice_public) == ec_mul(alice_secret * bob_secret % EC_ORDER, EC_G)
```

### Why the keys are shorter, and where curves are used

In $\mathbb{Z}_p^*$ the elements are numbers, and numbers factor into small primes. The number field sieve exploits that structure. Points on a well-chosen elliptic curve have no known analogue of "small primes", so the best known attacks are the generic ones that cost about the square root of the group size. A curve group of about $2^{256}$ points therefore gives about 128-bit security, which is the row of the NIST table that puts a 256-bit curve next to a 3072-bit RSA modulus. Shorter keys mean smaller certificates and handshakes, and much faster private-key operations.

"Well-chosen" is doing work in that sentence. Some families of curves are weak, and correct, constant-time implementations are subtle. In practice everyone uses a handful of standardized curves and schemes:

- **ECDH**, most often on Curve25519 (the function is called X25519), for key exchange. It is widely used for the key exchange in TLS 1.3.
- **ECDSA**, a signature scheme used with curves such as P-256, common in certificates.
- **Ed25519**, an instance of the EdDSA signature scheme, designed to be fast and hard to misuse. It is common in SSH keys and software signing. FIPS 186-5 specifies RSA, ECDSA and EdDSA as its signature algorithms.

## Hash functions and what they add

A **cryptographic hash function** is a function that maps input of any length to a fixed-size output, such as the 256 bits of SHA-256, and that behaves as unpredictably as a random function would. [Security fundamentals](../software-engineering/security-fundamentals#passwords-and-hashing) covers its use for password storage. Here the question is what "behaves randomly" must mean for the public-key schemes above to be safe.

Three properties, in increasing strength of what the attacker is allowed to choose:

- **Preimage resistance**: given an output $h$, it is infeasible to find any input that hashes to it. This is one-wayness.
- **Second-preimage resistance**: given one input, it is infeasible to find a different input with the same hash.
- **Collision resistance**: it is infeasible to find *any* two different inputs with the same hash.

Collisions must exist, since there are more inputs than outputs ([pigeonhole](./discrete-math#the-pigeonhole-principle)). The requirement is that nobody can find one.

### The birthday bound

For an ideal hash with $n$-bit output, finding a preimage takes about $2^n$ tries: each try matches with probability $2^{-n}$. Finding a collision is much easier, for the same reason that 23 people are enough for a likely shared birthday ([Probability](./probability#the-birthday-problem-count-the-complement-and-count-pairs)).

Hash $k$ different inputs into $N = 2^n$ possible outputs. The probability that all $k$ outputs are different is

$$
\prod_{i=0}^{k-1} \left(1 - \frac{i}{N}\right) \approx \prod_{i=0}^{k-1} e^{-i/N} = e^{-k(k-1)/(2N)},
$$

using $1 - x \approx e^{-x}$ for small $x$ and $0 + 1 + \cdots + (k-1) = k(k-1)/2$. Setting this to $\frac{1}{2}$ gives $k^2 \approx 2N \ln 2$, so

$$
k \approx 1.18 \sqrt{N} = 1.18 \cdot 2^{n/2}.
$$

The intuition is that $k$ inputs form about $k^2/2$ pairs, and each pair collides with probability $1/N$. So **an $n$-bit hash gives at most $n/2$ bits of collision resistance**. SHA-256 offers about 128 bits. A 64-bit hash, which sounds large, yields a collision after about five billion tries.

```python
def truncated_hash(data, bits):
    return int.from_bytes(hashlib.sha256(data).digest(), "big") >> (256 - bits)


def find_collision(bits):
    """Birthday search: expected about 1.25 * 2**(bits/2) hashes, and as much memory."""
    seen = {}
    counter = 0
    while True:
        message = str(counter).encode()
        tag = truncated_hash(message, bits)
        if tag in seen:
            return seen[tag], message, counter + 1
        seen[tag] = message
        counter += 1


def no_collision_probability(k, n_outputs):
    p = 1.0
    for i in range(k):
        p *= 1 - i / n_outputs
    return p


def test_birthday_bound():
    first, second, tries = find_collision(32)
    assert first != second and truncated_hash(first, 32) == truncated_hash(second, 32)
    assert tries < 8 * 2**16                         # near 2**16, nowhere near 2**32
    k = round(1.1774 * 2**16)
    assert abs(no_collision_probability(k, 2**32) - 0.5) < 0.01
    assert abs(no_collision_probability(k, 2**32) - math.exp(-k * (k - 1) / 2**33)) < 1e-4
```

### Hash-then-sign, HMAC and commitments

**Digital signatures sign a hash.** RSA can only sign a number below $n$ and elliptic curve schemes sign a number below the group order, so every practical scheme first hashes the message and then signs the digest. This is where collision resistance becomes essential: the signature is really on the digest, so two documents with the same digest share a signature. An attacker who can make a harmless contract and a harmful one collide gets the harmful one signed for free. Hashing also destroys the multiplicative structure that made textbook RSA signatures forgeable, since nobody can choose a message whose hash is a chosen number.

**HMAC** is the standard way to build a message authentication code from a hash and a shared key. The obvious construction, hashing the key followed by the message, is broken for hash functions like SHA-256 that process input block by block: from the tag of one message an attacker can compute the tag of a longer one. HMAC hashes twice, with the key mixed in at both levels:

$$
\operatorname{HMAC}(K, m) = H\big((K \oplus \text{opad}) \,\Vert\, H((K \oplus \text{ipad}) \,\Vert\, m)\big)
$$

where $\Vert$ is concatenation and the two pads are fixed constants. [Security fundamentals](../software-engineering/security-fundamentals#signatures-and-macs) explains when a MAC is the right choice over a signature.

**Commitments** let you fix a choice now and reveal it later. To commit to a value, publish the hash of a random nonce followed by the value. Preimage resistance and the random nonce keep the value hidden; collision resistance means you cannot later open the commitment to a different value. Flipping a coin over a network fairly, or publishing proof that a prediction was made before an event, works this way.

```python
def hmac_sha256(key, message):
    """HMAC built by hand from SHA-256 (block size 64 bytes), to show the construction."""
    if len(key) > 64:
        key = hashlib.sha256(key).digest()
    key = key.ljust(64, b"\x00")
    inner = hashlib.sha256(bytes(k ^ 0x36 for k in key) + message).digest()
    return hashlib.sha256(bytes(k ^ 0x5C for k in key) + inner).digest()


def commit(value, nonce):
    return hashlib.sha256(nonce + value).digest()


def toy_sign(message, d, n):
    """Hash-then-sign with raw RSA. Real schemes add PSS padding on top of the hash."""
    digest = int.from_bytes(hashlib.sha256(message).digest(), "big") % n
    return pow(digest, d, n)


def toy_verify(message, signature, e, n):
    digest = int.from_bytes(hashlib.sha256(message).digest(), "big") % n
    return pow(signature, e, n) == digest


def test_hmac_commitment_and_signature():
    for key in (b"k", b"a much longer key " * 10):
        assert hmac_sha256(key, b"message") == hmac.new(key, b"message", hashlib.sha256).digest()

    commitment = commit(b"heads", b"nonce-4f1a9c")
    assert commit(b"heads", b"nonce-4f1a9c") == commitment          # opens correctly
    assert commit(b"tails", b"nonce-4f1a9c") != commitment          # cannot be opened to another value

    n, e, d, _, _ = rsa_keygen(512, random.Random(9))
    signature = toy_sign(b"pay Bob 10", d, n)
    assert toy_verify(b"pay Bob 10", signature, e, n)
    assert not toy_verify(b"pay Bob 9999", signature, e, n)
```

## Symmetric cryptography completes the picture

Nothing above encrypts a file or a video stream. Public-key operations are expensive (each one is a modular exponentiation or scalar multiplication on huge numbers) and handle inputs no larger than the modulus. So they are used once per connection, to agree on a short secret and to prove identity. The bulk work is done by **symmetric ciphers**, which use one shared key in both directions and run at gigabytes per second. This hybrid arrangement is described from the user's side in [Security fundamentals](../software-engineering/security-fundamentals#symmetric-and-asymmetric).

Symmetric ciphers are built from bit shuffling and table lookups, not from number theory, so only the vocabulary is needed here.

- A **block cipher** is a keyed, invertible function on fixed-size blocks. AES works on 128-bit blocks with 128, 192 or 256-bit keys. A block cipher alone encrypts one block; a *mode of operation* says how to use it for a long message.
- A **stream cipher** is a function that expands a key and a nonce into a long pseudorandom keystream, which is XORed with the message. ChaCha20 is the common one. Reusing a nonce with the same key reuses the keystream, and XORing two such ciphertexts cancels it.
- **Authenticated encryption** is encryption that also produces a tag, so that any modification of the ciphertext is detected on decryption. AES-GCM and ChaCha20-Poly1305 are the standard choices, and they are what TLS uses. Encryption without authentication is malleable in the same spirit as textbook RSA.
- A **key derivation function** is a function that turns the raw Diffie-Hellman output (a number with mathematical structure) into uniformly random-looking keys, typically by hashing.

The toy below wires the whole pipeline together with the pieces from this chapter: an elliptic curve exchange, a hash as key derivation, a hash-based keystream and an HMAC tag. Every part is a stand-in for a real primitive, and the shape is the shape of a real protocol.

```python
def toy_keystream_xor(key, nonce, data):
    """A toy stream cipher: SHA-256 in counter mode as the keystream. Encrypting twice decrypts."""
    out = bytearray()
    for offset in range(0, len(data), 32):
        block = hashlib.sha256(key + nonce + (offset // 32).to_bytes(8, "big")).digest()
        out.extend(b ^ k for b, k in zip(data[offset:offset + 32], block))
    return bytes(out)


def toy_seal(enc_key, mac_key, nonce, plaintext):
    ciphertext = toy_keystream_xor(enc_key, nonce, plaintext)
    return ciphertext, hmac_sha256(mac_key, nonce + ciphertext)          # encrypt, then authenticate


def toy_open(enc_key, mac_key, nonce, ciphertext, tag):
    if not hmac.compare_digest(tag, hmac_sha256(mac_key, nonce + ciphertext)):
        raise ValueError("authentication failed")
    return toy_keystream_xor(enc_key, nonce, ciphertext)


def test_hybrid_pipeline():
    # 1. Public-key step: agree on a shared point (toy ECDH).
    shared_alice = ec_mul(23, ec_mul(57, EC_G))
    shared_bob = ec_mul(57, ec_mul(23, EC_G))
    assert shared_alice == shared_bob
    # 2. Key derivation: hash the shared secret into two independent keys.
    seed = str(shared_alice).encode()
    enc_key = hashlib.sha256(b"enc" + seed).digest()
    mac_key = hashlib.sha256(b"mac" + seed).digest()
    # 3. Symmetric step: fast authenticated encryption of the actual data.
    message = b"the bulk data goes through the symmetric cipher " * 5
    ciphertext, tag = toy_seal(enc_key, mac_key, b"nonce-01", message)
    assert ciphertext != message and toy_open(enc_key, mac_key, b"nonce-01", ciphertext, tag) == message
    flipped = bytes([ciphertext[0] ^ 1]) + ciphertext[1:]
    try:
        toy_open(enc_key, mac_key, b"nonce-01", flipped, tag)
        assert False, "tampering must be detected"
    except ValueError:
        pass
```

## What quantum computers change

The hardness of factoring and of discrete logarithms is a statement about ordinary computers. In 1994 Peter Shor gave an algorithm for a quantum computer that solves both in polynomial time. It works by finding the *order* of an element (the period of $x \mapsto a^x \bmod n$), which a quantum computer can extract efficiently, and order-finding is enough to factor and to take discrete logarithms, including on elliptic curves. A large, reliable quantum computer would therefore break RSA, Diffie-Hellman, ECDH, ECDSA and Ed25519 at any practical key size. No machine able to do this at cryptographic sizes has been publicly demonstrated, but the threat is taken seriously for a specific reason: traffic recorded today can be stored and decrypted once such a machine exists. NIST's transition report calls this "harvest now, decrypt later", and notes that it affects key exchange and encryption, not signatures, since a signature only has to resist forgery at the time it is checked.

Symmetric cryptography and hashes fare much better. The relevant quantum algorithm is Grover's, which searches $N$ possibilities in about $\sqrt{N}$ evaluations. On paper that halves the security level of a key search, turning a 128-bit key into a 64-bit problem and a 256-bit key into a 128-bit one, and the standard conservative response is to use 256-bit keys. In practice Grover's algorithm parallelizes poorly, and NIST's report (IR 8547, 2026) describes the existing symmetric standards as significantly less vulnerable and does not plan to move away from them.

The replacement for the public-key half is **post-quantum cryptography**: schemes that run on ordinary computers and rest on problems for which no efficient quantum algorithm is known. The state of standardization, as of December 2026:

- In August 2024 NIST published three standards. **FIPS 203 (ML-KEM)** is a key-encapsulation mechanism, which plays the role of Diffie-Hellman: one side uses the other's public key to produce a ciphertext and a shared secret, and the other side recovers the secret from the ciphertext. **FIPS 204 (ML-DSA)** is a digital signature scheme. Both are built on structured lattices: their security rests on the difficulty of solving systems of linear equations modulo a prime when every equation carries a small random error. **FIPS 205 (SLH-DSA)** is a signature scheme whose security rests only on a hash function, a deliberately different foundation.
- More are in development: a signature standard derived from the FALCON scheme (also lattice-based), and a second key-encapsulation mechanism, HQC, selected in March 2025 and built on error-correcting codes rather than lattices, as a backup in case lattices fail.
- NIST IR 8547 sets out the planned retirement of the quantum-vulnerable schemes in US federal use: RSA, ECDSA, EdDSA and both forms of Diffie-Hellman are to be deprecated after 2030 and disallowed after 2035.

Two cautions keep this in proportion. Lattice problems are newer as cryptographic foundations than factoring, and "no known quantum algorithm" is the same kind of evidence as "no known classical algorithm" was for RSA. That is why transitional deployments often run a **hybrid** key exchange, combining an elliptic curve exchange and ML-KEM so that the session stays safe as long as either one holds; the NIST report permits such combinations. And modular arithmetic does not go away: ML-KEM's arithmetic is on polynomials with coefficients modulo the prime 3329.

## Number theory elsewhere in computing

The same handful of facts shows up well outside cryptography.

**Hash tables and hashing.** A hash table reduces a key to a bucket index with a remainder, and [universal hashing](../dsa/randomized-algorithms#hashing-as-randomness) picks $h(k) = ((ak + b) \bmod p) \bmod m$ with a prime $p$ precisely because $\mathbb{Z}_p$ is a field: for two different keys, the equation "they collide" has few solutions in $a$ and $b$. [Rolling hashes](../dsa/string-algorithms#rabin-karp-and-rolling-hashes) treat a string as a polynomial evaluated modulo a prime, and their collision bound is the fact that a nonzero polynomial over a field has at most as many roots as its degree.

**Checksums and error detection.** An ISBN-10 is valid when $10 d_1 + 9 d_2 + \cdots + 1 d_{10} \equiv 0 \pmod{11}$. Because 11 is prime, every weight and every nonzero difference of digits is invertible, so changing any one digit, or swapping any two unequal digits, changes the sum by a nonzero amount and is always caught. With modulus 10 this would fail, since 2 and 5 have no inverses. Cyclic redundancy checks (CRCs) in network frames apply the same idea to polynomials with coefficients modulo 2.

**Pseudorandom number generators.** The classic linear congruential generator is $x_{k+1} = (a x_k + c) \bmod m$. Whether it visits all $m$ values before repeating is a pure number theory question, answered by the Hull-Dobell theorem: it does exactly when $c$ is coprime to $m$, $a - 1$ is divisible by every prime factor of $m$, and $a - 1$ is divisible by 4 if $m$ is. Such generators are fine for simulations and useless for secrets, because a few outputs reveal the state.

**Competitive programming.** Problems that say "answer modulo $10^9 + 7$" choose a prime modulus so that division is possible. A binomial coefficient $\binom{n}{k} = \frac{n!}{k!(n-k)!}$ modulo a prime $p > n$ is computed by tabulating factorials and *inverse* factorials. One Fermat inverse gives $(N!)^{-1}$, and the rest follow from $((i-1)!)^{-1} = (i!)^{-1} \cdot i$, so the whole table costs $O(N + \log p)$ and each query is $O(1)$.

```python
def isbn10_valid(digits):
    return sum(w * d for w, d in zip(range(10, 0, -1), digits)) % 11 == 0


def lcg_period(a, c, m):
    """Length of the cycle that the generator x -> (a*x + c) mod m enters from 0."""
    seen = {}
    x, step = 0, 0
    while x not in seen:
        seen[x] = step
        x = (a * x + c) % m
        step += 1
    return step - seen[x]


def binomial_tables(limit, p):
    """Factorials and inverse factorials mod prime p, for 0..limit. O(limit + log p)."""
    fact = [1] * (limit + 1)
    for i in range(1, limit + 1):
        fact[i] = fact[i - 1] * i % p
    inv_fact = [1] * (limit + 1)
    inv_fact[limit] = pow(fact[limit], p - 2, p)          # Fermat's little theorem
    for i in range(limit, 0, -1):
        inv_fact[i - 1] = inv_fact[i] * i % p
    return fact, inv_fact


def binomial_mod(n, k, p, tables):
    fact, inv_fact = tables
    if k < 0 or k > n:
        return 0
    return fact[n] * inv_fact[k] % p * inv_fact[n - k] % p


def test_isbn_catches_single_errors_and_swaps():
    isbn = [0, 3, 0, 6, 4, 0, 6, 1, 5, 2]
    assert isbn10_valid(isbn)
    for i in range(10):
        for wrong in range(10):
            if wrong != isbn[i]:
                assert not isbn10_valid(isbn[:i] + [wrong] + isbn[i + 1:])
        for j in range(i + 1, 10):
            if isbn[i] != isbn[j]:
                swapped = list(isbn)
                swapped[i], swapped[j] = swapped[j], swapped[i]
                assert not isbn10_valid(swapped)


def test_hull_dobell():
    for m in range(2, 37):
        prime_factors = list(factorize(m))
        for a in range(1, m):
            for c in range(m):
                full = (math.gcd(c, m) == 1
                        and all((a - 1) % q == 0 for q in prime_factors)
                        and (m % 4 != 0 or (a - 1) % 4 == 0))
                assert (lcg_period(a, c, m) == m) == full


def test_binomials_mod_p_and_crt_reconstruction():
    p = 1_000_000_007
    tables = binomial_tables(3000, p)
    rng = random.Random(10)
    for _ in range(300):
        n = rng.randrange(0, 3001)
        k = rng.randrange(0, n + 1)
        assert binomial_mod(n, k, p, tables) == math.comb(n, k) % p
    # Working modulo several primes: rebuild the exact value of C(60, 30) from three remainders.
    primes = [998_244_353, 1_000_000_007, 1_000_000_009]
    assert all(miller_rabin(q) for q in primes)
    residues = [binomial_mod(60, 30, q, binomial_tables(60, q)) for q in primes]
    assert crt(residues, primes) == math.comb(60, 30) == 118264581564861424
```

## Common traps

- **Using this chapter's code, or your own, for real security.** The code here is for understanding. It is not constant-time, so the loop in square-and-multiply or double-and-add leaks the secret exponent's bits through timing. It uses a seeded simulation generator. It has no padding. Use a vetted library, its high-level interface and its default parameters.
- **Thinking textbook RSA becomes safe with a big modulus.** Determinism, malleability and forgeable signatures do not depend on key size. RSA is only secure with OAEP (encryption) or PSS (signatures).
- **"Signing is encrypting with the private key."** The raw operations coincide for RSA only, and the paddings differ. For ECDSA, Ed25519 and the post-quantum schemes the description is meaningless. A signature scheme and an encryption scheme are different objects with different goals.
- **Believing "hard" means proved.** Factoring and discrete logarithms are hard by lack of known algorithms. Key sizes track the best published attacks and have grown over time.
- **Comparing key lengths across families.** A 256-bit elliptic curve key, a 3072-bit RSA key and a 128-bit AES key are about equally strong. Bits of key are not bits of security.
- **Forgetting the birthday bound.** An $n$-bit hash resists collisions only to about $2^{n/2}$ work. The same square root governs random identifiers: 64-bit random IDs start colliding after a few billion.
- **Unauthenticated Diffie-Hellman.** The exchange defeats eavesdroppers and nothing else. Without signatures or certificates it hands the session to anyone who can sit in the middle.
- **Dividing or reducing exponents with the wrong modulus.** There is no division modulo $m$, only multiplication by an inverse, which exists only when the gcd is 1. Exponents reduce modulo $\varphi(m)$ (or the element's order), not modulo $m$.
- **Trusting the Fermat test.** Carmichael numbers pass it for every coprime base. Use Miller-Rabin, with random bases.
- **Negative remainders.** Python's `%` returns a result with the sign of the modulus, which matches the mathematics. C, C++ and Java return a negative result for a negative left operand, so `(a - b) % m` needs `+ m` there.
- **Applying the Chinese remainder theorem to moduli that share a factor.** The construction needs an inverse of one modulus modulo the other. With a common factor there may be no solution or several.

## Explain it simply

Numbers on a clock wrap around, and you can still add and multiply them. On such a clock some operations are easy in one direction and, as far as anyone has found, hopeless in the other. Multiplying two huge primes is easy and splitting the product back apart is not. Raising a number to a secret power is easy and working out the power from the result is not.

The analogy for key exchange is mixing paint. You and a friend agree on a common color in public. Each of you stirs in a secret color and mails the mixture to the other. Each then adds their own secret color to what arrived, and you both end up with the same final color, made of the common color and both secrets. Someone watching the mail sees two mixtures but cannot unmix paint to get either secret. Stirring is modular exponentiation, and unmixing is the discrete logarithm.

RSA is a padlock anyone can snap shut and only the owner can open: the public key is the open padlock, the private key comes from knowing the two primes. Signatures run the padlock backwards, so only the owner can make something that everyone can check. Elliptic curves do the same paint trick with points on a curve, where unmixing is harder still, so the numbers can be smaller. Hashes are fingerprints that make long messages small enough to sign. And all of the slow public-key work is only there to agree on one short key, after which a fast ordinary cipher protects the actual data. The theory is elegant; the safe way to use it is through libraries written by people who know every way it goes wrong.

## Practice questions

1. Use the Euclidean algorithm to find $\gcd(391, 299)$, then find integers $s$ and $t$ with $391s + 299t$ equal to it.
2. Find the inverse of 11 modulo 26 by hand, and use it to solve $11x \equiv 5 \pmod{26}$.
3. Explain why $4x \equiv 2 \pmod 6$ has two solutions modulo 6 while $4x \equiv 3 \pmod 6$ has none. Find the two solutions.
4. Compute $2^{1000} \bmod 13$ and $3^{202} \bmod 20$ without a computer. Which theorem justifies each step?
5. Compute $\varphi(360)$ and $\varphi(77)$. If someone tells you $n = 77$ and $\varphi(n) = 60$, how would you recover the prime factors without trial division?
6. Solve the system $x \equiv 3 \pmod 7$, $x \equiv 5 \pmod{11}$.
7. What is the order of 2 in $\mathbb{Z}_{17}^*$? Is 2 a primitive root modulo 17? Which orders are possible in that group at all?
8. The number 561 passes the Fermat test for every base coprime to it. Explain what extra fact about primes the Miller-Rabin test uses, and why its answer "composite" is never wrong.
9. For RSA with $p = 5$, $q = 17$ and $e = 3$, find $d$ and encrypt $m = 2$. Why is this particular ciphertext breakable by someone who knows only the public key, for a reason that has nothing to do with factoring 85?
10. Describe a man-in-the-middle attack on Diffie-Hellman and what is added to the protocol to stop it. What does using ephemeral keys add on top?
11. Roughly how many random inputs must be hashed to have an even chance of a collision in a 64-bit hash? Why is SHA-256 said to give 128-bit collision resistance and not 256?
12. Why would a large quantum computer break RSA and elliptic curve Diffie-Hellman completely while AES-256 would remain usable? What is "harvest now, decrypt later"?

::: details Answers
1. $391 = 1 \cdot 299 + 92$, $299 = 3 \cdot 92 + 23$, $92 = 4 \cdot 23 + 0$, so the gcd is 23. Back-substitute: $23 = 299 - 3 \cdot 92 = 299 - 3 \cdot (391 - 299) = 4 \cdot 299 - 3 \cdot 391$. So $s = -3$, $t = 4$ (check: $-1173 + 1196 = 23$).
2. $26 = 2 \cdot 11 + 4$, $11 = 2 \cdot 4 + 3$, $4 = 1 \cdot 3 + 1$. Backwards: $1 = 4 - 3 = 4 - (11 - 2 \cdot 4) = 3 \cdot 4 - 11 = 3 \cdot (26 - 2 \cdot 11) - 11 = 3 \cdot 26 - 7 \cdot 11$. The inverse is $-7 \equiv 19$ (check: $11 \cdot 19 = 209 = 8 \cdot 26 + 1$). Then $x \equiv 19 \cdot 5 = 95 \equiv 17 \pmod{26}$ (check: $11 \cdot 17 = 187 = 7 \cdot 26 + 5$).
3. $\gcd(4, 6) = 2$. A solution exists only if 2 divides the right side, because $4x - 6k$ is always even. For the right side 2, divide through by 2: $2x \equiv 1 \pmod 3$, so $x \equiv 2 \pmod 3$, which modulo 6 is $x = 2$ and $x = 5$. For the right side 3 there is no solution.
4. By Fermat's little theorem $2^{12} \equiv 1 \pmod{13}$, and $1000 = 83 \cdot 12 + 4$, so $2^{1000} \equiv 2^4 = 16 \equiv 3$. For the second, $\gcd(3, 20) = 1$ and $\varphi(20) = 20 \cdot \frac{1}{2} \cdot \frac{4}{5} = 8$, so by Euler's theorem $3^8 \equiv 1 \pmod{20}$; $202 = 25 \cdot 8 + 2$, so $3^{202} \equiv 3^2 = 9$.
5. $360 = 2^3 \cdot 3^2 \cdot 5$, so $\varphi(360) = 360 \cdot \frac{1}{2} \cdot \frac{2}{3} \cdot \frac{4}{5} = 96$. $\varphi(77) = 6 \cdot 10 = 60$. Given $n$ and $\varphi(n)$ for $n = pq$: $p + q = n - \varphi(n) + 1 = 18$ and $pq = 77$, so $p$ and $q$ are the roots of $z^2 - 18z + 77 = 0$, which are $z = 9 \pm \sqrt{81 - 77} = 9 \pm 2$: 7 and 11. Knowing $\varphi(n)$ is as good as knowing the factors.
6. Write $x = 3 + 7t$. Then $7t \equiv 2 \pmod{11}$. The inverse of 7 modulo 11 is 8 (since $56 = 5 \cdot 11 + 1$), so $t \equiv 16 \equiv 5$, and $x = 38$. The solution is $x \equiv 38 \pmod{77}$ (check: $38 = 5 \cdot 7 + 3 = 3 \cdot 11 + 5$).
7. $2^4 = 16 \equiv -1 \pmod{17}$, so $2^8 \equiv 1$ and no smaller power works (the order must divide 8, and $2^4 \ne 1$). The order is 8. The group has 16 elements, so 2 is not a primitive root. By Lagrange's theorem the possible orders are the divisors of 16: 1, 2, 4, 8 and 16.
8. Modulo a prime, the only square roots of 1 are $1$ and $-1$ (Euclid's lemma applied to $(x-1)(x+1)$). Miller-Rabin writes $n - 1 = 2^s d$ and watches the squarings from $a^d$ up to $a^{n-1}$. If the sequence reaches 1 from a value other than $\pm 1$, or never reaches 1, then either a forbidden square root of 1 exists or Fermat's theorem fails, and both are impossible for a prime. So "composite" is a proof. For 561 with base 2 the sequence passes through 67 and then 1. "Probably prime" can be wrong, with probability at most $\frac{1}{4}$ per random base.
9. $n = 85$, $\varphi(n) = 4 \cdot 16 = 64$, and $d = 3^{-1} \bmod 64 = 43$ because $3 \cdot 43 = 129 = 2 \cdot 64 + 1$. The ciphertext is $2^3 \bmod 85 = 8$. It is breakable because $2^3 = 8$ is smaller than $n$, so no reduction happened and the plaintext is the ordinary cube root of 8. Small messages with a small exponent are unprotected, which is one of the problems padding solves.
10. The attacker intercepts each side's public value and substitutes their own, ending up with one shared key with Alice and another with Bob, and relays traffic between them while reading it. The exchange cannot detect this because public values carry no identity. The fix is authentication: at least one side signs the exchanged values with a long-term key that the other side can tie to an identity, for example through a certificate. Ephemeral keys add forward secrecy: because the exchange secrets are deleted after the session, later theft of the long-term signing key does not expose recorded past sessions.
11. About $1.18 \cdot 2^{32}$, roughly five billion, since $k$ inputs make about $k^2/2$ pairs and each pair collides with probability $2^{-64}$. In general collisions take about $2^{n/2}$ work for an $n$-bit hash, so SHA-256's 256-bit output gives about 128 bits of collision resistance. Its preimage resistance is still about 256 bits.
12. Shor's algorithm finds the order of an element in polynomial time, which solves factoring and discrete logarithms (on elliptic curves too), so those schemes fail at any practical size. For a symmetric cipher the best known quantum attack is Grover's search, which only takes a square root of the key space: a 256-bit key still leaves about $2^{128}$ work. "Harvest now, decrypt later" means recording encrypted traffic today in order to decrypt it when a quantum computer exists, which is why key exchange is being migrated to post-quantum schemes such as ML-KEM before such machines exist.
:::

## Further reading

- [Victor Shoup, *A Computational Introduction to Number Theory and Algebra*](https://shoup.net/ntb) (Cambridge University Press, 2nd edition, 2008; the author's PDF is free): rigorous treatment of everything in the first half, including the proofs skipped here (primitive roots, the Miller-Rabin error bound, Lagrange's theorem).
- [Dan Boneh and Victor Shoup, *A Graduate Course in Applied Cryptography*](https://toc.cryptobook.us/) (free draft textbook): what "secure" means precisely, and why padding, authenticated encryption and key derivation are built the way they are.
- [RFC 8017, *PKCS #1: RSA Cryptography Specifications Version 2.2*](https://www.rfc-editor.org/rfc/rfc8017) (Moriarty, Kaliski, Jonsson and Rusch, IETF, 2016): the actual RSA standard, with OAEP, PSS and the Chinese remainder theorem key format.
- [NIST SP 800-57, part 1, revision 5, *Recommendation for Key Management: General*](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-57pt1r5.pdf) (Barker, NIST, 2020): source of the comparable key size table.
- [NIST FIPS 186-5, *Digital Signature Standard*](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.186-5.pdf) (NIST, 2023): RSA, ECDSA and EdDSA signatures, and how RSA primes are to be generated and tested.
- [NIST, Post-Quantum Cryptography Standardization](https://csrc.nist.gov/projects/post-quantum-cryptography/post-quantum-cryptography-standardization) (project page): current status of FIPS 203, 204 and 205 and the schemes still in development.
- [NIST IR 8547, *Transition to Post-Quantum Cryptography Standards*](https://nvlpubs.nist.gov/nistpubs/ir/2026/NIST.IR.8547.pdf) (NIST, 2026): the timeline for retiring quantum-vulnerable algorithms and the reasoning behind it.
