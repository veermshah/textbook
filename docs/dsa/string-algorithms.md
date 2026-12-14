---
title: "String algorithms"
description: "Pattern matching from the ground up: naive search, KMP and the prefix function, the Z-algorithm, rolling hashes, suffix arrays and palindromes."
seoTitle: "String algorithms: KMP, Z, Rabin-Karp, Manacher"
---

# String algorithms

**String algorithms** answer questions about text quickly: where a pattern occurs, which substrings repeat, which pieces are palindromes. The core ideas are reusing what earlier comparisons already proved (KMP, the Z-algorithm, Manacher) and summarizing a window of text in one number that updates in constant time (rolling hashes).

## Where this fits

[Arrays, strings and hashing](./arrays-and-hashing) treated a string as an array of characters and showed that comparing or hashing a string of length $k$ costs $O(k)$. [Tries](./tries) handled many short patterns at once and ended with a pointer to failure links. This chapter is about **one long text**. The basic question is pattern matching: given a text $T$ of length $n$ and a pattern $P$ of length $m$, find every position where $P$ occurs in $T$.

The obvious method can take $O(nm)$ time. Every algorithm in this chapter gets rid of that product, and each does it with one idea:

| Algorithm | The idea | Time |
|---|---|---|
| KMP | After a mismatch, the matched part tells you how far to shift | $O(n + m)$ |
| Z-algorithm | Reuse matches you already found inside a "Z-box" | $O(n + m)$ |
| Rabin-Karp | Compare hashes, and update the hash as the window slides | $O(n + m)$ expected |
| Suffix array | Sort all suffixes once, then binary search | $O(m \log n)$ per query after building |
| Manacher | A palindrome mirrors itself, so reuse the mirror's answer | $O(n)$ |

You rarely need to write these for production code. Python's `str.find` and `in` are carefully tuned C routines (CPython uses a Boyer-Moore-Horspool style skip loop, and since Python 3.10 the two-way algorithm for long patterns). What you do need is the ideas: the prefix function solves problems that have nothing to do with search, rolling hashes turn substring questions into set lookups, and the arguments for why these run in linear time are the same amortized counting you saw in [Two pointers and sliding window](./two-pointers-and-sliding-window).

## Naive matching and why it is $O(nm)$

Try every alignment of the pattern against the text, and compare character by character until a mismatch:

```python
import random


def naive_find(text, pattern):
    """All start positions of pattern in text, plus the number of character comparisons."""
    n, m = len(text), len(pattern)
    hits, comparisons = [], 0
    for i in range(n - m + 1):
        j = 0
        while j < m:
            comparisons += 1
            if text[i + j] != pattern[j]:
                break
            j += 1
        if j == m:
            hits.append(i)
    return hits, comparisons


assert naive_find("abracadabra", "abra")[0] == [0, 7]
assert naive_find("aaaa", "aa")[0] == [0, 1, 2]          # occurrences may overlap
```

There are $n - m + 1$ alignments and each can cost up to $m$ comparisons, so the worst case is $(n - m + 1) \cdot m$, which is $O(nm)$. On ordinary English text it is fast, because most alignments fail on the first or second character. The worst case needs text that almost matches everywhere:

```python
_, cost = naive_find("a" * 1000, "a" * 9 + "b")
assert cost == 991 * 10                                  # every alignment reads all 10 characters
```

At each alignment the naive method reads nine `a`s, fails on the `b`, then moves one position right and reads eight of the same `a`s again. It has **forgotten** what it just learned. All the linear-time algorithms below are ways of not forgetting.

## The prefix function and KMP

### Borders

A **border** of a string is a proper prefix that is also a suffix. `abacaba` has borders `a` and `aba`. `aaaa` has `a`, `aa` and `aaa`. `abc` has only the empty border.

The **prefix function** of a string $s$ records, for each position $i$, the length of the longest border of the prefix $s[0..i]$:

$$
\pi[i] = \max \{\, k < i + 1 : s[0..k-1] = s[i-k+1..i] \,\}
$$

For `aabaaab`:

| $i$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| $s[i]$ | a | a | b | a | a | a | b |
| $\pi[i]$ | 0 | 1 | 0 | 1 | 2 | 2 | 3 |

At $i = 6$ the prefix is `aabaaab` and its longest border is `aab`, so $\pi[6] = 3$.

### Why borders are what a mismatch needs

Suppose the pattern has matched $k$ characters of the text and then fails. The last $k$ characters of text read so far are exactly $P[0..k-1]$. Where could the next occurrence start? It must start somewhere inside those $k$ characters (or later), and if it starts at an offset, its beginning must equal the end of what we matched. That is, the pattern's prefix must equal a suffix of $P[0..k-1]$. The longest such overlap is the longest border, $\pi[k-1]$. So we slide the pattern forward until its first $\pi[k-1]$ characters sit under the last $\pi[k-1]$ text characters, and **continue comparing from there, without moving back in the text**.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 330 150" width="330" role="img" aria-label="Text abababd. The pattern ababd matches abab then fails on the fifth character. The matched part abab has border ab, so the pattern is shifted right by two and comparison resumes at the same text position.">
<g fill="none" stroke="currentColor" stroke-width="1.2">
<rect x="90" y="10" width="30" height="26"/><rect x="120" y="10" width="30" height="26"/><rect x="150" y="10" width="30" height="26"/><rect x="180" y="10" width="30" height="26"/><rect x="210" y="10" width="30" height="26" stroke-width="2.4"/><rect x="240" y="10" width="30" height="26"/><rect x="270" y="10" width="30" height="26"/>
<rect x="90" y="56" width="30" height="26"/><rect x="120" y="56" width="30" height="26"/><rect x="150" y="56" width="30" height="26"/><rect x="180" y="56" width="30" height="26"/><rect x="210" y="56" width="30" height="26" stroke-width="2.4" stroke-dasharray="4 3"/>
<rect x="150" y="102" width="30" height="26"/><rect x="180" y="102" width="30" height="26"/><rect x="210" y="102" width="30" height="26" stroke-width="2.4"/><rect x="240" y="102" width="30" height="26"/><rect x="270" y="102" width="30" height="26"/>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="14" text-anchor="middle">
<text x="105" y="28">a</text><text x="135" y="28">b</text><text x="165" y="28">a</text><text x="195" y="28">b</text><text x="225" y="28">a</text><text x="255" y="28">b</text><text x="285" y="28">d</text>
<text x="105" y="74">a</text><text x="135" y="74">b</text><text x="165" y="74">a</text><text x="195" y="74">b</text><text x="225" y="74">d</text>
<text x="165" y="120">a</text><text x="195" y="120">b</text><text x="225" y="120">a</text><text x="255" y="120">b</text><text x="285" y="120">d</text>
</g>
<g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
<text x="4" y="28">text</text><text x="4" y="74">try at 0</text><text x="4" y="120">shift by 2</text>
<text x="246" y="74">mismatch</text>
<text x="4" y="145">border "ab" lines up; resume at bold cell</text>
</g>
</svg>
</div>
<figcaption>KMP after a mismatch. The four matched characters <code>abab</code> have longest border <code>ab</code>, so the pattern jumps ahead by 4 minus 2 and keeps comparing at the same text position. The text pointer never moves left.</figcaption>
</figure>

Shifting by less would be pointless: any smaller shift would line up a prefix with a suffix longer than the longest border, which by definition do not match. Shifting by more could skip an occurrence. So the longest border gives the exact safe shift.

### Computing the prefix function

Two facts make $\pi$ cheap to compute.

1. **It grows by at most one per step:** $\pi[i+1] \le \pi[i] + 1$. If $s[0..i+1]$ has a border of length $k$, chopping the last character off both ends gives a border of $s[0..i]$ of length $k - 1$.
2. **The borders of a string, longest first, are $\pi[i]$, then $\pi[\pi[i] - 1]$, then $\pi[\pi[\pi[i]-1]-1]$, and so on.** A border of a border is a border (it is a prefix of a prefix and a suffix of a suffix). And the second-longest border of $s[0..i]$ is a border of the longest one, since both are prefixes and suffixes and one is shorter.

So to compute $\pi[i]$: take the longest border $k$ of the previous prefix and try to extend it by $s[i]$. If $s[i] = s[k]$, the answer is $k + 1$. If not, fall back to the next shorter border, $k = \pi[k-1]$, and try again. If you run out of borders, the answer is 0 or 1.

```python
def prefix_function(s):
    """pi[i] = length of the longest proper prefix of s[:i+1] that is also its suffix."""
    pi = [0] * len(s)
    k = 0                                   # length of the current border
    for i in range(1, len(s)):
        while k > 0 and s[i] != s[k]:
            k = pi[k - 1]                   # fall back to the next shorter border
        if s[i] == s[k]:
            k += 1                          # extend the border by one character
        pi[i] = k
    return pi


assert prefix_function("aabaaab") == [0, 1, 0, 1, 2, 2, 3]
assert prefix_function("abacaba") == [0, 0, 1, 0, 1, 2, 3]
assert prefix_function("aaaa") == [0, 1, 2, 3]
```

### KMP search

The Knuth-Morris-Pratt algorithm runs the same loop over the text, with $k$ now meaning "how many pattern characters are matched right now":

```python
def kmp_find(text, pattern):
    """All start positions of pattern in text in O(n + m)."""
    if not pattern:
        return list(range(len(text) + 1))
    pi = prefix_function(pattern)
    hits, k = [], 0
    for i, ch in enumerate(text):
        while k > 0 and ch != pattern[k]:
            k = pi[k - 1]                   # shift the pattern, keep the text position
        if ch == pattern[k]:
            k += 1
        if k == len(pattern):               # full match ending at i
            hits.append(i - k + 1)
            k = pi[k - 1]                   # keep going; matches may overlap
    return hits


assert kmp_find("abababd", "ababd") == [2]
assert kmp_find("aaaa", "aa") == [0, 1, 2]
```

A common alternative is to run `prefix_function` on `pattern + "#" + text`, where `#` is a character in neither string, and report every position where $\pi$ equals $m$. The separator stops a border from running past the pattern.

### Why it is linear

Look at $k$. Each iteration of the outer loop increases it by **at most one**, so over the whole text it increases at most $n$ times in total. Each iteration of the inner `while` loop **decreases** it by at least one (because $\pi[k-1] < k$), and $k$ never goes below zero. You cannot take away more than you put in, so the `while` loop runs at most $n$ times **in total**, across all characters, not per character. The whole scan is $O(n)$, building $\pi$ is $O(m)$ by the same argument, and KMP is $O(n + m)$ time with $O(m)$ extra space.

This is the potential argument from [Big-O](./big-o): one quantity that rises slowly and pays for every expensive step when it falls. Here is the claim checked on the worst case for the naive method, and the whole algorithm tested against brute force:

```python
def kmp_comparisons(text, pattern):
    pi = prefix_function(pattern)
    k = comparisons = 0
    for ch in text:
        while k > 0 and ch != pattern[k]:
            comparisons += 1
            k = pi[k - 1]
        comparisons += 1
        if ch == pattern[k]:
            k += 1
        if k == len(pattern):
            k = pi[k - 1]
    return comparisons


assert kmp_comparisons("a" * 1000, "a" * 9 + "b") <= 2 * 1000      # versus 9910 for naive


def brute_find(text, pattern):
    return [i for i in range(len(text) - len(pattern) + 1) if text[i:i + len(pattern)] == pattern]


def brute_prefix_function(s):
    return [max(k for k in range(i + 1) if s[:k] == s[i - k + 1:i + 1]) for i in range(len(s))]


def test_kmp_matches_brute_force():
    rng = random.Random(1)
    for _ in range(500):
        text = "".join(rng.choice("ab") for _ in range(rng.randint(0, 40)))
        pattern = "".join(rng.choice("ab") for _ in range(rng.randint(1, 5)))
        assert kmp_find(text, pattern) == brute_find(text, pattern) == naive_find(text, pattern)[0]
        assert prefix_function(text) == brute_prefix_function(text)
```

A two-letter alphabet is deliberate: random English-like text rarely triggers the fallback loop, while `a`/`b` strings are full of borders.

## The Z-algorithm

The **Z-function** of $s$ gives, for every position $i$, the length of the longest substring starting at $i$ that is also a prefix of $s$:

$$
z[i] = \text{length of the longest common prefix of } s \text{ and } s[i..]
$$

For `aabxaab` it is `[7, 1, 0, 0, 3, 1, 0]` (by the convention used here, $z[0] = n$; some sources set it to 0).

Pattern matching falls out directly: compute $z$ on `pattern + sep + text` and report every text position where $z = m$.

### Computing it in linear time

The naive way compares from scratch at every $i$, which is $O(n^2)$. The trick is to remember the **Z-box**: the interval $[l, r)$ with the largest $r$ found so far such that $s[l..r-1]$ matches the prefix $s[0..r-l-1]$.

When we reach a position $i$ inside the box ($i < r$), the text from $i$ to $r$ is a copy of the text from $i - l$ to $r - l$ near the start of the string. So we already know $z[i]$ is at least $\min(r - i,\ z[i - l])$ without comparing anything. Only if that reaches the edge of the box do we compare characters beyond $r$, and each successful comparison pushes $r$ to the right.

```python
def z_function(s):
    n = len(s)
    z = [0] * n
    if n:
        z[0] = n
    l = r = 0                                       # current Z-box is s[l:r]
    for i in range(1, n):
        if i < r:
            z[i] = min(r - i, z[i - l])             # copy from inside the box
        while i + z[i] < n and s[z[i]] == s[i + z[i]]:
            z[i] += 1                               # extend past what we know
        if i + z[i] > r:
            l, r = i, i + z[i]
    return z


def z_find(text, pattern, sep="\0"):
    m = len(pattern)
    z = z_function(pattern + sep + text)
    return [i - m - 1 for i in range(m + 1, len(z)) if z[i] >= m]


assert z_function("aabxaab") == [7, 1, 0, 0, 3, 1, 0]
assert z_find("abababd", "ababd") == [2]


def test_z_matches_brute_force():
    rng = random.Random(2)
    for _ in range(500):
        s = "".join(rng.choice("ab") for _ in range(rng.randint(1, 30)))
        brute = [len(s)] + [next((k for k in range(len(s) - i) if s[k] != s[i + k]), len(s) - i)
                            for i in range(1, len(s))]
        assert z_function(s) == brute
        p = "".join(rng.choice("ab") for _ in range(rng.randint(1, 4)))
        assert z_find(s, p) == brute_find(s, p)
```

**Why it is linear.** Every successful comparison in the `while` loop moves $r$ right by one (either the comparison is at or past $r$, or $z[i]$ was copied in full and the box is extended). $r$ never decreases and never exceeds $n$, so there are at most $n$ successful comparisons overall, plus at most one failed comparison per $i$. Total $O(n)$.

**KMP or Z?** They solve the same problems and either can be derived from the other. Many people find Z easier to reconstruct from memory because the box picture is so concrete. KMP has the advantage of being **online**: it processes the text one character at a time and never needs the whole text in memory, which suits streams.

## Rabin-Karp and rolling hashes

### Hash the window

A different route: turn every length-$m$ window of the text into a number, compare numbers instead of strings, and only compare characters when the numbers agree. That only helps if moving the window one step updates the number in $O(1)$ rather than rehashing $m$ characters.

The **polynomial hash** treats a string as digits in base $B$, reduced modulo a prime $M$:

$$
h(s_0 s_1 \cdots s_{m-1}) = \left( s_0 B^{m-1} + s_1 B^{m-2} + \cdots + s_{m-1} B^0 \right) \bmod M
$$

where each $s_i$ is a character code. To slide the window one place right, remove the leading digit, shift everything up one place, and add the new digit:

$$
h_{\text{next}} = \big( (h - s_i \, B^{m-1}) \cdot B + s_{i+m} \big) \bmod M
$$

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 330 120" width="330" role="img" aria-label="A row of seven characters. A window covers positions 1 to 4. Sliding right drops the character at position 1 and adds the one at position 5.">
<g fill="none" stroke="currentColor" stroke-width="1.2">
<rect x="45" y="40" width="34" height="28"/><rect x="79" y="40" width="34" height="28"/><rect x="113" y="40" width="34" height="28"/><rect x="147" y="40" width="34" height="28"/><rect x="181" y="40" width="34" height="28"/><rect x="215" y="40" width="34" height="28"/><rect x="249" y="40" width="34" height="28"/>
<path d="M79 32 L79 24 L215 24 L215 32" stroke-width="1.8"/>
<path d="M113 76 L113 84 L249 84 L249 76" stroke-width="1.8" stroke-dasharray="5 3"/>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="14" text-anchor="middle">
<text x="62" y="59">c</text><text x="96" y="59">a</text><text x="130" y="59">b</text><text x="164" y="59">a</text><text x="198" y="59">b</text><text x="232" y="59">d</text><text x="266" y="59">a</text>
</g>
<g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
<text x="147" y="17">window at i: hash h</text>
<text x="181" y="102">window at i + 1</text>
<text x="96" y="116">drop a</text><text x="232" y="116">add d</text>
</g>
</svg>
</div>
<figcaption>Rolling a hash one step: subtract the outgoing character's contribution, multiply by the base, add the incoming character. Three arithmetic operations, whatever the window length.</figcaption>
</figure>

```python
def rabin_karp_find(text, pattern, base=911_382_323, mod=(1 << 61) - 1):
    """All occurrences, verified character by character so a hash collision can never cause a wrong answer."""
    n, m = len(text), len(pattern)
    if m == 0 or m > n:
        return [] if m else list(range(n + 1))
    top = pow(base, m - 1, mod)                     # B^(m-1), the weight of the leading character
    hp = ht = 0
    for i in range(m):
        hp = (hp * base + ord(pattern[i])) % mod
        ht = (ht * base + ord(text[i])) % mod
    hits = []
    for i in range(n - m + 1):
        if ht == hp and text[i:i + m] == pattern:
            hits.append(i)
        if i + m < n:
            ht = ((ht - ord(text[i]) * top) * base + ord(text[i + m])) % mod
    return hits


def test_rabin_karp_matches_brute_force():
    rng = random.Random(3)
    for _ in range(500):
        text = "".join(rng.choice("ab") for _ in range(rng.randint(0, 40)))
        pattern = "".join(rng.choice("ab") for _ in range(rng.randint(1, 5)))
        assert rabin_karp_find(text, pattern) == brute_find(text, pattern)
        assert rabin_karp_find(text, pattern, base=3, mod=7) == brute_find(text, pattern)  # many collisions, still right
```

With verification, the answer is always correct and only the running time depends on luck: expected $O(n + m)$ when collisions are rare, $O(nm)$ if every window collided. Without verification ("trust the hash"), the time is guaranteed $O(n + m)$ but the answer can be wrong. Which one you want depends on the problem.

### Choosing the modulus and base

- **The modulus should be a large prime.** A prime makes the arithmetic behave like a field, which is what the collision bound below needs. Common choices are $10^9 + 7$, $998244353$ and the Mersenne prime $2^{61} - 1$. In Python, integers never overflow, so $2^{61} - 1$ costs little. In C++ or Java people often let 64-bit arithmetic wrap around, which is reduction modulo $2^{64}$, not a prime. There is a known construction based on the Thue-Morse sequence that makes such hashes collide for any base, so avoid that shortcut when inputs can be adversarial.
- **The base should be random**, chosen at run time from $[256, M)$, so that nobody can prepare inputs that collide for your base. It should be larger than the alphabet so that short strings over small alphabets do not collide trivially.

Why a prime modulus makes every nonzero value invertible is shown in [Number theory and cryptography](../math/number-theory-and-cryptography#just-enough-group-theory).

### How likely is a collision?

Take two **different** strings $a$ and $b$ of length $L$. They collide when $h(a) = h(b)$, which means

$$
\sum_{i=0}^{L-1} (a_i - b_i)\, B^{L-1-i} \equiv 0 \pmod M .
$$

The left side is a nonzero polynomial in $B$ of degree at most $L - 1$. Over the integers modulo a prime, a nonzero polynomial of degree $d$ has at most $d$ roots. So at most $L - 1$ of the $M$ possible bases make these two strings collide, and with a random base

$$
\Pr[\text{collision}] \le \frac{L - 1}{M}.
$$

That is per pair of strings. With $10^5$-character windows and $M \approx 10^9$, one comparison fails with probability at most about $10^{-4}$, which is small but not negligible if you make many comparisons. And comparisons add up fast in a different way: if you put $k$ hashes in a set and ask whether **any two** collide, there are about $k^2 / 2$ pairs. This is the birthday problem from [Probability](../math/probability): with $M \approx 10^9$ you should expect a collision somewhere once $k$ reaches a few tens of thousands.

```python
def poly_hash(s, base, mod):
    h = 0
    for ch in s:
        h = (h * base + ord(ch)) % mod
    return h


# The root bound: two fixed different strings of length 5 collide for at most 4 of the 101 bases mod 101.
bad_bases = [B for B in range(101) if poly_hash("hello", B, 101) == poly_hash("world", B, 101)]
assert len(bad_bases) <= 4

# The birthday effect: 300 random distinct strings, tiny modulus 1009 versus 2^61 - 1.
rng_hash = random.Random(5)
words = list({"".join(rng_hash.choice("abcdefghij") for _ in range(8)) for _ in range(300)})


def colliding_pairs(strings, base, mod):
    from collections import Counter
    counts = Counter(poly_hash(s, base, mod) for s in strings)
    return sum(c * (c - 1) // 2 for c in counts.values())


assert colliding_pairs(words, 131, 1009) > 10                 # about 300^2 / 2 / 1009, roughly 44, expected
assert colliding_pairs(words, 911_382_323, (1 << 61) - 1) == 0
```

### Double hashing

If one hash with modulus around $10^9$ is not enough, compute **two** hashes with independent bases and moduli and treat the pair as the key. A false match now needs both to collide, so for independent random bases the probability is about the product, $\frac{L}{M_1} \cdot \frac{L}{M_2}$. With two moduli near $10^9$ that is comparable to one modulus near $10^{18}$. In Python the single modulus $2^{61} - 1$ achieves the same thing more simply. In fixed-width languages, double hashing is the standard way to get a big effective modulus without 128-bit multiplication.

### Substring hashes in O(1) and sliding-window problems

Store prefix hashes $H[i] = h(s[0..i-1])$ and powers $B^i$. Then the hash of any substring is

$$
h(s[l..r-1]) = \big( H[r] - H[l] \cdot B^{r-l} \big) \bmod M,
$$

the same "remove the leading digits" step as rolling, done in one shot. After $O(n)$ preprocessing, you can compare any two substrings in $O(1)$ (with collision probability as above). This is the [prefix sums](./prefix-sums) idea with a polynomial instead of a sum.

```python
class SubstringHasher:
    """O(1) hash of any substring after O(n) setup. Two independent hashes form the key."""

    def __init__(self, s, seed=0):
        rng = random.Random(seed)
        self.mods = ((1 << 61) - 1, 1_000_000_007)
        self.bases = tuple(rng.randrange(256, m - 1) for m in self.mods)
        self.prefix, self.powers = [], []
        for base, mod in zip(self.bases, self.mods):
            H, P = [0], [1]
            for ch in s:
                H.append((H[-1] * base + ord(ch)) % mod)
                P.append(P[-1] * base % mod)
            self.prefix.append(H)
            self.powers.append(P)

    def get(self, l, r):
        """Hash of s[l:r]."""
        return tuple((H[r] - H[l] * P[r - l]) % mod
                     for H, P, mod in zip(self.prefix, self.powers, self.mods))


hs = SubstringHasher("abcabcab")
assert hs.get(0, 3) == hs.get(3, 6) and hs.get(0, 3) != hs.get(1, 4)
assert hs.get(2, 2) == hs.get(5, 5)                            # empty substrings agree
```

A classic sliding-window problem: find every 10-letter sequence that occurs more than once in a DNA string ([187. Repeated DNA Sequences](https://leetcode.com/problems/repeated-dna-sequences/)). With only four letters and a window of 10, the "hash" can be exact: two bits per letter, 20 bits per window, no modulus and no collisions at all. Rolling it means shifting left by two bits, masking off the outgoing letter and OR-ing in the new one, the same three steps as before (see [Bit manipulation](./bit-manipulation)).

```python
def repeated_dna(s, k=10):
    code = {"A": 0, "C": 1, "G": 2, "T": 3}
    mask = (1 << (2 * k)) - 1
    seen, repeated, h = set(), set(), 0
    for i, ch in enumerate(s):
        h = ((h << 2) | code[ch]) & mask              # roll: shift, add the new letter, drop the old one
        if i >= k - 1:
            if h in seen:
                repeated.add(s[i - k + 1:i + 1])
            seen.add(h)
    return sorted(repeated)


assert repeated_dna("AAAAACCCCCAAAAACCCCCCAAAAAGGGTTT") == ["AAAAACCCCC", "CCCCCAAAAA"]
assert repeated_dna("AAAAAAAAAAAAA") == ["AAAAAAAAAA"]
```

When the alphabet or window is too large for an exact encoding, the same loop with a modular rolling hash works, and you either accept a tiny error probability or verify candidates.

## Suffix arrays, briefly

The **suffix array** of a string lists the starting positions of all its suffixes in sorted order. For `banana`:

| Rank | Start | Suffix | LCP with previous |
|---|---|---|---|
| 0 | 5 | a | 0 |
| 1 | 3 | ana | 1 |
| 2 | 1 | anana | 3 |
| 3 | 0 | banana | 0 |
| 4 | 4 | na | 0 |
| 5 | 2 | nana | 2 |

The suffix array is `[5, 3, 1, 0, 4, 2]`. The **LCP array** holds the length of the longest common prefix of each suffix with the one before it in sorted order.

Why this is useful: **every substring is a prefix of some suffix**, and sorting puts suffixes with a common prefix next to each other. So:

- **Substring search.** All occurrences of $P$ form one contiguous block of the suffix array. [Binary search](./binary-search) finds it in $O(m \log n)$, for any number of different patterns once the array is built.
- **Longest repeated substring.** A substring that occurs twice is a common prefix of two suffixes, and the longest such is the maximum of the LCP array (`ana` in `banana`).
- **Number of distinct substrings.** Each suffix of length $\ell$ contributes $\ell$ prefixes, of which the first $\text{lcp}$ were already counted by its neighbor: $\sum_i (n - \text{sa}[i] - \text{lcp}[i])$.

**Building it.** Sorting the suffixes directly compares strings of length up to $n$, costing $O(n^2 \log n)$. **Prefix doubling** sorts by the first 1, 2, 4, 8, ... characters, where the rank of a $2k$-character prefix is the pair (rank of the first $k$ characters, rank of the next $k$), both already known from the previous round. That gives $O(n \log^2 n)$ with a comparison sort, or $O(n \log n)$ with radix sort. Linear-time constructions exist (SA-IS is the one used in practice). **Kasai's algorithm** then computes the LCP array in $O(n)$, using the fact that if suffix $i$ shares $h$ characters with its sorted neighbor, suffix $i + 1$ shares at least $h - 1$ with its own.

```python
def suffix_array(s):
    """Prefix doubling: O(n log^2 n)."""
    n = len(s)
    rank = [ord(c) for c in s]
    sa = list(range(n))
    k = 1
    while True:
        key = lambda i: (rank[i], rank[i + k] if i + k < n else -1)
        sa.sort(key=key)
        new_rank = [0] * n
        for j in range(1, n):
            new_rank[sa[j]] = new_rank[sa[j - 1]] + (key(sa[j]) != key(sa[j - 1]))
        rank = new_rank
        if n == 0 or rank[sa[-1]] == n - 1:          # all ranks distinct: fully sorted
            return sa
        k *= 2


def lcp_array(s, sa):
    """Kasai: lcp[j] = common prefix length of suffixes sa[j - 1] and sa[j]. O(n)."""
    n = len(s)
    pos = [0] * n
    for j, i in enumerate(sa):
        pos[i] = j
    lcp, h = [0] * n, 0
    for i in range(n):
        if pos[i] > 0:
            j = sa[pos[i] - 1]
            while i + h < n and j + h < n and s[i + h] == s[j + h]:
                h += 1
            lcp[pos[i]] = h
            h = max(h - 1, 0)                         # the next suffix keeps at least h - 1
        else:
            h = 0
    return lcp


sa_banana = suffix_array("banana")
assert sa_banana == [5, 3, 1, 0, 4, 2]
assert lcp_array("banana", sa_banana) == [0, 1, 3, 0, 0, 2]


def test_suffix_array_against_sorting():
    rng = random.Random(6)
    for _ in range(200):
        s = "".join(rng.choice("ab") for _ in range(rng.randint(1, 25)))
        sa = suffix_array(s)
        assert sa == sorted(range(len(s)), key=lambda i: s[i:])
        lcp = lcp_array(s, sa)
        distinct = sum(len(s) - sa[j] - lcp[j] for j in range(len(s)))
        assert distinct == len({s[i:j] for i in range(len(s)) for j in range(i + 1, len(s) + 1)})
```

Suffix arrays (and the suffix trees they replace) are the workhorses of large-scale text indexing. Genome read aligners such as BWA and Bowtie search an FM-index, which is built from the Burrows-Wheeler transform, which is read straight off a suffix array; `bzip2` compresses with the same transform. For problem solving, a rolling hash plus binary search usually answers the same questions with less code, as in the longest duplicate substring problem below.

## Palindromes

A **palindrome** reads the same forwards and backwards. The [two-pointer check](./two-pointers-and-sliding-window) tests one string in $O(n)$. The harder questions are about **all** substrings: which is the longest palindrome, and how many are there?

### Expand around the center

Every palindrome has a center: a character (odd length) or the gap between two characters (even length). A string of length $n$ has $2n - 1$ centers. From each center, expand outward while the two ends match. Every palindrome is found from its own center, so this enumerates all of them.

```python
def longest_palindrome_expand(s):
    best = (0, 0)                                   # half-open interval [lo, hi)
    for center in range(2 * len(s) - 1):
        lo, hi = center // 2, (center + 1) // 2      # same index for odd, neighbors for even
        while lo >= 0 and hi < len(s) and s[lo] == s[hi]:
            lo, hi = lo - 1, hi + 1
        if hi - lo - 1 > best[1] - best[0]:
            best = (lo + 1, hi)
    return s[best[0]:best[1]]


assert longest_palindrome_expand("babad") in ("bab", "aba")
assert longest_palindrome_expand("cbbd") == "bb"
```

This is $O(n^2)$ in the worst case (a string of one repeated letter, where every expansion runs to an end) with $O(1)$ extra space. It is the standard answer for [5. Longest Palindromic Substring](https://leetcode.com/problems/longest-palindromic-substring/) and, counting instead of keeping the maximum, for [647. Palindromic Substrings](https://leetcode.com/problems/palindromic-substrings/).

### Manacher's algorithm: the intuition

Expanding around centers wastes work for the same reason the naive matcher did. Suppose we already know a long palindrome centered at $c$ that reaches right up to $r$. A position $i$ inside it, to the right of $c$, has a **mirror** position $j = 2c - i$ on the left. Inside the big palindrome, everything around $i$ is a reflection of everything around $j$. So whatever palindrome is centered at $j$ also exists around $i$, at least as far as the big palindrome's boundary. We can start $i$'s expansion from there instead of from zero.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 340 120" width="340" role="img" aria-label="A long palindrome spans from l to r with center c. Position i to the right of c has mirror j to the left. The small palindrome around j reflects to an identical one around i.">
<g fill="none" stroke="currentColor">
<path d="M20 70 L320 70" stroke-width="1.2"/>
<path d="M40 52 L40 88 M300 52 L300 88" stroke-width="2"/>
<path d="M40 44 Q170 -4 300 44" stroke-width="1.4"/>
<path d="M80 84 Q105 100 130 84" stroke-width="1.4"/>
<path d="M210 84 Q235 100 260 84" stroke-width="1.4" stroke-dasharray="4 3"/>
<path d="M105 70 L105 60 M235 70 L235 60 M170 70 L170 56" stroke-width="1.6"/>
</g>
<g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
<text x="40" y="106">l</text><text x="300" y="106">r</text>
<text x="170" y="50">c</text><text x="105" y="56">j</text><text x="235" y="56">i</text>
<text x="105" y="116">known</text><text x="235" y="116">copied</text>
<text x="170" y="16">big palindrome</text>
</g>
</svg>
</div>
<figcaption>Manacher's mirror trick. Inside the big palindrome centered at c, the neighborhood of i reflects the neighborhood of its mirror j, so i starts with j's radius (capped at the boundary r) and only expands beyond r.</figcaption>
</figure>

Only when the copied radius reaches $r$ do we compare characters, and every such comparison pushes $r$ further right. That is the same argument as the Z-algorithm's box, and it makes the total $O(n)$. To avoid handling odd and even centers separately, the usual implementation inserts a separator between characters (`abba` becomes `#a#b#b#a#`), so every palindrome has odd length in the new string.

```python
def manacher(s):
    """radius[i] in t = '#' + '#'.join(s) + '#'; the palindrome centered at i in t has length radius[i] in s."""
    t = "#" + "#".join(s) + "#"
    n = len(t)
    radius = [0] * n
    c = r = 0                                       # center and right edge of the rightmost palindrome
    for i in range(n):
        if i < r:
            radius[i] = min(r - i, radius[2 * c - i])     # mirror, capped at the boundary
        while i - radius[i] - 1 >= 0 and i + radius[i] + 1 < n and t[i - radius[i] - 1] == t[i + radius[i] + 1]:
            radius[i] += 1
        if i + radius[i] > r:
            c, r = i, i + radius[i]
    return radius


def longest_palindrome_manacher(s):
    radius = manacher(s)
    i = max(range(len(radius)), key=radius.__getitem__)
    start = (i - radius[i]) // 2
    return s[start:start + radius[i]]


def count_palindromes_manacher(s):
    return sum((r + 1) // 2 for r in manacher(s))   # each center contributes ceil(radius / 2)


def test_manacher_agrees_with_expansion():
    rng = random.Random(7)
    for _ in range(300):
        s = "".join(rng.choice("ab") for _ in range(rng.randint(1, 30)))
        assert len(longest_palindrome_manacher(s)) == len(longest_palindrome_expand(s))
        p = longest_palindrome_manacher(s)
        assert p == p[::-1] and p in s
        brute = sum(s[i:j] == s[i:j][::-1] for i in range(len(s)) for j in range(i + 1, len(s) + 1))
        assert count_palindromes_manacher(s) == brute
```

You do not need to memorize Manacher to use the idea. What carries over is the pattern shared by KMP, Z and Manacher: **keep the furthest-right point you have verified, and when a new position lies inside verified territory, copy the answer from where you already computed it.**

## Applications

Many string problems that do not look like search reduce to one of the tools above.

### Periods and repeated patterns

A string $s$ of length $n$ has **period** $p$ if $s[i] = s[i + p]$ for every valid $i$. Periods and borders are two views of the same thing: $s$ has period $p$ exactly when it has a border of length $n - p$ (shift the string by $p$ and the overlap is the border). So the **smallest period** is $n - \pi[n-1]$.

[459. Repeated Substring Pattern](https://leetcode.com/problems/repeated-substring-pattern/) asks whether $s$ is some shorter string repeated several times. That holds exactly when the smallest period $p$ is less than $n$ and divides $n$. (If $s = t^k$ with $k \ge 2$, then $\lvert t \rvert$ is a period that divides $n$, and a classical result, the Fine and Wilf theorem, implies the smallest period divides it too.) There is also a one-line version worth understanding: $s$ is a repetition exactly when $s$ occurs inside `(s + s)[1:-1]`, because finding it there means some nontrivial rotation of $s$ equals $s$.

```python
def is_repetition(s):
    p = len(s) - prefix_function(s)[-1]
    return p < len(s) and len(s) % p == 0


def is_repetition_rotation(s):
    return s in (s + s)[1:-1]


assert is_repetition("abab") and is_repetition("aaa") and is_repetition("abcabcabc")
assert not is_repetition("aba") and not is_repetition("abaab") and not is_repetition("a")


def test_repetition_checks_agree():
    rng = random.Random(8)
    for _ in range(500):
        s = "".join(rng.choice("ab") for _ in range(rng.randint(1, 12)))
        brute = any(len(s) % d == 0 and s[:d] * (len(s) // d) == s for d in range(1, len(s)))
        assert is_repetition(s) == is_repetition_rotation(s) == brute
```

Two close relatives: [1392. Longest Happy Prefix](https://leetcode.com/problems/longest-happy-prefix/) asks for the longest border itself, which is `s[:pi[-1]]`, and [796. Rotate String](https://leetcode.com/problems/rotate-string/) asks whether `goal` is a rotation of `s`, which is "same length, and `goal` occurs in `s + s`".

### Shortest palindrome

[214. Shortest Palindrome](https://leetcode.com/problems/shortest-palindrome/): add the fewest characters to the **front** of $s$ to make it a palindrome. Whatever you add, the result ends with $s$, so the best you can do is keep the **longest palindromic prefix** of $s$ in the middle and mirror the rest onto the front.

To find the longest palindromic prefix, note that a prefix $s[0..k-1]$ is a palindrome exactly when it equals the reverse of itself, which is a suffix of `reversed(s)`. So we want the longest prefix of $s$ that is also a suffix of `reversed(s)`: the last value of the prefix function of `s + "#" + reversed(s)`. The `#` stops the border from crossing the middle.

```python
def shortest_palindrome(s):
    k = prefix_function(s + "#" + s[::-1])[-1]        # length of the longest palindromic prefix
    return s[k:][::-1] + s


assert shortest_palindrome("aacecaaa") == "aaacecaaa"
assert shortest_palindrome("abcd") == "dcbabcd"
assert shortest_palindrome("") == ""


def test_shortest_palindrome_brute():
    rng = random.Random(9)
    for _ in range(300):
        s = "".join(rng.choice("abc") for _ in range(rng.randint(0, 10)))
        k = max(k for k in range(len(s) + 1) if s[:k] == s[:k][::-1])
        assert shortest_palindrome(s) == s[k:][::-1] + s
```

That is $O(n)$, against $O(n^2)$ for testing each prefix directly.

### Longest duplicate substring: binary search plus rolling hash

[1044. Longest Duplicate Substring](https://leetcode.com/problems/longest-duplicate-substring/): find the longest substring that occurs at least twice (occurrences may overlap). Strings can be long, so $O(n^2)$ is too slow.

Two observations combine:

1. **The yes-or-no question is monotone.** If some substring of length $L$ occurs twice, so does its first $L - 1$ characters. So "is there a duplicate of length $L$?" is true up to the answer and false after it, which is exactly the shape for [searching on the answer](./binary-search#searching-on-the-answer).
2. **One length is a sliding-window check.** For a fixed $L$, roll a hash across all windows of length $L$ and look for a repeated hash with a set. That is $O(n)$ expected.

Together: $O(n \log n)$ expected time and $O(n)$ space. To be safe against collisions, remember where each hash was first seen and confirm a repeat by comparing the actual substrings (with a strong hash this almost never fails, so the comparison costs little).

```python
def longest_duplicate_substring(s):
    hasher = SubstringHasher(s, seed=11)

    def duplicate_of_length(L):
        """Start of some substring of length L that occurs twice, or -1."""
        first_seen = {}
        for i in range(len(s) - L + 1):
            h = hasher.get(i, i + L)
            j = first_seen.setdefault(h, i)
            if j != i and s[j:j + L] == s[i:i + L]:       # verify: rules out a collision
                return j
        return -1

    lo, hi, best = 1, len(s) - 1, ""
    while lo <= hi:                                       # largest L with a duplicate
        mid = (lo + hi) // 2
        start = duplicate_of_length(mid)
        if start >= 0:
            best, lo = s[start:start + mid], mid + 1
        else:
            hi = mid - 1
    return best


assert longest_duplicate_substring("banana") == "ana"
assert longest_duplicate_substring("abcd") == ""


def test_duplicate_substring_brute():
    rng = random.Random(10)
    for _ in range(200):
        s = "".join(rng.choice("ab") for _ in range(rng.randint(1, 20)))
        brute = max((len(s[i:j]) for i in range(len(s)) for j in range(i + 1, len(s) + 1)
                     if s.find(s[i:j], i + 1) != -1), default=0)
        got = longest_duplicate_substring(s)
        assert len(got) == brute and (got == "" or s.find(got, s.find(got) + 1) != -1)
        sa = suffix_array(s)
        assert max(lcp_array(s, sa)) == brute                # the suffix array gives the same answer
```

The last line of the test is the suffix-array route from earlier: the longest duplicate is the maximum LCP. Both are correct. The hash version is shorter and the one most people write under time pressure. The suffix array version is deterministic.

### Which tool for which question

| Question | Reach for |
|---|---|
| Does $P$ occur in $T$? (one-off) | `P in T` |
| All occurrences, guaranteed linear | KMP or Z |
| Borders, periods, "prefix that is also a suffix" | prefix function |
| Compare many substrings of one string | prefix hashes ($O(1)$ per comparison) |
| Longest substring with property X, where X is monotone in length | binary search plus rolling hash |
| Many different pattern queries on one fixed text | suffix array |
| Many patterns at once in one pass | Aho-Corasick ([Tries](./tries)) |
| Longest or count of palindromic substrings | expand around center, Manacher for $O(n)$ |

## Common traps

- **Forgetting that matches overlap.** In `aaaa`, `aa` occurs at 0, 1 and 2. After a full KMP match, fall back to $\pi[m-1]$, not to 0.
- **Off-by-one in the prefix function.** $\pi[i]$ is about the prefix ending **at** $i$ (length $i + 1$), and borders are **proper**: $\pi[i] \le i$, never the whole prefix.
- **No separator, or one that can appear in the input.** Running the prefix or Z-function on `pattern + text` without a separator lets a border run past the pattern. Use a character that cannot occur in either string.
- **Treating a hash match as a string match without thinking.** Either verify, or know your collision probability (per pair $\le L/M$, and about $k^2/(2M)$ for any collision among $k$ hashes).
- **A fixed, well-known base with wraparound modulo $2^{64}$.** It can be broken deliberately. Use a prime modulus and a random base.
- **Negative values after subtraction.** In languages where `%` can return a negative number, add $M$ before reducing. Python's `%` is always non-negative for a positive modulus.
- **Slicing inside a loop.** `text[i:i+m] == pattern` builds a new string each time, so a loop of slices is the naive algorithm in disguise. That is fine for verification after a hash match, not as the main loop.
- **Missing even-length palindromes** when expanding only around characters. There are $2n - 1$ centers, not $n$.
- **Assuming the suffix array gives the LCP for free.** It does not. Kasai's algorithm is a separate $O(n)$ pass.

## Explain it simply

Imagine searching a long scroll for a word by sliding a cut-out card with the word written on it along the scroll. The lazy way is to compare letter by letter, and on the first wrong letter slide the card one notch and start over, rereading letters you just looked at. That can be very slow on repetitive text.

KMP is like having a note on your card that says: "if you got this many letters right and then failed, you already know the last few letters you read are also the start of the word, so slide the card this far and carry on from where you are." You never look back at the scroll.

Rabin-Karp is a different trick: give every stretch of the scroll a fingerprint number that you can update as you slide, using only the letter leaving and the letter arriving. You compare fingerprints instead of letters, and only check letter by letter when the fingerprints agree.

Palindromes have their own shortcut: inside a big palindrome, the right half is a mirror of the left half, so anything you learned on the left you get for free on the right.

## Practice questions

1. Construct a text and pattern of your own on which naive matching does about $nm$ comparisons. Why does it fail to be faster?
2. Compute the prefix function of `abcabcd` and of `aabaab`.
3. Explain why the borders of a string, longest first, are $\pi[i], \pi[\pi[i]-1], \ldots$.
4. Give the amortized argument that KMP's inner `while` loop runs at most $n$ times in total.
5. Compute the Z-function of `abacaba`. Where does the Z-box come from, and why does copying $z[i-l]$ need to be capped at $r - i$?
6. Write the rolling update for a polynomial hash and say which term "removes" the outgoing character.
7. Two different strings of length 1000 are hashed with a random base modulo a prime near $10^9$. Bound the probability that they collide. Now you insert $10^5$ distinct substrings into a set of hashes: roughly how many collisions should you expect?
8. Why must the modulus be prime for the collision bound, and why is a random base better than a fixed one?
9. In the longest duplicate substring solution, what property justifies binary search on the length, and what is the overall complexity?
10. Use the prefix function to find the smallest period of `abcabcab`. Is that string a repetition of a shorter string?
11. Why does `s + "#" + reversed(s)` find the longest palindromic prefix?
12. What does the maximum of the LCP array tell you, and how do you count distinct substrings from the suffix and LCP arrays?

::: details Answers
1. Text `aaaa...a` (length $n$) and pattern `aaa...ab` (length $m$). Every alignment matches $m - 1$ characters before failing on `b`, then the next alignment rereads $m - 2$ of the same characters. The naive method keeps no memory of what it read.
2. `abcabcd`: `[0, 0, 0, 1, 2, 3, 0]`. `aabaab`: `[0, 1, 0, 1, 2, 3]`.
3. Any border of a border is a border, because it is a prefix of a prefix and a suffix of a suffix. Conversely, the second-longest border is shorter than the longest and is a prefix and a suffix of the whole, so it is a prefix and a suffix of the longest border, hence one of its borders. The longest border of the longest border is therefore the second-longest border, and so on.
4. $k$ increases by at most 1 per text character, so by at most $n$ in total. Each `while` iteration decreases $k$ by at least 1 and $k \ge 0$. Total decreases cannot exceed total increases, so at most $n$ `while` iterations overall.
5. `[7, 0, 1, 0, 3, 0, 1]`. The Z-box $[l, r)$ is the rightmost-reaching segment known to equal a prefix. Inside it, $s[i..r-1]$ copies $s[i-l..r-l-1]$, so $z[i-l]$ applies, but only up to $r$: beyond the box we have no information, so the copied value must be capped at $r - i$ and then extended by comparison.
6. $h' = ((h - s_i B^{m-1}) \cdot B + s_{i+m}) \bmod M$. The term $s_i B^{m-1}$ is the outgoing character's contribution, subtracted before the shift.
7. At most $999 / M \approx 10^{-6}$. For $10^5$ substrings there are about $5 \times 10^9$ pairs, so roughly $5 \times 10^9 / 10^9 \approx 5$ expected colliding pairs (using about $1/M$ per pair for random-looking hashes). That is why you verify or use a larger modulus.
8. Modulo a prime, the integers form a field, where a nonzero polynomial of degree $d$ has at most $d$ roots. Modulo a composite number that bound fails. A random base means no input can be prepared in advance to hit one of the few bad bases.
9. Monotonicity: a duplicate of length $L$ implies duplicates of every shorter length (its prefixes). Each check is $O(n)$ expected, and there are $O(\log n)$ checks, so $O(n \log n)$ expected time and $O(n)$ space.
10. $\pi$ of `abcabcab` ends in 5, so the smallest period is $8 - 5 = 3$. Since 3 does not divide 8, it is not a repetition (it is `abc` repeated with a partial copy at the end).
11. A prefix of $s$ is a palindrome exactly when it equals a suffix of `reversed(s)`. The last prefix-function value of the combined string is the longest prefix of the whole that is also a suffix, which is the longest prefix of $s$ that is a suffix of `reversed(s)`. The `#` stops it from being longer than $s$.
12. The maximum LCP is the length of the longest substring occurring at least twice. Distinct substrings: $\sum_i (n - \text{sa}[i] - \text{lcp}[i])$, since each suffix adds its length in prefixes, minus those it shares with its sorted neighbor.
:::

```python
def test_practice_answers():
    assert prefix_function("abcabcd") == [0, 0, 0, 1, 2, 3, 0]
    assert prefix_function("aabaab") == [0, 1, 0, 1, 2, 3]
    assert z_function("abacaba") == [7, 0, 1, 0, 3, 0, 1]
    assert len("abcabcab") - prefix_function("abcabcab")[-1] == 3 and not is_repetition("abcabcab")
```

## Suggested problems

- [28. Find the Index of the First Occurrence in a String](https://leetcode.com/problems/find-the-index-of-the-first-occurrence-in-a-string/): implement KMP or Z once.
- [459. Repeated Substring Pattern](https://leetcode.com/problems/repeated-substring-pattern/): periods from the prefix function.
- [1392. Longest Happy Prefix](https://leetcode.com/problems/longest-happy-prefix/): the last value of $\pi$.
- [796. Rotate String](https://leetcode.com/problems/rotate-string/): search in `s + s`.
- [686. Repeated String Match](https://leetcode.com/problems/repeated-string-match/): repeat until long enough, then search.
- [214. Shortest Palindrome](https://leetcode.com/problems/shortest-palindrome/): prefix function on `s + "#" + reversed(s)`.
- [187. Repeated DNA Sequences](https://leetcode.com/problems/repeated-dna-sequences/): rolling 2-bit encoding.
- [1044. Longest Duplicate Substring](https://leetcode.com/problems/longest-duplicate-substring/): binary search plus rolling hash, or a suffix array.
- [5. Longest Palindromic Substring](https://leetcode.com/problems/longest-palindromic-substring/): expand around center, or Manacher.
- [647. Palindromic Substrings](https://leetcode.com/problems/palindromic-substrings/): count with either method.
- [336. Palindrome Pairs](https://leetcode.com/problems/palindrome-pairs/): combines palindrome checks with hashing or a trie.

## Further reading

- [CP-Algorithms: Prefix function, Knuth-Morris-Pratt](https://cp-algorithms.com/string/prefix-function.html), [Z-function](https://cp-algorithms.com/string/z-function.html), [String hashing](https://cp-algorithms.com/string/string-hashing.html), [Suffix array](https://cp-algorithms.com/string/suffix-array.html) and [Manacher's algorithm](https://cp-algorithms.com/string/manacher.html). Careful derivations with proofs and many applications (CC BY-SA).
- Jeff Erickson, [*Algorithms*, lecture notes on string matching](https://jeffe.cs.illinois.edu/teaching/algorithms/notes/07-strings.pdf) (free to read). A rigorous treatment from the author's freely available algorithms book.
- Donald Knuth, James Morris and Vaughan Pratt, "Fast pattern matching in strings", *SIAM Journal on Computing*, 1977. The original KMP paper.
- Richard Karp and Michael Rabin, "Efficient randomized pattern-matching algorithms", *IBM Journal of Research and Development*, 1987. The original Rabin-Karp paper, including the randomized analysis.
- Udi Manber and Gene Myers, "Suffix arrays: a new method for on-line string searches", *SIAM Journal on Computing*, 1993. Where suffix arrays were introduced.
