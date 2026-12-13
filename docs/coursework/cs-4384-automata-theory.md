---
title: "CS 4384 Automata Theory (UT Dallas): exam review"
description: "UT Dallas CS 4384 Automata Theory exam review: DFAs, NFA to DFA, regex, pumping lemmas, CFGs, PDAs, Turing machines and undecidability."
---

# CS 4384 Automata Theory (UT Dallas): exam review

## Where this fits

CS 4384 Automata Theory at UT Dallas studies abstract models of computation. The catalog description lists deterministic and nondeterministic finite automata, regular expressions and regular sets, context-free grammars, pushdown automata and context-free languages, and selected topics on Turing machines and undecidability. Public syllabi use Sipser's *Introduction to the Theory of Computation*, with exams built from constructions (design an automaton or grammar, convert one model to another) and proofs (show a language is not regular, show a problem is undecidable). The only prerequisite is discrete math, and the proof techniques from it, especially induction and contradiction, carry most of the weight.

This page is a finals-week review: the constructions as step-by-step procedures, the proof templates, worked examples and a practice exam. The ideas are taught from the ground up in the chapters below.

| Course topic | Where it is taught in depth |
|---|---|
| Sets, strings, proof by induction and contradiction | [Discrete math and proofs](../math/discrete-math) |
| DFAs, NFAs, regular expressions | [Automata and computability](../systems-and-theory/automata-theory); conversions and minimization on this page |
| Closure properties, the pumping lemma | [Automata and computability](../systems-and-theory/automata-theory); proof templates on this page |
| Context-free grammars, ambiguity, Chomsky normal form | [Automata and computability](../systems-and-theory/automata-theory), [Programming language paradigms](../systems-and-theory/programming-language-paradigms); CNF and CYK on this page |
| Pushdown automata, the CFL pumping lemma | [Automata and computability](../systems-and-theory/automata-theory); this page |
| Turing machines, decidability, the halting problem, Rice's theorem | [Automata and computability](../systems-and-theory/automata-theory); reduction templates on this page |
| Where this theory is used: lexers and parsers | [CS 6353: Compiler Construction](./cs-6353-compiler-construction) |
| Complexity beyond decidability (P and NP) | [CS 6363: Design and Analysis of Computer Algorithms](./cs-6363-algorithms) |

## Finite automata

### DFAs

A **DFA** is a 5-tuple $(Q, \Sigma, \delta, q_0, F)$: finite states, an alphabet, a transition function $\delta : Q \times \Sigma \to Q$ that gives **exactly one** next state for every state and symbol, a start state and a set of accepting states. It accepts a string if reading it from $q_0$ ends in $F$. A language is **regular** if some DFA recognizes it.

**Designing a DFA.** Decide what the machine must remember about the prefix read so far, and make one state per possible memory. The memory must be finite and must be enough to decide the future.

**Worked example: binary numbers divisible by 3**, read most significant bit first. Reading bit $b$ turns value $v$ into $2v + b$, so it is enough to remember $v \bmod 3$. The states are the remainders 0, 1, 2 and $\delta(r, b) = (2r + b) \bmod 3$.

<figure>
<svg viewBox="0 0 360 170" width="360" role="img" aria-label="DFA with states 0, 1 and 2 in a row. State 0 is the start and the only accepting state. 0 loops on input 0. 0 and 1 go to each other on input 1. 1 and 2 go to each other on input 0. 2 loops on input 1.">
  <defs><marker id="dfa3-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.4">
    <circle cx="60" cy="100" r="22"/><circle cx="60" cy="100" r="17"/><circle cx="180" cy="100" r="22"/><circle cx="300" cy="100" r="22"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.2" marker-end="url(#dfa3-arr)">
    <path d="M8 100 L36 100"/>
    <path d="M78 88 Q120 62 161 88"/><path d="M162 112 Q120 138 79 112"/>
    <path d="M198 88 Q240 62 281 88"/><path d="M282 112 Q240 138 199 112"/>
    <path d="M50 80 C35 40 85 40 70 79"/><path d="M290 80 C275 40 325 40 310 79"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="14" text-anchor="middle">
    <text x="60" y="105">0</text><text x="180" y="105">1</text><text x="300" y="105">2</text>
    <text x="120" y="64">1</text><text x="120" y="150">1</text><text x="240" y="64">0</text><text x="240" y="150">0</text>
    <text x="60" y="42">0</text><text x="300" y="42">1</text>
  </g>
</svg>
<figcaption>A DFA for binary numbers divisible by 3. Each state is the remainder of the prefix read so far; state 0 is both the start and the accepting state. Reading 110 (six) goes 0, 1, 0, 0 and accepts.</figcaption>
</figure>

### NFAs and the subset construction

An **NFA** may have zero, one or several transitions on a symbol, plus $\varepsilon$-transitions that consume nothing. It accepts if **some** sequence of choices ends in an accepting state. NFAs are often far smaller to design, and they recognize exactly the regular languages, because of the **subset construction**:

1. The DFA start state is $E(\{q_0\})$, the $\varepsilon$-closure of the NFA start state (everything reachable by $\varepsilon$-moves alone).
2. From a DFA state $S$ (a set of NFA states) on symbol $a$, go to $E\big(\bigcup_{q \in S} \delta(q, a)\big)$.
3. A DFA state is accepting if it contains any NFA accepting state.
4. Build only the sets reachable from the start. The empty set, if it appears, is a dead state.

**Worked example.** "The second-to-last symbol is 1" has a 3-state NFA: $q_0$ loops on 0 and 1 and also moves to $q_1$ on 1, then $q_1$ moves to the accepting $q_2$ on either symbol. The construction yields four DFA states, $\{q_0\}$, $\{q_0, q_1\}$, $\{q_0, q_2\}$ and $\{q_0, q_1, q_2\}$, which are exactly "the last two symbols were 00, 01, 10, 11". The "$k$-th from last is 1" family needs $2^k$ DFA states, which shows the exponential blowup can really happen.

```python
from itertools import product


def run_dfa(delta, start, accepting, word):
    state = start
    for symbol in word:
        state = delta[(state, symbol)]
    return state in accepting


def epsilon_closure(nfa, states):
    stack, closure = list(states), set(states)
    while stack:
        q = stack.pop()
        for r in nfa.get((q, ""), set()):
            if r not in closure:
                closure.add(r)
                stack.append(r)
    return frozenset(closure)


def subset_construction(nfa, start, accepting, alphabet):
    """nfa maps (state, symbol) -> set of states; symbol '' is epsilon. Returns an equivalent DFA."""
    d_start = epsilon_closure(nfa, {start})
    delta, todo, seen = {}, [d_start], {d_start}
    while todo:
        current = todo.pop()
        for a in alphabet:
            moved = set().union(*(nfa.get((q, a), set()) for q in current)) if current else set()
            nxt = epsilon_closure(nfa, moved)
            delta[(current, a)] = nxt
            if nxt not in seen:
                seen.add(nxt)
                todo.append(nxt)
    return delta, d_start, {s for s in seen if s & accepting}, seen


def all_words(alphabet, max_len):
    for n in range(max_len + 1):
        for letters in product(alphabet, repeat=n):
            yield "".join(letters)


MOD3 = {(r, b): (2 * r + int(b)) % 3 for r in range(3) for b in "01"}
SECOND_LAST = {("q0", "0"): {"q0"}, ("q0", "1"): {"q0", "q1"}, ("q1", "0"): {"q2"}, ("q1", "1"): {"q2"}}


def test_finite_automata():
    for w in all_words("01", 10):
        if w:
            assert run_dfa(MOD3, 0, {0}, w) == (int(w, 2) % 3 == 0)
    delta, start, acc, states = subset_construction(SECOND_LAST, "q0", {"q2"}, "01")
    assert len(states) == 4
    for w in all_words("01", 9):
        assert run_dfa(delta, start, acc, w) == (len(w) >= 2 and w[-2] == "1")
    # epsilon moves: an NFA for a* b* built with an epsilon edge from the a-loop to the b-loop.
    eps = {("p", "a"): {"p"}, ("p", ""): {"r"}, ("r", "b"): {"r"}}
    delta, start, acc, _ = subset_construction(eps, "p", {"r"}, "ab")
    assert start == {"p", "r"}
    for w in all_words("ab", 7):
        assert run_dfa(delta, start, acc, w) == (w == "a" * w.count("a") + "b" * w.count("b"))
```

### Regular expressions

Regular expressions use union ($R_1 \cup R_2$, often written $R_1 + R_2$ or $R_1 \mid R_2$), concatenation and star, plus $\varepsilon$ and $\emptyset$. **Kleene's theorem**: regular expressions, NFAs and DFAs describe the same languages.

- **Regex to NFA (Thompson's construction).** Build small NFAs for symbols, then glue them with $\varepsilon$-edges: for union add a new start with $\varepsilon$-edges to both; for concatenation link the first's accepting states to the second's start; for star add a new accepting start state and $\varepsilon$-edges from the old accepting states back to the old start.
- **DFA to regex (state elimination).** Add a new start state and a single new accepting state joined by $\varepsilon$-edges. Remove the other states one at a time. When removing $q$ with a self-loop $S$, for every path $p \to q \to r$ with labels $A$ and $B$, add $A S^* B$ to the label of $p \to r$ (in union with what was there). The label left between start and end is the answer.

**Worked example.** The DFA for "odd number of $a$'s" over $\{a, b\}$ has states $E$ (start) and $O$ (accepting): $b$ loops on each, $a$ switches. Eliminating $E$ after adding the new start and end gives $b^*a\,(b \cup ab^*a)^*$: some $b$'s, the first $a$ reaching $O$, then any number of trips that stay odd.

Useful patterns: "no two consecutive $a$'s" is $(b \cup ab)^*(\varepsilon \cup a)$; "contains $aba$" is $\Sigma^* aba\, \Sigma^*$; "even length" is $(\Sigma\Sigma)^*$.

### Closure properties

Regular languages are closed under union, concatenation, star, **complement** (swap accepting and non-accepting states of a complete DFA), **intersection** (the product construction below), difference and reversal. The **product construction** runs two DFAs in parallel: states are pairs $(p, q)$, $\delta((p, q), a) = (\delta_1(p, a), \delta_2(q, a))$, and the accepting pairs are those where both accept (for intersection) or either accepts (for union).

Closure is also a proof tool. If $L$ were regular, then $L \cap 0^*1^*$ would be regular. For $L = \{w : w \text{ has equally many 0s and 1s}\}$ that intersection is $\{0^n1^n\}$, which is not regular, so $L$ is not regular.

### Minimizing a DFA

Two states are **distinguishable** if some string leads one to accept and the other to reject. The minimal DFA merges every group of indistinguishable states, and it is unique up to renaming (the Myhill-Nerode theorem).

**Table-filling algorithm.** Remove unreachable states. Mark every pair with one accepting and one non-accepting state. Then repeatedly mark $(p, q)$ if some symbol $a$ leads to an already marked pair $(\delta(p, a), \delta(q, a))$. When nothing changes, unmarked pairs are equivalent. The partition-refinement code below does the same thing a block at a time.

```python
def minimize(states, alphabet, delta, start, accepting):
    """Moore's partition refinement. Returns the number of states in the minimal DFA."""
    reachable, stack = {start}, [start]
    while stack:
        q = stack.pop()
        for a in alphabet:
            if delta[(q, a)] not in reachable:
                reachable.add(delta[(q, a)])
                stack.append(delta[(q, a)])
    block = {q: (q in accepting) for q in reachable}
    while True:
        signature = {q: (block[q],) + tuple(block[delta[(q, a)]] for a in alphabet) for q in reachable}
        if len(set(signature.values())) == len(set(block.values())):
            return len(set(block.values()))
        block = signature


def product_dfa(d1, s1, f1, d2, s2, f2, alphabet, mode="and"):
    states1 = {q for q, _ in d1}
    states2 = {q for q, _ in d2}
    delta = {((p, q), a): (d1[(p, a)], d2[(q, a)]) for p in states1 for q in states2 for a in alphabet}
    keep = (lambda x, y: x and y) if mode == "and" else (lambda x, y: x or y)
    accepting = {(p, q) for p in states1 for q in states2 if keep(p in f1, q in f2)}
    return delta, (s1, s2), accepting


ENDS_IN_1 = {("A", "0"): "B", ("A", "1"): "C", ("B", "0"): "B", ("B", "1"): "D", ("C", "0"): "B",
             ("C", "1"): "E", ("D", "0"): "B", ("D", "1"): "E", ("E", "0"): "B", ("E", "1"): "E"}


def test_minimize_and_product():
    assert minimize("ABCDE", "01", ENDS_IN_1, "A", {"C", "D", "E"}) == 2
    assert minimize([0, 1, 2], "01", MOD3, 0, {0}) == 3                 # already minimal
    even_zeros = {(0, "0"): 1, (0, "1"): 0, (1, "0"): 0, (1, "1"): 1}
    last_one = {(0, "0"): 0, (0, "1"): 1, (1, "0"): 0, (1, "1"): 1}
    delta, start, acc = product_dfa(even_zeros, 0, {0}, last_one, 0, {1}, "01")
    for w in all_words("01", 8):
        assert run_dfa(delta, start, acc, w) == (w.count("0") % 2 == 0 and w.endswith("1"))
    assert minimize({q for q, _ in delta}, "01", delta, start, acc) == 3     # the two odd states merge
```

## Proving a language is not regular

### The pumping lemma template

If $L$ is regular, there is a **pumping length** $p$ such that every $s \in L$ with $|s| \ge p$ splits as $s = xyz$ with (1) $xy^iz \in L$ for all $i \ge 0$, (2) $|y| \ge 1$ and (3) $|xy| \le p$. The proof that $L$ is **not** regular is a game you must win against every move of an opponent:

1. Assume $L$ is regular, with pumping length $p$ (you do not get to choose $p$).
2. **You choose** a string $s \in L$ with $|s| \ge p$, written in terms of $p$.
3. **The opponent chooses** the split; you must handle **every** split with $|xy| \le p$ and $|y| \ge 1$.
4. **You choose** an $i$ (often 0 or 2) with $xy^iz \notin L$. Contradiction.

Choose $s$ so that condition (3) traps $y$ inside a single block. That is why the classic choices start with $p$ copies of one symbol.

<figure>
<svg viewBox="0 0 360 120" width="360" role="img" aria-label="The string a to the p, b to the p drawn as a bar. The first half is a's and the second half is b's. The split marks x and y both inside the a's, because the length of x y is at most p, and z covers the rest.">
  <g fill="none" stroke="currentColor" stroke-width="1.3">
    <rect x="20" y="40" width="320" height="28"/>
    <path d="M180 34 V74" stroke-dasharray="4 3"/>
    <path d="M80 40 V68 M130 40 V68" stroke-width="2"/>
    <path d="M20 84 V90 H180 V84"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="100" y="28">p copies of a</text><text x="260" y="28">p copies of b</text>
    <text x="50" y="59">x</text><text x="105" y="59">y</text><text x="235" y="59">z</text>
    <text x="100" y="106">|xy| ≤ p, so y is all a's</text>
  </g>
</svg>
<figcaption>Why $s = a^p b^p$ is the standard choice: whatever split the opponent picks, the condition on the length of xy forces y to contain only a's, so pumping changes the number of a's and nothing else.</figcaption>
</figure>

**Worked example: $L = \{0^n 1^m : n > m\}$.** Take $s = 0^{p+1}1^p$. Any split has $y = 0^k$ with $k \ge 1$. Pumping **down** ($i = 0$) gives $0^{p+1-k}1^p$, and $p + 1 - k \le p$, so it is not in $L$. Pumping up would not work here, since more 0s keep the string in $L$; picking the right $i$ is part of the proof.

**Worked example: $L = \{a^{n^2} : n \ge 0\}$.** Take $s = a^{p^2}$, so $1 \le |y| \le p$. Then $|xy^2z| = p^2 + |y|$ lies strictly between $p^2$ and $(p+1)^2 = p^2 + 2p + 1$, so it is not a perfect square.

```python
def pumping_defeats_every_split(in_language, s, p, choices_of_i=(0, 2)):
    """True if every split s = xyz with |xy| <= p and |y| >= 1 can be pumped out of the language."""
    for xy_len in range(1, p + 1):
        for y_len in range(1, xy_len + 1):
            x, y, z = s[:xy_len - y_len], s[xy_len - y_len:xy_len], s[xy_len:]
            if all(in_language(x + y * i + z) for i in choices_of_i):
                return False                   # the opponent found a split we cannot break
    return True


def is_anbn(w):
    n = len(w) // 2
    return w == "a" * n + "b" * n


def is_more_zeros(w):
    k = len(w) - len(w.lstrip("0"))
    return set(w[k:]) <= {"1"} and k > len(w) - k


def test_pumping():
    for p in range(1, 9):
        assert pumping_defeats_every_split(is_anbn, "a" * p + "b" * p, p)
        assert pumping_defeats_every_split(is_more_zeros, "0" * (p + 1) + "1" * p, p, choices_of_i=(0,))
        assert not pumping_defeats_every_split(is_more_zeros, "0" * (p + 1) + "1" * p, p, choices_of_i=(2,))
    # A regular language can always be pumped: (ab)* with s = (ab)^p and y = "ab".
    assert not pumping_defeats_every_split(lambda w: w == "ab" * (len(w) // 2), "ab" * 4, 4)
```

## Context-free languages

### Grammars and ambiguity

A **context-free grammar** has variables, terminals, rules of the form $A \to w$ and a start variable. Design tips: generate matched parts together ($S \to aSb \mid \varepsilon$ for $a^nb^n$), use a union rule for "or" ($S \to S_1 \mid S_2$), and build each independent block with its own variable.

**Worked example.** $\{a^i b^j c^k : i = j \text{ or } j = k\}$:

$$
S \to XC \mid AY, \quad X \to aXb \mid \varepsilon, \quad C \to cC \mid \varepsilon, \quad A \to aA \mid \varepsilon, \quad Y \to bYc \mid \varepsilon
$$

A grammar is **ambiguous** if some string has two different leftmost derivations (equivalently, two parse trees). $E \to E + E \mid E \times E \mid a$ is ambiguous on $a + a \times a$. The fix is one variable per precedence level: $E \to E + T \mid T$, $T \to T \times F \mid F$, $F \to a \mid (E)$. Some languages, such as the one in the worked example above, are **inherently ambiguous**: every grammar for them is ambiguous (strings $a^nb^nc^n$ can be derived both ways).

### Chomsky normal form and CYK

In **Chomsky normal form** every rule is $A \to BC$ or $A \to a$ (plus $S \to \varepsilon$ if needed, with $S$ on no right side). Conversion: add a new start $S_0 \to S$; remove $\varepsilon$-rules (for each nullable variable, add copies of rules with it deleted); remove unit rules $A \to B$; replace terminals in long rules by new variables; split long right sides into pairs. In CNF every derivation of a string of length $n \ge 1$ takes exactly $2n - 1$ steps.

**Worked example.** $S \to aSb \mid ab$ becomes $S \to AT \mid AB$, $T \to SB$, $A \to a$, $B \to b$.

The **CYK algorithm** decides membership for a CNF grammar by [dynamic programming](../dsa/dynamic-programming) in $O(n^3 \cdot |G|)$: table cell $[i, j]$ holds the variables that derive the substring from position $i$ to $j$, built from shorter substrings.

```python
def cyk(grammar, start, word):
    """grammar: list of (head, body) with body a 1-tuple terminal or a 2-tuple of variables."""
    n = len(word)
    if n == 0:
        return False
    table = [[set() for _ in range(n)] for _ in range(n)]
    for i, ch in enumerate(word):
        table[i][i] = {head for head, body in grammar if body == (ch,)}
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            for split in range(i, j):
                for head, body in grammar:
                    if len(body) == 2 and body[0] in table[i][split] and body[1] in table[split + 1][j]:
                        table[i][j].add(head)
    return start in table[0][n - 1]


ANBN_CNF = [("S", ("A", "T")), ("S", ("A", "B")), ("T", ("S", "B")), ("A", ("a",)), ("B", ("b",))]


def test_cyk():
    for w in all_words("ab", 8):
        assert cyk(ANBN_CNF, "S", w) == (len(w) > 0 and is_anbn(w))
```

### Pushdown automata

A **PDA** is an NFA with a stack. A transition reads an input symbol (or $\varepsilon$), pops a stack symbol (or $\varepsilon$) and pushes a string, written $a, X \to Y$. PDAs recognize exactly the context-free languages, and nondeterminism matters: deterministic PDAs are strictly weaker (they cannot recognize the even-length palindromes, for example).

**Worked example: $\{a^nb^n : n \ge 0\}$.** Push a bottom marker $Z$ on an $\varepsilon$-move. In the reading-$a$ state, on $a$ push $A$. On $b$ pop $A$ and move to the reading-$b$ state, which keeps popping one $A$ per $b$. On $\varepsilon$ with $Z$ on top, pop it and accept. For palindromes $ww^R$ the PDA pushes the first half and **guesses** the middle with an $\varepsilon$-move, then matches the second half against the stack.

**CFG to PDA:** keep the current sentential form on the stack; when a variable is on top, replace it nondeterministically by a rule body; when a terminal is on top, match it with the input. So every CFL has a PDA, and the converse construction also holds.

### Limits: the CFL pumping lemma and closure

If $L$ is context-free, there is $p$ such that every $s \in L$ with $|s| \ge p$ splits as $s = uvxyz$ with $uv^ixy^iz \in L$ for all $i \ge 0$, $|vy| \ge 1$ and $|vxy| \le p$. Two pieces are pumped together, in step, which is how a CFL can keep two counts equal but not three.

**Worked example: $\{a^nb^nc^n\}$ is not context-free.** Take $s = a^pb^pc^p$. Since $|vxy| \le p$, the window $vxy$ touches at most two of the three blocks. Pumping up raises the count of at most two letters (or breaks the order if $v$ or $y$ straddles a boundary), so the three counts are no longer equal.

CFLs are closed under union, concatenation, star and intersection **with a regular language**, but **not** under intersection or complement: $\{a^nb^nc^m\}$ and $\{a^mb^nc^n\}$ are both context-free, yet their intersection is $\{a^nb^nc^n\}$.

## Turing machines and undecidability

### Turing machines

A **Turing machine** has a finite control and an infinite tape it can read and write, moving left or right one cell per step. It may accept, reject or run forever. Multi-tape and nondeterministic variants recognize the same languages (with polynomial or exponential slowdown), which is evidence for the **Church-Turing thesis**: Turing machines capture everything an algorithm can do.

**Worked example: a TM for $\{0^n1^n\}$.** Repeatedly cross off the leftmost 0 (write X), scan right to the first 1 and cross it off (write Y), return left to the X and step right. When no 0s remain, check that only Y's are left. Each pass is $O(n)$ steps and there are $n$ passes, so $O(n^2)$ total.

```python
TM_0N1N = {
    ("q0", "0"): ("X", +1, "q1"), ("q0", "Y"): ("Y", +1, "q3"), ("q0", "_"): ("_", +1, "accept"),
    ("q1", "0"): ("0", +1, "q1"), ("q1", "Y"): ("Y", +1, "q1"), ("q1", "1"): ("Y", -1, "q2"),
    ("q2", "0"): ("0", -1, "q2"), ("q2", "Y"): ("Y", -1, "q2"), ("q2", "X"): ("X", +1, "q0"),
    ("q3", "Y"): ("Y", +1, "q3"), ("q3", "_"): ("_", +1, "accept"),
}


def run_tm(rules, word, max_steps=10_000):
    """Missing transitions mean reject. Returns (accepted, steps)."""
    tape, head, state, steps = dict(enumerate(word)), 0, "q0", 0
    while state not in ("accept", "reject") and steps < max_steps:
        key = (state, tape.get(head, "_"))
        if key not in rules:
            return False, steps
        write, move, state = rules[key]
        tape[head] = write
        head += move
        steps += 1
    return state == "accept", steps


def test_turing_machine():
    for w in all_words("01", 8):
        n = len(w) // 2
        assert run_tm(TM_0N1N, w)[0] == (w == "0" * n + "1" * n)
    steps = [run_tm(TM_0N1N, "0" * n + "1" * n)[1] for n in (10, 20, 40)]
    assert 3.5 < steps[2] / steps[1] < 4.5                        # doubling n roughly quadruples the steps
```

### Decidable, recognizable, undecidable

A language is **decidable** if some TM halts on every input with the right answer, and **Turing-recognizable** if some TM accepts exactly its members (it may loop on non-members). Decidable implies recognizable. **$L$ is decidable if and only if both $L$ and its complement are recognizable** (run both machines in parallel; one must halt).

Decidable problems about weaker models: $A_{DFA}$ (does DFA $B$ accept $w$? simulate), $E_{DFA}$ (is $L(B)$ empty? check reachability of an accepting state), $EQ_{DFA}$ (build the symmetric difference with the product construction and test emptiness), $A_{CFG}$ (convert to CNF, run CYK) and $E_{CFG}$ (mark variables that generate terminal strings).

**The halting problem.** $A_{TM} = \{\langle M, w \rangle : M \text{ accepts } w\}$ is recognizable (simulate $M$) but undecidable, by diagonalization: if a decider $H$ existed, build $D$ that on input $\langle M \rangle$ runs $H$ on $\langle M, \langle M \rangle \rangle$ and does the opposite. Then $D$ on $\langle D \rangle$ accepts if and only if it does not accept. Consequently the complement of $A_{TM}$ is **not even recognizable**.

### Reduction template

To show a new language $B$ is undecidable, **reduce a known undecidable language to it**: assume a decider $R$ for $B$ and use it to build a decider for $A_{TM}$. For a **mapping reduction** $A \le_m B$, give a computable $f$ with $w \in A \iff f(w) \in B$. If $A$ is undecidable, so is $B$; if $A$ is not recognizable, neither is $B$.

**Worked example.** $E_{TM} = \{\langle M \rangle : L(M) = \emptyset\}$ is undecidable. Given $\langle M, w \rangle$, build $M_1$: "on input $x$, if $x \ne w$ reject; otherwise run $M$ on $w$." Then $L(M_1)$ is empty exactly when $M$ does not accept $w$. A decider for $E_{TM}$, run on $\langle M_1 \rangle$, would decide $A_{TM}$.

**Rice's theorem** packages this: every non-trivial property of the **language** a TM recognizes is undecidable. "$L(M)$ is regular", "$L(M)$ contains 101" and "$L(M)$ is finite" are all undecidable. Properties of the machine's **description** or its running behavior for bounded time ("$M$ has 5 states", "$M$ moves left within 10 steps on input $\varepsilon$") are not covered and are often decidable.

| Class | Model | Closed under complement? | Example not in the class |
|---|---|---|---|
| Regular | DFA, NFA, regex | Yes | $a^nb^n$ |
| Context-free | CFG, PDA | No | $a^nb^nc^n$ |
| Decidable | TM that always halts | Yes | $A_{TM}$ |
| Recognizable | TM | No | complement of $A_{TM}$ |

## Common exam mistakes

- **Leaving a DFA incomplete.** Every state needs a transition on every symbol; add a dead state if necessary. (NFAs may omit transitions.)
- **Forgetting $\varepsilon$-closures** in the subset construction, especially for the start state.
- **Complementing an NFA by swapping accepting states.** That only works on a complete DFA.
- **Choosing the split in a pumping proof.** You choose $s$ and $i$; the opponent chooses the split, and your argument must cover all of them.
- **Using a string whose length does not depend on $p$**, or one not in the language.
- **Using the pumping lemma to prove a language is regular.** It can only show non-regularity.
- **Treating $\{a^nb^n\}$ as a subset problem.** A non-regular language can have regular subsets and supersets ($\Sigma^*$ is regular), so "contains a non-regular language" proves nothing.
- **Concluding a grammar is unambiguous** because you found one parse tree. Ambiguity needs one string with two trees; unambiguity needs an argument for all strings.
- **Saying CFLs are closed under intersection.** Only intersection with a regular language preserves context-freeness.
- **Reducing in the wrong direction.** To show $B$ undecidable, reduce $A_{TM}$ (or another known undecidable problem) to $B$, not $B$ to $A_{TM}$.
- **Applying Rice's theorem to properties of the machine** rather than of its language.

## Explain it simply

Automata theory asks how much memory a machine needs to answer a question about a string. A machine with a fixed handful of states, like a turnstile, can check simple patterns such as "ends in 01" or "the number is divisible by 3", but it cannot count arbitrarily high, so it cannot check that a string has as many a's as b's. Add a stack of plates, and the machine can match things up in nested pairs, which is exactly what programming language syntax needs. Add an unlimited notebook it can reread and erase, and you have a Turing machine, which can do anything any computer can do. Even that has limits: no program can look at every other program and correctly predict whether it will ever stop.

**Analogy.** A finite automaton is a person counting on their fingers: fine up to ten, helpless beyond. A pushdown automaton is a person stacking plates, who can check that every opening bracket has a closing one by adding and removing plates. A Turing machine is a person with unlimited scratch paper.

## Practice questions

A practice exam in the style of a CS 4384 exam. Work each on paper before opening the answers.

1. Give a DFA (state table) for binary strings that contain an even number of 0s and end in 1.
2. Give the DFA for binary numbers divisible by 3 read most significant bit first, and trace it on 1001 and 1100.
3. Convert the NFA for "second-to-last symbol is 1" ($q_0$ loops on 0 and 1, $q_0 \xrightarrow{1} q_1$, $q_1 \xrightarrow{0,1} q_2$, $q_2$ accepting) to a DFA with the subset construction. Give the transition table.
4. An NFA has $p \xrightarrow{\varepsilon} q$, $q \xrightarrow{\varepsilon} r$, $r \xrightarrow{a} p$ and $q \xrightarrow{b} s$. What is $E(\{p\})$? From the DFA start state, where does the subset construction go on $a$ and on $b$?
5. Write a regular expression for strings over $\{a, b\}$ with no two consecutive $a$'s.
6. Use state elimination to find a regular expression for strings over $\{a, b\}$ with an odd number of $a$'s.
7. A DFA over $\{0, 1\}$ has states A (start) to E, accepting states C, D, E, and transitions A: 0→B, 1→C; B: 0→B, 1→D; C: 0→B, 1→E; D: 0→B, 1→E; E: 0→B, 1→E. Minimize it and describe its language.
8. Prove that $\{0^n1^m : n > m\}$ is not regular.
9. Prove that $\{w \in \{0,1\}^* : w \text{ has equally many 0s and 1s}\}$ is not regular, using closure properties.
10. Prove that $\{a^{n^2} : n \ge 0\}$ is not regular.
11. Give a CFG for $\{a^ib^jc^k : i = j \text{ or } j = k\}$.
12. Show that $E \to E + E \mid E \times E \mid a$ is ambiguous, and give an unambiguous grammar for the same language in which $\times$ binds tighter.
13. Convert $S \to aSb \mid ab$ to Chomsky normal form, and use CYK (or a derivation) to show $aabb$ is generated.
14. Describe a PDA for $\{w \# w^R : w \in \{a, b\}^*\}$. Why is the PDA for $\{ww^R\}$ necessarily nondeterministic?
15. Prove that $\{a^nb^nc^n : n \ge 0\}$ is not context-free.
16. Show that context-free languages are not closed under intersection. Why does this imply they are not closed under complement?
17. Describe a Turing machine that decides $\{0^n1^n : n \ge 0\}$ and give its running time.
18. Which are decidable? (a) Does DFA $B$ accept some string of even length? (b) Does TM $M$ accept the empty string? (c) Does TM $M$ have more than 10 states? (d) Is $L(M)$ regular?
19. Show that $HALT_{TM} = \{\langle M, w \rangle : M \text{ halts on } w\}$ is undecidable by reducing from $A_{TM}$.
20. Prove that if a language and its complement are both Turing-recognizable, the language is decidable. Use this to show the complement of $A_{TM}$ is not recognizable.

::: details Answers
1. Track (parity of 0s, whether the last symbol was 1). States: $E_0$ (even, last not 1; start), $E_1$ (even, last 1; accepting), $O_0$ (odd, last not 1), $O_1$ (odd, last 1). On 0 parity flips and "last 1" becomes false: $E_0, E_1 \to O_0$ and $O_0, O_1 \to E_0$. On 1 parity stays and "last 1" becomes true: $E_0, E_1 \to E_1$ and $O_0, O_1 \to O_1$. The product construction gives these four states, but $O_0$ and $O_1$ are equivalent: from either, the string is accepted exactly when the rest has an odd number of 0s and ends in 1, because the last symbol so far is about to be overwritten. Merging them gives a minimal DFA with 3 states, $E_0$, $E_1$ and $O$ (on 0 to $E_0$, on 1 to itself).
2. States 0, 1, 2, $\delta(r, b) = (2r + b) \bmod 3$, start and accept 0. On 1001 (nine): 0, 1, 2, 1, 0, accept. On 1100 (twelve): 0, 1, 0, 0, 0, accept.
3. Start $\{q_0\}$. $\{q_0\}$: 0 → $\{q_0\}$, 1 → $\{q_0, q_1\}$. $\{q_0, q_1\}$: 0 → $\{q_0, q_2\}$, 1 → $\{q_0, q_1, q_2\}$. $\{q_0, q_2\}$: 0 → $\{q_0\}$, 1 → $\{q_0, q_1\}$. $\{q_0, q_1, q_2\}$: 0 → $\{q_0, q_2\}$, 1 → $\{q_0, q_1, q_2\}$. Accepting: the two sets containing $q_2$.
4. $E(\{p\}) = \{p, q, r\}$. On $a$: only $r$ moves, to $p$, and $E(\{p\}) = \{p, q, r\}$ again. On $b$: only $q$ moves, to $s$, and $E(\{s\}) = \{s\}$.
5. $(b \cup ab)^*(\varepsilon \cup a)$. Every $a$ except possibly a final one is immediately followed by $b$.
6. States $E$ (start) and $O$ (accept) with $b$-loops and $a$-edges between them. Add new start $s \xrightarrow{\varepsilon} E$ and end $O \xrightarrow{\varepsilon} f$. Eliminate $E$: the path $O \to E \to O$ adds $ab^*a$ to $O$'s loop, and $s \to E \to O$ becomes $b^*a$. Eliminate $O$ (loop $b \cup ab^*a$): $b^*a(b \cup ab^*a)^*$.
7. Accepting and non-accepting differ, so start with $\{A, B\}$ and $\{C, D, E\}$. A and B both go to B on 0 and to the accepting block on 1, so they stay together. C, D, E all go to B on 0 and to E on 1, so they stay together. The minimal DFA has 2 states: the language is binary strings ending in 1.
8. Assume regular with pumping length $p$. Take $s = 0^{p+1}1^p \in L$. Any split with $|xy| \le p$, $|y| \ge 1$ has $y = 0^k$, $k \ge 1$. Then $xy^0z = 0^{p+1-k}1^p$ has at most as many 0s as 1s, so it is not in $L$. Contradiction.
9. If $L$ were regular, $L \cap 0^*1^*$ would be regular since regular languages are closed under intersection. But $L \cap 0^*1^* = \{0^n1^n\}$, which is not regular. So $L$ is not regular.
10. Assume regular with pumping length $p$; take $s = a^{p^2}$. For any split, $1 \le |y| \le p$, so $p^2 < |xy^2z| = p^2 + |y| \le p^2 + p < (p+1)^2$. The length is not a perfect square, so $xy^2z \notin L$.
11. $S \to XC \mid AY$, $X \to aXb \mid \varepsilon$, $C \to cC \mid \varepsilon$, $A \to aA \mid \varepsilon$, $Y \to bYc \mid \varepsilon$. The first branch makes $i = j$ with any number of $c$'s; the second makes $j = k$ with any number of $a$'s.
12. $a + a \times a$ has two leftmost derivations: $E \Rightarrow E + E \Rightarrow a + E \Rightarrow a + E \times E \Rightarrow \cdots$ (multiplication under the addition) and $E \Rightarrow E \times E \Rightarrow E + E \times E \Rightarrow \cdots$ (addition under the multiplication). Unambiguous: $E \to E + T \mid T$, $T \to T \times F \mid F$, $F \to a$.
13. $S \to AT \mid AB$, $T \to SB$, $A \to a$, $B \to b$. Derivation: $S \Rightarrow AT \Rightarrow aT \Rightarrow aSB \Rightarrow aABB \Rightarrow aaBB \Rightarrow aabB \Rightarrow aabb$, seven steps $= 2 \cdot 4 - 1$. In CYK, the middle $ab$ yields $S$, then $S$ with the last $b$ yields $T$, and $A$ with $T$ yields $S$ for the whole string.
14. Push each $a$ or $b$ until reading $\#$; then switch to a matching state that pops one symbol per input symbol and requires them to be equal; accept when the input ends with only the bottom marker left. Without the $\#$, the machine cannot know where the middle is, so it must guess with an $\varepsilon$-move at every position, and no deterministic PDA recognizes even-length palindromes.
15. Assume context-free with pumping length $p$; take $s = a^pb^pc^p$. Since $|vxy| \le p$, $vxy$ cannot contain both an $a$ and a $c$. If $v$ or $y$ contains two kinds of letters, $uv^2xy^2z$ has letters out of order. Otherwise $v$ and $y$ each contain one kind, so pumping up increases at most two of the three counts while $|vy| \ge 1$ guarantees one increases. Either way $uv^2xy^2z \notin L$.
16. $L_1 = \{a^nb^nc^m\}$ and $L_2 = \{a^mb^nc^n\}$ are context-free, but $L_1 \cap L_2 = \{a^nb^nc^n\}$ is not. If CFLs were closed under complement, then $L_1 \cap L_2 = \overline{\overline{L_1} \cup \overline{L_2}}$ would be context-free, since they are closed under union.
17. Reject if a 1 is followed by a 0 (one scan). Then repeat: cross off the leftmost 0, scan right and cross off the leftmost 1 (reject if there is none), return left. When no 0 remains, accept if no uncrossed 1 remains, else reject. Each pass is $O(n)$ and there are at most $n/2$ passes: $O(n^2)$.
18. (a) Decidable: intersect with the even-length DFA by the product construction and test emptiness by reachability. (b) Undecidable: a non-trivial property of $L(M)$ (whether it contains $\varepsilon$), by Rice's theorem. (c) Decidable: read the description and count. (d) Undecidable by Rice's theorem.
19. Suppose $R$ decides $HALT_{TM}$. Decide $A_{TM}$ on $\langle M, w \rangle$: run $R$; if $M$ does not halt on $w$, reject; if it halts, simulate $M$ on $w$ (which now must finish) and return its answer. That decides $A_{TM}$, which is impossible, so no $R$ exists.
20. Let $M_1$ recognize $L$ and $M_2$ recognize $\overline{L}$. On input $w$, run both alternately one step at a time. Every $w$ is in exactly one of the two, so one machine eventually accepts; accept if it is $M_1$, reject if it is $M_2$. That always halts, so $L$ is decidable. $A_{TM}$ is recognizable but not decidable, so its complement cannot be recognizable.
:::

```python
def test_practice_answers():
    # Q1: the four-state DFA.
    q1 = {}
    for parity in "EO":
        for last in "01":
            q1[(parity + last, "0")] = ("O" if parity == "E" else "E") + "0"
            q1[(parity + last, "1")] = parity + "1"
    for w in all_words("01", 9):
        assert run_dfa(q1, "E0", {"E1"}, w) == (w.count("0") % 2 == 0 and w.endswith("1"))
    assert minimize({q for q, _ in q1}, "01", q1, "E0", {"E1"}) == 3
    # Q2: traces.
    state, seen = 0, [0]
    for b in "1001":
        state = MOD3[(state, b)]
        seen.append(state)
    assert seen == [0, 1, 2, 1, 0]
    # Q4: epsilon closures.
    nfa = {("p", ""): {"q"}, ("q", ""): {"r"}, ("r", "a"): {"p"}, ("q", "b"): {"s"}}
    delta, start, _, _ = subset_construction(nfa, "p", {"s"}, "ab")
    assert start == {"p", "q", "r"} and delta[(start, "a")] == start and delta[(start, "b")] == {"s"}
    # Q5 and Q6, checked against brute force with Python's regex engine.
    import re
    for w in all_words("ab", 9):
        assert bool(re.fullmatch(r"(b|ab)*(a)?", w)) == ("aa" not in w)
        assert bool(re.fullmatch(r"b*a(b|ab*a)*", w)) == (w.count("a") % 2 == 1)
    # Q11: derive every string of length at most 6 from the grammar itself, then compare.
    q11 = {"S": ["XC", "AY"], "X": ["aXb", ""], "C": ["cC", ""], "A": ["aA", ""], "Y": ["bYc", ""]}
    gen, seen, todo = set(), {"S"}, ["S"]
    while todo:
        form = todo.pop()
        spot = next((i for i, ch in enumerate(form) if ch.isupper()), None)
        if spot is None:
            gen.add(form)
            continue
        for body in q11[form[spot]]:
            new_form = form[:spot] + body + form[spot + 1:]
            if sum(ch.islower() for ch in new_form) <= 6 and new_form not in seen:
                seen.add(new_form)
                todo.append(new_form)
    for w in all_words("abc", 6):
        i, j, k = w.count("a"), w.count("b"), w.count("c")
        ordered = w == "a" * i + "b" * j + "c" * k
        assert (w in gen) == (ordered and (i == j or j == k))
    # Q13.
    assert cyk(ANBN_CNF, "S", "aabb") and not cyk(ANBN_CNF, "S", "abab")
```

## Further reading

- [MIT OpenCourseWare 18.404J Theory of Computation](https://ocw.mit.edu/courses/18-404j-theory-of-computation-fall-2020/) taught by Michael Sipser (CC BY-NC-SA). Free video lectures that follow the course textbook closely.
- [Models of Computation](https://jeffe.cs.illinois.edu/teaching/algorithms/#models) by Jeff Erickson (Creative Commons). Free lecture notes on regular languages, NFAs, context-free languages and Turing machines, with many exercises.
- [JFLAP](https://www.jflap.org/). Free software to draw and simulate DFAs, NFAs, PDAs, grammars and Turing machines, and to run the conversions on this page step by step.
- [Automata and computability](../systems-and-theory/automata-theory) in this book, for the intuition behind every topic here.
- [UT Dallas undergraduate catalog: CS 4384](https://catalog.utdallas.edu/2025/undergraduate/courses/cs4384). The official course description.
