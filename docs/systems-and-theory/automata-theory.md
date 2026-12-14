---
title: "Automata and computability"
description: "Finite automata and regular languages, context-free grammars and pushdown automata, Turing machines, and why the halting problem is undecidable."
---

# Automata and computability

**Automata theory** studies abstract machines and the languages they can recognize: finite automata for regular languages, pushdown automata for context-free languages, and Turing machines for everything computable. **Computability** asks which problems no algorithm can solve, such as the halting problem.

## Where this fits

Most of computer science asks "how do we compute this, and how fast?". This chapter asks a prior question: **what can be computed at all, and how much machinery does it take?**

The method is to define very simple abstract machines, each a little more powerful than the last, and to study exactly which problems each one can solve:

| Machine | Memory | Recognizes |
|---|---|---|
| Finite automaton | A fixed number of states, nothing else | Regular languages |
| Pushdown automaton | States plus one stack | Context-free languages |
| Turing machine | States plus an unbounded tape | Everything computable |

This maps to CS 4384 Automata Theory at UT Dallas: finite automata and regular expressions, context-free grammars and pushdown automata, Turing machines and undecidability.

It is theory with direct practical consequences. Regular expressions are finite automata. Every compiler's first two phases are a finite automaton and a pushdown automaton (see [CS 6353: Compiler Construction](../coursework/cs-6353-compiler-construction)). The same grammars describe sentence structure in [NLP](../coursework/cs-6320-natural-language-processing). And undecidability explains why no tool can find every bug or perfectly detect malware. The question "what can be computed *efficiently*?" continues in [network flow and NP-completeness](../coursework/cs-6363-algorithms). The proofs here use the techniques from [Discrete math and proofs](../math/discrete-math).

## Languages

The theory talks about **decision problems**: questions with a yes or no answer. To treat them uniformly, every input is encoded as a string.

- An **alphabet** $\Sigma$ is a finite set of symbols, such as $\{0, 1\}$.
- A **string** is a finite sequence of symbols. The empty string is written $\varepsilon$.
- A **language** is a set of strings. $\Sigma^*$ is the set of all strings over $\Sigma$.

A decision problem is the same thing as a language: the set of inputs whose answer is yes. "Is this number prime?" becomes the language of binary strings that encode primes. A machine **recognizes** a language if it accepts exactly the strings in it.

## Finite automata and regular languages

### Intuition

A **finite automaton** reads its input once, left to right, one symbol at a time. Its only memory is which of a fixed number of **states** it is in. A turnstile, a traffic light controller and a vending machine work this way. So does the code that checks whether a string looks like an email address.

### Deterministic finite automata

A **DFA** consists of a finite set of states, an alphabet, a **transition function** $\delta(\text{state}, \text{symbol}) \to \text{state}$, a start state, and a set of **accepting** states. It starts in the start state, follows one transition per input symbol, and accepts if it ends in an accepting state.

Here is a DFA for binary strings with an even number of 1s. It needs two states because there are exactly two facts worth remembering: the count so far is even, or odd.

<figure>
<svg viewBox="0 0 420 150" width="420" role="img" aria-label="DFA with two states, even and odd. Reading 1 switches state. Reading 0 stays. Even is the start and accepting state.">
  <defs><marker id="dfa-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <circle cx="130" cy="80" r="30"/><circle cx="130" cy="80" r="25"/>
    <circle cx="300" cy="80" r="30"/>
    <path d="M50 80 L96 80" marker-end="url(#dfa-arr)"/>
    <path d="M158 66 C200 50, 230 50, 272 66" marker-end="url(#dfa-arr)"/>
    <path d="M272 94 C230 110, 200 110, 158 94" marker-end="url(#dfa-arr)"/>
    <path d="M118 52 C105 15, 155 15, 142 52" marker-end="url(#dfa-arr)"/>
    <path d="M288 52 C275 15, 325 15, 312 52" marker-end="url(#dfa-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="130" y="85">even</text><text x="300" y="85">odd</text>
    <text x="215" y="46">1</text><text x="215" y="122">1</text>
    <text x="130" y="14">0</text><text x="300" y="14">0</text>
    <text x="45" y="70">start</text>
  </g>
</svg>
<figcaption>The double circle marks the accepting state. Reading a 1 flips the state; reading a 0 leaves it alone.</figcaption>
</figure>

```python
import itertools


def dfa_accepts(transitions, start, accepting, string):
    state = start
    for symbol in string:
        state = transitions[(state, symbol)]
    return state in accepting


EVEN_ONES = {("even", "0"): "even", ("even", "1"): "odd", ("odd", "0"): "odd", ("odd", "1"): "even"}


def test_dfa():
    for string in ["", "0", "11", "1001", "0110110"]:
        assert dfa_accepts(EVEN_ONES, "even", {"even"}, string) == (string.count("1") % 2 == 0)
    assert not dfa_accepts(EVEN_ONES, "even", {"even"}, "1")
```

A DFA runs in $O(n)$ time and constant memory. That is the practical appeal.

### Nondeterminism

A **nondeterministic finite automaton (NFA)** relaxes the rules: a state may have several transitions on the same symbol, or none, and may have $\varepsilon$-transitions that are taken without reading anything. An NFA accepts a string if **some** sequence of choices ends in an accepting state.

Think of it as a machine that makes lucky guesses, or one that explores all choices in parallel. NFAs are often much easier to design. "Strings whose third symbol from the end is 1" is a four-state NFA that guesses when it is three symbols from the end; the smallest DFA needs eight states, because it has to remember the last three symbols.

**Nondeterminism adds no power.** Every NFA can be converted to a DFA that recognizes the same language. The **subset construction** does it: each DFA state is the *set* of NFA states the NFA could be in at that moment. The cost is size: an NFA with $n$ states can need up to $2^n$ DFA states.

```python
def nfa_to_dfa(nfa, start, accepting, alphabet):
    """Subset construction for an NFA without epsilon moves. nfa maps (state, symbol) -> set of states."""
    start_set = frozenset([start])
    transitions, seen, todo = {}, {start_set}, [start_set]
    while todo:
        current = todo.pop()
        for symbol in alphabet:
            target = frozenset(s for state in current for s in nfa.get((state, symbol), ()))
            transitions[(current, symbol)] = target
            if target not in seen:
                seen.add(target)
                todo.append(target)
    dfa_accepting = {subset for subset in seen if subset & accepting}
    return transitions, start_set, dfa_accepting


def nfa_accepts(nfa, start, accepting, string):
    current = {start}
    for symbol in string:
        current = {s for state in current for s in nfa.get((state, symbol), ())}
    return bool(current & accepting)


def test_subset_construction():
    # NFA for "the third symbol from the end is 1": guess the moment, then count two more symbols.
    nfa = {
        ("q0", "0"): {"q0"}, ("q0", "1"): {"q0", "q1"},
        ("q1", "0"): {"q2"}, ("q1", "1"): {"q2"},
        ("q2", "0"): {"q3"}, ("q2", "1"): {"q3"},
    }
    transitions, dfa_start, dfa_accepting = nfa_to_dfa(nfa, "q0", {"q3"}, "01")
    assert len({state for state, _ in transitions}) == 8          # 4 NFA states became 8 DFA states
    for length in range(7):
        for symbols in itertools.product("01", repeat=length):
            string = "".join(symbols)
            expected = len(string) >= 3 and string[-3] == "1"
            assert nfa_accepts(nfa, "q0", {"q3"}, string) == expected
            assert dfa_accepts(transitions, dfa_start, dfa_accepting, string) == expected
```

### Regular expressions

A **regular expression** builds a language from single symbols with three operations: **union** ($a \mid b$), **concatenation** ($ab$) and **Kleene star** ($a^*$, zero or more repetitions). For example $(0 \mid 1)^* 1 (0 \mid 1)(0 \mid 1)$ describes "third symbol from the end is 1".

**Kleene's theorem:** regular expressions, NFAs and DFAs describe exactly the same class of languages, the **regular languages**. Any regex can be turned into an NFA piece by piece, the NFA into a DFA by the subset construction, and a DFA back into a regex. That chain is how regex engines and lexer generators work.

Regular languages are **closed** under union, intersection, complement, concatenation and star: applying these operations to regular languages gives a regular language. For complement, swap the accepting and non-accepting states of a DFA.

### What finite automata cannot do

**Intuition.** A DFA with $k$ states can distinguish at most $k$ different situations. A language that requires remembering an unbounded amount, such as how many $a$'s have been read so that the same number of $b$'s can be checked, is beyond it.

The **pumping lemma** makes this precise. If a language is regular, there is a length $p$ such that every string $s$ in the language with $|s| \ge p$ can be split as $s = xyz$ with $|xy| \le p$ and $|y| \ge 1$, such that $xy^iz$ is in the language for every $i \ge 0$.

Why it holds: a DFA with $p$ states reading $p$ or more symbols must visit some state twice (the pigeonhole principle). The input read between the two visits is $y$, a loop. Going around the loop zero times, or many times, ends in the same state, so the result is accepted too.

**Using it: $L = \{a^n b^n : n \ge 0\}$ is not regular.** Suppose it were, with pumping length $p$. Take $s = a^p b^p$. Since $|xy| \le p$, the piece $y$ lies entirely within the $a$'s, so $y = a^k$ with $k \ge 1$. Pumping once more gives $xy^2z = a^{p+k}b^p$, which has more $a$'s than $b$'s and is not in $L$. Contradiction.

The lemma is only a tool for proving languages **not** regular. The structure of the argument is always the same: you choose the string, an adversary chooses the split, and you show that every allowed split fails. A practical corollary: no (true) regular expression can check that parentheses are balanced, or validate nested HTML.

## Context-free languages

### Grammars

To match nested structure you need recursion. A **context-free grammar (CFG)** has **terminals** (the actual symbols), **variables** (placeholders), **rules** that rewrite one variable into a string of terminals and variables, and a start variable. The language is every terminal string derivable from the start variable.

$$
S \to aSb \mid \varepsilon
$$

generates $\{a^n b^n\}$: $S \Rightarrow aSb \Rightarrow aaSbb \Rightarrow aabb$. Balanced parentheses are $S \to (S)S \mid \varepsilon$. A grammar for arithmetic:

$$
E \to E + T \mid T, \qquad T \to T \times F \mid F, \qquad F \to (E) \mid \text{id}
$$

"Context-free" means a variable can be rewritten regardless of what surrounds it. A **parse tree** shows how a string was derived. A grammar is **ambiguous** if some string has more than one parse tree; the arithmetic grammar above is layered into $E$, $T$ and $F$ precisely to avoid that and to encode precedence. Every regular language is context-free, but not the other way around.

**Chomsky normal form** restricts rules to $A \to BC$ or $A \to a$. Any CFG can be converted to it, and it is what the CKY parsing algorithm requires (see [CS 6320: Natural Language Processing](../coursework/cs-6320-natural-language-processing)).

### Pushdown automata

The matching machine is a **pushdown automaton (PDA)**: a finite automaton plus a **stack**. On each step it may read an input symbol, pop the top of the stack, and push symbols. For $a^n b^n$: push a marker for each $a$, pop one for each $b$, and accept if the stack empties exactly when the input ends. A stack gives unbounded memory with the restriction that only the top is accessible, which is exactly what nesting needs.

PDAs and CFGs are equivalent: a language has a context-free grammar if and only if some PDA recognizes it. One difference from the finite case matters: **deterministic PDAs are strictly weaker than nondeterministic ones.** Programming language grammars are designed to fall in the deterministic subset so that parsing takes linear time.

Grammar-guided decoding for language models runs exactly this kind of machine over tokens; see [Constrained decoding and structured output](../llms/inference#json-schema-where-a-stack-is-needed).

### Limits of context-free languages

A single stack cannot keep two counts in step. $\{a^n b^n c^n\}$ is **not** context-free: matching the $b$'s against the $a$'s uses up the stack, leaving nothing to check the $c$'s against. There is a pumping lemma for context-free languages (with two pumped pieces instead of one) that proves this.

Context-free languages are closed under union, concatenation and star, but **not** under intersection or complement. For instance $\{a^n b^n c^m\}$ and $\{a^m b^n c^n\}$ are both context-free and their intersection is $\{a^n b^n c^n\}$.

## Turing machines

### Intuition

Replace the stack with a **tape**: an unbounded strip of cells that the machine can read, write and move along in either direction. That small change removes every limitation seen so far. A Turing machine can do anything a real computer can, given enough time.

### Mechanism

A **Turing machine** has a finite set of states and a tape that initially holds the input followed by blanks. At each step it looks at its current state and the symbol under its head, then writes a symbol, moves the head one cell left or right, and changes state. It has two special states, **accept** and **reject**, which halt the machine.

The crucial new feature is the third possible outcome: on a given input a Turing machine may accept, reject, or **run forever**.

A Turing machine for $\{a^n b^n c^n\}$: repeatedly sweep across the tape, crossing off one $a$, one $b$ and one $c$ per sweep. Accept if everything is crossed off at the same time; reject if any symbol runs out early or is out of order.

### The Church-Turing thesis

Many variations have been proposed: several tapes, a two-dimensional tape, nondeterministic choices, random-access memory, and entirely different formalisms such as lambda calculus. All turned out to compute exactly the same set of functions. The **Church-Turing thesis** is the claim that this set *is* what "computable by an algorithm" means. It is not a theorem, since "algorithm" is an informal notion, but no counterexample has been found. In practice it lets us say "there is an algorithm" in place of "there is a Turing machine".

One consequence: a Turing machine's description is itself a string, so it can be the input to another machine. A **universal Turing machine** takes a machine description and an input and simulates that machine on that input. This is the idea of a stored-program computer, and of an interpreter.

### Decidable and recognizable

- A language is **decidable** if some Turing machine accepts every string in it and rejects every string not in it, always halting. This is what we mean by an algorithm that solves the problem.
- A language is **recognizable** (recursively enumerable) if some Turing machine accepts every string in it, but may loop forever on strings not in it.

Every decidable language is recognizable. The reverse fails, and the standard witness is the halting problem.

## Undecidability

### The halting problem

Does program $M$ halt on input $w$? It would be very useful to have a program that answers this for any $M$ and $w$. None can exist.

**Proof by contradiction.** Suppose a program $H(M, w)$ always halts and correctly answers "halts" or "loops". Build a new program $D$ that takes a program $M$ as input:

1. Run $H(M, M)$: ask whether $M$ halts when given its own source as input.
2. If the answer is "halts", loop forever. If the answer is "loops", halt.

Now run $D$ on itself. If $D(D)$ halts, then $H(D, D)$ said "halts", so by step 2 $D(D)$ loops forever. If $D(D)$ loops, then $H(D, D)$ said "loops", so $D(D)$ halts. Either way we have a contradiction, so $H$ cannot exist.

In code form (this is an argument, not something to run):

```python-norun
def D(program):
    if halts(program, program):   # the supposed perfect halting checker
        while True:               # do the opposite of the prediction
            pass
    return

D(D)   # halts if and only if it does not halt
```

This is a **diagonalization** argument, the same technique Cantor used to show there are more real numbers than integers. $D$ is built to disagree with every program's prediction about itself.

The halting problem is recognizable (just run $M$ on $w$ and accept if it stops) but not decidable. Its complement is not even recognizable.

### Reductions

To show another problem $B$ is undecidable, show that a decider for $B$ could be used to decide the halting problem. Since that is impossible, $B$ has no decider. This is a **reduction** from the halting problem to $B$. Direction matters: you reduce the *known hard* problem to the new one.

By reduction, all of these are undecidable: does a program ever print "hello"? Do two programs compute the same function? Does a program accept any input at all?

**Rice's theorem** generalizes them in one stroke: *every* non-trivial property of what a program computes (its input-output behavior, as opposed to its text) is undecidable. "Non-trivial" means some programs have the property and some do not.

### What this means in practice

Undecidable does not mean hopeless. It means no single algorithm is right on *every* input and always terminates. Real tools get around it by giving up one of those:

- **Type checkers and static analyzers** are conservative: they sometimes reject or warn about correct programs.
- **Testers and fuzzers** are incomplete: they find bugs but cannot prove their absence.
- **Verifiers** handle restricted classes of programs, or require the programmer to supply proofs.

## The hierarchy

| Class | Machine | Grammar | Example | Not in the class |
|---|---|---|---|---|
| Regular | DFA / NFA | Regular expression | $a^* b^*$ | $a^n b^n$ |
| Context-free | PDA | CFG | $a^n b^n$, balanced brackets | $a^n b^n c^n$ |
| Decidable | Turing machine that always halts | | $a^n b^n c^n$, primality | Halting problem |
| Recognizable | Turing machine | Unrestricted grammar | Halting problem | Its complement |

Each class strictly contains the one above it. This nesting is known as the **Chomsky hierarchy** (which also includes context-sensitive languages between the second and third rows).

## Common traps

- **Using the pumping lemma to prove a language is regular.** It only proves non-regularity. Some non-regular languages satisfy it.
- **Choosing the split yourself in a pumping proof.** You pick the string; the proof must work for *every* split with $|xy| \le p$ and $|y| \ge 1$.
- **Thinking NFAs are more powerful than DFAs.** They are equivalent in power, differing only in size.
- **Assuming the same for PDAs.** Nondeterministic PDAs are strictly more powerful than deterministic ones.
- **Reducing in the wrong direction.** To prove $B$ undecidable, reduce a known undecidable problem *to* $B$.
- **Reading "undecidable" as "nobody has found an algorithm yet".** It is a proof that none exists.
- **Confusing undecidable with NP-hard.** NP-hard problems are solvable, just apparently not quickly.
- **Trusting "regex" features.** Backreferences in practical regex engines go beyond regular languages and can take exponential time.

## Explain it simply

This subject asks what machines can and cannot figure out, starting with the simplest possible machines. The simplest kind has no scratch paper: it reads its input once and can only remember which of a few moods it is in. That is enough to check patterns like "ends in .com" but not to check that every opening bracket has a closing one, because that needs counting without limit. Give the machine a stack of plates, where it can only add or remove the top plate, and it can now match brackets. Give it an endless notebook it can flip back and forth in, and it can compute anything a modern computer can.

The big surprise is that even that most powerful machine has hard limits. There are perfectly clear yes-or-no questions that no program can answer correctly every time, such as "will this program ever finish running?".

**Analogy.** A finite automaton is a security guard with no notepad who can only remember a fixed set of things, like "have I seen a badge yet?". A pushdown automaton is a cook with a spike for order tickets: the most recent ticket is always on top, which is perfect for jobs that nest. A Turing machine is a clerk with unlimited paper. The halting problem is like asking for a fortune teller who is never wrong about people: someone can always walk in, ask "what will I do next?", and do the opposite of whatever is predicted. A program can do the same to any program that claims to predict it.

## Practice questions

1. What is a language, and how does a decision problem correspond to one?
2. Design a DFA for binary strings that end in `01`. How many states does it need?
3. What does it mean for an NFA to accept a string? What does the subset construction do, and what can it cost?
4. State Kleene's theorem.
5. Prove that $\{a^n b^n : n \ge 0\}$ is not regular.
6. Give a context-free grammar for strings of balanced parentheses.
7. Why is $\{a^n b^n c^n\}$ not context-free, intuitively?
8. What three things can a Turing machine do on an input? What is the difference between decidable and recognizable?
9. Sketch the proof that the halting problem is undecidable.
10. What does Rice's theorem say?

::: details Answers
1. A language is a set of strings over an alphabet. A decision problem corresponds to the language of all input strings whose answer is yes.
2. Three states: "no progress" (start), "just saw 0", and "just saw 01" (accepting). From start: 0 goes to saw-0, 1 stays. From saw-0: 0 stays, 1 goes to saw-01. From saw-01: 0 goes to saw-0, 1 goes to start.
3. Some sequence of its allowed choices leads to an accepting state after the whole string is read. The subset construction builds an equivalent DFA whose states are sets of NFA states; it can produce up to $2^n$ states from $n$.
4. A language is described by a regular expression if and only if it is recognized by a finite automaton (DFA or NFA).
5. Assume it is regular with pumping length $p$ and take $s = a^p b^p$. Any split $s = xyz$ with $|xy| \le p$, $|y| \ge 1$ has $y = a^k$ for some $k \ge 1$. Then $xy^2z = a^{p+k}b^p$ is not in the language, contradicting the pumping lemma.
6. $S \to (S)S \mid \varepsilon$. (Another: $S \to SS \mid (S) \mid \varepsilon$, which is ambiguous.)
7. A PDA has one stack. It can use it to match the number of $b$'s to the number of $a$'s, but popping destroys the count, so nothing remains to compare the $c$'s against.
8. Accept, reject, or run forever. A decidable language has a machine that always halts with the right answer. A recognizable language has a machine that accepts every member but may loop on non-members.
9. Assume a decider $H(M, w)$ exists. Build $D(M)$ that runs $H(M, M)$ and does the opposite: loops if $H$ says halts, halts if $H$ says loops. Then $D(D)$ halts if and only if it does not halt, a contradiction.
10. Every non-trivial property of the function a program computes (its behavior, not its text) is undecidable.
:::

## Suggested problems

- [20. Valid Parentheses](https://leetcode.com/problems/valid-parentheses/) (a pushdown automaton)
- [65. Valid Number](https://leetcode.com/problems/valid-number/) (a DFA written as code)
- [10. Regular Expression Matching](https://leetcode.com/problems/regular-expression-matching/)
- [8. String to Integer (atoi)](https://leetcode.com/problems/string-to-integer-atoi/) (a state machine)

## Further reading

- [MIT OpenCourseWare 18.404J Theory of Computation](https://ocw.mit.edu/courses/18-404j-theory-of-computation-fall-2020/) taught by Michael Sipser. Free video lectures and notes covering this whole chapter.
- [Introduction to Theoretical Computer Science](https://introtcs.org/) by Boaz Barak. Free online textbook.
- [Foundations of Computation](https://math.hws.edu/FoundationsOfComputation/) by Carol Critchlow and David Eck (Creative Commons). Free textbook covering regular and context-free languages and Turing machines.
- [Regular Expression Matching Can Be Simple And Fast](https://swtch.com/~rsc/regexp/regexp1.html) by Russ Cox. How the NFA construction is used in real regex engines.
- [On Computable Numbers, with an Application to the Entscheidungsproblem](https://www.cs.virginia.edu/~robins/Turing_Paper_1936.pdf) by Alan Turing. The 1936 paper that introduced the machine and the halting argument.
