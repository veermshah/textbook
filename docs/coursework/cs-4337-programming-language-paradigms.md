---
title: "CS 4337 Programming Language Paradigms (UT Dallas): exam review"
description: "UT Dallas CS 4337 exam review: BNF and parsing, weakest preconditions, scoping, parameter passing, Scheme, Haskell, Prolog and language security."
---

# CS 4337 Programming Language Paradigms (UT Dallas): exam review

## Where this fits

CS 4337 Programming Language Paradigms at UT Dallas (cross-listed as CE 4337) studies how programming languages are designed and implemented. The catalog description lists formal specification of syntax and semantics; binding, scoping, data types, control structures, parameter passing, abstraction mechanisms and run-time behavior; language design issues; language-based security; and programming in several paradigms. Public syllabi use Sebesta's *Concepts of Programming Languages*, cover functional programming (Scheme or another Lisp, sometimes ML or Haskell) and logic programming (Prolog), and some sections give several weeks to language-based security: type safety, memory-safety weaknesses and their defenses.

This page is a finals-week review: the rules and procedures exams test, a worked example of each classic question type (derivations, weakest preconditions, scoping traces, parameter passing traces, list functions, unification), and a practice exam. The paradigms themselves are taught in the chapters below.

| Course topic | Where it is taught in depth |
|---|---|
| Paradigms, functional and logic programming | [Programming language paradigms](../systems-and-theory/programming-language-paradigms) |
| BNF, ambiguity, precedence | [Programming language paradigms](../systems-and-theory/programming-language-paradigms); exam procedures on this page |
| Lexical and syntax analysis | This page; the full pipeline in [CS 6353: Compiler Construction](./cs-6353-compiler-construction) |
| Grammars and automata | [Automata and computability](../systems-and-theory/automata-theory), [CS 4384 review](./cs-4384-automata-theory) |
| Semantics, weakest preconditions | This page; logic background in [Discrete math and proofs](../math/discrete-math) |
| Binding, scope, closures, evaluation strategies, type systems | [Programming language paradigms](../systems-and-theory/programming-language-paradigms); traces on this page |
| Activation records and the run-time stack | [Recursion and the call stack](../dsa/recursion), [CS 2340 review](./cs-2340-computer-architecture) |
| Python's own scoping and references | [Iteration, scope and containers](../python/iteration-and-scope), [References, copies and mutation](../python/references-and-copies) |
| Language-based security | This page; [Security fundamentals](../software-engineering/security-fundamentals) |

## Syntax

### BNF, derivations and parse trees

A grammar in **BNF** has nonterminals in angle brackets, terminals, and rules with alternatives separated by a bar. **EBNF** adds braces for zero or more repetitions, brackets for an optional part and parentheses for grouping. The standard expression grammar:

```text
<expr>   ::= <expr> + <term> | <expr> - <term> | <term>
<term>   ::= <term> * <factor> | <term> / <factor> | <factor>
<factor> ::= ( <expr> ) | id | int
```

In EBNF the same thing reads `<expr> -> <term> {(+ | -) <term>}`, which is the form a hand-written parser implements as a loop.

A **leftmost derivation** expands the leftmost nonterminal at each step; the **parse tree** records the derivation without its order. **Precedence** comes from the level at which an operator is introduced (lower in the tree binds tighter), and **associativity** from the direction of recursion: left recursion (`<expr> ::= <expr> - <term>`) makes `8 - 3 - 2` mean $(8 - 3) - 2$.

### Ambiguity

A grammar is **ambiguous** if some sentence has two parse trees. Two classics:

- `<e> ::= <e> + <e> | <e> * <e> | id` is ambiguous on `id + id * id`. Fix it with one nonterminal per precedence level, as above.
- The **dangling else**: with `<stmt> ::= if <cond> then <stmt> | if <cond> then <stmt> else <stmt> | ...`, the sentence `if c1 then if c2 then s1 else s2` has two trees, one attaching `else` to each `if`. Languages resolve it by rule (the `else` goes with the nearest unmatched `if`), by grammar (separate matched and unmatched statements), or by syntax (an `end if` keyword, or braces).

<figure>
<svg viewBox="0 0 360 180" width="360" role="img" aria-label="Two parse trees for id plus id times id. In the left tree the root is plus, with id on the left and a times subtree on the right. In the right tree the root is times, with a plus subtree on the left and id on the right.">
  <g fill="none" stroke="currentColor" stroke-width="1.2">
    <path d="M85 40 L45 80 M85 40 L125 80 M125 96 L95 136 M125 96 L155 136"/>
    <path d="M265 40 L225 80 M265 40 L305 80 M225 96 L195 136 M225 96 L255 136"/>
    <path d="M180 20 V170" stroke-dasharray="4 4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="14" text-anchor="middle">
    <text x="85" y="34">+</text><text x="45" y="94">id</text><text x="125" y="94">*</text><text x="95" y="152">id</text><text x="155" y="152">id</text>
    <text x="265" y="34">*</text><text x="225" y="94">+</text><text x="305" y="94">id</text><text x="195" y="152">id</text><text x="255" y="152">id</text>
    <text x="85" y="174">id + (id * id)</text><text x="265" y="174">(id + id) * id</text>
  </g>
</svg>
<figcaption>One sentence, two parse trees (drawn as abstract syntax trees). Since compilers generate code from the tree, the two trees mean different programs, which is why an ambiguous grammar is a bug in a language definition.</figcaption>
</figure>

An **attribute grammar** attaches values to parse tree nodes and rules to compute them: **synthesized** attributes flow up from children (the type of an expression), **inherited** attributes flow down from the parent (the expected type). They express static semantics that context-free rules cannot, such as "both sides of an assignment have compatible types".

### Lexical and syntax analysis

A **lexer** groups characters into tokens (identifiers, literals, operators) with a finite automaton; a **parser** checks the token stream against the grammar and builds the tree.

**Recursive descent** writes one function per nonterminal. It is a top-down LL parser, and it needs two properties of the grammar:

1. **No left recursion.** `A -> A α | β` would make `A` call itself forever. Rewrite it as `A -> β A'` and `A' -> α A' | ε`, or use the EBNF loop.
2. **Pairwise disjointness.** For each nonterminal, the FIRST sets of its alternatives (the terminals each can start with) must not overlap, so one token of lookahead picks the rule. `A -> aB | aC` fails; **left factoring** rewrites it as `A -> aA'`, `A' -> B | C`.

Bottom-up (LR, shift-reduce) parsers handle left recursion directly and accept more grammars; they are what parser generators such as yacc and Bison build. The algorithms are in [CS 6353](./cs-6353-compiler-construction).

```python
import re


def tokenize(text):
    return re.findall(r"\d+|[A-Za-z_]\w*|[-+*/()]", text)


class ExprParser:
    """Recursive descent for <expr> -> <term> {(+|-) <term>}, <term> -> <factor> {(*|/) <factor>}."""

    def __init__(self, text, env=None):
        self.tokens, self.pos, self.env = tokenize(text), 0, env or {}

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self, expected=None):
        tok = self.peek()
        if expected is not None and tok != expected:
            raise SyntaxError(f"expected {expected!r}, got {tok!r}")
        self.pos += 1
        return tok

    def expr(self):
        value = self.term()
        while self.peek() in ("+", "-"):              # the EBNF loop gives left associativity
            value = value + self.term() if self.take() == "+" else value - self.term()
        return value

    def term(self):
        value = self.factor()
        while self.peek() in ("*", "/"):
            value = value * self.factor() if self.take() == "*" else value // self.factor()
        return value

    def factor(self):
        tok = self.take()
        if tok == "(":
            value = self.expr()
            self.take(")")
            return value
        if tok is not None and tok.isdigit():
            return int(tok)
        if tok in self.env:
            return self.env[tok]
        raise SyntaxError(f"unexpected {tok!r}")

    def parse(self):
        value = self.expr()
        if self.peek() is not None:
            raise SyntaxError(f"trailing {self.peek()!r}")
        return value


def test_recursive_descent():
    assert ExprParser("8 - 3 - 2").parse() == 3                   # (8 - 3) - 2, not 8 - (3 - 2)
    assert ExprParser("2 + 3 * 4").parse() == 14                  # * binds tighter
    assert ExprParser("(2 + 3) * 4").parse() == 20
    assert ExprParser("a * (b + c)", {"a": 2, "b": 3, "c": 4}).parse() == 14
    for bad in ["2 +", "(1 + 2", "3 4"]:
        try:
            ExprParser(bad).parse()
            assert False, bad
        except SyntaxError:
            pass
```

## Semantics

Three styles describe what programs mean. **Operational semantics** defines meaning by execution on an abstract machine. **Denotational semantics** maps each construct to a mathematical object, typically a function from states to states. **Axiomatic semantics** describes what can be **proved** about a program, using assertions, and is the one exams compute with.

### Weakest preconditions

A Hoare triple $\{P\}\ S\ \{Q\}$ says: if $P$ holds before $S$ runs, $Q$ holds after. The **weakest precondition** $wp(S, Q)$ is the least restrictive $P$ that guarantees $Q$. The rules, applied from the **last statement backward**:

- **Assignment:** $wp(x := E,\ Q) = Q[x \mapsto E]$, that is, $Q$ with every $x$ replaced by $E$.
- **Sequence:** $wp(S_1; S_2,\ Q) = wp(S_1,\ wp(S_2, Q))$.
- **Selection:** $wp(\text{if } B \text{ then } S_1 \text{ else } S_2,\ Q) = (B \Rightarrow wp(S_1, Q)) \land (\lnot B \Rightarrow wp(S_2, Q))$.
- **Loops** need a **loop invariant** $I$: it holds before the loop, each iteration preserves it ($\{I \land B\}\ S\ \{I\}$), and on exit $I \land \lnot B$ implies the postcondition. Termination needs a separate argument, typically a quantity that decreases each iteration.

**Worked example.** $wp(a := 2b + 1;\ b := a - 3,\ \{b < 0\})$. Last statement first: $wp(b := a - 3, b < 0) = \{a - 3 < 0\} = \{a < 3\}$. Then $wp(a := 2b + 1, a < 3) = \{2b + 1 < 3\} = \{b < 1\}$.

**Worked example with selection.** $wp(\text{if } x > y \text{ then } m := x \text{ else } m := y,\ \{m \ge x \land m \ge y\})$ is $(x > y \Rightarrow x \ge y) \land (x \le y \Rightarrow y \ge x)$, which is always true: the program computes a maximum from any starting state.

```python
def holds_everywhere(predicate, domain):
    return all(predicate(*point) for point in domain)


def test_weakest_preconditions():
    grid = [(a, b) for a in range(-20, 21) for b in range(-20, 21)]
    # Run the program and compare with the computed wp: b < 1 before guarantees b < 0 after.
    def run(a, b):
        a = 2 * b + 1
        b = a - 3
        return b < 0
    assert holds_everywhere(lambda a, b: run(a, b) == (b < 1), grid)
    # The max program meets its postcondition from every state.
    def run_max(x, y):
        m = x if x > y else y
        return m >= x and m >= y
    assert holds_everywhere(run_max, grid)
```

## Names, binding and scope

### Binding and lifetime

A **binding** associates a name with an attribute: a type, a memory cell, a value. **Static** bindings happen before run time and do not change; **dynamic** bindings happen or change during execution. Sebesta classifies variables by storage lifetime:

| Category | Bound to storage | Example |
|---|---|---|
| Static | Before execution, for the whole run | C `static` locals, globals |
| Stack-dynamic | When the declaration is elaborated (on entry to the block) | C and Java locals |
| Explicit heap-dynamic | By explicit program instructions | `malloc`, C++ and Java `new` |
| Implicit heap-dynamic | When a value is assigned | Python and JavaScript variables |

**Scope** is where a name is visible; **lifetime** is when its storage exists. They differ: a C `static` local has function scope but program-long lifetime.

### Static versus dynamic scoping

Under **static (lexical) scoping**, a non-local name refers to the declaration in the nearest **enclosing block in the source text**. Under **dynamic scoping**, it refers to the most recent active declaration on the **call stack**. The exam question gives nested procedures and asks what gets printed under each rule.

**Worked example.**

```text
procedure main
  var x = 5
  procedure sub1
    print x
  procedure sub2
    var x = 10
    call sub1
  call sub2
```

Static scoping: `sub1` is nested in `main`, so its `x` is `main`'s: it prints 5. Dynamic scoping: the call chain is `main`, `sub2`, `sub1`, and the most recent `x` belongs to `sub2`: it prints 10.

```python
def lookup(name, frame, rule):
    """frame: dict with 'vars', 'static' (enclosing frame) and 'caller' (dynamic link)."""
    link = "static" if rule == "static" else "caller"
    while frame is not None:
        if name in frame["vars"]:
            return frame["vars"][name]
        frame = frame[link]
    raise NameError(name)


def scoping_example(rule):
    main = {"vars": {"x": 5}, "static": None, "caller": None}
    sub2 = {"vars": {"x": 10}, "static": main, "caller": main}
    sub1 = {"vars": {}, "static": main, "caller": sub2}    # sub1 is declared in main, called by sub2
    return lookup("x", sub1, rule)


def test_scoping():
    assert scoping_example("static") == 5
    assert scoping_example("dynamic") == 10
```

### The run-time stack: static and dynamic links

Each call pushes an **activation record** holding parameters, locals, the return address and two links. The **dynamic link** points to the caller's record (it is how the stack is popped). The **static link** points to the record of the subprogram that **encloses this one in the source** (it is how non-local variables are found under static scoping). A non-local reference compiles to a pair (**chain offset**, local offset): the chain offset is the difference in nesting depth between the reference and the declaration, so the code follows that many static links.

<figure>
<svg viewBox="0 0 360 200" width="360" role="img" aria-label="Run-time stack with main at the bottom, then A, then B, then C on top. Dynamic links on the right go from each record to the one below it. Static links on the left go from A to main, from B to A, and from C to main.">
  <defs><marker id="ar-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.3">
    <rect x="130" y="20" width="100" height="34"/><rect x="130" y="62" width="100" height="34"/>
    <rect x="130" y="104" width="100" height="34"/><rect x="130" y="146" width="100" height="34"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.2" marker-end="url(#ar-arr)">
    <path d="M232 37 Q262 58 232 78"/><path d="M232 79 Q262 100 232 120"/><path d="M232 121 Q262 142 232 162"/>
    <path d="M128 37 Q60 100 128 162"/><path d="M128 79 Q100 100 128 120"/><path d="M128 121 Q100 142 128 162"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="180" y="42">C</text><text x="180" y="84">B</text><text x="180" y="126">A</text><text x="180" y="168">main</text>
    <text x="305" y="104">dynamic</text><text x="305" y="120">links</text>
    <text x="45" y="64">static</text><text x="45" y="80">links</text>
  </g>
</svg>
<figcaption>Nesting: A and C are declared in main, B is declared in A. Calls: main calls A, A calls B, B calls C. Dynamic links follow the calls (C to B to A to main). Static links follow the nesting, so C's points straight to main, not to its caller B.</figcaption>
</figure>

**Closures** extend this: a function value carries its referencing environment, so a nested function returned from its parent can still use the parent's variables. Then those variables cannot live in a stack frame that is popped on return; the implementation keeps them on the heap. The details, with Python examples, are in [Programming language paradigms](../systems-and-theory/programming-language-paradigms).

## Data types and expressions

- **Arrays.** For a row-major array `a[l1..u1, l2..u2]` with $n_2 = u_2 - l_2 + 1$ columns and elements of size $s$, the address of `a[i, j]` is $\text{base} + ((i - l_1) n_2 + (j - l_2)) s$. Column-major (Fortran) swaps the roles of the indices.
- **Type equivalence.** **Name equivalence**: two variables have the same type only if declared with the same type name. **Structure equivalence**: same if their types have the same structure. C uses structure equivalence for most types but name equivalence for structs and unions; Ada uses name equivalence.
- **Strong typing** means every type error is detected (at compile or run time). **Coercion** is an implicit conversion (`int` to `double` in `1 + 2.5`); it weakens error detection, which is the trade-off Sebesta stresses.
- **Pointers** bring **dangling pointers** (pointing to freed storage) and **memory leaks** (unreachable heap storage). Defenses: tombstones, lock-and-key, and garbage collection (reference counting or mark-sweep).
- **Evaluation order and side effects.** If a function changes a variable that also appears in the same expression, the result depends on operand order. With `a = 10` and `fun(&a)` returning 10 while setting `a` to 20, `a + fun(&a)` is 20 evaluated left to right and 30 right to left. Java fixes left-to-right; C leaves it unspecified.
- **Short-circuit evaluation**: `(i < n) && (a[i] != 0)` never reads `a[n]`. Without short-circuiting the guard is useless.

## Subprograms and parameter passing

| Mode | What happens | Effect seen by the caller |
|---|---|---|
| By value | Copy the argument's value in | None |
| By result | Copy the formal's final value out at return | Assignment at return |
| By value-result | Copy in at call, copy out at return | Assignment at return |
| By reference | Pass the argument's address; the formal is an alias | Immediate, through the alias |
| By name | Pass the argument expression, re-evaluated at every use | Immediate, and the expression can change meaning |

**Worked example.** Globals `i = 0` and `a = [1, 2, 3]`, and

```c
void swap(int x, int y) { int t = x; x = y; y = t; }
swap(i, a[i]);
```

- **By value:** nothing changes. `i = 0`, `a = [1, 2, 3]`.
- **By reference:** `x` aliases `i` and `y` aliases `a[0]`. `t = 0`, `i = 1`, `a[0] = 0`. Result `i = 1`, `a = [0, 2, 3]`.
- **By value-result** (addresses computed at call time): copy in 0 and 1, swap locally, copy out 1 to `i` and 0 to `a[0]`. Same as by reference here.
- **By name:** `t = i` gives 0; `i = a[i]` gives `i = a[0] = 1`; `a[i] = t` now means `a[1] = 0`. Result `i = 1`, `a = [1, 0, 3]`: the swap fails because `a[i]` was re-evaluated after `i` changed.

Aliasing also splits by reference from by value-result. For `void p(int a, int b) { a = 1; b = 2; }` called as `p(x, x)`, by reference `x` ends as 2. By value-result `x` gets whichever copy-out happens last, so the answer depends on an order the language must define.

```python
def swap_demo(mode):
    """Simulate swap(i, a[i]) with globals i = 0, a = [1, 2, 3]."""
    g = {"i": 0, "a": [1, 2, 3]}
    if mode == "name":                       # thunks: every use re-evaluates the expression
        get_x, set_x = (lambda: g["i"]), (lambda v: g.__setitem__("i", v))
        get_y = lambda: g["a"][g["i"]]
        def set_y(v):
            g["a"][g["i"]] = v
        t = get_x()
        set_x(get_y())
        set_y(t)
    elif mode == "reference":
        idx = g["i"]                          # the address of a[i] is fixed at the call
        t = g["i"]
        g["i"] = g["a"][idx]
        g["a"][idx] = t
    elif mode == "value-result":
        idx = g["i"]
        x, y = g["i"], g["a"][idx]            # copy in
        x, y = y, x                           # body works on locals
        g["i"], g["a"][idx] = x, y            # copy out
    return g["i"], g["a"]


def test_parameter_passing():
    assert swap_demo("value") == (0, [1, 2, 3])
    assert swap_demo("reference") == (1, [0, 2, 3])
    assert swap_demo("value-result") == (1, [0, 2, 3])
    assert swap_demo("name") == (1, [1, 0, 3])
```

**Abstraction and object orientation.** An **abstract data type** hides its representation behind operations (encapsulation, information hiding). Object-oriented languages add inheritance and **dynamic binding** of method calls: the method that runs depends on the object's run-time class, found through a virtual method table. The design side of this is in [Software engineering and object-oriented design](../systems-and-theory/software-engineering).

## Functional programming

### Scheme

Programs are expressions; lists are built from `cons` cells; recursion replaces loops. The core: `(car l)` is the first element, `(cdr l)` the rest, `(cons x l)` prepends, `'()` is the empty list, `null?` tests for it, `cond` chooses, `lambda` makes a function, `let` names values.

```scheme
(define (sum-list l)
  (if (null? l) 0 (+ (car l) (sum-list (cdr l)))))

(define (count-atoms l)                    ; atoms at any depth
  (cond ((null? l) 0)
        ((list? (car l)) (+ (count-atoms (car l)) (count-atoms (cdr l))))
        (else (+ 1 (count-atoms (cdr l))))))

(define (my-map f l)
  (if (null? l) '() (cons (f (car l)) (my-map f (cdr l)))))

(car (cdr '(a (b c) d)))                   ; => (b c)
(cons '(1 2) '(3 4))                       ; => ((1 2) 3 4)
(my-map (lambda (x) (* x x)) '(1 2 3))     ; => (1 4 9)
```

The tracing questions turn on `cons` building a pair whose first part can itself be a list, so `(cons '(1 2) '(3 4))` has three elements, the first of which is a list.

### Haskell and ML

Statically typed functional languages add **type inference**, **pattern matching** and, in Haskell, **lazy evaluation**.

```haskell
sumList :: [Int] -> Int
sumList []     = 0
sumList (x:xs) = x + sumList xs

-- foldr groups from the right, foldl from the left.
-- foldr (-) 0 [1,2,3] = 1 - (2 - (3 - 0)) = 2
-- foldl (-) 0 [1,2,3] = ((0 - 1) - 2) - 3 = -6

squaresOfEvens xs = [x * x | x <- xs, even x]
firstThreeEvens   = take 3 (filter even [1..])   -- [2,4,6]: laziness makes the infinite list safe
```

Every Haskell function is **curried**: `(+) :: Num a => a -> a -> a`, so `map (+1)` is a partially applied function of type `Num b => [b] -> [b]`. A **higher-order function** takes or returns functions (`map`, `filter`, `foldr`). **Referential transparency** (an expression can always be replaced by its value) is what purity buys.

```python
import itertools
from functools import reduce


def foldr(f, z, xs):
    return z if not xs else f(xs[0], foldr(f, z, xs[1:]))


def count_atoms(l):
    if not l:
        return 0
    head, rest = l[0], l[1:]
    return (count_atoms(head) if isinstance(head, list) else 1) + count_atoms(rest)


def test_functional():
    assert foldr(lambda x, acc: x - acc, 0, [1, 2, 3]) == 2
    assert reduce(lambda acc, x: acc - x, [1, 2, 3], 0) == -6       # foldl
    assert count_atoms(["a", ["b", "c"], "d"]) == 4
    assert count_atoms([["a", ["b"]], [], "c"]) == 3
    evens = (n for n in itertools.count(1) if n % 2 == 0)
    assert [next(evens) for _ in range(3)] == [2, 4, 6]               # lazy, like take 3 (filter even [1..])
```

## Logic programming

A Prolog program is a set of **facts** and **rules** (Horn clauses); running it means asking a **query**. Prolog answers by **resolution**: it tries clauses in textual order, **unifies** the goal with each clause head, and **backtracks** on failure. Variables start with an uppercase letter.

```prolog
parent(tom, bob).
parent(bob, ann).
parent(bob, pat).
grandparent(X, Z) :- parent(X, Y), parent(Y, Z).

append([], L, L).
append([H|T], L, [H|R]) :- append(T, L, R).

member(X, [X|_]).
member(X, [_|T]) :- member(X, T).

% ?- grandparent(tom, W).      W = ann ; W = pat.
% ?- append(X, Y, [1,2]).      X = [], Y = [1,2] ; X = [1], Y = [2] ; X = [1,2], Y = [].
```

**Unification** makes two terms identical by binding variables: `f(X, g(Y), Y)` unifies with `f(a, g(b), Z)` giving `X = a`, `Y = b`, `Z = b`; `f(X, X)` does not unify with `f(a, b)`. Exam points: the **cut** `!` commits to the choices made so far in the current clause, pruning backtracking; `\+ G` is **negation as failure** (true if `G` cannot be proved), which relies on the **closed-world assumption**; and clause order can make a correct program loop forever (put the base case and non-recursive goals first). Arithmetic needs `is`: `X is 2 + 3` binds 5, while `X = 2 + 3` binds the unevaluated term.

```python
def is_var(t):
    return isinstance(t, str) and t[:1].isupper()


def walk(t, subst):
    while is_var(t) and t in subst:
        t = subst[t]
    return t


def unify(a, b, subst=None):
    """Terms: variables are capitalized strings, atoms are lowercase strings, compounds are tuples."""
    subst = dict(subst or {})
    stack = [(a, b)]
    while stack:
        x, y = (walk(t, subst) for t in stack.pop())
        if x == y:
            continue
        if is_var(x):
            subst[x] = y
        elif is_var(y):
            subst[y] = x
        elif isinstance(x, tuple) and isinstance(y, tuple) and len(x) == len(y) and x[0] == y[0]:
            stack.extend(zip(x[1:], y[1:]))
        else:
            return None
    return subst


def resolve(t, subst):
    t = walk(t, subst)
    return tuple([t[0]] + [resolve(arg, subst) for arg in t[1:]]) if isinstance(t, tuple) else t


def prolog_append_splits(lst):
    """All answers of append(X, Y, lst), in the order Prolog finds them."""
    return [(lst[:k], lst[k:]) for k in range(len(lst) + 1)]


def test_logic():
    s = unify(("f", "X", ("g", "Y"), "Y"), ("f", "a", ("g", "b"), "Z"))
    assert {v: resolve(v, s) for v in "XYZ"} == {"X": "a", "Y": "b", "Z": "b"}
    assert unify(("f", "X", "X"), ("f", "a", "b")) is None
    assert unify(("p", "X", ("h", "X")), ("p", ("k", "W"), "V"))["V"] == ("h", "X")
    assert prolog_append_splits([1, 2]) == [([], [1, 2]), ([1], [2]), ([1, 2], [])]
```

## Language-based security

Many security bugs are language bugs. In a **type-unsafe** language such as C, nothing stops a program from writing past an array, using memory after `free`, or treating an integer as a pointer. The Common Weakness Enumeration (CWE) catalogs these: out-of-bounds write (CWE-787), use after free (CWE-416), integer overflow (CWE-190) and improper input validation (CWE-20) are perennial entries in its most dangerous list.

- **Type and memory safety.** Java, C#, Python and safe Rust guarantee that every access respects types and bounds: array indexing is checked, there is no pointer arithmetic, and memory is reclaimed by garbage collection or ownership rules, so dangling pointers cannot be dereferenced. A whole class of exploits disappears.
- **Layered defenses for unsafe code.** Stack canaries, non-executable stacks, address space layout randomization, and **control-flow integrity** (checking that indirect jumps go only to valid targets) make memory bugs harder to exploit without removing them.
- **Finding bugs.** **Fuzzing** feeds random or mutated inputs and watches for crashes; **formal methods** prove properties such as the absence of out-of-bounds accesses, using the same Hoare logic as the semantics section.
- **Web scripting.** Injection (SQL, command, cross-site scripting) comes from mixing code and data in strings; parameterized queries and output encoding keep them separate. More in [Security fundamentals](../software-engineering/security-fundamentals).

```c
char buf[16];
gets(buf);                         /* no length limit: input longer than 15 chars overwrites the stack */
fgets(buf, sizeof buf, stdin);     /* bounded: the safe replacement */
```

## Common exam mistakes

- **Computing weakest preconditions forward.** Start from the postcondition and the last statement.
- **Substituting the wrong way in the assignment rule.** $wp(x := E, Q)$ replaces $x$ in $Q$ by $E$, not $E$ by $x$.
- **Using the caller's variables under static scoping.** Static scope follows the source nesting; only dynamic scope follows calls.
- **Following the dynamic link to find a non-local.** The static link is for non-locals; the dynamic link is for returning.
- **Treating value-result as identical to reference.** They differ under aliasing and when the callee's changes would be visible before return.
- **Evaluating a by-name argument once.** It is re-evaluated at every use, in the caller's environment.
- **Left-recursive rules in a recursive-descent parser.** They recurse forever; rewrite them first.
- **Calling a grammar ambiguous because it has two derivations.** Leftmost and rightmost derivations of the same tree do not count; ambiguity needs two different trees (two leftmost derivations).
- **`(cons '(1 2) '(3 4))` as `(1 2 3 4)`.** That is `append`; `cons` makes `((1 2) 3 4)`.
- **Confusing foldr and foldl** with a non-associative operator such as subtraction.
- **Using `=` for arithmetic in Prolog.** `=` unifies; `is` evaluates.

## Explain it simply

A programming language is an agreement about what text means. This course takes that agreement apart. Grammars say which texts are legal and how they group, the way grammar rules say "the old man the boat" can be read two ways and a good language must not allow that. Semantics says what a legal program does, and can even prove it. Then come the design choices every language makes: when a name gets its meaning, how far it can be seen, how arguments are handed to functions, whether types are checked. Different families of languages answer differently: functional languages build answers out of expressions without changing anything, and logic languages let you state facts and ask questions. And because many security holes come from a language letting programs touch memory they should not, some languages are designed so those holes cannot happen.

**Analogy.** Passing by value is handing someone a photocopy; by reference is handing them the original; by value-result is lending the original's contents on a copy and then pasting the edited copy back at the end; by name is handing them directions to wherever the document will be when they need it.

## Practice questions

A practice exam in the style of a CS 4337 exam. Work each on paper before opening the answers.

1. Show that `<e> ::= <e> + <e> | <e> * <e> | ( <e> ) | id` is ambiguous, and give an unambiguous grammar in which `*` has higher precedence and both operators are left associative.
2. Explain the dangling-else problem with an example sentence, and give two ways languages resolve it.
3. Remove the left recursion from `E -> E + T | E - T | T`.
4. Does `A -> aB | bAb | Bb` with `B -> cB | d` pass the pairwise disjointness test? Show the FIRST sets.
5. With the expression grammar on this page, give a leftmost derivation of `id - id - id` and state which subtraction is performed first.
6. Compute $wp(a := 2b + 1;\ b := a - 3,\ \{b < 0\})$.
7. Compute $wp(x := x + 1;\ \text{if } x > 0 \text{ then } y := x \text{ else } y := -x,\ \{y > 1\})$.
8. Give a loop invariant that proves `{n >= 0} i = 0; s = 0; while (i < n) { i = i + 1; s = s + i; } {s = n(n+1)/2}`.
9. For the `main`, `sub1`, `sub2` program on this page, what is printed under static and under dynamic scoping? Why?
10. Classify each variable by storage lifetime: a C `static int` inside a function; a Java `int` local; the object created by Java `new`; a Python variable assigned a list.
11. Globals `i = 0` and `a = [1, 2, 3]`. Give `i` and `a` after `swap(i, a[i])` under pass by value, reference, value-result and name.
12. `void p(int a, int b) { a = 1; b = 2; }` is called as `p(x, x)` with `x = 0`. What is `x` afterward under pass by reference, and under value-result with left-to-right copy-out?
13. A row-major array `int a[1..10][1..20]` (4-byte ints) starts at address 1000. Where is `a[3][5]`? Where would it be in column-major order?
14. `a = 10; b = a + fun(&a);` where `fun` sets `*a = 20` and returns 10. What is `b` with left-to-right operand evaluation? With right-to-left?
15. In nesting `main` contains `A` and `C`, and `A` contains `B`. The calls are main, A, B, C. Where do the static and dynamic links of `C`'s activation record point? A statement in `B` references a variable declared in `main`: what is the chain offset?
16. Evaluate in Scheme: `(car (cdr '(a (b c) d)))`, `(cdr (car '((1 2) 3)))`, `(cons '(1 2) '(3 4))`. Write `count-atoms` for nested lists.
17. In Haskell, give `foldr (-) 0 [1,2,3]`, `foldl (-) 0 [1,2,3]`, the type of `map (+1)`, and the value of `take 3 (filter even [1..])`. Why does the last one terminate?
18. Unify `f(X, g(Y), Y)` with `f(a, g(b), Z)`, and `f(X, X)` with `f(a, b)`. For the `append` program, list the answers to `append(X, Y, [1,2])` in order.
19. What does the cut do in `max(X, Y, X) :- X >= Y, !.` followed by `max(_, Y, Y).`? What goes wrong if the cut is removed and the user asks for more answers?
20. Why is `gets` unsafe, what CWE category does the resulting bug fall into, and what guarantees in Java prevent the same bug?

::: details Answers
1. `id + id * id` has two parse trees (the figure above). Unambiguous: `<e> ::= <e> + <t> | <t>`, `<t> ::= <t> * <f> | <f>`, `<f> ::= ( <e> ) | id`. Introducing `*` lower in the grammar gives it higher precedence; left recursion gives left associativity.
2. `if c1 then if c2 then s1 else s2`: the `else` could belong to either `if`, giving two parse trees. Resolutions: a rule that `else` matches the nearest unmatched `if` (C, Java), a grammar that separates matched and unmatched statements, or closing syntax such as `end if` or mandatory braces.
3. `E -> T E'`, `E' -> + T E' | - T E' | ε`. In EBNF, `E -> T {(+ | -) T}`.
4. Yes. For `A`: FIRST(`aB`) = {a}, FIRST(`bAb`) = {b}, FIRST(`Bb`) = FIRST(`B`) = {c, d}; pairwise disjoint. For `B`: {c} and {d}; disjoint.
5. `<expr> => <expr> - <term> => <expr> - <term> - <term> => <term> - <term> - <term> => <factor> - <term> - <term> => id - <term> - <term> => id - <factor> - <term> => id - id - <term> => id - id - <factor> => id - id - id`. The inner `<expr> - <term>` is the left `id - id`, so it is computed first: $(id - id) - id$.
6. $wp(b := a - 3, b < 0) = a < 3$; then $wp(a := 2b + 1, a < 3) = 2b + 1 < 3$, that is, $b < 1$.
7. For the `if`: $(x > 0 \Rightarrow x > 1) \land (x \le 0 \Rightarrow -x > 1)$, which simplifies to $x > 1 \lor x < -1$. Substituting $x + 1$ for $x$: $x + 1 > 1 \lor x + 1 < -1$, so $x > 0 \lor x < -2$.
8. $I: s = i(i+1)/2 \land i \le n$. Initially $i = s = 0$ satisfies it (using $n \ge 0$). If $I$ and $i < n$ hold, after the body $i' = i + 1 \le n$ and $s' = i(i+1)/2 + (i+1) = (i+1)(i+2)/2$. On exit $I \land i \ge n$ gives $i = n$, so $s = n(n+1)/2$. It terminates because $n - i$ decreases and is bounded below by 0.
9. Static: 5, since `sub1` is nested in `main` and its non-local `x` is `main`'s. Dynamic: 10, since at the moment `sub1` runs the most recent active `x` on the call stack is `sub2`'s.
10. Static; stack-dynamic; explicit heap-dynamic; implicit heap-dynamic.
11. Value: `i = 0`, `a = [1, 2, 3]`. Reference: `i = 1`, `a = [0, 2, 3]`. Value-result (addresses fixed at call): `i = 1`, `a = [0, 2, 3]`. Name: `i = 1`, `a = [1, 0, 3]`, because `a[i]` is re-evaluated after `i` became 1.
12. By reference both formals alias `x`; the last assignment wins, so `x = 2`. By value-result the local copies are 1 and 2; copying out `a` then `b` leaves `x = 2` (right-to-left copy-out would leave 1).
13. Row-major: $1000 + ((3 - 1) \cdot 20 + (5 - 1)) \cdot 4 = 1000 + 44 \cdot 4 = 1176$. Column-major: $1000 + ((5 - 1) \cdot 10 + (3 - 1)) \cdot 4 = 1000 + 42 \cdot 4 = 1168$.
14. Left to right: `a` is read as 10 before the call, so `b = 10 + 10 = 20`. Right to left: the call runs first and sets `a` to 20, so `b = 20 + 10 = 30`.
15. `C`'s static link points to `main` (where `C` is declared); its dynamic link points to `B` (its caller). From `B` (depth 2) to `main` (depth 0) the chain offset is 2: follow `B`'s static link to `A`, then `A`'s to `main`.
16. `(b c)`; `(2)`; `((1 2) 3 4)`. `count-atoms`: `(cond ((null? l) 0) ((list? (car l)) (+ (count-atoms (car l)) (count-atoms (cdr l)))) (else (+ 1 (count-atoms (cdr l)))))`.
17. $1 - (2 - (3 - 0)) = 2$; $((0 - 1) - 2) - 3 = -6$; `map (+1) :: Num b => [b] -> [b]`; `[2,4,6]`. Lazy evaluation computes list elements only when `take` demands them, so only the first six numbers are ever generated.
18. `X = a`, `Y = b`, `Z = b` (`g(Y)` with `g(b)` binds `Y`, then `Y` with `Z` binds `Z` to `b`). `f(X, X)` with `f(a, b)` fails: `X` would have to be both `a` and `b`. Answers: `X = [], Y = [1,2]`; `X = [1], Y = [2]`; `X = [1,2], Y = []`.
19. When `X >= Y` succeeds, the cut commits to the first clause, so the second is never tried. Without it, asking for another answer to `max(5, 3, M)` backtracks into the second clause and also returns `M = 3`, which is wrong. (The cut here is "red": it changes the meaning, so the second clause is only correct with it.)
20. `gets` reads a line of any length into a fixed buffer, so long input writes past the end of the array and over the stack (an out-of-bounds write, CWE-787, the classic stack buffer overflow). Java checks every array index at run time and throws an exception instead, has no pointer arithmetic, and manages memory with garbage collection, so the overwrite cannot happen.
:::

```python
def test_practice_answers():
    grid = range(-30, 31)
    # Q7: wp is x > 0 or x < -2.
    def run7(x):
        x = x + 1
        y = x if x > 0 else -x
        return y > 1
    assert all(run7(x) == (x > 0 or x < -2) for x in grid)
    # Q8: the invariant and the result.
    for n in range(0, 30):
        i = s = 0
        while i < n:
            assert s == i * (i + 1) // 2 and i <= n
            i, s = i + 1, s + i + 1
        assert s == n * (n + 1) // 2
    # Q13: array addresses.
    row_major = lambda i, j: 1000 + ((i - 1) * 20 + (j - 1)) * 4
    col_major = lambda i, j: 1000 + ((j - 1) * 10 + (i - 1)) * 4
    assert (row_major(3, 5), col_major(3, 5)) == (1176, 1168)
    # Q14: evaluation order.
    def fun(cell):
        cell[0] = 20
        return 10
    a = [10]
    left_first = a[0] + fun(a)
    a = [10]
    right_value = fun(a)
    assert (left_first, a[0] + right_value) == (20, 30)
    # Q5 value check: 9 - 4 - 2 groups to the left.
    assert ExprParser("9 - 4 - 2").parse() == 3
```

## Further reading

- [Structure and Interpretation of Computer Programs](https://web.mit.edu/6.001/6.037/sicp.pdf) by Abelson and Sussman (CC BY-SA). The classic free Scheme text: recursion, higher-order functions, environments and interpreters.
- [Learn You a Haskell for Great Good!](https://learnyouahaskell.github.io/) by Miran Lipovača (CC BY-NC-SA). A free, friendly introduction to Haskell, laziness and types.
- [Learn Prolog Now!](https://lpn.swi-prolog.org/) by Blackburn, Bos and Striegnitz. Free online text on unification, recursion, lists and the cut.
- [Programming Languages: Application and Interpretation](https://www.plai.org/) by Shriram Krishnamurthi. Free text that builds interpreters to explain scope, closures and evaluation strategies.
- [CWE Top 25 Most Dangerous Software Weaknesses](https://cwe.mitre.org/top25/) by MITRE. The public list behind the language-based security unit.
- [Racket](https://racket-lang.org/) and [SWI-Prolog](https://www.swi-prolog.org/). Free implementations for running the Scheme and Prolog examples.
- [UT Dallas undergraduate catalog: CS 4337](https://catalog.utdallas.edu/2025/undergraduate/courses/cs4337). The official course description.
