---
title: "Programming language paradigms"
description: "Imperative, functional and logic programming compared, plus the ideas under every language: syntax and semantics, scoping, evaluation order and type systems."
---

# Programming language paradigms

## Where this fits

Most programmers learn one style first, usually "a list of commands that change variables", and take it to be what programming is. A **paradigm** is a different answer to the question "what is a program?". Seeing several makes you better in all of them, and most modern languages mix them: Python, JavaScript, Java, Rust and Swift all borrow heavily from functional programming.

This chapter maps to CS 4337 Programming Language Paradigms at UT Dallas: characteristics of paradigms, describing syntax and semantics, functional programming, logic programming, and how language design affects safety. It covers the three big ideas a language designer has to settle (how names are resolved, when expressions are evaluated, and what the type system promises) and then two paradigms that feel most foreign at first: functional and logic programming.

It connects to [Automata and computability](./automata-theory) for grammars, to [compilers](../coursework/cs-6353-compiler-construction) for how a language is implemented, and to [Recursion and the call stack](../dsa/recursion), since recursion is the main control structure in two of the paradigms here.

## Four ways to think about a program

| Paradigm | A program is | You write | Examples |
|---|---|---|---|
| Imperative | A sequence of commands that change state | Assignments, loops, procedure calls | C, Pascal |
| Object-oriented | Objects that hold state and exchange messages | Classes, methods | Java, C++, Python |
| Functional | An expression to be evaluated | Functions applied to values, with no mutation | Haskell, OCaml, Racket, Clojure |
| Logic | A set of facts and rules | Relations; you ask questions and the system searches | Prolog, Datalog |

The first two describe **how** to compute step by step. The last two are **declarative**: they describe **what** is wanted and leave more of the how to the language. SQL is the declarative language most people already know (see [Database Design](../coursework/cs-6360-database-design)).

## Syntax and semantics

**Syntax** is the form of a program: which strings of characters are legal. **Semantics** is what a legal program means.

Syntax is specified with a **context-free grammar**, usually written in BNF (Backus-Naur form). Each rule says how a construct is built from smaller ones:

```text
<expr>   ::= <expr> "+" <term> | <term>
<term>   ::= <term> "*" <factor> | <factor>
<factor> ::= NUMBER | "(" <expr> ")"
```

A grammar is **ambiguous** if some string has two different parse trees. The naive rule `<expr> ::= <expr> "+" <expr> | <expr> "*" <expr> | NUMBER` lets `2 + 3 * 4` be read as $(2 + 3) \times 4$ or $2 + (3 \times 4)$. The layered grammar above removes the ambiguity by construction: `*` is introduced deeper in the grammar than `+`, so it binds tighter (**precedence**), and the left-recursive shape makes both operators group to the left (**associativity**), so `8 - 3 - 2` means $(8 - 3) - 2$.

Semantics is harder to pin down. The most common formal approach, **operational semantics**, defines meaning by rules for how an abstract machine executes each construct. In practice a lot of a language's semantics comes down to the three design questions in the next sections.

## Names: binding and scope

A **binding** associates a name with something (a value, a memory location, a type). **Scope** is the part of the program where a binding is visible. The question that separates languages: when a function uses a variable it did not define, which binding does it see?

- **Static (lexical) scoping:** the binding in the nearest enclosing block *in the source text*, where the function was **defined**. You can tell by reading the code.
- **Dynamic scoping:** the most recent binding still active at run time, found by walking back through the functions that were **called**. You can tell only by knowing the call history.

```python
x = "global"


def show():
    return x                 # which x? Under static scoping: the one visible where show is DEFINED


def caller():
    x = "caller's local"     # a different x; it would win under dynamic scoping
    return show()


assert caller() == "global"  # Python, like nearly all modern languages, is statically scoped
```

Dynamic scoping makes a function's behavior depend on who calls it, which is hard to reason about. It survives in a few places such as shell environment variables and some Lisp dialects.

### Closures

Static scoping plus functions as values creates a question. If a function is returned out of the block where it was defined, what happens to the outer variables it uses? The answer is a **closure**: the function value carries with it the environment in which it was created.

```python
def make_counter():
    count = 0

    def increment():
        nonlocal count
        count += 1
        return count

    return increment          # the returned function still has access to `count`


def test_closures_keep_their_environment():
    a, b = make_counter(), make_counter()
    assert [a(), a(), a()] == [1, 2, 3]
    assert b() == 1           # each call to make_counter created a separate `count`
```

<figure>
<svg viewBox="0 0 360 190" width="360" role="img" aria-label="Environment diagram. The global frame holds names a and b. Each points to its own increment function object. Each function object points to its own enclosing frame from a call to make_counter: one holds count equals 3, the other count equals 1.">
  <defs><marker id="clo-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="8" y="40" width="80" height="100"/>
    <rect x="130" y="30" width="96" height="40" rx="18"/><rect x="130" y="110" width="96" height="40" rx="18"/>
    <rect x="262" y="30" width="90" height="40"/><rect x="262" y="110" width="90" height="40"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.2" marker-end="url(#clo-arr)">
    <path d="M60 72 L128 52"/><path d="M60 112 L128 128"/>
    <path d="M226 50 L260 50"/><path d="M226 130 L260 130"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13">
    <text x="48" y="30" text-anchor="middle">global frame</text>
    <text x="22" y="77">a</text><text x="22" y="117">b</text>
    <text x="178" y="55" text-anchor="middle">increment</text><text x="178" y="135" text-anchor="middle">increment</text>
    <text x="307" y="55" text-anchor="middle">count = 3</text><text x="307" y="135" text-anchor="middle">count = 1</text>
    <text x="307" y="22" text-anchor="middle">captured frames</text>
    <text x="178" y="176" text-anchor="middle">function objects</text>
  </g>
</svg>
<figcaption>After the test below runs. Each call to make_counter created a new frame holding count; the function it returned keeps a pointer to that frame, so the frame outlives the call. That pair, code plus environment, is the closure.</figcaption>
</figure>

A closure is "a function plus its captured variables", which is very close to "an object with one method". The Python details, including `nonlocal`, are in [Iteration, scope and containers](../python/iteration-and-scope).

## Evaluation: when are arguments computed?

When you call `f(a + b)`, what exactly is handed to `f`?

- **Call by value.** Evaluate the argument first and pass the result. C, Java and most languages do this. (Python and Java pass *references* to objects by value, which is why a function can mutate a list you pass but cannot rebind your variable; see [References, copies and mutation](../python/references-and-copies).)
- **Call by reference.** Pass the variable's location, so assignments inside the function change the caller's variable. C++ reference parameters do this.
- **Call by name / call by need (lazy evaluation).** Pass the *unevaluated expression*. It is computed only if and when the function uses it. Call by need also remembers the result so it is computed at most once. Haskell works this way.

Evaluating arguments first is called **eager** or strict evaluation. Lazy evaluation has two visible effects: an argument that is never used is never computed (so it cannot crash or loop), and you can define infinite data structures and consume only the part you need.

Python is eager, but generators give laziness on demand, and `and`, `or` and `if` are lazy in every language (they must be, or `x != 0 and 10 / x > 1` would crash).

```python
import itertools


def naturals():
    n = 0
    while True:               # an infinite sequence; only what is requested gets computed
        yield n
        n += 1


def test_lazy_evaluation():
    squares = (n * n for n in naturals())            # nothing is computed yet
    assert list(itertools.islice(squares, 5)) == [0, 1, 4, 9, 16]

    calls = []

    def expensive():
        calls.append("ran")
        return True

    assert (False and expensive()) is False          # short-circuit: the right side is never evaluated
    assert calls == []
```

## Type systems

A **type** is a set of values together with the operations allowed on them. A **type system** is the set of rules that decides whether a program uses values consistently. Its purpose is to reject programs that would do something meaningless, such as dividing a string by a list, before or instead of letting them do damage.

Two independent axes describe a language. People mix them up constantly.

**When are types checked?**

- **Static typing:** before the program runs, from the source text. Java, C, Haskell, Rust.
- **Dynamic typing:** at run time, as each operation executes. Values carry their types; variables do not. Python, JavaScript, Racket.

**How strictly are they enforced?**

- **Strong typing:** an operation on the wrong type is an error. Python raises `TypeError` for `"3" + 4`.
- **Weak typing:** the language silently converts or reinterprets. JavaScript evaluates `"3" + 4` to `"34"`; C lets you treat an integer as a pointer.

So Python is dynamic *and* strong, C is static *and* weak. A language is **type safe** if a well-typed program can never perform an operation on a value of the wrong type or access memory it does not own. Type safety is a security property: buffer overflows and use-after-free bugs, which are behind a large share of real vulnerabilities, are exactly what C's lack of it permits (see [Systems programming in Unix](./systems-programming)).

Two features make static typing far less burdensome than it sounds:

- **Type inference.** The compiler deduces types you did not write. Given `let add x y = x + y`, an ML-family compiler works out that `x` and `y` are numbers by solving the constraints that each use imposes (this uses unification, described below).
- **Polymorphism.** One piece of code works for many types. **Parametric** polymorphism (generics) means the code is the same for every type: a function that reverses a list of anything. **Subtype** polymorphism means a value of a subclass can be used wherever the superclass is expected, with the method chosen at run time. **Ad hoc** polymorphism (overloading) means the same name has different implementations for different types.

## Functional programming

### Intuition

In mathematics, $f(x) = x^2 + 1$ always gives the same output for the same input, and computing $f(3)$ does not change anything else in the universe. Functional programming builds programs out of functions with that property. If nothing is ever modified, a whole class of bugs disappears: no value changes behind your back, order of evaluation stops mattering, and any expression can be replaced by its value.

### The core ideas

- **Pure functions.** The result depends only on the arguments, and there are no **side effects** (no mutation, no I/O). A pure function is easy to test, safe to run in parallel and safe to cache.
- **Immutability.** Data is not changed in place. "Updating" builds a new value that shares most of its structure with the old one.
- **First-class and higher-order functions.** Functions are values: stored in variables, passed as arguments, returned as results. A function that takes or returns a function is **higher-order**.
- **Recursion instead of loops.** With no mutable loop counter, repetition is expressed by a function calling itself.
- **Expressions, not statements.** Everything returns a value, including `if`.

Three higher-order functions replace most loops:

| Function | Does | Loop it replaces |
|---|---|---|
| `map f xs` | Applies `f` to every element | "for each x, compute something" |
| `filter p xs` | Keeps the elements where `p` is true | "for each x, if ..." |
| `fold` / `reduce` | Combines all elements into one value with a two-argument function | "accumulate a total" |

Here is the same computation, the sum of the squares of the even numbers, in Haskell and in Racket (a Scheme):

```haskell
sumEvenSquares :: [Int] -> Int
sumEvenSquares xs = sum (map (^ 2) (filter even xs))

-- Recursion with pattern matching: one equation per shape of the input.
len :: [a] -> Int
len []       = 0
len (_ : xs) = 1 + len xs
```

```scheme
(define (sum-even-squares xs)
  (foldl + 0 (map (lambda (x) (* x x)) (filter even? xs))))
```

and in Python, written functionally:

```python
from functools import reduce


def sum_even_squares(numbers):
    return reduce(lambda total, x: total + x, map(lambda x: x * x, filter(lambda x: x % 2 == 0, numbers)), 0)


def compose(f, g):
    """Higher-order: takes two functions, returns a new one."""
    return lambda x: f(g(x))


def test_functional_style():
    assert sum_even_squares([1, 2, 3, 4]) == 4 + 16
    assert sum_even_squares([]) == 0
    add_one_then_double = compose(lambda x: x * 2, lambda x: x + 1)
    assert add_one_then_double(5) == 12
```

**Currying** treats a function of two arguments as a function of one argument that returns a function of the other. In Haskell every function works this way, so `map (add 1) xs` passes a partially applied `add`.

### Tail calls

Recursion normally grows the call stack by one frame per call. A **tail call** is a call that is the very last thing a function does, so nothing in the current frame is needed afterward. Languages such as Scheme guarantee **tail-call optimization**: the frame is reused, and a tail-recursive function runs in constant stack space, exactly like a loop.

```scheme
(define (sum-to n acc)            ; the running total is carried in an accumulator
  (if (= n 0)
      acc
      (sum-to (- n 1) (+ acc n)))) ; tail call: nothing left to do after it returns
```

Python does not do this optimization, which is why deep recursion hits the recursion limit there.

### Where state goes

Real programs must read files and print output. Functional languages do not ban effects; they **isolate** them. The pure core of the program computes what should happen, and a thin outer layer performs it. Haskell enforces the separation in the type system: a function that does I/O has a different type from one that does not. The same discipline, "functional core, imperative shell", is a useful design habit in any language.

## Logic programming

### Intuition

In a logic language you do not write a procedure at all. You state **facts** and **rules** about a problem, then ask a **query**, and the language searches for values that make the query true. The same program can often be run "in several directions": a relation that computes an output from an input can also find the inputs that give a known output.

### Prolog in one example

```prolog
% Facts.
parent(ada, ben).
parent(ben, cy).
parent(ben, dee).

% Rules: the head is true if the body is true. Capitalized names are variables.
grandparent(X, Z) :- parent(X, Y), parent(Y, Z).
ancestor(X, Y) :- parent(X, Y).
ancestor(X, Y) :- parent(X, Z), ancestor(Z, Y).
```

```text
?- grandparent(ada, Who).
Who = cy ;
Who = dee.

?- ancestor(Who, cy).
Who = ben ;
Who = ada.
```

Nothing in the program says how to search. The second query runs the relation "backward", asking for ancestors instead of descendants, with no new code.

### How it runs: unification and backtracking

Two mechanisms do all the work.

**Unification** is two-way pattern matching. To unify two terms is to find values for their variables that make them identical. `parent(ada, Who)` unifies with `parent(ada, ben)` by binding `Who = ben`. It fails against `parent(ben, cy)` because `ada` and `ben` are different constants.

**Backtracking search.** To prove a goal, Prolog tries each fact and rule whose head unifies with it, in the order written. For a rule, it then has to prove each goal in the body, left to right. If a goal fails, it goes back to the most recent choice point, undoes the bindings made since, and tries the next alternative. This is depth-first search over a tree of choices, the same pattern as [backtracking](../dsa/backtracking).

A small unifier shows there is no magic. Variables are strings starting with an uppercase letter, compound terms are tuples:

```python
def is_variable(term):
    return isinstance(term, str) and term[:1].isupper()


def walk(term, bindings):
    """Follow variable bindings until reaching a non-variable or an unbound variable."""
    while is_variable(term) and term in bindings:
        term = bindings[term]
    return term


def unify(a, b, bindings):
    """Return bindings extended so that a and b become equal, or None if impossible."""
    a, b = walk(a, bindings), walk(b, bindings)
    if a == b:
        return bindings
    if is_variable(a):
        return {**bindings, a: b}
    if is_variable(b):
        return {**bindings, b: a}
    if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b):
        for x, y in zip(a, b):
            bindings = unify(x, y, bindings)
            if bindings is None:
                return None
        return bindings
    return None                                   # two different constants, or different shapes


def test_unification():
    assert unify(("parent", "ada", "Who"), ("parent", "ada", "ben"), {}) == {"Who": "ben"}
    assert unify(("parent", "ada", "Who"), ("parent", "ben", "cy"), {}) is None
    # Variables on both sides, bound consistently across the whole term.
    result = unify(("pair", "X", "X"), ("pair", "Y", "cy"), {})
    assert walk("X", result) == "cy" and walk("Y", result) == "cy"
    assert unify(("pair", "X", "X"), ("pair", "ben", "cy"), {}) is None    # X cannot be both
```

(A production unifier also performs an "occurs check" so that `X` is never bound to a term containing `X`.)

Because Prolog searches depth-first in textual order, the order of rules and goals affects efficiency and even termination. Writing the recursive `ancestor` rule with the recursive call first can loop forever. So Prolog is declarative in spirit, but you still need to know how the search runs. The same unification algorithm is what powers type inference in functional languages and resolution in [first-order logic](../coursework/cs-6364-artificial-intelligence).

## Common traps

- **Equating static with strong typing.** They are separate axes. Python is dynamic and strong; C is static and weak.
- **Confusing scope with lifetime.** Scope is where a name is visible in the text. Lifetime is how long the variable exists at run time. A closure's captured variable outlives the scope that declared it.
- **Thinking Python passes by reference.** It passes object references by value. Rebinding a parameter does not affect the caller; mutating the object does.
- **Assuming recursion is always slow.** With tail-call optimization it is a loop. Without it (Python), depth is limited.
- **Believing functional programs have no effects.** They have them at the edges, kept apart from the pure core.
- **Reading Prolog rules as assignments.** `=` unifies in both directions, and a rule states a relation, not a procedure.
- **Ignoring rule order in Prolog.** It changes the search and can cause infinite recursion.

## Explain it simply

Programming languages disagree about what a program even is. The style most people learn first treats it as a recipe: do this, then this, and keep changing what is in the bowl. Functional programming treats it as a formula: feed values in, get a value out, and never change anything that already exists. Logic programming treats it as a set of known facts and rules, and running the program means asking a question and letting the computer work out the answer.

Underneath those styles, every language has to settle the same few questions. When a piece of code mentions a name, which thing does it mean? Are the inputs to a function worked out before the function runs, or only if they are needed? And how much does the language check that you are not mixing up kinds of values, like adding a word to a number?

**Analogy.** Three ways to get dinner. Imperative: follow a recipe step by step, stirring one pot. Functional: an assembly of machines where each takes ingredients in and pushes a result out, and no machine ever alters what it was given, so you can rearrange or duplicate machines without surprises. Logic: you tell a well-read assistant "the guests are vegetarian, we have rice and beans, dinner is at seven" and ask "what can we serve?". The assistant searches its knowledge for something that fits everything you said, and if its first idea falls through it backs up and tries the next.

## Practice questions

1. What is the difference between syntax and semantics?
2. How does a grammar encode that `*` binds tighter than `+`?
3. Under static scoping, which binding does a free variable in a function refer to? Under dynamic scoping?
4. What is a closure?
5. Explain call by value, call by reference and call by need.
6. Classify Python, C, Java and JavaScript as static or dynamic, and say which are commonly called weakly typed.
7. What makes a function pure, and name two practical benefits.
8. What do `map`, `filter` and `fold` do?
9. What is a tail call and why does it matter?
10. What two mechanisms does Prolog use to answer a query?
11. Does `f(X, b)` unify with `f(a, Y)`? With `f(a, c)`?

::: details Answers
1. Syntax is the set of rules for which programs are well-formed. Semantics is what a well-formed program means, that is, what it computes.
2. By layering nonterminals: the rule for `+` is built from terms, and the rule for `*` is built from factors, so multiplications are grouped lower in the parse tree and evaluated first.
3. Static: the binding in the nearest enclosing scope where the function was defined. Dynamic: the most recent binding still active in the chain of calls at run time.
4. A function value bundled with the environment (the variable bindings) in which it was defined, so it can still use those variables after their defining scope has returned.
5. By value: the argument is evaluated and its value passed. By reference: the location of the caller's variable is passed, so the callee can assign to it. By need: the unevaluated expression is passed and is evaluated at most once, the first time it is used.
6. Python and JavaScript are dynamically typed; C and Java are statically typed. C and JavaScript are usually called weakly typed because of unchecked casts and implicit conversions.
7. Its output depends only on its inputs and it has no side effects. It is easy to test, safe to parallelize, and its results can be cached or substituted freely.
8. `map` applies a function to every element. `filter` keeps the elements that satisfy a predicate. `fold` combines all the elements into a single value using a two-argument function and a starting value.
9. A call in the last position of a function, with nothing left to do after it returns. A language with tail-call optimization reuses the stack frame, so tail recursion uses constant stack space.
10. Unification, to match goals against facts and rule heads, and depth-first backtracking search over the alternatives.
11. Yes, with `X = a` and `Y = b`. No: the second arguments `b` and `c` are different constants.
:::

## Further reading

- [Structure and Interpretation of Computer Programs](https://sarabander.github.io/sicp/) by Abelson and Sussman (Creative Commons). Functions, closures, environments and evaluation, built from scratch in Scheme.
- [Learn You a Haskell for Great Good](https://learnyouahaskell.com/) by Miran Lipovača. Free online introduction to pure, lazy functional programming.
- [Learn Prolog Now](https://lpn.swi-prolog.org/lpnpage.php?pageid=online) by Blackburn, Bos and Striegnitz. Free online; unification and proof search are explained step by step.
- [Crafting Interpreters](https://craftinginterpreters.com/) by Robert Nystrom. Free online; implementing scoping, closures and classes makes the concepts concrete.
- [Programming Languages: Application and Interpretation](https://www.plai.org/) by Shriram Krishnamurthi. Free textbook on language design through interpreters.
- [The Racket Guide](https://docs.racket-lang.org/guide/). Official documentation for a modern Scheme.
