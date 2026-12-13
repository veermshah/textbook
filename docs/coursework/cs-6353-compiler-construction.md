---
title: "CS 6353: Compiler Construction"
description: "UT Dallas CS 6353 study guide: lexing with DFAs, LL and LR parsing, ASTs, type checking, intermediate code, classic optimizations and code generation."
seoTitle: "CS 6353 Compiler Construction (UT Dallas): study guide"
---

# CS 6353: Compiler Construction

## Where this fits

A compiler translates a program in one language into an equivalent program in another, usually from something people write to something a machine runs. CS 6353 Compiler Construction at UT Dallas covers lexical analysis, regular expressions and finite automata, syntax analysis, semantic analysis with symbol tables and type checking, code optimization and code generation.

No other chapter of this book teaches compilers, so this page teaches the course itself. It reuses three ideas taught elsewhere:

| Course topic | Where the foundation is |
|---|---|
| Regular expressions, NFAs, DFAs | [Automata and computability](../systems-and-theory/automata-theory) |
| Context-free grammars, ambiguity, precedence | [Automata and computability](../systems-and-theory/automata-theory), [Programming language paradigms](../systems-and-theory/programming-language-paradigms) |
| Scoping, type systems | [Programming language paradigms](../systems-and-theory/programming-language-paradigms) |
| Machine instructions, registers, the stack | [Computer architecture and digital logic](../systems-and-theory/computer-architecture-and-digital-logic) |
| Graph traversal, graph coloring | [Graphs: BFS, DFS and grids](../dsa/graph-traversal) |

Why it is worth knowing even if you never write a compiler: the same pipeline is inside every interpreter, linter, query engine, template language and config parser, and it explains what your compiler will and will not optimize for you.

## The pipeline

A compiler is a sequence of passes. Each one consumes a representation of the program and produces a more machine-like one.

```text
source text
   |  lexer             characters      -> tokens
   |  parser            tokens          -> abstract syntax tree (AST)
   |  semantic analysis AST             -> AST annotated with types and symbols
   |  IR generation     AST             -> intermediate representation (IR)
   |  optimizer         IR              -> better IR
   v  code generator    IR              -> assembly or machine code
```

The first three passes are the **front end**: they depend on the source language and decide whether the program is valid. The last two are the **back end**: they depend on the target machine. The IR in the middle is the trick that keeps the work manageable. With $m$ languages and $n$ machines you write $m$ front ends and $n$ back ends, instead of $m \times n$ compilers. LLVM is this design made into a product.

The running example for this page is the statement `x = (a + b) * (a + b) + 2 * 8`.

## Lexing

### Intuition

Reading a program one character at a time is miserable. The **lexer** (scanner) groups characters into **tokens**, the words of the language: identifiers, numbers, keywords, operators. It also throws away what the parser does not care about, such as whitespace and comments.

### Mechanism

Each kind of token is described by a **regular expression**: an identifier is a letter followed by letters or digits, a number is one or more digits. A lexer generator (lex, flex) turns the set of regular expressions into one **DFA** by the chain regex to NFA to DFA, described in [Automata and computability](../systems-and-theory/automata-theory). The DFA reads characters and is in an accepting state whenever the text so far is a complete token.

Two rules settle ambiguity:

- **Longest match (maximal munch).** Keep reading as long as the text can still become a token. `count1` is one identifier, not `count` and `1`; `>=` is one operator.
- **Priority.** If the longest match fits two patterns, the one listed first wins. That is how `while` becomes a keyword rather than an identifier.

```python
import re

TOKEN_SPEC = [("NUM", r"\d+"), ("ID", r"[A-Za-z_]\w*"), ("OP", r"[-+*/=()]"), ("SKIP", r"\s+")]
TOKEN_RE = re.compile("|".join(f"(?P<{name}>{pattern})" for name, pattern in TOKEN_SPEC))


def lex(source):
    tokens, position = [], 0
    while position < len(source):
        match = TOKEN_RE.match(source, position)
        if not match:
            raise SyntaxError(f"unexpected character {source[position]!r} at {position}")
        if match.lastgroup != "SKIP":
            tokens.append((match.lastgroup, match.group()))
        position = match.end()
    return tokens


def test_lexer():
    assert lex("x1 = 42+y") == [("ID", "x1"), ("OP", "="), ("NUM", "42"), ("OP", "+"), ("ID", "y")]
    try:
        lex("a $ b")
    except SyntaxError as error:
        assert "'$'" in str(error)
```

Lexing is $O(n)$ in the length of the source.

## Parsing

### Intuition

Tokens are a flat list. The **parser** recovers the nesting: which operator applies to which operands, which statements belong to which block. The rules of nesting are a **context-free grammar**, and the parser's job is to find the derivation of the token sequence, or report a syntax error.

Regular expressions cannot do this job, because matching nested parentheses needs unbounded counting. That is exactly the gap between regular and context-free languages.

There are two families of practical parsers. Both read the input left to right in linear time, and they differ in the direction they build the tree.

### Top-down: LL parsing and recursive descent

A **top-down** parser starts from the start symbol and predicts which rule to expand next. **LL(1)** means: scan **L**eft to right, build a **L**eftmost derivation, and decide using **1** token of lookahead.

The hand-written form is **recursive descent**: one function per nonterminal, each of which looks at the next token, picks a rule, and calls the functions for the symbols on that rule's right side. It is the easiest parser to write and to debug, and most production compilers use it.

For one token to be enough, the grammar must cooperate:

- **No left recursion.** A rule like `E -> E + T` makes the function for `E` call itself immediately, forever. Rewrite it as repetition: `E -> T { + T }`.
- **No common prefixes.** If two alternatives start the same way, factor the shared part out (left factoring).

The formal test uses two sets. **FIRST(α)** is the set of tokens that can begin a string derived from α. **FOLLOW(A)** is the set of tokens that can come right after nonterminal A. A grammar is LL(1) when, for every nonterminal, the alternatives can be told apart by these sets: their FIRST sets do not overlap, and if one alternative can derive the empty string, its FOLLOW set does not overlap the others' FIRST sets. From the sets you can fill a **parse table** indexed by (nonterminal, lookahead token), which is what a table-driven LL parser uses in place of recursion.

Here is a recursive descent parser for this grammar, which encodes that `*` binds tighter than `+` and that both group to the left:

```text
stmt   -> ID "=" expr
expr   -> term   { ("+" | "-") term }
term   -> factor { ("*" | "/") factor }
factor -> NUM | ID | "(" expr ")"
```

```python
class Parser:
    def __init__(self, tokens):
        self.tokens, self.i = tokens + [("EOF", "")], 0

    def peek(self):
        return self.tokens[self.i][1]

    def take(self, expected=None):
        kind, text = self.tokens[self.i]
        if expected is not None and text != expected:
            raise SyntaxError(f"expected {expected!r}, found {text!r}")
        self.i += 1
        return kind, text

    def statement(self):                         # stmt -> ID "=" expr
        _, name = self.take()
        self.take("=")
        tree = ("assign", name, self.expr())
        self.take("")                            # must be at end of input
        return tree

    def expr(self):                              # expr -> term { (+|-) term }
        node = self.term()
        while self.peek() in ("+", "-"):
            op = self.take()[1]
            node = (op, node, self.term())       # left-associative: the tree grows down the left
        return node

    def term(self):                              # term -> factor { (*|/) factor }
        node = self.factor()
        while self.peek() in ("*", "/"):
            op = self.take()[1]
            node = (op, node, self.factor())
        return node

    def factor(self):                            # factor -> NUM | ID | "(" expr ")"
        kind, text = self.take()
        if kind == "NUM":
            return ("num", int(text))
        if kind == "ID":
            return ("var", text)
        if text == "(":
            node = self.expr()
            self.take(")")
            return node
        raise SyntaxError(f"unexpected {text!r}")


def parse(source):
    return Parser(lex(source)).statement()


def test_parser():
    assert parse("x = a + 2 * b") == ("assign", "x", ("+", ("var", "a"), ("*", ("num", 2), ("var", "b"))))
    assert parse("x = 8 - 3 - 2")[2] == ("-", ("-", ("num", 8), ("num", 3)), ("num", 2))   # (8 - 3) - 2
    for bad in ["x = (a + b", "x = * 2", "x = a b"]:
        try:
            parse(bad)
            raise AssertionError("should not parse")
        except SyntaxError:
            pass
```

### Bottom-up: LR parsing

A **bottom-up** parser works the other way: it reads tokens until it recognizes the right-hand side of a rule, then replaces it with the left-hand side, building the tree from the leaves up. **LR** means scan **L**eft to right and produce a **R**ightmost derivation in reverse.

The machine is a stack and two actions:

- **Shift:** push the next token.
- **Reduce:** the top of the stack matches a rule's right side; pop it and push the rule's nonterminal.

Parsing `a + b * c` with the usual expression grammar:

| Stack | Remaining input | Action |
|---|---|---|
| | `a + b * c` | shift |
| `a` | `+ b * c` | reduce to `E` (through `F`, `T`) |
| `E` | `+ b * c` | shift, shift |
| `E + b` | `* c` | reduce `b` to `T` |
| `E + T` | `* c` | **shift**, not reduce: `*` binds tighter |
| `E + T * c` | | reduce `c` to `F`, then `T * F` to `T` |
| `E + T` | | reduce to `E`, accept |

The hard part is the decision in the fifth row: shift or reduce? An LR parser answers with a table built ahead of time from the grammar. The table is a DFA whose states are sets of **items**, where an item is a rule with a dot marking how much of it has been seen (`E -> E + . T`). The current state and the next token index the table, which says shift, reduce by rule $k$, accept, or error.

When the table has two entries for one cell, the grammar has a **conflict**: **shift-reduce** (the classic example is the dangling `else`) or **reduce-reduce**. Conflicts mean the grammar is ambiguous or needs more lookahead than the method provides.

The variants differ in how precisely they compute when a reduction is allowed: **SLR** (uses FOLLOW sets, smallest tables, most conflicts), **LALR(1)** (what yacc and bison generate, the usual compromise) and canonical **LR(1)** (most powerful, largest tables).

| | LL(1) | LR(1) family |
|---|---|---|
| Builds the tree | Top-down, predicts rules | Bottom-up, recognizes rules after seeing them |
| Left recursion | Must be removed | Handled naturally |
| Grammars accepted | Fewer | Strictly more |
| Usually written | By hand (recursive descent) | By a generator (yacc, bison) |
| Error messages | Easier to make good | Harder |

### Parse trees and ASTs

A **parse tree** records every grammar rule used, including helper nonterminals like `term` and `factor` and punctuation like parentheses. An **abstract syntax tree (AST)** keeps only what matters for meaning: operators and operands. Parentheses disappear because the tree shape already says what they said. Every later phase works on the AST. The parser above builds the AST directly as nested tuples.

<figure>
<svg viewBox="0 0 360 195" width="360" role="img" aria-label="Abstract syntax tree for x equals a plus 2 times b. The root is the assignment, with children x and plus. Plus has children a and times. Times has children 2 and b.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M140 34 L80 64 M160 34 L220 64 M222 89 L180 113 M238 89 L280 113 M282 138 L258 160 M298 138 L322 160"/>
    <circle cx="150" cy="24" r="15"/><circle cx="70" cy="75" r="15"/><circle cx="230" cy="75" r="15"/>
    <circle cx="170" cy="126" r="15"/><circle cx="290" cy="126" r="15"/><circle cx="250" cy="174" r="15"/><circle cx="330" cy="174" r="15"/>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="14" text-anchor="middle">
    <text x="150" y="29">=</text><text x="70" y="80">x</text><text x="230" y="80">+</text>
    <text x="170" y="131">a</text><text x="290" y="131">*</text><text x="250" y="179">2</text><text x="330" y="179">b</text>
  </g>
</svg>
<figcaption>The AST for x = a + 2 * b. The multiplication sits below the addition, so it is evaluated first; no parentheses or grammar helpers such as term and factor remain.</figcaption>
</figure>

## Semantic analysis

A program can be grammatical and still meaningless: `x = y + 1` where `y` was never declared, or a string divided by a list. Grammars cannot express these rules, because they depend on context: what was declared earlier and with what type. **Semantic analysis** walks the AST and checks them.

### Symbol tables and scope

A **symbol table** maps each name to what is known about it: its kind, its type, and where it lives. To handle nested scopes, the table is a stack (or chain) of dictionaries. Entering a block pushes a new dictionary; leaving pops it. Lookup searches from the innermost scope outward, which is exactly static scoping.

### Type checking

The type checker computes a type for every expression **bottom-up**, using one rule per kind of node: a literal has its own type; a variable has its declared type; an arithmetic node requires numeric operands and produces a numeric result; an assignment requires the right side's type to be compatible with the left side's. Any rule that fails is a compile-time type error. Where the language allows it, the checker inserts **coercions** (an int widened to a float) as explicit nodes in the tree.

```python
def check_types(node, symbols):
    """Return the type of an expression AST, or raise TypeError. symbols: name -> type."""
    kind = node[0]
    if kind == "num":
        return "int"
    if kind == "var":
        if node[1] not in symbols:
            raise TypeError(f"undeclared variable {node[1]}")
        return symbols[node[1]]
    if kind == "assign":
        value_type = check_types(node[2], symbols)
        declared = symbols.setdefault(node[1], value_type)      # first assignment declares the variable
        if declared != value_type:
            raise TypeError(f"cannot assign {value_type} to {node[1]} of type {declared}")
        return declared
    left, right = check_types(node[1], symbols), check_types(node[2], symbols)
    if left != "int" or right != "int":
        raise TypeError(f"operator {kind} needs int operands, got {left} and {right}")
    return "int"


def test_type_checker():
    symbols = {"a": "int", "s": "string"}
    assert check_types(parse("x = a + 1"), symbols) == "int" and symbols["x"] == "int"
    for bad in ["y = a + s", "y = missing * 2", "s = a + 1"]:
        try:
            check_types(parse(bad), dict(symbols))
            raise AssertionError("should not type-check")
        except TypeError:
            pass
```

The formal framework for this phase is **syntax-directed translation**: attach attributes (such as a type) to grammar symbols, with rules for computing them. Attributes computed from children are **synthesized**; attributes passed down from the parent or siblings are **inherited**.

## Intermediate representation

### Intuition

The AST is close to the source language, and machine code is close to one particular processor. Optimizations are easiest on something in between: simple enough that every operation is explicit, abstract enough that it does not mention real registers.

### Three-address code

The standard IR is **three-address code**: a list of instructions, each with at most one operator, two operands and one result. Complicated expressions are broken up with compiler-generated **temporaries**. The running example becomes:

```text
t1 = a + b
t2 = a + b
t3 = t1 * t2
t4 = 2 * 8
t5 = t3 + t4
x  = t5
```

Generating it is a post-order walk of the AST: emit code for the children, then one instruction for the node.

```python
def to_three_address(tree):
    """Lower an assignment AST to a list of (dest, op, arg1, arg2) instructions."""
    code, counter = [], [0]

    def walk(node):
        if node[0] == "num":
            return node[1]                       # constants and names are used directly as operands
        if node[0] == "var":
            return node[1]
        left, right = walk(node[1]), walk(node[2])
        counter[0] += 1
        temp = f"t{counter[0]}"
        code.append((temp, node[0], left, right))
        return temp

    _, target, expression = tree
    code.append((target, "copy", walk(expression), None))
    return code


EXAMPLE = to_three_address(parse("x = (a + b) * (a + b) + 2 * 8"))


def test_three_address_code():
    assert EXAMPLE == [
        ("t1", "+", "a", "b"), ("t2", "+", "a", "b"), ("t3", "*", "t1", "t2"),
        ("t4", "*", 2, 8), ("t5", "+", "t3", "t4"), ("x", "copy", "t5", None),
    ]
```

### Basic blocks and the control-flow graph

With branches and loops, the instruction list is cut into **basic blocks**: maximal runs of instructions with one entry at the top and one exit at the bottom, so that if the first instruction runs, they all do. Blocks are the nodes of the **control-flow graph (CFG)**; an edge means control can pass from one block to another. Optimizations are classified by how much they look at: **local** (inside one block), **global** (a whole function's CFG) or **interprocedural**.

Global optimizations rely on **data-flow analysis**, which computes a fact at every program point by iterating over the CFG until nothing changes. The textbook example is **liveness**: a variable is live at a point if its current value may be read later. It is computed backward: what is live before an instruction is what the instruction reads, plus what was live after it minus what it writes.

**Static single assignment (SSA)** form is the IR variant most modern compilers use. Every variable is assigned exactly once; reassignments create new versions (`x1`, `x2`), and where two paths merge, a **phi function** selects the version from whichever path was taken. With one definition per name, "where did this value come from?" has an immediate answer, which makes many optimizations simpler and faster.

## Optimization

An optimization rewrites the IR into something faster or smaller that **behaves identically**. Each one is small. The power comes from running them in sequence, repeatedly, because each exposes opportunities for the others.

| Optimization | What it does | Example |
|---|---|---|
| Constant folding | Computes constant expressions at compile time | `t4 = 2 * 8` becomes `t4 = 16` |
| Constant and copy propagation | Replaces a variable with the constant or variable it was just set to | after `t4 = 16`, uses of `t4` become `16` |
| Common subexpression elimination (CSE) | Reuses a value that was already computed and has not changed | the second `a + b` reuses `t1` |
| Dead code elimination | Deletes instructions whose result is never used | the now-unused `t2 = a + b` |
| Strength reduction | Replaces an expensive operation with a cheaper equivalent | `i * 8` becomes `i << 3`; a multiply by the loop counter becomes a running addition |
| Loop-invariant code motion | Moves a computation that gives the same result on every iteration out of the loop | `n * n` inside `for i in range(k)` |
| Inlining | Replaces a call with the body of the function | removes call overhead and exposes the body to the optimizations above |

**CSE needs care**: `a + b` can be reused only if neither `a` nor `b` has been reassigned in between. The standard local method, **value numbering**, handles this by giving each computed value a number and looking up (operator, value number, value number) in a table.

The pass below does constant folding, copy propagation and CSE over one basic block, then dead code elimination.

```python
import operator

FOLD = {"+": operator.add, "-": operator.sub, "*": operator.mul}


def optimize_block(code, live_out):
    """Local optimization of straight-line three-address code. live_out: names needed afterwards."""
    replacement, available, result = {}, {}, []
    for dest, op, a, b in code:
        a, b = replacement.get(a, a), replacement.get(b, b)          # propagate constants and copies
        if op == "copy":
            replacement[dest] = a
            if dest in live_out:
                result.append((dest, "copy", a, None))
        elif isinstance(a, int) and isinstance(b, int) and op in FOLD:
            replacement[dest] = FOLD[op](a, b)                       # constant folding
        elif (op, a, b) in available:
            replacement[dest] = available[(op, a, b)]                # common subexpression: reuse it
        else:
            available[(op, a, b)] = dest
            result.append((dest, op, a, b))
    used, kept = set(live_out), []
    for dest, op, a, b in reversed(result):                          # dead code elimination, backward
        if dest in used:
            kept.append((dest, op, a, b))
            used |= {x for x in (a, b) if isinstance(x, str)}
    return kept[::-1]


def run(code, env):
    env = dict(env)
    for dest, op, a, b in code:
        value = lambda x: env[x] if isinstance(x, str) else x
        env[dest] = value(a) if op == "copy" else FOLD[op](value(a), value(b))
    return env


def test_optimizer_preserves_meaning():
    optimized = optimize_block(EXAMPLE, live_out={"x"})
    assert optimized == [
        ("t1", "+", "a", "b"),          # computed once
        ("t3", "*", "t1", "t1"),        # the second a + b was replaced by t1
        ("t5", "+", "t3", 16),          # 2 * 8 was folded to 16
        ("x", "copy", "t5", None),
    ]
    for a, b in [(1, 2), (5, -3), (0, 0)]:
        assert run(optimized, {"a": a, "b": b})["x"] == run(EXAMPLE, {"a": a, "b": b})["x"] == (a + b) ** 2 + 16
```

The final assertion is the rule every optimization must obey: same inputs, same observable result. (This simple pass assumes each temporary is assigned once and that `a` and `b` are not reassigned inside the block, which is true of code produced by `to_three_address`. A real compiler has to check.)

## Code generation

The back end turns IR into instructions for a real machine. It has three jobs.

- **Instruction selection.** Choose machine instructions that implement each IR operation. Many machines offer several ways (an address computation and a load in one instruction, for example), so this is pattern matching over the IR, often formulated as tiling a tree with instruction patterns at minimum cost.
- **Register allocation.** The IR uses unlimited temporaries; a processor has perhaps 16 or 32 registers, and registers are far faster than memory. The classic method is **graph coloring**. Compute liveness, then build an **interference graph**: one node per temporary, an edge between two temporaries that are live at the same time. Coloring the graph with $k$ colors assigns each temporary one of $k$ registers so that no two values that are needed simultaneously share one. Graph coloring is NP-complete, so compilers use heuristics, and temporaries that cannot be colored are **spilled** to the stack. Faster compilers use **linear scan**, which sweeps once over live intervals.
- **Instruction ordering and layout.** Arrange code for the pipeline and cache, and lay out each function's **stack frame** (saved registers, locals, spilled temporaries) according to the platform's **calling convention**.

A sketch of the optimized example on a machine with registers `r1` to `r3`:

```asm
load r1, a          # r1 = a
load r2, b          # r2 = b
add  r1, r1, r2     # t1 = a + b        (r2 is free again: b is dead)
mul  r1, r1, r1     # t3 = t1 * t1
addi r1, r1, 16     # t5 = t3 + 16
store x, r1
```

Final small cleanups are done by a **peephole optimizer**, which slides a window of a few instructions over the output and replaces known wasteful patterns, such as a store followed immediately by a load of the same location.

**Run time.** Some languages finish the job differently. An **interpreter** executes the AST or a compact **bytecode** directly. A **just-in-time (JIT) compiler** starts by interpreting, measures which code is hot, and compiles that code to machine code while the program runs, using what it has observed about actual types and branches.

## Common traps

- **Confusing the lexer's job with the parser's.** The lexer finds tokens with regular expressions; nesting is the parser's job and needs a grammar.
- **Left recursion in a recursive descent parser.** It recurses forever. Rewrite as a loop.
- **Encoding precedence in the wrong direction.** Lower-precedence operators go *higher* in the grammar, nearer the start symbol.
- **Mixing up parse tree and AST.** The parse tree mirrors the grammar; the AST drops everything that does not affect meaning.
- **Thinking LL and LR differ in reading direction.** Both read left to right. They differ in whether the tree is built top-down or bottom-up.
- **Reusing a common subexpression across a reassignment.** `a + b` before and after `a = 5` are different values.
- **Assuming an optimization may change behavior "slightly".** It may not. Floating-point reassociation, for instance, can change results and is off by default for that reason.
- **Expecting optimal register allocation.** It is NP-complete; compilers use good heuristics.

## Explain it simply

A compiler is a translator that turns the code people write into the very simple instructions a processor understands. It works like a careful human translator would. First it splits the text into words. Then it works out the grammar of each sentence, drawing a tree that shows what applies to what. Then it checks that the sentences make sense, for example that you are not adding a number to a name. Then it rewrites everything in a plain, step-by-step intermediate form, tidies that up so no work is done twice or done for nothing, and finally writes it out in the processor's own language.

**Analogy.** Think of turning a chef's recipe into instructions for a kitchen robot that only understands "pick up", "put down", "heat" and "stir". You read the recipe (lexing and parsing), make sure it does not ask for an ingredient that was never listed (semantic checks), and write out every tiny step (intermediate code). Then you notice the recipe says "chop an onion" twice for the same dish and chop once, and that "2 cups plus 3 cups" can just be "5 cups" (optimization). Finally you decide which of the robot's two hands holds what at each moment, since it cannot hold everything at once (register allocation).

## Practice questions

1. Name the phases of a compiler in order and say what each consumes and produces.
2. Why is an intermediate representation used instead of translating the AST directly to machine code?
3. What are the longest-match and priority rules in lexing?
4. Why can a regular expression not describe the syntax of arithmetic with parentheses?
5. Why does left recursion break a recursive descent parser, and how is it removed?
6. What do FIRST and FOLLOW sets contain, and what are they used for?
7. What are the shift and reduce actions of an LR parser? What is a shift-reduce conflict?
8. What is the difference between a parse tree and an AST?
9. Translate `y = (c - d) * (c - d) + c` to three-address code, then apply common subexpression elimination.
10. Give an example of constant folding, strength reduction and loop-invariant code motion.
11. How does graph coloring perform register allocation? What happens when there are too few colors?

::: details Answers
1. Lexer: characters to tokens. Parser: tokens to an AST. Semantic analysis: AST to a type-checked, annotated AST. IR generation: AST to intermediate code. Optimizer: IR to better IR. Code generator: IR to target assembly or machine code.
2. It separates language-specific work from machine-specific work, so $m$ languages and $n$ targets need $m + n$ components instead of $m \times n$, and it gives optimizations a simple, uniform form to work on.
3. Longest match: take the longest prefix of the remaining input that forms a token. Priority: if two patterns match that same longest text, the one listed first wins (so keywords beat identifiers).
4. Balanced nesting requires remembering an unbounded count of open parentheses, which a finite automaton cannot do. It needs a context-free grammar.
5. The function for `A` with rule `A -> A x` calls itself before consuming any input, so it never terminates. Rewrite `A -> A x | y` as `A -> y { x }` (or with a new right-recursive nonterminal).
6. FIRST(α) is the set of tokens that can start a string derived from α. FOLLOW(A) is the set of tokens that can appear immediately after A. They decide which rule an LL(1) parser predicts for each lookahead token, and when an SLR parser may reduce.
7. Shift pushes the next input token onto the stack. Reduce replaces the symbols on top of the stack that match a rule's right-hand side with its left-hand side. A shift-reduce conflict is a state and lookahead where the table allows both, as with the dangling `else`.
8. A parse tree has a node for every grammar rule applied, including helper nonterminals and punctuation. An AST keeps only the operators, operands and structure that determine meaning.
9. `t1 = c - d; t2 = c - d; t3 = t1 * t2; t4 = t3 + c; y = t4`. After CSE: `t1 = c - d; t3 = t1 * t1; t4 = t3 + c; y = t4`.
10. Folding: `60 * 60` becomes `3600`. Strength reduction: `x * 2` becomes `x + x` or `x << 1`. Invariant code motion: computing `limit - 1` once before a loop instead of on every iteration.
11. Build an interference graph whose nodes are temporaries and whose edges join temporaries that are live at the same time; a $k$-coloring assigns each temporary one of $k$ registers with no conflicts. Temporaries that cannot be colored are spilled to memory, with loads and stores inserted around their uses.
:::

## Suggested problems

- [224. Basic Calculator](https://leetcode.com/problems/basic-calculator/) and [227. Basic Calculator II](https://leetcode.com/problems/basic-calculator-ii/) (lexing and precedence)
- [772. Basic Calculator III](https://leetcode.com/problems/basic-calculator-iii/) (recursive descent)
- [150. Evaluate Reverse Polish Notation](https://leetcode.com/problems/evaluate-reverse-polish-notation/) (a stack machine)
- [385. Mini Parser](https://leetcode.com/problems/mini-parser/)

## Further reading

- [Crafting Interpreters](https://craftinginterpreters.com/) by Robert Nystrom. Free online; builds a scanner, recursive descent parser, tree-walking interpreter and bytecode compiler.
- [Introduction to Compilers and Language Design](https://www3.nd.edu/~dthain/compilerbook/) by Douglas Thain. Free online textbook covering scanning through code generation.
- [Stanford CS 143 Compilers](https://web.stanford.edu/class/cs143/). Public lecture notes on LL and LR parsing, semantic analysis and code generation.
- [Cornell CS 6120: Advanced Compilers](https://www.cs.cornell.edu/courses/cs6120/2020fa/self-guided/) by Adrian Sampson. Free self-guided course on IRs, data-flow analysis, SSA and optimization.
- [LLVM Tutorial: My First Language Frontend](https://llvm.org/docs/tutorial/MyFirstLanguageFrontend/index.html). Official documentation; shows a real IR and optimizer in use.
- [GNU Bison manual](https://www.gnu.org/software/bison/manual/). Official documentation for an LALR(1) parser generator, including how to read conflicts.
