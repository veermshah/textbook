---
title: "CS 4341 Digital Logic and Computer Design (UT Dallas): exam review"
description: "UT Dallas CS 4341 exam review: Boolean algebra, Karnaugh maps, adders, flip-flops, timing, FSM design, memory and datapaths, with a practice exam."
---

# CS 4341 Digital Logic and Computer Design (UT Dallas): exam review

## Where this fits

CS 4341 Digital Logic and Computer Design at UT Dallas builds a computer from gates up. The catalog description lists Boolean algebra and logic circuits, synchronous sequential circuits, gate-level design of the arithmetic logic shift unit (ALSU), registers and memory, register transfer operations, and the design of the datapath and control unit of a small computer, ending with the input-output interface. It follows [CS 2340](./cs-2340-computer-architecture), which taught the same processor from the programmer's side, and it is taken alongside the CS 4141 lab. Public syllabi use Harris and Harris, *Digital Design and Computer Architecture*, with Mano and Kime's *Logic and Computer Design Fundamentals* as a second reference.

This page is a finals-week review. It condenses each topic to the rules and procedures exams test, works one example of each, and ends with a practice exam. The underlying ideas are taught in the chapters below.

| Course topic | Where it is taught in depth |
|---|---|
| Number systems, two's complement | [Computer architecture and digital logic](../systems-and-theory/computer-architecture-and-digital-logic), [CS 2340 review](./cs-2340-computer-architecture) |
| Boolean algebra, gates, sum of products | [Computer architecture and digital logic](../systems-and-theory/computer-architecture-and-digital-logic), [Discrete math and proofs](../math/discrete-math); identities and canonical forms on this page |
| Karnaugh maps, don't cares | This page |
| Adders, multiplexers, decoders, ALUs | [Computer architecture and digital logic](../systems-and-theory/computer-architecture-and-digital-logic); lookahead, overflow and ALU design on this page |
| Latches, flip-flops, timing | This page |
| Finite state machine design | This page; the theory of finite automata in [Automata and computability](../systems-and-theory/automata-theory) |
| Memory arrays, register transfer | This page |
| Datapath and control unit | [CS 2340 review](./cs-2340-computer-architecture) (control table), [Computer architecture and digital logic](../systems-and-theory/computer-architecture-and-digital-logic) |
| Hardware description languages | This page (a short Verilog reference) |

## Boolean algebra

### The identities you actually use

Write $A'$ for NOT $A$, $AB$ for AND and $A + B$ for OR. Beyond the obvious ones ($A + 0 = A$, $A \cdot 1 = A$, $A + A' = 1$, $AA' = 0$), these do almost all the work:

| Name | Form | Dual |
|---|---|---|
| Idempotence | $A + A = A$ | $AA = A$ |
| Absorption | $A + AB = A$ | $A(A + B) = A$ |
| Combining | $AB + AB' = A$ | $(A + B)(A + B') = A$ |
| Simplification | $A + A'B = A + B$ | $A(A' + B) = AB$ |
| De Morgan | $(A + B)' = A'B'$ | $(AB)' = A' + B'$ |
| Consensus | $AB + A'C + BC = AB + A'C$ | $(A + B)(A' + C)(B + C) = (A + B)(A' + C)$ |
| Distributive (the odd one) | $A + BC = (A + B)(A + C)$ | $A(B + C) = AB + AC$ |

The **dual** of an identity swaps AND with OR and 0 with 1; if an identity is true, so is its dual. The second distributive law has no analogue in ordinary arithmetic, which is why students forget it.

**Worked example.** Simplify $F = A'B'C + A'BC + AB'C$. Group the first two: $A'C(B' + B) = A'C$. So $F = A'C + AB'C = C(A' + AB') = C(A' + B')$ by simplification. The K-map below would give the same answer, $A'C + B'C$.

### Canonical forms

A **minterm** is an AND of all $n$ variables, each plain or complemented, true on exactly one row of the truth table. Number rows in binary with the first variable as the most significant bit; minterm $m_5$ of $(A, B, C)$ is $AB'C$. A **maxterm** is the OR that is false on exactly one row: $M_5 = A' + B + C'$.

- **Sum of minterms** (canonical SOP): $F = \sum m(\text{rows where } F = 1)$.
- **Product of maxterms** (canonical POS): $F = \prod M(\text{rows where } F = 0)$.

The two lists are complements of each other. If $F(A,B,C) = \sum m(1, 2, 4, 7)$, then $F = \prod M(0, 3, 5, 6)$ and $F' = \sum m(0, 3, 5, 6)$.

### Universal gates

NAND alone can build anything: $A' = (AA)'$, $AB = ((AB)')'$ and $A + B = (A'B')'$. So can NOR. A two-level AND-OR circuit becomes an all-NAND circuit by replacing every gate with a NAND, because by De Morgan $((X)'(Y)')' = X + Y$. Likewise OR-AND becomes NOR-NOR.

## Karnaugh maps

### The method

A K-map lays out the truth table so that neighboring cells differ in exactly one variable. Rows and columns are labeled in **Gray code order** (00, 01, 11, 10), and the map wraps around: the left edge touches the right edge, the top touches the bottom.

1. Put a 1 in the cell of every minterm, an X in each don't care.
2. Circle groups of 1s that are rectangles of size 1, 2, 4, 8 or 16. Make each group **as large as possible**; X cells may be included when they help and ignored when they do not.
3. A group of size $2^k$ eliminates $k$ variables: keep only the variables that are constant across the group.
4. A largest-possible group is a **prime implicant**. If it is the only group covering some 1, it is **essential** and must be used. Take all essential prime implicants, then cover any remaining 1s with as few extra groups as possible.

<figure>
<svg viewBox="0 0 360 230" width="360" role="img" aria-label="Four-variable Karnaugh map with rows AB 00, 01, 11, 10 and columns CD 00, 01, 11, 10. Ones appear in the four corners and the four center cells. One loop covers the center four cells, labeled B D. Four small loops mark the corners, which form one wrap-around group labeled B prime D prime.">
  <g fill="none" stroke="currentColor" stroke-width="1">
    <rect x="100" y="50" width="240" height="160"/>
    <path d="M160 50 V210 M220 50 V210 M280 50 V210 M100 90 H340 M100 130 H340 M100 170 H340"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.8">
    <rect x="164" y="94" width="112" height="72" rx="14"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.8" stroke-dasharray="5 3">
    <path d="M100 56 H146 Q154 56 154 64 V84 M100 204 H146 Q154 204 154 196 V176 M340 56 H294 Q286 56 286 64 V84 M340 204 H294 Q286 204 286 196 V176"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="62" y="36">AB \ CD</text>
    <text x="130" y="42">00</text><text x="190" y="42">01</text><text x="250" y="42">11</text><text x="310" y="42">10</text>
    <text x="80" y="75">00</text><text x="80" y="115">01</text><text x="80" y="155">11</text><text x="80" y="195">10</text>
    <text x="130" y="75">1</text><text x="190" y="75">0</text><text x="250" y="75">0</text><text x="310" y="75">1</text>
    <text x="130" y="115">0</text><text x="190" y="115">1</text><text x="250" y="115">1</text><text x="310" y="115">0</text>
    <text x="130" y="155">0</text><text x="190" y="155">1</text><text x="250" y="155">1</text><text x="310" y="155">0</text>
    <text x="130" y="195">1</text><text x="190" y="195">0</text><text x="250" y="195">0</text><text x="310" y="195">1</text>
    <text x="220" y="226">center: B D     corners: B' D'</text>
  </g>
</svg>
<figcaption>F = Σm(0, 2, 5, 7, 8, 10, 13, 15). The four center cells share B = 1 and D = 1. The four corners are adjacent through the wrap-around and share B = 0 and D = 0. So F = BD + B'D', which is the XNOR of B and D.</figcaption>
</figure>

The corners are the group most often missed. They are one group of four, not four separate 1s.

**Worked example with don't cares.** $F(A,B,C,D) = \sum m(1, 3, 7, 11, 15) + d(0, 2, 5)$. The column $CD = 11$ is all ones (minterms 3, 7, 15, 11), giving $CD$. Minterm 1 remains. Two groups of four can cover it: $A'B'$ (cells 0 to 3, using the don't cares 0 and 2) or $A'D$ (cells 1, 3, 5, 7, using the don't care 5). Either gives a minimal answer: $F = CD + A'B'$ or $F = CD + A'D$. Don't cares are a free choice for each, not a fixed value.

**POS from a K-map.** Group the **0s** instead to get a minimal SOP for $F'$, then complement with De Morgan. For the corner example, the 0s group into $BD'$ and $B'D$, so $F' = BD' + B'D$ and $F = (B' + D)(B + D')$.

```python
from itertools import combinations


def minterms_of(func, n):
    """Rows (first variable = most significant bit) where func is true."""
    return [m for m in range(2 ** n) if func(*[(m >> (n - 1 - i)) & 1 for i in range(n)])]


def prime_implicants(ones, dont_cares, n):
    """Quine-McCluskey: the tabular version of drawing the largest K-map groups.
    Each implicant is a string over 0, 1, '-' where '-' means the variable is eliminated."""
    terms = {format(m, f"0{n}b") for m in set(ones) | set(dont_cares)}
    primes = set()
    while terms:
        merged, used = set(), set()
        for a, b in combinations(sorted(terms), 2):
            diff = [i for i in range(n) if a[i] != b[i]]
            if len(diff) == 1 and "-" not in (a[diff[0]], b[diff[0]]):
                merged.add(a[:diff[0]] + "-" + a[diff[0] + 1:])
                used |= {a, b}
        primes |= terms - used
        terms = merged
    return primes


def implicant_to_text(imp, names="ABCD"):
    return "".join(v + ("" if bit == "1" else "'") for v, bit in zip(names, imp) if bit != "-")


def test_kmaps():
    assert sorted(prime_implicants([0, 2, 5, 7, 8, 10, 13, 15], [], 4)) == ["-0-0", "-1-1"]
    assert {implicant_to_text(p) for p in prime_implicants([0, 2, 5, 7, 8, 10, 13, 15], [], 4)} == {"B'D'", "BD"}
    with_dc = prime_implicants([1, 3, 7, 11, 15], [0, 2, 5], 4)
    assert {implicant_to_text(p) for p in with_dc} == {"CD", "A'D", "A'B'"}
    # The algebra example: A'B'C + A'BC + AB'C equals A'C + B'C.
    lhs = minterms_of(lambda a, b, c: (not a and not b and c) or (not a and b and c) or (a and not b and c), 3)
    rhs = minterms_of(lambda a, b, c: (not a and c) or (not b and c), 3)
    assert lhs == rhs == [1, 3, 5]
    # Consensus theorem, checked on all 8 rows.
    assert minterms_of(lambda a, b, c: (a and b) or (not a and c) or (b and c), 3) == \
        minterms_of(lambda a, b, c: (a and b) or (not a and c), 3)
```

## Combinational building blocks

### Multiplexers and decoders

A $2^k$-to-1 **multiplexer** passes one of $2^k$ inputs to its output, chosen by $k$ select lines. Any function of $k + 1$ variables fits in a $2^k$-to-1 mux: use $k$ variables as selects, and feed each data input with 0, 1, the remaining variable or its complement.

**Worked example.** $F(A, B, C) = \sum m(1, 2, 6, 7)$ on a 4-to-1 mux with selects $A, B$. For $AB = 00$ the rows are $m_0, m_1$, and only $m_1$ ($C = 1$) is on, so $I_0 = C$. For $AB = 01$ only $m_2$ ($C = 0$): $I_1 = C'$. For $AB = 10$ neither: $I_2 = 0$. For $AB = 11$ both: $I_3 = 1$.

An $n$-to-$2^n$ **decoder** raises exactly one output, the minterm of its inputs. So any function is a decoder plus one OR gate over its minterms. An **encoder** does the reverse; a **priority encoder** reports the highest active input when several are on.

### Adders

A **half adder** gives $S = A \oplus B$ and $C = AB$. A **full adder** adds a carry in:

$$
S = A \oplus B \oplus C_{in}, \qquad C_{out} = AB + C_{in}(A \oplus B)
$$

A **ripple-carry adder** chains $n$ full adders, so the last sum waits for a carry to travel through all of them: delay grows as $n$. A **carry-lookahead adder** computes each carry directly from **generate** $G_i = A_iB_i$ (this bit makes a carry by itself) and **propagate** $P_i = A_i \oplus B_i$ (this bit passes an incoming carry on):

$$
C_{i+1} = G_i + P_i C_i
$$

Unrolled, $C_2 = G_1 + P_1G_0 + P_1P_0C_0$: two gate levels for any carry, at the cost of wider gates. Real designs use 4-bit lookahead blocks linked by a second level of lookahead.

**Subtraction** reuses the adder: $A - B = A + B' + 1$, so invert $B$ and set $C_0 = 1$. **Signed overflow** is $V = C_n \oplus C_{n-1}$: the carry into the sign bit differs from the carry out of it. The unsigned carry out $C_n$ is a different flag.

### The ALU

An ALU computes several operations in parallel and selects one result with a mux driven by a function code. A typical bit slice has an AND, an OR and a full adder whose $B$ input can be inverted; the arithmetic logic shift unit of the catalog adds a shifter. The ALU also produces **flags**: zero (all result bits 0, a NOR of the outputs), negative (the top bit), carry ($C_n$) and overflow ($V$). The MIPS ALU in [CS 2340](./cs-2340-computer-architecture) implements `slt` by subtracting and routing the sign bit of the difference (corrected by overflow) to bit 0.

```python
def full_adder(a, b, cin):
    s = a ^ b ^ cin
    cout = (a & b) | (cin & (a ^ b))
    return s, cout


def ripple_add(a_bits, b_bits, cin=0):
    """Bits are lists, least significant first. Returns (sum bits, carry out, overflow)."""
    out, carry, carries = [], cin, [cin]
    for a, b in zip(a_bits, b_bits):
        s, carry = full_adder(a, b, carry)
        out.append(s)
        carries.append(carry)
    return out, carries[-1], carries[-1] ^ carries[-2]


def lookahead_carries(a_bits, b_bits, c0=0):
    carries = [c0]
    for a, b in zip(a_bits, b_bits):
        g, p = a & b, a ^ b
        carries.append(g | (p & carries[-1]))       # C(i+1) = G(i) + P(i) C(i)
    return carries


def to_bits(value, n):
    return [(value >> i) & 1 for i in range(n)]


def from_bits(bits):
    return sum(bit << i for i, bit in enumerate(bits))


def test_adders():
    for a in range(16):
        for b in range(16):
            s, cout, _ = ripple_add(to_bits(a, 4), to_bits(b, 4))
            assert from_bits(s) + 16 * cout == a + b
            assert lookahead_carries(to_bits(a, 4), to_bits(b, 4))[-1] == cout
    _, c4, v = ripple_add(to_bits(0b0101, 4), to_bits(0b0100, 4))     # 5 + 4 in 4-bit signed
    assert (c4, v) == (0, 1)                                          # no carry out, but overflow
    s, _, v = ripple_add(to_bits(0b0110, 4), [1 - x for x in to_bits(0b0011, 4)], cin=1)
    assert from_bits(s) == 3 and v == 0                               # 6 - 3 by A + B' + 1
```

### Timing in combinational logic

Every gate has a **propagation delay** $t_{pd}$ (longest time from an input change until the output is stable) and a **contamination delay** $t_{cd}$ (shortest time until the output starts to change). The **critical path** is the slowest input-to-output path; it sets the circuit's $t_{pd}$. The **short path** sets its $t_{cd}$. When one input change travels down paths of different lengths, the output can **glitch** briefly before settling. In a K-map, a glitch can occur where two adjacent 1s are covered by different groups; adding the consensus term covers that boundary and removes the hazard.

## Sequential logic

### Latches and flip-flops

- An **SR latch** is two cross-coupled NOR gates. $S$ sets $Q$ to 1, $R$ resets it to 0, and $S = R = 1$ is not allowed.
- A **D latch** is transparent while the clock is high ($Q$ follows $D$) and holds while it is low.
- A **D flip-flop** is two D latches in series (master and slave) with opposite clocks, so it samples $D$ only at the **rising edge**. Between edges $Q$ cannot change. Its characteristic equation is $Q^+ = D$.
- **JK:** $Q^+ = JQ' + K'Q$ (00 hold, 01 reset, 10 set, 11 toggle). **T:** $Q^+ = T \oplus Q$.

When a design question gives you a JK or T flip-flop, use its **excitation table**, which says what input produces a desired transition:

| Transition $Q \to Q^+$ | D | T | J K |
|---|---|---|---|
| 0 to 0 | 0 | 0 | 0 X |
| 0 to 1 | 1 | 1 | 1 X |
| 1 to 0 | 0 | 1 | X 1 |
| 1 to 1 | 1 | 0 | X 0 |

A **register** is $n$ flip-flops on one clock. An **enabled** register reloads only when its enable is 1 (a mux in front of $D$ selects the old $Q$ otherwise). A **shift register** passes each bit to its neighbor on each clock; with a parallel load it converts between serial and parallel data. A **counter** is a register plus an incrementer: for a 2-bit up counter with D flip-flops, $D_0 = Q_0'$ and $D_1 = Q_1 \oplus Q_0$.

### Timing constraints

Each flip-flop needs $D$ stable for a **setup time** $t_{setup}$ before the clock edge and a **hold time** $t_{hold}$ after it. Its output changes $t_{pcq}$ after the edge at the latest ($t_{ccq}$ at the earliest). Between two flip-flops with combinational logic in between:

$$
T_c \ge t_{pcq} + t_{pd} + t_{setup} \qquad \text{(setup: the slow path must arrive in time)}
$$

$$
t_{ccq} + t_{cd} \ge t_{hold} \qquad \text{(hold: the fast path must not arrive too soon)}
$$

The setup constraint sets the maximum clock frequency $1/T_c$. The hold constraint does not involve the clock period at all, so a hold violation cannot be fixed by slowing the clock; you must add delay (buffers) to the short path.

**Worked example.** $t_{pcq} = 30$ ps, $t_{setup} = 20$ ps, and the critical path is five gates of 50 ps each. Then $T_c \ge 30 + 250 + 20 = 300$ ps, so $f_{max} = 1/300\text{ ps} \approx 3.33$ GHz. If $t_{ccq} = 20$ ps, $t_{hold} = 30$ ps and the shortest path is one gate with $t_{cd} = 15$ ps, then $20 + 15 = 35 \ge 30$, and hold is met.

**Clock skew** (the clock reaching flip-flops at different times) makes both constraints worse: add the skew to the right side of each.

## Finite state machine design

### The recipe

A synchronous FSM is a state register, next-state logic and output logic. In a **Moore** machine outputs depend only on the state; in a **Mealy** machine they depend on the state and the current input. Mealy machines often need fewer states and respond one cycle earlier; Moore outputs are glitch-free because they change only at clock edges.

1. Draw the state transition diagram from the word problem.
2. Write the state transition table (current state, input, next state, output).
3. Choose a **state encoding**: binary (fewest flip-flops, $\lceil \log_2 n \rceil$), one-hot (one flip-flop per state, simple logic) or Gray code.
4. Write the encoded table and derive next-state and output equations, usually with K-maps.
5. Draw the circuit: flip-flops plus the logic.

### Worked example: a 101 detector

Design a Moore machine that outputs 1 when the last three input bits were 1, 0, 1 (overlapping allowed, so 10101 produces two detections).

<figure>
<svg viewBox="0 0 360 240" width="360" role="img" aria-label="Moore state diagram of a 101 detector with four states. S0 output 0 loops on 0 and goes to S1 on 1. S1 output 0 loops on 1 and goes to S2 on 0. S2 output 0 goes to S0 on 0 and S3 on 1. S3 output 1 goes to S1 on 1 and S2 on 0.">
  <defs><marker id="fsm-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.4">
    <circle cx="50" cy="70" r="24"/><circle cx="180" cy="70" r="24"/><circle cx="180" cy="190" r="24"/><circle cx="310" cy="190" r="24"/><circle cx="310" cy="190" r="19"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.2" marker-end="url(#fsm-arr)">
    <path d="M74 70 L154 70"/>
    <path d="M40 48 C25 10 75 10 60 47"/>
    <path d="M170 48 C155 10 205 10 190 47"/>
    <path d="M180 94 L180 164"/>
    <path d="M163 173 L68 88"/>
    <path d="M202 180 Q245 158 287 180"/>
    <path d="M288 201 Q245 224 203 201"/>
    <path d="M293 172 L198 88"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="50" y="75">S0/0</text><text x="180" y="75">S1/0</text><text x="180" y="195">S2/0</text><text x="310" y="195">S3/1</text>
    <text x="114" y="62">1</text><text x="50" y="16">0</text><text x="180" y="16">1</text><text x="191" y="134">0</text>
    <text x="108" y="140">0</text><text x="245" y="160">1</text><text x="245" y="232">0</text><text x="255" y="120">1</text>
  </g>
</svg>
<figcaption>The 101 detector as a Moore machine. Each state records how much of the pattern has been seen: S1 "ends in 1", S2 "ends in 10", S3 "ends in 101" (output 1). From S3, a 0 leaves "10" (S2), and a 1 leaves "1" (S1), which is what makes overlapping detections work.</figcaption>
</figure>

With binary encoding S0 = 00, S1 = 01, S2 = 10, S3 = 11 (bits $Q_1 Q_0$) and input $x$:

| State $Q_1Q_0$ | $x = 0$ | $x = 1$ | Output $Y$ |
|---|---|---|---|
| 00 | 00 | 01 | 0 |
| 01 | 10 | 01 | 0 |
| 10 | 00 | 11 | 0 |
| 11 | 10 | 01 | 1 |

Reading the next-state bits off the table: $Q_0^+ = x$ (every 1 input leads to a state ending in 1), $Q_1^+ = Q_0 x' + Q_1 Q_0' x$, and $Y = Q_1 Q_0$. Three D flip-flop inputs are just these equations. The Mealy version needs only three states, because the output 1 can be produced on the transition from "seen 10" on input 1.

```python
def moore_101(bits):
    """Gate-level next-state equations from the table above. Returns the output after each clock."""
    q1 = q0 = 0
    outputs = []
    for x in bits:
        q1, q0 = (q0 & (1 - x)) | (q1 & (1 - q0) & x), x
        outputs.append(q1 & q0)
    return outputs


def mealy_101(bits):
    """Three states: 0 = nothing, 1 = ends in 1, 2 = ends in 10. Output on the transition."""
    nxt = {(0, 0): 0, (0, 1): 1, (1, 0): 2, (1, 1): 1, (2, 0): 0, (2, 1): 1}
    state, outputs = 0, []
    for x in bits:
        outputs.append(1 if (state, x) == (2, 1) else 0)
        state = nxt[(state, x)]
    return outputs


def reference_101(bits):
    return [1 if bits[max(0, i - 2):i + 1] == [1, 0, 1] else 0 for i in range(len(bits))]


def test_fsm():
    sample = [1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1]
    assert moore_101(sample) == mealy_101(sample) == reference_101(sample)
    assert sum(moore_101([1, 0, 1, 0, 1])) == 2                     # overlapping detections
    for n in range(1, 9):                                         # every input string up to length 8
        for word in range(2 ** n):
            bits = [(word >> i) & 1 for i in range(n)]
            assert moore_101(bits) == reference_101(bits)
```

(In hardware the Moore output appears one clock after the last input bit, because it waits for the state to change; the simulation reports it in the same step for easy comparison.)

## Memory and register transfer

A $2^k \times m$ memory has $k$ address lines and $m$ data lines. Inside, a decoder selects one **word line** and the cells on it drive the **bit lines**. RAM is static (SRAM, a latch per bit, fast, used for caches and register files) or dynamic (DRAM, a capacitor per bit, dense, needs refresh). ROM is read-only and can implement any truth table: the address is the input and the stored word is the output.

**Building a big memory from small chips.** To make $64\text{K} \times 16$ from $16\text{K} \times 8$ chips: two chips side by side give 16-bit words, and four such rows give 64K words, so 8 chips. The address has 16 bits: the low 14 go to every chip, and the top 2 drive a 2-to-4 decoder whose outputs enable one row.

**Register transfer notation** describes what a datapath does each clock: $R1 \leftarrow R1 + R2$ means "on this edge, load R1 with the sum". A conditional transfer is written $T_1 K: R2 \leftarrow R1$ (if control signal $T_1$ and condition $K$). Each transfer becomes hardware: a bus or mux to route the sources, a functional unit, and the load enable of the destination register. The control unit is an FSM whose outputs are those enables and select lines. In a single-cycle MIPS or RISC-V processor the control unit is purely combinational (a decoder of the opcode); in a multicycle design it is a real FSM that steps through fetch, decode, execute, memory and write-back states. The control signal table for MIPS is in the [CS 2340 review](./cs-2340-computer-architecture).

**I/O.** Processors reach devices through **memory-mapped I/O**: an address decoder recognizes device addresses and enables the device's registers instead of RAM. The processor learns about events by **polling** or by **interrupts**, and bulk transfers use **DMA**.

## Hardware description languages

Labs describe hardware in Verilog or SystemVerilog (or VHDL). The key idea: this code describes wires and flip-flops, not steps that run in order. Continuous `assign` statements and `always_comb` blocks are combinational logic; an `always_ff @(posedge clk)` block is a bank of flip-flops.

```verilog
module mux2 (input logic [3:0] d0, d1, input logic s, output logic [3:0] y);
  assign y = s ? d1 : d0;                // combinational
endmodule

module counter (input logic clk, reset, output logic [3:0] q);
  always_ff @(posedge clk)
    if (reset) q <= 4'b0;                // synchronous reset
    else       q <= q + 1;               // nonblocking: all flip-flops update together
endmodule
```

Use nonblocking assignment (`<=`) inside `always_ff` and blocking assignment (`=`) inside `always_comb`. Mixing them up is the most common simulation-versus-hardware mismatch.

## Common exam mistakes

- **Ordering K-map rows 00, 01, 10, 11.** The order must be Gray code (00, 01, 11, 10) or the adjacencies are wrong.
- **Missing the wrap-around groups**, especially the four corners of a 4-variable map.
- **Making groups that are not powers of two** or not rectangles. A group of 6 is two groups.
- **Treating don't cares as 1s you must cover.** They are optional; include them only to enlarge a group.
- **Numbering minterms with the wrong variable as the high bit.** The first variable listed is the most significant.
- **Applying De Morgan without complementing every literal**, or forgetting to swap AND and OR.
- **Using the unsigned carry out as the signed overflow flag.** Overflow is $C_n \oplus C_{n-1}$.
- **Thinking a slower clock fixes a hold violation.** Hold time does not depend on the clock period.
- **Confusing latches and flip-flops.** A latch is level-sensitive (transparent while enabled); a flip-flop samples only on an edge.
- **Forgetting overlap in sequence detectors.** After a detection, the machine must go to the state that matches the longest suffix already seen, not back to the start.
- **Using blocking assignments for flip-flops in Verilog**, which can simulate as a chain that hardware does not build.

## Explain it simply

Every digital circuit is made of switches that answer yes-or-no questions. Combine a few, and you can answer any yes-or-no question about a handful of inputs; the craft is answering it with as few switches as possible, which is what Karnaugh maps are for. Add a way to remember one bit, a flip-flop, and the circuit can remember what happened before, so it can follow a recipe step by step: that is a state machine. A clock is the drumbeat that tells every memory bit when to update, and it can only beat as fast as the slowest chain of switches can settle. A computer is many of these pieces: registers to remember numbers, an adder and friends to compute, memory to store, and a state machine in charge that decides what moves where on each beat.

**Analogy.** A flip-flop is a camera that takes a picture only when the shutter clicks: whatever is in front of it changes all it likes, but the photo stays the same until the next click. Setup and hold time say the subject must stand still for a moment just before and just after the click.

## Practice questions

A practice exam in the style of a CS 4341 exam. Work each on paper before opening the answers.

1. Simplify $F = AB + A'C + BC + AB'C$ algebraically, naming the identities you use.
2. Find the complement of $F = A + B'C$ in simplest form.
3. $F(A, B, C) = \sum m(1, 2, 4, 7)$. Write $F$ as a product of maxterms, and name the function.
4. Minimize $F(A, B, C, D) = \sum m(0, 1, 2, 5, 8, 9, 10)$ as a sum of products. Which prime implicants are essential?
5. Minimize $F(A, B, C, D) = \sum m(1, 3, 7, 11, 15) + d(0, 2, 5)$. Is the answer unique?
6. Find a minimal product of sums for $F = \sum m(0, 2, 5, 7, 8, 10, 13, 15)$.
7. Implement $F(A, B, C) = \sum m(1, 2, 6, 7)$ with one 4-to-1 multiplexer, using $A$ and $B$ as select lines.
8. Implement a full adder with one 3-to-8 decoder and two OR gates.
9. Draw $F = AB + CD$ using only NAND gates. How many 2-input NAND gates are needed?
10. Write $C_3$ of a carry-lookahead adder in terms of $G_i$, $P_i$ and $C_0$, and explain why it is faster than ripple carry.
11. In 4-bit two's complement, compute $0101 + 0100$ and $1100 + 1011$. Give the result bits, $C_4$ and the overflow flag for each.
12. A flip-flop has $t_{pcq} = 40$ ps, $t_{setup} = 25$ ps, $t_{ccq} = 25$ ps and $t_{hold} = 50$ ps. The logic between two flip-flops has $t_{pd} = 335$ ps and $t_{cd} = 20$ ps. What is the maximum clock frequency? Is there a hold violation, and how would you fix it?
13. What is the difference between a D latch and a D flip-flop? Give a situation where using a latch instead would break a design.
14. Design a 2-bit counter that counts 00, 01, 10, 11 and repeats, using T flip-flops. Give $T_1$ and $T_0$.
15. A JK flip-flop with $Q = 0$ receives the inputs $JK = 10, 11, 11, 00, 01$ on five successive clock edges. Give $Q$ after each.
16. Design a Mealy machine that outputs 1 whenever the input has had two consecutive equal bits (the current bit equals the previous one). Give the state table and the minimum number of states.
17. For the Moore 101 detector on this page, derive $Q_1^+$ from the encoded table with a K-map.
18. How many $16\text{K} \times 8$ RAM chips are needed for a $64\text{K} \times 16$ memory? How many address lines in total, and what size decoder?
19. A 4-bit right-shift register starts at 0000. The serial input enters at the leftmost bit and supplies 1, 1, 0, 1 on four clock edges. What does the register hold after each edge?
20. Explain why the single-cycle processor's clock period is set by the load instruction, and what a multicycle control unit changes.

::: details Answers
1. Consensus removes $BC$ (it is the consensus of $AB$ and $A'C$): $F = AB + A'C + AB'C$. Then $AB + AB'C = A(B + B'C) = A(B + C)$ by simplification, so $F = AB + AC + A'C = AB + C(A + A') = AB + C$.
2. $F' = (A + B'C)' = A'(B'C)' = A'(B + C') = A'B + A'C'$.
3. $F = \prod M(0, 3, 5, 6)$. The 1s are the rows with an odd number of 1s, so $F = A \oplus B \oplus C$, the three-input XOR (odd parity), which has no simpler two-level form.
4. $F = B'C' + B'D' + A'C'D$. The prime implicants are $B'C'$ (0, 1, 8, 9), $B'D'$ (0, 2, 8, 10) and $A'C'D$ (1, 5). All three are essential: $B'C'$ is the only cover of 9, $B'D'$ of 2 and 10, and $A'C'D$ of 5.
5. $F = CD + A'B'$ or $F = CD + A'D$; both have two terms and four literals, so the minimum is not unique. $CD$ is essential (only it covers 11 and 15); minterm 1 can be covered by either group of four.
6. The 0s are minterms 1, 3, 4, 6, 9, 11, 12, 14. They group into $B'D$ (1, 3, 9, 11) and $BD'$ (4, 6, 12, 14), so $F' = B'D + BD'$ and $F = (B + D')(B' + D)$.
7. $I_0 = C$ (from $m_1$), $I_1 = C'$ (from $m_2$), $I_2 = 0$, $I_3 = 1$.
8. Feed $A, B, C_{in}$ to the decoder. $S = \sum m(1, 2, 4, 7)$ is an OR of outputs 1, 2, 4 and 7. $C_{out} = \sum m(3, 5, 6, 7)$ is an OR of outputs 3, 5, 6 and 7.
9. $F = ((AB)'(CD)')'$: two NANDs make $(AB)'$ and $(CD)'$, and a third NANDs them. Three gates, by double complementing the AND-OR form.
10. $C_3 = G_2 + P_2G_1 + P_2P_1G_0 + P_2P_1P_0C_0$. Every carry is a two-level AND-OR of signals available right after one gate delay, so the delay does not grow with the bit position, while a ripple adder's carry passes through one full adder per bit.
11. $0101 + 0100 = 1001$ with $C_4 = 0$; the carry into the sign bit is 1, so $V = 0 \oplus 1 = 1$: $5 + 4 = 9$ overflows (the result reads as $-7$). $1100 + 1011 = 1\,0111$, so the result is $0111$ with $C_4 = 1$; the carry into the sign bit is 0, so $V = 1$: $-4 + (-5) = -9$ overflows (the result reads as $+7$).
12. $T_c \ge 40 + 335 + 25 = 400$ ps, so $f_{max} = 2.5$ GHz. Hold: $t_{ccq} + t_{cd} = 25 + 20 = 45 < 50$, a violation of 5 ps. Fix it by adding delay (a buffer) to the short path; changing the clock does not help.
13. A latch passes $D$ through for the whole time the clock is high; a flip-flop captures $D$ only at the edge. In a loop such as a counter ($Q \to$ incrementer $\to D$), a transparent latch lets the new value race around the loop several times while the clock is high, so the count is unpredictable. The flip-flop updates exactly once per edge.
14. Bit 0 toggles every clock: $T_0 = 1$. Bit 1 toggles when bit 0 is 1: $T_1 = Q_0$.
15. $JK = 10$ sets: 1. $11$ toggles: 0. $11$ toggles: 1. $00$ holds: 1. $01$ resets: 0. So $Q$ = 1, 0, 1, 1, 0.
16. States: A (no previous bit yet), B (previous bit 0), C (previous bit 1). From A: input 0 goes to B, 1 to C, output 0. From B: input 0 outputs 1 and stays in B; input 1 outputs 0 and goes to C. From C: input 1 outputs 1 and stays in C; input 0 outputs 0 and goes to B. Three states. (If the start can be treated as "previous bit 0", two states suffice, but that would output 1 on a leading 0, which the specification does not ask for.)
17. $Q_1^+$ is 1 for $(Q_1 Q_0 x) = 010$, $101$ and $110$. In a K-map with rows $Q_1$ and columns $Q_0x$: cells 010 and 110 are adjacent and group to $Q_0x'$; cell 101 alone gives $Q_1Q_0'x$. So $Q_1^+ = Q_0x' + Q_1Q_0'x$.
18. Two chips per 16-bit word times four banks of 16K words: 8 chips. $64\text{K} = 2^{16}$, so 16 address lines: 14 go to every chip and 2 go to a 2-to-4 decoder that enables one bank.
19. 1000, 1100, 0110, 1011. Each edge shifts every bit one place right and loads the new bit at the left.
20. All instructions share one clock period, and it must fit the slowest path: `lw` uses instruction memory, register read, the ALU, data memory and register write in sequence. A multicycle design splits execution into short steps of one clock each, so a faster clock serves every step and simple instructions take fewer steps; its control unit becomes an FSM instead of a combinational decoder.
:::

```python
def jk_next(q, j, k):
    return (j & (1 - q)) | ((1 - k) & q)


def test_practice_answers():
    # Q1: AB + A'C + BC + AB'C equals AB + C.
    f = lambda a, b, c: (a and b) or (not a and c) or (b and c) or (a and not b and c)
    assert minterms_of(f, 3) == minterms_of(lambda a, b, c: (a and b) or c, 3)
    # Q3: the 3-input XOR.
    assert minterms_of(lambda a, b, c: a ^ b ^ c, 3) == [1, 2, 4, 7]
    # Q4 and Q6.
    q4 = minterms_of(lambda a, b, c, d: (not b and not c) or (not b and not d) or (not a and not c and d), 4)
    assert q4 == [0, 1, 2, 5, 8, 9, 10]
    q6 = minterms_of(lambda a, b, c, d: (b or not d) and (not b or d), 4)
    assert q6 == [0, 2, 5, 7, 8, 10, 13, 15]
    # Q7: the multiplexer realization.
    mux = lambda a, b, c: [c, 1 - c, 0, 1][2 * a + b]
    assert minterms_of(mux, 3) == [1, 2, 6, 7]
    # Q11: overflow flags.
    assert ripple_add(to_bits(0b0101, 4), to_bits(0b0100, 4))[1:] == (0, 1)
    s, c4, v = ripple_add(to_bits(0b1100, 4), to_bits(0b1011, 4))
    assert (from_bits(s), c4, v) == (0b0111, 1, 1)
    # Q12: timing.
    assert 40 + 335 + 25 == 400 and 25 + 20 < 50
    # Q15: JK sequence.
    q, seen = 0, []
    for j, k in [(1, 0), (1, 1), (1, 1), (0, 0), (0, 1)]:
        q = jk_next(q, j, k)
        seen.append(q)
    assert seen == [1, 0, 1, 1, 0]
    # Q19: right shift register.
    reg, states = [0, 0, 0, 0], []
    for bit in [1, 1, 0, 1]:
        reg = [bit] + reg[:-1]
        states.append("".join(map(str, reg)))
    assert states == ["1000", "1100", "0110", "1011"]
```

## Further reading

- [Digital Design and Computer Architecture companion site](https://pages.hmc.edu/harris/ddca/) by David Harris and Sarah Harris. Free slides, lab materials and HDL examples for the course textbook (the book itself is not free).
- [All About Circuits: Digital textbook, volume IV](https://www.allaboutcircuits.com/textbook/digital/) by Tony Kuphaldt (Design Science License). Free chapters on Boolean algebra, Karnaugh maps, latches, flip-flops and counters.
- [MIT OpenCourseWare 6.004 Computation Structures](https://ocw.mit.edu/courses/6-004-computation-structures-spring-2017/) (CC BY-NC-SA). Free lectures from CMOS gates through sequential logic, FSMs and a full processor.
- [Digital Circuits](https://en.wikibooks.org/wiki/Digital_Circuits) on Wikibooks (CC BY-SA). Free reference on combinational and sequential building blocks.
- [HDLBits](https://hdlbits.01xz.net/) by Henry Wong. Free in-browser Verilog exercises with automatic checking, from gates to FSMs.
- [UT Dallas undergraduate catalog: CS 4341](https://catalog.utdallas.edu/2025/undergraduate/courses/cs4341). The official course description.
