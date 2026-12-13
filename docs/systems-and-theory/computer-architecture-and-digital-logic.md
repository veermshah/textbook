---
title: "Computer architecture and digital logic"
description: "From bits and gates to a pipelined processor: two's complement, Boolean logic, adders, flip-flops, MIPS, the datapath, hazards and caches."
---

# Computer architecture and digital logic

**Computer architecture** is how a processor is organized to run instructions, and **digital logic** is the layer below it: gates and circuits built from bits. This chapter builds up from binary numbers and Boolean logic to a pipelined processor with caches.

## Where this fits

Every program you write ends up as electrical signals in a processor. This chapter follows the path upward, one layer of abstraction at a time:

1. **Bits** represent numbers.
2. **Gates** compute functions of bits.
3. Gates are wired into **adders, multiplexers and memory elements**.
4. Those are assembled into a **datapath** that executes machine instructions.
5. **Pipelining** and **caches** make it fast.

It maps to two undergraduate courses at UT Dallas: CS 2340 Computer Architecture (number systems, MIPS assembly, performance, datapath, pipelining, memory hierarchy) and CS 4341 Digital Logic and Computer Design (Boolean algebra, combinational and sequential circuits, register transfer).

Why keep this knowledge: it explains things that higher layers only assert. Why integer overflow wraps around. Why `0.1 + 0.2 != 0.3`. Why iterating over an array row by row is faster than column by column, which is the reason behind many entries in [What common operations cost](../python/operation-costs). Why a mispredicted branch is expensive. The [operating systems](./operating-systems) chapter builds directly on it.

## Bits and number representation

### Unsigned integers and hexadecimal

An $n$-bit pattern $b_{n-1} \dots b_1 b_0$ read as an **unsigned** integer has value $\sum_i b_i 2^i$, and covers 0 to $2^n - 1$. **Hexadecimal** is shorthand: each hex digit stands for 4 bits, so `0x2F` is `0010 1111`, which is $2 \times 16 + 15 = 47$.

### Two's complement

**Intuition.** Hardware would like to subtract using the same circuit it uses to add. Two's complement is the representation of negative numbers that makes this work: $a - b$ is computed as $a + (-b)$ with ordinary binary addition, ignoring the carry out of the top bit.

**Mechanism.** The top bit is given a *negative* weight:

$$
\text{value} = -b_{n-1} 2^{n-1} + \sum_{i=0}^{n-2} b_i 2^i
$$

The range is $-2^{n-1}$ to $2^{n-1} - 1$ (for 8 bits, $-128$ to $127$). To negate a number, **flip every bit and add 1**. Why that works: $x$ plus its bitwise complement is all ones, which is $-1$ in two's complement, so $\bar{x} = -1 - x$ and therefore $\bar{x} + 1 = -x$.

Example in 8 bits: $5$ is `0000 0101`. Flip: `1111 1010`. Add 1: `1111 1011`, which is $-5$. Check with the formula: $-128 + 64 + 32 + 16 + 8 + 2 + 1 = -5$.

**Overflow** happens when the true result does not fit. For signed addition it occurs exactly when two numbers of the same sign produce a result of the opposite sign: in 8 bits, $127 + 1$ wraps to $-128$. When a value is widened to more bits, **sign extension** copies the top bit into the new positions, which preserves the value.

```python
def to_twos_complement(value, bits):
    """Bit pattern (as a non-negative int) that represents `value` in `bits` bits."""
    assert -(1 << (bits - 1)) <= value < (1 << (bits - 1)), "does not fit"
    return value & ((1 << bits) - 1)


def from_twos_complement(pattern, bits):
    sign_bit = 1 << (bits - 1)
    return (pattern & (sign_bit - 1)) - (pattern & sign_bit)     # top bit has negative weight


def test_twos_complement():
    assert format(to_twos_complement(-5, 8), "08b") == "11111011"
    assert from_twos_complement(0b11111011, 8) == -5
    assert from_twos_complement(0b10000000, 8) == -128
    # Negation is "flip the bits and add one".
    flipped_plus_one = ((~0b00000101) + 1) & 0xFF
    assert flipped_plus_one == to_twos_complement(-5, 8)
    # Subtraction is addition: 7 - 5 computed as 7 + (-5), dropping the carry out.
    assert (7 + to_twos_complement(-5, 8)) & 0xFF == 2
    # Overflow: 127 + 1 wraps to -128 in 8 bits.
    assert from_twos_complement((127 + 1) & 0xFF, 8) == -128
```

### Floating point

Real numbers are stored in binary scientific notation, following the IEEE 754 standard. A 32-bit float has 1 sign bit, 8 exponent bits and 23 fraction bits; a 64-bit double has 1, 11 and 52:

$$
\text{value} = (-1)^{s} \times 1.f \times 2^{\,e - \text{bias}}
$$

The bias (127 for floats, 1023 for doubles) lets the exponent field be stored as an unsigned number. Three consequences matter in practice:

- Most decimal fractions, including 0.1, have no exact binary form, just as $1/3$ has no exact decimal form. That is why `0.1 + 0.2 == 0.3` is false.
- Precision is relative: a double carries about 15 to 16 significant decimal digits, wherever the decimal point is.
- Special patterns encode $\pm\infty$ and NaN ("not a number"), and NaN is not equal to anything, including itself.

The Python-level consequences are in [Numbers, truthiness and equality](../python/numbers-and-truthiness).

## Gates and combinational logic

A **logic gate** computes a Boolean function of one or two bits: AND, OR, NOT, XOR, and the inverted forms NAND and NOR. NAND alone is enough to build every other gate, which is why it is called universal.

Boolean algebra lets you simplify circuits before building them. The most used identities are **De Morgan's laws**:

$$
\overline{A \cdot B} = \bar{A} + \bar{B}, \qquad \overline{A + B} = \bar{A} \cdot \bar{B}
$$

Any Boolean function can be written directly from its truth table as a **sum of products**: one AND term for each row where the output is 1, all ORed together. That form is correct but rarely minimal. A **Karnaugh map** arranges the truth table so that adjacent cells differ in one variable; grouping adjacent 1s in blocks of 1, 2, 4 or 8 removes the variables that change inside a group.

A circuit whose outputs depend only on its current inputs is **combinational**. Three combinational building blocks carry most of a processor:

- **Multiplexer (mux).** Selects one of several inputs according to a select signal. It is the hardware `if`.
- **Decoder.** Turns an $n$-bit number into $2^n$ one-hot lines; used to pick a register or a memory row.
- **Adder.** See below.

### Building an adder

Adding two bits $a$ and $b$ with a carry-in $c$ produces a sum bit and a carry-out. This is a **full adder**:

$$
\text{sum} = a \oplus b \oplus c, \qquad \text{carry} = ab + c(a \oplus b)
$$

The sum is 1 when an odd number of inputs are 1. The carry is 1 when at least two are. Chain $n$ full adders, each carry-out feeding the next carry-in, and you have an $n$-bit **ripple-carry adder**. It is simple but slow, because the last carry must wait for all the earlier ones; faster designs (carry-lookahead) compute carries in parallel.

```python
def full_adder(a, b, carry_in):
    partial = a ^ b
    return partial ^ carry_in, (a & b) | (carry_in & partial)       # (sum, carry_out)


def ripple_carry_add(x, y, bits=8):
    """Add two unsigned ints one bit at a time, exactly as the hardware does."""
    carry, result = 0, 0
    for i in range(bits):
        s, carry = full_adder((x >> i) & 1, (y >> i) & 1, carry)
        result |= s << i
    return result, carry


def test_adder():
    assert [full_adder(a, b, c) for a, b, c in [(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)]] == \
        [(0, 0), (1, 0), (0, 1), (1, 1)]
    for x in range(0, 256, 7):
        for y in range(0, 256, 11):
            total, carry_out = ripple_carry_add(x, y)
            assert total == (x + y) % 256 and carry_out == (x + y) // 256
```

An **arithmetic logic unit (ALU)** is an adder plus a few gates and a mux that selects among add, subtract, AND, OR and comparison. Subtraction reuses the adder: invert $b$ and set the carry-in to 1, which is "flip the bits and add one".

## Sequential logic: circuits with memory

A combinational circuit forgets everything the moment its inputs change. To compute in steps, a machine needs **state**.

- A **latch** is a pair of cross-coupled gates that holds one bit.
- A **D flip-flop** captures its input $D$ at the rising edge of a **clock** signal and holds it until the next edge. Between edges its output cannot change. This is what makes a design **synchronous**: all state updates at the same instant, and the combinational logic between flip-flops has one clock period to settle.
- A **register** is a row of flip-flops sharing a clock. Memory is a large array of storage cells plus a decoder.

The **clock period** must be at least as long as the slowest combinational path between two registers (the **critical path**). That path sets the maximum clock frequency.

### Finite state machines

Sequential circuits are designed as **finite state machines**: a state register, combinational logic that computes the next state from the current state and inputs, and logic that computes the outputs. In a **Moore** machine the outputs depend only on the state; in a **Mealy** machine they depend on the state and the current inputs. The control unit of a processor is an FSM. The theory of what such machines can and cannot recognize is in [Automata and computability](./automata-theory).

## The instruction set: MIPS

The **instruction set architecture (ISA)** is the contract between hardware and software: the instructions, registers and memory model that a compiler can rely on. MIPS is a **RISC** (reduced instruction set) design used for teaching because it is small and regular:

- 32 registers of 32 bits. Arithmetic works only on registers.
- Memory is reached only through **load** and **store** instructions.
- Every instruction is exactly 32 bits, in one of three formats.

| Format | Fields | Used for |
|---|---|---|
| R | opcode, rs, rt, rd, shamt, funct | Register arithmetic: `add $t0, $t1, $t2` |
| I | opcode, rs, rt, 16-bit immediate | Constants, loads, stores, branches: `addi`, `lw`, `sw`, `beq` |
| J | opcode, 26-bit address | Jumps: `j`, `jal` |

A C statement and its translation, with `a` in `$s0` and the base address of array `arr` in `$s1`:

```c
a = arr[3] + 10;
```

```asm
lw   $t0, 12($s1)      # t0 = memory[s1 + 12]; element 3 is 12 bytes in (4 bytes per int)
addi $s0, $t0, 10      # a = t0 + 10
```

A loop is a compare-and-branch back to a label. A function call uses `jal` (jump and link), which saves the return address in `$ra`; the callee returns with `jr $ra`. By convention arguments go in `$a0` to `$a3`, results in `$v0`, and a function that needs more registers saves the old values on the **stack**, a region of memory that grows downward and is tracked by `$sp`. That stack of saved return addresses and locals is the call stack from [Recursion and the call stack](../dsa/recursion).

## Performance

The time a program takes is the product of three factors:

$$
\text{CPU time} = \text{instruction count} \times \text{CPI} \times \text{clock period}
$$

**CPI** is the average number of clock cycles per instruction. The three factors trade off against each other: a richer instruction set lowers the instruction count but tends to raise CPI or the clock period. That is why clock frequency alone says little about speed.

**Amdahl's law** limits what any single improvement can buy. If a fraction $p$ of the run time is sped up by a factor $s$:

$$
\text{speedup} = \frac{1}{(1 - p) + p/s}
$$

Making 80% of a program 10 times faster gives $1 / (0.2 + 0.08) \approx 3.6$, not 10. Even an infinite speedup of that 80% gives at most 5. The part you did not improve becomes the bottleneck.

## The datapath and pipelining

### One instruction at a time

Executing a MIPS instruction takes up to five steps:

1. **IF (fetch):** read the instruction at the address in the program counter (PC); add 4 to the PC.
2. **ID (decode):** work out what the instruction is and read its source registers.
3. **EX (execute):** the ALU computes a result, a memory address, or a branch comparison.
4. **MEM (memory):** loads read data memory; stores write it.
5. **WB (write back):** write the result into the destination register.

A **single-cycle** datapath does all five in one long clock cycle. Its clock must be slow enough for the slowest instruction (a load, which uses all five steps), so every instruction pays for the worst case.

### Pipelining

**Intuition.** Doing laundry one load at a time means the washer sits idle while the dryer runs. Start the next load in the washer as soon as the first moves to the dryer and you finish loads at the rate of the slowest single machine, without making any one load faster.

**Mechanism.** Put a register between each pair of stages. Now five instructions are in progress at once, one per stage, and the clock period only has to cover one stage. In the ideal case throughput rises by a factor equal to the number of stages. The time for one instruction to pass through (its latency) does not improve.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 560 170" width="560" role="img" aria-label="Pipeline diagram: three instructions overlapping across five stages over seven clock cycles">
  <g fill="none" stroke="currentColor" stroke-width="1.2">
    <g><rect x="90" y="30" width="60" height="28"/><rect x="150" y="30" width="60" height="28"/><rect x="210" y="30" width="60" height="28"/><rect x="270" y="30" width="60" height="28"/><rect x="330" y="30" width="60" height="28"/></g>
    <g><rect x="150" y="70" width="60" height="28"/><rect x="210" y="70" width="60" height="28"/><rect x="270" y="70" width="60" height="28"/><rect x="330" y="70" width="60" height="28"/><rect x="390" y="70" width="60" height="28"/></g>
    <g><rect x="210" y="110" width="60" height="28"/><rect x="270" y="110" width="60" height="28"/><rect x="330" y="110" width="60" height="28"/><rect x="390" y="110" width="60" height="28"/><rect x="450" y="110" width="60" height="28"/></g>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle">
    <text x="120" y="49">IF</text><text x="180" y="49">ID</text><text x="240" y="49">EX</text><text x="300" y="49">MEM</text><text x="360" y="49">WB</text>
    <text x="180" y="89">IF</text><text x="240" y="89">ID</text><text x="300" y="89">EX</text><text x="360" y="89">MEM</text><text x="420" y="89">WB</text>
    <text x="240" y="129">IF</text><text x="300" y="129">ID</text><text x="360" y="129">EX</text><text x="420" y="129">MEM</text><text x="480" y="129">WB</text>
    <text x="45" y="49">instr 1</text><text x="45" y="89">instr 2</text><text x="45" y="129">instr 3</text>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="120" y="18">cycle 1</text><text x="180" y="18">2</text><text x="240" y="18">3</text><text x="300" y="18">4</text><text x="360" y="18">5</text><text x="420" y="18">6</text><text x="480" y="18">7</text>
    <text x="300" y="160">In cycle 3, three instructions are in three different stages.</text>
  </g>
</svg>
</div>
<figcaption>A five-stage pipeline. Each instruction still takes five cycles, but one finishes every cycle.</figcaption>
</figure>

### Hazards

Overlap creates situations where the next instruction cannot proceed correctly. These are **hazards**.

**Data hazards.** An instruction needs a value that an earlier instruction has computed but not yet written back.

```asm
add $t0, $t1, $t2      # t0 is written in WB (cycle 5)
sub $t3, $t0, $t4      # needs t0 in EX (cycle 4)
```

The fix is **forwarding** (bypassing): the result already exists at the output of the ALU at the end of cycle 3, so extra wires and muxes route it straight to the ALU input for the next instruction. One case cannot be forwarded in time. A **load** does not have its value until the end of MEM, so an instruction that uses a loaded value immediately must wait one cycle. The pipeline inserts a **stall** (a bubble). This is the load-use hazard.

**Control hazards.** After a branch is fetched, the processor does not know which instruction comes next until the branch is resolved a few stages later. Instead of waiting, it **predicts** the outcome and keeps fetching. If the prediction was wrong, the wrongly fetched instructions are **flushed** and the correct ones fetched, costing a few cycles. Modern branch predictors are right well over 90% of the time by remembering what each branch did before. This is why code with unpredictable branches can run slower than code that does more work with predictable ones.

## Caches and the memory hierarchy

What caches do to multithreaded code is covered in [False sharing and cache coherence](../concurrency-networking/locks-races-deadlocks#false-sharing-and-cache-coherence).

### Intuition

Processors are fast and main memory is slow: a memory access costs on the order of a hundred times a register operation. Fast memory is expensive and therefore small. The way out is that programs do not use memory at random. They show **locality**:

- **Temporal locality:** something used recently is likely to be used again soon (loop variables, the loop's own instructions).
- **Spatial locality:** something near a recently used address is likely to be used soon (the next array element).

So keep a small, fast copy of recently used memory, the **cache**, close to the processor, and fall back to slow memory only when the data is not there. The full **memory hierarchy** repeats the idea at each level: registers, L1, L2 and L3 caches, main memory, then disk. Each level is larger, slower and cheaper per byte than the one above.

### Mechanism

The cache stores **blocks** (also called lines), typically 64 bytes, so one miss brings in the neighbors too, which exploits spatial locality. A memory address is split into three fields:

```text
|        tag        |   index   |  offset  |
```

- **Offset** selects a byte within the block: $\log_2(\text{block size})$ bits.
- **Index** selects which cache set to look in: $\log_2(\text{number of sets})$ bits.
- **Tag** is the rest of the address, stored alongside the data to say *which* block currently occupies that slot.

On an access, the cache goes to the set given by the index and compares tags. A match with the valid bit set is a **hit**. Otherwise it is a **miss**: the block is fetched from the next level and replaces something.

How many places a block may go is the **associativity**:

- **Direct-mapped:** exactly one place. Simple and fast, but two hot blocks with the same index keep evicting each other (a conflict miss).
- **$N$-way set-associative:** any of $N$ slots in its set. On a miss the least recently used slot is usually replaced.
- **Fully associative:** anywhere. Fewest misses, most hardware.

The figure of merit is the **average memory access time**:

$$
\text{AMAT} = \text{hit time} + \text{miss rate} \times \text{miss penalty}
$$

```python
def simulate_direct_mapped(addresses, num_sets, block_size):
    """Return (hits, misses) for a direct-mapped cache on a list of byte addresses."""
    stored_tag = [None] * num_sets
    hits = 0
    for address in addresses:
        block = address // block_size            # drops the offset bits
        index, tag = block % num_sets, block // num_sets
        if stored_tag[index] == tag:
            hits += 1
        else:
            stored_tag[index] = tag              # miss: load the block, evicting the old one
    return hits, len(addresses) - hits


def amat(hit_time, miss_rate, miss_penalty):
    return hit_time + miss_rate * miss_penalty


def test_cache():
    # Walking an array of 4-byte ints: one miss per 16-byte block, then three hits (spatial locality).
    sequential = [4 * i for i in range(64)]
    assert simulate_direct_mapped(sequential, num_sets=8, block_size=16) == (48, 16)
    # Two addresses that share an index but differ in tag evict each other every time (conflict misses).
    ping_pong = [0, 128] * 10
    assert simulate_direct_mapped(ping_pong, num_sets=8, block_size=16) == (0, 20)
    assert amat(hit_time=1, miss_rate=0.05, miss_penalty=100) == 6.0
```

The AMAT example is worth a second look: a 5% miss rate makes the average access six times slower than a hit. Cache behavior, not instruction count, often decides real performance. It is why a row-by-row loop over a 2D array beats a column-by-column one, why arrays usually beat linked lists, and why the constant factors hidden by [Big-O](../dsa/big-o) can be large.

## Common traps

- **Reading a two's complement pattern as unsigned.** `1111 1111` is 255 unsigned and $-1$ signed. The bits do not say which.
- **Thinking overflow means a carry out.** For signed numbers, overflow is a wrong sign; a carry out can be harmless.
- **Comparing floats with `==`.** Compare with a tolerance.
- **Believing pipelining shortens an instruction.** It raises throughput. Latency per instruction stays the same or gets slightly worse.
- **Assuming forwarding removes all stalls.** The load-use case still costs one cycle.
- **Mixing up index and tag.** The index chooses where to look. The tag confirms what is there.
- **Applying Amdahl's law with the wrong fraction.** $p$ is the fraction of *time* affected, not the fraction of code.

## Explain it simply

A computer is built in layers, and each layer only needs to trust the one below. At the bottom are switches that are on or off. A few switches wired together make a gate that answers a yes-or-no question, such as "are both inputs on?". A few gates make a circuit that adds two digits. A row of those adds whole numbers. Add some circuits that can remember a bit, and a clock that tells everything when to take the next step, and you have a machine that can follow a list of simple instructions: fetch one, work out what it says, do it, save the result, repeat.

Two tricks make that machine fast. Pipelining starts the next instruction before the current one has finished. Caching keeps the data it is likely to need next within easy reach.

**Analogy.** A pipelined processor is a sandwich shop assembly line: one person takes the order, one adds fillings, one toasts, one wraps, one rings it up. Each sandwich still takes five steps, but a finished sandwich comes off the line every step, not every five. A hazard is when the toaster needs something the fillings station has not handed over yet. The cache is the cook's countertop: the few ingredients used constantly sit within arm's reach, the fridge is a few steps away, and the storeroom is down the hall. Cooking is fast as long as most of what you need is already on the counter.

## Practice questions

1. Write $-18$ in 8-bit two's complement. What is the range of an 8-bit signed integer?
2. Why does "flip the bits and add one" negate a two's complement number?
3. Why is `0.1 + 0.2 == 0.3` false in most languages?
4. Give the Boolean expressions for the sum and carry-out of a full adder.
5. What is the difference between combinational and sequential logic? What does a D flip-flop do?
6. Name the five stages of the classic MIPS pipeline and what each does.
7. What is a data hazard, and how do forwarding and stalling deal with it?
8. A program spends 60% of its time in a function you make 3 times faster. What is the overall speedup?
9. A cache has 64 sets and 16-byte blocks, with 32-bit addresses. How many offset, index and tag bits are there for a direct-mapped design?
10. A cache has a 2-cycle hit time, a 4% miss rate and an 80-cycle miss penalty. What is the AMAT?

::: details Answers
1. $18$ is `0001 0010`. Flip: `1110 1101`. Add 1: `1110 1110`. The range is $-128$ to $127$.
2. A number plus its bitwise complement is all ones, which represents $-1$. So the complement equals $-1 - x$, and adding 1 gives $-x$.
3. 0.1, 0.2 and 0.3 have no exact binary representation. Each is rounded to the nearest double, and the rounded sum of the first two is not the same double as the rounded 0.3.
4. $\text{sum} = a \oplus b \oplus c_{\text{in}}$ and $c_{\text{out}} = ab + c_{\text{in}}(a \oplus b)$.
5. Combinational outputs depend only on current inputs. Sequential circuits also have stored state. A D flip-flop copies its input to its output at each rising clock edge and holds it until the next.
6. IF fetches the instruction and advances the PC. ID decodes it and reads registers. EX runs the ALU. MEM reads or writes data memory. WB writes the result to a register.
7. An instruction needs a register value that an earlier instruction still in the pipeline has not written back. Forwarding routes the value from a later pipeline register directly to where it is needed. When the value does not exist yet (a load followed immediately by a use), the pipeline stalls one cycle.
8. $1 / (0.4 + 0.6/3) = 1 / 0.6 \approx 1.67$.
9. Offset: $\log_2 16 = 4$ bits. Index: $\log_2 64 = 6$ bits. Tag: $32 - 6 - 4 = 22$ bits.
10. $2 + 0.04 \times 80 = 5.2$ cycles.
:::

## Further reading

- [Nand2Tetris: The Elements of Computing Systems](https://www.nand2tetris.org/) by Nisan and Schocken. Free course materials that build a computer from NAND gates up.
- [MIT OpenCourseWare 6.004 Computation Structures](https://ocw.mit.edu/courses/6-004-computation-structures-spring-2017/). Free lectures and notes on digital logic, processor design, pipelining and caches.
- [UC Berkeley CS 61C: Great Ideas in Computer Architecture](https://cs61c.org/). Public lecture slides and labs on number representation, assembly, datapath and caches.
- [What Every Computer Scientist Should Know About Floating-Point Arithmetic](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html) by David Goldberg. The standard reference, free online.
- [What Every Programmer Should Know About Memory](https://people.freebsd.org/~lstewart/articles/cpumemory.pdf) by Ulrich Drepper. A deep, practical treatment of caches.
