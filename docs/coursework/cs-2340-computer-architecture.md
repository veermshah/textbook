---
title: "CS 2340 Computer Architecture (UT Dallas): exam review"
description: "UT Dallas CS 2340 Computer Architecture exam review: number representation, MIPS assembly and encoding, performance, datapath, pipelining and caches."
---

# CS 2340 Computer Architecture (UT Dallas): exam review

## Where this fits

CS 2340 Computer Architecture at UT Dallas (cross-listed as SE 2340) looks at a computer at several levels of abstraction, from bits and number systems up through the instruction set and down into the processor that runs it. The course centers on the **MIPS** instruction set architecture: writing MIPS assembly, translating between C, MIPS and machine code, then measuring performance and opening up the processor to see its datapath, pipeline and memory hierarchy. Public syllabi use Patterson and Hennessy's *Computer Organization and Design (MIPS Edition)* and the free MARS simulator.

This page is a finals-week review. The book's main teaching for each topic is in the chapters below; this page condenses the exam-critical rules, adds worked examples in the style of exam problems, and ends with a practice exam.

| Course topic | Where it is taught in depth |
|---|---|
| Number bases, two's complement, floating point | [Computer architecture and digital logic](../systems-and-theory/computer-architecture-and-digital-logic), [Bit manipulation](../dsa/bit-manipulation) |
| MIPS instructions, formats, procedure calls | [Computer architecture and digital logic](../systems-and-theory/computer-architecture-and-digital-logic); encoding and calling convention on this page |
| Characters, data directives, multiply and divide | This page |
| C memory model, pointers and arrays | [Systems programming in Unix](../systems-and-theory/systems-programming) |
| The call stack | [Recursion and the call stack](../dsa/recursion) |
| Assembler, linker, loader | This page; the compiler side in [CS 6353: Compiler Construction](./cs-6353-compiler-construction) |
| Performance equation, Amdahl's law | [Computer architecture and digital logic](../systems-and-theory/computer-architecture-and-digital-logic); worked numbers on this page |
| Datapath, control and pipelining | [Computer architecture and digital logic](../systems-and-theory/computer-architecture-and-digital-logic); control signals and stall counting on this page |
| Caches and virtual memory | [Computer architecture and digital logic](../systems-and-theory/computer-architecture-and-digital-logic), [Operating systems](../systems-and-theory/operating-systems) |
| Gate-level design of the same hardware | [CS 4341 Digital Logic and Computer Design](./cs-4341-digital-logic) |

## Data representation

### Bases and conversion

A number in base $b$ with digits $d_{n-1} \dots d_0$ has value $\sum d_i b^i$. To convert decimal to binary, divide by 2 repeatedly and read the remainders from last to first. Hexadecimal is binary in groups of four bits, which is why exam answers are usually written in hex: `0x2F` is `0010 1111`.

### Two's complement

With $n$ bits, two's complement represents the range $-2^{n-1}$ to $2^{n-1} - 1$. The top bit has weight $-2^{n-1}$ instead of $+2^{n-1}$. To negate, invert every bit and add 1. Facts that show up on every exam:

- 8-bit range is $-128$ to $127$; 32-bit range is $-2\,147\,483\,648$ to $2\,147\,483\,647$.
- **Sign extension:** to widen a value, copy the sign bit into the new high bits. `lw`, `addi` and branches sign-extend their 16-bit immediate. `andi` and `ori` zero-extend it.
- **Overflow** in signed addition happens only when both operands have the same sign and the result has the other sign. Adding numbers of opposite signs can never overflow. `add` traps on overflow; `addu` does not.

### IEEE 754 floating point

Single precision is 1 sign bit, 8 exponent bits with bias 127, and 23 fraction bits. A normalized value is $(-1)^s \times 1.f \times 2^{e - 127}$. Double precision uses 11 exponent bits (bias 1023) and 52 fraction bits.

**Worked example: encode $-6.75$.** $6.75 = 110.11_2 = 1.1011_2 \times 2^2$. Sign 1, exponent $2 + 127 = 129 = 1000\,0001_2$, fraction `1011` followed by zeros. The 32 bits are `1 10000001 10110000000000000000000`, which regroups as `1100 0000 1101 1000 0000 ...` = `0xC0D80000`.

Special patterns: exponent all zeros means zero or a denormal; exponent all ones means infinity (fraction 0) or NaN (fraction nonzero).

```python
import struct


def to_twos(value, bits=32):
    """Bit pattern of a signed integer in two's complement."""
    return value & ((1 << bits) - 1)


def from_twos(word, bits=32):
    """Signed value of a two's complement bit pattern."""
    return word - (1 << bits) if word >> (bits - 1) else word


def sign_extend16(imm):
    return from_twos(imm & 0xFFFF, 16)


def float_bits(x):
    return struct.unpack(">I", struct.pack(">f", x))[0]


def decode_normal_float(word):
    sign, exponent, fraction = word >> 31, (word >> 23) & 0xFF, word & 0x7FFFFF
    assert 0 < exponent < 255, "only normalized values here"
    return (-1) ** sign * (1 + fraction / 2 ** 23) * 2.0 ** (exponent - 127)


def signed_add_overflows(a, b, bits=32):
    result = from_twos(to_twos(a + b, bits), bits)
    return (a >= 0) == (b >= 0) and (result >= 0) != (a >= 0)


def test_representation():
    assert to_twos(-1, 8) == 0xFF and from_twos(0x80, 8) == -128
    assert to_twos(-5, 8) == 0b11111011                 # invert 00000101, add 1
    assert sign_extend16(0xFFF8) == -8 and sign_extend16(0x7FFF) == 32767
    assert float_bits(-6.75) == 0xC0D80000
    assert decode_normal_float(0xC0D80000) == -6.75
    assert float_bits(1.0) == 0x3F800000
    assert signed_add_overflows(2 ** 31 - 1, 1)          # largest positive + 1 wraps negative
    assert not signed_add_overflows(-5, 7)               # opposite signs never overflow
```

## MIPS assembly

### Registers and conventions

| Registers | Number | Use | Preserved across a call? |
|---|---|---|---|
| `$zero` | 0 | Always 0 | n/a |
| `$v0`, `$v1` | 2, 3 | Return values; syscall code | No |
| `$a0` to `$a3` | 4 to 7 | Arguments | No |
| `$t0` to `$t9` | 8 to 15, 24, 25 | Temporaries | No (caller saves if needed) |
| `$s0` to `$s7` | 16 to 23 | Saved values | Yes (callee saves) |
| `$sp`, `$fp`, `$ra` | 29, 30, 31 | Stack pointer, frame pointer, return address | Yes |

`$at` (1) is reserved for the assembler, which uses it to expand pseudo-instructions, and `$k0`, `$k1` (26, 27) belong to the kernel.

### Translating C

The patterns that cover almost every translation question:

- **Array element** `A[i]` of 4-byte ints: compute `i * 4` with `sll` by 2, add the base address, then `lw` or `sw`.
- **if/else:** branch on the *opposite* condition to the else label.
- **Loops:** a test at the top that branches out, a body, and a `j` back.
- **Comparisons:** only `beq` and `bne` exist in hardware. `slt` sets a register to 1 if less than, and the assembler builds `blt`, `bgt`, `ble`, `bge` from `slt` plus `bne` or `beq`, using `$at`.

C code, with `sum` in `$s0`, `i` in `$t0`, the base of `A` in `$s1` and `n` in `$s2`:

```c
sum = 0;
for (i = 0; i < n; i++)
    sum += A[i];
```

```asm
        move  $s0, $zero          # sum = 0  (pseudo: add $s0, $zero, $zero)
        move  $t0, $zero          # i = 0
loop:   slt   $t1, $t0, $s2       # t1 = (i < n)
        beq   $t1, $zero, done    # leave when !(i < n)
        sll   $t2, $t0, 2         # t2 = i * 4
        add   $t2, $t2, $s1       # t2 = &A[i]
        lw    $t3, 0($t2)         # t3 = A[i]
        add   $s0, $s0, $t3       # sum += A[i]
        addi  $t0, $t0, 1         # i++
        j     loop
done:
```

### Procedures and the stack

`jal label` stores the return address (PC + 4) in `$ra` and jumps; `jr $ra` returns. A function that calls another function overwrites `$ra`, so it must save `$ra` on the stack first, along with any `$s` registers it changes. The stack grows toward lower addresses: allocate a frame with `addi $sp, $sp, -8`, free it with `addi $sp, $sp, 8`.

```asm
# int fact(int n) { return n < 2 ? 1 : n * fact(n - 1); }
fact:   addi  $sp, $sp, -8        # frame for $ra and n
        sw    $ra, 4($sp)
        sw    $a0, 0($sp)
        slti  $t0, $a0, 2         # n < 2 ?
        beq   $t0, $zero, recurse
        li    $v0, 1              # base case returns 1
        addi  $sp, $sp, 8         # nothing changed, just pop
        jr    $ra
recurse: addi $a0, $a0, -1
        jal   fact                # v0 = fact(n - 1); this overwrites $ra
        lw    $a0, 0($sp)         # restore n
        lw    $ra, 4($sp)         # restore our own return address
        addi  $sp, $sp, 8
        mul   $v0, $a0, $v0       # n * fact(n - 1)
        jr    $ra
```

In MARS, I/O goes through `syscall` with a service number in `$v0`: 1 prints the integer in `$a0`, 4 prints the string at address `$a0`, 5 reads an integer into `$v0`, and 10 exits.

### Data, characters, multiply and divide

A MARS program has a `.data` section for static data and a `.text` section for code. The directives that come up on exams: `.word` (32-bit values, word aligned), `.byte`, `.asciiz` (a string with a terminating zero byte), `.ascii` (no terminator) and `.space n` (n zeroed bytes). Characters are ASCII bytes: `'A'` is 65 (`0x41`), `'a'` is 97 (`0x61`), `'0'` is 48 (`0x30`). Upper and lower case differ by 32, one bit.

```asm
        .data
msg:    .asciiz "len="
str:    .asciiz "MIPS"
        .text
        la    $t0, str            # pseudo: lui + ori build the 32-bit address
        li    $t1, 0              # length counter
next:   lb    $t2, 0($t0)         # load one byte (sign-extended; lbu zero-extends)
        beq   $t2, $zero, out     # stop at the terminating zero
        addi  $t1, $t1, 1
        addi  $t0, $t0, 1         # bytes are 1 apart, not 4
        j     next
out:    li    $v0, 4
        la    $a0, msg
        syscall                   # print "len="
        li    $v0, 1
        move  $a0, $t1
        syscall                   # print 4
        li    $v0, 10
        syscall                   # exit
```

Multiplication and division write two special registers, **HI** and **LO**. `mult $s0, $s1` puts the 64-bit product in HI (upper 32 bits) and LO (lower 32 bits); `div $s0, $s1` puts the quotient in LO and the remainder in HI. Read them with `mflo` and `mfhi`. The pseudo-instruction `mul $d, $s, $t` keeps only the low 32 bits. Shifts are the fast special case: `sll` by $k$ multiplies by $2^k$, `srl` shifts in zeros (unsigned divide), and `sra` copies the sign bit (signed divide that rounds toward minus infinity, so `sra` of $-7$ by 1 gives $-4$, while `div` gives $-3$).

```python
def mult_hi_lo(a, b):
    """Signed 32 x 32 multiply into HI and LO, as bit patterns."""
    product = to_twos(a * b, 64)
    return product >> 32, product & 0xFFFFFFFF


def div_hi_lo(a, b):
    """MIPS div truncates toward zero: LO = quotient, HI = remainder (sign of the dividend)."""
    q = abs(a) // abs(b) * (1 if (a >= 0) == (b >= 0) else -1)
    return a - q * b, q


def srl(word, k):
    return (word & 0xFFFFFFFF) >> k


def sra(value, k):
    return value >> k                      # Python's >> on ints is arithmetic


def test_mult_div_shift():
    assert mult_hi_lo(0x10000, 0x10000) == (1, 0)          # 2^32 spills into HI
    assert mult_hi_lo(-1, 1) == (0xFFFFFFFF, 0xFFFFFFFF)    # -1 is all ones in 64 bits
    assert div_hi_lo(-7, 2) == (-1, -3)
    assert sra(-7, 1) == -4 and srl(to_twos(-7), 1) == 0x7FFFFFFC
    assert ord("A") == 0x41 and ord("a") - ord("A") == 32
```

### Instruction encoding

Every MIPS instruction is 32 bits in one of three formats:

<figure>
<svg viewBox="0 0 360 150" width="360" role="img" aria-label="The three MIPS instruction formats. R format: op 6 bits, rs 5, rt 5, rd 5, shamt 5, funct 6. I format: op 6, rs 5, rt 5, immediate 16. J format: op 6, address 26.">
  <g fill="none" stroke="currentColor" stroke-width="1.2">
    <rect x="30" y="14" width="324" height="28"/><rect x="30" y="62" width="324" height="28"/><rect x="30" y="110" width="324" height="28"/>
    <path d="M84 14 V42 M129 14 V42 M174 14 V42 M219 14 V42 M264 14 V42"/>
    <path d="M84 62 V90 M129 62 V90 M174 62 V90"/>
    <path d="M84 110 V138"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="12" y="33">R</text><text x="12" y="81">I</text><text x="12" y="129">J</text>
    <text x="57" y="33">op 6</text><text x="106" y="33">rs 5</text><text x="151" y="33">rt 5</text><text x="196" y="33">rd 5</text><text x="241" y="33">shamt 5</text><text x="309" y="33">funct 6</text>
    <text x="57" y="81">op 6</text><text x="106" y="81">rs 5</text><text x="151" y="81">rt 5</text><text x="264" y="81">immediate 16</text>
    <text x="57" y="129">op 6</text><text x="219" y="129">address 26</text>
  </g>
</svg>
<figcaption>MIPS instruction formats with field widths in bits. R-type instructions all have opcode 0 and are told apart by funct.</figcaption>
</figure>

The trap in R-type assembly is operand order: `add rd, rs, rt` writes `rd`, but `rd` is the *third* field in the machine word. In I-type, `rt` is the destination for `addi` and `lw`, and the data source for `sw`.

**Worked example 1: `add $t0, $s1, $s2`.** op 0, rs = `$s1` = 17, rt = `$s2` = 18, rd = `$t0` = 8, shamt 0, funct `0x20`. Binary `000000 10001 10010 01000 00000 100000` = `0x02324020`.

**Worked example 2: `lw $t0, 32($s3)`.** op `0x23`, rs = `$s3` = 19 (the base), rt = `$t0` = 8, immediate 32. Binary `100011 10011 01000 0000000000100000` = `0x8E680020`.

**Branches** store a word offset relative to PC + 4: offset = (target $-$ (branch address + 4)) / 4. **Jumps** store bits 27 to 2 of the target; the hardware rebuilds the address from the top 4 bits of PC + 4, the 26-bit field, and two zero bits. So `j` can reach only within the current 256 MB region, and `beq` only $\pm 2^{15}$ instructions.

```python
REG_NAMES = (["$zero", "$at", "$v0", "$v1"] + [f"$a{i}" for i in range(4)]
             + [f"$t{i}" for i in range(8)] + [f"$s{i}" for i in range(8)]
             + ["$t8", "$t9", "$k0", "$k1", "$gp", "$sp", "$fp", "$ra"])
REG = {name: number for number, name in enumerate(REG_NAMES)}
FUNCT = {"add": 0x20, "sub": 0x22, "and": 0x24, "or": 0x25, "slt": 0x2A, "sll": 0x00, "jr": 0x08}
OPCODE = {"addi": 0x08, "andi": 0x0C, "ori": 0x0D, "lw": 0x23, "sw": 0x2B,
          "beq": 0x04, "bne": 0x05, "j": 0x02, "jal": 0x03}


def encode_r(name, rd, rs, rt, shamt=0):
    return (REG[rs] << 21) | (REG[rt] << 16) | (REG[rd] << 11) | (shamt << 6) | FUNCT[name]


def encode_i(name, rt, rs, imm):
    return (OPCODE[name] << 26) | (REG[rs] << 21) | (REG[rt] << 16) | (imm & 0xFFFF)


def branch_offset(branch_addr, target_addr):
    return (target_addr - (branch_addr + 4)) // 4


def encode_j(name, target_addr):
    return (OPCODE[name] << 26) | ((target_addr >> 2) & 0x3FFFFFF)


def decode(word):
    op = word >> 26
    fields = {"op": op, "rs": (word >> 21) & 31, "rt": (word >> 16) & 31}
    if op == 0:
        fields.update(rd=(word >> 11) & 31, shamt=(word >> 6) & 31, funct=word & 63)
    elif op in (2, 3):
        fields = {"op": op, "address": word & 0x3FFFFFF}
    else:
        fields["imm"] = sign_extend16(word)
    return fields


def test_encoding():
    assert len(REG_NAMES) == 32 and REG["$s1"] == 17 and REG["$ra"] == 31
    assert encode_r("add", "$t0", "$s1", "$s2") == 0x02324020
    assert encode_i("lw", "$t0", "$s3", 32) == 0x8E680020
    assert encode_i("sw", "$t0", "$t1", 48) == 0xAD280030
    assert encode_i("addi", "$sp", "$sp", -8) == 0x23BDFFF8      # negative immediate in 16 bits
    assert branch_offset(0x00400008, 0x00400018) == 3
    assert branch_offset(0x00400020, 0x00400004) == -8           # backward branch to a loop top
    assert encode_j("j", 0x00400018) == 0x08100006
    assert decode(0x8E680020) == {"op": 0x23, "rs": 19, "rt": 8, "imm": 32}
    assert decode(0x23BDFFF8)["imm"] == -8
```

### From source to running program

The **assembler** turns assembly into an object file: it expands pseudo-instructions, builds a symbol table of labels, and leaves relocation entries for addresses it cannot know yet. The **linker** combines object files, resolves references between them and fixes up absolute addresses. The **loader** copies the executable into memory, sets up the stack and arguments and jumps to the entry point. In MARS, text starts at `0x00400000` and static data at `0x10010000`.

## Performance

$$
\text{CPU time} = \text{instruction count} \times \text{CPI} \times \text{clock cycle time} = \frac{\text{IC} \times \text{CPI}}{\text{clock rate}}
$$

When instruction classes have different CPIs, the overall CPI is the weighted average by frequency. **Amdahl's law** says that speeding up a fraction $f$ of the execution time by a factor $s$ gives an overall speedup of $1 / ((1 - f) + f/s)$, which can never exceed $1/(1 - f)$.

**Worked example.** A program runs $10^9$ instructions on a 2 GHz processor: 50% ALU (CPI 4), 20% loads (CPI 5), 10% stores (CPI 4), 20% branches (CPI 3). CPI $= 0.5 \cdot 4 + 0.2 \cdot 5 + 0.1 \cdot 4 + 0.2 \cdot 3 = 4.0$, so time $= 10^9 \times 4 / (2 \times 10^9) = 2$ seconds.

**Classic Amdahl trap.** A program takes 100 s, 80 s of which is multiplication. How much faster must multiply get for the program to run 5 times faster? The target is 20 s, but the other 20 s are untouched, so you would need $80/s = 0$. It is impossible.

MIPS (millions of instructions per second) is a poor metric across ISAs, because it ignores how much each instruction does; only execution time on the same workload is a fair comparison.

```python
import math


def weighted_cpi(mix):
    """mix: list of (fraction, cpi)."""
    assert math.isclose(sum(f for f, _ in mix), 1.0)
    return sum(f * cpi for f, cpi in mix)


def cpu_time(instructions, cpi, clock_hz):
    return instructions * cpi / clock_hz


def amdahl(fraction, speedup):
    return 1 / ((1 - fraction) + fraction / speedup)


def test_performance():
    cpi = weighted_cpi([(0.5, 4), (0.2, 5), (0.1, 4), (0.2, 3)])
    assert math.isclose(cpi, 4.0)
    assert math.isclose(cpu_time(1e9, cpi, 2e9), 2.0)
    assert math.isclose(amdahl(0.8, 4), 2.5)
    assert amdahl(0.8, 1e12) < 5            # the 5x target is out of reach
```

## The datapath and control

A **single-cycle** datapath runs each instruction start to finish in one long clock cycle. Its parts are the PC, instruction memory, a register file with two read ports and one write port, a sign extender, the ALU, data memory, and multiplexers that choose between alternatives (which register to write, whether the second ALU input is a register or the immediate, whether the written value comes from the ALU or memory).

<figure>
<svg viewBox="0 0 360 150" width="360" role="img" aria-label="Single-cycle datapath. PC feeds instruction memory, which feeds the register file. Registers feed the ALU, the ALU feeds data memory, and a write-back path returns to the register file. An adder computes PC plus 4 and loops back to PC.">
  <defs><marker id="dp-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.3">
    <rect x="8" y="50" width="34" height="40"/><rect x="62" y="40" width="58" height="60"/><rect x="140" y="40" width="58" height="60"/>
    <path d="M218 40 L258 55 L258 85 L218 100 L218 76 L226 70 L218 64 Z"/>
    <rect x="278" y="40" width="70" height="60"/>
    <path d="M42 70 H60 M120 70 H138 M198 70 H216 M258 70 H276" marker-end="url(#dp-arr)"/>
    <path d="M313 100 V124 H169 V102" marker-end="url(#dp-arr)"/>
    <path d="M25 50 V22 H80" marker-end="url(#dp-arr)"/>
    <path d="M80 14 H96 V30 H80 Z"/>
    <path d="M96 22 H110 V8 H4 V70 H6" marker-end="url(#dp-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="25" y="74">PC</text>
    <text x="91" y="66">Instr</text><text x="91" y="80">memory</text>
    <text x="169" y="66">Register</text><text x="169" y="80">file</text>
    <text x="240" y="74">ALU</text>
    <text x="313" y="66">Data</text><text x="313" y="80">memory</text>
    <text x="88" y="26">+4</text>
    <text x="190" y="140">write back (ALU result or loaded value)</text>
  </g>
</svg>
<figcaption>The single-cycle datapath, simplified. Branch logic, the sign extender and the multiplexers are left out; the point is the order: fetch, read registers, compute, access memory, write back.</figcaption>
</figure>

The **control unit** decodes the opcode into control signals. This table is a favorite exam question (X means "does not matter"):

| Signal | R-type | `lw` | `sw` | `beq` |
|---|---|---|---|---|
| RegDst | 1 | 0 | X | X |
| ALUSrc | 0 | 1 | 1 | 0 |
| MemtoReg | 0 | 1 | X | X |
| RegWrite | 1 | 1 | 0 | 0 |
| MemRead | 0 | 1 | 0 | 0 |
| MemWrite | 0 | 0 | 1 | 0 |
| Branch | 0 | 0 | 0 | 1 |
| ALUOp | 10 | 00 | 00 | 01 |

Read each column as a sentence. `lw`: write a register (RegWrite) chosen by rt (RegDst 0), add the immediate (ALUSrc 1, ALUOp add), read memory and write that value back (MemtoReg 1). `beq`: subtract the two registers (ALUOp 01) and take the branch if the result is zero. The single-cycle design is slow because the clock period must fit the slowest instruction, `lw`.

## Pipelining

The five stages are **IF** (fetch), **ID** (decode and read registers), **EX** (ALU), **MEM** (data memory) and **WB** (write back). With $k$ stages and $n$ instructions and no stalls, the pipeline takes $k + n - 1$ cycles. Pipelining improves **throughput**, not the latency of a single instruction.

Hazards:

- **Structural:** two instructions need the same hardware in one cycle. MIPS avoids this with separate instruction and data memories.
- **Data:** an instruction needs a result that is not written yet. **Forwarding** routes the ALU output straight to the next instruction's ALU input. The exception is the **load-use hazard**: a loaded value is ready only after MEM, so the next instruction must stall one cycle even with forwarding. Without forwarding (and with the register file written in the first half of a cycle and read in the second), a dependent instruction right behind its producer stalls two cycles.
- **Control:** the next PC is unknown until a branch resolves. Fixes are stalling, predicting not taken and flushing on a mistake, dynamic prediction, and the MIPS **branch delay slot**, where the instruction after a branch always executes.

<figure>
<svg viewBox="0 0 360 140" width="360" role="img" aria-label="Pipeline diagram for lw t2 followed by add t3 t1 t2. The add stalls one cycle in decode, shown as a bubble, so its EX lines up after the load's MEM.">
  <g fill="none" stroke="currentColor" stroke-width="1">
    <rect x="90" y="40" width="30" height="22"/><rect x="120" y="40" width="30" height="22"/><rect x="150" y="40" width="30" height="22"/><rect x="180" y="40" width="30" height="22"/><rect x="210" y="40" width="30" height="22"/>
    <rect x="120" y="80" width="30" height="22"/><rect x="150" y="80" width="30" height="22"/><rect x="180" y="80" width="30" height="22" stroke-dasharray="3 3"/><rect x="210" y="80" width="30" height="22"/><rect x="240" y="80" width="30" height="22"/><rect x="270" y="80" width="30" height="22"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="105" y="22">1</text><text x="135" y="22">2</text><text x="165" y="22">3</text><text x="195" y="22">4</text><text x="225" y="22">5</text><text x="255" y="22">6</text><text x="285" y="22">7</text>
    <text x="42" y="56">lw &#36;t2</text><text x="42" y="96">add &#36;t3</text>
    <text x="105" y="56">IF</text><text x="135" y="56">ID</text><text x="165" y="56">EX</text><text x="195" y="56">MEM</text><text x="225" y="56">WB</text>
    <text x="135" y="96">IF</text><text x="165" y="96">ID</text><text x="195" y="96">stall</text><text x="225" y="96">EX</text><text x="255" y="96">MEM</text><text x="285" y="96">WB</text>
    <text x="180" y="130">cycle numbers on top; the value is forwarded MEM to EX</text>
  </g>
</svg>
<figcaption>A load-use hazard costs one bubble even with forwarding: the loaded value exists only at the end of cycle 4.</figcaption>
</figure>

**Multiple issue** goes past one instruction per cycle. A **static** multiple-issue (VLIW) processor relies on the compiler to bundle independent instructions into issue packets; a **dynamic** (superscalar) processor decides at run time which instructions can issue together, often executing them out of order and committing results in order. Either way the ideal CPI drops below 1, and the hazards above get harder because more instructions are in flight.

To count cycles on an exam, track the cycle in which each instruction is in ID, and push it later until its operands will be ready. The code below does exactly that.

```python
def pipeline_cycles(program, forwarding=True):
    """program: list of (kind, dest, sources). kind is 'load' or 'alu' or 'store'.
    Five-stage MIPS pipeline, register file written in the first half of a cycle.
    Returns total cycles from the first IF to the last WB."""
    decode_cycle, ready_for_id = [], {}
    for i, (kind, dest, sources) in enumerate(program):
        cycle = 2 if i == 0 else decode_cycle[-1] + 1
        for reg in sources:
            cycle = max(cycle, ready_for_id.get(reg, 0))
        decode_cycle.append(cycle)
        if dest:
            if not forwarding:
                ready_for_id[dest] = cycle + 3          # read in the cycle the producer writes back
            else:
                ready_for_id[dest] = cycle + (2 if kind == "load" else 1)
    return decode_cycle[-1] + 3


PROGRAM = [("load", "$t1", ["$t0"]),          # lw  $t1, 0($t0)
           ("load", "$t2", ["$t0"]),          # lw  $t2, 4($t0)
           ("alu", "$t3", ["$t1", "$t2"]),    # add $t3, $t1, $t2
           ("store", None, ["$t3", "$t0"])]   # sw  $t3, 12($t0)


def test_pipeline():
    independent = [("alu", f"$s{i}", ["$t0"]) for i in range(4)]
    assert pipeline_cycles(independent) == 5 + 4 - 1          # k + n - 1
    assert pipeline_cycles(PROGRAM) == 9                       # one load-use bubble
    assert pipeline_cycles(PROGRAM, forwarding=False) == 12    # four bubbles
    reordered = [PROGRAM[0], PROGRAM[1], ("alu", "$t4", ["$t0"]), PROGRAM[2], PROGRAM[3]]
    assert pipeline_cycles(reordered) == 5 + 5 - 1             # an independent instruction fills the slot
```

## Memory hierarchy

### Address breakdown

A cache splits each address into **tag**, **index** and **offset**. With block size $B$ bytes and $S$ sets: offset bits $= \log_2 B$, index bits $= \log_2 S$, tag = the rest. A direct-mapped cache has one block per set; an $N$-way set-associative cache has $N$; a fully associative cache has one set.

**Worked example.** 32-bit byte addresses, a 64 KiB direct-mapped cache, 32-byte blocks. Offset = 5 bits. Lines = 65536 / 32 = 2048, so index = 11 bits. Tag = 32 $-$ 11 $-$ 5 = 16 bits. Each line stores a valid bit, a 16-bit tag and 256 data bits.

Misses come in three kinds (the **three Cs**): **compulsory** (first touch), **capacity** (the working set does not fit) and **conflict** (too many blocks map to one set). Associativity removes conflict misses at the cost of slower, more complex lookup.

$$
\text{AMAT} = \text{hit time} + \text{miss rate} \times \text{miss penalty}
$$

With a 1-cycle hit, 5% miss rate and 100-cycle penalty, AMAT = 6 cycles. Writes are handled by **write-through** (update memory every time, usually with a write buffer) or **write-back** (update memory only when a dirty block is evicted).

```python
def address_fields(address_bits, cache_bytes, block_bytes, ways=1):
    sets = cache_bytes // (block_bytes * ways)
    offset = block_bytes.bit_length() - 1
    index = sets.bit_length() - 1
    return {"tag": address_bits - index - offset, "index": index, "offset": offset}


def simulate_cache(word_addresses, num_blocks, ways=1):
    """Word-addressed cache with one word per block and LRU replacement. Returns 'hit'/'miss' list."""
    sets = num_blocks // ways
    contents = [[] for _ in range(sets)]          # each set: list of tags, least recent first
    results = []
    for addr in word_addresses:
        index, tag = addr % sets, addr // sets
        line = contents[index]
        if tag in line:
            line.remove(tag)
            results.append("hit")
        else:
            if len(line) == ways:
                line.pop(0)                       # evict the least recently used
            results.append("miss")
        line.append(tag)
    return results


def test_cache():
    assert address_fields(32, 64 * 1024, 32) == {"tag": 16, "index": 11, "offset": 5}
    assert address_fields(32, 64 * 1024, 32, ways=4) == {"tag": 18, "index": 9, "offset": 5}
    trace = [5, 13, 5, 21, 13, 8, 0, 8]
    assert simulate_cache(trace, 8).count("hit") == 0                  # 5, 13, 21 all fight over index 5
    assert simulate_cache(trace, 8, ways=2) == ["miss", "miss", "hit", "miss", "miss", "miss", "miss", "hit"]
    assert simulate_cache(trace, 8, ways=8).count("hit") == 3          # fully associative
```

### Virtual memory in one paragraph

Each process sees its own virtual address space, divided into pages (often 4 KiB). A **page table** maps virtual page numbers to physical frames; a **TLB** is a small cache of recent translations so that most accesses need no extra memory lookup. A page fault (page not in memory) is handled by the operating system and costs millions of cycles, which is why virtual memory is fully associative with write-back. The full treatment is in [Operating systems](../systems-and-theory/operating-systems).

### Exceptions and I/O

An **exception** (overflow, undefined instruction) or **interrupt** (an I/O device) makes the processor save the faulting PC in the **EPC** register, record the reason in the **Cause** register, and jump to a fixed handler address. Devices are reached through **memory-mapped I/O** (device registers appear at memory addresses) and either polling or interrupts; **DMA** lets a device copy blocks to memory without the CPU moving each word.

## Common exam mistakes

- **Swapping rd and rs in encoding.** `add rd, rs, rt` lists the destination first, but the machine word order is rs, rt, rd.
- **Forgetting that branch offsets are in words and relative to PC + 4.** Not bytes, and not relative to the branch itself.
- **Zero-extending where MIPS sign-extends.** `addi`, `lw`, `sw` and branches sign-extend; logical immediates zero-extend.
- **Forgetting to save `$ra`** in a non-leaf function, or saving it after the `jal` instead of before.
- **Treating `$t` registers as preserved** across a call. Only `$s` registers, `$sp`, `$fp` and `$ra` are.
- **Using the byte index for arrays.** `A[i]` of ints lives at base + 4i.
- **Adding CPIs instead of weighting them** by instruction frequency.
- **Expecting Amdahl's law to allow any speedup.** The unimproved fraction caps it at $1/(1 - f)$.
- **Saying forwarding removes all data hazards.** Load-use still costs one stall.
- **Computing the index from the block count when the cache is set-associative.** Index bits come from the number of *sets*.
- **Forgetting the bias** when encoding a float exponent, or forgetting the hidden leading 1 when decoding.

## Explain it simply

A processor is a very fast, very literal clerk. It understands only a short list of tiny commands such as "add these two boxes", "fetch the number from that shelf", and "if these match, skip to that step". Everything a computer does is built out of those commands, and each one is stored as a 32-digit pattern of ones and zeros.

To go fast, the clerk works like an assembly line: while one command is being finished, the next is being read and the one after that is being fetched. Sometimes a command needs an answer the previous one has not produced yet, and the line pauses for a moment. And because the main storeroom is far away, the clerk keeps a small desk drawer of recently used items, the cache, so most trips are short.

**Analogy.** Pipelining is a laundromat with a washer, a dryer and a folding table: one load takes just as long, but several loads overlap, so the whole pile finishes much sooner. A load-use stall is having to wait because the shirt you want to fold is still in the dryer.

## Practice questions

1. What range of values can a 12-bit two's complement number hold? Write $-20$ in 8-bit two's complement and in hex.
2. Encode $0.625$ and $-13.5$ in IEEE 754 single precision, in hex.
3. When does signed addition overflow? Does `0x7FFFFFF0 + 0x20` overflow as a signed 32-bit addition?
4. Encode `sub $s0, $t1, $t2` in hex.
5. Encode `sw $s0, -4($sp)` in hex.
6. Decode `0x8D090008` into an assembly instruction.
7. A `beq` at address `0x0040001C` branches to a label at `0x00400008`. What is the 16-bit offset field, in decimal and hex?
8. Translate `if (a == b) c = a + b; else c = a - b;` to MIPS, with `a`, `b`, `c` in `$s0`, `$s1`, `$s2`.
9. Why must a recursive function save `$ra` on the stack, and why does a leaf function not need to?
10. What does the assembler do with `blt $t0, $t1, L`?
11. Machine A runs at 3 GHz with CPI 2.0; machine B runs at 2 GHz with CPI 1.2 on the same program. Which is faster, and by how much?
12. 40% of a program's time can be sped up 10 times. What is the overall speedup? What is the upper limit if that part became infinitely fast?
13. Give the control signal values for `lw` and explain why `sw` has MemtoReg as "don't care".
14. How many cycles do 100 independent instructions take on a 5-stage pipeline? What is the speedup over a non-pipelined machine whose cycle is 5 times longer?
15. For `lw $t0, 0($a0)` followed by `add $t1, $t0, $t0`, how many stall cycles occur with forwarding, and without?
16. A 2-way set-associative cache holds 32 KiB in 64-byte blocks, with 32-bit addresses. How many bits are tag, index and offset?
17. Hit time 2 cycles, miss rate 4%, miss penalty 150 cycles. What is the AMAT? What miss rate would give AMAT 5?
18. Name the three Cs of cache misses and which one higher associativity reduces.
19. After `li $t0, -7`, `li $t1, 2`, `div $t0, $t1`, what are LO and HI? What does `sra $t2, $t0, 1` leave in `$t2`?

::: details Answers
1. $-2048$ to $2047$. $20 = 0001\,0100$; invert to $1110\,1011$, add 1: $1110\,1100$ = `0xEC`.
2. $0.625 = 0.101_2 = 1.01_2 \times 2^{-1}$: sign 0, exponent 126 = `01111110`, fraction `01000...`, giving `0x3F200000`. $13.5 = 1101.1_2 = 1.1011_2 \times 2^3$: sign 1, exponent 130 = `10000010`, fraction `1011000...`, giving `0xC1580000`.
3. Only when both operands have the same sign and the result has the opposite sign. Both operands here are positive and the true sum `0x80000010` has the top bit set, so yes, it overflows.
4. rs = `$t1` = 9, rt = `$t2` = 10, rd = `$s0` = 16, funct `0x22`: `000000 01001 01010 10000 00000 100010` = `0x012A8022`.
5. op `0x2B`, rs = `$sp` = 29, rt = `$s0` = 16, immediate `0xFFFC`: `101011 11101 10000 1111111111111100` = `0xAFB0FFFC`.
6. op = `100011` = `0x23` (`lw`), rs = `01000` = 8 (`$t0`), rt = `01001` = 9 (`$t1`), immediate 8: `lw $t1, 8($t0)`.
7. (`0x00400008` $-$ `0x00400020`) / 4 = $-24/4 = -6$, stored as `0xFFFA`.
8. `bne $s0, $s1, else` then `add $s2, $s0, $s1` then `j end`; at `else:` `sub $s2, $s0, $s1`; then `end:`. The branch tests the opposite of the C condition.
9. `jal` writes the return address into `$ra`, so the inner call destroys the outer function's return address unless it was saved. A leaf function makes no calls, so `$ra` is never overwritten.
10. It is a pseudo-instruction. The assembler emits `slt $at, $t0, $t1` followed by `bne $at, $zero, L`.
11. Time per instruction is CPI / clock rate: A takes $2/3$ ns, B takes $0.6$ ns. B is faster by $(2/3) / 0.6 \approx 1.11$ times.
12. $1/(0.6 + 0.4/10) = 1/0.64 \approx 1.56$. The limit is $1/0.6 \approx 1.67$.
13. RegDst 0, ALUSrc 1, MemtoReg 1, RegWrite 1, MemRead 1, MemWrite 0, Branch 0, ALUOp 00. `sw` writes no register (RegWrite 0), so it does not matter which value the write-back multiplexer selects.
14. $5 + 100 - 1 = 104$ cycles. The unpipelined machine takes $100 \times 5 = 500$ short-cycle units, so the speedup is $500/104 \approx 4.8$, approaching 5 as the instruction count grows.
15. With forwarding, one stall (the load-use hazard). Without forwarding, two stalls: the `add` must reach ID in the cycle the `lw` writes back.
16. Sets = 32768 / (64 $\times$ 2) = 256, so index 8 bits, offset 6 bits, tag $32 - 8 - 6 = 18$ bits.
17. AMAT = $2 + 0.04 \times 150 = 8$ cycles. For 5 cycles: $2 + m \times 150 = 5$, so $m = 2\%$.
18. Compulsory, capacity and conflict. Higher associativity reduces conflict misses.
19. `div` truncates toward zero: LO $= -3$ and HI $= -1$ (the remainder takes the sign of the dividend, and $-3 \times 2 + (-1) = -7$). `sra` rounds toward minus infinity, so `$t2` $= -4$. They differ for negative odd numbers, which is why a compiler cannot replace signed division by a plain shift.
:::

## Further reading

- [MIPS architecture](https://en.wikipedia.org/wiki/MIPS_architecture) on Wikipedia (CC BY-SA). Instruction formats, registers and the history of the ISA, with links to the official manuals.
- [MARS MIPS simulator](https://dpetersanderson.github.io/) by Pete Sanderson and Kenneth Vollmar. Free assembler and simulator, with documentation of its syscalls.
- [Computer Systems: A Programmer's Perspective, student site](https://csapp.cs.cmu.edu/) by Bryant and O'Hallaron. Free labs and slides on data representation, machine code and caches (the book itself is not free).
- [MIT OpenCourseWare 6.004 Computation Structures](https://ocw.mit.edu/courses/6-004-computation-structures-spring-2017/). Free lectures from gates to pipelined processors and caches.
- [Bits, Bytes and Integers lecture notes](https://www.cs.cmu.edu/~213/) from CMU 15-213. Free slides on two's complement and floating point.
- [UT Dallas undergraduate catalog: CS 2340](https://catalog.utdallas.edu/2025/undergraduate/courses/cs2340). The official course description.
