---
title: "CS 3354 Software Engineering (UT Dallas): exam review"
description: "UT Dallas CS 3354 exam review: life cycle models, requirements, UML, design patterns, testing and coverage, COCOMO and function points, QA."
---

# CS 3354 Software Engineering (UT Dallas): exam review

## Where this fits

CS 3354 Software Engineering at UT Dallas (cross-listed as CE 3354 and SE 3354) is the course on building software as an engineering discipline rather than as a solo programming exercise. The catalog description lists software life cycle models, requirements engineering, formal specification and validation, software design and testing techniques, cost estimation models, and quality assurance and maintenance. Public syllabi use Sommerville's *Software Engineering* together with Kung's *Object-Oriented Software Engineering: An Agile Unified Methodology*, and pair exams and weekly quizzes with a team project delivered in increments.

This page is a finals-week review: the definitions and classifications exams test, the calculation questions (cyclomatic complexity, COCOMO, function points) worked out, and a practice exam. The underlying ideas are taught in the chapters below.

| Course topic | Where it is taught in depth |
|---|---|
| Life cycle models, agile and Scrum | [Software engineering and object-oriented design](../systems-and-theory/software-engineering) |
| Requirements and specifications | [Software engineering and object-oriented design](../systems-and-theory/software-engineering), [Writing specifications](../software-engineering/specifications) |
| Formal specification: pre- and postconditions, invariants | This page; Hoare logic in the [CS 4337 review](./cs-4337-programming-language-paradigms) |
| UML: use case, class, sequence, state diagrams | This page; the strategy pattern drawn in UML in [Software engineering and object-oriented design](../systems-and-theory/software-engineering) |
| Object-oriented design, SOLID, design patterns | [Software engineering and object-oriented design](../systems-and-theory/software-engineering); a pattern catalog on this page |
| Testing levels, black-box and white-box testing | [Testing strategy and verification](../software-engineering/testing-and-verification), [Unit testing in Python](../python/unit-testing); coverage and cyclomatic complexity on this page |
| Cost estimation | This page |
| Quality assurance, reviews, maintenance | This page; [Code review and reading large codebases](../software-engineering/code-review-and-reading-code) |
| Version control and configuration management | [Git internals](../software-engineering/git-internals) |

## Life cycle models

A **software process** is the set of activities that produce software: specification, design and implementation, validation, and evolution. Process models arrange those activities differently.

| Model | Shape | Fits when |
|---|---|---|
| Waterfall | Phases in sequence, each signed off before the next | Requirements are stable and well understood; safety-critical or contract-driven work |
| V-model | Waterfall with a test level paired to each design level | Verification must be planned up front (embedded, regulated systems) |
| Incremental | Deliver the system in usable slices, each adding function | Requirements will change; users need something early |
| Prototyping | Build a throwaway model to learn requirements or test a design | Requirements or interfaces are unclear |
| Spiral (Boehm) | Repeated loops of objectives, risk analysis, development, planning | Large projects with high technical risk |
| Unified Process (RUP) | Phases inception, elaboration, construction, transition, each iterative | Large object-oriented projects driven by use cases |
| Agile (Scrum, XP) | Short iterations, working software, continuous customer feedback | Small to medium teams, changing requirements |

**Scrum** has three roles (product owner, who owns and orders the **product backlog**; scrum master, who removes obstacles; and the developers), fixed-length **sprints** of one to four weeks, and four events (sprint planning, daily scrum, sprint review, sprint retrospective). **Extreme Programming** contributes engineering practices: pair programming, test-first development, continuous integration, refactoring, small releases and collective code ownership. Kung's **agile unified methodology** combines the two traditions: iterative, use-case-driven development with agile values.

The trade-off examiners want stated: plan-driven processes give predictability and documentation at the cost of slow response to change; agile processes respond to change at the cost of up-front predictability, and scale less easily to large or safety-critical systems.

## Requirements engineering

### Kinds of requirements

- **User requirements** are statements in natural language and diagrams for customers. **System requirements** are detailed, precise statements of what the system must do, often the basis of a contract.
- **Functional requirements** say what the system does ("the system shall let a librarian record a returned book").
- **Non-functional requirements** constrain how well or under what conditions: **product** requirements (performance, reliability, usability, security), **organizational** requirements (process standards, implementation language) and **external** requirements (legal, regulatory, ethical).

A non-functional requirement must be **verifiable**. "The system shall be easy to use" cannot be tested. "After two hours of training, a new clerk shall complete a checkout in under one minute, with no more than two errors per day" can. Useful metrics: response time, transactions per second, mean time to failure, availability (for example 99.9%), training time.

### The process

Requirements engineering cycles through **elicitation** (interviews, scenarios, use cases, observation or ethnography, prototypes), **specification** (natural language with a standard template, structured forms, use cases, user stories, models) and **validation**. Validation checks five properties: **validity** (it is what users need), **consistency** (no conflicts), **completeness**, **realism** (buildable within budget and technology) and **verifiability**. Techniques are requirements reviews, prototyping and writing test cases from the requirements. **Requirements management** tracks changes and keeps **traceability** from each requirement to the design and tests that realize it.

A **user story** has the form "As a *role*, I want *goal* so that *benefit*", with acceptance criteria. A **use case** names an actor's goal, a main success scenario as numbered steps, and **extensions** for alternatives and failures.

## Formal specification

A formal specification states behavior in mathematics so that it can be checked. The workhorse is the **contract**: for each operation, a **precondition** (what the caller must guarantee), a **postcondition** (what the operation guarantees afterward) and a class **invariant** (what is true of every object between operations). Model-based notations such as Z and B, and OCL constraints on UML models, are built from these pieces; state machines specify event-driven behavior.

**Worked example: a bounded stack of capacity $N$.**

- Invariant: $0 \le \text{size} \le N$.
- `push(x)`: pre $\text{size} < N$; post $\text{size}' = \text{size} + 1$ and $\text{top}' = x$, the rest unchanged.
- `pop()`: pre $\text{size} > 0$; post $\text{size}' = \text{size} - 1$ and the result is the old top.

Validation asks whether the specification says what the customer meant (should `push` on a full stack be forbidden, or should it drop the oldest item?). Verification asks whether the code meets the specification. An executable contract checks it at run time:

```python
class BoundedStack:
    """Contracts written as assertions: precondition first, postcondition after, invariant always."""

    def __init__(self, capacity):
        assert capacity > 0
        self.capacity, self.items = capacity, []
        self._check_invariant()

    def _check_invariant(self):
        assert 0 <= len(self.items) <= self.capacity

    def push(self, x):
        assert len(self.items) < self.capacity, "precondition: not full"
        old_size = len(self.items)
        self.items.append(x)
        assert len(self.items) == old_size + 1 and self.items[-1] == x, "postcondition"
        self._check_invariant()

    def pop(self):
        assert self.items, "precondition: not empty"
        old = list(self.items)
        result = self.items.pop()
        assert result == old[-1] and self.items == old[:-1], "postcondition"
        self._check_invariant()
        return result


def test_contracts():
    s = BoundedStack(2)
    s.push(1)
    s.push(2)
    assert s.pop() == 2
    s.push(3)
    try:
        s.push(4)                           # violates push's precondition
        assert False
    except AssertionError as e:
        assert "not full" in str(e)
```

## System modeling with UML

UML gives a standard notation for models. The diagrams exams use:

- **Use case diagram.** Actors (stick figures) outside the system boundary, use cases (ovals) inside. `<<include>>` means the base use case always uses the included one (both "Withdraw cash" and "Check balance" include "Authenticate"); `<<extend>>` means an optional or conditional addition ("Print receipt" extends "Withdraw cash"). The arrow for include points to the included case; for extend it points to the base case.
- **Class diagram.** Classes with attributes and operations; visibility `+` public, `-` private, `#` protected; relationships with **multiplicities** (`1`, `0..1`, `*`, `1..*`) at each end.
- **Sequence diagram.** Objects across the top, lifelines down, messages as arrows in time order, activation bars for active periods, dashed arrows for returns, and frames such as `alt` (choice) and `loop`.
- **State machine diagram.** States, transitions labeled `event [guard] / action`, an initial pseudostate and final states.
- **Activity diagram.** A flowchart with actions, decisions, and fork and join bars for parallel work.

<figure>
<svg viewBox="0 0 360 230" width="360" role="img" aria-label="UML class relationship notation in five rows. Association: Order to Item with multiplicities 1 and 0 or more. Aggregation: Team to Player with a hollow diamond at Team. Composition: House to Room with a filled diamond at House. Generalization: Student to Person with a hollow triangle at Person. Realization: Circle to Shape with a dashed line and a hollow triangle at Shape.">
  <g fill="none" stroke="currentColor" stroke-width="1.2">
    <rect x="10" y="12" width="64" height="26"/><rect x="180" y="12" width="64" height="26"/>
    <rect x="10" y="57" width="64" height="26"/><rect x="180" y="57" width="64" height="26"/>
    <rect x="10" y="102" width="64" height="26"/><rect x="180" y="102" width="64" height="26"/>
    <rect x="10" y="147" width="64" height="26"/><rect x="180" y="147" width="64" height="26"/>
    <rect x="10" y="192" width="64" height="26"/><rect x="180" y="192" width="64" height="26"/>
    <path d="M74 25 H180"/>
    <path d="M74 70 L86 64 L98 70 L86 76 Z M98 70 H180"/>
    <path d="M98 115 H180"/>
    <path d="M74 160 H166 M166 153 L180 160 L166 167 Z"/>
    <path d="M74 205 H166" stroke-dasharray="5 3"/><path d="M166 198 L180 205 L166 212 Z"/>
  </g>
  <path d="M74 115 L86 109 L98 115 L86 121 Z" fill="currentColor" stroke="currentColor"/>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="42" y="30">Order</text><text x="212" y="30">Item</text>
    <text x="42" y="75">Team</text><text x="212" y="75">Player</text>
    <text x="42" y="120">House</text><text x="212" y="120">Room</text>
    <text x="42" y="165">Student</text><text x="212" y="165">Person</text>
    <text x="42" y="210">Circle</text><text x="212" y="210">Shape</text>
    <text x="84" y="20">1</text><text x="164" y="20">0..*</text>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="start">
    <text x="252" y="30">association</text><text x="252" y="75">aggregation</text><text x="252" y="120">composition</text>
    <text x="252" y="165">generalization</text><text x="252" y="210">realization</text>
  </g>
</svg>
<figcaption>Class diagram relationships. A diamond sits at the whole: hollow for aggregation (parts can exist alone, a player outlives the team), filled for composition (parts die with the whole, a room does not outlive its house). A hollow triangle points at the more general type: a solid line for inheriting from a class, a dashed line for implementing an interface.</figcaption>
</figure>

**Word problem to class diagram.** Nouns become candidate classes or attributes, verbs become associations or operations, "is a" becomes generalization, and "has" or "consists of" becomes aggregation or composition. For "A library holds many books; each book has one or more authors; a member may borrow up to five copies; members are students or staff": `Library` 1 to `0..*` `Book` (aggregation or composition, depending on whether a book record outlives the library), `Book` `*` to `1..*` `Author`, `Member` 1 to `0..5` `Copy` (through a `Loan` association class that carries the due date), and `Student` and `Staff` generalize to `Member`.

## Architecture and design

### Architectural patterns

- **Layered:** each layer uses only the one below (presentation, business logic, data access). Easy to replace a layer; can be slow.
- **Client-server:** services on servers, used by clients over a network.
- **Repository:** components share one central data store (an IDE's project model, a database).
- **Pipe and filter:** data flows through a chain of independent transformations (compilers, Unix pipelines).
- **Model-view-controller (MVC):** the model holds data and rules, views display it, controllers turn user input into model changes; several views can show one model.

### Coupling, cohesion and SOLID

**Cohesion** measures how closely a module's parts belong together; **coupling** measures how much modules depend on each other. Aim for high cohesion and low coupling. From worst to best, cohesion runs coincidental, logical, temporal, procedural, communicational, sequential, functional; coupling runs content (one module edits another's internals), common (shared globals), control (passing a flag that steers the other's logic), stamp (passing a whole record when a field would do), data (passing only the needed values).

**SOLID:** **S**ingle responsibility (one reason to change), **O**pen/closed (extend without modifying), **L**iskov substitution (a subtype must work wherever its base type is expected; `Square extends Rectangle` with independent `setWidth` and `setHeight` violates it), **I**nterface segregation (small, specific interfaces), **D**ependency inversion (depend on abstractions, not concrete classes). The [main chapter](../systems-and-theory/software-engineering) explains each with examples.

### Design patterns

The Gang of Four patterns fall into three groups. Exams give a problem and ask which pattern fits:

| Problem | Pattern | Group |
|---|---|---|
| Exactly one shared instance (a configuration, a logger) | Singleton | Creational |
| Let subclasses decide which class to instantiate | Factory Method | Creational |
| Create families of related objects (a UI toolkit per platform) | Abstract Factory | Creational |
| Build a complex object step by step | Builder | Creational |
| Make an existing class fit an expected interface | Adapter | Structural |
| Treat single objects and groups uniformly (files and folders) | Composite | Structural |
| Add responsibilities at run time without subclassing | Decorator | Structural |
| One simple interface to a complex subsystem | Facade | Structural |
| A placeholder that controls access (lazy loading, remote object) | Proxy | Structural |
| Notify many dependents when one object changes | Observer | Behavioral |
| Swap an algorithm at run time | Strategy | Behavioral |
| Behavior changes with internal state | State | Behavioral |
| Turn a request into an object (undo, queues) | Command | Behavioral |
| Fix an algorithm's skeleton, let subclasses fill steps | Template Method | Behavioral |
| Walk a collection without exposing its structure | Iterator | Behavioral |

```java
public final class Config {                    // Singleton
    private static final Config INSTANCE = new Config();
    private Config() { }                       // no one else can construct it
    public static Config getInstance() { return INSTANCE; }
}
```

```python
class Subject:
    """Observer: the subject keeps a list of callbacks and calls each on every change."""

    def __init__(self):
        self._observers, self._state = [], None

    def attach(self, observer):
        self._observers.append(observer)

    def set_state(self, value):
        self._state = value
        for notify in self._observers:
            notify(value)


class File:
    def __init__(self, size):
        self.size_bytes = size

    def size(self):
        return self.size_bytes


class Folder:
    """Composite: a folder answers size() like a file, by asking its children."""

    def __init__(self, *children):
        self.children = list(children)

    def size(self):
        return sum(child.size() for child in self.children)


def bordered(render):
    """Decorator (the pattern): wrap an object's behavior without changing its class."""
    return lambda: "[" + render() + "]"


def test_patterns():
    log = []
    model = Subject()
    model.attach(lambda v: log.append(("chart", v)))
    model.attach(lambda v: log.append(("table", v)))
    model.set_state(42)
    assert log == [("chart", 42), ("table", 42)]
    tree = Folder(File(10), Folder(File(5), File(7)), File(3))
    assert tree.size() == 25
    plain = lambda: "text"
    assert bordered(bordered(plain))() == "[[text]]"
```

## Testing

### Levels and strategies

**Verification** asks "are we building the product right?" (does it meet its specification); **validation** asks "are we building the right product?" (does it meet the users' needs). **Inspections** (static: reading code and documents, no execution) find defects that testing misses, including in artifacts that cannot run; **testing** (dynamic) executes the code.

- **Unit** testing checks components in isolation; **integration** testing checks their interfaces; **system** testing checks the whole against requirements; **acceptance** testing is done with the customer (alpha at the developer's site, beta by real users).
- **Integration order.** **Top-down** starts from the main control module and needs **stubs** for lower modules not yet written; **bottom-up** starts from the leaves and needs **drivers** to call them; **big bang** integrates everything at once and makes faults hard to locate. **Regression testing** reruns old tests after a change.
- **Test-driven development** writes a failing test, then the code to pass it, then refactors.

### Black-box techniques

**Equivalence partitioning** splits inputs into classes the program should treat alike, valid and invalid, and picks one test from each. **Boundary value analysis** tests at and just beyond the edges of each class, where off-by-one errors live. For an integer age valid from 18 to 65: classes below 18, 18 to 65, above 65 (plus non-integers if the input is text); boundaries 17, 18, 65, 66 (some texts also add 19 and 64).

### White-box techniques and cyclomatic complexity

**Statement coverage** executes every statement; **branch (decision) coverage** takes every decision both ways and implies statement coverage; **path coverage** executes every path, which loops make infinite, so **basis path testing** covers a set of independent paths instead. The number of independent paths is McCabe's **cyclomatic complexity** of the control flow graph:

$$
V(G) = E - N + 2 = \text{number of binary decisions} + 1 = \text{number of regions of the planar graph}
$$

<figure>
<svg viewBox="0 0 360 215" width="360" role="img" aria-label="Control flow graph with seven nodes. Node 1 leads to decision node 2. Node 2 goes to the loop test 3 or the decision 5. Node 3 goes to the loop body 4, which returns to 3, or exits to 7. Node 5 goes to 6 or 7. Node 6 goes to 7.">
  <defs><marker id="cfg-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.3">
    <circle cx="180" cy="20" r="14"/><circle cx="180" cy="62" r="14"/><circle cx="110" cy="104" r="14"/><circle cx="50" cy="150" r="14"/>
    <circle cx="250" cy="104" r="14"/><circle cx="310" cy="150" r="14"/><circle cx="180" cy="194" r="14"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.2" marker-end="url(#cfg-arr)">
    <path d="M180 34 L180 47"/><path d="M168 69 L123 96"/><path d="M192 69 L237 96"/><path d="M99 113 L62 141"/>
    <path d="M119 115 L171 182"/><path d="M261 113 L298 141"/><path d="M241 115 L189 182"/><path d="M297 154 L194 189"/>
    <path d="M42 138 Q50 100 96 101"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="180" y="25">1</text><text x="180" y="67">2</text><text x="110" y="109">3</text><text x="50" y="155">4</text>
    <text x="250" y="109">5</text><text x="310" y="155">6</text><text x="180" y="199">7</text>
  </g>
</svg>
<figcaption>The control flow graph of the function below: 7 nodes and 9 edges (including the loop's back edge from 4 to 3), so V(G) = 9 − 7 + 2 = 4. Three decisions (nodes 2, 3 and 5) plus one gives the same answer.</figcaption>
</figure>

```c
int f(int x, int y) {
    int z = 0;                 /* 1 */
    if (x > 0) {               /* 2 */
        while (y > 0) {        /* 3 */
            z += x; y--;       /* 4 */
        }
    } else if (x < 0) {        /* 5 */
        z = -1;                /* 6 */
    }
    return z;                  /* 7 */
}
```

Four basis paths need four tests, for example $(x, y) = (1, 1)$, $(1, 0)$, $(-1, 0)$ and $(0, 0)$. Branch coverage needs only three: $(1, 1)$ takes the loop both ways in one run. Statement coverage needs two: $(1, 1)$ and $(-1, 0)$.

```python
def f_instrumented(x, y, hits):
    """The C function above, recording which branch outcomes run."""
    z = 0
    hits.add("1")
    if x > 0:
        hits.add("2T")
        while True:
            taken = y > 0
            hits.add("3T" if taken else "3F")
            if not taken:
                break
            z += x
            y -= 1
            hits.add("4")
    else:
        hits.add("2F")
        if x < 0:
            hits.add("5T")
            z = -1
            hits.add("6")
        else:
            hits.add("5F")
    hits.add("7")
    return z


def coverage(tests):
    hits = set()
    for x, y in tests:
        f_instrumented(x, y, hits)
    return hits


CFG_EDGES = [(1, 2), (2, 3), (2, 5), (3, 4), (4, 3), (3, 7), (5, 6), (5, 7), (6, 7)]


def test_coverage_and_complexity():
    nodes = {n for edge in CFG_EDGES for n in edge}
    assert len(CFG_EDGES) - len(nodes) + 2 == 4
    statements = {"1", "4", "6", "7"}
    branches = {"2T", "2F", "3T", "3F", "5T", "5F"}
    assert statements <= coverage([(1, 1), (-1, 0)])
    assert not branches <= coverage([(1, 1), (-1, 0)])               # 5F never taken
    assert branches <= coverage([(1, 1), (-1, 0), (0, 0)])
    assert [f_instrumented(*t, set()) for t in [(1, 1), (1, 0), (-1, 0), (0, 0)]] == [1, 0, -1, 0]
```

## Cost estimation

Estimates come from **expert judgment**, **analogy** with past projects, or **algorithmic models** that compute effort from a size measure and cost drivers. Two size measures:

- **Lines of code (LOC or KLOC).** Easy to count after the fact, hard to know beforehand, and dependent on language.
- **Function points (FP).** Count five kinds of user-visible function, weight each by complexity, then adjust. The standard weights (simple, average, complex) are: external inputs 3, 4, 6; external outputs 4, 5, 7; external inquiries 3, 4, 6; internal logical files 7, 10, 15; external interface files 5, 7, 10. The **value adjustment factor** is $VAF = 0.65 + 0.01 \sum F_i$, where the $F_i$ rate 14 general system characteristics from 0 to 5, so $VAF$ ranges from 0.65 to 1.35, and $FP = UFP \times VAF$.

**Basic COCOMO** (Boehm, 1981) estimates effort in person-months as $E = a \cdot \text{KLOC}^b$ and duration in months as $D = c \cdot E^d$:

| Mode | $a$ | $b$ | $c$ | $d$ |
|---|---|---|---|---|
| Organic (small team, familiar problem) | 2.4 | 1.05 | 2.5 | 0.38 |
| Semi-detached | 3.0 | 1.12 | 2.5 | 0.35 |
| Embedded (tight constraints) | 3.6 | 1.20 | 2.5 | 0.32 |

**Worked example.** An organic project of 32 KLOC: $E = 2.4 \times 32^{1.05} \approx 91.3$ person-months, $D = 2.5 \times 91.3^{0.38} \approx 13.9$ months, so about $91.3 / 13.9 \approx 6.6$ people on average. The exponent above 1 is the lesson: effort grows faster than size. Doubling the people does not halve the schedule.

**COCOMO II**, the version in Sommerville, computes $PM = A \times \text{Size}^B \times \prod EM_i$ with $A = 2.94$, size in KSLOC, $B = 0.91 + 0.01 \sum SF_j$ from five scale factors (precedentedness, development flexibility, architecture and risk resolution, team cohesion, process maturity), and effort multipliers $EM_i$ for product, platform, personnel and project attributes. It has submodels for early design (from function points) and post-architecture (with full cost drivers).

```python
FP_WEIGHTS = {"EI": (3, 4, 6), "EO": (4, 5, 7), "EQ": (3, 4, 6), "ILF": (7, 10, 15), "EIF": (5, 7, 10)}
COCOMO_BASIC = {"organic": (2.4, 1.05, 2.5, 0.38), "semi-detached": (3.0, 1.12, 2.5, 0.35),
                "embedded": (3.6, 1.20, 2.5, 0.32)}


def function_points(counts, total_degree_of_influence):
    """counts: {(kind, complexity_index): number}, complexity index 0 simple, 1 average, 2 complex."""
    ufp = sum(n * FP_WEIGHTS[kind][level] for (kind, level), n in counts.items())
    return ufp, ufp * (0.65 + 0.01 * total_degree_of_influence)


def basic_cocomo(kloc, mode="organic"):
    a, b, c, d = COCOMO_BASIC[mode]
    effort = a * kloc ** b
    duration = c * effort ** d
    return effort, duration, effort / duration


def cocomo2(ksloc, scale_factor_sum, multipliers=()):
    product = 1.0
    for m in multipliers:
        product *= m
    return 2.94 * ksloc ** (0.91 + 0.01 * scale_factor_sum) * product


def test_estimation():
    effort, duration, staff = basic_cocomo(32)
    assert round(effort, 1) == 91.3 and round(duration, 1) == 13.9 and round(staff, 1) == 6.6
    ufp, fp = function_points({("EI", 1): 10, ("EO", 1): 7, ("EQ", 1): 5, ("ILF", 1): 4, ("EIF", 1): 2}, 42)
    assert ufp == 149 and round(fp, 2) == 159.43
    assert round(cocomo2(50, 19)) == 217                    # B = 1.10
    assert cocomo2(50, 19, [1.2]) > cocomo2(50, 19)         # a cost driver above 1 raises effort
```

## Quality assurance and maintenance

**Quality assurance** defines and checks the process and standards that produce quality; **quality control** checks the products themselves. Its tools are standards (coding, documentation), **reviews and inspections** (a **Fagan inspection** has defined roles: moderator, author, reader, inspectors and recorder, and works from a checklist of common defects), and **metrics** (defect density, cyclomatic complexity, coupling, test coverage). Process maturity is assessed with the **CMMI** levels: 1 Initial (ad hoc), 2 Managed (projects are planned and tracked), 3 Defined (an organization-wide standard process), 4 Quantitatively managed (measured and statistically controlled), 5 Optimizing (continuous improvement). ISO 9001 is the general quality management standard.

**Maintenance** is most of a system's lifetime cost. Its kinds: **corrective** (fix defects), **adaptive** (fit a changed environment such as a new OS or law), **perfective** (add or improve features) and **preventive** (restructure to ease future change). **Lehman's laws** observe that a system in use must keep changing or become less useful, and that its complexity grows unless work is done to reduce it. **Refactoring** improves structure without changing behavior, protected by regression tests; **reengineering** restructures a legacy system wholesale. **Configuration management** keeps it all under control: version control, change requests, builds and releases.

## Common exam mistakes

- **Writing non-functional requirements that cannot be tested.** Give a measurable quantity and a condition.
- **Mixing up verification and validation.** Verification: built right (meets spec). Validation: right thing (meets needs).
- **Drawing the diamond at the part.** It goes at the whole.
- **Using composition when parts outlive the whole**, or aggregation when they cannot.
- **Pointing the generalization triangle at the subclass.** It points at the superclass.
- **Reversing include and extend.** Include is mandatory and points to the included case; extend is optional and points to the base case.
- **Matching Decorator and Adapter wrongly.** Both wrap; Adapter changes the interface, Decorator keeps it and adds behavior.
- **Claiming statement coverage implies branch coverage.** It is the other way round.
- **Counting a loop's back edge twice, or forgetting it**, when computing $E - N + 2$.
- **Forgetting the invalid classes** in equivalence partitioning, or testing only inside the boundaries.
- **Treating COCOMO effort as calendar time.** Effort is person-months; duration comes from the second formula.
- **Calling refactoring a perfective change.** It is preventive: behavior does not change.

## Explain it simply

Software engineering is everything that turns "I can code this" into "a team can deliver this, on time, and keep it working for years". First you find out what people actually need and write it down precisely enough to check. Then you draw the design, using standard pictures so everyone reads them the same way, and reuse proven solutions called design patterns. You test in layers, and you measure how thoroughly your tests reach every branch of the code. You estimate cost with formulas that remind you big projects cost more than proportionally more. After release, most of the work is keeping the system alive as the world around it changes.

**Analogy.** Building software is like building a house. Requirements are what the family needs, UML diagrams are the blueprints, design patterns are standard solutions like load-bearing walls, testing is the building inspection, COCOMO is the contractor's estimate, and maintenance is everything after move-in: fixing leaks, adding a room, meeting a new building code.

## Practice questions

A practice exam in the style of a CS 3354 exam. Work each on paper before opening the answers.

1. Which process model fits each project, and why? (a) A pacemaker controller with fixed, regulated requirements. (b) A startup's mobile app whose users are still unknown. (c) A large defense system with unproven technology.
2. Classify each as functional or non-functional (and give the kind): (a) The system shall email a receipt after each order. (b) Pages shall load within 2 seconds for 95% of requests. (c) The system shall comply with FERPA. (d) The system shall be written in Java. (e) Users shall be able to reset their password.
3. Rewrite "The system shall be reliable and fast" as verifiable requirements.
4. Write a use case for "Withdraw cash" at an ATM: actor, precondition, main success scenario and two extensions. Where do include and extend appear?
5. Draw (describe) a class diagram for: "A university has departments; each department offers courses; a course has one instructor and many enrolled students; students and instructors are people."
6. Give one example each of aggregation and composition, and explain the difference.
7. Draw a state machine for an online order: created, paid, shipped, delivered, and cancellation allowed before shipping.
8. Name the design pattern: (a) many charts update when a spreadsheet cell changes; (b) using a third-party payment class whose methods do not match your interface; (c) adding encryption and compression to a stream at run time; (d) treating files and folders uniformly; (e) choosing a route-finding algorithm at run time; (f) one simple interface to a home theater's many devices.
9. A class `ReportManager` computes report totals, formats them as PDF and saves them to the database. Which SOLID principle does it violate, and how would you fix it? Why does `Square extends Rectangle` often violate Liskov substitution?
10. Rank from worst to best: data coupling, content coupling, control coupling, common coupling. What kind of cohesion does a "Utilities" class of unrelated helpers have?
11. A field accepts a password of 8 to 20 characters. Give the equivalence classes and the boundary values to test.
12. Compute the cyclomatic complexity of the function `f` on this page in two ways, and list a basis set of test inputs.
13. For `f`, give minimal test sets for statement coverage and for branch coverage.
14. What is the difference between a stub and a driver? Which integration strategy needs each?
15. Use basic COCOMO to estimate effort, duration and average staffing for an organic project of 32 KLOC.
16. A system has 10 average external inputs, 7 average outputs, 5 average inquiries, 4 average internal files and 2 average external interface files. The 14 characteristics sum to 42. Compute UFP, VAF and FP.
17. Classify each maintenance task: (a) fixing a crash on empty input; (b) supporting a new version of the operating system; (c) adding export to CSV; (d) splitting a 2000-line class into smaller ones without changing behavior.
18. What distinguishes CMMI level 2 from level 3?
19. Distinguish verification from validation, and say why inspections find defects that testing cannot.
20. In Scrum, who orders the product backlog, what happens at the sprint review versus the retrospective, and what does XP add?

::: details Answers
1. (a) Waterfall or the V-model: requirements are stable and regulators expect documentation and planned verification. (b) Agile (Scrum) with incremental delivery: requirements will be discovered through user feedback. (c) Spiral: each loop begins with risk analysis, which suits unproven technology, and prototypes can retire risks early.
2. (a) Functional. (b) Non-functional, product (performance). (c) Non-functional, external (legal). (d) Non-functional, organizational (implementation). (e) Functional.
3. For example: "The system shall be available 99.9% of the time in each calendar month, excluding scheduled maintenance announced 48 hours ahead" and "95% of search requests shall return results within 2 seconds with 500 concurrent users." Each names a measurable quantity and the conditions.
4. Actor: bank customer. Precondition: the ATM is in service. Main scenario: 1 insert card, 2 enter PIN, 3 system validates PIN, 4 choose withdraw and amount, 5 system checks balance and cash on hand, 6 dispense cash, 7 return card, 8 debit the account. Extensions: 3a invalid PIN: re-prompt, keep the card after three failures; 5a insufficient funds: show a message and return to step 4. "Authenticate" is an included use case shared with "Check balance"; "Print receipt" extends "Withdraw cash".
5. `University` 1 composition `1..*` `Department`; `Department` 1 to `0..*` `Course`; `Course` `*` to 1 `Instructor`; `Course` `*` to `*` `Student` (an `Enrollment` association class can hold the grade); `Student` and `Instructor` generalize to `Person` with hollow triangles at `Person`.
6. Aggregation: a `Team` has `Player`s, who exist independently and can change teams. Composition: an `Invoice` has `LineItem`s, which have no meaning without it and are deleted with it. Composition means exclusive ownership and a shared lifetime.
7. States Created, Paid, Shipped, Delivered and Cancelled. Created to Paid on `pay`; Paid to Shipped on `ship`; Shipped to Delivered on `deliver`; Created to Cancelled and Paid to Cancelled on `cancel` (the latter with action `/ refund`); Delivered and Cancelled are final. There is no `cancel` transition from Shipped.
8. (a) Observer. (b) Adapter. (c) Decorator. (d) Composite. (e) Strategy. (f) Facade.
9. Single responsibility: it has three reasons to change (calculation rules, output format, storage). Split it into a calculator, a formatter and a repository. A `Square` must keep width and height equal, so code that sets a rectangle's width to 5 and height to 4 and expects area 20 breaks when given a square: the subtype cannot stand in for the base type.
10. Content, common, control, data (worst to best). Coincidental cohesion, the worst kind.
11. Classes: length below 8 (invalid), 8 to 20 (valid), above 20 (invalid), plus empty input. Boundary values: lengths 7, 8, 20 and 21 (optionally 9 and 19, and 0).
12. $E - N + 2 = 9 - 7 + 2 = 4$; decisions at nodes 2, 3 and 5 give $3 + 1 = 4$. Basis set: $(1, 1)$ path 1-2-3-4-3-7; $(1, 0)$ path 1-2-3-7; $(-1, 0)$ path 1-2-5-6-7; $(0, 0)$ path 1-2-5-7.
13. Statement: $(1, 1)$ and $(-1, 0)$. Branch: add $(0, 0)$ to take the `else if` false branch; $(1, 1)$ already takes the loop condition both ways.
14. A stub stands in for a called module that is not ready, returning canned answers; top-down integration needs stubs. A driver calls a module under test because its real caller is not ready; bottom-up integration needs drivers.
15. $E = 2.4 \times 32^{1.05} \approx 91.3$ person-months; $D = 2.5 \times 91.3^{0.38} \approx 13.9$ months; staff $\approx 91.3/13.9 \approx 6.6$ people.
16. $UFP = 10 \cdot 4 + 7 \cdot 5 + 5 \cdot 4 + 4 \cdot 10 + 2 \cdot 7 = 40 + 35 + 20 + 40 + 14 = 149$. $VAF = 0.65 + 0.42 = 1.07$. $FP = 149 \times 1.07 \approx 159.4$.
17. (a) Corrective. (b) Adaptive. (c) Perfective. (d) Preventive (refactoring).
18. At level 2 each project is planned, monitored and controlled, but projects may do it differently. At level 3 the organization has a defined, documented standard process that projects tailor, so practice is consistent across projects.
19. Verification checks the product against its specification; validation checks it against the users' real needs. Inspections read code and documents, so they work before anything runs, can examine requirements and designs, find several defects in one session without one failure masking others, and catch problems such as poor structure or missing cases that produce no test failure.
20. The product owner orders the backlog. The sprint review shows the increment to stakeholders and adapts the backlog (the product); the retrospective is the team's look at how it worked and how to improve (the process). XP adds engineering practices: pair programming, test-first development, continuous integration, refactoring and small releases.
:::

```python
def test_practice_answers():
    # Q11: boundary values for lengths 8 to 20.
    valid = lambda n: 8 <= n <= 20
    assert [valid(n) for n in (7, 8, 20, 21)] == [False, True, True, False]
    # Q12 and Q13 reuse the instrumented function.
    assert len(CFG_EDGES) - 7 + 2 == 4
    assert {"2T", "2F", "3T", "3F", "5T", "5F"} <= coverage([(1, 1), (-1, 0), (0, 0)])
    # Q15 and Q16.
    assert [round(v, 1) for v in basic_cocomo(32)] == [91.3, 13.9, 6.6]
    assert function_points({("EI", 1): 10, ("EO", 1): 7, ("EQ", 1): 5, ("ILF", 1): 4, ("EIF", 1): 2}, 42)[0] == 149
```

## Further reading

- [Software Engineering resources](https://software-engineering-book.com/) by Ian Sommerville. Free supporting chapters, slides and case studies for the course textbook (the book itself is not free).
- [The Scrum Guide](https://scrumguides.org/scrum-guide.html) by Ken Schwaber and Jeff Sutherland (CC BY-SA). The short official definition of Scrum's roles, events and artifacts.
- [Refactoring.Guru: design patterns](https://refactoring.guru/design-patterns) by Alexander Shvets. Free illustrated explanations of every Gang of Four pattern, with UML and code.
- [UML diagrams overview](https://www.uml-diagrams.org/) by Kirill Fakhroutdinov. Free reference for the notation of every UML diagram type.
- [SWEBOK, the Guide to the Software Engineering Body of Knowledge](https://www.computer.org/education/bodies-of-knowledge/software-engineering) from the IEEE Computer Society. Free download covering requirements, design, testing, maintenance, process and quality.
- [UT Dallas undergraduate catalog: CS 3354](https://catalog.utdallas.edu/2025/undergraduate/courses/cs3354). The official course description.
