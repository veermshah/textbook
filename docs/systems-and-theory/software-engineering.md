---
title: "Software engineering and object-oriented design"
description: "Building software that lasts: life cycle models, requirements, object-oriented design, SOLID, design patterns, testing levels and version control."
---

# Software engineering and object-oriented design

## Where this fits

Writing a program that works once on your machine is programming. **Software engineering** is everything else needed when the program must keep working for years, be changed by people who did not write it, and be relied on by people who cannot read it.

One fact drives the whole field: **most of the cost of software comes after it first works.** Requirements change, bugs surface, people leave, and each change risks breaking something else. Almost every practice in this chapter is a way to keep the cost of the *next* change low.

This chapter maps to CS 3354 Software Engineering at UT Dallas: life cycle models, requirements engineering, design, testing, estimation, quality assurance and maintenance, plus the object-oriented design fundamentals that the design part relies on. It connects to [Unit testing in Python](../python/unit-testing) for the mechanics of writing tests, and to the [system design chapters](../system-design/fundamentals) for design at the scale of services instead of classes.

## Life cycle models

Every project does the same activities: work out what is needed (**requirements**), decide how to build it (**design**), build it (**implementation**), check it (**testing**), ship it (**deployment**) and keep it alive (**maintenance**). A **life cycle model** is a decision about how to order and repeat them.

### Waterfall

Do each activity once, in order, finishing one before starting the next. Each phase ends with a signed-off document.

It is easy to plan and to manage by contract. Its weakness is that working software, the only thing a customer can really evaluate, appears at the very end. A misunderstanding in the requirements is discovered months later, when it is most expensive to fix. Waterfall fits best when requirements are truly fixed and well understood, as in some regulated or hardware-bound projects.

### Iterative and agile

**Intuition.** You will misunderstand something. So shorten the time between making a decision and finding out whether it was right.

Iterative models build the system in small slices. Each iteration, usually one to four weeks, goes through all the activities and ends with working, tested software that someone can try. Feedback from each slice steers the next.

**Agile** is a family of iterative methods that share a set of values: working software over extensive documentation, collaboration with the customer over contract negotiation, and responding to change over following a fixed plan. **Scrum** is the most common concrete form:

- A **product backlog**: an ordered list of everything wanted, owned by a **product owner** who decides priority.
- **Sprints**: fixed-length iterations. In **sprint planning** the team pulls the top items it believes it can finish.
- A short **daily stand-up** to coordinate.
- A **sprint review** (show the result to stakeholders) and a **retrospective** (improve the process).

**Kanban** drops the fixed sprints: work flows continuously across a board, and the rule is to limit how many items are in progress at once.

| | Waterfall | Agile |
|---|---|---|
| Requirements | Fixed up front | Expected to change |
| Delivery | Once, at the end | Every iteration |
| Feedback | Late | Continuous |
| Risk | Discovered late | Discovered early |
| Suits | Stable, well-understood problems | Uncertain or evolving problems |

Agile is not "no planning" or "no design". It is planning and design done continuously in small amounts.

## Requirements

A requirement states what the system must do or how well it must do it. Getting requirements wrong is the most expensive kind of mistake, because everything downstream is built on them.

- **Functional requirements** describe behavior: "A user can reset their password by email."
- **Non-functional requirements** describe qualities: performance, availability, security, usability. "Search results appear within 300 ms for 95% of queries."

Good requirements are **testable**. "The system should be fast" cannot be verified. "95% of requests complete in under 300 ms at 1,000 requests per second" can.

Two common formats:

- A **user story**: "As a *role*, I want *capability* so that *benefit*." It is deliberately short, a reminder to have a conversation, and it comes with **acceptance criteria** that define done.
- A **use case**: a step-by-step description of an interaction between an actor and the system, including the main success path and the alternative and failure paths.

**Validation** asks "are we building the right thing?" (does it meet the user's real need). **Verification** asks "are we building the thing right?" (does it meet the specification). A system can pass every test and still be the wrong system.

## Object-oriented design

### The four ideas

Object-oriented programming organizes code around **objects** that bundle data with the operations on that data.

- **Encapsulation.** An object hides its internal state and exposes a small set of methods. Other code depends on the interface, so the internals can change freely. This is the idea that matters most.
- **Abstraction.** Expose what something does, not how. A caller uses `queue.put(item)` without knowing whether a list or a linked structure is underneath.
- **Inheritance.** A subclass reuses and extends a superclass. It models an "is-a" relationship.
- **Polymorphism.** Code written against a general type works with any specific type that implements it; the right method is chosen at run time.

### Coupling and cohesion

Two words describe most of what makes a design good or bad.

- **Cohesion** is how closely related the responsibilities inside one module are. High cohesion is good: the module does one thing.
- **Coupling** is how much one module depends on the details of another. Low coupling is good: a change in one place does not ripple outward.

Aim for **high cohesion and low coupling**. A change request should touch one module, and that module should not surprise its neighbors.

### Composition over inheritance

Inheritance is the strongest form of coupling: a subclass depends on the superclass's implementation, not only its interface, and is fixed at compile time. A useful test is the **Liskov substitution principle**: code that works with the base class must keep working when handed any subclass. The classic failure is making `Square` a subclass of `Rectangle`. A rectangle lets you set width and height independently and a square cannot, so code that sets a rectangle's width and expects the height to stay the same breaks when given a square.

When the relationship is "has-a" or "uses-a" rather than a true "is-a", prefer **composition**: give the object a reference to a helper object and delegate to it. The helper can be swapped at run time, which is exactly what several design patterns do.

### SOLID

Five guidelines that summarize the above:

| | Principle | In one line |
|---|---|---|
| S | Single responsibility | A class should have one reason to change |
| O | Open/closed | Add behavior by adding code, not by editing code that works |
| L | Liskov substitution | A subclass must be usable anywhere its base class is |
| I | Interface segregation | Many small interfaces beat one large one |
| D | Dependency inversion | Depend on abstractions, not on concrete classes |

They are heuristics, not laws. Applying them everywhere produces needless layers; apply them where change is actually expected.

Each principle is shown with runnable before-and-after code in [Low-level and object-oriented design](../system-design/low-level-design#solid-with-concrete-examples).

### UML in brief

**UML** is a diagram notation for designs. Two diagram types cover most use: a **class diagram** shows classes with their attributes and methods and the relationships between them (inheritance, association, composition), and a **sequence diagram** shows the order of messages between objects for one scenario. Treat them as a communication tool, usually on a whiteboard, not as a deliverable.

## Design patterns

A **design pattern** is a named, reusable solution to a design problem that keeps recurring. The value is as much in the name as in the solution: "use a strategy here" communicates a whole structure in three words. Patterns fall into three groups: **creational** (how objects get made), **structural** (how they are composed) and **behavioral** (how they interact). A handful covers most of what comes up.

[Low-level and object-oriented design](../system-design/low-level-design) applies these patterns to six worked designs.

### Strategy

**Problem.** One operation has several interchangeable algorithms, and you are tempted to write a growing `if`/`elif` chain that selects among them.

**Solution.** Put each algorithm behind a common interface and hand the chosen one to the object that needs it. Adding an algorithm then means adding a class or function, not editing the chain. This is the open/closed principle and composition over inheritance in one move.

```python
class Cart:
    def __init__(self, pricing):
        self.pricing = pricing                 # the strategy: any callable from subtotal to total
        self.items = []

    def add(self, price):
        self.items.append(price)

    def total(self):
        return self.pricing(sum(self.items))


def regular(subtotal):
    return subtotal


def ten_percent_off(subtotal):
    return subtotal * 0.9


def free_shipping_over_50(subtotal):
    return subtotal if subtotal >= 50 else subtotal + 5


def test_strategy():
    for pricing, expected in [(regular, 40), (ten_percent_off, 36), (free_shipping_over_50, 45)]:
        cart = Cart(pricing)
        cart.add(30)
        cart.add(10)
        assert cart.total() == expected
```

In languages with first-class functions, a strategy is often just a function, as here. In a class-based language the same design is drawn as a UML class diagram:

<figure>
<svg viewBox="0 0 360 200" width="360" role="img" aria-label="UML class diagram of the strategy pattern. Cart has a pricing field and a total method, and uses the Pricing interface. Three classes, Regular, TenOff and FreeShip, implement Pricing.">
  <defs>
    <marker id="uml-tri" markerWidth="12" markerHeight="12" refX="11" refY="6" orient="auto"><path d="M0 0 L11 6 L0 12 z" fill="none" stroke="currentColor"/></marker>
    <marker id="uml-open" markerWidth="10" markerHeight="10" refX="9" refY="5" orient="auto"><path d="M0 0 L9 5 L0 10" fill="none" stroke="currentColor"/></marker>
  </defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="8" y="50" width="110" height="78"/><path d="M8 74 h110 M8 101 h110"/>
    <rect x="190" y="12" width="160" height="62"/><path d="M190 52 h160"/>
    <rect x="150" y="150" width="64" height="34"/><rect x="221" y="150" width="64" height="34"/><rect x="292" y="150" width="64" height="34"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.2">
    <path d="M118 70 L188 50" marker-end="url(#uml-open)"/>
    <path d="M182 150 L250 76 M253 150 L268 76 M324 150 L286 76" stroke-dasharray="5 3" marker-end="url(#uml-tri)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="63" y="67">Cart</text><text x="63" y="92">pricing</text><text x="63" y="119">total()</text>
    <text x="270" y="30">«interface»</text><text x="270" y="46">Pricing</text><text x="270" y="68">apply(subtotal)</text>
    <text x="182" y="172">Regular</text><text x="253" y="172">TenOff</text><text x="324" y="172">FreeShip</text>
    <text x="146" y="48">uses</text>
  </g>
</svg>
<figcaption>The strategy pattern in UML. Cart depends only on the Pricing interface (open arrow). Each concrete pricing rule implements it (dashed line, hollow triangle). Adding a fourth rule means adding a class; Cart does not change, which is the open/closed principle at work.</figcaption>
</figure>

### Observer

**Problem.** When one object changes, several others need to react, and the first should not have to know who they are.

**Solution.** The **subject** keeps a list of **observers** and notifies each one when something happens. Observers subscribe and unsubscribe themselves. The subject depends only on the shape of the callback. Event handlers in user interfaces and publish-subscribe messaging are this pattern at different scales.

```python
class Subject:
    def __init__(self):
        self._observers = []

    def subscribe(self, callback):
        self._observers.append(callback)

    def notify(self, event):
        for callback in self._observers:
            callback(event)


def test_observer():
    emails, audit_log = [], []
    orders = Subject()
    orders.subscribe(lambda order: emails.append(f"receipt for {order}"))
    orders.subscribe(audit_log.append)
    orders.notify("order-17")
    assert emails == ["receipt for order-17"] and audit_log == ["order-17"]
    # Adding a third reaction later needs no change to Subject or to the code that calls notify.
```

### Others worth recognizing

- **Factory method.** Create objects through a function or method instead of calling a constructor directly, so the caller does not depend on the concrete class.
- **Singleton.** Guarantee exactly one instance of a class. It is easy to overuse: a singleton is a global variable with extra steps, and it makes testing harder.
- **Adapter.** Wrap an object to give it the interface that other code expects. Used when integrating a library you cannot change.
- **Decorator.** Wrap an object to add behavior while keeping the same interface. Python's `@decorator` syntax applies the idea to functions. Python's `@` syntax is explained in [Python language features](../python/language-features#decorators).
- **Iterator.** Give sequential access to a collection without exposing its structure. Python's `for` loop is built on it.
- **Model-view-controller (MVC).** An architectural pattern that separates data and rules (model), presentation (view), and input handling (controller), so that each can change without the others.

The usual mistake with patterns is reaching for them too early. A pattern adds indirection, and indirection has a cost. Introduce one when the problem it solves has actually shown up.

## Testing

Testing shows the presence of bugs; it cannot prove their absence. Its engineering purpose is different and more practical: **tests make change safe.** A codebase with good tests can be refactored with confidence. One without them calcifies, because nobody dares touch it.

### Levels

| Level | Checks | Speed | Who breaks it |
|---|---|---|---|
| Unit | One function or class in isolation | Milliseconds | A logic error in that unit |
| Integration | Several units, or a unit plus a real database or API | Seconds | Mismatched assumptions between parts |
| System (end-to-end) | The whole application through its real interface | Minutes | Configuration, deployment, real workflows |
| Acceptance | Whether it does what the customer asked for | Varies | A misunderstood requirement |

The **test pyramid** says to have many unit tests, fewer integration tests and only a few end-to-end tests. Unit tests are fast and point at the exact failure; end-to-end tests are slow, break for unrelated reasons, and tell you only that something somewhere is wrong.

### Choosing test cases

- **Black-box testing** derives cases from the specification, ignoring the code. Two techniques do most of the work. **Equivalence partitioning** splits inputs into groups that should behave alike and tests one from each. **Boundary value analysis** tests at the edges of those groups, where off-by-one errors live: for a field accepting 1 to 100, try 0, 1, 100 and 101.
- **White-box testing** derives cases from the code's structure, aiming to exercise every statement or every branch. **Coverage** measures how much was exercised. Low coverage proves that code is untested. High coverage does not prove it is well tested, since a test can execute a line without checking its result.

Other terms to know: **regression testing** reruns old tests after every change to catch things that used to work; **test-driven development (TDD)** writes a failing test first, then the code to pass it, then cleans up; **mocks and stubs** stand in for slow or external dependencies. The mechanics are in [Unit testing in Python](../python/unit-testing).

## Version control and team workflow

A **version control system** records every change to the code, with who made it and why, and lets many people work in parallel. **Git** is the standard. Its model:

- A **commit** is a snapshot of the whole project plus a pointer to its parent commit. History is a graph of commits.
- A **branch** is a movable name pointing at a commit. Creating one is cheap.
- **Merging** combines two lines of history. A **conflict** occurs when both changed the same lines, and a person resolves it.
- A **remote** is a copy of the repository elsewhere, usually on a hosting service. `push` and `pull` synchronize.

A typical team workflow:

1. Create a short-lived branch for one change.
2. Commit small, coherent steps with messages that say why.
3. Open a **pull request**. Automated checks run and a teammate does a **code review**.
4. Merge into the main branch.

**Continuous integration (CI)** automatically builds the code and runs the tests on every push, so a breaking change is caught within minutes by a machine instead of days later by a person. **Continuous delivery** extends that pipeline to produce a release that is always ready to deploy. Code review catches defects, but its larger value is spreading knowledge of the codebase across the team.

## Estimation, quality and maintenance

**Estimation** is hard because software work is discovery: the unknowns are found by doing it. Common approaches:

- **Relative sizing.** Agile teams assign **story points** by comparing each item with ones already done, then measure **velocity** (points finished per sprint) and forecast from it. People are much better at "this is about twice that" than at absolute hours.
- **Algorithmic models** such as COCOMO estimate effort from program size and project characteristics. The useful lesson from them is that effort grows faster than linearly with size.
- **Brooks's law:** adding people to a late project makes it later. New people take time to become productive and take time from those who train them, and the number of communication paths among $n$ people grows as $n(n-1)/2$.

**Technical debt** is the accumulated cost of shortcuts: code that works but is hard to change. Like financial debt it can be worth taking on deliberately to meet a deadline, and it charges interest on every later change until it is paid down by **refactoring**, which is improving the internal structure of code without changing its behavior. Refactoring is safe only with tests.

**Maintenance** is most of a system's life and comes in four kinds: **corrective** (fixing bugs), **adaptive** (keeping up with a changing environment such as a new operating system or API version), **perfective** (new features and improvements) and **preventive** (reducing future risk).

## Common traps

- **Treating agile as no design or no documentation.** It is less up front and more as you go, not none.
- **Vague requirements.** If you cannot write a test for it, it is not yet a requirement.
- **Inheritance for code reuse alone.** If the subclass is not truly a kind of the base class, use composition.
- **Patterns everywhere.** Every pattern adds indirection. Use one when it removes a real problem.
- **Chasing coverage numbers.** Coverage measures what ran, not what was checked.
- **Only end-to-end tests.** They are slow and flaky and do not localize failures.
- **Huge pull requests.** Reviewers skim them. Small changes get real review.
- **Confusing verification with validation.** Passing all tests does not mean the right product was built.

## Explain it simply

Anyone can stack a few boards into a garden shed. Building a tower that hundreds of people work in, that gets renovated every year, and that must never fall down is a different activity, even though both involve hammers. Software engineering is the second activity. Its concern is less "does the code work today?" and more "can a stranger safely change it next year?".

So the field is mostly about habits that keep change cheap: find out what people need before building, build in small pieces and show them early, organize code so that each part has one job and hides its details, write automatic checks that shout when something breaks, and keep a full history of every change.

**Analogy.** Good object-oriented design is like the electrical sockets in a house. Every appliance has the same plug, and the wall does not care whether a lamp or a toaster is on the other end. You can swap appliances without rewiring the house, and the electrician can redo the wiring without touching your toaster, because both sides only depend on the shape of the socket. That socket is an interface. Tests are the circuit breakers: they trip the moment something goes wrong, long before the house catches fire.

## Practice questions

1. Why does working software appear late in waterfall, and why is that a risk?
2. What happens in a Scrum sprint, and what are the product backlog and the retrospective?
3. Give one functional and one non-functional requirement for a ride-sharing app. What makes a requirement testable?
4. What is the difference between verification and validation?
5. Define coupling and cohesion. Which combination do you want?
6. Why is `Square extends Rectangle` a violation of the Liskov substitution principle?
7. What problem does the strategy pattern solve? How does it relate to the open/closed principle?
8. What is the test pyramid and why is it shaped that way?
9. For an input field that accepts ages 18 to 65, which values would boundary value analysis test?
10. Why is 100% line coverage not proof that code is correct?
11. What does continuous integration do?
12. What is technical debt, and what is refactoring?

::: details Answers
1. Each phase is completed once, in order, so nothing runs until implementation and testing near the end. Misunderstood requirements are discovered only then, when changing them is most expensive.
2. The team plans a small set of backlog items, builds and tests them over one to four weeks with daily coordination, and demonstrates working software at the end. The product backlog is the prioritized list of all desired work. The retrospective is the meeting where the team improves its own process.
3. Functional: "A rider can request a ride from their current location." Non-functional: "A driver is matched within 10 seconds for 95% of requests." A requirement is testable if there is an objective check that says whether it is met.
4. Verification checks that the product meets its specification. Validation checks that the product meets the users' actual needs.
5. Coupling is how much modules depend on each other's details; cohesion is how focused a module's responsibilities are. You want low coupling and high cohesion.
6. Code written for `Rectangle` may set the width and assume the height is unchanged. A `Square` must change both, so substituting it breaks that code.
7. It replaces a conditional that chooses among interchangeable algorithms with objects or functions that share an interface, one of which is passed in. New behavior is added by writing a new strategy, without modifying existing code, which is the open/closed principle.
8. Many fast unit tests at the base, fewer integration tests, and a small number of end-to-end tests at the top. Lower-level tests are faster, more reliable and point to the exact fault.
9. 17, 18, 65 and 66 (and often a typical value such as 40).
10. Coverage only shows that each line was executed. A test may run a line without asserting anything about its result, and it says nothing about missing code paths or untested input combinations.
11. It automatically builds the project and runs the test suite on every change pushed to the shared repository, so integration problems are detected immediately.
12. Technical debt is the future cost created by expedient design or code choices that make later changes harder. Refactoring is restructuring code to improve its design without changing its behavior, which pays that debt down.
:::

## Further reading

- [MIT OpenCourseWare 6.031 Software Construction](https://web.mit.edu/6.031/www/sp22/) course readings. Free notes on specifications, testing, abstraction and version control.
- [Pro Git](https://git-scm.com/book/en/v2) by Scott Chacon and Ben Straub (Creative Commons). The standard free book on Git.
- [Refactoring.Guru: Design Patterns](https://refactoring.guru/design-patterns). Free illustrated catalog of the classic patterns with examples in many languages.
- [Manifesto for Agile Software Development](https://agilemanifesto.org/) and [The Scrum Guide](https://scrumguides.org/scrum-guide.html). The short primary sources.
- [Software Engineering at Google](https://abseil.io/resources/swe-book) by Winters, Manshreck and Wright. Free to read online; strong chapters on testing, code review and version control.
- [Martin Fowler: Test Pyramid](https://martinfowler.com/bliki/TestPyramid.html) and [Technical Debt](https://martinfowler.com/bliki/TechnicalDebt.html). Short articles on two ideas used above.
