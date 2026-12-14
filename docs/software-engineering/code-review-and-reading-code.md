---
title: "Code review and reading large codebases"
description: "How to find your way around unfamiliar code, what to look for when reviewing a change, and the design principles that keep code maintainable."
reviewed: "2026-12-12"
---

# Code review and reading large codebases

**Code review** is reading someone else's change to find bugs and design problems before it merges. This chapter covers how to navigate an unfamiliar codebase quickly, what to look for in a review, and the design principles that keep code maintainable.

## Where this fits

Programmers have always read far more code than they write. With coding agents the ratio tilts further: producing a five-hundred-line change takes minutes, and somebody still has to understand it before it is merged. Reading, navigating and judging code is becoming the core of the job.

This chapter covers three connected skills. **Reading**: how to build an accurate mental model of a large codebase you did not write. **Reviewing**: how to examine a proposed change and decide whether it should go in. **Design judgment**: the principles that make code easy or hard to read and change, which is what a reviewer is ultimately protecting. It builds on [Writing specifications](./specifications) (a review asks whether the change meets its spec) and [Testing strategy and verification](./testing-and-verification) (tests are evidence a reviewer weighs). Object-oriented design and classic design patterns are in [Software engineering and object-oriented design](../systems-and-theory/software-engineering).

## Reading an unfamiliar codebase

### Do not read it like a book

A codebase of a hundred thousand lines cannot be read front to back, and trying is the most common mistake. Code is a graph, not a narrative. Read it the way you would explore a city: get a map, then walk one route with a purpose.

**Start with a question.** "How does a request to `/checkout` end up charging a card?" or "where is this error message produced?" A concrete question tells you which ninety-five percent of the code to ignore.

### Step 1: get it running

Clone it, install dependencies, run the tests, start the program. This proves your environment works before you change anything, and the setup instructions (or their absence) tell you about the project. A codebase you can run is one you can experiment on, and experiments answer questions faster than reading does.

### Step 2: build a map

Spend thirty minutes at high altitude before descending:

- **README and docs**, for the stated purpose and architecture.
- **The directory tree.** Names of top-level directories are the authors' own decomposition of the system.
- **Dependency manifests** (`pyproject.toml`, `package.json`, `go.mod`). They show the frameworks in use, which predict the structure: a web framework means routes and handlers, an ORM means models and migrations.
- **Entry points.** Where execution starts: a `main` function, the route table, CLI command definitions, job schedulers, event handlers. Everything else is reachable from these.
- **The data model.** Database schemas, core types and message formats. Data structures are more stable than code, and knowing them makes the code around them predictable.
- **Tests.** They are runnable examples of how each piece is meant to be used.
- **Build and CI configuration.** It shows how the project is checked and deployed.

### Step 3: follow one thread end to end

Pick one concrete behavior and trace it from the outside in: the HTTP route, the handler, the service function, the database query, the response. Write down each hop with its file and function. One complete trace teaches you the layering and conventions, and the next ten traces go quickly because the system repeats its own patterns.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 640 150" width="640" role="img" aria-label="Tracing one request through a codebase: entry point, handler, service logic, data access, external system. Note the file and function at each hop.">
  <defs>
    <marker id="cr-arrow" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0 0 L10 4 L0 8 z" fill="currentColor"/></marker>
  </defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="5" y="35" width="110" height="56" rx="6"/><rect x="135" y="35" width="110" height="56" rx="6"/>
    <rect x="265" y="35" width="110" height="56" rx="6"/><rect x="395" y="35" width="110" height="56" rx="6"/>
    <rect x="525" y="35" width="110" height="56" rx="6"/>
    <path d="M115 63 L135 63" marker-end="url(#cr-arrow)"/><path d="M245 63 L265 63" marker-end="url(#cr-arrow)"/>
    <path d="M375 63 L395 63" marker-end="url(#cr-arrow)"/><path d="M505 63 L525 63" marker-end="url(#cr-arrow)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="60" y="58">Entry point</text><text x="190" y="58">Handler</text><text x="320" y="58">Domain logic</text>
    <text x="450" y="58">Data access</text><text x="580" y="58">Database / API</text>
    <g font-size="12">
      <text x="60" y="78">route table</text><text x="190" y="78">parse, validate</text><text x="320" y="78">rules, decisions</text>
      <text x="450" y="78">queries</text><text x="580" y="78">side effects</text>
      <text x="320" y="124">search for a string the user sees to find the entry, then follow calls one hop at a time</text>
    </g>
  </g>
</svg>
</div>
<figcaption>One vertical slice through the system. Most applications have this shape, with different names for the layers.</figcaption>
</figure>

A reliable way to find the start of a thread is to **search for a string the user sees**: an error message, a button label, a URL path, a log line. Text is the easiest thing to search for, and it lands you in the code that produces the behavior.

### Step 4: use the tools

- **Text search** (`grep`, or the faster `ripgrep`): for strings, names and patterns across the whole repository.
- **Go to definition** and **find all references** in an editor with language support. "Who calls this?" and "what does this call?" are the two questions you ask most.
- **Version history**: `git log -- path` for how a file evolved, `git blame` for which commit last touched a line, and then the commit message and review discussion for *why*. History often explains code that looks strange (see [Git internals](./git-internals)).
- **The debugger.** Set a breakpoint where something interesting happens and look at the call stack: it is the exact path execution took to get there, with real values, including through dynamic dispatch that static reading cannot resolve.

When you cannot attach a debugger, a stack trace printed from inside the function does the same job:

```python
import traceback


def who_called_me():
    stack = traceback.extract_stack()[:-1]           # drop this helper's own frame
    return [frame.name for frame in stack[-3:]]      # the last three callers, outermost first


def handle_request():
    return validate_order()


def validate_order():
    return who_called_me()


assert handle_request()[-2:] == ["handle_request", "validate_order"]
```

Structure can also be extracted mechanically. Python's `ast` module parses source code into a tree, and a few lines build a **call graph**: which functions call which.

```python
import ast

SOURCE = '''
def main():
    config = load_config("app.toml")
    serve(config)

def load_config(path):
    return parse(read_file(path))

def read_file(path):
    return open(path).read()

def parse(text):
    return dict(line.split("=") for line in text.splitlines())

def serve(config):
    log("starting")

def log(message):
    print(message)

def legacy_export(data):
    log("exporting")
'''


def build_call_graph(source):
    tree = ast.parse(source)
    defined = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    graph = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            called = {n.func.id for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
            graph[node.name] = sorted(called & defined)          # keep calls to functions in this file
    return graph


def callers_of(graph, target):
    return sorted(fn for fn, callees in graph.items() if target in callees)


def reachable_from(graph, start):
    seen, stack = set(), [start]
    while stack:
        fn = stack.pop()
        if fn not in seen:
            seen.add(fn)
            stack.extend(graph[fn])
    return seen


graph = build_call_graph(SOURCE)
assert graph["load_config"] == ["parse", "read_file"]                    # what does it call?
assert callers_of(graph, "log") == ["legacy_export", "serve"]            # who calls it?
uncalled = sorted(fn for fn in graph if not callers_of(graph, fn))
assert uncalled == ["legacy_export", "main"]                             # entry points, or dead code
assert "legacy_export" not in reachable_from(graph, "main")              # nothing reaches it from main
```

That is depth-first search on a graph ([Graphs: BFS, DFS and grids](../dsa/graph-traversal)), and it is essentially what an editor's "call hierarchy" does. A function with no callers is either an entry point or dead code, and distinguishing the two is a typical thing to learn about a codebase.

### Step 5: trace the data

Control flow tells you what runs. Data flow tells you what matters. Pick one piece of data, such as a user's email address or an order total, and follow it: where does it **enter** the system, what **transforms** it, where is it **stored**, and where does it **leave**? Data-flow tracing finds the things reviewers and security auditors care most about: unvalidated input reaching a query, personal data reaching a log, a value computed in two places that can disagree.

### Step 6: confirm what you think you know

Reading produces beliefs, and some of them will be wrong. Test them:

- **Predict, then run.** "If I pass an empty cart, this returns 400." Try it.
- **Make a small change** and see whether the effect is what you expected. Add a log line, break something on purpose, watch which test fails.
- **Write it down.** A half-page note or a box-and-arrow sketch of what you found. Writing exposes gaps, and the note helps the next person.

### Reading with an AI assistant

An assistant that can search and read the repository is an excellent guide: ask it for the map, for where a behavior lives, or for a walkthrough of one flow. Treat its answers the way you treat a colleague's recollection:

- **Ask for file and line references,** and open them. A summary without a location cannot be checked.
- **Verify claims that matter** by reading the code or running it. Models produce fluent, confident descriptions of what code *probably* does, based on names and conventions, and are sometimes wrong about what it *actually* does.
- **Use it to go faster, not to skip understanding.** If you merge or build on code that neither you nor anyone on the team understands, you have taken on what [Designing agent workflows and guardrails](./agent-workflows) calls cognitive debt.

### Respect what you do not understand yet

When code looks pointless, the usual explanation is a requirement you have not discovered: a workaround for a bug in a dependency, a rare customer case, a race that happened once in production. The principle known as **Chesterton's fence** says: do not remove a fence until you know why it was put up. Check the history, look for a test that fails without it, ask. Then remove it if it truly is dead, with the reason in the commit message.

## Code review

A **code review** is a second person examining a change before it is merged. Its purposes, in rough order of value:

1. **Catch defects** the author could not see, because authors test what they thought of.
2. **Protect the design.** Keep the codebase coherent and the complexity under control over years.
3. **Spread knowledge.** At least two people now understand this code.
4. **Keep a shared standard,** which is what lets many people (and agents) work in one codebase.

It is not for catching formatting or style. A machine does that better.

### Automate everything a machine can check

<figure>
<svg viewBox="0 0 560 220" width="560" role="img" aria-label="Review layers. At the bottom, automated checks: formatting, linting, types, tests, security scanning. Above, human review: correctness and edge cases, then design and whether the change should exist at all.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="40" y="150" width="480" height="50" rx="6"/>
    <rect x="100" y="90" width="360" height="50" rx="6"/>
    <rect x="160" y="30" width="240" height="50" rx="6"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="280" y="50">Intent and design</text><text x="280" y="68" font-size="12">right problem, right place, right shape</text>
    <text x="280" y="110">Correctness and tests</text><text x="280" y="128" font-size="12">edge cases, errors, concurrency, evidence</text>
    <text x="280" y="170">Automated checks (CI)</text><text x="280" y="188" font-size="12">format, lint, types, tests, dependency and secret scanning</text>
    <text x="280" y="216" font-size="12">machines at the bottom, human attention saved for the top</text>
  </g>
</svg>
<figcaption>Human attention is the scarce resource in review. Spend it where machines cannot help.</figcaption>
</figure>

### What to look for, in order

Review top-down. There is no point polishing variable names in a change that should not exist.

**1. Intent.** Read the description first. What problem does this solve, and is it the right problem? Does the change do what it says, all of it, and nothing more? Unrelated changes in the same diff are a reason to ask for a split.

**2. Design.** Does it belong in this place? Does it fit the existing architecture or fight it? Is there a simpler way? Does it add a concept, dependency or configuration option that everyone must now carry? Is it more general than anything needs yet?

**3. Correctness.** Walk the logic against the cases the author may have skipped:

- empty, single, huge, duplicate, negative, null and malformed inputs,
- boundaries (off-by-one, inclusive or exclusive ranges),
- every failure path: what if this call raises, times out or returns nothing?
- concurrency: can two of these run at once ([Locks, races and deadlocks](../concurrency-networking/locks-races-deadlocks))?
- resources: is everything that is opened also closed, on every path?
- compatibility: does anything that calls this, stores this or reads this break?

**4. Tests.** Are there any? Do they test behavior or mirror the implementation? Would they fail if the code were wrong? Were existing tests changed, and is the reason sound?

**5. Security.** Is input from outside validated? Are authorization checks present on new paths? Any secrets, injection risks or sensitive data in logs? See [Security fundamentals](./security-fundamentals).

**6. Readability.** Could someone new follow this in six months? Are names accurate? Do comments explain *why* where the code cannot?

**7. Operations.** Database migrations and their rollback, feature flags, logging and metrics, performance on realistic data sizes.

### A worked review

Here is a small change as it might arrive.

```python
def total_spent(user_ids, fetch_orders, cache={}):
    results = {}
    for uid in user_ids:
        try:
            if uid in cache:
                orders = cache[uid]
            else:
                orders = fetch_orders(uid)
                cache[uid] = orders
            total = 0
            for o in orders:
                if o["status"] != "refunded":
                    total += o["amount"]
            results[uid] = total
        except:
            results[uid] = 0
    return results
```

It works on the happy path. A reviewer's comments, with severity marked:

- **Blocking: the mutable default argument.** `cache={}` is created once and shared by every call for the life of the process (see [References, copies and mutation](../python/references-and-copies)). Results never expire, so totals go stale, and the memory grows without bound.
- **Blocking: the bare `except`.** Any failure, including a network outage or a typo that raises `KeyError`, is reported as "this user spent 0". Wrong data that looks like right data is worse than an error.
- **Question: status handling.** Are `"cancelled"` and `"pending"` orders meant to count as spent? The description mentions only refunds.
- **Suggestion: one fetch per user.** For a thousand users this is a thousand round trips ([RPC and gRPC](../concurrency-networking/rpc-and-grpc)). Is there a batch endpoint?
- **Nit: names.** `o` and `uid` are fine in a short loop. `results` could say what it holds.

The revised version makes the cache explicit and owned by the caller, counts only a named set of statuses, and lets errors surface:

```python
COUNTED_STATUSES = {"paid", "shipped", "delivered"}


def order_total(orders):
    return sum(order["amount"] for order in orders if order["status"] in COUNTED_STATUSES)


def total_spent_by_user(user_ids, fetch_orders):
    """Map each user ID to the sum of their counted orders. Errors from fetch_orders propagate."""
    return {user_id: order_total(fetch_orders(user_id)) for user_id in user_ids}


def test_total_spent_by_user():
    orders = {
        1: [{"amount": 30, "status": "paid"}, {"amount": 20, "status": "refunded"}],
        2: [],
        3: [{"amount": 5, "status": "pending"}, {"amount": 7, "status": "delivered"}],
    }
    assert total_spent_by_user([1, 2, 3], orders.__getitem__) == {1: 30, 2: 0, 3: 7}


def test_fetch_errors_are_not_hidden():
    def failing_fetch(user_id):
        raise ConnectionError("orders service is down")
    try:
        total_spent_by_user([1], failing_fetch)
        raise AssertionError("expected the error to propagate")
    except ConnectionError:
        pass
```

The logic is now a pure function (`order_total`) that is trivial to test, separated from the fetching. If caching is needed, it goes in one visible place with an expiry policy, not hidden in a default argument.

### Being a good author

Most of review quality is decided before the reviewer opens the change.

- **Keep changes small.** A change of a few hundred lines gets a careful review. A change of several thousand gets a skim and an approval. Split large work into a sequence of small, independently correct steps.
- **One purpose per change.** Do not mix a refactor with a behavior change. The reviewer cannot tell which line changes are meant to alter behavior.
- **Write the description** that answers: what does this do, why, how was it tested, what should the reviewer look at hardest, and what is deliberately left out.
- **Review your own diff first.** Read it as a stranger would. You will catch leftover debug code and the thing you meant to fix.
- **Respond to every comment,** with a change or a reason.

### Being a good reviewer

- **Be prompt.** A change waiting for days costs more than most of the defects you will find.
- **Comment on the code, not the person.** "This will raise on an empty list" and not "you forgot the empty case".
- **Ask when unsure.** "What happens if `items` is empty?" is better than an assertion that may be wrong.
- **Say how much each comment matters.** Mark blocking problems, suggestions and nits differently, so the author knows what must change.
- **Explain the reason** and, when it helps, show the alternative.
- **Approve when it is good enough.** The standard is "this improves the codebase and has no known defects", not "this is how I would have written it".
- **Do not approve what you do not understand.** "Looks good to me" on code you could not explain is not a review.

### Reviewing changes written by an agent

The same principles apply, with the emphasis shifted:

- **The author has no stake and no memory.** An agent will not push back when asked to do something unwise, will not remember the convention you agreed last month unless it is written down, and will confidently do the wrong thing if the task was underspecified. More of the judgment falls on the reviewer.
- **Volume is the hazard.** It is easy to generate more code than anyone can review, and tempting to approve it because it looks competent. Keep agent changes as small as human ones, and send back anything too large to review properly.
- **Read the test changes first.** Deleted, skipped or weakened tests and assertions are the fastest signal that a check was satisfied instead of the requirement.
- **Check scope.** Compare the files touched with the task given.
- **Run it.** Check out the change and exercise the behavior yourself for anything that matters.
- **You are the accountable author.** If you submit or approve it, it is yours. The checklist in [Testing strategy and verification](./testing-and-verification) lists the specific things to look for.

A model can also serve as a *first* reviewer: it is tireless at spotting unhandled errors, inconsistent naming and missing tests. It is an addition to human review, not a replacement, and a second model's approval of a first model's code is weak evidence, since they can share blind spots.

## What makes code maintainable

Reading and reviewing both come back to one question: how hard is this code to understand and change? John Ousterhout's definition is the most useful one: **complexity is anything about the structure of a system that makes it hard to understand and modify.** It shows up as three symptoms:

- **Change amplification.** A simple change requires edits in many places.
- **Cognitive load.** You must hold a lot in your head to make a change safely.
- **Unknown unknowns.** It is not obvious what you need to know or which other code will be affected. This is the worst one, because you cannot guard against what you cannot see.

Complexity comes from two sources: **dependencies** (code that cannot be understood or changed in isolation) and **obscurity** (important information that is not obvious). The principles below are all ways to reduce one or the other.

### Hide information behind small interfaces

A module is anything with an interface and an implementation: a function, a class, a package, a service. A good module is **deep**: a small, simple interface in front of substantial functionality. Callers get a lot for learning a little. A **shallow** module has an interface nearly as complicated as what it hides, so it adds a name to learn without removing anything to think about.

```python
# Shallow: the caller must know the file format, the separator and the type conversions.
def read_lines(path):
    with open(path) as handle:
        return handle.read().splitlines()


# Deep: one call, one concept. The format, parsing and validation are hidden.
class Settings:
    def __init__(self, text):
        self._values = {}
        for number, line in enumerate(text.splitlines(), start=1):
            line = line.split("#", 1)[0].strip()             # comments and blank lines are a private detail
            if not line:
                continue
            if "=" not in line:
                raise ValueError(f"line {number}: expected key = value")
            key, value = (part.strip() for part in line.split("=", 1))
            self._values[key] = value

    def get_int(self, key, default):
        return int(self._values.get(key, default))


settings = Settings("# server\nport = 8080\n\nworkers=4  # per core\n")
assert settings.get_int("port", 80) == 8080 and settings.get_int("timeout", 30) == 30
```

If the file format changes to JSON, only `Settings` changes. Every caller is untouched, because none of them ever knew the format. That is **information hiding**: each design decision that might change is known to exactly one module.

### Low coupling, high cohesion

- **Coupling** is how much one module depends on the details of another. The less a module knows about others, the more freely each can change.
- **Cohesion** is how strongly the things inside a module belong together. A module should have one reason to exist and, as far as possible, one reason to change.

A quick test in review: to make this kind of change again, how many files would someone have to touch, and how would they know which ones?

### Keep dependencies pointing at stable things

Business logic should not depend directly on volatile details such as a specific database driver, HTTP client or vendor SDK. Let the core define the interface it needs, and have the detail implement it. This is the dependency injection used in [Testing strategy and verification](./testing-and-verification), and its benefits are the same thing seen from two sides: the code is testable because it is decoupled.

### Duplication and the wrong abstraction

"Don't repeat yourself" is about **knowledge**, not text: each fact or rule should have one authoritative home. Two pieces of code that look alike but represent different decisions should stay separate, because they will change for different reasons. Merging them creates coupling that later has to be pried apart with flags and special cases. A sensible rule is to tolerate duplication until the third occurrence shows you what the abstraction really is. A little duplication is cheaper than the wrong abstraction.

### Other principles worth keeping

- **Make it obvious.** Names that say what a thing is, consistent conventions, no surprises. Code should do what a reader would guess.
- **Prefer pure functions.** Output determined by input, no hidden state. They can be understood, tested and reused in isolation.
- **Build what is needed now** (YAGNI: you aren't gonna need it). Speculative generality is complexity paid for in advance, for a future that usually differs.
- **Make invalid states unrepresentable** ([Writing specifications](./specifications)).
- **Handle errors where something can be done about them,** and let them propagate visibly otherwise.
- **Comments explain why,** not what. The code already says what.
- **Leave it better.** Small cleanups alongside each change keep complexity from accumulating.

### Why this matters more with agents

An agent working in a codebase reads a limited amount of it, imitates the patterns it sees, and has no memory of the rest. Clean structure helps it exactly as it helps a new engineer: a deep module with a clear interface can be used without reading its insides, consistent conventions get extended consistently, and good tests give immediate feedback. Tangled code gets worse faster, because the agent reproduces the tangles at machine speed. Maintainability used to be about the humans of the future. It is now also about how well your tools can work today.

## Common traps

- **Reading linearly.** Starting at the first file and going down. Start from a question and follow a thread.
- **Trusting names and comments.** `validate_user` may do more, or less, than validate. Read the body or run it.
- **Believing a summary without checking it,** whether from a colleague, a document or a model.
- **Deleting what you do not understand.** Find out why it is there first.
- **Rubber-stamp approvals.** An approval on unread code turns review from a safeguard into a false signal.
- **Reviewing only the lines that changed.** The bug is often in what did not change but should have: the other caller, the missing migration, the test that was not added.
- **Style arguments in review.** Adopt a formatter and stop discussing it.
- **Giant changes.** Beyond a few hundred lines, review quality collapses.
- **Abstraction too early.** A general framework built from one example fits nothing well.

## Explain it simply

Getting to know a big codebase is like learning a new city. You do not walk every street. You look at a map, find the main roads, then follow one real journey from start to finish, and after a few journeys you know how the place works. Code review is having a second person look over a change before it becomes part of the shared work: first asking whether it is the right change at all, then whether it is correct in the awkward cases, then whether the next person will be able to understand it. And the reason both of those are hard or easy comes down to how the code is organized. Good code is like a well-run kitchen where every drawer holds one kind of thing and has a label, so that anyone, a new cook or a robot assistant, can find what they need and change one thing without breaking three others.

## Practice questions

1. You join a project with 200,000 lines of code and must fix a bug in the checkout flow. Describe your first hour.
2. Why is "search for a string the user sees" such an effective way into a codebase?
3. What can a debugger's call stack tell you that reading the source cannot?
4. What is Chesterton's fence, and how do you apply it to a strange-looking piece of code?
5. In what order should a reviewer consider intent, style, correctness and design? Why?
6. List four things an author can do to make a change easy to review.
7. In the worked review, why are the mutable default argument and the bare `except` blocking issues and not nits?
8. What changes, and what does not, when the change under review was written by an agent?
9. Define complexity in Ousterhout's sense and give its three symptoms.
10. What is a deep module? Give an example of a shallow one and say why it is a problem.
11. When is duplicating code better than sharing it?

::: details Answers
1. Get it building and its tests passing. Skim the README, directory layout, dependencies and entry points for a map. Reproduce the bug. Find the entry point for checkout by searching for its URL or a message it shows. Trace that one flow through handler, logic and data access, noting file and function at each hop, using go-to-definition and the debugger. Check `git log` and blame around the suspicious code. Confirm understanding with a small experiment before changing anything.
2. Text that reaches the user must be produced somewhere, strings are trivially searchable, and the hit lands in the code implementing that behavior, giving you a starting point to trace outward from.
3. The path execution actually took, with real argument values, through dynamic dispatch, callbacks, framework code and configuration-driven wiring that cannot be resolved by reading alone.
4. Do not remove something until you know why it was put there. Check the commit that introduced it and the discussion around it, look for a test that depends on it, ask the people involved. Remove it only when you can state the original reason and why it no longer applies.
5. Intent, then design, then correctness (with tests), then readability and style. Earlier levels can invalidate later ones: there is no value in polishing a change that solves the wrong problem or is in the wrong place. Style should be automated.
6. Keep it small. Give it one purpose (no refactor mixed with behavior change). Write a description covering what, why and how it was tested. Self-review the diff. Include tests. Point the reviewer at the risky parts.
7. They cause wrong behavior, not ugliness. The shared default cache makes results stale and leaks memory across calls. The bare `except` converts every failure into a plausible wrong value (zero), hiding outages and bugs. Both produce incorrect data silently.
8. Unchanged: the purpose of review, the order of concerns, the standard for approval, and your accountability for what you merge. Changed: the author will not question a poor task or remember unwritten conventions, the volume of code can exceed review capacity, gaming of checks (weakened tests, special cases) and scope creep are more likely, so the reviewer reads test changes first, checks scope, insists on small diffs and runs the change.
9. Anything about a system's structure that makes it hard to understand and modify. Symptoms: change amplification (one change needs many edits), cognitive load (much to keep in mind), unknown unknowns (not knowing what you need to know).
10. A module whose interface is much simpler than the functionality behind it, so callers gain a lot for little learning. A shallow example is a wrapper function that only forwards its arguments to another function with the same parameters: it adds a name and a hop and hides nothing, so readers must learn both.
11. When the similar code represents different decisions that will change for different reasons, or when you have too few examples to know the right abstraction. Sharing would couple unrelated things and later force flags and special cases into the shared code.
:::

## Further reading

- Google, [Engineering Practices Documentation: Code Review Developer Guide](https://google.github.io/eng-practices/review/), free under CC BY 3.0. "What to look for in a code review" and "The CL author's guide".
- Titus Winters, Tom Manshreck and Hyrum Wright (editors), [Software Engineering at Google](https://abseil.io/resources/swe-book), free to read online. The chapters on code review and on knowledge sharing.
- John Ousterhout, [Stanford CS 190 lecture notes](https://web.stanford.edu/~ouster/cgi-bin/cs190-winter18/index.php), free. The course behind his book *A Philosophy of Software Design*, covering complexity and deep modules.
- David Parnas, "On the Criteria To Be Used in Decomposing Systems into Modules", Communications of the ACM, 1972. The original statement of information hiding.
- Sandi Metz, [The Wrong Abstraction](https://sandimetz.com/blog/2016/1/20/the-wrong-abstraction), a short essay on duplication.
- [Python documentation: `ast`](https://docs.python.org/3/library/ast.html) and [`traceback`](https://docs.python.org/3/library/traceback.html).
- [ripgrep user guide](https://github.com/BurntSushi/ripgrep/blob/master/GUIDE.md).
