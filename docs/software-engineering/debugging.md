---
title: "Debugging methodology"
description: "A systematic way to find the cause of a bug: reproduce, minimize, bisect, test hypotheses, fix the root cause and lock it in with a test."
reviewed: "2026-12-12"
---

# Debugging methodology

**Debugging** means locating the cause of wrong behavior in a program and fixing it. This chapter gives a systematic method: reproduce the bug, shrink it, bisect, test one hypothesis at a time, fix the root cause and keep a test that guards against its return.

## Where this fits

[Testing strategy and verification](./testing-and-verification) is about finding out *that* something is wrong. Debugging is finding out *why*. It is the activity where engineers lose the most time, and the difference between an hour and a week is rarely cleverness. It is method. People who debug well follow a loop that looks a lot like the scientific method, and they refuse to skip steps.

The method matters more with coding agents in the picture. An agent asked to "fix the bug" will happily change code until the symptom disappears, which is not the same as removing the cause. Knowing the method lets you direct that work and judge the result. This chapter uses the code-reading skills from [Code review and reading large codebases](./code-review-and-reading-code) and the history tools from [Git internals](./git-internals).

## What a bug is

A bug is a difference between what the program does and what you believe it does. The program is always doing exactly what its code says, so the defect is in the code and the *mistake* is in your mental model: somewhere, something you believe to be true is false.

That reframes debugging. You are not hunting through code. You are hunting for the false belief. Every step below is a way of checking beliefs against reality in an order that narrows the search fastest.

## The loop

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 640 170" width="640" role="img" aria-label="The debugging loop: reproduce, minimize, localize, hypothesize and test, fix the root cause, add a regression test. A failed hypothesis loops back to localize with new information.">
  <defs>
    <marker id="dbg-arrow" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0 0 L10 4 L0 8 z" fill="currentColor"/></marker>
  </defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="5" y="30" width="92" height="56" rx="6"/><rect x="113" y="30" width="92" height="56" rx="6"/>
    <rect x="221" y="30" width="92" height="56" rx="6"/><rect x="329" y="30" width="92" height="56" rx="6"/>
    <rect x="437" y="30" width="92" height="56" rx="6"/><rect x="545" y="30" width="92" height="56" rx="6"/>
    <path d="M97 58 L113 58" marker-end="url(#dbg-arrow)"/><path d="M205 58 L221 58" marker-end="url(#dbg-arrow)"/>
    <path d="M313 58 L329 58" marker-end="url(#dbg-arrow)"/><path d="M421 58 L437 58" marker-end="url(#dbg-arrow)"/>
    <path d="M529 58 L545 58" marker-end="url(#dbg-arrow)"/>
    <path d="M375 86 L375 125 L267 125 L267 86" marker-end="url(#dbg-arrow)" stroke-dasharray="6 4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="51" y="54">Reproduce</text><text x="159" y="54">Minimize</text><text x="267" y="54">Localize</text>
    <text x="375" y="54">Hypothesize</text><text x="483" y="54">Fix the</text><text x="591" y="54">Regression</text>
    <g font-size="12">
      <text x="51" y="72">on demand</text><text x="159" y="72">smallest case</text><text x="267" y="72">halve the space</text>
      <text x="375" y="72">predict, test</text><text x="483" y="72">root cause</text><text x="591" y="72">test</text>
      <text x="321" y="145">prediction wrong: you learned something, narrow again</text>
    </g>
  </g>
</svg>
</div>
<figcaption>The debugging loop. Most wasted time comes from jumping to "fix" from the far left.</figcaption>
</figure>

### 1. Reproduce it

You cannot fix what you cannot observe, and you cannot know you fixed it if you could not make it happen. Before anything else, get the failure to occur **on demand**.

- Collect the facts: exact input, exact error text and stack trace, version or commit, environment, time, what changed recently.
- Write the reproduction down as steps or, better, a script or failing test.
- If it is intermittent, find what raises the rate: more load, more iterations, a slower network, a particular data shape, a different seed. An intermittent bug that fails one time in three is workable. One in ten thousand is not, yet.

A failing automated test is the ideal reproduction. It is precise, repeatable, fast to re-run after each experiment, and it becomes the regression test at the end.

### 2. Minimize it

Shrink the reproduction until nothing can be removed without the failure disappearing. Remove input, remove configuration, remove steps, remove code. Each removal that keeps the failure tells you that part is irrelevant. Often the cause is obvious by the time the case is five lines long.

This can be automated. **Delta debugging** takes a failing input and a test that says whether a given input still fails, and systematically tries removing chunks:

```python
import math


def ddmin(items, still_fails):
    """Reduce a failing list to a smaller one that still fails (1-minimal: no single item can go)."""
    assert still_fails(items)
    n = 2                                            # number of chunks to split into
    while len(items) >= 2:
        size = math.ceil(len(items) / n)
        chunks = [items[i:i + size] for i in range(0, len(items), size)]
        for i in range(len(chunks)):
            rest = [x for j, chunk in enumerate(chunks) if j != i for x in chunk]
            if still_fails(rest):                    # the failure survives without chunk i
                items, n = rest, max(n - 1, 2)
                break
        else:
            if n >= len(items):                      # already trying single items: done
                break
            n = min(n * 2, len(items))               # look at finer pieces
    return items


def crashes(rows):
    """Stand-in for 'run the program on this input and see if it fails'."""
    return 3 in rows and 7 in rows                   # the bug needs both of these rows


report = list(range(1, 21))
assert ddmin(report, crashes) == [3, 7]              # 20 rows reduced to the 2 that matter
```

The same idea is what a property-based testing tool does when it shrinks a counterexample ([Testing strategy and verification](./testing-and-verification)).

### 3. Localize it: halve the search space

Now find *where*. The governing idea is binary search ([Binary search](../dsa/binary-search)): choose a check that splits the remaining possibilities roughly in half, and repeat. Twenty halvings narrow a million possibilities to one. There are three dimensions to cut along.

**In time: which change introduced it?** If it worked last month and fails today, the cause is in a commit between then and now. Test the middle commit. If it is good, the cause is later. If it is bad, earlier. `git bisect` automates this, and a thousand commits take about ten tests.

```python
def first_bad_commit(commits, is_bad):
    """commits are ordered oldest to newest; commits[0] is known good, commits[-1] known bad."""
    good, bad = 0, len(commits) - 1
    tested = 0
    while bad - good > 1:
        middle = (good + bad) // 2
        tested += 1
        if is_bad(commits[middle]):
            bad = middle                             # the culprit is here or earlier
        else:
            good = middle                            # the culprit is later
    return commits[bad], tested


history = [f"c{i:04d}" for i in range(1000)]
culprit, tests_run = first_bad_commit(history, is_bad=lambda c: c >= "c0613")
assert culprit == "c0613" and tests_run == 10        # about log2(1000) tests instead of 1000
```

This runs in $O(\log n)$ tests. The real command:

```bash
git bisect start
git bisect bad                 # the current commit fails
git bisect good v2.3.0         # this old version worked
# git checks out the midpoint; you test it and answer "git bisect good" or "git bisect bad"
git bisect run pytest tests/test_checkout.py::test_total     # or let a script answer for you
git bisect reset
```

Bisecting needs no understanding of the code at all, which makes it the best opening move in an unfamiliar codebase. It works best when commits are small and each one builds, another reason for the habits in [Code review and reading large codebases](./code-review-and-reading-code).

**In space: where in the pipeline does the data go wrong?** A request passes through stages. The input is right and the output is wrong, so some stage turns right into wrong. Inspect the data at the midpoint. If it is already wrong there, look upstream, otherwise downstream.

**In configuration: what differs?** "It works on my machine and fails in production" is a bisection problem too. List the differences (data, versions, environment variables, flags, load) and change half of them at a time.

### 4. Hypothesize, predict, test

When the area is small enough to reason about, switch to the scientific method:

1. **State a hypothesis** specific enough to be wrong. "The cache returns stale data because the key leaves out the user's locale." Not "something is off with the cache".
2. **Derive a prediction** that would be false if the hypothesis were false. "If so, two users with different locales requesting the same page in sequence will get the same response."
3. **Run the experiment.** Change one thing only.
4. **Believe the result.** If the prediction fails, the hypothesis is dead. Do not rescue it. You have still learned something, so go back and narrow further.

Rules that keep this honest:

- **Change one thing at a time.** Change three and you learn nothing from the outcome.
- **Write down what you tried and saw.** After an hour you will not remember, and you will repeat experiments. A text file is enough.
- **Check the plumbing first.** Is the code you are editing the code that is running? Is the test hitting the server you think? Did the build succeed? A surprising share of debugging time goes to experiments on the wrong binary.
- **Question the assumption you are most sure of.** The bug lives where you are not looking, and you are not looking where you are certain. "That function can't be the problem" should be verified, cheaply, with an assertion or a print.

### 5. Fix the root cause

Finding a line where changing something makes the symptom go away is not the end. Ask why the wrong state arose, and keep asking until you reach something that, once corrected, makes the problem impossible instead of merely absent. A null value crashed the formatter: add a null check there (symptom), or find out why a field that should never be null was null (cause)? The symptom patch leaves the real defect in place to surface somewhere else.

Then look sideways. A bug is usually an instance of a pattern. Search for the same mistake elsewhere: other callers of the same function, other places the same assumption is made.

### 6. Lock it in

- **Add a regression test** that fails without the fix and passes with it. Run it both ways to prove it. Without this you do not know that you fixed the bug, only that you stopped seeing it.
- **Remove the scaffolding**: debug prints, temporary flags, commented-out code.
- **Explain it in the commit message**: the symptom, the cause, why the fix is right. The next person to wonder about this code will find it through `git blame`.
- **Ask what would have caught it earlier.** A missing test, a type that allowed an invalid state, an absent log line, a confusing interface. Fixing that is how a team gets fewer bugs over time, not just one fewer.

## Reading the evidence

### Stack traces

A stack trace is the chain of function calls that was active when an exception was raised. In Python the most recent call is at the **bottom**, right above the exception type and message. Read it bottom-up:

1. The last line: what went wrong (`KeyError: 'total'`).
2. The frame just above: where it was raised.
3. Walk upward to the first frame that is **your** code, not a library's. That is usually where the wrong value was passed in.

```python
import traceback


def load_order(raw):
    return {"id": raw["id"], "total": raw["total"]}


def summarize(raw_orders):
    return sum(load_order(raw)["total"] for raw in raw_orders)


def capture_failure():
    try:
        summarize([{"id": 1, "total": 10}, {"id": 2}])       # the second record has no total
    except KeyError as err:
        frames = traceback.extract_tb(err.__traceback__)
        return repr(err), [frame.name for frame in frames]


error, call_chain = capture_failure()
assert error == "KeyError('total')"
assert call_chain[0] == "capture_failure" and call_chain[-1] == "load_order"     # outermost to innermost
assert "summarize" in call_chain
```

The trace says *where* it failed (`load_order`) and *what* was missing (`'total'`). It does not say *why* the record lacked the field. The place an error is raised is often far from where the bad value was created, so the next question is "where did this value come from?", and you trace the data backwards.

Two more reading skills. For chained exceptions ("During handling of the above exception, another exception occurred" or "The above exception was the direct cause"), the original problem is the **first** one printed. And read the message completely and literally. It frequently states the problem outright, and the urge to skim it and start guessing is strong.

### Logs

Logs are the record of what happened when you were not watching, and for production problems they are often all you have.

- **Start from the first error, not the last.** Later errors are usually consequences.
- **Follow one request.** A request or trace ID attached to every log line lets you pull the whole story of one failure out of interleaved output from thousands of requests.
- **Look at what changed around the time it started**: a deployment, a configuration change, a traffic spike, an expiring certificate.
- **Compare a failing case with a passing one.** The first point where their logs diverge is where to look.

Good logs are designed in advance: a level, a timestamp, an identifier, and the values needed to understand a decision, in a structured format that can be searched. Never log secrets or personal data ([Security fundamentals](./security-fundamentals)).

```python
import io
import logging


def demo_logging():
    stream = io.StringIO()
    log = logging.getLogger("checkout-demo")
    log.setLevel(logging.INFO)
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(levelname)s request=%(request_id)s %(message)s"))
    log.addHandler(handler)
    log.info("applying discount code=%s subtotal=%d", "SPRING", 4000, extra={"request_id": "r-81"})
    log.warning("discount exceeds subtotal, clamping to 0", extra={"request_id": "r-81"})
    log.removeHandler(handler)
    return stream.getvalue().splitlines()


assert demo_logging() == [
    "INFO request=r-81 applying discount code=SPRING subtotal=4000",
    "WARNING request=r-81 discount exceeds subtotal, clamping to 0",
]
```

[Structured logging](./observability#structured-logging) shows how to design logs that can answer these questions.

### Print statements and debuggers

Both are instruments for checking beliefs, and both are legitimate.

- **Print or log** when you want to see how a value evolves over many iterations, when timing matters, or when the problem is on a machine where you cannot attach a debugger. Print the thing your hypothesis is about, with a label.
- **A debugger** (`breakpoint()` in Python drops into `pdb`) when you want to stop at a moment and look around: inspect any variable, walk up the stack, evaluate expressions, step line by line. **Conditional breakpoints** stop only when a condition holds, such as the one iteration in a million where `total < 0`.
- **Assertions** state a belief permanently. An `assert` at the point where you *think* a value is always positive turns a silent wrong assumption into an immediate, located failure.

## Hard cases

- **Intermittent failures.** The usual causes are concurrency (a race, see [Locks, races and deadlocks](../concurrency-networking/locks-races-deadlocks)), dependence on time or dates, uncontrolled randomness, test order and shared state, and resource limits. Raise the failure rate first: loop the test, add load, insert delays that widen the suspected window. Log enough that one captured failure is diagnosable, since you may not get another.
- **Heisenbugs** vanish when you observe them, because a print statement or a debugger changes the timing. That disappearance is evidence in itself: it points to a race or to uninitialized state.
- **Bugs that only happen in production.** The difference is in data, scale, configuration or concurrency. Get the production input, or add instrumentation and wait, and prefer logs and metrics to guesswork.
- **Performance bugs.** Measure before theorizing. A profiler tells you where time actually goes, which is rarely where you expect ([Optimizing unfamiliar code](../dsa/optimizing-code)).
- **"It can't be the compiler."** It almost never is. Suspect your own code first, then your configuration, then your dependencies, and the platform last.

### When you are stuck

- **Explain it aloud**, to a colleague or to a rubber duck on your desk. Stating each step precisely forces you to notice the one you had not actually verified.
- **Take a break.** Fixation on a wrong theory is the usual reason for being stuck, and distance breaks it.
- **Re-read the error message** and re-check your reproduction.
- **Widen the bisection.** Go back to a known-good state and move forward in small steps.
- **Ask for help** with a prepared summary: what you expected, what happened, the minimal reproduction, what you have ruled out.

## Debugging with an agent

A coding agent can run experiments quickly, read many files and stay patient through tedious bisection. It also has characteristic weaknesses: it tends to accept the first plausible explanation, to patch where the error appears, and to keep modifying code until the visible check passes. Direct it with the method:

- **Give it the evidence**: the exact error, the reproduction steps, what changed recently. "It's broken" produces guessing.
- **Ask for the reproduction first.** A failing test that captures the bug, before any fix.
- **Ask for the cause before the cure.** "State your hypothesis and the evidence for it, then propose a fix" gives you something to check. A diff with no explanation does not.
- **Reject symptom patches.** Wrapping the failing line in `try`/`except`, adding a null check that hides a deeper inconsistency, special-casing the failing input, increasing a timeout, or editing the test are all ways of making the red go away. Ask "why was that value wrong in the first place?"
- **Verify independently.** Run the reproduction yourself without the fix and with it. Run the rest of the suite.
- **Watch for loops.** If the agent has tried several fixes without a new hypothesis, stop it. More attempts from the same wrong model will not help. Go back to localizing, and narrow the problem yourself.

The division of labor that works: the agent supplies speed in gathering evidence and running experiments, and you supply the insistence on a tested explanation.

## Common traps

- **Fixing before reproducing.** You change something, the bug does not appear this time, and you declare victory over an intermittent bug that is still there.
- **Changing several things at once.** Whatever happens, you cannot attribute it.
- **Guessing instead of bisecting.** An hour of theorizing where ten mechanical halving steps would have found it.
- **Stopping at the symptom.** The crash is gone and the corrupt data that caused it is still being produced.
- **Trusting "that part works".** Unverified certainty is where bugs hide.
- **Debugging the wrong thing.** Stale build, wrong branch, wrong environment, cached result.
- **Skimming the error message.**
- **No regression test.** The same bug returns in six months.
- **Leaving debug code behind.**
- **Blaming the tools first.**

## Explain it simply

Debugging is detective work, and the suspect is always something you believe that is not true. Good detectives do not guess a culprit and try to make the facts fit. First they make the crime happen again in front of them, so they can study it. Then they strip away everything that turns out not to matter. Then they narrow down where it happens by cutting the possibilities in half again and again: did it work last Tuesday, is the data still right at this point? When the area is small, they name a specific theory, work out what would have to be true if the theory were right, and check that. When they find the cause, they fix the cause itself and not just the mess it left, and they set a tripwire, a test, so that it can never quietly come back.

## Practice questions

1. Why is "reproduce the bug" the first step, and what makes a good reproduction?
2. What does minimizing a failing case accomplish? Describe how delta debugging does it automatically.
3. A feature worked in a release from 800 commits ago and fails now. How do you find the responsible commit, and about how many tests does it take?
4. Besides history, name two other dimensions along which you can bisect a bug.
5. What makes a hypothesis useful in debugging? Give a weak and a strong example for "the report shows the wrong total".
6. What is the difference between fixing a symptom and fixing a root cause? Give an example.
7. How do you read a Python stack trace, and what does it not tell you?
8. A test fails about one run in fifty. List likely causes and your first three moves.
9. An agent "fixes" a failing test by wrapping the failing call in `try`/`except` and returning a default. What is wrong with that, and what should you ask for?
10. What should happen after the fix is written, before the work is done?

::: details Answers
1. Without a reproduction you cannot study the failure or confirm that a change fixed it. A good one triggers the failure on demand, is minimal and fast, is written down exactly (ideally as an automated failing test) and records the environment and version.
2. It removes everything irrelevant, so that what remains points at the cause, and it makes each experiment faster. Delta debugging splits the failing input into chunks, tries removing each chunk, keeps any reduced input that still fails, and uses finer chunks when no removal works, until removing any single element makes the failure disappear.
3. Bisect: test the commit halfway between the last known good and first known bad, and keep the half that contains the change. `git bisect` automates it. About $\log_2 800$, so 10 tests.
4. In space: inspect the data at the midpoint of the pipeline or call chain to see whether it is already wrong. In configuration or environment: split the differences between a working and a failing setup. Also in input, by halving the failing input.
5. It must be specific and falsifiable, with a prediction you can test. Weak: "the totals logic is buggy". Strong: "refunded orders are being included, so the total for a customer with one paid 30 and one refunded 20 order will show 50 instead of 30".
6. A symptom fix stops the visible failure at the point where it appears. A root-cause fix removes what produced the bad state. Example: adding a null check where a formatter crashed is a symptom fix. Finding that an import job writes records without a required field, and fixing the job (and the bad records), is the root-cause fix.
7. From the bottom: the last line gives the exception type and message, the frame above it is where it was raised, and walking upward shows the chain of callers, of which the first frame in your own code is usually the most informative. It shows where the failure surfaced, not where the bad value originated or why.
8. Causes: a race condition, dependence on time or dates, unseeded randomness, test order or shared state, resource limits or timeouts. Moves: run it in a loop to measure and raise the failure rate, add logging so that a single failure captures enough state, and try to control one suspected factor at a time (fix the seed, run in isolation, widen the timing window with a delay).
9. It hides the failure instead of explaining it: the underlying defect remains, and the code now returns wrong data silently. Ask for a hypothesis about why the call fails, with evidence, a test that reproduces the real problem, and a fix at the cause.
10. Prove the regression test fails without the fix and passes with it, run the full suite, remove debugging scaffolding, search for the same mistake elsewhere, write a commit message explaining symptom and cause, and consider what would have caught the bug earlier.
:::

## Further reading

- [Pro Git, section 7.10: Debugging with Git](https://git-scm.com/book/en/v2/Git-Tools-Debugging-with-Git), by Scott Chacon and Ben Straub, CC BY-NC-SA 3.0. Covers `git blame` and `git bisect`.
- [Python documentation: `pdb`](https://docs.python.org/3/library/pdb.html), [`traceback`](https://docs.python.org/3/library/traceback.html), [`logging`](https://docs.python.org/3/library/logging.html) and the [Logging HOWTO](https://docs.python.org/3/howto/logging.html).
- Andreas Zeller, [The Debugging Book](https://www.debuggingbook.org/), free online under CC BY-NC-SA 4.0. Interactive chapters on delta debugging, tracing and automated fault localization.
- Andreas Zeller and Ralf Hildebrandt, "Simplifying and Isolating Failure-Inducing Input", IEEE Transactions on Software Engineering, 2002. The delta debugging paper.
- David J. Agans, [debuggingrules.com](https://debuggingrules.com/), the author's free summary of the nine rules from his book *Debugging*.
- Julia Evans, [blog posts on debugging](https://jvns.ca/juliasections/Debugging/), free, practical and full of concrete techniques.
