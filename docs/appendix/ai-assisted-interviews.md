---
title: "AI-assisted coding interviews"
description: "How to work with an AI assistant in a coding interview: decide the approach yourself, make narrow requests, and verify everything with tests."
---

# AI-assisted coding interviews

In an **AI-assisted coding interview** you may use an AI assistant while you extend or debug a small codebase. The skill being tested is directing the assistant: choosing the approach yourself, asking for narrow changes and verifying every result.

## Where this fits

Some companies now run coding rounds where an AI assistant is allowed or even required. The problem is usually larger than a classic algorithm puzzle: extend a small codebase, fix a bug, or build a feature in an hour. Everything in [Coding interviews: process and communication](./coding-interviews) still applies. You still clarify, plan, communicate and verify. What changes is where the points are. Typing speed is worth nothing when a model can type for you. Judgment is worth everything: knowing what to build, breaking it into pieces, and proving the result is correct.

This chapter gives a working method with three rules:

1. **Decide the approach yourself.**
2. **Make narrow requests.**
3. **Verify with tests.**

## What the interviewer is looking for

In an AI-assisted round the interviewer is asking: if we give this person powerful tools, do they stay in control of the work? Signals they look for:

| Strong signal | Weak signal |
|---|---|
| You explain the design before any code is generated | You paste the whole problem into the assistant and wait |
| You ask for small, specific pieces | You ask for "the solution" |
| You read the generated code and can explain every line | You accept code you cannot explain |
| You write or request tests and run them | You assume it works because it looks right |
| You catch a wrong or over-complicated suggestion | You follow the assistant into a dead end |
| You know the complexity of what was generated | You cannot say how it scales |

The assistant is treated like a fast junior teammate. You are responsible for everything it writes.

## Rule 1: decide the approach yourself

Before you ask for anything, do the same thinking as in a normal interview:

- Restate the problem and clarify requirements.
- Work a small example by hand.
- Choose the data structures and the algorithm, and state the complexity.
- Sketch the pieces: which functions exist, what each takes and returns.

Say this out loud to the interviewer. Only then involve the assistant.

Why this order matters:

- **You can only judge output if you know what you wanted.** Without a plan, any plausible code looks fine.
- **Models tend to produce a reasonable-looking first idea, not necessarily the right one for your constraints.** If the input size demands $O(n \log n)$ and the model writes a clean $O(n^2)$ loop, you have to be the one who notices. The [complexity budget](../dsa/optimizing-code) is yours to enforce.
- **The design is what is being graded.** If the model made the design decisions, the interviewer has learned nothing about you.

It is fine to use the assistant as a sounding board during planning, for example "what are the tradeoffs between a heap and a sorted list here?" Make the decision yourself and say why.

## Rule 2: make narrow requests

A narrow request names one small piece with a clear contract. Compare:

| Broad request | Narrow request |
|---|---|
| "Solve this problem." | "Write `merge_intervals(intervals)`. Input: list of `[start, end]` pairs, unsorted. Sort by start, then sweep once and merge overlaps where `next.start <= current.end`. Return a new list. Do not modify the input." |
| "Make it faster." | "`find_user` scans the whole list on every call. Build a dict from user id to user once in `__init__` and use it in `find_user`." |
| "Add tests." | "Write pytest tests for `merge_intervals` covering: empty list, one interval, touching intervals like [1,2] and [2,3], fully nested intervals, and unsorted input." |
| "Fix the bug." | "`parse_line` raises IndexError on blank lines. Return `None` for a line that is empty after stripping, and add a test for it." |

Narrow requests work better for four reasons:

1. **Small outputs are easy to review.** You can read 15 lines carefully. You cannot read 200.
2. **Errors stay local.** If one piece is wrong, you fix one piece.
3. **You keep the architecture.** The assistant fills in functions inside a structure you chose.
4. **It shows the interviewer how you decompose problems**, which is a core engineering skill.

A good request includes the function name and signature, the input and output format, the algorithm you want, the edge-case behavior, and constraints such as "no external libraries" or "must be $O(n)$".

## Rule 3: verify with tests

Generated code is a draft. Treat it as unverified until it passes tests that you chose.

1. **Read it first.** Check that it does what you asked, that you can explain every line, and that the complexity is what you planned. Watch for invented library functions, unhandled edge cases and silent changes to code you did not ask it to touch.
2. **Decide the test cases yourself.** The edge cases come from your understanding of the problem: empty input, a single element, duplicates, boundaries, the largest input. You can ask the assistant to type the tests, but you choose what is tested.
3. **Run the tests.** Actually run them. If they fail, read the failure before asking for a fix.
4. **Check the tests too.** A generated test can be wrong, or can assert whatever the code happens to do. Compute at least one expected value by hand.

[Unit testing in Python](../python/unit-testing) covers writing tests quickly.

## A worked example

Task: "Given a list of log lines of the form `timestamp user_id action`, return the user ids of the top `k` users by number of actions. Break ties by smaller user id."

**Decide the approach (you, out loud).** "I will count actions per user with a `Counter`, then pick the top `k`. Sorting all users by `(-count, user_id)` is $O(u \log u)$ for $u$ users, which is fine. If $u$ were huge and $k$ small I would use a heap for $O(u \log k)$. Blank or malformed lines get skipped. I will split it into `count_actions(lines)` and `top_users(counts, k)`."

**Narrow request 1.** "Write `count_actions(lines)` returning a `Counter` mapping user id to the number of lines for that user. Each line is `timestamp user_id action` separated by whitespace. Skip lines that do not have exactly three fields."

**Narrow request 2.** "Write `top_users(counts, k)` returning a list of the `k` user ids with the highest counts, ties broken by smaller user id as a string comparison. If there are fewer than `k` users, return all of them."

The result, after reading and adjusting it:

```python
from collections import Counter


def count_actions(lines):
    counts = Counter()
    for line in lines:
        fields = line.split()
        if len(fields) != 3:
            continue                    # skip blank or malformed lines
        _, user_id, _ = fields
        counts[user_id] += 1
    return counts


def top_users(counts, k):
    ranked = sorted(counts, key=lambda user: (-counts[user], user))
    return ranked[:k]
```

**Verify (you choose the cases).** Normal case, a tie, malformed lines, `k` larger than the number of users, `k = 0`, and empty input.

```python
def test_top_users():
    lines = [
        "100 bob login",
        "101 alice login",
        "102 bob click",
        "",                       # blank
        "103 carol",              # malformed: two fields
        "104 alice click",
        "105 dave click",
    ]
    counts = count_actions(lines)
    assert counts == {"bob": 2, "alice": 2, "dave": 1}
    assert top_users(counts, 1) == ["alice"]            # tie broken by smaller id
    assert top_users(counts, 2) == ["alice", "bob"]
    assert top_users(counts, 10) == ["alice", "bob", "dave"]
    assert top_users(counts, 0) == []
    assert top_users(count_actions([]), 3) == []
```

During review you should be able to answer follow-ups without the assistant: "What is the complexity?" "What if `k` is tiny and there are 100 million users?" (use `heapq.nsmallest(k, counts, key=...)`, covered in [Heaps and top-k](../dsa/heaps)). "What if ids are numeric?" (the tie-break compares strings, so `"10" < "9"`; convert to `int` if ids are numbers).

## When the assistant is wrong

It will be, sometimes. Typical failure modes:

- **Plausible but wrong logic,** especially off-by-one errors and boundary conditions.
- **Ignoring a constraint** you stated, such as complexity or "do not modify the input".
- **Inventing APIs:** calling a method or parameter that does not exist.
- **Over-engineering:** classes and options nobody asked for.
- **Fixing a failing test by weakening the test** instead of fixing the code.
- **Editing unrelated code** as a side effect.

When this happens, do not ask the same broad question again and hope. Find the specific problem yourself, then either fix it by hand or make an even narrower request that names the bug. Catching a wrong suggestion and explaining why it is wrong is one of the best signals you can give in this kind of round.

## Common traps

- **Delegating the thinking.** If you could not have solved it without the assistant, the interviewer will find out in the follow-up questions.
- **Going silent while the model works.** Keep narrating: what you asked for, why, and what you are checking.
- **Accepting code you have not read.** You own every line.
- **Skipping tests because the code looks right.** Looking right is what generated code does best.
- **Arguing with the model in a loop.** After two failed attempts, take over and write it yourself.
- **Pasting secrets or private code** into a tool where that is not allowed. In a real job this matters even more than in an interview.

## Explain it simply

Treat the assistant like a fast junior teammate who types well and is sometimes confidently wrong. You decide what to build and how. You hand it small, clearly specified pieces. You read what comes back and test it against cases you chose. If you could not explain or defend a line, it does not go in.

## Practice questions

1. What are the three rules of this chapter?
2. Why decide the approach before involving the assistant?
3. Rewrite the request "write the code to dedupe the records" as a narrow request.
4. Who should choose the test cases, and why?
5. The assistant's code passes your tests but uses a nested loop over an input of up to a million items. What do you do?
6. Name three common ways generated code goes wrong.

::: details Answers
1. Decide the approach yourself, make narrow requests, verify with tests.
2. You can only evaluate output against a plan, models do not know your constraints unless you enforce them, and the design decisions are what the interviewer is grading.
3. For example: "Write `dedupe(records)` where each record is a dict with an `email` key. Keep the first record for each email, compared case-insensitively, and preserve the original order. Return a new list. $O(n)$ time using a set of seen emails."
4. You. The edge cases come from understanding the problem, and tests chosen by the same model that wrote the code tend to share its blind spots.
5. Reject it on complexity grounds: a million squared is far over budget. State the target complexity and ask for, or write, a specific better approach such as a hash map or sorting.
6. Any three of: subtle logic errors at boundaries, ignoring a stated constraint, inventing APIs, over-engineering, weakening tests to make them pass, editing unrelated code.
:::

## Further reading

- [Python documentation: `collections.Counter`](https://docs.python.org/3/library/collections.html#collections.Counter). The tool used in the worked example.
- [pytest documentation: getting started](https://docs.pytest.org/en/stable/getting-started.html). For running the tests you ask for.
- [Evaluating agents, safety and prompt injection](../agents/evaluation-and-safety) explains why model output should be treated as untrusted until checked.
