---
title: "Coding interviews: process and communication"
description: "A short guide to coding interviews: what is scored, a 45-minute timeline, a seven-step routine for any problem, and how to think out loud."
---

# Coding interviews: process and communication

A **coding interview** is a timed work sample: you solve an algorithm problem while explaining your thinking to an interviewer. This appendix covers what is scored, how to use the time, and a routine that works on any problem.

## Where this fits

The rest of this book is about knowing things. This appendix is about showing what you know in 45 minutes with someone watching. A coding interview is a work sample: the interviewer watches you solve a small problem and uses that to guess what working with you is like. The knowledge comes from [Python, in depth](../python/references-and-copies) and [data structures and algorithms](../dsa/big-o). This page covers the process.

## What is scored

Most rubrics cover four areas:

| Area | What it looks like in the room |
|---|---|
| Problem solving | Clarifying questions, examples, comparing approaches, stating complexity |
| Coding | Clean, correct code at a steady pace |
| Verification | Tracing an example, testing edge cases, fixing your own bugs |
| Communication | Explaining before coding, narrating decisions, using hints well |

A correct solution is only part of one row. A silent candidate with perfect code gives the interviewer little to write. A candidate who reaches a working brute force, explains why it is slow and gets most of the way to the better approach often passes.

## A 45-minute timeline

| Minutes | Stage | Goal |
|---|---|---|
| 0 to 5 | Introductions | Short and friendly |
| 5 to 10 | Understand | Restate, ask questions, work an example by hand |
| 10 to 15 | Plan | Brute force, then a better approach with complexity. Get agreement |
| 15 to 30 | Code | Write the solution while narrating |
| 30 to 38 | Verify | Trace an example, test edge cases, fix bugs |
| 38 to 45 | Wrap up | Follow-ups, then your questions |

The most common failure is skipping the first two stages. Typing immediately feels fast and is slow, because you discover the hard part in the middle of your code.

## The routine

Use the same steps every time so that process costs no thought.

1. **Restate and clarify.** Ask what would change the solution: input size, value ranges (negatives, zero, duplicates, empty), guarantees (sorted, exactly one answer), output format, and whether you may modify the input.
2. **Work an example by hand.** A small, non-trivial one. Keep it for tracing later.
3. **State a brute force** and its complexity. It proves you understand the problem, gives a fallback, and usually reveals the repeated work a better solution removes.
4. **Improve it.** Use the checklist in [Optimizing unfamiliar code](../dsa/optimizing-code): complexity budget, repeated work, pointless work, data structure, shrink the input, change the algorithm. State time and space before writing.
5. **Get agreement, then code.** "Does this approach sound good?" Write the signature and loop structure first, use meaningful names, and stub fiddly helpers to fill in later.
6. **Verify.** Trace your example line by line, test edge cases (empty, one element, all equal, largest input), and reread loops for off-by-one errors. Announce bugs you find. Finding your own bug counts in your favor.
7. **Analyze and discuss.** Final time and space complexity, and what you would do with more time.

### The routine on one problem

Problem: given a list of integers and a target, return the indices of two numbers that add up to the target.

- **Clarify.** Can an element be used twice? Always exactly one answer? How long is the list? Say: no, yes, up to 100,000.
- **Example.** `[3, 8, 11, 5]` with target 13 gives indices 1 and 3.
- **Brute force.** Every pair: $O(n^2)$, about 5 billion pairs here. Too slow.
- **Improve.** For each `x`, the question is whether `target - x` was already seen. A hash map answers that in $O(1)$ on average: $O(n)$ time, $O(n)$ space.

```python
def two_sum(nums, target):
    """Return indices (i, j) with i < j and nums[i] + nums[j] == target, or None."""
    seen = {}  # value -> index
    for j, x in enumerate(nums):
        need = target - x
        if need in seen:
            return (seen[need], j)
        seen[x] = j
    return None


def test_two_sum():
    assert two_sum([3, 8, 11, 5], 13) == (1, 3)
    assert two_sum([4, 4], 8) == (0, 1)       # equal values work: look up before storing
    assert two_sum([4], 8) is None            # may not reuse one element
    assert two_sum([], 1) is None
```

- **Verify.** Trace the example: 3 is stored, 8 is stored, 11 is stored, then 5 needs 8, which was seen at index 1. Edge cases are in the test above.

## Thinking out loud

The test of good communication: at any moment, could the interviewer say what you are doing and why? They need your decisions, not every thought.

| Stage | Say something like |
|---|---|
| Understanding | "So I merge overlapping intervals and return the merged list. Can the input be unsorted? Do [1,2] and [2,3] count as overlapping?" |
| Planning | "Sort by start, then sweep once and extend the current interval while the next one overlaps. $O(n \log n)$ time." |
| Tradeoffs | "A set gives $O(1)$ lookups for $O(n)$ memory. Sorting in place saves memory but costs $O(n \log n)$. I will use the set unless memory matters." |
| Coding | One sentence of intent per block: "Now the main loop: either the interval overlaps the last result and I extend it, or I append it." |
| Going quiet | "Let me concentrate on these indices for a moment." |
| Finishing | Two sentences: the approach, the complexity, what you would improve. |

Narrate intent, not syntax. "For i in range n" is not information. "I scan left to right keeping the smallest price so far" is.

## Hints, being stuck and mistakes

- **Hints are part of the interview.** Stop typing, repeat the hint in your own words, and connect it to your work. Ignoring or arguing with a hint is a red flag. If you do not understand it, ask a specific question.
- **When stuck, name the obstacle.** "I have an $O(n^2)$ approach and I am looking for the repeated work" gives the interviewer something to respond to. Then go back to the example, try the standard tools one at a time (sort, hash map, two pointers, stack, binary search, graph, DP), or solve a simpler version first.
- **When the clock is against you,** write the brute force. Working slow code beats unfinished fast code.
- **When you are wrong, say so plainly.** "Correction: `in` on a list is linear, so this is quadratic. I will switch to a set." Never bluff about complexity.

## Formats

- **Online assessment.** Automated, hidden tests. Read the constraints; they reveal the intended complexity.
- **Phone or video screen.** One or two problems in a shared editor, often without running code. Write your example and plan as comments so you both see them.
- **Onsite loop.** Several rounds: coding, [system design](../system-design/interview-framework), [behavioral](./behavioral-interviews), and for ML roles, ML fundamentals or [ML system design](../system-design/ml-system-design).
- **AI-assisted rounds.** See [AI-assisted coding interviews](./ai-assisted-interviews).

## Common traps

- Coding before understanding the problem.
- Silence, especially when stuck.
- Skipping the brute force and having no fallback.
- Saying "looks right" instead of testing.
- Over-engineering a 30-line problem.
- Rushing the final summary, which is when the interviewer writes notes.

## Explain it simply

An interview is not a quiz with one right answer. It is a short demo of how you work. So do what a good teammate does: make sure you understand the task, say your plan before you build, build it in small clear steps, and check it before you call it done. Keep talking enough that the other person always knows what you are doing and why.

## Practice questions

1. Name the four areas most rubrics score.
2. Why state a brute force even when you already see the optimal solution?
3. What should you ask about the input before designing an algorithm?
4. What is the difference between narrating intent and narrating syntax?
5. You have used 25 of 45 minutes and the optimal idea is not working. What do you do?
6. The interviewer asks "what if the array were sorted?" mid-explanation. What is happening?

::: details Answers
1. Problem solving, coding, verification and communication.
2. It proves understanding, gives a working fallback, sets a complexity baseline, and usually exposes the repeated work that the better solution removes.
3. Size, value range, guarantees such as sortedness, the output format, and whether the input may be modified.
4. Intent explains the purpose of a block of code. Syntax just reads the code aloud and tells the listener nothing new.
5. Say so, write the brute force so there is working code, then improve it if time remains.
6. It is a hint toward an approach that depends on order, such as two pointers or binary search. Use it and say how it changes the plan.
:::

## Further reading

- [Tech Interview Handbook](https://www.techinterviewhandbook.org/coding-interview-techniques/) by Yangshun Tay (MIT license): techniques, a cheatsheet and grading rubrics. It helped shape what this page covers.
- [Problems to know by heart](../dsa/problems-to-know): the practice list for the routine above.
