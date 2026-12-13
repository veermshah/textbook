---
title: "How coding interviews work"
description: "What a coding interview actually measures, the usual 45-minute timeline, and a step-by-step routine for solving a problem in front of an interviewer."
---

# How coding interviews work

## Where this fits

This is the first chapter because it sets the rules of the game. The rest of the book teaches data structures, algorithms, math and machine learning. None of it helps if you spend 40 minutes silently writing a solution to the wrong problem. A coding interview is a work sample: the interviewer watches you solve a small problem and uses what they see to guess what working with you would be like. Once you know what they are looking for, every later chapter has a clear purpose.

## What the interviewer is scoring

Most companies ask interviewers to write feedback against a rubric. The exact words vary, but the rubric almost always covers four things:

| Area | What it means | What it looks like in the room |
|---|---|---|
| Problem solving | Can you get from a vague problem to a correct approach? | Asking clarifying questions, trying examples, comparing approaches, giving complexity |
| Coding | Can you turn the approach into working code? | Clean, correct code at a steady pace, using the language well |
| Verification | Do you check your own work? | Tracing an example, testing edge cases, finding and fixing your own bugs |
| Communication | Can someone follow your thinking? | Explaining before coding, narrating decisions, responding well to hints |

Two things follow from this table.

First, a correct solution is only part of one row. A candidate who silently produces perfect code gives the interviewer nothing to write for communication, and little for problem solving.

Second, you can score well without a perfect solution. A candidate who reaches a working brute force, explains why it is slow, and gets most of the way to the better approach often passes.

## The usual timeline

A typical round is 45 minutes with one or two problems. A workable budget for one problem:

| Minutes | Stage | Goal |
|---|---|---|
| 0 to 5 | Introductions | Short and friendly. Do not spend ten minutes on your background. |
| 5 to 10 | Understand | Restate the problem, ask questions, work an example by hand |
| 10 to 15 | Plan | Describe a brute force, then a better approach, with complexity. Get agreement. |
| 15 to 30 | Code | Write the solution while narrating |
| 30 to 38 | Verify | Trace an example, test edge cases, fix bugs |
| 38 to 45 | Wrap up | Follow-up questions, then your questions for the interviewer |

The most common way to fail is to skip the first two stages. It feels fast to start typing right away. It is slow, because you discover the hard part of the problem in the middle of your code.

## A routine for every problem

Use the same steps every time so that you do not have to think about process under stress.

### 1. Restate and clarify

Say the problem back in your own words. Then ask the questions that change the solution:

- **Input size.** How large can the input get? This decides which complexities are acceptable (see [Optimizing unfamiliar code](./optimizing-code)).
- **Value range.** Negative numbers? Zero? Duplicates? Empty input? Unicode or only lowercase letters?
- **Output.** Return the value, the indices, or all solutions? What if there is no answer? Does order matter?
- **Guarantees.** Is the input sorted? Is there always exactly one answer?
- **Mutation.** May I modify the input?

### 2. Work an example by hand

Take a small input, not the trivial one, and compute the answer yourself. This is the cheapest way to find out that you misunderstood the problem. Keep the example: you will trace your code on it later.

### 3. State a brute force

Say the simplest correct approach and its complexity, even if it is too slow. It proves you understand the problem, gives you a fallback, and often points at the improvement: the better solution usually removes repeated work from the brute force.

### 4. Improve it

Look for repeated work, wasted work and a better data structure. The [optimization checklist](./optimizing-code) is the systematic way to do this. State the time and space complexity of the improved approach before you write it.

### 5. Get agreement, then code

Ask "Does this approach sound good, or would you like me to look for something better?" Interviewers will often stop you here if you are heading for a dead end. That is a free hint.

While coding:

- Write the function signature and the main loop structure first, then fill in the details.
- Use names that mean something: `left`, `right`, `seen`, `best`. Not `a`, `b`, `c`.
- If a piece is fiddly, such as parsing or an index helper, write a call to a helper function and implement it later. Sometimes the interviewer will tell you to skip it.

### 6. Verify

Do not say "I think that works". Show it:

1. Trace your earlier example through the code line by line, tracking the variables.
2. Check edge cases: empty input, one element, all equal elements, the largest input, negative numbers.
3. Reread loops for off-by-one errors and check every index.

Finding your own bug counts in your favor. Announce it: "This fails when the list is empty because of the index on line 3. I will add a guard."

### 7. Analyze and discuss

State the final time and space complexity and say why. Be ready for follow-ups: "What if the input does not fit in memory?", "What if it is a stream?", "Can you do it in constant space?"

## A worked example of the routine

Problem: given a list of integers and a target, return the indices of two numbers that add up to the target.

Here is how the routine sounds, compressed.

**Clarify.** "Can the same element be used twice? Is there always exactly one answer? How long can the list be?" Suppose the answers are no, yes, and up to 100,000.

**Example.** `nums = [3, 8, 11, 5]`, `target = 13`. The pair is 8 and 5, at indices 1 and 3.

**Brute force.** "Check every pair. That is $O(n^2)$ time and $O(1)$ space. With 100,000 elements that is around 5 billion pairs, which is too slow."

**Improve.** "For each number `x` I am really asking: have I already seen `target - x`? A hash map from value to index answers that in $O(1)$ on average. One pass, $O(n)$ time, $O(n)$ space."

**Code.**

```python
def two_sum(nums, target):
    """Return indices (i, j) with i < j and nums[i] + nums[j] == target, or None."""
    seen = {}  # value -> index where we saw it
    for j, x in enumerate(nums):
        need = target - x
        if need in seen:
            return (seen[need], j)
        seen[x] = j
    return None
```

**Verify.** Trace `[3, 8, 11, 5]` with target 13:

| j | x | need | seen before this step | action |
|---|---|---|---|---|
| 0 | 3 | 10 | `{}` | store 3 |
| 1 | 8 | 5 | `{3: 0}` | store 8 |
| 2 | 11 | 2 | `{3: 0, 8: 1}` | store 11 |
| 3 | 5 | 8 | `{3: 0, 8: 1, 11: 2}` | 8 was seen at index 1, return (1, 3) |

Edge cases: a pair of equal values such as `[4, 4]` with target 8 works because we look up before we store. An empty list returns `None`.

```python
def test_two_sum():
    assert two_sum([3, 8, 11, 5], 13) == (1, 3)
    assert two_sum([4, 4], 8) == (0, 1)
    assert two_sum([4], 8) is None        # may not reuse the same element
    assert two_sum([], 1) is None
    assert two_sum([-2, 7, 2], 0) == (0, 2)
```

## When you are stuck

Being stuck is normal and interviewers expect it. What matters is what you do next.

- **Say where you are.** "I have an $O(n^2)$ approach and I am looking for the repeated work." Silence is the only wrong move.
- **Go back to the example.** Solve it by hand and watch what your brain does. You are usually already using the trick without noticing.
- **Try the standard tools one by one.** Sort it? Hash map? Two pointers? Stack? Binary search on the answer? Think of it as a graph? Is it a DP over prefixes? Part 3 of this book is that toolbox.
- **Solve a simpler version.** Smaller constraints, one dimension instead of two, or assume sorted input. Then lift the restriction.
- **Take the hint.** When the interviewer offers a hint, use it and build on it out loud. Ignoring a hint is a red flag for collaboration.

## Formats you will meet

- **Online assessment.** Automated, timed, hidden tests. Nobody is watching, so correctness and edge cases are everything. Read the constraints: they tell you the intended complexity.
- **Phone or video screen.** One interviewer, a shared editor, usually one or two problems. Often no code execution.
- **Onsite or virtual onsite.** Several rounds in a day: coding, system design, behavioral, and for ML roles, ML fundamentals or ML system design.
- **AI-assisted rounds.** Some companies now let you use an AI assistant. The scoring shifts toward judgment and verification. See [AI-assisted coding interviews](./ai-assisted-interviews).
- **Take-home or code review.** You are judged on code quality, tests and how you explain tradeoffs.

## Common traps

- **Coding before understanding.** The most expensive mistake. Five minutes of questions and examples saves fifteen minutes of rewriting.
- **Silence.** The interviewer cannot give credit for thoughts they cannot hear.
- **Skipping the brute force.** Without it you have no fallback and no starting point for optimization.
- **Declaring victory without testing.** "Looks right" is not verification.
- **Arguing with hints.** A hint is information about the intended path.
- **Over-engineering.** Classes, configuration and abstractions for a 30-line problem waste time. Write the simplest clear thing.
- **Ignoring the clock.** If 25 minutes are gone and you have no code, write the brute force.

## Practice questions

1. Name the four areas most rubrics score.
2. Why state a brute force even when you already see the optimal solution?
3. What should you ask about the input before designing an algorithm?
4. You have used 25 of 45 minutes and your optimal idea is not working. What do you do?
5. What are the three parts of verifying your code?
6. The interviewer says "what if the array were sorted?" in the middle of your explanation. What is probably happening?

::: details Answers
1. Problem solving, coding, verification and communication.
2. It proves you understand the problem, gives a working fallback, sets a baseline for complexity, and usually reveals the repeated work that the better solution removes.
3. Size, value range (negatives, zero, duplicates, empty), guarantees such as sortedness or exactly one answer, the required output format, and whether you may modify the input.
4. Say so, write the brute force so there is working code, then keep improving it if time remains. A working slow solution scores better than an unfinished fast one.
5. Trace a real example through the code, test edge cases, and reread loops and indices for off-by-one errors.
6. It is a hint. The interviewer is pointing you toward an approach that depends on order, such as two pointers or binary search. Use it and say how it changes your plan.
:::

## Suggested problems

Practice the routine itself on easy problems so that the process becomes automatic:

- [1. Two Sum](https://leetcode.com/problems/two-sum/)
- [217. Contains Duplicate](https://leetcode.com/problems/contains-duplicate/)
- [242. Valid Anagram](https://leetcode.com/problems/valid-anagram/)
- [125. Valid Palindrome](https://leetcode.com/problems/valid-palindrome/)

## Further reading

- [Tech Interview Handbook: coding interview techniques](https://www.techinterviewhandbook.org/coding-interview-techniques/) by Yangshun Tay (MIT license). A practical guide to the interview process that helped shape the coverage of this part.
- [Tech Interview Handbook: coding interview rubrics](https://www.techinterviewhandbook.org/coding-interview-rubrics/). How interviewers at large companies grade.
- [MIT OpenCourseWare 6.006: Introduction to Algorithms](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/). Free lectures for the algorithmic background in Part 3.
