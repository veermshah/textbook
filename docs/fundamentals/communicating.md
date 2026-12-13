---
title: "Communicating while you solve"
description: "How to think out loud in a coding interview: what to say at each stage, how to handle hints and silence, and phrases that keep the interviewer with you."
---

# Communicating while you solve

## Where this fits

The [previous chapter](./how-interviews-work) showed that communication is one of the four things interviewers score, and that it also feeds the other three: the interviewer can only give credit for problem solving they can hear. This chapter is about the skill itself. It is a skill, not a personality trait. It can be practiced like binary search can be practiced.

## The goal: no surprises

A useful test: at any moment, could the interviewer say what you are doing and why? If yes, you are communicating well. They do not need to hear every thought. They need to know:

- what you are trying to do right now,
- why you chose it over the alternatives,
- what you believe is true about your code so far.

That is all "thinking out loud" means. It is narration of decisions, not a stream of consciousness.

## What to say at each stage

### Understanding the problem

Restate it and confirm. Then ask questions that would change your solution.

> "So I get a list of intervals, and I need to merge any that overlap and return the merged list. Can the input be unsorted? Do intervals that only touch at an endpoint, like [1,2] and [2,3], count as overlapping?"

Avoid questions whose answers would not change anything. They use time and signal that you are stalling.

### Planning

Give the headline first, then the detail.

> "My plan is to sort by start time, then sweep once and extend the current interval while the next one overlaps it. Sorting is $O(n \log n)$ and the sweep is $O(n)$, so $O(n \log n)$ overall with $O(n)$ space for the output."

Say tradeoffs out loud when there is a real choice:

> "I could use a hash set for $O(1)$ lookups at the cost of $O(n)$ extra memory, or sort in place and use two pointers for $O(1)$ extra memory but $O(n \log n)$ time. I will go with the set unless memory matters here."

Then check in: "Does that sound reasonable?"

### Coding

Narrate at the level of intent, one sentence per block of code.

> "First I handle the empty case. Now the main loop: for each interval, either it overlaps the last one in my result and I extend it, or it does not and I append it."

You do not need to read out syntax. It is fine to go quiet for 20 to 30 seconds while typing a tricky line. Say so first: "Let me concentrate on these indices for a moment."

### Verifying

Say what you are checking and what you expect.

> "Let me trace [[1,3],[2,6],[8,10]]. After sorting it is unchanged. Result starts with [1,3]. Next is [2,6]: 2 is at most 3, so they overlap, and I extend the end to 6..."

### Finishing

Summarize in two sentences: the approach, the complexity, and anything you would improve with more time.

## Handling hints

Hints are part of the interview. Interviewers are often told to offer them, and using a hint well is a positive signal.

1. **Stop and listen.** Do not keep typing.
2. **Repeat it back** in your own words to confirm you understood.
3. **Connect it to your work.** "If the array were sorted I could move two pointers inward. So I should sort first."
4. **Do not get defensive.** Even if you think your approach works, explore theirs: "Let me see where that leads."

If the hint makes no sense to you, say so honestly: "I am not sure how sorting helps yet. Is the idea that equal elements end up next to each other?"

## Handling silence and being stuck

When you are stuck, the worst thing to do is go quiet. Describe the obstacle instead of the frustration:

| Instead of | Say |
|---|---|
| (silence) | "I am thinking about how to avoid rescanning the window each time." |
| "I don't know." | "I have not seen this exact problem. Let me start from a brute force and look for repeated work." |
| "This is impossible." | "The part I do not see yet is how to know which element to drop when the window shrinks." |
| "Is this right?" | "I believe this handles duplicates because of the check on line 4. Let me test that with [2, 2]." |

Naming the obstacle precisely often solves it. It also gives the interviewer something specific to hint at.

## Disagreeing and making mistakes

- **If the interviewer says your code has a bug and you do not see it**, trace the failing input together rather than debating. "Could we walk through that input? I want to see where it goes wrong."
- **If you find your own mistake**, say it plainly and fix it. "I was wrong about that: this is $O(n^2)$ because `in` on a list is linear. I will switch to a set."
- **If you realize the whole approach is wrong**, say that too and explain why. Knowing when to abandon an approach is a senior skill.

Never bluff about complexity or about knowing something. Interviewers follow up, and a confident wrong answer costs more than "I am not sure, but here is how I would reason about it."

## Communication in remote interviews

- Share your thinking more than you would in person. The interviewer cannot see your scratch paper or your face as well.
- Write your examples and your plan as comments in the shared editor. It keeps you both looking at the same thing.
- If the audio drops or you did not hear something, ask again right away.

## Common traps

- **Narrating syntax instead of intent.** "For i in range n" is not information. "I scan left to right keeping the smallest price so far" is.
- **Asking permission for everything.** Check in at decision points, not on every line.
- **Talking to fill space.** If you need to think, say "give me thirty seconds to think about this" and then think.
- **Hiding uncertainty.** Saying "I am not certain this handles the empty case, I will check it during testing" is a strength.
- **Rushing the summary.** The last minute is when the interviewer writes notes. Give them a clean statement of the approach and complexity.

## How to practice

1. Solve problems out loud, alone, and record yourself. Listen for long silences and for narration that only repeats the code.
2. Do mock interviews with a friend, and swap roles. Being the interviewer once teaches you what good communication looks like from the other side.
3. After each practice problem, give the two-sentence summary: approach and complexity.

## Practice questions

1. What three things should the interviewer always be able to say about what you are doing?
2. What is the difference between narrating intent and narrating syntax? Give an example of each.
3. The interviewer gives a hint you do not understand. What do you do?
4. You notice your stated complexity was wrong. What do you say?
5. Why write your example and plan as comments in a remote interview?

::: details Answers
1. What you are trying to do right now, why you chose it, and what you believe is true about your code so far.
2. Intent explains the purpose of a block ("I keep a running minimum so I can compute the best profit ending today"). Syntax just reads the code aloud ("for i in range of len of prices").
3. Stop, repeat it back in your own words, and ask a specific question about the part you do not see. Do not ignore it and do not pretend.
4. State the correction plainly, explain why, and fix it. For example: "Correction: membership in a list is linear, so this loop is quadratic. A set fixes that."
5. It gives both of you a shared reference, it replaces the whiteboard, and it gives you something to trace during verification.
:::

## Further reading

- [Tech Interview Handbook: coding interview cheatsheet](https://www.techinterviewhandbook.org/coding-interview-cheatsheet/) by Yangshun Tay (MIT license). A before, during and after checklist.
- [Tech Interview Handbook: coding interview rubrics](https://www.techinterviewhandbook.org/coding-interview-rubrics/). Shows where communication sits in real grading.
