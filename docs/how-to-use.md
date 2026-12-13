---
title: "How to use this book"
description: "Suggested study order, what each part assumes you already know, and how to use the Explain it simply sections and practice questions."
---

# How to use this book

This book is meant to be studied, not skimmed. The target for each chapter is that you can explain the topic, without notes, to someone who has never seen it.

## The study loop

For each chapter:

1. **Read "Where this fits" first.** It tells you what the chapter is for and what it builds on. If the links there point to chapters you have not read, read those first.
2. **Work the examples yourself.** Trace the code by hand, or run it and change it. Reading code is not the same as understanding it.
3. **Close the page and do "Explain it simply" from memory.** Say or write the idea in a few plain sentences, then compare with the section in the chapter. Where your version was vague, that is the part to reread.
4. **Answer the practice questions before opening the answers.** A wrong answer you had to think about teaches more than a right answer you read.
5. **Come back later.** Redo the practice questions after a day, a week and a month. Mix in questions from earlier chapters. Spaced review is what turns "I read it" into "I know it".

## Suggested order

The parts are numbered in a sensible reading order, but you do not have to go straight through. Three common paths:

| Goal | Path |
|---|---|
| Programming and algorithms | Part 1, then Part 2 in order. Use Part 3 (discrete math) alongside. |
| Machine learning and AI | Part 3 first (probability, linear algebra, calculus), then Parts 4, 5, 6 and 7 in order. Parts 9 and 10 after Part 5. |
| Systems | Part 11, then Part 8. The database and big data chapters in Part 12 fit here too. |

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 640 300" width="640" role="img" aria-label="Dependency diagram between the parts of the book">
  <defs><marker id="useArrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="20" width="130" height="44" rx="6"/>
    <rect x="190" y="20" width="130" height="44" rx="6"/>
    <rect x="10" y="130" width="130" height="44" rx="6"/>
    <rect x="190" y="130" width="130" height="44" rx="6"/>
    <rect x="370" y="130" width="120" height="44" rx="6"/>
    <rect x="370" y="20" width="120" height="44" rx="6"/>
    <rect x="530" y="20" width="100" height="44" rx="6"/>
    <rect x="530" y="130" width="100" height="44" rx="6"/>
    <rect x="10" y="240" width="130" height="44" rx="6"/>
    <rect x="190" y="240" width="130" height="44" rx="6"/>
    <rect x="370" y="240" width="120" height="44" rx="6"/>
    <path d="M140 42 L186 42" marker-end="url(#useArrow)"/>
    <path d="M75 130 L75 68" marker-end="url(#useArrow)" stroke-dasharray="4 3"/>
    <path d="M140 152 L186 152" marker-end="url(#useArrow)"/>
    <path d="M320 152 L366 152" marker-end="url(#useArrow)"/>
    <path d="M430 130 L430 68" marker-end="url(#useArrow)"/>
    <path d="M490 42 L526 42" marker-end="url(#useArrow)"/>
    <path d="M490 152 L526 152" marker-end="url(#useArrow)"/>
    <path d="M140 262 L186 262" marker-end="url(#useArrow)"/>
    <path d="M255 64 L255 126" marker-end="url(#useArrow)" stroke-dasharray="4 3"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="75" y="47">1 Python</text>
    <text x="255" y="47">2 Algorithms</text>
    <text x="75" y="157">3 Math</text>
    <text x="255" y="157">4 Machine learning</text>
    <text x="430" y="157">5 Deep learning</text>
    <text x="430" y="47">6 LLMs</text>
    <text x="580" y="47">7 Agents</text>
    <text x="580" y="150">9 NLP,</text>
    <text x="580" y="166">10 Vision</text>
    <text x="75" y="267">11 Systems, theory</text>
    <text x="255" y="267">8 System design</text>
    <text x="430" y="267">12 Coursework</text>
  </g>
</svg>
</div>
<figcaption>Solid arrows mean "read this first". Dashed arrows mean "helps, but not required". Part 12 draws on all the others.</figcaption>
</figure>

## What each part assumes

| Part | Assumes you know |
|---|---|
| 1. Python, in depth | Basic programming in any language: variables, loops, functions |
| 2. Data structures and algorithms | Part 1. Sums and logarithms from high-school math |
| 3. Math | High-school algebra. Nothing else |
| 4. Machine learning | Probability, linear algebra and calculus from Part 3. Python with NumPy |
| 5. Deep learning | Part 4, plus the chain rule and gradients from Part 3 |
| 6. Large language models | Part 5, especially attention. Information theory from Part 3 |
| 7. Modern agentic AI | Part 6 at a conceptual level. Some experience calling an API |
| 8. System design | Part 2 (hashing, trees, queues). Basic networking terms |
| 9. Natural language processing | Probability from Part 3, Part 4. Part 5 for the neural chapters |
| 10. Computer vision | Linear algebra from Part 3, Part 5 |
| 11. Systems and theory | Part 1. Some exposure to C helps for the systems chapters |
| 12. Graduate coursework | Varies by chapter; each one says what it builds on |
| Appendix: Interview skills | Nothing. It is short and stands alone |

## Conventions

- **Code** is Python 3 unless marked otherwise. Blocks marked `python` are executed as part of the book's test suite. Asserts in the code are there to state, and check, what the code does.
- **Math** uses standard notation. $O(n \log n)$ style complexity is explained in [Big-O and complexity analysis](./dsa/big-o).
- **Status labels.** Chapters marked Draft are correct but still short. Chapters marked Outline list planned topics only.
- **Problems.** Algorithm chapters link to LeetCode problems by number and name. [Problems to know by heart](./dsa/problems-to-know) collects the essential ones by pattern.
