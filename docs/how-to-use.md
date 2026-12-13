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

An AI assistant can run this loop with you as a tutor. [Learn with AI](./learn-with-ai) explains how and provides a skill that does it.

## Suggested order

The parts are listed in a sensible reading order, but you do not have to go straight through. Three common paths:

| Goal | Path |
|---|---|
| Programming and algorithms | Python, in depth, then Data structures and algorithms in order. Read the discrete math chapter alongside, and Software engineering whenever you like. |
| Machine learning and AI | Math first (probability, linear algebra, calculus), then Machine learning, Deep learning, Large language models and Modern agentic AI in order. Reinforcement learning, NLP and Computer vision follow Deep learning. GPUs, Distributed training and LLM inference are for when you care how it runs. |
| Systems | Systems and theory, then Concurrency and networking, then System design. The database and big data pages in the UT Dallas graduate courses fit here too. |

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 640 310" width="640" role="img" aria-label="Dependency diagram between the main parts of the book">
  <defs><marker id="useArrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="20" width="130" height="44" rx="6"/>
    <rect x="180" y="20" width="130" height="44" rx="6"/>
    <rect x="10" y="130" width="130" height="44" rx="6"/>
    <rect x="180" y="130" width="130" height="44" rx="6"/>
    <rect x="350" y="130" width="120" height="44" rx="6"/>
    <rect x="350" y="20" width="120" height="44" rx="6"/>
    <rect x="510" y="20" width="120" height="44" rx="6"/>
    <rect x="510" y="130" width="120" height="52" rx="6"/>
    <rect x="10" y="246" width="130" height="44" rx="6"/>
    <rect x="180" y="246" width="130" height="44" rx="6"/>
    <rect x="350" y="246" width="120" height="44" rx="6"/>
    <path d="M140 42 L176 42" marker-end="url(#useArrow)"/>
    <path d="M75 130 L75 68" marker-end="url(#useArrow)" stroke-dasharray="4 3"/>
    <path d="M140 152 L176 152" marker-end="url(#useArrow)"/>
    <path d="M310 152 L346 152" marker-end="url(#useArrow)"/>
    <path d="M410 130 L410 68" marker-end="url(#useArrow)"/>
    <path d="M470 42 L506 42" marker-end="url(#useArrow)"/>
    <path d="M470 152 L506 152" marker-end="url(#useArrow)"/>
    <path d="M140 268 L176 268" marker-end="url(#useArrow)"/>
    <path d="M310 268 L346 268" marker-end="url(#useArrow)"/>
    <path d="M245 64 L245 126" marker-end="url(#useArrow)" stroke-dasharray="4 3"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="75" y="47">Python</text>
    <text x="245" y="47">Algorithms</text>
    <text x="75" y="157">Math</text>
    <text x="245" y="157">Machine learning</text>
    <text x="410" y="157">Deep learning</text>
    <text x="410" y="47">LLMs</text>
    <text x="570" y="39">Inference,</text>
    <text x="570" y="55">Agents</text>
    <text x="570" y="150">RL, NLP, Vision,</text>
    <text x="570" y="168">GPUs, Distributed</text>
    <text x="75" y="273">Systems and theory</text>
    <text x="245" y="273">Concurrency, networks</text>
    <text x="410" y="273">System design</text>
  </g>
</svg>
</div>
<figcaption>Solid arrows mean "read this first". Dashed arrows mean "helps, but not required". Software engineering and the UT Dallas course pages draw on all of these.</figcaption>
</figure>

## What each part assumes

| Part | Assumes you know |
|---|---|
| Python, in depth | Basic programming in any language: variables, loops, functions |
| Software engineering for the agent era | Python, in depth. Some experience working on a real project helps |
| Data structures and algorithms | Python, in depth. Sums and logarithms from high-school math |
| Math worth knowing for life | High-school algebra. Nothing else |
| Machine learning | Probability, linear algebra and calculus from the math part. Python with NumPy |
| Deep learning | Machine learning, plus the chain rule and gradients |
| GPUs and ML performance | Deep learning. Big-O. Some C helps for the CUDA chapter |
| Distributed training | Deep learning, GPUs and ML performance |
| Reinforcement learning, in depth | Probability, dynamic programming, Deep learning for the later chapters |
| Large language models | Deep learning, especially attention. Information theory |
| LLM inference and serving systems | Large language models. GPUs and ML performance helps |
| Modern agentic AI | Large language models at a conceptual level. Some experience calling an API |
| Natural language processing | Probability, Machine learning. Deep learning for the neural chapters |
| Computer vision | Linear algebra, Deep learning |
| System design | Hashing, trees and queues from the algorithms part. Concurrency and networking helps |
| Systems and theory | Python, in depth. Some exposure to C helps |
| Concurrency and networking | Python, in depth. The operating systems chapter helps |
| UT Dallas graduate courses | Varies by chapter; each one says what it builds on |
| UT Dallas undergraduate courses | The chapters each review page links to; read those first |
| Appendix: Interview skills | Nothing. It is short and stands alone |

## Conventions

- **Code** is Python 3 unless marked otherwise. Blocks marked `python` are executed as part of the book's test suite. Asserts in the code are there to state, and check, what the code does.
- **Math** uses standard notation. $O(n \log n)$ style complexity is explained in [Big-O and complexity analysis](./dsa/big-o).
- **Status labels.** Chapters marked Draft are correct but still short. Chapters marked Outline list planned topics only.
- **Problems.** Algorithm chapters link to LeetCode problems by number and name. [Problems to know by heart](./dsa/problems-to-know) collects the essential ones by pattern.
