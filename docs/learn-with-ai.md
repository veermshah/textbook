---
title: "Learn with AI"
description: "How to study this book with an AI tutor: a method based on learning science, example prompts, machine-readable copies of the book, and a tutor skill."
---

# Learn with AI

An AI assistant can be a patient tutor for this book, or a machine that reads chapters back to you. The difference is in how you use it. This page describes a method that works, gives you prompts to copy, explains how an assistant can read the book, and offers a ready-made tutor skill.

## The method

The research on learning points the same way again and again: the effort of pulling an idea out of your own head is what makes it stick. Rereading and listening to clear explanations feel productive and do much less. So the rule for studying with an AI is simple: **make it ask before it tells.**

| Principle | What it means | What to ask the AI for |
|---|---|---|
| Try first | Attempt questions before you are taught. Wrong guesses prepare you to learn the right answer. | "Quiz me on this chapter before explaining anything." |
| Small chunks | One idea at a time, each followed by a question you must answer. | "Teach one idea, then stop and check me." |
| Explain it yourself | Say why each step works, in your own words. Predict what code does before running it. | "Ask me to explain each step back to you." |
| Hints before answers | When you are stuck, the smallest useful hint beats the full solution. | "Give me a hint, not the answer." |
| Spacing | Come back to a topic after a day, then a few days, then a week, with growing gaps. | "Review what's due." |
| Interleaving | Mix questions from different chapters in one review, so you practice choosing the right idea. | "Mix in questions from earlier chapters." |
| Finish by teaching | End by explaining the whole topic simply, from memory. | "Grade my explanation." |

Every chapter is built for this. It opens with **Where this fits**, which tells you what to know first. It ends with **Explain it simply** and **Practice questions**, with answers collapsed so you can try before you look.

### A session, step by step

1. **Pick a chapter.** One chapter, or one section of a long one. Thirty to sixty minutes.
2. **Pretest.** Two or three questions before any teaching. Guessing is the point.
3. **Learn in chunks.** For each idea: a question, a short explanation, then a check that needs you to use the idea.
4. **Practice questions.** Answer the chapter's questions one at a time, without opening the answers. Get each one graded.
5. **Explain it simply.** Explain the whole chapter in a few plain sentences from memory. Compare with the chapter's own version.
6. **Schedule the review.** Tomorrow first, then at growing intervals.

### Prompts to copy

Start a chapter:

```text
Teach me https://www.veermickey.com/textbook/dsa/backtracking.md
Quiz me before explaining anything, teach one idea at a time, and give hints before answers.
```

Review:

```text
Review what's due. Mix questions from the chapters I have studied, weakest points first.
```

Check your understanding:

```text
Grade my explanation of prefix sums against the chapter. Tell me what is accurate,
what is wrong and what is missing, then let me fix it myself.
```

Get unstuck without being handed the answer:

```text
I am stuck on practice question 4 of the binary search chapter.
Give me the smallest hint that could help, then wait.
```

Go deeper:

```text
I can explain what this algorithm does but not why it is correct.
Ask me questions that lead me to the proof.
```

### What to avoid

- **Asking for summaries and stopping there.** A summary you did not produce teaches little.
- **Reading the AI's solution to a problem you have not attempted.** Attempt first, even badly.
- **Accepting "great job".** Ask what exactly was missing from your answer.
- **Trusting it over the book.** Assistants make confident mistakes. If the AI and a chapter disagree, check the chapter, run the code, and use the "Suggest a fix on GitHub" link if the book is wrong.

## How an AI reads this book

The book is published in forms that are easy for an assistant to fetch:

| What | Where |
|---|---|
| Index of every chapter with a one-line summary | [`/textbook/llms.txt`](https://www.veermickey.com/textbook/llms.txt) |
| Any single page as plain Markdown | Add `.md` to its URL, for example [`/textbook/dsa/backtracking.md`](https://www.veermickey.com/textbook/dsa/backtracking.md) |
| The whole book in one file | [`/textbook/llms-full.txt`](https://www.veermickey.com/textbook/llms-full.txt) |
| Source files | [github.com/veermshah/textbook](https://github.com/veermshah/textbook), under `docs/` |

If your assistant can browse the web, give it a chapter's `.md` URL or the `llms.txt` index. If it cannot, open the `.md` URL yourself and paste the text into the conversation.

## The tutor skill

A skill is a small folder of instructions that an assistant loads when it is relevant. This one turns the method above into the assistant's default behavior: it finds the chapter, pretests you, teaches in chunks, runs the practice questions, asks for your explanation, and keeps a spaced review list between sessions.

<p>
  <a class="download-button" href="/textbook/downloads/textbook-tutor.zip" download>Download textbook-tutor.zip</a>
  <a class="download-link" href="/textbook/downloads/SKILL.md">View SKILL.md</a>
</p>

The zip contains one folder, `textbook-tutor`, with one file, `SKILL.md`.

### Set it up

**Claude (web, desktop or mobile app).** Skills need file creation and code execution turned on in your settings. Then upload the zip as a custom skill: open the skills or plugins area of the app, choose to add or upload, and select `textbook-tutor.zip`. The menus change from time to time, so follow Anthropic's current guide, [Using Skills in Claude](https://support.claude.com/en/articles/12512180-using-skills-in-claude). After that, ask "teach me the backtracking chapter" and the skill loads by itself.

**Claude Projects, without the skill.** Create a project, paste the contents of `SKILL.md` (below) into the project's instructions, and start a chat in that project.

**Claude Code.** Unzip into your personal skills folder so the file sits at `~/.claude/skills/textbook-tutor/SKILL.md`:

```bash
mkdir -p ~/.claude/skills
unzip textbook-tutor.zip -d ~/.claude/skills/
```

For one project only, use `.claude/skills/` inside that project. Then ask Claude Code to teach or quiz you on a chapter.

**Any other assistant.** Paste this as the system prompt or as the first message of a conversation, followed by the text of `SKILL.md` below:

```text
You are my tutor for the online textbook at https://www.veermickey.com/textbook.
Follow the instructions below for every study session. The index of chapters is at
https://www.veermickey.com/textbook/llms.txt and any chapter is available as Markdown
by adding .md to its URL. If you cannot open links, ask me to paste the chapter.
You have no memory between conversations, so print my updated review list at the
end of each session and I will paste it back next time.
```

### What is in the skill

The full text of `SKILL.md`:

<<< @/../skill/textbook-tutor/SKILL.md{markdown}

## Why this method

These are well-studied findings, not folklore:

- **Retrieval practice.** Testing yourself on material produces better long-term retention than restudying it. See Roediger and Karpicke, "Test-Enhanced Learning" (*Psychological Science*, 2006).
- **Spacing, interleaving and self-explanation.** A large review rated practice testing and distributed practice as the most broadly effective study techniques, with interleaved practice and self-explanation as promising, and rereading and highlighting as weak. See Dunlosky, Rawson, Marsh, Nathan and Willingham, "Improving Students' Learning With Effective Learning Techniques" (*Psychological Science in the Public Interest*, 2013).
- **Desirable difficulties.** Conditions that make practice feel harder, such as spacing, mixing topics and generating answers, often improve long-term learning. The term comes from Robert Bjork's work on memory and learning.

## Explain it simply

Use the AI the way you would use a good tutor, not the way you would use an answer key. Have it question you first, teach a little at a time, give hints when you are stuck, and make you explain things back. Then have it bring old topics back a day later, a week later and a month later, because remembering something again is what makes it permanent.
