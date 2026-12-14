# Writing conventions

For anyone (human or agent) writing chapters. One chapter is one Markdown file at `docs/<part-dir>/<slug>.md`. The slugs and titles are fixed in `docs/.vitepress/chapters.ts`; do not rename files or edit that file.

## Page skeleton

```
---
title: "Chapter title exactly as in chapters.ts"
description: "One sentence, 70 to 160 characters, for search engines."
seoTitle: "Optional <title> under 60 characters, worded the way people search"
---

# Chapter title

<StatusBadge status="draft" />      (only for a Draft; use status="outline" for a placeholder; omit when complete)

Lead: 1 to 3 plain sentences that say what the topic is ("A heap is ..."). Search and AI answer engines quote this paragraph.

## Where this fits        why it matters, links to earlier chapters
## ...teaching sections   ground up, small worked examples
## Common traps
## Explain it simply      the whole chapter in a few plain sentences, as if to a friend outside the field
## Practice questions     5 to 10 numbered self-check questions, then answers inside  ::: details Answers ... :::
## Suggested problems     (algorithm chapters) LeetCode by number and name, linked as https://leetcode.com/problems/<slug>/
## Further reading        free sources only, with author and license where known
```

## Rules

- Original wording only. Sources shape coverage and facts; never paste or closely paraphrase. Cite them under Further reading.
- No em dashes. Plain, direct sentences.
- No private information about the author (grades, IDs, transcript details). Course numbers and titles are fine.
- Do not invent facts, benchmarks, dates or citations. If unsure, leave it out.
- The book teaches the subject itself. Do not frame chapters as interview tips; interview process lives only in `docs/appendix/`.
- Do not refer to parts by number ("Part 3"); link to chapters instead.
- Links between chapters are relative, without `.md`: `[Heaps](../dsa/heaps)` or `[Big-O](./big-o)`.

## Code

- Fence runnable Python as ```` ```python ````. Every such block is executed: all blocks of a chapter are joined into one module and run under pytest (`python3 scripts/run_code.py <part-dir>`). Top-level asserts run on import; `test_*` functions are collected.
- So: no `input()`, no network, no files, no long runtimes, standard library plus numpy only. Give functions unique names within a chapter.
- Use ```` ```python-norun ```` only for code that is meant to fail. Other languages (`sql`, `text`, `bash`, `c`) are not run.
- State time and space complexity for algorithms.

## Math

- Inline `$O(n \log n)$`, display with `$$` on their own lines. Rendered at build time by KaTeX (`npm run check:math` lists any formula it cannot render); `aligned`, `bmatrix`, `pmatrix` work.
- Never write something that looks like an HTML tag inside math, such as `\texttt{<s>}`: the build fails. Write `\langle s \rangle` instead, and leave a space after a bare `<` (`$a < b$`).
- Do not put `|` inside math in a table cell (use `\mid` or `\lvert`). Avoid math in headings.

## Vue gotchas (the build fails on these)

- Never write double curly braces in prose. In prose, put anything with `<` or `>` in backticks or math (for example `` `List<int>` `` or `$a < b$`).
- Raw HTML is allowed (`<figure>`, `<svg>`, `<details>`), but every tag must be closed.

## Diagrams

- Inline SVG inside `<figure> ... <figcaption>caption</figcaption></figure>`.
- Use `stroke="currentColor"` and `fill="currentColor"` (or `fill="none"`) so the diagram works in light and dark mode. No hard-coded black or white. Set a `viewBox` and a `width` of at most 640; keep text at 12px or larger.
- If a diagram is wider than a phone, wrap the svg in `<div class="diagram-scroll">`.

## Tables

- Keep tables to 4 columns or fewer where possible; they scroll sideways on phones.

## What the site adds on its own

These are generated from the Markdown; chapters do not need to do anything special, but the shapes below are what the generators look for.

- **Reading time, word count, "Builds on" and "Next up".** Computed in `docs/.vitepress/book.ts`. "Builds on" lists the earlier chapters linked from `## Where this fits`, so link the real prerequisites there.
- **Glossary.** A bold term is picked up when it opens a sentence and is followed by "is", "are", "means", "refers to", "measures" or "describes" ("A **heap** is ..."), or when it follows "called" or "known as". Define each term once, in one sentence that stands on its own.
- **Practice tracking and flashcards.** Questions are the numbered list under `## Practice questions`; answers are the numbered list inside the `::: details Answers` block, matched by number. Keep the two lists the same length.
- **Run buttons.** Every ```` ```python ```` block gets a Run button that executes it in the browser after the earlier blocks on the page, the same order `scripts/run_code.py` uses. ```` ```python-norun ```` blocks get none.
- **Checks.** `python3 scripts/check_anchors.py` (after a build) verifies every internal link and `#anchor`. The Checks workflow runs it, together with the linter, the code runner and the math check, on every pull request.
- **Review schedule.** Marking a practice question schedules it on the Daily review page (missed: next day; then 3, 7, 21, 60 and 180 days). The ladder is `LADDER` in `docs/.vitepress/theme/practice.ts`.
- **Prerequisite map.** `/map` draws each part from the same "Where this fits" links. A chapter listed there under "No earlier chapter named as a prerequisite" needs a link to what it builds on.
- **Last reviewed.** Chapters on fast-moving subjects carry `reviewed: "YYYY-MM-DD"` in their frontmatter (quoted). It is shown under the title, and a year later readers see a note that details may have moved on. After rereading such a chapter against current sources, update the date. Leave the field off chapters whose content does not age.
- **LeetCode links.** `scripts/lc_index.json` lists every linked problem's number, slug and title, verified against LeetCode. The linter fails on a wrong slug or title. After adding links to new problems, `python3 scripts/update_lc_index.py` verifies them and adds them to the index.
- **Weekly maintenance.** The Maintenance workflow runs `scripts/maintenance_report.py` every Monday and keeps one issue, "Maintenance report", listing dead external links, chapters whose `reviewed` date is over a year old, and LeetCode links that no longer match.
