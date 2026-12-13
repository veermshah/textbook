# Veer's Field Guide to CS, ML and AI

A free online textbook by [Veer Mickey Shah](https://www.veermickey.com/): math, algorithms, ML, LLMs, agents and system design, from the ground up.

Read it at **https://www.veermickey.com/textbook**

## How it is built

- [VitePress](https://vitepress.dev/) static site, written in Markdown under `docs/`.
- Math is rendered at build time (MathJax via `markdown-it-mathjax3`). Write `$inline$` and `$$display$$`.
- The table of contents lives in one file: `docs/.vitepress/chapters.ts`. The sidebar and the home page are generated from it. Each chapter has a status: `complete`, `draft` or `outline`.
- The site is built with the base path `/textbook/` into `dist/textbook`, deployed as its own Vercel project, and served at `veermickey.com/textbook` through a rewrite in the portfolio project.

## Working on it

```bash
npm ci
npm run dev        # local preview at http://localhost:5173/textbook/
npm run build      # static site in dist/textbook
```

### Adding a chapter

1. Add an entry to `docs/.vitepress/chapters.ts`.
2. Create `docs/<part>/<slug>.md` with `title` and `description` frontmatter (or run `python3 scripts/make_stubs.py` to create an Outline page).
3. Put `<StatusBadge status="draft" />` under the title while the chapter is a draft, then run `python3 scripts/sync_status.py`.
4. Follow `CONVENTIONS.md`, and lint with `python3 scripts/check_chapters.py`.

### Code samples are tested

Every block fenced as `python` is executed. Blocks in a chapter are joined into one module and run under pytest, so `test_*` functions and top-level asserts are all checked.

```bash
pip install pytest numpy
python3 scripts/run_code.py        # all chapters
python3 scripts/run_code.py dsa    # one part
```

Use the fence `python-norun` only for snippets that are meant to fail.

## AI-readable copies and the tutor skill

- The build also writes `llms.txt`, `llms-full.txt` and a plain `.md` copy of every page (see `docs/.vitepress/llms.ts`).
- `skill/textbook-tutor/SKILL.md` is an agent skill for studying the book. After editing it, run `python3 scripts/package_skill.py` to refresh the downloadable zip in `docs/public/downloads/`.

## Sources

All text is original. Sources used for coverage and fact checking are credited under "Further reading" in each chapter.
