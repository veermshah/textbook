"""Creates an Outline page for every chapter in chapters.ts that has no Markdown file yet."""
import pathlib
import re

root = pathlib.Path(__file__).resolve().parent.parent / "docs"
src = (root / ".vitepress" / "chapters.ts").read_text()
part_dir = None
for line in src.splitlines():
    m = re.search(r"dir: '([^']+)'", line)
    if m:
        part_dir = m.group(1)
    m = re.search(r"slug: '([^']+)', title: '([^']+)', status: '(\w+)'(?:, topics: '([^']+)')?", line)
    if m and part_dir:
        slug, title, status, topics = m.groups()
        path = root / part_dir / f"{slug}.md"
        if path.exists():
            continue
        bullets = "\n".join(f"- {t.strip()}" for t in re.split(r"[;,]", topics or "") if t.strip())
        path.write_text(
            f"---\ntitle: \"{title}\"\ndescription: \"Planned chapter: {title}.\"\n---\n\n"
            f"# {title}\n\n<StatusBadge status=\"outline\" />\n\n## Planned topics\n\n{bullets}\n"
        )
        print("stub", path.relative_to(root))
