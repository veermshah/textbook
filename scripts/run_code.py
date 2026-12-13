"""Runs every ```python code block in the book, chapter by chapter, under pytest.

Each chapter's blocks are joined in order into one module, so later blocks can use
names defined earlier in the same chapter. Importing the module runs the top-level
code (including bare asserts); pytest then runs every `test_*` function and every
unittest.TestCase in it. Blocks marked ```python-norun are skipped; that marker is
only for snippets that are meant to fail or to show a bug.

Usage:  python3 scripts/run_code.py          # all chapters
        python3 scripts/run_code.py dsa      # only chapters whose path contains "dsa"
Requires: pip install pytest numpy
"""
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent / "docs"
FENCE = re.compile(r"^```([^\n`]*)\n(.*?)^```\s*$", re.S | re.M)


def main():
    filt = sys.argv[1] if len(sys.argv) > 1 else ""
    blocks = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        for path in sorted(ROOT.rglob("*.md")):
            if "node_modules" in path.parts or filt not in str(path):
                continue
            code = [body for info, body in FENCE.findall(path.read_text()) if info.strip() == "python"]
            if not code:
                continue
            blocks += len(code)
            name = "test_" + re.sub(r"\W", "_", str(path.relative_to(ROOT).with_suffix(""))) + ".py"
            (tmp / name).write_text("\n\n".join(code) + "\n\n\ndef test_chapter_runs():\n    pass\n")
        (tmp / "conftest.py").write_text("import sys\nsys.setrecursionlimit(10000)\n")
        print(f"{blocks} code blocks collected")
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--import-mode=importlib", str(tmp)]
        )
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
