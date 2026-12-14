"""Verifies every LeetCode link in the book against LeetCode and rewrites scripts/lc_index.json.

Usage: python3 scripts/update_lc_index.py            (needs network access to leetcode.com)
       python3 scripts/update_lc_index.py --check    (report only; exit 1 on a mismatch)

For each `[NUMBER. Title](https://leetcode.com/problems/slug/)` link in docs/, looks the number up
in LeetCode's public problem list and compares slug and title. Mismatches are printed with the
correct values. Without --check, the index is rewritten to cover every linked problem.
"""
import json
import pathlib
import re
import sys
import urllib.request

API = "https://leetcode.com/api/problems/all/"
root = pathlib.Path(__file__).resolve().parent.parent
index_path = root / "scripts" / "lc_index.json"
LINK = re.compile(r"\[(\d+)\. ([^\]]+)\]\(https://leetcode\.com/problems/([a-z0-9-]+)/?\)")


def linked():
    out = {}
    for f in sorted((root / "docs").rglob("*.md")):
        for num, title, slug in LINK.findall(f.read_text()):
            out.setdefault(int(num), []).append((slug, title, str(f.relative_to(root))))
    return out


def fetch():
    req = urllib.request.Request(API, headers={"User-Agent": "Mozilla/5.0 (textbook link checker)", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.load(r)
    return {p["stat"]["frontend_question_id"]: (p["stat"]["question__title_slug"], p["stat"]["question__title"]) for p in data["stat_status_pairs"]}


def main():
    check_only = "--check" in sys.argv
    refs = linked()
    try:
        truth = fetch()
    except Exception as e:  # blocked, offline, or the API changed shape
        print(f"could not reach LeetCode ({e}); index left unchanged")
        return 2
    wrong = 0
    for num, uses in sorted(refs.items()):
        if num not in truth:
            print(f"LC {num}: no such problem ({uses[0][2]})"); wrong += 1
            continue
        slug, title = truth[num]
        for s, t, where in uses:
            if (s, t) != (slug, title):
                print(f"LC {num} in {where}: [{num}. {t}]({s}) should be [{num}. {title}]({slug})"); wrong += 1
    print(f"{len(refs)} linked problems checked against {len(truth)} on LeetCode, {wrong} mismatch(es)")
    if not check_only and not wrong:
        import datetime
        nums = sorted(refs)
        index = {"verified": datetime.date.today().isoformat(), "source": API,
                 "slug": {str(n): truth[n][0] for n in nums}, "title": {str(n): truth[n][1] for n in nums}}
        index_path.write_text(json.dumps(index, indent=1, ensure_ascii=False) + "\n")
        print(f"wrote {index_path.relative_to(root)}")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
