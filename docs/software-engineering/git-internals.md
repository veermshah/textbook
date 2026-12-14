---
title: "Git internals"
description: "Git from the inside: blobs, trees and commits as a content-addressed store, refs and the index, merge versus rebase, and recovering lost work."
reviewed: "2026-12-12"
---

# Git internals

**Git** is a content-addressed store of snapshots: every file version (blob), directory (tree) and commit is saved under the hash of its contents, and branches are just named pointers to commits. Knowing this model makes merge, rebase and recovering lost work easy to reason about.

## Where this fits

Most people learn Git as a list of commands, and it stays confusing because the commands are only a surface. Underneath is a small, elegant data structure. Once you see it, the commands become obvious, including the alarming ones: `rebase`, `reset`, detached HEAD.

That understanding is worth more than it used to be. Working with coding agents means many branches, many small commits, parallel working copies, frequent rollbacks and constant review of diffs. Version control is the safety net under all of it: the thing that makes an agent's mistake a one-command undo. This chapter builds Git's model from nothing, with code that computes the same hashes Git does. It supports the history-reading in [Code review and reading large codebases](./code-review-and-reading-code), the bisection in [Debugging methodology](./debugging) and the checkpoints in [Designing agent workflows and guardrails](./agent-workflows).

## The core idea: a content-addressed store of snapshots

Two sentences contain most of Git:

1. **Git is a key-value store where the key is a hash of the value.** You hand it some bytes, it stores them under the SHA-1 hash of those bytes, and you can get them back by hash. Identical content always has the same key, so it is stored once. Content cannot change without its key changing.
2. **A commit is a snapshot of the entire project, plus a pointer to the commit before it.** Not a diff. Diffs are computed on demand by comparing two snapshots.

Everything lives in the `.git` directory: the object store, and a handful of small files that are names pointing at objects.

## Three kinds of object

### Blobs: file contents

A **blob** stores the contents of one file, and nothing else. It has no name and no permissions. The key is the SHA-1 of a short header followed by the content:

```python
import hashlib


def git_object_id(kind, body):
    header = f"{kind} {len(body)}".encode() + b"\x00"      # e.g. b"blob 12\0"
    return hashlib.sha1(header + body).hexdigest()


# The same IDs that `git hash-object` prints:
assert git_object_id("blob", b"hello world\n") == "3b18e512dba79e4c8300dd08aeb37f8e728b8dad"
assert git_object_id("blob", b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"      # every empty file, everywhere
```

Git has used SHA-1 since its creation. Newer versions can also create repositories that use SHA-256, which changes the length of the IDs and nothing about the model.

Two files with the same contents, in any directory, under any name, in any commit, are one blob. A file that does not change between commits is not stored again.

### Trees: directories

A **tree** is a directory listing. Each entry has a mode (file, executable, subdirectory), a name, and the ID of a blob or of another tree.

```python
def tree_body(entries):
    """entries: list of (mode, name, object_id_hex), stored sorted by name."""
    body = b""
    for mode, name, object_id in sorted(entries, key=lambda entry: entry[1]):
        body += f"{mode} {name}".encode() + b"\x00" + bytes.fromhex(object_id)
    return body


hello_blob = git_object_id("blob", b"hello world\n")
root_tree = git_object_id("tree", tree_body([("100644", "hello.txt", hello_blob)]))
assert root_tree == "68aba62e560c0ebc3396e8ae9335232cd93a3f60"       # matches `git write-tree`
```

Because a tree contains the IDs of its children, the ID of the root tree depends on every file in the project. Change one byte in one deeply nested file, and that blob's ID changes, so its parent tree's ID changes, and so on up to the root. Structures like this are called **Merkle trees**. Two consequences: the root ID identifies the complete state of the project, and two snapshots can be compared quickly, because any subtree with the same ID is identical and can be skipped.

### Commits: snapshots with history

A **commit** is a small text object containing:

- the ID of one root **tree** (the snapshot),
- the IDs of zero or more **parent** commits,
- author, committer and timestamps,
- the message.

```python
def commit_body(tree, parents, who, when, message):
    lines = [f"tree {tree}"]
    lines += [f"parent {p}" for p in parents]
    lines += [f"author {who} {when}", f"committer {who} {when}", "", message]
    return ("\n".join(lines) + "\n").encode()


first = git_object_id("commit", commit_body(root_tree, [], "Ada <ada@example.com>", "1700000000 +0000", "first commit"))
assert first == "a2bf38fb80f3d548d9590d65150d4c59797dd5ce"           # matches `git commit-tree`

# Same snapshot and message, one second later: a completely different commit ID.
later = git_object_id("commit", commit_body(root_tree, [], "Ada <ada@example.com>", "1700000001 +0000", "first commit"))
assert later != first
```

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 640 250" width="640" role="img" aria-label="Two commits. Each points to a root tree. The second commit points to the first as its parent. The trees point to blobs, and a file unchanged between the two commits is one shared blob.">
  <defs>
    <marker id="git-arrow" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0 0 L10 4 L0 8 z" fill="currentColor"/></marker>
  </defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="60" y="20" width="130" height="50" rx="24"/><rect x="420" y="20" width="130" height="50" rx="24"/>
    <rect x="75" y="110" width="100" height="40"/><rect x="435" y="110" width="100" height="40"/>
    <rect x="20" y="195" width="130" height="40" rx="4"/><rect x="255" y="195" width="130" height="40" rx="4"/><rect x="490" y="195" width="130" height="40" rx="4"/>
    <path d="M420 45 L190 45" marker-end="url(#git-arrow)"/>
    <path d="M125 70 L125 110" marker-end="url(#git-arrow)"/><path d="M485 70 L485 110" marker-end="url(#git-arrow)"/>
    <path d="M105 150 L88 195" marker-end="url(#git-arrow)"/><path d="M150 150 L290 195" marker-end="url(#git-arrow)"/>
    <path d="M460 150 L350 195" marker-end="url(#git-arrow)"/><path d="M505 150 L550 195" marker-end="url(#git-arrow)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="125" y="50">commit A</text><text x="485" y="50">commit B</text>
    <text x="125" y="135">tree</text><text x="485" y="135">tree</text>
    <text x="85" y="220">blob: app.py v1</text><text x="320" y="220">blob: README</text><text x="555" y="220">blob: app.py v2</text>
    <g font-size="12">
      <text x="305" y="36">parent</text>
      <text x="320" y="182">unchanged file: one blob, shared</text>
    </g>
  </g>
</svg>
</div>
<figcaption>Commit B changed <code>app.py</code> and left the README alone. Each commit has a full snapshot, yet the unchanged file is stored once.</figcaption>
</figure>

Since a commit's ID covers its tree and its parents' IDs, **a commit ID identifies the entire history leading up to it**. You cannot alter an old commit, even by one character of its message, without giving it and every descendant a new ID. This is the fact behind every "rewriting history" warning: history is never edited in place. New commits are created, and names are moved to point at them.

Commits linked by parent pointers form a **directed acyclic graph** (DAG): arrows point from child to parent, a merge commit has two parents, and no commit can be its own ancestor (see [Graphs: BFS, DFS and grids](../dsa/graph-traversal)).

Storage is cheaper than "a full snapshot per commit" sounds. Unchanged files and directories are shared, objects are compressed, and Git periodically packs objects into **packfiles** in which similar objects are stored as deltas against each other. That is a storage optimization below the model. Logically, every commit is still a complete snapshot.

## Refs: names for commits

Forty-character hashes are unusable for people, so Git keeps **refs**: files containing a commit ID.

- A **branch** is a ref under `refs/heads/`. The file `.git/refs/heads/main` contains one commit ID. That is the whole branch: a movable pointer to one commit. "The commits on a branch" means the commits reachable from that pointer by following parents. Creating a branch writes one small file, which is why it is instant.
- A **tag** is a ref that is not meant to move, used to mark releases.
- A **remote-tracking branch** such as `origin/main` is your local record of where a branch was on the remote the last time you fetched.
- **HEAD** says what you currently have checked out. Normally it contains the name of a branch (`ref: refs/heads/main`). When you commit, Git creates the new commit with the current one as parent and moves *that branch* forward.

If HEAD contains a commit ID directly instead of a branch name, you are in **detached HEAD** state. You can look around and even commit, but no branch moves with you, so new commits are reachable only through HEAD and are easy to lose track of when you switch away. The fix is simply to create a branch there.

## The index: the staging area

Between your files and the object store sits the **index**: the proposed contents of the next commit. That makes three states of the project to keep in mind:

| Place | What it holds | Moved by |
|---|---|---|
| Working tree | the files on disk as you edit them | your editor |
| Index (staging area) | the snapshot that the next commit will record | `git add`, `git restore --staged` |
| HEAD commit | the last committed snapshot | `git commit` |

`git add` writes a blob for the file's current content and records it in the index. `git commit` turns the index into tree objects, creates a commit pointing at the root tree, and advances the current branch. `git status` and `git diff` are comparisons among the three: `git diff` shows working tree against index, and `git diff --staged` shows index against HEAD. The index is what lets you commit some of your changes and not others.

## A working model in fifty lines

To see how the commands follow from the structure, here is a toy repository: an object store, refs and HEAD. Snapshots are dictionaries from file name to content, instead of real trees, to keep it short.

```python
import json


class ToyRepo:
    def __init__(self):
        self.objects = {}                    # id -> commit dict (the content-addressed store)
        self.refs = {}                       # branch name -> commit id
        self.head = "main"                   # the current branch

    def commit(self, files, message, parents=None):
        if parents is None:
            tip = self.refs.get(self.head)
            parents = [tip] if tip else []
        body = {"files": files, "parents": parents, "message": message}
        commit_id = hashlib.sha1(json.dumps(body, sort_keys=True).encode()).hexdigest()[:8]
        self.objects[commit_id] = body
        self.refs[self.head] = commit_id     # committing moves the current branch, nothing else
        return commit_id

    def branch(self, name, at=None):
        self.refs[name] = at or self.refs[self.head]         # a branch is one pointer

    def switch(self, name):
        self.head = name

    def files(self, ref):
        return self.objects[self.refs.get(ref, ref)]["files"]

    def ancestors(self, commit_id):
        seen, stack = set(), [commit_id]
        while stack:
            current = stack.pop()
            if current not in seen:
                seen.add(current)
                stack.extend(self.objects[current]["parents"])
        return seen

    def log(self, ref):
        """First-parent history, newest first."""
        commit_id, messages = self.refs.get(ref, ref), []
        while commit_id:
            commit = self.objects[commit_id]
            messages.append(commit["message"])
            commit_id = commit["parents"][0] if commit["parents"] else None
        return messages


repo = ToyRepo()
c1 = repo.commit({"app.py": "v1", "README": "hi"}, "initial")
c2 = repo.commit({"app.py": "v2", "README": "hi"}, "improve app")
repo.branch("feature")                       # feature and main point at the same commit
assert repo.refs["feature"] == repo.refs["main"] == c2

repo.switch("feature")
f1 = repo.commit({"app.py": "v2", "README": "hi", "feature.py": "new"}, "add feature")
assert repo.refs["main"] == c2               # main did not move
assert repo.log("feature") == ["add feature", "improve app", "initial"]
```

## Merging

Now let `main` move too, so the branches have **diverged**:

```python
repo.switch("main")
m1 = repo.commit({"app.py": "v2", "README": "hello, world"}, "better readme")
```

A **merge** combines two lines of work. Git finds the **merge base**, the most recent commit that is an ancestor of both, and performs a **three-way merge**: for each file, compare the base, our side and their side.

| Base to ours | Base to theirs | Result |
|---|---|---|
| unchanged | unchanged | keep it |
| changed | unchanged | take ours |
| unchanged | changed | take theirs |
| changed | changed the same way | take it |
| changed | changed differently | **conflict**: a person must decide |

The base is what makes this possible. With only two versions you cannot tell "they added this line" from "we deleted it". Real Git applies the same table to regions within a file, which is why two people can edit different parts of one file without a conflict.

```python
def merge_base(repo, a, b):
    """Nearest common ancestor: walk back from b breadth-first until we meet an ancestor of a."""
    ancestors_of_a = repo.ancestors(a)
    queue = [b]
    while queue:
        current = queue.pop(0)
        if current in ancestors_of_a:
            return current
        queue.extend(repo.objects[current]["parents"])
    return None


def three_way(base, ours, theirs):
    merged, conflicts = {}, []
    for name in sorted(set(base) | set(ours) | set(theirs)):
        b, o, t = base.get(name), ours.get(name), theirs.get(name)
        if o == t or t == b:
            result = o                       # both agree, or only we changed it
        elif o == b:
            result = t                       # only they changed it
        else:
            conflicts.append(name)           # both changed it, differently
            continue
        if result is not None:               # None means the file was deleted
            merged[name] = result
    return merged, conflicts


def merge(repo, other):
    ours, theirs = repo.refs[repo.head], repo.refs[other]
    base = merge_base(repo, ours, theirs)
    if base == theirs:
        return "already up to date"
    if base == ours:
        repo.refs[repo.head] = theirs        # fast-forward: just move the pointer
        return "fast-forward"
    files, conflicts = three_way(repo.files(base), repo.files(ours), repo.files(theirs))
    if conflicts:
        return f"conflict in {conflicts}"
    repo.commit(files, f"merge {other}", parents=[ours, theirs])     # a commit with two parents
    return "merge commit"


assert merge_base(repo, m1, f1) == c2
assert merge(repo, "feature") == "merge commit"
merged_id = repo.refs["main"]
assert repo.objects[merged_id]["parents"] == [m1, f1]
assert repo.files("main") == {"app.py": "v2", "README": "hello, world", "feature.py": "new"}
```

Two special cases fall out of the same logic. If the other branch is already an ancestor, there is nothing to do. If *our* branch is an ancestor of theirs (we have done nothing since they branched), no merge commit is needed: the branch pointer simply moves forward. That is a **fast-forward**.

```python
repo.switch("feature")
assert merge(repo, "main") == "fast-forward"         # feature is behind main: slide it forward
assert repo.refs["feature"] == merged_id
```

A conflict is Git declining to guess:

```python
conflict_demo = ToyRepo()
conflict_demo.commit({"config": "timeout=30"}, "base")
conflict_demo.branch("other")
conflict_demo.commit({"config": "timeout=60"}, "raise timeout")
conflict_demo.switch("other")
conflict_demo.commit({"config": "timeout=10"}, "lower timeout")
conflict_demo.switch("main")
assert merge(conflict_demo, "other") == "conflict in ['config']"
```

In real Git the working file then contains both versions between `<<<<<<<`, `=======` and `>>>>>>>` markers. You edit it to the correct result, `git add` it, and complete the merge. Resolving a conflict is a real decision about what the code should be. Picking one side to make the markers go away is how working changes get silently discarded.

## Rebasing

**Rebase** solves the same problem, bringing diverged work together, in a different way. Instead of joining two lines with a merge commit, it **replays** your commits on top of the other branch:

1. Find the merge base of your branch and the target.
2. For each of your commits since the base, in order, compute the change it made relative to its parent.
3. Apply that change on top of the target's tip, creating a **new** commit each time.
4. Move your branch pointer to the last new commit.

```python
def rebase(repo, onto):
    """Replay the current branch's commits (since the merge base) on top of `onto`."""
    tip, target = repo.refs[repo.head], repo.refs[onto]
    base = merge_base(repo, tip, target)
    to_replay, current = [], tip
    while current != base:                              # collect our commits, oldest first
        to_replay.insert(0, current)
        current = repo.objects[current]["parents"][0]
    new_tip = target
    for old_id in to_replay:
        old = repo.objects[old_id]
        parent_files = repo.files(old["parents"][0])
        files, conflicts = three_way(parent_files, repo.files(new_tip), old["files"])
        assert not conflicts, "a real rebase would stop here and ask you to resolve"
        repo.refs[repo.head] = new_tip
        new_tip = repo.commit(files, old["message"])    # same change, new parent, so a new ID
    return to_replay, new_tip


story = ToyRepo()
base_commit = story.commit({"app.py": "v1"}, "initial")
story.branch("feature")
main_tip = story.commit({"app.py": "v1", "docs.md": "docs"}, "add docs")           # main moves on
story.switch("feature")
old_a = story.commit({"app.py": "v1", "a.py": "a"}, "add a")
old_b = story.commit({"app.py": "v1", "a.py": "a", "b.py": "b"}, "add b")

replayed, new_tip = rebase(story, onto="main")
assert replayed == [old_a, old_b]
assert story.log("feature") == ["add b", "add a", "add docs", "initial"]            # linear history
assert story.files("feature") == {"app.py": "v1", "docs.md": "docs", "a.py": "a", "b.py": "b"}
assert new_tip not in (old_a, old_b)                    # the rebased commits are new objects
assert old_b in story.objects                           # the originals still exist, now unnamed
```

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 640 230" width="640" role="img" aria-label="Before: main has commits 1, 2, 3 and feature branches from 2 with commits A and B. After a merge: a new merge commit M has parents 3 and B. After a rebase: copies A prime and B prime sit on top of 3 in a straight line, and the original A and B are no longer referenced.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <circle cx="60" cy="60" r="15"/><circle cx="120" cy="60" r="15"/><circle cx="180" cy="60" r="15"/><circle cx="250" cy="60" r="15"/>
    <circle cx="165" cy="115" r="15"/><circle cx="220" cy="115" r="15"/>
    <path d="M75 60 L105 60 M135 60 L165 60 M195 60 L235 60 M129 72 L153 105 M180 115 L205 115 M232 106 L243 74"/>
    <circle cx="380" cy="60" r="15"/><circle cx="440" cy="60" r="15"/><circle cx="500" cy="60" r="15"/><circle cx="555" cy="60" r="15"/><circle cx="610" cy="60" r="15"/>
    <path d="M395 60 L425 60 M455 60 L485 60 M515 60 L540 60 M570 60 L595 60"/>
    <circle cx="470" cy="115" r="15" stroke-dasharray="4 3"/><circle cx="525" cy="115" r="15" stroke-dasharray="4 3"/>
    <path d="M449 72 L460 103 M485 115 L510 115" stroke-dasharray="4 3"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="60" y="65">1</text><text x="120" y="65">2</text><text x="180" y="65">3</text><text x="250" y="65">M</text>
    <text x="165" y="120">A</text><text x="220" y="120">B</text>
    <text x="380" y="65">1</text><text x="440" y="65">2</text><text x="500" y="65">3</text><text x="555" y="65">A'</text><text x="610" y="65">B'</text>
    <text x="470" y="120">A</text><text x="525" y="120">B</text>
    <text x="155" y="24">merge</text><text x="495" y="24">rebase</text>
    <g font-size="12">
      <text x="155" y="165">M has two parents: 3 and B.</text><text x="155" y="182">History shows what happened.</text>
      <text x="495" y="165">A' and B' are new commits with new IDs.</text><text x="495" y="182">The old A and B are abandoned.</text>
      <text x="320" y="218">both end with the same files; they differ in the shape of the history</text>
    </g>
  </g>
</svg>
</div>
<figcaption>Merge preserves the two lines of work and joins them. Rebase rewrites one line so that it starts from the other's tip.</figcaption>
</figure>

### Merge or rebase?

| | Merge | Rebase |
|---|---|---|
| History | true record, with branches and joins | linear, as if the work happened in sequence |
| Existing commits | untouched | replaced by new commits with new IDs |
| Conflicts | resolved once, in the merge commit | may need resolving at each replayed commit |
| Safe on shared branches | yes | **no** |
| Good for | integrating finished work, public branches | tidying your own unpublished work, updating a feature branch |

The rule that prevents nearly all rebase disasters: **do not rebase commits that other people have based work on.** Rebasing replaces commits with new ones. Anyone who built on the old commits now has a history that conflicts with yours, and pushing the rewritten branch requires a force push that discards the remote's version. On a branch only you use, rebase freely. On a shared branch, merge. If you must force-push your own branch, use `git push --force-with-lease`, which refuses if the remote has commits you have not seen.

**Interactive rebase** (`git rebase -i`) uses the same replay machinery to edit your own recent history before sharing it: reorder commits, squash several into one, reword messages, drop mistakes. It is how a messy series of work-in-progress commits becomes a few clean ones that a reviewer can follow. Related commands are small variations: `git cherry-pick` replays one commit somewhere else, `git commit --amend` replaces the last commit with a corrected one, and a **squash merge** applies a whole branch's combined change as a single new commit.

## Moving pointers, and getting work back

Because commits are immutable, the commands that feel destructive only move refs or change the working tree.

| Command | What it does to the model |
|---|---|
| `git switch <branch>` | points HEAD at another branch and updates the index and working tree to match |
| `git reset --soft <commit>` | moves the current branch pointer. Index and working tree are untouched |
| `git reset --mixed <commit>` (the default) | moves the branch and resets the index. Working tree untouched |
| `git reset --hard <commit>` | moves the branch and overwrites index **and working tree**. Uncommitted changes are lost |
| `git revert <commit>` | creates a **new** commit that applies the inverse change. Nothing is rewritten, so it is safe on shared branches |
| `git restore <file>` | overwrites a working file from the index or a commit |
| `git stash` | saves uncommitted changes as commits off to the side and cleans the working tree |

When a ref moves away from a commit, the commit does not vanish. It becomes **unreachable**: no name leads to it. Git keeps a **reflog**, a local journal of every position HEAD and each branch has held. `git reflog` lists them, and you can bring anything back by pointing a branch at it:

```python
# In the toy model: after the rebase, the old tip is unnamed but still in the store.
assert old_b not in story.ancestors(story.refs["feature"])      # unreachable from the branch
story.branch("rescued", at=old_b)                               # like: git branch rescued <id from reflog>
assert story.log("rescued") == ["add b", "add a", "initial"]    # the pre-rebase history is back
```

Unreachable objects are eventually removed by garbage collection, but reflog entries protect them for weeks by default. The practical rule: **anything that was ever committed is recoverable for a long time. Anything never committed is not.** The only truly dangerous commands are those that discard *uncommitted* work: `reset --hard`, `restore`, `checkout` of a file, `clean`. So commit early and often. A commit is a free checkpoint that you can reshape later with an interactive rebase.

## Remotes

Git is **distributed**: every clone has the whole object store and full history. Collaboration is an exchange of objects and ref updates between repositories.

- `git fetch` downloads objects you lack and updates remote-tracking refs such as `origin/main`. It never touches your branches or files. It is always safe.
- `git pull` is `fetch` followed by a merge (or, with `--rebase`, a rebase) of the remote branch into yours.
- `git push` uploads your objects and asks the remote to move its branch to your commit. The remote accepts only if that is a fast-forward, meaning your commit descends from its current one. Otherwise someone pushed first, and you must fetch and integrate before trying again.

Because objects are content-addressed, synchronization is efficient: both sides compare IDs and send only what is missing, and data corrupted in transit cannot match its hash.

**Worktrees** are worth knowing in agent-heavy workflows: `git worktree add ../fix-123 -b fix-123` checks out another branch into a separate directory backed by the same object store. Several agents, or you and an agent, can each work in an isolated directory on a different branch without stepping on each other's files, and without cloning the repository again.

## Using history

The model pays off when you ask questions of the history:

- `git log --oneline --graph --all` draws the commit graph.
- `git log -S"some_function"` finds commits that added or removed that string (the "pickaxe").
- `git blame <file>` shows the last commit to touch each line. Follow it to the commit message to learn why.
- `git diff A..B` compares two snapshots. `git diff A...B` (three dots) shows what B changed since its merge base with A, which is what a pull request displays.
- `git bisect` binary-searches the graph for the commit that introduced a bug ([Debugging methodology](./debugging)).

All of these are more useful when commits are small, each does one thing, each leaves the project working, and the message explains why.

## Common traps

- **Thinking a commit is a diff.** It is a snapshot. Diffs are derived. This is why cherry-picking or reverting can conflict: the change is re-computed against a different base.
- **Thinking a branch is a container of commits.** It is a pointer to one commit. Deleting a branch deletes a pointer.
- **Rebasing or amending shared history,** then force-pushing over colleagues' work.
- **`reset --hard` or `checkout .` with uncommitted changes.** That work was never in the object store and is gone.
- **Committing in detached HEAD and switching away.** The commits are still there. Find them with `git reflog` and put a branch on them.
- **Resolving conflicts by taking one side wholesale.** The other side's change disappears without any error.
- **Confusing `revert` with `reset`.** Revert adds a new commit that undoes a change. Reset moves a branch backward.
- **Committing secrets.** Removing the file in a later commit does not remove it from history, and anyone with the repository can read it. Rotate the secret immediately, then clean the history ([Security fundamentals](./security-fundamentals)).
- **Huge commits mixing unrelated changes.** They cannot be reviewed, reverted or bisected cleanly.
- **`git add .` without looking.** Check `git status` and `git diff --staged` before committing, especially after an agent has been working in the directory.

## Explain it simply

Git is a photo album for a project. Every commit is a complete photograph of all your files at one moment, with a note saying which photograph came before it. To save space, the album never stores the same picture of a file twice: if a file did not change, the new photograph just points at the old picture. Each photograph gets a fingerprint computed from everything in it, including the fingerprint of the one before, so nobody can alter an old photograph without every later fingerprint changing. A branch is nothing more than a sticky note that says "the latest photograph of this line of work is this one", and making a commit moves the sticky note forward. Merging takes two lines of photographs and makes a new one that combines them. Rebasing re-takes your recent photographs as if you had started from where the other line is now. And since old photographs are never thrown out right away, moving a sticky note to the wrong place is almost always fixable.

## Practice questions

1. What are Git's three main object types, and what does each contain?
2. Two files in different directories have identical contents. How many blobs does Git store? Why?
3. Why does changing an old commit's message change the ID of every commit after it?
4. What exactly is a branch? What does `git commit` change?
5. What are the working tree, the index and HEAD? Which pairs do `git diff` and `git diff --staged` compare?
6. Describe a three-way merge. Why is the merge base needed, and when does a conflict occur?
7. When is a merge a fast-forward?
8. What does rebase do, step by step? Why do the rebased commits have new IDs?
9. State the rule about when not to rebase, and explain what goes wrong if you break it.
10. You ran `git reset --hard HEAD~3` and realize you needed those commits. How do you get them back? What could you not get back?
11. What is the difference between `git revert` and `git reset`, and which is appropriate on a shared branch?

::: details Answers
1. A blob holds one file's contents (no name). A tree holds a directory listing: for each entry a mode, a name and the ID of a blob or subtree. A commit holds the ID of a root tree, the IDs of its parent commits, author and committer information, and a message.
2. One. A blob's ID is a hash of its content alone, and names live in trees, so identical content is the same object.
3. A commit's ID is a hash of its content, which includes its message and its parents' IDs. Changing the message changes that commit's ID, which changes the content (the parent field) of its child, and so on down every descendant.
4. A ref: a file holding one commit ID. `git commit` writes tree objects from the index, creates a commit whose parent is the current commit, and moves the current branch (the one HEAD names) to the new commit.
5. The working tree is the files on disk. The index is the staged snapshot for the next commit. HEAD is the currently checked-out commit (through a branch). `git diff` compares working tree with index. `git diff --staged` compares index with HEAD.
6. For each file or region, compare the base version with ours and with theirs. If only one side changed it, take that side. If both made the same change, take it. If both changed it differently, report a conflict. The base is needed to tell which side changed: with only two versions you cannot distinguish an addition on one side from a deletion on the other.
7. When the current branch's tip is an ancestor of the branch being merged, so the current branch has no commits of its own since they diverged. Git just moves the pointer forward and creates no merge commit.
8. It finds the merge base with the target, takes each of your commits since the base in order, computes the change each made relative to its parent, applies that change on top of the target's tip as a new commit, and finally moves your branch to the last new commit. The new commits have different parents (and usually different trees and timestamps), so their hashes differ.
9. Do not rebase commits that others have built on or that live on a shared branch. Rebasing replaces those commits with new ones. Other people's work still descends from the old ones, so histories diverge, and pushing requires a force push that can discard their commits from the remote.
10. Run `git reflog`, find the entry for the commit the branch pointed to before the reset, and `git reset --hard <that id>` or create a branch at it. Committed work is recoverable while the reflog retains it. Uncommitted changes in the working tree that the hard reset overwrote cannot be recovered.
11. `git revert` creates a new commit that undoes an earlier commit's change, leaving history intact. `git reset` moves a branch pointer to a different commit, dropping commits from the branch. On a shared branch use revert, because it does not rewrite history that others have.
:::

## Further reading

- Scott Chacon and Ben Straub, [Pro Git](https://git-scm.com/book/en/v2), second edition, free online under CC BY-NC-SA 3.0. Chapter 10, "Git Internals", covers objects, refs and packfiles. Chapter 3 covers branching, merging and rebasing. Section 7.7, "Reset Demystified", explains the three trees.
- [Git documentation: gitglossary](https://git-scm.com/docs/gitglossary) and [git-rebase](https://git-scm.com/docs/git-rebase), [git-reflog](https://git-scm.com/docs/git-reflog), [git-worktree](https://git-scm.com/docs/git-worktree).
- [Git documentation: gitcore-tutorial](https://git-scm.com/docs/gitcore-tutorial), which builds a repository using only the low-level commands.
- Mary Rose Cook, [Git from the inside out](https://maryrosecook.com/blog/post/git-from-the-inside-out), an essay that follows the object graph through a series of commands.
- John Wiegley, [Git from the Bottom Up](https://jwiegley.github.io/git-from-the-bottom-up/), free online.
- [Python documentation: `hashlib`](https://docs.python.org/3/library/hashlib.html).
