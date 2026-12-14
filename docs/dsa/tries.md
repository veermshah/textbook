---
title: "Tries"
description: "Prefix trees from the ground up: structure, why lookups cost only the key's length, wildcard and grid search, and a comparison against simpler approaches."
seoTitle: "Tries (prefix trees) explained, with Python code"
---

# Tries

A **trie** (prefix tree) stores strings character by character along paths from the root, so all words with a common prefix share the same branch. Looking up a word or a prefix takes time proportional to its length, regardless of how many words are stored.

## Where this fits

A hash set answers one question about strings quickly: "is exactly this string present?". It cannot answer "does any stored string **start with** this?", because hashing scrambles strings so that similar ones land far apart. A **trie** (usually pronounced "try", from re**trie**val, and also called a **prefix tree**) is a [tree](./trees) that stores strings so that strings with a common prefix share a common path. Prefix questions become a short walk from the root.

Tries are behind autocomplete, spell checkers, the longest-prefix matching that routers use on IP addresses, and the dictionary-matching algorithm Aho-Corasick. In problem solving they show up whenever you search for many words at once, and they combine naturally with [backtracking](./backtracking): the trie tells the search which branches are dead.

## The structure

- The root stands for the empty string.
- Each edge is labelled with one character.
- Each node stands for the string spelled by the edge labels on the path from the root. So every node is a **prefix** of at least one stored word.
- A node carries a flag saying whether its string is itself a stored word.

<!--FIG:trie-words-->
<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 222 246" width="222" role="img" aria-label="A trie holding the words to, tea, ten, in and inn">
<defs><marker id="arrtrie1" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
<g fill="none" stroke="currentColor" stroke-width="1.5">
<path d="M132.0 40.0 L69.0 78.0"/>
<path d="M69.0 104.0 L27.0 142.0"/>
<path d="M69.0 104.0 L111.0 142.0"/>
<path d="M111.0 168.0 L83.0 206.0"/>
<path d="M111.0 168.0 L139.0 206.0"/>
<path d="M132.0 40.0 L195.0 78.0"/>
<path d="M195.0 104.0 L195.0 142.0"/>
<path d="M195.0 168.0 L195.0 206.0"/>
<rect x="109.0" y="14.0" width="46" height="26" rx="4"/>
<rect x="56.0" y="78.0" width="26" height="26" rx="4"/>
<rect x="14.0" y="142.0" width="26" height="26" rx="4" stroke-width="2.6"/>
<rect x="98.0" y="142.0" width="26" height="26" rx="4"/>
<rect x="70.0" y="206.0" width="26" height="26" rx="4" stroke-width="2.6"/>
<rect x="126.0" y="206.0" width="26" height="26" rx="4" stroke-width="2.6"/>
<rect x="182.0" y="78.0" width="26" height="26" rx="4"/>
<rect x="182.0" y="142.0" width="26" height="26" rx="4" stroke-width="2.6"/>
<rect x="182.0" y="206.0" width="26" height="26" rx="4" stroke-width="2.6"/>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle">
<text x="132.0" y="31.6">root</text>
<text x="69.0" y="95.5">t</text>
<text x="27.0" y="159.6">o</text>
<text x="111.0" y="159.6">e</text>
<text x="83.0" y="223.6">a</text>
<text x="139.0" y="223.6">n</text>
<text x="195.0" y="95.5">i</text>
<text x="195.0" y="159.6">n</text>
<text x="195.0" y="223.6">n</text>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" opacity="0.8">
<text x="27.0" y="181.0">to</text>
<text x="83.0" y="245.0">tea</text>
<text x="139.0" y="245.0">ten</text>
<text x="214.0" y="159.0" text-anchor="start">in</text>
<text x="195.0" y="245.0">inn</text>
</g>
</svg>
</div>
<figcaption>A trie holding <code>to</code>, <code>tea</code>, <code>ten</code>, <code>in</code> and <code>inn</code>. Bold nodes have the end-of-word flag. The word a node stands for is spelled by the letters on the path from the root.</figcaption>
</figure>
<!--/FIG-->

Two things to notice in the figure:

- `tea` and `ten` share the nodes for `t` and `te`. Shared prefixes are stored once.
- `in` is a word and also a prefix of `inn`. Without the end-of-word flag there would be no way to tell "the word `in` was inserted" apart from "`in` is merely on the way to `inn`". The flag is not optional.

## Implementation

Each node needs a mapping from character to child and the flag. A dictionary per node is the simplest choice in Python.

```python
class TrieNode:
    def __init__(self):
        self.children = {}        # character -> TrieNode
        self.is_word = False


class Trie:
    def __init__(self):
        self.root = TrieNode()

    def insert(self, word):
        node = self.root
        for ch in word:
            if ch not in node.children:
                node.children[ch] = TrieNode()
            node = node.children[ch]
        node.is_word = True

    def _walk(self, text):
        """Follow text from the root. Returns the node reached, or None if the path breaks."""
        node = self.root
        for ch in text:
            node = node.children.get(ch)
            if node is None:
                return None
        return node

    def search(self, word):
        node = self._walk(word)
        return node is not None and node.is_word

    def starts_with(self, prefix):
        return self._walk(prefix) is not None


trie = Trie()
for w in ["to", "tea", "ten", "in", "inn"]:
    trie.insert(w)

assert trie.search("tea") and trie.search("in") and trie.search("inn")
assert not trie.search("te")              # a prefix, but not an inserted word
assert trie.starts_with("te") and not trie.starts_with("ta")
```

This is [208. Implement Trie (Prefix Tree)](https://leetcode.com/problems/implement-trie-prefix-tree/). `search` and `starts_with` are the same walk. They differ only in what they ask of the node at the end.

### Why it is correct

The structure maintains one invariant: **a node exists for string $p$ exactly when $p$ is a prefix of some inserted word**, and its flag is set exactly when $p$ itself was inserted. `insert` preserves it, because it creates precisely the nodes for the prefixes of the new word and flags the last one. Given the invariant, `starts_with(p)` is "does the node for `p` exist" and `search(w)` is "does it exist with the flag set".

### Cost

Let $L$ be the length of the string in the call.

| Operation | Time | Notes |
|---|---|---|
| `insert` | $O(L)$ | Creates at most $L$ nodes |
| `search`, `starts_with` | $O(L)$ | Independent of how many words are stored |
| Space | $O(\text{total characters inserted})$ nodes in the worst case | Less when prefixes are shared |

The lookup time does not depend on $n$, the number of stored words. A hash set also takes $O(L)$ per lookup (it has to read the whole string to hash it), so for exact matching the two are equal on paper and the hash set is faster in practice. The trie earns its keep through what the walk gives you along the way: at every step you know whether the text so far is still a prefix of something, and you can stop the moment it is not.

Memory is the trie's weak point. Every node is an object with its own dictionary, which in Python costs far more than the one character it represents. Alternatives: a fixed array of 26 child slots per node (fast, wasteful for sparse nodes), a dictionary of dictionaries with a sentinel key (compact to write, used below), or compressing chains of single-child nodes into one edge (a **radix tree**).

### What else can answer prefix questions?

A sorted list can. All strings with a given prefix are contiguous in sorted order, so [binary search](./binary-search) finds them in $O(L \log n)$. For a fixed dictionary that is often the simplest tool. A trie is better when words are inserted over time, when you are matching character by character as input arrives, or when you walk it in step with another search.

## Collecting words under a prefix

Autocomplete is a walk to the prefix node followed by a depth-first traversal of everything below it:

```python
def words_with_prefix(trie, prefix):
    start = trie._walk(prefix)
    found = []

    def collect(node, path):
        if node.is_word:
            found.append(prefix + "".join(path))
        for ch in sorted(node.children):
            path.append(ch)                   # choose
            collect(node.children[ch], path)  # explore
            path.pop()                        # undo

    if start is not None:
        collect(start, [])
    return found


assert words_with_prefix(trie, "t") == ["tea", "ten", "to"]
assert words_with_prefix(trie, "in") == ["in", "inn"]
assert words_with_prefix(trie, "x") == []
```

That inner function is the choose, explore, undo pattern from [Backtracking](./backtracking), run over the trie instead of an abstract decision tree.

Production autocomplete stores the top-k completions at every node; see [More worked designs](../system-design/more-worked-designs#case-study-3-search-typeahead).

## Wildcards

[211. Design Add and Search Words Data Structure](https://leetcode.com/problems/design-add-and-search-words-data-structure/) adds a `.` that matches any single character. A normal character follows one edge. A wildcard has to try every edge, so the search becomes a small backtracking search:

```python
def search_with_dots(trie, pattern):
    def match(node, i):
        if i == len(pattern):
            return node.is_word
        ch = pattern[i]
        if ch == ".":
            return any(match(child, i + 1) for child in node.children.values())
        child = node.children.get(ch)
        return child is not None and match(child, i + 1)

    return match(trie.root, 0)


assert search_with_dots(trie, "t.n") and search_with_dots(trie, "..") and search_with_dots(trie, "i.n")
assert not search_with_dots(trie, "t..n") and not search_with_dots(trie, ".")
```

Without dots this is $O(L)$. Each dot multiplies the work by up to the alphabet size, so the worst case is exponential in the number of dots, bounded by the size of the trie.

## Searching for many words at once

[212. Word Search II](https://leetcode.com/problems/word-search-ii/) gives a grid of letters and a list of words, and asks which words can be traced through adjacent cells without reusing a cell. Running a separate grid search per word repeats the same exploration for every word. The better idea: run **one** search from each cell, and carry a trie node along. The node tells you, at every step, whether the path so far is a prefix of any word at all. If it is not, the whole branch is cut. This is feasibility pruning in the sense of [Branch and bound and pruning](./branch-and-bound).

```python
def find_words(board, words):
    END = "$"                                 # sentinel key marking a complete word
    root = {}
    for w in words:
        node = root
        for ch in w:
            node = node.setdefault(ch, {})
        node[END] = w

    rows, cols = len(board), len(board[0])
    found = []

    def explore(r, c, node):
        ch = board[r][c]
        nxt = node.get(ch)
        if nxt is None:
            return                            # no word continues this way: prune
        word = nxt.pop(END, None)             # report each word once
        if word is not None:
            found.append(word)
        board[r][c] = "#"                     # choose: mark the cell as in use
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < rows and 0 <= cc < cols and board[rr][cc] != "#":
                explore(rr, cc, nxt)
        board[r][c] = ch                      # undo
        if not nxt:
            del node[ch]                      # this branch has no words left: trim it

    for r in range(rows):
        for c in range(cols):
            explore(r, c, root)
    return found


grid = [list("oaan"), list("etae"), list("ihkr"), list("iflv")]
assert sorted(find_words(grid, ["oath", "pea", "eat", "rain"])) == ["eat", "oath"]
assert grid[0] == list("oaan")                # the board was restored
```

The trie here is a dictionary of dictionaries, with the whole word stored under a sentinel key at its last node. Removing a word when it is found, and deleting branches that have become empty, keeps the search from walking paths that can no longer produce anything new.

## Worked comparison: the Word Container problem

Here is a problem where a trie is one of three reasonable answers, and the interesting part is knowing when each one wins.

**Problem.** Given $n$ distinct words, each of length at most $m$, find every word that occurs inside another word of the list as a contiguous substring. For `["card", "car", "scar", "art", "cart"]` the answer is `car` (inside `card`, `scar` and `cart`) and `art` (inside `cart`).

### Approach 1: brute force over pairs

Test every ordered pair with a substring check.

```python
def contained_brute(words):
    return {a for a in words for b in words if a != b and a in b}


assert contained_brute(["card", "car", "scar", "art", "cart"]) == {"car", "art"}
```

There are $n^2$ pairs, and a substring test costs $O(m)$ with a good algorithm, so the time is $O(n^2 \cdot m)$ and the extra space is $O(1)$. It is quadratic in the number of words.

### Approach 2: a set of all substrings

Generate every proper substring of every word, put them all in a hash set, and look each word up. (Proper, meaning shorter than the word it came from: since the words are distinct, a word that contains another must be longer than it.)

```python
def contained_substring_set(words):
    pieces = set()
    for w in words:
        for i in range(len(w)):
            for j in range(i + 1, len(w) + 1):
                if j - i < len(w):            # proper substrings only
                    pieces.add(w[i:j])
    return {w for w in words if w in pieces}


assert contained_substring_set(["card", "car", "scar", "art", "cart"]) == {"car", "art"}
```

A word of length $m$ has about $m^2 / 2$ substrings, and building and hashing each costs up to $O(m)$, so the time is $O(n \cdot m^3)$. The set can hold $O(n \cdot m^2)$ strings. It is linear in the number of words but cubic in their length.

### Approach 3: a trie of the words

Insert all words into a trie. Then treat each word as a text: from every starting position, walk the trie along the text for as long as the path exists. Every end-of-word node passed on the way is a word occurring at that position.

```python
def contained_trie(words):
    END = "$"
    root = {}
    for w in words:
        node = root
        for ch in w:
            node = node.setdefault(ch, {})
        node[END] = w

    found = set()
    for w in words:
        for start in range(len(w)):
            node = root
            for i in range(start, len(w)):
                node = node.get(w[i])
                if node is None:
                    break                     # nothing in the list continues this way
                hit = node.get(END)
                if hit is not None and hit != w:
                    found.add(hit)
    return found


assert contained_trie(["card", "car", "scar", "art", "cart"]) == {"car", "art"}


def test_word_container_versions_agree():
    import random
    rng = random.Random(4)
    for _ in range(200):
        words = list({"".join(rng.choice("ab") for _ in range(rng.randint(1, 5)))
                      for _ in range(rng.randint(0, 8))})
        expected = contained_brute(words)
        assert contained_substring_set(words) == expected
        assert contained_trie(words) == expected
```

Building costs $O(n \cdot m)$. Each of the $n$ words has up to $m$ starting positions, and each walk takes at most $m$ steps, so the total is $O(n \cdot m^2)$ time and $O(n \cdot m)$ space. No substring is ever built or hashed, and walks usually stop early.

### When each one wins

| Approach | Time | Extra space | Wins when |
|---|---|---|---|
| Pairs | $O(n^2 m)$ | $O(1)$ | Few words, of any length. Also the least code. |
| Substring set | $O(n m^3)$ | $O(n m^2)$ | Many short words |
| Trie | $O(n m^2)$ | $O(n m)$ | Many words and not-so-short words. Never worse than the set by more than constants. |

Dividing the bounds: pairs beat the substring set when $n$ is smaller than about $m^2$, and pairs beat the trie when $n$ is smaller than about $m$. Asymptotic bounds hide constant factors, though, and in Python those are large: `a in b` and set operations run in C, while a trie walk is a Python-level loop. So I measured. These are single-machine timings with Python 3.13 on random strings over a 4-letter alphabet (8 letters for the 20,000-word row), best of three runs:

| Words | Lengths | Pairs | Substring set | Trie |
|---|---|---|---|---|
| 5,000 | 2 to 10 | 0.74 s | 0.013 s | 0.014 s |
| 20,000 | 2 to 10 | 12.0 s | 0.067 s | 0.061 s |
| 300 | 50 to 300 | 0.019 s | 1.94 s | 0.021 s |
| 2,000 | 20 to 60 | 0.23 s | 0.36 s | 0.037 s |

The shape matches the analysis. With many short words the quadratic pair loop is hundreds of times slower. With a few long words the substring set drowns in substrings. The trie is at or near the best in every row. Random text flatters the trie, because walks break after a few characters. Repetitive text (long runs of one letter) would push it toward its $O(n \cdot m^2)$ bound. Treat the numbers as an illustration, not a benchmark.

### Beyond the trie: Aho-Corasick

The trie approach restarts from the root at every position of the text, re-reading characters it has already seen. The **Aho-Corasick algorithm** removes the restarts. It adds a **failure link** to every trie node, pointing to the node for the longest proper suffix of the current string that is also a prefix in the trie. When the next character does not match, the search follows the failure link instead of starting over, the same idea as the Knuth-Morris-Pratt algorithm for a single pattern. The text is then scanned once, and the total time is linear in the length of the patterns plus the text plus the number of matches reported. For Word Container that is $O(n \cdot m)$ plus the matches. It is the standard tool when you need to find many fixed patterns in a long text.

For the single-pattern version of failure links, see the prefix function in [String algorithms](./string-algorithms#the-prefix-function-and-kmp).

## Variants worth knowing

- **Counts on nodes.** Store how many words pass through each node to answer "how many words start with this prefix?" in $O(L)$, and to support deletion.
- **Binary tries.** Insert numbers bit by bit, most significant bit first. Used for "maximum XOR of two numbers" problems: for each number, walk the trie preferring the opposite bit at every level (see [Bit manipulation](./bit-manipulation)).
- **Radix trees** (compressed tries) merge chains of single-child nodes. **Suffix trees** and suffix arrays index all suffixes of one text to answer substring queries (see [String algorithms](./string-algorithms#suffix-arrays-briefly)).

## Common traps

- **No end-of-word flag.** Then every prefix looks like a stored word. Mark the last node on insert, and check the mark in `search`.
- **Confusing `search` and `starts_with`.** They walk identically. Only `search` requires the flag.
- **Creating nodes during lookups.** `node.children[ch]` on a `defaultdict`, or `setdefault` in a search, silently inserts. Use `.get` when reading.
- **A sentinel that can collide with real data.** If the words may contain `$`, a dict-of-dicts trie using `"$"` as the end marker breaks. Use a separate attribute or an object that cannot be a character.
- **Reporting the same word many times** in grid search. Remove or clear the word marker once found.
- **Forgetting to restore the grid cell** after exploring from it (a missing undo, as in [Backtracking](./backtracking)).
- **Reaching for a trie when a set is enough.** If all you need is exact membership, a hash set is simpler and faster.

## Explain it simply

Think of how a paper dictionary is organized. All the words starting with "c" are in one section. Inside it, all the "ca" words are together, then inside that the "cat" words, and so on. You never compare your word against every entry. You just follow its letters, one at a time, into smaller and smaller sections.

A trie is that organization turned into a diagram. Start at a single point. For each letter of the word, follow the branch with that letter, growing a new branch if none exists. Words that begin the same way travel along the same branches before splitting apart. To check whether anything starts with "ca", follow "c" and then "a". If the branches are there, something does. If a branch is missing, nothing does, and you know that after two steps, however many thousands of words are stored.

## Practice questions

1. What does a node in a trie represent, and what does its end-of-word flag mean?
2. Why can a hash set not answer "does any stored word start with this prefix?" efficiently?
3. What are the time costs of `insert`, `search` and `starts_with`, and what do they not depend on?
4. Insert `in` and `inn` into an empty trie. How many nodes exist besides the root, and which have the flag set?
5. How does a wildcard character change the search, and what happens to the cost?
6. In Word Search II, what does carrying a trie node through the grid search buy you compared with searching for each word separately?
7. For the Word Container problem, give the time complexity of the pair, substring-set and trie approaches.
8. With 50 words of length 10,000 each, which Word Container approach would you pick, and why?
9. What does a failure link in Aho-Corasick point to, and what does it save?
10. Name one way to answer prefix queries without a trie.

::: details Answers
1. The string spelled by the path from the root, which is a prefix of at least one stored word. The flag says that this exact string was inserted as a word.
2. A hash depends on the whole string, and strings sharing a prefix get unrelated hashes, so there is nothing to look up for a prefix short of scanning all the words.
3. All $O(L)$ in the length of the argument. They do not depend on the number of words stored.
4. Three nodes: `i`, `in`, `inn`. The flag is set on `in` and `inn`.
5. A wildcard must try every child instead of one, so the search branches. The cost can grow by a factor of the alphabet size per wildcard.
6. One traversal serves all words at once, and any path that is not a prefix of some word is abandoned immediately.
7. $O(n^2 m)$, $O(n m^3)$ and $O(n m^2)$.
8. The pair approach: $n$ is tiny, so $n^2 m$ is about 25 million basic steps, while $m^3$ or $m^2$ per word is enormous. It also uses no extra memory.
9. To the node for the longest proper suffix of the current string that is also a prefix in the trie. It lets the scan continue without going back in the text, giving time linear in the input plus the matches.
10. Keep the words in a sorted list and binary search for the range that starts with the prefix.
:::

## Suggested problems

- [208. Implement Trie (Prefix Tree)](https://leetcode.com/problems/implement-trie-prefix-tree/)
- [211. Design Add and Search Words Data Structure](https://leetcode.com/problems/design-add-and-search-words-data-structure/)
- [212. Word Search II](https://leetcode.com/problems/word-search-ii/)
- [1408. String Matching in an Array](https://leetcode.com/problems/string-matching-in-an-array/) (the Word Container problem)
- [14. Longest Common Prefix](https://leetcode.com/problems/longest-common-prefix/)
- [139. Word Break](https://leetcode.com/problems/word-break/) (a trie can replace the set of words in the DP)
- [421. Maximum XOR of Two Numbers in an Array](https://leetcode.com/problems/maximum-xor-of-two-numbers-in-an-array/) (binary trie)
- [648. Replace Words](https://leetcode.com/problems/replace-words/)

## Further reading

- [Tech Interview Handbook: Trie](https://www.techinterviewhandbook.org/algorithms/trie/) by Yangshun Tay (MIT license).
- [CP-Algorithms: Aho-Corasick algorithm](https://cp-algorithms.com/string/aho_corasick.html). Builds the trie first, then the failure links, with proofs.
- [Open Data Structures](https://opendatastructures.org/) by Pat Morin (CC BY). The chapter on data structures for integers covers binary tries.
- Alfred Aho and Margaret Corasick, "Efficient string matching: an aid to bibliographic search", *Communications of the ACM*, 1975. The original paper.
