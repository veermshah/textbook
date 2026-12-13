---
title: "Arrays, strings and hashing"
description: "How arrays and hash tables work, what each operation costs, and the core hashing patterns: seen sets, complement lookup, counting and grouping."
---

# Arrays, strings and hashing

An **array** stores elements side by side so any index can be read in constant time, and a **hash table** finds a key in expected constant time by hashing it to a slot. Together they remove the inner loop from a large share of algorithm problems.

## Where this fits

[Big-O](./big-o) gave us a way to measure cost. This chapter covers the two data structures that almost everything else is built from: the **array** (Python's `list`, and `str` for text) and the **hash table** (Python's `dict` and `set`). The array gives you $O(1)$ access by position. The hash table gives you $O(1)$ average access by value. A great deal of practical speed-up comes down to noticing that a slow scan can be replaced by a hash lookup.

Later chapters build on both. [Two pointers](./two-pointers-and-sliding-window), [prefix sums](./prefix-sums) and [binary search](./binary-search) are techniques on arrays. Graph algorithms lean on hash maps for adjacency lists and visited sets.

## Arrays

An **array** is a block of equal-sized slots stored next to each other in memory. Because the slots are the same size and contiguous, the address of slot $i$ is just `start + i * slot_size`, so reading or writing any index is one step.

<figure>
<svg viewBox="0 0 400 110" width="400" role="img" aria-label="An array of five slots with indices 0 to 4">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="50" y="30" width="60" height="40"/>
    <rect x="110" y="30" width="60" height="40"/>
    <rect x="170" y="30" width="60" height="40"/>
    <rect x="230" y="30" width="60" height="40"/>
    <rect x="290" y="30" width="60" height="40"/>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="15" text-anchor="middle">
    <text x="80" y="56">7</text><text x="140" y="56">3</text><text x="200" y="56">9</text><text x="260" y="56">1</text><text x="320" y="56">4</text>
    <g font-size="12">
      <text x="80" y="90">0</text><text x="140" y="90">1</text><text x="200" y="90">2</text><text x="260" y="90">3</text><text x="320" y="90">4</text>
      <text x="80" y="20">-5</text><text x="140" y="20">-4</text><text x="200" y="20">-3</text><text x="260" y="20">-2</text><text x="320" y="20">-1</text>
    </g>
  </g>
</svg>
<figcaption>A list of five values. Indices count from 0 on the left. Python's negative indices count from the right.</figcaption>
</figure>

The price of contiguity is that inserting or deleting anywhere but the end means shifting every later element by one slot.

A Python `list` is a **dynamic array**: an array with spare capacity at the end that reallocates to a larger block when it fills up. [Big-O](./big-o#amortized-cost) showed why that makes `append` amortized $O(1)$. The slots hold references to objects, which is why one list can mix types and why copying a list is shallow ([References, copies and mutation](../python/references-and-copies)).

| Operation | Cost |
|---|---|
| `nums[i]`, `nums[i] = x`, `len(nums)` | $O(1)$ |
| `nums.append(x)`, `nums.pop()` | $O(1)$ amortized |
| `nums.insert(i, x)`, `nums.pop(i)`, `del nums[i]` | $O(n)$ |
| `x in nums`, `nums.index(x)`, `nums.count(x)` | $O(n)$ |
| `nums[a:b]`, `nums[::-1]`, `nums + other` | $O(\text{size of result})$ |
| `nums.sort()` | $O(n \log n)$ |

```python
nums = [7, 3, 9, 1, 4]
assert nums[0] == 7 and nums[-1] == 4
assert nums[1:3] == [3, 9]            # slice: start included, end excluded
assert nums[::-1] == [4, 1, 9, 3, 7]  # reversed copy

nums.insert(0, 8)                      # O(n): shifts everything right
assert nums == [8, 7, 3, 9, 1, 4]
assert nums.pop(0) == 8                # O(n): shifts everything left
assert nums.pop() == 4                 # O(1): removes from the end
```

### Iterating

```python
letters = ["a", "b", "c"]
assert [(i, ch) for i, ch in enumerate(letters)] == [(0, "a"), (1, "b"), (2, "c")]
assert list(zip(letters, [1, 2, 3])) == [("a", 1), ("b", 2), ("c", 3)]
assert list(reversed(letters)) == ["c", "b", "a"]
assert [i for i in range(len(letters) - 1, -1, -1)] == [2, 1, 0]   # indices backwards
```

Prefer `enumerate` to `range(len(...))` when you need both index and value. It removes a class of off-by-one bugs.

## Strings

A Python `str` is an **immutable** array of characters. Indexing and slicing work exactly as for lists, but you cannot assign to a position. Every operation that "changes" a string builds a new one.

That makes this pattern quadratic in the worst case, because each `+=` may copy everything built so far:

```python
def join_slow(words):
    out = ""
    for w in words:
        out += w            # may copy the whole string each time
    return out


def join_fast(words):
    parts = []
    for w in words:
        parts.append(w)     # O(1) amortized
    return "".join(parts)   # one pass at the end


assert join_slow(["ab", "cd", "ef"]) == join_fast(["ab", "cd", "ef"]) == "abcdef"
```

Build strings by collecting pieces in a list and calling `"".join(parts)` once. When you need to edit characters in place, convert to a list first with `list(s)`, edit, and join at the end.

Tools you will use constantly:

```python
s = "Hello, World"
assert s.lower() == "hello, world"
assert s[::-1] == "dlroW ,olleH"
assert s.split(", ") == ["Hello", "World"]
assert "".join(ch for ch in s if ch.isalnum()) == "HelloWorld"
assert ord("a") == 97 and chr(97) == "a"
assert ord("d") - ord("a") == 3          # position of a letter in the alphabet
assert sorted("cab") == ["a", "b", "c"]  # sorted returns a LIST of characters
assert "".join(sorted("cab")) == "abc"
```

Comparing two strings with `==` costs $O(k)$ for strings of length $k$, and so does hashing one. This matters for complexity: a dictionary lookup with a string key is $O(k)$, not $O(1)$, in terms of the key length.

Substring search, rolling hashes and other string algorithms are covered in [String algorithms](./string-algorithms).

## Hash tables

Suppose you want to know whether a value is in a collection. In a list you have to look at every element. A **hash table** gets the answer in about one step, using this idea:

1. Keep an array of **buckets**.
2. Run the key through a **hash function** that turns it into an integer.
3. Use that integer, modulo the number of buckets, as the index of the bucket where the key lives.

To look a key up, compute its bucket index the same way and look only there.

<figure>
<svg viewBox="0 0 410 190" width="410" role="img" aria-label="Keys hashed into four buckets, with two keys colliding in one bucket">
  <defs><marker id="ah1" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="20" width="70" height="26" rx="4"/>
    <rect x="10" y="80" width="70" height="26" rx="4"/>
    <rect x="10" y="140" width="70" height="26" rx="4"/>
    <rect x="190" y="14" width="40" height="36"/>
    <rect x="190" y="50" width="40" height="36"/>
    <rect x="190" y="86" width="40" height="36"/>
    <rect x="190" y="122" width="40" height="36"/>
    <rect x="270" y="55" width="56" height="26" rx="4"/>
    <rect x="344" y="55" width="56" height="26" rx="4"/>
    <rect x="270" y="127" width="56" height="26" rx="4"/>
    <path d="M80 33 L186 66" marker-end="url(#ah1)"/>
    <path d="M80 93 L186 136" marker-end="url(#ah1)"/>
    <path d="M80 153 L186 72" marker-end="url(#ah1)"/>
    <path d="M230 68 L266 68" marker-end="url(#ah1)"/>
    <path d="M326 68 L340 68" marker-end="url(#ah1)"/>
    <path d="M230 140 L266 140" marker-end="url(#ah1)"/>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle">
    <text x="45" y="38">"cat"</text><text x="45" y="98">"dog"</text><text x="45" y="158">"emu"</text>
    <text x="210" y="37">0</text><text x="210" y="73">1</text><text x="210" y="109">2</text><text x="210" y="145">3</text>
    <text x="298" y="73">cat</text><text x="372" y="73">emu</text><text x="298" y="145">dog</text>
    <text x="130" y="180" font-size="12">hash(key) % 4</text>
  </g>
</svg>
<figcaption>Each key is hashed to a bucket index. "cat" and "emu" collide in bucket 1 and are chained together. The bucket numbers here are for illustration.</figcaption>
</figure>

### Collisions

Two different keys can land in the same bucket. That is a **collision**, and it is unavoidable: there are more possible keys than buckets. Two standard ways to handle it:

- **Chaining:** each bucket holds a small list of the entries that landed there.
- **Open addressing:** on a collision, probe other slots in a fixed sequence until a free one is found. CPython's `dict` and `set` use this.

Either way, a lookup hashes the key, goes to the bucket, and compares the key with the few entries it finds there.

### Why lookup takes constant time on average

If the hash function spreads keys evenly and the table has about as many buckets as entries, each bucket holds a constant number of entries on average. The ratio of entries to buckets is the **load factor**. When it gets too high, the table allocates a bigger bucket array and re-inserts everything (a **rehash**), which costs $O(n)$ but happens rarely enough that insertion is amortized $O(1)$, by the same argument as the dynamic array.

Here is the short version of the argument. Put $n$ keys into $m$ buckets with a hash function that sends each key to each bucket with equal probability. A lookup for some key inspects the entries in one bucket. Each of the other keys is in that bucket with probability $1/m$, so the expected number of entries inspected is about $n/m$, the load factor. Resizing keeps $n/m$ below a fixed constant, so the expected cost is constant.

The worst case is $O(n)$ per operation: if every key lands in one bucket, the table degenerates into a list. With a decent hash function this does not happen by accident, so people say "$O(1)$" and mean "on average". Python also randomizes string hashes per process, so that no fixed set of strings is bad for every run.

### Why the hash function has to scramble

A hash function has two jobs. It must be **deterministic** (the same key always gives the same number, or you could never find it again), and it should **spread** keys evenly, so that similar keys do not pile into the same bucket. A function such as "length of the string" is deterministic but spreads terribly: all five-letter words collide. Good hash functions mix every part of the key into the result.

This is also why a hash table gives up **order**. The whole point is to send keys to unpredictable positions. If you need the smallest key, the keys in a range, or the next key after a given one, a hash table cannot help, and you want a sorted array with [binary search](./binary-search), a [heap](./heaps) or a balanced [search tree](./trees) instead. That trade, $O(1)$ lookup in exchange for no ordering, is the main thing to remember about hashing.

Universal hashing makes this guarantee precise; see [Randomized algorithms](./randomized-algorithms#hashing-as-randomness).

### A hash map in 30 lines

Building one makes the cost model concrete. This version uses chaining and doubles when the load factor passes 0.75.

```python
class ChainedHashMap:
    def __init__(self):
        self.buckets = [[] for _ in range(8)]
        self.size = 0

    def _bucket(self, key):
        return self.buckets[hash(key) % len(self.buckets)]

    def put(self, key, value):
        bucket = self._bucket(key)
        for pair in bucket:
            if pair[0] == key:        # key already present: overwrite
                pair[1] = value
                return
        bucket.append([key, value])
        self.size += 1
        if self.size > 0.75 * len(self.buckets):
            self._grow()

    def get(self, key, default=None):
        for k, v in self._bucket(key):
            if k == key:
                return v
        return default

    def _grow(self):
        old = self.buckets
        self.buckets = [[] for _ in range(2 * len(old))]
        for bucket in old:
            for pair in bucket:
                self._bucket(pair[0]).append(pair)   # index changes with the new size


m = ChainedHashMap()
for i in range(100):
    m.put(f"key{i}", i)
m.put("key7", "seven")
assert m.get("key7") == "seven" and m.get("key99") == 99
assert m.get("missing") is None
assert m.size == 100 and len(m.buckets) >= 128
```

### What can be a key

A key must be **hashable**: its hash must never change while it is in the table, and equal keys must have equal hashes. In Python the immutable built-ins are hashable (`int`, `str`, `tuple` of hashables, `frozenset`) and the mutable ones are not (`list`, `dict`, `set`).

```python
grid_seen = set()
grid_seen.add((2, 3))                 # tuple: fine
assert (2, 3) in grid_seen

try:
    grid_seen.add([2, 3])             # list: not hashable
    raised = False
except TypeError:
    raised = True
assert raised

groups = {frozenset({1, 2}): "pair"}  # frozenset as a key
assert groups[frozenset({2, 1})] == "pair"
```

When you want to key on a list, convert it: `tuple(lst)` if order matters, `tuple(sorted(lst))` or `frozenset(lst)` if it does not.

## `dict` and `set` in practice

A `set` stores keys only. A `dict` stores a value with each key. Both have the same costs.

| Operation | Average cost |
|---|---|
| `key in d`, `d[key]`, `d.get(key)` | $O(1)$ |
| `d[key] = v`, `s.add(x)` | $O(1)$ amortized |
| `del d[key]`, `s.remove(x)`, `s.discard(x)` | $O(1)$ |
| Iterating over all entries | $O(n)$ |
| `a & b`, `a \| b`, `a - b` on sets | $O(\text{len}(a) + \text{len}(b))$ |

The idioms that save the most time:

```python
from collections import Counter, defaultdict

ages = {"ana": 31}
assert ages.get("bo") is None             # no KeyError for a missing key
assert ages.get("bo", 0) == 0             # with a default

counts = {}
for ch in "banana":
    counts[ch] = counts.get(ch, 0) + 1    # counting without any imports
assert counts == {"b": 1, "a": 3, "n": 2}

assert Counter("banana") == counts        # the same thing, built in
assert Counter("banana").most_common(1) == [("a", 3)]

by_length = defaultdict(list)             # missing keys start as an empty list
for word in ["hi", "yo", "hey"]:
    by_length[len(word)].append(word)
assert by_length == {2: ["hi", "yo"], 3: ["hey"]}

assert list({"x": 1, "y": 2}.items()) == [("x", 1), ("y", 2)]   # insertion order is kept
```

A `dict` keeps keys in insertion order (guaranteed since Python 3.7). A `set` has no order you can rely on. [The standard-library toolkit](../python/standard-library) covers `Counter` and `defaultdict` further.

## Hashing patterns

Most hashing problems are one of the following six shapes. For each, notice what the brute force is and what the hash table stores to avoid it.

### 1. Seen set: "have I met this before?"

Brute force compares all pairs in $O(n^2)$. A set remembers everything seen so far, so each element needs one lookup.

```python
def contains_duplicate(nums):
    seen = set()
    for x in nums:
        if x in seen:
            return True
        seen.add(x)
    return False


assert contains_duplicate([1, 2, 3, 1])
assert not contains_duplicate([1, 2, 3])
```

Time $O(n)$, space $O(n)$. (`len(set(nums)) < len(nums)` is the one-line version. The loop exits early.)

### 2. Complement lookup: "is my partner already here?"

Find two numbers that add up to a target. For each `x`, the partner it needs is `target - x`. Store each value's index as you go, and check for the partner before storing.

```python
def two_sum(nums, target):
    index_of = {}                         # value -> index where we saw it
    for i, x in enumerate(nums):
        need = target - x
        if need in index_of:
            return [index_of[need], i]
        index_of[x] = i                   # store AFTER checking, so x is not paired with itself
    return []


assert two_sum([2, 7, 11, 15], 9) == [0, 1]
assert two_sum([3, 3], 6) == [0, 1]
assert two_sum([3, 2, 4], 6) == [1, 2]    # 3 is not paired with itself
```

Trace for `[3, 2, 4]`, target 6:

| `i` | `x` | `need` | `index_of` before | Action |
|---|---|---|---|---|
| 0 | 3 | 3 | `{}` | store 3 |
| 1 | 2 | 4 | `{3: 0}` | store 2 |
| 2 | 4 | 2 | `{3: 0, 2: 1}` | found: `[1, 2]` |

The same move, "what would I need to have seen earlier for the current element to complete an answer?", comes back in [prefix sums](./prefix-sums) for subarray sums.

### 3. Counting: "how many of each?"

Two strings are anagrams exactly when they have the same character counts.

```python
def is_anagram(s, t):
    return len(s) == len(t) and Counter(s) == Counter(t)


def is_anagram_array(s, t):
    """Same idea with a fixed array of 26 counters, for lowercase letters only."""
    if len(s) != len(t):
        return False
    counts = [0] * 26
    for a, b in zip(s, t):
        counts[ord(a) - ord("a")] += 1
        counts[ord(b) - ord("a")] -= 1
    return all(c == 0 for c in counts)


assert is_anagram("listen", "silent") and is_anagram_array("listen", "silent")
assert not is_anagram("rat", "car") and not is_anagram_array("rat", "car")
```

When the keys come from a small known range (26 letters, digits, values up to a small bound), a plain list indexed by the key is a hash table with a perfect hash function. It is faster and its space is $O(1)$ in terms of $n$.

### 4. Grouping: "which items belong together?"

Pick a **canonical key** that is identical for all members of a group, and use it as a dictionary key. For anagram groups, the sorted letters work.

```python
def group_anagrams(words):
    groups = defaultdict(list)
    for w in words:
        groups["".join(sorted(w))].append(w)      # "eat", "tea", "ate" all map to "aet"
    return list(groups.values())


assert group_anagrams(["eat", "tea", "tan", "ate", "nat", "bat"]) == [
    ["eat", "tea", "ate"], ["tan", "nat"], ["bat"]]
```

With $n$ words of length at most $k$: time $O(n \cdot k \log k)$ for the sorting, space $O(n \cdot k)$. Using a tuple of 26 letter counts as the key avoids the sort and gives $O(n \cdot k)$.

### 5. Set of starts: "only begin where it makes sense"

Find the length of the longest run of consecutive integers in an unsorted list, in $O(n)$. Sorting would cost $O(n \log n)$. With a set, start counting only from numbers that begin a run (those whose predecessor is absent).

```python
def longest_consecutive(nums):
    values = set(nums)
    best = 0
    for x in values:
        if x - 1 in values:          # x is in the middle of a run: skip it
            continue
        length = 1
        while x + length in values:
            length += 1
        best = max(best, length)
    return best


assert longest_consecutive([100, 4, 200, 1, 3, 2]) == 4      # 1, 2, 3, 4
assert longest_consecutive([]) == 0
```

There is a `while` inside a `for`, but it is $O(n)$ overall: the inner loop only runs from the start of a run, so each number is visited by the inner loop at most once. Without the `continue` check it would be $O(n^2)$.

### 6. Bucketing by count

Find the $k$ most frequent values. Count them, then notice that a frequency is an integer between 1 and $n$, so it can be an array index.

```python
def top_k_frequent(nums, k):
    counts = Counter(nums)
    buckets = [[] for _ in range(len(nums) + 1)]    # buckets[c] = values seen c times
    for value, c in counts.items():
        buckets[c].append(value)
    result = []
    for c in range(len(nums), 0, -1):               # highest count first
        for value in buckets[c]:
            result.append(value)
            if len(result) == k:
                return result
    return result


assert top_k_frequent([1, 1, 1, 2, 2, 3], 2) == [1, 2]
assert top_k_frequent([5], 1) == [5]
```

Time and space $O(n)$. The alternatives are sorting by count, $O(n \log n)$, or a heap, $O(n \log k)$ ([Heaps and top-k](./heaps)).

## Working in place on an array

Some problems forbid extra space. One trick worth knowing here is combining a left-to-right pass with a right-to-left pass. To compute, for each position, the product of all other elements without division:

```python
def product_except_self(nums):
    n = len(nums)
    result = [1] * n
    left = 1
    for i in range(n):                 # result[i] = product of everything left of i
        result[i] = left
        left *= nums[i]
    right = 1
    for i in range(n - 1, -1, -1):     # multiply in everything right of i
        result[i] *= right
        right *= nums[i]
    return result


assert product_except_self([1, 2, 3, 4]) == [24, 12, 8, 6]
assert product_except_self([0, 2, 3]) == [6, 0, 0]
```

This is a prefix product and a suffix product, the multiplicative version of the next-but-one chapter, [prefix sums](./prefix-sums).

## Common traps

- **`x in some_list` inside a loop.** That is a hidden $O(n)$. Convert to a set first.
- **Using a list as a key.** `TypeError: unhashable type`. Use a tuple.
- **Indexing a missing key.** `d[key]` raises `KeyError`. Use `d.get(key, default)`, `key in d`, or a `defaultdict`.
- **`defaultdict` creates keys when you read them.** `if dd[key]:` inserts `key` if it was absent. Use `if key in dd:` when you only want to test.
- **Changing a dict or set while iterating over it.** Python raises `RuntimeError`. Iterate over `list(d)` or collect the changes and apply them after the loop.
- **Storing before checking in complement lookup.** The element then matches itself (target 6, element 3).
- **Assuming a set is ordered.** It is not. Sort the result if order matters.
- **Forgetting that string keys cost their length.** Hashing or comparing a string of length $k$ is $O(k)$.
- **Building strings with `+=` in a loop.** Use a list and `join`.
- **Float keys.** `0.1 + 0.2 != 0.3`, so floats computed two different ways may not match as keys. Prefer integers or fractions as keys.
- **`sorted(s)` on a string returns a list.** Join it, or convert to a tuple, before using it as a key.

## Explain it simply

An **array** is a row of numbered lockers. If you know the number, you walk straight to the locker: that is instant. But the lockers are bolted together, so to squeeze a new one into the middle you have to move everything after it down by one.

A **hash table** is a coat check. You hand over a coat, and the attendant uses a fixed rule to turn your name into a hook number and hangs it there. When you come back, the same rule gives the same hook, so the attendant walks straight to it instead of searching every coat. Sometimes two names lead to the same hook. Then that hook holds two coats and the attendant checks both, which is still quick as long as there are plenty of hooks. If the room gets crowded, the venue moves to a bigger room and rehangs everything, which is a lot of work but rare.

The catch is that coats end up in no particular order. A coat check is great for "is Sam's coat here?" and useless for "whose coat is alphabetically first?".

Most of the tricks in this chapter are one idea: instead of searching through everything again and again, hang each thing on a hook as you see it, so that later questions about it take one step.

## Practice questions

1. Why is `nums[i]` $O(1)$ but `nums.insert(0, x)` $O(n)$?
2. What does a hash function do, and what is a collision?
3. Why is hash table lookup $O(1)$ only "on average"?
4. Why can a tuple be a dictionary key when a list cannot?
5. In `two_sum`, why do we check for the complement before storing the current number?
6. Give two different canonical keys that would group anagrams together, and the cost of computing each for a word of length $k$.
7. In `longest_consecutive`, what is the purpose of the `if x - 1 in values: continue` line, and what is the complexity without it?
8. You need to count how often each lowercase letter appears in a string. Give two data structures you could use and one advantage of each.
9. What is wrong with `for key in d: if d[key] == 0: del d[key]`?
10. What are the time and space complexities of `top_k_frequent`?

::: details Answers
1. Array slots are contiguous and equal-sized, so the address of slot `i` is computed directly. Inserting at the front means shifting all $n$ existing elements one slot to the right.
2. It maps a key to an integer, which is reduced modulo the table size to choose a bucket. A collision is two different keys mapping to the same bucket.
3. The cost of a lookup is the number of entries in the key's bucket. With a good hash function and a bounded load factor that is constant on average, but nothing prevents many keys from landing in one bucket, which makes the worst case $O(n)$.
4. A key's hash must never change while it is stored. A tuple is immutable, so its hash is fixed. A list can be mutated, which would leave it in the wrong bucket, so Python makes lists unhashable.
5. So an element cannot be paired with itself. With target 6 and the single element 3, storing first would find 3 as its own complement.
6. The sorted letters joined into a string, $O(k \log k)$. A tuple of 26 letter counts, $O(k)$ (plus a constant 26 to build the tuple).
7. It makes sure we only count a run from its first element. Without it, every element of a run of length $L$ starts its own count, costing $L + (L-1) + \dots + 1$, so the worst case is $O(n^2)$.
8. A `Counter` (or dict): works for any characters and is one line. A list of 26 integers indexed by `ord(ch) - ord("a")`: constant space, faster, and directly comparable or convertible to a tuple key.
9. It deletes from the dictionary while iterating over it, which raises `RuntimeError: dictionary changed size during iteration`. Iterate over `list(d)` or build a new dict with a comprehension.
10. $O(n)$ time: one pass to count, one to fill buckets, one over at most $n + 1$ buckets. $O(n)$ space for the counter and the buckets.
:::

## Suggested problems

- [217. Contains Duplicate](https://leetcode.com/problems/contains-duplicate/)
- [1. Two Sum](https://leetcode.com/problems/two-sum/)
- [242. Valid Anagram](https://leetcode.com/problems/valid-anagram/)
- [49. Group Anagrams](https://leetcode.com/problems/group-anagrams/)
- [347. Top K Frequent Elements](https://leetcode.com/problems/top-k-frequent-elements/)
- [128. Longest Consecutive Sequence](https://leetcode.com/problems/longest-consecutive-sequence/)
- [238. Product of Array Except Self](https://leetcode.com/problems/product-of-array-except-self/)
- [36. Valid Sudoku](https://leetcode.com/problems/valid-sudoku/): seen sets keyed by row, column and box.
- [706. Design HashMap](https://leetcode.com/problems/design-hashmap/): build the structure from this chapter.
- [380. Insert Delete GetRandom O(1)](https://leetcode.com/problems/insert-delete-getrandom-o1/): an array and a hash map working together.

## Further reading

- [Tech Interview Handbook: Array](https://www.techinterviewhandbook.org/algorithms/array/), [String](https://www.techinterviewhandbook.org/algorithms/string/) and [Hash table](https://www.techinterviewhandbook.org/algorithms/hash-table/) cheatsheets (MIT license).
- [MIT OpenCourseWare 6.006, Spring 2020](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/): lecture 2 (data structures and dynamic arrays) and lecture 4 (hashing).
- [Python wiki: TimeComplexity](https://wiki.python.org/moin/TimeComplexity)
- [Python documentation: `collections`](https://docs.python.org/3/library/collections.html)
