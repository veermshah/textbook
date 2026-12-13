---
title: "Segment trees, Fenwick trees and sparse tables"
description: "Range queries on arrays that change: segment trees, lazy propagation, the Fenwick lowbit trick, sparse tables for static range minimum, and how to choose."
---

# Segment trees, Fenwick trees and sparse tables

A **segment tree** and a **Fenwick tree** both store summaries of well-chosen blocks of an array, so that a range query and an update each touch only about $\log n$ blocks. A **sparse table** does the same for an array that never changes and answers range-minimum queries in constant time.

## Where this fits

[Prefix sums](./prefix-sums) make any range sum one subtraction, but only while the array stays fixed. That chapter ends by saying that mixed updates and queries need a Fenwick tree or a segment tree. This chapter builds both, from the ground up.

Three earlier ideas carry most of the weight. The segment tree is a [recursive](./recursion) split of the array into halves, stored in a flat list with the same index arithmetic as a [binary heap](./heaps#stored-in-an-array-no-pointers). The Fenwick tree is driven by one bit trick, isolating the lowest set bit, from [Bit manipulation and bitmasks](./bit-manipulation#two-tricks-with-the-lowest-set-bit). And the range-update variants are the [difference array](./prefix-sums#difference-arrays-many-range-updates) again, this time kept inside a tree so it can be read at any moment instead of once at the end.

Every range in this chapter is **half-open**, like a Python slice: `query(lo, hi)` covers positions `lo, lo + 1, ..., hi - 1`. An inclusive range `[left, right]` is `query(left, right + 1)`.

## The problem: queries and updates interleaved

You have an array of $n$ numbers and a long stream of two kinds of operation, arriving in any order:

- **update**: change one element (or, later in the chapter, a whole range of elements);
- **query**: report the sum (or minimum, or maximum) of a range.

Two obvious designs sit at opposite extremes.

| Design | Update | Range query |
|---|---|---|
| Plain array | $O(1)$ | $O(n)$, loop over the range |
| Prefix-sum array | $O(n)$, repair every later prefix | $O(1)$ |

The prefix array is slow to update because each of its entries summarizes a huge block. `prefix[i]` depends on every element before position `i`, so changing one early element invalidates almost the whole array:

```python
import random
from itertools import accumulate

values = [5, 3, 8, 6, 2, 7, 4, 1]          # the running example of this chapter
before = list(accumulate(values, initial=0))
changed = values[:]
changed[2] = 1                              # one element changes
after = list(accumulate(changed, initial=0))

assert before == [0, 5, 8, 16, 22, 24, 31, 35, 36]
assert after == [0, 5, 8, 9, 15, 17, 24, 28, 29]
assert sum(b != a for b, a in zip(before, after)) == 6    # every prefix past index 2
```

With $n = 10^5$ elements and $10^5$ operations split evenly, either design does on the order of $10^9$ to $10^{10}$ steps. The plain array has the opposite flaw: each entry summarizes a block of size one, so a query must visit many blocks.

The way out is to store summaries of blocks at **every scale**: blocks of size 1, 2, 4, 8 and so on. Then

- any element lies in only one block per scale, so an update repairs about $\log_2 n$ summaries, and
- any range can be tiled with a few large blocks in the middle and smaller ones near its two ends, about $2 \log_2 n$ in total.

Both operations become $O(\log n)$. For $n = 10^5$ that is roughly 17 to 34 steps instead of up to 100,000. The three structures in this chapter are three ways of choosing the blocks.

## Segment trees

### The recursive decomposition

Take the whole array as one block and store its sum. Split it in half, store the sum of each half, and keep splitting until the blocks are single elements. The result is a binary tree in which every node owns a contiguous range and stores the combined value of that range. A node's value is the combination of its two children's values.

<figure>
<svg viewBox="0 0 360 232" width="360" role="img" aria-label="A segment tree over eight values, with the three nodes that answer a query on positions 2 to 6 highlighted">
  <g fill="none" stroke="currentColor" stroke-width="1.2">
    <path d="M180 44 L90 68"/>
    <path d="M180 44 L270 68"/>
    <path d="M90 104 L45 128"/>
    <path d="M90 104 L135 128"/>
    <path d="M270 104 L225 128"/>
    <path d="M270 104 L315 128"/>
    <path d="M45 164 L22.5 188"/>
    <path d="M45 164 L67.5 188"/>
    <path d="M135 164 L112.5 188"/>
    <path d="M135 164 L157.5 188"/>
    <path d="M225 164 L202.5 188"/>
    <path d="M225 164 L247.5 188"/>
    <path d="M315 164 L292.5 188"/>
    <path d="M315 164 L337.5 188"/>
  </g>
  <g><rect x="154" y="8" width="52" height="36" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/><text x="180" y="22" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[0,8)</text><text x="180" y="38" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">36</text></g>
  <g><rect x="64" y="68" width="52" height="36" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/><text x="90" y="82" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[0,4)</text><text x="90" y="98" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">22</text></g>
  <g><rect x="244" y="68" width="52" height="36" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/><text x="270" y="82" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[4,8)</text><text x="270" y="98" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">14</text></g>
  <g><rect x="19" y="128" width="52" height="36" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/><text x="45" y="142" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[0,2)</text><text x="45" y="158" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">8</text></g>
  <g><rect x="109" y="128" width="52" height="36" rx="3" fill="currentColor" fill-opacity="0.12" stroke="currentColor" stroke-width="3.5"/><text x="135" y="142" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[2,4)</text><text x="135" y="158" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">14</text></g>
  <g><rect x="199" y="128" width="52" height="36" rx="3" fill="currentColor" fill-opacity="0.12" stroke="currentColor" stroke-width="3.5"/><text x="225" y="142" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[4,6)</text><text x="225" y="158" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">9</text></g>
  <g><rect x="289" y="128" width="52" height="36" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/><text x="315" y="142" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[6,8)</text><text x="315" y="158" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">5</text></g>
  <g><rect x="2.5" y="188" width="40" height="36" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/><text x="22.5" y="202" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[0,1)</text><text x="22.5" y="218" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">5</text></g>
  <g><rect x="47.5" y="188" width="40" height="36" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/><text x="67.5" y="202" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[1,2)</text><text x="67.5" y="218" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">3</text></g>
  <g><rect x="92.5" y="188" width="40" height="36" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/><text x="112.5" y="202" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[2,3)</text><text x="112.5" y="218" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">8</text></g>
  <g><rect x="137.5" y="188" width="40" height="36" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/><text x="157.5" y="202" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[3,4)</text><text x="157.5" y="218" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">6</text></g>
  <g><rect x="182.5" y="188" width="40" height="36" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/><text x="202.5" y="202" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[4,5)</text><text x="202.5" y="218" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">2</text></g>
  <g><rect x="227.5" y="188" width="40" height="36" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/><text x="247.5" y="202" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[5,6)</text><text x="247.5" y="218" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">7</text></g>
  <g><rect x="272.5" y="188" width="40" height="36" rx="3" fill="currentColor" fill-opacity="0.12" stroke="currentColor" stroke-width="3.5"/><text x="292.5" y="202" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[6,7)</text><text x="292.5" y="218" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">4</text></g>
  <g><rect x="317.5" y="188" width="40" height="36" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/><text x="337.5" y="202" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[7,8)</text><text x="337.5" y="218" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">1</text></g>
</svg>
<figcaption>A segment tree of sums over <code>[5, 3, 8, 6, 2, 7, 4, 1]</code>. Each box shows the half-open range a node owns and the sum of that range. The sum of positions 2 to 6, <code>query(2, 7)</code>, is assembled from the three highlighted nodes: 14 + 9 + 4 = 27.</figcaption>
</figure>

There are $n$ leaves and $n - 1$ internal nodes (each internal node merges two blocks into one, and it takes $n - 1$ merges to get from $n$ blocks down to one), so the tree holds $2n - 1$ values: about twice the memory of the array itself. Its height is $\lceil \log_2 n \rceil$, because every level halves the block size.

**Point update.** Changing element 5 changes only the blocks that contain position 5: the leaf `[5,6)`, then `[4,6)`, `[4,8)` and the root. That is one node per level, a single root-to-leaf path. Everything off the path is untouched.

**Range query.** Start at the root and ask of each node how its range relates to the query range:

1. **No overlap**: contribute nothing.
2. **Fully inside** the query: contribute the stored value and stop. This is where the saving comes from; the node's whole subtree is never visited.
3. **Partial overlap**: ask both children and combine their answers.

For `query(2, 7)` in the figure, the root and `[0,4)` are partial, `[0,2)` has no overlap, `[2,4)` is fully inside (contribute 14), `[4,8)` is partial, `[4,6)` is fully inside (contribute 9), `[6,8)` is partial, leaf `[6,7)` is inside (contribute 4) and leaf `[7,8)` is outside.

### Why any range splits into O(log n) nodes

The claim that makes the structure work is that the recursion never fans out widely. Here is the argument.

A node recurses into its children only when it overlaps the query **partially**: part of its range is inside the query and part is outside. That can only happen if one of the query's two boundaries (the point just before `lo` or the point just after `hi - 1`) falls strictly inside the node's range. The nodes on one level own disjoint ranges, so at most one of them contains the left boundary and at most one contains the right boundary. Therefore **at most two nodes per level are partial**.

Only partial nodes spawn visits on the next level, two children each, so at most four nodes are visited per level. Of those four, at most two can be partial again; the others are either outside or fully inside and stop immediately. With $\lceil \log_2 n \rceil + 1$ levels, a query visits at most about $4 \log_2 n$ nodes and uses at most about $2 \log_2 n$ of them in the answer. The blocks it uses are called the **canonical decomposition** of the range.

The code below collects that decomposition and checks the bound for every range of every size up to 70.

```python
from math import ceil, log2


def canonical_blocks(n, ql, qr):
    """The blocks a segment tree over n elements uses to cover [ql, qr)."""
    blocks = []

    def visit(lo, hi):
        if qr <= lo or hi <= ql:            # no overlap
            return
        if ql <= lo and hi <= qr:           # fully inside: use this block whole
            blocks.append((lo, hi))
            return
        mid = (lo + hi) // 2                # partial: split
        visit(lo, mid)
        visit(mid, hi)

    visit(0, n)
    return blocks


assert canonical_blocks(8, 2, 7) == [(2, 4), (4, 6), (6, 7)]
assert canonical_blocks(8, 0, 8) == [(0, 8)]
assert canonical_blocks(8, 1, 8) == [(1, 2), (2, 4), (4, 8)]


def test_canonical_blocks_are_few():
    for n in range(2, 71):
        limit = 2 * ceil(log2(n))
        for ql in range(n):
            for qr in range(ql + 1, n + 1):
                blocks = canonical_blocks(n, ql, qr)
                assert len(blocks) <= limit
                # The blocks tile the range exactly: adjacent, in order, no gaps.
                assert blocks[0][0] == ql and blocks[-1][1] == qr
                assert all(a[1] == b[0] for a, b in zip(blocks, blocks[1:]))
```

### Array layout

A segment tree does not need node objects and pointers. Number the root 1 and give node `i` the children `2 * i` and `2 * i + 1`, exactly as in the array form of a [binary heap](./heaps#stored-in-an-array-no-pointers). A node does not have to store its range either: the recursion starts at the root knowing it owns `[0, n)` and computes each child's range from the midpoint on the way down.

How long must the array be? When $n$ is a power of two the tree is perfect and the indices run from 1 to $2n - 1$. For other sizes the tree is not perfectly filled, and the heap-style numbering leaves gaps: the deepest level is level $\lceil \log_2 n \rceil$, and indices on it can approach $2 \cdot 2^{\lceil \log_2 n \rceil}$. Since $2^{\lceil \log_2 n \rceil} < 2n$, every index is below $4n$. That is where the conventional allocation of `4 * n` slots comes from. It is a safe upper bound, not the number of nodes actually used.

### Build, point update and range query

```python
class SegmentTree:
    """Point update and range query for any associative combine with an identity."""

    def __init__(self, values, combine=lambda a, b: a + b, identity=0):
        self.n = len(values)
        self.combine = combine
        self.identity = identity
        self.tree = [identity] * (4 * max(1, self.n))
        if self.n:
            self._build(1, 0, self.n, values)

    def _build(self, node, lo, hi, values):
        if hi - lo == 1:                               # a leaf owns one element
            self.tree[node] = values[lo]
            return
        mid = (lo + hi) // 2
        self._build(2 * node, lo, mid, values)
        self._build(2 * node + 1, mid, hi, values)
        self.tree[node] = self.combine(self.tree[2 * node], self.tree[2 * node + 1])

    def update(self, i, value, node=1, lo=0, hi=None):
        """Set element i to value."""
        if hi is None:
            hi = self.n
        if hi - lo == 1:
            self.tree[node] = value
            return
        mid = (lo + hi) // 2
        if i < mid:
            self.update(i, value, 2 * node, lo, mid)
        else:
            self.update(i, value, 2 * node + 1, mid, hi)
        # On the way back up, repair every block that contains position i.
        self.tree[node] = self.combine(self.tree[2 * node], self.tree[2 * node + 1])

    def query(self, ql, qr, node=1, lo=0, hi=None):
        """Combined value of elements ql, ..., qr - 1."""
        if hi is None:
            hi = self.n
        if qr <= lo or hi <= ql:                       # no overlap
            return self.identity
        if ql <= lo and hi <= qr:                      # fully inside
            return self.tree[node]
        mid = (lo + hi) // 2                           # partial overlap
        return self.combine(self.query(ql, qr, 2 * node, lo, mid),
                            self.query(ql, qr, 2 * node + 1, mid, hi))


sums = SegmentTree(values)
assert sums.query(0, 8) == 36
assert sums.query(2, 7) == 14 + 9 + 4 == 27
sums.update(5, 10)                                     # 7 becomes 10
assert sums.query(2, 7) == 30 and sums.query(0, 5) == 24

mins = SegmentTree(values, combine=min, identity=float("inf"))
assert mins.query(0, 4) == 3 and mins.query(2, 4) == 6 and mins.query(0, 8) == 1
mins.update(7, 9)                                      # the old minimum disappears
assert mins.query(0, 8) == 2
assert mins.query(3, 3) == float("inf")                # an empty range gives the identity
```

**Complexity.** Build visits every node once: $O(n)$ time. Point update walks one root-to-leaf path: $O(\log n)$. Range query visits at most about four nodes per level: $O(\log n)$. Space is $O(n)$, with the `4 * n` constant discussed above. The recursion depth is only $\lceil \log_2 n \rceil + 1$, so the recursion limit is never a concern.

A randomized comparison against a plain list, for both sum and minimum:

```python
def test_segment_tree_against_brute_force():
    rng = random.Random(1)
    for _ in range(60):
        n = rng.randint(1, 40)
        data = [rng.randint(-20, 20) for _ in range(n)]
        s = SegmentTree(data)
        m = SegmentTree(data, combine=min, identity=float("inf"))
        for _ in range(80):
            if rng.random() < 0.4:
                i, v = rng.randrange(n), rng.randint(-20, 20)
                data[i] = v
                s.update(i, v)
                m.update(i, v)
            else:
                lo = rng.randint(0, n)
                hi = rng.randint(lo, n)
                assert s.query(lo, hi) == sum(data[lo:hi])
                assert m.query(lo, hi) == min(data[lo:hi], default=float("inf"))
```

### What "combine" has to satisfy

The class above never mentions sums or minimums. It needs only two things from the operation.

- **Associativity**: `combine(combine(a, b), c) == combine(a, combine(b, c))`. A query glues blocks together in whatever grouping the tree happens to produce. Associativity is the guarantee that the grouping does not matter, only the left-to-right order.
- **An identity element**: a value `e` with `combine(e, x) == combine(x, e) == x`. It is what a node with no overlap returns, and it is the answer for an empty range. For sum it is 0, for minimum $+\infty$, for maximum $-\infty$, for product 1, for greatest common divisor 0, for XOR 0.

A set of values with an associative operation and an identity is called a **monoid**. Notice what is *not* required: an inverse. Prefix sums need subtraction to "remove" a prefix, which is why they [cannot do minimum](./prefix-sums#beyond-sums). A segment tree never removes anything. It only glues disjoint blocks, so minimum, maximum and gcd work as well as sum. Commutativity is not required either, because the recursion always combines left child before right child.

That freedom is the real strength of the structure. A node may store any fixed-size summary of its range, as long as two adjacent summaries can be merged. A classic example is the maximum subarray sum under updates. One number per node is not enough, because the best subarray may straddle the midpoint. Four numbers are: the range's total, its best prefix sum, its best suffix sum and its best subarray sum.

```python
NEG = float("-inf")


def leaf_summary(x):
    return (x, x, x, x)                 # (total, best prefix, best suffix, best subarray)


def merge_summaries(a, b):
    """Summary of block a followed immediately by block b."""
    return (a[0] + b[0],
            max(a[1], a[0] + b[1]),     # a prefix stays inside a, or is all of a plus a prefix of b
            max(b[2], b[0] + a[2]),     # a suffix stays inside b, or is all of b plus a suffix of a
            max(a[3], b[3], a[2] + b[1]))    # inside a, inside b, or straddling the join


EMPTY_SUMMARY = (0, NEG, NEG, NEG)      # merging with it changes nothing


def best_subarray_brute(data, lo, hi):
    return max(sum(data[i:j]) for i in range(lo, hi) for j in range(i + 1, hi + 1))


def test_max_subarray_with_updates():
    rng = random.Random(2)
    for _ in range(40):
        n = rng.randint(1, 16)
        data = [rng.randint(-9, 9) for _ in range(n)]
        tree = SegmentTree([leaf_summary(x) for x in data], merge_summaries, EMPTY_SUMMARY)
        for _ in range(40):
            i, v = rng.randrange(n), rng.randint(-9, 9)
            data[i] = v
            tree.update(i, leaf_summary(v))
            lo = rng.randrange(n)
            hi = rng.randint(lo + 1, n)
            assert tree.query(lo, hi)[3] == best_subarray_brute(data, lo, hi)
```

`merge_summaries` is associative but not commutative: putting block `b` before block `a` describes a different array. The tree handles it without any change.

### An iterative bottom-up version

The recursive tree is the easiest to extend, but point-update trees have a shorter form with no recursion and exactly `2 * n` slots. Put the leaves at indices `n` to `2n - 1`, so element `i` lives at `tree[n + i]`, and let `tree[i]` be the combination of `tree[2 * i]` and `tree[2 * i + 1]` for `i` from `n - 1` down to 1.

An update writes the leaf and then walks up, halving the index. A query works upward from both ends of the range at once. `lo` and `hi` are tree indices bounding the part not yet accounted for (`hi` is exclusive):

- If `lo` is **odd**, it is a right child. Its parent also covers the element just left of the range, so the parent is no use: take `tree[lo]` on its own and move `lo` one step right.
- If `hi` is **odd**, then `hi - 1` is a left child whose parent would spill past the right end: take `tree[hi - 1]` on its own and move `hi` one step left.
- Now both ends are even, so the remaining nodes pair up neatly under their parents. Halve both indices to move up one level, and repeat until the two meet.

```python
class IterativeSegmentTree:
    def __init__(self, values, combine=lambda a, b: a + b, identity=0):
        self.n = n = len(values)
        self.combine = combine
        self.identity = identity
        self.tree = [identity] * n + list(values)      # leaves at n .. 2n - 1
        for i in range(n - 1, 0, -1):
            self.tree[i] = combine(self.tree[2 * i], self.tree[2 * i + 1])

    def update(self, i, value):
        i += self.n
        self.tree[i] = value
        i //= 2
        while i >= 1:
            self.tree[i] = self.combine(self.tree[2 * i], self.tree[2 * i + 1])
            i //= 2

    def query(self, lo, hi):
        left = right = self.identity     # pieces gathered from the left end and from the right end
        lo += self.n
        hi += self.n
        while lo < hi:
            if lo & 1:
                left = self.combine(left, self.tree[lo])
                lo += 1
            if hi & 1:
                hi -= 1
                right = self.combine(self.tree[hi], right)
            lo //= 2
            hi //= 2
        return self.combine(left, right)


it = IterativeSegmentTree(values)
assert it.tree[1] == 36 and it.tree[8:] == values
assert it.query(2, 7) == 27


def test_iterative_segment_tree():
    rng = random.Random(3)
    for _ in range(60):
        n = rng.randint(1, 37)                         # not only powers of two
        data = [rng.randint(-20, 20) for _ in range(n)]
        words = [rng.choice("abcdef") for _ in range(n)]
        s = IterativeSegmentTree(data)
        g = IterativeSegmentTree(data, combine=max, identity=float("-inf"))
        cat = IterativeSegmentTree(words, combine=lambda a, b: a + b, identity="")
        for _ in range(60):
            i, v, ch = rng.randrange(n), rng.randint(-20, 20), rng.choice("abcdef")
            data[i], words[i] = v, ch
            s.update(i, v)
            g.update(i, v)
            cat.update(i, ch)
            lo = rng.randint(0, n)
            hi = rng.randint(lo, n)
            assert s.query(lo, hi) == sum(data[lo:hi])
            assert g.query(lo, hi) == max(data[lo:hi], default=float("-inf"))
            assert cat.query(lo, hi) == "".join(words[lo:hi])     # order is preserved
```

Two accumulators, `left` and `right`, keep the pieces in array order: pieces from the left end are appended on the right of `left`, pieces from the right end are prepended to `right`. The string-concatenation test checks this, since concatenation is associative but not commutative. When $n$ is not a power of two, the internal nodes near the top no longer correspond to tidy ranges (for a non-commutative operation `tree[1]` is not even meaningful), but every node the query loop actually reads is a correctly ordered block, so the answers are right for any $n$.

Time is $O(\log n)$ per operation and $O(n)$ to build, the same as the recursive form, with a smaller constant and half the memory. The recursive form earns its keep in the next section.

## Lazy propagation: updating a whole range

Now let the update be "add `delta` to every element of `[lo, hi)`". Done as point updates it costs $O(n \log n)$ for a long range, which is worse than a plain loop.

The query trick suggests the fix. A range decomposes into $O(\log n)$ canonical blocks. For a block that lies fully inside the update range we can correct its stored sum **without looking below it**: if every one of its `length` elements grows by `delta`, its sum grows by `delta * length`. So update the node's own sum, leave a note on it saying "everything below me still owes `delta`", and stop. The note is called a **pending tag** or **lazy tag**. The work on the subtree is postponed until some later operation actually needs to go down there, and it may never be needed.

### The invariant

Lazy code is easy to get subtly wrong, and one sentence keeps it straight:

> A node's stored value is always correct for its whole range, counting every update so far, **provided all its ancestors' tags are zero**. A node's tag records an update that the node's own value already includes but that its descendants have not yet received.

Two rules maintain it.

- **Push down before descending.** Whenever an operation is about to recurse into a node's children, it first hands the node's tag to both children (each child applies it to its own value and adds it to its own tag) and clears the node's tag. Now the children are correct and it is safe to look at them.
- **Pull up after descending.** After the recursive calls of an update return, recompute the node's value from its children.

Since every path from the root pushes tags down ahead of itself, any node an operation actually reads has no tagged ancestors, so its value is the true one.

```python
class RangeAddSumTree:
    """add(lo, hi, delta) on a range and sum over a range, both in O(log n)."""

    def __init__(self, values):
        self.n = len(values)
        self.total = [0] * (4 * max(1, self.n))
        self.pending = [0] * (4 * max(1, self.n))    # owed to the children, not to this node
        if self.n:
            self._build(1, 0, self.n, values)

    def _build(self, node, lo, hi, values):
        if hi - lo == 1:
            self.total[node] = values[lo]
            return
        mid = (lo + hi) // 2
        self._build(2 * node, lo, mid, values)
        self._build(2 * node + 1, mid, hi, values)
        self.total[node] = self.total[2 * node] + self.total[2 * node + 1]

    def _apply(self, node, length, delta):
        """Add delta to every element of this node's range without visiting its subtree."""
        self.total[node] += delta * length
        self.pending[node] += delta

    def _push_down(self, node, lo, mid, hi):
        if self.pending[node]:
            self._apply(2 * node, mid - lo, self.pending[node])
            self._apply(2 * node + 1, hi - mid, self.pending[node])
            self.pending[node] = 0

    def add(self, ql, qr, delta, node=1, lo=0, hi=None):
        if hi is None:
            hi = self.n
        if qr <= lo or hi <= ql:
            return
        if ql <= lo and hi <= qr:
            self._apply(node, hi - lo, delta)          # stop here and leave a tag
            return
        mid = (lo + hi) // 2
        self._push_down(node, lo, mid, hi)
        self.add(ql, qr, delta, 2 * node, lo, mid)
        self.add(ql, qr, delta, 2 * node + 1, mid, hi)
        self.total[node] = self.total[2 * node] + self.total[2 * node + 1]    # pull up

    def query(self, ql, qr, node=1, lo=0, hi=None):
        if hi is None:
            hi = self.n
        if qr <= lo or hi <= ql:
            return 0
        if ql <= lo and hi <= qr:
            return self.total[node]
        mid = (lo + hi) // 2
        self._push_down(node, lo, mid, hi)
        return (self.query(ql, qr, 2 * node, lo, mid)
                + self.query(ql, qr, 2 * node + 1, mid, hi))
```

Both operations follow the same recursion as a plain range query, with constant extra work per visited node, so both are $O(\log n)$. Space is still $O(n)$.

### A worked trace

Start from the running example and add 3 to positions 1 through 6, that is `add(1, 7, 3)`. The canonical blocks of `[1, 7)` are `[1,2)`, `[2,4)`, `[4,6)` and `[6,7)`.

<figure>
<svg viewBox="0 0 360 232" width="360" role="img" aria-label="The same tree after adding 3 to positions 1 to 6: two internal nodes carry a pending tag and their children are stale">
  <g fill="none" stroke="currentColor" stroke-width="1.2">
    <path d="M180 44 L90 68"/>
    <path d="M180 44 L270 68"/>
    <path d="M90 104 L45 128"/>
    <path d="M90 104 L135 128"/>
    <path d="M270 104 L225 128"/>
    <path d="M270 104 L315 128"/>
    <path d="M45 164 L22.5 188"/>
    <path d="M45 164 L67.5 188"/>
    <path d="M135 164 L112.5 188"/>
    <path d="M135 164 L157.5 188"/>
    <path d="M225 164 L202.5 188"/>
    <path d="M225 164 L247.5 188"/>
    <path d="M315 164 L292.5 188"/>
    <path d="M315 164 L337.5 188"/>
  </g>
  <g><rect x="154" y="8" width="52" height="36" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/><text x="180" y="22" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[0,8)</text><text x="180" y="38" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">54</text></g>
  <g><rect x="64" y="68" width="52" height="36" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/><text x="90" y="82" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[0,4)</text><text x="90" y="98" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">31</text></g>
  <g><rect x="244" y="68" width="52" height="36" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/><text x="270" y="82" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[4,8)</text><text x="270" y="98" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">23</text></g>
  <g><rect x="19" y="128" width="52" height="36" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/><text x="45" y="142" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[0,2)</text><text x="45" y="158" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">11</text></g>
  <g><rect x="109" y="128" width="52" height="36" rx="3" fill="currentColor" fill-opacity="0.12" stroke="currentColor" stroke-width="3.5"/><text x="135" y="142" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[2,4)</text><text x="135" y="158" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">20</text></g>
  <text x="165" y="150" font-family="ui-monospace, monospace" font-size="13" font-weight="bold" fill="currentColor">+3</text>
  <g><rect x="199" y="128" width="52" height="36" rx="3" fill="currentColor" fill-opacity="0.12" stroke="currentColor" stroke-width="3.5"/><text x="225" y="142" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[4,6)</text><text x="225" y="158" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">15</text></g>
  <text x="255" y="150" font-family="ui-monospace, monospace" font-size="13" font-weight="bold" fill="currentColor">+3</text>
  <g><rect x="289" y="128" width="52" height="36" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/><text x="315" y="142" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[6,8)</text><text x="315" y="158" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">8</text></g>
  <g><rect x="2.5" y="188" width="40" height="36" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/><text x="22.5" y="202" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[0,1)</text><text x="22.5" y="218" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">5</text></g>
  <g><rect x="47.5" y="188" width="40" height="36" rx="3" fill="currentColor" fill-opacity="0.12" stroke="currentColor" stroke-width="3.5"/><text x="67.5" y="202" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[1,2)</text><text x="67.5" y="218" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">6</text></g>
  <g opacity="0.45"><rect x="92.5" y="188" width="40" height="36" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/><text x="112.5" y="202" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[2,3)</text><text x="112.5" y="218" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">8</text></g>
  <g opacity="0.45"><rect x="137.5" y="188" width="40" height="36" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/><text x="157.5" y="202" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[3,4)</text><text x="157.5" y="218" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">6</text></g>
  <g opacity="0.45"><rect x="182.5" y="188" width="40" height="36" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/><text x="202.5" y="202" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[4,5)</text><text x="202.5" y="218" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">2</text></g>
  <g opacity="0.45"><rect x="227.5" y="188" width="40" height="36" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/><text x="247.5" y="202" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[5,6)</text><text x="247.5" y="218" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">7</text></g>
  <g><rect x="272.5" y="188" width="40" height="36" rx="3" fill="currentColor" fill-opacity="0.12" stroke="currentColor" stroke-width="3.5"/><text x="292.5" y="202" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[6,7)</text><text x="292.5" y="218" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">7</text></g>
  <g><rect x="317.5" y="188" width="40" height="36" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/><text x="337.5" y="202" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">[7,8)</text><text x="337.5" y="218" font-family="ui-monospace, monospace" font-size="14" font-weight="bold" text-anchor="middle" fill="currentColor">1</text></g>
</svg>
<figcaption>After <code>add(1, 7, 3)</code>. The four highlighted nodes were updated directly. Two of them are internal and carry a pending tag of +3. Their faded children still hold the old values 8, 6, 2 and 7: they are stale, but no path can reach them without passing a tag first.</figcaption>
</figure>

| Step | What happens | Result |
|---|---|---|
| `add(1, 7, 3)` | `[2,4)` and `[4,6)` each gain $3 \times 2$ and a tag; leaves `[1,2)` and `[6,7)` gain 3; ancestors are recomputed | root 36 becomes 54 |
| `query(3, 5)` reaches `[2,4)` | partial overlap, so push down: leaves become 11 and 9, tag cleared | leaf `[3,4)` contributes 9 |
| same query reaches `[4,6)` | push down: leaves become 5 and 10, tag cleared | leaf `[4,5)` contributes 5 |
| query returns | $9 + 5$ | 14 |

The update touched 4 blocks instead of 6 elements. On an array of a million elements, an update of half the array still touches only a few dozen nodes. The code below replays the trace and inspects the internals. Node numbers follow the heap layout: node 5 is `[2,4)`, node 6 is `[4,6)`, and their children are nodes 10, 11, 12 and 13.

```python
lazy = RangeAddSumTree(values)
lazy.add(1, 7, 3)
assert lazy.total[1] == 54                             # 36 + 3 * 6
assert (lazy.total[5], lazy.pending[5]) == (20, 3)     # [2,4): 14 + 3 * 2, tag owed below
assert (lazy.total[6], lazy.pending[6]) == (15, 3)     # [4,6):  9 + 3 * 2
assert (lazy.total[10], lazy.total[11]) == (8, 6)      # children of [2,4) are stale

assert lazy.query(3, 5) == (6 + 3) + (2 + 3) == 14     # forces two push-downs
assert lazy.pending[5] == 0 and lazy.pending[6] == 0
assert (lazy.total[10], lazy.total[11]) == (11, 9)     # now up to date
assert (lazy.total[12], lazy.total[13]) == (5, 10)
assert lazy.query(0, 8) == 54


def test_range_add_sum_tree():
    rng = random.Random(4)
    for _ in range(60):
        n = rng.randint(1, 40)
        data = [rng.randint(-20, 20) for _ in range(n)]
        tree = RangeAddSumTree(data)
        for _ in range(80):
            lo = rng.randint(0, n)
            hi = rng.randint(lo, n)
            if rng.random() < 0.5:
                d = rng.randint(-10, 10)
                for i in range(lo, hi):
                    data[i] += d
                tree.add(lo, hi, d)
            else:
                assert tree.query(lo, hi) == sum(data[lo:hi])
```

### What a lazy tree needs in general

Lazy propagation works whenever three things are true.

1. **A tag can be applied to a node's summary without seeing the elements.** Adding `delta` changes a sum by `delta * length`, changes a minimum or maximum by `delta`, and that is all you need to know. (By contrast, "replace every element by its square root" cannot be applied to a sum, so it has no simple tag.)
2. **Two tags can be merged into one.** Adding 3 and then 4 is adding 7. Without this, a node would accumulate an unbounded list of pending work.
3. **There is a "nothing pending" tag**, here 0.

With two kinds of update, the second requirement needs care, because **order matters**. Take "add `delta` to a range" together with "assign `value` to a range". A node may have both an assignment and an addition pending, and they must mean something definite. The usual convention is: *assign first, then add*. Under that convention the merge rules are:

- a new assignment wipes out everything pending (whatever was owed before is overwritten), and
- a new addition simply increases the pending addition, whether or not an assignment sits underneath it.

When pushing down, hand over the assignment first and the addition second, the same order in which they are meant to apply.

```python
class AssignAddTree:
    """Range assign, range add, range sum and range min, all in O(log n)."""

    def __init__(self, values):
        self.n = n = len(values)
        size = 4 * max(1, n)
        self.total = [0] * size
        self.low = [float("inf")] * size
        self.assigned = [None] * size       # pending assignment for the children, if any
        self.added = [0] * size             # pending addition, applied AFTER the assignment
        if n:
            self._build(1, 0, n, values)

    def _pull_up(self, node):
        self.total[node] = self.total[2 * node] + self.total[2 * node + 1]
        self.low[node] = min(self.low[2 * node], self.low[2 * node + 1])

    def _build(self, node, lo, hi, values):
        if hi - lo == 1:
            self.total[node] = self.low[node] = values[lo]
            return
        mid = (lo + hi) // 2
        self._build(2 * node, lo, mid, values)
        self._build(2 * node + 1, mid, hi, values)
        self._pull_up(node)

    def _apply_assign(self, node, length, value):
        self.total[node] = value * length
        self.low[node] = value
        self.assigned[node] = value
        self.added[node] = 0                # an assignment overwrites any older addition

    def _apply_add(self, node, length, delta):
        self.total[node] += delta * length
        self.low[node] += delta
        self.added[node] += delta

    def _push_down(self, node, lo, mid, hi):
        for child, length in ((2 * node, mid - lo), (2 * node + 1, hi - mid)):
            if self.assigned[node] is not None:
                self._apply_assign(child, length, self.assigned[node])
            if self.added[node]:
                self._apply_add(child, length, self.added[node])
        self.assigned[node] = None
        self.added[node] = 0

    def _update(self, ql, qr, apply, x, node, lo, hi):
        if qr <= lo or hi <= ql:
            return
        if ql <= lo and hi <= qr:
            apply(node, hi - lo, x)
            return
        mid = (lo + hi) // 2
        self._push_down(node, lo, mid, hi)
        self._update(ql, qr, apply, x, 2 * node, lo, mid)
        self._update(ql, qr, apply, x, 2 * node + 1, mid, hi)
        self._pull_up(node)

    def assign(self, ql, qr, value):
        self._update(ql, qr, self._apply_assign, value, 1, 0, self.n)

    def add(self, ql, qr, delta):
        self._update(ql, qr, self._apply_add, delta, 1, 0, self.n)

    def query(self, ql, qr, node=1, lo=0, hi=None):
        """(sum, min) of elements ql, ..., qr - 1."""
        if hi is None:
            hi = self.n
        if qr <= lo or hi <= ql:
            return (0, float("inf"))
        if ql <= lo and hi <= qr:
            return (self.total[node], self.low[node])
        mid = (lo + hi) // 2
        self._push_down(node, lo, mid, hi)
        a = self.query(ql, qr, 2 * node, lo, mid)
        b = self.query(ql, qr, 2 * node + 1, mid, hi)
        return (a[0] + b[0], min(a[1], b[1]))


both = AssignAddTree(values)
both.add(0, 8, 1)                # [6, 4, 9, 7, 3, 8, 5, 2]
both.assign(2, 6, 0)             # [6, 4, 0, 0, 0, 0, 5, 2]   the earlier +1 on these is gone
both.add(4, 8, 5)                # [6, 4, 0, 0, 5, 5, 10, 7]
assert both.query(0, 8) == (37, 0)
assert both.query(4, 8) == (27, 5)


def test_assign_add_tree():
    rng = random.Random(5)
    for _ in range(60):
        n = rng.randint(1, 33)
        data = [rng.randint(-20, 20) for _ in range(n)]
        tree = AssignAddTree(data)
        for _ in range(100):
            lo = rng.randint(0, n)
            hi = rng.randint(lo, n)
            kind = rng.randrange(3)
            x = rng.randint(-10, 10)
            if kind == 0:
                data[lo:hi] = [x] * (hi - lo)
                tree.assign(lo, hi, x)
            elif kind == 1:
                for i in range(lo, hi):
                    data[i] += x
                tree.add(lo, hi, x)
            else:
                expected = (sum(data[lo:hi]), min(data[lo:hi], default=float("inf")))
                assert tree.query(lo, hi) == expected
```

The pending assignment is stored as `None` rather than 0 when absent, because 0 is a perfectly good value to assign.

## Fenwick trees

A segment tree stores $2n - 1$ values for $n$ elements. Peter Fenwick's **binary indexed tree** (1994), usually called a **Fenwick tree**, stores exactly $n$, in one flat array with no children or parents to compute, and its two operations are three-line loops. The price is generality: it computes **prefix** results, so it needs an operation that can be undone (sum, XOR) to turn two prefixes into a range, just like a prefix-sum array.

### Which range each index is responsible for

Internally the tree is **1-indexed**: slots `tree[1]` to `tree[n]`. Slot `i` does not store element `i`. It stores the sum of a block of elements **ending at** element `i`, and the block's length is the value of the lowest set bit of `i`:

$$
\texttt{tree[i]} = \text{sum of elements } i - \operatorname{lowbit}(i) + 1,\ \dots,\ i
\qquad\text{where } \operatorname{lowbit}(i) = i \mathbin{\&} (-i).
$$

The expression `i & -i` keeps only the lowest 1 bit of `i`; the [bit manipulation chapter](./bit-manipulation#two-tricks-with-the-lowest-set-bit) explains why two's complement makes that work. So `lowbit(12) = lowbit(0b1100) = 4`, and `tree[12]` covers the four elements 9, 10, 11, 12. Odd indices have lowbit 1 and cover just themselves. Powers of two cover everything up to themselves.

<figure>
<svg viewBox="0 0 360 178" width="360" role="img" aria-label="Fenwick tree responsibility ranges for sixteen positions, with the three ranges that make up the prefix of length 13 highlighted">
  <rect x="35.5" y="118" width="17" height="20" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/>
  <text x="44" y="133" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">1</text>
  <rect x="35.5" y="92" width="37" height="20" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/>
  <text x="64" y="107" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">2</text>
  <rect x="75.5" y="118" width="17" height="20" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/>
  <text x="84" y="133" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">3</text>
  <rect x="35.5" y="66" width="77" height="20" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/>
  <text x="104" y="81" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">4</text>
  <rect x="115.5" y="118" width="17" height="20" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/>
  <text x="124" y="133" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">5</text>
  <rect x="115.5" y="92" width="37" height="20" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/>
  <text x="144" y="107" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">6</text>
  <rect x="155.5" y="118" width="17" height="20" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/>
  <text x="164" y="133" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">7</text>
  <rect x="35.5" y="40" width="157" height="20" rx="3" fill="currentColor" fill-opacity="0.15" stroke="currentColor" stroke-width="3.5"/>
  <text x="184" y="55" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">8</text>
  <rect x="195.5" y="118" width="17" height="20" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/>
  <text x="204" y="133" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">9</text>
  <rect x="195.5" y="92" width="37" height="20" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/>
  <text x="224" y="107" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">10</text>
  <rect x="235.5" y="118" width="17" height="20" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/>
  <text x="244" y="133" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">11</text>
  <rect x="195.5" y="66" width="77" height="20" rx="3" fill="currentColor" fill-opacity="0.15" stroke="currentColor" stroke-width="3.5"/>
  <text x="264" y="81" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">12</text>
  <rect x="275.5" y="118" width="17" height="20" rx="3" fill="currentColor" fill-opacity="0.15" stroke="currentColor" stroke-width="3.5"/>
  <text x="284" y="133" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">13</text>
  <rect x="275.5" y="92" width="37" height="20" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/>
  <text x="304" y="107" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">14</text>
  <rect x="315.5" y="118" width="17" height="20" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/>
  <text x="324" y="133" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">15</text>
  <rect x="35.5" y="14" width="317" height="20" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/>
  <text x="344" y="29" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" fill="currentColor">16</text>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle">
    <text x="16" y="133">1</text>
    <text x="16" y="107">2</text>
    <text x="16" y="81">4</text>
    <text x="16" y="55">8</text>
    <text x="16" y="29">16</text>
  </g>
  <path d="M34 146 L354 146" fill="none" stroke="currentColor" stroke-width="1"/>
  <g fill="none" stroke="currentColor" stroke-width="1"><path d="M34 142 L34 150"/><path d="M54 142 L54 150"/><path d="M74 142 L74 150"/><path d="M94 142 L94 150"/><path d="M114 142 L114 150"/><path d="M134 142 L134 150"/><path d="M154 142 L154 150"/><path d="M174 142 L174 150"/><path d="M194 142 L194 150"/><path d="M214 142 L214 150"/><path d="M234 142 L234 150"/><path d="M254 142 L254 150"/><path d="M274 142 L274 150"/><path d="M294 142 L294 150"/><path d="M314 142 L314 150"/><path d="M334 142 L334 150"/><path d="M354 142 L354 150"/></g>
  <text x="194" y="170" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle" fill="currentColor">positions 1 to 16 (each tick is one position wide)</text>
</svg>
<figcaption>Each bar is one slot of a Fenwick tree with 16 elements, labelled with its index at its right end and drawn over the elements it sums. The row is the slot's lowbit, which is also the bar's length. The prefix of length 13 is the three highlighted bars: slots 13, 12 and 8.</figcaption>
</figure>

Why these blocks? Because they are exactly what you get by reading a prefix length in binary. Take the first 13 elements. In binary $13 = 1101_2 = 8 + 4 + 1$, so the prefix splits into a block of 8, then a block of 4, then a block of 1:

$$
\underbrace{1..8}_{\text{tree[8]}} \quad \underbrace{9..12}_{\text{tree[12]}} \quad \underbrace{13}_{\text{tree[13]}}
$$

The blocks end at 8, 12 and 13, which in binary are `1000`, `1100` and `1101`: the number 13 with its low bits stripped off one at a time. Every prefix length has a binary expansion with at most $\lfloor \log_2 n \rfloor + 1$ ones, so every prefix is the sum of at most that many slots. The Fenwick tree is the set of all blocks that can ever appear in such an expansion, and there is exactly one ending at each index.

### Prefix query and point update

**Prefix query.** To sum the first `i` elements, add `tree[i]`, then strip the lowest set bit from `i` and repeat until `i` is 0. Stripping the lowest bit is `i -= i & -i`. For 13: slots 13, 12, 8, then 0.

**Point update.** To add `delta` to element `i` (1-indexed), every slot whose block contains `i` must grow by `delta`. Those slots are found by the mirror-image step, `i += i & -i`. For element 5 in a tree of 16: slots 5, 6, 8, 16, which you can confirm in the figure by looking straight up from position 5.

Why does adding the lowbit find exactly the covering slots? Write a slot index as $j = A\,1\,0^p$ in binary: some high bits $A$, then a 1 at position $p$, then $p$ zeros. Its block has length $2^p$ and consists of the indices from $A\,0\,0^p + 1$ to $A\,1\,0^p$. So besides $j$ itself, the block contains precisely the numbers that agree with $j$ above position $p$, have a 0 at position $p$, and are nonzero below it. Turn that around: the slots covering element $i$ are $i$ itself, plus, for each 0 bit of $i$ that lies above its lowest 1 bit, the number formed by setting that 0 bit and clearing everything beneath it. Adding `lowbit(i)` produces the first of these: the carry ripples through the run of 1s at the bottom, lands on the first 0 above them, and leaves zeros below. The result's lowest set bit is that position, its higher bits are still the higher bits of $i$, and so the next step lands on the next 0 bit, and so on. For $5 = 00101_2$: set bit 1 to get $00110_2 = 6$, set bit 3 to get $01000_2 = 8$, set bit 4 to get $10000_2 = 16$.

Each loop changes one bit position per step and moves in one direction, so both take at most $\lfloor \log_2 n \rfloor + 1$ steps.

The class below hides the 1-indexing. From the outside, elements are numbered from 0, and `prefix(i)` is the sum of the **first `i` elements**, the same convention as the prefix array in [Prefix sums](./prefix-sums). With that convention the count `i` is already the right internal index, and `add` shifts by one.

```python
class Fenwick:
    """Point add and prefix sum in O(log n), in exactly n + 1 slots."""

    def __init__(self, n):
        self.n = n
        self.tree = [0] * (n + 1)          # slot 0 is unused

    def add(self, i, delta):
        """Add delta to element i (0-indexed)."""
        i += 1                              # to the internal 1-indexed slot
        while i <= self.n:
            self.tree[i] += delta
            i += i & -i                     # next slot whose block contains this element

    def prefix(self, i):
        """Sum of the first i elements, elements 0 .. i - 1."""
        total = 0
        while i > 0:
            total += self.tree[i]
            i -= i & -i                     # strip the lowest set bit
        return total

    def range_sum(self, lo, hi):
        return self.prefix(hi) - self.prefix(lo)


fen = Fenwick(len(values))
for index, x in enumerate(values):
    fen.add(index, x)

# Slot i holds the sum of the lowbit(i) elements ending at 1-indexed element i.
assert fen.tree[1:] == [5, 8, 8, 22, 2, 9, 4, 36]
assert fen.tree[6] == values[4] + values[5] and fen.tree[4] == sum(values[:4])
assert fen.prefix(7) == fen.tree[7] + fen.tree[6] + fen.tree[4] == 35     # 7 = 111 in binary
assert fen.range_sum(2, 7) == 27
fen.add(5, 3)                              # element 5 (the sixth) goes from 7 to 10
assert fen.range_sum(2, 7) == 30
```

To **set** an element rather than add to it, keep a plain copy of the array alongside and add the difference `new - old`.

### Building in O(n)

Calling `add` once per element costs $O(n \log n)$. A linear build uses the fact that each slot's block is nested directly inside the block of slot `i + lowbit(i)` (the first step of the update loop). Start with `tree[i]` equal to element `i`, sweep left to right, and push each finished slot into that one parent. By the time the sweep reaches a slot, everything below it has already been pushed in, so it is complete.

```python
def fenwick_from_list(data):
    """Build a Fenwick tree over data in O(n)."""
    fw = Fenwick(len(data))
    fw.tree[1:] = data
    for i in range(1, fw.n + 1):
        parent = i + (i & -i)
        if parent <= fw.n:
            fw.tree[parent] += fw.tree[i]
    return fw


assert fenwick_from_list(values).tree == [0, 5, 8, 8, 22, 2, 9, 4, 36]


def test_fenwick_against_brute_force():
    rng = random.Random(6)
    for _ in range(60):
        n = rng.randint(1, 50)
        data = [rng.randint(-20, 20) for _ in range(n)]
        fw = fenwick_from_list(data)
        slow = Fenwick(n)
        for i, x in enumerate(data):
            slow.add(i, x)
        assert fw.tree == slow.tree                    # both builds agree
        for _ in range(80):
            if rng.random() < 0.4:
                i, d = rng.randrange(n), rng.randint(-20, 20)
                data[i] += d
                fw.add(i, d)
            else:
                lo = rng.randint(0, n)
                hi = rng.randint(lo, n)
                assert fw.range_sum(lo, hi) == sum(data[lo:hi])
```

Each slot does constant work, so the build is $O(n)$ time. Space is $n + 1$ numbers.

### Range update, point query

Swap the roles. Suppose updates add `v` to a whole range and queries ask for one element. A [difference array](./prefix-sums#difference-arrays-many-range-updates) `d`, where `d[i]` is element `i` minus element `i - 1`, turns a range update into two point changes: `d[lo] += v` and `d[hi] -= v`. The current value of element `i` is the prefix sum `d[0] + ... + d[i]`. A plain difference array can only afford that prefix sum once, at the end. Keep the differences in a Fenwick tree and you can afford it at any time.

```python
class RangeAddPointQuery:
    def __init__(self, n):
        self.n = n
        self.diff = Fenwick(n)              # a Fenwick tree over the difference array

    def add(self, lo, hi, v):
        """Add v to elements lo .. hi - 1."""
        self.diff.add(lo, v)
        if hi < self.n:
            self.diff.add(hi, -v)

    def get(self, i):
        return self.diff.prefix(i + 1)      # d[0] + ... + d[i]


rp = RangeAddPointQuery(8)
rp.add(1, 7, 3)
rp.add(0, 4, 10)
assert [rp.get(i) for i in range(8)] == [10, 13, 13, 13, 3, 3, 3, 0]
```

Both operations are $O(\log n)$.

### Range update, range query with two trees

Range updates **and** range sums look like they need a lazy segment tree, but a little algebra makes two Fenwick trees enough. Keep the difference array `d` as before, so element $j$ is $a_j = d_0 + d_1 + \dots + d_j$. The sum of the first $i$ elements is

$$
P(i) = \sum_{j=0}^{i-1} a_j = \sum_{j=0}^{i-1} \sum_{k=0}^{j} d_k .
$$

Count how many times each $d_k$ appears: once for every $j$ from $k$ to $i - 1$, which is $i - k$ times. So

$$
P(i) = \sum_{k=0}^{i-1} (i - k)\, d_k \;=\; i \sum_{k=0}^{i-1} d_k \;-\; \sum_{k=0}^{i-1} k\, d_k .
$$

Both sums on the right are prefix sums of arrays that change in only two places per range update: the array of $d_k$ and the array of $k \cdot d_k$. One Fenwick tree for each.

A sanity check with numbers: start from zeros, add 3 to positions 1 through 6. Then $d_1 = 3$, $d_7 = -3$. The formula gives $P(5) = 5 \cdot 3 - 1 \cdot 3 = 12$, and indeed the first five elements are 0, 3, 3, 3, 3.

```python
class RangeAddRangeSum:
    def __init__(self, n):
        self.n = n
        self.d = Fenwick(n)                 # holds d[k]
        self.kd = Fenwick(n)                # holds k * d[k]

    def _bump(self, k, v):                  # d[k] += v
        if k < self.n:
            self.d.add(k, v)
            self.kd.add(k, k * v)

    def add(self, lo, hi, v):
        """Add v to elements lo .. hi - 1."""
        self._bump(lo, v)
        self._bump(hi, -v)

    def prefix(self, i):
        return i * self.d.prefix(i) - self.kd.prefix(i)

    def range_sum(self, lo, hi):
        return self.prefix(hi) - self.prefix(lo)


rr = RangeAddRangeSum(8)
rr.add(1, 7, 3)
assert rr.prefix(5) == 12 and rr.range_sum(0, 8) == 18 and rr.range_sum(6, 8) == 3


def test_fenwick_range_updates():
    rng = random.Random(7)
    for _ in range(60):
        n = rng.randint(1, 40)
        data = [0] * n
        point, ranged = RangeAddPointQuery(n), RangeAddRangeSum(n)
        for _ in range(80):
            lo = rng.randint(0, n)
            hi = rng.randint(lo, n)
            if rng.random() < 0.5:
                v = rng.randint(-10, 10)
                for i in range(lo, hi):
                    data[i] += v
                point.add(lo, hi, v)
                ranged.add(lo, hi, v)
            else:
                assert ranged.range_sum(lo, hi) == sum(data[lo:hi])
                i = rng.randrange(n)
                assert point.get(i) == data[i]
```

Each operation is a constant number of Fenwick operations: $O(\log n)$ time, $2n$ numbers of space. This covers range add with range sum only. Range assignment, or range add with range minimum, still needs the lazy segment tree.

### Finding the k-th element by binary lifting

Use a Fenwick tree as a **frequency table**: element `v` holds how many copies of value `v` are in a collection. Then `prefix(v)` counts the items smaller than `v`, and a natural inverse question is: which value is the `k`-th smallest item? More generally, given non-negative elements, find the first position where the running total reaches `k`.

Binary search over `prefix` answers it in $O(\log^2 n)$. The tree's shape allows $O(\log n)$. Build the answer one bit at a time, from the highest bit down. Keep a position `pos` such that the first `pos` elements are known to total less than `k`. To test whether `pos` can grow by a power of two `step`, we would need the sum of elements `pos + 1` to `pos + step`. Because `step` is smaller than every set bit of `pos` (we are going from high bits to low), `step` is the lowbit of `pos + step`, and so that sum is exactly `tree[pos + step]`: one array read, no loop.

```python
def fenwick_find_kth(fw, k):
    """Smallest 0-indexed position p with fw.prefix(p + 1) >= k.

    Requires every element to be non-negative. Returns fw.n if the total is below k.
    """
    pos = 0                                 # the first pos elements total less than k
    step = 1 << fw.n.bit_length()
    while step:
        nxt = pos + step
        if nxt <= fw.n and fw.tree[nxt] < k:
            pos = nxt                       # take the whole block and keep going
            k -= fw.tree[nxt]
        step >>= 1
    return pos


counts = fenwick_from_list([0, 2, 0, 1, 3, 0, 1])      # the multiset 1, 1, 3, 4, 4, 4, 6
assert [fenwick_find_kth(counts, k) for k in range(1, 8)] == [1, 1, 3, 4, 4, 4, 6]
assert fenwick_find_kth(counts, 8) == 7                # there is no 8th item


def test_fenwick_find_kth():
    rng = random.Random(8)
    for _ in range(200):
        n = rng.randint(1, 40)
        freq = [rng.randint(0, 3) for _ in range(n)]
        fw = fenwick_from_list(freq)
        items = sorted(v for v in range(n) for _ in range(freq[v]))
        for k in range(1, len(items) + 1):
            assert fenwick_find_kth(fw, k) == items[k - 1]
        assert fenwick_find_kth(fw, len(items) + 1) == n
```

With `add(v, 1)` to insert, `add(v, -1)` to delete and this search, a Fenwick tree is a dynamic sorted multiset over a bounded range of integers, with every operation in $O(\log n)$. Non-negativity matters: the search assumes running totals never decrease, the same monotonicity that any [binary search](./binary-search) needs.

A segment tree supports the same kind of search by walking down from the root: go left if the left child's total is at least `k`, otherwise subtract it and go right. That version also works for conditions such as "first element at least `x`" on a max tree.

## Sparse tables: static range minimum in O(1)

If the array **never changes**, range sums are solved by prefix sums. Range minimum is not, because minimum has no inverse. A segment tree gives $O(\log n)$ per query. A **sparse table** gives $O(1)$, at the cost of more preprocessing and memory.

Precompute the minimum of every window whose length is a power of two. Let `table[k][i]` be the minimum of the $2^k$ elements starting at position `i`. Level 0 is the array itself. Each higher level comes from the one below, since a window of length $2^k$ is two windows of length $2^{k-1}$ side by side:

$$
\texttt{table[k][i]} = \min\bigl(\texttt{table[k-1][i]},\ \texttt{table[k-1][i + } 2^{k-1}\texttt{]}\bigr).
$$

There are about $\log_2 n$ levels with at most $n$ entries each: $O(n \log n)$ time and space to build.

Now the query. Take a range of length `L = hi - lo` and let $2^k$ be the largest power of two not exceeding `L`. One window of length $2^k$ starting at `lo` and another of the same length **ending** at `hi` together cover the whole range, because $2 \cdot 2^k > L$ means the two cannot leave a gap. They usually overlap in the middle, and for a minimum that is harmless:

<figure>
<svg viewBox="0 0 360 150" width="360" role="img" aria-label="A range of six cells covered by two overlapping windows of four cells each">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="20" y="56" width="40" height="32"/>
    <rect x="60" y="56" width="40" height="32"/>
    <rect x="100" y="56" width="40" height="32"/>
    <rect x="140" y="56" width="40" height="32"/>
    <rect x="180" y="56" width="40" height="32"/>
    <rect x="220" y="56" width="40" height="32"/>
    <rect x="260" y="56" width="40" height="32"/>
    <rect x="300" y="56" width="40" height="32"/>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="14" text-anchor="middle">
    <text x="40" y="77">5</text>
    <text x="80" y="77">3</text>
    <text x="120" y="77">8</text>
    <text x="160" y="77">6</text>
    <text x="200" y="77">2</text>
    <text x="240" y="77">7</text>
    <text x="280" y="77">4</text>
    <text x="320" y="77">1</text>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle">
    <text x="40" y="104">0</text>
    <text x="80" y="104">1</text>
    <text x="120" y="104">2</text>
    <text x="160" y="104">3</text>
    <text x="200" y="104">4</text>
    <text x="240" y="104">5</text>
    <text x="280" y="104">6</text>
    <text x="320" y="104">7</text>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="2.5">
    <path d="M63 48 L63 38 L217 38 L217 48"/>
    <path d="M143 112 L143 122 L297 122 L297 112"/>
  </g>
  <rect x="140" y="56" width="80" height="32" fill="currentColor" fill-opacity="0.15" stroke="none"/>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="140" y="28">table[2][1]: min of 3, 8, 6, 2 is 2</text>
    <text x="220" y="140">table[2][3]: min of 6, 2, 7, 4 is 2</text>
  </g>
</svg>
<figcaption><code>query(1, 7)</code> has length 6, so k = 2 and the windows have length 4. One starts at 1, the other ends at 7. Positions 3 and 4 (shaded) are counted twice, which cannot change a minimum. The answer is min(2, 2) = 2.</figcaption>
</figure>

```python
from math import gcd


class SparseTable:
    """Static range queries in O(1) for an idempotent operation such as min, max or gcd."""

    def __init__(self, data, op=min):
        self.op = op
        self.table = [list(data)]
        k = 1
        while (1 << k) <= len(data):
            prev = self.table[-1]
            half = 1 << (k - 1)
            self.table.append([op(prev[i], prev[i + half])
                               for i in range(len(data) - (1 << k) + 1)])
            k += 1

    def query(self, lo, hi):
        """op over elements lo .. hi - 1. The range must not be empty."""
        k = (hi - lo).bit_length() - 1      # largest k with 2**k <= hi - lo
        return self.op(self.table[k][lo], self.table[k][hi - (1 << k)])


rmq = SparseTable(values)
assert rmq.table[2] == [3, 2, 2, 2, 1]      # minima of the five windows of length 4
assert rmq.query(1, 7) == min(rmq.table[2][1], rmq.table[2][3]) == 2
assert rmq.query(0, 3) == 3 and rmq.query(5, 6) == 7 and rmq.query(0, 8) == 1


def test_sparse_table():
    rng = random.Random(9)
    for _ in range(60):
        n = rng.randint(1, 45)
        data = [rng.randint(1, 60) for _ in range(n)]
        low, high, common = SparseTable(data), SparseTable(data, max), SparseTable(data, gcd)
        for lo in range(n):
            for hi in range(lo + 1, n + 1):
                assert low.query(lo, hi) == min(data[lo:hi])
                assert high.query(lo, hi) == max(data[lo:hi])
                expected = 0
                for x in data[lo:hi]:
                    expected = gcd(expected, x)
                assert common.query(lo, hi) == expected
```

`(hi - lo).bit_length() - 1` is $\lfloor \log_2 (hi - lo) \rfloor$ computed with integers, so there is no floating-point rounding to worry about. In languages without such a built-in, precompute a table of logarithms with `log[i] = log[i // 2] + 1`.

### Why it needs idempotence

The two windows overlap, so the elements in the middle are combined into the answer twice. That is only safe if combining a value with itself changes nothing: `op(x, x) == x`. Such an operation is called **idempotent**. Minimum, maximum, gcd, bitwise AND and bitwise OR are idempotent. Sum, product and XOR are not: the overlap is counted twice (or, for XOR, cancels itself out).

```python
wrong = SparseTable(values, op=lambda a, b: a + b)
assert wrong.query(1, 7) == 19 + 19 == 38             # windows [1,5) and [3,7) both sum to 19
assert sum(values[1:7]) == 30                         # the overlap 6 + 2 was counted twice
assert wrong.query(0, 4) == 2 * sum(values[0:4]) == 44    # coinciding windows count everything twice
```

So the three structures ask for three different properties, and it is worth keeping them apart:

- prefix sums and Fenwick trees need an **inverse** (to subtract one prefix from another),
- sparse tables need **idempotence** (to tolerate overlap),
- segment trees need only **associativity**, because they tile a range with disjoint blocks and never subtract.

A sparse table can still answer non-idempotent queries by using *disjoint* power-of-two windows, one for each 1 bit of the length, but that takes $O(\log n)$ per query and gives up the reason for building it.

The other limitation is in the name of the section: the array must be static. One element belongs to up to $2^k$ windows on level $k$, so a single change can invalidate a constant fraction of the whole table.

## Choosing between them

All five tools in this book answer "something about a contiguous range". Pick the simplest one that supports the operations you actually have.

| Structure | Update | Query | Reach for it when |
|---|---|---|---|
| Prefix sums | none (rebuild is $O(n)$) | $O(1)$ range sum | the array never changes and the operation has an inverse |
| Difference array | $O(1)$ range add | $O(n)$ once, at the end | all updates come before all reads |
| Fenwick tree | $O(\log n)$ point add (range add with the tricks above) | $O(\log n)$ prefix or range sum | sums or counts with updates mixed in; smallest and simplest code |
| Segment tree | $O(\log n)$ point; $O(\log n)$ range with lazy tags | $O(\log n)$ any associative combine | minimum or maximum with updates, range assignment, custom summaries, searching inside the tree |
| Sparse table | none | $O(1)$ min, max or gcd | static array, very many queries, idempotent operation |

Memory follows the same order of generality: $n$ numbers for a prefix array or a Fenwick tree, $2n$ to $4n$ for a segment tree (twice that with lazy tags), and $n \log_2 n$ for a sparse table, which is about 17 times the array for $n = 10^5$.

Some rules of thumb that follow from the properties, not from taste:

- **Sum plus point updates**: Fenwick tree. A segment tree works too, with more code and more memory.
- **Minimum or maximum plus updates**: segment tree. A Fenwick tree cannot subtract prefixes of a minimum. (It can maintain a *prefix* maximum if values only ever increase, which is enough for some problems, but that is a special case.)
- **Range updates plus range queries**: for add and sum, two Fenwick trees or a lazy segment tree; for anything else, a lazy segment tree.
- **No updates**: do not build a tree. Prefix sums for sums, a sparse table for minimum and maximum.
- **All queries known in advance and updates only at the start**: a difference array followed by a prefix array costs $O(n + q)$ and beats everything above.

## Applications

### Coordinate compression and counting

A Fenwick tree used as a frequency table needs one slot per possible value. If the values are arbitrary integers, perhaps as large as $10^9$ or negative, that is too many slots, and yet with $n$ values only $n$ distinct ones ever occur. **Coordinate compression** replaces each value by its **rank** among the distinct values present: the smallest becomes 0, the next 1, and so on. Ranks preserve every comparison (`a < b` exactly when `rank(a) < rank(b)`), which is all a counting structure cares about, and they fit in a tree of size at most $n$.

```python
def compress(data):
    """Map each value to its rank among the distinct values: O(n log n)."""
    rank = {v: r for r, v in enumerate(sorted(set(data)))}
    return [rank[v] for v in data], len(rank)


assert compress([40, -7, 1000000000, 40, 3]) == ([2, 0, 3, 2, 1], 4)
```

Now the classic use. For each element of a list, count how many **smaller elements lie to its right**. Sweep from right to left, keeping a frequency table of the values already passed. When the sweep stands on `x`, the elements to its right are exactly the ones in the table, and the number of them smaller than `x` is the prefix count below `rank(x)`. Then insert `x` and move on.

```python
def count_smaller_after(data):
    """result[i] = number of j > i with data[j] < data[i]."""
    ranks, distinct = compress(data)
    seen = Fenwick(distinct)                # seen[r] = how many values of rank r so far
    result = [0] * len(data)
    for i in range(len(data) - 1, -1, -1):
        result[i] = seen.prefix(ranks[i])   # ranks 0 .. rank - 1: strictly smaller
        seen.add(ranks[i], 1)
    return result


assert count_smaller_after([5, 2, 6, 1]) == [2, 1, 1, 0]
assert count_smaller_after([2, 2, 2]) == [0, 0, 0]     # equal values are not smaller


def count_inversions_fenwick(data):
    """Number of pairs i < j with data[i] > data[j]."""
    return sum(count_smaller_after(data))


assert count_inversions_fenwick([2, 4, 1, 3, 5]) == 3
assert count_inversions_fenwick([3, 2, 1]) == 3
```

Summing the per-element counts gives the number of **inversions**, the pairs that are out of order. [Sorting](./sorting#the-merge-step-is-useful-on-its-own) counts the same quantity inside merge sort. Both run in $O(n \log n)$ time and $O(n)$ space. The Fenwick version has one advantage: it is an online sweep with a queryable table, so the condition is easy to vary.

For example, count the pairs $i < j$ with `data[i] > 2 * data[j]`. The value being looked up, `2 * data[j]`, need not be in the list, so instead of a rank dictionary use binary search in the sorted distinct values: `bisect_right` gives the number of distinct values that are at most the target, which is exactly the prefix length to query.

```python
from bisect import bisect_right


def count_reverse_pairs(data):
    """Number of pairs i < j with data[i] > 2 * data[j]."""
    distinct = sorted(set(data))
    rank = {v: r for r, v in enumerate(distinct)}
    seen = Fenwick(len(distinct))
    pairs = 0
    for j, x in enumerate(data):            # everything in the table lies to the left of j
        at_most = seen.prefix(bisect_right(distinct, 2 * x))
        pairs += j - at_most                # earlier values strictly greater than 2 * x
        seen.add(rank[x], 1)
    return pairs


assert count_reverse_pairs([1, 3, 2, 3, 1]) == 2
assert count_reverse_pairs([2, 4, 3, 5, 1]) == 3


def test_counting_applications():
    rng = random.Random(10)
    for _ in range(200):
        n = rng.randint(0, 30)
        data = [rng.randint(-15, 15) for _ in range(n)]
        smaller = [sum(data[j] < data[i] for j in range(i + 1, n)) for i in range(n)]
        assert count_smaller_after(data) == smaller
        assert count_inversions_fenwick(data) == sum(smaller)
        brute = sum(data[i] > 2 * data[j] for i in range(n) for j in range(i + 1, n))
        assert count_reverse_pairs(data) == brute
```

The pattern generalizes: **sweep in one dimension, keep a Fenwick or segment tree indexed by the other.** "How many earlier points have a smaller value" is a two-dimensional dominance count, flattened into a one-dimensional structure by processing one coordinate in order.

### Other shapes you will meet

These are variations on the same machinery, described briefly so you can recognize them.

- **Trees indexed by value or time instead of position.** A booking system that asks "what is the largest number of overlapping events?" is a range add (one per event, over its time interval) with a global maximum: a lazy segment tree with add tags and a max summary.
- **Huge coordinate ranges.** If positions go up to $10^9$ and the operations are known in advance, compress the coordinates first. If they arrive online, allocate nodes only when a path first reaches them (a **dynamic** or **sparse** segment tree, typically with children stored in dictionaries or index arrays). Each operation creates at most $O(\log C)$ nodes for a coordinate range of size $C$.
- **Two dimensions.** A Fenwick tree of Fenwick trees supports point update and rectangle sum in $O(\log^2 n)$ by running the lowbit loop on rows and, inside it, on columns. It is the updatable form of the 2D prefix sums in [Prefix sums](./prefix-sums#prefix-sums-in-two-dimensions).

## Common traps

- **Mixing inclusive and half-open ranges.** Decide once. With half-open `[lo, hi)`, children are `[lo, mid)` and `[mid, hi)` and a leaf has `hi - lo == 1`. With inclusive ranges the split is `[lo, mid]` and `[mid + 1, hi]`. Mixing the two produces infinite recursion or off-by-one answers.
- **Allocating `2 * n` for a recursive segment tree.** The heap-numbered recursive tree needs up to `4 * n` slots when $n$ is not a power of two. Only the bottom-up layout fits in `2 * n`.
- **The wrong identity.** Returning 0 for "no overlap" in a minimum tree silently makes every answer at most 0. The identity must be neutral for the operation: $+\infty$ for min, $-\infty$ for max.
- **Forgetting to push down before descending, or to pull up after.** Either one breaks the lazy invariant. Push in *both* update and query, at every partial node.
- **Applying a tag to the node's children but not to the node, or the reverse.** The convention in this chapter: a node's own value already includes its tag; the tag is what the children are still owed. Stick to one convention.
- **Forgetting the block length.** A range add changes a sum by `delta * length`, but changes a minimum by `delta`. Getting these the wrong way round passes small tests surprisingly often.
- **Composing two kinds of tag in the wrong order.** With assign and add, an assignment must clear the pending addition, and push-down must deliver the assignment first.
- **Using 0 to mean "no pending assignment".** Assigning 0 is legitimate. Use `None` or a separate flag.
- **Index 0 in a Fenwick tree.** `0 & -0` is 0, so a loop that starts at internal index 0 never moves. Fenwick slots are 1-indexed; shift at the boundary of the class.
- **Calling a Fenwick tree with a value instead of a rank.** After coordinate compression, every index into the tree must be a rank.
- **Fenwick trees for minimum.** There is no subtraction for min, so `prefix(hi) - prefix(lo)` has no analogue.
- **Running the k-th search with negative entries.** The descent assumes running totals never decrease.
- **A sparse table for sums, or for an array that changes.** Overlap double counts, and one update can touch $O(n)$ entries.
- **Computing $\lfloor \log_2 L \rfloor$ with floating point.** Use `bit_length` or an integer log table.

## Explain it simply

Imagine a company that wants to know, at any moment, the total sales between any two shops along a long street. One way is to walk the street and add up every shop each time someone asks: slow to answer. Another is to keep a running total painted on each door: instant to answer, but when one shop corrects its figure, every door after it has to be repainted.

A segment tree is a management hierarchy. Each pair of neighbouring shops reports to a team lead who knows their combined total, each pair of team leads reports to a manager, and so on up to one director who knows the total for the whole street. When a shop's figure changes, only its own chain of bosses updates their numbers, one per level. When someone asks about a stretch of the street, you do not ask every shop. You ask the few bosses whose teams lie entirely inside the stretch, and only at the two ragged ends do you go down to smaller teams.

Lazy propagation is a manager being sensibly lazy. Told "everyone in your division gets a raise of 3", the manager updates the division's total at once and sticks a note on the office door, and only passes the note to the team leads when somebody actually needs to look inside the division.

A Fenwick tree is the same hierarchy with half the staff removed. Each person keeps one total for a block that ends at their own position, with block sizes 1, 2, 4, 8 chosen so that "everything up to here" is always a handful of blocks, one per binary digit. It can only answer "total from the start up to here", so a stretch in the middle is one such answer minus another.

A sparse table is for a street that never changes. You write down, in advance, the cheapest shop in every stretch of 1, 2, 4, 8 shops. Any stretch is then covered by two of those, possibly overlapping, and asking "which is cheapest" twice about the same shop does no harm.

## Practice questions

1. A prefix-sum array answers range sums in $O(1)$. What does one element change cost, and why?
2. For a segment tree over 8 elements, list the nodes (as half-open ranges) that `query(1, 6)` uses in its answer.
3. Explain why a range query visits at most about four nodes per level.
4. Why does a recursive, heap-numbered segment tree allocate `4 * n` slots while the bottom-up version needs only `2 * n`?
5. Which two properties must `combine` have for a segment tree, and which property that prefix sums need is *not* required?
6. State the lazy propagation invariant. In `RangeAddSumTree`, a node covering 8 elements has total 50 and receives `add` of 2 over its whole range. What are its total and tag afterwards, and what happens to its children?
7. In a Fenwick tree (1-indexed), which elements does slot 12 sum? Which slots are read for the prefix of length 11, and which slots are written when element 11 changes, in a tree of 16?
8. Derive how two Fenwick trees support range add with range sum.
9. A sparse table over `[4, 9, 2, 7, 5]` answers `query(1, 4)`. Which two table entries does it read, and what is the answer? Why would the same structure give a wrong range sum?
10. For each scenario, choose a structure: (a) static array, a million range-minimum queries; (b) point updates and range sums; (c) add to a range and ask for a range minimum; (d) a thousand range adds, then print the array once.
11. Count the inversions of `[3, 1, 4, 1, 5]` by the right-to-left Fenwick sweep, showing the count contributed by each element.
12. Why is coordinate compression safe for counting problems, and when is it *not* applicable?

::: details Answers
1. $O(n)$. `prefix[j]` includes element `i` for every `j > i`, so changing one element changes every later prefix entry. In the chapter's example, changing index 2 of 8 elements altered 6 of the 9 entries.
2. `[1,2)`, `[2,4)` and `[4,6)`. The leaf `[1,2)` is used because `[0,2)` is only partly inside; `[2,4)` and `[4,6)` are whole blocks.
3. A node recurses only if it partially overlaps the query, which requires one of the query's two boundaries to fall strictly inside its range. Nodes on one level are disjoint, so at most two are partial. Only those spawn children, giving at most four visited nodes on the next level, of which again at most two are partial.
4. The recursive tree numbers children `2i` and `2i + 1` from a root that splits at the midpoint. When $n$ is not a power of two, the deepest level is $\lceil \log_2 n \rceil$ and indices there can approach $2 \cdot 2^{\lceil \log_2 n \rceil} < 4n$, with gaps in the numbering. The bottom-up version places the $n$ leaves at `n .. 2n - 1` and has exactly $n - 1$ internal slots, with no gaps.
5. Associativity and an identity element. An inverse is not required (so minimum, maximum and gcd work), and neither is commutativity.
6. A node's value is correct for its range once all ancestors' tags have been pushed; its tag is an update already included in its own value but still owed to its descendants. The node's total becomes $50 + 2 \times 8 = 66$ and its tag grows by 2. Its children are not touched until a later operation needs to descend, at which point each child of 4 elements gains $2 \times 4 = 8$ and a tag of 2.
7. `lowbit(12) = 4`, so slot 12 sums elements 9 to 12. Prefix 11 (`1011`): slots 11, 10, 8. Updating element 11: slots 11, 12, 16.
8. Keep the difference array $d$, so a range add is two point changes. The prefix sum of the first $i$ elements is $\sum_{k < i} (i - k) d_k = i \sum_{k < i} d_k - \sum_{k < i} k\, d_k$, since $d_k$ contributes to each of the elements $k, \dots, i - 1$. One tree stores $d_k$, the other $k \cdot d_k$; each range add makes two point updates in each tree, and each prefix query reads one prefix from each.
9. Length 3, so $k = 1$ and windows of length 2: `table[1][1] = min(9, 2) = 2` and `table[1][2] = min(2, 7) = 2`. The answer is 2. For sums the two windows would give $11 + 9 = 20$ instead of 18, because the overlapping element 2 is counted twice; sum is not idempotent.
10. (a) Sparse table. (b) Fenwick tree. (c) Lazy segment tree with add tags and a min summary. (d) Difference array, then one prefix-sum sweep.
11. Sweep right to left: 5 sees nothing smaller (0); the second 1 sees `[5]`, nothing smaller (0); 4 sees `[1, 5]`, one smaller (1); the first 1 sees `[4, 1, 5]`, none strictly smaller (0); 3 sees `[1, 4, 1, 5]`, two smaller (2). Total 3 inversions.
12. Replacing values by ranks preserves every order comparison between values that occur, and counting queries depend only on order. It is not applicable when the answer depends on actual magnitudes or gaps (for example, sums of the values themselves, unless you store the original values as weights at their ranks), or when the values are not known in advance and so cannot be sorted first.
:::

The numeric answers above are checked here:

```python
def test_practice_answers():
    assert canonical_blocks(8, 1, 6) == [(1, 2), (2, 4), (4, 6)]

    node = RangeAddSumTree([6, 6, 6, 6, 6, 6, 7, 7])       # one node of 8 elements, total 50
    node.add(0, 8, 2)
    assert (node.total[1], node.pending[1]) == (66, 2)
    assert node.total[2] == 24                              # the children have not been told yet
    assert node.query(0, 4) == 32                           # descending pushes: 24 + 2 * 4

    assert 12 - (12 & -12) + 1 == 9                         # slot 12 covers elements 9 .. 12
    read, i = [], 11
    while i > 0:
        read.append(i)
        i -= i & -i
    written, i = [], 11
    while i <= 16:
        written.append(i)
        i += i & -i
    assert read == [11, 10, 8] and written == [11, 12, 16]

    st = SparseTable([4, 9, 2, 7, 5])
    assert (st.table[1][1], st.table[1][2], st.query(1, 4)) == (2, 2, 2)
    assert (9 + 2) + (2 + 7) == 20 and sum([9, 2, 7]) == 18

    assert count_smaller_after([3, 1, 4, 1, 5]) == [2, 0, 1, 0, 0]
    assert count_inversions_fenwick([3, 1, 4, 1, 5]) == 3
```

## Suggested problems

- [307. Range Sum Query - Mutable](https://leetcode.com/problems/range-sum-query-mutable/): point update and range sum; write it with both a Fenwick tree and a segment tree.
- [315. Count of Smaller Numbers After Self](https://leetcode.com/problems/count-of-smaller-numbers-after-self/): the right-to-left sweep with coordinate compression.
- [493. Reverse Pairs](https://leetcode.com/problems/reverse-pairs/): the same sweep with a lookup value that is not in the array.
- [327. Count of Range Sum](https://leetcode.com/problems/count-of-range-sum/): a Fenwick tree over compressed prefix sums.
- [1649. Create Sorted Array through Instructions](https://leetcode.com/problems/create-sorted-array-through-instructions/): counts of smaller and of larger values as items arrive.
- [732. My Calendar III](https://leetcode.com/problems/my-calendar-iii/): range add with a global maximum over a huge coordinate range.
- [699. Falling Squares](https://leetcode.com/problems/falling-squares/): range maximum query and range assignment with compressed coordinates.
- [2407. Longest Increasing Subsequence II](https://leetcode.com/problems/longest-increasing-subsequence-ii/): a max segment tree indexed by value.

## Further reading

- [CP-Algorithms: Segment Tree](https://cp-algorithms.com/data_structures/segment_tree.html), [Fenwick Tree](https://cp-algorithms.com/data_structures/fenwick.html) and [Sparse Table](https://cp-algorithms.com/data_structures/sparse-table.html) (CC BY-SA 4.0). Thorough references with many variants, including two-dimensional, persistent and dynamically allocated segment trees.
- Al.Cash, [Efficient and easy segment trees](https://codeforces.com/blog/entry/18051), Codeforces blog. The source most people learn the bottom-up `2 * n` layout from, including non-commutative combines and lazy propagation without recursion.
- Peter M. Fenwick, "A new data structure for cumulative frequency tables", *Software: Practice and Experience*, 1994. The paper that introduced the binary indexed tree.
- In this book: [Prefix sums](./prefix-sums) for the static case and difference arrays, [Bit manipulation and bitmasks](./bit-manipulation) for the lowest-set-bit trick, and [Heaps and top-k](./heaps) for the array layout of a binary tree.
