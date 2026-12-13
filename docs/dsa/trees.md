---
title: "Trees and binary search trees"
description: "Trees from first principles: structure and height, traversals and why they work, recursion patterns, binary search trees, balance and lowest common ancestors."
---

# Trees and binary search trees

A **tree** is a hierarchy of nodes in which every node except the root has exactly one parent. A **binary search tree** keeps smaller keys in the left subtree and larger keys in the right, so search, insert and delete take time proportional to the tree's height.

## Where this fits

A [linked list](./linked-lists) gives every node one successor. Give every node up to two (or more) and you have a **tree**: the natural shape for anything hierarchical, such as folders, expressions, organization charts and the decisions in a [backtracking](./backtracking) search. Trees are also the most direct use of [recursion](./recursion), because a tree is defined recursively: a node whose children are themselves trees.

Several later chapters are trees with one extra rule. A **binary search tree** (this chapter) keeps keys in order so that [binary search](./binary-search) works on data that changes. A [heap](./heaps) keeps the smallest key on top. A [trie](./tries) stores strings along its paths. And a tree is a special [graph](./graph-traversal): connected, with no cycles.

## Vocabulary

- **Node**: one element. **Edge**: a parent-to-child link.
- **Root**: the only node with no parent. **Leaf**: a node with no children.
- **Depth** of a node: the number of edges from the root down to it. The root has depth 0.
- **Height** of a node: the number of edges on the longest path down to a leaf. The height of the tree is the height of the root.
- **Subtree**: a node together with all its descendants.
- **Binary tree**: every node has at most two children, called left and right.

Some sources count nodes instead of edges for depth and height, which shifts everything by one. When you read or state a height, say which convention you mean.

<!--FIG:tree-bst-->
<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 230 174" width="230" role="img" aria-label="A binary search tree with root 8, children 4 and 12, and leaves 2, 6 and 14">
<defs><marker id="arrtree1" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
<g fill="none" stroke="currentColor" stroke-width="1.5">
<path d="M104.6 39.8 L69.4 76.2"/>
<path d="M52.5 100.5 L37.5 131.5"/>
<path d="M65.5 100.5 L80.5 131.5"/>
<path d="M125.4 39.8 L160.6 76.2"/>
<path d="M177.5 100.5 L192.5 131.5"/>
<circle cx="115.0" cy="29.0" r="15"/>
<circle cx="59.0" cy="87.0" r="15"/>
<circle cx="31.0" cy="145.0" r="15"/>
<circle cx="87.0" cy="145.0" r="15"/>
<circle cx="171.0" cy="87.0" r="15"/>
<circle cx="199.0" cy="145.0" r="15"/>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle">
<text x="115.0" y="33.5">8</text>
<text x="59.0" y="91.5">4</text>
<text x="31.0" y="149.6">2</text>
<text x="87.0" y="149.6">6</text>
<text x="171.0" y="91.5">12</text>
<text x="199.0" y="149.6">14</text>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" opacity="0.8">
</g>
</svg>
</div>
<figcaption>The example tree used in this chapter. It is a binary search tree: everything left of a node is smaller, everything right is larger. Height 2, six nodes, five edges.</figcaption>
</figure>
<!--/FIG-->

### Two facts worth being able to prove

**A tree with $n$ nodes has exactly $n - 1$ edges.** Every node except the root has exactly one parent, and each edge is one such parent link.

**A binary tree of height $h$ has at most $2^{h+1} - 1$ nodes.** Level $d$ holds at most $2^d$ nodes, since each level can at most double the previous one, and $1 + 2 + 4 + \dots + 2^h = 2^{h+1} - 1$. Turned around: a binary tree with $n$ nodes has height at least $\log_2(n + 1) - 1$. So the height lies between about $\log_2 n$ (a full, bushy tree) and $n - 1$ (a chain). Almost every tree operation costs time proportional to the height, which is why this range matters so much.

## Representing a tree

```python
from collections import deque


class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right


def build_tree(values):
    """Build a tree from a level-by-level list, with None for a missing child."""
    if not values:
        return None
    it = iter(values)
    root = TreeNode(next(it))
    queue = deque([root])
    while queue:
        node = queue.popleft()
        for side in ("left", "right"):
            value = next(it, None)
            if value is not None:
                child = TreeNode(value)
                setattr(node, side, child)
                queue.append(child)
    return root


EXAMPLE = build_tree([8, 4, 12, 2, 6, None, 14])       # the tree in the figure
assert EXAMPLE.left.right.val == 6 and EXAMPLE.right.left is None
```

The level-by-level list format is the one LeetCode uses to show trees. `None` stands for "no child here".

## Thinking recursively about trees

Nearly every tree function has the same skeleton:

1. **Base case:** an empty tree (`None`). Decide what the answer is for nothing at all.
2. **Trust the recursion** to answer the question for the left and right subtrees.
3. **Combine** those two answers with the current node.

[104. Maximum Depth of Binary Tree](https://leetcode.com/problems/maximum-depth-of-binary-tree/) is the model example. It counts nodes on the longest root-to-leaf path:

```python
def max_depth(root):
    if root is None:
        return 0                                         # an empty tree has no levels
    return 1 + max(max_depth(root.left), max_depth(root.right))


assert max_depth(EXAMPLE) == 3
assert max_depth(None) == 0
```

**Why it is correct:** by induction on the size of the tree. For an empty tree the answer 0 is right. Otherwise assume the function is right for both subtrees, which are smaller. The longest path from the root goes through one child and continues along that child's longest path, so the answer is one more than the larger of the two.

**Cost:** each node is visited once and does $O(1)$ work, so $O(n)$ time. The call stack holds one frame per level of the current path, so the extra space is $O(h)$: $O(\log n)$ for a balanced tree, $O(n)$ for a chain.

Making the base case `None` rather than "a leaf" keeps the code short: you never have to check whether each child exists before recursing.

## Traversals

A traversal visits every node once. The three depth-first orders differ only in when the node itself is handled relative to its subtrees.

| Order | Sequence | On the example tree | Typical use |
|---|---|---|---|
| Preorder | node, left, right | 8, 4, 2, 6, 12, 14 | Copying or serializing a tree: a parent is seen before its children |
| Inorder | left, node, right | 2, 4, 6, 8, 12, 14 | Reading a BST in sorted order |
| Postorder | left, right, node | 2, 6, 4, 14, 12, 8 | Anything that needs the children's results first: sizes, heights, deleting |
| Level order | level by level | 8, 4, 12, 2, 6, 14 | Shortest distance from the root, per-level questions |

```python
def preorder(root):
    return [] if root is None else [root.val] + preorder(root.left) + preorder(root.right)


def inorder(root):
    return [] if root is None else inorder(root.left) + [root.val] + inorder(root.right)


def postorder(root):
    return [] if root is None else postorder(root.left) + postorder(root.right) + [root.val]


assert preorder(EXAMPLE) == [8, 4, 2, 6, 12, 14]
assert inorder(EXAMPLE) == [2, 4, 6, 8, 12, 14]
assert postorder(EXAMPLE) == [2, 6, 4, 14, 12, 8]
```

Those one-liners are easy to read but copy lists at every level, which can cost $O(n^2)$ on a chain. The usual efficient form appends to one shared list from a helper.

### Inorder without recursion

The call stack can be replaced by an explicit stack. The invariant: the stack holds exactly the nodes whose left subtree is being (or has been) processed and whose own value has not been output yet.

```python
def inorder_iterative(root):
    result, stack, node = [], [], root
    while node or stack:
        while node:                   # go as far left as possible, remembering the way
            stack.append(node)
            node = node.left
        node = stack.pop()            # leftmost unvisited node
        result.append(node.val)
        node = node.right             # then handle its right subtree
    return result


assert inorder_iterative(EXAMPLE) == inorder(EXAMPLE)
```

This version is what you need when the tree may be deep enough to hit the recursion limit, or when you want to pause the traversal partway, as in [230. Kth Smallest Element in a BST](https://leetcode.com/problems/kth-smallest-element-in-a-bst/).

### Level order is breadth-first search

Use a queue. Processing the queue one whole level at a time gives the levels as separate lists ([102. Binary Tree Level Order Traversal](https://leetcode.com/problems/binary-tree-level-order-traversal/)):

```python
def level_order(root):
    levels = []
    queue = deque([root] if root else [])
    while queue:
        level = []
        for _ in range(len(queue)):   # exactly the nodes of the current level
            node = queue.popleft()
            level.append(node.val)
            if node.left:
                queue.append(node.left)
            if node.right:
                queue.append(node.right)
        levels.append(level)
    return levels


assert level_order(EXAMPLE) == [[8], [4, 12], [2, 6, 14]]
```

`len(queue)` is read once, before the inner loop starts, so nodes added during the loop wait for the next round. Time $O(n)$, space $O(w)$ where $w$ is the widest level, which can be about $n / 2$. This is the same algorithm as BFS in [Graphs: BFS, DFS and grids](./graph-traversal), minus the visited set, which a tree does not need because there is only one path to each node.

## Two patterns that solve most tree problems

### Pattern 1: return one thing, record another

[543. Diameter of Binary Tree](https://leetcode.com/problems/diameter-of-binary-tree/) asks for the longest path between any two nodes, in edges. The path has a highest node, and at that node it is "longest path down the left side plus longest path down the right side". But a parent cannot use that bent path. A parent can only extend a straight downward path. So the helper **returns** the height (what the parent needs) and **records** the best bent path (what the question needs).

```python
def diameter(root):
    best = 0

    def height(node):
        """Number of nodes on the longest downward path from node."""
        nonlocal best
        if node is None:
            return 0
        left, right = height(node.left), height(node.right)
        best = max(best, left + right)        # edges on the path that bends at this node
        return 1 + max(left, right)           # what the parent can extend

    height(root)
    return best


assert diameter(EXAMPLE) == 4                 # 2 - 4 - 8 - 12 - 14
```

The same shape solves [110. Balanced Binary Tree](https://leetcode.com/problems/balanced-binary-tree/) and [124. Binary Tree Maximum Path Sum](https://leetcode.com/problems/binary-tree-maximum-path-sum/). The naive alternative, calling a separate `height` function at every node, recomputes heights repeatedly and costs $O(n^2)$ on a chain.

### Pattern 2: pass information down

Some conditions depend on ancestors, not descendants. Pass what the ancestors imply as extra parameters. The standard example is validating a binary search tree, next.

## Binary search trees

A **binary search tree (BST)** is a binary tree with one invariant, which must hold at **every** node:

> every key in the node's left subtree is smaller than the node's key, and every key in its right subtree is larger.

(Duplicates need a convention, such as "equal keys go right" or "store a count". Assume distinct keys here.)

The invariant is about whole subtrees, not just the two children. That is the most common misunderstanding, and it leads to this wrong validator:

```python
def is_bst_wrong(root):
    """Only compares each node with its children. Not enough."""
    if root is None:
        return True
    if root.left and root.left.val >= root.val:
        return False
    if root.right and root.right.val <= root.val:
        return False
    return is_bst_wrong(root.left) and is_bst_wrong(root.right)


def is_bst(root, low=float("-inf"), high=float("inf")):
    """Every key must lie strictly between the bounds set by its ancestors."""
    if root is None:
        return True
    if not (low < root.val < high):
        return False
    return is_bst(root.left, low, root.val) and is_bst(root.right, root.val, high)


tricky = build_tree([5, 1, 7, None, None, 3, 8])      # 3 sits in the right subtree of 5
assert is_bst_wrong(tricky) is True                   # fooled: 3 < 7 looks fine locally
assert is_bst(tricky) is False
assert is_bst(EXAMPLE) is True
```

Going left tightens the upper bound and going right tightens the lower bound. This is [98. Validate Binary Search Tree](https://leetcode.com/problems/validate-binary-search-tree/).

### Why an inorder traversal of a BST is sorted

By induction on the height. An empty tree gives an empty, sorted list. Otherwise, inorder outputs the left subtree, then the root, then the right subtree. By the induction hypothesis each subtree comes out sorted. By the BST invariant everything in the left part is smaller than the root and everything in the right part is larger. So the whole sequence is sorted.

The converse also holds, which gives a second way to validate a BST: traverse inorder and check that the values strictly increase.

### Search and insert

The invariant tells you which way to go at every node, exactly like binary search discarding half of an array:

```python
def bst_search(root, key):
    node = root
    while node and node.val != key:
        node = node.left if key < node.val else node.right
    return node


def bst_insert(root, key):
    """Insert key and return the root. Ignores duplicates."""
    if root is None:
        return TreeNode(key)
    if key < root.val:
        root.left = bst_insert(root.left, key)
    elif key > root.val:
        root.right = bst_insert(root.right, key)
    return root


tree = None
for key in [8, 4, 12, 2, 6, 14]:
    tree = bst_insert(tree, key)
assert inorder(tree) == [2, 4, 6, 8, 12, 14]
assert bst_search(tree, 6).val == 6 and bst_search(tree, 7) is None
```

Both walk one root-to-leaf path: $O(h)$ time. Deletion is also $O(h)$. Removing a leaf or a node with one child is simple. A node with two children is replaced by its inorder successor (the smallest key in its right subtree), which is then removed from where it was.

### Balance: why $O(h)$ is not automatically $O(\log n)$

Insert the keys in sorted order and the tree degenerates:

```python
chain = None
for key in [2, 4, 6, 8, 12]:
    chain = bst_insert(chain, key)
assert max_depth(chain) == 5                  # one node per level
```

<!--FIG:tree-skew-->
<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 222 242" width="222" role="img" aria-label="A binary search tree that has degenerated into a chain">
<defs><marker id="arrtree2" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
<g fill="none" stroke="currentColor" stroke-width="1.5">
<path d="M78.0 40.6 L96.5 63.4"/>
<path d="M115.1 86.9 L131.9 109.1"/>
<path d="M149.2 133.6 L162.8 154.4"/>
<path d="M177.0 180.8 L185.0 199.2"/>
<circle cx="68.5" cy="29.0" r="15"/>
<circle cx="106.0" cy="75.0" r="15"/>
<circle cx="141.0" cy="121.0" r="15"/>
<circle cx="171.0" cy="167.0" r="15"/>
<circle cx="191.0" cy="213.0" r="15"/>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle">
<text x="68.5" y="33.5">2</text>
<text x="106.0" y="79.5">4</text>
<text x="141.0" y="125.5">6</text>
<text x="171.0" y="171.6">8</text>
<text x="191.0" y="217.6">12</text>
</g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle" opacity="0.8">
</g>
</svg>
</div>
<figcaption>The same keys minus 14, inserted in sorted order. Every node has only a right child, the height is n - 1, and searching is as slow as a linked list.</figcaption>
</figure>
<!--/FIG-->

A plain BST is only fast when its shape happens to be bushy. **Self-balancing trees** (AVL trees, red-black trees) restore the shape after every update using local rearrangements called rotations, and guarantee $h = O(\log n)$, so search, insert and delete are all $O(\log n)$ in the worst case. Their details are beyond what you would write by hand, but you should know they exist and what they guarantee: C++'s `std::map` and Java's `TreeMap` are red-black trees, and databases use a wide, shallow relative called the B-tree (see [Database internals](../coursework/cs-6360-database-design)).

Python's standard library has no balanced tree. For "sorted data that changes" the usual substitutes are a [heap](./heaps) when you only need the smallest or largest, or a sorted list with `bisect`, where finding a position is $O(\log n)$ but inserting is $O(n)$ because elements shift.

| Operation | Sorted array | Hash table | Balanced BST |
|---|---|---|---|
| Search | $O(\log n)$ | $O(1)$ average | $O(\log n)$ |
| Insert, delete | $O(n)$ | $O(1)$ average | $O(\log n)$ |
| Min, max, next larger, range query | $O(\log n)$ or better | $O(n)$ | $O(\log n)$ |

The last row is why ordered trees exist. A hash table is faster for exact lookups but knows nothing about order.

### Using the order: kth smallest

Inorder visits keys in increasing order, so the kth node visited is the kth smallest. Stop as soon as you reach it:

```python
def kth_smallest(root, k):
    stack, node = [], root
    while node or stack:
        while node:
            stack.append(node)
            node = node.left
        node = stack.pop()
        k -= 1
        if k == 0:
            return node.val
        node = node.right
    raise IndexError("k is larger than the tree")


assert [kth_smallest(EXAMPLE, k) for k in (1, 3, 6)] == [2, 6, 14]
```

Time $O(h + k)$.

## Lowest common ancestor

The **lowest common ancestor (LCA)** of two nodes is the deepest node that has both as descendants, where a node counts as its own descendant.

**In a BST** the keys tell you where to look. Walk down from the root. If both targets are smaller, the LCA is on the left. If both are larger, it is on the right. Otherwise the two targets split here (or one of them is this node), and no deeper node can contain both, so this is the LCA.

```python
def lca_bst(root, p, q):
    """p and q are keys present in the BST."""
    node = root
    while True:
        if p < node.val and q < node.val:
            node = node.left
        elif p > node.val and q > node.val:
            node = node.right
        else:
            return node.val


assert lca_bst(EXAMPLE, 2, 6) == 4
assert lca_bst(EXAMPLE, 2, 14) == 8
assert lca_bst(EXAMPLE, 12, 14) == 12
```

**In a general binary tree** there is no ordering to use, so ask each subtree "do you contain one of the targets?". The function returns `None` if the subtree contains neither, and otherwise a node that is the LCA if both are inside or the one target that is inside.

```python
def lca(root, p, q):
    """p and q are values present in the tree. Returns the LCA's value."""
    def find(node):
        if node is None or node.val == p or node.val == q:
            return node
        left, right = find(node.left), find(node.right)
        if left and right:
            return node               # one target on each side: this node is the split point
        return left or right          # pass up whatever was found, if anything

    return find(root).val


assert lca(EXAMPLE, 2, 6) == 4 and lca(EXAMPLE, 6, 14) == 8 and lca(EXAMPLE, 4, 2) == 4
```

Why returning early at a target is safe: if the other target is below it, this node is the answer. If the other target is elsewhere, an ancestor will see results from two different sides and become the answer. These are [235](https://leetcode.com/problems/lowest-common-ancestor-of-a-binary-search-tree/) and [236](https://leetcode.com/problems/lowest-common-ancestor-of-a-binary-tree/) on LeetCode. $O(h)$ for the BST version, $O(n)$ for the general one.

## Rebuilding a tree from traversals

One traversal does not determine a tree, but **preorder plus inorder** does (for distinct values). Preorder's first element is the root. Find it in the inorder list: everything to its left is the left subtree and everything to its right is the right subtree. The sizes tell you how to split the rest of the preorder list. Recurse.

```python
def build_from_preorder_inorder(preorder_list, inorder_list):
    position = {value: i for i, value in enumerate(inorder_list)}    # O(1) root lookup
    next_root = 0

    def build(lo, hi):
        """Build the subtree whose inorder values are inorder_list[lo:hi]."""
        nonlocal next_root
        if lo >= hi:
            return None
        node = TreeNode(preorder_list[next_root])
        next_root += 1
        mid = position[node.val]
        node.left = build(lo, mid)            # left first: preorder lists the left subtree next
        node.right = build(mid + 1, hi)
        return node

    return build(0, len(inorder_list))


rebuilt = build_from_preorder_inorder([8, 4, 2, 6, 12, 14], [2, 4, 6, 8, 12, 14])
assert level_order(rebuilt) == level_order(EXAMPLE)
```

Time $O(n)$ with the dictionary. Without it, searching for each root costs $O(n)$ and the total is $O(n^2)$. This is [105. Construct Binary Tree from Preorder and Inorder Traversal](https://leetcode.com/problems/construct-binary-tree-from-preorder-and-inorder-traversal/).

A single traversal **is** enough if it records the missing children. Preorder with a marker for every `None` can be decoded unambiguously, which is how [297. Serialize and Deserialize Binary Tree](https://leetcode.com/problems/serialize-and-deserialize-binary-tree/) is usually solved:

```python
def serialize(root):
    out = []

    def walk(node):
        if node is None:
            out.append("#")
            return
        out.append(str(node.val))
        walk(node.left)
        walk(node.right)

    walk(root)
    return ",".join(out)


def deserialize(data):
    tokens = iter(data.split(","))

    def build():
        token = next(tokens)
        if token == "#":
            return None
        node = TreeNode(int(token))
        node.left = build()
        node.right = build()
        return node

    return build()


assert serialize(EXAMPLE) == "8,4,2,#,#,6,#,#,12,#,14,#,#"
assert level_order(deserialize(serialize(EXAMPLE))) == level_order(EXAMPLE)
```

## Common traps

- **Checking a BST only against direct children.** The invariant covers whole subtrees. Pass bounds down or check that the inorder sequence increases.
- **`if node.val:` or `if not left:` when 0 is a legal value.** Zero is falsy in Python. Test `is None` when you mean "missing" (see [Numbers, truthiness and equality](../python/numbers-and-truthiness)).
- **Mixing height conventions.** Decide whether an empty tree has height 0 or -1 and whether you count nodes or edges, then keep to it. Diameter in edges and depth in nodes are a frequent off-by-one pair.
- **Forgetting `nonlocal`** when a nested helper updates a running best (see [Backtracking](./backtracking)).
- **Recomputing subtree results.** Calling `height` inside a function that is itself called on every node is $O(n^2)$. Return the needed value from one traversal.
- **Recursion depth on skewed trees.** A chain of 10,000 nodes exceeds Python's default recursion limit. Use an explicit stack or queue.
- **Assuming a BST is balanced.** $O(\log n)$ holds only for balanced trees. State the cost as $O(h)$.
- **Reading `len(queue)` inside the loop condition** in level order. Capture the level size once before the inner loop.

## Explain it simply

A tree is a family tree drawn upside down: one ancestor at the top, each person linked to their children below. To answer almost any question about the whole family ("how many generations are there?"), you ask each child the same question about their own branch and combine the answers. That is all recursion on a tree is.

A binary search tree adds one house rule, like a well-organized library: at every shelf marker, everything to the left comes earlier in the alphabet and everything to the right comes later. To find a book you never scan. You look at one marker, go left or right, and repeat, throwing away half of what is left each time. The catch is that the library has to stay evenly arranged. If every new book is simply added at the far right end, you are back to walking past every book, which is why real systems use trees that tidy themselves after each insertion.

## Practice questions

1. Define depth and height. What are the smallest and largest possible heights of a binary tree with $n$ nodes?
2. Why does a tree with $n$ nodes have $n - 1$ edges?
3. Give the preorder, inorder and postorder of the tree with root 1, left child 2 and right child 3.
4. Why is the extra space of a recursive traversal $O(h)$ and not $O(n)$?
5. State the BST invariant precisely. Why is comparing each node only with its children not enough?
6. Prove in two sentences that inorder traversal of a BST is sorted.
7. Why can inserting sorted keys into a plain BST be a problem, and what fixes it?
8. In the diameter problem, why does the helper return a height while updating a different value?
9. Explain how the LCA is found in a BST without visiting the whole tree.
10. Why do preorder and inorder together determine a tree, while preorder alone does not?

::: details Answers
1. Depth: edges from the root to the node. Height: edges on the longest downward path to a leaf. Smallest height is about $\log_2 n$ (precisely $\lceil \log_2(n+1) \rceil - 1$), largest is $n - 1$.
2. Every node except the root has exactly one parent edge, and those are all the edges.
3. Preorder 1, 2, 3. Inorder 2, 1, 3. Postorder 2, 3, 1.
4. The call stack only holds the frames along the current root-to-node path, one per level.
5. For every node, all keys in its left subtree are smaller and all keys in its right subtree are larger. A deep node can satisfy its parent but violate a bound set by a higher ancestor, like a 3 inside the right subtree of a 5.
6. Inorder outputs the left subtree, the root, then the right subtree, and by induction each subtree comes out sorted. The invariant puts all left keys below the root and all right keys above it, so the concatenation is sorted.
7. Each key becomes the right child of the previous one, producing a chain of height $n - 1$ and $O(n)$ operations. Self-balancing trees such as AVL or red-black trees keep the height $O(\log n)$ with rotations.
8. A parent can only extend a straight downward path, so it needs the height. The longest path overall may bend at the current node, so that candidate (left height plus right height) is recorded on the side.
9. Starting at the root, go left if both keys are smaller, right if both are larger. The first node where they separate (or that equals one of them) is the LCA. That follows one path, $O(h)$.
10. Preorder gives the root first, and inorder then shows which values belong to the left and right subtrees. Preorder alone cannot tell where the left subtree ends: for example a root with only a left child and a root with only a right child have the same preorder.
:::

## Suggested problems

Traversal and recursion:

- [226. Invert Binary Tree](https://leetcode.com/problems/invert-binary-tree/)
- [104. Maximum Depth of Binary Tree](https://leetcode.com/problems/maximum-depth-of-binary-tree/)
- [100. Same Tree](https://leetcode.com/problems/same-tree/)
- [572. Subtree of Another Tree](https://leetcode.com/problems/subtree-of-another-tree/)
- [102. Binary Tree Level Order Traversal](https://leetcode.com/problems/binary-tree-level-order-traversal/)
- [199. Binary Tree Right Side View](https://leetcode.com/problems/binary-tree-right-side-view/)
- [543. Diameter of Binary Tree](https://leetcode.com/problems/diameter-of-binary-tree/)
- [110. Balanced Binary Tree](https://leetcode.com/problems/balanced-binary-tree/)
- [124. Binary Tree Maximum Path Sum](https://leetcode.com/problems/binary-tree-maximum-path-sum/)

Binary search trees and construction:

- [98. Validate Binary Search Tree](https://leetcode.com/problems/validate-binary-search-tree/)
- [230. Kth Smallest Element in a BST](https://leetcode.com/problems/kth-smallest-element-in-a-bst/)
- [235. Lowest Common Ancestor of a Binary Search Tree](https://leetcode.com/problems/lowest-common-ancestor-of-a-binary-search-tree/)
- [236. Lowest Common Ancestor of a Binary Tree](https://leetcode.com/problems/lowest-common-ancestor-of-a-binary-tree/)
- [105. Construct Binary Tree from Preorder and Inorder Traversal](https://leetcode.com/problems/construct-binary-tree-from-preorder-and-inorder-traversal/)
- [297. Serialize and Deserialize Binary Tree](https://leetcode.com/problems/serialize-and-deserialize-binary-tree/)

## Further reading

- [MIT OpenCourseWare 6.006, Introduction to Algorithms (Spring 2020)](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/). Lectures 6 and 7 cover binary trees, traversal order and AVL balancing.
- [Tech Interview Handbook: Tree](https://www.techinterviewhandbook.org/algorithms/tree/) by Yangshun Tay (MIT license).
- [Open Data Structures](https://opendatastructures.org/) by Pat Morin (CC BY). Free textbook with chapters on binary search trees, red-black trees and B-trees.
- [CP-Algorithms: Lowest Common Ancestor](https://cp-algorithms.com/graph/lca.html). Faster LCA methods for many queries on one tree.
