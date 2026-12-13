---
title: "Problems to know by heart"
description: "A curated list of 176 LeetCode problems grouped by pattern, each with its key idea and complexity, and a top-priority subset of 59."
---

# Problems to know by heart

A curated list of 176 LeetCode practice problems, organized by technique (hashing, two pointers, graphs, dynamic programming and more), with a short top-priority subset to learn first.

## Where this fits

The other chapters in this part teach techniques. This one is the practice list that goes with them: 176 problems, grouped by the pattern that solves them, each with a link, its difficulty, the one idea that unlocks it and the complexity of the standard solution. It draws on three well-known public lists, the Blind 75, the Grind 75 and the NeetCode 150, which overlap heavily. A few problems were added because other chapters of this book work through them in detail.

"By heart" does not mean memorizing code. It means that for each problem you can say, without looking, **which pattern it is, why that pattern applies, and what the key step is**. If you can do that, you can rebuild the code, and you can recognize the same idea when it turns up in a problem you have never seen. That is the real purpose of the list: a small number of ideas cover a very large number of problems.

The problem statements are not reproduced here. Follow each link to read the problem on LeetCode.

## How to use this list

1. **Learn the technique first.** Each section links to its chapter. Read that before attempting the problems.
2. **Start with the top-priority problems.** The 59 rows marked ★ cover every pattern at least once. Do those across all sections before filling in the rest.
3. **Attempt before reading the key idea.** Give a problem 20 to 30 minutes. The key idea column is a hint and a memory aid, not a solution. Cover it on the first attempt.
4. **Explain it afterward.** Say out loud why the approach is correct and what it costs. If you cannot, you have not finished the problem.
5. **Come back.** Redo a problem after a few days, then after a couple of weeks. A problem you can re-solve cold a month later is one you know. Re-solving from memory teaches more than rereading a solution.

In the tables, **E**, **M** and **H** are LeetCode's Easy, Medium and Hard ratings. Complexity is written as time / space for the standard solution, with $n$ the input size unless the row says otherwise. "(premium)" marks problems that need a LeetCode subscription. For those, the key idea is still worth knowing, and free equivalents are easy to find by searching for the title.

## Arrays and hashing

Chapters: [Arrays, strings and hashing](./arrays-and-hashing) and [Prefix sums](./prefix-sums). The recurring move is to trade memory for time: remember what you have seen in a dict or set so that a search becomes a lookup.

| Problem | Level | Key idea | Time / space |
|---|---|---|---|
| ★ [1. Two Sum](https://leetcode.com/problems/two-sum/) | E | Store each value's index in a dict; for each x look up target - x | $O(n)$ / $O(n)$ |
| [217. Contains Duplicate](https://leetcode.com/problems/contains-duplicate/) | E | A set sees a repeat the moment it arrives | $O(n)$ / $O(n)$ |
| [242. Valid Anagram](https://leetcode.com/problems/valid-anagram/) | E | Equal letter counts | $O(n)$ / $O(1)$ |
| ★ [49. Group Anagrams](https://leetcode.com/problems/group-anagrams/) | M | Group by a canonical key: the sorted word or a 26-count tuple | $O(n L \log L)$ / $O(nL)$ |
| ★ [347. Top K Frequent Elements](https://leetcode.com/problems/top-k-frequent-elements/) | M | Count, then a size-k heap or buckets indexed by frequency | $O(n \log k)$ / $O(n)$ |
| ★ [238. Product of Array Except Self](https://leetcode.com/problems/product-of-array-except-self/) | M | Answer at i = product of everything left times everything right, two passes | $O(n)$ / $O(1)$ extra |
| ★ [128. Longest Consecutive Sequence](https://leetcode.com/problems/longest-consecutive-sequence/) | M | Put all in a set; only start counting from x when x - 1 is absent | $O(n)$ / $O(n)$ |
| [36. Valid Sudoku](https://leetcode.com/problems/valid-sudoku/) | M | One set per row, column and box | $O(1)$ for a 9 by 9 board |
| [271. Encode and Decode Strings](https://leetcode.com/problems/encode-and-decode-strings/) (premium) | M | Length prefix plus a delimiter, so any character is safe | $O(n)$ / $O(n)$ |
| [169. Majority Element](https://leetcode.com/problems/majority-element/) | E | Boyer-Moore vote: a counter that the majority always wins | $O(n)$ / $O(1)$ |
| ★ [560. Subarray Sum Equals K](https://leetcode.com/problems/subarray-sum-equals-k/) | M | Prefix sums in a dict: count earlier prefixes equal to prefix - k | $O(n)$ / $O(n)$ |
| [75. Sort Colors](https://leetcode.com/problems/sort-colors/) | M | Dutch national flag: three pointers partition into three regions | $O(n)$ / $O(1)$ |

## Two pointers

Chapter: [Two pointers and sliding window](./two-pointers-and-sliding-window). Two indices that only move in one direction each replace a nested loop, usually on sorted data.

| Problem | Level | Key idea | Time / space |
|---|---|---|---|
| [125. Valid Palindrome](https://leetcode.com/problems/valid-palindrome/) | E | Pointers from both ends, skipping non-alphanumerics | $O(n)$ / $O(1)$ |
| [167. Two Sum II - Input Array Is Sorted](https://leetcode.com/problems/two-sum-ii-input-array-is-sorted/) | M | Sorted input: move the left pointer up or the right pointer down | $O(n)$ / $O(1)$ |
| ★ [15. 3Sum](https://leetcode.com/problems/3sum/) | M | Sort, fix one number, two-pointer the rest, skip duplicates | $O(n^2)$ / $O(1)$ |
| ★ [11. Container With Most Water](https://leetcode.com/problems/container-with-most-water/) | M | Start widest; move the shorter wall inward, since it limits the area | $O(n)$ / $O(1)$ |
| ★ [42. Trapping Rain Water](https://leetcode.com/problems/trapping-rain-water/) | H | Water above i = min(max left, max right) - height; two pointers track both maxima | $O(n)$ / $O(1)$ |
| [283. Move Zeroes](https://leetcode.com/problems/move-zeroes/) | E | A write pointer for the next non-zero position | $O(n)$ / $O(1)$ |

## Sliding window

Chapter: [Two pointers and sliding window](./two-pointers-and-sliding-window). Maintain a contiguous range and update its summary as each end moves, instead of recomputing it.

| Problem | Level | Key idea | Time / space |
|---|---|---|---|
| ★ [121. Best Time to Buy and Sell Stock](https://leetcode.com/problems/best-time-to-buy-and-sell-stock/) | E | Track the lowest price so far; best profit is price minus that | $O(n)$ / $O(1)$ |
| ★ [3. Longest Substring Without Repeating Characters](https://leetcode.com/problems/longest-substring-without-repeating-characters/) | M | Grow right; when a character repeats, move left past its last position | $O(n)$ / $O(k)$ |
| [424. Longest Repeating Character Replacement](https://leetcode.com/problems/longest-repeating-character-replacement/) | M | Window is valid while length - count of most common letter is at most k | $O(n)$ / $O(1)$ |
| [567. Permutation in String](https://leetcode.com/problems/permutation-in-string/) | M | Fixed-size window, compare letter counts | $O(n)$ / $O(1)$ |
| [438. Find All Anagrams in a String](https://leetcode.com/problems/find-all-anagrams-in-a-string/) | M | Same fixed window, record every matching start | $O(n)$ / $O(1)$ |
| ★ [76. Minimum Window Substring](https://leetcode.com/problems/minimum-window-substring/) | H | Grow until the window covers t, then shrink while it still does | $O(n + m)$ / $O(k)$ |
| [239. Sliding Window Maximum](https://leetcode.com/problems/sliding-window-maximum/) | H | Monotonic deque of indices with decreasing values; the front is the max | $O(n)$ / $O(k)$ |

## Stack

Chapter: [Stacks and queues](./stacks-and-queues). Use a stack when the most recent unfinished thing is the one that gets resolved next. A monotonic stack answers next-greater and next-smaller questions in one pass.

| Problem | Level | Key idea | Time / space |
|---|---|---|---|
| ★ [20. Valid Parentheses](https://leetcode.com/problems/valid-parentheses/) | E | Push openers; each closer must match the top | $O(n)$ / $O(n)$ |
| [155. Min Stack](https://leetcode.com/problems/min-stack/) | M | Store the running minimum alongside each pushed value | $O(1)$ per operation |
| [150. Evaluate Reverse Polish Notation](https://leetcode.com/problems/evaluate-reverse-polish-notation/) | M | Push numbers; an operator pops two and pushes the result | $O(n)$ / $O(n)$ |
| [232. Implement Queue using Stacks](https://leetcode.com/problems/implement-queue-using-stacks/) | E | Two stacks: pour the in-stack into the out-stack only when it is empty | $O(1)$ amortized |
| ★ [739. Daily Temperatures](https://leetcode.com/problems/daily-temperatures/) | M | Monotonic stack of indices still waiting for a warmer day | $O(n)$ / $O(n)$ |
| [853. Car Fleet](https://leetcode.com/problems/car-fleet/) | M | Sort by position; a car joins the fleet ahead if it arrives no later | $O(n \log n)$ / $O(n)$ |
| [84. Largest Rectangle in Histogram](https://leetcode.com/problems/largest-rectangle-in-histogram/) | H | Increasing stack; popping a bar fixes its widest rectangle | $O(n)$ / $O(n)$ |
| [224. Basic Calculator](https://leetcode.com/problems/basic-calculator/) | H | Stack saves the result and sign at each open bracket | $O(n)$ / $O(n)$ |

## Binary search

Chapter: [Binary search](./binary-search). It applies whenever a yes-or-no question about the answer flips exactly once, including searching over the answer itself.

| Problem | Level | Key idea | Time / space |
|---|---|---|---|
| ★ [704. Binary Search](https://leetcode.com/problems/binary-search/) | E | Halve a sorted range while keeping the invariant on lo and hi | $O(\log n)$ / $O(1)$ |
| [278. First Bad Version](https://leetcode.com/problems/first-bad-version/) | E | Leftmost true in a false...true sequence | $O(\log n)$ / $O(1)$ |
| [74. Search a 2D Matrix](https://leetcode.com/problems/search-a-2d-matrix/) | M | Treat the matrix as one sorted array of length m times n | $O(\log (mn))$ / $O(1)$ |
| ★ [875. Koko Eating Bananas](https://leetcode.com/problems/koko-eating-bananas/) | M | Binary search on the answer: is speed k fast enough? is monotonic | $O(n \log m)$ / $O(1)$ |
| [153. Find Minimum in Rotated Sorted Array](https://leetcode.com/problems/find-minimum-in-rotated-sorted-array/) | M | Compare mid with the right end to find which half holds the drop | $O(\log n)$ / $O(1)$ |
| ★ [33. Search in Rotated Sorted Array](https://leetcode.com/problems/search-in-rotated-sorted-array/) | M | One half is always sorted; check whether the target lies inside it | $O(\log n)$ / $O(1)$ |
| [981. Time Based Key-Value Store](https://leetcode.com/problems/time-based-key-value-store/) | M | Per key, timestamps are increasing: bisect for the last one at most t | $O(\log n)$ per get |
| [4. Median of Two Sorted Arrays](https://leetcode.com/problems/median-of-two-sorted-arrays/) | H | Binary search the partition of the shorter array | $O(\log \min(m, n))$ / $O(1)$ |

## Linked list

Chapter: [Linked lists](./linked-lists). Pointer rewiring with a dummy head, plus fast and slow pointers.

| Problem | Level | Key idea | Time / space |
|---|---|---|---|
| ★ [206. Reverse Linked List](https://leetcode.com/problems/reverse-linked-list/) | E | Walk with prev and cur, flipping one pointer at a time | $O(n)$ / $O(1)$ |
| ★ [21. Merge Two Sorted Lists](https://leetcode.com/problems/merge-two-sorted-lists/) | E | Dummy head; always attach the smaller front node | $O(n + m)$ / $O(1)$ |
| ★ [141. Linked List Cycle](https://leetcode.com/problems/linked-list-cycle/) | E | Fast and slow pointers meet exactly when there is a cycle | $O(n)$ / $O(1)$ |
| [876. Middle of the Linked List](https://leetcode.com/problems/middle-of-the-linked-list/) | E | Fast moves two steps, slow one: slow ends in the middle | $O(n)$ / $O(1)$ |
| [19. Remove Nth Node From End of List](https://leetcode.com/problems/remove-nth-node-from-end-of-list/) | M | Two pointers n apart, with a dummy head for the edge case | $O(n)$ / $O(1)$ |
| [143. Reorder List](https://leetcode.com/problems/reorder-list/) | M | Find the middle, reverse the second half, interleave | $O(n)$ / $O(1)$ |
| [2. Add Two Numbers](https://leetcode.com/problems/add-two-numbers/) | M | Digit by digit with a carry and a dummy head | $O(n)$ / $O(1)$ |
| [138. Copy List with Random Pointer](https://leetcode.com/problems/copy-list-with-random-pointer/) | M | Dict from each original node to its copy, then wire the pointers | $O(n)$ / $O(n)$ |
| ★ [146. LRU Cache](https://leetcode.com/problems/lru-cache/) | M | Hash map plus doubly linked list (or an ordered dict) | $O(1)$ per operation |
| [287. Find the Duplicate Number](https://leetcode.com/problems/find-the-duplicate-number/) | M | Treat values as next pointers and find the cycle entrance | $O(n)$ / $O(1)$ |
| ★ [23. Merge k Sorted Lists](https://leetcode.com/problems/merge-k-sorted-lists/) | H | Min-heap holding the front node of each list | $O(N \log k)$ / $O(k)$ |
| [25. Reverse Nodes in k-Group](https://leetcode.com/problems/reverse-nodes-in-k-group/) | H | Check k nodes exist, reverse the group, reconnect both ends | $O(n)$ / $O(1)$ |

## Trees

Chapter: [Trees and binary search trees](./trees). Solve for the subtrees, then combine at the node. Decide what each call returns and what it records on the side.

| Problem | Level | Key idea | Time / space |
|---|---|---|---|
| ★ [226. Invert Binary Tree](https://leetcode.com/problems/invert-binary-tree/) | E | Swap the children, recurse | $O(n)$ / $O(h)$ |
| ★ [104. Maximum Depth of Binary Tree](https://leetcode.com/problems/maximum-depth-of-binary-tree/) | E | 1 + max of the two subtree depths | $O(n)$ / $O(h)$ |
| [543. Diameter of Binary Tree](https://leetcode.com/problems/diameter-of-binary-tree/) | E | Return height, record left + right at every node | $O(n)$ / $O(h)$ |
| [110. Balanced Binary Tree](https://leetcode.com/problems/balanced-binary-tree/) | E | Return height, or a sentinel as soon as a subtree is unbalanced | $O(n)$ / $O(h)$ |
| [100. Same Tree](https://leetcode.com/problems/same-tree/) | E | Compare roots, then both pairs of subtrees | $O(n)$ / $O(h)$ |
| [572. Subtree of Another Tree](https://leetcode.com/problems/subtree-of-another-tree/) | E | Run same-tree at every node | $O(nm)$ / $O(h)$ |
| ★ [102. Binary Tree Level Order Traversal](https://leetcode.com/problems/binary-tree-level-order-traversal/) | M | BFS, processing one whole queue-length per level | $O(n)$ / $O(n)$ |
| [199. Binary Tree Right Side View](https://leetcode.com/problems/binary-tree-right-side-view/) | M | Level order, keep the last node of each level | $O(n)$ / $O(n)$ |
| [1448. Count Good Nodes in Binary Tree](https://leetcode.com/problems/count-good-nodes-in-binary-tree/) | M | Carry the maximum seen on the path down | $O(n)$ / $O(h)$ |
| ★ [98. Validate Binary Search Tree](https://leetcode.com/problems/validate-binary-search-tree/) | M | Pass a low and high bound down; every node must sit strictly between | $O(n)$ / $O(h)$ |
| [230. Kth Smallest Element in a BST](https://leetcode.com/problems/kth-smallest-element-in-a-bst/) | M | Inorder is sorted: stop at the kth node | $O(h + k)$ / $O(h)$ |
| ★ [235. Lowest Common Ancestor of a Binary Search Tree](https://leetcode.com/problems/lowest-common-ancestor-of-a-binary-search-tree/) | M | Walk down until the two keys split to different sides | $O(h)$ / $O(1)$ |
| ★ [236. Lowest Common Ancestor of a Binary Tree](https://leetcode.com/problems/lowest-common-ancestor-of-a-binary-tree/) | M | Postorder: a node with a target found on each side is the answer | $O(n)$ / $O(h)$ |
| [105. Construct Binary Tree from Preorder and Inorder Traversal](https://leetcode.com/problems/construct-binary-tree-from-preorder-and-inorder-traversal/) | M | Preorder gives the root, inorder splits left from right | $O(n)$ / $O(n)$ |
| [124. Binary Tree Maximum Path Sum](https://leetcode.com/problems/binary-tree-maximum-path-sum/) | H | Return the best one-sided gain, record the best bent path | $O(n)$ / $O(h)$ |
| [297. Serialize and Deserialize Binary Tree](https://leetcode.com/problems/serialize-and-deserialize-binary-tree/) | H | Preorder with a marker for every missing child | $O(n)$ / $O(n)$ |

## Tries

Chapter: [Tries](./tries). Shared prefixes are stored once, so prefix questions cost only the length of the prefix.

| Problem | Level | Key idea | Time / space |
|---|---|---|---|
| ★ [208. Implement Trie (Prefix Tree)](https://leetcode.com/problems/implement-trie-prefix-tree/) | M | A dict of children and an end-of-word flag per node | $O(L)$ per operation |
| [211. Design Add and Search Words Data Structure](https://leetcode.com/problems/design-add-and-search-words-data-structure/) | M | A dot tries every child: DFS over the trie | $O(L)$, more with dots |
| [212. Word Search II](https://leetcode.com/problems/word-search-ii/) | H | One grid DFS guided by a trie of all the words; prune found words | $O(mn \cdot 4 \cdot 3^{L-1})$ |

## Heaps

Chapter: [Heaps and top-k](./heaps). Reach for a heap when you repeatedly need the smallest or largest of a changing collection.

| Problem | Level | Key idea | Time / space |
|---|---|---|---|
| [703. Kth Largest Element in a Stream](https://leetcode.com/problems/kth-largest-element-in-a-stream/) | E | Min-heap of size k: its root is the kth largest | $O(\log k)$ per add |
| [1046. Last Stone Weight](https://leetcode.com/problems/last-stone-weight/) | E | Max-heap by negating | $O(n \log n)$ / $O(n)$ |
| [973. K Closest Points to Origin](https://leetcode.com/problems/k-closest-points-to-origin/) | M | Size-k max-heap on distance, or quickselect | $O(n \log k)$ / $O(k)$ |
| ★ [215. Kth Largest Element in an Array](https://leetcode.com/problems/kth-largest-element-in-an-array/) | M | Size-k min-heap, or quickselect for average linear time | $O(n \log k)$ / $O(k)$ |
| [621. Task Scheduler](https://leetcode.com/problems/task-scheduler/) | M | The most frequent task fixes the frame: (max - 1)(n + 1) + ties | $O(n)$ / $O(1)$ |
| [355. Design Twitter](https://leetcode.com/problems/design-twitter/) | M | Merge the k most recent tweet lists with a heap | $O(k \log k)$ per feed |
| ★ [295. Find Median from Data Stream](https://leetcode.com/problems/find-median-from-data-stream/) | H | Max-heap for the lower half, min-heap for the upper half | $O(\log n)$ add, $O(1)$ median |

## Backtracking

Chapters: [Backtracking](./backtracking), [Branch and bound and pruning](./branch-and-bound) and [NP-hard problem families](./np-hard). Choose, explore, undo over a tree of decisions. Problem 1239 is worked from brute force to a pruned bitmask search in the branch and bound chapter.

| Problem | Level | Key idea | Time / space |
|---|---|---|---|
| ★ [78. Subsets](https://leetcode.com/problems/subsets/) | M | Take or skip each item, or loop over which item to add next | $O(n \cdot 2^n)$ / $O(n)$ |
| ★ [90. Subsets II](https://leetcode.com/problems/subsets-ii/) | M | Sort, then skip an equal value at the same tree level | $O(n \cdot 2^n)$ / $O(n)$ |
| ★ [46. Permutations](https://leetcode.com/problems/permutations/) | M | Choose any unused item for the next position | $O(n \cdot n!)$ / $O(n)$ |
| ★ [39. Combination Sum](https://leetcode.com/problems/combination-sum/) | M | Loop from the current index (reuse allowed); stop when the sum passes the target | exponential / $O(\text{target})$ |
| [40. Combination Sum II](https://leetcode.com/problems/combination-sum-ii/) | M | Sort, each index once, skip duplicates at the same level | $O(2^n)$ / $O(n)$ |
| [17. Letter Combinations of a Phone Number](https://leetcode.com/problems/letter-combinations-of-a-phone-number/) | M | One level per digit, one branch per letter | $O(n \cdot 4^n)$ / $O(n)$ |
| [22. Generate Parentheses](https://leetcode.com/problems/generate-parentheses/) | M | Add ( while any remain; add ) only while it would not outnumber ( | $O(4^n / \sqrt{n})$ / $O(n)$ |
| ★ [79. Word Search](https://leetcode.com/problems/word-search/) | M | DFS from each cell; mark the cell, recurse, unmark it | $O(mn \cdot 3^L)$ / $O(L)$ |
| [131. Palindrome Partitioning](https://leetcode.com/problems/palindrome-partitioning/) | M | Try every palindromic prefix, recurse on the rest | $O(n \cdot 2^n)$ / $O(n)$ |
| [51. N-Queens](https://leetcode.com/problems/n-queens/) | H | One queen per row; sets for used columns and both diagonals | $O(n!)$ / $O(n)$ |
| ★ [1239. Maximum Length of a Concatenated String with Unique Characters](https://leetcode.com/problems/maximum-length-of-a-concatenated-string-with-unique-characters/) | M | Letter bitmasks; pick the next compatible word; prune with a suffix-OR ceiling | $O(2^n)$ worst / $O(n)$ |

## Graphs

Chapters: [Graphs: BFS, DFS and grids](./graph-traversal) and [Graphs: shortest paths, ordering and connectivity](./graph-algorithms). First decide what the vertices and edges are, then which of BFS, DFS, topological sort, union-find or Dijkstra fits the question.

| Problem | Level | Key idea | Time / space |
|---|---|---|---|
| ★ [200. Number of Islands](https://leetcode.com/problems/number-of-islands/) | M | Flood fill from every unvisited land cell and count the starts | $O(mn)$ / $O(mn)$ |
| [733. Flood Fill](https://leetcode.com/problems/flood-fill/) | E | DFS or BFS from the start cell over same-colored neighbors | $O(mn)$ / $O(mn)$ |
| [695. Max Area of Island](https://leetcode.com/problems/max-area-of-island/) | M | Flood fill that returns the size | $O(mn)$ / $O(mn)$ |
| ★ [133. Clone Graph](https://leetcode.com/problems/clone-graph/) | M | Dict from original node to clone while traversing | $O(V + E)$ / $O(V)$ |
| ★ [994. Rotting Oranges](https://leetcode.com/problems/rotting-oranges/) | M | Multi-source BFS from all rotten oranges at once | $O(mn)$ / $O(mn)$ |
| [542. 01 Matrix](https://leetcode.com/problems/01-matrix/) | M | Multi-source BFS from every zero | $O(mn)$ / $O(mn)$ |
| [417. Pacific Atlantic Water Flow](https://leetcode.com/problems/pacific-atlantic-water-flow/) | M | Search inward from each ocean's border; intersect the two reachable sets | $O(mn)$ / $O(mn)$ |
| [130. Surrounded Regions](https://leetcode.com/problems/surrounded-regions/) | M | Mark regions connected to the border; flip everything else | $O(mn)$ / $O(mn)$ |
| [286. Walls and Gates](https://leetcode.com/problems/walls-and-gates/) (premium) | M | Multi-source BFS from all gates | $O(mn)$ / $O(mn)$ |
| ★ [207. Course Schedule](https://leetcode.com/problems/course-schedule/) | M | Topological sort; a cycle means it cannot be finished | $O(V + E)$ / $O(V + E)$ |
| [210. Course Schedule II](https://leetcode.com/problems/course-schedule-ii/) | M | Kahn's algorithm, output the order | $O(V + E)$ / $O(V + E)$ |
| [684. Redundant Connection](https://leetcode.com/problems/redundant-connection/) | M | Union-find: the first edge whose ends are already connected | $O(n \, \alpha(n))$ / $O(n)$ |
| [323. Number of Connected Components in an Undirected Graph](https://leetcode.com/problems/number-of-connected-components-in-an-undirected-graph/) (premium) | M | Union-find or a traversal from each unvisited vertex | $O(V + E)$ / $O(V)$ |
| [261. Graph Valid Tree](https://leetcode.com/problems/graph-valid-tree/) (premium) | M | A tree has exactly n - 1 edges and is connected | $O(V + E)$ / $O(V)$ |
| [721. Accounts Merge](https://leetcode.com/problems/accounts-merge/) | M | Union accounts that share an email, then group | $O(n \log n)$ / $O(n)$ |
| [127. Word Ladder](https://leetcode.com/problems/word-ladder/) | H | BFS over words; neighbors through wildcard patterns | $O(n L^2)$ / $O(n L^2)$ |
| ★ [743. Network Delay Time](https://leetcode.com/problems/network-delay-time/) | M | Dijkstra from the source; the answer is the largest distance | $O(E \log V)$ / $O(V + E)$ |
| [787. Cheapest Flights Within K Stops](https://leetcode.com/problems/cheapest-flights-within-k-stops/) | M | Bellman-Ford limited to k + 1 rounds | $O(k E)$ / $O(V)$ |
| [1584. Min Cost to Connect All Points](https://leetcode.com/problems/min-cost-to-connect-all-points/) | M | Minimum spanning tree with Prim or Kruskal | $O(n^2 \log n)$ / $O(n^2)$ |
| [778. Swim in Rising Water](https://leetcode.com/problems/swim-in-rising-water/) | H | Dijkstra where a path costs its highest cell | $O(n^2 \log n)$ / $O(n^2)$ |
| [269. Alien Dictionary](https://leetcode.com/problems/alien-dictionary/) (premium) | H | Adjacent words give letter-order edges; topological sort | $O(\text{total letters})$ |
| [332. Reconstruct Itinerary](https://leetcode.com/problems/reconstruct-itinerary/) | H | Hierholzer: DFS that uses up edges, appending in postorder | $O(E \log E)$ / $O(E)$ |

## Dynamic programming: one dimension

Chapter: [Dynamic programming](./dynamic-programming). Define the state in one sentence, then ask what the last decision was.

| Problem | Level | Key idea | Time / space |
|---|---|---|---|
| ★ [70. Climbing Stairs](https://leetcode.com/problems/climbing-stairs/) | E | ways(n) = ways(n - 1) + ways(n - 2) | $O(n)$ / $O(1)$ |
| [746. Min Cost Climbing Stairs](https://leetcode.com/problems/min-cost-climbing-stairs/) | E | Cost to reach a step = its cost + the cheaper of the two before | $O(n)$ / $O(1)$ |
| ★ [198. House Robber](https://leetcode.com/problems/house-robber/) | M | At each house: skip it, or take it plus the best from two back | $O(n)$ / $O(1)$ |
| [213. House Robber II](https://leetcode.com/problems/house-robber-ii/) | M | Run House Robber twice: without the first, without the last | $O(n)$ / $O(1)$ |
| [5. Longest Palindromic Substring](https://leetcode.com/problems/longest-palindromic-substring/) | M | Expand around each of the 2n - 1 centers (the $O(n)$ alternative, Manacher, is in [String algorithms](./string-algorithms#palindromes)) | $O(n^2)$ / $O(1)$ |
| [647. Palindromic Substrings](https://leetcode.com/problems/palindromic-substrings/) | M | Expand around centers, counting (Manacher does it in $O(n)$: [String algorithms](./string-algorithms#palindromes)) | $O(n^2)$ / $O(1)$ |
| [91. Decode Ways](https://leetcode.com/problems/decode-ways/) | M | ways(i) uses one digit, or two digits if they form 10 to 26 | $O(n)$ / $O(1)$ |
| ★ [322. Coin Change](https://leetcode.com/problems/coin-change/) | M | fewest(a) = 1 + min over coins of fewest(a - coin) | $O(\text{amount} \cdot \text{coins})$ / $O(\text{amount})$ |
| [152. Maximum Product Subarray](https://leetcode.com/problems/maximum-product-subarray/) | M | Track both the max and the min product ending here | $O(n)$ / $O(1)$ |
| ★ [139. Word Break](https://leetcode.com/problems/word-break/) | M | A prefix is breakable if a shorter breakable prefix plus a word reaches it | $O(n^2)$ to $O(n^3)$ / $O(n)$ |
| ★ [300. Longest Increasing Subsequence](https://leetcode.com/problems/longest-increasing-subsequence/) | M | LIS ending at i, or patience sorting with binary search | $O(n \log n)$ / $O(n)$ |
| ★ [416. Partition Equal Subset Sum](https://leetcode.com/problems/partition-equal-subset-sum/) | M | 0/1 knapsack on half the total, iterating sums downward | $O(n \cdot \text{sum})$ / $O(\text{sum})$ |
| ★ [53. Maximum Subarray](https://leetcode.com/problems/maximum-subarray/) | M | Kadane: extend the running sum or restart at this element | $O(n)$ / $O(1)$ |

## Dynamic programming: two dimensions

Chapter: [Dynamic programming](./dynamic-programming). The state is usually a pair of prefixes, an item index with a budget, or a range.

| Problem | Level | Key idea | Time / space |
|---|---|---|---|
| ★ [62. Unique Paths](https://leetcode.com/problems/unique-paths/) | M | paths(r, c) = paths from above + paths from the left | $O(mn)$ / $O(n)$ |
| ★ [1143. Longest Common Subsequence](https://leetcode.com/problems/longest-common-subsequence/) | M | Match the last characters, or drop one from either string | $O(mn)$ / $O(mn)$ |
| ★ [72. Edit Distance](https://leetcode.com/problems/edit-distance/) | M | Insert, delete or replace on prefixes of both strings | $O(mn)$ / $O(mn)$ |
| [518. Coin Change II](https://leetcode.com/problems/coin-change-ii/) | M | Unbounded knapsack with coins in the outer loop | $O(\text{amount} \cdot \text{coins})$ / $O(\text{amount})$ |
| [494. Target Sum](https://leetcode.com/problems/target-sum/) | M | Count subsets with sum (total + target) / 2 | $O(n \cdot \text{sum})$ / $O(\text{sum})$ |
| [309. Best Time to Buy and Sell Stock with Cooldown](https://leetcode.com/problems/best-time-to-buy-and-sell-stock-with-cooldown/) | M | States: holding, just sold, resting | $O(n)$ / $O(1)$ |
| [97. Interleaving String](https://leetcode.com/problems/interleaving-string/) | M | dp over (i, j): prefixes of the two strings forming the first i + j characters | $O(mn)$ / $O(n)$ |
| [329. Longest Increasing Path in a Matrix](https://leetcode.com/problems/longest-increasing-path-in-a-matrix/) | H | DFS with memo; strictly increasing values mean no cycles | $O(mn)$ / $O(mn)$ |
| [115. Distinct Subsequences](https://leetcode.com/problems/distinct-subsequences/) | H | Match the characters and advance both, or skip one in s | $O(mn)$ / $O(n)$ |
| [312. Burst Balloons](https://leetcode.com/problems/burst-balloons/) | H | Interval DP: choose the last balloon to burst in each range | $O(n^3)$ / $O(n^2)$ |
| [10. Regular Expression Matching](https://leetcode.com/problems/regular-expression-matching/) | H | dp over (i, j); a star means zero uses or one more use | $O(mn)$ / $O(mn)$ |
| [1235. Maximum Profit in Job Scheduling](https://leetcode.com/problems/maximum-profit-in-job-scheduling/) | H | Sort by end; take the job plus the best that ends before it starts (bisect) | $O(n \log n)$ / $O(n)$ |

## Greedy

Chapter: [Greedy algorithms and intervals](./greedy-and-intervals). One locally best choice per step, which needs an argument for why it is safe.

| Problem | Level | Key idea | Time / space |
|---|---|---|---|
| ★ [55. Jump Game](https://leetcode.com/problems/jump-game/) | M | Track the farthest reachable index | $O(n)$ / $O(1)$ |
| [45. Jump Game II](https://leetcode.com/problems/jump-game-ii/) | M | BFS by levels: the farthest reach of the current jump | $O(n)$ / $O(1)$ |
| [134. Gas Station](https://leetcode.com/problems/gas-station/) | M | If the tank goes negative, restart just after that station | $O(n)$ / $O(1)$ |
| [846. Hand of Straights](https://leetcode.com/problems/hand-of-straights/) | M | Always start a group from the smallest remaining card | $O(n \log n)$ / $O(n)$ |
| [763. Partition Labels](https://leetcode.com/problems/partition-labels/) | M | Extend the current part to the last occurrence of every letter in it | $O(n)$ / $O(1)$ |
| [678. Valid Parenthesis String](https://leetcode.com/problems/valid-parenthesis-string/) | M | Track the lowest and highest possible count of open brackets | $O(n)$ / $O(1)$ |
| [1899. Merge Triplets to Form Target Triplet](https://leetcode.com/problems/merge-triplets-to-form-target-triplet/) | M | Discard triplets that exceed the target anywhere; merge the rest | $O(n)$ / $O(1)$ |

## Intervals

Chapter: [Greedy algorithms and intervals](./greedy-and-intervals). Sort first (by start to merge, by end to select), then sweep once.

| Problem | Level | Key idea | Time / space |
|---|---|---|---|
| ★ [56. Merge Intervals](https://leetcode.com/problems/merge-intervals/) | M | Sort by start; extend the last interval or begin a new one | $O(n \log n)$ / $O(n)$ |
| [57. Insert Interval](https://leetcode.com/problems/insert-interval/) | M | Copy those before, merge those overlapping, copy those after | $O(n)$ / $O(n)$ |
| ★ [435. Non-overlapping Intervals](https://leetcode.com/problems/non-overlapping-intervals/) | M | Keep the most: sort by end, take every compatible interval | $O(n \log n)$ / $O(1)$ |
| [252. Meeting Rooms](https://leetcode.com/problems/meeting-rooms/) (premium) | E | Sort by start; each must begin after the previous ends | $O(n \log n)$ / $O(1)$ |
| ★ [253. Meeting Rooms II](https://leetcode.com/problems/meeting-rooms-ii/) (premium) | M | Min-heap of end times, or a sweep over start and end events | $O(n \log n)$ / $O(n)$ |
| [1851. Minimum Interval to Include Each Query](https://leetcode.com/problems/minimum-interval-to-include-each-query/) | H | Sort both; a heap of (size, end) for the intervals covering each query | $O((n + q) \log n)$ / $O(n)$ |

## Bit manipulation

Chapter: [Bit manipulation and bitmasks](./bit-manipulation). A handful of identities: XOR cancels pairs, and subtracting 1 flips the lowest set bit.

| Problem | Level | Key idea | Time / space |
|---|---|---|---|
| ★ [191. Number of 1 Bits](https://leetcode.com/problems/number-of-1-bits/) | E | x &amp; (x - 1) clears the lowest set bit; count the steps | $O(\text{set bits})$ / $O(1)$ |
| ★ [136. Single Number](https://leetcode.com/problems/single-number/) | E | XOR everything: pairs cancel | $O(n)$ / $O(1)$ |
| [338. Counting Bits](https://leetcode.com/problems/counting-bits/) | E | bits(i) = bits(i &gt;&gt; 1) + (i &amp; 1) | $O(n)$ / $O(n)$ |
| [190. Reverse Bits](https://leetcode.com/problems/reverse-bits/) | E | Shift the result left and take the input's low bit, 32 times | $O(1)$ |
| [268. Missing Number](https://leetcode.com/problems/missing-number/) | E | XOR of all indices and values, or the sum formula | $O(n)$ / $O(1)$ |
| [371. Sum of Two Integers](https://leetcode.com/problems/sum-of-two-integers/) | M | XOR adds without carry, AND shifted left is the carry; mask to 32 bits | $O(1)$ |
| [7. Reverse Integer](https://leetcode.com/problems/reverse-integer/) | M | Pop and push digits, checking for overflow before each push | $O(\log x)$ / $O(1)$ |

## Math and matrices

Chapter: [Arrays, strings and hashing](./arrays-and-hashing). Careful index work on grids and digit arithmetic. These reward drawing a small example first.

| Problem | Level | Key idea | Time / space |
|---|---|---|---|
| [48. Rotate Image](https://leetcode.com/problems/rotate-image/) | M | Transpose, then reverse each row | $O(n^2)$ / $O(1)$ |
| ★ [54. Spiral Matrix](https://leetcode.com/problems/spiral-matrix/) | M | Peel layers with four shrinking boundaries | $O(mn)$ / $O(1)$ |
| [73. Set Matrix Zeroes](https://leetcode.com/problems/set-matrix-zeroes/) | M | Use the first row and column as the markers | $O(mn)$ / $O(1)$ |
| [202. Happy Number](https://leetcode.com/problems/happy-number/) | E | Cycle detection on the digit-square sequence | $O(\log n)$ / $O(1)$ |
| [66. Plus One](https://leetcode.com/problems/plus-one/) | E | Add from the right, carrying while digits are 9 | $O(n)$ / $O(1)$ |
| [50. Pow(x, n)](https://leetcode.com/problems/powx-n/) | M | Square the base and halve the exponent | $O(\log n)$ / $O(1)$ |
| [43. Multiply Strings](https://leetcode.com/problems/multiply-strings/) | M | Digit i times digit j lands in position i + j | $O(mn)$ / $O(m + n)$ |

## Matrix

More grid index work, beyond the three matrix problems in the table above (48, 54 and 73). The rotation and spiral techniques are worked through in [Geometry and matrix tools](#geometry-and-matrix-tools) below.

| Problem | Level | Key idea | Time / space |
|---|---|---|---|
| [240. Search a 2D Matrix II](https://leetcode.com/problems/search-a-2d-matrix-ii/) | M | Start at the top-right corner: step left if the value is too big, down if too small | $O(m + n)$ / $O(1)$ |
| [289. Game of Life](https://leetcode.com/problems/game-of-life/) | M | Keep the old state in bit 0 and write the new state into bit 1 of the same cell, then shift | $O(mn)$ / $O(1)$ |
| [59. Spiral Matrix II](https://leetcode.com/problems/spiral-matrix-ii/) | M | The four shrinking boundaries of 54, writing 1, 2, 3, ... instead of reading | $O(n^2)$ / $O(1)$ extra |

## Geometry and math

Points, rectangles and integer arithmetic. No chapter of this book is devoted to geometry, so the few tools these problems need are taught in [Geometry and matrix tools](#geometry-and-matrix-tools) below. The shared lesson is to stay in integers: compare cross products and squared distances instead of dividing or taking square roots.

| Problem | Level | Key idea | Time / space |
|---|---|---|---|
| [149. Max Points on a Line](https://leetcode.com/problems/max-points-on-a-line/) | H | For each anchor point, count the others by slope, stored as a gcd-reduced (dy, dx) pair | $O(n^2 \log C)$ / $O(n)$, coordinates up to $C$ |
| [223. Rectangle Area](https://leetcode.com/problems/rectangle-area/) | M | Both areas minus the overlap; overlap width is max(0, smaller right edge - larger left edge), same for height | $O(1)$ |
| [836. Rectangle Overlap](https://leetcode.com/problems/rectangle-overlap/) | E | Two rectangles overlap exactly when their x-intervals overlap and their y-intervals overlap | $O(1)$ |
| [593. Valid Square](https://leetcode.com/problems/valid-square/) | M | Six squared pairwise distances: four equal non-zero sides and two equal diagonals | $O(1)$ |
| [939. Minimum Area Rectangle](https://leetcode.com/problems/minimum-area-rectangle/) | M | Points in a set; treat each pair as a diagonal and look up the other two corners | $O(n^2)$ / $O(n)$ |
| [963. Minimum Area Rectangle II](https://leetcode.com/problems/minimum-area-rectangle-ii/) | M | Group point pairs by (midpoint, squared length): two pairs in one group are the diagonals of a rectangle | $O(n^2)$ pairs plus work inside groups / $O(n^2)$ |
| [587. Erect the Fence](https://leetcode.com/problems/erect-the-fence/) | H | Convex hull by monotone chain, popping only on a strict right turn so collinear boundary points stay | $O(n \log n)$ / $O(n)$ |
| [69. Sqrt(x)](https://leetcode.com/problems/sqrtx/) | E | Binary search for the largest r with r * r at most x | $O(\log x)$ / $O(1)$ |
| [204. Count Primes](https://leetcode.com/problems/count-primes/) | M | Sieve of Eratosthenes: for each prime p, cross off multiples starting at p * p | $O(n \log \log n)$ / $O(n)$ |

## Geometry and matrix tools

The two sections above lean on a handful of small tools that the other chapters do not cover. Each is a few lines long, and all of them work in exact integer arithmetic.

### The cross product as an orientation test

Almost every geometry problem here reduces to one question: walking from point $o$ to point $a$ and then on to point $b$, do you turn left, turn right, or go straight? The answer is the sign of one number, the **cross product** of the vectors $a - o$ and $b - o$:

$$
\operatorname{cross}(o, a, b) = (a_x - o_x)(b_y - o_y) - (a_y - o_y)(b_x - o_x)
$$

It is positive for a left (counterclockwise) turn, negative for a right turn, and zero when the three points are collinear. Its absolute value is twice the area of the triangle $o, a, b$, which is why it vanishes exactly when the triangle is flat. A small check: from $(0,0)$ to $(1,0)$ to $(1,1)$ gives $1 \cdot 1 - 0 \cdot 1 = 1$, a left turn.

With integer coordinates the result is an exact integer. That is the point. The tempting alternative, comparing slopes computed as `dy / dx`, breaks twice: vertical lines divide by zero, and two slopes that are mathematically equal can differ in their last floating-point bit. "Are these three points collinear?" should be `cross(o, a, b) == 0`, with no division.

When a slope is needed as a dictionary key (149 counts points by slope from an anchor), store it as a fraction in lowest terms: divide `dy` and `dx` by their greatest common divisor and fix the sign so that each direction has one representation.

```python
from math import gcd
import random


def cross(o, a, b):
    """> 0: o->a->b turns left. < 0: turns right. 0: collinear. Twice the signed triangle area."""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def slope_key(p, q):
    """The direction of the line through distinct points p and q as a reduced (dy, dx) pair."""
    dy, dx = q[1] - p[1], q[0] - p[0]
    g = gcd(dy, dx)                              # gcd ignores signs; g > 0 because p != q
    dy, dx = dy // g, dx // g
    if dx < 0 or (dx == 0 and dy < 0):           # one sign convention per direction
        dy, dx = -dy, -dx
    return dy, dx


assert cross((0, 0), (1, 0), (1, 1)) > 0         # left turn
assert cross((0, 0), (1, 0), (1, -1)) < 0        # right turn
assert cross((0, 0), (2, 2), (5, 5)) == 0        # collinear
assert slope_key((0, 0), (2, 4)) == slope_key((3, 6), (1, 2)) == (2, 1)
assert slope_key((1, 5), (1, -3)) == (1, 0)      # vertical line: no division by zero
assert slope_key((4, 7), (9, 7)) == (0, 1)       # horizontal
assert 0.1 + 0.2 != 0.3                          # why floats are the wrong tool for equality
```

### Segment intersection

Segments $p_1p_2$ and $p_3p_4$ cross when each one separates the endpoints of the other: $p_3$ and $p_4$ lie on opposite sides of the line through $p_1p_2$, and $p_1$ and $p_2$ lie on opposite sides of the line through $p_3p_4$. "Opposite sides" means the two orientation signs differ. The only extra care is for a zero: an endpoint collinear with the other segment touches it only if it also falls inside that segment's bounding box. Four cross products, $O(1)$.

```python
def turn(o, a, b):
    c = cross(o, a, b)
    return (c > 0) - (c < 0)                     # +1 left, -1 right, 0 collinear


def within_box(p, q, r):
    """Given r collinear with segment pq: is r on the segment?"""
    return min(p[0], q[0]) <= r[0] <= max(p[0], q[0]) and min(p[1], q[1]) <= r[1] <= max(p[1], q[1])


def segments_intersect(p1, p2, p3, p4):
    d1, d2 = turn(p1, p2, p3), turn(p1, p2, p4)
    d3, d4 = turn(p3, p4, p1), turn(p3, p4, p2)
    if d1 != d2 and d3 != d4:
        return True                              # each segment straddles the other's line
    return ((d1 == 0 and within_box(p1, p2, p3)) or (d2 == 0 and within_box(p1, p2, p4))
            or (d3 == 0 and within_box(p3, p4, p1)) or (d4 == 0 and within_box(p3, p4, p2)))


assert segments_intersect((0, 0), (4, 4), (0, 4), (4, 0))          # an X
assert not segments_intersect((0, 0), (1, 1), (2, 2), (3, 3))      # collinear, apart
assert segments_intersect((0, 0), (2, 2), (1, 1), (3, 3))          # collinear, overlapping
assert segments_intersect((0, 0), (2, 0), (1, 0), (1, 5))          # T: an endpoint on the other segment
assert not segments_intersect((0, 0), (2, 0), (0, 1), (2, 1))      # parallel
assert not segments_intersect((0, 0), (1, 0), (2, -1), (2, 1))     # one straddles, the other does not
```

### The shoelace formula

The area of a simple polygon (one whose edges do not cross) with vertices listed in order is half the sum of the cross products of consecutive vertices, each taken as a vector from the origin:

$$
2 \cdot \text{area} = \sum_{i=0}^{n-1} \left( x_i \, y_{i+1} - x_{i+1} \, y_i \right), \qquad \text{indices taken mod } n
$$

Each term is twice the signed area of the triangle formed by the origin and one edge. Summed around the polygon, the parts outside it cancel, because they are swept once in each direction. The total is positive for counterclockwise order and negative for clockwise, so it doubles as an orientation test for a whole polygon. Keeping the doubled value keeps everything in integers. $O(n)$ time.

```python
def twice_area(polygon):
    """Twice the signed area: positive when the vertices are in counterclockwise order."""
    n = len(polygon)
    return sum(polygon[i][0] * polygon[(i + 1) % n][1] - polygon[(i + 1) % n][0] * polygon[i][1]
               for i in range(n))


assert twice_area([(0, 0), (4, 0), (4, 3), (0, 3)]) == 24          # 4 by 3 rectangle, counterclockwise
assert twice_area([(0, 3), (4, 3), (4, 0), (0, 0)]) == -24         # same rectangle, clockwise
assert twice_area([(0, 0), (4, 0), (0, 3)]) == 12                  # right triangle of area 6
assert twice_area([(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]) == 6     # L-shape of three unit squares
```

### Convex hull by monotone chain

The **convex hull** of a set of points is the smallest convex polygon containing all of them: the shape a rubber band takes when stretched around nails at the points. Andrew's monotone chain algorithm builds it with nothing but sorting and the orientation test.

Sort the points by $x$, then $y$. Sweep left to right keeping a stack that is the lower boundary so far. Before pushing a point, pop while the last two stack points and the new one do **not** make a left turn: a right turn or a straight line means the middle point is inside or on the boundary, so it cannot be a corner. The left-to-right pass yields the lower hull. The same pass over the points in reverse yields the upper hull, and the two joined give the hull in counterclockwise order.

Each point is pushed once and popped at most once per pass, so after the $O(n \log n)$ sort the sweep is $O(n)$. Total $O(n \log n)$ time, $O(n)$ space.

One character decides what happens to collinear points. Popping when the cross product is `<= 0` keeps corners only. Popping only when it is `< 0` keeps every point that lies on the boundary, which is what 587 asks for.

```python
def convex_hull(points):
    """Corners of the convex hull in counterclockwise order, starting from the leftmost point."""
    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts

    def half_hull(sequence):
        chain = []
        for p in sequence:
            while len(chain) >= 2 and cross(chain[-2], chain[-1], p) <= 0:
                chain.pop()                      # chain[-1] is not a corner
            chain.append(p)
        return chain

    lower, upper = half_hull(pts), half_hull(reversed(pts))
    return lower[:-1] + upper[:-1]               # each half ends where the other begins


def hull_corners_brute(points):
    """From the definition: p is a corner unless it lies on a segment or in a triangle of other points."""
    pts = sorted(set(points))
    corners = set()
    for p in pts:
        rest = [q for q in pts if q != p]
        on_segment = any(cross(a, b, p) == 0 and within_box(a, b, p)
                         for i, a in enumerate(rest) for b in rest[i + 1:])
        in_triangle = False
        for i, a in enumerate(rest):
            for j in range(i + 1, len(rest)):
                for c in rest[j + 1:]:
                    b = rest[j]
                    if cross(a, b, c) == 0:
                        continue                 # a flat triangle is covered by the segment test
                    signs = {turn(a, b, p), turn(b, c, p), turn(c, a, p)}
                    if not (1 in signs and -1 in signs):
                        in_triangle = True       # never strictly on both sides: inside or on an edge
        if not (on_segment or in_triangle):
            corners.add(p)
    return corners


def test_convex_hull_matches_brute_force():
    assert convex_hull([(0, 0), (2, 0), (2, 2), (0, 2), (1, 1), (1, 0)]) == [(0, 0), (2, 0), (2, 2), (0, 2)]
    assert convex_hull([(0, 0), (1, 1), (2, 2), (3, 3)]) == [(0, 0), (3, 3)]     # all collinear
    rng = random.Random(7)
    for _ in range(300):
        points = [(rng.randint(0, 6), rng.randint(0, 6)) for _ in range(rng.randint(1, 9))]
        hull = convex_hull(points)
        assert set(hull) == hull_corners_brute(points)
        assert len(hull) == len(set(hull))
        if len(hull) >= 3:
            n = len(hull)
            assert all(cross(hull[i], hull[(i + 1) % n], hull[(i + 2) % n]) > 0 for i in range(n))
            assert twice_area(hull) > 0          # counterclockwise, by the shoelace formula
```

The small coordinate range in the test is deliberate: it produces many duplicate and collinear points, which is where hull code usually goes wrong.

### Two views of rotating a matrix, and spiral order

Rotating an $n \times n$ matrix a quarter turn clockwise sends the entry at row $r$, column $c$ to row $c$, column $n - 1 - r$. There are two ways to do that in place.

**Transpose, then reverse each row.** Transposing swaps $(r, c)$ with $(c, r)$. Reversing a row sends column $c$ to $n - 1 - c$. Together: $(r, c) \to (c, r) \to (c, n - 1 - r)$, which is the rotation. Both steps are simple in-place swaps.

**Layer by layer.** The matrix is a set of nested square rings. Within a ring the rotation moves entries in cycles of four (top to right, right to bottom, bottom to left, left to top), so each cycle can be rotated with one temporary variable.

Spiral order uses the same ring picture with four boundaries, `top`, `bottom`, `left` and `right`. Walk the top row, the right column, the bottom row and the left column, moving the matching boundary inward after each. The two checks in the middle stop a single remaining row or column from being walked twice. All three functions take $O(n^2)$ time (or $O(mn)$) and $O(1)$ extra space besides the output.

```python
def rotate_by_transpose(m):
    n = len(m)
    for r in range(n):
        for c in range(r + 1, n):
            m[r][c], m[c][r] = m[c][r], m[r][c]
    for row in m:
        row.reverse()


def rotate_by_layers(m):
    n = len(m)
    for layer in range(n // 2):
        last = n - 1 - layer
        for i in range(layer, last):
            j = n - 1 - i                        # the mirror of i
            saved = m[layer][i]                  # top
            m[layer][i] = m[j][layer]            # left   -> top
            m[j][layer] = m[last][j]             # bottom -> left
            m[last][j] = m[i][last]              # right  -> bottom
            m[i][last] = saved                   # top    -> right


def spiral_order(m):
    out = []
    top, bottom, left, right = 0, len(m) - 1, 0, len(m[0]) - 1
    while top <= bottom and left <= right:
        out += [m[top][c] for c in range(left, right + 1)]
        top += 1
        out += [m[r][right] for r in range(top, bottom + 1)]
        right -= 1
        if top <= bottom:
            out += [m[bottom][c] for c in range(right, left - 1, -1)]
            bottom -= 1
        if left <= right:
            out += [m[r][left] for r in range(bottom, top - 1, -1)]
            left += 1
    return out


def spiral_by_peeling(m):
    """Reference: take the first row, turn the rest a quarter turn counterclockwise, repeat."""
    m, out = [list(row) for row in m], []
    while m:
        out += m.pop(0)
        m = [list(row) for row in zip(*m)][::-1]
    return out


def test_rotation_and_spiral():
    assert spiral_order([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == [1, 2, 3, 6, 9, 8, 7, 4, 5]
    assert spiral_order([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]) == [1, 2, 3, 4, 8, 12, 11, 10, 9, 5, 6, 7]
    for n in range(1, 7):
        original = [[r * n + c for c in range(n)] for r in range(n)]
        expected = [list(row) for row in zip(*original[::-1])]      # reversed rows, read as columns
        a = [row[:] for row in original]
        b = [row[:] for row in original]
        rotate_by_transpose(a)
        rotate_by_layers(b)
        assert a == expected and b == expected
        assert all(expected[c][n - 1 - r] == original[r][c] for r in range(n) for c in range(n))
    for rows in range(1, 6):
        for cols in range(1, 6):
            grid = [[r * cols + c for c in range(cols)] for r in range(rows)]
            assert spiral_order(grid) == spiral_by_peeling(grid)
```

## The top-priority subset at a glance

The 59 starred problems, by section, for a first pass:

| Section | Starred problems |
|---|---|
| Arrays and hashing | 1, 49, 347, 238, 128, 560 |
| Two pointers | 15, 11, 42 |
| Sliding window | 121, 3, 76 |
| Stack | 20, 739 |
| Binary search | 704, 875, 33 |
| Linked list | 206, 21, 141, 146, 23 |
| Trees | 226, 104, 102, 98, 235, 236 |
| Tries | 208 |
| Heaps | 215, 295 |
| Backtracking | 78, 90, 46, 39, 79, 1239 |
| Graphs | 200, 133, 994, 207, 743 |
| Dynamic programming: one dimension | 70, 198, 322, 139, 300, 416, 53 |
| Dynamic programming: two dimensions | 62, 1143, 72 |
| Greedy | 55 |
| Intervals | 56, 435, 253 |
| Bit manipulation | 191, 136 |
| Math and matrices | 54 |

## Common traps

- **Memorizing code instead of ideas.** Code learned by rote falls apart when one detail of the problem changes. Learn the invariant or the recurrence and rebuild the code from it.
- **Reading the solution too early.** The struggle is where the learning happens. Reading a solution after two minutes feels productive and leaves almost nothing behind.
- **Never revisiting.** A problem solved once and never seen again is usually forgotten within weeks. Spaced repetition is what moves it into long-term memory.
- **Doing only one pattern at a time.** Mixing sections forces you to practice the hardest step, which is recognizing the pattern without being told what it is.
- **Skipping the complexity analysis and the tests.** State the cost and walk through a small example and an edge case every time (see [Unit testing in Python](../python/unit-testing)).
- **Reaching for floating point in geometry.** Slopes from division and distances from square roots make equal things compare unequal. Compare cross products, reduced fractions and squared distances, which are exact in integers.
- **Counting problems instead of understanding.** Sixty problems you can explain are worth more than three hundred you once got accepted.

## Explain it simply

Learning to solve programming problems is like learning to cook. Nobody becomes a cook by memorizing five hundred recipes word for word. You learn a few dozen techniques, such as how to sear, how to make a sauce and how to bake, by making a small number of dishes carefully and understanding why each step is there. After that, a new recipe is mostly techniques you already know in a new combination.

This list is the set of dishes worth making carefully. Each problem is here because it teaches a technique in a clean form. The note beside it is the one-line reason the technique works. If you can look at a title, recall that reason and explain it to a friend, you own the technique, and that carries over to problems that are not on any list.

## Practice questions

These check that you can recognize patterns, which is the skill the list is meant to build.

1. A problem gives a sorted array and asks for a pair with a given sum. Which pattern, and why does it beat a hash map on space?
2. "Longest substring such that ..." with a condition that stays true when you shrink the substring. Which pattern?
3. A problem asks for the fewest steps to transform one configuration into another, where every step costs the same. Which algorithm, and what are the vertices?
4. The input has at most 16 items and asks for the best subset. What does the limit suggest?
5. You must repeatedly remove the smallest element while new elements keep arriving. Which data structure?
6. A recursive solution keeps solving the same sub-question with the same arguments. What is the fix called, and what determines the new running time?
7. Tasks have prerequisites and you need a valid order, or a report that none exists. Which algorithm?
8. "For each element, find the next element to its right that is larger." Which pattern gives $O(n)$?
9. Intervals must be merged in one problem and a maximum set of non-overlapping ones chosen in another. What do you sort by in each?
10. Every number appears twice except one, and extra memory must be constant. Which identity solves it?
11. A problem asks whether three points with integer coordinates lie on one line. What do you compute, and why not compare slopes?
12. A problem asks for the smallest fence enclosing a set of points. What is the structure called, which algorithm builds it, and what does it cost?

::: details Answers
1. Two pointers from both ends. The sorted order tells you which pointer to move, so it needs $O(1)$ extra space instead of $O(n)$.
2. A variable-size sliding window: grow the right end, shrink the left end while the condition is violated.
3. Breadth-first search over configurations. Each configuration is a vertex and each single step is an edge.
4. An exponential search is intended: backtracking or a loop over all $2^{16}$ subsets, usually with bitmasks and possibly pruning.
5. A heap (priority queue).
6. Memoization, which is top-down dynamic programming. The time becomes the number of distinct states times the work per state.
7. Topological sort, by Kahn's algorithm or DFS finishing order. A cycle means no order exists.
8. A monotonic stack holding the elements still waiting for their answer.
9. Merging sorts by start. Choosing the most non-overlapping intervals sorts by end.
10. XOR: a value XORed with itself is 0, so XORing everything leaves the unpaired number.
11. The cross product of the two difference vectors from one of the points; it is zero exactly when they are collinear. Slopes need a division, which fails for vertical lines and can make equal slopes differ by floating-point rounding. The cross product is exact integer arithmetic.
12. The convex hull. Monotone chain: sort the points, then sweep once for the lower boundary and once for the upper, popping any point that does not make a left turn. $O(n \log n)$ time for the sort and $O(n)$ for the sweeps.
:::

## Further reading

The three source lists. All are free to view. This chapter uses them for coverage only; the groupings, notes and priorities here are my own.

- [Blind 75](https://www.teamblind.com/post/new-year-gift-curated-list-of-top-75-leetcode-questions-to-save-your-time-oam1oreu), the original 75-question list posted on Blind by Yangshun Tay.
- [Grind 75](https://www.techinterviewhandbook.org/grind75/) from the Tech Interview Handbook by Yangshun Tay (MIT license). A customizable successor to the Blind 75, ordered by priority.
- [NeetCode 150](https://neetcode.io/practice) by NeetCode. The Blind 75 plus 75 more, grouped by pattern.
- [Tech Interview Handbook: algorithms study cheatsheet](https://www.techinterviewhandbook.org/algorithms/study-cheatsheet/) (MIT license). Per-topic notes that pair well with the sections above.

For the geometry tools:

- [Convex hull construction](https://cp-algorithms.com/geometry/convex-hull.html), cp-algorithms. Graham scan and monotone chain with the orientation test.
- Jeff Erickson, [Convex hulls](https://jeffe.cs.illinois.edu/teaching/compgeom/2008/notes/01-convexhull.pdf), computational geometry lecture notes, University of Illinois, 2008. Free notes that derive several hull algorithms and their running times.
