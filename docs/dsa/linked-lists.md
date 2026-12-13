---
title: "Linked lists"
description: "Nodes and pointers: what linked lists cost, pointer rewiring, dummy nodes, reversal, fast and slow pointers, cycle detection, merging and an LRU cache."
---

# Linked lists

A **linked list** is a chain of nodes where each node stores a value and a pointer to the next node. Inserting or removing next to a known node is constant time, but reaching the k-th node means walking from the head.

## Where this fits

An [array](./arrays-and-hashing) keeps its elements side by side in memory. That makes access by index instant and makes inserting in the middle slow, because everything after the insertion point has to shift. A **linked list** makes the opposite trade. Each element lives in its own small object, a **node**, that also stores a reference to the next node. Elements can be anywhere in memory. Inserting or removing next to a node you already hold is $O(1)$, because you only change a couple of references. Finding the $i$-th element is $O(n)$, because the only way to get there is to follow the chain.

Linked lists matter for three reasons:

1. They are the simplest **pointer-based** structure. [Trees](./trees) and [graphs](./graph-traversal) are the same idea with more than one outgoing reference per node, so the habits you build here (draw the boxes, save a reference before overwriting it) carry straight over.
2. They are inside other structures: the chaining [hash map](./arrays-and-hashing#collisions), `collections.deque` from [Stacks and queues](./stacks-and-queues), and the LRU cache at the end of this chapter.
3. They exercise the model from [References, copies and mutation](../python/references-and-copies): a variable is a name that refers to an object, and several names can refer to the same node.

## Nodes and references

```python
class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next


def build(values):
    """Builds a linked list from a Python list and returns its head."""
    dummy = tail = ListNode()
    for v in values:
        tail.next = ListNode(v)
        tail = tail.next
    return dummy.next


def to_list(head):
    out = []
    while head:
        out.append(head.val)
        head = head.next
    return out


head = build([3, 7, 5])
assert head.val == 3 and head.next.val == 7 and head.next.next.next is None
assert to_list(head) == [3, 7, 5]
assert build([]) is None                 # the empty list is just None
```

<figure>
<svg viewBox="0 0 410 90" width="410" role="img" aria-label="Three nodes with values 3, 7 and 5 linked by next pointers, ending in None">
  <defs><marker id="ll1" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="50" y="35" width="70" height="32" rx="3"/><path d="M95 35 L95 67"/>
    <rect x="160" y="35" width="70" height="32" rx="3"/><path d="M205 35 L205 67"/>
    <rect x="270" y="35" width="70" height="32" rx="3"/><path d="M315 35 L315 67"/>
    <path d="M108 51 L156 51" marker-end="url(#ll1)"/>
    <path d="M218 51 L266 51" marker-end="url(#ll1)"/>
    <path d="M328 51 L362 51" marker-end="url(#ll1)"/>
    <path d="M22 28 L46 42" marker-end="url(#ll1)"/>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="14" text-anchor="middle">
    <text x="72" y="56">3</text><text x="182" y="56">7</text><text x="292" y="56">5</text>
    <text x="386" y="56" font-size="12">None</text>
    <text x="20" y="22" font-size="12">head</text>
  </g>
</svg>
<figcaption>A singly linked list. Each node holds a value and a reference to the next node. The last node's reference is <code>None</code>. The whole list is known only through <code>head</code>.</figcaption>
</figure>

A list is identified by a reference to its first node, the **head**. There is no separate "list object", no length and no index. Everything is done by walking:

```python
def length(head):
    count = 0
    node = head
    while node:                # stops when node is None
        count += 1
        node = node.next
    return count


assert length(build([3, 7, 5])) == 3 and length(None) == 0
```

`node = node.next` does not change the list. It rebinds the local name `node` to the next object. Changing the list means assigning to an **attribute**: `node.next = something`.

### What things cost

| Operation | Array (`list`) | Linked list |
|---|---|---|
| Read the $i$-th element | $O(1)$ | $O(n)$ |
| Insert or delete at the front | $O(n)$ | $O(1)$ |
| Insert or delete after a node you hold | $O(n)$ | $O(1)$ |
| Append at the end | $O(1)$ amortized | $O(1)$ with a tail reference |
| Search by value | $O(n)$ | $O(n)$ |

There is also a cost Big-O does not show. Array elements sit next to each other, which suits the way processors cache memory, while list nodes are scattered and each carries the overhead of an extra reference. In practice arrays win unless you really need cheap insertion and removal in the middle. That is why Python's general-purpose sequence is an array.

## Rewiring pointers

All linked list work is changing `next` references in the right order.

**Insert `new` after `node`:**

```python-norun
new.next = node.next      # 1. new points at the rest of the list
node.next = new           # 2. node points at new
```

Do these in the other order and step 2 overwrites the only reference to the rest of the list. It is lost.

**Delete the node after `node`:**

```python-norun
node.next = node.next.next      # skip over it
```

Both are $O(1)$, and both need the node **before** the place where the change happens. In a singly linked list you cannot go backwards, so algorithms are built around holding the predecessor.

The rule that prevents most bugs: **before you overwrite a reference, make sure something else still refers to whatever it pointed at.**

## The dummy node

Deleting needs the predecessor, but the head has none. That makes the head a special case in nearly every operation. The standard fix is a **dummy node** (also called a sentinel) placed before the head. Now every real node has a predecessor, the code has one case, and the answer is `dummy.next`.

```python
def remove_all(head, target):
    """Removes every node whose value equals target. Returns the new head."""
    dummy = ListNode(0, head)
    prev = dummy
    while prev.next:
        if prev.next.val == target:
            prev.next = prev.next.next       # unlink; do not advance, the new next is unchecked
        else:
            prev = prev.next
    return dummy.next


assert to_list(remove_all(build([1, 2, 6, 3, 6]), 6)) == [1, 2, 3]
assert to_list(remove_all(build([7, 7, 7]), 7)) == []       # the head itself is removed
assert remove_all(None, 1) is None
```

Without the dummy, removing the head would need its own loop before the main one. The same trick was used in `build` above: start with a placeholder so "append to the tail" works even for the first element.

## Reversing a list

Reversal is the core manipulation. Many harder problems are "find the right piece, reverse it, reconnect".

Walk the list and turn each `next` reference around to point at the previous node. Three names are needed: `prev` (the already reversed part), `curr` (the node being processed) and a temporary for the rest, because turning `curr.next` around destroys the only route forward.

```python
def reverse(head):
    prev = None
    curr = head
    while curr:
        nxt = curr.next        # 1. save the rest of the list
        curr.next = prev       # 2. turn this node's arrow around
        prev = curr            # 3. the reversed part grows by one
        curr = nxt             # 4. step into the saved rest
    return prev                # prev is the new head


assert to_list(reverse(build([1, 2, 3, 4]))) == [4, 3, 2, 1]
assert reverse(None) is None
assert to_list(reverse(build([9]))) == [9]
```

<figure>
<svg viewBox="0 0 410 130" width="410" role="img" aria-label="Midway through reversing: nodes 1 and 2 point backwards, nodes 3 and 4 still point forwards">
  <defs><marker id="ll2" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="70" y="50" width="46" height="30" rx="3"/><rect x="160" y="50" width="46" height="30" rx="3"/><rect x="250" y="50" width="46" height="30" rx="3"/><rect x="340" y="50" width="46" height="30" rx="3"/>
    <path d="M70 65 L38 65" marker-end="url(#ll2)"/>
    <path d="M160 65 L120 65" marker-end="url(#ll2)"/>
    <path d="M296 65 L336 65" marker-end="url(#ll2)"/>
    <path d="M183 108 L183 84" marker-end="url(#ll2)"/>
    <path d="M273 108 L273 84" marker-end="url(#ll2)"/>
  </g>
  <g fill="currentColor" font-family="ui-monospace, monospace" font-size="14" text-anchor="middle">
    <text x="93" y="70">1</text><text x="183" y="70">2</text><text x="273" y="70">3</text><text x="363" y="70">4</text>
    <g font-size="12">
      <text x="20" y="69">None</text><text x="183" y="122">prev</text><text x="273" y="122">curr</text>
    </g>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="130" y="30">already reversed</text><text x="320" y="30">not yet processed</text>
  </g>
</svg>
<figcaption>The state after two iterations on 1, 2, 3, 4. There is no arrow between 2 and 3 any more, which is why the rest of the list has to be saved in a variable before each arrow is turned.</figcaption>
</figure>

**Why it is correct.** The loop invariant: `prev` is the head of the reversed version of the nodes processed so far, and `curr` is the head of the untouched remainder. Each iteration moves one node from the front of the remainder to the front of the reversed part. When the remainder is empty, `prev` heads the whole reversed list. Time $O(n)$, space $O(1)$.

The recursive version is a good exercise in trusting the recursion ([Recursion and the call stack](./recursion)): reverse everything after the head, then hook the head on at the end.

```python
def reverse_recursive(head):
    if head is None or head.next is None:
        return head
    new_head = reverse_recursive(head.next)   # the rest, reversed; head.next is now its LAST node
    head.next.next = head                     # put head after that last node
    head.next = None                          # head is the new end
    return new_head


assert to_list(reverse_recursive(build([1, 2, 3, 4]))) == [4, 3, 2, 1]
```

It uses $O(n)$ stack space, one frame per node, so the iterative version is the better tool. Understanding both is the goal.

## Fast and slow pointers

Two references walking at different speeds can discover facts about a list in one pass and $O(1)$ space, without knowing its length.

### Finding the middle

Move `slow` one step and `fast` two steps at a time. When `fast` reaches the end, `slow` has covered half the distance.

```python
def middle(head):
    slow = fast = head
    while fast and fast.next:
        slow = slow.next
        fast = fast.next.next
    return slow


assert middle(build([1, 2, 3, 4, 5])).val == 3
assert middle(build([1, 2, 3, 4])).val == 3      # even length: the second of the two middles
```

The loop condition checks `fast` and `fast.next` because the body dereferences `fast.next.next`. Always check exactly what the body is about to use.

### A fixed gap: the k-th node from the end

Put `fast` exactly `n` nodes ahead of `slow`, then move both together. When `fast` falls off the end, `slow` is `n` from the end. With a dummy node, `slow` stops just before the node to remove.

```python
def remove_nth_from_end(head, n):
    dummy = ListNode(0, head)
    slow = fast = dummy
    for _ in range(n):
        fast = fast.next
    while fast.next:
        slow = slow.next
        fast = fast.next
    slow.next = slow.next.next
    return dummy.next


assert to_list(remove_nth_from_end(build([1, 2, 3, 4, 5]), 2)) == [1, 2, 3, 5]
assert to_list(remove_nth_from_end(build([1]), 1)) == []
```

### Detecting a cycle

If some node's `next` refers back to an earlier node, walking the list never ends. You could detect that with a set of visited nodes in $O(n)$ space. Floyd's algorithm does it in $O(1)$ space: run `slow` and `fast` as before. If the list ends, `fast` reaches `None`. If there is a cycle, `fast` eventually lands on `slow`.

```python
def has_cycle(head):
    slow = fast = head
    while fast and fast.next:
        slow = slow.next
        fast = fast.next.next
        if slow is fast:               # identity, not value
            return True
    return False


nodes = [ListNode(i) for i in range(5)]
for a, b in zip(nodes, nodes[1:]):
    a.next = b
assert not has_cycle(nodes[0])
nodes[4].next = nodes[2]               # 0 -> 1 -> 2 -> 3 -> 4 -> back to 2
assert has_cycle(nodes[0])
```

**Why they must meet.** Once both pointers are inside the cycle, consider how far `fast` is behind `slow`, measured forward around the loop. Each step, `fast` moves two and `slow` moves one, so that gap shrinks by exactly one. A whole number that decreases by one each step reaches zero. It cannot skip over zero. So they land on the same node, within one lap of `slow` entering the cycle. Time is $O(n)$.

### Finding where the cycle starts

After the two pointers meet, move one of them back to the head and advance both **one step at a time**. They meet again exactly at the first node of the cycle.

```python
def cycle_start(head):
    slow = fast = head
    while fast and fast.next:
        slow = slow.next
        fast = fast.next.next
        if slow is fast:
            break
    else:
        return None                    # the loop ended without a meeting: no cycle
    slow = head
    while slow is not fast:
        slow = slow.next
        fast = fast.next
    return slow


assert cycle_start(nodes[0]) is nodes[2]
assert cycle_start(build([1, 2, 3])) is None
```

**Why this works.** Let $a$ be the number of steps from the head to the cycle's first node, $c$ the length of the cycle, and suppose the pointers meet $b$ steps into the cycle. At the meeting, `slow` has taken $a + b$ steps. `fast` has taken twice as many, and the extra steps were whole laps of the cycle:

$$
2(a + b) = a + b + kc \quad\Longrightarrow\quad a + b = kc \quad\Longrightarrow\quad a = kc - b .
$$

Now start one pointer at the head and leave the other at the meeting point, $b$ steps into the cycle. After $a$ steps the first is at the cycle's start. The second has moved $a = kc - b$ steps from position $b$, which puts it at position $kc$: a whole number of laps from the start, so also at the cycle's start. They arrive together.

The same algorithm finds a repeated value in any sequence defined by "next = f(current)", which is how it solves Find the Duplicate Number.

## Merging two sorted lists

The merge step from [Sorting](./sorting#merge-sort), on nodes. No new nodes are created. The existing ones are relinked behind a dummy.

```python
def merge_sorted_lists(a, b):
    dummy = tail = ListNode()
    while a and b:
        if a.val <= b.val:
            tail.next = a
            a = a.next
        else:
            tail.next = b
            b = b.next
        tail = tail.next
    tail.next = a or b                 # attach whatever remains, in one step
    return dummy.next


merged = merge_sorted_lists(build([1, 4, 9]), build([2, 3, 10, 11]))
assert to_list(merged) == [1, 2, 3, 4, 9, 10, 11]
assert merge_sorted_lists(None, None) is None
```

Time $O(n + m)$, space $O(1)$. Note the last line: with arrays, the leftovers had to be copied element by element. With a linked list, the remainder is attached by a single assignment. That is the structure's strength.

## Combining the building blocks

Harder problems are usually two or three of the pieces above in sequence. Checking whether a list is a palindrome in $O(1)$ extra space: find the middle, reverse the second half, compare the two halves.

```python
def is_palindrome_list(head):
    second = reverse(middle(head))       # reversed second half
    first = head
    while second:                        # the second half is never the longer one
        if first.val != second.val:
            return False
        first, second = first.next, second.next
    return True


assert is_palindrome_list(build([1, 2, 2, 1]))
assert is_palindrome_list(build([1, 2, 3, 2, 1]))
assert not is_palindrome_list(build([1, 2, 3]))
assert is_palindrome_list(None)
```

(This leaves the list modified. Well-behaved code would reverse the second half back afterwards.)

## Doubly linked lists and the LRU cache

A **doubly linked list** gives each node a `prev` reference as well as `next`. That costs memory and doubles the rewiring, but it removes the main limitation of the singly linked list: given **only a reference to a node**, you can unlink it in $O(1)$, because the node knows its own predecessor.

That ability, combined with a hash map, gives one of the most useful composite structures. An **LRU cache** holds at most `capacity` items and, when full, evicts the least recently used one. Both `get` and `put` must be $O(1)$. Neither structure can do it alone:

- A hash map finds an item by key in $O(1)$ but has no idea which item is oldest.
- A linked list ordered by recency knows the oldest (at one end) but cannot find a key quickly.

Together: the map goes from key to **node**, and the node can be moved to the "most recent" end in $O(1)$ because the list is doubly linked. Two sentinel nodes, `head` and `tail`, mean there is never an empty-list special case.

```python
class DNode:
    def __init__(self, key=None, val=None):
        self.key, self.val = key, val
        self.prev = self.next = None


class LRUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.nodes = {}                          # key -> node
        self.head, self.tail = DNode(), DNode()  # sentinels: head.next is the oldest
        self.head.next, self.tail.prev = self.tail, self.head

    def _unlink(self, node):
        node.prev.next = node.next
        node.next.prev = node.prev

    def _append(self, node):                     # insert just before tail: most recent
        last = self.tail.prev
        last.next = node
        node.prev, node.next = last, self.tail
        self.tail.prev = node

    def get(self, key):
        if key not in self.nodes:
            return -1
        node = self.nodes[key]
        self._unlink(node)                       # using it makes it the most recent
        self._append(node)
        return node.val

    def put(self, key, val):
        if key in self.nodes:
            self._unlink(self.nodes[key])
        node = DNode(key, val)
        self.nodes[key] = node
        self._append(node)
        if len(self.nodes) > self.capacity:
            oldest = self.head.next
            self._unlink(oldest)
            del self.nodes[oldest.key]           # this is why nodes store their key


cache = LRUCache(2)
cache.put("a", 1)
cache.put("b", 2)
assert cache.get("a") == 1         # "a" is now the most recent
cache.put("c", 3)                  # evicts "b", the least recently used
assert cache.get("b") == -1
assert cache.get("a") == 1 and cache.get("c") == 3
cache.put("a", 10)                 # overwriting also refreshes
cache.put("d", 4)                  # evicts "c"
assert cache.get("c") == -1 and cache.get("a") == 10 and cache.get("d") == 4
```

Python's `collections.OrderedDict` is this structure ready-made (`move_to_end` and `popitem(last=False)`), and `functools.lru_cache` applies the idea to function results.

[Low-level design](../system-design/low-level-design#worked-design-an-lru-cache-class) turns this into a thread-safe class with eviction callbacks and invariant checks.

## Common traps

- **Losing the rest of the list.** Overwriting `node.next` before saving what it pointed at. Save first.
- **Dereferencing `None`.** `node.next.next` fails if `node.next` is `None`. The loop condition must guard everything the body touches.
- **Forgetting the head can change.** If the first node may be removed or replaced, use a dummy node and return `dummy.next`.
- **Advancing after a deletion.** After unlinking `prev.next`, the new `prev.next` has not been examined. Do not move `prev`.
- **Creating a cycle by accident.** When splitting or reordering, the last node of a piece must have its `next` set to `None`.
- **Comparing nodes with `==` when you mean identity.** For "are these the same node?" use `is`. Two different nodes can hold equal values.
- **Returning the old head after reversal.** The new head is `prev`.
- **Confusing rebinding with mutation.** `node = node.next` moves your local name. It does not change the list. `node.next = x` changes the list.
- **Reaching for a linked list when an array would do.** Index access is $O(n)$. If you find yourself wanting `list[i]`, use an array.
- **In an LRU cache, storing only the value in the node.** Eviction needs the key to delete the map entry.

## Explain it simply

An array is a row of numbered seats in a cinema. You can walk straight to seat 40, but if someone wants to sit in the middle of a full row, everybody after them has to shuffle along.

A linked list is a treasure hunt. Each clue has something written on it and tells you where the next clue is hidden. The clues can be scattered all over town. To add a clue in the middle you change just one existing clue so it points to the new one, and make the new one point to where the old clue used to send people. Nobody else moves. The catch is that there is no way to jump to the tenth clue. You have to follow the first nine.

Everything tricky about linked lists is the danger of losing the trail. If you rewrite where a clue points before writing down where it used to point, the rest of the hunt is gone, because nothing else knew where it was. So the habit is: note down the next location first, then change the clue.

The two-speed trick is like two runners on a path. If the path has an end, the fast runner simply gets there first. If the path secretly loops back on itself like a running track, the fast runner will eventually come up behind the slow one and catch them. So "did the fast runner ever catch the slow one?" tells you whether there is a loop, without needing a map.

## Practice questions

1. What does a linked list do in $O(1)$ that an array cannot, and what does it give up?
2. In what order must the two assignments be done to insert `new` after `node`, and what goes wrong in the other order?
3. What problem does a dummy node solve?
4. In iterative reversal, what does each of `prev`, `curr` and `nxt` hold at the top of the loop?
5. Why does the fast pointer always meet the slow pointer if there is a cycle? Why can it not jump over it?
6. After the meeting, why does restarting one pointer at the head and moving both one step at a time find the start of the cycle?
7. Why does the loop in `middle` test both `fast` and `fast.next`?
8. Why does an LRU cache need both a hash map and a doubly linked list? Why doubly linked?
9. What are the time and space complexities of reversing a list iteratively and recursively?
10. You hold a reference to a node in the middle of a **singly** linked list, and nothing else. Can you unlink that node itself in $O(1)$?

::: details Answers
1. Insert or remove next to a node it already holds (including at the front) without moving any other element. It gives up $O(1)$ access by index, and it uses extra memory per element with worse memory locality.
2. `new.next = node.next` first, then `node.next = new`. In the other order, `node.next` is overwritten first, so the reference to the rest of the list is gone and `new.next = node.next` makes `new` point at itself.
3. It gives the head a predecessor, so inserting or deleting at the front is handled by the same code as everywhere else. The result is `dummy.next`.
4. `prev` is the head of the part already reversed (initially `None`). `curr` is the first node not yet processed. `nxt` is assigned inside the loop to `curr.next`, saving the remainder before `curr.next` is redirected.
5. Inside the cycle, the distance from `fast` forward to `slow` shrinks by exactly one each step (fast gains one step per iteration). A count that decreases by one at a time must hit zero, so it cannot pass `slow` without landing on it.
6. With $a$ steps to the cycle's start, cycle length $c$ and the meeting $b$ steps into the cycle, the step counts give $2(a + b) = a + b + kc$, so $a = kc - b$. Moving $a$ steps from the meeting point lands on a multiple of $c$ past the start, which is the start. Moving $a$ steps from the head also reaches the start. So they meet there.
7. The body executes `fast.next.next`. That needs `fast` to be a node (not `None`) and `fast.next` to be a node. For odd lengths `fast.next` becomes `None`. For even lengths `fast` does.
8. The map gives $O(1)$ lookup by key but no ordering by recency. The list keeps recency order with $O(1)$ access to the oldest but cannot find a key. Doubly linked because moving a node on access means unlinking it given only the node, which needs its predecessor.
9. Iterative: $O(n)$ time, $O(1)$ space. Recursive: $O(n)$ time, $O(n)$ space for the call stack.
10. Not by rewiring, since you cannot reach its predecessor. The known trick is to copy the next node's value into this node and unlink the next node instead. That works only if the node is not the last one, and it changes which node object holds which value.
:::

## Suggested problems

- [206. Reverse Linked List](https://leetcode.com/problems/reverse-linked-list/)
- [21. Merge Two Sorted Lists](https://leetcode.com/problems/merge-two-sorted-lists/)
- [876. Middle of the Linked List](https://leetcode.com/problems/middle-of-the-linked-list/)
- [141. Linked List Cycle](https://leetcode.com/problems/linked-list-cycle/)
- [142. Linked List Cycle II](https://leetcode.com/problems/linked-list-cycle-ii/)
- [19. Remove Nth Node From End of List](https://leetcode.com/problems/remove-nth-node-from-end-of-list/)
- [234. Palindrome Linked List](https://leetcode.com/problems/palindrome-linked-list/)
- [143. Reorder List](https://leetcode.com/problems/reorder-list/): middle, reverse, then interleave.
- [2. Add Two Numbers](https://leetcode.com/problems/add-two-numbers/)
- [287. Find the Duplicate Number](https://leetcode.com/problems/find-the-duplicate-number/): cycle detection on an array.
- [146. LRU Cache](https://leetcode.com/problems/lru-cache/)
- [25. Reverse Nodes in k-Group](https://leetcode.com/problems/reverse-nodes-in-k-group/) (hard)

## Further reading

- [Tech Interview Handbook: Linked list cheatsheet](https://www.techinterviewhandbook.org/algorithms/linked-list/) (MIT license).
- [MIT OpenCourseWare 6.006, Spring 2020](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/): lecture 2 compares arrays and linked lists as sequence data structures.
- [Python documentation: `collections.OrderedDict`](https://docs.python.org/3/library/collections.html#collections.OrderedDict) and [`functools.lru_cache`](https://docs.python.org/3/library/functools.html#functools.lru_cache).
- [Wikipedia: Cycle detection](https://en.wikipedia.org/wiki/Cycle_detection), for Floyd's algorithm and its history.
