---
title: "CS 2336 Computer Science II (UT Dallas): exam review"
description: "UT Dallas CS 2336 exam review in Java: references, inheritance, exceptions, generics, recursion, lists, stacks, queues, BSTs, hashing, graphs and Big-O."
seoTitle: "CS 2336 Computer Science II (UT Dallas): exam review"
---

# CS 2336 Computer Science II (UT Dallas): exam review

## Where this fits

CS 2336 *Computer Science II* (also COSC 2336 and CE 2336) follows [CS 1337](./cs-1337-computer-science-i) at UT Dallas. The catalog description: further programming, with an introduction to data structures and algorithms, covering recursion; stacks, queues, linked lists, hash tables, trees and graphs; and algorithm analysis, with substantial programming projects in Java. (Credit is not given for both CS 2336 and CS 2337.) A public syllabus shows the usual shape: the first half is Java itself (basics, recursion, classes and class hierarchies, exceptions, generics, the built-in collection classes), ending with a midterm; the second half builds linked lists, stacks, queues, graphs, binary search trees and hash tables as projects, then covers algorithm analysis. The final is a common multiple-choice departmental exam, which rewards knowing exact Java rules and being able to trace code quickly.

This page reviews both halves. Each data structure gets the essentials here and a link to the chapter that teaches it in depth; [CS 3345](./cs-3345-data-structures) then revisits them with balanced trees, heaps, sorting and graph algorithms.

| Course topic | Where it is taught in depth |
|---|---|
| Classes, inheritance, interfaces, polymorphism | [Software engineering and object-oriented design](../systems-and-theory/software-engineering) |
| References and aliasing | [References, copies and mutation](../python/references-and-copies) (the same model in Python) |
| Recursion | [Recursion and the call stack](../dsa/recursion) |
| Linked lists | [Linked lists](../dsa/linked-lists) |
| Stacks and queues | [Stacks and queues](../dsa/stacks-and-queues) |
| Trees and binary search trees | [Trees and binary search trees](../dsa/trees) |
| Hash tables | [Arrays, strings and hashing](../dsa/arrays-and-hashing) |
| Graphs, BFS and DFS | [Graphs: BFS, DFS and grids](../dsa/graph-traversal) |
| Algorithm analysis | [Big-O and complexity analysis](../dsa/big-o) |
| Unit testing your projects | [Testing strategy and verification](../software-engineering/testing-and-verification) |

## Java essentials

### Primitives and references

Java has eight primitive types (`int`, `long`, `double`, `boolean`, `char` and so on) stored directly in variables. Everything else is an object, and a variable of a class type holds a **reference** to it. There is no pointer arithmetic and no `delete`; the garbage collector reclaims objects that nothing refers to.

- **Java is always pass by value.** For a reference, the value passed is the reference itself. A method can *mutate* the object the caller sees, but reassigning the parameter has no effect on the caller. A `swap(a, b)` method on two object variables cannot work.
- **`==` compares references** for objects; **`.equals()`** compares contents (if the class overrides it). String literals are interned, so `"hi" == "hi"` happens to be true, but `new String("hi") == "hi"` is false. Always compare strings with `.equals()`.
- **Strings are immutable.** `s.toUpperCase()` returns a new string and leaves `s` alone. Building a string in a loop with `+` copies it every time; use a `StringBuilder`.
- **Autoboxing** converts between `int` and `Integer`. `Integer` values from $-128$ to 127 are cached, so `==` on two boxed 127s is true but on two boxed 128s is usually false. Compare boxed values with `.equals()`.
- Arrays are objects with a fixed `length` field (no parentheses); `String` has a `length()` method; collections have `size()`.
- Integer division truncates toward zero as in C++; dividing an integer by zero throws `ArithmeticException`, while a `double` divided by zero gives infinity.

### Classes

| Modifier | Same class | Same package | Subclass | Everywhere |
|---|---|---|---|---|
| `private` | yes | no | no | no |
| none (package-private) | yes | yes | no | no |
| `protected` | yes | yes | yes | no |
| `public` | yes | yes | yes | yes |

- A constructor can call another constructor of the same class with `this(...)` or the superclass constructor with `super(...)`; either must be the first statement. If neither is written, the compiler inserts `super()`, which fails to compile if the superclass has no no-argument constructor.
- `static` members belong to the class. A static method has no `this` and cannot use instance fields directly.
- `final` on a variable means it cannot be reassigned (the object it refers to may still change); on a method, it cannot be overridden; on a class, it cannot be extended.
- Every class extends `Object` and inherits `toString`, `equals` and `hashCode`. **If you override `equals`, override `hashCode`**: equal objects must have equal hash codes, or `HashMap` and `HashSet` will fail to find them.

### Inheritance and polymorphism

A subclass `extends` one superclass and may `implements` any number of interfaces.

- **Overriding** (same signature in a subclass) is resolved at *run time* by the object's actual class: **dynamic binding**. Mark it with `@Override` so the compiler checks it.
- **Overloading** (same name, different parameter types) is resolved at *compile time* by the declared types of the arguments.
- A superclass variable can hold a subclass object (**upcasting** is automatic). Calling a subclass-only method needs a **downcast**, which throws `ClassCastException` at run time if the object is not actually of that type; check first with `instanceof`.
- Fields and static methods are *not* polymorphic: they are chosen by the declared type.

| | Abstract class | Interface |
|---|---|---|
| Instances | cannot be created | cannot be created |
| State | instance fields and constructors | only constants (`static final`) |
| Methods | abstract and concrete | abstract, `default` and `static` |
| A class can extend or implement | one | many |

Use an abstract class for a family of closely related classes that share code; use an interface for a capability that unrelated classes can have, such as `Comparable`. `Comparable<T>` gives a class its natural order through `compareTo` (negative, zero or positive); a `Comparator<T>` supplies an outside order, as in `list.sort(Comparator.comparing(Student::getName))`.

### Exceptions

<figure>
<svg viewBox="0 0 360 150" width="360" role="img" aria-label="Exception class hierarchy. Throwable has two children, Error and Exception. Exception has children RuntimeException and IOException. RuntimeException has children NullPointerException and IllegalArgumentException.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M180 26 L90 50 M180 26 L250 50 M250 66 L180 92 M250 66 L310 92 M180 108 L100 130 M180 108 L260 130"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="180" y="20">Throwable</text>
    <text x="90" y="62">Error</text><text x="250" y="62">Exception</text>
    <text x="180" y="104">RuntimeException</text><text x="310" y="104">IOException</text>
    <text x="100" y="144">NullPointer…</text><text x="260" y="144">IllegalArgument…</text>
  </g>
</svg>
<figcaption>RuntimeException and its subclasses (and Error) are unchecked. Every other Exception, such as IOException and FileNotFoundException, is checked: a method must catch it or declare it with throws.</figcaption>
</figure>

- `catch` clauses are tried in order. A clause for a subclass after one for its superclass is unreachable and does not compile.
- `finally` runs whether the `try` completes, throws, or returns. If both the `catch` and the `finally` print, both outputs appear, and a `return` in `catch` takes effect after the `finally` runs.
- `try (Scanner in = new Scanner(file)) { ... }` (try-with-resources) closes the resource automatically.
- Throw `IllegalArgumentException` for bad arguments; define your own exception by extending `Exception` (checked) or `RuntimeException` (unchecked).

### Generics

A generic class or method takes a type parameter: `class Box<T>`, `static <T> void swap(T[] a, int i, int j)`. The compiler checks types, then **erases** them, which explains the rules:

- Type arguments must be reference types: `List<Integer>`, not `List<int>`.
- You cannot write `new T()` or `new T[10]`, and `instanceof List<String>` is not allowed.
- **Bounded types** restrict `T`: `<T extends Comparable<T>>` lets the method call `compareTo` on its arguments, which is how a generic binary search tree compares keys.
- Generics are **invariant**: a `List<Integer>` is *not* a `List<Number>`. Wildcards add flexibility. `List<? extends Number>` accepts a list of any subtype and is safe to read from (you get `Number`s) but not to add to. `List<? super Integer>` is safe to add `Integer`s to.

### The collections framework

| Collection | Get by index | Add or remove at the ends | Search |
|---|---|---|---|
| `ArrayList` | $O(1)$ | end $O(1)$ amortized, front $O(n)$ | $O(n)$ |
| `LinkedList` | $O(n)$ | both ends $O(1)$ | $O(n)$ |
| `ArrayDeque` (stack or queue) | none | both ends $O(1)$ amortized | $O(n)$ |
| `HashSet`, `HashMap` | none | add or remove $O(1)$ average | $O(1)$ average |
| `TreeSet`, `TreeMap` | none | add or remove $O(\log n)$ | $O(\log n)$, sorted order |
| `PriorityQueue` | none | add or poll $O(\log n)$ | peek at min $O(1)$ |

Iterate with the enhanced `for` loop or an `Iterator`. Removing elements from a collection inside an enhanced `for` loop over it throws `ConcurrentModificationException`; use `iterator.remove()` or `removeIf`.

## Recursion

Every recursive method needs a base case and a recursive step that moves toward it. Each call has its own frame on the call stack; too many nested calls throw `StackOverflowError`. Recursion fits problems whose structure is recursive (trees, nested brackets, divide and conquer); for a simple loop it only adds stack space. Linear recursion such as `rev(s) = rev(s.substring(1)) + s.charAt(0)` uses $O(n)$ stack frames. [Recursion and the call stack](../dsa/recursion) covers tracing, recursion trees and memoization.

## Linked lists

A linked list stores each element in a node with a reference to the next node (and the previous one, for a doubly linked list). The list keeps `head` (and often `tail` and `size`).

```java
public class SinglyLinkedList<T> {
    private static class Node<T> {
        T data;
        Node<T> next;
        Node(T data, Node<T> next) { this.data = data; this.next = next; }
    }

    private Node<T> head;
    private int size;

    public void addFirst(T x) { head = new Node<>(x, head); size++; }      // O(1)

    public void reverse() {                                                // O(n), O(1) extra space
        Node<T> prev = null, cur = head;
        while (cur != null) {
            Node<T> next = cur.next;   // save the rest of the list
            cur.next = prev;           // turn this node around
            prev = cur;
            cur = next;
        }
        head = prev;
    }
}
```

Insertion after a known node and removal at the head are $O(1)$; anything that must first find a position is $O(n)$. A singly linked list with only a `head` takes $O(n)$ to remove its last node, because it must find the node before it; a doubly linked list does it in $O(1)$. The [Linked lists](../dsa/linked-lists) chapter covers dummy nodes, cycle detection and merging.

## Stacks and queues

A **stack** (push, pop, peek) is last in, first out; a **queue** (enqueue or offer, dequeue or poll, peek) is first in, first out. Both are $O(1)$ per operation with either a linked list or an array.

- An array stack keeps a `top` index. An array queue is **circular**: keep `front` and `size`, put the next element at `(front + size) % capacity`, and advance `front` with `(front + 1) % capacity` on dequeue, so nothing is ever shifted.
- In Java, use `ArrayDeque` for both: `push`/`pop`/`peek` as a stack, `offer`/`poll`/`peek` as a queue. The old `Stack` class still works but is synchronized and slower.
- Applications: matching brackets (push openers; on a closer, the top must be the matching opener), evaluating postfix expressions, undo, and breadth-first search (queue). The [Stacks and queues](../dsa/stacks-and-queues) chapter has worked examples, and the [CS 3345 review](./cs-3345-data-structures) has the infix-to-postfix algorithm.

## Trees and binary search trees

Tree vocabulary: root, parent, child, leaf, sibling, **depth** (edges from the root) and **height** (edges on the longest path down to a leaf). A **binary search tree** keeps every key in a node's left subtree smaller than the node and every key in its right subtree larger, so an **inorder** traversal visits keys in sorted order.

<figure>
<svg viewBox="0 0 360 200" width="360" role="img" aria-label="Binary search tree. Root 45 has children 20 and 70. 20 has children 10 and 30. 70 has children 60 and 80. 30 has a left child 25.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <circle cx="180" cy="25" r="15"/><circle cx="100" cy="75" r="15"/><circle cx="260" cy="75" r="15"/>
    <circle cx="60" cy="125" r="15"/><circle cx="140" cy="125" r="15"/><circle cx="220" cy="125" r="15"/><circle cx="300" cy="125" r="15"/>
    <circle cx="120" cy="175" r="15"/>
    <path d="M167 33 L113 67 M193 33 L247 67 M91 87 L69 113 M109 87 L131 113 M251 87 L229 113 M269 87 L291 113 M134 139 L126 161"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="180" y="30">45</text><text x="100" y="80">20</text><text x="260" y="80">70</text>
    <text x="60" y="130">10</text><text x="140" y="130">30</text><text x="220" y="130">60</text><text x="300" y="130">80</text>
    <text x="120" y="180">25</text>
  </g>
</svg>
<figcaption>The BST built by inserting 45, 20, 70, 10, 30, 60, 80, 25. Its height is 3, along the path 45, 20, 30, 25.</figcaption>
</figure>

| Traversal | Order | For the tree above |
|---|---|---|
| Preorder | node, left, right | 45 20 10 30 25 70 60 80 |
| Inorder | left, node, right | 10 20 25 30 45 60 70 80 |
| Postorder | left, right, node | 10 25 30 20 60 80 70 45 |
| Level order | by depth, using a queue | 45 20 70 10 30 60 80 25 |

Search, insert and delete follow one path, so they cost $O(h)$: $O(\log n)$ in a balanced tree, $O(n)$ in the worst case (inserting sorted keys builds a linked list). **Deletion**: a leaf is removed; a node with one child is replaced by that child; a node with two children copies in its **inorder successor** (the smallest key in its right subtree) and that successor is deleted from the right subtree. In Java, a generic BST is declared `class BST<T extends Comparable<T>>` and compares with `a.compareTo(b)`. See [Trees and binary search trees](../dsa/trees).

## Hash tables

A hash table turns a key into an array index, typically `Math.abs(key.hashCode() % capacity)` or a bit mask. Two keys landing in the same slot is a **collision**.

- **Separate chaining** keeps a list in each slot. Java's `HashMap` does this (and converts long chains into small trees).
- **Open addressing** stores keys in the array itself and probes for a free slot (linear probing tries the next slot). Details are on the [CS 3345 page](./cs-3345-data-structures).
- The **load factor** is $\lambda = n/\text{capacity}$. When it passes a threshold (0.75 for `HashMap`), the table doubles and every key is rehashed: an $O(n)$ step that keeps the average cost $O(1)$ per operation.
- Operations are $O(1)$ on average and $O(n)$ in the worst case, when every key collides. A good `hashCode` spreads keys evenly and is consistent with `equals`.

## Graphs

A graph is a set of vertices joined by edges, directed or undirected, weighted or not. Store it as an **adjacency matrix** ($O(V^2)$ space, $O(1)$ edge test) or **adjacency lists** ($O(V + E)$ space, the usual choice, `Map<String, List<String>>` in Java).

- **Breadth-first search** uses a queue and visits vertices in order of distance from the start, so it finds shortest paths in unweighted graphs.
- **Depth-first search** uses recursion (or an explicit stack) and goes as deep as possible before backing up. It detects cycles and finds connected components.
- Both run in $O(V + E)$ with adjacency lists. Mark a vertex as visited when it is first discovered, or it may be queued twice.

<figure>
<svg viewBox="0 0 360 175" width="360" role="img" aria-label="Undirected graph with vertices A to F. Edges: A-B, A-C, B-D, B-E, C-F, E-F.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <circle cx="40" cy="90" r="15"/><circle cx="140" cy="40" r="15"/><circle cx="140" cy="140" r="15"/>
    <circle cx="250" cy="30" r="15"/><circle cx="250" cy="100" r="15"/><circle cx="320" cy="150" r="15"/>
    <path d="M53 83 L127 47 M53 97 L127 133 M155 39 L235 31 M153 47 L237 93 M155 141 L305 149 M262 109 L308 141"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="40" y="95">A</text><text x="140" y="45">B</text><text x="140" y="145">C</text>
    <text x="250" y="35">D</text><text x="250" y="105">E</text><text x="320" y="155">F</text>
  </g>
</svg>
<figcaption>With neighbors visited in alphabetical order, BFS from A visits A, B, C, D, E, F and recursive DFS from A visits A, B, D, E, F, C.</figcaption>
</figure>

## Algorithm analysis

Big-O describes how running time grows with input size, ignoring constants and lower-order terms. The [Big-O chapter](../dsa/big-o) teaches how to read it off code. The common classes, fastest first: $O(1)$, $O(\log n)$, $O(n)$, $O(n \log n)$, $O(n^2)$, $O(2^n)$.

- Sequential blocks add; nested loops multiply when the inner bound does not depend on the outer variable.
- A loop whose counter doubles or halves runs $O(\log n)$ times.
- The inner loop `for (int j = i; j < n; j++)` inside `for (int i = 0; i < n; i++)` runs $n + (n-1) + \cdots + 1 = n(n+1)/2$ times: still $O(n^2)$.
- Hidden costs count: `list.add(0, x)` on an `ArrayList` is $O(n)$, `s += c` on a `String` is $O(n)$, and `list.contains(x)` is $O(n)$.

## Common exam mistakes

- **Comparing strings or boxed numbers with `==`.** Use `.equals()`.
- **Expecting a method to reassign the caller's variable.** Java passes references by value; only mutation through the reference is visible.
- **Confusing overloading with overriding.** Overloads are chosen by declared types at compile time; overrides by actual types at run time.
- **Forgetting that `super(...)` runs first**, so superclass constructor output appears before subclass output.
- **Thinking `finally` is skipped by a `return`.** It always runs.
- **Catching a superclass exception before its subclass** (a compile error), or forgetting to declare a checked exception.
- **Writing `List<Number> nums = new ArrayList<Integer>();`**, which does not compile, or `new T[n]`.
- **Overriding `equals` without `hashCode`.**
- **Losing the rest of a linked list** by reassigning `cur.next` before saving it.
- **Calling BST operations $O(\log n)$ without saying "if balanced".**
- **Forgetting the wraparound** in a circular queue.
- **Marking BFS vertices as visited when dequeued** rather than when enqueued, which can enqueue a vertex several times.

## Explain it simply

CS 2336 teaches Java and then uses it to build the containers programs keep data in. In Java, a variable holding an object is really holding a ticket to it, which is why two tickets can point to the same object and why `==` asks "same ticket?" rather than "same contents?". Inheritance lets one class build on another, and the object itself, not the ticket's label, decides which version of a method runs. The data structures are different ways of organizing the same items: a linked list is a chain of hand-holding people, a stack is a pile of plates, a queue is a line, a binary search tree is a sorted family tree you can search by halves, a hash table is a coat check, and a graph is a map of who connects to whom. Big-O is how you compare them: how much slower each gets as the pile grows.

## Practice questions

A practice exam in the style of the CS 2336 final: mostly traces and "what is the output", with a few short answers.

1. What does this print?
   ```java
   String a = "hello";
   String b = "hello";
   String c = new String("hello");
   System.out.println((a == b) + " " + (a == c) + " " + a.equals(c));
   ```
2. With `Integer x = 127, y = 127, p = 128, q = 128;`, what are `x == y`, `p == q` and `p.equals(q)`?
3. What does this print?
   ```java
   static void change(int[] arr, int n, StringBuilder sb) {
       arr[0] = 99;
       n = 99;
       sb.append("!");
       sb = new StringBuilder("new");
   }
   // in main:
   int[] a = {1, 2};
   int n = 1;
   StringBuilder s = new StringBuilder("hi");
   change(a, n, s);
   System.out.println(a[0] + " " + n + " " + s);
   ```
4. What does this print?
   ```java
   class Animal { String sound() { return "..."; } }
   class Dog extends Animal { @Override String sound() { return "woof"; } }
   class Vet {
       static String check(Animal a) { return "animal " + a.sound(); }
       static String check(Dog d) { return "dog " + d.sound(); }
   }
   // in main:
   Animal pet = new Dog();
   System.out.println(Vet.check(pet));
   ```
5. What does `new B()` print?
   ```java
   class A { A() { System.out.print("A"); } }
   class B extends A {
       B() { this(5); System.out.print("B"); }
       B(int x) { System.out.print("b" + x); }
   }
   ```
6. What does `System.out.println(test());` print?
   ```java
   static int test() {
       try { System.out.print("try "); throw new IllegalStateException(); }
       catch (RuntimeException e) { System.out.print("catch "); return 1; }
       finally { System.out.print("finally "); }
   }
   ```
7. Which of these exceptions are checked: `IOException`, `NullPointerException`, `FileNotFoundException`, `ArrayIndexOutOfBoundsException`, `IllegalArgumentException`? Why does a `catch (Exception e)` clause followed by `catch (IOException e)` fail to compile?
8. Which lines compile? (a) `List<Object> lo = new ArrayList<String>();` (b) `List<? extends Number> ln = new ArrayList<Integer>();` (c) `ln.add(5);` with `ln` from (b) (d) `List<int> li;` (e) inside `class Box<T>`, `T[] arr = new T[10];`
9. Give a tight Big-O bound for each: (a) `for (i = 0; i < n; i++) for (j = i; j < n; j++) sum++;` (b) `for (i = n; i > 0; i /= 2) for (j = 0; j < n; j++) sum++;` (c) calling `list.add(0, x)` $n$ times on an empty `ArrayList`, and the same with `addFirst` on a `LinkedList`.
10. On an empty stack: push 1, push 2, pop, push 3, push 4, pop, pop, push 5. What do the pops return, and what is left (bottom to top)?
11. A circular array queue has capacity 4, a `front` index starting at 0 and a `size`. Enqueue A, B, C; dequeue twice; enqueue D, E, F. Show the array, `front` and `size`. What does the next dequeue return?
12. Use a stack to check `{[()()]}` and `([)]` for balanced brackets. Where does the second one fail?
13. What does the list starting at `head` contain afterward?
    ```java
    Node head = new Node(1, new Node(2, new Node(3, null)));
    Node cur = head;
    while (cur.next != null) cur = cur.next;
    cur.next = new Node(4, null);
    head = head.next;
    head.next.next = null;
    ```
14. Write an iterative method that reverses a singly linked list, and give its time and space cost.
15. Insert 45, 20, 70, 10, 30, 60, 80, 25 into an empty BST. Give the preorder, inorder, postorder and level-order traversals and the height. Then delete 20 using the inorder successor and give the new preorder.
16. A hash table with 7 slots uses separate chaining and $h(k) = k \bmod 7$. Insert 15, 22, 8, 29, 10, 3. Show the chains and the load factor. What is wrong with these keys for this table?
17. A class overrides `equals` but not `hashCode`. What goes wrong when you put objects of it in a `HashSet`?
18. For the graph in the figure, with neighbors in alphabetical order, give the BFS and recursive DFS orders from A.
19. What does `rev("java")` return, where `static String rev(String s) { if (s.length() <= 1) return s; return rev(s.substring(1)) + s.charAt(0); }`? How much stack space does it use?

::: details Answers
1. `true false true`. The two literals are the same interned object; `new String` creates a different object with equal contents.
2. `true`, `false` on a standard JVM (128 is outside the guaranteed cache of $-128$ to 127, so two different `Integer` objects are created), and `true`.
3. `99 1 hi!`. The array and the `StringBuilder` are mutated through copies of their references; `n` is a copy of a primitive; reassigning `sb` inside the method does not affect `s`.
4. `animal woof`. The overload is chosen at compile time from the declared type `Animal`, so `check(Animal)` runs. Inside it, `a.sound()` is an overridden method, chosen at run time from the actual `Dog` object.
5. `Ab5B`. `B()` calls `this(5)`; `B(int)` starts with the implicit `super()`, which prints `A`; then `B(int)` prints `b5`; then the rest of `B()` prints `B`.
6. `try catch finally 1`. The `catch` handles the exception and schedules the return of 1, the `finally` block runs before the method actually returns, and then `println` prints the 1.
7. Checked: `IOException` and `FileNotFoundException`. The other three extend `RuntimeException`. `FileNotFoundException` is a subclass of `IOException`, which is a subclass of `Exception`, so after `catch (Exception e)` the `IOException` clause can never run; the compiler rejects unreachable catch clauses.
8. (a) No: generics are invariant. (b) Yes. (c) No: the list might really be a `List<Double>`, so adding is not type safe. (d) No: type arguments must be reference types (`List<Integer>`). (e) No: after erasure the runtime type of `T` is unknown.
9. (a) $n + (n-1) + \cdots + 1 = n(n+1)/2$, so $O(n^2)$. (b) The outer loop runs about $\log_2 n$ times and the inner loop $n$ times each: $O(n \log n)$. (c) Each `add(0, x)` shifts every element, costing $0 + 1 + \cdots + (n-1)$ shifts: $O(n^2)$. `addFirst` on a linked list is $O(1)$, so $O(n)$ in total.
10. The pops return 2, 4, 3. The stack holds 1, 5 (bottom to top).
11. A, B, C go to slots 0, 1, 2. Two dequeues remove A and B: `front` = 2, `size` = 1. D goes to $(2 + 1) \bmod 4 = 3$, E to $(2 + 2) \bmod 4 = 0$, F to $(2 + 3) \bmod 4 = 1$. The array is `[E, F, C, D]` with `front` = 2 and `size` = 4 (full). The next dequeue returns C.
12. `{[()()]}`: push `{`, `[`, `(`; `)` matches `(`; push `(`; `)` matches; `]` matches `[`; `}` matches `{`; the stack ends empty, so it is balanced. `([)]`: push `(` and `[`; then `)` arrives but the top is `[`, a mismatch, so it is not balanced.
13. 2, 3. The loop finds node 3 and appends 4, giving 1, 2, 3, 4. Then `head` moves to node 2, and `head.next.next = null` cuts the link from node 3 to node 4.
14. Use the `reverse` method in the linked list section: walk the list once, saving `next`, pointing `cur.next` back at `prev`, and advancing. At the end, `head = prev`. Time $O(n)$, extra space $O(1)$.
15. Preorder 45 20 10 30 25 70 60 80; inorder 10 20 25 30 45 60 70 80; postorder 10 25 30 20 60 80 70 45; level order 45 20 70 10 30 60 80 25; height 3. Deleting 20 (two children): its successor is 25, the smallest key in its right subtree. Copy 25 into that node and delete the leaf 25. New preorder: 45 25 10 30 70 60 80.
16. Slot 1: 15, 22, 8, 29 (all are $\equiv 1 \pmod 7$). Slot 3: 10, 3. The load factor is $6/7 \approx 0.86$. The keys all share residues, so four of six collide in one chain and lookups there are linear; a good hash function, or a table size that does not interact with a pattern in the keys, spreads them out.
17. Two equal objects will usually have different hash codes (inherited from `Object`, based on identity), so they land in different buckets. `contains` looks in the wrong bucket and returns false, and the set can hold "duplicates" that are equal by `equals`.
18. BFS: A, B, C, D, E, F (A's neighbors B and C, then B's new neighbors D and E, then C's new neighbor F). DFS: A, B, D, E, F, C (from B go to D, a dead end; back to B, go to E, then F, then from F to C).
19. `"avaj"`. `rev("java") = rev("ava") + 'j' = (rev("va") + 'a') + 'j' = (("a" + 'v') + 'a') + 'j'`. It makes $n$ nested calls, so $O(n)$ stack frames (plus $O(n^2)$ time for all the substring copies).
:::

```python
from collections import deque


class BSTNode2336:
    def __init__(self, key):
        self.key, self.left, self.right = key, None, None


def bst_insert_2336(root, key):
    if root is None:
        return BSTNode2336(key)
    if key < root.key:
        root.left = bst_insert_2336(root.left, key)
    else:
        root.right = bst_insert_2336(root.right, key)
    return root


def bst_delete_2336(root, key):
    if root is None:
        return None
    if key < root.key:
        root.left = bst_delete_2336(root.left, key)
    elif key > root.key:
        root.right = bst_delete_2336(root.right, key)
    elif root.left and root.right:                 # two children: copy the inorder successor
        succ = root.right
        while succ.left:
            succ = succ.left
        root.key = succ.key
        root.right = bst_delete_2336(root.right, succ.key)
    else:
        return root.left or root.right
    return root


def preorder_2336(t):
    return [] if t is None else [t.key] + preorder_2336(t.left) + preorder_2336(t.right)


def inorder_2336(t):
    return [] if t is None else inorder_2336(t.left) + [t.key] + inorder_2336(t.right)


def postorder_2336(t):
    return [] if t is None else postorder_2336(t.left) + postorder_2336(t.right) + [t.key]


def level_order_2336(t):
    out, q = [], deque([t])
    while q:
        node = q.popleft()
        out.append(node.key)
        q.extend(c for c in (node.left, node.right) if c)
    return out


def height_2336(t):
    return -1 if t is None else 1 + max(height_2336(t.left), height_2336(t.right))


GRAPH_2336 = {"A": ["B", "C"], "B": ["A", "D", "E"], "C": ["A", "F"],
              "D": ["B"], "E": ["B", "F"], "F": ["C", "E"]}


def bfs_2336(g, s):
    seen, order, q = {s}, [], deque([s])
    while q:
        u = q.popleft()
        order.append(u)
        for v in g[u]:
            if v not in seen:                      # mark on discovery
                seen.add(v)
                q.append(v)
    return order


def dfs_2336(g, u, seen=None):
    seen = set() if seen is None else seen
    seen.add(u)
    order = [u]
    for v in g[u]:
        if v not in seen:
            order += dfs_2336(g, v, seen)
    return order


def balanced_2336(s):
    pairs, stack = {")": "(", "]": "[", "}": "{"}, []
    for ch in s:
        if ch in "([{":
            stack.append(ch)
        elif not stack or stack.pop() != pairs[ch]:
            return False
    return not stack


def test_cs2336_practice_answers():
    stack, popped = [], []
    for op in ["push 1", "push 2", "pop", "push 3", "push 4", "pop", "pop", "push 5"]:
        if op == "pop":
            popped.append(stack.pop())
        else:
            stack.append(int(op.split()[1]))
    assert popped == [2, 4, 3] and stack == [1, 5]
    cap, arr, front, size = 4, [None] * 4, 0, 0
    for x in "ABC":
        arr[(front + size) % cap], size = x, size + 1
    for _ in range(2):
        front, size = (front + 1) % cap, size - 1
    for x in "DEF":
        arr[(front + size) % cap], size = x, size + 1
    assert arr == ["E", "F", "C", "D"] and front == 2 and size == 4 and arr[front] == "C"
    assert balanced_2336("{[()()]}") and not balanced_2336("([)]")
    root = None
    for k in [45, 20, 70, 10, 30, 60, 80, 25]:
        root = bst_insert_2336(root, k)
    assert preorder_2336(root) == [45, 20, 10, 30, 25, 70, 60, 80]
    assert inorder_2336(root) == [10, 20, 25, 30, 45, 60, 70, 80]
    assert postorder_2336(root) == [10, 25, 30, 20, 60, 80, 70, 45]
    assert level_order_2336(root) == [45, 20, 70, 10, 30, 60, 80, 25] and height_2336(root) == 3
    root = bst_delete_2336(root, 20)
    assert preorder_2336(root) == [45, 25, 10, 30, 70, 60, 80]
    chains = {}
    for k in [15, 22, 8, 29, 10, 3]:
        chains.setdefault(k % 7, []).append(k)
    assert chains == {1: [15, 22, 8, 29], 3: [10, 3]}
    assert bfs_2336(GRAPH_2336, "A") == list("ABCDEF")
    assert dfs_2336(GRAPH_2336, "A") == list("ABDEFC")
    rev = lambda s: s if len(s) <= 1 else rev(s[1:]) + s[0]
    assert rev("java") == "avaj"
    assert sum(1 for i in range(50) for j in range(i, 50)) == 50 * 51 // 2
```

## Further reading

- [Introduction to Programming in Java booksite](https://introcs.cs.princeton.edu/java/home/) by Robert Sedgewick and Kevin Wayne. Free lecture notes and code on Java, recursion, objects and the basic data structures.
- [Algorithms, 4th edition booksite](https://algs4.cs.princeton.edu/home/) by Robert Sedgewick and Kevin Wayne. Free Java implementations of stacks, queues, BSTs, hash tables and graph search, with the analysis.
- [Open Data Structures (Java edition)](https://opendatastructures.org/) by Pat Morin (Creative Commons). Free; array-based lists, linked lists, hash tables and BSTs implemented and analyzed.
- [The Java Tutorials](https://docs.oracle.com/javase/tutorial/) by Oracle. Free official tutorials on classes, inheritance, interfaces, exceptions, generics and the collections framework.
- [UT Dallas undergraduate catalog: CS 2336](https://catalog.utdallas.edu/2025/undergraduate/courses/cs2336). The official course description.
