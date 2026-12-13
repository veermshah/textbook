---
title: "CS 1337 Computer Science I (UT Dallas): exam review"
description: "UT Dallas CS 1337 exam review in C++: arrays, searching and sorting, pointers, C-strings, classes, copy semantics, inheritance, recursion and linked lists."
seoTitle: "CS 1337 Computer Science I (UT Dallas): exam review"
---

# CS 1337 Computer Science I (UT Dallas): exam review

## Where this fits

CS 1337 *Computer Science I* (also COSC 1337 and CE 1337) is the second programming course at UT Dallas, after CS 1436. The catalog description: a review of control structures and data types with emphasis on structured data types, object-oriented programming with classes and basic object-oriented design, basic algorithm analysis, searching and sorting, and an introduction to software engineering, all in C/C++. Public syllabi use Gaddis's *Starting Out with C++: From Control Structures through Objects* with zyBooks labs, and follow roughly this order: files and arrays, searching and sorting, pointers, C-strings and the `string` class, structures, classes and constructors, copy constructors and operator overloading, inheritance and polymorphism, exceptions, recursion and linked lists. Students are also registered for a separate exam section, and exams are typically code tracing plus short code writing.

This page is a finals-week review. Most of the material is about what C++ does in memory, which is exactly what traces test. The object-oriented ideas are taught in depth in [Software engineering and object-oriented design](../systems-and-theory/software-engineering). The next course, [CS 2336](./cs-2336-computer-science-ii), repeats the object-oriented material in Java and moves on to data structures.

| Course topic | Where it is taught in depth |
|---|---|
| Arrays, vectors, strings | [Arrays, strings and hashing](../dsa/arrays-and-hashing) |
| Searching and sorting | [Binary search](../dsa/binary-search), [Sorting](../dsa/sorting) |
| Basic algorithm analysis | [Big-O and complexity analysis](../dsa/big-o) |
| Pointers, the stack and the heap, C strings | [Systems programming in Unix](../systems-and-theory/systems-programming); C++ specifics on this page |
| Aliasing, shallow and deep copies | [References, copies and mutation](../python/references-and-copies) (the same idea in Python); the rule of three on this page |
| Classes, inheritance, polymorphism, UML | [Software engineering and object-oriented design](../systems-and-theory/software-engineering) |
| Recursion | [Recursion and the call stack](../dsa/recursion) |
| Linked lists | [Linked lists](../dsa/linked-lists) |

## C++ basics that traces test

- **Integer division truncates toward zero.** `7 / 2` is 3 and `-7 / 2` is $-3$. The remainder takes the sign of the left operand: `-7 % 3` is $-1$. (Python floors instead: `-7 // 2` is $-4$ and `-7 % 3` is 2.) If either operand is a `double`, the division is real: `7.0 / 2` is 3.5.
- **Assigning a `double` to an `int` truncates**, and `static_cast<double>(a) / b` forces real division.
- **Post-increment returns the old value**, pre-increment the new one: after `int a = 5; int b = a++; int c = ++a;` the values are a = 7, b = 5, c = 7. Never modify the same variable twice in one expression.
- **`&&` and `||` short-circuit**: the right side is not evaluated if the left side decides the result. That is why `if (i < n && a[i] > 0)` is safe.
- **`switch` falls through** to the next `case` unless you `break`.
- **Pass by value** copies the argument; **pass by reference** (`int &b`) makes the parameter another name for the caller's variable. Pass large objects by `const` reference to avoid the copy without allowing changes.
- **Function overloading** picks a function by its parameter types; the return type alone cannot distinguish two overloads.

**Files.** Read with an `ifstream` and write with an `ofstream`; check that the file opened before using it. The idiom `while (fin >> x)` stops cleanly at the end of the file or on bad input. Mixing `cin >> n` with `getline` skips a line unless you discard the leftover newline with `cin.ignore()`.

## Arrays, searching and sorting

An array has a fixed size and no bounds checking: `a[10]` on a 10-element array is undefined behavior, not an error. An array passed to a function decays to a pointer to its first element, so the function cannot learn the size and must receive it as a separate parameter. A two-dimensional array parameter must state every dimension except the first, as in `int grid[][COLS]`. A `vector` knows its size, grows with `push_back`, and checks bounds with `.at(i)`.

**Linear search** checks each element: at most $n$ comparisons, works on unsorted data. **Binary search** on a sorted array compares with the middle element and discards half: at most $\lfloor \log_2 n \rfloor + 1$ comparisons, so 10 for 1000 elements and 20 for a million. The [Binary search](../dsa/binary-search) chapter covers the boundary cases.

```cpp
int binarySearch(const int a[], int n, int target) {
    int low = 0, high = n - 1;
    while (low <= high) {
        int mid = (low + high) / 2;
        if (a[mid] == target) return mid;
        if (a[mid] < target) low = mid + 1;
        else high = mid - 1;
    }
    return -1;                      // not found
}
```

Gaddis's two sorts, both $O(n^2)$:

- **Bubble sort** compares neighbors and swaps those out of order. Each pass carries the largest remaining value to the end. Stop when a pass makes no swaps, so already sorted input takes one pass ($O(n)$).
- **Selection sort** finds the smallest remaining value and swaps it into the next position. It always makes $n(n-1)/2$ comparisons but at most $n - 1$ swaps, which matters when swaps are expensive.

The [Sorting](../dsa/sorting) chapter covers insertion sort, merge sort and quicksort, which CS 2336 and CS 3345 use.

## Pointers and dynamic memory

A pointer holds an address. `&x` is the address of `x`; `*p` is the value at the address in `p` (dereferencing). Arrays and pointers are closely tied: the array name is the address of element 0, and `a[i]` means `*(a + i)`. Adding 1 to a pointer moves it forward by one *element*, not one byte.

<figure>
<svg viewBox="0 0 340 160" width="340" role="img" aria-label="An int array arr with four cells holding 10, 20, 35 and 40. A pointer p in a separate box points to the third cell, arr[2].">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="120" y="40" width="200" height="34"/>
    <path d="M170 40 L170 74 M220 40 L220 74 M270 40 L270 74"/>
    <rect x="20" y="108" width="60" height="32"/>
    <path d="M80 124 L245 76 M238 82 L245 76 L236 75"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="145" y="30">arr[0]</text><text x="195" y="30">arr[1]</text><text x="245" y="30">arr[2]</text><text x="295" y="30">arr[3]</text>
    <text x="145" y="62">10</text><text x="195" y="62">20</text><text x="245" y="62">35</text><text x="295" y="62">40</text>
    <text x="50" y="129">p</text>
    <text x="60" y="30">array</text><text x="50" y="156">pointer</text>
  </g>
</svg>
<figcaption>After int *p = arr; p += 2; the pointer holds the address of arr[2]. Then *p and p[0] are arr[2], p[1] is arr[3], and *(p - 1) is arr[1].</figcaption>
</figure>

**Dynamic memory.** `new` allocates on the heap and returns a pointer; the memory lives until you `delete` it. Pair `new` with `delete` and `new[]` with `delete[]`. The classic bugs:

| Bug | What happens |
|---|---|
| **Memory leak**: losing the last pointer to heap memory | the memory is never freed |
| **Dangling pointer**: using memory after `delete`, or returning the address of a local variable | undefined behavior; the memory may hold anything |
| **Double delete**: freeing the same memory twice | undefined behavior, often a crash |
| `delete` on memory from `new[]` | undefined behavior |

Set a pointer to `nullptr` after deleting it so a later `delete` is harmless and a later use fails loudly.

**`const` and pointers.** Read the declaration right to left. `const int *p` is a pointer to a constant int: you cannot change `*p` but can move `p`. `int *const p` is a constant pointer: `p` cannot move but `*p` can change. `const int *const p` allows neither.

## C-strings and the string class

A C-string is a `char` array ending in the null character `'\0'`. `char s[] = "hi";` has size 3: two letters plus the terminator, so `sizeof(s)` is 3 and `strlen(s)` is 2. Always leave room for the terminator.

- `strlen`, `strcpy(dest, src)`, `strcat(dest, src)` and `strcmp(a, b)` come from `<cstring>`. `strcmp` returns 0 when the strings are *equal*, a negative number if `a` comes first and a positive number otherwise.
- `a == b` on two C-strings compares their *addresses*, not their contents. It is almost always a bug.
- `strcpy` and `strcat` do not check sizes; writing past the end of the buffer corrupts memory.
- `<cctype>` has `isdigit`, `isalpha`, `isspace`, `toupper` and `tolower` for single characters.

The `string` class removes most of these traps: it grows as needed, compares with `==` and `<`, concatenates with `+`, and has `length()`, `substr(pos, len)`, `find` (returning `string::npos` when absent) and `c_str()` to get a C-string back. `stoi` and `to_string` convert to and from numbers.

## Structures and classes

A `struct` groups related variables; a `class` adds behavior and access control. The only language difference is the default access: `struct` members are `public` by default, `class` members `private`. By convention, structs hold plain data.

```cpp
class Account {
public:
    Account() : balance(0.0) {}                      // default constructor
    explicit Account(double b) : balance(b) {}       // member initializer list
    ~Account() {}                                    // destructor
    double getBalance() const { return balance; }    // const: does not modify the object
    void deposit(double amt) { if (amt > 0) balance += amt; }
    static int count;                                // one copy shared by all objects
private:
    double balance;
};
```

- **Constructors** have the class name and no return type; they run when an object is created. If you write any constructor, the compiler no longer provides the default one.
- The **destructor** `~Account()` runs when the object is destroyed: at the end of its scope for a local, or at `delete` for a heap object. Locals are destroyed in the reverse order of construction.
- **Accessors** (getters) should be `const`; **mutators** (setters) validate their input. Keeping data `private` and exposing it through member functions is **encapsulation**.
- `this` is a pointer to the object a member function was called on.
- A **static** member belongs to the class, not to any object, and must be defined once outside the class. A static member function has no `this`.
- A **friend** function is not a member but may access private members.
- Large classes are split into a header (`Account.h`, the declaration, with include guards) and an implementation file (`Account.cpp`, using `Account::` to define members).
- **UML class diagrams** list the name, then attributes, then operations, with `+` for public, `-` for private and `#` for protected. **Aggregation** (has-a) means an object contains another; **inheritance** (is-a) is drawn with a hollow arrowhead toward the base class.

## Copy semantics: the rule of three

By default, copying an object copies each member. If a member is a pointer to heap memory, both objects end up pointing at the *same* memory: a **shallow copy**. When the first object is destroyed its destructor frees the memory, and the second object's destructor frees it again.

<figure>
<svg viewBox="0 0 360 175" width="360" role="img" aria-label="Left, shallow copy: objects a and b both point to one heap array. Right, deep copy: a and b each point to their own heap array.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="25" width="60" height="28"/><rect x="10" y="95" width="60" height="28"/><rect x="100" y="60" width="64" height="28"/>
    <path d="M70 39 L100 70 M91 67 L100 70 L97 61"/>
    <path d="M70 109 L100 80 M97 88 L100 80 L91 83"/>
    <rect x="190" y="25" width="60" height="28"/><rect x="190" y="95" width="60" height="28"/>
    <rect x="280" y="25" width="64" height="28"/><rect x="280" y="95" width="64" height="28"/>
    <path d="M250 39 L280 39 M273 35 L280 39 L273 43"/>
    <path d="M250 109 L280 109 M273 105 L280 109 L273 113"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="40" y="44">a</text><text x="40" y="114">b</text><text x="132" y="79">int[5]</text>
    <text x="220" y="44">a</text><text x="220" y="114">b</text><text x="312" y="44">int[5]</text><text x="312" y="114">int[5]</text>
    <text x="87" y="160">shallow copy</text><text x="267" y="160">deep copy</text>
  </g>
</svg>
<figcaption>With the default copy, a and b share one array, so a change through one shows through the other and both destructors free it. A copy constructor that allocates a new array gives each object its own.</figcaption>
</figure>

The **rule of three**: a class that needs a custom destructor (because it owns a resource) also needs a custom copy constructor and copy assignment operator.

```cpp
class Buffer {
public:
    explicit Buffer(int n) : size(n), data(new int[n]()) {}
    Buffer(const Buffer &other) : size(other.size), data(new int[other.size]) {   // deep copy
        for (int i = 0; i < size; i++) data[i] = other.data[i];
    }
    Buffer &operator=(const Buffer &other) {
        if (this != &other) {                     // guard against a = a
            delete[] data;
            size = other.size;
            data = new int[size];
            for (int i = 0; i < size; i++) data[i] = other.data[i];
        }
        return *this;                             // allows a = b = c
    }
    ~Buffer() { delete[] data; }
private:
    int size;
    int *data;
};
```

The copy constructor runs when an object is *created* from another (`Buffer b = a;`, `Buffer b(a);`, passing or returning by value). The assignment operator runs when an *existing* object is assigned (`b = a;`). The copy constructor's parameter must be a reference: passing by value would itself need a copy, recursing forever.

## Operator overloading

- Binary operators can be members (`Fraction operator+(const Fraction &rhs) const;`, where the left operand is `*this`) or non-members taking both operands.
- `<<` for output must be a non-member, usually a friend, because its left operand is the stream: `friend ostream &operator<<(ostream &out, const Fraction &f);`. Return the stream so calls chain.
- Prefix `++x` is `Fraction &operator++();` and returns the updated object. Postfix `x++` is `Fraction operator++(int);`; the unused `int` parameter only tells the compiler it is the postfix form, and it returns a copy of the old value.
- `operator[]` should return a reference so `v[i] = 5` works.

## Inheritance and polymorphism

A derived class inherits the members of its base class. `protected` members are visible to derived classes but not to outside code; `private` base members exist in the derived object but cannot be named by it.

- **Construction order**: the base class constructor runs first, then the derived one. Pass arguments to the base with the initializer list: `Circle(double r) : Shape("circle"), radius(r) {}`. **Destruction** runs in reverse: derived first, then base.
- **Redefining** a non-virtual function in a derived class hides the base version, but the call is chosen by the *static* (declared) type. **Overriding** a `virtual` function means the call is chosen by the *dynamic* (actual) type of the object, as long as the call goes through a pointer or reference. That is **polymorphism**.
- Mark overrides with `override` so the compiler catches signature mismatches.
- Assigning or passing a derived object *by value* into a base variable **slices** it: only the base part is copied, and virtual calls on the copy use the base version.
- A **pure virtual** function (`virtual double area() const = 0;`) makes the class **abstract**: it cannot be instantiated, and concrete derived classes must override it.
- A base class used polymorphically needs a **virtual destructor**, or `delete basePtr` on a derived object skips the derived destructor.

The [Software engineering and object-oriented design](../systems-and-theory/software-engineering) chapter explains when to use inheritance at all, and why composition is often the better choice.

## Exceptions and templates

`throw` raises an exception; the nearest enclosing `try` block whose `catch` matches the thrown type handles it, and control never returns to the line after the `throw`. Catch blocks are tried in order, so put derived exception classes before their bases, and catch class types by reference (`catch (const exception &e)`). Locals in the functions that are exited are destroyed on the way out (stack unwinding).

A **function template** writes one function for many types: `template <typename T> T maxOf(T a, T b) { return a > b ? a : b; }`. The compiler deduces `T` from the arguments, so `maxOf(3, 4.5)` fails to compile (is `T` an `int` or a `double`?) unless you write `maxOf<double>(3, 4.5)`. Class templates such as `vector<int>` work the same way.

## Recursion and linked lists

A recursive function needs a base case that stops the recursion and a recursive case that moves toward it. Each call gets its own stack frame with its own locals, which is why work done *after* the recursive call happens in reverse order. Trace recursion by writing each call on its own line with its arguments, then filling in return values bottom up. [Recursion and the call stack](../dsa/recursion) teaches this properly.

A singly linked list is a chain of nodes, each holding a value and a pointer to the next node; the list itself stores a pointer to the head.

```cpp
struct ListNode {
    int value;
    ListNode *next;
};

void insertSorted(ListNode *&head, int v) {          // head by reference: it may change
    ListNode *node = new ListNode{v, nullptr};
    if (head == nullptr || v < head->value) {         // new first node
        node->next = head;
        head = node;
        return;
    }
    ListNode *cur = head;
    while (cur->next != nullptr && cur->next->value < v)
        cur = cur->next;
    node->next = cur->next;                           // link the new node in before
    cur->next = node;                                 // breaking the old link
}

void removeValue(ListNode *&head, int v) {
    ListNode *prev = nullptr, *cur = head;
    while (cur != nullptr && cur->value != v) { prev = cur; cur = cur->next; }
    if (cur == nullptr) return;                       // not found
    if (prev == nullptr) head = cur->next;            // removing the head
    else prev->next = cur->next;
    delete cur;                                       // free the node after unlinking it
}
```

The list's destructor must walk the list and `delete` every node, saving `next` before deleting each one. Inserting or removing at the head is $O(1)$; finding a position is $O(n)$. The [Linked lists](../dsa/linked-lists) chapter covers reversal, cycles and the dummy-node trick.

## Common exam mistakes

- **Assuming `-7 / 2` is $-4$ or that `%` is never negative.** C++ truncates toward zero.
- **Reading a variable modified twice in one statement**, such as `x++ + ++x`. That is undefined behavior; exam traces avoid it, and so should you.
- **Forgetting the null terminator** when sizing a `char` array, or comparing C-strings with `==`.
- **Treating `strcmp(a, b)` as true when equal.** It returns 0, which is false.
- **Returning a pointer or reference to a local variable.** The local is gone when the function returns.
- **Mismatching `new[]` with `delete`**, or deleting through a base pointer without a virtual destructor.
- **Shallow copies of pointer members.** If a class has a destructor that frees memory, it needs a copy constructor and an assignment operator.
- **Forgetting `return *this` or the self-assignment check** in `operator=`.
- **Expecting virtual dispatch through an object variable.** Only pointers and references dispatch dynamically; a by-value copy is sliced.
- **Getting constructor and destructor order backward.** Base constructed first, destroyed last.
- **Losing the rest of a linked list** by overwriting `cur->next` before linking the new node to it.
- **Off-by-one errors in loops over arrays** (`i <= n` instead of `i < n`), and binary search loops that use `low < high` with `high = n - 1`.

## Explain it simply

CS 1337 is about knowing where your data lives. A variable is a labeled box; an array is a row of boxes; a pointer is a slip of paper with a box's address written on it. `new` rents a box from a warehouse, and `delete` gives it back, and most bugs come from losing the slip or returning a box twice. A class is a blueprint that bundles data with the actions allowed on it, and its constructor and destructor set it up and clean it up. Inheritance lets a new blueprint start from an old one, and a virtual function lets a general instruction ("draw yourself") do the right thing for each specific shape.

## Practice questions

A practice exam in the style of a CS 1337 final: traces first, then short answers. Assume `#include <iostream>`, `<cstring>` and `using namespace std;` where needed.

1. What does `cout << 7 / 2 << " " << -7 / 2 << " " << -7 % 3 << " " << 7.0 / 2;` print?
2. After `int a = 5; int b = a++; int c = ++a;`, what are `a`, `b` and `c`?
3. Given `void f(int a, int &b) { a++; b++; }` and `int x = 1, y = 1; f(x, y);`, what are `x` and `y`?
4. What does this print?
   ```cpp
   int arr[] = {10, 20, 30, 40};
   int *p = arr;
   p += 2;
   *p = 35;
   cout << *(p - 1) << " " << p[1] << " " << arr[2];
   ```
5. Find the bug in each: (a) `int *make() { int x = 5; return &x; }` (b) `int *p = new int[10]; delete p;` (c) `char name[5]; strcpy(name, "Alice");`
6. Given `char a[] = "hi"; char b[] = "hi";`, what are `sizeof(a)`, `strlen(a)` and the value of `a == b`? How should the strings be compared?
7. Binary search the sorted array `{3, 8, 15, 21, 30, 42, 57, 64, 77}` for 57 and then for 10, using the code above. List the indices of the middle elements examined each time.
8. What is the maximum number of comparisons for linear search and for binary search on 1000 sorted elements?
9. Show the array after each pass of bubble sort (stopping after a pass with no swaps) on `{5, 1, 4, 2, 8}`, and after each pass of selection sort on `{29, 10, 14, 37, 13}`.
10. What does this program print?
    ```cpp
    class A { public: A() { cout << "A"; } ~A() { cout << "a"; } };
    class B : public A { public: B() { cout << "B"; } ~B() { cout << "b"; } };
    int main() { B obj; cout << "-"; return 0; }
    ```
11. What does this print?
    ```cpp
    class Shape {
    public:
        virtual string name() const { return "shape"; }
        string kind() const { return "S"; }
    };
    class Circle : public Shape {
    public:
        string name() const override { return "circle"; }
        string kind() const { return "C"; }
    };
    // in main:
    Circle c;
    Shape *p = &c;
    Shape s = c;
    cout << p->name() << " " << p->kind() << " " << s.name();
    ```
12. A class `Buffer` allocates an array with `new[]` in its constructor and frees it in its destructor, but defines no copy constructor or assignment operator. What goes wrong with `Buffer a(5); Buffer b = a;` at the end of `main`? How do you fix it?
13. In `Buffer b = a;` and in `b = a;` (where `b` already exists), which special member function runs? Why must a copy constructor take its parameter by reference?
14. Write declarations for a `Fraction` class's `+` operator, its `<<` output operator, and its prefix and postfix `++`. Why can `<<` not be a member function?
15. What does `mystery(10)` return, where `int mystery(int n) { if (n <= 1) return 1; return n + mystery(n / 2); }`? What does `f(3)` print, where `void f(int n) { if (n == 0) return; cout << n; f(n - 1); cout << n; }`?
16. A sorted linked list holds 3, 7, 9. Show the list after `insertSorted(head, 5)` and then `removeValue(head, 7)`. In `insertSorted`, why is `head` passed by reference, and what goes wrong if the two lines `node->next = cur->next;` and `cur->next = node;` are swapped?
17. What does this print?
    ```cpp
    try { cout << "1"; throw 42; cout << "2"; }
    catch (string s) { cout << "3"; }
    catch (int e) { cout << "4"; }
    cout << "5";
    ```
18. Given `template <typename T> T maxOf(T a, T b) { return a > b ? a : b; }`, why does `maxOf(3, 4.5)` fail to compile, and how do you fix the call?
19. What is the difference between `const int *p` and `int *const p`? Which of `*p = 1;` and `p++;` compiles for each?

::: details Answers
1. `3 -3 -1 3.5`. Integer division truncates toward zero, the remainder takes the sign of the dividend ($-7 = 3 \cdot (-2) + (-1)$), and `7.0 / 2` is real division.
2. `a` is 7, `b` is 5 (the old value of `a`, after which `a` becomes 6), and `c` is 7 (`a` is incremented to 7 first).
3. `x` is 1 (the function changed its own copy) and `y` is 2 (`b` is another name for `y`).
4. `20 40 35`. `p` points at `arr[2]`, which becomes 35; `*(p - 1)` is `arr[1]` and `p[1]` is `arr[3]`.
5. (a) It returns the address of a local variable, which is destroyed when the function returns: a dangling pointer. (b) Memory from `new[]` must be freed with `delete[] p;`. (c) "Alice" needs 6 characters including `'\0'`, so `strcpy` writes past the end of the 5-character buffer.
6. `sizeof(a)` is 3 (two characters plus the terminator) and `strlen(a)` is 2. `a == b` compares the addresses of two different arrays, so it is false. Use `strcmp(a, b) == 0`, or `string` objects with `==`.
7. For 57: low 0, high 8, mid 4 (30 is smaller, so low = 5); mid 6 (57, found). Indices 4, 6. For 10: mid 4 (30, so high = 3); mid 1 (8, so low = 2); mid 2 (15, so high = 1); low is now greater than high, so it returns $-1$. Indices 4, 1, 2.
8. Linear search: 1000. Binary search: $\lfloor \log_2 1000 \rfloor + 1 = 10$.
9. Bubble sort: `{1, 4, 2, 5, 8}`, then `{1, 2, 4, 5, 8}`, then a third pass with no swaps, so it stops. Selection sort: `{10, 29, 14, 37, 13}`, `{10, 13, 14, 37, 29}`, `{10, 13, 14, 37, 29}` (14 is already in place), `{10, 13, 14, 29, 37}`.
10. `AB-ba`. The base constructor runs before the derived one; at the end of `main` the derived destructor runs before the base destructor.
11. `circle S shape`. `name` is virtual and called through a pointer, so the `Circle` version runs. `kind` is not virtual, so the pointer's declared type `Shape` decides. `s` is a sliced copy holding only a `Shape`, so `s.name()` is the base version.
12. `b` is a memberwise (shallow) copy, so `a.data` and `b.data` point to the same array. At the end of `main`, `b`'s destructor frees the array, then `a`'s destructor frees it again: a double delete, which is undefined behavior and usually a crash. Fix it with the rule of three: a copy constructor and copy assignment operator that allocate a new array and copy the elements (as in the `Buffer` code above), or disable copying.
13. `Buffer b = a;` creates a new object, so the copy constructor runs (despite the `=`). `b = a;` on an existing object runs the copy assignment operator. A by-value parameter would itself have to be copied by calling the copy constructor, which would need another copy, forever.
14. `Fraction operator+(const Fraction &rhs) const;` as a member; `friend ostream &operator<<(ostream &out, const Fraction &f);`; `Fraction &operator++();` for prefix; `Fraction operator++(int);` for postfix. A member operator's left operand is always the object itself, but in `cout << f` the left operand is the stream, a class you cannot add members to.
15. `mystery(10) = 10 + mystery(5) = 10 + 5 + mystery(2) = 15 + 2 + mystery(1) = 17 + 1 = 18`. `f(3)` prints `321123`: each call prints its `n` on the way down and again on the way back up.
16. After the insert: 3, 5, 7, 9 (the loop stops at 3 because the next value, 7, is not less than 5). After the removal: 3, 5, 9. `head` is a reference so the function can change the caller's head pointer when inserting at the front. If the lines are swapped, `cur->next` already points at the new node when `node->next = cur->next` runs, so the node points to itself and the rest of the list (7 and 9) is lost.
17. `145`. The `throw` skips printing 2; the `string` handler does not match an `int`; the `int` handler prints 4; execution continues after the `try`/`catch`.
18. Template deduction gets `int` from the first argument and `double` from the second, and `T` must be one type. Write `maxOf<double>(3, 4.5)` or `maxOf(3.0, 4.5)`.
19. `const int *p` points to a constant: `*p = 1;` fails, `p++;` compiles. `int *const p` is a constant pointer: `*p = 1;` compiles, `p++;` fails.
:::

```python
def cpp_div_mod_1337(a, b):
    """C++ integer division and remainder: truncate toward zero."""
    q = abs(a) // abs(b) * (1 if (a >= 0) == (b > 0) else -1)
    return q, a - b * q


def binary_search_trace_1337(a, target):
    low, high, mids = 0, len(a) - 1, []
    while low <= high:
        mid = (low + high) // 2
        mids.append(mid)
        if a[mid] == target:
            return mid, mids
        if a[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    return -1, mids


def bubble_passes_1337(a):
    a, passes = list(a), []
    while True:
        swapped = False
        for i in range(len(a) - 1):
            if a[i] > a[i + 1]:
                a[i], a[i + 1] = a[i + 1], a[i]
                swapped = True
        passes.append(list(a))
        if not swapped:
            return passes


def selection_passes_1337(a):
    a, passes = list(a), []
    for i in range(len(a) - 1):
        m = min(range(i, len(a)), key=a.__getitem__)
        a[i], a[m] = a[m], a[i]
        passes.append(list(a))
    return passes


def mystery_1337(n):
    return 1 if n <= 1 else n + mystery_1337(n // 2)


def f_trace_1337(n):
    return "" if n == 0 else str(n) + f_trace_1337(n - 1) + str(n)


def test_cs1337_practice_answers():
    assert cpp_div_mod_1337(7, 2) == (3, 1)
    assert cpp_div_mod_1337(-7, 2)[0] == -3 and cpp_div_mod_1337(-7, 3)[1] == -1
    arr = [10, 20, 30, 40]
    p = 2
    arr[p] = 35
    assert (arr[p - 1], arr[p + 1], arr[2]) == (20, 40, 35)
    data = [3, 8, 15, 21, 30, 42, 57, 64, 77]
    assert binary_search_trace_1337(data, 57) == (6, [4, 6])
    assert binary_search_trace_1337(data, 10) == (-1, [4, 1, 2])
    assert len(binary_search_trace_1337(list(range(1000)), 1000)[1]) <= 10
    assert bubble_passes_1337([5, 1, 4, 2, 8]) == [[1, 4, 2, 5, 8], [1, 2, 4, 5, 8], [1, 2, 4, 5, 8]]
    assert selection_passes_1337([29, 10, 14, 37, 13]) == [
        [10, 29, 14, 37, 13], [10, 13, 14, 37, 29], [10, 13, 14, 37, 29], [10, 13, 14, 29, 37]]
    assert mystery_1337(10) == 18 and f_trace_1337(3) == "321123"
```

## Further reading

- [learncpp.com](https://www.learncpp.com/). A free, thorough and current C++ tutorial; its chapters on pointers, classes, the rule of three, operator overloading, inheritance and virtual functions match this course.
- [cppreference.com](https://en.cppreference.com/) (CC BY-SA). The reference for the standard library, including `<cstring>`, `<cctype>`, `string` and `vector`.
- [Stanford CS106B lecture materials](https://web.stanford.edu/class/cs106b/). Free C++ lecture notes on recursion, pointers, dynamic memory and linked lists at the same level.
- [Open Data Structures (C++ edition)](https://opendatastructures.org/) by Pat Morin (Creative Commons). For the linked list and array material, and a preview of CS 3345.
- [UT Dallas undergraduate catalog: CS 1337](https://catalog.utdallas.edu/2025/undergraduate/courses/cs1337). The official course description.
