---
title: "Course map: where each course lives in this book"
description: "Study guide map for UT Dallas CS courses: every graduate and undergraduate course this book covers, with the chapters that teach each one."
seoTitle: "UT Dallas CS courses: study guide map by course"
---

# Course map: where each course lives in this book

## Where this fits

This book is organized by subject, not by course, so one course's material is usually spread over several chapters, and one chapter often serves several courses. This page is the index in the other direction: pick a course and find where its topics are taught.

Every course listed here also has its own page in this section. The graduate pages map each course topic to a chapter and teach the course-specific material that no other chapter covers, such as parsing for a compiler course or B+ trees for a database course. The undergraduate pages are exam reviews: the definitions to know, the calculations to do by hand, and practice problems with worked answers, each linked back to the chapters that teach the ideas. Course numbers and titles are from the UT Dallas computer science catalog; topic lists follow the public course descriptions.

<figure>
<svg viewBox="0 0 360 200" width="360" role="img" aria-label="Two layers. On the left, course pages. On the right, subject chapters. Lines run from each course page to several chapters, and several courses share some chapters.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="30" width="110" height="34"/><rect x="10" y="83" width="110" height="34"/><rect x="10" y="136" width="110" height="34"/>
    <rect x="240" y="20" width="110" height="34"/><rect x="240" y="70" width="110" height="34"/><rect x="240" y="120" width="110" height="34"/><rect x="240" y="166" width="110" height="28"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1">
    <path d="M120 47 L240 37 M120 47 L240 87 M120 100 L240 87 M120 100 L240 137 M120 153 L240 137 M120 153 L240 180"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="65" y="18">course pages</text><text x="295" y="12">subject chapters</text>
    <text x="65" y="52">CS 6375</text><text x="65" y="105">CS 6301</text><text x="65" y="158">CS 6384</text>
    <text x="295" y="42">ML chapters</text><text x="295" y="92">deep learning</text><text x="295" y="142">computer vision</text><text x="295" y="185">course extras</text>
  </g>
</svg>
<figcaption>Courses and chapters are a many-to-many map. A course page links out to the chapters that teach its topics, and holds only the extras that no chapter covers.</figcaption>
</figure>

## Graduate courses

| Course | Main chapters | Taught only on the course page |
|---|---|---|
| [CS 6301: Deep Learning (special topics)](./cs-6301-deep-learning) | [Neural networks and backpropagation](../deep-learning/backpropagation), [Optimizers, initialization, normalization and regularization](../deep-learning/training-techniques), [CNNs, RNNs and attention](../deep-learning/architectures), [Transformers in detail](../llms/transformers), [Generative models](../deep-learning/generative-models) | Nothing; the page is a reading order |
| [CS 6313: Statistical Methods for Data Science](./cs-6313-statistical-methods) | [Probability](../math/probability), [Statistics](../math/statistics), [Linear and logistic regression](../ml/linear-models) | Inference for regression, ANOVA, R |
| [CS 6320: Natural Language Processing](./cs-6320-natural-language-processing) | [Pre-transformer NLP](../nlp/pre-transformer-nlp), [Transformers in detail](../llms/transformers), [Tokenization, pretraining and scaling](../llms/tokenization-and-pretraining) | Constituency and dependency parsing |
| [CS 6350: Big Data Management and Analytics](./cs-6350-big-data) | [System design fundamentals](../system-design/fundamentals), [SQL in practice](../system-design/sql-in-practice) | HDFS, MapReduce, Spark, stream processing |
| [CS 6353: Compiler Construction](./cs-6353-compiler-construction) | [Automata and computability](../systems-and-theory/automata-theory), [Programming language paradigms](../systems-and-theory/programming-language-paradigms) | The whole compiler pipeline |
| [CS 6360: Database Design](./cs-6360-database-design) | [SQL in practice](../system-design/sql-in-practice), [Trees and binary search trees](../dsa/trees) | ER modeling, relational algebra, normalization, B+ trees, transactions, recovery |
| [CS 6363: Design and Analysis of Computer Algorithms](./cs-6363-algorithms) | [Big-O and complexity analysis](../dsa/big-o), [Discrete math and proofs](../math/discrete-math), [Dynamic programming](../dsa/dynamic-programming), [Greedy algorithms and intervals](../dsa/greedy-and-intervals), [Graphs: shortest paths, ordering and connectivity](../dsa/graph-algorithms) | Proving bounds, amortized analysis, network flow, NP-completeness |
| [CS 6364: Artificial Intelligence](./cs-6364-artificial-intelligence) | [Graphs: BFS, DFS and grids](../dsa/graph-traversal), [Backtracking](../dsa/backtracking), [Markov decision processes](../reinforcement-learning/mdps) | A*, game search, CSPs, logic, Bayesian networks |
| [CS 6375: Machine Learning](./cs-6375-machine-learning) | The [machine learning chapters](../ml/supervised-learning), [Neural networks and backpropagation](../deep-learning/backpropagation) | Learning theory, why AdaBoost works, the EM derivation |
| [CS 6384: Computer Vision](./cs-6384-computer-vision) | [CNNs, detection and segmentation](../computer-vision/cnns-detection-and-segmentation), [Vision transformers and CLIP](../computer-vision/vision-transformers-and-clip) | Camera models, homographies, stereo, optical flow |

## Undergraduate courses

Each undergraduate course has an exam-review page, linked from the course name below. The ideas themselves are taught in the [Systems and theory](../systems-and-theory/computer-architecture-and-digital-logic) chapters and in the foundational chapters on math and algorithms; read those first, then drill on the review page.

| Course (exam review) | Where it is taught |
|---|---|
| [CS 1337 Computer Science I](./cs-1337-computer-science-i) | [Software engineering and object-oriented design](../systems-and-theory/software-engineering), [Recursion and the call stack](../dsa/recursion) |
| [CS 2305 Discrete Mathematics for Computing I](./cs-2305-discrete-math-i) | [Discrete math and proofs](../math/discrete-math) |
| [CS 2336 Computer Science II](./cs-2336-computer-science-ii) | [Software engineering and object-oriented design](../systems-and-theory/software-engineering), [Recursion and the call stack](../dsa/recursion) |
| [CS 2340 Computer Architecture](./cs-2340-computer-architecture) | [Computer architecture and digital logic](../systems-and-theory/computer-architecture-and-digital-logic) |
| [CS 3305 Discrete Mathematics for Computing II](./cs-3305-discrete-math-ii) | [Discrete math and proofs](../math/discrete-math), [Automata and computability](../systems-and-theory/automata-theory) |
| [CS 3341 Probability and Statistics in Computer Science and Software Engineering](./cs-3341-probability-and-statistics) | [Probability](../math/probability), [Statistics](../math/statistics) |
| [CS 3345 Data Structures and Foundations of Algorithmic Analysis](./cs-3345-data-structures) | The [data structures and algorithms chapters](../dsa/big-o), from Big-O through graphs |
| [CS 3354 Software Engineering](./cs-3354-software-engineering) | [Software engineering and object-oriented design](../systems-and-theory/software-engineering), [Testing strategy and verification](../software-engineering/testing-and-verification) |
| [CS 3377 Systems Programming in Unix and Other Environments](./cs-3377-systems-programming) | [Systems programming in Unix](../systems-and-theory/systems-programming) |
| [CS 4337 Programming Language Paradigms](./cs-4337-programming-language-paradigms) | [Programming language paradigms](../systems-and-theory/programming-language-paradigms) |
| [CS 4341 Digital Logic and Computer Design](./cs-4341-digital-logic) | [Computer architecture and digital logic](../systems-and-theory/computer-architecture-and-digital-logic) |
| [CS 4347 Database Systems](./cs-4347-database-systems) | [SQL in practice](../system-design/sql-in-practice), [CS 6360: Database Design](./cs-6360-database-design) |
| [CS 4348 Operating Systems Concepts](./cs-4348-operating-systems) | [Operating systems](../systems-and-theory/operating-systems), [Threads, processes and shared state](../concurrency-networking/threads-and-processes), [Locks, races and deadlocks](../concurrency-networking/locks-races-deadlocks) |
| [CS 4349 Advanced Algorithm Design and Analysis](./cs-4349-advanced-algorithms) | [Dynamic programming](../dsa/dynamic-programming), [Greedy algorithms and intervals](../dsa/greedy-and-intervals), [CS 6363](./cs-6363-algorithms) |
| [CS 4375 Introduction to Machine Learning](./cs-4375-machine-learning) | The [machine learning chapters](../ml/supervised-learning) |
| [CS 4384 Automata Theory](./cs-4384-automata-theory) | [Automata and computability](../systems-and-theory/automata-theory) |
| [CS 4390 Computer Networks](./cs-4390-computer-networks) | [TCP/IP, UDP and DNS](../concurrency-networking/tcp-ip-and-dns), [HTTP and TLS](../concurrency-networking/http-and-tls) |

## How to use this map

- **Studying for a course.** Start from its course page, read the linked chapters in the order the page suggests, then the page's own sections.
- **Reviewing after a course.** Work the practice questions at the end of each linked chapter; they are written to test understanding rather than recall.
- **Seeing connections.** Chapters that appear under several courses are the load-bearing ones. Dynamic programming, for example, shows up in algorithms (as a design technique), NLP (Viterbi and CKY), AI (value iteration) and compilers (optimal instruction tiling).

## Common traps

- **Assuming one chapter equals one course.** Most courses draw on three to six chapters, and most chapters serve more than one course.
- **Skipping the prerequisites a chapter names.** Each chapter's "Where this fits" section lists what it builds on; the course order is not always the dependency order.
- **Expecting the book to match a particular semester's syllabus.** Instructors change topics and order. The map follows the stable core of each course.

## Explain it simply

A course is a playlist and this book is the music library. The library files every song once, by subject. This page lists which songs are on each course's playlist, so you can find them without hunting.

## Practice questions

1. Which chapters cover the probability and statistics needed for CS 6313?
2. Where is syntactic parsing taught, and why is it not in the main NLP chapter?
3. Name three courses that use dynamic programming, and what each uses it for.
4. Which course page teaches material that no other chapter of the book covers at all?

::: details Answers
1. [Probability](../math/probability) and [Statistics](../math/statistics), followed by [Linear and logistic regression](../ml/linear-models); regression inference and ANOVA are on the [CS 6313 page](./cs-6313-statistical-methods).
2. On the [CS 6320 page](./cs-6320-natural-language-processing). Modern systems rarely need an explicit parser, so the main chapter keeps to the line of ideas that leads to transformers.
3. CS 6363 uses it as a general algorithm design technique; CS 6320 uses it for Viterbi tagging and CKY parsing; CS 6364 uses it for value iteration in Markov decision processes. (CS 6353 also uses it for optimal instruction selection.)
4. [CS 6353: Compiler Construction](./cs-6353-compiler-construction): the compiler pipeline is taught only there. CS 6350's Spark and HDFS material and CS 6360's storage and recovery material are close behind.
:::

## Further reading

- [UT Dallas CourseBook](https://coursebook.utdallas.edu/). The university's public catalog of course descriptions and syllabi.
- [UT Dallas undergraduate and graduate catalogs](https://catalog.utdallas.edu/). Official course numbers, titles and descriptions.
