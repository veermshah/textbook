// Single source of truth for the table of contents.
// status: 'complete' | 'draft' | 'outline'
export type Status = 'complete' | 'draft' | 'outline'
export interface Chapter { slug: string; title: string; status: Status; topics?: string }
export interface Part { dir: string; title: string; blurb: string; chapters: Chapter[] }

export const parts: Part[] = [
  {
    dir: 'fundamentals', title: 'Part 1: Interview fundamentals',
    blurb: 'How coding interviews work and the habits that carry every other part.',
    chapters: [
      { slug: 'how-interviews-work', title: 'How coding interviews work', status: 'complete' },
      { slug: 'communicating', title: 'Communicating while you solve', status: 'complete' },
      { slug: 'optimizing-code', title: 'Optimizing unfamiliar code', status: 'complete' },
      { slug: 'ai-assisted-interviews', title: 'AI-assisted coding interviews', status: 'complete' },
      { slug: 'unit-testing', title: 'Unit testing in Python', status: 'complete' },
    ],
  },
  {
    dir: 'python', title: 'Part 2: Python for interviews',
    blurb: 'The parts of Python that cause bugs under time pressure, and the tools that save time.',
    chapters: [
      { slug: 'references-and-copies', title: 'References, copies and mutation', status: 'complete', topics: 'Names and objects, path[:], shallow vs deep copies, mutable default arguments, augmented assignment' },
      { slug: 'numbers-and-truthiness', title: 'Numbers, truthiness and equality', status: 'outline', topics: 'Truthiness of 0 and empty containers, // vs /, rounding, float equality' },
      { slug: 'iteration-and-scope', title: 'Iteration, scope and containers', status: 'outline', topics: 'Modifying while iterating, recursion limit, nonlocal vs global vs self, hashable keys, pop(index) vs remove(value), comprehensions' },
      { slug: 'operation-costs', title: 'What common operations cost', status: 'outline', topics: 'in on list vs set, pop(0) vs deque.popleft, string concatenation, slicing, sorting' },
      { slug: 'standard-library', title: 'The standard-library toolkit', status: 'outline', topics: 'collections, itertools, functools.cache, heapq, bisect' },
    ],
  },
  {
    dir: 'dsa', title: 'Part 3: Data structures and algorithms',
    blurb: 'The core of coding interviews, from Big-O to NP-hard problem families.',
    chapters: [
      { slug: 'big-o', title: 'Big-O and complexity analysis', status: 'outline', topics: 'Growth rates, best/worst/average/amortized cost, space, reading complexity off code' },
      { slug: 'arrays-and-hashing', title: 'Arrays, strings and hashing', status: 'outline', topics: 'Dynamic arrays, hash maps and sets, counting, grouping, string building' },
      { slug: 'two-pointers-and-sliding-window', title: 'Two pointers and sliding window', status: 'outline', topics: 'Opposite ends, fast and slow, fixed and variable windows' },
      { slug: 'prefix-sums', title: 'Prefix sums', status: 'outline', topics: 'Range sums, subarray sum equals k, difference arrays, 2D prefix sums' },
      { slug: 'sorting', title: 'Sorting', status: 'outline', topics: 'Merge sort, quicksort, quickselect, counting sort, stability, sort keys in Python' },
      { slug: 'stacks-and-queues', title: 'Stacks and queues', status: 'outline', topics: 'LIFO and FIFO, matching brackets, monotonic stack, monotonic deque' },
      { slug: 'linked-lists', title: 'Linked lists', status: 'outline', topics: 'Pointer rewiring, dummy nodes, reversal, cycle detection, merge' },
      { slug: 'binary-search', title: 'Binary search', status: 'outline', topics: 'Invariants, leftmost and rightmost, searching on the answer, rotated arrays' },
      { slug: 'recursion', title: 'Recursion and the call stack', status: 'outline', topics: 'Base cases, stack frames, recursion trees, converting to iteration' },
      { slug: 'backtracking', title: 'Backtracking', status: 'outline', topics: 'Choose, explore, undo; subsets, permutations, combinations; the two loop forms and recursion depth' },
      { slug: 'bit-manipulation', title: 'Bit manipulation and bitmasks', status: 'outline', topics: 'Binary, shifts, AND, OR, XOR, AND NOT, bit_count, masks as sets' },
      { slug: 'branch-and-bound', title: 'Branch and bound and pruning', status: 'outline', topics: 'Upper-bound ceilings, suffix unions, ordering choices' },
      { slug: 'dynamic-programming', title: 'Dynamic programming', status: 'outline', topics: 'Memoization vs tabulation, state design, 1D, 2D, knapsack, LIS, LCS, intervals' },
      { slug: 'trees', title: 'Trees and binary search trees', status: 'outline', topics: 'Traversals, depth and height, BST invariants, LCA, level order' },
      { slug: 'tries', title: 'Tries', status: 'outline', topics: 'Prefix trees, word search, a pointer to Aho-Corasick' },
      { slug: 'heaps', title: 'Heaps and top-k', status: 'outline', topics: 'Binary heap, heapq, top-k, k-way merge, two heaps' },
      { slug: 'graph-traversal', title: 'Graphs: BFS, DFS and grids', status: 'outline', topics: 'Representations, BFS shortest paths, DFS, connected components, grid problems' },
      { slug: 'graph-algorithms', title: 'Graphs: shortest paths, ordering and connectivity', status: 'outline', topics: 'Dijkstra, topological sort, union-find, minimum spanning trees' },
      { slug: 'greedy-and-intervals', title: 'Greedy algorithms and intervals', status: 'outline', topics: 'Exchange arguments, interval scheduling, merging, meeting rooms' },
      { slug: 'np-hard', title: 'NP-hard problem families', status: 'outline', topics: 'Set packing, set cover, exact cover, knapsack, and what to do when you meet one' },
      { slug: 'problems-to-know', title: 'Problems to know by heart', status: 'outline', topics: 'A curated LeetCode list by pattern, with a top-priority subset' },
    ],
  },
  {
    dir: 'math', title: 'Part 4: Math worth knowing for life',
    blurb: 'The math that keeps paying off in algorithms, ML and interviews.',
    chapters: [
      { slug: 'discrete-math', title: 'Discrete math and proofs', status: 'outline', topics: 'Logic, proof techniques, induction, sets, combinatorics, recurrences' },
      { slug: 'probability', title: 'Probability', status: 'outline', topics: 'Rules, conditional probability, Bayes, distributions, expectation and variance, interview puzzles' },
      { slug: 'statistics', title: 'Statistics', status: 'outline', topics: 'Estimation, confidence intervals, hypothesis tests, A/B testing' },
      { slug: 'linear-algebra', title: 'Linear algebra for ML', status: 'outline', topics: 'Vectors, matrices, dot products, eigendecomposition, SVD, PCA intuition' },
      { slug: 'calculus', title: 'Calculus for ML', status: 'outline', topics: 'Derivatives, chain rule, partial derivatives, gradients' },
      { slug: 'optimization', title: 'Optimization basics', status: 'outline', topics: 'Gradient descent, learning rates, convexity' },
      { slug: 'information-theory', title: 'Information theory basics', status: 'outline', topics: 'Entropy, cross-entropy, KL divergence' },
    ],
  },
  {
    dir: 'ml', title: 'Part 5: Machine learning',
    blurb: 'Classical ML: the models, the tradeoffs and how to evaluate them.',
    chapters: [
      { slug: 'supervised-learning', title: 'Supervised learning, bias-variance and regularization', status: 'outline', topics: 'Train/validation/test, overfitting, bias-variance, L1 and L2' },
      { slug: 'evaluation-metrics', title: 'Evaluation metrics', status: 'outline', topics: 'Accuracy, precision, recall, F1, ROC and PR curves, regression metrics, cross-validation' },
      { slug: 'linear-models', title: 'Linear and logistic regression', status: 'outline', topics: 'Least squares, gradient descent, logistic loss, interpretation' },
      { slug: 'trees-and-ensembles', title: 'Decision trees and ensembles', status: 'outline', topics: 'Splitting criteria, bagging, random forests, boosting' },
      { slug: 'svm-and-knn', title: 'SVMs and k-nearest neighbors', status: 'outline', topics: 'Margins, kernels, distance-based prediction' },
      { slug: 'clustering', title: 'Clustering', status: 'outline', topics: 'k-means, hierarchical clustering, Gaussian mixtures and EM' },
      { slug: 'features-and-dimensionality', title: 'Feature engineering and dimensionality reduction', status: 'outline', topics: 'Scaling, encoding, missing data, leakage, PCA' },
      { slug: 'interview-questions', title: 'ML interview questions', status: 'outline', topics: 'Common conceptual questions with short answers' },
    ],
  },
  {
    dir: 'deep-learning', title: 'Part 6: Deep learning',
    blurb: 'How neural networks learn and how to get them to train.',
    chapters: [
      { slug: 'backpropagation', title: 'Neural networks and backpropagation', status: 'outline', topics: 'Layers, activations, the chain rule on a computation graph' },
      { slug: 'training-techniques', title: 'Optimizers, initialization, normalization and regularization', status: 'outline', topics: 'SGD, momentum, Adam, Xavier and He init, batch and layer norm, dropout, weight decay' },
      { slug: 'architectures', title: 'CNNs, RNNs and attention', status: 'outline', topics: 'Convolutions, recurrent networks, LSTMs, attention' },
      { slug: 'training-and-debugging', title: 'Training in practice and debugging', status: 'outline', topics: 'Overfit one batch, learning curves, common failure modes' },
    ],
  },
  {
    dir: 'llms', title: 'Part 7: Large language models',
    blurb: 'Transformers end to end: architecture, training, inference and evaluation.',
    chapters: [
      { slug: 'transformers', title: 'Transformers in detail', status: 'outline', topics: 'Self-attention, multi-head attention, positional information, the decoder-only stack' },
      { slug: 'tokenization-and-pretraining', title: 'Tokenization, pretraining and scaling', status: 'outline', topics: 'BPE, next-token prediction, parameters, data and compute' },
      { slug: 'fine-tuning', title: 'Fine-tuning', status: 'outline', topics: 'Supervised fine-tuning, RLHF, DPO, LoRA' },
      { slug: 'inference', title: 'Inference', status: 'outline', topics: 'Sampling, KV cache, quantization, batching, speculative decoding' },
      { slug: 'evaluation-and-rag', title: 'Evaluation and RAG', status: 'outline', topics: 'Benchmarks and their limits, retrieval-augmented generation' },
    ],
  },
  {
    dir: 'agents', title: 'Part 8: Modern agentic AI',
    blurb: 'LLMs that act: tools, loops, memory and how to keep them safe.',
    chapters: [
      { slug: 'tool-use-and-agent-loops', title: 'Tool use and agent loops', status: 'outline', topics: 'Function calling, the observe-think-act loop, stopping conditions' },
      { slug: 'planning-memory-multi-agent', title: 'Planning, memory and multi-agent setups', status: 'outline', topics: 'Task decomposition, context management, long-term memory, orchestrators and subagents' },
      { slug: 'mcp', title: 'The Model Context Protocol', status: 'outline', topics: 'Hosts, clients, servers; tools, resources, prompts' },
      { slug: 'evaluation-and-safety', title: 'Evaluating agents, safety and prompt injection', status: 'outline', topics: 'Task success, trajectories, least privilege, untrusted input' },
    ],
  },
  {
    dir: 'system-design', title: 'Part 9: System design',
    blurb: 'Building blocks, a repeatable interview framework and worked designs.',
    chapters: [
      { slug: 'fundamentals', title: 'System design fundamentals', status: 'outline', topics: 'Scaling, caching, load balancing, databases, queues, consistency, CAP' },
      { slug: 'interview-framework', title: 'A repeatable interview framework', status: 'outline', topics: 'Requirements, estimates, API, data model, high-level design, deep dives' },
      { slug: 'worked-designs', title: 'Worked designs', status: 'outline', topics: 'URL shortener, news feed, rate limiter, chat, web crawler' },
      { slug: 'ml-system-design', title: 'ML system design', status: 'outline', topics: 'Problem framing, data, features, training, serving, monitoring' },
    ],
  },
  {
    dir: 'behavioral', title: 'Part 10: Behavioral interviews',
    blurb: 'Telling true stories well.',
    chapters: [
      { slug: 'star-stories', title: 'STAR stories', status: 'outline', topics: 'Situation, task, action, result; building a story bank' },
      { slug: 'common-questions', title: 'Tell me about yourself, why this company, and your questions', status: 'outline', topics: 'Structures for the standard questions and good questions to ask' },
    ],
  },
  {
    dir: 'coursework', title: 'Part 11: Graduate coursework (UT Dallas MS CS)',
    blurb: 'Course-shaped material from the MS CS Intelligent Systems track that is not covered elsewhere, with links back to the chapters that overlap.',
    chapters: [
      { slug: 'machine-learning-and-deep-learning', title: 'Machine Learning and Deep Learning: course map', status: 'outline', topics: 'Cross-links to Parts 5 and 6; AdaBoost; hierarchical clustering; GMM and EM' },
      { slug: 'ai-search', title: 'Artificial Intelligence: search and games', status: 'outline', topics: 'Uninformed search, A*, minimax, alpha-beta pruning' },
      { slug: 'ai-csp-logic-planning', title: 'Artificial Intelligence: constraints, logic and planning', status: 'outline', topics: 'Constraint satisfaction, propositional and first-order logic, inference, planning' },
      { slug: 'ai-probabilistic-reasoning-and-rl', title: 'Artificial Intelligence: probabilistic reasoning and reinforcement learning', status: 'outline', topics: 'Bayes nets, HMMs, MDPs, value iteration, Q-learning' },
      { slug: 'database-design', title: 'Database Design (CS 6360): modeling, SQL and normalization', status: 'outline', topics: 'ER modeling, relational model and algebra, SQL, functional dependencies, normal forms' },
      { slug: 'database-internals', title: 'Database Design (CS 6360): indexing, queries and transactions', status: 'outline', topics: 'B+ trees, hashing, query processing and optimization, transactions, concurrency control, recovery' },
      { slug: 'compilers-front-end', title: 'Compiler Construction (CS 6353): lexing, parsing and semantic analysis', status: 'outline', topics: 'Regular expressions, DFAs, LL and LR parsing, ASTs, type checking' },
      { slug: 'compilers-back-end', title: 'Compiler Construction (CS 6353): IR, optimization and code generation', status: 'outline', topics: 'Intermediate representations, constant folding, common subexpression elimination, strength reduction, code generation' },
      { slug: 'algorithm-analysis', title: 'Design and Analysis of Algorithms (CS 6363): proofs, recurrences and amortized analysis', status: 'outline', topics: 'Asymptotic proofs, recurrences, the master theorem, divide and conquer, amortized analysis' },
      { slug: 'flow-and-np-completeness', title: 'Design and Analysis of Algorithms (CS 6363): network flow and NP-completeness', status: 'outline', topics: 'Max flow and min cut, Ford-Fulkerson, reductions, NP-completeness' },
      { slug: 'big-data', title: 'Big Data Management and Analytics (CS 6350)', status: 'outline', topics: 'HDFS, MapReduce, Spark RDDs, DataFrames and Spark SQL, streaming basics, large-scale ML' },
      { slug: 'statistical-methods', title: 'Statistical Methods for Data Science (CS/STAT 6313)', status: 'outline', topics: 'Cross-links to Part 4; regression, ANOVA, R basics' },
    ],
  },
]
