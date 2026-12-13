// Single source of truth for the table of contents.
// status: 'complete' | 'draft' | 'outline'
export type Status = 'complete' | 'draft' | 'outline'
export interface Chapter { slug: string; title: string; status: Status; topics?: string }
// id: optional anchor for a part that shares its dir with another part (defaults to dir).
export interface Part { dir: string; id?: string; title: string; blurb: string; chapters: Chapter[] }

/** The part's anchor on the home page, unique even when two parts share a folder. */
export const partId = (p: Part) => p.id ?? p.dir

/** A chapter's name in lists (sidebar, home page). The undergraduate review pages drop the suffix their part title already says. */
export const navTitle = (c: Chapter) => c.title.replace(/ \(UT Dallas\): exam review$/, '')

// Part numbers are derived from position, so parts can be reordered without renumbering by hand.
export const partLabel = (p: Part, i: number) => (p.dir === 'appendix' ? p.title : `Part ${i + 1}: ${p.title}`)

export const parts: Part[] = [
  {
    dir: 'python', title: 'Python, in depth',
    blurb: 'How Python actually behaves: its data model, its semantics, what operations cost, and how to test what you write.',
    chapters: [
      { slug: 'references-and-copies', title: 'References, copies and mutation', status: 'complete', topics: 'Names and objects, path[:], shallow vs deep copies, mutable default arguments, augmented assignment' },
      { slug: 'numbers-and-truthiness', title: 'Numbers, truthiness and equality', status: 'complete', topics: 'Truthiness of 0 and empty containers, // vs /, rounding, float equality' },
      { slug: 'iteration-and-scope', title: 'Iteration, scope and containers', status: 'complete', topics: 'Modifying while iterating, recursion limit, nonlocal vs global vs self, hashable keys, pop(index) vs remove(value), comprehensions' },
      { slug: 'operation-costs', title: 'What common operations cost', status: 'complete', topics: 'in on list vs set, pop(0) vs deque.popleft, string concatenation, slicing, sorting' },
      { slug: 'standard-library', title: 'The standard-library toolkit', status: 'complete', topics: 'collections, itertools, functools.cache, heapq, bisect' },
      { slug: 'unit-testing', title: 'Unit testing in Python', status: 'complete' },
    ],
  },
  {
    dir: 'software-engineering', title: 'Software engineering for the agent era',
    blurb: 'The durable engineering skills: specifying, testing, reviewing, debugging and directing work, whether a person or an agent writes the code.',
    chapters: [
      { slug: 'specifications', title: 'Writing specifications', status: 'complete', topics: 'Requirements, acceptance criteria, interfaces and invariants, specs an agent can execute' },
      { slug: 'testing-and-verification', title: 'Testing strategy and verification', status: 'complete', topics: 'The test pyramid, property-based and differential testing, test doubles, CI, what tests can and cannot prove' },
      { slug: 'evals', title: 'Evals for AI systems', status: 'complete', topics: 'Designing evaluation sets, graders, regression suites, statistical noise' },
      { slug: 'code-review-and-reading-code', title: 'Code review and reading large codebases', status: 'complete', topics: 'What to look for in review, navigating unfamiliar code, tracing data flow' },
      { slug: 'debugging', title: 'Debugging methodology', status: 'complete', topics: 'Reproduce, bisect, hypothesize, instrument; reading stack traces and logs' },
      { slug: 'security-fundamentals', title: 'Security fundamentals', status: 'complete', topics: 'Threat modeling, authentication and authorization, injection, secrets, supply chain, least privilege' },
      { slug: 'git-internals', title: 'Git internals', status: 'complete', topics: 'Blobs, trees, commits, refs, the index, merge vs rebase, recovering work' },
      { slug: 'agent-workflows', title: 'Designing agent workflows and guardrails', status: 'complete', topics: 'Task decomposition, permissions, review gates, verification loops' },
    ],
  },
  {
    dir: 'dsa', title: 'Data structures and algorithms',
    blurb: 'From Big-O to NP-hard problem families: the structures and techniques behind efficient programs.',
    chapters: [
      { slug: 'big-o', title: 'Big-O and complexity analysis', status: 'complete', topics: 'Growth rates, best/worst/average/amortized cost, space, reading complexity off code' },
      { slug: 'optimizing-code', title: 'Optimizing unfamiliar code', status: 'complete' },
      { slug: 'arrays-and-hashing', title: 'Arrays, strings and hashing', status: 'complete', topics: 'Dynamic arrays, hash maps and sets, counting, grouping, string building' },
      { slug: 'two-pointers-and-sliding-window', title: 'Two pointers and sliding window', status: 'complete', topics: 'Opposite ends, fast and slow, fixed and variable windows' },
      { slug: 'prefix-sums', title: 'Prefix sums', status: 'complete', topics: 'Range sums, subarray sum equals k, difference arrays, 2D prefix sums' },
      { slug: 'sorting', title: 'Sorting', status: 'complete', topics: 'Merge sort, quicksort, quickselect, counting sort, stability, sort keys in Python' },
      { slug: 'stacks-and-queues', title: 'Stacks and queues', status: 'complete', topics: 'LIFO and FIFO, matching brackets, monotonic stack, monotonic deque' },
      { slug: 'linked-lists', title: 'Linked lists', status: 'complete', topics: 'Pointer rewiring, dummy nodes, reversal, cycle detection, merge' },
      { slug: 'binary-search', title: 'Binary search', status: 'complete', topics: 'Invariants, leftmost and rightmost, searching on the answer, rotated arrays' },
      { slug: 'recursion', title: 'Recursion and the call stack', status: 'complete', topics: 'Base cases, stack frames, recursion trees, converting to iteration' },
      { slug: 'backtracking', title: 'Backtracking', status: 'complete', topics: 'Choose, explore, undo; subsets, permutations, combinations; the two loop forms and recursion depth' },
      { slug: 'bit-manipulation', title: 'Bit manipulation and bitmasks', status: 'complete', topics: 'Binary, shifts, AND, OR, XOR, AND NOT, bit_count, masks as sets' },
      { slug: 'branch-and-bound', title: 'Branch and bound and pruning', status: 'complete', topics: 'Upper-bound ceilings, suffix unions, ordering choices' },
      { slug: 'dynamic-programming', title: 'Dynamic programming', status: 'complete', topics: 'Memoization vs tabulation, state design, 1D, 2D, knapsack, LIS, LCS, intervals' },
      { slug: 'trees', title: 'Trees and binary search trees', status: 'complete', topics: 'Traversals, depth and height, BST invariants, LCA, level order' },
      { slug: 'tries', title: 'Tries', status: 'complete', topics: 'Prefix trees, word search, a pointer to Aho-Corasick' },
      { slug: 'heaps', title: 'Heaps and top-k', status: 'complete', topics: 'Binary heap, heapq, top-k, k-way merge, two heaps' },
      { slug: 'graph-traversal', title: 'Graphs: BFS, DFS and grids', status: 'complete', topics: 'Representations, BFS shortest paths, DFS, connected components, grid problems' },
      { slug: 'graph-algorithms', title: 'Graphs: shortest paths, ordering and connectivity', status: 'complete', topics: 'Dijkstra, topological sort, union-find, minimum spanning trees' },
      { slug: 'greedy-and-intervals', title: 'Greedy algorithms and intervals', status: 'complete', topics: 'Exchange arguments, interval scheduling, merging, meeting rooms' },
      { slug: 'np-hard', title: 'NP-hard problem families', status: 'complete', topics: 'Set packing, set cover, exact cover, knapsack, and what to do when you meet one' },
      { slug: 'problems-to-know', title: 'Problems to know by heart', status: 'complete', topics: 'A curated LeetCode list by pattern, with a top-priority subset' },
    ],
  },
  {
    dir: 'math', title: 'Math worth knowing for life',
    blurb: 'The math that keeps paying off in algorithms and machine learning.',
    chapters: [
      { slug: 'discrete-math', title: 'Discrete math and proofs', status: 'complete', topics: 'Logic, proof techniques, induction, sets, combinatorics, recurrences' },
      { slug: 'probability', title: 'Probability', status: 'complete', topics: 'Rules, conditional probability, Bayes, distributions, expectation and variance, interview puzzles' },
      { slug: 'statistics', title: 'Statistics', status: 'complete', topics: 'Estimation, maximum likelihood, confidence intervals, bootstrap, hypothesis tests, A/B testing' },
      { slug: 'linear-algebra', title: 'Linear algebra for ML', status: 'complete', topics: 'Vectors, matrices, dot products, eigendecomposition, SVD, PCA intuition' },
      { slug: 'calculus', title: 'Calculus for ML', status: 'complete', topics: 'Derivatives, chain rule, partial derivatives, gradients, Jacobians and Hessians, Taylor series, integrals' },
      { slug: 'optimization', title: 'Optimization basics', status: 'complete', topics: 'Gradient descent, SGD, momentum, Adam, learning-rate schedules, Newton, convexity' },
      { slug: 'information-theory', title: 'Information theory basics', status: 'complete', topics: 'Entropy, cross-entropy, KL divergence, mutual information, perplexity' },
    ],
  },
  {
    dir: 'ml', title: 'Machine learning',
    blurb: 'Classical ML: the models, the tradeoffs and how to evaluate them.',
    chapters: [
      { slug: 'supervised-learning', title: 'Supervised learning, bias-variance and regularization', status: 'complete', topics: 'Train/validation/test, overfitting, bias-variance, L1 and L2' },
      { slug: 'evaluation-metrics', title: 'Evaluation metrics', status: 'complete', topics: 'Accuracy, precision, recall, F1, ROC and PR curves, regression metrics, cross-validation' },
      { slug: 'linear-models', title: 'Linear and logistic regression', status: 'complete', topics: 'Least squares, gradient descent, logistic loss, interpretation' },
      { slug: 'trees-and-ensembles', title: 'Decision trees and ensembles', status: 'complete', topics: 'Splitting criteria, bagging, random forests, boosting' },
      { slug: 'svm-and-knn', title: 'SVMs and k-nearest neighbors', status: 'complete', topics: 'Margins, hinge loss, kernels, k-NN, curse of dimensionality, naive Bayes' },
      { slug: 'clustering', title: 'Clustering', status: 'complete', topics: 'k-means, hierarchical clustering, Gaussian mixtures and EM' },
      { slug: 'features-and-dimensionality', title: 'Feature engineering and dimensionality reduction', status: 'complete', topics: 'Scaling, encoding, missing data, leakage, PCA' },
      { slug: 'interview-questions', title: 'ML concept review: questions and answers', status: 'complete', topics: 'Common conceptual questions with short answers' },
    ],
  },
  {
    dir: 'deep-learning', title: 'Deep learning',
    blurb: 'How neural networks learn and how to get them to train.',
    chapters: [
      { slug: 'backpropagation', title: 'Neural networks and backpropagation', status: 'complete', topics: 'Layers, activations, the chain rule on a computation graph' },
      { slug: 'training-techniques', title: 'Optimizers, initialization, normalization and regularization', status: 'complete', topics: 'SGD, momentum, Adam, Xavier and He init, batch and layer norm, dropout, weight decay' },
      { slug: 'architectures', title: 'CNNs, RNNs and attention', status: 'complete', topics: 'Convolutions, recurrent networks, LSTMs, attention' },
      { slug: 'generative-models', title: 'Generative models: VAEs, GANs, diffusion and flow matching', status: 'complete', topics: 'Latent variable models, the ELBO, adversarial training, denoising diffusion, flow matching' },
      { slug: 'training-and-debugging', title: 'Training in practice and debugging', status: 'complete', topics: 'Overfit one batch, learning curves, common failure modes' },
    ],
  },
  {
    dir: 'gpu-performance', title: 'GPUs and ML performance',
    blurb: 'Why ML code is fast or slow on real hardware, and how to measure it.',
    chapters: [
      { slug: 'gpu-architecture', title: 'GPU architecture and the memory hierarchy', status: 'complete', topics: 'Cores and SIMT execution, VRAM, caches, memory bandwidth, host to device transfer' },
      { slug: 'roofline-model', title: 'The roofline model', status: 'complete', topics: 'Arithmetic intensity, compute-bound vs memory-bound kernels' },
      { slug: 'cuda-basics', title: 'CUDA basics', status: 'complete', topics: 'Kernels, threads, blocks and grids, memory management, streams' },
      { slug: 'triton', title: 'Writing kernels with Triton', status: 'complete', topics: 'Block programs, tiling, autotuning, when to drop below PyTorch' },
      { slug: 'mixed-precision', title: 'Mixed precision and numerics', status: 'complete', topics: 'FP32, FP16, BF16, loss scaling, numerical stability' },
      { slug: 'profiling', title: 'Profiling ML workloads', status: 'complete', topics: 'GPU utilization, PyTorch profiler, tracing, finding the bottleneck' },
    ],
  },
  {
    dir: 'distributed-training', title: 'Distributed training',
    blurb: 'Training one model across many GPUs and machines.',
    chapters: [
      { slug: 'parallelism-strategies', title: 'Parallelism strategies', status: 'complete', topics: 'Data, tensor, pipeline and expert parallelism and when each applies' },
      { slug: 'data-parallel-and-fsdp', title: 'Data parallelism, FSDP and ZeRO', status: 'complete', topics: 'DDP, gradient synchronization, sharding parameters, gradients and optimizer state' },
      { slug: 'tensor-and-pipeline-parallelism', title: 'Tensor and pipeline parallelism', status: 'complete', topics: 'Splitting layers and matrices across devices, scheduling, bubbles' },
      { slug: 'collectives-and-nccl', title: 'Collectives and NCCL', status: 'complete', topics: 'All-reduce, all-gather, reduce-scatter, ring and tree algorithms, topology' },
      { slug: 'scaling-and-fault-tolerance', title: 'Scaling efficiency and fault tolerance', status: 'complete', topics: 'Strong and weak scaling, communication overhead, checkpointing, stragglers' },
    ],
  },
  {
    dir: 'reinforcement-learning', title: 'Reinforcement learning, in depth',
    blurb: 'Learning from reward: from MDPs to the methods used to train language models.',
    chapters: [
      { slug: 'mdps', title: 'Markov decision processes', status: 'complete', topics: 'States, actions, rewards, returns, policies, value functions, Bellman equations' },
      { slug: 'dynamic-programming', title: 'Dynamic programming: policy and value iteration', status: 'complete', topics: 'Policy evaluation, policy improvement, value iteration, convergence' },
      { slug: 'td-and-q-learning', title: 'Temporal-difference learning and Q-learning', status: 'complete', topics: 'Monte Carlo vs TD, SARSA, Q-learning, exploration, DQN' },
      { slug: 'policy-gradients', title: 'Policy gradients', status: 'complete', topics: 'The policy gradient theorem, REINFORCE, baselines, variance' },
      { slug: 'actor-critic-and-ppo', title: 'Actor-critic methods and PPO', status: 'complete', topics: 'Advantage estimation, GAE, trust regions, the clipped objective' },
      { slug: 'rl-for-llms', title: 'RL for language models', status: 'complete', topics: 'RLHF, reward models, preference optimization, GRPO-style methods' },
    ],
  },
  {
    dir: 'llms', title: 'Large language models',
    blurb: 'Transformers end to end: architecture, training, inference and evaluation.',
    chapters: [
      { slug: 'transformers', title: 'Transformers in detail', status: 'complete', topics: 'Self-attention, multi-head attention, positional information, the decoder-only stack' },
      { slug: 'tokenization-and-pretraining', title: 'Tokenization, pretraining and scaling', status: 'complete', topics: 'BPE, next-token prediction, parameters, data and compute' },
      { slug: 'fine-tuning', title: 'Fine-tuning', status: 'complete', topics: 'Supervised fine-tuning, RLHF, DPO, LoRA' },
      { slug: 'inference', title: 'Inference', status: 'complete', topics: 'Sampling, KV cache, quantization, batching, speculative decoding' },
      { slug: 'retrieval-and-vector-search', title: 'Retrieval and vector search', status: 'complete', topics: 'Embeddings, BM25, approximate nearest neighbors, HNSW and IVF, hybrid search, reranking' },
      { slug: 'evaluation-and-rag', title: 'Evaluation and RAG', status: 'complete', topics: 'Benchmarks and their limits, retrieval-augmented generation' },
      { slug: 'interpretability-and-alignment', title: 'Interpretability and alignment', status: 'complete', topics: 'Probing, circuits, sparse autoencoders, alignment problems and approaches' },
    ],
  },
  {
    dir: 'inference-serving', title: 'LLM inference and serving systems',
    blurb: 'What happens between a prompt arriving and tokens streaming back, and how to make it fast and cheap.',
    chapters: [
      { slug: 'prefill-and-decode', title: 'Prefill, decode and the KV cache', status: 'complete', topics: 'The two phases of generation, KV cache memory math, time to first token' },
      { slug: 'batching-and-scheduling', title: 'Continuous batching and scheduling', status: 'complete', topics: 'Static vs continuous batching, queueing, fairness, preemption' },
      { slug: 'paged-attention-and-vllm', title: 'Paged attention and vLLM', status: 'complete', topics: 'Block-based KV memory, sharing, the vLLM architecture' },
      { slug: 'quantization', title: 'Quantization methods', status: 'complete', topics: 'Post-training quantization, GPTQ and AWQ style methods, accuracy tradeoffs' },
      { slug: 'speculative-decoding', title: 'Speculative decoding in practice', status: 'complete', topics: 'Draft models, acceptance rules, when it helps' },
      { slug: 'serving-frameworks', title: 'Serving frameworks', status: 'complete', topics: 'vLLM, TGI, TensorRT-LLM, llama.cpp and what distinguishes them' },
      { slug: 'latency-and-throughput', title: 'Latency and throughput models', status: 'complete', topics: 'TTFT, tokens per second, capacity planning, cost per token' },
    ],
  },
  {
    dir: 'agents', title: 'Modern agentic AI',
    blurb: 'LLMs that act: tools, loops, memory and how to keep them safe.',
    chapters: [
      { slug: 'tool-use-and-agent-loops', title: 'Tool use and agent loops', status: 'complete', topics: 'Function calling, the observe-think-act loop, stopping conditions' },
      { slug: 'planning-memory-multi-agent', title: 'Planning, memory and multi-agent setups', status: 'complete', topics: 'Task decomposition, context management, long-term memory, orchestrators and subagents' },
      { slug: 'mcp', title: 'The Model Context Protocol', status: 'complete', topics: 'Hosts, clients, servers; tools, resources, prompts' },
      { slug: 'evaluation-and-safety', title: 'Evaluating agents, safety and prompt injection', status: 'complete', topics: 'Task success, trajectories, least privilege, untrusted input' },
    ],
  },
  {
    dir: 'nlp', title: 'Natural language processing',
    blurb: 'What language technology looked like before transformers, and the ideas that carried over (maps to CS 6320 Natural Language Processing).',
    chapters: [
      { slug: 'pre-transformer-nlp', title: 'Pre-transformer NLP', status: 'complete', topics: 'Text processing, n-gram language models, text classification, word embeddings, and how they lead into LLMs' },
    ],
  },
  {
    dir: 'computer-vision', title: 'Computer vision',
    blurb: 'How models see: convolutional networks, then vision transformers and models that join images with text (maps to CS 6384 Computer Vision).',
    chapters: [
      { slug: 'cnns-detection-and-segmentation', title: 'CNNs, detection and segmentation', status: 'complete', topics: 'Convolution intuition, classic CNN architectures, object detection, semantic and instance segmentation' },
      { slug: 'vision-transformers-and-clip', title: 'Vision transformers and CLIP', status: 'complete', topics: 'Patches as tokens, ViT, contrastive image-text pretraining, zero-shot classification' },
    ],
  },
  {
    dir: 'system-design', title: 'System design',
    blurb: 'Building blocks of large systems, a repeatable way to design them, and worked designs.',
    chapters: [
      { slug: 'sql-in-practice', title: 'SQL in practice', status: 'complete', topics: 'Joins, aggregation, window functions, indexes and query plans, transactions and isolation levels' },
      { slug: 'fundamentals', title: 'System design fundamentals', status: 'complete', topics: 'Latency and throughput, estimation, scaling, load balancing, caching, CDNs, SQL vs NoSQL, indexes, replication and quorums, partitioning, consistent hashing, queues, consistency and CAP, rate limiting, idempotency, observability' },
      { slug: 'interview-framework', title: 'A repeatable design method', status: 'complete', topics: 'Requirements, estimates, API, data model, high-level design, deep dives' },
      { slug: 'worked-designs', title: 'Worked designs', status: 'complete', topics: 'URL shortener, news feed, chat, rate limiter, distributed cache' },
      { slug: 'ml-system-design', title: 'ML system design', status: 'complete', topics: 'Problem framing, data pipelines, training vs serving, feature stores, batch vs online inference, rollout, monitoring and drift' },
    ],
  },
  {
    dir: 'systems-and-theory', title: 'Systems and theory',
    blurb: 'The undergraduate core worth keeping: how machines, operating systems and languages work, and what can be computed.',
    chapters: [
      { slug: 'computer-architecture-and-digital-logic', title: 'Computer architecture and digital logic', status: 'complete', topics: 'Number representation, gates and circuits, the datapath, pipelining, caches, memory hierarchy (CS 2340, CS 4341)' },
      { slug: 'operating-systems', title: 'Operating systems', status: 'complete', topics: 'Processes and threads, scheduling, synchronization and deadlock, virtual memory, file systems (CS 4348)' },
      { slug: 'systems-programming', title: 'Systems programming in Unix', status: 'complete', topics: 'The shell, processes and signals, file descriptors and pipes, sockets, C and memory (CS 3377)' },
      { slug: 'programming-language-paradigms', title: 'Programming language paradigms', status: 'complete', topics: 'Functional and logic programming, type systems, scoping, evaluation strategies (CS 4337)' },
      { slug: 'automata-theory', title: 'Automata and computability', status: 'complete', topics: 'Regular languages, context-free languages, Turing machines, decidability (CS 4384)' },
      { slug: 'software-engineering', title: 'Software engineering and object-oriented design', status: 'complete', topics: 'Requirements, design patterns, testing, version control, OOP fundamentals (CS 1337, CS 2336, CS 3354)' },
    ],
  },
  {
    dir: 'concurrency-networking', title: 'Concurrency and networking',
    blurb: 'Doing many things at once, and talking to other machines.',
    chapters: [
      { slug: 'threads-and-processes', title: 'Threads, processes and shared state', status: 'complete', topics: 'Processes vs threads, context switches, shared memory' },
      { slug: 'locks-races-deadlocks', title: 'Locks, races and deadlocks', status: 'complete', topics: 'Critical sections, mutexes, semaphores, condition variables, deadlock conditions' },
      { slug: 'async-and-event-loops', title: 'Async, await and event loops', status: 'complete', topics: 'Coroutines, non-blocking I/O, when async helps' },
      { slug: 'python-concurrency', title: 'Concurrency in Python', status: 'complete', topics: 'The GIL, threading, multiprocessing, asyncio, choosing between them' },
      { slug: 'tcp-ip-and-dns', title: 'TCP/IP, UDP and DNS', status: 'complete', topics: 'Layers, packets, reliability, congestion control, name resolution' },
      { slug: 'http-and-tls', title: 'HTTP and TLS', status: 'complete', topics: 'HTTP/1.1, HTTP/2, HTTP/3, the TLS handshake, certificates' },
      { slug: 'rpc-and-grpc', title: 'RPC and gRPC', status: 'complete', topics: 'Remote calls, protocol buffers, streaming, timeouts, retries and idempotency' },
    ],
  },
  {
    dir: 'coursework', title: 'UT Dallas graduate courses',
    blurb: 'One page per course: its topics, links to the chapters that teach them, and the course-specific material no other chapter covers.',
    chapters: [
      { slug: 'course-map', title: 'Course map: where each course lives in this book', status: 'complete', topics: 'Every graduate and undergraduate course, with the chapters that cover it' },
      { slug: 'cs-6301-deep-learning', title: 'CS 6301: Special Topics in CS (Deep Learning)', status: 'complete', topics: 'Course topics with links to the deep learning chapters' },
      { slug: 'cs-6313-statistical-methods', title: 'CS 6313: Statistical Methods for Data Science', status: 'complete', topics: 'Course topics with links to the math chapters; regression, ANOVA, R basics' },
      { slug: 'cs-6320-natural-language-processing', title: 'CS 6320: Natural Language Processing', status: 'complete', topics: 'Course topics with links to the NLP and LLM chapters; sequence labeling and parsing' },
      { slug: 'cs-6350-big-data', title: 'CS 6350: Big Data Management and Analytics', status: 'complete', topics: 'HDFS, MapReduce, Spark RDDs, DataFrames and Spark SQL, streaming basics, large-scale ML' },
      { slug: 'cs-6353-compiler-construction', title: 'CS 6353: Compiler Construction', status: 'complete', topics: 'Lexing, LL and LR parsing, ASTs, type checking, intermediate representations, optimization, code generation' },
      { slug: 'cs-6360-database-design', title: 'CS 6360: Database Design', status: 'complete', topics: 'ER modeling, relational algebra, normalization, B+ trees and hashing, query optimization, transactions, concurrency control, recovery' },
      { slug: 'cs-6363-algorithms', title: 'CS 6363: Design and Analysis of Computer Algorithms', status: 'complete', topics: 'Asymptotic proofs, recurrences and the master theorem, amortized analysis, network flow, NP-completeness' },
      { slug: 'cs-6364-artificial-intelligence', title: 'CS 6364: Artificial Intelligence', status: 'complete', topics: 'Search and games, constraint satisfaction, logic and planning, Bayes nets and HMMs' },
      { slug: 'cs-6375-machine-learning', title: 'CS 6375: Machine Learning', status: 'complete', topics: 'Course topics with links to the machine learning chapters; AdaBoost, EM derivation, learning theory basics' },
      { slug: 'cs-6384-computer-vision', title: 'CS 6384: Computer Vision', status: 'complete', topics: 'Course topics with links to the computer vision chapters; image formation and geometry' },
    ],
  },
  {
    dir: 'coursework', id: 'coursework-undergraduate', title: 'UT Dallas undergraduate courses',
    blurb: 'One exam-review page per core undergraduate course: the definitions to know, the calculations to do by hand, and practice problems with worked answers, linked to the chapters that teach the ideas.',
    chapters: [
      { slug: 'cs-1337-computer-science-i', title: 'CS 1337 Computer Science I (UT Dallas): exam review', status: 'complete', topics: 'C++ arrays, searching and sorting, pointers and dynamic memory, C-strings, classes, the rule of three, operator overloading, inheritance, polymorphism, recursion, linked lists' },
      { slug: 'cs-2305-discrete-math-i', title: 'CS 2305 Discrete Mathematics for Computing I (UT Dallas): exam review', status: 'complete', topics: 'Logic, proof methods, sets and functions, number theory, induction, counting, relations and partial orders, graphs and trees' },
      { slug: 'cs-2336-computer-science-ii', title: 'CS 2336 Computer Science II (UT Dallas): exam review', status: 'complete', topics: 'Java references, inheritance and interfaces, exceptions, generics, collections, recursion, linked lists, stacks, queues, BSTs, hash tables, graphs, Big-O' },
      { slug: 'cs-2340-computer-architecture', title: 'CS 2340 Computer Architecture (UT Dallas): exam review', status: 'complete', topics: 'Two\'s complement and IEEE 754, MIPS assembly and encoding, procedures and the stack, performance and Amdahl, datapath control, pipelining hazards, caches' },
      { slug: 'cs-3305-discrete-math-ii', title: 'CS 3305 Discrete Mathematics for Computing II (UT Dallas): exam review', status: 'complete', topics: 'Linear recurrences, generating functions, the master theorem, inclusion-exclusion, posets and lattices, planarity and coloring, grammars and automata, CRT and RSA, groups' },
      { slug: 'cs-3341-probability-and-statistics', title: 'CS 3341 Probability and Statistics in Computer Science and Software Engineering (UT Dallas): exam review', status: 'complete', topics: 'Probability rules, reliability, discrete and continuous distributions, CLT, simulation, Markov chains, Poisson processes, estimation, confidence intervals, tests, regression' },
      { slug: 'cs-3345-data-structures', title: 'CS 3345 Data Structures (UT Dallas): exam review', status: 'complete', topics: 'Big-O and recurrences, stacks and queues, BSTs, AVL and B-trees, heaps, hashing, sorting, union-find, graph algorithms' },
      { slug: 'cs-3354-software-engineering', title: 'CS 3354 Software Engineering (UT Dallas): exam review', status: 'complete', topics: 'Life cycle models, requirements, formal specification, UML, design patterns, testing and cyclomatic complexity, COCOMO and function points, QA and maintenance' },
      { slug: 'cs-3377-systems-programming', title: 'CS 3377 Systems Programming in UNIX and Other Environments (UT Dallas): exam review', status: 'complete', topics: 'Permissions and links, shell scripting and redirection, make, C memory, file I/O, fork and exec, signals, threads, pipes, sockets' },
      { slug: 'cs-4337-programming-language-paradigms', title: 'CS 4337 Programming Language Paradigms (UT Dallas): exam review', status: 'complete', topics: 'BNF and recursive descent, weakest preconditions, scoping and activation records, parameter passing, Scheme, Haskell, Prolog, language-based security' },
      { slug: 'cs-4341-digital-logic', title: 'CS 4341 Digital Logic and Computer Design (UT Dallas): exam review', status: 'complete', topics: 'Boolean algebra, Karnaugh maps, muxes and decoders, adders and ALUs, flip-flops and timing, FSM design, memory and register transfer, Verilog' },
      { slug: 'cs-4347-database-systems', title: 'CS 4347 Database Systems (UT Dallas): exam review', status: 'complete', topics: 'ER and EER mapping, relational algebra and calculus, SQL patterns, normalization and BCNF, indexing math, join costs, concurrency control, log recovery, security' },
      { slug: 'cs-4348-operating-systems', title: 'CS 4348 Operating Systems Concepts (UT Dallas): exam review', status: 'complete', topics: 'Fork counting, scheduling metrics with arrivals, semaphores, banker safety and request algorithms, paging and TLB math, page replacement, disk scheduling, inode file sizes' },
      { slug: 'cs-4349-advanced-algorithms', title: 'CS 4349 Advanced Algorithm Design and Analysis (UT Dallas): exam review', status: 'complete', topics: 'Asymptotic proofs, recurrences and the master theorem, divide and conquer, DP and greedy proofs, Huffman codes, shortest paths, network flow, 3-SAT to independent set' },
      { slug: 'cs-4375-machine-learning', title: 'CS 4375 Introduction to Machine Learning (UT Dallas): exam review', status: 'complete', topics: 'Bias-variance, regression, information gain, naive Bayes, SVM margins, perceptron, backpropagation by hand, AdaBoost, k-means, PCA, PAC bounds, Q-learning' },
      { slug: 'cs-4384-automata-theory', title: 'CS 4384 Automata Theory (UT Dallas): exam review', status: 'complete', topics: 'DFAs, NFA to DFA, regex conversions, minimization, pumping lemmas, CFGs and CNF, PDAs, Turing machines, decidability and reductions' },
      { slug: 'cs-4390-computer-networks', title: 'CS 4390 Computer Networks (UT Dallas): exam review', status: 'complete', topics: 'Delay math, HTTP RTTs, sliding windows, TCP timeouts and congestion control, subnetting and fragmentation, link-state and distance-vector routing, CRC, MAC protocols' },
    ],
  },
  {
    dir: 'appendix', title: 'Appendix: Interview skills',
    blurb: 'A short guide to the interview process itself. The rest of the book is the substance; this is how to show it.',
    chapters: [
      { slug: 'coding-interviews', title: 'Coding interviews: process and communication', status: 'complete' },
      { slug: 'ai-assisted-interviews', title: 'AI-assisted coding interviews', status: 'complete' },
      { slug: 'behavioral-interviews', title: 'Behavioral interviews', status: 'complete' },
    ],
  },
]
