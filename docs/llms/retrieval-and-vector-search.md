---
title: "Retrieval and vector search"
description: "How search finds the right text: TF-IDF and BM25, dense embeddings, ANN indexes (IVF, HNSW, PQ), hybrid search, rerankers and ranking metrics."
reviewed: "2026-12-13"
---

# Retrieval and vector search

## Where this fits

A language model can only use what is in its weights or in its prompt. **Retrieval** is how the right text gets into the prompt: given a query and a large collection, return the few items most likely to help. [Evaluation and RAG](./evaluation-and-rag) shows where retrieval sits in a full retrieval-augmented generation pipeline and introduces the pieces briefly. This chapter is about how those pieces work inside, with code small enough to read in one sitting.

Retrieval is older than language models and much wider than RAG. The same machinery runs web search, product search, recommendation candidate generation (see [ML system design](../system-design/ml-system-design#a-worked-example-recommending-videos)), duplicate detection and agent memory. Every one of those systems faces the same two problems:

1. **Relevance.** What does it mean for a document to match a query? Sharing words is one answer (sparse retrieval). Having similar meaning is another (dense retrieval).
2. **Speed.** The collection has millions or billions of items and the answer is due in milliseconds, so comparing the query with everything is not an option.

<figure>
<svg viewBox="20 0 400 300" width="400" role="img" aria-label="A query goes to sparse BM25 retrieval and dense embedding retrieval; their results are fused by reciprocal rank fusion and then reranked by a cross-encoder">
  <defs><marker id="ah-retrieval-pipeline" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="160" y="10" width="120" height="34" rx="4"/>
    <rect x="30" y="80" width="160" height="48" rx="4" fill="currentColor" fill-opacity="0.08"/>
    <rect x="250" y="80" width="160" height="48" rx="4" fill="currentColor" fill-opacity="0.08"/>
    <rect x="140" y="164" width="160" height="40" rx="4"/>
    <rect x="140" y="232" width="160" height="48" rx="4" fill="currentColor" fill-opacity="0.08"/>
    <path d="M195 44 L120 78" marker-end="url(#ah-retrieval-pipeline)"/>
    <path d="M245 44 L320 78" marker-end="url(#ah-retrieval-pipeline)"/>
    <path d="M120 128 L190 162" marker-end="url(#ah-retrieval-pipeline)"/>
    <path d="M320 128 L250 162" marker-end="url(#ah-retrieval-pipeline)"/>
    <path d="M220 204 L220 230" marker-end="url(#ah-retrieval-pipeline)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="220.0" y="31.5">Query</text>
    <text x="110.0" y="100.5" font-weight="600">Sparse: BM25</text>
    <text x="110.0" y="116.5" font-size="12">inverted index</text>
    <text x="330.0" y="100.5" font-weight="600">Dense: embeddings</text>
    <text x="330.0" y="116.5" font-size="12">ANN index</text>
    <text x="220.0" y="188.5">Fuse ranks (RRF)</text>
    <text x="220.0" y="252.5" font-weight="600">Rerank</text>
    <text x="220.0" y="268.5" font-size="12">cross-encoder</text>
    <text x="115.0" y="146.0" font-size="12">top 100</text>
    <text x="325.0" y="146.0" font-size="12">top 100</text>
    <text x="262.0" y="220.0" font-size="12">about 100</text>
    <text x="220" y="296" text-anchor="middle" font-size="12">top 5 to 10 results</text>
  </g>
</svg>
<figcaption>A modern retrieval stack. Two cheap first stages find candidates in different ways, a rank-based merge combines them, and an expensive model orders the short list.</figcaption>
</figure>

The chapter follows the figure: sparse retrieval, dense retrieval, the indexes that make dense retrieval fast, how to combine the two, reranking, and how to measure whether any of it works.

## Sparse retrieval: matching words

### The inverted index

The oldest idea in search is the one at the back of a textbook: for each word, list the pages where it appears. An **inverted index** maps each term to its **posting list**, the documents that contain it and how often. To answer a query, look up only the query's terms and score only the documents on those lists. Documents sharing no word with the query are never touched, which is why keyword search over billions of documents is fast.

```python
import math
import re
from collections import Counter, defaultdict

CORPUS = [
    "the cat sat on the mat",                                   # 0
    "the dog chased the cat around the yard",                   # 1
    "dogs and cats are the most popular pets",                  # 2
    "the stock market fell sharply on monday",                  # 3
    "a cat is a small carnivorous mammal and a cat hunts mice", # 4
]


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def build_index(docs):
    postings = defaultdict(dict)            # term -> {doc_id: term frequency}
    lengths = []
    for doc_id, text in enumerate(docs):
        counts = Counter(tokenize(text))
        lengths.append(sum(counts.values()))
        for term, tf in counts.items():
            postings[term][doc_id] = tf
    return postings, lengths


POSTINGS, LENGTHS = build_index(CORPUS)
assert POSTINGS["cat"] == {0: 1, 1: 1, 4: 2}
assert POSTINGS["market"] == {3: 1}
assert "cats" in POSTINGS and 2 not in POSTINGS["cat"]     # "cats" and "cat" are different terms
```

The last line shows the basic weakness of matching words: the index knows nothing about meaning. Classic systems soften this with **stemming** (reducing "cats" to "cat") and synonym lists. [Pre-transformer NLP](../nlp/pre-transformer-nlp) covers that preprocessing.

### TF-IDF

Which matching documents should rank first? Two observations give a scoring rule:

- **Term frequency (TF).** A document that uses a query word many times is more likely to be about it.
- **Inverse document frequency (IDF).** A word that appears in few documents tells you more than one that appears in most. Matching "carnivorous" means something. Matching "the" means nothing.

With $N$ documents, of which $n_t$ contain term $t$, the classic weight is

$$\text{tf-idf}(t, d) = f(t, d) \cdot \log \frac{N}{n_t}$$

where $f(t, d)$ is the count of $t$ in $d$. A document's score for a query is the sum over the query's terms. In the corpus above, "the" appears in 4 of 5 documents, so its IDF is $\ln(5/4) \approx 0.22$, while "market" appears in 1 and gets $\ln 5 \approx 1.61$.

TF-IDF has two flaws. Raw term frequency grows without limit, so a document that repeats a word 50 times beats a better one that uses it 5 times. And long documents contain more of every word, so they win for no good reason.

### BM25

**BM25** keeps the idea and repairs both flaws. It has been the standard lexical ranking function for decades and is still the baseline that new retrieval methods are compared against.

$$\text{BM25}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{f(t, d)\,(k_1 + 1)}{f(t, d) + k_1 \left(1 - b + b\, \frac{\lvert d \rvert}{\text{avgdl}}\right)}$$

$$\text{IDF}(t) = \ln\!\left(1 + \frac{N - n_t + 0.5}{n_t + 0.5}\right)$$

Here $\lvert d \rvert$ is the document's length in tokens and avgdl is the average length in the collection. The two parameters each control one repair:

- **$k_1$ controls saturation.** Ignore length for a moment (set $b = 0$) and the fraction is $f (k_1 + 1) / (f + k_1)$. It equals 1 when $f = 1$ and approaches $k_1 + 1$ as $f$ grows, but never reaches it. With $k_1 = 1.2$: one occurrence scores 1.00, two score 1.38, five score 1.77, and a hundred score 2.17. The first occurrence matters most and repetition has diminishing returns.
- **$b$ controls length normalization.** The term $1 - b + b \lvert d \rvert / \text{avgdl}$ is 1 for an average-length document, larger for long ones (which lowers the score) and smaller for short ones. $b = 0$ turns it off and $b = 1$ applies it fully.

Common defaults are $k_1$ between 1.2 and 2.0 and $b = 0.75$.

```python
def bm25_tf_part(f, k1=1.2):
    return f * (k1 + 1) / (f + k1)


assert round(bm25_tf_part(1), 2) == 1.00
assert round(bm25_tf_part(2), 2) == 1.38
assert round(bm25_tf_part(5), 2) == 1.77
assert round(bm25_tf_part(100), 2) == 2.17        # the ceiling is k1 + 1 = 2.2


def bm25_idf(term, postings, n_docs):
    n_t = len(postings.get(term, {}))
    return math.log(1 + (n_docs - n_t + 0.5) / (n_t + 0.5))


def bm25_search(query, postings, lengths, k1=1.2, b=0.75):
    """Score only documents that share a term with the query. Returns [(doc_id, score)] best first."""
    n_docs = len(lengths)
    avgdl = sum(lengths) / n_docs
    scores = defaultdict(float)
    for term in tokenize(query):
        idf = bm25_idf(term, postings, n_docs)
        for doc_id, f in postings.get(term, {}).items():
            norm = 1 - b + b * lengths[doc_id] / avgdl
            scores[doc_id] += idf * f * (k1 + 1) / (f + k1 * norm)
    return sorted(scores.items(), key=lambda item: -item[1])


def test_bm25_ranking():
    assert bm25_idf("market", POSTINGS, 5) > bm25_idf("cat", POSTINGS, 5) > bm25_idf("the", POSTINGS, 5)

    scores = dict(bm25_search("cat", POSTINGS, LENGTHS))
    assert set(scores) == {0, 1, 4}               # only documents containing "cat" are scored
    assert scores[4] > scores[0] > scores[1]      # tf = 2 first; then the shorter of the two tf = 1 documents

    no_norm = dict(bm25_search("cat", POSTINGS, LENGTHS, b=0))
    assert no_norm[0] == no_norm[1]               # without length normalization, equal tf means equal score
    assert scores[4] / scores[0] < 2              # twice the occurrences, well under twice the score

    assert bm25_search("feline pets", POSTINGS, LENGTHS)[0][0] == 2    # matches on "pets" only
    assert bm25_search("kitten", POSTINGS, LENGTHS) == []              # vocabulary mismatch: nothing
```

The cost of a query is proportional to the total length of the posting lists of its terms, not to the size of the collection.

The last assertion is the limit of every lexical method. A query for "kitten" finds nothing in a corpus full of cats. This **vocabulary mismatch** is the problem dense retrieval was built to solve.

## Dense retrieval: matching meaning

### Embeddings

An **embedding model** maps a text to a vector of a few hundred to a few thousand numbers, built so that texts with similar meaning land near each other. "How do I reset my password" and "I forgot my login credentials" share almost no words and should get nearby vectors. Retrieval becomes geometry: embed every document once ahead of time, embed the query when it arrives, and return the documents whose vectors are nearest.

The model is usually a [transformer encoder](./transformers). The retrieval setup is called a **bi-encoder** because the query and the document go through the model separately. That separation is what makes it scale, since all document vectors are computed offline. It is also its weakness: the model must squeeze everything about a document into one vector without knowing what will be asked.

### How embedding models are trained

Nobody labels what each dimension should mean. The model is trained by **contrastive learning**: show it pairs that should be close and pairs that should be far apart, and adjust it until the geometry agrees.

Training data is pairs $(q, d^+)$ of a query and a passage known to answer it. For each query the loss also needs **negatives**, passages that do not answer it. The standard loss is **InfoNCE**. For one query with one positive and a set of negatives:

$$\mathcal{L} = -\log \frac{\exp(s(q, d^+)/\tau)}{\sum_{i} \exp(s(q, d_i)/\tau)}$$

where $s$ is the similarity between two embeddings, the sum runs over the positive and all the negatives, and $\tau$ is a temperature. This is exactly a [softmax cross-entropy](../math/information-theory) over the candidates: the model is asked "which of these passages goes with this query?" and is penalized for putting probability on the wrong ones. Lowering the loss pulls $q$ toward $d^+$ and pushes it away from every $d_i$.

Two practical ideas make this work:

- **In-batch negatives.** In a batch of $B$ pairs, the other $B - 1$ passages serve as negatives for each query at no extra cost. This is why embedding models are trained with large batches.
- **Hard negatives.** Random passages are too easy to tell apart. Training improves when some negatives are passages that look relevant and are not, for example the top BM25 results that do not contain the answer.

```python
import numpy as np


def info_nce(sim_matrix, temperature=0.05):
    """sim_matrix[i, j] = similarity of query i and passage j. Passage i is the positive for query i."""
    logits = sim_matrix / temperature
    logits = logits - logits.max(axis=1, keepdims=True)                 # numerical stability
    log_probs = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    return -np.mean(np.diag(log_probs))


aligned = np.array([[0.9, 0.1, 0.0], [0.2, 0.8, 0.1], [0.0, 0.1, 0.9]])    # positives score highest
confused = np.array([[0.1, 0.9, 0.0], [0.8, 0.2, 0.1], [0.0, 0.9, 0.1]])   # positives score low
assert info_nce(aligned) < 0.01 < info_nce(confused)
assert np.isclose(info_nce(np.zeros((4, 4))), np.log(4))                   # no information: uniform guess
```

Sentence-BERT and why raw BERT vectors compare poorly are in [Transformer-era NLP](../nlp/transformer-era-nlp#sentence-embeddings).

### Similarity metrics

Three ways to compare two vectors $u$ and $v$:

| Metric | Formula | Larger means |
|---|---|---|
| Dot product | $u \cdot v$ | More similar. Sensitive to vector length. |
| Cosine similarity | $\dfrac{u \cdot v}{\lVert u \rVert \lVert v \rVert}$ | More similar. Ignores length, compares direction. |
| Euclidean distance | $\lVert u - v \rVert$ | Less similar |

For vectors of length 1 the three agree. Cosine similarity equals the dot product, and

$$\lVert u - v \rVert^2 = \lVert u \rVert^2 + \lVert v \rVert^2 - 2\,u \cdot v = 2 - 2\,u \cdot v$$

so the nearest vector by distance is the one with the largest dot product. This is why many systems normalize every embedding once and then use plain dot products, the cheapest of the three. Use the metric the embedding model was trained with. If the model was trained on unnormalized dot products, vector length carries information and normalizing throws it away. The geometry behind these formulas is in [Linear algebra for ML](../math/linear-algebra).

### Exact search

The baseline is to compare the query with every vector. For $N$ vectors of dimension $d$ that is one matrix-vector product, $O(Nd)$ time.

```python
def normalize(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def knn_exact(query, vectors, k):
    """Indices of the k vectors with the largest dot product, best first. O(N d)."""
    scores = vectors @ query
    top = np.argpartition(-scores, k - 1)[:k]          # the k best in O(N), unordered
    return top[np.argsort(-scores[top])]               # sort only those k


rng = np.random.default_rng(0)
centers = rng.normal(size=(20, 32))                    # 20 topics in 32 dimensions
VECTORS = normalize(centers[rng.integers(0, 20, size=4000)] + 0.35 * rng.normal(size=(4000, 32))).astype(np.float32)
QUERIES = normalize(centers[rng.integers(0, 20, size=50)] + 0.35 * rng.normal(size=(50, 32))).astype(np.float32)

nearest = knn_exact(QUERIES[0], VECTORS, k=5)
scores = VECTORS @ QUERIES[0]
assert np.isclose(scores[nearest[0]], scores.max())
assert list(scores[nearest]) == sorted(scores[nearest], reverse=True)

# For unit vectors, smallest distance and largest dot product pick the same neighbor.
assert np.argmin(np.linalg.norm(VECTORS - QUERIES[0], axis=1)) == nearest[0]
```

Exact search is the right choice more often than vector-database marketing suggests. One million 768-dimensional `float32` vectors take $10^6 \times 768 \times 4$ bytes, about 3 GB, and a scan of them is a single well-optimized matrix product. It gives perfect recall and has no parameters to tune. The methods below are for when that scan is too slow or the vectors no longer fit in memory.

## Approximate nearest neighbor indexes

Beyond a few million vectors, or at high query rates, systems use **approximate nearest neighbor (ANN)** search: return almost the same neighbors while examining a small fraction of the collection. The quality of an ANN index is its **recall**: the fraction of the true top-$k$ neighbors that it returns. Every index exposes a knob that trades recall for speed.

Why not a tree, as for one-dimensional data? Structures such as k-d trees work in a handful of dimensions and degrade toward a full scan in hundreds, a symptom of the curse of dimensionality. The practical indexes take three different routes: search only part of the space (IVF), walk a graph of neighbors (HNSW), or shrink the vectors (PQ).

Why random projections preserve distances at all is proved in [Random projections and the Johnson-Lindenstrauss lemma](../ml/features-and-dimensionality#random-projections-and-the-johnson-lindenstrauss-lemma).

### IVF: search only the nearest clusters

An **inverted file index (IVF)** partitions the vectors with [k-means](../ml/clustering) into `nlist` clusters and stores, for each cluster, the list of vectors assigned to it. A query is compared with the `nlist` centroids, and then only the vectors in the `nprobe` closest clusters are scanned.

The cost per query is roughly $\text{nlist} + \text{nprobe} \cdot N / \text{nlist}$ comparisons. With $N = 10^6$, $\text{nlist} = 1000$ and $\text{nprobe} = 10$, that is $1000 + 10 \times 1000 = 11{,}000$ comparisons where a full scan needs a million.

It is approximate because a true neighbor can sit just across a cluster boundary, in a cluster that was not probed. Raising `nprobe` fixes that at the price of speed. At `nprobe = nlist` it is exact search again.

```python
def kmeans(x, k, iters=10, seed=0):
    rng = np.random.default_rng(seed)
    centroids = x[rng.choice(len(x), size=k, replace=False)].copy()
    for _ in range(iters):
        assign = np.argmax(x @ centroids.T, axis=1)            # nearest centroid for unit vectors
        for j in range(k):
            members = x[assign == j]
            if len(members):
                centroids[j] = members.mean(axis=0)
    return centroids, np.argmax(x @ centroids.T, axis=1)


class IVFIndex:
    def __init__(self, vectors, nlist):
        self.vectors = vectors
        self.centroids, assign = kmeans(vectors, nlist)
        self.lists = [np.flatnonzero(assign == j) for j in range(nlist)]

    def search(self, query, k, nprobe):
        probe = np.argsort(-(self.centroids @ query))[:nprobe]         # closest clusters
        candidates = np.concatenate([self.lists[j] for j in probe])
        scores = self.vectors[candidates] @ query
        return candidates[np.argsort(-scores)[:k]], len(candidates)


def mean_recall(index, nprobe, k=10):
    hits = scanned = 0
    for query in QUERIES:
        truth = set(knn_exact(query, VECTORS, k))
        found, n = index.search(query, k, nprobe)
        hits += len(truth & set(found))
        scanned += n
    return hits / (k * len(QUERIES)), scanned / len(QUERIES)


def test_ivf_trades_recall_for_speed():
    index = IVFIndex(VECTORS, nlist=40)
    recall_1, scanned_1 = mean_recall(index, nprobe=1)
    recall_5, scanned_5 = mean_recall(index, nprobe=5)
    recall_all, scanned_all = mean_recall(index, nprobe=40)
    assert recall_1 <= recall_5 <= recall_all == 1.0           # probing everything is exact
    assert scanned_1 < scanned_5 < scanned_all == len(VECTORS)
    assert recall_5 > 0.9 and scanned_5 < 0.3 * len(VECTORS)   # most of the recall, a fraction of the work
```

### HNSW: walk a graph of neighbors

**Hierarchical navigable small world (HNSW)** indexes take a different view. Connect every vector to a handful of its near neighbors, forming a graph. To search, start somewhere and repeatedly step to whichever neighbor is closest to the query. When no neighbor is closer than where you stand, stop.

A graph of only short links would need many steps to cross the space. HNSW adds a hierarchy, the same idea as a [skip list](../dsa/linked-lists). Each vector is placed in layer 0, and with exponentially decreasing probability also in layers 1, 2 and up. Upper layers hold few nodes, so their links span long distances.

<figure>
<svg viewBox="0 0 440 262" width="440" role="img" aria-label="Three layers of a graph with fewer nodes at the top; a search path enters at the top layer and descends to the bottom layer near the query">
  <defs><marker id="ah-hnsw" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M10 74 L430 74" stroke-opacity="0.25"/>
    <path d="M90 40 L330 40" stroke-opacity="0.45"/>
    <circle cx="90" cy="40" r="5" fill="currentColor" fill-opacity="0.15"/>
    <circle cx="330" cy="40" r="5" fill="currentColor" fill-opacity="0.15"/>
    <path d="M10 154 L430 154" stroke-opacity="0.25"/>
    <path d="M90 120 L190 130" stroke-opacity="0.45"/>
    <path d="M190 130 L330 120" stroke-opacity="0.45"/>
    <path d="M330 120 L400 132" stroke-opacity="0.45"/>
    <circle cx="90" cy="120" r="5" fill="currentColor" fill-opacity="0.15"/>
    <circle cx="190" cy="130" r="5" fill="currentColor" fill-opacity="0.15"/>
    <circle cx="330" cy="120" r="5" fill="currentColor" fill-opacity="0.15"/>
    <circle cx="400" cy="132" r="5" fill="currentColor" fill-opacity="0.15"/>
    <path d="M10 244 L430 244" stroke-opacity="0.25"/>
    <path d="M40 224 L90 210" stroke-opacity="0.45"/>
    <path d="M90 210 L140 230" stroke-opacity="0.45"/>
    <path d="M140 230 L190 220" stroke-opacity="0.45"/>
    <path d="M190 220 L240 236" stroke-opacity="0.45"/>
    <path d="M240 236 L285 218" stroke-opacity="0.45"/>
    <path d="M285 218 L330 210" stroke-opacity="0.45"/>
    <path d="M330 210 L370 234" stroke-opacity="0.45"/>
    <path d="M370 234 L400 222" stroke-opacity="0.45"/>
    <circle cx="40" cy="224" r="5" fill="currentColor" fill-opacity="0.15"/>
    <circle cx="90" cy="210" r="5" fill="currentColor" fill-opacity="0.15"/>
    <circle cx="140" cy="230" r="5" fill="currentColor" fill-opacity="0.15"/>
    <circle cx="190" cy="220" r="5" fill="currentColor" fill-opacity="0.15"/>
    <circle cx="240" cy="236" r="5" fill="currentColor" fill-opacity="0.15"/>
    <circle cx="285" cy="218" r="5" fill="currentColor" fill-opacity="0.15"/>
    <circle cx="330" cy="210" r="5" fill="currentColor" fill-opacity="0.15"/>
    <circle cx="370" cy="234" r="5" fill="currentColor" fill-opacity="0.15"/>
    <circle cx="400" cy="222" r="5" fill="currentColor" fill-opacity="0.15"/>
    <path d="M90 40 L330 40 L330 120 L330 210 L285 218" stroke-width="2" marker-end="url(#ah-hnsw)"/>
    <path d="M291 227 L301 237 M291 237 L301 227" stroke-width="2"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="10" y="22" text-anchor="start" font-size="12" font-weight="600">Layer 2: few nodes, long links</text>
    <text x="10" y="102" text-anchor="start" font-size="12" font-weight="600">Layer 1</text>
    <text x="10" y="192" text-anchor="start" font-size="12" font-weight="600">Layer 0: every vector, short links</text>
    <text x="300" y="252" text-anchor="middle" font-size="12">query</text>
    <text x="58" y="44" text-anchor="middle" font-size="12">entry</text>
  </g>
</svg>
<figcaption>HNSW search. Start at the top layer, move greedily toward the query along long links, drop a layer when no neighbor is closer, and finish among the short links of layer 0.</figcaption>
</figure>

Search begins at an entry point in the top layer and moves greedily. When it can get no closer, it drops to the next layer and continues from the same node. The top layers cover distance quickly and the bottom layer makes the fine adjustments. At layer 0 the search keeps a list of the best `efSearch` candidates found so far instead of a single one, which protects it against getting stuck at a local best. The number of steps grows roughly with $\log N$.

Three parameters matter:

| Parameter | Meaning | Effect of raising it |
|---|---|---|
| `M` | Links per node | Better recall, more memory, slower build |
| `efConstruction` | Candidate list size while building | Better graph, slower build |
| `efSearch` | Candidate list size while querying | Better recall, slower queries |

HNSW gives high recall at low latency and is the default index in many vector databases. Its costs are memory, since the full vectors and the graph links both live in RAM, and awkward deletions, since removing a node leaves holes in the graph that have to be patched or cleaned up later.

### Product quantization: shrink the vectors

The first two methods reduce how many vectors are examined. **Product quantization (PQ)** reduces how big each vector is, so that more fit in memory and each comparison is cheaper.

Split each $d$-dimensional vector into $m$ equal pieces. For each piece position, run k-means over that piece of all the vectors to learn a codebook of 256 centroids. Then replace each piece by the index of its nearest centroid, which fits in one byte. A vector becomes $m$ bytes.

A 768-dimensional `float32` vector is 3,072 bytes. With $m = 96$ it becomes 96 bytes, a 32-fold reduction. A billion such vectors go from about 3 TB to under 100 GB.

Distances are computed without decompressing. For a query, first build a small table: for each of the $m$ positions, the similarity of the query's piece to each of the 256 centroids. The approximate similarity to any stored vector is then the sum of $m$ table lookups. This is **asymmetric distance computation**: the query stays exact and only the stored vectors are approximated.

```python
class PQIndex:
    def __init__(self, vectors, m, n_codes=64):
        self.m = m
        self.pieces = np.split(np.arange(vectors.shape[1]), m)
        self.codebooks = []
        codes = []
        for dims in self.pieces:
            sub = vectors[:, dims]
            centroids = sub[np.random.default_rng(1).choice(len(sub), n_codes, replace=False)].copy()
            for _ in range(8):                                           # k-means with Euclidean distance
                dist = ((sub[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
                assign = dist.argmin(axis=1)
                for j in range(n_codes):
                    if np.any(assign == j):
                        centroids[j] = sub[assign == j].mean(axis=0)
            self.codebooks.append(centroids)
            codes.append(((sub[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2).argmin(axis=1))
        self.codes = np.stack(codes, axis=1).astype(np.uint8)            # shape (N, m): m bytes per vector

    def search(self, query, k):
        tables = [book @ query[dims] for book, dims in zip(self.codebooks, self.pieces)]
        scores = sum(table[self.codes[:, i]] for i, table in enumerate(tables))   # m lookups per vector
        return np.argsort(-scores)[:k]


def test_pq_compresses_and_still_finds_neighbors():
    pq = PQIndex(VECTORS, m=16)
    assert VECTORS.nbytes // pq.codes.nbytes == 8              # 32 floats (128 bytes) become 16 bytes

    def recall(shortlist):
        hits = 0
        for query in QUERIES:
            truth = set(knn_exact(query, VECTORS, 10))
            hits += len(truth & set(pq.search(query, shortlist)))
        return hits / (10 * len(QUERIES))

    assert recall(10) < 0.5                # compressed scores are too coarse to pick the exact top 10
    assert recall(100) > 0.9               # but a shortlist of 100 (2.5% of the data) holds almost all of them
```

The test shows the usual way PQ is used. Its scores are approximations, and on this tightly clustered data its own top 10 recovers under half of the true top 10, while a shortlist of 100 contains over 90% of them. The standard remedy is to fetch a longer shortlist with the compressed codes and **re-score** it with the full-precision vectors kept on disk.

### Choosing an index

| Index | Speed | Memory | Recall | Use when |
|---|---|---|---|---|
| Flat (exact) | Slow at scale | Full vectors | 100% | Up to a few million vectors, or when recall must be perfect |
| IVF | Fast | Full vectors plus small lists | Tunable with `nprobe` | Large collections, simple to build and update |
| HNSW | Fastest at high recall | Full vectors plus graph | High, tunable with `efSearch` | Latency matters and everything fits in RAM |
| IVF + PQ | Fast | Smallest | Lower, restored by re-scoring | Collections too large for RAM |

These combine. IVF with PQ is the classic recipe for billion-scale search: clusters cut the number of candidates and codes shrink each one.

Real queries usually carry **filters** too ("only documents this user may see", "only from 2026"). Filtering after the ANN search can leave too few results. Filtering before it can break the index's assumptions. How well a vector database handles filtered search is one of the main practical differences between them.

## Hybrid search and rank fusion

Sparse and dense retrieval fail in different places.

| | Sparse (BM25) | Dense (embeddings) |
|---|---|---|
| Matches | Exact terms | Meaning |
| Strong on | Names, codes, IDs, rare jargon | Paraphrases, natural-language questions |
| Fails on | Different words for the same idea | Exact strings and domains unlike its training data |
| Needs | An inverted index, no training | A model and a vector index |

A query for error code `E4012` needs lexical matching, because an embedding model has no idea what that string means. A query for "my card didn't go through" needs semantic matching. Running both and merging the results, called **hybrid search**, is more robust than either.

Merging is not as simple as adding scores. BM25 scores are unbounded and depend on the collection. Cosine similarities live between -1 and 1. **Reciprocal rank fusion (RRF)** avoids the problem by using only ranks:

$$\text{RRF}(d) = \sum_{\text{lists } r} \frac{1}{k + \text{rank}_r(d)}$$

with $k$ a constant, commonly 60. A document near the top of several lists beats one that tops a single list. The constant damps the influence of the very first positions, so no single list can dominate.

Worked example with $k = 60$. Document A is ranked 1st by BM25 and 3rd by the dense retriever. Document B is ranked 2nd by both. Document C is 1st in the dense list and absent from the BM25 list.

- A: $1/61 + 1/63 = 0.03227$
- B: $1/62 + 1/62 = 0.03226$
- C: $1/61 = 0.01639$

A and B are nearly tied, and both are far ahead of C. Agreement between methods counts for more than one method's enthusiasm.

```python
def reciprocal_rank_fusion(ranked_lists, k=60):
    scores = defaultdict(float)
    for ranking in ranked_lists:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] += 1 / (k + rank)
    return sorted(scores, key=lambda doc: -scores[doc])


bm25_list = ["A", "B", "D"]
dense_list = ["C", "B", "A"]
assert reciprocal_rank_fusion([bm25_list, dense_list]) == ["A", "B", "C", "D"]
assert round(1 / 61 + 1 / 63, 5) == 0.03227 and round(2 / 62, 5) == 0.03226
```

A third family sits between the two: **learned sparse** models, such as SPLADE, use a transformer to produce term weights for an inverted index, including weights for related words the text never used.

## Rerankers

First-stage retrieval is built for speed over millions of items, so it never looks at the query and a document together. A **reranker** does, on a short list.

A **cross-encoder** takes the query and one candidate concatenated as a single input and outputs one relevance score. Every query token can attend to every document token, so the model can check whether the passage really answers the question and not just whether it is on the same topic. Nothing can be precomputed, and each candidate costs a full model pass. Reranking 100 candidates means 100 passes per query, which is affordable. Reranking a million is not.

This gives the familiar funnel: retrieve around 100 candidates cheaply, rerank them, keep 5 to 10.

| Model | Query and document meet | Precomputed per document | Cost per query |
|---|---|---|---|
| Bi-encoder | Only as two finished vectors | One vector | One encoding plus an index lookup |
| Late interaction (ColBERT) | Token vectors compared at query time | One vector per token | Moderate. Much larger index. |
| Cross-encoder | Inside the model, at every layer | Nothing | One model pass per candidate |

**Late interaction** is the middle option. It stores a vector for every token of every document. The score sums, over the query's tokens, each token's best match among the document's tokens. It is more precise than one vector per document and far cheaper than a cross-encoder, at the price of an index many times larger.

One rule holds for every funnel: **a reranker can only reorder what the first stage found.** If the right passage is not among the candidates, no reranker can recover it. First-stage recall is the ceiling for the whole system.

## Chunking

Embedding models have a length limit, and a single vector for a long document blurs its many topics into an average that is close to nothing in particular. So documents are split into **chunks** and each chunk is indexed separately. [Evaluation and RAG](./evaluation-and-rag#chunking) covers the mechanics with code. The trade-off is what matters here:

| Chunk size | Benefit | Cost |
|---|---|---|
| Small (a few sentences) | Each vector means one thing. Precise matches. | The match may lack the surrounding context needed to use it. |
| Large (a page) | Self-contained context | The vector is a blur of several ideas. Wasted prompt space. |

Three practices help regardless of size:

- **Split on structure.** Break at headings, paragraphs and function boundaries, not at a fixed character count that cuts sentences in half.
- **Overlap** neighboring chunks slightly so that a fact straddling a boundary is whole in at least one of them.
- **Retrieve small, return large.** Index small chunks for precision, and when one matches, hand the model its enclosing section. Prepending the document title or a one-line summary to each chunk before embedding has a similar effect, since a chunk that says only "it increased by 12%" is unfindable on its own.

## Measuring retrieval

Retrieval is measured against a set of queries for which the relevant documents are known. Without such a set, every change to chunking, models or parameters is a guess.

- **Recall@k.** Of the relevant documents, what fraction appears in the top $k$? This is the first-stage metric, because it bounds what any later stage can do.
- **Precision@k.** Of the top $k$ results, what fraction is relevant?
- **MRR (mean reciprocal rank).** The average over queries of $1/\text{rank}$ of the first relevant result. Suited to tasks with one right answer.
- **nDCG@k (normalized discounted cumulative gain).** Handles graded relevance (a result can be perfect, partly useful or useless) and rewards putting the best results first.

nDCG is built in two steps. **Discounted cumulative gain** adds up the relevance grades of the returned results, each divided by a discount that grows with its position:

$$\text{DCG@}k = \sum_{i=1}^{k} \frac{rel_i}{\log_2(i + 1)}$$

The discount is 1 at position 1, about 1.58 at position 2 and 2 at position 3, so a good result is worth less the further down it is. DCG depends on how many good results exist for the query, so it is divided by the DCG of the ideal ordering:

$$\text{nDCG@}k = \frac{\text{DCG@}k}{\text{IDCG@}k}$$

which puts it between 0 and 1. The ideal ordering is built from every document judged relevant for the query, including any the system failed to return, so missing a good document lowers nDCG too. Worked example: a system returns results with grades $[3, 0, 2]$, and these are the only relevant documents for the query.

$$\text{DCG} = \frac{3}{1} + \frac{0}{1.585} + \frac{2}{2} = 4.0 \qquad \text{IDCG} = \frac{3}{1} + \frac{2}{1.585} + \frac{0}{2} = 4.262 \qquad \text{nDCG} = 0.939$$

```python
def recall_at_k(ranked, relevant, k):
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def dcg(grades):
    return sum(g / math.log2(i + 1) for i, g in enumerate(grades, start=1))


def ndcg(grades, k, all_judged=None):
    """grades: relevance of the returned results in order. all_judged: grades of every relevant
    document for the query (defaults to the returned ones, as in the worked example)."""
    pool = grades if all_judged is None else all_judged
    ideal = dcg(sorted(pool, reverse=True)[:k])
    return dcg(grades[:k]) / ideal if ideal > 0 else 0.0


assert recall_at_k(["d7", "d2", "d9", "d4"], relevant=["d2", "d4", "d5"], k=3) == 1 / 3
assert round(dcg([3, 0, 2]), 3) == 4.0
assert round(ndcg([3, 0, 2], k=3), 3) == 0.939
assert ndcg([3, 2, 0], k=3) == 1.0                    # already in the ideal order
assert ndcg([0, 2, 3], k=3) < ndcg([3, 0, 2], k=3)    # same results, worse order
assert ndcg([3, 2, 0], k=3, all_judged=[3, 3, 2]) < 1  # a grade-3 document was never returned
```

Do not confuse two things both called recall. **ANN recall** compares an approximate index with exact search over the same vectors, and measures the index. **Retrieval recall** compares results with human relevance judgments, and measures the whole system. An index with 99% ANN recall on top of a poor embedding model faithfully returns the wrong documents.

Precision@k, MAP and the exponential-gain form of nDCG are compared in [Recommender systems and learning to rank](../ml/recommender-systems#measuring-a-ranked-list).

## Common traps

- **Reaching for a vector database first.** Try BM25 and exact search on your data before anything approximate. They are strong baselines and sometimes the final answer.
- **Dense only.** Embeddings miss exact identifiers, names and codes. Hybrid search is the safer default.
- **Adding raw scores from different retrievers.** They are on different scales. Fuse by rank, or normalize deliberately.
- **Mismatched metric.** Searching with cosine similarity over vectors from a model trained for dot product, or the reverse.
- **Different models for queries and documents**, or forgetting the query or passage prefix that some embedding models require.
- **Changing the embedding model without re-embedding the collection.** Vectors from different models are not comparable.
- **Tuning the reranker when first-stage recall is the problem.**
- **Evaluating by looking at a few queries.** Build a labeled set, even a small one.
- **Default ANN parameters.** Measure recall against exact search on a sample of your own data.
- **Chunks that cannot stand alone.** A chunk full of pronouns and "as shown above" matches nothing.

## Explain it simply

Imagine finding a recipe in a huge library. The first way is the index at the back of each book: look up "garlic" and "pasta" and take the books that list both, favoring rare words over common ones. That is keyword search, and BM25 is its scoring rule. It fails if the book says "spaghetti" and you said "pasta". The second way is a librarian who has read everything and shelved the books so that similar ones stand together, whatever words they use. You describe what you want, the librarian walks to the right shelf, and you take what is nearby. That is embedding search. The shelves are so long that the librarian uses shortcuts: check only the most promising aisles (IVF), follow signs from one book to its nearest relatives (HNSW), or work from short summary cards instead of full books (PQ). The best libraries use both methods, merge the two piles, and then have an expert read the top hundred candidates carefully to pick the best five. That expert is the reranker.

## Practice questions

1. Why can an inverted index answer a query without looking at most of the collection?
2. In BM25, what do $k_1$ and $b$ control? With $k_1 = 1.2$ and no length normalization, how much does the term-frequency factor grow from one occurrence to two?
3. A collection has 1,000 documents. One term appears in 10 of them and another in 500. Compute the BM25 IDF of each.
4. Explain the InfoNCE loss in one sentence. What are in-batch negatives and why do hard negatives help?
5. Show that for unit-length vectors, ranking by Euclidean distance and by dot product give the same order.
6. An IVF index has $N = 10^7$ vectors and `nlist = 4000`. About how many comparisons does a query make at `nprobe = 20`? What happens to recall and speed as `nprobe` rises?
7. Why does HNSW have layers? What does `efSearch` trade?
8. A 1,024-dimensional `float32` vector is product-quantized with $m = 64$ and 256 centroids per piece. How many bytes does it take and what is the compression ratio?
9. Document X is ranked 1st by BM25 and 10th by dense retrieval. Document Y is ranked 4th by both. Which wins under RRF with $k = 60$?
10. Compute nDCG@3 for results with relevance grades $[1, 3, 0]$, assuming no other relevant documents exist.

::: details Answers
1. It stores, for each term, the list of documents that contain it. A query reads only the lists for its own terms, so documents that share no term with the query are never visited.
2. $k_1$ controls how quickly repeated occurrences stop adding score (saturation). $b$ controls how strongly long documents are penalized. The factor is $f(k_1+1)/(f+k_1)$: 1.00 for $f = 1$ and $2 \times 2.2 / 3.2 = 1.375$ for $f = 2$, an increase of 0.375.
3. For 10 documents: $\ln(1 + 990.5/10.5) = \ln(95.3) \approx 4.56$. For 500: $\ln(1 + 500.5/500.5) = \ln 2 \approx 0.69$.
4. It is a softmax cross-entropy that asks the model to pick the matching passage for a query out of a set of candidates. In-batch negatives reuse the other queries' positives in the same batch as negatives. Hard negatives are passages that look relevant and are not, and they force the model to learn fine distinctions that random negatives never test.
5. $\lVert u - v \rVert^2 = \lVert u \rVert^2 + \lVert v \rVert^2 - 2 u \cdot v = 2 - 2 u \cdot v$ when both have length 1. Distance decreases exactly as the dot product increases, so the orders match.
6. $4000 + 20 \times 10^7 / 4000 = 4000 + 50{,}000 = 54{,}000$ comparisons, against ten million for a full scan. Raising `nprobe` raises recall and lowers speed, reaching exact search at `nprobe = nlist`.
7. Upper layers contain few nodes joined by long links, so the search crosses the space in a few hops before refining among short links at the bottom. `efSearch` is the number of candidates kept during the search: larger values raise recall and query time.
8. 64 bytes, down from $1024 \times 4 = 4096$ bytes: a 64-fold reduction.
9. X: $1/61 + 1/70 = 0.01639 + 0.01429 = 0.03068$. Y: $2/64 = 0.03125$. Y wins.
10. DCG $= 1/1 + 3/1.585 + 0 = 2.893$. Ideal order is $[3, 1, 0]$ with DCG $= 3 + 1/1.585 = 3.631$. nDCG $= 2.893 / 3.631 \approx 0.797$.
:::

## Further reading

- [Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/) by Manning, Raghavan and Schütze. Free online. Inverted indexes, TF-IDF, BM25 and evaluation.
- [The Probabilistic Relevance Framework: BM25 and Beyond](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf) by Robertson and Zaragoza. Where the BM25 formula comes from.
- [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906) by Karpukhin et al. Bi-encoders with in-batch and hard negatives.
- [Product Quantization for Nearest Neighbor Search](https://inria.hal.science/inria-00514462v2/document) by Jégou, Douze and Schmid. PQ and its combination with an inverted file.
- [Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs](https://arxiv.org/abs/1603.09320) by Malkov and Yashunin. The HNSW paper.
- [The Faiss library](https://arxiv.org/abs/2401.08281) by Douze et al., and the [Faiss wiki](https://github.com/facebookresearch/faiss/wiki) (MIT license). A practical guide to index types and how to choose among them.
- [Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf) by Cormack, Clarke and Büttcher.
- [Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085) by Nogueira and Cho, and [ColBERT](https://arxiv.org/abs/2004.12832) by Khattab and Zaharia. Cross-encoder reranking and late interaction.
- [BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models](https://arxiv.org/abs/2104.08663) by Thakur et al. Shows how well BM25 holds up against dense models outside their training domain.
