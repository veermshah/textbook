---
title: "Evaluation and RAG"
description: "How LLMs are measured (benchmarks, contamination, LLM-as-judge) and how retrieval-augmented generation works: chunking, embeddings, vector search and reranking."
seoTitle: "LLM evaluation and RAG (retrieval-augmented generation)"
reviewed: "2026-12-12"
---

# Evaluation and RAG

**LLM evaluation** measures what a model can do, with benchmarks, human ratings or another model as judge. **Retrieval-augmented generation (RAG)** improves answers by retrieving relevant documents and adding them to the prompt before the model responds.

## Where this fits

The earlier chapters built a model ([Transformers](./transformers)), trained it ([pretraining](./tokenization-and-pretraining), [fine-tuning](./fine-tuning)) and ran it ([Inference](./inference)). Two practical questions remain, and this chapter takes them in turn.

- **Is the model any good?** Evaluation is how you find out. It is harder than it sounds, because the output is free text and because the numbers people quote are easy to misread.
- **How do you give the model knowledge it was never trained on?** Retrieval-augmented generation (RAG) fetches relevant text at question time and puts it in the prompt.

They belong together for a practical reason: a RAG system is the first thing most people build on top of an LLM, and it is impossible to improve one without measuring it. The retrieval half of this chapter leans on the ranking metrics from [Evaluation metrics](../ml/evaluation-metrics) and the embeddings from [Classification and embeddings](../nlp/pre-transformer-nlp).

## Evaluation

### Why it is hard

For a classifier, evaluation is simple: compare the predicted label with the true label. A language model breaks every assumption behind that.

- **Many right answers.** A correct summary can be worded a thousand ways.
- **Many dimensions.** An answer can be accurate but unhelpful, fluent but false, right but unsafe.
- **The test may have been seen.** The model was trained on a large fraction of the public internet, which is where public test sets live.
- **The setup changes the score.** The prompt wording, the number of examples shown, the decoding settings and the answer-extraction rule all move the number.

Every evaluation method is a compromise between being cheap, being reproducible and actually measuring what you care about.

### The main families

| Method | How the output is scored | Strength | Weakness |
|---|---|---|---|
| Perplexity | Probability the model gives to held-out text | Cheap, no generation needed | Says little about usefulness, not comparable across tokenizers |
| Reference overlap | Word or n-gram overlap with a reference answer (exact match, F1, BLEU, ROUGE) | Automatic, reproducible | Penalizes correct answers that use different words |
| Multiple choice | Is the selected option correct? | Unambiguous scoring | Tests recognition, not generation. Guessing gives a floor |
| Functional correctness | Does the generated code pass hidden tests? | Measures what matters for code | Only as good as the tests |
| Human judgment | People rate or compare outputs | The gold standard for quality | Slow, expensive, noisy |
| LLM-as-judge | Another model rates or compares outputs | Scales like automation, reads like a human | Inherits the judge's biases |

Some landmarks you will see cited:

- **MMLU** (Hendrycks et al., 2020): multiple-choice questions across 57 subjects, four options each, so random guessing scores 25%.
- **HumanEval** (Chen et al., 2021): 164 hand-written Python programming problems, each checked by unit tests.
- **SWE-bench** (Jimenez et al., 2023): 2,294 real GitHub issues from 12 Python repositories. The model must produce a patch that makes the repository's failing tests pass. It moved code evaluation from single functions to whole codebases, and it is as much an [agent benchmark](../agents/evaluation-and-safety) as a model benchmark.

### Functional correctness and pass@k

For code, overlap with a reference solution is meaningless: two correct programs can share almost no tokens. HumanEval popularized **pass@k**: generate $k$ samples for a problem and count it solved if **any** of them passes the tests.

Estimating pass@k by literally drawing $k$ samples many times is noisy. The Codex paper gives an unbiased estimator: draw $n \ge k$ samples once, count the number $c$ that pass, and compute the probability that a random subset of $k$ of them contains at least one passing sample:

$$
\text{pass@}k = \mathop{\mathbb{E}}_{\text{problems}} \left[ 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}} \right]
$$

The fraction is the chance that all $k$ chosen samples are failures.

```python
from math import comb

import numpy as np


def pass_at_k(n, c, k):
    """n samples drawn, c of them correct. Probability a random k-subset has a correct one."""
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def test_pass_at_k():
    assert pass_at_k(n=10, c=0, k=5) == 0.0
    assert pass_at_k(n=10, c=10, k=1) == 1.0
    assert np.isclose(pass_at_k(n=10, c=3, k=1), 0.3)           # pass@1 is just the success rate
    assert np.isclose(pass_at_k(n=10, c=3, k=5), 1 - comb(7, 5) / comb(10, 5))
    assert pass_at_k(10, 3, 5) > pass_at_k(10, 3, 1)            # more attempts, more chances
```

pass@1 measures how often the first answer is right. pass@10 measures whether the model can get there at all. They answer different questions, so check which one a reported number is.

Sampling many candidates and picking one with a verifier is analyzed in [Best-of-n with a verifier](./prompting-and-test-time-compute#best-of-n-with-a-verifier).

### What goes wrong with benchmarks

**Contamination.** If test questions, or close paraphrases, appeared in the training data, the model can score well by recall instead of ability. This is the LLM version of training on the test set, and nobody has to do it on purpose: public benchmarks get copied into blog posts, forums and code repositories, which then get crawled. One careful study wrote a fresh set of grade-school math problems matching a popular benchmark in style and difficulty and found that several models scored measurably lower on the new problems, with the drop correlated with signs that the original had been memorized (Zhang et al., 2024). Defenses:

- Keep a **private** test set that never touches the internet.
- Use problems created **after** the model's training cutoff, and refresh them.
- Compare performance on original and freshly rewritten versions of the same questions.
- Treat a public benchmark score as an upper bound on that skill, not a measurement of it.

**Saturation.** Once top models score near the ceiling, the remaining differences are noise and label errors. The benchmark stops discriminating and the field moves to a harder one.

**Prompt sensitivity.** The same model can move by several points when the prompt format changes. Scores from different papers are comparable only if the whole harness matches.

**Goodhart's law.** When a measure becomes a target, it stops being a good measure. A benchmark that everyone optimizes for gradually measures skill at that benchmark.

**Not your task.** A leaderboard measures average performance on someone else's distribution. Your application has its own inputs and its own definition of good. The evaluation that matters most is the one you build from your own data.

How overlap is detected and removed on the data side is in [Pretraining data](./pretraining-data#decontamination-and-benchmark-contamination).

A checklist for judging the evidence in a paper is in [Reading papers and writing design docs](../software-engineering/reading-papers-and-writing-design-docs#judging-the-evidence).

### Noise: is the difference real?

A benchmark score is an estimate from a finite sample, and it has error bars. If a model answers $n$ independent questions with true accuracy $p$, the standard error of the measured accuracy is

$$
\text{SE} = \sqrt{\frac{p(1-p)}{n}}
$$

and an approximate 95% confidence interval is the measured value plus or minus $1.96 \times \text{SE}$ (see [Statistics](../math/statistics)).

```python
def accuracy_standard_error(p, n):
    return np.sqrt(p * (1 - p) / n)


def test_benchmark_noise():
    se = accuracy_standard_error(0.80, 500)
    assert np.isclose(se, 0.0179, atol=1e-4)
    half_width = 1.96 * se
    assert np.isclose(half_width, 0.035, atol=1e-3)       # about +/- 3.5 points

    # 80% vs 82% on 500 questions: the gap is smaller than the uncertainty of either score.
    assert 0.82 - 0.80 < half_width
    # With 10,000 questions the same gap is clearly resolvable.
    assert 0.82 - 0.80 > 1.96 * accuracy_standard_error(0.80, 10_000) * 2
```

A two-point difference on a 500-question benchmark is not evidence that one model is better. Small test sets need large gaps. When two models are run on the same questions, a paired comparison (looking only at the questions where they disagree) is more sensitive than comparing two separate intervals.

### LLM-as-judge

**The idea.** Many qualities people care about, such as helpfulness, faithfulness to a source, tone or whether instructions were followed, cannot be checked by string matching. Humans can judge them but are slow. So ask a strong model to do the grading: give it the question, the answer, a rubric and optionally a reference answer, and have it return a score or a preference.

**Two formats.**

- **Pointwise:** rate one answer against a rubric (for example, 1 to 5, or pass or fail on each criterion).
- **Pairwise:** given two answers to the same question, say which is better. Pairwise judgments are usually more consistent, because comparing is easier than scoring on an absolute scale. This is the same observation that motivated [preference learning](./fine-tuning).

**Does it work?** Zheng et al. (2023) compared model judges with human judgments on open-ended conversations and found that a strong judge agreed with humans about as often as humans agreed with each other. They also documented systematic biases:

| Bias | What happens | Mitigation |
|---|---|---|
| Position bias | The judge favors an answer because of where it appears, often the first | Judge both orders and keep only consistent verdicts, or average |
| Verbosity bias | Longer answers are preferred even when they are not better | Make the rubric specific. Penalize padding explicitly |
| Self-enhancement bias | A judge may favor answers written by itself or its own family | Use a judge from a different model family, or several judges |
| Weak grading of hard content | The judge may fail to notice a wrong mathematical or logical step | Supply a reference answer. Ask it to solve first, then compare |

The position-bias mitigation is mechanical enough to show in code. The "judge" below is a stand-in function with a deliberate bias toward whatever is shown first.

```python
def biased_judge(answer_a, answer_b, quality):
    """Toy judge: prefers the better answer, but breaks near-ties in favor of the FIRST one shown."""
    if abs(quality[answer_a] - quality[answer_b]) < 0.2:
        return "first"
    return "first" if quality[answer_a] > quality[answer_b] else "second"


def debiased_verdict(x, y, quality):
    """Ask twice with the order swapped. Only trust a verdict that survives the swap."""
    v1 = biased_judge(x, y, quality)                 # x shown first
    v2 = biased_judge(y, x, quality)                 # y shown first
    winner_1 = x if v1 == "first" else y
    winner_2 = y if v2 == "first" else x
    return winner_1 if winner_1 == winner_2 else "tie"


def test_position_swap():
    quality = {"A": 0.9, "B": 0.5, "C": 0.55}
    assert debiased_verdict("A", "B", quality) == "A"        # clear win survives either order
    assert debiased_verdict("B", "A", quality) == "A"
    assert biased_judge("B", "C", quality) == "first"        # near-tie: position decides
    assert biased_judge("C", "B", quality) == "first"
    assert debiased_verdict("B", "C", quality) == "tie"      # so the swap exposes it
```

**The rule that makes a judge trustworthy:** validate it. Have humans label a sample, measure how often the judge agrees with them, and fix the rubric until agreement is acceptable. An unvalidated judge is an opinion with a number attached. Designing evaluation sets, graders and regression suites for a real product is the subject of [Evals for AI systems](../software-engineering/evals).

The same judges can produce training labels; see [Constitutional AI and RLAIF](./fine-tuning#constitutional-ai-and-rlaif).

## Retrieval-augmented generation

### The problem RAG solves

A model's knowledge is frozen in its weights at training time. Three things follow.

- It does not know anything that happened after its cutoff.
- It does not know your private data: company documents, a codebase, a user's files.
- When asked about something it does not know, it may produce a fluent, confident and wrong answer, because producing plausible text is what it was trained to do.

Retraining for every new fact is impractical. But a model is good at **reading**: if the relevant passage is in the prompt, it can usually answer from it. So turn a closed-book exam into an open-book one. Find the passages that matter for this question and put them in the context. The name comes from Lewis et al. (2020), who paired a neural retriever with a generator.

### The pipeline

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 560 220" width="560" role="img" aria-label="RAG pipeline. Indexing, done once: documents are split into chunks, each chunk is embedded, and the vectors are stored in an index. Answering, done per question: the question is embedded, the index is searched for the nearest chunks, the candidates are reranked, the best chunks are placed in the prompt and the LLM writes an answer with citations.">
  <defs><marker id="rg-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="90" y="26" width="90" height="34" rx="5"/><rect x="204" y="26" width="90" height="34" rx="5"/>
    <rect x="318" y="26" width="90" height="34" rx="5"/><rect x="432" y="26" width="110" height="34" rx="5"/>
    <path d="M180 43 H202" marker-end="url(#rg-arr)"/><path d="M294 43 H316" marker-end="url(#rg-arr)"/><path d="M408 43 H430" marker-end="url(#rg-arr)"/>
    <rect x="90" y="140" width="90" height="34" rx="5"/><rect x="204" y="140" width="90" height="34" rx="5"/>
    <rect x="318" y="140" width="90" height="34" rx="5"/><rect x="432" y="140" width="110" height="34" rx="5"/>
    <path d="M180 157 H202" marker-end="url(#rg-arr)"/><path d="M294 157 H316" marker-end="url(#rg-arr)"/><path d="M408 157 H430" marker-end="url(#rg-arr)"/>
    <path d="M487 60 V100 H249 V138" marker-end="url(#rg-arr)" stroke-dasharray="5 4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="42" y="40">Indexing</text><text x="42" y="56" font-size="12">(once)</text>
    <text x="135" y="48">Documents</text><text x="249" y="48">Chunk</text><text x="363" y="48">Embed</text><text x="487" y="48">Vector index</text>
    <text x="42" y="154">Answering</text><text x="42" y="170" font-size="12">(per query)</text>
    <text x="135" y="162">Embed query</text><text x="249" y="162">Search</text><text x="363" y="162">Rerank</text><text x="487" y="162">Prompt + LLM</text>
    <text x="249" y="196" font-size="12">top 50 to 100</text><text x="363" y="196" font-size="12">top 3 to 10</text><text x="487" y="196" font-size="12">answer, with sources</text>
  </g>
</svg>
</div>
<figcaption>The two phases of RAG. Indexing is done ahead of time. Answering runs for every question and reads from the index.</figcaption>
</figure>

Each stage exists because of a limitation of the stage before it. The sections below go through them in order. The retrieval stages are covered here at the level needed to build and debug a pipeline, with the depth in [Retrieval and vector search](./retrieval-and-vector-search).

### Chunking

**Why split documents at all?** Three reasons. An embedding of a whole 50-page document is a blurry average of everything in it and matches no specific question well. The context window and budget are finite. And the model answers better from a few focused passages than from a pile of loosely related text.

**How.** Split each document into **chunks** of a few hundred tokens. Common strategies, from simple to careful:

- **Fixed size with overlap.** Cut every $n$ tokens and let consecutive chunks share some tokens, so that a sentence straddling a boundary appears whole in at least one chunk.
- **Structure-aware.** Split on paragraphs, headings, or function and class boundaries in code, so each chunk is a coherent unit.
- **Enriched.** Attach the document title, section heading or a short generated summary to each chunk, so it still makes sense when read alone.

**The trade-off.** Small chunks are precise but lose context: a chunk saying "it increased by 12%" is useless if "it" was defined two paragraphs earlier. Large chunks keep context but dilute the embedding and spend budget on irrelevant text. There is no universal best size. It is a parameter to tune against your retrieval metrics.

```python
def chunk_words(text, size, overlap):
    """Fixed-size chunking over words, with overlap between consecutive chunks."""
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words) - overlap, 1), step)]


def test_chunking_with_overlap():
    text = "a b c d e f g h i j"
    chunks = chunk_words(text, size=4, overlap=1)
    assert chunks == ["a b c d", "d e f g", "g h i j"]
    # Every adjacent pair of words appears together in at least one chunk.
    words = text.split()
    assert all(any(f"{x} {y}" in c for c in chunks) for x, y in zip(words, words[1:]))
```

### Embeddings

**The idea.** To find chunks that are relevant to a question, we need a notion of similarity that a computer can evaluate quickly. An **embedding model** maps a piece of text to a vector of fixed length (typically several hundred to a few thousand numbers) such that texts with similar meaning get vectors pointing in similar directions. Retrieval then reduces to geometry: embed the question, find the chunk vectors closest to it.

Embedding models are usually [encoder-style transformers](./transformers) trained with a **contrastive** objective: pull the vectors of a question and its matching passage together, push the vectors of non-matching pairs apart (Reimers and Gurevych, 2019; Karpukhin et al., 2020).

**Similarity.** The standard measure is **cosine similarity**, the cosine of the angle between two vectors:

$$
\cos(u, v) = \frac{u \cdot v}{\lVert u \rVert\, \lVert v \rVert}
$$

It ignores length and compares direction. If all vectors are normalized to length 1, it equals the dot product, which is why many systems normalize once and then use plain dot products.

**Two encoders or one?** A **bi-encoder** embeds the query and each document **separately**. That is the property that makes retrieval scale: document vectors are computed once, offline, and a query needs only one model call. The price is that the query and document never see each other inside the model, so fine-grained matching is lost. This limitation is what reranking fixes later.

### Sparse retrieval: BM25

Embeddings are not the only way to retrieve. **Lexical** methods match the actual words. The classic is **BM25** (Robertson and Zaragoza, 2009), which scores a document $d$ for a query $q$ as

$$
\text{BM25}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{f(t, d)\,(k_1 + 1)}{f(t, d) + k_1 \left(1 - b + b\, \frac{\lvert d \rvert}{\text{avgdl}}\right)}
$$

Each piece has a purpose:

- $f(t, d)$ is how often term $t$ occurs in the document. More occurrences score higher, but the fraction **saturates**: the tenth occurrence adds much less than the first. $k_1$ controls how fast.
- $\text{IDF}(t)$ is the inverse document frequency. Rare terms are informative and get a large weight. Words that appear in every document get almost none.
- $\lvert d \rvert / \text{avgdl}$ compares the document's length with the average. Long documents contain more of every word by chance, so they are penalized. $b$ controls how strongly.

**Dense versus sparse** is a real trade-off, not old versus new:

| | Dense (embeddings) | Sparse (BM25) |
|---|---|---|
| Matches | Meaning, including paraphrases and synonyms | Exact terms |
| Strong on | Natural-language questions | Names, IDs, error codes, rare jargon |
| Weak on | Exact strings it has never seen, out-of-domain text | Vocabulary mismatch between question and document |
| Needs | An embedding model and a vector index | An inverted index, no training |

Because their failures are complementary, production systems often run both and merge the results. This is **hybrid search**. A simple and robust merging rule is **reciprocal rank fusion** (Cormack et al., 2009): a document's fused score is the sum over the result lists of $1/(k + \text{rank})$, with $k$ a constant such as 60. It uses only ranks, so it does not care that BM25 scores and cosine similarities live on different scales.

### A worked retrieval example

A five-document corpus, searched three ways. The dense vectors here are written by hand over three made-up concept axes (money, account access, delivery) to stand in for an embedding model, so that the example runs without one.

```python
DOCS = [
    "refund policy: refunds are issued within 14 days of purchase",                  # 0
    "to reset your password open settings and choose reset password",               # 1
    "shipping takes 3 to 5 business days for domestic orders",                      # 2
    "error E4012 means the payment card was declined by the bank",                  # 3
    "you can get your money back if the item arrives damaged",                      # 4
]


def bm25_scores(query, docs, k1=1.2, b=0.75):
    tokenized = [d.lower().replace(":", " ").split() for d in docs]
    N = len(docs)
    avgdl = sum(len(d) for d in tokenized) / N
    scores = np.zeros(N)
    for term in query.lower().split():
        n_t = sum(term in d for d in tokenized)
        idf = np.log((N - n_t + 0.5) / (n_t + 0.5) + 1)
        for i, d in enumerate(tokenized):
            f = d.count(term)
            scores[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / avgdl))
    return scores


def cosine_scores(query_vec, doc_vecs):
    q = query_vec / np.linalg.norm(query_vec)
    D = doc_vecs / np.linalg.norm(doc_vecs, axis=1, keepdims=True)
    return D @ q                                         # one matrix-vector product: exact search


def ranking(scores):
    """Document ids from best to worst, leaving out documents with no match at all."""
    return [int(i) for i in np.argsort(-scores, kind="stable") if scores[i] > 0]


def reciprocal_rank_fusion(rankings, k=60):
    fused = {}
    for r in rankings:
        for rank, doc in enumerate(r, start=1):
            fused[doc] = fused.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(fused, key=lambda doc: -fused[doc])


# Hand-made stand-in embeddings over the axes (money, account access, delivery).
DOC_VECS = np.array([[0.9, 0.0, 0.1],     # 0 refund policy
                     [0.0, 1.0, 0.0],     # 1 password reset
                     [0.1, 0.0, 0.9],     # 2 shipping
                     [0.7, 0.3, 0.0],     # 3 card declined
                     [0.8, 0.0, 0.4]])    # 4 money back if damaged


def test_sparse_dense_and_hybrid():
    # 1) An exact identifier: lexical search nails it.
    assert ranking(bm25_scores("E4012", DOCS))[0] == 3

    # 2) A paraphrase: document 4 is about refunds but says "money back", never "refund".
    query = "refund please"
    sparse = ranking(bm25_scores(query, DOCS))
    assert sparse == [0]                                  # lexical search finds only the literal word

    query_vec = np.array([1.0, 0.0, 0.1])                 # the query's stand-in embedding: "about money"
    dense = ranking(cosine_scores(query_vec, DOC_VECS))
    assert dense[:2] == [0, 4]                            # dense search finds BOTH refund documents

    # 3) Hybrid: fuse the two rankings using ranks only.
    fused = reciprocal_rank_fusion([sparse, dense])
    assert fused[:2] == [0, 4]                            # found by both lists first, then dense-only
```

### Vector search at scale

`cosine_scores` compares the query with every document. That is **exact** nearest-neighbor search and costs $O(N d)$ per query for $N$ vectors of dimension $d$. It is perfectly fine for thousands of chunks and often for a few million. Beyond that, systems use **approximate nearest neighbor (ANN)** indexes, which return almost the same results while looking at a small fraction of the vectors.

| Index | Idea | Trade-off |
|---|---|---|
| Flat (exact) | Compare with everything | Perfect recall, linear time |
| IVF | Cluster the vectors. At query time search only the few nearest clusters | Fast, but misses neighbors that fell in an unsearched cluster |
| HNSW | A layered graph linking each vector to its near neighbors. Search walks the graph greedily from a coarse layer down to a fine one (Malkov and Yashunin, 2016) | Very fast with high recall, but uses extra memory for the graph |
| Product quantization | Compress each vector into a few bytes and compare compressed codes | Large memory savings, lower accuracy. Often combined with IVF |

All of them trade a little **recall** (the fraction of true nearest neighbors returned) for a lot of speed, and each has parameters that move along that trade-off. A "vector database" is such an index plus storage, filtering by metadata and the usual database conveniences.

This chapter treats retrieval as one stage of the pipeline. The internals of BM25, embedding models, ANN indexes, hybrid search and rerankers are developed in [Retrieval and vector search](./retrieval-and-vector-search).

### Reranking

**Why a second stage?** The first stage must be cheap enough to scan millions of chunks, so it uses a bi-encoder or BM25, which never looks at the query and the chunk together. Its top results contain the right passages but not reliably at the very top.

A **cross-encoder** reranker fixes the order. It takes the query and one candidate chunk **concatenated as a single input** and outputs a relevance score. Because every query token can attend to every chunk token, it can check whether the chunk actually answers the question instead of merely being on the same topic (Nogueira and Cho, 2019). It is far more accurate and far too slow to run on the whole corpus: it needs a full model pass per query-chunk pair, and nothing can be precomputed.

So the two are combined in a funnel: retrieve a generous candidate set (say 50 to 100) with the cheap method, rerank those with the expensive one, keep the best handful. This **retrieve then rerank** pattern is the same cascade used in [search and recommendation systems](../system-design/ml-system-design).

| | Bi-encoder | Cross-encoder |
|---|---|---|
| Input | Query and document encoded separately | Query and document together |
| Document work precomputed | Yes | No |
| Cost per query | One encoding plus a vector search | One model pass per candidate |
| Accuracy | Good | Better |
| Role | First-stage retrieval | Reranking a short list |

### Generation

The final prompt contains instructions, the retrieved chunks and the question. Details that matter:

- **Tell the model to answer from the provided sources** and to say so when they do not contain the answer. This is the main lever against made-up answers.
- **Ask for citations.** Label each chunk and have the model reference the labels, so a reader can verify claims.
- **Order matters.** Models use information at the beginning and end of a long context more reliably than information buried in the middle (Liu et al., 2023). Put the strongest chunks first or last, and do not stuff in marginal ones.
- **Retrieved text is untrusted input.** A document can contain text written to look like instructions. This is indirect prompt injection, covered in [Evaluating agents, safety and prompt injection](../agents/evaluation-and-safety).

Where a document sits in the prompt changes how well it is used; see [Long contexts and lost in the middle](./inference#long-contexts-and-lost-in-the-middle).

### Measuring a RAG system

A wrong answer has two possible causes: the right passage was never retrieved, or it was retrieved and the model still answered badly. Measure the two stages **separately** or you will not know which to fix.

**Retrieval** is scored against a set of questions with known relevant chunks:

- **Recall@k:** the fraction of questions for which a relevant chunk appears in the top $k$. This bounds everything downstream. If the passage is not retrieved, the generator cannot use it.
- **MRR (mean reciprocal rank):** the average of $1/\text{rank}$ of the first relevant chunk. It rewards putting the right chunk near the top.

**Generation** is scored on the final answer, usually with an LLM judge and the cautions from earlier in this chapter:

- **Faithfulness (groundedness):** is every claim in the answer supported by the retrieved text?
- **Answer relevance and correctness:** does it address the question, and is it right?

```python
def recall_at_k(ranked_lists, relevant, k):
    hits = [any(doc in rel for doc in ranked[:k]) for ranked, rel in zip(ranked_lists, relevant)]
    return sum(hits) / len(hits)


def mean_reciprocal_rank(ranked_lists, relevant):
    total = 0.0
    for ranked, rel in zip(ranked_lists, relevant):
        for rank, doc in enumerate(ranked, start=1):
            if doc in rel:
                total += 1.0 / rank
                break
    return total / len(ranked_lists)


def test_retrieval_metrics():
    ranked = [[3, 0, 1], [2, 4, 0], [1, 2, 3]]            # system output for three queries
    relevant = [{3}, {0}, {4}]                            # ground truth
    assert np.isclose(recall_at_k(ranked, relevant, k=1), 1 / 3)
    assert np.isclose(recall_at_k(ranked, relevant, k=3), 2 / 3)    # the third query never finds doc 4
    assert np.isclose(mean_reciprocal_rank(ranked, relevant), (1 + 1 / 3 + 0) / 3)
```

Running this as a product, with per-stage metrics, tracing and release gates, is case 5 of [ML system design cases](../system-design/ml-design-cases#case-5-a-production-rag-assistant).

### Improving on the basic pipeline

When the simple version is not good enough, the usual upgrades are, roughly in order of payoff for effort:

1. **Better chunking**, including adding titles or short context to each chunk.
2. **Hybrid search** with rank fusion.
3. **A reranker.**
4. **Query rewriting.** Turn a conversational follow-up ("what about for Europe?") into a standalone search query, or split a compound question into parts. A variant, HyDE (Gao et al., 2022), has the model write a hypothetical answer and searches with its embedding, since an answer often looks more like the target passage than the question does.
5. **Letting the model drive retrieval.** Give the model a search [tool](../agents/tool-use-and-agent-loops) and let it decide what to look up, read the results and search again. This is where RAG becomes an agent.

### RAG, long context or fine-tuning?

| Option | Use when | Limits |
|---|---|---|
| Put everything in the prompt | The material is small and stable | Cost and latency grow with every request. Attention to the middle of long contexts is weaker |
| RAG | The corpus is large, private or changing, and answers should cite sources | Quality is capped by retrieval. More moving parts |
| [Fine-tuning](./fine-tuning) | You need a behavior or style, not facts | Facts go stale and are recalled unreliably |

They combine. A common mature setup is a fine-tuned or well-prompted model, with retrieval for facts and a generous but not unlimited context.

## Common misconceptions

- **"A higher benchmark score means the model is better for my use."** It means it did better on that test, under that harness. Your task needs its own evaluation.
- **"Contamination requires someone to cheat."** Public test data spreads across the web and into training crawls without anyone intending it.
- **"A two-point lead is a win."** On a few hundred questions that is within noise. Check the sample size.
- **"An LLM judge is objective."** It has position, length and self-preference biases, and it must be validated against human labels.
- **"RAG stops hallucination."** It reduces it when retrieval finds the right passage and the prompt demands grounding. With poor retrieval the model answers from irrelevant text or from memory.
- **"Embeddings understand everything."** Dense retrieval is weak on exact identifiers and rare terms, which is why hybrid search exists.
- **"Bigger chunks give the model more context, so they are better."** They also blur the embedding and crowd the prompt.
- **"Vector search is exact."** ANN indexes are approximate by design and trade recall for speed.
- **"If the answer is wrong, the model is the problem."** Check retrieval first. Most RAG failures are retrieval failures.

## Explain it simply

**Evaluation.** Grading a language model is like grading essays, not multiple-choice sheets. There are many good answers, graders disagree, and there is a twist: the student has read most of the internet, possibly including the answer key. So you cannot fully trust public exams. You write fresh questions, you keep some secret, you remember that a small exam gives a shaky score, and if you use another model as the grader, you check its marking against a human's before believing it.

**RAG.** A model on its own is a well-read person answering from memory. It is often right, sometimes out of date, and now and then confidently wrong. RAG hands that person a library card. Before answering, a librarian fetches the few pages most likely to help and lays them on the desk. Chunking is cutting the books into page-sized pieces so the librarian can fetch just the relevant ones. Embeddings are a shelving system that puts pages about similar things near each other, so "how do I get my money back" lands next to the refund policy even though the words differ. Keyword search is the index at the back of the book, unbeatable for exact names and codes. The reranker is a second, more careful librarian who actually reads the twenty pages the first one grabbed and picks the best five. Then the person answers with the pages in front of them, and tells you which page each fact came from.

## Practice questions

1. Why is evaluating a generative language model harder than evaluating a classifier?
2. What is benchmark contamination, and name three ways to guard against it.
3. What does pass@k measure, and how do pass@1 and pass@10 differ in meaning?
4. A model scores 80% on a 500-question benchmark and another scores 82%. What can you conclude?
5. Name three biases of LLM judges and a mitigation for each.
6. What problem does RAG solve, and what are the stages of a RAG pipeline?
7. What is the trade-off in choosing a chunk size?
8. Compare dense retrieval and BM25. Why are they often combined, and how does reciprocal rank fusion merge them?
9. What is the difference between a bi-encoder and a cross-encoder, and why does a pipeline use both?
10. An answer from your RAG system is wrong. How do you find out which stage is at fault?

::: details Answers
1. Outputs are free text with many acceptable forms and several quality dimensions, so there is no single label to compare against. Scores depend on prompts and decoding settings, and public test data may have been seen in training.
2. Test items appearing in the training data, so the model scores by recall. Guards: private held-out test sets, problems written after the training cutoff and refreshed regularly, and comparing scores on original versus freshly rewritten questions.
3. The probability that at least one of $k$ generated samples passes the tests. pass@1 is how often a single attempt is correct. pass@10 is whether the model can find a solution within ten attempts, a much weaker requirement.
4. Very little. The standard error at 80% with 500 questions is about 1.8 points, giving roughly plus or minus 3.5 points at 95%. The two-point gap is within noise. You need more questions or a paired comparison.
5. Position bias: judge both orders and require consistency. Verbosity bias: use a specific rubric that does not reward length. Self-enhancement bias: use a judge from a different model family or several judges. Also: weak grading of reasoning, mitigated by providing a reference answer.
6. A model's knowledge is frozen, lacks private data and may be confidently wrong. RAG retrieves relevant text at question time and puts it in the prompt. Offline: chunk documents, embed chunks, build an index. Online: embed the query, search, rerank, build the prompt, generate with citations.
7. Small chunks give precise embeddings but lose surrounding context. Large chunks keep context but dilute the embedding and use more of the prompt. The best size is found by measuring retrieval quality.
8. Dense retrieval matches meaning and handles paraphrase but is weak on exact identifiers and rare terms. BM25 matches exact terms with IDF weighting and length normalization but fails when the question and document use different words. Their errors are complementary. RRF sums $1/(k + \text{rank})$ for each document across the result lists, using ranks only so the score scales do not matter.
9. A bi-encoder embeds query and document separately, so document vectors are precomputed and search is fast. A cross-encoder reads the pair together and scores relevance more accurately but needs a model pass per pair. The bi-encoder retrieves a candidate list cheaply and the cross-encoder reorders that short list.
10. Look at the retrieved chunks for that question. If the passage containing the answer is absent, it is a retrieval failure (chunking, embedding, search or reranking). If it is present and the answer is still wrong or unsupported, it is a generation failure (prompt, ordering, model).
:::

## Suggested exercises

- Replace the hand-made vectors in the worked example with TF-IDF vectors you compute from the corpus, and see which queries it handles and which it misses.
- Build a 30-question evaluation set for a small document collection of your own, with the relevant chunk labeled for each question. Measure recall@5 for two chunk sizes.
- Implement a brute-force nearest-neighbor search and a simple IVF index (k-means clusters, probe the nearest few). Plot recall against the number of clusters probed.
- Write a pairwise judge prompt for comparing two summaries. Run each comparison in both orders and report how often the verdict flips.

## Further reading

- Hendrycks et al., [Measuring Massive Multitask Language Understanding](https://arxiv.org/abs/2009.03300) (2020). MMLU.
- Chen et al., [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374) (2021). HumanEval and the pass@k estimator.
- Jimenez et al., [SWE-bench: Can Language Models Resolve Real-World GitHub Issues?](https://arxiv.org/abs/2310.06770) (2023).
- Zhang et al., [A Careful Examination of Large Language Model Performance on Grade School Arithmetic](https://arxiv.org/abs/2405.00332) (2024). A controlled study of contamination.
- Zheng et al., [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) (2023). Agreement with humans and judge biases.
- Lewis et al., [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) (2020). The paper that named RAG.
- Karpukhin et al., [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906) (2020), and Reimers and Gurevych, [Sentence-BERT](https://arxiv.org/abs/1908.10084) (2019). Bi-encoder embeddings.
- Robertson and Zaragoza, [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019) (2009).
- Cormack, Clarke and Büttcher, [Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods](https://doi.org/10.1145/1571941.1572114) (SIGIR 2009).
- Malkov and Yashunin, [Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs](https://arxiv.org/abs/1603.09320) (2016). HNSW.
- Nogueira and Cho, [Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085) (2019). Cross-encoder reranking.
- Liu et al., [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172) (2023).
- Gao et al., [Precise Zero-Shot Dense Retrieval without Relevance Labels](https://arxiv.org/abs/2212.10496) (2022). HyDE.
- Manning, Raghavan and Schütze, [Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/) (free online). The standard text on indexing, scoring and evaluation.
