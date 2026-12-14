---
title: "Pre-transformer NLP"
description: "Classical NLP in one chapter: tokens, n-gram language models, classification, word embeddings, sequence labeling, and why transformers took over."
---

# Pre-transformer NLP

**Natural language processing (NLP)** is the field of getting computers to work with human language. Before transformers it relied on n-gram language models, hand-built features with linear classifiers, word embeddings such as word2vec and recurrent networks, and many of those ideas still underlie modern LLMs.

## Where this fits

Modern language models did not appear from nowhere. Their vocabulary (token, language model, perplexity, embedding, attention) was fixed by an earlier generation of methods, and each of those methods had a specific weakness that the next one repaired. This chapter walks that chain in order, because knowing what each step could not do is the fastest way to understand why a transformer is built the way it is:

1. **Text processing:** turn raw text into tokens.
2. **N-gram language models:** predict the next word by counting. Weakness: no memory beyond a few words, and no notion that words can be similar.
3. **Text classification:** label a document from its word counts.
4. **Word embeddings:** give words vectors so that similar words are close. Weakness: one vector per word, whatever the context.
5. **Sequence labeling:** tag every word using its neighbors.
6. **Recurrent networks and attention:** the bridge to [Transformers in detail](../llms/transformers).

The topics follow a graduate NLP course (CS 6320 Natural Language Processing at UT Dallas). The chapter uses [dynamic programming](../dsa/dynamic-programming), basic [probability](../math/probability), and the classifiers from [Linear and logistic regression](../ml/linear-models).

## From raw text to tokens

**Tokenization** splits a string into units called tokens. A **type** is a distinct word in the vocabulary; a **token** is one occurrence of a type. The sentence "the cat saw the dog" has 5 tokens and 4 types.

Splitting on spaces is not enough. Real text has punctuation attached to words (`dog.`), clitics (`don't`), hyphens, URLs, numbers such as `3.14`, and languages such as Chinese that do not put spaces between words. The usual tools are:

- **Rule-based tokenizers** built from regular expressions (see [Automata and computability](../systems-and-theory/automata-theory) for what regular expressions can and cannot match).
- **Subword tokenizers** such as byte-pair encoding (BPE) and WordPiece, which split rare words into frequent pieces (`unhappiness` becomes `un`, `happi`, `ness`). Every modern neural model uses one. They are covered in [Tokenization, pretraining and scaling](../llms/tokenization-and-pretraining).

```python
import re


def tokenize(text):
    """Lowercase, then keep runs of letters/digits (with inner apostrophes) or single punctuation marks."""
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?|[^\sa-z0-9]", text.lower())


assert tokenize("The cat didn't sit. It ran!") == ["the", "cat", "didn't", "sit", ".", "it", "ran", "!"]
```

**Normalization** maps different surface forms to one form so that they are counted together:

| Step | What it does | Example | Risk |
|---|---|---|---|
| Case folding | Lowercases everything | `The` to `the` | Loses `US` vs `us` |
| Stemming | Chops suffixes with rules (Porter stemmer) | `running` to `run`, `studies` to `studi` | Output may not be a word |
| Lemmatization | Maps a word to its dictionary form using morphology | `better` to `good`, `ran` to `run` | Needs a lexicon and the part of speech |
| Stop-word removal | Drops very frequent words (`the`, `of`) | | Hurts tasks where they matter (`to be or not to be`) |

How much normalization to do depends on the task. Search engines and bag-of-words classifiers benefit from it. Neural models usually get the raw text, because the capital letter or the suffix may carry information.

Two empirical laws describe word counts in any large corpus:

- **Zipf's law.** The frequency of the $r$-th most common word is roughly proportional to $1/r$. A few words are very common and most words are rare.
- **Heaps' law.** Vocabulary size grows roughly as $k N^{\beta}$ for $N$ tokens, with $\beta$ between about 0.4 and 0.8. You never stop seeing new words.

Together they explain why every model in this chapter has to deal with words it has never seen.

## Edit distance

The **minimum edit distance** between two strings is the smallest number of single-character insertions, deletions and substitutions that turns one into the other. With every operation costing 1 it is called the Levenshtein distance. It is used for spelling correction, for aligning sequences, and for the word error rate metric in speech recognition (edit distance over words instead of characters).

Let $D[i][j]$ be the distance between the first $i$ characters of $a$ and the first $j$ characters of $b$. Then:

$$
D[i][j] = \min \begin{cases}
D[i-1][j] + 1 & \text{delete } a_i \\
D[i][j-1] + 1 & \text{insert } b_j \\
D[i-1][j-1] + [a_i \neq b_j] & \text{substitute or match}
\end{cases}
$$

with base cases $D[i][0] = i$ and $D[0][j] = j$. Filling the table takes $O(|a| \cdot |b|)$ time.

```python
def edit_distance(a, b):
    rows, cols = len(a) + 1, len(b) + 1
    dist = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        dist[i][0] = i                      # delete everything in a[:i]
    for j in range(cols):
        dist[0][j] = j                      # insert everything in b[:j]
    for i in range(1, rows):
        for j in range(1, cols):
            substitute = dist[i - 1][j - 1] + (a[i - 1] != b[j - 1])
            dist[i][j] = min(dist[i - 1][j] + 1, dist[i][j - 1] + 1, substitute)
    return dist[-1][-1]


def test_edit_distance():
    assert edit_distance("kitten", "sitting") == 3     # k->s, e->i, insert g
    assert edit_distance("", "abc") == 3
    assert edit_distance("same", "same") == 0
    assert edit_distance("flaw", "lawn") == 2
```

Keeping a pointer to which of the three cases won at each cell lets you walk back from the corner and recover the **alignment**, not only the number. Some textbooks charge 2 for a substitution (a delete plus an insert); always check which costs a question uses.

## Language models

A **language model** assigns a probability to a sequence of words $w_1, \dots, w_n$. That is useful whenever a system has to choose between candidate sentences: speech recognition, spelling correction, machine translation, and text generation.

The chain rule of probability gives an exact factorization:

$$
P(w_1, \dots, w_n) = \prod_{i=1}^{n} P(w_i \mid w_1, \dots, w_{i-1})
$$

The problem is that long histories are almost never repeated, so their probabilities cannot be estimated by counting. An **n-gram model** makes the **Markov assumption**: only the previous $n-1$ words matter. For a bigram model ($n = 2$):

$$
P(w_i \mid w_1, \dots, w_{i-1}) \approx P(w_i \mid w_{i-1})
$$

The maximum likelihood estimate is a ratio of counts:

$$
P(w_i \mid w_{i-1}) = \frac{C(w_{i-1}\, w_i)}{C(w_{i-1})}
$$

### A worked example

Take a three-sentence corpus, with `<s>` and `</s>` marking the start and end of each sentence:

```text
<s> the cat sat </s>
<s> the cat ate </s>
<s> the dog sat </s>
```

- $P(\text{the} \mid \langle s \rangle) = 3/3 = 1$
- $P(\text{cat} \mid \text{the}) = 2/3$
- $P(\text{sat} \mid \text{cat}) = 1/2$
- $P(\langle /s \rangle \mid \text{sat}) = 2/2 = 1$

So $P(\text{the cat sat}) = 1 \cdot \tfrac{2}{3} \cdot \tfrac{1}{2} \cdot 1 = \tfrac{1}{3}$.

Now try "the dog ate". The bigram `dog ate` never occurs, so its estimated probability is 0 and the whole sentence gets probability 0, even though it is perfectly good English. This is the **sparsity** problem, and smoothing is the fix.

In practice, multiply probabilities in **log space** (add log probabilities). A product of hundreds of small numbers underflows to zero in floating point.

## Smoothing

Smoothing moves a little probability mass from seen events to unseen ones.

**Add-one (Laplace) smoothing** pretends every bigram was seen one more time than it was. With vocabulary size $V$:

$$
P_{\text{add-1}}(w_i \mid w_{i-1}) = \frac{C(w_{i-1}\, w_i) + 1}{C(w_{i-1}) + V}
$$

**Add-k** uses a fraction $k < 1$ instead of 1. Add-one is simple but takes too much mass from seen events when $V$ is large, so it is rarely used for language models (it is fine for text classification, see the classification section below).

**Interpolation** mixes estimates of different orders, because a lower-order model has seen more:

$$
\hat{P}(w_i \mid w_{i-2}\, w_{i-1}) = \lambda_3 P(w_i \mid w_{i-2}\, w_{i-1}) + \lambda_2 P(w_i \mid w_{i-1}) + \lambda_1 P(w_i), \qquad \sum_k \lambda_k = 1
$$

The weights $\lambda$ are tuned on held-out data.

**Backoff** uses the highest-order n-gram that has a nonzero count and falls back to a shorter one otherwise. "Stupid backoff" does this with a fixed penalty and no attempt to produce true probabilities; it works well at web scale.

**Kneser-Ney smoothing** is the strongest classical method. It subtracts a fixed discount from each nonzero count, and it replaces the unigram probability with a **continuation probability**: how many different words a word follows, not how often it occurs. A word like "Francisco" is frequent but only ever follows "San", so it should not be predicted in a new context.

**Unknown words.** Replace rare training words with a special `<UNK>` token and train as usual. At test time any out-of-vocabulary word maps to `<UNK>`.

## Evaluating a language model: perplexity

The best test of a language model is whether it improves the system it is part of (extrinsic evaluation). That is slow, so the standard quick measure is **perplexity** on held-out text (intrinsic evaluation). For a test set $W$ of $N$ tokens:

$$
\text{PP}(W) = P(w_1, \dots, w_N)^{-1/N} = \exp\!\left(-\frac{1}{N} \sum_{i=1}^{N} \ln P(w_i \mid \text{history})\right)
$$

Lower is better. Perplexity is the exponential of the average [cross-entropy](../math/information-theory) per token. Intuitively it is the average number of equally likely choices the model is torn between at each step: a model that assigns uniform probability over 10 digits has perplexity 10.

Rules for using it honestly:

- Compute it on text the model has not trained on.
- Only compare models with the **same vocabulary and tokenization**. A model with a smaller vocabulary has an easier job.
- Count the end-of-sentence token in $N$, but not the start token.

Here is a bigram model with add-k smoothing and a perplexity function:

```python
import math
from collections import Counter


def train_bigram(sentences):
    context_counts, bigram_counts = Counter(), Counter()
    for sentence in sentences:
        tokens = ["<s>"] + sentence.split() + ["</s>"]
        context_counts.update(tokens[:-1])
        bigram_counts.update(zip(tokens, tokens[1:]))
    vocab = {w for s in sentences for w in s.split()} | {"</s>"}   # things we can predict
    return context_counts, bigram_counts, vocab


def bigram_prob(prev, word, model, k=1.0):
    context_counts, bigram_counts, vocab = model
    return (bigram_counts[(prev, word)] + k) / (context_counts[prev] + k * len(vocab))


def perplexity(sentence, model, k=1.0):
    tokens = ["<s>"] + sentence.split() + ["</s>"]
    pairs = list(zip(tokens, tokens[1:]))
    log_prob = sum(math.log(bigram_prob(prev, word, model, k)) for prev, word in pairs)
    return math.exp(-log_prob / len(pairs))


def test_bigram_model():
    model = train_bigram(["the cat sat", "the cat ate", "the dog sat"])
    _, _, vocab = model
    # With k close to 0 we recover the maximum likelihood estimates from the worked example.
    assert abs(bigram_prob("the", "cat", model, k=1e-9) - 2 / 3) < 1e-6
    # Smoothed probabilities still sum to 1 over the vocabulary.
    assert abs(sum(bigram_prob("the", w, model) for w in vocab) - 1.0) < 1e-12
    # An unseen bigram gets a small nonzero probability.
    assert 0 < bigram_prob("dog", "ate", model) < bigram_prob("dog", "sat", model)
    # Word order the model has seen is less surprising than a scrambled sentence.
    assert perplexity("the cat sat", model) < perplexity("sat cat the", model)
```

### What n-gram models cannot do

- **Sparsity.** The number of possible n-grams grows as $V^n$. Even huge corpora leave most of them unseen.
- **No generalization.** Seeing "the cat sat" teaches the model nothing about "the kitten sat". Words are atomic symbols with no notion of similarity. Word embeddings, below, fix this.
- **Short memory.** A 5-gram model cannot connect a verb to a subject 12 words earlier. Recurrent networks and then transformers fix this.

The definitions survive unchanged. A transformer language model is still trained to predict the next token given the history and is still evaluated with perplexity.

## Text classification

### Documents as vectors: bag of words

A **bag-of-words** representation ignores word order and keeps only counts. With a vocabulary of size $V$, each document becomes a vector of length $V$ whose entry $t$ is the number of times term $t$ occurs. The vectors are **sparse**: almost all entries are 0.

Raw counts overweight common words. **TF-IDF** fixes that by multiplying two factors:

- **Term frequency** $\text{tf}(t, d)$: how often term $t$ occurs in document $d$. Often dampened as $\log_{10}(1 + \text{count})$.
- **Inverse document frequency**: $\text{idf}(t) = \log_{10}\dfrac{N}{\text{df}(t)}$, where $N$ is the number of documents and $\text{df}(t)$ is how many contain $t$. A word that appears in every document has idf 0.

$$
\text{tfidf}(t, d) = \text{tf}(t, d) \cdot \text{idf}(t)
$$

Libraries differ in the exact variant (natural log, add-one inside the idf, length normalization), so do not expect two tools to give identical numbers.

Documents are compared with **cosine similarity**, the cosine of the angle between their vectors, which ignores document length:

$$
\cos(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\lVert \mathbf{u} \rVert \, \lVert \mathbf{v} \rVert}
$$

```python
import math
from collections import Counter

import numpy as np


def tfidf_matrix(docs):
    """Rows are documents, columns are vocabulary terms (sorted)."""
    tokenized = [d.lower().split() for d in docs]
    vocab = sorted({w for doc in tokenized for w in doc})
    index = {w: j for j, w in enumerate(vocab)}
    doc_freq = Counter(w for doc in tokenized for w in set(doc))
    matrix = np.zeros((len(docs), len(vocab)))
    for i, doc in enumerate(tokenized):
        for word, count in Counter(doc).items():
            matrix[i, index[word]] = math.log10(1 + count) * math.log10(len(docs) / doc_freq[word])
    return matrix, vocab


def cosine(u, v):
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))


def test_tfidf():
    docs = ["the cat chased the mouse", "the dog chased the cat", "the stock market fell"]
    matrix, vocab = tfidf_matrix(docs)
    assert matrix[0, vocab.index("the")] == 0          # appears in every document: idf = 0
    assert matrix[0, vocab.index("mouse")] > matrix[0, vocab.index("cat")]   # rarer term, higher weight
    assert cosine(matrix[0], matrix[1]) > cosine(matrix[0], matrix[2])       # animal docs are closer
    assert cosine(matrix[0], matrix[2]) == 0
```

### Naive Bayes

Naive Bayes is a **generative** classifier. It models how each class produces words, then uses Bayes' rule to pick the most probable class $c$ for a document $d = w_1, \dots, w_n$:

$$
\hat{c} = \arg\max_c P(c \mid d) = \arg\max_c P(c) \prod_{i=1}^{n} P(w_i \mid c)
$$

Two simplifications are hidden in that formula:

- **Bag of words:** position does not matter.
- **Conditional independence (the "naive" part):** given the class, words are independent of each other.

Both are false for real language, and the classifier works well anyway, because picking the right class only needs the scores to be ordered correctly, not calibrated.

Training is counting, with add-one smoothing so that an unseen word does not zero out a class:

$$
P(c) = \frac{N_c}{N_{\text{docs}}}, \qquad P(w \mid c) = \frac{\text{count}(w, c) + 1}{\sum_{w'} \text{count}(w', c) + V}
$$

At prediction time, add log probabilities, and skip words that are not in the training vocabulary.

```python
class NaiveBayes:
    def fit(self, docs, labels):
        self.classes = sorted(set(labels))
        self.vocab = {w for d in docs for w in d.split()}
        self.log_prior, self.log_likelihood = {}, {}
        for c in self.classes:
            class_docs = [d for d, y in zip(docs, labels) if y == c]
            self.log_prior[c] = math.log(len(class_docs) / len(docs))
            counts = Counter(w for d in class_docs for w in d.split())
            total = sum(counts.values()) + len(self.vocab)          # add-one smoothing
            self.log_likelihood[c] = {w: math.log((counts[w] + 1) / total) for w in self.vocab}
        return self

    def scores(self, doc):
        return {
            c: self.log_prior[c] + sum(self.log_likelihood[c][w] for w in doc.split() if w in self.vocab)
            for c in self.classes
        }

    def predict(self, doc):
        scores = self.scores(doc)
        return max(scores, key=scores.get)


def test_naive_bayes():
    docs = ["great fun film", "great acting", "boring plot", "boring and slow film"]
    labels = ["pos", "pos", "neg", "neg"]
    model = NaiveBayes().fit(docs, labels)
    assert model.predict("great film") == "pos"
    assert model.predict("slow boring") == "neg"
    assert model.predict("unseen words only") in {"pos", "neg"}    # falls back to the prior, no crash
    # P(great | pos) = (2 + 1) / (5 + 8): "great" occurs twice among 5 positive tokens, V = 8.
    assert abs(math.exp(model.log_likelihood["pos"]["great"]) - 3 / 13) < 1e-12
```

Practical points:

- For sentiment, whether a word occurs matters more than how often. **Binary Naive Bayes** clips each word's count per document to 1.
- Negation flips meaning. A simple trick is to prefix words after "not" with `NOT_` until the next punctuation mark.
- Naive Bayes is fast, needs little data, and is a strong baseline for short texts.

### Logistic regression for text

Logistic regression is the **discriminative** alternative. It does not model how documents are generated. It learns weights $\mathbf{w}$ directly so that

$$
P(y = 1 \mid \mathbf{x}) = \sigma(\mathbf{w} \cdot \mathbf{x} + b), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}
$$

where $\mathbf{x}$ is the feature vector (bag of words, TF-IDF, or hand-built features such as "count of positive lexicon words"). It is trained by minimizing cross-entropy loss with gradient descent, usually with L2 or L1 regularization. For more than two classes, the sigmoid becomes a **softmax**. The details are in [Linear and logistic regression](../ml/linear-models).

| | Naive Bayes | Logistic regression |
|---|---|---|
| Type | Generative: models $P(d \mid c)P(c)$ | Discriminative: models $P(c \mid d)$ |
| Training | Counting, one pass | Iterative optimization |
| Correlated features | Double-counts them | Shares weight between them |
| Small data | Often better | Can overfit without regularization |
| Large data | Plateaus | Usually better |

Evaluate either one with precision, recall and F1 rather than accuracy when classes are imbalanced. See [Evaluation metrics](../ml/evaluation-metrics). With more than two classes, **macro-averaging** averages the per-class scores (every class counts equally) and **micro-averaging** pools all decisions (frequent classes dominate).

## Word embeddings

In a bag-of-words model, "cat" and "kitten" are as different as "cat" and "tax". An **embedding** represents each word as a short dense vector (50 to 1,000 dimensions) so that words used in similar contexts have nearby vectors. The idea behind all of them is the **distributional hypothesis**: a word is characterized by the company it keeps.

### word2vec: skip-gram with negative sampling

word2vec learns embeddings by training a classifier on a fake task and then throwing the classifier away and keeping the weights.

The task: given a target word $w$ and another word $c$, did $c$ appear within a few positions of $w$ in real text?

- **Positive examples** are (target, context) pairs taken from a sliding window over the corpus.
- **Negative examples** pair the same target with $k$ random words, sampled in proportion to unigram frequency raised to the power 0.75 (which boosts rare words a little).

Each word has two vectors, a target vector $\mathbf{w}$ and a context vector $\mathbf{c}$. The model says $P(\text{real pair}) = \sigma(\mathbf{c} \cdot \mathbf{w})$. For one positive pair and its $k$ negatives, the loss is:

$$
L = -\log \sigma(\mathbf{c}_{\text{pos}} \cdot \mathbf{w}) - \sum_{i=1}^{k} \log \sigma(-\mathbf{c}_{\text{neg}_i} \cdot \mathbf{w})
$$

Gradient descent pulls the target vector toward real context vectors and pushes it away from random ones. The task is **self-supervised**: the labels come from the text itself, so no annotation is needed.

word2vec also has a second variant, **CBOW** (continuous bag of words), which predicts the middle word from the average of its context vectors.

### GloVe

GloVe (Global Vectors) starts from the global word-word **co-occurrence matrix** $X$, where $X_{ij}$ counts how often word $j$ appears near word $i$. It fits vectors so that their dot product approximates the log count:

$$
J = \sum_{i,j} f(X_{ij}) \left( \mathbf{w}_i \cdot \tilde{\mathbf{w}}_j + b_i + \tilde{b}_j - \log X_{ij} \right)^2
$$

The weighting function $f$ caps the influence of very frequent pairs and gives zero weight to pairs that never co-occur. word2vec learns from local windows one at a time; GloVe uses the aggregated counts. In practice the two produce vectors of similar quality.

**fastText** extends word2vec by representing a word as the sum of its character n-gram vectors, which gives sensible vectors for rare and unseen words.

### What embeddings capture

- **Similarity.** Nearest neighbors by cosine similarity are related words.
- **Analogies.** Vector offsets often encode relations: $\text{king} - \text{man} + \text{woman}$ is close to $\text{queen}$. This works for frequent words and some relations, less well than early demos suggested.
- **Window size matters.** Small windows (2 words each side) give syntactic similarity; larger windows give topical similarity.

```python
def nearest(word, vectors, exclude=()):
    """Most cosine-similar word to `word` (a name or a vector)."""
    query = vectors[word] if isinstance(word, str) else word
    candidates = [w for w in vectors if w not in exclude and w is not word]
    return max(candidates, key=lambda w: cosine(query, vectors[w]))


def test_analogy_on_toy_vectors():
    # Hand-built 2-D vectors: axis 0 is "royalty", axis 1 is "gender".
    vectors = {
        "king": np.array([1.0, 1.0]), "queen": np.array([1.0, -1.0]),
        "man": np.array([0.1, 1.0]), "woman": np.array([0.1, -1.0]),
        "apple": np.array([-1.0, 0.05]),
    }
    target = vectors["king"] - vectors["man"] + vectors["woman"]
    assert nearest(target, vectors, exclude={"king", "man", "woman"}) == "queen"
```

### Limits of static embeddings

- **One vector per word.** "bank" (river) and "bank" (money) share a vector. Contextual models such as BERT give each occurrence its own vector. The last section of this chapter shows how contextual models fix this.
- **Bias.** Embeddings reproduce associations in their training text, including stereotypes about gender and ethnicity. This is measurable and matters when embeddings feed decisions about people.
- **Antonyms are close.** "hot" and "cold" appear in the same contexts, so their vectors are similar.

Contextual models that fix this are in [Transformer-era NLP](./transformer-era-nlp#bert).

## Sequence labeling

Classification gives one label to a whole document. Many tasks need a label for **every token**: which words are nouns and verbs (**part-of-speech tagging**), or which words are part of a person's or a place's name (**named entity recognition**). The difficulty is ambiguity: "walks" is a verb in "she walks" and a noun in "long walks", and the right answer depends on the neighbors.

### Hidden Markov models

Forward-backward, Viterbi and Baum-Welch are derived, with code, in [Probabilistic graphical models](../ml/graphical-models#hidden-markov-models).

#### Intuition

Imagine the sentence was produced by a machine that hops between hidden states (the tags) and, at each state, emits one word. You see the words. You do not see the states. Tagging means working backward: which sequence of hidden states most probably produced these words?

Two kinds of evidence are combined:

- **Tag-to-tag:** a determiner is usually followed by a noun or adjective, rarely by a verb.
- **Tag-to-word:** given that the tag is a noun, "dog" is a likely word and "the" is not.

#### The model

An HMM has:

- **Transition probabilities** $P(t_i \mid t_{i-1})$: how likely tag $t_i$ is after tag $t_{i-1}$. This is a bigram model over tags.
- **Emission probabilities** $P(w_i \mid t_i)$: how likely word $w_i$ is, given its tag.
- A start distribution over the first tag.

It makes two independence assumptions: each tag depends only on the previous tag, and each word depends only on its own tag. Under them, the joint probability of a word sequence and a tag sequence is:

$$
P(w_1 \dots w_n, t_1 \dots t_n) = \prod_{i=1}^{n} P(t_i \mid t_{i-1}) \, P(w_i \mid t_i)
$$

Both tables are estimated by counting in a hand-tagged corpus, with smoothing.

#### Decoding with Viterbi

<figure>
<svg viewBox="0 0 360 230" width="360" role="img" aria-label="Viterbi trellis for the words the, dog, walks. Three columns of nodes, one per word, and three rows, one per tag: DET, NOUN, VERB. Faint lines join every node to every node in the next column. A bold path runs DET, NOUN, VERB.">
  <g fill="none" stroke="currentColor">
    <path stroke-width="1" stroke-opacity="0.35" d="M142 70 L208 70 M142 70 L208 180 M142 125 L208 70 M142 125 L208 125 M142 125 L208 180 M142 180 L208 70 M142 180 L208 125 M142 180 L208 180 M232 70 L298 70 M232 70 L298 125 M232 70 L298 180 M232 125 L298 70 M232 125 L298 125 M232 180 L298 70 M232 180 L298 125 M232 180 L298 180"/>
    <path stroke-width="3" d="M142 70 L208 125 M232 125 L298 180"/>
    <g stroke-width="1.5">
      <circle cx="130" cy="70" r="12"/><circle cx="130" cy="125" r="12"/><circle cx="130" cy="180" r="12"/>
      <circle cx="220" cy="70" r="12"/><circle cx="220" cy="125" r="12"/><circle cx="220" cy="180" r="12"/>
      <circle cx="310" cy="70" r="12"/><circle cx="310" cy="125" r="12"/><circle cx="310" cy="180" r="12"/>
    </g>
  </g>
  <g fill="currentColor" fill-opacity="0.35">
    <circle cx="130" cy="70" r="12"/><circle cx="220" cy="125" r="12"/><circle cx="310" cy="180" r="12"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="14">
    <text x="130" y="36" text-anchor="middle">the</text>
    <text x="220" y="36" text-anchor="middle">dog</text>
    <text x="310" y="36" text-anchor="middle">walks</text>
    <text x="20" y="75">DET</text>
    <text x="20" y="130">NOUN</text>
    <text x="20" y="185">VERB</text>
    <text x="220" y="220" text-anchor="middle" font-size="13">position i (one column per word)</text>
  </g>
</svg>
<figcaption>The Viterbi trellis for "the dog walks". Each node holds one number, the probability of the best path that ends in that tag at that word. Faint lines are all the transitions the algorithm compares; the bold path is the best sequence, recovered by following backpointers from the right.</figcaption>
</figure>

We want the tag sequence that maximizes that product. With $T$ possible tags and $n$ words there are $T^n$ candidate sequences, so trying them all is out.

The key observation: because each tag depends only on the previous one, the best path that ends in tag $t$ at position $i$ must extend a best path ending in some tag $s$ at position $i - 1$. There is no reason to remember worse paths into $s$. So keep one number per (position, tag):

$$
v_i(t) = \max_{s} \; v_{i-1}(s) \cdot P(t \mid s) \cdot P(w_i \mid t)
$$

Store which $s$ achieved the maximum (a backpointer). After the last word, take the best final tag and follow backpointers to the start. The cost is $O(n T^2)$ instead of $O(T^n)$.

```python
import itertools


def viterbi(words, tags, start, trans, emit):
    """Most probable tag sequence. start[t], trans[s][t], emit[t][word] are probabilities."""
    best = [{t: start[t] * emit[t].get(words[0], 0.0) for t in tags}]
    back = [{}]
    for i in range(1, len(words)):
        best.append({})
        back.append({})
        for t in tags:
            prev = max(tags, key=lambda s: best[i - 1][s] * trans[s][t])
            best[i][t] = best[i - 1][prev] * trans[prev][t] * emit[t].get(words[i], 0.0)
            back[i][t] = prev
    last = max(tags, key=lambda t: best[-1][t])
    path = [last]
    for i in range(len(words) - 1, 0, -1):
        path.append(back[i][path[-1]])
    return path[::-1], best[-1][last]


TAGS = ["DET", "NOUN", "VERB"]
START = {"DET": 0.6, "NOUN": 0.3, "VERB": 0.1}
TRANS = {
    "DET": {"DET": 0.0, "NOUN": 0.9, "VERB": 0.1},
    "NOUN": {"DET": 0.1, "NOUN": 0.3, "VERB": 0.6},
    "VERB": {"DET": 0.5, "NOUN": 0.4, "VERB": 0.1},
}
EMIT = {
    "DET": {"the": 0.9, "a": 0.1},
    "NOUN": {"dog": 0.4, "walks": 0.2, "park": 0.4},
    "VERB": {"walks": 0.7, "dog": 0.1, "park": 0.2},
}


def joint_probability(words, path):
    p = START[path[0]] * EMIT[path[0]].get(words[0], 0.0)
    for i in range(1, len(words)):
        p *= TRANS[path[i - 1]][path[i]] * EMIT[path[i]].get(words[i], 0.0)
    return p


def test_viterbi_matches_brute_force():
    words = ["the", "dog", "walks"]
    path, prob = viterbi(words, TAGS, START, TRANS, EMIT)
    assert path == ["DET", "NOUN", "VERB"]
    brute = max(itertools.product(TAGS, repeat=len(words)), key=lambda p: joint_probability(words, p))
    assert list(brute) == path
    assert abs(prob - joint_probability(words, path)) < 1e-12
    # "walks" alone is more often a verb, but after DET the noun reading wins.
    assert viterbi(["the", "walks"], TAGS, START, TRANS, EMIT)[0] == ["DET", "NOUN"]
```

The last assertion shows the point of the model: the emission table says "walks" is usually a verb, but the transition table says verbs rarely follow determiners, and Viterbi weighs both.

Real implementations add log probabilities instead of multiplying, to avoid underflow on long sentences.

#### The forward algorithm

Viterbi answers "which tag sequence is best?". A different question is "how probable is this sentence at all, summed over every tag sequence that could have produced it?". That is the HMM used as a language model, and the answer comes from the same trellis with one change: **replace the max with a sum**.

$$
\alpha_i(t) = \sum_{s} \alpha_{i-1}(s) \, P(t \mid s) \, P(w_i \mid t), \qquad P(w_1 \dots w_n) = \sum_t \alpha_n(t)
$$

The cost is the same $O(n T^2)$. In a probabilistic reasoning course the same computation is called **filtering**: after normalizing, $\alpha_i$ is the belief about the hidden state given everything observed so far.

```python
def forward_probability(words, tags, start, trans, emit):
    """Total probability of the word sequence, summed over all tag sequences."""
    alpha = {t: start[t] * emit[t].get(words[0], 0.0) for t in tags}
    for word in words[1:]:
        alpha = {t: sum(alpha[s] * trans[s][t] for s in tags) * emit[t].get(word, 0.0) for t in tags}
    return sum(alpha.values())


def test_forward_sums_over_all_paths():
    words = ["the", "dog", "walks"]
    brute = sum(joint_probability(words, p) for p in itertools.product(TAGS, repeat=len(words)))
    total = forward_probability(words, TAGS, START, TRANS, EMIT)
    assert abs(total - brute) < 1e-12
    assert total >= viterbi(words, TAGS, START, TRANS, EMIT)[1]     # the best path is one term of the sum
```

When no hand-tagged corpus exists, the tables can still be learned from raw text by **expectation-maximization**: run the forward pass and a mirror-image backward pass to get expected tag counts, re-estimate the tables from those counts, and repeat. This is the **Baum-Welch** (forward-backward) algorithm, the same E-step and M-step pattern as fitting a Gaussian mixture in [Clustering](../ml/clustering).

### Named entities and BIO tags

Entities can be several words long, which does not fit "one label per token". **BIO tagging** turns span-finding into sequence labeling: `B-X` marks the first token of an entity of type X, `I-X` a token inside one, and `O` a token outside any entity.

```text
Ada    Lovelace  worked  in  London  .
B-PER  I-PER     O       O   B-LOC   O
```

NER is scored by entity-level F1: a predicted entity counts only if its boundaries and its type both match exactly.

An HMM can only look at the current word and the previous tag. Its discriminative successor, the **conditional random field (CRF)**, scores a whole tag sequence using arbitrary features ("is capitalized", "ends in -ing") and is still decoded with Viterbi. Neural taggers then replaced hand-written features with vectors computed by a network. Full syntactic parsing (constituency and dependency trees) belongs to the same classical toolkit. Modern systems rarely need an explicit parser, so it is covered on the [CS 6320 course page](../coursework/cs-6320-natural-language-processing) rather than here.

CRFs are derived, with code, in [Transformer-era NLP](./transformer-era-nlp#crfs-for-sequence-labeling).

## From recurrent networks to transformers

Everything so far has one of two limits: a fixed, short window of context (n-grams, HMMs), or one fixed vector per word (word2vec, GloVe). Neural sequence models removed both, in three steps.

### Recurrent networks

A **recurrent neural network (RNN)** reads a sentence one token at a time and keeps a running summary, the **hidden state**:

$$
\mathbf{h}_t = \tanh(W_h \mathbf{h}_{t-1} + W_x \mathbf{x}_t + \mathbf{b}), \qquad \hat{\mathbf{y}}_t = \text{softmax}(W_y \mathbf{h}_t)
$$

$\mathbf{x}_t$ is the embedding of the current token and $\hat{\mathbf{y}}_t$ is a distribution over the next one. Because inputs are embeddings, the model generalizes across similar words, and because the state is carried forward, there is no fixed window. Used as a language model this beat n-grams clearly.

The catch is training. The error signal has to travel back through every time step, and each step multiplies it by the same weight matrix and by the tanh derivative, which is at most 1, so over long spans the gradient shrinks toward zero (**vanishing gradients**) or, when the weights are large, blows up (**exploding gradients**, usually tamed by clipping the gradient norm). The **LSTM** eases this with a separate cell state that is updated by addition and guarded by learned gates, but long-range dependencies stay hard.

### Sequence to sequence, and the bottleneck

Translation maps one sequence to another of different length. The **encoder-decoder** design uses one RNN to read the source sentence and a second to write the target, starting from the encoder's final state. That final state is a single fixed-size vector that must hold the entire source sentence. Quality fell off as sentences got longer.

### Attention

**Attention** removes the bottleneck. At every output step the decoder looks back at *all* the encoder states and takes a weighted average of them, with weights that say which source words matter right now:

1. Score each encoder state $\mathbf{h}_i$ against the decoder state $\mathbf{s}_t$, for example by a dot product.
2. Turn the scores into weights with a softmax: $\alpha_{t,i} = \dfrac{\exp(\mathbf{s}_t \cdot \mathbf{h}_i)}{\sum_j \exp(\mathbf{s}_t \cdot \mathbf{h}_j)}$.
3. Form the context vector $\mathbf{c}_t = \sum_i \alpha_{t,i} \mathbf{h}_i$ and use it to predict the next word.

<figure>
<svg viewBox="0 0 360 200" width="360" role="img" aria-label="Attention. A decoder state at the top connects to four encoder states at the bottom, for the words the, black, cat, sleeps. The line to cat is thickest, with weight 0.75; the others have weights 0.05, 0.15 and 0.05.">
  <g fill="none" stroke="currentColor">
    <rect x="95" y="12" width="170" height="36" stroke-width="1.5"/>
    <path d="M180 48 L44 126" stroke-width="1"/>
    <path d="M180 48 L132 126" stroke-width="2"/>
    <path d="M180 48 L220 126" stroke-width="6"/>
    <path d="M180 48 L308 126" stroke-width="1"/>
    <g stroke-width="1.5">
      <rect x="6" y="150" width="76" height="34"/><rect x="94" y="150" width="76" height="34"/>
      <rect x="182" y="150" width="76" height="34"/><rect x="270" y="150" width="76" height="34"/>
    </g>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="14" text-anchor="middle">
    <text x="180" y="35">decoder, writing "chat"</text>
    <text x="44" y="172">the</text><text x="132" y="172">black</text><text x="220" y="172">cat</text><text x="308" y="172">sleeps</text>
    <g font-size="13"><text x="44" y="143">0.05</text><text x="132" y="143">0.15</text><text x="220" y="143">0.75</text><text x="308" y="143">0.05</text></g>
  </g>
</svg>
<figcaption>Translating "the black cat sleeps" into French. As the decoder is about to write "chat", it scores every encoder state; the softmax weights (line thickness) put most of the mass on "cat", and the context vector is the weighted average of the four states.</figcaption>
</figure>

```python
def attention_softmax(scores):
    shifted = np.exp(scores - np.max(scores))      # subtract the max for numerical stability
    return shifted / shifted.sum()


def dot_product_attention(query, keys):
    """query: (d,), keys: (n, d). Returns the attention weights and the context vector."""
    weights = attention_softmax(keys @ query)
    return weights, weights @ keys


def test_attention():
    encoder_states = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]])
    weights, context = dot_product_attention(np.array([4.0, 0.0]), encoder_states)
    assert abs(weights.sum() - 1.0) < 1e-12
    assert weights.argmax() == 0                   # the query points along the first state
    uniform, _ = dot_product_attention(np.zeros(2), encoder_states)
    assert np.allclose(uniform, 1 / 3)             # a zero query cannot prefer any position
```

### Why transformers replaced all of this

Once attention can connect any output step to any input position directly, the recurrence is only getting in the way. The **transformer** drops it: every token attends to every other token in the same sequence (**self-attention**), with position information added to the embeddings. Three things followed.

- **Parallel training.** An RNN must process token 50 after token 49. A transformer processes all positions at once, so it can use GPUs fully and train on far more text.
- **Short paths.** Any two tokens are one attention step apart, so long-range dependencies no longer fight vanishing gradients.
- **Contextual vectors.** The output for each token depends on the whole sentence, so "bank" gets different vectors beside "river" and beside "loan". That fixes the one-vector-per-word limit of static embeddings.

Add **pretraining** on huge unlabeled corpora (the same self-supervised idea as word2vec, scaled up) and one model replaced the separate hand-built pipelines for tagging, parsing, classification and translation described in this chapter. What carried over is the framing: tokens in, a probability distribution over the next token out, cross-entropy as the loss, perplexity as the yardstick.

The story continues in [Transformers in detail](../llms/transformers) and [Tokenization, pretraining and scaling](../llms/tokenization-and-pretraining).

## Common traps

- **Evaluating a language model on its training data.** Perplexity on seen text is meaningless.
- **Comparing perplexities across tokenizers or vocabularies.** They are different quantities.
- **Multiplying raw probabilities.** Long products underflow. Add log probabilities.
- **Zero probabilities.** One unseen n-gram, or one unseen word in Naive Bayes, zeroes the whole product. Always smooth.
- **Fitting the vocabulary or idf on the test set.** That leaks test information into training.
- **Reporting accuracy on imbalanced classes.** Use precision, recall and F1.
- **Thinking Viterbi picks the best tag for each word separately.** It returns the best *sequence*, which can differ.
- **Treating analogy demos as proof of understanding.** The standard test excludes the input words from the answer, which hides many failures.
- **Saying attention replaced embeddings.** Attention is a layer. Transformers still use embeddings and softmax outputs.

## Explain it simply

Before a computer can do anything with text, it chops it into pieces called tokens. The oldest way to model language is autocomplete by counting: look at the last word or two and ask what usually came next in everything you have read. It works, but it has a very short memory and it treats "cat" and "kitten" as unrelated.

Word embeddings fixed the second problem by giving every word coordinates, learned from the words that tend to appear around it, so that similar words sit close together. Recurrent networks fixed the first by reading a sentence word by word while keeping notes, but the notes fade over long sentences. Attention let the model look back at any earlier word directly instead of trusting its notes. A transformer is what you get when you build the entire model out of that one move.

**Analogy.** Guessing the next word with an n-gram model is like guessing the end of a stranger's sentence when you only heard the last two words. An RNN is a listener who heard the whole sentence but is going from memory, like a closed-book exam. Attention makes it an open-book exam: for each word you write, you flip back to the lines that matter. And embeddings are a map of a city drawn only from watching who walks between which buildings: places used the same way end up near each other, even though nobody labeled them.

## Practice questions

1. What is the difference between a type and a token? Between stemming and lemmatization?
2. Write the recurrence for minimum edit distance and give its running time.
3. What assumption turns the chain rule into a bigram model? Why is smoothing needed?
4. A model assigns probability $1/8$ to every token of a test set. What is its perplexity?
5. What two assumptions does Naive Bayes make about the words of a document?
6. A term appears in every document of a collection. What is its idf, and what does that mean?
7. In skip-gram with negative sampling, what are the positive and negative examples?
8. Give two limitations of static word embeddings.
9. Write the Viterbi recurrence. What is its cost for $n$ words and $T$ tags, and why is one best path per tag enough? What changes to get the forward algorithm?
10. Tag "Marie Curie visited New York" with BIO tags for PER and LOC.
11. What is the bottleneck in a basic encoder-decoder model, and how does attention remove it?
12. Give three reasons transformers replaced recurrent networks and static embeddings.

::: details Answers
1. A type is a distinct vocabulary entry; a token is one occurrence in running text. Stemming strips suffixes by rule and may produce non-words; lemmatization returns the dictionary form using vocabulary and morphology.
2. $D[i][j] = \min(D[i-1][j] + 1,\; D[i][j-1] + 1,\; D[i-1][j-1] + [a_i \neq b_j])$ with $D[i][0] = i$ and $D[0][j] = j$. Time and space are $O(\lvert a \rvert \cdot \lvert b \rvert)$.
3. The Markov assumption: the next word depends only on the previous word. Without smoothing, any unseen bigram gets probability 0, which makes the whole sentence's probability 0 and the perplexity infinite.
4. 8. Perplexity is the inverse of the geometric mean of the per-token probabilities.
5. Word position does not matter (bag of words), and words are conditionally independent given the class.
6. $\log(N/N) = 0$. The term does not help tell documents apart, so it gets no weight.
7. Positives are (target, context) pairs that occur within the window in real text. Negatives pair the target with randomly sampled vocabulary words.
8. One vector per word regardless of sense or context, and they absorb the biases of their training text. Also: antonyms end up close, and unseen words have no vector.
9. $v_i(t) = \max_s v_{i-1}(s)\,P(t \mid s)\,P(w_i \mid t)$ with backpointers, costing $O(nT^2)$. The future depends on the past only through the current tag, so among all paths reaching a tag, only the best can be part of the overall best path. Replacing the max with a sum gives the forward algorithm, which computes the total probability of the sentence.
10. `Marie/B-PER Curie/I-PER visited/O New/B-LOC York/I-LOC`.
11. The whole source sentence must be squeezed into the encoder's single final state. Attention lets the decoder take a fresh weighted average of all encoder states at every step.
12. They process all positions in parallel, so they train much faster. Any two tokens are one attention step apart, which makes long-range dependencies learnable. And they produce contextual vectors, so a word's representation depends on its sentence.
:::

## Suggested problems

- [72. Edit Distance](https://leetcode.com/problems/edit-distance/)
- [583. Delete Operation for Two Strings](https://leetcode.com/problems/delete-operation-for-two-strings/)

## Further reading

- [Speech and Language Processing (3rd edition draft)](https://web.stanford.edu/~jurafsky/slp3/) by Dan Jurafsky and James H. Martin. Free online; covers every section of this chapter in depth.
- [Natural Language Processing with Python](https://www.nltk.org/book/) by Bird, Klein and Loper. Free online NLTK book with hands-on tokenization and classification.
- [Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/) by Manning, Raghavan and Schütze. Free online; tokenization, tf-idf and Naive Bayes.
- [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781) by Mikolov et al., and [GloVe](https://nlp.stanford.edu/projects/glove/) by Pennington, Socher and Manning.
- [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) by Bahdanau, Cho and Bengio. The paper that introduced attention.
- [Stanford CS224N: Natural Language Processing with Deep Learning](https://web.stanford.edu/class/cs224n/). Public lecture notes.
