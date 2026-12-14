---
title: "Tokenization, pretraining and scaling"
description: "How text becomes tokens with BPE, how next-token prediction trains a language model, and what the scaling-law papers say about parameters, data and compute."
reviewed: "2026-12-12"
---

# Tokenization, pretraining and scaling

**Tokenization** splits text into the units a language model reads, usually subwords produced by byte-pair encoding (BPE). **Pretraining** teaches the model by having it predict the next token on a very large amount of text, and scaling laws describe how results improve with parameters, data and compute.

## Where this fits

[Transformers in detail](./transformers) described a function from token ids to next-token probabilities. Two questions were left open. Where do the token ids come from, and how do the billions of weights get their values? This chapter answers both, and then asks the question that has driven the field since 2020: what happens as you make the model, the dataset and the compute budget larger?

The order is:

1. **Tokenization.** Turning text into integers and back.
2. **Pretraining.** The objective, the data and the training loop.
3. **Scaling.** The empirical laws relating loss to parameters, data and compute.

After pretraining, a model can be specialized ([Fine-tuning](./fine-tuning)) and served ([Inference](./inference)).

## Tokenization

### Why not characters or words?

A model needs a fixed vocabulary. There are two obvious choices and both have a problem.

| Unit | Vocabulary | Problem |
|---|---|---|
| Characters or bytes | Tiny (hundreds) | Sequences are very long, and attention cost grows with the square of the length. The model must also learn spelling before it can learn anything else. |
| Whole words | Huge (millions) | Any word not in the vocabulary cannot be represented. Related forms such as "run", "runs" and "running" share nothing. |

**Subword tokenization** sits in between. Common words become a single token. Rare words are split into smaller pieces that are themselves common, down to single characters or bytes in the worst case. The vocabulary has a fixed, moderate size (tens of thousands to a few hundred thousand entries), yet any string can be encoded.

### Byte pair encoding (BPE)

BPE started as a text compression algorithm and was adapted to tokenization by Sennrich, Haddow and Birch (2015). It is the scheme behind the GPT family's tokenizers. Training it takes a corpus and a target number of merges:

1. Start with a vocabulary of single characters. Represent every word in the corpus as a sequence of characters, plus an end-of-word marker.
2. Count every adjacent pair of symbols across the corpus.
3. Merge the most frequent pair into one new symbol and add it to the vocabulary.
4. Repeat steps 2 and 3 until you have done the desired number of merges.

The output is an **ordered list of merges**. To encode new text, split it into characters and apply the merges in the order they were learned.

Here is the whole algorithm on a four-word corpus. The numbers are word counts.

```python
from collections import Counter


def get_pair_counts(words):
    pairs = Counter()
    for symbols, count in words.items():
        for a, b in zip(symbols, symbols[1:]):
            pairs[(a, b)] += count
    return pairs


def merge_pair(symbols, pair):
    out, i = [], 0
    while i < len(symbols):
        if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
            out.append(symbols[i] + symbols[i + 1])
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return tuple(out)


def train_bpe(word_counts, num_merges):
    words = {tuple(w) + ("</w>",): c for w, c in word_counts.items()}
    merges = []
    for _ in range(num_merges):
        pairs = get_pair_counts(words)
        if not pairs:
            break
        best = min(pairs, key=lambda p: (-pairs[p], p))      # most frequent; ties broken alphabetically
        merges.append(best)
        words = {merge_pair(w, best): c for w, c in words.items()}
    return merges


def bpe_encode(word, merges):
    symbols = tuple(word) + ("</w>",)
    for pair in merges:                                     # apply merges in the order they were learned
        symbols = merge_pair(symbols, pair)
    return list(symbols)


corpus = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
merges = train_bpe(corpus, num_merges=5)

# "es" appears 9 times (6 in newest, 3 in widest), more than any other pair, so it is merged first.
assert merges == [("e", "s"), ("es", "t"), ("est", "</w>"), ("l", "o"), ("lo", "w")]

# A word never seen in training is still encodable, out of pieces that were.
assert bpe_encode("lowest", merges) == ["low", "est</w>"]
assert bpe_encode("newer", merges) == ["n", "e", "w", "e", "r", "</w>"]
```

After five merges the vocabulary contains `low` and `est</w>`. The unseen word "lowest" encodes as two meaningful pieces. "newer" falls back to characters because none of its pairs were frequent enough to be merged yet. With tens of thousands of merges on a real corpus, most common words become single tokens.

Training costs one pass over the pair counts per merge. Production implementations keep the counts updated incrementally instead of recounting.

### Byte-level BPE

If the base vocabulary is characters, you have to decide what to do with a character that was not in the training data, such as a rare emoji. GPT-2 avoided the problem by running BPE over **bytes** of the UTF-8 encoding instead of characters. There are only 256 possible byte values, so the base vocabulary is complete and nothing is ever out of vocabulary. GPT-2's vocabulary has 50,257 entries: 256 bytes, 50,000 merges and one special end-of-text token.

```python
def test_utf8_bytes_cover_everything():
    text = "naïve 🙂"
    raw = list(text.encode("utf-8"))
    assert all(0 <= b < 256 for b in raw)
    assert len(text) == 7 and len(raw) == 11          # ï takes 2 bytes, the emoji takes 4
    assert bytes(raw).decode("utf-8") == text         # lossless round trip
```

### Other subword schemes

| Scheme | How the vocabulary is built | Used by |
|---|---|---|
| BPE | Bottom up: repeatedly merge the most frequent adjacent pair | GPT family, many open models |
| WordPiece | Bottom up like BPE, but chooses the merge that most improves corpus likelihood. Pieces inside a word are marked with `##` | BERT |
| Unigram language model | Top down: start with a large candidate vocabulary and repeatedly prune the pieces whose removal hurts likelihood least (Kudo, 2018) | T5 and many multilingual models, through SentencePiece |

SentencePiece (Kudo and Richardson, 2018) is a library, not an algorithm. It implements both BPE and unigram, and it treats the input as a raw character stream in which the space is an ordinary symbol (shown as `▁`). That makes tokenization reversible and removes the need for a language-specific word splitter, which matters for languages written without spaces.

### Special tokens and chat templates

Besides pieces of text, vocabularies contain **special tokens** that never come from ordinary text: beginning or end of sequence, padding, and markers that separate the roles in a conversation. A chat model does not receive "a list of messages". The messages are rendered into one token sequence by a **chat template** that inserts the role markers the model was trained with. Using the wrong template for a model is a common cause of mysteriously bad output.

[Fine-tuning](./fine-tuning#chat-templates-and-the-loss-mask) builds the loss mask for a template.

### What tokenization means in practice

- **Limits and prices are in tokens.** Context windows, rate limits and API prices are all counted in tokens, not words or characters. For English text a common rule of thumb is roughly four characters per token, but it varies a lot by language and content. Code, numbers and non-English text often take more tokens per character.
- **Every model family has its own tokenizer.** Token counts from one tokenizer do not transfer to another. Always count with the tokenizer of the model you are using.
- **The model sees tokens, not letters.** Tasks that depend on characters, such as counting the letters in a word, reversing a string or doing digit-by-digit arithmetic, are harder than they look, because the relevant units may be hidden inside multi-character tokens.
- **Leading spaces matter.** In byte-level BPE, " cat" and "cat" are usually different tokens. This is why prompt formatting and trailing whitespace can change model behavior.
- **The tokenizer is frozen with the model.** The embedding matrix has one row per token id. Changing the tokenizer after training would scramble the meaning of every row.

## Pretraining

### The objective: predict the next token

Take a huge amount of text. Tokenize it. Train the model to predict each token from the ones before it. That is the entire objective for a decoder-only model, usually called **causal language modeling** or **next-token prediction**.

For a sequence of tokens $x_1, \dots, x_n$, the model defines a probability for the whole sequence through the chain rule:

$$
p_\theta(x_1, \dots, x_n) = \prod_{t=1}^{n} p_\theta(x_t \mid x_1, \dots, x_{t-1})
$$

The training loss is the average **cross-entropy**, the negative log probability the model assigned to the token that actually came next (see [Information theory](../math/information-theory)):

$$
\mathcal{L}(\theta) = -\frac{1}{n} \sum_{t=1}^{n} \log p_\theta(x_t \mid x_{<t})
$$

<figure>
<svg viewBox="0 0 400 170" width="400" role="img" aria-label="Next-token prediction: the inputs The, cat, sat, on are fed to the model and the targets are the same sequence shifted left by one: cat, sat, on, the">
  <defs><marker id="tp-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="20" y="118" width="78" height="28" rx="4"/><rect x="114" y="118" width="78" height="28" rx="4"/>
    <rect x="208" y="118" width="78" height="28" rx="4"/><rect x="302" y="118" width="78" height="28" rx="4"/>
    <rect x="20" y="66" width="360" height="26" rx="4"/>
    <rect x="20" y="14" width="78" height="28" rx="4"/><rect x="114" y="14" width="78" height="28" rx="4"/>
    <rect x="208" y="14" width="78" height="28" rx="4"/><rect x="302" y="14" width="78" height="28" rx="4"/>
    <path d="M59 118 V94" marker-end="url(#tp-arr)"/><path d="M153 118 V94" marker-end="url(#tp-arr)"/>
    <path d="M247 118 V94" marker-end="url(#tp-arr)"/><path d="M341 118 V94" marker-end="url(#tp-arr)"/>
    <path d="M59 66 V44" marker-end="url(#tp-arr)"/><path d="M153 66 V44" marker-end="url(#tp-arr)"/>
    <path d="M247 66 V44" marker-end="url(#tp-arr)"/><path d="M341 66 V44" marker-end="url(#tp-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="59" y="137">The</text><text x="153" y="137">cat</text><text x="247" y="137">sat</text><text x="341" y="137">on</text>
    <text x="200" y="84">transformer with causal mask</text>
    <text x="59" y="33">cat</text><text x="153" y="33">sat</text><text x="247" y="33">on</text><text x="341" y="33">the</text>
    <text x="200" y="164" font-size="12">inputs (bottom) and targets (top): the same text shifted by one</text>
  </g>
</svg>
<figcaption>One sequence gives one training example per position. The causal mask guarantees that the prediction at each position only used the tokens to its left.</figcaption>
</figure>

Three properties make this objective work so well:

- **No labels are needed.** The text is its own supervision. This is called self-supervised learning, and it is why the training set can be most of the public internet.
- **Every position is a training example.** Thanks to the causal mask, one forward pass over $n$ tokens yields $n$ predictions and $n$ loss terms. Feeding the true previous tokens during training, instead of the model's own guesses, is called **teacher forcing**.
- **The task is as hard as you like.** Predicting the next token of a physics derivation, a chess game or a program well requires modeling the thing that produced the text. Lowering the loss forces the model to pick up grammar, facts and reasoning patterns, because all of them help prediction.

### Loss and perplexity in numbers

**Perplexity** is the exponential of the cross-entropy: $\text{PPL} = e^{\mathcal{L}}$. It can be read as the effective number of equally likely choices the model is hesitating between at each step. A model that knows nothing and spreads its probability evenly over a vocabulary of size $V$ has a loss of $\ln V$ and a perplexity of exactly $V$.

```python
import numpy as np


def cross_entropy(logits, targets):
    """Mean negative log-likelihood. logits: (n, V). targets: (n,) integer token ids."""
    logits = logits - logits.max(axis=-1, keepdims=True)
    log_probs = logits - np.log(np.exp(logits).sum(axis=-1, keepdims=True))
    return -log_probs[np.arange(len(targets)), targets].mean()


def test_loss_and_perplexity():
    V = 50
    targets = np.array([3, 7, 7, 1])

    uniform = np.zeros((4, V))                       # equal logits: knows nothing
    loss = cross_entropy(uniform, targets)
    assert np.isclose(loss, np.log(V))
    assert np.isclose(np.exp(loss), V)               # perplexity = vocabulary size

    confident = np.full((4, V), -20.0)               # nearly all probability on the right token
    confident[np.arange(4), targets] = 20.0
    assert cross_entropy(confident, targets) < 1e-6
    assert np.isclose(np.exp(cross_entropy(confident, targets)), 1.0, atol=1e-5)

    wrong = np.full((4, V), -20.0)                   # confidently wrong: very large loss
    wrong[np.arange(4), (targets + 1) % V] = 20.0
    assert cross_entropy(wrong, targets) > 30
```

A freshly initialized model should start near $\ln V$. If your training loss at step zero is far from that, something is wrong with the initialization or the data pipeline. This is a handy sanity check, discussed with others in [Training and debugging](../deep-learning/training-and-debugging).

### Other pretraining objectives

| Objective | What is predicted | Attention | Example |
|---|---|---|---|
| Causal LM | The next token | Causal | GPT family |
| Masked LM | Tokens that were hidden at random positions | Bidirectional | BERT |
| Sequence-to-sequence denoising | The original text from a corrupted copy | Encoder-decoder | T5, BART |

BERT's recipe selects 15% of the token positions for prediction. Of those, 80% are replaced with a `[MASK]` token, 10% with a random token and 10% are left unchanged. Because the model sees both sides of each gap it builds strong representations for classification and retrieval, but it cannot generate text left to right. Since each sequence only supervises 15% of its positions, masked LM also gets less training signal per token than causal LM.

Masked language modeling and its 80/10/10 rule are explained in [Transformer-era NLP](../nlp/transformer-era-nlp#masked-language-modeling).

### The data

Pretraining corpora are assembled from web crawls, books, code repositories, encyclopedias and other large text sources. The GPT-3 paper, for example, lists a filtered version of Common Crawl, a web text collection, two book corpora and English Wikipedia. The raw data is never used as is. Typical processing steps:

- **Deduplication.** The web is full of near-identical pages. Duplicates waste compute and encourage memorization.
- **Quality filtering.** Removing spam, boilerplate, machine-generated junk and very short or garbled documents.
- **Safety and legal filtering.** Removing some categories of content and personal data. What exactly is removed differs by developer and is often not published in detail.
- **Mixing.** Choosing how much of each source to sample. More code makes a better coding model. The mix is a design decision.

Three consequences worth remembering:

- **Knowledge cutoff.** The model knows nothing after its data was collected unless you put the information in the prompt (see [RAG](./evaluation-and-rag)).
- **Memorization.** Text that appears many times in training can be reproduced verbatim. This matters for privacy, for copyright and for evaluation: a benchmark that leaked into the training set no longer measures what you think (see [Evaluation](./evaluation-and-rag)).
- **Data quality is a lever, not a constant.** The scaling laws below describe a fixed data distribution. Better data shifts the whole curve.

The full pipeline, from text extraction to MinHash deduplication and contamination checks, is in [Pretraining data](./pretraining-data).

### The training loop

Pretraining is ordinary deep learning at an extraordinary scale:

1. Sample a batch of token sequences of a fixed length (the context length).
2. Run the forward pass, compute the cross-entropy at every position.
3. Backpropagate and update the weights, almost always with [AdamW](../deep-learning/training-techniques).
4. Repeat for hundreds of thousands of steps.

The learning rate usually warms up linearly from zero for a short period and then decays, commonly along a cosine curve. Gradient clipping, mixed-precision arithmetic and data parallelism across many accelerators are standard. The details are in [Training techniques](../deep-learning/training-techniques). What is special here is only the size.

## Scaling: parameters, data and compute

### The three quantities

| Symbol | Quantity | Unit |
|---|---|---|
| $N$ | Model size | Parameters (excluding embeddings in the original papers) |
| $D$ | Dataset size | Training tokens |
| $C$ | Compute | Floating-point operations (FLOPs) |

They are tied together. A forward and backward pass costs about 6 FLOPs per parameter per token, so the total training compute is approximately

$$
C \approx 6\,N\,D
$$

(Kaplan et al., 2020). Fix any two and the third is determined. The practical question is: given a compute budget $C$, how should you split it between a bigger model and more data?

### Kaplan et al. (2020): loss follows power laws

"Scaling Laws for Neural Language Models" trained many transformers of different sizes on different amounts of data and found that test loss is predicted remarkably well by smooth **power laws** in each of $N$, $D$ and $C$, over many orders of magnitude, when the other factors are not the bottleneck. In their fits:

$$
L(N) \propto N^{-0.076}, \qquad L(D) \propto D^{-0.095}, \qquad L(C_{\min}) \propto C_{\min}^{-0.050}
$$

Two findings shaped the next few years:

- **Shape matters little.** At a fixed parameter count, depth versus width had only a small effect across a wide range.
- **Spend extra compute mostly on a bigger model.** Their analysis concluded that as the budget grows, model size should grow much faster than data, roughly $D \propto N^{0.74}$.

A power law with a small exponent means steady but expensive progress: with $L \propto C^{-0.05}$, a tenfold increase in compute lowers the loss by about 11%.

### Hoffmann et al. (2022): scale data as fast as parameters

"Training Compute-Optimal Large Language Models", usually called the Chinchilla paper, revisited the trade-off with over 400 training runs and reached a different conclusion: for a compute-optimal model, **parameters and training tokens should be scaled in equal proportion**. Double the model, double the data. They attribute the difference from Kaplan et al. partly to tuning the learning-rate schedule to each training length and to including larger models.

One of their three analyses fits the loss with a simple form:

$$
L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}
$$

$E$ is the irreducible loss of the data. The second term is the penalty for a model that is too small. The third is the penalty for too little data. The paper reports $\alpha \approx 0.34$ and $\beta \approx 0.28$.

The implication was that the large models of the time were **too big for the amount of data they had seen**. To demonstrate it, the authors trained Chinchilla, a 70 billion parameter model on 1.4 trillion tokens, with the same compute budget as the earlier 280 billion parameter Gopher. The smaller model trained on four times more data was better across a wide range of evaluations. The ratio of 1.4 trillion tokens to 70 billion parameters is the source of the popular rule of thumb of about **20 training tokens per parameter**.

```python
def training_flops(n_params, n_tokens):
    return 6 * n_params * n_tokens


def chinchilla_loss(N, D, E=1.69, A=406.4, B=410.7, alpha=0.34, beta=0.28):
    """Parametric fit reported in Hoffmann et al. (2022). Illustrative, not a law of nature."""
    return E + A / N ** alpha + B / D ** beta


def best_split(C, grid=2000):
    """Given compute C = 6 N D, search for the model size N with the lowest predicted loss."""
    Ns = np.logspace(7, 13, grid)
    Ds = C / (6 * Ns)
    i = np.argmin(chinchilla_loss(Ns, Ds))
    return Ns[i], Ds[i]


def test_scaling_arithmetic():
    # Chinchilla: 70B parameters, 1.4T tokens.
    assert 1.4e12 / 70e9 == 20.0                                    # tokens per parameter
    assert np.isclose(training_flops(70e9, 1.4e12), 5.88e23)

    # Kaplan: 10x compute at L ~ C^-0.05 cuts the (reducible) loss by about 11%.
    assert np.isclose(1 - 10 ** -0.05, 0.109, atol=0.001)

    # Under the fitted form, 10x more compute should be split between a bigger model AND more data.
    N1, D1 = best_split(1e21)
    N2, D2 = best_split(1e22)
    assert 2.5 < N2 / N1 < 3.3        # model grows about 2.8x  (10 ** 0.45)
    assert 3.0 < D2 / D1 < 4.0        # data grows about 3.5x   (10 ** 0.55)

    # A model that is 4x too large for a fixed budget is predicted to be worse than the optimum.
    C = training_flops(70e9, 1.4e12)
    N_opt, D_opt = best_split(C)
    assert chinchilla_loss(N_opt, D_opt) < chinchilla_loss(4 * N_opt, D_opt / 4)
```

Minimizing the fitted form under the constraint $C = 6ND$ gives $N \propto C^{\beta/(\alpha+\beta)}$ and $D \propto C^{\alpha/(\alpha+\beta)}$, which with the reported exponents is about $C^{0.45}$ and $C^{0.55}$. The paper's other two analyses give exponents closer to 0.5 each. All three say the same thing: grow both.

### How to read scaling laws

- **They are empirical fits, not theorems.** They summarize experiments on particular architectures, data and training recipes, over a particular range of sizes. The constants are not universal. Extrapolation far beyond the fitted range is a bet.
- **They predict pretraining loss.** Lower loss tends to bring better downstream performance, but the laws say nothing directly about any specific skill.
- **Compute-optimal for training is not optimal for deployment.** A smaller model trained on more data than the "optimal" amount costs extra to train but is cheaper every time it is used. If a model will serve a lot of traffic, overtraining a smaller model can be the better economic choice.
- **Data must exist.** "Twice the parameters, twice the tokens" assumes you have twice as much text of the same quality.

### What scale buys: in-context learning

The GPT-3 paper (Brown et al., 2020) showed that a large enough pretrained model can perform many tasks it was never explicitly trained for when the task is described in the prompt, with zero or a few examples. This is **in-context learning**: no weights change, the "learning" happens inside one forward pass. Few-shot performance improved steadily with model size. It is the reason one pretrained model can be a translator, a classifier and a programmer, and it is the capability that every prompt, [RAG](./evaluation-and-rag) system and [agent](../agents/tool-use-and-agent-loops) in the rest of this book relies on.

Why in-context learning works, and how to use it, is in [Prompting, reasoning and test-time compute](./prompting-and-test-time-compute#in-context-learning).

## Common misconceptions

- **"A token is a word."** Tokens are subword pieces. One word can be several tokens, and a token can include a leading space or be part of a multi-byte character.
- **"All models tokenize the same way."** Each family trains its own tokenizer. Counts and boundaries differ.
- **"BPE merges whatever is most frequent at encoding time."** Encoding applies the merges learned during training, in their learned order. It does not recount anything.
- **"The model was trained to answer questions."** A pretrained model was trained only to continue text. Helpful question answering comes from [fine-tuning](./fine-tuning) on top.
- **"Teacher forcing means the model is fed its own output."** It is the opposite: during training the model is fed the true previous tokens.
- **"Lower perplexity always means a more useful model."** Perplexity measures how well the model predicts a particular text distribution. It is not comparable across tokenizers, and it does not measure helpfulness or truthfulness.
- **"Chinchilla says a model must have exactly 20 tokens per parameter."** That ratio falls out of one compute-optimal analysis for one setup. It is a rule of thumb for training efficiency, and deployment economics often justify training a smaller model for longer.
- **"Scaling laws guarantee future progress."** They describe measured trends. Nothing guarantees the trend continues outside the measured range.

## Explain it simply

Before a model can read, text has to be chopped into pieces from a fixed list, a bit like building every sentence out of a box of Lego bricks. Common words get their own brick. Rare words are built from smaller bricks, down to single letters if needed. The brick list is made by looking at a lot of text and repeatedly gluing together the two pieces that most often sit next to each other.

Training is then a guessing game played trillions of times. Cover up the next piece of a real sentence, ask the model to guess it, show it the answer, and nudge its numbers so that the right answer would have been a little more likely. Nobody labels anything: the text itself is the answer key. To guess well across all of human writing, the model is forced to absorb grammar, facts and patterns of reasoning, the way someone who had to finish millions of other people's sentences would end up knowing a lot about the world.

Scaling laws are the measured exchange rates of this game. They say how much better the guessing gets when you make the model bigger, feed it more text or spend more computing, and they warn that the three have to grow together. A huge brain that has read only a little is as wasteful as a small brain made to read everything.

## Practice questions

1. Why do language models use subword tokens instead of characters or whole words?
2. Describe the BPE training algorithm. What does it output, and how is that output used to encode new text?
3. What problem does byte-level BPE solve?
4. Write the next-token prediction loss for a sequence. What is the loss of a model that predicts uniformly over a vocabulary of 50,000 tokens?
5. What is teacher forcing, and why can a decoder-only model compute a loss at every position in one forward pass?
6. How does masked language modeling differ from causal language modeling, and what is each better suited to?
7. Roughly how many FLOPs does training cost in terms of parameters $N$ and tokens $D$?
8. What did Kaplan et al. (2020) and Hoffmann et al. (2022) each conclude about how to spend a larger compute budget?
9. Why might you deliberately train a model that is smaller than the compute-optimal size?
10. What is in-context learning?

::: details Answers
1. Characters give a tiny vocabulary but very long sequences and force the model to learn spelling first. Words give a huge vocabulary and cannot represent unseen words. Subwords give a moderate fixed vocabulary, short sequences for common text and the ability to encode any string by falling back to smaller pieces.
2. Start with single characters (or bytes). Repeatedly count all adjacent symbol pairs in the corpus and merge the most frequent pair into a new symbol, for a chosen number of merges. The output is an ordered list of merges. To encode new text, split it into base symbols and apply the merges in the order they were learned.
3. With a character-level base vocabulary, a character never seen in training cannot be encoded. Running BPE over UTF-8 bytes gives a complete base vocabulary of 256 symbols, so every string is encodable and nothing is out of vocabulary.
4. $\mathcal{L} = -\frac{1}{n}\sum_t \log p_\theta(x_t \mid x_{<t})$. A uniform model assigns probability $1/50000$ to every token, so the loss is $\ln 50000 \approx 10.8$ and the perplexity is 50,000.
5. Teacher forcing feeds the true previous tokens as input during training, not the model's own predictions. Because of the causal mask, the output at position $t$ depends only on tokens up to $t$, so all positions can be predicted in parallel without any of them seeing its own answer.
6. Masked LM hides some tokens and predicts them using context on both sides, which gives strong bidirectional representations for classification and retrieval but cannot generate text left to right. Causal LM predicts each token from the left context only, supervises every position and generates text naturally.
7. About $C \approx 6ND$.
8. Kaplan et al. found power-law relations between loss and $N$, $D$ and $C$, and concluded that extra compute should go mostly into a larger model, with data growing more slowly (about $D \propto N^{0.74}$). Hoffmann et al. found that parameters and data should scale in equal proportion, and showed that a 70B model trained on 1.4T tokens beat a 280B model trained with the same compute.
9. Inference cost. A smaller model trained on more data than is compute-optimal costs more to train for the same quality but is cheaper for every request served, which can dominate total cost for a widely used model.
10. A pretrained model performing a new task from instructions or a few examples placed in its prompt, with no weight updates.
:::

## Suggested exercises

- Extend `train_bpe` to work on raw text instead of pre-counted words, and to operate on UTF-8 bytes. Train it on a few paragraphs and inspect the first 50 merges.
- Write `bpe_decode` that turns a list of tokens back into text and check that encoding then decoding is lossless.
- Using `chinchilla_loss`, plot the predicted loss against $N$ for a fixed compute budget and locate the minimum. Repeat for three budgets a factor of 10 apart.
- Compute the perplexity of a bigram model you train on a small text file, and compare it with a uniform model.

## Further reading

- Sennrich, Haddow and Birch, [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) (2015). BPE for tokenization, including the small worked example this chapter's corpus is modeled on.
- Radford et al., [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (2019). GPT-2 and byte-level BPE.
- Wu et al., [Google's Neural Machine Translation System](https://arxiv.org/abs/1609.08144) (2016), which uses WordPiece, and Devlin et al., [BERT](https://arxiv.org/abs/1810.04805) (2018), for masked language modeling.
- Kudo, [Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates](https://arxiv.org/abs/1804.10959) (2018), the unigram model, and Kudo and Richardson, [SentencePiece](https://arxiv.org/abs/1808.06226) (2018).
- Kaplan et al., [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) (2020).
- Hoffmann et al., [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) (2022). The Chinchilla paper.
- Brown et al., [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) (2020). GPT-3, its training data and in-context learning.
- Loshchilov and Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) (2017). AdamW.
- Hugging Face, [Summary of the tokenizers](https://huggingface.co/docs/transformers/tokenizer_summary). A free overview of BPE, WordPiece and unigram.
- OpenAI, [tiktoken](https://github.com/openai/tiktoken) (MIT license). A fast BPE tokenizer you can use to count tokens.
