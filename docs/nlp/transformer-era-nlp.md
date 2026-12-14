---
title: "Transformer-era NLP"
description: "How BERT-style encoders are pretrained and fine-tuned for classification, NER and QA, plus CRFs, sentence embeddings and multilingual models."
---

# Transformer-era NLP

Transformer-era NLP is the practice of taking one large pretrained transformer, most often a bidirectional encoder such as BERT, and adapting it to a task with a small output layer and a little labeled data. This chapter covers how those encoders are pretrained, the fine-tuning recipes for classification, tagging and question answering, conditional random fields, sentence embeddings and multilingual models.

## Where this fits

[Pre-transformer NLP](./pre-transformer-nlp) ended with two loose threads: static word vectors give "bank" one vector whatever the sentence, and each task needed its own hand-designed network on top of those vectors. This chapter picks up both. It assumes the architecture from [Transformers in detail](../llms/transformers) and the subword tokenizers and pretraining objectives introduced in [Tokenization, pretraining and scaling](../llms/tokenization-and-pretraining), and it does not repeat them.

The chapters on large language models follow the decoder-only line: models that generate text. This chapter follows the other line, the **encoder** models that read text and output vectors or labels. They are smaller and less visible than chat models, and they still run most production classification, tagging and retrieval. The retrieval side is continued in [Retrieval and vector search](../llms/retrieval-and-vector-search), and the adaptation methods for generative models are in [Fine-tuning](../llms/fine-tuning). The classical topics of a graduate NLP course that are not here, such as parsing, are on the [CS 6320 course page](../coursework/cs-6320-natural-language-processing).

## The shift: one pretrained model, many small heads

Before 2018 a typical NLP system was built per task. You downloaded static embeddings (word2vec or GloVe), then designed a network for the task on top of them: a BiLSTM with a CRF for named entities, a pair of LSTMs with cross-attention for question answering, a convolutional network for sentiment. Only the embedding table was pretrained. Every other weight started random and had to be learned from the task's own labeled data, which was usually a few thousand to a few hundred thousand examples.

Two things changed.

**Contextual embeddings.** A static embedding is a lookup: one vector per vocabulary entry. A **contextual embedding** is the output of a network that has read the whole sentence, so each *occurrence* of a word gets its own vector. ELMo (Peters et al., 2018) built these from the internal states of a deep bidirectional LSTM language model and showed that swapping them in for static vectors improved many existing task architectures at once.

**Pretrain the whole network, not only the inputs.** BERT (Devlin et al., 2018) went further. Instead of feeding contextual vectors into a task-specific network, it pretrained a deep transformer encoder on unlabeled text and then **fine-tuned all of its weights** on the task, adding only one small output layer. The task-specific architecture shrank to a single matrix. The knowledge that used to be designed into the architecture (which words to compare, how far to look) is now learned during pretraining and lives in the weights.

| | Before | After |
|---|---|---|
| Pretrained part | Embedding table | The entire encoder |
| Task-specific part | A custom deep network | One linear layer (the **head**) |
| A word's vector | Fixed | Depends on the sentence |
| Labeled data needed | A lot | Hundreds to thousands of examples often suffice |

## BERT

### An encoder with bidirectional attention

BERT is the encoder half of the [transformer](../llms/transformers#encoder-decoder-and-encoder-decoder): a stack of self-attention and MLP blocks with **no causal mask**. Every token attends to every other token, left and right, in every layer. The output is one vector per input token.

The paper defines two sizes. BERT-base has 12 layers, hidden size 768 and 12 attention heads, about 110 million parameters. BERT-large has 24 layers, hidden size 1024 and 16 heads, about 340 million. Both were pretrained on BooksCorpus and English Wikipedia, roughly 3.3 billion words together.

Removing the causal mask has a price. A model that can see the next word cannot be trained to predict the next word, because the answer is in its input. BERT needs a different training objective (below), and it cannot generate text left to right.

### The input representation

<figure>
<svg viewBox="0 0 360 268" width="360" role="img" aria-label="BERT input representation. A row of eight tokens: CLS, who, play, ed, SEP, she, did, SEP. Below it a row of segment labels, A for the first five and B for the last three, and a row of positions zero to seven. The three rows are summed and passed to a transformer encoder, which outputs one vector per token, labeled C and T1 to T7.">
  <g fill="none" stroke="currentColor" stroke-width="1.2">
    <rect x="14" y="20" width="38" height="22"/><rect x="56" y="20" width="38" height="22"/><rect x="98" y="20" width="38" height="22"/><rect x="140" y="20" width="38" height="22"/><rect x="182" y="20" width="38" height="22"/><rect x="224" y="20" width="38" height="22"/><rect x="266" y="20" width="38" height="22"/><rect x="308" y="20" width="38" height="22"/>
    <rect x="14" y="66" width="38" height="22"/><rect x="56" y="66" width="38" height="22"/><rect x="98" y="66" width="38" height="22"/><rect x="140" y="66" width="38" height="22"/><rect x="182" y="66" width="38" height="22"/><rect x="224" y="66" width="38" height="22"/><rect x="266" y="66" width="38" height="22"/><rect x="308" y="66" width="38" height="22"/>
    <rect x="14" y="112" width="38" height="22"/><rect x="56" y="112" width="38" height="22"/><rect x="98" y="112" width="38" height="22"/><rect x="140" y="112" width="38" height="22"/><rect x="182" y="112" width="38" height="22"/><rect x="224" y="112" width="38" height="22"/><rect x="266" y="112" width="38" height="22"/><rect x="308" y="112" width="38" height="22"/>
    <rect x="14" y="162" width="332" height="34" stroke-width="1.8"/>
    <rect x="14" y="216" width="38" height="22"/><rect x="56" y="216" width="38" height="22"/><rect x="98" y="216" width="38" height="22"/><rect x="140" y="216" width="38" height="22"/><rect x="182" y="216" width="38" height="22"/><rect x="224" y="216" width="38" height="22"/><rect x="266" y="216" width="38" height="22"/><rect x="308" y="216" width="38" height="22"/>
    <path d="M180 136 L180 156 M180 198 L180 210"/>
  </g>
  <g fill="currentColor">
    <path d="M176 154 L184 154 L180 161 Z"/><path d="M176 208 L184 208 L180 215 Z"/>
  </g>
  <g fill="currentColor" fill-opacity="0.15">
    <rect x="182" y="66" width="38" height="22"/><rect x="224" y="66" width="38" height="22"/><rect x="266" y="66" width="38" height="22"/><rect x="308" y="66" width="38" height="22"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="14" y="14" text-anchor="start">Token embedding (WordPiece)</text>
    <text x="33" y="36">[CLS]</text><text x="75" y="36">who</text><text x="117" y="36">play</text><text x="159" y="36">##ed</text><text x="201" y="36">[SEP]</text><text x="243" y="36">she</text><text x="285" y="36">did</text><text x="327" y="36">[SEP]</text>
    <text x="14" y="60" text-anchor="start">+ segment embedding</text>
    <text x="33" y="82">A</text><text x="75" y="82">A</text><text x="117" y="82">A</text><text x="159" y="82">A</text><text x="201" y="82">A</text><text x="243" y="82">B</text><text x="285" y="82">B</text><text x="327" y="82">B</text>
    <text x="14" y="106" text-anchor="start">+ position embedding</text>
    <text x="33" y="128">0</text><text x="75" y="128">1</text><text x="117" y="128">2</text><text x="159" y="128">3</text><text x="201" y="128">4</text><text x="243" y="128">5</text><text x="285" y="128">6</text><text x="327" y="128">7</text>
    <text x="180" y="184">Transformer encoder, bidirectional attention</text>
    <text x="33" y="232">C</text><text x="75" y="232">T1</text><text x="117" y="232">T2</text><text x="159" y="232">T3</text><text x="201" y="232">T4</text><text x="243" y="232">T5</text><text x="285" y="232">T6</text><text x="327" y="232">T7</text>
    <text x="180" y="258">one contextual vector per input token</text>
  </g>
</svg>
<figcaption>BERT's input for the sentence pair "who played" and "she did". Three embeddings are added at each position: the token, the segment (A or B) and the position. The encoder returns one vector per token; the vector over <code>[CLS]</code>, written C, is used for whole-input decisions.</figcaption>
</figure>

BERT was designed so that one input format covers single sentences and sentence pairs.

- **WordPiece tokens.** Text is split into subword pieces from a vocabulary of 30,000. A piece that continues a word is written with a `##` prefix, so `played` may become `play`, `##ed`. How the vocabulary is learned is in [Tokenization, pretraining and scaling](../llms/tokenization-and-pretraining#other-subword-schemes).
- **`[CLS]`** is a special token placed first in every input. It stands for no word. Because attention lets it gather from every position, its output vector is used as a summary of the whole input for classification.
- **`[SEP]`** ends each segment. A pair is laid out as `[CLS] A [SEP] B [SEP]`.
- **Segment embeddings.** A learned vector for "segment A" is added to every token of the first segment and a different one for "segment B" to the second. Without it the model would have to infer the boundary from `[SEP]` alone.
- **Position embeddings.** A learned vector per position, as in [Transformers in detail](../llms/transformers#absolute-positions-added-to-the-embeddings). The table has a fixed number of rows (512 for BERT), which is a hard limit on input length.

The input to the first layer at each position is the sum of the three.

```python
def bert_input(tokens_a, tokens_b=None):
    """Lay out one or two tokenized segments the way BERT expects. Returns (tokens, segment_ids)."""
    tokens = ["[CLS]"] + tokens_a + ["[SEP]"]
    segments = [0] * len(tokens)
    if tokens_b is not None:
        tokens += tokens_b + ["[SEP]"]
        segments += [1] * (len(tokens_b) + 1)
    return tokens, segments


pair_tokens, pair_segments = bert_input(["who", "play", "##ed"], ["she", "did"])
assert pair_tokens == ["[CLS]", "who", "play", "##ed", "[SEP]", "she", "did", "[SEP]"]
assert pair_segments == [0, 0, 0, 0, 0, 1, 1, 1]          # the first [SEP] belongs to segment A
assert bert_input(["hello"]) == (["[CLS]", "hello", "[SEP]"], [0, 0, 0])
```

### Masked language modeling

The pretraining task is a fill-in-the-blank test. Hide some tokens, and train the model to recover them from everything else in the input. This is **masked language modeling (MLM)**. Since the blank can be filled using words on both sides, the model is pushed to build representations that use both directions.

The exact procedure matters:

1. Choose 15% of the token positions at random (never the special tokens). Only these positions contribute to the loss.
2. For each chosen position:
   - 80% of the time, replace the token with `[MASK]`.
   - 10% of the time, replace it with a random token from the vocabulary.
   - 10% of the time, leave it unchanged.
3. The model outputs a distribution over the vocabulary at each chosen position, and the loss is cross-entropy against the **original** token.

Why not always use `[MASK]`? Because `[MASK]` never appears when the model is later fine-tuned or used. A model that only ever predicted at `[MASK]` positions could learn that positions holding real words need no careful representation, which is the opposite of what you want downstream. The other two cases repair this:

- **Unchanged (10%).** The model is sometimes asked to predict a token it can see. So it cannot assume that a visible token is exempt, and its representation of real words is pulled toward the word that is there.
- **Random (10%).** The token at a chosen position is sometimes wrong. So the model cannot copy the input either. It has to check every token against its context.

From the model's side, any position might be one it is graded on, so it must keep a good contextual representation of every token. The random replacements are rare enough (1.5% of all tokens) not to damage the model's ability to read.

Overall, 12% of tokens become `[MASK]`, 1.5% become random and 1.5% are chosen but unchanged. The other 85% are context only. The code below implements the procedure and checks those proportions.

```python
import numpy as np

IGNORE_INDEX = -100          # label value meaning "no loss at this position"


def mlm_mask(token_ids, vocab_size, mask_id, n_special, rng, select_prob=0.15):
    """BERT-style masking. Ids below n_special are special tokens and are never chosen.

    Returns (inputs, labels): labels hold the original id at chosen positions and IGNORE_INDEX elsewhere.
    """
    token_ids = np.asarray(token_ids)
    inputs = token_ids.copy()
    labels = np.full_like(token_ids, IGNORE_INDEX)

    chosen = (token_ids >= n_special) & (rng.random(token_ids.shape) < select_prob)
    labels[chosen] = token_ids[chosen]

    roll = rng.random(token_ids.shape)
    use_mask = chosen & (roll < 0.8)
    use_random = chosen & (roll >= 0.8) & (roll < 0.9)        # the remaining 10% stay as they are
    inputs[use_mask] = mask_id
    inputs[use_random] = rng.integers(n_special, vocab_size, size=int(use_random.sum()))
    return inputs, labels


def test_mlm_mask_proportions():
    rng = np.random.default_rng(0)
    vocab_size, mask_id, n_special = 30_000, 3, 5             # ids 0..4: [PAD] [CLS] [SEP] [MASK] [UNK]
    tokens = rng.integers(n_special, vocab_size, size=200_000)
    tokens[::50] = 1                                          # sprinkle in some [CLS] tokens
    inputs, labels = mlm_mask(tokens, vocab_size, mask_id, n_special, rng)

    chosen = labels != IGNORE_INDEX
    ordinary = tokens >= n_special
    assert not chosen[~ordinary].any()                        # special tokens are never chosen
    assert abs(chosen.sum() / ordinary.sum() - 0.15) < 0.005
    assert (labels[chosen] == tokens[chosen]).all()           # the target is always the original token
    assert (inputs[~chosen] == tokens[~chosen]).all()         # unchosen positions are untouched

    masked = chosen & (inputs == mask_id)
    unchanged = chosen & (inputs == tokens)
    randomized = chosen & ~masked & ~unchanged
    assert abs(masked.sum() / chosen.sum() - 0.80) < 0.01
    assert abs(randomized.sum() / chosen.sum() - 0.10) < 0.01
    assert abs(unchanged.sum() / chosen.sum() - 0.10) < 0.01
    assert abs(masked.sum() / ordinary.sum() - 0.12) < 0.005  # 0.15 * 0.8 of all tokens become [MASK]
```

Time and space are $O(n)$ in the number of tokens. Two details are worth knowing. A random replacement occasionally draws the original token by chance, which the test counts as unchanged (with a 30,000-token vocabulary that is a handful of cases). And the mask can be drawn once when the data is prepared (**static masking**) or freshly each time a sentence is sampled (**dynamic masking**); with the second, the model sees a different set of blanks on every pass.

MLM has a known inefficiency: only 15% of positions produce a training signal per pass, where a causal language model learns from every position. The comparison between objectives is in [Tokenization, pretraining and scaling](../llms/tokenization-and-pretraining#other-pretraining-objectives).

### Next sentence prediction, and why it was dropped

BERT had a second objective aimed at sentence-pair tasks. In **next sentence prediction (NSP)** the input is a pair of segments. Half the time segment B really follows segment A in the corpus, and half the time B is a random segment from elsewhere. A classifier on the `[CLS]` vector predicts which.

Later work found NSP was not pulling its weight:

- **RoBERTa** (Liu et al., 2019) removed the NSP loss and trained on long contiguous spans of text instead. Downstream results matched or slightly improved.
- **ALBERT** (Lan et al., 2019) gave a reason. A random segment usually comes from a different document about a different topic, so the classifier can win by detecting a topic change, which MLM already teaches. NSP mixes an easy topic task with the harder coherence task it was meant to teach. ALBERT replaced it with **sentence-order prediction**: both segments are consecutive, and the negative example is the same two segments swapped, so topic gives no hint.

The practical consequence is that the `[CLS]` vector of a pretrained encoder is not a meaningful sentence summary until you fine-tune it. In models without NSP, nothing during pretraining ever read from it.

### The family tree in brief

Each successor changed one or two things about the recipe.

| Model | What changed | What it bought |
|---|---|---|
| RoBERTa (2019) | Same architecture, better training: dynamic masking, no NSP, far larger batches, about ten times more text, byte-level BPE | A much stronger model, showing BERT was undertrained |
| ALBERT (2019) | Small factorized embedding matrix; one set of block weights shared across all layers; sentence-order prediction | Far fewer parameters |
| DistilBERT (2019) | A half-depth student trained to imitate BERT's outputs (knowledge distillation) | About 40% smaller and 60% faster, keeping about 97% of BERT's score on language-understanding benchmarks |
| ELECTRA (2020) | Replaced-token detection in place of MLM | Learns from every position, so it is more compute-efficient |
| DeBERTa (2020) | Disentangled attention: separate content and relative-position vectors | Stronger at the same size |

Three of these deserve a sentence more.

**ALBERT's sharing saves memory, not time.** All layers reuse one set of weights, so the file is small, but an input still passes through every layer, so a forward pass costs about what it would without sharing.

**ELECTRA changes the question.** A small masked language model, the **generator**, fills the masked positions with plausible tokens. The main model, the **discriminator**, reads the resulting sentence and decides for every token whether it is the original or a replacement. This **replaced-token detection** is a binary decision at 100% of positions instead of a vocabulary-sized prediction at 15% of them, and the input contains no `[MASK]` tokens, so the mismatch with fine-tuning disappears. The generator is trained by ordinary maximum likelihood (it is not adversarial) and is thrown away afterward. A generator that is too strong makes the discriminator's job too hard, so it is kept smaller than the discriminator.

**DeBERTa separates what from where.** BERT adds a position vector to the token vector and lets attention sort them out. DeBERTa keeps a content vector and a relative-position vector for each pair of tokens and computes the attention score as a sum of content-to-content, content-to-position and position-to-content terms. Absolute positions are injected only near the output, just before the layer that predicts masked tokens.

Work on encoders has continued. ModernBERT (Warner et al., 2024) applies newer architectural choices from LLMs to an encoder and supports inputs of 8,192 tokens.

### Encoder, decoder, or both

The three transformer families differ in what they can see and what they emit. [Transformers in detail](../llms/transformers#encoder-decoder-and-encoder-decoder) gives the architectural view; here is the task view.

| Family | Sees | Emits | Fits when |
|---|---|---|---|
| Encoder-only (BERT) | Whole input, both directions | A vector per token | The output is a label, a tag per token, a span of the input, or an embedding |
| Decoder-only (GPT) | Tokens to the left | The next token | The output is free text, or the task is specified by a prompt |
| Encoder-decoder (T5) | Whole input in the encoder; left context in the decoder | A new sequence | The output is text that is a function of an input: translation, summarization |

**T5** (Raffel et al., 2019) pushed the encoder-decoder idea to its limit by casting *every* task as **text-to-text**. The input is a string, usually starting with a short task description, and the output is a string, even for classification, where the model writes the label as a word. One model, one loss and one decoding procedure cover every task. The cost is that outputs must be parsed, and a model can write a string that is not a valid label.

A useful rule: if the answer is a choice among a fixed set or a pointer into the input, an encoder with a head does it with one forward pass and gives a proper probability for each option. If the answer has to be composed, you need a decoder.

## Fine-tuning recipes

Fine-tuning means: load the pretrained encoder, add a randomly initialized head, and train **everything** on labeled data with a small learning rate. Each recipe below is the same three decisions: which output vectors feed the head, what the loss is, and what tends to go wrong.

<figure>
<svg viewBox="0 0 360 336" width="360" role="img" aria-label="Three task heads on the encoder's output vectors. Top: sequence classification, where only the CLS vector feeds a linear layer and softmax to give one label. Middle: token classification, where each token vector gets its own tag, shown as B-PER, I-PER, O, B-LOC. Bottom: extractive question answering, where each token gets a start score and an end score, and the answer is the span between the best start and end.">
  <g fill="none" stroke="currentColor" stroke-width="1.2">
    <rect x="14" y="74" width="44" height="22" stroke-width="2.2"/><rect x="70" y="74" width="44" height="22"/><rect x="126" y="74" width="44" height="22"/><rect x="182" y="74" width="44" height="22"/><rect x="238" y="74" width="44" height="22"/><rect x="294" y="74" width="44" height="22"/>
    <rect x="14" y="34" width="160" height="22"/>
    <path d="M36 72 L36 62 M176 45 L194 45"/>
    <rect x="14" y="178" width="44" height="22"/><rect x="70" y="178" width="44" height="22" stroke-width="2.2"/><rect x="126" y="178" width="44" height="22" stroke-width="2.2"/><rect x="182" y="178" width="44" height="22" stroke-width="2.2"/><rect x="238" y="178" width="44" height="22" stroke-width="2.2"/><rect x="294" y="178" width="44" height="22"/>
    <path d="M92 176 L92 162 M148 176 L148 162 M204 176 L204 162 M260 176 L260 162"/>
    <rect x="14" y="282" width="44" height="22"/><rect x="70" y="282" width="44" height="22"/><rect x="126" y="282" width="44" height="22" stroke-width="2.2"/><rect x="182" y="282" width="44" height="22"/><rect x="238" y="282" width="44" height="22" stroke-width="2.2"/><rect x="294" y="282" width="44" height="22"/>
    <path d="M148 280 L148 266 M260 280 L260 266"/>
    <path d="M126 310 L126 314 L282 314 L282 310"/>
  </g>
  <g fill="currentColor">
    <path d="M32 63 L40 63 L36 56 Z"/><path d="M193 41 L193 49 L200 45 Z"/>
    <path d="M88 163 L96 163 L92 156 Z"/><path d="M144 163 L152 163 L148 156 Z"/><path d="M200 163 L208 163 L204 156 Z"/><path d="M256 163 L264 163 L260 156 Z"/>
    <path d="M144 267 L152 267 L148 260 Z"/><path d="M256 267 L264 267 L260 260 Z"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="14" y="16" text-anchor="start" font-weight="600">Sequence classification: one label</text>
    <text x="94" y="49">linear layer + softmax</text>
    <text x="206" y="49" text-anchor="start">label: positive</text>
    <text x="36" y="90">[CLS]</text><text x="92" y="90">h1</text><text x="148" y="90">h2</text><text x="204" y="90">h3</text><text x="260" y="90">h4</text><text x="316" y="90">[SEP]</text>
    <text x="14" y="126" text-anchor="start" font-weight="600">Token classification: one tag per token</text>
    <text x="92" y="150">B-PER</text><text x="148" y="150">I-PER</text><text x="204" y="150">O</text><text x="260" y="150">B-LOC</text>
    <text x="36" y="194">[CLS]</text><text x="92" y="194">h1</text><text x="148" y="194">h2</text><text x="204" y="194">h3</text><text x="260" y="194">h4</text><text x="316" y="194">[SEP]</text>
    <text x="14" y="230" text-anchor="start" font-weight="600">Extractive QA: start and end scores</text>
    <text x="148" y="254">start</text><text x="260" y="254">end</text>
    <text x="36" y="298">[CLS]</text><text x="92" y="298">h1</text><text x="148" y="298">h2</text><text x="204" y="298">h3</text><text x="260" y="298">h4</text><text x="316" y="298">[SEP]</text>
    <text x="204" y="330">answer span</text>
  </g>
</svg>
<figcaption>The three head shapes. All sit on the same encoder outputs. Classification reads only the <code>[CLS]</code> vector. Token classification applies one shared linear layer at every token. Extractive QA scores every token as a possible start and a possible end of the answer.</figcaption>
</figure>

### Sequence classification

**Task.** One label for the whole input: sentiment, topic, spam, intent.

**Head.** Take the final vector over `[CLS]`, call it $\mathbf{c} \in \mathbb{R}^{H}$. BERT passes it through one more dense layer with a tanh (the **pooler**, originally trained by NSP), then dropout. The head proper is a single matrix $W \in \mathbb{R}^{K \times H}$ for $K$ classes:

$$
\mathbf{p} = \operatorname{softmax}(W\,\tanh(W_p \mathbf{c} + \mathbf{b}_p) + \mathbf{b})
$$

**Loss.** Cross-entropy against the gold class. For multi-label problems (any subset of tags can apply) use a sigmoid per class with binary cross-entropy. For a regression target such as a similarity score, use one output and squared error.

```python
def cls_head_loss(cls_vector, pooler_w, pooler_b, head_w, head_b, label):
    """Cross-entropy of a classification head on the [CLS] vector. Returns (loss, probabilities)."""
    pooled = np.tanh(pooler_w @ cls_vector + pooler_b)
    logits = head_w @ pooled + head_b
    logits = logits - logits.max()                        # numerical stability
    log_probs = logits - np.log(np.exp(logits).sum())
    return -log_probs[label], np.exp(log_probs)


def test_cls_head_starts_at_log_k():
    rng = np.random.default_rng(1)
    hidden, n_classes = 16, 4
    cls_vector = rng.normal(size=hidden)
    pooler_w, pooler_b = rng.normal(size=(hidden, hidden)) * 0.1, np.zeros(hidden)
    # A head initialized at zero predicts uniformly, so the first loss should be ln(K).
    loss, probs = cls_head_loss(cls_vector, pooler_w, pooler_b, np.zeros((n_classes, hidden)), np.zeros(n_classes), 2)
    assert np.allclose(probs, 0.25) and np.isclose(loss, np.log(4))
```

That test is also a debugging habit: with a freshly initialized head, the first training loss should be close to $\ln K$. If it is far above, something is wrong with the labels or the head.

**The recipe.** The numbers the BERT paper used are still a good starting point: a learning rate chosen from about $2 \times 10^{-5}$ to $5 \times 10^{-5}$, batch size 32, around 3 epochs, with the learning rate warmed up linearly and then decayed to zero. These are tiny by the standards of training from scratch, and for a reason: the pretrained weights are already good, and large steps destroy them before the random head has learned anything useful.

**Gotchas.**

- **Instability on small data.** Fine-tuning the same model on the same few thousand examples with different random seeds can give very different results, and some runs fail outright, scoring no better than always predicting the majority class. The BERT authors saw this with BERT-large and reran with several seeds. Mosbach et al. (2021) traced failed runs to an optimization problem, vanishing gradients early in training, rather than to forgetting or to the dataset being small as such. Their fix is unglamorous: a small learning rate ($2 \times 10^{-5}$) with warmup over the first 10% of steps, Adam with bias correction switched on, and training for more epochs (they use 20 on small sets) instead of stopping at 3.
- **Always report several seeds.** On small datasets the seed-to-seed spread can exceed the difference between two methods.
- **Layer-wise learning-rate decay.** Lower layers hold general features (word identity, syntax) and upper layers hold features closest to the pretraining task, which most need to change. So give each layer its own learning rate, shrinking geometrically toward the bottom: with decay $\xi$ and $L$ layers, layer $\ell$ gets $\eta \cdot \xi^{L - \ell}$. ELECTRA's fine-tuning used $\xi$ of 0.8 or 0.9 depending on model size.
- **Truncation.** Inputs longer than the position table are cut off. For long documents decide deliberately what to keep, or classify chunks and combine.
- **Padding.** Batches are padded to a common length, and the attention mask must hide the padding. A wrong mask does not crash; it quietly lowers accuracy.

```python
def layerwise_learning_rates(base_lr, decay, n_layers):
    """Learning rate for the embeddings (index 0) and each encoder layer 1..n_layers. The head uses base_lr."""
    return [base_lr * decay ** (n_layers - layer) for layer in range(n_layers + 1)]


llrd = layerwise_learning_rates(2e-5, 0.8, 12)
assert np.isclose(llrd[-1], 2e-5)                      # the top layer trains at the full rate
assert np.isclose(llrd[0], 2e-5 * 0.8 ** 12)           # the embeddings at about 7% of it
assert all(a < b for a, b in zip(llrd, llrd[1:]))
```

Updating every weight is not the only option. Freezing the encoder and training only the head is cheap but usually clearly worse. Low-rank adapters train a small number of added weights and get close to full fine-tuning; see [LoRA in the Fine-tuning chapter](../llms/fine-tuning#parameter-efficient-fine-tuning-lora).

### Token classification and NER

**Task.** One label per token: part-of-speech tags, or named entities with the [BIO scheme](./pre-transformer-nlp#named-entities-and-bio-tags) from the previous chapter (`B-X` begins an entity of type X, `I-X` continues it, `O` is outside).

**Tagging schemes.** BIO is the minimum. **BIOES** (also written BILOU) adds `E-X` for the last token of an entity and `S-X` for a single-token entity. It gives the model an explicit signal for where entities end, at the cost of more tags: with $k$ entity types, BIO has $2k + 1$ tags and BIOES has $4k + 1$.

**Head.** The same linear layer applied independently at every position: $\mathbf{p}_i = \operatorname{softmax}(W \mathbf{h}_i + \mathbf{b})$, with $W \in \mathbb{R}^{T \times H}$ for $T$ tags.

**Loss.** Cross-entropy averaged over the positions that carry a label.

**Gotcha 1: labels are per word, tokens are subwords.** Annotated data has one tag per word. The tokenizer may split a word into several pieces, and it adds `[CLS]` and `[SEP]`. You must decide which pieces carry the word's label. The two usual conventions:

- **First subword only.** The first piece of each word gets the word's label. Later pieces and special tokens get an "ignore" label so the loss skips them (libraries use the index -100 for this). At prediction time, read each word's tag from its first piece. This is what the BERT paper did.
- **All subwords.** Every piece gets a label, with `B-X` turned into `I-X` on continuation pieces so that an entity still starts once.

Either works. What does not work is forgetting to realign, which shifts every label after the first split word.

```python
def wordpiece_split(word, vocab):
    """Greedy longest-match-first split of one word into WordPiece tokens."""
    pieces, start = [], 0
    while start < len(word):
        end = len(word)
        while end > start:
            piece = word[start:end] if start == 0 else "##" + word[start:end]
            if piece in vocab:
                break
            end -= 1
        if end == start:
            return ["[UNK]"]                       # no piece matches: the whole word is unknown
        pieces.append(piece)
        start = end
    return pieces


def align_labels(words, word_labels, vocab):
    """First-subword alignment. Returns (tokens, token_labels, word_ids); None means 'no loss here'."""
    tokens, labels, word_ids = ["[CLS]"], [None], [None]
    for index, (word, label) in enumerate(zip(words, word_labels)):
        pieces = wordpiece_split(word, vocab)
        tokens += pieces
        labels += [label] + [None] * (len(pieces) - 1)
        word_ids += [index] * len(pieces)
    return tokens + ["[SEP]"], labels + [None], word_ids + [None]


def word_level_predictions(token_predictions, word_ids):
    """Collapse per-token predictions back to one tag per word, reading the first subword."""
    result, seen = [], set()
    for prediction, word_id in zip(token_predictions, word_ids):
        if word_id is not None and word_id not in seen:
            seen.add(word_id)
            result.append(prediction)
    return result


def test_label_alignment():
    vocab = {"ada", "love", "##lace", "lives", "in", "lon", "##don"}
    words = ["ada", "lovelace", "lives", "in", "london"]
    gold = ["B-PER", "I-PER", "O", "O", "B-LOC"]
    tokens, labels, word_ids = align_labels(words, gold, vocab)
    assert tokens == ["[CLS]", "ada", "love", "##lace", "lives", "in", "lon", "##don", "[SEP]"]
    assert labels == [None, "B-PER", "I-PER", None, "O", "O", "B-LOC", None, None]
    assert sum(label is not None for label in labels) == len(words)      # exactly one label per word
    # Whatever the model says on continuation pieces is ignored when mapping back to words.
    noisy = ["O", "B-PER", "I-PER", "O", "O", "O", "B-LOC", "B-PER", "O"]
    assert word_level_predictions(noisy, word_ids) == gold
```

**Gotcha 2: token accuracy is the wrong metric.** Most tokens are `O`, so a tagger that outputs `O` everywhere has high token accuracy and has found nothing. NER is scored at the **span level**: decode each tag sequence into a set of (type, start, end) spans, count a predicted span as correct only if type and both boundaries match a gold span exactly, and compute precision, recall and [F1](../ml/evaluation-metrics#f1-and-f-beta) over spans. An entity with one wrong boundary counts as both a false positive and a false negative.

```python
def bio_to_spans(tags):
    """Decode BIO tags into a set of (type, start, end) spans, end exclusive.

    An I-X that does not continue an X span is treated as starting one (the common lenient convention).
    """
    spans, start, current = set(), None, None
    for i, tag in enumerate(list(tags) + ["O"]):                 # the sentinel closes a final span
        prefix, _, kind = tag.partition("-")
        continues = prefix == "I" and kind == current
        if current is not None and not continues:
            spans.add((current, start, i))
            current = None
        if prefix == "B" or (prefix == "I" and not continues):
            start, current = i, kind
    return spans


def span_prf(gold_sequences, predicted_sequences):
    """Micro-averaged span precision, recall and F1 over a list of sentences."""
    true_pos = n_gold = n_pred = 0
    for gold, predicted in zip(gold_sequences, predicted_sequences):
        gold_spans, predicted_spans = bio_to_spans(gold), bio_to_spans(predicted)
        true_pos += len(gold_spans & predicted_spans)
        n_gold += len(gold_spans)
        n_pred += len(predicted_spans)
    precision = true_pos / n_pred if n_pred else 0.0
    recall = true_pos / n_gold if n_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def test_span_f1_versus_token_accuracy():
    gold = ["B-PER", "I-PER", "O", "O", "O", "O", "B-LOC", "I-LOC", "O", "O"]
    assert bio_to_spans(gold) == {("PER", 0, 2), ("LOC", 6, 8)}
    assert bio_to_spans(["B-PER", "B-PER", "I-PER"]) == {("PER", 0, 1), ("PER", 1, 3)}   # two adjacent entities
    assert bio_to_spans(["O", "I-LOC"]) == {("LOC", 1, 2)}                               # ill-formed start

    all_o = ["O"] * len(gold)
    token_accuracy = sum(g == p for g, p in zip(gold, all_o)) / len(gold)
    assert token_accuracy == 0.6 and span_prf([gold], [all_o])[2] == 0.0       # 60% accurate, finds nothing

    # One boundary error: PER is cut short. 9 of 10 tokens are right, but only 1 of 2 spans.
    clipped = ["B-PER", "O", "O", "O", "O", "O", "B-LOC", "I-LOC", "O", "O"]
    assert sum(g == p for g, p in zip(gold, clipped)) / len(gold) == 0.9
    assert span_prf([gold], [clipped]) == (0.5, 0.5, 0.5)
    assert span_prf([gold], [gold]) == (1.0, 1.0, 1.0)
```

Decoding is $O(n)$ per sentence. Compute span F1 at the **word** level after mapping subwords back, or your numbers will not be comparable to anyone else's.

**Gotcha 3: nothing stops invalid sequences.** Each position is predicted on its own, so the model can output `O` followed by `I-PER`. The section on CRFs below is about exactly this.

### Extractive question answering

**Task.** Given a question and a passage that contains the answer, return the answer as a **span of the passage**. The model does not write anything. It points.

**Input.** `[CLS] question [SEP] passage [SEP]`, with the question as segment A and the passage as segment B.

**Head.** Two vectors, $\mathbf{s}$ and $\mathbf{e} \in \mathbb{R}^{H}$, are the only new parameters. Each token $i$ gets a start score $\mathbf{s} \cdot \mathbf{h}_i$ and an end score $\mathbf{e} \cdot \mathbf{h}_i$. A softmax over positions turns the start scores into a distribution over "where does the answer begin", and likewise for the end.

**Loss.** Cross-entropy for the true start position plus cross-entropy for the true end position.

**Choosing the span.** Taking the best start and the best end independently can give an end before the start, or a span of 200 tokens. The score of a span from $i$ to $j$ is $\text{start}_i + \text{end}_j$, and the prediction is the best **valid** span: $i \le j$, both inside the passage (not in the question), and length at most some cap $L$.

```python
def best_span(start_logits, end_logits, context_start, context_end, max_answer_len):
    """Highest-scoring span (i, j), inclusive, inside [context_start, context_end) with j - i < max_answer_len."""
    best_score, best_pair = -np.inf, None
    for i in range(context_start, context_end):
        for j in range(i, min(i + max_answer_len, context_end)):
            score = start_logits[i] + end_logits[j]
            if score > best_score:
                best_score, best_pair = score, (i, j)
    return best_pair, best_score


def brute_force_span(start_logits, end_logits, context_start, context_end, max_answer_len):
    n = len(start_logits)
    valid = [(start_logits[i] + end_logits[j], (i, j)) for i in range(n) for j in range(n)
             if context_start <= i <= j < context_end and j - i < max_answer_len]
    score, pair = max(valid)
    return pair, score


def test_best_span():
    #                    [CLS]  q    q   [SEP]  p0   p1   p2   p3   p4  [SEP]
    start = np.array([0.1, 0.0, 0.2, 0.0, 0.5, 0.3, 4.0, 0.2, 1.0, 0.0])
    end = np.array([0.1, 0.0, 0.1, 0.0, 5.0, 0.2, 1.5, 3.0, 0.4, 0.0])
    assert int(np.argmax(start)) == 6 and int(np.argmax(end)) == 4        # independent argmax: end before start
    span, score = best_span(start, end, context_start=4, context_end=9, max_answer_len=3)
    assert span == (6, 7) and np.isclose(score, 7.0)

    rng = np.random.default_rng(2)
    for _ in range(50):
        s, e = rng.normal(size=30), rng.normal(size=30)
        fast = best_span(s, e, 8, 29, 6)
        slow = brute_force_span(s, e, 8, 29, 6)
        assert fast[0] == slow[0] and np.isclose(fast[1], slow[1])
```

The search costs $O(nL)$ time and $O(1)$ extra space for a passage of $n$ tokens. Implementations often shortcut it by considering only the top 20 or so starts and ends.

**Long documents: sliding windows.** The passage often exceeds the model's maximum length. Split it into overlapping **windows**, each paired with the full question, and run the model on every window. The overlap exists so that an answer cut by one window boundary is whole in a neighboring window.

```python
def sliding_windows(n_tokens, window, step):
    """Start/end offsets (end exclusive) of windows of `window` tokens taken every `step` tokens."""
    assert 0 < step <= window
    spans, start = [], 0
    while True:
        spans.append((start, min(start + window, n_tokens)))
        if start + window >= n_tokens:
            return spans
        start += step


def test_sliding_windows():
    assert sliding_windows(10, 4, 2) == [(0, 4), (2, 6), (4, 8), (6, 10)]
    assert sliding_windows(3, 4, 2) == [(0, 3)]
    for n_tokens in range(1, 40):
        windows = sliding_windows(n_tokens, window=8, step=5)
        assert windows[0][0] == 0 and windows[-1][1] == n_tokens          # full coverage
        # Any answer no longer than the overlap + 1 (window - step + 1 tokens) lies wholly inside some window.
        for length in range(1, 8 - 5 + 2):
            for a in range(0, n_tokens - length + 1):
                assert any(lo <= a and a + length <= hi for lo, hi in windows)
```

The guarantee in the test is the reason to choose the overlap from the longest answer you expect: with window $w$ and step $s$, every span of up to $w - s + 1$ tokens fits entirely in at least one window. Details that trip people up:

- **"Stride" means different things.** In some code it is the step between window starts; in other libraries it is the number of overlapping tokens. Check which before copying a number.
- **Training labels per window.** If the answer lies fully inside a window, label its start and end there. If not, that window's target is "no answer here", conventionally start and end both at `[CLS]` (position 0).
- **Combining windows at inference.** Take the best valid span from each window and keep the one with the highest score. Scores from different windows are raw logits from separate forward passes, so this comparison is a heuristic, but it works well in practice.
- **Mapping back to text.** The answer must be returned as characters of the original passage, so keep each token's character offsets.

**Unanswerable questions.** In SQuAD 2.0 some questions have no answer in the passage, and the model should say so. BERT's approach treats "no answer" as a span that starts and ends at `[CLS]`. Its score is $s_{\text{null}} = \text{start}_0 + \text{end}_0$. Predict an answer only if the best real span beats the null by a margin:

$$
\max_{i \le j}\; (\text{start}_i + \text{end}_j) \; > \; s_{\text{null}} + \tau
$$

The threshold $\tau$ is tuned on development data. Raising it makes the model abstain more often. With sliding windows, a question is answerable if *any* window contains the answer, so the document-level null score should be the smallest null score over the windows.

```python
def answer_or_abstain(start_logits, end_logits, context_start, context_end, max_answer_len, tau=0.0):
    """Return the best span, or None when the no-answer score (the [CLS] position) wins by the margin tau."""
    span, score = best_span(start_logits, end_logits, context_start, context_end, max_answer_len)
    null_score = start_logits[0] + end_logits[0]
    return span if score > null_score + tau else None


def test_answer_or_abstain():
    start = np.array([3.0, 0.0, 0.0, 0.5, 2.5, 0.1])
    end = np.array([3.0, 0.0, 0.0, 0.2, 0.3, 2.0])
    # Best real span is (4, 5) with score 4.5; the null score is 6.0.
    assert answer_or_abstain(start, end, 3, 6, 3) is None
    assert answer_or_abstain(start, end, 3, 6, 3, tau=-2.0) == (4, 5)     # a lower threshold answers more
```

Extractive QA is evaluated with exact match and a token-overlap F1 between predicted and gold answer strings. Its limits are built in: it cannot answer yes/no questions, combine two passages, or rephrase. Those need a generator, which is where [retrieval-augmented generation](../llms/evaluation-and-rag) took over.

### Sentence-pair tasks

**Tasks.** Decide a relation between two texts. In **natural language inference (NLI)**, given a premise and a hypothesis, classify the pair as entailment (the premise implies the hypothesis), contradiction, or neutral. In **paraphrase detection**, decide whether two sentences mean the same. In **semantic textual similarity (STS)**, output a graded similarity score.

**Head and loss.** Exactly sequence classification, on the packed pair `[CLS] A [SEP] B [SEP]`: a softmax over 3 classes for NLI, 2 for paraphrase, or one regression output with squared error for STS.

What makes this work is that both texts go through the encoder **together**. From the first layer, every token of the hypothesis can attend to every token of the premise, so the model can line up "a man" with "nobody" and notice the conflict. This joint setup is called a **cross-encoder**.

**Gotchas.**

- **Order matters.** Entailment is not symmetric ("a dog barked" entails "an animal made a sound", not the reverse). Segment embeddings tell the model which text is which. Keep the same order at training and test time.
- **Truncate the right segment.** When a pair is too long, cutting from the end removes the hypothesis entirely. Trim the longer segment.
- **Shortcuts.** Crowd-written datasets contain cues, such as negation words appearing mostly in contradiction hypotheses, and a model can score well using them. Check performance on data from another source before trusting a number.
- **Cost for search.** Comparing a query against a million candidates takes a million forward passes. That is the motivation for the sentence embeddings section below.

## CRFs for sequence labeling

Where CRFs sit among directed and undirected models is covered in [Probabilistic graphical models](../ml/graphical-models#undirected-models).

### The problem with independent decisions

A token-classification head makes each tag decision separately. The encoder has seen the whole sentence, so the *scores* are informed by context, but the *choices* are not coordinated. Nothing ties the tag picked at position 4 to the tag picked at position 5.

For BIO tags that produces structurally invalid output. `I-PER` means "continuing a person", so it can only follow `B-PER` or `I-PER`. A sequence such as `O I-PER` or `B-LOC I-PER` does not decode to any set of entities. Per-token softmax will produce these whenever, say, the model is fairly sure a word is inside a name but unsure whether the name started one word earlier.

More generally, the per-token head scores a sequence as a sum of independent terms, so it cannot express "these two tags go well together" or "this pair is impossible". A **conditional random field (CRF)** adds exactly that.

### The linear-chain CRF score

A linear-chain CRF assigns one score to a whole tag sequence $y = (y_1, \dots, y_n)$ for an input $x$. The score has two kinds of terms:

- **Emission scores** $E_i(t)$: how much position $i$ likes tag $t$. In a neural tagger these are the logits from the linear head, so they already depend on the whole sentence.
- **Transition scores** $A(s, t)$: how compatible tag $s$ is with tag $t$ coming right after it. This is a $T \times T$ matrix of learned parameters, shared across positions. A start vector $\pi(t)$ scores which tag begins the sentence.

$$
\operatorname{score}(x, y) = \pi(y_1) + \sum_{i=1}^{n} E_i(y_i) + \sum_{i=2}^{n} A(y_{i-1}, y_i)
$$

Scores are any real numbers, not probabilities. The probability of a sequence is its exponentiated score divided by the same quantity summed over **every** possible tag sequence:

$$
P(y \mid x) = \frac{\exp(\operatorname{score}(x, y))}{Z(x)}, \qquad Z(x) = \sum_{y'} \exp(\operatorname{score}(x, y'))
$$

$Z(x)$ is the **partition function**. This is a softmax, as in ordinary classification, except that the "classes" are all $T^n$ tag sequences. The model is normalized once for the whole sequence (**global normalization**), where the per-token head normalizes at each position.

**Relation to HMMs.** The [hidden Markov model](./pre-transformer-nlp#hidden-markov-models) from the previous chapter has the same shape. Take its log: $\log P(\text{words}, \text{tags}) = \sum_i \log P(t_i \mid t_{i-1}) + \sum_i \log P(w_i \mid t_i)$. That is a CRF score with transitions $A(s, t) = \log P(t \mid s)$ and emissions $E_i(t) = \log P(w_i \mid t)$. A CRF relaxes two things. The scores no longer have to be log probabilities, and the emission at position $i$ may depend on the entire input instead of only on word $i$. In exchange it models only $P(\text{tags} \mid \text{words})$ and cannot generate sentences. HMM is to CRF as [Naive Bayes is to logistic regression](./pre-transformer-nlp#logistic-regression-for-text).

### The partition function by the forward algorithm

$Z$ is a sum over $T^n$ sequences, which is hopeless to enumerate: 9 tags and 30 words give about $4 \times 10^{28}$ terms. The chain structure saves it, in the same way it saved the [HMM forward algorithm](./pre-transformer-nlp#the-forward-algorithm).

Define $\alpha_i(t)$ as the log of the total exponentiated score of all partial sequences that end with tag $t$ at position $i$. Every such sequence is a sequence ending in some tag $s$ at position $i - 1$, extended by one transition and one emission. Grouping by $s$:

$$
\alpha_1(t) = \pi(t) + E_1(t), \qquad
\alpha_i(t) = E_i(t) + \log \sum_{s} \exp\big(\alpha_{i-1}(s) + A(s, t)\big), \qquad
\log Z = \log \sum_t \exp(\alpha_n(t))
$$

The operation $\log \sum \exp$ appears because we stay in log space throughout. Exponentiated scores of long sequences overflow floating point quickly, so the sum is never formed directly. The stable way to compute $\log \sum_k \exp(a_k)$ is to subtract the maximum first: $m + \log \sum_k \exp(a_k - m)$ with $m = \max_k a_k$.

Cost: each of $n$ positions does a $T \times T$ computation, so $O(nT^2)$ time and $O(T)$ space.

The CTC loss for speech recognition uses the same recursion over a different lattice; see [Speech and audio models](./speech-and-audio#ctc).

### Viterbi decoding

Prediction asks for the single best sequence, $\arg\max_y \operatorname{score}(x, y)$. $Z$ is the same for every $y$, so it can be ignored. The recurrence is the forward recurrence with the sum replaced by a max, which is [Viterbi](./pre-transformer-nlp#decoding-with-viterbi):

$$
v_1(t) = \pi(t) + E_1(t), \qquad v_i(t) = E_i(t) + \max_{s}\big(v_{i-1}(s) + A(s, t)\big)
$$

Store the maximizing $s$ as a backpointer, pick the best final tag and walk back. Cost is $O(nT^2)$ time and $O(nT)$ space for the backpointers.

<figure>
<svg viewBox="0 0 360 250" width="360" role="img" aria-label="CRF lattice for the words Ada, Lovelace, spoke, with one column per word and three rows for the tags O, B-PER and I-PER. Each node shows its emission score. Faint lines are allowed transitions. Dashed lines from O to I-PER are forbidden transitions. A bold path runs B-PER, I-PER, O.">
  <g fill="none" stroke="currentColor">
    <path stroke-width="1" stroke-opacity="0.35" d="M155 70 L210 70 M155 70 L210 125 M155 125 L210 70 M155 125 L210 125 M155 180 L210 70 M155 180 L210 125 M155 180 L210 180 M240 70 L295 70 M240 70 L295 125 M240 125 L295 70 M240 125 L295 125 M240 125 L295 180 M240 180 L295 125 M240 180 L295 180"/>
    <path stroke-width="1.2" stroke-opacity="0.6" stroke-dasharray="3 4" d="M155 70 L210 180 M240 70 L295 180"/>
    <path stroke-width="3" d="M155 125 L210 180 M240 180 L295 70"/>
    <g stroke-width="1.5">
      <circle cx="140" cy="70" r="15"/><circle cx="140" cy="125" r="15"/><circle cx="140" cy="180" r="15"/>
      <circle cx="225" cy="70" r="15"/><circle cx="225" cy="125" r="15"/><circle cx="225" cy="180" r="15"/>
      <circle cx="310" cy="70" r="15"/><circle cx="310" cy="125" r="15"/><circle cx="310" cy="180" r="15"/>
    </g>
  </g>
  <g fill="currentColor" fill-opacity="0.2">
    <circle cx="140" cy="125" r="15"/><circle cx="225" cy="180" r="15"/><circle cx="310" cy="70" r="15"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="140" y="36">Ada</text><text x="225" y="36">Lovelace</text><text x="310" y="36">spoke</text>
    <text x="14" y="75" text-anchor="start">O</text><text x="14" y="130" text-anchor="start">B-PER</text><text x="14" y="185" text-anchor="start">I-PER</text>
    <g font-size="12">
      <text x="140" y="74">0.5</text><text x="140" y="129">2.0</text><text x="140" y="184">1.5</text>
      <text x="225" y="74">1.0</text><text x="225" y="129">1.2</text><text x="225" y="184">2.0</text>
      <text x="310" y="74">2.5</text><text x="310" y="129">0.1</text><text x="310" y="184">0.3</text>
      <text x="180" y="222">numbers: emission scores</text>
      <text x="180" y="240">dashed: forbidden (I-PER after O)</text>
    </g>
  </g>
</svg>
<figcaption>A CRF lattice. A tag sequence is a left-to-right path; its score is the sum of the emission scores in the nodes it visits and the transition scores on the edges it uses. Viterbi finds the best path (bold: B-PER, I-PER, O). The forward algorithm sums over all paths. Forbidden transitions carry a very negative score, so no good path uses them.</figcaption>
</figure>

### Training: the negative log-likelihood

Training maximizes the probability of the gold tag sequence $y^\ast$. The loss for one sentence is

$$
\mathcal{L} = -\log P(y^\ast \mid x) = \log Z(x) - \operatorname{score}(x, y^\ast)
$$

Read it as: push the gold path's score up, and push the (log) total score of all paths down. The loss is zero only when the gold path holds all the probability mass. Both terms are differentiable, since $\log Z$ is built from sums, exponentials and logs, so the gradient flows through the forward recursion into the transition matrix and, through the emissions, into the encoder. The gradient has a clean form: the derivative of $\log Z$ with respect to $E_i(t)$ is the model's **marginal probability** that position $i$ has tag $t$, so

$$
\frac{\partial \mathcal{L}}{\partial E_i(t)} = P(y_i = t \mid x) - [\,y^\ast_i = t\,]
$$

the same "predicted minus observed" form as softmax cross-entropy.

### The whole thing in numpy

```python
import itertools

CRF_TAGS = ["O", "B-PER", "I-PER"]
NEG = -1e4            # "forbidden": finite, so log-sum-exp stays well defined, but no path survives it


def log_sum_exp(values, axis=None):
    """Stable log(sum(exp(values))) along an axis."""
    peak = np.max(values, axis=axis, keepdims=True)
    total = peak + np.log(np.sum(np.exp(values - peak), axis=axis, keepdims=True))
    return total.item() if axis is None else np.squeeze(total, axis=axis)


def crf_score(emissions, transitions, start, path):
    """Score of one tag path. emissions[i, t], transitions[s, t], start[t]; path is a list of tag indices."""
    score = start[path[0]] + emissions[0, path[0]]
    for i in range(1, len(path)):
        score += transitions[path[i - 1], path[i]] + emissions[i, path[i]]
    return score


def crf_log_partition(emissions, transitions, start):
    """log Z by the forward algorithm, in log space. O(n T^2) time."""
    alpha = start + emissions[0]
    for i in range(1, len(emissions)):
        # alpha[s] + transitions[s, t], combined over s for each t.
        alpha = emissions[i] + log_sum_exp(alpha[:, None] + transitions, axis=0)
    return log_sum_exp(alpha)


def crf_viterbi(emissions, transitions, start):
    """Highest-scoring tag path and its score. O(n T^2) time."""
    best = start + emissions[0]
    backpointers = []
    for i in range(1, len(emissions)):
        candidates = best[:, None] + transitions              # candidates[s, t]
        backpointers.append(np.argmax(candidates, axis=0))
        best = emissions[i] + np.max(candidates, axis=0)
    path = [int(np.argmax(best))]
    for pointers in reversed(backpointers):
        path.append(int(pointers[path[-1]]))
    return path[::-1], float(np.max(best))


def crf_nll(emissions, transitions, start, gold_path):
    return crf_log_partition(emissions, transitions, start) - crf_score(emissions, transitions, start, gold_path)


def all_paths(n_positions, n_tags):
    return itertools.product(range(n_tags), repeat=n_positions)


def test_forward_and_viterbi_match_brute_force():
    rng = np.random.default_rng(3)
    for _ in range(20):
        n_positions, n_tags = 5, 4
        emissions = rng.normal(size=(n_positions, n_tags))
        transitions = rng.normal(size=(n_tags, n_tags))
        start = rng.normal(size=n_tags)
        scores = {p: crf_score(emissions, transitions, start, p) for p in all_paths(n_positions, n_tags)}

        log_z = crf_log_partition(emissions, transitions, start)
        assert np.isclose(log_z, np.log(sum(np.exp(s) for s in scores.values())))    # sum over all 4^5 paths

        path, best_score = crf_viterbi(emissions, transitions, start)
        brute_path = max(scores, key=scores.get)
        assert tuple(path) == brute_path and np.isclose(best_score, scores[brute_path])

        # The probabilities of all paths sum to 1, and the loss of any path is its negative log probability.
        assert np.isclose(sum(np.exp(s - log_z) for s in scores.values()), 1.0)
        assert crf_nll(emissions, transitions, start, list(brute_path)) > 0
```

Now the constraint. BIO validity is a statement about adjacent pairs of tags, which is what the transition matrix is for. Set the score of every illegal pair to a large negative number:

```python
def bio_constraints(tags):
    """Transition and start scores that are 0 for legal BIO moves and NEG for illegal ones."""
    n = len(tags)
    transitions, start = np.zeros((n, n)), np.zeros(n)
    for t, tag in enumerate(tags):
        if tag.startswith("I-"):
            kind = tag[2:]
            start[t] = NEG                                    # a sentence cannot open inside an entity
            for s, previous in enumerate(tags):
                if previous not in ("B-" + kind, "I-" + kind):
                    transitions[s, t] = NEG                   # I-X must follow B-X or I-X
    return transitions, start


def is_valid_bio(tag_names):
    previous = "O"
    for tag in tag_names:
        if tag.startswith("I-") and previous not in ("B-" + tag[2:], "I-" + tag[2:]):
            return False
        previous = tag
    return True


def test_constraints_through_transitions():
    hard_transitions, hard_start = bio_constraints(CRF_TAGS)

    # "visited Curie": the model is unsure whether "Curie" begins or continues a name.
    emissions = np.array([[2.0, 0.2, 0.1],        # visited: O
                          [0.5, 1.0, 1.2]])       # Curie:   I-PER narrowly beats B-PER
    greedy = [CRF_TAGS[t] for t in emissions.argmax(axis=1)]
    assert greedy == ["O", "I-PER"] and not is_valid_bio(greedy)          # per-token argmax: invalid
    path, _ = crf_viterbi(emissions, hard_transitions, hard_start)
    assert [CRF_TAGS[t] for t in path] == ["O", "B-PER"]                  # best valid sequence

    # Over random emissions, greedy decoding is often invalid; constrained Viterbi never is,
    # and it always returns the best-scoring valid sequence.
    rng = np.random.default_rng(4)
    invalid_greedy = 0
    for _ in range(200):
        emissions = rng.normal(size=(6, 3))
        greedy = [CRF_TAGS[t] for t in emissions.argmax(axis=1)]
        invalid_greedy += not is_valid_bio(greedy)
        path, score = crf_viterbi(emissions, hard_transitions, hard_start)
        assert is_valid_bio([CRF_TAGS[t] for t in path])
        best_valid = max(emissions[range(6), list(p)].sum() for p in all_paths(6, 3)
                         if is_valid_bio([CRF_TAGS[t] for t in p]))
        assert np.isclose(score, best_valid)
    assert invalid_greedy > 100

    # With the constraint, invalid paths get essentially zero probability mass.
    log_z = crf_log_partition(emissions, hard_transitions, hard_start)
    valid_mass = sum(np.exp(crf_score(emissions, hard_transitions, hard_start, p) - log_z)
                     for p in all_paths(6, 3) if is_valid_bio([CRF_TAGS[t] for t in p]))
    assert np.isclose(valid_mass, 1.0)
```

The example in the figure combines learned and hard transitions, and checks the gradient claim numerically:

```python
def test_figure_example_and_gradient():
    emissions = np.array([[0.5, 2.0, 1.5],        # Ada
                          [1.0, 1.2, 2.0],        # Lovelace
                          [2.5, 0.1, 0.3]])       # spoke
    transitions, start = bio_constraints(CRF_TAGS)
    transitions[1, 2] = 1.0                       # learned: B-PER is often followed by I-PER
    transitions[0, 0] = 0.5                       # learned: O tends to follow O

    path, score = crf_viterbi(emissions, transitions, start)
    assert [CRF_TAGS[t] for t in path] == ["B-PER", "I-PER", "O"]
    assert np.isclose(score, 2.0 + 1.0 + 2.0 + 0.0 + 2.5)                  # emissions plus transitions = 7.5

    gold = [1, 2, 0]
    loss = crf_nll(emissions, transitions, start, gold)
    assert 0 < loss < 1.0                                                  # the gold path has most of the mass

    # d(log Z) / d(emissions[i, t]) equals the marginal probability P(y_i = t | x).
    log_z = crf_log_partition(emissions, transitions, start)
    marginals = np.zeros_like(emissions)
    for p in all_paths(3, 3):
        probability = np.exp(crf_score(emissions, transitions, start, p) - log_z)
        for i, t in enumerate(p):
            marginals[i, t] += probability
    assert np.allclose(marginals.sum(axis=1), 1.0)
    eps = 1e-6
    for i in range(3):
        for t in range(3):
            bumped = emissions.copy()
            bumped[i, t] += eps
            numeric = (crf_log_partition(bumped, transitions, start) - log_z) / eps
            assert abs(numeric - marginals[i, t]) < 1e-4
    assert marginals[0, 2] < 1e-6                                          # I-PER cannot start the sentence
```

### BiLSTM-CRF, BERT-CRF, and when a CRF still helps

The classic neural tagger is the **BiLSTM-CRF** (Lample et al., 2016, among others): word and character embeddings feed a bidirectional LSTM, a linear layer turns each hidden state into emission scores, and a CRF layer on top supplies transitions, the sequence-level loss and Viterbi decoding. Before pretrained encoders this was the standard NER architecture.

A **BERT-CRF** swaps the BiLSTM for a pretrained encoder and keeps the CRF. Whether the CRF still earns its place is less clear than it used to be. The BERT paper reported its NER results with a plain per-token softmax and no CRF. A deep bidirectional encoder already looks at the neighbors, so its emission scores carry much of what the transition matrix would add.

A CRF is still worth having when:

- **Outputs must be well formed.** If downstream code breaks on invalid tag sequences, hard constraints guarantee validity. You can get this cheaply without training a CRF at all: train with per-token softmax and run **constrained Viterbi** at inference with a 0 or forbidden transition matrix, as in the test above.
- **Labeled data is scarce.** With a few hundred sentences, an explicit prior over tag sequences helps more than when the encoder has plenty of data to learn it.
- **The tag set has rich structure.** BIOES with many entity types has many illegal transitions for a per-token head to stumble into.
- **The encoder is small or not contextual**, for instance a distilled model or a feature-based tagger on a device.

The costs: training and decoding become $O(nT^2)$ per sentence instead of $O(nT)$, which matters with hundreds of tags. The transition matrix starts random while the encoder is pretrained, so it usually needs a much larger learning rate than the encoder. And subword alignment needs care, because the CRF should run over one position per word, not over continuation pieces.

## Sentence embeddings

The contrastive objective itself is derived in [Representation learning and distillation](../deep-learning/representation-learning#contrastive-learning).

### Why raw BERT vectors are poor for similarity

A natural idea: run a sentence through BERT, take the `[CLS]` vector or the average of the token vectors, and compare sentences by cosine similarity. It works badly. Reimers and Gurevych (2019) measured it on semantic textual similarity benchmarks: averaged BERT vectors scored an average Spearman correlation of 54.81 and the `[CLS]` vector 29.19, both *below* the 61.32 of averaged GloVe vectors, a static method from 2014.

Two reasons.

**Nothing trained these vectors to be compared.** The pretraining loss only asks that token vectors be useful for predicting masked words through the output layer. It places no requirement on the angle between two sentence vectors. The `[CLS]` vector is especially arbitrary, as discussed above.

**Anisotropy.** A set of vectors is **isotropic** if they point in all directions about equally. Contextual embeddings from pretrained models are strongly **anisotropic**: they occupy a narrow cone, so that even unrelated words have high cosine similarity (Ethayarajh, 2019, found this in every layer of ELMo, BERT and GPT-2). When all vectors share a large common component, cosine similarity is dominated by it, and the small differences that carry meaning are compressed into a narrow range near 1.

The code shows mean pooling done correctly and the anisotropy effect on synthetic vectors.

```python
def mean_pool(token_vectors, attention_mask):
    """Average token vectors over real tokens only. token_vectors: (batch, n, d); attention_mask: (batch, n)."""
    mask = attention_mask[:, :, None].astype(float)
    return (token_vectors * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1.0)


def cosine_matrix(a, b):
    """Cosine similarity between every row of a and every row of b."""
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return a @ b.T


def test_mean_pool_ignores_padding():
    rng = np.random.default_rng(5)
    sentence = rng.normal(size=(3, 8))                               # 3 real tokens
    padded = np.zeros((1, 6, 8))
    padded[0, :3] = sentence
    padded[0, 3:] = rng.normal(size=(3, 8)) * 50                     # whatever the model emits on padding
    mask = np.array([[1, 1, 1, 0, 0, 0]])
    assert np.allclose(mean_pool(padded, mask)[0], sentence.mean(axis=0))
    assert not np.allclose(padded.mean(axis=1)[0], sentence.mean(axis=0))   # the naive mean is wrong


def test_anisotropy_inflates_cosine():
    rng = np.random.default_rng(6)
    meaning = rng.normal(size=(200, 64))                             # isotropic "content" vectors
    off_diagonal = ~np.eye(200, dtype=bool)
    assert abs(cosine_matrix(meaning, meaning)[off_diagonal].mean()) < 0.02      # unrelated: cosine near 0

    common = np.zeros(64)
    common[0] = 40.0                                                 # one large shared direction
    embedded = meaning + common
    sims = cosine_matrix(embedded, embedded)[off_diagonal]
    assert sims.mean() > 0.9 and sims.std() < 0.03                   # everything looks similar to everything

    centered = embedded - embedded.mean(axis=0)                      # removing the mean restores the spread
    assert abs(cosine_matrix(centered, centered)[off_diagonal].mean()) < 0.02
```

Subtracting the mean vector, as in the last lines, is a real post-processing trick, but the dependable fix is to train the model so that cosine similarity means something.

### Sentence-BERT: siamese fine-tuning

**Sentence-BERT** (SBERT; Reimers and Gurevych, 2019) fine-tunes the encoder for the job. The setup is a **siamese network**: the two sentences of a pair pass *separately* through the same encoder (same weights), each output is pooled into one vector, $\mathbf{u}$ and $\mathbf{v}$, and the loss is defined on the two vectors. Three losses were used, depending on the data:

- **Classification** on NLI pairs: feed the concatenation of $\mathbf{u}$, $\mathbf{v}$ and $\lvert \mathbf{u} - \mathbf{v} \rvert$ to a softmax over the three NLI labels.
- **Regression** on scored pairs: mean squared error between $\cos(\mathbf{u}, \mathbf{v})$ and the gold similarity.
- **Triplet**: for an anchor, a positive and a negative, require the anchor to be closer to the positive than to the negative by a margin.

After this, cosine similarity between pooled vectors tracks meaning. The payoff is speed. Finding the most similar pair among 10,000 sentences with a cross-encoder needs about 50 million forward passes, one per pair, which the paper puts at roughly 65 hours. With SBERT you encode the 10,000 sentences once and compare vectors, about 5 seconds.

### Contrastive training with in-batch negatives

The approach that now dominates trains with a contrastive loss: for each sentence, one **positive** (a text that should be close) and many **negatives** (texts that should be far), with the other examples in the batch serving as negatives for free. The loss is InfoNCE, a softmax over the candidates, and it is derived with code in [Retrieval and vector search](../llms/retrieval-and-vector-search#how-embedding-models-are-trained), so it is not repeated here.

The open question is where positives come from. **SimCSE** (Gao, Yao and Chen, 2021) gave two answers:

- **Unsupervised.** Pass the *same* sentence through the encoder twice. Dropout is random, so the two passes give slightly different vectors, and those two are the positive pair. Every other sentence in the batch is a negative. Dropout is the only data augmentation, and without it the representations collapse.
- **Supervised.** Use NLI data: a premise and its entailed hypothesis are a positive pair, and the contradiction hypothesis for the same premise is a **hard negative**, a sentence that is on topic and still wrong.

The contrastive loss directly attacks anisotropy. Pulling positives together is called **alignment**, and pushing every sentence away from the in-batch negatives spreads the vectors over the sphere, called **uniformity**. A space that is uniform is one where cosine similarity has room to express differences.

### Pooling choices

The encoder gives one vector per token, and the model needs one per text.

| Pooling | How | Notes |
|---|---|---|
| Mean | Average the token vectors, **using the attention mask** | The usual default for BERT-style embedders; SBERT found it the best of the three |
| `[CLS]` | Take the first vector | Fine *after* contrastive fine-tuning; meaningless before |
| Max | Elementwise maximum over tokens | Did clearly worse than mean for similarity in SBERT's ablation |
| Last token | Take the final token's vector | The natural choice for decoder-only embedders, since only the last position has seen everything |

Pooling is part of the model. Use the one the embedding model was trained with, and apply the attention mask, as `mean_pool` above does. Padding vectors are not zero, and averaging them in changes the embedding depending on what else was in the batch.

### Bi-encoder versus cross-encoder

SBERT-style models are **bi-encoders**: each text is encoded alone, and texts meet only as finished vectors. The sentence-pair recipe earlier is a **cross-encoder**: both texts in one input, attending to each other at every layer.

| | Bi-encoder | Cross-encoder |
|---|---|---|
| Output | A vector per text | A score per pair |
| Precompute? | Yes, embed the collection once | No |
| Comparing 1 query to $N$ texts | 1 forward pass plus $N$ dot products | $N$ forward passes |
| Accuracy on a pair | Lower: each text is compressed without knowing the other | Higher |

So they are used together: a bi-encoder retrieves a short list from millions, and a cross-encoder reranks it. That funnel, and the indexes that make the first stage fast, are covered under [Rerankers](../llms/retrieval-and-vector-search#rerankers) in the retrieval chapter.

### Evaluating embeddings

- **STS.** Human annotators score sentence pairs for similarity. The metric is the **Spearman rank correlation** between the model's cosine similarities and the human scores. Rank correlation is used because only the ordering of pairs matters, not the scale of the cosine values.
- **MTEB**, the Massive Text Embedding Benchmark (Muennighoff et al., 2022), was built because STS alone says little about retrieval or clustering. Its original release spans 8 task types, 58 datasets and 112 languages, and its headline finding was that no single model was best across all task types.

Treat a leaderboard as a shortlist. Models may have trained on data resembling the benchmark, and your documents are not the benchmark's documents, so measure on a sample of your own queries with the retrieval metrics in [Retrieval and vector search](../llms/retrieval-and-vector-search#measuring-retrieval).

One training trick is now common enough to recognize. **Matryoshka representation learning** (Kusupati et al., 2022) applies the loss to several prefixes of the embedding at once (for example the first 64, 256 and 1,024 dimensions), so that the leading dimensions form a usable smaller embedding. You can then truncate vectors, renormalize, and trade accuracy for storage without retraining.

## Multilinguality

### One model, many languages

A multilingual encoder is pretrained with the ordinary masked-language-modeling objective on text from many languages mixed together, using a **single shared subword vocabulary**. No translations and no language labels are involved.

- **mBERT** (multilingual BERT) was trained on Wikipedia text in 104 languages.
- **XLM-R** (Conneau et al., 2019) applied the RoBERTa recipe to more than two terabytes of filtered web text in 100 languages, and improved substantially on mBERT, most of all for lower-resource languages.

### Zero-shot cross-lingual transfer

The surprising property: fine-tune such a model on labeled data in **one** language, typically English, and it performs the task in other languages it has never seen labels for. This is **zero-shot cross-lingual transfer**. Pires et al. (2019) documented it for mBERT, including between languages written in different scripts.

Why should it work at all, when nothing in training said that "dog" and "perro" are related?

- **Shared pieces act as anchors.** Numbers, punctuation, names, URLs and loanwords are the same tokens in many languages, and related languages share many subwords. These tie the languages' representations to common points.
- **Shared parameters force shared structure.** One set of weights must model every language, and it has limited capacity. Languages have much in common (words group into phrases, something plays the role of subject), so the cheapest solution reuses the same internal machinery, and representations of different languages end up aligned.

Experiments suggest the second reason matters more. K et al. (2020) found that subword overlap between languages played a negligible role in transfer while network depth was important, and Wu et al. (2020) obtained transfer between languages with no shared vocabulary at all, as long as the upper layers of the encoder were shared.

### What hurts transfer

- **Typological distance.** Transfer is best between languages with similar structure, such as shared word order. English to Spanish transfers better than English to Japanese.
- **Script.** Transfer across scripts works, but a different script removes the shared subword anchors.
- **Low-resource languages.** A language with little pretraining text gets poor representations no matter how good the English fine-tuning data is. Wikipedia sizes differ by orders of magnitude between languages.
- **Tokenization quality.** A shared vocabulary is dominated by high-resource languages. Words in an under-represented language get shattered into many short pieces that carry little meaning. Rust et al. (2021) found that a well-fitted tokenizer matters about as much as the amount of pretraining data, and that languages well represented in the multilingual vocabulary lose little relative to a dedicated monolingual model.
- **Task type.** In the XTREME results, the gap between English and transferred performance was largest for syntactic tasks and sentence retrieval.

### Translate-train and translate-test

Machine translation offers two alternatives to zero-shot transfer when you have English labels and need another language.

| Approach | What you do | Weak point |
|---|---|---|
| Zero-shot | Fine-tune a multilingual model on English, apply directly to the target language | The transfer gap |
| Translate-train | Machine-translate the training set into the target language, fine-tune on that | Token-level labels (NER spans, QA answers) must be projected onto the translation |
| Translate-test | Translate each test input into English, apply an English model | Translation cost and errors on every request |

Neither is uniformly better. In the original XNLI paper, translating the test data was the strongest baseline. Multilingual encoders then made zero-shot the default. Artetxe et al. (2023) showed that translate-test, given a stronger translation system and training that accounts for translated inputs, is more competitive than had been assumed, and that the best choice depends on the task. In practice, if you can afford even a few hundred labeled examples in the target language, adding them to the English data usually beats all three.

### Evaluation suites

- **XNLI** (Conneau et al., 2018) extends the development and test sets of an English NLI dataset to 15 languages, including lower-resource ones such as Swahili and Urdu. The training set stays English, so it measures exactly the transfer setting.
- **XTREME** (Hu et al., 2020) bundles 9 tasks over 40 languages, covering classification, structured prediction (POS and NER), question answering and retrieval.

Read results per language. An average over 40 languages can hide a model that is excellent on ten European languages and near chance on others.

### Language-specific or multilingual?

A monolingual model has the whole vocabulary and all its capacity for one language, and for a language with plenty of text it is usually the stronger choice for that language alone. A multilingual model wins when you serve many languages with one deployment, when the language has too little text to pretrain on its own, or when your labels are in a different language from your users. For a given language, check both on your task before deciding.

## Encoders versus large language models

A large LLM can do every task in this chapter from a prompt, with no training. So when is a fine-tuned encoder still the right tool?

**Where encoders still win.**

- **Cost and throughput.** A base-size encoder has on the order of a hundred million parameters and answers in **one forward pass**. An LLM is tens to thousands of times larger and runs one pass per generated token. Classifying every message in a stream of millions per day is routine for an encoder and expensive for an LLM.
- **Latency.** One small forward pass takes milliseconds on a GPU and is feasible on a CPU. That is what a search ranking stage or an inline content filter needs.
- **Scores you can threshold.** A classification head outputs a probability over a fixed label set. You can [move the threshold](../ml/evaluation-metrics#thresholds-one-model-many-classifiers) to trade precision for recall, calibrate it on held-out data, and send low-confidence cases to a human. A generated label has none of that unless you go out of your way to extract token probabilities.
- **Constrained output.** The head can only emit one of $K$ labels or a span of the input. There is nothing to parse and no way to produce an off-list answer.
- **Retrieval.** Embedding a billion documents and searching them needs a small bi-encoder. Rerankers are cross-encoders. This part of every retrieval-augmented system is encoder territory.
- **Plenty of labels.** With thousands of labeled examples for a narrow task, a fine-tuned encoder typically matches or beats a prompted general model on that task.

**Where LLMs replaced them.**

- **Anything generative**: summarization, translation, free-form answers, rewriting. Extractive QA has largely given way to retrieval plus generation.
- **Few or no labels.** A prompt with a handful of examples works on day one; see [Prompting and test-time compute](../llms/prompting-and-test-time-compute).
- **Tasks that change.** Adding a category to a prompt takes a minute. Adding it to a classifier means relabeling and retraining.
- **Tasks that need knowledge or multi-step reasoning**, or long and heterogeneous inputs.

**Using both: the LLM as annotator.** The common production pattern combines them. Use the large model to label a few thousand to a few hundred thousand unlabeled examples, then fine-tune a small encoder on those labels and deploy the encoder. This is knowledge distillation through data: the LLM is the teacher, and it runs once, offline. Kang et al. (2023) compared spending a fixed budget on human annotation against spending it on distilling a large model into a small one, and found distillation the more cost-efficient choice in almost all of their settings. The rules that keep this honest:

- Keep a **human-labeled test set**. If the test labels come from the LLM, you are measuring agreement with the LLM, including its mistakes.
- Audit a sample of the LLM's labels before training, and fix the prompt where it is systematically wrong.
- The student inherits the teacher's biases and cannot exceed it on the cases where the teacher is consistently wrong.

## Common traps

- **Thinking BERT can generate text.** It has no left-to-right factorization. It fills blanks and produces vectors.
- **Explaining 80/10/10 as "regularization".** Its purpose is the mismatch: `[MASK]` never appears after pretraining, so the model must also learn to represent, and doubt, real tokens.
- **Using the pretrained `[CLS]` vector as a sentence embedding.** Without fine-tuning it is close to arbitrary. Use a model trained for embeddings.
- **Mean pooling without the attention mask.** Padding positions have non-zero vectors, so the embedding changes with batch composition.
- **Fine-tuning with a from-scratch learning rate.** $10^{-3}$ wipes out the pretrained weights. Start near $2 \times 10^{-5}$ with warmup.
- **Trusting one seed on a small dataset.** Run several and report the spread.
- **Reporting token accuracy for NER.** Report span-level precision, recall and F1 at the word level.
- **Forgetting to realign labels after subword tokenization.** Every label after the first split word shifts.
- **Taking independent argmax for the QA start and end.** The end can land before the start. Search valid spans.
- **Confusing step and overlap in sliding windows**, or choosing an overlap shorter than the answers you expect.
- **Saying a CRF makes the per-token predictions more accurate.** It models the *sequence*. Its guaranteed benefit is consistency between adjacent tags, and the accuracy gain on top of a strong encoder is often small.
- **Computing the partition function with raw exponentials.** It overflows. Stay in log space.
- **Using a cross-encoder for first-stage search**, or expecting a bi-encoder to match a cross-encoder on a single hard pair.
- **Evaluating a multilingual model only by its average.** Look at each language.
- **Evaluating a distilled classifier on LLM-generated test labels.**

## Explain it simply

Older language systems were built like custom machines: a different design for every job, each starting from little more than a dictionary of word meanings. Then people found it was better to first give one model a very general education and afterwards teach it the specific job in an afternoon.

BERT's education is a giant fill-in-the-blank exercise. Take billions of sentences, cover up some words, and have the model guess them using the words on both sides. To guess well it has to pick up grammar, word meanings, and a fair amount about the world. After that, each job needs only a small attachment. To sort reviews into good and bad, read one summary slot. To find names, put a label on every word. To answer a question from a passage, point to where the answer starts and where it ends.

When labeling every word, the labels have to agree with each other: "middle of a name" cannot come right after "not a name". A CRF is a small rulebook of which labels may follow which, and instead of choosing each label alone it finds the best whole row of labels. And when you want to compare the meaning of sentences quickly, you train the model to turn each sentence into a point on a map so that similar sentences land close together; then comparing is just measuring distance.

**Analogy.** A pretrained encoder is a new hire with a strong general education. Fine-tuning is the one-week onboarding for a specific desk, far cheaper than raising a specialist from childhood for each desk. The masked-word game is how the education was done: years of cloze tests. A CRF is the copy editor who does not second-guess each word but refuses to let through a sentence whose parts contradict each other. A sentence embedding is a library shelf mark: once every book has one, finding related books means walking to the same shelf, not rereading every pair of books side by side (which is what a cross-encoder does, and why it is kept for the final shortlist). And a large LLM is the senior consultant: able to handle any request, but you do not pay the consultant to stamp ten million forms when a trained clerk does it faster and you can check the clerk's work.

## Practice questions

1. A batch has 1,000 ordinary tokens. Under BERT's masking recipe, about how many become `[MASK]`, how many become a random token, how many are chosen but left unchanged, and how many positions contribute to the loss? Why are the last two cases there?
2. How does ELECTRA's replaced-token detection differ from masked language modeling, and why is it more efficient per training step?
3. You fine-tune BERT-large on 2,500 examples and get 91% accuracy with one seed and 53% (the majority-class rate) with another. What is going on, and what do you change?
4. The words `["Marie", "Curie", "visited", "Reykjavik"]` have labels `B-PER I-PER O B-LOC`, and the tokenizer splits `Reykjavik` into `Rey`, `##kja`, `##vik`. Write the token sequence BERT sees and the label at each position under first-subword alignment.
5. Gold tags are `B-ORG I-ORG I-ORG O B-PER` and the prediction is `B-ORG I-ORG O O B-PER`. Compute token accuracy and span-level precision, recall and F1.
6. In extractive QA, why is taking the argmax of the start logits and the argmax of the end logits not enough? Describe the correct procedure and how unanswerable questions are handled.
7. A passage has 1,000 tokens, each window holds 300 passage tokens, and you want any answer of up to 51 tokens to fall entirely inside some window. What is the largest step between window starts, and how many windows result?
8. Write the score a linear-chain CRF gives a tag sequence and its negative log-likelihood. Which algorithm computes each of the two terms that involve all sequences, and what is the cost?
9. How do you make a CRF (or a plain softmax tagger at inference) never output `I-PER` after `O`? Why does a strong pretrained encoder reduce, but not remove, the benefit of a CRF?
10. Why do raw BERT embeddings do poorly on semantic similarity, and how does contrastive training fix it? When would you still use a cross-encoder?
11. A multilingual encoder fine-tuned only on English NLI data scores well on Spanish and poorly on a low-resource language with a different script. Give three reasons for the gap and two ways to narrow it.
12. You must classify 20 million support messages a day into 40 categories and have no labeled data. Describe a design that uses both an LLM and an encoder, and how you would evaluate it.

::: details Answers
1. 15% are chosen: 150 positions contribute to the loss. Of those, 80% (120) become `[MASK]`, 10% (15) become a random token and 10% (15) stay unchanged. `[MASK]` never appears after pretraining, so if it were the only case the model could neglect its representations of real tokens. Unchanged tokens make it predict at positions that look normal; random tokens stop it from simply copying the input, so it must check every token against context.
2. A small generator fills masked positions with plausible tokens, and the main model classifies every token of the result as original or replaced. The loss is defined at all positions, not only the 15% that were masked, so each example gives more signal, and the model never sees `[MASK]`, so there is no pretraining versus fine-tuning mismatch. The generator is discarded afterward.
3. Fine-tuning instability on small data: the failed run did not optimize (vanishing gradients early on) and collapsed to the majority class. Use a small learning rate (about $2 \times 10^{-5}$) with warmup over the first 10% of steps, Adam with bias correction, train for more epochs, optionally use layer-wise learning-rate decay, and run several seeds, reporting the spread.
4. Tokens: `[CLS] Marie Curie visited Rey ##kja ##vik [SEP]`. Labels: ignore, `B-PER`, `I-PER`, `O`, `B-LOC`, ignore, ignore, ignore. Four positions carry a label, one per word.
5. Token accuracy is 4/5 = 0.8 (only the third token is wrong). Gold spans: ORG at 0 to 3 and PER at 4 to 5. Predicted spans: ORG at 0 to 2 and PER at 4 to 5. Only PER matches exactly, so precision = 1/2, recall = 1/2 and F1 = 0.5.
6. The two argmaxes are chosen independently, so the end can precede the start, the span can be absurdly long, or it can lie in the question. Score every valid span ($i \le j$, inside the passage, length at most $L$) as $\text{start}_i + \text{end}_j$ and take the best, at $O(nL)$ cost. For unanswerable questions compute the null score $\text{start}_0 + \text{end}_0$ at `[CLS]` and answer only if the best span exceeds it by a threshold $\tau$ tuned on development data.
7. A span of up to $w - s + 1$ tokens is guaranteed to fit, so $300 - s + 1 \ge 51$ gives a step of at most 250 (an overlap of 50). Window starts are 0, 250, 500 and 750; the window starting at 750 ends at 1,050, past the end, so there are 4 windows.
8. $\operatorname{score}(x, y) = \pi(y_1) + \sum_i E_i(y_i) + \sum_{i \ge 2} A(y_{i-1}, y_i)$ and $\mathcal{L} = \log Z(x) - \operatorname{score}(x, y^\ast)$, where $Z$ sums $\exp(\operatorname{score})$ over all $T^n$ sequences. $\log Z$ is computed by the forward algorithm in log space, and the best sequence at prediction time by Viterbi (the same recurrence with max in place of log-sum-exp). Both cost $O(nT^2)$ time.
9. Set the transition score from `O` (and from every tag other than `B-PER` and `I-PER`) to `I-PER` to a very large negative number, and likewise the start score of `I-PER`, then decode with Viterbi. No path using a forbidden transition can be the best. A deep bidirectional encoder already conditions each emission on the neighbors, so it learns most tag regularities by itself. But its decisions are still made independently, so occasional invalid sequences remain, and with little data or a large structured tag set the explicit transition model still helps.
10. Pretraining never required sentence vectors to be comparable by cosine, the `[CLS]` vector is barely trained, and the vectors are anisotropic: they share a large common direction, so all cosines are high and differences are squeezed. Contrastive training pulls positive pairs together and pushes in-batch negatives apart, which aligns related texts and spreads the vectors more uniformly. A cross-encoder is still the right tool when accuracy on each pair matters and there are few pairs, for example reranking the top 100 retrieved candidates.
11. Reasons: the language is typologically far from English; it shares few subword anchors because of the script; it had little pretraining text, so its representations are weak; and the shared vocabulary fragments its words into many uninformative pieces. Remedies: add even a small labeled set in the target language; machine-translate the training data (translate-train) or the inputs (translate-test); use a model with better coverage of that language, or a dedicated monolingual model.
12. Sample some tens of thousands of messages and label them with an LLM using a carefully written prompt that defines the 40 categories. Have people label a separate random sample of a few thousand as the test set, and audit the LLM's labels against it to fix the prompt. Fine-tune a small encoder with a 40-way classification head on the LLM labels and deploy it, since one forward pass per message is cheap at that volume. Evaluate on the human-labeled set with per-class precision, recall and F1, use the classifier's confidence to route uncertain messages to the LLM or a person, and periodically relabel fresh samples to catch drift.
:::

## Further reading

- Devlin, Chang, Lee and Toutanova, [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805) (2018). Sections on the input representation, the masking rule, and the fine-tuning setups for classification, NER and SQuAD.
- Peters et al., [Deep contextualized word representations](https://arxiv.org/abs/1802.05365) (2018). ELMo.
- Liu et al., [RoBERTa: A Robustly Optimized BERT Pretraining Approach](https://ar5iv.labs.arxiv.org/html/1907.11692) (2019); Lan et al., [ALBERT](https://www.arxiv.org/pdf/1909.11942v3) (2019); Sanh et al., [DistilBERT](https://arxiv.org/abs/1910.01108) (2019).
- Clark, Luong, Le and Manning, [ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators](https://ar5iv.arxiv.org/html/2003.10555) (ICLR 2020); He et al., [DeBERTa](https://ar5iv.labs.arxiv.org/html/2006.03654) (2020); Warner et al., [ModernBERT](https://arxiv.org/abs/2412.13663v2) (2024).
- Raffel et al., [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://arxiv.org/abs/1910.10683) (2019). T5.
- Mosbach, Andriushchenko and Klakow, [On the Stability of Fine-tuning BERT](https://arxiv.org/abs/2006.04884) (ICLR 2021). Why small-data fine-tuning fails and a simple stable baseline.
- Hugging Face, [LLM Course, chapter 7: Token classification](https://huggingface.co/learn/llm-course/chapter7/2?fw=pt). A free hands-on walkthrough of label alignment and span-level evaluation.
- Lafferty, McCallum and Pereira, [Conditional Random Fields: Probabilistic Models for Segmenting and Labeling Sequence Data](https://repository.upenn.edu/cis_papers/159) (ICML 2001). The original CRF paper.
- Sutton and McCallum, [An Introduction to Conditional Random Fields](https://arxiv.org/abs/1011.4088) (2010). A long free tutorial with the derivations.
- Lample et al., [Neural Architectures for Named Entity Recognition](https://arxiv.org/abs/1603.01360) (2016). The BiLSTM-CRF.
- Reimers and Gurevych, [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://ar5iv.labs.arxiv.org/html/1908.10084) (EMNLP 2019).
- Ethayarajh, [How Contextual are Contextualized Word Representations?](https://arxiv.org/abs/1909.00512) (2019), on anisotropy, and Gao, Yao and Chen, [SimCSE: Simple Contrastive Learning of Sentence Embeddings](https://arxiv.org/abs/2104.08821) (2021).
- Muennighoff et al., [MTEB: Massive Text Embedding Benchmark](https://arxiv.org/abs/2210.07316) (2022), and Kusupati et al., [Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147) (2022).
- Pires, Schlinger and Garrette, [How multilingual is Multilingual BERT?](https://arxiv.org/abs/1906.01502) (2019); Conneau et al., [Unsupervised Cross-lingual Representation Learning at Scale](https://arxiv.org/abs/1911.02116) (2019), which is XLM-R.
- K, Wang, Mayhew and Roth, [Cross-Lingual Ability of Multilingual BERT: An Empirical Study](https://arxiv.org/abs/1912.07840) (2020); Wu et al., [Emerging Cross-lingual Structure in Pretrained Language Models](https://arxiv.org/abs/1911.01464v3) (ACL 2020); Rust et al., [How Good is Your Tokenizer?](https://arxiv.org/abs/2012.15613v2) (ACL 2021).
- Conneau et al., [XNLI: Evaluating Cross-lingual Sentence Representations](https://arxiv.org/abs/1809.05053) (2018); Hu et al., [XTREME](https://arxiv.org/abs/2003.11080) (2020); Artetxe et al., [Revisiting Machine Translation for Cross-lingual Classification](https://arxiv.org/abs/2305.14240v1) (EMNLP 2023).
- Kang, Xu and Ritter, [Distill or Annotate? Cost-Efficient Fine-Tuning of Compact Models](https://arxiv.org/abs/2305.01645) (2023).
- Jurafsky and Martin, [Speech and Language Processing (3rd edition draft)](https://web.stanford.edu/~jurafsky/slp3/). Free online; see the chapters on masked language models and on sequence labeling.
