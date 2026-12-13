---
title: "CS 6320: Natural Language Processing"
description: "UT Dallas CS 6320 NLP study guide: a map to the NLP and LLM chapters, plus syntactic parsing with CKY and transition-based dependency parsers."
seoTitle: "CS 6320 Natural Language Processing (UT Dallas): study guide"
---

# CS 6320: Natural Language Processing

## Where this fits

CS 6320 Natural Language Processing at UT Dallas covers the path from classical methods to modern neural ones: text processing, language models, classification, sequence labeling, syntax, semantics, and applications such as machine translation and generation.

The book teaches this in two places: one chapter for everything before transformers, and the large language model chapters for everything after. This page maps the course onto them and adds the one classical topic those chapters skip: **syntactic parsing**.

| Course topic | Where it is taught |
|---|---|
| Tokenization, normalization, edit distance | [Pre-transformer NLP](../nlp/pre-transformer-nlp) |
| N-gram language models, smoothing, perplexity | [Pre-transformer NLP](../nlp/pre-transformer-nlp) |
| Naive Bayes, logistic regression, TF-IDF | [Pre-transformer NLP](../nlp/pre-transformer-nlp), [Linear and logistic regression](../ml/linear-models) |
| Word embeddings (word2vec, GloVe) | [Pre-transformer NLP](../nlp/pre-transformer-nlp) |
| POS tagging, HMMs, Viterbi, the forward algorithm, named entities | [Pre-transformer NLP](../nlp/pre-transformer-nlp) |
| Learning HMMs without labels (Baum-Welch, an instance of EM) | [Pre-transformer NLP](../nlp/pre-transformer-nlp), with the EM derivation in [CS 6375](./cs-6375-machine-learning) |
| Constituency and dependency parsing | This page |
| RNNs, seq2seq, attention | [Pre-transformer NLP](../nlp/pre-transformer-nlp), [CNNs, RNNs and attention](../deep-learning/architectures) |
| Transformers | [Transformers in detail](../llms/transformers) |
| Subword tokenization, pretraining, BERT and GPT | [Tokenization, pretraining and scaling](../llms/tokenization-and-pretraining) |
| Fine-tuning | [Fine-tuning](../llms/fine-tuning) |
| Decoding and sampling | [Inference](../llms/inference) |
| Evaluation (BLEU, ROUGE and beyond), question answering, retrieval | [Evaluation and RAG](../llms/evaluation-and-rag), [Retrieval and vector search](../llms/retrieval-and-vector-search) |

## Syntactic parsing

A tagger labels each word. A **parser** recovers how the words fit together, which decides meaning: in "I saw the man with the telescope", who has the telescope depends on what "with the telescope" attaches to. There are two standard ways to draw the structure.

### Constituency parsing and CKY

**Intuition.** Words group into phrases and phrases nest. "The old man" behaves as a unit (replace it with "he"), and so does "walks the dog". A **constituency parse** is a tree with the words as leaves and phrase types (NP noun phrase, VP verb phrase, S sentence) as inner nodes. The grammar that licenses the trees is a context-free grammar, the formalism from [Automata and computability](../systems-and-theory/automata-theory) and [CS 6353: Compiler Construction](./cs-6353-compiler-construction).

The difference from parsing a programming language is **ambiguity**. Programming languages are designed to have one parse. Natural language sentences routinely have many, and the count can grow exponentially with length. A natural language parser must consider them all and pick the most plausible.

**Mechanism.** The **CKY algorithm** does this by [dynamic programming](../dsa/dynamic-programming) over spans. It needs the grammar in Chomsky normal form: every rule is $A \to B\,C$ or $A \to \text{word}$. The key fact: a constituent $A$ over words $i$ to $j$ must be built from a $B$ over $i$ to $k$ and a $C$ over $k$ to $j$, for some split point $k$. So fill a table from short spans to long ones.

```python
def cky(words, lexicon, rules):
    """lexicon: word -> set of nonterminals. rules: (B, C) -> set of A, for rules A -> B C."""
    n = len(words)
    table = [[set() for _ in range(n + 1)] for _ in range(n + 1)]   # table[i][j] covers words[i:j]
    for i, word in enumerate(words):
        table[i][i + 1] = set(lexicon.get(word, ()))
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length
            for k in range(i + 1, j):                               # every split point
                for left in table[i][k]:
                    for right in table[k][j]:
                        table[i][j] |= rules.get((left, right), set())
    return table


def test_cky():
    lexicon = {"the": {"DET"}, "dog": {"N"}, "cat": {"N"}, "chased": {"V"}}
    rules = {("DET", "N"): {"NP"}, ("V", "NP"): {"VP"}, ("NP", "VP"): {"S"}}
    table = cky("the dog chased the cat".split(), lexicon, rules)
    assert "S" in table[0][5]
    assert table[0][2] == {"NP"} and table[2][5] == {"VP"}
    assert "S" not in cky("dog the chased".split(), lexicon, rules)[0][3]
```

The cost is $O(n^3 \cdot |G|)$ for $n$ words and grammar size $|G|$. To choose among parses, a **probabilistic CFG** gives each rule a probability; a tree's probability is the product of its rules, and CKY with a max in each cell returns the best tree. That is the same move as Viterbi in [Pre-transformer NLP](../nlp/pre-transformer-nlp), on spans instead of positions. Parsers are scored by precision, recall and F1 over the labeled spans they share with a hand-built tree.

### Dependency parsing

**Intuition.** A dependency parse drops the phrase nodes and draws arrows between words. Each word has exactly one **head**, the word it modifies or is an argument of, except the main verb, which hangs from a special ROOT. Each arrow has a label such as subject or object. In "the dog chased a cat", "chased" is the root, "dog" is its subject, "cat" its object, and each "the" or "a" depends on its noun. Dependencies are close to "who did what to whom" and suit languages with free word order.

<figure>
<svg viewBox="0 0 360 180" width="360" role="img" aria-label="Dependency parse of the dog chased a cat. ROOT points to chased. Chased points to dog, labeled nsubj, and to cat, labeled obj. Dog points to the, labeled det. Cat points to a, labeled det.">
  <defs><marker id="dep-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5" marker-end="url(#dep-arr)">
    <path d="M106 140 Q75 100 44 140"/>
    <path d="M186 140 Q150 80 114 140"/>
    <path d="M321 140 Q295 100 269 140"/>
    <path d="M194 140 Q258 50 321 140"/>
    <path d="M190 30 L190 136"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="190" y="22">ROOT</text>
    <text x="75" y="112">det</text><text x="150" y="100">nsubj</text><text x="295" y="112">det</text><text x="258" y="84">obj</text>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="14" text-anchor="middle">
    <text x="44" y="162">the</text><text x="110" y="162">dog</text><text x="190" y="162">chased</text><text x="265" y="162">a</text><text x="325" y="162">cat</text>
  </g>
</svg>
<figcaption>A dependency parse. Each arrow runs from a head to one of its dependents and is labeled with the relation. Every word has exactly one incoming arrow; the main verb's comes from ROOT.</figcaption>
</figure>

**Mechanism.** The standard fast parser is **transition-based**. It reads left to right, keeping a **stack** of partly processed words and a **buffer** of unread ones, and applies one of three actions (the arc-standard system):

- **SHIFT:** move the next buffer word onto the stack.
- **LEFT-ARC:** make the top of the stack the head of the word beneath it; remove the word beneath.
- **RIGHT-ARC:** make the word beneath the top the head of the top; remove the top.

A classifier, today a neural network, looks at the stack and buffer and chooses each action. Every word is shifted once and removed once, so parsing takes $O(n)$ time. The cost is greediness: an early wrong action cannot be undone.

```python
def arc_standard(words, actions):
    """Apply parser actions. Returns {dependent_index: head_index}; index 0 is ROOT."""
    stack, buffer, heads = [0], list(range(1, len(words) + 1)), {}
    for action in actions:
        if action == "SHIFT":
            stack.append(buffer.pop(0))
        elif action == "LEFT":
            dependent = stack.pop(-2)
            heads[dependent] = stack[-1]
        else:                                                # "RIGHT"
            dependent = stack.pop()
            heads[dependent] = stack[-1]
    assert stack == [0] and not buffer, "parse did not finish"
    return heads


def test_arc_standard():
    words = ["the", "dog", "chased", "a", "cat"]             # indices 1 to 5
    actions = ["SHIFT", "SHIFT", "LEFT",                     # the <- dog
               "SHIFT", "LEFT",                              # dog <- chased
               "SHIFT", "SHIFT", "LEFT",                     # a <- cat
               "RIGHT",                                      # chased -> cat
               "RIGHT"]                                      # ROOT -> chased
    assert arc_standard(words, actions) == {1: 2, 2: 3, 4: 5, 5: 3, 3: 0}
```

Notice that the arc from "chased" to "cat" had to wait until "cat" had collected its own dependent "a". Attaching a word before it has all its dependents is the classic error in this system. **Graph-based** parsers take the other route: score every possible head-dependent pair and find the best tree over the whole sentence, slower but not greedy. Dependency parsers are scored by **UAS** (fraction of words with the correct head) and **LAS** (correct head and correct label).

### Why parsing matters less now

Parsing used to be a required stage: tag, parse, then extract meaning from the tree. Transformers learn what they need of syntax implicitly from raw text, so explicit parsers have left most production pipelines. The ideas remain useful for understanding what models must be learning, for linguistics, and wherever a guaranteed structure is needed, such as parsing code.

## Common traps

- **Assuming a sentence has one parse.** Ambiguity is the central problem of natural language parsing.
- **Forgetting Chomsky normal form for CKY.** The basic algorithm assumes binary rules.
- **Mixing up the two tree types.** Constituency trees have phrase nodes above the words; dependency trees link words directly.
- **Arrow direction.** Conventions differ. Here arrows go from head to dependent.
- **Reducing too early in a transition parser.** A word must receive all its dependents before it is attached to its own head.

## Explain it simply

Understanding a sentence takes more than knowing its words. You have to know which words go together. Parsing draws that skeleton. One style groups words into nested phrases, like brackets in a math expression. The other draws an arrow from each word to the word it describes or belongs to.

**Analogy.** Describing a company two ways: the constituency view is the org chart of departments inside divisions, and the dependency view just lists who reports to whom. Both describe the same company. And an ambiguous sentence is like the message "meet the new manager with the red folder": is the folder yours to bring, or how you will recognize the manager? The words are identical; only the structure differs.

## Practice questions

1. Why is ambiguity a bigger problem for natural language parsing than for programming languages?
2. What does a cell of the CKY table contain and how is it filled? What is the running time?
3. How does a probabilistic CFG choose among parses?
4. What are the three arc-standard actions?
5. Compare transition-based and graph-based dependency parsing.
6. What do UAS and LAS measure?
7. Which chapter covers attention and which covers BLEU?

::: details Answers
1. Programming languages are designed so each program has one parse. Natural sentences often have many valid parses, growing exponentially with length, and the parser must pick the intended one.
2. The set of nonterminals that can derive that span of words. For each split point $k$ and each rule $A \to B\,C$ with $B$ in the left part's cell and $C$ in the right part's cell, add $A$. Time is $O(n^3 \cdot |G|)$.
3. Each rule has a probability, a tree's probability is the product of the rules used, and CKY keeps the highest-probability way to build each nonterminal over each span.
4. SHIFT moves the next word from the buffer to the stack. LEFT-ARC makes the top of the stack the head of the second item and removes the second. RIGHT-ARC makes the second item the head of the top and removes the top.
5. Transition-based parsers build the tree with a linear sequence of greedy actions: fast, but early mistakes cannot be undone. Graph-based parsers score all candidate arcs and search for the best whole tree: slower, with a global view.
6. UAS is the fraction of words assigned the correct head. LAS also requires the correct relation label.
7. Attention is introduced in [Pre-transformer NLP](../nlp/pre-transformer-nlp) and developed in [Transformers in detail](../llms/transformers). BLEU is in [Evaluation and RAG](../llms/evaluation-and-rag).
:::

## Further reading

- [Speech and Language Processing (3rd edition draft)](https://web.stanford.edu/~jurafsky/slp3/) by Jurafsky and Martin. Free online; see the chapters on constituency parsing and dependency parsing.
- [Universal Dependencies](https://universaldependencies.org/). The cross-language standard for dependency labels, with documentation.
- [Stanford CS224N: Natural Language Processing with Deep Learning](https://web.stanford.edu/class/cs224n/). Public notes, including neural dependency parsing.
