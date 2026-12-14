---
title: "Pretraining data"
description: "How web-scale pretraining corpora are built: crawling, extraction, language ID, quality filters, deduplication with MinHash, mixtures and contamination checks."
seoTitle: "Pretraining data for LLMs: filtering, dedup, mixtures"
reviewed: "2026-12-13"
---

# Pretraining data

**Pretraining data** is the trillions of tokens of text a language model learns from before any fine-tuning. Building it is an engineering pipeline: collect raw web pages, code, books and papers, extract the text, keep the right languages, filter out low-quality and harmful content, remove duplicates, decide how much of each source to use, and check that test sets did not leak in.

## Where this fits

[Tokenization, pretraining and scaling](./tokenization-and-pretraining) explained the training objective and gave a short overview of where the data comes from. This chapter opens that box. It matters because the scaling laws in that chapter hold for a fixed data distribution: better data moves the whole curve, so for a fixed compute budget, data work is one of the largest levers a lab has. [Modern LLM architectures](./modern-architectures) covers the other side, the model the data is fed into.

The chapter follows the pipeline in order, then covers what happens around it: mixtures, tokenization, contamination, synthetic data, running out of data, and licensing.

<figure>
<svg viewBox="0 0 320 400" width="320" role="img" aria-label="Pretraining data pipeline: crawl, extract text, language ID, heuristic filters, quality classifier, deduplication, PII and toxicity, decontamination, mixing and tokenization">
  <defs><marker id="pdp-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="20" y="8" width="280" height="28" rx="4"/>
    <rect x="34" y="50" width="252" height="28" rx="4"/>
    <rect x="48" y="92" width="224" height="28" rx="4"/>
    <rect x="62" y="134" width="196" height="28" rx="4"/>
    <rect x="76" y="176" width="168" height="28" rx="4"/>
    <rect x="90" y="218" width="140" height="28" rx="4"/>
    <rect x="98" y="260" width="124" height="28" rx="4"/>
    <rect x="106" y="302" width="108" height="28" rx="4"/>
    <rect x="76" y="352" width="168" height="28" rx="4"/>
    <path d="M160 36 V48" marker-end="url(#pdp-arr)"/>
    <path d="M160 78 V90" marker-end="url(#pdp-arr)"/>
    <path d="M160 120 V132" marker-end="url(#pdp-arr)"/>
    <path d="M160 162 V174" marker-end="url(#pdp-arr)"/>
    <path d="M160 204 V216" marker-end="url(#pdp-arr)"/>
    <path d="M160 246 V258" marker-end="url(#pdp-arr)"/>
    <path d="M160 288 V300" marker-end="url(#pdp-arr)"/>
    <path d="M160 330 V350" marker-end="url(#pdp-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="160" y="27">raw crawl, code, books, papers</text>
    <text x="160" y="69">extract main text from HTML</text>
    <text x="160" y="111">language identification</text>
    <text x="160" y="153">heuristic quality filters</text>
    <text x="160" y="195">model-based quality filter</text>
    <text x="160" y="237">deduplication</text>
    <text x="160" y="279">PII and toxicity</text>
    <text x="160" y="321">decontaminate</text>
    <text x="160" y="371">mix sources, tokenize</text>
  </g>
</svg>
<figcaption>A typical pipeline. Each stage throws data away; the order matters because later stages are more expensive per document.</figcaption>
</figure>

## Where the data comes from

### The web, through Common Crawl

Most pretraining tokens come from the public web, and most open pipelines start from **Common Crawl**, a nonprofit that publishes regular crawls of billions of web pages. Each crawl ("snapshot") is distributed in three formats:

- **WARC**: the raw HTTP responses, including the full HTML.
- **WET**: plain text that Common Crawl has already extracted from the HTML.
- **WAT**: metadata such as links and headers.

The raw web is mostly unusable as training text: navigation menus, cookie banners, spam, machine-generated pages, near-identical copies, and text in hundreds of languages. The rest of the pipeline exists to find the useful part.

### Curated sources

Web text is mixed with sources that are smaller but denser in knowledge or skill:

- **Code**, usually from public repositories, filtered by license and quality. It teaches programming and also seems to help structured reasoning.
- **Books**, which provide long, coherent documents. Copyright makes this the most legally contested source.
- **Scientific papers**, for example from arXiv, and **encyclopedias** such as Wikipedia: high information density, carefully edited.
- **Forums and Q&A sites**, for conversational and problem-solving text.

Some reference points from published corpora:

| Corpus | Size | What is in it |
|---|---|---|
| GPT-3 training mix (2020) | 300B training tokens | 60% filtered Common Crawl, 22% WebText2, 8% each of two book corpora, 3% Wikipedia |
| The Pile (2020) | About 825 GiB | 22 sub-datasets: web, papers, code, books, forums and more |
| RefinedWeb (2023) | About 5T tokens | Web only, filtered and deduplicated; a 600B-token extract released |
| Dolma (2024) | 3T tokens | Web, scientific papers, code, public-domain books, social media, encyclopedic text |
| FineWeb (2024) | 15T tokens | 96 Common Crawl snapshots, English |

RefinedWeb's main claim was that **properly filtered and deduplicated web data alone** could train models that outperform models trained on curated mixtures like The Pile (Penedo et al., 2023). The web is not inherently worse than curated text; unfiltered web is.

## Extracting the text

The first decision is whether to trust Common Crawl's WET text or to extract text from the raw HTML yourself. FineWeb's ablations found that WET files kept too much boilerplate and menu text, and that extracting from WARC with the **trafilatura** library gave better models (Penedo et al., 2024). Good extractors look for the main content block of a page and drop navigation, headers, footers, scripts and repeated templates.

The core idea fits in a few lines with Python's standard HTML parser: drop everything inside tags that never hold content, split the rest into blocks, and keep blocks long enough to be prose.

```python
import re
import zlib
from collections import Counter
from html.parser import HTMLParser

import numpy as np


class BlockExtractor(HTMLParser):
    SKIP = {"script", "style", "nav", "header", "footer", "aside", "form", "noscript"}
    BLOCK = {"p", "div", "li", "h1", "h2", "h3", "pre", "td", "article", "section", "br"}

    def __init__(self):
        super().__init__()
        self.skip_depth = 0
        self.blocks = [[]]

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip_depth += 1
        elif tag in self.BLOCK:
            self.blocks.append([])

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self.skip_depth -= 1
        elif tag in self.BLOCK:
            self.blocks.append([])

    def handle_data(self, data):
        if self.skip_depth == 0:
            self.blocks[-1].append(data)


def extract_main_text(html, min_words=6):
    parser = BlockExtractor()
    parser.feed(html)
    blocks = (" ".join("".join(b).split()) for b in parser.blocks)
    return "\n".join(b for b in blocks if len(b.split()) >= min_words)


page = """<html><head><style>body {color: red}</style><script>track()</script></head><body>
<nav><a href="/">Home</a> | <a href="/shop">Shop</a> | <a href="/login">Log in</a></nav>
<div class="cookie">We use cookies. Accept?</div>
<article><h1>How bees find flowers</h1>
<p>Honey bees use the position of the sun and a dance language to tell nest mates where food is.</p>
<p>A forager that finds a rich patch returns and performs a waggle dance on the comb.</p></article>
<footer>Copyright 2024. All rights reserved. Terms. Privacy.</footer></body></html>"""

text = extract_main_text(page)
assert "waggle dance" in text and "position of the sun" in text
assert "track()" not in text and "color: red" not in text          # scripts and styles dropped
assert "Log in" not in text and "Copyright" not in text            # navigation and footer dropped
assert "cookies" not in text                                       # too short to be prose
```

Real extractors are far more careful (tables, code blocks, comment sections, pages without semantic tags), but the trade-off is the same: an aggressive extractor loses real content, a lenient one keeps boilerplate that the model will learn to reproduce.

## Language identification

Most pipelines next decide what language each document is in, either to build a monolingual corpus or to route documents into per-language pipelines. The standard tool is a fast linear classifier over character n-grams, such as the language identifier built with fastText (Joulin et al., 2016), cheap enough to run on every document of a crawl. FineWeb keeps a document if the English score is at least 0.65 (Penedo et al., 2024).

Why character n-grams? Languages have distinctive letter sequences ("the", "sch", "ción") that show up even in short or messy text, and they need no tokenizer, which would itself be language-specific. The toy below is a naive Bayes model over character trigrams, trained on one paragraph per language.

```python
def char_ngrams(text, n=3):
    t = " " + " ".join(text.lower().split()) + " "
    return [t[i:i + n] for i in range(len(t) - n + 1)]


LANG_SAMPLES = {
    "en": "the cat sat on the mat and the dog was in the garden with the children. it is a good day to "
          "learn something new about the world. we went to the market to buy bread, milk and vegetables.",
    "es": "el gato estaba sentado en la alfombra y el perro estaba en el jardin con los ninos. es un buen dia "
          "para aprender algo nuevo sobre el mundo. fuimos al mercado a comprar pan, leche y verduras.",
    "de": "die katze sass auf der matte und der hund war mit den kindern im garten. es ist ein guter tag, um "
          "etwas neues uber die welt zu lernen. wir gingen auf den markt, um brot, milch und gemuse zu kaufen.",
}


def train_langid(samples):
    counts = {lang: Counter(char_ngrams(text)) for lang, text in samples.items()}
    vocab = set().union(*counts.values())
    return counts, len(vocab)


def langid_probs(text, model):
    counts, vocab_size = model
    langs = sorted(counts)
    loglik = np.array([sum(np.log((counts[l][g] + 1) / (sum(counts[l].values()) + vocab_size))
                           for g in char_ngrams(text)) for l in langs])
    p = np.exp(loglik - loglik.max())
    return dict(zip(langs, p / p.sum()))


def keep_language(text, model, lang="en", threshold=0.65):
    return langid_probs(text, model)[lang] >= threshold


lid = train_langid(LANG_SAMPLES)
assert max(langid_probs("the children went to the garden to play", lid).items(), key=lambda kv: kv[1])[0] == "en"
assert max(langid_probs("los ninos fueron al jardin para jugar", lid).items(), key=lambda kv: kv[1])[0] == "es"
assert max(langid_probs("die kinder gingen in den garten", lid).items(), key=lambda kv: kv[1])[0] == "de"
assert not keep_language("ok", lid)          # too little evidence: no language reaches the threshold
```

The failure modes are worth knowing. Short texts, code, mixed-language pages, dialects and closely related languages are classified badly. Low-resource languages suffer most, because classifier errors are a larger share of their already small data.

## Quality filtering

After extraction and language ID, most of what is left is still not worth training on. There are two families of filters, and modern pipelines use both.

### Heuristic filters

Heuristic filters are hand-written rules over simple document statistics. Typical ones:

- **Length**: too few words, or absurdly many.
- **Character composition**: too many symbols, too few alphabetic words, very short or very long average word length.
- **Line structure**: pages that are mostly short lines (menus, lists of links) or lines that do not end in punctuation.
- **Repetition**: many duplicated lines or n-grams within the document, typical of templates and spam.
- **Blocklists**: URL lists of adult or spam domains.

The C4 and Gopher (MassiveText) pipelines popularized such rules. FineWeb tuned three extra ones with ablations, removing a document if: lines ending in punctuation are at most 12% of lines, characters in duplicated lines are at least 10% of all characters, or lines shorter than 30 characters are at least 67% of lines. Together these removed about 22% of tokens and improved the aggregate benchmark score by about 1% in their ablation models (Penedo et al., 2024).

```python
def fineweb_style_flags(doc):
    """The three custom FineWeb rules, as reported in the FineWeb paper. True means 'remove'."""
    lines = [ln.strip() for ln in doc.split("\n") if ln.strip()]
    ends_punct = sum(ln[-1] in ".!?\"'" for ln in lines) / len(lines)
    seen, dup_chars = set(), 0
    for ln in lines:
        if ln in seen:
            dup_chars += len(ln)
        seen.add(ln)
    dup_char_frac = dup_chars / sum(len(ln) for ln in lines)
    short_frac = sum(len(ln) < 30 for ln in lines) / len(lines)
    return {"few_punct_lines": ends_punct <= 0.12,
            "duplicated_lines": dup_char_frac >= 0.10,
            "mostly_short_lines": short_frac >= 0.67}


def passes_heuristics(doc, min_words=50):
    """FineWeb's three rules plus an illustrative minimum length (threshold chosen for this example)."""
    return len(doc.split()) >= min_words and not any(fineweb_style_flags(doc).values())


article = ("Honey bees communicate the location of food with a dance performed on the comb.\n"
           "The angle of the dance relative to vertical encodes the direction of the food relative to the sun.\n"
           "The duration of the waggle run encodes distance, so a longer run means a more distant patch.\n"
           "Researchers decoded this language by moving feeders and watching how the dances changed.\n"
           "Later experiments with robotic bees confirmed that the dance alone can recruit foragers.\n")
link_page = "\n".join(["Home", "Products", "Shop now", "Contact us", "Login", "Cart", "Deals", "Blog"] * 8)
templated = article + "\n".join(["Subscribe to our newsletter for weekly updates and offers!"] * 6)

assert passes_heuristics(article)
assert fineweb_style_flags(link_page)["mostly_short_lines"] and fineweb_style_flags(link_page)["few_punct_lines"]
assert fineweb_style_flags(templated)["duplicated_lines"] and not passes_heuristics(templated)
```

Heuristics are cheap, transparent and easy to audit. Their weakness is that they encode one person's idea of "good text", and every rule removes some legitimate writing: poetry fails line-punctuation rules, code fails word-length rules, and some dialects and languages fail English-tuned thresholds.

### Model-based filters

The second family trains a model to recognize what "good" looks like and keeps documents it scores highly.

- **Similarity to a reference corpus.** GPT-3's pipeline trained a classifier to distinguish its curated high-quality corpora from raw Common Crawl and sampled web documents according to the classifier's score (Brown et al., 2020). CCNet scored documents by their perplexity under a small language model trained on Wikipedia (Wenzek et al., 2019).
- **LLM-annotated educational value.** For **FineWeb-Edu**, Llama-3-70B-Instruct rated 460,000 web pages on a 0 to 5 scale of educational value. A small regression model trained on those ratings then scored all of FineWeb, and pages scoring at least 3 were kept: 1.3T tokens. In the paper's 1.7B-parameter ablation, MMLU rose from 33% to 37% and ARC from 46% to 57% compared with FineWeb (Penedo et al., 2024).
- **Systematic comparisons.** DataComp-LM (DCLM) built a standardized 240T-token pool from Common Crawl so that filtering methods could be compared under fixed training recipes, and concluded that **model-based filtering is key** to a high-quality training set. Its 7B baseline reached 64% on 5-shot MMLU with 2.6T training tokens (Li et al., 2024).

The pattern: label a small sample expensively (humans or a strong LLM), train a cheap classifier on the labels, run the cheap classifier on billions of documents. The toy below does exactly that with a logistic regression over hashed word counts.

```python
EDUCATIONAL = [
    "photosynthesis converts light energy into chemical energy stored in glucose inside the plant cell",
    "to solve a quadratic equation we can complete the square or apply the quadratic formula step by step",
    "the french revolution began in 1789 and changed how european states thought about rights and government",
    "a hash table stores keys in buckets so that lookup takes constant expected time on average",
    "cells divide through mitosis, copying their chromosomes so each daughter cell receives a full set",
    "newton's second law states that force equals mass times acceleration, so heavier objects need more force",
]
JUNK = [
    "click here buy now best cheap deals free shipping limited offer click here",
    "hot singles in your area click now free bonus casino win big today",
    "home | about | contact | login | sign up | cart | privacy | terms",
    "lol omg this is sooo random follow me for more like and subscribe",
    "best price best price best price order now order now discount discount",
    "cookie settings accept all reject all manage preferences cookie policy",
]


def hashed_bag_of_words(text, dim=512):
    v = np.zeros(dim)
    for word in re.findall(r"[a-z']+", text.lower()):
        v[zlib.crc32(word.encode()) % dim] += 1.0
    norm = np.linalg.norm(v)
    return v / norm if norm else v


def train_quality_classifier(good, bad, lr=0.5, steps=500, l2=1e-3):
    X = np.array([hashed_bag_of_words(t) for t in good + bad])
    y = np.array([1.0] * len(good) + [0.0] * len(bad))
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        w -= lr * (X.T @ (p - y) / len(y) + l2 * w)
        b -= lr * (p - y).mean()
    return lambda text: float(1 / (1 + np.exp(-(hashed_bag_of_words(text) @ w + b))))


quality_score = train_quality_classifier(EDUCATIONAL, JUNK)
assert quality_score("the mitochondria produce energy for the cell through respiration, explained step by step") > 0.8
assert quality_score("click here for free deals, buy now and win big") < 0.2
```

Model-based filters are powerful and opaque. They inherit the biases of the labeler: a classifier trained to prefer Wikipedia-like or textbook-like text will also tend to remove informal registers, some dialects and topics the reference corpus under-represents. They also narrow the data toward whatever the benchmarks reward, which is part of why filtering gains are measured on held-out evaluations of many kinds.

## Toxicity and personal information

**Personal information (PII).** Email addresses, phone numbers, IP addresses, street addresses and ID numbers appear throughout web text. Models can memorize and reproduce text that appears often enough (Carlini et al., 2022), so pipelines remove or mask PII. Dolma, for example, targets the three kinds it can detect with high precision using regular expressions: email addresses, IP addresses and phone numbers. Documents with five or fewer such spans have each one replaced by a placeholder token; documents with more are removed entirely (Soldaini et al., 2024).

```python
PII_PATTERNS = {
    "EMAIL_ADDRESS": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "IP_ADDRESS": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "PHONE_NUMBER": re.compile(r"(?:\+1[ .-]?)?\(?\b\d{3}\)?[ .-]?\d{3}[ .-]\d{4}\b"),
}


def mask_pii(doc, max_spans=5):
    """Dolma-style policy: mask a few PII spans, drop documents dense with PII. Returns None to drop."""
    spans = sum(len(p.findall(doc)) for p in PII_PATTERNS.values())
    if spans > max_spans:
        return None
    for name, pattern in PII_PATTERNS.items():
        doc = pattern.sub(f"|||{name}|||", doc)
    return doc


masked = mask_pii("Contact the lab at lab@example.org or 555-123-4567. The server is 10.0.0.12.")
assert masked == "Contact the lab at |||EMAIL_ADDRESS||| or |||PHONE_NUMBER|||. The server is |||IP_ADDRESS|||."
directory = " ".join(f"user{i}@example.com" for i in range(20))
assert mask_pii(directory) is None
assert mask_pii("The year 1789 had 365 days.") == "The year 1789 had 365 days."    # numbers alone are not PII
```

Regex PII detection is high precision and low recall: it misses names, street addresses written in free form, and anything unusual. Better detectors (named-entity models) are slower and make their own errors. No pipeline removes all personal information.

**Toxicity.** Pipelines typically use URL blocklists plus classifiers. Dolma trained fastText classifiers on the Jigsaw toxic-comment data and removed sentences scored above a threshold. Its paper is a useful illustration of the trade-off: a strict threshold removed about 29 to 35% of the content, a lenient one 5.5 to 7.3%, and the team chose the lenient one to keep the corpus at its target size, even though the strict one performed slightly better in their tests (Soldaini et al., 2024). Toxicity filtering has a second cost: models that never see toxic text can be worse at recognizing it, which matters for moderation and safety tasks later.

What a trained model can reveal about its training text is covered in [Privacy in machine learning](../ml/privacy#training-data-extraction-from-language-models).

## Deduplication

### Why duplicates hurt

The web is extraordinarily repetitive: mirrored sites, syndicated news, boilerplate licenses, templated product pages, scraped copies. Lee et al. (2021) found a single 61-word English sentence repeated over 60,000 times in C4. Duplicates hurt in three ways:

- **Wasted compute.** Training on a copy teaches little that the original did not.
- **Memorization.** Text seen many times is much more likely to be reproduced verbatim. In Lee et al.'s experiments, deduplication cut the share of generated tokens that came from memorized training sequences by roughly ten times.
- **Leaked evaluations.** Lee et al. found that about 4.6% of C4's validation set had a near-duplicate in its training set, so validation loss partly measured memorization.

### Exact deduplication

The cheapest step: normalize each document (lowercase, collapse whitespace), hash it, and keep one document per hash. The same can be done for URLs, lines or paragraphs. Dolma runs three exact stages: by URL, by document, then by paragraph, using a Bloom filter, a compact probabilistic set that answers "seen before?" in fixed memory and linear total time (Soldaini et al., 2024).

Exact matching at a finer grain catches more. Lee et al.'s **ExactSubstr** method uses a suffix array to find any substring of at least 50 tokens that appears in more than one place, which catches shared boilerplate inside otherwise different documents.

```python
import hashlib


def normalize_for_hash(doc):
    return " ".join(re.sub(r"[^\w\s]", "", doc.lower()).split())


def exact_dedup(docs):
    seen, kept = set(), []
    for doc in docs:
        h = hashlib.sha1(normalize_for_hash(doc).encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            kept.append(doc)
    return kept


assert exact_dedup(["Hello,  World!", "hello world", "Hello there"]) == ["Hello,  World!", "Hello there"]
```

### Near-duplicates: Jaccard similarity on shingles

Exact hashing misses the common case: two pages with the same article and a different date, ad, or footer. We need a similarity measure and a way to find similar pairs among billions of documents without comparing all pairs.

Represent each document as a set of **shingles**, its overlapping word $n$-grams (FineWeb uses $n = 5$). Two documents' similarity is the **Jaccard similarity** of their shingle sets:

$$
J(A, B) = \frac{\lvert A \cap B \rvert}{\lvert A \cup B \rvert}.
$$

Changing one word in a long document only changes the $n$ shingles that contain it, so near-duplicates keep a high Jaccard similarity.

### MinHash: a sketch that preserves Jaccard

Comparing large sets directly is expensive. **MinHash** (Broder, 1997) compresses each set into a short **signature** whose agreement rate estimates Jaccard similarity.

Take a random hash function $h$ that orders all possible shingles randomly, and record the minimum hash value over the set, $\min_{x \in A} h(x)$. The key fact:

$$
\Pr\Big[\min_{x \in A} h(x) = \min_{x \in B} h(x)\Big] = J(A, B).
$$

**Why.** Look at the union $A \cup B$. Under a random ordering, each of its elements is equally likely to be the one with the smallest hash. The two minimums are equal exactly when that smallest element lies in both sets, that is, in $A \cap B$. The probability of that is $\lvert A \cap B \rvert / \lvert A \cup B \rvert$.

So with $k$ independent hash functions, the fraction of signature positions that agree is an unbiased estimate of $J$, with standard error about $\sqrt{J(1-J)/k}$. A document of thousands of shingles becomes a fixed vector of, say, 112 numbers.

Related sketches (Bloom filters, Count-Min, HyperLogLog) are compared in [Randomized algorithms and probabilistic data structures](../dsa/randomized-algorithms#choosing-a-structure).

### LSH: finding candidate pairs without comparing everything

Signatures are small, but comparing every pair of a billion documents is still $10^{18}$ comparisons. **Locality-sensitive hashing** (LSH) avoids that. Split each signature of $b \cdot r$ values into $b$ **bands** of $r$ rows. Hash each band. Two documents become a **candidate pair** if they collide in at least one band.

For two documents with Jaccard similarity $s$, a band of $r$ rows matches with probability $s^r$, so

$$
\Pr[\text{candidate}] = 1 - \big(1 - s^{r}\big)^{b}.
$$

As a function of $s$, this is an S-shaped curve with its steep part near $s^* \approx (1/b)^{1/r}$. Pairs well above the threshold are almost always caught; pairs well below are almost never compared. Increasing $r$ makes the curve steeper; increasing $b$ moves it left. FineWeb uses 112 hash functions as 14 bands of 8, aiming at documents at least 75% similar; RefinedWeb used 9,000 hashes as 450 bands of 20 (Penedo et al., 2024). Both put the threshold near 0.72 to 0.74, as the code checks.

<figure>
<svg viewBox="0 0 340 230" width="340" role="img" aria-label="LSH S-curve: probability of becoming a candidate pair versus Jaccard similarity, for 14 bands of 8 rows; the curve rises steeply around 0.72">
  <g fill="none" stroke="currentColor" stroke-width="1.2">
    <path d="M50 20 V190 H320"/>
    <path d="M50.0 190.0 L63.5 190.0 L77.0 190.0 L90.5 190.0 L104.0 190.0 L117.5 190.0 L131.0 189.8 L144.5 189.5 L158.0 188.4 L171.5 186.0 L185.0 180.9 L198.5 171.1 L212.0 154.1 L225.5 128.0 L239.0 94.0 L252.5 58.8 L266.0 33.0 L279.5 22.0 L293.0 20.1 L306.5 20.0 L320.0 20.0" stroke-width="2.5"/>
    <path d="M244.1 20 V190" stroke-dasharray="4 3"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="44" y="194" text-anchor="end">0</text><text x="44" y="24" text-anchor="end">1</text>
    <text x="50" y="206" text-anchor="middle">0</text><text x="185" y="206" text-anchor="middle">0.5</text><text x="320" y="206" text-anchor="middle">1</text>
    <text x="185" y="224" text-anchor="middle">Jaccard similarity s</text>
    <text x="248" y="160">s* = 0.72</text>
    <text x="60" y="40">P(candidate), b = 14, r = 8</text>
  </g>
</svg>
<figcaption>The banding trick turns a similarity threshold into a near-step function, computed with hashing instead of pairwise comparison.</figcaption>
</figure>

Finally, candidate pairs are often verified (by estimated or exact Jaccard), duplicates are grouped into clusters with union-find, and one document per cluster is kept.

```python
MERSENNE = 2 ** 31 - 1


def word_shingles(text, n=5):
    words = normalize_for_hash(text).split()
    return {" ".join(words[i:i + n]) for i in range(max(1, len(words) - n + 1))}


def jaccard(a, b):
    return len(a & b) / len(a | b)


def make_hash_params(num_perm, seed=0):
    r = np.random.default_rng(seed)
    return r.integers(1, MERSENNE, num_perm, dtype=np.int64), r.integers(0, MERSENNE, num_perm, dtype=np.int64)


def minhash_signature(items, params):
    """Universal hashing h(x) = (a x + b) mod p, one (a, b) per signature position. Products fit in int64."""
    a, b = params
    x = np.array([zlib.crc32(s.encode()) % MERSENNE for s in items], dtype=np.int64)
    return ((a[:, None] * x[None, :] + b[:, None]) % MERSENNE).min(axis=1)


def lsh_candidate_pairs(signatures, bands, rows):
    buckets = {}
    for doc_id, sig in enumerate(signatures):
        for band in range(bands):
            key = (band, sig[band * rows:(band + 1) * rows].tobytes())
            buckets.setdefault(key, []).append(doc_id)
    pairs = set()
    for members in buckets.values():
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                pairs.add((members[i], members[j]))
    return pairs


def candidate_probability(s, bands, rows):
    return 1 - (1 - s ** rows) ** bands


def lsh_threshold(bands, rows):
    return (1 / bands) ** (1 / rows)


def near_dedup(docs, bands=16, rows=8, verify_at=0.75, seed=0):
    params = make_hash_params(bands * rows, seed)
    sigs = [minhash_signature(word_shingles(d), params) for d in docs]
    parent = list(range(len(docs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in lsh_candidate_pairs(sigs, bands, rows):
        if np.mean(sigs[i] == sigs[j]) >= verify_at:            # verify with the estimated Jaccard
            parent[find(j)] = find(i)
    return [d for k, d in enumerate(docs) if find(k) == k]      # one representative per cluster


def sets_with_jaccard(common, unique, tag):
    shared = {f"c{tag}_{i}" for i in range(common)}
    return shared | {f"a{tag}_{i}" for i in range(unique)}, shared | {f"b{tag}_{i}" for i in range(unique)}


def test_minhash_estimates_jaccard():
    A, B = sets_with_jaccard(60, 20, "x")                        # J = 60 / 100 = 0.6
    params = make_hash_params(256, seed=1)
    estimate = np.mean(minhash_signature(A, params) == minhash_signature(B, params))
    assert jaccard(A, B) == 0.6 and abs(estimate - 0.6) < 0.1
    assert np.array_equal(minhash_signature(A, params), minhash_signature(set(A), params))


def test_lsh_s_curve_matches_simulation():
    hits, trials = 0, 300
    for t in range(trials):
        A, B = sets_with_jaccard(60, 20, t)
        params = make_hash_params(16, seed=t)
        hits += bool(lsh_candidate_pairs([minhash_signature(A, params), minhash_signature(B, params)], 4, 4))
    assert abs(hits / trials - candidate_probability(0.6, 4, 4)) < 0.08
    assert round(lsh_threshold(14, 8), 3) == 0.719                # FineWeb: 14 bands of 8
    assert round(lsh_threshold(450, 20), 3) == 0.737              # RefinedWeb: 450 bands of 20
    assert candidate_probability(0.9, 14, 8) > 0.99 and candidate_probability(0.5, 14, 8) < 0.06


STORY = ("The city council voted on Tuesday to extend the riverside bike path by four kilometres, "
         "connecting the old harbour district with the university campus. Supporters said the route "
         "would cut car traffic on the main bridge and give students a safer way to reach lectures. "
         "Opponents worried about the cost of moving two bus stops and the loss of parking near the "
         "market. Construction is expected to start next spring and take about eighteen months, with "
         "the first section opening before the summer festival. The council also asked engineers to "
         "study lighting and drainage along the water before final approval of the budget.")
OTHER = ("A new study of coral reefs found that heat waves are bleaching corals more often than "
         "before, leaving reefs less time to recover between events. The researchers combined decades "
         "of diver surveys with satellite temperature records from dozens of sites across two oceans. "
         "Reefs that were shaded or cooled by deep water currents recovered faster, which suggests "
         "that protecting such places could help some corals survive. The authors warned that local "
         "protection cannot replace cutting emissions, but said it could buy valuable time for reefs.")


def test_near_dedup_pipeline():
    syndicated = STORY.replace("Tuesday", "Wednesday") + " Reporting by our city desk."
    corpus = [STORY, OTHER, syndicated, OTHER.upper()]
    assert jaccard(word_shingles(STORY), word_shingles(syndicated)) > 0.8
    kept = near_dedup(corpus)
    assert kept == [STORY, OTHER]
```

### Choices that matter

- **Threshold.** Lower thresholds remove more (including different documents that share boilerplate); higher thresholds leave more near-copies. Lee et al. used an edit-similarity threshold of 0.8 after MinHash candidate generation.
- **Scope.** FineWeb found a surprising result: deduplicating across all 96 snapshots at once removed so much that the remaining 4T tokens trained no better than undeduplicated data, while deduplicating each snapshot separately (20T tokens) matched RefinedWeb. Inspecting an old crawl, they found that the roughly 10% of it that survived global deduplication was of worse quality than what was removed, with more ads and badly formatted text. Their hypothesis is that deduplication helps mainly by removing huge duplicate clusters, and that chasing small clusters further can hurt (Penedo et al., 2024). "Remove all duplicates" is not automatically the best policy.
- **Granularity.** Document-level dedup misses repeated paragraphs inside different documents; substring and paragraph dedup catch them but can cut documents into incoherent pieces.
- **Cost.** MinHash is linear in corpus size and parallelizes trivially, which is why it, rather than embeddings, is still the workhorse at trillion-token scale. Embedding-based semantic dedup finds paraphrases too, at a much higher price.

## Decontamination and benchmark contamination

**Contamination** means benchmark test items, or close copies, appear in the training data, so a benchmark score partly measures memory. [Evaluation and RAG](./evaluation-and-rag) explains why this undermines evaluation and gives a controlled example. Here is the data-side view: how to detect overlap and remove it.

### N-gram overlap

The workhorse is n-gram overlap. GPT-3's analysis normalized text by removing punctuation, whitespace differences and casing, and called a test example **dirty** if any of its $N$-grams appeared anywhere in the training data, with $N$ set per benchmark to the 5th percentile of example length in words, clipped between 8 and 13. They then re-scored each benchmark on its **clean** subset and compared. A clean score much lower than the full score suggests the model benefited from contamination (Brown et al., 2020). The same paper notes that a bug in its filtering caused some overlaps to be missed, and that retraining was too expensive, which is a realistic picture of how hard this is at scale.

The same index serves both purposes. Before training, it removes training documents that overlap test sets (**decontamination**). After training, it audits reported scores.

```python
def normalized_words(text):
    return re.sub(r"[^\w\s]", " ", text.lower()).split()


def ngram_set(words, n):
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def choose_n(benchmark_items, low=8, high=13):
    lengths = [len(normalized_words(x)) for x in benchmark_items]
    return int(np.clip(np.percentile(lengths, 5), low, high))


def find_dirty(benchmark_items, training_docs):
    n = choose_n(benchmark_items)
    index = set().union(*(ngram_set(normalized_words(d), n) for d in training_docs))
    return [bool(ngram_set(normalized_words(item), n) & index) for item in benchmark_items]


def clean_vs_full_accuracy(correct, dirty):
    correct, dirty = np.array(correct, dtype=float), np.array(dirty)
    return correct.mean(), correct[~dirty].mean()


bench = [
    "A train leaves the station at 3 pm travelling at 60 miles per hour; how far has it gone by 5 pm?",
    "If a rectangle has a length of 8 metres and a width of 3 metres, what is its area in square metres?",
    "Maria buys four notebooks at 2 dollars each and a pen for 1 dollar; how much does she spend in total?",
]
crawl = [
    "forum post: anyone know this one?? A train leaves the station at 3 PM, travelling at 60 miles per hour. "
    "How far has it gone by 5 PM? answer is 120 miles lol",
    "If a rectangle is 8 m long and 3 m wide, its area is 24 square metres.",          # paraphrase
    "Today I bought some notebooks and a pen at the shop.",
]
dirty_flags = find_dirty(bench, crawl)
assert choose_n(bench) == 13
assert dirty_flags == [True, False, False]          # the copied item is caught; the paraphrase is not
full_acc, clean_acc = clean_vs_full_accuracy([1, 1, 0], dirty_flags)
assert np.isclose(full_acc, 2 / 3) and clean_acc == 0.5
```

The second assertion is the important limitation: a rephrased copy of the rectangle question carries the same answer and slips through. N-gram overlap catches copies, not paraphrases, translations, or solutions posted without the question.

### Detection without the training data

Often you want to test a model whose training data you cannot see. Methods that use only the model's probabilities include:

- **Ordering tests.** If benchmark examples are exchangeable, every ordering of them should be equally likely under an uncontaminated model. A model that saw the benchmark in its published order will prefer that order. Oren et al. (2023) turn this into a statistical test with guarantees on false positives.
- **Membership inference.** Min-K% Prob (Shi et al., 2023) starts from the observation that unseen text usually contains a few outlier tokens with very low probability, while text the model has seen usually does not, and scores a passage by its lowest-probability tokens.
- **Fresh replicas.** Write new items matching the benchmark's style and difficulty and compare scores, as in the GSM1k study cited in [Evaluation and RAG](./evaluation-and-rag).

None of these is conclusive alone; they give evidence, not proof of absence.

## Data mixtures and curricula

### Mixing sources

After filtering, each source (web, code, papers, books, math, each language) is a separate pool, and the training run samples from them with chosen **mixture weights**. The weights are a design decision with large effects: more code makes a stronger coding model; more multilingual data helps other languages and costs English tokens.

Llama 3 reports a final mix of roughly 50% general knowledge, 25% mathematical and reasoning tokens, 17% code and 8% multilingual tokens (Llama Team, 2024). A useful way to see a mixture is in **epochs per source**: a small, high-quality source with a large weight is repeated many times, a huge source with a small weight is not even read once. GPT-3's table showed exactly this: about 0.44 epochs of filtered Common Crawl against 3.4 epochs of Wikipedia (Brown et al., 2020).

For many languages or domains of very different sizes, a common scheme is **temperature sampling**: sample source $i$ with probability proportional to $n_i^{\alpha}$, where $n_i$ is its size. $\alpha = 1$ is proportional sampling, $\alpha = 0$ is uniform, and values in between upweight small sources without letting them dominate.

```python
def temperature_weights(sizes, alpha):
    w = np.asarray(sizes, dtype=float) ** alpha
    return w / w.sum()


def epochs_per_source(sizes, weights, total_tokens):
    return np.asarray(weights) * total_tokens / np.asarray(sizes, dtype=float)


sizes_tokens = [1000e9, 100e9, 10e9]                      # a big, a medium and a small source
assert np.allclose(temperature_weights(sizes_tokens, 1.0), [1000 / 1110, 100 / 1110, 10 / 1110])
assert np.allclose(temperature_weights(sizes_tokens, 0.0), [1 / 3] * 3)
w_mid = temperature_weights(sizes_tokens, 0.3)
assert w_mid[2] > 10 / 1110 and w_mid[0] > w_mid[1] > w_mid[2]   # small source upweighted, order kept
ep = epochs_per_source(sizes_tokens, w_mid, total_tokens=500e9)
assert ep[0] < 1 and ep[2] > 5                                   # the small source is repeated many times
```

Choosing weights by hand is expensive: every candidate mixture needs a training run. Methods learn them instead. DoReMi trains a small 280M-parameter proxy model with a minimax objective (Group DRO) over domains to produce weights, then trains the large model on the reweighted data; on The Pile it reached the baseline's downstream accuracy with 2.6 times fewer steps (Xie et al., 2023). Simpler practice is to run many small ablation models on candidate mixtures and extrapolate.

### Curricula and annealing

The mixture does not have to be constant. The most widely used schedule is **annealing**: in the final phase of training, as the learning rate decays to zero, the mixture is shifted toward the highest-quality sources (math, code, curated text). Llama 3 describes upsampling very high-quality sources during annealing at the end of pretraining (Llama Team, 2024). The intuition is that a low learning rate at the end makes the model settle on whatever it sees last, so the end of training is the best place for the best data. Annealing runs on small models are also used as a cheap way to measure the value of a new dataset.

Fuller curricula (easy to hard, short to long) are common for one dimension: **sequence length**. Most models are pretrained at a moderate context length and extended to long contexts in a final stage, together with the position-encoding changes in [Modern LLM architectures](./modern-architectures).

## How tokenization interacts with the data

[Tokenization, pretraining and scaling](./tokenization-and-pretraining) covered how BPE works. Three interactions with the data pipeline are easy to miss:

- **The tokenizer is trained on a sample of the mixture.** Languages and domains that are rare in that sample get poor merges and need more tokens per word. The same text translated into different languages can differ in token count by up to 15 times (Petrov et al., 2023), which means higher cost, more latency and less effective context for those languages, and fewer training examples per token budget.
- **Budgets are in tokens, but filters run on text.** Changing the tokenizer changes how many tokens a corpus is "worth" and therefore how many epochs a mixture weight implies.
- **Byte-level fallback hides inflation.** In byte-level BPE every string is encodable, but scripts whose characters take more UTF-8 bytes start from longer sequences before any merge applies.

```python
def utf8_bytes_per_char(text):
    return len(text.encode("utf-8")) / len(text)


assert utf8_bytes_per_char("language model") == 1.0         # ASCII: 1 byte per character
assert utf8_bytes_per_char("язык") == 2.0                    # Cyrillic: 2
assert utf8_bytes_per_char("भाषा") == 3.0                    # Devanagari: 3
assert utf8_bytes_per_char("语言模型") == 3.0                 # Chinese: 3
```

## Synthetic data

Not all pretraining text is written by people. **Synthetic data** is text generated by another model: rewrites of web pages into cleaner prose, generated textbooks and exercises, translated text, or step-by-step solutions to problems.

The best-known demonstration is phi-1 (Gunasekar et al., 2023): a 1.3B-parameter code model trained on about 6B tokens of web data filtered for "textbook quality" plus about 1B tokens of textbooks and exercises generated with GPT-3.5, reaching 50.6% pass@1 on HumanEval. The lesson the authors drew is that data quality can substitute for a lot of scale.

Why it helps: a strong model can produce text that is denser, better organized and more varied in format than typical web text, and it can target exactly the skills a corpus lacks. **Distillation** is the same idea from the other end: train a smaller model on a larger model's outputs or probability distributions ([Fine-tuning](./fine-tuning) covers it in post-training).

The risks:

- **Errors are inherited and repeated.** A wrong fact in generated text is written fluently and confidently, and generation can repeat it thousands of times.
- **Narrowing.** Generated text is less diverse than human text: fewer rare words, styles and viewpoints. Shumailov et al. (2023) showed that models trained recursively on the outputs of earlier models lose the tails of the original distribution, a process they call **model collapse**. The practical rule that follows is to mix synthetic data with real data rather than replace it.
- **Hidden contamination.** A generator that saw a benchmark can reproduce its items or close paraphrases, which n-gram checks will miss.
- **Terms of use.** Some model providers' terms restrict using their outputs to train competing models.
- **The web itself is filling with model-generated text,** so "human data" crawled today is increasingly synthetic whether you intended it or not.

Building instruction data this way is covered in [Fine-tuning](./fine-tuning#building-sft-data).

## Running out of data: repetition and scaling

The Chinchilla rule from [Tokenization, pretraining and scaling](./tokenization-and-pretraining) says data should grow with model size. High-quality text, however, is finite, and aggressive filtering makes it more so. What happens when you must repeat data?

Muennighoff et al. (2023) trained hundreds of models with repeated data. Their findings: up to about **4 epochs** of repeated data are almost as good as fresh data (an 8.7B model trained for 4 epochs ended with only 0.5% higher validation loss than one trained on unique data), meaningful gains continue to around 16 epochs, and beyond that additional repetition is nearly worthless. They capture this with an **effective data** formula, where $U$ unique tokens repeated $R$ extra times are worth

$$
D' = U + U R^{*} \left(1 - e^{-R / R^{*}}\right), \qquad R^{*} \approx 15 .
$$

The first repetition is worth almost a full fresh copy; each later one is worth less, and the total can never exceed $(1 + R^{*})\,U$.

```python
def effective_tokens(unique, repeats, r_star=15.0):
    """Effective data from Muennighoff et al. (2023): repeats = epochs - 1."""
    return unique + unique * r_star * (1 - np.exp(-repeats / r_star))


U = 100e9
assert effective_tokens(U, 0) == U
assert 0.92 < effective_tokens(U, 3) / (4 * U) < 0.94           # 4 epochs: about 93% as good as fresh data
assert 0.64 < effective_tokens(U, 15) / (16 * U) < 0.67         # 16 epochs: about two thirds
assert effective_tokens(U, 1000) <= 16 * U                      # never worth more than (1 + R*) U
```

This interacts with filtering. A strict filter keeps better data but less of it, forcing more repetition; a lenient one keeps more unique tokens of lower quality. The best filter for a 1T-token run can be the wrong one for a 15T-token run. The same paper reports experiments with adding code data and relaxing filters as ways to stretch a fixed amount of text.

## Licensing and ethics, briefly

- **Copyright.** Web pages, books and code are mostly copyrighted. Whether training on them is permitted (for example under fair use in the United States) is being decided in courts and legislatures, differs by country, and was unsettled when this chapter was written. Code licenses add conditions such as attribution.
- **Consent and opt-outs.** Websites signal preferences through robots.txt and terms of service. Longpre et al. (2024) audited 14,000 web domains behind C4, RefinedWeb and Dolma and found restrictions rising fast: within one year about 5% of C4's tokens, and 28% or more of its most actively maintained critical sources, became fully restricted for AI crawling, and 45% of C4 was restricted by terms of service.
- **Privacy.** PII filtering is imperfect, and memorization is real. Deduplication and PII masking reduce the risk; they do not remove it.
- **Representation.** Every filter decides whose writing counts as "quality". Language ID, toxicity classifiers and quality classifiers all have measurably worse behaviour on some dialects and languages, and the resulting model inherits those choices.
- **Documentation.** Publishing what went into a corpus, as the FineWeb, Dolma and Pile papers did, is what makes all of the above auditable.

## Common traps

- **Using raw web text because "the model will figure it out".** Filtering and deduplication change results at every scale studied; RefinedWeb and FineWeb exist because careful processing of web data beats curated mixtures of unprocessed sources.
- **Assuming more deduplication is always better.** FineWeb's global-versus-per-snapshot result shows that a dedup policy can remove good data and keep bad data.
- **Treating n-gram decontamination as proof of a clean benchmark.** It catches copies, not paraphrases, translations or solutions.
- **Judging a filter by how much it removes.** Judge it by training small models on the filtered data and evaluating them on a broad, held-out suite.
- **Forgetting that a quality classifier encodes its labeler's taste.** Check what it removes, not only what it keeps.
- **Mixing weights by data size alone.** Proportional sampling lets the biggest source dominate and starves small, valuable ones; check the epochs each source will get.
- **Counting tokens with the wrong tokenizer.** A corpus's size in tokens depends on the tokenizer that will train on it.
- **Replacing real data with synthetic data.** Use it to add what is missing, and keep real data in the mix.

## Explain it simply

Training a language model is like raising a voracious reader who will read anything you put on the shelf. Pretraining data is the job of stocking that shelf. You start with the whole internet, which is mostly junk mail, menus, adverts and thousands of photocopies of the same pages. So you cut out the actual articles from each page, keep the languages you want, throw away pages that look like spam using some rules of thumb and a trained judge, remove the photocopies, black out people's phone numbers and emails, and make sure the exam papers you will test the reader on are not already on the shelf. Then you decide how much of each kind of book the reader gets: some textbooks read several times, the general web read once, and the very best material saved for the end. Finding photocopies is the clever part: instead of comparing every page with every other page, you give each page a short fingerprint that is likely to match for near-identical pages, and only compare pages whose fingerprints collide.

## Practice questions

1. Why do many pipelines extract text from WARC files themselves instead of using Common Crawl's WET text?
2. Why is language identification usually done with character n-grams rather than word features?
3. Give two heuristic filters and one kind of legitimate text each would wrongly remove.
4. Describe how FineWeb-Edu's classifier was built. Why use an LLM to label only a sample?
5. Prove that the probability two sets have the same minimum hash under a random hash function equals their Jaccard similarity.
6. With LSH using $b$ bands of $r$ rows, what is the probability that two documents with Jaccard similarity $s$ become a candidate pair? Where is the threshold for $b = 20$, $r = 5$?
7. What did FineWeb find when it deduplicated across all crawls at once rather than per crawl, and what explanation did it give?
8. How did GPT-3's contamination analysis define a "dirty" example, and what can n-gram overlap not detect?
9. A mixture gives a 10B-token source a 5% weight in a 1T-token run. How many epochs of that source does the model see?
10. According to Muennighoff et al. (2023), how valuable are 4 epochs of repeated data compared with fresh data, and what happens past about 16 epochs?
11. Name three risks of training on synthetic data.
12. Why can a tokenizer make the same pretraining corpus "cost" different amounts for different languages?

::: details Answers
1. FineWeb's ablations found that WET text keeps too much boilerplate such as menus and navigation, and that running a main-content extractor like trafilatura on the raw HTML produced better models.
2. Character n-grams are distinctive per language even in short, noisy text, need no language-specific tokenizer, and handle spelling variants and rare words; they are also extremely fast with a linear classifier.
3. For example: "most lines must end in punctuation" removes poetry and lists; "average word length within a range" removes code or text with many long technical terms; "few symbols" removes mathematics. Any rule tuned on English prose can remove other registers and languages.
4. Llama-3-70B-Instruct rated 460,000 sampled pages for educational value on a 0 to 5 scale; a small regression model on text embeddings was trained on those ratings and applied to all of FineWeb, keeping pages scoring 3 or more. An LLM is too expensive to run on trillions of tokens, so it labels a sample and a cheap model generalizes the labels.
5. Under a random ordering, each element of $A \cup B$ is equally likely to have the smallest hash. The two set minimums are equal exactly when that element is in $A \cap B$. So the probability is $\lvert A \cap B \rvert / \lvert A \cup B \rvert = J(A, B)$.
6. $1 - (1 - s^r)^b$. The threshold is about $(1/b)^{1/r} = (1/20)^{1/5} \approx 0.55$.
7. Global deduplication left only 4T tokens and trained no better than undeduplicated data, while per-crawl deduplication (20T tokens) matched RefinedWeb. In an old crawl, the documents that survived global dedup were of worse quality than those removed; the authors' hypothesis is that dedup mainly helps by removing huge duplicate clusters and that removing small clusters further can hurt.
8. An example was dirty if any of its $N$-grams (after removing punctuation, casing and whitespace differences, with $N$ from 8 to 13 depending on the benchmark) appeared in the training data. N-gram overlap misses paraphrases, translations, reformatted items and solutions posted without the question.
9. $0.05 \times 1\text{T} = 50$B tokens drawn from a 10B-token source, so 5 epochs.
10. Up to about 4 epochs are nearly as good as fresh data (their 8.7B model ended only 0.5% worse in validation loss). Gains continue more slowly to around 16 epochs; beyond that, extra repetition adds almost nothing.
11. Any three of: errors in generated text are repeated and learned; the data becomes less diverse and recursive training loses the tails of the distribution (model collapse); the generator can leak benchmark items as paraphrases; provider terms may restrict use; and the web is increasingly full of synthetic text whether you want it or not.
12. The tokenizer is trained mostly on the dominant languages, so other languages get fewer useful merges and need more tokens for the same content, and scripts with multi-byte UTF-8 characters start from longer byte sequences. More tokens per sentence means more compute per unit of content and less content per context window.
:::

## Further reading

- Penedo et al., [The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale](https://arxiv.org/abs/2406.17557) (2024). The most detailed public account of a web pipeline, with ablations for every step, plus FineWeb-Edu.
- Penedo et al., [The RefinedWeb Dataset for Falcon LLM](https://arxiv.org/abs/2306.01116) (2023); Soldaini et al., [Dolma: an Open Corpus of Three Trillion Tokens](https://arxiv.org/abs/2402.00159) (2024); Gao et al., [The Pile: An 800GB Dataset of Diverse Text for Language Modeling](https://arxiv.org/abs/2101.00027) (2020).
- Li et al., [DataComp-LM: In search of the next generation of training sets for language models](https://arxiv.org/abs/2406.11794) (2024).
- Wenzek et al., [CCNet: Extracting High Quality Monolingual Datasets from Web Crawl Data](https://arxiv.org/abs/1911.00359) (2019); Joulin et al., [Bag of Tricks for Efficient Text Classification](https://arxiv.org/abs/1607.01759) (2016), the fastText classifier.
- Barbaresi, [Trafilatura: A Web Scraping Library and Command-Line Tool for Text Discovery and Extraction](https://aclanthology.org/2021.acl-demo.15) (ACL 2021).
- Common Crawl, [Web archiving file formats explained](https://www.commoncrawl.org/blog/web-archiving-file-formats-explained). WARC, WET and WAT.
- Lee et al., [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499) (2021); Carlini et al., [Quantifying Memorization Across Neural Language Models](https://arxiv.org/abs/2202.07646) (2022).
- Jure Leskovec, CS246 Mining Massive Datasets, [lecture slides on shingling, MinHash and LSH](https://snap.stanford.edu/class/cs246-2024/WWW/slides/03-lsh.pdf) (Stanford). Free.
- Brown et al., [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) (2020), Appendix C for the contamination method; Oren et al., [Proving Test Set Contamination in Black Box Language Models](https://arxiv.org/abs/2310.17623) (2023); Shi et al., [Detecting Pretraining Data from Large Language Models](https://arxiv.org/abs/2310.16789) (2023).
- Xie et al., [DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining](https://arxiv.org/abs/2305.10429) (2023); Llama Team, [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) (2024), sections on data mix and annealing.
- Muennighoff et al., [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264) (2023).
- Gunasekar et al., [Textbooks Are All You Need](https://arxiv.org/abs/2306.11644) (2023); Shumailov et al., [The Curse of Recursion: Training on Generated Data Makes Models Forget](https://arxiv.org/abs/2305.17493) (2023).
- Petrov et al., [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425) (2023).
- Longpre et al., [Consent in Crisis: The Rapid Decline of the AI Data Commons](https://arxiv.org/abs/2407.14933) (2024).
- Stanford CS336, [Language Modeling from Scratch](https://cs336.stanford.edu), lectures on data. Free lecture materials.
