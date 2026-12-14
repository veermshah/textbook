---
title: "Vision-language models"
description: "How a vision encoder is wired into a language model: image tokens, projectors, resamplers, cross-attention, training stages, hallucination, evaluation and cost."
reviewed: "2026-12-13"
---

# Vision-language models

A **vision-language model (VLM)** is a language model that also accepts images. A vision encoder turns each picture into a sequence of vectors, a small connector hands those vectors to the language model, and the language model writes text about what it was shown, one token at a time.

## Where this fits

[Vision transformers and CLIP](./vision-transformers-and-clip) ended with two tools: a ViT that turns an image into a grid of patch vectors, and CLIP, which trains an image encoder and a text encoder to agree. [Transformers in detail](../llms/transformers) built the decoder-only language model that predicts the next token. This chapter joins the two. The questions are practical ones:

- How does a picture become something a language model can read, and how many tokens does it cost?
- What are the ways of wiring the vision encoder to the language model, and what does each one trade away?
- How is such a model trained when both halves were pretrained separately?
- What do these models get wrong, how is that measured, and what does serving them cost?

You need patches and CLIP from the previous chapter, attention and the causal mask from [Transformers in detail](../llms/transformers), and it helps to have read [Fine-tuning](../llms/fine-tuning) and [Prefill, decode and the KV cache](../inference-serving/prefill-and-decode). The idea that a pretrained encoder produces reusable features is developed in [Representation learning](../deep-learning/representation-learning).

The field releases new models constantly, so this chapter describes design families and names a few well-documented papers as examples of each. The families change far more slowly than the leaderboards.

## From matching to talking

CLIP is a **dual encoder**: one network per modality, each producing a single vector, compared with a dot product. That design is excellent for retrieval and zero-shot classification, and it has three hard limits.

1. **It cannot generate.** CLIP scores a (picture, sentence) pair. To caption an image with it you would have to propose every possible sentence and score each one. There is no mechanism that writes.
2. **It cannot reason over the image.** "How many people are wearing helmets, and is that more than half?" needs several steps: find people, check each, count, compare. A single dot product between two fixed vectors has no room for steps, and the image and the question never interact before the final comparison.
3. **It loses fine detail.** The whole image is squeezed into one vector trained only to say whether a caption fits overall. A serial number on a label, or which of two cups is on the left, is mostly gone by then.

A VLM keeps the vision encoder and replaces the other half. Instead of a text encoder that outputs one vector, it uses a full generative language model, and instead of one image vector it passes along the whole grid of patch features. The model then defines a probability distribution over text given an image and a text prefix:

$$
p(y_1, \dots, y_T \mid \text{image}, \text{prompt}) = \prod_{t=1}^{T} p(y_t \mid \text{image}, \text{prompt}, y_1, \dots, y_{t-1})
$$

This is exactly the language-model factorization with extra conditioning. Everything the language model can already do with text (follow instructions, answer in a format, reason step by step, use what it knows about the world) becomes available for questions about a picture, provided the picture reaches it in a usable form. Most of the chapter is about that proviso.

## Images as tokens

### The vision encoder

The vision encoder is almost always a ViT that was pretrained with an image-text objective, because such encoders already produce features that line up with language. Two styles are common:

- **CLIP style**: the softmax contrastive loss from the previous chapter.
- **SigLIP style** (Zhai, Mustafa, Kolesnikov and Beyer, 2023): the same two-encoder setup trained with a sigmoid loss that treats every image-text pair as its own yes or no question, so the loss does not need to normalize over the whole batch.

A VLM uses the encoder differently from CLIP itself. CLIP reads one pooled vector. A VLM takes the **patch features**: one vector per patch from a late layer, in row-major order (left to right, top to bottom). BLIP-2, described below, drops the encoder's last layer and reads the one before it, and LLaVA tried both; the very last layer is specialized toward the pooled contrastive output, so an earlier one can keep more local detail. The result is a sequence of $N$ vectors of width $d_v$, where $N$ is the number of patches.

### How many tokens an image costs

With patch size $P$ and an $H \times W$ image, $N = (H/P)(W/P)$. If the connector passes every patch through, that is also how many positions the image takes in the language model's context.

```python
import numpy as np


def image_tokens(height, width, patch):
    """Number of patch tokens for one image with no compression."""
    assert height % patch == 0 and width % patch == 0
    return (height // patch) * (width // patch)


assert image_tokens(224, 224, 16) == 196
assert image_tokens(224, 224, 14) == 256
assert image_tokens(336, 336, 14) == 576      # a 24 x 24 grid
assert image_tokens(448, 448, 14) == 1024     # a 32 x 32 grid
# Doubling the side length at a fixed patch size quadruples the tokens.
assert image_tokens(672, 672, 14) == 4 * image_tokens(336, 336, 14)
```

To put 576 in perspective, it is roughly the token count of a page of English text. A single small image costs the language model as much as reading a page, and the cost of everything after it in the sequence grows too, because every later token attends over those positions.

### Resolution versus token budget

Why not just keep images small? Because detail that is not in the pixels cannot be recovered by any amount of language modeling. Take a scanned page with 50 lines of text.

- Resized to 336 pixels tall, each line gets under 7 pixels of height, spacing included. One 14-pixel patch covers two full lines of text. The characters are a smear.
- At 1344 pixels tall, each line gets about 27 pixels, so a line spans roughly two patches. Now the letters are legible, at a cost of $(1344/14)^2 = 9216$ tokens if the page is square and nothing is compressed.

So the three quantities are locked together: **tokens = pixels / patch area**. More resolution means quadratically more tokens; fewer tokens means either fewer pixels or some form of compression. Photographs of everyday scenes tolerate low resolution. Documents, charts, screenshots and small distant objects do not.

There is a second obstacle. A ViT is trained at one resolution, with position embeddings for one grid size. Feeding it a much larger image means interpolating those embeddings and running it outside its training distribution, and the encoder's own attention cost rises with the square of its token count.

### Tiling: any-resolution input

The common workaround keeps the encoder at its native resolution and cuts the image up instead:

1. Choose a grid of tiles (for example 2 by 2, or 1 by 3) that matches the image's aspect ratio.
2. Resize the image to fill that grid and cut it into tiles of the encoder's native size.
3. Also resize the **whole** image down to one tile, a thumbnail that carries global layout.
4. Encode every tile and the thumbnail independently, and concatenate their tokens.

The thumbnail matters because a tile on its own lacks context: a cropped corner of a chart is hard to interpret without the low-resolution overview. The LLaVA-1.5 paper describes this split-plus-downsampled-overview scheme for its high-resolution variant, and its successor's release notes list the allowed grids as 2 by 2, 1 by 2, 1 by 3, 1 by 4 and their transposes over 336-pixel tiles. InternVL 1.5 (Chen et al., 2024) uses 448-pixel tiles, between 1 and 12 of them in training, plus a thumbnail.

```python
def choose_grid(height, width, grids, tile):
    """Pick (rows, cols) that keeps the most real image detail, then wastes the least canvas.

    A simplified version of the selection rule used by any-resolution schemes.
    """
    best_key, best_grid = None, None
    for rows, cols in grids:
        canvas_h, canvas_w = rows * tile, cols * tile
        scale = min(canvas_h / height, canvas_w / width, 1.0)   # no credit for upsampling
        kept = scale * scale * height * width                   # image pixels that survive
        wasted = canvas_h * canvas_w - kept                     # padding or stretched area
        key = (-kept, wasted)
        if best_key is None or key < best_key:
            best_key, best_grid = key, (rows, cols)
    return best_grid


def tiled_tokens(grid, tokens_per_tile, thumbnail=True):
    rows, cols = grid
    return (rows * cols + (1 if thumbnail else 0)) * tokens_per_tile


GRIDS = [(2, 2), (1, 2), (2, 1), (1, 3), (3, 1), (1, 4), (4, 1)]
assert choose_grid(600, 2400, GRIDS, 336) == (1, 4)     # a wide banner gets a 1 x 4 strip
assert choose_grid(2000, 500, GRIDS, 336) == (4, 1)     # a tall receipt gets a 4 x 1 column
assert choose_grid(1000, 1000, GRIDS, 336) == (2, 2)    # a square photo gets 2 x 2
# 2 x 2 tiles of 576 tokens plus a thumbnail: five encoder passes, 2880 tokens before any trimming.
assert tiled_tokens((2, 2), 576) == 2880
```

Tiling has costs of its own. Objects are cut by tile borders, the encoder never sees two tiles together (only the language model can connect them), and the token count now depends on the image, which makes latency and price vary from request to request.

### Token compression

Because tokens are the scarce resource, most recent designs shrink the patch sequence before the language model sees it. There are three main ways, in increasing order of machinery.

**2D pooling.** Reshape the sequence back into its grid and average every $s \times s$ block. Cheap, no parameters, and it throws away whatever distinguished the patches inside a block.

**Pixel shuffle (space to depth).** Take the same $s \times s$ blocks, but concatenate the vectors instead of averaging them. A grid of $h \times w$ vectors of width $d$ becomes $(h/s) \times (w/s)$ vectors of width $s^2 d$. Nothing is lost at this step: it is a pure rearrangement. The projector that follows then learns how to squeeze the wider vector into the language model's width. InternVL 1.5 does this with $s = 2$, taking a 448-pixel tile from 1,024 patch vectors to 256 tokens.

**A learned resampler.** A small attention module with a fixed number of query vectors reads the patches and emits that fixed number of tokens. This is a connector design in its own right and is covered in the next section.

```python
def pool_tokens(tokens, grid, s):
    """Average each s x s block of a (h*w, d) patch sequence. Returns (h*w / s^2, d)."""
    h, w = grid
    d = tokens.shape[1]
    blocks = tokens.reshape(h // s, s, w // s, s, d)
    return blocks.mean(axis=(1, 3)).reshape(-1, d)


def pixel_unshuffle(tokens, grid, s):
    """Concatenate each s x s block along the feature axis. Returns (h*w / s^2, s*s*d)."""
    h, w = grid
    d = tokens.shape[1]
    blocks = tokens.reshape(h // s, s, w // s, s, d).transpose(0, 2, 1, 3, 4)
    return blocks.reshape((h // s) * (w // s), s * s * d)


def test_token_compression():
    rng = np.random.default_rng(0)
    patches = rng.normal(size=(32 * 32, 8))                  # a 448 px tile at patch 14: 1024 vectors
    pooled = pool_tokens(patches, (32, 32), 2)
    stacked = pixel_unshuffle(patches, (32, 32), 2)
    assert pooled.shape == (256, 8) and stacked.shape == (256, 32)
    # Pixel unshuffle only rearranges: every input number is still present.
    assert np.allclose(np.sort(stacked.ravel()), np.sort(patches.ravel()))
    # Pooling is what you get by averaging the four vectors that unshuffle kept side by side.
    assert np.allclose(pooled, stacked.reshape(256, 4, 8).mean(axis=1))
    # The first output token covers the top-left 2 x 2 block of the grid.
    block = np.concatenate([patches[0], patches[1], patches[32], patches[33]])
    assert np.allclose(stacked[0], block)
    # Token budgets with a thumbnail, at 256 tokens per tile:
    assert tiled_tokens((3, 4), 256) == 3328                 # 12 tiles + 1
    assert tiled_tokens((5, 8), 256) == 10496                # 40 tiles + 1
```

Compression is not free. A 4 to 1 reduction applied to a page of small print can undo the benefit of the higher resolution that produced the tokens in the first place. The right ratio depends on the task: scene description tolerates aggressive pooling, dense text does not.

## Connecting vision to language

The vision encoder outputs vectors of width $d_v$ in its own feature space. The language model expects vectors of width $d$ in its token-embedding space, or else needs some other entry point. The **connector** bridges that gap. Four designs cover nearly everything in use.

### Design 1: a projector into the embedding space

The simplest idea turned out to work very well. A language model's first step is a table lookup that turns each token id into a vector of width $d$. Nothing downstream checks that an input vector came from that table. So train a small function that maps each patch feature to a vector of width $d$, and splice the results into the input sequence where the image belongs. From the language model's point of view an image is a run of "words" that happen not to be in its vocabulary.

- **LLaVA** (Liu, Li, Wu and Lee, 2023) connected a CLIP ViT-L/14 encoder to the Vicuna language model with a single linear layer: $H_v = W Z_v$.
- **LLaVA-1.5** (Liu, Li, Li and Lee, 2023) replaced the linear layer with a two-layer MLP and moved to 336-pixel input.

<figure>
<svg viewBox="0 0 360 328" width="360" role="img" aria-label="Projector pipeline. An image is cut into patches and goes into a vision encoder. The encoder outputs N patch features. A projector maps them to N image tokens of the language model's width. The image tokens are placed between text tokens in one sequence, which goes into the language model, which outputs the next text token.">
  <defs><marker id="vlm-a1" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="currentColor" fill-opacity="0.3">
    <rect x="86" y="194" width="34" height="28"/><rect x="124" y="194" width="34" height="28"/><rect x="162" y="194" width="34" height="28"/><rect x="200" y="194" width="34" height="28"/><rect x="238" y="194" width="34" height="28"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M150 8 h60 M150 28 h60 M150 48 h60 M150 68 h60 M150 8 v60 M170 8 v60 M190 8 v60 M210 8 v60" stroke-width="1"/>
    <rect x="100" y="90" width="160" height="30"/>
    <rect x="100" y="142" width="160" height="30"/>
    <rect x="10" y="194" width="34" height="28"/><rect x="48" y="194" width="34" height="28"/>
    <rect x="86" y="194" width="34" height="28"/><rect x="124" y="194" width="34" height="28"/><rect x="162" y="194" width="34" height="28"/><rect x="200" y="194" width="34" height="28"/><rect x="238" y="194" width="34" height="28"/>
    <rect x="276" y="194" width="34" height="28"/><rect x="314" y="194" width="34" height="28"/>
    <rect x="40" y="260" width="280" height="30"/>
    <path d="M180 70 L180 87 M180 122 L180 139 M180 174 L180 191 M180 244 L180 257 M180 292 L180 305" marker-end="url(#vlm-a1)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="222" y="42" text-anchor="start">image as patches</text>
    <text x="180" y="110">vision encoder (ViT)</text>
    <text x="190" y="135" text-anchor="start">N patch features</text>
    <text x="180" y="162">projector (linear or MLP)</text>
    <text x="190" y="187" text-anchor="start">N vectors, LLM width</text>
    <text x="46" y="238">text</text><text x="179" y="238">image tokens</text><text x="312" y="238">text</text>
    <text x="180" y="280">language model (decoder-only)</text>
    <text x="180" y="320">next text token</text>
  </g>
</svg>
<figcaption>The projector design. Patch features are mapped one for one into the language model's embedding width and placed in the input sequence between ordinary text embeddings (shaded: image positions). The language model itself is unchanged.</figcaption>
</figure>

```python
def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))


def mlp_projector(patch_features, w1, b1, w2, b2):
    """Two-layer MLP applied to every patch independently: (N, d_v) -> (N, d)."""
    return gelu(patch_features @ w1 + b1) @ w2 + b2


def splice_image(token_ids, embedding_table, image_tokens_, placeholder_id):
    """Look up text embeddings and replace the single placeholder position with the image tokens."""
    pieces = []
    for token_id in token_ids:
        if token_id == placeholder_id:
            pieces.append(image_tokens_)
        else:
            pieces.append(embedding_table[token_id][None, :])
    return np.concatenate(pieces, axis=0)


def test_projector_pipeline():
    rng = np.random.default_rng(1)
    d_v, d, vocab = 32, 48, 100
    patch_features = rng.normal(size=(576, d_v))             # what the vision encoder returned
    w1, b1 = rng.normal(size=(d_v, d)) * 0.1, np.zeros(d)
    w2, b2 = rng.normal(size=(d, d)) * 0.1, np.zeros(d)
    projected = mlp_projector(patch_features, w1, b1, w2, b2)
    assert projected.shape == (576, d)                       # one image token per patch, LLM width

    embedding_table = rng.normal(size=(vocab, d))
    IMAGE = 99                                               # id reserved as the image placeholder
    prompt = [5, 17, IMAGE, 8, 23, 42, 7]                    # "USER:", image, "What is on the table?"
    sequence = splice_image(prompt, embedding_table, projected, IMAGE)
    assert sequence.shape == (len(prompt) - 1 + 576, d)      # the placeholder expanded to 576 positions
    assert np.array_equal(sequence[1], embedding_table[17])  # text before the image is untouched
    assert np.array_equal(sequence[2:578], projected)        # then the image, in patch order
    assert np.array_equal(sequence[578], embedding_table[8])
    # The projector treats patches independently, so it cannot reduce or reorder them.
    shuffled = rng.permutation(576)
    assert np.allclose(mlp_projector(patch_features[shuffled], w1, b1, w2, b2), projected[shuffled])
```

**What it buys.** Almost nothing new has to be learned: a few million parameters. No information is discarded, since every patch arrives. All the mixing of image and question happens in the language model's ordinary self-attention, at every layer, so the model can look at whichever patches the question makes relevant. The language model needs no architectural change, which means every serving optimization built for text applies unchanged.

**What it costs.** Tokens. The image occupies $N$ positions in the context, and tiling multiplies that. This is why projector designs are the ones that lean on pooling and pixel shuffle.

### Design 2: a resampler with a fixed number of queries

The second design decides the token budget in advance. Create $K$ learned vectors called **queries** (they are parameters, the same for every image). Run cross-attention in which the queries ask and the patch features answer: each query computes attention weights over all $N$ patches and takes the weighted average of their values. The output is $K$ vectors no matter how large $N$ is.

Two well-known versions:

- **Flamingo's Perceiver resampler** (Alayrac et al., 2022) emits 64 visual tokens per image or video, whatever the input size.
- **BLIP-2's Q-Former** (Li, Li, Savarese and Hoi, 2023) is a small transformer with 32 learned queries. The queries attend to each other with self-attention and to the frozen image features with cross-attention in alternate blocks, and a final fully connected layer maps the 32 outputs to the language model's width, where they are prepended to the text as a soft prompt.

A lighter variant is a single cross-attention layer with more queries, as in Qwen-VL (Bai et al., 2023), which uses 256 queries and adds 2D position encodings inside the attention so that location is not lost.

```python
def softmax_rows(scores):
    scores = scores - scores.max(axis=1, keepdims=True)
    weights = np.exp(scores)
    return weights / weights.sum(axis=1, keepdims=True)


def resample(queries, patch_features, w_q, w_k, w_v):
    """One cross-attention step. K queries read N patches and return K vectors.

    Time O(K * N * d), memory O(K * N) for the attention weights.
    """
    q = queries @ w_q                                        # (K, d_k)
    k = patch_features @ w_k                                 # (N, d_k)
    v = patch_features @ w_v                                 # (N, d_out)
    weights = softmax_rows(q @ k.T / np.sqrt(q.shape[1]))    # (K, N): each query's view of the image
    return weights @ v, weights


def test_resampler_fixed_budget():
    rng = np.random.default_rng(2)
    d_v, d_k, d_out, num_queries = 32, 16, 48, 8
    queries = rng.normal(size=(num_queries, d_k))            # learned parameters, shared by all images
    w_q = rng.normal(size=(d_k, d_k))
    w_k = rng.normal(size=(d_v, d_k))
    w_v = rng.normal(size=(d_v, d_out))
    small = rng.normal(size=(196, d_v))
    large = rng.normal(size=(2880, d_v))
    out_small, weights = resample(queries, small, w_q, w_k, w_v)
    out_large, _ = resample(queries, large, w_q, w_k, w_v)
    assert out_small.shape == out_large.shape == (num_queries, d_out)   # same budget for any image size
    assert np.allclose(weights.sum(axis=1), 1.0)             # each output is a weighted average of patches
    # Cross-attention ignores the order of the patches. Position has to be inside the features already.
    order = rng.permutation(196)
    out_shuffled, _ = resample(queries, small[order], w_q, w_k, w_v)
    assert np.allclose(out_shuffled, out_small)
```

**What it buys.** A constant, small image cost: 32 or 64 tokens instead of hundreds or thousands. That makes many images, and video, affordable.

**What it costs.** A bottleneck that is chosen before the question is known. The queries are the same for every image and (in the basic form) never see the user's prompt, so they must guess what will matter. General content survives; a specific small detail often does not, and spatial layout is harder to keep because each output is an average over the whole image. The resampler is also a new module trained from scratch, which needs more paired data than a linear layer does. BLIP-2 spends a whole first training stage teaching the Q-Former to extract text-relevant features (with contrastive, matching and captioning objectives) before it is ever attached to a language model.

### Design 3: gated cross-attention inside the language model

The first two designs put the image **in the input sequence**. The third leaves the input as text only and gives the language model a side door. New cross-attention layers are inserted between the existing blocks of a frozen language model. In those layers, text positions are the queries and the visual tokens are the keys and values. The image never occupies positions in the context window.

Inserting randomly initialized layers into a pretrained network would wreck it at step zero, since every block downstream suddenly receives noise. Flamingo's fix is a **gate**. The output of each new layer is multiplied by $\tanh(\alpha)$ before it joins the residual stream, where $\alpha$ is a learned scalar that starts at 0:

$$
h \leftarrow h + \tanh(\alpha) \cdot \operatorname{CrossAttn}(h, \text{visual tokens})
$$

At initialization $\tanh(0) = 0$, so the modified network computes exactly what the original language model did. Training then opens each gate as far as it finds useful.

```python
def gated_cross_attention(hidden, visual_tokens, alpha, w_q, w_k, w_v):
    """Text positions (queries) read visual tokens (keys, values); a tanh gate scales the update."""
    update, _ = resample(hidden, visual_tokens, w_q, w_k, w_v)
    return hidden + np.tanh(alpha) * update


def test_gate_starts_closed():
    rng = np.random.default_rng(3)
    d = 24
    hidden = rng.normal(size=(10, d))                        # 10 text positions inside the LLM
    visual = rng.normal(size=(64, d))                        # 64 tokens from a resampler
    w_q, w_k, w_v = (rng.normal(size=(d, d)) for _ in range(3))
    at_init = gated_cross_attention(hidden, visual, 0.0, w_q, w_k, w_v)
    assert np.array_equal(at_init, hidden)                   # alpha = 0: the frozen LLM is unchanged
    opened = gated_cross_attention(hidden, visual, 0.5, w_q, w_k, w_v)
    assert not np.allclose(opened, hidden)                   # once the gate opens, vision flows in
    assert opened.shape == hidden.shape                      # and the sequence is no longer than before
```

Flamingo froze both the vision encoder and the language model, trained only the resampler and the new layers, and placed a gated layer every few blocks. Each text token attends to the visual tokens of the image that most recently precedes it, which is how the model handles documents with pictures interleaved in text.

**What it buys.** The context window holds only text, so many images do not crowd it out. The frozen language model keeps its text abilities exactly, by construction. Visual information is injected at many depths.

**What it costs.** New layers at many depths add up to a large number of new parameters that must be trained from scratch, which takes far more data than a projector. The model is no longer a stock language model, so serving stacks need to support the extra layers. And the image is only visible through those layers, whereas in the projector design every self-attention layer can read the image tokens directly.

<figure>
<svg viewBox="0 0 360 300" width="360" role="img" aria-label="Three connector designs stacked. In design a, a vision transformer feeds an MLP, which sends N tokens into the language model's input sequence. In design b, a vision transformer feeds a resampler with K learned queries, which sends K tokens into the input sequence. In design c, a resampler feeds visual tokens as keys and values into gated cross-attention layers inside a frozen language model.">
  <defs><marker id="vlm-a2" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="30" width="50" height="30"/><rect x="80" y="30" width="50" height="30"/><rect x="250" y="30" width="100" height="30"/>
    <path d="M62 45 L77 45 M132 45 L247 45" marker-end="url(#vlm-a2)"/>
    <rect x="10" y="130" width="50" height="30"/><rect x="80" y="130" width="90" height="30"/><rect x="250" y="130" width="100" height="30"/>
    <path d="M62 145 L77 145 M172 145 L247 145" marker-end="url(#vlm-a2)"/>
    <rect x="10" y="238" width="50" height="30"/><rect x="80" y="238" width="90" height="30"/><rect x="236" y="222" width="114" height="68"/>
    <rect x="244" y="252" width="98" height="28" stroke-dasharray="4 3"/>
    <path d="M62 253 L77 253 M172 266 L241 266" marker-end="url(#vlm-a2)"/>
    <path d="M10 96 H350 M10 196 H350" stroke-width="0.5" stroke-dasharray="2 4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="10" y="18" text-anchor="start">(a) Projector</text>
    <text x="35" y="49">ViT</text><text x="105" y="49">MLP</text><text x="300" y="49">LLM</text>
    <text x="190" y="38">N tokens</text><text x="190" y="62">as input tokens</text>
    <text x="10" y="118" text-anchor="start">(b) Resampler or Q-Former</text>
    <text x="35" y="149">ViT</text><text x="125" y="149">resampler</text><text x="300" y="149">LLM</text>
    <text x="210" y="138">K tokens</text><text x="125" y="178">K learned queries</text><text x="270" y="178">as input tokens</text>
    <text x="10" y="216" text-anchor="start">(c) Gated cross-attention</text>
    <text x="35" y="257">ViT</text><text x="125" y="257">resampler</text>
    <text x="293" y="242">LLM (frozen)</text><text x="293" y="270">gated x-attn</text>
    <text x="204" y="258">visual</text>
  </g>
</svg>
<figcaption>Three ways to hand visual features to a language model. In (a) and (b) the image becomes positions in the input sequence: N of them (one per patch) or a fixed K. In (c) the input stays text only, and new gated cross-attention layers (dashed) inside the frozen model read the visual tokens.</figcaption>
</figure>

### Design 4: early fusion with discrete image tokens

The fourth design removes the separate vision encoder. An image **tokenizer** converts a picture into a sequence of integers, the way a text tokenizer does for a sentence. It is an autoencoder with a **vector-quantized** bottleneck: the encoder produces a grid of vectors, each vector is replaced by the index of its nearest entry in a learned **codebook**, and a decoder turns a grid of indices back into pixels. The same nearest-centroid idea appears as product quantization in [Retrieval and vector search](../llms/retrieval-and-vector-search).

Give those indices their own range of ids in the vocabulary and the transformer sees one stream of tokens, some text and some image, with one embedding table and one softmax. This is **early fusion**: the modalities share a representation from the first layer. Chameleon (Chameleon Team, Meta, 2024) is a documented example: its tokenizer turns a 512 by 512 image into 1,024 tokens drawn from a codebook of 8,192 entries.

```python
def quantize(vectors, codebook):
    """Replace each vector by the index of its nearest codebook entry. O(N * C * d) time."""
    distances = ((vectors[:, None, :] - codebook[None, :, :]) ** 2).sum(axis=2)
    return distances.argmin(axis=1)


def test_discrete_image_tokens():
    rng = np.random.default_rng(4)
    codebook = rng.normal(size=(64, 6))                      # 64 visual "words"
    latent_grid = rng.normal(size=(16, 6))                   # a 4 x 4 grid from the image encoder
    codes = quantize(latent_grid, codebook)
    assert codes.shape == (16,) and codes.min() >= 0 and codes.max() < 64
    # Quantizing is lossy in general, but codebook entries themselves round-trip exactly.
    assert np.array_equal(quantize(codebook[codes], codebook), codes)
    # One vocabulary: text ids come first, image codes are shifted past them.
    text_vocab = 1000
    stream = [12, 7, 431] + [text_vocab + int(c) for c in codes] + [88]
    assert all(t < text_vocab + 64 for t in stream)
    is_image = [t >= text_vocab for t in stream]
    assert sum(is_image) == 16
    # A 512 px image with a 16x downsampling tokenizer gives a 32 x 32 grid of codes.
    assert (512 // 16) ** 2 == 1024
```

**What it buys.** Because image tokens are in the output vocabulary, the model can **generate** them. Predict 1,024 image tokens, run the tokenizer's decoder, and you have a picture. One model, one loss, and text and images interleaved in any order on both input and output.

**What it costs.** Quantization is lossy, and the loss lands on fine detail. The Chameleon paper notes that its tokenizer struggles to reconstruct images containing a lot of text, which caps the model's ability on OCR-heavy tasks. The model cannot reuse a strong pretrained vision encoder or a pretrained text-only language model as they are, so it must learn vision largely from scratch, and the same paper reports that training on mixed modalities was unstable at scale and needed architectural changes to fix. Some newer systems mix approaches, with continuous features for understanding and discrete tokens for generation.

### Comparing the designs

| Design | Image cost in the context | What is newly trained | Main weakness |
|---|---|---|---|
| Projector (LLaVA) | One token per patch, hundreds to thousands | A linear layer or small MLP | Token count grows with resolution |
| Resampler (BLIP-2 Q-Former, Perceiver) | Fixed $K$, tens to a few hundred | A small transformer with learned queries | Fixed bottleneck loses fine and spatial detail |
| Gated cross-attention (Flamingo) | None: the image is outside the sequence | Cross-attention layers at many depths | Many new parameters, non-standard model |
| Early fusion (VQ tokens) | One discrete token per latent cell | The whole model, plus an image tokenizer | Lossy tokenizer, cannot reuse frozen parts |

In open models the projector family, with tiling and some token compression, became the most common choice. The reasons are simplicity and that it leaves the language model free to look at every patch. The other designs remain the right answer when their particular strength is what you need: a tiny fixed budget, an untouched language model, or image generation.

## Training

### The loss is still next-token prediction

A VLM is trained with the same objective as a language model: cross-entropy on the next text token. The image positions are inputs only. There is nothing to predict at an image position (in designs 1 to 3 the image vectors are not in the vocabulary), so those positions are excluded from the loss, and so are the user's turns. In LLaVA the loss is computed only on the assistant's answer tokens:

$$
L = - \sum_{t \in \text{answer}} \log p_\theta(y_t \mid \text{image tokens}, y_1, \dots, y_{t-1})
$$

```python
def masked_next_token_loss(logits, targets, loss_mask):
    """Mean cross-entropy over the positions where loss_mask is True."""
    logits = logits - logits.max(axis=1, keepdims=True)
    log_probs = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    picked = log_probs[np.arange(len(targets)), targets]
    return -picked[loss_mask].mean()


def test_loss_only_on_answer_tokens():
    rng = np.random.default_rng(5)
    vocab = 50
    # Layout: 2 prompt tokens, 6 image positions, 3 question tokens, 4 answer tokens.
    kinds = ["text"] * 2 + ["image"] * 6 + ["text"] * 3 + ["answer"] * 4
    loss_mask = np.array([k == "answer" for k in kinds])
    logits = rng.normal(size=(len(kinds), vocab))
    targets = rng.integers(0, vocab, size=len(kinds))        # targets at masked positions are ignored
    base = masked_next_token_loss(logits, targets, loss_mask)
    changed = logits.copy()
    changed[~loss_mask] += rng.normal(size=(int((~loss_mask).sum()), vocab))
    assert np.isclose(masked_next_token_loss(changed, targets, loss_mask), base)
    # A model that puts all its mass on the right answer tokens has near-zero loss.
    perfect = np.full((len(kinds), vocab), -30.0)
    perfect[np.arange(len(kinds)), targets] = 30.0
    assert masked_next_token_loss(perfect, targets, loss_mask) < 1e-6
    # Before training, uniform predictions cost log(vocab) per answer token.
    assert np.isclose(masked_next_token_loss(np.zeros((len(kinds), vocab)), targets, loss_mask), np.log(vocab))
```

The mask removes the loss at image positions, not the gradient through them. The answer tokens attend back to the image positions, so the error at an answer token flows through attention into the image vectors, through the connector, and (if it is unfrozen) into the vision encoder. That path is the only training signal the connector ever gets.

### Stage 1: alignment pretraining

Start with a pretrained vision encoder, a pretrained language model, and a connector full of random numbers. If everything were trained together from this point, the first gradient steps would be driven by a language model receiving noise where the image should be. Those large, uninformative gradients would flow into billions of carefully pretrained weights and damage them.

So the first stage freezes both big models and trains **only the connector**, on image-caption pairs: show the image, ask for a description, compute the loss on the caption. The task is deliberately simple, because the goal is narrow. The connector must learn to translate patch features into vectors the frozen language model can already interpret. LLaVA did this with about 595,000 image-caption pairs filtered from a web caption dataset, training nothing but the projection matrix.

This stage is cheap. The trainable parameters are tiny, no gradients are stored for the frozen weights (activations still have to be kept to backpropagate through the language model to the connector), and the vision encoder's outputs can be computed once and cached, since a frozen encoder gives the same features for the same image every time.

### Stage 2: instruction tuning

After stage 1 the model can roughly caption. It cannot yet hold a conversation about an image, follow a format instruction, read a table or point at an object, because captions never asked it to. The second stage trains on **visual instruction data**: an image, an instruction or question, and the desired response, in many task types.

Now the language model is unfrozen (fully, or through [LoRA](../llms/fine-tuning#parameter-efficient-fine-tuning-lora) adapters to save memory) and trained together with the connector. LLaVA's second stage kept the vision encoder frozen and updated the projection and the language model on 158,000 instruction examples.

<figure>
<svg viewBox="0 0 360 204" width="360" role="img" aria-label="Two training stages side by side. In stage 1, alignment, the language model and vision encoder are frozen and only the connector is trained, on image-caption pairs. In stage 2, instruction tuning, the connector and the language model are trained, on question answering, conversation, OCR and grounding data, with the vision encoder frozen or tuned. Both stages use next-token prediction on text.">
  <defs><marker id="vlm-a3" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="currentColor" fill-opacity="0.3">
    <rect x="10" y="76" width="160" height="32"/>
    <rect x="190" y="30" width="160" height="32"/><rect x="190" y="76" width="160" height="32"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="30" width="160" height="32" stroke-dasharray="5 4"/>
    <rect x="10" y="76" width="160" height="32"/>
    <rect x="10" y="122" width="160" height="32" stroke-dasharray="5 4"/>
    <rect x="190" y="30" width="160" height="32"/>
    <rect x="190" y="76" width="160" height="32"/>
    <rect x="190" y="122" width="160" height="32" stroke-dasharray="5 4"/>
    <path d="M90 121 L90 111 M90 75 L90 65 M270 121 L270 111 M270 75 L270 65" marker-end="url(#vlm-a3)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="90" y="18">Stage 1: alignment</text><text x="270" y="18">Stage 2: instruction tuning</text>
    <text x="90" y="50">LLM: frozen</text><text x="270" y="50">LLM: trained (or LoRA)</text>
    <text x="90" y="96">connector: trained</text><text x="270" y="96">connector: trained</text>
    <text x="90" y="142">vision encoder: frozen</text><text x="270" y="142">encoder: frozen or tuned</text>
    <text x="90" y="172">image-caption pairs</text><text x="270" y="172">VQA, chat, OCR, boxes</text>
    <text x="180" y="194">loss in both stages: next-token prediction on text</text>
  </g>
</svg>
<figcaption>The two-stage recipe. Shaded boxes are trained; dashed boxes are frozen. Stage 1 teaches only the connector to speak the language model's input language. Stage 2 teaches the whole system to follow instructions about images.</figcaption>
</figure>

### What to freeze, and why

Each component has a reason to stay frozen and a reason to be released.

- **Vision encoder.** Frozen, its features can be cached and its general visual knowledge is safe. But a contrastively trained encoder was optimized to say what an image is broadly about, not to preserve small text or exact positions. Unfreezing it late, with a small learning rate, lets the language loss pull those details through, at the price of more memory, no feature caching, and some risk of degrading the features if the data is narrow. Recipes differ: LLaVA keeps it frozen, while Qwen-VL trains the encoder and adapter in its first stage with the language model frozen, then unfreezes everything for a multi-task stage.
- **Language model.** Frozen, it cannot lose any text ability, which is the Flamingo and BLIP-2 position. Then all adaptation must fit in the connector, which limits how well the model learns new output behaviors such as emitting coordinates. Unfrozen, it adapts fully, but training only on image tasks can erode its text-only skills ([catastrophic forgetting](../llms/fine-tuning)), so text-only conversations are often mixed into the instruction data.
- **Connector.** Always trained. It is the only part that starts from nothing.

A third stage is common in practice: fine-tuning on one domain (medical images, a company's document types, a robot's camera), usually with LoRA.

### Where the data comes from

Training a VLM is mostly a data-engineering problem. The usual sources:

- **Web image-caption pairs.** Abundant and noisy: alt text often describes the page rather than the picture. Used for alignment. Many pipelines now replace the original alt text with long descriptions written by a stronger captioning model.
- **Interleaved web documents.** Pages with images in the flow of text, as Flamingo used, which teach multi-image context.
- **Existing annotated datasets, rewritten as instructions.** Question-answering sets, OCR sets, chart and diagram sets, and region description sets are converted into prompt and response form. LLaVA-1.5 added many of these, each with a short format instruction such as asking for a single word or phrase, which taught the model when to be brief.
- **Synthetic instruction data generated from annotations.** LLaVA's 158,000 examples were produced by a text-only language model that never saw the images. It was given each image's human-written captions and its object bounding boxes as text, and asked to write conversations, detailed descriptions and reasoning questions as if it could see the picture. This converts expensive human annotation into far more varied training text.
- **Rendered data for reading.** Text, tables, charts and web pages can be rendered from source, which gives perfect ground truth (the source itself) for OCR, chart-to-table and screenshot-to-code tasks.
- **Grounding data.** Phrases paired with boxes, from detection and referring-expression datasets, written in whatever coordinate format the model uses.

Synthetic data inherits the flaws of its generator. If the text-only model guessed at something the annotations did not cover, that guess becomes a training target, and the VLM is being taught to state things that are not in the image. This is one root of the hallucination problem below.

## What VLMs can and cannot do

### Reading: OCR and documents

Modern VLMs read text in images well when the text is large enough in tokens. They can transcribe, extract fields from a form, and answer questions that need both layout and content, without a separate OCR system. The limits follow from the token arithmetic above: small print needs high resolution, high resolution needs many tiles, and aggressive token compression undoes the gain. Long documents add a second problem, since a 50-page PDF at a few thousand tokens per page overflows most budgets, so document systems often retrieve the relevant pages first (see [Evaluation and RAG](../llms/evaluation-and-rag)). Errors also look different from classical OCR: a VLM may silently "correct" a misspelled name or an unusual number to something more likely, because it is a language model.

### Charts and diagrams

Reading a chart combines OCR (axis labels, legend), perception (which bar is taller, where a line crosses) and arithmetic. Models are usually better at the text parts than at estimating a value from a position, and results improve when the model is asked to first transcribe the underlying table and then reason over it in text.

### Counting and spatial relations

These are persistent weak points. Counting more than a handful of objects, judging left and right or in front and behind, and noticing whether two shapes touch all fail more often than a casual demo suggests. A study titled "Vision language models are blind" (Rahmanzadehgervi, Bolton, Taesiri and Nguyen, 2024) built seven tasks that are trivial for people, such as deciding whether two circles overlap or counting line intersections, and found strong commercial models doing poorly, especially when shapes were close together. Their probing experiments suggested the vision encoder held the needed information and the failure lay in turning it into the right answer.

Several causes combine. Contrastive pretraining rewards knowing what is in an image far more than how many or where. A patch grid has no explicit notion of an object, so counting requires the language model to keep track of which patches it has already accounted for. And language priors offer an easy shortcut: logos usually have a known number of rings, tables usually have four legs.

### Grounding and referring

**Grounding** means tying words to places: given "the red mug", output its bounding box. **Referring** is the reverse: given a box, describe what is in it. Since a VLM only emits tokens, a box must be written as tokens, and there are two conventions.

- **Coordinates as ordinary text.** Normalize the box to a fixed range and write the numbers. Shikra (Chen et al., 2023) does this with no extra vocabulary or detection head. Qwen-VL scales coordinates to integers from 0 to 999 and wraps them in special box markers.
- **Dedicated location tokens.** Divide each axis into bins and add one new token per bin. Kosmos-2 (Peng et al., 2023) writes a grounded phrase as a Markdown-style link whose target is a pair of location tokens.

Text coordinates need no vocabulary change but cost several tokens per number; location tokens are compact and unambiguous but need new embeddings to be trained. Either way the box is predicted by the same next-token loss as everything else.

```python
def box_to_text(box, width, height, bins=1000):
    """Write a pixel box (x0, y0, x1, y1) as integers in [0, bins), independent of image size."""
    x0, y0, x1, y1 = box
    scaled = [x0 / width, y0 / height, x1 / width, y1 / height]
    q = [min(bins - 1, int(v * bins)) for v in scaled]
    return f"({q[0]},{q[1]}),({q[2]},{q[3]})"


def text_to_box(text, width, height, bins=1000):
    numbers = [int(n) for n in text.replace("(", "").replace(")", "").split(",")]
    scale = [width, height, width, height]
    return tuple((n + 0.5) / bins * s for n, s in zip(numbers, scale))   # center of each bin


def iou(a, b):
    """Intersection over union of two (x0, y0, x1, y1) boxes."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union


def test_boxes_as_text():
    box = (120.0, 45.0, 610.0, 400.0)
    text = box_to_text(box, width=1280, height=720)
    assert text == "(93,62),(476,555)"
    recovered = text_to_box(text, width=1280, height=720)
    # Quantizing to 1000 bins moves each edge by at most half a bin: 0.64 px wide, 0.36 px tall here.
    assert all(abs(r - o) <= 0.5 * 1280 / 1000 for r, o in zip(recovered, box))
    assert iou(recovered, box) > 0.99
    # The same text describes the same region of a resized copy of the image.
    half = text_to_box(text, width=640, height=360)
    assert np.allclose(np.array(half) * 2, np.array(recovered))
```

Grounding is scored the way detection is, by [intersection over union](./cnns-detection-and-segmentation) against a reference box. It is also useful as a check on the model itself: an answer that comes with a box can be verified by looking at the box.

### Several images and video

Multiple images are handled by putting several runs of image tokens in the sequence, each marked so the model can tell them apart. The cost is linear in the number of images, which makes resamplers and pooling more attractive as the count grows.

A **video** is treated as a sequence of images. The standard recipe is:

1. **Sample frames**, either at a fixed rate (Flamingo sampled one frame per second) or a fixed number spread evenly over the clip.
2. **Encode each frame** with the image encoder, independently.
3. **Compress hard**, by pooling each frame to a small number of tokens or by resampling.
4. **Mark time**, with learned temporal embeddings or with timestamps written as text between frames.

```python
def video_tokens(seconds, fps_sampled, tokens_per_frame, pool=1):
    """Context cost of a clip: frames sampled, times tokens per frame after pool x pool pooling."""
    frames = int(seconds * fps_sampled)
    return frames * (tokens_per_frame // (pool * pool))


assert video_tokens(60, 1, 576) == 34_560                # one minute, one frame per second, no pooling
assert video_tokens(60, 1, 576, pool=2) == 8_640         # 2 x 2 pooling: 144 tokens per frame
assert video_tokens(3600, 1, 576, pool=2) == 518_400     # one hour still does not fit most contexts
assert video_tokens(3600, 1 / 10, 576, pool=3) == 23_040 # so sample every 10 s and pool harder
```

The budget is a three-way trade between **how often** you look (temporal resolution), **how sharply** (spatial tokens per frame) and **how long** the clip is. Sparse sampling misses brief events entirely: a model given one frame every ten seconds cannot see a two-second action that falls between samples. Independent per-frame encoding also discards motion, so questions about direction or speed must be inferred from differences between stills. Audio, when supported, is a separate input stream with its own encoder.

## Hallucination

A VLM **hallucinates** when it states something about the image that the image does not support. The best-studied form is **object hallucination**: mentioning an object that is not there. A photo of a kitchen is described as having a toaster on the counter when the counter is empty. Related forms are wrong attributes (the right object, the wrong color), wrong relations (the cup is under the table), and invented text.

### Why it happens

The model is a language model conditioned on visual evidence, and the two sources compete.

- **Language priors.** Kitchens usually have toasters. If the visual evidence is weak, the prior wins. This shortcut is old: an influential study of visual question answering (Goyal et al., 2017) showed that models of the time could score well while largely ignoring the image, and rebuilt the benchmark so that each question came with two similar images that have different answers.
- **Weak visual evidence.** Low resolution, heavy token compression or a lossy resampler can mean the detail is not in the tokens at all. The LLaVA-1.5 authors observed that hallucination dropped noticeably when input resolution was raised, and remarked that a model trained on detailed descriptions of images it cannot resolve learns to make details up.
- **Training targets that outrun the image.** Captions and synthetic conversations sometimes mention things that are not visible. The model learns that fluent, detailed, slightly speculative text is what is wanted.
- **Agreeableness.** Asked "Is there a dog in the image?", many models lean toward yes. Asked "What color is the dog?", they tend to accept the premise.
- **Drift during long outputs.** In a long description, each new token is conditioned on more and more of the model's own text and proportionally less on the image, so errors are more common late in a caption.

### How it is measured

**CHAIR** (Rohrbach, Hendricks, Burns, Darrell and Saenko, 2018) scores free-form captions on a dataset where the objects in each image are annotated. Extract every object word from the generated caption, map synonyms to a fixed category list, and compare with the ground truth. Two ratios come out:

- $\text{CHAIR}_i$ (per instance): hallucinated object mentions divided by all object mentions.
- $\text{CHAIR}_s$ (per sentence): captions with at least one hallucinated object divided by all captions.

**POPE** (Li, Du, Zhou, Wang, Zhao and Wen, 2023) avoids parsing captions by asking yes or no questions of the form "Is there a chair in the image?". Half the questions name an object that is present and half one that is absent. The absent objects are chosen in three ways of increasing difficulty: **random** objects, **popular** objects that are frequent in the dataset, and **adversarial** objects that often co-occur with what is actually in the image (asking about a fork when there is a plate). The report includes accuracy, precision, recall, F1 and the fraction of yes answers. The same authors point out why caption-based scores are fragile: CHAIR moves with the wording of the prompt and the length of the caption.

```python
def chair(captions_objects, truth_objects):
    """captions_objects[i]: objects mentioned in caption i. truth_objects[i]: objects really in image i."""
    mentions = hallucinated = bad_captions = 0
    for mentioned, truth in zip(captions_objects, truth_objects):
        wrong = [obj for obj in mentioned if obj not in truth]
        mentions += len(mentioned)
        hallucinated += len(wrong)
        bad_captions += 1 if wrong else 0
    return hallucinated / mentions, bad_captions / len(captions_objects)


def pope_report(answers, labels):
    """answers, labels: lists of booleans (True = 'yes, the object is there')."""
    tp = sum(a and l for a, l in zip(answers, labels))
    fp = sum(a and not l for a, l in zip(answers, labels))
    fn = sum((not a) and l for a, l in zip(answers, labels))
    tn = sum((not a) and (not l) for a, l in zip(answers, labels))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": (tp + tn) / len(labels), "precision": precision, "recall": recall,
            "f1": f1, "yes_ratio": (tp + fp) / len(labels)}


def test_hallucination_metrics():
    mentioned = [["person", "dog", "frisbee"], ["table", "toaster"], ["car"]]
    truth = [{"person", "dog"}, {"table", "cup"}, {"car", "tree"}]
    chair_i, chair_s = chair(mentioned, truth)
    assert np.isclose(chair_i, 2 / 6) and np.isclose(chair_s, 2 / 3)
    # CHAIR says nothing about what a caption left out: caption 3 omits the tree and is still "clean".

    labels = [True, False] * 50                              # balanced: half the objects are absent
    always_yes = pope_report([True] * 100, labels)
    assert always_yes["recall"] == 1.0 and always_yes["accuracy"] == 0.5
    assert always_yes["yes_ratio"] == 1.0                    # the giveaway: it never says no
    assert np.isclose(always_yes["f1"], 2 / 3)               # F1 alone still looks respectable
```

The always-yes case is the important lesson. On a balanced yes or no test, a model that never looks at the image gets perfect recall and an F1 of two thirds. Read the yes ratio and the accuracy on absent objects, not one headline number. Precision, recall and F1 are defined in [Evaluation metrics](../ml/evaluation-metrics).

Both metrics are narrow by design. They cover object existence for a fixed list of everyday categories. Hallucinated attributes, relations, counts and text need other tests, and newer benchmarks extend the same probing idea to those.

### Mitigations

None of these removes the problem; each lowers the rate.

- **Give the model better evidence.** Higher resolution and less aggressive token compression, so the detail is actually present.
- **Fix the training data.** Remove or rewrite captions that mention unseen things, and include **negative** examples: questions about absent objects whose correct answer is no, and questions with a false premise whose correct answer says so.
- **Change decoding.** Contrastive methods compare the model's next-token distribution given the real image with its distribution given a degraded image, and favor tokens that the real image specifically supports. Visual contrastive decoding (Leng et al., 2023) is a training-free example. The cost is a second forward pass.
- **Ask for evidence.** Have the model ground its claims with boxes, or quote the text it read, so that a claim can be checked. Then check it, with a second pass or a separate detector or OCR tool.
- **Constrain the task.** Short, specific questions hallucinate less than "describe everything in detail". If you need a full description, verifying it claim by claim is more reliable than trusting it.
- **Allow abstention.** Train and prompt for "I can't tell from this image" as an acceptable answer.

## Evaluation

The general problems of evaluating language models carry over in full, and the image adds a few of its own. The foundations (benchmark design, noise, judges, contamination) are in [Evaluation and RAG](../llms/evaluation-and-rag#what-goes-wrong-with-benchmarks), and task-level evaluation of systems built on these models is in [Agent evaluation and safety](../agents/evaluation-and-safety).

### VQA accuracy

Visual question answering asks a short question with a short answer. The classic VQA benchmark (Agrawal, Lu, Antol and others, 2015) collected ten human answers per question and gives partial credit for agreeing with a minority:

$$
\text{accuracy} = \min\left(\frac{\text{number of humans who gave that answer}}{3},\ 1\right)
$$

Answers are normalized first (lowercased, articles and punctuation removed, number words turned into digits), and the comparison is an exact string match.

```python
def vqa_accuracy(prediction, human_answers):
    return min(human_answers.count(prediction) / 3.0, 1.0)


humans = ["2"] * 6 + ["3"] * 2 + ["two dogs"] * 2
assert vqa_accuracy("2", humans) == 1.0                      # at least three people said it
assert np.isclose(vqa_accuracy("3", humans), 2 / 3)          # a minority answer earns partial credit
assert vqa_accuracy("there are two", humans) == 0.0          # right idea, wrong string
```

The last line is the weakness. Exact match suited models that picked from a fixed answer list. A generative model that answers in a sentence gets zero unless it is prompted to be terse, which is why instruction data includes format hints. Many newer benchmarks avoid the issue with multiple-choice questions, or score free-form answers with a language-model [judge](../llms/evaluation-and-rag#llm-as-judge), which brings the judge's own errors into the measurement.

### Captioning metrics

Captioning was traditionally scored by n-gram overlap with a handful of human reference captions: BLEU, borrowed from machine translation, and CIDEr (Vedantam, Zitnick and Parikh, 2015), which measures agreement with the consensus of the references. These have known limits:

- A correct caption that uses different words from the references scores low. Modern VLMs write long, detailed descriptions; the references are one short sentence each.
- They reward resemblance to typical captions, not truth. The CHAIR paper showed that captioning models with better standard scores did not necessarily hallucinate less.
- A model fine-tuned on the benchmark's own caption style gains a lot without seeing any better.

Captioning metrics are still useful for tracking a fixed setup over time. They are poor for comparing differently trained general-purpose models.

### Benchmark suites

Current practice is to report a suite covering different abilities: general VQA, text reading, documents, charts and diagrams, grounding, multi-image and video questions, hallucination probes, and knowledge-heavy reasoning. MMMU (Yue et al., 2023), for example, has about 11,500 college-level questions across 30 subjects with images such as diagrams, tables, maps and chemical structures. No single number summarizes a VLM. Two models with the same average can differ sharply on small text or on spatial questions, so look at the per-category breakdown for the ability you need, and check whether a reported difference exceeds the [noise](../llms/evaluation-and-rag#noise-is-the-difference-real).

### Blind baselines

The most important control in VLM evaluation is the **blind baseline**: run the benchmark with the image removed. Any score above chance in that condition was earned without looking.

There are three reasons a blind model can do well. The question may be answerable from general knowledge ("What color is a ripe banana in this picture?"). The answer options may give it away. Or the model may have memorized the benchmark. A study of this effect (Chen et al., 2024) found that a strong commercial model scored far above chance on a prominent multimodal benchmark with no visual input at all, and built a 1,500-question subset called MMStar by filtering for questions that really do need the image.

```python
def blind_report(with_image, without_image, chance):
    """Accuracy with the image, accuracy without it, and the part that vision actually explains."""
    return {"visual_gain": with_image - without_image,
            "answerable_blind": without_image - chance}


report = blind_report(with_image=0.62, without_image=0.43, chance=0.25)
assert np.isclose(report["visual_gain"], 0.19)               # what looking at the image added
assert np.isclose(report["answerable_blind"], 0.18)          # above chance with no image at all
```

In this made-up example a headline score of 62% sounds like a model that sees well. The blind run shows that 43% was available without the image, so seeing contributed 19 points. When comparing two models, compare this gain, and prefer benchmarks whose blind accuracy is near chance.

### Contamination

Benchmark images and questions are on the web, and both halves of a VLM were trained on web data, so test items may have been seen: by the vision encoder during contrastive pretraining, by the language model as text, or by the full model during instruction tuning. A high blind score is one symptom. Another is a multimodal model that answers image-dependent questions without the image better than its own base language model does, which suggests the questions leaked in during multimodal training. The defenses are the same as for text: held-out private test sets, freshly collected images, and perturbed versions of questions (change the image so the answer flips, and see whether the model's answer flips too).

## Serving cost

To a serving system an image is mostly a block of prompt tokens. [Prefill, decode and the KV cache](../inference-serving/prefill-and-decode) explains why that matters: the prompt is processed in one parallel prefill pass before the first output token, and every prompt token leaves keys and values in the cache for the rest of the request.

- **Prefill time and time to first token.** A question of 30 text tokens with a tiled image of 2,880 tokens is a 2,910-token prompt. The image is about 99% of the prefill work. Requests that feel small to the user are long-prompt requests to the server, and [time to first token](../inference-serving/prefill-and-decode#what-sets-time-to-first-token) scales accordingly.
- **Memory.** Those image tokens occupy KV cache for the whole generation, which limits how many requests fit in a batch.
- **The encoder pass.** The vision encoder and connector run before prefill. One tile is cheap next to the language model, but a 12-tile image is 13 encoder passes, and video multiplies that by the frame count. Encoder work is usually batched across tiles and often scheduled separately from language-model steps.
- **Variable size.** With dynamic tiling the token count depends on the image's dimensions, so cost and latency vary from request to request. Hosted APIs typically price images by a token count derived from resolution, and offer a low-detail option that sends only the thumbnail.

```python
def request_cost(text_tokens, image_token_counts, output_tokens):
    """Prompt length, image share of the prompt, and total tokens the LLM processes."""
    image_total = sum(image_token_counts)
    prompt = text_tokens + image_total
    return prompt, image_total / prompt, prompt + output_tokens


prompt, image_share, total = request_cost(30, [2880], 100)
assert prompt == 2910 and round(image_share, 2) == 0.99 and total == 3010
# Sending only a 576-token overview makes the same request about five times shorter.
low_detail_prompt, _, _ = request_cost(30, [576], 100)
assert round(prompt / low_detail_prompt, 1) == 4.8
```

Two kinds of caching cut the cost of repeated images.

1. **Cache vision features.** The encoder and connector are deterministic functions of the pixels and the preprocessing settings. Key their output on a hash of the image bytes plus the resolution and tiling configuration, and a repeated image skips the encoder entirely. This helps whenever the same image shows up in many requests: a product photo, a page of a shared document, every turn of one conversation.
2. **Cache the language model's prefix.** [Prefix caching](../inference-serving/paged-attention-and-vllm#prefix-caching) reuses stored keys and values when a new prompt begins with the same tokens as an earlier one. That requires the image tokens to be identical and to sit in the shared prefix, so put the image **before** the part that varies. In a multi-turn conversation about one image, the image is in the prefix of every later turn, and only the new text needs prefill. Put the question first and the image after it, and each new question invalidates the cache for the whole image.

Feature caching saves the encoder pass; prefix caching saves the much larger language-model prefill. They stack.

The connector design also shows up in the bill. A resampler's fixed 64 tokens make cost predictable and small. A cross-attention design keeps the image out of the sequence, so the context is shorter, but every decode step pays for cross-attention over the visual tokens in each inserted layer (their keys and values are computed once and reused).

## Two neighbors

**Generating images.** Most VLMs in this chapter output text only. Producing pictures from text is usually done by a different kind of model: a diffusion or flow-matching model that denoises in a learned latent space, conditioned on an embedding of the prompt. That machinery is covered in [Generative models](../deep-learning/generative-models#latent-diffusion). The early-fusion design above is the alternative route, where the same transformer predicts discrete image tokens.

**Acting.** A **vision-language-action (VLA)** model extends the same recipe to robot control. The input is a camera image and an instruction; the output is a motor command. RT-2 (Brohan et al., 2023) showed that actions can be written as text tokens and trained with the ordinary next-token loss, by fine-tuning a VLM on robot trajectories together with web-scale vision-language data, so that knowledge from the web carries over to the robot. OpenVLA (Kim et al., 2024) is an open model in the same family, built from pretrained vision encoders and a language model and trained on about 970,000 robot demonstrations. The hard parts are different from chat: control must run many times per second, an error moves a physical arm, and demonstration data is scarce compared with web text. Learning from demonstrations is the subject of [Imitation and offline RL](../reinforcement-learning/imitation-and-offline-rl).

Audio enters a language model the same way, as projected features or as discrete tokens; see [Speech and audio models](../nlp/speech-and-audio#speech-in-and-out-of-llms).

## Common traps

- **Thinking the language model sees pixels.** It sees patch features from an encoder trained for a different objective, possibly pooled or resampled. If the detail did not survive that path, no prompt will recover it.
- **Ignoring the token cost of an image.** One high-resolution image can be thousands of tokens. It dominates prefill time, memory and price for an otherwise short request.
- **Treating resolution as free quality.** Token count rises with the square of the side length. Use high detail for documents and small objects and low detail for everything else.
- **Assuming a fixed-query resampler keeps everything.** Sixty-four tokens cannot hold a page of text. A fixed budget is a fixed bottleneck.
- **Training everything from step one.** A random connector sends noise into the language model, and unfrozen pretrained weights get damaged by the resulting gradients. Align first.
- **Believing a fluent description.** Fluency comes from the language model and says nothing about whether the content came from the image. Object hallucination is common and worse in long outputs.
- **Reading one hallucination number.** An always-yes model has perfect recall on a balanced yes or no probe. Check the yes ratio and accuracy on absent objects.
- **Reporting benchmark scores without a blind baseline.** Part of many scores is answerable with no image. Measure the gain from seeing.
- **Trusting counts and spatial claims.** How many, left or right, touching or overlapping: verify these, or ask for boxes and check them.
- **Putting the image after the changing text.** That defeats prefix caching. Stable content, including images, goes first.
- **Expecting exact-match metrics to suit a chat model.** A correct sentence scores zero against a one-word reference unless the answer format is controlled.

## Explain it simply

A language model is very good with words, but it has never seen anything. A vision model is good at looking, but it cannot speak. A vision-language model introduces them. The vision model cuts a picture into small squares and writes a short note about each square. A translator in the middle rewrites those notes into the kind of thing the language model is used to receiving. The language model then reads the notes along with your question and answers in ordinary words, one at a time, the way it always does.

Everything difficult about these models comes from those notes. Each note takes up room, and a sharp picture needs thousands of them, so there is constant pressure to write fewer, and whatever gets left out the language model can never know. When the notes are vague, the language model does what it does with any gap: it fills it with what is usually true. That is why such a model might say there is a toaster in a kitchen photo when there is none.

**Analogy.** Picture a brilliant writer who is blindfolded, working with a sighted assistant. The assistant looks at a photograph and passes over a stack of index cards, one per region of the image. With a thick stack the writer can answer almost anything, but reading it takes time. With a thin stack the writer is fast but must guess at details. Teaching the pair happens in two steps: first the assistant learns to write cards in a way the writer understands, and only then do they practice answering real questions together. And you should test them now and then by handing over a blank stack. If the writer still answers confidently, you have learned how much of the earlier answers was guesswork.

## Practice questions

1. Give three things a CLIP-style dual encoder cannot do that a vision-language model can, and say which architectural change enables each.
2. An encoder uses 14-pixel patches. How many tokens does a 336 by 336 image produce? A 2 by 2 tiling of 336-pixel tiles plus a thumbnail? The same tiling after 2 by 2 pixel shuffle?
3. What is the difference between 2D average pooling and pixel shuffle as token compressors? Which one loses information at the compression step itself?
4. Describe the projector design. Why can vectors that are not in the vocabulary be fed to a language model at all?
5. A resampler outputs 32 tokens for any image. What does this buy and what does it cost compared with a projector?
6. In Flamingo-style gated cross-attention, why is the gate initialized so that $\tanh(\alpha) = 0$?
7. What does early fusion with discrete image tokens make possible that the other three designs do not, and what is its main weakness for reading text in images?
8. Describe the two standard training stages. What is trained in each, on what data, and why not train everything from the start?
9. The loss is not computed at image positions. How does the connector still receive a gradient?
10. A model scores 70% on a four-option multiple-choice visual benchmark, and 48% when the images are removed. What do you conclude, and what would you report?
11. On a balanced POPE-style test a model has recall 0.99, precision 0.55 and a yes ratio of 0.90. What is it doing, and why is recall misleading here?
12. A chat application lets users ask many questions about one uploaded image. How should the prompt be laid out to keep latency low, and which two caches help?

::: details Answers
1. It cannot generate text (a VLM has a generative language model as its decoder), it cannot reason in steps over the image together with a question (in a VLM the question and the patch features interact through attention across many layers), and it loses fine detail (a VLM passes the full grid of patch features instead of one pooled vector).
2. $336 / 14 = 24$, so $24^2 = 576$ tokens. Four tiles plus a thumbnail is five encoder passes: $5 \times 576 = 2880$. With 2 by 2 pixel shuffle each pass gives $576 / 4 = 144$ tokens, so $5 \times 144 = 720$.
3. Both merge each $s \times s$ block of patches into one token. Pooling averages the block, which discards whatever distinguished the patches. Pixel shuffle concatenates them into one vector $s^2$ times wider, which is a lossless rearrangement; any loss happens later, when the projector maps that wide vector to the language model's width.
4. A small linear layer or MLP maps each patch feature to a vector with the language model's embedding width, and the results are placed in the input sequence where the image belongs, among the text embeddings. It works because the transformer only ever operates on vectors: the embedding table is just one way of producing them, and nothing downstream requires an input to be a row of that table. Training makes the projected vectors land where the model can interpret them.
5. It buys a small, constant image cost, which makes many images and video affordable and makes latency predictable. It costs information: the 32 outputs are weighted averages chosen by queries that are fixed before the question is known, so small details and exact spatial layout are often lost. It is also a larger module to train from scratch than a projector.
6. So that at initialization the new layers contribute nothing and the network computes exactly what the pretrained language model computed. Randomly initialized layers would otherwise inject noise into every later block. Training then opens the gates gradually.
7. Because images are tokens in the output vocabulary, the model can generate images (and interleave them with text) with the same next-token prediction. The weakness is the lossy quantizing tokenizer: fine detail such as small text is poorly reconstructed, which limits OCR-heavy tasks. It also cannot simply reuse a frozen pretrained encoder and language model.
8. Stage 1, alignment: freeze the vision encoder and the language model, train only the connector on image-caption pairs so it learns to map visual features into something the language model understands. Stage 2, instruction tuning: train the connector and the language model (fully or with LoRA), sometimes the encoder too, on instruction data such as question answering, conversations, OCR, charts and grounding. Training everything from the start would push large gradients caused by a random connector into pretrained weights and damage them, and is far more expensive.
9. Answer tokens attend to the image positions. The loss at an answer token backpropagates through those attention connections into the image vectors, and from there into the connector's weights. Masking the loss at a position removes the prediction target there, not the gradient path through it.
10. Chance is 25%, so the model gets 23 points above chance without seeing anything: from prior knowledge, giveaway options or memorized test items. Seeing the image adds 22 points. Report both numbers and the gain, treat the benchmark as only partly measuring vision, and suspect contamination if the blind score is also well above the base language model's.
11. It says yes to almost everything. Half the questions have the answer yes, so answering yes 90% of the time catches nearly all of them (high recall) while also saying yes to most absent objects (low precision). Recall measures only the present objects, so a model that never looks can maximize it. The yes ratio and accuracy on absent objects reveal the bias.
12. Put the image (and any fixed system text) first and the changing question last, and keep the image's preprocessing identical across turns. Cache the vision encoder and connector output keyed on the image hash and settings, so the encoder runs once. Use prefix caching in the language model, so the keys and values for the image tokens are reused and each new turn only prefills the new text.
:::

## Further reading

- [Visual Instruction Tuning](https://arxiv.org/abs/2304.08485) by Liu, Li, Wu and Lee (2023). The LLaVA paper: linear projector, two training stages, instruction data generated from captions and boxes.
- [Improved Baselines with Visual Instruction Tuning](https://arxiv.org/abs/2310.03744) by Liu, Li, Li and Lee (2023). LLaVA-1.5: MLP projector, higher resolution, task data with format prompts.
- [LLaVA-NeXT: Improved reasoning, OCR, and world knowledge](https://llava-vl.github.io/blog/2024-01-30-llava-next/) by the LLaVA team (2024). Release notes describing the any-resolution grid scheme.
- [BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models](https://arxiv.org/abs/2301.12597) by Li, Li, Savarese and Hoi (2023). The Q-Former.
- [Flamingo: a Visual Language Model for Few-Shot Learning](https://arxiv.org/abs/2204.14198) by Alayrac et al. (2022). Perceiver resampler and gated cross-attention in a frozen language model.
- [Chameleon: Mixed-Modal Early-Fusion Foundation Models](https://arxiv.org/abs/2405.09818) by the Chameleon Team (2024). Discrete image tokens in one vocabulary, including image generation.
- [Sigmoid Loss for Language Image Pre-Training](https://arxiv.org/abs/2303.15343) by Zhai, Mustafa, Kolesnikov and Beyer (2023). SigLIP.
- [How Far Are We to GPT-4V?](https://arxiv.org/abs/2404.16821) by Chen et al. (2024). InternVL 1.5: dynamic tiling with a thumbnail and pixel shuffle.
- [Qwen-VL](https://arxiv.org/abs/2308.12966) by Bai et al. (2023). Cross-attention adapter with learned queries, boxes as text, three-stage training.
- [Kosmos-2](https://arxiv.org/abs/2306.14824) by Peng et al. (2023) and [Shikra](https://arxiv.org/abs/2306.15195) by Chen et al. (2023). Grounding with location tokens and with plain-text coordinates.
- [Object Hallucination in Image Captioning](https://arxiv.org/abs/1809.02156) by Rohrbach, Hendricks, Burns, Darrell and Saenko (2018). The CHAIR metric.
- [Evaluating Object Hallucination in Large Vision-Language Models](https://arxiv.org/abs/2305.10355) by Li, Du, Zhou, Wang, Zhao and Wen (2023). POPE.
- [Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding](https://arxiv.org/abs/2311.16922) by Leng et al. (2023).
- [Making the V in VQA Matter](https://arxiv.org/abs/1612.00837) by Goyal, Khot, Summers-Stay, Batra and Parikh (2017). Language priors in VQA and the balanced dataset. The scoring rules are on the [VQA evaluation page](https://visualqa.org/evaluation.html).
- [Are We on the Right Way for Evaluating Large Vision-Language Models?](https://arxiv.org/abs/2403.20330) by Chen et al. (2024). Blind baselines, leakage and MMStar.
- [MMMU](https://arxiv.org/abs/2311.16502) by Yue et al. (2023). A college-level multimodal benchmark.
- [Vision language models are blind](https://arxiv.org/abs/2407.06581) by Rahmanzadehgervi, Bolton, Taesiri and Nguyen (2024). Simple geometric tasks that strong models fail.
- [RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control](https://arxiv.org/abs/2307.15818) by Brohan et al. (2023) and [OpenVLA](https://arxiv.org/abs/2406.09246) by Kim et al. (2024). Actions as tokens.
