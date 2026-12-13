---
title: "Vision transformers and CLIP"
description: "How transformers process images as sequences of patches, and how CLIP learns a shared space for images and text that enables zero-shot classification."
---

# Vision transformers and CLIP

A **vision transformer (ViT)** cuts an image into patches and processes them as a sequence of tokens with a standard transformer. **CLIP** trains an image encoder and a text encoder together so that matching pictures and captions land close in one shared space, which allows zero-shot classification.

## Where this fits

[CNNs, detection and segmentation](./cnns-detection-and-segmentation) showed how convolutional networks recognize images, and why their built-in assumptions (look locally, reuse the same filter everywhere) suit pictures. This chapter covers the two ideas that changed vision after 2020:

1. **The vision transformer (ViT).** The same architecture that runs language models, applied to images with almost no changes.
2. **CLIP.** Training an image model and a text model together, so that pictures and sentences live in one shared space.

Together they explain how today's multimodal models "see": an image goes through a ViT, and the resulting vectors are handed to a language model. You need the attention mechanism from [Transformers in detail](../llms/transformers) and cosine similarity from [Linear algebra for ML](../math/linear-algebra).

## Vision transformers

Video transformers extend patches to tubelets across frames; see [Video](./cnns-detection-and-segmentation#video).

### Intuition

A transformer takes a sequence of vectors and lets every one of them look at every other one. Text arrives as a sequence already. An image does not, so the only real design question is: **what are the tokens?** Individual pixels are too many (a 224 by 224 image has 50,176, and attention compares all pairs). The ViT answer is to cut the image into a grid of square **patches** and treat each patch as one token, the way a sentence is a sequence of words.

### Mechanism

1. **Patchify.** Split the image into non-overlapping $P \times P$ patches. With $P = 16$, a 224 by 224 image gives $14 \times 14 = 196$ patches.
2. **Embed.** Flatten each patch into a vector of $P \cdot P \cdot 3 = 768$ numbers and pass it through one shared linear layer to get a $D$-dimensional token.
3. **Add position embeddings.** Attention treats its input as an unordered set, so each token gets a learned vector for its grid position added to it. Without this the model could not tell a face from the same patches shuffled.
4. **Prepend a class token.** One extra learned vector, usually written `[CLS]`, joins the sequence. It has no image content of its own; its job is to gather information from all the patches through attention.
5. **Run a standard transformer encoder**: alternating self-attention and feed-forward layers with residual connections and layer normalization.
6. **Classify** from the final `[CLS]` vector (or from the average of the patch outputs) with a linear layer and softmax.

<figure>
<svg viewBox="0 0 360 215" width="360" role="img" aria-label="Vision transformer pipeline. An image is cut into a 4 by 4 grid of 16 patches. The patches become a row of tokens, preceded by a class token. The tokens go through a transformer encoder, and the class token's output goes to a linear layer that produces class scores.">
  <defs><marker id="vit-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M10 12 h88 M10 34 h88 M10 56 h88 M10 78 h88 M10 100 h88 M10 12 v88 M32 12 v88 M54 12 v88 M76 12 v88 M98 12 v88" stroke-width="1"/>
    <rect x="134" y="40" width="44" height="30"/>
    <rect x="182" y="40" width="30" height="30"/><rect x="216" y="40" width="30" height="30"/><rect x="250" y="40" width="30" height="30"/>
    <rect x="316" y="40" width="34" height="30"/>
    <rect x="134" y="100" width="216" height="38"/>
    <rect x="110" y="170" width="92" height="32"/>
    <path d="M104 56 L128 56 M242 72 L242 96 M156 140 L156 166" marker-end="url(#vit-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="21" y="28">1</text><text x="43" y="28">2</text><text x="87" y="94">16</text>
    <text x="156" y="60">CLS</text><text x="197" y="60">1</text><text x="231" y="60">2</text><text x="265" y="60">3</text>
    <text x="298" y="60">…</text><text x="333" y="60">16</text>
    <text x="242" y="30">tokens + positions</text>
    <text x="242" y="124">transformer encoder</text>
    <text x="156" y="191">class scores</text>
    <text x="54" y="120">16 patches</text>
  </g>
</svg>
<figcaption>A vision transformer on a toy image of 4 by 4 patches. Each patch becomes one token after a shared linear projection and an added position vector. A learned class token joins the front of the sequence, and its final vector is what the classifier reads.</figcaption>
</figure>

```python
import numpy as np


def patchify(image, patch):
    """Split an (H, W, C) image into a sequence of flattened patches: (num_patches, patch*patch*C)."""
    h, w, c = image.shape
    assert h % patch == 0 and w % patch == 0
    grid = image.reshape(h // patch, patch, w // patch, patch, c).swapaxes(1, 2)
    return grid.reshape(-1, patch * patch * c)


def test_patchify():
    image = np.arange(224 * 224 * 3, dtype=float).reshape(224, 224, 3)
    tokens = patchify(image, 16)
    assert tokens.shape == (196, 768)                              # 14 x 14 patches, each 16*16*3 numbers
    assert np.array_equal(tokens[0], image[:16, :16].reshape(-1))  # first token is the top-left patch
    assert np.array_equal(tokens[1], image[:16, 16:32].reshape(-1))  # then left to right, row by row
    rng = np.random.default_rng(0)
    embed = rng.normal(size=(768, 64))                             # the shared linear projection
    positions = rng.normal(size=(196, 64))                         # one learned vector per grid cell
    sequence = tokens @ embed + positions
    assert sequence.shape == (196, 64)                             # ready for a transformer encoder
```

Patch size is the main knob. Halving it from 16 to 8 quadruples the number of tokens, and since self-attention costs $O(n^2)$ in the sequence length, the attention cost goes up about sixteen times. Smaller patches see finer detail and cost much more.

The contrastive loss is derived in [Representation learning and distillation](../deep-learning/representation-learning#infonce-as-a-classification-problem).

### CNN versus ViT: inductive bias

The two architectures differ in what they assume before seeing any data, which is called **inductive bias**.

| | CNN | ViT |
|---|---|---|
| What a layer sees | A small neighborhood | The whole image, from layer one |
| Built-in assumptions | Locality, same filter everywhere | Almost none (only the patch grid) |
| With modest data | Better | Worse: must learn locality from scratch |
| With very large data | Plateaus earlier | Better: not limited by its assumptions |
| Cost in image size | Linear in pixels | Quadratic in number of patches |

A CNN's assumptions are a head start that happens to be right for images. A ViT has to discover that nearby patches are related, which takes far more examples, but once it has enough data nothing stops it from also learning relationships between distant parts of the image. That is the whole trade: **built-in assumptions help when data is scarce and limit you when it is plentiful.** In practice ViTs are pretrained on very large datasets, often with self-supervised objectives such as predicting masked-out patches (the image version of [masked language modeling](../llms/tokenization-and-pretraining)), and then fine-tuned.

Hybrids exist in both directions. The **Swin transformer** restricts attention to local windows and merges patches as it goes deeper, which restores a CNN-like hierarchy and linear cost and suits [detection and segmentation](./cnns-detection-and-segmentation). Modernized CNNs borrow training recipes and design choices from transformers and stay competitive.

## CLIP

### Intuition

A classifier trained the usual way knows a fixed list of labels and nothing else. It needs thousands of hand-labeled images per class, and adding a class means retraining. But the web is full of images that already come with text: captions. A caption is a much richer label than a class index, and there are billions of them. **CLIP** (contrastive language-image pretraining) learns from those pairs with one simple game: given a batch of images and a batch of captions, work out which caption goes with which image.

### Mechanism

CLIP has two networks, an **image encoder** (a ViT or CNN) and a **text encoder** (a transformer). Each maps its input to a vector of the same size, normalized to unit length, so the dot product of an image vector and a text vector is their cosine similarity.

Take a batch of $N$ matching (image, caption) pairs and compute all $N \times N$ similarities. The matching pairs are on the diagonal. Training pushes the diagonal up and everything else down:

- Read each **row** as a classification problem: for this image, which of the $N$ captions is correct? Apply softmax and cross-entropy with the diagonal as the right answer.
- Read each **column** the same way: for this caption, which image is correct?
- Average the two losses.

$$
L = \frac{1}{2N} \sum_{i=1}^{N} \left[ -\log \frac{e^{s_{ii}/\tau}}{\sum_j e^{s_{ij}/\tau}} \; - \; \log \frac{e^{s_{ii}/\tau}}{\sum_j e^{s_{ji}/\tau}} \right]
$$

<figure>
<svg viewBox="0 0 360 290" width="360" role="img" aria-label="A 4 by 4 similarity matrix. Rows are images 1 to 4, columns are captions 1 to 4. The four diagonal cells, the matching pairs, are shaded. Each row is read as a choice among captions and each column as a choice among images.">
  <g fill="currentColor" fill-opacity="0.35">
    <rect x="110" y="50" width="50" height="50"/><rect x="160" y="100" width="50" height="50"/>
    <rect x="210" y="150" width="50" height="50"/><rect x="260" y="200" width="50" height="50"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1">
    <path d="M110 50 h200 M110 100 h200 M110 150 h200 M110 200 h200 M110 250 h200 M110 50 v200 M160 50 v200 M210 50 v200 M260 50 v200 M310 50 v200"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="210" y="18">captions</text>
    <text x="135" y="42">text 1</text><text x="185" y="42">text 2</text><text x="235" y="42">text 3</text><text x="285" y="42">text 4</text>
    <text x="40" y="80">image 1</text><text x="40" y="130">image 2</text><text x="40" y="180">image 3</text><text x="40" y="230">image 4</text>
    <text x="135" y="80">match</text><text x="185" y="130">match</text><text x="235" y="180">match</text><text x="285" y="230">match</text>
    <text x="180" y="276">row: which caption? column: which image?</text>
  </g>
</svg>
<figcaption>CLIP's training signal for a batch of four pairs. Every image is compared with every caption. The shaded diagonal holds the true pairs; the loss raises them and lowers the twelve mismatches, reading each row and each column as a four-way classification.</figcaption>
</figure>

Here $s_{ij}$ is the similarity of image $i$ and caption $j$, and $\tau$ is a learned **temperature** that sharpens the softmax. This is a **contrastive** objective: there are no class labels, only "these two belong together and those do not". Every other item in the batch serves as a negative example for free, which is why CLIP is trained with very large batches.

```python
def clip_loss(image_vectors, text_vectors, temperature=0.07):
    """Symmetric contrastive loss. Row i of each array is one matching (image, caption) pair."""
    image_vectors = image_vectors / np.linalg.norm(image_vectors, axis=1, keepdims=True)
    text_vectors = text_vectors / np.linalg.norm(text_vectors, axis=1, keepdims=True)
    logits = image_vectors @ text_vectors.T / temperature          # (N, N) similarity matrix

    def diagonal_cross_entropy(scores):
        scores = scores - scores.max(axis=1, keepdims=True)
        log_probs = scores - np.log(np.exp(scores).sum(axis=1, keepdims=True))
        return -np.mean(np.diag(log_probs))                        # the correct match is on the diagonal

    return (diagonal_cross_entropy(logits) + diagonal_cross_entropy(logits.T)) / 2


def zero_shot_classify(image_vector, prompt_vectors):
    """Index of the prompt whose embedding is most similar to the image embedding."""
    image_vector = image_vector / np.linalg.norm(image_vector)
    prompt_vectors = prompt_vectors / np.linalg.norm(prompt_vectors, axis=1, keepdims=True)
    return int(np.argmax(prompt_vectors @ image_vector))


def test_clip():
    rng = np.random.default_rng(1)
    concepts = rng.normal(size=(8, 32))                            # 8 underlying "meanings"
    aligned_images = concepts + 0.05 * rng.normal(size=(8, 32))    # both encoders map a pair close together
    aligned_texts = concepts + 0.05 * rng.normal(size=(8, 32))
    random_texts = rng.normal(size=(8, 32))                        # an untrained text encoder
    assert clip_loss(aligned_images, aligned_texts) < 0.1
    assert clip_loss(aligned_images, random_texts) > 1.0
    # Zero-shot: a new image of concept 3 is matched to prompt 3 with no classifier trained.
    new_image = concepts[3] + 0.05 * rng.normal(size=32)
    assert zero_shot_classify(new_image, aligned_texts) == 3
```

### Zero-shot classification

After training, any text can act as a class label. To classify an image among "dog", "cat" and "airplane":

1. Write a prompt for each class, such as "a photo of a dog".
2. Embed every prompt with the text encoder.
3. Embed the image with the image encoder.
4. Pick the prompt with the highest cosine similarity.

No image of these specific classes needs to be labeled, and the class list can change at any time by changing the prompts. That is **zero-shot** classification. The same shared space gives image search from a text query (embed the query, find the nearest image vectors), which is the retrieval idea from [Evaluation and RAG](../llms/evaluation-and-rag) applied to pictures.

### What CLIP is used for, and its limits

- **As the eyes of multimodal LLMs.** A vision-language model runs an image through a CLIP-style ViT, projects the patch vectors into the language model's embedding space, and feeds them in alongside the text tokens. To the LLM they are just more tokens.
- **As the text guide for image generation.** Text-to-image models condition on a text embedding of this kind.
- **As a general-purpose feature extractor** for search, deduplication and filtering.

Limits worth knowing:

- **Weak at fine detail.** Counting objects, reading spatial relations ("left of") and binding attributes to the right object ("red cube, blue ball") are unreliable. The training signal only asks whether a caption fits overall.
- **Prompt sensitivity.** "A photo of a dog" works better than "dog"; results shift with wording.
- **Inherited bias.** Web image-caption pairs carry the web's stereotypes and gaps.
- **Not a generator.** CLIP scores how well an image and a text match. It does not produce captions or images on its own.

The connector designs and training recipe that turn an image encoder into a model that can answer questions are in [Vision-language models](./vision-language-models#connecting-vision-to-language).

## Common traps

- **Thinking a ViT sees pixels.** Its tokens are patches. Everything inside one patch is mixed by a single linear layer.
- **Forgetting position embeddings.** Without them a transformer cannot tell where a patch came from.
- **Expecting a ViT to win on a small dataset from scratch.** It needs large-scale pretraining; a CNN or a pretrained ViT is the right choice for small data.
- **Ignoring the quadratic cost.** Doubling image resolution at a fixed patch size quadruples the tokens and multiplies attention cost by about sixteen.
- **Calling CLIP a classifier with fixed classes.** It has no class list; classes are supplied as text at inference time.
- **Treating zero-shot as "no training".** CLIP saw hundreds of millions of image-text pairs. Zero-shot means no labeled examples of the *target task*.
- **Comparing raw embeddings without normalizing.** CLIP similarity is cosine similarity.

## Explain it simply

A vision transformer reads a picture the way you might read a comic page: it cuts the image into a grid of small tiles, and then every tile gets to "ask" every other tile what it contains. From all that cross-checking it builds up an understanding of the whole image. It starts out knowing nothing about pictures, not even that neighboring tiles tend to belong together, so it needs to see an enormous number of images before it gets good. Once it has, it is very good.

CLIP teaches a picture-reader and a sentence-reader to agree. It is shown millions of pictures with their captions and learns to give a picture and its own caption nearly the same "address" in a shared space, while pushing mismatched ones apart. After that, you can ask whether a picture is a dog just by checking whether it sits closer to the words "a photo of a dog" or "a photo of a cat".

**Analogy.** Imagine a huge library where every photo and every sentence gets a shelf location, and a librarian was trained with one rule: a photo and its caption must end up on the same shelf. Nobody ever told the librarian what a "zebra" is. But if you walk in with the sentence "a photo of a zebra", the photos nearest that spot are zebras. That is zero-shot recognition: you find things by description, without anyone having sorted them into categories first.

## Practice questions

1. How does a vision transformer turn an image into a sequence of tokens? How many tokens does a 224 by 224 image give with 16 by 16 patches?
2. Why does a ViT need position embeddings?
3. What happens to the attention cost if you halve the patch size?
4. What is inductive bias, and how does it explain when a CNN beats a ViT and when a ViT beats a CNN?
5. What are CLIP's two encoders, and what does training make them agree on?
6. Describe CLIP's loss for a batch of $N$ pairs. Where do the negative examples come from?
7. How do you classify an image with CLIP into classes it was never explicitly trained on?
8. Give two things CLIP is bad at.
9. How does a multimodal LLM use a CLIP-style encoder?

::: details Answers
1. It splits the image into fixed-size patches, flattens each, maps it with a shared linear layer to a vector, and adds a position embedding (plus a class token). $224/16 = 14$, so $14 \times 14 = 196$ patch tokens.
2. Self-attention is indifferent to the order of its inputs. Position embeddings tell the model where each patch sits in the grid.
3. The number of tokens quadruples, and attention is quadratic in the number of tokens, so the cost rises about sixteen times.
4. Inductive bias is the set of assumptions an architecture makes before seeing data. A CNN assumes locality and translation equivariance, which is right for images and helps when data is limited. A ViT assumes almost nothing, so it needs more data but is not restricted by those assumptions when data is plentiful.
5. An image encoder and a text encoder. Training makes the embedding of an image and the embedding of its own caption similar, and embeddings of mismatched pairs dissimilar.
6. Compute the $N \times N$ matrix of image-text similarities, scaled by a temperature. Apply cross-entropy across each row (image to text) and each column (text to image) with the diagonal as the correct answer, and average. The other $N - 1$ items in the batch are the negatives.
7. Write a text prompt for each candidate class, embed the prompts and the image, and choose the class whose prompt embedding has the highest cosine similarity with the image embedding.
8. Counting, spatial relations, and binding attributes to the right objects. It is also sensitive to prompt wording and reproduces biases in web data.
9. The image is encoded into patch vectors by the vision encoder, a small projection maps them into the language model's token embedding space, and they are placed in the input sequence alongside the text tokens.
:::

## Further reading

- [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929) by Dosovitskiy et al. The vision transformer paper.
- [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) by Radford et al. The CLIP paper.
- [OpenAI CLIP repository](https://github.com/openai/CLIP) (MIT license). Reference code and a short zero-shot example.
- [Dive into Deep Learning: Transformers for Vision](https://d2l.ai/chapter_attention-mechanisms-and-transformers/vision-transformer.html) by Zhang, Lipton, Li and Smola. Free, with runnable code.
- [Swin Transformer](https://arxiv.org/abs/2103.14030) by Liu et al., and [Masked Autoencoders Are Scalable Vision Learners](https://arxiv.org/abs/2111.06377) by He et al. The hierarchical variant and the masked-patch pretraining method mentioned above.
