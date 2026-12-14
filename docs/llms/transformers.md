---
title: "Transformers in detail"
description: "The decoder-only transformer from the ground up: embeddings, positional encodings and RoPE, self-attention, multi-head attention, MLPs, residuals, layer norm."
reviewed: "2026-12-12"
---

# Transformers in detail

A **transformer** is the neural network architecture behind modern language models. It turns tokens into vectors and passes them through layers of **self-attention**, which lets each position gather information from the others, and small feed-forward networks.

## Where this fits

The deep learning chapters built neural networks out of layers, trained them with [backpropagation](../deep-learning/backpropagation) and surveyed the main [architectures](../deep-learning/architectures). This chapter takes one architecture, the transformer, and opens every box. It is the architecture behind every large language model in the chapters that follow and every [agent](../agents/tool-use-and-agent-loops) after that.

A language model does one thing: given a sequence of tokens, it outputs a probability for every possible next token. The transformer is a particular way of computing that function. By the end of this chapter you should be able to write the whole forward pass in NumPy from memory, say what shape every tensor has, and explain why each piece is there.

The later chapters build on this one:

- [Tokenization, pretraining and scaling](./tokenization-and-pretraining) explains where the tokens come from and how the weights are learned.
- [Fine-tuning](./fine-tuning) changes the weights after pretraining.
- [Inference](./inference) is about running the forward pass cheaply. The KV cache there only makes sense once you know what keys and values are.

You need matrix multiplication, the dot product and the softmax function from [Linear algebra](../math/linear-algebra) and [Probability](../math/probability).

## The whole model in one picture

Modern LLMs are **decoder-only** transformers. The name is historical and is explained near the end. The structure is a stack of identical blocks. A vector for each token flows up through the stack. Each block reads the vectors, computes an update, and adds it back.

<figure>
<svg viewBox="0 0 380 450" width="380" role="img" aria-label="Decoder-only transformer: token embedding, L blocks of layer norm, masked self-attention, add, layer norm, MLP, add, then a final layer norm and an unembedding to next-token probabilities">
  <defs><marker id="tf-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="80" y="28" width="220" height="30" rx="4"/>
    <rect x="40" y="74" width="300" height="252" rx="6" stroke-dasharray="5 4"/>
    <rect x="80" y="92" width="220" height="30" rx="4"/>
    <rect x="80" y="134" width="220" height="30" rx="4"/>
    <circle cx="190" cy="186" r="10"/>
    <rect x="80" y="210" width="220" height="30" rx="4"/>
    <rect x="80" y="252" width="220" height="30" rx="4"/>
    <circle cx="190" cy="304" r="10"/>
    <rect x="80" y="342" width="220" height="30" rx="4"/>
    <rect x="80" y="384" width="220" height="30" rx="4"/>
    <path d="M190 58 V90" marker-end="url(#tf-arr)"/>
    <path d="M190 122 V132" marker-end="url(#tf-arr)"/>
    <path d="M190 164 V174" marker-end="url(#tf-arr)"/>
    <path d="M190 196 V208" marker-end="url(#tf-arr)"/>
    <path d="M190 240 V250" marker-end="url(#tf-arr)"/>
    <path d="M190 282 V292" marker-end="url(#tf-arr)"/>
    <path d="M190 314 V340" marker-end="url(#tf-arr)"/>
    <path d="M190 372 V382" marker-end="url(#tf-arr)"/>
    <path d="M190 414 V428" marker-end="url(#tf-arr)"/>
    <path d="M190 82 H58 V186 H178" marker-end="url(#tf-arr)"/>
    <path d="M190 202 H58 V304 H178" marker-end="url(#tf-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="190" y="18">token ids</text>
    <text x="190" y="48">Token embedding</text>
    <text x="190" y="112">LayerNorm</text>
    <text x="190" y="154">Masked multi-head attention</text>
    <text x="190" y="191">+</text>
    <text x="190" y="230">LayerNorm</text>
    <text x="190" y="272">MLP</text>
    <text x="190" y="309">+</text>
    <text x="190" y="362">Final LayerNorm</text>
    <text x="190" y="404">Unembedding, then softmax</text>
    <text x="190" y="444">probabilities for the next token</text>
    <text x="316" y="204" font-size="12">× L</text>
  </g>
</svg>
<figcaption>A pre-norm decoder-only transformer. The dashed box is one block, repeated L times. The two side paths are the residual connections.</figcaption>
</figure>

The notation used throughout:

| Symbol | Meaning |
|---|---|
| $n$ | Number of tokens in the input (sequence length) |
| $V$ | Vocabulary size |
| $d$ | Width of the model: the length of each token's vector |
| $L$ | Number of blocks |
| $h$ | Number of attention heads per block |
| $d_k$ | Width of the queries and keys inside one head, usually $d / h$ |

The running state is a matrix $X \in \mathbb{R}^{n \times d}$ with one row per token position. This matrix is often called the **residual stream**. Every block reads it and adds to it. The shape never changes from the first block to the last.

## Step 1: token embeddings

The input is a list of integers, the token ids. A neural network needs vectors. The **embedding matrix** $E \in \mathbb{R}^{V \times d}$ has one learned row per token in the vocabulary. Embedding a sequence is a table lookup: token id $t$ becomes row $E_t$.

Nothing about the rows is hand-designed. They start random and are trained with the rest of the model. Training pushes tokens that behave alike toward similar vectors, because similar vectors lead to similar predictions.

## Step 2: positional information

### Why position has to be added

Self-attention, defined in the next section, treats its input as a set. If you shuffle the input rows, the output rows are shuffled the same way and are otherwise unchanged. The code below checks this. That property is called **permutation equivariance**, and it means that without extra information the model cannot tell "dog bites man" from "man bites dog". Something has to tell the model where each token sits.

There are three families of solutions.

### Absolute positions added to the embeddings

The original transformer adds a position vector to each token embedding before the first block. It used fixed sinusoids:

$$
PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d}}\right), \qquad
PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d}}\right)
$$

Each pair of dimensions is a sine and cosine wave of a different wavelength, from very short to very long, so every position gets a distinct pattern. The paper notes that for a fixed offset $k$, $PE_{pos+k}$ is a linear function of $PE_{pos}$, which was the motivation for the choice.

GPT-2 and BERT instead learn a position embedding matrix with one row per position, exactly like the token embedding. Learned absolute positions work well but give the model a hard maximum length: there is no row for position 1025 if you trained with 1024.

Why sinusoids at geometric frequencies make a good position code is explained in [Fourier analysis and the FFT](../math/fourier-analysis#positions-as-rotations).

### Relative positions

What usually matters in language is how far apart two tokens are, not their absolute index. Relative schemes inject the offset $m - n$ between a query at position $m$ and a key at position $n$ directly into the attention computation. Shaw et al. (2018) added learned vectors per offset. ALiBi (Press et al., 2021) adds a penalty to the attention score that grows with distance.

### Rotary position embedding (RoPE)

RoPE (Su et al., 2021) is the scheme used by many current open models, including the LLaMA family. It does not add anything to the embeddings. Instead, inside every attention layer, it **rotates** each query and key vector by an angle proportional to its position, just before the dot product.

Split a vector of even length $d$ into $d/2$ pairs of coordinates. Pair $i$ is rotated in its 2D plane by the angle $m\,\theta_i$, where $m$ is the token's position and $\theta_i = 10000^{-2i/d}$:

$$
\begin{pmatrix} x'_{2i} \\ x'_{2i+1} \end{pmatrix} =
\begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\ \sin m\theta_i & \cos m\theta_i \end{pmatrix}
\begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix}
$$

Write $R_m$ for the full rotation at position $m$. The key fact is what happens to a dot product when both sides are rotated:

$$
\langle R_m q,\; R_n k \rangle = \langle R_{m-n}\, q,\; k \rangle
$$

Rotating both vectors by a common angle does not change their dot product, so only the difference of the angles survives. The attention score between positions $m$ and $n$ therefore depends on the content of $q$ and $k$ and on the **relative offset** $m - n$, and on nothing else. Rotations also preserve length, so RoPE does not change the scale of the vectors. Both facts are checked numerically below.

| Scheme | Where it acts | Encodes | Used by |
|---|---|---|---|
| Sinusoidal | Added to input embeddings | Absolute position | Original transformer |
| Learned absolute | Added to input embeddings | Absolute position | GPT-2, BERT |
| Relative bias | Added to attention scores | Offset between tokens | Shaw et al., T5, ALiBi |
| RoPE | Rotates queries and keys in every layer | Offset between tokens | LLaMA and many later models |

The derivation, and how RoPE is stretched past the training length, are in [Modern LLM architectures](./modern-architectures#rope-derived).

## Step 3: self-attention

### The idea

Each token's vector starts out knowing only about that token. To predict the next word after "The trophy did not fit in the suitcase because it was too", the vector at "it" needs information from "trophy" and "suitcase". **Attention** is the mechanism that moves information between positions.

It works like a soft dictionary lookup. Every position produces three vectors from its current state:

- a **query**: what am I looking for?
- a **key**: what do I contain?
- a **value**: what will I hand over if someone attends to me?

A position compares its query with every key using a dot product. A large dot product means a good match. The scores are turned into weights with a softmax, and the output is the weighted average of the values.

### The formula

Stack the queries, keys and values as rows of matrices $Q, K \in \mathbb{R}^{n \times d_k}$ and $V \in \mathbb{R}^{n \times d_v}$. Scaled dot-product attention is

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V
$$

Read it from the inside out:

1. $QK^\top$ is an $n \times n$ matrix. Entry $(i, j)$ is the dot product of query $i$ with key $j$: how much position $i$ wants to read from position $j$.
2. Divide by $\sqrt{d_k}$ (explained below).
3. The softmax is applied to each row separately, so each row becomes a set of non-negative weights that sum to 1.
4. Multiply by $V$: row $i$ of the result is the weighted average of all value vectors, using row $i$ of the weights.

In **self**-attention the queries, keys and values all come from the same sequence. They are three different learned linear maps of the residual stream: $Q = XW_Q$, $K = XW_K$, $V = XW_V$.

### A worked example

Three tokens, vectors of length 4, and to keep the arithmetic visible, no learned projections: $Q = K = V = X$.

```python
import numpy as np


def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)      # subtract the max for numerical stability
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def attention(Q, K, V, mask=None):
    """Scaled dot-product attention. mask[i, j] is True where i may attend to j."""
    scores = Q @ np.swapaxes(K, -1, -2) / np.sqrt(K.shape[-1])
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)
    weights = softmax(scores, axis=-1)
    return weights @ V, weights


X = np.array([[1.0, 0.0, 1.0, 0.0],
              [0.0, 2.0, 0.0, 2.0],
              [1.0, 1.0, 1.0, 1.0]])

out, weights = attention(X, X, X)

# Raw scores Q K^T / sqrt(4):
assert np.allclose(X @ X.T / 2, [[1, 0, 1], [0, 4, 2], [1, 2, 2]])
# Each row of weights sums to 1.
assert np.allclose(weights.sum(axis=-1), 1.0)
assert np.allclose(weights.round(3), [[0.422, 0.155, 0.422],
                                      [0.016, 0.867, 0.117],
                                      [0.155, 0.422, 0.422]])
# Row 1 of the output is almost a copy of value 1, because token 1 attends mostly to itself.
assert np.allclose(out.round(3), [[0.845, 0.733, 0.845, 0.733],
                                  [0.133, 1.851, 0.133, 1.851],
                                  [0.578, 1.267, 0.578, 1.267]])
```

Token 1 has a score of 4 with itself and at most 2 with the others, so after the softmax it puts 87% of its weight on itself. Token 0 is orthogonal to token 1 (score 0), so it mostly averages itself and token 2.

### Why divide by the square root of the key width

Suppose the entries of a query and a key are independent with mean 0 and variance 1. Their dot product is a sum of $d_k$ such products, so it has mean 0 and variance $d_k$. In a wide model the raw scores would therefore be large in magnitude, the softmax would put almost all its weight on one position, and its gradient would be close to zero. Dividing by $\sqrt{d_k}$ brings the variance back to 1 whatever the width. This is the reason given in the original paper.

### The causal mask

A language model is trained to predict token $t+1$ from tokens $1, \dots, t$. If position $t$ could attend to position $t+1$, it could simply copy the answer. A **causal mask** prevents this: before the softmax, every score where the key is to the right of the query is set to $-\infty$, which becomes a weight of exactly 0.

```python
n = 3
causal = np.tril(np.ones((n, n), dtype=bool))    # True on and below the diagonal
_, masked_weights = attention(X, X, X, mask=causal)

assert np.allclose(masked_weights.round(3), [[1.0,   0.0,   0.0],
                                             [0.018, 0.982, 0.0],
                                             [0.155, 0.422, 0.422]])
```

The first token can only attend to itself. The last token sees everything. Because of the mask, the output at position $t$ depends only on positions up to $t$. That one property is what lets training compute a loss at every position of a sequence in a single forward pass, and it is what makes the [KV cache](./inference) valid at inference time.

### Attention has no sense of order by itself

Here is the permutation check promised earlier. Without positional information and without a mask, shuffling the inputs just shuffles the outputs.

```python
perm = [2, 0, 1]
out_shuffled, _ = attention(X[perm], X[perm], X[perm])
assert np.allclose(out_shuffled, out[perm])
```

### RoPE in code

```python
def rope(x, positions, base=10000.0):
    """Rotate pairs of coordinates of each row of x by angles proportional to its position."""
    half = x.shape[-1] // 2
    theta = base ** (-np.arange(half) / half)             # theta_i = base^(-2i/d)
    angles = positions[:, None] * theta[None, :]          # (n, d/2)
    cos, sin = np.cos(angles), np.sin(angles)
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    rotated = np.empty_like(x)
    rotated[..., 0::2] = x_even * cos - x_odd * sin
    rotated[..., 1::2] = x_even * sin + x_odd * cos
    return rotated


rng = np.random.default_rng(0)
q, k = rng.normal(size=(1, 8)), rng.normal(size=(1, 8))


def rope_score(m, n_pos):
    return (rope(q, np.array([m])) @ rope(k, np.array([n_pos])).T).item()


# Same offset (2), different absolute positions: identical score.
assert np.isclose(rope_score(3, 1), rope_score(10, 8))
assert np.isclose(rope_score(3, 1), rope_score(502, 500))
# A different offset gives a different score.
assert not np.isclose(rope_score(3, 1), rope_score(3, 2))
# Rotation preserves length.
assert np.isclose(np.linalg.norm(rope(q, np.array([7]))), np.linalg.norm(q))
```

## Multi-head attention

One attention operation computes one set of weights per position, so it can express one kind of relationship at a time. **Multi-head attention** runs $h$ attention operations in parallel, each with its own projections, and lets each specialize. In trained models, some heads track syntax, some copy earlier tokens, some attend to the previous token, and many are hard to interpret.

Mechanically:

1. Project $X$ to queries, keys and values of width $d$ as before.
2. Split each into $h$ chunks of width $d_k = d / h$. Each chunk is one head.
3. Run attention separately in each head.
4. Concatenate the $h$ outputs back to width $d$ and apply one more linear map $W_O$.

$$
\text{MultiHead}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)\, W_O,
\qquad \text{head}_i = \text{Attention}(XW_Q^{(i)},\; XW_K^{(i)},\; XW_V^{(i)})
$$

Because each head is $h$ times narrower, multi-head attention costs about the same as one full-width head. It is a way to spend the same budget on several small lookups instead of one large one.

```python
def multi_head_attention(x, Wq, Wk, Wv, Wo, n_heads, mask=None):
    n, d = x.shape
    d_head = d // n_heads

    def split_heads(M):                                   # (n, d) -> (heads, n, d_head)
        return (x @ M).reshape(n, n_heads, d_head).transpose(1, 0, 2)

    per_head, _ = attention(split_heads(Wq), split_heads(Wk), split_heads(Wv), mask)
    merged = per_head.transpose(1, 0, 2).reshape(n, d)    # concatenate the heads
    return merged @ Wo
```

## The MLP block

Attention moves information between positions. The **MLP** (also called the feed-forward network) then processes each position on its own. It is a two-layer network applied to every row of $X$ independently with the same weights:

$$
\text{MLP}(x) = W_2\, \sigma(W_1 x + b_1) + b_2
$$

$W_1$ expands the vector to a wider hidden size, classically $4d$, a nonlinearity $\sigma$ is applied, and $W_2$ projects back to $d$. The original transformer used ReLU. GPT-2 and BERT use GELU. Many recent models use a gated variant called SwiGLU (Shazeer, 2020). Why gated MLPs won, and what replaced the MLP in mixture-of-experts models, is covered in [Modern LLM architectures](./modern-architectures#swiglu-a-gated-mlp).

Two things to remember about the MLP:

- It holds most of the parameters. With a hidden size of $4d$, the MLP has about $8d^2$ weights per block against about $4d^2$ for attention.
- It is the only nonlinearity acting on the content of a token. Without it, a stack of attention layers would be far less expressive.

A useful mental model: attention decides **which** information to gather, and the MLP decides **what to do** with it.

## Residual connections and layer normalization

### Residual connections

Each sub-layer's output is **added** to its input instead of replacing it:

$$
x \leftarrow x + \text{Sublayer}(x)
$$

This is the residual connection from ResNets (He et al., 2015). It does two jobs. First, gradients can flow straight down the addition path from the loss to the earliest layers, which is what makes very deep stacks trainable. Second, it gives the residual-stream picture: each block makes an edit to a shared running state, and information written by an early block stays available to every later block unless something overwrites it.

### Layer normalization

Activations that drift in scale from layer to layer make training unstable. **Layer normalization** (Ba et al., 2016) rescales each token's vector to mean 0 and variance 1 across its $d$ coordinates, then applies a learned gain $\gamma$ and bias $\beta$:

$$
\text{LayerNorm}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta
$$

where $\mu$ and $\sigma^2$ are the mean and variance of the $d$ entries of $x$. Unlike batch normalization, it uses no statistics from other examples or other positions, so it behaves identically in training and inference and for any batch size.

### Pre-norm versus post-norm

The original transformer normalized **after** the residual addition: $x \leftarrow \text{LayerNorm}(x + \text{Sublayer}(x))$. GPT-2 and almost every later LLM normalize **before** the sub-layer and leave the addition path untouched:

$$
x \leftarrow x + \text{Sublayer}(\text{LayerNorm}(x))
$$

Pre-norm keeps the residual path a clean identity, which makes deep models much easier to train (Xiong et al., 2020). It needs one extra LayerNorm after the last block, visible in the diagram at the top.

Many recent models replace LayerNorm with **RMSNorm** (Zhang and Sennrich, 2019), which divides by the root mean square of the vector and skips the mean subtraction and the bias. It is cheaper and works about as well.

## The decoder-only forward pass

Putting the pieces together, one block is:

$$
\begin{aligned}
x &\leftarrow x + \text{MultiHead}(\text{LayerNorm}(x)) \\
x &\leftarrow x + \text{MLP}(\text{LayerNorm}(x))
\end{aligned}
$$

After the last block and the final LayerNorm, the **unembedding** matrix $U \in \mathbb{R}^{d \times V}$ turns each position's vector into $V$ scores called **logits**. A softmax over the logits at position $t$ gives the model's probability distribution for token $t+1$.

Many models reuse the embedding matrix for the output, $U = E^\top$. This is called **weight tying** (Press and Wolf, 2016). It saves $V \cdot d$ parameters.

Here is a complete, tiny GPT-2-style model in NumPy: learned absolute positions, pre-norm blocks, GELU, tied embeddings. The weights are random, so its predictions are meaningless, but the computation is exactly the one a real model performs.

```python
def layer_norm(x, gain, bias, eps=1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return gain * (x - mu) / np.sqrt(var + eps) + bias


def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def init_tiny_gpt(vocab=50, d=16, n_layers=2, max_len=32, seed=0):
    r = np.random.default_rng(seed)
    w = lambda *shape: r.normal(0, 0.02, size=shape)
    blocks = [{
        "ln1_g": np.ones(d), "ln1_b": np.zeros(d),
        "Wq": w(d, d), "Wk": w(d, d), "Wv": w(d, d), "Wo": w(d, d),
        "ln2_g": np.ones(d), "ln2_b": np.zeros(d),
        "W1": w(d, 4 * d), "b1": np.zeros(4 * d), "W2": w(4 * d, d), "b2": np.zeros(d),
    } for _ in range(n_layers)]
    return {"E": w(vocab, d), "P": w(max_len, d), "blocks": blocks,
            "lnf_g": np.ones(d), "lnf_b": np.zeros(d)}


def tiny_gpt_forward(params, token_ids, n_heads=4):
    n = len(token_ids)
    x = params["E"][token_ids] + params["P"][:n]                 # (n, d)
    mask = np.tril(np.ones((n, n), dtype=bool))
    for b in params["blocks"]:
        h = layer_norm(x, b["ln1_g"], b["ln1_b"])
        x = x + multi_head_attention(h, b["Wq"], b["Wk"], b["Wv"], b["Wo"], n_heads, mask)
        h = layer_norm(x, b["ln2_g"], b["ln2_b"])
        x = x + gelu(h @ b["W1"] + b["b1"]) @ b["W2"] + b["b2"]
    x = layer_norm(x, params["lnf_g"], params["lnf_b"])
    return x @ params["E"].T                                     # tied unembedding: (n, vocab)


params = init_tiny_gpt()
tokens = np.array([3, 14, 15, 9, 2, 6])
logits = tiny_gpt_forward(params, tokens)

assert logits.shape == (6, 50)                         # one distribution per position
assert np.allclose(softmax(logits).sum(axis=-1), 1.0)

# Causality: changing the LAST token cannot change the outputs at earlier positions.
changed = tokens.copy()
changed[-1] = 40
logits_changed = tiny_gpt_forward(params, changed)
assert np.allclose(logits[:-1], logits_changed[:-1])
assert not np.allclose(logits[-1], logits_changed[-1])
```

During training, all $n$ rows of the logits are used: row $t$ is compared with the true token $t+1$. During generation, only the last row matters: sample a token from it, append it to the input, and run again. Both are covered in the next two chapters.

## Encoder, decoder and encoder-decoder

The 2017 paper introduced an **encoder-decoder** model for translation. The encoder read the source sentence with unmasked (bidirectional) attention. The decoder generated the translation with causal attention, and had an extra **cross-attention** layer in each block whose queries came from the decoder and whose keys and values came from the encoder output.

Later work kept one half or the other:

| Family | Attention | Trained to | Typical use | Example |
|---|---|---|---|---|
| Encoder-only | Bidirectional | Fill in masked tokens | Classification, embeddings, retrieval | BERT |
| Decoder-only | Causal | Predict the next token | Text generation, chat, agents | GPT family, LLaMA |
| Encoder-decoder | Both, plus cross-attention | Map input text to output text | Translation, summarization | Original transformer, T5 |

A "decoder-only" model is the decoder of the original design with the cross-attention removed, which is the block drawn at the top of this chapter. It won out for general-purpose LLMs largely because next-token prediction over one stream of text is simple, uses every token as a training signal, and expresses any task as "continue this text".

How encoder models are fine-tuned for classification, tagging and question answering is in [Transformer-era NLP](../nlp/transformer-era-nlp).

## Counting parameters and cost

For a block of width $d$ with an MLP hidden size of $4d$:

- Attention: four $d \times d$ matrices ($W_Q, W_K, W_V, W_O$), about $4d^2$.
- MLP: $d \times 4d$ and $4d \times d$, about $8d^2$.

So a block has about $12d^2$ parameters and the whole model about $12Ld^2$ plus the embeddings. The function below counts exactly for GPT-2 small (12 layers, width 768, vocabulary 50,257, context 1,024) and reproduces the 124 million figure of the released checkpoint.

```python
def gpt2_param_count(vocab=50257, d=768, n_layers=12, max_len=1024):
    embeddings = vocab * d + max_len * d                 # token + position (output layer is tied)
    attn = (d * 3 * d + 3 * d) + (d * d + d)             # Q, K, V in one matrix, then the output map
    mlp = (d * 4 * d + 4 * d) + (4 * d * d + d)
    norms = 2 * (2 * d)
    return embeddings + n_layers * (attn + mlp + norms) + 2 * d   # + final LayerNorm


def test_gpt2_param_count():
    assert gpt2_param_count() == 124_439_808
    blocks_exact = 85_054_464                                     # the 12 blocks alone
    assert abs(12 * 12 * 768 ** 2 - blocks_exact) / blocks_exact < 0.002   # 12 L d^2 is a good estimate
```

**Compute.** For a sequence of length $n$:

| Component | Time per block | Why |
|---|---|---|
| Attention | $O(n^2 d)$ | Every position is compared with every other position |
| MLP | $O(n d^2)$ | A fixed amount of work per position |

Attention also stores an $n \times n$ weight matrix per head. The quadratic term is why context length is expensive and why so much engineering goes into long contexts. For short sequences the MLP term dominates. For long ones attention does.

## Common misconceptions

- **"Attention is the whole model."** The title of the paper is a slogan. Without the MLPs, the residual connections and the normalization, the model does not train or perform.
- **"Positional encoding is added once at the bottom."** True for sinusoidal and learned absolute positions. RoPE and relative biases act inside every attention layer.
- **"The model reads left to right, one token at a time."** In a forward pass all positions are processed in parallel. The causal mask, not sequential processing, enforces the left-to-right dependency.
- **"Attention weights explain the model's decision."** They show where one head in one layer reads from. The final output passes through many layers, MLPs and other heads, so a single attention map is weak evidence about why the model produced an output.
- **"Decoder-only models contain no encoder, so they cannot understand input."** The same stack both reads the prompt and writes the continuation. The name refers to the causal mask and the missing cross-attention, not to an inability to process input.
- **"A transformer has memory between calls."** The weights are fixed and the forward pass is a pure function of the input tokens. Anything the model "remembers" is in the tokens you give it. [Memory for agents](../agents/planning-memory-multi-agent) is built outside the model.
- **Confusing $d$, $d_k$ and the MLP width.** $d$ is the residual stream. $d_k = d/h$ is per head. The MLP hidden size is typically $4d$.
- **Forgetting the mask or the scaling when writing attention from scratch.** These are the two most common omissions. The code runs without them and silently computes the wrong thing.

## Explain it simply

A language model plays one game: look at some text and guess the next word-piece. A transformer is a machine for playing that game well.

Picture a room full of people, one per word in the sentence, each holding a notepad about their own word. They repeat two steps many times. In the first step, everyone looks around the room and copies down useful notes from the people who matter to them. The word "it" looks for the noun it refers to. A verb looks for its subject. That is attention: each person asks a question (the query), everyone else holds up a label (the key), and the people with matching labels hand over their notes (the values). In the second step, everyone sits quietly and thinks about the notes they just collected, rewriting their notepad. That is the MLP.

Two rules keep the game honest and stable. Nobody may look at people standing to their right, because those are the words still to be guessed (the causal mask). And nobody erases their notepad: they only add to it (the residual connection), with a quick tidy-up before each step so the handwriting stays the same size (layer norm). Because looking around the room ignores where people stand, each person also gets told their place in line (positional information).

After enough rounds, the last person's notepad contains enough about the whole sentence to make a good guess at what comes next.

## Practice questions

1. Write the formula for scaled dot-product attention and give the shape of every matrix in it for a sequence of length $n$.
2. Why is the dot product divided by $\sqrt{d_k}$?
3. What does the causal mask do, and how is it implemented?
4. Why does a transformer need positional information at all?
5. In one or two sentences, how does RoPE encode position, and why does the attention score end up depending only on relative position?
6. What is the difference between pre-norm and post-norm, and which do modern LLMs use?
7. Why use several attention heads instead of one, and what does it cost?
8. Roughly how many parameters does one block of width $d$ have, and which sub-layer has more?
9. What is the time complexity of self-attention in the sequence length, and why?
10. What distinguishes encoder-only, decoder-only and encoder-decoder transformers?

::: details Answers
1. $\text{softmax}(QK^\top / \sqrt{d_k})\,V$. $Q$ and $K$ are $n \times d_k$, so $QK^\top$ is $n \times n$. The softmax is over each row. $V$ is $n \times d_v$, so the output is $n \times d_v$.
2. With roughly unit-variance entries, the dot product of two $d_k$-dimensional vectors has variance $d_k$. Large scores saturate the softmax and shrink its gradients. Dividing by $\sqrt{d_k}$ keeps the variance near 1 regardless of width.
3. It stops position $i$ from attending to any position $j > i$, so a prediction cannot look at the token it is supposed to predict. It is implemented by setting those scores to $-\infty$ before the softmax, which makes their weights exactly 0.
4. Attention is permutation equivariant: shuffling the input shuffles the output and changes nothing else. Without positional information the model could not distinguish different orderings of the same tokens.
5. RoPE rotates each pair of coordinates of the query and key by an angle proportional to the token's position, in every attention layer. A dot product is unchanged when both vectors are rotated by the same angle, so only the difference of the two rotation angles, which is proportional to $m - n$, affects the score.
6. Post-norm applies LayerNorm after the residual addition. Pre-norm applies it to the input of each sub-layer and leaves the addition path as a pure identity. Modern LLMs use pre-norm because it trains more stably at depth, with one extra normalization after the last block.
7. Each head computes its own attention pattern, so several heads can track several relationships at once. Each head has width $d/h$, so the total cost is about the same as a single head of width $d$.
8. About $12d^2$: roughly $4d^2$ in attention and $8d^2$ in the MLP (with a $4d$ hidden layer). The MLP has more.
9. $O(n^2 d)$ per block, because every one of the $n$ queries is compared with all $n$ keys. Memory for the attention weights is $O(n^2)$ per head.
10. Encoder-only models use bidirectional attention and are trained to fill in masked tokens, which suits classification and embeddings. Decoder-only models use causal attention and are trained to predict the next token, which suits generation. Encoder-decoder models have both, connected by cross-attention, and map an input sequence to an output sequence.
:::

## Suggested exercises

- Reimplement `attention` and `tiny_gpt_forward` from a blank file without looking. Check your version against the assertions in this chapter.
- Replace the learned position matrix in `tiny_gpt_forward` with `rope` applied to the per-head queries and keys, and confirm the causality test still passes.
- Write a function that returns the attention weights of every head, and verify that every row sums to 1 and every entry above the diagonal is 0.
- Derive the $12Ld^2$ estimate yourself, then compute how the count changes if the MLP hidden size is $8d/3$ with three matrices (the SwiGLU layout).

## Further reading

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017). The original transformer: scaled dot-product attention, multi-head attention, sinusoidal positions.
- Su et al., [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) (2021). RoPE.
- Shaw, Uszkoreit and Vaswani, [Self-Attention with Relative Position Representations](https://arxiv.org/abs/1803.02155) (2018), and Press, Smith and Lewis, [Train Short, Test Long: Attention with Linear Biases](https://arxiv.org/abs/2108.12409) (2021). Relative position schemes.
- He et al., [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) (2015). Residual connections.
- Ba, Kiros and Hinton, [Layer Normalization](https://arxiv.org/abs/1607.06450) (2016). Zhang and Sennrich, [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) (2019).
- Xiong et al., [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745) (2020). Pre-norm versus post-norm.
- Hendrycks and Gimpel, [Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415) (2016). Shazeer, [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) (2020). MLP activations.
- Press and Wolf, [Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859) (2016). Weight tying.
- Radford et al., [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (2019). GPT-2, a pre-norm decoder-only model.
- Touvron et al., [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971) (2023). A widely copied recipe: pre-norm with RMSNorm, SwiGLU and RoPE.
- Devlin et al., [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805) (2018). The encoder-only family.
- Andrej Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT) (MIT license). A short, readable GPT-2 implementation to compare your own against.
