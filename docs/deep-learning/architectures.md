---
title: "CNNs, RNNs and attention"
description: "Why network shape matters: convolutions for images, recurrent networks, LSTMs and GRUs for sequences, residual connections, and attention, with NumPy code."
---

# CNNs, RNNs and attention

A network's **architecture** builds assumptions about the data into its shape: **CNNs** for images share weights across positions, **RNNs and LSTMs** for sequences carry a hidden state through time, and **attention** lets every position look directly at every other.

## Where this fits

The [multilayer perceptron](./backpropagation) treats its input as a flat list of numbers with no structure. Every input is wired to every hidden unit, and the network has to discover from data alone that neighboring pixels are related or that word order matters. It can do that in principle. In practice it needs far too many parameters and far too much data.

An **architecture** is a way of building what you already know about the data into the wiring of the network, so that it does not have to be learned. This built-in assumption is called an **inductive bias**. This chapter covers the three most important ones, in the order they were developed, and each solves a problem the previous one could not:

| Architecture | Data | Built-in assumption | Problem left over |
|---|---|---|---|
| MLP | Flat vectors | None | Too many parameters, ignores structure |
| CNN | Grids (images) | Useful patterns are local and can appear anywhere | Fixed-size grids. Not natural for sequences of varying length |
| RNN, LSTM, GRU | Sequences | Process in order, carrying a memory | Memory is a bottleneck. Slow, hard to parallelize, forgets |
| Attention | Sets and sequences | Any element may need any other, so let it look directly | Cost grows with the square of the length |

The chapter ends at attention, which is the bridge to [Transformers in detail](../llms/transformers). A transformer is attention plus the pieces from the last two chapters: MLPs, [layer normalization](./training-techniques#layer-normalization) and the residual connections introduced below.

**Course mapping.** CS 6301 Special Topics (Deep Learning) at UT Dallas. Convolutional networks continue in CS 6384 (Computer Vision): see [CNNs, detection and segmentation](../computer-vision/cnns-detection-and-segmentation). Recurrent networks and attention continue in CS 6320 (Natural Language Processing): see [Pre-transformer NLP](../nlp/pre-transformer-nlp).

## Convolutional neural networks

### The problem with dense layers on images

A modest color image is 224 by 224 pixels with 3 channels: 150,528 numbers. One dense layer from that input to 64 hidden units has about 9.6 million weights, and that layer would still be absurdly small. Worse, a dense layer has no notion that two pixels are next to each other. If you scrambled the pixel order of every image in the same way, an MLP would learn exactly as well, which shows that it is ignoring the image's most important property.

Two facts about images suggest a better design:

1. **Locality.** Useful low-level features (edges, corners, textures) depend on small neighborhoods of pixels.
2. **Translation invariance.** An edge is an edge wherever it appears. A detector that is useful in one corner is useful everywhere.

### The convolution operation

A **convolution** slides a small grid of weights, called a **kernel** or **filter**, across the image. At each position it multiplies the kernel by the patch of image underneath, element by element, and sums the results into one output number. The grid of outputs is a **feature map**: it shows where in the image the kernel's pattern occurs.

A small example. A 3 by 3 image region and a 2 by 2 kernel give a 2 by 2 output:

$$
\begin{bmatrix} 1 & 2 & 0 \\ 0 & 1 & 3 \\ 2 & 1 & 0 \end{bmatrix}
\ast
\begin{bmatrix} 1 & 0 \\ 0 & -1 \end{bmatrix}
=
\begin{bmatrix} 0 & -1 \\ -1 & 1 \end{bmatrix}
$$

The top-left output is $1\cdot 1 + 2\cdot 0 + 0\cdot 0 + 1\cdot(-1) = 0$. Slide one step right: $2\cdot 1 + 0 + 0 + 3\cdot(-1) = -1$. And so on.

<figure>
<svg viewBox="0 0 380 176" width="380" role="img" aria-label="A 5 by 5 input grid with a 3 by 3 window highlighted in its top-left corner, an arrow through a 3 by 3 kernel, and a 3 by 3 output grid with its top-left cell highlighted">
  <defs><marker id="cnnArr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="currentColor" fill-opacity="0.35">
    <rect x="10" y="30" width="66" height="66"/>
    <rect x="280" y="52" width="22" height="22"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1">
    <rect x="10" y="30" width="110" height="110"/>
    <path d="M32 30 V140 M54 30 V140 M76 30 V140 M98 30 V140 M10 52 H120 M10 74 H120 M10 96 H120 M10 118 H120"/>
    <rect x="168" y="52" width="66" height="66" stroke-width="2"/>
    <path d="M190 52 V118 M212 52 V118 M168 74 H234 M168 96 H234"/>
    <rect x="280" y="52" width="66" height="66"/>
    <path d="M302 52 V118 M324 52 V118 M280 74 H346 M280 96 H346"/>
    <path d="M126 85 L160 85" marker-end="url(#cnnArr)"/>
    <path d="M240 85 L272 85" marker-end="url(#cnnArr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="65" y="162">input, 5 × 5</text>
    <text x="201" y="140">kernel, 3 × 3</text>
    <text x="201" y="158">(9 shared weights)</text>
    <text x="313" y="140">output, 3 × 3</text>
    <text x="143" y="76">×, sum</text>
  </g>
</svg>
<figcaption>The shaded 3 × 3 window of the input is multiplied by the kernel and summed to give the shaded output cell. The window then slides, reusing the same nine weights at every position.</figcaption>
</figure>

```python
import numpy as np


def conv2d(image, kernel, stride=1, padding=0):
    """A plain 2D convolution (strictly, cross-correlation, as in every deep learning library)."""
    if padding:
        image = np.pad(image, padding)
    kh, kw = kernel.shape
    out_h = (image.shape[0] - kh) // stride + 1
    out_w = (image.shape[1] - kw) // stride + 1
    out = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            patch = image[i * stride:i * stride + kh, j * stride:j * stride + kw]
            out[i, j] = np.sum(patch * kernel)
    return out


small = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 3.0], [2.0, 1.0, 0.0]])
assert np.array_equal(conv2d(small, np.array([[1.0, 0.0], [0.0, -1.0]])), [[0, -1], [-1, 1]])
```

A kernel is a pattern detector. This one responds to a vertical edge, dark on the left and bright on the right:

```python
image = np.array([[0, 0, 0, 1, 1, 1]] * 6, dtype=float)       # left half dark, right half bright
vertical_edge = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=float)

response = conv2d(image, vertical_edge)
assert response.shape == (4, 4)
assert np.array_equal(response[0], [0, 3, 3, 0])               # strong response exactly at the edge
```

Before deep learning, people designed such kernels by hand. In a CNN **the kernel values are the weights, and they are learned by backpropagation**. The network discovers which patterns are worth detecting.

### Why this is such a good idea

**Parameter sharing.** The same kernel is used at every position. A layer of 64 kernels of size 3 by 3 over a 3-channel image has $3 \cdot 3 \cdot 3 \cdot 64 + 64 = 1{,}792$ parameters, whatever the image size. The dense layer above had 9.6 million.

```python
conv_params = 3 * 3 * 3 * 64 + 64
dense_params = 224 * 224 * 3 * 64 + 64
assert conv_params == 1792 and dense_params == 9_633_856
```

**Sparse, local connections.** Each output depends only on a small patch, matching the locality of image features.

**Translation equivariance.** Shift the input and the feature map shifts by the same amount. A pattern is detected wherever it is, without having to be learned separately for each location.

```python
def test_convolution_is_translation_equivariant():
    rng = np.random.default_rng(0)
    img, kernel = rng.normal(size=(8, 8)), rng.normal(size=(3, 3))
    shifted = np.roll(img, 1, axis=1)                          # move the image one pixel to the right
    assert np.allclose(conv2d(shifted, kernel)[:, 1:], conv2d(img, kernel)[:, :-1])
```

### Stride, padding and output size

- **Padding** $P$ adds a border of zeros around the input so the kernel can be centered on edge pixels. Without it, every layer shrinks the feature map.
- **Stride** $S$ is how far the kernel moves per step. A stride of 2 halves the output's height and width.

For input size $N$, kernel size $K$, padding $P$ and stride $S$, the output size along that dimension is

$$
\left\lfloor \frac{N + 2P - K}{S} \right\rfloor + 1
$$

With a 3 by 3 kernel, padding 1 and stride 1, the output is the same size as the input ("same" padding).

```python
assert conv2d(image, vertical_edge, padding=1).shape == (6, 6)     # (6 + 2 - 3) / 1 + 1 = 6
assert conv2d(image, vertical_edge, stride=2).shape == (2, 2)      # floor((6 - 3) / 2) + 1 = 2
```

A stride is downsampling, and downsampling can alias; see [Fourier analysis and the FFT](../math/fourier-analysis#stride-and-pooling-in-cnns-are-downsampling).

### Channels

Real inputs and feature maps have depth. A color image has 3 **channels**. A kernel spans all the input channels, so its shape is $K \times K \times C_{\text{in}}$, and each kernel produces one output channel. A layer with $C_{\text{out}}$ kernels has

$$
K \cdot K \cdot C_{\text{in}} \cdot C_{\text{out}} + C_{\text{out}}
$$

parameters and produces $C_{\text{out}}$ feature maps, one per learned pattern. A **1 by 1 convolution** looks at a single position across all channels: it mixes channels without looking at neighbors, and is used to change the number of channels cheaply.

### Pooling

A **pooling** layer shrinks a feature map by summarizing small windows. **Max pooling** keeps the largest value in each window (usually 2 by 2 with stride 2). It has no parameters. It reduces computation, and it makes the result insensitive to small shifts: if a feature moves by a pixel, the maximum over its window is usually unchanged.

```python
def max_pool(x, size=2):
    h, w = x.shape
    return x[:h // size * size, :w // size * size].reshape(h // size, size, w // size, size).max(axis=(1, 3))


assert np.array_equal(max_pool(np.arange(16.0).reshape(4, 4)), [[5, 7], [13, 15]])
```

**Global average pooling** averages each whole feature map down to one number. It is commonly used before the final classification layer, replacing large dense layers.

### The shape of a CNN

A typical convolutional network repeats a block (convolution, normalization, ReLU), occasionally downsampling with pooling or a stride of 2, and ends with a classifier:

```text
image → [conv → norm → ReLU] × several → downsample → ... → global average pool → linear → softmax
```

As you go deeper, the spatial size shrinks and the number of channels grows. Each unit's **receptive field**, the region of the original image that can affect it, grows with depth: stacking 3 by 3 convolutions lets a unit in layer 2 see a 5 by 5 region, in layer 3 a 7 by 7 region, and so on. Early layers detect edges and colors, middle layers detect textures and parts, and late layers detect whole objects. The hierarchy of features is learned, not designed.

### Residual connections

By the mid-2010s it was clear that deeper networks should be better, and equally clear that very deep plain networks were *worse*, even on the training set. That is not overfitting. It is an optimization failure: gradients passing through dozens of layers get multiplied into uselessness (the compounding-product problem from [backpropagation](./backpropagation#the-general-equations)).

A **residual connection** (skip connection) changes what a block computes. Instead of outputting a new representation $F(x)$, it outputs the input plus a correction:

$$
y = x + F(x)
$$

Two reasons this works:

- **The gradient has a shortcut.** The derivative of $y$ with respect to $x$ is $I + \partial F/\partial x$. The identity term carries the gradient straight back through the block no matter what $F$ does. Stack fifty blocks and there is still a direct path from the loss to the first layer.
- **Doing nothing is easy.** If a block is not needed, it only has to learn $F(x) = 0$, which is much easier than learning to reproduce its input exactly. So adding layers cannot easily make things worse.

The effect on the gradient, through 50 layers with small random weight matrices:

```python
def gradient_scale_through_layers(residual, depth=50, n=64, seed=0):
    """Largest singular value of the product of the layer Jacobians: how much a gradient can survive."""
    rng = np.random.default_rng(seed)
    jacobian = np.eye(n)
    for _ in range(depth):
        W = rng.normal(0, 0.5 / np.sqrt(n), (n, n))
        jacobian = ((np.eye(n) + W) if residual else W) @ jacobian
    return float(np.linalg.norm(jacobian, 2))


assert gradient_scale_through_layers(residual=False) < 1e-10      # plain stack: the gradient is gone
assert gradient_scale_through_layers(residual=True) > 1           # with skip connections: it survives
```

(With skip connections the scale can grow instead, which is one reason residual networks are paired with [normalization](./training-techniques#normalization).)

Residual networks (ResNets) made it routine to train networks with a hundred or more layers. Skip connections are now in almost every deep architecture, including every transformer block.

A residual block can be read as one Euler step of an ODE; see [Numerical methods](../math/numerical-methods#residual-networks-and-neural-odes).

### Where CNNs stand

CNNs remain strong and efficient for images, audio spectrograms and other grid-like data, especially when data or compute is limited. Vision transformers, which apply attention to image patches, match or beat them at large scale, because with enough data the model can learn locality instead of having it built in. See [Vision transformers and CLIP](../computer-vision/vision-transformers-and-clip).

## Recurrent neural networks

Recurrent and transformer models for forecasting are surveyed in [Time series and forecasting](../ml/time-series#deep-forecasters-briefly).

### Sequences need a different shape

Text, speech and time series have two properties a CNN or MLP does not handle naturally: the length varies, and the meaning of an element depends on what came before it, sometimes long before.

A **recurrent neural network (RNN)** reads a sequence one element at a time and keeps a **hidden state** $h_t$, a vector that summarizes everything seen so far. At each step it combines the previous state with the new input:

$$
h_t = \tanh\big(W_{xh}\, x_t + W_{hh}\, h_{t-1} + b\big)
$$

The crucial design choice is that **the same weights are used at every time step**. This is parameter sharing across time, just as a convolution shares weights across space. It lets one set of weights process sequences of any length.

<figure>
<svg viewBox="0 0 400 190" width="400" role="img" aria-label="An RNN unrolled over three time steps. Each step is a box that receives an input x from below and the previous hidden state from the left, and passes its hidden state to the right. All boxes share the same weights.">
  <defs><marker id="rnnArr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="46" y="70" width="76" height="44" rx="6"/>
    <rect x="162" y="70" width="76" height="44" rx="6"/>
    <rect x="278" y="70" width="76" height="44" rx="6"/>
    <path d="M6 92 L42 92" marker-end="url(#rnnArr)"/>
    <path d="M122 92 L158 92" marker-end="url(#rnnArr)"/>
    <path d="M238 92 L274 92" marker-end="url(#rnnArr)"/>
    <path d="M354 92 L392 92" marker-end="url(#rnnArr)"/>
    <path d="M84 160 L84 118" marker-end="url(#rnnArr)"/>
    <path d="M200 160 L200 118" marker-end="url(#rnnArr)"/>
    <path d="M316 160 L316 118" marker-end="url(#rnnArr)"/>
    <path d="M84 70 L84 30" marker-end="url(#rnnArr)"/>
    <path d="M200 70 L200 30" marker-end="url(#rnnArr)"/>
    <path d="M316 70 L316 30" marker-end="url(#rnnArr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="14" text-anchor="middle">
    <text x="84" y="97">RNN cell</text><text x="200" y="97">RNN cell</text><text x="316" y="97">RNN cell</text>
    <text x="84" y="180">x₁</text><text x="200" y="180">x₂</text><text x="316" y="180">x₃</text>
    <text x="84" y="22">h₁</text><text x="200" y="22">h₂</text><text x="316" y="22">h₃</text>
    <text x="22" y="84">h₀</text><text x="140" y="84">h₁</text><text x="256" y="84">h₂</text><text x="374" y="84">h₃</text>
  </g>
</svg>
<figcaption>An RNN "unrolled" through time. It is one cell, with one set of weights, applied repeatedly. The hidden state is the only thing passed from one step to the next.</figcaption>
</figure>

```python
def rnn_forward(xs, W_xh, W_hh, b):
    h = np.zeros(W_hh.shape[0])
    states = []
    for x in xs:                                   # one step per sequence element, same weights each time
        h = np.tanh(W_xh @ x + W_hh @ h + b)
        states.append(h)
    return np.array(states)


rng = np.random.default_rng(0)
W_xh, W_hh, b_h = rng.normal(size=(4, 3)), rng.normal(size=(4, 4)), np.zeros(4)
assert rnn_forward(rng.normal(size=(5, 3)), W_xh, W_hh, b_h).shape == (5, 4)
assert rnn_forward(rng.normal(size=(12, 3)), W_xh, W_hh, b_h).shape == (12, 4)    # any length, same weights
```

Depending on the task you use the hidden states differently: the last state for classifying a whole sequence, every state for labeling each element, or a second RNN that generates an output sequence from the last state (an encoder-decoder, discussed below).

### Training: backpropagation through time

Unrolled over $T$ steps, an RNN is just a very deep network with $T$ layers that happen to share weights. Ordinary backpropagation applies. It is called **backpropagation through time (BPTT)**, and since the weights are shared, each weight's gradient is the sum of its contributions from every time step. For very long sequences, gradients are only propagated back a fixed number of steps (truncated BPTT) to bound the cost.

### The vanishing and exploding gradient problem

The gradient from a loss at step $T$ back to the hidden state at step $t$ is a product of one Jacobian per step in between:

$$
\frac{\partial h_T}{\partial h_t} = \prod_{k=t+1}^{T} \frac{\partial h_k}{\partial h_{k-1}}
= \prod_{k=t+1}^{T} \operatorname{diag}\big(1 - h_k^2\big)\, W_{hh}
$$

It is **the same matrix $W_{hh}$ multiplied in again and again**, along with tanh derivatives that are at most 1. If that repeated factor shrinks vectors even slightly, the product goes to zero exponentially fast in the distance $T - t$. If it stretches them, the product blows up. The simplest illustration uses a matrix that scales every direction by exactly 0.9 or 1.1:

```python
def repeated_product_norm(scale, steps=50, n=32, seed=0):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))          # a rotation: preserves lengths
    return float(np.linalg.norm(np.linalg.matrix_power(scale * Q, steps), 2))


assert np.isclose(repeated_product_norm(0.9), 0.9 ** 50)   # 0.005: vanishing
assert np.isclose(repeated_product_norm(1.0), 1.0)         # exactly balanced
assert np.isclose(repeated_product_norm(1.1), 1.1 ** 50)   # 117: exploding
```

And with a real tanh RNN and random weights:

```python
def rnn_gradient_norms(weight_scale, steps=50, n=32, seed=0):
    """Norm of d h_t / d h_0 as t grows."""
    rng = np.random.default_rng(seed)
    W = rng.normal(0, weight_scale / np.sqrt(n), (n, n))
    inputs = rng.normal(size=(steps, n))
    h, jacobian, norms = np.zeros(n), np.eye(n), []
    for t in range(steps):
        h = np.tanh(W @ h + inputs[t])
        jacobian = (np.diag(1 - h ** 2) @ W) @ jacobian
        norms.append(float(np.linalg.norm(jacobian)))
    return norms


vanishing = rnn_gradient_norms(1.0)
assert vanishing[9] < 0.1 and vanishing[49] < 1e-8          # 50 steps back: effectively zero
assert rnn_gradient_norms(3.0)[49] > 1e4                    # larger weights: explodes instead
```

The consequences are different for the two cases:

- **Exploding gradients** are loud. The loss spikes or becomes NaN. The fix is simple: [gradient clipping](./training-and-debugging#gradient-clipping), which rescales any gradient whose norm exceeds a threshold.
- **Vanishing gradients** are silent. Training proceeds, but the weights receive no signal about events more than a few steps back, so the network never learns **long-range dependencies**. In "The keys that I left on the kitchen table yesterday **are** missing", the verb must agree with "keys", eight words earlier. A plain RNN struggles to learn that. Clipping cannot help. It needs a different architecture.

### LSTMs

The **long short-term memory (LSTM)** network fixes vanishing gradients by changing how memory is updated. A plain RNN *rewrites* its entire state at every step by pushing it through a matrix and a tanh. An LSTM adds a second state, the **cell state** $c_t$, that is updated mostly by **addition**, and uses **gates** to control what is written to it, kept in it, and read from it.

A gate is a vector of numbers between 0 and 1, produced by a sigmoid, that multiplies another vector element by element: 0 blocks, 1 lets through. With $[h_{t-1}, x_t]$ meaning the two vectors joined together:

$$
\begin{aligned}
f_t &= \sigma\big(W_f [h_{t-1}, x_t] + b_f\big) && \text{forget gate: what to keep of the old cell} \\
i_t &= \sigma\big(W_i [h_{t-1}, x_t] + b_i\big) && \text{input gate: how much new content to write} \\
\tilde{c}_t &= \tanh\big(W_c [h_{t-1}, x_t] + b_c\big) && \text{candidate content} \\
c_t &= f_t \odot c_{t-1} + i_t \odot \tilde{c}_t && \text{new cell state} \\
o_t &= \sigma\big(W_o [h_{t-1}, x_t] + b_o\big) && \text{output gate: what to reveal} \\
h_t &= o_t \odot \tanh(c_t) && \text{new hidden state}
\end{aligned}
$$

The line that matters is the cell update, $c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$. Along the cell state, the derivative of $c_t$ with respect to $c_{t-1}$ is just $f_t$. There is no repeated weight matrix and no squashing function on that path. When the forget gate is close to 1, the cell state, and the gradient flowing back along it, passes through unchanged for as many steps as needed. The cell state is a conveyor belt that information can ride for a long time, and the network *learns* when to load, hold and unload it.

This is the same idea as a [residual connection](#residual-connections): an additive path that lets gradients skip the multiplicative machinery. LSTMs came first, by about two decades.

```python
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def lstm_step(x, h, c, W, b):
    """One LSTM step. W maps the joined [h, x] to the four gate pre-activations, stacked."""
    n = len(h)
    z = W @ np.concatenate([h, x]) + b
    f, i, o = sigmoid(z[:n]), sigmoid(z[n:2 * n]), sigmoid(z[2 * n:3 * n])
    candidate = np.tanh(z[3 * n:])
    c_new = f * c + i * candidate
    return o * np.tanh(c_new), c_new


# Biases set so the forget gate is open (about 1) and the input gate is closed (about 0).
n_hidden = 4
W_lstm = np.zeros((4 * n_hidden, n_hidden + 3))
b_lstm = np.concatenate([np.full(n_hidden, 10.0), np.full(n_hidden, -10.0), np.zeros(2 * n_hidden)])

memory = np.array([1.0, -2.0, 0.5, 3.0])
h, c = np.zeros(n_hidden), memory.copy()
for t in range(100):
    h, c = lstm_step(np.random.default_rng(t).normal(size=3), h, c, W_lstm, b_lstm)
assert np.allclose(c, memory, atol=0.02)                # after 100 steps the memory is intact

# A plain recurrent update cannot hold a value: it is squashed and rescaled at every step.
h_plain = memory.copy()
for t in range(100):
    h_plain = np.tanh(0.9 * h_plain)
assert np.allclose(h_plain, 0, atol=1e-3)               # after 100 steps it is gone
```

A practical detail that follows from this: the forget gate's bias is often initialized to a positive value, so that the network starts out remembering by default.

### GRUs

The **gated recurrent unit (GRU)** is a simplification with two gates and no separate cell state:

$$
\begin{aligned}
z_t &= \sigma\big(W_z [h_{t-1}, x_t]\big) && \text{update gate} \\
r_t &= \sigma\big(W_r [h_{t-1}, x_t]\big) && \text{reset gate} \\
\tilde{h}_t &= \tanh\big(W [r_t \odot h_{t-1},\ x_t]\big) && \text{candidate state} \\
h_t &= (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t && \text{blend old and new}
\end{aligned}
$$

The update gate does the job of the LSTM's forget and input gates together: it decides how much of the old state to keep and fills the rest with new content. The last line is again an additive, interpolating update, which is what keeps gradients alive.

| | Plain RNN | LSTM | GRU |
|---|---|---|---|
| States | Hidden | Hidden and cell | Hidden |
| Gates | None | 3 (forget, input, output) | 2 (update, reset) |
| Parameters, for the same hidden size | 1× | About 4× | About 3× |
| Long-range memory | Poor | Good | Good |

GRUs are a little cheaper and often perform about as well. Neither consistently beats the other.

### What recurrent networks could not fix

Gated RNNs dominated sequence modeling for years, but three limits remained:

1. **Sequential computation.** Step $t$ cannot start until step $t-1$ has finished. That is slow, and it wastes hardware designed to do many things at once (see [GPU architecture](../gpu-performance/gpu-architecture)).
2. **Long paths.** Information from 200 steps ago must survive 200 updates. Gates make that possible, not easy.
3. **The bottleneck.** In an encoder-decoder model for translation, the encoder RNN reads the source sentence and hands the decoder a single fixed-size vector, its final hidden state. An entire sentence, of any length, squeezed into one vector.

Attention was invented to remove the third limit. It turned out to remove all three.

## Attention

### The idea

Go back to the translation bottleneck. While producing each output word, the decoder really needs to consult particular words of the input: the subject when choosing a verb form, the matching noun when translating an adjective. So do not throw away the encoder's hidden states. Keep all of them, and at each output step let the decoder **look back over all of them and take a weighted average**, with the weights computed on the fly to reflect which input positions are relevant right now.

That is **attention**: a learned, content-based lookup. The model does not retrieve one item. It retrieves a blend of all items, weighted by relevance. Because the weights are produced by a softmax, the whole thing is differentiable and trains with backpropagation.

### Queries, keys and values

The standard formulation borrows vocabulary from databases:

- A **query** $q$ describes what the current position is looking for.
- Each item in memory has a **key** $k_i$ that describes what it contains, and a **value** $v_i$ that is the content to be retrieved.

In a dictionary lookup, a query matches exactly one key and returns its value. Attention is a soft version: score every key against the query, turn the scores into weights that sum to 1, and return the weighted average of the values.

**Scaled dot-product attention** uses the dot product as the score, since the dot product of two vectors is large when they point the same way:

$$
\text{score}_i = \frac{q^\top k_i}{\sqrt{d_k}}, \qquad
\alpha = \operatorname{softmax}(\text{scores}), \qquad
\text{output} = \sum_i \alpha_i\, v_i
$$

where $d_k$ is the dimension of the keys. For many queries at once, stack queries, keys and values as the rows of matrices $Q$, $K$ and $V$:

$$
\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V
$$

### A worked example

Three items in memory, with 2-dimensional keys and values, and one query:

$$
K = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}, \qquad
V = \begin{bmatrix} 10 & 0 \\ 0 & 10 \\ 5 & 5 \end{bmatrix}, \qquad
q = \begin{bmatrix} 1 & 0 \end{bmatrix}
$$

**Scores.** The dot products of $q$ with the three keys are 1, 0 and 1. Dividing by $\sqrt{2}$ gives $0.707,\ 0,\ 0.707$.

**Weights.** Softmax: $e^{0.707} \approx 2.028$ and $e^{0} = 1$, so the sum is $5.056$ and the weights are $0.401,\ 0.198,\ 0.401$. The two keys that match the query get twice the weight of the one that does not.

**Output.** $0.401 \cdot (10, 0) + 0.198 \cdot (0, 10) + 0.401 \cdot (5, 5) = (6.02,\ 3.98)$.

```python
def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def attention(Q, K, V):
    scores = Q @ K.T / np.sqrt(K.shape[-1])
    weights = softmax(scores)                    # one row of weights per query, each row sums to 1
    return weights @ V, weights


K_mem = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
V_mem = np.array([[10.0, 0.0], [0.0, 10.0], [5.0, 5.0]])

out, weights = attention(np.array([[1.0, 0.0]]), K_mem, V_mem)
assert np.allclose(weights, [[0.401, 0.198, 0.401]], atol=1e-3)
assert np.allclose(out, [[6.02, 3.98]], atol=0.01)

# A "louder" query makes the lookup sharper: the non-matching key gets almost no weight.
_, sharp = attention(np.array([[10.0, 0.0]]), K_mem, V_mem)
assert sharp[0, 1] < 0.001
```

### Why divide by the square root of the key dimension

If the entries of $q$ and $k$ are independent with variance 1, their dot product is a sum of $d_k$ terms and has variance $d_k$, so typical scores grow like $\sqrt{d_k}$. Large scores push the softmax into a regime where one weight is nearly 1 and the rest are nearly 0. There the softmax is saturated and its gradient is almost zero, the same disease as a saturated sigmoid. Dividing by $\sqrt{d_k}$ brings the scores back to unit variance.

```python
rng = np.random.default_rng(0)
d_k = 512
dots = (rng.normal(size=(10000, d_k)) * rng.normal(size=(10000, d_k))).sum(axis=1)
assert abs(dots.std() - np.sqrt(d_k)) < 1                    # spread grows like sqrt(d_k), about 22.6
assert abs((dots / np.sqrt(d_k)).std() - 1) < 0.05           # after scaling: about 1

raw_scores = rng.normal(size=10) * np.sqrt(d_k)
assert softmax(raw_scores).max() > 0.99                      # unscaled: winner takes all, gradient vanishes
assert softmax(raw_scores / np.sqrt(d_k)).max() < 0.6        # scaled: a usable spread of weights
```

### Self-attention

In the translation setting, queries come from the decoder and keys and values come from the encoder. That is **cross-attention**. The step that led to the transformer was to apply attention *within* a single sequence: every position produces a query, a key and a value from its own vector, and attends to all positions of the same sequence. This is **self-attention**.

In "The animal did not cross the street because **it** was too tired", the representation of "it" should absorb information from "animal". Self-attention lets "it" issue a query that matches the key of "animal" and pull in its value, in one step, regardless of how far apart the two words are.

In practice $Q$, $K$ and $V$ are three different learned linear projections of the same input $X$:

$$
Q = X W_Q, \qquad K = X W_K, \qquad V = X W_V
$$

Compare the three architectures on what matters for sequences:

| | RNN | CNN | Self-attention |
|---|---|---|---|
| Path length between two positions $n$ apart | $O(n)$ steps | $O(\log n)$ to $O(n)$ layers | 1 step |
| Computation across positions | Sequential | Parallel | Parallel |
| Cost per layer | $O(n \cdot d^2)$ | $O(k \cdot n \cdot d^2)$ | $O(n^2 \cdot d)$ |
| Knows about order | Built in | Built in (locally) | No |

The path length of 1 is what kills the vanishing-gradient problem for long-range dependencies: there is nothing to vanish through. The parallelism is what made it practical to train on enormous datasets. The price is the $n^2$ cost of comparing every position with every other.

### Attention has no sense of order

The last row of the table is important. Self-attention treats its input as a *set*. Shuffle the positions and each position's output is the same vector as before, just shuffled along with it:

```python
def test_self_attention_ignores_order():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5, 8))
    out, _ = attention(X, X, X)
    perm = rng.permutation(5)
    out_shuffled, _ = attention(X[perm], X[perm], X[perm])
    assert np.allclose(out[perm], out_shuffled)
```

"Dog bites man" and "man bites dog" would be indistinguishable. Transformers fix this by adding **positional information** to the inputs.

### From attention to transformers

A transformer block is made entirely of parts you have now seen:

1. **Multi-head self-attention:** several attention operations in parallel, each with its own projections, so that different heads can track different relationships.
2. **An MLP** applied to each position separately.
3. **A residual connection** around each of the two, and **layer normalization**.
4. **Positional information** added to the input, and for language models a **causal mask** so that a position cannot attend to later positions.

Stack that block many times and train it to predict the next token, and you have a large language model. The details are in [Transformers in detail](../llms/transformers), which picks up exactly here.

One more family of architectures is defined less by its wiring than by its goal. Models that generate images and audio (variational autoencoders, GANs, diffusion models) are built from the convolutional and attention layers of this chapter. They are covered in [Generative models: VAEs, GANs, diffusion and flow matching](./generative-models).

For data shaped as a graph, the same ideas become message passing; see [Graph neural networks](./graph-neural-networks).

## Common traps

- **"A convolution layer's parameter count depends on the image size."** It depends only on kernel size and channel counts. That is the point of weight sharing.
- **Confusing equivariance and invariance.** Convolution is translation *equivariant*: shift the input and the output shifts. Pooling and global averaging add approximate *invariance*: shift the input and the output stays the same.
- **Forgetting the channel dimension** when counting parameters. A 3 by 3 kernel over 64 input channels has 576 weights, not 9.
- **"Pooling layers learn."** Max and average pooling have no parameters.
- **"LSTMs eliminate vanishing gradients."** They provide a path along which gradients *can* survive, if the forget gate learns to stay open. Very long dependencies are still hard.
- **"Gradient clipping fixes vanishing gradients."** It only caps exploding ones.
- **"An unrolled RNN has separate weights per time step."** It is one set of weights reused at every step, and the gradients from all steps are summed.
- **"Attention weights are learned parameters."** The projection matrices are learned. The attention weights are computed fresh for every input.
- **"Self-attention knows word order."** Not without positional information.
- **"Attention is cheap."** It compares all pairs of positions, so time and memory grow with the square of the sequence length.
- **"Residual connections add capacity."** They add no parameters. They make the capacity that is already there trainable.

## Explain it simply

Each architecture is a different way of looking at something.

**A CNN looks at a picture the way you would search a big photo with a small stencil.** Cut a little shape in a card, say a vertical edge, and slide the card over every part of the photo, noting where the shape matches. Do the same with many different stencils. Then make stencils that look for combinations of those matches, and so on: edges, then corners, then eyes, then faces. Two clever things are going on. You use the same stencil everywhere, so you do not need a separate one for each spot in the photo. And nobody hands you the stencils. The network learns which ones are worth having.

**An RNN reads the way you read a sentence when you can only keep one sticky note.** After each word you rewrite the note to summarize everything so far, and that note is all you carry to the next word. It works for short sentences. Over a long paragraph, rewriting the note again and again smudges away the early details.

**An LSTM replaces the sticky note with a notebook and some rules.** At each word you decide what to cross out, what to add, and what to read aloud. Things you do not cross out stay exactly as written, so a detail from the first line can still be there on the last.

**Attention gives up on summarizing.** You keep every word laid out on the table. Whenever you need something, you ask a question, every word holds up a card saying how relevant it is, and you take a blend of what they offer, mostly from the most relevant ones. Nothing has to survive being passed down a long line, because you can look straight at the word you need. The cost is that every word is checking with every other word, which gets expensive for long texts.

## Practice questions

1. Why are convolutional layers better suited to images than dense layers? Name the two properties of images they exploit.
2. An input is 32 by 32 with 3 channels. You apply 16 kernels of size 5 by 5 with stride 1 and padding 2. What is the output shape, and how many parameters does the layer have?
3. What does max pooling do, and what is it for?
4. What is a receptive field, and how does it grow with depth?
5. What problem do residual connections solve, and why do they work?
6. Write the update equation for a plain RNN. Which weights are shared, and across what?
7. Explain why gradients vanish or explode in an RNN.
8. How does an LSTM's cell state avoid the vanishing gradient problem?
9. How does a GRU differ from an LSTM?
10. Describe scaled dot-product attention in words and as a formula. Why the scaling factor?
11. What is the difference between self-attention and cross-attention?
12. Give two advantages and one disadvantage of self-attention compared with an RNN.

::: details Answers
1. Dense layers need one weight per input-output pair and ignore spatial structure. Convolutions exploit locality (features depend on small neighborhoods) with small kernels, and translation invariance (a feature is the same wherever it appears) by sharing the same kernel across all positions. The result is far fewer parameters and features that are detected anywhere in the image.
2. Output size per side: $(32 + 2\cdot 2 - 5)/1 + 1 = 32$, so the output is 32 by 32 with 16 channels. Parameters: $5 \cdot 5 \cdot 3 \cdot 16 + 16 = 1{,}216$.
3. It replaces each small window of a feature map with its maximum value. This reduces spatial size and computation, enlarges the receptive field of later layers, and gives some robustness to small shifts of the input. It has no learned parameters.
4. The region of the input that can influence a given unit. Each additional 3 by 3 convolution with stride 1 widens it by 2 pixels in each dimension (3, 5, 7, ...). Pooling or a stride of 2 doubles the step size of every later layer, so the growth speeds up and deep units see large parts of the image.
5. Very deep plain networks are hard to optimize because gradients are multiplied through every layer and vanish or explode. A residual block computes $x + F(x)$, whose derivative contains an identity term, so gradients have a direct path back through every block. A block can also easily represent "do nothing" by driving $F$ to zero.
6. $h_t = \tanh(W_{xh}x_t + W_{hh}h_{t-1} + b)$. The matrices $W_{xh}$, $W_{hh}$ and the bias are the same at every time step, so the weights are shared across time.
7. The gradient from step $T$ back to step $t$ is a product of $T - t$ Jacobians, each containing the same matrix $W_{hh}$ and a tanh derivative of at most 1. If the repeated factor contracts, the product shrinks exponentially with distance. If it expands, the product grows exponentially.
8. The cell state is updated additively: $c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$. The derivative of $c_t$ with respect to $c_{t-1}$ is the forget gate $f_t$, with no repeated weight matrix or squashing function. When the forget gate stays near 1, the gradient passes back through many steps almost unchanged.
9. A GRU has two gates (update and reset) and a single hidden state, where an LSTM has three gates and a separate cell state. The GRU's update gate combines the roles of the forget and input gates. It has fewer parameters and usually similar performance.
10. Each query is compared with every key by dot product, the scores are divided by $\sqrt{d_k}$ and passed through a softmax to get weights, and the output is the weighted average of the values: $\operatorname{softmax}(QK^\top/\sqrt{d_k})\,V$. Dot products of $d_k$-dimensional vectors have standard deviation about $\sqrt{d_k}$. Without scaling, the softmax saturates and its gradients vanish.
11. In self-attention the queries, keys and values all come from the same sequence, so each position gathers information from the other positions of that sequence. In cross-attention the queries come from one sequence (such as the decoder) and the keys and values from another (such as the encoder output).
12. Advantages: any two positions are connected in a single step, which makes long-range dependencies easy to learn, and all positions are processed in parallel, which makes training much faster on GPUs. Disadvantage: cost and memory grow quadratically with sequence length. Also acceptable: it has no built-in notion of order and needs positional information.
:::

## Further reading

- [Dive into Deep Learning](https://d2l.ai/), free and open source. [Chapter 7: Convolutional Neural Networks](https://d2l.ai/chapter_convolutional-neural-networks/index.html), [Chapter 9: Recurrent Neural Networks](https://d2l.ai/chapter_recurrent-neural-networks/index.html), [Chapter 10: Modern RNNs](https://d2l.ai/chapter_recurrent-modern/index.html) and [Chapter 11: Attention Mechanisms and Transformers](https://d2l.ai/chapter_attention-mechanisms-and-transformers/index.html).
- [Stanford CS231n notes: Convolutional Neural Networks](https://cs231n.github.io/convolutional-networks/), on layers, shapes and parameter counts.
- LeCun, Bottou, Bengio and Haffner, [Gradient-Based Learning Applied to Document Recognition](http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf) (1998), the LeNet paper.
- He, Zhang, Ren and Sun, [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) (2015).
- Hochreiter and Schmidhuber, [Long Short-Term Memory](https://ml.jku.at/publications/older/2604.pdf) (1997). Cho et al., [Learning Phrase Representations using RNN Encoder-Decoder](https://arxiv.org/abs/1406.1078) (2014), which introduced the GRU.
- Pascanu, Mikolov and Bengio, [On the difficulty of training recurrent neural networks](https://arxiv.org/abs/1211.5063) (2013), on vanishing and exploding gradients and clipping.
- Christopher Olah, [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) (2015), the classic illustrated explanation.
- Bahdanau, Cho and Bengio, [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) (2014), the paper that introduced attention.
- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017), the transformer paper.
- Goodfellow, Bengio and Courville, [Deep Learning](https://www.deeplearningbook.org/), free online. Chapter 9 (convolutional networks) and Chapter 10 (sequence modeling).
