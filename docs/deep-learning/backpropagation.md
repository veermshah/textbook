---
title: "Neural networks and backpropagation"
description: "Neural networks from one neuron up: layers, activation and loss functions, and backpropagation worked by hand on a tiny network, then coded in NumPy."
---

# Neural networks and backpropagation

A **neural network** is a stack of layers, each a weighted sum followed by a nonlinear activation. **Backpropagation** is the algorithm that computes the gradient of the loss with respect to every weight by applying the chain rule backward through the network, which is what makes training possible.

## Where this fits

[Logistic regression](../ml/linear-models#logistic-regression) computes a weighted sum of the inputs and squashes it into a probability. It is a good model whenever the classes can be separated by a straight boundary in the features you give it. Its limit is exactly that: it can only use the features you give it. If the answer depends on a combination the features do not expose, somebody has to engineer that combination by hand (see [Feature engineering](../ml/features-and-dimensionality)).

A **neural network** removes that step. It stacks several layers of "weighted sum, then a simple nonlinear function", and the early layers learn the features that the last layer needs. The last layer is still logistic regression (or linear regression, or softmax). Everything before it is learned feature engineering.

That idea raises one hard question. Logistic regression has a neat gradient, "error times input". With several layers, how does a weight in the first layer know how it should change to reduce a loss computed many steps later? The answer is **backpropagation**, which is nothing more than the chain rule from [calculus](../math/calculus), organized so that the work is shared and nothing is computed twice. Every deep learning system, including every [large language model](../llms/transformers), is trained with it.

This chapter builds a network from one neuron, explains the choices of activation and loss, works backpropagation by hand on a network small enough to check with a calculator, and then implements it in NumPy. The next chapter, [Optimizers, initialization, normalization and regularization](./training-techniques), covers what to do with the gradients once you have them.

**Course mapping.** This material is the core of CS 6301 Special Topics (Deep Learning) at UT Dallas, and the neural network units of CS 4375 (Introduction to Machine Learning) and CS 6375 (Machine Learning). See the [course map](../coursework/course-map).

## From one neuron to a network

### A neuron

A single artificial neuron takes inputs $x_1, \dots, x_d$, computes a weighted sum plus a bias, and applies an **activation function** $g$:

$$
z = w^\top x + b, \qquad a = g(z)
$$

$z$ is the **pre-activation** and $a$ is the **activation** (the neuron's output). With $g$ equal to the sigmoid, one neuron is exactly logistic regression.

### A layer

A **layer** is several neurons that all read the same inputs. Each has its own weight vector, so stack those vectors as the rows of a matrix $W$:

$$
z = Wx + b, \qquad a = g(z)
$$

with $g$ applied to each component separately. A layer with $m$ inputs and $n$ neurons has an $n \times m$ weight matrix and $n$ biases. This is called a **fully connected** or **dense** layer.

### A network

Feed the output of one layer in as the input of the next. A network with $L$ layers computes

$$
a^{(0)} = x, \qquad
z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}, \qquad
a^{(l)} = g^{(l)}\big(z^{(l)}\big), \qquad l = 1, \dots, L
$$

and $a^{(L)}$ is the prediction. Layers between the input and the output are **hidden layers**. Computing the prediction from the input is the **forward pass**. This architecture is a **multilayer perceptron (MLP)** or feed-forward network.

<figure>
<svg viewBox="0 0 440 230" width="440" role="img" aria-label="A network with two inputs, a hidden layer of three neurons and one output neuron, with every input connected to every hidden neuron and every hidden neuron connected to the output">
  <g fill="none" stroke="currentColor" stroke-width="1">
    <path d="M78 75 L182 45 M78 75 L182 115 M78 75 L182 185 M78 155 L182 45 M78 155 L182 115 M78 155 L182 185"/>
    <path d="M218 45 L342 115 M218 115 L342 115 M218 185 L342 115"/>
    <path d="M378 115 L420 115" marker-end="url(#nnArr)"/>
  </g>
  <defs><marker id="nnArr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.8">
    <circle cx="60" cy="75" r="18"/><circle cx="60" cy="155" r="18"/>
    <circle cx="200" cy="45" r="18"/><circle cx="200" cy="115" r="18"/><circle cx="200" cy="185" r="18"/>
    <circle cx="360" cy="115" r="18"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="60" y="80">x₁</text><text x="60" y="160">x₂</text>
    <text x="200" y="50">h₁</text><text x="200" y="120">h₂</text><text x="200" y="190">h₃</text>
    <text x="360" y="120">ŷ</text>
    <text x="60" y="222" font-size="12">input</text>
    <text x="200" y="222" font-size="12">hidden layer</text>
    <text x="360" y="222" font-size="12">output</text>
    <text x="130" y="20" font-size="12">W⁽¹⁾, b⁽¹⁾</text>
    <text x="285" y="60" font-size="12">W⁽²⁾, b⁽²⁾</text>
  </g>
</svg>
<figcaption>A multilayer perceptron with one hidden layer. Every line is one weight. This network has 2×3 + 3 + 3×1 + 1 = 13 parameters.</figcaption>
</figure>

### Why the nonlinearity is essential

Remove the activation functions and see what is left. Two layers compute

$$
W^{(2)}\big(W^{(1)}x + b^{(1)}\big) + b^{(2)} = \big(W^{(2)}W^{(1)}\big)\,x + \big(W^{(2)}b^{(1)} + b^{(2)}\big)
$$

which is a single linear layer with weight matrix $W^{(2)}W^{(1)}$. **Any stack of linear layers collapses into one linear layer.** A hundred layers would have the power of linear regression. The nonlinear activation between layers is what stops the collapse and lets depth add expressive power.

```python
import numpy as np

rng = np.random.default_rng(0)
W_a, b_a = rng.normal(size=(3, 2)), rng.normal(size=3)
W_b, b_b = rng.normal(size=(1, 3)), rng.normal(size=1)
x_demo = rng.normal(size=2)

two_linear_layers = W_b @ (W_a @ x_demo + b_a) + b_b
one_linear_layer = (W_b @ W_a) @ x_demo + (W_b @ b_a + b_b)
assert np.allclose(two_linear_layers, one_linear_layer)
```

### What the hidden layer buys: XOR

The classic example is XOR: output 1 when exactly one of two binary inputs is 1. Plot the four points and you will see that no straight line separates the 1s from the 0s, so logistic regression cannot do better than a coin flip.

A network with two hidden ReLU neurons (ReLU is $\max(0, z)$) solves it. Let

$$
h_1 = \max(0,\ x_1 + x_2), \qquad h_2 = \max(0,\ x_1 + x_2 - 1), \qquad \hat{y} = h_1 - 2h_2
$$

| $x_1$ | $x_2$ | $h_1$ | $h_2$ | $\hat{y} = h_1 - 2h_2$ |
|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 |
| 0 | 1 | 1 | 0 | 1 |
| 1 | 0 | 1 | 0 | 1 |
| 1 | 1 | 2 | 1 | 0 |

The hidden layer has re-described the inputs. In the original coordinates the classes are not linearly separable. In the new coordinates $(h_1, h_2)$ the three distinct points $(0,0)$, $(1,0)$, $(2,1)$ are, and a linear output layer finishes the job. That is the whole idea of deep learning in four rows: **hidden layers learn a representation in which the problem becomes easy.**

```python
def relu(z):
    return np.maximum(z, 0)


X_xor = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
y_xor = np.array([0.0, 1.0, 1.0, 0.0])

hidden = relu(X_xor @ np.array([[1.0, 1.0], [1.0, 1.0]]) + np.array([0.0, -1.0]))
assert np.array_equal(hidden @ np.array([1.0, -2.0]), y_xor)
```

Here the weights were chosen by hand. The rest of the chapter is about how to *learn* them.

### How much can a network represent?

The **universal approximation theorem** says that a network with a single hidden layer and a non-polynomial activation can approximate any continuous function on a bounded region as closely as you like, given enough hidden neurons. Two cautions about what this does and does not say:

- It says a good set of weights *exists*. It does not say gradient descent will find it, or how much data that takes.
- "Enough neurons" can be impractically many. Deep networks can represent many useful functions with far fewer parameters than shallow ones, because each layer reuses the features built by the one before: edges become corners, corners become shapes, shapes become objects.

## Activation functions

The activation is applied to each neuron's pre-activation. The common choices:

| Name | $g(z)$ | Derivative | Output range |
|---|---|---|---|
| Sigmoid | $\dfrac{1}{1 + e^{-z}}$ | $g(z)\,(1 - g(z))$ | $(0, 1)$ |
| Tanh | $\dfrac{e^{z} - e^{-z}}{e^{z} + e^{-z}}$ | $1 - g(z)^2$ | $(-1, 1)$ |
| ReLU | $\max(0, z)$ | 1 if $z > 0$, else 0 | $[0, \infty)$ |
| Leaky ReLU | $\max(\alpha z, z)$, small $\alpha$ | 1 if $z > 0$, else $\alpha$ | all reals |
| GELU | $z \cdot \Phi(z)$ | smooth | about $[-0.17, \infty)$ |

($\Phi$ is the standard normal cumulative distribution function.)

<figure>
<svg viewBox="0 0 460 200" width="460" role="img" aria-label="Three small plots side by side: the S-shaped sigmoid between 0 and 1, the S-shaped tanh between minus 1 and 1, and ReLU which is flat at zero for negative inputs and a straight line for positive inputs">
  <g fill="none" stroke="currentColor" stroke-width="1">
    <path d="M15 150 L145 150 M80 30 L80 165"/>
    <path d="M165 100 L295 100 M230 30 L230 165"/>
    <path d="M315 150 L445 150 M380 30 L380 165"/>
    <polyline stroke-width="2.5" points="15,149 40,146 55,140 65,128 72,116 80,100 88,84 95,72 105,60 120,54 145,51"/>
    <polyline stroke-width="2.5" points="165,149 195,146 210,136 220,121 230,100 240,79 250,64 265,54 295,51"/>
    <polyline stroke-width="2.5" points="315,150 380,150 440,50"/>
    <path d="M76 50 L84 50 M226 50 L234 50 M226 150 L234 150" />
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="80" y="188">sigmoid</text><text x="230" y="188">tanh</text><text x="380" y="188">ReLU</text>
    <text x="68" y="54" font-size="12">1</text><text x="218" y="54" font-size="12">1</text><text x="216" y="154" font-size="12">−1</text>
  </g>
</svg>
<figcaption>Sigmoid and tanh flatten out at both ends. ReLU is flat only on the left.</figcaption>
</figure>

**Why sigmoid and tanh fell out of favor for hidden layers.** Look at the flat ends. Where the curve is flat its derivative is nearly zero, and a neuron operating there is called **saturated**. Backpropagation multiplies by this derivative at every layer. The sigmoid's derivative is at most 0.25, so ten sigmoid layers multiply a gradient by at most $0.25^{10} \approx 10^{-6}$. The early layers receive almost no signal and stop learning. This is the **vanishing gradient problem**.

```python
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


z_grid = np.array([-10.0, -1.0, 0.0, 1.0, 10.0])
sigmoid_slope = sigmoid(z_grid) * (1 - sigmoid(z_grid))
tanh_slope = 1 - np.tanh(z_grid) ** 2

assert sigmoid_slope.max() == 0.25 and tanh_slope.max() == 1.0   # best case, at z = 0
assert sigmoid_slope[0] < 1e-4 and tanh_slope[-1] < 1e-7          # saturated: almost no gradient
assert 0.25 ** 10 < 1e-6
```

Tanh is better than sigmoid as a hidden activation (its slope reaches 1 and its outputs are centered on zero), but it still saturates.

**Why ReLU works.** For positive inputs its derivative is exactly 1, so gradients pass through unchanged however deep the network is. It is also cheap to compute. Its weakness is the other side: a neuron whose pre-activation is negative for every training example outputs 0, has gradient 0, and can never recover. This is a **dead ReLU**, usually caused by a learning rate that is too large or a bad initialization. Leaky ReLU keeps a small slope on the negative side to prevent it. GELU is a smooth curve close to ReLU and is the standard choice in transformers.

Practical defaults: ReLU (or GELU in transformers) for hidden layers. Sigmoid and tanh survive in specific roles, such as the gates of an [LSTM](./architectures#lstms) and output layers.

## Output layers and loss functions

The output layer and the loss are chosen together, to match the kind of target:

| Task | Output activation | Loss |
|---|---|---|
| Regression | None (identity) | Mean squared error |
| Binary classification | Sigmoid | Binary cross-entropy |
| Multi-class, one label per example | Softmax | Cross-entropy |
| Multi-label, several labels can be true | Sigmoid per label | Binary cross-entropy per label |

The **softmax** turns a vector of scores (called **logits**) into probabilities, and the **cross-entropy** loss is the negative log of the probability given to the correct class $c$:

$$
p_k = \frac{e^{z_k}}{\sum_j e^{z_j}}, \qquad L = -\log p_c
$$

These pairings are not arbitrary. Each is the maximum likelihood loss for a natural noise model (Gaussian, Bernoulli, categorical), as derived for [linear and logistic regression](../ml/linear-models#why-squared-error-the-maximum-likelihood-view). And each pairing has the same remarkably simple gradient with respect to the pre-activation of the output layer:

$$
\frac{\partial L}{\partial z} = \hat{y} - y
$$

"Prediction minus target", where for softmax $y$ is the one-hot vector of the correct class. The derivation for the sigmoid case is in [Linear and logistic regression](../ml/linear-models#the-gradient-derived). Backpropagation always starts from this quantity.

A numerical point that matters in practice: compute the loss from the logits directly using the log-sum-exp form, $L = -z_c + \log \sum_j e^{z_j}$, with the largest logit subtracted first. Computing the softmax and then taking its log overflows or produces $\log 0$ for large logits. Deep learning libraries provide a combined "cross-entropy from logits" function for this reason.

```python
def cross_entropy_from_logits(logits, correct):
    shifted = logits - logits.max()                      # does not change the result, prevents overflow
    return float(-shifted[correct] + np.log(np.exp(shifted).sum()))


def softmax(logits):
    e = np.exp(logits - logits.max())
    return e / e.sum()


logits = np.array([2.0, 1.0, 0.1])
assert np.isclose(cross_entropy_from_logits(logits, 0), -np.log(softmax(logits)[0]))
assert np.isfinite(cross_entropy_from_logits(np.array([1000.0, 0.0, -1000.0]), 2))   # 2000, not inf or nan


def test_softmax_cross_entropy_gradient_is_probabilities_minus_one_hot():
    eps = 1e-6
    numeric = np.array([
        (cross_entropy_from_logits(logits + eps * np.eye(3)[k], 0)
         - cross_entropy_from_logits(logits - eps * np.eye(3)[k], 0)) / (2 * eps)
        for k in range(3)
    ])
    assert np.allclose(numeric, softmax(logits) - np.array([1.0, 0.0, 0.0]), atol=1e-6)
```

## Backpropagation

### The problem

Training means adjusting every weight a little in the direction that lowers the loss, so we need $\partial L / \partial w$ for every weight $w$ in the network. A weight in the first layer affects the loss only indirectly: it changes a pre-activation, which changes an activation, which changes every neuron in the next layer, and so on to the output.

You could estimate each derivative by nudging one weight and re-running the network. With a million weights that is a million forward passes per training step. Backpropagation gets **all** the derivatives for roughly the cost of **two** passes: one forward, one backward.

### The chain rule on a computation graph

Write the network as a sequence of simple operations, each with a known derivative. This is a **computation graph**. The chain rule says that if $L$ depends on $u$, and $u$ depends on $v$, then

$$
\frac{\partial L}{\partial v} = \frac{\partial L}{\partial u} \cdot \frac{\partial u}{\partial v}
$$

Read it as a recipe. Suppose a node already knows $\partial L / \partial u$, how much the loss changes per unit change of its own output. To pass the blame back to its input, it multiplies by its **local derivative** $\partial u / \partial v$, which depends only on that one operation. So:

1. **Forward pass:** compute every intermediate value, from input to loss, and remember them.
2. **Backward pass:** start with $\partial L / \partial L = 1$ at the end. Walk the graph in reverse. At each node, multiply the incoming gradient by the local derivative and hand the result to the node before it.

When a value feeds into several later nodes, its gradients from each of them **add**. That is the multivariable chain rule: every path from the value to the loss contributes.

### A tiny network by hand

Take a network with 2 inputs, 2 hidden ReLU neurons and 1 sigmoid output, trained with binary cross-entropy on one example. Every number below can be checked with a calculator.

**The setup.**

$$
x = \begin{bmatrix} 2 \\ 1 \end{bmatrix},\quad y = 1,\quad
W_1 = \begin{bmatrix} 1 & -1 \\ 0.5 & 0.5 \end{bmatrix},\quad
b_1 = \begin{bmatrix} 0 \\ -1 \end{bmatrix},\quad
w_2 = \begin{bmatrix} 1 \\ -2 \end{bmatrix},\quad b_2 = 0.5
$$

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 620 150" width="620" role="img" aria-label="Computation graph: x goes to z1 equals W1 x plus b1, then h equals ReLU of z1, then z2 equals w2 dot h plus b2, then p equals sigmoid of z2, then the loss L. Forward values are shown above each node and gradients below.">
  <defs><marker id="bpArr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="55" width="60" height="36" rx="6"/>
    <rect x="110" y="55" width="110" height="36" rx="6"/>
    <rect x="260" y="55" width="80" height="36" rx="6"/>
    <rect x="380" y="55" width="100" height="36" rx="6"/>
    <rect x="520" y="55" width="50" height="36" rx="6"/>
    <path d="M70 73 L106 73" marker-end="url(#bpArr)"/>
    <path d="M220 73 L256 73" marker-end="url(#bpArr)"/>
    <path d="M340 73 L376 73" marker-end="url(#bpArr)"/>
    <path d="M480 73 L516 73" marker-end="url(#bpArr)"/>
    <path d="M570 73 L596 73" marker-end="url(#bpArr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="40" y="78">x</text>
    <text x="165" y="78">z₁ = W₁x + b₁</text>
    <text x="300" y="78">h = ReLU</text>
    <text x="430" y="78">z₂ = w₂·h + b₂</text>
    <text x="545" y="78">p = σ</text>
    <text x="608" y="78">L</text>
    <g font-size="12">
      <text x="40" y="42">(2, 1)</text>
      <text x="165" y="42">(1, 0.5)</text>
      <text x="300" y="42">(1, 0.5)</text>
      <text x="430" y="42">0.5</text>
      <text x="545" y="42">0.622</text>
      <text x="600" y="42">0.474</text>
      <text x="165" y="112">(−0.378, 0.755)</text>
      <text x="300" y="112">(−0.378, 0.755)</text>
      <text x="430" y="112">−0.378</text>
      <text x="300" y="18">forward values →</text>
      <text x="300" y="138">← gradients of L with respect to each value</text>
    </g>
  </g>
</svg>
</div>
<figcaption>The computation graph for the worked example. Values flow left to right. Gradients flow right to left, each obtained from the one to its right.</figcaption>
</figure>

**Forward pass.**

$$
\begin{aligned}
z_1 &= W_1 x + b_1 = \begin{bmatrix} 1\cdot 2 - 1\cdot 1 + 0 \\ 0.5\cdot 2 + 0.5\cdot 1 - 1 \end{bmatrix} = \begin{bmatrix} 1 \\ 0.5 \end{bmatrix} \\[4pt]
h &= \operatorname{ReLU}(z_1) = \begin{bmatrix} 1 \\ 0.5 \end{bmatrix} \\[4pt]
z_2 &= w_2^\top h + b_2 = 1\cdot 1 - 2\cdot 0.5 + 0.5 = 0.5 \\[4pt]
p &= \sigma(0.5) = 0.6225 \\[4pt]
L &= -\log p = 0.4741
\end{aligned}
$$

The network says 62% for an example whose true label is 1.

**Backward pass.** Work from the loss back toward the input. Write $\delta$ for the gradient of $L$ with respect to a pre-activation.

*Step 1: the output pre-activation.* For a sigmoid with cross-entropy this is prediction minus target:

$$
\delta_2 = \frac{\partial L}{\partial z_2} = p - y = 0.6225 - 1 = -0.3775
$$

The negative sign says: increasing $z_2$ would lower the loss. That is right, since the probability should be higher.

*Step 2: the output layer's weights.* Since $z_2 = w_2^\top h + b_2$, the local derivative of $z_2$ with respect to each weight is the hidden activation it multiplies:

$$
\frac{\partial L}{\partial w_2} = \delta_2 \, h = -0.3775 \begin{bmatrix} 1 \\ 0.5 \end{bmatrix} = \begin{bmatrix} -0.3775 \\ -0.1888 \end{bmatrix},
\qquad \frac{\partial L}{\partial b_2} = \delta_2 = -0.3775
$$

This is "error times input" again, with the hidden activations playing the role of the input.

*Step 3: back through the output layer to the hidden activations.* The local derivative of $z_2$ with respect to $h$ is $w_2$:

$$
\frac{\partial L}{\partial h} = \delta_2 \, w_2 = -0.3775 \begin{bmatrix} 1 \\ -2 \end{bmatrix} = \begin{bmatrix} -0.3775 \\ 0.7551 \end{bmatrix}
$$

Read the signs. Raising $h_1$ would help (its weight to the output is positive). Raising $h_2$ would hurt (its weight is $-2$).

*Step 4: back through the ReLU.* The ReLU's derivative is 1 where its input was positive and 0 elsewhere. Both entries of $z_1$ are positive, so the gradient passes through unchanged:

$$
\delta_1 = \frac{\partial L}{\partial z_1} = \frac{\partial L}{\partial h} \odot \operatorname{ReLU}'(z_1) = \begin{bmatrix} -0.3775 \\ 0.7551 \end{bmatrix} \odot \begin{bmatrix} 1 \\ 1 \end{bmatrix} = \begin{bmatrix} -0.3775 \\ 0.7551 \end{bmatrix}
$$

($\odot$ is element-by-element multiplication. Had a hidden neuron been off, its entry here would be zeroed and no gradient would reach its weights.)

*Step 5: the first layer's weights.* Same pattern as step 2. Each weight's gradient is the $\delta$ of the neuron it feeds, times the input it multiplies, which gives an outer product:

$$
\frac{\partial L}{\partial W_1} = \delta_1 \, x^\top = \begin{bmatrix} -0.3775 \\ 0.7551 \end{bmatrix} \begin{bmatrix} 2 & 1 \end{bmatrix} = \begin{bmatrix} -0.7551 & -0.3775 \\ 1.5102 & 0.7551 \end{bmatrix},
\qquad \frac{\partial L}{\partial b_1} = \delta_1
$$

**One gradient descent step.** With learning rate $\eta = 0.1$, update every parameter by $\theta \leftarrow \theta - \eta \,\partial L/\partial \theta$. For example the top-left weight becomes $1 - 0.1 \times (-0.7551) = 1.0755$. Running the forward pass with the new parameters gives $p = 0.848$ and $L = 0.165$. One step moved the prediction from 62% to 85% and cut the loss by nearly two thirds.

The same computation in code:

```python
x = np.array([2.0, 1.0])
y = 1.0
W1 = np.array([[1.0, -1.0], [0.5, 0.5]])
b1 = np.array([0.0, -1.0])
w2 = np.array([1.0, -2.0])
b2 = 0.5


def tiny_forward(W1, b1, w2, b2):
    z1 = W1 @ x + b1
    h = relu(z1)
    z2 = w2 @ h + b2
    p = sigmoid(z2)
    return z1, h, z2, p, -np.log(p)


# Forward
z1, h, z2, p, loss = tiny_forward(W1, b1, w2, b2)
assert np.allclose(z1, [1.0, 0.5]) and z2 == 0.5
assert round(p, 4) == 0.6225 and round(loss, 4) == 0.4741

# Backward
delta2 = p - y                         # step 1
grad_w2 = delta2 * h                   # step 2
grad_b2 = delta2
grad_h = delta2 * w2                   # step 3
delta1 = grad_h * (z1 > 0)             # step 4
grad_W1 = np.outer(delta1, x)          # step 5
grad_b1 = delta1

assert np.allclose(grad_w2, [-0.3775, -0.1888], atol=1e-4)
assert np.allclose(delta1, [-0.3775, 0.7551], atol=1e-4)
assert np.allclose(grad_W1, [[-0.7551, -0.3775], [1.5102, 0.7551]], atol=1e-4)

# One step of gradient descent
lr = 0.1
*_, p_new, loss_new = tiny_forward(W1 - lr * grad_W1, b1 - lr * grad_b1, w2 - lr * grad_w2, b2 - lr * grad_b2)
assert round(p_new, 3) == 0.848 and round(loss_new, 3) == 0.165
```

### Checking the gradients numerically

How do you know a hand-derived gradient is right? Compare it with the definition of a derivative. Nudge one parameter up and down by a tiny $\varepsilon$ and measure the slope:

$$
\frac{\partial L}{\partial \theta} \approx \frac{L(\theta + \varepsilon) - L(\theta - \varepsilon)}{2\varepsilon}
$$

```python
def test_hand_gradients_match_finite_differences():
    eps = 1e-6
    for i in range(2):
        for j in range(2):
            bump = np.zeros((2, 2))
            bump[i, j] = eps
            up = tiny_forward(W1 + bump, b1, w2, b2)[-1]
            down = tiny_forward(W1 - bump, b1, w2, b2)[-1]
            assert abs((up - down) / (2 * eps) - grad_W1[i, j]) < 1e-6
    for k in range(2):
        bump = np.zeros(2)
        bump[k] = eps
        slope = (tiny_forward(W1, b1, w2 + bump, b2)[-1] - tiny_forward(W1, b1, w2 - bump, b2)[-1]) / (2 * eps)
        assert abs(slope - grad_w2[k]) < 1e-6
```

This is too slow for training (two forward passes per parameter), which is the very inefficiency backpropagation avoids. As a test of a backpropagation implementation it is the standard tool. See [gradient checking](./training-and-debugging#_4-gradient-checking).

### The general equations

The five steps of the example are the whole algorithm. For a network of $L$ layers, with $\delta^{(l)} = \partial L / \partial z^{(l)}$:

$$
\begin{aligned}
\delta^{(L)} &= \hat{y} - y && \text{(output layer, with a matched loss)} \\[2pt]
\delta^{(l)} &= \big(W^{(l+1)}\big)^{\!\top} \delta^{(l+1)} \odot g'\big(z^{(l)}\big) && \text{(send the error back one layer)} \\[2pt]
\frac{\partial L}{\partial W^{(l)}} &= \delta^{(l)} \big(a^{(l-1)}\big)^{\!\top} && \text{(error times that layer's input)} \\[2pt]
\frac{\partial L}{\partial b^{(l)}} &= \delta^{(l)}
\end{aligned}
$$

Three things to notice:

- **The backward pass reuses the forward pass.** It needs every $a^{(l-1)}$ and $z^{(l)}$, which is why the activations are stored and why training uses much more memory than inference.
- **The error travels back through the transpose of the same weights** that carried the signal forward.
- **Each layer multiplies the error by $g'(z)$ and by $W^\top$.** Over many layers these factors compound. If they are mostly less than 1 the gradient vanishes. If they are mostly greater than 1 it explodes. Much of the [next chapter](./training-techniques) (initialization, normalization) and the invention of [residual connections](./architectures#residual-connections) are answers to this one observation.

**Cost.** The backward pass does about the same amount of arithmetic as the forward pass. All gradients cost a small constant multiple of one prediction, regardless of how many parameters there are.

The same backward passes are derived in matrix form, layer by layer, in [Matrix calculus](../math/matrix-calculus#backward-passes-of-the-standard-layers).

### Why backward and not forward

The chain rule can be applied in either direction. **Forward mode** starts at one input and tracks how it influences everything downstream: one pass gives the derivative of every output with respect to that one input. **Reverse mode** starts at one output and tracks how everything upstream influences it: one pass gives the derivative of that one output with respect to every input.

A network has millions of inputs (the parameters) and one output (the loss). Reverse mode gets everything in one pass. Backpropagation is reverse-mode differentiation applied to a neural network.

## A network in NumPy

Now the same thing for whole batches and any number of layers. The data matrix $X$ has one example per row, so layers compute `a @ W + b` with $W$ of shape (inputs, outputs), and the gradient of the mean loss with respect to a weight matrix is `a_prev.T @ delta`.

```python
def init_mlp(sizes, rng):
    """One (W, b) pair per layer. Weights are scaled by 1 / sqrt(number of inputs)."""
    return [(rng.normal(0, np.sqrt(1 / m), (m, n)), np.zeros(n)) for m, n in zip(sizes[:-1], sizes[1:])]


def mlp_forward(params, X):
    """Tanh hidden layers, sigmoid output. Returns the activations of every layer, input included."""
    activations = [X]
    for i, (W, b) in enumerate(params):
        z = activations[-1] @ W + b
        activations.append(sigmoid(z) if i == len(params) - 1 else np.tanh(z))
    return activations


def binary_cross_entropy(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def mlp_backward(params, activations, y):
    grads = []
    delta = (activations[-1] - y) / len(y)                 # output layer: prediction minus target
    for i in reversed(range(len(params))):
        W, _ = params[i]
        grads.append((activations[i].T @ delta, delta.sum(axis=0)))    # error times this layer's input
        if i > 0:
            delta = (delta @ W.T) * (1 - activations[i] ** 2)          # back through W, then through tanh
    return grads[::-1]
```

Before training anything, check the gradients against finite differences:

```python
def test_mlp_backward_matches_finite_differences():
    rng = np.random.default_rng(0)
    params = init_mlp([2, 3, 1], rng)
    X, y = rng.normal(size=(5, 2)), rng.integers(0, 2, (5, 1)).astype(float)
    grads = mlp_backward(params, mlp_forward(params, X), y)
    eps = 1e-6
    for layer, (W, _) in enumerate(params):
        for idx in np.ndindex(*W.shape):
            original = W[idx]
            W[idx] = original + eps
            up = binary_cross_entropy(mlp_forward(params, X)[-1], y)
            W[idx] = original - eps
            down = binary_cross_entropy(mlp_forward(params, X)[-1], y)
            W[idx] = original
            assert abs((up - down) / (2 * eps) - grads[layer][0][idx]) < 1e-6
```

Then train on XOR, the problem a linear model cannot solve:

```python
def train_mlp(params, X, y, lr, steps):
    for _ in range(steps):
        grads = mlp_backward(params, mlp_forward(params, X), y)
        params = [(W - lr * gW, b - lr * gb) for (W, b), (gW, gb) in zip(params, grads)]
    return params


Y_xor = y_xor.reshape(-1, 1)
params = init_mlp([2, 4, 1], np.random.default_rng(0))
loss_before = binary_cross_entropy(mlp_forward(params, X_xor)[-1], Y_xor)      # about 0.71
params = train_mlp(params, X_xor, Y_xor, lr=1.0, steps=2000)
predictions = mlp_forward(params, X_xor)[-1]

assert loss_before > 0.6
assert binary_cross_entropy(predictions, Y_xor) < 0.01
assert np.array_equal((predictions > 0.5).ravel(), y_xor == 1)     # all four points correct
```

Logistic regression on the same four points cannot move off 50%:

```python
w_lin, b_lin = np.zeros(2), 0.0
for _ in range(5000):
    err = sigmoid(X_xor @ w_lin + b_lin) - y_xor
    w_lin -= 0.5 * X_xor.T @ err / 4
    b_lin -= 0.5 * err.mean()
assert np.allclose(sigmoid(X_xor @ w_lin + b_lin), 0.5)
```

### Why the weights start random

If every weight starts at zero (or at any shared value), all the neurons in a hidden layer compute the same output, receive the same gradient, and stay identical forever. The layer behaves like a single neuron. Random initial weights **break the symmetry** so that neurons can become different feature detectors. How large the random values should be is the subject of [initialization](./training-techniques#initialization).

### Automatic differentiation

Nobody derives backward passes by hand for real models. Frameworks such as PyTorch and JAX record the computation graph as the forward pass runs, and each primitive operation (matrix multiply, add, ReLU, and so on) knows its own local derivative. Calling the backward function walks the recorded graph in reverse, applying exactly the multiply-and-pass-back rule from this chapter. That is **automatic differentiation**. It is exact, not a numerical approximation, and it is why you can change an architecture without redoing any calculus.

Understanding the manual version still pays off: it tells you why training needs memory for activations, why a saturated or dead unit stops learning, and how to read a gradient that is zero, huge or NaN.

To see exactly what the framework does, [NumPy and PyTorch fundamentals](./numpy-and-pytorch#build-a-tiny-autograd-engine) builds a small reverse-mode engine and tests it against numerical gradients.

## Common traps

- **"Backpropagation is the learning algorithm."** Backpropagation computes gradients. Gradient descent (or Adam, and so on) uses them to update the weights. They are separate steps.
- **"Backpropagation is an approximation."** It computes the exact gradient of the loss on the batch, up to floating-point rounding. The approximation in SGD comes from using a batch instead of the whole dataset.
- **"More layers of linear functions make a more powerful model."** Without nonlinear activations, any depth collapses to one linear layer.
- **"The universal approximation theorem means one hidden layer is enough in practice."** It guarantees a representation exists, not that it is a reasonable size or that training finds it.
- **Initializing all weights to zero.** Neurons in a layer stay identical. Biases may start at zero. Weights may not.
- **Applying softmax and then a loss that applies it again,** or computing `log(softmax(z))` naively. Use a from-logits loss.
- **Using sigmoid hidden layers in a deep network** and wondering why the first layers do not learn.
- **Forgetting that gradients add** when a value is used in more than one place (shared weights, skip connections).
- **Confusing the shapes.** The gradient of the loss with respect to a parameter always has the same shape as the parameter. Checking shapes catches most bugs in a hand-written backward pass.

## Explain it simply

**A neural network** is a line of workers on an assembly line, each doing a very simple job. The first worker looks at the raw material and writes down a few numbers about it. The next worker never sees the raw material, only those numbers, and writes down a few numbers of their own. The last worker reads the final notes and announces an answer. No single worker is clever. The cleverness is in what each one has learned to write down for the next.

**Training** starts with every worker doing something random. You show the line an example, it gives an answer, and you compare that with the truth.

**Backpropagation** is how the blame gets shared out. The last worker is told "your answer was too low". They can work out which of the notes they received pushed them in the wrong direction, and by how much, so they tell the worker before them: "this number you gave me should have been higher, that one lower". That worker does the same for the one before, and so on back to the start. Each worker only needs two things: the complaint from the worker after them, and a memory of what they themselves did on this example. Everyone then adjusts slightly, and you show the next example.

It is like a game of telephone played backwards with corrections instead of messages. One pass forward to produce the answer, one pass backward to pass the corrections along, and every worker on the line knows how to improve.

## Practice questions

1. Why does a neural network need nonlinear activation functions?
2. Why can a single-layer model not learn XOR, and how does a hidden layer fix it?
3. A fully connected network has layer sizes 784, 128, 64, 10. How many parameters does it have?
4. What is the vanishing gradient problem, and why does ReLU help?
5. For a sigmoid output with binary cross-entropy, what is the gradient of the loss with respect to the output pre-activation? Why is it so simple?
6. In the worked example, suppose $b_1$ were $(0, -2)$ so that the second hidden pre-activation became $-0.5$. What would the gradient for the second row of $W_1$ be, and why?
7. Write the backpropagation equations for one hidden layer in terms of $\delta$.
8. Why does backpropagation go backward instead of forward?
9. Why must the forward-pass activations be kept in memory during training?
10. What happens if you initialize every weight in a network to the same value?
11. What is the difference between backpropagation and gradient descent?

::: details Answers
1. Without them, each layer is a linear map, and a composition of linear maps is a single linear map. The network would be equivalent to linear or logistic regression no matter how deep it was.
2. XOR's two classes cannot be separated by one straight line, and a single layer can only draw one. A hidden layer computes new features of the input, and in the space of those features the classes become linearly separable, so the output layer can separate them.
3. Weights plus biases per layer: $784 \times 128 + 128 = 100{,}480$, then $128 \times 64 + 64 = 8{,}256$, then $64 \times 10 + 10 = 650$. Total 109,386.
4. In the backward pass the gradient is multiplied at every layer by the activation's derivative (and by the weights). When those factors are below 1, as with sigmoid's maximum of 0.25, the product shrinks exponentially with depth and early layers get almost no gradient. ReLU's derivative is exactly 1 for positive inputs, so active paths pass the gradient through undiminished.
5. $p - y$. The derivative of the loss with respect to $p$ is $(p - y)/(p(1-p))$ and the sigmoid's derivative is $p(1-p)$, so the two cancel. The same thing happens for softmax with cross-entropy and for a linear output with squared error.
6. Zero. The second hidden neuron's pre-activation is negative, so the ReLU outputs 0 and its derivative is 0. The error reaching that neuron is multiplied by 0, so $\delta_1$ has a zero in its second entry and the whole second row of $\delta_1 x^\top$ is zero. (The gradient of $w_2$'s second entry is also zero, since $h_2 = 0$.)
7. $\delta^{(2)} = \hat{y} - y$. $\partial L/\partial W^{(2)} = \delta^{(2)} (a^{(1)})^\top$. $\delta^{(1)} = (W^{(2)})^\top \delta^{(2)} \odot g'(z^{(1)})$. $\partial L/\partial W^{(1)} = \delta^{(1)} x^\top$. The bias gradients equal the $\delta$ values.
8. There is one output (the loss) and millions of inputs (the parameters). Reverse mode gives the derivative of one output with respect to all inputs in one pass. Forward mode would need one pass per parameter.
9. The gradient for each weight matrix is the layer's error times the layer's input activation, and the error is passed back through the activation's derivative evaluated at the stored pre-activation. Both come from the forward pass.
10. All neurons in a layer compute the same value and receive the same gradient, so they remain identical after every update. The layer has the capacity of one neuron. Random initialization breaks the symmetry.
11. Backpropagation is an algorithm for computing the gradient of the loss with respect to every parameter. Gradient descent is the rule that uses a gradient to change the parameters. Backpropagation could feed any gradient-based optimizer.
:::

## Further reading

- Rumelhart, Hinton and Williams, [Learning representations by back-propagating errors](https://www.nature.com/articles/323533a0) (Nature, 1986), the paper that made backpropagation standard.
- [Dive into Deep Learning](https://d2l.ai/) (Zhang, Lipton, Li, Smola), free and open source. [Chapter 5: Multilayer Perceptrons](https://d2l.ai/chapter_multilayer-perceptrons/index.html), including the section on forward propagation, backward propagation and computational graphs.
- Michael Nielsen, [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/), free online. Chapter 2 derives the four backpropagation equations slowly and carefully.
- Goodfellow, Bengio and Courville, [Deep Learning](https://www.deeplearningbook.org/), free online. Chapter 6 covers feed-forward networks and backpropagation.
- [Stanford CS231n notes: Backpropagation, intuitions](https://cs231n.github.io/optimization-2/), on local gradients in a computation graph.
- Andrej Karpathy, [micrograd](https://github.com/karpathy/micrograd) (MIT license), a complete automatic differentiation engine in about 100 lines of Python.
- [MIT 6.S191 Introduction to Deep Learning](https://introtodeeplearning.com/), free lectures.
- Baydin, Pearlmutter, Radul and Siskind, [Automatic differentiation in machine learning: a survey](https://arxiv.org/abs/1502.05767) (2018).
