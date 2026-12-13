---
title: "CS 6301: Special Topics in CS (Deep Learning)"
description: "UT Dallas CS 6301 Deep Learning study guide: a map from each course topic to the chapter of this free textbook that teaches it."
seoTitle: "CS 6301 Deep Learning (UT Dallas): study guide"
---

# CS 6301: Special Topics in CS (Deep Learning)

## Where this fits

CS 6301 is the special topics number at UT Dallas, and the section mapped here is a graduate deep learning course: how neural networks are built, trained and applied to images, text and generation. Every topic is taught in full elsewhere in this book, so this page is purely a map and a suggested order.

## Topic map

| Course topic | Where it is taught |
|---|---|
| Vectors, matrices, the chain rule, gradients | [Linear algebra for ML](../math/linear-algebra), [Calculus for ML](../math/calculus) |
| Loss functions, gradient descent, convexity | [Optimization basics](../math/optimization) |
| Perceptrons, multi-layer networks, backpropagation | [Neural networks and backpropagation](../deep-learning/backpropagation) |
| SGD, momentum, Adam, initialization, normalization, dropout | [Optimizers, initialization, normalization and regularization](../deep-learning/training-techniques) |
| Convolutional and recurrent networks, attention | [CNNs, RNNs and attention](../deep-learning/architectures) |
| Getting a network to train, diagnosing failures | [Training in practice and debugging](../deep-learning/training-and-debugging) |
| CNNs for vision, detection, segmentation | [CNNs, detection and segmentation](../computer-vision/cnns-detection-and-segmentation) |
| Vision transformers, CLIP | [Vision transformers and CLIP](../computer-vision/vision-transformers-and-clip) |
| Sequence models before transformers | [Pre-transformer NLP](../nlp/pre-transformer-nlp) |
| Transformers | [Transformers in detail](../llms/transformers) |
| Pretraining and fine-tuning | [Tokenization, pretraining and scaling](../llms/tokenization-and-pretraining), [Fine-tuning](../llms/fine-tuning) |
| VAEs, GANs, diffusion | [Generative models: VAEs, GANs, diffusion and flow matching](../deep-learning/generative-models) |
| Deep reinforcement learning | [Policy gradients](../reinforcement-learning/policy-gradients), [Actor-critic methods and PPO](../reinforcement-learning/actor-critic-and-ppo) |
| Training on GPUs and at scale | [Mixed precision](../gpu-performance/mixed-precision), [Parallelism strategies](../distributed-training/parallelism-strategies) |

## A reading order

The dependencies run in one direction, so the order matters more here than in most courses.

<figure>
<svg viewBox="0 0 360 180" width="360" role="img" aria-label="Reading order as a chain of six boxes: math, then backpropagation, then training techniques, then CNNs and RNNs, then transformers, then applications.">
  <defs><marker id="dl-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="8" y="24" width="100" height="36"/><rect x="130" y="24" width="100" height="36"/><rect x="252" y="24" width="100" height="36"/>
    <rect x="8" y="118" width="100" height="36"/><rect x="130" y="118" width="100" height="36"/><rect x="252" y="118" width="100" height="36"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.2" marker-end="url(#dl-arr)">
    <path d="M108 42 L128 42"/><path d="M230 42 L250 42"/>
    <path d="M302 60 L302 80 L58 80 L58 116"/>
    <path d="M108 136 L128 136"/><path d="M230 136 L250 136"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="58" y="47">1. math</text><text x="180" y="47">2. backprop</text><text x="302" y="47">3. training</text>
    <text x="58" y="141">4. CNN, RNN</text><text x="180" y="141">5. transformers</text><text x="302" y="141">6. applied</text>
  </g>
</svg>
<figcaption>The dependency chain behind the reading order. Each step uses everything before it; the applications (vision, language, generation) can be read in any order once transformers are done.</figcaption>
</figure>

1. **Math first.** The chain rule and matrix shapes are used on every page that follows.
2. **Backpropagation.** Everything else assumes you can explain how a gradient reaches an early layer.
3. **Training techniques.** Optimizers, initialization and normalization exist to keep that gradient signal healthy.
4. **Architectures.** Each one is a set of assumptions about the data: convolutions assume locality, recurrence assumes order, attention assumes little.
5. **Transformers,** then the application areas (vision, language, generation) in any order.

## Common traps

- **Skipping the math.** Most confusion about deep learning is confusion about the chain rule or about tensor shapes.
- **Treating architectures as a list to memorize.** Ask what each one assumes about its input and what problem of the previous one it fixed.
- **Blaming the model first.** When training fails, the cause is usually data, labels, learning rate or a shape bug. See [Training in practice and debugging](../deep-learning/training-and-debugging).

## Explain it simply

A neural network is a long chain of simple adjustable steps. Training means showing it an example, measuring how wrong the output is, and nudging every step slightly in the direction that would have made it less wrong, then repeating millions of times. The rest of the subject is refinements of that loop: how to nudge well, how to arrange the steps for images or for text, and how to keep the whole thing stable as it gets large.

**Analogy.** Tuning a network is like adjusting a row of thousands of shower valves to get the water temperature right at the far end. Backpropagation is the trick that tells you, for every valve at once, which way to turn it and by how much.

## Practice questions

1. Which chapters should be read before the one on transformers, and why?
2. What does each of these architectures assume about its input: CNN, RNN, transformer?
3. Where in this book are optimizers such as Adam explained?
4. Where would you look when a network's loss does not decrease?

::: details Answers
1. Calculus and linear algebra, backpropagation, training techniques, then CNNs, RNNs and attention. Transformers are built from attention, residual connections and normalization, and are trained by backpropagation.
2. A CNN assumes useful patterns are local and mean the same thing at any position. An RNN assumes the input is an ordered sequence processed step by step. A transformer assumes very little, letting every position attend to every other, with order supplied by position information.
3. [Optimizers, initialization, normalization and regularization](../deep-learning/training-techniques).
4. [Training in practice and debugging](../deep-learning/training-and-debugging).
:::

## Further reading

- [Dive into Deep Learning](https://d2l.ai/) by Zhang, Lipton, Li and Smola. Free, open-source textbook with runnable code.
- [Deep Learning](https://www.deeplearningbook.org/) by Goodfellow, Bengio and Courville. Free to read online.
- [Understanding Deep Learning](https://udlbook.github.io/udlbook/) by Simon Prince. Free PDF with clear figures.
- [MIT 6.S191 Introduction to Deep Learning](https://introtodeeplearning.com/). Free lectures and labs.
