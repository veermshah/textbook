---
title: "Representation learning and distillation"
description: "How networks learn reusable features without labels: InfoNCE and SimCLR, BYOL and DINO, masked autoencoders, linear probing, and knowledge distillation."
reviewed: "2026-12-13"
---

# Representation learning and distillation

A **representation** is the vector a network computes for an input on the way to its answer. **Representation learning** trains a network so that those vectors are useful for many tasks, usually without any labels, and **distillation** trains one network to reproduce what another has already learned.

## Where this fits

The earlier deep learning chapters train a network for one task from labeled examples. That recipe has a ceiling: labels are expensive, and a network trained to tell 1,000 object categories apart has no reason to learn anything those categories do not need. The models that dominate today are built differently. A large network is first **pretrained** on a task that needs no human labels, and is then **adapted** to each real task with few labels or none. A language model pretrained on [next-token prediction](../llms/tokenization-and-pretraining#the-objective-predict-the-next-token) is the best-known case. This chapter covers the same idea for inputs that have no natural "next token", mainly images, and the general theory that goes with it.

It builds on [backpropagation](./backpropagation), the [architectures](./architectures) chapter, [training techniques](./training-techniques) (batch normalization and moving averages both reappear), and [information theory](../math/information-theory) for cross-entropy, KL divergence and mutual information. Three other chapters use the contrastive loss derived here and are worth reading alongside: [CLIP](../computer-vision/vision-transformers-and-clip#clip) pairs images with captions, [text embedding models](../llms/retrieval-and-vector-search#how-embedding-models-are-trained) pair queries with passages, and [two-tower recommenders](../ml/recommender-systems#two-tower-retrieval-models) pair users with items. Those chapters show the loss in use. This one explains where it comes from, what it optimizes, and what the alternatives are.

[Generative models](./generative-models) also learn from unlabeled data, with a different goal: they want to produce samples. Here the goal is the vector in the middle of the network, and whatever produced the training signal is usually thrown away afterwards.

## What a representation is, and why learn one without labels

Take an image classifier and cut off its last layer. What remains maps an image to a vector of a few hundred or a few thousand numbers. That map is an **encoder** $f$, and its output $h = f(x)$ is the representation. The removed last layer was only a linear classifier reading $h$.

Pixels are a poor representation. Two photos of the same dog can differ in every pixel, and a photo of a dog and a photo of a wolf can be closer in pixel distance than either pair. A good encoder rearranges the input space so that things that matter for tasks become simple to read off: nearby vectors mean similar content, and a straight line (a linear classifier) can separate categories. The classic small-scale version of this is [PCA](../ml/features-and-dimensionality#dimensionality-reduction-with-pca), which finds a linear re-description of the data. A deep encoder is a learned, nonlinear re-description.

Supervised training produces such an encoder as a by-product. Why go to the trouble of doing it without labels?

- **Label efficiency.** Unlabeled data is nearly free and labeled data is not. If the encoder already separates the concepts, a downstream task needs only enough labels to say which region is which. A handful per class can be enough.
- **Transfer.** A label set defines what the network is allowed to ignore. A classifier trained only on dog breeds may discard background, texture or pose information that a different task needs. A label-free objective is not tied to one label set, so the features tend to be more general.
- **Scale.** Models keep improving with more data, and only unlabeled data exists at the scale of billions of examples.

### Pretext tasks

Without labels there is no loss, so the label has to come from the data itself. A **pretext task** is a made-up prediction problem whose answers are free. This is called **self-supervised learning**: the supervision is manufactured from the input.

- Hide part of the input and predict it from the rest. Masked language modeling does this for words (covered in [Transformer-era NLP](../nlp/transformer-era-nlp)), and masked image modeling does it for image patches (later in this chapter). [word2vec](../nlp/pre-transformer-nlp#word2vec-skip-gram-with-negative-sampling) is an early example: predict a word from its neighbors.
- Predict the next piece from the previous ones, as language models do.
- Apply a known transformation and predict which one was applied, for example which of four rotations an image was given.
- Make two altered copies of the same input and require that their representations agree. This is the **joint-embedding** family, which includes contrastive learning and takes up most of this chapter.

Nobody cares about the pretext task's answer. The bet is that solving it forces the encoder to understand the input. The bet can fail: networks are very good at finding a **shortcut**, a cheap cue that solves the pretext task without understanding anything. Much of the craft in this field is designing tasks with no shortcut.

### The pretrain-then-adapt recipe

1. **Pretrain** an encoder on a large unlabeled set with a pretext task.
2. **Discard** the task-specific parts (a decoder, a projection head).
3. **Adapt** to the real task. The cheapest way is to freeze the encoder and train a linear classifier on its outputs (**linear probing**). The most accurate way is usually to continue training everything on the labeled data (**fine-tuning**). The section on [evaluating representations](#evaluating-representations) compares them.

## Contrastive learning

### The idea

Take an image and make two different altered versions of it: crop different regions, shift the colors, blur one. A person can still tell both came from the same photo. Call these two **views** a **positive pair**. Views of two different images form a **negative pair**.

**Contrastive learning** trains the encoder so that positives land close together and negatives land far apart. The alterations are called **augmentations**, the same operations used as a [regularizer](./training-techniques#other-regularizers) in supervised training. Here they have a larger job. Requiring the two views to agree tells the network exactly which differences do not matter (crop position, color balance) without anyone naming what does.

The negatives are needed. Without them the task "make these two vectors equal" has a trivial solution: output the same vector for everything. Negatives rule that out, because a constant output cannot tell the positive from the rest.

<figure>
<svg viewBox="0 0 360 262" width="360" role="img" aria-label="Two-view contrastive setup. One image is augmented twice. Both views pass through the same encoder to give representations h, then through a projection head to give embeddings z. The loss pulls the two z vectors together and pushes them away from embeddings of other images.">
  <defs><marker id="rl1" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="150" y="6" width="60" height="28" rx="4"/>
    <rect x="40" y="60" width="80" height="26" rx="4"/>
    <rect x="240" y="60" width="80" height="26" rx="4"/>
    <rect x="40" y="106" width="80" height="28" rx="4"/>
    <rect x="240" y="106" width="80" height="28" rx="4"/>
    <rect x="40" y="160" width="80" height="28" rx="4"/>
    <rect x="240" y="160" width="80" height="28" rx="4"/>
    <circle cx="80" cy="224" r="14"/>
    <circle cx="280" cy="224" r="14"/>
    <path d="M165 34 L92 57" marker-end="url(#rl1)"/>
    <path d="M195 34 L268 57" marker-end="url(#rl1)"/>
    <path d="M80 86 L80 103" marker-end="url(#rl1)"/>
    <path d="M280 86 L280 103" marker-end="url(#rl1)"/>
    <path d="M80 134 L80 157" marker-end="url(#rl1)"/>
    <path d="M280 134 L280 157" marker-end="url(#rl1)"/>
    <path d="M80 188 L80 207" marker-end="url(#rl1)"/>
    <path d="M280 188 L280 207" marker-end="url(#rl1)"/>
    <path d="M122 120 L238 120" stroke-dasharray="4 3"/>
    <path d="M98 224 L170 224" marker-end="url(#rl1)"/>
    <path d="M262 224 L190 224" marker-end="url(#rl1)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="180" y="25">image x</text>
    <text x="80" y="78">view 1</text>
    <text x="280" y="78">view 2</text>
    <text x="80" y="125">encoder f</text>
    <text x="280" y="125">encoder f</text>
    <text x="80" y="179">head g</text>
    <text x="280" y="179">head g</text>
    <text x="80" y="229">z₁</text>
    <text x="280" y="229">z₂</text>
    <text x="118" y="42" font-size="12" text-anchor="end">augment</text>
    <text x="242" y="42" font-size="12" text-anchor="start">augment</text>
    <text x="180" y="113" font-size="12">shared weights</text>
    <text x="180" y="151" font-size="12">representation h</text>
    <text x="180" y="212" font-size="12">pull together</text>
    <text x="180" y="254" font-size="12">push away from other images in the batch</text>
  </g>
</svg>
<figcaption>The two-view setup used by SimCLR and its relatives. One image gives two augmented views. The same encoder and projection head process both. The loss acts on the embeddings z, and the representation h before the head is what gets kept.</figcaption>
</figure>

### InfoNCE as a classification problem

How should "close to the positive, far from the negatives" become a number? Turn it into a quiz. Give the model an anchor $x$ and a line-up of $K + 1$ candidates $y_0, \dots, y_K$. Exactly one candidate is the anchor's positive, drawn from $p(y \mid x)$. The other $K$ are negatives, drawn from the overall distribution $p(y)$ with no regard to $x$. The model must say which candidate is the positive.

What would a perfect player do? By Bayes' rule, the probability that candidate $i$ is the positive is proportional to the probability of the whole line-up if $i$ were the one drawn from $p(y \mid x)$:

$$
P(\text{positive is } i \mid x, y_{0:K})
= \frac{p(y_i \mid x) \prod_{j \ne i} p(y_j)}{\sum_{l} p(y_l \mid x) \prod_{j \ne l} p(y_j)}
= \frac{r(x, y_i)}{\sum_{l=0}^{K} r(x, y_l)},
\qquad r(x, y) = \frac{p(y \mid x)}{p(y)} .
$$

The second step divides top and bottom by $\prod_j p(y_j)$. So the ideal player scores each candidate by the **density ratio** $r$, which asks "how much more likely is this $y$ given $x$ than it is in general?", and then normalizes. That is a softmax over $\log r$.

Now replace the unknown $\log r$ with a learned score $s(x, y)$ and train it with ordinary [cross-entropy](../math/information-theory#cross-entropy-as-a-loss-function) on this $(K+1)$-way classification:

$$
\mathcal{L}_{\text{InfoNCE}} = -\,\mathbb{E}\left[\log \frac{e^{s(x, y^+)}}{e^{s(x, y^+)} + \sum_{j=1}^{K} e^{s(x, y_j^-)}}\right].
$$

This is the **InfoNCE** loss, introduced by van den Oord, Li and Vinyals (2018) under the name contrastive predictive coding. Cross-entropy is minimized by the true posterior, so the best possible score function is $s(x, y) = \log r(x, y)$ plus any term that depends on $x$ alone (such a term cancels in the softmax). The loss teaches the score to be a log density ratio.

In practice the score is a similarity between embeddings divided by a **temperature** $\tau$:

$$
s(x, y) = \frac{\operatorname{sim}(z_x, z_y)}{\tau}, \qquad \operatorname{sim}(u, v) = \frac{u \cdot v}{\lVert u \rVert\, \lVert v \rVert} .
$$

And the negatives are free. In a batch of $N$ positive pairs, the other $N - 1$ items serve as negatives for each anchor (**in-batch negatives**), so the loss is a cross-entropy over the rows of an $N \times N$ similarity matrix with the correct answers on the diagonal. That is the matrix drawn in the [CLIP figure](../computer-vision/vision-transformers-and-clip#clip).

Two sanity checks fall out of the classification view. A model that knows nothing gives every candidate the same score, so the loss is $\log N$, the entropy of a uniform guess among $N$. And the gradient has the usual softmax form. Writing $p_{ij}$ for the softmax probability that anchor $i$ assigns to candidate $j$, and $s_{ij}$ for the cosine similarity before dividing by $\tau$:

$$
\frac{\partial \mathcal{L}_i}{\partial s_{ij}} = \frac{1}{\tau}\big(p_{ij} - \mathbb{1}[j = i]\big).
$$

For the positive this is negative (raise the similarity, with force $1 - p_{ii}$). For every negative it is positive (lower the similarity, with force $p_{ij}$). Once the model is confident, $p_{ii} \to 1$ and all the forces vanish.

```python
import numpy as np


def unit_rows(z):
    return z / np.linalg.norm(z, axis=1, keepdims=True)


def info_nce_from_sims(sims, tau):
    """sims[i, j] = similarity of anchor i and candidate j; the positive for anchor i is candidate i."""
    logits = sims / tau
    logits = logits - logits.max(axis=1, keepdims=True)                 # numerical stability
    log_probs = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    return -np.mean(np.diag(log_probs)), np.exp(log_probs)


def info_nce_two_views(anchors, candidates, tau=0.1):
    return info_nce_from_sims(unit_rows(anchors) @ unit_rows(candidates).T, tau)


rng = np.random.default_rng(0)
n, dim = 8, 16

# 1. A collapsed encoder (same vector for every input) sits exactly at chance: log N.
same = np.tile(rng.normal(size=dim), (n, 1))
assert np.isclose(info_nce_two_views(same, same)[0], np.log(n))

# 2. Positives identical and negatives orthogonal: the loss is near zero.
assert info_nce_two_views(np.eye(n, dim), np.eye(n, dim))[0] < 1e-3

# 3. The gradient with respect to the similarities is (p - identity) / (N tau).
tau = 0.2
sims = rng.uniform(-1, 1, size=(n, n))
loss, probs = info_nce_from_sims(sims, tau)
analytic = (probs - np.eye(n)) / (n * tau)
numeric = np.zeros_like(sims)
for i in range(n):
    for j in range(n):
        bumped = sims.copy()
        bumped[i, j] += 1e-6
        numeric[i, j] = (info_nce_from_sims(bumped, tau)[0] - loss) / 1e-6
assert np.allclose(analytic, numeric, atol=1e-5)
assert np.all(np.diag(analytic) < 0) and np.all(analytic[~np.eye(n, dtype=bool)] > 0)


def numeric_grad(f, x, eps=1e-5):
    grad = np.zeros_like(x)
    for idx in np.ndindex(*x.shape):
        up, down = x.copy(), x.copy()
        up[idx] += eps
        down[idx] -= eps
        grad[idx] = (f(up) - f(down)) / (2 * eps)
    return grad


# 4. One gradient step on the anchors pulls positives together and pushes negatives away.
anchors, candidates = rng.normal(size=(n, dim)), rng.normal(size=(n, dim))
grad = numeric_grad(lambda a: info_nce_two_views(a, candidates, tau)[0], anchors)
stepped = anchors - 0.5 * grad
off_diagonal = ~np.eye(n, dtype=bool)
cos_before = unit_rows(anchors) @ unit_rows(candidates).T
cos_after = unit_rows(stepped) @ unit_rows(candidates).T
assert np.diag(cos_after).mean() > np.diag(cos_before).mean()            # positives closer
assert cos_after[off_diagonal].mean() < cos_before[off_diagonal].mean()  # negatives farther
assert info_nce_two_views(stepped, candidates, tau)[0] < info_nce_two_views(anchors, candidates, tau)[0]
```

### InfoNCE as a bound on mutual information

The "Info" in the name comes from a second reading. The [mutual information](../math/information-theory#joint-entropy-conditional-entropy-and-mutual-information) between the two views is the average log density ratio:

$$
I(X; Y) = \mathbb{E}_{p(x, y)}\left[\log \frac{p(y \mid x)}{p(y)}\right] = \mathbb{E}\big[\log r(x, y)\big].
$$

The loss was just shown to train $s$ towards $\log r$, so it is plausible that the loss says something about $I$. It does. For any score function and $K$ negatives,

$$
I(X; Y) \;\ge\; \log(K + 1) - \mathcal{L}_{\text{InfoNCE}} .
$$

A sketch of why, at the optimal score $s = \log r$. Divide the fraction inside the loss by $r(x, y^+)$:

$$
\mathcal{L}^{*} = \mathbb{E}\left[\log\left(1 + \frac{1}{r(x, y^+)} \sum_{j=1}^{K} r(x, y_j^-)\right)\right].
$$

Each negative is drawn from $p(y)$, and $\mathbb{E}_{p(y)}[r(x, y)] = \int p(y \mid x)\,dy = 1$, so the sum is close to $K$ when $K$ is large. That leaves roughly $\mathbb{E}[\log(1 + K / r)]$, which is close to $\mathbb{E}[\log((K+1)/r)] = \log(K+1) - I(X; Y)$ when the ratios are large. Any other score function has a loss at least as high as $\mathcal{L}^*$, which only loosens the inequality. The original paper argues along these lines and notes the bound tightens as $K$ grows. A rigorous proof that holds for every $K$ is in Poole et al. (2019).

Minimizing the loss therefore **maximizes a lower bound** on the information the two embeddings share. But look at the right-hand side: the loss is never negative, so the bound can never report more than

$$
\log(K + 1) \quad \text{nats},
$$

or $\log N$ for a batch of $N$ with in-batch negatives. This is the **$\log K$ ceiling**. With 256 candidates the estimate tops out at $\ln 256 \approx 5.5$ nats (8 bits), however much the views actually share. Picking 1 item out of 256 can demonstrate at most 8 bits of knowledge. Two crops of one photograph share far more than that, so the quiz can be aced without capturing everything, and a loss near zero means "the task was too easy", not "the representation is complete". More negatives make a harder quiz with a higher ceiling, which is one reason contrastive methods want large batches.

The bound can be watched in action where the true answer is known. For jointly Gaussian pairs the mutual information and the optimal score both have closed forms.

```python
def info_nce_mi_estimate(num_candidates, rho=0.9, dims=4, batches=60, seed=0):
    """log(N) - InfoNCE for correlated Gaussian pairs, using the optimal score log p(y|x)/p(y)."""
    rng = np.random.default_rng(seed)
    total = 0.0
    for _ in range(batches):
        x = rng.normal(size=(num_candidates, dims))
        y = rho * x + np.sqrt(1 - rho**2) * rng.normal(size=(num_candidates, dims))
        resid = y[None, :, :] - rho * x[:, None, :]                      # (anchor i, candidate j, dim)
        log_ratio = (-0.5 * np.log(1 - rho**2) - resid**2 / (2 * (1 - rho**2)) + y[None, :, :] ** 2 / 2).sum(-1)
        total += info_nce_from_sims(log_ratio, tau=1.0)[0]
    return np.log(num_candidates) - total / batches


true_mi = -0.5 * 4 * np.log(1 - 0.9**2)                  # 3.32 nats for 4 dimensions at correlation 0.9
estimate_small, estimate_large = info_nce_mi_estimate(8), info_nce_mi_estimate(512)
assert estimate_small < np.log(8) < true_mi              # 8 candidates: stuck below log 8 = 2.08
assert estimate_small < estimate_large < true_mi         # 512 candidates: higher, still a lower bound
assert true_mi - estimate_large < 0.25                   # and now close to the truth
```

One caution about this reading. It is tempting to conclude that contrastive learning works *because* it maximizes mutual information. Tschannen et al. (2019) argue against that: mutual information is unchanged by any invertible re-encoding, including ones that scramble the features into something no linear classifier can use, so a high value cannot by itself make a representation good. What helps is the combination of the objective with the encoder architecture and the form of the score function. Treat the bound as a description of the loss, not as the explanation of its success.

### Temperature and hard negatives

The gradient formula shows what $\tau$ does. Each negative is pushed away with force $p_{ij}/\tau$, and $p_{ij} \propto e^{s_{ij}/\tau}$. A negative that is already far away (low similarity) gets almost no push. A **hard negative**, one that sits close to the anchor, gets most of it. The loss finds its own hard negatives and concentrates on them.

Temperature sets how sharply. At small $\tau$ the softmax is peaked, and nearly all of the repulsion lands on the one or two nearest negatives. At large $\tau$ the softmax is flat, and all negatives are pushed about equally.

```python
def repulsion_share_on_hardest(negative_sims, tau):
    weights = np.exp(np.array(negative_sims) / tau)
    return weights.max() / weights.sum()


negative_sims = [0.7, 0.2, 0.0, -0.4]                    # one hard negative, three easy ones
assert repulsion_share_on_hardest(negative_sims, tau=0.05) > 0.999
assert 0.35 < repulsion_share_on_hardest(negative_sims, tau=1.0) < 0.45
assert np.isclose(repulsion_share_on_hardest(negative_sims, tau=1e6), 0.25, atol=1e-3)
```

Neither extreme is good. With a large $\tau$ the model spends its effort on negatives it has already separated and learns slowly. With a very small $\tau$ it obsesses over the nearest neighbors, and those are often **false negatives**: a different photo of the same kind of object, which *should* be close. Pushing them apart damages exactly the structure a downstream classifier wants. Wang and Liu (2020) call this the uniformity-tolerance dilemma. In SimCLR's ablation an intermediate temperature (0.1) gave better features than either a smaller or a larger one, and the right value depends on the data. CLIP sidesteps the choice by learning $\tau$.

## SimCLR

**SimCLR** (Chen, Kornblith, Norouzi and Hinton, 2020) is contrastive learning with everything optional removed. Its value is partly the method and partly the careful ablations, which established three things that later methods inherited.

The pipeline is the figure above. For a batch of $N$ images, make two views of each, giving $2N$ views. Encode each view to a representation $h = f(x)$, pass it through a small **projection head** to get $z = g(h)$, and apply InfoNCE to the $z$ vectors with cosine similarity. For each view the positive is the other view of the same image, and the other $2(N - 1)$ views are negatives.

**Augmentations are the supervision.** The views define what "same" means, so the choice of augmentation is the choice of task. SimCLR found that one combination mattered above all: random cropping together with strong color distortion. Cropping alone has a shortcut. Two crops of one photo share nearly the same color histogram, so the network can match them by color statistics without recognizing anything. Distorting color independently in each view closes that shortcut and forces the network to rely on shape and content.

**The projection head, and why $h$ is taken before it.** The head $g$ is a small MLP with one hidden layer. After pretraining it is thrown away, and downstream tasks use $h$. That looks wasteful, but $h$ gave markedly better linear-probe accuracy than $z$ (by more than 10 points in the paper). The explanation offered is that the loss demands $z$ be *invariant* to the augmentations, and invariance means deleting information: $z$ should not know how the image was colored or where it was cropped. Some of that information is useful downstream. The head gives the network a place to do the deleting, so that the layer below can stay rich. The paper checked this directly: the applied transformation could be predicted far more accurately from $h$ than from $z$.

**Large batches and long training.** Negatives come from the batch, so batch size sets the number of negatives, the difficulty of the quiz and the ceiling of the bound. SimCLR used batches of up to 8,192 images and reported that contrastive learning benefits from larger batches and longer schedules more than supervised learning does. That is expensive, and it prompted the next idea.

**MoCo: negatives without the giant batch.** **Momentum Contrast** (He, Fan, Wu, Xie and Girshick, 2019) decouples the number of negatives from the batch size. It keeps a **queue** of embeddings from recent batches and uses the whole queue as negatives. The problem is staleness: embeddings computed many steps ago came from an older encoder, and comparing against them is inconsistent. MoCo's fix is to compute the queued embeddings with a second **momentum encoder** whose weights are an exponential moving average of the trained encoder's weights,

$$
\theta_{\text{key}} \leftarrow m\,\theta_{\text{key}} + (1 - m)\,\theta_{\text{query}}, \qquad m \text{ close to } 1 .
$$

Because it changes slowly, embeddings made a few hundred steps apart are still comparable. Only the query encoder receives gradients. This slowly moving copy of the network turned out to be more important than the queue, as the next sections show.

## Alignment and uniformity

Wang and Isola (2020) gave a clean way to read what a contrastive loss does to embeddings that live on the unit sphere. Split the per-anchor loss with a line of algebra:

$$
-\log \frac{e^{s_{ii}/\tau}}{\sum_j e^{s_{ij}/\tau}}
= \underbrace{-\frac{s_{ii}}{\tau}}_{\text{alignment}} \;+\; \underbrace{\log \sum_j e^{s_{ij}/\tau}}_{\text{uniformity}} .
$$

The first term only involves the positive pair and is lowest when the two views coincide. The second is a soft maximum of the anchor's similarity to everything, and is lowest when no other point is near. They name the two properties:

- **Alignment:** positive pairs map to nearby points. Measured as the average squared distance between positives, $\mathbb{E}\,\lVert z - z^+ \rVert^2$. Lower is better.
- **Uniformity:** the embeddings of all inputs spread evenly over the sphere, so they keep as much information as possible. Measured as $\log \mathbb{E}\, e^{-2 \lVert z_a - z_b \rVert^2}$ over random pairs. Lower is better, and it is highest (zero) when all points coincide.

The two pull against each other, and each alone is useless. Perfect alignment with no uniformity is collapse: one point for everything. Perfect uniformity with no alignment is a random scatter that carries no notion of similarity. A good encoder scores well on both, and they make a quick diagnostic: when a contrastive model is underperforming, these two numbers say which half is failing.

```python
def alignment(z1, z2):
    return np.mean(np.sum((z1 - z2) ** 2, axis=1))


def uniformity(z, t=2.0):
    sq_dists = np.sum((z[:, None, :] - z[None, :, :]) ** 2, axis=-1)
    pairs = np.triu_indices(len(z), k=1)
    return np.log(np.mean(np.exp(-t * sq_dists[pairs])))


rng = np.random.default_rng(1)
points = unit_rows(rng.normal(size=(200, 8)))
good_view = unit_rows(points + 0.05 * rng.normal(size=points.shape))     # positives stay close
unrelated = unit_rows(rng.normal(size=points.shape))                     # "positives" are random
collapsed = np.tile(points[0], (200, 1))

assert alignment(collapsed, collapsed) == 0 and np.isclose(uniformity(collapsed), 0)   # aligned, not uniform
assert alignment(points, unrelated) > 1.5 and uniformity(points) < -3                  # uniform, not aligned
assert alignment(points, good_view) < 0.05 and uniformity(points) < -3                 # both
```

## Collapse, and learning without negatives

### Why dropping the negatives should fail

Negatives are a nuisance. They demand big batches or queues, and some of them are false. So remove them and keep only the alignment term: make the two views' embeddings equal.

$$
\mathcal{L} = \lVert f(x_1) - f(x_2) \rVert^2 .
$$

This loss has a global minimum that is worthless. If $f$ outputs the same vector for every input, the loss is exactly zero. This is **collapse** (also called representational collapse), and gradient descent finds it readily. It is a relative of [mode collapse in GANs](./generative-models#why-gans-are-hard-to-train): an objective that can be satisfied degenerately will be.

The demonstration below makes this concrete with a linear encoder. Each input has three "content" dimensions that carry a class and five "nuisance" dimensions that the augmentation re-randomizes, all mixed together by a rotation so the encoder cannot simply read them off. Trained on the invariance loss alone, the encoder shrinks to zero. Adding a term that insists every output dimension keep a standard deviation of at least 1, plus a term that decorrelates the dimensions, gives an encoder that keeps the content and drops the nuisance. (Those two extra terms are the VICReg method described below.)

```python
CLASS_CENTERS = np.array([[2.0, 0, 0], [-2.0, 0, 0], [0, 2.0, 0], [0, -2.0, 0]])
MIXING = np.linalg.qr(np.random.default_rng(2).normal(size=(8, 8)))[0]   # a fixed rotation of input space


def sample_content(rng, n):
    labels = rng.integers(0, 4, size=n)
    return CLASS_CENTERS[labels] + 0.3 * rng.normal(size=(n, 3)), labels


def render_view(rng, content):
    """An 'augmented view': jitter the content slightly and draw fresh nuisance values."""
    jittered = content + 0.3 * rng.normal(size=content.shape)
    nuisance = 3.0 * rng.normal(size=(len(content), 5))
    return np.concatenate([jittered, nuisance], axis=1) @ MIXING.T


def joint_embedding_loss(weights, view1, view2, var_weight, cov_weight):
    """Invariance + variance hinge + covariance penalty for a linear encoder z = W x. Returns loss, dL/dW."""
    n, out_dim = len(view1), weights.shape[0]
    z1, z2 = view1 @ weights.T, view2 @ weights.T
    loss = np.mean(np.sum((z1 - z2) ** 2, axis=1))                       # invariance: views agree
    grad_z1 = 2 * (z1 - z2) / n
    grad_z2 = -grad_z1
    for z, grad_z in ((z1, grad_z1), (z2, grad_z2)):
        centered = z - z.mean(axis=0)
        std = np.sqrt(centered.var(axis=0) + 1e-4)
        loss += var_weight * np.sum(np.maximum(0.0, 1.0 - std))          # variance: each dim has std >= 1
        grad_z -= var_weight * (std < 1.0) * centered / (n * std)
        cov = centered.T @ centered / n
        off_diag = cov - np.diag(np.diag(cov))
        loss += cov_weight * np.sum(off_diag**2) / out_dim               # covariance: dims decorrelated
        grad_z += cov_weight * 4 * centered @ off_diag / (n * out_dim)
    return loss, grad_z1.T @ view1 + grad_z2.T @ view2


def train_linear_encoder(var_weight, cov_weight, steps=2000, lr=0.01, seed=3):
    rng = np.random.default_rng(seed)
    weights = 0.1 * rng.normal(size=(3, 8))
    for _ in range(steps):
        content, _ = sample_content(rng, 256)
        _, grad = joint_embedding_loss(weights, render_view(rng, content), render_view(rng, content),
                                       var_weight, cov_weight)
        weights -= lr * grad
    return weights


# The hand-written gradient matches a numerical one.
_rng = np.random.default_rng(4)
_content, _ = sample_content(_rng, 32)
_v1, _v2, _w = render_view(_rng, _content), render_view(_rng, _content), 0.1 * _rng.normal(size=(3, 8))
assert np.allclose(joint_embedding_loss(_w, _v1, _v2, 5.0, 1.0)[1],
                   numeric_grad(lambda w: joint_embedding_loss(w, _v1, _v2, 5.0, 1.0)[0], _w), atol=1e-4)

encoder_collapsed = train_linear_encoder(var_weight=0.0, cov_weight=0.0)     # invariance only
encoder_healthy = train_linear_encoder(var_weight=5.0, cov_weight=1.0)       # with the two extra terms

_content, _ = sample_content(_rng, 2000)
_inputs = render_view(_rng, _content)
assert (_inputs @ encoder_collapsed.T).std(axis=0).max() < 1e-2              # every output is (nearly) constant
assert (_inputs @ encoder_healthy.T).std(axis=0).min() > 0.9                 # outputs still vary

# The healthy encoder reads the content directions and ignores the nuisance directions.
in_content_basis = encoder_healthy @ MIXING                                  # columns 0-2 content, 3-7 nuisance
assert np.linalg.norm(in_content_basis[:, 3:]) < 0.05 * np.linalg.norm(in_content_basis[:, :3])
```

Given that, the surprise of 2020 was a family of methods that use no negatives and no explicit anti-collapse term in the loss, and work anyway.

### BYOL

**Bootstrap Your Own Latent** (Grill et al., 2020) uses two networks.

- The **online** network has an encoder, a projection head, and one extra piece on top: a small MLP called the **predictor**.
- The **target** network has the same encoder and projector architecture, no predictor, and its own weights.

One view goes through the online network and the other through the target. The online network's predictor output is trained to match the target network's projection of the other view, using squared error between the normalized vectors (equivalently, cosine similarity). The roles of the views are then swapped and the two losses added.

Two rules make it work:

1. **Stop-gradient.** The target's output is treated as a constant. Gradients flow only into the online network.
2. **EMA target.** After each step the target's weights move a small way towards the online weights, $\xi \leftarrow m\,\xi + (1 - m)\,\theta$, with $m$ close to 1. This is MoCo's momentum encoder, now supplying the regression target instead of negatives.

<figure>
<svg viewBox="0 0 360 226" width="360" role="img" aria-label="Student-teacher setup with stop-gradient. View 1 enters the student or online network followed by a predictor. View 2 enters the teacher or target network. A loss matches the two outputs. Gradients flow only into the student. The teacher's weights are an exponential moving average of the student's.">
  <defs><marker id="rl2" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="30" y="48" width="120" height="30" rx="4"/>
    <rect x="210" y="48" width="120" height="30" rx="4"/>
    <rect x="45" y="104" width="90" height="28" rx="4"/>
    <rect x="130" y="163" width="100" height="30" rx="4"/>
    <path d="M90 26 L90 45" marker-end="url(#rl2)"/>
    <path d="M270 26 L270 45" marker-end="url(#rl2)"/>
    <path d="M152 63 L207 63" stroke-dasharray="4 3" marker-end="url(#rl2)"/>
    <path d="M90 78 L90 101" marker-end="url(#rl2)"/>
    <path d="M90 132 L90 178 L127 178" marker-end="url(#rl2)"/>
    <path d="M270 78 L270 178 L233 178" marker-end="url(#rl2)"/>
    <path d="M262 130 L278 122"/>
    <path d="M262 136 L278 128"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="90" y="20">view 1</text>
    <text x="270" y="20">view 2</text>
    <text x="90" y="68">student (online)</text>
    <text x="270" y="68">teacher (target)</text>
    <text x="90" y="123">predictor</text>
    <text x="180" y="183">match outputs</text>
    <text x="180" y="56" font-size="12">EMA</text>
    <text x="256" y="133" font-size="12" text-anchor="end">stop-gradient</text>
    <text x="180" y="216" font-size="12">gradients update the student only</text>
  </g>
</svg>
<figcaption>The student-teacher pattern shared by BYOL and DINO. The teacher is a slowly moving average of the student and receives no gradient. BYOL adds a predictor on the student side and matches vectors. DINO has no predictor, matches probability distributions, and centers and sharpens the teacher's output.</figcaption>
</figure>

Why does this not collapse? The constant solution still has zero loss. The honest answer has three parts.

- **The dynamics do not minimize that loss.** With a stop-gradient and a target that is updated by averaging, the pair of networks is not doing gradient descent on any single objective. Which points are stable is a question about the dynamics, not about where the loss is lowest. The BYOL authors make this point and compare it to the two-player dynamics of GANs.
- **The asymmetry matters, empirically.** BYOL's ablations show the representation collapses if the predictor is removed, and that updating the target instantly (no averaging) wrecks training. The predictor and the slow target are doing real work.
- **Theory exists for simplified cases.** Tian, Chen and Ganguli (2021) analyze the dynamics in linear networks and show how the predictor, the stop-gradient and weight decay together keep the weights from shrinking to the trivial solution. There is still no complete account for deep nonlinear networks.

One way to hold the intuition: the predictor has to map one view's embedding to the *average* of what the target says about other views. If the online encoder discarded information, that prediction would get harder for the current target, not easier, so along the training path the encoder is rewarded for keeping what the target still distinguishes. The target only follows slowly, which gives the online network time to stay ahead instead of the two sliding to a constant together.

**SimSiam** (Chen and He, 2020) is BYOL with the momentum encoder removed: both branches share the same weights, one has a predictor, and the other is wrapped in a stop-gradient. It still works, without negatives, large batches or a momentum encoder, and it collapses the moment the stop-gradient is taken away. That isolates the stop-gradient as the essential ingredient and the moving average as a helpful extra.

### DINO: self-distillation with no labels

**DINO** (Caron et al., 2021) recasts the same student-teacher picture as [distillation](#knowledge-distillation), a topic covered later in this chapter, and applies it to [vision transformers](../computer-vision/vision-transformers-and-clip#vision-transformers). The name stands for self-**di**stillation with **no** labels.

- The student and teacher have the same architecture. Each ends in a head that outputs logits over $K$ dimensions (think of them as $K$ made-up categories with no assigned meaning), turned into a probability distribution by a softmax with a temperature.
- The student is trained with cross-entropy to match the teacher's distribution for a *different* view of the same image. The teacher gets a stop-gradient and is an EMA of the student. There is no predictor.
- **Multi-crop:** the teacher sees only large "global" crops. The student also sees several small "local" crops and must match the teacher's output for the global ones. Predicting the whole from a part pushes the features towards objects instead of textures.

With no predictor and no negatives, what prevents collapse? There are two ways for a distribution-valued output to collapse, and DINO blocks each with one operation on the teacher's output:

- **Centering** blocks "one dimension wins for every input". A running mean of the teacher's logits over recent batches (the center) is subtracted before the softmax. A dimension that is large for *every* image is cancelled, and only what distinguishes one image from another survives. Centering alone pushes towards the other failure: a flat, uniform output.
- **Sharpening** blocks "uniform output for every input". The teacher's softmax uses a lower temperature than the student's (0.04 to 0.07 against 0.1 in the paper), so the target is always more peaked than the student's current guess, and the student is pulled towards confident outputs. Sharpening alone pushes towards one dimension winning.

The two failure modes are opposite, each fix encourages the other's failure, and together they balance. The snippet below shows what each operation does to a batch of teacher outputs. The per-image entropy says whether individual outputs are confident, and the entropy of the batch average says whether different images use different dimensions. A healthy teacher wants the first low and the second high.

```python
def softmax_rows(logits, temp):
    scaled = logits / temp
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def entropy(p):
    return -np.sum(p * np.log(p + 1e-12), axis=-1)


rng = np.random.default_rng(5)
num_images, num_dims = 512, 16
teacher_logits = rng.normal(size=(num_images, num_dims))     # what differs from image to image
teacher_logits[:, 3] += 6.0                                  # one dimension is large for every image
center = teacher_logits.mean(axis=0)                         # DINO keeps a running average of this
max_entropy = np.log(num_dims)

sharpen_only = softmax_rows(teacher_logits, temp=0.2)
assert entropy(sharpen_only.mean(axis=0)) < 0.1 * max_entropy            # every image picks dimension 3

center_only = softmax_rows(teacher_logits - center, temp=10.0)           # high temperature: no sharpening
assert entropy(center_only).mean() > 0.99 * max_entropy                  # every output is almost uniform

both = softmax_rows(teacher_logits - center, temp=0.2)
assert entropy(both).mean() < 0.4 * max_entropy                          # each output is confident
assert entropy(both.mean(axis=0)) > 0.95 * max_entropy                   # and the dimensions are shared out
```

**Emergent segmentation.** The most striking result in the DINO paper was not a benchmark number. A vision transformer summarizes the image in a special `[CLS]` token, and its attention weights show which patches that token reads. In a DINO-trained ViT, the last layer's `[CLS]` attention maps trace the outlines of the objects in the image, even though no label, box or mask was ever provided. Thresholding the maps gave object masks that matched ground truth far better than the same maps from a supervised ViT. The supervised network only had to find enough evidence to pick a class. The self-supervised one, forced to make its description of a small crop agree with its description of the whole image, had to work out which pixels belong to the same thing. DINO features also work unusually well with a plain k-nearest-neighbor classifier, a sign that the embedding space itself is well organized.

### Barlow Twins and VICReg: redundancy reduction

A third family prevents collapse with an explicit term in the loss and needs no negatives, no predictor, no stop-gradient and no moving average. Both branches are the same network.

- **Barlow Twins** (Zbontar et al., 2021) computes the cross-correlation matrix between the two views' embeddings, over a batch, one row and column per embedding dimension. The loss drives this matrix towards the identity. Ones on the diagonal mean each dimension agrees across the two views (invariance). Zeros off the diagonal mean different dimensions are uncorrelated, so no dimension is a copy of another (**redundancy reduction**), and a constant output is impossible because a constant has no correlation with anything.
- **VICReg** (Bardes, Ponce and LeCun, 2021) spells the same idea out as three terms: **v**ariance (each dimension's standard deviation over the batch must stay above a threshold), **i**nvariance (the two views' embeddings should match) and **c**ovariance (off-diagonal covariances are pushed to zero). The variance term is a direct statement of "do not collapse". The collapse demonstration above is exactly this loss on a linear encoder.

Compare the families by what they compare. Contrastive methods compare **samples**: this image against those images. Redundancy-reduction methods compare **dimensions**: this feature against those features. Both stop every input from mapping to the same point.

## Masked image modeling

The same masked-prediction idea applied to speech (wav2vec 2.0 and HuBERT) is in [Speech and audio models](../nlp/speech-and-audio#self-supervised-speech).

### Masked autoencoders

The joint-embedding methods above all depend on hand-designed augmentations. **Masked image modeling** uses a pretext task that needs almost none: hide part of the image and predict it. The **masked autoencoder**, or **MAE** (He et al., 2021), is the simplest successful version, and it is the [autoencoder](./generative-models#autoencoders-compress-but-do-not-generate) idea with a twist.

1. Cut the image into patches, as a [vision transformer](../computer-vision/vision-transformers-and-clip#vision-transformers) does.
2. **Mask a high fraction.** Pick 75% of the patches at random and remove them.
3. **Encode only what is visible.** A large ViT encoder processes the remaining 25% of patches. The masked patches are not replaced with a placeholder. They are simply absent from the encoder's input.
4. **Decode with a small network.** Put a shared, learned **mask token** at each missing position, add position embeddings so the decoder knows where each token belongs, and run a lightweight transformer decoder over the full set.
5. **Reconstruct pixels.** The decoder outputs pixel values for each patch. The loss is mean squared error against the true pixels, computed on the masked patches only.

After pretraining the decoder is discarded and the encoder is kept.

<figure>
<svg viewBox="0 0 360 180" width="360" role="img" aria-label="Masked autoencoder. A four by four grid of patches has twelve patches masked and four visible. Only the visible patches enter a large encoder. A small decoder receives the encoded patches plus mask tokens and outputs pixels for the whole grid. The loss is computed on the masked patches.">
  <defs><marker id="rl3" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="currentColor" fill-opacity="0.35">
    <rect x="58" y="30" width="24" height="24"/>
    <rect x="10" y="54" width="24" height="24"/>
    <rect x="82" y="78" width="24" height="24"/>
    <rect x="34" y="102" width="24" height="24"/>
  </g>
  <g fill="currentColor" fill-opacity="0.15">
    <rect x="296" y="50" width="56" height="56"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1">
    <path d="M10 30 h96 M10 54 h96 M10 78 h96 M10 102 h96 M10 126 h96 M10 30 v96 M34 30 v96 M58 30 v96 M82 30 v96 M106 30 v96"/>
    <path d="M296 50 h56 M296 64 h56 M296 78 h56 M296 92 h56 M296 106 h56 M296 50 v56 M310 50 v56 M324 50 v56 M338 50 v56 M352 50 v56"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="130" y="48" width="72" height="60" rx="4"/>
    <rect x="224" y="60" width="58" height="36" rx="4"/>
    <path d="M108 78 L127 78" marker-end="url(#rl3)"/>
    <path d="M202 78 L221 78" marker-end="url(#rl3)"/>
    <path d="M282 78 L293 78" marker-end="url(#rl3)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="166" y="74">encoder</text>
    <text x="166" y="92" font-size="12">(large)</text>
    <text x="253" y="83">decoder</text>
    <text x="58" y="146" font-size="12">input: 75% masked</text>
    <text x="166" y="126" font-size="12">sees 25%</text>
    <text x="253" y="114" font-size="12">+ mask tokens</text>
    <text x="324" y="126" font-size="12">pixels</text>
    <text x="180" y="170" font-size="12">loss: squared error on the masked patches only</text>
  </g>
</svg>
<figcaption>A masked autoencoder. Shaded patches are the visible quarter. The large encoder runs only on those, and a small decoder fills in the rest from mask tokens. The asymmetry makes pretraining cheap: the expensive network sees a quarter of the tokens.</figcaption>
</figure>

The **asymmetric encoder-decoder** matters for cost as well as quality. Self-attention compares every token with every other, so its cost grows with the square of the number of tokens. An encoder that sees a quarter of the patches does about a sixteenth of the attention work and a quarter of everything else. The paper reports pretraining that is three or more times faster overall, and that feeding mask tokens through the encoder instead is both slower and worse (the encoder would spend capacity on placeholder tokens it never sees in real use).

```python
def random_masking(num_patches, mask_ratio, rng):
    """Returns indices of visible patches, a boolean mask (True = hidden), and the inverse shuffle."""
    num_keep = int(round(num_patches * (1 - mask_ratio)))
    shuffle = rng.permutation(num_patches)
    restore = np.argsort(shuffle)                        # undoes the shuffle
    keep = shuffle[:num_keep]
    hidden = np.ones(num_patches, dtype=bool)
    hidden[keep] = False
    return keep, hidden, restore


rng = np.random.default_rng(6)
patches = rng.normal(size=(196, 768))                    # a 224x224 image in 16x16 patches, already embedded
keep, hidden, restore = random_masking(196, 0.75, rng)
visible = patches[keep]                                  # the encoder's whole input
assert visible.shape == (49, 768) and hidden.sum() == 147

# The decoder's input: encoded visible tokens followed by mask tokens, put back in image order.
mask_token = np.zeros(768)
decoder_input = np.concatenate([visible, np.tile(mask_token, (147, 1))])[restore]
assert np.array_equal(decoder_input[~hidden], patches[~hidden])          # visible patches are back in place
assert np.all(decoder_input[hidden] == 0)                                # mask tokens fill the holes
assert (49 / 196) ** 2 == 1 / 16                                         # encoder attention cost, relative
```

### Why so much is masked, and why text is different

Masked language models hide about 15% of the words. Why does MAE hide 75%?

Because the two kinds of data carry information differently. A word is a symbol somebody chose. Each one is dense with meaning, and guessing a missing word from its sentence already demands a good deal of understanding. Hide three quarters of a sentence and what is left often does not determine the rest at all. Pixels are raw measurements with heavy **spatial redundancy**: a patch usually looks like its neighbors. If only a few patches are hidden, they can be filled in by smearing the surrounding colors inward, with no idea what the picture shows. That is a shortcut. Hiding most of the image removes the neighbors, and the only way left to fill a large hole is to recognize the object and reason about what its missing parts must look like.

The effect is easy to reproduce. Below, smooth random "images" stand in for the redundancy of natural ones, and the predictor is the dumbest possible: average the visible neighbors. At a 15% mask ratio it is nearly perfect, so a network would have nothing to learn. At 75% it fails badly.

```python
def smooth_image(rng, size=14):
    rows, cols = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    image = np.zeros((size, size))
    for _ in range(6):                                   # a few low-frequency waves
        fr, fc = rng.uniform(0, 0.12, size=2)
        image += rng.normal() * np.sin(2 * np.pi * (fr * rows + fc * cols) + rng.uniform(0, 2 * np.pi))
    return image


def neighbor_fill_error(image, mask_ratio, rng):
    """Fill each hidden patch with the mean of its visible 3x3 neighbors. Error relative to image variance."""
    size = image.shape[0]
    _, hidden, _ = random_masking(size * size, mask_ratio, rng)
    hidden = hidden.reshape(size, size)
    errors = []
    for r, c in zip(*np.where(hidden)):
        window = (slice(max(0, r - 1), r + 2), slice(max(0, c - 1), c + 2))
        seen = image[window][~hidden[window]]
        guess = seen.mean() if seen.size else image[~hidden].mean()
        errors.append((guess - image[r, c]) ** 2)
    return np.mean(errors) / image.var()


rng = np.random.default_rng(7)
images = [smooth_image(rng) for _ in range(20)]
error_low_mask = np.mean([neighbor_fill_error(im, 0.15, rng) for im in images])
error_high_mask = np.mean([neighbor_fill_error(im, 0.75, rng) for im in images])
assert error_low_mask < 0.1                              # 15% hidden: copying neighbors nearly solves it
assert error_high_mask > 3 * error_low_mask              # 75% hidden: it does not
```

### How MAE features differ from contrastive ones

MAE and contrastive encoders are good at different things, and it shows up as a split between the two standard evaluations.

- Under **linear probing** (frozen encoder, linear classifier), MAE is worse than a strong contrastive model of the same size.
- Under **fine-tuning** (all weights trained on the labels), MAE is better.

The MAE paper reports both and observes that the two measures are largely uncorrelated across its ablations. It also shows that unfreezing just the last transformer block recovers a large part of the gap, and sums the situation up as features that are less linearly separable but stronger once nonlinearity is allowed.

The reason follows from the objectives. A contrastive loss directly demands that different views of an image map to the same point and different images map elsewhere, which is already close to "classes are linearly separable". A reconstruction loss demands that the features retain enough detail to repaint the pixels. The category of the object is in there, since it is needed to repaint well, but nothing forces it into a form a straight line can read, and the last layers are specialized for reconstruction. Fine-tuning rewrites those layers and reaches the rich information underneath.

### BEiT, iBOT and DINOv2

**BEiT** (Bao, Dong, Piao and Wei, 2021) came slightly before MAE and stays closer to masked language modeling. A separately trained image tokenizer converts each patch into one of a fixed vocabulary of discrete **visual tokens**, and the transformer is trained to predict the token of each masked patch, a classification problem like predicting a masked word. MAE showed the tokenizer is unnecessary: plain pixels, normalized per patch, work as well.

**iBOT** (Zhou et al., 2021) joins masked modeling with DINO. The EMA teacher sees the full image and acts as an "online tokenizer": the student, seeing a masked image, must match the teacher's output at each masked patch position, and also match the teacher's `[CLS]` output across views as in DINO. One loss shapes the whole-image summary and the other shapes the per-patch features.

**DINOv2** (Oquab et al., 2023) scales this combination up: an image-level and a patch-level self-distillation objective, a large automatically curated image collection in place of uncurated web images, and a ViT with about a billion parameters that is then distilled into smaller models. Its stated goal is features that work frozen, with no fine-tuning, at both the image level (classification, retrieval) and the pixel level (segmentation, depth). Frozen self-supervised encoders of this kind are one option for the vision half of [vision-language models](../computer-vision/vision-language-models), alongside encoders trained with [CLIP](../computer-vision/vision-transformers-and-clip#clip)'s image-text contrastive loss.

## Evaluating representations

A pretraining loss going down says the pretext task is being solved. It does not say the features are useful. Usefulness is measured on downstream tasks, and there are three standard protocols that measure different things.

| Protocol | What is trained | What it measures |
|---|---|---|
| k-NN | Nothing | Whether nearby points in feature space share a label |
| Linear probe | One linear layer on frozen features | Whether the information is linearly readable |
| Fine-tuning | Everything | How good a starting point the weights are |

**k-nearest neighbors.** Embed the labeled training set with the frozen encoder, then classify each test point by a vote among its nearest neighbors ([k-NN](../ml/svm-and-knn#k-nearest-neighbors)), usually with cosine similarity. Nothing is trained and almost nothing is tuned, so it is fast and hard to fool. It tests the *metric* structure of the space: are similar things close? That is the property retrieval and clustering depend on.

**Linear probing.** Freeze the encoder, train a [softmax classifier](../ml/linear-models#more-than-two-classes-softmax) on its outputs. It tests whether classes can be separated by hyperplanes. It is more forgiving than k-NN, because a linear layer can ignore useless feature directions and reweight useful ones, where k-NN's distance is polluted by every direction equally. The accuracy is a property of the features and not of a long optimization run, which is why it became the standard way to compare pretraining methods.

**Full fine-tuning.** Initialize from the pretrained weights and train everything on the labeled task. This usually gives the best task accuracy and is what one does to ship a model. As a measurement it answers a different question: how good is this *initialization*? With plenty of labels, fine-tuning can repair mediocre features and blur the difference between pretraining methods. And as MAE showed, it can rank methods in a different order than a linear probe.

**Few-shot and low-label transfer.** The point of pretraining was label efficiency, so measure it: repeat any of the above with 1 to 10 labeled examples per class, or with 1% of the labels. Differences between encoders are largest here. Transfer to *other* datasets, and to dense tasks like [detection and segmentation](../computer-vision/cnns-detection-and-segmentation), tests generality.

The demonstration below reuses the encoder from the collapse section, which was trained with no labels. Raw inputs hide a 4-class signal among large nuisance directions. With only 5 labels per class, k-NN on raw inputs is close to useless (distances are dominated by nuisance), a linear probe on raw inputs is mediocre (20 labels cannot pin down 8 dimensions), and both do far better on the learned features. With 50 labels per class the raw linear probe catches up, while raw k-NN still does not. That last pair is the difference between "linearly readable" and "close in distance".

```python
def linear_probe(train_feats, train_labels, test_feats, num_classes=4, ridge=1e-2):
    """A least-squares linear classifier on frozen features (closed form, so nothing to tune)."""
    design = np.c_[train_feats, np.ones(len(train_feats))]
    targets = np.eye(num_classes)[train_labels]
    coef = np.linalg.solve(design.T @ design + ridge * np.eye(design.shape[1]), design.T @ targets)
    return np.argmax(np.c_[test_feats, np.ones(len(test_feats))] @ coef, axis=1)


def nearest_neighbor(train_feats, train_labels, test_feats):
    sq_dists = np.sum((test_feats[:, None, :] - train_feats[None, :, :]) ** 2, axis=-1)
    return train_labels[np.argmin(sq_dists, axis=1)]


def labeled_inputs(rng, n):
    """One un-augmented observation per example: content plus nuisance, mixed."""
    content, labels = sample_content(rng, n)
    return np.concatenate([content, 3.0 * rng.normal(size=(n, 5))], axis=1) @ MIXING.T, labels


def probe_accuracies(per_class, rng, trials=5):
    """Mean test accuracy of (raw linear, feature linear, raw k-NN, feature k-NN)."""
    test_x, test_y = labeled_inputs(rng, 1000)
    results = []
    for _ in range(trials):
        pool_x, pool_y = labeled_inputs(rng, 2000)
        chosen = np.concatenate([np.where(pool_y == c)[0][:per_class] for c in range(4)])
        x, y = pool_x[chosen], pool_y[chosen]
        feats, test_feats = x @ encoder_healthy.T, test_x @ encoder_healthy.T
        results.append([np.mean(linear_probe(x, y, test_x) == test_y),
                        np.mean(linear_probe(feats, y, test_feats) == test_y),
                        np.mean(nearest_neighbor(x, y, test_x) == test_y),
                        np.mean(nearest_neighbor(feats, y, test_feats) == test_y)])
    return np.mean(results, axis=0)


rng = np.random.default_rng(8)
raw_linear, feat_linear, raw_knn, feat_knn = probe_accuracies(per_class=5, rng=rng)
assert feat_linear > 0.9 and feat_knn > 0.97             # 20 labels are enough on good features
assert raw_linear < 0.9 and raw_knn < 0.6                # and not enough on raw inputs

raw_linear, feat_linear, raw_knn, feat_knn = probe_accuracies(per_class=50, rng=rng)
assert raw_linear > 0.97                                 # more labels: the raw linear probe catches up
assert raw_knn < 0.8                                     # raw distances are still dominated by nuisance

# A collapsed encoder carries no information at all: its probe is at chance.
_x, _y = labeled_inputs(rng, 400)
_collapsed_feats = _x @ encoder_collapsed.T
assert np.mean(linear_probe(_collapsed_feats[:200], _y[:200], _collapsed_feats[200:]) == _y[200:]) < 0.6
```

### Fine-tuning can distort features

Fine-tuning usually wins on test data that resembles the fine-tuning data. Kumar et al. (2022) showed that it can lose, sometimes badly, on data that is shifted away from it (**out-of-distribution**), where a simple linear probe on the same pretrained encoder holds up better. The mechanism is worth understanding because it suggests the fix.

When fine-tuning starts, the new classification head is random, so its outputs are wrong and the error is large. Backpropagation sends that large error into the encoder, and the encoder's features move to compensate for a head that has not learned anything yet. Crucially, they move only in the directions the fine-tuning data exercises. Features for inputs unlike the fine-tuning data stay where they were. The head and the features are now mismatched outside the fine-tuning distribution: the head was fitted to features that have shifted in one region and not in another.

The fix is **linear probe then fine-tune (LP-FT)**: first train only the head with the encoder frozen, then unfreeze everything. The second stage starts with a head that already fits, so the initial error is small and the features barely need to move.

The whole argument can be run in a two-layer linear model. The pretrained features are exactly right, the fine-tuning data covers only some input directions, and the test is on the directions it does not cover.

```python
def two_layer_mse(features, head, x, y):
    return np.mean((x @ features.T @ head - y) ** 2)


def train_two_layer(features, head, x, y, steps, lr, update_features):
    features, head = features.copy(), head.copy()
    for _ in range(steps):
        hidden = x @ features.T
        residual = hidden @ head - y
        grad_head = 2 * hidden.T @ residual / len(x)
        grad_features = 2 * np.outer(head, residual @ x) / len(x)
        head -= lr * grad_head
        if update_features:
            features -= lr * grad_features
    return features, head


rng = np.random.default_rng(9)
in_dim, feat_dim = 10, 2
pretrained = rng.normal(size=(feat_dim, in_dim)) / np.sqrt(in_dim)       # the ideal features
true_head = np.array([1.0, -2.0])
basis = np.linalg.qr(rng.normal(size=(in_dim, in_dim)))[0]
x_id = rng.normal(size=(200, 4)) @ basis[:, :4].T        # fine-tuning data: 4 of the 10 input directions
x_ood = rng.normal(size=(200, 6)) @ basis[:, 4:].T       # shifted test data: the other 6
y_id, y_ood = x_id @ pretrained.T @ true_head, x_ood @ pretrained.T @ true_head
random_head = rng.normal(size=feat_dim)

probe = train_two_layer(pretrained, random_head, x_id, y_id, 5000, 0.5, update_features=False)
finetuned = train_two_layer(pretrained, random_head, x_id, y_id, 5000, 0.1, update_features=True)
lp_ft = train_two_layer(*probe, x_id, y_id, 5000, 0.1, update_features=True)

for features, head in (probe, finetuned, lp_ft):
    assert two_layer_mse(features, head, x_id, y_id) < 1e-10             # all three fit the fine-tuning data
assert two_layer_mse(*probe, x_ood, y_ood) < 1e-10                       # the probe extrapolates
assert two_layer_mse(*finetuned, x_ood, y_ood) > 0.05 * np.var(y_ood)    # fine-tuning from a random head does not
assert np.linalg.norm(finetuned[0] - pretrained) > 0.1                   # because the features moved
assert two_layer_mse(*lp_ft, x_ood, y_ood) < 1e-10                       # probing first prevents it
assert np.linalg.norm(lp_ft[0] - pretrained) < 1e-8
```

Milder remedies follow the same logic: a small learning rate for the pretrained layers and a larger one for the head, lower rates for earlier layers, or updating only a small number of added parameters as in [LoRA](../llms/fine-tuning#parameter-efficient-fine-tuning-lora).

## Knowledge distillation

### Teacher and student

Pretraining answers "how do I get a good network?". **Knowledge distillation** answers "I have a good network that is too big or too slow; how do I get a small one that behaves the same?" Train a small **student** to imitate a large **teacher**. Hinton, Vinyals and Dean (2015) gave the method its standard form, building on earlier model-compression work by Caruana and colleagues. Their original motivation was ensembles: averaging many models is accurate but costly to run, and one model can be trained to reproduce the average.

The obvious question is why imitation should beat training the small model on the labels directly. The data is the same. The answer is that the teacher's output contains far more information per example than a label does.

### Soft targets and dark knowledge

A label for a handwritten digit says "this is a 2". A trained teacher says something like "this is a 2 with probability 0.99, a 3 with probability 0.006, a 7 with probability 0.003, and essentially never a 0". Those small probabilities are not noise. They say that *this particular* 2 looks a bit like a 3, and another 2 with a different stroke might look more like a 7. Summed over a dataset, they describe the teacher's whole similarity structure over classes: which things are confusable and how. Hinton's informal name for the information in the wrong-class probabilities is **dark knowledge**.

A one-hot label carries at most $\log_2 C$ bits for $C$ classes and is identical for every example of a class. A **soft target**, the teacher's full distribution, differs from example to example and gives the student a much richer and lower-noise training signal. Two practical consequences: the student needs fewer examples, and the transfer set does not need labels at all, since the teacher supplies the targets.

### Temperature

There is a problem. A confident teacher puts so little mass on the wrong classes that they barely affect the loss. A probability of $10^{-6}$ against $10^{-9}$ is a thousandfold difference in the teacher's opinion and no difference at all in the cross-entropy gradient.

The fix is to soften both distributions with a **temperature** $T$ in the softmax. With teacher logits $v$ and student logits $z$:

$$
p_i = \frac{e^{v_i / T}}{\sum_j e^{v_j / T}}, \qquad q_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}} .
$$

$T = 1$ is the ordinary softmax. A higher $T$ shrinks the gaps between logits before exponentiating, so the distribution flattens and the small probabilities are magnified into view. As $T \to \infty$ it becomes uniform. The student is trained to match the softened teacher using the same $T$, and is deployed at $T = 1$.

(This is the same knob as the contrastive temperature $\tau$, turned the other way. There, a *low* temperature sharpened the softmax to focus on hard negatives. Here a *high* temperature flattens it to reveal the tail.)

### Where the T-squared factor comes from

The distillation loss for one example is the cross-entropy between the softened distributions, $C = -\sum_i p_i \log q_i$. It differs from $\mathrm{KL}(p \,\Vert\, q)$ only by the teacher's entropy, which does not depend on the student, so the two have the same gradient ([KL divergence](../math/information-theory#kl-divergence-the-extra-cost)). Differentiating through the tempered softmax gives the familiar "prediction minus target", with one extra factor from the chain rule through $z_i / T$:

$$
\frac{\partial C}{\partial z_i} = \frac{1}{T}\,(q_i - p_i).
$$

Now ask how large $q_i - p_i$ is when $T$ is large. For logits that are small relative to $T$, $e^{z_i/T} \approx 1 + z_i/T$. Assume for simplicity that each logit vector has mean zero across the $N$ classes (shifting all logits by a constant does not change a softmax). Then the denominators are about $N$ and

$$
q_i \approx \frac{1 + z_i/T}{N}, \qquad p_i \approx \frac{1 + v_i/T}{N}, \qquad\text{so}\qquad
\frac{\partial C}{\partial z_i} \approx \frac{1}{T} \cdot \frac{z_i - v_i}{N T} = \frac{z_i - v_i}{N\,T^2} .
$$

Two things follow.

- **The gradient shrinks as $1/T^2$:** one factor of $1/T$ from the chain rule, and another because softened distributions are closer together. If the soft loss is added to an ordinary hard-label loss, whose gradient does not depend on $T$, then raising $T$ would silently turn the soft term off. Multiplying the soft term by $T^2$ cancels this and keeps the balance between the two terms roughly fixed while $T$ is tuned.
- **At high temperature, distillation is logit matching.** The gradient $(z_i - v_i)/N$ is that of the squared error $\frac{1}{2N}\sum_i (z_i - v_i)^2$ between student and teacher logits, which is what the earlier model-compression work minimized. Lower temperatures pay less attention to the very negative logits. Those are the least reliable part of the teacher's output, so ignoring them can help, and the paper reports that intermediate temperatures worked best when the student was much smaller than the teacher.

### The combined loss

When labels are available, the student is trained on both signals:

$$
\mathcal{L} = \alpha\, \mathrm{CE}\big(y,\ \operatorname{softmax}(z)\big) \;+\; (1 - \alpha)\, T^2\, \mathrm{KL}\big(\operatorname{softmax}(v / T)\ \Vert\ \operatorname{softmax}(z / T)\big).
$$

The first term is the usual cross-entropy with the true label at $T = 1$. The second is the distillation term at temperature $T$. The teacher's logits $v$ are constants: no gradient flows into the teacher. Hinton et al. found it best to put most of the weight on the soft term. Typical temperatures are in the low single digits.

```python
def soften(logits, temperature):
    scaled = np.atleast_2d(logits) / temperature
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def distill_kl(teacher_logits, student_logits, temperature):
    """KL(teacher || student) at the given temperature, without the T^2 factor, averaged over rows."""
    p, q = soften(teacher_logits, temperature), soften(student_logits, temperature)
    return np.mean(np.sum(p * (np.log(p) - np.log(q)), axis=1))


# Dark knowledge: the teacher thinks this "2" looks a little like a 3 and less like a 7.
classes = ["0", "2", "3", "7"]
teacher_logits = np.array([-4.0, 9.0, 3.0, 1.0])
sharp, soft = soften(teacher_logits, 1.0)[0], soften(teacher_logits, 4.0)[0]
assert sharp[1] > 0.99 and sharp[2] < 0.01               # at T=1 the wrong classes are nearly invisible
assert soft[2] > 0.1 and soft[2] > soft[3] > soft[0]     # at T=4 their order (3, then 7, then 0) is visible
assert -np.sum(soft * np.log(soft)) > -np.sum(sharp * np.log(sharp))     # higher T, higher entropy

# The gradient of the KL with respect to the student's logits is (q - p) / T.
rng = np.random.default_rng(10)
teacher, student = rng.normal(size=(1, 10)), rng.normal(size=(1, 10))
teacher, student = teacher - teacher.mean(), student - student.mean()    # zero-mean logits


def kl_gradient(temperature):
    return (soften(student, temperature) - soften(teacher, temperature)) / temperature


assert np.allclose(kl_gradient(3.0), numeric_grad(lambda s: distill_kl(teacher, s, 3.0), student), atol=1e-6)

# The T^2 scaling: doubling T divides the raw gradient by about 4 ...
norm_at = {t: np.linalg.norm(kl_gradient(t)) for t in (20.0, 40.0)}
assert np.isclose(norm_at[20.0] / norm_at[40.0], 4.0, rtol=0.05)
# ... so with the T^2 factor the gradient no longer depends on T ...
assert np.isclose(20.0**2 * norm_at[20.0], 40.0**2 * norm_at[40.0], rtol=0.05)
# ... and it equals the logit-matching gradient (z - v) / N.
assert np.allclose(40.0**2 * kl_gradient(40.0), (student - teacher) / 10, atol=0.01)
```

The original paper includes an experiment that shows how much the soft targets carry: a student distilled on a transfer set with every example of the digit 3 removed still classified most test 3s correctly, having learned about 3s only from how much other digits resembled them. The same thing happens in miniature below. Three classes sit in a row, with class 2 between classes 0 and 1. A linear student is trained on inputs from classes 0 and 1 only. With hard labels it never predicts class 2. With the teacher's soft targets it learns where class 2 is, because the teacher gives class 2 more probability on the inputs that lie nearer the middle.

```python
def fit_softmax(x, targets, temperature=1.0, steps=3000, lr=0.5):
    """Softmax regression trained to match `targets` at the given temperature (loss scaled by T^2)."""
    design = np.c_[x, np.ones(len(x))]
    weights = np.zeros((design.shape[1], targets.shape[1]))
    for _ in range(steps):
        q = soften(design @ weights, temperature)
        weights -= lr * temperature * design.T @ (q - targets) / len(x)  # T^2 * (q - p) / T
    return weights


def predict_class(weights, x):
    return np.argmax(np.c_[x, np.ones(len(x))] @ weights, axis=1)


rng = np.random.default_rng(11)
blob_centers = np.array([[-3.0, 0.0], [3.0, 0.0], [0.0, 0.0]])           # class 2 sits between 0 and 1
blob_labels = rng.integers(0, 3, size=1500)
blob_x = blob_centers[blob_labels] + 0.7 * rng.normal(size=(1500, 2))

teacher_weights = fit_softmax(blob_x, np.eye(3)[blob_labels])                # teacher sees all three classes
transfer = blob_labels != 2                                                  # the student never sees class 2
transfer_x, transfer_y = blob_x[transfer], blob_labels[transfer]

hard_student = fit_softmax(transfer_x, np.eye(3)[transfer_y])
soft_targets = soften(np.c_[transfer_x, np.ones(transfer.sum())] @ teacher_weights, 3.0)
soft_student = fit_softmax(transfer_x, soft_targets, temperature=3.0)

class2_x = blob_centers[2] + 0.7 * rng.normal(size=(500, 2))
assert np.mean(predict_class(teacher_weights, class2_x) == 2) > 0.9
assert np.mean(predict_class(hard_student, class2_x) == 2) < 0.02            # hard labels: class 2 is never learned
assert np.mean(predict_class(soft_student, class2_x) == 2) > 0.8             # soft targets: learned from the tail
```

### Why a student can match a teacher it could not have found alone

A small network often has enough capacity to *represent* a good solution and still fails to *find* it from labels. Labels are a noisy, low-information signal: one bit pattern per example, some of them wrong, with nothing to say an ambiguous image is ambiguous. The teacher's function is a cleaner target. It is smooth, it assigns intermediate confidence to intermediate cases, and it can be queried on unlimited unlabeled or synthetic inputs. Distillation replaces a hard search problem with an easier regression onto a function known to work.

Distillation is one of three standard ways to shrink a model, alongside pruning and [quantization](../inference-serving/quantization), and they combine: distill into a smaller architecture, then quantize it.

### Feature and attention distillation

The output distribution is a narrow window onto the teacher, especially with few classes. The student can also be asked to match what happens inside.

- **Feature distillation (hints).** FitNets (Romero et al., 2014) trained a student that was deeper and thinner than its teacher by adding a loss that makes one of the student's intermediate layers predict one of the teacher's. Because the two layers have different widths, a small learned mapping is placed on the student's features first, and the loss is the squared error between the mapped student features and the teacher's.
- **Attention distillation.** Zagoruyko and Komodakis (2016) had a convolutional student match the teacher's spatial attention maps, summaries of *where* in the image each layer's activations are strong, instead of the full feature tensors. In transformers the analogous targets are the attention matrices and hidden states themselves. DistilBERT (Sanh et al., 2019), for instance, combines a masked-language-modeling loss, a soft-target loss and a cosine loss aligning student and teacher hidden states, and reports a model 40% smaller and 60% faster that retains 97% of BERT's language-understanding performance.

Matching internals gives a much higher-dimensional signal per example. The cost is coupling: the student's architecture has to line up with the teacher's somewhere, and forcing a small network to mimic a large one's intermediate computation can be a worse use of its capacity than only matching the answer.

### Self-distillation and ensembles

**Self-distillation** uses a teacher with the same architecture as the student. It sounds pointless, and it is not. Furlanello et al. (2018) trained "born-again" students identical to their teachers and found the students ended up *more* accurate. One reading is that the soft targets act as a learned, per-example form of label smoothing, so the student gets a cleaner signal than its teacher had.

DINO and BYOL are self-distillation taken one step further: the teacher is not a finished model but a moving average of the student itself. An EMA of weights over training behaves like an ensemble of the student's recent selves, and the DINO authors observe that this teacher is consistently better than the student throughout training. So the student always has something slightly better than itself to imitate, and the pair bootstraps upward. That is where BYOL's name comes from.

**Distilling ensembles** was the original use. An [ensemble](../ml/trees-and-ensembles#bagging) of independently trained networks is more accurate and better calibrated than any member, and costs as many forward passes as it has members. Average the members' predicted distributions, use that average as the soft target, and one student network gets much of the ensemble's gain at a single model's cost.

### Distillation for language models

For language models the same ideas apply per token, in three forms.

- **Soft-target distillation.** At every position the teacher gives a distribution over the vocabulary, and the student minimizes the KL divergence to it, usually mixed with the ordinary next-token loss. This needs access to the teacher's logits. The vocabulary has tens of thousands of entries, so every position is a rich soft target.
- **Distillation through generated text.** When only the teacher's text output is available, as with a model behind an API, the student is fine-tuned on prompts paired with the teacher's responses. Each sampled response is a hard target, not a distribution, so more data is needed, but nothing else is required. This is the same activity as training on synthetic data, discussed in [Pretraining data](../llms/pretraining-data).
- **Reasoning distillation.** A teacher that reaches good answers by spending many tokens on step-by-step reasoning, search or multiple attempts can be distilled into a student that produces those answers more directly, or the reasoning traces themselves can be used as training text. [Prompting and test-time compute](../llms/prompting-and-test-time-compute) covers this.

A distilled model inherits the teacher's errors and biases along with its skills, and it is only as good as the transfer set is broad: the student matches the teacher where it was shown the teacher's behaviour, and nowhere else.

## What makes a representation good

The pieces of this chapter all bear on one question, so it is worth collecting the answers.

**Linear separability.** The working definition used throughout: a representation is good for a task if a simple model on top of it does well with few labels. "Simple" is usually linear. This is a statement about how *accessible* the information is, not how much there is. Raw pixels contain all the information in an image and are a terrible representation.

**Invariance and equivariance.** A feature is **invariant** to a transformation if applying the transformation to the input leaves the feature unchanged: $f(t(x)) = f(x)$. It is **equivariant** if the feature changes in a corresponding, predictable way: $f(t(x)) = t'(f(x))$ for some transformation $t'$ acting on features. A [convolution](./architectures#the-convolution-operation) is equivariant to shifts (shift the image and the feature map shifts with it), and pooling the feature map to one vector makes the result invariant. Which one is wanted depends on the task. Classification wants invariance to position. Detection and segmentation need to know *where*, so they want equivariance, and a representation trained to be invariant to cropping has thrown away part of what they need. Invariance is information deleted on purpose.

**Augmentations are the inductive bias.** In joint-embedding methods the augmentations are a declaration of what does not matter. That is prior knowledge supplied by the designer, and it is as consequential as the architecture. Color jitter says "color is not identity", which is right for telling cars from dogs and wrong for telling one bird or flower species from another. When the downstream task depends on something the augmentations erased, the representation fails for a reason no amount of pretraining data will fix. This is also why the projection head helps, and why masked modeling is attractive in domains (medical scans, audio, tabular data) where nobody knows which augmentations are safe: masking assumes very little.

**Dimensional collapse.** Full collapse, a single point, is easy to detect. A subtler failure is **dimensional collapse**: the embeddings vary, but only within a low-dimensional subspace of the space available, so a 2,048-dimensional vector might effectively use a few dozen directions. The rest is wasted capacity, and information that would have lived there is lost. Jing et al. (2021) showed this happens even in contrastive methods, where negatives rule out full collapse. The diagnostic is the spectrum of singular values of a batch of embeddings: a healthy representation has many comparable singular values, a dimensionally collapsed one has a few large values and a long tail near zero. A convenient summary is the **effective rank**, the exponential of the entropy of the normalized singular values. The decorrelation terms of Barlow Twins and VICReg target this failure directly.

```python
def effective_rank(embeddings):
    singular = np.linalg.svd(embeddings - embeddings.mean(axis=0), compute_uv=False)
    weights = singular / singular.sum()
    return np.exp(-np.sum(weights * np.log(weights + 1e-12)))


rng = np.random.default_rng(12)
healthy = rng.normal(size=(500, 16))                                     # uses all 16 directions
squashed = rng.normal(size=(500, 2)) @ rng.normal(size=(2, 16))          # 16 numbers, but only 2 directions
assert effective_rank(healthy) > 15
assert effective_rank(squashed) < 2.01
assert squashed.std(axis=0).min() > 0.1          # every coordinate still varies: a per-dimension check misses it
```

Putting the methods side by side:

| Family | Training signal | What prevents collapse |
|---|---|---|
| Contrastive (SimCLR, MoCo, CLIP) | Tell the positive from negatives | The negatives |
| Self-distillation (BYOL, SimSiam, DINO) | Match a teacher's output for another view | Stop-gradient, plus predictor or centering and sharpening |
| Redundancy reduction (Barlow Twins, VICReg) | Views agree, dimensions decorrelated | Variance and decorrelation terms |
| Masked modeling (MAE, BEiT) | Reconstruct hidden content | The reconstruction target itself |

Masked modeling cannot collapse in the same way, because a constant encoder cannot reconstruct anything. That robustness, and the lack of dependence on augmentations, is its main appeal. Its cost is features that need fine-tuning to show their strength.

## Common traps

- **Using the projection head's output downstream.** The loss is applied to $z$, and the features to keep are $h$, before the head. The head's output has had augmentation-related information stripped out on purpose.
- **Reading a low contrastive loss as a good representation.** The loss depends on batch size and temperature, and it saturates once the quiz is too easy. Compare models by probe accuracy, not by pretraining loss.
- **Comparing InfoNCE values across batch sizes.** Chance level is $\log N$, so a loss of 2.0 means something different at $N = 64$ and $N = 4096$.
- **Thinking the mutual-information bound explains why contrastive learning works.** The bound is capped at $\log N$, and mutual information is blind to how the information is arranged. The architecture and the form of the score function matter as much.
- **Treating in-batch negatives as true negatives.** Some share a class with the anchor. A very low temperature punishes those hardest and damages the structure you want.
- **Forgetting that batch normalization mixes examples.** In contrastive training, batch statistics computed over a batch that contains both views can leak which samples belong together. Implementations take care over this (for example by synchronizing or shuffling batch norm across devices).
- **Removing the stop-gradient or the predictor from BYOL or SimSiam "to simplify".** Each is what stands between the method and collapse.
- **Checking only for full collapse.** Output variance can look fine while the embeddings occupy a small subspace. Look at the singular value spectrum.
- **Ranking methods by linear probe alone.** MAE-style features probe worse and fine-tune better. Pick the evaluation that matches how the encoder will be used.
- **Choosing augmentations by copying a recipe.** They encode what is irrelevant. If the downstream task depends on color, orientation or fine texture, an augmentation that erases it will hurt.
- **Fine-tuning with a freshly initialized head and a high learning rate.** The random head's large early gradients distort good features. Probe first, or use a small learning rate for the pretrained layers.
- **Dropping the $T^2$ factor in distillation,** which makes the soft term fade as the temperature is raised, or applying the temperature to the student and not the teacher. Both use the same $T$ in training, and the student runs at $T = 1$ afterwards.
- **Letting gradients flow into the teacher.** The teacher's outputs are constants in the distillation loss.
- **Expecting a distilled student to exceed its teacher's knowledge.** It can be more accurate on the training distribution through regularization effects, but it inherits the teacher's blind spots.

## Explain it simply

Imagine teaching someone to recognize animals without ever telling them an animal's name.

**Contrastive learning** is a matching game. Take a stack of photos, and make two scruffy copies of each: cropped differently, tinted differently. Shuffle them and ask the learner to pair up the copies that came from the same photo. To win, they cannot rely on the tint or the framing, because you changed those. They have to notice what is actually in the picture. After millions of rounds they have a detailed sense of what makes two pictures "the same kind of thing", and you never used a single name. Later, teaching them the names takes a handful of examples, because the hard part, learning to see, is done.

**BYOL and DINO** are a student copying from a teacher who is just the student from a little while ago, slightly smoothed out. It sounds like it could never work, like two people who both know nothing agreeing with each other. The trick is that the teacher changes slowly and never copies back in the moment, so the student always has a steadier version of itself to aim at, and the two improve together.

**Masked autoencoders** are a jigsaw with three quarters of the pieces removed. If only a few pieces are missing you can fill them in by matching the edges of the pieces around them, and you learn nothing. With most pieces gone, you have to recognize that it is a picture of a horse and work out where the legs must be.

**Distillation** is a master teaching an apprentice. A textbook answer key only says "the answer is B". The master says "it's B, though I can see why you'd think C, and it's definitely not A". That commentary on the wrong answers is worth more than the answer, and it lets an apprentice with a much smaller head get nearly as good as the master. The temperature is how talkative the master is: turn it up and they share more of their second and third guesses.

## Practice questions

1. What is a pretext task, and what is a shortcut? Give the shortcut SimCLR found for random cropping and how it was closed.
2. Derive the InfoNCE loss as a classification problem. What score function minimizes it?
3. State the mutual-information bound that InfoNCE provides. Why can the estimate never exceed $\log N$ for a batch of $N$, and what does that imply about batch size?
4. Write the gradient of the per-anchor InfoNCE loss with respect to the similarity to one negative. Use it to explain what lowering the temperature does, and one way that can hurt.
5. Why does SimCLR apply the loss after a projection head but keep the representation before it?
6. Define alignment and uniformity. What does a representation look like if it has only one of them?
7. Why does minimizing only the distance between two views' embeddings collapse? Name three different mechanisms that methods use to avoid it without negatives.
8. In DINO, what failure does centering prevent, what failure does sharpening prevent, and why are both needed?
9. Why does MAE mask 75% of patches when masked language models mask about 15% of tokens? Why does the encoder skip the masked patches entirely?
10. An MAE encoder scores below a contrastive encoder under linear probing and above it under fine-tuning. What does that say about each set of features?
11. Explain how fine-tuning with a randomly initialized head can make out-of-distribution accuracy worse than a linear probe, and why probing first helps.
12. In knowledge distillation, why is the soft-target loss multiplied by $T^2$? Derive the scaling of the gradient at high temperature.

::: details Answers
1. A pretext task is a prediction problem whose labels are made from the data itself, used only to force the encoder to learn useful features. A shortcut is a cheap cue that solves the pretext task without understanding the content. Two random crops of one image share almost the same color histogram, so the network can match them by color statistics alone. SimCLR closed this by applying strong color distortion independently to each view.
2. Present an anchor $x$ with $K+1$ candidates, one drawn from $p(y \mid x)$ and $K$ from $p(y)$, and ask which is the positive. By Bayes' rule the posterior for candidate $i$ is $r(x, y_i) / \sum_l r(x, y_l)$ with $r = p(y \mid x)/p(y)$. Replace $\log r$ with a learned score $s$ and apply cross-entropy: $\mathcal{L} = -\mathbb{E} \log \big( e^{s(x, y^+)} / \sum_l e^{s(x, y_l)} \big)$. It is minimized when $s(x, y) = \log r(x, y)$ plus any function of $x$ alone.
3. $I(X; Y) \ge \log N - \mathcal{L}$, where $N$ is the number of candidates (one positive plus $N - 1$ negatives). The loss is a cross-entropy and so is never negative, which makes the right-hand side at most $\log N$. If the views share more than $\log N$ nats the task saturates: the loss approaches zero without the representation having to capture everything. A larger batch raises the ceiling and makes the task harder, which is one reason contrastive methods favor large batches or queues.
4. $\partial \mathcal{L}_i / \partial s_{ij} = p_{ij}/\tau$ for a negative $j$, where $p_{ij} \propto e^{s_{ij}/\tau}$ is the softmax probability. Negatives with higher similarity get exponentially more of the push. Lowering $\tau$ sharpens the softmax, so nearly all repulsion goes to the few hardest negatives. That speeds learning on confusable cases, but the nearest negatives are often false negatives (same class as the anchor), and pushing them away breaks up semantically meaningful clusters.
5. The loss forces its input to be invariant to the augmentations, which means discarding information such as color and position. Some of that is useful downstream. With a head, the discarding happens in the head's output $z$, and the layer below, $h$, can keep the information. Empirically $h$ gives much better linear-probe accuracy than $z$, and the applied augmentation can be predicted from $h$ far better than from $z$.
6. Alignment: embeddings of a positive pair are close (small $\mathbb{E}\lVert z - z^+\rVert^2$). Uniformity: embeddings of all inputs are spread evenly over the unit sphere. Alignment alone is satisfied by mapping everything to one point (collapse). Uniformity alone is satisfied by a random scatter with no relation between similar inputs.
7. A constant encoder gives zero distance for every pair, so it is a global minimum, and gradient descent shrinks the outputs towards it. Ways to avoid it without negatives: (a) an asymmetric student-teacher setup with a stop-gradient, plus a predictor (BYOL, SimSiam) so the dynamics do not descend to the collapsed point; (b) centering and sharpening of the teacher's output distribution (DINO); (c) explicit loss terms that keep each dimension's variance up and decorrelate dimensions (VICReg, Barlow Twins). Reconstruction targets (MAE) are a fourth.
8. Centering subtracts a running mean of the teacher's logits, which removes any dimension that is large for every input, preventing collapse onto one dimension. Alone it drifts towards uniform outputs. Sharpening uses a low teacher temperature so targets are peaked, preventing the uniform collapse. Alone it encourages one dimension to dominate. Each counteracts the failure the other encourages.
9. Words are dense, discrete, human-chosen symbols, so predicting even a few requires understanding, and hiding most of a sentence leaves it undetermined. Image patches are highly redundant with their neighbors, so a few hidden patches can be filled by interpolation, a shortcut. Masking most patches removes the neighbors and forces reasoning about objects and layout. Skipping masked patches in the encoder cuts its token count to a quarter, which cuts attention cost roughly sixteenfold, and avoids training the encoder on placeholder tokens it never sees downstream.
10. The contrastive features already arrange classes so that hyperplanes separate them, since the objective directly groups views of the same image. The MAE features contain at least as much useful information, possibly more, but not in linearly readable form, and its last layers are specialized for pixel reconstruction. Fine-tuning rewrites those layers and exposes it. The two evaluations measure accessibility and quality-as-initialization respectively.
11. A random head produces large errors at the start. Backpropagating them changes the encoder's features, but only along directions present in the fine-tuning data. Features for inputs outside that distribution are unchanged, so the final head, fitted to the shifted features, is mismatched there. Training the head first with the encoder frozen means fine-tuning begins with small errors, so the features move little and stay consistent across in- and out-of-distribution inputs.
12. With $q = \operatorname{softmax}(z/T)$ and $p = \operatorname{softmax}(v/T)$, $\partial C / \partial z_i = (q_i - p_i)/T$. At large $T$ with zero-mean logits, $q_i \approx (1 + z_i/T)/N$ and likewise for $p_i$, so $q_i - p_i \approx (z_i - v_i)/(NT)$ and the gradient is about $(z_i - v_i)/(N T^2)$. It shrinks as $1/T^2$, while the hard-label term's gradient does not depend on $T$. Multiplying the soft loss by $T^2$ keeps the two terms in the same proportion as $T$ is changed.
:::

## Further reading

Papers (all free on arXiv):

- van den Oord, Li and Vinyals, [Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748) (2018): the InfoNCE loss and its mutual-information bound.
- Poole, Ozair, van den Oord, Alemi and Tucker, [On Variational Bounds of Mutual Information](https://arxiv.org/abs/1905.06922) (2019), and Tschannen et al., [On Mutual Information Maximization for Representation Learning](https://arxiv.org/abs/1907.13625) (2019): what the bound does and does not explain.
- Chen, Kornblith, Norouzi and Hinton, [A Simple Framework for Contrastive Learning of Visual Representations](https://arxiv.org/abs/2002.05709) (2020): SimCLR. Also in the [ICML proceedings](https://proceedings.mlr.press/v119/chen20j).
- He, Fan, Wu, Xie and Girshick, [Momentum Contrast for Unsupervised Visual Representation Learning](https://arxiv.org/abs/1911.05722) (2019): MoCo.
- Wang and Isola, [Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere](https://arxiv.org/abs/2005.10242) (2020), and Wang and Liu, [Understanding the Behaviour of Contrastive Loss](https://arxiv.org/abs/2012.09740) (2020), on temperature and hard negatives.
- Grill et al., [Bootstrap Your Own Latent](https://arxiv.org/abs/2006.07733) (2020): BYOL. Chen and He, [Exploring Simple Siamese Representation Learning](https://arxiv.org/abs/2011.10566) (2020): SimSiam. Tian, Chen and Ganguli, [Understanding Self-Supervised Learning Dynamics without Contrastive Pairs](https://arxiv.org/abs/2102.06810) (2021).
- Caron et al., [Emerging Properties in Self-Supervised Vision Transformers](https://arxiv.org/abs/2104.14294) (2021): DINO. Oquab et al., [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193) (2023).
- Zbontar, Jing, Misra, LeCun and Deny, [Barlow Twins](https://arxiv.org/abs/2103.03230) (2021), and Bardes, Ponce and LeCun, [VICReg](https://arxiv.org/abs/2105.04906) (2021). Jing, Vincent, LeCun and Tian, [Understanding Dimensional Collapse in Contrastive Self-supervised Learning](https://arxiv.org/abs/2110.09348) (2021).
- He, Chen, Xie, Li, Dollár and Girshick, [Masked Autoencoders Are Scalable Vision Learners](https://arxiv.org/abs/2111.06377) (2021): MAE. Bao, Dong, Piao and Wei, [BEiT](https://arxiv.org/abs/2106.08254) (2021). Zhou et al., [iBOT](https://arxiv.org/abs/2111.07832) (2021).
- Kumar, Raghunathan, Jones, Ma and Liang, [Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution](https://arxiv.org/abs/2202.10054) (2022): linear probe then fine-tune.
- Hinton, Vinyals and Dean, [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) (2015): temperature, soft targets and the $T^2$ factor.
- Romero et al., [FitNets: Hints for Thin Deep Nets](https://arxiv.org/abs/1412.6550) (2014). Zagoruyko and Komodakis, [Paying More Attention to Attention](https://arxiv.org/abs/1612.03928) (2016). Furlanello et al., [Born Again Neural Networks](https://arxiv.org/abs/1805.04770) (2018). Sanh, Debut, Chaumond and Wolf, [DistilBERT](https://arxiv.org/abs/1910.01108) (2019).

Surveys and tutorials:

- Balestriero et al., [A Cookbook of Self-Supervised Learning](https://arxiv.org/abs/2304.12210) (2023): a practical guide to the method families and their training details.
- Lilian Weng, [Self-Supervised Representation Learning](https://lilianweng.github.io/posts/2019-11-10-self-supervised) (2019): a broad survey of pretext tasks across images, video and control.
