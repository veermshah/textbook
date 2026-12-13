---
title: "CNNs, detection and segmentation"
description: "How convolutional networks see: filters, CNN building blocks, ResNet, object detection with IoU, NMS and mAP, and segmentation with U-Net."
---

# CNNs, detection and segmentation

A **convolutional neural network (CNN)** recognizes images by sliding small learned filters across them, so the same pattern detector works anywhere in the picture. This chapter builds CNNs up from convolution and then uses them for classification, object detection and segmentation.

## Where this fits

Computer vision asks a program to say **what is in an image**. Since 2012 the answer has been to stop designing visual features by hand and let a deep network learn them from labeled examples. This chapter follows the recognition half of a graduate computer vision course (CS 6384 Computer Vision at UT Dallas). It covers the three core tasks, in order of how detailed the output is:

| Task | Output |
|---|---|
| Classification | One label for the whole image |
| Detection | A box and a label for every object |
| Segmentation | A label for every pixel |

The [next chapter](./vision-transformers-and-clip) covers the two ideas that define current practice: vision transformers, and CLIP, which connects images to language.

It assumes you know how a network is trained with [backpropagation](../deep-learning/backpropagation) and gradient descent. The layer types are introduced in [CNNs, RNNs and attention](../deep-learning/architectures), and the transformer in [Transformers in detail](../llms/transformers); this chapter explains why they suit images and how they are put to work. Classical geometric vision (camera models, stereo) is summarized on the [CS 6384 course page](../coursework/cs-6384-computer-vision).

## Images and filters

To a program, a grayscale image is a 2D grid of numbers, one brightness value per **pixel**. A color image has three numbers per pixel (red, green, blue), so it is an array of shape height by width by 3. Arrays are indexed `image[row, column]`, with the origin at the top left.

Nearly all of vision is built from one operation. Take a small grid of weights, called a **kernel** or **filter**, slide it over the image, and at each position compute the weighted sum of the pixels underneath:

$$
G[i, j] = \sum_{u} \sum_{v} K[u, v] \; I[i + u, j + v]
$$

<figure>
<svg viewBox="0 0 360 190" width="360" role="img" aria-label="A 5 by 5 input grid with its top-left 3 by 3 window shaded, a 3 by 3 kernel, and a 3 by 3 output grid whose top-left cell is shaded. The shaded window times the kernel, summed, gives the shaded output cell.">
  <defs><marker id="conv-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="currentColor" fill-opacity="0.25">
    <rect x="10" y="20" width="72" height="72"/>
    <rect x="262" y="44" width="24" height="24"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1">
    <path d="M10 20 h120 M10 44 h120 M10 68 h120 M10 92 h120 M10 116 h120 M10 140 h120 M10 20 v120 M34 20 v120 M58 20 v120 M82 20 v120 M106 20 v120 M130 20 v120"/>
    <path d="M160 50 h60 M160 70 h60 M160 90 h60 M160 110 h60 M160 50 v60 M180 50 v60 M200 50 v60 M220 50 v60"/>
    <path d="M262 44 h72 M262 68 h72 M262 92 h72 M262 116 h72 M262 44 v72 M286 44 v72 M310 44 v72 M334 44 v72"/>
    <rect x="10" y="20" width="72" height="72" stroke-width="2.5"/>
    <path d="M226 80 L252 80" stroke-width="1.5" marker-end="url(#conv-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="145" y="84">×</text>
    <text x="70" y="162">input 5 × 5</text>
    <text x="190" y="132">kernel 3 × 3</text>
    <text x="298" y="138">output 3 × 3</text>
    <text x="180" y="182">slide the window one step at a time</text>
  </g>
</svg>
<figcaption>One step of the sliding window. The shaded 3 by 3 patch is multiplied entry by entry with the kernel and summed, giving the shaded output value. Sliding the window to every position where it fits gives a 3 by 3 output from a 5 by 5 input.</figcaption>
</figure>

What the output means depends on the weights. If they are all equal, each output pixel is the average of its neighborhood, which blurs the image. If the left column is negative and the right column positive, the output is large wherever brightness jumps from left to right, which detects vertical edges:

```python
import numpy as np


def correlate2d(image, kernel):
    """Slide the kernel over the image; keep only positions where it fits entirely."""
    kh, kw = kernel.shape
    out = np.zeros((image.shape[0] - kh + 1, image.shape[1] - kw + 1))
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = np.sum(image[i:i + kh, j:j + kw] * kernel)
    return out


def test_filters():
    image = np.zeros((5, 6))
    image[:, 3:] = 100.0                                   # dark on the left, bright on the right
    blur = correlate2d(image, np.ones((3, 3)) / 9)
    assert np.isclose(blur[0, 1], 100 / 3)                 # one of three columns under the window is bright
    edge_kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)
    edges = correlate2d(image, edge_kernel)
    assert edges[1, 1] == 400 and edges[1, 0] == 0         # fires at the step, silent on flat regions
```

A note on names. Strictly, the formula above is **cross-correlation**. Mathematical **convolution** flips the kernel first ($K[-u, -v]$). Deep learning libraries compute cross-correlation and call it convolution anyway; since the kernel is learned, the flip makes no difference to what a network can represent. It matters only when you apply a hand-designed, asymmetric kernel such as an edge detector and expect a textbook result.

For decades, people designed such kernels by hand (the edge kernel above is the classic Sobel filter) and stacked them into feature detectors. The idea behind a convolutional network is to keep the operation and **learn the weights**.

## Classification with convolutional networks

### Why not a plain network

A fully connected layer on a 224 by 224 color image would need about 150,000 weights *per neuron*, and it would have to learn separately what a cat looks like at every position. Two facts about images make that wasteful:

- **Locality.** Useful patterns such as edges and textures are small.
- **Translation.** A pattern means the same thing wherever it appears.

A **convolutional layer** builds both in. It slides a small learned kernel across the image, exactly as in the previous section, so the same few weights are reused at every position. A Sobel kernel is one that a person designed; a CNN learns thousands of kernels by gradient descent, and the early ones end up looking like edge and color detectors.

### Building blocks

- **Convolution.** A layer has many kernels. Each produces one output channel (a **feature map**). A kernel spans all input channels, so a 3 by 3 kernel on a 64-channel input has $3 \times 3 \times 64$ weights plus a bias.
- **Stride** $S$: how far the kernel moves each step. Stride 2 halves the width and height.
- **Padding** $P$: zeros added around the border so the output does not shrink.
- **Nonlinearity.** ReLU, $\max(0, x)$, after each convolution.
- **Pooling.** Max pooling takes the maximum over each small block, shrinking the map and adding tolerance to small shifts.

For input width $W$, kernel size $K$, padding $P$ and stride $S$, the output width is:

$$
W_{\text{out}} = \left\lfloor \frac{W - K + 2P}{S} \right\rfloor + 1
$$

and a layer with $C_{\text{in}}$ input channels and $C_{\text{out}}$ kernels has $C_{\text{out}} (K^2 C_{\text{in}} + 1)$ parameters, no matter how large the image is.

```python
def conv_output_size(width, kernel, padding=0, stride=1):
    return (width - kernel + 2 * padding) // stride + 1


def conv_param_count(in_channels, out_channels, kernel):
    return out_channels * (kernel * kernel * in_channels + 1)      # +1 for each bias


def test_conv_arithmetic():
    assert conv_output_size(224, kernel=3, padding=1, stride=1) == 224    # "same" convolution
    assert conv_output_size(224, kernel=7, padding=3, stride=2) == 112    # halves the resolution
    assert conv_output_size(32, kernel=5) == 28
    assert conv_param_count(3, 64, 3) == 1792
```

### The shape of a CNN

Stacking layers produces a hierarchy. As you go deeper:

- **Spatial size shrinks** (through stride or pooling) while the **number of channels grows**.
- Each unit's **receptive field**, the patch of the input image that can affect it, grows. Two stacked 3 by 3 convolutions see a 5 by 5 patch; three see 7 by 7.
- Features go from edges, to textures and parts, to whole objects.

At the end, the feature map is averaged over space (global average pooling) and a linear layer with a softmax produces class probabilities. Training minimizes cross-entropy.

### Architectures worth knowing

- **LeNet** (1998): the original pattern of convolution, pooling and fully connected layers, for digit recognition.
- **AlexNet** (2012): a much larger CNN trained on GPUs with ReLU and dropout. Its win on ImageNet started the deep learning era in vision.
- **VGG** (2014): showed that depth matters, using only stacked 3 by 3 convolutions.
- **ResNet** (2015): made very deep networks trainable. This one deserves a closer look.

**The residual idea.** Simply stacking more layers made networks *worse*, even on the training set, which means the problem was optimization, not overfitting. ResNet's fix is to have each block compute a correction to its input instead of a whole new representation:

$$
\mathbf{y} = \mathbf{x} + F(\mathbf{x})
$$

The addition is a **skip connection**. If the best thing a block can do is nothing, it only has to drive $F$ to zero, which is easy. And during backpropagation the gradient flows straight through the addition to earlier layers, so it does not vanish with depth. Networks went from about 20 layers to more than 100, and skip connections are now in nearly every deep architecture, including transformers.

The main alternative to the CNN, the vision transformer, is the subject of the [next chapter](./vision-transformers-and-clip).

### Training in practice

- **Data augmentation.** Random crops, flips, color changes and similar edits make new training examples that keep the label. It is the cheapest strong regularizer in vision.
- **Transfer learning.** Start from a network pretrained on a large dataset, replace the last layer, and fine-tune. With a few thousand images this beats training from scratch by a wide margin, because early and middle layers (edges, textures, parts) transfer across tasks.
- **Normalization.** Batch normalization in CNNs and layer normalization in transformers keep activations in a trainable range. See [Optimizers, initialization, normalization and regularization](../deep-learning/training-techniques).

## Object detection

Detection outputs a variable number of **bounding boxes**, each with a class label and a confidence score. Three small tools show up in every detector.

### Intersection over union

**IoU** measures how well two boxes agree: the area of their overlap divided by the area of their union. It is 1 for identical boxes and 0 for disjoint ones.

```python
def iou(box_a, box_b):
    """Boxes are (x1, y1, x2, y2) with x1 < x2 and y1 < y2."""
    x1, y1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    x2, y2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return intersection / (area_a + area_b - intersection)


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == 50 / 150       # half overlap is only 1/3 IoU
```

A prediction usually counts as correct if its IoU with a ground-truth box of the same class is at least 0.5. Note how strict IoU is: two equal boxes shifted by half their width score only one third.

### Non-maximum suppression

Detectors fire many overlapping boxes on the same object. **Non-maximum suppression (NMS)** keeps the best and removes its near-duplicates:

1. Sort boxes by confidence.
2. Take the highest-scoring box and keep it.
3. Delete every remaining box whose IoU with it exceeds a threshold (often 0.5).
4. Repeat with what is left.

```python
def non_max_suppression(boxes, scores, iou_threshold=0.5):
    order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    keep = []
    while order:
        best = order.pop(0)
        keep.append(best)
        order = [i for i in order if iou(boxes[best], boxes[i]) <= iou_threshold]
    return keep


def test_nms():
    boxes = [(0, 0, 10, 10), (1, 1, 11, 11), (50, 50, 60, 60), (0, 0, 9, 10)]
    scores = [0.9, 0.8, 0.7, 0.6]
    assert non_max_suppression(boxes, scores) == [0, 2]         # boxes 1 and 3 duplicate box 0
```

This is $O(n^2)$ in the number of boxes in the worst case. NMS is run per class, and its weakness is crowded scenes, where two real objects overlap heavily and one gets suppressed.

### Two families of detectors

**Two-stage detectors** first propose regions that might contain an object and then classify each one.

- **R-CNN** ran a CNN separately on about 2,000 proposed crops per image: accurate and very slow.
- **Fast R-CNN** ran the CNN once on the whole image and cropped the *feature map* for each proposal.
- **Faster R-CNN** replaced the external proposal method with a small network, the **region proposal network**, that shares the same features. This is the classic accurate detector.

**One-stage detectors** skip proposals and predict boxes and classes directly at every location of the feature map in a single pass. **YOLO** and **SSD** are the well-known examples. They are faster and are the usual choice for real-time use.

Both families traditionally rely on **anchors**: a fixed set of reference boxes of several sizes and aspect ratios at each location. The network predicts, for each anchor, whether it contains an object and how to nudge the anchor to fit. Predicting small offsets from a reasonable starting box is easier than predicting coordinates from nothing. The loss combines a classification term and a box regression term.

**DETR** recasts detection with a [transformer](./vision-transformers-and-clip): a fixed set of learned queries each output one box or "no object", and training matches predictions to ground truth one to one. No anchors and no NMS are needed.

The next three subsections open up the pieces that paragraph and the previous one compress: how anchors turn detection into classification plus regression, how a feature pyramid handles objects of very different sizes, and how DETR removes anchors altogether.

### Anchors and box regression

A detector's output layer is a grid: one prediction vector per cell of a feature map. A network with **stride** 16 turns an 800 by 608 image into a 50 by 38 grid, and each cell "looks at" a region centered on one point of the image. But a cell cannot know in advance whether the object there is a tall person or a wide bus, so each cell is given several reference boxes, its **anchors**, all centered on the cell and differing in **scale** (side length, such as 128, 256 and 512 pixels) and **aspect ratio** (such as 1:2, 1:1 and 2:1). Three scales times three ratios gives 9 anchors per cell, so that 50 by 38 grid carries $50 \times 38 \times 9 = 17{,}100$ anchors. For every one of them the network outputs class scores and four numbers that adjust the box.

**Assigning targets.** Training needs a label for each anchor, and the labels come from IoU with the ground-truth boxes. In Faster R-CNN's proposal network, an anchor is **positive** if its IoU with some ground-truth box is at least 0.7, **negative** (background) if its best IoU is below 0.3, and ignored in between, because a half-overlapping anchor is neither a clean example of an object nor of background. So that no object goes unmatched, the anchor with the highest IoU for each ground-truth box is also made positive, whatever its value.

**Regression offsets.** A positive anchor does not predict its object's coordinates directly. Writing boxes as center and size, with anchor $(x_a, y_a, w_a, h_a)$ and ground truth $(x, y, w, h)$, the regression targets are

$$
t_x = \frac{x - x_a}{w_a}, \qquad t_y = \frac{y - y_a}{h_a}, \qquad t_w = \log \frac{w}{w_a}, \qquad t_h = \log \frac{h}{h_a}
$$

The center shift is divided by the anchor's size, so "move right by a quarter of your width" is the same target for a 30-pixel anchor and a 300-pixel one. Sizes use a log of a ratio for two reasons. Size errors are multiplicative (being 20 pixels too wide is a disaster for a 30-pixel box and nothing for a 400-pixel box), and the log turns "twice as wide" and "half as wide" into $+0.69$ and $-0.69$, symmetric around zero. And decoding with $w = w_a e^{t_w}$ can never produce a negative width, whatever the network outputs. The regression loss (usually smooth L1) is applied to positive anchors only.

```python
def generate_anchors(feat_h, feat_w, stride, scales=(32, 64, 128), ratios=(0.5, 1.0, 2.0)):
    """Every anchor of one feature map as an (x1, y1, x2, y2) row, in image pixels."""
    shapes = np.array([(s / np.sqrt(r), s * np.sqrt(r))            # (width, height); area stays s * s
                       for s in scales for r in ratios])           # r is height / width
    ys, xs = np.meshgrid((np.arange(feat_h) + 0.5) * stride,
                         (np.arange(feat_w) + 0.5) * stride, indexing="ij")
    centers = np.repeat(np.stack([xs.ravel(), ys.ravel()], axis=1), len(shapes), axis=0)
    sizes = np.tile(shapes, (feat_h * feat_w, 1))
    return np.concatenate([centers - sizes / 2, centers + sizes / 2], axis=1)


def to_center_size(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1


def encode_box(box, anchor):
    """Ground-truth box -> the (tx, ty, tw, th) targets relative to one anchor."""
    x, y, w, h = to_center_size(box)
    xa, ya, wa, ha = to_center_size(anchor)
    return np.array([(x - xa) / wa, (y - ya) / ha, np.log(w / wa), np.log(h / ha)])


def decode_box(offsets, anchor):
    """Predicted offsets -> an (x1, y1, x2, y2) box. The exact inverse of encode_box."""
    tx, ty, tw, th = offsets
    xa, ya, wa, ha = to_center_size(anchor)
    x, y, w, h = xa + tx * wa, ya + ty * ha, wa * np.exp(tw), ha * np.exp(th)
    return np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])


def assign_anchors(anchors, gt_boxes, positive=0.7, negative=0.3):
    """Label each anchor 1 (object), 0 (background) or -1 (ignored), by IoU."""
    overlaps = np.array([[iou(a, g) for g in gt_boxes] for a in anchors])
    best = overlaps.max(axis=1)
    labels = np.full(len(anchors), -1)
    labels[best < negative] = 0
    labels[best >= positive] = 1
    labels[overlaps.argmax(axis=0)] = 1                            # each object keeps its best anchor
    return labels, overlaps.argmax(axis=1)


def test_anchors():
    anchors = generate_anchors(8, 8, stride=16)                    # a 128 x 128 image
    assert anchors.shape == (8 * 8 * 9, 4)
    widths, heights = anchors[:, 2] - anchors[:, 0], anchors[:, 3] - anchors[:, 1]
    assert np.allclose(np.unique(np.round(widths * heights)), [32 ** 2, 64 ** 2, 128 ** 2])

    gt = (30.0, 44.0, 100.0, 96.0)                                 # one 70 x 52 object
    labels, _ = assign_anchors(anchors, [gt])
    assert (labels == 1).sum() == 1 and (labels == 0).sum() == 544  # 1 positive, 544 negatives, 31 ignored

    anchor = anchors[labels == 1][0]
    targets = encode_box(gt, anchor)
    assert np.all(np.abs(targets) < 0.5)                           # small numbers: the anchor was a good start
    assert np.allclose(decode_box(targets, anchor), gt)            # round trip
    assert np.allclose(encode_box(anchor, anchor), 0)              # a perfect anchor needs no correction
    thin = decode_box(np.array([0, 0, -5.0, 0]), anchor)           # a wild output still decodes to a valid box
    assert 0 < thin[2] - thin[0] < 1
```

Generating $A$ anchors on an $H \times W$ map takes $O(HWA)$ time and space; the assignment above is $O(HWA \cdot G)$ for $G$ ground-truth boxes.

**The imbalance anchors create.** The test shows the catch: one positive anchor against 544 negatives. On a real image a dense detector scores on the order of a hundred thousand anchors, of which a few dozen touch an object. Each easy background anchor contributes a tiny loss, but there are so many that their sum swamps the signal from the objects. Two-stage detectors dodge this because the proposal stage discards most background before the classifier sees it. For one-stage detectors the fix that stuck is **focal loss**, which scales cross-entropy by how wrong the prediction is:

$$
\operatorname{FL}(p_t) = -(1 - p_t)^{\gamma} \log p_t
$$

where $p_t$ is the probability the model gives the correct answer for that anchor (object or background). With $\gamma = 0$ this is cross-entropy. With the usual $\gamma = 2$, a background anchor already classified at $p_t = 0.99$ has its loss multiplied by $0.01^2 = 10^{-4}$, while a hard one at $p_t = 0.1$ keeps 81% of its loss.

```python
def focal_loss(p_correct, gamma=2.0):
    return -((1 - p_correct) ** gamma) * np.log(p_correct)


def test_focal_loss():
    cross_entropy = lambda p: -np.log(p)
    assert np.isclose(focal_loss(0.9, gamma=0.0), cross_entropy(0.9))
    assert np.isclose(focal_loss(0.99) / cross_entropy(0.99), 1e-4)       # easy example: nearly silenced
    assert np.isclose(focal_loss(0.1) / cross_entropy(0.1), 0.81)         # hard example: nearly untouched
    easy, hard = 10_000 * cross_entropy(0.99), 10 * cross_entropy(0.3)
    assert easy > 8 * hard                                                # plain CE: easy negatives dominate
    assert 10_000 * focal_loss(0.99) < 10 * focal_loss(0.3) / 500         # focal: the hard ones dominate
```

**Anchor-free detectors.** Anchors bring hyperparameters (which scales, which ratios, which IoU thresholds) that have to be retuned when object shapes change. Anchor-free detectors drop them. One style treats every feature-map location inside an object as a positive and has it regress four distances, to the left, top, right and bottom edges of the box (FCOS). Another predicts a heatmap that peaks at each object's center, plus a width and height at that point, and reads detections off the peaks (CenterNet). Both still predict densely, so the imbalance and focal loss remain; what goes away is the box-shape prior.

### Feature pyramid networks

A single feature map forces a bad trade. A deep, stride-32 map has seen enough context to know *what* things are, but a 20-pixel pedestrian occupies less than one of its cells, so there is nothing left to localize. A shallow, stride-4 map still resolves that pedestrian, but its features are a few layers of edges and textures, too weak to tell a pedestrian from a lamp post.

A **feature pyramid network (FPN)** builds the pyramid inside one forward pass. The backbone's normal **bottom-up** pathway already produces maps at strides 4, 8, 16 and 32, called $C_2$ to $C_5$. FPN adds a **top-down** pathway: start from the deepest map, repeatedly upsample it by 2, and at each step add the backbone map of the same resolution, passed through a 1 by 1 convolution (the **lateral connection**) so the channel counts agree. A 3 by 3 convolution then smooths each sum. The results, $P_2$ to $P_5$, all have the same number of channels (256 in the paper), and every level now mixes strong semantics from above with precise positions from the side. It is the same move as U-Net's skips, later in this chapter, used to predict at *every* scale.

<figure>
<svg viewBox="0 0 360 215" width="360" role="img" aria-label="Feature pyramid network. On the left, backbone maps C3, C4 and C5 are stacked from wide at the bottom to narrow at the top, with arrows going up. On the right, pyramid maps P5, P4 and P3 are built from the top down, each upsampled by two and added to the backbone map from the same row through a one by one convolution.">
  <defs><marker id="fpn-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="55" y="30" width="50" height="28"/><rect x="40" y="90" width="80" height="28"/><rect x="25" y="150" width="110" height="28"/>
    <rect x="235" y="30" width="50" height="28"/><rect x="220" y="90" width="80" height="28"/><rect x="205" y="150" width="110" height="28"/>
    <path d="M80 150 L80 121 M80 90 L80 61 M260 58 L260 87 M260 118 L260 147" marker-end="url(#fpn-arr)"/>
    <path d="M105 44 L232 44 M120 104 L217 104 M135 164 L202 164" stroke-dasharray="5 4" marker-end="url(#fpn-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="80" y="49">C5</text><text x="80" y="109">C4</text><text x="80" y="169">C3</text>
    <text x="260" y="49">P5</text><text x="260" y="109">P4</text><text x="260" y="169">P3</text>
    <text x="170" y="36">1 × 1 conv</text>
    <text x="170" y="62">stride 32</text><text x="170" y="122">stride 16</text><text x="170" y="182">stride 8</text>
    <text x="268" y="78" text-anchor="start">2× up, add</text><text x="268" y="138" text-anchor="start">2× up, add</text>
    <text x="80" y="205">backbone, bottom-up</text><text x="260" y="205">pyramid, top-down</text>
    <text x="310" y="49" font-size="12">large</text><text x="338" y="169" font-size="12">small</text>
  </g>
</svg>
<figcaption>Three levels of a feature pyramid. The backbone (left) computes coarser and more semantic maps going up. The pyramid (right) carries that meaning back down, adding each backbone map through a lateral 1 by 1 convolution (dashed). Large objects are predicted from the coarse top level, small ones from the fine bottom level.</figcaption>
</figure>

With a pyramid, each level handles one range of sizes. An anchor-based head puts one anchor scale on each level (small anchors on the fine map, large on the coarse one). A two-stage detector sends each proposal of width $w$ and height $h$ to level

$$
k = \left\lfloor 4 + \log_2 \frac{\sqrt{wh}}{224} \right\rfloor
$$

clamped to the levels that exist: a 224-pixel object uses $P_4$, and each halving of size moves one level finer. The effect is that every object, whatever its size, is seen by the head at roughly the same size *in feature-map cells*.

```python
def fpn_level(width, height, lowest=2, highest=5):
    k = int(np.floor(4 + np.log2(np.sqrt(width * height) / 224)))
    return min(max(k, lowest), highest)


def fpn_top_down(backbone_maps):
    """backbone_maps: fine to coarse, same channel count (lateral 1x1 convs already applied)."""
    pyramid = [backbone_maps[-1]]
    for lateral in reversed(backbone_maps[:-1]):
        upsampled = pyramid[0].repeat(2, axis=0).repeat(2, axis=1)         # nearest-neighbor, 2x
        pyramid.insert(0, lateral + upsampled)
    return pyramid


def test_fpn():
    assert [fpn_level(s, s) for s in (32, 112, 224, 448, 900)] == [2, 3, 4, 5, 5]
    for size in (60, 120, 240, 480):                                        # object size in cells of its level
        cells = size / 2 ** fpn_level(size, size)
        assert 14 <= cells < 28                                             # about the same at every scale
    c3, c4, c5 = np.zeros((8, 8, 4)), np.zeros((4, 4, 4)), np.ones((2, 2, 4))
    p3, p4, p5 = fpn_top_down([c3, c4, c5])
    assert p3.shape == c3.shape and np.all(p3 == 1)                        # the coarse signal reached the fine map
```

### DETR and set prediction

Anchors, IoU thresholds and NMS all manage one awkward fact: a dense detector makes many predictions per object. **DETR** treats detection as predicting a **set** instead. A CNN backbone and a transformer encoder turn the image into a sequence of feature tokens. A transformer decoder then takes a fixed number $N$ of learned vectors called **object queries** (100 in the paper, far more than the objects in a typical image) and, by attending to the image tokens and to each other, turns each query into one output: a class distribution that includes a "no object" class, and a box. Unlike anchors, queries are not tied to positions or shapes; they are free parameters that learn, loosely, to specialize in regions and sizes.

With no anchors there is no IoU rule to say which query is responsible for which object, so training has to decide. DETR finds the one-to-one assignment between queries and ground-truth objects with the lowest total cost, where the cost of pairing ground-truth object $i$ (class $c_i$, box $b_i$) with query $j$ is

$$
C_{ij} = -\hat{p}_j(c_i) + \lambda_{1} \lVert b_i - \hat{b}_j \rVert_1 + \lambda_{\text{iou}} \, L_{\text{giou}}(b_i, \hat{b}_j)
$$

It is low when the query is confident in the right class and its box is close, both in coordinates (L1) and in overlap (a generalized IoU term, which unlike L1 does not depend on the box's scale). Finding the best assignment is **minimum-cost bipartite matching**, solved exactly by the Hungarian algorithm in $O(N^3)$ time (see [Advanced graph algorithms](../dsa/advanced-graphs)). Once matched, the loss is ordinary: each matched query gets cross-entropy toward its object's class plus the box losses, and every unmatched query gets cross-entropy toward "no object", down-weighted by a factor of 10 because most queries are unmatched.

The one-to-one matching is what removes NMS. If two queries predict the same object, only one of them can be matched to it; the other is trained toward "no object". Because queries attend to each other, each can see what the others have claimed.

The example below has two ground-truth objects and three queries. Query 0 sits between the two objects. Greedily taking the cheapest remaining pair gives query 0 to object A and leaves B with a distant query. The optimal matching, found here by trying every assignment, gives up a little on A to do much better on B.

```python
from itertools import permutations


def detr_match_cost(gt_classes, gt_boxes, pred_probs, pred_boxes, box_weight=5.0):
    """cost[i, j] for ground truth i and query j: -p(class) + weighted L1 box distance."""
    class_cost = -pred_probs[:, gt_classes].T
    box_cost = np.abs(gt_boxes[:, None, :] - pred_boxes[None, :, :]).sum(axis=2)
    return class_cost + box_weight * box_cost


def brute_force_matching(cost):
    """Try every one-to-one assignment of ground truths (rows) to queries (columns)."""
    num_gt, num_queries = cost.shape
    best = min(permutations(range(num_queries), num_gt),
               key=lambda queries: sum(cost[i, q] for i, q in enumerate(queries)))
    return best, sum(cost[i, q] for i, q in enumerate(best))


def greedy_matching(cost):
    cost, assignment = cost.astype(float).copy(), {}
    for _ in range(cost.shape[0]):
        i, j = np.unravel_index(np.argmin(cost), cost.shape)
        assignment[int(i)] = int(j)
        cost[i, :], cost[:, j] = np.inf, np.inf
    return tuple(assignment[i] for i in range(len(assignment)))


def test_set_matching():
    # Boxes are (center x, center y, width, height) as fractions of the image; one object class plus "no object".
    gt_classes = np.array([0, 0])
    gt_boxes = np.array([[0.30, 0.5, 0.2, 0.2],                    # object A
                         [0.50, 0.5, 0.2, 0.2]])                   # object B
    pred_boxes = np.array([[0.38, 0.5, 0.2, 0.2],                  # query 0: between A and B
                           [0.20, 0.5, 0.2, 0.2],                  # query 1: left of A
                           [0.90, 0.9, 0.1, 0.1]])                 # query 2: nowhere near either
    pred_probs = np.array([[0.9, 0.1], [0.9, 0.1], [0.2, 0.8]])    # columns: object, no object
    cost = detr_match_cost(gt_classes, gt_boxes, pred_probs, pred_boxes)
    assert np.allclose(cost[:, :2], [[-0.5, -0.4], [-0.3, 0.6]])

    best, best_cost = brute_force_matching(cost)
    assert best == (1, 0) and np.isclose(best_cost, -0.7)          # A <- query 1, B <- query 0
    greedy = greedy_matching(cost)
    assert greedy == (0, 1)                                        # greedy grabs the cheapest pair first
    assert sum(cost[i, q] for i, q in enumerate(greedy)) > best_cost
    unmatched = set(range(3)) - set(best)
    assert unmatched == {2}                                        # query 2 is trained toward "no object"
```

Brute force tries $N!/(N - G)!$ assignments for $G$ objects and $N$ queries, fine for 3 queries and hopeless for 100, which is why the Hungarian algorithm is used in practice.

**Why training is slow.** The original DETR needed about 500 epochs on COCO to reach the accuracy of a tuned Faster R-CNN, many times that detector's schedule. A query starts with no notion of where to look: its attention over the image tokens is close to uniform and takes a long time to sharpen, and while predictions are poor the matching is unstable, so a query's target changes from step to step. DETR was also weaker on small objects, because attention over every pixel of a high-resolution map is too expensive, so it used a single coarse one. **Deformable DETR** addressed both by letting each query attend to a handful of learned sampling points around a reference point, across several pyramid levels, and reported better results, especially on small objects, with a tenth of the training epochs.

### Mean average precision

For one class, sort all detections over the test set by confidence. Walking down the list traces out a [precision-recall curve](../ml/evaluation-metrics): each detection is a true positive if it matches an unclaimed ground-truth box with enough IoU, otherwise a false positive. **Average precision (AP)** is the area under that curve. **mAP** is the mean of AP over classes. The COCO benchmark further averages over IoU thresholds from 0.5 to 0.95, which rewards precise boxes.

## Segmentation

- **Semantic segmentation:** label every pixel with a class. All cars are one "car" region.
- **Instance segmentation:** a separate mask for each object. Car 1 and car 2 are different.
- **Panoptic segmentation:** both at once, covering countable objects and background "stuff" such as road and sky.

### Intuition

Classification networks shrink the image to gain context and lose location. Segmentation needs both: a pixel's label depends on what is around it *and* the answer has to be at full resolution. The standard solution is an **encoder-decoder**: shrink to understand, then grow back to localize.

### Mechanism

- A **fully convolutional network (FCN)** replaces the final fully connected layers with convolutions, so the output is a coarse grid of class scores, which is then upsampled.
- **U-Net** adds a decoder that upsamples step by step, with **skip connections** that copy the encoder's high-resolution feature maps across to the decoder at each scale. The deep path says *what*; the skips say exactly *where*. Upsampling uses interpolation or a learned **transposed convolution**.
<figure>
<svg viewBox="0 0 360 230" width="360" role="img" aria-label="U-Net shape. Three encoder blocks step down on the left at full, half and quarter resolution, reach a bottleneck at one eighth resolution, and three decoder blocks step back up on the right. Dashed skip connections run straight across from each encoder block to the decoder block at the same resolution.">
  <defs><marker id="unet-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="20" width="84" height="30"/><rect x="10" y="75" width="84" height="30"/><rect x="10" y="130" width="84" height="30"/>
    <rect x="138" y="180" width="84" height="30"/>
    <rect x="266" y="20" width="84" height="30"/><rect x="266" y="75" width="84" height="30"/><rect x="266" y="130" width="84" height="30"/>
    <path d="M52 50 L52 73 M52 105 L52 128 M60 160 L136 190 M224 190 L300 162 M308 128 L308 107 M308 73 L308 52" marker-end="url(#unet-arr)"/>
    <path d="M94 35 L264 35 M94 90 L264 90 M94 145 L264 145" stroke-dasharray="5 4" marker-end="url(#unet-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="52" y="40">full size</text><text x="52" y="95">1/2</text><text x="52" y="150">1/4</text>
    <text x="180" y="200">1/8</text>
    <text x="308" y="40">full size</text><text x="308" y="95">1/2</text><text x="308" y="150">1/4</text>
    <text x="180" y="66">skip connections</text>
    <text x="52" y="226">encoder: what</text><text x="308" y="226">decoder: where</text>
  </g>
</svg>
<figcaption>The U-Net shape. The encoder (left) halves the resolution at each step to gather context; the decoder (right) doubles it back. Dashed skip connections carry fine detail straight across to the decoder at the matching resolution.</figcaption>
</figure>

- **Mask R-CNN** does instance segmentation by adding a small mask-predicting branch to Faster R-CNN: detect each object, then segment inside its box.

The loss is per-pixel cross-entropy, often combined with a Dice loss when the object of interest covers few pixels. The standard metric is **mean IoU**: for each class, the IoU between predicted and true pixel sets, averaged over classes.

```python
def mean_iou(prediction, target, num_classes):
    scores = []
    for c in range(num_classes):
        pred_c, target_c = prediction == c, target == c
        union = np.logical_or(pred_c, target_c).sum()
        if union:                                           # skip classes absent from both
            scores.append(np.logical_and(pred_c, target_c).sum() / union)
    return float(np.mean(scores))


def test_mean_iou():
    target = np.array([[0, 0, 1, 1], [0, 0, 1, 1]])
    prediction = np.array([[0, 0, 0, 1], [0, 0, 1, 1]])     # one pixel of class 1 mislabeled as 0
    assert mean_iou(target, target, 2) == 1.0
    assert np.isclose(mean_iou(prediction, target, 2), (4 / 5 + 3 / 4) / 2)
```

Pixel accuracy is a poor metric here for the same reason accuracy is poor on imbalanced data: a model that labels everything "background" can score above 90%.

The rest of this section looks inside the three segmentation models you are most likely to meet.

### Inside U-Net

**Why the skips recover boundaries.** After three 2 by 2 poolings, one cell of the bottleneck summarizes an 8 by 8 block of pixels (16 by 16 after four). It can know that the block is "mostly tumor, some healthy tissue", but which pixels are which was averaged away, and no amount of upsampling brings it back: a decoder without skips can only paint smooth blobs. The encoder's early maps still hold that information as sharp edge responses at full resolution, though without knowing what the edges belong to. U-Net **concatenates** each encoder map onto the decoder map of the same size (stacking channels, where ResNet adds), and the convolutions that follow combine the two: the deep path says "there is a tumor around here" and the skip says "and its border runs exactly along this line".

**Two ways to upsample.** The decoder has to double the resolution at each step. A **transposed convolution** does it with learned weights: every input value stamps a scaled copy of the kernel onto the output, with stamps placed `stride` pixels apart, and overlapping stamps add up. The alternative is to **resize and then convolve**: upsample by nearest-neighbor or bilinear interpolation, which has no parameters, then apply a normal convolution. The transposed version is more flexible, but when the kernel size is not a multiple of the stride, the stamps overlap unevenly, so some output pixels receive more contributions than others. Where the network fails to cancel that pattern you see a **checkerboard** texture in the output. Resize-then-convolve covers every output pixel equally by construction.

```python
def transposed_conv_1d(values, kernel, stride):
    out = np.zeros((len(values) - 1) * stride + len(kernel))
    for i, v in enumerate(values):
        out[i * stride:i * stride + len(kernel)] += v * kernel     # stamp a scaled copy of the kernel
    return out


def test_transposed_conv_overlap():
    flat = np.ones(4)                                              # a constant input should give a constant output
    even = transposed_conv_1d(flat, np.ones(2), stride=2)
    assert np.all(even == 1) and len(even) == 8                    # kernel 2, stride 2: stamps tile exactly
    uneven = transposed_conv_1d(flat, np.ones(3), stride=2)
    assert list(uneven[:7]) == [1, 1, 2, 1, 2, 1, 2]               # kernel 3, stride 2: every other pixel doubled
    resized = np.repeat(flat, 2)                                   # nearest-neighbor upsampling
    smoothed = np.convolve(resized, np.ones(3) / 3, mode="valid")  # then an ordinary convolution
    assert np.allclose(smoothed, 1)
```

**Dice versus cross-entropy.** Per-pixel cross-entropy averages over all pixels, so every pixel counts the same. When the object is 1% of the image, 99% of the loss comes from background, and a network can lower it a long way by learning "everything is background", the same imbalance that focal loss addresses in detection. The **Dice coefficient** measures overlap between the predicted region $A$ and the true region $B$ and ignores the pixels both agree are background:

$$
\operatorname{Dice}(A, B) = \frac{2 \lvert A \cap B \rvert}{\lvert A \rvert + \lvert B \rvert}
$$

It is 1 for a perfect mask and 0 for no overlap, and it is tied to IoU by $\operatorname{Dice} = 2\operatorname{IoU} / (1 + \operatorname{IoU})$. To train with it, replace the hard sets by predicted probabilities $p_i$ and labels $y_i$, giving the **soft Dice loss** $1 - 2\sum_i p_i y_i / (\sum_i p_i + \sum_i y_i)$, which is differentiable. Its weakness is the flip side: as a ratio over the whole object, it swings wildly when a few pixels flip on a tiny object. That is why the two are usually summed: cross-entropy for a steady per-pixel signal, Dice to keep small objects from being ignored.

```python
def soft_dice(probabilities, target, eps=1e-7):
    return 2 * np.sum(probabilities * target) / (np.sum(probabilities) + np.sum(target) + eps)


def pixel_cross_entropy(probabilities, target):
    return float(np.mean(-(target * np.log(probabilities) + (1 - target) * np.log(1 - probabilities))))


def test_dice():
    target = np.zeros((100, 100))
    target[45:55, 45:55] = 1                                       # the object is 1% of the image
    lazy = np.full(target.shape, 0.01)                             # "everything is background"
    assert ((lazy > 0.5) == target).mean() == 0.99                 # 99% pixel accuracy
    assert pixel_cross_entropy(lazy, target) < 0.06                # cross-entropy is nearly satisfied
    assert 1 - soft_dice(lazy, target) > 0.98                      # Dice loss is nearly at its maximum

    assert np.isclose(soft_dice(target, target), 1.0)
    shifted = np.roll(target, 5, axis=1)                           # same square, moved half its width
    overlap = (shifted * target).sum() / np.maximum(shifted, target).sum()
    assert np.isclose(overlap, 1 / 3)
    assert np.isclose(soft_dice(shifted, target), 2 * overlap / (1 + overlap))    # Dice = 2 IoU / (1 + IoU) = 0.5
```

### Mask R-CNN and RoIAlign

Semantic segmentation cannot tell two touching people apart. **Mask R-CNN** gets instances by leaning on a detector that already separates them. Faster R-CNN's second stage takes each proposed box, crops its features to a small fixed grid, and runs two heads on the crop: a classifier and a box refiner. Mask R-CNN adds a third head in parallel, a few convolutions that output a small mask (28 by 28 in the common configuration) which is then resized to the box and thresholded.

Two design choices matter.

**Per-class binary masks.** The mask head outputs one mask per class, each pixel through its own sigmoid, and the loss is binary cross-entropy on only the mask of the ground-truth class. The head never has to decide *which* class a pixel is, because the classification head does that for the whole box; it only answers "is this pixel part of the dog, given that the box is a dog". A per-pixel softmax across classes would make classes compete inside the mask, and the paper found it clearly worse.

**RoIAlign.** Cropping features for a box is where earlier detectors were sloppy. **RoIPool** takes a box in image pixels, divides by the stride, *rounds* to whole feature cells, splits the result into bins, rounding the bin edges again, and max-pools each bin. On a stride-16 map each rounding can shift the crop by up to half a cell, which is 8 image pixels. A classifier does not care, but a mask is pixel-accurate, and the crop is now misaligned with its target by an amount comparable to a small object's width. **RoIAlign** rounds nothing. It keeps the box's fractional coordinates, places a few sample points at exact real-valued positions inside each bin, reads the feature map at each one by **bilinear interpolation** of the four surrounding cells, and averages. The change is small and it improved mask accuracy markedly, most of all under strict IoU thresholds.

```python
def bilinear_sample(feature, y, x):
    """Read a 2D feature map at a real-valued position by blending its four neighbors."""
    y0, x0 = int(np.floor(y)), int(np.floor(x))
    dy, dx = y - y0, x - x0
    return ((1 - dy) * (1 - dx) * feature[y0, x0] + (1 - dy) * dx * feature[y0, x0 + 1]
            + dy * (1 - dx) * feature[y0 + 1, x0] + dy * dx * feature[y0 + 1, x0 + 1])


def test_roi_align_keeps_subpixel_position():
    stride = 16
    feature = np.tile(np.arange(12.0), (12, 1))                    # each cell stores its own column index
    box_left = 107.0                                               # image pixels
    exact = box_left / stride                                      # 6.6875 cells
    assert np.isclose(bilinear_sample(feature, 3.25, exact), exact)    # RoIAlign reads the true position
    pooled = feature[3, int(round(exact))]                         # RoIPool snaps to a whole cell
    assert pooled == 7 and (pooled - exact) * stride == 5.0        # a 5-pixel shift in the image
```

**Panoptic segmentation** merges the two outputs: a semantic branch labels the "stuff" (road, sky), an instance branch such as Mask R-CNN's supplies the "things", and overlaps are resolved so that every pixel ends up with exactly one class and, for things, one instance id. DETR-style models do the same by predicting a set of masks instead of a set of boxes.

### Segment Anything

Every model so far segments a fixed list of classes it was trained on. **Segment Anything (SAM)** changes the task to **promptable segmentation**: given an image and a prompt that indicates *something* (a click, a box, a rough mask), return the mask of the thing indicated, whether or not anything like it appeared in training. It has three parts, split so that the expensive one runs only once.

- **Image encoder.** A large [vision transformer](./vision-transformers-and-clip) turns the image into a grid of embeddings. This is nearly all of the compute, and it runs once per image, before any prompt arrives.
- **Prompt encoder.** Points and boxes (sparse prompts) become a few tokens: a positional encoding of the coordinates plus a learned vector for the prompt type, such as "foreground point" or "box corner". A mask prompt (dense) is embedded by convolutions and added onto the image embedding.
- **Mask decoder.** A small two-layer transformer lets the prompt tokens and the image embedding attend to each other, then upsamples and outputs masks. It is light enough to run in a browser in about 50 milliseconds, so a user can click around an already-encoded image and get masks interactively.

**Ambiguity.** A single click on a shirt could mean the shirt, the person wearing it, or the pocket under the cursor. A model forced to give one answer would learn the average of these, which is none of them. SAM outputs **three** masks per prompt (roughly whole, part and subpart) with a predicted quality score for each, and during training only the mask with the lowest loss is backpropagated, so each output is free to specialize in one interpretation.

**The data engine.** No dataset of masks was large enough to train this, so the authors built one with the model in the loop. Annotators first drew masks by clicking, with an early SAM as their interactive tool; the model was retrained on the results; then it labeled the confident objects itself and annotators added the ones it missed; finally it was prompted with a regular grid of points on each image and its filtered outputs were kept without human edits. The result, SA-1B, has about 1.1 billion masks on 11 million images, nearly all from the fully automatic stage.

**What you get and what you do not.** SAM gives high-quality, class-agnostic masks for objects it was never trained to name, usually without fine-tuning. It does **not** give labels: the training masks carry no class names, so the output is "this region is one thing", never "this region is a dog". (The paper's text prompts were an early experiment.) To get labeled instance segmentation you pair it with something that knows classes, typically a detector whose boxes are fed in as prompts, or a [CLIP](./vision-transformers-and-clip)-style model that classifies each mask. And the image encoder is far from real time.

## Video

A video is a stack of images, so every model above applies frame by frame. What time adds is **motion** and **order**: "opening a door" and "closing a door" contain the same frames in opposite sequence, and no single frame distinguishes them. What time costs is volume. Ten seconds at 30 frames per second is 300 images, most of them nearly identical to their neighbors.

**Frame sampling.** The first decision is which frames to look at. Models take a short **clip** of fixed length (8 to 64 frames is typical), sampled either densely (consecutive frames with a small gap, good for fast motion, covering only a second or two) or sparsely (split the whole video into equal segments and take one frame from each, covering everything, blind to fine motion). At test time, predictions from several clips are averaged.

Four families of model differ in where they let time in:

- **2D CNN plus temporal pooling.** Run an image network on each sampled frame and average the features or scores (or feed them to a small recurrent or attention layer). It is cheap, it reuses ImageNet-pretrained weights, and it works well when appearance gives the answer away (a pool implies swimming). Plain averaging discards order, so it cannot separate opening from closing.
- **3D convolutions.** Give kernels a time dimension, 3 by 3 by 3 instead of 3 by 3, so the earliest filters respond to moving edges, not only static ones. This models motion directly, at a price: more parameters, more computation, and no pretrained image weights to start from. The I3D model's fix was to **inflate** a trained 2D network, copying each 2D kernel along the time axis as the initial 3D kernel.
- **Two-stream networks.** Compute **optical flow** (the per-pixel displacement between consecutive frames, covered on the [CS 6384 course page](../coursework/cs-6384-computer-vision)) and train one network on RGB frames for appearance and a second on stacks of flow fields for motion, fusing their predictions. Handing the network motion explicitly helps, especially with little data, but flow is expensive to compute.
- **Video transformers.** Extend the vision transformer's patches into time: a **tubelet** is a small block of, say, 2 frames by 16 by 16 pixels, flattened and linearly projected into one token, with position embeddings that encode both space and time. Attention then relates any region at any moment to any other. This is the current default, and its problem is token count.

```python
def video_token_count(frames, height, width, tubelet_frames=2, patch=16):
    return (frames // tubelet_frames) * (height // patch) * (width // patch)


def test_video_tokens():
    assert video_token_count(1, 224, 224, tubelet_frames=1) == 196          # one image
    tokens = video_token_count(32, 224, 224)
    assert tokens == 3136                                                    # a clip of about one second
    assert (tokens / 196) ** 2 == 256                                        # 16x the tokens, 256x the attention pairs
```

**The cost problem.** Self-attention is quadratic in the number of tokens, so a 32-frame clip costs 256 times the attention of one image, and that clip is about a second of video. Everything practical in video is a way around this: sample fewer frames, lower the resolution, factorize attention (within each frame first, then across time), merge or drop tokens that did not change, or compress each frame to a handful of tokens before a language model sees it, which is the approach described in [Vision-language models](./vision-language-models).

**Tracking by detection.** Following objects through a video is usually not a separate network. Run a detector on every frame, then link detections across frames into **tracks**. For each existing track, predict where its box should be now (a constant-velocity motion model, often a Kalman filter, is enough), compute the IoU between every predicted box and every new detection, and solve the assignment with the Hungarian algorithm, the same one-to-one matching DETR uses in training. Matched detections extend their tracks, unmatched detections start new ones, and tracks unmatched for several frames are dropped. This recipe (SORT) is fast and only as good as its detector; its characteristic failure is the **identity switch**, where two objects cross or one is briefly hidden and their track ids swap. Stronger trackers add an appearance embedding to the matching cost so that an object can be re-identified after an occlusion.

## Common traps

- **Getting the output-size formula wrong.** It is $(W - K + 2P)/S + 1$ with a floor, not $W/S$.
- **Thinking a kernel is 2D.** A kernel spans every input channel.
- **Expecting library "convolution" to flip the kernel.** It computes cross-correlation; flip a hand-designed kernel yourself if you need true convolution.
- **Training from scratch on a small dataset.** Fine-tune a pretrained model.
- **Augmentations that change the label.** Flipping a "6" vertically, or flipping left and right in a task that depends on text or handedness.
- **Leaking between train and test.** Frames of one video, or crops of one image, on both sides of the split.
- **Reporting accuracy for detection or segmentation.** Use mAP and mean IoU.
- **Confusing semantic and instance segmentation.** Semantic does not separate two objects of the same class.
- **Decoding box sizes without the exponential.** Width and height offsets are logs of ratios to the anchor. Adding them like the center offsets gives boxes that are subtly wrong for every anchor that is not a perfect fit.
- **Expecting class labels from Segment Anything.** It returns masks for whatever a prompt points at, with no names attached. Labels have to come from a detector or classifier used alongside it.

## Explain it simply

Teaching a computer to recognize things used to mean a person writing rules: "look for two round shapes over a curved line". Now you show the network a huge number of labeled pictures and it works out its own rules. A convolutional network does it in layers: the first layer spots tiny things like edges, the next combines edges into textures and corners, the next into eyes and wheels, and the last into "cat" or "truck".

The three tasks ask for more and more detail. Classification says "there is a dog in this photo". Detection draws a box around each dog. Segmentation colors in exactly which pixels are dog.

**Analogy.** Think of how a new employee learns to sort mail. Nobody hands them a rulebook for every handwriting style. They sort a few thousand envelopes with someone correcting their mistakes, and they develop an eye for it. A CNN is that trainee with one built-in habit: it scans with a small magnifying glass and uses the same glass everywhere on the page, so anything it learns in one corner works in every other corner.

## Practice questions

1. Why are convolutional layers a better fit for images than fully connected layers?
2. A 64 by 64 input passes through a 5 by 5 convolution with padding 2 and stride 2. What is the output width?
3. How many parameters does a layer of 32 kernels of size 3 by 3 have on a 16-channel input?
4. What problem did residual connections solve, and why do they work?
5. Two boxes are (0, 0, 4, 4) and (2, 2, 6, 6). What is their IoU?
6. Describe non-maximum suppression. When does it fail?
7. What is the difference between one-stage and two-stage detectors?
8. Why does U-Net have skip connections?
9. An anchor is centered at (100, 100) with width 50 and height 100. The ground-truth box is centered at (110, 90) with width 100 and height 100. What are the four regression targets?
10. DETR's matching cost for two objects (rows) and three queries (columns) is `[[2, 1, 9], [3, 5, 9]]`. Which assignment does training use, and what happens to the remaining query?
11. A binary mask prediction covers 30 pixels, the true mask covers 50, and they share 20. What are the Dice coefficient and the IoU? Why add a Dice term to cross-entropy at all?

::: details Answers
1. They share one small set of weights across all positions and look only at local neighborhoods. That matches how images work (local patterns that mean the same thing anywhere) and needs far fewer parameters.
2. $\lfloor (64 - 5 + 4)/2 \rfloor + 1 = 31 + 1 = 32$.
3. $32 \times (3 \cdot 3 \cdot 16 + 1) = 32 \times 145 = 4640$.
4. Very deep plain networks were hard to optimize and had higher training error than shallower ones. With $\mathbf{y} = \mathbf{x} + F(\mathbf{x})$, a block can easily represent the identity, and gradients flow directly through the additions to early layers.
5. The overlap is a 2 by 2 square, area 4. The union is $16 + 16 - 4 = 28$. IoU is $4/28 = 1/7 \approx 0.14$.
6. Repeatedly keep the highest-scoring box and delete the remaining boxes that overlap it by more than an IoU threshold. It fails in crowded scenes where distinct objects overlap heavily, because a correct box gets suppressed.
7. Two-stage detectors first propose candidate regions and then classify and refine each. One-stage detectors predict classes and boxes directly from the feature map in one pass, which is faster.
8. Downsampling loses fine spatial detail. The skips pass high-resolution encoder features to the decoder so the output masks have sharp, well-located boundaries.
9. $t_x = (110 - 100)/50 = 0.2$, $t_y = (90 - 100)/100 = -0.1$, $t_w = \log(100/50) = \log 2 \approx 0.69$, $t_h = \log(100/100) = 0$.
10. The one-to-one assignment with the lowest total cost. Counting rows and columns from 0: the first object takes query 1 and the second takes query 0, for a cost of $1 + 3 = 4$; every alternative costs at least $2 + 5 = 7$. Query 2 is unmatched and is trained to predict "no object". Here each object prefers a different query, so a greedy rule would agree; in general only the full matching is guaranteed optimal.
11. Dice is $2 \cdot 20 / (30 + 50) = 0.5$. The union is $30 + 50 - 20 = 60$, so IoU is $20/60 = 1/3$ (and $2 \cdot \tfrac13 / (1 + \tfrac13) = 0.5$ checks out). Cross-entropy averages over all pixels, so a small object contributes almost nothing and the network can ignore it; Dice measures overlap with the object only, so it stays large until the object is found.
:::

## Further reading

- [Dive into Deep Learning](https://d2l.ai/) by Zhang, Lipton, Li and Smola. Free, open-source book; see the chapters on convolutional networks, modern CNNs and computer vision.
- [Stanford CS231n: Deep Learning for Computer Vision](https://cs231n.github.io/). Public course notes on CNNs, detection and segmentation.
- [Computer Vision: Algorithms and Applications (2nd edition)](https://szeliski.org/Book/) by Richard Szeliski. Free PDF; see the chapters on deep learning and recognition.
- [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) by He et al. The ResNet paper.
- [Faster R-CNN](https://arxiv.org/abs/1506.01497) and [U-Net](https://arxiv.org/abs/1505.04597). The original papers for the detection and segmentation models described here.
- [Feature Pyramid Networks for Object Detection](https://arxiv.org/abs/1612.03144) by Lin et al. (2016) and [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002) by Lin et al. (2017). The pyramid and the loss used by most dense detectors since.
- [FCOS: Fully Convolutional One-Stage Object Detection](https://arxiv.org/abs/1904.01355) by Tian et al. (ICCV 2019). A clear anchor-free detector.
- [End-to-End Object Detection with Transformers](https://arxiv.org/abs/2005.12872) by Carion et al. (2020), the DETR paper, and [Deformable DETR](https://arxiv.org/abs/2010.04159) by Zhu et al. (2020), which fixed its slow convergence.
- [Mask R-CNN](https://arxiv.org/abs/1703.06870) by He et al. (2017). The mask head and RoIAlign.
- [Deconvolution and Checkerboard Artifacts](https://distill.pub/2016/deconv-checkerboard/) by Odena, Dumoulin and Olah (Distill, 2016). Interactive pictures of uneven overlap in transposed convolutions.
- [Segment Anything](https://arxiv.org/abs/2304.02643) by Kirillov et al. (2023). The promptable model, the data engine and the SA-1B dataset.
- [Quo Vadis, Action Recognition?](https://arxiv.org/abs/1705.07750) by Carreira and Zisserman (2017), the I3D paper, and [ViViT: A Video Vision Transformer](https://arxiv.org/abs/2103.15691) by Arnab et al. (2021), which introduces tubelet tokens.
- [Simple Online and Realtime Tracking](https://arxiv.org/abs/1602.00763) by Bewley et al. (2016). Tracking by detection with a Kalman filter and the Hungarian algorithm.
