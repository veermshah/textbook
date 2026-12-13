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

## Common traps

- **Getting the output-size formula wrong.** It is $(W - K + 2P)/S + 1$ with a floor, not $W/S$.
- **Thinking a kernel is 2D.** A kernel spans every input channel.
- **Expecting library "convolution" to flip the kernel.** It computes cross-correlation; flip a hand-designed kernel yourself if you need true convolution.
- **Training from scratch on a small dataset.** Fine-tune a pretrained model.
- **Augmentations that change the label.** Flipping a "6" vertically, or flipping left and right in a task that depends on text or handedness.
- **Leaking between train and test.** Frames of one video, or crops of one image, on both sides of the split.
- **Reporting accuracy for detection or segmentation.** Use mAP and mean IoU.
- **Confusing semantic and instance segmentation.** Semantic does not separate two objects of the same class.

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

::: details Answers
1. They share one small set of weights across all positions and look only at local neighborhoods. That matches how images work (local patterns that mean the same thing anywhere) and needs far fewer parameters.
2. $\lfloor (64 - 5 + 4)/2 \rfloor + 1 = 31 + 1 = 32$.
3. $32 \times (3 \cdot 3 \cdot 16 + 1) = 32 \times 145 = 4640$.
4. Very deep plain networks were hard to optimize and had higher training error than shallower ones. With $\mathbf{y} = \mathbf{x} + F(\mathbf{x})$, a block can easily represent the identity, and gradients flow directly through the additions to early layers.
5. The overlap is a 2 by 2 square, area 4. The union is $16 + 16 - 4 = 28$. IoU is $4/28 = 1/7 \approx 0.14$.
6. Repeatedly keep the highest-scoring box and delete the remaining boxes that overlap it by more than an IoU threshold. It fails in crowded scenes where distinct objects overlap heavily, because a correct box gets suppressed.
7. Two-stage detectors first propose candidate regions and then classify and refine each. One-stage detectors predict classes and boxes directly from the feature map in one pass, which is faster.
8. Downsampling loses fine spatial detail. The skips pass high-resolution encoder features to the decoder so the output masks have sharp, well-located boundaries.
:::

## Further reading

- [Dive into Deep Learning](https://d2l.ai/) by Zhang, Lipton, Li and Smola. Free, open-source book; see the chapters on convolutional networks, modern CNNs and computer vision.
- [Stanford CS231n: Deep Learning for Computer Vision](https://cs231n.github.io/). Public course notes on CNNs, detection and segmentation.
- [Computer Vision: Algorithms and Applications (2nd edition)](https://szeliski.org/Book/) by Richard Szeliski. Free PDF; see the chapters on deep learning and recognition.
- [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) by He et al. The ResNet paper.
- [Faster R-CNN](https://arxiv.org/abs/1506.01497) and [U-Net](https://arxiv.org/abs/1505.04597). The original papers for the detection and segmentation models described here.
