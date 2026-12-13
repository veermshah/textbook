---
title: "CS 6384: Computer Vision"
description: "UT Dallas CS 6384 Computer Vision study guide: a map to the vision chapters, plus the pinhole camera, homographies, epipolar geometry and stereo."
seoTitle: "CS 6384 Computer Vision (UT Dallas): study guide"
---

# CS 6384: Computer Vision

## Where this fits

CS 6384 Computer Vision at UT Dallas has two halves. The **recognition** half (what is in the image?) covers neural networks for classification, detection, segmentation, transformers and vision-language models. The **geometry** half (where are things in 3D?) covers camera models, features, calibration, stereo, structure from motion and optical flow.

The recognition half is taught in the computer vision chapters. This page maps the course onto them and gives a compact account of the geometry half, which no other chapter covers.

| Course topic | Where it is taught |
|---|---|
| Images as arrays, filtering, convolution | [CNNs, detection and segmentation](../computer-vision/cnns-detection-and-segmentation) |
| Convolutional networks, ResNet | [CNNs, detection and segmentation](../computer-vision/cnns-detection-and-segmentation) |
| Object detection, semantic and instance segmentation | [CNNs, detection and segmentation](../computer-vision/cnns-detection-and-segmentation) |
| Transformers for vision | [Vision transformers and CLIP](../computer-vision/vision-transformers-and-clip) |
| Images and language, multimodal models | [Vision transformers and CLIP](../computer-vision/vision-transformers-and-clip) |
| Recurrent networks, transformers in general | [CNNs, RNNs and attention](../deep-learning/architectures), [Transformers in detail](../llms/transformers) |
| Generative networks | [Generative models: VAEs, GANs, diffusion and flow matching](../deep-learning/generative-models) |
| Geometric transformations, camera models, calibration | This page |
| Keypoint features and matching | This page |
| Epipolar geometry, stereo, structure from motion | This page |
| Optical flow | This page |

The linear algebra used below (matrix products, null spaces, the SVD) is in [Linear algebra for ML](../math/linear-algebra).

## Image formation and geometry

A camera flattens a 3D world onto a 2D image and loses depth: a small object nearby and a large one far away can give the same picture. Geometric vision is the mathematics of that flattening and of recovering what was lost by using more than one view.

### Homogeneous coordinates

Rotation is a matrix multiplication, translation is an addition, and perspective involves a division. **Homogeneous coordinates** add one extra coordinate so that all three become one matrix multiplication, and a chain of transformations becomes a product of matrices. The 2D point $(x, y)$ is written $(x, y, 1)$, and $(x, y, w)$ stands for the point $(x/w, y/w)$. Scaling the whole vector changes nothing.

### The pinhole camera

**Intuition.** Light from each scene point travels in a straight line through a tiny hole and lands on the wall behind it. Similar triangles give the model: a point twice as far away lands half as far from the image center.

**Mechanism.** For a point $(X, Y, Z)$ in the camera's own coordinate frame:

$$
u = f_x \frac{X}{Z} + c_x, \qquad v = f_y \frac{Y}{Z} + c_y
$$

The division by depth $Z$ is perspective. $f_x, f_y$ are the focal length in pixels and $(c_x, c_y)$ is the **principal point**, where the optical axis meets the sensor. These **intrinsics** are collected in a matrix $K$. The **extrinsics**, a rotation $R$ and translation $\mathbf{t}$, move world coordinates into the camera frame. Altogether:

$$
\lambda \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = K \, [R \mid \mathbf{t}] \begin{bmatrix} X \\ Y \\ Z \\ 1 \end{bmatrix}, \qquad
K = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}
$$

```python
import numpy as np


def project(K, R, t, points_world):
    """Project Nx3 world points to Nx2 pixel coordinates."""
    cam = points_world @ R.T + t               # world frame -> camera frame
    pixels = cam @ K.T                         # apply intrinsics (still homogeneous)
    return pixels[:, :2] / pixels[:, 2:3]      # perspective division by depth


K = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]])


def test_projection():
    R, t = np.eye(3), np.zeros(3)
    assert np.allclose(project(K, R, t, np.array([[0.0, 0.0, 5.0]])), [[320.0, 240.0]])   # on the optical axis
    near = project(K, R, t, np.array([[1.0, 0.0, 4.0]]))
    far = project(K, R, t, np.array([[1.0, 0.0, 8.0]]))
    assert np.allclose(near, [[520.0, 240.0]]) and np.allclose(far, [[420.0, 240.0]])     # twice as far, half the offset
```

**Calibration** estimates $K$ (and lens distortion) from photos of a known pattern such as a checkerboard. Finding a calibrated camera's pose from known 3D points and their pixels is the Perspective-n-Point problem.

### Keypoints and matching

Geometry needs the *same physical point* located in two images. Flat regions look alike everywhere, and a point on an edge can slide along the edge unnoticed. **Corners**, where brightness changes in every direction, can be found again. The Harris detector finds them from image gradients. **SIFT**-style features go further: they detect points with a characteristic scale and orientation, describe each with a histogram of local gradient directions (a 128-number vector), and match descriptors between images by nearest neighbor, keeping a match only when the best candidate is clearly better than the second best (the ratio test).

### Homographies and RANSAC

A **homography** is a $3 \times 3$ matrix $H$ that maps points of one image to another, $\mathbf{x}' \sim H\mathbf{x}$ (equal up to scale). It is exact in two cases: the scene is a plane, or the camera only rotates (a panorama). It has 8 degrees of freedom and each match gives 2 equations, so **4 matches** determine it. Multiplying out the denominators makes the equations linear in the entries of $H$, and the solution is a null vector found with the SVD. That recipe is called the **direct linear transform**.

Matches always include some wrong ones, and least squares is ruined by them. **RANSAC** fits robustly: repeatedly pick a minimal random sample (4 matches), fit the model, and count how many other matches agree with it (inliers); keep the model with the most inliers and refit on them. A sample of correct matches gives a model that many others agree with; a sample containing a wrong match gives one that almost nothing agrees with. If a fraction $w$ of matches are good and the sample size is $s$, about $\log(0.01) / \log(1 - w^s)$ samples give a 99% chance of one clean sample: 72 for $w = 0.5$, $s = 4$.

### Two views: epipolar geometry and stereo

**Intuition.** A pixel in the left image corresponds to a ray in space of unknown depth. Seen from the right camera, that ray is a line. So the matching pixel must lie on that **epipolar line**, and a search over the whole image becomes a search along one line.

**Mechanism.** The constraint is $\mathbf{x}_2^\top F \, \mathbf{x}_1 = 0$, where $F$ is the $3 \times 3$ **fundamental matrix** (rank 2). $F\mathbf{x}_1$ is the epipolar line for $\mathbf{x}_1$. With known intrinsics the same relation uses the **essential matrix** $E = [\mathbf{t}]_\times R$, which encodes only the relative rotation and the *direction* of translation. The length of the translation cannot be recovered from images alone: a scene twice as large seen from twice as far looks identical. This is the **scale ambiguity** of a single moving camera.

A **stereo rig**, two parallel cameras a known **baseline** $B$ apart, removes the ambiguity. After rectification a point appears in the same row of both images, shifted horizontally by the **disparity** $d$, and similar triangles give depth directly:

$$
Z = \frac{f B}{d}
$$

<figure>
<svg viewBox="0 0 360 215" width="360" role="img" aria-label="Stereo geometry. A scene point P projects through two camera centers a baseline B apart onto two image planes a focal length f in front of them. The image positions differ by the disparity.">
  <g fill="none" stroke="currentColor">
    <path stroke-width="1.5" d="M70 150 L150 150 M210 150 L290 150"/>
    <path stroke-width="1" d="M200 40 L110 180 M200 40 L250 180"/>
    <path stroke-width="1" stroke-dasharray="3 3" d="M110 180 L110 140 M250 180 L250 140"/>
    <path stroke-width="1" d="M110 198 L250 198 M110 193 L110 203 M250 193 L250 203"/>
    <path stroke-width="1" d="M60 150 L60 180 M55 150 L65 150 M55 180 L65 180"/>
  </g>
  <g fill="currentColor">
    <circle cx="200" cy="40" r="4"/><circle cx="110" cy="180" r="4"/><circle cx="250" cy="180" r="4"/>
    <circle cx="129.3" cy="150" r="3.5"/><circle cx="239.3" cy="150" r="3.5"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="200" y="26">P at depth Z</text>
    <text x="180" y="212">baseline B</text>
    <text x="44" y="170">f</text>
    <text x="110" y="134" font-size="12">x left</text><text x="250" y="134" font-size="12">x right</text>
    <text x="90" y="196" font-size="12">left</text><text x="276" y="196" font-size="12">right</text>
  </g>
</svg>
<figcaption>Rectified stereo. The same point lands at different horizontal positions in the two images. The disparity, the difference of the two offsets from each image center, shrinks as the point moves away; similar triangles give depth = focal length times baseline divided by disparity.</figcaption>
</figure>

Near objects shift a lot and far ones barely move. Because depth goes as $1/d$, a one-pixel matching error matters little up close and a great deal far away: depth error grows with the square of distance.

```python
def depth_from_disparity(focal_px, baseline_m, disparity_px):
    return focal_px * baseline_m / disparity_px


def test_stereo_depth():
    assert depth_from_disparity(800, 0.1, 40) == 2.0          # metres
    assert depth_from_disparity(800, 0.1, 4) == 20.0          # small disparity: far away
    near_error = depth_from_disparity(800, 0.1, 39) - depth_from_disparity(800, 0.1, 40)
    far_error = depth_from_disparity(800, 0.1, 3) - depth_from_disparity(800, 0.1, 4)
    assert far_error > 100 * near_error                       # the same pixel error costs far more at range
```

**Structure from motion** generalizes to many photos: match features, estimate relative poses with RANSAC, triangulate 3D points, add cameras one at a time, and refine everything by **bundle adjustment**, which minimizes the pixel distance between observed points and where the current estimate projects them. **SLAM** is the same problem solved in real time for a moving robot or headset.

### Optical flow

**Optical flow** is the apparent motion $(u, v)$ of each pixel between consecutive frames. Assuming a point keeps its brightness and moves only slightly gives the **brightness constancy equation**:

$$
I_x u + I_y v + I_t = 0
$$

where $I_x, I_y$ are the image gradients and $I_t$ the change between frames. That is one equation for two unknowns, so a single pixel only reveals motion across an edge, never along it (the **aperture problem**). The **Lucas-Kanade** method assumes all pixels in a small window share one motion and solves by least squares, which works well exactly at corners. Modern dense flow is estimated by neural networks.

## Common traps

- **Forgetting the perspective division.** A homogeneous result must be divided by its last coordinate.
- **Using a homography for a general 3D scene.** It is exact only for a plane or a purely rotating camera.
- **Mixing up $E$ and $F$.** $E$ uses normalized coordinates (intrinsics removed); $F$ uses pixels.
- **Expecting metric scale from one moving camera.** Translation is known only up to scale without a baseline or a known object size.
- **Fitting without RANSAC.** A few wrong matches wreck a least-squares estimate.
- **Trusting stereo depth far away.** Error grows quadratically with distance.

## Explain it simply

A photo throws away how far away everything is. With one photo you cannot get that back. With two photos taken from slightly different spots you can, because nearby things shift a lot between the two and faraway things barely move. Measure the shift and you know the distance. That is how two eyes give depth, and how a phone or robot builds a 3D map from video.

**Analogy.** From a train window, fence posts whip past while distant mountains hardly move, and your brain reads those speeds as distance. Stereo vision does the same with two side-by-side snapshots. RANSAC is settling a dispute by asking a few witnesses at random and keeping the story that most other witnesses back up: a made-up story gets no support.

## Practice questions

1. Why are homogeneous coordinates used?
2. Project the camera-frame point $(2, 1, 10)$ with $f_x = f_y = 500$ and principal point $(320, 240)$.
3. What do the intrinsic and extrinsic camera parameters describe?
4. When is a homography exact, and how many matches determine one?
5. Describe RANSAC and why a small sample size helps.
6. What does the epipolar constraint say?
7. A stereo camera has focal length 700 pixels and baseline 0.12 m. What depth corresponds to a disparity of 21 pixels?
8. What is the aperture problem?
9. Which chapters cover CNNs, detection and CLIP?

::: details Answers
1. They turn translation and perspective projection into matrix multiplications, so any chain of transformations is one matrix product.
2. $u = 500 \cdot 2/10 + 320 = 420$ and $v = 500 \cdot 1/10 + 240 = 290$.
3. Intrinsics (focal lengths, principal point, distortion) describe the camera itself and map camera-frame rays to pixels. Extrinsics (rotation and translation) describe where the camera is and which way it points.
4. When the scene is planar or the camera only rotates about its center. Four matches: 8 degrees of freedom, 2 equations per match.
5. Repeatedly fit a model to a minimal random sample and count the matches that agree with it, keeping the model with the most inliers. The chance that a sample contains no outliers is $w^s$, which drops fast as the sample size $s$ grows.
6. The match for a point in one image must lie on a specific line in the other image, the epipolar line $F\mathbf{x}_1$.
7. $Z = 700 \times 0.12 / 21 = 4$ m.
8. Brightness constancy gives one equation for two motion unknowns per pixel, so locally only the motion component across an edge can be measured, not the component along it.
9. [CNNs, detection and segmentation](../computer-vision/cnns-detection-and-segmentation) and [Vision transformers and CLIP](../computer-vision/vision-transformers-and-clip).
:::

## Further reading

- [Computer Vision: Algorithms and Applications (2nd edition)](https://szeliski.org/Book/) by Richard Szeliski. Free PDF from the author; covers every topic on this page.
- [Stanford CS231A course notes](https://web.stanford.edu/class/cs231a/course_notes.html). Public notes on camera models, calibration, epipolar geometry and stereo.
- [OpenCV documentation: Camera Calibration and 3D Reconstruction](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html). The conventions and functions used in practice.
- [Distinctive Image Features from Scale-Invariant Keypoints](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf) by David Lowe. The SIFT paper.
