---
title: "Fourier analysis and the FFT"
description: "Fourier analysis from the ground up: complex exponentials, the DFT as a change of basis, the FFT, convolution, sampling, aliasing, windows and spectrograms."
seoTitle: "Fourier transform, DFT and FFT explained from scratch"
---

# Fourier analysis and the FFT

**Fourier analysis** rewrites a signal (a sound, a row of pixels, a time series, the coefficients of a polynomial) as a sum of sine waves of different frequencies. The **fast Fourier transform (FFT)** is the $O(N \log N)$ algorithm that computes this rewrite for $N$ samples, and it is one of the most heavily used algorithms in computing.

## Where this fits

Many chapters of this book lean on Fourier ideas without deriving them. This chapter supplies the transform they share.

- [Transformers](../llms/transformers#absolute-positions-added-to-the-embeddings) encode token positions with sinusoids, and [RoPE](../llms/modern-architectures#rope-derived) rotates pairs of coordinates at a geometric ladder of frequencies. Both are complex exponentials in disguise.
- [Gaussian processes](../ml/gaussian-processes#cost-and-approximations) are approximated with random Fourier features, which only make sense once you know that a kernel has a spectrum.
- [Time series](../ml/time-series#level-trend-seasonality-and-noise) have seasonality, which is a periodic component, which is a peak in a spectrum.
- [Convolutional networks](../deep-learning/architectures#the-convolution-operation) apply convolutions and then downsample with a [stride](../deep-learning/architectures#stride-padding-and-output-size). Convolution is multiplication in the frequency domain, and careless downsampling causes aliasing.
- Speech models read spectrograms, not raw waveforms.

You need vectors, dot products, bases and orthogonal matrices from [Linear algebra for ML](./linear-algebra), because the central idea here is a change of basis. The FFT is a divide-and-conquer algorithm, so [Recursion](../dsa/recursion#how-to-work-out-the-cost) and the [master theorem](./discrete-math#method-3-the-master-theorem) give its running time. One short derivation uses a derivative from [Calculus for ML](./calculus). Everything about complex numbers is built here from high-school trigonometry.

## Signals as sums of sinusoids

### Frequency, amplitude and phase

A **signal** is a quantity that varies over time or space: air pressure at a microphone, the brightness along a row of an image, daily sales. A **sinusoid** is the simplest oscillating signal, a sine or cosine wave:

$$
x(t) = A \cos(2\pi f t + \phi)
$$

Three numbers describe it completely.

- **Frequency** $f$ measures how many full cycles happen per unit of time. With $t$ in seconds, $f$ is in hertz (Hz). The **period** $1/f$ is the length of one cycle.
- **Amplitude** $A$ is the height of the peaks.
- **Phase** $\phi$ says where in its cycle the wave is at $t = 0$. Changing the phase slides the wave sideways without changing its shape. A sine is a cosine with phase $-\pi/2$ (a quarter cycle late).

A cosine plus a sine at the same frequency is again a single sinusoid at that frequency: $a \cos\theta + b \sin\theta = A\cos(\theta + \phi)$ with $A = \sqrt{a^2 + b^2}$. So "an amplitude and a phase" and "a cosine amount and a sine amount" are two descriptions of the same thing. This will matter soon, because one complex number can hold either pair.

```python
import numpy as np

def sinusoid(amplitude, freq_hz, phase, t):
    return amplitude * np.cos(2 * np.pi * freq_hz * t + phase)

t_demo = np.arange(1000) / 1000.0                      # one second, 1000 samples

# A sine is a cosine that starts a quarter cycle late.
assert np.allclose(sinusoid(1.0, 5.0, -np.pi / 2, t_demo), np.sin(2 * np.pi * 5 * t_demo))

# 3 cos + 4 sin at 5 Hz is one sinusoid of amplitude 5.
a_cos, b_sin = 3.0, 4.0
amp, phase = np.hypot(a_cos, b_sin), np.arctan2(-b_sin, a_cos)
mix = a_cos * np.cos(2 * np.pi * 5 * t_demo) + b_sin * np.sin(2 * np.pi * 5 * t_demo)
assert amp == 5.0 and np.allclose(mix, sinusoid(amp, 5.0, phase, t_demo))
```

### The claim

The claim of Fourier analysis is that essentially any signal can be written as a sum of sinusoids, and that the recipe (which frequencies, with what amplitudes and phases) is unique. The recipe is called the **spectrum** of the signal. The signal as a function of time is the **time domain** view, and the spectrum is the **frequency domain** view. Neither has more information than the other. They are two coordinate systems for the same object.

<figure>
<svg viewBox="0 0 340 232" width="340" role="img" aria-label="Top: a wiggly signal over one second. Bottom: its spectrum, two vertical stems, a tall one at 2 hertz and one half as tall at 5 hertz.">
<g fill="none" stroke="currentColor">
<path d="M30 66 H320" stroke-width="1" opacity="0.4"/>
<polyline points="30.0,66.0 31.2,62.7 32.4,59.4 33.6,56.3 34.8,53.2 36.0,50.2 37.2,47.4 38.5,44.9 39.7,42.5 40.9,40.4 42.1,38.5 43.3,36.9 44.5,35.5 45.7,34.5 46.9,33.7 48.1,33.3 49.3,33.1 50.5,33.1 51.8,33.4 53.0,34.0 54.2,34.8 55.4,35.7 56.6,36.8 57.8,38.0 59.0,39.4 60.2,40.8 61.4,42.2 62.6,43.7 63.8,45.2 65.0,46.6 66.2,47.9 67.5,49.1 68.7,50.3 69.9,51.3 71.1,52.1 72.3,52.8 73.5,53.4 74.7,53.7 75.9,53.9 77.1,54.0 78.3,53.9 79.5,53.6 80.8,53.2 82.0,52.8 83.2,52.2 84.4,51.6 85.6,50.9 86.8,50.2 88.0,49.5 89.2,48.9 90.4,48.4 91.6,47.9 92.8,47.6 94.0,47.4 95.2,47.4 96.5,47.6 97.7,48.1 98.9,48.7 100.1,49.6 101.3,50.7 102.5,52.0 103.7,53.6 104.9,55.4 106.1,57.4 107.3,59.7 108.5,62.1 109.8,64.8 111.0,67.5 112.2,70.4 113.4,73.4 114.6,76.4 115.8,79.4 117.0,82.5 118.2,85.4 119.4,88.4 120.6,91.2 121.8,93.8 123.0,96.3 124.2,98.6 125.5,100.6 126.7,102.4 127.9,103.9 129.1,105.1 130.3,106.0 131.5,106.6 132.7,106.9 133.9,106.9 135.1,106.6 136.3,106.0 137.5,105.1 138.8,103.9 140.0,102.5 141.2,100.8 142.4,99.0 143.6,97.0 144.8,94.9 146.0,92.6 147.2,90.3 148.4,88.0 149.6,85.6 150.8,83.2 152.0,81.0 153.2,78.8 154.5,76.7 155.7,74.7 156.9,72.9 158.1,71.2 159.3,69.7 160.5,68.5 161.7,67.4 162.9,66.5 164.1,65.8 165.3,65.3 166.5,64.9 167.8,64.8 169.0,64.7 170.2,64.8 171.4,65.0 172.6,65.3 173.8,65.6 175.0,66.0 176.2,66.4 177.4,66.7 178.6,67.0 179.8,67.2 181.0,67.3 182.2,67.2 183.5,67.1 184.7,66.7 185.9,66.2 187.1,65.5 188.3,64.6 189.5,63.5 190.7,62.3 191.9,60.8 193.1,59.1 194.3,57.3 195.5,55.3 196.8,53.2 198.0,51.0 199.2,48.8 200.4,46.4 201.6,44.0 202.8,41.7 204.0,39.4 205.2,37.1 206.4,35.0 207.6,33.0 208.8,31.2 210.0,29.5 211.2,28.1 212.5,26.9 213.7,26.0 214.9,25.4 216.1,25.1 217.3,25.1 218.5,25.4 219.7,26.0 220.9,26.9 222.1,28.1 223.3,29.6 224.5,31.4 225.8,33.4 227.0,35.7 228.2,38.2 229.4,40.8 230.6,43.6 231.8,46.6 233.0,49.5 234.2,52.6 235.4,55.6 236.6,58.6 237.8,61.6 239.0,64.5 240.2,67.2 241.5,69.9 242.7,72.3 243.9,74.6 245.1,76.6 246.3,78.4 247.5,80.0 248.7,81.3 249.9,82.4 251.1,83.3 252.3,83.9 253.5,84.4 254.8,84.6 256.0,84.6 257.2,84.4 258.4,84.1 259.6,83.6 260.8,83.1 262.0,82.5 263.2,81.8 264.4,81.1 265.6,80.4 266.8,79.8 268.0,79.2 269.2,78.8 270.5,78.4 271.7,78.1 272.9,78.0 274.1,78.1 275.3,78.3 276.5,78.6 277.7,79.2 278.9,79.9 280.1,80.7 281.3,81.7 282.5,82.9 283.8,84.1 285.0,85.4 286.2,86.8 287.4,88.3 288.6,89.8 289.8,91.2 291.0,92.6 292.2,94.0 293.4,95.2 294.6,96.3 295.8,97.2 297.0,98.0 298.2,98.6 299.5,98.9 300.7,98.9 301.9,98.7 303.1,98.3 304.3,97.5 305.5,96.5 306.7,95.1 307.9,93.5 309.1,91.6 310.3,89.5 311.5,87.1 312.8,84.6 314.0,81.8 315.2,78.8 316.4,75.7 317.6,72.6 318.8,69.3 320.0,66.0" stroke-width="1.8"/>
<path d="M30 195 H330" stroke-width="1.2"/>
<g stroke-width="1"><path d="M44 195 V199"/><path d="M78 195 V199"/><path d="M112 195 V199"/><path d="M146 195 V199"/><path d="M180 195 V199"/><path d="M214 195 V199"/><path d="M248 195 V199"/><path d="M282 195 V199"/><path d="M316 195 V199"/></g>
<path d="M112 195 V139" stroke-width="3"/>
<path d="M214 195 V167" stroke-width="3"/>
</g>
<g fill="currentColor">
<circle cx="112" cy="139" r="4"/><circle cx="214" cy="167" r="4"/>
</g>
<g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
<text x="30" y="14">the signal, over one second</text>
<text x="30" y="128">its spectrum: amplitude at each frequency</text>
<text x="120" y="143">1.0</text><text x="222" y="171">0.5</text>
<g text-anchor="middle"><text x="44" y="212">0</text><text x="78" y="212">1</text><text x="112" y="212">2</text><text x="146" y="212">3</text><text x="180" y="212">4</text><text x="214" y="212">5</text><text x="248" y="212">6</text><text x="282" y="212">7</text><text x="316" y="212">8</text><text x="180" y="228">frequency (Hz)</text></g>
</g>
</svg>
<figcaption>The same information twice. The top trace is one second of sin(2π·2t) + 0.5 sin(2π·5t). The bottom plot says the same thing in two numbers: amplitude 1 at 2 Hz and amplitude 0.5 at 5 Hz.</figcaption>
</figure>

Your ear does this decomposition physically. Different positions along the cochlea respond to different frequencies, so a chord arrives at the brain already separated into notes. An audio equalizer shows the same thing as a row of bouncing bars.

For sampled data the claim is not an approximation or a limit. A list of $N$ numbers is exactly a sum of $N$ sampled sinusoids, and finding the recipe is a matter of solving for $N$ coordinates in a new basis. That is the discrete Fourier transform, and most of this chapter is about it.

### Why sinusoids and not some other shape

You could decompose signals into square waves, or triangles, or wavelets, and all of those are done. Sinusoids are special for one reason: they keep their shape when shifted in time.

Delay a square wave and you get a different function that is not a multiple of the original. Delay a sinusoid and you get a sinusoid of the same frequency, only with a different phase. Now consider the systems that signals pass through. A system is **linear** if scaling or adding inputs scales or adds the outputs, and **time-invariant** if delaying the input just delays the output by the same amount. Such a system is called a **linear time-invariant (LTI) system**. Echoes, blurs, moving averages, room acoustics, electrical filters and a convolutional layer before its nonlinearity are all LTI.

An LTI system cannot create new frequencies. Put a sinusoid in and the same frequency comes out, with only its amplitude and phase changed. So if you know the spectrum of the input, the output's spectrum is found by adjusting each frequency independently, one multiplication per frequency. In the language of [eigenvectors](./linear-algebra#eigenvalues-and-eigenvectors), sinusoids are the eigenvectors of every LTI system at once, and the Fourier transform is the change to the basis in which all of those systems are diagonal. The precise version of this statement is the convolution theorem, derived later in this chapter.

```python
# A 3-point moving average is LTI. Feed it a sinusoid: the output is a sinusoid of the same frequency.
n_ma = np.arange(240)
x_ma = np.cos(2 * np.pi * 7 * n_ma / 240 + 0.3)        # exactly 7 cycles, so wrap-around is seamless
y_ma = (x_ma + np.roll(x_ma, 1) + np.roll(x_ma, 2)) / 3

# The output is a combination of cos and sin at that one frequency and nothing else.
basis_ma = np.column_stack([np.cos(2 * np.pi * 7 * n_ma / 240), np.sin(2 * np.pi * 7 * n_ma / 240)])
coef_ma, *_ = np.linalg.lstsq(basis_ma, y_ma, rcond=None)
assert np.allclose(basis_ma @ coef_ma, y_ma)
assert np.hypot(*coef_ma) < 1.0                        # the amplitude shrank: averaging smooths
```

There is one wrinkle. A delayed cosine is not a multiple of the original cosine. It is a mix of a cosine and a sine. To get a wave whose delayed copy is literally a constant times itself, you need to bundle the cosine and the sine into a single object. That object is a complex exponential, and it is the only reason complex numbers appear in this subject.

## Complex numbers, in exactly the amount needed

### The complex plane

A **complex number** is a pair of real numbers $(a, b)$ written $z = a + bi$, where $i$ is a symbol with the rule $i^2 = -1$. The number $a$ is the **real part** and $b$ is the **imaginary part**. Add and multiply them like ordinary algebraic expressions, replacing $i^2$ by $-1$ whenever it appears:

$$
(1 + 2i)(3 + i) = 3 + i + 6i + 2i^2 = 3 + 7i - 2 = 1 + 7i
$$

Draw $z = a + bi$ as the point $(a, b)$ in a plane, the **complex plane**. Like any point in a plane, it can also be described by its distance from the origin and its angle from the positive horizontal axis:

- the **magnitude** $\lvert z \rvert = \sqrt{a^2 + b^2}$,
- the **angle** (or argument) $\theta$, with $a = \lvert z \rvert \cos\theta$ and $b = \lvert z \rvert \sin\theta$.

So $z = \lvert z \rvert(\cos\theta + i \sin\theta)$. The **complex conjugate** $\bar z = a - bi$ is the mirror image across the horizontal axis: same magnitude, opposite angle. Multiplying a number by its conjugate gives $z \bar z = a^2 + b^2 = \lvert z \rvert^2$.

### Multiplication is rotation

Multiply two complex numbers of magnitude 1, at angles $\alpha$ and $\beta$:

$$
(\cos\alpha + i\sin\alpha)(\cos\beta + i\sin\beta) = (\cos\alpha\cos\beta - \sin\alpha\sin\beta) + i(\sin\alpha\cos\beta + \cos\alpha\sin\beta)
$$

The two brackets on the right are the angle-addition formulas from trigonometry, so the product is $\cos(\alpha + \beta) + i \sin(\alpha + \beta)$. The angles added. With general magnitudes, the magnitudes multiply. That is the whole geometric meaning of complex multiplication:

> Multiplying by $z$ scales by $\lvert z \rvert$ and rotates by the angle of $z$.

Multiplying by $i$ (magnitude 1, angle 90 degrees) is a quarter turn. Doing it twice is a half turn, which is multiplication by $-1$. That is what $i^2 = -1$ means geometrically, and it is why nothing mysterious is going on: a complex number is a compact way to write "a rotation and a scaling of the plane".

### Euler's formula

Because multiplying unit-magnitude numbers adds their angles, the function $g(\theta) = \cos\theta + i \sin\theta$ satisfies $g(\alpha) g(\beta) = g(\alpha + \beta)$ and $g(0) = 1$. Turning addition into multiplication is the defining behavior of an exponential, $b^{\alpha} b^{\beta} = b^{\alpha + \beta}$. So $g$ is an exponential with some base, and the only question is which one. Differentiate:

$$
g'(\theta) = -\sin\theta + i\cos\theta = i(\cos\theta + i \sin\theta) = i\, g(\theta)
$$

A function whose derivative is a constant $c$ times itself, starting from 1, is $e^{c\theta}$. Here $c = i$, which gives **Euler's formula**:

$$
e^{i\theta} = \cos\theta + i \sin\theta
$$

Read it as a definition of what a complex exponent means, justified by the fact that it obeys every rule exponents obey. $e^{i\theta}$ is the point on the unit circle at angle $\theta$ (in radians). There is a second way to see it. Compound interest gives $e^{c} = \lim (1 + c/n)^n$. With $c = i\theta$, each factor $1 + i\theta/n$ is a tiny step at right angles to the horizontal axis, which is a rotation by almost exactly $\theta/n$. Doing $n$ of them rotates by $\theta$ in total.

Three consequences get used constantly:

- Any complex number is $z = r e^{i\theta}$ with $r = \lvert z \rvert$. Multiplication is $r_1 e^{i\theta_1} \cdot r_2 e^{i\theta_2} = r_1 r_2 e^{i(\theta_1 + \theta_2)}$.
- The conjugate of $e^{i\theta}$ is $e^{-i\theta}$, and it is also the reciprocal: $e^{i\theta} e^{-i\theta} = 1$.
- Cosine and sine are the two halves of a complex exponential:

$$
\cos\theta = \frac{e^{i\theta} + e^{-i\theta}}{2}, \qquad \sin\theta = \frac{e^{i\theta} - e^{-i\theta}}{2i}
$$

The **complex exponential** signal $e^{i 2\pi f t}$ is a point going around the unit circle $f$ times per second, counterclockwise. Its real part is a cosine and its imaginary part is a sine. Delay it by $\tau$ and you get $e^{i 2\pi f (t - \tau)} = e^{-i 2\pi f \tau} \cdot e^{i 2\pi f t}$: the original times a constant. This is the shape that a time shift only rescales. A real cosine is the sum of two of these, one going counterclockwise (frequency $+f$) and one going clockwise (frequency $-f$), whose imaginary parts cancel. That is all a **negative frequency** is: rotation the other way.

```python
z = 3 + 4j
assert abs(z) == 5.0 and z * z.conjugate() == 25
assert (1 + 2j) * (3 + 1j) == 1 + 7j

# Multiplying multiplies magnitudes and adds angles.
z1, z2 = 2 * np.exp(1j * 0.5), 3 * np.exp(1j * 1.1)
assert np.isclose(abs(z1 * z2), 6.0) and np.isclose(np.angle(z1 * z2), 1.6)

# Euler's formula, and its most famous special case.
theta = 0.7
assert np.isclose(np.exp(1j * theta), np.cos(theta) + 1j * np.sin(theta))
assert np.isclose(np.exp(1j * np.pi), -1)

# Many tiny perpendicular steps make a rotation.
assert np.isclose((1 + 1j * theta / 1_000_000) ** 1_000_000, np.exp(1j * theta), atol=1e-6)

# A delayed complex exponential is a constant times the original. A delayed cosine is not.
spin = np.exp(2j * np.pi * 5 * t_demo)
delayed = np.exp(2j * np.pi * 5 * (t_demo - 0.03))
assert np.allclose(delayed / spin, np.exp(-2j * np.pi * 5 * 0.03))
ratio = np.cos(2 * np.pi * 5 * (t_demo - 0.03))[1:6] / np.cos(2 * np.pi * 5 * t_demo)[1:6]
assert np.ptp(ratio) > 0.01
```

### Roots of unity

An **$N$-th root of unity** is a complex number $z$ with $z^N = 1$. Since raising to the $N$-th power multiplies the angle by $N$ and the magnitude must stay 1, the solutions are the points on the unit circle whose angle times $N$ is a whole number of turns. There are exactly $N$ of them, evenly spaced:

$$
\omega^k \quad \text{for } k = 0, 1, \ldots, N-1, \qquad \text{where } \omega = e^{2\pi i / N}
$$

<figure>
<svg viewBox="0 0 340 290" width="340" role="img" aria-label="The unit circle in the complex plane with eight evenly spaced dots, the eighth roots of unity, starting at 1 and stepping 45 degrees counterclockwise.">
<g fill="none" stroke="currentColor">
<path d="M40 150 H300 M170 30 V270" stroke-width="1" opacity="0.4"/>
<circle cx="170" cy="150" r="95" stroke-width="1.5"/>
<path d="M170 150 L237.2 82.8" stroke-width="1.5"/>
<path d="M200 150 A30 30 0 0 0 191.2 128.8" stroke-width="1.2"/>
</g>
<g fill="currentColor"><circle cx="265.0" cy="150.0" r="4"/><circle cx="237.2" cy="82.8" r="4"/><circle cx="170.0" cy="55.0" r="4"/><circle cx="102.8" cy="82.8" r="4"/><circle cx="75.0" cy="150.0" r="4"/><circle cx="102.8" cy="217.2" r="4"/><circle cx="170.0" cy="245.0" r="4"/><circle cx="237.2" cy="217.2" r="4"/></g>
<g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
<text x="273" y="144">ω⁰ = 1</text>
<text x="245" y="79">ω¹</text>
<text x="176" y="47">ω² = i</text>
<text x="95" y="79" text-anchor="end">ω³</text>
<text x="67" y="144" text-anchor="end">ω⁴ = −1</text>
<text x="95" y="231" text-anchor="end">ω⁵</text>
<text x="176" y="263">ω⁶ = −i</text>
<text x="245" y="231">ω⁷</text>
<text x="206" y="140">45°</text>
</g>
</svg>
<figcaption>The eight 8th roots of unity. Multiplying by ω steps one dot counterclockwise. Opposite dots are negatives of each other (ω⁵ = −ω¹), and squaring every dot lands on the four 4th roots of unity, each hit twice. The FFT is built on those two facts.</figcaption>
</figure>

Four properties carry the rest of the chapter.

1. **They wrap around.** $\omega^N = 1$, so $\omega^{k + N} = \omega^k$. Exponents only matter modulo $N$.
2. **They sum to zero.** The $N$ points are balanced around the origin, so $\sum_{k=0}^{N-1} \omega^k = 0$ for $N > 1$. Algebraically it is a geometric series: $\frac{1 - \omega^N}{1 - \omega} = 0$. The same holds if you step around the circle 2, 3 or any $m$ dots at a time, as long as $m$ is not a multiple of $N$.
3. **Opposite points are negatives** (for even $N$): $\omega^{k + N/2} = -\omega^k$, because $\omega^{N/2} = e^{i\pi} = -1$.
4. **Squaring halves the set** (for even $N$): the squares of the $N$-th roots are the $(N/2)$-th roots, each produced twice, since $(\omega^k)^2$ and $(\omega^{k+N/2})^2$ are equal.

Property 2 is why the Fourier basis is orthogonal. Properties 3 and 4 are why the FFT is fast.

```python
def roots_of_unity(N):
    return np.exp(2j * np.pi * np.arange(N) / N)

w8 = roots_of_unity(8)
assert np.allclose(w8 ** 8, 1)                                    # each is an 8th root of 1
assert np.isclose(w8.sum(), 0)                                    # balanced around the origin
assert np.isclose((w8 ** 3).sum(), 0) and np.isclose((w8 ** 8).sum(), 8)
assert np.allclose(w8[4:], -w8[:4])                               # opposite points are negatives
assert np.allclose(w8[:4] ** 2, roots_of_unity(4))                # squares are the 4th roots...
assert np.allclose(w8[4:] ** 2, roots_of_unity(4))                # ...each hit twice
```

## Fourier series: periodic functions

Before the discrete transform, the original idea, briefly. Take a function of continuous time that repeats with period $T$. The sinusoids that also repeat every $T$ are the ones with a whole number of cycles per period, at frequencies $k/T$ for $k = 0, 1, 2, \ldots$ These are called **harmonics** of the fundamental frequency $1/T$. A **Fourier series** is the expansion of a periodic function as a sum of harmonics:

$$
x(t) = \frac{a_0}{2} + \sum_{k=1}^{\infty} \left[ a_k \cos\frac{2\pi k t}{T} + b_k \sin\frac{2\pi k t}{T} \right]
$$

### Orthogonality gives the coefficients

How do you find $a_k$ and $b_k$? Define an inner product between two functions of period $T$ as the integral of their product over one period. It plays the role the [dot product](./linear-algebra#the-dot-product) plays for vectors: a sum of coordinate-by-coordinate products, with the "coordinates" now being the values at each instant. Under this inner product, different harmonics are **orthogonal**:

$$
\int_0^T \sin\frac{2\pi k t}{T} \, \sin\frac{2\pi m t}{T} \, dt = \begin{cases} T/2 & k = m \\ 0 & k \ne m \end{cases}
$$

and the same holds for cosines, with every sine orthogonal to every cosine. The reason is that a product of two sinusoids is a sum of two sinusoids, at the sum and difference frequencies, and a sinusoid with a whole number of cycles integrates to zero over a period. Only when $k = m$ does the difference frequency become zero, leaving a constant.

Orthogonality makes extracting a coefficient easy, exactly as with an orthogonal basis of vectors. Take the inner product of both sides of the series with $\sin(2\pi m t/T)$. Every term on the right dies except the one with $b_m$, leaving

$$
b_m = \frac{2}{T} \int_0^T x(t) \sin\frac{2\pi m t}{T} \, dt, \qquad a_m = \frac{2}{T} \int_0^T x(t) \cos\frac{2\pi m t}{T} \, dt
$$

Each coefficient is a projection: it measures how much of that harmonic is present in $x$ by correlating $x$ against it. No system of equations has to be solved, and the coefficient of one harmonic does not depend on which other harmonics you include.

### Worked example: the square wave

Take the square wave with period $2\pi$ that is $+1$ on $(0, \pi)$ and $-1$ on $(\pi, 2\pi)$. It is an odd function, so every cosine coefficient is zero. For the sines, the two half-periods contribute equally:

$$
b_k = \frac{2}{2\pi} \cdot 2\int_0^{\pi} \sin(kt)\, dt = \frac{2}{\pi} \cdot \frac{1 - \cos(k\pi)}{k} = \begin{cases} \dfrac{4}{\pi k} & k \text{ odd} \\ 0 & k \text{ even} \end{cases}
$$

So

$$
\operatorname{square}(t) = \frac{4}{\pi}\left( \sin t + \frac{\sin 3t}{3} + \frac{\sin 5t}{5} + \cdots \right)
$$

Three things to read off this result.

- **Only odd harmonics appear.** The square wave has a half-wave symmetry (the second half is the negative of the first) that even harmonics do not have.
- **The coefficients decay slowly, like $1/k$.** Sharp jumps need a lot of high frequency. A smoother function has faster-decaying coefficients. This link between smoothness and spectral decay is general, and it comes back in leakage, in JPEG and in the spectral bias of neural networks.
- **The partial sums overshoot the jump.** Add more terms and the fit improves everywhere except in a shrinking neighborhood of the discontinuity, where the sum overshoots by about 9 percent of the jump no matter how many terms are used. This is the **Gibbs phenomenon**. The overshoot gets narrower but not shorter.

```python
def square_wave_partial_sum(t, n_terms):
    k = 2 * np.arange(n_terms) + 1                                  # odd harmonics 1, 3, 5, ...
    return (4 / np.pi) * (np.sin(np.outer(t, k)) / k).sum(axis=1)

t_sq = np.linspace(0, 2 * np.pi, 20000, endpoint=False)
square = np.sign(np.sin(t_sq))

def sine_coefficient(x, t, k):
    return 2 * np.mean(x * np.sin(k * t))                           # (2/T) * integral over one period

# Orthogonality of harmonics, numerically.
assert abs(np.mean(np.sin(2 * t_sq) * np.sin(3 * t_sq))) < 1e-12
assert np.isclose(np.mean(np.sin(3 * t_sq) ** 2), 0.5)

# The coefficients are inner products, and they match 4 / (pi k) for odd k and 0 for even k.
assert np.isclose(sine_coefficient(square, t_sq, 1), 4 / np.pi, atol=1e-3)
assert np.isclose(sine_coefficient(square, t_sq, 3), 4 / (3 * np.pi), atol=1e-3)
assert abs(sine_coefficient(square, t_sq, 2)) < 1e-9

# More terms means a smaller average error, but the overshoot at the jump stays near 9% of the jump of 2.
err = [np.mean((square_wave_partial_sum(t_sq, m) - square) ** 2) for m in (1, 5, 25, 125)]
assert all(a > b for a, b in zip(err, err[1:]))
for m in (25, 125):
    assert 1.17 < square_wave_partial_sum(t_sq, m).max() < 1.19
```

## The DFT is a change of basis

Computers hold samples, not functions. From here on a signal is a vector $x = (x_0, x_1, \ldots, x_{N-1})$ of $N$ numbers, and all sums are finite.

### The Fourier basis

The usual way to read $x$ is in the standard basis: $x_n$ is the amount of "a spike at position $n$". The Fourier basis is a different set of $N$ vectors. For each $k = 0, \ldots, N-1$, let $e_k$ be the complex exponential that completes exactly $k$ cycles over the $N$ samples:

$$
e_k[n] = e^{2\pi i k n / N} = \omega^{kn}, \qquad n = 0, \ldots, N-1
$$

Its entries are roots of unity: $e_k$ starts at 1 and steps $k$ dots around the circle per sample.

These $N$ vectors are orthogonal. For complex vectors the inner product conjugates one side, $\langle u, v \rangle = \sum_n u_n \overline{v_n}$, so that $\langle v, v \rangle = \sum_n \lvert v_n \rvert^2$ is a real squared length. Then

$$
\langle e_k, e_m \rangle = \sum_{n=0}^{N-1} \omega^{kn} \, \omega^{-mn} = \sum_{n=0}^{N-1} \omega^{(k-m)n} = \begin{cases} N & k = m \\ 0 & k \ne m \end{cases}
$$

by property 2 of the roots of unity: stepping around the circle $k - m$ dots at a time visits a balanced set of points, which sums to zero, unless $k = m$ and every term is 1. This is the discrete version of the orthogonality of harmonics.

$N$ orthogonal non-zero vectors in an $N$-dimensional space are a basis ([Linear algebra for ML](./linear-algebra#span-independence-rank) covers why). So every $x \in \mathbb{C}^N$ is a unique combination of the $e_k$, and the coefficient of each is a projection.

### The forward and inverse transforms

The **discrete Fourier transform (DFT)** of $x$ is the vector $X$ of inner products of $x$ with each basis vector:

$$
X_k = \langle x, e_k \rangle = \sum_{n=0}^{N-1} x_n \, e^{-2\pi i k n / N}, \qquad k = 0, \ldots, N-1
$$

The minus sign in the exponent is the conjugate from the inner product. The **inverse DFT** rebuilds $x$ from its coordinates. Because each basis vector has squared length $N$ and not 1, a factor $1/N$ appears:

$$
x_n = \frac{1}{N} \sum_{k=0}^{N-1} X_k \, e^{2\pi i k n / N}
$$

The inverse formula is the one to read first. It says: $x$ is a sum of $N$ complex exponentials, and $X_k / N$ is the (complex) amount of the one with $k$ cycles. The forward formula says how to find that amount: correlate $x$ against that exponential.

In matrix form, $X = F x$ where $F_{kn} = \omega^{-kn}$. Orthogonality says $F^{H} F = N I$, where $F^H$ is the conjugate transpose, so $F^{-1} = \frac{1}{N} F^{H}$. The scaled matrix $F / \sqrt{N}$ is **unitary**, the complex counterpart of an [orthogonal matrix](./linear-algebra#orthogonal-matrices): a rigid rotation of $\mathbb{C}^N$ that preserves lengths and angles. (The placement of the $1/N$ is a convention. The one above matches NumPy and most software. Some texts put $1/\sqrt{N}$ on both transforms.)

```python
def dft_matrix(N):
    n = np.arange(N)
    return np.exp(-2j * np.pi * np.outer(n, n) / N)       # F[k, n] = omega^(-k n)

def dft_naive(x):
    """DFT straight from the definition. O(N^2) time and memory."""
    x = np.asarray(x, dtype=complex)
    return dft_matrix(len(x)) @ x

def idft_naive(X):
    X = np.asarray(X, dtype=complex)
    return dft_matrix(len(X)).conj() @ X / len(X)

F8 = dft_matrix(8)
assert np.allclose(F8.conj().T @ F8, 8 * np.eye(8))       # orthogonal columns, squared length N

rng = np.random.default_rng(0)
x_rand = rng.standard_normal(16) + 1j * rng.standard_normal(16)
assert np.allclose(dft_naive(x_rand), np.fft.fft(x_rand))
assert np.allclose(idft_naive(dft_naive(x_rand)), x_rand)
```

### A 4-point DFT by hand

Let $x = (1, 2, 3, 4)$. With $N = 4$ the multiplier is $e^{-2\pi i/4} = -i$, a quarter turn clockwise, so $X_k = \sum_n x_n (-i)^{kn}$. The powers of $-i$ cycle through $1, -i, -1, i$.

| $k$ | multipliers $(-i)^{kn}$ for $n = 0, 1, 2, 3$ | $X_k$ |
|---|---|---|
| 0 | $1, 1, 1, 1$ | $1 + 2 + 3 + 4 = 10$ |
| 1 | $1, -i, -1, i$ | $1 - 2i - 3 + 4i = -2 + 2i$ |
| 2 | $1, -1, 1, -1$ | $1 - 2 + 3 - 4 = -2$ |
| 3 | $1, i, -1, -i$ | $1 + 2i - 3 - 4i = -2 - 2i$ |

Reading the result:

- $X_0 = 10$ is the sum of the samples. Divided by $N$ it is the mean, 2.5. Bin 0 is always the constant (DC) component.
- $X_2 = -2$ is the correlation with the fastest possible wave, $(1, -1, 1, -1)$.
- $X_1$ and $X_3$ are complex conjugates of each other. That is forced by the input being real, as shown below.

Check the inverse at $n = 0$: $(10 + (-2 + 2i) + (-2) + (-2 - 2i))/4 = 4/4 = 1 = x_0$.

A second example shows a pure tone. Let $x = (1, 0, -1, 0)$, which is $\cos(2\pi n/4)$, one cycle in four samples. Then $X = (0, 2, 0, 2)$: the cosine splits into equal halves at bin 1 (one cycle counterclockwise) and bin 3 (which, as explained next, is one cycle clockwise).

```python
assert np.allclose(dft_naive([1, 2, 3, 4]), [10, -2 + 2j, -2, -2 - 2j])
assert np.allclose(dft_naive([1, 0, -1, 0]), [0, 2, 0, 2])
```

### What each bin means

Each output index $k$ is called a **bin**. Bin $k$ holds the coefficient of the exponential with $k$ cycles per $N$ samples, a frequency of $k/N$ cycles per sample. If the samples were taken at a **sampling rate** of $f_s$ samples per second, that is

$$
f_k = \frac{k}{N} f_s \ \text{Hz}
$$

The spacing between bins is $f_s / N$, which equals $1/(\text{duration of the recording})$. To tell apart two frequencies 1 Hz apart you must listen for about a second. No algorithm gets around this, and it returns below as the uncertainty principle.

**The top half of the bins are negative frequencies.** Since $\omega^N = 1$, the exponential with $k$ cycles and the one with $k - N$ cycles have identical samples: $e^{2\pi i k n/N} = e^{2\pi i (k - N) n / N}$. So bin $N - 1$ is the same as "bin $-1$", one cycle clockwise. The convention is to read bins $0$ to $N/2$ as positive frequencies and bins above $N/2$ as the negative frequencies $k - N$. `np.fft.fftfreq` returns exactly this labeling.

**The Nyquist bin.** For even $N$, bin $N/2$ is the vector $e^{i\pi n} = (1, -1, 1, -1, \ldots)$, half a cycle per sample. It is the fastest oscillation a sampled signal can show, because a sample-to-sample sign flip is as rapid as change gets. The frequency $f_s/2$ is called the **Nyquist frequency**.

**Real input gives conjugate symmetry.** If every $x_n$ is real, conjugating the definition of $X_k$ flips the sign of the exponent and nothing else, so

$$
X_{N-k} = \overline{X_k}
$$

The negative-frequency half is the mirror image of the positive half and carries no new information. This is why `np.fft.rfft` returns only bins $0$ to $N/2$ for real input. It is also bookkeeping that had to work out: $N$ real numbers in, and $N/2 + 1$ complex bins out of which bins 0 and $N/2$ are real, which is $N$ real numbers again.

**Magnitude and phase.** Write $X_k = \lvert X_k \rvert e^{i\phi_k}$. The magnitude says how much of frequency $k$ is present and the phase says how that component is shifted in time. For a real sinusoid with a whole number $k_0$ of cycles, $x_n = A\cos(2\pi k_0 n/N + \phi)$, the cosine's two exponential halves land in two bins:

$$
X_{k_0} = \frac{AN}{2} e^{i\phi}, \qquad X_{N - k_0} = \frac{AN}{2} e^{-i\phi}
$$

so the amplitude is $2\lvert X_{k_0} \rvert / N$ and the phase is the angle of $X_{k_0}$. A plot of $\lvert X_k \rvert^2$ against frequency is called a **power spectrum**. Most analysis looks only at magnitudes, but the phases hold the information about where things happen: shifting a signal by $m$ samples (circularly) multiplies $X_k$ by $e^{-2\pi i k m/N}$, which changes every phase and no magnitude. That is the eigenvector property from the start of the chapter, now as a formula.

**Parseval's theorem.** A unitary change of basis preserves length, so with the $1/N$ convention

$$
\sum_{n=0}^{N-1} \lvert x_n \rvert^2 = \frac{1}{N} \sum_{k=0}^{N-1} \lvert X_k \rvert^2
$$

Energy can be counted in either domain. For $x = (1, 2, 3, 4)$: $1 + 4 + 9 + 16 = 30$, and $(100 + 8 + 4 + 8)/4 = 30$.

```python
N = 64
n = np.arange(N)
x_tone = 3.0 * np.cos(2 * np.pi * 5 * n / N + 0.8)      # amplitude 3, 5 cycles, phase 0.8
X_tone = dft_naive(x_tone)

# Only bins 5 and N - 5 are non-zero, and they give back amplitude and phase.
assert np.allclose(np.delete(X_tone, [5, N - 5]), 0)
assert np.isclose(2 * abs(X_tone[5]) / N, 3.0) and np.isclose(np.angle(X_tone[5]), 0.8)

# Real input: X[N - k] is the conjugate of X[k], so rfft keeps only bins 0..N/2.
x_real = rng.standard_normal(N)
X_real = dft_naive(x_real)
assert np.allclose(X_real[1:][::-1], X_real[1:].conj())
assert np.allclose(np.fft.rfft(x_real), X_real[: N // 2 + 1])

# Bin labels: 0, 1, ..., N/2 - 1, then -N/2, ..., -1 (in cycles per sample), or in Hz given a rate.
assert np.allclose(np.fft.fftfreq(8) * 8, [0, 1, 2, 3, -4, -3, -2, -1])
assert np.fft.fftfreq(1024, d=1 / 8000)[100] == 781.25

# A circular shift changes phases only.
X_shift = dft_naive(np.roll(x_real, 3))
assert np.allclose(X_shift, X_real * np.exp(-2j * np.pi * n * 3 / N))
assert np.allclose(abs(X_shift), abs(X_real))

# Parseval.
assert np.isclose(np.sum(x_real ** 2), np.sum(abs(X_real) ** 2) / N)
```

The DFT quietly assumes one thing: the basis vectors are periodic with period $N$, so the DFT treats $x$ as one period of a signal that repeats forever. Position $N$ is position 0 again. Most surprises with the DFT (wrap-around in convolution, leakage) come from this assumption.

## The fast Fourier transform

### Why the definition is slow

Computing $X = Fx$ from the definition is a dense matrix-vector product: $N$ outputs, each a sum of $N$ terms, so $N^2$ complex multiplications. For one second of audio at 44,100 samples per second that is about $2 \times 10^9$ multiplications. For a 16-megapixel image treated as one long vector it is hopeless.

But $F$ is nothing like a general matrix. It has only $N$ distinct entries (the roots of unity), arranged with a great deal of symmetry. A **fast Fourier transform** is any algorithm that exploits that structure to compute the exact same DFT in $O(N \log N)$ operations. The classic one, for $N$ a power of two, is the radix-2 algorithm published by James Cooley and John Tukey in 1965.

### The even/odd split

Assume $N$ is even. Split the sum for $X_k$ into the even-indexed samples $x_{2m}$ and the odd-indexed samples $x_{2m+1}$:

$$
X_k = \sum_{m=0}^{N/2-1} x_{2m} \, e^{-2\pi i k (2m)/N} + \sum_{m=0}^{N/2-1} x_{2m+1} \, e^{-2\pi i k (2m+1)/N}
$$

In the first sum, $e^{-2\pi i k (2m)/N} = e^{-2\pi i k m/(N/2)}$. That is the kernel of a DFT of size $N/2$ (this is property 4: squaring the $N$-th roots gives the $(N/2)$-th roots). The second sum is the same after pulling out a factor $e^{-2\pi i k/N}$. So if $E$ is the size-$N/2$ DFT of the even samples and $O$ is the size-$N/2$ DFT of the odd samples,

$$
X_k = E_k + e^{-2\pi i k/N} \, O_k
$$

$E$ and $O$ only have $N/2$ entries, but they are periodic with period $N/2$, so the formula still makes sense for $k \ge N/2$. Put $k + N/2$ in place of $k$: $E$ and $O$ do not change, and the factor in front picks up $e^{-i\pi} = -1$ (property 3: opposite roots are negatives). Therefore, for $k = 0, \ldots, N/2 - 1$:

$$
\begin{aligned}
X_k &= E_k + e^{-2\pi i k/N} \, O_k \\
X_{k + N/2} &= E_k - e^{-2\pi i k/N} \, O_k
\end{aligned}
$$

The factors $e^{-2\pi i k/N}$ are called **twiddle factors**, and this pair of equations is called a **butterfly**: one multiplication produces two outputs. Two half-size DFTs plus $N/2$ multiplications and $N$ additions give the full-size DFT.

For $x = (1, 2, 3, 4)$: the evens $(1, 3)$ have DFT $E = (4, -2)$ and the odds $(2, 4)$ have DFT $O = (6, -2)$. The twiddles are $1$ and $-i$. So $X_0 = 4 + 6 = 10$, $X_2 = 4 - 6 = -2$, $X_1 = -2 + (-i)(-2) = -2 + 2i$ and $X_3 = -2 - 2i$, matching the table above.

<figure>
<svg viewBox="0 0 360 250" width="360" role="img" aria-label="A binary tree. The root holds eight samples x0 to x7. Each node splits into its even-position and odd-position entries, down to single samples, which end in the order x0 x4 x2 x6 x1 x5 x3 x7.">
<g fill="none" stroke="currentColor" stroke-width="1.4"><rect x="85.0" y="22" width="190" height="24" rx="4"/><rect x="40.0" y="82" width="100" height="24" rx="4"/><rect x="220.0" y="82" width="100" height="24" rx="4"/><rect x="17.0" y="142" width="56" height="24" rx="4"/><rect x="107.0" y="142" width="56" height="24" rx="4"/><rect x="197.0" y="142" width="56" height="24" rx="4"/><rect x="287.0" y="142" width="56" height="24" rx="4"/><rect x="7.5" y="202" width="30" height="24" rx="4"/><rect x="52.5" y="202" width="30" height="24" rx="4"/><rect x="97.5" y="202" width="30" height="24" rx="4"/><rect x="142.5" y="202" width="30" height="24" rx="4"/><rect x="187.5" y="202" width="30" height="24" rx="4"/><rect x="232.5" y="202" width="30" height="24" rx="4"/><rect x="277.5" y="202" width="30" height="24" rx="4"/><rect x="322.5" y="202" width="30" height="24" rx="4"/></g>
<g fill="none" stroke="currentColor" stroke-width="1" opacity="0.6"><path d="M180 46 L90 82"/><path d="M180 46 L270 82"/><path d="M90 106 L45 142"/><path d="M90 106 L135 142"/><path d="M270 106 L225 142"/><path d="M270 106 L315 142"/><path d="M45 166 L22.5 202"/><path d="M45 166 L67.5 202"/><path d="M135 166 L112.5 202"/><path d="M135 166 L157.5 202"/><path d="M225 166 L202.5 202"/><path d="M225 166 L247.5 202"/><path d="M315 166 L292.5 202"/><path d="M315 166 L337.5 202"/></g>
<g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle"><text x="180" y="38">x₀ x₁ x₂ x₃ x₄ x₅ x₆ x₇</text><text x="90" y="98">x₀ x₂ x₄ x₆</text><text x="270" y="98">x₁ x₃ x₅ x₇</text><text x="45" y="158">x₀ x₄</text><text x="135" y="158">x₂ x₆</text><text x="225" y="158">x₁ x₅</text><text x="315" y="158">x₃ x₇</text><text x="22.5" y="218">x₀</text><text x="67.5" y="218">x₄</text><text x="112.5" y="218">x₂</text><text x="157.5" y="218">x₆</text><text x="202.5" y="218">x₁</text><text x="247.5" y="218">x₅</text><text x="292.5" y="218">x₃</text><text x="337.5" y="218">x₇</text>
<text x="112" y="68" text-anchor="end">even positions</text>
<text x="248" y="68" text-anchor="start">odd positions</text>
<text x="180" y="244">leaves: indices 0 4 2 6 1 5 3 7 (bit-reversed order)</text>
</g>
</svg>
<figcaption>The FFT's recursion on 8 samples. Each level splits every block into its even-position and odd-position entries, and on the way back up combines two half-size transforms with one pass of work proportional to the block size. There are log₂ 8 = 3 levels, and each level touches all 8 values once.</figcaption>
</figure>

### The running time

Apply the split recursively until the pieces have size 1 (the DFT of one number is itself). If $T(N)$ is the work for size $N$,

$$
T(N) = 2\,T(N/2) + O(N), \qquad T(1) = O(1)
$$

This is the same recurrence as merge sort ([Sorting](../dsa/sorting)). There are $\log_2 N$ levels of recursion and every level does $O(N)$ work in total, so $T(N) = O(N \log N)$. The [master theorem](./discrete-math#method-3-the-master-theorem) gives the same answer with $a = 2$, $b = 2$ and $f(N) = N$.

For $N = 2^{20}$ (about a million), $N^2$ is about $10^{12}$ while $N \log_2 N$ is about $2 \times 10^7$: a factor of 50,000. That gap is the difference between a spectrum analyzer that runs in real time on a phone and one that does not run at all.

```python
def fft_recursive(x):
    """Radix-2 FFT. len(x) must be a power of two. O(N log N) time, O(N) extra space."""
    x = np.asarray(x, dtype=complex)
    N = len(x)
    if N == 1:
        return x.copy()
    if N % 2:
        raise ValueError("length must be a power of two")
    even = fft_recursive(x[0::2])
    odd = fft_recursive(x[1::2])
    twiddled = np.exp(-2j * np.pi * np.arange(N // 2) / N) * odd
    return np.concatenate([even + twiddled, even - twiddled])

def ifft_recursive(X):
    """Inverse via the forward transform: conjugate, transform, conjugate, divide by N."""
    X = np.asarray(X, dtype=complex)
    return fft_recursive(X.conj()).conj() / len(X)

assert np.allclose(fft_recursive([1, 2, 3, 4]), [10, -2 + 2j, -2, -2 - 2j])
for size in (1, 2, 8, 64, 1024):
    v = rng.standard_normal(size) + 1j * rng.standard_normal(size)
    assert np.allclose(fft_recursive(v), np.fft.fft(v))
    assert np.allclose(ifft_recursive(fft_recursive(v)), v)
assert np.allclose(fft_recursive(x_rand), dft_naive(x_rand))

def fft_multiplications(N):
    """Twiddle multiplications done by fft_recursive: T(N) = 2 T(N/2) + N/2."""
    return 0 if N == 1 else 2 * fft_multiplications(N // 2) + N // 2

assert fft_multiplications(1024) == 1024 * 10 // 2       # (N/2) log2 N = 5,120, against N^2 = 1,048,576
```

The inverse needs no new algorithm. The inverse formula is the forward formula with the sign of the exponent flipped and a $1/N$ in front, and flipping the sign of the exponent is the same as conjugating the input and the output.

### The iterative version and bit reversal

Follow the recursion all the way down and look at the order of the leaves in the figure: $x_0, x_4, x_2, x_6, x_1, x_5, x_3, x_7$. The first split sorts by the lowest bit of the index (even or odd), the second by the next bit, and so on. So the leaf order is the indices sorted by their bits read backwards: index $3 = 011_2$ ends up at position $110_2 = 6$. This is called **bit-reversed order**.

That observation removes the recursion. Permute the input into bit-reversed order once, then run the butterflies bottom-up: combine adjacent pairs into size-2 transforms, adjacent size-2 blocks into size-4 transforms, and so on for $\log_2 N$ passes. Each butterfly reads two entries and writes two entries, so the transform can run **in place** with $O(1)$ extra memory. Production libraries are elaborations of this loop, with precomputed twiddles, larger radices and cache-aware ordering.

```python
def bit_reversed_indices(N):
    bits = N.bit_length() - 1
    return [int(format(i, "b").zfill(bits)[::-1], 2) if bits else 0 for i in range(N)]

assert bit_reversed_indices(8) == [0, 4, 2, 6, 1, 5, 3, 7]

def fft_iterative(x):
    """Bottom-up radix-2 FFT: bit-reverse, then log2(N) passes of butterflies."""
    N = len(x)
    a = np.asarray(x, dtype=complex)[bit_reversed_indices(N)]
    size = 2
    while size <= N:
        half = size // 2
        twiddles = np.exp(-2j * np.pi * np.arange(half) / size)
        blocks = a.reshape(-1, size)                       # every block of this size, side by side
        top, bottom = blocks[:, :half], blocks[:, half:] * twiddles
        a = np.concatenate([top + bottom, top - bottom], axis=1).ravel()
        size *= 2
    return a

for size in (1, 2, 16, 256):
    v = rng.standard_normal(size) + 1j * rng.standard_normal(size)
    assert np.allclose(fft_iterative(v), np.fft.fft(v))
```

Sizes that are not powers of two are handled too. The same splitting idea works with any small factor (split into 3 or 5 interleaved pieces), and for awkward sizes such as large primes, Bluestein's algorithm rewrites the DFT as a convolution that a power-of-two FFT can compute. Libraries such as the one behind `np.fft` are $O(N \log N)$ for every $N$, though sizes with only small prime factors are fastest.

## Convolution and the convolution theorem

### Convolution

The **convolution** of two sequences $x$ and $h$ is the sequence

$$
(x * h)_n = \sum_{m} x_m \, h_{n - m}
$$

There are two helpful readings. In the first, every sample $x_m$ launches a scaled copy of $h$ starting at position $m$, and the output is the sum of all the copies. If $h$ is an echo pattern, you get every sample echoed. In the second, $h$ is flipped and slid along $x$, and each output is a weighted sum of nearby inputs. A 3-point moving average is convolution with $h = (\tfrac13, \tfrac13, \tfrac13)$.

Every LTI system is a convolution with some $h$, called its **impulse response** (it is what comes out when a single spike goes in). And multiplying two polynomials convolves their coefficient lists, because the coefficient of $t^n$ in the product collects every pair of terms whose exponents add up to $n$. The convolution in a [CNN layer](../deep-learning/architectures#the-convolution-operation) is the same sliding weighted sum without the flip, which is technically cross-correlation. The flip does not matter when the weights are learned.

Computed directly, convolving a length-$N$ signal with a length-$K$ kernel costs $O(NK)$.

### The theorem, derived for the circular case

The DFT treats signals as periodic, so the natural convolution for it wraps around. The **circular convolution** of two length-$N$ vectors takes indices modulo $N$:

$$
y_n = \sum_{m=0}^{N-1} x_m \, h_{(n - m) \bmod N}
$$

Take the DFT of $y$ and swap the order of the two sums:

$$
Y_k = \sum_{n} \sum_{m} x_m \, h_{(n-m) \bmod N} \, \omega^{-kn} = \sum_{m} x_m \, \omega^{-km} \sum_{n} h_{(n-m) \bmod N} \, \omega^{-k(n-m)}
$$

where $\omega^{-kn}$ was split as $\omega^{-km} \omega^{-k(n-m)}$. In the inner sum, as $n$ runs over a full period so does $n - m$, and because $\omega^{-k(\cdot)}$ is also periodic with period $N$, the inner sum is just $H_k$, the same for every $m$. What remains outside is $X_k$. Hence the **convolution theorem**:

$$
Y_k = X_k \, H_k
$$

Circular convolution in the time domain is entry-by-entry multiplication in the frequency domain. All the mixing between positions disappears, and each frequency is handled on its own. The numbers $H_k$ are called the **frequency response** of the system: $\lvert H_k \rvert$ is the gain applied to frequency $k$ and the angle of $H_k$ is the phase shift.

This is the eigenvector statement made exact. Circular convolution with $h$ is multiplication by an $N \times N$ matrix $C$ whose entry $(n, m)$ is $h_{(n-m) \bmod N}$ (each column is the previous one shifted down by one, called a **circulant matrix**). The theorem says $C e_k = H_k e_k$ for every Fourier basis vector: the $e_k$ are eigenvectors of every circulant matrix, with the DFT of $h$ as the eigenvalues. The DFT [diagonalizes](./linear-algebra#diagonalization-changing-to-the-eigenvector-basis) all of them at once.

It also gives an algorithm. To convolve, transform both inputs, multiply bin by bin, and transform back: three FFTs and $N$ multiplications, $O(N \log N)$ in total, regardless of how long the kernel is.

```python
def circular_convolve_direct(x, h):
    """Circular convolution from the definition. O(N^2)."""
    N = len(x)
    return np.array([sum(x[m] * h[(n - m) % N] for m in range(N)) for n in range(N)])

def circular_convolve_fft(x, h):
    return ifft_recursive(fft_recursive(x) * fft_recursive(h))

x_c, h_c = rng.standard_normal(32), rng.standard_normal(32)
assert np.allclose(circular_convolve_fft(x_c, h_c), circular_convolve_direct(x_c, h_c))

# The Fourier vectors are eigenvectors of the circulant matrix, with eigenvalues H[k].
C = np.array([[h_c[(row - col) % 32] for col in range(32)] for row in range(32)])
assert np.allclose(C @ x_c, circular_convolve_direct(x_c, h_c))
H_c = np.fft.fft(h_c)
for k in (0, 1, 7, 31):
    e_k = np.exp(2j * np.pi * k * np.arange(32) / 32)
    assert np.allclose(C @ e_k, H_c[k] * e_k)
```

### Linear versus circular, and zero-padding

Ordinary (**linear**) convolution does not wrap. Convolving sequences of lengths $L$ and $M$ gives $L + M - 1$ outputs. If you use length-$N$ DFTs with $N$ smaller than that, the tail of the true result wraps around and adds onto the start, which is a wrong answer.

The fix is to make room. Append zeros to both inputs up to a length $N \ge L + M - 1$, which is called **zero-padding**. Then nothing reaches the end, nothing wraps, and the circular convolution equals the linear one. With a radix-2 FFT, round $N$ up to the next power of two.

### Application: multiplying polynomials and big integers

Multiply $A(t) = 1 + 2t + 3t^2$ by $B(t) = 4 + 5t$. The schoolbook method multiplies every term by every term and collects: $4 + 13t + 22t^2 + 15t^3$. That is the linear convolution of $(1, 2, 3)$ with $(4, 5)$, and for two polynomials with $n$ coefficients each it costs $O(n^2)$.

The FFT method has a second interpretation worth knowing. The DFT of a coefficient list is the list of values of the polynomial at the $N$ roots of unity, since $X_k = \sum_n x_n (\omega^{-k})^n = A(\omega^{-k})$. A polynomial of degree less than $N$ is determined by its values at $N$ points, and multiplying two polynomials multiplies their values point by point. So the algorithm is: evaluate both polynomials at the roots of unity (two FFTs), multiply the values, and interpolate back to coefficients (one inverse FFT). The roots of unity are the special set of points at which evaluation and interpolation are both fast.

A big integer is a polynomial evaluated at its base: $123 = 3 + 2 \cdot 10 + 1 \cdot 10^2$. So multiply the digit lists as polynomials, then propagate the carries.

```python
def next_power_of_two(n):
    p = 1
    while p < n:
        p *= 2
    return p

def poly_multiply_schoolbook(a, b):
    """Coefficient lists, lowest degree first. O(len(a) * len(b))."""
    out = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            out[i + j] += ai * bj
    return out

def poly_multiply_fft(a, b):
    """Integer coefficient lists, lowest degree first. O(n log n) for n = len(a) + len(b)."""
    out_len = len(a) + len(b) - 1
    size = next_power_of_two(out_len)                      # zero-pad so nothing wraps around
    fa = fft_recursive(np.concatenate([a, np.zeros(size - len(a))]))
    fb = fft_recursive(np.concatenate([b, np.zeros(size - len(b))]))
    product = ifft_recursive(fa * fb).real
    return [int(round(c)) for c in product[:out_len]]

assert poly_multiply_fft([1, 2, 3], [4, 5]) == [4, 13, 22, 15]

# Without padding, the last coefficient wraps around onto the first: 4 + 15 = 19.
assert np.allclose(circular_convolve_direct([1, 2, 3], [4, 5, 0]), [19, 13, 22])

def big_multiply(x, y):
    """Multiply two non-negative integers through their decimal digits."""
    a = [int(d) for d in str(x)[::-1]]                     # least significant digit first
    b = [int(d) for d in str(y)[::-1]]
    digits, carry = [], 0
    for c in poly_multiply_fft(a, b):
        carry += c
        digits.append(carry % 10)
        carry //= 10
    while carry:
        digits.append(carry % 10)
        carry //= 10
    return int("".join(map(str, reversed(digits))))

def test_fft_multiplication_matches_schoolbook():
    import random
    r = random.Random(1)
    for _ in range(20):
        a = [r.randint(-50, 50) for _ in range(r.randint(1, 40))]
        b = [r.randint(-50, 50) for _ in range(r.randint(1, 40))]
        assert poly_multiply_fft(a, b) == poly_multiply_schoolbook(a, b)
    assert big_multiply(123, 45) == 5535
    for _ in range(5):
        x, y = r.getrandbits(1000), r.getrandbits(900)     # about 300 decimal digits each
        assert big_multiply(x, y) == x * y
```

The floating-point FFT returns coefficients that are only approximately integers, and the rounding step recovers them as long as the accumulated error stays below one half. Each coefficient here is a sum of up to $n$ digit products of at most 81, so the values and the rounding error both grow with $n$. For very long numbers, exact implementations either use smaller digits with careful error bounds or replace the complex roots of unity by roots of unity modulo a prime, where all arithmetic is exact. That variant is the number-theoretic transform, and the modular arithmetic it needs is in [Number theory and cryptography](./number-theory-and-cryptography). Big-number libraries switch to FFT-style multiplication only for very large operands, because for small ones the schoolbook loop has a far smaller constant.

### Application: filtering

A **filter** is a system that changes the balance of frequencies in a signal. By the convolution theorem any LTI filter is described by its frequency response $H_k$, so the most direct way to build one is to choose $H$ and multiply.

A **low-pass filter** keeps low frequencies and removes high ones. The bluntest version transforms the signal, sets every bin above a cutoff to zero and transforms back. Remember to zero the matching negative-frequency bins as well, or the output will not be real.

```python
def lowpass_ideal(x, cutoff_bin):
    """Zero every bin whose frequency is above cutoff_bin (in cycles per record)."""
    N = len(x)
    X = np.fft.fft(x)
    k = np.arange(N)
    X[np.minimum(k, N - k) > cutoff_bin] = 0               # min(k, N - k) is the bin's absolute frequency
    return np.fft.ifft(X).real

n256 = np.arange(256)
slow = np.sin(2 * np.pi * 3 * n256 / 256)
fast = 0.5 * np.sin(2 * np.pi * 60 * n256 / 256)
assert np.allclose(lowpass_ideal(slow + fast, 10), slow)   # the fast component is removed exactly
```

For a signal made of clean tones this is perfect. For a signal with edges it has an ugly side effect:

```python
step = ((n256 >= 64) & (n256 < 192)).astype(float)         # 0, then 1, then 0
blunt = lowpass_ideal(step, 20)
assert blunt.max() > 1.08 and blunt.min() < -0.08          # ripples overshoot both levels by about 9%

# A smooth roll-off in frequency removes the ripples, at the cost of a less sharp cutoff.
k_abs = np.minimum(n256, 256 - n256)
gentle = np.fft.ifft(np.fft.fft(step) * np.exp(-0.5 * (k_abs / 8.0) ** 2)).real
assert gentle.max() <= 1 + 1e-9 and gentle.min() >= -1e-9
```

The output of the blunt filter oscillates near each edge and overshoots it. This is called **ringing**, and it is the Gibbs phenomenon again. Here is why it happens. Zeroing bins multiplies the spectrum by a rectangle (1 up to the cutoff, 0 after). By the convolution theorem, read in the other direction, multiplying spectra is convolving in time with the inverse transform of that rectangle. The inverse transform of a rectangle is a sinc-shaped function, $\sin(u)/u$: a central peak with ripples on both sides that alternate in sign and die away slowly. Every edge in the signal gets smeared into a copy of those ripples.

The general rule is that a sharp edge in one domain means slowly decaying ripples in the other. A frequency response that rolls off smoothly (the Gaussian above, or the gradual slopes of practical filter designs) corresponds to a compact kernel without large negative lobes, so it does not ring, but it lets through some of what is just above the cutoff and dims some of what is just below. Filter design is the craft of trading sharpness in frequency against compactness and ringing in time.

## Sampling and aliasing

### What sampling throws away

A microphone signal is a function of continuous time. **Sampling** keeps its values at evenly spaced instants, $x_n = x(n / f_s)$, and discards everything in between. How much is lost?

Consider two complex exponentials whose frequencies differ by exactly the sampling rate, $f$ and $f + f_s$. At the sample times,

$$
e^{2\pi i (f + f_s) n / f_s} = e^{2\pi i f n/f_s} \cdot e^{2\pi i n} = e^{2\pi i f n / f_s}
$$

Their samples are identical. Between samples the faster one goes around the circle one extra time, and the samples never see it. So after sampling, the frequencies $f$, $f \pm f_s$, $f \pm 2f_s$ and so on are indistinguishable. Each such family is called a set of **aliases**, and the effect, where a frequency shows up as a different one after sampling, is called **aliasing**.

Out of each family, software reports the member closest to zero, the one in the band from $-f_s/2$ to $f_s/2$. For a real sinusoid the sign of the frequency is not visible, so the apparent frequency is the distance from $f$ to the nearest multiple of $f_s$. Frequencies "fold" back at the Nyquist frequency $f_s/2$: with $f_s = 10$ Hz, a 6 Hz tone looks like 4 Hz, a 9 Hz tone looks like 1 Hz, and an 11 Hz tone also looks like 1 Hz.

<figure>
<svg viewBox="0 0 340 205" width="340" role="img" aria-label="A fast 9 hertz sine wave drawn faintly, sampled at eleven evenly spaced dots. A slow dashed 1 hertz wave passes through every dot.">
<g fill="none" stroke="currentColor">
<path d="M20 80 H320" stroke-width="1" opacity="0.4"/>
<polyline points="20.0,80.0 20.8,72.3 21.5,64.7 22.2,57.4 23.0,50.5 23.8,44.3 24.5,38.7 25.2,34.0 26.0,30.2 26.8,27.4 27.5,25.7 28.2,25.0 29.0,25.4 29.8,26.9 30.5,29.5 31.2,33.1 32.0,37.6 32.8,43.0 33.5,49.1 34.2,55.8 35.0,63.0 35.8,70.5 36.5,78.3 37.2,86.0 38.0,93.7 38.8,101.0 39.5,108.0 40.2,114.4 41.0,120.1 41.8,125.0 42.5,129.0 43.2,132.0 44.0,134.0 44.8,134.9 45.5,134.8 46.2,133.5 47.0,131.1 47.8,127.8 48.5,123.5 49.2,118.3 50.0,112.3 50.8,105.7 51.5,98.6 52.2,91.2 53.0,83.5 53.8,75.7 54.5,68.0 55.2,60.6 56.0,53.5 56.8,47.0 57.5,41.1 58.2,36.0 59.0,31.8 59.8,28.6 60.5,26.3 61.2,25.2 62.0,25.1 62.7,26.1 63.5,28.3 64.2,31.4 65.0,35.5 65.8,40.5 66.5,46.3 67.2,52.7 68.0,59.8 68.8,67.2 69.5,74.8 70.2,82.6 71.0,90.3 71.8,97.8 72.5,105.0 73.2,111.6 74.0,117.7 74.8,122.9 75.5,127.3 76.2,130.8 77.0,133.3 77.8,134.7 78.5,135.0 79.2,134.2 80.0,132.3 80.8,129.4 81.5,125.5 82.2,120.7 83.0,115.1 83.8,108.7 84.5,101.8 85.2,94.5 86.0,86.9 86.8,79.1 87.5,71.4 88.2,63.8 89.0,56.6 89.8,49.8 90.5,43.6 91.2,38.2 92.0,33.6 92.8,29.9 93.5,27.2 94.2,25.5 95.0,25.0 95.8,25.5 96.5,27.2 97.2,29.9 98.0,33.6 98.8,38.2 99.5,43.6 100.2,49.8 101.0,56.6 101.8,63.8 102.5,71.4 103.3,79.1 104.0,86.9 104.7,94.5 105.5,101.8 106.2,108.7 107.0,115.1 107.8,120.7 108.5,125.5 109.2,129.4 110.0,132.3 110.8,134.2 111.5,135.0 112.2,134.7 113.0,133.3 113.8,130.8 114.5,127.3 115.2,122.9 116.0,117.7 116.8,111.6 117.5,105.0 118.2,97.8 119.0,90.3 119.8,82.6 120.5,74.8 121.2,67.2 122.0,59.8 122.8,52.7 123.5,46.3 124.2,40.5 125.0,35.5 125.8,31.4 126.5,28.3 127.2,26.1 128.0,25.1 128.8,25.2 129.5,26.3 130.2,28.6 131.0,31.8 131.8,36.0 132.5,41.1 133.2,47.0 134.0,53.5 134.8,60.6 135.5,68.0 136.2,75.7 137.0,83.5 137.8,91.2 138.5,98.6 139.2,105.7 140.0,112.3 140.8,118.3 141.5,123.5 142.2,127.8 143.0,131.1 143.8,133.5 144.5,134.8 145.2,134.9 146.0,134.0 146.8,132.0 147.5,129.0 148.2,125.0 149.0,120.1 149.8,114.4 150.5,108.0 151.2,101.0 152.0,93.7 152.8,86.0 153.5,78.3 154.2,70.5 155.0,63.0 155.8,55.8 156.5,49.1 157.2,43.0 158.0,37.6 158.8,33.1 159.5,29.5 160.2,26.9 161.0,25.4 161.8,25.0 162.5,25.7 163.2,27.4 164.0,30.2 164.8,34.0 165.5,38.7 166.2,44.3 167.0,50.5 167.8,57.4 168.5,64.7 169.2,72.3 170.0,80.0 170.7,87.7 171.5,95.3 172.2,102.6 173.0,109.5 173.8,115.7 174.5,121.3 175.2,126.0 176.0,129.8 176.8,132.6 177.5,134.3 178.2,135.0 179.0,134.6 179.8,133.1 180.5,130.5 181.2,126.9 182.0,122.4 182.8,117.0 183.5,110.9 184.2,104.2 185.0,97.0 185.8,89.5 186.5,81.7 187.2,74.0 188.0,66.3 188.8,59.0 189.5,52.0 190.2,45.6 191.0,39.9 191.8,35.0 192.5,31.0 193.2,28.0 194.0,26.0 194.8,25.1 195.5,25.2 196.2,26.5 197.0,28.9 197.8,32.2 198.5,36.5 199.2,41.7 200.0,47.7 200.8,54.3 201.5,61.4 202.2,68.8 203.0,76.5 203.8,84.3 204.5,92.0 205.3,99.4 206.0,106.5 206.8,113.0 207.5,118.9 208.2,124.0 209.0,128.2 209.7,131.4 210.5,133.7 211.2,134.8 212.0,134.9 212.8,133.9 213.5,131.7 214.2,128.6 215.0,124.5 215.8,119.5 216.5,113.7 217.2,107.3 218.0,100.2 218.8,92.8 219.5,85.2 220.2,77.4 221.0,69.7 221.8,62.2 222.5,55.0 223.2,48.4 224.0,42.3 224.8,37.1 225.5,32.7 226.2,29.2 227.0,26.7 227.8,25.3 228.5,25.0 229.2,25.8 230.0,27.7 230.8,30.6 231.5,34.5 232.2,39.3 233.0,44.9 233.8,51.3 234.5,58.2 235.2,65.5 236.0,73.1 236.8,80.9 237.5,88.6 238.2,96.2 239.0,103.4 239.8,110.2 240.5,116.4 241.2,121.8 242.0,126.4 242.8,130.1 243.5,132.8 244.3,134.5 245.0,135.0 245.7,134.5 246.5,132.8 247.2,130.1 248.0,126.4 248.8,121.8 249.5,116.4 250.2,110.2 251.0,103.4 251.8,96.2 252.5,88.6 253.2,80.9 254.0,73.1 254.8,65.5 255.5,58.2 256.2,51.3 257.0,44.9 257.8,39.3 258.5,34.5 259.2,30.6 260.0,27.7 260.8,25.8 261.5,25.0 262.2,25.3 263.0,26.7 263.8,29.2 264.5,32.7 265.2,37.1 266.0,42.3 266.8,48.4 267.5,55.0 268.2,62.2 269.0,69.7 269.8,77.4 270.5,85.2 271.2,92.8 272.0,100.2 272.8,107.3 273.5,113.7 274.2,119.5 275.0,124.5 275.8,128.6 276.5,131.7 277.2,133.9 278.0,134.9 278.8,134.8 279.5,133.7 280.2,131.4 281.0,128.2 281.8,124.0 282.5,118.9 283.2,113.0 284.0,106.5 284.8,99.4 285.5,92.0 286.2,84.3 287.0,76.5 287.8,68.8 288.5,61.4 289.2,54.3 290.0,47.7 290.8,41.7 291.5,36.5 292.2,32.2 293.0,28.9 293.8,26.5 294.5,25.2 295.2,25.1 296.0,26.0 296.8,28.0 297.5,31.0 298.2,35.0 299.0,39.9 299.8,45.6 300.5,52.0 301.2,59.0 302.0,66.3 302.8,74.0 303.5,81.7 304.2,89.5 305.0,97.0 305.8,104.2 306.5,110.9 307.2,117.0 308.0,122.4 308.8,126.9 309.5,130.5 310.2,133.1 311.0,134.6 311.8,135.0 312.5,134.3 313.2,132.6 314.0,129.8 314.8,126.0 315.5,121.3 316.2,115.7 317.0,109.5 317.8,102.6 318.5,95.3 319.2,87.7 320.0,80.0" stroke-width="1.2" opacity="0.45"/>
<polyline points="20.0,80.0 23.0,83.5 26.0,86.9 29.0,90.3 32.0,93.7 35.0,97.0 38.0,100.2 41.0,103.4 44.0,106.5 47.0,109.5 50.0,112.3 53.0,115.1 56.0,117.7 59.0,120.1 62.0,122.4 65.0,124.5 68.0,126.4 71.0,128.2 74.0,129.8 77.0,131.1 80.0,132.3 83.0,133.3 86.0,134.0 89.0,134.6 92.0,134.9 95.0,135.0 98.0,134.9 101.0,134.6 104.0,134.0 107.0,133.3 110.0,132.3 113.0,131.1 116.0,129.8 119.0,128.2 122.0,126.4 125.0,124.5 128.0,122.4 131.0,120.1 134.0,117.7 137.0,115.1 140.0,112.3 143.0,109.5 146.0,106.5 149.0,103.4 152.0,100.2 155.0,97.0 158.0,93.7 161.0,90.3 164.0,86.9 167.0,83.5 170.0,80.0 173.0,76.5 176.0,73.1 179.0,69.7 182.0,66.3 185.0,63.0 188.0,59.8 191.0,56.6 194.0,53.5 197.0,50.5 200.0,47.7 203.0,44.9 206.0,42.3 209.0,39.9 212.0,37.6 215.0,35.5 218.0,33.6 221.0,31.8 224.0,30.2 227.0,28.9 230.0,27.7 233.0,26.7 236.0,26.0 239.0,25.4 242.0,25.1 245.0,25.0 248.0,25.1 251.0,25.4 254.0,26.0 257.0,26.7 260.0,27.7 263.0,28.9 266.0,30.2 269.0,31.8 272.0,33.6 275.0,35.5 278.0,37.6 281.0,39.9 284.0,42.3 287.0,44.9 290.0,47.7 293.0,50.5 296.0,53.5 299.0,56.6 302.0,59.8 305.0,63.0 308.0,66.3 311.0,69.7 314.0,73.1 317.0,76.5 320.0,80.0" stroke-width="2" stroke-dasharray="6 4"/>
<path d="M20 160 H50" stroke-width="1.2" opacity="0.45"/>
<path d="M20 177 H50" stroke-width="2" stroke-dasharray="6 4"/>
</g>
<g fill="currentColor"><circle cx="20.0" cy="80.0" r="4"/><circle cx="50.0" cy="112.3" r="4"/><circle cx="80.0" cy="132.3" r="4"/><circle cx="110.0" cy="132.3" r="4"/><circle cx="140.0" cy="112.3" r="4"/><circle cx="170.0" cy="80.0" r="4"/><circle cx="200.0" cy="47.7" r="4"/><circle cx="230.0" cy="27.7" r="4"/><circle cx="260.0" cy="27.7" r="4"/><circle cx="290.0" cy="47.7" r="4"/><circle cx="320.0" cy="80.0" r="4"/><circle cx="35" cy="194" r="4"/></g>
<g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
<text x="58" y="164">the real signal: a 9 Hz sine</text>
<text x="58" y="181">what the samples trace: a 1 Hz wave</text>
<text x="58" y="198">samples, 10 per second</text>
</g>
</svg>
<figcaption>One second of a 9 Hz sine sampled 10 times per second. Every sample also lies on a 1 Hz wave (flipped upside down), and nothing in the samples can tell the two apart.</figcaption>
</figure>

```python
fs_alias = 10.0
ts = np.arange(20) / fs_alias                              # two seconds of samples at 10 Hz
nine_hz = np.sin(2 * np.pi * 9 * ts)

# Sample for sample, the 9 Hz sine is a 1 Hz sine flipped in sign (9 Hz is an alias of -1 Hz).
assert np.allclose(nine_hz, -np.sin(2 * np.pi * 1 * ts))

# So its spectrum peaks at 1 Hz.
freqs_alias = np.fft.rfftfreq(len(ts), d=1 / fs_alias)
assert freqs_alias[np.argmax(abs(np.fft.rfft(nine_hz)))] == 1.0

def apparent_frequency(f, fs):
    """Frequency a real sinusoid at f Hz appears to have after sampling at fs Hz."""
    f = f % fs
    return min(f, fs - f)

assert [apparent_frequency(f, 10.0) for f in (1, 4, 6, 9, 11, 26)] == [1, 4, 4, 1, 1, 4]
```

You have seen aliasing. Wagon wheels in films appear to turn slowly backwards because the camera samples 24 times a second and the spokes advance almost one full spacing between frames. Fine stripes on a shirt turn into broad wavy bands (moiré) on a screen because the pixel grid samples the stripes too coarsely.

### The sampling theorem

If aliasing merges $f$ with $f \pm f_s$, the cure is to make sure only one member of each family can be present. A signal is **band-limited** to $B$ if it contains no frequencies at or above $B$. The **sampling theorem** (Nyquist and Shannon) says:

> A signal band-limited to $B$ Hz is completely determined by its samples taken at any rate $f_s > 2B$.

The intuition is the folding picture. The signal's frequencies all lie strictly between $-B$ and $B$. If $f_s > 2B$, that whole band fits inside $(-f_s/2, f_s/2)$, so no two frequencies in the signal are aliases of each other, and the samples pin down the amount of each one. Nothing was lost, and the continuous signal can be rebuilt exactly (in principle, by placing a sinc function at each sample and adding them up). "Completely determined" is a strong claim: the infinitely many values between the samples are forced by the samples plus the knowledge that nothing wiggles faster than $B$.

Roughly speaking you need more than two samples per cycle of the fastest component. Human hearing reaches about 20 kHz, which is why CD audio uses 44.1 kHz.

### Anti-alias filtering

Real signals are not politely band-limited, and once aliasing has happened it cannot be undone, because the samples of the alias are literally the same numbers as the samples of a legitimate low frequency. So the order of operations matters: **remove the frequencies above the new Nyquist frequency first, then sample.** The low-pass filter that does this is called an **anti-aliasing filter**. An analog one sits in front of every analog-to-digital converter, and a digital one belongs in front of every downsampling step.

```python
# A record with two tones: 10 cycles and 100 cycles. Keep every second sample (256 -> 128 samples).
two_tones = np.sin(2 * np.pi * 10 * n256 / 256) + np.sin(2 * np.pi * 100 * n256 / 256)

naive = abs(np.fft.rfft(two_tones[::2]))                   # new Nyquist bin is 64, so 100 folds to 128 - 100 = 28
assert np.isclose(naive[10], 64) and np.isclose(naive[28], 64)

filtered = abs(np.fft.rfft(lowpass_ideal(two_tones, 63)[::2]))
assert np.isclose(filtered[10], 64) and filtered[28] < 1e-9    # no phantom tone
```

### Stride and pooling in CNNs are downsampling

A convolution with stride 2, or a 2 by 2 max pool, keeps one output for every two positions. That is downsampling a feature map by 2, and feature maps are full of high frequencies (edges, textures, the output of ReLU). No anti-aliasing filter is applied by default, so the high frequencies fold into low ones.

The visible symptom is that the network is not as shift-invariant as convolution suggests. Shift the input by one pixel and the subsampling grid lands on different values, and the outputs can change a great deal. The extreme case is a signal at the Nyquist frequency:

```python
def downsample_by_2(x, blur_first):
    if blur_first:
        x = (np.roll(x, 1) + 2 * x + np.roll(x, -1)) / 4   # small low-pass filter, weights 1/4, 1/2, 1/4
    return x[::2]

stripes = (-1.0) ** np.arange(16)                          # +1, -1, +1, -1, ...
shifted_stripes = np.roll(stripes, 1)                      # the same pattern moved by one pixel

# Without a filter, a one-pixel shift flips the whole output from +1 to -1.
assert np.all(downsample_by_2(stripes, False) == 1) and np.all(downsample_by_2(shifted_stripes, False) == -1)
# With a blur first, the unrepresentable frequency is removed and the output no longer depends on the shift.
assert np.allclose(downsample_by_2(stripes, True), 0) and np.allclose(downsample_by_2(shifted_stripes, True), 0)
```

Richard Zhang's 2019 paper (in Further reading) showed that inserting exactly this kind of small blur before each subsampling step makes standard image classifiers more consistent under shifts and also somewhat more accurate. The same reasoning explains why image libraries offer "antialias" options when shrinking images, and why shrinking without them produces jagged edges and moiré. [CNNs, detection and segmentation](../computer-vision/cnns-detection-and-segmentation#images-and-filters) covers the filters themselves.

## Leakage and windows

### A non-integer number of cycles smears

The clean pictures so far, where a sinusoid lands in a single pair of bins, used tones with a whole number of cycles in the record. That is the exception. A recorded tone has whatever frequency it has, and usually falls between bins.

The DFT assumes its input repeats with period $N$. If the record holds 8.5 cycles, then where the end of the record meets its own beginning there is a jump. The signal the DFT "sees" is a sinusoid with a discontinuity once per period, and discontinuities have slowly decaying spectra (the lesson of the square wave). The energy of the single tone spreads over all bins. This is called **spectral leakage**.

Another way to say the same thing: recording for a finite time is multiplying the endless signal by a rectangle that is 1 during the recording and 0 outside. Multiplication in time is convolution in frequency (the convolution theorem works in both directions), so the true spectrum, a sharp spike, gets convolved with the transform of the rectangle, which is a sinc with slowly decaying side lobes. When the tone has a whole number of cycles, the bin centers happen to fall exactly on the zeros of that sinc and the smearing is invisible. Otherwise they land on the side lobes.

Leakage matters because a strong tone's side lobes can bury a weak tone many bins away.

### What a window does

A **window** is a function that is multiplied into the record before the transform and tapers smoothly to zero at both ends. It removes the jump at the wrap-around point. The most common is the **Hann window**, one period of a raised cosine:

$$
w_n = \frac12 - \frac12 \cos\frac{2\pi n}{N}
$$

The window's transform replaces the sinc as the shape that every spectral line gets smeared into. Good windows have side lobes that are much lower and fall off much faster. The price is a wider central peak. The rectangular window's main lobe is 2 bins wide and its highest side lobe is only about 13 dB below the peak, while the Hann window's main lobe is 4 bins wide with its highest side lobe about 31 dB down. So windowing trades away some ability to separate two tones that are very close in frequency in exchange for a much better ability to see a weak tone next to a strong one. Other windows (Hamming, Blackman, Kaiser) pick different points on that tradeoff.

```python
n64 = np.arange(64)
hann = 0.5 - 0.5 * np.cos(2 * np.pi * n64 / 64)

whole_cycles = np.cos(2 * np.pi * 8 * n64 / 64)            # 8 cycles: fits the record exactly
split_cycles = np.cos(2 * np.pi * 8.5 * n64 / 64)          # 8.5 cycles: falls between bins 8 and 9

spec_whole = abs(np.fft.rfft(whole_cycles))
spec_split = abs(np.fft.rfft(split_cycles))
assert np.sum(spec_whole > 1e-9) == 1                      # one clean line at bin 8
assert np.all(spec_split > 0.3)                            # every one of the 33 bins has leaked energy

# With a Hann window, bins far from the tone are orders of magnitude quieter.
spec_split_hann = abs(np.fft.rfft(split_cycles * hann))
assert spec_split_hann[20] < spec_split[20] / 100
assert spec_split_hann[30] < spec_split[30] / 1000

# The price: even a perfectly fitting tone now occupies three bins (7, 8, 9) instead of one.
spec_whole_hann = abs(np.fft.rfft(whole_cycles * hann))
assert np.allclose(spec_whole_hann[7:10], [8, 16, 8]) and np.sum(spec_whole_hann > 1e-9) == 3
```

### Resolution in time versus resolution in frequency

The bin spacing is $f_s/N$, the reciprocal of the record's duration. To separate two tones $\Delta f$ apart you need a record of about $1/\Delta f$ seconds, and a window widens that further. Appending zeros to a record before transforming it does give more bins, but they only interpolate the same smeared spectrum more finely. Zero-padding adds no information and does not separate tones that the original record could not.

So a long record gives fine frequency resolution but says nothing about when, within the record, anything happened. A short record localizes events in time but has coarse bins. You cannot have both, and this is not a limitation of the DFT. It is a fact about waves, made precise at the end of this chapter.

## Spectrograms and the short-time Fourier transform

### Frequency content that changes over time

Speech and music are not stationary. A spoken word is a sequence of different sounds, and the DFT of the whole recording tells you which frequencies occurred but hides when (that information is tangled up in the phases). The standard remedy is the **short-time Fourier transform (STFT)**:

1. Cut the signal into short overlapping **frames** (for speech, typically 20 to 30 milliseconds long, starting every 10 milliseconds or so). The step between frame starts is called the **hop**.
2. Multiply each frame by a window, to control leakage.
3. Take the DFT of each frame.

The result is a two-dimensional array indexed by frame (time) and bin (frequency). Its squared magnitude is called a **spectrogram**: a picture with time on one axis, frequency on the other, and brightness for energy. In a spectrogram of speech you can see the pitch of the voice as horizontal stripes and the vowels as broad bands that move.

The frame length is the time-frequency tradeoff made concrete. A 25 ms frame gives bins 40 Hz apart and blurs events closer than about 25 ms. A 100 ms frame gives 10 Hz bins and blurs events within 100 ms. Each cell of the spectrogram covers roughly a fixed area in the time-frequency plane, and you only choose its shape.

```python
def stft(x, frame_len, hop):
    """Short-time Fourier transform with a Hann window. Returns (n_frames, frame_len // 2 + 1) complex bins."""
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(frame_len) / frame_len)
    starts = range(0, len(x) - frame_len + 1, hop)
    frames = np.stack([x[s:s + frame_len] * window for s in starts])
    return np.fft.rfft(frames, axis=1)

fs_stft = 1000
t_stft = np.arange(2 * fs_stft) / fs_stft
# One second of a 50 Hz tone followed by one second of a 120 Hz tone.
two_notes = np.where(t_stft < 1.0, np.sin(2 * np.pi * 50 * t_stft), np.sin(2 * np.pi * 120 * t_stft))

spectrogram = abs(stft(two_notes, frame_len=200, hop=100)) ** 2
bin_hz = np.fft.rfftfreq(200, d=1 / fs_stft)               # bins 5 Hz apart
assert spectrogram.shape == (19, 101)
assert bin_hz[spectrogram[0].argmax()] == 50 and bin_hz[spectrogram[-1].argmax()] == 120

# The DFT of the whole recording shows both tones but cannot say which came first:
# playing the notes in the opposite order gives almost exactly the same magnitudes.
whole = abs(np.fft.rfft(two_notes))
reversed_order = abs(np.fft.rfft(np.where(t_stft < 1.0, np.sin(2 * np.pi * 120 * t_stft), np.sin(2 * np.pi * 50 * t_stft))))
assert np.allclose(whole, reversed_order, atol=1e-6)
```

### Mel filterbanks: the input to speech models

A raw spectrogram has too many frequency bins of the wrong kind for speech. Human pitch perception is roughly logarithmic: the step from 100 Hz to 200 Hz sounds as large as the step from 1,000 Hz to 2,000 Hz. The **mel scale** is a warping of the frequency axis that is close to linear below about 1 kHz and logarithmic above, with one common formula being $m = 2595 \log_{10}(1 + f/700)$.

A **mel filterbank** is a set of overlapping triangular weightings spaced evenly on the mel scale, so narrow at low frequencies and wide at high ones. Applying it to each frame of the power spectrogram (a matrix multiplication) pools a few hundred DFT bins into a few dozen mel bands. Taking the logarithm then compresses the huge dynamic range of loudness and gives a **log-mel spectrogram**. This array is the standard input to speech recognition and audio models. OpenAI's Whisper, for example, resamples audio to 16 kHz and computes an 80-channel log-mel spectrogram with 25 ms windows and a 10 ms hop. From there the model treats the audio like a sequence of 80-dimensional feature vectors, or equivalently like an image for a [convolutional front end](../deep-learning/architectures#where-cnns-stand).

```python
def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)

def mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)

def mel_filterbank(n_mels, n_fft, sample_rate):
    """Triangular filters evenly spaced in mel. Returns (n_mels, n_fft // 2 + 1) weights and the band edges in Hz."""
    bin_freqs = np.fft.rfftfreq(n_fft, d=1 / sample_rate)
    edges = mel_to_hz(np.linspace(0.0, hz_to_mel(sample_rate / 2), n_mels + 2))
    bank = np.zeros((n_mels, len(bin_freqs)))
    for m in range(n_mels):
        lo, mid, hi = edges[m], edges[m + 1], edges[m + 2]
        rising, falling = (bin_freqs - lo) / (mid - lo), (hi - bin_freqs) / (hi - mid)
        bank[m] = np.clip(np.minimum(rising, falling), 0.0, None)
    return bank, edges

assert np.isclose(hz_to_mel(1000.0), 1000.0, atol=0.1)     # the scale is anchored so 1000 Hz is 1000 mel
bank, band_edges = mel_filterbank(n_mels=40, n_fft=400, sample_rate=16000)   # 25 ms frames at 16 kHz
assert bank.shape == (40, 201) and (bank >= 0).all() and (bank.sum(axis=1) > 0).all()
assert np.all(np.diff(np.diff(band_edges)) > 0)            # bands get wider as frequency rises

rng_audio = np.random.default_rng(1)
power = abs(stft(rng_audio.standard_normal(16000), frame_len=400, hop=160)) ** 2   # one second, 10 ms hop
log_mel = np.log(power @ bank.T + 1e-10)
assert log_mel.shape == (98, 40)                           # about 100 frames per second, 40 numbers each
```

What speech models do with these features is in [Speech and audio models](../nlp/speech-and-audio).

## The continuous Fourier transform, briefly

Fourier series handle periodic functions of continuous time, and the DFT handles finite lists. For a function on the whole real line that does not repeat, let the period go to infinity. The harmonics crowd together into a continuum and the sum becomes an integral. The **Fourier transform** of $x(t)$ and its inverse are

$$
X(f) = \int_{-\infty}^{\infty} x(t) \, e^{-2\pi i f t} \, dt, \qquad x(t) = \int_{-\infty}^{\infty} X(f) \, e^{2\pi i f t} \, df
$$

Everything proved above has a continuous twin: $X(f)$ is the inner product of $x$ with a complex exponential, real signals have conjugate-symmetric spectra, shifts become phase factors, energy is preserved, and convolution becomes multiplication. The DFT is what you get by sampling in time (which makes the spectrum periodic) and keeping a finite record (which makes the spectrum discrete).

**The Gaussian is its own transform.** With this convention,

$$
x(t) = e^{-\pi t^2} \quad \Longleftrightarrow \quad X(f) = e^{-\pi f^2}
$$

The bell curve is the one familiar shape that looks the same in both domains: smooth and concentrated in time, smooth and concentrated in frequency. That is why Gaussian blurs do not ring.

**Squeezing one domain stretches the other.** Compress a signal in time by a factor $a$ and every oscillation in it gets $a$ times faster, so the spectrum spreads out by the same factor: $x(at)$ has transform $\frac{1}{\lvert a \rvert} X(f/a)$. A narrow Gaussian has a wide Gaussian spectrum, and the reverse.

**The uncertainty principle.** That scaling rule hints at a limit, and there is one. Measure the width of a signal in time by the standard deviation $\sigma_t$ of $\lvert x(t) \rvert^2$ treated as a distribution, and its width in frequency by the standard deviation $\sigma_f$ of $\lvert X(f) \rvert^2$. Then for every signal

$$
\sigma_t \, \sigma_f \ge \frac{1}{4\pi}
$$

with equality only for Gaussians. A signal cannot be sharply localized in both time and frequency. A click has a precise time and no particular pitch, and a pure tone has a precise pitch and no particular time. This is the theorem behind the bin spacing of $1/\text{duration}$, behind the main-lobe width of windows, and behind the fixed area of a spectrogram cell. The Heisenberg uncertainty principle of quantum mechanics is this same inequality, applied to a particle's position wave and its momentum wave, which are a Fourier transform pair.

```python
def continuous_ft(x, dt):
    """Approximate the Fourier integral by a Riemann sum, using the FFT. t = 0 must sit at index len(x) // 2."""
    X = dt * np.fft.fftshift(np.fft.fft(np.fft.ifftshift(x)))
    f = np.fft.fftshift(np.fft.fftfreq(len(x), d=dt))
    return f, X

def rms_width(axis, density):
    p = density / density.sum()
    mean = (axis * p).sum()
    return np.sqrt((((axis - mean) ** 2) * p).sum())

dt = 0.01
t_c = np.arange(-2000, 2000) * dt                           # -20 to 20
f_c, G = continuous_ft(np.exp(-np.pi * t_c ** 2), dt)
assert np.allclose(G, np.exp(-np.pi * f_c ** 2), atol=1e-9)  # the Gaussian transforms to itself

# Narrow in time means wide in frequency, and for Gaussians the product of widths sits exactly on the bound.
widths = []
for a in (0.5, 1.0, 3.0):
    g = np.exp(-np.pi * (a * t_c) ** 2)
    _, Ga = continuous_ft(g, dt)
    widths.append((rms_width(t_c, abs(g) ** 2), rms_width(f_c, abs(Ga) ** 2)))
    assert np.isclose(widths[-1][0] * widths[-1][1], 1 / (4 * np.pi), rtol=1e-6)
assert widths[0][0] > widths[1][0] > widths[2][0] and widths[0][1] < widths[1][1] < widths[2][1]

# Any other shape does worse. A triangle pulse:
triangle = np.clip(1 - abs(t_c), 0, None)
_, T_f = continuous_ft(triangle, dt)
assert rms_width(t_c, triangle ** 2) * rms_width(f_c, abs(T_f) ** 2) > 1.05 / (4 * np.pi)
```

## Fourier ideas in machine learning

### Positions as rotations

A transformer needs to know where each token sits. The original design adds [sinusoidal positional encodings](../llms/transformers#absolute-positions-added-to-the-embeddings): for a ladder of frequencies $\omega_j$, position $p$ contributes the pair $(\sin \omega_j p, \cos \omega_j p)$. In this chapter's language each pair is one complex number $e^{i\omega_j p}$, a point on the unit circle. The reason for sinusoids is the eigenvector property: moving from position $p$ to $p + k$ multiplies each of those numbers by $e^{i\omega_j k}$, a rotation that depends only on the offset $k$ and not on $p$. Relative position is a linear operation on the encoding, and the dot product between two positions' encodings depends only on how far apart they are.

The frequencies are spaced geometrically, from one radian per token down to one radian per ten thousand tokens. The fast ones separate neighbors and the slow ones separate distant regions, like the hands of a clock with many hands. [RoPE](../llms/transformers#rotary-position-embedding-rope) takes the idea literally: it rotates each pair of query and key coordinates by $\omega_j p$, so that the attention score depends on positions only through $p - q$. The derivation is in [Modern LLM architectures](../llms/modern-architectures#rope-derived).

```python
def sinusoidal_positions(n_positions, d_model, base=10000.0):
    freqs = base ** (-2 * np.arange(d_model // 2) / d_model)        # geometric ladder of frequencies
    angles = np.outer(np.arange(n_positions), freqs)
    return np.sin(angles), np.cos(angles), freqs

sin_p, cos_p, pe_freqs = sinusoidal_positions(50, 16)
as_complex = cos_p + 1j * sin_p                                     # each (sin, cos) pair is one e^{i w p}

# Shifting by k positions is a rotation that does not depend on the starting position.
k_shift = 7
assert np.allclose(as_complex[k_shift:], as_complex[:-k_shift] * np.exp(1j * pe_freqs * k_shift))

# So the dot product of two encodings depends only on the offset between them.
pe = np.concatenate([sin_p, cos_p], axis=1)
assert np.isclose(pe[3] @ pe[10], pe[30] @ pe[37])
assert np.isclose(pe[3] @ pe[10], np.cos(pe_freqs * 7).sum())
```

### Random Fourier features

A kernel that depends only on the difference of its inputs, $k(x, x') = \kappa(x - x')$, is a function of a shift, so it has a Fourier transform, and a theorem of Bochner says that for a valid kernel this transform is non-negative. After normalizing, it is a probability distribution over frequencies. The kernel is then the average of $\cos(\omega^\top (x - x'))$ over frequencies drawn from that distribution, and averaging over a finite random sample of frequencies gives an explicit finite feature map of cosines whose dot products approximate the kernel. For the RBF kernel the distribution is Gaussian, because a Gaussian transforms to a Gaussian, and a short length scale (narrow kernel) means a wide spread of frequencies. This is the **random Fourier features** method of Rahimi and Recht, described with its cost savings in [Gaussian processes](../ml/gaussian-processes#cost-and-approximations).

### Spectral bias and Fourier feature mappings

Standard networks trained by gradient descent fit the low-frequency parts of a target function first and the high-frequency parts much later, a tendency called **spectral bias** (Rahaman and coauthors, 2019). It is part of why networks generalize smoothly, and it is a nuisance when the target really has fine detail and the input is low-dimensional, such as a network mapping pixel coordinates $(u, v)$ to a color. Such a network produces blurry images.

The fix is to change the input. Pass the coordinates through sinusoids at many frequencies first, $\gamma(v) = (\cos(2\pi B v), \sin(2\pi B v))$, with the rows of $B$ either on a geometric ladder or drawn at random, and feed $\gamma(v)$ to the network. This is a **Fourier feature mapping** (Tancik and coauthors, 2020). It hands the network high-frequency building blocks so that it does not have to synthesize them, and the scale of $B$ sets the range of frequencies the network can learn easily. NeRF's positional encoding is this, and so, in effect, are a transformer's sinusoidal positions and the sinusoidal embedding of the timestep in diffusion models.

### Seasonality and Fourier features for time series

A seasonal pattern with period $m$ is a periodic function, so it has a Fourier series, and a smooth one needs only a few harmonics. Adding the columns $\sin(2\pi k t/m)$ and $\cos(2\pi k t/m)$ for $k = 1, \ldots, K$ to a regression lets a linear model fit any seasonal shape that $K$ harmonics can describe. This handles long or non-integer periods (365.25 days) and several periods at once, which seasonal differencing cannot, and it is the "Fourier features" option in the decision guide of [Time series](../ml/time-series#a-decision-guide). In the other direction, the power spectrum of a series, called a **periodogram**, is a quick way to find an unknown period: look for the peak.

```python
days = np.arange(140)
rng_ts = np.random.default_rng(2)
weekly = 10 + 3 * np.sin(2 * np.pi * days / 7) + np.cos(4 * np.pi * days / 7) + 0.5 * rng_ts.standard_normal(140)

periodogram = abs(np.fft.rfft(weekly - weekly.mean())) ** 2
peak_bin = periodogram.argmax()
assert len(days) / peak_bin == 7.0                                 # 20 cycles in 140 days: a weekly period

# Two harmonics of Fourier features recover the seasonal shape by least squares.
features = np.column_stack([np.ones(140)] + [fn(2 * np.pi * k * days / 7) for k in (1, 2) for fn in (np.sin, np.cos)])
weights, *_ = np.linalg.lstsq(features, weekly, rcond=None)
assert np.allclose(weights, [10, 3, 0, 0, 1], atol=0.25)
```

### FFT-based convolution

The convolution theorem turns an $O(NK)$ convolution into $O(N \log N)$, independent of the kernel size $K$. That wins when kernels are large: long audio filters, correlating a template against a long signal, big blurs, and the sums of independent random variables (the distribution of a sum is the convolution of the distributions). It loses for the 3 by 3 kernels typical of CNNs, where $K$ is 9 and the direct sum is cheaper than transforming, which is why deep learning libraries mostly use direct or matrix-multiply-based convolution and reserve FFT methods for large kernels.

### Images: the 2D DFT and JPEG's cosine transform

An image is a function of two indices, and the **2D DFT** expands it in products of a horizontal and a vertical complex exponential, which look like stripes of every spacing and orientation. Because the basis functions are products, the transform is **separable**: take the 1D DFT of every row, then the 1D DFT of every column of the result. For an $N \times N$ image that is $O(N^2 \log N)$. Low spatial frequencies are smooth shading, and high ones are edges and texture.

JPEG compression uses a close relative. It cuts the image into 8 by 8 blocks and applies the **discrete cosine transform (DCT)** to each. The DCT expands a block in cosines only, which is equivalent to taking the DFT of the block joined to its mirror image. The mirroring matters: the DFT's periodic extension of a block jumps from the right edge back to the left edge, and jumps cost many high-frequency coefficients, while the mirrored extension is continuous. For smooth content the DCT therefore packs nearly all the energy into a few low-frequency coefficients, and its outputs are real. JPEG then divides each coefficient by a step size and rounds, using large steps for high frequencies, where the eye is least sensitive. Most high-frequency coefficients round to zero and compress to almost nothing. That rounding is where the information is lost, and at high compression the 8 by 8 blocks and ringing near sharp edges become visible. The MDCT used in audio codecs such as MP3 and AAC plays the same role for sound.

```python
# The 2D DFT is the 1D DFT applied along rows, then along columns.
image = rng.standard_normal((8, 16))
rows_done = np.array([fft_recursive(row) for row in image])
both_done = np.array([fft_recursive(col) for col in rows_done.T]).T
assert np.allclose(both_done, np.fft.fft2(image))

def dct_matrix(N):
    """Orthonormal DCT-II, the transform JPEG applies along each axis of an 8x8 block."""
    n = np.arange(N)
    C = np.sqrt(2.0 / N) * np.cos(np.pi * (2 * n + 1) * n[:, None] / (2 * N))
    C[0] /= np.sqrt(2.0)
    return C

D8 = dct_matrix(8)
assert np.allclose(D8 @ D8.T, np.eye(8))                           # an orthogonal change of basis

# A smooth ramp of brightness: how much energy lies outside the three lowest frequencies?
ramp = np.arange(8.0)
dct_energy = (D8 @ ramp) ** 2
dft_energy = abs(np.fft.fft(ramp)) ** 2 / 8                        # scaled so both sum to the ramp's energy
assert np.isclose(dct_energy.sum(), (ramp ** 2).sum()) and np.isclose(dft_energy.sum(), (ramp ** 2).sum())
dct_tail = dct_energy[3:].sum() / dct_energy.sum()
dft_tail = dft_energy[2:7].sum() / dft_energy.sum()                # everything except bins 0, 1 and -1
assert dct_tail < 0.005 and dft_tail > 20 * dct_tail          # about 0.4% against about 10%
```

## Common traps

- **Forgetting that the DFT assumes periodicity.** The last sample is adjacent to the first. Wrap-around in convolution and leakage from a mismatch at the ends both come from this.
- **Convolving with an FFT without zero-padding.** Circular convolution of length $N$ wraps the tail onto the head. Pad to at least $L + M - 1$ first.
- **Reading the top half of the bins as high frequencies.** Bins above $N/2$ are negative frequencies. The highest frequency is in the middle, at bin $N/2$. Use `fftfreq` or `rfft` and do not guess.
- **Forgetting the amplitude scaling.** With the usual convention a real sinusoid of amplitude $A$ gives $\lvert X_k \rvert = AN/2$ in each of two bins, not $A$. And different libraries put the $1/N$ in different places.
- **Zeroing bins asymmetrically.** If you zero bin $k$ but not bin $N - k$ of a real signal's spectrum, the inverse transform is complex. Taking the real part hides the mistake without fixing it.
- **Expecting zero-padding to improve resolution.** It interpolates the spectrum and makes plots smoother. Resolving two close tones needs a longer recording.
- **Downsampling without filtering.** Taking every second sample of a signal, image or feature map folds high frequencies onto low ones permanently. Filter first, then subsample.
- **Thinking the sampling theorem says "sample at twice the frequency you care about".** It requires the signal to contain nothing at or above half the sampling rate, including noise and content you do not care about. Whatever is up there comes back as an alias.
- **Using a sharp cutoff and being surprised by ringing.** A brick-wall frequency response is a sinc in time. Use a gradual roll-off unless the signal has no edges.
- **Skipping the window, or forgetting what it costs.** No window means leakage from every tone that does not fit the frame. A window fixes that but widens every peak and reduces the measured amplitude, which must be corrected if amplitudes matter.
- **Using a floating-point FFT for exact integer work without checking the error.** Rounding recovers integer coefficients only while the accumulated error is below one half. Large inputs need smaller digits or a number-theoretic transform.
- **Calling the FFT a different transform from the DFT.** The DFT is the mathematical transform. The FFT is a fast way to compute it, and gives the same numbers.

## Explain it simply

Think of a smoothie. Tasting it, you get one blended flavor that changes from sip to sip: that is the signal over time. The recipe says "two bananas, a cup of milk, a spoon of honey": that is the spectrum. The recipe and the smoothie describe the same drink, and the Fourier transform is the machine that works out the recipe from the drink. Its ingredients are pure tones, steady hums of different pitches, and it finds how much of each one is present by checking how well the signal sways in time with that hum. Pure tones are the right ingredients because almost everything we do to a signal (echo it, blur it, pass it through a speaker or a wire) leaves a pure tone a pure tone and only makes it louder, quieter or later. So if you know the recipe, you know what happens to the drink: adjust each ingredient separately.

The FFT is a clever way to run that machine quickly. Instead of testing every tone against every sample, it splits the samples into the even-numbered and odd-numbered ones, solves those two half-size problems, and stitches the two answers together with very little extra work, then uses the same trick on the halves, and so on down.

Two cautions come with the territory. If you take snapshots of something too slowly, fast motion masquerades as slow motion, like a wagon wheel in a film appearing to turn backwards. That is aliasing, and the only cure is to blur out the fast motion before taking the snapshots. And you cannot know exactly what note is playing at an exact instant: to name a pitch precisely you have to listen for a while, and by then you no longer have an exact instant.

## Practice questions

1. Compute the DFT of $x = (1, 0, -1, 0)$ by hand. Which bins are non-zero, and what does each mean?
2. A recording is sampled at 8,000 Hz and you take a DFT of $N = 1024$ samples. What frequency does bin 100 represent? Bin 1000? What is the spacing between bins, and how long is the recording?
3. Why are the vectors $e_k[n] = e^{2\pi i k n/N}$ orthogonal for different $k$? Give the geometric reason.
4. Compute $(1 + i)^8$ without expanding the product.
5. State the two properties of roots of unity that the radix-2 FFT uses, the formulas that combine the half-size transforms, and the recurrence for the running time.
6. You want the linear convolution of a signal of length 1,000 with a kernel of length 24 using a radix-2 FFT. What transform length do you need, and what goes wrong if you use 1,000?
7. A 7 kHz tone and a 12 kHz tone are each sampled at 10 kHz with no anti-aliasing filter. At what frequencies do they appear?
8. A sine wave completes 10.5 cycles in your analysis frame. Describe its DFT magnitude with no window and with a Hann window. What does the window cost?
9. A speech front end uses 25 ms frames with a 10 ms hop on 16 kHz audio. How many samples are in a frame, how far apart are the frequency bins, and how many frames per second are produced? What changes with 100 ms frames?
10. Why does setting all bins above a cutoff to zero make the output ring near edges?
11. For real input of even length $N$, how many independent real numbers does the DFT output contain, and why does `rfft` return $N/2 + 1$ bins?
12. FFT convolution costs $O(N \log N)$ regardless of kernel size. Why do CNN libraries generally not use it for 3 by 3 kernels?

::: details Answers
1. With multiplier $-i$: $X_0 = 1 + 0 - 1 + 0 = 0$, $X_1 = 1 + (-1)(-1) = 2$, $X_2 = 1 - 1 = 0$, $X_3 = 1 + (-1)(-1) = 2$. So $X = (0, 2, 0, 2)$. The signal is $\cos(2\pi n/4)$, one cycle per four samples. A real cosine is half a counterclockwise exponential (bin 1) plus half a clockwise one (bin 3, which is frequency $-1$), each with coefficient $AN/2 = 2$. Bin 0 is zero because the mean is zero.
2. Bin spacing is $f_s/N = 8000/1024 = 7.8125$ Hz. Bin 100 is $781.25$ Hz. Bin 1000 is above $N/2 = 512$, so it is the negative frequency $1000 - 1024 = -24$ bins, or $-187.5$ Hz, the mirror image of bin 24. The recording lasts $1024/8000 = 0.128$ seconds, the reciprocal of the bin spacing.
3. Their inner product is $\sum_n \omega^{(k-m)n}$, a sum of points obtained by stepping around the unit circle $k - m$ dots at a time for $N$ steps. Those points are spread evenly around the circle (possibly visiting a smaller evenly spaced set several times), so they balance and sum to zero. Only when $k = m$ is every term equal to 1, giving $N$.
4. $1 + i$ has magnitude $\sqrt2$ and angle 45 degrees. The eighth power has magnitude $(\sqrt2)^8 = 16$ and angle 360 degrees, so it is 16.
5. Squaring the $N$-th roots of unity gives the $(N/2)$-th roots, so the sums over even and odd samples are half-size DFTs $E$ and $O$. Opposite roots are negatives, $\omega^{k+N/2} = -\omega^k$, so $X_k = E_k + e^{-2\pi i k/N} O_k$ and $X_{k+N/2} = E_k - e^{-2\pi i k/N} O_k$. The recurrence is $T(N) = 2T(N/2) + O(N)$, which solves to $O(N \log N)$.
6. The result has $1000 + 24 - 1 = 1023$ samples, so the length must be at least 1,023, and the next power of two is 1,024. With length 1,000 the last 23 output samples wrap around and are added onto the first 23, corrupting them.
7. The 7 kHz tone is 3 kHz from the nearest multiple of 10 kHz, so it appears at 3 kHz. The 12 kHz tone is 2 kHz from 10 kHz, so it appears at 2 kHz. Neither can be distinguished from a real tone at that frequency afterwards.
8. With no window the tone falls halfway between bins 10 and 11. Those two bins are largest, and every other bin has energy that falls off only slowly with distance (leakage), because the periodic extension has a jump. With a Hann window the far-away bins drop by orders of magnitude, so a weak tone elsewhere becomes visible. The cost is a main lobe twice as wide (worse separation of very close tones) and a lower peak value that must be corrected for if you want amplitudes.
9. $0.025 \times 16000 = 400$ samples per frame, bins $16000/400 = 40$ Hz apart, and $1/0.010 = 100$ frames per second. With 100 ms frames there are 1,600 samples and 10 Hz bins, so pitch is resolved four times more finely, but each frame averages over 100 ms, so quick events such as consonant bursts are smeared in time.
10. Zeroing bins multiplies the spectrum by a rectangle. Multiplying in frequency is convolving in time with the rectangle's inverse transform, a sinc-like kernel with slowly decaying ripples of alternating sign. Each edge in the signal is replaced by a smeared edge with those ripples, overshooting by about 9 percent of the jump (the Gibbs phenomenon). A gradual roll-off has a kernel without large side lobes.
11. $N$. Conjugate symmetry $X_{N-k} = \overline{X_k}$ makes bins above $N/2$ redundant and forces bins 0 and $N/2$ to be real. Bins $1$ to $N/2 - 1$ are free complex numbers, which is $2(N/2 - 1) = N - 2$ real numbers, plus 2 for the two real bins. `rfft` returns bins $0$ to $N/2$, which is $N/2 + 1$ values holding exactly that information.
12. Direct convolution costs $O(NK)$ with $K = 9$ for a 3 by 3 kernel, which is less than the cost of three transforms with their $\log N$ factor and complex arithmetic. The FFT route also needs padding and extra memory for the transformed tensors, and it does not handle strides or dilation as directly. It wins only when kernels are large.
:::

```python
def test_practice_answers():
    # Q1
    assert np.allclose(fft_recursive([1, 0, -1, 0]), [0, 2, 0, 2])
    # Q2
    labels = np.fft.fftfreq(1024, d=1 / 8000)
    assert labels[1] == 7.8125 and labels[100] == 781.25 and labels[1000] == -187.5
    # Q4
    assert np.isclose((1 + 1j) ** 8, 16)
    # Q6
    assert next_power_of_two(1000 + 24 - 1) == 1024
    # Q7
    assert apparent_frequency(7000, 10000) == 3000 and apparent_frequency(12000, 10000) == 2000
    # Q9
    assert int(0.025 * 16000) == 400 and np.fft.rfftfreq(400, d=1 / 16000)[1] == 40.0
    # Q11
    assert len(np.fft.rfft(np.zeros(64))) == 64 // 2 + 1
```

## Further reading

- Julius O. Smith III, [*Mathematics of the Discrete Fourier Transform (DFT), with Audio Applications*](https://ccrma.stanford.edu/~jos/dft) (free online book, Stanford CCRMA). Builds the DFT from complex numbers and sinusoids upward, in the same order as this chapter and in much more depth.
- Steven W. Smith, [*The Scientist and Engineer's Guide to Digital Signal Processing*](https://www.analog.com/en/resources/technical-books/scientist_engineers_guide.html) (1999, free PDF chapters hosted by Analog Devices). Practical and light on mathematics: convolution, the DFT, windows, filter design and the FFT.
- Brad Osgood, [EE261: The Fourier Transform and its Applications](https://see.stanford.edu/Course/EE261) (Stanford Engineering Everywhere, free lecture videos and notes). The continuous theory: Fourier series, the transform, convolution, sampling and the DFT.
- Matthew Tancik and coauthors, ["Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains"](https://arxiv.org/abs/2006.10739) (NeurIPS, 2020). Why coordinate networks blur, and the sinusoidal input mapping that fixes it.
- Nasim Rahaman and coauthors, ["On the Spectral Bias of Neural Networks"](https://proceedings.mlr.press/v97/rahaman19a.html) (ICML, 2019). Evidence that networks learn low frequencies first.
- Richard Zhang, ["Making Convolutional Networks Shift-Invariant Again"](https://arxiv.org/abs/1904.11486) (ICML, 2019). Aliasing from strides and pooling in CNNs, and low-pass filtering before downsampling as the fix.
- Alec Radford and coauthors, ["Robust Speech Recognition via Large-Scale Weak Supervision"](https://proceedings.mlr.press/v202/radford23a.html) (ICML, 2023). The Whisper paper, whose input pipeline is the log-mel spectrogram described above.
