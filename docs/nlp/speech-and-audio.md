---
title: "Speech and audio models"
description: "How machines hear and speak: log-mel features, CTC and transducers, self-supervised speech, Whisper, text-to-speech, audio codecs and speech LLMs."
reviewed: "2026-12-14"
---

# Speech and audio models

Speech and audio models turn sound into text, text into sound, and increasingly treat sound as one more kind of token a language model can read and write. This chapter builds them from the ground up: what a recording is as data, the features models read, the alignment problem at the center of speech recognition and the three ways to solve it, self-supervised and weakly supervised training, text-to-speech, neural audio codecs, and how speech gets into and out of large language models.

## Where this fits

Everything here stands on two earlier chapters. [Fourier analysis](../math/fourier-analysis) explains sampling, aliasing, windows, the short-time Fourier transform and spectrograms, and this chapter starts from "a spectrogram exists" without deriving it again. [Transformers in detail](../llms/transformers) supplies the architecture almost every current speech model uses, and [Neural network architectures](../deep-learning/architectures) covers the recurrent networks and attention that came before it.

The rest reuses ideas from other settings. The dynamic programs behind CTC are relatives of the HMM forward algorithm in [Pre-transformer NLP](./pre-transformer-nlp) and the CRF partition function in [Transformer-era NLP](./transformer-era-nlp). Self-supervised speech applies the objectives of [Representation learning](../deep-learning/representation-learning), and vocoders apply the GANs, diffusion and flow matching of [Generative models](../deep-learning/generative-models). Audio tokens extend the subword tokens of [Tokenization, pretraining and scaling](../llms/tokenization-and-pretraining), speech-capable language models follow the pattern [Vision-language models](../computer-vision/vision-language-models) set for images, and error rates are read with the tools of [Evaluation metrics](../ml/evaluation-metrics).

## Sound as data

### Waveforms, sample rate and bit depth

Sound is air pressure changing over time. A microphone turns that pressure into a voltage, and an analog-to-digital converter measures the voltage at regular instants. The result is called a **waveform**: a one-dimensional array of numbers, one per instant, usually scaled to lie between $-1$ and $1$.

A **sample rate** is the number of measurements per second. The [sampling theorem](../math/fourier-analysis#sampling-and-aliasing) says a rate of $f_s$ can represent frequencies up to $f_s / 2$ and nothing above. Human hearing reaches roughly 20 kHz, which is why music is stored at 44.1 or 48 kHz. Speech needs less. Telephone audio at 8 kHz keeps only frequencies below 4 kHz, enough to understand words but not to tell "s" from "f" reliably. Most speech recognition models use 16 kHz, which keeps everything up to 8 kHz.

A **bit depth** is the number of bits used to store each sample. Rounding to one of $2^b$ values adds a small error called quantization noise, and each extra bit halves the rounding step, lowering the noise power by a factor of four, about 6 decibels. Speech data usually uses 16 bits.

### Why raw audio is hard

At 16 kHz, one second of speech is 16,000 values. People speak two or three words per second, so a single word spans several thousand samples, and a ten-second utterance of about 25 words is 160,000 numbers.

As text, the same sentence is perhaps 35 [subword tokens](../llms/tokenization-and-pretraining#byte-pair-encoding-bpe). A [transformer](../llms/transformers) compares every position with every other, so its cost grows with the square of the length, and 160,000 positions is out of the question.

The structure also spans very different time scales. Voice pitch repeats every 5 to 10 milliseconds. A speech sound (a **phoneme**, the smallest unit that distinguishes one word from another, such as the "k" in "cat") lasts tens of milliseconds, a word a few hundred, and the intonation of a sentence unfolds over seconds. A single sample means almost nothing: flip the sign of a waveform and it sounds identical although every number changed.

So every audio system first gets from 16,000 meaningless numbers per second to 50 or 100 meaningful vectors per second, called **frames**, either with a fixed signal-processing recipe (the next section) or with learned strided convolutions.

### Decibels and the log scale of hearing

Loudness is measured on a logarithmic scale because hearing is roughly logarithmic. A **decibel** is one tenth of a factor-of-ten ratio in power, on a log scale:

$$
L = 10 \log_{10} \frac{P}{P_0} \ \text{dB}
$$

Power is proportional to amplitude squared, so in terms of amplitude the same quantity is $20 \log_{10}(A / A_0)$. Doubling the amplitude adds about 6 dB. Ten times the amplitude adds 20 dB.

The ear handles an enormous range. The quietest audible sound and the loudest tolerable one differ by something like 120 dB, a factor of $10^{12}$ in power. On a linear scale the soft consonants in a recording would be invisible next to the loud vowels, although they carry as much meaning. A logarithm puts them on comparable footing, and it turns a change in microphone gain (a multiplication) into a constant offset (an addition), which a model can easily ignore.

The code checks both rules of thumb, then applies the idea to storage. Rounding a full-scale sine to $b$ bits gives a signal-to-noise ratio near $6.02b + 1.76$ dB, but a quiet signal uses only a few of the levels and fares much worse. **Mu-law companding**, a fix from telephony, passes samples through a logarithm-like curve before rounding so quiet values get finer steps. WaveNet, later in this chapter, used it to turn each sample into one of 256 classes.

```python
import itertools
from collections import defaultdict

import numpy as np

def decibels(power_ratio):
    return 10.0 * np.log10(power_ratio)

def quantize_linear(x, bits):
    """Round samples in [-1, 1] to a signed grid with the given number of bits."""
    levels = 2 ** (bits - 1) - 1
    return np.round(x * levels) / levels

def snr_db(clean, noisy):
    return decibels(np.mean(clean ** 2) / np.mean((clean - noisy) ** 2))

sr = 16000
t_sec = np.arange(sr) / sr                               # one second of sample times
tone = np.sin(2 * np.pi * 441.7 * t_sec)

assert np.isclose(decibels(2.0 ** 2), 6.02, atol=0.01)   # double the amplitude: +6 dB
assert np.isclose(decibels(10.0 ** 2), 20.0)             # ten times the amplitude: +20 dB
for bits in (8, 12, 16):                                 # each bit buys about 6 dB
    assert abs(snr_db(tone, quantize_linear(tone, bits)) - (6.02 * bits + 1.76)) < 1.0

def mu_law_encode(x, mu=255):
    return np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)

def mu_law_decode(y, mu=255):
    return np.sign(y) * np.expm1(np.abs(y) * np.log1p(mu)) / mu

assert np.allclose(mu_law_decode(mu_law_encode(tone)), tone)

quiet = 0.01 * tone                                      # 40 dB below full scale
linear_8 = snr_db(quiet, quantize_linear(quiet, 8))
mu_8 = snr_db(quiet, mu_law_decode(quantize_linear(mu_law_encode(quiet), 8)))
assert mu_8 > linear_8 + 15                              # same 8 bits, far less noise on quiet audio
```

## Features: from waveform to log-mel

### Frames and hops

The standard front end is the [short-time Fourier transform](../math/fourier-analysis#spectrograms-and-the-short-time-fourier-transform): cut the waveform into short overlapping frames, multiply each by a [window](../math/fourier-analysis#leakage-and-windows), and take the magnitude of each frame's DFT. For speech at 16 kHz the usual choice is a 25 millisecond frame (400 samples) every 10 milliseconds (a hop of 160 samples).

Over 25 ms the mouth barely moves, so the sound inside one frame is roughly steady, while the frame still holds a few pitch periods. A 10 ms hop gives 100 frames per second, so even the shortest speech sounds cover several frames, and 10 seconds of audio becomes about 1,000 frames in place of 160,000 samples.

Squaring each bin's magnitude throws away its phase. Recognition loses little by this, but a model that generates spectrograms then needs a second model, the vocoder of the text-to-speech section, to invent a plausible waveform.

### Why mel, why log

A 400-sample frame gives 201 frequency bins spaced 40 Hz apart, all the way up to 8 kHz. That even spacing does not match hearing. People easily tell 200 Hz from 240 Hz and cannot tell 6,000 Hz from 6,040 Hz. The [mel scale](../math/fourier-analysis#mel-filterbanks-the-input-to-speech-models) warps frequency so that equal steps sound equally large: close to linear below about 1 kHz and logarithmic above. A mel filterbank pools the 201 bins into a few dozen overlapping triangular bands spaced evenly in mel, narrow at the bottom and wide at the top.

This cuts each frame from 201 numbers to 40 or 80, spends resolution where the vowel-distinguishing resonances of the vocal tract lie (mostly below 3.5 kHz), and smooths away the fine harmonic stripes of pitch, which in most languages say more about who is speaking than about which words were said.

Then comes the logarithm, for the reasons of the previous section: it compresses the dynamic range so quiet consonants are not drowned out by loud vowels, and it turns gain into an additive offset.

<figure>
<svg viewBox="0 0 360 300" width="360" role="img" aria-label="The log-mel pipeline as six stacked steps with the data shape after each: a waveform at 16,000 samples per second, cut into frames of 400 samples with a hop of 160, windowed and transformed to 201 power bins per frame, pooled by a mel filterbank to 80 bands per frame, passed through a logarithm, giving a log-mel spectrogram of 100 frames per second with 80 numbers each.">
  <g fill="none" stroke="currentColor" stroke-width="1.3">
    <rect x="20" y="10" width="150" height="30" rx="4"/>
    <rect x="20" y="60" width="150" height="30" rx="4"/>
    <rect x="20" y="110" width="150" height="30" rx="4"/>
    <rect x="20" y="160" width="150" height="30" rx="4"/>
    <rect x="20" y="210" width="150" height="30" rx="4"/>
    <rect x="20" y="260" width="150" height="30" rx="4" stroke-width="2"/>
    <path d="M95 40 L95 54 M95 90 L95 104 M95 140 L95 154 M95 190 L95 204 M95 240 L95 254"/>
  </g>
  <g fill="currentColor">
    <path d="M91 53 L99 53 L95 60 Z"/><path d="M91 103 L99 103 L95 110 Z"/><path d="M91 153 L99 153 L95 160 Z"/><path d="M91 203 L99 203 L95 210 Z"/><path d="M91 253 L99 253 L95 260 Z"/>
  </g>
  <g fill="currentColor" font-size="12" text-anchor="middle">
    <text x="95" y="29">waveform</text>
    <text x="95" y="79">cut into frames</text>
    <text x="95" y="129">window, then FFT</text>
    <text x="95" y="179">mel filterbank</text>
    <text x="95" y="229">logarithm</text>
    <text x="95" y="279">log-mel spectrogram</text>
  </g>
  <g fill="currentColor" font-size="12">
    <text x="184" y="29">16,000 samples / s</text>
    <text x="184" y="79">400 samples, hop 160</text>
    <text x="184" y="129">201 power bins / frame</text>
    <text x="184" y="179">80 mel bands / frame</text>
    <text x="184" y="229">compress loudness</text>
    <text x="184" y="279">100 frames / s, 80 each</text>
  </g>
</svg>
<figcaption>The log-mel front end. Each step shrinks or reshapes the data: 16,000 numbers per second become 100 frames per second of 80 numbers each, an image-like array a network can read.</figcaption>
</figure>

A **log-mel spectrogram** is the result: a matrix with one row per frame and one column per mel band, holding the log energy in that band at that time. The exact recipe varies (40, 80 or 128 bands, different logarithms and normalization), and a model only works with the recipe it was trained on.

### A log-mel spectrogram in numpy

The filterbank is the one the Fourier chapter builds, vectorized and applied to a **chirp**, a tone whose frequency rises steadily, so the right answer is known. The frequency goes from 300 Hz to 3,000 Hz over one second, and the brightest mel band in each frame should climb with it.

```python
def frame_signal(x, frame_len, hop):
    """Slice x into overlapping frames. Returns (n_frames, frame_len)."""
    n_frames = 1 + (len(x) - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + hop * np.arange(n_frames)[:, None]
    return x[idx]

def power_spectrogram(x, frame_len=400, hop=160):
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(frame_len) / frame_len)   # Hann
    return np.abs(np.fft.rfft(frame_signal(x, frame_len, hop) * window, axis=1)) ** 2

def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=float) / 700.0)

def mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=float) / 2595.0) - 1.0)

def mel_filterbank(n_mels, n_fft, sample_rate):
    """Triangular filters evenly spaced in mel. Returns (n_mels, n_fft // 2 + 1) weights and band centers in Hz."""
    bin_hz = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    edges = mel_to_hz(np.linspace(0.0, hz_to_mel(sample_rate / 2), n_mels + 2))
    lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    rising = (bin_hz[None, :] - lo) / (mid - lo)
    falling = (hi - bin_hz[None, :]) / (hi - mid)
    return np.clip(np.minimum(rising, falling), 0.0, None), edges[1:-1]

def log_mel_spectrogram(x, sample_rate=16000, n_mels=40, frame_len=400, hop=160):
    bank, centers = mel_filterbank(n_mels, frame_len, sample_rate)
    return np.log(power_spectrogram(x, frame_len, hop) @ bank.T + 1e-10), centers

f_start, f_end = 300.0, 3000.0
chirp = np.sin(2 * np.pi * (f_start * t_sec + 0.5 * (f_end - f_start) * t_sec ** 2))
chirp_logmel, mel_centers = log_mel_spectrogram(chirp)

assert frame_signal(chirp, 400, 160).shape == (98, 400)      # 1 + (16000 - 400) // 160 frames
assert power_spectrogram(chirp).shape == (98, 201)           # 400 // 2 + 1 frequency bins
assert chirp_logmel.shape == (98, 40)                        # 40 numbers per frame

# The brightest band rises with the chirp and sits at the right frequency.
peak_band = chirp_logmel.argmax(axis=1)
assert np.all(np.diff(peak_band) >= 0) and peak_band[-1] > peak_band[0] + 10
frame_mid_sec = (np.arange(98) * 160 + 200) / sr
true_hz = f_start + (f_end - f_start) * frame_mid_sec
assert np.max(np.abs(mel_centers[peak_band] - true_hz) / true_hz) < 0.1

# Ten times the amplitude is 100 times the power: a constant log(100) added wherever there is signal.
loud_logmel, _ = log_mel_spectrogram(10.0 * chirp)
audible = chirp_logmel > 0.0
assert audible.any(axis=1).all()
assert np.allclose((loud_logmel - chirp_logmel)[audible], np.log(100.0), atol=1e-3)
```

### MFCCs, the older feature

Before neural acoustic models, the standard feature went one step further. **Mel-frequency cepstral coefficients (MFCCs)** are the first dozen or so coefficients of a discrete cosine transform applied to each log-mel frame. The transform decorrelates the bands, which mattered because the Gaussian mixture models of the time assumed independent features, and keeping only the low-order coefficients keeps the smooth outline of the spectrum (the vocal-tract shape) while dropping the fine ripple (the pitch harmonics).

```python
def dct_ii_matrix(n):
    """Orthonormal DCT-II: row k is a cosine with k half-cycles across the n bands."""
    k, m = np.arange(n)[:, None], np.arange(n)[None, :]
    basis = np.cos(np.pi * k * (m + 0.5) / n) * np.sqrt(2.0 / n)
    basis[0] /= np.sqrt(2.0)
    return basis

dct40 = dct_ii_matrix(40)
assert np.allclose(dct40 @ dct40.T, np.eye(40))      # a rotation: nothing is lost until we truncate
mfcc = chirp_logmel @ dct40[:13].T                   # keep 13 coefficients per frame
assert mfcc.shape == (98, 13)
```

Neural networks handle correlated inputs and benefit from the extra detail, so they read log-mel features directly. MFCCs survive as a cheap baseline and, as a later section shows, as the bootstrap for a well-known self-supervised model.

## The speech recognition problem

### Unknown alignment

**Automatic speech recognition (ASR)** is the task of mapping a recording to the words spoken in it. The input is a sequence of $T$ frames. The output is a sequence of $U$ labels (characters, subwords or words). Three facts set it apart from tagging tasks, where every input token gets exactly one label.

1. **The lengths differ, and the ratio is not fixed.** A fast talker and a slow talker produce the same text from very different numbers of frames.
2. **The alignment is unknown.** Training data is pairs of (audio, transcript). Nobody has marked which frames belong to which letter, and sounds blend into each other.
3. **The alignment is monotonic.** Whatever it is, it goes left to right: the frames for the second word come after the frames for the first. Translation has no such constraint, and a good speech model should exploit it.

Every recognition architecture is an answer to one question: how do you train when you do not know which input goes with which output? There are three modern answers, best understood against the older one.

### The classical pipeline

From the 1980s into the 2010s, recognizers were assembled from separately built parts. An **acoustic model** scored how well each frame matched each small sound unit (states of phonemes in context), first with Gaussian mixtures and later with neural networks. A **pronunciation lexicon**, written by linguists, listed the phoneme sequence for every word. A **language model**, usually an [n-gram model](./pre-transformer-nlp#language-models), scored how plausible a word sequence was. A [hidden Markov model](./pre-transformer-nlp#hidden-markov-models) tied them together: its hidden states were the sound units, its transitions allowed each state to repeat for a variable number of frames, and the Viterbi algorithm found the best path through a huge search graph compiled from all three. It worked, but each part was trained for its own objective, a word missing from the lexicon could not be recognized, and a new language needed phonetic expertise. **End-to-end** models replace the whole assembly with one network trained directly on (audio, text) pairs, and the first technique that made this practical was CTC.

## CTC

**Connectionist temporal classification (CTC)** is a loss function and decoding rule, introduced by Graves, Fernández, Gomez and Schmidhuber in 2006, that trains a network to label a sequence without being told the alignment. Let the network emit one symbol per frame, define a fixed rule that turns any frame-level sequence into a transcript, and score a transcript by adding up the probabilities of every frame-level sequence that the rule maps to it.

### Blank and the collapsing rule

The network (any encoder: recurrent, convolutional or transformer) reads $T$ frames and outputs, for each frame $t$, a probability distribution $p_t(\cdot)$ over the label vocabulary plus one extra symbol called the **blank**, written here as an underscore. A frame-level sequence $a = (a_1, \dots, a_T)$ of labels and blanks is called an **alignment** or path.

The collapsing rule $\mathcal{B}$ maps a path to a transcript in two steps, in this order:

1. Merge each run of identical consecutive symbols into one.
2. Delete every blank.

So `c c _ a a a _ t` becomes `c _ a _ t` and then `cat`. The blank gives the network something to emit when nothing new is happening (silence, or the middle of a long vowel), and it makes repeated letters possible: `l l` would merge to a single `l`, but `l _ l` keeps both, which is the only way to spell "hello". Deleting blanks first would merge the two l's.

```python
BLANK = 0

def ctc_collapse(path, blank=BLANK):
    """Merge repeats, then drop blanks."""
    out, prev = [], None
    for s in path:
        if s != prev and s != blank:
            out.append(s)
        prev = s
    return tuple(out)

assert ctc_collapse([0, 1, 1, 0, 1, 2, 2, 0]) == (1, 1, 2)     # the blank between the 1s keeps both
assert ctc_collapse([1, 1, 1, 2]) == (1, 2)                    # without it they merge
assert ctc_collapse([0, 0, 0]) == ()

# 15 of the 81 paths over {blank, a, b} with four frames collapse to "ab".
assert sum(ctc_collapse(p) == (1, 2) for p in itertools.product(range(3), repeat=4)) == 15
```

The map is many-to-one: fifteen four-frame paths all mean "ab". Three properties follow from the rule. Alignments are monotonic, the transcript can never be longer than the number of frames, and a doubled letter needs an extra frame for its separating blank.

### The loss is a sum over alignments

CTC assumes the per-frame outputs are independent of each other given the audio, so the probability of a path is the product of its per-frame probabilities. The probability of a transcript $y$ is the total over every path that collapses to it:

$$
p(y \mid x) = \sum_{a \,:\, \mathcal{B}(a) = y} \ \prod_{t=1}^{T} p_t(a_t)
$$

The training loss is $-\log p(y \mid x)$ for the reference transcript. The loss never picks an alignment to train toward. The network may put probability on any mixture of valid alignments, as long as the total is high, so the alignment the classical pipeline needed as an input becomes a hidden variable that is summed out.

### The forward recursion

Summing over paths one at a time is hopeless, but the sum has the same structure as the [HMM forward algorithm](./pre-transformer-nlp#the-forward-algorithm) and the [CRF partition function](./transformer-era-nlp#the-partition-function-by-the-forward-algorithm): many paths share prefixes, so partial sums can be reused.

First rewrite the target with a blank before, after and between every label. For "ab" this gives the extended sequence $z = (\_, a, \_, b, \_)$ of length $S = 2U + 1$. Every valid path is a walk through $z$ from left to right, one step per frame, that starts on one of the first two positions and ends on one of the last two.

<figure>
<svg viewBox="0 0 360 240" width="360" role="img" aria-label="A CTC alignment lattice for the target a b over four frames. Five rows hold the blank-augmented target: blank, a, blank, b, blank. Four columns are the frames. Arrows go one frame to the right and either stay in the same row, move down one row, or jump from a directly to b. One path is drawn heavier: a in frames one and two, blank in frame three, b in frame four.">
  <g fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.45">
    <path d="M130 52 L175 52 M129 57 L176 87 M129 97 L176 127 M126 100 L179 164 M194 57 L241 87 M195 92 L240 92 M191 100 L244 164 M195 132 L240 132 M194 137 L241 167 M195 172 L240 172 M194 177 L241 207 M256 100 L309 164 M260 172 L305 172 M259 177 L306 207 M260 212 L305 212"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="2.6">
    <path d="M130 92 L175 92 M194 97 L241 127 M259 137 L306 167"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.3">
    <circle cx="120" cy="52" r="9"/><circle cx="120" cy="92" r="9"/><circle cx="120" cy="132" r="9" stroke-opacity="0.25" stroke-dasharray="2 3"/><circle cx="120" cy="172" r="9" stroke-opacity="0.25" stroke-dasharray="2 3"/><circle cx="120" cy="212" r="9" stroke-opacity="0.25" stroke-dasharray="2 3"/><circle cx="185" cy="52" r="9"/><circle cx="185" cy="92" r="9"/><circle cx="185" cy="132" r="9"/><circle cx="185" cy="172" r="9"/><circle cx="185" cy="212" r="9" stroke-opacity="0.25" stroke-dasharray="2 3"/><circle cx="250" cy="52" r="9" stroke-opacity="0.25" stroke-dasharray="2 3"/><circle cx="250" cy="92" r="9"/><circle cx="250" cy="132" r="9"/><circle cx="250" cy="172" r="9"/><circle cx="250" cy="212" r="9"/><circle cx="315" cy="52" r="9" stroke-opacity="0.25" stroke-dasharray="2 3"/><circle cx="315" cy="92" r="9" stroke-opacity="0.25" stroke-dasharray="2 3"/><circle cx="315" cy="132" r="9" stroke-opacity="0.25" stroke-dasharray="2 3"/><circle cx="315" cy="172" r="9"/><circle cx="315" cy="212" r="9"/>
  </g>
  <g fill="currentColor" fill-opacity="0.3">
    <circle cx="120" cy="92" r="9"/><circle cx="185" cy="92" r="9"/><circle cx="250" cy="132" r="9"/><circle cx="315" cy="172" r="9"/>
  </g>
  <g fill="currentColor" font-size="12" text-anchor="end">
    <text x="96" y="56">blank</text><text x="96" y="96">a</text><text x="96" y="136">blank</text><text x="96" y="176">b</text><text x="96" y="216">blank</text>
  </g>
  <g fill="currentColor" font-size="12" text-anchor="middle">
    <text x="120" y="24">t = 1</text><text x="185" y="24">t = 2</text><text x="250" y="24">t = 3</text><text x="315" y="24">t = 4</text>
    <text x="40" y="24">frame</text>
  </g>
</svg>
<figcaption>The CTC lattice for the target "ab" over four frames. A path moves one frame right per step and may stay in its row, drop to the next row, or skip a blank between two different labels (the jump from a straight to b). Dashed nodes cannot lie on any complete path. The heavy path is the alignment "a a _ b".</figcaption>
</figure>

Let $\alpha_t(s)$ be the total probability of all partial paths that have consumed frames $1$ to $t$ and are at position $s$ of $z$. At each frame a path can do one of three things: stay on the same position (repeat the symbol), advance by one, or advance by two, skipping a blank. The skip is allowed only when it jumps over a blank between two different labels. Skipping the blank between two equal labels would merge them, and skipping a label would drop it from the transcript.

$$
\alpha_t(s) = p_t(z_s) \cdot \begin{cases}
\alpha_{t-1}(s) + \alpha_{t-1}(s-1) & \text{if } z_s \text{ is blank or } z_s = z_{s-2} \\
\alpha_{t-1}(s) + \alpha_{t-1}(s-1) + \alpha_{t-1}(s-2) & \text{otherwise}
\end{cases}
$$

The base case is $\alpha_1(1) = p_1(\_)$ and $\alpha_1(2) = p_1(z_2)$, with every other entry zero. The answer is $p(y \mid x) = \alpha_T(S) + \alpha_T(S-1)$: paths may end on the last label or the final blank. The table has $T \times S$ entries of constant work each, so the cost is $O(TU)$ time and space, against exponentially many paths.

The implementation works in log space, because a product of a thousand probabilities underflows, and is checked against brute-force enumeration of every path.

```python
def ctc_log_likelihood(log_probs, target, blank=BLANK):
    """log p(target | x) by the CTC forward algorithm. log_probs has shape (T, V). O(T * len(target))."""
    T = log_probs.shape[0]
    ext = [blank]
    for label in target:
        ext += [label, blank]                       # blank-augmented target, length 2U + 1
    S = len(ext)
    alpha = np.full((T, S), -np.inf)
    alpha[0, 0] = log_probs[0, blank]
    if S > 1:
        alpha[0, 1] = log_probs[0, ext[1]]
    for t in range(1, T):
        for s in range(S):
            total = alpha[t - 1, s]                                   # stay
            if s >= 1:
                total = np.logaddexp(total, alpha[t - 1, s - 1])      # advance by one
            if s >= 2 and ext[s] != blank and ext[s] != ext[s - 2]:
                total = np.logaddexp(total, alpha[t - 1, s - 2])      # skip a blank between different labels
            alpha[t, s] = total + log_probs[t, ext[s]]
    end = alpha[T - 1, S - 1]
    return float(np.logaddexp(end, alpha[T - 1, S - 2]) if S > 1 else end)

def ctc_brute_force(probs):
    """Probability of every transcript, by enumerating all V**T paths."""
    T, V = probs.shape
    totals = defaultdict(float)
    for path in itertools.product(range(V), repeat=T):
        totals[ctc_collapse(path)] += float(np.prod(probs[np.arange(T), list(path)]))
    return totals

rng_ctc = np.random.default_rng(0)
logits_ctc = rng_ctc.normal(size=(6, 3)) * 1.5                 # 6 frames; symbols: blank, 1, 2
probs_ctc = np.exp(logits_ctc) / np.exp(logits_ctc).sum(axis=1, keepdims=True)
table = ctc_brute_force(probs_ctc)                             # 729 paths, 41 distinct transcripts

assert len(table) == 41 and np.isclose(sum(table.values()), 1.0)
with np.errstate(divide="ignore"):
    for target in [(), (1,), (1, 2), (2, 1), (1, 1), (1, 2, 1), (2, 2, 2), (1, 1, 1, 1)]:
        forward = np.exp(ctc_log_likelihood(np.log(probs_ctc), target))
        assert np.isclose(forward, table.get(target, 0.0)), target
assert (1, 1, 1, 1) not in table     # four equal labels need 4 + 3 = 7 frames; with 6 the probability is zero
```

The gradient comes from differentiating this recursion, which automatic differentiation does for free. The last assert is a real failure mode: if a transcript needs more frames than the encoder outputs, its probability is zero and the loss is infinite, which happens when an encoder downsamples aggressively and someone speaks fast.

### Decoding: greedy and beam

Training sums over alignments. Decoding has to produce one transcript.

**Greedy decoding** takes the most likely symbol in each frame and collapses the result. It costs $O(TV)$ and is often good enough with a strong encoder. But the most probable *path* does not always collapse to the most probable *transcript*, whose probability is spread over many paths. The smallest example has two frames, each giving blank 0.6 and "a" 0.4. The best single path is blank-blank (0.36), which collapses to the empty string. But "a" is reached by three paths, `a a`, `a _` and `_ a`, with total probability $0.16 + 0.24 + 0.24 = 0.64$.

**Prefix beam search** searches over collapsed prefixes instead. It keeps the best few prefixes after each frame and merges all paths that collapse to the same one, which is what greedy decoding fails to do. For each prefix it tracks two numbers, the probability of paths ending in a blank and of paths ending in the prefix's last label, because the next symbol means different things in the two cases: after `...a` another `a` extends the run, while after `...a _` it starts a new letter. The cost is $O(T \cdot B \cdot V)$ for beam width $B$.

```python
def ctc_greedy_decode(probs, blank=BLANK):
    return ctc_collapse([int(s) for s in probs.argmax(axis=1)], blank)

def ctc_prefix_beam_search(probs, beam_width, blank=BLANK):
    """Returns {prefix: probability} for the surviving prefixes after the last frame."""
    T, V = probs.shape
    beams = {(): (1.0, 0.0)}                     # prefix -> (p ending in blank, p ending in its last label)
    for t in range(T):
        nxt = defaultdict(lambda: [0.0, 0.0])
        for prefix, (p_blank, p_label) in beams.items():
            for c in range(V):
                p = probs[t, c]
                if c == blank:
                    nxt[prefix][0] += (p_blank + p_label) * p
                elif prefix and c == prefix[-1]:
                    nxt[prefix][1] += p_label * p                 # repeat: the run continues
                    nxt[prefix + (c,)][1] += p_blank * p          # after a blank: a new, doubled label
                else:
                    nxt[prefix + (c,)][1] += (p_blank + p_label) * p
        ranked = sorted(nxt.items(), key=lambda kv: -(kv[1][0] + kv[1][1]))[:beam_width]
        beams = {prefix: tuple(v) for prefix, v in ranked}
    return {prefix: pb + pl for prefix, (pb, pl) in beams.items()}

two_frames = np.array([[0.6, 0.4], [0.6, 0.4]])
tiny = ctc_brute_force(two_frames)
assert np.isclose(tiny[()], 0.36) and np.isclose(tiny[(1,)], 0.64)
assert ctc_greedy_decode(two_frames) == ()                       # greedy picks the less likely transcript
tiny_beam = ctc_prefix_beam_search(two_frames, beam_width=10)
assert max(tiny_beam, key=tiny_beam.get) == (1,)

# With an unlimited beam, prefix search computes every transcript's probability exactly.
exact = ctc_prefix_beam_search(probs_ctc, beam_width=10 ** 6)
assert set(table) <= set(exact) and all(np.isclose(exact[k], table.get(k, 0.0)) for k in exact)

# On the six-frame example greedy is wrong, a beam of 8 is right, and a beam of 4 is still wrong.
best_transcript = max(table, key=table.get)
assert table[ctc_greedy_decode(probs_ctc)] < table[best_transcript]
wide = ctc_prefix_beam_search(probs_ctc, beam_width=8)
narrow = ctc_prefix_beam_search(probs_ctc, beam_width=4)
assert max(wide, key=wide.get) == best_transcript
assert max(narrow, key=narrow.get) != best_transcript
assert all(narrow[k] <= table[k] + 1e-12 for k in narrow)        # pruning can only lose probability mass
```

Beam search is a heuristic: a pruned prefix is gone for good, as the width-4 run shows. Because it builds the transcript left to right, an external [language model](./pre-transformer-nlp#language-models) can score each extension, ranking prefixes by a weighted sum such as $\log p_{\text{CTC}} + \lambda \log p_{\text{LM}} + \beta \cdot \text{length}$. This is called shallow fusion.

### The conditional independence assumption

The product over frames in the CTC formula is an assumption: given the audio, the symbol emitted at frame $t$ does not depend on the symbols emitted at other frames. The encoder sees the whole recording, so each frame is well informed about the *sound*. What the output layer cannot do is coordinate its choices.

The cost is specific. If the audio is ambiguous between "their" and "there", a model that conditions on its own earlier outputs commits to one spelling and finishes it, while nothing stops a CTC output layer from mixing the two. With no internal model of plausible text, CTC tends to produce spellings that sound right and relies on an external language model for the rest.

The assumption also buys something. All frames are predicted in one parallel pass with no decoding loop, so CTC models are fast, stream naturally with a causal encoder, and cannot run away into long invented passages. CTC remains in wide use as the output layer of fine-tuned self-supervised encoders, as an auxiliary loss for attention models, and for aligning known text to audio.

## Attention encoder-decoders and transducers

### Listen, attend and spell

The second answer to the alignment question is to not model alignment explicitly at all. "Listen, Attend and Spell" (Chan, Jaitly, Le and Vinyals, 2015) applied the [sequence-to-sequence model with attention](../deep-learning/architectures#attention) to speech. A *listener* (the encoder) is a pyramid of recurrent layers that reads filterbank features and reduces the frame rate as it goes. A *speller* (the decoder) emits one character at a time, each predicted from the characters already written and an attention-weighted average of the encoder outputs.

The model factorizes the transcript with the chain rule,

$$
p(y \mid x) = \prod_{u=1}^{U} p(y_u \mid y_1, \dots, y_{u-1}, x)
$$

and makes no independence assumption between output symbols, which the authors presented as the key difference from CTC. The decoder is a language model conditioned on audio: it learns spelling and common word sequences from the transcripts and stops by emitting an end-of-sequence token. With transformer blocks in place of recurrent layers this is the [encoder-decoder transformer](../llms/transformers#encoder-decoder-and-encoder-decoder) with cross-attention, the design Whisper uses.

The alignment is now soft and learned: the attention weights for each output token usually form a narrow bump that slides forward through the audio. Nothing forces that, and the failures follow from the freedom. On long or noisy recordings attention can lose its place, skipping a phrase or looping over one. The decoder can write fluent text the audio does not support, since nothing ties a token to a frame. And because it attends over the whole encoder output, the basic model needs the complete utterance before emitting anything. A common remedy for the first problem is to add a CTC loss on the encoder and combine both scores during beam search.

### Transducers

The third answer keeps CTC's explicit, monotonic, frame-by-frame alignment and removes its independence assumption. The **transducer**, introduced by Graves in 2012 with recurrent networks and widely known as the RNN-T, has three parts:

- an **encoder** that turns frames into vectors $f_t$, as in CTC;
- a **prediction network** that reads the labels emitted so far and produces a vector $g_u$, playing the role of a small language model;
- a **joint network** that combines $f_t$ and $g_u$ into a distribution over the vocabulary plus blank.

Decoding walks a grid. At the current frame $t$ with $u$ labels written, the joint network gives a distribution. Emitting a label appends it and stays on the same frame. Emitting blank moves to the next frame. No collapsing rule is needed, since a doubled letter is simply two emissions.

Every alignment is a staircase path with $T$ blanks and $U$ labels, and the likelihood sums over all of them with the same kind of dynamic program as CTC, now over the $(t, u)$ grid:

$$
\alpha(t, u) = \alpha(t-1, u)\, p(\text{blank} \mid t-1, u) + \alpha(t, u-1)\, p(y_u \mid t, u-1)
$$

The difference from CTC is in what the probabilities depend on. In CTC, $p_t$ depends only on the frame. Here each probability depends on $u$ as well, meaning on the labels already emitted, so the model can commit to "their" and finish it.

```python
def transducer_log_likelihood(log_probs, target, blank=BLANK):
    """log p(target | x). log_probs[t, u] is the joint network's output after t frames and u labels.
    Shape (T, U + 1, V). O(T * U) time and space, given the joint outputs."""
    T, U = log_probs.shape[0], len(target)
    alpha = np.full((T, U + 1), -np.inf)
    alpha[0, 0] = 0.0
    for t in range(T):
        for u in range(U + 1):
            if t > 0:        # arrived by emitting blank: next frame, same labels
                alpha[t, u] = np.logaddexp(alpha[t, u], alpha[t - 1, u] + log_probs[t - 1, u, blank])
            if u > 0:        # arrived by emitting label u: same frame, one more label
                alpha[t, u] = np.logaddexp(alpha[t, u], alpha[t, u - 1] + log_probs[t, u - 1, target[u - 1]])
    return float(alpha[T - 1, U] + log_probs[T - 1, U, blank])

def transducer_brute_force(log_probs, target, blank=BLANK):
    """Enumerate every staircase path: choose which of the first T + U - 1 steps emit labels."""
    T, U = log_probs.shape[0], len(target)
    total, n_paths = 0.0, 0
    for label_steps in itertools.combinations(range(T + U - 1), U):
        t = u = 0
        score = 0.0
        for step in range(T + U - 1):
            if step in label_steps:
                score += log_probs[t, u, target[u]]
                u += 1
            else:
                score += log_probs[t, u, blank]
                t += 1
        total += np.exp(score + log_probs[T - 1, U, blank])      # the final blank ends the utterance
        n_paths += 1
    return total, n_paths

rng_rnnt = np.random.default_rng(1)
target_rnnt = (2, 1, 2)
joint_logits = rng_rnnt.normal(size=(5, len(target_rnnt) + 1, 3))          # 5 frames, 3 labels, 3 symbols
joint_log_probs = joint_logits - np.log(np.exp(joint_logits).sum(axis=2, keepdims=True))
brute_rnnt, n_alignments = transducer_brute_force(joint_log_probs, target_rnnt)
assert n_alignments == 35                                                  # C(5 + 3 - 1, 3)
assert np.isclose(np.exp(transducer_log_likelihood(joint_log_probs, target_rnnt)), brute_rnnt)
```

The price is in training: the joint network is evaluated at every $(t, u)$ pair, giving $T \times (U+1) \times V$ outputs per utterance against CTC's $T \times V$. In exchange the transducer has label dependence like an attention decoder and strictly monotonic, frame-synchronous emission like CTC, which made it the standard choice for on-device dictation. He, Sainath and colleagues at Google reported in 2018 that a transducer beat a conventional CTC-based system there on both accuracy and latency.

| | CTC | Attention decoder | Transducer |
|---|---|---|---|
| Alignment | Explicit, monotonic, summed out | Soft, learned, unconstrained | Explicit, monotonic, summed out |
| Output depends on earlier outputs | No | Yes | Yes |
| Emits while audio arrives | Yes, with a causal encoder | Not in basic form | Yes, with a causal encoder |

Whatever the output side, recent encoders are usually transformer-based with convolution mixed in, as in the Conformer (Gulati and colleagues, 2020), which pairs self-attention for distant frames with convolution for local patterns.

### Streaming versus offline

**Offline** recognition sees the whole recording before producing anything, as when transcribing a file. **Streaming** recognition must emit words while the person is still speaking: live captions, dictation, voice assistants.

A streaming encoder must be causal or nearly so: each output frame may use all past frames and at most a small, fixed window of future ones. Every millisecond of that lookahead buys accuracy, since the end of a word often disambiguates its start, and costs a millisecond of delay.

The delay a user feels adds up from the encoder's lookahead and chunk size, the compute time per chunk, and **endpointing**, the decision that the speaker has finished. Endpointing is often the largest: wait 300 ms of silence and the system cuts people off mid-thought, wait a full second and every exchange feels sluggish.

## Self-supervised speech

Transcribed speech is expensive, and for most of the world's languages only a few hours exist. Untranscribed audio is nearly free. Self-supervised learning asks whether a model can learn the structure of speech from audio alone, so that little labeled data is needed afterward: the [pretrain-then-adapt recipe](../deep-learning/representation-learning#the-pretrain-then-adapt-recipe) that BERT follows for text.

BERT hides tokens and predicts them, but speech has no tokens to hide. The HuBERT paper names the obstacles: each utterance contains many sound units, there is no dictionary of them, and they have variable length with no marked boundaries. Predicting the raw masked spectrogram is a poor substitute, because most of the detail in a frame (the exact noise, the pitch, the room) is unpredictable and irrelevant to content. The two models below are two ways of inventing discrete targets.

### wav2vec 2.0

wav2vec 2.0 (Baevski, Zhou, Mohamed and Auli, 2020) has three parts. Strided convolutions read the *raw waveform* and output one latent vector about every 20 ms, a learned replacement for the log-mel front end. A transformer turns those latents into context vectors. And a quantizer maps each latent to an entry of a learned codebook.

Training masks spans of the latent sequence before the transformer sees them, covering roughly half the frames. At each masked position the transformer's output must identify the true quantized latent for that position among a set of distractors, which are quantized latents taken from other masked positions of the same utterance. This is a [contrastive objective](../deep-learning/representation-learning#infonce-as-a-classification-problem).

Each choice has a reason. Spans of about ten frames (around 200 ms) are masked because neighboring frames are nearly identical, so a single hidden frame could be filled in by copying. Distractors come from the same utterance because otherwise the model could win by recognizing the speaker or the room. Quantized targets give the model a finite set of things to aim at, which pushes it toward categories resembling speech sounds. And because the codebook is learned jointly, an extra loss rewards using all its entries, to prevent every frame collapsing onto one code.

In the paper's recipe each frame starts a ten-frame span with probability 0.065, and spans may overlap:

```python
rng_mask = np.random.default_rng(0)
n_latent = 200_000
span_starts = np.flatnonzero(rng_mask.random(n_latent) < 0.065)
masked = np.zeros(n_latent, dtype=bool)
for offset in range(10):
    masked[np.minimum(span_starts + offset, n_latent - 1)] = True

# A frame is unmasked only if none of the 10 possible span starts covering it fired.
assert abs(masked.mean() - (1 - (1 - 0.065) ** 10)) < 0.01        # about 49% of frames
```

### HuBERT

HuBERT (Hsu and colleagues, 2021) reaches the same goal with a simpler loss. Before training, run [k-means](../ml/clustering#k-means) on MFCC features of the unlabeled audio and give every frame the ID of its cluster. Then train a wav2vec-style encoder with masked spans to predict the cluster ID of each masked frame with ordinary cross-entropy, which is BERT's objective with invented tokens.

Why would predicting crude labels teach anything? Because they are *consistent*: similar sounds get the same ID wherever they occur. To guess the ID of a frame it cannot see, the model must learn how sounds follow each other, which is the phonetic and lexical structure of the language. Then the process repeats: cluster the trained model's hidden states, which are far better features than MFCCs, and train again on the new IDs.

### Why this made low-resource recognition work

After pretraining, add one linear layer and fine-tune with CTC on whatever transcribed speech exists. The encoder already separates speech sounds, so the labeled data only has to teach the mapping from sound categories to letters, not hearing itself. The wav2vec 2.0 paper reported usable English recognition from ten minutes of transcribed speech on top of tens of thousands of hours of unlabeled audio, and that with one hour it beat earlier systems trained on a hundred times more. A strong pretrained encoder also makes up for much of what CTC's independence assumption costs.

Quantized, the frame-level units these models learn become the semantic tokens of speech generation, as a later section shows.

## Whisper-style weakly supervised models

Self-supervision uses no labels. Whisper (Radford, Kim, Xu, Brockman, McLeavey and Sutskever, OpenAI, 2022) took the opposite bet: use an enormous amount of imperfect labels. The model is trained on 680,000 hours of audio paired with transcripts collected from the web, of which about 117,000 hours are in 96 languages other than English and about 125,000 hours pair non-English speech with English text. The transcripts are noisy, which is why this is called **weak supervision**.

### A plain architecture

Audio is resampled to 16 kHz and cut or padded to exactly 30 seconds. An 80-band log-mel spectrogram with 25 ms windows and a 10 ms hop gives 3,000 frames. Two convolution layers, the second with stride 2, turn those into 1,500 positions, one per 20 ms. A transformer encoder processes them, and a transformer decoder with cross-attention generates text tokens from a byte-level BPE vocabulary. It is a listen-attend-spell model trained with next-token cross-entropy. (The later large-v3 checkpoint uses 128 mel bands, so take the feature recipe from each model's configuration.)

The contribution is the data. A model trained on one clean benchmark learns that benchmark's microphones, accents and transcription style and degrades elsewhere. Whisper's reported strength is robustness: with no fine-tuning it holds up across datasets where benchmark-trained models fall apart.

### Task tokens

One decoder performs several tasks, selected by special tokens at the start of its output, in the same spirit as the [special tokens and chat templates](../llms/tokenization-and-pretraining#special-tokens-and-chat-templates) of language models:

```text
<|startoftranscript|> <|en|> <|transcribe|> <|notimestamps|> The quick brown fox ... <|endoftranscript|>
<|startoftranscript|> <|fr|> <|translate|>  <|0.00|> The weather is nice today. <|2.48|> ... <|endoftranscript|>
<|startoftranscript|> <|nospeech|> <|endoftranscript|>
```

- The **language token** is predicted by the model when it is not supplied, which makes language identification a by-product.
- **Transcribe** means write what was said in the spoken language. **Translate** means write it in English.
- In **timestamp** mode the decoder interleaves time tokens, quantized to 20 ms to match the encoder's resolution, before and after each segment of text.
- A **no-speech** token lets the model say that a window contains no speech, so it doubles as a voice activity detector.
- Text from the previous window can be supplied as a prefix, giving context across window boundaries.

Trained on transcripts with little normalization, the model outputs punctuation and capitalization directly.

### Known failure modes

**Hallucinated text.** The decoder is a language model that conditions on audio through attention. When the audio carries no clear speech (silence, music, noise, a long pause), the acoustic evidence is weak and the language model prior takes over, producing fluent text that nobody said. Koenecke and colleagues (2024) studied transcriptions from OpenAI's Whisper and found that about 1% of them contained whole invented phrases or sentences, more often for speakers with aphasia, whose speech includes longer pauses. A CTC model cannot fail this way, because it has no language model to fall back on. For high-stakes transcription, remove non-speech before decoding and keep the audio so a person can check.

**Long-form chunking.** The model sees 30 seconds at a time. Longer audio is handled by a loop: transcribe a window with timestamps, slide the window to start at the last predicted timestamp, repeat. A boundary can cut a word, a bad timestamp shifts everything after it, and conditioning on the previous window's text can carry an error forward, including a stuck repetition. The paper's decoder adds heuristics: beam search, retrying at a higher sampling temperature when the output's average log probability is low or it compresses too well under gzip (a cheap detector of repetition loops), and a no-speech threshold to skip silent windows.

**Other limits.** The fixed 30-second window and full-attention encoder make it an offline design, accuracy varies widely by language with the amount of training data, and decoder-predicted timestamps are less precise than a dedicated aligner's.

## Evaluating recognition

### Word error rate

The standard metric is **word error rate (WER)**. Align the system's output (the hypothesis) to the human transcript (the reference) with the fewest word-level edits, count substitutions $S$, deletions $D$ and insertions $I$, and divide by the number of reference words $N$:

$$
\text{WER} = \frac{S + D + I}{N}
$$

The numerator is the [edit distance](./pre-transformer-nlp#edit-distance) with words in place of characters, computed by the same dynamic program in $O(NM)$ time for a hypothesis of $M$ words. WER can exceed 1, because insertions are unbounded: a hallucinating system can add more words than the reference has.

```python
def edit_counts(ref, hyp):
    """(substitutions, deletions, insertions) of a minimum-cost alignment. O(len(ref) * len(hyp))."""
    rows, cols = len(ref) + 1, len(hyp) + 1
    best = [[None] * cols for _ in range(rows)]
    best[0][0] = (0, 0, 0, 0)                           # (cost, S, D, I)
    for i in range(rows):
        for j in range(cols):
            if i == 0 and j == 0:
                continue
            options = []
            if i > 0 and j > 0:
                c, s, d, n = best[i - 1][j - 1]
                miss = int(ref[i - 1] != hyp[j - 1])
                options.append((c + miss, s + miss, d, n))       # match or substitute
            if i > 0:
                c, s, d, n = best[i - 1][j]
                options.append((c + 1, s, d + 1, n))             # reference word missing: deletion
            if j > 0:
                c, s, d, n = best[i][j - 1]
                options.append((c + 1, s, d, n + 1))             # extra hypothesis word: insertion
            best[i][j] = min(options)
    return best[-1][-1][1:]

def word_error_rate(ref_text, hyp_text):
    ref, hyp = ref_text.split(), hyp_text.split()
    return sum(edit_counts(ref, hyp)) / len(ref)

def char_error_rate(ref_text, hyp_text):
    return sum(edit_counts(list(ref_text), list(hyp_text))) / len(ref_text)

assert edit_counts("the cat sat on the mat".split(), "the cat sit on mat".split()) == (1, 1, 0)
assert np.isclose(word_error_rate("the cat sat on the mat", "the cat sit on mat"), 2 / 6)
assert word_error_rate("a b c", "a b c") == 0.0
assert word_error_rate("hello", "hello hello hello there") == 3.0      # three insertions, one reference word
assert np.isclose(char_error_rate("the cat sat", "the cat sit"), 1 / 11)
```

When averaging over a test set, sum the errors and the reference lengths over all utterances and divide once. Averaging per-utterance WERs lets a two-word utterance count as much as a two-hundred-word one.

### Text normalization

WER compares strings, and the same speech can be written many ways. "Dr." or "doctor", "20" or "twenty", "okay" or "OK", with or without commas, British or American spelling. Every such difference is counted as an error unless both sides are normalized first.

```python
def normalize_basic(text):
    kept = "".join(ch for ch in text.lower() if ch.isalnum() or ch.isspace())
    return " ".join(kept.split())

def normalize_spoken(text, table=(("dr", "doctor"), ("20", "twenty"))):
    mapping = dict(table)
    return " ".join(mapping.get(w, w) for w in normalize_basic(text).split())

reference = "Dr. Lee paid 20 dollars."
hypothesis = "doctor lee paid twenty dollars"                 # every word was heard correctly

assert np.isclose(word_error_rate(reference, hypothesis), 4 / 5)
assert np.isclose(word_error_rate(normalize_basic(reference), normalize_basic(hypothesis)), 2 / 5)
assert word_error_rate(normalize_spoken(reference), normalize_spoken(hypothesis)) == 0.0
```

The same transcript scores 80%, 40% or 0% depending on the normalizer. So a WER is only meaningful together with its normalization, and two numbers from different papers are comparable only if they used the same one. The Whisper authors noted the risk in their own extensive normalizer: one tuned while looking at a model's outputs can end up favoring that model's style.

WER also weighs all words equally: dropping "the" and turning "can" into "can't" each cost one error, so for a specific application a task metric says more.

### Character error rate and real-time factor

**Character error rate (CER)** is the same computation over characters. It is the right metric for languages written without spaces between words, such as Chinese and Japanese, where "word" depends on a segmenter, and for languages with long compound or heavily inflected words, where one wrong ending makes a whole long word count as an error.

Speed is reported as the **real-time factor (RTF)**: processing time divided by audio duration. An RTF of 0.1 means an hour of audio takes six minutes. For streaming, an RTF below 1 is necessary, or the system falls further behind forever, but not sufficient: a system with a tiny RTF can still wait two seconds before showing each word. Streaming systems are judged on [per-word and final latency](../inference-serving/latency-and-throughput).

## Text-to-speech

**Text-to-speech (TTS)**, also called speech synthesis, is the reverse task: given text, produce a waveform that says it. One difference from recognition changes everything. Recognition maps many inputs to one output: every way of saying "hello" should give the same five letters. Synthesis maps one input to many valid outputs. The same sentence can be spoken fast or slow, flat or excited, in any voice. This is called the **one-to-many problem**, and most of TTS design is a response to it.

### The two-stage design

Going straight from a few dozen characters to 24,000 samples per second is a long jump, so the classic design splits it in two.

1. An **acoustic model** maps text to an intermediate representation, most often a mel spectrogram at around 80 to 100 frames per second. This stage decides which sounds occur and their **prosody**, the pattern of pitch, timing and loudness.
2. A **vocoder** maps the mel spectrogram to a waveform. This stage fills in what the mel spectrogram discarded, the phase and the fine spectral detail.

The split works because the problems differ in kind: the first is a sequence problem about language and needs transcribed speech, the second is a local signal problem that can be trained on any recordings. Tacotron 2 (Shen and colleagues, 2017) fixed this design in people's minds: a sequence-to-sequence network with attention predicts mel frames from characters, and a WaveNet conditioned on those frames produces the audio.

Before either stage, a text front end decides what the words are: "Dr." may be "doctor" or "drive", and "1995" reads differently as a year and as a quantity.

### Autoregressive acoustic models

An autoregressive acoustic model generates mel frames one after another, each conditioned on the frames so far and, through attention, on the text. Like a language model, each step commits to one continuation and later frames stay consistent with it. Its weaknesses are those of attention. If the attention loses its place the model skips or repeats words, generation takes one sequential step per frame, and there is no handle for asking that the third word be longer.

### Non-autoregressive models and duration prediction

A non-autoregressive model produces all frames in one parallel pass, which raises the alignment question in a new form: if 12 phonemes go in and 200 frames must come out, which frames belong to which phoneme?

FastSpeech (Ren and colleagues, 2019) answered with an explicit **duration predictor**: a small network that predicts, for each phoneme, how many frames it should last. A **length regulator** then repeats each phoneme's hidden vector that many times, and further layers turn the expanded sequence into mel frames in parallel.

```python
def length_regulate(phoneme_vectors, durations):
    """Repeat each phoneme's vector for its number of frames. Returns (sum(durations), dim)."""
    return np.repeat(phoneme_vectors, durations, axis=0)

phoneme_vectors = np.arange(12.0).reshape(4, 3)          # 4 phonemes, 3-dimensional vectors
durations = np.array([3, 7, 0, 5])                       # frames per phoneme; one phoneme is skipped
frames_tts = length_regulate(phoneme_vectors, durations)

assert frames_tts.shape == (15, 3)
assert np.array_equal(frames_tts[2], phoneme_vectors[0]) and np.array_equal(frames_tts[3], phoneme_vectors[1])
assert np.array_equal(frames_tts[-1], phoneme_vectors[3])
```

The alignment is now hard and monotonic by construction, so the model cannot skip or repeat words, and speaking rate becomes a dial. FastSpeech took its training durations from the attention weights of an autoregressive teacher. FastSpeech 2 dropped the teacher and extracted durations, pitch and energy from the recordings themselves.

### The one-to-many problem, concretely

Parallel generation trained with a plain regression loss has a characteristic failure. If the same text appears in the training data with different prosodies, the prediction that minimizes mean squared error is their *average*, and the average of several lively renditions is a dull one. Below, one sentence has a rising contour (a question) and a falling one (a statement), and the best single prediction is flat.

```python
steps_tts = np.linspace(0.0, 1.0, 50)
rising = 120.0 + 60.0 * steps_tts                        # pitch in Hz: a question
falling = 180.0 - 60.0 * steps_tts                       # the same words as a statement

def two_way_loss(pred):
    return 0.5 * np.mean((pred - rising) ** 2) + 0.5 * np.mean((pred - falling) ** 2)

mean_contour = 0.5 * (rising + falling)                  # the minimizer of expected squared error
assert two_way_loss(mean_contour) < two_way_loss(rising)
assert two_way_loss(mean_contour) < two_way_loss(falling)
assert np.allclose(mean_contour, 150.0) and rising.std() > 15.0     # the "best" answer is a monotone
```

The same averaging blurs the spectrogram, which listeners hear as muffled speech. There are three families of remedy.

- **Give the model the missing information.** FastSpeech 2 predicts pitch and energy per phoneme along with duration and feeds them to the decoder. In training the true values are supplied, so the decoder is told whether the contour rises or falls and no longer has to guess.
- **Generate sequentially and sample**, as autoregressive models do, including the codec language models of the next section.
- **Use a generative model that represents a distribution.** VITS (Kim, Kong and Son, 2021) combines a [variational autoencoder](../deep-learning/generative-models#from-autoencoders-to-vaes), normalizing flows and adversarial training, with a stochastic duration predictor so that even rhythm varies between samples. Newer systems use [diffusion](../deep-learning/generative-models#diffusion-models) or [flow matching](../deep-learning/generative-models#flow-matching): Voicebox (Le and colleagues, 2023) is a flow-matching model trained to fill in a masked stretch of speech given the surrounding audio and the text. Different starting noise gives a different, equally sharp rendition.

### Neural vocoders

All vocoders map mel frames to a waveform. They differ in how they trade speed for quality.

**Autoregressive: WaveNet.** WaveNet (van den Oord and colleagues, 2016) models the waveform one sample at a time. Each sample is mu-law companded to one of 256 values, so the output is a 256-way classification given all previous samples and the conditioning features, computed by a stack of causal convolutions whose dilation doubles from layer to layer. The quality was a step change, at the cost of one network evaluation per sample: 16,000 or more sequential steps per second of audio.

**GAN vocoders: HiFi-GAN.** A [generative adversarial network](../deep-learning/generative-models#gans) can produce the whole waveform in one pass. HiFi-GAN (Kong, Kim and Bae, 2020) upsamples the mel spectrogram with transposed convolutions until it reaches the audio rate. Its discriminators carry the insight: one set views the waveform at several time scales, and another lines up samples a fixed period apart, for several prime periods, because getting periodic components right is what makes audio sound clean. The result runs far faster than real time on a GPU, and a small version does so on a CPU.

**Diffusion and flow vocoders.** DiffWave (Kong and colleagues, 2020) starts from white noise the length of the waveform and denoises it over a fixed number of steps, conditioned on the mel spectrogram. Each step is parallel across time, so it is far faster than WaveNet, but it needs several passes where a GAN needs one. Flow-matching vocoders do the same with straighter paths and fewer steps, and both avoid adversarial instability.

### Evaluating synthesis

There is no reference waveform to compare with, since many different outputs are correct. The standard measure is the **mean opinion score (MOS)**: listeners rate each clip for naturalness on a scale from 1 (bad) to 5 (excellent), and the ratings are averaged.

MOS is easy to misread. A score is relative to the listeners, the instructions and above all the other systems in the same test, so a 4.3 in one paper and a 4.1 in another say nothing about which system is better. The scale saturates: Tacotron 2 already reported a MOS within a few hundredths of professional recordings in 2017, on short read sentences. And a clip can sound perfectly human and say the wrong word.

So MOS is reported with confidence intervals and supplemented. Intelligibility is checked by transcribing the output with a recognizer and computing WER against the input text. For voice cloning, similarity is the cosine between speaker embeddings of the output and the target voice.

## Neural audio codecs and audio tokens

### From compression to tokens

A **codec** is a coder-decoder pair: the coder compresses audio to a small bitstream and the decoder reconstructs it. A **neural audio codec** learns both halves. SoundStream (Zeghidour and colleagues, 2021) set the template that EnCodec (Défossez and colleagues, 2022) and later codecs follow:

- a convolutional **encoder** that downsamples the waveform to a low frame rate, for example 75 vectors per second for 24 kHz audio;
- a **quantizer** that replaces each vector with a few integers;
- a convolutional **decoder** that turns the quantized vectors back into a waveform.

The three are trained together with reconstruction and adversarial losses, so the decoder is in effect a vocoder whose input is codes. These codecs were built for compression, but their integers are discrete tokens, and discrete tokens are what language models consume.

### Residual vector quantization

**Vector quantization** replaces a vector by the nearest entry in a learned table called a **codebook**, and stores only that entry's index. A codebook of 1,024 entries costs $\log_2 1024 = 10$ bits per vector.

Ten bits per frame is far too coarse. A codec at 6 kilobits per second and 75 frames per second spends 80 bits on each frame, and a single codebook with $2^{80}$ entries is impossible. **Residual vector quantization (RVQ)** spends the bits in stages. The first codebook quantizes the vector. The second quantizes what the first got wrong, the *residual*, and so on. The decoder adds up the chosen entries.

<figure>
<svg viewBox="0 0 360 290" width="360" role="img" aria-label="Residual vector quantization in three stages. An encoder frame vector x goes to stage one, which finds the nearest entry c1 in codebook one and outputs index i1. Stage two finds the nearest entry c2 to the residual x minus c1 and outputs index i2. Stage three does the same for x minus c1 minus c2 and outputs i3. The decoder receives the sum c1 plus c2 plus c3. Three indices of ten bits each cost thirty bits per frame.">
  <g fill="none" stroke="currentColor" stroke-width="1.3">
    <rect x="10" y="10" width="230" height="28" rx="4"/>
    <rect x="10" y="62" width="230" height="28" rx="4"/>
    <rect x="10" y="114" width="230" height="28" rx="4"/>
    <rect x="10" y="166" width="230" height="28" rx="4"/>
    <rect x="10" y="218" width="230" height="28" rx="4" stroke-width="2"/>
    <path d="M125 38 L125 56 M125 90 L125 108 M125 142 L125 160 M125 194 L125 212"/>
    <path d="M240 76 L268 76 M240 128 L268 128 M240 180 L268 180"/>
  </g>
  <g fill="currentColor">
    <path d="M121 55 L129 55 L125 62 Z"/><path d="M121 107 L129 107 L125 114 Z"/><path d="M121 159 L129 159 L125 166 Z"/><path d="M121 211 L129 211 L125 218 Z"/>
    <path d="M267 72 L267 80 L274 76 Z"/><path d="M267 124 L267 132 L274 128 Z"/><path d="M267 176 L267 184 L274 180 Z"/>
  </g>
  <g fill="currentColor" font-size="12" text-anchor="middle">
    <text x="125" y="28">encoder frame x</text>
    <text x="125" y="80">stage 1: nearest c1 to x</text>
    <text x="125" y="132">stage 2: nearest c2 to x - c1</text>
    <text x="125" y="184">stage 3: nearest c3 to x - c1 - c2</text>
    <text x="125" y="236">decoder input: c1 + c2 + c3</text>
    <text x="180" y="274">3 indices of 10 bits = 30 bits per frame</text>
  </g>
  <g fill="currentColor" font-size="12">
    <text x="280" y="80">index i1</text>
    <text x="280" y="132">index i2</text>
    <text x="280" y="184">index i3</text>
  </g>
</svg>
<figcaption>Residual vector quantization. Each stage quantizes what the previous stages left over and contributes one index. Early stages carry the coarse content, later stages add progressively finer corrections.</figcaption>
</figure>

Eight codebooks of 1,024 entries store 8,192 vectors and express $1024^8 = 2^{80}$ combinations. The stages run from coarse to fine, so dropping the last few indices still decodes, at lower quality. SoundStream trains with random numbers of stages switched off so that one model serves several bitrates.

The numpy version fits each stage's codebook with k-means on the residuals of the stage before. The error must fall with every stage: each entry is the mean of the residuals assigned to it, and subtracting a group's mean never increases its squared size.

```python
def nearest_code(x, codebook):
    d2 = ((x[:, None, :] - codebook[None, :, :]) ** 2).sum(axis=2)
    return d2.argmin(axis=1)

def fit_codebook(x, size, rng, iters=15):
    """A few rounds of k-means: assign to the nearest entry, move each entry to the mean of its points."""
    codebook = x[rng.choice(len(x), size=size, replace=False)].copy()
    for _ in range(iters):
        assign = nearest_code(x, codebook)
        for k in range(size):
            if np.any(assign == k):
                codebook[k] = x[assign == k].mean(axis=0)
    return codebook

def rvq_fit(x, n_stages, size, rng):
    codebooks, residual = [], x.copy()
    for _ in range(n_stages):
        cb = fit_codebook(residual, size, rng)
        residual = residual - cb[nearest_code(residual, cb)]     # what this stage failed to capture
        codebooks.append(cb)
    return codebooks

def rvq_encode(x, codebooks):
    codes, residual = [], x.copy()
    for cb in codebooks:
        idx = nearest_code(residual, cb)
        residual = residual - cb[idx]
        codes.append(idx)
    return np.stack(codes, axis=1)                               # (n_frames, n_stages) integers

def rvq_decode(codes, codebooks, n_stages=None):
    n_stages = codes.shape[1] if n_stages is None else n_stages
    return sum(codebooks[q][codes[:, q]] for q in range(n_stages))

rng_rvq = np.random.default_rng(0)
latents = rng_rvq.normal(size=(2000, 8)) @ rng_rvq.normal(size=(8, 8))    # stand-in for encoder frames
books = rvq_fit(latents, n_stages=4, size=16, rng=rng_rvq)
codes = rvq_encode(latents, books)
assert codes.shape == (2000, 4) and codes.max() < 16             # 4 indices of 4 bits per frame

errors = [np.mean((latents - rvq_decode(codes, books, q)) ** 2) for q in range(1, 5)]
assert errors[0] < np.mean(latents ** 2)
assert all(later < earlier for earlier, later in zip(errors, errors[1:]))   # every stage helps
assert errors[-1] < 0.5 * errors[0]                              # decoding from fewer stages is coarser

def codec_bitrate(frames_per_second, n_codebooks, codebook_size):
    return frames_per_second * n_codebooks * np.log2(codebook_size)

assert codec_bitrate(75, 8, 1024) == 6000.0                      # 75 Hz, 8 codebooks of 1,024: 6 kbps
assert codec_bitrate(12.5, 8, 2048) == 1100.0                    # 12.5 Hz, 8 codebooks of 2,048: 1.1 kbps
assert 24000 * 16 / codec_bitrate(75, 8, 1024) == 64.0           # 64 times smaller than 16-bit PCM at 24 kHz
```

In a real codec the codebooks are trained with the encoder and decoder. Choosing the nearest entry is not differentiable, so the gradient is copied straight through the quantizer. The bitrate formula is the whole accounting: frames per second, times codebooks per frame, times bits per index. Both asserted configurations are real: the EnCodec setting used by VALL-E and the Mimi codec used by Moshi.

### Codec language models

Once audio is a grid of integers, a transformer trained with [next-token prediction](../llms/tokenization-and-pretraining#the-objective-predict-the-next-token) can model it, and generating audio becomes sampling tokens and running the codec decoder. Such a model is called a **codec language model**. Sampling one token at a time also sidesteps the one-to-many problem: nothing gets averaged.

The obstacle is the token count. At 75 frames per second with 8 codebooks, one second of audio is 600 tokens, where one second of speech is two or three words. Several arrangements avoid flattening the grid:

- **Coarse first, then fine.** VALL-E (Wang and colleagues, 2023) uses an autoregressive transformer for the first codebook only, then a non-autoregressive model that fills in codebooks two through eight, one codebook at a time, each conditioned on the ones before.
- **Interleaving patterns.** MusicGen (Copet and colleagues, 2023) uses a single transformer over several parallel token streams, offset against each other so that one model step predicts one token from each codebook.
- **A small model inside each step.** Moshi (Défossez and colleagues, 2024) runs a large transformer once per frame and a small "depth" transformer that generates that frame's codebook indices in order.

### Semantic and acoustic tokens

Codec tokens are trained to reconstruct sound, so they describe *how the audio sounds*: voice, pitch, room, noise. They are called **acoustic tokens**. The words are in there, but spread thinly, and a model trained only on them drifts into babble over longer spans.

AudioLM (Borsos and colleagues, 2022) added a second token type. **Semantic tokens** are cluster IDs of the hidden states of a self-supervised speech model of the wav2vec and HuBERT kind. Those representations follow phonetic content and largely ignore who is speaking. AudioLM generates semantic tokens first, which fix what is said, then acoustic tokens conditioned on them, which fix how it sounds. Trained with no transcripts, it continues a few seconds of speech in the same voice.

Later codecs blur the line: Mimi trains its first codebook to match a self-supervised model's features, so the first token of each frame is semantic and the rest acoustic.

### Voice cloning and consent

Prompting works for audio as it does for text. Give a codec language model three seconds of someone's speech as acoustic tokens, then the text to be spoken, and it continues in the same voice. This is zero-shot voice cloning, which VALL-E demonstrated with a three-second prompt and no fine-tuning.

The capability and the harm are the same thing. A few seconds of a person's voice is easy to obtain, and a convincing clone enables impersonation fraud, fabricated statements attributed to real people, and use of a performer's voice without permission. It also weakens voice as an authentication factor: the VALL-E authors themselves note the model could be misused to spoof voice identification.

The mitigations are partial. Providers require evidence of consent, embed inaudible watermarks and train detectors, but watermarks only mark audio from cooperating systems and detectors lag behind new generators. The working rules: clone a voice only with the speaker's informed consent, disclose synthetic speech where listeners could be misled, and do not treat a voice match as proof of identity.

## Speech in and out of LLMs

### The cascade

The straightforward way to give a language model a voice is a **cascade**: a recognizer turns the user's audio into text, the language model writes a reply, and a text-to-speech system reads it aloud. Each part can be replaced independently, and the text in the middle is a convenient place to log, filter and call tools. It has two problems.

**Text is a narrow channel.** A transcript keeps the words and discards how they were said: tone, emphasis, hesitation, laughter, the dog barking in the background. "Oh, great." said warmly and said bitterly are the same characters. On the way out, the synthesizer must guess a delivery with no knowledge of how the user sounded.

**Latency adds up, and turns are rigid.** The recognizer must decide the user has finished, the language model must produce its first words, and the synthesizer its first audio. The design also assumes strict alternation, and real conversation overlaps: people interject "mm-hm" without wanting the floor, and interrupt. A cascade handles interruption (barge-in) with added machinery: keep listening while speaking, cancel the echo of its own voice, stop the synthesizer, and tell the language model how much of its reply was heard.

### Audio as input: the projector pattern

A first step beyond the cascade keeps text output but lets the model hear. An audio encoder turns the recording into vectors, and a small adapter downsamples them and maps them into the language model's embedding space, next to the text embeddings. This is the [projector design](../computer-vision/vision-language-models#design-1-a-projector-into-the-embedding-space) of vision-language models with audio frames in place of image patches, and it lets the model answer what a transcript cannot: who sounds angry, what instrument is playing. At 50 vectors per second a minute of audio costs 3,000 context positions, so adapters reduce the rate.

### Native audio models

A **native audio model** (also called speech-to-speech) reads and writes audio tokens directly, which is the audio counterpart of [early fusion with discrete image tokens](../computer-vision/vision-language-models#design-4-early-fusion-with-discrete-image-tokens).

<figure>
<svg viewBox="0 0 360 226" width="360" role="img" aria-label="Two designs for a voice assistant. Top, a cascade: audio goes into a speech recognizer, text goes into a language model, text goes into a text-to-speech system, and audio comes out. Bottom, a native audio model: audio goes into a codec encoder, tokens go into a language model, tokens go into a codec decoder, and audio comes out.">
  <g fill="none" stroke="currentColor" stroke-width="1.3">
    <rect x="50" y="28" width="70" height="34" rx="4"/>
    <rect x="150" y="28" width="60" height="34" rx="4"/>
    <rect x="240" y="28" width="70" height="34" rx="4"/>
    <path d="M14 45 L43 45 M120 45 L143 45 M210 45 L233 45 M310 45 L343 45"/>
    <rect x="50" y="142" width="70" height="34" rx="4"/>
    <rect x="150" y="142" width="60" height="34" rx="4" stroke-width="2"/>
    <rect x="240" y="142" width="70" height="34" rx="4"/>
    <path d="M14 159 L43 159 M120 159 L143 159 M210 159 L233 159 M310 159 L343 159"/>
  </g>
  <g fill="currentColor">
    <path d="M42 41 L42 49 L49 45 Z"/><path d="M142 41 L142 49 L149 45 Z"/><path d="M232 41 L232 49 L239 45 Z"/><path d="M342 41 L342 49 L349 45 Z"/>
    <path d="M42 155 L42 163 L49 159 Z"/><path d="M142 155 L142 163 L149 159 Z"/><path d="M232 155 L232 163 L239 159 Z"/><path d="M342 155 L342 163 L349 159 Z"/>
  </g>
  <g fill="currentColor" font-size="12" text-anchor="middle">
    <text x="85" y="49">recognizer</text>
    <text x="180" y="49">LLM</text>
    <text x="275" y="49">TTS</text>
    <text x="28" y="80">audio</text>
    <text x="132" y="80">text</text>
    <text x="222" y="80">text</text>
    <text x="328" y="80">audio</text>
    <text x="180" y="102">tone and timing are lost at each text hop</text>
    <text x="85" y="163">encoder</text>
    <text x="180" y="163">LLM</text>
    <text x="275" y="163">decoder</text>
    <text x="28" y="194">audio</text>
    <text x="132" y="194">tokens</text>
    <text x="222" y="194">tokens</text>
    <text x="328" y="194">audio</text>
    <text x="180" y="216">audio tokens in and out, text optional</text>
  </g>
  <g fill="currentColor" font-size="12" font-weight="bold">
    <text x="14" y="18">Cascade</text>
    <text x="14" y="130">Native audio model</text>
  </g>
</svg>
<figcaption>A cascade passes only text between its stages. A native audio model keeps the signal as audio tokens from end to end, so one model can react to how something was said and decide how to say its reply.</figcaption>
</figure>

Moshi is a published example. Its authors describe the cascade's problems in the same terms: delay of several seconds, non-linguistic information lost in text, and turn segmentation that cannot represent overlapping speech. Their model treats the user's audio and its own as two parallel token streams that both advance every frame, so the model has no turns at all. A system that listens and speaks simultaneously is called **full-duplex**, and interruptions and backchannels are ordinary patterns in its two streams. The paper reports a theoretical latency of 160 ms.

The paper also shows what is hard. Audio tokens carry less meaning each than text tokens, so linguistic quality suffers. Moshi's fix is to predict a time-aligned stream of text tokens for its own speech ahead of each frame's audio tokens, which the authors call an inner monologue: the text is the plan and the audio tokens render it.

Native models win on latency, expressiveness and turn-taking. Cascades win on modularity, on the quality of the best text models, on training data (text is plentiful, conversational audio is scarce), and on inspectability, since a transcript is easy to audit and a stream of audio tokens is not.

## Beyond speech in brief

**Speaker recognition.** Verifying or identifying *who* is speaking uses a network that maps a variable-length recording to one fixed-size vector, a speaker embedding, by pooling frame-level features over time. The x-vector system (Snyder and colleagues, 2018) is the classic example. Two recordings count as the same speaker when their embeddings' similarity passes a threshold, the false-accept versus false-reject trade of any [thresholded classifier](../ml/evaluation-metrics#thresholds-one-model-many-classifiers).

**Diarization** answers "who spoke when" in a recording with several speakers. The traditional recipe is a pipeline: detect speech, cut it into short segments, embed each segment, and [cluster](../ml/clustering) the embeddings so that each cluster is one speaker. Overlapping speech is the hard part, since a segment with two voices belongs to no single cluster.

**Audio classification** (detecting a wake word, tagging a clip as "dog bark") treats the log-mel spectrogram as an image. Convolutional networks were the standard, and the Audio Spectrogram Transformer (Gong, Chung and Glass, 2021) showed that a vision transformer applied to spectrogram patches works with no convolution. Clips often contain several sounds, so tagging is usually multi-label.

**Music generation** uses the machinery of the codec section with harder constraints: higher sample rates, stereo, and structure over minutes (a chorus that returns) where speech needs coherence over seconds. MusicGen is a codec language model conditioned on text or a melody.

## Common traps

- **Feeding audio at the wrong sample rate or with the wrong feature recipe.** Nothing crashes, every frequency lands in the wrong mel band, and accuracy collapses.
- **Applying CTC's rule in the wrong order.** Merge repeats first, then remove blanks. The other order turns "hello" into "helo".
- **Thinking CTC picks the best alignment.** The loss sums over all of them, and the best path can differ from the best transcript.
- **Forgetting the length constraint.** CTC needs at least as many frames as labels, plus one for each doubled label. Too much downsampling gives infinite loss on fast speech.
- **Confusing the two blanks.** CTC's blank separates repeats and fills time. A transducer's blank means "advance to the next frame". Neither is silence or a space character.
- **Treating a low real-time factor as low latency.** A fast offline model still has to wait for the end of the audio.
- **Comparing WERs computed with different normalization**, or averaging per-utterance WERs so that short utterances dominate.
- **Trusting an encoder-decoder transcript of silence or music.** The decoder can invent fluent text.
- **Training a parallel TTS model with plain regression.** It learns the average rendition.
- **Treating a matching voice as proof of identity.** A few seconds of audio is enough to clone it.

## Explain it simply

Sound reaches a computer as a very long list of numbers, thousands for every second, and no single number means anything. So the first step is to chop the recording into slices a few hundredths of a second long and describe each by how much low, middle and high pitch it contains. That turns sound into a picture, time running across and pitch running up, which is what the model reads.

To write down what was said, the model must work out which slices belong to which letter, and nobody tells it. One approach writes a letter or a "nothing new" mark for every slice, then squeezes out repeats and marks. Another writes the sentence letter by letter while glancing back at the picture. A third walks through the slices in order, deciding at each whether to write or move on.

Speaking runs in reverse, with a twist: there are many right ways to say a sentence, so the model must choose one, not blend them. The newest idea is to squash sound into a short string of code numbers, so a language model can read and write sound the way it reads and writes words. That lets one model listen and talk directly, and copy a voice from a few seconds of it, which is why consent matters.

**Analogy.** A stenographer listens to a continuous stream and writes discrete words without anyone marking where each starts: that is recognition, and CTC's blank is the hand hovering between keystrokes. An actor must pick one delivery of a script out of many: that is synthesis, and averaging every possible reading gives a monotone. Sheet music is the codec: compact symbols from which a performance can be rebuilt. A cascade voice assistant is three people passing written notes, so the tone of voice never gets through, where a native audio model is one person who listens and answers.

## Practice questions

1. A 12-second recording is sampled at 16 kHz. How many samples is it? How many frames does a 25 ms window with a 10 ms hop produce (with no padding), and how many positions remain after a convolution with stride 2?
2. Collapse the CTC path `a a _ a b b _`. What is the smallest number of frames that can produce "hello", and why?
3. A CTC model outputs, on each of three frames, blank with probability 0.55 and "a" with probability 0.45. What does greedy decoding return, and what are the probabilities of the transcripts "", "a" and "aa"?
4. Compare CTC, attention encoder-decoders and transducers on what each assumes about alignment. Which would you choose for live captions on a phone, and why?
5. The reference is "turn the lights off in the kitchen" and the hypothesis is "turn lights of in the the kitchen". Count substitutions, deletions and insertions and compute the WER. Then explain why a WER from another paper may not be comparable with yours.
6. A non-autoregressive TTS model trained with mean squared error produces flat, muffled speech. Explain the cause and give two remedies.
7. A codec runs at 50 frames per second with 4 codebooks of 1,024 entries each. What is its bitrate, how many tokens represent a 10-second clip, and how does the bitrate compare with 16-bit PCM at 16 kHz?
8. What does a cascaded voice assistant lose compared with a native audio model, and what are two reasons a team might still choose the cascade?

::: details Answers
1. $12 \times 16{,}000 = 192{,}000$ samples. The window is 400 samples and the hop 160, so there are $1 + \lfloor (192{,}000 - 400) / 160 \rfloor = 1{,}198$ frames, about 100 per second. Stride 2 leaves about 599 positions, one per 20 ms.
2. Merging repeats gives `a _ a b _`, and removing blanks gives "aab". "hello" needs 6 frames: five letters plus one blank between the two l's, since adjacent identical symbols would merge.
3. Greedy picks blank on every frame and returns "" (path probability $0.55^3 \approx 0.166$). The empty transcript has only that path, so its probability is 0.166. "aa" has one path, `a _ a`, with probability $0.45 \times 0.55 \times 0.45 \approx 0.111$. "a" gets the remaining six paths: $3 (0.45)(0.55)^2 + 2 (0.45)^2 (0.55) + 0.45^3 \approx 0.722$. The most likely transcript is "a", which greedy misses.
4. CTC assumes a monotonic alignment with one symbol per frame, summed over all paths, and independent outputs. Attention assumes nothing: the alignment is soft and unconstrained, and each token depends on earlier tokens. A transducer assumes a monotonic alignment summed over staircase paths, with each emission depending on earlier labels. For live captions choose a transducer (or CTC) with a causal encoder: it emits words as frames arrive and cannot skip or loop. A basic attention decoder needs the whole utterance first.
5. Align: turn = turn, "the" deleted, lights = lights, "off" to "of" substituted, in = in, the = the, extra "the" inserted, kitchen = kitchen. $S = 1$, $D = 1$, $I = 1$, $N = 7$, so WER is $3/7 \approx 43\%$. Another paper may have normalized case, punctuation, numbers and abbreviations differently or averaged per utterance, which changes the number with no change in the model.
6. The same text has many valid renditions (the one-to-many problem), and the prediction that minimizes squared error is their average, which has flattened pitch and a blurred spectrum. Remedies: condition the decoder on explicit duration, pitch and energy so its inputs resolve the ambiguity, or use a model that samples from a distribution, such as an autoregressive, diffusion or flow-matching model.
7. $50 \times 4 \times 10 = 2{,}000$ bits per second, or 2 kbps. A 10-second clip is $10 \times 50 \times 4 = 2{,}000$ tokens. PCM at 16 kHz and 16 bits is 256,000 bits per second, so the codec is 128 times smaller.
8. On input it loses everything text cannot carry (tone, emphasis, emotion, non-speech sounds), and on output it has to guess delivery. It adds the latencies of endpointing, recognition, generation and synthesis, and it assumes strict turns, so overlap and interruptions need special handling. Reasons to choose it anyway: each component can be tested and replaced separately and the best text models can be used, and the text in the middle is easy to log, filter, audit and connect to tools.
:::

## Further reading

- Jurafsky and Martin, [Speech and Language Processing (3rd edition draft)](https://web.stanford.edu/~jurafsky/slp3/). Free online, with chapters on feature extraction, speech recognition and text-to-speech.
- Hannun, [Sequence Modeling with CTC](https://distill.pub/2017/ctc) (Distill, 2017).
- Graves, Fernández, Gomez and Schmidhuber, [Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks](https://mediatum.ub.tum.de/doc/1292048/341531.pdf) (ICML 2006).
- Chan, Jaitly, Le and Vinyals, [Listen, Attend and Spell](https://arxiv.org/abs/1508.01211) (2015). The attention encoder-decoder for speech.
- Graves, [Sequence Transduction with Recurrent Neural Networks](https://arxiv.org/abs/1211.3711) (2012), the transducer, and He et al., [Streaming End-to-end Speech Recognition For Mobile Devices](https://arxiv.org/abs/1811.06621v1) (2018), its use on device.
- Baevski, Zhou, Mohamed and Auli, [wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations](https://arxiv.org/abs/2006.11477v2) (2020), and Hsu et al., [HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units](https://ar5iv.labs.arxiv.org/html/2106.07447) (2021).
- Radford et al., [Robust Speech Recognition via Large-Scale Weak Supervision](https://ar5iv.labs.arxiv.org/html/2212.04356) (2022). Whisper.
- Koenecke et al., [Careless Whisper: Speech-to-Text Hallucination Harms](https://arxiv.org/abs/2402.08021) (2024).
- Shen et al., [Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions](https://arxiv.org/abs/1712.05884) (2017), which is Tacotron 2; Ren et al., [FastSpeech](https://arxiv.org/abs/1905.09263) (2019) and [FastSpeech 2](https://arxiv.org/abs/2006.04558) (2020).
- Kim, Kong and Son, [Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech](https://arxiv.org/abs/2106.06103) (2021), which is VITS; Le et al., [Voicebox: Text-Guided Multilingual Universal Speech Generation at Scale](https://arxiv.org/abs/2306.15687) (2023).
- van den Oord et al., [WaveNet: A Generative Model for Raw Audio](https://arxiv.org/abs/1609.03499) (2016); Kong, Kim and Bae, [HiFi-GAN](https://arxiv.org/abs/2010.05646) (2020); Kong et al., [DiffWave: A Versatile Diffusion Model for Audio Synthesis](https://arxiv.org/abs/2009.09761) (2020).
- Zeghidour et al., [SoundStream: An End-to-End Neural Audio Codec](https://arxiv.org/abs/2107.03312) (2021), and Défossez et al., [High Fidelity Neural Audio Compression](https://arxiv.org/abs/2210.13438) (2022), which is EnCodec.
- Borsos et al., [AudioLM: a Language Modeling Approach to Audio Generation](https://arxiv.org/abs/2209.03143) (2022); Wang et al., [Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers](https://arxiv.org/abs/2301.02111) (2023), which is VALL-E; Copet et al., [Simple and Controllable Music Generation](https://arxiv.org/abs/2306.05284) (2023), which is MusicGen.
- Défossez et al., [Moshi: a speech-text foundation model for real-time dialogue](https://arxiv.org/abs/2410.00037) (2024).
- Snyder et al., [X-Vectors: Robust DNN Embeddings for Speaker Recognition](https://danielpovey.com/files/2018_icassp_xvectors.pdf) (ICASSP 2018), and Gong, Chung and Glass, [AST: Audio Spectrogram Transformer](https://arxiv.org/abs/2104.01778) (2021).
