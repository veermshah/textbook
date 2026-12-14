---
title: "Modern LLM architectures"
description: "What changed since the 2017 transformer: RMSNorm, SwiGLU, RoPE and context extension, GQA and MLA, FlashAttention, MoE, Mamba and multi-token prediction."
seoTitle: "Modern LLM architectures: GQA, MLA, MoE, Mamba"
reviewed: "2026-12-13"
---

# Modern LLM architectures

A **modern LLM architecture** is the 2017 decoder-only transformer plus a set of changes that make it cheaper to train, cheaper to serve and able to read longer inputs. The skeleton is the same; the normalization, the MLP, the position encoding, the attention layout and sometimes the whole sequence mixer have been swapped for better parts.

## Where this fits

[Transformers in detail](./transformers) built the original block from scratch: attention, MLP, residuals, LayerNorm, and RoPE in its basic form. [Tokenization, pretraining and scaling](./tokenization-and-pretraining) trained it. This chapter is the diff between that textbook model and the open models people actually run today, with the reason behind every change.

Almost every change answers one of three pressures:

1. **Training stability at scale.** Deep, wide models diverge easily. Pre-norm and RMSNorm help.
2. **Quality per FLOP.** Gated MLPs and mixture-of-experts layers buy more model for the same compute.
3. **Memory traffic at inference.** Decode is limited by bytes moved, not arithmetic ([Prefill, decode and the KV cache](../inference-serving/prefill-and-decode)). GQA, MLA, sliding windows, FlashAttention and state space models all shrink or avoid memory traffic, and the [roofline model](../gpu-performance/roofline-model) is the lens that explains why.

The chapter goes component by component, from the inside of one block outwards, and ends with a table of real model families.

## The modern block at a glance

| Component | 2017 transformer | Typical open model since about 2023 |
|---|---|---|
| Normalization | Post-norm LayerNorm | Pre-norm RMSNorm |
| MLP | ReLU, hidden size $4d$ | SwiGLU, hidden size around $\tfrac{8}{3}d$ to $3.5d$ |
| Positions | Sinusoids added once | RoPE inside every attention layer |
| Attention heads | Multi-head (MHA) | Grouped-query (GQA), or latent (MLA) |
| Attention kernel | Materialize the $n \times n$ matrix | FlashAttention-style tiling |
| Biases | Everywhere | Usually removed from linear layers |
| Feed-forward capacity | Dense | Dense, or mixture of experts |

<figure>
<svg viewBox="0 0 340 330" width="340" role="img" aria-label="A modern pre-norm block: RMSNorm, attention with RoPE and grouped KV heads, residual add, RMSNorm, SwiGLU MLP or MoE, residual add">
  <defs><marker id="ma-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="70" y="40" width="200" height="30" rx="4"/>
    <rect x="70" y="84" width="200" height="44" rx="4"/>
    <circle cx="170" cy="150" r="10"/>
    <rect x="70" y="176" width="200" height="30" rx="4"/>
    <rect x="70" y="220" width="200" height="44" rx="4"/>
    <circle cx="170" cy="286" r="10"/>
    <path d="M170 20 V38" marker-end="url(#ma-arr)"/>
    <path d="M170 70 V82" marker-end="url(#ma-arr)"/>
    <path d="M170 128 V138" marker-end="url(#ma-arr)"/>
    <path d="M170 160 V174" marker-end="url(#ma-arr)"/>
    <path d="M170 206 V218" marker-end="url(#ma-arr)"/>
    <path d="M170 264 V274" marker-end="url(#ma-arr)"/>
    <path d="M170 296 V318" marker-end="url(#ma-arr)"/>
    <path d="M170 30 H40 V150 H158" marker-end="url(#ma-arr)"/>
    <path d="M170 166 H40 V286 H158" marker-end="url(#ma-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="170" y="14">residual stream in</text>
    <text x="170" y="60">RMSNorm</text>
    <text x="170" y="103">Attention: RoPE on q, k</text>
    <text x="170" y="120" font-size="12">GQA or MLA, FlashAttention</text>
    <text x="170" y="155">+</text>
    <text x="170" y="196">RMSNorm</text>
    <text x="170" y="239">SwiGLU MLP</text>
    <text x="170" y="256" font-size="12">or a mixture of experts</text>
    <text x="170" y="291">+</text>
  </g>
</svg>
<figcaption>One block of a typical current open model. The left lines are the residual connections; nothing on them is normalized.</figcaption>
</figure>

## Normalization: pre-norm and RMSNorm

[Transformers in detail](./transformers) explained why the residual path should stay a pure identity: pre-norm puts the normalization at the input of each sub-layer, so a gradient from the loss reaches every layer through additions alone. Post-norm puts a normalization on the residual path itself, which repeatedly rescales the signal and its gradient and makes deep models sensitive to warmup and learning rate (Xiong et al., 2020).

**RMSNorm** (Zhang and Sennrich, 2019) drops two things from LayerNorm: the mean subtraction and the bias.

$$
\operatorname{RMSNorm}(x) = g \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}}
$$

Why is that enough? What stabilizes training is controlling the **scale** of the vector entering each sub-layer. Re-centering turned out to matter much less. RMSNorm keeps the useful invariance, that multiplying the input by any positive constant does not change the output, and it is one reduction over the vector instead of two, which saves a little memory traffic in a layer that is always memory-bound.

```python
import numpy as np


def rms_norm(x, gain, eps=1e-6):
    rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)
    return gain * x / rms


def layer_norm_plain(x, gain, bias, eps=1e-6):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return gain * (x - mu) / np.sqrt(var + eps) + bias


rng = np.random.default_rng(0)
x_rn = rng.normal(size=(4, 16))
ones16 = np.ones(16)
y_rn = rms_norm(x_rn, ones16)

assert np.allclose(np.sqrt((y_rn ** 2).mean(axis=-1)), 1.0, atol=1e-5)   # unit RMS per token
assert np.allclose(rms_norm(3.7 * x_rn, ones16), y_rn, atol=1e-5)         # scale invariant
# On a vector that already has zero mean, RMSNorm and LayerNorm agree.
x_centered = x_rn - x_rn.mean(axis=-1, keepdims=True)
assert np.allclose(rms_norm(x_centered, ones16), layer_norm_plain(x_centered, ones16, 0.0), atol=1e-4)
```

Some models add extra normalizations. Gemma 2, for example, applies RMSNorm to both the input and the output of each sub-layer (Gemma Team, 2024). The common thread is the same: keep activations at a controlled scale without putting a normalization on the residual addition itself.

## SwiGLU: a gated MLP

The classic MLP is $W_2\,\sigma(W_1 x)$. A **gated linear unit** (GLU) computes two projections of the input and lets one gate the other elementwise. **SwiGLU** (Shazeer, 2020) uses the SiLU (also called Swish) function, $\operatorname{SiLU}(z) = z \cdot \operatorname{sigmoid}(z)$, as the gate:

$$
\operatorname{SwiGLU}(x) = W_{\text{down}}\Big(\operatorname{SiLU}(W_{\text{gate}}\,x) \odot W_{\text{up}}\,x\Big)
$$

The intuition: in a plain MLP each hidden unit computes a fixed nonlinear function of one projection. In a gated MLP each hidden unit is a product of two projections, so it can represent multiplicative interactions ("feature A matters only when feature B is present") directly. Shazeer's experiments found GLU variants gave lower perplexity than ReLU or GELU MLPs at matched compute. The paper offers no theory for why; this is an empirical choice that stuck.

**Keeping the parameter count fixed.** A gated MLP has three matrices instead of two. With hidden size $h$, the parameter count is $3dh$ instead of $2dh$. To match the classic $h = 4d$ budget of $8d^2$, set $3dh = 8d^2$, so $h = \tfrac{8}{3}d$. That is where the odd-looking hidden sizes in model configs come from. Real models round $h$ to a hardware-friendly multiple, and several choose a larger ratio: Llama 3 8B uses $h = 14{,}336$ with $d = 4{,}096$, a ratio of 3.5 (Llama Team, 2024).

```python
def silu(z):
    return z / (1.0 + np.exp(-z))


def swiglu_mlp(x, W_gate, W_up, W_down):
    return (silu(x @ W_gate) * (x @ W_up)) @ W_down


def mlp_param_count(d, hidden, gated):
    return (3 if gated else 2) * d * hidden


d_model = 768
assert mlp_param_count(d_model, 4 * d_model, gated=False) == mlp_param_count(d_model, 8 * d_model // 3, gated=True)

W_gate, W_up = rng.normal(0, 0.05, (d_model, 2048)), rng.normal(0, 0.05, (d_model, 2048))
W_down = rng.normal(0, 0.05, (2048, d_model))
assert swiglu_mlp(rng.normal(size=(5, d_model)), W_gate, W_up, W_down).shape == (5, d_model)
# SiLU is smooth and nearly linear for large inputs, near zero for very negative ones.
assert np.isclose(silu(np.array(20.0)), 20.0, atol=1e-6) and abs(silu(np.array(-20.0))) < 1e-6
```

## RoPE, derived

[Transformers in detail](./transformers) stated RoPE and checked it. Here is where it comes from, because the derivation is what makes context extension understandable.

The complex exponentials and rotations used here are built from scratch in [Fourier analysis and the FFT](../math/fourier-analysis#multiplication-is-rotation).

### What we want

We want functions $f_q(x, m)$ and $f_k(x, n)$ that attach position $m$ to a query and position $n$ to a key, such that their dot product depends on the two contents and on the offset $m - n$ only:

$$
\langle f_q(q, m),\, f_k(k, n) \rangle = g(q, k, m - n).
$$

If that holds, the model sees the same score for "two tokens apart" whether the pair sits at the start of the document or 50,000 tokens in.

### The two-dimensional case with complex numbers

Treat a 2D vector $(x_1, x_2)$ as one complex number $z = x_1 + i x_2$. For two such numbers, the real dot product is

$$
\langle a, b \rangle = \operatorname{Re}\big(a\,\overline{b}\big),
$$

where $\overline{b}$ is the complex conjugate. Now attach position by multiplying by a unit complex number, which is a rotation: $f(z, m) = z\,e^{i m \theta}$. Then

$$
\langle f(q, m), f(k, n) \rangle
= \operatorname{Re}\big(q\,e^{i m\theta}\;\overline{k}\,e^{-i n\theta}\big)
= \operatorname{Re}\big(q\,\overline{k}\;e^{i (m-n)\theta}\big).
$$

The absolute positions cancel and only $m - n$ survives. That is the whole trick. It works because rotations compose by adding angles and a dot product only sees the angle between its two arguments.

### Many dimensions

A head of width $d$ is split into $d/2$ pairs, and pair $i$ is rotated at its own frequency $\theta_i = b^{-2i/d}$, where the **base** $b$ is 10,000 in the original paper. The score becomes a sum of $d/2$ terms, each depending on $(m-n)\theta_i$:

$$
\langle R_m q, R_n k \rangle = \sum_{i=0}^{d/2-1} \operatorname{Re}\big(q_i\,\overline{k_i}\;e^{i (m-n)\theta_i}\big).
$$

Each pair is a clock hand turning at its own speed. Pair 0 turns one radian per token, so it distinguishes neighbouring tokens well but wraps around every $2\pi \approx 6.3$ tokens. The last pair turns so slowly that its **wavelength** $\lambda_i = 2\pi/\theta_i$ is tens of thousands of tokens, so it can tell near from far over long ranges but barely changes between neighbours. Together the pairs encode offsets at every scale, the same idea as the hands of a clock telling seconds, minutes and hours.

```python
def rope_complex(x, positions, base=10000.0):
    """RoPE written with complex numbers: pair i of x becomes one complex number, rotated by m * theta_i."""
    d = x.shape[-1]
    theta = base ** (-np.arange(0, d, 2) / d)
    z = x[..., 0::2] + 1j * x[..., 1::2]
    z = z * np.exp(1j * positions[:, None] * theta[None, :])
    out = np.empty_like(x)
    out[..., 0::2], out[..., 1::2] = z.real, z.imag
    return out


def rope_matrix(d, m, base=10000.0):
    """The same rotation as an explicit d x d block-diagonal matrix R_m."""
    R = np.zeros((d, d))
    for i in range(d // 2):
        a = m * base ** (-2 * i / d)
        R[2 * i:2 * i + 2, 2 * i:2 * i + 2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return R


q_vec, k_vec = rng.normal(size=8), rng.normal(size=8)
# The complex form and the matrix form are the same map.
assert np.allclose(rope_complex(q_vec[None, :], np.array([5.0]))[0], rope_matrix(8, 5) @ q_vec)
# R_m^T R_n = R_(n - m): only the offset survives.
assert np.allclose(rope_matrix(8, 3).T @ rope_matrix(8, 10), rope_matrix(8, 7))


def rope_dot(m, n):
    return rope_complex(q_vec[None, :], np.array([m]))[0] @ rope_complex(k_vec[None, :], np.array([n]))[0]


for shift in (0.0, 1.0, 17.0, 4000.0):
    assert np.isclose(rope_dot(9 + shift, 4 + shift), rope_dot(9, 4))

# Wavelengths for a head of width 128 with base 10,000: from 2*pi tokens up to about 54,000.
wavelengths = 2 * np.pi / 10000.0 ** (-np.arange(0, 128, 2) / 128)
assert np.isclose(wavelengths[0], 2 * np.pi) and 54_000 < wavelengths[-1] < 55_000
```

## Extending the context window

### Why a model fails past its training length

A model trained on sequences of length $L$ has only ever seen rotation angles $(m-n)\theta_i$ with $\lvert m - n \rvert < L$. For the fast pairs that is no problem: they have wrapped around the circle thousands of times and every angle is familiar. For the slow pairs, whose wavelength exceeds $L$, the training data covered only part of the circle. At a longer context those pairs produce angles the model has never seen, the attention scores behave unpredictably, and quality collapses. Extending context is the problem of keeping every pair inside the range it was trained on, while losing as little resolution as possible.

### Position interpolation

**Position interpolation** (Chen et al., 2023) squeezes the new, longer range into the old one: to go from $L$ to $L' = sL$, use position $m/s$ instead of $m$. Every angle now stays inside the trained range, and a short fine-tune (the paper used about 1,000 steps) adapts the model. The paper extended LLaMA models from 2,048 to as much as 32,768 tokens this way.

The cost is resolution. Dividing every position by $s$ also divides the angle between neighbouring tokens by $s$ in the fast pairs, which were never the problem. Adjacent tokens become harder to tell apart.

### NTK-aware scaling and YaRN

The fix is to treat the pairs differently: leave the fast pairs alone and stretch only the slow ones.

- **NTK-aware scaling** does this smoothly by raising the base. As written in the YaRN paper, the new base is $b' = b \cdot s^{d/(d-2)}$. The odd exponent is chosen so that the slowest pair is slowed by exactly the factor $s$, as interpolation would, while pair 0 (frequency $b^0 = 1$) is untouched. The code below checks both.
- **NTK-by-parts** decides per pair, using the ratio $r = L / \lambda_i$, the number of full turns the pair makes over the training length. Pairs with many turns ($r$ above a threshold $\beta$) are left unchanged. Pairs with less than one turn ($r$ below $\alpha$) are fully interpolated by $s$. In between, a linear ramp blends the two. The YaRN paper reports $\alpha = 1$, $\beta = 32$ as good values for Llama models.
- **YaRN** (Peng et al., 2023) is NTK-by-parts plus a temperature: it scales attention logits up slightly, by multiplying queries and keys by $0.1 \ln s + 1$, to counter the way softmax becomes flatter over a longer context. The paper reports reaching long contexts with roughly 10 times fewer tokens and 2.5 times fewer training steps than earlier methods.

A separate and simpler lever is to train with a large base from the start, which slows every pair. Llama 3 uses a base of 500,000 (Llama Team, 2024), and Qwen2 raised its base from 10,000 to 1,000,000 during long-context training (Yang et al., 2024). DeepSeek-V3 extends its context in two YaRN stages, from 4K to 32K and then to 128K (DeepSeek-AI, 2024).

```python
def rope_freqs(d, base=10000.0):
    return base ** (-np.arange(0, d, 2) / d)


def ntk_aware_base(base, s, d):
    return base * s ** (d / (d - 2))


def yarn_freqs(d, base, s, train_len, alpha=1.0, beta=32.0):
    theta = rope_freqs(d, base)
    turns = train_len / (2 * np.pi / theta)                 # r = L / wavelength
    ramp = np.clip((turns - alpha) / (beta - alpha), 0.0, 1.0)
    return (1 - ramp) * theta / s + ramp * theta


def yarn_logit_scale(s):
    return 0.1 * np.log(s) + 1.0


d_head, L_train, s_ext = 128, 4096, 4.0
theta0 = rope_freqs(d_head)
max_trained_angle = L_train * theta0                # angles each pair saw in training stay below this

# Naive extrapolation to 4x the length: slow pairs see angles never seen in training.
naive = s_ext * L_train * theta0
unseen = (naive > max_trained_angle) & (2 * np.pi / theta0 > L_train)
assert unseen.sum() > 0

# Position interpolation: all angles stay in range, but neighbours are s times closer in pair 0.
pi_angles = (s_ext * L_train) / s_ext * theta0
assert np.all(pi_angles <= max_trained_angle + 1e-9)
assert np.isclose(theta0[0] / s_ext, 0.25)

# NTK-aware: pair 0 unchanged, the slowest pair slowed by exactly s.
theta_ntk = rope_freqs(d_head, ntk_aware_base(10000.0, s_ext, d_head))
assert np.isclose(theta_ntk[0], theta0[0])
assert np.isclose(theta_ntk[-1], theta0[-1] / s_ext)

# NTK-by-parts (YaRN): fast pairs untouched, slow pairs fully interpolated.
theta_yarn = yarn_freqs(d_head, 10000.0, s_ext, L_train)
fast = L_train / (2 * np.pi / theta0) > 32
slow = L_train / (2 * np.pi / theta0) < 1
assert np.allclose(theta_yarn[fast], theta0[fast]) and np.allclose(theta_yarn[slow], theta0[slow] / s_ext)
assert np.isclose(yarn_logit_scale(4.0), 1.1386, atol=1e-4)
```

Long context is not only a position-encoding problem. A model can accept 128K tokens and still use the middle of the context poorly; [Evaluation and RAG](./evaluation-and-rag) covers how to test what a model actually retrieves from a long prompt.

## Attention variants: MHA, MQA, GQA and MLA

### The problem: the KV cache

During decoding every layer keeps the keys and values of every earlier token, and every step reads all of them ([Prefill, decode and the KV cache](../inference-serving/prefill-and-decode) derives this). With multi-head attention the cache holds $2 \cdot h \cdot d_h$ numbers per token per layer, the same width as the model. At long contexts the cache, not the weights, decides how many requests fit on a GPU and how fast each step is. The variants below differ in how much they store per token.

<figure>
<svg viewBox="0 0 340 250" width="340" role="img" aria-label="Query heads and key-value heads: MHA has one KV head per query head, GQA shares one KV head among a group, MQA has one KV head for all, MLA caches one small latent vector">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="100" y="14" width="22" height="16"/><rect x="128" y="14" width="22" height="16"/><rect x="156" y="14" width="22" height="16"/><rect x="184" y="14" width="22" height="16"/>
    <rect x="100" y="38" width="22" height="16"/><rect x="128" y="38" width="22" height="16"/><rect x="156" y="38" width="22" height="16"/><rect x="184" y="38" width="22" height="16"/>
    <rect x="100" y="74" width="22" height="16"/><rect x="128" y="74" width="22" height="16"/><rect x="156" y="74" width="22" height="16"/><rect x="184" y="74" width="22" height="16"/>
    <rect x="100" y="98" width="50" height="16"/><rect x="156" y="98" width="50" height="16"/>
    <rect x="100" y="134" width="22" height="16"/><rect x="128" y="134" width="22" height="16"/><rect x="156" y="134" width="22" height="16"/><rect x="184" y="134" width="22" height="16"/>
    <rect x="100" y="158" width="106" height="16"/>
    <rect x="100" y="194" width="22" height="16"/><rect x="128" y="194" width="22" height="16"/><rect x="156" y="194" width="22" height="16"/><rect x="184" y="194" width="22" height="16"/>
    <rect x="130" y="218" width="46" height="16" stroke-dasharray="4 3"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="10" y="40">MHA</text><text x="10" y="100">GQA</text><text x="10" y="160">MQA</text><text x="10" y="220">MLA</text>
    <text x="214" y="26">queries</text><text x="214" y="50">KV: 4 heads</text>
    <text x="214" y="86">queries</text><text x="214" y="110">KV: 2 heads</text>
    <text x="214" y="146">queries</text><text x="214" y="170">KV: 1 head</text>
    <text x="214" y="206">queries</text><text x="214" y="230">cache: latent</text>
  </g>
</svg>
<figcaption>Four query heads in each row. The second line of each row is what is stored in the KV cache per token.</figcaption>
</figure>

### MQA and GQA: share keys and values across heads

**Multi-query attention** (MQA, Shazeer, 2019) keeps $h$ query heads but only one key head and one value head, shared by all of them. The cache shrinks by a factor of $h$. Each query head still computes its own attention pattern, because the queries differ; what they share is the set of keys they score against and the values they read.

MQA can cost quality. **Grouped-query attention** (GQA, Ainslie et al., 2023) interpolates: $h_{kv}$ key-value heads, each shared by a group of $h / h_{kv}$ query heads. MHA is GQA with $h_{kv} = h$ and MQA is GQA with $h_{kv} = 1$. The GQA paper reports quality close to MHA at speed close to MQA, and also shows that an existing MHA checkpoint can be converted ("uptrained") using about 5% of its original pretraining compute. Most current dense open models use GQA (see the table at the end of the chapter).

Mechanically, GQA is ordinary attention where each query head looks up the KV head of its group:

```python
def softmax_rows(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def gqa_attention(Q, K, V):
    """Q: (h, n, d_h). K, V: (h_kv, n, d_h). Causal. Query head j uses KV head j // (h / h_kv)."""
    h, n, d_h = Q.shape
    group = h // K.shape[0]
    K_rep, V_rep = np.repeat(K, group, axis=0), np.repeat(V, group, axis=0)   # (h, n, d_h)
    scores = Q @ K_rep.transpose(0, 2, 1) / np.sqrt(d_h)
    scores = np.where(np.tril(np.ones((n, n), dtype=bool)), scores, -np.inf)
    return softmax_rows(scores) @ V_rep


Qh = rng.normal(size=(8, 6, 16))
Kh, Vh = rng.normal(size=(2, 6, 16)), rng.normal(size=(2, 6, 16))
out_gqa = gqa_attention(Qh, Kh, Vh)
# GQA with 2 KV heads equals MHA in which heads 0-3 share K[0], V[0] and heads 4-7 share K[1], V[1].
out_mha = gqa_attention(Qh, np.repeat(Kh, 4, axis=0), np.repeat(Vh, 4, axis=0))
assert out_gqa.shape == (8, 6, 16) and np.allclose(out_gqa, out_mha)
```

The `np.repeat` is for clarity. A real kernel never copies the keys; it indexes the shared head, so the memory saving is real.

### MLA: cache a compressed latent

**Multi-head latent attention** (MLA), introduced in DeepSeek-V2, attacks the cache from a different direction. Instead of storing fewer heads, it stores one small **latent vector** $c_t$ per token and reconstructs every head's keys and values from it:

$$
c_t = W^{DKV} h_t \in \mathbb{R}^{d_c}, \qquad k_t^{(j)} = W^{UK}_j\, c_t, \qquad v_t^{(j)} = W^{UV}_j\, c_t .
$$

Only $c_t$ is cached. The DeepSeek-V2 paper reports a 93.3% smaller KV cache than its predecessor, a dense 67B model (DeepSeek-AI, 2024a).

The obvious worry is cost: reconstructing all keys and values from the latents at every step would add a lot of arithmetic. The trick is that matrices can be **absorbed**. The score of query head $j$ against token $s$ is

$$
q^{(j)\top} k_s^{(j)} = (W^Q_j h_t)^\top W^{UK}_j c_s = \big(W^{UK\top}_j W^Q_j h_t\big)^\top c_s ,
$$

so the query can be mapped into latent space once and dotted directly with the cached $c_s$. In the same way $W^{UV}_j$ can be folded into the output projection. At decode time, MLA attends over the small latents directly.

**The RoPE complication.** Absorption needs the product $W^{UK\top}_j W^Q_j$ to be a fixed matrix. With RoPE, a rotation that depends on the positions sits between them, and the product would change with every query-key offset. DeepSeek's answer is **decoupled RoPE**: carry position in a few extra dimensions. Each head gets a small extra query part with RoPE applied, and all heads share one small extra key part with RoPE applied, which is cached alongside the latent. The score is the sum of a position-free latent part (absorbable) and a small rotary part.

DeepSeek-V3's published shapes: 61 layers, 128 heads of width 128, latent width $d_c = 512$ and a rotary key of width 64 (DeepSeek-AI, 2024b). So the cache holds $512 + 64 = 576$ numbers per token per layer, against $2 \cdot 128 \cdot 128 = 32{,}768$ for full MHA with the same heads.

```python
def mla_scores_explicit(h_q, H_kv, W_Q, W_DKV, W_UK):
    """Reconstruct per-head keys from the latents, then score. h_q: (d,). H_kv: (n, d)."""
    C = H_kv @ W_DKV.T                                   # (n, d_c): what gets cached
    return np.stack([(W_Q[j] @ h_q) @ (C @ W_UK[j].T).T for j in range(len(W_Q))])


def mla_scores_absorbed(h_q, C, W_Q, W_UK):
    """Score directly against cached latents, using W_UK^T W_Q folded into the query."""
    return np.stack([(W_UK[j].T @ (W_Q[j] @ h_q)) @ C.T for j in range(len(W_Q))])


d_m, d_c, d_hd, n_heads, n_tok = 32, 8, 6, 4, 10
W_Q = rng.normal(size=(n_heads, d_hd, d_m))
W_DKV = rng.normal(size=(d_c, d_m))
W_UK = rng.normal(size=(n_heads, d_hd, d_c))
H_kv, h_q = rng.normal(size=(n_tok, d_m)), rng.normal(size=d_m)
C_cache = H_kv @ W_DKV.T
assert np.allclose(mla_scores_explicit(h_q, H_kv, W_Q, W_DKV, W_UK), mla_scores_absorbed(h_q, C_cache, W_Q, W_UK))

# Why RoPE breaks absorption: with a rotation between W_Q and W_UK, the folded matrix depends on the offset.
fold = lambda offset: W_UK[0].T @ rope_matrix(d_hd, offset) @ W_Q[0]
assert not np.allclose(fold(1), fold(2))
```

### A KV-cache calculator for real models

The function below sizes the cache for Llama 3 405B (126 layers, 128 query heads of width 128, 8 KV heads; Llama Team, 2024) and DeepSeek-V3 (shapes above), each against a hypothetical full-MHA version with the same heads, at the 128K-token context both support and 16-bit storage.

```python
GiB = 2 ** 30


def kv_values_per_token_layer(kind, n_heads=None, head_dim=None, kv_heads=None, latent=None, rope_dim=None):
    if kind == "mha":
        return 2 * n_heads * head_dim
    if kind == "gqa":
        return 2 * kv_heads * head_dim
    if kind == "mqa":
        return 2 * head_dim
    if kind == "mla":
        return latent + rope_dim
    raise ValueError(kind)


def kv_cache_bytes(layers, values_per_token_layer, tokens, bytes_per_value=2):
    return layers * values_per_token_layer * tokens * bytes_per_value


ctx = 128 * 1024
llama405_gqa = kv_cache_bytes(126, kv_values_per_token_layer("gqa", head_dim=128, kv_heads=8), ctx)
llama405_mha = kv_cache_bytes(126, kv_values_per_token_layer("mha", n_heads=128, head_dim=128), ctx)
llama405_mqa = kv_cache_bytes(126, kv_values_per_token_layer("mqa", head_dim=128), ctx)
ds3_mla = kv_cache_bytes(61, kv_values_per_token_layer("mla", latent=512, rope_dim=64), ctx)
ds3_mha = kv_cache_bytes(61, kv_values_per_token_layer("mha", n_heads=128, head_dim=128), ctx)

assert kv_cache_bytes(126, 2 * 8 * 128, 1) == 516_096                       # about 0.49 MiB per token
assert round(llama405_gqa / GiB, 1) == 63.0                                 # one 128K sequence
assert round(llama405_mha / GiB) == 1008 and llama405_mha == 16 * llama405_gqa
assert llama405_mqa * 8 == llama405_gqa
assert round(ds3_mla / GiB, 2) == 8.58
assert round(ds3_mha / ds3_mla, 1) == 56.9                                  # MLA vs full MHA, same heads
```

The numbers explain the industry's choices. A single 128K-token sequence would need about a terabyte of cache under full MHA for a 405B-class model. GQA brings it to 63 GiB, still more than many accelerators hold beside the weights. MLA brings DeepSeek-V3, a larger model, under 9 GiB.

| Variant | Cached per token per layer | Main cost |
|---|---|---|
| MHA | $2 h d_h$ | Largest cache, slowest long-context decode |
| GQA | $2 h_{kv} d_h$ | Small quality risk as $h_{kv}$ shrinks |
| MQA | $2 d_h$ | Larger quality risk; one KV head limits tensor-parallel splitting |
| MLA | $d_c + d_h^R$ | More complex; needs decoupled RoPE and careful kernels |

## FlashAttention: the algorithm

[The roofline model](../gpu-performance/roofline-model) showed why naive attention is slow: it writes the $n \times n$ score and probability matrices to GPU main memory and reads them back, and that traffic, not the matrix products, sets the time. It also gave a short tiled implementation. This section derives why the tiled algorithm is **exact**, adds causal masking, and shows the backward pass, which is where recomputation comes in.

### The online softmax, as a merge of partial results

For one query row, attention computes $o = \sum_j p_j v_j$ with $p_j = e^{s_j} / \sum_k e^{s_k}$. Split the keys into two blocks $A$ and $B$. For each block, keep a small **state**:

$$
m_A = \max_{j \in A} s_j, \qquad \ell_A = \sum_{j \in A} e^{s_j - m_A}, \qquad u_A = \sum_{j \in A} e^{s_j - m_A}\, v_j .
$$

$u_A / \ell_A$ is exactly attention restricted to block $A$. Now combine two states. Let $m = \max(m_A, m_B)$. Since $e^{s_j - m} = e^{s_j - m_A} e^{m_A - m}$,

$$
\ell = \ell_A e^{m_A - m} + \ell_B e^{m_B - m}, \qquad u = u_A e^{m_A - m} + u_B e^{m_B - m},
$$

and $u / \ell$ is exactly attention over $A \cup B$. Nothing is approximated: the rescaling factors $e^{m_A - m}$ re-express each partial sum relative to the new maximum. Two properties follow.

- **The merge is associative and commutative.** Any grouping, any order of blocks gives the same answer up to floating-point rounding. That is what lets a GPU split the key dimension across tiles, and later versions split it across thread blocks too.
- **The state is tiny.** Per query row it is two scalars and one vector of width $d_v$, whatever the number of keys. Subtracting the running maximum also keeps every exponent at most 0, so nothing overflows.

The running form, merging one new block at a time into an accumulator, was published as the online normalizer for softmax (Milakov and Gimelshein, 2018). FlashAttention (Dao et al., 2022) combined it with tiling in on-chip memory.

```python
def softmax_state(scores, values):
    m = scores.max()
    w = np.exp(scores - m)
    return m, w.sum(), w @ values


def merge_states(a, b):
    m = max(a[0], b[0])
    sa, sb = np.exp(a[0] - m), np.exp(b[0] - m)
    return m, a[1] * sa + b[1] * sb, a[2] * sa + b[2] * sb


scores_row = rng.normal(size=20) * 5
values_rows = rng.normal(size=(20, 4))
exact_row = softmax_rows(scores_row[None, :])[0] @ values_rows

blocks = [softmax_state(scores_row[i:j], values_rows[i:j]) for i, j in [(0, 3), (3, 11), (11, 12), (12, 20)]]
left_to_right = blocks[0]
for blk in blocks[1:]:
    left_to_right = merge_states(left_to_right, blk)
tree = merge_states(merge_states(blocks[3], blocks[1]), merge_states(blocks[2], blocks[0]))
for state in (left_to_right, tree):
    assert np.allclose(state[2] / state[1], exact_row)
```

The same merge lets [ring attention](../distributed-training/tensor-and-pipeline-parallelism#ring-attention) spread key and value blocks across GPUs.

### Forward pass with causal tiles

The forward pass loops over tiles of queries. For each, it sweeps tiles of keys and values, merging their states into an accumulator held in fast memory. With a causal mask, any key tile entirely to the right of the query tile contributes nothing and is **skipped**, which halves the work. At the end of a row it writes the output and one extra number, the **log-sum-exp** $\text{LSE}_i = m_i + \ln \ell_i$, which the backward pass will need.

<figure>
<svg viewBox="0 0 300 250" width="300" role="img" aria-label="Score matrix split into 4 by 4 tiles; tiles above the diagonal are skipped, diagonal tiles are partly masked, tiles below are computed fully">
  <g stroke="currentColor" stroke-width="1.5">
    <rect x="60" y="30" width="44" height="44" fill="currentColor" fill-opacity="0.35"/>
    <rect x="60" y="74" width="44" height="44" fill="currentColor" fill-opacity="0.7"/>
    <rect x="104" y="74" width="44" height="44" fill="currentColor" fill-opacity="0.35"/>
    <rect x="60" y="118" width="44" height="44" fill="currentColor" fill-opacity="0.7"/>
    <rect x="104" y="118" width="44" height="44" fill="currentColor" fill-opacity="0.7"/>
    <rect x="148" y="118" width="44" height="44" fill="currentColor" fill-opacity="0.35"/>
    <rect x="60" y="162" width="44" height="44" fill="currentColor" fill-opacity="0.7"/>
    <rect x="104" y="162" width="44" height="44" fill="currentColor" fill-opacity="0.7"/>
    <rect x="148" y="162" width="44" height="44" fill="currentColor" fill-opacity="0.7"/>
    <rect x="192" y="162" width="44" height="44" fill="currentColor" fill-opacity="0.35"/>
    <rect x="104" y="30" width="132" height="44" fill="none" stroke-dasharray="4 3"/>
    <rect x="148" y="74" width="88" height="44" fill="none" stroke-dasharray="4 3"/>
    <rect x="192" y="118" width="44" height="44" fill="none" stroke-dasharray="4 3"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="104" y="20">key tiles, left to right</text>
    <text x="8" y="120" transform="rotate(-90 20 120)">query tiles</text>
    <text x="60" y="226">dark: full tile, light: diagonal</text>
    <text x="60" y="242">dashed: skipped by causality</text>
  </g>
</svg>
<figcaption>Causal tiling. Each row of tiles keeps one running state per query; dashed tiles are never loaded.</figcaption>
</figure>

### Backward pass by recomputation

Training needs gradients, and the textbook backward pass uses the probability matrix $P$, the very $n \times n$ object the forward pass avoided storing. Write $S = QK^\top/\sqrt{d}$, $P = \operatorname{softmax}(S)$ row-wise, $O = PV$, and let $dO$ be the gradient arriving from above. The chain rule gives

$$
dV = P^\top dO, \qquad dP = dO\, V^\top, \qquad dS_{ij} = P_{ij}\big(dP_{ij} - D_i\big), \qquad D_i = \sum_j P_{ij}\, dP_{ij},
$$

then $dQ = dS\,K/\sqrt{d}$ and $dK = dS^\top Q/\sqrt{d}$. The $dS$ line is the softmax Jacobian applied row by row.

Two facts make a tiled backward pass possible:

1. **$P$ can be rebuilt tile by tile from the saved LSE.** $P_{ij} = e^{S_{ij} - \text{LSE}_i}$, and $S_{ij}$ only needs a tile of $Q$ and a tile of $K$. So the backward pass recomputes $S$ and $P$ in fast memory instead of reading a stored copy.
2. **$D_i$ needs no row of $P$ at all.** $D_i = \sum_j P_{ij}\,(dO_i \cdot v_j) = dO_i \cdot \sum_j P_{ij} v_j = dO_i \cdot O_i$. One dot product per row, computed before the loop.

Recomputing $S$ and $P$ costs extra FLOPs, but FLOPs are the cheap resource on a GPU and memory traffic the expensive one, so the trade wins on time as well as memory. This is the meaning of **IO-aware**: the algorithm is designed around the count of bytes moved between memory levels, not the count of operations. Activation memory falls from $O(n^2)$ to $O(n)$ per head.

```python
def attention_reference_causal(Q, K, V):
    n, d = Q.shape
    S = Q @ K.T / np.sqrt(d)
    S = np.where(np.tril(np.ones((n, n), dtype=bool)), S, -np.inf)
    P = softmax_rows(S)
    return P @ V, P


def attention_reference_backward(Q, K, V, dO):
    n, d = Q.shape
    O, P = attention_reference_causal(Q, K, V)
    dV = P.T @ dO
    dP = dO @ V.T
    dS = P * (dP - (P * dP).sum(axis=1, keepdims=True))
    return dS @ K / np.sqrt(d), dS.T @ Q / np.sqrt(d), dV


def flash_forward(Q, K, V, Br=4, Bc=3):
    n, d = Q.shape
    O, LSE = np.zeros((n, V.shape[1])), np.zeros(n)
    for i0 in range(0, n, Br):
        rows = np.arange(i0, min(i0 + Br, n))
        q = Q[rows] / np.sqrt(d)
        m, l, acc = np.full(len(rows), -np.inf), np.zeros(len(rows)), np.zeros((len(rows), V.shape[1]))
        for j0 in range(0, n, Bc):
            if j0 > rows[-1]:
                break                                            # tile is entirely in the future
            cols = np.arange(j0, min(j0 + Bc, n))
            S = q @ K[cols].T
            S = np.where(cols[None, :] <= rows[:, None], S, -np.inf)
            m_new = np.maximum(m, S.max(axis=1))
            P = np.exp(S - m_new[:, None])
            rescale = np.exp(m - m_new)
            l = l * rescale + P.sum(axis=1)
            acc = acc * rescale[:, None] + P @ V[cols]
            m = m_new
        O[rows] = acc / l[:, None]
        LSE[rows] = m + np.log(l)
    return O, LSE


def flash_backward(Q, K, V, O, LSE, dO, Br=4, Bc=3):
    n, d = Q.shape
    dQ, dK, dV = np.zeros_like(Q), np.zeros_like(K), np.zeros_like(V)
    D = (dO * O).sum(axis=1)                                     # D_i = dO_i . O_i
    for j0 in range(0, n, Bc):
        cols = np.arange(j0, min(j0 + Bc, n))
        for i0 in range(0, n, Br):
            rows = np.arange(i0, min(i0 + Br, n))
            if j0 > rows[-1]:
                continue
            S = Q[rows] @ K[cols].T / np.sqrt(d)
            P = np.where(cols[None, :] <= rows[:, None], np.exp(S - LSE[rows][:, None]), 0.0)  # recomputed
            dV[cols] += P.T @ dO[rows]
            dS = P * (dO[rows] @ V[cols].T - D[rows][:, None])
            dQ[rows] += dS @ K[cols] / np.sqrt(d)
            dK[cols] += dS.T @ Q[rows] / np.sqrt(d)
    return dQ, dK, dV


def test_flash_attention_forward_and_backward():
    r = np.random.default_rng(1)
    Q, K, V, dO = (r.normal(size=(11, 8)) for _ in range(4))
    O_ref, _ = attention_reference_causal(Q, K, V)
    O, LSE = flash_forward(Q, K, V)
    assert np.allclose(O, O_ref)
    for got, want in zip(flash_backward(Q, K, V, O, LSE, dO), attention_reference_backward(Q, K, V, dO)):
        assert np.allclose(got, want)
    # The reference backward itself agrees with a finite difference on one entry of K.
    loss = lambda K_: (attention_reference_causal(Q, K_, V)[0] * dO).sum()
    eps, K_plus, K_minus = 1e-6, K.copy(), K.copy()
    K_plus[3, 2] += eps
    K_minus[3, 2] -= eps
    numeric = (loss(K_plus) - loss(K_minus)) / (2 * eps)
    assert np.isclose(attention_reference_backward(Q, K, V, dO)[1][3, 2], numeric, atol=1e-5)
```

FlashAttention-2 (Dao, 2023) keeps the same mathematics and reorganizes the work: it reduces the operations that are not matrix multiplies, because those run far below tensor-core speed, spreads even a single head's work across many thread blocks, and divides each block's work more evenly among its warps. Writing such a kernel is the subject of [Writing kernels with Triton](../gpu-performance/triton).

## Sliding-window and sparse attention

FlashAttention makes full attention fast, but its FLOPs still grow as $n^2$ and the KV cache still grows as $n$. Restricting **which** keys each query may see attacks both.

### Sliding windows

In **sliding-window attention**, each query attends only to itself and the previous $W - 1$ positions. Per layer, cost is $O(nW)$ instead of $O(n^2)$, and the cache only needs the last $W$ tokens, so it can be a fixed-size **rolling buffer** where position $i$ is stored in slot $i \bmod W$.

Does the model lose everything beyond $W$? No, because layers stack. Layer 1 at position $i$ sees back to $i - (W-1)$. Layer 2 sees layer-1 states that each saw $W - 1$ further back, so information can travel about $W$ positions per layer, about $kW$ after $k$ layers. Mistral 7B uses $W = 4{,}096$ and 32 layers, which the paper describes as a theoretical span of about 131K tokens, and reports that the rolling cache cuts cache memory by 8 times at a 32K sequence (Jiang et al., 2023). "Theoretical" matters: information that must hop through 30 layers to arrive is much weaker than a direct look-up.

```python
def sliding_window_mask(n, window):
    i, j = np.arange(n)[:, None], np.arange(n)[None, :]
    return (j <= i) & (i - j < window)                  # self plus the previous window - 1 positions


def reachable_after(mask, layers):
    reach = mask.copy()
    for _ in range(layers - 1):
        reach = (reach.astype(int) @ mask.astype(int)) > 0
    return reach


n_sw, W_sw = 40, 5
mask_sw = sliding_window_mask(n_sw, W_sw)
assert mask_sw.sum(axis=1).max() == W_sw                # at most W keys per query: O(n W) work
for k_layers in (1, 2, 3, 6):
    earliest = np.argmax(reachable_after(mask_sw, k_layers)[-1])
    assert earliest == (n_sw - 1) - k_layers * (W_sw - 1)     # receptive field grows by W - 1 per layer

# Rolling buffer: slot = position mod W holds exactly the last W positions.
buffer = {}
for pos in range(23):
    buffer[pos % W_sw] = pos
assert sorted(buffer.values()) == list(range(23 - W_sw, 23))
```

Many models mix window sizes. Gemma 2 alternates layers of local sliding-window attention (window 4,096) with layers of global attention over its 8,192-token context (Gemma Team, 2024). The local layers are cheap; the global layers keep a direct path to anywhere in the context.

### Sparse patterns

Sliding windows are one sparsity pattern. Others add a few long-range connections:

- **Strided patterns.** The Sparse Transformer (Child et al., 2019) combined a local window with attention to every $k$-th earlier position, bringing cost to $O(n\sqrt{n})$.
- **Global tokens.** Longformer (Beltagy et al., 2020) adds a few positions, such as a classification token or the question in a QA task, that attend to everything and that everything attends to.

Sparse patterns save FLOPs on paper, but irregular memory access is slow on GPUs, so a pattern is only worth using if a kernel can process it in dense tiles. Sliding windows map onto tiles cleanly, which is one reason they are the pattern that survived in large open models.

## Mixture of experts as a model design

[Parallelism strategies](../distributed-training/parallelism-strategies) covered how mixture-of-experts layers are split across GPUs: expert parallelism, all-to-all communication, capacity limits and dropped tokens. This section is about the layer as a piece of model design.

### The layer

A **mixture-of-experts** (MoE) layer replaces the single MLP with $E$ smaller MLPs, the **experts**, and a **router** that sends each token to only $k$ of them. The idea goes back to Shazeer et al. (2017), who trained sparsely gated layers with thousands of experts in LSTM models.

For a token with hidden state $x$:

1. The router computes logits $z = W_r x$, one per expert.
2. It keeps the $k$ largest.
3. Gate weights come from a softmax over those $k$ logits. Mixtral writes this as $G(x) = \operatorname{softmax}(\operatorname{TopK}(W_g x))$ with the non-selected logits set to $-\infty$ (Jiang et al., 2024).
4. The output is $\sum_{e \in \text{top-}k} G_e(x)\, \text{Expert}_e(x)$.

**Why do this?** It decouples **parameters** from **compute per token**. Mixtral 8x7B has 8 experts per layer and routes each token to 2, so it has 47B parameters in total but uses about 13B per token. Parameters store knowledge; FLOPs per token set training and serving cost. MoE buys a lot of the first for a little of the second. The catch is memory: all 47B parameters must still sit in some GPU's memory, and decode, which is memory-bound, must read every expert that any token in the batch picked.

<figure>
<svg viewBox="0 0 340 200" width="340" role="img" aria-label="MoE layer: a token goes to a router, which picks the top 2 of 6 experts; their outputs are combined with gate weights">
  <defs><marker id="moe-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="130" y="10" width="80" height="26" rx="4"/>
    <rect x="130" y="56" width="80" height="26" rx="4"/>
    <rect x="20" y="110" width="40" height="30" rx="4"/>
    <rect x="70" y="110" width="40" height="30" rx="4" stroke-width="3"/>
    <rect x="120" y="110" width="40" height="30" rx="4"/>
    <rect x="170" y="110" width="40" height="30" rx="4"/>
    <rect x="220" y="110" width="40" height="30" rx="4" stroke-width="3"/>
    <rect x="270" y="110" width="40" height="30" rx="4"/>
    <circle cx="170" cy="174" r="12"/>
    <path d="M170 36 V54" marker-end="url(#moe-arr)"/>
    <path d="M160 82 L95 108" marker-end="url(#moe-arr)"/>
    <path d="M180 82 L235 108" marker-end="url(#moe-arr)"/>
    <path d="M90 140 L158 170" marker-end="url(#moe-arr)"/>
    <path d="M240 140 L182 170" marker-end="url(#moe-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="170" y="28">token x</text>
    <text x="170" y="74">router, top-2</text>
    <text x="40" y="130">E1</text><text x="90" y="130">E2</text><text x="140" y="130">E3</text>
    <text x="190" y="130">E4</text><text x="240" y="130">E5</text><text x="290" y="130">E6</text>
    <text x="170" y="179">+</text>
    <text x="104" y="166">g2</text><text x="236" y="166">g5</text>
  </g>
</svg>
<figcaption>Top-2 routing. Only the two chosen experts run for this token; their outputs are mixed with the gate weights.</figcaption>
</figure>

```python
def topk_route(X, W_router, k):
    logits = X @ W_router                                        # (T, E)
    chosen = np.argsort(-logits, axis=1)[:, :k]                 # (T, k) expert ids
    gates = softmax_rows(np.take_along_axis(logits, chosen, axis=1))
    return chosen, gates, softmax_rows(logits)                  # full probabilities, for the aux loss


def moe_forward(X, W_router, experts, k):
    chosen, gates, _ = topk_route(X, W_router, k)
    out = np.zeros_like(X)
    for t in range(len(X)):
        for slot in range(k):
            out[t] += gates[t, slot] * experts[chosen[t, slot]](X[t])
    return out


d_moe, n_exp = 16, 6
expert_mats = [rng.normal(0, 0.1, (d_moe, d_moe)) for _ in range(n_exp)]
experts = [lambda v, M=M: np.tanh(v @ M) for M in expert_mats]
W_router = rng.normal(size=(d_moe, n_exp))
X_tok = rng.normal(size=(9, d_moe))

y_moe = moe_forward(X_tok, W_router, experts, k=2)
chosen, gates, _ = topk_route(X_tok, W_router, k=2)
assert y_moe.shape == X_tok.shape and np.allclose(gates.sum(axis=1), 1.0)
# If every expert were the same function, the MoE would collapse to that one dense MLP.
same = [experts[0]] * n_exp
assert np.allclose(moe_forward(X_tok, W_router, same, k=2), np.tanh(X_tok @ expert_mats[0]))
```

### Load balancing

Left alone, routing collapses: an expert that happens to be chosen early gets more gradient, gets better, gets chosen more, and the others starve. Collapse wastes the parameters and, under expert parallelism, overloads one GPU.

**The auxiliary loss.** The Switch Transformer (Fedus et al., 2021), which routes each token to a single expert, adds

$$
\mathcal{L}_{\text{aux}} = \alpha\, E \sum_{e=1}^{E} f_e\, P_e ,
$$

where $f_e$ is the fraction of tokens dispatched to expert $e$ and $P_e$ is the average router probability for expert $e$ over the batch, with $\alpha = 10^{-2}$ in the paper. Why this form? $f_e$ comes from an argmax, so it has no gradient. $P_e$ is differentiable. The product pushes down the router probability of whichever experts are currently over-used. If routing is perfectly balanced, $f_e = P_e = 1/E$ and the loss equals $\alpha$. If everything goes to one expert, it approaches $\alpha E$.

**Capacity** is the hard limit that goes with the soft loss: each expert accepts at most $\lceil c \cdot T / E \rceil$ tokens per batch for a **capacity factor** $c$, and overflow tokens skip the layer through the residual connection. [Parallelism strategies](../distributed-training/parallelism-strategies) simulates the drop rates.

**Balancing without a loss.** An auxiliary loss is a second objective pulling against the language-modeling loss. DeepSeek's **auxiliary-loss-free** balancing (Wang et al., 2024) instead adds a per-expert bias $b_e$ to the routing scores **only for choosing** the top $k$, not for weighting their outputs. After each step, the bias of an over-loaded expert is lowered and that of an under-loaded one raised. No gradient flows through the bias, so the balancing never distorts the language-modeling gradient. DeepSeek-V3 uses this with a bias update speed of 0.001 for most of training, plus a very small sequence-level balance loss (DeepSeek-AI, 2024b).

```python
def switch_aux_loss(router_probs, top1, n_experts, alpha=0.01):
    f = np.bincount(top1, minlength=n_experts) / len(top1)
    P = router_probs.mean(axis=0)
    return alpha * n_experts * np.sum(f * P)


T_tok, E_exp = 1000, 8
uniform_probs = np.full((T_tok, E_exp), 1 / E_exp)
balanced_top1 = np.arange(T_tok) % E_exp
assert np.isclose(switch_aux_loss(uniform_probs, balanced_top1, E_exp), 0.01)        # minimum: alpha
collapsed_probs = np.tile(np.eye(E_exp)[0], (T_tok, 1))
assert np.isclose(switch_aux_loss(collapsed_probs, np.zeros(T_tok, int), E_exp), 0.08)  # alpha * E


def bias_balanced_loads(affinity, k, steps, speed):
    """Aux-loss-free balancing: a bias steers top-k selection and is nudged against the observed load."""
    n_e = affinity.shape[1]
    bias = np.zeros(n_e)
    for _ in range(steps):
        picked = np.argsort(-(affinity + bias), axis=1)[:, :k]
        load = np.bincount(picked.ravel(), minlength=n_e)
        bias += speed * np.sign(load.mean() - load)
    return load


r_bias = np.random.default_rng(2)
skew = np.linspace(0.0, 0.6, 8)                                    # some experts are systematically favoured
affinity = 1 / (1 + np.exp(-(r_bias.normal(size=(512, 8)) * 0.3 + skew)))
before = bias_balanced_loads(affinity, k=2, steps=1, speed=0.0)
after = bias_balanced_loads(affinity, k=2, steps=300, speed=0.01)
assert before.max() / before.mean() > 2.0                          # badly unbalanced at the start
assert after.max() / after.mean() < 1.3                            # close to even after balancing
```

### Shared and fine-grained experts

DeepSeekMoE (Dai et al., 2024) argued for two refinements, both now common:

- **Fine-grained experts.** Split each expert into $m$ smaller ones and route to $m$ times as many. Compute is unchanged, but the number of possible expert combinations grows enormously, so experts can specialize more narrowly.
- **Shared experts.** A few experts process every token, unconditionally. They absorb common knowledge (syntax, frequent words) that every routed expert would otherwise have to duplicate.

DeepSeek-V3 is the far end of both ideas: each MoE layer has 1 shared expert and 256 routed experts, of which 8 are active per token, with 671B total and 37B active parameters; its first three layers keep dense MLPs (DeepSeek-AI, 2024b). Qwen2's MoE model uses 64 routed and 8 shared experts with 8 routed experts active (Yang et al., 2024).

### What MoE does not change

- **Attention is untouched.** MoE replaces the MLP only. The KV cache and attention cost are those of the dense model underneath.
- **Serving needs all experts resident.** Memory scales with total parameters, compute with active ones. MoE models favour large batches, where many tokens share each expert read, and fast interconnects for the all-to-all.
- **Training is more fragile.** Switch, for example, computed the router in float32 even when the rest of the model ran in bfloat16, because the router's softmax was a source of instability (Fedus et al., 2021).

## State space models and Mamba

Attention compares every token with every other one, so per-token cost grows with context length. A **recurrent** model keeps a fixed-size state and updates it once per token, so cost per token is constant. Classic RNNs ([Architectures](../deep-learning/architectures)) lost to transformers because they trained sequentially and forgot over long ranges. State space models are a family of recurrences designed to fix both problems.

### A linear recurrence

The core is a **linear** recurrence on a state $h_t \in \mathbb{R}^N$:

$$
h_t = \bar{A}\, h_{t-1} + \bar{B}\, x_t, \qquad y_t = C\, h_t .
$$

Linear in $h$ is the key word: there is no nonlinearity inside the recurrence (nonlinearities live between layers). That buys two things.

1. **When $\bar A, \bar B, C$ are fixed, the layer is a convolution.** Unrolling gives $y_t = \sum_{j \ge 0} C \bar{A}^j \bar{B}\, x_{t-j}$. The kernel $K_j = C \bar A^j \bar B$ can be computed once, and the whole sequence processed in parallel with a long convolution (often via the FFT). S4 (Gu et al., 2021) trained this way and ran as a recurrence at inference: parallel training, constant-memory generation.
2. **Even when the parameters vary per step, the recurrence is a scan.** Each step is an affine map $h \mapsto a_t h + b_t$, and composing affine maps is associative: applying $(a_1, b_1)$ then $(a_2, b_2)$ gives $(a_2 a_1,\; a_2 b_1 + b_2)$. Any associative operation can be computed over $n$ elements in $O(\log n)$ parallel steps (a **parallel prefix scan**). So training stays parallel.

### Selectivity

A fixed recurrence treats every token alike: it cannot decide that this token is important and that one is filler. **Mamba** (Gu and Dao, 2023) makes the step size $\Delta_t$ and the matrices $B_t$, $C_t$ functions of the current input. With a diagonal $A$, the per-step decay is $\bar a_t = e^{-\Delta_t A}$:

- a large $\Delta_t$ makes $\bar a_t \approx 0$: forget the old state and take in this token (a reset);
- a small $\Delta_t$ makes $\bar a_t \approx 1$: carry the state through and mostly ignore this token.

This is the same idea as the gates of an LSTM, applied to a linear recurrence. Input-dependent parameters rule out the convolution trick, so Mamba relies on the scan, implemented as a hardware-aware kernel that keeps the expanded state in on-chip memory, the same IO-aware thinking as FlashAttention. The paper reports linear scaling in sequence length, 5 times the inference throughput of transformers, and that a 3B Mamba matched transformers twice its size.

```python
def lti_recurrence(a, b, c, xs):
    h, ys = np.zeros_like(a), []
    for x in xs:
        h = a * h + b * x
        ys.append(c @ h)
    return np.array(ys)


def lti_convolution(a, b, c, xs):
    kernel = np.array([c @ (a ** j * b) for j in range(len(xs))])       # K_j = C A^j B
    return np.array([kernel[:t + 1][::-1] @ xs[:t + 1] for t in range(len(xs))])


a_ssm, b_ssm, c_ssm = rng.uniform(0.5, 0.95, 4), rng.normal(size=4), rng.normal(size=4)
xs_ssm = rng.normal(size=30)
assert np.allclose(lti_recurrence(a_ssm, b_ssm, c_ssm, xs_ssm), lti_convolution(a_ssm, b_ssm, c_ssm, xs_ssm))


def sequential_scan(a, b):
    h, out = np.zeros(a.shape[1]), []
    for t in range(len(a)):
        h = a[t] * h + b[t]
        out.append(h)
    return np.array(out)


def parallel_scan(a, b):
    """Hillis-Steele prefix scan over affine maps h -> a h + b. O(log n) rounds."""
    a, b = a.copy(), b.copy()
    step = 1
    while step < len(a):
        a_prev = np.vstack([np.ones((step, a.shape[1])), a[:-step]])
        b_prev = np.vstack([np.zeros((step, b.shape[1])), b[:-step]])
        a, b = a * a_prev, a * b_prev + b                 # compose earlier map, then this one
        step *= 2
    return b


def selective_coefficients(xs, w_delta, A_diag, B_proj):
    delta = np.log1p(np.exp(xs[:, None] * w_delta))       # softplus: positive, input-dependent step
    return np.exp(-delta * A_diag), delta * B_proj * xs[:, None]


xs_sel = rng.normal(size=37)
a_sel, b_sel = selective_coefficients(xs_sel, rng.normal(size=4), rng.uniform(0.5, 2, 4), rng.normal(size=4))
assert np.allclose(parallel_scan(a_sel, b_sel), sequential_scan(a_sel, b_sel))

# Selectivity: a token with a huge step size wipes the state, so earlier history stops mattering.
xs_reset = np.concatenate([rng.normal(size=10), [30.0], rng.normal(size=5)])
xs_other = xs_reset.copy()
xs_other[:10] = rng.normal(size=10)                        # different history before the reset token
w_d, A_d, B_p = np.full(4, 1.0), np.full(4, 1.0), np.ones(4)
h1 = sequential_scan(*selective_coefficients(xs_reset, w_d, A_d, B_p))
h2 = sequential_scan(*selective_coefficients(xs_other, w_d, A_d, B_p))
assert not np.allclose(h1[9], h2[9]) and np.allclose(h1[-1], h2[-1])
```

### The trade-off, and hybrids

A recurrent state is a fixed-size summary. Attention can look up any earlier token exactly; a state space model must decide, as tokens arrive, what to keep. Tasks that need precise recall of something seen long ago, such as copying a phone number from far back in the context, are where pure recurrent models are weakest.

**Hybrids** combine the two: mostly SSM layers for cheap long-range mixing, plus a few attention layers for exact retrieval. Jamba (Lieber et al., 2024) uses one attention layer for every seven Mamba layers and adds MoE every other layer (16 experts, top-2), giving 52B total and 12B active parameters. Because only one layer in eight keeps a KV cache, the paper reports a 4 GB cache at 256K tokens against 32 GB for Mixtral.

## Multi-token prediction

Next-token prediction asks the model for one token per position. **Multi-token prediction** (MTP) adds extra outputs that predict tokens further ahead from the same hidden state.

Gloeckle et al. (2024) put $n$ independent output heads on a shared trunk, head $k$ predicting token $t + k$, and average the losses. They report better sample efficiency on code at larger model sizes (their 13B models solved 12% more HumanEval problems and 17% more MBPP problems than next-token baselines), and that the extra heads can be used for self-speculative decoding, up to 3 times faster with 4-token prediction. The intuition: predicting several tokens ahead rewards representations that plan, not ones that only fit the immediate next token.

DeepSeek-V3 uses a sequential variant with depth 1: a small extra module takes the main model's hidden state together with the embedding of the next token and predicts the token after it, so the causal chain is kept. The MTP loss is weighted by 0.3 for the first 10T tokens and 0.1 afterwards. At inference the module can be dropped, or reused as the draft model for [speculative decoding](../inference-serving/speculative-decoding) (DeepSeek-AI, 2024b).

```python
def mtp_targets(tokens, n_heads):
    """Row k holds the target for head k (predicting token t + k + 1) at each position t; -1 = no target."""
    n = len(tokens)
    targets = np.full((n_heads, n), -1)
    for k in range(n_heads):
        targets[k, :n - k - 1] = tokens[k + 1:]
    return targets


toks = np.array([10, 11, 12, 13, 14])
tg = mtp_targets(toks, n_heads=3)
assert tg[0].tolist() == [11, 12, 13, 14, -1]          # ordinary next-token targets
assert tg[2].tolist() == [13, 14, -1, -1, -1]          # three tokens ahead
assert (tg >= 0).sum() == 4 + 3 + 2                    # later heads have fewer valid positions
```

## Hyperparameters that real models choose

Some choices are so consistent across models that they work as defaults. The numbers below are computed from published configurations, not invented.

```python
configs = {   # d_model, layers, query heads, kv heads, mlp hidden (from the papers cited)
    "Llama 3 8B":   (4096, 32, 32, 8, 14336),
    "Llama 3 70B":  (8192, 80, 64, 8, 28672),
    "Llama 3 405B": (16384, 126, 128, 8, 53248),
    "Mistral 7B":   (4096, 32, 32, 8, 14336),
    "Gemma 2 9B":   (3584, 42, 16, 8, 28672),
}


def shape_stats(d, layers, heads, kv_heads, hidden):
    return {"mlp_ratio": hidden / d, "width_per_layer": d / layers,
            "head_dim": d // heads, "queries_per_kv": heads // kv_heads}


stats = {name: shape_stats(*cfg) for name, cfg in configs.items()}
assert stats["Llama 3 8B"]["mlp_ratio"] == 3.5 and stats["Llama 3 405B"]["mlp_ratio"] == 3.25
assert all(s["head_dim"] == 128 for name, s in stats.items() if "Gemma" not in name)
assert stats["Gemma 2 9B"]["head_dim"] == 224        # d / heads; Gemma 2 9B's published head size is 256
assert all(80 < s["width_per_layer"] < 135 for s in stats.values())     # 85 (Gemma 2 9B) to 130
assert [s["queries_per_kv"] for s in stats.values()] == [4, 8, 16, 4, 2]
```

What the numbers show:

- **MLP ratio.** Gated MLPs sit between $\tfrac{8}{3}$ and 4 for Llama 3 and Mistral. Gemma 2 is an outlier at 8 (its paper lists a feed-forward dimension of 28,672 for $d = 3{,}584$).
- **Head width around 128,** with more heads as models grow. Heads are not always $d/h$: Gemma 2 9B uses 16 heads of size 256, so its attention width exceeds $d$.
- **Aspect ratio.** Width per layer stays between about 85 and 130. [Tokenization, pretraining and scaling](./tokenization-and-pretraining) noted that within a broad range the depth-width split matters little; these models sit in the middle of it.
- **Queries per KV head** between 2 and 16. Bigger models share more, because their caches are the largest.

## Comparing open model families

Every claim below is taken from the cited paper for that model. Blank means "not stated in the source used here", not "absent".

| Model | Attention and positions | MLP | Notable |
|---|---|---|---|
| Llama 3 (8B, 70B, 405B) | GQA, 8 KV heads; RoPE base 500,000; up to 128K context | Dense SwiGLU | 128K-token vocabulary; mask stops attention across documents packed in one sequence |
| Mistral 7B | GQA, 8 KV heads; sliding window 4,096 | Dense, hidden 14,336 | Rolling-buffer KV cache |
| Mixtral 8x7B | GQA, 8 KV heads; dense 32K context | MoE: 8 experts, top-2 | 47B total, 13B active |
| Gemma 2 | GQA; alternating local (4,096) and global (8,192) layers | GeGLU | RMSNorm before and after sub-layers; logit soft-capping |
| Qwen2 | GQA; RoPE base raised to 1,000,000; YaRN and dual chunk attention for long context | SwiGLU; one MoE variant | Bias on QKV projections |
| DeepSeek-V3 | MLA ($d_c = 512$); YaRN to 128K | MoE: 1 shared + 256 routed, 8 active | 671B total, 37B active; aux-loss-free balancing; MTP |
| Jamba | Hybrid: 1 attention layer per 7 Mamba layers | MoE every 2 layers, 16 experts, top-2 | 52B total, 12B active; 256K context |

Two things stand out. The dense recipe of pre-norm RMSNorm, a gated MLP, RoPE and GQA is close to universal. And the frontier of change has moved to the two places where memory traffic bites hardest: the KV cache (GQA, MLA, sliding windows, hybrids) and the MLP's parameters (MoE).

## Common traps

- **Thinking MQA or GQA reduces attention FLOPs.** Every query head still scores every key. What shrinks is the cache and the bytes read per decode step, which is what matters for memory-bound decode.
- **Assuming FlashAttention is an approximation.** It computes exactly the same function as standard attention, up to floating-point rounding. It changes the order of operations and the memory traffic, not the math.
- **Calling MLA "low-rank attention" and stopping there.** The cached latent is low rank, but the point is absorption: the up-projections fold into the query and output so attention runs on the latents. Without decoupled RoPE that folding is impossible.
- **Reading an MoE model's total parameter count as its cost.** Training and decode FLOPs follow the active parameters; memory follows the total.
- **Assuming a sliding-window model sees its theoretical span.** Information beyond one window only arrives indirectly, layer by layer, and it fades.
- **Extending context by changing the RoPE base at inference without any training.** Interpolation and YaRN still need some long-sequence fine-tuning to work well, and the model must also be evaluated on actually using the long context.
- **Swapping post-norm for pre-norm without the final normalization.** Pre-norm leaves the residual stream un-normalized, so the stack needs one RMSNorm after the last block.
- **Treating state space models as RNNs with a new name.** The linear recurrence is what makes parallel scans and convolutions possible; a nonlinear RNN has neither.

## Explain it simply

Imagine the 2017 transformer as a well-designed car. Since then, engineers have kept the chassis and swapped parts. They moved the shock absorbers (normalization) so the car stays stable at high speed. They fitted a more efficient engine (the gated MLP). They replaced the odometer with a set of clock hands spinning at different speeds (RoPE), and learned how to slow the slow hands down so the car can drive further than it was tested for.

Most of the remaining changes are about luggage. While writing an answer, the model keeps notes on everything it has read, and those notes fill the trunk. Grouped-query attention lets several passengers share one suitcase. Latent attention vacuum-packs the suitcase. A sliding window only keeps the last few miles of notes. FlashAttention is a better packing routine that never unpacks everything on the floor. A mixture of experts is a car with eight specialist drivers in the back, where only two drive at any moment. Mamba replaces the trunk with a single notebook it keeps rewriting, which never grows but has to choose what to keep.

## Practice questions

1. What two parts of LayerNorm does RMSNorm remove, and which property of LayerNorm does it keep?
2. A gated MLP with hidden size $h$ has how many parameters for model width $d$? What $h$ matches the parameter count of a classic MLP with hidden size $4d$?
3. Derive, using complex numbers, why a rotary embedding makes the query-key score depend only on $m - n$.
4. Why does a model trained at length $L$ break at length $4L$ with RoPE, and which RoPE pairs are responsible?
5. Position interpolation and NTK-by-parts both extend context. What does interpolation sacrifice that NTK-by-parts avoids?
6. A model has 80 layers, 64 query heads of width 128 and 8 KV heads. How many bytes of KV cache does one token need in 16-bit storage? How much would full MHA need?
7. In MLA, why can $W^{UK}$ be absorbed into the query projection, and why does RoPE prevent this without the decoupled rotary key?
8. In the online softmax, what state is kept per query row, and why is merging two states exact rather than approximate?
9. In FlashAttention's backward pass, how is $P$ obtained without storing it, and why is $D_i = dO_i \cdot O_i$?
10. A sliding-window model has window 4,096 and 32 layers. What is its theoretical receptive field, and why is it only theoretical?
11. In the Switch auxiliary loss, why is the product $f_e P_e$ used instead of $f_e$ alone? What values does the loss take for perfect balance and for total collapse?
12. Why can a selective state space model still be trained in parallel, even though it is no longer a convolution?

::: details Answers
1. The mean subtraction and the bias. It keeps scale invariance: multiplying the input by a positive constant does not change the output, which is the property that stabilizes training.
2. $3dh$, for the gate, up and down matrices. Setting $3dh = 8d^2$ gives $h = \tfrac{8}{3}d$.
3. Write each pair as a complex number and rotate by $e^{i m\theta}$. The dot product of two 2D vectors is $\operatorname{Re}(a \overline{b})$, so the score is $\operatorname{Re}(q e^{im\theta}\, \overline{k} e^{-in\theta}) = \operatorname{Re}(q\overline{k} e^{i(m-n)\theta})$. Summing over pairs keeps the dependence on $m - n$ only.
4. Past $L$, offsets produce rotation angles never seen in training. Fast pairs have wrapped around many times during training so all their angles are familiar; the slow pairs, whose wavelength exceeds $L$, only ever covered part of the circle and now produce unseen angles.
5. Interpolation divides every position by $s$, which also makes neighbouring tokens $s$ times closer in the fast pairs, losing local resolution. NTK-by-parts leaves the fast pairs unchanged and interpolates only the slow ones.
6. $2 \times 80 \times 8 \times 128 \times 2 = 327{,}680$ bytes, about 0.31 MiB. Full MHA stores 64 KV heads instead of 8, so 8 times more: 2.5 MiB.
7. The score is $(W^Q h_t)^\top W^{UK} c_s$, and $W^{UK\top} W^Q$ is a fixed matrix that can be precomputed, so the query is mapped into latent space and dotted with the cached latents. With RoPE, a position-dependent rotation sits between $W^Q$ and $W^{UK}$, so the folded matrix changes with the offset. The decoupled rotary key carries position in separate dimensions, leaving the latent part rotation-free.
8. A running maximum $m$, a running sum of exponentials $\ell$ relative to $m$, and a running weighted sum of values $u$ relative to $m$. Merging multiplies each partial sum by $e^{m_{\text{old}} - m_{\text{new}}}$, which re-expresses it exactly relative to the new maximum; no term is dropped or estimated.
9. The forward pass saves the log-sum-exp per row; the backward pass recomputes $S_{ij}$ from tiles of $Q$ and $K$ and sets $P_{ij} = e^{S_{ij} - \text{LSE}_i}$. And $D_i = \sum_j P_{ij} (dO_i \cdot v_j) = dO_i \cdot \sum_j P_{ij} v_j = dO_i \cdot O_i$.
10. About $4{,}096 \times 32 \approx 131$K tokens. Information from beyond one window must pass through intermediate positions, one window per layer, so it arrives weakened and only along indirect paths.
11. $f_e$ comes from a hard top-k choice and has no gradient; $P_e$ is differentiable, so the product lets gradients lower the probability of over-used experts. Perfect balance gives $\alpha$; total collapse approaches $\alpha E$.
12. The recurrence is still linear in the state: each step is an affine map $h \mapsto a_t h + b_t$. Composing affine maps is associative, so a parallel prefix scan computes all states in $O(\log n)$ parallel rounds.
:::

## Further reading

- Stanford CS336, [Language Modeling from Scratch](https://cs336.stanford.edu), lectures on architectures and mixture of experts. Free lecture materials.
- Sebastian Raschka, [The Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison). A free, regularly updated walk through many open models' architectural choices.
- Zhang and Sennrich, [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) (2019); Xiong et al., [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745) (2020).
- Shazeer, [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) (2020).
- Su et al., [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) (2021).
- Chen et al., [Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595) (2023); Peng et al., [YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071) (2023).
- Shazeer, [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150) (2019), MQA; Ainslie et al., [GQA](https://arxiv.org/abs/2305.13245) (2023).
- DeepSeek-AI, [DeepSeek-V2](https://arxiv.org/abs/2405.04434) (2024a), MLA; DeepSeek-AI, [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) (2024b).
- Milakov and Gimelshein, [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867) (2018); Dao et al., [FlashAttention](https://arxiv.org/abs/2205.14135) (2022); Dao, [FlashAttention-2](https://arxiv.org/abs/2307.08691) (2023).
- Child et al., [Generating Long Sequences with Sparse Transformers](https://arxiv.org/abs/1904.10509) (2019); Beltagy et al., [Longformer](https://arxiv.org/abs/2004.05150) (2020); Jiang et al., [Mistral 7B](https://arxiv.org/abs/2310.06825) (2023).
- Shazeer et al., [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538) (2017); Fedus et al., [Switch Transformers](https://arxiv.org/abs/2101.03961) (2021); Jiang et al., [Mixtral of Experts](https://arxiv.org/abs/2401.04088) (2024); Dai et al., [DeepSeekMoE](https://arxiv.org/abs/2401.06066) (2024); Wang et al., [Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664) (2024).
- Gu et al., [Efficiently Modeling Long Sequences with Structured State Spaces](https://arxiv.org/abs/2111.00396) (2021); Gu and Dao, [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752) (2023); Lieber et al., [Jamba: A Hybrid Transformer-Mamba Language Model](https://arxiv.org/abs/2403.19887) (2024).
- Gloeckle et al., [Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737) (2024).
- Model reports used for the comparison table: Llama Team, [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) (2024); Gemma Team, [Gemma 2](https://arxiv.org/abs/2408.00118) (2024); Yang et al., [Qwen2 Technical Report](https://arxiv.org/abs/2407.10671) (2024).
