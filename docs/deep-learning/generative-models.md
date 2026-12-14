---
title: "Generative models: VAEs, GANs, diffusion and flow matching"
description: "How neural networks learn to sample new data: autoencoders and the ELBO, the GAN game, diffusion and its denoising loss, guidance, and flow matching."
---

# Generative models: VAEs, GANs, diffusion and flow matching

A **generative model** learns to produce new samples that look like its training data, such as images or audio. This chapter covers the main families: variational autoencoders (VAEs), generative adversarial networks (GANs), diffusion models and flow matching.

## Where this fits

Most of the networks in the earlier deep learning chapters are **discriminative**: given an input $x$, predict a label $y$. A **generative model** does something harder. It is given a pile of examples (images, audio clips, molecules) with no labels, and it must learn the distribution $p_{\text{data}}(x)$ they came from well enough to **produce new examples** that could plausibly have been in the pile.

This chapter uses [backpropagation](./backpropagation) and the [architectures](./architectures) chapter for the networks, [probability](../math/probability) for densities and expectations, and [information theory](../math/information-theory) for the KL divergence. Language models are generative too. They take the autoregressive route (predict the next token), which is covered in [Transformers in detail](../llms/transformers). This chapter covers the families that dominate continuous data such as images.

All four families solve the same problem with the same basic trick, and differ in how they train it.

## The shared idea: turn noise into data

Sampling from a simple distribution is easy: a computer can draw standard Gaussian noise $z \sim \mathcal{N}(0, I)$ all day. Sampling from "the distribution of photographs" is not. So every model here learns a **function that transforms easy noise into data**:

$$
z \sim \mathcal{N}(0, I) \quad\longrightarrow\quad x = G_\theta(z) .
$$

A neural network is flexible enough to represent such a function. The difficulty is training it. In supervised learning each input comes with its correct output. Here, nobody tells you which noise vector should become which photograph. There is no paired target, so there is nothing obvious to compute a loss against. Each family is a different answer to the question "what loss do we minimize?":

| Family | How it gets a training signal |
|---|---|
| VAE | Learn an encoder that proposes which $z$ goes with each $x$ |
| GAN | Train a second network to tell real from fake, and fool it |
| Diffusion | Destroy data with noise step by step, and learn to undo one step |
| Flow matching | Draw a path from a noise sample to a data sample, and learn its velocity |

A useful thing to notice in advance: the last two create their own paired targets by **corrupting real data**, which turns generation into ordinary regression. That is a large part of why they train so reliably.

## From autoencoders to VAEs

### Autoencoders compress, but do not generate

An **autoencoder** is two networks. The **encoder** maps an input $x$ to a small vector $z$ (the **latent code**), and the **decoder** maps $z$ back to a reconstruction $\hat{x}$. Training minimizes the reconstruction error $\lVert x - \hat{x} \rVert^2$. Because $z$ is much smaller than $x$, the network is forced to keep only what matters.

It is tempting to generate by feeding the decoder a random $z$. That fails. Nothing in the training told the encoder how to arrange its codes. They end up scattered in arbitrary clumps with gaps between them, and the decoder has never seen the gaps, so a random $z$ decodes to garbage. An autoencoder learns a compression scheme. It does not learn a distribution you can sample from.

### The VAE fix: make the latent space a known distribution

A **variational autoencoder** (Kingma and Welling, 2013) starts from a probabilistic story of how data is generated:

1. Draw a latent $z$ from a fixed **prior**, $p(z) = \mathcal{N}(0, I)$.
2. Draw $x$ from a **decoder** distribution $p_\theta(x \mid z)$, whose parameters are produced by a network.

If we can fit this model, generating is trivial: do steps 1 and 2. Fitting means maximizing the likelihood of the training data,

$$
p_\theta(x) = \int p_\theta(x \mid z)\, p(z)\, dz .
$$

That integral runs over every possible $z$ and cannot be computed for a neural decoder. And the thing we would need to train efficiently, the **posterior** $p_\theta(z \mid x)$ (which latents could have produced this $x$?), needs the same integral in its denominator.

The VAE's move is to **approximate the posterior with another network**, the encoder $q_\phi(z \mid x)$. For each $x$ it outputs a mean $\mu$ and a standard deviation $\sigma$, defining a Gaussian over $z$.

<figure>
<svg viewBox="0 0 410 150" width="410" role="img" aria-label="VAE: the encoder maps x to a mean and standard deviation, a latent z is sampled, and the decoder maps z to a reconstruction">
  <defs><marker id="gm1" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="8" y="50" width="40" height="40" rx="4"/>
    <path d="M70 40 L130 55 L130 85 L70 100 z"/>
    <rect x="150" y="38" width="46" height="26" rx="4"/>
    <rect x="150" y="76" width="46" height="26" rx="4"/>
    <circle cx="238" cy="70" r="17"/>
    <path d="M280 55 L340 40 L340 100 L280 85 z"/>
    <rect x="362" y="50" width="40" height="40" rx="4"/>
    <path d="M48 70 L66 70" marker-end="url(#gm1)"/>
    <path d="M130 62 L146 54" marker-end="url(#gm1)"/>
    <path d="M130 78 L146 86" marker-end="url(#gm1)"/>
    <path d="M196 52 L220 62" marker-end="url(#gm1)"/>
    <path d="M196 88 L220 78" marker-end="url(#gm1)"/>
    <path d="M255 70 L276 70" marker-end="url(#gm1)"/>
    <path d="M340 70 L358 70" marker-end="url(#gm1)"/>
    <path d="M238 122 L238 91" marker-end="url(#gm1)" stroke-dasharray="4 3"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="28" y="75">x</text>
    <text x="100" y="75">encoder</text>
    <text x="173" y="56">μ</text><text x="173" y="94">σ</text>
    <text x="238" y="75">z</text>
    <text x="310" y="75">decoder</text>
    <text x="382" y="75">x̂</text>
    <text x="238" y="138" font-size="12">noise ε ~ N(0, I)</text>
    <text x="238" y="30" font-size="12">z = μ + σ · ε</text>
  </g>
</svg>
<figcaption>A VAE. The encoder outputs a distribution over latents instead of a single code. The sample is written as a deterministic function of μ, σ and outside noise, so gradients can flow through it.</figcaption>
</figure>

### Deriving the ELBO

We want $\log p_\theta(x)$ but can only work with $q_\phi$. Start from the KL divergence between the approximate and true posteriors, which is never negative:

$$
\begin{aligned}
\mathrm{KL}\big(q_\phi(z \mid x)\,\Vert\,p_\theta(z \mid x)\big)
&= \mathbb{E}_{q}\!\left[\log \frac{q_\phi(z \mid x)}{p_\theta(z \mid x)}\right] \\
&= \mathbb{E}_{q}\!\left[\log \frac{q_\phi(z \mid x)\, p_\theta(x)}{p_\theta(x, z)}\right]
\qquad \text{(Bayes: } p(z \mid x) = p(x,z)/p(x)\text{)} \\
&= \log p_\theta(x) - \mathbb{E}_{q}\!\left[\log \frac{p_\theta(x, z)}{q_\phi(z \mid x)}\right] .
\end{aligned}
$$

The term $\log p_\theta(x)$ came out of the expectation because it does not depend on $z$. Rearranging:

$$
\log p_\theta(x) = \underbrace{\mathbb{E}_{q}\!\left[\log \frac{p_\theta(x, z)}{q_\phi(z \mid x)}\right]}_{\text{ELBO}} + \underbrace{\mathrm{KL}\big(q_\phi(z \mid x)\,\Vert\,p_\theta(z \mid x)\big)}_{\ge 0} .
$$

So the first term is a lower bound on the log-likelihood: the **evidence lower bound**, or ELBO. ("Evidence" is another name for $p(x)$.) Maximizing it does two good things at once: it pushes up the likelihood, and it shrinks the gap, which means the encoder gets closer to the true posterior. The bound is tight exactly when $q_\phi$ equals the true posterior.

Splitting $p_\theta(x, z) = p_\theta(x \mid z)\,p(z)$ gives the form that is actually trained:

$$
\text{ELBO} = \underbrace{\mathbb{E}_{q_\phi(z \mid x)}\big[\log p_\theta(x \mid z)\big]}_{\text{reconstruction}} \;-\; \underbrace{\mathrm{KL}\big(q_\phi(z \mid x)\,\Vert\,p(z)\big)}_{\text{regularizer}} .
$$

Read the two terms as a tug of war:

- **Reconstruction:** encode $x$, sample a $z$, decode. The decoder should assign high probability to the original $x$. With a Gaussian decoder of fixed variance this is a scaled negative squared error, so it is the autoencoder loss.
- **Regularizer:** the encoder's distribution for each $x$ should stay close to the prior $\mathcal{N}(0, I)$. This is what the plain autoencoder lacked. It packs the codes into the region the prior covers and makes each code a blob instead of a point, so the gaps are filled and sampling from the prior lands on something the decoder understands.

For a Gaussian encoder and standard normal prior the KL term has a closed form, per latent dimension:

$$
\mathrm{KL}\big(\mathcal{N}(\mu, \sigma^2)\,\Vert\,\mathcal{N}(0, 1)\big) = \tfrac{1}{2}\left(\mu^2 + \sigma^2 - \log \sigma^2 - 1\right).
$$

The bound can be checked exactly on a model small enough to solve by hand: $z \sim \mathcal{N}(0,1)$ and $x \mid z \sim \mathcal{N}(z, s^2)$. Here the true evidence is $\mathcal{N}(x; 0, 1 + s^2)$ and the true posterior is Gaussian with mean $x/(1+s^2)$ and variance $s^2/(1+s^2)$.

```python
import numpy as np


def kl_to_standard_normal(mu, var):
    return 0.5 * (mu**2 + var - np.log(var) - 1.0)


def elbo_linear_gaussian(x, mu, var, s2):
    """ELBO for z ~ N(0,1), x|z ~ N(z, s2), with q(z|x) = N(mu, var). All in closed form."""
    reconstruction = -0.5 * np.log(2 * np.pi * s2) - ((x - mu) ** 2 + var) / (2 * s2)
    return reconstruction - kl_to_standard_normal(mu, var)


x_obs, s2 = 1.5, 0.5
log_evidence = -0.5 * np.log(2 * np.pi * (1 + s2)) - x_obs**2 / (2 * (1 + s2))

# Any encoder gives a lower bound ...
for mu, var in [(0.0, 1.0), (1.5, 0.1), (0.8, 0.5), (-1.0, 2.0)]:
    assert elbo_linear_gaussian(x_obs, mu, var, s2) < log_evidence

# ... and the true posterior makes the bound tight.
post_mu, post_var = x_obs / (1 + s2), s2 / (1 + s2)
assert np.isclose(elbo_linear_gaussian(x_obs, post_mu, post_var, s2), log_evidence)

# The KL formula agrees with a Monte Carlo estimate of E_q[log q - log p].
rng = np.random.default_rng(0)
z = 0.7 + np.sqrt(0.4) * rng.standard_normal(400_000)
log_q = -0.5 * np.log(2 * np.pi * 0.4) - (z - 0.7) ** 2 / (2 * 0.4)
log_p = -0.5 * np.log(2 * np.pi) - z**2 / 2
assert abs((log_q - log_p).mean() - kl_to_standard_normal(0.7, 0.4)) < 0.01
```

The same bound used for inferring parameters rather than latents is [variational inference](../math/bayesian-inference#variational-inference).

### The reparameterization trick

The reconstruction term is an expectation over samples $z \sim q_\phi(z \mid x)$, and we need its gradient with respect to the encoder's parameters. But "draw a random sample" is not a differentiable operation: you cannot backpropagate through a dice roll.

The trick is to move the randomness outside the network. Instead of sampling $z$ directly, sample $\epsilon \sim \mathcal{N}(0, I)$ and compute

$$
z = \mu_\phi(x) + \sigma_\phi(x) \cdot \epsilon .
$$

This $z$ has exactly the same distribution, but it is now a deterministic, differentiable function of $\mu$ and $\sigma$, with the noise as an extra input. Gradients flow from the decoder's loss back through $z$ into the encoder. This is the dashed arrow in the figure.

### What VAEs are good and bad at

VAEs train stably with a single loss, give a usable encoder, and produce a smooth latent space where interpolating between two codes gives sensible in-between outputs. Their classic weakness is **blurry samples**. A simple Gaussian decoder is rewarded for hedging: when several sharp images are plausible for a latent, the squared-error optimum is their average. The other known failure is **posterior collapse**: a powerful decoder learns to ignore $z$, and the encoder gives up and outputs the prior for every input, driving the KL term to zero.

The VAE idea did not go away. It survives as the compression stage inside latent diffusion, below.

## GANs

A **generative adversarial network** (Goodfellow et al., 2014) drops likelihood altogether. It keeps the generator $G(z)$ and asks a different question: can a second network tell its samples from real data?

- The **discriminator** $D(x)$ outputs the probability that $x$ is real. It is trained as an ordinary binary classifier on real examples (label 1) and generated ones (label 0).
- The **generator** is trained to make the discriminator wrong.

<figure>
<svg viewBox="0 0 410 166" width="410" role="img" aria-label="GAN: noise goes through the generator to make fake samples, which the discriminator compares with real data">
  <defs><marker id="gm2" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="8" y="88" width="52" height="34" rx="4"/>
    <rect x="86" y="88" width="84" height="34" rx="4"/>
    <rect x="196" y="88" width="52" height="34" rx="4"/>
    <rect x="196" y="18" width="52" height="34" rx="4"/>
    <rect x="270" y="52" width="92" height="36" rx="4"/>
    <path d="M60 105 L82 105" marker-end="url(#gm2)"/>
    <path d="M170 105 L192 105" marker-end="url(#gm2)"/>
    <path d="M248 100 L266 82" marker-end="url(#gm2)"/>
    <path d="M248 38 L266 56" marker-end="url(#gm2)"/>
    <path d="M316 52 L316 34" marker-end="url(#gm2)"/>
    <path d="M316 88 L316 140 L128 140 L128 126" marker-end="url(#gm2)" stroke-dasharray="4 3"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="34" y="110">noise z</text>
    <text x="128" y="110">generator</text>
    <text x="222" y="110">fake</text>
    <text x="222" y="40">real</text>
    <text x="316" y="75" font-size="12">discriminator</text>
    <text x="316" y="24" font-size="12">real or fake?</text>
    <text x="222" y="158" font-size="12">gradient: "be more convincing"</text>
  </g>
</svg>
<figcaption>A GAN. The generator never sees real data directly. Its only training signal is the gradient that comes back through the discriminator.</figcaption>
</figure>

### The minimax objective

Both goals are captured by one value function that the discriminator maximizes and the generator minimizes:

$$
\min_G \max_D \; V(D, G) = \mathbb{E}_{x \sim p_{\text{data}}}\big[\log D(x)\big] + \mathbb{E}_{z \sim p(z)}\big[\log\big(1 - D(G(z))\big)\big] .
$$

The first term rewards $D$ for scoring real data near 1. The second rewards $D$ for scoring fakes near 0, and it is the only term $G$ affects: $G$ wants $D(G(z))$ near 1.

**What the game optimizes.** Fix the generator, with sample distribution $p_g$. At each point $x$ the discriminator is choosing a number $d$ to maximize $p_{\text{data}}(x) \log d + p_g(x) \log(1 - d)$. Setting the derivative to zero gives

$$
D^*(x) = \frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_g(x)} ,
$$

which is just Bayes' rule for "what fraction of samples at this point are real?". Substituting $D^*$ back in, the generator's objective becomes

$$
V(D^*, G) = -\log 4 + 2\,\mathrm{JSD}\big(p_{\text{data}} \,\Vert\, p_g\big),
$$

where JSD is the Jensen-Shannon divergence, a symmetric relative of the KL divergence that is zero only when the two distributions are equal. So against a perfect discriminator, the generator is minimizing a genuine distance between its distribution and the data's, and the minimum is $p_g = p_{\text{data}}$, where $D^* = \tfrac12$ everywhere: the discriminator can do no better than a coin flip.

The identity is easy to verify on small discrete distributions:

```python
def gan_value_at_optimal_d(p_data, p_gen):
    d_star = p_data / (p_data + p_gen)
    return np.sum(p_data * np.log(d_star)) + np.sum(p_gen * np.log(1 - d_star))


def jensen_shannon(p, q):
    m = 0.5 * (p + q)
    return 0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m))


p_data = np.array([0.5, 0.3, 0.2])
p_gen = np.array([0.1, 0.2, 0.7])
assert np.isclose(gan_value_at_optimal_d(p_data, p_gen),
                  -np.log(4) + 2 * jensen_shannon(p_data, p_gen))
assert np.isclose(gan_value_at_optimal_d(p_data, p_data), -np.log(4))   # the generator's best case
```

### Why GANs are hard to train

That analysis assumes the discriminator is optimal at every step and that both players have unlimited capacity. Practice is messier, because training is a two-player game solved by alternating gradient steps, not the minimization of one fixed loss.

- **Vanishing generator gradients.** Early on, fakes are obviously fake, $D(G(z)) \approx 0$, and $\log(1 - D(G(z)))$ is nearly flat there. The original paper's fix is the **non-saturating loss**: train $G$ to maximize $\log D(G(z))$ instead, which has the same goal and strong gradients exactly when the generator is losing.
- **No convergence guarantee.** Each player's update changes the other's loss surface. The pair can circle or oscillate instead of settling. There is also no single number that says training is going well, since a low generator loss may just mean a weak discriminator.
- **Mode collapse.** The generator is rewarded for producing samples the discriminator accepts. Nothing in its loss directly rewards **covering** all of the data. It can win by producing a few very convincing outputs and ignoring the rest of the distribution: a face generator that makes the same handful of faces. When the discriminator learns to reject those, the generator jumps to a different small set, and the chase continues.

Many later variants target these problems. The Wasserstein GAN (Arjovsky et al., 2017), for example, replaces the Jensen-Shannon objective with a distance that still gives useful gradients when the real and generated distributions do not overlap.

GANs remain attractive for one reason: sampling is a **single forward pass**, and the samples are sharp, because the discriminator punishes blur. For image generation they have largely been displaced by diffusion models, which give up that speed in exchange for stable training and much better coverage of the data.

Why the two players circle instead of settling is shown on a two-variable game in [Game theory](../math/game-theory#why-gradient-descent-ascent-cycles).

## Diffusion models

Diffusion models (Sohl-Dickstein et al., 2015; Ho et al., 2020) come from a simple observation: **destroying data is easy, and each small step of destruction is easy to undo.** Add a little Gaussian noise to an image and you can nearly guess the original. So define a gradual noising process with many small steps, and train a network to reverse one step at a time. To generate, start from pure noise and apply the learned reversal repeatedly.

<figure>
<svg viewBox="0 0 410 130" width="410" role="img" aria-label="Diffusion chain from data x0 to noise xT, with the fixed forward process above and the learned reverse process below">
  <defs><marker id="gm3" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <circle cx="35" cy="65" r="20"/><circle cx="120" cy="65" r="20"/><circle cx="290" cy="65" r="20"/><circle cx="375" cy="65" r="20"/>
    <path d="M52 52 C70 38 88 38 104 51" marker-end="url(#gm3)"/>
    <path d="M137 52 C155 38 172 38 188 48" marker-end="url(#gm3)"/>
    <path d="M222 48 C238 38 256 38 274 51" marker-end="url(#gm3)"/>
    <path d="M307 52 C325 38 343 38 359 51" marker-end="url(#gm3)"/>
    <g stroke-dasharray="4 3">
      <path d="M359 79 C343 92 325 92 307 79" marker-end="url(#gm3)"/>
      <path d="M274 79 C256 92 238 92 222 82" marker-end="url(#gm3)"/>
      <path d="M188 82 C172 92 155 92 137 79" marker-end="url(#gm3)"/>
      <path d="M104 79 C88 92 70 92 52 79" marker-end="url(#gm3)"/>
    </g>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="35" y="70">x<tspan dy="4" font-size="10">0</tspan></text><text x="120" y="70">x<tspan dy="4" font-size="10">1</tspan></text><text x="205" y="70">. . .</text><text x="290" y="70">x<tspan dy="4" font-size="10">T-1</tspan></text><text x="375" y="70">x<tspan dy="4" font-size="10">T</tspan></text>
    <g font-size="12">
      <text x="205" y="20">forward: add a little noise (fixed, no learning)</text>
      <text x="205" y="118">reverse: remove a little noise (learned)</text>
      <text x="35" y="100">data</text><text x="375" y="100">noise</text>
    </g>
  </g>
</svg>
<figcaption>The forward process is a fixed recipe. Only the reverse process has parameters.</figcaption>
</figure>

### Forward noising

Pick a **noise schedule** $\beta_1, \dots, \beta_T$ of small numbers. Each forward step shrinks the current value slightly and adds Gaussian noise of variance $\beta_t$:

$$
q(x_t \mid x_{t-1}) = \mathcal{N}\big(\sqrt{1 - \beta_t}\; x_{t-1},\; \beta_t I\big).
$$

The shrink factor $\sqrt{1 - \beta_t}$ is chosen so that the total variance does not grow: if $x_{t-1}$ has unit variance, so does $x_t$. Without it the values would drift off to infinity.

Because each step is "scale, then add Gaussian noise", and a sum of Gaussians is Gaussian, many steps compose into one. Writing $\alpha_t = 1 - \beta_t$ and $\bar\alpha_t = \alpha_1 \alpha_2 \cdots \alpha_t$,

$$
x_t = \sqrt{\bar\alpha_t}\; x_0 + \sqrt{1 - \bar\alpha_t}\;\epsilon, \qquad \epsilon \sim \mathcal{N}(0, I).
$$

This closed form is what makes training cheap: you can jump straight to any noise level in one line, with no need to simulate the chain. As $t$ grows, $\bar\alpha_t$ falls towards 0, so the signal fades and $x_T$ is essentially pure standard Gaussian noise, whatever $x_0$ was.

The running example for the rest of the chapter is one-dimensional data from a mixture of two Gaussians: 30% of the mass near $-2$ and 70% near $+2$.

```python
MEANS = np.array([-2.0, 2.0])
WEIGHTS = np.array([0.3, 0.7])
STD = 0.3


def sample_data(n, rng):
    component = rng.choice(2, size=n, p=WEIGHTS)
    return MEANS[component] + STD * rng.standard_normal(n)


T = 200
betas = np.linspace(1e-4, 0.05, T)
alphas = 1.0 - betas
alpha_bar = np.cumprod(alphas)
assert alpha_bar[-1] < 0.01                    # almost no signal left at the last step


def noise_to_level(x0, t, eps):
    """Jump straight to step t (0-indexed) of the forward process."""
    return np.sqrt(alpha_bar[t]) * x0 + np.sqrt(1 - alpha_bar[t]) * eps


rng = np.random.default_rng(0)
x0 = sample_data(100_000, rng)

# Simulating the chain one step at a time matches the one-line jump in distribution.
x = x0.copy()
for t in range(T):
    x = np.sqrt(alphas[t]) * x + np.sqrt(betas[t]) * rng.standard_normal(len(x))
jumped = noise_to_level(x0, T - 1, rng.standard_normal(len(x0)))
assert abs(x.mean() - jumped.mean()) < 0.02 and abs(x.std() - jumped.std()) < 0.02
assert abs(x.std() - 1.0) < 0.02               # the end of the chain is close to N(0, 1)
```

### The denoising objective

To reverse the chain we need $q(x_{t-1} \mid x_t)$: given a noisy value, where did it come from one step earlier? Two facts make this learnable.

1. When $\beta_t$ is small, the reverse of a Gaussian step is itself close to Gaussian. So the model only has to output a **mean** (the variance can be fixed), which is why many small steps are used instead of a few big ones.
2. If you also knew the clean $x_0$, the reverse step would be known exactly. By Bayes' rule, $q(x_{t-1} \mid x_t, x_0)$ is Gaussian with mean

$$
\tilde\mu_t = \frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1 - \bar\alpha_t}\, x_0 + \frac{\sqrt{\alpha_t}\,(1 - \bar\alpha_{t-1})}{1 - \bar\alpha_t}\, x_t .
$$

The model does not know $x_0$ at sampling time, so it must guess. Since $x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\,\epsilon$, guessing $x_0$ is equivalent to guessing the noise $\epsilon$ that was added. Ho et al. train a network $\epsilon_\theta(x_t, t)$ to do exactly that. Substituting $x_0 = (x_t - \sqrt{1 - \bar\alpha_t}\,\epsilon)/\sqrt{\bar\alpha_t}$ into $\tilde\mu_t$ and simplifying gives the mean the sampler will use:

$$
\mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\;\epsilon_\theta(x_t, t)\right).
$$

**Where the loss comes from.** A diffusion model is a latent variable model whose latents are the noisy versions $x_1, \dots, x_T$, so it has an ELBO just like a VAE, with the forward process playing the encoder (a fixed one, with nothing to learn). That ELBO splits into one KL term per step, each comparing the true reverse step $q(x_{t-1} \mid x_t, x_0)$ with the model's. Both are Gaussians with the same variance, and the KL between such Gaussians is a scaled squared distance between their means. Written in terms of noise, each term is a weighted $\lVert \epsilon - \epsilon_\theta \rVert^2$. Ho et al. found that dropping the weights works better in practice, leaving

$$
L_{\text{simple}} = \mathbb{E}_{x_0,\, t,\, \epsilon}\Big[\big\lVert \epsilon - \epsilon_\theta\big(\sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\,\epsilon,\; t\big) \big\rVert^2\Big].
$$

The training loop is short:

1. Take a real example $x_0$.
2. Pick a random step $t$ and random noise $\epsilon$.
3. Form $x_t$ with the closed form.
4. Ask the network for the noise, and take a gradient step on the squared error.

This is plain supervised regression with a target that we manufactured ourselves. There is no second network, no game, and no intractable integral, which is why diffusion training is stable.

**What the network is really learning.** A squared-error regression converges to the conditional mean, so the ideal network outputs $\mathbb{E}[\epsilon \mid x_t]$, the average noise over all the ways $x_t$ could have arisen. That quantity is tied to the **score**, the gradient of the log-density of the noised data:

$$
\epsilon^*(x_t, t) = -\sqrt{1 - \bar\alpha_t}\;\nabla_{x_t} \log p_t(x_t).
$$

The score points in the direction in which the data becomes more probable. So a denoiser is a compass that always points "towards the data" from wherever you are, at every noise level. This is the link to **score-based generative modeling** (Song and Ermon, 2019; Song et al., 2020), which arrives at the same models from that direction.

For the toy mixture, the noised density is itself a Gaussian mixture, so the ideal noise predictor can be written down exactly. Having it lets us test the sampler separately from any learning.

```python
def exact_eps(x, t):
    """The ideal noise prediction E[eps | x_t] for the two-Gaussian data, via the score."""
    ab = alpha_bar[t]
    means = np.sqrt(ab) * MEANS                  # each component is scaled ...
    var = ab * STD**2 + (1 - ab)                 # ... and widened by the noise
    log_w = np.log(WEIGHTS) - 0.5 * (x[:, None] - means) ** 2 / var
    resp = np.exp(log_w - log_w.max(axis=1, keepdims=True))
    resp /= resp.sum(axis=1, keepdims=True)      # which component did x_t come from?
    score = (resp * (means - x[:, None])).sum(axis=1) / var
    return -np.sqrt(1 - ab) * score


# No function of (x_t, t) predicts the noise better, in mean squared error, than exact_eps.
t_check = 60
eps = rng.standard_normal(len(x0))
xt = noise_to_level(x0, t_check, eps)
best = np.mean((exact_eps(xt, t_check) - eps) ** 2)
assert best < np.mean((0.9 * exact_eps(xt, t_check) - eps) ** 2)
assert best < np.mean((exact_eps(xt, t_check) + 0.1 - eps) ** 2)
assert 0 < best < 1          # better than guessing zero, but the noise is never fully recoverable
```

The last assertion is worth a second look. Even the perfect denoiser has a non-zero loss, because many different (clean value, noise) pairs produce the same $x_t$. A diffusion loss curve that flattens well above zero is normal.

### DDPM sampling

Generation runs the chain backwards. Start from noise and repeatedly apply the learned reverse step, adding a little fresh noise each time except the last:

$$
x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\;\epsilon_\theta(x_t, t)\right) + \sqrt{\beta_t}\; z, \qquad z \sim \mathcal{N}(0, I).
$$

```python
def ddpm_sample(eps_fn, n, rng):
    x = rng.standard_normal(n)                                    # x_T: pure noise
    for t in range(T - 1, -1, -1):
        eps_hat = eps_fn(x, t)
        mean = (x - betas[t] / np.sqrt(1 - alpha_bar[t]) * eps_hat) / np.sqrt(alphas[t])
        noise = rng.standard_normal(n) if t > 0 else 0.0          # no noise on the final step
        x = mean + np.sqrt(betas[t]) * noise
    return x


samples = ddpm_sample(exact_eps, 20_000, np.random.default_rng(1))
right = samples[samples > 0]
left = samples[samples < 0]
assert abs(len(right) / len(samples) - 0.7) < 0.02      # both modes, in the right proportion
assert abs(right.mean() - 2.0) < 0.03 and abs(left.mean() + 2.0) < 0.03
assert abs(right.std() - STD) < 0.03 and abs(left.std() - STD) < 0.03
```

Starting from featureless noise, the sampler recovers both modes, their 30/70 split and their width. Note what decided which mode each sample landed in: early steps, when the value is still mostly noise, make the coarse decision (left or right), and late steps refine the detail. Image models behave the same way, fixing layout first and texture last.

**Why add noise while denoising?** Each reverse step should produce a **sample** from $q(x_{t-1} \mid x_t)$, a distribution, not just its mean. Taking only the mean at every step would shrink the spread of the samples. There is, however, a principled deterministic alternative: **DDIM** (Song et al., 2020) derives a sampler with no added noise that reuses the same trained network and tolerates far fewer steps, and the score-based view shows that the whole process can be written as an ordinary differential equation. That idea leads directly to flow matching.

**The cost.** Every sampling step is a full forward pass of the network. A GAN needs one pass per sample. A diffusion model in its basic form needs tens to hundreds. Faster samplers, distillation into few-step models and working in a smaller space (below) all attack this cost.

Why sampling costs many network evaluations, and how better solvers cut the count, is in [Numerical methods](../math/numerical-methods#sampling-from-diffusion-and-flow-models-is-solving-an-ode).

### Learning the noise predictor

The exact predictor exists only because the toy data is a known mixture. In real problems a network must learn it from samples. Here is the training loop with a small network written in numpy: two hidden layers, manual [backpropagation](./backpropagation) and the Adam optimizer from [Optimizers, initialization, normalization and regularization](./training-techniques).

```python
class TinyMLP:
    """Maps (x, t) to one number. Two tanh hidden layers, trained with Adam."""

    def __init__(self, rng, hidden=64):
        self.params = [
            rng.standard_normal((4, hidden)) * 0.5, np.zeros(hidden),
            rng.standard_normal((hidden, hidden)) / np.sqrt(hidden), np.zeros(hidden),
            rng.standard_normal((hidden, 1)) / np.sqrt(hidden), np.zeros(1),
        ]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.steps = 0

    def forward(self, x, t):
        W1, b1, W2, b2, W3, b3 = self.params
        feats = np.stack([x, t, np.sin(np.pi * t), np.cos(np.pi * t)], axis=1)   # time features
        h1 = np.tanh(feats @ W1 + b1)
        h2 = np.tanh(h1 @ W2 + b2)
        self.cache = (feats, h1, h2)
        return (h2 @ W3 + b3)[:, 0]

    def train_step(self, x, t, target, lr=3e-3):
        pred = self.forward(x, t)
        feats, h1, h2 = self.cache
        _, _, W2, _, W3, _ = self.params
        d3 = (2 * (pred - target) / len(x))[:, None]        # gradient of the mean squared error
        d2 = (d3 @ W3.T) * (1 - h2**2)
        d1 = (d2 @ W2.T) * (1 - h1**2)
        grads = [feats.T @ d1, d1.sum(0), h1.T @ d2, d2.sum(0), h2.T @ d3, d3.sum(0)]
        self.steps += 1
        for i, g in enumerate(grads):                        # Adam update
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            m_hat = self.m[i] / (1 - 0.9**self.steps)
            v_hat = self.v[i] / (1 - 0.999**self.steps)
            self.params[i] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        return float(np.mean((pred - target) ** 2))


def train_noise_predictor(steps=2000, batch=256, seed=0):
    rng = np.random.default_rng(seed)
    net = TinyMLP(rng)
    losses = []
    for _ in range(steps):
        clean = sample_data(batch, rng)                      # 1. real data
        t = rng.integers(0, T, batch)                        # 2. a random noise level
        eps = rng.standard_normal(batch)
        noisy = noise_to_level(clean, t, eps)                # 3. corrupt it
        losses.append(net.train_step(noisy, (t + 1) / T, eps))   # 4. regress on the noise
    return net, losses


eps_net, eps_losses = train_noise_predictor()
assert np.mean(eps_losses[-100:]) < 0.8 * np.mean(eps_losses[:100])

learned = ddpm_sample(lambda x, t: eps_net.forward(x, np.full(len(x), (t + 1) / T)),
                      4000, np.random.default_rng(2))
assert 0.5 < np.mean(learned > 0) < 0.9                      # both modes, roughly 30/70
assert np.mean(np.abs(np.abs(learned) - 2.0) < 1.0) > 0.97   # nearly everything lands on a mode
```

A network that takes about two seconds to train produces samples concentrated on the two modes. It is less exact than the ideal predictor (the mode proportions wander by several percentage points between random seeds), which is a small-scale picture of where errors in real diffusion models come from: an imperfect denoiser, with its mistakes compounded over many steps.

### Conditioning and classifier-free guidance

A useful generator takes instructions: a class label, or a text prompt. The direct approach is to give the condition $c$ to the network as an extra input, $\epsilon_\theta(x_t, t, c)$, and train as before on (data, condition) pairs. That works, but samples often follow the condition only loosely.

**Classifier-free guidance** (Ho and Salimans, 2022) strengthens it without any extra model. During training, the condition is replaced by a "no condition" placeholder some fraction of the time, so one network learns both a conditional and an unconditional prediction. At sampling time both are computed and the difference is exaggerated:

$$
\tilde\epsilon = \epsilon_\theta(x_t, t, \varnothing) + w\,\big(\epsilon_\theta(x_t, t, c) - \epsilon_\theta(x_t, t, \varnothing)\big).
$$

With $w = 1$ this is ordinary conditional sampling. With $w > 1$ the sampler moves further in the direction that distinguishes "matches $c$" from "generic".

**Why it works.** In score terms, by Bayes' rule, $\nabla \log p(x \mid c) - \nabla \log p(x) = \nabla \log p(c \mid x)$. The difference between the two predictions is the direction that makes the condition more recognizable in the sample. Guidance therefore samples from something like $p(x)\,p(c \mid x)^w$: it favors samples where the condition is unmistakable. The price is diversity. Samples become more typical of the condition and less varied, and very large $w$ produces oversaturated, distorted outputs. Guidance also doubles the cost of each step, since the network is evaluated twice.

Guidance only does something where classes overlap, so this demonstration uses a second toy: two equally likely classes centred at $-1$ and $+1$ with standard deviation 0.8, wide enough that about 10% of each class lies on the other's side of zero. The conditional predictor is the ideal predictor for one Gaussian, and the unconditional one is the ideal predictor for the mixture.

```python
CLASS_MEANS = np.array([-1.0, 1.0])
CLASS_STD = 0.8


def eps_given_class(x, t, k):
    ab = alpha_bar[t]
    var = ab * CLASS_STD**2 + (1 - ab)
    return np.sqrt(1 - ab) * (x - np.sqrt(ab) * CLASS_MEANS[k]) / var


def eps_no_class(x, t):
    ab = alpha_bar[t]
    means = np.sqrt(ab) * CLASS_MEANS
    var = ab * CLASS_STD**2 + (1 - ab)
    log_w = -0.5 * (x[:, None] - means) ** 2 / var           # equal class weights
    resp = np.exp(log_w - log_w.max(axis=1, keepdims=True))
    resp /= resp.sum(axis=1, keepdims=True)
    return -np.sqrt(1 - ab) * (resp * (means - x[:, None])).sum(axis=1) / var


def guided_eps(k, w):
    return lambda x, t: eps_no_class(x, t) + w * (eps_given_class(x, t, k) - eps_no_class(x, t))


plain = ddpm_sample(guided_eps(0, 1.0), 10_000, np.random.default_rng(3))
strong = ddpm_sample(guided_eps(0, 4.0), 10_000, np.random.default_rng(3))

assert abs(plain.mean() + 1.0) < 0.05 and abs(plain.std() - CLASS_STD) < 0.05   # w = 1: the true class
assert 0.07 < np.mean(plain > 0) < 0.14          # which honestly overlaps the other class
assert np.mean(strong > 0) < 0.01                # w = 4: no ambiguous samples left
assert strong.mean() < plain.mean() - 0.4        # pushed away from the other class
assert strong.std() < 0.85 * plain.std()         # and less varied than the real class
```

With $w = 1$ the samples are the real class, including its ambiguous members. With $w = 4$ every sample is unmistakably class 0, but the samples are shifted and narrower than the real class: more "class-like" than the data. That is the fidelity-for-diversity trade in miniature.

### Latent diffusion

Running hundreds of network evaluations over every pixel of a high-resolution image is expensive, and much of that effort goes into imperceptible detail. **Latent diffusion** (Rombach et al., 2022) splits the job in two:

1. Train an autoencoder (a VAE-style encoder and decoder) that compresses an image into a much smaller grid of latent values and reconstructs it well.
2. Train the diffusion model **in that latent space**. To generate, denoise a latent, then decode it once to pixels.

The autoencoder handles fine texture. The diffusion model handles composition and meaning, on a tensor many times smaller. Text conditioning enters the denoising network through cross-attention to the output of a text encoder (attention is covered in [CNNs, RNNs and attention](./architectures)). This is the design behind Stable Diffusion, and it is why the VAE remains part of modern image generators even though it is no longer the generator itself.

The denoising network was originally a convolutional U-Net. More recent systems use transformers operating on patches of the latent, the same architecture as in [Transformers in detail](../llms/transformers).

Models that read images instead of generating them are in [Vision-language models](../computer-vision/vision-language-models).

## Flow matching

Diffusion reaches data along a noisy, curved route defined by a schedule of $\beta$ values. **Flow matching** (Lipman et al., 2022; Liu et al., 2022, under the name rectified flow) asks for the same thing more directly: learn a **velocity field** that carries noise to data along a path of your choosing.

### The setup

Think of every sample as a particle that moves during a time interval from $t = 0$ to $t = 1$. At $t = 0$ the particles are distributed as noise. A velocity field $v_\theta(x, t)$ tells a particle at position $x$ at time $t$ which way to move and how fast:

$$
\frac{dx}{dt} = v_\theta(x, t).
$$

If the field is right, then by $t = 1$ the particles are distributed as data. Generating a sample means drawing noise and solving this ordinary differential equation (ODE) numerically, for example with Euler steps $x \leftarrow x + v_\theta(x, t)\,\Delta t$. There is no noise injected along the way.

### The training objective

We do not know the correct field. But we can construct simple paths. Draw a noise sample $x_0$ and, independently, a data sample $x_1$, and connect them with a straight line:

$$
x_t = (1 - t)\,x_0 + t\,x_1, \qquad \text{with velocity} \quad \frac{dx_t}{dt} = x_1 - x_0 .
$$

Train the network to predict that velocity from the point on the line:

$$
L_{\text{FM}} = \mathbb{E}_{x_0,\, x_1,\, t}\Big[\big\lVert v_\theta(x_t, t) - (x_1 - x_0) \big\rVert^2\Big].
$$

The training loop is as simple as diffusion's: sample noise, sample data, pick a time, interpolate, regress.

### Why regressing on straight lines gives a valid field

There is an obvious objection. Lines between random pairs **cross**. At a crossing point two different lines demand two different velocities, and a field can only have one value per point. How can this be consistent?

The answer is the same fact used for the denoiser: squared-error regression returns the **conditional mean**. At a point $x$ at time $t$, the trained network outputs

$$
v^*(x, t) = \mathbb{E}\big[x_1 - x_0 \mid x_t = x\big],
$$

the average velocity of all the lines passing through that point. The key result of the flow matching paper is that this averaged field is exactly the right one: particles that follow it have, at every time $t$, the same distribution as the points $x_t$ on the random lines. The intuition is conservation of mass. The density of particles at a point changes according to the net flow of mass through it, and the net flow depends only on the average velocity there, not on which individual lines contributed.

So individual particles following the learned field do **not** travel along the training lines. Their paths bend to avoid crossing (paths of an ODE can never cross). But the crowd as a whole ends up with the data distribution.

<figure>
<svg viewBox="0 0 410 230" width="410" role="img" aria-label="Paths of particles under a learned flow matching velocity field, moving from Gaussian noise at time 0 to two clusters at time 1">
 <g fill="none" stroke="currentColor" stroke-width="1.5">
  <path d="M60 12 L60 208 M360 12 L360 208"/>
 </g>
 <g fill="none" stroke="currentColor" stroke-width="1" stroke-opacity="0.75">
  <path d="M60 163.2 L75 160.0 L90 157.2 L105 154.9 L120 153.4 L135 152.8 L150 152.9 L165 153.5 L180 154.4 L195 155.3 L210 156.3 L225 157.3 L240 158.4 L255 159.5 L270 160.8 L285 162.3 L300 164.0 L315 165.9 L330 168.1 L345 170.3 L360 172.7"/>
  <path d="M60 161.6 L75 158.3 L90 155.5 L105 153.3 L120 151.9 L135 151.3 L150 151.4 L165 152.1 L180 153.1 L195 154.1 L210 155.2 L225 156.3 L240 157.4 L255 158.6 L270 160.0 L285 161.5 L300 163.3 L315 165.2 L330 167.4 L345 169.7 L360 172.0"/>
  <path d="M60 147.6 L75 144.8 L90 142.6 L105 140.8 L120 139.6 L135 139.1 L150 139.2 L165 140.2 L180 141.7 L195 143.6 L210 145.5 L225 147.4 L240 149.2 L255 151.1 L270 152.9 L285 154.9 L300 157.1 L315 159.4 L330 161.7 L345 164.2 L360 166.6"/>
  <path d="M60 146.1 L75 143.4 L90 141.2 L105 139.5 L120 138.3 L135 137.7 L150 137.8 L165 138.7 L180 140.3 L195 142.2 L210 144.3 L225 146.3 L240 148.2 L255 150.1 L270 152.1 L285 154.1 L300 156.3 L315 158.6 L330 161.0 L345 163.5 L360 166.0"/>
  <path d="M60 145.5 L75 142.8 L90 140.6 L105 138.9 L120 137.8 L135 137.2 L150 137.3 L165 138.2 L180 139.7 L195 141.7 L210 143.8 L225 145.8 L240 147.8 L255 149.7 L270 151.7 L285 153.8 L300 156.0 L315 158.3 L330 160.8 L345 163.2 L360 165.7"/>
  <path d="M60 137.8 L75 135.5 L90 133.6 L105 132.0 L120 130.8 L135 130.0 L150 129.7 L165 130.1 L180 131.5 L195 133.6 L210 136.2 L225 138.8 L240 141.4 L255 143.9 L270 146.4 L285 148.9 L300 151.4 L315 153.9 L330 156.5 L345 159.1 L360 161.6"/>
  <path d="M60 136.1 L75 133.9 L90 132.0 L105 130.5 L120 129.2 L135 128.4 L150 128.0 L165 128.3 L180 129.4 L195 131.5 L210 134.2 L225 137.0 L240 139.7 L255 142.4 L270 145.0 L285 147.6 L300 150.2 L315 152.8 L330 155.4 L345 158.0 L360 160.6"/>
  <path d="M60 134.9 L75 132.8 L90 131.0 L105 129.5 L120 128.3 L135 127.4 L150 126.9 L165 127.1 L180 128.1 L195 130.2 L210 132.8 L225 135.8 L240 138.6 L255 141.4 L270 144.1 L285 146.8 L300 149.4 L315 152.0 L330 154.7 L345 157.3 L360 159.9"/>
  <path d="M60 127.4 L75 125.7 L90 124.3 L105 123.0 L120 121.8 L135 120.8 L150 120.0 L165 119.6 L180 119.5 L195 120.2 L210 122.1 L225 125.1 L240 128.8 L255 132.5 L270 136.1 L285 139.4 L300 142.6 L315 145.6 L330 148.4 L345 151.2 L360 153.9"/>
  <path d="M60 123.8 L75 122.3 L90 120.9 L105 119.6 L120 118.4 L135 117.4 L150 116.4 L165 115.6 L180 114.8 L195 113.8 L210 112.5 L225 110.5 L240 107.2 L255 103.0 L270 98.3 L285 93.5 L300 89.0 L315 84.9 L330 81.4 L345 78.3 L360 75.4"/>
  <path d="M60 122.8 L75 121.4 L90 120.0 L105 118.7 L120 117.5 L135 116.4 L150 115.4 L165 114.5 L180 113.4 L195 112.0 L210 109.7 L225 106.0 L240 101.4 L255 96.6 L270 91.8 L285 87.3 L300 83.0 L315 79.3 L330 76.0 L345 73.0 L360 70.1"/>
  <path d="M60 122.7 L75 121.3 L90 119.9 L105 118.6 L120 117.4 L135 116.3 L150 115.3 L165 114.4 L180 113.3 L195 111.8 L210 109.5 L225 105.7 L240 101.1 L255 96.2 L270 91.5 L285 86.9 L300 82.7 L315 79.0 L330 75.8 L345 72.8 L360 69.9"/>
  <path d="M60 117.7 L75 116.3 L90 114.8 L105 113.5 L120 112.2 L135 111.1 L150 109.8 L165 108.3 L180 106.1 L195 103.0 L210 99.1 L225 94.9 L240 90.6 L255 86.5 L270 82.4 L285 78.6 L300 75.0 L315 71.7 L330 68.6 L345 65.6 L360 62.7"/>
  <path d="M60 116.6 L75 115.2 L90 113.8 L105 112.4 L120 111.2 L135 110.0 L150 108.7 L165 107.0 L180 104.7 L195 101.5 L210 97.6 L225 93.5 L240 89.4 L255 85.3 L270 81.4 L285 77.7 L300 74.2 L315 70.9 L330 67.8 L345 64.8 L360 61.8"/>
  <path d="M60 115.2 L75 113.8 L90 112.5 L105 111.2 L120 109.9 L135 108.7 L150 107.3 L165 105.6 L180 103.1 L195 99.8 L210 96.0 L225 92.0 L240 88.0 L255 84.1 L270 80.3 L285 76.6 L300 73.2 L315 70.0 L330 66.9 L345 63.9 L360 60.9"/>
  <path d="M60 110.8 L75 109.6 L90 108.5 L105 107.4 L120 106.3 L135 105.0 L150 103.4 L165 101.3 L180 98.6 L195 95.3 L210 91.7 L225 88.1 L240 84.5 L255 80.9 L270 77.4 L285 74.0 L300 70.8 L315 67.6 L330 64.6 L345 61.6 L360 58.6"/>
  <path d="M60 110.0 L75 108.8 L90 107.8 L105 106.7 L120 105.6 L135 104.3 L150 102.7 L165 100.6 L180 97.8 L195 94.5 L210 91.0 L225 87.5 L240 83.9 L255 80.4 L270 76.9 L285 73.6 L300 70.4 L315 67.3 L330 64.2 L345 61.2 L360 58.2"/>
  <path d="M60 108.3 L75 107.3 L90 106.4 L105 105.4 L120 104.3 L135 102.9 L150 101.3 L165 99.2 L180 96.4 L195 93.1 L210 89.7 L225 86.3 L240 82.8 L255 79.4 L270 76.0 L285 72.8 L300 69.6 L315 66.5 L330 63.5 L345 60.5 L360 57.5"/>
  <path d="M60 107.0 L75 106.2 L90 105.3 L105 104.4 L120 103.2 L135 101.9 L150 100.2 L165 98.1 L180 95.3 L195 92.1 L210 88.7 L225 85.3 L240 82.0 L255 78.6 L270 75.3 L285 72.1 L300 69.0 L315 66.0 L330 63.0 L345 60.0 L360 56.9"/>
  <path d="M60 105.6 L75 104.9 L90 104.1 L105 103.1 L120 102.0 L135 100.7 L150 99.0 L165 96.8 L180 94.0 L195 90.9 L210 87.6 L225 84.3 L240 81.0 L255 77.8 L270 74.6 L285 71.5 L300 68.4 L315 65.4 L330 62.3 L345 59.3 L360 56.3"/>
  <path d="M60 102.4 L75 101.8 L90 101.1 L105 100.3 L120 99.2 L135 98.0 L150 96.3 L165 94.0 L180 91.3 L195 88.3 L210 85.3 L225 82.2 L240 79.0 L255 76.0 L270 72.9 L285 70.0 L300 67.0 L315 64.0 L330 61.0 L345 58.0 L360 55.0"/>
  <path d="M60 101.6 L75 101.1 L90 100.4 L105 99.6 L120 98.6 L135 97.3 L150 95.7 L165 93.4 L180 90.7 L195 87.8 L210 84.7 L225 81.7 L240 78.6 L255 75.6 L270 72.6 L285 69.6 L300 66.7 L315 63.7 L330 60.7 L345 57.7 L360 54.7"/>
  <path d="M60 100.0 L75 99.5 L90 98.9 L105 98.1 L120 97.2 L135 96.0 L150 94.3 L165 92.0 L180 89.4 L195 86.6 L210 83.6 L225 80.6 L240 77.7 L255 74.7 L270 71.8 L285 68.9 L300 66.0 L315 63.1 L330 60.1 L345 57.1 L360 54.1"/>
  <path d="M60 96.3 L75 96.0 L90 95.6 L105 95.0 L120 94.1 L135 92.9 L150 91.3 L165 89.1 L180 86.6 L195 83.9 L210 81.2 L225 78.4 L240 75.6 L255 72.8 L270 70.1 L285 67.4 L300 64.6 L315 61.7 L330 58.7 L345 55.7 L360 52.7"/>
  <path d="M60 90.5 L75 90.6 L90 90.4 L105 90.0 L120 89.2 L135 88.0 L150 86.4 L165 84.4 L180 82.2 L195 79.8 L210 77.4 L225 74.9 L240 72.4 L255 69.9 L270 67.5 L285 65.0 L300 62.3 L315 59.5 L330 56.6 L345 53.6 L360 50.6"/>
  <path d="M60 72.5 L75 73.3 L90 73.6 L105 73.6 L120 73.2 L135 72.4 L150 71.3 L165 70.2 L180 68.9 L195 67.5 L210 66.1 L225 64.6 L240 63.0 L255 61.4 L270 59.7 L285 57.7 L300 55.5 L315 53.0 L330 50.2 L345 47.3 L360 44.2"/>
 </g>
 <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
  <text x="60" y="224">t = 0: noise</text>
  <text x="360" y="224">t = 1: data</text>
  <text x="386" y="58">+2</text>
  <text x="386" y="170">-2</text>
  <text x="38" y="114">0</text>
 </g>
</svg>
<figcaption>Paths of 26 particles under the velocity field trained in the code below. They start as Gaussian noise, never cross, and split into the two data modes. The paths bend, unlike the straight lines used as training targets.</figcaption>
</figure>

```python
def train_velocity_field(steps=2000, batch=256, seed=0):
    rng = np.random.default_rng(seed)
    net = TinyMLP(rng)
    losses = []
    for _ in range(steps):
        x1 = sample_data(batch, rng)             # data
        x0 = rng.standard_normal(batch)          # noise
        t = rng.random(batch)
        xt = (1 - t) * x0 + t * x1               # a point on the straight line
        losses.append(net.train_step(xt, t, x1 - x0))    # regress on the line's velocity
    return net, losses


def flow_sample(net, n, rng, n_steps=50):
    x = rng.standard_normal(n)
    for k in range(n_steps):                     # Euler steps from t = 0 to t = 1
        x = x + net.forward(x, np.full(n, k / n_steps)) / n_steps
    return x


velocity_net, fm_losses = train_velocity_field()
assert np.mean(fm_losses[-100:]) < np.mean(fm_losses[:100])

flowed = flow_sample(velocity_net, 4000, np.random.default_rng(4))
assert 0.6 < np.mean(flowed > 0) < 0.8                       # about 70% on the right
assert np.mean(np.abs(np.abs(flowed) - 2.0) < 1.0) > 0.97    # concentrated on the two modes

# Ten Euler steps already give a usable result.
coarse = flow_sample(velocity_net, 4000, np.random.default_rng(4), n_steps=10)
assert np.mean(np.abs(np.abs(coarse) - 2.0) < 1.0) > 0.9
```

As with the denoiser, the loss never approaches zero: from a point in the middle, the network cannot know which data point a particular line was heading to. The loss measures that irreducible spread, not sample quality.

### How it relates to diffusion

Flow matching and diffusion are close relatives, not rivals.

- A diffusion model's deterministic sampler is also an ODE that carries noise to data. Diffusion with Gaussian noise is one particular choice of path between noise and data. Flow matching makes the path an explicit design decision, and the straight line is the simplest choice.
- For Gaussian paths the different prediction targets are interchangeable. Given $x_t$ and $t$, knowing any one of the noise, the clean data or the velocity determines the other two by simple algebra, since $x_t$ is a known linear combination of noise and data. The choice changes how errors are weighted across noise levels, which matters in practice, but not what is being learned.
- Straighter paths are easier to integrate with few steps, which is the practical appeal. Liu et al. go further and "rectify" a trained flow by retraining on its own noise-to-sample pairs, which straightens the paths further.

Flow matching is now a common training recipe for large image and video generators. Stable Diffusion 3, for example, is trained with a rectified flow objective (Esser et al., 2024).

The continuous-time view, where noising is a stochastic differential equation, is in [Stochastic processes and queues](../math/stochastic-processes#diffusion-models-as-sdes).

## How the families compare

| | Training | Sampling cost | Characteristic weakness |
|---|---|---|---|
| VAE | One loss (ELBO), stable | One pass | Blurry samples, posterior collapse |
| GAN | Two-player game, fragile | One pass | Mode collapse, no likelihood |
| Diffusion | Regression on noise, stable | Many passes | Slow sampling |
| Flow matching | Regression on velocity, stable | Several to many passes | Still iterative |

A common way to summarize the trade-offs is a three-way tension between **sample quality**, **coverage of the data distribution** and **sampling speed**. GANs are fast and sharp but drop modes. VAEs are fast and cover the data but blur. Diffusion and flow models are sharp and cover the data but are slow. Much current research is about getting the third property without losing the other two, for example by distilling a many-step model into a few-step one.

Two other families deserve a sentence for completeness. **Autoregressive models** factor the joint distribution into a chain of conditionals and generate one element at a time. They give exact likelihoods and dominate text. **Normalizing flows** build the noise-to-data map out of invertible layers so that the exact likelihood can be computed by the change-of-variables formula, at the cost of restricting the architecture. Flow matching can be seen as a way of training a continuous-time normalizing flow without ever computing that likelihood.

The families also combine. Latent diffusion is a VAE plus a diffusion model, and its autoencoder is commonly trained with an adversarial loss term to keep reconstructions sharp.

## Common traps

- **Thinking the ELBO is the likelihood.** It is a lower bound. Two models with the same ELBO can have different true likelihoods, because the gap depends on how good the encoder is.
- **Forgetting the minus sign.** The ELBO is maximized. The loss that code minimizes is its negative: reconstruction error **plus** the KL term.
- **Sampling `z` without reparameterizing.** If the sample is drawn in a way the framework cannot differentiate through, the encoder receives no gradient from the reconstruction term.
- **Reading GAN losses as progress.** The two losses measure the players against each other. Neither tracks sample quality. Look at samples and at separate evaluation metrics.
- **Assuming a GAN that makes good samples has learned the distribution.** Mode collapse produces excellent samples of a small part of it.
- **Expecting the diffusion or flow matching loss to go to zero.** The target cannot be predicted exactly from a noisy input. The loss plateaus at a positive floor even for a perfect model.
- **Confusing the forward and reverse processes.** The forward process is fixed and has no parameters. Only the reverse process is learned.
- **Mixing up $\beta_t$, $\alpha_t$ and $\bar\alpha_t$.** The one-line jump uses the cumulative product $\bar\alpha_t$. The sampler's update uses all three. Off-by-one indexing in $t$ is the usual bug.
- **Adding noise on the final sampling step,** which leaves visible noise in the output.
- **Assuming more guidance is always better.** It trades diversity for fidelity, and large values distort.
- **Believing flow matching particles follow the straight training lines.** The learned field is the average over crossing lines. Individual paths curve.
- **Treating diffusion and flow matching as unrelated.** With Gaussian paths they differ in path, parameterization and loss weighting, not in kind.

## Explain it simply

A generative model is a machine that makes new things that look like the examples it studied: new faces after seeing many faces. A computer finds it easy to produce random static and hard to produce faces, so all of these machines learn some way of turning static into a face. They differ in how they are taught.

A **VAE** learns a compact "recipe card" for every picture, and is forced to keep all its recipe cards in one tidy, well-filled drawer. Because the drawer has no empty corners, you can pull out a card at random and it will still be a sensible recipe. The pictures come out a bit soft, because when unsure it paints an average.

A **GAN** is a forger and a detective. The forger makes fakes, the detective tries to spot them, and each gets better because of the other. The fakes become very sharp. But the forger only cares about not getting caught, so it may learn to paint three perfect portraits and nothing else.

A **diffusion model** learns by watching pictures being slowly buried in snow. Take a photo, add a little static, then a little more, until nothing is left. Removing all that static in one go is impossible, but removing a tiny bit is easy: you can mostly see what is underneath. So the model practises one skill, "make this slightly less noisy", and then creates a picture by starting from pure static and cleaning it a little at a time, a few hundred times over. It is like a sculptor who starts with a rough block and keeps removing what does not belong. It is slow, but the lesson is simple and dependable.

**Flow matching** teaches the same journey as directions on a map. Pick a random spot in "static land" and a real picture, draw a straight line between them, and teach the model which way to walk at each point along the line. Where many lines cross, it learns the average direction. Follow those directions from any random starting spot and you arrive at a realistic picture, in fewer and straighter steps.

## Practice questions

1. Why does feeding random codes to the decoder of a plain autoencoder not produce good samples, and what does the VAE change?
2. Derive the ELBO starting from $\mathrm{KL}(q_\phi(z \mid x) \Vert p_\theta(z \mid x)) \ge 0$. When is the bound tight?
3. What do the two terms of the ELBO do, and what happens if you delete the KL term?
4. What problem does the reparameterization trick solve?
5. For a fixed generator, what is the optimal discriminator, and what does the generator minimize against it?
6. What is mode collapse, and why does the GAN objective permit it?
7. Write the closed form for $x_t$ in terms of $x_0$ and explain why it matters for training.
8. Why is the diffusion training loss a regression on noise, and why can it not reach zero?
9. What does classifier-free guidance compute, and what does increasing the guidance weight trade away?
10. In flow matching, training lines between random noise and data pairs cross each other. Why is the learned velocity field still valid?

::: details Answers
1. The autoencoder's loss says nothing about how codes are arranged, so they occupy irregular regions with gaps, and a random code usually falls where the decoder was never trained. The VAE makes the encoder output a distribution per input and adds a KL penalty pulling those distributions towards a fixed prior, so the codes fill the region the prior covers and prior samples decode sensibly.
2. Expand the KL as $\mathbb{E}_q[\log q(z \mid x) - \log p(z \mid x)]$, replace $p(z \mid x)$ with $p(x, z)/p(x)$, and pull $\log p(x)$ out of the expectation: $\mathrm{KL} = \log p(x) - \mathbb{E}_q[\log p(x,z) - \log q(z \mid x)]$. Since the KL is non-negative, $\log p(x) \ge \mathbb{E}_q[\log p(x, z) - \log q(z \mid x)]$, the ELBO. It is tight when $q_\phi(z \mid x)$ equals the true posterior.
3. The reconstruction term makes the decoder reproduce $x$ from latents the encoder proposes. The KL term keeps each encoder distribution near the prior. Without the KL term the encoder can shrink its variances to zero and place codes anywhere, which is an ordinary autoencoder with a latent space you cannot sample from.
4. The loss involves an expectation over samples from the encoder's distribution, and sampling is not differentiable with respect to the distribution's parameters. Writing $z = \mu + \sigma\epsilon$ with outside noise $\epsilon$ makes $z$ a differentiable function of $\mu$ and $\sigma$, so gradients reach the encoder.
5. $D^*(x) = p_{\text{data}}(x) / (p_{\text{data}}(x) + p_g(x))$. With it, the value function equals $-\log 4 + 2\,\mathrm{JSD}(p_{\text{data}} \Vert p_g)$, so the generator minimizes the Jensen-Shannon divergence, which is zero only when $p_g = p_{\text{data}}$.
6. The generator produces only a small part of the data distribution, such as a few outputs. The generator is rewarded for samples the current discriminator accepts, and a few convincing samples achieve that. With alternating updates and an imperfect discriminator, nothing forces coverage of every mode.
7. $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1 - \bar\alpha_t}\,\epsilon$ with $\bar\alpha_t = \prod_{s \le t}(1 - \beta_s)$. It lets training jump to any noise level in one step, so each training example needs one random $t$ and one network evaluation instead of a simulated chain.
8. The ELBO of the diffusion model reduces to per-step KL divergences between Gaussians with equal variance, which are squared distances between means, and those means can be written in terms of the added noise. The loss cannot reach zero because many (clean value, noise) pairs give the same $x_t$. The best possible prediction is the conditional mean of the noise, which leaves a residual error.
9. It extrapolates from the unconditional noise prediction past the conditional one: $\epsilon_\varnothing + w(\epsilon_c - \epsilon_\varnothing)$. The difference corresponds to the gradient of $\log p(c \mid x)$, so larger $w$ pushes samples to match the condition more strongly. It trades away diversity, and at high values realism.
10. Squared-error regression learns the average velocity of all lines through each point, $\mathbb{E}[x_1 - x_0 \mid x_t]$. How the density of particles changes depends only on that average flow, so particles following the averaged field have the same distribution over time as the points on the lines, ending at the data distribution. Individual particle paths differ from the lines and do not cross.
:::

## Further reading

Papers (all free on arXiv):

- Kingma and Welling, [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114) (2013): the VAE.
- Goodfellow et al., [Generative Adversarial Networks](https://arxiv.org/abs/1406.2661) (2014): the minimax objective, the optimal discriminator and the non-saturating loss.
- Arjovsky, Chintala and Bottou, [Wasserstein GAN](https://arxiv.org/abs/1701.07875) (2017).
- Sohl-Dickstein et al., [Deep Unsupervised Learning using Nonequilibrium Thermodynamics](https://arxiv.org/abs/1503.03585) (2015): the original diffusion formulation.
- Ho, Jain and Abbeel, [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) (2020): the noise-prediction loss and the sampler used in this chapter.
- Song, Meng and Ermon, [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502) (2020).
- Song et al., [Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/abs/2011.13456) (2020): the score view and the ODE formulation.
- Ho and Salimans, [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598) (2022).
- Rombach et al., [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752) (2022).
- Lipman et al., [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) (2022).
- Liu, Gong and Liu, [Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow](https://arxiv.org/abs/2209.03003) (2022).
- Esser et al., [Scaling Rectified Flow Transformers for High-Resolution Image Synthesis](https://arxiv.org/abs/2403.03206) (2024).

Tutorials:

- Lilian Weng, [From Autoencoder to Beta-VAE](https://lilianweng.github.io/posts/2018-08-12-vae/), [From GAN to WGAN](https://lilianweng.github.io/posts/2017-08-20-gan/) and [What are Diffusion Models?](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/): thorough derivations that helped shape the coverage here.
- Calvin Luo, [Understanding Diffusion Models: A Unified Perspective](https://arxiv.org/abs/2208.11970) (2022): a step-by-step derivation from the ELBO to the denoising loss.
