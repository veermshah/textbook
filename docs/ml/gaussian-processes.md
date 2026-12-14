---
title: "Gaussian processes and Bayesian optimization"
description: "Gaussian processes from the ground up: kernels, the posterior, marginal likelihood and cost, then Bayesian optimization with expected improvement."
seoTitle: "Gaussian processes and Bayesian optimization, explained"
---

# Gaussian processes and Bayesian optimization

A **Gaussian process** (GP) is a probability distribution over functions: instead of fitting one curve to the data, it keeps every curve that is consistent with the data and tells you how much they disagree at each input. **Bayesian optimization** uses that disagreement to decide where to evaluate an expensive function next, so that its best input is found in as few evaluations as possible.

## Where this fits

Most models in the [machine learning](./supervised-learning) chapters return a prediction and nothing else. A GP returns a prediction and an honest error bar, wide where there is no data and narrow where there is. That is what you need whenever the next action depends on what you do not know: choosing the next experiment, the next hyperparameter trial, the next place to drill.

The chapter needs three earlier ideas and derives everything else from them:

- The [multivariate normal](../math/distributions#the-multivariate-normal), especially its rule for conditioning one block of variables on another. GP regression is that rule applied once.
- [Bayesian linear regression](../math/bayesian-inference#regularization-is-a-prior), where a Gaussian prior on the weights gives a Gaussian posterior. A GP is what that model becomes when you stop thinking about weights.
- [Kernels](./svm-and-knn#kernels), introduced for SVMs as dot products in a feature space. Here the same functions reappear with a second meaning: covariance.

The numerical work is a Cholesky factorization of a positive definite matrix, covered in [Linear algebra for ML](../math/linear-algebra). The last third of the chapter turns the model into a decision procedure, expanding the short description of Bayesian optimization in [Bayesian inference](../math/bayesian-inference#where-this-shows-up-in-ml).

## From weights to functions

### The weight-space view

Start with a model you already know. Bayesian linear regression predicts with a weighted sum of features,

$$
f(x) = \phi(x)^\top w, \qquad w \sim \mathcal{N}(0, \Sigma_p),
$$

where $\phi(x)$ is a feature vector, for example $\phi(x) = (1, x)$ for a straight line. The prior on $w$ says which weights are plausible before seeing data. Observations are the function value plus noise, $y = f(x) + \varepsilon$ with $\varepsilon \sim \mathcal{N}(0, \sigma_n^2)$.

This is the **weight-space view**: uncertainty lives in $w$, and a prediction is uncertain only because the weights are.

### The function-space view

Now ask a different question. Forget the weights and look straight at the function values. Pick two inputs $x$ and $x'$. Before any data, what do we believe about the pair $f(x), f(x')$?

Both are linear in the same random $w$, so each has mean zero, and their covariance is

$$
\operatorname{Cov}\big(f(x), f(x')\big) = E\big[\phi(x)^\top w\, w^\top \phi(x')\big] = \phi(x)^\top \Sigma_p\, \phi(x').
$$

More generally, stack the features of any $n$ inputs into a matrix $\Phi$. The vector of function values is $\Phi w$, a linear map of a Gaussian vector, and [linear maps of Gaussians are Gaussian](../math/distributions#the-multivariate-normal). So the function values at any finite set of inputs are jointly normal with mean $0$ and covariance $\Phi \Sigma_p \Phi^\top$.

The weights have dropped out. Everything the prior says about the function is contained in one function of two inputs,

$$
k(x, x') = \phi(x)^\top \Sigma_p\, \phi(x'),
$$

and that is a kernel in exactly the sense of the [kernel trick](./svm-and-knn#kernels): a dot product of features. This is the **function-space view**, and it is worth checking with numbers before trusting it.

```python
import math
import numpy as np


def line_features(x):
    """phi(x) = (1, x): the features of a straight line."""
    x = np.asarray(x, dtype=float)
    return np.stack([np.ones_like(x), x], axis=1)


def linear_kernel(a, b):
    """k(x, x') = phi(x) . phi(x') = 1 + x x', the kernel for w ~ N(0, I)."""
    return line_features(a) @ line_features(b).T


# Draw many random lines (weight space) and measure how their values co-vary
# at three inputs (function space). The covariance is the kernel matrix.
rng = np.random.default_rng(0)
xs_line = np.array([-1.0, 0.0, 2.0])
weights = rng.standard_normal((200_000, 2))
values = weights @ line_features(xs_line).T          # one row per random line
empirical_cov = values.T @ values / len(values)

assert np.allclose(linear_kernel(xs_line, xs_line), [[2, 1, -1], [1, 1, 1], [-1, 1, 5]])
assert np.allclose(empirical_cov, linear_kernel(xs_line, xs_line), atol=0.05)
```

Read the kernel matrix. The variance at $x = 2$ is 5 and at $x = 0$ is 1: random lines through a random intercept fan out as you move from the origin. The covariance between $x = -1$ and $x = 2$ is negative: a line that is high on the left tends to be low on the right. The kernel encodes the shape of the model.

### The definition

The function-space view suggests skipping the features entirely and choosing the kernel directly.

> A **Gaussian process** is a collection of random variables $f(x)$, one for every input $x$, such that the values at any finite set of inputs have a joint normal distribution.

A GP is fixed by two functions: a **mean function** $m(x) = E[f(x)]$ and a **covariance function** or **kernel** $k(x, x') = \operatorname{Cov}(f(x), f(x'))$. We write

$$
f \sim \mathcal{GP}(m, k).
$$

For inputs $x_1, \ldots, x_n$ this means the vector $(f(x_1), \ldots, f(x_n))$ is $\mathcal{N}(\mu, K)$ with $\mu_i = m(x_i)$ and $K_{ij} = k(x_i, x_j)$. The mean is usually taken to be zero after centering the targets, and all the modeling goes into $k$.

The definition avoids a hard problem. A function on the real line has infinitely many values, and you cannot write down a density over all of them. You never need to. Any question you can ask in practice involves finitely many inputs (the training points and the test points), and for those the answer is an ordinary multivariate normal. Because the [marginal of a normal](../math/distributions#the-multivariate-normal) is found by deleting rows and columns, it does not matter which other inputs exist: the answers for different finite sets are always consistent with each other.

Why bother, if Bayesian linear regression is already a GP? Choosing $k$ directly reaches models that have no finite feature vector. The RBF kernel of the next section corresponds to infinitely many basis functions, so its weight-space form cannot be written down, yet its function-space form is one line of code.

## Kernels as covariance

### What a kernel says

For an SVM, $k(x, x')$ measures similarity between two inputs. For a GP it has a sharper meaning: it is how strongly the function values at $x$ and $x'$ move together. If $k(x, x')$ is close to $k(x, x)$, then knowing $f(x)$ nearly determines $f(x')$. If $k(x, x')$ is near zero, learning $f(x)$ tells you nothing about $f(x')$.

Choosing a kernel is therefore a statement about the function before seeing data: how smooth it is, how quickly it varies, whether it repeats. These are the standard choices, written in terms of the distance $r = \lVert x - x' \rVert$:

| Kernel | $k(x, x')$ | Sample functions |
|---|---|---|
| RBF (squared exponential) | $\sigma_f^2 \exp\left(-\dfrac{r^2}{2\ell^2}\right)$ | Infinitely smooth |
| Matern 1/2 (exponential) | $\sigma_f^2 \exp\left(-\dfrac{r}{\ell}\right)$ | Continuous but jagged, like a random walk |
| Matern 3/2 | $\sigma_f^2 \left(1 + \dfrac{\sqrt{3}\, r}{\ell}\right) \exp\left(-\dfrac{\sqrt{3}\, r}{\ell}\right)$ | Differentiable once |
| Matern 5/2 | $\sigma_f^2 \left(1 + \dfrac{\sqrt{5}\, r}{\ell} + \dfrac{5 r^2}{3 \ell^2}\right) \exp\left(-\dfrac{\sqrt{5}\, r}{\ell}\right)$ | Differentiable twice |
| Periodic | $\sigma_f^2 \exp\left(-\dfrac{2 \sin^2(\pi r / p)}{\ell^2}\right)$ | Repeat exactly with period $p$ |
| Linear | $\sigma_b^2 + \sigma_v^2\, x^\top x'$ | Straight lines (Bayesian linear regression) |

The **Matern** family has a smoothness parameter $\nu$ (the 1/2, 3/2, 5/2 above), and the RBF kernel is its limit as $\nu \to \infty$. RBF samples are so smooth that they are often unrealistic for physical data, which is why Matern 5/2 is a common default in Bayesian optimization.

All but the linear kernel are **stationary**: they depend only on $x - x'$, so the prior looks the same everywhere. The linear kernel is not: its variance grows away from the origin, as the check above showed.

### Length scale and signal variance

Two hyperparameters appear in almost every kernel.

The **signal variance** $\sigma_f^2 = k(x, x)$ is the prior variance of the function at any single point. It sets the vertical scale: before seeing data, $f(x)$ lies within about $\pm 2\sigma_f$ of the mean. Tripling $\sigma_f$ stretches every sample function vertically by three and changes nothing else.

The **length scale** $\ell$ sets the horizontal scale: how far you must move in $x$ before the function value changes appreciably. For the RBF kernel, the correlation between two points $\ell$ apart is $e^{-1/2} \approx 0.61$, at $2\ell$ it is $0.14$, and at $3\ell$ it is $0.01$. Beyond a few length scales, the function values are effectively unrelated.

<figure>
<svg viewBox="0 0 360 290" width="360" role="img" aria-label="Two panels of sample functions from an RBF Gaussian process prior. With a short length scale the functions wiggle rapidly; with a long length scale they bend slowly">
  <g fill="none" stroke="currentColor">
    <path d="M20.0 63.3 L22.0 65.0 L24.0 67.2 L26.0 69.8 L28.0 72.7 L30.0 75.7 L32.0 78.7 L34.0 81.4 L36.0 83.8 L38.0 85.6 L40.0 86.9 L42.0 87.6 L44.0 87.7 L46.0 87.3 L48.0 86.4 L50.0 85.4 L52.0 84.1 L54.0 82.9 L56.0 81.9 L58.0 81.1 L60.0 80.8 L62.0 80.9 L64.0 81.6 L66.0 82.8 L68.0 84.4 L70.0 86.3 L72.0 88.4 L74.0 90.4 L76.0 92.2 L78.0 93.8 L80.0 95.0 L82.0 95.9 L84.0 96.3 L86.0 96.4 L88.0 96.1 L90.0 95.6 L92.0 94.9 L94.0 93.9 L96.0 92.9 L98.0 91.8 L100.0 90.6 L102.0 89.5 L104.0 88.4 L106.0 87.4 L108.0 86.5 L110.0 85.8 L112.0 85.2 L114.0 84.7 L116.0 84.3 L118.0 84.0 L120.0 83.7 L122.0 83.3 L124.0 82.8 L126.0 82.3 L128.0 81.7 L130.0 81.1 L132.0 80.5 L134.0 80.0 L136.0 79.7 L138.0 79.6 L140.0 79.7 L142.0 80.0 L144.0 80.4 L146.0 81.0 L148.0 81.6 L150.0 82.2 L152.0 82.7 L154.0 82.9 L156.0 82.9 L158.0 82.5 L160.0 81.7 L162.0 80.5 L164.0 78.8 L166.0 76.8 L168.0 74.5 L170.0 72.2 L172.0 69.9 L174.0 67.8 L176.0 66.2 L178.0 65.3 L180.0 65.0 L182.0 65.4 L184.0 66.5 L186.0 68.1 L188.0 70.1 L190.0 72.3 L192.0 74.4 L194.0 76.2 L196.0 77.5 L198.0 78.3 L200.0 78.5 L202.0 78.1 L204.0 77.1 L206.0 75.7 L208.0 74.1 L210.0 72.4 L212.0 70.9 L214.0 69.7 L216.0 69.0 L218.0 68.7 L220.0 69.0 L222.0 69.7 L224.0 70.7 L226.0 71.9 L228.0 73.2 L230.0 74.4 L232.0 75.5 L234.0 76.5 L236.0 77.4 L238.0 78.3 L240.0 79.4 L242.0 80.7 L244.0 82.4 L246.0 84.6 L248.0 87.3 L250.0 90.4 L252.0 93.9 L254.0 97.6 L256.0 101.5 L258.0 105.3 L260.0 108.7 L262.0 111.5 L264.0 113.6 L266.0 114.6 L268.0 114.6 L270.0 113.2 L272.0 110.6 L274.0 106.9 L276.0 102.0 L278.0 96.2 L280.0 89.7 L282.0 82.8 L284.0 75.6 L286.0 68.5 L288.0 61.5 L290.0 54.8 L292.0 48.6 L294.0 42.9 L296.0 37.7 L298.0 33.3 L300.0 29.6 L302.0 26.7 L304.0 24.7 L306.0 23.7 L308.0 23.8 L310.0 25.0 L312.0 27.3 L314.0 30.5 L316.0 34.8 L318.0 39.7 L320.0 45.3 L322.0 51.2 L324.0 57.2 L326.0 63.0 L328.0 68.6 L330.0 73.6 L332.0 78.0 L334.0 81.6 L336.0 84.3 L338.0 86.3 L340.0 87.4" stroke-width="1.5" opacity="1"/>
    <path d="M20.0 77.8 L22.0 76.3 L24.0 75.4 L26.0 75.2 L28.0 75.8 L30.0 76.9 L32.0 78.4 L34.0 80.1 L36.0 81.7 L38.0 83.1 L40.0 84.1 L42.0 84.5 L44.0 84.4 L46.0 83.8 L48.0 82.7 L50.0 81.4 L52.0 79.8 L54.0 78.2 L56.0 76.8 L58.0 75.5 L60.0 74.6 L62.0 74.0 L64.0 73.9 L66.0 74.1 L68.0 74.7 L70.0 75.7 L72.0 77.1 L74.0 78.9 L76.0 80.9 L78.0 83.3 L80.0 85.9 L82.0 88.6 L84.0 91.3 L86.0 93.8 L88.0 96.0 L90.0 97.6 L92.0 98.5 L94.0 98.8 L96.0 98.4 L98.0 97.4 L100.0 96.1 L102.0 94.7 L104.0 93.5 L106.0 92.7 L108.0 92.3 L110.0 92.6 L112.0 93.3 L114.0 94.5 L116.0 95.9 L118.0 97.3 L120.0 98.5 L122.0 99.1 L124.0 99.1 L126.0 98.2 L128.0 96.4 L130.0 93.6 L132.0 89.8 L134.0 85.2 L136.0 79.9 L138.0 73.9 L140.0 67.6 L142.0 61.2 L144.0 54.9 L146.0 48.9 L148.0 43.6 L150.0 39.3 L152.0 36.0 L154.0 33.9 L156.0 33.2 L158.0 33.7 L160.0 35.3 L162.0 37.9 L164.0 41.2 L166.0 45.0 L168.0 48.9 L170.0 52.7 L172.0 56.2 L174.0 59.2 L176.0 61.6 L178.0 63.4 L180.0 64.6 L182.0 65.2 L184.0 65.5 L186.0 65.4 L188.0 65.1 L190.0 64.9 L192.0 64.8 L194.0 65.0 L196.0 65.4 L198.0 66.2 L200.0 67.3 L202.0 68.7 L204.0 70.2 L206.0 71.8 L208.0 73.4 L210.0 74.9 L212.0 76.4 L214.0 77.9 L216.0 79.5 L218.0 81.2 L220.0 83.1 L222.0 85.2 L224.0 87.7 L226.0 90.3 L228.0 93.1 L230.0 95.8 L232.0 98.4 L234.0 100.7 L236.0 102.5 L238.0 103.8 L240.0 104.6 L242.0 104.8 L244.0 104.6 L246.0 104.1 L248.0 103.3 L250.0 102.4 L252.0 101.6 L254.0 100.9 L256.0 100.3 L258.0 99.9 L260.0 99.5 L262.0 99.1 L264.0 98.6 L266.0 97.8 L268.0 96.7 L270.0 95.2 L272.0 93.2 L274.0 90.8 L276.0 88.0 L278.0 85.0 L280.0 81.9 L282.0 78.8 L284.0 75.9 L286.0 73.4 L288.0 71.4 L290.0 70.0 L292.0 69.2 L294.0 69.0 L296.0 69.3 L298.0 69.9 L300.0 70.8 L302.0 71.7 L304.0 72.4 L306.0 72.8 L308.0 72.7 L310.0 72.1 L312.0 70.9 L314.0 69.2 L316.0 67.0 L318.0 64.6 L320.0 62.1 L322.0 59.7 L324.0 57.8 L326.0 56.4 L328.0 55.8 L330.0 55.9 L332.0 56.8 L334.0 58.3 L336.0 60.4 L338.0 62.6 L340.0 64.9" stroke-width="1" opacity="0.5"/>
    <path d="M20.0 98.7 L22.0 98.3 L24.0 97.4 L26.0 96.3 L28.0 94.9 L30.0 93.2 L32.0 91.3 L34.0 89.2 L36.0 86.8 L38.0 84.1 L40.0 81.1 L42.0 77.8 L44.0 74.3 L46.0 70.6 L48.0 67.0 L50.0 63.5 L52.0 60.4 L54.0 57.8 L56.0 55.9 L58.0 54.6 L60.0 54.2 L62.0 54.4 L64.0 55.3 L66.0 56.7 L68.0 58.3 L70.0 60.1 L72.0 61.8 L74.0 63.4 L76.0 64.5 L78.0 65.3 L80.0 65.7 L82.0 65.7 L84.0 65.4 L86.0 64.8 L88.0 64.2 L90.0 63.6 L92.0 63.2 L94.0 63.1 L96.0 63.3 L98.0 63.9 L100.0 64.9 L102.0 66.3 L104.0 68.1 L106.0 70.2 L108.0 72.5 L110.0 75.1 L112.0 77.8 L114.0 80.6 L116.0 83.3 L118.0 85.8 L120.0 88.1 L122.0 89.9 L124.0 91.2 L126.0 91.9 L128.0 92.0 L130.0 91.5 L132.0 90.3 L134.0 88.7 L136.0 86.7 L138.0 84.5 L140.0 82.0 L142.0 79.5 L144.0 76.9 L146.0 74.3 L148.0 71.9 L150.0 69.5 L152.0 67.2 L154.0 65.1 L156.0 63.1 L158.0 61.3 L160.0 59.7 L162.0 58.3 L164.0 57.1 L166.0 56.1 L168.0 55.2 L170.0 54.5 L172.0 53.7 L174.0 52.9 L176.0 51.9 L178.0 50.7 L180.0 49.1 L182.0 47.3 L184.0 45.3 L186.0 43.0 L188.0 40.7 L190.0 38.4 L192.0 36.3 L194.0 34.6 L196.0 33.4 L198.0 32.8 L200.0 33.1 L202.0 34.3 L204.0 36.5 L206.0 39.7 L208.0 44.0 L210.0 49.2 L212.0 55.2 L214.0 61.6 L216.0 68.2 L218.0 74.6 L220.0 80.5 L222.0 85.6 L224.0 89.7 L226.0 92.6 L228.0 94.1 L230.0 94.4 L232.0 93.6 L234.0 91.7 L236.0 89.0 L238.0 85.8 L240.0 82.2 L242.0 78.6 L244.0 75.1 L246.0 71.9 L248.0 69.2 L250.0 67.1 L252.0 65.5 L254.0 64.5 L256.0 63.9 L258.0 63.9 L260.0 64.2 L262.0 65.0 L264.0 66.1 L266.0 67.6 L268.0 69.5 L270.0 71.8 L272.0 74.5 L274.0 77.5 L276.0 80.7 L278.0 83.9 L280.0 86.9 L282.0 89.3 L284.0 91.1 L286.0 91.8 L288.0 91.4 L290.0 89.9 L292.0 87.2 L294.0 83.6 L296.0 79.3 L298.0 74.5 L300.0 69.7 L302.0 65.0 L304.0 60.8 L306.0 57.4 L308.0 54.9 L310.0 53.5 L312.0 53.2 L314.0 54.0 L316.0 56.0 L318.0 58.9 L320.0 62.8 L322.0 67.3 L324.0 72.3 L326.0 77.6 L328.0 83.0 L330.0 88.2 L332.0 93.1 L334.0 97.6 L336.0 101.5 L338.0 104.9 L340.0 107.5" stroke-width="1" opacity="0.5"/>
    <path d="M20 75.0 L340 75.0" stroke-width="1" stroke-dasharray="4 4" opacity="0.5"/>
    <path d="M20.0 189.7 L24.0 189.8 L28.0 189.9 L32.0 189.9 L36.0 189.9 L40.0 189.9 L44.0 189.9 L48.0 189.8 L52.0 189.7 L56.0 189.6 L60.0 189.4 L64.0 189.3 L68.0 189.1 L72.0 188.9 L76.0 188.8 L80.0 188.6 L84.0 188.4 L88.0 188.3 L92.0 188.1 L96.0 188.0 L100.0 187.9 L104.0 187.9 L108.0 187.9 L112.0 187.9 L116.0 188.0 L120.0 188.2 L124.0 188.4 L128.0 188.7 L132.0 189.0 L136.0 189.4 L140.0 189.9 L144.0 190.4 L148.0 191.0 L152.0 191.6 L156.0 192.4 L160.0 193.1 L164.0 193.9 L168.0 194.8 L172.0 195.7 L176.0 196.7 L180.0 197.7 L184.0 198.7 L188.0 199.7 L192.0 200.7 L196.0 201.8 L200.0 202.8 L204.0 203.9 L208.0 204.9 L212.0 205.9 L216.0 206.9 L220.0 207.9 L224.0 208.8 L228.0 209.7 L232.0 210.6 L236.0 211.4 L240.0 212.3 L244.0 213.1 L248.0 213.8 L252.0 214.5 L256.0 215.2 L260.0 215.9 L264.0 216.6 L268.0 217.2 L272.0 217.9 L276.0 218.5 L280.0 219.1 L284.0 219.7 L288.0 220.4 L292.0 221.0 L296.0 221.6 L300.0 222.2 L304.0 222.8 L308.0 223.5 L312.0 224.1 L316.0 224.7 L320.0 225.3 L324.0 225.9 L328.0 226.5 L332.0 227.0 L336.0 227.6 L340.0 228.1" stroke-width="1.5" opacity="1"/>
    <path d="M20.0 211.2 L24.0 212.0 L28.0 212.7 L32.0 213.4 L36.0 214.0 L40.0 214.7 L44.0 215.3 L48.0 215.8 L52.0 216.3 L56.0 216.7 L60.0 217.1 L64.0 217.3 L68.0 217.5 L72.0 217.6 L76.0 217.6 L80.0 217.6 L84.0 217.4 L88.0 217.1 L92.0 216.8 L96.0 216.3 L100.0 215.8 L104.0 215.2 L108.0 214.5 L112.0 213.8 L116.0 213.0 L120.0 212.1 L124.0 211.2 L128.0 210.3 L132.0 209.3 L136.0 208.4 L140.0 207.4 L144.0 206.5 L148.0 205.5 L152.0 204.6 L156.0 203.8 L160.0 202.9 L164.0 202.2 L168.0 201.5 L172.0 200.9 L176.0 200.3 L180.0 199.8 L184.0 199.4 L188.0 199.1 L192.0 198.9 L196.0 198.7 L200.0 198.6 L204.0 198.6 L208.0 198.7 L212.0 198.9 L216.0 199.1 L220.0 199.4 L224.0 199.8 L228.0 200.2 L232.0 200.7 L236.0 201.2 L240.0 201.7 L244.0 202.3 L248.0 202.9 L252.0 203.5 L256.0 204.2 L260.0 204.8 L264.0 205.5 L268.0 206.1 L272.0 206.7 L276.0 207.4 L280.0 207.9 L284.0 208.5 L288.0 209.0 L292.0 209.5 L296.0 210.0 L300.0 210.4 L304.0 210.8 L308.0 211.1 L312.0 211.4 L316.0 211.6 L320.0 211.8 L324.0 211.9 L328.0 212.0 L332.0 212.1 L336.0 212.1 L340.0 212.0" stroke-width="1" opacity="0.5"/>
    <path d="M20.0 198.7 L24.0 198.5 L28.0 198.3 L32.0 198.3 L36.0 198.3 L40.0 198.3 L44.0 198.5 L48.0 198.7 L52.0 198.9 L56.0 199.3 L60.0 199.6 L64.0 200.1 L68.0 200.6 L72.0 201.1 L76.0 201.7 L80.0 202.3 L84.0 203.0 L88.0 203.6 L92.0 204.3 L96.0 205.1 L100.0 205.8 L104.0 206.5 L108.0 207.3 L112.0 208.0 L116.0 208.8 L120.0 209.5 L124.0 210.2 L128.0 210.8 L132.0 211.5 L136.0 212.0 L140.0 212.6 L144.0 213.1 L148.0 213.5 L152.0 213.8 L156.0 214.1 L160.0 214.3 L164.0 214.4 L168.0 214.3 L172.0 214.2 L176.0 214.0 L180.0 213.7 L184.0 213.2 L188.0 212.7 L192.0 212.0 L196.0 211.2 L200.0 210.4 L204.0 209.4 L208.0 208.3 L212.0 207.1 L216.0 205.9 L220.0 204.6 L224.0 203.3 L228.0 201.9 L232.0 200.5 L236.0 199.1 L240.0 197.7 L244.0 196.3 L248.0 194.9 L252.0 193.6 L256.0 192.4 L260.0 191.3 L264.0 190.3 L268.0 189.4 L272.0 188.6 L276.0 187.9 L280.0 187.4 L284.0 187.1 L288.0 187.0 L292.0 187.0 L296.0 187.1 L300.0 187.5 L304.0 188.0 L308.0 188.7 L312.0 189.6 L316.0 190.6 L320.0 191.7 L324.0 193.0 L328.0 194.4 L332.0 195.9 L336.0 197.5 L340.0 199.2" stroke-width="1" opacity="0.5"/>
    <path d="M20 215.0 L340 215.0" stroke-width="1" stroke-dasharray="4 4" opacity="0.5"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="24" y="14">Length scale 0.25: fast wiggles</text>
    <text x="24" y="154">Length scale 1.5: slow bends</text>
    <text x="180" y="286" text-anchor="middle">input x (same axis, 0 to 5)</text>
  </g>
</svg>
<figcaption>Samples from the same RBF prior with two length scales. The length scale is the typical distance between a peak and the next valley. Nothing else about the prior changed.</figcaption>
</figure>

With several input dimensions, one length scale per dimension is usual: $r^2$ becomes $\sum_d (x_d - x'_d)^2 / \ell_d^2$. A dimension with a very large fitted $\ell_d$ barely affects the function, so the fitted length scales rank the inputs by relevance. This is called **automatic relevance determination**.

### Building kernels from kernels

Kernels can be combined, and the combinations have plain meanings.

- **Sum.** If $f_1 \sim \mathcal{GP}(0, k_1)$ and $f_2 \sim \mathcal{GP}(0, k_2)$ are independent, then $f_1 + f_2$ has kernel $k_1 + k_2$. A sum means "this effect plus that effect": a linear kernel plus a periodic kernel models a trend with a seasonal cycle on top, the same decomposition used in [time series forecasting](./time-series).
- **Product.** $k_1 k_2$ is large only when both factors are large, so a product means "similar in both senses". An RBF times a periodic kernel gives a pattern that repeats but slowly changes shape, because two points one period apart are only correlated if they are also close in time.

### Why the kernel matrix must be positive semidefinite

Not every function of two inputs is a legal kernel. Take any inputs $x_1, \ldots, x_n$ and any numbers $c_1, \ldots, c_n$. The weighted sum $\sum_i c_i f(x_i)$ is a random variable, and its variance is

$$
\operatorname{Var}\Big(\sum_i c_i f(x_i)\Big) = \sum_i \sum_j c_i c_j\, k(x_i, x_j) = c^\top K c .
$$

A variance cannot be negative. So $c^\top K c \ge 0$ for every $c$, which is the definition of a **positive semidefinite** matrix (see [Linear algebra for ML](../math/linear-algebra)). A function $k$ is a valid kernel exactly when every matrix it can produce is symmetric and positive semidefinite.

Here is a reasonable-looking similarity that fails. Let $k(x, x') = 1$ when $\lvert x - x' \rvert < 1$ and $0$ otherwise. At the inputs $0, 0.75, 1.5$ the outer two are each "similar" to the middle one but not to each other:

$$
K = \begin{pmatrix} 1 & 1 & 0 \\ 1 & 1 & 1 \\ 0 & 1 & 1 \end{pmatrix}, \qquad c = (1, -1, 1), \qquad c^\top K c = -1 .
$$

It claims that $f(0) - f(0.75) + f(1.5)$ has variance $-1$. If $f(0.75)$ is perfectly correlated with both neighbors, the neighbors must be correlated with each other, and this function says they are not.

Sums and products of valid kernels are always valid. For sums, $c^\top (K_1 + K_2) c$ is a sum of two non-negative numbers. For products, the result is a theorem about elementwise products of positive semidefinite matrices (the Schur product theorem).

```python
def sq_dists(a, b):
    """Matrix of squared distances between rows of a and rows of b."""
    a = np.asarray(a, dtype=float).reshape(len(a), -1)
    b = np.asarray(b, dtype=float).reshape(len(b), -1)
    d2 = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2 * a @ b.T
    return np.maximum(d2, 0.0)


def rbf(a, b, ell=1.0, sf=1.0):
    return sf ** 2 * np.exp(-0.5 * sq_dists(a, b) / ell ** 2)


def matern32(a, b, ell=1.0, sf=1.0):
    s = math.sqrt(3) * np.sqrt(sq_dists(a, b)) / ell
    return sf ** 2 * (1 + s) * np.exp(-s)


def periodic(a, b, ell=1.0, sf=1.0, period=1.0):
    r = np.sqrt(sq_dists(a, b))
    return sf ** 2 * np.exp(-2 * np.sin(math.pi * r / period) ** 2 / ell ** 2)


def boxcar(a, b):
    """Looks like a similarity, but is not a valid kernel."""
    return (np.sqrt(sq_dists(a, b)) < 1).astype(float)


def min_eigenvalue(K):
    return float(np.linalg.eigvalsh((K + K.T) / 2).min())


pts = np.random.default_rng(1).uniform(-3, 3, size=40)
for kern in (rbf, matern32, periodic, linear_kernel):
    assert min_eigenvalue(kern(pts, pts)) > -1e-9            # PSD up to rounding
assert min_eigenvalue(rbf(pts, pts) + periodic(pts, pts)) > -1e-9
assert min_eigenvalue(rbf(pts, pts) * periodic(pts, pts)) > -1e-9

three = np.array([0.0, 0.75, 1.5])
c = np.array([1.0, -1.0, 1.0])
assert c @ boxcar(three, three) @ c == -1.0                   # a negative "variance"
assert min_eigenvalue(boxcar(three, three)) < -0.4

# RBF correlation at 1, 2 and 3 length scales.
assert np.allclose(rbf([0.0], [1.0, 2.0, 3.0])[0], [0.607, 0.135, 0.011], atol=1e-3)
```

## Sampling from the prior

To see what a kernel believes, draw functions from it. Choose a grid of inputs, build the kernel matrix $K$, and draw from $\mathcal{N}(0, K)$. The [recipe for sampling a multivariate normal](../math/distributions#the-multivariate-normal) is: factor $K = LL^\top$ with the Cholesky decomposition, draw independent standard normals $z$, and return $Lz$, which has covariance $L\,E[zz^\top]\,L^\top = K$.

There is one practical snag. On a fine grid, neighboring points are almost perfectly correlated, so $K$ is nearly singular: its smallest eigenvalues are around $10^{-15}$ and rounding error can push them below zero. Cholesky then fails, because it requires a strictly positive definite matrix. The standard fix is **jitter**: add a tiny multiple of the identity, such as $10^{-8}$, to the diagonal. That is equivalent to adding noise of standard deviation $10^{-4}$ to each value, invisible on a plot and enough to make the factorization stable.

```python
def sample_prior(K, n_samples, rng, jitter=1e-8):
    """Draw functions from N(0, K) on the grid that produced K. O(n^3) once."""
    L = np.linalg.cholesky(K + jitter * np.eye(len(K)))
    return (L @ rng.standard_normal((len(K), n_samples))).T


grid = np.linspace(0, 5, 101)
rng = np.random.default_rng(2)

# Without jitter the RBF matrix on this grid is numerically singular.
cholesky_failed = False
try:
    np.linalg.cholesky(rbf(grid, grid))
except np.linalg.LinAlgError:
    cholesky_failed = True
assert cholesky_failed

# The samples really have covariance K.
coarse = grid[::10]
draws = sample_prior(rbf(coarse, coarse), 100_000, rng)
assert np.abs(np.cov(draws.T) - rbf(coarse, coarse)).max() < 0.02


def mean_zero_crossings(ell):
    paths = sample_prior(rbf(grid, grid, ell=ell), 2000, rng)
    return (np.sign(paths[:, 1:]) != np.sign(paths[:, :-1])).sum(axis=1).mean()


# Shorter length scale, more wiggles: an RBF sample crosses zero about once
# every pi * ell units, so 5 / (pi * ell) times on [0, 5].
for ell in (0.3, 1.0, 3.0):
    assert abs(mean_zero_crossings(ell) - 5 / (math.pi * ell)) < 0.15

# Signal variance only rescales the vertical axis.
tall = sample_prior(rbf(grid, grid, sf=3.0), 2000, rng)
assert abs(tall.std() - 3.0) < 0.1
```

## The posterior: conditioning on data

### One formula

Suppose we have training inputs $X = (x_1, \ldots, x_n)$ with targets $y$, where $y_i = f(x_i) + \varepsilon_i$ and the noise is $\mathcal{N}(0, \sigma_n^2)$, independent across points. We want $f_* = f(x_*)$ at test inputs $X_*$.

By the definition of a GP, training and test function values are jointly normal. Adding independent noise to the training values adds $\sigma_n^2$ to their variances and nothing to any covariance. Writing $K = k(X, X)$, $K_* = k(X, X_*)$ and $K_{**} = k(X_*, X_*)$:

$$
\begin{pmatrix} y \\ f_* \end{pmatrix} \sim \mathcal{N}\left( 0,\; \begin{pmatrix} K + \sigma_n^2 I & K_* \\ K_*^\top & K_{**} \end{pmatrix} \right).
$$

We observed the top block and want the bottom block. That is the [conditional of a multivariate normal](../math/distributions#the-multivariate-normal), $\mu_{1 \mid 2} = \mu_1 + \Sigma_{12}\Sigma_{22}^{-1}(x_2 - \mu_2)$ and $\Sigma_{1 \mid 2} = \Sigma_{11} - \Sigma_{12}\Sigma_{22}^{-1}\Sigma_{21}$, with block 2 the observed targets. Substituting gives the whole of GP regression:

$$
\begin{aligned}
\text{mean:} \quad \bar{f}_* &= K_*^\top \big(K + \sigma_n^2 I\big)^{-1} y, \\
\text{covariance:} \quad \operatorname{Cov}(f_*) &= K_{**} - K_*^\top \big(K + \sigma_n^2 I\big)^{-1} K_* .
\end{aligned}
$$

There is no training loop and no approximation. Three things can be read off the formulas.

1. **The mean is linear in $y$.** Each prediction is a weighted combination of the observed targets, with weights set by how strongly the test point co-varies with each training point.
2. **The variance does not depend on $y$ at all.** It depends only on where the inputs are. The term subtracted from the prior variance $K_{**}$ is never negative, so data can only reduce uncertainty, and you can compute how much an experiment will reduce it before running the experiment.
3. **The posterior is again a GP.** The formulas give a full covariance between test points, so you can draw posterior sample functions exactly as you drew prior ones.

To predict a new noisy observation $y_*$ instead of the underlying $f_*$, add $\sigma_n^2$ to the predictive variance.

<figure>
<svg viewBox="0 0 360 350" width="360" role="img" aria-label="Top panel: three wiggly sample functions from a Gaussian process prior inside a constant-width shaded band. Bottom panel: after four observations the shaded band pinches to zero width at each data point and widens between and beyond them, and the sample functions all pass through the data">
  <rect x="20" y="41.7" width="320" height="86.7" fill="currentColor" opacity="0.12"/>
  <path d="M20.0 211.3 L24.0 212.9 L28.0 214.9 L32.0 217.0 L36.0 219.4 L40.0 222.0 L44.0 224.7 L48.0 227.6 L52.0 230.6 L56.0 233.7 L60.0 235.1 L64.0 234.5 L68.0 234.4 L72.0 234.8 L76.0 235.9 L80.0 237.4 L84.0 239.5 L88.0 242.1 L92.0 245.1 L96.0 248.5 L100.0 252.2 L104.0 256.1 L108.0 260.1 L112.0 264.1 L116.0 268.0 L120.0 269.3 L124.0 270.6 L128.0 271.8 L132.0 273.1 L136.0 274.4 L140.0 275.8 L144.0 277.2 L148.0 278.6 L152.0 280.0 L156.0 281.5 L160.0 282.9 L164.0 281.5 L168.0 278.9 L172.0 275.8 L176.0 272.3 L180.0 268.5 L184.0 264.4 L188.0 260.2 L192.0 255.8 L196.0 251.5 L200.0 247.2 L204.0 243.1 L208.0 239.2 L212.0 235.5 L216.0 232.2 L220.0 229.3 L224.0 226.7 L228.0 224.7 L232.0 223.1 L236.0 222.0 L240.0 221.4 L244.0 221.3 L248.0 221.7 L252.0 222.6 L256.0 223.9 L260.0 225.6 L264.0 227.7 L268.0 230.1 L272.0 228.9 L276.0 225.4 L280.0 222.1 L284.0 219.1 L288.0 216.3 L292.0 213.8 L296.0 211.7 L300.0 209.8 L304.0 208.2 L308.0 206.9 L312.0 205.9 L316.0 205.2 L320.0 204.6 L324.0 204.3 L328.0 204.2 L332.0 204.3 L336.0 204.4 L340.0 204.7 L340.0 284.4 L336.0 282.5 L332.0 280.3 L328.0 277.9 L324.0 275.4 L320.0 272.6 L316.0 269.7 L312.0 266.6 L308.0 263.3 L304.0 259.9 L300.0 256.5 L296.0 252.9 L292.0 249.4 L288.0 245.9 L284.0 242.4 L280.0 239.0 L276.0 235.8 L272.0 232.8 L268.0 232.7 L264.0 236.6 L260.0 240.7 L256.0 244.8 L252.0 249.0 L248.0 253.2 L244.0 257.3 L240.0 261.4 L236.0 265.3 L232.0 269.0 L228.0 272.5 L224.0 275.7 L220.0 278.6 L216.0 281.2 L212.0 283.4 L208.0 285.3 L204.0 286.8 L200.0 288.0 L196.0 288.7 L192.0 289.1 L188.0 289.2 L184.0 288.9 L180.0 288.4 L176.0 287.7 L172.0 286.7 L168.0 285.5 L164.0 284.3 L160.0 283.5 L156.0 285.0 L152.0 285.9 L148.0 286.2 L144.0 285.8 L140.0 284.8 L136.0 283.2 L132.0 281.0 L128.0 278.3 L124.0 275.2 L120.0 271.8 L116.0 268.0 L112.0 266.7 L108.0 265.2 L104.0 263.7 L100.0 262.0 L96.0 260.2 L92.0 258.2 L88.0 256.1 L84.0 253.7 L80.0 251.2 L76.0 248.6 L72.0 245.7 L68.0 242.8 L64.0 239.8 L60.0 236.7 L56.0 236.2 L52.0 237.9 L48.0 239.9 L44.0 242.3 L40.0 245.0 L36.0 247.9 L32.0 251.1 L28.0 254.3 L24.0 257.6 L20.0 261.0 Z" fill="currentColor" opacity="0.12"/>
  <g fill="none" stroke="currentColor">
    <path d="M20 85.0 L340 85.0" stroke-width="2"/>
    <path d="M20.0 84.3 L24.0 85.1 L28.0 85.9 L32.0 86.6 L36.0 87.2 L40.0 87.8 L44.0 88.3 L48.0 88.9 L52.0 89.6 L56.0 90.4 L60.0 91.2 L64.0 92.2 L68.0 93.3 L72.0 94.6 L76.0 96.0 L80.0 97.5 L84.0 99.1 L88.0 100.8 L92.0 102.5 L96.0 104.1 L100.0 105.6 L104.0 107.0 L108.0 108.2 L112.0 109.2 L116.0 109.8 L120.0 110.1 L124.0 110.0 L128.0 109.5 L132.0 108.6 L136.0 107.2 L140.0 105.5 L144.0 103.3 L148.0 100.8 L152.0 98.0 L156.0 94.9 L160.0 91.5 L164.0 87.9 L168.0 84.3 L172.0 80.5 L176.0 76.8 L180.0 73.1 L184.0 69.5 L188.0 66.1 L192.0 62.9 L196.0 60.0 L200.0 57.4 L204.0 55.1 L208.0 53.1 L212.0 51.4 L216.0 50.1 L220.0 49.0 L224.0 48.3 L228.0 47.8 L232.0 47.5 L236.0 47.5 L240.0 47.6 L244.0 48.0 L248.0 48.4 L252.0 49.0 L256.0 49.7 L260.0 50.5 L264.0 51.5 L268.0 52.5 L272.0 53.6 L276.0 54.9 L280.0 56.1 L284.0 57.5 L288.0 59.0 L292.0 60.4 L296.0 61.9 L300.0 63.5 L304.0 65.0 L308.0 66.5 L312.0 68.0 L316.0 69.5 L320.0 70.9 L324.0 72.2 L328.0 73.5 L332.0 74.7 L336.0 75.8 L340.0 76.8" stroke-width="1" opacity="0.6"/>
    <path d="M20.0 55.5 L24.0 56.1 L28.0 56.9 L32.0 57.8 L36.0 58.8 L40.0 59.8 L44.0 60.8 L48.0 61.6 L52.0 62.4 L56.0 63.0 L60.0 63.4 L64.0 63.6 L68.0 63.7 L72.0 63.6 L76.0 63.4 L80.0 63.0 L84.0 62.7 L88.0 62.3 L92.0 62.1 L96.0 62.0 L100.0 62.0 L104.0 62.3 L108.0 63.0 L112.0 63.9 L116.0 65.1 L120.0 66.8 L124.0 68.7 L128.0 71.0 L132.0 73.6 L136.0 76.4 L140.0 79.4 L144.0 82.5 L148.0 85.8 L152.0 89.1 L156.0 92.3 L160.0 95.5 L164.0 98.6 L168.0 101.5 L172.0 104.2 L176.0 106.8 L180.0 109.1 L184.0 111.2 L188.0 113.1 L192.0 114.8 L196.0 116.3 L200.0 117.6 L204.0 118.7 L208.0 119.7 L212.0 120.5 L216.0 121.2 L220.0 121.7 L224.0 122.1 L228.0 122.4 L232.0 122.6 L236.0 122.8 L240.0 122.8 L244.0 122.7 L248.0 122.5 L252.0 122.2 L256.0 121.8 L260.0 121.3 L264.0 120.6 L268.0 119.7 L272.0 118.7 L276.0 117.6 L280.0 116.3 L284.0 114.9 L288.0 113.4 L292.0 111.9 L296.0 110.2 L300.0 108.7 L304.0 107.1 L308.0 105.6 L312.0 104.2 L316.0 103.0 L320.0 102.0 L324.0 101.2 L328.0 100.7 L332.0 100.4 L336.0 100.4 L340.0 100.7" stroke-width="1" opacity="0.6"/>
    <path d="M20.0 58.5 L24.0 59.4 L28.0 60.4 L32.0 61.4 L36.0 62.4 L40.0 63.3 L44.0 64.3 L48.0 65.2 L52.0 66.2 L56.0 67.3 L60.0 68.3 L64.0 69.5 L68.0 70.8 L72.0 72.3 L76.0 73.9 L80.0 75.6 L84.0 77.5 L88.0 79.5 L92.0 81.6 L96.0 83.8 L100.0 86.0 L104.0 88.2 L108.0 90.3 L112.0 92.3 L116.0 94.2 L120.0 95.7 L124.0 97.0 L128.0 98.0 L132.0 98.7 L136.0 98.9 L140.0 98.8 L144.0 98.2 L148.0 97.3 L152.0 96.1 L156.0 94.5 L160.0 92.7 L164.0 90.6 L168.0 88.3 L172.0 85.9 L176.0 83.3 L180.0 80.7 L184.0 78.0 L188.0 75.4 L192.0 72.8 L196.0 70.3 L200.0 67.9 L204.0 65.5 L208.0 63.4 L212.0 61.4 L216.0 59.6 L220.0 58.0 L224.0 56.6 L228.0 55.4 L232.0 54.5 L236.0 53.8 L240.0 53.4 L244.0 53.1 L248.0 53.1 L252.0 53.2 L256.0 53.5 L260.0 53.8 L264.0 54.3 L268.0 54.8 L272.0 55.3 L276.0 55.8 L280.0 56.3 L284.0 56.7 L288.0 57.2 L292.0 57.6 L296.0 58.1 L300.0 58.5 L304.0 59.1 L308.0 59.6 L312.0 60.2 L316.0 60.9 L320.0 61.7 L324.0 62.5 L328.0 63.4 L332.0 64.2 L336.0 65.1 L340.0 65.9" stroke-width="1" opacity="0.6"/>
    <path d="M20.0 236.1 L24.0 235.3 L28.0 234.6 L32.0 234.0 L36.0 233.7 L40.0 233.5 L44.0 233.5 L48.0 233.7 L52.0 234.2 L56.0 234.9 L60.0 235.9 L64.0 237.1 L68.0 238.6 L72.0 240.3 L76.0 242.2 L80.0 244.3 L84.0 246.6 L88.0 249.1 L92.0 251.7 L96.0 254.4 L100.0 257.1 L104.0 259.9 L108.0 262.6 L112.0 265.4 L116.0 268.0 L120.0 270.5 L124.0 272.9 L128.0 275.1 L132.0 277.1 L136.0 278.8 L140.0 280.3 L144.0 281.5 L148.0 282.4 L152.0 283.0 L156.0 283.3 L160.0 283.2 L164.0 282.9 L168.0 282.2 L172.0 281.2 L176.0 280.0 L180.0 278.5 L184.0 276.7 L188.0 274.7 L192.0 272.5 L196.0 270.1 L200.0 267.6 L204.0 265.0 L208.0 262.2 L212.0 259.5 L216.0 256.7 L220.0 253.9 L224.0 251.2 L228.0 248.6 L232.0 246.0 L236.0 243.6 L240.0 241.4 L244.0 239.3 L248.0 237.4 L252.0 235.8 L256.0 234.3 L260.0 233.1 L264.0 232.1 L268.0 231.4 L272.0 230.9 L276.0 230.6 L280.0 230.6 L284.0 230.7 L288.0 231.1 L292.0 231.6 L296.0 232.3 L300.0 233.1 L304.0 234.1 L308.0 235.1 L312.0 236.2 L316.0 237.4 L320.0 238.6 L324.0 239.8 L328.0 241.1 L332.0 242.3 L336.0 243.5 L340.0 244.6" stroke-width="2"/>
    <path d="M20.0 238.9 L24.0 238.0 L28.0 237.0 L32.0 236.1 L36.0 235.3 L40.0 234.8 L44.0 234.3 L48.0 234.3 L52.0 234.4 L56.0 235.0 L60.0 235.9 L64.0 237.2 L68.0 238.8 L72.0 240.8 L76.0 243.0 L80.0 245.4 L84.0 248.0 L88.0 250.6 L92.0 253.4 L96.0 256.1 L100.0 258.7 L104.0 261.3 L108.0 263.6 L112.0 265.9 L116.0 268.0 L120.0 269.9 L124.0 271.7 L128.0 273.4 L132.0 274.9 L136.0 276.4 L140.0 277.6 L144.0 278.9 L148.0 280.0 L152.0 281.1 L156.0 282.1 L160.0 283.0 L164.0 283.7 L168.0 284.3 L172.0 284.7 L176.0 284.8 L180.0 284.7 L184.0 284.2 L188.0 283.4 L192.0 282.1 L196.0 280.5 L200.0 278.4 L204.0 276.0 L208.0 273.1 L212.0 269.9 L216.0 266.3 L220.0 262.6 L224.0 258.7 L228.0 254.7 L232.0 250.8 L236.0 247.0 L240.0 243.5 L244.0 240.2 L248.0 237.4 L252.0 235.1 L256.0 233.2 L260.0 231.9 L264.0 231.2 L268.0 231.1 L272.0 231.4 L276.0 232.3 L280.0 233.7 L284.0 235.3 L288.0 237.3 L292.0 239.6 L296.0 241.9 L300.0 244.4 L304.0 246.9 L308.0 249.3 L312.0 251.7 L316.0 254.1 L320.0 256.3 L324.0 258.4 L328.0 260.4 L332.0 262.3 L336.0 264.1 L340.0 265.8" stroke-width="1" opacity="0.6"/>
    <path d="M20.0 238.7 L24.0 237.0 L28.0 235.7 L32.0 234.5 L36.0 233.6 L40.0 233.1 L44.0 232.9 L48.0 233.2 L52.0 233.8 L56.0 234.7 L60.0 236.0 L64.0 237.7 L68.0 239.6 L72.0 241.8 L76.0 244.2 L80.0 246.7 L84.0 249.3 L88.0 251.9 L92.0 254.5 L96.0 257.1 L100.0 259.5 L104.0 261.8 L108.0 264.0 L112.0 266.1 L116.0 268.0 L120.0 269.9 L124.0 271.6 L128.0 273.3 L132.0 274.8 L136.0 276.3 L140.0 277.8 L144.0 279.2 L148.0 280.4 L152.0 281.5 L156.0 282.4 L160.0 283.1 L164.0 283.5 L168.0 283.5 L172.0 283.2 L176.0 282.6 L180.0 281.3 L184.0 279.9 L188.0 278.0 L192.0 275.7 L196.0 273.0 L200.0 270.1 L204.0 266.9 L208.0 263.5 L212.0 260.0 L216.0 256.5 L220.0 253.1 L224.0 249.9 L228.0 246.7 L232.0 243.7 L236.0 241.0 L240.0 238.7 L244.0 236.6 L248.0 234.8 L252.0 233.5 L256.0 232.4 L260.0 231.7 L264.0 231.3 L268.0 231.2 L272.0 231.3 L276.0 231.7 L280.0 232.2 L284.0 233.0 L288.0 233.7 L292.0 234.6 L296.0 235.5 L300.0 236.3 L304.0 237.0 L308.0 237.7 L312.0 238.0 L316.0 238.3 L320.0 238.3 L324.0 238.0 L328.0 237.5 L332.0 236.8 L336.0 235.8 L340.0 234.6" stroke-width="1" opacity="0.6"/>
    <path d="M20 20 L20 150 M20 190 L20 320" stroke-width="1" opacity="0.5"/>
  </g>
  <g fill="currentColor">
    <circle cx="58.4" cy="235.5" r="4"/>
    <circle cx="116.0" cy="268.0" r="4"/>
    <circle cx="160.8" cy="283.2" r="4"/>
    <circle cx="269.6" cy="231.2" r="4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="24" y="14">Prior: mean 0, band is mean ± 2 sd</text>
    <text x="24" y="184">Posterior after 4 observations</text>
    <text x="180" y="344" text-anchor="middle">input x</text>
  </g>
</svg>
<figcaption>Conditioning on four noise-free observations. The band (mean plus or minus two standard deviations) collapses at each data point, bulges in the gaps and returns to the prior width far from data. Thin lines are sample functions.</figcaption>
</figure>

### Noise-free versus noisy observations

With $\sigma_n = 0$ the GP **interpolates**: at a training input, the posterior mean equals the observed target and the variance is zero. Set $x_* = x_i$ in the formulas to see it: $K_*$ becomes the $i$-th column of $K$, and $K^{-1}$ times a column of $K$ is a unit vector that picks out $y_i$.

With $\sigma_n > 0$ the mean no longer passes through the points. It shrinks toward the prior mean and smooths across neighbors, and the variance at a training input stays above zero, because a single noisy reading does not pin the function down. The larger $\sigma_n$ is relative to $\sigma_f$, the more the model treats the wiggles in the data as noise.

### A worked example by hand

Use an RBF kernel with $\ell = 1$, $\sigma_f = 1$ and no noise, and predict at $x_* = 0$.

**One observation:** $y_1 = 2$ at $x_1 = -1$. Everything is a scalar. The prior variance is $k(0, 0) = 1$, and the covariance with the observation is $k(0, -1) = e^{-1/2} = 0.607$.

$$
\bar{f}_* = 0.607 \times \tfrac{1}{1} \times 2 = 1.21, \qquad \operatorname{Var}(f_*) = 1 - 0.607^2 = 0.632 .
$$

One length scale away, the prediction has moved 61% of the way from the prior mean of 0 toward the observed 2, and 37% of the prior variance has been removed.

**Two observations:** add $y_2 = 1$ at $x_2 = 1$. Now $k(x_1, x_2) = e^{-2} = 0.135$ and

$$
K = \begin{pmatrix} 1 & 0.135 \\ 0.135 & 1 \end{pmatrix}, \qquad K_* = \begin{pmatrix} 0.607 \\ 0.607 \end{pmatrix}.
$$

We need the weights $w = K^{-1} K_*$. Both entries of $K_*$ are equal and $K$ is symmetric, so both weights are equal, and the first row of $Kw = K_*$ reads $w + 0.135\,w = 0.607$, giving $w = 0.607 / 1.135 = 0.534$.

$$
\bar{f}_* = 0.534 \times 2 + 0.534 \times 1 = 1.60, \qquad \operatorname{Var}(f_*) = 1 - 2 \times 0.607 \times 0.534 = 0.352 .
$$

The weights are $0.534$ each, less than the $0.607$ a lone observation received: the two observations are correlated with each other, so they carry overlapping information and the inverse discounts the overlap. They also sum to $1.07$, not $1$: the posterior mean is not an average of the data.

**With noise.** If each observation has noise $\sigma_n = 0.5$, the diagonal of $K$ becomes $1.25$, the weights drop to $0.607 / 1.385 = 0.438$, the mean drops to $1.31$ and the variance rises to $0.469$. Less trusted data moves the prediction less.

### Implementation with Cholesky

Never form the inverse. $K + \sigma_n^2 I$ is symmetric positive definite, so factor it once as $LL^\top$ and solve triangular systems:

```text
L      = cholesky(K + sigma_n^2 I)          O(n^3), done once
alpha  = L^T \ (L \ y)                      two triangular solves, O(n^2)
mean   = K_*^T alpha                        O(n) per test point
V      = L \ K_*                            O(n^2) per test point
cov    = K_** - V^T V
```

This is faster and more accurate than an explicit inverse, and the same $L$ gives the determinant needed later.

```python
def gp_posterior(X, y, Xs, kernel, noise=0.0, jitter=1e-10):
    """Posterior mean and covariance of f at Xs, given noisy targets y at X.

    Time O(n^3) for the factorization, memory O(n^2). np.linalg.solve is a
    general solver; production code uses a triangular solver on L instead.
    """
    K = kernel(X, X) + (noise ** 2 + jitter) * np.eye(len(X))
    Ks = kernel(X, Xs)
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    V = np.linalg.solve(L, Ks)
    return Ks.T @ alpha, kernel(Xs, Xs) - V.T @ V


# The worked example: one point, two points, two noisy points.
at_zero = np.array([0.0])
m1, v1 = gp_posterior(np.array([-1.0]), np.array([2.0]), at_zero, rbf)
m2, v2 = gp_posterior(np.array([-1.0, 1.0]), np.array([2.0, 1.0]), at_zero, rbf)
m3, v3 = gp_posterior(np.array([-1.0, 1.0]), np.array([2.0, 1.0]), at_zero, rbf, noise=0.5)
assert (round(m1[0], 2), round(v1[0, 0], 3)) == (1.21, 0.632)
assert (round(m2[0], 2), round(v2[0, 0], 3)) == (1.60, 0.352)
assert (round(m3[0], 2), round(v3[0, 0], 3)) == (1.31, 0.469)

X_train = np.array([0.5, 1.2, 2.0, 3.1, 4.4])
y_train = np.sin(2 * X_train)

# Tiny noise: the mean interpolates the data and the variance there is ~0.
mean_at_data, cov_at_data = gp_posterior(X_train, y_train, X_train, rbf, noise=1e-4)
assert np.abs(mean_at_data - y_train).max() < 1e-6
assert np.diag(cov_at_data).max() < 1e-7

# Variance grows with distance from the data and returns to the prior (1.0).
probe = np.array([2.0, 2.3, 2.55, 20.0])
mean_probe, cov_probe = gp_posterior(X_train, y_train, probe, rbf, noise=1e-4)
var_probe = np.diag(cov_probe)
assert var_probe[0] < var_probe[1] < var_probe[2] < var_probe[3]
assert abs(var_probe[3] - 1.0) < 1e-9 and abs(mean_probe[3]) < 1e-9

# Real noise: the mean no longer passes through the points, variance stays > 0.
mean_noisy, cov_noisy = gp_posterior(X_train, y_train, X_train, rbf, noise=0.3)
assert np.abs(mean_noisy - y_train).max() > 0.1 and np.diag(cov_noisy).min() > 0.05

# Weight space and function space agree: Bayesian linear regression with
# w ~ N(0, I) gives the same predictions as a GP with the linear kernel.
Phi, Phi_s, s2 = line_features(X_train), line_features(probe), 0.3 ** 2
A = Phi.T @ Phi / s2 + np.eye(2)                      # posterior precision of w
w_mean = np.linalg.solve(A, Phi.T @ y_train / s2)
w_cov = np.linalg.inv(A)
gp_mean, gp_cov = gp_posterior(X_train, y_train, probe, linear_kernel, noise=0.3)
assert np.allclose(Phi_s @ w_mean, gp_mean)
assert np.allclose(Phi_s @ w_cov @ Phi_s.T, gp_cov)
```

The last check closes the loop from the start of the chapter. The weight-space computation inverts a $2 \times 2$ matrix (one row per feature). The function-space computation factors a $5 \times 5$ matrix (one row per data point). They give identical answers, so use whichever is smaller: weight space when features are few, function space when the features are many or infinite.

Far from all data, a stationary kernel gives $K_* \approx 0$, so the mean returns to the prior mean and the variance to the prior variance. A GP does not extrapolate a trend unless the kernel contains one (a linear or periodic term). It says "I do not know", which is honest but not a forecast.

## The mean as a weighted sum of kernels

Group the mean formula differently. Let $\alpha = (K + \sigma_n^2 I)^{-1} y$, a vector with one number per training point that does not depend on the test input. Then

$$
\bar{f}(x_*) = \sum_{i=1}^{n} \alpha_i\, k(x_i, x_*).
$$

The prediction is a sum of kernel bumps, one centered on each training point, with heights $\alpha_i$. With an RBF kernel the fitted curve is literally a sum of $n$ Gaussian bumps. This is the same shape as the SVM's [dual prediction function](./svm-and-knn#kernels), except that every training point contributes instead of only the support vectors.

The same curve appears in a method with no probability in it. **Kernel ridge regression** is [ridge regression](./supervised-learning#l2-regularization-ridge) carried out in the kernel's feature space: minimize squared error plus $\lambda$ times the squared norm of the weights. Its solution is $\alpha = (K + \lambda I)^{-1} y$ with the prediction above. So with $\lambda = \sigma_n^2$, **the GP posterior mean and the kernel ridge prediction are the same function**. This is the kernel version of "[regularization is a prior](../math/bayesian-inference#regularization-is-a-prior)": the ridge strength is the noise variance measured against the prior variance.

What the GP adds is a variance for every prediction and a way to set $\lambda$, $\ell$ and $\sigma_f$ without cross-validation, which comes next.

```python
def kernel_ridge_predict(X, y, Xs, kernel, lam):
    alpha = np.linalg.solve(kernel(X, X) + lam * np.eye(len(X)), y)
    return kernel(X, Xs).T @ alpha


test_points = np.linspace(0, 5, 23)
gp_mean_curve, _ = gp_posterior(X_train, y_train, test_points, rbf, noise=0.3)
krr_curve = kernel_ridge_predict(X_train, y_train, test_points, rbf, lam=0.3 ** 2)
assert np.allclose(gp_mean_curve, krr_curve)
```

## Choosing hyperparameters

### The log marginal likelihood

The length scale, signal variance and noise level were fixed by hand so far. A wrong choice gives a wrong model: too short a length scale and the GP treats noise as signal and is uncertain everywhere between points, too long and it flattens real structure and is overconfident.

The Bayesian tool for comparing models is the [marginal likelihood](../math/bayesian-inference#comparing-models): the probability of the observed targets with the unknown function integrated out. For most models that integral is hard. For a GP it is already done. The targets $y$ are a finite set of function values plus noise, so under the prior $y \sim \mathcal{N}(0, K_y)$ with $K_y = K + \sigma_n^2 I$, and the marginal likelihood is just that normal density evaluated at the data:

$$
\log p(y \mid X, \theta) = \underbrace{-\tfrac{1}{2}\, y^\top K_y^{-1} y}_{\text{data fit}} \; \underbrace{-\, \tfrac{1}{2} \log \det K_y}_{\text{complexity penalty}} \; - \; \tfrac{n}{2} \log 2\pi ,
$$

where $\theta$ stands for the hyperparameters inside $K_y$.

- The **data-fit** term is minus half the squared [Mahalanobis distance](../math/distributions#the-multivariate-normal) of $y$ from zero. It is good when the data look like something the prior would produce: smooth targets under a long length scale, rough ones under a short one.
- The **complexity penalty** depends only on the inputs, not on $y$. The determinant measures the volume of the set of datasets the model considers plausible. A short length scale makes the function values nearly independent, so the model can explain almost any dataset, $\det K_y$ is large, and the penalty is heavy. A long length scale commits to a small family of smooth datasets, $\det K_y$ is tiny, and the penalty is light.

The two pull in opposite directions, and the maximum sits at the simplest model that still explains the data. Nobody added a regularizer: this **automatic Occam's razor** falls out of requiring a probability distribution over datasets to integrate to one. A model that can explain everything must spread its probability thinly.

With the Cholesky factor, $\log \det K_y = 2 \sum_i \log L_{ii}$, so the whole quantity costs one factorization.

### Fitting by grid or gradient

With one or two hyperparameters, evaluate the log marginal likelihood on a logarithmic grid and take the best. With more (one length scale per input dimension), use the gradient, which has a closed form:

$$
\frac{\partial}{\partial \theta_j} \log p(y \mid X, \theta) = \tfrac{1}{2} \operatorname{tr}\left( \big(\alpha \alpha^\top - K_y^{-1}\big) \frac{\partial K_y}{\partial \theta_j} \right), \qquad \alpha = K_y^{-1} y ,
$$

and feed it to a standard optimizer such as L-BFGS (see [Optimization](../math/optimization)). Optimize the logarithms of the hyperparameters so they stay positive. The surface is not convex: a typical second local optimum explains the data as "all noise, no signal" with a very long length scale. Restart from several initial values and keep the best.

Maximizing the marginal likelihood is still a point estimate of the hyperparameters and can overfit with very few points. A fully Bayesian treatment puts priors on them and averages with [MCMC](../math/bayesian-inference#mcmc-sampling-from-the-posterior).

```python
def log_marginal_likelihood(X, y, kernel, noise):
    """Returns (total, data_fit, complexity) for y ~ N(0, K + noise^2 I)."""
    n = len(X)
    L = np.linalg.cholesky(kernel(X, X) + noise ** 2 * np.eye(n))
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    data_fit = -0.5 * float(y @ alpha)
    complexity = -float(np.log(np.diag(L)).sum())       # = -0.5 * log det K_y
    return data_fit + complexity - 0.5 * n * math.log(2 * math.pi), data_fit, complexity


# Data from a known GP: length scale 1.5, noise 0.2, 40 points on [0, 10].
rng = np.random.default_rng(3)
X_hyp = np.sort(rng.uniform(0, 10, 40))
f_hyp = sample_prior(rbf(X_hyp, X_hyp, ell=1.5), 1, rng)[0]
y_hyp = f_hyp + 0.2 * rng.standard_normal(40)

# The Cholesky version agrees with the textbook density formula.
K_y = rbf(X_hyp, X_hyp, ell=1.5) + 0.04 * np.eye(40)
direct = (-0.5 * y_hyp @ np.linalg.inv(K_y) @ y_hyp
          - 0.5 * np.linalg.slogdet(K_y)[1] - 20 * math.log(2 * math.pi))
assert abs(direct - log_marginal_likelihood(X_hyp, y_hyp, lambda a, b: rbf(a, b, ell=1.5), 0.2)[0]) < 1e-6

# Grid search over the length scale on a log grid from 0.1 to 10.
ell_grid = np.exp(np.linspace(math.log(0.1), math.log(10.0), 21))
scores = [log_marginal_likelihood(X_hyp, y_hyp, lambda a, b, e=e: rbf(a, b, ell=e), 0.2)
          for e in ell_grid]
totals = np.array([s[0] for s in scores])
fits = np.array([s[1] for s in scores])
penalties = np.array([s[2] for s in scores])
best_ell = float(ell_grid[totals.argmax()])

assert 1.0 < best_ell < 2.5                       # recovers a value near the true 1.5
assert np.all(np.diff(penalties) > 0)             # longer length scale, lighter penalty
assert fits[-1] < fits[totals.argmax()] - 100     # but too long cannot fit the data
assert totals[0] < totals.max() - 20              # and too short is penalized

# Searching length scale and noise together recovers both.
noise_grid = (0.05, 0.1, 0.2, 0.4, 0.8)
_, ell_hat, noise_hat = max(
    (log_marginal_likelihood(X_hyp, y_hyp, lambda a, b, e=e: rbf(a, b, ell=e), s)[0], e, s)
    for e in ell_grid for s in noise_grid)
assert 1.0 < ell_hat < 2.5 and noise_hat == 0.2
```

On this dataset the total is $-42.5$ at $\ell = 0.1$, peaks at $-13.3$ at $\ell = 1.58$ and collapses to $-168$ at $\ell = 10$. The short model fits the points but pays about 39 units of complexity penalty relative to the best one. The long model is the cheapest in complexity and cannot fit the data at all.

## Cost and approximations

Exact GP regression needs the Cholesky factor of an $n \times n$ matrix:

| Step | Time | Memory |
|---|---|---|
| Build and factor $K_y$ (once per hyperparameter setting) | $O(n^3)$ | $O(n^2)$ |
| Predictive mean at one test point | $O(n)$ | |
| Predictive variance at one test point | $O(n^2)$ | |

Hyperparameter fitting repeats the factorization at every optimizer step. In practice, exact GPs are comfortable up to a few thousand points and painful beyond roughly ten thousand: at $n = 50{,}000$ the matrix alone takes 20 GB in double precision. This is the same wall that [kernel SVMs and brute-force k-NN](./svm-and-knn#choosing-among-them) hit, for the same reason: the model is the training set.

Two families of approximation get around it.

**Inducing points (sparse GPs).** Summarize the $n$ training points by $m \ll n$ pseudo-inputs placed where they matter, and route all the information in the data through the function values at those locations. The cost drops to $O(n m^2)$ time and $O(nm)$ memory. Variational versions choose the inducing locations by optimizing a lower bound on the marginal likelihood (the same idea as the [ELBO](../math/bayesian-inference#variational-inference)), and can be trained on minibatches.

**Random Fourier features.** Go back to weight space with a finite feature map built to imitate the kernel. For the RBF kernel, draw $D$ random frequencies $\omega_j \sim \mathcal{N}(0, I/\ell^2)$ and phases $b_j \sim \operatorname{Uniform}(0, 2\pi)$, and set

$$
z(x) = \sqrt{\tfrac{2}{D}}\, \big(\cos(\omega_1^\top x + b_1), \ldots, \cos(\omega_D^\top x + b_D)\big).
$$

Then $z(x)^\top z(x') \approx k(x, x')$, with error shrinking like $1/\sqrt{D}$. Bayesian linear regression on these $D$ features costs $O(nD^2 + D^3)$, linear in $n$.

```python
rng = np.random.default_rng(4)
D, ell_rff = 2000, 0.7
x_rff = rng.uniform(-2, 2, size=(30, 1))
omega = rng.standard_normal((D, 1)) / ell_rff
phase = rng.uniform(0, 2 * math.pi, D)
Z = math.sqrt(2 / D) * np.cos(x_rff @ omega.T + phase)       # 30 x 2000 features
assert np.abs(Z @ Z.T - rbf(x_rff, x_rff, ell=ell_rff)).max() < 0.08
```

All of these trade some accuracy in the error bars for scale, and the error bars are the reason to use a GP, so check them on held-out data.

Why a stationary kernel has a spectrum to sample from is explained in [Fourier analysis and the FFT](../math/fourier-analysis#random-fourier-features); why random projections preserve geometry is proved in [Random projections and the Johnson-Lindenstrauss lemma](./features-and-dimensionality#random-projections-and-the-johnson-lindenstrauss-lemma).

## Classification in one paragraph

For classification, keep a GP prior on a hidden function $f$ and push it through a sigmoid to get a class probability, $P(y = 1 \mid x) = \sigma(f(x))$, exactly as [logistic regression](./linear-models#logistic-regression) does with a linear function. The trouble is that the likelihood is now Bernoulli, not Gaussian. The joint distribution of labels and function values is no longer normal, so the conditioning formula does not apply and the posterior over $f$ has no closed form. Every GP classifier therefore approximates: the Laplace approximation fits a Gaussian at the posterior mode, expectation propagation matches moments, [variational inference](../math/bayesian-inference#variational-inference) optimizes a bound, and MCMC samples. The same is true for any non-Gaussian likelihood, such as counts or heavy-tailed noise.

## Bayesian optimization

### The problem

You want the input that maximizes a function $f$, and:

- each evaluation is **expensive**: hours of training, a wet-lab experiment, a crash-test simulation;
- $f$ is a **black box**: no formula and no gradient, only the ability to ask for $f(x)$ at an $x$ of your choice;
- evaluations may be noisy;
- the input has a modest number of dimensions, typically up to 10 or 20.

[Gradient descent](../math/optimization) is out, because there is no gradient and a few hundred steps would cost months. Grid search and random search ignore everything learned so far. When each evaluation costs hours, spending a second of computation deciding where to evaluate next is an excellent trade.

### Surrogate plus acquisition

Bayesian optimization has two parts.

1. A **surrogate model**: a cheap probabilistic model of $f$ fitted to the evaluations so far. A GP is the standard choice, because it works with a handful of points and gives a mean $\mu(x)$ and standard deviation $\sigma(x)$ everywhere.
2. An **acquisition function** $a(x)$: a formula that scores how useful it would be to evaluate $f$ at $x$, computed from $\mu(x)$ and $\sigma(x)$ only. The next evaluation goes to the $x$ that maximizes it.

The acquisition function has to balance two reasons for trying a point. **Exploitation**: the mean is high there, so it is probably good. **Exploration**: the variance is high there, so it might be much better than we think. This is the same tension as in [multi-armed bandits](../reinforcement-learning/bandits), with a continuum of arms whose rewards are correlated through the kernel.

Let $f^+$ be the best value observed so far, and write $\mu$ and $\sigma$ for the posterior mean and standard deviation at a candidate $x$, so the model believes $f(x) \sim \mathcal{N}(\mu, \sigma^2)$. Let $\Phi$ and $\varphi$ be the standard normal CDF and PDF, and define the standardized gap

$$
z = \frac{\mu - f^+}{\sigma} .
$$

### Probability of improvement

The simplest score is the chance that $x$ beats the incumbent:

$$
a_{\text{PI}}(x) = P\big(f(x) > f^+\big) = \Phi(z).
$$

Its flaw is that it ignores how large the improvement would be. A point right next to the incumbent, with a mean a hair above $f^+$ and a tiny $\sigma$, has a probability of improvement near 1 for a gain near 0. Pure PI therefore crowds its evaluations around the current best and can sit on a local optimum for a long time.

### Expected improvement, derived

Fix that by scoring the size of the gain. Define the **improvement** $I(x) = \max(f(x) - f^+, 0)$: the amount by which $x$ beats the incumbent, or zero if it does not. **Expected improvement** (EI) is its mean under the posterior.

Write $f(x) = \mu + \sigma u$ with $u \sim \mathcal{N}(0, 1)$. The improvement is positive exactly when $u > -z$, and there it equals $\mu - f^+ + \sigma u$. So

$$
\begin{aligned}
a_{\text{EI}}(x) &= \int_{-z}^{\infty} \big(\mu - f^+ + \sigma u\big)\, \varphi(u)\, du \\
&= (\mu - f^+) \int_{-z}^{\infty} \varphi(u)\, du \; + \; \sigma \int_{-z}^{\infty} u\, \varphi(u)\, du .
\end{aligned}
$$

The first integral is $1 - \Phi(-z) = \Phi(z)$ by symmetry. For the second, the normal density satisfies $\varphi'(u) = -u\,\varphi(u)$, so $-\varphi$ is an antiderivative of $u\,\varphi(u)$, and the integral is $\varphi(-z) - 0 = \varphi(z)$. The result:

$$
a_{\text{EI}}(x) = \underbrace{(\mu - f^+)\, \Phi(z)}_{\text{exploitation}} + \underbrace{\sigma\, \varphi(z)}_{\text{exploration}} .
$$

The first term is large where the mean beats the incumbent. The second is large where the uncertainty is large. EI is never negative, grows with both $\mu$ and $\sigma$, and is zero at any point already evaluated without noise (there $\sigma = 0$ and $\mu \le f^+$). It needs no tuning parameter, which is much of why it is the default.

### Upper confidence bound

A third rule is optimism: score each point by a plausible upper limit on its value,

$$
a_{\text{UCB}}(x) = \mu(x) + \kappa\, \sigma(x),
$$

with $\kappa$ around 2 a common choice. This is the [UCB bandit algorithm](../reinforcement-learning/bandits) with the GP posterior supplying the confidence interval. Larger $\kappa$ explores more. A fourth option, **Thompson sampling**, draws one function from the posterior and evaluates at its maximum, which randomizes naturally and suits parallel workers.

<figure>
<svg viewBox="0 0 360 330" width="360" role="img" aria-label="Top panel: a Gaussian process posterior fitted to four evaluations of an unknown function, with a mean curve, a shaded uncertainty band, the true function dashed, and a horizontal line at the best value so far. Bottom panel: the expected improvement curve, which is zero at the evaluated points and peaks in an unexplored gap, where a vertical line marks the next point to evaluate">
  <path d="M20.0 72.6 L22.7 75.4 L25.3 78.5 L28.0 81.9 L30.7 85.5 L33.3 89.4 L36.0 93.4 L38.7 89.4 L41.3 85.5 L44.0 81.8 L46.7 78.4 L49.3 75.3 L52.0 72.6 L54.7 70.1 L57.3 68.0 L60.0 66.2 L62.7 64.7 L65.3 63.6 L68.0 62.8 L70.7 62.3 L73.3 62.1 L76.0 62.2 L78.7 62.6 L81.3 63.2 L84.0 64.2 L86.7 65.3 L89.3 66.8 L92.0 68.5 L94.7 70.5 L97.3 72.7 L100.0 75.2 L102.7 77.9 L105.3 80.9 L108.0 84.2 L110.7 87.6 L113.3 91.4 L116.0 95.3 L118.7 99.4 L121.3 103.6 L124.0 108.0 L126.7 112.4 L129.3 108.7 L132.0 105.1 L134.7 101.6 L137.3 98.4 L140.0 95.4 L142.7 92.8 L145.3 90.5 L148.0 88.6 L150.7 87.1 L153.3 86.1 L156.0 85.6 L158.7 85.5 L161.3 85.9 L164.0 86.8 L166.7 88.1 L169.3 89.9 L172.0 92.2 L174.7 94.9 L177.3 98.0 L180.0 101.5 L182.7 105.4 L185.3 109.5 L188.0 113.9 L190.7 118.5 L193.3 123.3 L196.0 128.2 L198.7 133.1 L201.3 138.0 L204.0 142.8 L206.7 147.6 L209.3 152.1 L212.0 156.3 L214.7 152.1 L217.3 147.5 L220.0 142.8 L222.7 137.9 L225.3 133.0 L228.0 127.9 L230.7 122.9 L233.3 118.0 L236.0 113.2 L238.7 108.5 L241.3 104.0 L244.0 99.7 L246.7 95.6 L249.3 91.8 L252.0 88.2 L254.7 84.9 L257.3 81.9 L260.0 79.2 L262.7 76.7 L265.3 74.5 L268.0 72.6 L270.7 71.0 L273.3 69.7 L276.0 68.7 L278.7 68.0 L281.3 67.6 L284.0 67.6 L286.7 67.9 L289.3 68.5 L292.0 69.6 L294.7 70.9 L297.3 72.7 L300.0 74.7 L302.7 77.2 L305.3 80.0 L308.0 83.1 L310.7 86.4 L313.3 90.1 L316.0 93.9 L318.7 97.9 L321.3 93.8 L324.0 89.9 L326.7 86.1 L329.3 82.6 L332.0 79.4 L334.7 76.5 L337.3 73.8 L340.0 71.5 L340.0 131.0 L337.3 127.2 L334.7 123.2 L332.0 119.1 L329.3 114.9 L326.7 110.6 L324.0 106.3 L321.3 102.1 L318.7 98.0 L316.0 102.2 L313.3 106.5 L310.7 110.9 L308.0 115.3 L305.3 119.7 L302.7 123.9 L300.0 128.1 L297.3 132.2 L294.7 136.1 L292.0 139.8 L289.3 143.3 L286.7 146.7 L284.0 149.9 L281.3 152.9 L278.7 155.7 L276.0 158.4 L273.3 160.9 L270.7 163.3 L268.0 165.5 L265.3 167.6 L262.7 169.6 L260.0 171.4 L257.3 173.1 L254.7 174.6 L252.0 175.9 L249.3 177.0 L246.7 177.9 L244.0 178.4 L241.3 178.7 L238.7 178.7 L236.0 178.3 L233.3 177.5 L230.7 176.3 L228.0 174.6 L225.3 172.6 L222.7 170.1 L220.0 167.2 L217.3 164.0 L214.7 160.3 L212.0 156.4 L209.3 160.3 L206.7 163.9 L204.0 167.2 L201.3 170.0 L198.7 172.4 L196.0 174.4 L193.3 175.9 L190.7 177.0 L188.0 177.7 L185.3 177.9 L182.7 177.7 L180.0 177.1 L177.3 176.2 L174.7 174.9 L172.0 173.3 L169.3 171.4 L166.7 169.2 L164.0 166.8 L161.3 164.0 L158.7 161.1 L156.0 157.9 L153.3 154.5 L150.7 150.9 L148.0 147.1 L145.3 143.1 L142.7 139.0 L140.0 134.7 L137.3 130.4 L134.7 125.9 L132.0 121.4 L129.3 116.9 L126.7 112.5 L124.0 116.2 L121.3 120.0 L118.7 123.7 L116.0 127.4 L113.3 130.8 L110.7 134.1 L108.0 137.1 L105.3 139.9 L102.7 142.3 L100.0 144.4 L97.3 146.2 L94.7 147.5 L92.0 148.5 L89.3 149.1 L86.7 149.3 L84.0 149.1 L81.3 148.5 L78.7 147.6 L76.0 146.2 L73.3 144.5 L70.7 142.3 L68.0 139.9 L65.3 137.1 L62.7 134.0 L60.0 130.6 L57.3 127.0 L54.7 123.1 L52.0 119.1 L49.3 114.9 L46.7 110.6 L44.0 106.2 L41.3 101.9 L38.7 97.6 L36.0 93.5 L33.3 97.7 L30.7 102.0 L28.0 106.4 L25.3 110.7 L22.7 115.1 L20.0 119.4 Z" fill="currentColor" opacity="0.12"/>
  <path d="M20.0 251.7 L22.7 256.9 L25.3 263.3 L28.0 270.8 L30.7 279.4 L33.3 289.2 L36.0 299.9 L38.7 289.0 L41.3 279.1 L44.0 270.3 L46.7 262.6 L49.3 256.1 L52.0 250.8 L54.7 246.5 L57.3 243.3 L60.0 241.0 L62.7 239.7 L65.3 239.1 L68.0 239.3 L70.7 240.2 L73.3 241.6 L76.0 243.6 L78.7 246.0 L81.3 248.9 L84.0 252.1 L86.7 255.7 L89.3 259.6 L92.0 263.8 L94.7 268.3 L97.3 273.0 L100.0 277.8 L102.7 282.6 L105.3 287.3 L108.0 291.6 L110.7 295.3 L113.3 298.0 L116.0 299.5 L118.7 300.0 L121.3 300.0 L124.0 300.0 L126.7 300.0 L129.3 300.0 L132.0 300.0 L134.7 300.0 L137.3 299.8 L140.0 299.3 L142.7 298.4 L145.3 297.2 L148.0 296.0 L150.7 294.9 L153.3 294.1 L156.0 293.7 L158.7 293.6 L161.3 293.9 L164.0 294.5 L166.7 295.3 L169.3 296.2 L172.0 297.2 L174.7 298.1 L177.3 298.8 L180.0 299.3 L182.7 299.7 L185.3 299.9 L188.0 300.0 L190.7 300.0 L193.3 300.0 L196.0 300.0 L198.7 300.0 L201.3 300.0 L204.0 300.0 L206.7 300.0 L209.3 300.0 L212.0 300.0 L214.7 300.0 L217.3 300.0 L220.0 300.0 L222.7 300.0 L225.3 300.0 L228.0 300.0 L230.7 300.0 L233.3 300.0 L236.0 300.0 L238.7 299.8 L241.3 299.6 L244.0 299.0 L246.7 298.2 L249.3 296.9 L252.0 295.2 L254.7 293.1 L257.3 290.6 L260.0 287.8 L262.7 284.7 L265.3 281.5 L268.0 278.1 L270.7 274.8 L273.3 271.6 L276.0 268.7 L278.7 266.0 L281.3 263.9 L284.0 262.2 L286.7 261.2 L289.3 261.0 L292.0 261.5 L294.7 263.0 L297.3 265.4 L300.0 268.8 L302.7 273.1 L305.3 278.4 L308.0 284.4 L310.7 290.8 L313.3 296.7 L316.0 299.9 L318.7 300.0 L321.3 299.9 L324.0 296.4 L326.7 290.0 L329.3 283.0 L332.0 276.3 L334.7 270.3 L337.3 265.1 L340.0 260.7 L340 300 L20 300 Z" fill="currentColor" opacity="0.25"/>
  <g fill="none" stroke="currentColor">
    <path d="M20.0 96.0 L22.7 95.3 L25.3 94.6 L28.0 94.1 L30.7 93.8 L33.3 93.5 L36.0 93.4 L38.7 93.5 L41.3 93.7 L44.0 94.0 L46.7 94.5 L49.3 95.1 L52.0 95.8 L54.7 96.6 L57.3 97.5 L60.0 98.4 L62.7 99.4 L65.3 100.3 L68.0 101.3 L70.7 102.3 L73.3 103.3 L76.0 104.2 L78.7 105.1 L81.3 105.9 L84.0 106.6 L86.7 107.3 L89.3 108.0 L92.0 108.5 L94.7 109.0 L97.3 109.4 L100.0 109.8 L102.7 110.1 L105.3 110.4 L108.0 110.6 L110.7 110.9 L113.3 111.1 L116.0 111.3 L118.7 111.5 L121.3 111.8 L124.0 112.1 L126.7 112.4 L129.3 112.8 L132.0 113.2 L134.7 113.8 L137.3 114.4 L140.0 115.1 L142.7 115.9 L145.3 116.8 L148.0 117.9 L150.7 119.0 L153.3 120.3 L156.0 121.7 L158.7 123.3 L161.3 125.0 L164.0 126.8 L166.7 128.7 L169.3 130.7 L172.0 132.8 L174.7 134.9 L177.3 137.1 L180.0 139.3 L182.7 141.5 L185.3 143.7 L188.0 145.8 L190.7 147.8 L193.3 149.6 L196.0 151.3 L198.7 152.8 L201.3 154.0 L204.0 155.0 L206.7 155.7 L209.3 156.2 L212.0 156.3 L214.7 156.2 L217.3 155.8 L220.0 155.0 L222.7 154.0 L225.3 152.8 L228.0 151.3 L230.7 149.6 L233.3 147.7 L236.0 145.7 L238.7 143.6 L241.3 141.3 L244.0 139.0 L246.7 136.7 L249.3 134.4 L252.0 132.0 L254.7 129.7 L257.3 127.5 L260.0 125.3 L262.7 123.1 L265.3 121.1 L268.0 119.1 L270.7 117.2 L273.3 115.3 L276.0 113.6 L278.7 111.9 L281.3 110.3 L284.0 108.7 L286.7 107.3 L289.3 105.9 L292.0 104.7 L294.7 103.5 L297.3 102.4 L300.0 101.4 L302.7 100.6 L305.3 99.8 L308.0 99.2 L310.7 98.7 L313.3 98.3 L316.0 98.1 L318.7 97.9 L321.3 98.0 L324.0 98.1 L326.7 98.4 L329.3 98.8 L332.0 99.3 L334.7 99.8 L337.3 100.5 L340.0 101.2" stroke-width="2"/>
    <path d="M20.0 110.0 L22.7 107.1 L25.3 104.3 L28.0 101.5 L30.7 98.7 L33.3 96.0 L36.0 93.4 L38.7 90.9 L41.3 88.5 L44.0 86.3 L46.7 84.2 L49.3 82.2 L52.0 80.4 L54.7 78.8 L57.3 77.4 L60.0 76.2 L62.7 75.1 L65.3 74.3 L68.0 73.8 L70.7 73.4 L73.3 73.3 L76.0 73.4 L78.7 73.7 L81.3 74.3 L84.0 75.1 L86.7 76.1 L89.3 77.3 L92.0 78.8 L94.7 80.4 L97.3 82.3 L100.0 84.3 L102.7 86.5 L105.3 88.9 L108.0 91.5 L110.7 94.1 L113.3 97.0 L116.0 99.9 L118.7 102.9 L121.3 106.0 L124.0 109.2 L126.7 112.4 L129.3 115.7 L132.0 118.9 L134.7 122.2 L137.3 125.5 L140.0 128.7 L142.7 131.8 L145.3 134.9 L148.0 137.9 L150.7 140.8 L153.3 143.6 L156.0 146.3 L158.7 148.8 L161.3 151.1 L164.0 153.3 L166.7 155.3 L169.3 157.1 L172.0 158.7 L174.7 160.1 L177.3 161.3 L180.0 162.3 L182.7 163.0 L185.3 163.5 L188.0 163.8 L190.7 163.8 L193.3 163.7 L196.0 163.3 L198.7 162.6 L201.3 161.8 L204.0 160.7 L206.7 159.5 L209.3 158.0 L212.0 156.3 L214.7 154.5 L217.3 152.5 L220.0 150.4 L222.7 148.0 L225.3 145.6 L228.0 143.0 L230.7 140.2 L233.3 137.2 L236.0 133.9 L238.7 130.2 L241.3 125.9 L244.0 121.0 L246.7 115.2 L249.3 108.8 L252.0 101.7 L254.7 94.3 L257.3 87.1 L260.0 80.7 L262.7 75.7 L265.3 72.4 L268.0 71.1 L270.7 71.6 L273.3 73.4 L276.0 76.2 L278.7 79.3 L281.3 82.2 L284.0 84.7 L286.7 86.6 L289.3 87.9 L292.0 88.8 L294.7 89.4 L297.3 89.8 L300.0 90.3 L302.7 90.8 L305.3 91.5 L308.0 92.4 L310.7 93.5 L313.3 94.8 L316.0 96.2 L318.7 97.9 L321.3 99.8 L324.0 101.9 L326.7 104.2 L329.3 106.6 L332.0 109.2 L334.7 111.9 L337.3 114.7 L340.0 117.7" stroke-width="1" stroke-dasharray="3 3" opacity="0.6"/>
    <path d="M20 93.4 L340 93.4" stroke-width="1" stroke-dasharray="8 4"/>
    <path d="M20.0 251.7 L22.7 256.9 L25.3 263.3 L28.0 270.8 L30.7 279.4 L33.3 289.2 L36.0 299.9 L38.7 289.0 L41.3 279.1 L44.0 270.3 L46.7 262.6 L49.3 256.1 L52.0 250.8 L54.7 246.5 L57.3 243.3 L60.0 241.0 L62.7 239.7 L65.3 239.1 L68.0 239.3 L70.7 240.2 L73.3 241.6 L76.0 243.6 L78.7 246.0 L81.3 248.9 L84.0 252.1 L86.7 255.7 L89.3 259.6 L92.0 263.8 L94.7 268.3 L97.3 273.0 L100.0 277.8 L102.7 282.6 L105.3 287.3 L108.0 291.6 L110.7 295.3 L113.3 298.0 L116.0 299.5 L118.7 300.0 L121.3 300.0 L124.0 300.0 L126.7 300.0 L129.3 300.0 L132.0 300.0 L134.7 300.0 L137.3 299.8 L140.0 299.3 L142.7 298.4 L145.3 297.2 L148.0 296.0 L150.7 294.9 L153.3 294.1 L156.0 293.7 L158.7 293.6 L161.3 293.9 L164.0 294.5 L166.7 295.3 L169.3 296.2 L172.0 297.2 L174.7 298.1 L177.3 298.8 L180.0 299.3 L182.7 299.7 L185.3 299.9 L188.0 300.0 L190.7 300.0 L193.3 300.0 L196.0 300.0 L198.7 300.0 L201.3 300.0 L204.0 300.0 L206.7 300.0 L209.3 300.0 L212.0 300.0 L214.7 300.0 L217.3 300.0 L220.0 300.0 L222.7 300.0 L225.3 300.0 L228.0 300.0 L230.7 300.0 L233.3 300.0 L236.0 300.0 L238.7 299.8 L241.3 299.6 L244.0 299.0 L246.7 298.2 L249.3 296.9 L252.0 295.2 L254.7 293.1 L257.3 290.6 L260.0 287.8 L262.7 284.7 L265.3 281.5 L268.0 278.1 L270.7 274.8 L273.3 271.6 L276.0 268.7 L278.7 266.0 L281.3 263.9 L284.0 262.2 L286.7 261.2 L289.3 261.0 L292.0 261.5 L294.7 263.0 L297.3 265.4 L300.0 268.8 L302.7 273.1 L305.3 278.4 L308.0 284.4 L310.7 290.8 L313.3 296.7 L316.0 299.9 L318.7 300.0 L321.3 299.9 L324.0 296.4 L326.7 290.0 L329.3 283.0 L332.0 276.3 L334.7 270.3 L337.3 265.1 L340.0 260.7" stroke-width="1.5"/>
    <path d="M20 300 L340 300" stroke-width="1"/>
    <path d="M65.3 28 L65.3 300" stroke-width="1" stroke-dasharray="2 3"/>
  </g>
  <g fill="currentColor">
    <circle cx="36.0" cy="93.4" r="4"/>
    <circle cx="126.7" cy="112.4" r="4"/>
    <circle cx="212.0" cy="156.3" r="4"/>
    <circle cx="318.7" cy="97.9" r="4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="24" y="14">Posterior (solid), truth (dotted)</text>
    <text x="336" y="65.4" text-anchor="end">best so far (dashed)</text>
    <text x="336" y="222" text-anchor="end">Expected improvement</text>
    <text x="65.3" y="318" text-anchor="middle">next x</text>
  </g>
</svg>
<figcaption>One step of Bayesian optimization. Expected improvement is zero at evaluated points and peaks where a high mean and a wide band combine. Here it chooses the gap beside the best point, not the still-undiscovered spike on the right, which later steps find by exploring.</figcaption>
</figure>

```python
def norm_pdf(z):
    return math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)


def norm_cdf(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def prob_improvement(mu, sigma, best):
    if sigma < 1e-12:
        return float(mu > best)
    return norm_cdf((mu - best) / sigma)


def expected_improvement(mu, sigma, best):
    if sigma < 1e-12:
        return max(mu - best, 0.0)
    z = (mu - best) / sigma
    return (mu - best) * norm_cdf(z) + sigma * norm_pdf(z)


def upper_confidence_bound(mu, sigma, best=None, kappa=2.0):
    return mu + kappa * sigma


assert abs(norm_cdf(1.96) - 0.975) < 1e-4 and abs(norm_cdf(0.0) - 0.5) < 1e-12

# Closed forms against brute-force simulation: f ~ N(0.3, 0.8^2), incumbent 0.5.
sims = 0.3 + 0.8 * np.random.default_rng(5).standard_normal(2_000_000)
assert abs(np.maximum(sims - 0.5, 0).mean() - expected_improvement(0.3, 0.8, 0.5)) < 2e-3
assert abs((sims > 0.5).mean() - prob_improvement(0.3, 0.8, 0.5)) < 2e-3

# EI rewards uncertainty: same mean below the incumbent, wider sigma, higher EI.
assert expected_improvement(0.3, 1.6, 0.5) > expected_improvement(0.3, 0.8, 0.5) > 0
# PI prefers a near-certain tiny gain; EI prefers a likely large one.
assert prob_improvement(0.51, 0.01, 0.5) > prob_improvement(0.6, 0.5, 0.5)
assert expected_improvement(0.51, 0.01, 0.5) < expected_improvement(0.6, 0.5, 0.5)
```

### The loop

```text
evaluate f at a few initial points (random or space-filling)
repeat until the budget is spent:
    fit the GP to all (x, y) pairs so far      (refit hyperparameters too)
    find the x that maximizes the acquisition function
    evaluate y = f(x) and add the pair to the data
return the best x seen
```

Maximizing the acquisition is itself an optimization problem, but a cheap one: $a(x)$ costs microseconds and has gradients, so a dense grid in one dimension or multi-start gradient ascent in several is enough.

The test function below has a broad hill near $x = 0.5$ (height $0.90$) and a taller, narrow spike near $x = 2.33$ (height $0.95$). The hill is easy to find and tempting to settle on. Each method gets 15 evaluations.

```python
def bumpy(x):
    """Broad hill near 0.5, narrow taller spike near 2.33. Domain [0, 3]."""
    return math.sin(3 * x) + 0.8 * math.exp(-((x - 2.3) / 0.15) ** 2) - 0.2 * x


def bayes_opt(f, lo, hi, n_init, n_iter, rng, acquisition, ell=0.2):
    """Maximize f on [lo, hi]. Returns all evaluated inputs and values."""
    candidates = np.linspace(lo, hi, 301)
    xs = list(rng.uniform(lo, hi, n_init))
    ys = [f(x) for x in xs]
    for _ in range(n_iter):
        y = np.array(ys)
        y_std = (y - y.mean()) / (y.std() if y.std() > 0 else 1.0)   # zero-mean prior
        mu, cov = gp_posterior(np.array(xs), y_std, candidates,
                               lambda a, b: rbf(a, b, ell=ell), noise=1e-3)
        sigma = np.sqrt(np.maximum(np.diag(cov), 0.0))
        scores = [acquisition(m, s, y_std.max()) for m, s in zip(mu, sigma)]
        x_next = float(candidates[int(np.argmax(scores))])
        xs.append(x_next)
        ys.append(f(x_next))
    return np.array(xs), np.array(ys)


dense = np.linspace(0, 3, 3001)
true_max = max(bumpy(x) for x in dense)
assert abs(true_max - 0.952) < 1e-3


def mean_regret(acquisition, seeds=20, budget=15):
    """Average gap between the true maximum and the best value found."""
    gaps = []
    for seed in range(seeds):
        _, ys = bayes_opt(bumpy, 0, 3, 3, budget - 3, np.random.default_rng(seed), acquisition)
        gaps.append(true_max - ys.max())
    return float(np.mean(gaps)), gaps


random_gaps = [true_max - max(bumpy(x) for x in np.random.default_rng(1000 + seed).uniform(0, 3, 15))
               for seed in range(20)]
ei_regret, ei_gaps = mean_regret(expected_improvement)
ucb_regret, _ = mean_regret(upper_confidence_bound)
pi_regret, _ = mean_regret(prob_improvement)

# Same budget of 15 evaluations, 20 independent runs each.
assert ei_regret < 0.25 * np.mean(random_gaps)
assert ucb_regret < 0.25 * np.mean(random_gaps)
assert sum(g < 0.01 for g in ei_gaps) >= 15            # EI finds the spike in most runs
assert sum(g < 0.01 for g in random_gaps) <= 5         # random search rarely does
assert pi_regret > ei_regret                           # pure PI gets stuck more often
```

In these 20 runs, random search ends on average $0.09$ below the true maximum, which is worse than simply sitting on top of the wrong hill ($0.05$ below). EI and UCB end about $0.01$ below, having located the spike in most runs. Pure probability of improvement lands in between: it finds the hill quickly and then spends its budget polishing it. The loop here keeps the length scale fixed to stay short; a real implementation refits the kernel hyperparameters by marginal likelihood after every evaluation.

### Practical issues

- **Noise.** With noisy evaluations the "best value so far" may be a lucky draw. Use the best posterior mean as the incumbent, give the GP a noise term, and expect to re-evaluate promising points.
- **Parallel batches.** With 8 machines you want 8 points at once, and the top 8 maximizers of EI are nearly the same point. Common fixes: pick a point, pretend its result came back equal to the model's prediction, refit and pick the next (so the variance there collapses and the next pick goes elsewhere), or use Thompson sampling with one posterior draw per worker.
- **High dimensions.** With a distance-based kernel, filling a 50-dimensional space well enough to learn length scales takes more evaluations than anyone has, by the same [curse of dimensionality](./svm-and-knn#the-curse-of-dimensionality) that hurts k-NN. Beyond about 20 dimensions, plain GP-based optimization loses its edge unless the function has exploitable structure, such as only a few dimensions mattering or the effect being additive across groups of inputs.
- **Categorical and conditional parameters.** "Optimizer is Adam or SGD, and momentum exists only for SGD" has no natural distance. One-hot encodings with specialized kernels work for small cases. Surrogates built from random forests or density estimates over good and bad trials handle such spaces more naturally, and several popular hyperparameter libraries use them in place of a GP.
- **Scaling.** Search learning rates and regularization strengths on a log scale, so that one length scale can describe the whole range, and standardize the targets, as the code above does.

**When something simpler is better.** If evaluations are cheap, or you can run hundreds in parallel, random search gets most of the benefit with none of the machinery, and it has no model to mis-specify. If a cheap, rough version of the evaluation exists (a few epochs of training, a subset of the data), **successive halving** often beats modeling: start many configurations on a small budget, keep the best half, double the budget and repeat. Hyperband runs several rounds of this with different starting budgets. The two ideas combine well: a model proposes the configurations, and early stopping prunes them.

### Hyperparameter tuning

The best-known use is tuning machine learning models. The input $x$ is a vector of hyperparameters (learning rate, weight decay, depth, dropout), and $f(x)$ is the validation score after training with them. One evaluation is a full training run, which is the expensive black box the method was designed for. The advice in [Hyperparameter tuning](../deep-learning/training-and-debugging#hyperparameter-tuning) still applies on top: log scales, seeds to measure noise, and a held-out test set that the search never sees. An optimizer that runs 200 trials against one validation set will overfit that set a little, exactly as a human would (see [cross-validation](./evaluation-metrics#cross-validation)).

## GPs, neural networks and deep ensembles

A GP gives an exact posterior in closed form but only for a fixed kernel and a few thousand points. A network learns its own features and scales to billions of examples but is a point estimate.

The GP's error bars are only as good as its kernel. An RBF kernel on raw pixels says two images are similar when their pixel values are close, which is a poor notion of similarity, so the uncertainty is formally exact and practically useless. Networks learn the representation, but a single trained network gives no measure of what it does not know and can be [confidently wrong away from its training data](../math/bayesian-inference#where-this-shows-up-in-ml).

**Deep ensembles** are the most widely used remedy. Train several copies of the same network from different random initializations, average their predictions, and read their disagreement as uncertainty. Where the training data constrain the function, the copies agree. Away from it, nothing forces agreement and they spread out, which mimics the GP band widening far from data. It costs several training runs and has no guarantee, but it works on large problems where a GP cannot run.

The two worlds also meet. A neural network with random weights, in the limit of infinitely wide layers, is a Gaussian process with a kernel determined by the architecture. And **deep kernel learning** puts a GP on top of a network's learned features, so that the network supplies the notion of similarity and the GP supplies the error bars.

Ensembles and conformal prediction, which gives coverage guarantees for any model, are in [Robustness and uncertainty](./robustness-and-uncertainty#conformal-prediction).

## Common traps

- **"A GP assumes the data are Gaussian."** It assumes the function values are jointly Gaussian under the prior and, for exact regression, that the noise is Gaussian. The inputs can have any distribution, and the fitted function can have any shape the kernel allows.
- **Treating the error bars as truth.** They are conditional on the kernel and its hyperparameters. With a length scale that is too long, the band is narrow and wrong. Check calibration on held-out points.
- **Expecting extrapolation.** With a stationary kernel the prediction returns to the prior mean a few length scales beyond the data. A trend continues only if the kernel or mean function contains one.
- **Inverting the kernel matrix.** Use a Cholesky factorization and triangular solves. If Cholesky fails, add jitter, and check for duplicate inputs, which make two rows identical.
- **Forgetting to scale.** One length scale shared across inputs in different units (years and dollars) is meaningless. Standardize inputs or use one length scale per dimension, and center the targets when using a zero mean.
- **Reading zero noise as safe.** Setting $\sigma_n = 0$ on data that do have noise forces the curve through every point, which drives the fitted length scale down and produces wild swings between points.
- **Trusting one marginal-likelihood optimum.** The surface has several local maxima. Restart the optimizer and look at the fit.
- **Using Bayesian optimization on cheap functions.** If an evaluation takes milliseconds, the surrogate is the bottleneck. Use random search or a conventional optimizer.

## Explain it simply

**Gaussian process.** You are hiking a long trail with a thermometer and can only stop to measure the temperature at a few places. You want to guess the temperature everywhere else. Right next to a place you measured, you are nearly certain. A little further along, you are fairly confident, because temperature does not jump around. Miles from any measurement you have no idea beyond "typical for this region". A Gaussian process is that reasoning done with arithmetic. You tell it one thing up front, how quickly temperature tends to change as you walk (the length scale), and it draws the best-guess curve through your measurements with a band around it that is thin near measurements and fat in the gaps. Instead of committing to one curve, it remembers all the curves that fit what you measured.

**Bayesian optimization.** Now suppose each measurement is a test well for oil and costs a million dollars. You cannot drill everywhere, so after each well you redraw your map of guesses and ask where the next well is most likely to beat your best one. Two kinds of places look attractive: spots near a good well, where the guess is high, and blank areas of the map, where you know so little that something great might be hiding. Expected improvement is a formula that weighs the two and names one spot. You drill there, update the map, and repeat. You find good oil with a dozen wells where drilling at random would need a hundred.

## Practice questions

1. State the definition of a Gaussian process. Why is it enough to describe only finite sets of function values?
2. In Bayesian linear regression with features $\phi(x)$ and prior $w \sim \mathcal{N}(0, \Sigma_p)$, what is the covariance between $f(x)$ and $f(x')$? When would you compute predictions in weight space and when in function space?
3. What do the length scale and signal variance of an RBF kernel control? Describe what happens to sample functions when each is doubled.
4. Why must a kernel matrix be positive semidefinite? Why are the sum and the product of two kernels useful, and what does each express?
5. With an RBF kernel ($\ell = 1$, $\sigma_f = 1$, no noise) and a single observation $y_1 = 3$ at $x_1 = 0$, compute the posterior mean and variance at $x_* = 2$.
6. Write the log marginal likelihood of a GP and explain its two main terms. Why does a very short length scale not win, even though it fits the training data best?
7. What are the time and memory costs of exact GP regression, and where do they come from? Name two approximations and the idea behind each.
8. Define expected improvement and give its closed form. What is the weakness of probability of improvement that it fixes?
9. A point has posterior mean $\mu = 1.0$ and standard deviation $\sigma = 0.5$, and the best value so far is $f^+ = 1.2$. Compute $z$, the probability of improvement and the expected improvement, using $\Phi(-0.4) = 0.345$ and $\varphi(0.4) = 0.368$.
10. You have 16 GPUs, a training run takes 20 minutes, and you want to tune 30 hyperparameters, several of them categorical. Is GP-based Bayesian optimization a good choice? What would you use?

::: details Answers
1. A collection of random variables $f(x)$, indexed by inputs, such that any finite subset has a joint normal distribution. It is fixed by a mean function and a kernel. Finite sets are enough because any computation involves only finitely many training and test inputs, and marginalizing a normal just drops rows and columns, so the distributions for different finite sets never contradict each other.
2. $\phi(x)^\top \Sigma_p\, \phi(x')$, which is the kernel. Weight space costs a solve in the number of features, function space a solve in the number of data points, and they give identical predictions. Use weight space when features are few, function space when features are many or infinite (as with the RBF kernel).
3. The length scale sets how far apart two inputs must be before their function values decorrelate, so it controls how fast the function wiggles. The signal variance is the prior variance at each point, the vertical scale. Doubling $\ell$ stretches samples horizontally (half as many wiggles). Doubling $\sigma_f^2$ multiplies their amplitude by $\sqrt{2}$.
4. The variance of any weighted sum $\sum_i c_i f(x_i)$ is $c^\top K c$, and a variance cannot be negative. A sum of kernels models a function that is a sum of independent components (trend plus seasonality). A product is high only when both kernels are, so it expresses "similar in both senses" (a periodic pattern that slowly drifts).
5. $k(2, 0) = e^{-4/2} = 0.135$. Mean $= 0.135 \times 3 = 0.41$. Variance $= 1 - 0.135^2 = 0.982$. Two length scales away, the observation barely matters.
6. $\log p(y \mid X, \theta) = -\frac12 y^\top K_y^{-1} y - \frac12 \log \det K_y - \frac n2 \log 2\pi$. The first term rewards hyperparameters under which the observed targets are typical of the prior. The second penalizes models that spread probability over many possible datasets. A very short length scale makes function values nearly independent, so the model can explain anything, $\det K_y$ is large, and the penalty outweighs the better fit.
7. $O(n^3)$ time and $O(n^2)$ memory, from storing and factoring the $n \times n$ kernel matrix. Inducing points summarize the data through $m \ll n$ pseudo-inputs for $O(nm^2)$ time. Random Fourier features replace the kernel with a dot product of $D$ random cosine features and run Bayesian linear regression in $O(nD^2 + D^3)$.
8. $E[\max(f(x) - f^+, 0)]$ under the posterior, equal to $(\mu - f^+)\Phi(z) + \sigma\varphi(z)$ with $z = (\mu - f^+)/\sigma$. Probability of improvement ignores the size of the gain, so it favors near-certain negligible improvements next to the incumbent and under-explores. EI weights the probability by the amount.
9. $z = (1.0 - 1.2)/0.5 = -0.4$. PI $= \Phi(-0.4) = 0.345$. EI $= (-0.2)(0.345) + (0.5)(0.368) = -0.069 + 0.184 = 0.115$. The mean is below the incumbent, yet the expected improvement is clearly positive because of the uncertainty.
10. A poor fit. Thirty dimensions with categorical choices is beyond where a distance-based GP models well, evaluations are fairly cheap, and 16 parallel workers reduce the value of careful sequential choices. Random search with successive halving or Hyperband (stop bad runs after a few minutes), possibly guided by a tree-based surrogate, is the better choice.
:::

## Further reading

- Carl Edward Rasmussen and Christopher K. I. Williams, [Gaussian Processes for Machine Learning](https://gaussianprocess.org/gpml/) (MIT Press, 2006), free online. Chapter 2 is regression in both the weight-space and function-space views, Chapter 4 covers kernels, Chapter 5 the marginal likelihood, Chapter 8 approximations.
- Jochen Görtler, Rebecca Kehlbeck and Oliver Deussen, [A Visual Exploration of Gaussian Processes](https://distill.pub/2019/visual-exploration-gaussian-processes/) (Distill, 2019): interactive figures for conditioning and for combining kernels.
- David Duvenaud, [The Kernel Cookbook](https://www.cs.toronto.edu/~duvenaud/cookbook/): short practical advice on choosing and combining covariance functions.
- Peter I. Frazier, [A Tutorial on Bayesian Optimization](https://arxiv.org/pdf/1807.02811) (arXiv, 2018): acquisition functions, noise, parallel evaluation and other extensions.
- Jasper Snoek, Hugo Larochelle and Ryan P. Adams, [Practical Bayesian Optimization of Machine Learning Algorithms](https://arxiv.org/abs/1206.2944) (NeurIPS, 2012): an influential early paper on GP-based hyperparameter tuning.
- Ali Rahimi and Benjamin Recht, [Random Features for Large-Scale Kernel Machines](https://papers.nips.cc/paper/3182-random-features-for-large-scale-kernel-machines) (NeurIPS, 2007): the random Fourier feature construction.
- Lisha Li, Kevin Jamieson, Giulia DeSalvo, Afshin Rostamizadeh and Ameet Talwalkar, [Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization](https://jmlr.org/papers/v18/16-558.html) (JMLR, 2018): successive halving with early stopping, the main alternative to model-based search.
- Balaji Lakshminarayanan, Alexander Pritzel and Charles Blundell, [Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles](https://proceedings.neurips.cc/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html) (NeurIPS, 2017).
