---
title: "Notation"
description: "The mathematical symbols used across the book, what each one means, and the chapter that introduces it."
---

# Notation

The symbols this book uses, grouped by subject, with the chapter that introduces each one. Chapters define their own symbols where they first appear; this page is for looking one up when you meet it out of context. For terms in words, see the [Glossary](./glossary).

## Sets, logic and counting

| Symbol | Meaning | Introduced in |
|---|---|---|
| $x \in S$, $A \subseteq B$ | $x$ is an element of $S$; every element of $A$ is in $B$ | [Discrete math and proofs](./math/discrete-math) |
| $A \cup B$, $A \cap B$, $A \setminus B$ | union, intersection, difference | [Discrete math and proofs](./math/discrete-math) |
| $\lvert S \rvert$ | number of elements of $S$ | [Discrete math and proofs](./math/discrete-math) |
| $\forall$, $\exists$ | for all, there exists | [Discrete math and proofs](./math/discrete-math) |
| $p \Rightarrow q$, $p \Leftrightarrow q$ | implies; if and only if | [Discrete math and proofs](./math/discrete-math) |
| $\binom{n}{k}$, $n!$ | ways to choose $k$ of $n$; factorial | [Discrete math and proofs](./math/discrete-math) |
| $a \bmod m$, $a \equiv b \pmod m$ | remainder; same remainder modulo $m$ | [Discrete math and proofs](./math/discrete-math) |
| $\lfloor x \rfloor$, $\lceil x \rceil$ | round down, round up | [Discrete math and proofs](./math/discrete-math) |
| $\sum_{i=1}^{n}$, $\prod_{i=1}^{n}$ | sum and product over $i$ | [Discrete math and proofs](./math/discrete-math) |

## Growth of functions

| Symbol | Meaning | Introduced in |
|---|---|---|
| $O(f)$ | grows no faster than $f$, up to a constant | [Big-O and complexity analysis](./dsa/big-o) |
| $\Omega(f)$, $\Theta(f)$ | grows at least as fast as $f$; same rate as $f$ | [Big-O and complexity analysis](./dsa/big-o) |
| $\log n$ | logarithm, base 2 unless stated; $\ln$ is base $e$ | [Big-O and complexity analysis](./dsa/big-o) |

## Probability and statistics

| Symbol | Meaning | Introduced in |
|---|---|---|
| $P(A)$, $P(A \mid B)$ | probability of $A$; probability of $A$ given $B$ | [Probability](./math/probability) |
| $\mathbb{E}[X]$, $\operatorname{Var}(X)$ | expected value and variance of $X$ | [Probability](./math/probability) |
| $\operatorname{Cov}(X, Y)$, $\rho$ | covariance; correlation | [Probability](./math/probability) |
| $X \sim \mathcal{N}(\mu, \sigma^2)$ | $X$ is normally distributed with mean $\mu$ and variance $\sigma^2$ | [Probability distributions](./math/distributions) |
| $p(x)$, $F(x)$ | density or mass function; cumulative distribution function | [Probability distributions](./math/distributions) |
| $\hat{\theta}$ | an estimate of the unknown $\theta$ computed from data | [Statistics](./math/statistics) |
| $\bar{x}$, $s^2$ | sample mean and sample variance | [Statistics](./math/statistics) |
| $H_0$, $\alpha$ | null hypothesis; significance level | [Statistics](./math/statistics) |
| $p(\theta \mid D) \propto p(D \mid \theta)\, p(\theta)$ | posterior is proportional to likelihood times prior | [Bayesian inference, Markov chains and MCMC](./math/bayesian-inference) |

## Linear algebra

| Symbol | Meaning | Introduced in |
|---|---|---|
| $\mathbf{x}$, $A$ | a vector (lowercase) and a matrix (uppercase) | [Linear algebra for ML](./math/linear-algebra) |
| $A^\top$, $A^{-1}$ | transpose; inverse | [Linear algebra for ML](./math/linear-algebra) |
| $\mathbf{x}^\top \mathbf{y}$, $\langle \mathbf{x}, \mathbf{y} \rangle$ | dot product | [Linear algebra for ML](./math/linear-algebra) |
| $\lVert \mathbf{x} \rVert_2$, $\lVert \mathbf{x} \rVert_1$ | Euclidean length; sum of absolute values | [Linear algebra for ML](./math/linear-algebra) |
| $\lambda$, $\sigma_i$ | an eigenvalue; the $i$-th singular value | [Linear algebra for ML](./math/linear-algebra) |
| $A = U \Sigma V^\top$ | singular value decomposition | [Linear algebra for ML](./math/linear-algebra) |
| $I$, $\det A$, $\operatorname{tr} A$ | identity matrix; determinant; trace | [Linear algebra for ML](./math/linear-algebra) |
| $\mathbb{R}^{m \times n}$ | real matrices with $m$ rows and $n$ columns | [Linear algebra for ML](./math/linear-algebra) |

## Calculus and optimization

| Symbol | Meaning | Introduced in |
|---|---|---|
| $\frac{df}{dx}$, $\frac{\partial f}{\partial x_i}$ | derivative; partial derivative | [Calculus for ML](./math/calculus) |
| $\nabla f$ | gradient: the vector of partial derivatives | [Calculus for ML](./math/calculus) |
| $J$, $H$ | Jacobian; Hessian | [Calculus for ML](./math/calculus) |
| $\arg\min_x f(x)$ | the $x$ that makes $f$ smallest | [Optimization basics](./math/optimization) |
| $\eta$ | learning rate (step size) | [Optimization basics](./math/optimization) |
| $\mathcal{L}(x, \lambda)$ | Lagrangian with multipliers $\lambda$ | [Constrained optimization and duality](./math/constrained-optimization) |

## Information theory

| Symbol | Meaning | Introduced in |
|---|---|---|
| $H(p)$ | entropy of the distribution $p$ | [Information theory basics](./math/information-theory) |
| $H(p, q)$ | cross-entropy of $q$ measured against $p$ | [Information theory basics](./math/information-theory) |
| $D_{\mathrm{KL}}(p \,\Vert\, q)$ | KL divergence from $q$ to $p$ | [Information theory basics](./math/information-theory) |
| $I(X; Y)$ | mutual information | [Information theory basics](./math/information-theory) |

## Machine learning

| Symbol | Meaning | Introduced in |
|---|---|---|
| $\mathbf{x}$, $y$, $\hat{y}$ | input features; true label; prediction | [Supervised learning, bias-variance and regularization](./ml/supervised-learning) |
| $\mathbf{w}$, $b$, $\theta$ | weights; bias; all parameters together | [Linear and logistic regression](./ml/linear-models) |
| $L(\theta)$ | loss as a function of the parameters | [Supervised learning, bias-variance and regularization](./ml/supervised-learning) |
| $\sigma(z)$ | sigmoid, $1 / (1 + e^{-z})$ | [Linear and logistic regression](./ml/linear-models) |
| $\operatorname{softmax}(\mathbf{z})$ | turns scores into probabilities that sum to 1 | [Neural networks and backpropagation](./deep-learning/backpropagation) |
| $K(\mathbf{x}, \mathbf{x}')$ | kernel: a similarity that acts as a dot product in a feature space | [SVMs and k-nearest neighbors](./ml/svm-and-knn) |

## Reinforcement learning

| Symbol | Meaning | Introduced in |
|---|---|---|
| $s$, $a$, $r$ | state, action, reward | [Markov decision processes](./reinforcement-learning/mdps) |
| $\pi(a \mid s)$ | policy: probability of action $a$ in state $s$ | [Markov decision processes](./reinforcement-learning/mdps) |
| $\gamma$ | discount factor | [Markov decision processes](./reinforcement-learning/mdps) |
| $G_t$ | return: discounted sum of rewards from time $t$ | [Markov decision processes](./reinforcement-learning/mdps) |
| $V^\pi(s)$, $Q^\pi(s, a)$ | value of a state; value of an action in a state | [Markov decision processes](./reinforcement-learning/mdps) |
| $A(s, a)$ | advantage: $Q(s, a) - V(s)$ | [Actor-critic methods and PPO](./reinforcement-learning/actor-critic-and-ppo) |

## Transformers

| Symbol | Meaning | Introduced in |
|---|---|---|
| $d$ or $d_{\text{model}}$ | width of the residual stream | [Transformers in detail](./llms/transformers) |
| $Q$, $K$, $V$ | query, key and value matrices in attention | [Transformers in detail](./llms/transformers) |
| $h$, $L$ | number of attention heads; number of layers | [Transformers in detail](./llms/transformers) |
| $T$ | temperature in sampling, or sequence length, depending on context | [Inference](./llms/inference) |
