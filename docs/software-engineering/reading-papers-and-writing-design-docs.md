---
title: "Reading papers and writing design docs"
description: "How to read research papers critically, judge their evidence, keep notes that last, and write design docs and decision records that busy people can act on."
---

# Reading papers and writing design docs

Reading a research paper well means finding its claim, weighing its evidence and keeping what survives. Writing a **design doc** means arguing on paper for how something should be built, and why, before it is built. This chapter teaches both as procedures you can follow, because they are how you keep learning after a textbook ends and how you make your own thinking usable by other people.

## Where this fits

Every chapter in this book is a digest of work that first appeared somewhere else: a paper, a standard, a design document inside a company. A book can only take you to the date it was written. After that, new knowledge arrives in primary sources. The first half of this chapter is about reading them: quickly enough to keep up, and critically enough not to be fooled.

The second half runs the same skill in reverse. When you propose a design, you are the author, and your colleagues (and increasingly your coding agents) are the skeptical readers. [Writing specifications](./specifications) covered the document that says exactly *what* to build. A design doc comes before it and argues for *how* and *why*: which approach, which alternatives were rejected, what could go wrong. [Code review and reading large codebases](./code-review-and-reading-code) covered reading and judging code. This chapter covers reading and judging arguments, then writing ones that hold up.

The evidence half leans on [Statistics](../math/statistics) for noise and significance, [Evals for AI systems](./evals) for reading scores, and [Evaluation metrics](../ml/evaluation-metrics) for what the numbers in a results table mean. The study loop in [How to use this book](../how-to-use) is the same method applied to papers here.

## What a paper is, and is not

A research paper is **an argument for a claim**, written to convince reviewers that the claim is new, true and important. It is not a tutorial, not a neutral report of everything the authors tried, and not a product manual. Three consequences follow.

**It shows what worked.** The four ideas that failed before this one, the datasets where the method did nothing, and the settings that made it unstable are mostly absent. Nobody is lying. A paper has a page limit and one story to tell, and reviewers reward clean stories.

**The incentives point one way.** Acceptance is easier with a bold number in a results table and a confident abstract. The proposed method received months of the authors' attention, and the methods it is compared against received what was left. Zachary Lipton and Jacob Steinhardt's essay "Troubling Trends in Machine Learning Scholarship" names recurring results of these pressures, including gains credited to a new architecture when tuning produced them, and mathematics included to impress more than to clarify.

**It is written for insiders.** The authors assume you know the last five years of their subfield. Much of the difficulty of a paper is missing background, not difficulty of the idea, and that is fixable.

None of this makes papers untrustworthy. Read one as you would a well-prepared pitch: assume good faith, and check the numbers yourself.

### The anatomy, and where the information is

| Section | What it is for | How to read it |
|---|---|---|
| Title and abstract | The claim, in the authors' most favorable wording | Read first. Treat as an advertisement to be checked |
| Introduction and contributions | The problem, why it matters, and a list of what is new | The contributions list is the paper's own summary of its claim |
| Related work | Positions the paper against earlier work | Skim, unless you are new to the area. Then it is a reading list |
| Method | What they did | The core, on the second pass. Follow one example through it |
| Experiments | The evidence | Tables and figures first, prose second. Captions carry the conditions |
| Limitations and discussion | What the authors admit does not work | Short and worth every word. Absence is a signal too |
| Appendix | Hyperparameters, extra results, proofs, failure cases | Where the details that decide reproducibility live |

Two habits follow. **Read figures and tables before the prose about them**, and decide what they show before the authors tell you. And expect **the real information at the edges**: in a table footnote ("baseline numbers taken from the original paper"), in the appendix's hyperparameter table, or in one sentence of the limitations section.

## Reading in passes

Reading a paper once, front to back, at one speed is like reading a codebase from the first file down: it spends the same effort on every paragraph, and most deserve very little. Read in passes of increasing depth instead, deciding after each one whether to continue. The best-known description is S. Keshav's short article "How to Read a Paper", which lays out a three-pass method. The version below follows its outline, with the outputs adapted to what you will want later.

<figure>
<svg viewBox="0 0 360 250" width="360" role="img" aria-label="A funnel of three reading passes. Pass one takes five to ten minutes for every paper and produces the claim in one sentence. Pass two takes about an hour for the method and main result and produces a redrawn figure and half a page of notes. Pass three takes hours to days, only for papers you build on, and produces a rebuilt argument.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M10 10 L350 10 L320 80 L40 80 Z"/>
    <path d="M40 90 L320 90 L285 160 L75 160 Z"/>
    <path d="M75 170 L285 170 L255 240 L105 240 Z"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="180" y="32" font-size="13" font-weight="600">Pass 1: 5 to 10 minutes</text>
    <text x="180" y="50">every paper that reaches you</text>
    <text x="180" y="68">out: the claim in one sentence</text>
    <text x="180" y="112" font-size="13" font-weight="600">Pass 2: about an hour</text>
    <text x="180" y="130">method and main result</text>
    <text x="180" y="148">out: redrawn figure, half a page</text>
    <text x="180" y="192" font-size="13" font-weight="600">Pass 3: hours to days</text>
    <text x="180" y="210">papers you will build on</text>
    <text x="180" y="228">out: rebuilt argument</text>
  </g>
</svg>
<figcaption>Each pass costs roughly ten times the one before, and far fewer papers should reach it. The output of each pass is something written.</figcaption>
</figure>

### Pass one: decide (five to ten minutes)

Read the title, the abstract, the figures with their captions, the section headings, and the conclusion. Glance at the main results table. Do not read the method.

Then write two things, before doing anything else:

1. **The claim in one sentence, in your words.** "Replacing X with Y in a transformer cuts training time by about a third at equal accuracy on two translation benchmarks." If you cannot write this sentence, either the paper is unclear or you lack background. Both are useful to know.
2. **A verdict:** drop, file, or continue. "File" means save the one-sentence claim with the link, so you can find the paper when it becomes relevant.

Most papers should end here. For most papers that cross your path, the one-sentence claim is all you will ever use.

### Pass two: understand (about an hour)

Read the whole paper with a pen, skipping proofs and the fine detail of derivations. Your job is to understand the method and the main result well enough to explain both to a colleague.

Recognizing an explanation is much easier than producing one, so produce something:

- **Re-derive the key equation.** Close the paper and get from the setup to the central formula on your own paper. Where you get stuck is the step you did not understand.
- **Redraw the main figure.** Sketch the architecture diagram or the main plot from memory, with labeled axes. If you cannot say what is on the y-axis, you have not understood the result.
- **Trace one example.** Push one input through the method by hand: its shape going in, what each step does to it, its shape coming out.

Write down, in about half a page: the claim (revised if pass one got it wrong), the method in three or four sentences, the single most important result with its number and its comparison, and a list of things you did not follow or do not believe. Mark the two or three references you would need to read to fill the gaps.

### Pass three: rebuild (hours to days)

Only for papers you will build on, reproduce, review or bet a design on. The goal changes from understanding the paper to **reconstructing it**: given the same problem and assumptions, how would you have done this work? Compare your version with theirs. Where you would have chosen differently, you have found either a weakness or a reason you missed.

On this pass:

- **List every assumption,** stated and unstated. "Tokens are independent given the context." "The test set comes from the same distribution as training." "The baseline's published numbers are comparable to ours." For each, ask what breaks if it is false.
- **Read the appendix completely.** The hyperparameter table, the extra results, the things that were tried and dropped.
- **Check the argument's joints.** A paper is a chain: this problem matters, existing methods fail because of this cause, our method removes that cause, the experiments show improvement, the improvement is due to that cause. Find the weakest link. It is usually the last one.

Write a full note (the template comes later in this chapter) and a short list of questions you would ask the authors.

## Judging the evidence

The experiments section is where a paper earns or loses its claim. These eight questions apply to almost any empirical paper in machine learning or systems, and each is a place where an honest paper can still be wrong.

**1. What exactly is the baseline, and was it tuned as hard as the new method?** A **baseline** is the existing method that a new one is compared against. The comparison is only informative if both got similar effort. *Example:* a new optimizer is run with a learning rate chosen from a sweep of 20 values, and compared with a standard optimizer at its library default. The gap measures the sweep, not the optimizer. Look for a sentence saying the baseline's hyperparameters were searched over the same budget, and be wary of baseline numbers copied from an older paper with a different training setup.

**2. Is the comparison compute-matched and data-matched?** A method that trains for three times as long, uses a model with twice the parameters, or sees extra pretraining data will usually win, and the win says nothing about the idea. *Example:* "our retrieval-augmented model beats the baseline" when the retriever was trained on a corpus the baseline never saw. Ask what the baseline would score given the same parameters, the same number of training steps or accelerator-hours, and the same data.

**3. How many seeds, and how large is the noise?** Training a neural network twice with different random seeds gives two different scores. If the paper reports one run, or the best of several, a small gap may be nothing. *Example:* 82.4 against 81.2 with a seed-to-seed standard deviation of 0.9 and three runs each. The section on reproduction below simulates exactly this. The tools for deciding whether a difference is real (standard errors, confidence intervals, paired comparisons) are in [Statistics](../math/statistics#hypothesis-testing) and, for model scores specifically, in [Evals for AI systems](./evals#reading-results-through-noise).

**4. Do the ablations isolate the claimed cause?** An **ablation** is an experiment that removes or replaces one component of a method to measure what that component contributes. If a paper introduces three changes and claims the first is the important one, there must be a row in a table with only that change. *Example:* a paper credits its new attention variant, but the full system also used a longer learning-rate warmup. If the ablation removes both together, you cannot tell which mattered. This is confounding, the subject of [Causal inference and advanced experimentation](../ml/causal-inference): two things changed at once, and the effect is attributed to the one in the title.

**5. Could the benchmark be contaminated, or overfitted?** If test examples leaked into training data, scores measure memory. And when a whole field tunes against one public test set for years, the published methods are partly fitted to that test set even if no single paper cheated. *Example:* a language model evaluated on a question set that has been on the public web since before its training cutoff. [Evaluation and RAG](../llms/evaluation-and-rag#what-goes-wrong-with-benchmarks) covers contamination, saturation and what to do about them. A paper that also reports results on a fresh or held-back test set has answered this question.

**6. Are the examples cherry-picked?** Qualitative examples (generated images, sample translations, a figure of "typical" outputs) are chosen by the authors. *Example:* six striking generated samples on page one. Look for the words "random" or "uncurated", for failure cases, and for an appendix with a larger unselected set. If there are none, treat the examples as a demonstration that good outputs are possible, not that they are usual.

**7. Does the claim in the abstract match the tables?** Put the abstract's sentence next to the table it summarizes. *Example:* the abstract says "consistently outperforms prior work"; the table shows wins on five of eight datasets, two ties and one loss, and the average is carried by one dataset. Also check units of improvement: "reduces error by 20%" may mean 5.0% to 4.0%, one point.

**8. What was not tested?** Every paper has a boundary. *Example:* a method evaluated only on small models, only in English, only on images at one resolution, or only against baselines from three years ago. The claim is supported inside that boundary. Whether it holds outside is unknown, which matters most when your own use is outside.

### A worked example

The summary below is **invented for this exercise**. No such paper, method or benchmark exists.

```text
INVENTED EXAMPLE, not a real paper.

Title: WarmStep: a learning-rate schedule that beats cosine decay

Abstract. We propose WarmStep, a schedule that restarts the learning rate
whenever validation loss plateaus. On the 12-task TinyText suite, WarmStep
sets a new state of the art, consistently outperforming cosine decay
(82.4 vs 81.2 average accuracy).

Table 2 (average accuracy over 12 tasks)
  Cosine decay (numbers from the 2022 TinyText paper)        81.2
  WarmStep (ours, best of 3 seeds, 300 epochs)               82.4

Appendix B. The original TinyText baselines were trained for 200 epochs.
Per-seed standard deviation of WarmStep's average: 0.9.
Appendix C. WarmStep is ahead on 7 of 12 tasks, behind on 5.
```

Go through the checklist and three problems appear.

1. **The baseline was not run by the authors** (question 1). Its numbers come from a different paper, with that paper's code, data preprocessing and tuning. Differences between the two setups are mixed into the 1.2-point gap. *What would fix it:* cosine decay rerun in the authors' own code, with the same tuning budget.
2. **The comparison is not compute-matched** (question 2). WarmStep trained for 300 epochs and the baseline for 200. Fifty percent more training often buys a point on its own. *What would fix it:* cosine decay at 300 epochs, or WarmStep at 200.
3. **The gap is inside the noise, and the reporting inflates it** (questions 3 and 7). The reported WarmStep number is the *best* of three seeds, with a per-seed standard deviation of 0.9, against a single baseline number. Taking the best of three draws adds most of a standard deviation by itself. And "consistently" in the abstract describes 7 wins out of 12. *What would fix it:* the mean and spread over seeds for both methods, and wording that matches the table.

This analysis does **not** show that WarmStep is useless. It shows that this evidence cannot distinguish "WarmStep helps" from "WarmStep does nothing", so your belief should move very little. The note to file is "interesting idea, unproven; needs a matched rerun".

## Reading the mathematics

Most readers start skimming at the mathematics, which is often where the actual idea is. Four habits make it tractable.

**Slow down by a factor of ten.** A line of mathematics can hold as much as a page of prose. Five minutes on one equation is a normal pace.

**Track every symbol's shape and meaning.** For each symbol, write down what kind of object it is (scalar, vector, matrix), its dimensions, and what it stands for in the problem. Most confusion in machine learning papers is a symbol whose shape you guessed wrong.

**Work the smallest case by hand.** Shrink the problem until you can compute it on paper: two data points, two dimensions, one layer. Then check that your numbers match the formula.

**Find what the notation hides.** Compact notation is compact because it leaves things out: which axis an operation runs along, a sum over a batch, a constant folded into a symbol, a step that is "applied element-wise".

Take the central equation of the transformer ([Transformers in detail](../llms/transformers)):

$$
\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d}}\right) V
$$

Shapes first. With $n$ tokens and dimension $d$, each of $Q$, $K$ and $V$ is $n \times d$. So $QK^\top$ is $n \times n$: one score for every pair of tokens. After the softmax it is still $n \times n$, and multiplying by $V$ gives $n \times d$ again. The output has the shape of the input, which is why these layers stack.

Now the smallest case: $n = 2$, $d = 2$, and look only at the first token. Let its query be $(1, 0)$, the keys be $(1, 0)$ and $(0, 1)$, and the values be $(10, 0)$ and $(0, 10)$. The scores are the dot products $1$ and $0$, divided by $\sqrt{2}$: about $0.707$ and $0$. Softmax turns these into weights $e^{0.707} / (e^{0.707} + 1) \approx 0.67$ and $0.33$. The output is $0.67 \cdot (10, 0) + 0.33 \cdot (0, 10) = (6.7, 3.3)$. In words: the first token's output is an average of the values, weighted toward the token whose key matched its query. That sentence is the equation.

```python
import numpy as np


def attention_smallest_case():
    Q = np.array([[1.0, 0.0]])                   # one query, shape (1, d)
    K = np.array([[1.0, 0.0], [0.0, 1.0]])       # two keys, shape (n, d)
    V = np.array([[10.0, 0.0], [0.0, 10.0]])     # two values, shape (n, d)
    scores = Q @ K.T / np.sqrt(K.shape[1])       # shape (1, n)
    weights = np.exp(scores) / np.exp(scores).sum(axis=-1, keepdims=True)
    return weights, weights @ V


weights, output = attention_smallest_case()
assert weights.shape == (1, 2) and output.shape == (1, 2)
assert np.allclose(weights, [[0.670, 0.330]], atol=1e-3)     # the hand calculation
assert np.allclose(output, [[6.70, 3.30]], atol=1e-2)
assert np.isclose(weights.sum(), 1.0)                         # softmax rows sum to 1
```

What did the notation hide? That the softmax runs along each row separately (the `axis=-1` in the code). That $Q$, $K$ and $V$ are not three inputs but three learned linear maps of the same token matrix. That there is usually a batch dimension in front, a mask added to the scores before the softmax, and several copies of the whole thing running in parallel as heads. None of that is in the equation, and all of it is in any implementation. Listing the hidden parts is how you find out whether you could build the thing.

## Reproducing a result

The strongest form of reading is to make the result happen yourself. No amount of rereading tests understanding the way a reproduction does: either the number comes out or it does not.

**Start from the smallest version.** Do not begin with the full model on the full dataset. Find the smallest experiment that would show the effect at all: a tiny model, a subset of the data, a synthetic task where you know the right answer. Get the baseline working first and check that it matches a known number. Then add the paper's change. A two-hour experiment that shows the direction of the effect beats a two-week one you never finish. The debugging discipline in [Training in practice and debugging](../deep-learning/training-and-debugging) applies in full.

**Expect the omitted details.** Papers leave out what the authors considered obvious or did not notice mattered: the initialization, the exact data preprocessing, gradient clipping, the learning-rate warmup, which checkpoint was evaluated, how the test metric was averaged. When your number is off, the cause is far more often one of these than the main idea. Read the appendix and any released code (the code is the ground truth when it disagrees with the text), and look at how the authors' earlier papers did the same step.

**Know what a failure means.** If you cannot reproduce a result, the possibilities are, in rough order of likelihood: you have a bug; you are missing an unstated detail; the result depends on a setting far from yours (scale, data, hardware); the reported gain was within noise; the paper is wrong. A single failed attempt mostly tells you about the first two. It becomes evidence about the paper only after you have matched the baseline, checked the details against the code, and run enough seeds to know your own noise. The reverse also holds: one successful run on one seed is not a confirmation.

### Why seeds matter: a simulation

Suppose two methods are **exactly equally good**: every training run of either one scores 75.0 on average, with a seed-to-seed standard deviation of 1.0 point (a realistic size for many benchmarks). You train each method a few times, average the scores, and compare. How often does one method "win" by a full point or more, which is a margin many papers would report as an improvement?

```python
def false_win_rate(seeds, margin=1.0, noise_sd=1.0, trials=20_000, rng_seed=0):
    """Two methods with IDENTICAL true score. Fraction of experiments in which
    one of them leads by at least `margin` on the mean over `seeds` runs."""
    rng = np.random.default_rng(rng_seed)
    method_a = 75.0 + noise_sd * rng.standard_normal((trials, seeds))
    method_b = 75.0 + noise_sd * rng.standard_normal((trials, seeds))
    gap = method_b.mean(axis=1) - method_a.mean(axis=1)
    return float(np.mean(np.abs(gap) >= margin))


assert 0.44 < false_win_rate(seeds=1) < 0.51       # one run each: a coin flip produces a "result"
assert 0.20 < false_win_rate(seeds=3) < 0.25       # three seeds each: still more than 1 in 5
assert 0.01 < false_win_rate(seeds=10) < 0.04      # ten seeds: about 1 in 40
assert false_win_rate(seeds=20) < 0.005            # twenty seeds: rare
```

With three seeds each, which is common, **more than one experiment in five shows a gap of a point or more between two identical methods**. The arithmetic agrees: the difference of two means of $n$ runs has standard deviation $\sigma\sqrt{2/n}$, which for $\sigma = 1$ and $n = 3$ is about $0.82$, so a one-point gap is only $1.2$ standard deviations out.

It gets worse when authors try several variants and report the best, which is the normal course of research and not misconduct:

```python
def best_variant_win_rate(variants, seeds=3, margin=1.0, noise_sd=1.0, trials=20_000, rng_seed=1):
    """Try `variants` ideas, all exactly as good as the baseline, and report the best one.
    Fraction of experiments where that best variant beats the baseline by `margin`."""
    rng = np.random.default_rng(rng_seed)
    baseline = 75.0 + noise_sd * rng.standard_normal((trials, seeds))
    ideas = 75.0 + noise_sd * rng.standard_normal((trials, variants, seeds))
    gap = ideas.mean(axis=2).max(axis=1) - baseline.mean(axis=1)
    return float(np.mean(gap >= margin))


assert 0.09 < best_variant_win_rate(variants=1) < 0.13     # one idea: about 11%
assert 0.29 < best_variant_win_rate(variants=5) < 0.35     # best of five useless ideas: about 32%
assert 0.40 < best_variant_win_rate(variants=10) < 0.47    # best of ten: about 43%
```

Ten ideas that do nothing, three seeds each, and nearly half the time one of them "beats the baseline by a point". Peter Henderson and coauthors documented this problem in real deep reinforcement learning results in "Deep Reinforcement Learning that Matters", and Cédric Colas, Olivier Sigaud and Pierre-Yves Oudeyer's "How Many Random Seeds?" works out how many runs a given comparison needs. The practical rule for reading: a gap is interesting when it is several times $\sigma\sqrt{2/n}$, and a paper that does not let you compute that quantity has not shown its gap is real.

## Finding what to read, and when to stop

**Follow citations backward.** The related-work section and reference list of a good paper are a curated reading list. When the same reference appears in three papers you have read, that is the one to read next. Going backward gives you foundations.

**Follow citations forward.** Search tools list the papers that cite a given one. Going forward tells you whether the result held up, what replaced it and who criticized it. For any paper more than a couple of years old, this is the cheapest sanity check there is.

**Start a new area from a survey.** A **survey paper** is a paper that organizes and summarizes the work in an area without presenting a new result. One good survey replaces twenty first passes: it gives you the vocabulary, the main lines of work and the open problems. Keshav's article suggests finding one through the related-work sections of a few recent papers.

**Know what a preprint is.** A **preprint** is a paper posted publicly, typically on arXiv, before or without peer review. Much of machine learning moves through preprints. Peer review at a good venue means a few experts spent a few hours and found no fatal flaw. That is worth something and guarantees little: reviewers rarely rerun anything. Treat venue as a prior, not a verdict, and apply the same checklist to both.

**Keep a queue, with a limit.** More is published in a week than anyone can read in a year, so the goal cannot be coverage. A workable system:

- One list. Each entry is a link plus the one-sentence claim from pass one and why you saved it.
- A fixed budget, for example three second passes a week and one third pass a month.
- A weekly purge. Anything that has sat for a month without becoming more relevant gets deleted. If it matters, it will come back, cited by something else.

Most papers can be skimmed because most are small steps, and the steps that matter get repeated, cited and absorbed into surveys. Missing a paper costs little. Misunderstanding the three papers your work depends on costs a lot.

**Stay critical without becoming cynical.** After a month with the evidence checklist, every paper looks flawed, and it is tempting to conclude that nothing can be trusted. That is as lazy as believing everything, because it also spares you from judging. The useful stance is graded belief: this result is solid, this one is right in direction and overstated in size, this one is unproven. A good idea with weak experiments is still a good idea to test.

## Using an AI assistant on papers

An assistant helps with papers as a tutor and second reader, and harms as a replacement for reading. [Learn with AI](../learn-with-ai) gives the general method (make it ask before it tells). Applied to papers:

**Good uses.**

- *Explain this step.* Paste one equation or paragraph and ask for the missing steps between two lines, or for the smallest worked case.
- *Quiz me.* After your second pass, have it ask you what the claim is, what the baseline was, and what the main figure shows, then grade your answers against the paper.
- *Find the assumption.* Ask what the method assumes about the data, or what would have to be true for the main result not to hold. Use the answer as a list of things to check in the text.
- *Fill background.* Ask what a term means or which earlier work an idea comes from, then go and read that work.

**Failure modes.**

- **Fluent summaries that are wrong.** A summary can state a number that is not in the paper, describe an experiment that was not run, or smooth a hedged claim into a confident one. It reads exactly as well as a correct summary.
- **Never reading the source.** If you only ever read summaries, your knowledge is of the summaries. You will not have seen the table footnote, the axis that starts at 80, or the limitation in the last paragraph.
- **Borrowed judgment.** "Is this paper good?" gets a balanced-sounding paragraph that reflects no actual check of the evidence.

The rule that keeps the benefits: **for the claim itself, always go back to the paper.** Ask the assistant to point to the section, table or equation that supports what it said, and open it, just as you ask for file and line references when reading code with one.

## Notes that last twenty years

You will forget almost all of a paper within months. What remains is what you wrote down and what you rebuilt from memory more than once. A note that will still be useful in twenty years has four parts, all **in your own words**:

1. **The claim.** One or two sentences.
2. **The evidence.** The main experiment, the number, what it was compared with.
3. **What you doubt.** The weakest link, the untested condition, the checklist items it failed.
4. **How it connects.** What it builds on, what it contradicts, where it would change something you do or believe.

Copying sentences from the paper defeats the purpose, because copying requires no understanding. The fourth part matters most for retention: an isolated fact fades, and a fact tied to five things you already know has five ways back.

**Explain it to someone, or to an empty page.** After writing the note, explain the paper out loud or on a blank sheet as if to a person who has not read it, with the paper closed. Wherever you stall or reach for the paper's own phrasing, you have found a gap. Go back, fix it, and try again. This is popularly called the **Feynman technique**, after the physicist Richard Feynman. The step-by-step recipe under that name is a later popularization, not a method he published. What his biographer James Gleick records is closer to its spirit: as a graduate student preparing for his oral exams, Feynman opened a fresh notebook, titled it "Notebook of Things I Don't Know About", and spent weeks taking each area of physics apart to find where his understanding was weak. Whatever it is called, the mechanism is the retrieval and self-explanation effect cited in [Learn with AI](../learn-with-ai#why-this-method): producing an explanation shows you what you do not know, and rereading hides it.

**Revisit on a schedule.** Reread your note, not the paper, and try to restate the claim and the evidence before you look. A day later, a week later, a month later, then every few months. This book's [Daily review](../review) page does the scheduling for its practice questions. For your paper notes, a recurring calendar entry or a flashcard tool does the same job. Three questions per paper is enough: what did it claim, how was that shown, what do I doubt?

A template:

```text
PAPER NOTE
Title, authors, year, link:
Read on:                     Depth: pass 1 / 2 / 3

CLAIM (one or two sentences, my words):

METHOD (three or four sentences; what is the one new idea?):

EVIDENCE
  Main result (number, metric, dataset):
  Compared against (baseline; tuned? same compute and data?):
  Seeds and noise:
  Ablation that supports the claimed cause:

WHAT I DOUBT (weakest link; what was not tested):

CONNECTS TO (what it builds on, contradicts, or changes for me):

SMALLEST CASE I WORKED (or figure I redrew):

QUESTIONS FOR REVIEW
  1.
  2.
  3.
```

## Why write before building

Now you are the author, and the thing being argued for is a design.

A **design doc** is a short document, written before the work starts, that describes a problem, proposes a way to solve it, compares that with the alternatives and lists the risks, so that other people can find the flaws while they are still cheap to fix. Three reasons make it worth the time.

**Thinking is cheaper than code.** Changing a paragraph takes a minute. Changing a data model after three services depend on it takes weeks. And writing exposes the vague plan: the moment you have to write "when the job fails halfway, we..." you discover you have not decided.

**Review is cheaper than rework.** A colleague who knows the payments system will spot in ten minutes of reading that your design double-charges on retry. Finding the same thing in code review means rewriting. Finding it in production means an incident.

**The document outlives the conversation.** Decisions made in a meeting or a chat thread are gone in a month. A year later someone (you, a new colleague, a coding agent) asks "why is it built this way?", and the design doc, with its rejected alternatives, is the answer.

Malte Ubl's description of the practice at Google makes the same case and is clear about the limit: a design doc is for problems where the right solution is in doubt. A document that only describes an implementation, with no trade-offs and no alternatives, is a sign that no doc was needed.

**When is it worth it?** Two questions decide, and they are about the decision, not the code:

| | Easy to reverse | Hard to reverse |
|---|---|---|
| **Small** | Just do it. The pull request description is the document | A decision record (below): one page, ten minutes |
| **Large** | A one-page plan, mostly for coordination | A full design doc, reviewed before work starts |

Hard-to-reverse decisions touch stored data formats, public interfaces, security boundaries, or a dependency that many things will grow around. Renaming an internal function is reversible in an afternoon however many files it touches. When the cheapest way to learn is to try, build a throwaway prototype first and write the doc with what you learned.

## The anatomy of a design doc

<figure>
<svg viewBox="0 0 360 270" width="360" role="img" aria-label="The seven sections of a design doc, each with the question it answers. Context and problem: why now, what hurts. Goals and non-goals: what is in, what is out. Proposed design: what we will build. Alternatives: what else, and why not. Risks and open questions: what could go wrong. Rollout and rollback: how it ships and unships. Success measure: how we will know.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="5" y="8" width="350" height="32" rx="5"/>
    <rect x="5" y="44" width="350" height="32" rx="5"/>
    <rect x="5" y="80" width="350" height="32" rx="5"/>
    <rect x="5" y="116" width="350" height="32" rx="5"/>
    <rect x="5" y="152" width="350" height="32" rx="5"/>
    <rect x="5" y="188" width="350" height="32" rx="5"/>
    <rect x="5" y="224" width="350" height="32" rx="5"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <g font-weight="600">
      <text x="14" y="29">Context and problem</text>
      <text x="14" y="65">Goals and non-goals</text>
      <text x="14" y="101">Proposed design</text>
      <text x="14" y="137">Alternatives</text>
      <text x="14" y="173">Risks, open questions</text>
      <text x="14" y="209">Rollout and rollback</text>
      <text x="14" y="245">Success measure</text>
    </g>
    <text x="178" y="29">why now, what hurts</text>
    <text x="178" y="65">what is in, what is out</text>
    <text x="178" y="101">what we will build</text>
    <text x="178" y="137">what else, and why not</text>
    <text x="178" y="173">what could go wrong</text>
    <text x="178" y="209">how it ships and unships</text>
    <text x="178" y="245">how we will know</text>
  </g>
</svg>
<figcaption>Seven sections, each answering a question a reviewer will ask anyway. The order is the order in which a reader needs them.</figcaption>
</figure>

There is no official format, and Ubl's first rule is to write the doc in whatever form suits the problem. Nearly every format shares the seven parts below. For each, here is what belongs and how it usually goes wrong.

**Context and problem.** What is happening now, who it hurts, and how much, with numbers. A reader with no background should finish this paragraph knowing why anyone would spend time here. *Goes wrong when* it describes a solution instead of a problem ("we need a cache") or skips the evidence that the problem is real.

**Goals and explicit non-goals.** Goals are the outcomes that make this a success, each checkable. A **non-goal** is something a reasonable reader might expect the project to do that it deliberately will not. *Goes wrong when* goals are unmeasurable ("improve performance") or the non-goals are missing, so every reviewer argues for their favorite extension, and the scope grows in review.

**The proposed design.** The shape of the solution at the level a reviewer needs to judge it: the components, how data flows between them, the interfaces, the data model, and the one or two hard parts in detail. One diagram. The order of topics in [A repeatable design method](../system-design/interview-framework) (requirements, estimates, interface, data model, high-level design, deep dives) is a good order for this section. *Goes wrong when* it is either a wish ("a scalable service will handle exports") or pseudo-code for every function. The test: could a reviewer find a flaw from what is written?

**Alternatives considered.** The other approaches a competent engineer would think of, each with the honest reason it lost. This section is what separates a design doc from a description. *Goes wrong when* the alternatives are straw men chosen to lose, or the strongest one is left out. If you cannot state the best case for the alternative you rejected, you have not finished deciding. "Do nothing" is always an alternative and is sometimes right.

**Risks and open questions.** What could go wrong, how likely, how bad, and what you will do about it. Then the things you do not know yet. *Goes wrong when* it is empty, which tells reviewers you have not looked, or when open questions are disguised as decisions. An explicit unknown invites help. A hidden one becomes a surprise.

**Rollout and rollback.** How the change reaches users (behind a flag, to 5% first, one region first), what you will watch while it does, and how you undo it, including what happens to data written in the meantime. *Goes wrong when* rollback is "revert the commit" for a change that also migrated a database.

**How success will be measured.** The numbers that will tell you, some weeks after launch, whether this worked, with their current values. *Goes wrong when* success is defined as "shipped". The measures should connect back to the problem statement: if the problem was 40 support tickets a month, the measure is tickets.

### A complete short example

The feature and all numbers here are invented.

```text
DESIGN DOC: Export my notes
Author: R. Okafor    Status: In review    Reviewers: storage, support

DECISION ASKED FOR
Approve building export as a background job (not a synchronous download).

1. CONTEXT AND PROBLEM
Users cannot get their notes out of the app. Support receives about 40
export requests a month, each handled by hand (about 25 minutes of
engineer time). Two enterprise prospects listed export as a blocker.

2. GOALS
- Any user can export all their notes as a ZIP of Markdown files.
- 99% of exports finish within 10 minutes of the request.
- No engineer involvement per export.
NON-GOALS
- Import. Scheduled or recurring exports. Formats other than Markdown.

3. PROPOSED DESIGN
"Export" in settings inserts a row in a new export_jobs table
(user_id, status, created_at, file_key). A worker polls the table,
streams the user's notes into a ZIP in object storage, and marks the
job done. The user gets an email with a signed link valid for 24 hours.
Files are deleted after 24 hours. One active job per user.

4. ALTERNATIVES CONSIDERED
A. Synchronous download. Simplest. Rejected: our largest 1% of accounts
   take 2 to 4 minutes to export, and the gateway cuts requests at 30 s.
B. Nightly pre-built exports for everyone. Instant downloads. Rejected:
   stores a second copy of all data for the under 1% who export, and the
   copy is up to a day stale.
C. Do nothing. Rejected: 17 engineer-hours a month and two blocked deals.

5. RISKS AND OPEN QUESTIONS
- A signed link is a bearer credential: if forwarded, anyone can
  download. Mitigation: 24-hour expiry, single account per link.
- Worker crash mid-export: job is retried, at most 3 times; ZIP is
  written under a temporary key and renamed on success.
- OPEN: do attachments belong in v1? They are 80% of bytes stored.

6. ROLLOUT AND ROLLBACK
Feature flag. Staff, then 5% of users for one week, then everyone.
Rollback: turn the flag off. The table and bucket are additive, so
nothing else is affected.

7. SUCCESS MEASURES (checked 30 days after full rollout)
- Export support tickets: from about 40 a month to under 5.
- 99th percentile export time under 10 minutes.
- Job failure rate after retries under 0.5%.
```

A reviewer can act on this. Storage can challenge the 24-hour retention, security can push on the signed link, and anyone can argue that alternative A with streaming would fit under the timeout. Each is a ten-minute comment now and a rewrite later.

## Decision records

Many decisions do not need seven sections. They need to be written down at all. An **architecture decision record** (ADR) is a one-page note that captures a single significant decision: the situation that forced it, what was decided, and what follows from it. The format comes from Michael Nygard's 2011 article "Documenting Architecture Decisions", and has three working parts plus a title and a status:

- **Context.** The forces at play, stated neutrally: constraints, requirements, what is in tension.
- **Decision.** What you will do, in a full sentence: "We will use the main database as the job queue."
- **Consequences.** Everything that follows, good and bad: what becomes easier, what becomes harder, what you are now committed to.

```text
ADR 0007: Use the main Postgres database as the job queue
Status: Accepted (2026-03-02)

Context. Export and email jobs need a queue. Volume is under 500 jobs
a day. The team runs no message broker and has two engineers on call.

Decision. We will store jobs in a Postgres table and have workers
claim rows with SELECT ... FOR UPDATE SKIP LOCKED.

Considered and rejected. A dedicated broker: more throughput than we
need for years, and one more system to run and page for.

Consequences. No new infrastructure. Jobs are enqueued in the same
transaction as the data they refer to. Throughput is limited to what
the database can spare; revisit above about 50 jobs a second.
```

**Why recording rejected options matters.** The code shows the decision. It cannot show what was *not* done and why. Without that, a capable newcomer looks at the Postgres queue, thinks "this should be a real broker", and spends a week rediscovering the reasons, or redoes the decision without them. Python's enhancement proposal process makes the same point by giving every proposal a "Rejected Ideas" section, so that the reasoning is kept and the same suggestions are not raised again. The record also preserves the *conditions* under which the decision was right ("under 500 jobs a day"), which is what tells a later reader when it has stopped being right. This is Chesterton's fence from the previous chapter, with the sign already attached.

**Immutability and superseding.** Once accepted, a decision record is not edited to reflect a later change of mind. If the decision is reversed, you write a new record and mark the old one as superseded, with a pointer to its replacement. Records are numbered in sequence, live in the repository next to the code, and the old ones stay. A record is history: what was decided, with what knowledge, at that time. Editing it destroys the one thing it is for.

<figure>
<svg viewBox="0 0 360 170" width="360" role="img" aria-label="Lifecycle of a decision record. A record starts as Proposed. It becomes either Accepted or Rejected. An accepted record can later be marked Superseded by a new record. The text of an accepted record is never edited; a new record replaces it.">
  <defs>
    <marker id="rp-arrow" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0 0 L10 4 L0 8 z" fill="currentColor"/></marker>
  </defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="8" y="18" width="92" height="46" rx="6"/>
    <rect x="134" y="18" width="92" height="46" rx="6"/>
    <rect x="260" y="18" width="94" height="46" rx="6"/>
    <rect x="8" y="110" width="92" height="46" rx="6"/>
    <path d="M100 41 L134 41" marker-end="url(#rp-arrow)"/>
    <path d="M226 41 L260 41" marker-end="url(#rp-arrow)"/>
    <path d="M54 64 L54 110" marker-end="url(#rp-arrow)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="54" y="45" font-size="13">Proposed</text>
    <text x="180" y="45" font-size="13">Accepted</text>
    <text x="307" y="38" font-size="13">Superseded</text>
    <text x="307" y="55">by a new ADR</text>
    <text x="54" y="130" font-size="13">Rejected</text>
    <text x="54" y="147">(still kept)</text>
    <text x="232" y="112">Accepted text is never edited.</text>
    <text x="232" y="130">A change of mind is a new,</text>
    <text x="232" y="148">numbered record that links back.</text>
  </g>
</svg>
<figcaption>A decision record moves forward through statuses and is never rewritten. The chain of records is the history of the architecture.</figcaption>
</figure>

## Writing for busy readers

Most reviewers will read the first paragraph carefully, skim the headings, and read in full only the section that touches their area. Write for that reader.

- **Lead with the decision or the ask.** The first lines say what you want from the reader: approve this, choose between A and B, tell me if the storage estimate is wrong. Background comes after.
- **One idea per paragraph,** stated in its first sentence. A reader who reads only first sentences should get a correct outline.
- **Numbers over adjectives.** "Slow" and "significant" mean something different to every reader. "4 minutes at the 99th percentile" means one thing.
- **Define terms.** The first time an internal name or abbreviation appears, say what it is. The reader in a year, or in another team, does not know what "the Atlas pipeline" is.
- **Detail goes in appendices.** The full schema, the benchmark script and the fifteen-row comparison belong at the end, linked from the one sentence in the body that summarizes them.
- **Diagrams carry structure, prose carries reasons.** Use a diagram for what connects to what. Label every box and arrow. Do not use a diagram to decorate, and do not make the reader reconstruct a diagram from a paragraph.

### Two rewrites

**Before.** A paragraph that buries the point and uses adjectives for evidence:

> Over the past few quarters we have seen significant growth in usage of the reporting feature, and as part of ongoing efforts to improve reliability the team has been investigating the performance of the reporting database, which has been experiencing some slowness during peak periods. After looking at various options, including some discussions with the infrastructure group, we believe it may make sense to consider adding a read replica, although there are some trade-offs.

**After.** The ask first, then the evidence in numbers, then the cost:

> We propose adding one read replica for the reporting database, at about 400 dollars a month. Report queries now take 9 seconds at the 95th percentile between 9 and 11 a.m., up from 2 seconds a year ago, because they compete with writes on the primary. Moving the 12 report queries to a replica removes that competition. The cost is that reports may be up to 5 seconds stale, which the reporting team has confirmed is acceptable.

A reader can disagree with the second version, which is the point. "Some slowness" cannot be challenged. "9 seconds at the 95th percentile" can be checked.

**Before.** A paragraph that hides a decision inside a description:

> The system uses a queue. Messages are placed on the queue by the API and consumed by workers. There are several ways that failures could be handled, and retries are one approach that is commonly used in systems like this. Idempotency is also something that is important to think about.

**After.** Each sentence commits to something:

> Failed jobs are retried up to 3 times, with waits of 1, 5 and 25 minutes. Because a job can therefore run more than once, every job handler must be idempotent: running it twice has the same effect as running it once. We enforce this by giving each job an ID and recording completed IDs, so a repeated job exits immediately. After the third failure the job is moved to a failed-jobs table and the on-call engineer is alerted.

The first version reads like a design and decides nothing. A useful self-check: for each paragraph, ask "what would be different if this paragraph were false?" If the answer is nothing, it is not saying anything.

## Getting a design reviewed

**Who to ask.** Three kinds of reader, rarely more than five people: someone who knows the systems you touch better than you do, someone who will operate or be paged for the result, and an outsider who will ask the naive questions. Add security or data owners if the design touches their ground. Asking everyone gets comments from no one.

**Ask specific questions.** "Thoughts?" produces typo fixes. Tell each reviewer what you need from them: "Is the 24-hour retention acceptable to storage?", "Section 4: have I been fair to the synchronous option?", "What have I missed in rollback?" Say when you need comments by.

**Respond to every comment.** Change the document, or reply with the reason you are not changing it. When a thread reaches a conclusion, write the conclusion into the document, because nobody reads threads later. When two reviewers disagree past a few replies, talk for fifteen minutes and record the result.

**Know when it is done.** A design doc is done when the people who must agree have agreed, the open questions are answered or deferred with an owner, and new comments are about wording. A doc in review for a month is a decision being avoided. Set a date, decide, mark the status, and record what was decided against.

### A doc an agent can act on

A design doc gives a coding agent what it most lacks: the reasons. But it is not yet a task. It argues for an approach, and an agent needs something to check itself against. The path is the one in [Writing specifications](./specifications#specifications-for-agents): for each piece of the approved design, write a spec with the interface, the behavior with examples, the boundaries on what must not change, and a command that decides "done". Then hand over the spec with a link to the design doc for context.

Three parts of a design doc make this step easier:

- **Non-goals** stop an agent from helpfully building the import feature too.
- **Rejected alternatives** stop it from "simplifying" the design back into the option you ruled out.
- **Success measures and rollout steps** split naturally into the small, separately verifiable tasks that [Designing agent workflows and guardrails](./agent-workflows#decomposing-the-work) recommends.

Decision records in the repository do the same job over time: an agent has no memory of last month's discussion, and a file it can read is the only form in which that discussion still exists.

## The same family of documents

The same habits (ask first, evidence in numbers, alternatives, stated unknowns) carry across a family of documents that differ mainly in size and timing.

- **The one-pager.** A proposal short enough to be read in three minutes, used to decide whether something deserves a design doc at all: the problem, the proposed direction, the rough cost, the ask.
- **The working-backwards document.** A practice from Amazon, described by former Amazon executives Colin Bryar and Bill Carr: before building a product, write the press release that would announce it, under a page, followed by a few pages of frequently asked questions. Starting from the customer's experience forces the team to say why anyone would want the thing. By their account most such documents never become products, and that filtering is the process working.
- **The RFC.** A "request for comments" is a design doc circulated to a wide audience, usually for changes that affect many teams or an open-source community, with a defined comment period and a recorded outcome. Python's PEPs are a public example.
- **The postmortem.** Written after an incident: what happened, the impact in numbers, the timeline, the contributing factors and the action items. It is a design doc in reverse, explaining a failure so the system can be changed. [Observability and operations](./observability#blameless-postmortems) covers how to write one and why it must be blameless.
- **The README.** The document a newcomer reads first: what this is, how to run it, how to run its tests, where things are. Write it for someone with no context, and test it by following it on a clean machine.
- **The experiment write-up.** The report of one experiment. Write yours so that it passes the evidence checklist above.

A good machine learning experiment report has four parts:

```text
EXPERIMENT: one-line name, date, author

QUESTION     What we wanted to know, and what we expected. One sentence each.
SETUP        Model, data, the ONE thing that differs between arms, compute
             per arm, seeds, commit hash and config needed to rerun.
RESULT       Mean and spread over seeds for each arm, in a table. The
             difference with an interval. A plot if the shape matters.
             Anything surprising or broken, including runs excluded and why.
WHAT CHANGES What we will do differently because of this, or "nothing,
             and here is why". What to run next.
```

The parts people leave out are the expectation and the consequence. Writing the expectation first protects you from explaining any outcome as what you predicted. Writing the consequence asks whether the experiment was worth running: if no possible result would have changed a decision, it was not.

## Explaining to anyone

This book's goal is that you can explain each topic to anyone. Explaining is a skill separate from understanding, and it can be practiced.

**Adjust depth, never truth.** A simpler explanation leaves things out. It must not put false things in. "A neural network is a function with millions of adjustable numbers, tuned until its outputs match examples" is incomplete and true. "A neural network works like a brain" is a different kind of statement: it invites conclusions that are wrong. The test for a simplification is whether the listener would have to *unlearn* anything when they study further. Omissions get filled in later. Falsehoods have to be removed first.

**Pick the level by asking.** Find out what the person already knows and why they want to know. One question ("have you used a spreadsheet formula?") tells you where to start. Then build from something they already have.

**Use analogies, and say where they stop.** An analogy maps a new structure onto a familiar one. A hash table is like a coat check: you hand over a coat, get a numbered ticket, and the ticket takes the attendant straight to the right hook. That carries the main point, direct lookup without searching. It fails on collisions (a coat check never puts two coats on one hook) and on resizing, and a good explainer says so. An analogy pushed past its limit teaches something false.

**Check understanding by asking for use, not agreement.** "Does that make sense?" always gets a yes. Ask the listener to say it back in their words, or to predict something: "so what would happen if two coats got the same number?" Their answer shows you exactly what landed.

### How "Explain it simply" is built

Every chapter of this book ends its teaching with a section called "Explain it simply", and [How to use this book](../how-to-use) asks you to attempt it from memory before reading it. Those sections are built to a recipe you can use yourself:

1. **Say what the thing is for,** in one sentence with no terms from the field.
2. **Give one analogy** from everyday life that carries the central structure, and only that.
3. **Walk the main mechanism through the analogy** in two or three sentences.
4. **Say why it matters,** or what would go wrong without it.
5. **Remove every word the listener would have to look up.** If a term must stay, define it in the same sentence.

Then test it on someone outside the field, or on an assistant told to play one and to interrupt at every undefined word. Wherever they stop you, the explanation was resting on knowledge you forgot you had. Writing one of these for a paper you just read, or a system you just designed, is the fastest check that you understood it.

## Common traps

- **Believing the abstract.** The abstract is the claim at its most favorable. The tables are the evidence. Compare them.
- **Dismissing everything.** Finding a flaw in the evidence means the claim is unproven, not false. Grade your belief instead of switching it off.
- **Notes copied from the paper.** Copied sentences store nothing you could not get by reopening the PDF. Write the claim, the evidence and your doubt in your own words.
- **A design doc written after the code.** It will defend the decision already made. The value is in being wrong on paper first.
- **Straw-man alternatives.** If none of the rejected options could have won, the section is theater and reviewers will notice.
- **Editing old decision records.** Supersede, do not rewrite. The old record is evidence of what was known then.
- **Simplifying by saying something false.** Leave things out. Do not put wrong things in.

## Explain it simply

A research paper is someone making a case, like a lawyer in court: they believe what they say, and they are showing you their best evidence, not their worst. So you read it in rounds. A quick look to see what is claimed and whether you care. A slower read where you redo the key step yourself. And, only if you will rely on it, a full rebuild where you check every assumption. Along the way you ask what a careful buyer asks: compared with what, was the comparison fair, could this be luck, and what did they not try? Then you write down the claim, the evidence and your doubts in your own words, and come back to the note now and then so it stays.

Writing a design doc is the same thing from the other chair. Before building something hard to undo, you write a short case for your plan: the problem, what you want to build, the other ways you could have done it and why not, what might go wrong and how to back out. You are inviting people to find the hole while fixing it costs an eraser instead of a demolition crew. When the decision is made, you leave a note saying what was decided and why, so the next person does not have to guess.

## Practice questions

1. Describe what you read and what you write down in each of the three passes. Which papers should reach the third?
2. A paper reports that its method scores 91.3 against a baseline's 90.5. List five questions you would ask before believing the method is better.
3. Two methods are exactly equally good, with a seed-to-seed standard deviation of 1 point. Each is run with 3 seeds and the means are compared. Roughly how often will one lead by a point or more, and why does reporting the best of several variants make this worse?
4. What is an ablation, and what does it have to do with confounding?
5. You fail to reproduce a paper's main result on your first attempt. What are the possible explanations, and what would you do before concluding the paper is wrong?
6. Give two good uses and two failure modes of an AI assistant when reading papers. What single rule guards against the failure modes?
7. How does a design doc differ from a specification? When is a design doc not worth writing?
8. Why does a design doc need an "alternatives considered" section and explicit non-goals? What does each prevent?
9. What are the three core parts of an architecture decision record? Why is an accepted record superseded and not edited?
10. Rewrite this sentence for a busy reader: "We have been seeing some performance issues and think it could be worth exploring a caching layer at some point." What did you have to find out to do it?

::: details Answers
1. Pass one (five to ten minutes): title, abstract, figures, headings, conclusion; write the claim in one sentence and a verdict. Pass two (about an hour): the whole paper without proofs; re-derive the key equation or redraw the main figure; write half a page on claim, method, main result and doubts. Pass three (hours to days): reconstruct the argument, test every assumption, read the appendix; write a full note. Only papers you will build on, reproduce, review or base a decision on reach the third.
2. Any five of: was the baseline rerun and tuned with the same budget? Same model size, training steps and data? How many seeds, and what is the spread? Is 91.3 a mean or a best run? Is there an ablation isolating the claimed component? Could the test set be contaminated? Does the gain hold across datasets? What was not tested?
3. About 22% of the time. The difference of two 3-run means has standard deviation $\sqrt{2/3} \approx 0.82$, so one point is only about 1.2 standard deviations. Reporting the best of several variants takes the maximum of several noisy numbers, which is biased upward: the best of ten useless variants beats the baseline by a point about 43% of the time.
4. An ablation removes or replaces one component to measure its contribution. If a method changes several things at once, the improvement cannot be attributed to any one of them: the changes are confounded. An ablation varying only the claimed component is the controlled comparison that separates them.
5. In rough order of likelihood: your bug, an omitted detail (initialization, preprocessing, warmup, which checkpoint), a dependence on scale or data, a reported gain within noise, an error in the paper. First reproduce the baseline's known number, check details against the appendix and released code, start from the smallest version, and run several seeds.
6. Good uses: explaining one step, quizzing you after your own read, listing assumptions to check, filling in background. Failure modes: fluent summaries with wrong numbers or experiments that were not run, never reading the source, outsourcing judgment. The rule: for the claim itself, go back to the paper, and have the assistant point to the section or table so you can open it.
7. A specification states precisely what to build so it can be implemented and checked. A design doc comes earlier and argues for how and why: the approach, the alternatives, the risks. It is not worth writing when the solution is not in doubt, or the decision is small and easy to reverse.
8. Alternatives let reviewers test the reasoning, show the strongest competing option was considered, and tell later readers why the obvious other approach was not taken. Non-goals fix the scope: they stop reviewers and implementers, including agents, from expanding the project, and mark omissions as deliberate.
9. Context, decision and consequences, plus a title and status. An accepted record is history: what was decided, with the knowledge of that time. A reversal is a new numbered record, and the old one is marked superseded with a link, so the reasoning stays readable.
10. For example: "We propose a 60-second cache in front of the product-details query. It runs 1,200 times a second and takes 180 ms at the 95th percentile, 70% of page load time. Please approve by Friday." You had to find out which operation is slow, how slow, how much it matters, what exactly is proposed, and what you want from the reader.
:::

## Further reading

- S. Keshav, [How to Read a Paper](https://www.cs.princeton.edu/courses/archive/fall18/cos561/papers/HowToRead05.pdf), University of Waterloo, first circulated in 2007 and revised since. The three-pass method in three pages, with advice on doing a literature survey.
- Zachary C. Lipton and Jacob Steinhardt, [Troubling Trends in Machine Learning Scholarship](https://arxiv.org/abs/1807.03341v2), arXiv, 2018. Four recurring problems in how machine learning papers argue, with examples.
- Peter Henderson, Riashat Islam, Philip Bachman, Joelle Pineau, Doina Precup and David Meger, [Deep Reinforcement Learning that Matters](https://arxiv.org/abs/1709.06560v3), arXiv, 2017. How much reported results move with seeds, codebases and hyperparameters.
- Cédric Colas, Olivier Sigaud and Pierre-Yves Oudeyer, [How Many Random Seeds? Statistical Power Analysis in Deep Reinforcement Learning Experiments](https://arxiv.org/abs/1806.08295), arXiv, 2018.
- Cal Newport, [The Feynman Notebook Method](https://calnewport.com/the-feynman-notebook-method/), 2015. The notebook story as told by Feynman's biographer James Gleick.
- Malte Ubl, [Design Docs at Google](https://www.industrialempathy.com/posts/design-docs-at-google/), 2020. What goes in a design doc, how long it should be, and when not to write one.
- Michael Nygard, [Documenting Architecture Decisions](https://cognitect.com/blog/2011/11/15/documenting-architecture-decisions), 2011. The original description of architecture decision records.
- [PEP 1: PEP Purpose and Guidelines](https://peps.python.org/pep-0001/), Python Software Foundation. A public RFC process, including its "Rejected Ideas" section.
- Colin Bryar and Bill Carr, [An insider look at Amazon's culture and processes](https://www.aboutamazon.com/md/news/workplace/an-insider-look-at-amazons-culture-and-processes), an excerpt from their 2021 book *Working Backwards*, on the press release and FAQ document.
