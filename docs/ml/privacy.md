---
title: "Privacy in machine learning"
description: "Why anonymization fails, what models leak, differential privacy from the definition to DP-SGD, federated learning, secure aggregation and unlearning."
reviewed: "2026-12-14"
---

# Privacy in machine learning

**Privacy in machine learning** is the study of what a released statistic, model or prediction reveals about the individual people whose data produced it, and of the techniques that limit that leak. The central tool is differential privacy, a definition under which no single person's data can change the output distribution by much.

## Where this fits

A model is a function of its training data, so anything you publish about the model is, indirectly, something you publish about the data. The [supervised learning](./supervised-learning) chapter treats memorizing the training set as a generalization problem. Here it is a disclosure problem: a model that has memorized a patient's record can be made to show it.

The chapter builds on a few others and does not repeat them:

- [Overfitting and regularization](./supervised-learning#overfitting-and-underfitting) and [logistic regression](./linear-models#logistic-regression), which the attacks and defenses below are run on.
- The [Laplace](../math/distributions#laplace) and [normal](../math/distributions#normal) distributions, the noise sources of differential privacy, and [concentration](../math/probability#concentration-markov-chebyshev-and-hoeffding), which explains why noise averages out over many people.
- [Stochastic gradient descent](../math/optimization#stochastic-and-mini-batch-gradient-descent), which DP-SGD modifies, and [gradient aggregation across workers](../distributed-training/data-parallel-and-fsdp#data-parallelism), which federated learning stretches across phones and hospitals.
- [Threat modeling](../software-engineering/security-fundamentals#threat-modeling): every privacy claim is a claim against a particular observer.
- [Diffie-Hellman key exchange](../math/number-theory-and-cryptography#diffie-hellman-key-exchange) and [hash functions](../math/number-theory-and-cryptography#hash-functions-and-what-they-add), the cryptographic building blocks of secure aggregation.

The sibling chapter on [robustness and uncertainty](./robustness-and-uncertainty) covers other ways a deployed model misbehaves.

This chapter teaches how the techniques work and what they do and do not guarantee. It is not legal advice. Laws such as the GDPR in the European Union, HIPAA for United States health data and the CCPA in California are mentioned only to show where the engineering questions come from.

## What privacy means here

Three words get used as if they were one.

- **Security** is about who can reach the system: authentication, access control, encryption in transit and at rest. A breach is someone getting data they were never meant to have.
- **Confidentiality** is about keeping a specific thing secret: the raw records, the model weights, a prompt.
- **Privacy**, in the sense of this chapter, is about what the *intended* outputs reveal about individuals. Nobody broke in. The model was published on purpose, the statistics were released on purpose, and a person's record can still be inferred from them.

A system can be perfectly secure and not private (an encrypted, access-controlled database that answers any count query). Security tools cannot fix that, because the leak travels through the front door.

The working goal: **a model or statistic should let you learn about the population without letting you learn about any one person in it.** "Smokers have a higher cancer risk" is a population fact. "Dana is in the cancer registry" is an individual fact. The whole difficulty is that every population fact is assembled out of individual ones.

### Threat models: who sees what

The right defense depends on what the observer can see. From least to most access:

| The observer sees | Typical observer | What can go wrong |
|---|---|---|
| Predictions only (an API) | Any user of a product | Membership inference, extraction of memorized data |
| The released model weights | Anyone who downloads the model | The same attacks, stronger, with gradients and internals available |
| Gradients or updates during training | The server in federated learning, other parties | Reconstructing training inputs from a single update |
| Released statistics or "anonymized" rows | Analysts, the public | Linkage, differencing, reconstruction |
| The raw data | The data curator, a compromised server | Everything; only access control and encryption help |

A second axis is what the observer already knows. Privacy attacks almost always combine the release with **auxiliary information**: a voter roll, a social media profile, the fact that a colleague was in hospital in March. A defense that assumes an observer who knows nothing is not a defense, because you do not control what other data exists now or later.

## Why "we removed the names" fails

### Quasi-identifiers and linkage

Deleting names, ID numbers and email addresses is called **de-identification**. It fails because the remaining columns can still single a person out. A **quasi-identifier** is an attribute that is not identifying alone but becomes identifying in combination with others: ZIP code, birth date, sex, job title, admission date. A **linkage attack** joins a de-identified table to a second, identified table on the quasi-identifiers they share.

<figure>
<svg viewBox="0 0 360 250" width="360" role="img" aria-label="A hospital table without names and a voter roll with names share the columns ZIP, birth date and sex. Joining on those three columns attaches a name to a diagnosis.">
  <g fill="currentColor" fill-opacity="0.08" stroke="none">
    <rect x="130" y="30" width="220" height="200"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.2">
    <rect x="10" y="30" width="340" height="66"/>
    <path d="M10 52 L350 52 M10 74 L350 74 M130 30 L130 96 M200 30 L200 96 M300 30 L300 96"/>
    <rect x="10" y="164" width="340" height="66"/>
    <path d="M10 186 L350 186 M10 208 L350 208 M130 164 L130 230 M200 164 L200 230 M300 164 L300 230"/>
    <path d="M165 96 L165 164 M250 96 L250 164 M325 96 L325 164" stroke-dasharray="4 3"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="10" y="20">Hospital release (no names)</text>
    <text x="16" y="46" font-weight="bold">diagnosis</text><text x="136" y="46" font-weight="bold">ZIP</text><text x="206" y="46" font-weight="bold">born</text><text x="306" y="46" font-weight="bold">sex</text>
    <text x="16" y="68">arrhythmia</text><text x="136" y="68">02138</text><text x="206" y="68">1945-07-31</text><text x="306" y="68">M</text>
    <text x="16" y="90">asthma</text><text x="136" y="90">02138</text><text x="206" y="90">1962-03-14</text><text x="306" y="90">F</text>
    <text x="16" y="134">join on these columns</text>
    <text x="10" y="156">Voter roll (public, with names)</text>
    <text x="16" y="180" font-weight="bold">name</text><text x="136" y="180" font-weight="bold">ZIP</text><text x="206" y="180" font-weight="bold">born</text><text x="306" y="180" font-weight="bold">sex</text>
    <text x="16" y="202">W. Example</text><text x="136" y="202">02138</text><text x="206" y="202">1945-07-31</text><text x="306" y="202">M</text>
    <text x="16" y="224">A. Sample</text><text x="136" y="224">02138</text><text x="206" y="224">1962-03-14</text><text x="306" y="224">F</text>
  </g>
</svg>
<figcaption>A linkage attack. Neither table is a problem alone. The shaded columns appear in both, and when a combination of their values is unique, the join attaches a name to a diagnosis.</figcaption>
</figure>

The code below performs that join on two tiny made-up tables, then asks the question that decides whether the attack works at scale: how many people are unique on a given set of columns?

```python
import itertools
import math

import numpy as np

hospital = [  # names removed, released as "anonymized"
    {"zip": "02138", "born": "1945-07-31", "sex": "M", "diagnosis": "cardiac arrhythmia"},
    {"zip": "02138", "born": "1962-03-14", "sex": "F", "diagnosis": "asthma"},
    {"zip": "02139", "born": "1962-03-14", "sex": "F", "diagnosis": "type 2 diabetes"},
    {"zip": "02141", "born": "1988-11-02", "sex": "M", "diagnosis": "broken wrist"},
]
voters = [  # public, with names
    {"name": "W. Example", "zip": "02138", "born": "1945-07-31", "sex": "M"},
    {"name": "A. Sample", "zip": "02138", "born": "1962-03-14", "sex": "F"},
    {"name": "B. Sample", "zip": "02139", "born": "1962-03-14", "sex": "F"},
    {"name": "C. Other", "zip": "02141", "born": "1990-01-20", "sex": "M"},
]
QUASI = ("zip", "born", "sex")


def link(released, public, keys=QUASI):
    """Join two tables on the quasi-identifiers. O(n + m) time and space with a hash index."""
    index = {}
    for row in public:
        index.setdefault(tuple(row[k] for k in keys), []).append(row["name"])
    matches = {}
    for row in released:
        names = index.get(tuple(row[k] for k in keys), [])
        if len(names) == 1:                     # exactly one candidate: re-identified
            matches[names[0]] = row["diagnosis"]
    return matches


linked = link(hospital, voters)
assert linked["W. Example"] == "cardiac arrhythmia"
assert len(linked) == 3                         # the fourth patient is not on the voter roll


def fraction_unique(columns):
    """Share of rows whose combination of values appears exactly once. O(n log n)."""
    combo = np.stack(columns, axis=1)
    _, inverse, counts = np.unique(combo, axis=0, return_inverse=True, return_counts=True)
    return float(np.mean(counts[inverse.ravel()] == 1))


rng = np.random.default_rng(0)
people = 100_000
zip_code = rng.integers(0, 50, people)          # 50 ZIP codes, about 2,000 people in each
birth_year = rng.integers(0, 80, people)
birth_day = rng.integers(0, 365, people)
sex = rng.integers(0, 2, people)

assert fraction_unique([zip_code]) == 0.0
assert fraction_unique([zip_code, birth_year, sex]) < 0.01
# Full birth date: 50 * 80 * 365 * 2 = 2.9 million possible cells for 100,000 people.
assert fraction_unique([zip_code, birth_year, birth_day, sex]) > 0.95
```

Each column alone hides you in a crowd of thousands. Together they define 2.9 million cells for 100,000 people, so almost every occupied cell holds one person. Uniqueness comes from the *product* of the column sizes.

### The re-identification results

- **Hospital records and a voter list.** In 1997 Latanya Sweeney, then a graduate student, linked hospital data released for Massachusetts state employees (direct identifiers removed) to the Cambridge voter list, bought for 20 dollars, on ZIP code, birth date and sex, and picked out the record of the state's governor. His hospitalization had been public news, which made him an easier target than an ordinary resident. The method is the point: it needs no hacking, only a second table.
- **Simple demographics.** Sweeney (2000) estimated from 1990 census data that 87% of the United States population was unique on 5-digit ZIP code, sex and full date of birth. A repeat of the analysis on the 2000 census (Golle) found 63%. Either way the combination acts as an ID number for most people. This is why HIPAA's "Safe Harbor" de-identification method does not stop at names: among its 18 identifier types, dates are cut to the year and ZIP codes to their first three digits.
- **Movie ratings.** Narayanan and Shmatikov showed that records in the Netflix Prize data set, ratings from about 500,000 subscribers with names removed, could be matched to public profiles on the Internet Movie Database by an adversary who knew only a little about a subscriber's ratings, even with errors in that knowledge.
- **Location traces.** De Montjoye and colleagues (2013) studied fifteen months of mobile-phone location data for 1.5 million people, recorded hourly at cell-antenna resolution. Four points in space and time were enough to single out about 95% of them.

### High-dimensional data is unique almost everywhere

The last two results have no column that looks like an identifier. The identifier is the record itself. When each person has a long, sparse record (films watched, places visited, items bought, words typed), almost no two people share even a small subset of it, so any few facts an adversary happens to know pick out one row.

```python
rng = np.random.default_rng(1)
users, movies, per_user = 10_000, 2_000, 20
watched = np.zeros((users, movies), dtype=bool)
for u in range(users):
    watched[u, rng.choice(movies, per_user, replace=False)] = True


def pinned_down(known, trials=300):
    """Share of targets who are the ONLY user to have watched `known` of their own movies."""
    unique = 0
    for target in rng.choice(users, trials, replace=False):
        clues = rng.choice(np.flatnonzero(watched[target]), known, replace=False)
        unique += int(watched[:, clues].all(axis=1).sum() == 1)
    return unique / trials


assert pinned_down(1) == 0.0          # one film: about 100 other people watched it too
assert pinned_down(3) > 0.95          # three films: almost always only you
```

One film is shared with about 100 people (10,000 users times 20 films, spread over 2,000 titles). Each extra film cuts the crowd by another factor of 100. Coarsening such data enough to stop this destroys most of its value, so "anonymize the rows and release them" has no good answer for high-dimensional data.

### k-anonymity and l-diversity

The first formal response was to make sure nobody is unique. A table is **k-anonymous** if every combination of quasi-identifier values that appears in it is shared by at least $k$ rows. You get there by **generalizing** (replace age 34 with "30-39", ZIP 02138 with "021**") and **suppressing** rows that still stand out. A linkage attack then lands on a group of $k$ people, not one.

| ZIP | Age | Sex | Diagnosis |
|---|---|---|---|
| 021** | 30-39 | F | flu |
| 021** | 30-39 | F | asthma |
| 021** | 30-39 | F | migraine |
| 021** | 50-59 | M | heart disease |
| 021** | 50-59 | M | heart disease |
| 021** | 50-59 | M | heart disease |

This table is 3-anonymous, and it tells you the diagnosis of every man in his fifties in it. If your neighbor is one of them, you have learned his condition without learning which row is his. This is the **homogeneity attack**: k-anonymity hides *which row* is yours, not *what the row says*.

The patch is **l-diversity**, which means every group must contain at least $l$ well-represented values of the sensitive attribute (Machanavajjhala and colleagues). The first group above is 3-diverse, the second only 1-diverse. It is still not enough:

- **Background knowledge.** If the adversary can rule out values (this person had no fever, so not flu), a diverse group collapses.
- **Skew.** A group that is 90% "HIV positive" in a population where the rate is 1% is diverse by count and still very informative.
- **Composition.** Two k-anonymous releases of overlapping data, generalized differently, can be intersected to shrink the groups.
- **Choosing the quasi-identifiers.** You must know in advance which columns an adversary can link on. For sparse, high-dimensional data the answer is all of them.

```python
released = [
    # (zip, age band, sex) are quasi-identifiers; the last field is sensitive
    ("021**", "30-39", "F", "flu"),
    ("021**", "30-39", "F", "asthma"),
    ("021**", "30-39", "F", "migraine"),
    ("021**", "50-59", "M", "heart disease"),
    ("021**", "50-59", "M", "heart disease"),
    ("021**", "50-59", "M", "heart disease"),
]


def sensitive_values_by_group(table):
    groups = {}
    for *quasi, sensitive in table:
        groups.setdefault(tuple(quasi), []).append(sensitive)
    return groups


def k_anonymity(table):
    return min(len(values) for values in sensitive_values_by_group(table).values())


def l_diversity(table):
    return min(len(set(values)) for values in sensitive_values_by_group(table).values())


assert k_anonymity(released) == 3
assert l_diversity(released) == 1          # one group is homogeneous: everyone in it is exposed
```

The shared weakness: these are properties of the *output table's syntax*. They say nothing about what an adversary with outside knowledge can infer, and they do not survive a second release.

### Aggregates are not automatically safe

The next idea is to release no rows at all, only sums, counts and averages. That fails too, and the simplest failure is the **differencing attack**: two aggregate queries whose populations differ by one person.

```python
salaries = {"Ana": 71_000, "Ben": 64_000, "Chi": 88_000, "Dana": 93_500, "Eli": 59_000}


def total_salary(predicate):
    """An 'aggregates only' interface: it refuses any query that covers fewer than 3 people."""
    rows = [pay for name, pay in salaries.items() if predicate(name)]
    assert len(rows) >= 3, "query refused"
    return sum(rows)


everyone = total_salary(lambda name: True)
all_but_dana = total_salary(lambda name: name != "Dana")
assert everyone - all_but_dana == salaries["Dana"]      # two legal sums, one private value
```

A minimum query size does not help, since both queries are large. Nor is the problem limited to pairs. Dinur and Nissim (2003) proved a **reconstruction** result: if a system answers enough different counting queries accurately enough, an attacker can solve for most of the underlying rows, as if the answers were a system of equations. Overly accurate answers to too many questions destroy privacy. Any defense therefore has to add uncertainty to answers and keep count of how much has been revealed in total. Differential privacy is exactly that pair.

## What models leak

A trained model is one more aggregate of its training data.

### Memorization

A model **memorizes** an example when its behavior on that example depends on having seen that exact example, beyond what it could have learned from the rest of the data. A 1-nearest-neighbor classifier stores the training set outright. A network with more parameters than training points does it less visibly.

Memorization concentrates on **rare and atypical examples**. A typical example is predicted well from what similar examples taught the model, so including it changes little. An outlier (a mislabeled point, a patient with an unusual combination of conditions, a string that appears once) can only be fit by storing it, and outliers are often the people with the most to lose.

### Membership inference

A **membership inference attack** takes a record and a model and decides whether that record was in the model's training set. Membership alone can be the sensitive fact (a model trained on an oncology clinic's patients), and it is the simplest test of leakage: an attacker who cannot tell whether your record was used cannot extract much else about it.

The simplest attack uses one observation: models have lower loss on examples they were trained on. Compute the loss on the candidate record and call it a member if the loss is below a threshold. Shokri and colleagues (2017) introduced membership inference against black-box models; the loss-threshold version was analyzed by Yeom and colleagues (2018). The attacker gets a threshold by training a **shadow model**: its own model, trained the same way on its own data from the same population, for which it knows who is a member.

We measure the attack by its **advantage**: true positive rate minus false positive rate. Zero means guessing; one means perfect.

```python
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def make_records(n, d, seed):
    """Binary labels from a logistic model in which only the first 5 of d features matter."""
    rng = np.random.default_rng(seed)
    w_true = np.zeros(d)
    w_true[:5] = 1.5
    x = rng.normal(size=(n, d))
    y = (rng.random(n) < sigmoid(x @ w_true)).astype(float)
    return x, y


def train_logreg(x, y, l2=0.0, steps=600, lr=0.3):
    """Full-batch gradient descent on mean cross-entropy plus (l2 / 2) * ||w||^2."""
    w = np.zeros(x.shape[1])
    for _ in range(steps):
        w -= lr * (x.T @ (sigmoid(x @ w) - y) / len(y) + l2 * w)
    return w


def example_losses(w, x, y):
    p = np.clip(sigmoid(x @ w), 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def accuracy(w, x, y):
    return float(np.mean((x @ w > 0) == (y == 1)))


def advantage(threshold, losses_in, losses_out):
    """TPR minus FPR of the rule 'loss <= threshold means member'."""
    return float(np.mean(losses_in <= threshold) - np.mean(losses_out <= threshold))


def best_threshold(losses_in, losses_out):
    candidates = np.sort(np.concatenate([losses_in, losses_out]))
    return max(candidates, key=lambda t: advantage(t, losses_in, losses_out))


def membership_attack(train, members, non_members, shadow):
    """Loss-threshold attack. The threshold is tuned on a shadow model that the attacker
    trains on its own data, then applied unchanged to the target model."""
    (sx_in, sy_in), (sx_out, sy_out) = shadow
    w_shadow = train(sx_in, sy_in)
    threshold = best_threshold(example_losses(w_shadow, sx_in, sy_in),
                               example_losses(w_shadow, sx_out, sy_out))
    w = train(*members)
    return advantage(threshold, example_losses(w, *members), example_losses(w, *non_members)), w


def split_four(x, y):
    """Target members, target non-members, and the attacker's two shadow sets."""
    q = len(y) // 4
    parts = [(x[i * q:(i + 1) * q], y[i * q:(i + 1) * q]) for i in range(4)]
    return parts[0], parts[1], (parts[2], parts[3])


# 500 training records, 250 features: plenty of room to memorize.
members, non_members, shadow = split_four(*make_records(2_000, 250, seed=0))

adv_overfit, w_overfit = membership_attack(lambda x, y: train_logreg(x, y, l2=0.0),
                                           members, non_members, shadow)
adv_reg, w_reg = membership_attack(lambda x, y: train_logreg(x, y, l2=1.0),
                                   members, non_members, shadow)


def generalization_gap(w, members, non_members):
    return accuracy(w, *members) - accuracy(w, *non_members)


assert accuracy(w_overfit, *members) == 1.0                  # every training label fit
assert generalization_gap(w_overfit, members, non_members) > 0.25
assert adv_overfit > 0.3

# Regularization narrows the gap, and the attack weakens with it ...
assert generalization_gap(w_reg, members, non_members) < 0.2
assert adv_reg < adv_overfit - 0.08
# ... but it does not go away.
assert adv_reg > 0.15

# Eight times more data for the same model: the gap and the attack nearly vanish.
big_members, big_non_members, big_shadow = split_four(*make_records(16_000, 250, seed=5))
adv_big, w_big = membership_attack(lambda x, y: train_logreg(x, y, l2=0.0),
                                   big_members, big_non_members, big_shadow)
assert generalization_gap(w_big, big_members, big_non_members) < 0.08
assert adv_big < 0.08
```

In this run the unregularized model fits all 500 training labels, scores 73% on new records, and gives the attacker an advantage of 0.34. With L2 regularization the gap falls from 27 points to 16 and the advantage to 0.22. With 4,000 training records the gap is 4 points and the advantage 0.04.

### Overfitting and leakage: linked, not identical

The attack works through the gap between how the model treats seen and unseen records, and shrinking the gap shrinks the attack. Yeom and colleagues prove that overfitting is *sufficient* for membership inference and not *necessary*. Three things keep the two ideas apart:

- **The gap is an average; leakage is about the worst case.** A model can generalize well overall and still have memorized a handful of outliers. Careful evaluations therefore report the true positive rate at a very low false positive rate, not just average advantage.
- **Regularization is not a guarantee.** The regularized model above still leaks at 0.22. Nothing in "we used weight decay and early stopping" bounds what a better attack could do.
- **Leakage needs no generalization failure at all.** A language model that completes a memorized phone number is behaving as trained, with low test loss.

A small train-test gap is good hygiene and weak evidence. A guarantee has to be a property of the training algorithm.

### Attribute inference and model inversion, in brief

**Attribute inference** fills in a missing sensitive field of a known person's record: try each candidate value and see which the model finds most consistent with the rest. **Model inversion** searches for an input that the model scores highly for a given output. Fredrikson, Jha and Ristenpart (2015) used a face recognizer's confidence scores to produce a recognizable image for a named class.

Read these with care. If a model learns that a genetic marker predicts a drug dose, anyone's marker can be guessed from their dose, whether or not they were in the training set. That is a population-level inference. It may be a harm worth preventing, but no training-set privacy technique addresses it, because it does not depend on any individual's participation.

### Training-data extraction from language models

Language models make leakage concrete because their output is text. Carlini and colleagues (2021) showed that GPT-2 could be made to emit hundreds of verbatim training sequences, including names, phone numbers, email addresses, chat logs and code, by generating a large amount of text and using membership-inference-style scoring to pick out the samples most likely to be memorized. Some extracted sequences appeared in only one training document, and larger models were more vulnerable than smaller ones.

Nasr and colleagues (2023) scaled this up. Across open and closed models they recovered gigabytes of training text, and for a production chat model they found a prompting pattern that made it leave its conversational behavior and emit training data at about 150 times its normal rate. The lesson for a builder: tuning a model to behave as an assistant changes what it usually says, not what it has stored.

Extraction gets easier with repetition in the training data (so [deduplication](../llms/pretraining-data#deduplication) is also a privacy measure), with model size and with how unusual the string is. [PII filtering](../llms/pretraining-data#toxicity-and-personal-information) reduces what there is to memorize, imperfectly.

## Differential privacy

Each defense so far described what the *output* should look like (no names, groups of $k$, big query sets), and each fell to an adversary who knew something extra. **Differential privacy** (DP), introduced by Dwork, McSherry, Nissim and Smith in 2006, instead constrains the *algorithm* that produces the output, in a way that holds whatever the adversary knows.

### The definition

Two datasets are **neighbors** if they differ in one person's data: one has your record and the other does not (the add-or-remove version), or your record is swapped for someone else's (the replace version). A **mechanism** $M$ is a randomized algorithm that takes a dataset and produces an output: a noisy count, a table, a trained model.

$M$ is **$\varepsilon$-differentially private** if for every pair of neighbors $D$ and $D'$ and every set $S$ of possible outputs,

$$
\Pr[M(D) \in S] \le e^{\varepsilon} \, \Pr[M(D') \in S] .
$$

The probability is over the mechanism's own coin flips only. Since the condition also holds with $D$ and $D'$ swapped, the two probabilities are within a factor $e^{\varepsilon}$ of each other in both directions. For small $\varepsilon$, $e^{\varepsilon} \approx 1 + \varepsilon$, so $\varepsilon = 0.1$ means every outcome's probability changes by at most about 10%.

<figure>
<svg viewBox="0 0 360 210" width="360" role="img" aria-label="Two overlapping bell-like curves over the same axis of possible outputs: one for the dataset with your record and one for the dataset without it. At every output the two heights differ by at most a factor e to the epsilon.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M20 160 L340 160"/>
    <path d="M20 157 Q130 150 155 50 Q180 150 340 158"/>
    <path d="M20 158 Q175 152 200 50 Q225 150 340 156" stroke-dasharray="6 4"/>
    <path d="M120 160 L120 113" stroke-width="1" stroke-opacity="0.7"/>
  </g>
  <g fill="currentColor">
    <circle cx="120" cy="113" r="3"/><circle cx="120" cy="138" r="3"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="24" y="40">without your record</text>
    <text x="222" y="40">with your record</text>
    <text x="180" y="178" text-anchor="middle">possible outputs of the mechanism</text>
    <text x="180" y="198" text-anchor="middle">heights differ by at most a factor of e^ε</text>
  </g>
</svg>
<figcaption>The definition as a picture. The solid curve is the distribution of outputs on a dataset without you, the dashed one with you. Differential privacy requires the ratio of the two heights to stay between e^-ε and e^ε everywhere, so no output is strong evidence for either dataset.</figcaption>
</figure>

**The $\delta$ relaxation.** Some useful mechanisms, Gaussian noise among them, cannot meet the pure definition. $M$ is **$(\varepsilon, \delta)$-differentially private** if

$$
\Pr[M(D) \in S] \le e^{\varepsilon} \, \Pr[M(D') \in S] + \delta .
$$

A useful, slightly loose reading: the $\varepsilon$ guarantee holds except with probability $\delta$. Since "publish one random person's record" satisfies the definition with $\delta = 1/n$, $\delta$ must be much smaller than one over the dataset size to mean anything.

### What it promises, in plain words

**Your presence in the data changes the probability of any outcome by at most a bounded factor.** Whatever an insurer, employer or stranger might conclude from the release, they would have concluded with almost the same probability had you stayed out. Three consequences follow directly.

- **It bounds what an attacker can learn about you, whatever they already know.** Take an adversary who knows everything about the dataset except whether your record is in it. Seeing the output multiplies their odds on "in" versus "out" by the ratio of the two probabilities above ([Bayes in odds form](../math/probability#bayes-in-odds-form)), so by at most $e^{\varepsilon}$. A weaker adversary learns no more, and linkage has nothing to grab: auxiliary information was already granted.
- **It bounds membership inference.** For any attack, the definition gives $\text{TPR} \le e^{\varepsilon} \, \text{FPR} + \delta$, and the same inequality for the complementary errors. Combining the two bounds the advantage: $\text{TPR} - \text{FPR} \le (e^{\varepsilon} - 1 + 2\delta) / (e^{\varepsilon} + 1)$. At $\varepsilon = 0.1$ no attack beats an advantage of 0.05.
### What it does not promise

- **It does not hide population facts, even ones about you.** If a private study shows smoking causes cancer, a smoker's insurer learns something about them. They would have learned it whether or not that smoker took part. DP protects your *data*, not every *inference about you*.
- **It does not protect secrets shared by many records.** The guarantee is per unit. A trade secret repeated in 10,000 documents, or a family's shared genetic variant, gets only the much weaker group guarantee below.
- **It is not security.** The curator still holds raw data.
- **It says nothing useful if $\varepsilon$ is large.** A factor of $e^{50}$ is not a bound in any practical sense.
- **It is not free.** The noise costs accuracy, most for small groups and rare categories.

### Randomized response: the simplest mechanism

The oldest DP mechanism predates the definition by forty years: Warner (1965) wanted honest answers to embarrassing survey questions, and had each respondent randomize the answer in private so that the interviewer could not tell what any one answer meant. His design used a spinner; the version usually taught today uses coins. Each respondent flips a coin in private. Heads: answer truthfully. Tails: flip again and answer "yes" on heads, "no" on tails. Any single "yes" is deniable, and the population rate is still recoverable.

**Its $\varepsilon$.** A person whose true answer is yes says "yes" with probability $\tfrac12 + \tfrac14 = \tfrac34$. A person whose true answer is no says "yes" with probability $\tfrac14$. Here each person's dataset is one bit and the mechanism's output is their reported answer, so the definition asks for the worst ratio of those probabilities:

$$
\frac{\Pr[\text{say yes} \mid \text{truth yes}]}{\Pr[\text{say yes} \mid \text{truth no}]} = \frac{3/4}{1/4} = 3 = e^{\varepsilon}
\quad\Longrightarrow\quad \varepsilon = \ln 3 \approx 1.1 .
$$

The same ratio holds for "no". In general, telling the truth with probability $p = e^{\varepsilon} / (1 + e^{\varepsilon})$ and lying otherwise gives exactly $\varepsilon$-DP, because $p / (1 - p) = e^{\varepsilon}$.

**Recovering the rate.** If the true yes-rate is $\pi$, the expected fraction of "yes" reports is $p\pi + (1 - p)(1 - \pi) = (1 - p) + (2p - 1)\pi$. Solve for $\pi$:

$$
\hat\pi = \frac{\text{observed yes fraction} - (1 - p)}{2p - 1} .
$$

```python
def randomized_response(truth, epsilon, rng):
    """Report the true bit with probability e^eps / (1 + e^eps), otherwise the opposite bit."""
    keep = rng.random(truth.shape) < math.exp(epsilon) / (1 + math.exp(epsilon))
    return np.where(keep, truth, 1 - truth)


def debias(reports, epsilon):
    p = math.exp(epsilon) / (1 + math.exp(epsilon))
    return (reports.mean() - (1 - p)) / (2 * p - 1)


rng = np.random.default_rng(2)
truth = (rng.random(200_000) < 0.12).astype(int)        # 12% would truthfully say yes
reports = randomized_response(truth, math.log(3), rng)  # the two-coin scheme: p = 3/4

assert abs(reports.mean() - 0.31) < 0.01                # raw yes rate: 0.25 + 0.5 * 0.12
assert abs(debias(reports, math.log(3)) - 0.12) < 0.01  # the population rate is recovered
```

No individual report can be trusted, and the aggregate is accurate: noise that swamps one person averages out over many.

### Sensitivity and the Laplace mechanism

For a numeric query $f$ (a count, a sum, a mean), how much noise is enough? It depends on how much one person can move the answer. The **sensitivity** of $f$ is the largest change in its output between any two neighboring datasets, measured in the L1 norm when the output is a vector:

$$
\Delta f = \max_{D, D' \text{ neighbors}} \lVert f(D) - f(D') \rVert_1 .
$$

Under add-or-remove, a count has sensitivity 1, and so does a histogram, because one person lands in one bin. A sum of values in $[0, B]$ has sensitivity $B$. A sum of unbounded values has infinite sensitivity, which is why private algorithms **clip** inputs to a range first. A mean of $n$ values in $[a, b]$, with $n$ public and neighbors defined by replacement, has sensitivity $(b - a)/n$.

The **Laplace mechanism** releases $f(D)$ plus independent [Laplace](../math/distributions#laplace) noise of scale $b = \Delta f / \varepsilon$ on each coordinate.

**Proof that it is $\varepsilon$-DP.** Let $f$ have $k$ coordinates. The output density at a point $z$ on dataset $D$ is $p_D(z) = \prod_{i=1}^{k} \frac{1}{2b} \exp(-\lvert z_i - f(D)_i \rvert / b)$. For neighbors $D$ and $D'$, the normalizing constants cancel in the ratio:

$$
\frac{p_D(z)}{p_{D'}(z)}
= \prod_{i=1}^{k} \exp\!\left( \frac{\lvert z_i - f(D')_i \rvert - \lvert z_i - f(D)_i \rvert}{b} \right)
\le \prod_{i=1}^{k} \exp\!\left( \frac{\lvert f(D)_i - f(D')_i \rvert}{b} \right)
= \exp\!\left( \frac{\lVert f(D) - f(D') \rVert_1}{b} \right)
\le \exp\!\left( \frac{\Delta f}{b} \right) = e^{\varepsilon} .
$$

The first inequality is the triangle inequality, $\lvert u \rvert - \lvert v \rvert \le \lvert u - v \rvert$, applied per coordinate. The second is the definition of sensitivity. The bound holds at every point $z$, so integrating both densities over any set $S$ gives $\Pr[M(D) \in S] \le e^{\varepsilon} \Pr[M(D') \in S]$. Laplace noise fits because its log-density is linear in distance: shifting the center by $\Delta f$ changes it by at most $\Delta f / b$ everywhere, tails included.

**The accuracy cost.** Laplace noise of scale $b$ has mean absolute value $b$. So the expected error is $\Delta f / \varepsilon$: halving $\varepsilon$ doubles the error. For a mean, $\Delta f \propto 1/n$, so the error is $(b - a)/(n\varepsilon)$ and shrinks with the size of the crowd. Sampling error shrinks only like $1/\sqrt{n}$, so for large $n$ the privacy noise is the smaller of the two. Private statistics are cheap over large populations and expensive over small subgroups.

```python
def laplace_mechanism(value, sensitivity, epsilon, rng, size=None):
    return value + rng.laplace(0.0, sensitivity / epsilon, size)


def private_mean(x, lower, upper, epsilon, rng, size=None):
    """epsilon-DP mean of n values, n public; neighbors differ by replacing one record."""
    clipped = np.clip(x, lower, upper)
    return laplace_mechanism(clipped.mean(), (upper - lower) / len(x), epsilon, rng, size)


def private_histogram(x, bins, epsilon, rng):
    """epsilon-DP counts; neighbors differ by adding or removing one record."""
    counts = np.bincount(x, minlength=bins).astype(float)
    return laplace_mechanism(counts, 1.0, epsilon, rng, size=bins)


rng = np.random.default_rng(3)
ages = rng.integers(18, 91, size=2_000).astype(float)
mean_error = {}
for eps in (0.1, 1.0, 10.0):
    draws = private_mean(ages, 0, 100, eps, rng, size=20_000)     # 20,000 independent releases
    mean_error[eps] = np.abs(draws - ages.mean()).mean()
    assert abs(mean_error[eps] / ((100 / len(ages)) / eps) - 1) < 0.05   # error = sensitivity / eps
assert 9 < mean_error[0.1] / mean_error[1.0] < 11                 # 10x less epsilon, 10x the error

few = ages[:200]
few_error = np.abs(private_mean(few, 0, 100, 1.0, rng, size=20_000) - few.mean()).mean()
assert 9 < few_error / mean_error[1.0] < 11                       # 10x fewer people, 10x the error

blood_type = rng.integers(0, 8, size=5_000)
true_counts = np.bincount(blood_type, minlength=8)
for eps in (0.1, 1.0):
    per_bin_error = np.mean([np.abs(private_histogram(blood_type, 8, eps, rng) - true_counts).mean()
                             for _ in range(3_000)])
    assert abs(per_bin_error * eps - 1.0) < 0.05                  # about 1 / eps per bin, at any n
```

At $\varepsilon = 1$ the mean age of 2,000 people is off by 0.05 years on average, and each histogram count by about 1 person whatever the data size, so a bin holding 3 people is mostly noise and a bin holding 3,000 is nearly exact.

### Checking the inequality

On a tiny domain the definition can be checked exhaustively. Below, randomized response is applied to every dataset of three bits and the worst ratio over all neighbors and outputs is computed exactly. Then the Laplace mechanism is sampled on two neighboring counts and the binned frequencies compared. Last, *bounded* noise is shown to fail: some outputs are possible on one dataset and impossible on its neighbor, a ratio no $\varepsilon$ can cover.

```python
def rr_output_probability(data, output, epsilon):
    """Exact probability that per-bit randomized response turns `data` into `output`."""
    p = math.exp(epsilon) / (1 + math.exp(epsilon))
    return math.prod(p if d == o else 1 - p for d, o in zip(data, output))


def worst_ratio(epsilon, n=3):
    """Largest P[M(x) = o] / P[M(x') = o] over all neighbors x, x' and all outputs o."""
    worst = 0.0
    datasets = list(itertools.product((0, 1), repeat=n))
    for x in datasets:
        for i in range(n):
            neighbor = x[:i] + (1 - x[i],) + x[i + 1:]
            for o in datasets:
                ratio = rr_output_probability(x, o, epsilon) / rr_output_probability(neighbor, o, epsilon)
                worst = max(worst, ratio)
    return worst


for eps in (0.1, 1.0, 3.0):
    assert math.isclose(worst_ratio(eps), math.exp(eps))          # the bound holds and is tight

rng = np.random.default_rng(4)
eps, trials = 0.5, 400_000
edges = np.arange(-4.0, 6.5, 0.5)
on_d = np.histogram(laplace_mechanism(0.0, 1.0, eps, rng, trials), edges)[0]         # true count 0
on_neighbor = np.histogram(laplace_mechanism(1.0, 1.0, eps, rng, trials), edges)[0]  # true count 1
log_ratio = np.abs(np.log(on_d / on_neighbor))
assert eps - 0.05 < log_ratio.max() < eps + 0.05                  # never beyond eps, up to sampling

uniform_d = np.histogram(0.0 + rng.uniform(-2, 2, trials), edges)[0]
uniform_neighbor = np.histogram(1.0 + rng.uniform(-2, 2, trials), edges)[0]
assert np.any((uniform_d > 0) & (uniform_neighbor == 0))          # an output that gives it away
```

### The Gaussian mechanism

For vector-valued queries such as gradients, [Gaussian](../math/distributions#normal) noise is preferred, because it scales with the **L2 sensitivity** $\Delta_2 f = \max \lVert f(D) - f(D') \rVert_2$, which for a long vector is much smaller than the L1 sensitivity. The classical statement (Dwork and Roth, Theorem 3.22): for $0 < \varepsilon < 1$, adding independent $\mathcal{N}(0, \sigma^2)$ noise to each coordinate with

$$
\sigma \ge \frac{\Delta_2 f \, \sqrt{2 \ln(1.25/\delta)}}{\varepsilon}
$$

is $(\varepsilon, \delta)$-DP. It cannot be pure $\varepsilon$-DP: the Gaussian's log-density is quadratic in distance, so far in the tail the ratio between the two shifted curves exceeds any fixed $e^{\varepsilon}$. The $\delta$ pays for that tail.

### Three structural properties

**Post-processing immunity.** If $M$ is $(\varepsilon, \delta)$-DP and $g$ is any function that does not look at the raw data, then $g(M(D))$ is $(\varepsilon, \delta)$-DP. The reason is one line: the event "$g(M(D)) \in S$" is the event "$M(D) \in g^{-1}(S)$", and the definition already covers every set of outputs. You can round private counts, clamp them, train another model on them or hand them to an adversary with unlimited compute, and the guarantee stands. A model trained with DP stays DP however it is queried, fine-tuned on public data or distilled.

**Group privacy.** If two datasets differ in $k$ records, walk from one to the other one record at a time. The factors multiply, so an $\varepsilon$-DP mechanism gives $k\varepsilon$ for groups of size $k$: $\varepsilon = 1$ for one record is $\varepsilon = 20$ for a user who contributed 20 records. This is why the **unit of privacy** matters. Example-level DP protects one row. User-level DP defines neighbors as differing in all of one user's data, and is the meaningful guarantee when users contribute many rows.

**Composition.** Running two mechanisms on the same data and releasing both outputs leaks more than either alone. **Basic composition** says the parameters add: $k$ mechanisms that are each $(\varepsilon, \delta)$-DP are together $(k\varepsilon, k\delta)$-DP. For pure DP the proof is that the joint density is a product, so the ratios multiply. This is the property k-anonymity lacked, and it makes $\varepsilon$ a **privacy budget**: a finite quantity that every query, training run and hyperparameter sweep on the same data spends. When it is gone, the honest options are to stop answering or to admit the guarantee has weakened.

Basic composition is pessimistic. **Advanced composition** (Dwork, Rothblum and Vadhan) shows that for any slack $\delta' > 0$, $k$ uses of an $(\varepsilon, \delta)$-DP mechanism are $(\varepsilon', k\delta + \delta')$-DP with

$$
\varepsilon' = \varepsilon \sqrt{2k \ln(1/\delta')} + k\varepsilon(e^{\varepsilon} - 1) .
$$

For small $\varepsilon$ the total grows like $\sqrt{k}$, not $k$. A training run makes thousands of noisy releases, so the difference decides whether private deep learning is feasible. A **privacy accountant** goes further: it tracks a finer description of each step's privacy loss than the pair $(\varepsilon, \delta)$ (Renyi DP, zero-concentrated DP, or the full privacy-loss distribution), composes that, and converts to $(\varepsilon, \delta)$ once at the end.

```python
def basic_composition(epsilon, k):
    return k * epsilon


def advanced_composition(epsilon, k, delta_slack):
    return (math.sqrt(2 * k * math.log(1 / delta_slack)) * epsilon
            + k * epsilon * (math.exp(epsilon) - 1))


assert basic_composition(0.01, 1_000) == 10.0
assert advanced_composition(0.01, 1_000, 1e-6) < 1.8      # same 1,000 releases, far less budget
assert advanced_composition(1.0, 10, 1e-6) > basic_composition(1.0, 10)   # no help when eps is large
```

**Amplification by subsampling.** If a mechanism runs on a random sample that includes each record with probability $q$, your record is usually not in the input at all: an $\varepsilon$-DP mechanism on the sample is $\ln(1 + q(e^{\varepsilon} - 1))$-DP on the full data, about $q\varepsilon$ for small $\varepsilon$. Mini-batch training gets this for free, provided the sampling really is random and stays secret.

### Central and local

Who adds the noise?

- In **central DP** a trusted curator holds the raw data and adds noise to the output, as in the Laplace examples. You must trust the curator and its security.
- In **local DP** each person randomizes their own data before it leaves their device, as in randomized response. The collector never sees a true value.

Local DP costs a great deal of accuracy. In the central model one draw of noise of size about $1/\varepsilon$ is added to a sum over $n$ people, so the error in a proportion is about $1/(n\varepsilon)$. In the local model each of the $n$ reports carries its own noise, and independent noises add up like $\sqrt{n}$, so the error is about $1/(\varepsilon\sqrt{n})$: worse by a factor of $\sqrt{n}$.

```python
rng = np.random.default_rng(5)
n, eps = 10_000, 1.0
central_error, local_error = [], []
for _ in range(2_000):
    bits = (rng.random(n) < 0.3).astype(int)
    central_error.append(abs(laplace_mechanism(bits.mean(), 1 / n, eps, rng) - bits.mean()))
    local_error.append(abs(debias(randomized_response(bits, eps, rng), eps) - bits.mean()))

assert np.mean(local_error) > 50 * np.mean(central_error)        # about sqrt(n) = 100 times worse
```

With 10,000 people the local estimate is about 80 times noisier. Local DP therefore suits organizations with very many users asking simple questions about common items. Google's RAPPOR (Erlingsson, Pihur and Korolova, 2014) built on randomized response to collect statistics from client software, and Apple has described using local DP to learn popular emoji and newly common words. The best-known central deployment is the 2020 United States Census, whose redistricting data was produced by adding noise under zero-concentrated DP accounting and post-processing the noisy tables into consistent ones. Secure aggregation, below, is a middle path: central accuracy without a party who sees individual values.

## Choosing epsilon honestly

$\varepsilon$ is a worst-case bound on a log-odds shift, and it helps to translate.

| $\varepsilon$ | Max factor $e^{\varepsilon}$ | A 50% prior belief can move to at most | Max attack advantage |
|---|---|---|---|
| 0.1 | 1.11 | 52.5% | 0.05 |
| 1 | 2.72 | 73% | 0.46 |
| 3 | 20 | 95% | 0.91 |
| 8 | 2,981 | 99.97% | 0.9993 |

The third column is $e^{\varepsilon} / (1 + e^{\varepsilon})$ and the fourth is $(e^{\varepsilon} - 1)/(e^{\varepsilon} + 1)$. At $\varepsilon = 8$ the formal guarantee permits an attacker to become nearly certain.

So what do the large values used in practice mean? Deep learning results often use $\varepsilon$ between 1 and 10, and Google researchers describing private training for a phone keyboard call $\varepsilon$ of 1 or below strong and values around 10 reasonable. The defensible reading has two parts. First, the bound is a worst case over all datasets, all records and an adversary who knows everything else and sees every training step; real attacks are usually far weaker than it permits (in the experiment below, a model with $\varepsilon \approx 3$ gives a measured advantage near 0.1, against a ceiling of 0.9). Second, that gap is empirical, not guaranteed. A large-$\varepsilon$ model "empirically resists known attacks", which is useful and weaker than the mathematics of small $\varepsilon$. Do not describe it in the vocabulary of the strong guarantee.

**How to report a privacy claim.** "We use differential privacy" with no numbers conveys nothing. A complete claim states:

1. **The unit of privacy** (one example, one user, one user-day) and the neighbor relation.
2. **$\varepsilon$ and $\delta$**, with $\delta$ well below one over the number of units.
3. **The accounting method**: which accountant, and whether the sampling it assumes is the sampling that was run.
4. **The scope of the budget**: does it include hyperparameter tuning, earlier model versions and other releases from the same data?
5. **The trust model**: central, local, or distributed with secure aggregation, and what was treated as public.

## DP-SGD

Training a model is a long sequence of queries to the data: each gradient step asks "what is the average gradient on this batch?". **DP-SGD** (Abadi and colleagues, 2016) makes each of those queries differentially private and lets composition and post-processing do the rest. If every gradient the optimizer sees is a DP release, then the final weights, and anything computed from them, are DP.

A gradient is a sum over examples, so the Gaussian mechanism applies once its sensitivity is bounded. One example's gradient can be arbitrarily large, so DP-SGD bounds it by force.

1. **Per-example gradients.** Compute $g_i = \nabla_w \ell(w; x_i, y_i)$ separately for each example in the batch, not just their average.
2. **Clip.** Scale each one down to L2 norm at most $C$: $\bar g_i = g_i / \max(1, \lVert g_i \rVert_2 / C)$. Now adding or removing one example changes the sum by at most $C$.
3. **Add noise.** Sum the clipped gradients and add Gaussian noise with standard deviation $\sigma C$ per coordinate. $\sigma$ is called the **noise multiplier**.
4. **Step.** Divide by the batch size $B$ and take an ordinary optimizer step:

$$
\tilde g = \frac{1}{B} \left( \sum_{i \in \text{batch}} \bar g_i + \mathcal{N}(0, \sigma^2 C^2 I) \right), \qquad w \leftarrow w - \eta \, \tilde g .
$$

5. **Account.** An accountant composes the privacy cost of all steps, using subsampling amplification for mini-batches, and reports the total $(\varepsilon, \delta)$.

<figure>
<svg viewBox="0 0 360 230" width="360" role="img" aria-label="DP-SGD step. Per-example gradients of different lengths are clipped to a ball of radius C, summed, Gaussian noise is added, and the result is averaged for the update.">
  <defs><marker id="ah-priv-dp" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <circle cx="80" cy="115" r="45" stroke-dasharray="4 3"/>
    <path d="M80 115 L108 95" marker-end="url(#ah-priv-dp)"/>
    <path d="M80 115 L58 140" marker-end="url(#ah-priv-dp)"/>
    <path d="M80 115 L103 76" marker-end="url(#ah-priv-dp)"/>
    <path d="M103 76 L128 34" stroke-opacity="0.4" stroke-dasharray="3 3" marker-end="url(#ah-priv-dp)"/>
    <rect x="180" y="28" width="170" height="30" rx="4"/>
    <rect x="180" y="82" width="170" height="30" rx="4"/>
    <rect x="180" y="136" width="170" height="30" rx="4"/>
    <rect x="180" y="190" width="170" height="30" rx="4"/>
    <path d="M265 58 L265 80" marker-end="url(#ah-priv-dp)"/>
    <path d="M265 112 L265 134" marker-end="url(#ah-priv-dp)"/>
    <path d="M265 166 L265 188" marker-end="url(#ah-priv-dp)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">
    <text x="10" y="16">per-example gradients</text>
    <text x="52" y="178">radius C</text>
    <text x="10" y="200">the long one is cut</text>
    <text x="10" y="216">back to the circle</text>
    <text x="265" y="47" text-anchor="middle">1. clip each to norm C</text>
    <text x="265" y="101" text-anchor="middle">2. sum over the batch</text>
    <text x="265" y="155" text-anchor="middle">3. add noise N(0, σ²C²)</text>
    <text x="265" y="209" text-anchor="middle">4. divide by B, step</text>
  </g>
</svg>
<figcaption>One DP-SGD step. Clipping bounds how far any single example can move the sum (its sensitivity is C), and the Gaussian noise is scaled to that bound. Short gradients pass through unchanged.</figcaption>
</figure>

### Why it costs accuracy and compute

- **Clipping biases the gradient.** The clipped average is no longer the true gradient. Examples with large gradients, which are often the hard or rare ones, get the least say. That is the mechanism working as designed (outliers are what would be memorized), and it is why DP-SGD tends to hurt accuracy most on rare subgroups.
- **Noise grows with dimension.** The noise vector has norm about $\sigma C \sqrt{d}$ for $d$ parameters. The clipped signal has norm at most $B \cdot C$. The signal-to-noise ratio of a step therefore scales like $B / (\sigma \sqrt{d})$.
- **Per-example gradients are expensive.** Ordinary backpropagation produces only the batch sum. Materializing $B$ separate gradients takes $B$ times the memory for those tensors. Tricks that compute each example's gradient *norm* without the full gradient (Li and colleagues, 2022, do this for linear layers) bring the cost close to ordinary training.
- **Tuning spends budget.** Every hyperparameter trial on the private data is another release.

### What helps

Each of these follows from the signal-to-noise ratio $B / (\sigma\sqrt{d})$.

- **Large batches.** The signal grows with $B$ and the noise does not. Private training commonly uses batches of thousands.
- **Pretrain on public data, fine-tune privately.** A model that already has good features needs only a few small, low-noise-tolerant steps from the private data. Li and colleagues (2022) found that large pretrained language models, fine-tuned with well-chosen DP-SGD hyperparameters, come close to non-private baselines. The privacy guarantee then covers the fine-tuning data only, and it assumes the "public" data really is acceptable to treat as public.
- **Fewer trainable parameters.** Smaller $d$ means less noise. Updating only adapters such as [LoRA](../llms/fine-tuning#parameter-efficient-fine-tuning-lora) matrices fits naturally. Yu and colleagues (2022) privately fine-tuned RoBERTa-Large this way to 87.8% accuracy on the MNLI benchmark at $\varepsilon = 6.7$, against 90.2% without privacy.
- **More data.** Noise is fixed per step while signal grows with the number of examples. DP is a tax that large datasets barely notice and small ones cannot pay.

### DP-SGD on logistic regression

The version below uses the full dataset as the batch at every step, which keeps the accounting short enough to write out exactly. Each step is a Gaussian mechanism with sensitivity $C$ and noise $\sigma C$. In **zero-concentrated DP** (Bun and Steinke), such a release costs $\rho = 1/(2\sigma^2)$, costs add under composition, and a total of $\rho$ converts to $(\rho + 2\sqrt{\rho \ln(1/\delta)}, \delta)$-DP. With $T$ steps, $\rho = T / (2\sigma^2)$. Real implementations use random mini-batches and an accountant that also credits subsampling amplification, which buys a better $\varepsilon$ for the same noise.

```python
def clip_rows(g, clip):
    """Scale each row down so its L2 norm is at most `clip`. Short rows are untouched."""
    norms = np.linalg.norm(g, axis=1, keepdims=True)
    return g / np.maximum(1.0, norms / clip)


assert np.allclose(clip_rows(np.array([[3.0, 4.0], [0.3, 0.4]]), 1.0), [[0.6, 0.8], [0.3, 0.4]])


def dp_gradient_descent(x, y, noise_multiplier, rng, clip=1.0, steps=100, lr=4.0):
    """Full-batch DP-SGD for logistic regression. O(steps * n * d) time, O(n * d) space."""
    n, d = x.shape
    w = np.zeros(d)
    for _ in range(steps):
        per_example = (sigmoid(x @ w) - y)[:, None] * x              # one gradient per row
        total = clip_rows(per_example, clip).sum(axis=0)             # sensitivity: clip
        total += rng.normal(0.0, noise_multiplier * clip, d)         # Gaussian mechanism
        w -= lr * total / n                                          # n is treated as public
    return w


def epsilon_spent(noise_multiplier, steps, delta):
    """Accountant for `steps` full-batch Gaussian releases, through zero-concentrated DP."""
    rho = steps / (2 * noise_multiplier ** 2)
    return rho + 2 * math.sqrt(rho * math.log(1 / delta))


def max_advantage(epsilon, delta):
    """No membership attack on an (epsilon, delta)-DP model can exceed this advantage."""
    return (math.exp(epsilon) - 1 + 2 * delta) / (math.exp(epsilon) + 1)


SIGMA, DELTA = 16.0, 1e-5
eps_dp = epsilon_spent(SIGMA, steps=100, delta=DELTA)
assert 3.1 < eps_dp < 3.3


def dp_attack(members, non_members, shadow, seed, features=None):
    """Train with DP-SGD (optionally on the first `features` columns only) and attack it."""
    if features is not None:
        cut = lambda part: (part[0][:, :features], part[1])
        members, non_members, shadow = cut(members), cut(non_members), (cut(shadow[0]), cut(shadow[1]))
    rng = np.random.default_rng(seed)
    adv, w = membership_attack(lambda x, y: dp_gradient_descent(x, y, SIGMA, rng),
                               members, non_members, shadow)
    return adv, accuracy(w, *non_members)


# The same 500 records and 250 features as the membership experiment, three noise seeds.
dp_runs = [dp_attack(members, non_members, shadow, seed) for seed in (10, 11, 12)]
adv_dp = float(np.mean([r[0] for r in dp_runs]))
acc_dp = float(np.mean([r[1] for r in dp_runs]))

assert adv_dp < adv_reg - 0.05 and adv_dp < 0.5 * adv_overfit      # the attack weakens
assert adv_dp <= max_advantage(eps_dp, DELTA)                      # and sits far below the ceiling
assert acc_dp < accuracy(w_reg, *non_members) - 0.05               # privacy was paid for in accuracy

# Fewer trainable parameters: suppose public knowledge says only the first 20 features matter.
small_runs = [dp_attack(members, non_members, shadow, seed, features=20) for seed in (10, 11, 12)]
adv_small = float(np.mean([r[0] for r in small_runs]))
acc_small = float(np.mean([r[1] for r in small_runs]))
assert acc_small > 0.8 and acc_small > acc_dp + 0.1
assert adv_small < 0.05

# More data: the same 250-parameter model, the same epsilon, 4,000 records.
adv_big_dp, acc_big_dp = dp_attack(big_members, big_non_members, big_shadow, seed=13)
assert acc_big_dp > 0.78 and adv_big_dp < 0.08
```

With $\sigma = 16$ and 100 steps the model is $(3.2, 10^{-5})$-DP at the level of one record. On 500 records and 250 parameters, the attack's advantage drops to about 0.13 (from 0.34 unregularized and 0.22 regularized), and test accuracy drops to about 63% (from 75%). That is what privacy costs on a small dataset with a large model. Restricting training to 20 features, as public pretraining or an adapter would, brings accuracy to about 85%, better than the non-private 250-feature model, with the attack at chance. With 4,000 records the full model reaches about 82% at the same $\varepsilon$.

## Federated learning

**Federated learning** trains a shared model across many clients (phones, hospitals, banks) that keep their raw data locally and send only model updates to a coordinating server. It answers a different question from DP. DP limits what the *output* reveals. Federation limits where the *raw data* goes.

### Federated averaging

The standard algorithm is **federated averaging** (FedAvg; McMahan and colleagues, 2017). One round:

1. The server sends the current global model $w$ to a sample of clients.
2. Each client $k$ starts from $w$ and runs $E$ local steps of SGD on its own data, reaching $w_k$.
3. Each client sends back its update $\Delta_k = w_k - w$.
4. The server averages the updates, weighted by client data size $n_k$, and applies them: $w \leftarrow w + \sum_k \frac{n_k}{n} \Delta_k$.

With $E = 1$ and every client participating, the average of the clients' one-step updates is exactly one step on the pooled gradient, the same identity that makes [data-parallel training](../distributed-training/data-parallel-and-fsdp#data-parallelism) exact. FedAvg's contribution is $E > 1$: do more work per round so fewer rounds are needed.

**Communication is the bottleneck.** Across phones, each round means a download and an upload of the whole model over a slow link, from devices that are only sometimes available. Total cost is roughly rounds times participating clients times model size, so the levers are fewer rounds (more local steps), smaller messages (compressed or quantized updates) and fewer clients per round. McMahan and colleagues reported 10 to 100 times fewer communication rounds than synchronized SGD.

**Client drift.** Local steps have a price when clients' data differs, which it always does: people type differently, hospitals see different patients. Each client's local steps head toward the minimum of its *own* loss, and the average of the drifted endpoints is not the minimizer of the pooled loss. With identically distributed clients the local optima nearly coincide and drift is harmless.

```python
def make_clients(k, n_per, d, heterogeneity, seed):
    """Linear-regression clients. heterogeneity = 0 gives identically distributed clients;
    larger values give each client its own feature scales and its own true weights."""
    rng = np.random.default_rng(seed)
    w_star = rng.normal(size=d)
    clients = []
    for _ in range(k):
        x = rng.normal(size=(n_per, d)) * np.exp(heterogeneity * rng.normal(size=d))
        w_client = w_star + heterogeneity * rng.normal(size=d)
        clients.append((x, x @ w_client + 0.1 * rng.normal(size=n_per)))
    return clients


def centralized_solution(clients):
    """Least squares on the pooled data: what you would get if the data could be collected."""
    x = np.vstack([c[0] for c in clients])
    y = np.concatenate([c[1] for c in clients])
    return np.linalg.lstsq(x, y, rcond=None)[0]


def local_training(w, x, y, local_steps, lr):
    for _ in range(local_steps):
        w = w - lr * x.T @ (x @ w - y) / len(y)
    return w


def fedavg(clients, rounds, local_steps, lr=0.02):
    """Federated averaging, all clients each round, equal client sizes.
    Communication: rounds * clients * 2 * d numbers. Returns the model after every round."""
    w = np.zeros(clients[0][0].shape[1])
    history = []
    for _ in range(rounds):
        updates = [local_training(w, x, y, local_steps, lr) - w for x, y in clients]
        w = w + np.mean(updates, axis=0)
        history.append(w.copy())
    return history


def rounds_to_reach(history, target, tol=0.05):
    for r, w in enumerate(history, start=1):
        if np.linalg.norm(w - target) < tol:
            return r
    return None


iid = make_clients(8, 200, 5, heterogeneity=0.0, seed=6)
iid_target = centralized_solution(iid)
iid_1 = fedavg(iid, rounds=300, local_steps=1)
iid_20 = fedavg(iid, rounds=300, local_steps=20)
assert np.linalg.norm(iid_1[-1] - iid_target) < 0.01           # approaches the centralized solution
assert np.linalg.norm(iid_20[-1] - iid_target) < 0.01          # local steps are harmless here ...
assert rounds_to_reach(iid_20, iid_target) * 10 < rounds_to_reach(iid_1, iid_target)   # ... and save rounds

non_iid = make_clients(8, 200, 5, heterogeneity=0.7, seed=6)
target = centralized_solution(non_iid)
drift_1 = np.linalg.norm(fedavg(non_iid, 600, local_steps=1)[-1] - target)
drift_5 = np.linalg.norm(fedavg(non_iid, 600, local_steps=5)[-1] - target)
drift_20 = np.linalg.norm(fedavg(non_iid, 600, local_steps=20)[-1] - target)
assert drift_1 < 0.01                                          # one local step: still exact
assert drift_1 < drift_5 < drift_20 and drift_20 > 0.2         # more local work, more drift
```

With identical clients, 20 local steps reach the centralized solution in 11 rounds where one step needs 215. With heterogeneous clients, 20 local steps settle 0.28 away from it, and extra rounds do not help because the algorithm has converged to the wrong point. Remedies include fewer local steps, smaller local learning rates, and methods such as SCAFFOLD (Karimireddy and colleagues, 2020), in which each client corrects its local direction by an estimate of how its gradient differs from the global one.

### Federation alone is not privacy

"The data never leaves the device" is true and incomplete, because the update is a function of the data. For a single example, the gradient of logistic regression is $(p - y)\,x$: the input itself, scaled by one number. For deep networks, Zhu, Liu and Han (2019) showed that an observer holding one client's gradient can search for an input whose gradient matches it and recover training images nearly pixel for pixel and text token by token. This is called **gradient inversion**. Averaging over a local batch and several local steps makes it harder, not impossible, and the final federated model memorizes like any other.

Federated learning is best understood as **data minimization**: the server never stores raw data and can discard updates after aggregation. That is a real reduction in exposure. Formal guarantees come from two additions.

### Secure aggregation

The server needs only the *sum* of the updates. **Secure aggregation** is a protocol that lets it compute that sum while seeing nothing else. The core trick is pairwise masks that cancel.

Every pair of clients $i$ and $j$ agrees on a random mask vector $m_{ij}$. The client with the smaller index adds it to its update and the other subtracts it. Client $i$ sends

$$
u_i + \sum_{j > i} m_{ij} - \sum_{j < i} m_{ji} \pmod{R} .
$$

Each masked update looks uniformly random to the server. In the sum over all clients, every $m_{ij}$ appears once with a plus and once with a minus, so the masks vanish and the true total remains. Arithmetic is modulo a fixed $R$ on quantized updates, so a masked value carries no trace of its size. Each pair derives its mask from a shared secret established by [Diffie-Hellman key exchange](../math/number-theory-and-cryptography#diffie-hellman-key-exchange) and expanded by a pseudorandom generator, so no mask vectors are ever sent.

```python
MOD = 2 ** 32


def pairwise_masks(n_clients, dim, round_seed):
    """One mask vector per client. Each pair (i, j) shares a seed (here derived from the
    indices; in the real protocol, from a Diffie-Hellman exchange): i adds, j subtracts."""
    masks = np.zeros((n_clients, dim), dtype=np.uint64)
    for i in range(n_clients):
        for j in range(i + 1, n_clients):
            shared = np.random.default_rng([round_seed, i, j]).integers(0, MOD, dim, dtype=np.uint64)
            masks[i] = (masks[i] + shared) % MOD
            masks[j] = (masks[j] + MOD - shared) % MOD
    return masks


rng = np.random.default_rng(7)
updates = rng.integers(0, 1_000, size=(5, 4), dtype=np.uint64)     # quantized client updates
masked = (updates + pairwise_masks(5, 4, round_seed=42)) % MOD     # what the server receives

assert np.array_equal(masked.sum(axis=0) % MOD, updates.sum(axis=0))   # the sum is exact
assert np.all(masked[0] != updates[0])                                 # one client's message is noise

# If client 0 drops out after masking, its partners' masks no longer cancel.
assert not np.array_equal(masked[1:].sum(axis=0) % MOD, updates[1:].sum(axis=0))

# Why hiding individual updates matters: a single-example gradient is the input, rescaled.
x_one, y_one = members[0][0], members[1][0]
grad_one = (sigmoid(x_one @ w_reg) - y_one) * x_one
cosine = abs(grad_one @ x_one) / (np.linalg.norm(grad_one) * np.linalg.norm(x_one))
assert math.isclose(cosine, 1.0)
```

The dropout assert is the practical difficulty: phones drop out constantly, and a missing client leaves uncancelled masks that wreck the sum. In the protocol of Bonawitz and colleagues (2017), clients split their seeds into shares held by the other clients, so the survivors can reconstruct exactly the masks needed to repair the sum. It tolerates dropouts and a curious or malicious server, at a modest communication overhead (about 1.7 times for a thousand clients and million-dimensional vectors). The cost is protocol complexity, extra message rounds, and per-client work that grows with the group size.

<figure>
<svg viewBox="0 0 360 240" width="360" role="img" aria-label="Federated averaging with secure aggregation. Three clients keep their data and send masked updates to a server. The pairwise masks cancel in the sum, so the server learns only the total update.">
  <defs><marker id="ah-priv-fl" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="80" y="14" width="200" height="44" rx="5"/>
    <rect x="8" y="150" width="108" height="44" rx="5"/>
    <rect x="126" y="150" width="108" height="44" rx="5"/>
    <rect x="244" y="150" width="108" height="44" rx="5"/>
    <path d="M62 150 L130 60" marker-end="url(#ah-priv-fl)"/>
    <path d="M180 150 L180 60" marker-end="url(#ah-priv-fl)"/>
    <path d="M298 150 L230 60" marker-end="url(#ah-priv-fl)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="180" y="33">server: sees only the sum</text>
    <text x="180" y="50">u1 + u2 + u3</text>
    <text x="62" y="169">client 1</text><text x="62" y="186">data stays here</text>
    <text x="180" y="169">client 2</text><text x="180" y="186">data stays here</text>
    <text x="298" y="169">client 3</text><text x="298" y="186">data stays here</text>
    <text x="76" y="118" text-anchor="end">u1+m12+m13</text>
    <text x="186" y="110" text-anchor="start">u2-m12+m23</text>
    <text x="284" y="124" text-anchor="start">u3-m13-m23</text>
    <text x="180" y="218">each message alone looks random;</text>
    <text x="180" y="234">every mask appears once with + and once with -</text>
  </g>
</svg>
<figcaption>Federated averaging with secure aggregation. Raw data stays on each client. The server receives masked updates that are individually meaningless and add up to the true total, which it uses for the averaging step.</figcaption>
</figure>

### Combining it with differential privacy

Secure aggregation does nothing about what the sum, and the model built from sums, reveals. The full design stacks three layers, each covering a different observer:

- **Federation** keeps raw data off the server.
- **Secure aggregation** keeps individual updates from the server.
- **Differential privacy** bounds what the aggregates and the final model reveal to anyone. Each client's whole update is clipped to norm $C$ (this is DP-SGD with a *client* in the role of an example, giving user-level DP), and Gaussian noise is added to the sum, either by the server or in pieces by the clients before masking, so that even the server sees only a noisy total.

Google has described its phone keyboard's next-word models as a deployment of this kind: trained by federated learning with a formal user-level DP guarantee, reporting $\varepsilon$ values from just under 1 to about 14 depending on the model, with secure aggregation used for some of them.

### Cross-device and cross-silo

**Cross-device** federation involves millions of phones or browsers, each with little data, rarely available and unreliable. Scale is what makes user-level DP affordable there. **Cross-silo** federation involves a handful to a few hundred organizations, such as hospitals or banks, each with a large dataset and reliable machines, all participating in every round. The motivation is usually legal or competitive, heterogeneity between silos is severe, and with so few participants an aggregate hides little, so cryptographic protections and per-record DP inside each silo matter more.

## Other tools, in brief

These tools protect data *while it is being computed on*. None limits what the result reveals: an encrypted computation of an overfit model produces the same overfit model.

| Tool | What it protects | What it costs |
|---|---|---|
| **Homomorphic encryption** | The server computes on ciphertexts and never sees inputs or outputs in the clear | Orders of magnitude slower than plaintext; limited operations (non-linearities are hard); large ciphertexts |
| **Secure multi-party computation** | Several parties compute a joint function; each learns only the output | Heavy communication between parties; guarantees depend on how many parties may collude |
| **Trusted execution environments** | Code and data run in a hardware-isolated enclave that the machine's operator cannot read | Trust moves to the chip maker; side-channel attacks; limited memory and accelerator support |
| **Synthetic data** | Analysts work on generated records, not real ones | Private only if the generator was trained with a formal guarantee; fidelity loss, especially in rare subgroups |

**Homomorphic encryption** is a scheme in which adding or multiplying ciphertexts yields a ciphertext of the sum or product of the plaintexts; it suits small inference workloads far better than training. **Secure multi-party computation** splits each value into random shares that individually reveal nothing (split $x$ into $x_1 + x_2 + x_3 \pmod{R}$ with two shares random, and parties can add shared values locally); secure aggregation is a special-purpose member of this family. **Trusted execution environments** are the pragmatic choice when the workload is too large for cryptography: near-native speed, with a guarantee resting on hardware, not mathematics.

**Synthetic data** deserves the most caution. A generative model fit to real records can memorize and reproduce them, like any model, and "no row corresponds to a real person" is the same kind of syntactic claim as "we removed the names". Synthetic data is private exactly when its generator is, for example a model trained with DP-SGD; post-processing immunity then makes every sample safe to release. ([Synthetic data in pretraining](../llms/pretraining-data#synthetic-data) has different goals.)

## Machine unlearning

Laws such as the GDPR give people a right to have their personal data erased, subject to exceptions. Deleting a database row is easy. If that row helped train a model, its influence lives on in the weights, and that influence can be detectable. **Machine unlearning** is the problem of producing a model that behaves as if a given set of training examples had never been used.

**Exact unlearning** has a simple gold standard: retrain from scratch without the deleted data. It is correct by construction and too expensive to do per request for a large model.

**Sharded training** makes exact unlearning cheaper by limiting each example's reach in advance. In the SISA approach of Bourtoule and colleagues (2021), the training set is split into disjoint shards, one model is trained per shard and their predictions are aggregated. A deletion request touches one shard, so only that shard's model is retrained (from a saved checkpoint taken before the deleted example was first seen, if there is one). The price is paid up front: each sub-model sees less data, so accuracy can suffer.

```python
def fit_ridge(x, y, l2=1e-3):
    return np.linalg.solve(x.T @ x + l2 * np.eye(x.shape[1]), x.T @ y)


def train_sharded(x, y, n_shards):
    """One model per disjoint shard; the ensemble averages their predictions."""
    shards = np.array_split(np.arange(len(y)), n_shards)
    return shards, [fit_ridge(x[idx], y[idx]) for idx in shards]


def unlearn(x, y, shards, models, forget):
    """Exact unlearning of one row: retrain only the shard that contains it."""
    s = next(i for i, idx in enumerate(shards) if forget in idx)
    shards[s] = shards[s][shards[s] != forget]
    models[s] = fit_ridge(x[shards[s]], y[shards[s]])
    return len(shards[s])                                   # rows touched by the retraining


rng = np.random.default_rng(8)
x_u = rng.normal(size=(1_000, 4))
y_u = x_u @ np.array([1.0, -2.0, 0.5, 0.0]) + 0.1 * rng.normal(size=1_000)
shards, models = train_sharded(x_u, y_u, n_shards=10)
rows_retrained = unlearn(x_u, y_u, shards, models, forget=123)

# Identical to training the sharded ensemble from scratch without row 123 ...
kept = np.delete(np.arange(1_000), 123)
fresh_shards = [idx[idx != 123] for idx in np.array_split(np.arange(1_000), 10)]
fresh = [fit_ridge(x_u[idx], y_u[idx]) for idx in fresh_shards]
assert all(np.allclose(a, b) for a, b in zip(models, fresh))
# ... at a tenth of the work.
assert rows_retrained == 99 and len(kept) == 999
```

**Approximate unlearning** edits the trained weights directly: gradient *ascent* steps on the examples to forget, a correction estimated from the loss curvature, or fine-tuning on the retained data. These are cheap. The trouble is knowing whether they worked.

**Why verification is hard.**

- **The target is a counterfactual.** Success means "indistinguishable from a model retrained without the data", which is the thing you were trying not to compute. Training is random, so the comparison is between distributions of models, not two weight vectors.
- **Tests are one-sided.** A membership inference attack failing on the forgotten examples shows that *this* attack fails. A stronger one may succeed.
- **Suppression is not removal.** A model can be tuned to refuse or deflect questions about a topic while the information stays in the weights, recoverable with a different prompt or a little fine-tuning.
- **The edit can leak.** An observer who compares the model before and after an unlearning update sees precisely the forgotten data's influence, a differencing attack on models.

Differential privacy gives a useful anchor. If training was $\varepsilon$-DP, the model is already provably close in distribution to one trained without any single record. DP bounds every individual's influence in advance; unlearning tries to remove one individual's influence afterwards.

## Privacy for LLM applications

Most teams building on language models never train with DP-SGD. Their exposure is in the application around the model, and it is mostly classic data handling.

**Prompts and logs.** Users paste contracts, medical notes and other people's messages into prompts, which then flow into request logs, traces, evaluation sets and vendor systems. Each copy is a store of personal data with its own access list and lifetime. Who can read the logs, how long are they kept, are they used for training, and can a deletion request find every copy? Redacting identifiers before logging helps, with the limit noted for [PII filtering of training data](../llms/pretraining-data#toxicity-and-personal-information): free-text detection has imperfect recall.

**Retention.** Data that is not kept cannot leak. Decide retention per store (raw prompts, embeddings, caches, fine-tuning sets), make deletion propagate to derived stores, and treat an embedding of a private document as being as sensitive as the document.

**Retrieval over private documents.** In a [retrieval-augmented](../llms/evaluation-and-rag) system, the model sees whatever the retriever returns. If the index mixes documents with different permissions, access control must be enforced *at retrieval time, with the requesting user's identity*: filter the candidate set by the user's permissions before anything reaches the prompt. An instruction such as "do not reveal documents the user may not see" is not access control, since text in the context window is one [prompt injection](../software-engineering/security-fundamentals#prompt-injection-an-old-flaw-in-a-new-interpreter) away from being repeated. The same holds for tools: the model should act with the user's privileges and no more, which is [least privilege](../software-engineering/security-fundamentals#least-privilege-and-defense-in-depth) applied to an agent.

**Memorized training data in outputs.** A model fine-tuned on customer data can reproduce it for a different customer. The extraction results apply with more force to fine-tuning sets, which are small and repeated over several epochs. Keep tenants' fine-tuned models separate, mask identifiers and deduplicate before [fine-tuning](../llms/fine-tuning), fine-tune with DP when the data justifies the cost, and filter outputs for verbatim matches against known sensitive strings.

**Practical controls, in order of value.**

1. **Data minimization.** Do not collect, send or store what the task does not need.
2. **Access boundaries.** Per-user and per-tenant isolation of indexes, caches, logs and fine-tuned weights, enforced in code outside the model.
3. **Redaction** before logging and before sending to a third party, understood as risk reduction, not anonymization.
4. **Retention limits and working deletion**, including derived data.
5. **Testing.** Plant unique canary strings in fine-tuning or retrieval data and check whether a user who should not see them can make the system emit them.

## Choosing a tool

| The threat | The tool | What it guarantees | What it costs |
|---|---|---|---|
| Released rows are linked to named people | Generalization (k-anonymity and relatives) | Each row matches at least $k$ people on the chosen columns; nothing against background knowledge or repeated releases | Detail; fails on high-dimensional data |
| Released statistics reveal a person | Central DP (Laplace, Gaussian) | Any one person changes output probabilities by at most $e^{\varepsilon}$, whatever the attacker knows | Noise of about sensitivity over $\varepsilon$; a finite budget |
| The collector should not see true values | Local DP | The same bound, with no trusted party | Error worse by about $\sqrt{n}$ |
| A model memorizes training records | DP-SGD | The trained model is DP for the stated unit | Accuracy, compute, tuning budget |
| Raw data may not be pooled | Federated learning | Raw data stays on clients; no formal bound on leakage | Communication, client drift |
| The server sees individual updates | Secure aggregation | The server learns only the sum | Protocol complexity, dropout handling |
| The compute provider sees the data | Homomorphic encryption, multi-party computation, enclaves | Inputs stay hidden during computation; nothing about the output | Speed, communication, or hardware trust |
| A person asks to be deleted | Retraining or sharded training | The model is exactly one that never saw them | Retraining cost, or accuracy from sharding |
| An application leaks user data | Minimization, access control, redaction, retention limits | Less data exposed to fewer parties; no formal bound | Engineering discipline |

Two questions organize the table. **Which observer** does the tool blind? Encryption and federation blind whoever runs the computation; only differential privacy limits what the *recipient of the result* can learn, so real systems layer them. And is the protection a **property of the output** (no names, groups of $k$, "synthetic") or a **property of the process** (DP)? Only the second survives an attacker with side information and a second release.

## Common traps

- **Calling data anonymous because the names are gone.** Quasi-identifiers and the record itself do the identifying.
- **Assuming aggregates are safe.** Two sums differ by a person, and enough accurate answers reconstruct the table.
- **Treating k-anonymity as a guarantee about inference.** A homogeneous group reveals everyone in it, and two releases can be intersected.
- **Reading a small train-test gap as proof of privacy.** It is an average; memorized outliers hide in it.
- **Saying "we use differential privacy" without $\varepsilon$, $\delta$ and the unit.** Example-level $\varepsilon = 8$ for a user with 500 examples is not a user-level guarantee of anything.
- **Forgetting that the budget composes.** Hyperparameter sweeps, retrains and repeated releases on the same data all spend it.
- **Computing sensitivity on unclipped data,** or choosing the clipping bound by looking at the private data.
- **Setting $\delta$ near $1/n$,** which permits publishing a random person's record.
- **Believing federated learning is private because data stays on the device.** Updates are functions of the data and can be inverted.
- **Believing secure aggregation or encryption limits what the result reveals.** They hide inputs during computation. The output leaks whatever it leaks.
- **Treating synthetic data as automatically safe.** It inherits the privacy of its generator, which is none unless a guarantee was built in.
- **Trusting an unlearning method because one attack failed on it.**
- **Enforcing document permissions in the prompt** instead of in the retrieval code.

## Explain it simply

Imagine a school publishes the average height of each class. That seems harmless, until a new student joins and the average is published again: anyone can work out the new student's height from the two numbers. Removing names from a list of heights does not help either, because your friends already know roughly how tall you are. Facts about a group are built out of facts about its members, and an observer who knows a few other things can take them apart again.

Differential privacy is the rule that fixes it: before announcing any number, add a little random noise, sized so that the announcement would look almost the same whether or not any one student had been measured. One person is hidden in the noise. A whole class is not. Each announcement uses up some of a fixed allowance, because many noisy answers can be averaged to cancel the noise. Training a model privately applies the same idea to every step of learning: limit how much any one person's example can push the model, then add noise to the push. Federated learning is a separate habit that works alongside it: the measuring happens at each student's home and only a sealed result comes back, so the school sees only the class total. The raw measurements stay home, and the total still needs the noise.

## Practice questions

1. A hospital releases records with names and ID numbers removed, keeping 5-digit ZIP code, full birth date and sex. Explain the attack, what the attacker needs and why coarsening birth date to birth year helps so much.
2. State $\varepsilon$-differential privacy precisely and say in one sentence what it promises a participant. Then give one thing it does not promise.
3. In randomized response each person tells the truth with probability 0.9 and lies with probability 0.1. What is $\varepsilon$? If 26% of reports are "yes", estimate the true rate.
4. You want the mean income of 10,000 people with $\varepsilon = 0.5$. Incomes are clipped to $[0, 200{,}000]$ and $n$ is public. What is the sensitivity under replacement, the Laplace scale and the expected absolute error? What happens for a subgroup of 50 people?
5. Prove that post-processing cannot weaken an $\varepsilon$-DP guarantee, and explain why this matters for a model trained with DP-SGD.
6. In DP-SGD, why are gradients clipped per example and not after averaging? Name two changes that improve accuracy at a fixed $\varepsilon$ and say why each helps.
7. A model is trained with example-level $(\varepsilon = 2, \delta = 10^{-6})$-DP. A user contributed 10 examples. What does the guarantee say about that user, and what should have been done instead?
8. FedAvg is run on heterogeneous clients with 1 local step and with 50. What differs in the result and why? Then explain why "the data never leaves the device" is not a privacy guarantee.
9. In secure aggregation with pairwise masks, show that the masks cancel for three clients. What goes wrong if one client drops out, and what does the server still learn when everything works?

::: details Answers
1. The attacker joins the release to an identified table with the same three fields, such as a voter roll, and reads off names for combinations that are unique. They need only that second table. Full birth date has about 29,000 values over 80 years, so ZIP, date and sex define far more cells than there are residents, and most people are alone in theirs. Birth year has 80 values, which cuts the number of cells by a factor of 365, so each cell holds many people.
2. A randomized mechanism $M$ is $\varepsilon$-DP if for all neighboring datasets $D, D'$ (differing in one person's data) and all output sets $S$, $\Pr[M(D) \in S] \le e^{\varepsilon} \Pr[M(D') \in S]$. Promise: whatever anyone can conclude from the output, they would conclude with nearly the same probability had you not taken part. Not promised: that nothing can be inferred about you (population-level findings still apply), or security of the raw data.
3. $e^{\varepsilon} = 0.9 / 0.1 = 9$, so $\varepsilon = \ln 9 \approx 2.2$. The expected yes fraction is $0.1 + 0.8\pi$, so $\hat\pi = (0.26 - 0.1) / 0.8 = 0.20$.
4. Sensitivity $= 200{,}000 / 10{,}000 = 20$. Laplace scale $= 20 / 0.5 = 40$, and the expected absolute error equals the scale, 40. For 50 people the sensitivity is 4,000 and the scale 8,000, comparable to the quantity being measured. Privacy noise scales with $1/n$, so small groups pay heavily.
5. Let $g$ be any function of the output alone. For any set $S$, $\Pr[g(M(D)) \in S] = \Pr[M(D) \in g^{-1}(S)] \le e^{\varepsilon} \Pr[M(D') \in g^{-1}(S)] = e^{\varepsilon} \Pr[g(M(D')) \in S]$. (A randomized $g$ is a mixture of deterministic ones, and the inequality survives averaging.) For DP-SGD it means the final weights, every prediction, any later fine-tuning on public data and any attack are covered by the training guarantee with no further accounting.
6. The Gaussian mechanism needs a bound on how much one example can change the released sum. Clipping each example to norm $C$ gives sensitivity $C$ in a sum of $B$ terms, so the noise is small relative to the signal. Clipping only the batch average bounds the output's size but lets a single huge gradient set its direction, so one example can still move the output by up to $2C$ and the benefit of averaging is lost. Improvements: larger batches (signal grows with $B$, noise does not); fewer trainable parameters (noise norm grows like $\sqrt{d}$); public pretraining; more data.
7. By group privacy the user's ten examples are covered only at roughly $\varepsilon = 20$, with $\delta$ also degraded, which is not a meaningful bound. The training should have used user-level DP: define neighbors as datasets differing in all of one user's data, and bound each user's total contribution (clip the sum of a user's gradients, or cap examples per user and scale the noise to that cap).
8. With 1 local step and full participation, FedAvg is gradient descent on the pooled loss and converges to the centralized solution. With 50 local steps each client moves most of the way to its own optimum, and the average of those endpoints is a different point, so the algorithm converges quickly to a biased answer (client drift). An update is a function of the client's data, and gradients can be inverted to recover inputs (for one logistic-regression example the gradient is the input times a scalar), so keeping raw data local reduces exposure without bounding what updates or the final model reveal.
9. Clients send $u_1 + m_{12} + m_{13}$, $u_2 - m_{12} + m_{23}$ and $u_3 - m_{13} - m_{23}$. Adding them, each mask appears once with each sign, leaving $u_1 + u_2 + u_3$. If client 3 drops out, the sum of the other two is $u_1 + u_2 + m_{13} + m_{23}$, which is random; the protocol needs a recovery step (secret-shared seeds) to remove exactly those masks. When everything works the server still learns the sum, and whatever the sum and the resulting model reveal, which is why DP noise is added as well.
:::

## Further reading

- Cynthia Dwork and Aaron Roth, [The Algorithmic Foundations of Differential Privacy](https://www.cis.upenn.edu/~aaroth/Papers/privacybook.pdf), Foundations and Trends in Theoretical Computer Science, 2014. The standard text, free from the authors.
- Latanya Sweeney, [Simple Demographics Often Identify People Uniquely](https://dataprivacylab.org/projects/identifiability/paper1.pdf), Carnegie Mellon University Data Privacy Working Paper 3, 2000.
- Arvind Narayanan and Vitaly Shmatikov, [Robust De-anonymization of Large Sparse Datasets](https://arxiv.org/abs/cs/0610105). The Netflix Prize study.
- Yves-Alexandre de Montjoye, César Hidalgo, Michel Verleysen and Vincent Blondel, [Unique in the Crowd: The privacy bounds of human mobility](https://pmc.ncbi.nlm.nih.gov/articles/PMC3607247), Scientific Reports, 2013.
- Reza Shokri, Marco Stronati, Congzheng Song and Vitaly Shmatikov, [Membership Inference Attacks Against Machine Learning Models](https://arxiv.org/abs/1610.05820), IEEE Symposium on Security and Privacy, 2017.
- Samuel Yeom, Irene Giacomelli, Matt Fredrikson and Somesh Jha, [Privacy Risk in Machine Learning: Analyzing the Connection to Overfitting](https://arxiv.org/abs/1709.01604).
- Nicholas Carlini and colleagues, [Extracting Training Data from Large Language Models](https://arxiv.org/abs/2012.07805), and Milad Nasr and colleagues, [Scalable Extraction of Training Data from (Production) Language Models](https://arxiv.org/abs/2311.17035).
- Martín Abadi and colleagues, [Deep Learning with Differential Privacy](https://arxiv.org/abs/1607.00133), 2016. The DP-SGD paper.
- Mark Bun and Thomas Steinke, [Concentrated Differential Privacy: Simplifications, Extensions, and Lower Bounds](https://arxiv.org/abs/1605.02065), 2016. Zero-concentrated DP, used by the accountant above.
- Natalia Ponomareva and colleagues, [How to DP-fy ML: A Practical Guide to Machine Learning with Differential Privacy](https://arxiv.org/abs/2303.00654), 2023. Training, accounting and reporting in practice.
- Xuechen Li, Florian Tramèr, Percy Liang and Tatsunori Hashimoto, [Large Language Models Can Be Strong Differentially Private Learners](https://arxiv.org/abs/2110.05679), and Da Yu and colleagues, [Differentially Private Fine-tuning of Language Models](https://arxiv.org/abs/2110.06500).
- Brendan McMahan and colleagues, [Communication-Efficient Learning of Deep Networks from Decentralized Data](https://arxiv.org/abs/1602.05629), AISTATS 2017. Federated averaging.
- Keith Bonawitz and colleagues, [Practical Secure Aggregation for Privacy-Preserving Machine Learning](https://research.google/pubs/practical-secure-aggregation-for-privacy-preserving-machine-learning/), ACM CCS 2017.
- Ligeng Zhu, Zhijian Liu and Song Han, [Deep Leakage from Gradients](https://arxiv.org/abs/1906.08935), 2019.
- Zheng Xu and Yanxiang Zhang, [Advances in private training for production on-device language models](https://research.google/blog/advances-in-private-training-for-production-on-device-language-models/), Google Research blog, 2024.
- John Abowd and colleagues, [The 2020 Census Disclosure Avoidance System TopDown Algorithm](https://arxiv.org/abs/2204.08986), 2022.
- Lucas Bourtoule and colleagues, [Machine Unlearning](https://arxiv.org/abs/1912.03817), IEEE Symposium on Security and Privacy, 2021.
- United States Department of Health and Human Services, [Guidance Regarding Methods for De-identification of Protected Health Information](https://www.hhs.gov/hipaa/for-professionals/special-topics/de-identification/index.html).
