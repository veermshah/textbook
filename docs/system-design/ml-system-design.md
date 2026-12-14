---
title: "ML system design"
description: "How a model becomes a working system: problem framing, data pipelines, training vs serving, feature stores, inference, rollout and monitoring."
---

# ML system design

**ML system design** is everything around a model that makes it useful in production: framing the problem, building data pipelines, keeping training and serving consistent, choosing batch or online inference, rolling out safely and monitoring for drift.

## Where this fits

The chapters on [machine learning](../ml/supervised-learning) teach how to train a model that scores well on a held-out test set. This chapter is about everything around that model: where its data comes from, how its inputs are computed, how predictions reach users, and how anyone finds out when it has quietly stopped working. It uses the building blocks from [System design fundamentals](./fundamentals) and adds the ones that are specific to ML.

An ML system differs from ordinary software in three ways, and each one shapes the design:

1. **The behavior comes from data, not only from code.** The same code trained on different data is a different program. Data has to be versioned, tested and monitored like code.
2. **Correctness is statistical.** There is no assertion that a recommendation is right. Quality is a number measured over many predictions, and it has to keep being measured.
3. **It fails silently.** A broken web server returns errors. A model whose inputs have gone wrong still returns confident, well-formed, wrong predictions with a status of 200.

The large-scale mechanics of two of the boxes in this chapter have their own parts of the book: [distributed training](../distributed-training/parallelism-strategies) and [LLM inference and serving](../inference-serving/latency-and-throughput).

## The map: a model is one box of nine

<figure>
<svg viewBox="0 0 440 330" width="440" role="img" aria-label="ML lifecycle: data sources, data pipeline, features, training, evaluation, model registry, serving, users, monitoring, and a feedback loop back to the data sources">
  <defs><marker id="ah-ml-lifecycle" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="20" y="10" width="120" height="44" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="160" y="10" width="120" height="44" rx="4"/>
    <rect x="300" y="10" width="120" height="44" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="300" y="110" width="120" height="44" rx="4"/>
    <rect x="160" y="110" width="120" height="44" rx="4"/>
    <rect x="20" y="110" width="120" height="44" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="20" y="210" width="120" height="44" rx="4"/>
    <rect x="160" y="210" width="120" height="44" rx="4"/>
    <rect x="300" y="210" width="120" height="44" rx="4"/>
    <path d="M140 32 L158 32" marker-end="url(#ah-ml-lifecycle)"/>
    <path d="M280 32 L298 32" marker-end="url(#ah-ml-lifecycle)"/>
    <path d="M360 54 L360 108" marker-end="url(#ah-ml-lifecycle)"/>
    <path d="M300 132 L282 132" marker-end="url(#ah-ml-lifecycle)"/>
    <path d="M160 132 L142 132" marker-end="url(#ah-ml-lifecycle)"/>
    <path d="M80 154 L80 208" marker-end="url(#ah-ml-lifecycle)"/>
    <path d="M140 232 L158 232" marker-end="url(#ah-ml-lifecycle)"/>
    <path d="M280 232 L298 232" marker-end="url(#ah-ml-lifecycle)"/>
    <path d="M360 254 L360 300"/>
    <path d="M360 300 L8 300"/>
    <path d="M8 300 L8 32"/>
    <path d="M8 32 L18 32" marker-end="url(#ah-ml-lifecycle)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="80.0" y="28.5" font-weight="600">Data sources</text>
    <text x="80.0" y="44.5" font-size="12">logs, DBs, events</text>
    <text x="220.0" y="28.5" font-weight="600">Data pipeline</text>
    <text x="220.0" y="44.5" font-size="12">clean, validate</text>
    <text x="360.0" y="28.5" font-weight="600">Features</text>
    <text x="360.0" y="44.5" font-size="12">feature store</text>
    <text x="360.0" y="128.5" font-weight="600">Training</text>
    <text x="360.0" y="144.5" font-size="12">offline</text>
    <text x="220.0" y="128.5" font-weight="600">Evaluation</text>
    <text x="220.0" y="144.5" font-size="12">offline metrics</text>
    <text x="80.0" y="128.5" font-weight="600">Model registry</text>
    <text x="80.0" y="144.5" font-size="12">versions</text>
    <text x="80.0" y="228.5" font-weight="600">Serving</text>
    <text x="80.0" y="244.5" font-size="12">batch or online</text>
    <text x="220.0" y="228.5" font-weight="600">Users</text>
    <text x="220.0" y="244.5" font-size="12">predictions, clicks</text>
    <text x="360.0" y="228.5" font-weight="600">Monitoring</text>
    <text x="360.0" y="244.5" font-size="12">drift, quality</text>
    <text x="190" y="318" text-anchor="middle" font-size="12">feedback loop: new data and labels, retrain when quality drops</text>
  </g>
</svg>
<figcaption>The life of an ML system. The model is one box out of nine. The loop back from monitoring to data is what keeps it working.</figcaption>
</figure>

A useful habit is to describe any ML system by walking this loop. The sections below follow it in order.

## Framing the problem

Before any modeling, turn the product goal into a precise prediction task. A vague goal such as "make the feed more engaging" has to become four concrete things:

| Decision | Question | Example for a video feed |
|---|---|---|
| Prediction target | What exactly does the model output? | The probability that this user watches this video for at least 30 seconds |
| Decision | What does the system do with the output? | Sort candidate videos by that probability |
| Offline metric | How is a model judged before launch? | AUC or log loss on held-out impressions |
| Online metric | How is it judged on real users? | Watch time per user, measured in an A/B test |

Two warnings belong here.

**The target is a proxy, and the model will optimize the proxy.** A model trained to predict clicks will learn to favor whatever gets clicked, including misleading thumbnails. Choosing "watched for 30 seconds" over "clicked" is a design decision with more effect on the product than the choice of model architecture.

**Offline and online metrics can disagree.** A model with better offline accuracy can do worse on users, for reasons covered under [feedback loops](#feedback-loops). The offline metric is a filter for bad models. The online experiment is the verdict.

Start with a baseline that uses no learning at all, such as "show the most popular videos this week". It gives a number to beat, exercises the whole pipeline, and is sometimes hard to beat.

## Data pipelines

A data pipeline moves raw records from where they are produced to where training and serving can use them, cleaning and reshaping them on the way.

### Sources and labels

Training data is rows of (features, label). Features usually come from application databases and event logs. Labels are the hard part, and where they come from decides how fast the system can learn:

| Label source | Example | Catch |
|---|---|---|
| Explicit | A user rates a film | Scarce. Most users never rate. |
| Implicit | A user watched, clicked, or bought | Plentiful but noisy and biased by what was shown |
| Human annotation | Reviewers mark posts as spam | Slow and costly. Annotators disagree. |
| Delayed outcome | A loan is repaid or not | The label arrives months after the prediction |

### Batch and streaming

- A **batch pipeline** processes a bounded chunk of data on a schedule: "every night, recompute each user's purchase count over the last 30 days". Simple, cheap, easy to rerun. Its output is stale by up to one schedule interval.
- A **streaming pipeline** processes events as they arrive from a [log](./fundamentals#message-queues-and-streams): "update the user's clicks in the last 10 minutes". Fresh within seconds, but harder to build, test and rerun.

Most systems use both. Slow-moving features are computed in batch and fast-moving ones in a stream. Big-data tooling for the batch side is covered in [Big Data Management and Analytics](../coursework/cs-6350-big-data).

### Validating data

Because bad data produces no errors, the pipeline has to check for it. Typical checks on every batch:

- **Schema.** The expected columns exist with the expected types.
- **Ranges.** Ages are not negative, probabilities are between 0 and 1.
- **Missing values.** The fraction of nulls in each column is near its usual level.
- **Volume.** Today's row count is near yesterday's.
- **Distribution.** The mean and spread of each feature have not jumped.

A failed check should stop the pipeline before training. A model trained on a day when an upstream job silently wrote zeros is worse than no new model.

### Splitting by time

Random train and test splits are wrong for most production data. If the model will be used to predict the future, it must be tested on data from later than its training data. A random split lets the model train on Wednesday and Friday and be tested on Thursday, which leaks information about the test period and inflates the score. Split by time: train on weeks 1 to 8, validate on week 9, test on week 10.

### Leakage

**Leakage** means a feature contains information that would not be available at prediction time. It produces excellent offline results and a useless model. The classic example is predicting whether a patient has a disease using a feature that records a treatment for that disease. More often it is subtle and comes from time: a feature computed with data from after the moment of prediction. The [point-in-time join](#point-in-time-correctness) below is the systematic defense.

## Training and serving are different worlds

The same model lives in two environments with opposite needs.

| | Training | Serving |
|---|---|---|
| Goal | Best model quality | Fast, reliable predictions |
| Data | All of history, read in bulk | One request at a time |
| Latency | Hours are acceptable | Milliseconds |
| Optimized for | Throughput | Tail latency |
| Failure | Rerun the job | Users are affected at once |
| Hardware | Many GPUs for a while | Steady, sized for peak traffic |

### Training-serving skew

**Training-serving skew** is any difference between the inputs the model saw in training and the inputs it gets in production. It is the most common reason that a model that looked good offline disappoints online. It has three main causes:

1. **Two implementations of one feature.** A data scientist computes "average order value" in a notebook with one definition. An engineer reimplements it in the serving code and handles refunds differently. The model now receives numbers on a slightly different scale from the ones it learned on.
2. **Different data freshness.** Training used a feature as of the exact moment of each event. Serving reads a value that is a day old.
3. **Time travel.** Training accidentally used feature values from after the event.

The principle that prevents the first cause is **compute each feature once, with one piece of code, and use that for both training and serving**. The simplest version is to log the feature values at serving time and train on those logs, so that training sees exactly what serving saw. The general version is a feature store.

### Point-in-time correctness

Suppose a model predicts, at the moment an order is placed, whether it is fraudulent. One feature is the number of orders the customer has made so far. To build a training row for an order placed on March 10, the feature must be the count **as of March 10**, not the count today. Using today's value leaks the future: customers whose accounts were later closed for fraud have suspiciously few later orders.

A **point-in-time join** attaches to each training event the most recent feature value at or before the event's timestamp:

```python
import bisect

# History of one feature for one customer: (day, orders_so_far), sorted by day.
feature_history = [(1, 0), (5, 1), (9, 2), (20, 7)]


def feature_as_of(history, day):
    """Latest value recorded at or before `day`. O(log n) by binary search."""
    days = [d for d, _ in history]
    i = bisect.bisect_right(days, day) - 1
    return history[i][1] if i >= 0 else None


assert feature_as_of(feature_history, 10) == 2      # correct value for an event on day 10
assert feature_as_of(feature_history, 5) == 1       # a value recorded on the same day counts
assert feature_as_of(feature_history, 0) is None    # nothing known yet
assert feature_history[-1][1] == 7                  # "today's value" would leak the future
```

This is the same binary search as in [Binary search](../dsa/binary-search), applied to time.

## Feature stores

A **feature store** is the system that makes the principle above practical. It exists because of a tension: training needs the full history of every feature and can wait minutes for it, while serving needs only the latest value and needs it in milliseconds. No single database does both well, so a feature store keeps two.

<figure>
<svg viewBox="0 0 440 300" width="440" role="img" aria-label="Feature definitions feed an offline store used by training jobs and an online store used by the model server, with a sync between the stores">
  <defs><marker id="ah-feature-store" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="130" y="10" width="180" height="44" rx="4" fill="currentColor" fill-opacity="0.08"/>
    <rect x="20" y="110" width="160" height="50" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="260" y="110" width="160" height="50" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="20" y="220" width="160" height="44" rx="4"/>
    <rect x="260" y="220" width="160" height="44" rx="4"/>
    <path d="M180 54 L110 108" marker-end="url(#ah-feature-store)"/>
    <path d="M260 54 L330 108" marker-end="url(#ah-feature-store)"/>
    <path d="M100 160 L100 218" marker-end="url(#ah-feature-store)"/>
    <path d="M340 160 L340 218" marker-end="url(#ah-feature-store)"/>
    <path d="M180 135 L258 135" marker-end="url(#ah-feature-store)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="220.0" y="28.5" font-weight="600">Feature definitions</text>
    <text x="220.0" y="44.5" font-size="12">one piece of code</text>
    <text x="100.0" y="131.5" font-weight="600">Offline store</text>
    <text x="100.0" y="147.5" font-size="12">full history, slow</text>
    <text x="340.0" y="131.5" font-weight="600">Online store</text>
    <text x="340.0" y="147.5" font-size="12">latest values, fast</text>
    <text x="100.0" y="238.5" font-weight="600">Training job</text>
    <text x="100.0" y="254.5" font-size="12">point-in-time joins</text>
    <text x="340.0" y="238.5" font-weight="600">Model server</text>
    <text x="340.0" y="254.5" font-size="12">lookup by entity ID</text>
    <text x="109.0" y="76.0" font-size="12">batch jobs</text>
    <text x="333.0" y="76.0" font-size="12">stream jobs</text>
    <text x="219.0" y="130.0" font-size="12">sync</text>
  </g>
</svg>
<figcaption>A feature store. One definition feeds two stores: history for training, the latest value for serving. Sharing the definition is what prevents training-serving skew.</figcaption>
</figure>

- The **offline store** keeps every value of every feature with its timestamp, in cheap columnar storage. Training jobs read it with point-in-time joins.
- The **online store** keeps only the latest value per entity (per user, per item) in a low-latency [key-value store](./fundamentals#databases-sql-and-nosql). The model server reads it by key at request time.
- **One feature definition** feeds both, which is what removes the two-implementations cause of skew.

A feature store also gives a team a catalog, so that a feature built for one model can be found and reused for another.

It is a heavy component. A team with one model and a handful of batch features does not need one. Logging features at serving time and training on the logs gives the same guarantee for far less effort. The feature store earns its place when many models share features or when features must be fresh within seconds.

## Batch and online inference

There are two ways to get predictions to users, and the choice affects everything downstream.

**Batch inference** computes predictions ahead of time for every entity and stores them. A nightly job scores every user against the catalog and writes each user's top 50 recommendations to a key-value store. Serving is a lookup.

**Online inference** computes a prediction when the request arrives. The model server gathers features, runs the model, and returns the result within the request's latency budget.

| | Batch | Online |
|---|---|---|
| When predictions are made | Ahead of time, on a schedule | At request time |
| Serving latency | A key lookup | Feature fetch plus model run |
| Freshness | Stale until the next run | Uses the latest context |
| Works for unseen inputs | No. Only for entities scored in advance. | Yes |
| Wasted compute | Scores users who never show up | None |
| Operations | Simple. A failed job can be rerun. | A live service with latency and availability targets |

Choose batch when the set of inputs is known and bounded and the prediction does not depend on what the user did a moment ago: weekly churn scores, email recommendations. Choose online when the input cannot be enumerated in advance or depends on the current context: search ranking for a query just typed, fraud scoring for a transaction in progress.

A common middle path is to **precompute the expensive part and finish online**. User and item embeddings are computed in batch. At request time the system only does a fast nearest-neighbor lookup and a light ranking pass.

### Meeting a latency budget

Suppose the whole request has 200 ms and the model's share is 50 ms. Those 50 ms must cover fetching features and running the model, at p99 and not on average. The standard tools:

- **Fetch features in parallel** and in one batched call per store.
- **Use a funnel.** Run a cheap model on many candidates and an expensive model only on the survivors. See the [worked example](#a-worked-example-recommending-videos).
- **Shrink the model.** Distillation trains a small model to imitate a large one. [Quantization](../inference-serving/quantization) stores weights in fewer bits.
- **Batch requests on the server.** Grouping requests that arrive within a few milliseconds makes better use of a GPU, a trade of a little latency for a lot of throughput that is examined in [Continuous batching and scheduling](../inference-serving/batching-and-scheduling).
- **Cache** predictions for inputs that repeat.

## Releasing a model safely

A new model is a change to production behavior that no unit test can fully cover, so it is released in stages. A **model registry** stores each trained model with its version, its training data version, its code version and its offline metrics, so that any release can be traced and rolled back.

| Stage | What happens | What it catches |
|---|---|---|
| Offline evaluation | Compare with the current model on held-out data, overall and by segment | Models that are plainly worse |
| Shadow mode | The new model receives live traffic and its predictions are logged but not used | Skew, crashes, latency problems, with no user impact |
| Canary | A small share of users, such as 1%, get the new model | Problems that only appear when predictions are acted on |
| A/B test | Users are randomly split and online metrics are compared with [statistical tests](../math/statistics) | Whether the model is actually better for the product |
| Full rollout | All traffic, with the old model kept ready | |

Check metrics by segment, not only overall. A model can improve the average while getting worse for new users or for one country.

The same rolling, blue-green, canary and shadow strategies for ordinary services are covered in [Deploying software](./deploying-software#deploy-strategies-and-rollbacks).

## Monitoring and drift

A deployed model starts to age at once, because the world it was trained on keeps changing. Monitoring has three layers, from easiest to hardest.

**Operational health.** The [golden signals](./fundamentals#observability) of any service: latency, traffic, errors, saturation.

**Data health.** The same validation checks as in the pipeline, run on live inputs: null rates, ranges, and the distribution of each feature and of the model's outputs.

**Model quality.** The actual metric, such as accuracy or calibration, computed once the true labels arrive.

The third layer is the one that matters and the one that arrives late. Fraud labels can take weeks. This is why the second layer exists: input and output distributions are available immediately and serve as an early warning.

See also [Observability for ML and LLM systems](../software-engineering/observability#observability-for-ml-and-llm-systems).

### Kinds of drift

Write $X$ for the inputs and $Y$ for the label.

| Kind | What changes | Example |
|---|---|---|
| Covariate shift | $P(X)$: the inputs look different | A marketing campaign brings in much younger users |
| Label shift | $P(Y)$: the base rate changes | Fraud doubles during a holiday period |
| Concept drift | $P(Y \mid X)$: the same input now means something else | Buying masks in bulk was unusual, then became normal |

Covariate shift is visible from inputs alone. Concept drift is not: the inputs can look exactly as before while the right answers have changed, so it can only be caught by watching model quality on fresh labels.

How to correct for a shift, and how to detect one without labels, is in [Robustness and uncertainty](../ml/robustness-and-uncertainty#detecting-shift-without-labels).

### Measuring a shift

One widely used measure for a single feature is the **population stability index (PSI)**. Put the feature's training values into bins and record the fraction in each bin, $e_i$. Do the same for recent production values to get $a_i$. Then

$$\text{PSI} = \sum_i (a_i - e_i) \ln \frac{a_i}{e_i}$$

Each term is zero when the two fractions match and positive otherwise, so PSI is zero for identical distributions and grows as they move apart. It is a symmetric relative of the KL divergence from [Information theory basics](../math/information-theory). A common rule of thumb reads a PSI under 0.1 as stable, 0.1 to 0.25 as worth a look, and above 0.25 as a significant shift. Treat those thresholds as conventions to tune, not laws.

```python
import math


def psi(expected, actual):
    """Population stability index between two lists of bin fractions. O(number of bins)."""
    return sum((a - e) * math.log(a / e) for e, a in zip(expected, actual))


training = [0.25, 0.25, 0.25, 0.25]            # a feature split into four equal bins
assert psi(training, training) == 0

mild = [0.22, 0.26, 0.26, 0.26]
shifted = [0.10, 0.20, 0.30, 0.40]
assert psi(training, mild) < 0.1               # stable
assert 0.2 < psi(training, shifted) < 0.25     # about 0.23: close to a significant shift
```

A drift alarm is a reason to investigate, not proof of harm. Inputs can shift without hurting accuracy, and the first thing to rule out is a broken upstream pipeline, which looks exactly like drift.

### Retraining

The response to real drift is to retrain on recent data. Retraining can run on a schedule (daily, weekly) or be triggered when a quality or drift metric crosses a threshold. A schedule is simpler and usually enough. Whatever the trigger, a retrained model is a new model and goes through the same release stages. An automated loop that retrains and deploys with no checks will eventually deploy a model trained on a bad day of data.

### Feedback loops

A deployed model influences the data it will later be trained on. A recommender only gets click data for the items it chose to show. Items it never shows get no clicks, so the next model has no reason to show them either, and the system grows confident about a shrinking slice of the catalog. This is also why offline metrics can mislead: the logged data only says what happened under the old model's choices.

The usual remedy is deliberate **exploration**: show a small share of items chosen at random or from outside the model's top picks, and log that this was done. That traffic costs a little quality today and buys unbiased data for every future model.

Exploration strategies are compared in [Recommender systems](../ml/recommender-systems#exploration).

## A worked example: recommending videos

**Goal.** A home page of 20 videos for each user, from a catalog of 10 million, in under 200 ms.

**Framing.** Predict the probability that the user watches a video for at least 30 seconds. Offline metric: AUC on next-day impressions. Online metric: watch time per user in an A/B test, with a guardrail on reports and "not interested" clicks.

**The core difficulty is arithmetic.** A good ranking model might take 1 ms per candidate. Scoring 10 million candidates would take close to three hours per request. So the system narrows in stages.

<figure>
<svg viewBox="0 0 440 260" width="440" role="img" aria-label="A funnel narrowing from all items to candidate generation to a ranking model to a final re-ranked page">
  <defs><marker id="ah-funnel" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="20" y="12" width="400" height="44" rx="4" fill="currentColor" fill-opacity="0.04"/>
    <path d="M220 56 L220 72" marker-end="url(#ah-funnel)"/>
    <rect x="70" y="74" width="300" height="44" rx="4" fill="currentColor" fill-opacity="0.08"/>
    <path d="M220 118 L220 134" marker-end="url(#ah-funnel)"/>
    <rect x="120" y="136" width="200" height="44" rx="4" fill="currentColor" fill-opacity="0.12"/>
    <path d="M220 180 L220 196" marker-end="url(#ah-funnel)"/>
    <rect x="160" y="198" width="120" height="44" rx="4" fill="currentColor" fill-opacity="0.16"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="220" y="32" text-anchor="middle" font-size="13" font-weight="600">All items</text>
    <text x="220" y="48" text-anchor="middle" font-size="12">millions</text>
    <text x="220" y="94" text-anchor="middle" font-size="13" font-weight="600">Candidate generation</text>
    <text x="220" y="110" text-anchor="middle" font-size="12">hundreds</text>
    <text x="220" y="156" text-anchor="middle" font-size="13" font-weight="600">Ranking model</text>
    <text x="220" y="172" text-anchor="middle" font-size="12">tens</text>
    <text x="220" y="218" text-anchor="middle" font-size="13" font-weight="600">Re-rank, rules</text>
    <text x="220" y="234" text-anchor="middle" font-size="12">final page</text>
  </g>
</svg>
<figcaption>A two-stage recommender. A cheap stage cuts millions of items to hundreds so that an expensive model only has to score a few.</figcaption>
</figure>

1. **Candidate generation** must be cheap per item. Learn an embedding vector for every user and every video such that a user's vector is close to the videos they watch. Video embeddings are computed in batch and loaded into an approximate nearest-neighbor index. At request time, one index lookup returns the few hundred videos nearest to the user. Other simple sources add candidates: new uploads from subscribed channels, videos popular in the user's region.
2. **Ranking** runs the expensive model on those few hundred candidates only. It can afford rich features: the user's recent history, statistics about the video, the time of day. Features come from the online feature store. A few hundred candidates scored together in one batch fits the latency budget.
3. **Re-ranking** applies rules the model does not know: remove videos already watched, limit the number from one channel, mix in a few exploration items.

**Data and training.** Each impression is logged with the features as served and joined later with the outcome, which gives point-in-time correct training rows for free. The ranking model retrains daily on a sliding window of recent weeks, split by time. The embedding model retrains less often, since it is more costly and changes more slowly.

**Serving.** Candidate generation is the "precompute, then finish online" pattern. Ranking is online inference. Results for a user can be cached for a few minutes.

**Monitoring.** Service latency at p99 for each stage. Null rates and PSI on the top features. The distribution of predicted scores. Watch time and the guardrail metrics by user segment. An alert if the daily training set shrinks unexpectedly.

**Trade-offs.** The funnel can only rank what candidate generation retrieves, so a weak first stage caps the quality of the whole system. New videos have no watch history (the **cold-start** problem) and need content-based features and exploration traffic to get their first views. Optimizing watch time alone can favor content that holds attention without being good for users, which is why the guardrail metrics exist.

Five more systems designed the same way are in [ML system design cases](./ml-design-cases), and the ranking models are developed in [Recommender systems and learning to rank](../ml/recommender-systems).

## Common traps

- **Starting with the model.** The target, the data and the metric decide success long before the architecture does.
- **Random splits on time-ordered data.** Split by time.
- **Computing features twice**, once for training and once for serving.
- **Trusting offline metrics alone.** Run the online experiment.
- **Monitoring only latency and errors.** The model can be fast, available and wrong.
- **Treating every drift alarm as model decay.** Check the pipeline first.
- **Retraining on autopilot** with no validation gate.
- **Ignoring feedback loops.** Without exploration the system only learns about what it already shows.
- **Building heavy infrastructure early.** A baseline, logged features and a scheduled batch job cover a great deal.

## Explain it simply

Training a model is like teaching a new cook by having them study ten thousand past orders and how customers reacted. Running the model in production is putting that cook on the line during dinner service. Most of the difficulty is not the teaching. It is making sure the ingredients arriving in the kitchen tonight are the same kind as the ones in the study material (training-serving skew), that the cook can plate each dish in seconds (serving latency), and that someone tastes the food regularly, because customers' tastes change and the cook will keep confidently making last year's favorites (drift). A feature store is a pantry where the practice kitchen and the real kitchen draw from the same labeled jars, so nobody practices with one salt and serves with another.

## Practice questions

1. Name three ways an ML system differs from ordinary software, and one design consequence of each.
2. A click-prediction model has excellent offline AUC. After launch, user satisfaction drops. Give two different explanations.
3. What is training-serving skew? Describe one concrete way it arises and one way to prevent it.
4. A training row is built for a loan application made in January. One feature is "number of missed payments", read from today's database. What is wrong, and what is the fix called?
5. Why does a feature store have both an offline and an online store?
6. For each task, choose batch or online inference and say why: (a) a weekly email of recommended products, (b) blocking a fraudulent card payment, (c) ranking search results.
7. Explain the difference between covariate shift and concept drift. Which one can be detected without labels?
8. A feature has training bin fractions of 50% and 50%. In production they are 80% and 20%. Compute the PSI.
9. Why does a recommender need exploration traffic?
10. In the video example, why is the model split into candidate generation and ranking?

::: details Answers
1. Behavior comes from data, so data needs versioning and validation. Correctness is statistical, so quality must be measured continuously with offline and online metrics. Failures are silent, so input and output distributions must be monitored, not only errors.
2. The target was a poor proxy: optimizing clicks rewarded misleading titles. Or there is training-serving skew, so the model receives different features in production from the ones it was evaluated on. A feedback loop narrowing what is shown is a third.
3. A difference between the inputs seen in training and in serving. It arises when a feature is implemented once in a training notebook and again, slightly differently, in the serving code. Prevent it by computing each feature with one shared definition, or by logging features at serving time and training on the logs.
4. The feature includes payments missed after January, which is information from the future that will not exist when the model is used. It is leakage. The fix is a point-in-time join: use the value as of the application date.
5. Training needs the complete history of each feature and tolerates slow bulk reads. Serving needs only the latest value in milliseconds. One store cannot do both well, and feeding both from one definition keeps them consistent.
6. (a) Batch. The users are known in advance and nothing depends on the current moment. (b) Online. The decision needs the details of this transaction and must be made before it completes. (c) Online. The query cannot be known in advance, though document-side signals can be precomputed.
7. Covariate shift is a change in the input distribution $P(X)$. Concept drift is a change in the relationship $P(Y \mid X)$. Covariate shift can be detected from inputs alone. Concept drift needs labels, because the inputs may look unchanged.
8. $(0.8 - 0.5)\ln(0.8/0.5) + (0.2 - 0.5)\ln(0.2/0.5) = 0.3 \times 0.470 + (-0.3) \times (-0.916) \approx 0.42$. That is well above 0.25, a significant shift.
9. The model only receives outcome data for items it chose to show. Without exploration it never learns about the rest, and its training data becomes more and more biased toward its own past choices.
10. Scoring every item with an accurate model is far too slow. A cheap first stage reduces millions of items to hundreds, and the expensive model is applied only to those, which fits the latency budget.
:::

## Further reading

- [Rules of Machine Learning: Best Practices for ML Engineering](https://developers.google.com/machine-learning/guides/rules-of-ml) by Martin Zinkevich. Short, practical rules on baselines, pipelines, skew and metrics.
- [Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html) by Sculley et al. Why the model is a small part of an ML system.
- [The ML Test Score: A Rubric for ML Production Readiness](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/) by Breck et al. A checklist of tests for data, models, infrastructure and monitoring.
- [MLOps: Continuous delivery and automation pipelines in machine learning](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning) by Google Cloud. Levels of pipeline automation.
- [Deep Neural Networks for YouTube Recommendations](https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/) by Covington, Adams and Sargin. The two-stage candidate generation and ranking design in a real system.
- [Feast documentation](https://docs.feast.dev/). An open-source feature store, useful for seeing the offline and online split in practice.
