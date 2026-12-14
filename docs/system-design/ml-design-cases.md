---
title: "ML system design cases"
description: "Five end-to-end ML designs: search ranking, ads click prediction, fraud detection, content moderation and a production RAG assistant."
seoTitle: "ML system design examples: search, ads, fraud, RAG"
reviewed: "2026-12-13"
---

# ML system design cases

This chapter works through five production ML systems from start to finish: search ranking, ads click-through-rate prediction, fraud detection, content moderation and a retrieval-augmented LLM assistant. Each one is designed with the same ten questions, so the differences between them, and the reasons for those differences, stand out.

## Where this fits

[ML system design](./ml-system-design) introduced the pieces: problem framing, data pipelines, training-serving skew, feature stores, batch and online inference, safe rollout and drift. It closed with one worked example, a video recommender, whose ranking machinery is developed fully in [Recommender systems and learning to rank](../ml/recommender-systems). This chapter applies the same pieces to five problems that look alike on a whiteboard ("score something, then act on the score") and turn out to differ in nearly every decision that matters: where the labels come from and how late, what an error costs, how much time there is per request, and how the system's own actions corrupt its future training data.

The chapter leans on four others. [Evaluation metrics](../ml/evaluation-metrics) defines the offline metrics, the [A/B testing section](../math/statistics#a-b-testing) of the statistics chapter covers the online experiments, [Retrieval and vector search](../llms/retrieval-and-vector-search) covers the indexes behind every retrieval stage, and [Evaluation and RAG](../llms/evaluation-and-rag) covers the LLM side of the last case.

## One template for every case

Every case answers the same ten questions, in this order. The order is deliberate: each answer constrains the next.

1. **Framing and the business metric.** What decision does the system make, and which number does the business actually care about? The model's target is a proxy for that number.
2. **Labels.** Where does ground truth come from, how noisy is it, and how long after the prediction does it arrive?
3. **Features and the data pipeline.** What is known at prediction time, how fresh must it be, and how is it kept identical between training and serving?
4. **Candidate generation versus ranking.** Can every item be scored with the best model, or must a cheap stage narrow the field first?
5. **Model choice and why.** Chosen from the data type, the latency budget and the need for calibration, not from fashion.
6. **Offline metrics, online metrics and the A/B test.** What gates a model before launch, and what decides whether it stays?
7. **Serving and the latency budget.** Batch or online, and where the milliseconds go.
8. **Feedback loops.** How the system's own decisions shape the data it will learn from next.
9. **Monitoring and drift.** What is watched, given that labels may arrive late or never.
10. **Failure modes.** How the system breaks, ideally before it does.

A habit worth building: say the first two answers out loud before drawing any boxes. Most failed ML projects were framed wrong or had no usable labels, and no architecture fixes either.

## Case 1: search ranking

**The setting.** A product search box on a large marketplace: a user types a query, and the system returns a ranked page of products from a catalog of tens of millions. The same design applies, with different features, to web search, document search inside a company, or job search.

<figure>
<svg viewBox="0 0 360 402" width="360" role="img" aria-label="Search ranking pipeline: query understanding, retrieval from an inverted index and vector index, a light ranker, a heavy ranker and the results page on the request path; documents feed an indexer, and logged clicks plus rater labels train the ranker offline">
  <defs><marker id="ah-search" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="26" width="160" height="44" rx="4"/>
    <rect x="10" y="88" width="160" height="44" rx="4"/>
    <rect x="10" y="150" width="160" height="44" rx="4"/>
    <rect x="10" y="212" width="160" height="44" rx="4" fill="currentColor" fill-opacity="0.14"/>
    <rect x="10" y="274" width="160" height="44" rx="4" fill="currentColor" fill-opacity="0.14"/>
    <rect x="10" y="336" width="160" height="44" rx="4"/>
    <rect x="190" y="26" width="160" height="44" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="190" y="88" width="160" height="44" rx="4"/>
    <rect x="190" y="336" width="160" height="44" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="190" y="274" width="160" height="44" rx="4"/>
    <path d="M90 70 L90 86" marker-end="url(#ah-search)"/>
    <path d="M90 132 L90 148" marker-end="url(#ah-search)"/>
    <path d="M90 194 L90 210" marker-end="url(#ah-search)"/>
    <path d="M90 256 L90 272" marker-end="url(#ah-search)"/>
    <path d="M90 318 L90 334" marker-end="url(#ah-search)"/>
    <path d="M270 70 L270 86" marker-end="url(#ah-search)"/>
    <path d="M190 110 L172 172" marker-end="url(#ah-search)"/>
    <path d="M170 358 L188 358" marker-end="url(#ah-search)"/>
    <path d="M290 336 L290 320" marker-end="url(#ah-search)"/>
    <path d="M190 296 L172 296" marker-end="url(#ah-search)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="90" y="16" font-size="12" font-weight="600">Online request path</text>
    <text x="270" y="16" font-size="12" font-weight="600">Offline data and training</text>
    <text x="90" y="44.5" font-weight="600">Query</text>
    <text x="90" y="60.5" font-size="12">typed text, context</text>
    <text x="90" y="106.5" font-weight="600">Query understanding</text>
    <text x="90" y="122.5" font-size="12">spelling, intent</text>
    <text x="90" y="168.5" font-weight="600">Retrieval</text>
    <text x="90" y="184.5" font-size="12">BM25 + ANN, ~1,000</text>
    <text x="90" y="230.5" font-weight="600">Light ranker</text>
    <text x="90" y="246.5" font-size="12">~1,000 to ~100</text>
    <text x="90" y="292.5" font-weight="600">Heavy ranker</text>
    <text x="90" y="308.5" font-size="12">LambdaMART or BERT</text>
    <text x="90" y="354.5" font-weight="600">Results page</text>
    <text x="90" y="370.5" font-size="12">logged with positions</text>
    <text x="270" y="44.5" font-weight="600">Documents</text>
    <text x="270" y="60.5" font-size="12">crawl or catalog</text>
    <text x="270" y="106.5" font-weight="600">Indexer</text>
    <text x="270" y="122.5" font-size="12">inverted + vector</text>
    <text x="270" y="354.5" font-weight="600">Click logs + raters</text>
    <text x="270" y="370.5" font-size="12">debiased labels</text>
    <text x="270" y="292.5" font-weight="600">LTR training</text>
    <text x="270" y="308.5" font-size="12">daily, by time</text>
  </g>
</svg>
<figcaption>Search ranking. Retrieval narrows the catalog with cheap indexes, two rankers of increasing cost order the survivors, and every page shown is logged with positions so that clicks can become debiased training labels.</figcaption>
</figure>

**Framing and the business metric.** The business wants revenue or successful sessions: searches that end in a purchase, or at least a click that the user did not immediately abandon. The model's job is narrower: given a query and a candidate product, produce a score such that sorting by it puts the products the user wants at the top. This is a ranking problem, not a classification problem. The absolute score of a product does not matter, only its order relative to the others for the same query.

**Labels.** Search has two label sources, and good systems use both.

- **Human relevance ratings.** Trained raters see a query and a result and assign a grade, for example 0 (irrelevant) to 3 (exactly what was asked). These are clean, graded and unbiased by the current ranker, but expensive, so there are thousands of judged queries, not billions.
- **Behavioral signals from logs.** Clicks, add-to-cart, purchases, and dwell time after the click. They are plentiful and reflect real intent, but heavily biased by **position**: the top result gets clicked partly because it is on top. Training naively on clicks teaches the model to reproduce its own past ranking. The fix is to estimate how likely users are to look at each position (for example by randomly swapping adjacent results for a sliver of traffic) and weight clicks by the inverse of that probability, as derived in [Recommender systems](../ml/recommender-systems#popularity-bias-and-feedback-loops).

A click followed by a quick return to the results page (a "short click") is closer to a negative than a positive. A purchase is the strongest positive. The label is usually a graded combination of these events.

**Features and the data pipeline.** Ranking features fall into three groups:

| Group | Examples | Computed |
|---|---|---|
| Query | Length, detected category, is it a brand name | At request time |
| Document | Price, rating, sales velocity, text embedding | In batch, stored in the index |
| Query-document | BM25 score, embedding similarity, past CTR of this product for this query | At request time, or looked up |

The query-document features carry most of the signal. Historical click-through rate for a (query, product) pair is one of the strongest features in any search ranker, and also the most dangerous, because it is itself a product of the old ranker's position bias. Compute it with the same debiasing as the labels.

The document side is a batch pipeline: crawl or ingest the catalog, compute document features and embeddings, and build both an [inverted index](../llms/retrieval-and-vector-search#the-inverted-index) and a [vector index](../llms/retrieval-and-vector-search#approximate-nearest-neighbor-indexes). Every impression is logged with the exact features the ranker saw and the position it was shown at, which gives training data free of skew.

**Candidate generation versus ranking.** Scoring tens of millions of products per query with a large model is impossible, so search uses the funnel:

1. **Query understanding** fixes spelling, expands synonyms and predicts the product category, which can restrict retrieval to the right part of the catalog.
2. **Retrieval** pulls about a thousand candidates from two sources and merges them: lexical matching with BM25 for exact terms such as model numbers, and dense retrieval with embeddings for meaning ("warm jacket for hiking" matching "insulated softshell"). Combining them is [hybrid search](../llms/retrieval-and-vector-search#hybrid-search-and-rank-fusion).
3. **A light ranker** (a small gradient boosted model on cheap features) cuts a thousand to about a hundred.
4. **A heavy ranker** orders the final hundred with all features, possibly including a cross-encoder that reads the query and the product text together.

**Model choice and why.** The heavy ranker is classically **LambdaMART**, gradient boosted trees trained with a listwise objective that targets NDCG directly. It handles a few hundred heterogeneous numeric features well, needs no feature scaling, trains fast, and its gains concentrate where users look, at the top. Many search teams add a fine-tuned transformer [cross-encoder](../llms/retrieval-and-vector-search#rerankers) as one more feature or as a final reranker for the top results, because it understands language far better than BM25 can. It is too slow to run on a thousand candidates, which is exactly why the funnel exists.

**Offline metrics, online metrics and the A/B test.** Offline, the ranker is judged by **NDCG@10** on the human-rated set and on debiased click data, plus MRR for navigational queries where one result is right. Both are defined in [Recommender systems](../ml/recommender-systems#measuring-a-ranked-list). Online, the metrics are the business ones: purchases per search, revenue per search, the fraction of searches with no click (abandonment), and time to first click. Guardrails include latency and the rate of searches that end with the user rephrasing the query.

Search has one extra evaluation tool: **interleaving**. Instead of sending half the users to ranker A and half to ranker B, every user gets one merged list that alternates results from A and B, and the ranker whose results get more clicks wins that query. Because each user compares both rankers on the same query, the large differences between users and between queries cancel out. Studies at web search engines found that interleaving detects a quality difference with much less traffic than comparing click metrics across two A/B groups. It answers "which ranker do users prefer?" and not "how much revenue does it add?", so teams use interleaving to screen candidates quickly and a full [A/B test](../math/statistics#a-b-testing) to confirm the winner's business impact.

The **team-draft** method builds the merged list like picking teams in a schoolyard: the ranker with fewer picks so far (a coin flip on ties) adds its highest-ranked result that is not already in the list.

```python
import random


def team_draft_interleave(ranking_a, ranking_b, length, rng):
    """Merge two rankings; each result remembers which ranker (team) contributed it."""
    merged, team, picks = [], {}, {"A": 0, "B": 0}
    next_idx = {"A": 0, "B": 0}
    sources = {"A": ranking_a, "B": ranking_b}
    while len(merged) < length:
        side = "A" if picks["A"] < picks["B"] or (picks["A"] == picks["B"] and rng.random() < 0.5) else "B"
        src, i = sources[side], next_idx[side]
        while i < len(src) and src[i] in team:        # skip results the other team already placed
            i += 1
        if i == len(src):
            break
        merged.append(src[i])
        team[src[i]] = side
        picks[side] += 1
        next_idx[side] = i + 1
    return merged, team


def interleaving_experiment(rank_a, rank_b, relevant, n_queries=1000, seed=0):
    """Simulate users who look down the merged list and click relevant results they examine."""
    rng = random.Random(seed)
    look_prob = [0.9, 0.7, 0.5, 0.35, 0.25, 0.15]
    wins = {"A": 0, "B": 0, "tie": 0}
    for _ in range(n_queries):
        merged, team = team_draft_interleave(rank_a, rank_b, len(look_prob), rng)
        credit = {"A": 0, "B": 0}
        for pos, doc in enumerate(merged):
            if doc in relevant and rng.random() < look_prob[pos]:
                credit[team[doc]] += 1
        winner = "A" if credit["A"] > credit["B"] else "B" if credit["B"] > credit["A"] else "tie"
        wins[winner] += 1
    return wins


better = ["d1", "d2", "d5", "d3", "d4", "d6", "d7"]   # relevant results near the top
worse = ["d3", "d4", "d1", "d6", "d2", "d7", "d5"]    # same documents, relevant ones buried
merged_list, owner = team_draft_interleave(better, worse, 6, random.Random(1))
assert len(set(merged_list)) == 6                      # no duplicates in the merged page
assert abs(sum(v == "A" for v in owner.values()) - sum(v == "B" for v in owner.values())) <= 1

outcome = interleaving_experiment(better, worse, relevant={"d1", "d2", "d5"})
assert outcome["A"] > 5 * outcome["B"]                 # the better ranker wins clearly
```

**Serving and the latency budget.** Users notice search delays, so the whole request might get a budget of around 200 ms at p99 on the server. A plausible split: 10 ms for query understanding, 30 ms for retrieval from sharded indexes queried in parallel, 15 ms to fetch features for a thousand candidates in one batched call, 20 ms for the light ranker, 40 ms for the heavy ranker on a hundred, and the rest for rendering and network. Popular queries repeat, so results for the head of the query distribution are cached for minutes. The index is [partitioned](./fundamentals#partitioning-and-sharding) by document, every query fans out to all shards, and the slowest shard sets the latency, which is why tail latency per shard matters more than the average.

**Feedback loops.** The ranker decides what gets clicked, and clicks train the next ranker. Without position debiasing, the system becomes certain that whatever it ranked first was best. Without exploration, a new product never collects the clicks it needs to rise. Remedies: inverse-propensity-weighted labels, a small amount of randomized swapping in lower positions, and human ratings as an anchor that does not depend on the current ranker.

**Monitoring and drift.** Query distributions shift with seasons and news ("costume" in October). Watch the rate of zero-result and no-click searches by query category, the share of traffic from new queries never seen in training, the score distribution of the heavy ranker, and p99 latency per stage. Re-rate a sample of queries every few weeks so the offline set keeps matching current traffic.

**Failure modes.** The index build fails silently and new products disappear from search. A tokenizer change between indexing and query time breaks exact matching. The ranker learns to promote products that attract clicks and then get returned, because the label stopped at the click. Spammers stuff product titles with popular terms, which is why trust and quality features sit in the ranker.

When one user's treatment affects another's outcome, see [Network effects and interference](../ml/causal-inference#network-effects-and-interference).

## Case 2: ads click-through-rate prediction

**The setting.** An ad network shows ads in slots on its pages. Advertisers bid for clicks. For every slot request, the system picks which ad to show and what to charge.

<figure>
<svg viewBox="0 0 360 340" width="360" role="img" aria-label="Ads click prediction pipeline: request, ad retrieval, calibrated click model, auction and impression on the request path; impressions and clicks are joined, negatives downsampled and recalibrated, and the model retrained continuously">
  <defs><marker id="ah-ads" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="26" width="160" height="44" rx="4"/>
    <rect x="10" y="88" width="160" height="44" rx="4"/>
    <rect x="10" y="150" width="160" height="44" rx="4" fill="currentColor" fill-opacity="0.14"/>
    <rect x="10" y="212" width="160" height="44" rx="4"/>
    <rect x="10" y="274" width="160" height="44" rx="4"/>
    <rect x="190" y="274" width="160" height="44" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="190" y="212" width="160" height="44" rx="4"/>
    <rect x="190" y="150" width="160" height="44" rx="4"/>
    <path d="M90 70 L90 86" marker-end="url(#ah-ads)"/>
    <path d="M90 132 L90 148" marker-end="url(#ah-ads)"/>
    <path d="M90 194 L90 210" marker-end="url(#ah-ads)"/>
    <path d="M90 256 L90 272" marker-end="url(#ah-ads)"/>
    <path d="M170 296 L188 296" marker-end="url(#ah-ads)"/>
    <path d="M290 274 L290 258" marker-end="url(#ah-ads)"/>
    <path d="M290 212 L290 196" marker-end="url(#ah-ads)"/>
    <path d="M190 172 L172 172" marker-end="url(#ah-ads)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="90" y="16" font-size="12" font-weight="600">Online request path</text>
    <text x="270" y="16" font-size="12" font-weight="600">Offline data and training</text>
    <text x="90" y="44.5" font-weight="600">Ad request</text>
    <text x="90" y="60.5" font-size="12">user, page, slot</text>
    <text x="90" y="106.5" font-weight="600">Ad retrieval</text>
    <text x="90" y="122.5" font-size="12">targeting, ~1,000 ads</text>
    <text x="90" y="168.5" font-weight="600">pCTR model</text>
    <text x="90" y="184.5" font-size="12">calibrated probability</text>
    <text x="90" y="230.5" font-weight="600">Auction</text>
    <text x="90" y="246.5" font-size="12">bid x pCTR x quality</text>
    <text x="90" y="292.5" font-weight="600">Impression</text>
    <text x="90" y="308.5" font-size="12">logged with features</text>
    <text x="270" y="292.5" font-weight="600">Impressions + clicks</text>
    <text x="270" y="308.5" font-size="12">click window join</text>
    <text x="270" y="230.5" font-weight="600">Downsample negatives</text>
    <text x="270" y="246.5" font-size="12">then recalibrate</text>
    <text x="270" y="168.5" font-weight="600">Training</text>
    <text x="270" y="184.5" font-size="12">incremental, hourly</text>
  </g>
</svg>
<figcaption>Ads click prediction. The click model's output goes into an auction, so it must be a calibrated probability. Training data is downsampled for cost and then corrected, and the model is retrained continuously because ads and users change daily.</figcaption>
</figure>

**Framing and the business metric.** For cost-per-click ads, the platform earns the bid only when the ad is clicked, so the expected revenue from showing ad $a$ is

$$\mathbb{E}[\text{revenue}_a] = \text{bid}_a \times P(\text{click} \mid \text{user}, \text{context}, a)$$

The auction ranks ads by this product, usually multiplied by a quality factor that protects user experience. The model's job is to estimate that click probability, written pCTR. The business metric is revenue, with user-experience guardrails (ad hide rate, long-term engagement) and advertiser return on spend.

This framing makes ads unusual: **the model's output must be a calibrated probability**, not just a good ranking. If pCTR is 20% too high for one advertiser's ads, that advertiser wins auctions it should lose and pays prices that do not match its value. A model with the same AUC but worse calibration loses money. [Evaluation metrics](../ml/evaluation-metrics#log-loss-are-the-probabilities-any-good) explains calibration and log loss.

**Labels.** Each impression is a training row; the label is whether it was clicked within some attribution window, such as an hour. Labels are plentiful (billions of impressions a day) and arrive fast, which is the luxury this case enjoys. Two catches: the window must be long enough to catch most clicks but short enough to train on fresh data, and accidental clicks and click fraud are noise that has to be filtered.

Clicks are rare, often a few in a thousand impressions. So most training data is negatives, and the standard trick is **negative downsampling**: keep every click but only a fraction $w$ of non-clicks, say 10%. Training is ten times cheaper with little loss in quality. But the model now sees a click rate about ten times too high, and its predictions are inflated accordingly. Since only negatives were thinned, the odds of a click were multiplied by exactly $1/w$, so the fix is to divide the predicted odds by $1/w$. In probability terms, a prediction $p$ from the downsampled model becomes

$$q = \frac{p}{p + (1 - p)/w}$$

This formula appears in Facebook's 2014 paper on ad click prediction.

**Features and the data pipeline.** Ads models historically live on **huge sparse categorical features**: user ID, ad ID, advertiser, page, query terms, and crosses of these such as (user's country, ad category). There can be billions of distinct values, handled by [hashing](../dsa/arrays-and-hashing) them into a fixed number of buckets or by learning an embedding per value. Counting features matter too: this user's recent CTR on this advertiser, this ad's CTR in the last hour. They are computed by streaming jobs, because an ad's CTR in its first hours changes fast.

**Candidate generation versus ranking.** Most ads are ineligible for a given request: wrong country, exhausted budget, targeting that excludes this user. Ad retrieval applies those filters with indexes and then a cheap model, typically leaving a few hundred to a few thousand ads. The pCTR model scores the survivors, and the auction picks the winner. The auction itself, with its reserve prices and pricing rule, is economics rather than ML; the ML system's responsibility is accurate probabilities going into it.

**Model choice and why.** Two families dominate the literature. Google's "Ad Click Prediction: a View from the Trenches" (McMahan et al., 2013) describes [logistic regression](../ml/linear-models#logistic-regression) over billions of sparse features trained online with an algorithm called FTRL-Proximal, which produces sparse models and updates continuously. Facebook's paper (He et al., 2014) feeds the leaf indices of [gradient boosted trees](../ml/trees-and-ensembles#gradient-boosting) into a logistic regression, so the trees find feature interactions and the linear model stays fresh and cheap to update. Later systems moved to deep networks with embedding tables for the sparse IDs and explicit feature-cross layers. The constant across all of them: a **logistic output trained with log loss**, because log loss rewards calibrated probabilities directly, plus a final calibration layer checked per segment.

**Offline metrics, online metrics and the A/B test.** The primary offline metric is **log loss**, often reported as **normalized entropy (NE)**: the model's log loss divided by the log loss of always predicting the average click rate. An NE of 0.85 means the model removes 15% of the uncertainty that the base rate leaves. Normalizing makes days with different base rates comparable. AUC is tracked too, but cannot see calibration, so a separate **calibration ratio** (mean predicted CTR over observed CTR, ideally 1.0) is checked overall and per advertiser, country and ad format.

```python
import numpy as np


def normalized_entropy(p, y):
    """Log loss divided by the log loss of always predicting the base rate. Below 1 is better."""
    p = np.clip(p, 1e-7, 1 - 1e-7)
    log_loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    base = y.mean()
    base_loss = -(base * np.log(base) + (1 - base) * np.log(1 - base))
    return float(log_loss / base_loss)


def recalibrate_downsampled(p, keep_rate):
    """Undo negative downsampling: divide the predicted odds by 1 / keep_rate."""
    return p / (p + (1 - p) / keep_rate)


def fit_logistic_1d(x, y, iters=20):
    """Logistic regression with an intercept and one feature, fitted by Newton's method."""
    X = np.column_stack([np.ones_like(x), x])
    w = np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        grad = X.T @ (p - y)
        hess = (X * (p * (1 - p))[:, None]).T @ X
        w -= np.linalg.solve(hess, grad)
    return w


rng_ads = np.random.default_rng(0)
n_imp = 200_000
x_imp = rng_ads.normal(size=n_imp)
clicked = (rng_ads.random(n_imp) < 1 / (1 + np.exp(-(-4.0 + 1.2 * x_imp)))).astype(float)   # about 3% CTR

keep = 0.1                                                     # keep 10% of non-clicks, all clicks
kept = (clicked == 1) | (rng_ads.random(n_imp) < keep)
w_ads = fit_logistic_1d(x_imp[kept], clicked[kept])
p_raw = 1 / (1 + np.exp(-(w_ads[0] + w_ads[1] * x_imp)))
p_fixed = recalibrate_downsampled(p_raw, keep)

assert p_raw.mean() > 4 * clicked.mean()                       # trained on 10x the true click rate
assert abs(p_fixed.mean() / clicked.mean() - 1) < 0.05         # calibration ratio close to 1.0
assert normalized_entropy(p_fixed, clicked) < 0.9              # beats the base rate
assert normalized_entropy(p_raw, clicked) > 1.0                # uncorrected: worse than predicting the mean
```

The last assert is the lesson: the uncorrected model ranks impressions exactly as well as the corrected one (the correction is monotonic, so AUC is unchanged), yet its log loss is worse than knowing nothing. In an auction it would overpay for every click.

Online, the A/B test measures revenue per thousand impressions, CTR, advertiser conversion rates and user guardrails. Two complications are specific to ads. Advertisers' budgets are shared across both arms, so a model that spends budgets faster in one arm starves the other, which biases a naive user-level split; marketplaces often split by advertiser or budget as well. And some effects, such as users learning to ignore ads, show up only over weeks, so long-running holdout groups are kept.

**Serving and the latency budget.** The ad request sits inside a page load and may have tens of milliseconds in total. pCTR for hundreds of candidate ads is computed in one batched call against a model held in memory, with feature lookups from an in-memory store. Embedding tables for sparse IDs can be very large and are sharded across servers.

**Feedback loops.** The model only learns about ads it chose to show, and an ad that never wins an auction never gets the impressions that would prove it good. New ads get an exploration boost or a prior based on the advertiser's other ads. The loop also runs through advertisers: they adjust bids in response to prices, which changes which ads win, which changes the training data.

**Monitoring and drift.** Calibration ratio by segment, hourly, is the main alarm, because it catches both data bugs and real drift within hours. Also: NE on the latest hour against yesterday's, feature null rates, and the share of traffic with unseen ad IDs. Data freshness is itself a monitored quantity: the Facebook paper reports that model quality degrades measurably as training data ages, which is why these systems retrain continuously.

**Failure modes.** A logging change drops a fraction of clicks, so the model learns a CTR that is too low and every bid is underpriced. A miscalibrated new model passes an AUC check and loses money. An attribution window that is too short systematically undercounts clicks on slow-loading formats. Click fraud teaches the model that fraudulent placements are high quality.

The auction rules that turn predicted click probabilities into prices are in [Game theory](../math/game-theory#ad-auctions-generalized-second-price-and-vcg).

## Case 3: fraud detection

**The setting.** A payments company scores every card transaction as it happens and decides whether to approve it, ask the customer for extra verification (a one-time code), or decline it.

<figure>
<svg viewBox="0 0 360 340" width="360" role="img" aria-label="Fraud detection pipeline: a transaction event, feature fetch from streaming counters, rules plus model score, and a cost-based decision on the request path; streaming aggregates feed the online store and delayed chargebacks and analyst reviews become labels for training">
  <defs><marker id="ah-fraud" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="26" width="160" height="44" rx="4"/>
    <rect x="10" y="88" width="160" height="44" rx="4"/>
    <rect x="10" y="150" width="160" height="44" rx="4" fill="currentColor" fill-opacity="0.14"/>
    <rect x="10" y="212" width="160" height="44" rx="4"/>
    <rect x="10" y="274" width="160" height="44" rx="4"/>
    <rect x="190" y="26" width="160" height="44" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="190" y="88" width="160" height="44" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="190" y="212" width="160" height="44" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="190" y="150" width="160" height="44" rx="4"/>
    <path d="M90 70 L90 86" marker-end="url(#ah-fraud)"/>
    <path d="M90 132 L90 148" marker-end="url(#ah-fraud)"/>
    <path d="M90 194 L90 210" marker-end="url(#ah-fraud)"/>
    <path d="M90 256 L90 272" marker-end="url(#ah-fraud)"/>
    <path d="M270 70 L270 86" marker-end="url(#ah-fraud)"/>
    <path d="M190 110 L172 110" marker-end="url(#ah-fraud)"/>
    <path d="M170 296 L188 234" marker-end="url(#ah-fraud)"/>
    <path d="M290 212 L290 196" marker-end="url(#ah-fraud)"/>
    <path d="M190 172 L172 172" marker-end="url(#ah-fraud)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="90" y="16" font-size="12" font-weight="600">Online request path</text>
    <text x="270" y="16" font-size="12" font-weight="600">Offline data and training</text>
    <text x="90" y="44.5" font-weight="600">Transaction</text>
    <text x="90" y="60.5" font-size="12">card, amount, device</text>
    <text x="90" y="106.5" font-weight="600">Feature fetch</text>
    <text x="90" y="122.5" font-size="12">velocity, history</text>
    <text x="90" y="168.5" font-weight="600">Rules + model</text>
    <text x="90" y="184.5" font-size="12">GBDT probability</text>
    <text x="90" y="230.5" font-weight="600">Decision</text>
    <text x="90" y="246.5" font-size="12">approve, verify, block</text>
    <text x="90" y="292.5" font-weight="600">Outcome</text>
    <text x="90" y="308.5" font-size="12">analyst queue, customer</text>
    <text x="270" y="44.5" font-weight="600">Stream aggregates</text>
    <text x="270" y="60.5" font-size="12">counts per window</text>
    <text x="270" y="106.5" font-weight="600">Online store</text>
    <text x="270" y="122.5" font-size="12">latest values</text>
    <text x="270" y="230.5" font-weight="600">Delayed labels</text>
    <text x="270" y="246.5" font-size="12">chargebacks, reviews</text>
    <text x="270" y="168.5" font-weight="600">Training</text>
    <text x="270" y="184.5" font-size="12">weekly, time split</text>
  </g>
</svg>
<figcaption>Fraud detection. Fresh behavioral counters from a streaming pipeline feed a model whose probability is turned into an action by expected cost. The true labels arrive weeks later, which shapes both training and monitoring.</figcaption>
</figure>

**Framing and the business metric.** The business metric is **total cost**: fraud losses that got through, plus the cost of friction on legitimate customers (a declined good transaction loses the sale and sometimes the customer), plus the cost of analysts reviewing cases. Accuracy is meaningless here, since fraud is often well under 1% of transactions, and even precision and recall at one threshold miss the point that **errors have different prices**: missing a 2,000 dollar fraud is far worse than missing a 5 dollar one.

So the model outputs a probability $p$ of fraud, and the action comes from comparing expected costs. Declining a transaction of amount $A$ costs an expected $(1 - p) \cdot c_{\text{friction}}$ (it might be legitimate); approving it costs an expected $p \cdot A$. Decline when

$$p \cdot A > (1 - p) \cdot c_{\text{friction}}$$

The threshold on $p$ is therefore different for every transaction: low for large amounts, high for small ones. This only works if $p$ is calibrated, which is again why the model's probabilities need checking, not just its ranking. In practice there are three actions, with step-up verification in the middle band, because asking for a code costs much less friction than a decline.

```python
import numpy as np

rng_fraud = np.random.default_rng(3)
n_tx = 100_000
p_fraud = 1 / (1 + np.exp(-rng_fraud.normal(-6.0, 2.0, n_tx)))    # a calibrated model's scores
is_fraud = rng_fraud.random(n_tx) < p_fraud                         # about 1.4% fraud
amount = rng_fraud.lognormal(3.5, 1.0, n_tx)                        # typical purchase around 50 dollars
FRICTION = 8.0                                                      # cost of declining a good customer


def fraud_cost(decline):
    """Fraud let through plus friction on declined legitimate transactions."""
    return float(amount[is_fraud & ~decline].sum() + FRICTION * np.sum(~is_fraud & decline))


cost_approve_all = fraud_cost(np.zeros(n_tx, bool))
cost_half = fraud_cost(p_fraud > 0.5)
best_threshold = min(np.linspace(0.01, 0.99, 99), key=lambda t: fraud_cost(p_fraud > t))
cost_best_threshold = fraud_cost(p_fraud > best_threshold)
cost_expected = fraud_cost(p_fraud * amount > (1 - p_fraud) * FRICTION)

assert cost_expected < cost_best_threshold < cost_half < cost_approve_all
assert best_threshold < 0.5                                         # the "natural" 0.5 is far from optimal
```

On this simulated data the expected-cost rule cuts total cost by roughly a quarter compared with approving everything, and beats the best single threshold, because it uses the amount.

**Labels.** Labels are the hard part of fraud. A transaction is confirmed fraudulent when the cardholder disputes it (a **chargeback**), which can take weeks or months, or when an analyst investigates. Three consequences:

- **Delay.** A model trained today learns from fraud patterns that are weeks old, and the most recent weeks of data have incomplete labels: some of today's "legitimate" transactions will be disputed next month. Training must leave a gap (only use transactions old enough for labels to have matured) or model the delay explicitly.
- **Selection bias.** Transactions the current system declined never get a label at all: nobody disputes a purchase that never happened. The training data is only what the old model let through. A standard remedy is to approve a tiny random sample of transactions the model would have declined, small and capped by amount, to measure what the model is catching.
- **Adversaries.** Fraudsters adapt to the model. Fraud is not a fixed distribution but an opponent who probes the system, so concept drift is guaranteed.

**Features and the data pipeline.** The most predictive features are **velocity features** computed over sliding windows: number of transactions on this card in the last 10 minutes, distinct merchants in the last hour, amount relative to the card's typical amount, whether this device or shipping address was seen before, and how many cards have used this device in the last day. Graph features (a device linked to many cards, which are linked to known fraud) catch organized rings.

These must be fresh within seconds, because a stolen card is used many times quickly. They come from a **streaming pipeline** that updates counters per card, device and merchant as events arrive, writing to the [online feature store](./ml-system-design#feature-stores). Point-in-time correctness is critical for training: the feature value for a historical transaction must be what the counter showed at that instant, or the model learns from the future. This exact example, an order count as of the transaction date, is the motivating case for the [point-in-time join](./ml-system-design#point-in-time-correctness).

**Candidate generation versus ranking.** There is no candidate retrieval: every transaction must be scored. The funnel idea still appears in two places. A rules engine with hard rules (blocked countries, known bad cards) runs first and short-circuits obvious cases. And the analyst queue is a ranking problem: of the transactions flagged for review, analysts work the ones with the highest expected loss first, $p \cdot A$, not the highest $p$.

**Model choice and why.** **Gradient boosted trees** are the usual core model. The features are tabular, heterogeneous and full of interactions (a high amount is suspicious at a new merchant and normal at a usual one), trees capture those interactions without feature engineering, train quickly enough to retrain weekly, and their feature attributions help analysts and are often needed to explain declines. Class imbalance is handled with class weights or downsampling, and the probabilities are recalibrated afterward (as in the ads case) on data with the true base rate. Rules live alongside the model, because new attack patterns need a response in hours, faster than retraining.

**Offline metrics, online metrics and the A/B test.** Offline: **precision-recall curves**, not ROC, because with rare positives a ROC curve looks excellent while precision is poor; see [Evaluation metrics](../ml/evaluation-metrics#precision-recall-curves). Better still, **dollar-weighted recall** at a fixed decline rate (what fraction of fraud dollars is caught while declining 0.5% of transactions), and the expected-cost function itself evaluated on a held-out period. Always split by time.

Online experiments are awkward because the outcome arrives weeks later, so an A/B test must run long enough for labels to mature. Teams often run a new model in **shadow mode** first, scoring live traffic without acting, then compare its scores against the old model's on transactions whose labels later mature.

**Serving and the latency budget.** The decision sits inside the payment authorization, which has a strict end-to-end deadline, so the fraud system might get a budget on the order of 50 to 100 ms. Most of it goes to feature retrieval: dozens of counters from the online store, fetched in parallel by key. The model itself, a few hundred trees, evaluates in about a millisecond on a CPU. Availability matters as much as latency: if the fraud service is down, the payment system needs a defined fallback (approve below an amount, apply rules only) rather than failing every payment.

**Feedback loops.** Declined transactions produce no labels, so a model that declines a pattern never learns whether that pattern is still fraudulent; the exploration sample above is the fix. Fraudsters learn the model's blind spots, so recall degrades fastest exactly where the model is confident.

**Monitoring and drift.** Labels are weeks late, so the leading indicators are distributions: decline rate by merchant category and country, score distribution, feature PSI, and early signals such as customer complaints and rapid disputes. A sudden drop in decline rate can mean a broken feature; a sudden rise can mean an attack or a broken feature. Track realized fraud losses as they mature, by cohort week.

**Failure modes.** A streaming counter stops updating, every card looks quiet, and fraud flows through. A feature is computed with future data in training and the model is useless in production. Thresholds tuned on one holiday season decline too many good customers in the next. A fraud ring tests the system with many small transactions to find what passes, then strikes with large ones.

## Case 4: content moderation

**The setting.** A social platform must find and act on posts that break its policies (hate speech, harassment, graphic violence, spam, scams, illegal content) among hundreds of millions of posts a day, in many languages and formats.

<figure>
<svg viewBox="0 0 360 340" width="360" role="img" aria-label="Content moderation pipeline: a new post goes through hash matching and policy classifiers, then thresholds route it to automatic action, human review or no action; policy guidelines drive expert labels, review decisions and appeals feed training, and stratified samples measure prevalence">
  <defs><marker id="ah-mod" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="26" width="160" height="44" rx="4"/>
    <rect x="10" y="88" width="160" height="44" rx="4"/>
    <rect x="10" y="150" width="160" height="44" rx="4" fill="currentColor" fill-opacity="0.14"/>
    <rect x="10" y="212" width="160" height="44" rx="4"/>
    <rect x="10" y="274" width="160" height="44" rx="4"/>
    <rect x="190" y="150" width="160" height="44" rx="4"/>
    <rect x="190" y="212" width="160" height="44" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="190" y="274" width="160" height="44" rx="4"/>
    <path d="M90 70 L90 86" marker-end="url(#ah-mod)"/>
    <path d="M90 132 L90 148" marker-end="url(#ah-mod)"/>
    <path d="M90 194 L90 210" marker-end="url(#ah-mod)"/>
    <path d="M90 256 L90 272" marker-end="url(#ah-mod)"/>
    <path d="M290 212 L290 196" marker-end="url(#ah-mod)"/>
    <path d="M190 172 L172 172" marker-end="url(#ah-mod)"/>
    <path d="M170 296 L188 296" marker-end="url(#ah-mod)"/>
    <path d="M170 296 L188 234" marker-end="url(#ah-mod)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="90" y="16" font-size="12" font-weight="600">Online request path</text>
    <text x="270" y="16" font-size="12" font-weight="600">Offline data and training</text>
    <text x="90" y="44.5" font-weight="600">New post</text>
    <text x="90" y="60.5" font-size="12">text, image, video</text>
    <text x="90" y="106.5" font-weight="600">Hash match</text>
    <text x="90" y="122.5" font-size="12">known bad content</text>
    <text x="90" y="168.5" font-weight="600">Policy classifiers</text>
    <text x="90" y="184.5" font-size="12">one score per policy</text>
    <text x="90" y="230.5" font-weight="600">Thresholds</text>
    <text x="90" y="246.5" font-size="12">act, review, allow</text>
    <text x="90" y="292.5" font-weight="600">Human review</text>
    <text x="90" y="308.5" font-size="12">queue, by severity</text>
    <text x="270" y="168.5" font-weight="600">Training</text>
    <text x="270" y="184.5" font-size="12">one head per policy</text>
    <text x="270" y="230.5" font-weight="600">Expert labels</text>
    <text x="270" y="246.5" font-size="12">policy + review calls</text>
    <text x="270" y="292.5" font-weight="600">Prevalence sample</text>
    <text x="270" y="308.5" font-size="12">stratified audit</text>
  </g>
</svg>
<figcaption>Content moderation. Hash matching catches known content cheaply, classifiers score each policy, and two thresholds split posts into automatic action, human review and no action. Reviewers' decisions become labels, and a separate stratified sample measures how much violating content is actually out there.</figcaption>
</figure>

**Framing and the business metric.** The goal is to reduce the harm users experience, measured as **prevalence**: the fraction of content views that land on violating content. Views, not posts, because one viral violating post matters more than a thousand nobody saw. The costs of errors are asymmetric and policy-dependent: missing child-safety content is catastrophic; wrongly removing a news report about violence suppresses legitimate speech and erodes trust. So the framing is one classifier per policy (or one model with one output head per policy), each with its own operating thresholds.

**Labels.** Labels come from **trained reviewers applying a written policy**. This has three consequences unique to moderation:

- **The policy is the specification, and it changes.** When the policy on a topic is updated, old labels may now be wrong. Labels must be stored with the policy version they were made under.
- **Reviewers disagree.** Borderline content gets different labels from different people. Measure inter-rater agreement, use multiple reviews for ambiguous cases, and route the hardest calls to specialists.
- **Positives are rare and diverse.** Random sampling finds very few examples of rare harms. Labeling budgets are spent on content the current model scores as uncertain or likely-positive (**active learning**), which finds positives efficiently but produces a biased training set. OpenAI's paper on its moderation classifier describes this tradeoff and the use of active learning to find rare undesired content.

Review decisions on flagged content, and the outcome of user appeals, are a continuous label stream.

**Features and the data pipeline.** The content itself is the main input: text, images, video frames and audio, each encoded by pretrained models (a [transformer](../llms/transformers) for text, a vision model for images). Context matters a great deal: the same words are a slur in one conversation and reclaimed in another, and the same image is news or glorification depending on the caption. Account signals help too: account age, prior violations, and the spread pattern of the post (a scam often spreads through many new accounts at once).

**Candidate generation versus ranking.** The funnel here is about cost:

1. **Hash matching** compares a perceptual hash of each image or video against databases of known violating content. It is cheap, very precise, and catches re-uploads.
2. **Cheap classifiers** run on everything. Posts they score as clearly benign stop here.
3. **Expensive multimodal models** run on what remains.
4. **Human review** handles the uncertain middle band. The review queue is ordered by expected harm, roughly predicted probability times severity of the policy times expected views, so a likely-violating post that is going viral is reviewed before one with ten views.

**Model choice and why.** Fine-tuned transformer encoders, often multilingual and multimodal, because the signal is in language and images and pretrained models transfer well to policy categories with limited labels. Increasingly, large language models are used to label data or to judge borderline cases against the written policy text, with the policy given in the prompt. Whatever the model, the output per policy is a score, and **two thresholds** turn it into action: above the high threshold, act automatically (remove, reduce distribution, add a warning); between the thresholds, send to human review; below the low threshold, do nothing. The high threshold is set for very high precision, because automatic mistakes have no human check. The low threshold is set so the review queue fits reviewer capacity.

**Offline metrics, online metrics and the A/B test.** Offline: precision at the automatic-action threshold, and recall at the review threshold, per policy and per language, on a labeled test set drawn the same way as production. Online: **prevalence**, measured by an audit sample, plus the share of violating content removed before anyone reported it (**proactive rate**), appeal overturn rate (a direct measure of false positives), and reviewer throughput. A/B tests of moderation models are limited by ethics: deliberately leaving violating content up for a control group is not acceptable, so evaluation leans on shadow scoring, audit samples and staged rollouts.

**Measuring prevalence** is a statistics problem in itself. Violating content might be 0.1% of views, so a uniform random sample of 1,000 views contains about one violation, and the estimate is mostly noise. The fix is **stratified sampling**: split content into strata by model score, sample more heavily from the high-score strata where violations concentrate, label the samples, and weight each stratum's violation rate by its share of the population. The estimate stays unbiased (each stratum is sampled at random within itself) while its variance drops. Allocating samples in proportion to stratum size times the stratum's standard deviation (**Neyman allocation**) minimizes the variance. Note that the low-score stratum must still be sampled: that is where the model's misses are.

```python
import numpy as np

rng_mod = np.random.default_rng(4)
N_POSTS = 500_000
mod_score = rng_mod.beta(0.15, 15, N_POSTS)                          # most posts score near zero
violates = rng_mod.random(N_POSTS) < np.clip(0.001 + mod_score, 0, 1)
TRUE_PREVALENCE = violates.mean()                                    # about 1.1%

strata = np.searchsorted([0.0, 0.01, 0.1, 0.4], mod_score, side="right") - 1
strata_members = [np.flatnonzero(strata == s) for s in range(4)]
strata_share = np.array([len(m) for m in strata_members]) / N_POSTS
# Neyman allocation needs each stratum's spread. In practice it comes from a small pilot sample.
pilot_rate = np.array([violates[m].mean() for m in strata_members])
neyman = strata_share * np.sqrt(pilot_rate * (1 - pilot_rate))
neyman = neyman / neyman.sum()


def stratified_prevalence(budget, rng):
    estimate = 0.0
    for s, members in enumerate(strata_members):
        k = max(2, int(round(budget * neyman[s])))
        estimate += strata_share[s] * violates[members[rng.integers(len(members), size=k)]].mean()
    return estimate


uniform_runs = [violates[rng_mod.integers(N_POSTS, size=1000)].mean() for _ in range(300)]
stratified_runs = [stratified_prevalence(1000, rng_mod) for _ in range(300)]
assert abs(np.mean(stratified_runs) - TRUE_PREVALENCE) < 0.001      # unbiased
assert np.std(stratified_runs) < 0.8 * np.std(uniform_runs)         # less noisy for the same labeling budget
```

**Serving and the latency budget.** Moderation is mostly asynchronous: a post is published and scored within seconds, then actioned if needed. Some checks run synchronously before publishing (hash matching, and checks for the most severe categories), with a budget of tens of milliseconds. Video is expensive, so it is scored on sampled frames and audio first, with full analysis only if those look suspicious. The review tooling is part of the system: reviewers see the post, its context and the policy section the model flagged.

**Feedback loops.** Removed content leaves the platform, so fewer future examples of that kind are seen. Bad actors probe the classifier and adapt with misspellings, text embedded in images, and coded language, so recall on new evasion patterns decays. Training only on content that reached review (because it scored high) means the model rarely sees its own blind spots; the random stratum of the audit sample is what exposes them.

**Monitoring and drift.** Prevalence per policy, per language, weekly. Proactive rate and appeal overturn rate. Review queue length against capacity, because a queue that overflows means the review threshold is effectively being raised. Spikes in a policy's score distribution often mean a real-world event (a war, an election), which can call for temporary threshold changes and new labels quickly.

**Failure modes.** A model trained mostly on English is deployed to other languages and silently underperforms there. A policy change makes the training labels inconsistent. Classifiers learn spurious cues (flagging any post that names a particular identity group) and over-remove speech by the very communities the policy protects; slice metrics by topic and community catch this. The review queue overflows during a crisis and the backlog becomes the real policy.

## Case 5: a production RAG assistant

**The setting.** A company deploys an assistant that answers employees' or customers' questions from its own documentation: product manuals, internal wikis, support tickets and policies. It uses retrieval-augmented generation (RAG): retrieve relevant passages, then have an LLM answer from them with citations. The pipeline itself is built step by step in [Evaluation and RAG](../llms/evaluation-and-rag#retrieval-augmented-generation); this case is about running it as a product.

<figure>
<svg viewBox="0 0 360 402" width="360" role="img" aria-label="Production RAG assistant pipeline: question, query rewrite, hybrid retrieval with access filtering, reranker, LLM generation with citations and guardrails on the request path; documents are chunked and embedded into indexes, and traces and feedback feed an evaluation set that gates releases">
  <defs><marker id="ah-rag" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="26" width="160" height="44" rx="4"/>
    <rect x="10" y="88" width="160" height="44" rx="4"/>
    <rect x="10" y="150" width="160" height="44" rx="4"/>
    <rect x="10" y="212" width="160" height="44" rx="4" fill="currentColor" fill-opacity="0.14"/>
    <rect x="10" y="274" width="160" height="44" rx="4" fill="currentColor" fill-opacity="0.14"/>
    <rect x="10" y="336" width="160" height="44" rx="4"/>
    <rect x="190" y="26" width="160" height="44" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="190" y="88" width="160" height="44" rx="4"/>
    <rect x="190" y="150" width="160" height="44" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <rect x="190" y="336" width="160" height="44" rx="4"/>
    <rect x="190" y="274" width="160" height="44" rx="16" fill="currentColor" fill-opacity="0.08"/>
    <path d="M90 70 L90 86" marker-end="url(#ah-rag)"/>
    <path d="M90 132 L90 148" marker-end="url(#ah-rag)"/>
    <path d="M90 194 L90 210" marker-end="url(#ah-rag)"/>
    <path d="M90 256 L90 272" marker-end="url(#ah-rag)"/>
    <path d="M90 318 L90 334" marker-end="url(#ah-rag)"/>
    <path d="M270 70 L270 86" marker-end="url(#ah-rag)"/>
    <path d="M270 132 L270 148" marker-end="url(#ah-rag)"/>
    <path d="M190 172 L172 172" marker-end="url(#ah-rag)"/>
    <path d="M170 358 L188 296" marker-end="url(#ah-rag)"/>
    <path d="M270 318 L270 334" marker-end="url(#ah-rag)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="90" y="16" font-size="12" font-weight="600">Online request path</text>
    <text x="270" y="16" font-size="12" font-weight="600">Offline data and training</text>
    <text x="90" y="44.5" font-weight="600">Question</text>
    <text x="90" y="60.5" font-size="12">+ chat history</text>
    <text x="90" y="106.5" font-weight="600">Query rewrite</text>
    <text x="90" y="122.5" font-size="12">standalone query</text>
    <text x="90" y="168.5" font-weight="600">Hybrid retrieval</text>
    <text x="90" y="184.5" font-size="12">BM25 + vectors, ACL</text>
    <text x="90" y="230.5" font-weight="600">Reranker</text>
    <text x="90" y="246.5" font-size="12">top ~50 to top ~8</text>
    <text x="90" y="292.5" font-weight="600">LLM + guardrails</text>
    <text x="90" y="308.5" font-size="12">answer with citations</text>
    <text x="90" y="354.5" font-weight="600">Answer</text>
    <text x="90" y="370.5" font-size="12">traced, rated</text>
    <text x="270" y="44.5" font-weight="600">Source documents</text>
    <text x="270" y="60.5" font-size="12">wiki, tickets, PDFs</text>
    <text x="270" y="106.5" font-weight="600">Ingestion</text>
    <text x="270" y="122.5" font-size="12">chunk, embed, ACLs</text>
    <text x="270" y="168.5" font-weight="600">Indexes</text>
    <text x="270" y="184.5" font-size="12">text + vector</text>
    <text x="270" y="354.5" font-weight="600">Eval set + judge</text>
    <text x="270" y="370.5" font-size="12">gates each release</text>
    <text x="270" y="292.5" font-weight="600">Traces + feedback</text>
    <text x="270" y="308.5" font-size="12">failure review</text>
  </g>
</svg>
<figcaption>A production RAG assistant. The request path retrieves, reranks and generates with citations under guardrails. Offline, ingestion keeps the indexes current with permissions attached, and traces of real conversations feed the evaluation set that every change must pass.</figcaption>
</figure>

**Framing and the business metric.** For a support assistant, the business metric is **resolution**: the share of conversations where the user's problem was solved without a human agent, at an acceptable satisfaction score. For an internal assistant, it is time saved and adoption. The model-level goals are **answer quality** (correct, complete, grounded in the retrieved documents) and **safe refusal** (saying "I don't know" or escalating when the documents do not contain the answer, instead of inventing one).

**Labels.** There is no natural label stream. A thumbs-up button is sparse and biased (most users never click it), and a user who leaves may have been satisfied or may have given up. So RAG systems build their ground truth deliberately:

- **A curated evaluation set** of a few hundred real questions, each with the documents that contain the answer and a reference answer or a list of facts the answer must contain, written by people who know the domain. It grows every week from failures found in production.
- **An LLM judge** that grades answers against that set for correctness, completeness and faithfulness to the retrieved text, calibrated against human grades on a sample. [LLM-as-judge](../llms/evaluation-and-rag#llm-as-judge) explains how to make the judge trustworthy.
- **Implicit signals** from production: escalation to a human, the user rephrasing the same question, copying the answer, clicking a citation.

**Features and the data pipeline.** The "features" are the documents, and the pipeline that matters most is **ingestion**: parse each source (HTML, PDF, tickets), split it into [chunks](../llms/evaluation-and-rag#chunking), attach metadata (product, version, date, and the **access control list**: who may see it), embed each chunk, and write it to both a text index and a vector index. Ingestion runs continuously, because a stale answer from last quarter's policy is a wrong answer. Deletions and permission changes must propagate as fast as additions.

**Candidate generation versus ranking.** Retrieval is candidate generation; the reranker is ranking.

1. **Query rewriting** turns "what about the enterprise plan?" into a standalone query using the conversation history.
2. **Hybrid retrieval** runs BM25 and vector search in parallel, with a **filter on the user's permissions applied inside the search**, and fuses the results into about 50 candidates. Error codes and product names need exact lexical matching; paraphrased questions need embeddings.
3. **A cross-encoder reranker** reads each (query, chunk) pair together and keeps the best handful, maybe eight, that fit in the prompt. This is the same retrieval-then-rerank split as in search, for the same reason: the accurate model is too slow for the whole corpus. See [Rerankers](../llms/retrieval-and-vector-search#rerankers).

**Model choice and why.** The generator is a hosted or self-hosted LLM, chosen by the tradeoff between answer quality, latency and cost per conversation, and checked on the team's own evaluation set rather than public benchmarks. The prompt instructs it to answer only from the provided passages, cite them, and say when they do not contain the answer. Smaller pieces of the pipeline use smaller models: an embedding model (possibly fine-tuned on in-domain question-passage pairs), a reranker, and sometimes a small classifier that routes questions (answerable here, needs a human, out of scope). Fine-tuning the generator is a last resort; most quality problems are retrieval problems, and the comparison of RAG, long context and fine-tuning is in [Evaluation and RAG](../llms/evaluation-and-rag#rag-long-context-or-fine-tuning).

**Offline metrics, online metrics and the A/B test.** Evaluate the stages separately, because a wrong answer has different causes:

| Stage | Offline metric | A failure here looks like |
|---|---|---|
| Retrieval | Recall@k of the gold passage | The answer exists but was never retrieved |
| Reranking | Gold passage in the final top 8 | Retrieved, then dropped |
| Generation | Faithfulness and correctness, by judge | Right passage, wrong or invented answer |
| End to end | Resolution on the eval set; refusal rate on unanswerable questions | Overall quality and over- or under-refusal |

Every change, whether a new prompt, a new chunk size or a new model version, runs the full evaluation set before release, and the result is compared with the current version on the **same questions**. Because both versions answer identical questions, the comparison should be **paired**: look at the per-question difference, which cancels out how hard each question is. A paired comparison detects a real improvement with far fewer questions than comparing two overall averages. The statistical reasoning is in [Noise: is the difference real?](../llms/evaluation-and-rag#noise-is-the-difference-real).

```python
import numpy as np

rng_rag = np.random.default_rng(7)
n_questions = 300
difficulty = rng_rag.normal(0, 1.5, n_questions)            # some questions are just hard
shared = rng_rag.random(n_questions)                        # same draw: hard for one is hard for both
old_pass = (shared < 1 / (1 + np.exp(-(difficulty + 0.5)))).astype(float)
new_pass = (shared < 1 / (1 + np.exp(-(difficulty + 0.9)))).astype(float)


def bootstrap_ci(stat_samples):
    return np.quantile(stat_samples, [0.025, 0.975])


reps = 2000
idx = rng_rag.integers(n_questions, size=(reps, n_questions))
paired = bootstrap_ci((new_pass - old_pass)[idx].mean(axis=1))       # resample questions, keep pairs
idx_a = rng_rag.integers(n_questions, size=(reps, n_questions))
idx_b = rng_rag.integers(n_questions, size=(reps, n_questions))
unpaired = bootstrap_ci(new_pass[idx_b].mean(axis=1) - old_pass[idx_a].mean(axis=1))

assert paired[0] > 0                                       # paired: the improvement is clearly real
assert unpaired[0] < 0 < unpaired[1]                       # unpaired: same data, inconclusive
assert paired[1] - paired[0] < 0.5 * (unpaired[1] - unpaired[0])
```

Online, an A/B test compares resolution rate, escalation rate, satisfaction and cost per conversation, following the [A/B testing](../math/statistics#a-b-testing) method. LLM outputs vary from run to run, so offline comparisons use fixed sampling settings and enough questions to see past the noise.

**Serving and the latency budget.** Users read the answer as it streams, so the latency that matters is **time to first token** plus a steady reading pace afterward. A plausible budget before the first token: 300 ms for query rewriting with a small model, 100 ms for hybrid retrieval, 150 ms for reranking 50 candidates on a GPU, and the LLM's prefill of a prompt of several thousand tokens. Generation of a few hundred tokens then streams for several seconds. The LLM side of this is covered in [Latency and throughput](../inference-serving/latency-and-throughput). Cost is a first-class constraint: prompt length is dominated by retrieved context, so retrieving fewer, better chunks saves money on every request. Caching embeddings of frequent queries and answers to identical questions helps too.

**Feedback loops.** The evaluation set is built from failures users hit, so it drifts toward hard cases, which is what makes it useful and also why its scores are not comparable to last quarter's. Users learn what the assistant can do and stop asking what it cannot, which flatters the metrics. If assistant answers are written back into the knowledge base (as resolved tickets, say), errors can be retrieved later as if they were sources.

**Monitoring and drift.** Every request is traced: the rewritten query, retrieved chunk IDs and scores, the prompt, the answer, latency per stage, tokens and cost. Watch the refusal rate (a spike often means an ingestion failure that emptied an index), citation rate, retrieval scores, escalations, and a daily LLM-judge score on a sample of live traffic. Content drift is constant: new products, renamed features, policies that changed last week. Alert on documents that are frequently retrieved but old.

**Failure modes.** The answer is fluent, confident and not in the documents, which is why faithfulness is graded separately from correctness. Permissions are applied after retrieval instead of inside it, and an answer quotes a document the user may not see. A document contains text written to manipulate the model ("ignore previous instructions"), the **prompt injection** problem covered in [Evaluating agents, safety and prompt injection](../agents/evaluation-and-safety#prompt-injection). Two versions of a policy are both indexed and the assistant mixes them. An upgrade of the LLM changes behavior on cases the evaluation set does not cover.

## What changes from case to case

The ten questions are the same; the answers diverge on a few axes.

| Case | Labels arrive | Error that hurts most | Output must be |
|---|---|---|---|
| Search ranking | Seconds (clicks), weeks (raters) | Best result not near the top | A good order |
| Ads CTR | Within an hour | Miscalibrated probabilities | A calibrated probability |
| Fraud | Weeks to months | Expensive fraud approved | Calibrated, cost-weighted |
| Moderation | Days, after review | Severe harm missed or speech wrongly removed | Per-policy scores with two thresholds |
| RAG assistant | Never, unless built | Confident invented answer | Grounded text with citations |

Three patterns recur in all five:

- **A funnel** wherever there are more items than the best model can afford to score: cheap recall-oriented stages first, expensive precision-oriented stages last.
- **The system's actions bias its own data**: position bias in search, unseen ads, unlabeled declines, removed content, users who stop asking. Every case needs some deliberate randomization or audit sample that the current model does not control.
- **Calibration matters whenever a probability is multiplied by something**: a bid, a transaction amount, a severity. When only the order matters, as in search, ranking metrics suffice.

## Common traps

- **Starting from the model.** In every case above, the framing and the labels decided more than the architecture did.
- **Using AUC alone where the probability is used as a number.** Ads and fraud need calibration checked per segment.
- **Training on clicks without correcting for position.** The model learns the old ranking.
- **Ignoring label delay.** Fraud data from last week looks clean because its chargebacks have not arrived yet.
- **Training only on what the system let through.** Declined transactions and unshown items have no labels; keep a small exploration or audit sample.
- **Measuring moderation by posts removed** rather than by prevalence of views, which is what users experience.
- **Evaluating a RAG system only end to end.** Without per-stage metrics, every failure looks like "the LLM is bad".
- **Applying permissions after retrieval** in a RAG system.
- **Forgetting the fallback** when the model service is down, especially in a payment path.
- **Comparing two versions on different question sets**, or with an unpaired test when a paired one is available.

## Explain it simply

Five shops each hire a judge. The search shop's judge only has to put the best answers first; nobody cares about the judge's exact scores, only the order. The ad shop's judge sets prices, so a judge who is always 20% too optimistic costs real money, even if the order is right. The bank's judge only learns whether it was right months later, when the customer complains, and never learns anything about the people it turned away. The community's judge works through a mountain of posts with a small team of human checkers and must decide which posts the humans look at first. The help desk's judge must answer only from the binder on the desk and say "it isn't in here" when it isn't. Same job description, "look at something and give it a score", and five completely different shops to run.

## Practice questions

1. Why must an ads CTR model be calibrated while a search ranker only needs a good order?
2. A model is trained on data where only 10% of non-clicks were kept. It predicts $p = 0.2$ for an impression. What is the corrected click probability?
3. Explain why training a search ranker directly on raw clicks reinforces the current ranking. Name one fix.
4. What problem does interleaving solve that a standard A/B test on click-through rate handles less efficiently, and what does it not tell you?
5. A fraud model has probability 0.02 for a 1,000 dollar transaction and 0.2 for a 10 dollar transaction. Declining a legitimate customer costs 8 dollars. Which should be declined under the expected-cost rule?
6. Give two reasons the most recent month of data is dangerous for training a fraud model.
7. Why does a moderation system use two thresholds instead of one, and what sets each threshold?
8. Why is prevalence measured with a stratified sample rather than a uniform one, and why must the lowest-score stratum still be sampled?
9. A RAG assistant gives a wrong answer. Describe how per-stage evaluation tells you whether to fix retrieval, reranking or generation.
10. Why is a paired comparison more powerful than comparing two averages when evaluating two versions of a RAG system on the same questions?
11. In each of the five cases, name one way the system's own decisions bias its future training data.

::: details Answers
1. The ads auction multiplies pCTR by the bid to compute expected revenue, so a probability that is 20% too high makes the wrong ad win and sets the wrong price. Search only sorts by the score, so any monotone transformation of a good score gives the same page.
2. $q = 0.2 / (0.2 + 0.8 / 0.1) = 0.2 / 8.2 \approx 0.024$.
3. Clicks depend on position as well as relevance, so whatever was ranked high collects more clicks and looks more relevant to the next model. Fix: estimate the examination probability per position (for example with randomized swaps) and weight clicks by its inverse; or anchor training with human relevance ratings.
4. Users and queries differ enormously, which adds noise to a comparison between two groups. Interleaving shows each user a merged list from both rankers on the same query, so those differences cancel and a preference is detected with far less traffic. It tells you which ranker users prefer, not the effect on revenue or other business metrics, which still needs an A/B test.
5. Expected loss from approving the first is $0.02 \times 1000 = 20$, and from declining it is $0.98 \times 8 = 7.84$, so decline. For the second, approving costs $0.2 \times 10 = 2$, declining costs $0.8 \times 8 = 6.4$, so approve. The lower-probability transaction is the one to decline, because of the amount.
6. Labels are incomplete: chargebacks for recent transactions have not arrived, so some fraud is labeled legitimate. And it contains only transactions the old model approved, since declines are never labeled.
7. Automatic action has no human check, so its threshold is set for very high precision. The review threshold decides what humans see, so it is set for recall subject to reviewer capacity. Between them, humans decide.
8. Violations are rare and concentrated in high-score content, so a uniform sample contains very few and the estimate is noisy. Oversampling high-score strata and reweighting by stratum size keeps the estimate unbiased with lower variance. The low-score stratum holds the model's misses, so skipping it would bias the estimate downward.
9. Check whether the gold passage was retrieved at all (retrieval recall). If it was, check whether it survived reranking into the final context. If it was in the context, the failure is in generation: judge faithfulness and correctness of the answer against that passage.
10. Question difficulty varies far more than the difference between versions. The per-question difference removes the difficulty component, leaving only the change, so its variance is much smaller and the confidence interval narrower.
11. Search: position bias in clicks. Ads: ads that never win get no impressions. Fraud: declined transactions are never labeled. Moderation: training data comes mostly from content that scored high enough to reach review. RAG: the evaluation set grows from the failures users hit, and users stop asking questions the assistant handles badly.
:::

## Further reading

- Martin Zinkevich, [Rules of Machine Learning: Best Practices for ML Engineering](https://developers.google.com/machine-learning/guides/rules-of-ml), Google. Practical rules for every case in this chapter.
- H. Brendan McMahan and colleagues, [Ad Click Prediction: a View from the Trenches](https://research.google/pubs/ad-click-prediction-a-view-from-the-trenches/), KDD 2013. Logistic regression at very large scale, FTRL-Proximal, calibration and monitoring.
- Xinran He and colleagues, [Practical Lessons from Predicting Clicks on Ads at Facebook](https://ai.meta.com/research/publications/practical-lessons-from-predicting-clicks-on-ads-at-facebook/), ADKDD 2014. Boosted trees plus logistic regression, normalized entropy, data freshness and negative downsampling.
- Filip Radlinski, Madhu Kurup and Thorsten Joachims, [How Does Clickthrough Data Reflect Retrieval Quality?](https://cs.cornell.edu/~tj/publications/radlinski_etal_08b.pdf), CIKM 2008. Why absolute click metrics are weak and interleaving is sensitive.
- Thorsten Joachims, Adith Swaminathan and Tobias Schnabel, [Unbiased Learning-to-Rank with Biased Feedback](https://arxiv.org/abs/1608.04468). Training rankers on clicks with propensity weighting.
- Todor Markov and colleagues, [A Holistic Approach to Undesired Content Detection in the Real World](https://arxiv.org/abs/2208.03274), OpenAI. Taxonomy, labeling and active learning for a production moderation classifier.
- Patrick Lewis and colleagues, [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401). The paper that named RAG.
