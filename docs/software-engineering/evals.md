---
title: "Evals for AI systems"
description: "How to build evaluation sets, graders and regression suites for AI features and agents, and how to read the results through statistical noise."
reviewed: "2026-12-12"
---

# Evals for AI systems

An **eval** is a test suite for an AI system: a set of inputs, a way to grade the outputs, and a score tracked over time. Because model outputs vary, evals need careful graders and enough examples to tell a real change from noise.

## Where this fits

[Testing strategy and verification](./testing-and-verification) assumed deterministic code: the same input gives the same output, and a test either passes or fails. A feature built on a language model breaks that assumption. The same prompt can produce different outputs. Many different outputs can be acceptable. Quality comes in degrees. And the behavior shifts whenever the prompt, the model version, the retrieval index or a tool description changes. You cannot assert your way to confidence with three example tests.

An **eval** (evaluation) is the tool for this situation: a repeatable measurement of how well a system performs on a defined set of cases. Evals are to AI features what tests are to ordinary code. They are how you know whether a change helped, how you catch regressions, and how you decide whether something is good enough to ship. This chapter is about building and reading them as an engineering practice. Benchmarks for models themselves are covered in [Evaluation and RAG](../llms/evaluation-and-rag), the classification metrics used here come from [Evaluation metrics](../ml/evaluation-metrics), and evaluating multi-step agents is taken further in [Evaluating agents, safety and prompt injection](../agents/evaluation-and-safety).

## The anatomy of an eval

Every eval, from a ten-line script to a large platform, has the same parts:

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 640 190" width="640" role="img" aria-label="An eval pipeline: a dataset of cases feeds the system under test, whose outputs go to graders, whose scores are aggregated into a report. The report drives changes to the system, and failures found in production are added back to the dataset.">
  <defs>
    <marker id="ev2-arrow" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0 0 L10 4 L0 8 z" fill="currentColor"/></marker>
  </defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="40" width="120" height="60" rx="6"/><rect x="170" y="40" width="130" height="60" rx="6"/>
    <rect x="340" y="40" width="120" height="60" rx="6"/><rect x="500" y="40" width="130" height="60" rx="6"/>
    <path d="M130 70 L170 70" marker-end="url(#ev2-arrow)"/><path d="M300 70 L340 70" marker-end="url(#ev2-arrow)"/>
    <path d="M460 70 L500 70" marker-end="url(#ev2-arrow)"/>
    <path d="M565 100 L565 150 L235 150 L235 100" marker-end="url(#ev2-arrow)" stroke-dasharray="6 4"/>
    <path d="M70 150 L70 100" marker-end="url(#ev2-arrow)" stroke-dasharray="6 4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="70" y="66">Dataset</text><text x="70" y="84" font-size="12">inputs + expectations</text>
    <text x="235" y="66">System under test</text><text x="235" y="84" font-size="12">prompt, model, tools</text>
    <text x="400" y="66">Graders</text><text x="400" y="84" font-size="12">code, model, human</text>
    <text x="565" y="66">Report</text><text x="565" y="84" font-size="12">scores by slice, cost</text>
    <g font-size="12">
      <text x="400" y="168">read failures, change one thing, run again</text>
      <text x="70" y="168">add production failures</text>
    </g>
  </g>
</svg>
</div>
<figcaption>The eval loop. The dataset and graders are the specification. The system under test is what you iterate on.</figcaption>
</figure>

- **Dataset.** A list of cases. Each has an input and whatever the grader needs: a reference answer, a rubric, a set of required facts, or a test suite.
- **System under test.** The whole thing whose quality you care about, called the way production calls it: prompt, model, retrieval, tools and post-processing together.
- **Graders.** Functions that turn an output into a score.
- **Aggregation and report.** Pass rates overall and by category, plus cost and latency, compared with the previous run.

Here is a complete, small harness. The "model" is a stand-in function so that the example runs anywhere. The structure is what matters.

```python
import json
import random
import re
from dataclasses import dataclass, field


@dataclass
class Case:
    case_id: str
    prompt: str
    expected: dict
    tags: list = field(default_factory=list)


DATASET = [
    Case("c1", "My card was charged twice for order 1182.", {"category": "billing", "order_id": "1182"}, ["billing"]),
    Case("c2", "Where is my package? Order 2040 shipped a week ago.", {"category": "shipping", "order_id": "2040"}, ["shipping"]),
    Case("c3", "I want a refund for order 3311, it arrived broken.", {"category": "billing", "order_id": "3311"}, ["billing"]),
    Case("c4", "How do I change my password?", {"category": "account", "order_id": None}, ["account", "no-order"]),
    Case("c5", "Order 5127 says delivered but nothing is here.", {"category": "shipping", "order_id": "5127"}, ["shipping"]),
    Case("c6", "Cancel my subscription please.", {"category": "account", "order_id": None}, ["account", "no-order"]),
]


def ticket_triage_v1(prompt, rng):
    """Stand-in for 'prompt + model'. Returns a JSON string, like a model would."""
    text = prompt.lower()
    if "charged" in text or "refund" in text:
        category = "billing"
    elif "package" in text or "shipped" in text:
        category = "shipping"
    else:
        category = "account"
    found = re.search(r"\d{4}", prompt)
    order_id = found.group() if found else "unknown"         # a flaw: should be null
    return json.dumps({"category": category, "order_id": order_id})
```

## Graders

A grader decides whether an output is acceptable. There are three families, and a good eval mixes them.

| Grader | How it scores | Strengths | Weaknesses |
|---|---|---|---|
| **Code-based** | exact match, regular expression, JSON schema, numeric tolerance, running tests | fast, free, deterministic, debuggable | brittle for free text, blind to meaning |
| **Model-based** | another model judges the output against a rubric | handles open-ended text, scales | costs money, noisy, has biases, must itself be validated |
| **Human** | a person labels the output | the reference standard for subjective quality | slow, expensive, inconsistent between raters |

**Use the cheapest grader that actually measures what you care about.** Often that means redesigning the task so that code can grade it: ask for structured output, a multiple-choice letter, or code that a test suite can execute.

```python
def grade_valid_json(output, case):
    try:
        return isinstance(json.loads(output), dict)
    except json.JSONDecodeError:
        return False


def grade_field(name):
    def grader(output, case):
        try:
            return json.loads(output).get(name) == case.expected[name]
        except json.JSONDecodeError:
            return False
    grader.__name__ = f"grade_{name}"
    return grader


GRADERS = [grade_valid_json, grade_field("category"), grade_field("order_id")]


def run_eval(system, dataset, graders, seed=0):
    rng = random.Random(seed)
    rows = []
    for case in dataset:
        output = system(case.prompt, rng)
        scores = {g.__name__: g(output, case) for g in graders}
        rows.append({"case": case, "output": output, "scores": scores, "passed": all(scores.values())})
    return rows


def pass_rate(rows, tag=None):
    selected = [r for r in rows if tag is None or tag in r["case"].tags]
    return sum(r["passed"] for r in selected) / len(selected)


v1_rows = run_eval(ticket_triage_v1, DATASET, GRADERS)
assert round(pass_rate(v1_rows), 2) == 0.5              # c5 and the two no-order cases fail
assert pass_rate(v1_rows, tag="billing") == 1.0
assert pass_rate(v1_rows, tag="no-order") == 0.0        # the slice view shows where
```

The overall number, 50%, says little. The **slice** says everything: every case with no order number fails. Always report by category, and always read the failing outputs:

```python
failures = [(r["case"].case_id, [name for name, ok in r["scores"].items() if not ok]) for r in v1_rows if not r["passed"]]
assert failures == [("c4", ["grade_order_id"]), ("c5", ["grade_category"]), ("c6", ["grade_order_id"])]
```

Two distinct problems appear: the system invents `"unknown"` where the spec wants null, and "delivered but nothing is here" is not recognized as a shipping issue. Fix them and re-run the same eval:

```python
def ticket_triage_v2(prompt, rng):
    text = prompt.lower()
    if "charged" in text or "refund" in text:
        category = "billing"
    elif any(word in text for word in ("package", "shipped", "delivered")):
        category = "shipping"
    else:
        category = "account"
    found = re.search(r"\d{4}", prompt)
    return json.dumps({"category": category, "order_id": found.group() if found else None})


v2_rows = run_eval(ticket_triage_v2, DATASET, GRADERS)
assert pass_rate(v2_rows) == 1.0
```

This is the whole workflow in miniature: measure, look at failures, form a hypothesis, change one thing, measure again. A score of 100% on six cases you have been staring at also tells you the eval is now too easy, which the next sections deal with.

### Model-based graders

For open-ended output (a summary, an explanation, a support reply) there may be no reference string to compare against. A **model-based grader**, often called an LLM judge, is a second model call that reads the input, the output and a rubric and returns a verdict. It works well under some discipline:

- **Ask a narrow question.** "Does the reply state the refund amount and the number of days? Answer yes or no" is reliable. "Rate the quality from 1 to 10" is not.
- **Give the rubric and examples** of passing and failing outputs.
- **Ask for the reasoning before the verdict,** then parse only the verdict.
- **Validate the judge against human labels.** Label fifty outputs yourself, run the judge on the same fifty, and measure agreement. If the judge disagrees with you a quarter of the time, differences of a few points in its scores mean nothing.
- **Know the biases.** Judges tend to favor longer answers and confident tone, can be swayed by the order of options, and may be lenient toward text that resembles their own. Text inside the output can also address the judge directly, which is a prompt injection risk covered in [Evaluating agents, safety and prompt injection](../agents/evaluation-and-safety).

Agreement should be corrected for chance. If 90% of outputs are good, a judge that always says "good" agrees with you 90% of the time and is useless. **Cohen's kappa** measures agreement beyond what chance would give:

```python
def cohens_kappa(labels_a, labels_b):
    n = len(labels_a)
    observed = sum(a == b for a, b in zip(labels_a, labels_b)) / n
    categories = set(labels_a) | set(labels_b)
    by_chance = sum((labels_a.count(c) / n) * (labels_b.count(c) / n) for c in categories)
    return (observed - by_chance) / (1 - by_chance)


human = ["pass"] * 18 + ["fail"] * 2
lazy_judge = ["pass"] * 20
assert sum(h == j for h, j in zip(human, lazy_judge)) / 20 == 0.9     # looks like 90% agreement
assert cohens_kappa(human, lazy_judge) == 0.0                         # no better than chance

careful_judge = ["pass"] * 17 + ["fail"] + ["fail"] * 2
assert round(cohens_kappa(human, careful_judge), 2) == 0.77
```

## Building the dataset

The dataset decides what "good" means, so it deserves more care than the harness.

- **Start from reality.** The best cases are real inputs: production logs, support tickets, queries users typed. Invented cases reflect what you imagine users do.
- **Start small and soon.** Twenty to fifty cases written in an afternoon beat a planned thousand that never arrives. Early on, the big problems are visible at any sample size.
- **Cover the space deliberately.** Common cases, rare but important ones, known failure modes, edge cases (empty input, very long input, other languages), and adversarial inputs. Tag every case so results can be sliced.
- **Include cases where the right behavior is to decline or ask.** Otherwise you only measure eagerness.
- **Turn every production failure into a case.** This is the regression-test habit applied to evals, and over time it is how a dataset becomes valuable.
- **Keep a held-out set.** If you tune a prompt against the same cases again and again, you fit those cases. Keep a development set that you look at and a test set that you run rarely and never tune on. This is the train and test split from [Supervised learning](../ml/supervised-learning), applied to prompt engineering.
- **Version it.** Scores are comparable only on the same dataset with the same graders.
- **Check the labels.** A surprising fraction of "failures" in any eval are wrong reference answers or grader bugs. Read them before believing the number.

## Reading results through noise

Eval scores are estimates from a sample, and model outputs are random. Before acting on a difference, ask whether it could be noise.

A short simulation of how often two identical methods appear to differ over a few seeds is in [Reading papers and writing design docs](./reading-papers-and-writing-design-docs#reproducing-a-result).

### How precise is one score?

A pass rate from $n$ independent cases behaves like a binomial proportion. Its standard error is

$$
\text{SE} = \sqrt{\frac{p(1-p)}{n}}
$$

With $p = 0.8$ and $n = 50$, that is about 0.057, so a 95% interval is roughly 11 points either side. The Wilson interval is a better-behaved version for small samples and extreme rates:

```python
import math


def wilson_interval(passed, n, z=1.96):
    p = passed / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return center - half, center + half


low, high = wilson_interval(40, 50)
assert (round(low, 2), round(high, 2)) == (0.67, 0.89)       # "80%" could plausibly be 67% or 89%

low, high = wilson_interval(800, 1000)
assert (round(low, 3), round(high, 3)) == (0.774, 0.824)     # 20x the data, about 4.5x narrower
```

So "prompt B scored 84% and prompt A scored 80% on 50 cases" is not evidence of anything. Precision improves only with the square root of the sample size: halving the interval takes four times the cases.

### Comparing two versions

When both versions run on the **same cases**, do not compare the two totals as if they were independent samples. Compare case by case. Most cases are passed by both or failed by both and carry no information about the difference. Only the **discordant** cases matter: those where exactly one version passed. If the versions were equally good, a discordant case would be equally likely to favor either one, so the question becomes "is this many heads out of this many coin flips surprising?" That is an exact sign test (the idea behind McNemar's test):

```python
def paired_sign_test(a_only, b_only):
    """Two-sided p-value: a_only cases passed only by A, b_only cases passed only by B."""
    n = a_only + b_only
    k = min(a_only, b_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


# 200 cases. A passes 160, B passes 167. B looks 3.5 points better.
# Case by case: 2 cases pass only with A, 9 pass only with B, the rest agree.
assert round(paired_sign_test(a_only=2, b_only=9), 3) == 0.065       # suggestive, not conclusive
assert round(paired_sign_test(a_only=1, b_only=14), 4) == 0.001      # this would be convincing
```

Pairing is far more sensitive than comparing two independent pass rates, because it cancels out the variation in case difficulty. The statistical ideas (standard errors, hypothesis tests, p-values) are developed in [Statistics](../math/statistics).

### Randomness in the system itself

If the system is stochastic, one run per case mixes two sources of noise: which cases you sampled, and which outputs the model happened to produce. Run each case several times. Then you can separate two different questions:

- **Capability:** can it succeed at all? `pass@k` is the probability that at least one of $k$ attempts succeeds.
- **Reliability:** does it succeed every time? That is the probability that all $k$ attempts succeed.

For a per-attempt success probability $p$, with independent attempts:

```python
def at_least_one_of_k(p, k):
    return 1 - (1 - p) ** k


def all_of_k(p, k):
    return p ** k


assert round(at_least_one_of_k(0.6, 5), 3) == 0.990      # "it can do it"
assert round(all_of_k(0.6, 5), 3) == 0.078               # "it does it every time": almost never
assert round(all_of_k(0.95, 20), 2) == 0.36              # 95% per step, 20 steps in a row
```

The same system looks excellent on the first measure and terrible on the second. Which one matters depends on the product: a code suggestion a developer can regenerate is a `pass@k` product, and an agent that issues refunds unattended is an all-of-k product. The last line is the arithmetic that governs long agent runs: per-step reliability compounds, which is why [agent workflows](./agent-workflows) need checkpoints and verification between steps.

## Evals for software and for agents

When the output is code, the best grader is execution: run the generated code against a test suite the generator never saw. This is how coding benchmarks such as HumanEval and SWE-bench work. A task is a repository state plus an issue description, and the grade is whether hidden tests pass after the change. You can build the same thing for your own codebase from past merged changes: take the commit before a fix, give an agent the issue, and grade with the tests that were added in the fix.

For agents that take many steps, there are two things to grade:

- **The outcome.** Is the final state of the world correct: the file fixed, the record updated, the right answer given? Grade this first. It is what users care about, and it does not punish valid alternative routes.
- **The trajectory.** How did it get there: how many steps, which tools, any forbidden action along the way, any wasted cost? Grade this for safety constraints ("never ran a destructive command", "asked for confirmation before sending") and efficiency.

Agent evals also need a clean, resettable environment for each trial, since an agent that left state behind changes the next run. And read the transcripts: an agent can pass for the wrong reason (it edited the test) or fail for an uninteresting one (the grader expected one exact phrasing).

## Evals as a regression suite

Once an eval exists, wire it into the same machinery as tests:

- **Run it on every change** to a prompt, model version, tool description or retrieval setting. A small fast subset runs on every commit, and the full suite nightly or before release.
- **Gate on thresholds chosen with noise in mind.** "Must not drop more than the run-to-run variation" is a workable rule. Failing the build on a one-point dip in a fifty-case eval creates flaky gates.
- **Pin what you can.** Record the exact model version, prompt, dataset version and grader version with every result. Providers update models, and an unpinned alias can change behavior under you.
- **Track cost and latency** beside quality. A change that gains two points and triples the cost is a decision, not an improvement.
- **Keep the capability evals and the regression evals separate.** Regression suites should sit near 100% and alarm on any drop. Capability evals should be hard enough that there is room to see improvement. An eval where everything passes can no longer tell versions apart.

Offline evals are complemented by **online** measurement once real users are involved: A/B tests, explicit feedback, and monitoring of proxy signals such as retries, edits and escalations. Offline evals are fast and safe and only as good as the dataset. Online metrics are real and slow. Use the first to decide what to try and the second to confirm it mattered.

## Common traps

- **No eval at all.** Changing prompts by feel, checking three examples by hand, shipping. Each change fixes the example in front of you and silently breaks two others.
- **Reading only the aggregate.** An unchanged average can hide one slice improving and another collapsing.
- **Not reading outputs.** The number says how much. Only the transcripts say why, and whether the grader is right.
- **Trusting an unvalidated judge.** A model grader that has never been compared with human labels is an opinion.
- **Overfitting the eval.** Tuning against the same cases until they pass, then being surprised in production. Keep held-out cases and refresh them.
- **Contamination.** Public benchmark items may be in a model's training data, so high scores can reflect memory instead of ability. Prefer private cases drawn from your own use.
- **Tiny samples, strong claims.** Differences smaller than the confidence interval are not findings.
- **Goodhart's law.** When a measure becomes a target, it stops being a good measure. Optimizing a proxy (keyword overlap, judge score) can raise it while real quality falls.
- **Evaluating the model instead of the system.** Users experience the prompt, retrieval, tools and post-processing together. Evaluate that.
- **Leaving out cost and latency.**

## Explain it simply

When a program always gives the same answer, you can test it like a calculator: press the keys, check the number. An AI feature is more like a new employee: it usually does well, sometimes surprises you, and no two days are identical. So you do what a good manager would. You collect a folder of realistic tasks with notes on what a good answer looks like, have the system do all of them, and mark the results, by an automatic checker where the answer is clear cut, by a second AI or a person where it takes judgment. The score on that folder is your eval. Every time you change something, you run the folder again and see whether things got better or worse. And because the folder is small and the employee is a little random, you remember that a few points up or down may be luck, and you look at the actual answers, not only the score.

## Practice questions

1. Why are ordinary unit tests insufficient for an LLM-based feature?
2. Name the four parts of an eval and what each contributes.
3. Compare code-based, model-based and human graders. What is the rule for choosing among them?
4. How do you validate an LLM judge, and why is raw agreement misleading when most outputs are good?
5. An eval of 100 cases gives 90% for version A and 93% for version B. What should you conclude, and what would you do to learn more?
6. Why is a paired comparison on the same cases more sensitive than comparing two independent pass rates?
7. A system succeeds on a task 70% of the time per attempt. What is the chance it succeeds at least once in 3 attempts? Every time in 3 attempts? Which number matters for an unattended agent?
8. What is the difference between grading an agent's outcome and grading its trajectory? When do you need each?
9. Describe three ways an eval score can be high while the product is bad.
10. What should be recorded with each eval run so that results stay comparable over time?

::: details Answers
1. Outputs are not deterministic, many different outputs can be correct, quality is graded and not binary, and behavior shifts with prompt, model and data changes. A handful of exact-match assertions neither captures acceptable variation nor measures a rate of success.
2. The dataset defines the inputs and what counts as good. The system under test produces outputs the way production would. Graders convert outputs into scores. Aggregation and reporting summarize scores overall and by slice, with cost and latency, for comparison across versions.
3. Code-based graders are fast, free and deterministic but miss meaning. Model-based graders handle open-ended text but are noisy, biased and cost money. Humans are the reference for subjective quality but slow and expensive. Use the cheapest grader that truly measures the property you care about, and reshape the task (structured output, executable code) so that cheap graders apply.
4. Have people label a sample, run the judge on the same sample and measure agreement. Raw agreement is inflated by class imbalance: if 90% of outputs are good, always answering "good" gives 90% agreement. Use a chance-corrected measure such as Cohen's kappa, and look at the disagreements.
5. Nothing yet. The 95% interval on 90% with n = 100 is roughly plus or minus 6 points, larger than the gap. Compare case by case (count discordant cases and apply a sign test), add more cases, or run multiple trials per case.
6. Both versions face the same cases, so variation in case difficulty cancels. Only cases where the versions differ carry information, and the test asks whether those split unevenly. Independent comparison leaves case-difficulty variance in both estimates.
7. At least once: $1 - 0.3^3 = 0.973$. Every time: $0.7^3 = 0.343$. For an unattended agent, the every-time figure matters, since no human is picking the best of several attempts.
8. Outcome grading checks the final state or answer and allows any valid route to it. Trajectory grading checks the path: steps taken, tools used, forbidden actions, cost. Grade the outcome for correctness, and the trajectory for safety constraints and efficiency.
9. Any three of: the dataset does not resemble real usage. The prompt was tuned on the eval cases (overfitting). Benchmark items leaked into training data. The grader is lenient or buggy. The metric is a proxy that diverges from real quality. The average hides a failing slice. The eval is saturated and cannot distinguish versions. Cost or latency is unacceptable and unmeasured.
10. The exact model version, the prompt and system configuration, the dataset version, the grader versions (including any judge model and rubric), the number of trials and random seeds where applicable, and the cost and latency.
:::

## Further reading

- Anthropic, [Define success criteria and build evaluations](https://platform.claude.com/docs/en/test-and-evaluate/develop-tests), documentation on designing evals and graders.
- OpenAI, [Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices), documentation.
- Evan Miller, [Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations](https://arxiv.org/abs/2411.00640), arXiv 2024. Standard errors, clustering and paired differences for evals.
- Carlos E. Jimenez and others, [SWE-bench: Can Language Models Resolve Real-World GitHub Issues?](https://arxiv.org/abs/2310.06770), ICLR 2024. Evaluating coding systems by running hidden tests.
- Mark Chen and others, [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374), arXiv 2021. Introduces HumanEval and the pass@k metric.
- Lianmin Zheng and others, [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685), NeurIPS 2023. Measures agreement and biases of model judges.
- Hamel Husain, [Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/), a practitioner's guide built around error analysis.
