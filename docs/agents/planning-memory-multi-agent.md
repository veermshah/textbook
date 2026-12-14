---
title: "Planning, memory and multi-agent setups"
description: "How agents handle long tasks: decomposition and planning, context management, long-term memory, and when to split work between an orchestrator and subagents."
reviewed: "2026-12-12"
---

# Planning, memory and multi-agent setups

Agents that work on long tasks need three things beyond a basic tool loop: a **plan** that breaks the task into steps, **memory** that keeps the right information in a limited context window, and sometimes **several agents** with separate roles. This chapter covers each and when it is worth the complexity.

## Where this fits

[Tool use and agent loops](./tool-use-and-agent-loops) built the basic agent: a model, some tools and a loop that feeds results back. That is enough for a task of a few steps. It starts to fail on long ones, for three connected reasons.

- **The model loses the thread.** With no explicit structure it takes locally reasonable steps and drifts away from the goal.
- **The context fills up.** Every observation is appended to the transcript. Eventually the window is full, and well before that, quality drops and cost climbs.
- **One loop does everything in sequence.** Independent pieces of work wait in line and pile their details into the same context.

This chapter covers the three standard responses. **Planning** gives the work a structure. **Memory** controls what the model sees at each step and what survives between sessions. **Multi-agent** designs split the work across several loops, each with its own context.

One fact from [Transformers in detail](../llms/transformers) explains all three: the model is a pure function of its input tokens. It has no state between calls. Whatever the model "knows" about the task at a given moment is exactly what is in its context window at that moment. Planning, memory and delegation are all ways of deciding what goes into that window.

## The intuition: a desk and a filing cabinet

Think of the context window as a desk. Everything the model can use right now must be on the desk. The desk is finite, and a cluttered desk makes it harder to find the page that matters.

- A **plan** is a to-do list pinned at the edge of the desk. It stays visible while papers come and go.
- **Memory** is the filing cabinet beside the desk plus the habit of using it: file what you will need later, clear what you are done with, pull a folder back out when it becomes relevant.
- **Subagents** are colleagues at their own desks. You hand one a clearly written request, they do the messy work on their desk, and they hand back a one-page summary. Your desk never sees their clutter.

## Planning

How tree search over model outputs works, and what it costs, is in [Model-based RL and search](../reinforcement-learning/model-based-and-search#tree-search-over-language-model-outputs).

### Why a model needs a plan

A language model generates one token at a time, each conditioned on what came before. Nothing in that process looks ahead. In an agent loop, the equivalent is choosing each action from the current transcript alone. On a long task this produces characteristic failures: doing steps in an order that forces rework, forgetting a requirement stated at the start, stopping after the first subgoal, or circling.

A plan fixes this by turning a hidden intention into visible text. Once the plan is written into the context, every later step is conditioned on it. The model is not planning "in its head". It is reading its own earlier decision, the same mechanism that made written reasoning useful in [ReAct](./tool-use-and-agent-loops).

### Forms of planning

| Approach | How it works | Trade-off |
|---|---|---|
| Implicit (ReAct) | Think one step ahead before each action | Adaptive, but short-sighted on long tasks |
| Plan, then execute | Write the full list of steps first, then carry them out | Coherent and inspectable, but the plan can go stale when reality differs |
| Living to-do list | Keep a written plan as external state. Tick items off and revise it as you learn | Combines the two. Costs a little context each step |
| Search over alternatives | Generate several candidate next steps, evaluate them, expand the promising ones, backtrack from dead ends | Finds solutions a single pass misses. Costs many more model calls |
| Reflection | After a failed attempt, write what went wrong and retry with that note in context | Improves over trials. Needs a reliable signal that the attempt failed |

These correspond to well-known papers. **Plan-and-Solve** prompting (Wang et al., 2023) asks the model to devise a plan and then carry it out, and reports fewer missing-step errors than plain step-by-step reasoning. **Tree of Thoughts** (Yao et al., 2023) treats reasoning as a search over a tree of partial solutions with self-evaluation and backtracking. **Reflexion** (Shinn et al., 2023) has the agent write a verbal reflection after a failed trial and keeps it in memory for the next one.

The practical default for most agents is the living to-do list. It is cheap, and it handles the fact that plans made before touching the problem are usually wrong in the details.

### Task decomposition

Planning means breaking a goal into smaller tasks, and the result has structure: some tasks depend on others, and some are independent. That is a directed acyclic graph. The tasks whose dependencies are all finished can run at the same time. Grouping tasks into such rounds is a [topological sort](../dsa/graph-algorithms).

```python
def execution_batches(plan):
    """plan maps each task to the tasks it depends on. Returns rounds of tasks runnable in parallel."""
    remaining = {task: set(deps) for task, deps in plan.items()}
    done, batches = set(), []
    while remaining:
        ready = sorted(t for t, deps in remaining.items() if deps <= done)
        if not ready:
            raise ValueError("the plan has a circular dependency")
        batches.append(ready)
        done.update(ready)
        for t in ready:
            del remaining[t]
    return batches


def test_plan_decomposition():
    plan = {
        "clarify the question": [],
        "search vendor A": ["clarify the question"],
        "search vendor B": ["clarify the question"],
        "compare prices": ["search vendor A", "search vendor B"],
        "write the report": ["compare prices"],
    }
    assert execution_batches(plan) == [
        ["clarify the question"],
        ["search vendor A", "search vendor B"],          # independent: can run in parallel
        ["compare prices"],
        ["write the report"],
    ]
```

This takes $O(V^2)$ time as written for $V$ tasks, which is fine for plans of a few dozen steps. The two searches in the middle are the kind of work that subagents, later in this chapter, are good at.

### Design choices

- **How much to plan up front.** A detailed plan gives coherence and something a human can review before any action is taken. It also commits to assumptions that the first tool call may break. Plan in detail only as far as you can see, and expect to replan.
- **Where the plan lives.** A plan that exists only in an early message can scroll out of view or be summarized away. A plan kept in a file or a dedicated tool survives.
- **When to stop and ask.** For expensive or irreversible work, showing the plan to a person before execution is one of the cheapest safeguards available.

## Memory

### Kinds of memory

The context window is the agent's **working memory**: small, fast, and the only thing the model reads directly. Everything else has to be brought into it. A widely used taxonomy, from the CoALA framework (Sumers et al., 2023), borrows from cognitive science:

| Kind | Holds | Example in an agent |
|---|---|---|
| Working | What is in the context right now | The transcript, the current plan |
| Episodic | Records of past experiences | Logs of earlier sessions, past attempts and their outcomes |
| Semantic | Facts about the world and the user | "The user's project uses PostgreSQL", retrieved documents |
| Procedural | How to do things | Instructions, saved skills, the agent's own code and prompts |

The last three are **long-term memory**. They live outside the model, in files, databases or [vector indexes](../llms/evaluation-and-rag), and are useful only if the right piece is put back on the desk at the right time.

### Why you cannot just use a bigger window

Context windows have grown very large, so it is tempting to append everything and never think about memory. Three things argue against it.

- **Cost.** Every step reprocesses the whole context. The [quadratic growth](./tool-use-and-agent-loops) of total tokens with step count gets worse the more each step leaves behind.
- **Attention is not uniform.** Models use information in the middle of a long context less reliably than information at the ends (Liu et al., 2023), and adding marginally relevant text can make answers worse, not better.
- **It still ends.** A long enough task overflows any window.

The working rule, sometimes called **context engineering**, is to treat context as a scarce budget and aim for the smallest set of high-signal tokens that lets the model do the next step well.

The position effect is described in [Long contexts and lost in the middle](../llms/inference#long-contexts-and-lost-in-the-middle).

### Managing the context during a task

| Technique | What it does | Risk |
|---|---|---|
| Trimming tool results | Drop or shorten old tool outputs once they have been used | Throwing away something needed later |
| Compaction | Replace the older part of the transcript with a summary and continue | The summary silently omits a detail that mattered |
| Structured notes | The agent writes progress, decisions and open questions to a file and rereads it when needed | Needs discipline in the prompt. Notes can go stale |
| Just-in-time retrieval | Keep references (file paths, ids, links) in context and load the content only when needed | Extra tool calls |
| Subagents | Do exploratory work in a separate context and return only a summary | Covered below |

Compaction is the most common. Here is its logic with word counts standing in for tokens and a trivial function standing in for the model call that would write the summary.

```python
def count_tokens(message):
    return len(message["content"].split())               # crude stand-in for a tokenizer


def compact(messages, budget, keep_recent, summarize):
    """If the transcript exceeds the budget, summarize everything except the task and recent turns."""
    if sum(count_tokens(m) for m in messages) <= budget:
        return messages
    task, older, recent = messages[0], messages[1:-keep_recent], messages[-keep_recent:]
    summary = {"role": "user", "content": summarize(older)}
    return [task, summary] + recent


def toy_summarizer(messages):
    """Stand-in for an LLM call: keep the first three words of each message."""
    kept = "; ".join(" ".join(m["content"].split()[:3]) for m in messages)
    return f"Summary of {len(messages)} earlier messages: {kept}"


def test_compaction():
    filler = " ".join(["detail"] * 40)
    messages = [{"role": "user", "content": "Task: migrate the billing service to the new API"}]
    for i in range(8):
        messages.append({"role": "assistant", "content": f"step {i} call tool"})
        messages.append({"role": "tool", "content": f"result {i} {filler}"})

    before = sum(count_tokens(m) for m in messages)
    compacted = compact(messages, budget=200, keep_recent=4, summarize=toy_summarizer)
    after = sum(count_tokens(m) for m in compacted)

    assert before > 300 and after < before / 2
    assert compacted[0] == messages[0]                    # the original task is pinned, never summarized
    assert compacted[-4:] == messages[-4:]                # the most recent turns are kept verbatim
    assert compacted[1]["content"].startswith("Summary of 12 earlier messages")

    # Under budget: nothing changes.
    assert compact(messages[:3], budget=200, keep_recent=4, summarize=toy_summarizer) == messages[:3]
```

Two design choices in that function are worth stating. The original task is **pinned**, because a summary of a summary of the goal is how agents forget what they were asked. And the most recent turns are kept **verbatim**, because the model needs exact details of what it just did to continue smoothly.

Compaction is lossy by nature. What a good summary must keep is decisions made, facts discovered, the current state of the work and what remains. What it can drop is raw tool output that has already been interpreted. Notes written by the agent as it goes are often more reliable than a summary written afterward, because they are produced when the detail is fresh.

### Long-term memory

Memory across sessions needs three operations, and each is a design problem.

**Writing.** What is worth keeping? Storing everything makes retrieval noisy. Storing too little makes the agent ask the same questions again. Typical candidates are stable user preferences, facts about the environment, decisions and their reasons, and lessons from failures.

**Retrieving.** Given the current situation, which memories should come back into context? This is a retrieval problem like [RAG](../llms/evaluation-and-rag), with one difference: time matters. The **Generative Agents** work (Park et al., 2023) scored each memory by a combination of three signals:

$$
\text{score} = \alpha_{\text{recency}} \cdot \text{recency} + \alpha_{\text{importance}} \cdot \text{importance} + \alpha_{\text{relevance}} \cdot \text{relevance}
$$

- **Recency** decays exponentially with the time since the memory was last accessed.
- **Importance** is a rating of how significant the memory is, assigned by a model when it is stored.
- **Relevance** is the similarity between the memory's embedding and the current query.

```python
import numpy as np


def memory_score(memory, query_vec, now_hours, decay=0.995, weights=(1.0, 1.0, 1.0)):
    recency = decay ** (now_hours - memory["last_access_hours"])
    importance = memory["importance"] / 10.0                        # rated 1 to 10 when stored
    v = memory["embedding"]
    relevance = float(v @ query_vec / (np.linalg.norm(v) * np.linalg.norm(query_vec)))
    w_rec, w_imp, w_rel = weights
    return w_rec * recency + w_imp * importance + w_rel * relevance


def test_memory_retrieval_balances_three_signals():
    # Toy 2D embeddings: axis 0 is "about food", axis 1 is "about work".
    memories = [
        {"text": "user is allergic to peanuts", "importance": 9,
         "last_access_hours": 0, "embedding": np.array([1.0, 0.0])},
        {"text": "user said the weather was nice", "importance": 1,
         "last_access_hours": 499, "embedding": np.array([0.1, 0.3])},
        {"text": "user's deadline is Friday", "importance": 7,
         "last_access_hours": 480, "embedding": np.array([0.0, 1.0])},
    ]
    query = np.array([1.0, 0.1])                                    # "suggest a snack"
    ranked = sorted(memories, key=lambda m: -memory_score(m, query, now_hours=500))

    # The allergy is 500 hours old, but it is important and relevant, so it still ranks first.
    assert ranked[0]["text"] == "user is allergic to peanuts"
    # Recency alone would have picked the small talk.
    by_recency = max(memories, key=lambda m: m["last_access_hours"])
    assert by_recency["text"] == "user said the weather was nice"
```

**Updating and forgetting.** Facts change. A memory that says "the user lives in Austin" must be replaced, not joined by a contradicting one. Generative Agents also periodically synthesized higher-level **reflections** from raw observations and stored those as new memories, so that the agent could retrieve conclusions and not only events.

A different framing comes from **MemGPT** (Packer et al., 2023), which borrows from [operating systems](../systems-and-theory/operating-systems). The context window is treated like RAM and external storage like disk. The model itself manages the hierarchy by calling tools that move information between them, paging facts out to storage when the context is under pressure and searching them back in when needed.

### The trade-offs of remembering

- **Stale and wrong memories persist.** A mistaken inference stored as a fact will be retrieved with confidence for as long as it exists.
- **Retrieval noise.** An irrelevant memory pulled into context can steer the agent wrong, the same failure as poor retrieval in RAG.
- **Privacy.** Long-term memory is stored personal data, with everything that implies about consent, access and deletion.
- **Security.** If an attacker can get text written into memory, it will be read back in a later session as trusted context. This is persistent [prompt injection](./evaluation-and-safety).

## Multi-agent setups

What reinforcement learning has learned about many learners sharing one environment is in [Continuous control and multi-agent RL](../reinforcement-learning/continuous-control-and-multi-agent#the-bridge-to-llm-agents).

### Why split one agent into several

A **multi-agent system** is several agent loops, each with its own context window and often its own instructions and tools, that pass messages to each other. There are three real reasons to build one.

- **Context isolation.** A subagent can read fifty files and return a ten-line answer. The fifty files never enter the main agent's context.
- **Parallelism.** Independent subtasks can run at the same time.
- **Specialization.** Each agent gets a focused prompt and only the tools it needs, which makes each one more reliable at its job.

### The orchestrator and workers pattern

<figure>
<svg viewBox="0 0 420 210" width="420" role="img" aria-label="Orchestrator and workers. A lead agent sends a task brief to each of three subagents. Each subagent works in its own context with its own tools and returns a short summary to the lead agent.">
  <defs><marker id="ma-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="130" y="14" width="160" height="42" rx="6"/>
    <rect x="14" y="130" width="120" height="50" rx="6"/>
    <rect x="150" y="130" width="120" height="50" rx="6"/>
    <rect x="286" y="130" width="120" height="50" rx="6"/>
    <path d="M160 56 L78 128" marker-end="url(#ma-arr)"/>
    <path d="M200 56 V128" marker-end="url(#ma-arr)"/>
    <path d="M260 56 L342 128" marker-end="url(#ma-arr)"/>
    <path d="M100 130 L176 58" marker-end="url(#ma-arr)" stroke-dasharray="5 4"/>
    <path d="M222 130 V58" marker-end="url(#ma-arr)" stroke-dasharray="5 4"/>
    <path d="M320 130 L244 58" marker-end="url(#ma-arr)" stroke-dasharray="5 4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="210" y="32">Lead agent</text><text x="210" y="48" font-size="12">plans, delegates, combines</text>
    <text x="74" y="152">Subagent 1</text><text x="74" y="168" font-size="12">own context</text>
    <text x="210" y="152">Subagent 2</text><text x="210" y="168" font-size="12">own context</text>
    <text x="346" y="152">Subagent 3</text><text x="346" y="168" font-size="12">own context</text>
    <text x="210" y="202" font-size="12">solid: task brief down. dashed: short summary back.</text>
  </g>
</svg>
<figcaption>The most common multi-agent design. Only the briefs and the summaries cross between contexts.</figcaption>
</figure>

A **lead agent** (the orchestrator) analyzes the request, breaks it into subtasks and starts a **subagent** for each. From the lead's point of view, a subagent is just a tool: it is called with a text brief and it returns a text result. Each subagent runs its own loop in a fresh context, and the lead combines the results.

The important property is what crosses the boundary. Only the brief goes down and only the summary comes back. The code below simulates that with scripted workers and measures what ends up in the lead's context.

```python
def run_subagent(brief, worker):
    """A worker runs its own loop in a private context and returns only a condensed result."""
    private_context = [brief] + worker["explores"]                  # everything it had to read
    return {"summary": worker["finding"], "tokens_used": sum(len(t.split()) for t in private_context)}


def orchestrate(task, briefs, workers):
    lead_context = [task]
    total_worker_tokens = 0
    for brief, worker in zip(briefs, workers):
        result = run_subagent(brief, worker)
        lead_context.append(result["summary"])                      # only the summary crosses back
        total_worker_tokens += result["tokens_used"]
    lead_tokens = sum(len(t.split()) for t in lead_context)
    return lead_context, lead_tokens, total_worker_tokens


def test_context_isolation():
    long_page = " ".join(["text"] * 500)
    workers = [
        {"explores": [long_page, long_page], "finding": "Vendor A charges 40 dollars per seat."},
        {"explores": [long_page, long_page, long_page], "finding": "Vendor B charges 35 dollars per seat."},
    ]
    briefs = ["Find vendor A's per-seat price. Reply in one sentence.",
              "Find vendor B's per-seat price. Reply in one sentence."]
    lead_context, lead_tokens, worker_tokens = orchestrate("Which vendor is cheaper?", briefs, workers)

    assert worker_tokens > 2_500                 # the workers read a lot
    assert lead_tokens < 30                      # the lead's context holds only the task and two findings
    assert "35 dollars" in lead_context[2]
```

### What makes delegation work

A subagent starts with an empty desk. It knows only what the brief says. Most multi-agent failures are briefing failures: the lead knows the user's real goal, the constraints and what has already been tried, and passes along a six-word instruction. A good brief states:

- the **objective**, and why it is wanted,
- the **output format** and how much detail to return,
- which **tools and sources** to use,
- the **boundaries**: what is out of scope, and when to stop.

The same applies in reverse. A subagent's reply should be a self-contained finding with its evidence, not "done".

### Other patterns

| Pattern | Structure | Fits |
|---|---|---|
| Orchestrator and workers | A lead delegates to subagents and combines the results | Broad tasks with independent parts, such as research |
| Pipeline with handoffs | Each agent finishes its stage and passes the work to the next | Work with fixed stages, such as triage then resolution |
| Evaluator and optimizer | One agent produces, another critiques, repeat until the critic is satisfied | Tasks with clear quality criteria, such as writing against a rubric |
| Conversation among peers | Agents with different roles exchange messages in a shared thread (Wu et al., 2023) | Exploratory problem solving. Hard to control |

### When not to use multiple agents

Multi-agent systems have real costs, and for many tasks a single agent with good context management is the better design.

- **Tokens.** Each agent has its own context to fill and its own loop to run. Anthropic reported in 2025 that their multi-agent research system used roughly 15 times the tokens of a chat interaction, against about 4 times for a single agent. That is only worth paying when the task is valuable and broad enough to need it.
- **Lost context.** The lead's understanding does not transfer automatically. Subagents working from thin briefs duplicate each other's work or solve slightly different problems.
- **Conflicting decisions.** When subtasks are tightly coupled, parallel agents make incompatible choices that each look fine alone. Two subagents editing related parts of a codebase is the classic case. Cognition's engineering team argued in 2025 that this is a reason to prefer a single-threaded agent with shared context for such work.
- **Harder debugging.** A failure may come from any agent or from the handoff between them.

A reasonable test: use subagents when the subtasks are **independent** and their intermediate details are **disposable**, as in searching many sources. Avoid them when every piece of work depends on decisions made in the others.

## How the three fit together

| Problem on long tasks | Tool | What it does to the context window |
|---|---|---|
| Losing the goal | Planning | Keeps a compact statement of goal and progress always in view |
| Running out of room | Memory management | Removes what is no longer needed and brings back what is |
| Too much detail in one place | Subagents | Moves detailed work into other windows and returns only results |

A capable long-running agent usually uses all three: a written plan it keeps updated, notes and compaction to stay within budget, and subagents for exploration that would otherwise flood its context.

## Common misconceptions

- **"The model plans internally, so writing the plan down is redundant."** Only text in the context influences later steps. An unwritten plan does not persist from one model call to the next.
- **"A larger context window removes the need for memory management."** Cost still grows with every token on every step, and use of long contexts is uneven.
- **"Memory means the model learned something."** The weights do not change. Memory is text stored outside the model and inserted into a later prompt.
- **"Summaries preserve what matters."** Compaction is lossy, and the loss is invisible unless you check. Pin what must not be lost.
- **"More agents means more intelligence."** It means more context windows and more coordination. It helps when work is parallel and separable and hurts when it is not.
- **"Subagents share the lead's knowledge."** They know only what the brief tells them.
- **"Multi-agent systems are cheaper because the work is divided."** They generally use several times more tokens.
- **"Stored memories are trustworthy because the agent wrote them."** They can be stale, mistaken or planted.

## Explain it simply

Picture someone working at a small desk. They can only use what is on the desk, and the desk fills up fast.

**Planning** is writing a checklist before starting and keeping it in sight. Without it they do whatever seems sensible in the moment and after an hour find they have wandered off the task. With it, every glance at the list pulls them back.

**Memory** is how they cope with the small desk. They file away papers they have finished with, jot the important points in a notebook, and when the desk gets too crowded they replace a stack of pages with a half-page summary. Tomorrow, when they start again with an empty desk, the notebook is how they know what happened yesterday. The catch is that the notebook is only as good as what they wrote in it. A wrong note will mislead them every time they read it.

**Multiple agents** is asking colleagues for help. Instead of reading fifty reports themselves, they ask three coworkers to each read some and send back a paragraph. Their own desk stays clear, and the work happens in parallel. But the coworkers only know what the request said. If the request was vague, three people come back with three answers to slightly different questions, and it cost three people's time. Delegating works for separate chores and works badly for a job where everyone needs to know what everyone else just decided.

## Practice questions

1. Why does a written plan help a language model stay on task, given that the model has no hidden state between calls?
2. Compare plan-then-execute with a living to-do list. What is the weakness of each?
3. What do Tree of Thoughts and Reflexion each add to a basic agent loop?
4. Name the four kinds of memory in the CoALA taxonomy and give an agent example of each.
5. Give three reasons not to simply append everything to a very large context window.
6. What is compaction? What should always be preserved, and what is its main risk?
7. How did Generative Agents score memories for retrieval, and why are three signals better than relevance alone?
8. What are the three benefits of using subagents, and what crosses the boundary between a lead agent and a subagent?
9. What should a good subagent brief contain?
10. When is a multi-agent design a poor choice?

::: details Answers
1. The plan becomes part of the context, so every later model call is conditioned on it. The model does not remember its intentions. It rereads them. An unwritten intention is lost after the call that had it.
2. Plan-then-execute writes all steps first and then follows them. It is coherent and reviewable but goes stale when early results contradict its assumptions. A living to-do list is revised as work proceeds, which keeps it accurate at the cost of some context and attention each step, and it gives less to review in advance.
3. Tree of Thoughts adds search: generate several candidate steps, evaluate them, expand the best and backtrack. Reflexion adds learning across attempts: after a failure the agent writes a reflection that is kept in memory for the next trial.
4. Working: the current context, such as the transcript and plan. Episodic: records of past sessions or attempts. Semantic: facts about the world or user, such as retrieved documents or preferences. Procedural: how to do things, such as instructions and saved skills.
5. Cost, since every step reprocesses the whole context and total tokens grow quadratically with steps. Uneven attention, since information in the middle of long contexts is used less reliably and irrelevant text can hurt. And any window eventually overflows on a long enough task.
6. Replacing the older part of a transcript with a summary so the task can continue within the budget. The original task and the most recent turns should be kept verbatim, along with decisions, discovered facts and current state. The risk is silently dropping a detail that later turns out to matter.
7. A weighted sum of recency (exponential decay since last access), importance (a model-assigned rating) and relevance (embedding similarity to the current query). Relevance alone ignores that some memories matter more than others and that recent events are usually more pertinent. Combining them lets an old but important and relevant memory outrank fresh trivia.
8. Context isolation, parallelism and specialization. Only the task brief goes to the subagent and only its condensed result comes back. The subagent's intermediate reading and tool output stay in its own context.
9. The objective and its purpose, the expected output format and level of detail, which tools and sources to use, and the boundaries: what is out of scope and when to stop.
10. When subtasks are tightly coupled so that each depends on decisions in the others, when the task is not valuable enough to justify several times the token cost, or when the context needed is hard to transfer in a brief. A single agent with shared context is better there.
:::

## Suggested exercises

- Extend `execution_batches` to run each batch through `run_subagent` and pass the summaries of a task's dependencies into its brief.
- Add compaction to `run_agent` from the previous chapter: call `compact` before every model call and confirm the task message is never lost.
- Implement a small long-term memory: a list of notes with embeddings (use the toy vectors here), an `add` operation that replaces contradicting notes, and retrieval with `memory_score`.
- Take a task you know well and write two subagent briefs for it, one of a single line and one that covers objective, format, tools and boundaries. List what a reader of the short one would have to guess.

## Further reading

- Wang et al., [Plan-and-Solve Prompting](https://arxiv.org/abs/2305.04091) (2023).
- Yao et al., [Tree of Thoughts: Deliberate Problem Solving with Large Language Models](https://arxiv.org/abs/2305.10601) (2023).
- Shinn et al., [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366) (2023).
- Sumers et al., [Cognitive Architectures for Language Agents](https://arxiv.org/abs/2309.02427) (2023). The CoALA memory taxonomy.
- Park et al., [Generative Agents: Interactive Simulacra of Human Behavior](https://arxiv.org/abs/2304.03442) (2023). Memory stream, retrieval scoring and reflection.
- Packer et al., [MemGPT: Towards LLMs as Operating Systems](https://arxiv.org/abs/2310.08560) (2023).
- Liu et al., [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172) (2023).
- Wu et al., [AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation](https://arxiv.org/abs/2308.08155) (2023).
- Anthropic, [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) (2025). Compaction, note-taking and subagents.
- Anthropic, [How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) (2025). Orchestrator and workers in production, including token costs.
- Cognition, [Don't Build Multi-Agents](https://cognition.com/blog/dont-build-multi-agents) (2025). The case for a single agent with shared context.
