---
title: "Tool use and agent loops"
description: "How language models act: function calling with JSON Schema, the agent loop, ReAct-style reasoning and acting, stopping conditions, errors and tool design."
reviewed: "2026-12-12"
---

# Tool use and agent loops

An **AI agent** is a language model that can take actions: it calls tools (functions, APIs, a shell) through function calling, reads the results and decides what to do next in a loop until the task is done. This chapter builds that loop and the tools it uses.

## Where this fits

The chapters on [large language models](../llms/transformers) described a system with one ability: given text, produce more text. That is a real limitation. A model on its own cannot look anything up, cannot run a calculation it can only approximate, cannot read your files and cannot change anything in the world. It also knows nothing that happened after its [training data](../llms/tokenization-and-pretraining) was collected.

An **agent** removes those limits without changing the model at all. The model is given descriptions of **tools**, pieces of ordinary code it may ask to have run, and it is called in a **loop** so that it can see the results and decide what to do next. This chapter builds that loop from nothing. Everything else in agentic AI is elaboration on it:

- [Planning, memory and multi-agent setups](./planning-memory-multi-agent) is about what goes into the loop's context and how to split work across several loops.
- [The Model Context Protocol](./mcp) standardizes how tools are described and called.
- [Evaluating agents, safety and prompt injection](./evaluation-and-safety) is about what can go wrong when a loop reads untrusted text and has real powers.

The one idea to carry through all of them: **the model never does anything. It only writes text. Your code decides what that text is allowed to cause.**

## The intuition

Imagine a brilliant consultant locked in a room with no phone, no computer and no window. You can slide notes under the door and they slide notes back. They are well read, but they cannot check today's weather or your bank balance.

Now you make a deal. You give them a menu of things you are willing to do for them: "I can look up the weather in a city. I can run a calculation. I can search the company wiki." When they need one, they write a note in an agreed format: *look up the weather in Paris*. You do it and slide the result back. They read it and either ask for something else or write the final answer.

That is tool use, exactly. The consultant is the model. The menu is the list of tool definitions. The agreed note format is a structured tool call. You, running back and forth, are the agent loop. And notice who holds the power: the consultant can ask for anything, but only what you choose to carry out actually happens.

## Function calling

### The three parts of a tool

A tool is described to the model by three things:

| Part | Purpose | Who reads it |
|---|---|---|
| Name | A short identifier, such as `get_weather` | The model, and your dispatch code |
| Description | What the tool does, when to use it, what it returns | The model. This is prompt text |
| Input schema | The arguments and their types, written as [JSON Schema](https://json-schema.org/) | The model, and your validation code |

```json
{
  "name": "get_weather",
  "description": "Get the current temperature in Celsius for a city. Use this for any question about present weather.",
  "input_schema": {
    "type": "object",
    "properties": {
      "city": { "type": "string", "description": "City name, for example Paris" }
    },
    "required": ["city"]
  }
}
```

Field names differ slightly between providers, but every major API has these three parts.

### The exchange

<figure>
<svg viewBox="0 0 440 270" width="440" role="img" aria-label="Sequence of a tool call. Your code sends the prompt and tool definitions to the model. The model replies with a tool call containing a name and arguments. Your code executes the tool and gets a result. Your code sends the tool result to the model. The model replies with a final answer or another call.">
  <defs><marker id="tu-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M60 36 V258 M240 36 V258 M390 36 V258" stroke-dasharray="3 4"/>
    <path d="M240 70 H64" marker-end="url(#tu-arr)"/>
    <path d="M60 106 H236" marker-end="url(#tu-arr)"/>
    <path d="M240 142 H386" marker-end="url(#tu-arr)"/>
    <path d="M390 178 H244" marker-end="url(#tu-arr)"/>
    <path d="M240 214 H64" marker-end="url(#tu-arr)"/>
    <path d="M60 250 H236" marker-end="url(#tu-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="60" y="24">Model</text><text x="240" y="24">Your code</text><text x="390" y="24">Tool</text>
    <g font-size="12">
      <text x="150" y="62">1. prompt + tool definitions</text>
      <text x="150" y="98">2. tool call (name, arguments)</text>
      <text x="315" y="134">3. validate, execute</text>
      <text x="315" y="170">4. result</text>
      <text x="150" y="206">5. tool result</text>
      <text x="150" y="242">6. answer, or another call</text>
    </g>
  </g>
</svg>
<figcaption>One round of tool use. Steps 2 to 5 repeat until the model answers without asking for a tool.</figcaption>
</figure>

1. Your code sends the conversation plus the tool definitions.
2. Instead of prose, the model returns a **tool call**: the name of a tool and a JSON object of arguments. It then stops and waits.
3. Your code checks the call against the schema and runs the corresponding function.
4. The function returns a result.
5. Your code appends the result to the conversation as a **tool result** message, linked to the call by an id, and calls the model again.
6. The model, now able to read the result, either writes the final answer or makes another call.

### What is really happening inside the model

Nothing new. A tool call is generated **token by token** like any other text.

- The tool definitions are rendered into the prompt by the [chat template](../llms/tokenization-and-pretraining), in a format the model saw during [fine-tuning](../llms/fine-tuning).
- The model was trained on many examples where the right continuation was a structured call, so when a tool would help, the call format is the most likely next text.
- The API layer parses that text and hands your code a clean object.

Two consequences follow. First, tool definitions cost tokens on **every** request, and a hundred tools is a long prompt. Second, a call can be malformed or wrong: missing a required argument, inventing a parameter, or choosing an unsuitable tool. [Constrained decoding](../llms/inference) can guarantee that the arguments are valid JSON matching the schema. Nothing can guarantee that they are the **right** arguments. So validate, always.

How a model is forced to emit arguments that match a JSON schema is covered in [Constrained decoding and structured output](../llms/inference#constrained-decoding-and-structured-output).

## The agent loop

One round of tool use is not yet an agent. The step from "function calling" to "agent" is a `while` loop: keep calling the model, running whatever tools it asks for and feeding back the results, until it stops asking.

```text
messages = [user request]
loop:
    reply = model(messages, tools)
    append reply to messages
    if reply has no tool calls: return reply as the answer
    for each tool call in reply:
        result = execute(call)          # validated, permission-checked, time-limited
        append result to messages
```

That is the entire architecture. The model supplies the judgment: which tool, which arguments, when to stop. The loop supplies the persistence: it lets the model take many small steps, look at what happened and adjust. A task that no single response could accomplish, such as finding a bug across ten files, becomes a sequence of reads, searches, edits and test runs, each chosen in light of the last.

### A complete agent you can run

The code below is a full agent loop with tool definitions, schema validation, error handling and a step limit. One part is fake: the model. A real model would be an API call, which a tested textbook example cannot make. `ScriptedModel` stands in for it by returning a prepared sequence of replies. Everything around it is what a real agent runs.

```python
import ast
import json
import operator


# ---- Tools: ordinary functions plus the descriptions the model would see -------------------

def get_weather(city):
    table = {"Paris": 18.0, "Cairo": 31.0}
    if city not in table:
        raise ValueError(f"unknown city {city!r}. Known cities: {sorted(table)}")
    return {"city": city, "celsius": table[city]}


_ALLOWED_OPS = {ast.Add: operator.add, ast.Sub: operator.sub,
                ast.Mult: operator.mul, ast.Div: operator.truediv}


def calculator(expression):
    """Evaluate + - * / arithmetic by walking the syntax tree. Never use eval on model output."""
    def walk(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
            return _ALLOWED_OPS[type(node.op)](walk(node.left), walk(node.right))
        raise ValueError("only numbers and + - * / are allowed")
    return {"value": walk(ast.parse(expression, mode="eval").body)}


TOOLS = {
    "get_weather": {
        "description": "Current temperature in Celsius for a city.",
        "input_schema": {"type": "object",
                         "properties": {"city": {"type": "string"}},
                         "required": ["city"]},
        "function": get_weather,
    },
    "calculator": {
        "description": "Evaluate an arithmetic expression with + - * / and parentheses.",
        "input_schema": {"type": "object",
                         "properties": {"expression": {"type": "string"}},
                         "required": ["expression"]},
        "function": calculator,
    },
}


# ---- Executing a call safely ----------------------------------------------------------------

_JSON_TYPES = {"string": str, "number": (int, float), "boolean": bool, "object": dict}


def validate_arguments(schema, arguments):
    """A minimal JSON Schema check: required keys, no unknown keys, simple types."""
    for key in schema.get("required", []):
        if key not in arguments:
            return f"missing required argument {key!r}"
    for key, value in arguments.items():
        if key not in schema["properties"]:
            return f"unknown argument {key!r}"
        if not isinstance(value, _JSON_TYPES[schema["properties"][key]["type"]]):
            return f"argument {key!r} has the wrong type"
    return None


def execute_tool_call(call):
    """Run one tool call. Always returns a message. Failures become text the model can read."""
    def result(content, is_error=False):
        return {"role": "tool", "tool_call_id": call["id"], "content": content, "is_error": is_error}

    tool = TOOLS.get(call["name"])
    if tool is None:
        return result(f"Error: no tool named {call['name']!r}. Available: {sorted(TOOLS)}", True)
    problem = validate_arguments(tool["input_schema"], call["arguments"])
    if problem:
        return result(f"Error: {problem}", True)
    try:
        return result(json.dumps(tool["function"](**call["arguments"])))
    except Exception as exc:                                  # the tool itself failed
        return result(f"Error: {exc}", True)


# ---- The loop ---------------------------------------------------------------------------------

def run_agent(model, user_message, max_steps=6):
    messages = [{"role": "user", "content": user_message}]
    for _ in range(max_steps):
        reply = model(messages, TOOLS)                        # one model call
        messages.append(reply)
        if not reply.get("tool_calls"):
            return reply["content"], messages                 # no tool requested: this is the answer
        for call in reply["tool_calls"]:
            messages.append(execute_tool_call(call))
    return "Stopped: step limit reached.", messages


# ---- A stand-in for the model ---------------------------------------------------------------

class ScriptedModel:
    """Replays prepared replies. A real model would choose these by reading `messages`."""

    def __init__(self, replies):
        self.replies = iter(replies)

    def __call__(self, messages, tools):
        return next(self.replies)


def tool_call(call_id, name, **arguments):
    return {"role": "assistant", "content": "",
            "tool_calls": [{"id": call_id, "name": name, "arguments": arguments}]}


def test_agent_uses_two_tools_then_answers():
    model = ScriptedModel([
        tool_call("c1", "get_weather", city="Paris"),
        tool_call("c2", "calculator", expression="18.0 * 9 / 5 + 32"),
        {"role": "assistant", "content": "It is 18 °C in Paris, which is 64.4 °F."},
    ])
    answer, messages = run_agent(model, "How warm is it in Paris, in Fahrenheit?")

    assert answer == "It is 18 °C in Paris, which is 64.4 °F."
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "assistant", "tool", "assistant"]
    assert json.loads(messages[2]["content"]) == {"city": "Paris", "celsius": 18.0}
    assert json.loads(messages[4]["content"]) == {"value": 64.4}
```

Read the list of roles in the test. That alternating transcript, growing by two messages per step, **is** the agent's state. There is nothing else. The model has no memory between calls. Each call receives the whole transcript again and continues it.

## Reasoning before acting: ReAct

The loop works better when the model thinks about what to do before doing it. Yao et al. (2022) named this pattern **ReAct**, for reasoning and acting. The model's output interleaves three kinds of step:

| Step | Content | Example |
|---|---|---|
| Thought | Free-form reasoning about the situation and the next move | "I need the temperature first, then I can convert it." |
| Action | A tool call | `get_weather(city="Paris")` |
| Observation | The tool's result, inserted by the loop | `{"celsius": 18.0}` |

The paper compared this against acting without written reasoning and against reasoning without tools (plain [chain-of-thought](https://arxiv.org/abs/2201.11903)). Combining the two did better than either: reasoning helps the model choose sensible actions and recover from surprises, and actions ground the reasoning in real observations instead of guesses.

Why does writing thoughts help? A transformer's computation for one token is a fixed-depth forward pass. Text it has already written is part of its input for every later token. Writing a thought is the model giving itself scratch paper: intermediate conclusions become context it can attend to. The original ReAct used a text format parsed with string matching. Current APIs provide native structured tool calls and, on many models, a separate reasoning phase. The format has changed. The loop of think, act, observe has not.

Why writing out intermediate steps helps is explained in [Chain of thought](../llms/prompting-and-test-time-compute#chain-of-thought).

## Stopping

A loop needs exit conditions, and "the model says it is done" cannot be the only one. A confused model can call the same failing tool forever, each iteration costing money.

| Condition | Why it is needed |
|---|---|
| The model replies without a tool call | The normal, successful exit |
| Maximum number of steps | Guarantees termination |
| Token, time or cost budget | Long tasks resend a growing transcript on every step |
| Repeated identical calls | Detects a stuck loop early |
| A tool or the user signals completion or cancellation | Lets the environment end the task |
| A step that needs human approval | Pauses before an irreversible or risky action |

```python
def test_step_limit_stops_a_stuck_model():
    def stuck_model(messages, tools):                 # asks for the same thing forever
        return tool_call("c", "get_weather", city="Paris")

    answer, messages = run_agent(stuck_model, "weather?", max_steps=3)
    assert answer == "Stopped: step limit reached."
    assert sum(m["role"] == "tool" for m in messages) == 3
```

Hitting a limit should be reported honestly as a failure to finish, not dressed up as an answer.

## Errors are observations

When a tool fails, the natural instinct is to raise an exception and abort. In an agent loop the better move is usually to **return the error to the model as the tool result**. The model can read "unknown city 'Pariss'. Known cities: ..." and fix its own call on the next step. That is why `execute_tool_call` above never raises.

```python
def test_model_recovers_from_a_tool_error():
    model = ScriptedModel([
        tool_call("c1", "get_weather", town="Paris"),          # wrong argument name
        tool_call("c2", "get_weather", city="Atlantis"),       # valid shape, but the tool fails
        tool_call("c3", "get_weather", city="Cairo"),
        {"role": "assistant", "content": "It is 31 °C in Cairo."},
    ])
    answer, messages = run_agent(model, "Weather in Cairo?")

    tool_results = [m for m in messages if m["role"] == "tool"]
    assert tool_results[0]["is_error"] and "missing required argument 'city'" in tool_results[0]["content"]
    assert tool_results[1]["is_error"] and "unknown city 'Atlantis'" in tool_results[1]["content"]
    assert not tool_results[2]["is_error"]
    assert answer == "It is 31 °C in Cairo."


def test_calculator_rejects_code():
    out = execute_tool_call({"id": "x", "name": "calculator",
                             "arguments": {"expression": "__import__('os').getcwd()"}})
    assert out["is_error"] and "only numbers" in out["content"]
```

Two kinds of failure deserve different handling. An error the model can act on, such as a bad argument or a "not found", goes back as an observation with a message that says what to do differently. A failure of the harness itself, such as lost credentials or a crashed service, is not something the model can fix, and should stop the loop and be reported.

The last test makes a separate point. The calculator walks a syntax tree and accepts only arithmetic. It does not call `eval`. Tool arguments are text generated by a model that may have been steered by something it read, so they must be treated like input from an untrusted user. [Prompt injection](./evaluation-and-safety) is the reason.

## Workflows and agents

Not every multi-step LLM system should be an open loop. A useful distinction, drawn in Anthropic's guide to building agents, is:

- A **workflow** is a fixed sequence of model calls and code that you wrote: classify the ticket, then draft a reply, then check it against policy. The path is decided by the programmer.
- An **agent** lets the model decide the path: which tools to call, in what order, for how long.

| | Workflow | Agent |
|---|---|---|
| Control flow | In your code | Chosen by the model at run time |
| Predictability | High | Lower |
| Cost and latency | Bounded and known | Variable |
| Handles the unexpected | Only what you coded for | Yes, that is the point |
| Debugging | Ordinary software | Reading transcripts |

The trade-off is flexibility against predictability. Use the simplest thing that solves the problem: a single well-written prompt, then a workflow, and an agent only when the steps cannot be known in advance. Designing those structures and the guardrails around them is treated in [Designing agent workflows and guardrails](../software-engineering/agent-workflows).

## Designing good tools

The model can only use a tool as well as the tool is described and as well as its output can be read. Tool design is prompt engineering with a schema attached.

- **Write descriptions for a newcomer.** State what the tool does, when to use it, when not to, and what comes back. A vague description produces vague use.
- **Prefer a few clear tools to many overlapping ones.** If two tools could plausibly serve the same request, the model has to guess, and every definition costs context.
- **Name parameters unambiguously.** `user_id` is better than `id`. Use enums where there is a fixed set of choices.
- **Return what the model needs, not everything you have.** A 50,000-token JSON dump buries the answer and fills the context. Return concise, relevant fields, and support filtering and pagination for large results.
- **Make errors instructive.** "Invalid date: use YYYY-MM-DD" lets the model fix the call. "Error 400" does not.
- **Separate reading from writing.** Read-only tools are safe to call freely. Tools that change things deserve tighter permissions, confirmation or both.
- **Make actions safe to retry.** The model or the harness may repeat a call after a timeout. An idempotent operation gives the same result the second time.

### Parallel calls

A model may request several tool calls in one reply when they do not depend on each other, for example reading three files. The loop runs them, concurrently if it likes, and returns all the results before the next model call. This saves round trips. Calls that depend on each other's results still have to happen in separate steps.

## What the loop costs

Each iteration sends the **entire** transcript to the model again. If every step adds about $s$ tokens, then after $k$ steps the context holds about $ks$ tokens, and the total number of input tokens processed over the run is about

$$
s + 2s + \dots + ks = \frac{k(k+1)}{2}\, s
$$

which grows with the **square** of the number of steps. A 50-step task does not cost 50 times one step. It costs on the order of a thousand. Three things keep this manageable: [prompt caching](../llms/inference), which makes the unchanged prefix cheap to reprocess, keeping tool outputs short, and the context management techniques in the [next chapter](./planning-memory-multi-agent).

```python
def test_agent_cost_grows_quadratically():
    step_tokens = 1_000
    total = lambda k: sum(step_tokens * i for i in range(1, k + 1))
    assert total(10) == 55_000
    assert total(50) == 1_275_000
    assert total(50) / total(10) > 23          # 5x the steps, about 23x the input tokens
```

## Common misconceptions

- **"The model runs the tool."** The model emits a request as text. Your program runs the tool, and can refuse.
- **"Function calling is a different mechanism from text generation."** It is ordinary next-token generation in a trained format, parsed by the API.
- **"If the call matches the schema, it is correct."** Schema validity says the shape is right. The city can still be the wrong city.
- **"An agent is a special kind of model."** An agent is a model plus tools plus a loop. The same model is a chatbot without them.
- **"The agent remembers earlier steps."** It rereads the whole transcript on every call. If something falls out of the transcript, it is gone.
- **"More tools make a more capable agent."** Beyond a point they make a more confused and more expensive one.
- **"Tool errors should crash the run."** Most should be shown to the model, which can often correct itself.
- **"Agents are always better than fixed pipelines."** When the steps are known, a workflow is cheaper, faster and easier to trust.

## Explain it simply

A language model by itself is like a very knowledgeable person who can only talk. Ask them the time and they can only guess, because they have no watch.

Giving the model tools is like giving that person an assistant and a list of things the assistant can do: check a clock, search the web, run a calculation, open a file. The person cannot do any of it themselves. They say, "please check the weather in Paris." The assistant does it and reports back: "18 degrees." The person thinks again, maybe asks for something else, and eventually gives you an answer built on real information instead of a guess.

An agent is just that conversation on repeat: think, ask for something, read what came back, think again, until the job is done or someone says stop. The assistant in the middle is ordinary code, and it matters, because it is the only thing that actually touches the world. It can check every request, say no to dangerous ones and call time when the person keeps asking for the same thing.

## Practice questions

1. What three things define a tool for a language model, and which of them is effectively prompt text?
2. Walk through the messages exchanged when a model uses one tool to answer a question.
3. In what sense does the model "call" a function? What actually executes it?
4. Write the agent loop in pseudocode.
5. What is ReAct, and why does writing a thought before acting help a transformer?
6. List four stopping conditions an agent loop should have besides the model giving a final answer.
7. Why is it usually better to return a tool error to the model than to raise an exception? When is it not?
8. What is the difference between a workflow and an agent, and how do you choose?
9. Why does the cost of an agent run grow faster than linearly in the number of steps?
10. Why should tool arguments produced by a model be validated and never passed to something like `eval`?

::: details Answers
1. A name, a natural-language description and an input schema (JSON Schema). The description is prompt text: it is how the model decides when and how to use the tool. Parameter descriptions in the schema are too.
2. The application sends the user message and tool definitions. The model replies with a tool call (name and JSON arguments). The application validates and runs the function, appends the result as a tool result message tied to the call's id, and calls the model again. The model replies with the final answer or another call.
3. The model generates text in a trained format that names a tool and gives arguments. The API parses it into a structured object. The application's own code executes the function and decides whether to.
4. Start with the user message. Repeat: call the model with the messages and tools, append its reply, and if the reply has no tool calls return it. Otherwise execute each call, append each result and continue, until a step or budget limit is reached.
5. Interleaving reasoning (thoughts), tool calls (actions) and results (observations). The model's written thoughts become part of its input for later tokens, so intermediate conclusions are available to attend to. Reasoning guides which action to take, and observations ground the reasoning.
6. A maximum step count, a token or time or cost budget, detection of repeated identical calls, an explicit completion or cancellation signal, and a pause for human approval before risky actions.
7. The model can often read the error and correct its next call, so the task continues. It is not appropriate when the failure is in the harness or environment and the model cannot fix it, such as missing credentials. Then stop and report.
8. In a workflow the sequence of steps is fixed in code. In an agent the model chooses the steps at run time. Choose the simplest option that works: workflows when the steps are known, since they are predictable and cheap, and agents when the path cannot be specified in advance.
9. Every step resends the whole transcript, which grows each step. With about $s$ new tokens per step, total input tokens over $k$ steps are about $s\,k(k+1)/2$, which is quadratic in $k$.
10. They are generated text and can be malformed, mistaken or influenced by malicious content the model read. Validation catches bad shapes, and restricting what arguments can do (for example parsing arithmetic instead of evaluating code) limits the damage a bad call can cause.
:::

## Suggested exercises

- Add a third tool to the example, such as a unit converter with an enum argument, and extend `validate_arguments` to check enums.
- Add repeated-call detection to `run_agent`: stop if the same tool is called with the same arguments three times in a row.
- Replace `ScriptedModel` with a real model API of your choice and compare the transcript with the scripted one.
- Add a `requires_approval` flag to tool definitions and make the loop pause for a callback before running flagged tools.

## Further reading

- Yao et al., [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629) (2022).
- Wei et al., [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903) (2022).
- Schick et al., [Toolformer: Language Models Can Teach Themselves to Use Tools](https://arxiv.org/abs/2302.04761) (2023). An early demonstration of models learning when to call APIs.
- Anthropic, [Building effective agents](https://www.anthropic.com/research/building-effective-agents) (2024). The workflow versus agent distinction and common patterns.
- Anthropic, [Writing effective tools for agents](https://www.anthropic.com/engineering/writing-tools-for-agents) (2025). Practical guidance on tool descriptions and outputs.
- Anthropic, [Tool use documentation](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview), and OpenAI, [Function calling guide](https://developers.openai.com/api/docs/guides/function-calling). Official API references for the message formats.
- [JSON Schema](https://json-schema.org/). The standard used to describe tool inputs.
