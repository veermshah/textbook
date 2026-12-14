---
title: "Inference"
description: "How LLMs generate text and how it is made fast: sampling, the KV cache, batching, quantization and speculative decoding with draft models and EAGLE heads."
seoTitle: "LLM inference explained: sampling, KV cache, quantization"
reviewed: "2026-12-12"
---

# Inference

## Where this fits

Training produces weights. **Inference** is using them: turning a prompt into generated text. The [transformer](./transformers) chapter gave a function from tokens to next-token probabilities. This chapter is about the loop wrapped around that function, and it has two halves.

- **Decoding** is a question of quality: given the probabilities, which token do you actually emit?
- **Serving** is a question of cost: how do you run the loop quickly and cheaply for many users?

Almost every idea in the second half follows from two facts you already know. The model generates **one token at a time**, and the **causal mask** means earlier positions never depend on later ones. Keep those in mind and the KV cache, batching tricks and speculative decoding stop being a list of techniques and become consequences.

This chapter is the conceptual map: what each technique is, why it works and what it trades. The engineering depth lives in the chapters on LLM inference and serving systems, starting with [Prefill, decode and the KV cache](../inference-serving/prefill-and-decode). Each section below links to its deeper counterpart.

## The generation loop

A decoder-only model produces text autoregressively:

1. Run the forward pass on the tokens so far.
2. Take the logits at the **last** position and turn them into a probability distribution.
3. Choose one token from that distribution.
4. Append it to the sequence and go back to step 1.

The loop stops when the model emits a special end-of-sequence token, when a maximum number of new tokens is reached, or when the output contains a stop string chosen by the caller.

Two things about this loop drive everything else. First, step 3 is a free choice, and different choices give very different text. Second, the loop is inherently sequential: token 50 cannot be computed before token 49 exists. Generating $m$ tokens takes $m$ forward passes. That is the cost every serving technique below attacks.

## Decoding: choosing the next token

### Greedy decoding

Always take the most probable token. It is deterministic and simple. It is a good choice when there is one right answer, such as extracting a field or doing arithmetic. For open-ended writing it tends to produce bland, repetitive text, because the single most likely continuation at each step is rarely the most interesting one and small loops reinforce themselves.

### Temperature

Sampling picks a token at random according to the model's probabilities. **Temperature** $T$ reshapes those probabilities before sampling by dividing the logits $z$:

$$
p_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}
$$

- $T = 1$ leaves the distribution unchanged.
- $T < 1$ sharpens it: likely tokens become more likely. As $T \to 0$ it approaches greedy decoding.
- $T > 1$ flattens it: unlikely tokens get more chance.

Temperature is a single dial between predictable and diverse.

### Top-k and top-p

Even at $T = 1$, a vocabulary of 100,000 tokens has a long tail of tokens that each have a tiny probability but together have a noticeable one. Sampling from the tail occasionally produces a nonsensical token, and one bad token can derail everything after it. Truncation methods cut the tail off.

- **Top-k** keeps the $k$ most probable tokens and renormalizes. The problem is that a fixed $k$ is wrong in both directions: when the model is sure, $k = 50$ still lets in 49 bad options, and when many continuations are reasonable, $k = 50$ may cut good ones.
- **Top-p**, or **nucleus sampling** (Holtzman et al., 2019), adapts to the situation. Sort the tokens by probability and keep the smallest set whose total probability is at least $p$. When the model is confident that set is tiny. When it is uncertain the set is large.

```python
import numpy as np


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def apply_temperature(logits, T):
    return softmax(logits / T)


def top_k_filter(probs, k):
    keep = np.argsort(probs)[::-1][:k]
    out = np.zeros_like(probs)
    out[keep] = probs[keep]
    return out / out.sum()


def top_p_filter(probs, p):
    order = np.argsort(probs)[::-1]
    cumulative = np.cumsum(probs[order])
    cutoff = np.searchsorted(cumulative, p) + 1      # smallest prefix whose mass reaches p
    keep = order[:cutoff]
    out = np.zeros_like(probs)
    out[keep] = probs[keep]
    return out / out.sum()


def test_decoding_strategies():
    logits = np.array([2.0, 1.0, 0.0, -1.0])

    assert np.allclose(apply_temperature(logits, 1.0).round(3), [0.644, 0.237, 0.087, 0.032])
    assert np.allclose(apply_temperature(logits, 0.5).round(3), [0.865, 0.117, 0.016, 0.002])  # sharper
    assert np.allclose(apply_temperature(logits, 2.0).round(3), [0.455, 0.276, 0.167, 0.102])  # flatter
    assert np.argmax(apply_temperature(logits, 0.01)) == 0                                     # nearly greedy

    probs = apply_temperature(logits, 1.0)
    assert np.allclose(top_k_filter(probs, 2).round(3), [0.731, 0.269, 0.0, 0.0])

    # Cumulative mass is 0.644, 0.881, 0.968, 1.0. The first prefix reaching 0.9 has three tokens.
    nucleus = top_p_filter(probs, 0.9)
    assert np.count_nonzero(nucleus) == 3 and nucleus[3] == 0.0

    # A confident distribution gives a small nucleus, an uncertain one a large nucleus.
    confident = softmax(np.array([8.0, 1.0, 0.0, -1.0]))
    assert np.count_nonzero(top_p_filter(confident, 0.9)) == 1
    uncertain = softmax(np.array([0.1, 0.0, 0.0, -0.1]))
    assert np.count_nonzero(top_p_filter(uncertain, 0.9)) == 4
```

### Beam search

Greedy decoding commits to one token at a time and can miss a sequence that starts with a slightly less likely token but is much more likely overall. **Beam search** keeps the $b$ best partial sequences at each step, extends each with every possible token, and keeps the best $b$ of the results. It approximates finding the single most probable sequence.

It works well when the output is tightly determined by the input, as in translation. For open-ended generation it works badly: Holtzman et al. showed that the most probable sequences are generic and repetitive and do not look like human writing, which is full of locally surprising choices. This is why chat models sample instead of searching.

### Constrained decoding

Sometimes the output must follow a format exactly, for example JSON matching a schema for a [tool call](../agents/tool-use-and-agent-loops). **Constrained decoding** enforces it at the sampling step: before choosing a token, set the probability of every token that would break the format to zero and renormalize. A grammar or state machine tracks which tokens are legal next. The model can still choose badly within the format, but it cannot produce invalid syntax. It combines with every method above, since it only removes options before the usual sampling happens. The mechanism, its costs and its pitfalls get their own section: [Constrained decoding and structured output](#constrained-decoding-and-structured-output).

### Trade-offs

| Method | Deterministic | Best for | Weakness |
|---|---|---|---|
| Greedy | Yes | Single-answer tasks | Bland, can loop |
| Temperature | No | Tuning diversity | High values let in nonsense |
| Top-k | No | Removing the tail | A fixed cutoff does not adapt |
| Top-p | No | General-purpose sampling | One more dial to set |
| Beam search | Yes | Translation-like tasks | Generic text, $b$ times the compute |

Temperature and truncation are usually combined: scale the logits, cut the tail, sample.

Sampling several answers and voting or verifying is covered in [Prompting, reasoning and test-time compute](./prompting-and-test-time-compute#self-consistency).

## Constrained decoding and structured output

### The problem: almost-valid output

Programs do not read prose. When a model's output feeds a parser, as in a [tool call](../agents/tool-use-and-agent-loops), the text must be exactly right: one missing quote or trailing comma and the parse fails. A model trained on a great deal of JSON produces valid JSON most of the time, which is the trouble. "Most of the time" compounds.

- **Per token.** If each token independently has a 0.1% chance of breaking the format, a 500-token object comes out valid with probability $0.999^{500} \approx 0.61$.
- **Per call.** If each call returns a parseable result 95% of the time, a pipeline of 20 calls gets through cleanly with probability $0.95^{20} \approx 0.36$.

The usual patch is to ask nicely in the prompt, parse, and retry on failure. Retries cost a full generation each, make latency unpredictable, and are not independent trials: the input that tripped the model once tends to trip it again. Constrained decoding removes the failure instead of retrying it.

### The mechanism: mask, renormalize, sample

Only one step of the generation loop changes. Keep a small machine that knows what the format allows next. At each step:

1. Ask the machine for the set of tokens that keep the output a **valid prefix**, meaning text that can still be extended into a complete valid output.
2. Set the logit of every other token to $-\infty$, so its probability after the softmax is exactly zero.
3. Renormalize and sample as usual (temperature and top-p still apply).
4. Advance the machine by the token that was chosen.

The end-of-sequence token is allowed only when the text so far is already complete. The model's weights are untouched, and the method needs access to the full logit vector, which is why it lives inside the serving engine and not in client code.

### Regular constraints: a state machine over tokens

If the format is a regular expression (a date, an enum, a number, a flat record with fixed keys), it compiles to a [deterministic finite automaton](../systems-and-theory/automata-theory#deterministic-finite-automata): a fixed set of states and a table saying which state each character leads to. The catch is that the automaton reads characters and the model emits tokens. Lifting one to the other is direct: **a token is allowed in a state if walking its characters one at a time never leaves the machine**, and the state where the walk ends is the next state.

Checking every token at every step would cost a walk over the whole vocabulary, on the order of 100,000 tokens, per generated token. But the answer depends only on the state, and there are finitely many states. So precompute an **index** from each state to its allowed tokens once, when the constraint is compiled. During generation the mask is a table lookup. This is the construction of Willard and Louf (2023).

Here it is for the language `{"n":INT}`, with a 20-token vocabulary whose tokens straddle the format the way real ones do.

```python
import math
import random

# Character-level DFA for the language  {"n":INT}  where INT follows JSON's integer rule:
# an optional minus sign, then either 0 or digits with no leading zero. State 9 accepts.
DIGITS = "0123456789"
JSON_INT_DFA = {
    0: {"{": 1},
    1: {'"': 2},
    2: {"n": 3},
    3: {'"': 4},
    4: {":": 5},
    5: {"-": 6, "0": 7, **{d: 8 for d in "123456789"}},
    6: {"0": 7, **{d: 8 for d in "123456789"}},
    7: {"}": 9},
    8: {"}": 9, **{d: 8 for d in DIGITS}},
    9: {},
}
ACCEPTING = {9}

# A toy vocabulary. Like a real one, its tokens are multi-character and cut across the format.
EOS = "<eos>"
TOY_VOCAB = ["{", "}", '"', ":", "n", "-", "0", "7", "12", "00", "-3",
             '{"', 'n"', '":', '{"n":', "0}", "5}", "yes", " ", EOS]


def walk_chars(state, text):
    """Run the DFA over text from state. Returns the end state, or None if it falls off."""
    for ch in text:
        state = JSON_INT_DFA[state].get(ch)
        if state is None:
            return None
    return state


def dfa_accepts(text):
    return walk_chars(0, text) in ACCEPTING


def build_token_index(vocab):
    """index[state] maps each allowed token id to the state it leads to. Built once."""
    index = {}
    for state in JSON_INT_DFA:
        allowed = {}
        for token_id, token in enumerate(vocab):
            if token == EOS:
                if state in ACCEPTING:               # stopping is legal only on a complete output
                    allowed[token_id] = state
            else:
                end = walk_chars(state, token)
                if end is not None:
                    allowed[token_id] = end
        index[state] = allowed
    return index


TOKEN_INDEX = build_token_index(TOY_VOCAB)


def toy_model_probs(rng, state, leak=0.05):
    """Stand-in for a model that has learned the format well but not perfectly: at every
    step it puts a total of `leak` probability on tokens that break the format."""
    legal = TOKEN_INDEX[state] if state is not None else {}
    weights = [rng.uniform(0.5, 1.5) for _ in TOY_VOCAB]
    legal_total = sum(w for i, w in enumerate(weights) if i in legal)
    illegal_total = sum(w for i, w in enumerate(weights) if i not in legal)
    if not legal:                                    # already off the rails: anything goes
        return [w / illegal_total for w in weights]
    return [w * (1 - leak) / legal_total if i in legal else w * leak / illegal_total
            for i, w in enumerate(weights)]


def mask_and_renormalize(probs, allowed):
    """Zero every disallowed token (minus infinity in logit space) and rescale to sum to 1."""
    kept = [p if i in allowed else 0.0 for i, p in enumerate(probs)]
    total = sum(kept)
    return [p / total for p in kept]


def generate_json_int(rng, constrained, max_new_tokens=40):
    state, text = 0, ""
    for _ in range(max_new_tokens):
        probs = toy_model_probs(rng, state)
        if constrained:
            probs = mask_and_renormalize(probs, TOKEN_INDEX[state])   # one dictionary lookup
        token_id = rng.choices(range(len(TOY_VOCAB)), weights=probs)[0]
        token = TOY_VOCAB[token_id]
        if token == EOS:
            return text, "stop"
        text += token
        state = walk_chars(state, token) if state is not None else None
    return text, "length"


def test_token_mask_at_one_state():
    # State 5 is "just after the colon". Seven of the twenty tokens keep the output a valid prefix.
    allowed = {TOY_VOCAB[i]: nxt for i, nxt in TOKEN_INDEX[5].items()}
    assert allowed == {"-": 6, "0": 7, "7": 8, "12": 8, "-3": 8, "0}": 9, "5}": 9}
    assert walk_chars(5, "00") is None                 # each "0" alone is fine, "00" is not
    assert [TOY_VOCAB[i] for i in TOKEN_INDEX[9]] == [EOS]
    assert all(TOKEN_INDEX[s] for s in JSON_INT_DFA)   # no state is a dead end for this vocabulary

    probs = mask_and_renormalize([1 / 20] * 20, TOKEN_INDEX[5])
    assert math.isclose(sum(probs), 1.0) and sum(p > 0 for p in probs) == 7


def test_constrained_sampling_is_always_valid():
    rng = random.Random(0)
    constrained = [generate_json_int(rng, constrained=True) for _ in range(2000)]
    assert all(reason == "stop" and dfa_accepts(text) for text, reason in constrained)
    assert len({text for text, _ in constrained}) > 50          # still random, not one fixed string

    free = [generate_json_int(rng, constrained=False) for _ in range(2000)]
    valid_rate = sum(dfa_accepts(text) and reason == "stop" for text, reason in free) / len(free)
    assert 0.55 < valid_rate < 0.85        # a 5% slip per token loses about a quarter of outputs


def test_truncation_breaks_the_guarantee():
    rng = random.Random(1)
    cut = [generate_json_int(rng, constrained=True, max_new_tokens=3) for _ in range(2000)]
    assert all(walk_chars(0, text) is not None for text, _ in cut)     # always a valid prefix
    assert any(not dfa_accepts(text) for text, _ in cut)               # but often not a whole object


def count_tokenizations(text, vocab):
    ways = [1] + [0] * len(text)                       # ways[i]: tokenizations of text[:i]
    for i in range(1, len(text) + 1):
        ways[i] = sum(ways[i - len(t)] for t in vocab if t != EOS and text[:i].endswith(t))
    return ways[-1]


def test_one_string_many_token_paths():
    assert count_tokenizations('{"n":12}', TOY_VOCAB) == 7
    for tokens in (['{"n":', "12", "}"], ["{", '"', 'n"', ":", "12", "}"]):
        state = 0
        for token in tokens:
            state = TOKEN_INDEX[state][TOY_VOCAB.index(token)]         # every path stays legal
        assert state in ACCEPTING


def test_failure_rates_compound():
    assert round(0.999 ** 500, 2) == 0.61      # per-token slips over a 500-token object
    assert round(0.95 ** 20, 2) == 0.36        # per-call failures over a 20-call pipeline


def test_local_masking_is_not_global_conditioning():
    # First token A (0.9) or B (0.1). After A only 1% of the mass is valid; after B all of it is.
    p_valid_a, p_valid_b = 0.9 * 0.01, 0.1 * 1.0
    assert round(p_valid_a / (p_valid_a + p_valid_b), 3) == 0.083      # A's share among valid outputs
    # Token masking cannot see that A is nearly a dead end: both first tokens are legal,
    # so it still picks A with probability 0.9 and then forces the rare valid continuation.
    constrained_share_of_a = 0.9
    assert constrained_share_of_a > 10 * p_valid_a / (p_valid_a + p_valid_b)
```

Building the index costs $O(\lvert Q \rvert \cdot \lvert V \rvert \cdot \ell)$ for $\lvert Q \rvert$ states, $\lvert V \rvert$ tokens and maximum token length $\ell$, paid once per constraint. Each step then costs a lookup plus applying the mask to the logits.

<figure>
<svg viewBox="0 0 360 322" width="360" role="img" aria-label="A ten-state machine for an object with one integer field. States 0 to 4 read the opening brace, quote, n, quote. A colon leads to state 5, which branches on minus, zero or a nonzero digit into states 6, 7 and 8, and a closing brace leads to accepting state 9. Below, the token mask at state 5: seven tokens allowed, thirteen blocked.">
  <defs><marker id="cd-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <circle cx="40" cy="36" r="15"/><circle cx="110" cy="36" r="15"/><circle cx="180" cy="36" r="15"/>
    <circle cx="250" cy="36" r="15"/><circle cx="320" cy="36" r="15"/>
    <circle cx="320" cy="150" r="15" stroke-width="3"/>
    <circle cx="240" cy="150" r="15"/><circle cx="150" cy="105" r="15"/><circle cx="150" cy="195" r="15"/>
    <circle cx="50" cy="150" r="15"/><circle cx="50" cy="150" r="11"/>
    <path d="M4 36 H24" marker-end="url(#cd-arr)"/>
    <path d="M55 36 H94" marker-end="url(#cd-arr)"/><path d="M125 36 H164" marker-end="url(#cd-arr)"/>
    <path d="M195 36 H234" marker-end="url(#cd-arr)"/><path d="M265 36 H304" marker-end="url(#cd-arr)"/>
    <path d="M320 51 V134" marker-end="url(#cd-arr)"/>
    <path d="M305 150 H256" marker-end="url(#cd-arr)"/>
    <path d="M311 138 Q240 88 166 102" marker-end="url(#cd-arr)"/>
    <path d="M311 162 Q240 212 166 198" marker-end="url(#cd-arr)"/>
    <path d="M227 142 L164 112" marker-end="url(#cd-arr)"/>
    <path d="M227 158 L164 188" marker-end="url(#cd-arr)"/>
    <path d="M136 111 L64 144" marker-end="url(#cd-arr)"/>
    <path d="M136 189 L64 156" marker-end="url(#cd-arr)"/>
    <path d="M142 208 C128 238 172 238 158 208" marker-end="url(#cd-arr)"/>
    <path d="M16 262 H344" stroke-width="1" opacity="0.5"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="40" y="40">0</text><text x="110" y="40">1</text><text x="180" y="40">2</text><text x="250" y="40">3</text><text x="320" y="40">4</text>
    <text x="320" y="154">5</text><text x="240" y="154">6</text><text x="150" y="109">7</text><text x="150" y="199">8</text><text x="50" y="154">9</text>
    <text x="75" y="28">{</text><text x="145" y="28">&quot;</text><text x="215" y="28">n</text><text x="285" y="28">&quot;</text>
    <text x="332" y="96">:</text><text x="280" y="143">-</text>
    <text x="240" y="97">0</text><text x="240" y="217">1-9</text>
    <text x="186" y="142">0</text><text x="186" y="164">1-9</text>
    <text x="96" y="118">}</text><text x="96" y="191">}</text>
    <text x="150" y="247">0-9</text>
    <text x="50" y="184">accept</text>
    <text x="180" y="280">Mask at state 5 (text so far: {&quot;n&quot;:)</text>
    <text x="24" y="299" text-anchor="start">allowed:</text>
    <text x="96" y="299">-</text><text x="126" y="299">0</text><text x="156" y="299">7</text><text x="188" y="299">12</text><text x="222" y="299">-3</text><text x="256" y="299">0}</text><text x="290" y="299">5}</text>
    <g opacity="0.6"><text x="24" y="316" text-anchor="start">blocked:</text>
    <text x="96" y="316">{</text><text x="120" y="316">}</text><text x="144" y="316">&quot;</text><text x="168" y="316">:</text><text x="192" y="316">n</text><text x="218" y="316">00</text><text x="250" y="316">yes</text><text x="306" y="316">and 6 more</text></g>
  </g>
</svg>
<figcaption>The character-level machine for <code>{"n":INT}</code> and the token mask at state 5. The token <code>0}</code> is allowed because both of its characters have transitions; <code>00</code> is blocked because the second one does not.</figcaption>
</figure>

### JSON schema: where a stack is needed

Much of a JSON schema is regular: string literals and escapes, numbers, booleans, enums, and an object with a fixed list of keys whose values are themselves regular. Nesting to a **fixed** depth is still regular, since the machine can be unrolled once per level.

Arbitrary nesting is not. An array of arrays to any depth, or a recursive schema such as a tree node whose children are tree nodes, requires every opening bracket to be matched by a closing one, and a finite set of states cannot count without bound. That is the $a^n b^n$ argument from [what finite automata cannot do](../systems-and-theory/automata-theory#what-finite-automata-cannot-do). The fix is the next level of the hierarchy: a **context-free grammar**, recognized by a [pushdown automaton](../systems-and-theory/automata-theory#pushdown-automata), which is a finite machine plus a stack. Each opening bracket pushes, each closing bracket pops, and the output may end only when the stack is empty.

**Grammar-guided decoding** runs such a recognizer next to the model. Engines accept grammars in a BNF dialect. A well-known one is **GBNF**, the format used by llama.cpp:

```text
root   ::= value
value  ::= object | array | string | number | "true" | "false" | "null"
array  ::= "[" ( value ( "," value )* )? "]"
object ::= "{" ( pair ( "," pair )* )? "}"
pair   ::= string ":" value
```

The `value` rule refers to itself through `array` and `object`, which is exactly the recursion a regular expression cannot express. A schema is turned into a grammar mechanically: each object type becomes a rule listing its keys as literals followed by the rule for each value type, each enum becomes an alternation of literals, optional keys become optional groups, and references to named definitions become references to rules. Converters typically emit keys in a fixed order, usually the order the schema lists them, because accepting any order would need a rule for every permutation.

Not everything in JSON Schema is context-free in a practical sense. "All items unique" would require remembering every item seen so far. Implementations therefore support a subset. The llama.cpp documentation lists features its converter does not enforce and warns that unsupported ones are skipped silently, so check what your engine actually guarantees.

### The token-boundary problem

Tokens were chosen by a [tokenizer](./tokenization-and-pretraining) that knows nothing about your grammar, so they do not line up with grammar symbols. A single token can be `":` or `"},`, closing a string, ending an object and starting the next element at once. In the toy vocabulary, `{"n":` crosses five states in one step. This is why the machine must be advanced character by character **inside** each candidate token, and why a constraint cannot be written as a list of "allowed tokens per field".

The same string also has many tokenizations. The toy vocabulary can spell `{"n":12}` seven ways, a count the code checks. The mask has to admit all of them. Admitting only one would force the model through token sequences it rarely saw in training, even though the text is the same.

For a grammar with a stack there are unboundedly many configurations, so the full mask cannot be tabulated per state. Engines precompute what depends only on the finite part and resolve the remainder at run time against the current stack.

### Costs and pitfalls

- **Mask overhead and caching.** Compiling a schema into an automaton and index takes real time, so servers cache compiled constraints by schema, and the first request with a new schema is the slow one. Per-step mask work must stay small next to a forward pass, or it becomes the bottleneck.
- **Batching.** With [continuous batching](#continuous-batching), every sequence in a batch carries its own automaton state and its own mask, and the mask computation sits between GPU steps. A slow mask for one request delays the step for every request in the batch.
- **Distribution distortion.** Masking does not sample from "the model's distribution restricted to valid outputs". It renormalizes **locally**, one token at a time, and cannot see that a legal token leads somewhere the model finds very unlikely. Suppose the first token is A with probability 0.9 or B with 0.1, and that after A only 1% of the model's probability mass is valid while after B all of it is. Among valid outputs, A's true share is $0.009 / 0.109 \approx 8\%$. Masking picks A 90% of the time and then forces the model down the path it considered improbable. Park et al. (2024) analyze this gap and name the fix grammar-aligned decoding.
- **Fighting the model.** Quality drops when the schema leaves no room for what the model was about to say. Tam et al. (2024) measured a significant decline in reasoning performance under format restrictions, larger for stricter formats. The standard remedy is to let the model reason first in free text and only then emit the structure, either as two calls or as one output with a free-text part before the constrained part.
- **Field order matters.** Generation is left to right, so a field can only depend on fields before it. Put `reasoning` before `answer`. In the other order the answer is committed before any reasoning exists, and the reasoning becomes a justification written afterwards.
- **Truncation.** The guarantee is "always a valid prefix", not "always complete". If the token limit is reached mid-object, the output is invalid. Check the stop reason before parsing.
- **Syntax, not truth.** The constraint guarantees that the output parses and matches the schema. It says nothing about whether `{"n":7}` should have been `{"n":12}`. A schema with no way to say "unknown" makes this worse, because the model must still fill every required field. Give it a nullable field or an explicit "unknown" value, and validate the content as you would any other input.

The main use of all this is tool calling: [Tool use and agent loops](../agents/tool-use-and-agent-loops) shows the loop that consumes these structured calls.

## The KV cache

### The waste in the naive loop

Run the loop as written and count the work. To generate token 101, you run the model on 100 tokens. To generate token 102, you run it on 101 tokens, 100 of which you just processed. Every step redoes almost all of the previous step.

Is the repeated work really identical? Yes, and the reason is the **causal mask**. The vector at position $i$, in every layer, depends only on positions $1$ to $i$. Appending a new token at the end cannot change anything computed for earlier positions. So everything about the old positions could be computed once and kept.

### What exactly to keep

Look at what the new token needs from the old ones. In each attention layer the new position forms a **query** and compares it against the **keys** of all positions, then mixes their **values**:

$$
\text{out}_{\text{new}} = \text{softmax}\!\left(\frac{q_{\text{new}}\, K^\top}{\sqrt{d_k}}\right) V
$$

The old positions' queries are not needed, because the old positions' outputs are already final. Only their keys and values are read. So the cache stores, for every layer, the key and value vectors of every position processed so far. That is the **KV cache**.

With the cache, each generation step does this:

1. Feed **only the new token** through the model.
2. In each layer, compute its query, key and value. Append the key and value to that layer's cache.
3. Attend from the one new query to all cached keys and values.

<figure>
<svg viewBox="0 0 420 170" width="420" role="img" aria-label="KV cache: keys and values for four earlier tokens are stored. The new fifth token computes one query, attends to the stored keys and values plus its own, and appends its own key and value to the cache.">
  <defs><marker id="kv-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="20" y="40" width="60" height="28" rx="4"/><rect x="90" y="40" width="60" height="28" rx="4"/>
    <rect x="160" y="40" width="60" height="28" rx="4"/><rect x="230" y="40" width="60" height="28" rx="4"/>
    <rect x="320" y="40" width="80" height="28" rx="4" stroke-dasharray="5 4"/>
    <rect x="320" y="120" width="80" height="28" rx="4"/>
    <path d="M360 120 V70" marker-end="url(#kv-arr)"/>
    <path d="M320 134 H50 V70" marker-end="url(#kv-arr)"/>
    <path d="M120 134 V70" marker-end="url(#kv-arr)"/>
    <path d="M190 134 V70" marker-end="url(#kv-arr)"/>
    <path d="M260 134 V70" marker-end="url(#kv-arr)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="50" y="59">k₁ v₁</text><text x="120" y="59">k₂ v₂</text><text x="190" y="59">k₃ v₃</text><text x="260" y="59">k₄ v₄</text>
    <text x="360" y="59">k₅ v₅</text>
    <text x="360" y="139">query q₅</text>
    <text x="155" y="24" font-size="12">cached: computed once, reused every step</text>
    <text x="360" y="24" font-size="12">appended now</text>
    <text x="185" y="162" font-size="12">one new query reads all stored keys and values</text>
  </g>
</svg>
<figcaption>One layer of the KV cache while generating the fifth token. Only the new token's vectors are computed.</figcaption>
</figure>

### A worked example

One attention layer, generating step by step. The cached version must give exactly the same output for each new token as recomputing everything.

```python
def causal_attention_full(X, Wq, Wk, Wv):
    """Recompute attention for every position. Returns one output row per position."""
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    scores = Q @ K.T / np.sqrt(K.shape[-1])
    n = len(X)
    scores = np.where(np.tril(np.ones((n, n), dtype=bool)), scores, -np.inf)
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    return weights @ V


class CachedAttention:
    def __init__(self, Wq, Wk, Wv):
        self.Wq, self.Wk, self.Wv = Wq, Wk, Wv
        self.keys, self.values = [], []              # the KV cache
        self.score_count = 0                         # how many query-key dot products we computed

    def step(self, x_new):
        """Process ONE new token vector and return its attention output."""
        q = x_new @ self.Wq
        self.keys.append(x_new @ self.Wk)
        self.values.append(x_new @ self.Wv)
        K, V = np.stack(self.keys), np.stack(self.values)
        scores = K @ q / np.sqrt(len(q))
        self.score_count += len(scores)
        weights = softmax(scores)
        return weights @ V


def test_kv_cache_matches_full_recompute():
    rng = np.random.default_rng(0)
    n, d = 6, 8
    X = rng.normal(size=(n, d))
    Wq, Wk, Wv = (rng.normal(size=(d, d)) for _ in range(3))

    cached = CachedAttention(Wq, Wk, Wv)
    naive_score_count = 0
    for t in range(1, n + 1):
        full = causal_attention_full(X[:t], Wq, Wk, Wv)      # naive: redo all t positions
        naive_score_count += t * t
        new_row = cached.step(X[t - 1])                      # cached: only the new position
        assert np.allclose(new_row, full[-1])

    assert naive_score_count == 91                           # 1 + 4 + 9 + 16 + 25 + 36
    assert cached.score_count == 21                          # 1 + 2 + 3 + 4 + 5 + 6
```

### What it costs

The cache trades memory for time.

| | Without cache | With cache |
|---|---|---|
| Tokens fed per step at length $t$ | $t$ | 1 |
| Attention work per step, per layer | $O(t^2 d)$ | $O(t\,d)$ |
| MLP work per step, per layer | $O(t\,d^2)$ | $O(d^2)$ |
| Extra memory | None | Keys and values for every layer and position |

The cache holds $2 \times L \times n \times d$ numbers for one sequence of length $n$ (two tensors, $L$ layers, width $d$ in total across heads). That is large:

```python
def kv_cache_bytes(n_layers, seq_len, d_model, bytes_per_value=2):
    return 2 * n_layers * seq_len * d_model * bytes_per_value


def test_kv_cache_memory():
    # 32 layers, width 4096, 4096 tokens of context, 16-bit floats: about 2 GiB for ONE sequence.
    assert kv_cache_bytes(32, 4096, 4096) == 2 ** 31
```

On a busy server, KV cache memory, not model weights, often limits how many requests fit on a GPU at once. Some architectures shrink it by sharing keys and values across groups of heads.

### Prefill and decode

The cache splits inference into two phases with different characters:

- **Prefill.** The whole prompt is processed in one parallel forward pass to fill the cache. The cost grows with prompt length, but it is one pass. This determines the **time to first token**.
- **Decode.** Tokens are produced one at a time, each a cheap pass over a single position. This determines the **tokens per second** you see while text streams.

The same idea extends across requests. If many requests share a long identical prefix, such as a system prompt and tool definitions, the cache for that prefix can be computed once and reused. This is called **prompt caching**. It only works if the prefix is byte-for-byte identical, which is one reason to keep the stable part of a prompt at the front and unchanged.

Going deeper: [Prefill, decode and the KV cache](../inference-serving/prefill-and-decode).

## Batching

### Why batch

A GPU is built to do the same operation on many numbers at once. Running one sequence at a time leaves most of it idle. During decoding in particular, each step must read every weight of the model from memory to process a single token. Processing 32 sequences in the same step reads the weights once and does 32 tokens of useful work. **Batching** stacks several sequences into one tensor so they share each forward pass. Throughput in tokens per second across all users rises greatly, while each individual request gets a little slower.

### Padding and masks

Sequences in a batch must have the same length to form a rectangular tensor. Shorter ones are filled with a **padding token**, and an attention mask stops real tokens from attending to padding. Padding is wasted computation, so batches of similar-length sequences are more efficient.

### Continuous batching

Static batching has a problem specific to generation: requests finish at different times. If one request needs 20 tokens and another needs 2,000, a static batch holds the finished slot empty until the longest request completes, and new arrivals wait for the whole batch.

**Continuous batching** schedules at the level of a single decoding step. After every step, finished sequences leave the batch and waiting requests join. The batch is always full of live work. The idea was described as iteration-level scheduling in the Orca system (Yu et al., 2022) and is now standard in LLM serving engines.

### Managing cache memory

Continuous batching makes memory management hard. Every sequence has a KV cache that grows by one position per step to an unknown final length. Reserving the maximum length for each wastes most of the memory. Growing contiguous buffers causes fragmentation. **PagedAttention**, introduced with the vLLM engine (Kwon et al., 2023), borrows the solution from [operating systems](../systems-and-theory/operating-systems): split the cache into fixed-size blocks and keep a per-sequence table mapping logical positions to physical blocks, exactly like virtual memory paging. Blocks are allocated only as needed, and sequences that share a prefix can share blocks.

### The trade-off

Larger batches raise throughput and lower cost per token, but each step takes longer and requests may wait to be scheduled. Serving systems are tuned against two metrics that pull in opposite directions: **latency** (time to first token and time per token for one user) and **throughput** (total tokens per second for the machine).

Going deeper: [Continuous batching and scheduling](../inference-serving/batching-and-scheduling), [Paged attention and vLLM](../inference-serving/paged-attention-and-vllm) and [Latency and throughput models](../inference-serving/latency-and-throughput).

## Quantization

### The idea

Weights are normally stored as 16-bit or 32-bit floating-point numbers. **Quantization** stores them with fewer bits, commonly 8 or 4. The model takes less memory, more of it fits on a given device, and because decoding speed is limited by how fast weights can be read from memory, a smaller model is often a faster one too. The price is a small error in every weight.

### Mechanism

The simplest scheme is uniform quantization. Choose a step size $s$ (the scale). Map each real weight $w$ to the nearest integer multiple of $s$ and store the integer:

$$
q = \text{clip}\!\left(\text{round}\!\left(\frac{w}{s}\right),\; q_{\min},\; q_{\max}\right), \qquad \hat{w} = s \cdot q
$$

With $b$ bits there are $2^b$ integer levels. For a symmetric signed scheme, $s$ is chosen so the largest weight magnitude lands on the largest level. Rounding moves each weight by at most half a step, so the error per weight is at most $s/2$. Fewer bits mean fewer levels, a larger step and a larger error.

```python
def quantize_symmetric(w, bits):
    q_max = 2 ** (bits - 1) - 1                  # 127 for 8 bits, 7 for 4 bits
    scale = np.abs(w).max() / q_max
    q = np.clip(np.round(w / scale), -q_max, q_max).astype(np.int8)
    return q, scale


def test_quantization_error():
    rng = np.random.default_rng(0)
    w = rng.normal(0, 0.02, size=10_000).astype(np.float32)

    q8, s8 = quantize_symmetric(w, bits=8)
    err8 = np.abs(w - q8 * s8)
    assert err8.max() <= s8 / 2 + 1e-9           # never off by more than half a step

    q4, s4 = quantize_symmetric(w, bits=4)
    err4 = np.abs(w - q4 * s4)
    assert err4.max() <= s4 / 2 + 1e-9
    assert len(np.unique(q4)) <= 15              # only 15 distinct values survive at 4 bits
    assert err4.mean() > 10 * err8.mean()        # far coarser than 8 bits


def test_model_memory():
    params = 7e9
    gib = lambda bits: params * bits / 8 / 2 ** 30
    assert round(gib(16), 1) == 13.0             # 16-bit floats
    assert round(gib(8), 1) == 6.5
    assert round(gib(4), 1) == 3.3
```

### Design choices

- **Post-training quantization** converts a trained model with no further training. It is cheap and is what most people use. **Quantization-aware training** simulates the rounding during training so the model learns to tolerate it. It gives better quality at low bit widths but costs a training run.
- **One scale per what?** A single scale for a whole matrix is hurt by one outlier weight, which forces a large step for everything. Using a separate scale per row, per channel or per small block of weights fixes this at the cost of storing more scales.
- **Not all rounding is equal.** Rounding each weight to the nearest level minimizes the error in the weights, but what matters is the error in the layer's **output**. Methods such as GPTQ (Frantar et al., 2022) and AWQ (Lin et al., 2023) use a small calibration dataset to decide how to round or scale weights so that the layer outputs change as little as possible.
- **Non-uniform levels.** Weights are roughly bell-shaped, with many near zero. Placing levels more densely near zero wastes fewer of them. The NF4 type used by [QLoRA](./fine-tuning) does this.

### Trade-offs

Quality falls slowly at first and then quickly. In published results, 8-bit weights are typically close to lossless, 4-bit weights with a good method usually cost a small amount of quality, and going lower gets expensive fast. The exact numbers depend on the model, the method and the task, so measure on your own [evaluation set](./evaluation-and-rag). Small models tolerate quantization worse than large ones, because they have less redundancy.

Going deeper: [Quantization methods](../inference-serving/quantization).

## Speculative decoding

### The intuition

Decoding is slow because the big model must run once per token. But a forward pass does not have to process one token. It can process many positions in parallel and return a next-token distribution at **every** one of them. That is how training works. Decoding does not exploit it only because we do not know the future tokens to feed in.

So guess them. Many tokens are easy to predict: the rest of a word, a closing bracket, the "of" in "the United States of America". A much smaller, faster **draft model** can guess the next few tokens well. Then the big **target model** checks all the guesses in a single parallel pass. Every guess it agrees with is a token produced without a dedicated big-model step. At the first disagreement, the big model's own choice is used and the remaining guesses are thrown away.

<figure>
<svg viewBox="0 0 420 180" width="420" role="img" aria-label="Speculative decoding: the draft model proposes four tokens, the, cat, ran, off. The target model verifies them in one pass, accepting the and cat, rejecting ran and replacing it with sat. The fourth token is discarded.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="110" y="24" width="66" height="28" rx="4"/><rect x="186" y="24" width="66" height="28" rx="4"/>
    <rect x="262" y="24" width="66" height="28" rx="4"/><rect x="338" y="24" width="66" height="28" rx="4"/>
    <rect x="110" y="96" width="66" height="28" rx="4"/><rect x="186" y="96" width="66" height="28" rx="4"/>
    <rect x="262" y="96" width="66" height="28" rx="4" stroke-width="3"/>
    <rect x="338" y="96" width="66" height="28" rx="4" stroke-dasharray="4 4"/>
    <path d="M143 54 V94 M219 54 V94 M295 54 V94 M371 54 V94" stroke-dasharray="2 3"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="55" y="36">Draft model</text><text x="55" y="52" font-size="12">4 cheap steps</text>
    <text x="55" y="108">Target model</text><text x="55" y="124" font-size="12">1 parallel pass</text>
    <text x="143" y="43">the</text><text x="219" y="43">cat</text><text x="295" y="43">ran</text><text x="371" y="43">off</text>
    <text x="143" y="115">the</text><text x="219" y="115">cat</text><text x="295" y="115">sat</text><text x="371" y="115">(dropped)</text>
    <text x="143" y="144" font-size="12">accepted</text><text x="219" y="144" font-size="12">accepted</text>
    <text x="295" y="144" font-size="12">rejected,</text><text x="295" y="159" font-size="12">corrected</text>
    <text x="371" y="144" font-size="12">discarded</text>
  </g>
</svg>
<figcaption>One round of speculative decoding. A single pass of the large model yields three tokens instead of one.</figcaption>
</figure>

### Why the output distribution is unchanged

With greedy decoding the check is simple: accept a drafted token if it equals the target model's top choice. The output is identical to running the target model alone.

With sampling there is no single correct token, so the check is probabilistic. Leviathan et al. (2022) and Chen et al. (2023) independently gave the rule. Let $q(x)$ be the draft model's probability for the drafted token $x$ and $p(x)$ the target model's probability for it.

1. Accept $x$ with probability $\min\!\big(1,\; p(x)/q(x)\big)$.
2. If it is rejected, sample a replacement from the **residual** distribution

$$
p'(x) = \frac{\max\big(0,\; p(x) - q(x)\big)}{\sum_{y} \max\big(0,\; p(y) - q(y)\big)}
$$

and discard all later drafted tokens.

The claim is that the token that comes out is distributed exactly according to $p$, as if the draft model had never been involved. The argument is short. A token $x$ can be output in two ways. It can be drafted and accepted, which happens with probability $q(x)\min(1, p(x)/q(x)) = \min(p(x), q(x))$. Or something can be rejected and $x$ drawn from the residual. The total rejection probability is $1 - \sum_y \min(p(y), q(y))$, which equals the denominator of $p'$, so this second route contributes exactly $\max(0, p(x) - q(x))$. Adding the two:

$$
\min\big(p(x), q(x)\big) + \max\big(0,\, p(x) - q(x)\big) = p(x)
$$

Where the draft model overestimates a token, the acceptance test thins it out. Where it underestimates, the residual tops it up. Speculative decoding is therefore **lossless**: it changes speed, not the distribution of outputs. This sets it apart from quantization.

```python
def speculative_sample(p, q, n_samples, rng):
    """Draw tokens via draft-then-verify. p: target distribution, q: draft distribution."""
    drafted = rng.choice(len(q), size=n_samples, p=q)
    accept = rng.random(n_samples) < np.minimum(1.0, p[drafted] / q[drafted])
    residual = np.maximum(p - q, 0.0)
    residual /= residual.sum()
    corrected = rng.choice(len(p), size=n_samples, p=residual)
    return np.where(accept, drafted, corrected), accept.mean()


def test_speculative_sampling_preserves_the_target_distribution():
    rng = np.random.default_rng(0)
    p = np.array([0.50, 0.30, 0.15, 0.05])       # target model
    q = np.array([0.30, 0.40, 0.10, 0.20])       # draft model, noticeably different

    tokens, acceptance_rate = speculative_sample(p, q, 400_000, rng)
    empirical = np.bincount(tokens, minlength=4) / len(tokens)

    assert np.allclose(empirical, p, atol=0.005)                    # outputs follow p, not q
    assert np.isclose(acceptance_rate, np.minimum(p, q).sum(), atol=0.005)   # 0.30+0.30+0.10+0.05
```

### How much faster

Let $\alpha$ be the average acceptance rate and $\gamma$ the number of tokens drafted per round. Treating acceptances as independent, Leviathan et al. show that the expected number of tokens produced per target-model pass is

$$
\frac{1 - \alpha^{\gamma + 1}}{1 - \alpha}
$$

A round always yields at least one token, because a rejection is replaced by a corrected token. If one draft step costs a fraction $c$ of a target step, a round costs $\gamma c + 1$ target-steps, so the expected speedup is the ratio of the two.

```python
def expected_tokens_per_round(alpha, gamma):
    return (1 - alpha ** (gamma + 1)) / (1 - alpha)


def expected_speedup(alpha, gamma, c):
    return expected_tokens_per_round(alpha, gamma) / (gamma * c + 1)


def test_speculative_speedup():
    # The closed form is the sum 1 + a + a^2 + ... + a^gamma.
    assert np.isclose(expected_tokens_per_round(0.8, 4), sum(0.8 ** i for i in range(5)))
    assert np.isclose(expected_tokens_per_round(0.8, 4), 3.3616)
    assert np.isclose(expected_speedup(0.8, 4, c=0.05), 2.80, atol=0.01)
    # A poor draft model (low acceptance) with a non-trivial cost is a net loss.
    assert expected_speedup(0.2, 4, c=0.2) < 1.0
```

The two levers are clear from the formula: the draft must **agree** with the target often (high $\alpha$) and must be **cheap** (low $c$). These pull against each other, since a better draft model is a bigger one.

### Where drafts come from

**A separate small model.** The original setup: a model from the same family, perhaps a tenth or a hundredth of the size, with the same tokenizer. It is simple, but you need such a model to exist, it takes extra memory, and a generic small model is not trained to agree with this particular target.

**Draft heads attached to the target model.** Instead of an independent model, train a small module that reuses the target model's own internal computation. The target's hidden states already contain most of what is needed to guess the next few tokens, so a light head on top of them can draft well at very low cost.

- **Medusa** (Cai et al., 2024) adds several extra output heads on the last hidden state. Head $k$ predicts the token $k$ positions further ahead. Their top candidates are combined into a tree of possible continuations that the base model verifies in one pass using a tree-structured attention mask.
- **EAGLE** (Li et al., 2024) drafts autoregressively at the **feature** level. A small trained head predicts the target model's next hidden state just before the output layer (the paper calls this a feature) from the previous features, and the target's own frozen output layer turns features into tokens. The paper's key observation is that feature sequences are easier to predict than token sequences, provided the head is also told which token was actually sampled at the previous step, since sampling is random and the feature alone cannot know its outcome.
- **EAGLE-2** (Li et al., 2024) makes the draft tree dynamic. It uses the draft head's confidence, which the authors find is a good estimate of the acceptance rate, to decide which branches are worth expanding.
- **EAGLE-3** (Li et al., 2025) drops feature prediction in favor of predicting tokens directly, feeds the head a fusion of low, middle and high layer features instead of only the top layer, and trains with a procedure the authors call training-time test, which exposes the head during training to its own multi-step drafts so that training matches how it is used.

**No model at all.** For tasks where the output copies long spans from the prompt, such as editing code or summarizing with quotes, drafts can be taken by looking up where the last few generated tokens occur in the prompt and proposing what followed there.

### Trade-offs

| Benefit | Cost |
|---|---|
| Lossless: the output distribution is exactly the target's | Speedup depends on the text. Easy, predictable text accepts more |
| Often a severalfold latency gain for one request | A separate draft model needs memory. A draft head needs training for each target model |
| Composes with the KV cache and quantization | Under heavy batching the GPU is already busy, so verifying rejected tokens is wasted throughput. Gains shrink as load grows |

Going deeper: [Speculative decoding in practice](../inference-serving/speculative-decoding).

## Long contexts and lost in the middle

Everything so far concerns how output is produced. One fact about how the **input** is used belongs next to it, because it decides what you should put in a prompt and where.

A model that accepts a long context does not use every part of it equally. Liu et al. (2023) tested this directly. They gave models a question together with a set of documents, exactly one of which held the answer, and moved that document through the list. Accuracy was highest when the answer was in the first or last document and fell when it sat in the middle, giving a **U-shaped curve** over position. A synthetic key-value lookup task showed the same pattern, and so did models built for long contexts. For one model, the worst middle positions scored below what it achieved with no documents at all. The paper is titled "Lost in the Middle", and the name stuck.

**Why it happens is not settled.** The explanations in circulation are hypotheses:

- **Training-data position statistics.** In ordinary text the most useful information for predicting the next token is usually nearby, which rewards attending to the end, while instructions and titles sit at the top, which rewards attending to the start.
- **Recency from the causal structure.** The last tokens are closest to where the answer is generated, and a left-to-right model may weight them more for that reason alone.
- **Positional-encoding behavior.** Schemes such as [RoPE](./modern-architectures#extending-the-context-window) treat long distances differently from short ones, and distances near the limit of what training covered may be handled poorly.

The paper's own evidence narrows things slightly: a base model showed the curve before any instruction tuning, so tuning is not the sole cause. Beyond that, treat every causal story as unproven.

Position is not the only problem. A 2025 report from Chroma (Hong, Troynikov and Huber) ran 18 models on deliberately simple tasks and found results becoming less reliable as input length grew, with distracting passages making it worse. They call the effect **context rot**. The term is informal, and the size of the effect differs by model and task, but the direction is consistent: a longer prompt is not a free upgrade. An enlarged window tells you what a model accepts, not what it uses well.

Practical consequences for [RAG](./evaluation-and-rag) and agents:

- **Put the best material at the edges.** Given documents ranked best-first by a [reranker](./retrieval-and-vector-search#rerankers), place the strongest at the start and end and let the weakest fall in the middle.
- **Fewer, better chunks.** In the paper's open-domain experiments, answer accuracy stopped improving well before retriever recall did. Extra documents past that point add cost and distraction, not accuracy.
- **Restate the question after the documents.** Putting the query both before and after the context nearly solved the key-value task in the paper. It barely moved multi-document question answering, so expect a cheap, modest gain.
- **Compress.** Summarize or extract before prompting, and prune as you go. [Planning, memory and multi-agent setups](../agents/planning-memory-multi-agent#managing-the-context-during-a-task) covers this for long-running agents.
- **Measure your own model.** Move a known fact through your real prompt and plot accuracy by position. The curve varies across models and versions.

```python
def order_for_edges(ranked):
    """Place a best-first list so the strongest items sit at the two ends."""
    return ranked[0::2] + ranked[1::2][::-1]


def test_order_for_edges():
    assert order_for_edges([1, 2, 3, 4, 5]) == [1, 3, 5, 4, 2]
    assert order_for_edges([1, 2, 3, 4]) == [1, 3, 4, 2]
```

## Putting the pieces together

| Technique | What it saves | What it costs | Changes outputs? |
|---|---|---|---|
| KV cache | Recomputing past positions | Memory per sequence | No |
| Prompt caching | Prefill for a shared prefix | Requires identical prefixes | No |
| Continuous batching | Idle GPU capacity | Scheduling complexity, some per-request latency | No |
| Quantization | Memory, and memory-bound time | Small accuracy loss | Yes, slightly |
| Speculative decoding | Sequential target-model steps | A draft model or head, wasted work on rejections | No |

They stack. A production server typically runs a quantized or full-precision model with a paged KV cache and continuous batching, and may add speculative decoding when latency matters more than peak throughput. [Serving frameworks](../inference-serving/serving-frameworks) compares the engines that package these techniques.

## Common misconceptions

- **"Temperature 0 makes the model deterministic and correct."** It makes decoding greedy. Results can still vary slightly across hardware and batch composition because of floating-point effects, and greedy output is not more truthful, only more repeatable.
- **"Higher temperature makes the model more creative."** It makes sampling more random. Past a point that is noise, not creativity.
- **"Top-p keeps tokens with probability above p."** It keeps the smallest set of tokens whose probabilities add up to at least $p$.
- **"Constrained decoding makes structured output correct."** It makes the output parse and match the schema. The values inside can still be wrong, a response cut off by the token limit is still invalid, and a schema that leaves the model no room to reason can lower the quality of the answer.
- **"A model with a long context window uses all of it equally well."** Information at the start and end of a long prompt is used more reliably than information in the middle, and reliability tends to fall as the prompt grows. Window size is a limit on what fits, not a promise about what is used.
- **"The KV cache is an approximation."** It is exact. The causal mask guarantees that cached keys and values are what a full recomputation would produce.
- **"The KV cache stores the model's outputs."** It stores per-layer keys and values, the intermediate quantities later tokens need to read.
- **"Long prompts are only slow because of prefill."** A long context also makes every decode step slower, since each new token attends to the whole cache, and it occupies memory for the whole request.
- **"Quantization changes the architecture."** The architecture is identical. Only the numeric precision of the stored weights changes.
- **"Speculative decoding trades quality for speed."** With the correct acceptance rule it samples from exactly the target distribution. Its cost is extra computation, not quality.
- **"The draft model has to be accurate on its own."** It has to agree with the target model. A draft that is wrong in the same way as the target is ideal.

## Explain it simply

A language model writes like someone playing a word game: look at everything written so far, think, write one more word, repeat. Two questions follow. Which word should it pick, and how can the game be played faster?

Picking: the model does not have one answer in mind, it has odds for every word. Always taking the favorite gives stiff, repetitive writing. Rolling dice weighted by the odds gives livelier writing. Temperature is how wild the dice are, and top-p means "never pick from the long list of absurd options at the bottom."

Speed: imagine a careful author who, before writing each new word, rereads the whole page from the top. The KV cache is the author keeping notes on what they already read, so only the newest word needs fresh thought. Batching is the author answering many letters at once, one word on each in turn, instead of finishing one letter before starting the next. Quantization is writing the author's reference books in shorthand so they fit on a smaller shelf and can be flipped through faster, at the cost of a little precision.

Speculative decoding is the author hiring a fast junior assistant. The assistant scribbles the next few words. The author glances over them all at once, which is much quicker than composing them, keeps the ones they would have written anyway and fixes the first one they disagree with. Because the author has the final say on every word, the finished text is exactly what the author alone would have produced, only sooner.

## Practice questions

1. Describe the autoregressive generation loop and its stopping conditions.
2. What does temperature do to the next-token distribution? What happens as it approaches zero?
3. Explain top-k and top-p sampling. Why is top-p more adaptive?
4. Why is beam search rarely used for open-ended generation?
5. What does the KV cache store, and why is reusing it exact and not an approximation?
6. How does the KV cache change the work per decoding step, and what does it cost?
7. What problem does continuous batching solve that static batching has?
8. Write the uniform quantization formula. What bounds the error per weight?
9. State the acceptance rule of speculative sampling and explain why the output distribution equals the target model's.
10. What two properties must a draft model have for speculative decoding to give a speedup, and how do EAGLE-style heads try to achieve both?
11. In constrained decoding over a regular format, when is a token allowed in a given state, and why can the mask be precomputed? Why does the same trick not fully work for a recursive JSON schema?
12. Token masking guarantees valid syntax. Name three things it does not guarantee or can make worse, and one design habit that helps.
13. What is the "lost in the middle" finding, and how should it change the way you assemble a prompt from retrieved documents?

::: details Answers
1. Run the model on the current tokens, convert the last position's logits to a distribution, choose a token, append it, repeat. It stops on an end-of-sequence token, a maximum token count or a caller-specified stop string.
2. It divides the logits before the softmax. Below 1 it sharpens the distribution, above 1 it flattens it. As it approaches zero the distribution concentrates on the most likely token, which is greedy decoding.
3. Top-k keeps the $k$ most probable tokens and renormalizes. Top-p keeps the smallest set of most probable tokens whose total probability reaches $p$. Top-p adapts because the size of that set shrinks when the model is confident and grows when it is uncertain, while $k$ is fixed.
4. The highest-probability sequences tend to be generic and repetitive and do not resemble human text. It also multiplies compute by the beam width. It suits tasks where the output is tightly determined, such as translation.
5. For every layer, the key and value vectors of every position processed so far. Because of the causal mask, the computation at a position depends only on earlier positions, so appending tokens never changes the keys and values already computed.
6. Only the new token is fed through the model. Attention per layer drops from $O(t^2 d)$ to $O(t\,d)$ and the MLP from $O(t\,d^2)$ to $O(d^2)$. The cost is memory: $2 \times L \times n \times d$ values per sequence.
7. Requests in a batch finish at different times. Static batching leaves finished slots idle until the longest request ends and makes new requests wait. Continuous batching swaps finished sequences out and waiting ones in after every decoding step.
8. $q = \text{clip}(\text{round}(w/s), q_{\min}, q_{\max})$ and $\hat{w} = s\,q$. For weights within range, rounding moves each weight by at most half a step, $s/2$. Fewer bits force a larger $s$.
9. Accept the drafted token $x$ with probability $\min(1, p(x)/q(x))$. On rejection, sample from the normalized $\max(0, p - q)$. A token is output with probability $\min(p, q)$ through acceptance plus $\max(0, p - q)$ through the residual, which sums to $p$.
10. It must agree with the target often (high acceptance rate) and be much cheaper to run. EAGLE-style heads reuse the target model's own hidden states, so they are tiny and fast, and they are trained specifically to predict what this target model will produce, which raises agreement.
11. A token is allowed if feeding its characters one at a time to the automaton, starting from the current state, never hits a missing transition. The state it ends in is the next state. The result depends only on the state, and a DFA has finitely many states, so an index from state to allowed tokens can be built once and each step becomes a lookup. A recursive schema needs matched brackets to any depth, which is context-free and needs a stack. The set of possible stack contents is unbounded, so the mask cannot be tabulated for every configuration; part of it must be computed at run time.
12. It does not guarantee that the values are true or sensible. It does not guarantee completeness: hitting the token limit leaves a valid prefix that does not parse. It can distort the distribution, because renormalizing locally can push the model down a path it considered unlikely, and strict formats can reduce reasoning quality. Helpful habits: let the model reason in free text before the structured part, order fields so reasoning comes before the answer, give the schema a way to say "unknown", and check the stop reason and validate the content.
13. Liu et al. (2023) found that accuracy depends on where the relevant information sits in a long context: highest at the beginning or end, lowest in the middle, a U-shaped curve. So retrieve fewer and better chunks, place the strongest ones at the start and end of the context, restate the question after the documents, compress where possible, and measure the position effect on your own model.
:::

## Suggested exercises

- Wrap `tiny_gpt_forward` from [Transformers in detail](./transformers) in a generation loop with temperature and top-p. Then add a KV cache to every layer and check that the generated tokens are identical with the same random seed.
- Extend `speculative_sample` to draft $\gamma$ tokens per round from fixed distributions and measure the average number of tokens per round. Compare with the closed form.
- Quantize the weights of the tiny GPT to 8 and 4 bits and measure how much the output logits change.
- Plot `expected_speedup` as a function of $\gamma$ for several values of $\alpha$ and $c$. For each, find the best $\gamma$.

## Further reading

- Holtzman et al., [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) (2019). Nucleus sampling and why maximization-based decoding gives poor open-ended text.
- Leviathan, Kalman and Matias, [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) (2022), and Chen et al., [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318) (2023). The acceptance rule, the correctness proof and the speedup analysis.
- Cai et al., [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774) (2024).
- Li et al., [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077) (2024), [EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](https://arxiv.org/abs/2406.16858) (2024) and [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](https://arxiv.org/abs/2503.01840) (2025).
- Willard and Louf, [Efficient Guided Generation for Large Language Models](https://arxiv.org/abs/2307.09702) (2023). Constrained decoding as state-machine transitions with a precomputed index over the vocabulary.
- llama.cpp project, [GBNF Guide](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/grammars/README.md) (MIT-licensed project). The grammar format, with notes on which JSON Schema features the converter supports.
- Park et al., [Grammar-Aligned Decoding](https://arxiv.org/abs/2405.21047) (NeurIPS 2024). Why token masking distorts the model's distribution and how to correct it.
- Tam et al., [Let Me Speak Freely? A Study on the Impact of Format Restrictions on Performance of Large Language Models](https://arxiv.org/abs/2408.02442) (2024). Reasoning performance under format restrictions.
- Liu et al., [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172) (2023, published in TACL). The position experiments and the U-shaped curve.
- Hong, Troynikov and Huber, [Context Rot: How Increasing Input Tokens Impacts LLM Performance](https://www.trychroma.com/research/context-rot) (Chroma technical report, 2025).
- Kwon et al., [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) (2023). The vLLM paper.
- Yu et al., [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu) (OSDI 2022). Iteration-level scheduling, the basis of continuous batching.
- Frantar et al., [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323) (2022), and Lin et al., [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978) (2023).
- [vLLM documentation](https://docs.vllm.ai/) (Apache 2.0 project). A widely used open serving engine that implements most techniques in this chapter.
