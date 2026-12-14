---
title: "ML compilers and runtimes"
description: "How ML compilers capture a model as a graph, optimize and lower it to kernels, and how torch.compile, ONNX Runtime, TensorRT, XLA and TVM fit together."
reviewed: "2026-12-14"
---

# ML compilers and runtimes

An **ML compiler** is a program that takes a model written as tensor operations, turns it into a graph it can analyze, rewrites that graph into a cheaper equivalent, and generates code for a particular device. An **ML runtime** is the program that then loads and executes the result. This chapter builds a small compiler in NumPy to show what each stage does, and then places the real tools on that map.

## Where this fits

[CUDA basics](./cuda-basics) ended with a picture of a deep learning program as a Python thread issuing a rapid series of kernel launches. [The roofline model](./roofline-model) showed that most of those kernels are limited by memory traffic, and that fusing operations removes traffic. [Writing kernels with Triton](./triton) showed how to write a fused kernel by hand. A compiler does the same kind of work automatically, for a whole model, and this chapter explains how.

The starting point is the eager, define-by-run style of [NumPy and PyTorch fundamentals](../deep-learning/numpy-and-pytorch), including the tiny autograd engine built there, which records a graph for a different purpose (differentiation). The compiler ideas themselves (intermediate representations, optimization passes, code generation) are the classical ones from [Compiler construction](../coursework/cs-6353-compiler-construction), applied to tensors instead of scalars. Whether any of it is worth doing for a given model is a measurement question that belongs to [Profiling ML workloads](./profiling), and what a compiler is allowed to do to the arithmetic depends on [Mixed precision and numerics](./mixed-precision). On the deployment side, the engines in [Serving frameworks](../inference-serving/serving-frameworks) sit on top of the runtimes described here.

Tool behavior in this area changes from release to release, so the chapter spends most of its length on mechanisms that do not date, and the section on specific tools states only what their documentation said on the review date above. Every idea is paired with a NumPy toy that runs; the one PyTorch snippet is illustrative and **not executed by this book's test suite**.

## The problem: a model is a sequence of library calls

Consider one line of a model:

```text
y = relu(a * x + b)
```

In an eager framework this is three separate requests to a library. Python evaluates `a * x`, the framework works out the types and device of the operands, picks a kernel, allocates an output tensor and launches the kernel. The result `t1` is a full tensor in device memory. The same happens for `t1 + b`, producing `t2`, and again for `relu(t2)`. The framework never sees the line as a whole.

Four costs follow from that, and each one is something a compiler can attack.

1. **Interpreter and dispatch overhead.** Every operation pays for Python bytecode, argument checking, and the framework's dynamic dispatch (which kernel for this dtype, device and layout?). This cost is fixed per operation and does not shrink when the tensors are small.
2. **One kernel launch per operation.** Each launch has its own fixed cost on the host and the device, described in [CUDA basics](./cuda-basics#how-this-maps-to-pytorch). A model with many small operations spends its time launching.
3. **Temporaries written to memory.** `t1` and `t2` exist only to be read once by the next operation, yet each is written to main memory in full and read back. For memory-bound operations, time is proportional to bytes moved, so this is the dominant cost for large tensors. The [fusion example in the roofline chapter](./roofline-model#fusion) counts it: 8 tensors of traffic for the three separate operations against 4 for a fused kernel.
4. **No optimization across operations.** A library kernel is tuned in isolation. Nothing notices that the same subexpression is computed twice, that a result is never used, or that a multiplication by a constant could have been done once before the model started.

A rough model makes the first two concrete. Treat a training or inference step as some number of launches, each with a fixed overhead, plus the time the device spends on real work.

```python
def step_time_us(n_launches, overhead_us, work_us):
    """Illustrative model: fixed cost per launch plus the device's real work."""
    return n_launches * overhead_us + work_us

# Made-up inputs, chosen only to show the two regimes. Measure your own.
small_model = step_time_us(n_launches=400, overhead_us=10, work_us=500)
large_model = step_time_us(n_launches=400, overhead_us=10, work_us=200_000)

assert small_model == 4_500 and 400 * 10 / small_model > 0.85     # mostly overhead
assert 400 * 10 / large_model < 0.02                              # overhead is noise
```

The same 400 launches are almost the whole step in one case and under 2% of it in the other. That split decides how much a compiler can help, and it comes back at the end of the chapter.

## Eager versus graph execution

There are two ways for a framework to run a model.

**Eager execution** is the style in which each operation runs as soon as the Python line that requests it is executed. It is also called **define-by-run**: the computation is defined by running it. This is what NumPy does and what PyTorch does by default. Its strengths are the strengths of ordinary Python. Any control flow works (loops, branches, recursion, early returns), you can print a tensor on any line, a debugger stops where the bug is, and an error points at the line that caused it.

**Graph execution** is the style in which the program first builds a description of the whole computation and only afterwards runs it. It is also called **define-then-run**. The description is a **computation graph**: nodes are operations, edges are the tensors that flow between them. Holding the entire computation before running any of it, the framework can rewrite the graph, plan its memory, generate specialized code, save it to a file, and run it somewhere that has no Python. The cost is that the model is no longer an ordinary program. Control flow has to be expressed in the graph's own vocabulary, and errors surface inside a graph executor, far from the line you wrote.

| | Eager (define-by-run) | Graph (define-then-run) |
|---|---|---|
| When work happens | As each line executes | After the whole graph exists |
| Control flow | Plain Python | Special graph operations, or frozen at capture |
| Debugging | Ordinary tools, errors at the source line | Harder: errors inside generated code |
| Optimization scope | One operation | The whole graph |
| Deployment | Needs the Python program | A file plus a runtime |

The compromise that current frameworks have converged on is to **write eagerly and capture a graph for the hot path**. You develop and debug the model as a normal Python program. Then you hand a function or module to the framework, which extracts a graph from it, compiles the graph, and substitutes the compiled version when the function is called. The hard part is the extraction: getting a faithful graph out of a program written in a language as dynamic as Python.

<figure>
<svg viewBox="0 0 360 236" width="360" role="img" aria-label="Eager execution alternates between Python lines and kernels three times, while captured-graph execution runs Python once, optimizes the graph and launches one fused kernel">
  <g font-size="12" fill="currentColor" stroke="none">
    <text x="90" y="16" text-anchor="middle" font-weight="bold">Eager</text>
    <text x="272" y="16" text-anchor="middle" font-weight="bold">Captured graph</text>
    <text x="52" y="49" text-anchor="middle">t1 = a * x</text>
    <text x="52" y="109" text-anchor="middle">t2 = t1 + b</text>
    <text x="52" y="169" text-anchor="middle">y = relu(t2)</text>
    <text x="146" y="49" text-anchor="middle">mul</text>
    <text x="146" y="109" text-anchor="middle">add</text>
    <text x="146" y="169" text-anchor="middle">relu</text>
    <text x="90" y="204" text-anchor="middle">3 launches,</text>
    <text x="90" y="220" text-anchor="middle">2 temporaries</text>
    <text x="272" y="49" text-anchor="middle">run Python once</text>
    <text x="272" y="109" text-anchor="middle">optimize the graph</text>
    <text x="272" y="169" text-anchor="middle">1 fused kernel</text>
    <text x="272" y="204" text-anchor="middle">1 launch,</text>
    <text x="272" y="220" text-anchor="middle">0 temporaries</text>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.4">
    <rect x="6" y="30" width="92" height="28" rx="3"/>
    <rect x="6" y="90" width="92" height="28" rx="3"/>
    <rect x="6" y="150" width="92" height="28" rx="3"/>
    <rect x="118" y="30" width="56" height="28" rx="3"/>
    <rect x="118" y="90" width="56" height="28" rx="3"/>
    <rect x="118" y="150" width="56" height="28" rx="3"/>
    <path d="M98 44 L118 44"/>
    <path d="M98 104 L118 104"/>
    <path d="M98 164 L118 164"/>
    <path d="M146 58 L146 74 L52 74 L52 90"/>
    <path d="M146 118 L146 134 L52 134 L52 150"/>
    <rect x="200" y="30" width="144" height="28" rx="3"/>
    <rect x="200" y="90" width="144" height="28" rx="3"/>
    <rect x="200" y="150" width="144" height="28" rx="3" stroke-width="3"/>
    <path d="M272 58 L272 90"/>
    <path d="M272 118 L272 150"/>
    <path d="M187 8 L187 228" stroke-dasharray="5 4" stroke-width="1"/>
  </g>
  <g fill="currentColor" stroke="none">
    <path d="M118 44 l-7 -4 v8 z"/>
    <path d="M118 104 l-7 -4 v8 z"/>
    <path d="M118 164 l-7 -4 v8 z"/>
    <path d="M52 90 l-4 -7 h8 z"/>
    <path d="M52 150 l-4 -7 h8 z"/>
    <path d="M272 90 l-4 -7 h8 z"/>
    <path d="M272 150 l-4 -7 h8 z"/>
  </g>
</svg>
<figcaption>Eager execution returns to Python between every pair of kernels and stores each intermediate in memory. With a captured graph, Python runs once to record the computation, and the compiler is free to turn the three operations into one kernel.</figcaption>
</figure>

## A toy graph and an interpreter for it

To make the rest concrete, here is a graph representation small enough to read in full. A graph is a list of nodes in execution order. Each node applies one operation to the results of earlier nodes and records the shape and dtype of its own result, worked out from its inputs without touching any data. That last step is called **shape inference**.

```python
import numpy as np

def _relu(v):
    return np.maximum(v, 0)

ELEMENTWISE = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide,
               "neg": np.negative, "exp": np.exp, "relu": _relu}

class Node:
    def __init__(self, id, op, inputs, attrs, shape, dtype):
        self.id, self.op, self.inputs, self.attrs = id, op, tuple(inputs), attrs
        self.shape, self.dtype = tuple(shape), np.dtype(dtype)

def infer(op, ins, attrs):
    """Shape and dtype of an operation's result, from its inputs alone (no data needed)."""
    if op == "const":
        return attrs["value"].shape, attrs["value"].dtype
    dtype = np.result_type(*[n.dtype for n in ins])
    if op in ELEMENTWISE:
        return np.broadcast_shapes(*[n.shape for n in ins]), dtype
    if op == "sum":
        return (), dtype
    if op == "matmul":
        (m, k), (k2, n) = ins[0].shape, ins[1].shape
        if k != k2:
            raise ValueError(f"matmul shapes {ins[0].shape} and {ins[1].shape} do not line up")
        return (m, n), dtype
    raise ValueError(f"unknown op {op}")

class Graph:
    def __init__(self):
        self.nodes = []        # in execution order; node i defines value %i
        self.outputs = []      # ids of the values handed back to the caller

    def emit(self, op, inputs=(), shape=None, dtype=None, **attrs):
        if shape is None:
            shape, dtype = infer(op, [self.nodes[i] for i in inputs], attrs)
        self.nodes.append(Node(len(self.nodes), op, inputs, attrs, shape, dtype))
        return len(self.nodes) - 1

def show(graph):
    """Print the graph as text, one value per line."""
    lines = []
    for n in graph.nodes:
        ty = f"{n.dtype.kind}{8 * n.dtype.itemsize}[{','.join(map(str, n.shape))}]"
        args = ", ".join(f"%{i}" for i in n.inputs)
        extra = ""
        if n.op == "input":
            args = f"arg{n.attrs['index']}"
        elif n.op == "const":
            args = str(n.attrs["value"]) if n.shape == () else "..."
        elif n.op == "fused":
            steps = "; ".join(f"{d} = {o}({', '.join(s)})" for d, o, s in n.attrs["body"])
            extra = " { " + steps + " }"
        lines.append(f"%{n.id}: {ty} = {n.op}({args}){extra}")
    lines.append("return " + ", ".join(f"%{o}" for o in graph.outputs))
    return "\n".join(lines)
```

Every value is defined exactly once and named by its position, the tensor-level version of the three-address code in [Compiler construction](../coursework/cs-6353-compiler-construction#intermediate-representation). The `fused` operation appears later, when the fusion pass creates it.

The simplest runtime is an interpreter that walks the list and calls one NumPy function per node. It models eager execution (one kernel per operation, every intermediate materialized), which makes it a useful baseline, and it keeps three counts.

```python
def run_fused(body, args):
    reg = {f"a{k}": a for k, a in enumerate(args)}       # inputs, then "registers"
    for dst, op, srcs in body:
        reg[dst] = ELEMENTWISE[op](*[reg[s] for s in srcs])
    return reg[body[-1][0]]

def kernel(node, args):
    if node.op in ELEMENTWISE:
        return ELEMENTWISE[node.op](*args)
    if node.op == "matmul":
        return args[0] @ args[1]
    if node.op == "sum":
        return np.sum(args[0])
    if node.op == "fused":
        return run_fused(node.attrs["body"], args)
    raise ValueError(node.op)

def run(graph, *arrays, stats=None):
    """Interpret the graph: one kernel call per node, in order. Input shapes are not checked."""
    env = {}
    for node in graph.nodes:
        if node.op == "input":
            env[node.id] = arrays[node.attrs["index"]]
        elif node.op == "const":
            env[node.id] = node.attrs["value"]
        else:
            args = [env[i] for i in node.inputs]
            out = np.asarray(kernel(node, args), dtype=node.dtype)
            env[node.id] = out
            if stats is not None:
                stats["launches"] += 1
                stats["traffic"] += sum(a.nbytes for a in args) + out.nbytes
                stats["temporaries"] += node.id not in graph.outputs
    return [env[o] for o in graph.outputs]

def profile(graph, *arrays):
    stats = {"launches": 0, "temporaries": 0, "traffic": 0}
    run(graph, *arrays, stats=stats)
    return stats
```

`launches` counts kernel calls, `temporaries` counts intermediate tensors written to memory only to be read by a later node, and `traffic` uses the roofline chapter's accounting: each kernel reads its operands from memory and writes its result. The next section builds graphs automatically.

## Capturing a graph

**Graph capture** is the step that turns a Python function into a graph. There are four main techniques, and they differ in how they handle the parts of Python that are not tensor operations.

### Tracing with example inputs

**Tracing** means running the function once on special stand-in objects that record every operation applied to them. Python has no idea anything unusual is happening. The function runs normally, but `a * x` calls the stand-in's `__mul__` method, which appends a `mul` node to a graph and returns a new stand-in for the result. This is operator overloading, the same trick the [tiny autograd engine](../deep-learning/numpy-and-pytorch#build-a-tiny-autograd-engine) uses to record a graph for backpropagation.

```python
class TraceError(Exception):
    pass

class Tracer:
    """Stands in for an array while the model's Python code runs, and records what is done to it."""
    def __init__(self, graph, id, example=None):
        self.graph, self.id, self.example = graph, id, example

    @property
    def shape(self):                       # a plain tuple of ints, known at trace time
        return self.graph.nodes[self.id].shape

    def _lift(self, other):                # Python numbers become constants in the graph
        if isinstance(other, Tracer):
            return other
        value = np.asarray(other, dtype=self.graph.nodes[self.id].dtype)
        return Tracer(self.graph, self.graph.emit("const", value=value), value)

    def _apply(self, op, *operands):
        operands = [self._lift(o) for o in operands]
        new_id = self.graph.emit(op, [o.id for o in operands])
        example = None
        if all(o.example is not None for o in operands):     # concrete tracing: compute as we go
            example = kernel(self.graph.nodes[new_id], [o.example for o in operands])
        return Tracer(self.graph, new_id, example)

    def __add__(self, o): return self._apply("add", self, o)
    def __radd__(self, o): return self._apply("add", o, self)
    def __sub__(self, o): return self._apply("sub", self, o)
    def __rsub__(self, o): return self._apply("sub", o, self)
    def __mul__(self, o): return self._apply("mul", self, o)
    def __rmul__(self, o): return self._apply("mul", o, self)
    def __truediv__(self, o): return self._apply("div", self, o)
    def __rtruediv__(self, o): return self._apply("div", o, self)
    def __neg__(self): return self._apply("neg", self)
    def __matmul__(self, o): return self._apply("matmul", self, o)
    def sum(self): return self._apply("sum", self)

    def __gt__(self, o):
        if self.example is None:
            raise TraceError("branch depends on a value that is unknown at trace time")
        return bool(np.all(self.example > o))    # a plain bool: this decision leaves no trace

def exp(x):
    return x._apply("exp", x) if isinstance(x, Tracer) else np.exp(x)

def relu(x):
    return x._apply("relu", x) if isinstance(x, Tracer) else _relu(x)

def trace(fn, *examples, frozen=(), symbolic=False):
    """Run fn once on stand-ins. Arrays become graph inputs (or constants if frozen)."""
    graph, args = Graph(), []
    for k, ex in enumerate(examples):
        if not isinstance(ex, np.ndarray):
            args.append(ex)                                   # Python values stay as they are
        elif k in frozen:
            args.append(Tracer(graph, graph.emit("const", value=ex), ex))
        else:
            new_id = graph.emit("input", shape=ex.shape, dtype=ex.dtype, index=k)
            args.append(Tracer(graph, new_id, None if symbolic else ex))
    graph.outputs = [fn(*args).id]
    return graph
```

The functions `exp` and `relu` accept real arrays and tracers alike, so one model function can be run eagerly or traced. Tracing the opening example gives the expected graph, and interpreting it gives the same numbers as running the Python.

```python
rng = np.random.default_rng(0)

def f32(*shape):
    return rng.standard_normal(shape).astype(np.float32)

def affine_relu(a, x, b):
    return relu(a * x + b)

A, X, B = f32(4, 3), f32(4, 3), f32(4, 3)
g_affine = trace(affine_relu, A, X, B)

assert show(g_affine) == """\
%0: f32[4,3] = input(arg0)
%1: f32[4,3] = input(arg1)
%2: f32[4,3] = input(arg2)
%3: f32[4,3] = mul(%0, %1)
%4: f32[4,3] = add(%3, %2)
%5: f32[4,3] = relu(%4)
return %5"""
assert np.array_equal(run(g_affine, A, X, B)[0], affine_relu(A, X, B))
assert profile(g_affine, A, X, B)["launches"] == 3
assert profile(g_affine, A, X, B)["temporaries"] == 2
```

The trace contains tensor operations with shapes and dtypes, and no Python: no variable names, no function calls, no loops. Tracing sees the *effect* of running the Python. That is its strength (any Python that ends in tensor operations can be traced, however it is organized) and the source of its characteristic failure.

### The control-flow pitfall

A trace records the operations that happened on *this* run. If the function chooses between two paths by looking at the data, the trace contains only the path the example input took. The other path is gone, and nothing in the graph says a choice was ever made.

```python
def double_or_shift(x):
    if x.sum() > 0:            # the branch depends on the data
        return x * 2.0
    return x - 1.0

positive = np.float32([1, 2, 3])
negative = np.float32([-1, -2, -3])
g_branch = trace(double_or_shift, positive)

assert show(g_branch) == """\
%0: f32[3] = input(arg0)
%1: f32[] = sum(%0)
%2: f32[] = const(2.0)
%3: f32[3] = mul(%0, %2)
return %3"""

# Correct on inputs that take the same branch as the example...
assert np.array_equal(run(g_branch, positive)[0], double_or_shift(positive))
# ...and silently wrong on inputs that should take the other one.
assert np.array_equal(run(g_branch, negative)[0], negative * 2)
assert np.array_equal(double_or_shift(negative), negative - 1)
```

The comparison `x.sum() > 0` returned an ordinary Python `bool`, Python's `if` consumed it, and the tracer was never told. The graph still computes the sum (value `%1`), but nothing reads it. There is no error and no warning, and the traced function passes any test whose inputs resemble the example.

The same thing happens to every Python value that influences the computation without being a traced tensor:

- **Loops are unrolled.** A `for` loop that runs 5 times becomes 5 copies of its body. A loop whose trip count depends on the data is frozen at the example's count.
- **Python scalars and containers are constants.** A list length or a dictionary lookup is evaluated once and baked in.
- **Side effects happen once.** A `print` or a list append inside the function runs during tracing and never again.

Unrolling is often what you want: a stack of layers written as a loop should become a straight line of operations. The danger is only when the frozen value can differ between calls.

### Symbolic tracing

The tracer above carries real example values through the function, which is why it could answer `x.sum() > 0`. That is called concrete tracing. **Symbolic tracing** is tracing in which the stand-ins carry no values at all, only shapes and dtypes. A symbolic tracer cannot answer a question about data, so a data-dependent branch stops being a silent error and becomes a loud one.

```python
def raises_trace_error(fn, *examples):
    try:
        trace(fn, *examples, symbolic=True)
    except TraceError:
        return True
    return False

assert raises_trace_error(double_or_shift, positive)          # refuses to guess
assert not raises_trace_error(affine_relu, A, X, B)           # no branch on data: fine
```

Failing loudly is a real improvement, and it is how several frameworks behave. JAX's documentation describes its tracers as recording an array's shape and dtype but not its values, and says a Python `if` on a traced value raises an error. The fixes it lists are restructuring the code, using a control-flow operator that lives in the graph, or compiling only the inner part. A control-flow operator (a conditional or loop node whose branches are themselves subgraphs) keeps both paths, at the price of writing the model in the graph's vocabulary.

### Shapes are values too

A subtler version of the pitfall involves shapes. During tracing, `x.shape` is a plain tuple of integers, so any arithmetic done with it happens in Python and lands in the graph as a constant.

```python
def center(x):
    return x - x.sum() / x.shape[0]         # subtract the mean

four = np.float32([1, 2, 3, 6])
eight = np.arange(8, dtype=np.float32)
g_center = trace(center, four)

assert "const(4.0)" in show(g_center)                          # the length was baked in
assert np.allclose(run(g_center, four)[0], center(four))
assert not np.allclose(run(g_center, eight)[0], center(eight)) # divides by 4, not 8
```

The graph traced on a length-4 input divides by 4 forever. A captured graph is always valid *under assumptions*, and the remaining capture techniques are different ways of making those assumptions explicit.

### Capture with guards

The idea of guard-based capture: while capturing, write down every assumption the graph depends on, and check those assumptions before each later use. A **guard** is a cheap runtime check that a compiled graph's assumptions still hold for the current call. If every guard passes, the compiled graph is used. If any fails, the function is captured and compiled again for the new situation, and the new version is added to a cache next to the old one.

The toy version below guards on the shape and dtype of each array argument and on the exact value of each non-array argument. It traces symbolically, so a branch on data cannot be baked in silently. Instead the function is marked as untraceable and runs as ordinary Python from then on.

```python
class Jit:
    """Compile on first call; reuse compiled graphs only while their guards hold."""
    def __init__(self, fn, optimize=lambda graph: graph, limit=4):
        self.fn, self.optimize, self.limit = fn, optimize, limit
        self.cache = []                          # (guard, compiled graph) pairs
        self.compiles = self.fallbacks = 0
        self.untraceable = False

    @staticmethod
    def guard(args):
        return tuple(("array", a.shape, a.dtype.str) if isinstance(a, np.ndarray) else ("value", a)
                     for a in args)

    def __call__(self, *args):
        key = self.guard(args)
        for guard, graph in self.cache:
            if guard == key:                     # every recorded assumption still holds
                return run(graph, *args)[0]
        if self.untraceable or len(self.cache) >= self.limit:
            self.fallbacks += 1                  # stop paying for compiles: plain Python
            return self.fn(*args)
        try:
            graph = self.optimize(trace(self.fn, *args, symbolic=True))
        except TraceError:
            self.untraceable = True
            return self(*args)
        self.compiles += 1
        self.cache.append((key, graph))
        return run(graph, *args)[0]

jit_center = Jit(center)
assert np.allclose(jit_center(four), center(four))
assert np.allclose(jit_center(eight), center(eight))     # new shape: guard fails, recompile
assert np.allclose(jit_center(four * 3), center(four * 3))
assert jit_center.compiles == 2                           # the third call reused the first graph

jit_branch = Jit(double_or_shift)
assert np.array_equal(jit_branch(negative), double_or_shift(negative))
assert jit_branch.compiles == 0 and jit_branch.fallbacks == 1
```

The shape bug is gone: the length-8 call fails the guard and gets its own graph with its own constant. The data-dependent branch is handled correctly too, by not compiling it.

Guards on Python values handle unrolled loops the same way. A function that applies a layer `depth` times produces a different graph for each depth, and the guard on `depth` selects the right one. The `limit` matters: a value that changes on every call would otherwise trigger a compile on every call, which is far slower than not compiling at all.

```python
def tower(x, w, depth):
    for _ in range(depth):
        x = relu(x @ w)
    return x

W = f32(3, 3)
jit_tower = Jit(tower, limit=2)
for depth in (1, 2, 3, 2, 1, 3):
    assert np.allclose(jit_tower(X, W, depth), tower(X, W, depth))
assert jit_tower.compiles == 2 and jit_tower.fallbacks == 2    # depth 3 never got a graph
```

<figure>
<svg viewBox="0 0 360 250" width="360" role="img" aria-label="A call checks the guard of each cache entry in turn. A passing guard runs that entry's compiled graph. If all guards fail the function is compiled and a new entry added, unless the cache is full, in which case the Python runs eagerly">
  <g font-size="12" fill="currentColor" stroke="none">
    <text x="170" y="24" text-anchor="middle">call f(x, depth)</text>
    <text x="130" y="75" text-anchor="middle">guard x: f32[4,3], depth == 2</text>
    <text x="130" y="127" text-anchor="middle">guard x: f32[4,3], depth == 5</text>
    <text x="130" y="179" text-anchor="middle">compile and add an entry</text>
    <text x="130" y="231" text-anchor="middle">run the Python eagerly</text>
    <text x="313" y="75" text-anchor="middle">run A</text>
    <text x="313" y="127" text-anchor="middle">run B</text>
    <text x="140" y="100">fails</text>
    <text x="140" y="152">all fail</text>
    <text x="140" y="204">if cache is full</text>
    <text x="313" y="48" text-anchor="middle">passes</text>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.4">
    <rect x="95" y="6" width="150" height="26" rx="3"/>
    <rect x="10" y="56" width="240" height="28" rx="3"/>
    <rect x="10" y="108" width="240" height="28" rx="3"/>
    <rect x="10" y="160" width="240" height="28" rx="3" stroke-dasharray="5 3"/>
    <rect x="10" y="212" width="240" height="28" rx="3" stroke-dasharray="5 3"/>
    <rect x="276" y="56" width="74" height="28" rx="3" stroke-width="3"/>
    <rect x="276" y="108" width="74" height="28" rx="3" stroke-width="3"/>
    <path d="M130 32 L130 56"/>
    <path d="M130 84 L130 108"/>
    <path d="M130 136 L130 160"/>
    <path d="M130 188 L130 212"/>
    <path d="M250 70 L276 70"/>
    <path d="M250 122 L276 122"/>
  </g>
  <g fill="currentColor" stroke="none">
    <path d="M130 56 l-4 -7 h8 z"/>
    <path d="M130 108 l-4 -7 h8 z"/>
    <path d="M130 160 l-4 -7 h8 z"/>
    <path d="M130 212 l-4 -7 h8 z"/>
    <path d="M276 70 l-7 -4 v8 z"/>
    <path d="M276 122 l-7 -4 v8 z"/>
  </g>
</svg>
<figcaption>A just-in-time cache with guards. Each entry pairs a compiled graph with the assumptions it was compiled under. A call uses the first entry whose guard passes. If none passes, the function is compiled again, up to a limit, after which it runs as plain Python.</figcaption>
</figure>

Real systems can capture at a lower level than operator overloading. PyTorch's compiler front end, described in its documentation as a custom interpreter for Python bytecode, reads the function instruction by instruction. At that level it sees what a tracer cannot: the branch itself, attribute lookups, calls into non-tensor libraries. So it can do better than giving up on the whole function. When it meets code it cannot put in a graph, it compiles the graph collected so far, lets ordinary Python run the troublesome piece, and starts a new graph afterwards. PyTorch calls this a graph break. The function still works, but it has become several small compiled regions with Python in between, and optimizations cannot cross the gaps.

### Scripting and ahead-of-time export

**Scripting** means compiling the model's source code itself, instead of observing a run of it. A scripting compiler parses the function and translates loops and branches into loop and branch nodes in the graph, so control flow survives. The price is that the compiler must understand every construct in the function, so only a restricted subset of Python is accepted and other code has to be rewritten. PyTorch's TorchScript took this approach; its documentation now marks TorchScript as deprecated and points to `torch.export`.

**Ahead-of-time export** means capturing one complete graph before deployment, with no fallback to Python, since the point is to run without the original program. Export therefore turns the soft failures into hard requirements: the entire function must be capturable as one graph, data-dependent control flow must be written with explicit control-flow operators, and every assumption about input shapes must be declared up front and stored with the graph.

### Dynamic shapes

A **dynamic shape** is a tensor dimension whose size is not known until run time, and it is the difficulty every capture method keeps running into. Specializing on exact shapes is easy and good for the optimizer: with every dimension known, it can plan memory exactly, choose kernels for those sizes and fold shape arithmetic to constants. But batch sizes change, and sequence lengths change on nearly every request. There are three standard answers, each with a cost.

- **Recompile per shape.** Simple and fully specialized, but each new shape pays compile time, and a workload with many distinct shapes never stops compiling.
- **Symbolic dimensions.** A dimension is marked as a variable, say a batch size $B$ within a declared range. The compiler then reasons about expressions in $B$ instead of numbers, produces one graph for all values, and stores the constraints it assumed (for example, that two inputs share the same $B$). The generated code is more general and sometimes slower, and any operation whose *output* shape depends on the data (selecting the rows that satisfy a condition) still cannot be given a shape before it runs.
- **Padding and bucketing.** Inputs are padded up to one of a few fixed sizes, and one graph is compiled per size. This is what serving engines do with [CUDA graphs](../inference-serving/serving-frameworks#cuda-graphs), at the cost of arithmetic spent on padding.

When a compiled model is mysteriously slow, repeated recompilation on a dimension that should have been declared dynamic is one of the first things to check.

## Intermediate representations

An **intermediate representation** (IR) is the data structure a compiler uses to hold a program between the form it was written in and the form that will run. The `Graph` above is an IR. Real ML compilers use several, stacked.

The top level is an **operator graph**, like the toy: nodes are whole-tensor operations such as matrix multiply, convolution or softmax, and every edge carries a shape and a dtype. At this level a matrix multiply is a single node. The compiler knows *what* is being computed but nothing about *how*. That is the right level for rewrites that depend on the meaning of operations: folding constants, removing duplicate work, fusing an addition into the operation before it, replacing a recognizable pattern of ten small nodes with one attention operator.

Below that is a **loop-level IR**. Here an operation is spelled out as loop nests over indices, reads and writes to buffers, and scalar arithmetic. A matrix multiply is three nested loops with a multiply and an add in the middle. At this level the compiler can decide *how*: the order of the loops, how to split them into tiles, which loop to hand to parallel threads, which to vectorize. None of those decisions can even be expressed at the operator level, where the loops do not exist.

Below that is whatever the target needs: a GPU kernel in a language such as CUDA or Triton, a low-level IR that an existing code generator turns into machine instructions, or a call into a vendor library.

<figure>
<svg viewBox="0 0 360 310" width="360" role="img" aria-label="Four stacked levels: Python program, operator graph, loop-level IR and target code, connected by capture, lowering and code generation, with graph passes at the operator level and loop passes at the loop level">
  <g font-size="12" fill="currentColor" stroke="none">
    <text x="20" y="27" font-weight="bold">Python program</text>
    <text x="20" y="44">tensor library calls</text>
    <text x="20" y="109" font-weight="bold">Operator graph</text>
    <text x="20" y="126">matmul, add, relu + shapes</text>
    <text x="20" y="191" font-weight="bold">Loop-level IR</text>
    <text x="20" y="208">loops, buffers, indices</text>
    <text x="20" y="273" font-weight="bold">Target code</text>
    <text x="20" y="290">GPU kernels, library calls</text>
    <text x="72" y="76">capture</text>
    <text x="72" y="158">lower</text>
    <text x="72" y="240">generate code</text>
    <text x="230" y="108">graph passes:</text>
    <text x="230" y="124">fold, CSE, fuse</text>
    <text x="230" y="190">loop passes:</text>
    <text x="230" y="206">tile, vectorize</text>
    <text x="230" y="282">one per device</text>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.4">
    <rect x="10" y="8" width="210" height="46" rx="3"/>
    <rect x="10" y="90" width="210" height="46" rx="3"/>
    <rect x="10" y="172" width="210" height="46" rx="3"/>
    <rect x="10" y="254" width="210" height="46" rx="3"/>
    <path d="M60 54 L60 90"/>
    <path d="M60 136 L60 172"/>
    <path d="M60 218 L60 254"/>
  </g>
  <g fill="currentColor" stroke="none">
    <path d="M60 90 l-4 -7 h8 z"/>
    <path d="M60 172 l-4 -7 h8 z"/>
    <path d="M60 254 l-4 -7 h8 z"/>
  </g>
</svg>
<figcaption>The levels of an ML compiler. Each level makes some decisions possible and hides the rest. Lowering moves down one level at a time, and information that is discarded on the way down cannot be recovered below.</figcaption>
</figure>

**Lowering** is the translation from a higher-level IR to a lower-level one that computes the same thing. Compilers lower step by step, instead of jumping from Python to machine code, because each optimization is easy at one level and hard or impossible at the others. Recognizing that ten nodes form a softmax is trivial on an operator graph and hopeless after they have been expanded into loops. Choosing a tile size is natural on loops and meaningless on operators. So the compiler does the work that needs high-level knowledge first, then lowers, discarding that knowledge, and does the work that needs low-level detail. This is the same staged design as a classical compiler, covered in [Compiler construction](../coursework/cs-6353-compiler-construction#the-pipeline), with tensors as the basic values.

## Graph-level optimizations

An **optimization pass** is a function from a graph to an equivalent, cheaper graph. Each pass below is implemented on the toy IR and checked against the original Python. They share one helper that copies a graph node by node and lets the pass decide what each node becomes.

```python
def rebuild(graph, visit):
    """Copy a graph. visit(new, node, ins) returns the id in `new` that stands for node."""
    new, remap = Graph(), {}
    for node in graph.nodes:
        ins = tuple(remap[i] for i in node.inputs)
        remap[node.id] = visit(new, node, ins)
    new.outputs = [remap[o] for o in graph.outputs]
    return new

def copy_node(new, node, ins):
    return new.emit(node.op, ins, shape=node.shape, dtype=node.dtype, **node.attrs)

def n_ops(graph):
    return sum(n.op not in ("input", "const") for n in graph.nodes)
```

The running example is a small block written the way real model code often is: clear to read, with waste a compiler can find.

```python
def block(x, w, mask, b):
    h = x @ (w * mask) + b         # w * mask involves no input once the weights are frozen
    unused = exp(h) * 3.0          # computed, never returned
    p = relu(h) * 1.0 + 0.0        # multiplying by 1 and adding 0 do nothing
    q = relu(h) - 0.5              # relu(h) again
    return (p * q + p) / 2.0

Xb, Wb, Bb = f32(8, 4), f32(4, 5), f32(5)
Mb = (rng.random((4, 5)) > 0.3).astype(np.float32)
want = block(Xb, Wb, Mb, Bb)

# For inference the parameters are fixed, so capture them as constants, not inputs.
g0 = trace(block, Xb, Wb, Mb, Bb, frozen=(1, 2, 3))
assert n_ops(g0) == 13
assert np.array_equal(run(g0, Xb)[0], want)
```

During training the weights change every step and must be inputs. For inference they are constants, and everything that depends only on constants can be computed before the model ever runs.

### Constant folding

**Constant folding** is evaluating, at compile time, every operation whose inputs are all constants, and replacing it with its result. Here `w * mask` is such an operation.

```python
def fold_constants(graph):
    def visit(new, node, ins):
        if ins and all(new.nodes[i].op == "const" for i in ins):
            value = kernel(node, [new.nodes[i].attrs["value"] for i in ins])
            return new.emit("const", value=np.asarray(value, dtype=node.dtype))
        return copy_node(new, node, ins)
    return rebuild(graph, visit)

g1 = fold_constants(g0)
assert n_ops(g1) == 12                                   # the mask multiply is gone
assert np.array_equal(run(g1, Xb)[0], want)
```

Because `rebuild` visits nodes in order, a folded result is already a constant when its consumers are visited, so chains of constant operations collapse in one sweep. In real models the typical wins are folding a normalization layer's fixed scale and shift into the preceding layer's weights, and precomputing position tables and masks. The cost is that the folded constant is stored in the compiled artifact, so folding an operation that expands a small constant into a huge one trades run time for file size.

### Algebraic simplification

Algebraic simplification rewrites operations using identities: $x \cdot 1 = x$, $x + 0 = x$, $-(-x) = x$.

```python
def is_const(graph, i, value):
    n = graph.nodes[i]
    return n.op == "const" and bool(np.all(n.attrs["value"] == value))

def simplify(graph):
    def visit(new, node, ins):
        def same(i):       # dropping the op must not change the shape or dtype
            return new.nodes[i].shape == node.shape and new.nodes[i].dtype == node.dtype
        if node.op in ("mul", "div") and is_const(new, ins[1], 1) and same(ins[0]):
            return ins[0]                                        # x * 1, x / 1
        if node.op == "mul" and is_const(new, ins[0], 1) and same(ins[1]):
            return ins[1]                                        # 1 * x
        if node.op in ("add", "sub") and is_const(new, ins[1], 0) and same(ins[0]):
            return ins[0]                                        # x + 0, x - 0
        if node.op == "add" and is_const(new, ins[0], 0) and same(ins[1]):
            return ins[1]                                        # 0 + x
        if node.op == "neg" and new.nodes[ins[0]].op == "neg":
            return new.nodes[ins[0]].inputs[0]                   # -(-x)
        return copy_node(new, node, ins)
    return rebuild(graph, visit)

g2 = simplify(g1)
assert n_ops(g2) == 10
assert np.array_equal(run(g2, Xb)[0], want)
```

Two details carry most of the difficulty of the real thing. The `same` check exists because of broadcasting: adding a zero *matrix* to a vector changes its shape, so that addition is not a no-op. And the list of rules is short on purpose, because many identities that hold for real numbers fail for floating point. Replacing $x \cdot 0$ with $0$ is wrong when $x$ is infinite or NaN, since the true result is NaN. Replacing $(a + b) + c$ with $a + (b + c)$ changes rounding. A compiler that applies such rules trades exact agreement with eager execution for speed, and the last section shows what that looks like when it goes wrong.

### Common-subexpression elimination

**Common-subexpression elimination** (CSE) is finding operations that compute the same value from the same inputs and keeping only one. With every value defined once, two nodes are interchangeable when they have the same operation, the same input ids and the same attributes, so a dictionary is enough.

```python
def eliminate_common(graph):
    seen = {}
    def visit(new, node, ins):
        if node.op == "input":
            return copy_node(new, node, ins)
        if node.op == "const":
            v = node.attrs["value"]
            key = ("const", v.shape, v.dtype.str, v.tobytes())
        else:
            key = (node.op, ins, repr(node.attrs))
        if key not in seen:
            seen[key] = copy_node(new, node, ins)
        return seen[key]
    return rebuild(graph, visit)

g3 = eliminate_common(g2)
assert n_ops(g3) == 9                                    # one relu(h), not two
assert np.array_equal(run(g3, Xb)[0], want)
```

CSE is valid only for operations that are pure functions of their inputs. Two calls that draw random numbers, such as two dropout masks, look identical and must not be merged.

### Dead-code elimination

**Dead-code elimination** removes operations whose results nothing uses. Walk the graph backwards from the outputs, marking every node that contributes to them. Whatever is unmarked is dead.

```python
def eliminate_dead(graph):
    live = set(graph.outputs)
    for node in reversed(graph.nodes):
        if node.id in live:
            live.update(node.inputs)
    def visit(new, node, ins):
        if node.id in live or node.op == "input":        # keep the function's signature
            return copy_node(new, node, ins)
        return None
    return rebuild(graph, visit)

g4 = eliminate_dead(g3)
assert n_ops(g4) == 7
assert np.array_equal(run(g4, Xb)[0], want)
assert show(g4) == """\
%0: f32[8,4] = input(arg0)
%1: f32[5] = const(...)
%2: f32[4,5] = const(...)
%3: f32[8,5] = matmul(%0, %2)
%4: f32[8,5] = add(%3, %1)
%5: f32[8,5] = relu(%4)
%6: f32[] = const(0.5)
%7: f32[8,5] = sub(%5, %6)
%8: f32[8,5] = mul(%5, %7)
%9: f32[8,5] = add(%8, %5)
%10: f32[] = const(2.0)
%11: f32[8,5] = div(%9, %10)
return %11"""
```

Dead code in ML graphs rarely comes from a useless line. It comes from other passes (the constants orphaned by folding and simplification were removed here too) and from capturing more than is needed, such as a model that computes auxiliary outputs exported for a task that reads one. Thirteen operations have become seven, and the result is still bit-for-bit what eager execution produced. All four passes run in time linear in the size of the graph.

### Operator fusion

**Operator fusion** is combining several operations into one kernel so that the intermediate values between them never go to memory. It is the optimization that matters most on accelerators, because it attacks memory traffic, which is what limits most kernels.

The easiest and most common case is a chain of elementwise operations. Each computes output element $i$ from input elements $i$ alone, so a chain can be done one element at a time: read the inputs, apply every step with the running value held in a register, write one result. The pass below absorbs each elementwise node whose result is read by exactly one other node, itself elementwise, into that consumer. What remains is a single `fused` node with a small program inside it.

```python
def fuse_elementwise(graph):
    consumers = {n.id: set() for n in graph.nodes}
    for n in graph.nodes:
        for i in n.inputs:
            consumers[i].add(n.id)

    def absorbable(n):      # an elementwise value read by exactly one node, itself elementwise
        if n.op not in ELEMENTWISE or n.id in graph.outputs or len(consumers[n.id]) != 1:
            return False
        return graph.nodes[next(iter(consumers[n.id]))].op in ELEMENTWISE

    new, remap, waiting = Graph(), {}, {}
    for node in graph.nodes:
        if absorbable(node):
            waiting[node.id] = node                # not emitted: its consumer will swallow it
            continue
        if node.op not in ELEMENTWISE:
            remap[node.id] = copy_node(new, node, [remap[i] for i in node.inputs])
            continue
        external, body, names = [], [], {}

        def operand(old_id):
            if old_id not in names:
                if old_id in waiting:              # absorbed: becomes a step in the body
                    inner = waiting[old_id]
                    srcs = tuple(operand(i) for i in inner.inputs)
                    names[old_id] = f"t{len(body)}"
                    body.append((names[old_id], inner.op, srcs))
                else:                              # comes from outside: a kernel argument
                    names[old_id] = f"a{len(external)}"
                    external.append(remap[old_id])
            return names[old_id]

        srcs = tuple(operand(i) for i in node.inputs)
        if not body:                               # nothing to absorb: keep the plain op
            remap[node.id] = copy_node(new, node, [remap[i] for i in node.inputs])
            continue
        body.append((f"t{len(body)}", node.op, srcs))
        remap[node.id] = new.emit("fused", external, shape=node.shape, dtype=node.dtype,
                                  body=tuple(body))
    new.outputs = [remap[o] for o in graph.outputs]
    return new
```

On the opening example the whole expression becomes one kernel, and the counts match the hand calculation in the roofline chapter exactly: three launches become one, two temporaries become none, and traffic falls from 8 tensors to 4.

```python
g_affine_fused = fuse_elementwise(g_affine)
assert show(g_affine_fused) == """\
%0: f32[4,3] = input(arg0)
%1: f32[4,3] = input(arg1)
%2: f32[4,3] = input(arg2)
%3: f32[4,3] = fused(%0, %1, %2) { t0 = mul(a0, a1); t1 = add(t0, a2); t2 = relu(t1) }
return %3"""

before, after = profile(g_affine, A, X, B), profile(g_affine_fused, A, X, B)
assert (before["launches"], after["launches"]) == (3, 1)
assert (before["temporaries"], after["temporaries"]) == (2, 0)
assert before["traffic"] == 8 * A.nbytes and after["traffic"] == 4 * A.nbytes
assert np.array_equal(run(g_affine_fused, A, X, B)[0], affine_relu(A, X, B))
```

<figure>
<svg viewBox="0 0 360 240" width="360" role="img" aria-label="Before fusion, inputs a and x feed a mul node, whose result t1 and input b feed an add node, whose result t2 feeds relu. After fusion, a, x and b feed a single fused node containing the three steps">
  <g font-size="12" fill="currentColor" stroke="none">
    <text x="90" y="14" text-anchor="middle" font-weight="bold">Before: 3 kernels</text>
    <text x="275" y="14" text-anchor="middle" font-weight="bold">After: 1 kernel</text>
    <text x="35" y="42" text-anchor="middle">a</text>
    <text x="75" y="42" text-anchor="middle">x</text>
    <text x="135" y="42" text-anchor="middle">b</text>
    <text x="55" y="91" text-anchor="middle">mul</text>
    <text x="100" y="143" text-anchor="middle">add</text>
    <text x="100" y="195" text-anchor="middle">relu</text>
    <text x="100" y="234" text-anchor="middle">y</text>
    <text x="48" y="118">t1</text>
    <text x="108" y="169">t2</text>
    <text x="220" y="42" text-anchor="middle">a</text>
    <text x="260" y="42" text-anchor="middle">x</text>
    <text x="320" y="42" text-anchor="middle">b</text>
    <text x="275" y="94" text-anchor="middle" font-weight="bold">fused</text>
    <text x="218" y="120">t0 = a0 * a1</text>
    <text x="218" y="142">t1 = t0 + a2</text>
    <text x="218" y="164">t2 = relu(t1)</text>
    <text x="218" y="190" opacity="0.7">held in registers</text>
    <text x="275" y="234" text-anchor="middle">y</text>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.4">
    <rect x="22" y="26" width="26" height="22" rx="3"/>
    <rect x="62" y="26" width="26" height="22" rx="3"/>
    <rect x="122" y="26" width="26" height="22" rx="3"/>
    <rect x="30" y="74" width="50" height="26" rx="3"/>
    <rect x="70" y="126" width="60" height="26" rx="3"/>
    <rect x="70" y="178" width="60" height="26" rx="3"/>
    <path d="M35 48 L48 74"/>
    <path d="M75 48 L62 74"/>
    <path d="M55 100 L88 126" stroke-width="3"/>
    <path d="M135 48 L115 126"/>
    <path d="M100 152 L100 178" stroke-width="3"/>
    <path d="M100 204 L100 220"/>
    <rect x="207" y="26" width="26" height="22" rx="3"/>
    <rect x="247" y="26" width="26" height="22" rx="3"/>
    <rect x="307" y="26" width="26" height="22" rx="3"/>
    <rect x="205" y="74" width="140" height="130" rx="3" stroke-width="3"/>
    <path d="M220 48 L235 74"/>
    <path d="M260 48 L265 74"/>
    <path d="M320 48 L315 74"/>
    <path d="M275 204 L275 220"/>
    <path d="M180 6 L180 234" stroke-dasharray="5 4" stroke-width="1"/>
  </g>
</svg>
<figcaption>The toy graph for relu(a * x + b) before and after fusion. The heavy edges t1 and t2 are full tensors written to memory and read back. After fusion they are per-element scalars inside one kernel, and only the three inputs and the output touch memory.</figcaption>
</figure>

On the larger block, fusion stops at two kinds of boundary, and both are instructive.

```python
g5 = fuse_elementwise(g4)
assert show(g5) == """\
%0: f32[8,4] = input(arg0)
%1: f32[5] = const(...)
%2: f32[4,5] = const(...)
%3: f32[8,5] = matmul(%0, %2)
%4: f32[8,5] = fused(%3, %1) { t0 = add(a0, a1); t1 = relu(t0) }
%5: f32[] = const(0.5)
%6: f32[] = const(2.0)
%7: f32[8,5] = fused(%4, %5, %6) { t0 = sub(a0, a1); t1 = mul(a0, t0); t2 = add(t1, a0); t3 = div(t2, a2) }
return %7"""

assert profile(g4, Xb)["launches"] == 7 and profile(g5, Xb)["launches"] == 3
assert profile(g5, Xb)["traffic"] < 0.5 * profile(g4, Xb)["traffic"]
assert np.array_equal(run(g5, Xb)[0], want)
```

The first boundary is the matrix multiply. It is not elementwise (each output element depends on a whole row and column), so this simple pass leaves it alone. Production compilers do fuse *into* such operations in limited ways, most often by attaching the bias addition and activation that follow a matrix multiply or convolution to the end of its kernel. The second boundary is the value `%4`, which three later steps read. The toy rule refuses to absorb a value with more than one reader. A smarter pass would notice that all three readers end up in the same kernel and merge the two groups. Real fusion passes are largely collections of such rules about when merging is legal and when it pays.

One caveat about the emulation: NumPy cannot run the fused body in registers, so `run_fused` still allocates arrays internally. The counters record what a real fused kernel would do, and the section on lowering generates an actual single loop for the same node.

### Layout and precision

Two more graph-level decisions, without code.

**Memory layout.** The same tensor can be stored with its dimensions in different orders (for images, channels before or after the spatial dimensions). Kernels are usually fastest for one layout on a given device. A layout pass picks a layout per operation, inserts conversions between operations that disagree, and cancels conversions that meet. It is a graph problem because the best choice for one operation depends on its neighbors.

**Precision.** A compiler targeting inference may choose to run parts of the graph in a narrower type than the model was written in, such as 16-bit floats or 8-bit integers. This is the one optimization on this list that deliberately changes the results. Whether that is acceptable, and where it is not, is the subject of [Mixed precision and numerics](./mixed-precision#numerically-fragile-spots) for floating point and of [Quantization](../inference-serving/quantization) for integer formats. The compiler's role is mechanical: insert the casts, pick kernels for the narrower type, and keep fragile operations in the wider one.

### Static memory planning

An eager framework asks an allocator for memory every time an operation produces a result and returns it when the last reference disappears. With the whole graph in hand, a compiler can do this once, ahead of time. For each value it knows where it is created and the last place it is read. A value is **live** between those two points, and two values whose live ranges do not overlap can share one buffer.

The planner below walks the graph once, keeping a pool of free buffers for each size. A new value takes a free buffer if there is one, and when a node is the last reader of one of its operands, that operand's buffer returns to the pool.

```python
def last_uses(graph):
    last = {}
    for node in graph.nodes:
        for i in node.inputs:
            last[i] = node.id
    for o in graph.outputs:
        last[o] = len(graph.nodes)            # outputs stay live to the end
    return last

def plan_memory(graph):
    """Assign every computed value a buffer, reusing buffers whose contents are dead."""
    last, free, buffer_of, n_buffers = last_uses(graph), {}, {}, 0

    def size_class(n):
        return (n.shape, n.dtype.str)

    for node in graph.nodes:
        if node.op in ("input", "const"):
            continue                           # owned by the caller or by the model file
        pool = free.setdefault(size_class(node), [])
        if pool:
            buffer_of[node.id] = pool.pop()
        else:
            buffer_of[node.id] = n_buffers
            n_buffers += 1
        for i in set(node.inputs):             # release operands that nobody reads again
            if i in buffer_of and last[i] == node.id:
                free[size_class(graph.nodes[i])].append(buffer_of[i])
    return buffer_of, n_buffers

def run_planned(graph, buffer_of, *arrays):
    """Like run, but every result is written into its assigned buffer."""
    env, buffers = {}, {}
    for node in graph.nodes:
        if node.op == "input":
            env[node.id] = arrays[node.attrs["index"]]
        elif node.op == "const":
            env[node.id] = node.attrs["value"]
        else:
            b = buffer_of[node.id]
            if b not in buffers:
                buffers[b] = np.empty(node.shape, node.dtype)
            np.copyto(buffers[b], kernel(node, [env[i] for i in node.inputs]))
            env[node.id] = buffers[b]
    return [env[o].copy() for o in graph.outputs], len(buffers)
```

A node's output buffer is chosen before its operands are released, so a kernel never writes over something it is still reading. A graph with nine intermediate values turns out to need only three buffers.

```python
def nine_steps(x):
    y = exp(x * 0.5)
    z = relu(y - 1.0)
    left = z * 2.0
    right = exp(-z)                 # z is read twice: it must outlive `left`
    return (left + right) @ x

Xs = f32(6, 6)
g_nine = trace(nine_steps, Xs)
plan, n_buffers = plan_memory(g_nine)

assert n_ops(g_nine) == 9 and n_buffers == 3             # 9 values share 3 buffers
planned_out, allocated = run_planned(g_nine, plan, Xs)
assert allocated == 3
assert np.array_equal(planned_out[0], run(g_nine, Xs)[0])

# The check has teeth: a plan that ignores liveness gives wrong answers.
one_buffer = {value: 0 for value in plan}
assert not np.array_equal(run_planned(g_nine, one_buffer, Xs)[0][0], run(g_nine, Xs)[0])
```

Planning lowers peak memory, which matters on a device where memory is the limit, and removes allocation from the hot path, since every address is fixed before the first run. It requires sizes to be known ahead of time, one more reason compilers want static shapes. This greedy planner takes time linear in the graph for a fixed number of sizes. Finding the true minimum for buffers of mixed sizes is a harder packing problem, and practical planners use heuristics.

## Lowering and code generation

After the graph passes, each remaining node has to become something a device can execute. There are two routes.

**Route one: generate a kernel.** For a fused node the compiler writes the loop itself. The toy version below emits Python source for one loop with scalar temporaries and a single store per element, which is the structure a GPU kernel for the same node would have (with the loop replaced by one thread or one block of elements per index, as in [Writing kernels with Triton](./triton#fusion-a-row-wise-softmax)).

```python
import math

SCALAR = {"add": "{} + {}", "sub": "{} - {}", "mul": "{} * {}", "div": "{} / {}",
          "neg": "-{}", "exp": "math.exp({})", "relu": "max({}, 0.0)"}

def lower_to_loop(node):
    """Emit Python source for a fused node: one loop, scalar temporaries, one store."""
    def ref(name):
        return f"{name}[i]" if name.startswith("a") else name
    params = ", ".join(f"a{k}" for k in range(len(node.inputs)))
    lines = [f"def fused_kernel(out, {params}):", "    for i in range(len(out)):"]
    for dst, op, srcs in node.attrs["body"]:
        lines.append(f"        {dst} = " + SCALAR[op].format(*map(ref, srcs)))
    lines.append(f"        out[i] = {node.attrs['body'][-1][0]}")
    return "\n".join(lines)

fused_node = g_affine_fused.nodes[g_affine_fused.outputs[0]]
source = lower_to_loop(fused_node)
assert source == """\
def fused_kernel(out, a0, a1, a2):
    for i in range(len(out)):
        t0 = a0[i] * a1[i]
        t1 = t0 + a2[i]
        t2 = max(t1, 0.0)
        out[i] = t2"""

namespace = {"math": math}
exec(source, namespace)                                   # "compile" the generated code
flat_inputs = [np.broadcast_to(v, fused_node.shape).ravel().astype(np.float64) for v in (A, X, B)]
loop_out = np.empty(A.size)
namespace["fused_kernel"](loop_out, *flat_inputs)
assert np.allclose(loop_out.reshape(A.shape), affine_relu(A, X, B), rtol=1e-6)
```

Here the temporaries `t0` to `t2` really are scalars that never touch an array. The three levels of IR can now be seen side by side: `relu(a * x + b)` in Python, a `fused` node in the operator graph, and a loop with indexed reads and one write.

A correct loop is only the start. The same loop nest can be executed in many ways that compute identical results at very different speeds, and choosing among them is called **scheduling**:

- **Tiling** splits loops into blocks sized to fit fast memory, so data loaded once is reused many times. The roofline chapter explains [why this raises arithmetic intensity](./roofline-model#tiling-why-flashattention-helps).
- **Vectorization** maps the innermost loop onto instructions that process several elements at once.
- **Parallelism** decides which loops are split across CPU threads or GPU blocks, and how many elements each unit handles.
- **Loop order** decides which index varies fastest, which sets the memory access pattern.

There are two ways to choose a schedule. **Heuristics** are fixed rules written by the compiler's authors (use this tile size on this class of device). They cost nothing at compile time and are right most of the time. **Autotuning** generates several candidates, runs each on the real device, and keeps the fastest, as the [autotuning section of the Triton chapter](./triton#autotuning) does for a hand-written kernel. It finds better answers for unusual shapes and new hardware, at the price of much longer compiles and results tied to the device they were measured on. A middle path is a cost model that predicts the speed of each candidate instead of measuring it.

**Route two: call a library.** For the heavy, standard operators (large matrix multiplies, convolutions, attention) hardware vendors ship libraries that have had years of expert tuning for each chip. A compiler will rarely beat them by generating code, so for these nodes "code generation" means emitting a call to the library routine with the right arguments. This division of labor explains where compilers help. Generated code earns its keep in the gaps between the big library calls: the elementwise glue, the normalizations, the odd custom operation. If nearly all of a model's time is inside the library calls, there is little left to improve.

## Just-in-time versus ahead-of-time

A compiler can run at two different moments.

A **just-in-time (JIT) compiler** runs inside the live program, the first time a function is called. It sees real inputs, so it can specialize on their shapes and types, guard those assumptions, and fall back to the original Python when something does not fit. The `Jit` class above is a JIT compiler. Its costs are the ones that demonstration showed:

- **Warm-up.** The first call does capture, optimization and code generation before it does any useful work. It is far slower than a normal call.
- **Recompilation.** Every guard failure repeats that cost. A workload that keeps presenting new shapes keeps compiling.
- **Unpredictable latency.** In a service, a compile can land in the middle of a user's request.

Whether a compile pays for itself is simple arithmetic. If compiling costs $C$ seconds and each call afterwards saves $s$ seconds, the compile is repaid after $C / s$ calls.

```python
def calls_to_break_even(compile_seconds, eager_seconds, compiled_seconds):
    saved_per_call = eager_seconds - compiled_seconds
    if saved_per_call <= 0:
        return float("inf")                   # never: the compiled version is not faster
    return math.ceil(compile_seconds / saved_per_call)

# Illustrative inputs. A 40 s compile that saves 2 ms per step:
assert calls_to_break_even(40.0, 0.010, 0.008) == 20_000    # fine for a long training run
# The same compile triggered again for every new sequence length would never pay off.
assert calls_to_break_even(40.0, 0.010, 0.010) == float("inf")
```

Twenty thousand steps is nothing for a training run and far too many for a quick experiment. JIT systems soften the cost by **caching**: compiled artifacts are saved, keyed by everything they depend on (the graph, the shapes, the compiler version, the device), so a later process with the same key skips the compile.

An **ahead-of-time (AOT) compiler** runs as a separate build step before deployment and produces an artifact: a file containing the optimized graph, its constants and often generated code. Serving then needs only that file and a runtime. To see how little a runtime needs, serialize a compiled toy graph to JSON and execute it with nothing but the interpreter. The original Python function is not involved.

```python
import json

PIPELINE = [fold_constants, simplify, eliminate_common, eliminate_dead, fuse_elementwise]

def optimize(graph, passes=PIPELINE):
    for apply_pass in passes:
        graph = apply_pass(graph)
    return graph

def export_graph(graph):
    def encode(node):
        attrs = dict(node.attrs)
        if node.op == "const":
            attrs["value"] = node.attrs["value"].tolist()
        return {"op": node.op, "inputs": list(node.inputs), "shape": list(node.shape),
                "dtype": node.dtype.str, "attrs": attrs}
    return json.dumps({"nodes": [encode(n) for n in graph.nodes], "outputs": graph.outputs})

def load_graph(text):
    data, graph = json.loads(text), Graph()
    for n in data["nodes"]:
        attrs = n["attrs"]
        if n["op"] == "const":
            attrs["value"] = np.array(attrs["value"], dtype=n["dtype"]).reshape(n["shape"])
        if n["op"] == "fused":
            attrs["body"] = tuple((d, o, tuple(s)) for d, o, s in attrs["body"])
        graph.emit(n["op"], n["inputs"], shape=n["shape"], dtype=n["dtype"], **attrs)
    graph.outputs = data["outputs"]
    return graph

artifact = export_graph(optimize(g0))                    # build step: ends with a string
served = load_graph(artifact)                            # serving: only the string is needed
assert n_ops(served) == 3
assert np.array_equal(run(served, Xb)[0], want)
```

That is the whole idea of an exported model format: a list of operations from an agreed vocabulary, the constants and the shapes, in a file. AOT compilation moves compile cost out of the serving path, makes latency predictable, and removes Python from the deployed system, which matters on phones and embedded devices and for services written in other languages. It gives up the JIT's safety net. Nothing can be recaptured in production, so anything dynamic must have been declared at build time, and an artifact built for one device or set of shapes may need rebuilding for another.

## The landscape

The tools below are grouped by role. Each description is limited to what the tool's own documentation states as of this chapter's review date. Names, defaults and capabilities shift quickly, so treat this as a map of roles and check the current documentation before relying on a detail.

### The PyTorch compile path

`torch.compile` is PyTorch's just-in-time path. Its documentation describes it as optimizing a function or module using TorchDynamo and a backend.

- **TorchDynamo** is the capture stage. It works on Python bytecode through CPython's frame evaluation hook, pulls sequences of PyTorch operations out into graphs, and produces guards with each graph. The documented guard on a tensor argument covers properties such as its type, device, dtype and shape. When a later call fails the guards, the function is compiled again, up to a configurable limit, after which that code runs eagerly.
- **Graph breaks** happen at code it cannot capture, such as a branch on tensor data. An option turns a graph break into an error, for when a function must compile as a single graph.
- **TorchInductor** is the default backend. The documentation describes it as generating Triton kernels for GPUs and C++ with OpenMP for CPUs, which is the link to [Writing kernels with Triton](./triton).
- **Shapes.** They are treated as static on first compile. By default, a dimension that later changes causes a recompile in which that dimension is treated as dynamic.
- **Training.** It is supported: the forward graph is captured and a matching backward graph is generated ahead of time, so calling `.backward()` works as usual. Producing that backward graph is reverse-mode differentiation applied to a graph, the procedure derived in [Matrix calculus](../math/matrix-calculus#forward-mode-and-reverse-mode).
- **Caching.** Compile artifacts are cached on disk and checked against the PyTorch and Triton versions and, on GPUs, the device.

`torch.export` is the ahead-of-time path. It traces a module into an `ExportedProgram` holding a single graph that can be saved, loaded and run elsewhere. Where `torch.compile` breaks the graph on untraceable code, `torch.export` raises an error and asks you to rewrite the code or supply more information. Shapes are static unless you declare dimensions dynamic, and data-dependent control flow has to be written with explicit control-flow operators.

```python-norun
# Not run here: requires PyTorch. Illustrative use of the two paths.
import torch

model = MyModel().eval()
example = torch.randn(8, 128)

fast = torch.compile(model)            # JIT: compiles on the first call, guarded, falls back if needed
y = fast(example)                      # slow the first time, then reuses the compiled code

program = torch.export.export(model, (example,))   # AOT: one full graph, or an error
torch.export.save(program, "model.pt2")            # a file a runtime can load later
```

### Interchange formats and the runtimes that execute them

**ONNX** is an open file format for models. A model is a graph whose nodes are calls to operators from a standard set, with constant inputs such as trained weights stored in the file as initializers, serialized with protocol buffers. The operator set is versioned, and each file declares the version it was written against. Control flow exists as operators (`If`, `Loop`, `Scan`) whose bodies are subgraphs. The format is a specification, not an executor. Its value is as a meeting point: an exporter in each framework writes it (PyTorch documents one built on `torch.export`), and each runtime or vendor tool reads it, so the two sides need not know about each other.

**ONNX Runtime** is a runtime that executes ONNX files. Its architecture page describes loading the model into an in-memory graph, applying optimizations that do not depend on hardware, and then partitioning the graph among **execution providers**: plug-ins that each run the subgraphs they support on a particular acceleration library (the documentation lists providers for CUDA, TensorRT, OpenVINO, Core ML and others). Providers are consulted in priority order, and a default provider that supports every operator takes whatever is left. Its graph optimizations come in documented levels that read like the pass list in this chapter: a basic level with constant folding, removal of redundant nodes and simple fusions; an extended level with larger fusions, including ones that recognize attention and layer normalization patterns; and a layout level. The optimized graph can be saved so later loads skip the work, which ties it to the providers and hardware it was optimized for.

### Vendor inference optimizers

**TensorRT** is NVIDIA's ahead-of-time optimizer for inference on its GPUs, and it is the clearest example of the build-an-engine model. A network definition, typically parsed from an ONNX file, goes to a **builder**, which produces an **engine**: the optimized network together with a chosen kernel for every layer and a memory plan. A serialized engine is called a plan, and at run time a small runtime loads the plan and executes it. The documentation describes three things the builder does that map directly onto this chapter:

- **Layer fusion.** Supported patterns, such as a convolution followed by an activation or a chain of elementwise operations, are combined into one kernel.
- **Precision selection.** Layers can run in several floating-point and integer precisions, and the builder can choose among them for speed unless you constrain it, which is why the documentation discusses validating accuracy per layer. For integer precision, the current documentation says the scaling factors arrive in the model as explicit quantize and dequantize layers, which connects to [Quantization](../inference-serving/quantization).
- **Kernel selection by timing.** For each layer the builder tries the available implementations (the documentation calls them tactics) on the actual GPU and keeps the fastest. This is autotuning, and it has the usual consequences: builds take time, two builds can pick different kernels because timing is noisy, and a timing cache exists to make builds faster and more repeatable.

Because the engine encodes measurements from one machine, the documentation states that by default an engine works only with the operating system, CPU architecture, GPU model and TensorRT version it was built with, with optional modes that relax this. Dynamic input dimensions are handled by an optimization profile giving a minimum, a typical and a maximum size for each, which is the symbolic-dimension approach with declared ranges.

### Compiler frameworks

**XLA** is a compiler for ML graphs that sits behind JAX and can be used from TensorFlow, and its documentation also lists PyTorch as a front end. It takes graphs expressed in an operation set called StableHLO, runs target-independent passes (its architecture page names common-subexpression elimination, fusion and buffer analysis for memory), then target-specific ones, and generates native code through LLVM. Its TensorFlow documentation singles out fusion as the most important optimization, for the roofline reason: memory bandwidth is the scarce resource.

**JAX** shows the tracing design in its purest form. `jax.jit` traces a function with stand-ins that carry shape and dtype only, producing an IR that is compiled with XLA. Arguments can be marked static, in which case each new value triggers a new compile, and a `print` inside the function runs only at trace time. It is the symbolic tracer from earlier in this chapter with a production compiler behind it.

**Apache TVM** is an open-source ML compilation framework that follows the multi-level design explicitly. Models are imported from frameworks or ONNX into a module containing two kinds of function: a graph-level IR called Relax and a loop-level IR called TensorIR. Its documentation lists graph passes such as constant folding and dead-code elimination, a lowering pass that turns graph operators into loop-level functions, and operator fusion as a pass that spans both levels. Loop-level functions are scheduled by rules or by search-based autotuning, then compiled through LLVM or by emitting source such as CUDA. A small virtual machine dispatches to the compiled kernels and can be deployed without Python.

**MLIR** is not an ML compiler but infrastructure for building compilers, developed in the LLVM project. Its central idea is the **dialect**: a named set of operations and types at some level of abstraction. A compiler built on MLIR defines dialects for its levels and writes lowerings between them, and the framework supplies the shared machinery. Its documentation leaves low-level code generation such as register allocation to LLVM. **IREE** is one compiler and runtime built on MLIR; its documentation describes it as end-to-end and ahead-of-time, accepting models from JAX, ONNX, PyTorch and TensorFlow.

### On-device runtimes

Phones and embedded devices push the ahead-of-time idea to its limit, because the device may have little memory and no Python. **ExecuTorch** is PyTorch's path: a model is exported with `torch.export`, lowered to a smaller operator set, optionally handed in whole or in part to hardware-specific backends, and serialized to a file that a small C++ runtime executes. Its documentation highlights ahead-of-time memory planning, so the runtime does not allocate dynamically, and linking only the kernels a program uses. **LiteRT**, the successor to TensorFlow Lite, is Google's on-device runtime, with its own file format and converters from PyTorch, TensorFlow and JAX. **Core ML** is Apple's framework for running models across the CPU, GPU and Neural Engine of its devices, with Core ML Tools converting models from PyTorch and TensorFlow.

### Side by side

| Tool | Takes in | Produces | Where it fits |
|---|---|---|---|
| `torch.compile` | A PyTorch function or module, at call time | Guarded compiled code in the running process | Speeding up training or inference without leaving Python |
| `torch.export` | A PyTorch module and example inputs | A saved graph (`ExportedProgram`) | The starting point for deployment without Python |
| ONNX | Models exported from many frameworks | A portable model file | Handing a model from a framework to a runtime |
| ONNX Runtime | An ONNX file | Optimized graph run through execution providers | One runtime across many kinds of hardware |
| TensorRT | A network, usually from ONNX | An engine tuned for one GPU model | Lowest latency inference on NVIDIA GPUs |
| XLA (via JAX or TensorFlow) | A traced graph | Fused native code for CPU or GPU | The compiler behind `jax.jit` |
| Apache TVM | Models from frameworks or ONNX | A compiled module plus a small runtime | Compiling for varied or unusual hardware |
| ExecuTorch, LiteRT, Core ML | An exported or converted model | A model file for an on-device runtime | Phones, embedded and edge devices |

## Compilation and LLM serving

Serving a large language model shows clearly what graph compilation can and cannot do. Generation is an autoregressive loop: run the model on the tokens so far, sample one token, append it, repeat until a stop condition ([Prefill, decode and the KV cache](../inference-serving/prefill-and-decode)). Three features of that loop interact badly with the assumptions of a graph compiler.

**The loop is data-dependent.** How many steps run depends on which tokens are sampled, which is the control flow tracing cannot capture. The practical answer is to compile the *step* and leave the loop, the sampling and the stop check outside as ordinary host code.

**The shapes grow.** Each step appends one token's keys and values to the KV cache, so the sequence dimension of the attention inputs is different on every step. A compiler that specializes on exact shapes would hit a guard failure on every step. Engines avoid this by keeping the tensors a compiled graph sees at fixed sizes (a preallocated cache with a mask marking the filled part, or a cache stored in fixed-size pages as in [PagedAttention and vLLM](../inference-serving/paged-attention-and-vllm)) or by declaring the sequence dimension dynamic. The batch dimension varies too, as requests join and leave under [continuous batching](../inference-serving/batching-and-scheduling).

**The work is mostly large matrix multiplies and weight reads.** A decode step for a big model spends its device time reading weights and multiplying by them, which graph rewrites do not reduce.

What compilation does give in this setting: it fuses the small operations around the big ones: normalizations, activations, residual additions, the arithmetic of positional encodings. It removes the Python and dispatch overhead between kernels. Both matter most where a step is overhead-bound: small models and small batches. And an ahead-of-time engine removes Python from the serving process altogether, as in the engines TensorRT-LLM and llama.cpp described in [Serving frameworks](../inference-serving/serving-frameworks#the-frameworks).

What it does not give: it does not make the weight reads cheaper; that is what [Quantization](../inference-serving/quantization) does, by making the weights smaller, and a compiler or engine builder's part is to select kernels that operate on the quantized format. It does not invent a better attention algorithm. Tiled attention with an online softmax is a restructuring of the computation that no fusion rule derives from a naive graph, so compilers treat attention as a pattern to recognize and replace with a call to a hand-written kernel of the kind discussed in [the roofline chapter](./roofline-model#tiling-why-flashattention-helps) and [Writing kernels with Triton](./triton#when-to-drop-below-pytorch). And it does not schedule requests, manage KV memory or batch, which is the job of the serving engine around the model.

CUDA graphs are easy to confuse with graph compilation. A [CUDA graph](../inference-serving/serving-frameworks#cuda-graphs) records the kernel launches of one step and replays them with a single submission. It removes launch overhead but leaves every kernel exactly as it was: the same kernels, the same temporaries, the same traffic. Graph compilation changes *which* kernels exist. The two compose (PyTorch's documentation describes a `torch.compile` mode that uses CUDA graphs to reduce overhead) and they share a constraint: both want static shapes and no host-side decisions in the captured region.

## When compilation helps, and how to tell

The cost model from the start of the chapter predicts where the gains are. Split a step into launch overhead, time in small operations that a compiler can fuse, and time in large operations that already run in tuned library kernels. A compiler shrinks the first two and leaves the third alone.

```python
def step_time(n_launches, overhead_us, small_ops_us, big_ops_us):
    return n_launches * overhead_us + small_ops_us + big_ops_us

def removable_fraction(before, after):
    return 1 - step_time(*after) / step_time(*before)

# Made-up inputs for two kinds of model. Suppose compiling cuts launches by 10x
# and halves the time in small memory-bound operations, and leaves big operations alone.
many_small_ops = removable_fraction(before=(400, 10, 300, 200), after=(40, 10, 150, 200))
few_big_matmuls = removable_fraction(before=(40, 10, 100, 20_000), after=(4, 10, 50, 20_000))

assert many_small_ops > 0.8          # most of the step was overhead and glue
assert few_big_matmuls < 0.03        # almost all of the step is untouched
```

This is Amdahl's law from [Profiling ML workloads](./profiling#why-the-largest-piece-comes-first-amdahl-s-law) applied to compilers, and it sorts workloads into three groups.

**Benefits most:** models made of many small operations, where the device waits on the host. Small networks, small batches, models with a lot of elementwise glue or custom layers written as compositions of primitives, and scientific code written with tensor operations. Fusion and overhead removal hit everything that is slow about them.

**Benefits least:** models whose time is dominated by a few large matrix multiplies or convolutions at large batch sizes. Those kernels are compute-bound and already near the ceiling the [roofline](./roofline-model#worked-example-matrix-multiplication) allows, so there is little for a compiler to take away. A big transformer training at a large batch size is in this group. Expect a modest gain from fusing what surrounds the matrix multiplies, and measure it.

**May get worse:** code with data-dependent control flow or constantly changing shapes. The compiled regions are small, guards fail often, and compile time is paid again and again.

Finding out which group a model is in takes three steps.

1. **Profile first.** Use the [overhead test](./profiling#test-for-overhead): double the batch and see whether step time follows. If the step is overhead-bound, or the profile shows time spread over many small kernels, compilation is promising. If one large kernel dominates, look elsewhere.
2. **Measure after warm-up.** Run enough calls for every compile to finish, including any triggered by a second or third input shape, before starting the clock. Synchronize before reading it ([Timing GPU code correctly](./profiling#timing-gpu-code-correctly)). Report compile time separately, since it decides whether the break-even point is ever reached.
3. **Check correctness against eager.** Run the compiled and uncompiled model on the same inputs and compare with a tolerance. Use inputs that vary in shape and in content, since a comparison on one input proves nothing about paths that input did not take.

A harness for the third step is short. Applied to the toy compiler, it accepts the guarded JIT across shapes and catches the naive trace as soon as the test inputs include one that takes the other branch.

```python
def matches_eager(fn, compiled, cases, rtol=1e-5, atol=1e-6):
    """True if compiled(*args) agrees with fn(*args) in shape, dtype and value on every case."""
    for args in cases:
        want_out, got = fn(*args), compiled(*args)
        if want_out.shape != got.shape or want_out.dtype != got.dtype:
            return False
        if not np.allclose(got, want_out, rtol=rtol, atol=atol, equal_nan=True):
            return False
    return True

def glue(x, y):
    return relu(x * y + 1.0) / (exp(-x) + 1.0) - y * 0.5

jit_glue = Jit(glue, optimize=optimize)
shapes = [(4,), (4,), (7,), (2, 3), (7,)]
cases = [(f32(*s), f32(*s)) for s in shapes]
assert matches_eager(glue, jit_glue, cases)
assert jit_glue.compiles == 3                    # one compile per distinct shape, then cache hits

naive = lambda x: run(g_branch, x)[0]            # the unguarded trace from earlier
assert matches_eager(double_or_shift, naive, [(positive,)])                  # looks fine...
assert not matches_eager(double_or_shift, naive, [(positive,), (negative,)]) # ...until tested properly
```

The tolerance is necessary. A correct compiler can legitimately produce results that differ from eager execution in the last bits, for reasons the next section explains. An exact comparison would flag every compiled model as broken, and a tolerance that is too loose would miss real bugs. Choose it from the precision in use ([Mixed precision and numerics](./mixed-precision)), and check a downstream metric as well as raw outputs.

## Debugging compiled models

### Why results differ

Floating-point arithmetic is not associative, and compilers reorder it. Three mechanisms account for most small differences between a compiled model and its eager original.

**Reassociation.** A fused or vectorized reduction adds elements in a different order from a sequential one. The mathematical sum is the same; the rounded sum is not.

```python
big, one = np.float32(1e8), np.float32(1.0)
assert (big + one) - big == 0.0        # the 1 is lost: float32 spacing near 1e8 is 8
assert (big - big) + one == 1.0        # the same three numbers in another order
```

**Fused multiply-add.** Many processors have an instruction that computes $a \cdot b + c$ with a single rounding at the end, where separate multiply and add instructions round twice. A code generator that sees a multiply feeding an add inside one kernel may use it. The fused result is the more accurate one, and it is different from what eager execution computed. The example emulates the single rounding by doing the arithmetic in float64, where these particular values are exact, and rounding once.

```python
a = np.float32(1 + 2**-12)
c = np.float32(-(1 + 2**-11))
two_roundings = np.float32(a * a) + c                              # multiply, round, add, round
one_rounding = np.float32(np.float64(a) * np.float64(a) + np.float64(c))

assert two_roundings == 0.0
assert one_rounding == np.float32(2**-24)    # the exact answer, which the separate ops lost
```

**Different kernels.** A compiled model may use another implementation of the same operation: a different algorithm for a convolution, a different approximation inside an exponential, a narrower precision chosen for speed.

These differences are tiny per operation and usually harmless. They can be amplified by a long chain of layers, by a subtraction of nearly equal numbers, or by an `argmax` or sampling step that turns a difference in the last bit into a different token. In training, a compiled run and an eager run drift apart over many steps even from the same seed, and neither is wrong. If a comparison exceeds a sensible tolerance, the cause is usually one of the fragile spots in [Mixed precision and numerics](./mixed-precision#numerically-fragile-spots) being made worse, or a real bug.

### Falling back and bisecting

The debugging method for compiled models is always the same: turn compilation off piece by piece until the problem disappears, and the last piece you turned off contains it.

- **Fall back to eager.** Run without the compiler. If the bug remains, it is in the model, not the compiler. This is the main reason to keep the eager path working and tested.
- **Bisect the stages.** Capture only, then capture plus graph passes, then full code generation. PyTorch's documentation recommends exactly this ladder for `torch.compile`, by switching to backends that stop after capture or after graph preparation.
- **Bisect the model.** Compile half the model and run the rest eagerly, then narrow down.
- **Bisect the passes.** With a list of passes, binary search for the first one after which outputs disagree.

The last is easy to demonstrate. Add one unsafe pass to the pipeline, the "multiplying by zero gives zero" rule that the simplification section warned about, and give the model an input on which it matters.

```python
def unsafe_mul_zero(graph):
    """Wrong on purpose: x * 0 is not 0 when x is infinite or NaN."""
    def visit(new, node, ins):
        if node.op == "mul" and is_const(new, ins[1], 0):
            return new.emit("const", value=np.zeros(node.shape, node.dtype))
        return copy_node(new, node, ins)
    return rebuild(graph, visit)

def first_bad_pass(graph, passes, inputs, agrees):
    """Binary search for the pass after which the output stops agreeing. O(log n) pipeline runs."""
    good, bad = 0, len(passes)             # the first `good` passes are fine; the first `bad` are not
    while bad - good > 1:
        mid = (good + bad) // 2
        if agrees(run(optimize(graph, passes[:mid]), *inputs)[0]):
            good = mid
        else:
            bad = mid
    return passes[bad - 1].__name__

def masked(x, y):
    return relu(x) + exp(y) * 0.0 + 1.0

xm, ym = np.float32([1, -2, 3]), np.float32([0, 1000, 2])     # exp(1000) overflows to infinity
suspect = [fold_constants, simplify, unsafe_mul_zero, eliminate_common, eliminate_dead,
           fuse_elementwise]
with np.errstate(over="ignore", invalid="ignore"):
    reference = masked(xm, ym)                                 # eager: inf * 0 = nan
    g_masked = trace(masked, xm, ym, symbolic=True)
    compiled_out = run(optimize(g_masked, suspect), xm, ym)[0]

    def agrees(out):
        return np.allclose(out, reference, equal_nan=True)

    assert np.isnan(reference[1]) and compiled_out[1] == 1.0   # the compiled model hid the nan
    assert agrees(run(g_masked, xm, ym)[0])                    # unoptimized graph is fine
    assert first_bad_pass(g_masked, suspect, (xm, ym), agrees) == "unsafe_mul_zero"
```

The compiled model here is not just different, it looks *better*: it returns a finite number where the original returned NaN. An optimization that hides an overflow is still a bug, because the overflow was telling you something. The bisection also needed an input that triggers the problem. On ordinary inputs the unsafe pass is invisible, which is why the comparison harness has to include extreme values.

## Common traps

- **Trusting a trace that was checked on one input.** A traced graph is correct for inputs that take the same Python path as the example. Branches, loop counts and Python-side arithmetic on shapes are frozen without any warning.
- **Benchmarking the first call.** It includes capture, optimization and code generation, and sometimes autotuning. Warm up with every input shape you will measure, then time.
- **Feeding a compiler a new shape every call.** Variable sequence lengths with shape-specialized compilation mean compiling forever. Declare the dimension dynamic, or pad to a few bucket sizes.
- **Expecting a speedup on a matmul-dominated model.** If the profile shows a few large library kernels, the compiler has little to remove.
- **Not noticing graph breaks.** A function split into many small compiled regions with Python between them runs correctly and gains almost nothing. Check how many regions were produced.
- **Comparing compiled and eager outputs with exact equality.** Reordered sums and fused multiply-adds change the last bits. Use a tolerance chosen for the dtype.
- **Comparing only on well-behaved inputs.** Include extreme values, several shapes and both sides of every data-dependent decision.
- **Treating an ahead-of-time artifact as portable.** An engine tuned by timing kernels on one device is generally tied to that device and to the compiler version that built it. Rebuild in the deployment environment.
- **Deleting the eager path.** It is the reference implementation, the fallback and the only practical debugging tool.

## Explain it simply

Imagine cooking from a recipe by phoning the author for each step. "Chop the onion." You chop, put the onion in a bowl, call back. "Now fry it." You get the bowl out again. Every step is done well, but most of your time goes into phone calls and into putting things down and picking them up. That is eager execution: the framework hears one instruction at a time and cannot plan.

A compiler reads the whole recipe first. It skips the garnish the recipe prepares but never uses, measures the spice mix once before you start, and sees that three steps can happen in the same pan without anything going back into a bowl. It works out that you need three bowls, not twelve, because most are free again by the time the next is needed. Then it rewrites the recipe for your particular kitchen.

Getting the whole recipe in advance is the hard part. One way is to watch you cook the dish once and take notes. But if the recipe said "if the sauce is too thick, add water" and it was not too thick that day, the notes never mention water. So careful compilers write their assumptions next to the notes ("for four people, in this pan") and check them every time. And none of this helps much if the dish is a roast that spends three hours in the oven: planning only speeds up the parts that were busywork.

## Practice questions

1. A function contains `if x.mean() > 0.5:`. What happens to this branch under concrete tracing, under symbolic tracing, and under guard-based bytecode capture that supports graph breaks?
2. A function is traced with an example of shape `(4,)` and computes `x.sum() / x.shape[0]`. The resulting graph is later run on an input of shape `(10,)`. What does it compute, and what mechanism would prevent the error?
3. What is a guard? Give two properties of an argument that a guard typically checks, and explain what a recompilation limit protects against.
4. For `y = exp(a * x + b)` on large tensors, count the kernel launches, the temporaries and the tensors of memory traffic before and after elementwise fusion.
5. Why is replacing `x * 0` with `0` not a safe rewrite for floating-point tensors? Name one other rewrite that changes results.
6. A graph is a straight chain of 10 elementwise operations on tensors of one size, and only the last result is an output. How many buffers does the liveness-based planner in this chapter allocate, and why not one?
7. A compile takes 90 seconds and reduces a training step from 250 ms to 235 ms. After how many steps has it paid for itself? What changes if the model sees a new sequence length every step?
8. Explain the difference between what a CUDA graph does and what a graph compiler does for a decode step. Why can they be combined?
9. A team compiles a large transformer training at a large batch size and sees almost no change in step time. Give the most likely explanation and the measurement that would confirm it.
10. A compiled model returns slightly different logits from the eager model. Describe how you would decide whether this is expected, and how you would locate the cause if it is not.

::: details Answers
1. Concrete tracing evaluates the comparison on the example input, takes one path, and records only that path, with no error. Symbolic tracing has no value to compare, so it raises an error. Guard-based bytecode capture sees the branch, cannot put it in a graph, and breaks the graph there: the code before is compiled, Python evaluates the branch on the real data each call, and capture resumes on whichever side is taken.
2. It divides the sum by 4, because `x.shape[0]` was a Python integer at trace time and became a constant, so the result is 2.5 times the true mean. A guard on the input shape, or a symbolic dimension so the division uses the run-time length, prevents it.
3. A runtime check that the assumptions under which a graph was compiled still hold for the current call. Typical checks: the shape and dtype of a tensor argument (also its device), and the exact value or type of a Python argument. The limit stops a function whose guards fail on every call from compiling on every call, which would be much slower than running it eagerly.
4. Before: 3 launches (mul, add, exp), 2 temporaries, and $3 + 3 + 2 = 8$ tensors of traffic. After: 1 launch, 0 temporaries, 4 tensors (read `a`, `x`, `b`, write `y`).
5. If an element of `x` is infinite or NaN, IEEE arithmetic gives NaN for the product, so the rewrite changes the result and can hide an overflow. Other examples: reassociating a sum, replacing `x / c` with `x * (1 / c)`, or contracting a multiply and an add into a fused multiply-add.
6. Two. Each operation's output buffer is chosen while its input is still being read, so input and output must differ. After the operation, the input's buffer is free and is reused by the next output, so the chain alternates between two buffers. One buffer would require every kernel to work in place.
7. Each step saves 15 ms, so $90 / 0.015 = 6{,}000$ steps. If every step presents a new shape and the compiler specializes on shape, every step triggers a compile (until a limit forces a fallback), so it never pays off. The sequence dimension should be dynamic or padded to a few sizes.
8. A CUDA graph records the kernel launches of a step and replays them with one submission, removing host-side launch overhead but running the same kernels with the same temporaries. A graph compiler changes the kernels themselves by fusing operations. They address different costs, so fused kernels can be replayed through a CUDA graph. Both need static shapes in the captured region.
9. The step is dominated by large matrix multiplies that already run in tuned library kernels, so there is little overhead or elementwise glue to remove. Confirm with a profile showing most time in a few large kernels, or with the batch-doubling test.
10. Compare against eager with a tolerance appropriate to the dtype, on inputs with varied shapes and extreme values, and check a downstream metric. Rounding-level differences are expected from reordered and fused arithmetic. If they exceed that, bisect: capture only, then graph passes, then code generation, and compile parts of the model separately until the smallest failing piece is found.
:::

## Further reading

- PyTorch documentation, [torch.compile](https://docs.pytorch.org/docs/stable/generated/torch.compile.html). The API reference: backends, modes, the dynamic-shape setting and the recompile limit.
- PyTorch documentation, [Dynamo core concepts](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/compile/programming_model.dynamo_core_concepts.html). Bytecode capture, guards, graph breaks and recompilation, with examples.
- PyTorch documentation, [torch.compile frequently asked questions](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_faq.html). Why a model may not get faster, numerical differences, and the backend ladder for isolating failures.
- PyTorch documentation, [torch.export](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/export.html). Ahead-of-time capture, dynamic shapes, control-flow operators and how export differs from `torch.compile` and TorchScript.
- JAX documentation, [Just-in-time compilation](https://docs.jax.dev/en/latest/jit-compilation.html) and [Tracing](https://docs.jax.dev/en/latest/tracing.html). The clearest short account of tracing with shape-and-dtype stand-ins and its consequences.
- OpenXLA, [XLA architecture](https://openxla.org/xla/architecture) and [XLA in TensorFlow](https://openxla.org/xla/tf2xla). The compiler's goals and pipeline, with the fusion example.
- ONNX documentation, [ONNX concepts](https://onnx.ai/onnx/intro/concepts.html). The graph format, operators, opsets and control-flow operators.
- ONNX Runtime documentation, [Architecture](https://onnxruntime.ai/docs/reference/high-level-design.html) and [Graph optimizations](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html). Partitioning among execution providers and the optimization levels.
- NVIDIA TensorRT documentation, [How TensorRT works](https://docs.nvidia.com/deeplearning/tensorrt/11.4.1/architecture/how-trt-works.html) and [Optimizing TensorRT performance](https://docs.nvidia.com/deeplearning/tensorrt/11.4.1/performance/optimization.html). The build and run phases, kernel selection by timing, fusion and engine compatibility.
- Apache TVM documentation, [Design and architecture](https://tvm.apache.org/docs/arch/index.html). The two-level IR, cross-level passes, scheduling and the runtime (Apache 2.0 license).
- LLVM project, [MLIR](https://mlir.llvm.org/) and its [glossary](https://mlir.llvm.org/getting_started/Glossary/). Dialects, lowering and what the infrastructure is for.
- [IREE](https://iree.dev/). An end-to-end compiler and runtime built on MLIR.
- ExecuTorch documentation, [Architecture and components](https://docs.pytorch.org/executorch/1.4/getting-started-architecture.html). Export, backend delegation, ahead-of-time memory planning and the on-device runtime.
- Google AI Edge, [LiteRT overview](https://developers.google.com/edge/litert/overview), and Apple, [What is Core ML Tools?](https://apple.github.io/coremltools/docs-guides/source/overview-coremltools.html).
