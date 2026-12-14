---
title: "The Model Context Protocol"
description: "What MCP is and why it exists: hosts, clients and servers, JSON-RPC messages, tools, resources and prompts, transports, authorization and security."
seoTitle: "The Model Context Protocol (MCP) explained"
reviewed: "2026-12-12"
---

# The Model Context Protocol

The **Model Context Protocol (MCP)** is an open standard for connecting AI applications to tools and data. A host application runs MCP clients that talk to MCP servers, and each server offers tools, resources and prompts over JSON-RPC, so one integration works with any compatible assistant.

## Where this fits

[Tool use and agent loops](./tool-use-and-agent-loops) showed that a tool is three things: a name, a description and an input schema, plus a function that your code runs when the model asks. In that chapter the tools lived inside the agent's own program. That works for one application. It does not scale to an ecosystem.

The **Model Context Protocol (MCP)** is an open standard for the connection between an AI application and the things it wants to use: tools, data and reusable prompts. It was introduced by Anthropic in November 2024 and is now developed in the open with a published specification. This chapter explains the problem it solves, how its pieces fit together, what a conversation on the wire looks like, and where its security boundaries are.

A note on dates. MCP is versioned by date and has changed substantially between revisions. This chapter describes the revision dated **2026-07-28**, and it points out what differed in earlier revisions, because servers and tutorials written for those are still everywhere. Check the specification for the current state before you build.

## The problem: M times N integrations

Suppose there are $M$ AI applications (a chat app, an IDE assistant, a command-line agent) and $N$ systems they would like to reach (a Git host, a database, a calendar, a file system). Without a standard, each pair needs its own glue code. The calendar integration written for one chat app does not work in the IDE. That is $M \times N$ integrations, each maintained separately.

With a shared protocol, each application implements the client side once and each system exposes one server. Any client can talk to any server. The count drops to $M + N$.

<figure>
<svg viewBox="0 0 440 190" width="440" role="img" aria-label="Left: three applications each connected directly to three systems, nine connections. Right: three applications and three systems each connected once to a shared protocol in the middle, six connections.">
  <g fill="none" stroke="currentColor" stroke-width="1.2">
    <rect x="10" y="30" width="54" height="26" rx="4"/><rect x="10" y="80" width="54" height="26" rx="4"/><rect x="10" y="130" width="54" height="26" rx="4"/>
    <rect x="130" y="30" width="54" height="26" rx="4"/><rect x="130" y="80" width="54" height="26" rx="4"/><rect x="130" y="130" width="54" height="26" rx="4"/>
    <path d="M64 43 L130 43 M64 43 L130 93 M64 43 L130 143 M64 93 L130 43 M64 93 L130 93 M64 93 L130 143 M64 143 L130 43 M64 143 L130 93 M64 143 L130 143"/>
    <rect x="250" y="30" width="54" height="26" rx="4"/><rect x="250" y="80" width="54" height="26" rx="4"/><rect x="250" y="130" width="54" height="26" rx="4"/>
    <rect x="376" y="30" width="54" height="26" rx="4"/><rect x="376" y="80" width="54" height="26" rx="4"/><rect x="376" y="130" width="54" height="26" rx="4"/>
    <rect x="322" y="26" width="36" height="134" rx="5"/>
    <path d="M304 43 H322 M304 93 H322 M304 143 H322 M358 43 H376 M358 93 H376 M358 143 H376"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="37" y="47">App 1</text><text x="37" y="97">App 2</text><text x="37" y="147">App 3</text>
    <text x="157" y="47">Git</text><text x="157" y="97">DB</text><text x="157" y="147">Files</text>
    <text x="277" y="47">App 1</text><text x="277" y="97">App 2</text><text x="277" y="147">App 3</text>
    <text x="403" y="47">Git</text><text x="403" y="97">DB</text><text x="403" y="147">Files</text>
    <text x="340" y="98">MCP</text>
    <text x="97" y="182">3 × 3 = 9 integrations</text><text x="340" y="182">3 + 3 = 6 implementations</text>
  </g>
</svg>
<figcaption>A shared protocol turns a multiplication into an addition.</figcaption>
</figure>

The specification itself points to the precedent: the Language Server Protocol did the same thing for editors and programming languages. A familiar hardware analogy is USB. Before it, every device had its own connector.

Notice what MCP is **not**. It is not a model feature, and the model never sees it. The model still just reads tool descriptions in its prompt and writes tool calls, exactly as before. MCP sits between the agent's program and the outside world and standardizes how that program discovers tools and invokes them.

## Architecture: hosts, clients and servers

MCP names three roles.

| Role | What it is | Responsibilities |
|---|---|---|
| Host | The AI application the user runs | Owns the model and the conversation, creates clients, enforces permissions and consent, decides what reaches the model |
| Client | A connector inside the host | Speaks the protocol to exactly one server |
| Server | A program that exposes capabilities | Offers tools, resources and prompts. Can be a local process or a remote service |

<figure>
<svg viewBox="0 0 440 220" width="440" role="img" aria-label="A host application contains the model, the agent loop and three clients. Each client connects to exactly one server: a local files server over stdio, a local database server over stdio, and a remote API server over HTTP.">
  <defs><marker id="mc-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="14" width="220" height="192" rx="8" stroke-dasharray="6 4"/>
    <rect x="26" y="84" width="96" height="52" rx="5"/>
    <rect x="146" y="40" width="70" height="30" rx="4"/><rect x="146" y="95" width="70" height="30" rx="4"/><rect x="146" y="150" width="70" height="30" rx="4"/>
    <rect x="320" y="40" width="108" height="30" rx="4"/><rect x="320" y="95" width="108" height="30" rx="4"/><rect x="320" y="150" width="108" height="30" rx="4"/>
    <path d="M216 55 H318" marker-end="url(#mc-arr)"/><path d="M216 110 H318" marker-end="url(#mc-arr)"/><path d="M216 165 H318" marker-end="url(#mc-arr)"/>
    <path d="M122 100 L146 60 M122 110 H146 M122 120 L146 160"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="120" y="32">Host application</text>
    <text x="74" y="106">Model and</text><text x="74" y="123">agent loop</text>
    <text x="181" y="60">Client</text><text x="181" y="115">Client</text><text x="181" y="170">Client</text>
    <text x="374" y="60">Files server</text><text x="374" y="115">Database server</text><text x="374" y="170">Remote API server</text>
    <g font-size="12"><text x="268" y="49">stdio</text><text x="268" y="104">stdio</text><text x="268" y="159">HTTP</text></g>
  </g>
</svg>
<figcaption>One host, one client per server. Servers cannot see each other or the conversation.</figcaption>
</figure>

Two design principles from the specification explain this shape.

- **Servers should be easy to build.** The hard parts, such as running the model, managing the conversation and asking the user for consent, belong to the host. A server only has to describe what it offers and respond to requests.
- **Servers are isolated.** A server does not get the whole conversation and cannot see other servers. The host decides what information each server receives. One client per server makes that boundary concrete.

## The wire format: JSON-RPC

All MCP messages are [JSON-RPC 2.0](https://www.jsonrpc.org/specification), a minimal convention for remote procedure calls in JSON. There are three kinds of message.

| Kind | Has an `id`? | Meaning |
|---|---|---|
| Request | Yes | "Run this method with these parameters and reply." |
| Response | Yes, the same one | The `result` of a request, or an `error` |
| Notification | No | A one-way message. No reply is sent |

The `id` is how a reply is matched to its request, so several requests can be in flight at once.

### Stateless requests

In the 2026-07-28 revision, MCP is a **stateless** protocol: each request carries everything needed to process it. In particular, every request includes a `_meta` object stating the protocol version it speaks and the capabilities the client supports. A server must not assume anything from earlier requests on the same connection.

This is a deliberate reversal of earlier revisions, which opened each connection with an `initialize` handshake and kept a session. Statelessness makes servers easier to run at scale: any replica behind a load balancer can answer any request. The cost is a little repeated metadata per request, and that servers needing state across calls must manage it explicitly (covered below).

A server must also implement `server/discover`, which reports the protocol versions and capabilities it supports. Calling it first is optional. A client may simply send a request and, if the server does not support that version, read the list of supported versions from the error.

## What servers offer

A server can expose three kinds of thing. The distinction that matters is **who decides to use each one**.

| Primitive | Controlled by | What it is | Example |
|---|---|---|---|
| Tools | The model | Functions the model may call | Run a query, create an issue |
| Resources | The application | Data the host can attach as context, addressed by URI | A file's contents, a database schema |
| Prompts | The user | Reusable message templates the user picks | A slash command such as "review this pull request" |

### Tools

Tools are the primitive from the previous chapter, standardized. A client discovers them with `tools/list` and invokes one with `tools/call`. A tool definition has a `name`, a `description`, an `inputSchema` in JSON Schema and optionally an `outputSchema`.

Request (the required `_meta` is shown once here and omitted afterwards):

```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "method": "tools/call",
  "params": {
    "name": "get_weather",
    "arguments": { "location": "New York" },
    "_meta": {
      "io.modelcontextprotocol/protocolVersion": "2026-07-28",
      "io.modelcontextprotocol/clientCapabilities": {}
    }
  }
}
```

Response:

```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "result": {
    "resultType": "complete",
    "content": [{ "type": "text", "text": "72°F, partly cloudy" }],
    "isError": false
  }
}
```

The result's `content` is a list of blocks (text, images, audio, links to resources). A tool with an output schema can also return `structuredContent`, machine-readable JSON that matches the schema.

**Two kinds of error.** This distinction is worth understanding because it follows directly from the idea that [errors are observations](./tool-use-and-agent-loops).

- A **protocol error** means the request itself was wrong: an unknown tool or a malformed message. It comes back as a JSON-RPC `error`. The model usually cannot fix these.
- A **tool execution error** means the tool ran and failed: an invalid date, an API that refused. It comes back as a normal result with `isError: true` and a message. The specification says clients should pass these to the model so it can correct itself and retry.

### Resources

A resource is a piece of data identified by a URI, such as `file:///project/README.md`. The client lists them with `resources/list` and fetches one with `resources/read`. Resources are **application-controlled**: the host, or the user through the host's interface, chooses which to put in the model's context. They are for reading, not for causing effects.

### Prompts

A prompt is a named template that produces messages, optionally with arguments. The client lists them with `prompts/list` and expands one with `prompts/get`. Prompts are **user-controlled**: they typically surface as commands the user explicitly picks.

### Why three primitives and not just tools

Everything could be forced into tools. A `read_file` tool can stand in for a resource. Keeping them apart encodes intent and risk. A tool call is the model acting on its own initiative, possibly with side effects, so it deserves scrutiny. A resource is passive data that the application chose to include. A prompt is something the user asked for by name. A host can apply different consent rules to each.

## What servers can ask of clients

Sometimes a server needs something back in the middle of handling a request, most commonly more information from the user. **Elicitation** is the feature for this: the server asks the host to collect input from the user, for example a missing field or a confirmation.

In the 2026-07-28 revision a server does not send its own request to do this. It replies to the original request with a result whose `resultType` is `"input_required"`, listing what it needs. The client gathers the input and **retries** the original request with the answers attached. The specification calls this pattern multi round-trip requests. It keeps every exchange a plain request and response, which is what statelessness needs.

Two older client features, **sampling** (a server asking the host's model to generate text) and **roots** (the client telling a server which directories it may use), are marked deprecated in this revision. You will still meet them in existing servers.

## A toy server you can run

The code below is a miniature MCP-style server: a function that takes one JSON-RPC message and returns one. It is not a compliant implementation. It skips transports, most validation and most of the specification. Its purpose is to make the message flow concrete, including version checking and the two kinds of error.

```python
import json

PROTOCOL_VERSION = "2026-07-28"
VERSION_KEY = "io.modelcontextprotocol/protocolVersion"


def add(a, b):
    return a + b


def divide(a, b):
    if b == 0:
        raise ValueError("cannot divide by zero. Choose a non-zero b.")
    return a / b


_NUMBER_PAIR = {"type": "object",
                "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                "required": ["a", "b"]}

SERVER_TOOLS = {
    "add": {"description": "Add two numbers.", "inputSchema": _NUMBER_PAIR, "fn": add},
    "divide": {"description": "Divide a by b.", "inputSchema": _NUMBER_PAIR, "fn": divide},
}


def rpc_result(request_id, result):
    return {"jsonrpc": "2.0", "id": request_id, "result": {"resultType": "complete", **result}}


def rpc_error(request_id, code, message, data=None):
    error = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": request_id, "error": error}


def handle_message(raw):
    """Handle ONE message with no memory of earlier ones: the server is stateless."""
    request = json.loads(raw)
    request_id, method = request.get("id"), request.get("method")
    params = request.get("params", {})

    # Every request states its own protocol version.
    version = params.get("_meta", {}).get(VERSION_KEY)
    if version is None:
        return rpc_error(request_id, -32602, "Invalid params: missing protocol version")
    if version != PROTOCOL_VERSION:
        return rpc_error(request_id, -32022, "Unsupported protocol version",
                         {"supported": [PROTOCOL_VERSION], "requested": version})

    if method == "server/discover":
        return rpc_result(request_id, {"supportedVersions": [PROTOCOL_VERSION],
                                       "capabilities": {"tools": {}}})

    if method == "tools/list":
        tools = [{"name": name, "description": t["description"], "inputSchema": t["inputSchema"]}
                 for name, t in sorted(SERVER_TOOLS.items())]          # deterministic order
        return rpc_result(request_id, {"tools": tools})

    if method == "tools/call":
        tool = SERVER_TOOLS.get(params.get("name"))
        if tool is None:                                               # protocol error
            return rpc_error(request_id, -32602, f"Unknown tool: {params.get('name')}")
        try:
            value = tool["fn"](**params.get("arguments", {}))
        except Exception as exc:                                       # tool execution error
            return rpc_result(request_id, {"content": [{"type": "text", "text": str(exc)}],
                                           "isError": True})
        return rpc_result(request_id, {"content": [{"type": "text", "text": json.dumps(value)}],
                                       "structuredContent": value, "isError": False})

    return rpc_error(request_id, -32601, f"Method not found: {method}")


def client_request(request_id, method, version=PROTOCOL_VERSION, **params):
    """What a client does: build a message, 'send' it, parse the reply."""
    params["_meta"] = {VERSION_KEY: version, "io.modelcontextprotocol/clientCapabilities": {}}
    message = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
    return handle_message(json.dumps(message))


def test_discovery_and_tool_listing():
    discovered = client_request(1, "server/discover")
    assert discovered["result"]["supportedVersions"] == ["2026-07-28"]

    listed = client_request(2, "tools/list")
    assert [t["name"] for t in listed["result"]["tools"]] == ["add", "divide"]
    assert listed["id"] == 2                                  # replies are matched to requests by id


def test_tool_call_and_the_two_kinds_of_error():
    ok = client_request(3, "tools/call", name="add", arguments={"a": 2, "b": 3})
    assert ok["result"]["structuredContent"] == 5 and ok["result"]["isError"] is False

    # Tool execution error: a normal RESULT with isError true, for the model to read and fix.
    failed = client_request(4, "tools/call", name="divide", arguments={"a": 1, "b": 0})
    assert "error" not in failed
    assert failed["result"]["isError"] is True
    assert "non-zero" in failed["result"]["content"][0]["text"]

    # Protocol error: a JSON-RPC ERROR. The request itself was wrong.
    unknown = client_request(5, "tools/call", name="multiply", arguments={})
    assert unknown["error"]["code"] == -32602


def test_version_is_checked_on_every_request():
    old = client_request(6, "tools/list", version="2025-03-26")
    assert old["error"]["code"] == -32022
    assert old["error"]["data"]["supported"] == ["2026-07-28"]
```

Connecting this to the previous chapter is one step. A host calls `tools/list` on each of its servers, merges the tool definitions into the list it gives the model, and when the model emits a tool call, routes it to the right server with `tools/call`. The model cannot tell that the tool lives in another process.

## State without sessions

If the protocol keeps no session, how does a server offer something inherently stateful, such as a shopping basket or an open browser page?

The specification's guidance is an **explicit handle**. A creation tool returns an identifier, and later tool calls take that identifier as an ordinary argument:

```text
tools/call  create_basket {}                          ->  { "basket_id": "bsk_a1b2c3" }
tools/call  add_item { "basket_id": "bsk_a1b2c3", "sku": "..." }
```

The model carries the handle forward in its context, the same way it carries any other fact. The trade-off is that state becomes visible and explicit, which is good for debugging and scaling, but the handle is now a value that could be guessed or leaked. A server must check on every call that the caller is authorized for that handle, and must not treat possession of the handle as proof of identity.

## Transports

The protocol defines how messages look. A **transport** defines how they travel. There are two standard ones.

| | stdio | Streamable HTTP |
|---|---|---|
| Where the server runs | A subprocess started by the client, on the same machine | An independent service, local or remote |
| How messages move | One JSON message per line on standard input and output | Each client message is an HTTP POST to a single endpoint |
| Server replies | Lines on standard output | A single JSON body, or a stream of server-sent events ending with the response |
| Typical use | Local tools: files, Git, a local database | Hosted services shared by many users |
| Credentials | From the environment | OAuth-based authorization |

Rules worth knowing for stdio: messages must not contain embedded newlines, and the server must write nothing but protocol messages to standard output. Logging goes to standard error. A stray `print` in a stdio server corrupts the stream, which is the most common first bug when writing one.

For HTTP, the 2026-07-28 revision mirrors the method name and the tool or resource name into HTTP headers (`Mcp-Method`, `Mcp-Name`) alongside `MCP-Protocol-Version`, so that load balancers and gateways can route and filter without parsing the body.

An older transport, HTTP with server-sent events from the first revision, is deprecated.

## Authorization

Authorization is optional and applies to HTTP transports. When used, it is built on **OAuth 2.1**. The roles map cleanly:

- The MCP server is an OAuth **resource server**: it accepts access tokens.
- The MCP client is an OAuth **client**: it obtains tokens on the user's behalf.
- A separate **authorization server** signs the user in and issues tokens.

The flow in outline: the client calls the server without a token and gets a `401` pointing to the server's metadata. From that it discovers the authorization server, sends the user through a browser sign-in with PKCE, receives a token and retries with `Authorization: Bearer ...`.

Two rules in the specification are easy to state and important to remember.

- **Audience binding.** A client must say which server a token is for, and a server must accept only tokens issued for itself.
- **No token passthrough.** A server must not accept a token meant for some other service and forward it downstream. Doing so lets a token be replayed against services that never agreed to trust this server, and destroys the audit trail.

## Security

The specification is blunt about the risk: tools are a path to arbitrary code execution and data access, and the protocol itself cannot enforce safe use. Safety is the host's job. Its stated principles are user consent and control, data privacy and tool safety, with a human able to deny tool invocations.

The main threats, each of which is a specific instance of the ideas in [Evaluating agents, safety and prompt injection](./evaluation-and-safety):

| Threat | What happens | Defense |
|---|---|---|
| Malicious or compromised server | A local server is a program running with your privileges | Install only servers you trust. Show the exact command before running. Sandbox |
| Untrusted tool descriptions | A description is text the model reads, so it can carry hidden instructions | The specification says to treat descriptions and annotations as untrusted unless the server is trusted. Review them, and re-review if they change |
| Injection through tool results | Data returned by a tool contains text that tries to redirect the model | Treat results as data, limit what the agent can do after reading them |
| Confused deputy and token misuse | A proxy server is tricked into using its authority for an attacker | Per-client consent, exact redirect matching, audience-bound tokens |
| Stolen or guessed state handles | Someone else's handle is used to reach their state | Bind handles to the authenticated user, use unguessable values, expire them |
| Local server reachable from a web page | A site in the user's browser talks to a server on localhost | Validate the `Origin` header, bind to localhost, require authentication, prefer stdio |
| Too many servers together | One server supplies private data, another supplies untrusted text, a third can send data out | Think about the combination, not each server alone |

The last row deserves emphasis. Servers are isolated from each other at the protocol level, but they all feed the same model context. Connecting a server is a decision about the whole system's exposure.

## Costs and trade-offs

- **Context cost.** Every connected server's tool definitions go into the prompt on every request. Many servers with many tools can consume a large share of the context before the user types anything, and a long menu makes tool choice less reliable. Connect what the task needs. The specification asks servers to return tools in a deterministic order partly so that [prompt caching](../llms/inference) keeps working.
- **A protocol is not a design.** MCP standardizes the plumbing. It does not make a poorly described tool good. Everything about tool design from the previous chapter still applies.
- **Wrapping an API one-to-one is usually wrong.** An API built for programmers has many small endpoints. A model does better with fewer tools shaped around tasks, returning concise results.
- **When not to use it.** If a tool is used by one application and lives in the same codebase, a plain function is simpler. MCP earns its keep when a capability should be reusable across applications, or run as a separate process or service.
- **It moves.** The protocol has changed its handshake, transports and feature set between revisions. Pin versions and read the changelog.

## Common misconceptions

- **"MCP is a model capability."** It is a protocol between programs. The model only ever sees tool descriptions and results in its context.
- **"MCP replaces function calling."** It sits underneath. Function calling is how the model asks for a tool. MCP is how the host finds tools and carries out the request.
- **"A client connects to many servers."** A host does. Each client talks to exactly one server.
- **"Servers can read my conversation."** A server receives only what the host sends in each request.
- **"MCP makes tools safe."** It defines messages. Consent, sandboxing and permission checks are the host's responsibility.
- **"Resources and tools are the same thing."** Tools are invoked by the model and may have effects. Resources are data the application chooses to attach.
- **"An MCP connection is a session."** In the current revision every request stands alone. That was different before 2026-07-28.
- **"Tool descriptions come from the server, so they are trustworthy."** They are text written by whoever controls the server, and the model reads them as part of its prompt.

## Explain it simply

Think about wall sockets. A lamp maker does not need to know which power company you use, and the power company does not need to know what you plug in. They both agree on the shape of the socket, and everything works with everything.

MCP is a socket for AI assistants. On one side are assistant apps. On the other are the things an assistant might use: your files, your calendar, a company database. Before the standard, every app needed a custom adapter for every one of those. Now someone writes one small program, called a server, that says "here is what I can do and how to ask", and any assistant that speaks the standard can use it.

Inside the app there is a manager, the host, who holds the actual conversation and decides what each plugged-in server is allowed to see and do. The servers are like outside contractors: each gets asked specific questions through its own phone line and never hears the rest of the conversation or meets the other contractors.

A standard plug makes connecting easy. It does not make every appliance safe. You still have to decide which things you trust enough to plug in.

## Practice questions

1. What problem does MCP solve, and why is it described as turning $M \times N$ into $M + N$?
2. Define host, client and server. How many servers does one client talk to?
3. What are the three kinds of JSON-RPC message, and how is a response matched to its request?
4. Name the three server primitives and say who controls each.
5. What is the difference between a protocol error and a tool execution error, and why are they reported differently?
6. What does it mean that MCP (as of the 2026-07-28 revision) is stateless? How does a server provide stateful behavior anyway?
7. Compare the stdio and Streamable HTTP transports. What must a stdio server never do?
8. In MCP authorization, what OAuth role does the MCP server play, and what is token passthrough?
9. Why should tool descriptions be treated as untrusted?
10. What does connecting many MCP servers cost, even if each is trustworthy?

::: details Answers
1. Connecting AI applications to external tools and data without custom glue for each pair. With $M$ applications and $N$ systems, pairwise integration needs $M \times N$ connectors. With a shared protocol each application implements a client once and each system a server once, $M + N$.
2. The host is the AI application: it owns the model and conversation and enforces consent. A client is a connector inside the host. A server exposes tools, resources and prompts. Each client talks to exactly one server. A host runs many clients.
3. Requests, responses and notifications. Requests carry an `id`, the response carries the same `id`, and notifications have none and get no reply.
4. Tools are model-controlled functions. Resources are application-controlled data addressed by URI. Prompts are user-controlled templates.
5. A protocol error means the request was invalid, such as an unknown tool, and is returned as a JSON-RPC error. A tool execution error means the tool ran and failed, and is returned as a normal result with `isError: true`, because the model can read the message and correct its next call.
6. Each request is self-contained and carries its protocol version and client capabilities. The server must not rely on earlier requests or on the connection. For state, a tool returns an explicit handle that later calls pass back as an argument, and the server checks authorization for that handle each time.
7. With stdio the client launches the server as a subprocess and exchanges newline-delimited JSON over standard input and output. It suits local tools. With Streamable HTTP the server is an independent service and each message is an HTTP POST, answered by JSON or an event stream. It suits remote, multi-user services. A stdio server must never write anything except protocol messages to standard output.
8. The MCP server is an OAuth resource server. Token passthrough is accepting a token that was not issued for this server and forwarding it to a downstream service. It is forbidden because it breaks audience checks and accountability.
9. They are text supplied by whoever controls the server and are placed in the model's prompt. A malicious description can contain instructions that steer the model, so they are an injection channel unless the server is trusted.
10. Context: every tool definition is sent on every request, which costs tokens and makes tool selection harder. Risk: the servers' capabilities combine in one model context, so private data from one, untrusted text from another and an outbound channel from a third can add up to an exfiltration path.
:::

## Suggested exercises

- Add a `resources/list` and `resources/read` pair to the toy server, serving two in-memory documents by URI.
- Add a stateful pair of tools to the toy server, `create_counter` and `increment`, using an explicit handle. Return a tool execution error for an unknown handle.
- Wrap the toy server in a loop that reads one JSON message per line from standard input and writes one reply per line, and send it requests from a second script.
- Read the changelog of the current specification revision and list three things that differ from the previous one.

## Further reading

- [Model Context Protocol specification, revision 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28). The authoritative source. See in particular [Architecture](https://modelcontextprotocol.io/specification/2026-07-28/architecture), [Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools) and the [changelog](https://modelcontextprotocol.io/specification/2026-07-28/changelog).
- [MCP: Security Best Practices](https://modelcontextprotocol.io/docs/2026-07-28/tutorials/security/security_best_practices). Confused deputy, token passthrough, SSRF, handle hijacking and local server compromise.
- [MCP: Authorization](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization). The OAuth 2.1 based flow.
- Anthropic, [Introducing the Model Context Protocol](https://www.anthropic.com/news/model-context-protocol) (November 2024). The original announcement.
- [JSON-RPC 2.0 Specification](https://www.jsonrpc.org/specification).
- [Language Server Protocol](https://microsoft.github.io/language-server-protocol/). The precedent MCP cites.
- [modelcontextprotocol on GitHub](https://github.com/modelcontextprotocol). The specification source, official SDKs and reference servers (open source).
