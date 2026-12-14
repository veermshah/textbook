---
title: "HTTP and TLS"
description: "HTTP semantics, how HTTP/1.1, HTTP/2 and HTTP/3 differ, the TLS 1.3 handshake and certificates, and what happens when you type a URL."
---

# HTTP and TLS

**HTTP** is the request and response protocol of the web, and **TLS** is the encryption layer that turns it into HTTPS by authenticating the server with a certificate and agreeing on keys. This chapter covers HTTP/1.1, HTTP/2 and HTTP/3 and the TLS 1.3 handshake.

## Where this fits

[TCP/IP, UDP and DNS](./tcp-ip-and-dns) ended with a reliable byte stream between two programs. This chapter covers what the web sends over that stream. **HTTP** is the request-response protocol behind browsers, REST APIs, model-serving endpoints and most service-to-service calls. **TLS** is the layer that makes the connection private and authenticated, turning HTTP into HTTPS. The chapter closes by putting this whole part together into one story: everything that happens between typing a URL and seeing a page.

[RPC and gRPC](./rpc-and-grpc) looks at how to design APIs on top of HTTP. [System design fundamentals](../system-design/fundamentals) uses these pieces (load balancers, CDNs, caches) as building blocks.

## HTTP in one page

HTTP is a **request-response** protocol. A client sends a request, a server sends back a response. The meaning of requests and responses, the *semantics*, is the same in every version of HTTP. Only the way they are written onto the wire has changed.

A request has a **method**, a **target** (path and query), **headers** and an optional **body**. A response has a **status code**, headers and an optional body. In HTTP/1.1 they are literally text:

```python
RAW_REQUEST = (
    b"GET /search?q=tcp HTTP/1.1\r\n"
    b"Host: example.com\r\n"
    b"Accept: text/html\r\n"
    b"\r\n"                                  # a blank line ends the headers
)

RAW_RESPONSE = (
    b"HTTP/1.1 200 OK\r\n"
    b"Content-Type: text/plain\r\n"
    b"Content-Length: 5\r\n"
    b"\r\n"
    b"hello"
)


def parse_http_message(raw):
    head, _, body = raw.partition(b"\r\n\r\n")
    start_line, *header_lines = head.decode("ascii").split("\r\n")
    headers = {}
    for line in header_lines:
        name, _, value = line.partition(":")
        headers[name.strip().lower()] = value.strip()       # header names are case-insensitive
    return start_line, headers, body


start, headers, body = parse_http_message(RAW_REQUEST)
assert start.split() == ["GET", "/search?q=tcp", "HTTP/1.1"]
assert headers["host"] == "example.com" and body == b""

start, headers, body = parse_http_message(RAW_RESPONSE)
assert start == "HTTP/1.1 200 OK"
assert len(body) == int(headers["content-length"])          # the length header is the framing
```

This is the framing problem from the previous chapter, solved twice: a delimiter (the blank line) ends the headers, and a length (`Content-Length`, or chunked encoding for bodies of unknown size) delimits the body.

### Methods

| Method | Meaning | Safe | Idempotent |
|---|---|---|---|
| `GET` | read a resource | yes | yes |
| `HEAD` | like GET, headers only | yes | yes |
| `PUT` | create or replace at this exact URL | no | yes |
| `DELETE` | remove | no | yes |
| `POST` | submit data, create, or trigger an action | no | no |
| `PATCH` | partially modify | no | not necessarily |

**Safe** means the request does not change server state, so caches and crawlers may issue it freely. **Idempotent** means doing it twice has the same effect as doing it once, so a client may retry after a timeout. These are promises the server's implementation is supposed to keep, and retry logic everywhere depends on them.

### Status codes

| Class | Meaning | Ones to know |
|---|---|---|
| 2xx | success | 200 OK, 201 Created, 204 No Content |
| 3xx | look elsewhere | 301 Moved Permanently, 302 Found, 304 Not Modified |
| 4xx | the client's request is at fault | 400 Bad Request, 401 Unauthorized (not authenticated), 403 Forbidden (not allowed), 404 Not Found, 409 Conflict, 429 Too Many Requests |
| 5xx | the server failed | 500 Internal Server Error, 502 Bad Gateway, 503 Service Unavailable, 504 Gateway Timeout |

The class tells a client what to do. A 4xx will fail again unchanged, so do not retry it blindly. A 503 or 504 may succeed later, so retry with backoff if the method is idempotent.

### Statelessness, cookies and caching

HTTP is **stateless**: each request carries everything needed to handle it, and the server is not required to remember earlier requests. This is what lets any server in a pool behind a load balancer answer any request. State that must persist, such as "who is logged in", travels with each request: the server sets a **cookie** with `Set-Cookie`, the browser returns it in a `Cookie` header on later requests, or an API client sends a token in an `Authorization` header.

Caching is built into the protocol. `Cache-Control: max-age=3600` lets a browser or CDN reuse a response for an hour without asking. An `ETag` is a version identifier for the response. A client holding a stale copy sends `If-None-Match` with the tag, and if nothing changed the server replies `304 Not Modified` with no body. The fastest request is the one never sent.

## Three ways to put HTTP on the wire

The semantics above stayed fixed while the transport was rebuilt twice, each time to remove a form of **head-of-line blocking**: one slow thing holding up everything queued behind it.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 640 270" width="640" role="img" aria-label="HTTP/1.1 uses several TCP connections each carrying one request at a time. HTTP/2 multiplexes many streams over one TCP connection. HTTP/3 multiplexes independent streams over one QUIC connection on UDP.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="130" y="20" width="500" height="18" rx="9"/>
    <rect x="130" y="44" width="500" height="18" rx="9"/>
    <rect x="130" y="68" width="500" height="18" rx="9"/>
    <rect x="130" y="118" width="500" height="54" rx="12"/>
    <rect x="130" y="204" width="500" height="54" rx="12" stroke-dasharray="7 4"/>
    <path d="M140 220 L620 220 M140 231 L620 231 M140 242 L620 242"/>
  </g>
  <g fill="currentColor" fill-opacity="0.7" stroke="none">
    <rect x="150" y="24" width="150" height="10"/><rect x="330" y="24" width="90" height="10"/>
    <rect x="150" y="48" width="60" height="10"/><rect x="240" y="48" width="190" height="10"/>
    <rect x="150" y="72" width="110" height="10"/>
    <rect x="150" y="128" width="30" height="10"/><rect x="230" y="128" width="30" height="10"/><rect x="330" y="128" width="30" height="10"/>
    <rect x="190" y="140" width="30" height="10"/><rect x="290" y="140" width="30" height="10"/><rect x="410" y="140" width="30" height="10"/>
    <rect x="260" y="152" width="30" height="10"/><rect x="370" y="152" width="30" height="10"/><rect x="450" y="152" width="30" height="10"/>
    <rect x="150" y="215" width="120" height="9"/><rect x="170" y="226" width="200" height="9"/><rect x="150" y="237" width="80" height="9"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13">
    <text x="5" y="48">HTTP/1.1</text><text x="5" y="66" font-size="12">several TCP</text><text x="5" y="82" font-size="12">connections</text>
    <text x="5" y="140">HTTP/2</text><text x="5" y="158" font-size="12">one TCP connection</text>
    <text x="5" y="226">HTTP/3</text><text x="5" y="244" font-size="12">one QUIC connection</text>
    <g font-size="12">
      <text x="440" y="33">one request at a time per connection</text>
      <text x="492" y="149">frames of 3 streams</text><text x="492" y="164">interleaved, one ordered pipe</text>
      <text x="390" y="235">streams delivered independently</text>
    </g>
  </g>
</svg>
</div>
<figcaption>The same requests carried three ways. HTTP/1.1 needs a connection per concurrent request. HTTP/2 interleaves frames on one TCP stream. HTTP/3 gives each request its own independently delivered stream inside QUIC.</figcaption>
</figure>

### HTTP/1.1

- Text format, as shown above.
- **Persistent connections**: the TCP connection stays open and is reused for the next request, saving handshakes.
- **One request at a time per connection.** The response to request 1 must finish before the response to request 2 can start. A slow response blocks everything behind it: head-of-line blocking at the application layer.
- The workaround is parallel connections. Browsers open about six per host. Each costs a handshake, memory on both sides and its own slow start, and six is still a small number for a page with a hundred resources. Developers compensated by bundling files and spreading assets across hostnames.

### HTTP/2

HTTP/2 keeps one TCP connection and **multiplexes** many requests over it.

- Messages are split into binary **frames**. Every frame carries a **stream ID**. Each request-response pair is one stream, and frames from different streams are interleaved freely. A slow response no longer blocks others.
- **Header compression** (HPACK): headers repeated on every request, such as cookies and user agents, are sent once and referenced by index afterwards.
- One connection means one handshake and one congestion window that warms up and stays warm.

Every frame starts with the same 9-byte header: a 24-bit payload length, an 8-bit type, 8 bits of flags and a 31-bit stream identifier.

```python
import struct

FRAME_TYPES = {0x0: "DATA", 0x1: "HEADERS", 0x4: "SETTINGS"}
END_STREAM = 0x1


def build_frame(frame_type, flags, stream_id, payload):
    length = struct.pack("!I", len(payload))[1:]             # 3 bytes, big-endian
    return length + struct.pack("!BBI", frame_type, flags, stream_id) + payload


def parse_frames(data):
    frames = []
    while data:
        length = int.from_bytes(data[:3], "big")
        frame_type, flags, stream_id = struct.unpack("!BBI", data[3:9])
        frames.append((FRAME_TYPES[frame_type], stream_id & 0x7FFFFFFF, flags, data[9:9 + length]))
        data = data[9 + length:]
    return frames


# Two responses interleaved on one connection: stream 1 and stream 3 take turns.
wire = (
    build_frame(0x0, 0, 1, b"part one of a big file, ")
    + build_frame(0x0, END_STREAM, 3, b"small response")
    + build_frame(0x0, END_STREAM, 1, b"part two")
)
frames = parse_frames(wire)
assert [(name, stream) for name, stream, _, _ in frames] == [("DATA", 1), ("DATA", 3), ("DATA", 1)]


def reassemble(frames):
    streams = {}
    for _, stream_id, _, payload in frames:
        streams[stream_id] = streams.get(stream_id, b"") + payload
    return streams


assert reassemble(frames) == {1: b"part one of a big file, part two", 3: b"small response"}
```

The small response on stream 3 finished while the big one on stream 1 was still in progress. A simple model shows the difference in waiting time:

```python
from itertools import accumulate


def finish_times_one_at_a_time(durations):
    return list(accumulate(durations))       # each response waits for all earlier ones


def finish_times_multiplexed(durations):
    return list(durations)                   # all in progress together (ignoring shared bandwidth)


server_times = [5, 1, 1, 1]                  # one slow response at the front of the queue
assert finish_times_one_at_a_time(server_times) == [5, 6, 7, 8]
assert finish_times_multiplexed(server_times) == [5, 1, 1, 1]
```

**What HTTP/2 did not fix.** All streams share one TCP connection, and TCP delivers bytes strictly in order. If one packet is lost, TCP holds back every byte after it until the retransmission arrives, including bytes belonging to streams that lost nothing. The head-of-line blocking moved down a layer, from HTTP to TCP. On a lossy mobile network, one connection can behave worse than six.

### HTTP/3 and QUIC

Fixing that required changing the transport, and TCP is implemented in operating system kernels and inspected by network equipment everywhere, which makes it nearly impossible to change. So **QUIC** is a new transport built on top of UDP, implemented in user space by browsers and servers. HTTP/3 is HTTP semantics over QUIC.

- **Independent streams.** QUIC itself knows about streams. A lost packet delays only the streams whose data it carried. The rest keep flowing.
- **Faster setup.** QUIC combines the transport handshake and the TLS 1.3 handshake into a single round trip. A returning client can send its request in the very first flight (0-RTT).
- **Encryption built in.** There is no unencrypted QUIC. Even most of the transport headers are encrypted, which also stops network equipment from depending on their format.
- **Connection migration.** A TCP connection is identified by addresses and ports, so it dies when a phone moves from Wi-Fi to cellular. A QUIC connection is identified by a connection ID and survives the change.
- QUIC still does everything TCP did: acknowledgments, retransmission, flow control and congestion control.

A browser learns that a site supports HTTP/3 from an `Alt-Svc` response header on an earlier connection, or from an HTTPS record in DNS, and falls back to HTTP/2 when UDP is blocked.

| | HTTP/1.1 | HTTP/2 | HTTP/3 |
|---|---|---|---|
| Transport | TCP | TCP | QUIC over UDP |
| Format | text | binary frames | binary frames |
| Concurrency | one request per connection at a time | many streams, one connection | many streams, one connection |
| Head-of-line blocking | at the HTTP level | at the TCP level | per stream only |
| Encryption | optional | required by browsers in practice | always (TLS 1.3 built in) |

## TLS: making the channel trustworthy

Plain HTTP is readable and modifiable by every router, Wi-Fi operator and ISP between client and server. **TLS** (Transport Layer Security) wraps the connection to provide three guarantees:

- **Confidentiality.** Nobody on the path can read the data.
- **Integrity.** Nobody can alter it without detection.
- **Authentication.** The client knows that it is talking to the real owner of the domain name, not an impostor.

HTTPS is HTTP inside TLS, on port 443.

### Two kinds of cryptography, each for what it is good at

- **Symmetric encryption** uses one shared key for both directions. It is fast enough for bulk data. Modern TLS uses *authenticated* encryption (AES-GCM or ChaCha20-Poly1305), which gives confidentiality and integrity together: tampered data fails to decrypt.
- **Asymmetric cryptography** uses a key pair. It is slow, and it solves the two problems symmetric keys cannot: agreeing on a shared key over a public channel (**key exchange**), and proving identity (**digital signatures**: only the private key can sign, anyone with the public key can verify).

The handshake uses asymmetric tools to establish symmetric keys, then switches to symmetric encryption for the data.

### Key exchange in miniature

In a Diffie-Hellman exchange, each side picks a secret number, sends a value computed from it, and combines the other side's value with its own secret. Both arrive at the same result, and an eavesdropper who saw both public values cannot feasibly compute it. Here is the idea with modular arithmetic. Real TLS uses elliptic curves, and this toy is for understanding, never for use.

```python
import hashlib
import hmac
import random

P = 2**127 - 1                               # a prime modulus (far too small for real security)
G = 3

rng = random.Random(2024)                    # real implementations use a cryptographic RNG
client_secret = rng.randrange(2, P - 1)
server_secret = rng.randrange(2, P - 1)

client_share = pow(G, client_secret, P)      # sent in the clear
server_share = pow(G, server_secret, P)      # sent in the clear

client_result = pow(server_share, client_secret, P)
server_result = pow(client_share, server_secret, P)
assert client_result == server_result        # same shared secret, never transmitted

session_key = hashlib.sha256(client_result.to_bytes(16, "big")).digest()


def protect(key, message):
    return message, hmac.new(key, message, hashlib.sha256).digest()      # message plus integrity tag


def verify(key, message, tag):
    return hmac.compare_digest(tag, hmac.new(key, message, hashlib.sha256).digest())


msg, tag = protect(session_key, b"transfer 10 dollars")
assert verify(session_key, msg, tag)
assert not verify(session_key, b"transfer 9999 dollars", tag)            # tampering is detected
```

Because the secrets are freshly generated for each connection (**ephemeral**) and thrown away afterwards, recording the traffic today and stealing the server's long-term private key next year does not reveal the session key. This property is called **forward secrecy**, and TLS 1.3 makes it mandatory.

Key exchange alone does not say *who* you exchanged keys with. An attacker in the middle could run one exchange with you and another with the server. That is what certificates are for.

Why an eavesdropper cannot undo this exchange is explained in [Number theory and cryptography](../math/number-theory-and-cryptography#diffie-hellman-key-exchange).

### Certificates and the chain of trust

A **certificate** is a signed statement: "this public key belongs to `example.com`", with a validity period, signed by a **certificate authority** (CA). The server proves it owns the certificate by signing the handshake with the matching private key.

Why believe the CA? Its own certificate is signed by a higher CA, up to a **root** whose certificate ships with your operating system or browser in a **trust store**. The client checks:

1. each signature in the **chain**, from the server's certificate through any intermediates to a trusted root,
2. that the current time is inside every certificate's validity period,
3. that the hostname it wanted appears in the server's certificate,
4. that the server's handshake signature verifies under the certificate's public key.

If any check fails, the connection is refused. The system's weak point is that any trusted CA can issue a certificate for any name, which is why CAs are audited and their issuance is publicly logged.

### The TLS 1.3 handshake

<figure>
<svg viewBox="0 0 560 300" width="560" role="img" aria-label="TLS 1.3 handshake. Client sends ClientHello with a key share. Server replies with ServerHello and its key share, then encrypted certificate, signature and Finished. Client sends Finished and its HTTP request. Application data follows.">
  <defs>
    <marker id="tls-arrow" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0 0 L10 4 L0 8 z" fill="currentColor"/></marker>
  </defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M90 36 L90 290 M470 36 L470 290"/>
    <path d="M90 60 L470 95" marker-end="url(#tls-arrow)"/>
    <path d="M470 120 L90 165" marker-end="url(#tls-arrow)"/>
    <path d="M90 195 L470 230" marker-end="url(#tls-arrow)"/>
    <path d="M470 250 L90 280" marker-end="url(#tls-arrow)" stroke-dasharray="6 4"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="90" y="24" font-size="13">client</text><text x="470" y="24" font-size="13">server</text>
    <text x="280" y="62">ClientHello: versions, cipher suites,</text>
    <text x="280" y="77">key share, server name (SNI), ALPN</text>
    <text x="280" y="116">ServerHello: chosen suite, key share</text>
    <text x="280" y="131">then encrypted: Certificate,</text>
    <text x="280" y="146">CertificateVerify (signature), Finished</text>
    <text x="280" y="196">Finished, then the HTTP request</text>
    <text x="280" y="211">(encrypted with the session keys)</text>
    <text x="280" y="258">encrypted HTTP response</text>
  </g>
</svg>
<figcaption>TLS 1.3 completes in one round trip. Everything after the two hello messages is encrypted.</figcaption>
</figure>

1. **ClientHello.** The client sends the versions and cipher suites it supports, its key share, the hostname it wants (**SNI**, so one IP address can serve many sites) and the application protocols it speaks (**ALPN**, which is how HTTP/2 is negotiated).
2. **ServerHello.** The server picks the parameters and sends its key share. Both sides can now compute the shared secret and derive encryption keys. The rest of the server's flight is already encrypted: its certificate chain, a signature over the whole handshake so far (proving possession of the private key and that nobody altered the hellos), and a Finished message.
3. **Client Finished.** The client verifies the chain and signature, sends its own Finished, and can send its HTTP request immediately after.

That is **one round trip** before application data. TLS 1.2 needed two. A returning client can use **session resumption** with a key saved from the last visit, and may even send data in its first flight (**0-RTT**). 0-RTT data can be captured and replayed by an attacker, so it must only carry idempotent requests.

Two extensions of the same machinery: in **mutual TLS** (mTLS) the client presents a certificate too, which is common for authenticating services to each other inside a company. And **HSTS** is a response header telling browsers to use only HTTPS for a site in future, which blocks attacks that downgrade the first request to plain HTTP.

What TLS does not hide: the IP addresses, the sizes and timing of messages, and usually the server name in the ClientHello. TLS also protects only the channel. What an application must do with the data at each end is the subject of [Security fundamentals](../software-engineering/security-fundamentals).

## What happens when you type a URL

Take `https://www.example.com/search?q=tcp` typed into a browser, and trace it through everything in this part.

**1. Parse the URL.** The browser splits it into scheme, host, port, path and query.

```python
from urllib.parse import urlsplit, parse_qs

parts = urlsplit("https://www.example.com/search?q=tcp#results")
assert (parts.scheme, parts.hostname, parts.path) == ("https", "www.example.com", "/search")
assert parts.port is None                    # not given, so the scheme's default applies: 443
assert parse_qs(parts.query) == {"q": ["tcp"]}
assert parts.fragment == "results"           # stays in the browser, never sent to the server
```

**2. Check caches and policy.** Is a fresh copy of this page already in the HTTP cache? Is the site on the HSTS list, forcing HTTPS? Is there an open connection to this host that can be reused? If so, skip to step 6.

**3. Resolve the name.** The browser checks its own DNS cache, then the operating system's, and then asks the recursive resolver, which walks root, `.com` and `example.com` servers if its cache is cold ([TCP/IP, UDP and DNS](./tcp-ip-and-dns)). The answer may be a CNAME to a CDN, and the address returned may depend on where you are.

**4. Open a transport connection.** The operating system picks an ephemeral port and sends a SYN to the address on port 443. The packet goes to the default gateway (found by ARP on the local link), gets its source address rewritten by NAT, and is forwarded hop by hop using longest prefix match. SYN-ACK returns, ACK goes out: one round trip. With HTTP/3 this step and the next are a single QUIC handshake.

**5. TLS handshake.** ClientHello and ServerHello, certificate verification, key derivation: one more round trip. ALPN selects HTTP/2.

**6. Send the request.** `GET /search?q=tcp` with headers: Host, cookies for this site, accepted formats and encodings. On HTTP/2 it is a HEADERS frame on a new stream.

**7. The server side.** The address usually belongs not to an application server but to a CDN edge or load balancer. It terminates TLS, may answer from its cache, or forwards the request to one of many application servers, which may call other services and databases over further connections ([RPC and gRPC](./rpc-and-grpc)). The response comes back with a status code, headers and a body, typically compressed.

**8. Receive and render.** The bytes arrive under TCP's congestion control, slowly at first on a new connection. The browser parses the HTML into a tree (the DOM) as it streams in. It discovers more URLs (stylesheets, scripts, images, fonts) and fetches them, repeating steps 2 to 7 for each, mostly over the same connection as parallel streams. It combines the DOM with the styles, computes the layout, paints pixels and runs scripts, which may issue further requests.

**9. Afterwards.** The connection stays open for reuse. Responses are stored in the cache according to their `Cache-Control` headers. The DNS answer is cached for its TTL.

Counting network round trips before the first byte of the response shows why each generation of protocol was worth building:

```python
def round_trips_to_first_byte(dns_cached, transport, resumed=False):
    """Round trips before the response can start arriving, ignoring server think time."""
    setup = {
        ("tcp+tls1.2", False): 1 + 2,        # TCP handshake + two-round-trip TLS
        ("tcp+tls1.3", False): 1 + 1,
        ("quic", False): 1,                  # transport and TLS combined
        ("quic", True): 0,                   # 0-RTT: request rides in the first flight
        ("reused", False): 0,                # an already open connection
    }[(transport, resumed)]
    dns = 0 if dns_cached else 1             # at least one, to the recursive resolver
    return dns + setup + 1                   # plus the request-response round trip itself


assert round_trips_to_first_byte(False, "tcp+tls1.2") == 5
assert round_trips_to_first_byte(False, "tcp+tls1.3") == 4
assert round_trips_to_first_byte(True, "quic") == 2
assert round_trips_to_first_byte(True, "quic", resumed=True) == 1
assert round_trips_to_first_byte(True, "reused") == 1
```

At 50 ms per round trip, a cold HTTPS fetch over TCP and TLS 1.2 spends 250 ms on the network before any content arrives, and a request on a warm connection spends 50 ms. Most web performance work is about moving requests from the first case toward the second: caching, connection reuse, fewer origins, and servers placed close to users.

## Common traps

- **Retrying non-idempotent requests.** A timed-out POST may have succeeded. Retrying it can charge the card twice. See idempotency keys in [RPC and gRPC](./rpc-and-grpc).
- **Mixing up 401 and 403.** 401 means "I do not know who you are". 403 means "I know who you are and the answer is no".
- **Using GET for actions that change state.** Crawlers, prefetchers and caches assume GET is safe.
- **Thinking HTTPS hides everything.** Addresses, timing, sizes and usually the hostname remain visible.
- **Disabling certificate verification "temporarily".** It removes authentication, which removes the protection against active attackers entirely. Fix the trust store instead.
- **Assuming HTTP/2 always beats HTTP/1.1.** On high-loss links the single TCP connection can stall all streams.
- **Opening a fresh connection for every API call.** Each pays DNS, TCP and TLS. Use a client with connection pooling and keep it alive across calls.
- **Putting secrets in URLs.** URLs end up in logs, browser history and referrer headers. Put secrets in headers or the body.

## Explain it simply

HTTP is a very formal way of asking for things: "please GET me this page", answered by "200, here it is" or "404, there is no such thing". The first version handled one request at a time per phone line, so browsers opened several lines. The second version let many conversations share one line by chopping them into labeled pieces, but if one piece got lost on the way, everything behind it had to wait. The third version runs on a new kind of line where each conversation travels separately, so one lost piece holds up only its own conversation. TLS is what makes the line private: the two sides do a little math in the open that leaves them both holding a secret key nobody listening can work out, and the server shows an ID card, signed by an authority your computer already trusts, to prove it really is the site you asked for.

## Practice questions

1. What do "safe" and "idempotent" mean for HTTP methods? Classify GET, PUT, POST and DELETE.
2. A client gets a 503 from a GET and a 400 from a POST. What should it do in each case?
3. How does a client holding a cached copy find out cheaply whether it is still current?
4. What problem with HTTP/1.1 did HTTP/2 solve, how, and what problem remained?
5. Why is QUIC built on UDP instead of being a change to TCP? Name three things it improves.
6. What three guarantees does TLS provide, and which mechanism provides each?
7. What does a client verify about a server's certificate, and why is the server's handshake signature also needed?
8. What is forward secrecy and how does TLS 1.3 achieve it?
9. List, in order, the network steps between pressing Enter on an HTTPS URL and receiving the first byte, for a first visit. How many round trips with TLS 1.3 over TCP?
10. Why is 0-RTT data restricted to idempotent requests?

::: details Answers
1. Safe: does not change server state. Idempotent: repeating it has the same effect as doing it once. GET is safe and idempotent. PUT and DELETE are idempotent but not safe. POST is neither.
2. The 503 is a temporary server-side failure and GET is idempotent, so retry with backoff. The 400 says the request itself is malformed, so retrying the same request will fail again: fix the request.
3. A conditional request: send `If-None-Match` with the stored ETag (or `If-Modified-Since`). If unchanged, the server answers `304 Not Modified` with no body.
4. HTTP/1.1 allows one request at a time per connection, so a slow response blocks those behind it and browsers need many connections. HTTP/2 splits messages into frames tagged with stream IDs and interleaves them on one connection. Remaining: all streams share one in-order TCP byte stream, so a single lost packet stalls every stream until it is retransmitted.
5. TCP lives in kernels and is interpreted by middleboxes across the internet, so changing it is impractically slow. UDP passes through and lets the transport be implemented in user space. Improvements: independent streams without transport-level head-of-line blocking, a combined transport and TLS handshake in one round trip (zero for resumed connections), and connection migration across network changes.
6. Confidentiality and integrity from authenticated symmetric encryption with keys from the handshake's key exchange. Authentication from the server's certificate chain plus its signature over the handshake.
7. That each certificate in the chain is validly signed up to a root in the trust store, that all are within their validity period, and that the requested hostname is in the server's certificate. The certificate is public, so anyone could present it. The signature proves that the server holds the matching private key and that the handshake messages were not altered.
8. Compromise of the server's long-term private key later does not expose past sessions. TLS 1.3 always derives session keys from an ephemeral Diffie-Hellman exchange whose secrets are discarded, and the long-term key is used only to sign.
9. DNS resolution, TCP three-way handshake, TLS handshake, HTTP request and response. One round trip to the resolver (if its cache is warm), one for TCP, one for TLS 1.3, one for the request: four.
10. 0-RTT data is sent before the handshake completes, so an attacker who records it can replay it to the server, which may process it again. Replaying an idempotent request does no extra harm.
:::

## Further reading

- [RFC 9110: HTTP Semantics](https://www.rfc-editor.org/rfc/rfc9110), [RFC 9111: HTTP Caching](https://www.rfc-editor.org/rfc/rfc9111), [RFC 9112: HTTP/1.1](https://www.rfc-editor.org/rfc/rfc9112), [RFC 9113: HTTP/2](https://www.rfc-editor.org/rfc/rfc9113) and [RFC 9114: HTTP/3](https://www.rfc-editor.org/rfc/rfc9114).
- [RFC 9000: QUIC: A UDP-Based Multiplexed and Secure Transport](https://www.rfc-editor.org/rfc/rfc9000).
- [RFC 8446: The Transport Layer Security (TLS) Protocol Version 1.3](https://www.rfc-editor.org/rfc/rfc8446).
- [MDN Web Docs: HTTP](https://developer.mozilla.org/en-US/docs/Web/HTTP), content under CC BY-SA 2.5. A readable reference for methods, headers, status codes and caching.
- Ilya Grigorik, [High Performance Browser Networking](https://hpbn.co/), free to read online. Chapters on TLS, HTTP/1.x and HTTP/2.
- Michael Driscoll, [The Illustrated TLS 1.3 Connection](https://tls13.xargs.org/), every byte of a real handshake explained.
