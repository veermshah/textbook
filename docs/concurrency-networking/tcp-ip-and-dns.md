---
title: "TCP/IP, UDP and DNS"
description: "How data crosses the internet: layers and encapsulation, IP addresses and routing, TCP reliability and congestion control, UDP, and DNS."
---

# TCP/IP, UDP and DNS

**TCP/IP** is the layered set of protocols that moves data across the internet: IP routes packets between machines, TCP turns them into a reliable ordered byte stream and UDP sends them without guarantees. **DNS** translates names such as example.com into IP addresses.

## Where this fits

The first half of this part was about doing many things at once on one machine. The second half is about talking to other machines. Almost everything you build, a web app, a model-serving endpoint, a database client, an agent calling a tool, is two programs exchanging bytes over a network. When it is slow, or hangs, or fails one time in a thousand, the explanation is usually in this chapter.

The chapter goes bottom-up: the layered model, IP addressing and routing, then the two transport protocols, TCP and UDP, and finally DNS, which turns names into addresses. [HTTP and TLS](./http-and-tls) builds the web on top of these, and [RPC and gRPC](./rpc-and-grpc) builds service-to-service calls on top of that. The socket programming interface itself is covered in [Systems programming in Unix](../systems-and-theory/systems-programming).

## The layered model

Networking is organized as a stack of **layers**. Each layer solves one problem, uses the layer below as a service, and hides its details from the layer above.

| Layer | Job | Unit of data | Addresses | Examples |
|---|---|---|---|---|
| Application | What the bytes mean | message | names, URLs | HTTP, DNS, SMTP, gRPC |
| Transport | Process-to-process delivery | segment (TCP), datagram (UDP) | port numbers | TCP, UDP, QUIC |
| Network (internet) | Host-to-host delivery across networks | packet | IP addresses | IPv4, IPv6, ICMP |
| Link | Delivery across one physical hop | frame | MAC addresses | Ethernet, Wi-Fi |

This four-layer view is the TCP/IP model that the internet actually runs. The seven-layer OSI model is an older reference model that splits things further (physical, data link, network, transport, session, presentation, application). Its numbering survives in everyday speech: "layer 2" means link, "layer 3" means IP, "layer 4" means transport, "layer 7" means application. A "layer 4 load balancer" looks only at IP addresses and ports. A "layer 7 load balancer" reads HTTP.

### Encapsulation

Each layer wraps the data from the layer above by adding its own header in front. The receiver unwraps in reverse order.

<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 640 210" width="640" role="img" aria-label="Encapsulation: an HTTP message is wrapped in a TCP header, then an IP header, then an Ethernet header and trailer.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="400" y="20" width="200" height="30"/>
    <rect x="300" y="65" width="100" height="30"/><rect x="400" y="65" width="200" height="30"/>
    <rect x="200" y="110" width="100" height="30"/><rect x="300" y="110" width="300" height="30"/>
    <rect x="100" y="155" width="100" height="30"/><rect x="200" y="155" width="400" height="30"/><rect x="600" y="155" width="35" height="30"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="500" y="40">HTTP message</text>
    <text x="350" y="85">TCP header</text><text x="500" y="85">data</text>
    <text x="250" y="130">IP header</text><text x="450" y="130">TCP segment</text>
    <text x="150" y="175">Ethernet hdr</text><text x="400" y="175">IP packet</text><text x="617" y="175" font-size="12">CRC</text>
    <g text-anchor="start" font-size="12">
      <text x="5" y="40">application</text><text x="5" y="85">transport</text><text x="5" y="130">network</text><text x="5" y="175">link</text>
      <text x="300" y="204">ports, sequence numbers</text><text x="100" y="204">MAC addresses</text>
    </g>
  </g>
</svg>
</div>
<figcaption>Each layer treats everything from the layer above as opaque payload and adds its own header. A router along the path reads and rewrites only the link and IP headers.</figcaption>
</figure>

The benefit of layering is independence. HTTP does not care whether the bytes travel over Wi-Fi or fiber. Wi-Fi does not care whether the payload is a video or a database query. The design principle underneath is the **end-to-end argument**: keep the network core simple (it only forwards packets, with no guarantees) and put intelligence such as reliability at the endpoints.

## IP: addressing and routing

The Internet Protocol does one thing: it moves a **packet** from a source address toward a destination address, one hop at a time. Its service is **best effort**. Packets can be lost, duplicated, delayed or delivered out of order, and IP will not tell you.

### Addresses and prefixes

An IPv4 address is 32 bits, written as four decimal bytes: `192.168.1.37`. An IPv6 address is 128 bits, written in hexadecimal groups: `2001:db8::1`. IPv6 exists because 32 bits allow only about 4.3 billion addresses.

An address has two parts: a **network prefix** shared by every host on the same network, and a **host part**. CIDR notation gives the prefix length after a slash. `192.168.1.0/24` means the first 24 bits identify the network, leaving 8 bits, 256 addresses, for hosts. The same information written as a **subnet mask** is `255.255.255.0`.

```python
import ipaddress

net = ipaddress.ip_network("192.168.1.0/24")
assert net.num_addresses == 256
assert str(net.netmask) == "255.255.255.0"
assert str(net.network_address) == "192.168.1.0"        # all host bits 0
assert str(net.broadcast_address) == "192.168.1.255"    # all host bits 1
assert ipaddress.ip_address("192.168.1.37") in net
assert ipaddress.ip_address("192.168.2.37") not in net

# A /26 leaves 6 host bits: 64 addresses, 62 usable for hosts.
assert len(list(ipaddress.ip_network("10.0.0.0/26").hosts())) == 62
```

A host uses the mask to make its only routing decision: is the destination in my own network? If yes, deliver directly on the local link. If no, hand the packet to the **default gateway**, the local router.

Some ranges are reserved. The private ranges `10.0.0.0/8`, `172.16.0.0/12` and `192.168.0.0/16` are free for anyone to use internally and are not routable on the public internet. `127.0.0.0/8` is loopback: `127.0.0.1` is "this machine".

```python
assert ipaddress.ip_address("10.4.5.6").is_private
assert ipaddress.ip_address("172.20.0.1").is_private
assert not ipaddress.ip_address("8.8.8.8").is_private
assert ipaddress.ip_address("127.0.0.1").is_loopback
```

**NAT** (network address translation) is how a home or office full of private addresses shares one public address. The router rewrites the source address and port of outgoing packets to its own, remembers the mapping, and reverses it for replies. A consequence is that machines behind NAT can start connections outward but cannot easily be reached from outside.

### Forwarding: longest prefix match

A router has a **forwarding table** mapping prefixes to next hops. For each packet it finds every prefix that contains the destination and picks the **most specific** one, the longest prefix. The default route `0.0.0.0/0` matches everything and is used when nothing better does.

```python
def next_hop(table, destination):
    """table: list of (prefix, next_hop). Longest matching prefix wins."""
    dest = ipaddress.ip_address(destination)
    best = None
    for prefix, hop in table:
        network = ipaddress.ip_network(prefix)
        if dest in network and (best is None or network.prefixlen > best[0]):
            best = (network.prefixlen, hop)
    return best[1] if best else None


routes = [
    ("0.0.0.0/0", "isp-uplink"),          # default route
    ("10.0.0.0/8", "core-router"),
    ("10.1.0.0/16", "building-b"),
    ("10.1.2.0/24", "lab-switch"),
]
assert next_hop(routes, "10.1.2.9") == "lab-switch"     # matches all four, /24 is longest
assert next_hop(routes, "10.1.7.7") == "building-b"
assert next_hop(routes, "10.200.0.1") == "core-router"
assert next_hop(routes, "93.184.215.14") == "isp-uplink"
```

This linear scan is $O(n)$ per lookup. Real routers hold hundreds of thousands of prefixes and use tries (see [Tries](../dsa/tries)) or specialized hardware.

The pieces around forwarding:

- **Hop by hop.** No router knows the whole path. Each makes a local decision and passes the packet on.
- **TTL.** Every packet carries a time-to-live counter that each router decrements. At zero the packet is discarded and an ICMP error is sent back, so a routing loop cannot circulate packets forever. The `traceroute` tool exploits this: it sends packets with TTL 1, 2, 3 and so on and reads who reports each expiry.
- **ARP.** On the final link, the sender needs the destination's MAC address. It broadcasts "who has this IP?" and the owner answers.
- **How tables get filled.** Routing protocols compute them. Inside one organization, protocols such as OSPF run shortest-path algorithms over the network graph (see [Graph algorithms](../dsa/graph-algorithms)). Between organizations, called autonomous systems, BGP exchanges reachability under business policy. Misconfigured BGP announcements are behind several famous internet outages.
- **MTU.** Each link has a maximum packet size, commonly 1500 bytes on Ethernet. Larger data must be split by the sender into several packets.

## Transport: ports and sockets

IP delivers to a machine. The transport layer delivers to a **process** on that machine, using a 16-bit **port number**. Servers listen on well-known ports (443 for HTTPS, 53 for DNS, 22 for SSH, 5432 for PostgreSQL). Clients use a temporary, **ephemeral** port chosen by the operating system.

A TCP connection is identified by four values: source IP, source port, destination IP, destination port. That is why one server port can hold thousands of connections at once: each client differs in address or port.

There are two classic transports with opposite philosophies.

## UDP: just datagrams

UDP adds almost nothing to IP: an 8-byte header with source port, destination port, length and checksum. You send a **datagram**, and it arrives whole or not at all. There is no connection, no retransmission, no ordering and no congestion control.

That is a feature when:

- **Timeliness beats completeness.** In a voice call or a game, a late packet is useless. Retransmitting it would only delay newer data.
- **The exchange is one small request and one small reply.** DNS sends a question and gets an answer in two packets, with no setup cost.
- **You want to build your own transport.** QUIC, the basis of HTTP/3, runs over UDP and implements reliability and congestion control itself (see [HTTP and TLS](./http-and-tls)).

## TCP: a reliable byte stream

TCP gives applications a much stronger abstraction over the same unreliable packets: a **connection** carrying a **reliable, ordered stream of bytes** in each direction. Everything you write arrives, exactly once, in order, or the connection reports an error. TCP also limits its sending rate to protect both the receiver and the network.

### Connection setup: the three-way handshake

Every byte in a TCP stream has a **sequence number**. Before sending data, the two sides must agree on their starting numbers and confirm that both directions work.

<figure>
<svg viewBox="0 0 520 250" width="520" role="img" aria-label="Three-way handshake. Client sends SYN with sequence x. Server replies SYN-ACK with sequence y and acknowledgment x plus 1. Client sends ACK with acknowledgment y plus 1. Data can then flow.">
  <defs>
    <marker id="tcp-arrow" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0 0 L10 4 L0 8 z" fill="currentColor"/></marker>
  </defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M100 40 L100 240 M420 40 L420 240"/>
    <path d="M100 60 L420 100" marker-end="url(#tcp-arrow)"/>
    <path d="M420 112 L100 152" marker-end="url(#tcp-arrow)"/>
    <path d="M100 164 L420 204" marker-end="url(#tcp-arrow)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="100" y="28">client</text><text x="420" y="28">server</text>
    <text x="260" y="68" transform="rotate(7 260 68)">SYN, seq = x</text>
    <text x="260" y="120" transform="rotate(-7 260 120)">SYN-ACK, seq = y, ack = x + 1</text>
    <text x="260" y="172" transform="rotate(7 260 172)">ACK, ack = y + 1 (may carry data)</text>
    <g font-size="12">
      <text x="50" y="64">connect()</text><text x="470" y="110">listening</text>
      <text x="50" y="160">connected</text><text x="470" y="212">connected</text>
    </g>
  </g>
</svg>
<figcaption>The TCP three-way handshake. It costs one round trip before the client can send its request.</figcaption>
</figure>

1. **SYN.** The client picks an initial sequence number `x` and sends a segment with the SYN flag.
2. **SYN-ACK.** The server picks its own `y`, and acknowledges the client's by sending `ack = x + 1`.
3. **ACK.** The client acknowledges `y + 1`. It can attach data to this segment.

Why three messages? Each side must have its own starting number acknowledged by the other. That is four pieces of information (two SYNs, two ACKs), and the middle message carries two of them. With only two messages, the server could not know that the client received its number, and a stale, delayed SYN from an old connection could open a connection the client never wanted. Initial numbers are chosen unpredictably so that an attacker who cannot see the traffic cannot forge segments that fit.

The cost to remember: **one full round trip before any application data**. To a server 100 ms away, that is 100 ms of nothing, which is the main reason connection reuse matters so much.

### Reliability: acknowledgments and retransmission

The receiver's `ack` field always says "I have every byte before this number, send me this one next". Acknowledgments are **cumulative**.

- The sender keeps a copy of everything not yet acknowledged.
- It runs a **retransmission timer**. If the ACK does not arrive in time, it sends the data again. The timeout is computed from a running estimate of the round-trip time and its variation, and doubles on each consecutive expiry (exponential backoff).
- **Fast retransmit.** If a segment is lost but later ones arrive, the receiver keeps repeating the same ACK number. Three duplicate ACKs tell the sender that a segment is missing while the path still works, so it retransmits immediately instead of waiting for the timer.
- The receiver buffers out-of-order segments, discards duplicates by sequence number and delivers bytes to the application strictly in order. A checksum detects corruption.

The core loop, send, wait for the ACK, resend on timeout, discard duplicates, can be simulated in a few lines. This is the simplest reliable protocol, stop-and-wait, over a channel that randomly drops both data and acknowledgments:

```python
import random


def stop_and_wait(messages, loss_rate, seed):
    rng = random.Random(seed)                # seeded: the same losses every run
    delivered = []
    expected = 0                             # receiver: next sequence number wanted
    transmissions = 0
    for seq, msg in enumerate(messages):
        while True:
            transmissions += 1
            if rng.random() < loss_rate:     # the data packet is lost
                continue                     # timer expires, send again
            if seq == expected:              # receiver: new data, deliver it
                delivered.append(msg)
                expected += 1
            # (a duplicate is not delivered again, but is still acknowledged)
            if rng.random() < loss_rate:     # the ACK is lost
                continue                     # sender cannot tell the difference, so it resends
            break
    return delivered, transmissions


letters = list("reliable")
got, sent = stop_and_wait(letters, loss_rate=0.3, seed=7)
assert got == letters                        # exactly once, in order, despite 30% loss
assert sent > len(letters)                   # paid for with retransmissions
```

Notice the lost-ACK case: the receiver already has the data, the sender resends anyway, and the sequence number is what lets the receiver recognize the duplicate. Real TCP uses a **sliding window** instead of stop-and-wait: it keeps many segments in flight at once and slides the window forward as ACKs arrive.

### Flow control: do not overrun the receiver

The receiver has a finite buffer. Every ACK carries a **receive window**: how many more bytes the receiver has room for. The sender never has more unacknowledged data in flight than that. If the application on the receiving side stops reading, the window shrinks to zero and the sender pauses. This is backpressure built into the protocol, the same idea as the bounded queue in [Concurrency in Python](./python-concurrency).

### Congestion control: do not overrun the network

Flow control protects the receiver. Nothing so far protects the routers in between, whose queues overflow when senders collectively send too fast. Dropped packets cause retransmissions, which add load, and the network can collapse into doing almost nothing but retransmit. TCP's answer is that each sender maintains a second limit, the **congestion window** (`cwnd`), its own estimate of what the path can carry. The amount in flight is capped by the smaller of the two windows.

Nobody tells the sender the path's capacity, so it probes:

- **Slow start.** Begin with a small window (commonly 10 segments today) and double it every round trip. Despite the name, this is exponential growth, to find the right order of magnitude quickly.
- **Congestion avoidance.** Past a threshold (`ssthresh`), grow by about one segment per round trip: gentle linear probing for spare capacity.
- **On loss, back off multiplicatively.** Loss detected by duplicate ACKs means mild congestion: cut the window roughly in half and continue linearly. Loss detected by a timeout means severe trouble: drop the window to the minimum and slow-start again.

The pattern is **additive increase, multiplicative decrease** (AIMD), and it produces the famous sawtooth:

```python
def cwnd_trace(rounds, ssthresh, loss_rounds):
    """Congestion window (in segments) at the start of each round trip."""
    cwnd, trace = 1, []
    for r in range(rounds):
        trace.append(cwnd)
        if r in loss_rounds:                 # loss signalled by duplicate ACKs
            ssthresh = max(cwnd // 2, 2)
            cwnd = ssthresh                  # multiplicative decrease
        elif cwnd < ssthresh:
            cwnd = min(cwnd * 2, ssthresh)   # slow start: double
        else:
            cwnd += 1                        # congestion avoidance: add one
    return trace


assert cwnd_trace(12, ssthresh=16, loss_rounds={7}) == [1, 2, 4, 8, 16, 17, 18, 19, 9, 10, 11, 12]
```

AIMD has a useful property: when several flows share a bottleneck, the multiplicative cuts take more from the larger flow, so they converge toward equal shares. Modern algorithms refine the idea. CUBIC, the default on Linux, grows the window along a cubic curve to use fast long-distance links better. BBR estimates bottleneck bandwidth and round-trip time directly instead of waiting for loss.

Practical consequences: a new connection is slow for its first few round trips, which penalizes short transfers and is another reason to reuse connections. And throughput over a lossy or long path is limited by this algorithm, not by the raw link speed.

### Closing, and other details worth knowing

- **Teardown.** Each direction closes separately with a FIN that the other side acknowledges. The side that closes first waits in a `TIME_WAIT` state before the port pair can be reused, so that stray late segments cannot be mistaken for a new connection.
- **Head-of-line blocking.** Because delivery is strictly in order, one lost segment holds back all the bytes behind it, even if they have arrived. This matters when several independent requests share one connection, and it is the motivation for QUIC.
- **Keeping latency low.** TCP may briefly hold back small writes to combine them (Nagle's algorithm). Interactive protocols turn it off with the `TCP_NODELAY` option.
- **A dead peer is silent.** If the other machine vanishes, nothing arrives to say so. A read can wait forever unless you set a timeout. Always set timeouts.

### A stream has no message boundaries

TCP delivers a stream of bytes, not messages. If you send "hello" and then "world", the receiver may get "helloworld" in one read, or "hel" and "loworld", or any other split. Applications must add their own **framing**. The two standard ways are a delimiter (HTTP/1.1 headers end with a blank line) or a length prefix:

```python
import socket
import struct


def send_message(sock, payload):
    sock.sendall(struct.pack("!I", len(payload)) + payload)     # 4-byte big-endian length, then data


def recv_exactly(sock, n):
    chunks = []
    while n > 0:
        chunk = sock.recv(n)                 # may return fewer bytes than asked
        if not chunk:
            raise ConnectionError("peer closed the connection mid-message")
        chunks.append(chunk)
        n -= len(chunk)
    return b"".join(chunks)


def recv_message(sock):
    (length,) = struct.unpack("!I", recv_exactly(sock, 4))
    return recv_exactly(sock, length)


a, b = socket.socketpair()                   # a connected local stream pair; behaves like TCP here
send_message(a, b"hello")
send_message(a, b"world")
assert recv_message(b) == b"hello" and recv_message(b) == b"world"
a.close(); b.close()
```

Forgetting that `recv` can return a partial message is one of the most common networking bugs. It works on a laptop where messages are small and the network is fast, and fails under load.

### TCP and UDP side by side

| | TCP | UDP |
|---|---|---|
| Model | connection, byte stream | connectionless datagrams |
| Delivery | reliable, ordered, no duplicates | best effort |
| Setup cost | one round trip | none |
| Flow and congestion control | built in | none (the application's job) |
| Typical uses | web, databases, SSH, email | DNS, real-time media, games, QUIC |

## DNS: names to addresses

People use names like `www.example.com`. Packets need IP addresses. The **Domain Name System** is the distributed database that maps one to the other.

### A hierarchy of delegation

Names are read right to left. `www.example.com.` (the trailing dot is the root, usually omitted) means: within the root zone, find `com`. Within `com`, find `example`. Within `example.com`, find `www`. Each level is managed by a different organization and **delegates** the next level down by publishing which name servers are responsible for it. No server holds the whole database.

Three roles take part in a lookup:

- The **stub resolver** in your operating system, which just asks someone else.
- A **recursive resolver**, run by your ISP, your company or a public service. It does the real work and caches the results.
- **Authoritative servers**, which hold the actual records for a zone: the root servers, the top-level domain servers (`.com`, `.org`), and each domain's own servers.

<figure>
<svg viewBox="0 0 620 250" width="620" role="img" aria-label="DNS resolution. The client asks the recursive resolver. The resolver asks a root server and is referred to the com servers, asks a com server and is referred to example.com's servers, asks that server and gets the address, then answers the client.">
  <defs>
    <marker id="dns-arrow" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0 0 L10 4 L0 8 z" fill="currentColor"/></marker>
  </defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="10" y="100" width="100" height="50" rx="6"/>
    <rect x="210" y="100" width="130" height="50" rx="6"/>
    <rect x="450" y="15" width="160" height="44" rx="6"/>
    <rect x="450" y="103" width="160" height="44" rx="6"/>
    <rect x="450" y="191" width="160" height="44" rx="6"/>
    <path d="M110 115 L210 115" marker-end="url(#dns-arrow)"/>
    <path d="M210 138 L110 138" marker-end="url(#dns-arrow)"/>
    <path d="M330 100 L450 40" marker-end="url(#dns-arrow)"/>
    <path d="M340 125 L450 125" marker-end="url(#dns-arrow)"/>
    <path d="M330 150 L450 210" marker-end="url(#dns-arrow)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="60" y="130">client</text>
    <text x="275" y="122">recursive</text><text x="275" y="140">resolver + cache</text>
    <text x="530" y="42">root server</text>
    <text x="530" y="130">.com TLD server</text>
    <text x="530" y="218">example.com server</text>
    <g font-size="12">
      <text x="160" y="108">1. query</text><text x="160" y="156">8. answer</text>
      <text x="366" y="58">2, 3. "ask .com"</text>
      <text x="394" y="117">4, 5. "ask</text><text x="394" y="142">example.com"</text>
      <text x="366" y="204">6, 7. the A record</text>
    </g>
  </g>
</svg>
<figcaption>A lookup with an empty cache. The client makes one query. The recursive resolver walks down the hierarchy, following referrals, and caches everything it learns.</figcaption>
</figure>

### Records and caching

A zone holds **resource records**. The common types:

| Type | Maps | Example use |
|---|---|---|
| `A` | name to IPv4 address | `example.com` to `192.0.2.10` |
| `AAAA` | name to IPv6 address | same, for IPv6 |
| `CNAME` | name to another name (an alias) | `www` to a CDN's hostname |
| `NS` | zone to its authoritative name servers | delegation |
| `MX` | domain to its mail servers | email routing |
| `TXT` | name to arbitrary text | domain ownership proofs, email policy |

Every record has a **TTL**, the number of seconds a resolver may cache it. Caching is what makes DNS fast: most lookups are answered from a cache in the browser, the operating system or the resolver, and never reach an authoritative server. It is also why DNS changes "take time to propagate". Nothing is propagating. Old answers are simply living out their TTLs in caches around the world.

The simulation below implements a recursive resolver against a small made-up hierarchy, with referrals, a CNAME and a TTL cache on a fake clock:

```python
SERVERS = {
    "root": {"refer": {"com.": "tld-com"}},
    "tld-com": {"refer": {"example.com.": "ns-example"}},
    "ns-example": {"records": {
        ("example.com.", "A"): ("192.0.2.10", 300),            # (value, TTL in seconds)
        ("www.example.com.", "CNAME"): ("example.com.", 60),
    }},
}


class Resolver:
    def __init__(self):
        self.cache = {}              # (name, type) -> (value, expires_at)
        self.clock = 0
        self.upstream_queries = 0

    def _ask(self, server, name, rtype):
        self.upstream_queries += 1
        zone = SERVERS[server]
        for key in ((name, rtype), (name, "CNAME")):
            if key in zone.get("records", {}):
                return ("answer", key[1], *zone["records"][key])
        for suffix, next_server in zone.get("refer", {}).items():
            if name.endswith(suffix):
                return ("referral", next_server)
        return ("nxdomain",)

    def resolve(self, name, rtype="A"):
        cached = self.cache.get((name, rtype)) or self.cache.get((name, "CNAME"))
        if cached and cached[1] > self.clock:
            value = cached[0]
            return value if (name, rtype) in self.cache else self.resolve(value, rtype)
        server = "root"
        while True:
            reply = self._ask(server, name, rtype)
            if reply[0] == "referral":
                server = reply[1]                        # go one level down
            elif reply[0] == "answer":
                _, found_type, value, ttl = reply
                self.cache[(name, found_type)] = (value, self.clock + ttl)
                if found_type == "CNAME" and rtype != "CNAME":
                    return self.resolve(value, rtype)    # an alias: start over with the new name
                return value
            else:
                return None


r = Resolver()
assert r.resolve("www.example.com.") == "192.0.2.10"
assert r.upstream_queries == 6           # 3 to find the CNAME, 3 more for its target
assert r.resolve("www.example.com.") == "192.0.2.10"
assert r.upstream_queries == 6           # second lookup: answered entirely from cache
r.clock = 100                            # the 60 s CNAME has expired, the 300 s A record has not
assert r.resolve("www.example.com.") == "192.0.2.10"
assert r.upstream_queries == 9
assert r.resolve("nosuch.example.com.") is None
```

A real resolver is smarter than this one: it also caches the referrals, so after the first lookup it goes straight to the `.com` or `example.com` servers instead of starting at the root.

### Things to know about DNS in practice

- **Transport.** Queries traditionally go over UDP port 53, falling back to TCP when the answer is too large. Classic DNS is unencrypted, so anyone on the path can see which names you look up. DNS over TLS and DNS over HTTPS encrypt the hop between you and the resolver.
- **Load distribution.** A name can map to several addresses, and different users can be given different answers by location. This is how traffic is spread across data centers and CDNs before a single packet reaches a server (see [System design fundamentals](../system-design/fundamentals)).
- **TTL is a tradeoff.** A short TTL lets you move traffic quickly and increases lookup load and latency. A long TTL is efficient and makes mistakes last.
- **It fails like everything else.** A surprising share of outages are DNS outages: an expired domain, a bad record, an unreachable resolver. When "the network is down", check name resolution early.

## Common traps

- **Assuming one `send` equals one `recv`.** TCP is a byte stream. Frame your messages.
- **No timeouts.** A connect, read or DNS lookup with no timeout can hang forever when a peer disappears.
- **Opening a new connection per request.** Each one pays a handshake round trip and starts in slow start. Reuse connections with a pool.
- **Thinking TCP guarantees delivery.** It guarantees that what is delivered is correct and in order. If the connection breaks, you learn that it broke, not which of your last writes the other side processed. Applications need their own acknowledgments and idempotent retries (see [RPC and gRPC](./rpc-and-grpc)).
- **Thinking UDP is "faster TCP".** It skips setup and ordering, and gives you loss, reordering and no congestion control to handle yourself.
- **Confusing flow control with congestion control.** The first protects the receiver's buffer and is advertised explicitly. The second protects the network and is inferred by the sender.
- **Forgetting DNS caching.** A changed record is not seen until old TTLs expire. Lower the TTL well before a planned migration.
- **Binding to `127.0.0.1` and expecting outside connections.** Loopback is reachable only from the same machine. A server meant to accept remote connections binds to a real interface or `0.0.0.0`.

## Explain it simply

The internet is a postal system for small packets of data. Every computer has a numeric address, and post offices along the way (routers) each look at the address and pass the packet one step closer, without promising it will arrive. UDP is dropping a postcard in the box: cheap and quick, and you never find out if it got there. TCP is a phone call built out of postcards: the two sides first say hello, number every card, confirm what arrived, resend what went missing, and slow down when the mail system is clogged, so that the conversation comes out complete and in order. DNS is the phone book: before any of this, your computer asks a chain of directory servers "what is the number for this name?" and remembers the answer for a while.

## Practice questions

1. Name the four layers of the TCP/IP model, the unit of data at each, and the kind of address each uses.
2. A host has address `10.1.2.9/24`. Which of `10.1.2.200` and `10.1.3.5` does it reach directly, and what does it do with the other?
3. A router has routes for `10.0.0.0/8`, `10.1.0.0/16` and `0.0.0.0/0`. Where does a packet for `10.1.200.3` go, and why?
4. Walk through the three-way handshake. Why are two messages not enough?
5. How does TCP notice that a segment was lost? Give both mechanisms.
6. Explain the difference between the receive window and the congestion window.
7. Describe slow start, congestion avoidance and what happens on loss. Why is the scheme called AIMD?
8. A program sends two 10-byte messages over TCP and the receiver calls `recv(1024)` once. What might it get, and how should the protocol be designed?
9. Trace a DNS lookup of `www.example.com` with an empty cache. What changes on the second lookup?
10. When would you choose UDP over TCP? Give two examples and the reason for each.

::: details Answers
1. Application: messages, named by URLs or hostnames. Transport: segments or datagrams, addressed by port. Network: packets, addressed by IP address. Link: frames, addressed by MAC address.
2. The mask `/24` makes its network `10.1.2.0/24`. `10.1.2.200` is inside, so it is delivered directly on the local link (using ARP to find the MAC address). `10.1.3.5` is outside, so the packet is sent to the default gateway.
3. To the `10.1.0.0/16` next hop. All three prefixes match, and the longest (most specific) prefix wins.
4. Client sends SYN with its initial sequence number `x`. Server replies SYN-ACK with its own `y` and `ack = x + 1`. Client replies ACK with `ack = y + 1`. Each side needs its sequence number acknowledged by the other. With two messages the server would never learn that the client received `y`, and an old duplicate SYN could create a connection nobody asked for.
5. A retransmission timer expires without an ACK for the data. Or the sender receives three duplicate ACKs, which shows that later segments are arriving while one is missing, and triggers fast retransmit before the timer.
6. The receive window is advertised by the receiver and says how much buffer space it has: flow control. The congestion window is kept by the sender as its estimate of what the network path can carry: congestion control. The sender is limited by the smaller of the two.
7. Slow start doubles the window each round trip until a threshold. Congestion avoidance then adds about one segment per round trip. On loss signalled by duplicate ACKs the window is roughly halved. On a timeout it is reset to the minimum and slow start begins again. Additive increase, multiplicative decrease: growth is by addition, cuts are by a multiplying factor.
8. It might get 20 bytes (both messages together), 10 bytes, or any other prefix of the stream. TCP preserves byte order, not message boundaries. The protocol needs framing: a length prefix or a delimiter, with the receiver looping until a whole message has arrived.
9. The stub resolver asks the recursive resolver. The resolver asks a root server and is referred to the `.com` servers, asks one of those and is referred to `example.com`'s name servers, asks one of those and receives the record. It caches each answer for its TTL and replies. On the second lookup, within the TTL, the answer comes straight from a cache (browser, OS or resolver) with no queries to authoritative servers.
10. Real-time voice, video or games: a late packet is worthless, so retransmission and in-order delivery only add delay. Small request-response exchanges such as DNS: one packet each way, so a handshake would double the cost. Also as a base for a custom transport such as QUIC.
:::

## Further reading

- [RFC 9293: Transmission Control Protocol (TCP)](https://www.rfc-editor.org/rfc/rfc9293), the current TCP specification.
- [RFC 768: User Datagram Protocol](https://www.rfc-editor.org/rfc/rfc768), three pages long.
- [RFC 791: Internet Protocol](https://www.rfc-editor.org/rfc/rfc791) and [RFC 4632: Classless Inter-domain Routing (CIDR)](https://www.rfc-editor.org/rfc/rfc4632).
- [RFC 5681: TCP Congestion Control](https://www.rfc-editor.org/rfc/rfc5681) and [RFC 6298: Computing TCP's Retransmission Timer](https://www.rfc-editor.org/rfc/rfc6298).
- [RFC 1034](https://www.rfc-editor.org/rfc/rfc1034) and [RFC 1035](https://www.rfc-editor.org/rfc/rfc1035): Domain Names, concepts and specification.
- Larry Peterson and Bruce Davie, [Computer Networks: A Systems Approach](https://book.systemsapproach.org/), free online under CC BY 4.0.
- Ilya Grigorik, [High Performance Browser Networking](https://hpbn.co/), free to read online. The chapters on TCP and UDP building blocks.
- [Python documentation: `ipaddress`](https://docs.python.org/3/library/ipaddress.html) and [`socket`](https://docs.python.org/3/library/socket.html).
