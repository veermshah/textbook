---
title: "CS 4390 Computer Networks (UT Dallas): exam review"
description: "UT Dallas CS 4390 Computer Networks exam review: delay math, sliding windows, TCP congestion control, subnetting, routing, CRC and MAC protocols."
---

# CS 4390 Computer Networks (UT Dallas): exam review

CS 4390 Computer Networks is the undergraduate networking course at UT Dallas. Its exams mix definitions with calculations: delays and throughput, sliding-window utilization, TCP timeouts and congestion windows, subnet plans, routing tables, CRC bits and minimum frame sizes. This page reviews each layer in that form, with code that checks every number, and ends with a practice exam.

## Where this fits

The catalog lists the layered ISO reference model, transmission media, medium-access protocols, local area networks, data link protocols, routing, congestion control, internetworking and connection management. Public syllabi use Kurose and Ross's *Computer Networking: A Top-Down Approach*, and list objectives on the OSI and TCP/IP models, framing and error detection, stop-and-wait and sliding-window protocols, multiple access, routing, flow and congestion control, and the Internet protocols. The prerequisite is data structures (CS 3345).

The ideas are taught in [TCP/IP, UDP and DNS](../concurrency-networking/tcp-ip-and-dns) and [HTTP and TLS](../concurrency-networking/http-and-tls). This page adds the exam computations, layer by layer from the top, as the textbook does.

| Course topic | Taught in depth | Exam drill on this page |
|---|---|---|
| Layers, encapsulation, delay | [TCP/IP, UDP and DNS](../concurrency-networking/tcp-ip-and-dns) | Four delays, bandwidth-delay product, throughput |
| Application layer: HTTP, DNS | [HTTP and TLS](../concurrency-networking/http-and-tls), [TCP/IP, UDP and DNS](../concurrency-networking/tcp-ip-and-dns) | Counting RTTs to load a page |
| Sockets | [Systems programming in Unix](../systems-and-theory/systems-programming) | Pointer only |
| Reliable transfer, sliding windows | This page | Utilization, Go-Back-N and Selective Repeat window limits |
| TCP connection management, flow and congestion control | [TCP/IP, UDP and DNS](../concurrency-networking/tcp-ip-and-dns) | Sequence numbers, timeout estimation, Reno and Tahoe traces |
| IP addressing, subnetting, fragmentation | [TCP/IP, UDP and DNS](../concurrency-networking/tcp-ip-and-dns) | VLSM plans, aggregation, fragment offsets |
| Routing | [Graphs: shortest paths](../dsa/graph-algorithms) | Link-state table, distance vector, count to infinity |
| Link layer, MAC protocols, LANs | This page | CRC, checksum, ALOHA, CSMA/CD frame size |

## Layers and delay

The five-layer Internet stack is application, transport, network, link, physical; the seven-layer OSI model adds presentation and session between application and transport. Each layer adds a header on the way down (encapsulation), as described in [TCP/IP, UDP and DNS](../concurrency-networking/tcp-ip-and-dns). Routers work up to the network layer, switches up to the link layer, hosts all five.

A packet of $L$ bits crossing one link of rate $R$ bits per second and length $d$ meters, with propagation speed $s$, accumulates four delays:

| Delay | Formula | Depends on |
|---|---|---|
| Processing | small, fixed | Router speed |
| Queueing | varies; grows sharply as traffic intensity $La/R$ approaches 1 | Load ($a$ packets per second arriving) |
| Transmission | $L / R$ | Packet size and link rate |
| Propagation | $d / s$ | Distance only |

**Worked example.** A 1500-byte packet on a 10 Mbps link 3000 km long, $s = 2 \times 10^8$ m/s. Transmission: $12{,}000 / 10^7 = 1.2$ ms. Propagation: $3 \times 10^6 / (2 \times 10^8) = 15$ ms. The **bandwidth-delay product** $R \cdot d_{\text{prop}} = 150{,}000$ bits is how many bits are "in the pipe" at once. End-to-end throughput across several links is the minimum of their rates, the **bottleneck**. With store-and-forward, sending one packet across $N$ links of equal rate takes $N \cdot L/R$ plus propagation; $P$ packets pipelined take $(N + P - 1) L/R$.

```python
import math
import heapq
import ipaddress


def test_delay_math():
    L, R = 1500 * 8, 10e6
    d, s = 3_000_000, 2e8
    assert math.isclose(L / R, 1.2e-3) and math.isclose(d / s, 15e-3)
    assert math.isclose(R * d / s, 150_000)
    n_links, packets, t = 3, 4, L / R
    assert math.isclose((n_links + packets - 1) * t, 6 * 1.2e-3)       # pipelined store-and-forward
```

## Application layer

**Counting RTTs for a web page** (ignoring transmission time and DNS): a base HTML file plus 8 small referenced objects.

| HTTP mode | RTTs | Why |
|---|---|---|
| Non-persistent, serial | $2 + 8 \cdot 2 = 18$ | Each object needs a TCP handshake (1 RTT) and a request (1 RTT) |
| Non-persistent, 8 parallel connections | $2 + 2 = 4$ | The 8 objects share one round of handshakes and requests |
| Persistent, no pipelining | $2 + 8 = 10$ | One handshake; then one RTT per object |
| Persistent, pipelined | $2 + 1 = 3$ | All 8 requests go out back to back |

DNS adds RTTs before any of this unless the answer is cached: an **iterative** query has the local resolver ask the root, then the TLD server, then the authoritative server in turn; a **recursive** query hands the whole job to the next server. Details in [TCP/IP, UDP and DNS](../concurrency-networking/tcp-ip-and-dns). Caching (by browsers, proxies and resolvers) is the main way the application layer saves RTTs. Socket programming (TCP `connect` and `accept` versus UDP `sendto`) is in [Systems programming in Unix](../systems-and-theory/systems-programming).

## Reliable data transfer and sliding windows

A reliable protocol over a lossy channel needs checksums (detect corruption), acknowledgments, sequence numbers (detect duplicates) and timers (detect loss). **Stop-and-wait** sends one packet and waits for its ACK, so the sender is busy only a sliver of the time:

$$
U_{\text{sender}} = \frac{L/R}{\text{RTT} + L/R}, \qquad U_{\text{window } N} = \min\left(1, \frac{N \cdot L/R}{\text{RTT} + L/R}\right)
$$

**Worked example.** $R = 100$ Mbps, $L = 1250$ bytes (10,000 bits, so $L/R = 0.1$ ms), RTT $= 20$ ms. Stop-and-wait: $U = 0.1 / 20.1 \approx 0.005$, half a percent. To fill the pipe, the window must be at least $20.1 / 0.1 = 201$ packets.

**Go-Back-N** uses a cumulative ACK and one timer; on timeout it resends every unacknowledged packet, and the receiver discards out-of-order packets. **Selective Repeat** acknowledges each packet, buffers out-of-order arrivals and resends only what timed out. With $k$-bit sequence numbers:

- Go-Back-N window $N \le 2^k - 1$.
- Selective Repeat window $N \le 2^{k-1}$, half the sequence space, so the receiver can tell a retransmitted old packet from a new one.

<figure>
<svg viewBox="0 0 360 150" width="360" role="img" aria-label="Sender window over packets 0 through 9. Packets 0 and 1 are acknowledged. Packets 2 through 5 are in the window: 2 and 3 sent and unacknowledged, 4 and 5 usable but not sent. Packets 6 through 9 are outside the window.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="20" y="40" width="30" height="30"/><rect x="50" y="40" width="30" height="30"/>
    <rect x="80" y="40" width="30" height="30"/><rect x="110" y="40" width="30" height="30"/>
    <rect x="140" y="40" width="30" height="30" stroke-dasharray="4 3"/><rect x="170" y="40" width="30" height="30" stroke-dasharray="4 3"/>
    <rect x="200" y="40" width="30" height="30"/><rect x="230" y="40" width="30" height="30"/>
    <rect x="260" y="40" width="30" height="30"/><rect x="290" y="40" width="30" height="30"/>
    <rect x="76" y="34" width="128" height="42" stroke-width="2.5"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="35" y="60">0</text><text x="65" y="60">1</text><text x="95" y="60">2</text><text x="125" y="60">3</text>
    <text x="155" y="60">4</text><text x="185" y="60">5</text><text x="215" y="60">6</text><text x="245" y="60">7</text>
    <text x="275" y="60">8</text><text x="305" y="60">9</text>
    <text x="50" y="100">acked</text><text x="110" y="100">sent, not acked</text>
    <text x="185" y="120">usable</text><text x="265" y="100">not yet usable</text>
    <text x="140" y="24">window N = 4</text>
  </g>
</svg>
<figcaption>A sender's window. The base advances as ACKs arrive; dashed packets may be sent now; packets beyond the window must wait.</figcaption>
</figure>

```python
def utilization(L_bits, R_bps, rtt_s, window=1):
    t = L_bits / R_bps
    return min(1.0, window * t / (rtt_s + t))


def test_sliding_window_math():
    assert math.isclose(utilization(10_000, 100e6, 0.020), 0.1 / 20.1)
    need = math.ceil((0.020 + 1e-4) / 1e-4)
    assert need == 201 and utilization(10_000, 100e6, 0.020, need) == 1.0
    k = 3
    assert (2**k - 1, 2 ** (k - 1)) == (7, 4)                # GBN and SR window limits for 3-bit numbers
```

## TCP

**Sequence and acknowledgment numbers count bytes.** A segment's sequence number is the number of its first byte; an ACK number is the next byte expected. If host A sends segments of 100 and 200 bytes starting at sequence number 500, they carry 500 and 600, and the ACKs are 600 and 800. If the first is lost, the receiver keeps sending ACK 500 (a duplicate ACK) for anything later.

**Connection management.** The three-way handshake (SYN, SYN-ACK, ACK), teardown with a FIN in each direction and `TIME_WAIT` are in [TCP/IP, UDP and DNS](../concurrency-networking/tcp-ip-and-dns). Flow control caps unacknowledged data at the receiver's advertised window `rwnd`.

**Timeout estimation.** TCP keeps a smoothed RTT and its variability, then sets the timeout four deviations above the average. In the order RFC 6298 gives, with $\alpha = 1/8$ and $\beta = 1/4$:

$$
\text{DevRTT} \leftarrow (1 - \beta)\,\text{DevRTT} + \beta\,\lvert \text{Sample} - \text{EstRTT} \rvert, \quad \text{EstRTT} \leftarrow (1 - \alpha)\,\text{EstRTT} + \alpha\,\text{Sample}
$$

$$
\text{Timeout} = \text{EstRTT} + 4 \cdot \text{DevRTT}
$$

From EstRTT 100 ms and DevRTT 10 ms, a 120 ms sample gives DevRTT 12.5, EstRTT 102.5 and a timeout of 152.5 ms. Some textbooks update EstRTT first; state the order you use. Samples from retransmitted segments are ignored (Karn's algorithm), and each timeout doubles the timeout interval.

```python
def rtt_update(est, dev, sample, alpha=0.125, beta=0.25):
    dev = (1 - beta) * dev + beta * abs(sample - est)
    est = (1 - alpha) * est + alpha * sample
    return est, dev, est + 4 * dev


def test_rtt_estimation():
    est, dev, timeout = rtt_update(100, 10, 120)
    assert (est, dev, timeout) == (102.5, 12.5, 152.5)
    est, dev, timeout = rtt_update(est, dev, 90)
    assert math.isclose(est, 100.9375) and math.isclose(dev, 12.5)
```

### Congestion control traces

The mechanism (slow start, congestion avoidance, multiplicative decrease) is explained in [TCP/IP, UDP and DNS](../concurrency-networking/tcp-ip-and-dns). Exams give a starting `ssthresh` and loss events and ask for `cwnd` round by round, in units of MSS. The rules, per round trip:

- **Slow start** (`cwnd` below `ssthresh`): double, capped at `ssthresh`.
- **Congestion avoidance**: add 1.
- **Triple duplicate ACK**: `ssthresh = cwnd / 2`. Reno sets `cwnd = ssthresh` (fast recovery, simplified here without the temporary +3) and continues linearly. Tahoe sets `cwnd = 1` and slow-starts.
- **Timeout** (both versions): `ssthresh = cwnd / 2`, `cwnd = 1`, slow start.

Start with `cwnd` 1 and `ssthresh` 8, a triple duplicate ACK in round 8 and a timeout in round 11:

| Round | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Reno | 1 | 2 | 4 | 8 | 9 | 10 | 11 | 12 | 6 | 7 | 8 | 1 | 2 | 4 | 5 |
| Tahoe | 1 | 2 | 4 | 8 | 9 | 10 | 11 | 12 | 1 | 2 | 4 | 1 | 2 | 3 | 4 |

In Reno, the loss in round 8 sets `ssthresh` to 6; the timeout in round 11 (with `cwnd` 8) sets it to 4, so slow start stops at 4 in round 14. In Tahoe, the round-11 timeout happens with `cwnd` 4, so `ssthresh` becomes 2.

<figure>
<svg viewBox="0 0 360 200" width="360" role="img" aria-label="Reno congestion window by round. It doubles from 1 to 8 over rounds 1 to 4, rises by one to 12 at round 8, halves to 6 after a triple duplicate ACK, rises to 8, drops to 1 after a timeout at round 11, then doubles to 4 and grows by one to 8 at round 18.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M40 170 L345 170 M40 170 L40 15"/>
    <polyline points="40,158 58,146 75,122 92,74 110,62 128,50 145,38 162,26 180,98 198,86 215,74 232,158 250,146 268,122 285,110 302,98 320,86 338,74"/>
    <path d="M40 74 L345 74" stroke-dasharray="3 4" stroke-width="1"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="190" y="192">round</text><text x="24" y="78">8</text><text x="24" y="30">12</text><text x="24" y="162">1</text>
    <text x="175" y="20">triple dup ACK</text><text x="245" y="66">timeout</text>
    <text x="290" y="66">ssthresh 8</text>
  </g>
</svg>
<figcaption>The Reno trace from the table, extended to round 18. Halving on a triple duplicate ACK keeps the flow going; a timeout restarts from one segment.</figcaption>
</figure>

```python
def cwnd_rounds(rounds, ssthresh, events, variant="reno"):
    """events: {round: 'dup' or 'timeout'} occurring during that round. cwnd in MSS per round."""
    cwnd, trace = 1, []
    for r in range(1, rounds + 1):
        trace.append(cwnd)
        event = events.get(r)
        if event == "timeout" or (event == "dup" and variant == "tahoe"):
            ssthresh, cwnd = max(cwnd // 2, 2), 1
        elif event == "dup":
            ssthresh = max(cwnd // 2, 2)
            cwnd = ssthresh
        elif cwnd < ssthresh:
            cwnd = min(2 * cwnd, ssthresh)
        else:
            cwnd += 1
    return trace


def test_congestion_traces():
    ev = {8: "dup", 11: "timeout"}
    assert cwnd_rounds(18, 8, ev) == [1, 2, 4, 8, 9, 10, 11, 12, 6, 7, 8, 1, 2, 4, 5, 6, 7, 8]
    assert cwnd_rounds(15, 8, ev, "tahoe") == [1, 2, 4, 8, 9, 10, 11, 12, 1, 2, 4, 1, 2, 3, 4]
    practice = cwnd_rounds(12, 16, {7: "dup", 10: "timeout"})
    assert practice == [1, 2, 4, 8, 16, 17, 18, 9, 10, 11, 1, 2]
    assert cwnd_rounds(8, 16, {7: "dup"}, "tahoe")[7] == 1
```

Steady-state Reno oscillates between $W/2$ and $W$, so its average throughput is about $0.75\,W \cdot \text{MSS} / \text{RTT}$. AIMD also converges toward a **fair** share: when two flows share a bottleneck, each halving takes more from the larger flow.

## Network layer: addressing and forwarding

The prefix notation, longest prefix match and NAT are in [TCP/IP, UDP and DNS](../concurrency-networking/tcp-ip-and-dns). A **/p** network has $2^{32 - p}$ addresses and $2^{32 - p} - 2$ usable hosts (the all-zeros network address and the all-ones broadcast address are reserved).

**Variable-length subnetting.** Split 200.10.4.0/24 for Engineering (100 hosts), Sales (50), HR (25) and two point-to-point router links (2 each). Allocate the largest first, each on a boundary of its own size:

| Subnet | Hosts needed | Block | Prefix | Usable range |
|---|---|---|---|---|
| Engineering | 100 | 128 | 200.10.4.0/25 | .1 to .126 |
| Sales | 50 | 64 | 200.10.4.128/26 | .129 to .190 |
| HR | 25 | 32 | 200.10.4.192/27 | .193 to .222 |
| Link 1 | 2 | 4 | 200.10.4.224/30 | .225 to .226 |
| Link 2 | 2 | 4 | 200.10.4.228/30 | .229 to .230 |

200.10.4.232/29 and the rest remain free. **Route aggregation** goes the other way: 200.10.4.0/24 through 200.10.7.0/24 are four consecutive /24s starting on a multiple of 4, so one /22, 200.10.4.0/22, advertises all of them.

**Fragmentation (IPv4).** A link with MTU $M$ carries at most $M - 20$ bytes of data per fragment, rounded down to a multiple of 8 because the offset field counts 8-byte units. A 3200-byte datagram (20-byte header, 3180 data bytes) on an MTU 1000 link: 976 data bytes per fragment, giving fragments of 996, 996, 996 and 272 bytes with offsets 0, 122, 244 and 366, and the more-fragments flag set on all but the last. Reassembly happens only at the destination. IPv6 routers never fragment; senders discover the path MTU instead.

```python
def fragments(total_len, mtu, header=20):
    data, per = total_len - header, (mtu - header) // 8 * 8
    out, offset = [], 0
    while data > 0:
        size = min(per, data)
        data -= size
        out.append((size + header, offset // 8, int(data > 0)))   # (length, offset, MF flag)
        offset += size
    return out


def test_addressing():
    plan = {"eng": "200.10.4.0/25", "sales": "200.10.4.128/26", "hr": "200.10.4.192/27",
            "link1": "200.10.4.224/30", "link2": "200.10.4.228/30"}
    nets = {k: ipaddress.ip_network(v) for k, v in plan.items()}
    assert [nets[k].num_addresses - 2 for k in plan] == [126, 62, 30, 2, 2]
    assert all(not a.overlaps(b) for a in nets.values() for b in nets.values() if a != b)
    assert all(n.subnet_of(ipaddress.ip_network("200.10.4.0/24")) for n in nets.values())
    agg = list(ipaddress.collapse_addresses(ipaddress.ip_network(f"200.10.{i}.0/24") for i in range(4, 8)))
    assert agg == [ipaddress.ip_network("200.10.4.0/22")]
    assert fragments(3200, 1000) == [(996, 0, 1), (996, 122, 1), (996, 244, 1), (272, 366, 0)]
    assert fragments(4400, 1500) == [(1500, 0, 1), (1500, 185, 1), (1440, 370, 0)]
```

**Around IP.** DHCP hands out addresses (discover, offer, request, ACK). ICMP carries errors and `ping`. IPv6 has 128-bit addresses, a fixed 40-byte header, no header checksum and no router fragmentation, and crosses IPv4-only networks by **tunneling**.

## Routing

Routing algorithms fill the forwarding tables. **Link-state** routing (OSPF) floods the whole topology to every router, and each runs Dijkstra; **distance-vector** routing (RIP) has each router share its distance estimates with neighbors and apply Bellman-Ford. Within an autonomous system the protocol is OSPF or RIP; between autonomous systems it is BGP, which chooses routes by policy rather than shortest cost.

<figure>
<svg viewBox="0 0 360 200" width="360" role="img" aria-label="Network graph. A connects to B with cost 4 and to C with cost 1. B connects to C cost 2 and D cost 5. C connects to D cost 8 and E cost 10. D connects to E cost 2 and F cost 6. E connects to F cost 3.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <path d="M30 100 L120 40 M30 100 L120 160 M120 40 L120 160 M120 40 L230 40 M120 160 L230 40 M120 160 L230 160 M230 40 L230 160 M230 40 L330 100 M230 160 L330 100"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <circle cx="30" cy="100" r="14"/><circle cx="120" cy="40" r="14"/><circle cx="120" cy="160" r="14"/>
    <circle cx="230" cy="40" r="14"/><circle cx="230" cy="160" r="14"/><circle cx="330" cy="100" r="14"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="30" y="104">A</text><text x="120" y="44">B</text><text x="120" y="164">C</text>
    <text x="230" y="44">D</text><text x="230" y="164">E</text><text x="330" y="104">F</text>
    <text x="66" y="62">4</text><text x="66" y="146">1</text><text x="110" y="104">2</text>
    <text x="175" y="32">5</text><text x="168" y="96">8</text><text x="175" y="178">10</text>
    <text x="242" y="104">2</text><text x="288" y="62">6</text><text x="288" y="146">3</text>
  </g>
</svg>
<figcaption>The example network. Dijkstra from A settles C, B, D, E, F in that order.</figcaption>
</figure>

**Link-state table from A.** Each row adds the closest unsettled node to $N'$ and updates neighbors; entries are (distance, previous node).

| Step | $N'$ | B | C | D | E | F |
|---|---|---|---|---|---|---|
| 0 | A | 4, A | 1, A | ∞ | ∞ | ∞ |
| 1 | AC | 3, C | | 9, C | 11, C | ∞ |
| 2 | ACB | | | 8, B | 11, C | ∞ |
| 3 | ACBD | | | | 10, D | 14, D |
| 4 | ACBDE | | | | | 13, E |
| 5 | ACBDEF | | | | | |

Following the previous-node pointers back, every shortest path from A starts with the link to C, so A's forwarding table sends everything to C. The algorithm costs $O(n^2)$ with a simple scan, or $O(E \log n)$ with a heap.

**Distance vector.** Each node $x$ keeps $D_x(y) = \min_v \{c(x, v) + D_v(y)\}$ over its neighbors $v$, and resends its vector when it changes. On a triangle with A to B 1, B to C 3 and A to C 6, one exchange is enough: A learns $D_A(C) = \min(6, 1 + 3) = 4$ via B. Good news (a cost drop) spreads fast. Bad news is slow: in a line A, B, C with costs 4 and 1, suppose the A to B link jumps to 60. B sees C advertising a distance of 5 to A (a path that runs through B itself) and switches to $1 + 5 = 6$ via C; C then raises its estimate to 7; and they climb by 2 each round, which is **count to infinity**. **Poisoned reverse** fixes this two-node loop: C, which routes to A through B, tells B its distance to A is infinite, so B takes the direct cost 60 at once. Loops of three or more routers can still count up.

```python
def dijkstra_table(graph, source):
    dist, prev, order = {source: 0}, {}, []
    heap = [(0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        if u in order:
            continue
        order.append(u)
        for v, w in sorted(graph[u].items()):
            if d + w < dist.get(v, math.inf):
                dist[v], prev[v] = d + w, u
                heapq.heappush(heap, (d + w, v))
    first_hop = {}
    for v in dist:
        hop = v
        while prev.get(hop) not in (source, None):
            hop = prev[hop]
        first_hop[v] = hop
    return dist, order, first_hop


def distance_vector(links, nodes, start=None, poisoned_reverse=False, max_rounds=200):
    """Synchronous rounds. links: {(u, v): cost}, undirected. Returns (rounds, dist, next_hop)."""
    cost = lambda u, v: links.get((u, v), links.get((v, u), math.inf))
    if start is None:
        dist = {u: {d: 0 if d == u else cost(u, d) for d in nodes} for u in nodes}
        hop = {u: {d: d if cost(u, d) < math.inf else None for d in nodes} for u in nodes}
    else:
        dist, hop = start
    for rounds in range(max_rounds):
        new_dist, new_hop = {}, {}
        for u in nodes:
            new_dist[u], new_hop[u] = {u: 0}, {u: u}
            for d in nodes:
                if d == u:
                    continue
                best, via = math.inf, None
                for v in nodes:
                    if v == u or cost(u, v) == math.inf:
                        continue
                    advertised = math.inf if poisoned_reverse and hop[v][d] == u else dist[v][d]
                    if cost(u, v) + advertised < best:
                        best, via = cost(u, v) + advertised, v
                new_dist[u][d], new_hop[u][d] = best, via
        if new_dist == dist:
            return rounds, dist, hop
        dist, hop = new_dist, new_hop
    return max_rounds, dist, hop


GRAPH = {"A": {"B": 4, "C": 1}, "B": {"A": 4, "C": 2, "D": 5},
         "C": {"A": 1, "B": 2, "D": 8, "E": 10}, "D": {"B": 5, "C": 8, "E": 2, "F": 6},
         "E": {"C": 10, "D": 2, "F": 3}, "F": {"D": 6, "E": 3}}


def test_routing():
    dist, order, first_hop = dijkstra_table(GRAPH, "A")
    assert dist == {"A": 0, "B": 3, "C": 1, "D": 8, "E": 10, "F": 13}
    assert order == list("ACBDEF")
    assert all(first_hop[v] == "C" for v in "BCDEF")
    rounds, dv, _ = distance_vector({("A", "B"): 1, ("B", "C"): 3, ("A", "C"): 6}, "ABC")
    assert dv["A"]["C"] == 4 and rounds == 1
    _, steady, steady_hop = distance_vector({("A", "B"): 4, ("B", "C"): 1}, "ABC")
    broken = {("A", "B"): 60, ("B", "C"): 1}
    slow, d1, _ = distance_vector(broken, "ABC", start=(steady, steady_hop))
    fast, d2, _ = distance_vector(broken, "ABC", start=(steady, steady_hop), poisoned_reverse=True)
    assert d1["B"]["A"] == d2["B"]["A"] == 60
    assert slow == 56 and fast == 2                         # count to infinity vs poisoned reverse
    q14 = {"A": {"B": 2, "C": 6}, "B": {"A": 2, "C": 3, "D": 7}, "C": {"A": 6, "B": 3, "D": 1, "E": 6},
           "D": {"B": 7, "C": 1, "E": 2}, "E": {"C": 6, "D": 2}}
    d14, _, hop14 = dijkstra_table(q14, "A")
    assert d14 == {"A": 0, "B": 2, "C": 5, "D": 6, "E": 8} and hop14["E"] == "B"
```

## Link layer and LANs

**Error detection.** A single **parity** bit detects any odd number of bit errors; two-dimensional parity can also locate and correct a single-bit error. The **Internet checksum** (used by IP, TCP and UDP) adds 16-bit words in one's complement, wrapping carries around, and sends the complement. A **CRC** treats the $d$ data bits as a polynomial, appends $r$ zeros, divides by an $(r + 1)$-bit generator $G$ using XOR, and sends the $r$-bit remainder $R$. The receiver divides the whole frame by $G$ and expects a zero remainder. CRCs detect all burst errors of $r$ bits or fewer.

**Worked CRC.** Data 110101, generator 1011 ($r = 3$). Divide 110101000 by 1011 with XOR long division; the remainder is 111, so the frame sent is 110101111.

```python
def crc_remainder(data, generator):
    r = len(generator) - 1
    bits = [int(b) for b in data + "0" * r]
    gen = [int(b) for b in generator]
    for i in range(len(data)):
        if bits[i]:
            for j, g in enumerate(gen):
                bits[i + j] ^= g
    return "".join(map(str, bits[-r:]))


def internet_checksum(words):
    total = 0
    for w in words:
        total += w
        total = (total & 0xFFFF) + (total >> 16)          # end-around carry
    return ~total & 0xFFFF


def test_error_detection():
    assert crc_remainder("110101", "1011") == "111"
    assert crc_remainder("110101111", "1011") == "000"    # receiver check: frame divides evenly
    words = [0x1234, 0xF00D, 0xABCD]
    c = internet_checksum(words)
    assert c == 0x51F0 and internet_checksum(words + [c]) == 0
    assert crc_remainder("101101", "1101") == "010"         # practice question 16
```

**Multiple access.** Channel partitioning (TDMA, FDMA) wastes idle slots; random access lets nodes collide and retry; taking turns (polling, token passing) adds overhead.

- **Slotted ALOHA**: with $N$ nodes each sending with probability $p$, a slot succeeds with probability $Np(1 - p)^{N-1}$, maximized at $p = 1/N$, which tends to $1/e \approx 0.37$. **Pure ALOHA** has twice the vulnerable period and peaks at $1/(2e) \approx 0.18$.
- **CSMA/CD** (classic Ethernet) listens before sending and aborts on collision. A sender must still be transmitting when news of a collision returns from the far end, so the minimum frame satisfies $L_{\min} / R \ge 2\,d_{\text{prop}}$. After the $m$-th collision a node waits $K \cdot 512$ bit times, with $K$ random in $\{0, \ldots, 2^{\min(m, 10)} - 1\}$ (binary exponential backoff).
- **Worked**: a 1 km cable at $2 \times 10^8$ m/s has one-way delay 5 µs; at 100 Mbps the minimum frame is $100 \times 10^6 \cdot 10 \times 10^{-6} = 1000$ bits, 125 bytes.

```python
def test_mac_math():
    n = 1000
    best = max(n * p * (1 - p) ** (n - 1) for p in [k / (10 * n) for k in range(1, 30)])
    assert abs(best - 1 / math.e) < 0.01
    assert math.isclose(100e6 * 2 * (1000 / 2e8), 1000)    # minimum frame in bits
```

**LANs.** **ARP** maps an IP address to a MAC address on the local subnet by broadcast query and unicast reply; to reach another subnet, a host ARPs for its gateway router's MAC, not the destination's. **Switches** learn which port each source MAC lives on and forward by that table, flooding unknown destinations; they are transparent to hosts and separate collision domains. **VLANs** split one physical switch into several broadcast domains. Wireless 802.11 uses CSMA/CA (collision avoidance with ACKs and optional RTS/CTS) because a radio cannot detect collisions while transmitting.

**Physical layer.** Media: twisted pair, coaxial cable, fiber (light, highest rate and distance), radio. Shannon's limit $C = B \log_2(1 + \text{SNR})$ bounds the rate of a channel with bandwidth $B$ Hz.

## Common exam mistakes

- **Mixing bytes and bits** in $L/R$, or kilo ($10^3$) for rates with kibi ($2^{10}$) for sizes. Network rates are powers of ten.
- **Confusing transmission and propagation delay.** One depends on packet length, the other only on distance.
- **Forgetting the handshake RTT** in HTTP counts, or charging it again on a persistent connection.
- **Using $2^k$ for the Go-Back-N window.** It is $2^k - 1$; Selective Repeat allows only $2^{k-1}$.
- **Numbering TCP segments instead of bytes.** The ACK number is the next byte expected.
- **Letting slow start overshoot `ssthresh`**, or applying Reno's halving to a timeout. Timeouts always reset `cwnd` to 1.
- **Counting the network and broadcast addresses as hosts**, or placing a subnet on a boundary that is not a multiple of its size.
- **Fragment offsets in bytes.** The field counts 8-byte units, and each fragment carries its own 20-byte header.
- **Calling poisoned reverse a full fix** for count to infinity. It only breaks two-node loops.
- **Forgetting to append $r$ zeros** before CRC division, or using ordinary subtraction instead of XOR.
- **ARPing for a remote host.** Off-subnet traffic goes to the gateway's MAC address.

## Explain it simply

A network is a postal system for computers, built in layers so each job is done once. The application writes the letter. The transport layer numbers the pages, waits for receipts, resends lost pages, and slows down when the post office is swamped. The network layer writes the address and lets each sorting center pick the next hop, using maps the centers build by talking to each other. The link layer carries the envelope across one road at a time, checking it was not damaged and taking turns with the other traffic. The exam math is the bookkeeping behind that: how long the trip takes, how many pages can be in flight, how addresses are carved into neighborhoods, and which roads the maps say to use.

## Practice questions

1. A 1000-byte packet crosses a 1 Mbps link 2000 km long ($s = 2 \times 10^8$ m/s). Compute the transmission and propagation delays. Which dominates? What if the link were 1 Gbps?
2. Three links in series have rates 5, 2 and 10 Mbps. What is the end-to-end throughput for a large file?
3. A page has a base file and 5 small objects. How many RTTs (ignoring transmission and DNS) under non-persistent serial HTTP and under persistent pipelined HTTP?
4. $R = 1$ Gbps, $L = 1500$ bytes, RTT $= 10$ ms. Compute stop-and-wait utilization and the window size needed for full utilization.
5. With 4-bit sequence numbers, what are the largest Go-Back-N and Selective Repeat windows? Explain why Selective Repeat cannot use 15.
6. Host A's next sequence number is 300. It sends segments of 80 and 120 bytes; the first is lost. What sequence numbers do they carry, and what ACK number does B send on receiving the second?
7. EstRTT 50 ms, DevRTT 5 ms, new sample 70 ms, $\alpha = 1/8$, $\beta = 1/4$, updating DevRTT first. Compute the new values and the timeout.
8. `ssthresh` 16, `cwnd` starts at 1. A triple duplicate ACK occurs in round 7 and a timeout in round 10. Give `cwnd` for rounds 1 to 12 under Reno.
9. Under the same events, how does Tahoe differ in round 8?
10. How many usable host addresses are in a /27? In a /30? What are the network and broadcast addresses of 192.168.9.77/27?
11. Split 10.1.8.0/24 for subnets of 60, 28 and 12 hosts. Give each prefix.
12. Can 172.16.32.0/24, 172.16.33.0/24, 172.16.34.0/24 and 172.16.35.0/24 be aggregated into one prefix? Which?
13. A 4400-byte IPv4 datagram (20-byte header) meets an MTU of 1500. Give each fragment's length, offset and MF flag.
14. Run Dijkstra from A on: A to B 2, A to C 6, B to C 3, B to D 7, C to D 1, D to E 2, C to E 6. Give final distances and A's first hop to E.
15. Why does distance-vector routing count to infinity, and when does poisoned reverse fail?
16. Compute the CRC for data 101101 with generator 1101.
17. Why can slotted ALOHA never exceed about 37 percent efficiency, and why is pure ALOHA half that?
18. A CSMA/CD network runs at 1 Gbps on a 200 m cable ($s = 2 \times 10^8$ m/s). What is the minimum frame size in bytes?

::: details Answers
1. $L/R = 8000 / 10^6 = 8$ ms; $d/s = 2 \times 10^6 / 2 \times 10^8 = 10$ ms. Propagation dominates slightly. At 1 Gbps, transmission drops to 8 µs and propagation (still 10 ms) dominates completely: faster links do not shorten distance.
2. 2 Mbps, the bottleneck link.
3. Serial non-persistent: $2 + 5 \cdot 2 = 12$ RTTs. Persistent pipelined: $2 + 1 = 3$ RTTs.
4. $L/R = 12{,}000 / 10^9 = 12$ µs. $U = 0.012 / 10.012 \approx 0.0012$. Window $\ge 10.012 / 0.012 \approx 834.3$, so 835 packets.
5. 16 sequence numbers: Go-Back-N 15, Selective Repeat 8. With an SR window of 15, if all 15 ACKs are lost the sender retransmits packet 0 while the receiver's window has moved on to expect a *new* packet numbered 0 (from 15, 0, 1, ...), so it would accept a duplicate as new data.
6. Sequence numbers 300 and 380. On receiving the second, B still expects byte 300, so it sends ACK 300 (a duplicate ACK).
7. DevRTT $= 0.75 \cdot 5 + 0.25 \cdot 20 = 8.75$. EstRTT $= 0.875 \cdot 50 + 0.125 \cdot 70 = 52.5$. Timeout $= 52.5 + 4 \cdot 8.75 = 87.5$ ms.
8. Rounds 1 to 6: 1, 2, 4, 8, 16, 17. Round 7: 18, then triple duplicate ACK: `ssthresh` 9, `cwnd` 9. Rounds 8 to 10: 9, 10, 11; timeout in round 10: `ssthresh` 5, `cwnd` 1. Rounds 11, 12: 1, 2. Full list: 1, 2, 4, 8, 16, 17, 18, 9, 10, 11, 1, 2.
9. Tahoe treats the triple duplicate ACK like a timeout: round 8 has `cwnd` 1 (with `ssthresh` 9), not 9.
10. /27: $32 - 2 = 30$ hosts. /30: 2 hosts. 192.168.9.77/27: blocks of 32, and 77 lies in 64 to 95, so network 192.168.9.64 and broadcast 192.168.9.95.
11. 60 hosts needs 64 addresses: 10.1.8.0/26. 28 hosts needs 32: 10.1.8.64/27. 12 hosts needs 16: 10.1.8.96/28. (10.1.8.112 onward stays free.)
12. Yes. Third octets 32 to 35 are 001000xx in binary, four consecutive blocks starting at a multiple of 4: 172.16.32.0/22.
13. Data 4380 bytes; per fragment $\lfloor 1480/8 \rfloor \cdot 8 = 1480$. Fragments: 1500 bytes offset 0 MF 1; 1500 bytes offset 185 MF 1; 1440 bytes (1420 data) offset 370 MF 0.
14. Settle A (0), B (2), C (5 via B), D (6 via C), E (8 via D). The path to E is A, B, C, D, E, so A's first hop is B. (C to E directly would cost 11.)
15. A node learns distances only from neighbors' claims, and cannot tell that a neighbor's route passes back through itself; after a failure two nodes keep raising each other's stale estimates. Poisoned reverse stops a node from advertising a route back to the neighbor it uses, which breaks loops of two, but loops through three or more routers can still form.
16. Append 3 zeros: 101101000. XOR 1101 under each leading 1: 101101000 becomes 011001000, then 000011000, then 000000010. The remainder is 010, so the frame sent is 101101010. (The code's `crc_remainder("101101", "1101")` returns this.)
17. A slot succeeds only when exactly one node transmits; the best per-node probability $1/N$ gives $(1 - 1/N)^{N-1} \to 1/e$. Without slots, a frame collides with anything that starts within one frame time before *or* after it, doubling the vulnerable window and giving $1/(2e)$.
18. One-way delay $200 / (2 \times 10^8) = 1$ µs; round trip 2 µs. $L_{\min} = 10^9 \cdot 2 \times 10^{-6} = 2000$ bits $= 250$ bytes.
:::

## Further reading

- [Computer Networks: A Systems Approach](https://book.systemsapproach.org/) by Larry Peterson and Bruce Davie (CC BY 4.0). Free, complete textbook covering every layer.
- [Computer Networking: A Top-Down Approach, companion resources](https://gaia.cs.umass.edu/kurose_ross/index.php) by Jim Kurose and Keith Ross. Free interactive problems with generated numbers for delays, TCP, subnetting, routing and CRC.
- [RFC 6298: Computing TCP's Retransmission Timer](https://www.rfc-editor.org/rfc/rfc6298). The exact timeout rules.
- [RFC 5681: TCP Congestion Control](https://www.rfc-editor.org/rfc/rfc5681). Slow start, congestion avoidance, fast retransmit and fast recovery as specified.
- [Beej's Guide to Network Programming](https://beej.us/guide/bgnet/) by Brian Hall. Free guide to sockets in C.
- In this book: [TCP/IP, UDP and DNS](../concurrency-networking/tcp-ip-and-dns), [HTTP and TLS](../concurrency-networking/http-and-tls).
