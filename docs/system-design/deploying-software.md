---
title: "Deploying software: containers, Kubernetes, cloud and CI/CD"
description: "How code reaches production: containers, Kubernetes from the control loop up, cloud building blocks, CI/CD, deploy strategies and infrastructure as code."
seoTitle: "Deploying software: Docker, Kubernetes, cloud, CI/CD"
---

# Deploying software: containers, Kubernetes, cloud and CI/CD

**Deploying** is getting a specific version of your code running on machines you do not sit in front of, reachable by users, and replaceable by the next version without an outage. This chapter builds the modern toolchain for that from the ground up: containers package a program with everything it needs, Kubernetes keeps many copies of it running, cloud providers rent out the building blocks around it, and a CI/CD pipeline moves each change from a commit to production safely.

## Where this fits

[System design fundamentals](./fundamentals) drew boxes: load balancers, app servers, caches, queues, databases. This chapter is about how those boxes come into existence and how you change what runs inside them every day. It leans on [operating systems](../systems-and-theory/operating-systems) (a container is a process with extra kernel bookkeeping), on [TCP/IP and DNS](../concurrency-networking/tcp-ip-and-dns) (networks, prefixes and names), on [testing strategy](../software-engineering/testing-and-verification) (the tests a pipeline runs) and on [security fundamentals](../software-engineering/security-fundamentals) (secrets, least privilege, supply chain).

One idea organizes most of the chapter: **declare the state you want, and let a loop make reality match it.** Kubernetes controllers, Terraform and GitOps tools are all the same pattern at different scales. Once that pattern clicks, the long list of Kubernetes object types stops looking like trivia and starts looking like a set of small, specialized thermostats.

## What a process needs to run

Before containers, recall what it takes to run a program at all. When you type `python app.py`, the operating system has to find and provide:

| Need | Example | How it breaks |
|---|---|---|
| An executable and interpreter | `/usr/bin/python3.12` | Server has 3.9; your code uses a 3.12 feature |
| Libraries | `flask`, `libssl.so.3`, `libpq` | Different version installed, or missing entirely |
| Files at expected paths | `/etc/app/config.yaml`, a model file | Path exists on your laptop only |
| Environment and config | `DATABASE_URL`, locale, time zone | Unset in production, or pointing at the wrong place |
| The kernel and CPU | Linux system calls, x86-64 or ARM64 | Binary built for the wrong architecture |
| Other services | A database, a cache, an API | Not reachable from where the code now runs |
| Resources | Memory, CPU, open file limits, a free port | The new machine is smaller or the port is taken |

**"Works on my machine"** is what happens when any row differs between the machine where you tested and the machine where it runs. Your laptop accumulated years of installed packages, environment variables and files, and your code quietly depends on some of them. Nobody wrote that dependency down, so nobody reproduced it.

The historical fixes each pinned down more of the table. Language package managers pinned libraries. Configuration management tools (Puppet, Chef, Ansible) scripted the setup of whole servers, but servers still drifted as people logged in and changed things. **Virtual machine images** captured everything, including a full operating system, at the cost of gigabyte images and minute-long boots. **Containers** capture everything above the kernel, which turns out to be the sweet spot: almost all of the table, in an artifact that starts in well under a second.

## Containers

### A container is a process with a restricted view

A container is not a small virtual machine. It is an ordinary Linux process that the kernel has been told to lie to and to limit. Two kernel features do the work:

- **Namespaces control what a process can see.** Each namespace type gives a process its own private copy of one kind of global resource. In a new **PID** namespace the process sees itself as PID 1 and cannot see other processes. A **mount** namespace gives it its own filesystem tree, so its `/` can be the image's files. A **network** namespace gives it its own interfaces, IP address, routing table and port space, so two containers can both listen on port 8000. **UTS** gives it its own hostname, **IPC** its own shared-memory objects, **user** its own mapping of user IDs (root inside can be an unprivileged user outside), and **cgroup** and **time** namespaces virtualize those views too.
- **Control groups (cgroups) control how much a process can use.** A cgroup is a node in a kernel hierarchy with limits attached: CPU time per period, memory, number of processes, disk I/O. The kernel accounts every process in the group against those limits. Exceeding a CPU limit gets the process **throttled** (it waits for the next period). Exceeding a memory limit gets it **killed** by the out-of-memory killer.

Add a few more restrictions (dropped Linux capabilities, a seccomp filter that blocks dangerous system calls, a read-only root filesystem if you ask for it) and you have a container. You can build one by hand:

```bash
# A new PID namespace with its own /proc: the shell believes it is PID 1.
sudo unshare --pid --fork --mount-proc bash
ps aux                      # lists only bash and ps

# A cgroup (v2) that caps a shell at half a CPU and 256 MiB of memory.
sudo mkdir /sys/fs/cgroup/demo
echo "50000 100000" | sudo tee /sys/fs/cgroup/demo/cpu.max    # 50 ms of CPU per 100 ms
echo 256M          | sudo tee /sys/fs/cgroup/demo/memory.max
echo $$            | sudo tee /sys/fs/cgroup/demo/cgroup.procs # move this shell into it
```

Container runtimes (runc, crun, and the higher-level containerd and CRI-O that drive them) automate exactly these steps, plus unpacking the image and wiring up the network.

### Containers versus virtual machines

<figure>
<svg viewBox="0 0 360 230" width="360" role="img" aria-label="Left: virtual machines, each with an app, its libraries and a guest OS kernel, on a hypervisor, on hardware. Right: containers, each with an app and its libraries, sharing one host kernel through a container runtime, on hardware.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="8" y="30" width="78" height="26" rx="3"/><rect x="94" y="30" width="78" height="26" rx="3"/>
    <rect x="8" y="60" width="78" height="26" rx="3"/><rect x="94" y="60" width="78" height="26" rx="3"/>
    <rect x="8" y="90" width="78" height="26" rx="3" fill="currentColor" fill-opacity="0.12"/><rect x="94" y="90" width="78" height="26" rx="3" fill="currentColor" fill-opacity="0.12"/>
    <rect x="8" y="124" width="164" height="26" rx="3"/>
    <rect x="8" y="154" width="164" height="26" rx="3"/>
    <rect x="8" y="184" width="164" height="26" rx="3"/>
    <rect x="188" y="60" width="78" height="26" rx="3"/><rect x="274" y="60" width="78" height="26" rx="3"/>
    <rect x="188" y="90" width="78" height="26" rx="3"/><rect x="274" y="90" width="78" height="26" rx="3"/>
    <rect x="188" y="124" width="164" height="26" rx="3"/>
    <rect x="188" y="154" width="164" height="26" rx="3" fill="currentColor" fill-opacity="0.12"/>
    <rect x="188" y="184" width="164" height="26" rx="3"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="90" y="18" font-size="13">Virtual machines</text>
    <text x="270" y="18" font-size="13">Containers</text>
    <text x="47" y="47">app A</text><text x="133" y="47">app B</text>
    <text x="47" y="77">libs</text><text x="133" y="77">libs</text>
    <text x="47" y="107">guest OS</text><text x="133" y="107">guest OS</text>
    <text x="90" y="141">hypervisor</text>
    <text x="90" y="171">host OS</text>
    <text x="90" y="201">hardware</text>
    <text x="227" y="77">app A</text><text x="313" y="77">app B</text>
    <text x="227" y="107">libs</text><text x="313" y="107">libs</text>
    <text x="270" y="141">container runtime</text>
    <text x="270" y="171">one shared kernel</text>
    <text x="270" y="201">hardware</text>
  </g>
</svg>
<figcaption>A virtual machine carries its own kernel and talks to emulated hardware. A container carries only user-space files; every container on a host makes system calls into the same kernel, which uses namespaces and cgroups to keep them apart.</figcaption>
</figure>

| | Virtual machine | Container |
|---|---|---|
| What is isolated | Hardware is virtualized; each VM runs its own kernel | Kernel views (namespaces) and resource use (cgroups) |
| Start time | Seconds to minutes (boots an OS) | Milliseconds to seconds (starts a process) |
| Image size | Gigabytes | Megabytes to hundreds of megabytes |
| Isolation strength | Strong: an attacker must escape the hypervisor | Weaker: a kernel bug can break every container on the host |
| Runs a different OS kernel | Yes (Windows on a Linux host) | No: Linux containers need a Linux kernel |

The shared kernel is the whole trade. It is why containers are cheap and fast, and why they are a weaker security boundary. When you must run untrusted code (a cloud provider running strangers' functions, an agent sandbox), you get the best of both with **microVMs** such as Firecracker, which boot a minimal VM per workload in a fraction of a second, or with gVisor, which intercepts system calls in a user-space kernel. Most cloud "containers" for untrusted tenants actually run inside one of these. And since a container on a Mac or Windows laptop needs a Linux kernel, Docker Desktop quietly runs a Linux VM to host them.

### Images and layers

A **container image** is the filesystem the process will see plus a little metadata (the command to run, environment variables, the working directory, the user). It is stored as an ordered stack of **layers**. Each layer is a tar archive of the files that one build step added, changed or deleted. At run time a union filesystem (overlayfs on Linux) stacks the layers so the process sees one merged tree, and adds a thin **writable layer** on top for that one container.

<figure>
<svg viewBox="0 0 360 230" width="360" role="img" aria-label="Two containers, each with its own thin writable layer, share the same read-only image layers below: application code, installed dependencies, language runtime, and base OS files.">
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="20" y="14" width="150" height="28" rx="3" stroke-dasharray="5 3"/>
    <rect x="190" y="14" width="150" height="28" rx="3" stroke-dasharray="5 3"/>
    <rect x="20" y="60" width="320" height="28" rx="3"/>
    <rect x="20" y="94" width="320" height="28" rx="3"/>
    <rect x="20" y="128" width="320" height="28" rx="3"/>
    <rect x="20" y="162" width="320" height="28" rx="3" fill="currentColor" fill-opacity="0.12"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="95" y="33">container 1: writable</text>
    <text x="265" y="33">container 2: writable</text>
    <text x="180" y="79">COPY app/ (changes every commit)</text>
    <text x="180" y="113">RUN pip install (changes rarely)</text>
    <text x="180" y="147">Python runtime</text>
    <text x="180" y="181">base OS files (FROM)</text>
    <text x="180" y="214">read-only image layers, shared and cached</text>
  </g>
</svg>
<figcaption>Layers are read-only and shared. Ten containers from one image store the image once; each adds only its own small writable layer, which disappears when the container is deleted.</figcaption>
</figure>

Three properties follow from this design, and each one matters in practice:

1. **Layers are content-addressed.** Each layer, and the image as a whole, is identified by the SHA-256 digest of its contents. Two images that share a base share those layers on disk and over the network: pulling a new version of your app downloads only the layers that changed.
2. **Builds are cached layer by layer.** A build step is skipped if its inputs (the previous layer, the instruction, and any files it copies) are unchanged. Once one step's inputs change, that step and every step after it rebuild. Ordering your Dockerfile from least to most frequently changed is the single biggest build-speed win.
3. **Deleting a file in a later layer does not remove it from the image.** It adds a "whiteout" marker that hides the file, but the bytes remain in the earlier layer, downloadable by anyone who can pull the image. A secret copied in and deleted later is still leaked.

The cache rule is worth seeing in code. This model computes a cache key per layer the way a builder does, by chaining the parent's key with the instruction and the contents of any copied files:

```python
import hashlib

def layer_cache_keys(instructions, files):
    """One cache key per build step: hash(parent key, instruction, contents of copied files)."""
    keys, parent = [], ""
    for instruction in instructions:
        h = hashlib.sha256((parent + "|" + instruction).encode())
        if instruction.startswith("COPY "):
            source = instruction.split()[1]
            for path in sorted(files):
                if source == "." or path == source or path.startswith(source.rstrip("/") + "/"):
                    h.update(f"{path}={files[path]}".encode())
        parent = h.hexdigest()
        keys.append(parent)
    return keys

def steps_rebuilt(instructions, before, after):
    old, new = layer_cache_keys(instructions, before), layer_cache_keys(instructions, after)
    return [ins for ins, a, b in zip(instructions, old, new) if a != b]

v1 = {"requirements.txt": "flask==3.0.3", "app/main.py": "print('v1')"}
v2 = {"requirements.txt": "flask==3.0.3", "app/main.py": "print('v2')"}   # only app code changed

naive = ["FROM python:3.12-slim",
         "COPY . /srv",
         "RUN pip install -r /srv/requirements.txt",
         "CMD python /srv/app/main.py"]
ordered = ["FROM python:3.12-slim",
           "COPY requirements.txt /srv/",
           "RUN pip install -r /srv/requirements.txt",
           "COPY app /srv/app",
           "CMD python /srv/app/main.py"]

install = "RUN pip install -r /srv/requirements.txt"
assert install in steps_rebuilt(naive, v1, v2)          # every code edit reinstalls all packages
assert install not in steps_rebuilt(ordered, v1, v2)    # dependencies stay cached
assert steps_rebuilt(ordered, v1, v2) == ["COPY app /srv/app", "CMD python /srv/app/main.py"]
```

In the naive file, `COPY . /srv` copies the application code before the install step, so every code edit changes that layer's key and forces a full reinstall. Copying only the dependency manifest first keeps the slow step cached until the dependencies themselves change.

### Writing a good Dockerfile

```dockerfile
# syntax=docker/dockerfile:1
FROM python:3.12-slim

# System packages: update and install in ONE layer, then remove the package index.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libpq5 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt   # cached until requirements change

COPY app/ app/                                        # changes every commit, so it comes last

RUN useradd --uid 10001 --no-create-home appuser
USER appuser                                          # do not run as root
ENV PYTHONUNBUFFERED=1                                # logs reach stdout immediately
EXPOSE 8000
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "app.main:app"]   # exec form: receives SIGTERM directly
```

The practices behind each line:

- **Start from a small, specific base.** `python:3.12-slim` rather than `python:latest`. A smaller base means fewer packages with vulnerabilities, faster pulls and faster node startup. Pin the version so a rebuild next month gives the same result; for full reproducibility pin the base by digest.
- **Order steps by how often they change.** Base, system packages, dependencies, then your code.
- **Combine `apt-get update` with `apt-get install`.** In separate steps, the cached update layer can go stale while the install layer rebuilds against it.
- **Use a `.dockerignore`.** It keeps `.git`, virtual environments, local data and `.env` files out of the build context, which speeds builds, avoids cache busting and avoids leaking secrets.
- **Run as a non-root user.** If the process is compromised, root inside the container is one kernel bug away from root on the host.
- **Use the exec form of `CMD` (a JSON array).** The shell form `CMD gunicorn ...` runs your process under `/bin/sh -c`, and the shell, as PID 1, does not forward `SIGTERM`. Your server never hears that it should shut down, and is killed hard after the grace period.
- **One concern per container.** One main process whose lifetime is the container's lifetime. Run the web server and the background worker as two containers from the same image with different commands.
- **Never bake secrets into the image.** Pass them at run time. If the build needs a credential (to pull a private package), use a build secret mount (`RUN --mount=type=secret,...`) so it never lands in a layer.
- **Log to stdout and stderr.** The runtime collects them; do not write log files inside the container.

### Multi-stage builds

Building software needs compilers, headers and dev dependencies that running it does not. A **multi-stage build** uses one stage to build and copies only the result into a clean final stage:

```dockerfile
# Stage 1: the full Go toolchain, used only to compile.
FROM golang:1.22 AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download                                  # cached dependency layer
COPY . .
RUN CGO_ENABLED=0 go build -o /out/server ./cmd/server

# Stage 2: a minimal image with no shell and no package manager, just the binary.
FROM gcr.io/distroless/static-debian12
COPY --from=build /out/server /server
USER 65532:65532
ENTRYPOINT ["/server"]
```

The toolchain image is hundreds of megabytes; the final image is little more than the binary. Less in the image means less to download, less to scan and less for an attacker to use (there is not even a shell to drop into). The trade is debuggability: you cannot `exec` into a container that has no shell, so teams use ephemeral debug containers or a debug variant of the image instead.

### Registries, tags and digests

A **registry** stores and serves images over HTTP (Docker Hub, GitHub Container Registry, and each cloud's own: Amazon ECR, Google Artifact Registry). You `push` an image after building and nodes `pull` it before running. An image reference has two ways to name a version:

- A **tag** such as `shop/web:1.4.2` or `shop/web:3f9c2ab` is a mutable pointer. Anyone with push access can move it to different contents.
- A **digest** such as `shop/web@sha256:9b1f...` names the exact bytes. It cannot change.

Deploy by digest (or by immutable tags, such as the git commit hash, that your registry refuses to overwrite). Otherwise two nodes that pull `:latest` five minutes apart can run different code under the same name, and a rollback to "the previous tag" may not give you the previous bytes. Registries also scan images for known vulnerabilities, and signing tools record who built an image so a cluster can refuse unsigned ones; see [supply chain security](../software-engineering/security-fundamentals#supply-chain-security).

## Kubernetes from the ground up

Containers solve packaging. They do not decide which machine runs what, restart things that crash, spread traffic across copies, or replace version 1 with version 2 without dropping requests. Doing that by hand for hundreds of containers across dozens of machines is a full-time job. **Kubernetes** is a system that does that job: a cluster manager that runs containers across a fleet of machines (**nodes**) and keeps them in the state you declared. It descends from Google's internal Borg and Omega systems.

### The control loop and desired state

You never tell Kubernetes "start three containers". You tell it "there should be three", and it keeps that true. Every object you create has a **spec** (desired state, written by you) and a **status** (observed state, written by the system). For each kind of object, a **controller** runs a loop:

<figure>
<svg viewBox="0 0 340 220" width="340" role="img" aria-label="A control loop: observe the actual state, compare it with the desired state from the spec, act to reduce the difference, and repeat. The world, including crashes and humans, also changes the actual state.">
  <defs><marker id="dep-loop-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="110" y="10" width="120" height="40" rx="4" fill="currentColor" fill-opacity="0.12"/>
    <rect x="10" y="100" width="110" height="40" rx="4"/>
    <rect x="220" y="100" width="110" height="40" rx="4"/>
    <rect x="110" y="170" width="120" height="40" rx="4"/>
    <path d="M170 50 L250 98" marker-end="url(#dep-loop-arrow)"/>
    <path d="M275 140 L215 170" marker-end="url(#dep-loop-arrow)"/>
    <path d="M110 190 L65 142" marker-end="url(#dep-loop-arrow)"/>
    <path d="M120 120 L218 120" marker-end="url(#dep-loop-arrow)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="170" y="28">desired state</text><text x="170" y="43">(spec, from you)</text>
    <text x="65" y="118">observe actual</text><text x="65" y="133">(status)</text>
    <text x="275" y="118">compare</text><text x="275" y="133">(diff)</text>
    <text x="170" y="188">act to shrink</text><text x="170" y="203">the difference</text>
  </g>
</svg>
<figcaption>Every controller is a thermostat: read the goal, read reality, take one step toward the goal, repeat forever. Crashes, node failures and people change reality; the loop does not care why it differs, only that it does.</figcaption>
</figure>

Two design choices make this robust:

- **Level-triggered, not edge-triggered.** A controller acts on the current difference between spec and status ("there are 2 pods and there should be 3"), not on events ("a pod died"). Events can be lost when a controller restarts or a network blips. A difference cannot be lost: the next pass of the loop sees it.
- **Idempotent actions.** Running the loop twice on the same state does the same thing as running it once. So the loop can run often, be restarted at any time, and run as a fresh process that knows nothing except what it reads.

The difference between the two triggering styles is easy to demonstrate. Below, pods die at random and the notifications of their deaths are sometimes lost. One controller replaces a pod per notification; the other compares the count with the goal:

```python
import random

def simulate_controllers(desired=5, ticks=30, chaos_until=15, drop_rate=0.3, seed=1):
    rng = random.Random(seed)
    alive = {"edge-triggered": desired, "level-triggered": desired}
    for t in range(ticks):
        for style in alive:
            deaths = sum(rng.random() < 0.2 for _ in range(alive[style])) if t < chaos_until else 0
            alive[style] -= deaths
            if style == "edge-triggered":
                heard = sum(rng.random() >= drop_rate for _ in range(deaths))
                alive[style] += heard                    # one replacement per event received
            else:
                alive[style] += desired - alive[style]   # compare full state with the goal
    return alive

result = simulate_controllers()
assert result["level-triggered"] == 5      # converges no matter which events were lost
assert result["edge-triggered"] < 5        # every lost event is a permanent shortfall
```

A real ReplicaSet controller is barely more complicated: count the healthy pods that match its label selector, create the missing ones or delete the extras.

```python
def reconcile_replicaset(desired, pods, new_pod):
    """One pass: returns the actions that move the pod list toward `desired` healthy pods."""
    actions = [("delete", p["name"]) for p in pods if p["phase"] == "Failed"]
    healthy = [p for p in pods if p["phase"] != "Failed"]
    if len(healthy) < desired:
        actions += [("create", new_pod()) for _ in range(desired - len(healthy))]
    else:
        actions += [("delete", p["name"]) for p in healthy[desired:]]
    return actions

def apply_actions(pods, actions):
    for kind, arg in actions:
        pods = pods + [arg] if kind == "create" else [p for p in pods if p["name"] != arg]
    return pods

def test_replicaset_converges_and_is_idempotent():
    names = iter(range(1000))
    new_pod = lambda: {"name": f"web-{next(names)}", "phase": "Running"}
    pods = [new_pod(), {"name": "old", "phase": "Failed"}]
    pods = apply_actions(pods, reconcile_replicaset(3, pods, new_pod))
    assert len(pods) == 3 and all(p["phase"] == "Running" for p in pods)
    assert reconcile_replicaset(3, pods, new_pod) == []      # at the goal: nothing to do
    pods = apply_actions(pods, reconcile_replicaset(1, pods, new_pod))   # scale down
    assert len(pods) == 1
```

### Pods

A **pod** is the smallest thing Kubernetes schedules: one or more containers that always run together on the same node, share one network namespace (one IP address, so they reach each other on `localhost`) and can share volumes. Most pods have one container. Extra containers are **sidecars** that help the main one (a log shipper, a proxy), or **init containers** that run to completion before the main container starts (wait for a database, run a setup step).

Pods are **disposable**. They are not repaired or moved; they are replaced, and the replacement has a new name and a new IP address. Anything that must survive a pod (data, sessions) lives outside it, which is the same [statelessness](./fundamentals#statelessness-makes-scaling-out-easy) that makes scaling out easy. You almost never create pods directly; you create a controller that creates them.

When a pod is deleted (during a deploy, a scale-down or a node drain), two things start at the same time. Kubernetes begins removing the pod from the load-balancing endpoints, and the kubelet runs the pod's `preStop` hook if it has one, then sends `SIGTERM` to its containers, waits up to `terminationGracePeriodSeconds` (30 seconds by default) and finally sends `SIGKILL`. A well-behaved server stops accepting new connections on `SIGTERM`, finishes in-flight requests and exits. Because endpoint removal takes a moment to reach every node and load balancer, a short `preStop` sleep is a common way to let them catch up before the server stops listening.

### Deployments and ReplicaSets

A **ReplicaSet** keeps N identical pods running from one pod template. A **Deployment** manages ReplicaSets to give you versioned updates. When you change the Deployment's pod template (usually the image), the Deployment controller creates a new ReplicaSet for the new template and gradually scales it up while scaling the old one down. Old ReplicaSets are kept at zero replicas (ten of them by default) so that rolling back is just scaling an old one up again: `kubectl rollout undo deployment/web`.

Two knobs bound a rolling update:

- **`maxSurge`**: how many pods above the desired count may exist during the update (default 25%, rounded up).
- **`maxUnavailable`**: how many pods below the desired count may be not ready (default 25%, rounded down).

With 4 replicas and the defaults, the update may run up to 5 pods and must keep at least 3 ready. Setting `maxUnavailable: 0` and `maxSurge: 1` never drops below full capacity but updates one pod at a time; larger values go faster but either need spare capacity or accept reduced capacity. Both cannot be zero, or the update could never take a step. If new pods never become ready, the update stalls within those bounds (old pods keep serving), and after `progressDeadlineSeconds` the Deployment is marked as failed. Kubernetes reports the failure; your pipeline decides to roll back.

The simulation below runs a rolling update as a control loop and checks both budgets after every step. The bad version never passes its readiness probe, and the loop rolls back:

```python
import math

def rolling_limits(replicas, max_surge="25%", max_unavailable="25%"):
    """Returns (most pods allowed in total, fewest ready pods allowed)."""
    def resolve(value, round_up):
        if isinstance(value, str) and value.endswith("%"):
            exact = replicas * int(value[:-1]) / 100
            return math.ceil(exact) if round_up else math.floor(exact)
        return value
    surge, unavailable = resolve(max_surge, True), resolve(max_unavailable, False)
    if surge == 0 and unavailable == 0:
        raise ValueError("maxSurge and maxUnavailable cannot both be 0")
    return replicas + surge, replicas - unavailable

assert rolling_limits(4) == (5, 3)
assert rolling_limits(10) == (13, 8)     # 2.5 surges up to 3, 2.5 unavailable rounds down to 2

def rolling_update(replicas, old, new, new_is_healthy, startup_ticks=2, deadline=6, **limits):
    max_total, min_ready = rolling_limits(replicas, **limits)
    pods = [{"v": old, "age": startup_ticks} for _ in range(replicas)]
    def ready(p):
        return p["age"] >= startup_ticks and (p["v"] != new or new_is_healthy)
    target, best, stalled, timeline = new, 0, 0, []
    for _ in range(100):
        # 1. Scale up the target version inside the surge budget.
        room = min(max_total - len(pods), replicas - sum(p["v"] == target for p in pods))
        pods += [{"v": target, "age": 0} for _ in range(max(room, 0))]
        # 2. Scale down other versions: unready ones freely, ready ones only while min_ready holds.
        for p in [p for p in pods if p["v"] != target and not ready(p)]:
            pods.remove(p)
        for p in [p for p in pods if p["v"] != target]:
            if sum(map(ready, pods)) - 1 >= min_ready:
                pods.remove(p)
        # 3. Time passes: containers start and readiness probes run.
        for p in pods:
            p["age"] += 1
        n_ready = sum(map(ready, pods))
        assert len(pods) <= max_total and n_ready >= min_ready      # both budgets hold, always
        timeline.append((sum(p["v"] == old for p in pods), sum(p["v"] == new for p in pods), n_ready))
        if len(pods) == replicas and all(p["v"] == target and ready(p) for p in pods):
            return ("complete" if target == new else "rolled back"), timeline
        # 4. Progress deadline: no newly ready pod of the new version for `deadline` ticks.
        new_ready = sum(p["v"] == new and ready(p) for p in pods)
        best, stalled = (new_ready, 0) if new_ready > best else (best, stalled + 1)
        if target == new and stalled >= deadline:
            target = old                                            # roll back
    raise RuntimeError("did not converge")

status, timeline = rolling_update(4, "v1", "v2", new_is_healthy=True)
assert status == "complete"
# Each row is (old pods, new pods, ready pods) after one step.
assert timeline == [(3, 1, 3), (3, 2, 4), (2, 2, 4), (1, 3, 3), (1, 4, 4), (0, 4, 4)]

status, timeline = rolling_update(4, "v1", "v2", new_is_healthy=False)
assert status == "rolled back"
assert min(ready for _, _, ready in timeline) == 3   # a broken release never cost more than 1 pod

def test_surge_and_unavailable_trade_speed_for_capacity():
    careful = rolling_update(4, "v1", "v2", True, max_surge=1, max_unavailable=0)[1]
    fast = rolling_update(4, "v1", "v2", True, max_surge="50%", max_unavailable="50%")[1]
    assert min(r for _, _, r in careful) == 4        # never below full capacity
    assert len(fast) < len(careful)                  # but the aggressive setting finishes sooner
    assert min(r for _, _, r in fast) == 2
```

Notice what the failing case shows. The broken version got two pods created, neither ever became ready, so the controller was not allowed to remove more old pods, and the service kept running on three. Readiness probes are what make that safety automatic.

### Services and Ingress

Pods come and go with new IP addresses, so clients need a stable address. A **Service** is a stable virtual IP and DNS name in front of a set of pods chosen by a **label selector** (for example `app: web`). Kubernetes keeps a list of the ready pods that match (an **EndpointSlice**), and `kube-proxy` on every node programs packet-forwarding rules so that traffic to the Service IP is spread across those pods. Inside the cluster, other pods simply call `http://web` (or the full name `web.shop.svc.cluster.local`), resolved by the cluster's DNS.

| Service type | Reachable from | Typical use |
|---|---|---|
| `ClusterIP` (default) | Inside the cluster only | Service-to-service calls |
| `NodePort` | A fixed port on every node's IP | Rarely used directly; a building block |
| `LoadBalancer` | The internet, via a cloud load balancer the cluster provisions | Exposing one service at layer 4 |
| Headless (`clusterIP: None`) | DNS returns the pod IPs themselves | StatefulSets, clients that pick their own replica |

An **Ingress** is layer 7 routing (see [load balancing](./fundamentals#layer-4-and-layer-7)): one external entry point that routes HTTP requests to Services by host name and path (`shop.example.com/api` to the `api` Service, everything else to `web`) and usually terminates TLS. An Ingress object is only configuration; an **ingress controller** (such as ingress-nginx or a cloud provider's) must be installed to act on it. The newer **Gateway API** is the more expressive successor that splits the same job into roles for platform teams and app teams.

### ConfigMaps and Secrets

Configuration that varies between environments lives outside the image, so one image can run in staging and production. A **ConfigMap** holds non-secret key-value configuration; a **Secret** holds credentials. Pods consume both as environment variables or as files mounted into the container.

Two facts surprise people. First, a Secret's values are only **base64-encoded**, which is an encoding, not encryption. Protection comes from access control (RBAC rules on who can read Secrets), from enabling encryption at rest for the cluster's datastore, or from keeping the real values in an external secret manager and syncing them in. Second, environment variables are read once at process start: changing a ConfigMap does not change a running pod's environment. Mounted files are updated eventually, but most applications only read config at startup anyway, so the usual practice is to roll the Deployment after a config change.

### Probes

The kubelet checks each container with up to three kinds of **probe** (an HTTP request, a TCP connection or a command), each with its own consequence:

- **Readiness**: "Can this pod take traffic right now?" Failing removes the pod from Service endpoints but leaves it running. Use it for warm-up, temporary overload, and during shutdown.
- **Liveness**: "Is this process stuck beyond recovery?" Failing restarts the container. Use it only for states that a restart actually fixes, such as a deadlock.
- **Startup**: "Has it finished starting?" Until it passes, liveness and readiness are not run, so a slow-starting app is not killed for being slow.

The classic mistake is a liveness probe that checks dependencies. If the database is slow, every pod fails liveness at once, every pod restarts at once, and a slow database becomes a total outage plus a thundering herd of reconnecting clients. Liveness should check only the process itself. Readiness may consider dependencies, carefully.

### Resource requests and limits

Each container can declare **requests** and **limits** for CPU and memory:

- **Requests** are what the scheduler reserves. A pod is placed only on a node whose unreserved capacity covers its requests. Requests are also what the container is guaranteed under contention.
- **Limits** are enforced by cgroups at run time. Over the CPU limit, the container is **throttled**: it simply gets no more CPU this period, which shows up as latency. Over the memory limit, it is **OOM-killed** and restarted, which shows up as `OOMKilled` and restart counts.

CPU is measured in cores, with `250m` meaning a quarter of a core; memory in bytes, with `512Mi` meaning 512 mebibytes. The asymmetry matters: CPU is compressible (being short of it makes you slow), memory is not (being short of it kills you). A common configuration therefore sets memory requests and limits and sets a CPU request with no CPU limit, so pods can use idle CPU without being throttled.

Requests and limits also give each pod a **quality of service class**: **Guaranteed** (requests equal limits for every container), **Burstable** (some requests set) or **BestEffort** (nothing set). When a node runs short of memory, the kubelet evicts BestEffort pods first, then Burstable pods using more than they requested.

### Autoscaling with the HPA

A **HorizontalPodAutoscaler** (HPA) adjusts a Deployment's replica count to keep a metric near a target. For CPU, the metric is average usage as a percentage of the CPU **request**, which is one more reason requests must be realistic. Its core rule is proportional:

$$
\text{desired} = \left\lceil \text{current} \times \frac{\text{current metric}}{\text{target metric}} \right\rceil
$$

If 4 pods average 90% of their CPU request and the target is 60%, the HPA asks for $\lceil 4 \times 90/60 \rceil = 6$ pods, which would bring the average back to about 60% if load stays constant. It skips changes when the ratio is within a tolerance (10% by default) of 1, clamps to the configured minimum and maximum, and by default waits through a stabilization window before scaling down so that a brief dip does not remove capacity that is needed a minute later.

```python
def hpa_desired_replicas(current, metric, target, min_replicas, max_replicas, tolerance=0.1):
    ratio = metric / target
    if abs(ratio - 1) <= tolerance:
        return current                                  # close enough: do nothing
    desired = -(-current * metric // target)            # ceiling division on integers
    return max(min_replicas, min(max_replicas, desired))

assert hpa_desired_replicas(4, 90, 60, 2, 20) == 6      # busy: scale out
assert hpa_desired_replicas(4, 63, 60, 2, 20) == 4      # within tolerance: hold
assert hpa_desired_replicas(6, 20, 60, 2, 20) == 2      # quiet: scale in, but not below min
assert hpa_desired_replicas(10, 300, 60, 2, 20) == 20   # capped at max
```

The HPA adds pods; something must add nodes when pods no longer fit. A **cluster autoscaler** (or a node provisioner such as Karpenter) watches for pods stuck as unschedulable and adds machines, and removes underused ones. Scaling out therefore has two delays stacked: pod startup (seconds) and, when the cluster is full, node startup (often a minute or more). Keep some headroom if traffic spikes are sharp.

### StatefulSets, DaemonSets and Jobs

Deployments assume every pod is interchangeable. Other workloads do not fit that mold:

- A **StatefulSet** runs pods with **stable identities**: names `db-0`, `db-1`, `db-2` that survive rescheduling, a stable DNS name for each through a headless Service, and a separate persistent volume per pod created from a template, which reattaches to the replacement pod with the same name. Pods start in order and stop in reverse order. This is what clustered databases and consensus systems need, since a replica's identity and its data must stay together. Running databases on Kubernetes is possible with these tools, but a managed database service is usually less work.
- A **DaemonSet** runs exactly one pod on every node (or every matching node): log collectors, monitoring agents, network plugins.
- A **Job** runs pods until a given number of them complete successfully, retrying failures up to a `backoffLimit`, with optional `parallelism`. A **CronJob** creates Jobs on a schedule. Database migrations, batch reports and model training runs are Jobs.

### What the control plane does

Kubernetes itself is a handful of programs. The **control plane** decides; the **nodes** run workloads.

<figure>
<svg viewBox="0 0 360 290" width="360" role="img" aria-label="The API server in the middle stores all objects in etcd. kubectl, the scheduler, the controller manager and the kubelet on each node all talk only to the API server, watching for changes and writing updates.">
  <defs><marker id="dep-cp-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="125" y="120" width="110" height="40" rx="4" fill="currentColor" fill-opacity="0.12"/>
    <rect x="135" y="230" width="90" height="40" rx="16"/>
    <rect x="130" y="12" width="100" height="34" rx="4"/>
    <rect x="8" y="70" width="104" height="40" rx="4"/>
    <rect x="248" y="70" width="104" height="40" rx="4"/>
    <rect x="8" y="190" width="104" height="44" rx="4"/>
    <rect x="248" y="190" width="104" height="44" rx="4"/>
    <path d="M180 46 L180 118" marker-end="url(#dep-cp-arrow)"/>
    <path d="M180 160 L180 228" marker-end="url(#dep-cp-arrow)"/>
    <path d="M112 98 L127 122" marker-end="url(#dep-cp-arrow)"/>
    <path d="M248 98 L233 122" marker-end="url(#dep-cp-arrow)"/>
    <path d="M112 200 L127 158" marker-end="url(#dep-cp-arrow)"/>
    <path d="M248 200 L233 158" marker-end="url(#dep-cp-arrow)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="180" y="34">kubectl / CI</text>
    <text x="180" y="138">API server</text><text x="180" y="153">(the only door)</text>
    <text x="180" y="254">etcd</text>
    <text x="60" y="88">scheduler</text><text x="60" y="103">(picks nodes)</text>
    <text x="300" y="88">controller</text><text x="300" y="103">manager</text>
    <text x="60" y="208">node 1: kubelet</text><text x="60" y="224">+ runtime</text>
    <text x="300" y="208">node 2: kubelet</text><text x="300" y="224">+ runtime</text>
  </g>
</svg>
<figcaption>Everything talks to the API server and nothing talks to anything else. Each component watches the objects it cares about, does its one job, and writes the result back. Arrows show who initiates the connection.</figcaption>
</figure>

- **kube-apiserver** is the front door. It authenticates and authorizes every request, validates objects, runs admission checks (policies that can reject or modify objects) and stores them. It is the only component that reads or writes the datastore. Clients **watch** it to receive a stream of changes rather than polling.
- **etcd** is a strongly consistent key-value store, replicated with the Raft consensus protocol (see [replication](./fundamentals#replication)), that holds every object. If etcd is lost without a backup, the cluster forgets what it was supposed to be running.
- **kube-scheduler** watches for pods with no node assigned. For each it **filters** out nodes that cannot run it (not enough unreserved CPU or memory, wrong architecture, taints the pod does not tolerate, affinity rules) and **scores** the rest (spreading replicas across nodes and zones, packing efficiency), then records its choice. It only writes a decision; it starts nothing.
- **kube-controller-manager** runs the built-in controllers in one process: Deployment, ReplicaSet, StatefulSet, Job, Node (notices dead nodes), EndpointSlice (keeps Service endpoints current), and more.
- **cloud-controller-manager** talks to the cloud provider: creates load balancers for `LoadBalancer` Services, labels nodes with their zone, removes nodes whose VMs are gone.

On each node:

- The **kubelet** watches for pods assigned to its node, asks the **container runtime** (containerd or CRI-O, through the Container Runtime Interface) to pull images and start containers, runs probes, and reports status back.
- **kube-proxy** (or a networking plugin that replaces it) programs the forwarding rules that implement Services. A **CNI plugin** gives each pod its IP address and connects pods across nodes.

Follow one `kubectl apply` of a Deployment through the system and every piece has a single, small job:

1. The API server validates the Deployment and stores it in etcd.
2. The Deployment controller sees a Deployment without a matching ReplicaSet and creates one.
3. The ReplicaSet controller sees a ReplicaSet with 0 of 4 pods and creates 4 pod objects, with no node yet.
4. The scheduler sees 4 unscheduled pods and assigns each a node.
5. Each node's kubelet sees a pod assigned to it, pulls the image and starts the container.
6. The readiness probe passes; the kubelet marks the pod ready.
7. The EndpointSlice controller adds the pod's IP to the Service; kube-proxy on every node updates its rules. Traffic flows.

No component called another. Each reacted to state it observed, which is why any of them can crash and restart mid-sequence without breaking it.

A last note on vocabulary: a Kubernetes **namespace** (such as `shop` or `staging`) is a naming and access-control scope for objects in the API. It has nothing to do with Linux namespaces, despite the name.

### A worked deployment

Here is a complete, realistic set of manifests for a stateless web service. Read it top to bottom; each block is explained below.

```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: web-config
  namespace: shop
data:
  LOG_LEVEL: info
  FEATURE_NEW_CHECKOUT: "false"
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: web
  namespace: shop
spec:
  # no "replicas": the HorizontalPodAutoscaler below owns the count
  revisionHistoryLimit: 5
  selector:
    matchLabels: { app: web }
  strategy:
    type: RollingUpdate
    rollingUpdate: { maxSurge: 1, maxUnavailable: 0 }
  template:
    metadata:
      labels: { app: web }
    spec:
      terminationGracePeriodSeconds: 30
      securityContext: { runAsNonRoot: true }
      containers:
        - name: web
          image: registry.example.com/shop/web:3f9c2ab   # immutable tag = git commit
          ports:
            - containerPort: 8000
          envFrom:
            - configMapRef: { name: web-config }
          env:
            - name: DATABASE_URL
              valueFrom:
                secretKeyRef: { name: web-secrets, key: database-url }
          resources:
            requests: { cpu: 250m, memory: 256Mi }
            limits: { memory: 512Mi }
          startupProbe:
            httpGet: { path: /healthz, port: 8000 }
            periodSeconds: 2
            failureThreshold: 30            # up to 60 s to start
          readinessProbe:
            httpGet: { path: /ready, port: 8000 }
            periodSeconds: 5
          livenessProbe:
            httpGet: { path: /healthz, port: 8000 }
            periodSeconds: 10
            failureThreshold: 3
          lifecycle:
            preStop:
              exec: { command: ["sleep", "5"] }   # let load balancers drop this pod first
---
apiVersion: v1
kind: Service
metadata:
  name: web
  namespace: shop
spec:
  selector: { app: web }
  ports:
    - port: 80
      targetPort: 8000
---
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: web
  namespace: shop
spec:
  ingressClassName: nginx
  tls:
    - hosts: [shop.example.com]
      secretName: shop-tls
  rules:
    - host: shop.example.com
      http:
        paths:
          - path: /
            pathType: Prefix
            backend:
              service:
                name: web
                port: { number: 80 }
---
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: web
  namespace: shop
spec:
  scaleTargetRef: { apiVersion: apps/v1, kind: Deployment, name: web }
  minReplicas: 4
  maxReplicas: 20
  metrics:
    - type: Resource
      resource:
        name: cpu
        target: { type: Utilization, averageUtilization: 60 }
```

Walking through it:

- **ConfigMap** holds the non-secret settings, injected as environment variables by `envFrom`. The database URL comes from a Secret named `web-secrets` that is created separately (by a secret manager integration, never committed to git).
- **Deployment.** The `selector` must match the pod template's labels; that label is how the Deployment, its ReplicaSets and the Service all find these pods. `maxSurge: 1, maxUnavailable: 0` means updates never reduce serving capacity. `replicas` is left out because the HPA sets it; if it were in the file, every `kubectl apply` would reset the count and fight the autoscaler.
- **Image** is pinned to an immutable tag built from the commit, so the manifest names exact bytes and a rollback is a one-line change.
- **Resources** reserve a quarter core and 256 MiB for scheduling, cap memory at 512 MiB, and leave CPU unlimited to avoid throttling. The HPA's 60% target refers to the 250m request.
- **Probes.** Startup allows up to 60 seconds to boot. Readiness at `/ready` gates traffic. Liveness at `/healthz` checks only that the process responds, not its dependencies.
- **preStop** sleeps 5 seconds so the pod leaves the Service endpoints before the server receives `SIGTERM`; the 30-second grace period then covers in-flight requests. The `sleep` command must exist in the image.
- **Service** gives the pods one stable in-cluster name, `web`, on port 80.
- **Ingress** routes `shop.example.com` to that Service and terminates TLS with the certificate in the `shop-tls` Secret.
- **HPA** keeps between 4 and 20 replicas, aiming for 60% average CPU use relative to requests.

You would apply this with `kubectl apply -f web.yaml`, watch with `kubectl rollout status deployment/web -n shop`, and inspect problems with `kubectl describe pod` (events such as failed image pulls or failed probes) and `kubectl logs`.

## Cloud building blocks

A cloud provider rents you the boxes from [System design fundamentals](./fundamentals) as services, billed by usage, created through an API. The names differ by provider; the concepts do not. Learn the concept, then map the name.

| Building block | What you get | AWS | Google Cloud |
|---|---|---|---|
| Virtual machines | A VM of chosen CPU, memory and GPU | EC2 | Compute Engine |
| Managed Kubernetes | A hosted control plane, your nodes | EKS | GKE |
| Serverless containers | Run a container image without managing nodes | ECS on Fargate, App Runner | Cloud Run |
| Serverless functions | Run a function per event, billed per invocation | Lambda | Cloud Run functions |
| Object storage | Unlimited files by key over HTTP | S3 | Cloud Storage |
| Block storage | A network disk attached to one VM | EBS | Persistent Disk |
| Managed relational DB | Postgres or MySQL with backups, failover, patching | RDS, Aurora | Cloud SQL, AlloyDB, Spanner |
| Managed NoSQL | Key-value or document store | DynamoDB | Firestore, Bigtable |
| Queues and pub/sub | Durable messages between services | SQS, SNS | Pub/Sub, Cloud Tasks |
| Load balancers | Layer 4 and layer 7 traffic distribution | Elastic Load Balancing (ALB, NLB) | Cloud Load Balancing |
| CDN | Edge caching near users | CloudFront | Cloud CDN |
| DNS | Hosted zones and records | Route 53 | Cloud DNS |
| Identity and access | Who may call which API on what | IAM | IAM |
| Secrets | Encrypted secret storage with audit logs | Secrets Manager | Secret Manager |
| Private networking | Your own isolated network | VPC | VPC |
| Container registry | Store and serve images | ECR | Artifact Registry |

Azure has equivalents for every row (Virtual Machines, AKS, Blob Storage, Service Bus, Entra ID and so on).

### Compute: a spectrum of control

Compute options form a spectrum. At one end, **VMs** give you a whole machine: anything runs, and you patch the OS, size the fleet and pay while idle. **Managed Kubernetes** gives you a cluster API: you manage workloads and usually nodes, the provider runs the control plane. **Serverless containers** take a container image and run it, scaling with requests, often down to zero. **Serverless functions** take a single function and run it per event.

Moving toward serverless means less operations work and paying only for use, in exchange for less control: execution time limits, **cold starts** (the first request after idle waits for an instance to start), limited choice of hardware, and a per-request price that becomes expensive at high steady load. A common rule of thumb: serverless for spiky or low traffic and glue code, containers on Kubernetes or VMs for steady heavy traffic, GPUs and anything needing long-lived connections or local state.

### Storage: object, block and file

- **Object storage** stores immutable blobs by key (`uploads/2026/12/photo.jpg`) behind an HTTP API, with effectively unlimited capacity, high durability through replication, and cheap storage classes for cold data. You cannot edit part of an object in place or mount it as a normal filesystem efficiently. Use it for user uploads, backups, logs, data lakes, model weights and build artifacts. Clients can upload and download directly with short-lived **presigned URLs**, so large files never pass through your servers.
- **Block storage** is a network-attached disk: a raw device that one VM formats with a filesystem. It is what databases on VMs and Kubernetes persistent volumes use. It lives in one availability zone, so a pod using it is tied to that zone.
- **File storage** is a shared network filesystem (NFS) that many machines mount at once. Convenient, slower and pricier than the other two.

### Managed databases and queues

A **managed database** runs a standard engine for you: provisioning, automatic backups with point-in-time recovery, replicas, failover to a standby in another zone, and patching. You still own the schema, queries, indexes and capacity planning ([SQL in practice](./sql-in-practice) applies unchanged). For most teams this is the right default; running your own database well is a specialty.

**Managed queues and pub/sub** give you the [message queues](./fundamentals#message-queues-and-streams) of the fundamentals chapter without operating brokers. A queue (SQS, Cloud Tasks) hands each message to one consumer, with a visibility timeout and redelivery if the consumer does not acknowledge it, so consumers must be idempotent. A pub/sub topic (SNS, Pub/Sub) fans each message out to every subscriber. Managed streaming (Kinesis, managed Kafka) keeps an ordered, replayable log.

### Load balancers and CDNs

Cloud **load balancers** are the [layer 4 and layer 7 balancers](./fundamentals#load-balancing) as a service: health checks, TLS termination with managed certificates, cross-zone distribution, and for layer 7, routing by host and path. A Kubernetes `LoadBalancer` Service or Ingress usually creates one for you. A **CDN** caches static assets and cacheable responses at edge locations close to users ([content delivery networks](./fundamentals#content-delivery-networks)), and is also the first line of defense against traffic floods.

### Identity and least privilege

**IAM** (identity and access management) decides who may do what to which resource. The pieces are the same everywhere: **principals** (users, groups, and the **service identities** that machines use), **permissions** on actions (`s3:GetObject`, `storage.objects.get`), **resources** they apply to, and **policies** or **roles** that bundle them and are attached to principals.

The rule is [least privilege](../software-engineering/security-fundamentals#least-privilege-and-defense-in-depth): every principal gets exactly the permissions its job needs. A service that reads uploads gets read access to one bucket, not `s3:*` on everything. In practice:

- **Workloads get identities, not keys.** A VM, function or Kubernetes service account assumes a role and receives short-lived credentials automatically (instance roles, workload identity). No long-lived access keys in environment variables or images.
- **CI gets short-lived credentials too**, through OIDC federation: the CI system proves "this is the main branch of this repository" and receives a token scoped to deploying, which expires in minutes.
- **Separate accounts or projects per environment.** A bug or a leaked credential in staging then cannot touch production.
- **Humans use single sign-on and elevate temporarily** for production access, with every action in the audit log.

### Networks: VPCs and subnets

A **VPC** (virtual private cloud) is your own private network inside the provider: an address range such as `10.0.0.0/16` (see [addresses and prefixes](../concurrency-networking/tcp-ip-and-dns#addresses-and-prefixes)), divided into **subnets**. On AWS a VPC belongs to one region and each subnet lives in one availability zone; on Google Cloud a VPC is global and subnets are regional. The standard layout:

- **Public subnets** have a route to an internet gateway. Only load balancers (and perhaps a bastion host) live here.
- **Private subnets** have no inbound route from the internet. App servers, Kubernetes nodes and databases live here. For outbound access (calling external APIs, pulling packages) they go through a **NAT gateway**, which allows outbound connections only.
- **Security groups** (AWS) or **firewall rules** (Google Cloud) are allow-lists on traffic: "the database accepts port 5432 only from the app servers' group". Combined with private subnets, this means a database is unreachable from the internet even if its password leaks.
- **Private endpoints** let workloads reach managed services (object storage, the container registry) without traffic leaving the provider's network, which is both safer and avoids NAT charges.

Spread every tier across at least two availability zones (separate data centers in one region) so that one zone failing removes capacity, not the service.

## CI/CD: from commit to production

**Continuous integration** (CI) means every change is merged into the main branch frequently and verified automatically by building it and running the tests. **Continuous delivery** (CD) means every change that passes is automatically turned into a deployable artifact and could be released with one approval. **Continuous deployment** goes one step further: every passing change is released to production automatically, with no human gate.

### The pipeline

<figure>
<svg viewBox="0 0 360 300" width="360" role="img" aria-label="A pipeline: commit, then build and unit tests, then an image tagged with the commit pushed to a registry, then deploy to staging and run integration tests, then a production canary, then full rollout. A failure at any stage stops the pipeline.">
  <defs><marker id="dep-ci-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="60" y="8" width="240" height="32" rx="4"/>
    <rect x="60" y="58" width="240" height="32" rx="4"/>
    <rect x="60" y="108" width="240" height="32" rx="4" fill="currentColor" fill-opacity="0.12"/>
    <rect x="60" y="158" width="240" height="32" rx="4"/>
    <rect x="60" y="208" width="240" height="32" rx="4"/>
    <rect x="60" y="258" width="240" height="32" rx="4"/>
    <path d="M180 40 L180 56" marker-end="url(#dep-ci-arrow)"/>
    <path d="M180 90 L180 106" marker-end="url(#dep-ci-arrow)"/>
    <path d="M180 140 L180 156" marker-end="url(#dep-ci-arrow)"/>
    <path d="M180 190 L180 206" marker-end="url(#dep-ci-arrow)"/>
    <path d="M180 240 L180 256" marker-end="url(#dep-ci-arrow)"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="180" y="29">commit merged to main</text>
    <text x="180" y="79">build, lint, unit tests</text>
    <text x="180" y="129">image :sha pushed to registry</text>
    <text x="180" y="179">deploy to staging, integration tests</text>
    <text x="180" y="229">production canary, watch metrics</text>
    <text x="180" y="279">full rollout (or automatic rollback)</text>
  </g>
</svg>
<figcaption>Build the artifact once (shaded), then promote that same artifact through each environment. Only configuration differs between staging and production.</figcaption>
</figure>

The principles that make a pipeline trustworthy:

- **Build once, promote the same artifact.** The image tested in staging must be byte-for-byte the one that reaches production, identified by digest. Rebuilding per environment means production runs something that was never tested.
- **Every artifact traces to a commit.** Tag images with the commit hash (see [git internals](../software-engineering/git-internals)), so "what is running?" has an exact answer and every incident starts from a known diff.
- **Fast feedback.** Run the cheap checks first (lint, unit tests) and keep the main stage to roughly ten minutes. A slow pipeline makes people batch changes, and big batches are what make deploys risky.
- **The pipeline is code.** It lives in the repository, is reviewed like code, and runs the same way for everyone.
- **Production is verified, not assumed.** After deploying, smoke tests and metrics decide whether the rollout continues.

A minimal pipeline in GitHub Actions syntax (registry login and cluster credentials omitted):

```yaml
name: ci
on:
  pull_request:
  push:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12" }
      - run: pip install -r requirements.txt
      - run: python -m pytest -q

  image:
    needs: test
    if: github.ref == 'refs/heads/main'      # only main produces releasable artifacts
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: docker build -t registry.example.com/shop/web:$GITHUB_SHA .
      - run: docker push registry.example.com/shop/web:$GITHUB_SHA

  deploy-staging:
    needs: image
    runs-on: ubuntu-latest
    steps:
      - run: kubectl -n shop-staging set image deployment/web web=registry.example.com/shop/web:$GITHUB_SHA
      - run: kubectl -n shop-staging rollout status deployment/web --timeout=5m
```

An increasingly common alternative for the deploy step is **GitOps**: the pipeline does not push to the cluster at all. It commits the new image tag to a configuration repository, and an agent inside the cluster (Argo CD, Flux) continuously reconciles the cluster against that repository. It is the control loop again, with git as the desired state, and it gives you an audit log and rollback (`git revert`) for free.

### Trunk-based development

In **trunk-based development** everyone integrates into one main branch (the trunk) at least daily, through short-lived branches or small pull requests, and the trunk is always releasable. The alternative, long-lived feature branches, defers integration: two branches developed separately for three weeks each contain assumptions the other breaks, discovered all at once in a painful merge.

Small, frequent merges keep every conflict small and every review readable, and they are what make continuous delivery possible. The obvious objection is "my feature takes three weeks". The answer is to merge it in pieces that are each safe to deploy, with the unfinished parts hidden behind a feature flag.

### Feature flags

A **feature flag** is a runtime switch in the code: `if flags.enabled("new_checkout", user): ...`. Its value comes from configuration or a flag service, so it can change without a deploy. That separates two things people usually conflate:

- **Deploy**: new code is running on the servers.
- **Release**: users experience the new behavior.

With flags you deploy dark, then release gradually (internal users, 1%, 10%, everyone), and un-release instantly if something goes wrong, much faster than any rollback. Flags come in kinds with very different lifetimes: **release flags** for unfinished or rolling-out work (remove within weeks), **experiment flags** for A/B tests, **operational flags or kill switches** that disable an expensive feature under load (long-lived), and **permission flags** for plans or beta programs.

Percentage rollouts must be **sticky**: a user who sees the new checkout should keep seeing it, and raising the rollout from 10% to 20% should add users without reshuffling the first 10%. Hashing the user ID into a stable bucket gives both properties:

```python
import hashlib

def flag_bucket(flag, user_id):
    """A stable number in [0, 100) for this user and flag."""
    digest = hashlib.sha256(f"{flag}:{user_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % 10_000 / 100

def flag_enabled(flag, user_id, rollout_percent, allow=frozenset(), deny=frozenset()):
    if user_id in deny:
        return False
    if user_id in allow:
        return True
    return flag_bucket(flag, user_id) < rollout_percent

users = [f"user-{i}" for i in range(20_000)]
at_10 = {u for u in users if flag_enabled("new_checkout", u, 10)}
at_20 = {u for u in users if flag_enabled("new_checkout", u, 20)}
assert at_10 <= at_20                                  # widening never removes anyone
assert abs(len(at_10) / len(users) - 0.10) < 0.01      # close to the requested share
other = {u for u in users if flag_enabled("dark_mode", u, 10)}
assert len(at_10 & other) < len(at_10) * 0.2           # a different flag picks different users
assert flag_enabled("new_checkout", "qa-tester", 0, allow={"qa-tester"})
```

Including the flag name in the hash matters: without it, the same unlucky 10% of users would be the guinea pigs for every experiment.

The cost of flags is **combinatorial state**. Ten boolean flags are 1,024 possible configurations, and old flags left in place become landmines that someone flips years later. Treat each release flag as debt with a removal date.

## Deploy strategies and rollbacks

Every strategy answers the same question: how do you replace version 1 with version 2 while limiting how many users a bad version 2 can hurt and how fast you can undo it?

| Strategy | How it works | Rollback | Cost and caveats |
|---|---|---|---|
| **Recreate** | Stop all of v1, start v2 | Redeploy v1 | Downtime; acceptable only for internal or batch systems |
| **Rolling** | Replace pods a few at a time within surge and unavailable budgets | Roll again to v1 (minutes) | Default in Kubernetes. v1 and v2 serve side by side during the update |
| **Blue-green** | Run a full v2 environment (green) beside v1 (blue), test it, then switch all traffic at the router | Switch back (seconds) | Double capacity during the switch; the database is shared, so both versions must work with it |
| **Canary** | Send a small share of traffic (1%, then 5%, 25%) to v2, compare its metrics with v1, widen or abort | Route traffic back to v1 (seconds) | Needs good metrics and enough traffic for a fair comparison |
| **Shadow** | Copy live requests to v2 and discard its responses; compare offline | Nothing to roll back; users never saw v2 | Doubles load; side effects (writes, emails, charges) must be disabled in the shadow |

These compose. A typical production setup is a canary that, if healthy, continues as a rolling update, with feature flags controlling the riskiest behavior separately. [ML system design](./ml-system-design#releasing-a-model-safely) adds A/B tests for model quality, and [LLM serving](../inference-serving/serving-frameworks#rolling-out-changes) applies the same ladder to model and engine upgrades.

### Judging a canary

A canary is only as good as the decision rule that judges it. Compare the canary's error rate with the baseline's over the same time window, and do not decide until the canary has seen enough requests for a difference to be meaningful. A two-proportion z-test is a reasonable first gate (see [statistics](../math/statistics)):

```python
import math

def canary_verdict(base_errors, base_requests, canary_errors, canary_requests,
                   min_requests=1_000, z_threshold=3.0):
    """'wait' until there is enough data, then 'rollback' if the canary is clearly worse."""
    if canary_requests < min_requests:
        return "wait"
    p_base = base_errors / base_requests
    p_canary = canary_errors / canary_requests
    pooled = (base_errors + canary_errors) / (base_requests + canary_requests)
    se = math.sqrt(pooled * (1 - pooled) * (1 / base_requests + 1 / canary_requests))
    z = (p_canary - p_base) / se if se > 0 else 0.0
    return "rollback" if z > z_threshold else "continue"

assert canary_verdict(50, 10_000, 3, 200) == "wait"           # 1.5% looks bad, but 200 is too few
assert canary_verdict(50, 10_000, 15, 1_000) == "rollback"    # 1.5% vs 0.5% on 1,000 requests
assert canary_verdict(50, 10_000, 7, 1_000) == "continue"     # 0.7% vs 0.5% is within noise
```

The `min_requests` line explains a practical limit: a 1% canary on a service with 100 requests per minute needs 1,000 minutes to collect 1,000 canary requests. Low-traffic services canary with a larger share, run longer, or rely more on staging and synthetic traffic. Real canary analysis also compares latency percentiles and saturation, and checks business metrics (orders completed), since many bad releases are fast and error-free while doing the wrong thing.

### Rollbacks and the database problem

Rolling back code is easy because code is stateless: point the Deployment at the previous image. Rolling back **data** is not. If version 2 ran a migration that dropped a column, version 1 cannot come back. And during any rolling, blue-green or canary deploy, both versions run against the same database at the same time.

The fix is the **expand and contract** pattern (also called parallel change). Never make a schema change that breaks the currently running version. To rename `users.name` to `users.full_name`:

1. **Expand**: add the new column `full_name`. Old code ignores it. Deploy.
2. **Migrate**: deploy code that writes both columns and reads the new one with a fallback to the old one; backfill existing rows in batches.
3. **Switch**: deploy code that reads and writes only `full_name`.
4. **Contract**: once no running or rollback-candidate version uses `name`, drop it.

Every step is individually deployable and individually reversible, because at each moment both the current version and the previous one work against the schema. It takes four deploys instead of one, which is cheap when deploying is routine and the whole point of making it routine.

Sometimes **rolling forward** (deploying a quick fix) is better than rolling back, for example when the bad version has already written data in a new format. Decide that case by case, but always keep the rollback path tested and fast: a rollback you have never exercised is a hope, not a plan.

What to do when a rollout does go wrong is covered in [Incident response](../software-engineering/observability#incident-response).

## Infrastructure as code

Clicking resources into existence in a web console is fast once and unrepeatable forever: nobody knows exactly how production was configured, staging drifts from it, and recreating it after a disaster is guesswork. **Infrastructure as code** (IaC) describes the infrastructure in files that are versioned, reviewed and applied by a tool.

**Terraform** (and its open-source fork OpenTofu) is the most widely used. You declare resources in HCL; **providers** translate them into API calls for each cloud or service:

```hcl
terraform {
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 5.0" }
  }
  backend "s3" {                       # shared state, so the whole team sees one truth
    bucket       = "acme-terraform-state"
    key          = "shop/prod.tfstate"
    region       = "us-east-1"
    use_lockfile = true                # lock so two applies cannot run at once
  }
}

variable "env" { type = string }

resource "aws_s3_bucket" "uploads" {
  bucket = "acme-shop-uploads-${var.env}"
}

resource "aws_s3_bucket_versioning" "uploads" {
  bucket = aws_s3_bucket.uploads.id    # a reference: Terraform orders creation by these
  versioning_configuration { status = "Enabled" }
}

resource "aws_sqs_queue" "orders" {
  name                       = "orders-${var.env}"
  visibility_timeout_seconds = 60
}

output "orders_queue_url" { value = aws_sqs_queue.orders.url }
```

The ideas that matter:

- **Declarative.** You state what should exist, not the steps to create it. References between resources form a dependency graph that Terraform uses to order operations and run independent ones in parallel.
- **State.** Terraform keeps a **state file** that maps each resource in your code to the real object's ID. That is how it knows `aws_sqs_queue.orders` is a particular queue that already exists. State is shared (stored remotely, with locking) and sensitive (it can contain secrets).
- **Plan, then apply.** `terraform plan` compares code, state and reality and prints exactly what it will create, change, replace or destroy. You review the plan (in a pull request, ideally produced by CI), then `terraform apply` executes it. Read every plan for `destroy` and `replace`: some attribute changes cannot be made in place and force a resource to be deleted and recreated, which for a database means data loss unless prevented.
- **Drift.** Someone changes a setting by hand in the console; the next plan shows a difference and would revert it. Treat the console as read-only for anything Terraform manages.
- **Modules.** Reusable bundles of resources (a "service" module that creates a queue, a bucket and their IAM policies), instantiated per environment with different variables.

Terraform's plan is the same diff a controller computes, run on demand instead of continuously. A toy version makes the logic concrete:

```python
def terraform_plan(desired, state, force_new=frozenset({"name", "region", "engine"})):
    """Compare desired resources with recorded state; return ordered (action, address) pairs."""
    plan = []
    for addr in sorted(desired.keys() | state.keys()):
        want, have = desired.get(addr), state.get(addr)
        if have is None:
            plan.append(("create", addr))
        elif want is None:
            plan.append(("destroy", addr))
        elif want != have:
            changed = {k for k in want.keys() | have.keys() if want.get(k) != have.get(k)}
            plan.append(("replace" if changed & force_new else "update", addr))
    return plan

state = {
    "aws_sqs_queue.orders": {"name": "orders-prod", "visibility_timeout_seconds": 30},
    "aws_db_instance.main": {"engine": "postgres", "instance_class": "db.t3.medium"},
    "aws_s3_bucket.old_logs": {"name": "acme-old-logs"},
}
desired = {
    "aws_sqs_queue.orders": {"name": "orders-prod", "visibility_timeout_seconds": 60},
    "aws_db_instance.main": {"engine": "mysql", "instance_class": "db.t3.medium"},
    "aws_s3_bucket.uploads": {"name": "acme-shop-uploads-prod"},
}
assert terraform_plan(desired, state) == [
    ("replace", "aws_db_instance.main"),     # engine change: destroy and recreate. Read plans!
    ("destroy", "aws_s3_bucket.old_logs"),
    ("create", "aws_s3_bucket.uploads"),
    ("update", "aws_sqs_queue.orders"),      # in-place change
]
assert terraform_plan(desired, desired) == []    # applied state matches: nothing to do
```

Kubernetes manifests are IaC for workloads, and Terraform is commonly used for everything under them: the network, the cluster, the databases, the IAM roles. Cloud-specific tools (AWS CloudFormation) and general-purpose-language tools (Pulumi, AWS CDK) do the same job with different syntax.

## Twelve-factor configuration

The **Twelve-Factor App** is a short set of principles, written at the platform company Heroku, for building services that deploy cleanly to any modern platform. Each factor removes a cause of "works on my machine" or of painful deploys:

| Factor | In one line |
|---|---|
| Codebase | One repository per app, deployed to many environments |
| Dependencies | Declare all dependencies explicitly; rely on nothing installed system-wide |
| Config | Store config in the environment, not in the code |
| Backing services | Databases, queues and caches are attached resources, swappable by changing config |
| Build, release, run | Build an artifact, combine it with config into a release, run the release; never edit running code |
| Processes | Run as stateless processes; keep state in backing services |
| Port binding | The app is self-contained and serves by listening on a port |
| Concurrency | Scale out by running more processes |
| Disposability | Start fast, shut down gracefully on `SIGTERM` |
| Dev/prod parity | Keep development, staging and production as similar as possible |
| Logs | Write logs as an event stream to stdout; the platform routes them |
| Admin processes | Run one-off tasks (migrations) as separate processes from the same release |

Containers and Kubernetes enforce many of these by construction. The one most worth internalizing is **config**: anything that differs between deploys (database URLs, credentials, hostnames, feature defaults) comes from the environment, and the code contains none of it. A useful test: could you open-source the repository right now without leaking a credential?

Read configuration once at startup, validate all of it, and fail immediately with a clear message if something is wrong. A process that starts with a missing setting and crashes an hour later on the first request that needs it is much harder to diagnose, and a readiness-gated rollout cannot catch it.

```python
LOG_LEVELS = {"debug", "info", "warning", "error"}

def load_config(env):
    """Build typed config from an environment mapping (os.environ in production)."""
    errors = []
    if not env.get("DATABASE_URL"):
        errors.append("DATABASE_URL is required")
    try:
        port = int(env.get("PORT", "8000"))
    except ValueError:
        errors.append(f"PORT must be an integer, got {env['PORT']!r}")
        port = None
    level = env.get("LOG_LEVEL", "info").lower()
    if level not in LOG_LEVELS:
        errors.append(f"LOG_LEVEL must be one of {sorted(LOG_LEVELS)}")
    flag_text = env.get("FEATURE_NEW_CHECKOUT", "false").lower()
    if flag_text not in {"true", "false"}:
        errors.append("FEATURE_NEW_CHECKOUT must be true or false")
    if errors:
        raise SystemExit("invalid configuration: " + "; ".join(errors))   # fail at startup
    return {"database_url": env["DATABASE_URL"], "port": port,
            "log_level": level, "new_checkout": flag_text == "true"}

def test_config_from_environment():
    cfg = load_config({"DATABASE_URL": "postgres://db:5432/shop", "FEATURE_NEW_CHECKOUT": "true"})
    assert cfg == {"database_url": "postgres://db:5432/shop", "port": 8000,
                   "log_level": "info", "new_checkout": True}
    try:
        load_config({"PORT": "eighty", "LOG_LEVEL": "loud"})
    except SystemExit as exc:
        message = str(exc)
        assert "DATABASE_URL" in message and "PORT" in message and "LOG_LEVEL" in message
    else:
        raise AssertionError("bad config must stop the process")
```

Reporting every problem at once, rather than the first, saves a deploy-fail-fix cycle per mistake.

## Cost awareness

In the cloud, architecture decisions are spending decisions, and the bill arrives monthly whether or not anyone looked. You do not need price lists memorized (they change, and differ by region); you need to know what drives cost:

- **Idle capacity.** You pay for provisioned resources, not used ones. A node is billed whether its CPUs are busy or not, and Kubernetes packs nodes by **requests**, so inflated requests buy idle machines.
- **Always-on versus elastic.** Steady baseline load is cheapest on reserved or committed capacity (discounts for a one- to three-year commitment). Spiky load belongs on autoscaling or serverless. Interruptible workloads (batch jobs, CI runners, some training) can use **spot or preemptible** instances at a deep discount, in exchange for being reclaimed on short notice.
- **Data transfer.** Traffic into a cloud is usually free; traffic out to the internet, between regions, and often between availability zones is billed per gigabyte. A chatty service that calls across zones, or a NAT gateway carrying heavy traffic, can cost more than the compute it serves.
- **Managed service premiums.** A managed database costs more per CPU than a VM running the same engine, and is usually still cheaper once you price in the engineer time to run it well.
- **Storage that only grows.** Logs, metrics, old snapshots, unattached disks and object versions accumulate. Set retention periods and lifecycle rules that move cold objects to cheaper storage classes or delete them.
- **Forgotten resources.** The test cluster from last quarter. Tag every resource with an owner and an environment, so the bill can be broken down and orphans found.

Right-sizing requests is usually the first and biggest win. Measure actual usage over a representative period, then set requests near a high percentile of it:

```python
import math

def nodes_needed(pods, node_cores, packing=0.85):
    """Nodes required when the scheduler packs by CPU request, leaving some headroom."""
    return math.ceil(sum(p["request"] for p in pods) / (node_cores * packing))

def idle_share(pods):
    """Fraction of requested CPU that is reserved but not actually used."""
    requested = sum(p["request"] for p in pods)
    return 1 - sum(p["p95_usage"] for p in pods) / requested

fleet = [{"request": 1.0, "p95_usage": 0.18} for _ in range(60)]   # cores, from monitoring
assert round(idle_share(fleet), 2) == 0.82                           # 82% of reserved CPU idles
before = nodes_needed(fleet, node_cores=8)

right_sized = [{"request": 0.25, "p95_usage": p["p95_usage"]} for p in fleet]
after = nodes_needed(right_sized, node_cores=8)
assert (before, after) == (9, 3)              # same traffic, a third of the machines
```

The same reasoning applies to GPUs, where the waste per idle unit is much larger. Make cost visible (a dashboard per team and service), review it like any other metric, and estimate the cost of a design before building it, the same way [back-of-envelope estimation](./fundamentals#back-of-envelope-estimation) sizes its capacity.

## Common traps

- **Mutable tags in production.** Deploying `:latest` means you cannot say what is running or roll back to exact bytes. Deploy immutable tags or digests.
- **Secrets in images or git.** Deleting them in a later layer or commit does not remove them. Rotate any secret that was ever committed.
- **Shell-form `CMD`.** The server never receives `SIGTERM`, so every deploy kills in-flight requests after the grace period.
- **Liveness probes that check dependencies.** One slow database restarts every pod at once.
- **No readiness probe.** Pods receive traffic before they can serve it, and a broken release rolls out completely instead of stalling.
- **No requests, or wildly wrong requests.** Missing requests make pods BestEffort, first to be evicted, and blind the scheduler and the HPA. Inflated ones waste money; deflated ones overpack nodes.
- **CPU limits causing mystery latency.** Throttling shows up as slow requests, not as errors. Check throttling metrics before blaming the code.
- **`replicas` in a manifest that an HPA manages.** Every apply resets the count.
- **Rebuilding the artifact per environment.** Production then runs an untested build.
- **Schema changes that break the running version.** Use expand and contract; a deploy is never atomic.
- **Long-lived feature branches and immortal feature flags.** Both are deferred integration debt.
- **Wide-open IAM and long-lived access keys.** A leaked key with `*` permissions is a full account compromise. Use roles and short-lived credentials.
- **Databases in public subnets.** Keep data stores private and reachable only from the services that need them.
- **Applying a Terraform plan without reading it.** A forced replacement of a database is one line in the output.
- **Confusing the two kinds of namespace.** A Kubernetes namespace is an API scope; a Linux namespace is a kernel isolation feature.

## Explain it simply

Shipping software is like running a chain of restaurants. A container is a meal kit: every ingredient, pre-measured, with the recipe card, so the dish tastes the same in any kitchen; all the kitchens share the same building's gas and water, which is the shared kernel. Kubernetes is the regional manager who never asks how things went, only looks: "this branch should have four cooks and has three, hire one." If a cook quits, the manager does not need to have heard about it; the next head count notices. The cloud is a landlord who rents you kitchens, freezers, delivery vans and locks by the hour, and IAM is deciding which keys each employee carries. CI/CD is the test kitchen and the rollout plan: every new recipe is cooked and tasted first, then served at one branch to a few customers, and only if nobody gets sick does it go on every menu. Feature flags are dishes printed on the menu but covered with a sticker until you are ready. And infrastructure as code is writing down the blueprint of each restaurant, so that if one burns down you can rebuild it exactly.

## Practice questions

1. List five things a process needs from its environment, and for each give a way it causes "works on my machine".
2. What do namespaces and cgroups each do? Which one turns a memory overrun into a killed process?
3. Why is a container a weaker security boundary than a VM, and what do microVMs change?
4. A Dockerfile starts with `COPY . .` and then `RUN pip install -r requirements.txt`. Why is every build slow, and how do you fix it? Why does a secret deleted in a later `RUN rm` step still leak?
5. Explain level-triggered reconciliation and why Kubernetes controllers use it rather than reacting to events.
6. A Deployment has 10 replicas with the default `maxSurge` and `maxUnavailable`. What are the most pods that can exist, and the fewest that must be ready, during an update? What happens if the new image never passes its readiness probe?
7. What happens, component by component, between `kubectl apply` of a new Deployment and the first request reaching a pod?
8. Contrast readiness, liveness and startup probes. Why should a liveness probe not check the database?
9. A pod has a CPU request of 500m and a CPU limit of 500m, and its latency spikes under load even though node CPU is at 40%. What is likely happening? What happens instead if it exceeds a memory limit?
10. An HPA targets 50% CPU utilization. Six pods average 80%. How many replicas does it want, and what are those percentages relative to?
11. You need to rename a database column with zero downtime and the ability to roll back. Describe the steps.
12. Why must percentage rollouts of feature flags be sticky, and how does hashing achieve it? Why include the flag name in the hash?

::: details Answers
1. An interpreter or runtime (the server has a different Python version); libraries (a different or missing version of a package or a system library); files at expected paths (a config or model file that exists only on the laptop); environment variables and config (`DATABASE_URL` unset or pointing elsewhere); kernel and CPU architecture (a binary built for x86-64 on an ARM machine); reachable services (the database is on localhost on the laptop only); resources (less memory, a port already in use). Any of these differing between test and production machines, undocumented, produces the symptom.
2. Namespaces control what a process can see: its own process IDs, filesystem tree, network stack, hostname, IPC objects and user ID mapping. Cgroups control how much it can use: CPU time, memory, process count, I/O. The memory cgroup limit is what triggers the out-of-memory kill.
3. All containers on a host make system calls into one shared kernel, so a kernel vulnerability can let a process escape to the host and every other container. A VM has its own kernel and the attacker must also break the much smaller hypervisor interface. MicroVMs such as Firecracker give each workload its own minimal VM with a fast boot, recovering VM-grade isolation at close to container speed.
4. `COPY . .` includes the application code, so any code edit changes that layer's cache key, invalidating it and every later step, including the dependency install. Copy only `requirements.txt`, install, then copy the code. A layer is an immutable archive; `rm` in a later layer only adds a whiteout that hides the file, while the earlier layer, containing the secret, is still part of the image and can be extracted.
5. A level-triggered controller repeatedly compares the full desired state with the full observed state and acts on the difference, rather than acting once per event. Events can be lost (controller restart, network partition, dropped watch), and an edge-triggered controller that misses one is permanently wrong. A difference persists until fixed, so the next pass always sees it. Combined with idempotent actions, the controller can crash and restart at any time and still converge.
6. `maxSurge` 25% of 10 is 2.5, rounded up to 3, so at most 13 pods. `maxUnavailable` 25% is 2.5, rounded down to 2, so at least 8 must be ready. If new pods never become ready, the controller cannot remove more old pods without dropping below 8 ready, so the rollout stalls with old pods still serving; after `progressDeadlineSeconds` the Deployment reports failure and you (or the pipeline) roll back with `kubectl rollout undo`.
7. The API server authenticates, validates and stores the Deployment in etcd. The Deployment controller creates a ReplicaSet. The ReplicaSet controller creates pod objects. The scheduler filters and scores nodes and binds each pod to one. The kubelet on that node pulls the image through the container runtime and starts the containers, with the CNI plugin giving the pod an IP. Probes run; once readiness passes, the pod is marked ready, the EndpointSlice controller adds its IP to the Service, and kube-proxy programs forwarding rules on every node. If there is an Ingress, its controller routes external traffic to the Service.
8. Readiness failing removes the pod from load balancing but keeps it running; liveness failing restarts the container; startup holds off the other two until the app has booted. If liveness checked the database, a database slowdown would fail liveness on every pod simultaneously, restarting all of them, turning a partial degradation into a full outage and adding a reconnection storm when they come back.
9. CPU throttling: the cgroup quota allows only half a core per period, so a burst of work waits for the next period even though the node has idle CPU. Remove the CPU limit or raise it, and check throttling metrics. Exceeding a memory limit instead gets the container OOM-killed and restarted, because memory cannot be throttled.
10. $\lceil 6 \times 80/50 \rceil = \lceil 9.6 \rceil = 10$ replicas (subject to the configured maximum). The utilization percentages are relative to the pods' CPU requests, not to node capacity or limits.
11. Expand: add the new column (old code ignores it) and deploy. Migrate: deploy code that writes both columns and reads the new one with a fallback; backfill old rows in batches. Switch: deploy code that uses only the new column. Contract: once no running or rollback version reads the old column, drop it. At every step the current and previous versions both work against the schema, so any step can be rolled back.
12. Users must see consistent behavior across requests and sessions, and widening a rollout must add users without reshuffling who already has the feature, or metrics comparisons and user experience both break. Hashing a stable user ID into a bucket from 0 to 100 and enabling the flag when the bucket is below the rollout percentage is deterministic, needs no stored assignment, and is monotonic in the percentage. Including the flag name gives each flag an independent bucketing, so the same users are not in the early cohort of every experiment.
:::

## Further reading

- Kubernetes documentation, free under CC BY 4.0: [Kubernetes Components](https://kubernetes.io/docs/concepts/overview/components/), [Controllers](https://kubernetes.io/docs/concepts/architecture/controller/) (the thermostat model of a control loop), [Deployments](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/) and [Horizontal Pod Autoscaling](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/) (including the exact scaling algorithm).
- Brendan Burns, Brian Grant, David Oppenheimer, Eric Brewer and John Wilkes, [Borg, Omega, and Kubernetes](https://research.google/pubs/pub44843/), ACM Queue, 2016. Why Kubernetes is designed around a shared state store and independent reconciling controllers.
- Linux man pages: [namespaces(7)](https://man7.org/linux/man-pages/man7/namespaces.7.html) and [cgroups(7)](https://man7.org/linux/man-pages/man7/cgroups.7.html), the kernel features every container is built from.
- Docker documentation, [Building best practices](https://docs.docker.com/build/building/best-practices/).
- Adam Wiggins, [The Twelve-Factor App](https://12factor.net/), free online.
- Dinah McNutt, [Release Engineering](https://sre.google/sre-book/release-engineering/), chapter 8 of Site Reliability Engineering (Beyer, Jones, Petoff and Murphy, editors), free online under CC BY-NC-ND 4.0.
- Pete Hodgson, [Feature Toggles (aka Feature Flags)](https://martinfowler.com/articles/feature-toggles.html), and Martin Fowler, [Blue Green Deployment](https://martinfowler.com/bliki/BlueGreenDeployment.html), free articles.
- Paul Hammant, [Trunk Based Development](https://trunkbaseddevelopment.com/), a free site covering the practice and its variations.
- HashiCorp, [What is Terraform](https://developer.hashicorp.com/terraform/intro), the write, plan and apply workflow.
