---
title: "Systems programming in Unix"
description: "How programs talk to Unix: the shell, file descriptors and redirection, fork, exec and wait, pipes, signals, sockets, and C pointers and memory."
---

# Systems programming in Unix

**Systems programming** is writing programs that work directly with the operating system. On Unix that means the shell, file descriptors, processes created with fork and exec, pipes, signals and sockets, usually in C with manual memory management.

## Where this fits

[Operating systems](./operating-systems) described what the kernel does: it runs processes, manages memory and stores files. This chapter is the same material from the other side of the fence. It is about the **interface** a programmer uses to ask the kernel for those services, and the tools built on it. It maps to CS 3377 Systems Programming in Unix and Other Environments at UT Dallas: the shell and scripting, build tools, file I/O, processes, signals, interprocess communication and sockets, with C as the working language.

The Unix design rests on a few ideas that fit together unusually well:

- **Everything is a file.** Disk files, terminals, pipes and network connections are all read and written through the same small set of calls.
- **A process is created by copying another one.** That odd-sounding choice is what makes redirection and pipelines simple.
- **Small programs are combined.** Each does one job, reads text in and writes text out, and the shell wires them together.

Knowing this layer pays off constantly: reading a stack trace from a crashed server, understanding what a container actually is, debugging a hung process, or writing a deployment script. For threads, locks and the network stack in depth, this chapter links to [Threads and processes](../concurrency-networking/threads-and-processes) and [TCP/IP and DNS](../concurrency-networking/tcp-ip-and-dns).

## The shell

The **shell** (bash, zsh) is an ordinary program that reads a command line, starts the program you named, and waits for it. Its power comes from how it connects programs.

Every process starts with three open streams:

| Number | Name | Default |
|---|---|---|
| 0 | standard input (stdin) | keyboard |
| 1 | standard output (stdout) | terminal |
| 2 | standard error (stderr) | terminal |

**Redirection** reattaches those streams before the program starts. The program does not know or care.

```bash
sort names.txt > sorted.txt        # stdout to a file (overwrite)
./server >> server.log 2>&1        # append stdout, and send stderr to the same place
wc -l < names.txt                  # stdin from a file
```

A **pipe** connects the stdout of one program to the stdin of the next:

```bash
# The ten most common client addresses in a web log.
cut -d' ' -f1 access.log | sort | uniq -c | sort -rn | head -10
```

Each stage is a separate process running at the same time, and data flows through as it is produced. No stage needs to hold the whole file in memory.

A few commands cover most daily work: `ls`, `cd`, `cat`, `less`, `grep` (search text), `find` (search the file tree), `sed` and `awk` (edit and extract text), `ps` and `top` (processes), `kill` (send a signal), `chmod` (permissions), `man` (the manual).

**Permissions.** Every file has an owner, a group, and three sets of read, write and execute bits: for the owner, the group and everyone else. `rwxr-x---` is written `750` in octal: owner may do everything, group may read and execute, others nothing.

**Exit status.** Every program returns a small integer when it ends: 0 means success, anything else means failure. The shell exposes it as `$?`, and `&&` and `||` branch on it.

```bash
#!/usr/bin/env bash
set -euo pipefail                  # stop on errors, on unset variables, and on failures inside pipes

for file in logs/*.log; do
    count=$(grep -c "ERROR" "$file" || true)
    echo "$file: $count errors"
done
```

Quote your variables (`"$file"`). An unquoted variable containing a space splits into several arguments, which is the most common shell scripting bug.

**Make** rebuilds only what is out of date. A Makefile lists targets, the files each depends on, and the command to produce it; `make` compares timestamps and runs the minimum.

```make
app: main.o util.o
	cc -o app main.o util.o

%.o: %.c util.h
	cc -c $<
```

## File descriptors

### Intuition

When a program opens a file, the kernel does the real work and hands back a ticket number. From then on the program says "read from ticket 3" and the kernel knows what that means. The ticket is a **file descriptor**: a small non-negative integer that indexes a per-process table of open things.

### Mechanism

Five system calls do nearly all I/O:

```c
int fd = open("notes.txt", O_RDONLY);     /* returns the lowest unused descriptor, or -1 on error */
ssize_t n = read(fd, buffer, sizeof buffer);   /* up to that many bytes; 0 means end of file */
write(1, buffer, n);                      /* descriptor 1 is standard output */
close(fd);
```

Three properties are worth committing to memory:

- **The same calls work on everything.** `read` and `write` do not care whether the descriptor is a file, a terminal, a pipe or a socket.
- **Short counts are normal.** `read` may return fewer bytes than requested, and `write` may write fewer than given, especially on pipes and sockets. Correct code loops until done.
- **Errors are return values.** A system call that fails returns $-1$ and sets the global `errno`. Nothing is thrown. Unchecked return values are behind a large share of systems bugs.

The C library's `printf` and `fopen` sit on top of these calls and add **buffering**: output is collected in memory and written in larger chunks to save system calls. That is why output can vanish if a program crashes before the buffer is flushed, and why output sometimes appears in a surprising order.

```python
import os


def test_file_descriptors_and_pipes():
    read_end, write_end = os.pipe()              # two descriptors: bytes written to one come out the other
    assert isinstance(read_end, int) and read_end >= 3   # 0, 1, 2 are taken by stdin, stdout, stderr
    os.write(write_end, b"hello through the kernel\n")
    os.close(write_end)                          # closing the last write end signals end-of-file
    assert os.read(read_end, 1024) == b"hello through the kernel\n"
    assert os.read(read_end, 1024) == b""        # empty read = end of file
    os.close(read_end)
```

## Processes: fork, exec, wait

### Intuition

Unix splits "start a new program" into two steps, and the gap between them is the whole point.

1. **`fork`** makes a copy of the current process. Now there are two, identical except for one return value.
2. **`exec`** replaces the program running in a process with a different one, keeping the process itself (and its open file descriptors).

Between the two steps, the child is still running the parent's code, so it can rearrange its own file descriptors, change directory, or drop privileges. Then it calls `exec`, and the new program inherits that setup without knowing anything happened. Redirection and pipes need no special support in the kernel or in the programs being run.

### Mechanism

```c
pid_t pid = fork();
if (pid == 0) {
    /* Child: fork returned 0. */
    execlp("ls", "ls", "-l", NULL);       /* replace this process with ls */
    perror("exec failed");                /* reached only if exec fails */
    _exit(127);
} else if (pid > 0) {
    /* Parent: fork returned the child's process ID. */
    int status;
    waitpid(pid, &status, 0);             /* block until the child ends; collect its exit status */
} else {
    perror("fork failed");
}
```

- `fork` is called once and returns twice: 0 in the child, the child's PID in the parent.
- The child gets a copy of the parent's memory. The kernel makes this cheap with **copy-on-write**: the two share physical pages until one of them writes.
- The parent must eventually `wait` for the child. A child that has exited but not been waited for is a **zombie**: it uses no CPU, but its entry stays in the process table. A child whose parent exits first is an **orphan** and is adopted by the init process.

This is how a shell runs `ls > out.txt`: fork; in the child, open `out.txt` and make it descriptor 1 with `dup2`; exec `ls`. The `ls` program simply writes to descriptor 1 as always.

### Pipes

`pipe` creates a one-way channel inside the kernel and returns two descriptors, one to read and one to write. For `a | b` the shell creates a pipe, forks twice, points the first child's stdout at the write end and the second child's stdin at the read end, and execs both.

<figure>
<svg viewBox="0 0 360 200" width="360" role="img" aria-label="Two processes, cut and sort, each with a descriptor table. Descriptor 1 of cut points to the write end of a pipe buffer in the kernel; descriptor 0 of sort points to its read end. The other descriptors point to the terminal.">
  <defs><marker id="pipe-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.5">
    <rect x="8" y="14" width="126" height="112"/><rect x="226" y="14" width="126" height="112"/>
    <rect x="110" y="150" width="140" height="32" stroke-dasharray="5 3"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.2" marker-end="url(#pipe-arr)">
    <path d="M110 80 Q100 120 125 148"/>
    <path d="M250 165 Q300 150 288 70"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13">
    <text x="71" y="34" text-anchor="middle">cut</text><text x="289" y="34" text-anchor="middle">sort</text>
    <text x="18" y="60">0: terminal</text><text x="18" y="84">1: pipe (write)</text><text x="18" y="108">2: terminal</text>
    <text x="236" y="60">0: pipe (read)</text><text x="236" y="84">1: terminal</text><text x="236" y="108">2: terminal</text>
    <text x="180" y="171" text-anchor="middle">pipe buffer (kernel)</text>
  </g>
</svg>
<figcaption>The pipeline cut | sort after the shell has set it up. Each child's descriptor table was rearranged between fork and exec, so cut writes to descriptor 1 and sort reads from descriptor 0 exactly as they would with a terminal, never knowing a pipe is there.</figcaption>
</figure>

Two rules follow from how pipes signal the end:

- A reader sees **end of file** only when *every* copy of the write end is closed. Forgetting to close the unused ends in each process is the classic reason a pipeline hangs.
- A pipe has a limited buffer. A writer blocks when it is full and a reader blocks when it is empty, which gives automatic flow control between the stages.

Higher-level languages wrap all of this. The pipeline below runs two child processes connected by a pipe, exactly as a shell would:

```python
import subprocess
import sys


def test_pipeline_of_two_processes():
    producer = subprocess.Popen(
        [sys.executable, "-c", "print('pear'); print('apple'); print('fig')"],
        stdout=subprocess.PIPE,
    )
    sorter = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdout.writelines(sorted(sys.stdin))"],
        stdin=producer.stdout, stdout=subprocess.PIPE, text=True,
    )
    producer.stdout.close()                      # the parent's copy of the read end is no longer needed
    output, _ = sorter.communicate()
    assert output.split() == ["apple", "fig", "pear"]
    assert producer.wait() == 0 and sorter.returncode == 0      # exit status 0 = success
```

## Signals

A **signal** is a small asynchronous notification delivered to a process: "something happened, deal with it now". The kernel interrupts whatever the process was doing and runs a handler.

| Signal | Typical cause | Default action |
|---|---|---|
| `SIGINT` | Ctrl-C | Terminate |
| `SIGTERM` | `kill pid` (polite request to stop) | Terminate |
| `SIGKILL` | `kill -9 pid` | Terminate; cannot be caught or ignored |
| `SIGSEGV` | Invalid memory access | Terminate with a core dump |
| `SIGCHLD` | A child process ended | Ignore |
| `SIGPIPE` | Write to a pipe with no reader | Terminate |

A process can install a **handler** function for most signals. Long-running services catch `SIGTERM` to finish in-flight work and shut down cleanly, which is why you should try `kill` before `kill -9`.

Handlers run at arbitrary moments, possibly in the middle of `malloc` or `printf`, so very little is safe to do inside one. The standard pattern is to set a flag and return, and let the main loop notice the flag.

```python
import signal


def test_signal_handler_sets_a_flag():
    received = []
    previous = signal.signal(signal.SIGUSR1, lambda signum, frame: received.append(signum))
    try:
        signal.raise_signal(signal.SIGUSR1)      # deliver the signal to this process
        assert received == [signal.SIGUSR1]
    finally:
        signal.signal(signal.SIGUSR1, previous)  # restore whatever handler was there before
```

## Talking to other processes

Processes have separate memory, so they communicate through the kernel. The options, roughly from simplest to most general:

- **Pipes** connect related processes on one machine, one direction, a stream of bytes.
- **Named pipes (FIFOs)** are pipes with a name in the file system, so unrelated processes can open them.
- **Shared memory** maps the same physical pages into two processes. It is the fastest option and needs explicit synchronization.
- **Sockets** work between any two processes, on one machine or across a network.

### Sockets

A **socket** is a file descriptor for a network conversation. For TCP, the server and client follow a fixed sequence:

| Server | Client |
|---|---|
| `socket()` create | `socket()` create |
| `bind()` attach to an address and port | |
| `listen()` start queueing connections | |
| `accept()` wait for a client; returns a *new* socket for that client | `connect()` to the server's address and port |
| `read()` / `write()` | `write()` / `read()` |
| `close()` | `close()` |

The detail people miss: `accept` returns a second socket. The original listening socket keeps accepting new clients; each accepted socket is a private conversation with one client. A server that handles many clients at once gives each accepted socket to a new process, a thread, or an event loop. Those designs are compared in [Async and event loops](../concurrency-networking/async-and-event-loops).

TCP gives a reliable **stream of bytes**, not messages. One `write` of 100 bytes may arrive as two reads of 60 and 40, so every protocol needs its own way to mark message boundaries, such as a length prefix or a newline.

```python
import socket


def test_socket_pair_is_a_two_way_byte_stream():
    left, right = socket.socketpair()            # two already-connected sockets
    with left, right:
        left.sendall(b"ping\n")
        assert right.recv(1024) == b"ping\n"
        right.sendall(b"pong\n")
        assert left.recv(1024) == b"pong\n"
        left.shutdown(socket.SHUT_WR)            # "I am done sending"
        assert right.recv(1024) == b""           # the peer sees end of stream
```

## C and memory

Unix and its interface are written in C, and C exposes memory directly. Three ideas carry most of it.

**A pointer is an address.** `int *p = &x;` stores the address of `x`; `*p` reads or writes whatever is at that address. An array name used in an expression is a pointer to its first element, and `a[i]` means `*(a + i)`. A string is a pointer to characters that end with a zero byte.

**Memory comes in two kinds.**

| | Stack | Heap |
|---|---|---|
| Holds | Local variables, return addresses | Data whose size or lifetime is not known at compile time |
| Allocated by | Function call, automatically | `malloc`, explicitly |
| Freed by | Function return, automatically | `free`, explicitly |
| Typical bug | Returning a pointer to a local variable | Leaks, double free, use after free |

**Nothing is checked.** C does not verify that an index is inside its array or that a pointer still points at live memory. The standard calls this undefined behavior, and in practice it means silent corruption that shows up somewhere else later.

```c
#include <stdlib.h>
#include <string.h>

char *copy_string(const char *source) {
    char *copy = malloc(strlen(source) + 1);   /* +1 for the terminating zero byte */
    if (copy == NULL) return NULL;             /* malloc can fail */
    strcpy(copy, source);
    return copy;                               /* the caller now owns this memory and must free() it */
}
```

The bugs to recognize by name:

- **Buffer overflow:** writing past the end of an array. Forgetting the `+1` above is one. Overflows on the stack can overwrite a return address, which is the basis of a classic security attack.
- **Use after free:** using a pointer after its memory was freed.
- **Memory leak:** never freeing memory that is no longer reachable.
- **Dangling pointer:** returning the address of a local variable, which disappears when the function returns.
- **Uninitialized read:** using a variable before assigning it.

Tools find these far faster than staring does: compile with warnings on (`-Wall -Wextra`), run under AddressSanitizer (`-fsanitize=address`) or Valgrind, and step through with `gdb`. Contrast all of this with Python's model in [References, copies and mutation](../python/references-and-copies), where names refer to objects and a garbage collector frees them.

## Common traps

- **Not checking return values.** Every system call can fail.
- **Assuming `read` or `write` handles all the bytes.** Loop on short counts.
- **Leaving pipe ends open.** The reader never sees end of file and the pipeline hangs.
- **Not waiting for children.** They become zombies.
- **Code after `exec`.** It runs only if `exec` failed.
- **Doing real work in a signal handler.** Set a flag and return.
- **Treating TCP as message-based.** It is a byte stream; frame your own messages.
- **Unquoted shell variables.** `rm $file` with a space in the name removes the wrong things.
- **Off-by-one on string buffers.** A C string needs one extra byte for the terminator.

## Explain it simply

Programs are not allowed to touch the disk, the screen or the network directly. They have to ask the operating system, and this chapter is about how the asking works. The surprising part is how few kinds of request there are. Unix treats nearly everything as a file you can read from or write to, so the same handful of calls reads a document, prints to the screen, and talks to a server across the world.

New programs are started by cloning a running one and then swapping the clone's brain for the new program. That sounds roundabout, but it lets the parent set things up in between, which is how the shell can plug the output of one program into the input of another.

**Analogy.** Think of water pipes in a house. Every appliance has the same fittings: an inlet and an outlet. An appliance does not know whether its inlet is connected to the main or to the outlet of another appliance, and it does not need to. The shell is the plumber: before turning each appliance on, it decides what the inlet and outlet connect to. A pipeline such as `sort | uniq | head` is three appliances plumbed in a row. Signals are the doorbell: whatever the process is doing, it gets interrupted and has to decide how to respond.

## Practice questions

1. What are file descriptors 0, 1 and 2?
2. What does `2>&1` do in a shell command?
3. What does `fork` return in the parent and in the child? Why is it useful that `fork` and `exec` are separate calls?
4. What is a zombie process and how is it prevented?
5. A program reads from a pipe and never sees end of file, even though the writer finished. What is the likely cause?
6. Why can `SIGKILL` not be handled, and why should you send `SIGTERM` first?
7. Why should a signal handler do almost nothing?
8. List the socket calls a TCP server makes, in order. What does `accept` return?
9. What is the difference between stack and heap memory in C?
10. What is wrong with `char *buf = malloc(strlen(s)); strcpy(buf, s);`?

::: details Answers
1. Standard input, standard output and standard error.
2. It makes descriptor 2 (stderr) refer to the same destination as descriptor 1 (stdout), so errors go wherever normal output is going.
3. The child's PID in the parent and 0 in the child (and $-1$ on failure). The gap between them lets the child rearrange its own file descriptors and environment before the new program starts, which is how redirection and pipes are built.
4. A process that has exited but whose parent has not yet collected its exit status with `wait`. The parent prevents zombies by calling `wait` or `waitpid` (or by handling `SIGCHLD`).
5. Some process, often the reader itself or the parent, still holds an open copy of the pipe's write end. End of file arrives only when every write end is closed.
6. The kernel reserves it as a guaranteed way to stop a process. `SIGTERM` can be caught, giving the program a chance to save state and clean up.
7. It can run at any instant, including in the middle of a non-reentrant library function such as `malloc`. Calling such functions from the handler can corrupt state or deadlock. Setting a flag is safe.
8. `socket`, `bind`, `listen`, `accept`, then `read` and `write`, then `close`. `accept` returns a new connected socket for that one client; the listening socket stays open for more.
9. Stack memory holds local variables and is allocated and released automatically on function call and return. Heap memory is requested with `malloc`, lives until `free` is called, and is the programmer's responsibility.
10. It allocates one byte too few: `strlen` does not count the terminating zero byte, so `strcpy` writes one byte past the end of the buffer. Allocate `strlen(s) + 1`, and check that `malloc` did not return `NULL`.
:::

## Further reading

- [The Linux man-pages project](https://man7.org/linux/man-pages/). The authoritative description of every system call and library function; start with `open(2)`, `fork(2)`, `pipe(2)`, `signal(7)` and `socket(7)`.
- [Beej's Guide to Network Programming](https://beej.us/guide/bgnet/) and [Beej's Guide to C Programming](https://beej.us/guide/bgc/) by Brian Hall. Free, practical guides.
- [Operating Systems: Three Easy Pieces](https://pages.cs.wisc.edu/~remzi/OSTEP/) by Remzi and Andrea Arpaci-Dusseau. Free; the chapter on the process API covers fork, exec and wait.
- [GNU Bash Reference Manual](https://www.gnu.org/software/bash/manual/bash.html) and [GNU Make Manual](https://www.gnu.org/software/make/manual/make.html). Official documentation.
- [MIT: The Missing Semester of Your CS Education](https://missing.csail.mit.edu/). Free lectures on the shell, scripting, debugging and version control.
