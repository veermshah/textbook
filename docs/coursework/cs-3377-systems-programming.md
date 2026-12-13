---
title: "CS 3377 Systems Programming in UNIX and Other Environments (UT Dallas): exam review"
description: "UT Dallas CS 3377 exam review: Unix commands, permissions, bash, make, C pointers, fork, exec, pipes, signals, threads and sockets, with a practice exam."
seoTitle: "CS 3377 Systems Programming (UT Dallas): exam review"
---

# CS 3377 Systems Programming in UNIX and Other Environments (UT Dallas): exam review

## Where this fits

CS 3377 Systems Programming in UNIX and Other Environments at UT Dallas (cross-listed as SE 3377) teaches programming against the operating system. The catalog description lists UNIX commands and utilities, the file system with links and access control, processes and threads, shell scripting, networking with sockets and client-server programming, inter-process communication with pipes and signals, version control and an introduction to cloud computing, plus a comprehensive programming project. Public syllabi pair Sobell's *A Practical Guide to Linux Commands, Editors, and Shell Programming* with Stevens and Rago's *Advanced Programming in the UNIX Environment* (APUE), and some sections give tests of many short multiple-choice and fill-in questions, so exact details (flags, return values, signal names) matter.

This page is a finals-week review: the facts and rules exams test, the classic trace questions (counting forks, redirection order, what `make` rebuilds) worked out, and a practice exam. The ideas are taught in the chapters below.

| Course topic | Where it is taught in depth |
|---|---|
| The shell, file descriptors, fork and exec, pipes, signals, sockets, C memory | [Systems programming in Unix](../systems-and-theory/systems-programming) |
| Processes, threads, scheduling, virtual memory, file systems | [Operating systems](../systems-and-theory/operating-systems) |
| Threads and shared state | [Threads, processes and shared state](../concurrency-networking/threads-and-processes) |
| Races, mutexes, deadlock | [Locks, races and deadlocks](../concurrency-networking/locks-races-deadlocks) |
| TCP, ports, client-server | [TCP/IP, UDP and DNS](../concurrency-networking/tcp-ip-and-dns) |
| Version control | [Git internals](../software-engineering/git-internals) |
| Machine-level view of pointers and the stack | [CS 2340 review](./cs-2340-computer-architecture) |
| Permissions, injection and least privilege | [Security fundamentals](../software-engineering/security-fundamentals) |

## Files, links and permissions

### The file system

Everything is a file in one tree rooted at `/`: regular files, directories, devices (`/dev`), pipes and sockets. A file's metadata (owner, permissions, size, timestamps, block locations) lives in an **inode**; a **directory** is a table mapping names to inode numbers. So a name is not the file, only a pointer to it, which is what makes links work.

- A **hard link** (`ln target name`) is a second directory entry for the same inode. The inode's **link count** goes up; the data is freed only when the count reaches 0 and no process has it open. Hard links cannot cross file systems or (normally) point to directories.
- A **symbolic link** (`ln -s target name`) is a small file containing a path. It can cross file systems and point to directories, but if the target is removed it **dangles**.

### Permissions

`ls -l` shows a type character and three `rwx` triples for the **user** (owner), **group** and **others**: `-rwxr-x---` is a regular file that the owner can read, write and execute, the group can read and execute, and others cannot touch. In octal each triple is a digit with $r = 4$, $w = 2$, $x = 1$, so that is `750`.

| Permission | On a file | On a directory |
|---|---|---|
| r | Read contents | List names (`ls`) |
| w | Modify contents | Create, delete, rename entries |
| x | Run as a program | Enter it and reach files inside (`cd`, path lookup) |

Deleting a file needs write permission on the **directory**, not on the file. `chmod 754 f` or `chmod u+x,g-w f` changes permissions; `chown` changes the owner. The **umask** removes bits from the default: new files start from `666`, directories from `777`, and the umask's bits are cleared, so umask `022` gives `644` files and `755` directories. The **setuid** bit (`chmod u+s`, shown as `s` in the owner's x position) runs a program with its owner's privileges; that is how `passwd` can write the password database.

```python
def perm_string(mode):
    """Octal permission bits (e.g. 0o754) to the rwx string ls -l shows."""
    out = ""
    for shift in (6, 3, 0):
        bits = (mode >> shift) & 7
        out += ("r" if bits & 4 else "-") + ("w" if bits & 2 else "-") + ("x" if bits & 1 else "-")
    return out


def apply_umask(umask, directory=False):
    return (0o777 if directory else 0o666) & ~umask


def test_permissions():
    assert perm_string(0o750) == "rwxr-x---"
    assert perm_string(0o754) == "rwxr-xr--"
    assert perm_string(0o644) == "rw-r--r--"
    assert apply_umask(0o022) == 0o644 and apply_umask(0o022, directory=True) == 0o755
    assert apply_umask(0o027) == 0o640 and apply_umask(0o027, directory=True) == 0o750
    assert apply_umask(0o077) == 0o600
```

## Commands and utilities

The commands that tests ask about, grouped by job:

| Job | Commands |
|---|---|
| Navigate and inspect | `pwd`, `cd`, `ls -la`, `file`, `stat`, `du -sh`, `df -h` |
| Read text | `cat`, `less`, `head -n 5`, `tail -f`, `wc -l` |
| Search and filter | `grep -i -v -c -n -r`, `find . -name '*.c' -type f -mtime -1`, `cut -d: -f1`, `tr`, `sort -n -r -k2`, `uniq -c`, `sed 's/old/new/g'`, `awk -F: '{print $1}'` |
| Processes and jobs | `ps aux`, `top`, `kill -TERM pid`, `jobs`, `fg`, `bg`, `cmd &`, `nohup` |
| Archives and remote | `tar -czf x.tgz dir`, `tar -xzf x.tgz`, `ssh`, `scp` |

`uniq` only removes **adjacent** duplicates, so it almost always follows `sort`. Building a pipeline is the standard written question: the five most frequent first fields of a log are `cut -d' ' -f1 access.log | sort | uniq -c | sort -rn | head -5`.

## The shell

### Redirection and pipes

Every process starts with three file descriptors: 0 (standard input), 1 (standard output) and 2 (standard error). `>` sends fd 1 to a file (truncating), `>>` appends, `<` reads fd 0 from a file, `2>` redirects errors, and `cmd1 | cmd2` connects the first's fd 1 to the second's fd 0.

Redirections are applied **left to right**, and `2>&1` means "make fd 2 point where fd 1 points **right now**". So:

- `cmd > out 2>&1`: fd 1 goes to `out`, then fd 2 copies it. Both streams go to the file.
- `cmd 2>&1 > out`: fd 2 copies fd 1 while it is still the terminal, then fd 1 moves to `out`. Errors still appear on screen.

```python
def apply_redirections(tokens, terminal="tty"):
    """Simulate the shell's left-to-right processing of > file, 2> file and 2>&1."""
    fds = {0: terminal, 1: terminal, 2: terminal}
    for tok in tokens:
        if tok.startswith("2>&1"):
            fds[2] = fds[1]                     # copy the current target, not a live link
        elif tok.startswith("2>"):
            fds[2] = tok[2:]
        elif tok.startswith(">"):
            fds[1] = tok[1:]
        elif tok.startswith("<"):
            fds[0] = tok[1:]
    return fds


def test_redirection_order():
    assert apply_redirections([">out", "2>&1"]) == {0: "tty", 1: "out", 2: "out"}
    assert apply_redirections(["2>&1", ">out"]) == {0: "tty", 1: "out", 2: "tty"}
    assert apply_redirections(["<in", ">out", "2>err"]) == {0: "in", 1: "out", 2: "err"}
```

### Variables, quoting and scripts

- `name=value` with **no spaces** around `=`. Read it with `$name` or `${name}`. `export` passes it to child processes.
- **Single quotes** take everything literally. **Double quotes** expand `$var` and `$(cmd)` but keep spaces together, so always write `"$var"`. `$(cmd)` (or backquotes) substitutes a command's output.
- Special parameters: `$0` (script name), `$1` to `$9` (arguments), `$#` (argument count), `"$@"` (all arguments, each kept separate), `$?` (exit status of the last command, 0 meaning success), `$$` (this shell's PID), `$!` (PID of the last background job).
- Tests: `[ -f file ]`, `[ -d dir ]`, `[ -z "$s" ]`, `[ "$a" = "$b" ]` for strings, `[ "$n" -lt 10 ]` for numbers (`-eq -ne -lt -le -gt -ge`). Arithmetic is `$(( n + 1 ))`.

```bash
#!/bin/bash
# Usage: countc.sh DIR  -- count .c files under DIR and report the largest one
if [ $# -ne 1 ]; then
    echo "usage: $0 DIR" >&2
    exit 1
fi
if [ ! -d "$1" ]; then
    echo "$1: not a directory" >&2
    exit 2
fi
count=0
for f in $(find "$1" -name '*.c' -type f); do
    count=$(( count + 1 ))
done
echo "$count C files"
largest=$(find "$1" -name '*.c' -type f -printf '%s %p\n' | sort -rn | head -1)
echo "largest: ${largest:-none}"
```

(The `for f in $(find ...)` loop breaks on file names with spaces; `find ... | wc -l` or `while read -r f` is safer. Pointing that out is worth marks.)

### Make and the build

`gcc` runs four stages: preprocess (`-E`, expands `#include` and macros), compile to assembly (`-S`), assemble to an object file (`-c`), and link object files and libraries into an executable (`-o prog`). `-g` adds debugging information for `gdb`, `-Wall` turns on warnings, `-l m` links a library.

A **Makefile** rule is a target, its prerequisites, and a recipe whose lines **must start with a tab**. `make` rebuilds a target when it is missing or older than any prerequisite, recursively. Automatic variables: `$@` (the target), `$<` (the first prerequisite), `$^` (all prerequisites). `.PHONY: clean` marks targets that are not files.

```make
CC = gcc
CFLAGS = -Wall -g

prog: main.o util.o
	$(CC) $(CFLAGS) -o $@ $^

main.o: main.c util.h
	$(CC) $(CFLAGS) -c $<

util.o: util.c util.h
	$(CC) $(CFLAGS) -c $<

.PHONY: clean
clean:
	rm -f prog *.o
```

```python
MAKE_RULES = {"prog": ["main.o", "util.o"], "main.o": ["main.c", "util.h"], "util.o": ["util.c", "util.h"]}


def make_rebuilds(rules, touched, goal="prog"):
    """Targets make would rebuild after the files in `touched` change, starting from an up-to-date build."""
    rebuilt = []

    def visit(target):
        deps = rules.get(target, [])
        stale = False
        for dep in deps:
            visit(dep)
            stale |= dep in touched or dep in rebuilt
        if deps and stale and target not in rebuilt:
            rebuilt.append(target)

    visit(goal)
    return rebuilt


def test_make():
    assert make_rebuilds(MAKE_RULES, {"util.h"}) == ["main.o", "util.o", "prog"]
    assert make_rebuilds(MAKE_RULES, {"main.c"}) == ["main.o", "prog"]
    assert make_rebuilds(MAKE_RULES, set()) == []
```

## C and memory

- A pointer holds an address. `&x` takes an address, `*p` follows one, and `p + 1` advances by **one element** (`sizeof(*p)` bytes), not one byte. An array name used in an expression becomes a pointer to its first element, so `a[i]` is `*(a + i)`, but `sizeof a` still gives the whole array's size.
- Locals live on the **stack** and die when the function returns; `malloc` allocates on the **heap** until `free`. Classic bugs: returning a pointer to a local, forgetting `free` (leak), using memory after `free`, freeing twice, and `malloc(strlen(s))` for a copy (no room for the terminating `'\0'`; use `strlen(s) + 1`).
- Strings are `char` arrays ending in `'\0'`. `strcpy` and `gets` do not check sizes; `strncpy`, `snprintf` and `fgets` take a limit.
- `valgrind` reports leaks and invalid reads and writes; `gdb` sets breakpoints (`break`), steps (`next`, `step`), prints (`print x`) and shows the stack (`bt`).

```c
int a[] = {10, 20, 30};
int *p = a;
printf("%d %d %d\n", *p, *(p + 1), p[2]);   /* 10 20 30 */
p++;
printf("%d %ld\n", *p, p - a);              /* 20 1: pointer difference counts elements */

char *dup(const char *s) {
    char *copy = malloc(strlen(s) + 1);      /* + 1 for the terminating '\0' */
    if (copy == NULL) return NULL;
    strcpy(copy, s);
    return copy;                             /* caller must free(copy) */
}
```

## File I/O system calls

`open(path, flags, mode)` returns the **lowest unused** descriptor or $-1$ with `errno` set; flags combine `O_RDONLY`, `O_WRONLY` or `O_RDWR` with `O_CREAT`, `O_TRUNC`, `O_APPEND`. `read(fd, buf, n)` returns the number of bytes read (possibly fewer than `n`), 0 at end of file, $-1$ on error; `write` is similar; `lseek(fd, offset, SEEK_SET)` moves the file offset; `close` frees the descriptor.

The kernel keeps three levels of tables: each process's **descriptor table** points into a system-wide **open file table** (which holds the current offset and flags), which points to the **inode**. `dup2(old, new)` makes `new` refer to the same open file entry as `old`. After `fork`, parent and child descriptors point to the **same** open file entries, so they **share offsets**; two separate `open` calls create separate entries with separate offsets.

**The `stdio` buffer** sits above these calls. `printf` writes into a user-space buffer that is flushed at a newline (when output is a terminal), when full, at `fflush`, or at exit. A `fork` copies the buffer, so `printf("A"); fork(); printf("B\n");` prints `AB` twice: the unflushed A is in both processes' buffers. Redirected to a file, output is fully buffered, so even `printf("A\n")` before a `fork` is printed twice.

## Processes: fork, exec, wait

`fork()` returns twice: 0 in the child and the child's PID in the parent ($-1$ on failure). The child gets a copy of the parent's memory, open descriptors and signal dispositions. `exec` replaces the current program with a new one and **does not return** on success, so code after a successful `exec` never runs. The family names encode the arguments: `l` (list: `execl(path, "ls", "-l", NULL)`), `v` (vector: an `argv` array), `p` (search `PATH` for the program), `e` (pass an environment). By convention `argv[0]` is the program's name.

`wait(&status)` blocks until any child ends; `waitpid(pid, &status, options)` waits for a particular one, and with `WNOHANG` returns immediately if none has finished. Decode the status with `WIFEXITED(status)` and `WEXITSTATUS(status)`. A child that has exited but not been waited for is a **zombie**; a child whose parent died is an **orphan** and is adopted by `init` (PID 1), which reaps it.

```c
pid_t pid = fork();
if (pid < 0) { perror("fork"); exit(1); }
if (pid == 0) {                              /* child */
    execlp("ls", "ls", "-l", (char *)NULL);
    perror("execlp");                        /* reached only if exec failed */
    _exit(127);
}
int status;
waitpid(pid, &status, 0);                    /* parent */
if (WIFEXITED(status)) printf("exit %d\n", WEXITSTATUS(status));
```

### Counting forks

Every `fork` doubles the processes executing at that point. $n$ sequential forks give $2^n$ processes. In `for (i = 0; i < 3; i++) { fork(); printf("x\n"); }`, iteration $k$ prints once per process alive then: $2 + 4 + 8 = 14$ lines from 8 processes. With **short-circuit** operators, only some processes reach the later forks: in `fork() && fork() || fork();` the original parent sees a nonzero first fork and goes on to the second; the child of the first fork gets 0, skips the `&&` and runs the third fork; and so on. The result is 5 processes.

<figure>
<svg viewBox="0 0 360 170" width="360" role="img" aria-label="Process tree for two calls to fork. P forks C1 at the first call. At the second call both P and C1 fork, creating C2 from P and C3 from C1. Four processes in total.">
  <g fill="none" stroke="currentColor" stroke-width="1.3">
    <rect x="150" y="14" width="60" height="28" rx="6"/>
    <rect x="60" y="74" width="60" height="28" rx="6"/><rect x="240" y="74" width="60" height="28" rx="6"/>
    <rect x="20" y="132" width="60" height="28" rx="6"/>
    <path d="M165 42 L95 74 M195 42 L265 74 M80 102 L55 132"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" text-anchor="middle">
    <text x="180" y="33">P</text><text x="90" y="93">C1</text><text x="270" y="93">C2</text><text x="50" y="151">C3</text>
    <text x="104" y="56">fork 1</text><text x="262" y="56">fork 2</text><text x="104" y="125">fork 2</text>
    <text x="230" y="140">2 forks, 4 processes</text>
  </g>
</svg>
<figcaption>After fork(); fork(); the original P has two children (one per call), and C1, created by the first call, runs the second call too and creates C3. Each call doubles the number of processes that execute it.</figcaption>
</figure>

```python
def fork_values(expr):
    """Values of a C expression built from fork(), && and ||, one per process that results.
    fork() is truthy (the child's PID) in the parent and 0 in the child."""
    kind = expr[0]
    if kind == "fork":
        return [1, 0]
    left_values = fork_values(expr[1])
    out = []
    for v in left_values:
        short_circuit = (kind == "and" and not v) or (kind == "or" and v)
        if short_circuit:
            out.append(1 if v else 0)
        else:
            out.extend(1 if w else 0 for w in fork_values(expr[2]))
    return out


def run_fork_program(statements):
    """statements: ('expr', e) runs e in every process; ('print',) prints once per process.
    Returns (number of processes at the end, lines printed)."""
    processes, lines = 1, 0
    for stmt in statements:
        if stmt[0] == "expr":
            processes *= len(fork_values(stmt[1]))
        else:
            lines += processes
    return processes, lines


FORK = ("fork",)


def test_fork_counting():
    assert run_fork_program([("expr", FORK)] * 3 + [("print",)]) == (8, 8)
    loop = [("expr", FORK), ("print",)] * 3                      # for (i = 0; i < 3; i++) { fork(); print }
    assert run_fork_program(loop) == (8, 14)
    assert len(fork_values(("or", ("and", FORK, FORK), FORK))) == 5
    assert len(fork_values(("and", FORK, FORK))) == 3
    assert len(fork_values(("or", FORK, FORK))) == 3
```

## Signals

A **signal** is an asynchronous notification. The default action is to terminate, ignore, stop or continue; a program can install a **handler** with `sigaction` (or the older `signal`) or ignore the signal, except that `SIGKILL` and `SIGSTOP` can be neither caught nor ignored.

| Signal | Number on Linux | Sent when | Default |
|---|---|---|---|
| `SIGINT` | 2 | Ctrl-C | Terminate |
| `SIGKILL` | 9 | `kill -9` | Terminate (cannot be caught) |
| `SIGSEGV` | 11 | Invalid memory access | Terminate with core dump |
| `SIGPIPE` | 13 | Writing to a pipe with no reader | Terminate |
| `SIGALRM` | 14 | `alarm(n)` timer expires | Terminate |
| `SIGTERM` | 15 | `kill pid` (the default signal) | Terminate |
| `SIGCHLD` | 17 | A child stopped or exited | Ignore |
| `SIGTSTP` | 20 | Ctrl-Z | Stop |

`kill(pid, sig)` sends a signal from a program; the shell's `kill` does the same. A handler should do very little (set a flag, call only async-signal-safe functions such as `write`), because it can interrupt the program anywhere. A `SIGCHLD` handler that loops on `waitpid(-1, NULL, WNOHANG)` reaps every finished child and prevents zombies.

## Threads

A **thread** is a separate flow of control inside one process. Threads share the address space (globals, heap, open files) but each has its own stack, registers and program counter. `pthread_create(&tid, NULL, func, arg)` starts one, `pthread_join(tid, &result)` waits for it, and programs link with `-pthread`. Because memory is shared, `counter++` from two threads is a **race**: it is a load, an add and a store, and two threads can interleave them and lose updates. Protect it with a mutex.

```c
pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
long counter = 0;

void *worker(void *arg) {
    for (int i = 0; i < 1000000; i++) {
        pthread_mutex_lock(&lock);
        counter++;                           /* critical section */
        pthread_mutex_unlock(&lock);
    }
    return NULL;
}
/* main: pthread_create two workers, pthread_join both; counter is exactly 2000000 */
```

Deadlock, condition variables and semaphores are in [Locks, races and deadlocks](../concurrency-networking/locks-races-deadlocks).

## Inter-process communication

`pipe(fd)` creates a one-way channel: **`fd[0]` is the read end and `fd[1]` the write end**. A reader gets end of file only when **every** write end is closed, so each process must close the ends it does not use; forgetting this is why pipelines hang. Writing to a pipe whose read ends are all closed raises `SIGPIPE`. A **FIFO** (`mkfifo`) is a named pipe that unrelated processes can open by path. Shared memory and message queues are the other System V and POSIX IPC mechanisms.

How the shell runs `ls -l | wc -l`:

```c
int fd[2];
pipe(fd);
if (fork() == 0) {                           /* first child: ls */
    dup2(fd[1], STDOUT_FILENO);              /* stdout -> write end */
    close(fd[0]); close(fd[1]);
    execlp("ls", "ls", "-l", (char *)NULL);
    _exit(127);
}
if (fork() == 0) {                           /* second child: wc */
    dup2(fd[0], STDIN_FILENO);               /* stdin <- read end */
    close(fd[0]); close(fd[1]);
    execlp("wc", "wc", "-l", (char *)NULL);
    _exit(127);
}
close(fd[0]); close(fd[1]);                  /* parent keeps no ends, or wc never sees EOF */
wait(NULL); wait(NULL);
```

<figure>
<svg viewBox="0 0 360 150" width="360" role="img" aria-label="Two processes connected by a pipe. The ls process has descriptor 1 pointing to the write end of the pipe. The wc process has descriptor 0 pointing to the read end. Descriptors 2 of both, ls's descriptor 0 and wc's descriptor 1 stay on the terminal.">
  <defs><marker id="pipe-arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.3">
    <rect x="10" y="30" width="90" height="90"/><rect x="260" y="30" width="90" height="90"/>
    <rect x="135" y="62" width="90" height="26" rx="12"/>
    <path d="M10 60 H100 M10 90 H100 M260 60 H350 M260 90 H350"/>
  </g>
  <g fill="none" stroke="currentColor" stroke-width="1.3" marker-end="url(#pipe-arr)">
    <path d="M100 75 H133"/><path d="M225 75 H258"/>
  </g>
  <g fill="currentColor" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" text-anchor="middle">
    <text x="55" y="22">ls -l</text><text x="305" y="22">wc -l</text>
    <text x="55" y="50">0: terminal</text><text x="55" y="80">1: pipe</text><text x="55" y="110">2: terminal</text>
    <text x="305" y="50">0: pipe</text><text x="305" y="80">1: terminal</text><text x="305" y="110">2: terminal</text>
    <text x="180" y="80">pipe</text>
    <text x="117" y="66">fd[1]</text><text x="243" y="66">fd[0]</text>
    <text x="180" y="142">data flows left to right through a kernel buffer</text>
  </g>
</svg>
<figcaption>Descriptor tables after the two dup2 calls. ls writes to descriptor 1 and wc reads descriptor 0 as usual; neither program knows a pipe is involved.</figcaption>
</figure>

## Sockets and client-server programs

A TCP **server** calls `socket` (create an endpoint), `bind` (attach an address and port), `listen` (mark it passive with a backlog), then loops on `accept`, which blocks until a client connects and returns a **new** descriptor for that connection. A **client** calls `socket` then `connect`. Both sides then use `read`/`write` (or `send`/`recv`) and `close`. Port numbers and addresses go over the network in big-endian **network byte order**: convert with `htons` and `htonl`.

A **concurrent server** handles many clients at once. The fork-per-client pattern: after `accept`, `fork`; the **child closes the listening socket** and serves the client; the **parent closes the connected socket** and goes back to `accept`, reaping children with a `SIGCHLD` handler. The thread-per-client pattern passes the connected descriptor to a new thread instead. UDP skips the connection: `sendto` and `recvfrom` with an address on every message.

## Version control and the cloud

Git keeps a full history in every clone. The daily loop is `git status`, `git add`, `git commit -m`, `git pull`, `git push`; branches are cheap (`git switch -c feature`, `git merge`). How it works inside is in [Git internals](../software-engineering/git-internals). The cloud unit covers virtual machines (for example VirtualBox locally, or rented servers), reaching them with `ssh`, and the idea that infrastructure is rented on demand.

## Common exam mistakes

- **Swapping the pipe ends.** `fd[0]` reads, `fd[1]` writes (0 like standard input, 1 like standard output).
- **Leaving pipe ends open.** The reader never sees end of file while any write end is open, including the parent's copy.
- **Reading `2>&1 > out` as "everything to out".** Order matters; the copy is taken when `2>&1` is processed.
- **Expecting code after `exec` to run.** It runs only if `exec` failed.
- **Counting fork output without the doubling.** Work out how many processes reach each statement, and remember short-circuit evaluation.
- **Forgetting the stdio buffer.** Unflushed `printf` output is duplicated by `fork`.
- **Saying `uniq` removes all duplicates.** Only adjacent ones; sort first.
- **Spaces around `=` in shell assignments**, or unquoted `$var` that splits on spaces.
- **Spaces instead of a tab** in a Makefile recipe.
- **Thinking you need write permission on a file to delete it.** You need write and execute permission on its directory.
- **`malloc(strlen(s))` for a string copy.** One byte short.
- **Trying to catch `SIGKILL`.** Neither `SIGKILL` nor `SIGSTOP` can be caught or ignored.
- **Closing the wrong socket in a forking server.** The child closes the listening socket; the parent closes the connected one.

## Explain it simply

Unix gives you a small set of tools that each do one job, and a way to plug them together. Files are named pointers to data, and a file's permissions say who may read, change or run it. The shell is a little language for launching programs and wiring their inputs and outputs, so the output of one program can flow straight into the next. Underneath, a program makes a copy of itself to start another program, and the copy then turns into the new program; that is how every command you type gets run. Programs can poke each other with signals, talk through pipes, or talk across the network through sockets, which work the same way whether the other end is next door or across the world.

**Analogy.** `fork` is a photocopier for running programs: the copy is identical, down to what it was about to do next, except it is told "you are the copy". `exec` is the copy throwing away its script and picking up a different one. A pipe is a pneumatic tube between two desks: one desk drops papers in, the other takes them out, and when the sender leaves and the tube is empty, the receiver knows there is nothing more.

## Practice questions

A practice exam in the style of a CS 3377 test. Work each on paper before opening the answers.

1. `ls -l` shows `-rwxr-x--- 2 alice staff 812 Dec 1 10:02 run.sh`. Who can execute it? What does the 2 mean? What is the octal mode?
2. What permissions result from `chmod 754 f`? With umask `027`, what permissions do new files and new directories get?
3. After `echo hi > a; ln a b; ln -s a c; rm a`, what do `cat b` and `cat c` print, and why? What is `b`'s link count?
4. Write a pipeline that prints the five most common first fields in `access.log` with their counts. Why must `sort` come before `uniq`?
5. Where do standard output and standard error go in `cmd > out 2>&1` and in `cmd 2>&1 > out`?
6. With `name=World`, what do `echo '$name'`, `echo "$name"`, `echo "$(echo hi) $name"` and `echo $#` (in an interactive shell with no arguments) print?
7. Write a bash script that requires exactly one argument, exits with status 1 and a usage message otherwise, and prints how many lines of the named file contain `ERROR`.
8. Give the meaning of `$0`, `$1`, `$#`, `"$@"`, `$?` and `$$`.
9. For the Makefile on this page, what is rebuilt after `touch util.h`? After `touch main.c`? What do `$@`, `$<` and `$^` expand to in the `prog` rule?
10. Give the `gcc` commands to compile `main.c` and `util.c` separately and link them into `prog` with debugging information. What does `-c` do?
11. What does this print, and what is wrong with `dup`? `int a[] = {10, 20, 30}; int *p = a + 1; printf("%d %d", *p, *(p + 1));` and `char *dup(char *s) { char *c = malloc(strlen(s)); strcpy(c, s); return c; }`
12. How many processes exist after `fork(); fork(); fork();`? How many lines does `for (i = 0; i < 3; i++) { fork(); printf("x\n"); }` print? How many processes result from `fork() && fork() || fork();`?
13. What is printed by `printf("A"); fork(); printf("B\n");` on a terminal? What about `printf("A\n"); fork(); printf("B\n");` with output redirected to a file?
14. Explain each `close` in the `ls -l | wc -l` code on this page. What happens if the parent does not close `fd[1]`?
15. What are zombie and orphan processes? Show how a server can avoid zombies.
16. Which signals cannot be caught? What do Ctrl-C and Ctrl-Z send? What is the difference between `kill pid` and `kill -9 pid`?
17. A parent opens a file, then forks; each process writes 5 bytes. Can one write overwrite the other? What changes if each process opens the file itself after the fork?
18. What do threads of one process share, and what is private to each? Why can two threads incrementing a shared counter a million times each end with less than two million, and how is it fixed?
19. List the system calls a TCP server makes before it can read from a client. What does `accept` return? In a fork-per-client server, which descriptors do the parent and child each close?
20. What does `execvp("ls", argv)` do if it succeeds? Why do the `l`, `v`, `p` and `e` letters matter? What should `argv[0]` be, and what must end the array?

::: details Answers
1. The owner (alice) and members of the group staff. The 2 is the hard link count: two directory entries name this inode. Octal 750.
2. `rwxr-xr--`. New files: $666$ with the bits of $027$ cleared, $640$ (`rw-r-----`). New directories: $777$ with them cleared, $750$ (`rwxr-x---`).
3. `cat b` prints `hi`: `b` is another name for the same inode, whose link count dropped from 2 to 1, so the data remains. `cat c` fails with "No such file or directory": `c` holds the path `a`, which no longer exists. `b`'s link count is 1.
4. `cut -d' ' -f1 access.log | sort | uniq -c | sort -rn | head -5`. `uniq` only collapses adjacent duplicates, so equal lines must be next to each other first.
5. `cmd > out 2>&1`: both go to `out`. `cmd 2>&1 > out`: standard error goes to the terminal (fd 2 copied fd 1 before fd 1 was redirected), standard output to `out`.
6. `$name` literally; `World`; `hi World`; `0`.
7. One possible script:

   ```bash
   #!/bin/bash
   if [ $# -ne 1 ]; then
       echo "usage: $0 FILE" >&2
       exit 1
   fi
   grep -c 'ERROR' "$1"
   ```

   `grep -c` counts matching lines. Quoting `"$1"` keeps file names with spaces intact.
8. `$0` the script name; `$1` the first argument; `$#` the number of arguments; `"$@"` all arguments as separate words; `$?` the exit status of the last command; `$$` the shell's process ID.
9. After `touch util.h`: `main.o`, `util.o`, then `prog`. After `touch main.c`: `main.o` and `prog`. In the `prog` rule, `$@` is `prog`, `$<` is `main.o` and `$^` is `main.o util.o`.
10. `gcc -g -c main.c`, `gcc -g -c util.c`, `gcc -g -o prog main.o util.o`. `-c` compiles and assembles to an object file without linking.
11. It prints `20 30`. `dup` allocates `strlen(s)` bytes but `strcpy` writes `strlen(s) + 1` (the terminating zero), a one-byte heap overflow; it also does not check `malloc` for `NULL`.
12. 8 processes. 14 lines ($2 + 4 + 8$). 5 processes.
13. `AB` twice (`AB\nAB\n`): the A is still in the buffer when `fork` copies it. With output to a file, stdio is fully buffered, so `A\n` is also unflushed at the `fork`, and the file gets `A`, `B`, `A`, `B` (each process flushes its own buffer at exit).
14. Each child closes both original ends after `dup2`, because it now uses descriptor 0 or 1 and the extra copies would keep the pipe open. The parent closes both because it uses neither end. If the parent keeps `fd[1]`, `wc` never receives end of file (a write end is still open), so it waits forever and the parent's `wait` hangs too.
15. A zombie has exited but its parent has not collected its status with `wait`; it keeps a process table entry. An orphan's parent exited first; `init` adopts and reaps it. A server avoids zombies by installing a `SIGCHLD` handler that runs `while (waitpid(-1, NULL, WNOHANG) > 0) ;`.
16. `SIGKILL` and `SIGSTOP`. Ctrl-C sends `SIGINT`; Ctrl-Z sends `SIGTSTP`. `kill pid` sends `SIGTERM`, which the program can catch to clean up; `kill -9` sends `SIGKILL`, which ends it immediately.
17. No: after `fork` both descriptors refer to one open file entry with one shared offset, so the second write starts where the first ended, and the file gets 10 bytes. If each process opens the file separately, each has its own offset starting at 0, and the second write overwrites the first.
18. Shared: code, globals, heap, open files. Private: stack, registers, program counter (and thread-local storage). `counter++` is a separate load, add and store; if both threads load the same value before either stores, one increment is lost. Fix: protect it with a mutex, or use an atomic increment.
19. `socket`, `bind`, `listen`, `accept`. `accept` returns a new descriptor for that one connection (the listening socket stays open for more clients). The child closes the listening descriptor; the parent closes the connected descriptor.
20. It replaces the process image with `ls`, searching `PATH`, and never returns. The letters choose how arguments are passed (`l` a list, `v` an array), whether `PATH` is searched (`p`) and whether a new environment is given (`e`). `argv[0]` should be the program name, and the array must end with a `NULL` pointer.
:::

```python
def test_practice_answers():
    assert perm_string(0o750) == "rwxr-x---"                               # Q1
    assert perm_string(0o754) == "rwxr-xr--"                               # Q2
    assert (apply_umask(0o027), apply_umask(0o027, True)) == (0o640, 0o750)
    assert apply_redirections([">out", "2>&1"])[2] == "out"                # Q5
    assert apply_redirections(["2>&1", ">out"])[2] == "tty"
    assert make_rebuilds(MAKE_RULES, {"util.h"}) == ["main.o", "util.o", "prog"]   # Q9
    assert make_rebuilds(MAKE_RULES, {"main.c"}) == ["main.o", "prog"]
    assert run_fork_program([("expr", FORK)] * 3)[0] == 8                  # Q12
    assert run_fork_program([("expr", FORK), ("print",)] * 3)[1] == 14
    assert len(fork_values(("or", ("and", FORK, FORK), FORK))) == 5
```

## Further reading

- [The Linux Command Line](https://linuxcommand.org/tlcl.php) by William Shotts (CC BY-NC-ND). A free book covering the shell, permissions, text tools and shell scripting.
- [GNU Bash Reference Manual](https://www.gnu.org/software/bash/manual/bash.html) and [GNU Make Manual](https://www.gnu.org/software/make/manual/make.html). The official references for quoting, special parameters, redirection and Makefile rules.
- [Beej's Guide to Network Programming](https://beej.us/guide/bgnet/) and [Beej's Guide to Interprocess Communication](https://beej.us/guide/bgipc/) by Brian Hall. Free guides to sockets, pipes, FIFOs and signals in C, with complete examples.
- [Operating Systems: Three Easy Pieces](https://pages.cs.wisc.edu/~remzi/OSTEP/) by Remzi and Andrea Arpaci-Dusseau. Free chapters on the process API (fork, exec, wait), threads and locks.
- [The Linux man-pages project](https://man7.org/linux/man-pages/). Authoritative pages for every system call on this page; `man 2 fork`, `man 7 signal` and `man 7 pipe` are worth reading in full.
- [UT Dallas undergraduate catalog: CS 3377](https://catalog.utdallas.edu/2025/undergraduate/courses/cs3377). The official course description.
