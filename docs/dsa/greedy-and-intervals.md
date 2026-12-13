---
title: "Greedy algorithms and intervals"
description: "When the locally best choice is provably optimal: exchange and stays-ahead arguments, interval scheduling, merging, meeting rooms, and where greedy fails."
---

# Greedy algorithms and intervals

A **greedy algorithm** builds a solution by always taking the choice that looks best right now and never reconsidering. It is fast and simple, but correct only for problems where that local choice provably leads to a global optimum, such as many interval scheduling problems.

## Where this fits

[Backtracking](./backtracking) tries every choice. [Dynamic programming](./dynamic-programming) tries every choice but remembers the results. A **greedy algorithm** tries **one** choice at each step, the one that looks best right now, and never reconsiders. When that works, it is the fastest and simplest algorithm there is, usually a sort followed by a single pass.

The catch is the phrase "when that works". A greedy rule is a claim that a locally best choice is always part of some globally best answer, and that claim needs a proof. Plausible greedy rules are wrong all the time. So this chapter is as much about the proofs as the algorithms: the two standard techniques, **exchange arguments** and **greedy stays ahead**, and the habit of hunting for a counterexample before trusting a rule.

You have met proven greedy algorithms already: Dijkstra, Kruskal and Prim in [Graphs: shortest paths, ordering and connectivity](./graph-algorithms). Problems about **intervals** (meetings, bookings, ranges) are where greedy shows up most in everyday programming, so they get the second half of the chapter. [Sorting](./sorting) and [heaps](./heaps) are the tools.

## A greedy rule that works, and one that does not

**Making change.** To pay an amount with the fewest coins, the greedy rule is "take the largest coin that fits, repeat". With coins 25, 10, 5, 1 it always gives the fewest coins. With coins 4, 3, 1 it does not:

```python
def greedy_change(coins, amount):
    count = 0
    for c in sorted(coins, reverse=True):
        count += amount // c
        amount %= c
    return count if amount == 0 else None


def fewest_coins(coins, amount):
    """Exact answer by dynamic programming."""
    INF = float("inf")
    best = [0] + [INF] * amount
    for a in range(1, amount + 1):
        best[a] = min((best[a - c] + 1 for c in coins if c <= a), default=INF)
    return best[amount] if best[amount] != INF else None


assert greedy_change([25, 10, 5, 1], 63) == fewest_coins([25, 10, 5, 1], 63) == 6
assert greedy_change([4, 3, 1], 6) == 3          # 4 + 1 + 1
assert fewest_coins([4, 3, 1], 6) == 2           # 3 + 3
```

The same rule is right for one coin system and wrong for another. Nothing about the code tells you which. Only an argument about the specific problem can.

## When greedy is correct

Two properties, the same pair as for DP but with one strengthened:

- **Optimal substructure.** After making a choice, what remains is a smaller problem of the same kind, and it should be solved optimally.
- **The greedy-choice property.** There is always an optimal solution that **contains the greedy choice**. So committing to it never closes off the optimum.

DP needs only the first: it does not know which choice is right, so it evaluates all of them. Greedy is what DP becomes when you can prove in advance which choice wins.

### Proof technique 1: the exchange argument

Take any optimal solution that differs from the greedy one. Show that you can swap a piece of it for the greedy choice without making it worse. Repeating the swap turns the optimal solution into the greedy solution, so greedy is optimal too. The cut-property proof for minimum spanning trees was an exchange argument.

### Proof technique 2: greedy stays ahead

Compare the greedy solution with any other solution step by step, and show by induction that after every step greedy is at least as well off by some measure. Then it cannot lose at the end.

### Looking for counterexamples

Before proving a rule, try to break it with tiny inputs: two or three items, ties, one very large item against several small ones, items that overlap many others. Better still, write a brute-force solver and compare on random small inputs, as the tests in this chapter do. A rule that survives a few thousand random cases is worth trying to prove. One that fails gives you the counterexample for free.

## Interval scheduling: the model greedy proof

You have a list of activities, each with a start and end time, and one room. Choose as many activities as possible so that no two overlap. (An activity ending at time 5 and one starting at time 5 do not overlap.)

There are several tempting rules. Three of them are wrong:

| Rule | Counterexample |
|---|---|
| Earliest start first | One long activity that starts first blocks many short ones: `(0, 10)`, `(1, 2)`, `(3, 4)` |
| Shortest first | A short activity straddling two long ones: `(0, 5)`, `(4, 6)`, `(5, 10)` |
| Fewest conflicts first | Fails too, on a larger constructed example |
| **Earliest end first** | Correct |

<!--FIG:greedy-intervals-->
<figure>
<div class="diagram-scroll">
<svg viewBox="0 0 380 138" width="380" role="img" aria-label="Five intervals on a timeline with three chosen by earliest end time">
<defs><marker id="arrgi1" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="currentColor"/></marker></defs>
<g fill="none" stroke="currentColor" stroke-width="1.5"><rect x="20" y="14" width="102" height="20" rx="3" stroke-width="2.8"/><rect x="88" y="44" width="102" height="20" rx="3" stroke-dasharray="4 3"/><rect x="156" y="14" width="102" height="20" rx="3" stroke-width="2.8"/><rect x="54" y="74" width="272" height="20" rx="3" stroke-dasharray="4 3"/><rect x="292" y="14" width="68" height="20" rx="3" stroke-width="2.8"/><path d="M20 110 H360"/><path d="M20 110 v5"/><path d="M54 110 v5"/><path d="M88 110 v5"/><path d="M122 110 v5"/><path d="M156 110 v5"/><path d="M190 110 v5"/><path d="M224 110 v5"/><path d="M258 110 v5"/><path d="M292 110 v5"/><path d="M326 110 v5"/><path d="M360 110 v5"/></g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="13" text-anchor="middle"><text x="71.0" y="29">A</text><text x="139.0" y="59">B</text><text x="207.0" y="29">C</text><text x="190.0" y="89">D</text><text x="326.0" y="29">E</text></g>
<g fill="currentColor" font-family="ui-monospace, monospace" font-size="12" text-anchor="middle"><text x="20" y="129">0</text><text x="88" y="129">2</text><text x="156" y="129">4</text><text x="224" y="129">6</text><text x="292" y="129">8</text><text x="360" y="129">10</text></g>
</svg>
</div>
<figcaption>Earliest end first picks A, then C, then E (bold). B and D (dashed) each overlap something already chosen. Starting with the long interval D would allow only one activity.</figcaption>
</figure>
<!--/FIG-->

The right rule: repeatedly take the activity that **finishes first** among those compatible with what you have taken. Intuition: finishing early leaves the most room for everything else.

```python
def max_non_overlapping(intervals):
    """Largest number of pairwise non-overlapping intervals."""
    count = 0
    free_from = float("-inf")
    for start, end in sorted(intervals, key=lambda iv: iv[1]):    # by end time
        if start >= free_from:
            count += 1
            free_from = end
    return count


assert max_non_overlapping([(0, 10), (1, 2), (3, 4)]) == 2
assert max_non_overlapping([(0, 5), (4, 6), (5, 10)]) == 2
assert max_non_overlapping([]) == 0
```

**Proof that earliest-end-first is optimal (greedy stays ahead).** Let greedy pick $g_1, g_2, \dots, g_k$ in order, and let any other valid selection, sorted by end time, be $o_1, o_2, \dots, o_m$. Claim: for every $i$, $g_i$ ends no later than $o_i$.

- For $i = 1$: greedy picks the activity with the earliest end of all, so $g_1$ ends no later than $o_1$.
- Suppose $g_{i-1}$ ends no later than $o_{i-1}$. Since $o_i$ starts after $o_{i-1}$ ends, it also starts after $g_{i-1}$ ends. So $o_i$ was available to greedy when it chose $g_i$, and greedy chose the available activity that ends earliest. Hence $g_i$ ends no later than $o_i$.

Now suppose the other selection were larger, $m > k$. Then $o_{k+1}$ starts after $o_k$ ends, which is after $g_k$ ends, so greedy could have taken it and would not have stopped at $k$. Contradiction. So $k \ge m$.

Time $O(n \log n)$ for the sort, $O(1)$ extra space besides it.

[435. Non-overlapping Intervals](https://leetcode.com/problems/non-overlapping-intervals/) asks for the fewest intervals to **remove** so the rest do not overlap. That is the same problem: remove everything you do not keep.

```python
def min_removals(intervals):
    return len(intervals) - max_non_overlapping(intervals)


def max_non_overlapping_brute(intervals):
    n, best = len(intervals), 0
    for mask in range(1 << n):
        chosen = sorted(intervals[i] for i in range(n) if mask >> i & 1)
        if all(a[1] <= b[0] for a, b in zip(chosen, chosen[1:])):
            best = max(best, len(chosen))
    return best


assert min_removals([(1, 2), (2, 3), (3, 4), (1, 3)]) == 1


def test_interval_scheduling_matches_brute_force():
    import random
    rng = random.Random(12)
    for _ in range(300):
        ivs = []
        for _ in range(rng.randint(0, 8)):
            s = rng.randint(0, 10)
            ivs.append((s, s + rng.randint(1, 5)))
        assert max_non_overlapping(ivs) == max_non_overlapping_brute(ivs)
```

## Working with intervals

Almost every interval problem starts the same way: **sort**, then sweep left to right keeping a small amount of state.

**Do two intervals overlap?** It is easier to say when they do not: one ends before the other starts. Negating that, closed intervals $[a, b]$ and $[c, d]$ overlap exactly when

$$a \le d \quad \text{and} \quad c \le b.$$

If touching endpoints should not count as overlapping (half-open intervals, or back-to-back meetings), use strict inequalities. **Decide which convention the problem uses before writing any comparison.** Most interval bugs are a `<` that should be `<=`.

### Merging overlapping intervals

[56. Merge Intervals](https://leetcode.com/problems/merge-intervals/): combine all overlapping intervals. Sort by start. Then each interval either overlaps the last merged one (extend it) or starts a new group.

```python
def merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:             # overlaps or touches the last one
            merged[-1][1] = max(merged[-1][1], end)       # max: the new one may be nested inside
        else:
            merged.append([start, end])
    return merged


assert merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]
assert merge_intervals([[1, 10], [2, 3], [4, 5]]) == [[1, 10]]      # nested intervals
assert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]                # touching counts here
```

**Why sorting by start makes one pass enough.** After sorting, every later interval starts at or after the current one. So if the next interval does not overlap the group being built (its start is beyond the group's end), no later interval can either, and the group is finished for good. The `max` matters: an interval can be entirely inside the previous one, and taking its end would shrink the group.

Time $O(n \log n)$, space $O(n)$ for the output.

### Inserting into sorted, non-overlapping intervals

[57. Insert Interval](https://leetcode.com/problems/insert-interval/): the list is already sorted and disjoint, so no sort is needed. Three phases: everything entirely before the new interval, everything that overlaps it (absorbed into it), everything after.

```python
def insert_interval(intervals, new):
    start, end = new
    result = []
    i, n = 0, len(intervals)
    while i < n and intervals[i][1] < start:          # ends before the new one starts
        result.append(intervals[i])
        i += 1
    while i < n and intervals[i][0] <= end:           # overlaps: absorb it
        start = min(start, intervals[i][0])
        end = max(end, intervals[i][1])
        i += 1
    result.append([start, end])
    result.extend(intervals[i:])
    return result


assert insert_interval([[1, 3], [6, 9]], [2, 5]) == [[1, 5], [6, 9]]
assert insert_interval([[1, 2], [3, 5], [6, 7], [8, 10], [12, 16]], [4, 8]) == [[1, 2], [3, 10], [12, 16]]
assert insert_interval([], [5, 7]) == [[5, 7]]
```

Time $O(n)$.

### Meeting rooms: how many overlap at once?

[252. Meeting Rooms](https://leetcode.com/problems/meeting-rooms/) asks whether one person can attend every meeting: sort by start and check that each meeting starts no earlier than the previous one ends.

[253. Meeting Rooms II](https://leetcode.com/problems/meeting-rooms-ii/) asks for the minimum number of rooms. The answer is the largest number of meetings in progress at the same moment. Fewer rooms cannot work, since at that moment each of those meetings needs its own room. And that many rooms is enough, which the greedy below demonstrates: it only opens a new room when every existing room is busy at that instant.

Process meetings by start time, and keep the end times of the rooms in use in a min-heap. The room that frees up soonest is at the top. If it is free by the time the next meeting starts, reuse it. Otherwise open a new room.

```python
import heapq


def min_meeting_rooms(meetings):
    ends = []                                         # end times of rooms in use
    for start, end in sorted(meetings):
        if ends and ends[0] <= start:
            heapq.heapreplace(ends, end)              # reuse the room that frees up first
        else:
            heapq.heappush(ends, end)                 # every room is busy: open another
    return len(ends)


assert min_meeting_rooms([(0, 30), (5, 10), (15, 20)]) == 2
assert min_meeting_rooms([(7, 10), (2, 4)]) == 1
assert min_meeting_rooms([(1, 5), (5, 9)]) == 1       # back-to-back shares a room
```

A second method, the **sweep line**, is worth knowing because it generalizes. Turn every meeting into two events, +1 at its start and -1 at its end. Sort the events and keep a running sum. The maximum of the running sum is the answer.

```python
def min_meeting_rooms_sweep(meetings):
    events = []
    for start, end in meetings:
        events.append((start, 1))
        events.append((end, -1))
    events.sort()                 # at equal times (t, -1) sorts before (t, 1): ends are handled first
    rooms = busiest = 0
    for _, change in events:
        rooms += change
        busiest = max(busiest, rooms)
    return busiest


def test_meeting_rooms_methods_agree():
    import random
    rng = random.Random(13)
    for _ in range(300):
        ms = []
        for _ in range(rng.randint(0, 10)):
            s = rng.randint(0, 12)
            ms.append((s, s + rng.randint(1, 6)))
        assert min_meeting_rooms(ms) == min_meeting_rooms_sweep(ms)
```

The tie-breaking is where the convention lives. Because `(5, -1)` sorts before `(5, 1)`, a meeting ending at 5 releases its room before one starting at 5 claims it. If touching meetings should conflict, the order at ties must be reversed. Both methods are $O(n \log n)$.

## More greedy patterns

### Track the farthest reach

[55. Jump Game](https://leetcode.com/problems/jump-game/): each array entry is the maximum jump length from that position. Can you reach the last index? Keep the farthest index reachable so far. If you ever stand on an index beyond it, you are stuck.

```python
def can_jump(nums):
    farthest = 0
    for i, jump in enumerate(nums):
        if i > farthest:
            return False                  # index i cannot be reached
        farthest = max(farthest, i + jump)
    return True


assert can_jump([2, 3, 1, 1, 4]) is True
assert can_jump([3, 2, 1, 0, 4]) is False
```

Invariant: before handling index `i`, every index from 0 to `farthest` is reachable (you can always jump shorter than the maximum), and nothing beyond it is reachable using only indices before `i`. $O(n)$ time, $O(1)$ space, against $O(n^2)$ for the obvious DP.

### Reset when the past is a burden

[134. Gas Station](https://leetcode.com/problems/gas-station/): stations in a circle, `gas[i]` available at station `i` and `cost[i]` to drive to the next. Find a starting station from which you can complete the circuit.

```python
def can_complete_circuit(gas, cost):
    if sum(gas) < sum(cost):
        return -1                         # not enough fuel in total: impossible from anywhere
    tank, start = 0, 0
    for i in range(len(gas)):
        tank += gas[i] - cost[i]
        if tank < 0:                      # cannot get from start to i + 1
            start = i + 1                 # so no station from start to i works either
            tank = 0
    return start


assert can_complete_circuit([1, 2, 3, 4, 5], [3, 4, 5, 1, 2]) == 3
assert can_complete_circuit([2, 3, 4], [3, 4, 3]) == -1
```

**Why skipping to `i + 1` is safe.** Suppose starting at `start` you run dry between `i` and `i + 1`. Take any station `k` between `start` and `i`. You arrived at `k` from `start` with a tank that was at least zero. Starting fresh at `k` means starting with exactly zero, which is no better, so you would run dry at or before the same place. Hence none of those stations can be the answer. And if total gas covers total cost, the last candidate must work: the deficit of every failed stretch before it is covered by the surplus after it. The same "drop the prefix when it turns negative" idea is Kadane's algorithm in [Dynamic programming](./dynamic-programming).

### Sort by the right key

Often the entire algorithm is choosing what to sort by. Fractional knapsack: sort by value per unit weight (used as a bound in [Branch and bound and pruning](./branch-and-bound)). Minimizing total waiting time: shortest job first. Interval scheduling: earliest end. In each case the proof is an exchange argument on two adjacent items in the wrong order: swap them and show that the result does not get worse.

## Greedy or dynamic programming?

| | Greedy | Dynamic programming |
|---|---|---|
| Choices evaluated per step | One | All |
| Needs a proof that the choice is safe | Yes | No, only that the recurrence covers all cases |
| Typical cost | $O(n \log n)$ or $O(n)$ | States times transitions |
| Classic successes | Interval scheduling, MST, Dijkstra, Huffman codes, fractional knapsack | 0/1 knapsack, edit distance, coin change with arbitrary coins |

A useful comparison is knapsack. The **fractional** version is greedy (take the densest item first). The **0/1** version is not: with capacity 50 and items of weight 10, 20, 30 worth 60, 100, 120, density order takes the first two for 160, but the last two give 220. Being unable to cut an item breaks the exchange argument, because you can no longer swap "an equal weight" of one item for another.

If you cannot find a proof and cannot find a counterexample, write the DP or the brute force first. Being slow and right is a better starting point than being fast and unsure.

## Common traps

- **Trusting a greedy rule without a proof or a brute-force comparison.** This is the trap of the chapter.
- **Sorting by the wrong key.** Interval scheduling sorts by end. Merging sorts by start. Mixing them up produces answers that look reasonable on small examples.
- **`<` against `<=` at touching endpoints.** Decide whether `[1, 2]` and `[2, 3]` overlap, then keep every comparison consistent with that.
- **Forgetting `max` when merging.** `merged[-1][1] = end` is wrong for nested intervals.
- **Mutating the caller's intervals.** `merged.append(interval)` followed by `merged[-1][1] = ...` changes the input list's inner lists (see [References, copies and mutation](../python/references-and-copies)). Append a new list.
- **Tie order in sweep lines.** Whether end events come before start events at the same time is the open-or-closed decision in disguise.
- **Using greedy for 0/1 knapsack or arbitrary coin systems.**
- **Assuming the input is sorted.** Insert Interval promises it. Most problems do not.

## Explain it simply

A greedy algorithm makes each decision by taking whatever looks best at that moment and never going back. Sometimes that is exactly right. If you want to see as many films as possible at a festival, always going to whichever film **ends soonest** really does give the most films, because finishing early can never leave you with fewer options than finishing late.

Sometimes it is exactly wrong. If you drive toward a mountain peak by always taking the road that climbs most steeply, you can end up on top of a small hill with the real summit across the valley. The lesson of this chapter is that a greedy shortcut is only safe when you can argue that the best-looking step never costs you later. When you can, you get a very fast method. When you cannot, you need one of the methods that considers the alternatives.

## Practice questions

1. What is the greedy-choice property, and how does it differ from what dynamic programming requires?
2. Give a coin system and amount where "largest coin first" is not optimal.
3. Describe the exchange argument and the stays-ahead argument in one sentence each.
4. For interval scheduling, give counterexamples to "earliest start first" and "shortest first".
5. Prove that earliest-end-first selects the maximum number of non-overlapping intervals.
6. Why does merging intervals sort by start, and why is `max` needed when extending?
7. State the overlap test for two closed intervals.
8. Why is the minimum number of meeting rooms equal to the maximum number of simultaneous meetings?
9. In Gas Station, why can the start jump past every station between the old start and the failure point?
10. Why does density-greedy solve fractional knapsack but not 0/1 knapsack?

::: details Answers
1. Some optimal solution always contains the locally best choice, so committing to it is safe. DP only needs optimal substructure and evaluates every choice instead of knowing one is safe.
2. Coins 1, 3, 4 and amount 6: greedy gives 4 + 1 + 1, the optimum is 3 + 3.
3. Exchange: transform any optimal solution into the greedy one by swaps that never make it worse. Stays ahead: show by induction that after each step the greedy solution is at least as good as any other by some measure.
4. Earliest start: `(0, 10)`, `(1, 2)`, `(3, 4)` picks one instead of two. Shortest: `(0, 5)`, `(4, 6)`, `(5, 10)` picks the middle one and blocks both others.
5. By induction the $i$th greedy interval ends no later than the $i$th interval of any other solution, since that interval was available and greedy takes the earliest-ending available one. If the other solution had more intervals, its next one would start after greedy's last one ended, so greedy would have taken it too.
6. After sorting by start, once an interval fails to overlap the current group no later interval can overlap it, so groups can be closed in one pass. An interval may be nested inside the group, so its end can be smaller than the group's current end.
7. $[a, b]$ and $[c, d]$ overlap exactly when $a \le d$ and $c \le b$.
8. At the busiest moment each ongoing meeting needs its own room, so at least that many are required. The greedy opens a new room only when all current rooms are busy at that instant, so it never uses more than that.
9. Any station in between was reached with a non-negative tank. Starting there with an empty tank is no better, so it fails at or before the same point.
10. With fractions you can always exchange an equal weight of a less dense item for a denser one, improving the value. With whole items that exchange may not fit, and taking the densest item can waste capacity.
:::

## Suggested problems

Intervals:

- [56. Merge Intervals](https://leetcode.com/problems/merge-intervals/)
- [57. Insert Interval](https://leetcode.com/problems/insert-interval/)
- [435. Non-overlapping Intervals](https://leetcode.com/problems/non-overlapping-intervals/)
- [452. Minimum Number of Arrows to Burst Balloons](https://leetcode.com/problems/minimum-number-of-arrows-to-burst-balloons/)
- [252. Meeting Rooms](https://leetcode.com/problems/meeting-rooms/) (premium)
- [253. Meeting Rooms II](https://leetcode.com/problems/meeting-rooms-ii/) (premium)

Greedy:

- [55. Jump Game](https://leetcode.com/problems/jump-game/)
- [45. Jump Game II](https://leetcode.com/problems/jump-game-ii/)
- [134. Gas Station](https://leetcode.com/problems/gas-station/)
- [763. Partition Labels](https://leetcode.com/problems/partition-labels/)
- [621. Task Scheduler](https://leetcode.com/problems/task-scheduler/)
- [678. Valid Parenthesis String](https://leetcode.com/problems/valid-parenthesis-string/)

## Further reading

- [Jeff Erickson, *Algorithms*, chapter 4: Greedy Algorithms](https://jeffe.cs.illinois.edu/teaching/algorithms/book/04-greedy.pdf). Free textbook chapter built around exchange arguments, including scheduling and Huffman codes.
- [MIT OpenCourseWare 6.046J, Design and Analysis of Algorithms (Spring 2015)](https://ocw.mit.edu/courses/6-046j-design-and-analysis-of-algorithms-spring-2015/). The first lecture covers interval scheduling and why other greedy rules fail.
- [Tech Interview Handbook: Interval](https://www.techinterviewhandbook.org/algorithms/interval/) by Yangshun Tay (MIT license).
- [CP-Algorithms: Scheduling jobs on one machine](https://cp-algorithms.com/schedules/schedule_one_machine.html). Exchange arguments for ordering problems.
