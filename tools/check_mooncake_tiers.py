"""Independent finite-budget check for the Mooncake FAST25 two-tier experiment.

Usage: python tools/check_mooncake_tiers.py r1mc.jsonl examples/mooncake-20.csv
Requires only the Python 3.10+ standard library. Runs independently of the planner.
Consumes the exported block and optional single snapshot byte sizes, so this
checks the simulation for those layouts, not their physical model geometry.
Assumes 512-token blocks, fixed 4096-token checkpoints after recovery, at most
one constant-size snapshot per boundary, and no extra tail staging. Only
complete blocks are published. Score the second half after warming both tiers.
"""

import argparse
import csv
import json
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from heapq import heappop, heappush
from pathlib import Path


BLOCK = 512
STRIDE = 4096 // BLOCK
GIB = 1 << 30


def read_trace(path):
    # IDs in this trace have a unique parent even without hashing them again.
    # Positive integers denote pages, their negatives denote snapshots.
    parents = {}
    trace = []
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            item = json.loads(line)
            length = item["input_length"]
            hashes = item["hash_ids"]
            count, tail = divmod(length, BLOCK)
            if length <= 0 or len(hashes) != count + bool(tail):
                raise ValueError(f"Invalid page count at request {number}")
            prefix = tuple(raw + 1 for raw in hashes[:count])
            previous = 0
            for key in prefix:
                if key <= 0 or parents.setdefault(key, previous) != previous:
                    raise ValueError(f"Ambiguous prefix identity at request {number}")
                previous = key
            trace.append((length, prefix, bool(tail)))
    if len(trace) < 2:
        raise ValueError("Need both warm-up and scored requests")
    return trace


class History:
    """Only keep idle copies. Reserve the entire active prefix by its width."""

    def __init__(self, slots, width):
        self.slots = slots
        self.width = width
        self.size = 0
        self.copies = defaultdict(set)
        self.age = {}
        self.fifo = deque()
        self.clock = 0

    def take(self, key):
        # Pick the oldest surviving copy, including recomputed pages.
        copy = min(self.copies[key])
        self.remove(key, copy)
        return copy

    def remove(self, key, copy):
        self.size -= self.width if key < 0 else 1
        self.copies[key].remove(copy)
        if not self.copies[key]:
            del self.copies[key]
        del self.age[copy]

    def release(self, key, copy=None):
        self.clock += 1
        if copy is None:
            copy = self.clock
        self.copies[key].add(copy)
        self.age[copy] = self.clock
        self.fifo.append((self.clock, key, copy))
        self.size += self.width if key < 0 else 1

    def fit(self, demand):
        if demand > self.slots:
            raise ValueError("Insufficient HBM for a single active request")
        while self.size + demand > self.slots:
            stamp, key, copy = self.fifo.popleft()
            if self.age.get(copy) == stamp:
                self.remove(key, copy)

    def process(self, keys, tail, local, recovered):
        # Keep local hits out of the idle queue until they become releasable.
        held = [self.take(k) for k in keys[:local]]
        old = self.take(-keys[local - 1]) if self.width and local else None
        n = len(keys)
        width = self.width
        if not width:
            self.fit(n + tail)
        else:
            # A remote checkpoint replaces the old one before computation.
            # New computed state overlaps the previous state until the step ends.
            if old is not None and recovered > local:
                self.fit(recovered + width)
                self.release(-keys[local - 1], old)
                old = None
            if recovered < n:
                first = min(n, recovered + STRIDE)
                if old is not None:
                    self.fit(first + 2 * width)
                    self.release(-keys[local - 1], old)
                    old = None
                # Every later intermediate checkpoint is temporary. A single
                # peak reservation suffices while no idle copies are released.
                self.fit(n + width * (2 if recovered or n > STRIDE else 1))
            # A trailing partial block needs a live working snapshot as well.
            self.fit(n + tail + width * (int(n > 0) + tail))
        for i in reversed(range(n)):
            self.release(keys[i], held[i] if i < local else None)
        if width and n:
            self.release(-keys[-1], old)


class External:
    """Byte-limited timestamp heap. A read refreshes age, a duplicate PUT does not."""

    def __init__(self, capacity, full, snapshot):
        self.capacity = capacity
        self.costs = (full, snapshot)
        self.clock = self.size = 0
        self.writes = self.reads = self.evictions = self.failures = 0
        self.age = {}
        self.heap = []

    def touch(self, key):
        self.clock += 1
        self.age[key] = self.clock
        heappush(self.heap, (self.clock, key))

    def put(self, key):
        if key in self.age:
            return
        projected = self.size + self.costs[key < 0]
        if projected > self.capacity:
            self.failures += 1
            return
        self.size = projected
        if self.size * 10 > self.capacity * 9:
            while self.size * 10 > self.capacity * 8:
                stamp, victim = heappop(self.heap)
                if self.age.get(victim) != stamp:
                    continue
                self.size -= self.costs[victim < 0]
                del self.age[victim]
                self.evictions += 1
        self.touch(key)
        self.writes += 1

    def process(self, keys, local, recovered):
        snapshot = self.costs[1] > 0
        for key in keys[local:recovered]:
            self.touch(key)
            self.reads += 1
        if snapshot and recovered > local:
            self.touch(-keys[recovered - 1])
            self.reads += 1
        for pos in range(recovered, len(keys)):
            key = keys[pos]
            self.put(key)
            if snapshot and (pos == len(keys) - 1 or (pos + 1 - recovered) % STRIDE == 0):
                self.put(-key)


def hit(keys, first, limit, available, snapshot):
    # Select the last restorable endpoint while scanning forward.
    end = first
    for pos in range(first, limit):
        key = keys[pos]
        if key not in available:
            break
        if not snapshot or -key in available:
            end = pos + 1
    return end


def initialize(path):
    global requests
    requests = read_trace(path)


def simulate(settings):
    full, snapshot, hbm, dram = settings
    slots = hbm * GIB // full - 1
    memory = History(slots, (snapshot + full - 1) // full)
    pool = External(dram * GIB, full, snapshot)
    half = len(requests) // 2
    tokens = hbm_hits = dram_hits = 0
    for i, (length, keys, tail) in enumerate(requests):
        if i == half:
            pool.writes = pool.evictions = pool.reads = 0
        limit = (length - 1) // BLOCK
        local = hit(keys, 0, limit, memory.copies, snapshot)
        recovered = hit(keys, local, limit, pool.age, snapshot)
        memory.process(keys, tail, local, recovered)
        pool.process(keys, local, recovered)
        if i >= half:
            tokens += length
            hbm_hits += local * BLOCK
            dram_hits += (recovered - local) * BLOCK
    return dict(hbm_slots=slots, measured_tokens=tokens, hbm_hits=hbm_hits,
                dram_hits=dram_hits, engine_hits=hbm_hits + dram_hits,
                dram_evictions=pool.evictions, dram_writes=pool.writes, dram_reads=pool.reads,
                all_write_failures=pool.failures, final_dram_B=pool.size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    by_settings = defaultdict(list)
    cases = set()
    with args.report.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["budget_gib"] == "inf":
                continue
            budget = int(row["budget_gib"])
            full, snapshot, hbm, dram = settings = tuple(
                int(row[k]) for k in ("engine_full_B", "engine_snapshot_B", "hbm_gib", "dram_gib")
            )
            case = (row["model"], budget)
            if (case in cases or budget != hbm + dram or min(full, hbm, dram) <= 0
                    or snapshot < 0 or full % 4096 or snapshot % 4096
                    or 10 * max(full, snapshot) > 8 * dram * GIB
                    or row["extra_key"] not in (("state", "window") if snapshot else ("none",))):
                raise ValueError(f"Duplicate case or unsupported layout: {case}")
            cases.add(case)
            by_settings[settings].append(row)
    if not cases:
        raise ValueError("No finite cases found")
    errors = 0
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(args.trace,)) as executor:
        for group, result in zip(by_settings.values(), executor.map(simulate, by_settings), strict=True):
            for row in group:
                for key, actual in result.items():
                    if int(row[key]) != actual:
                        print(row["model"], row["budget_gib"], key, "engine", row[key], "check", actual)
                        errors += 1
    if errors:
        raise SystemExit(f"Mismatch in {errors} fields")
    print(f"Checked {len(set(m for m, _ in cases))} models, {len(cases)} finite cases, "
          f"{len(by_settings)} distinct layout/budget combinations")


if __name__ == "__main__":
    main()
