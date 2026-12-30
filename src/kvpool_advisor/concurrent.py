"""Single-prefill-engine FCFS simulation, driven by scheduler steps.

All probes in a step precede its writes. A step's reservations consume bytes
immediately, but become readable only at the following step boundary. There
are no clock-time estimates, preemptions, or decode steps in this model.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

from .hbm import HBM
from .replay import _CAUSES, _divide
from .replay_policy import Boundary, FullPolicy, Match
from .pool_backend import ReplayPool
from .trace import Request


_COLD = Match(0, Boundary(0))
_COUNTERS = ("reads", "writes", "evictions", "failures", "read_bytes", "write_bytes")
_MEASURED = (*_COUNTERS, "evicted_bytes", "failed_bytes",
             "eviction_rounds", "eviction_target", "eviction_shortfall")
_MAX_STEPS_SHOWN = 10_000
_MAX_EVICTIONS_SHOWN = 512


def required_slots(policy, req, *, full_count=None):
    """An abbreviated first chunk can force two overlapping checkpoints."""
    return policy.required_slots(req, full_count=full_count, warm_start=True)


@dataclass(slots=True)
class _RequestState:
    req: Request
    number: int
    arrive: int
    probes: int = 0
    first_probe: int = 0
    candidate_start: int = -1
    candidates: tuple = ()
    cursor: int = 0
    end: int = 0
    slots: int = 0
    raw_full: int = 0
    row: dict = field(default_factory=dict)
    full_ids: list[int] = field(default_factory=list)
    state_ids: list[int] = field(default_factory=list)
    temp_ids: list[int] = field(default_factory=list)


class _Engine:
    def __init__(self, policy, slots, pool, budget, detail, hbm_enabled):
        self.policy = policy
        self.slots = slots
        self.pool = pool
        self.budget = budget
        self.detail = detail
        self.hbm = HBM(slots) if hbm_enabled else None
        self.reserved = self.peak_reserved = 0
        self.leases = []
        self.probe_work = 0
        self.owner = {}
        self.lost = {}
        self.repairs = set()
        self.timeline = {"steps": [], "warmup_rows": [], "truncated": False,
                         "eviction_events": [], "eviction_event_count": 0}
        self.batch_owner = None
        self.last_writer = None

    def _probe(self, state):
        policy, pool = self.policy, self.pool
        local = policy.match(state.req, self.hbm) if self.hbm is not None else _COLD
        start = local.boundary.end
        if start != state.candidate_start:
            state.candidates = policy.candidates(state.req, start)
            state.candidate_start = start
        # A long FCFS head can be probed once per chunk of its predecessor.
        # Bound that additional work, which the input key count alone misses.
        self.probe_work += len(state.candidates) + local.full
        if self.probe_work > 12_000_000:
            raise ValueError("单 P 重复探测规模过大，请增大调度预算或减少请求数、输入长度")
        pool.promote(state.candidates)
        remote = policy.match(state.req, pool, start, local_full=local.full)
        return local, remote

    def _load(self, state, local, remote):
        """Only the final, admitted lookup can hold a read lease or count as a hit."""
        policy, pool = self.policy, self.pool
        req = state.req
        h, end = local.boundary.end, remote.boundary.end
        reason = remote.reason
        before = pool.reads, pool.read_bytes
        if end > h:
            for key in req.keys[h:end] + remote.boundary.states:
                if not pool.pin(key):
                    end, reason = h, "load_failed"
                    break
                self.leases.append(key)
                if not pool.read(key):
                    end, reason = h, "load_failed"
                    break
        if end > h:
            reason = "both" if h else "external"
        elif h and reason != "load_failed":
            reason = "local"
        elif not reason:
            reason = ("private" if not req.keys or req.tokens <= policy.block_size
                      else pool.reason(req.keys[0]))
            if reason == "resident":
                reason = "unknown"
        state.raw_full = local.full
        state.cursor = end * policy.block_size
        state.candidates = ()
        if self.detail:
            phase, step = (None, None)
            gap = policy.partial_gap(req, pool, remote)
            if gap:
                state.row["partial_shards"] = gap
            if not end and req.keys and pool.reason(req.keys[0]) == "evicted":
                phase, step = self.lost.get(req.keys[0], (None, None))
            state.row.update(
                request=state.number, group=req.group, arrive_step=state.arrive,
                probe_step=state.first_probe, probes=state.probes, lost_phase=phase, lost_step=step,
                hbm_full_blocks=local.full, pool_full_blocks=remote.full - h, restored_blocks=end,
                hbm_tokens=h * policy.block_size, external_tokens=(end - h) * policy.block_size,
                matched_tokens=(remote.boundary.end - h) * policy.block_size,
                computed_tokens=req.tokens - state.cursor,
                cause=reason, reason=_CAUSES.get(reason, _CAUSES["unknown"]), save_points=[],
                reads=pool.reads - before[0], read_bytes=pool.read_bytes - before[1],
                writes=0, write_bytes=0, evictions=0, failures=0,
            )
        return reason, end

    def _state(self, state, boundary):
        hbm = self.hbm
        ids = [hbm.allocate(key if boundary.retain else None, width)
               for key, width in zip(boundary.states, self.policy.state_widths)]
        hbm.release_many(state.state_ids)
        state.state_ids = ids

    def _install(self, state, boundary):
        hbm = self.hbm
        state.temp_ids.extend(hbm.allocate() for _ in range(self.policy.workspace))
        start = len(state.full_ids)
        if boundary.end > start:
            state.full_ids.extend(hbm.allocate(key) for key in state.req.keys[start:boundary.end])
            if boundary.states:
                self._state(state, boundary)

    def _reserve_batch(self, state, keys, size):
        """Submit a logical group. The backend handles deduplication and pressure."""
        batch = self.pool.reserve_batch(keys, size)
        if batch is None or not self.detail:
            return
        triggered, fresh = batch
        if triggered:
            self.batch_owner = state
        self.last_writer = state
        for key in fresh:
            self.owner[key] = state.req.group
            logical = self.pool.logical_key(key)
            if logical in self.lost:
                self.repairs.add(logical)
        state.row["writes"] += len(fresh)
        state.row["write_bytes"] += self.pool.pending_bytes(fresh)

    def _execute(self, state):
        req, policy, hbm = state.req, self.policy, self.hbm
        first = min(state.cursor // policy.block_size, len(req.keys))
        last = min(state.end // policy.block_size, len(req.keys))
        failures = self.pool.failures
        keys = req.keys[first:last]
        if hbm is not None:
            state.full_ids.extend(hbm.allocate(key) for key in keys)
        self._reserve_batch(state, keys, policy.full_bytes)
        boundaries = tuple(policy.checkpoints(req, first, last, state.raw_full))
        for boundary in boundaries:
            if hbm is not None:
                self._state(state, boundary)
            if self.detail:
                state.row["save_points"].append(boundary.end)
        if boundaries:
            for group, size in enumerate(policy.state_bytes):
                self._reserve_batch(state, (b.states[group] for b in boundaries), size)
        if hbm is not None and state.end == req.tokens:
            tail = policy.live_blocks(req) - len(req.keys)
            state.temp_ids.extend(hbm.allocate() for _ in range(tail))
            if tail and policy.state_bytes:
                state.temp_ids.extend(hbm.allocate(width=w) for w in policy.tail_widths)
        if self.detail:
            state.row["failures"] += self.pool.failures - failures
            state.row["used_bytes"] = self.pool.used_bytes
        state.cursor = state.end

    def _advance(self, phase, step, groups, *, idle=False):
        victims = self.pool.advance(finish=idle)
        event = self.pool.last_eviction
        if self.detail and event is not None:
            self.timeline["eviction_event_count"] += 1
            events = self.timeline["eviction_events"]
            if len(events) < _MAX_EVICTIONS_SHOWN:
                events.append(dict(event, phase=phase, step=step, idle=idle))
        if self.detail and victims:
            # An idle check or a subsequent pass under sustained pressure
            # can have no triggering batch. Charge the latest writer.
            writer = self.last_writer if idle else self.batch_owner or self.last_writer
            if writer is not None:
                writer.row["evictions"] += len(victims)
            for key in victims:
                group = self.owner.pop(key, None)
                if group is not None:
                    groups.add(group)
                logical = self.pool.logical_key(key)
                if isinstance(logical, int):
                    # The first lost shard breaks the block. Later losses
                    # must not move that timestamp until a complete repair.
                    self.lost.setdefault(logical, (phase, step))
        return len(victims)

    def _settle(self, phase, step, *, finish=False):
        """Publish before the next lookup. Keep reads leased during scheduled work."""
        self.pool.publish()
        for key in self.repairs:
            if key in self.pool:
                self.lost.pop(key, None)
        self.repairs.clear()
        groups = set()
        count = self._advance(phase, step, groups)
        self.batch_owner = None
        for key in self.leases:
            self.pool.unpin(key)
        self.leases.clear()
        if finish:
            count += self._advance(phase, step, groups, idle=True)
        return count, groups

    def phase(self, requests, concurrency, phase):
        """A closed-loop client refills its window on the step after completion."""
        policy, pool = self.policy, self.pool
        self.last_writer = None
        waiting, running, rows = deque(), [], []
        causes, distribution = Counter(), Counter()
        step = arrived = probes = local_tokens = external_tokens = matched_tokens = 0
        peak_scheduled = 0
        total = sum(req.tokens for req in requests)
        before = {key: getattr(pool, key) for key in _MEASURED}
        prior_evictions = self.hbm.evictions if self.hbm is not None else 0
        while arrived < len(requests) or waiting or running:
            step += 1
            if self.detail:
                reads, writes, failures = pool.reads, pool.writes, pool.failures
            first_probe = last_probe = 0
            evicted, groups = self._settle(phase, step)
            while arrived < len(requests) and len(waiting) + len(running) < concurrency:
                waiting.append(_RequestState(requests[arrived], arrived + 1, step))
                arrived += 1
            remaining = self.budget
            scheduled, admitted, imports = [], [], []
            for state in running:
                state.end = policy.chunk_end(state.req, state.cursor, remaining, state.raw_full)
                if state.end > state.cursor:
                    scheduled.append(state)
                    remaining -= state.end - state.cursor
                if not remaining:
                    break
            while remaining and waiting:
                state = waiting[0]
                req = state.req
                probes += 1
                first_probe = first_probe or state.number
                last_probe = state.number
                state.probes += 1
                state.first_probe = state.first_probe or step
                local, remote = self._probe(state)
                start = remote.boundary.end * policy.block_size
                end = policy.chunk_end(req, start, remaining, local.full)
                if end == start:
                    break
                # Reserve a complete prompt working set rather than allowing
                # two partially admitted prompts to deadlock. This is a
                # conservative bound even when local copies can be shared.
                state.slots = required_slots(policy, req)
                if state.slots > self.slots:
                    raise ValueError(f"单条请求需 {state.slots} 个槽，超过可用 HBM 工作空间")
                if self.reserved + state.slots > self.slots:
                    break
                if self.hbm is not None:
                    state.full_ids = [self.hbm.pin(k) for k in req.keys[:local.boundary.end]]
                    state.state_ids = [self.hbm.pin(k) for k in local.boundary.states]
                waiting.popleft()
                running.append(state)
                self.reserved += state.slots
                self.peak_reserved = max(self.peak_reserved, self.reserved)
                state.end = end
                remaining -= end - start
                admitted.append((state, local, remote))

            # The scheduler finishes the entire step's lookup work before
            # the worker takes any read leases or performs any allocations.
            for state, local, remote in admitted:
                start = remote.boundary.end * policy.block_size
                reason, recovered = self._load(state, local, remote)
                if recovered != remote.boundary.end:
                    grant = state.end - start
                    state.end = policy.chunk_end(state.req, state.cursor, grant, local.full)
                    remaining += grant - (state.end - state.cursor)
                if self.hbm is not None:
                    source = remote if recovered > local.boundary.end else local
                    imports.append((state, source.boundary))
                if state.end > state.cursor:
                    scheduled.append(state)
                h = local.boundary.end * policy.block_size
                e = state.cursor - h
                local_tokens += h
                external_tokens += e
                matched_tokens += start - h
                causes[reason] += 1
                if pool.capacity_bytes is None:
                    distribution[h, e] += 1
                if self.detail:
                    state.row["admit_step"] = step
                    rows.append(state.row)
            if not scheduled:
                raise ValueError("单 P 无法推进，请检查调度预算与单条请求所需 HBM 工作空间")

            if self.detail:
                peak_scheduled = max(peak_scheduled, len(scheduled))
                if evicted and self.last_writer is None:
                    # Pressure left by warmup before the first measured
                    # write belongs to the first request of this step.
                    scheduled[0].row["evictions"] += evicted
            show_step = self.detail and len(self.timeline["steps"]) < _MAX_STEPS_SHOWN
            if show_step:
                grants = [[state.number, state.end - state.cursor] for state in scheduled]
            for state, boundary in imports:
                self._install(state, boundary)
            for state in scheduled:
                self._execute(state)
            new_keys = pool.pending_count
            active = len(running)
            survivors = []
            for state in running:
                if state.cursor < state.req.tokens:
                    survivors.append(state)
                    continue
                self.reserved -= state.slots
                if self.hbm is not None:
                    self.hbm.release_many(state.temp_ids)
                    self.hbm.release_many(reversed(state.full_ids))
                    self.hbm.release_many(state.state_ids)
                if self.detail:
                    state.row["finish_step"] = step
            running = survivors
            if not running and not waiting and arrived == len(requests):
                # A read-only phase can inherit pressure from warmup. Its
                # idle check belongs to this phase, never to a warmup row.
                if self.detail and self.last_writer is None:
                    self.last_writer = scheduled[-1]
                count, final_groups = self._settle(phase, step, finish=True)
                evicted += count
                groups.update(final_groups)
                if self.detail:
                    rows[-1]["used_bytes"] = pool.used_bytes
            if show_step:
                operations = [first_probe, last_probe, grants, pool.reads - reads,
                              new_keys, pool.writes - writes, pool.failures - failures]
                self.timeline["steps"].append([
                    phase, step, pool.used_bytes, evicted, sorted(groups),
                    self.budget - remaining, len(waiting), active, operations])
            elif self.detail:
                self.timeline["truncated"] = True

        if self.detail and phase == "R":
            # Count the entire measured phase, including steps beyond the chart limit.
            self.timeline["peak_scheduled"] = peak_scheduled
        metrics = dict(
            requests=len(requests), tokens=total, hbm_tokens=local_tokens,
            external_tokens=external_tokens, computed_tokens=total - local_tokens - external_tokens,
            matched_tokens=matched_tokens, steps=step, probes=probes, causes=dict(causes),
            hbm_rate=_divide(local_tokens, total), external_rate=_divide(external_tokens, total - local_tokens),
            external_share=_divide(external_tokens, total), reuse_rate=_divide(local_tokens + external_tokens, total),
            hbm_evictions=self.hbm.evictions - prior_evictions if self.hbm is not None else 0,
            peak_slots=self.hbm.peak_active if self.hbm is not None else self.peak_reserved,
            peak_reserved_slots=self.peak_reserved, peak_bytes=pool.peak_bytes, used_bytes=pool.used_bytes,
            blocked=pool.blocked, **{key: getattr(pool, key) - before[key] for key in _MEASURED},
        )
        if pool.capacity_bytes is None:
            metrics["hit_distribution"] = [
                dict(hbm_tokens=h, external_tokens=e, requests=count)
                for (h, e), count in sorted(distribution.items())]
        return metrics, rows


def run_concurrent(requests: tuple[Request, ...], policy: FullPolicy, slots: int, pool: ReplayPool,
                   *, budget: int, concurrency: int, warm_concurrency: int = 1, detail=False,
                   hbm_enabled=True, warmup: tuple[Request, ...] | None = None) -> tuple[dict, list[dict]]:
    """Run a warmup barrier and a scored phase against the same physical caches."""
    if any(type(x) is not int or x <= 0 for x in (slots, budget, concurrency, warm_concurrency)):
        raise ValueError("单 P 工作槽数、调度预算、并发与预热并发均须为正整数")
    if policy.state_bytes and budget < policy.block_size:
        raise ValueError("混合模型的调度预算至少需要容纳一个完整块")
    engine = _Engine(policy, slots, pool, budget, detail, hbm_enabled)
    if warmup is not None:
        warm, engine.timeline["warmup_rows"] = engine.phase(warmup, warm_concurrency, "W")
    metrics, rows = engine.phase(requests, concurrency, "R")
    if warmup is not None:
        metrics["warmup"] = warm
        metrics["blocked"] |= warm["blocked"]
    if rows:
        rows[0]["schedule"] = engine.timeline
    return metrics, rows
