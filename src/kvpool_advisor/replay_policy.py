"""06: mapping from prefix identities to usable recovery points and publications."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

from .trace import Request

StateKey = tuple[int, int]  # (Full prefix identity, independent state group)


class Boundary(NamedTuple):
    end: int
    states: tuple[StateKey, ...] = ()
    retain: bool = False


class Match(NamedTuple):
    full: int
    boundary: Boundary
    reason: str = ""


@dataclass(frozen=True)
class FullPolicy:
    block_size: int
    full_bytes: int
    chunk_blocks: int
    state_bytes: tuple[int, ...] = ()
    workspace: int = 0
    tail_extra: int = field(default=0, kw_only=True)

    def __post_init__(self):
        if min(self.block_size, self.full_bytes, self.chunk_blocks, *self.state_bytes) <= 0:
            raise ValueError("块长、每键字节与每步块数均须为正数")
        if self.workspace < 0 or type(self.tail_extra) is not int or self.tail_extra < 0:
            raise ValueError("工作槽数不能为负数")

    def live_blocks(self, request: Request) -> int:
        return (request.tokens + self.block_size - 1) // self.block_size + self.tail_extra

    def required_slots(self, request: Request, *, full_count=None, may_branch=True,
                       warm_start=False) -> int:
        return self.live_blocks(request) + self.workspace

    def match(self, request: Request, cache, start: int = 0, *, local_full=0) -> Match:
        """Require an unbroken prefix after the already usable local blocks.

        Leave at least one token for logits. Here recovery uses complete
        blocks only, even on prompts ending exactly on a block boundary.
        """
        limit = min(len(request.keys), (request.tokens - 1) // self.block_size)
        end = start
        while end < limit and request.keys[end] in cache:
            end += 1
        return Match(end, Boundary(end))

    def partial_gap(self, request, pool, match):
        """Identify one incompletely resident group at the recovery boundary."""
        if not hasattr(pool, "coverage"):
            return None
        limit = min(len(request.keys), (request.tokens - 1) // self.block_size)
        if match.full < limit:
            ready, total = pool.coverage(request.keys[match.full])
            if 0 < ready < total:
                return dict(block=match.full + 1, group=0, ready=ready, total=total)
        if self.state_bytes:
            for end in range(match.full, match.boundary.end, -1):
                for group in range(len(self.state_bytes)):
                    ready, total = pool.coverage((request.keys[end - 1], group))
                    if 0 < ready < total:
                        return dict(block=end, group=group + 1, ready=ready, total=total)
        return None

    def steps(self, request: Request, start: int, raw_full: int):
        end = len(request.keys)
        while start < end:
            start = min(end, start + self.chunk_blocks)
            yield Boundary(start)

    def chunk_end(self, request: Request, cursor: int, budget: int, raw_full: int) -> int:
        """Token endpoint with the *remaining* budget of one scheduler step."""
        return min(request.tokens, cursor + budget)

    def checkpoints(self, request: Request, first: int, end: int, raw_full: int):
        """State publications for a computed interval of full blocks [first, end)."""
        return ()

    def candidates(self, request: Request, start: int) -> tuple:
        """Batch lookup can touch existing keys beyond the first gap."""
        limit = min(len(request.keys), (request.tokens - 1) // self.block_size)
        return request.keys[start:limit]


@dataclass(frozen=True)
class CheckpointPolicy(FullPolicy):
    """One continuous Full group coordinated with independent state groups."""

    mode: str = "fixed"
    keep_intermediate: bool = False
    state_widths: tuple[int, ...] = ()
    tail_widths: tuple[int, ...] = ()

    def __post_init__(self):
        super().__post_init__()
        if not self.state_widths:
            object.__setattr__(self, "state_widths", (1,) * len(self.state_bytes))
        if not self.tail_widths:
            object.__setattr__(self, "tail_widths", self.state_widths)
        for widths in (self.state_widths, self.tail_widths):
            if len(widths) != len(self.state_bytes) or any(type(n) is not int or n <= 0 for n in widths):
                raise ValueError("每个状态组都需要有效的 HBM 槽数")

    def required_slots(self, request: Request, *, full_count=None, may_branch=True,
                       warm_start=False) -> int:
        """Bound simultaneous state copies, including a restored warm prefix.

        The last publication can overlap its predecessor, but the very first
        one has no predecessor. At an unpublished tail, the final checkpoint
        stays live alongside a working window sized for the entire prompt.
        """
        live = self.live_blocks(request)
        full = len(request.keys) if full_count is None else full_count
        if type(full) is not int or not 0 <= full <= live:
            raise ValueError("可发布的完整块数与输入长度不一致")
        width = sum(self.state_widths)
        previous = full > 1 and (warm_start or full > self.chunk_blocks or self.mode == "dense"
                                  or self.mode == "junction" and may_branch)
        published = full + (width if full else 0)
        peak = published + (width if previous else 0)
        if live > full:
            peak = max(peak, published + (live - full) + sum(self.tail_widths))
        return peak + self.workspace

    def _boundary(self, req, end, branch=0):
        identity = req.keys[end - 1]
        keys = tuple((identity, g) for g in range(len(self.state_bytes)))
        keep = self.keep_intermediate or end in (branch, len(req.keys))
        return Boundary(end, keys, keep)

    def match(self, request, cache, start=0, *, local_full=0):
        raw = super().match(request, cache, start).full
        # Imported state is eligible for the same local retention as a newly
        # computed checkpoint, but an external probe cannot create a branch.
        branch = local_full if self.mode == "junction" and start < local_full < len(request.keys) else 0
        missing = "missing_state" if raw > start else ""
        for end in range(raw, start, -1):
            boundary = self._boundary(request, end, branch)
            for key in boundary.states:
                if key not in cache:
                    if missing == "missing_state" and hasattr(cache, "reason"):
                        reason = cache.reason(key)
                        if reason in ("evicted", "pending", "failed"):
                            missing = reason
                    break
            else:
                return Match(raw, boundary)
        return Match(raw, Boundary(start), missing)

    def steps(self, request, start, raw_full):
        # Only a local Full match can identify a branch. A longer probe
        # in the store cannot by itself introduce a local junction.
        end = len(request.keys)
        branch = raw_full if self.mode == "junction" and start < raw_full < end else 0
        step = 1 if self.mode == "dense" else self.chunk_blocks
        while start < end:
            stop = min(end, start + step)
            if start < branch < stop:
                stop = branch
            yield self._boundary(request, stop, branch)
            start = stop

    def chunk_end(self, request, cursor, budget, raw_full):
        # End an aligned hybrid chunk at the final public block even when
        # the prompt tail could fit. A tail itself can use residual budget.
        end = min(request.tokens, cursor + budget)
        last = len(request.keys) * self.block_size
        if cursor < last:
            end = min(last, end - end % self.block_size)
            branch = raw_full * self.block_size
            if self.mode == "junction" and cursor < branch < end:
                end = branch
        return end

    def checkpoints(self, request, first, end, raw_full):
        if first < end:
            branch = raw_full if self.mode == "junction" else 0
            start = first + 1 if self.mode == "dense" else end
            for stop in range(start, end + 1):
                yield self._boundary(request, stop, branch)

    def candidates(self, request, start):
        full = super().candidates(request, start)
        return full + tuple((key, group) for group in range(len(self.state_bytes)) for key in full)
