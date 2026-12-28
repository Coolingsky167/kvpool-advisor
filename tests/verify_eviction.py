"""Independent, finite-DRAM checks for all catalog models.

Run python tests/verify_eviction.py. The planner supplies only the model layout
to the oracle. The oracle assigns prefix identities, enumerates transfers, and
models recency with a plain list. A serial step groups new allocations and
publishes them together. There are no in-flight read leases in this fixture.
"""

from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kvpool_advisor.catalog import DIRECTORY
from kvpool_advisor.planner import plan


GIB = 1 << 30
REQUESTS, GROUPS, TOKENS, BLOCK, STRIDE = 8, 2, 4096, 128, 1024
LAST = TOKENS // BLOCK
SHARED = TOKENS * 9 // (10 * BLOCK)
SAVES = tuple(range(STRIDE // BLOCK, LAST + 1, STRIDE // BLOCK))
TARGET = 95
HIGH, LOW = 90, 80


def check(actual, expected, label):
    if actual != expected:
        raise AssertionError(f"{label}: expected {expected!r}, got {actual!r}")


def keys(request, kinds):
    """Separate group-owned and request-owned keys, including all snapshots."""
    owner = request % GROUPS + 1
    full, states = {}, {}
    for end in range(1, LAST + 1):
        identity = owner if end <= SHARED else -request - 1
        full[end] = (identity, end, 0)
        if end in SAVES:
            states[end] = [(identity, end, k) for k in range(1, kinds)]
    return full, states


def pressure(used, limit):
    """Test the exact byte ratio before flooring the observed percentage."""
    if limit is not None and 100 * used > HIGH * limit:
        return 100 * used // limit
    return None


def reference(batch, sizes, limit):
    """List-based serial oracle with byte admission and key-count eviction."""
    lru = []
    used = 0
    total = dict(tokens=REQUESTS * TOKENS, hbm_tokens=0, external_tokens=0, reads=0,
                 writes=0, failures=0, evictions=0, write_bytes=0, read_bytes=0,
                 failed_bytes=0, evicted_bytes=0, peak_bytes=0, blocked=False,
                 eviction_rounds=0, eviction_target=0, eviction_shortfall=0)

    def refresh(key):
        if key in lru:
            lru.remove(key)
            lru.append(key)
            return True
        return False

    def evict(snapshot):
        nonlocal used
        if snapshot is None or snapshot <= LOW or not lru:
            return 0
        # Count published objects at execution, not at pressure detection.
        quota = min(len(lru), max(1, len(lru) * (snapshot - LOW) // HIGH))
        victims = lru[:quota]
        del lru[:quota]
        freed = sum(sizes[key[-1]] for key in victims)
        used -= freed
        total["eviction_rounds"] += 1
        total["eviction_target"] += quota
        total["evicted_bytes"] += freed
        return len(victims)

    rows = []
    for request, (full, states) in enumerate(batch):
        # Query each group in prefix order, including candidates beyond any
        # gap. The final block is excluded for logits. Only saved positions
        # can ever have a resident state object in this fixed-stride trace.
        for end in range(1, LAST):
            refresh(full[end])
        for group in range(len(sizes) - 1):
            for end in SAVES:
                if end < LAST:
                    refresh(states[end][group])
        # A gap limits recovery, and only the restored checkpoint is read.
        contiguous = next((i - 1 for i in range(1, SHARED + 1) if full[i] not in lru), SHARED)
        restored = contiguous
        if len(sizes) > 1:
            restored = max((i for i in SAVES if i <= contiguous and
                            all(k in lru for k in states[i])), default=0)
        reads = [full[i] for i in range(1, restored + 1)] + states.get(restored, [])
        for key in reads:
            check(refresh(key), True, ("read absent key", request, key))
        read_bytes = sum(sizes[key[-1]] for key in reads)
        total["read_bytes"] += read_bytes
        total["reads"] += len(reads)
        total["external_tokens"] += restored * BLOCK

        counters = Counter()
        saved = []
        width = STRIDE // BLOCK
        for start in range(restored, LAST, width):
            end = min(LAST, start + width)
            groups = [[full[i] for i in range(start + 1, end + 1)]]
            if len(sizes) > 1:
                groups.extend([key] for key in states[end])
                saved.append(end)
            pending = []
            snapshot = None
            for group in groups:
                # A duplicate-only group refreshes recency but never allocates.
                fresh = [key for key in group if not refresh(key)]
                if fresh and snapshot is None:
                    snapshot = pressure(used, limit)
                for key in fresh:
                    size = sizes[key[-1]]
                    if limit is not None and used + size > limit:
                        counters["failures"] += 1
                        total["failed_bytes"] += size
                        continue
                    pending.append(key)
                    used += size
                    counters["write_bytes"] += size
            total["peak_bytes"] = max(total["peak_bytes"], used)
            lru.extend(pending)
            counters["writes"] += len(pending)
            counters["evictions"] += evict(snapshot)
        # One idle pressure check per phase, attributed to the final request.
        if request + 1 == len(batch):
            counters["evictions"] += evict(pressure(used, limit))
        check(used, sum(sizes[key[-1]] for key in lru), ("resident bytes", request))
        for name in ("writes", "write_bytes", "evictions", "failures"):
            total[name] += counters[name]
        rows.append(dict(request=request + 1, group=request % GROUPS + 1, hbm_tokens=0,
                         external_tokens=restored * BLOCK, computed_tokens=TOKENS - restored * BLOCK,
                         reads=len(reads), read_bytes=read_bytes, writes=counters["writes"],
                         write_bytes=counters["write_bytes"], evictions=counters["evictions"],
                         restored_blocks=restored, save_points=saved, hbm_full_blocks=0,
                         failures=counters["failures"], used_bytes=used, pool_full_blocks=contiguous))
    total["used_bytes"] = used
    total["computed_tokens"] = total["tokens"] - total["external_tokens"]
    return total, rows


def compare(actual, expected, label):
    for field, value in expected.items():
        check(actual[field], value, (label, field))


def verify(profile):
    scenario = profile.scenario()
    scenario["deployment"].update(block_alignment=BLOCK, max_batched_tokens=STRIDE)
    scenario["workload"].update(input_len=TOKENS, output_len=1, data_num=REQUESTS,
                                concurrency=1, prefix_num=GROUPS, repeat_rate=0.9)
    layout = plan(scenario)["layout"]
    prefix = layout["full_key_bytes"]
    snapshots = layout["state_group_bytes"]
    sizes = [((x + 4095) // 4096) * 4096 for x in (prefix, *snapshots)]
    batch = [keys(i, len(sizes)) for i in range(REQUESTS)]
    # At its last update, each request fills every usable slot with its 32
    # prefix blocks and two snapshots. The other group's keys cannot survive.
    slots = LAST + 2 * sum((size + prefix - 1) // prefix for size in snapshots)
    unlimited, _ = reference(batch, sizes, None)
    baseline = (REQUESTS - GROUPS) * (SAVES[-2] if snapshots else SHARED) * BLOCK
    check(unlimited["external_tokens"], baseline, (profile.id, "infinite benefit"))

    # A step smaller than the largest key exercises allocation failure in the
    # first bin. Multiples of 64 KiB are exactly representable in decimal GiB.
    step = (max(sizes) * 7 // 8) // 65536 * 65536
    last = (100 * unlimited["peak_bytes"] + HIGH * step - 1) // (HIGH * step)
    scenario["capacity"].update(step_gib=step / GIB, current_gib=step / GIB)
    scenario["replay"] = dict(scheduler="serial", backend="memcache",
                              hbm_blocks=slots + 1, local_states="boundaries",
                              high_pct=HIGH, low_pct=LOW, target_pct=TARGET)
    report = plan(scenario)["replay"]
    check(report["min_slots"], slots, (profile.id, "HBM admission"))
    check(len(report["points"]), last, (profile.id, "scan size"))
    compare(report["reference"], unlimited, (profile.id, "unlimited"))
    chosen = None
    stats = Counter()
    for i, point in enumerate(report["points"], 1):
        capacity = step * i
        expected, rows = reference(batch, sizes, capacity)
        e = expected["external_tokens"]
        eligible = expected["failures"] == 0
        meets = eligible and 100 * e >= TARGET * baseline
        gib = capacity / GIB
        expected.update(gib=gib, external_rate=e / expected["tokens"],
                        feasible=eligible, meets=meets, peak_slots=slots)
        compare(point, expected, (profile.id, i))
        if i == 1:
            compare(report["current"], expected, (profile.id, "current"))
        if chosen is None and meets:
            chosen = gib
        # The scan returns details for only one bin. Request each other bin
        # separately, including points with incomplete writes or prefix gaps.
        trace = report
        if report["trace_gib"] != gib:
            single = dict(scenario, capacity=dict(scenario["capacity"], current_gib=gib),
                          replay=dict(scenario["replay"], min_gib=gib, max_gib=gib))
            trace = plan(single)["replay"]
        check(trace["trace_gib"], gib, (profile.id, "trace bin"))
        for actual, expected_row in zip(trace["trace"], rows, strict=True):
            compare(actual, expected_row, (profile.id, gib, expected_row["request"]))
        stats["rows"] += len(rows)
        stats.update(points=1, failed=int(not eligible), evicting=int(expected["evictions"] > 0),
                     passing=int(meets), short=int(eligible and not meets))
    for field in ("failed", "evicting", "passing"):
        check(stats[field] > 0, True, (profile.id, field))
    check(report["selected_gib"], chosen, (profile.id, "first passing"))
    check(report["trace_gib"], chosen, (profile.id, "trace bin"))
    return stats


if __name__ == "__main__":
    check(len(DIRECTORY), 87, "catalog size")
    check(len({p.formula for p in DIRECTORY.values()}), 13, "formula count")
    counts = Counter()
    for item in DIRECTORY.values():
        counts.update(verify(item))
    # Some layouts jump directly from a failed write to the hit target.
    check(counts["short"] > 0, True, "catalog includes writable bins below target")
    check(counts["rows"], counts["points"] * REQUESTS, "request detail coverage")
    print(f"通过 · {len(DIRECTORY)} 个型号 · 13 种布局 · {counts['points']:,} 个有限容量档 · "
          f"{counts['rows']:,} 条请求明细 · "
          f"含驱逐 {counts['evicting']:,} 档 · 含写失败 {counts['failed']:,} 档 · "
          f"可写未达标 {counts['short']:,} 档 · 达标 {counts['passing']:,} 档")
