"""独立核对三个固定切分的示例。项目根目录运行 python tests/verify_pc90.py。

只使用 plan() 生成待测结果。参照侧直接列出各请求的写入顺序和可恢复
前缀，以时间戳队列独立复算批前检查、分配、发布和按键数驱逐。
三个示例均从冷池开始，零固定占用，逐条执行，90% / 80% 高低水位，
每档 1 GiB。这里只验证上述假设内的回放，不模拟实际并发、运行时
检查点策略或设备性能。

HBM 有效复用在这三个特例均为零。8B 四组轮转期间另三组的 224 块
请求已覆盖 283 个槽。A5 的本地只留下末端第 113 块状态，同组最多
共享到第 102 块。即使单组仍有本地 Full 前缀，也没有可恢复状态。
"""

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kvpool_advisor.planner import plan


# 以 64 KiB 为整数单位。8B Full 键 18 MiB，A5 Full 键 24.75 MiB，
# A5 每组状态键 20.9375 MiB。三个独立状态组按组号顺序提交。
UNIT = 65536
GIB = 2**30 // UNIT


@dataclass(frozen=True)
class Case:
    filename: str
    groups: int
    requests: int
    tokens: int
    block: int
    shared: int
    full_cost: int
    chunk_blocks: int
    checkpoints: tuple[int, ...]
    expected: tuple[int, int]  # 保留无限池恢复量的 95% 和 100% 时，首个无失败达标档


CASES = (
    Case("qwen3-8b", 4, 32, 28672, 128, 201, 288, 64, (), (20, 20)),
    Case("a5-pc90", 1, 128, 131072, 1152, 102, 396, 56, (56, 112, 113), (4, 4)),
    Case("a5-pc90", 32, 128, 131072, 1152, 102, 396, 56, (56, 112, 113), (113, 116)),
)


def check(actual, expected, label):
    if actual != expected:
        raise AssertionError(f"{label} 期望 {expected!r}，实际 {actual!r}")


def events(case):
    """共享键用正组号标识，后缀用负请求号标识。组号 0 表示 Full。"""
    batch = []
    for i in range(case.requests):
        full, states = [], {}
        for k in range(1, case.tokens // case.block + 1):
            owner = i % case.groups + 1 if k <= case.shared else -i - 1
            full.append((owner, k, 0))
            if k in case.checkpoints:
                states[k] = [(owner, k, group) for group in (1, 2, 3)]
        batch.append((full, states))
    return batch


def reference(case, batch, gib):
    """以时间戳区分队列里的新旧访问。容量判断全程使用 64 KiB 整数单位。"""
    queue, last = deque(), {}
    limit = None if gib is None else int(gib * GIB)
    clock = used = peak = evicted = failed = rounds = 0

    def cost(key):
        return case.full_cost if key[2] == 0 else 335

    def touch(key):
        nonlocal clock
        clock += 1
        last[key] = clock
        queue.append((clock, key))

    def pressure():
        if limit is not None and 10 * used > 9 * limit:
            return 100 * used // limit
        return None

    def collect(snapshot):
        nonlocal used, evicted, rounds
        if snapshot is None or not last:
            return 0
        # 执行时清点已发布键。串行读已完成，无被租约保护的键。
        quota = max(1, len(last) * (snapshot - 80) // 90)
        rounds += 1
        removed = 0
        while removed < quota:
            stamp, victim = queue.popleft()
            if last.get(victim) != stamp:
                continue
            del last[victim]
            used -= cost(victim)
            evicted += cost(victim)
            removed += 1
        return removed

    rows = []
    for i, (full, states) in enumerate(batch):
        group = i % case.groups + 1
        # 私有后缀全新。探测按 Full、状态组的顺序提热所有已驻留的
        # 共享候选，包括前缀断点之后的键。只对实际恢复的键计读。
        for key in full[:case.shared]:
            if key in last:
                touch(key)
        for state_group in zip(*states.values()):
            for key in state_group:
                if key in last:
                    touch(key)
        contiguous = 0
        while contiguous < case.shared and full[contiguous] in last:
            contiguous += 1
        restored = contiguous
        if states:
            # A5 共享范围内只有第 56 块有完整检查点的可能。
            ready = all(key in last for key in states[56])
            restored = 56 if contiguous >= 56 and ready else 0
        reads = full[:restored] + states.get(restored, [])
        for key in reads:
            touch(key)
        read_size = sum(cost(key) for key in reads)
        writes = removals = failures = write_size = 0
        for start in range(restored, len(full), case.chunk_blocks):
            end = min(len(full), start + case.chunk_blocks)
            groups = [full[start:end]]
            if states:
                groups.extend([key] for key in states[end])
            pending = []
            snapshot = None
            for keys in groups:
                fresh = []
                for key in keys:
                    if key in last:
                        touch(key)
                    else:
                        fresh.append(key)
                # 全部重复不会发起分配。一个切分内仅保留首次越线快照。
                if fresh and snapshot is None:
                    snapshot = pressure()
                for key in fresh:
                    size = cost(key)
                    if limit is not None and used + size > limit:
                        failures += 1
                        failed += size
                        continue
                    used += size
                    write_size += size
                    pending.append(key)
            peak = max(peak, used)
            writes += len(pending)
            for key in pending:
                touch(key)
            removals += collect(snapshot)
        if i + 1 == len(batch):
            removals += collect(pressure())
        rows.append(dict(
            request=i + 1, group=group, hbm_tokens=0,
            hbm_full_blocks=case.shared if case.groups == 1 and i else 0,
            pool_full_blocks=contiguous, restored_blocks=restored,
            external_tokens=restored * case.block, computed_tokens=case.tokens - restored * case.block,
            save_points=[k for k in case.checkpoints if k > restored],
            reads=len(reads), writes=writes, evictions=removals, failures=failures,
            read_bytes=read_size * UNIT, write_bytes=write_size * UNIT, used_bytes=used * UNIT,
        ))
    sums = {k: sum(row[k] for row in rows) for k in (
        "hbm_tokens", "external_tokens", "computed_tokens", "reads", "writes",
        "evictions", "failures", "read_bytes", "write_bytes",
    )}
    check(used, sum(cost(key) for key in last), (case.filename, case.groups, gib, "末态占用"))
    sums.update(tokens=case.tokens * case.requests, used_bytes=used * UNIT,
                peak_bytes=peak * UNIT, evicted_bytes=evicted * UNIT, failed_bytes=failed * UNIT,
                eviction_rounds=rounds, eviction_target=sums["evictions"], eviction_shortfall=0,
                blocked=False)
    return sums, rows


def compare(actual, expected, label):
    for field, value in expected.items():
        check(actual[field], value, f"{label} {field}")


def verify(case):
    label = f"{case.filename} / {case.groups} 组"
    inputs = json.loads((ROOT / "examples" / f"{case.filename}-replay.json").read_text(encoding="utf-8"))
    scenario, = [item for item in inputs if item["workload"]["prefix_num"] == case.groups]
    batch = events(case)
    base, _ = reference(case, batch, None)
    baseline = base["external_tokens"]
    reusable = 56 if case.checkpoints else case.shared
    check(baseline, (case.requests - case.groups) * reusable * case.block, f"{label} 无限池恢复量")
    # 最后一档必须使无限池的峰值不超过注册容量的 90%。
    count = (10 * base["peak_bytes"] + 9 * 2**30 - 1) // (9 * 2**30)
    points = {g: reference(case, batch, g)[0] for g in range(1, count + 1)}
    current = scenario["capacity"]["current_gib"]
    options = dict(scenario["replay"], scheduler="serial", backend="memcache")
    # 单独取最小档明细，核对写失败发生在哪条请求及后续能否恢复。
    tiny = plan(dict(scenario, capacity=dict(scenario["capacity"], current_gib=1),
                     replay=dict(options, min_gib=1, max_gib=1, target_pct=None)))["replay"]
    check(tiny["trace_gib"], 1, f"{label} 小池轨迹档位")
    check(points[1]["failures"] > 0, True, f"{label} 小池覆盖写失败")
    _, small_rows = reference(case, batch, 1)
    for row, expected in zip(tiny["trace"], small_rows, strict=True):
        compare(row, expected, f"{label} 1 GiB R{expected['request']}")
    failed_bins = sum(bool(p["failures"]) for p in points.values())
    print(f"{label} · {failed_bins} 档写失败 · 1 GiB 失败 {points[1]['failures']:,} 键 · "
          f"{len(small_rows)} 条逐项一致", flush=True)
    for goal, known in zip((95, 100), case.expected):
        replay = dict(options, target_pct=goal)
        actual = plan({**scenario, "replay": replay})["replay"]
        compare(actual["reference"], base, f"{label} 无限池")
        compare(actual["current"], reference(case, batch, current)[0], f"{label} 当前档")
        check([p["gib"] for p in actual["points"]], list(points), f"{label} 扫描档位")
        check(actual["ceiling"]["rate"], baseline / base["tokens"], f"{label} 理论最高命中率")
        passed = []
        for point in actual["points"]:
            g = point["gib"]
            name = f"{label} {g} GiB"
            compare(point, points[g], name)
            e = points[g]["external_tokens"]
            check(point["external_rate"], e / base["tokens"], f"{name} 外池命中率")
            feasible = points[g]["failures"] == 0
            check(point["feasible"], feasible, f"{name} 可用")
            meets = feasible and e * 100 >= goal * baseline
            check(point["meets"], meets, f"{name} {goal}% 达标")
            if meets:
                passed.append(g)
        selected = min(passed)
        check(selected, known, f"{label} {goal}% 参照首档")
        check(actual["selected_gib"], selected, f"{label} {goal}% 选档")
        check(actual["trace_gib"], selected, f"{label} {goal}% 轨迹档位")
        _, rows = reference(case, batch, selected)
        for row, expected in zip(actual["trace"], rows, strict=True):
            compare(row, expected, f"{label} {goal}% R{expected['request']}")
        below = points[selected - 1]["external_tokens"] / baseline
        print(f"{label} · {count} 档 · 目标 {goal}% · {selected - 1} GiB 保留 {below:.2%}"
              f" · 最小 {selected} GiB · {len(rows)} 条逐项一致")
    return count


if __name__ == "__main__":
    total = sum(verify(case) for case in CASES)
    check(total, 236, "三个示例的扫描档数")
    print(f"通过 · {total} 个不同档位 × 18 项汇总 · 95% 和 100% 两轮 · 另核对小池失败明细")
