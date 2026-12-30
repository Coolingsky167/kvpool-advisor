"""Opt-in comparison with the prefix LRU in KV Cache Lab.

This mode prices logical decoder blocks. An optional local prefix LRU is an
extension to the reference model, independent of the physical pool policy.
"""
from __future__ import annotations

from fractions import Fraction
from math import ceil, floor

from . import __version__
from .capacity_config import DEFAULT_CAPACITY, public
from .catalog import parse_profile
from .catalog_layout import decoder_bytes
from .layout import build_layout, import_layout
from .model import parse_model
from .reference_hbm import attribute
from .replay_advisor import GIB, _assess, _bounds
from .replay_cache import CacheMiss
from .single_cache import run_single
from .single_curve import build_curve, measure_curve
from .single_trace import load_single_trace, trace_info

DETAIL_LIMIT = 200
DISPLAY_LIMIT = 240


def _pricing(scenario, dep, opts, average, notes):
    """Use the same per-token projection as the website's upload calculator."""
    if "catalog" in scenario:
        profile, cat = parse_profile(scenario["catalog"])
        prices = decoder_bytes(profile, cat, average)
        unit = Fraction(prices["kv"] + prices["index"] + prices["window"], average)
        model = dict(cat, name=profile.label, formula=profile.formula,
                     source_url=profile.record["source_url"],
                     precision_labels={k: profile.options(k)[cat[k]] for k in ("kv", "index") if k in cat})
        if not profile.record["hit_rate_supported"]:
            notes.append("网站命中率工具未收录该型号，仅按相同单层规则估算，不能直接核对预设曲线。")
        if prices["window"]:
            notes.append(f"将一份滑窗按平均输入向下取整后的 {average:,} token 平摊。")
        source, default_block = "catalog", dep["block_alignment"]
        if dep["max_model_len"] > profile.record["max_position_embeddings"]:
            raise ValueError("max_model_len 超过当前目录所列上下文上限")
    elif "layout" in scenario:
        layout = import_layout(scenario["layout"], dep)
        model = {"name": layout["name"]}
        source, default_block = "layout", layout["block_size"]
        unit = Fraction(layout["full_key_bytes"], default_block)
        notes.append("按导入的主键字节折算单层成本，不含附加状态。")
    else:
        model = parse_model(scenario.get("model"))
        # A5's deployment preset includes draft layers and padded state pages.
        # Neither enters the reference calculator's main-decoder projection.
        main = build_layout(model, dict(dep, mtp_steps=0, mtp_full_layers=0))
        unit = Fraction(main["full_bytes_per_token"])
        source, default_block = "model", 512
    block = opts.get("single_block_size", default_block)
    if opts["trace_source"] == "mooncake_fast25":
        block = 512
    if not 1 <= block <= 8192 or unit <= 0:
        raise ValueError("单层回放要求 1 至 8192 的块长和正的每 token 字节数")
    return source, model, block, unit


def _small_grid(first, last, step, current, block_bytes, longest):
    """Distinct short capacities with special eviction semantics."""
    # A very small step can map millions of GiB indices to the same block count.
    for blocks in range(1, longest):
        lo = max(first, ceil(Fraction(ceil(blocks * block_bytes), GIB) / step))
        if (last is None or lo <= last) and floor(lo * step * GIB) // block_bytes == blocks:
            yield blocks, lo
        elif floor(current * GIB) // block_bytes == blocks:
            yield blocks, None


def _index(info, block, cost, warm, grid, local_slots=0):
    if "dataset_trace" in info:
        from .dataset_planner import recorded_requests

        requests = recorded_requests(info, block, include_tail=True)
    else:
        requests = load_single_trace(info, block)
    matches = None
    if local_slots:
        matches = []
        local = run_single(requests, block, cost, ceil(local_slots * cost), warm,
                           detail=True, detail_limit=DETAIL_LIMIT, matches=matches)
    curve = build_curve(requests, block, warm, detail_limit=DETAIL_LIMIT, local_matches=matches)
    if info.get("prefix_warmup_requests"):
        # All standalone prompts are equally long, so this small index also
        # handles capacities shorter than one probe without extra replays.
        curve["probes"] = build_curve(requests[:warm], block, 0, detail_limit=0)
    if local_slots:
        curve["local"] = local
    curve["short"] = {}
    # A variable-length prompt can exceed a tiny cache. Replay those exceptional
    # sizes exactly instead of applying the stack inclusion argument to them.
    if not curve["equal_length"]:
        sizes = [count for count, _ in _small_grid(*grid, cost, curve["max_length"])]
        if "dataset_trace" in info or "probes" in curve:
            # These capacities require a separate ordered replay and detail
            # preview per distinct block count, including for later retargets.
            work = sum(len(row.keys) + 1 for row in requests)
            limit = min(512, 40_000_000 // work)
            if len(sizes) > limit:
                raise ValueError(f"变长轨迹有 {len(sizes):,} 个容量档放不下最长请求，需逐档回放，"
                                 f"本次负载最多支持 {limit:,} 个此类档位。"
                                 "请增大步长、提高扫描下限或缩小范围。")
        for count in sizes:
            pool_matches = [] if local_slots else None
            point, rows = run_single(requests, block, cost, ceil(count * cost), warm, detail=True,
                                     detail_limit=DETAIL_LIMIT, matches=pool_matches)
            if local_slots:
                point["both"] = sum(0 < h < pool for h, pool in zip(matches, pool_matches))
            curve["short"][str(count)] = point, rows
    return curve


def _scan(curve, cost, cap, opts, first, last):
    step, current = cap["step_gib"], cap["current_gib"]
    probes = curve.get("probes")
    require_fill = curve["warmup_requests"] > 0 and probes is None

    def blocks(gib):
        return floor(gib * GIB) // cost

    def measure(count, detail=False):
        if count is not None and str(count) in curve["short"]:
            p, rows = curve["short"][str(count)]
            p, rows = dict(p), rows if detail else []
        else:
            p, rows = measure_curve(curve, cost, count, detail=detail)
        if probes is not None:
            # Only the site's skipped percentage requires a full cache.
            # AISBench sends extra requests outside the numbered test set.
            p["underfilled"] = False
            rows = [dict(row, request=row["request"] - probes["scored_requests"]) for row in rows]
            warm, _ = measure_curve(probes, cost, count)
            p["warmup"] = dict(requests=probes["scored_requests"], tokens=warm["tokens"],
                               writes=warm["writes"], evictions=warm["evictions"],
                               failures=warm["failures"], used_bytes=warm["used_bytes"],
                               blocked=warm["blocked"])
        if "local" in curve:
            return attribute(p, rows, curve["local"], cost)
        return p, rows

    ref, _ = measure(None)
    ref["gib"] = None
    ref["hit_distribution"] = curve["hit_distribution"]
    _assess(ref, ref, opts, True)
    bounded = last is not None
    if last is None:
        # A cache larger than the whole trace cannot recover additional tokens.
        last = max(first, ceil(Fraction(ceil(curve["unique_blocks"] * cost), GIB) / step))
    total = last - first + 1
    legal_max = min([last] + [floor(cap[k] / step) for k in ("limit_gib", "host_gib")
                              if cap[k] is not None])
    if require_fill:
        # Require at least one fill before measurement, as in the website JS.
        # floor(gib * 2**30) < ceil((warm_blocks+1)*block_bytes).
        end = ceil((curve["warm_blocks"] + 1) * cost)
        legal_max = min(legal_max, ceil(Fraction(end, GIB) / step)-1)

    def at(gib):
        p, _ = measure(blocks(gib))
        p["gib"] = public(gib)
        legal = (gib > 0 and gib % step == 0 and
                 all(cap[k] is None or gib <= cap[k] for k in ("host_gib", "limit_gib")))
        _assess(p, ref, opts, legal)
        return p

    goal = opts.get("target_pct") is not None or opts["external_target_pct"] is not None
    selected = None
    if goal and first <= legal_max:
        lo = first
        if not curve["equal_length"]:
            # Short capacities can evict an in-progress path. Exhaust them
            # before binary search on the provably nested full-path stacks.
            threshold = ceil(Fraction(ceil(curve["max_length"]*cost), GIB) / step)
            if first < threshold:
                for count, i in _small_grid(first, legal_max, step, current, cost, curve["max_length"]):
                    if i is not None and at(i * step)["meets"]:
                        selected = i
                        break
            lo = max(first, threshold)
        hi = legal_max
        if selected is None and lo <= hi and at(hi * step)["meets"]:
            while lo < hi:
                mid = (lo + hi)//2
                if at(mid * step)["meets"]:
                    hi = mid
                else:
                    lo = mid + 1
            selected = lo

    # Decimate display only. The true crossing, neighbors, powers of two,
    # current and warm-up boundary remain visible even on a very wide grid.
    stride = max(1, ceil(Fraction(total, DISPLAY_LIMIT)))
    indices = set(range(first, last+1, stride))
    indices.add(last)
    for i in (selected, legal_max, floor(current/step)):
        if i is not None:
            indices.update(j for j in (i-1, i, i+1) if first <= j <= last)
    for power in range(15):
        pos = Fraction(1 << power) / step
        if first <= pos <= last and pos.denominator == 1:
            indices.add(int(pos))
    points = []
    for i in sorted(indices):
        p = at(step*i)
        if points:
            p["delta_tokens"] = p["external_tokens"] - points[-1]["external_tokens"]
        points.append(p)
    now = at(current) if current else None
    trace_gib = step * selected if selected else current or None
    _, rows = measure(blocks(trace_gib) if trace_gib else None, detail=True)
    warnings = []
    if any(p["underfilled"] for p in points) or (now and now["underfilled"]):
        warnings.append("参考网站在首个预热未满的容量档展示无限容量命中率上限，随后停止扫描。"
                        "本工具继续实算计分段命中率，所有预热未满的档位均不参与推荐。"
                        "可减小容量步长或将预热设为 0% 进行冷起回放。")
    if not ref["external_tokens"] and ref["hbm_tokens"]:
        warnings.append("可复用前缀均由 HBM 命中，外池增量为零。")
    elif not ref["external_tokens"]:
        warnings.append("计分段没有可复用的前缀块。")
    if now and not now["legal"]:
        warnings.append("当前容量不符合步长或主机限制，仅供对照。")
    if not goal:
        reason = "填写外池命中率目标后，可在已有曲线上选档。"
    elif selected is not None:
        reason = ("满足目标和容量条件的最小外池容量。" if "local" in curve
                  else "满足目标和容量条件的最小单层外池容量。")
    elif opts.get("target_pct") is not None and not ref["external_tokens"]:
        reason = "外池参考收益为零，无法按相对目标选档。"
    elif ref["tokens"] == ref["hbm_tokens"]:
        reason = "计分输入全部由 HBM 命中，外池命中率无定义。"
    elif opts["external_target_pct"] is not None and (
            Fraction(str(opts["external_target_pct"])) * (ref["tokens"] - ref["hbm_tokens"])
            > 100 * ref["external_tokens"]):
        reason = "命中目标超过这条轨迹的无限容量上限。"
    elif require_fill and blocks(first*step) > curve["warm_blocks"]:
        reason = "起始档在预热期未填满，请缩小容量步长或下限。"
    else:
        reason = "扫描范围内没有满足目标和容量条件的有效档位。"
    if bounded or opts.get("min_gib"):
        reason = "只在指定区间内判断。" + reason
    return dict(settings=opts, reference=ref, points=points, current=now, warnings=warnings,
                reason=reason, selected_gib=public(step * selected) if selected else None,
                trace_gib=public(trace_gib) if trace_gib is not None else None,
                trace=rows, sampled=False, display_sampled=len(points)<total, candidate_count=total,
                hbm_slots=0, min_slots=0, workspace_slots=0)


def plan_single(scenario, dep, capacity, opts, *, replay_cache=None, cache_only=False, dataset=None):
    notes = ["前缀 LRU 按完整块占用容量，末块仅按实际输入 token 计命中。",
             "只比较主干 KV、索引与适用的滑窗，不计草稿层、检查点和设备对齐。"]
    if dataset is not None:
        info = dataset
        if info["dataset_trace"] != "mooncake_fast25" and "warmup_pct" not in scenario["replay"]:
            opts = dict(opts, warmup_pct=0)
        if info["context_warning"]:
            notes.append(info["context_warning"])
        if "catalog" not in scenario and "single_block_size" not in opts:
            opts = dict(opts, single_block_size=info["block_size"])
    else:
        info = trace_info(opts["trace_source"], scenario.get("workload"), dep,
                          warmup_pct=scenario["replay"].get("warmup_pct", 0))
        if info["workload"].get("prefix_test"):
            opts = dict(opts, warmup_pct=0)
        if info["max_input"] > dep["max_model_len"]:
            notes.append("这条公开轨迹包含超出配置上下文的请求，保留原序列作算法对照，不能用于部署准入判断。")
    probes = info.get("prefix_warmup_requests", 0)
    average = floor(info["average_input"])
    if probes:
        # The upload calculator amortizes sliding windows over the entire
        # file, including the short prompts before the scoring window.
        load = info["workload"]
        average = (load["input_len"] * load["data_num"] + probes * load["shared_tokens"]) // info["total_requests"]
    source, model, block, unit = _pricing(scenario, dep, opts, average, notes)
    opts = dict(opts, single_block_size=block, trace_source=info.get("dataset_trace", opts["trace_source"]))
    cost = unit * block
    local_slots = 0
    if opts["hbm_enabled"]:
        total = opts["hbm_blocks"]
        if total is None:
            total = Fraction(str(opts["hbm_gib"])) * GIB // cost
        if total < 2:
            raise ValueError("参考口径的本地预算至少要容纳一个可用块和一个预留空槽")
        local_slots = total - 1
        notes.append("HBM 是本工具对参考算法的扩展，官网仅提供单层对照。两层都按完整请求更新前缀 LRU，"
                     "先计本地复用，外池只计额外命中。外池写入和驱逐按全部请求统计。")
    warm = probes or floor(Fraction(str(opts["warmup_pct"])) * info["total_requests"] / 100)
    if probes:
        notes.append(f'AISBench 先发 {probes:,} 条独立预热请求，每条 {load["shared_tokens"]:,} token。'
                     f'预热更新缓存，正式 {load["data_num"]:,} 条全部计分，选档无需预热填满。')
    elif not warm:
        notes.append("从空缓存开始，全部请求计分。网站默认预热前 50% 请求。")
    capacity = {**capacity, **{k: DEFAULT_CAPACITY[k] for k in
                              ("waterline_pct", "overhead_pct", "occupied_gib", "temporary_gib")}}
    cap, _, first, last = _bounds(capacity, opts)
    grid = first, last, cap["step_gib"], cap["current_gib"]
    def build():
        return _index(info, block, cost, warm, grid, local_slots)
    if replay_cache is not None:
        key = (info, block, str(cost), warm, tuple(map(str, grid)), local_slots)
        curve = replay_cache.single_profile(key, build, cache_only=cache_only)
    elif cache_only:
        raise CacheMiss("当前配置暂无单层曲线，请先点击计算")
    else:
        curve = build()
    result = _scan(curve, cost, cap, opts, first, last)
    result["hbm_slots"] = local_slots
    result["single"] = dict(block_size=block, block_bytes=public(cost), bytes_per_token=public(unit),
                            prefix_warmup_requests=probes,
                            warmup_requests=warm, measured_requests=info["total_requests"]-warm,
                            total_requests=info["total_requests"], trace_source=opts["trace_source"],
                            average_input=info["average_input"])
    result["warnings"].extend(notes)
    capacity = {k: public(v) if isinstance(v, Fraction) else v for k, v in capacity.items()}
    return dict(version=__version__, source=source, scope="single_pool_replay", assumptions=notes,
                deployment=dep, capacity=capacity, model=model, workload=info["workload"],
                layout={"block_size": block, "full_key_bytes": public(cost)}, replay=result)
