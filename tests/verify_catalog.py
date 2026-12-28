"""Independent capacity and no-pressure replay checks for the reference catalog.

Run from the project root with python tests/verify_catalog.py. The only
application code used by the oracle is the public scenario/plan interface.
The pinned upstream totals include a single state and one saturated window
at 4096 and 8192 positions. Their difference isolates 32 complete 128-token
blocks. Enumerating keys then tests our conditional publication policy,
not whether hardware implements that policy.
"""

from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kvpool_advisor.catalog import DIRECTORY, get_profile
from kvpool_advisor.planner import plan


def check(actual, expected, context):
    if actual != expected:
        raise AssertionError(f"{context}: expected {expected!r}, got {actual!r}")


def read_fixture():
    data = json.loads((ROOT / "tests/fixtures/catalog_reference.json").read_text(encoding="utf-8"))
    series = defaultdict(dict)
    for row in data:
        key = tuple(row[k] for k in ("id", "kv", "index", "recurrent", "swa"))
        length = row["tokens"]
        check(length in series[key], False, (key, length, "duplicate fixture"))
        check(sum(row["groups"].values()), row["total_bytes"], (key, length, "reference total"))
        series[key][length] = row
    check({k[0] for k in series}, set(DIRECTORY), "model coverage")
    check(len(DIRECTORY), 87, "pinned model count")
    check(len(series), 303, "pinned option sets")
    for key, rows in series.items():
        check(set(rows), {128, 4096, 8192}, key)
    for model_id, profile in DIRECTORY.items():
        for i, dimension in enumerate(("kv", "index", "recurrent"), 1):
            options = {key[i] for key in series if key[0] == model_id}
            check(options, set(profile.record[dimension + "_options"]) or {None}, (model_id, dimension))
    return series


def derive(rows):
    """Derive storage from upstream byte totals only, without model formulas."""
    delta = rows[8192]["total_bytes"] - rows[4096]["total_bytes"]
    check(delta % 32, 0, "128-token block must have an integral byte count")
    main = delta // 32
    index = rows[128]["groups"].get("indexer", 0)
    components = {}
    for tokens, row in rows.items():
        groups = row["groups"]
        state = groups.get("linear_state", 0) + groups.get("sconv_state", 0)
        blocks = tokens // 128
        check(groups.get("indexer", 0), index * blocks, (row["id"], tokens, "index growth"))
        window = row["total_bytes"] - blocks * main - state
        check(0 <= window <= groups["kv"], True, (row["id"], tokens, "window"))
        components[tokens] = dict(kv=blocks * (main - index), index=blocks * index,
                                  state=state, window=window)
    check(components[4096]["window"], components[8192]["window"], "window saturation")
    return main, components


def cases(longest):
    # Each tuple is (prompt, requests, groups, shared tokens, checkpoint stride).
    # None means derive the shared tokens independently from PC90.
    for tokens in (128, 4096, 8192):
        if tokens <= longest:
            yield tokens, 1, 1, 0, max(tokens, 4096)
    yield 127, 3, 1, 127, 4096
    yield 4096, 6, 2, 0, 4096
    yield longest, 11, 4, None, 4096
    yield longest, 5, 2, 4095, 4096
    yield longest, 5, 2, 4096, 4096
    yield longest, 5, 2, longest, 4096
    if longest == 8192:
        yield 8191, 5, 2, 4097, 4096


def expected_objects(main, parts, case):
    length, requests, groups, shared, stride = case
    shared = length * 9 // 10 if shared is None else shared
    # Only complete blocks can be published. A checkpoint at the last
    # complete block is still needed when the prompt ends on a partial page.
    last = length - length % 128
    keys = {}
    for request in range(requests):
        for end in range(128, last + 1, 128):
            owner = ("shared", request % groups) if end <= shared else ("private", request)
            keys["full", owner, end] = main
            if end == last or end % stride == 0:
                for kind in ("window", "state"):
                    if parts[kind]:
                        keys[kind, owner, end] = parts[kind]
    return keys


def aligned_bytes(size):
    return ((size + 4095) // 4096) * 4096


def verify_replay(key, setting, main, parts):
    """Four PC90 requests, an ample HBM budget, a 1024-token checkpoint stride.

    The first prompt produces 32 prefix keys. Each of the next three
    prompts shares 28 keys and adds 4 private keys. When snapshots exist,
    only the private terminal snapshot is kept locally, so the deepest
    usable restore point is the third external checkpoint (24 blocks).
    """
    item = get_profile(key[0]).scenario()
    item["catalog"].update(setting)
    item["deployment"].update(block_alignment=128, max_batched_tokens=1024)
    item["workload"].update(input_len=4096, output_len=1, data_num=4, prefix_num=1, repeat_rate=0.9)
    item["capacity"].update(current_gib=256)
    item["alignment_bytes"] = 4096
    item["replay"] = dict(max_gib=1, hbm_gib=256, local_states="boundaries")
    result = plan(item)
    checkpoint = [aligned_bytes(parts[k]) for k in ("window", "state") if parts[k]]
    size = aligned_bytes(main)
    local = 0 if checkpoint else 28 * 128
    external = 24 * 128 if checkpoint else 0
    expected = dict(
        writes=44 + 7 * len(checkpoint),
        write_bytes=44 * size + 7 * sum(checkpoint),
        reads=3 * (24 + len(checkpoint)) if checkpoint else 0,
        read_bytes=3 * (24 * size + sum(checkpoint)) if checkpoint else 0,
        hbm_tokens=3 * local,
        external_tokens=3 * external,
        computed_tokens=4 * 4096 - 3 * (local + external),
        hbm_evictions=0, evictions=0, failures=0,
    )
    check(result["allocation"]["allocated_bytes"], expected["write_bytes"], (key, "static allocation"))
    replay = result["replay"]
    for role in ("reference", "current"):
        for field, value in expected.items():
            check(replay[role][field], value, (key, role, field))
    check(replay["trace_gib"], 256, (key, "selected trace"))
    sources = [(r["hbm_tokens"], r["external_tokens"]) for r in replay["trace"]]
    check(sources, [(0, 0)] + [(local, external)] * 3, (key, "request sources"))


def verify(key, series):
    model_id, kv, index, recurrent, swa = key
    profile = get_profile(model_id)
    setting = {k: v for k, v in dict(kv=kv, index=index, recurrent=recurrent).items() if v is not None}
    # V4.1 has two sets of goldens. Omitting a window from the external
    # pool does not remove the live window from the decoder footprint.
    with_window = (*key[:4], True)
    if not swa and with_window in series:
        setting["window_policy"] = "omit"
    rows = series[key]
    main, parts = derive(rows)
    _, decoder = derive(series.get(with_window, rows))
    longest = 8192 if profile.record["max_position_embeddings"] >= 8193 else 4096
    count = 0
    for case in cases(longest):
        length, requests, groups, shared, stride = case
        item = profile.scenario()
        item["catalog"].update(setting)
        item["deployment"].update(block_alignment=128, max_batched_tokens=stride)
        item["workload"].update(input_len=length, output_len=1, data_num=requests,
                                prefix_num=groups, repeat_rate=0.9)
        if shared is not None:
            item["workload"]["shared_tokens"] = shared
        item["alignment_bytes"] = 4096
        item["capacity"].update(services=1, waterline_pct=90, overhead_pct=10, step_gib=1,
                                occupied_gib=0, temporary_gib=0)
        report = plan(item)
        actual = report["allocation"]
        tag = (key, case)
        check(report["layout"]["full_key_bytes"], main, (tag, "prefix key"))
        if length in decoder:
            check(report["model"]["decoder_bytes"], decoder[length], (tag, "decoder"))
        # Short inputs in the partial-tail case have no published keys.
        snapshots = parts[128 if length <= 128 else 4096]
        keys = expected_objects(main, snapshots, case)
        payload = sum(keys.values())
        aligned = sum(aligned_bytes(size) for size in keys.values())
        buckets = defaultdict(list)
        for (kind, _, _), size in keys.items():
            buckets[kind].append(size)
        actual_buckets = sorted((o["kind"], o["count"], o["payload_bytes"])
                                for o in actual["objects"] if o["count"])
        check(actual_buckets, sorted((k, len(v), sum(v)) for k, v in buckets.items()), (tag, "keys"))
        check(actual["key_count"], len(keys), (tag, "key count"))
        check(actual["payload_bytes"], payload, (tag, "logical bytes"))
        check(actual["allocated_bytes"], aligned, (tag, "aligned bytes"))
        if requests == 1:
            check(payload, rows[length]["total_bytes"], (tag, "one-prompt payload"))
        # 10% additional reserve, 90% planning waterline, 1 GiB increments.
        required_gib = (11 * aligned + 9 * 2**30 - 1) // (9 * 2**30)
        check(report["placements"]["selected"]["total_gib"], required_gib, (tag, "DRAM GiB"))
        count += 1
    replayable = setting.get("window_policy") != "omit"
    if replayable:
        verify_replay(key, setting, main, parts[4096])
    return count, int(replayable)


if __name__ == "__main__":
    fixture = read_fixture()
    results = [verify(key, fixture) for key in fixture]
    total, replays = map(sum, zip(*results))
    print(f"通过 · {len(DIRECTORY)} 个型号 · {len(fixture)} 组精度和窗口配置 · "
          f"{total:,} 个静态场景 · {replays:,} 个无压力回放场景")
