"""Recheck the manually observed KV Cache Lab custom-upload PC90 points.

Run from the repository root with PYTHONPATH=src and
python -m tests.verify_customize_trace. No network or persistent uploads.
"""

import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from kvpool_advisor.catalog import get_profile
from kvpool_advisor.dataset_import import import_jsonl
from kvpool_advisor.planner import plan


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs/review/pc90-site.csv"
SITE = "https://kvcache.ai/tools/kv-cache-hit-rate-simulator/"
# Browser observations, in ascending powers of two GiB, rounded as displayed.
SITE_RATES = {
    ("qwen3-8b", 1): (5.4, 10.9, 22.1, 44.3, 88.8, 89.9, 89.9, 89.9),
    ("qwen3-8b", 32): (0,) * 10,
    ("qwen3.5-9b", 1): (24.9, 49.9, 89.9, 89.9, 89.9, 89.9),
    ("qwen3.5-9b", 32): (0, 0, 0, 0, 0, 0, 0, 89.9),
}
SITE_BLOCKS = {
    "qwen3-8b": (56, 113, 227, 455, 910, 1820, 3640, 7281, 14563, 29127),
    "qwen3.5-9b": tuple(256 << i for i in range(8)),
}
# kv-cache-lab.js marks the first warmup-underfilled point as the
# no-pressure ceiling and stops. Its value is not another finite LRU run.
CEILING_POINTS = {("qwen3.5-9b", 1, 32)}


def load(groups):
    source = ROOT / "examples/qwen38-pc90" / f"pc90-{groups}.jsonl"
    raw = source.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == 128
    assert all(row["input_length"] == 131072 and row["block_size"] == 128 for row in rows)
    paths = [row["hash_ids"] for row in rows]
    assert all(len(path) == 1024 and path[:921] == paths[i % groups][:921]
               for i, path in enumerate(paths))
    # Distinct block labels in these fixtures prove that only the designated
    # prefixes repeat. Do not assume this for arbitrary imported label streams.
    assert len({k for path in paths for k in path}) == groups * 921 + 128 * 103
    warm_blocks = len({k for path in paths[:64] for k in path})
    with source.open("rb") as stream:
        ref = import_jsonl(stream, len(raw), block_size=128)
    return ref, warm_blocks, source.name, sha256(raw).hexdigest()


def compare(model, groups, expected, recording):
    ref, warm_blocks, filename, digest = recording
    item = get_profile(model).scenario()
    del item["workload"]
    item["catalog"]["kv"] = "bf16_fp16"
    item["deployment"]["block_alignment"] = 128
    item["dataset_trace"] = ref
    item["replay"] = dict(accounting="reference", hbm_enabled=False, warmup_pct=50,
                          max_gib=1 << (len(expected)-1))
    replay = plan(item)["replay"]
    info = replay["single"]
    assert (info["total_requests"], info["warmup_requests"], info["measured_requests"]) == (128, 64, 64)
    assert info["trace_source"] == ref and info["block_size"] == 128
    ceiling = replay["reference"]["external_rate"] * 100
    assert f"{ceiling:.1f}" == "89.9"
    points = {p["gib"]: p for p in replay["points"]}
    for i, reading in enumerate(expected):
        gib, blocks = 1 << i, SITE_BLOCKS[model][i]
        point = points[gib]
        # Independent check for this particular round-robin trace. A path
        # that cannot fit loses its last newly inserted leaf. Other groups
        # occupy 1,024 newer blocks each before the next visit.
        available = blocks - int(blocks < 1024) - (groups - 1) * 1024
        hits = max(0, min(921, available)) * 128 * 64
        assert point["tokens"] == 64 * 131072 and point["hbm_tokens"] == 0
        assert point["external_tokens"] == hits, (model, groups, gib, hits, point)
        ceiling_only = (model, groups, gib) in CEILING_POINTS
        assert point["underfilled"] == (warm_blocks < blocks) == ceiling_only
        if ceiling_only:
            assert i == len(expected)-1 and reading == 89.9
        rate = point["external_rate"] * 100
        assert point["capacity_blocks"] == blocks, (model, groups, gib, blocks)
        assert f"{rate:.1f}" == f"{reading:.1f}", (model, groups, gib, rate, reading)
        yield dict(model=model, prefix_num=groups, kv_dtype="BF16", block_size=128, dram_gib=gib,
                   site_blocks=blocks, local_blocks=point["capacity_blocks"],
                   site_value_type="ceiling_no_pressure" if ceiling_only else "finite_lru",
                   site_hit_pct=f"{reading:.1f}",
                   local_hit_pct=f"{rate:.1f}", local_hit_pct_exact=f"{rate:.9f}",
                   site_ceiling_pct="89.9", local_ceiling_pct=f"{ceiling:.1f}",
                   local_hit_tokens=hits, scored_tokens=point["tokens"], warmup_requests=64,
                   measured_requests=64, warmup_blocks=warm_blocks, underfilled=point["underfilled"],
                   source_file=filename, sha256=digest, site=SITE)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable the checks")
    with TemporaryDirectory() as folder, patch("kvpool_advisor.dataset_trace.local_base",
                                               return_value=Path(folder)):
        recordings = {g: load(g) for g in (1, 32)}
        rows = [point for (model, g), values in SITE_RATES.items()
                for point in compare(model, g, values, recordings[g])]
    assert len(rows) == 32
    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)}/32 block counts and displayed hit rates matched "
          "(31 finite LRU points, 1 ceiling_no_pressure). All four ceilings were 89.9%.")
    for row in rows:
        if row["underfilled"]:
            print(f'Underfilled during warmup: {row["model"]}, {row["prefix_num"]} group, '
                  f'{row["dram_gib"]} GiB ({row["warmup_blocks"]}/{row["local_blocks"]} blocks).')
    print(OUTPUT)


if __name__ == "__main__":
    main()
