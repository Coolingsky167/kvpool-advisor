"""Audit the catalog and replay engine against one pinned public Mooncake trace.

Run from the checkout with Python 3.11+. No production defaults are modified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kvpool_advisor.catalog import get_profile
from kvpool_advisor.catalog_layout import decoder_bytes
from kvpool_advisor.dram import Dram
from kvpool_advisor.planner import plan
from kvpool_advisor.replay import run_trace
from kvpool_advisor.replay_planner import _policy
from kvpool_advisor.trace import Request

IDS = """deepseek-r1 deepseek-v3 deepseek-v3.2
glm-5 glm-5.2 kimi-k2.5 llama-3.1-8b llama-3.1-70b
cohere-command-r-plus minimax-m2 minimax-m3
deepseek-v4-flash deepseek-v4-pro kimi-k3 qwen3.6-35b-a3b
qwen3.6-27b qwen3.5-397b-a17b gemma-4-e2b gemma-4-e4b mimo-v2.5""".split()
PRE_SHA = "f5cfb53c9ac3b1849888c2495475493580428c1182abd1b6c0eb77921c32745a"
INPUTS = {
    "pre-live.json": (
        f"https://kvcache.ai/data/kv-cache-lab-precomputed.{PRE_SHA}.json", PRE_SHA),
    "r1mc.jsonl": (
        "https://raw.githubusercontent.com/kvcache-ai/Mooncake/refs/heads/main/"
        "FAST25-release/arxiv-trace/mooncake_trace.jsonl",
        "b434f1816a707f4bac697235588184ebc374c9907cb981bb65fb0643471fe711"),
}
B, STEP, HBM, BUDGETS = 512, 4096, 44, (64, 128, 256)
JS_BASE = ("https://raw.githubusercontent.com/kvcache-ai/kvcache-blog/"
           "910ff5cfc6937b79d199124a41dab2a396c920d4/assets/js/")
SCRIPTS = {
    "kv-cache-calculator.js": (JS_BASE + "kv-cache-calculator.js",
        "339869b69ddefb1dad55c1761a5a2b0944fb2ac7c9d75205cc75302ef327bf4f"),
    "kv-cache-lab.js": (JS_BASE + "kv-cache-lab.js",
        "713f5282d8f9f16221157762d636386622500a09768a295dde33e835db77238d"),
}


def verify_inputs(folder, download, verify_js=False):
    folder.mkdir(exist_ok=True, parents=True)
    for name, (url, sha) in (INPUTS | (SCRIPTS if verify_js else {})).items():
        path = folder / name
        if not path.exists() and not download:
            raise FileNotFoundError(f"{path} missing. Pass --download to fetch pinned inputs.")
        if path.exists():
            raw = path.read_bytes()
        else:
            with urlopen(url, timeout=90) as response:
                raw = response.read()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f"Unexpected contents of {name}")
        if not path.exists():
            path.write_bytes(raw)


@lru_cache(maxsize=1)
def read_inputs(folder):
    data = json.loads((folder / "pre-live.json").read_bytes())
    ref = data["traces"]["mooncake_fast25"]
    summary = ref["summary"]
    samples = [json.loads(line) for line in (folder / "r1mc.jsonl").read_bytes().splitlines()]
    warm = len(samples) // 2
    total = sum(s["input_length"] for s in samples[warm:])
    assert (len(samples), warm, total) == (summary["requests"], summary["warmupRequests"],
                                          summary["totalMeasuredTokens"])
    assert all(a["timestamp"] <= b["timestamp"] for a, b in zip(samples, samples[1:]))
    parents, nodes, paths, requests = [0], {}, [], []
    for i, s in enumerate(samples):
        size = s["input_length"]
        node, path = 0, []
        for raw in s["hash_ids"]:
            key = (node, raw)
            if key not in nodes:
                nodes[key] = len(parents)
                parents.append(node)
            node = nodes[key]
            path.append(node)
        assert len(path) == (size + B - 1) // B
        paths.append((size, tuple(path)))
        requests.append(Request(i + 1, size, tuple(path[:size // B])))
    assert len(nodes) == summary["uniqueBlocks"]
    longest = max(s["input_length"] + s["output_length"] for s in samples)
    avg = sum(t for t, _ in paths) // len(samples)
    return (ref, data["metadata"]["policies"].index("lru"), warm, total, longest, avg,
            parents, paths, tuple(requests))


def model_config(model_id, avg, longest):
    profile = get_profile(model_id)
    x = profile.scenario()
    cat = x["catalog"]
    cat["kv"] = "bf16_fp16"
    if "index" in cat:
        cat["index"] = cat["kv"]
    x["deployment"].update(block_alignment=B, max_batched_tokens=STEP)
    cfg = plan(x)
    layout, dep = cfg["layout"], cfg["deployment"]
    assert dep["max_model_len"] >= longest and dep["hash_lookahead"] == dep["mtp_steps"] == 0
    pol = _policy(layout, dep, "fixed", 4096, {"local_states": "boundaries"})
    slots = (HBM << 30) // layout["slot_bytes"] - 1
    # Price ONE rolling window at the trace's truncated mean for the website only.
    parts = decoder_bytes(profile, cat, avg)
    bpt = (parts["kv"] + parts["index"] + parts["window"]) / avg
    key = model_id + "|precision=bf16_fp16|indexer=" + cat.get("index", "") + "|draft=0"
    return profile, cat, layout, pol, slots, bpt, key


def no_pressure(paths, checkpoints):
    """Independent count using first appearances and a set of published endpoints."""
    seen, saved, predicted = set(), set(), []
    for size, path in paths:
        full = size // B
        end = min(full, (size - 1) // B)
        while end and path[end - 1] not in (saved if checkpoints else seen):
            end -= 1
        predicted.append(end * B)
        seen.update(path[:full])
        if checkpoints:
            for j in range(end, full, STEP // B):
                saved.add(path[min(j + STEP // B, full) - 1])
    return predicted, len(seen), len(saved)


def check_model(arg):
    folder, model_id = arg
    ref, idx, warm, total, longest, avg, parents, paths, requests = read_inputs(folder)
    profile, cat, layout, pol, slots, bpt, key = model_config(model_id, avg, longest)
    website_bpt, mapping = ref["settings"][key]
    capacities = dict(zip(mapping[::2], mapping[1::2]))
    assert abs(website_bpt - bpt) < 1e-8, (model_id, website_bpt, bpt)
    assert max(pol.required_slots(r) for r in requests) <= slots
    assert not pol.tail_extra
    if "window" in layout["state_labels"]:
        assert decoder_bytes(profile, cat, B)["window"] == sum(layout["state_group_bytes"])
    results = []
    for budget in (*BUDGETS, None):
        dram = budget - HBM if budget else None
        metrics, rows = run_trace(requests, pol, slots, Dram(dram << 30 if dram else None, 90, 80),
                                  detail=True)
        assert metrics["failures"] == 0 and metrics["peak_slots"] <= slots
        assert all(0 < row["computed_tokens"] <= r.tokens and
                   row["computed_tokens"] + row["hbm_tokens"] + row["external_tokens"] == r.tokens
                   for r, row in zip(requests, rows, strict=True))
        if budget:
            blocks = capacities[budget]
            site = ref["capacityResults"][str(blocks)][idx]
            assert site is not None
        else:
            blocks, site = None, ref["summary"]["infiniteHitTokens"]
            expected, full_count, snapshot_count = no_pressure(paths, bool(pol.state_bytes))
            assert all(row["hbm_tokens"] + row["external_tokens"] == e
                       for row, e in zip(rows, expected, strict=True))
            assert metrics["used_bytes"] == full_count * pol.full_bytes + snapshot_count * sum(pol.state_bytes)
        scored = rows[warm:]
        h = sum(r["hbm_tokens"] for r in scored)
        p = sum(r["external_tokens"] for r in scored)
        results.append(dict(
            model=model_id, name=profile.label, family=profile.formula,
            extra_key="".join(layout["state_labels"]) or "none",
            budget_gib=budget or "inf", hbm_gib=HBM, dram_gib=dram or "inf",
            measured_tokens=total, site_hits=site, engine_hits=h+p, hbm_hits=h, dram_hits=p,
            site_pct=100*site/total, engine_pct=100*(h+p)/total, delta_pp=100*(h+p-site)/total,
            hbm_pct=100*h/total, dram_share_pct=100*p/total, dram_conditional_pct=100*p/(total-h),
            site_B_per_token=website_bpt, projected_B_per_token=bpt,
            site_blocks=blocks, exact_blocks=int((budget << 30) / (bpt*B)) if budget else None,
            engine_full_B=pol.full_bytes, engine_snapshot_B=sum(pol.state_bytes), hbm_slots=slots,
            dram_evictions=sum(r["evictions"] for r in scored),
            dram_writes=sum(r["writes"] for r in scored), dram_reads=sum(r["reads"] for r in scored),
            all_write_failures=metrics["failures"], final_dram_B=metrics["used_bytes"]))
    return results


def score_prefix(arg):
    """Audit-only single-tier LRU. Protect each prompt path, evict the oldest leaf."""
    folder, capacity = arg
    _, _, warm, _, _, _, parents, paths, _ = read_inputs(folder)
    assert capacity >= max(len(path) for _, path in paths)
    n = len(parents)
    present, children, age = bytearray(n), [0]*n, [0]*n
    clock = hits = count = 0
    leaves = []
    for i, (size, path) in enumerate(paths):
        if i == warm:
            assert count == capacity, "underfilled at measurement start"
        matched = 0
        for key in path:
            if not present[key]:
                break
            matched += 1
            clock += 1
            age[key] = clock
        if i >= warm:
            hits += min(size, matched*B)
        # Since a whole request fits, all needed victims are outside its path.
        # Delay inserting the new leaf into the heap until this path is complete.
        for key in path[matched:]:
            if count == capacity:
                while True:
                    stamp, old = heapq.heappop(leaves)
                    if present[old] and age[old] == stamp and children[old] == 0:
                        break
                present[old] = 0
                count -= 1
                parent = parents[old]
                children[parent] -= 1
                if parent and not children[parent]:
                    heapq.heappush(leaves, (age[parent], parent))
            clock += 1
            age[key] = clock
            present[key] = 1
            count += 1
            children[parents[key]] += 1
        if not children[path[-1]]:
            heapq.heappush(leaves, (age[path[-1]], path[-1]))
    return capacity, hits


def sensitivity(arg):
    """Counterfactuals, never use for provisioning."""
    from dataclasses import replace
    from kvpool_advisor.replay_policy import FullPolicy

    folder, model_id = arg
    _, _, warm, total, longest, avg, _, _, requests = read_inputs(folder)
    _, _, _, pol, slots, _, _ = model_config(model_id, avg, longest)
    full = FullPolicy(B, pol.full_bytes, STEP // B)
    presets = [("full_only", full, 90, 80)]
    if pol.state_bytes:
        # Same HBM slots and recovery constraints, price each external snapshot at 4 KiB.
        presets.append(("snapshot_4KiB_in_DRAM", replace(pol, state_bytes=(4096,)), 90, 80))
    else:
        presets.append(("watermarks_99.9_99.8", pol, 99.9, 99.8))
    out = []
    for desc, policy, high, low in presets:
        m, rows = run_trace(requests, policy, slots, Dram(212 << 30, high, low), detail=True)
        assert m["failures"] == 0
        h = sum(r["hbm_tokens"] for r in rows[warm:])
        p = sum(r["external_tokens"] for r in rows[warm:])
        out.append(dict(model=model_id, variant=desc, hbm_gib=HBM, dram_gib=212, hbm_hits=h,
                        dram_hits=p, engine_pct=100*(h+p)/total, measured_tokens=total))
    return out


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: round(v, 9) if isinstance(v, float) else v for k, v in r.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="Fetch missing pinned inputs")
    parser.add_argument("--verify-js", action="store_true",
                        help="Also run the pinned website JS with Node and compare every capacity")
    parser.add_argument("--out", type=Path, default=ROOT / "examples")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Checks require a Python interpreter without -O")
    folder = args.data_dir.resolve()
    verify_inputs(folder, args.download, args.verify_js)
    ref, _, warm, _, _, _, _, paths, _ = read_inputs(folder)
    seen = set()
    ceiling = 0
    for i, (size, path) in enumerate(paths):
        if i >= warm:
            ceiling += min(size, sum(k in seen for k in path)*B)
        seen.update(path)
    assert ceiling == ref["summary"]["infiniteHitTokens"]
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = []
        for group in pool.map(check_model, [(folder, k) for k in IDS]):
            rows.extend(group)
            print(group[0]["model"], " | ".join(
                f'{r["budget_gib"]} GiB {r["site_pct"]:.3f}/{r["engine_pct"]:.3f}%' for r in group))
        finite = [r for r in rows if r["site_blocks"]]
        capacities = {r[k] for r in finite for k in ("site_blocks", "exact_blocks")}
        scores = dict(pool.map(score_prefix, [(folder, c) for c in sorted(capacities)]))
        scores[None] = ceiling
        experiments = []
        names = ["deepseek-r1"] + [r["model"] for r in rows if r["extra_key"] != "none"
                                   and r["budget_gib"] == 256]
        for group in pool.map(sensitivity, [(folder, k) for k in names]):
            experiments.extend(group)
    if args.verify_js:
        # Only execute the two hash-verified upstream scripts, outside the application.
        program = """
const fs = require('node:fs'), vm = require('node:vm');
const ctx = vm.createContext({}, {codeGeneration: {strings:false, wasm:false}});
for (const file of ['kv-cache-calculator.js','kv-cache-lab.js']) {
    vm.runInContext(fs.readFileSync(file, 'utf8'), ctx, {timeout: 10000});
}
const lab = ctx.KVCacheLab;
const trace = lab.parseUploadedTrace(fs.readFileSync('r1mc.jsonl','utf8'), {blockSize:512});
const opts = {warmupFraction:0.5};
const plan = lab.buildExecutionPlan(trace,opts);
const records = JSON.parse(fs.readFileSync(0,'utf8')).map(cap =>
    [cap, lab.simulatePlanPolicy(plan,cap,'lru').hitTokens]);
records.push([null,lab.analyzeTrace(trace,opts).ceiling.hitTokens]);
console.log(JSON.stringify(records));
"""
        raw = subprocess.check_output(["node", "-e", program], cwd=folder,
                                      input=json.dumps(sorted(capacities)), text=True, timeout=180)
        assert dict(json.loads(raw)) == scores, "Python and JS prefix counts differ"
        print("Python matches website upload JS at all sampled capacities and ceiling.")
    for r in rows:
        projected = scores[r["site_blocks"]]
        r.update(prefix_at_site_blocks_hits=projected,
                 prefix_at_exact_blocks_hits=scores[r["exact_blocks"]],
                 prefix_pct=100 * projected/r["measured_tokens"],
                 prefix_minus_site_pp=100 * (projected-r["site_hits"])/r["measured_tokens"])
    write_csv(out / "mooncake-20.csv", rows)
    write_csv(out / "mooncake-20-controls.csv", experiments)
    print("Exact matches to site table, finite budgets only:")
    for key in ["prefix_at_site_blocks_hits", "prefix_at_exact_blocks_hits", "engine_hits"]:
        print(key, sum(r[key] == r["site_hits"] for r in finite), "/", len(finite))


if __name__ == "__main__":
    main()
