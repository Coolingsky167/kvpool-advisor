"""Join verified target exports and build a standalone, read-only comparison."""
import csv
import json
from pathlib import Path

from crosscheck_mooncake import IDS, ROOT, write_csv

OUT = ROOT / "examples"
PCTS = (90, 95, 99)


def read(stem):
    with (OUT / f"mooncake-{stem}.csv").open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def index(stem):
    rr = list(read(stem))
    d = {(r["model"], int(r["target_pct"])): r for r in rr}
    assert len(d) == len(rr) == 60 and set(d) == {(k, p) for k in IDS for p in PCTS}
    return d


def main():
    names = {r["model"]: r for r in read("20") if r["budget_gib"] == "inf"}
    web, one, two = (index(f"{s}-targets") for s in ("site", "prefix", "tier"))
    curves, group, failures = {}, {}, {}
    for r in read("tier-targets-curves"):
        key = r["model_or_group"]
        if key not in curves:
            curves[key] = [0]
            failures[key] = set()
            group.update({k: key for k in key.split("|")})
        arr = curves[key]
        assert len(arr) == int(r["dram_gib"])
        if int(r["all_write_failures"]):
            failures[key].add(len(arr))
        arr.append(int(r["dram_hits"])//512)
    out = []
    for (model, pct), t in two.items():
        u, p = web[model, pct], one[model, pct]
        assert u["site_grid_gib"] == p["site_gib"] == u["js_mapped_grid_gib"] == u["js_exact_grid_gib"]
        assert u["js_gib"] == p["prefix_gib"] and u["js_hits"] == p["prefix_hits"]
        assert u["js_prev_hits"] == p["prev_hits"] and u["js_min_blocks"] == p["min_blocks"]
        geom = names[model]
        key = group[model]
        entries = curves[key]
        h = int(t["hbm_hits"])
        assert h == int(geom["hbm_hits"]) and len(entries)-1 == int(t["scan_end_gib"])
        assert len(failures[key]) == int(t["invalid_gib"])
        extra_max = int(t["max_external_hits"])
        assert entries[-1]*512 == extra_max
        for prefix, base, offset in (("", extra_max+h, h), ("external_", extra_max, 0),
                                      ("common_", int(u["ceiling_hits"]), h)):
            passed = [(v*512+offset)*100 >= pct*base and i not in failures[key]
                      for i, v in enumerate(entries)]
            assert passed[-1] and not passed[0]
            assert passed.index(True) == int(t[prefix+"dram_gib"])
            assert len(passed)-passed[::-1].index(False) == int(t[prefix+"stable_dram_gib"])
        def value(field):
            return int(t[field])
        site, single, both = int(u["site_grid_gib"]), int(u["js_gib"]), value("total_gib")
        ext = value("external_stable_dram_gib")
        shared = value("common_total_gib")
        out.append({
            "模型": geom["name"], "目标百分比": pct, "类型": {"state":"线性状态", "window":"滑窗",
                "none":"连续前缀"}[geom["extra_key"]],
            "网站预设首档GiB": site, "网站单层细扫GiB": single, "Python单层GiB": int(p["prefix_gib"]),
            "综合首次总GiB": both, "综合首次DRAM_GiB": value("dram_gib"),
            "综合此后均达标DRAM_GiB": value("stable_dram_gib"),
            "综合首次总量除以网站单层": both/single,
            "外池首次DRAM_GiB": value("external_dram_gib"), "外池此后均达标DRAM_GiB": ext,
            "外池此后均达标档的实际保留率百分比": 100*entries[ext]*512/extra_max,
            "同网站命中量首次总GiB": shared, "同网站命中量首次DRAM_GiB": value("common_dram_gib"),
            "同网站命中量此后均达标DRAM_GiB": value("common_stable_dram_gib"),
            "HBM_GiB": value("hbm_gib"), "网站单层所需块数": int(p["min_blocks"]),
            "主键MiB": value("full_B")/2**20, "快照MiB": value("snapshot_B")/2**20,
            "HBM命中token": h, "外池无限命中token": extra_max,
            "网站无限命中token":int(u["ceiling_hits"]), "计分输入token":int(u["measured_tokens"]),
            "型号ID": model})
    write_csv(OUT / "mooncake-capacity.csv", out)
    page_data = {"items": out, "curves": curves, "group": group,
                 "failures": {k: sorted(v) for k, v in failures.items()}}
    template = Path(__file__).with_name("mooncake_capacity.html").read_text(encoding="utf-8")
    payload = json.dumps(page_data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    (OUT / "mooncake-capacity.html").write_text(template.replace("/*DATA*/null", payload),
                                                encoding="utf-8")
    print(f"{len(out)} rows, {sum(len(v)-1 for v in curves.values())} unique capacity runs")


if __name__ == "__main__":
    main()
