"use strict";
// 本页只展示已冻结的逐档计数。滑杆移动时不运行模拟器。
const el = id => document.getElementById(id);
const tokens = 128 * 131072;
const tpList = [1, 2, 4];
const pct = n => (100 * n / tokens).toFixed(2) + "%";
const size = n => n == null ? "未达标" : n + " GiB";
let groups = 32, warm = 1, auto = true;
let capacities = [], index = 0;
const values = (pp, tp) => (auto ? BF16 : PC90)[[groups, warm, pp, tp].join("-")];
const ok = (s, i) => !s.failed.includes(i) && 100 * s.hits[i] >= 88 * tokens;
const cell = (label, value, cls="") => '<td data-label="' + label + '" class="' + cls + '">' + value + '</td>';
function choose(capacity) {
  capacities = Array.from({length: groups === 32 ? (auto ? 224 : 252) : 12}, (_, i) => i + 1);
  if (groups === 1) capacities.push(auto ? 200 : 128);
  index = capacities.indexOf(capacity);
  if (index < 0) index = groups === 32 ? 199 : 5;
  el("geometry").textContent = "主 KV 与压缩索引按 BF16，调度预算 8,192 token。" +
    (auto ? "GDN 递归状态为 BF16，块长按 TP 自动推算。" : "GDN 递归状态为 FP32，块长固定为 1,792。");
  el("scope").textContent = (auto ? "标色行为 TP4 × PP1。" : "旧版为 V1.6.1。") +
    "首档按 1 GiB 逐档扫描，建议量已独立回放。";
  const link = el("scenarioLink");
  link.hidden = !auto || !warm || location.protocol === "file:";
  link.href = "/replay/q38-" + groups + "-bf16";
  link.textContent = "复算 TP4 × PP1 · 200 GiB ↗";
  el("context").textContent = auto ? "推算块长 · token" : "旧版命中率";
  el("threshold").textContent = auto ? "首个达标档" : "旧首档 → 新首档";
  document.querySelectorAll("[data-profile]").forEach(b => b.setAttribute("aria-pressed", (b.dataset.profile === "auto") === auto));
  const slider = el("cap");
  slider.max = capacities.length - 1;
  slider.value = index;
  document.querySelectorAll("[data-g]").forEach(b => b.setAttribute("aria-pressed", Number(b.dataset.g) === groups));
  document.querySelectorAll("[data-w]").forEach(b => b.setAttribute("aria-pressed", Number(b.dataset.w) === warm));
  const presets = groups === 32 ? (auto ? [128,160,164,165,166,168,196,200] : [128,196,200,208,213,216,224])
                               : (auto ? [3,4,5,6,8,10,200] : [5,6,7,8,10,128]);
  el("quick").replaceChildren(...presets.map(n => {
    const b = document.createElement("button");
    b.textContent = n;
    b.setAttribute("aria-label", size(n));
    b.onclick = () => { slider.value = capacities.indexOf(n); update(); };
    return b;
  }));
  update();
}
function update() {
  index = Number(el("cap").value);
  const cap = capacities[index];
  el("amount").textContent = size(cap);
  el("cap").setAttribute("aria-valuetext", size(cap));
  el("quick").querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", Number(b.textContent) === cap));
  const rows = [], all = [];
  for (const pp of [1, 2]) for (const tp of tpList) {
    const s = values(pp, tp), first = s.first, rec = s.recommended;
    const boundary = first == null && s.oldFirst == null ? "未达标" : (s.oldFirst ?? "—") + " → " + (first ?? "—") + " GiB";
    const held = s.extra ? (s.extra / 2**30).toFixed(3) + " GiB" : "—";
    const result = pct(s.hits[index]) + (s.failed.includes(index) ? " *" : "");
    const label = '<span class="tag p' + pp + '">PP' + pp + '</span><b>TP' + tp + '</b>';
    rows.push((auto && pp === 1 && tp === 4 ? '<tr class="focus">' : "<tr>") +
      cell("并行组合", label) + cell("当前", result, ok(s,index) ? "met" : "miss") +
      (auto ? cell("推算块长", s.block, "dim") : cell("旧版", pct((s.old || s.hits)[index]), "dim")) +
      cell("首档", auto ? size(first) : boundary) +
      cell("建议", rec ? size(rec) : "—", "rec") + cell("建议档命中", rec ? pct(s.hits[capacities.indexOf(rec)]) : "—") +
      cell("占位净量", held, "dim") + "</tr>");
    all.push(s);
  }
  el("rows").innerHTML = rows.join("");
  const passed = all.filter(s => ok(s,index)).length;
  const common = capacities.find((_, i) => all.every(s => ok(s,i)));
  const suggested = Math.max(...all.map(s => s.recommended || 0));
  let note = size(cap) + " 时，6 种组合中有 " + passed + " 种达到 88%。";
  if (common && suggested && all.every(s => ok(s, capacities.indexOf(suggested)))) {
    note += "六种组合均达标的首档为 " + size(common) + "。如需统一配置，可先试配 " + size(suggested) + "。";
  } else if (groups === 32 && !warm) {
    note += "32 组不预热时，每组首条冷起，无限容量回放的最高命中率为 " +
            (auto ? pct(Math.max(...all.map(s => s.reference))) : "65.64%") + "。";
  }
  if (auto && warm && groups === 32 && cap === 200) {
    const ref = values(1,4);
    note += " TP4 × PP1 的整批峰值为 " + (ref.peak/2**30).toFixed(2) + " GiB，低于 180 GiB 高水位。";
  }
  if (all.some(s => s.failed.includes(index))) note += " 带 * 的档位发生过写入失败。";
  el("readout").textContent = note;
  draw();
}
function draw() {
  const zoom = el("detail").checked;
  const lo = zoom ? (groups === 32 ? (auto ? 144 : 180) : (auto ? 2 : 4)) : 1;
  const hi = groups === 32 ? (auto ? (zoom ? 200 : 224) : (zoom ? 224 : 252)) : (zoom ? 10 : 12);
  const cap = capacities[index];
  const x = n => 37 + 280*(n-lo)/(hi-lo);
  const y = hits => 157 - 137 * hits / tokens;
  const guide = (a,b,c,d,style) => '<path d="M'+a+' '+b+'L'+c+' '+d+'" '+style+'/>';
  const text = (a,b,t,align="middle") => '<text x="'+a+'" y="'+b+'" text-anchor="'+align+'">'+t+'</text>';
  const guideStyle = 'stroke="#dbe6ed" stroke-width="1"';
  el("plots").innerHTML = tpList.map(tp => {
    const a = values(1,tp), b = values(2,tp), parts=[];
    for (const tick of [0, 25, 50, 75, 100]) {
      const height = y(tokens*tick/100);
      parts.push(guide(37,height,317,height,guideStyle), text(31,height+4,tick+"%","end"));
    }
    parts.push(guide(37,y(tokens*.88),317,y(tokens*.88),'stroke="#8b7897" stroke-dasharray="4 3"'));
    const ticks = groups===1 ? (zoom ? [lo,6,8,10] : [1,4,8,12]) :
      (zoom ? (auto ? [144,156,168,184,200] : [180,192,204,216,224]) : [1,64,128,192,hi]);
    ticks.forEach(n => parts.push(text(x(n),175,n)));
    if (cap>=lo && cap<=hi) parts.push(guide(x(cap),16,x(cap),157,'stroke="#516678" stroke-dasharray="3 3"'));
    for (const [s,color,stroke] of [[a,"#395fbe",3.2],[b,"#007366",1.9]]) {
      let line = "";
      for (let i=lo; i<=hi; i++) line += (i===lo ? "M" : "L")+x(i).toFixed(2)+" "+y(s.hits[i-1]).toFixed(2);
      parts.push('<path d="'+line+'" fill="none" stroke="'+color+'" stroke-width="'+stroke+'" stroke-linejoin="round"/>');
      if (cap>=lo && cap<=hi) parts.push('<circle cx="'+x(cap)+'" cy="'+y(s.hits[index])+'" r="3.8" fill="'+color+'" stroke="white"/>');
    }
    const title = "TP"+tp+"，"+size(cap)+" 时 PP1 命中 "+pct(a.hits[index])+"，PP2 命中 "+pct(b.hits[index]);
    return '<figure><h3>TP'+tp+'<small>首档　'+(a.first??"—")+' / '+(b.first??"—")+' GiB</small></h3>' +
      '<svg role="img" aria-label="'+title+'" viewBox="0 0 333 187">'+parts.join("")+'</svg></figure>';
  }).join("");
  el("hint").textContent = "横轴为全池 DRAM（GiB），纵轴为外池命中率。曲线重合表示两种 PP 在该段结果相同。" +
    (cap < lo || cap > hi ? "当前档不在图示范围内，命中率见上表。" : "") +
    (groups===1 ? "1 组仅扫描 1–12 GiB，另测 " + size(capacities.at(-1)) + "。" : "");
}
document.querySelectorAll("[data-profile]").forEach(b => b.onclick = () => {
  auto = b.dataset.profile === "auto"; choose(capacities[index]);
});
document.querySelectorAll("[data-g]").forEach(b => b.onclick = () => {
  if (groups !== Number(b.dataset.g)) { groups = Number(b.dataset.g); choose(groups===32 ? 200 : 6); }
});
document.querySelectorAll("[data-w]").forEach(b => b.onclick = () => { warm = Number(b.dataset.w); choose(capacities[index]); });
el("cap").oninput = update;
el("detail").onchange = draw;
choose(200);
