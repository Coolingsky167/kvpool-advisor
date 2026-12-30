// Explore one measured trace in place. Nothing below submits a form or changes a replay.
(() => {
  const fmt = value => value.toLocaleString("en-US");
  const gib = value => (value > 0 && value < .001 ? "<0.001" :
    value.toLocaleString("en-US", {maximumFractionDigits: 3})) + " GiB";
  const phaseName = phase => phase === "W" ? "预热" : "正式";
  const bind = panel => {
    const $ = selector => panel.querySelector(selector);
    const data = JSON.parse($("[data-sc-data]").content.textContent);
    const phases = {R: [], W: []};
    for (const point of data.steps) phases[point[0]].push(point);
    const select = $("[data-sc-request]");
    const stages = $(".sc-stages");
    const scrub = $("[data-sc-scrub]");
    const zoom = $("[data-sc-zoom]");
    const steps = ["arrive_step", "probe_step", "admit_step", "finish_step"];
    const names = ["入队", "首次查询", "准入计算", "完成"];
    // Prefer a request whose first query happened after eviction, if any.
    const sample = data.R.findIndex(r => r.lost_phase === "R" && r.lost_step < r.probe_step);
    const indices = {R: Math.max(0, sample), W: 0};
    let phase, row, points, plotPhase, whole = false;
    // The results area is nested inside the planner form.
    panel.addEventListener("input", event => event.stopPropagation());
    panel.addEventListener("change", event => event.stopPropagation());

    // A phase's final step can include several eviction passes. Keep them together.
    const audit = $(".sc-evictions");
    const passes = new Map();
    let highlighted = [];
    for (const entry of panel.querySelectorAll("[data-sc-eviction]")) {
      const id = entry.dataset.scEviction, stage = id[0], step = Number(id.slice(1));
      if (phases[stage][step - 1]?.[1] !== step) continue;
      if (!passes.has(id)) passes.set(id, []);
      passes.get(id).push(entry);
      const cell = entry.querySelector("th");
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = cell.textContent;
      button.title = "在调度图中定位" + button.textContent;
      button.onclick = () => {
        // The plot may switch phase without changing the selected request.
        whole = true;
        plot(stage, step);
      };
      cell.replaceChildren(button);
    }
    function revealPasses() {
      if (!audit?.open || !highlighted.length) return;
      const box = audit.querySelector(".scroll");
      const top = highlighted[0].offsetTop - box.querySelector("thead").offsetHeight;
      const last = highlighted[highlighted.length - 1];
      if (top < box.scrollTop || last.offsetTop + last.offsetHeight > box.scrollTop + box.clientHeight) {
        box.scrollTop = top;
      }
    }
    audit?.addEventListener("toggle", revealPasses);
    function highlightPasses(id) {
      for (const entry of highlighted) entry.classList.remove("rp-selected");
      highlighted = passes.get(id) || [];
      for (const entry of highlighted) entry.classList.add("rp-selected");
      revealPasses();
    }

    function activity(stage, tokens, record) {
      // Older exports may only have the eight summary fields.
      $(".sc-activity").hidden = !record;
      if (!record) return;
      const [first, last, tasks, reads, reserved, published, failed] = record;
      const ids = (a, b) => a === b ? stage + a : stage + a + "–" + stage + b;
      $("[data-sc-probed]").textContent = first ? ids(first, last) : "无";
      // Keep the actual per-request split. Collapse only contiguous, equal grants.
      const grants = [];
      for (let i = 0; i < tasks.length; i++) {
        const [start, amount] = tasks[i];
        while (i + 1 < tasks.length && tasks[i + 1][0] === tasks[i][0] + 1 &&
               tasks[i + 1][1] === amount) i++;
        const end = tasks[i][0];
        grants.push(ids(start, end) + (end === start ? " " : " 各 ") + fmt(amount) + " token");
      }
      const scheduled = $("[data-sc-scheduled]");
      scheduled.textContent = grants.join(" · ") || "无";
      scheduled.scrollTop = 0;
      $("[data-sc-spare]").textContent = fmt(data.budget - tokens) + " token";
      $("[data-sc-read]").textContent = fmt(reads) + " 键";
      $("[data-sc-reserve]").textContent = fmt(reserved) + " 键";
      $("[data-sc-publish]").textContent = fmt(published) + " 键";
      $("[data-sc-fail]").textContent = fmt(failed) + " 键";
      $("[data-sc-fail]").classList.toggle("sc-warning", failed > 0);
    }

    function position(index) {
      const [stage, step, bytes, count, groups, tokens, waiting, running, record] = points[index];
      const title = phaseName(stage) + " S" + step;
      scrub.value = index;
      scrub.setAttribute("aria-valuetext", title + "，" + gib(bytes / 2**30) + "，驱逐 " + count + " 键");
      $(".sc-cursor").style.left = (points.length === 1 ? 50 : index * 100 / (points.length - 1)) + "%";
      for (const button of stages.children) {
        button.setAttribute("aria-pressed", button.dataset.stage === stage && +button.dataset.step === step);
      }
      $("[data-step-shift='-1']").disabled = !index;
      $("[data-step-shift='1']").disabled = index === points.length - 1;
      $("[data-sc-step]").textContent = "S" + step;
      $("[data-sc-used]").textContent = gib(bytes / 2**30);
      $("[data-sc-tokens]").textContent = fmt(tokens);
      $("[data-sc-queues]").textContent = fmt(waiting) + " / " + fmt(running);
      $("[data-sc-evicted]").textContent = fmt(count) + " 键";
      highlightPasses(stage + step);
      activity(stage, tokens, record);
      const details = $("[data-sc-groups]");
      details.hidden = !groups?.length;
      if (!details.hidden) {
        const shown = groups.slice(0, 12).map(g => "G" + g).join("、");
        details.textContent = "本轮驱逐涉及 " + shown + (groups.length > 12 ? " 等组" : "") +
          "。某组有键被驱逐时，仍可能保留部分前缀。";
      }
    }

    function plot(stage, target) {
      plotPhase = stage;
      const all = phases[stage];
      let start = row.arrive_step, end = row.finish_step;
      if (stage !== phase) {
        // The first block can already have disappeared during warmup.
        start = Math.max(1, target - 12);
        end = target + 12;
      } else if (row.lost_phase === phase) {
        start = Math.min(start, row.lost_step);
      }
      // Per-phase steps are contiguous from S1 until the detail cap.
      points = whole ? all : all.slice(start - 1, end);
      $(".sc-graph").hidden = !points.length;
      $("[data-sc-empty]").hidden = !!points.length;
      if (!points.length) return highlightPasses(null);
      $("[data-sc-title]").textContent = phaseName(stage) + "阶段 · " +
        (whole ? "全部记录" : stage === phase ? phase + row.request + " 相关轮次" : "首块驱逐附近");
      zoom.textContent = whole ? "聚焦请求" : "查看全阶段";
      zoom.hidden = !whole && all.length === points.length;
      const high = data.capacity * data.high / 100, low = data.capacity * data.low / 100;
      let min = Infinity, max = 0;
      for (const p of points) {
        min = Math.min(min, p[2] / 2**30);
        max = Math.max(max, p[2] / 2**30);
      }
      if (data.capacity != null) {
        min = Math.min(data.low == null ? high : low, min);
        max = Math.max(high, max);
      }
      const pad = (max - min || max || 1) * .12;
      min = Math.max(0, min - pad);
      max += pad;
      const y = amount => (140 * (max - amount) / (max - min)).toFixed(2);
      const bottom = y(min);
      const x = i => points.length === 1 ? 500 : (1000 * i / (points.length - 1)).toFixed(2);
      let line = "", loss = "";
      points.forEach((p, i) => {
        line += (i ? "L" : "M") + x(i) + " " + y(p[2] / 2**30);
        if (p[3]) loss += "M" + x(i) + " 0v11";
      });
      if (points.length === 1) line = "M0 " + y(points[0][2] / 2**30) + "H1000";
      $(".sc-plot .sc-area").setAttribute("d", line + "V" + bottom + "H0Z");
      $(".sc-plot .sc-line").setAttribute("d", line);
      $(".sc-plot .sc-loss").setAttribute("d", loss);
      for (const [cls, label, level] of [[".sc-high", "高水位 ", high], [".sc-low", "低水位 ", low]]) {
        const mark = $(".rp-legend " + cls);
        mark.hidden = data.capacity == null || (cls === ".sc-low" && data.low == null);
        mark.textContent = label + gib(level);
        $(".sc-plot " + cls).setAttribute("d", mark.hidden ? "" : "M0 " + y(level) + "H1000");
      }
      $(".sc-top").textContent = gib(max);
      $(".sc-bottom").textContent = gib(min);
      const labels = $(".sc-axis");
      labels.replaceChildren();
      const ticks = points.length >= 5 ? [0, Math.floor(points.length / 2), points.length - 1] :
        points.length > 1 ? [0, points.length - 1] : [0];
      for (const tick of ticks) {
        const el = document.createElement("span");
        el.style.left = x(tick) / 10 + "%";
        el.textContent = "S" + points[tick][1];
        labels.append(el);
      }
      scrub.max = points.length - 1;
      scrub.disabled = points.length < 2;
      position(Math.max(0, Math.min(points.length - 1, target - points[0][1])));
    }

    function choose(index) {
      indices[phase] = index;
      select.selectedIndex = index;
      row = data[phase][index];
      $("[data-request-shift='-1']").disabled = !index;
      $("[data-request-shift='1']").disabled = index === data[phase].length - 1;
      const message = $("[data-sc-reason]");
      const id = phase + row.request;
      let text = id + " · " + row.reason;
      if (row.lost_step != null) {
        text = id + " 的前缀首块在" + phaseName(row.lost_phase) + " S" + row.lost_step + " 被驱逐";
        if (row.lost_phase === phase && row.lost_step < row.probe_step) {
          text += "，" + (row.probe_step - row.lost_step) + " 轮后才首次查询";
        }
        text += "。";
      }
      const gap = row.partial_shards;
      if (gap) {
        text += " 第 " + gap.block + " 块的" + (gap.group ? "状态" : "前缀") +
          "仅 " + gap.ready + "/" + gap.total + " 片可读，无法完整恢复。";
      }
      message.textContent = text;
      $(".sc-result").classList.toggle("sc-warning", row.lost_step != null || Boolean(gap));
      $("[data-sc-counts]").textContent = "查询 " + fmt(row.probes) + " 次 · HBM 复用 " +
        fmt(row.hbm_tokens) + " · 外池复用 " + fmt(row.external_tokens) + " · 计算 " +
        fmt(row.computed_tokens) + " token" + (phase === "W" ? "（预热不计分）" : "");
      const events = steps.map((key, i) => [phase, row[key], names[i]]);
      if (row.lost_step != null) events.push([row.lost_phase, row.lost_step, "首块驱逐"]);
      events.sort((a, b) => a[0] === b[0] ? a[1] - b[1] : a[0] === "W" ? -1 : 1);
      stages.replaceChildren();
      for (const [stage, step, name] of events) {
        const button = document.createElement("button"), value = document.createElement("b");
        button.type = "button";
        button.dataset.stage = stage;
        button.dataset.step = step;
        button.classList.toggle("sc-warning", name === "首块驱逐");
        button.disabled = !phases[stage][step - 1];
        value.textContent = (stage !== phase ? phaseName(stage) + " " : "") + "S" + step;
        button.append(name, value);
        stages.append(button);
      }
      plot(phase, row.probe_step);
    }

    function switchPhase(key) {
      phase = key;
      for (const button of panel.querySelectorAll("[data-phase]")) {
        button.setAttribute("aria-pressed", button.dataset.phase === key);
      }
      select.replaceChildren();
      const options = document.createDocumentFragment();
      for (const r of data[key]) {
        const group = r.group != null ? " · G" + r.group : "";
        options.append(new Option(key + r.request + group + " · " + r.reason, r.request));
      }
      select.append(options);
      choose(indices[key]);
    }

    for (const button of panel.querySelectorAll("[data-phase]")) {
      button.onclick = () => switchPhase(button.dataset.phase);
    }
    for (const button of panel.querySelectorAll("[data-request-shift]")) {
      button.onclick = () => choose(indices[phase] + Number(button.dataset.requestShift));
    }
    for (const button of panel.querySelectorAll("[data-step-shift]")) {
      button.onclick = () => position(Number(scrub.value) + Number(button.dataset.stepShift));
    }
    stages.onclick = event => {
      const button = event.target.closest("button");
      if (!button) return;
      plot(button.dataset.stage, Number(button.dataset.step));
    };
    zoom.onclick = () => {
      const step = points[scrub.value][1];
      whole = !whole;
      if (whole) plot(plotPhase, step);
      else plot(phase, row.probe_step);
    };
    select.onchange = () => choose(select.selectedIndex);
    scrub.oninput = () => position(Number(scrub.value));
    switchPhase("R");
    $("[data-sc-fallback]").hidden = true;
    $("[data-sc-body]").hidden = false;
  };

  function mount() {
    const report = document.getElementById("report");
    const init = () => (report || document).querySelectorAll("[data-schedule]").forEach(bind);
    init();
    if (report) new MutationObserver(init).observe(report, {childList: true});
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", mount);
  else mount();
})();
