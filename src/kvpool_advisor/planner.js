// The server owns all capacity math. Editing a draft cannot request a cold run.
(() => {
  const form = document.getElementById("planner");
  const report = document.getElementById("report");
  const standby = document.getElementById("standby");
  const notice = document.getElementById("notice");
  const exports = document.querySelectorAll("[data-export]");
  const buttons = document.querySelectorAll("[data-calculate]");
  const goals = new Set(["analysis", "external_target_pct"]);
  const filters = document.getElementById("filters");
  if (filters) {
    const directory = document.getElementById("directory");
    const groups = [...directory.querySelectorAll("[data-family]")];
    const search = document.createElement("input");
    search.type = "search";
    search.placeholder = "搜索型号或系列";
    search.setAttribute("aria-label", "搜索型号或系列");
    search.autocomplete = "off";
    const family = document.createElement("select");
    family.setAttribute("aria-label", "模型系列");
    family.add(new Option("全部系列", ""));
    groups.forEach(section => family.add(new Option(section.dataset.family, section.dataset.family)));
    filters.append(family, search);
    const compact = text => text.toLowerCase().replace(/[^a-z0-9一-龥]/g, "");
    const filter = () => {
      let matches = 0;
      for (const section of groups) {
        const name = section.dataset.family;
        let count = 0;
        for (const button of section.querySelectorAll("button")) {
          const text = [button.textContent, name, button.value, name + button.textContent].map(compact);
          button.hidden = Boolean(family.value && family.value !== name) ||
            !text.some(value => value.includes(compact(search.value)));
          if (!button.hidden) count++;
        }
        section.hidden = count === 0;
        matches += count;
      }
      directory.querySelector(".empty-search").hidden = matches > 0;
    };
    filters.addEventListener("input", event => {event.stopPropagation(); filter();});
    search.addEventListener("keydown", event => {
      if (event.key === "Enter") event.preventDefault();
    });
    directory.addEventListener("toggle", () => {
      if (directory.open) search.focus({preventScroll: true});
    });
    directory.addEventListener("keydown", event => {
      if (event.key === "Escape") directory.open = false;
    });
    document.addEventListener("click", event => {
      if (!directory.contains(event.target)) directory.open = false;
    });
  }
  const params = () => new URLSearchParams(new FormData(form));
  const inputs = data => {
    const result = new URLSearchParams(data);
    goals.forEach(key => result.delete(key));
    return result.toString();
  };
  let finished = form.dataset.computed ? params().toString() : null;
  let replayInputs = form.dataset.computed === "replay" ? inputs(params()) : null;
  let version = 0;
  let timer;
  let pending;
  let building = null;

  const field = key => form.elements.namedItem(key);
  const source = field("trace_source");
  const load = form.querySelector(".workload");
  const shortcut = load.querySelector("[data-pc90]");
  const pc90 = JSON.parse(shortcut.dataset.pc90);
  const command = field("command");
  const scope = form.querySelector(".scan-scope");
  function describePool() {
    // 只预览当前容量如何分配。正式选档和约束由 Python 在用户点击计算后判断。
    const standalone = field("local_service_mode").value === "standalone";
    const moon = field("backend").value === "mooncake" && field("analysis").value !== "static";
    const role = standalone ? (moon ? "Holder" : "Provider") : "Worker";
    const nodes = Number(field("nodes").value);
    const tp = Number(field("tp").value), pp = Number(field("pp").value);
    const automatic = standalone ? nodes : tp * pp;
    const manual = field("services").value.trim();
    const n = manual ? Number(manual) : automatic;
    const amount = field("current_total_gib").value.trim(), total = Number(amount);
    const valid = [nodes, tp, pp, n, automatic].every(x => Number.isSafeInteger(x) && x > 0)
      && amount && Number.isFinite(total) && total >= 0;
    const fmt = x => x.toLocaleString("en-US", {maximumFractionDigits: 6});
    const text = (key, value) => {form.querySelector("[data-pool-" + key + "]").textContent = value;};
    const warning = form.querySelector("[data-pool-warning]");
    const warnings = [];
    field("services").placeholder = valid ? "自动 · " + automatic + " 个 " + role : "留空自动推算";
    form.querySelector("[data-process-label]").textContent = "每 " + role;
    if (valid) {
      const each = total / n, base = Math.floor(n / nodes), extra = n % nodes;
      const step = Number(field("step_gib").value), units = each / step;
      const label = manual ? "手动" : "自动";
      text("total", fmt(total) + " GiB");
      text("count", n + " 个 " + role + " · " + label);
      text("process", fmt(each) + " GiB");
      text("node", extra ? extra + " 台 × " + fmt(each * (base + 1)) + " GiB，" +
        (nodes - extra) + " 台 × " + fmt(each * base) + " GiB" : fmt(total / nodes) + " GiB");
      text("scope", "单 P · TP" + tp + " × PP" + pp + " · " + nodes + " 台");
      text("hint", "切换部署方式保持全池总量不变。" + (manual ?
        "已手动指定进程数，清空后恢复自动。" : standalone ?
        "每台 1 个独立 " + role + "，推理进程贡献 0 GiB。" :
        "按单 P 的 " + n + " 个 Worker 共同提供内存估算。"));
      if (extra) warnings.push("进程数不能整除节点数，按尽量均衡放置估算。");
      if (step > 0 && Math.abs(units - Math.round(units)) > 1e-9)
        warnings.push("当前总量无法按每进程步长均分，仅供对照。全池步长为 " + fmt(n * step) + " GiB。");
      const host = field("host_gib").value.trim();
      if (host && each * Math.ceil(n / nodes) > Number(host) + 1e-9)
        warnings.push("当前配置超出单节点净预算。");
    } else {
      ["total", "count", "process", "node"].forEach(key => text(key, "—"));
      text("scope", "检查外池配置");
      text("hint", "请检查总量、物理节点数、并行度和贡献进程数。");
    }
    warning.hidden = !warnings.length;
    warning.textContent = warnings.join("");
  }
  describePool();
  function describeRange() {
    const low = field("min_gib")?.value.trim();
    const high = field("max_gib").value.trim();
    scope.hidden = !low && !high;
    if (!scope.hidden) {
      const range = low && high ? low + "–" + high : low ? "不低于 " + low : "不高于 " + high;
      scope.querySelector("span").textContent = "仅在 " + range + " GiB 范围内选档。";
    }
  }
  // A demo's prefilled zoom is useful only for the original workload and
  // deployment. Never carry it into a different search or erase a manual range.
  let exampleZoom = Boolean(field("min_gib")?.value && window.location.pathname.startsWith("/replay/"));
  function resetRange() {
    exampleZoom = false;
    if (field("min_gib")) field("min_gib").value = "";
    field("max_gib").value = "";
    if (field("grid_mode")) field("grid_mode").value = "auto";
  }
  scope.querySelector("button").addEventListener("click", event => {
    resetRange();
    edited(event);
  });
  describeRange();
  const numberLabel = text => /^\d+$/.test(text) ? Number(text).toLocaleString("en-US") : "—";
  // Preview only. Python parses and validates the complete command on submit.
  const countInput = value => /^\d+$/.test(value) && Number(value) <= 2147483647 ? Number(value) : 0;
  function commandWindow() {
    // Only preview unambiguous, simple arguments. Never substitute the
    // inactive manual values when a command is incomplete or ambiguous.
    const line = command.value.replace(/\\\r?\n/g, " ").replace(/(['"])(\d+)\1(?=\s|$)/g, "$2");
    if (/['"\\]/.test(line)) return {};
    const args = line.trim().split(/\s+/);
    const values = {};
    for (let i = 0; i < args.length; i++) {
      const match = /^--?(concurrency|datat?[_-]num)(?:=(.*))?$/.exec(args[i]);
      if (!match) continue;
      const key = match[1] === "concurrency" ? "limit" : "requests";
      if (key in values) return {};
      values[key] = countInput(match[2] ?? args[++i]);
    }
    return values;
  }
  function describeWindow(synthetic, fromCommand) {
    let width = 0, note = "";
    if (synthetic) {
      const {limit, requests} = fromCommand ? commandWindow() : {
        limit: countInput(field("concurrency").value.trim()),
        requests: countInput(field("data_num").value.trim()),
      };
      if (limit && requests) {
        width = Math.min(limit, requests);
        if (limit > requests) note = "并发窗口受正式请求总数限制。";
      } else if (fromCommand) {
        note = "计算时按 AISBench 命令解析并发数和请求数。";
      }
    } else if (/^r1_(chat|raw)_(1|32)$/.test(source.value)) {
      width = pc90.concurrency;
    } else {
      width = 1;
      note = "轨迹未记录并发数，按并发 1 估算。";
    }
    form.querySelector("[data-window]").textContent = width ? "并发窗口 " + width.toLocaleString("en-US") : "";
    form.querySelector("[data-window-note]").textContent = note;
  }
  function previewWarmup() {
    if (!command.value.trim()) return field("prefix_test").value === "true";
    const text = command.value.replace(/\\\r?\n/g, " ").replace(/['"]/g, "");
    return /(?:^|\s)--?prefix[-_]test(?=\s|=|$)(?![\s=]+(?:false|0)(?=\s|$))/i.test(text);
  }
  function describeLoad() {
    const synthetic = source.value === "synthetic";
    const fromCommand = Boolean(command.value.trim());
    describeWindow(synthetic, fromCommand);
    const summary = form.querySelector("[data-load-summary]");
    const warm = synthetic && previewWarmup();
    form.classList.toggle("prefix-warm", warm);
    load.querySelector("[data-prefix-controls]").hidden = fromCommand;
    if (!synthetic) {
      summary.textContent = "当前负载 · " + source.selectedOptions[0].text;
    } else if (fromCommand) {
      summary.textContent = "当前负载 · AISBench 命令优先，清空后可手填或切换 PC90";
    } else {
      summary.textContent = "当前负载 · 合成 " + numberLabel(field("data_num").value) +
        " 条 × " + numberLabel(field("input_len").value) + " token · " +
        numberLabel(field("prefix_num").value) + " 组前缀 · 并发 " + numberLabel(field("concurrency").value);
    }
    if (synthetic) {
      summary.textContent += warm ? " · AISBench 前缀预热已开启" : " · AISBench 前缀预热已关闭";
      if (warm && !fromCommand) {
        const count = Number(field("prefix_num").value) * Number(field("dp").value);
        if (Number.isSafeInteger(count) && count > 0) summary.textContent += "（额外 " + numberLabel(String(count)) + " 条）";
      }
    }
    load.querySelectorAll("[data-manual] input").forEach(input => input.readOnly = fromCommand);
    const warning = load.querySelector("[data-context-warning]");
    const tooLong = Number(field("input_len").value) + Number(field("output_len").value) > Number(load.dataset.context);
    warning.hidden = !synthetic || fromCommand || !tooLong;
    if (!warning.hidden) {
      warning.textContent = "输入加输出超过此模型的 " + numberLabel(load.dataset.context) +
        " token 上限，已保留原负载。请调整长度或切换模型。";
    }
    for (const button of shortcut.querySelectorAll("button")) {
      button.disabled = fromCommand;
      const same = !fromCommand && !field("shared_tokens").value.trim() &&
        Object.entries(pc90).every(([key, value]) => field(key).value.trim() !== "" &&
          Number(field(key).value) === Number(key === "prefix_num" ? button.dataset.groups : value));
      button.setAttribute("aria-pressed", String(same));
    }
  }
  const layoutHint = form.querySelector("[data-deploy-hint]");
  function describeLayout() {
    const tp = Number(field("tp").value);
    const pp = Number(field("pp").value);
    const positive = [tp, pp].every(n => Number.isSafeInteger(n) && n > 0);
    const description = form.querySelector("[data-parallel-hint]");
    description.textContent = !positive ? "TP 和 PP 均需填写正整数。" :
      "单 P 共 " + (tp * pp) + " 个 Worker。HBM 按单卡填写，节点数在外池配置中填写。";
    if (!layoutHint) return;
    const budget = field("chunk_budget").value;
    const min = JSON.parse(layoutHint.dataset.minimum)[tp]?.[field("recurrent").value];
    const auto = field("block_size").value === "auto";
    const ordinary = field("kv_dtype").value === "bf16_fp16";
    const size = auto ? min : Number(field("block_size").value);
    if (positive && min == null) description.textContent = "当前模型的注意力头无法按此 TP 均分，请调整 TP。";
    const invalid = auto ? !ordinary || !min : ordinary && (size < min || size % 128 !== 0);
    layoutHint.classList.toggle("invalid", invalid);
    const summary = layoutHint.querySelector("[data-deploy-info]");
    if (auto && invalid) {
      summary.textContent = !ordinary ? "此 KV 精度无法自动推算块长，请填引擎实际生效值。" : "自动推算需要有效的 TP。";
    } else {
      summary.textContent = (auto ? "推算块长 " : "块长 ") + numberLabel(String(size)) +
        " · 每轮预算 " + numberLabel(budget) + " token" +
        (invalid ? "。此配置须至少 " + numberLabel(String(min)) + " token 且按 128 对齐，仅供算法对照。" :
          auto ? "。按无草稿、普通 KV 与 GDN 页对齐推算，以引擎日志为准。" :
          ordinary ? "。启动未填 --block-size 时，可选自动推算。" : "");
    }
    layoutHint.querySelector("button").hidden = !invalid;
  }
  layoutHint?.querySelector("button").addEventListener("click", () => {
    field("block_size").value = layoutHint.dataset.block;
    field("chunk_budget").value = layoutHint.dataset.budget;
    edited({target: field("chunk_budget")});
  });
  shortcut.addEventListener("click", event => {
    const button = event.target.closest("[data-groups]");
    if (!button || command.value.trim()) return;
    for (const [name, value] of Object.entries(pc90)) field(name).value = String(value);
    field("prefix_num").value = button.dataset.groups;
    field("shared_tokens").value = "";
    edited({target: button});
  });

  // No upload control has a name. The file is only sent by this explicit action,
  // never during model switches, calculation, export or cache retargeting.
  const loader = document.getElementById("dataset-loader");
  const upload = document.getElementById("dataset-import");
  const file = document.getElementById("dataset-file");
  const mode = document.getElementById("dataset-mode");
  const block = document.getElementById("dataset-block");
  const progress = document.getElementById("dataset-status");
  loader.addEventListener("input", event => {
    event.stopPropagation();
    progress.hidden = true;
  });
  upload.addEventListener("click", async () => {
    const selected = file.files[0];
    progress.hidden = false;
    progress.className = "load-warning";
    if (!selected || !selected.size) {
      progress.textContent = "请选择非空 JSONL 文件。";
      return;
    }
    if (selected.size > 192 * 1024 * 1024) {
      progress.textContent = "文件大于 192 MiB，请缩小后重试。";
      return;
    }
    const query = new URLSearchParams({mode: mode.value, block_size: block.value.trim()});
    const original = source.value;
    file.disabled = mode.disabled = block.disabled = upload.disabled = true;
    progress.className = "";
    progress.textContent = "正在本机导入并生成前缀块，请稍候…";
    try {
      const response = await fetch("/dataset?" + query, {
        method: "POST", body: selected, headers: {"Content-Type": "application/octet-stream"},
      });
      const item = await response.json();
      if (!response.ok || item.error || !item.ref) throw new Error(item.error || "导入失败，请核对 JSONL 格式。");
      if (![...source.options].some(option => option.value === item.ref)) {
        source.add(new Option(item.label, item.ref));
      }
      const apply = source.value === original;
      if (apply) {
        source.value = item.ref;
        edited({target: source});
      }
      file.value = "";
      progress.textContent = "已导入 " + item.total_requests + " 条请求，块长 " + item.block_size +
        " token。仅保存派生块路径与轨迹信息，不保存正文。" +
        (apply ? "已选中，点击计算容量。" : "已保留新选择，可在负载来源中切换。");
    } catch (error) {
      progress.className = "load-warning";
      progress.textContent = error.message || "导入失败，请检查本地服务。";
    } finally {
      file.disabled = mode.disabled = block.disabled = upload.disabled = false;
    }
  });
  describeLoad();
  describeLayout();

  function status(message = "", state = "") {
    notice.textContent = message;
    notice.hidden = !message;
    notice.className = state;
    form.setAttribute("aria-busy", String(state === "busy"));
  }

  function displayResult(ready) {
    exports.forEach(button => button.disabled = !ready);
    report.hidden = !ready;
    standby.hidden = ready;
  }

  function cancel() {
    version++;
    clearTimeout(timer);
    pending?.abort();
    pending = null;
    building = null;
    buttons.forEach(button => button.disabled = false);
  }

  async function calculate(reuse) {
    cancel();
    const request = version;
    const data = params();
    const isReplay = data.get("analysis") !== "static";
    const path = reuse ? "/retarget" : "/calculate";
    pending = new AbortController();
    if (isReplay && !reuse) building = inputs(data);
    buttons.forEach(button => button.disabled = true);
    displayResult(false);
    standby.hidden = true;
    status(reuse ? "正在已有曲线上选档…" :
      isReplay && data.get("scheduler") === "concurrent" ?
        "单 P 正在逐档模拟调度与外池驱逐，首次计算可能需要几秒…" :
      isReplay ? "正在计算各档容量的命中率与驱逐情况，请稍候…" : "正在计算整批留存容量…", "busy");
    try {
      const response = await fetch(path, {method: "POST", body: data, signal: pending.signal});
      const result = await response.json();
      if (request !== version) return;
      if (!response.ok) {
        if (response.status === 409) {
          replayInputs = null;
          if (finished && new URLSearchParams(finished).get("analysis") !== "static") finished = null;
        }
        status(result.error || "无法完成计算，请检查输入。", "invalid");
        return;
      }
      // Goals can change during a cold sweep. Keep the latest user input
      // and never display a recommendation for the earlier target.
      const latest = params();
      const changedGoal = [...goals].some(name => data.get(name) !== latest.get(name));
      // A pasted AISBench command can normalize form values.
      for (const [name, value] of Object.entries(result.fields)) {
        if (goals.has(name)) continue;
        const control = form.elements.namedItem(name);
        if (control && control.value !== value) control.value = value;
      }
      describeLoad();
      describePool();
      const normalized = params();
      if (result.replay) replayInputs = inputs(normalized);
      if (changedGoal) return calculate(true);
      // Insert only the locally rendered, HTML-escaped report fragment.
      report.innerHTML = result.html;
      finished = normalized.toString();
      displayResult(true);
      status(reuse ? "已复用回放结果，按新目标更新选档和请求明细。" : "", "ready");
      if (!reuse && matchMedia("(max-width:720px)").matches) {
        document.getElementById("results").scrollIntoView({block: "start"});
      }
    } catch (error) {
      if (request === version && error.name !== "AbortError") {
        status("无法读取计算结果，请确认本地服务仍在运行后重试。", "invalid");
      }
    } finally {
      if (request === version) {
        pending = null;
        building = null;
        buttons.forEach(button => button.disabled = false);
      }
    }
  }

  function edited(event) {
    describePool();
    describeLayout();
    if (["max_gib", "min_gib", "grid_mode"].includes(event.target.name)) exampleZoom = false;
    if (exampleZoom && (load.contains(event.target) ||
        ["scheduler", "tp", "pp", "block_size", "chunk_budget", "step_budget", "kv_dtype", "index", "recurrent",
         "mode", "high_pct", "low_pct", "mooncake_eviction_pct", "step_gib", "backend", "services",
         "nodes", "local_service_mode"].includes(event.target.name))) resetRange();
    describeRange();
    if (load.contains(event.target)) describeLoad();
    if (event.target.name === "chunk_budget") {
      form.querySelector("[data-checkpoint-budget]").textContent = numberLabel(event.target.value);
    }
    const data = params();
    if (building !== null && goals.has(event.target.name) &&
        data.get("analysis") !== "static" && inputs(data) === building) {
      status("正在计算，完成后会按最新目标选档。", "busy");
      return;
    }
    cancel();
    const ready = finished === data.toString();
    displayResult(ready);
    status();
    if (ready) return;
    if (goals.has(event.target.name) && data.get("analysis") !== "static" &&
        inputs(data) === replayInputs) {
      standby.hidden = true;
      status("正在更新推荐容量…", "busy");
      timer = setTimeout(() => calculate(true), 150);
    }
  }
  form.addEventListener("input", edited);
  form.addEventListener("keydown", event => {
    if (event.key === "Enter" && event.target.matches("input:not([type=file])")) event.preventDefault();
  });
  report.addEventListener("click", event => {
    const goal = event.target.closest("[data-set-goal]");
    if (goal) {
      const control = field("external_target_pct");
      if (control.value !== goal.dataset.setGoal) {
        control.value = goal.dataset.setGoal;
        edited({target: control});
      }
      return;
    }
    const refine = event.target.closest("[data-refine]");
    if (!refine || !form.elements.namedItem("min_gib")) return;
    for (const [key, value] of Object.entries({
      min_gib: refine.dataset.lower, max_gib: refine.dataset.upper, grid_mode: "exact",
    })) form.elements.namedItem(key).value = value;
    const controls = form.elements.namedItem("min_gib").closest("details");
    controls.open = true;
    edited({target: controls});
    status("已填入较低测点到达标测点之间的区间。点击计算容量后逐档复算。");
    controls.scrollIntoView({block: "center"});
  });
  form.addEventListener("submit", event => {
    const button = event.submitter;
    if (button && !button.hasAttribute("data-calculate")) return;
    event.preventDefault();
    if (button && !pending) calculate(false);
  });
  // Browser history may restore edited controls independently of the report.
  window.addEventListener("pageshow", event => {
    describePool();
    describeLayout();
    describeLoad();
    describeRange();
    if (event.persisted || finished && finished !== params().toString()) {
      cancel();
      status();
      displayResult(finished === params().toString());
    }
  });
})();
