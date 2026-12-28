// Development-only bridge to the pinned calculator's pure functions.
// build_catalog.py verifies the original bytes and provides data on stdin.
// No JavaScript from the upstream site is shipped with the calculator.
import vm from "node:vm";
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import assert from "node:assert/strict";

const { source, data, aliases } = JSON.parse(readFileSync(0, "utf8"));
assert.equal(createHash("sha256").update(source).digest("hex"),
             "339869b69ddefb1dad55c1761a5a2b0944fb2ac7c9d75205cc75302ef327bf4f");
// Make the same selection helpers visible to this one verification run.
const exportsStart = "return {\n    BYTES_PER_GB,";
const extra = [
  "defaultPrecisionId", "defaultIndexerPrecisionId", "defaultRecurrentStatePrecisionId",
  "hasLinearAttentionState", "hasIndexerCache", "isDeepSeekV41", "precisionOptionAllowed",
];
assert.ok(source.includes(exportsStart));
const instrumented = source.replace(exportsStart, exportsStart + "\n    " + extra.join(", ") + ",");
const context = vm.createContext(Object.create(null), {
  codeGeneration: { strings: false, wasm: false },
});
vm.runInContext(instrumented, context, { timeout: 1500 });
const calculator = context.KVCacheCalculator;
const options = {
  precisionOptions: data.precision_options,
  indexerPrecisionOptions: data.indexer_precision_options,
  recurrentStatePrecisionOptions: data.recurrent_state_precision_options,
};
const aliasById = new Map(aliases.map(entry => [entry.official_model_id, entry]));
const allModels = calculator.expandModelCatalog(data.models, aliases);
assert.equal(allModels.length, data.models.length + aliases.length);
const catalog = [];
const reference = [];
function putFirst(items, selected) {
  assert.ok(items.includes(selected), "Default precision missing from selector: " + selected);
  return [selected, ...items.filter(id => id !== selected)];
}

for (const model of allModels) {
  const f = model.fields;
  const alias = aliasById.get(model.id);
  const kv = calculator.defaultPrecisionId(model, options);
  const index = calculator.hasIndexerCache(model)
    ? calculator.defaultIndexerPrecisionId(model, options, kv) : null;
  const recurrent = calculator.hasLinearAttentionState(model)
    ? calculator.defaultRecurrentStatePrecisionId(model, options) : null;
  const precisionIds = (role, list, selected) => {
    if (!selected) return [];
    const locked = f[role + "_fixed_precision_id"];
    const ids = list.filter(item => (!locked || locked === item.id) &&
      calculator.precisionOptionAllowed(model, role + "_precision_ids", item)).map(item => item.id);
    return putFirst(ids, selected);
  };
  const row = {
    id: model.id, label: model.label, family: calculator.modelFamily(model),
    formula: model.formula, max_position_embeddings: model.max_position_embeddings,
    source_url: model.source_url, preset_id: alias?.preset_id || model.id,
    official_model_id: alias?.official_model_id || model.source_url.split("/").slice(3, 5).join("/"),
    kv_options: precisionIds("kv", data.precision_options, kv),
    index_options: precisionIds("indexer", data.indexer_precision_options, index),
    recurrent_options: recurrent ? putFirst(data.recurrent_state_precision_options.map(x => x.id), recurrent) : [],
    // The simulator never expands aliases.
    hit_rate_supported: !alias && model.hit_rate_supported !== false,
    fields: f,
  };
  catalog.push(row);
  const variants = [
    {kv, index, recurrent},
    ...row.kv_options.slice(1).map(kv => ({kv, index, recurrent})),
    ...row.index_options.slice(1).map(index => ({kv, index, recurrent})),
    ...row.recurrent_options.slice(1).map(recurrent => ({kv, index, recurrent})),
  ];
  for (const tokens of [128, 4096, 8192].filter(n => n <= model.max_position_embeddings)) {
    for (const item of variants) {
      for (const swa of calculator.isDeepSeekV41(model) ? [false, true] : [false]) {
        const result = calculator.calculate(model, {
          tokens, sequences: 1, tensorParallel: 1, precision: item.kv, indexerPrecision: item.index,
          recurrentStatePrecision: item.recurrent, includeDraftKvCache: false, includeSwaCache: swa,
          includeLinearAttentionState: true, includeSconvState: true, qwenCheckpointPolicy: "prompt_end",
          kdaCheckpointPolicy: "prompt_end", sconvCheckpointPolicy: "prompt_end",
        }, options);
        const groups = {};
        for (const {role, bytes} of result.cacheGroups) {
          groups[role] = (groups[role] || 0) + bytes;
        }
        assert.ok(Number.isFinite(result.totalBytes) && result.totalBytes > 0, row.id);
        reference.push({id: row.id, tokens, ...item, swa, total_bytes: result.totalBytes, groups});
      }
    }
  }
}
process.stdout.write(JSON.stringify({catalog, reference}));
