// Independent cross-check against the unmodified KV Cache Lab upload engine.
// Pass a local directory with both pinned upstream files. The model is not
// offered by the website. Supply the logical KV + compressed index block cost.
"use strict";
const fs = require("node:fs"), vm = require("node:vm"), path = require("node:path"), crypto = require("node:crypto");
const src = process.argv[2], ctx = vm.createContext({}, {codeGeneration:{strings:false,wasm:false}});
for (const [name, sha] of [
    ["kv-cache-calculator.js","339869b69ddefb1dad55c1761a5a2b0944fb2ac7c9d75205cc75302ef327bf4f"],
    ["kv-cache-lab.js","713f5282d8f9f16221157762d636386622500a09768a295dde33e835db77238d"]]) {
    const script = fs.readFileSync(path.join(src,name));
    if (crypto.createHash('sha256').update(script).digest("hex") !== sha) throw Error("Check website version: "+name);
    vm.runInContext(script.toString("utf8"),ctx,{timeout:10000});
}
const lab=ctx.KVCacheLab;
const observed = {
    1: [2695168,5406720,7544832,7544832],
    32: [2965504,5677056,7544832,7544832]
};
for(const group of [1,32]) {
    const trace=lab.parseUploadedTrace(fs.readFileSync(path.join("examples/qwen38-pc90","pc90-"+group+".jsonl"),"utf8"),{blockSize:128});
    for (const warmupFraction of [.5]) {
        const plan=lab.buildExecutionPlan(trace,{warmupFraction});
        for (const gib of (group===1 ? [1,2,3,4] : [97,98,99,100])) {
            const blocks = lab.cacheBlocksForGiB(gib,3244032);
            const r=lab.simulatePlanPolicy(plan,blocks,"lru");
            if (r.measurementMode !== "fixed_window" || r.totalTokens !== 8388608 ||
                r.hitTokens !== observed[group][gib-(group===1 ? 1 : 97)]) {
                throw Error("Unexpected prefix LRU result");
            }
            console.log([group,warmupFraction,gib,blocks,r.measurementMode,r.totalTokens,r.hitTokens].join(","));
        }
    }
}
