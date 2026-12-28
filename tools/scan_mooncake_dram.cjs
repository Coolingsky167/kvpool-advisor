// Audit accelerator for the fixed FAST25 sample. The Python driver supplies
// per-request HBM boundaries and checks them, capacities are never sampled.
'use strict';
const fs = require('node:fs');
const cfg = JSON.parse(fs.readFileSync(0, 'utf8'));
const {full, state, warm, high, low, upper, goal, window, targets} = cfg;
const offsets = Int32Array.from(cfg.offsets), ids = Int32Array.from(cfg.ids);
const limit = Int32Array.from(cfg.limit), local = Int32Array.from(cfg.local);
const split = cfg.split, n = local.length;
// Key zero is the LRU sentinel. A missing key has prev = -1.
const prev = new Int32Array(split*2), next = new Int32Array(split*2);
let used, cap, hi, lo, failed;
function erase(k) {
    const l = prev[k], r = next[k];
    next[l] = r;
    prev[r] = l;
    prev[k] = -1;
}
function append(k) {
    const l = prev[0];
    prev[k] = l;
    next[l] = k;
    next[k] = 0;
    prev[0] = k;
}
function touch(k) {
    erase(k);
    append(k);
}
function put(k, size) {
    if (prev[k] >= 0) return;
    if (used + size > cap) {
        failed++;
        return;
    }
    used += size;
    if (used > hi) {
        while (used > lo && next[0]) {
            const victim = next[0];
            used -= victim >= split ? state : full;
            erase(victim);
        }
    }
    append(k);
}
function simulate(gib) {
    // All sizes in 4 KiB units. Watermarks are permille.
    cap = gib * 262144;
    hi = Math.floor(cap * high / 1000);
    lo = Math.floor(cap * low / 1000);
    used = failed = 0;
    prev.fill(-1);
    prev[0] = next[0] = 0;
    let total = 0;
    for (let i = 0; i < n; i++) {
        const start = offsets[i] + local[i], end = offsets[i+1], max = limit[i];
        let j = start;
        while (j < max && prev[ids[j]] >= 0) j++;
        if (state) {
            while (j > start && prev[split+ids[j-1]] < 0) j--;
        }
        if (j > start) {
            if (i >= warm) total += j-start;
            for (let k = start; k < j; k++) touch(ids[k]);
            if (state) touch(split+ids[j-1]);
        }
        if (state) {
            while (j < end) {
                const stop = Math.min(end, j+8);
                while (j < stop) put(ids[j++], full);
                put(split+ids[j-1], state);
            }
        } else {
            while (j < end) put(ids[j++], full);
        }
    }
    return [gib, total*512, failed];
}
let rows = [], stop = upper;
for (let gib = 1; gib <= stop; gib++) {
    const p = simulate(gib);
    rows.push(p);
    if (!p[2] && p[1] >= goal) stop = Math.min(stop, gib + window);
}
const extra = targets.filter(g => g > rows.length).map(simulate);
process.stdout.write(JSON.stringify({rows, extra}));
