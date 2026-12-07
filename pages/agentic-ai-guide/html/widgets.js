/* widgets.js - interactive widgets for the study guide.
 * Vanilla JS, no libraries, no network; works from file://.
 * Usage: <div class="widget" data-w="NAME"></div> anywhere in a page that loads this file.
 * All computation lives in pure functions on window.WidgetMath (also module.exports in node).
 */
(function (root) {
  'use strict';

  /* ===================================================================== */
  /*  PURE MATH (no DOM)                                                    */
  /* ===================================================================== */
  var M = {};

  M.sum = function (a) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i]; return s; };
  M.clamp = function (x, lo, hi) { return x < lo ? lo : (x > hi ? hi : x); };

  /** Round half to even (matches numpy.round / torch.round). */
  M.roundHalfEven = function (x) {
    var r = Math.round(x);
    if (Math.abs(x % 1) === 0.5 && r % 2 !== 0) r -= 1; // Math.round rounds .5 up; fix to even
    return r;
  };

  /** Softmax of logits / T, numerically stable. */
  M.softmax = function (logits, T) {
    T = T == null ? 1 : T;
    var z = logits.map(function (l) { return l / T; });
    var m = Math.max.apply(null, z);
    var e = z.map(function (v) { return Math.exp(v - m); });
    var s = M.sum(e);
    return e.map(function (v) { return v / s; });
  };

  /** Shannon entropy; base 2 gives bits, Math.E gives nats. Zero entries are skipped. */
  M.entropy = function (p, base) {
    base = base || 2;
    var h = 0;
    for (var i = 0; i < p.length; i++) if (p[i] > 0) h -= p[i] * Math.log(p[i]);
    return h / Math.log(base);
  };

  /** Indices sorted by descending value (stable for ties: lower index first). */
  M.argsortDesc = function (a) {
    return a.map(function (v, i) { return i; }).sort(function (i, j) { return a[j] - a[i] || i - j; });
  };

  /** Boolean mask keeping the k largest entries. */
  M.topKMask = function (p, k) {
    var order = M.argsortDesc(p), keep = p.map(function () { return false; });
    for (var i = 0; i < Math.min(k, p.length); i++) keep[order[i]] = true;
    return keep;
  };

  /** Renormalise p over a mask (entries outside the mask become 0). */
  M.renormalize = function (p, mask) {
    var s = 0, i;
    for (i = 0; i < p.length; i++) if (mask[i]) s += p[i];
    return p.map(function (v, j) { return mask[j] ? v / s : 0; });
  };

  /** Nucleus (top-p) mask: smallest prefix of the sorted distribution whose mass reaches topP.
   *  Always keeps at least one token. */
  M.topPMask = function (p, topP) {
    var order = M.argsortDesc(p), keep = p.map(function () { return false; }), cum = 0;
    for (var i = 0; i < order.length; i++) {
      if (p[order[i]] <= 0) break;
      keep[order[i]] = true;
      cum += p[order[i]];
      if (cum >= topP - 1e-12) break;
    }
    return keep;
  };

  /** Full decoding filter: temperature, then top-k, then top-p on the renormalised top-k set
   *  (the order used by Hugging Face generate). */
  M.sampleFilter = function (logits, T, k, topP) {
    var probs = M.softmax(logits, T);
    var keepK = M.topKMask(probs, k);
    var afterK = M.renormalize(probs, keepK);
    var keepP = M.topPMask(afterK, topP);
    var keep = keepK.map(function (v, i) { return v && keepP[i]; });
    var final = M.renormalize(probs, keep);
    return { probs: probs, keepK: keepK, afterK: afterK, keep: keep, final: final,
      hBefore: M.entropy(probs, 2), hAfter: M.entropy(final, 2) };
  };

  M.dot = function (a, b) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

  /** Scaled dot-product attention.
   *  opts.dk: key dimension used for the sqrt(d_k) divisor.
   *  opts.tile: each 2-d vector is repeated `tile` times to simulate a high-dimensional case,
   *             so the raw dot product is tile * (2-d dot).
   *  opts.scale: divide by sqrt(dk) when true. */
  M.attention = function (Q, K, V, opts) {
    opts = opts || {};
    var dk = opts.dk || Q[0].length, tile = opts.tile || 1, scale = opts.scale !== false;
    var raw = Q.map(function (q) { return K.map(function (k) { return tile * M.dot(q, k); }); });
    var scores = raw.map(function (row) { return row.map(function (v) { return scale ? v / Math.sqrt(dk) : v; }); });
    var weights = scores.map(function (row) { return M.softmax(row, 1); });
    var out = weights.map(function (w) {
      return V[0].map(function (_, c) { var s = 0; for (var j = 0; j < V.length; j++) s += w[j] * V[j][c]; return s; });
    });
    return { raw: raw, scores: scores, weights: weights, out: out };
  };

  /** Seeded PRNG (mulberry32): returns a function giving uniform [0,1). */
  M.mulberry32 = function (seed) {
    var a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      var t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  };

  /** BERT masking: select round(rate*n) positions; each selected one becomes [MASK] (80%),
   *  a random vocabulary token (10%) or stays unchanged (10%). */
  M.mlmCorrupt = function (tokens, vocab, rng, rate) {
    rate = rate == null ? 0.15 : rate;
    var n = tokens.length, nSel = Math.max(1, Math.round(rate * n));
    var idx = tokens.map(function (_, i) { return i; });
    for (var i = n - 1; i > 0; i--) { var j = Math.floor(rng() * (i + 1)); var t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
    var sel = {}; idx.slice(0, nSel).forEach(function (i) { sel[i] = true; });
    return tokens.map(function (tok, i) {
      if (!sel[i]) return { orig: tok, out: tok, selected: false, kind: 'none' };
      var u = rng();
      if (u < 0.8) return { orig: tok, out: '[MASK]', selected: true, kind: 'mask' };
      if (u < 0.9) return { orig: tok, out: vocab[Math.floor(rng() * vocab.length)], selected: true, kind: 'random' };
      return { orig: tok, out: tok, selected: true, kind: 'keep' };
    });
  };

  /** LoRA parameter counts for a d x k weight with rank r. */
  M.loraCounts = function (d, k, r, layers, mats) {
    layers = layers || 1; mats = mats || 1;
    var full = d * k, lora = r * (d + k);
    return { full: full, lora: lora, pct: 100 * lora / full, ratio: full / lora,
      totalFull: full * layers * mats, totalLora: lora * layers * mats, nMatrices: layers * mats };
  };

  /** Quantize a vector. mode 'absmax': s = (2^(b-1)-1)/max|x|, q = round(s x), xhat = q/s.
   *  mode 'zeropoint': s = (2^b-1)/(max-min), z = round(-s*min) - 2^(b-1),
   *  q = clamp(round(s x + z), -2^(b-1), 2^(b-1)-1), xhat = (q - z)/s.
   *  s is in codes per unit (the chapter's "multiply" convention); step = 1/s. */
  M.quantize = function (xs, bits, mode) {
    var s, z = 0, qmin, qmax, i, pre = [];
    if (mode === 'zeropoint') {
      var lo = Math.min.apply(null, xs), hi = Math.max.apply(null, xs);
      qmin = -Math.pow(2, bits - 1); qmax = Math.pow(2, bits - 1) - 1;
      s = hi > lo ? (Math.pow(2, bits) - 1) / (hi - lo) : 1;
      z = M.roundHalfEven(-s * lo) + qmin;
    } else {
      var a = Math.max.apply(null, xs.map(Math.abs));
      qmax = Math.pow(2, bits - 1) - 1; qmin = -qmax;
      s = a > 0 ? qmax / a : 1;
    }
    var q = [], deq = [], err = [], sq = [];
    for (i = 0; i < xs.length; i++) {
      pre.push(s * xs[i] + z);
      var qi = M.clamp(M.roundHalfEven(s * xs[i] + z), qmin, qmax);
      q.push(qi);
      var d = (qi - z) / s;
      deq.push(d); err.push(xs[i] - d); sq.push((xs[i] - d) * (xs[i] - d));
    }
    return { s: s, z: z, step: 1 / s, qmin: qmin, qmax: qmax, pre: pre, q: q, deq: deq, err: err, sqerr: sq,
      mse: M.sum(sq) / xs.length, distinct: Object.keys(q.reduce(function (o, v) { o[v] = 1; return o; }, {})).length };
  };

  /* ---- KL divergence between a two-mode mixture and a Gaussian ---- */
  M.logNormal = function (x, mu, sigma) {
    var z = (x - mu) / sigma;
    return -0.5 * z * z - Math.log(sigma) - 0.5 * Math.log(2 * Math.PI);
  };
  M.KL_TARGET = [{ w: 0.7, mu: 2, sigma: 1 }, { w: 0.3, mu: 9, sigma: 1.5 }];
  M.logMixture = function (x, comps) {
    comps = comps || M.KL_TARGET;
    var ls = comps.map(function (c) { return Math.log(c.w) + M.logNormal(x, c.mu, c.sigma); });
    var m = Math.max.apply(null, ls);
    return m + Math.log(M.sum(ls.map(function (l) { return Math.exp(l - m); })));
  };
  M.klGrid = function (lo, hi, dx) {
    var xs = []; for (var x = lo; x <= hi + 1e-9; x += dx) xs.push(x);
    return { xs: xs, dx: dx, logp: xs.map(function (x) { return M.logMixture(x); }) };
  };
  M._defaultGrid = null;
  M.defaultKLGrid = function () { return M._defaultGrid || (M._defaultGrid = M.klGrid(-15, 25, 0.01)); };
  /** Forward KL(p || q) = integral p log(p/q), Riemann sum on a grid. */
  M.klForward = function (mu, sigma, grid) {
    grid = grid || M.defaultKLGrid();
    var s = 0;
    for (var i = 0; i < grid.xs.length; i++) {
      var lp = grid.logp[i], lq = M.logNormal(grid.xs[i], mu, sigma);
      s += Math.exp(lp) * (lp - lq);
    }
    return s * grid.dx;
  };
  /** Reverse KL(q || p) = integral q log(q/p). */
  M.klReverse = function (mu, sigma, grid) {
    grid = grid || M.defaultKLGrid();
    var s = 0;
    for (var i = 0; i < grid.xs.length; i++) {
      var lp = grid.logp[i], lq = M.logNormal(grid.xs[i], mu, sigma);
      s += Math.exp(lq) * (lq - lp);
    }
    return s * grid.dx;
  };
  /** Numerical minimiser over (mu, sigma): coarse grid search then coordinate refinement. */
  M.klMinimize = function (which) {
    var f = which === 'reverse' ? M.klReverse : M.klForward;
    var coarse = M.klGrid(-12, 22, 0.05), best = { mu: 0, sigma: 1, v: Infinity };
    for (var mu = -1; mu <= 12.0001; mu += 0.25)
      for (var sg = 0.4; sg <= 6.0001; sg += 0.1) {
        var v = f(mu, sg, coarse);
        if (v < best.v) best = { mu: mu, sigma: sg, v: v };
      }
    var fine = M.defaultKLGrid(), step = 0.1, cur = { mu: best.mu, sigma: best.sigma, v: f(best.mu, best.sigma, fine) };
    while (step > 1e-4) {
      var improved = false;
      [[step, 0], [-step, 0], [0, step], [0, -step]].forEach(function (d) {
        var m2 = cur.mu + d[0], s2 = cur.sigma + d[1];
        if (s2 <= 0.05) return;
        var v2 = f(m2, s2, fine);
        if (v2 < cur.v) { cur = { mu: m2, sigma: s2, v: v2 }; improved = true; }
      });
      if (!improved) step /= 2;
    }
    return cur;
  };

  /* ---- GRPO ---- */
  M.mean = function (a) { return M.sum(a) / a.length; };
  M.std = function (a, sample) {
    var m = M.mean(a), s = 0;
    for (var i = 0; i < a.length; i++) s += (a[i] - m) * (a[i] - m);
    var den = sample ? a.length - 1 : a.length;
    return den > 0 ? Math.sqrt(s / den) : 0;
  };
  /** Group-relative advantages A_i = (r_i - mean) / std. If std == 0 every advantage is 0. */
  M.grpoAdvantages = function (rewards, sample) {
    var m = M.mean(rewards), sd = M.std(rewards, sample);
    return { mean: m, std: sd, adv: rewards.map(function (r) { return sd > 1e-12 ? (r - m) / sd : 0; }) };
  };
  /** PPO/GRPO clipped surrogate term min(ratio*A, clip(ratio, 1-eps, 1+eps)*A). */
  M.clipTerm = function (ratio, A, eps) {
    var c = M.clamp(ratio, 1 - eps, 1 + eps);
    return Math.min(ratio * A, c * A);
  };
  /** Probability that all G rollouts get the same binary reward. */
  M.zeroSignal = function (p, G) { return Math.pow(p, G) + Math.pow(1 - p, G); };

  /* ---- pass@k and majority vote ---- */
  M.comb = function (n, k) {
    if (k < 0 || k > n) return 0;
    k = Math.min(k, n - k);
    var r = 1;
    for (var i = 1; i <= k; i++) r = r * (n - k + i) / i;
    return r;
  };
  /** Unbiased pass@k = 1 - C(n-c, k) / C(n, k), computed as a stable product. */
  M.passAtK = function (n, c, k) {
    if (n - c < k) return 1;
    var prod = 1;
    for (var i = n - c + 1; i <= n; i++) prod *= 1 - k / i;
    return 1 - prod;
  };
  M.binomPmf = function (k, j, p) { return M.comb(k, j) * Math.pow(p, j) * Math.pow(1 - p, k - j); };
  /** Majority vote over k samples, each correct with probability p, under the worst-case
   *  assumption that all wrong answers agree. Ties are broken by a fair coin. */
  M.majorityVote = function (k, p) {
    var s = 0;
    for (var j = 0; j <= k; j++) {
      if (2 * j > k) s += M.binomPmf(k, j, p);
      else if (2 * j === k) s += 0.5 * M.binomPmf(k, j, p);
    }
    return s;
  };

  /* ---- GEPA Pareto selection (Algorithm 2) ---- */
  M.dominates = function (a, b) {
    var strict = false;
    for (var t = 0; t < a.length; t++) { if (a[t] < b[t]) return false; if (a[t] > b[t]) strict = true; }
    return strict;
  };
  /** S: candidates x tasks. Returns per-task best sets, the candidate set C (best on >= 1 task),
   *  dominated candidates removed, win counts f, sampling probabilities f / sum f, and means. */
  M.paretoSelect = function (S) {
    var nC = S.length, nT = S[0].length, t, i;
    var best = [], inC = S.map(function () { return false; });
    for (t = 0; t < nT; t++) {
      var mx = -Infinity;
      for (i = 0; i < nC; i++) mx = Math.max(mx, S[i][t]);
      var set = [];
      for (i = 0; i < nC; i++) if (S[i][t] === mx) { set.push(i); inC[i] = true; }
      best.push(set);
    }
    var dominatedBy = S.map(function () { return -1; });
    for (i = 0; i < nC; i++) {
      if (!inC[i]) continue;
      for (var j = 0; j < nC; j++) if (j !== i && inC[j] && M.dominates(S[j], S[i])) { dominatedBy[i] = j; break; }
    }
    var kept = inC.map(function (v, i2) { return v && dominatedBy[i2] < 0; });
    var f = S.map(function () { return 0; });
    best.forEach(function (set) { set.forEach(function (i2) { if (kept[i2]) f[i2]++; }); });
    var F = M.sum(f);
    return { best: best, inC: inC, dominatedBy: dominatedBy, kept: kept, f: f,
      probs: f.map(function (v) { return F > 0 ? v / F : 0; }),
      means: S.map(function (row) { return M.mean(row); }) };
  };

  /* ---- DGM parent selection ---- */
  /** agents: [{score, children}]. Agents with score >= 1 are not eligible. */
  M.dgmSelect = function (agents, lambda, alpha0) {
    var rows = agents.map(function (a) {
      var eligible = a.score < 1;
      var s = 1 / (1 + Math.exp(-lambda * (a.score - alpha0)));
      var h = 1 / (1 + a.children);
      return { s: s, h: h, w: eligible ? s * h : 0, eligible: eligible };
    });
    var W = M.sum(rows.map(function (r) { return r.w; }));
    rows.forEach(function (r) { r.p = W > 0 ? r.w / W : 0; });
    return rows;
  };

  /* ---- s3 credit dilution ---- */
  M.teamCredit = function (N, p) {
    var others = Math.pow(1 - p, N - 1);
    return { othersFail: others, influence: others, decisive: p * others,
      teamSuccess: 1 - Math.pow(1 - p, N), soloDecisive: p };
  };

  /* ---- token F1 / exact match ---- */
  M.tokenize = function (s) { return String(s).toLowerCase().split(/\s+/).filter(function (t) { return t.length > 0; }); };
  M.tokenF1 = function (pred, ref) {
    var P = M.tokenize(pred), R = M.tokenize(ref);
    var counts = {}, i;
    R.forEach(function (t) { counts[t] = (counts[t] || 0) + 1; });
    var predMatched = P.map(function (t) { if (counts[t] > 0) { counts[t]--; return true; } return false; });
    var common = predMatched.filter(Boolean).length;
    var counts2 = {};
    P.forEach(function (t) { counts2[t] = (counts2[t] || 0) + 1; });
    var refMatched = R.map(function (t) { if (counts2[t] > 0) { counts2[t]--; return true; } return false; });
    var em = P.join(' ') === R.join(' ') ? 1 : 0;
    var precision, recall, f1;
    if (P.length === 0 || R.length === 0) { precision = recall = f1 = em; }
    else if (common === 0) { precision = recall = f1 = 0; }
    else { precision = common / P.length; recall = common / R.length; f1 = 2 * precision * recall / (precision + recall); }
    return { pred: P, ref: R, common: common, precision: precision, recall: recall, f1: f1, em: em,
      predMatched: predMatched, refMatched: refMatched };
  };

  /* ---- Transformer learning-rate schedule ---- */
  M.lrate = function (step, dModel, warmup) {
    if (step <= 0) return 0;
    return Math.pow(dModel, -0.5) * Math.min(Math.pow(step, -0.5), step * Math.pow(warmup, -1.5));
  };
  M.lrPeak = function (dModel, warmup) { return { step: warmup, value: M.lrate(warmup, dModel, warmup) }; };

  /* ---- memory calculator ---- */
  /** o: {paramsB, bytesPerParam, optimizer: 'none'|'sgd'|'adam', master: bool,
   *      layers, kvHeads, headDim, seqLen, batch, kvBytes}. Bytes; GB = 1e9 bytes. */
  M.memCalc = function (o) {
    var P = o.paramsB * 1e9, weights = P * o.bytesPerParam, grads = 0, optim = 0, master = 0;
    if (o.optimizer === 'sgd' || o.optimizer === 'adam') grads = P * o.bytesPerParam;
    if (o.optimizer === 'adam') { optim = P * 8; if (o.master) master = P * 4; }
    var kv = 2 * o.layers * o.kvHeads * o.headDim * o.seqLen * o.batch * o.kvBytes;
    var training = grads + optim + master;
    return { weights: weights, grads: grads, optim: optim, master: master, training: training, kv: kv,
      kvPerToken: 2 * o.layers * o.kvHeads * o.headDim * o.kvBytes,
      total: weights + training + kv, bytesPerParamTrain: P > 0 ? (weights + training) / P : 0 };
  };

  root.WidgetMath = M;
  if (typeof module !== 'undefined' && module.exports) module.exports = M;
  if (typeof document === 'undefined') return; // node: math only

  /* ===================================================================== */
  /*  DOM HELPERS                                                           */
  /* ===================================================================== */
  var CSS = [
    '.wj{background:#fbfbfd;border:1px solid #d9dce3;border-radius:12px;padding:14px 16px;margin:18px 0;',
    'font:14.5px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:#1f2430;max-width:900px;box-sizing:border-box;overflow-x:auto}',
    '.wj *{box-sizing:border-box}',
    '.wj .wj-title{font-weight:700;font-size:16px;margin:0 0 2px}',
    '.wj .wj-what{color:#4a5160;margin:0 0 10px;font-size:14px}',
    '.wj .wj-ctrls{display:flex;flex-wrap:wrap;gap:8px 18px;align-items:center;margin:6px 0 10px}',
    '.wj label.wj-l{display:flex;align-items:center;gap:6px;font-size:14px;white-space:nowrap}',
    '.wj input[type=range]{width:130px;accent-color:#3b5bdb}',
    '.wj input[type=number],.wj input[type=text],.wj select{font:inherit;font-size:14px;padding:2px 5px;border:1px solid #c3c8d2;border-radius:6px;background:#fff;color:#1f2430}',
    '.wj input[type=number]{width:70px}',
    '.wj input[type=text]{width:100%;max-width:520px}',
    '.wj button{font:inherit;font-size:13.5px;padding:3px 10px;border:1px solid #3b5bdb;background:#eef2ff;color:#24399a;border-radius:6px;cursor:pointer}',
    '.wj button:hover{background:#dbe4ff}',
    '.wj .wj-v{font-variant-numeric:tabular-nums;font-weight:600;min-width:3.2em;display:inline-block}',
    '.wj .wj-out{background:#fff;border:1px solid #e3e6ec;border-radius:8px;padding:8px 10px;margin:8px 0}',
    '.wj table{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:13.5px;margin:4px 0}',
    '.wj th,.wj td{border-bottom:1px solid #eceef2;padding:3px 7px;text-align:right}',
    '.wj th{font-weight:600;color:#4a5160;background:#f4f5f8}',
    '.wj td:first-child,.wj th:first-child{text-align:left}',
    '.wj .wj-note{background:#fff8e1;border-left:4px solid #f0b429;padding:6px 10px;border-radius:4px;margin-top:10px;font-size:14px}',
    '.wj .wj-bar{display:flex;align-items:center;gap:8px;margin:3px 0;font-size:13.5px}',
    '.wj .wj-bar .wj-bl{width:8.5em;flex:none;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}',
    '.wj .wj-bar .wj-bt{flex:1;background:#eef0f4;border-radius:4px;height:16px;position:relative;min-width:60px}',
    '.wj .wj-bar .wj-bf{height:100%;border-radius:4px;background:#4c6ef5}',
    '.wj .wj-bar .wj-bn{width:6.5em;flex:none;text-align:right;font-variant-numeric:tabular-nums}',
    '.wj .wj-big{font-size:18px;font-weight:700;font-variant-numeric:tabular-nums}',
    '.wj .wj-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px}',
    '.wj .wj-stat{background:#fff;border:1px solid #e3e6ec;border-radius:8px;padding:6px 10px}',
    '.wj .wj-stat .wj-sl{font-size:12.5px;color:#5b6270}',
    '.wj .wj-chip{display:inline-block;padding:1px 6px;margin:2px;border-radius:5px;border:1px solid #d0d4dc;background:#fff;font-size:13.5px}',
    '.wj .wj-chip.mask{background:#ffe3e3;border-color:#fa5252}',
    '.wj .wj-chip.random{background:#fff3bf;border-color:#f59f00}',
    '.wj .wj-chip.keep{background:#d3f9d8;border-color:#40c057}',
    '.wj .wj-chip.hit{background:#d3f9d8;border-color:#40c057}',
    '.wj .wj-chip.miss{background:#ffe3e3;border-color:#fa5252}',
    '.wj .wj-chip.sel{outline:2px solid #3b5bdb}',
    '.wj svg{width:100%;height:auto;display:block}',
    '.wj .wj-sub{font-weight:600;margin:8px 0 2px;font-size:14px}',
    '.wj .wj-cells{display:flex;flex-wrap:wrap;gap:6px}',
    '.wj .wj-cell{display:flex;flex-direction:column;align-items:center;gap:2px;border:1px solid #e3e6ec;border-radius:6px;padding:4px;background:#fff}',
    '.wj .wj-cell input[type=number]{width:58px}',
    '.wj .wj-muted{color:#6b7280}',
    '.wj .wj-err{color:#c92a2a}',
    '@media (max-width:480px){.wj{padding:10px}.wj input[type=range]{width:100px}.wj .wj-bar .wj-bl{width:6em}}'
  ].join('\n');

  function injectCSS() {
    if (document.getElementById('wj-style')) return;
    var st = document.createElement('style'); st.id = 'wj-style'; st.textContent = CSS;
    document.head.appendChild(st);
  }
  function esc(s) { return String(s).replace(/[&<>"']/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]; }); }
  function el(tag, attrs, html) {
    var e = document.createElement(tag);
    if (attrs) for (var k in attrs) { if (k === 'class') e.className = attrs[k]; else e.setAttribute(k, attrs[k]); }
    if (html != null) e.innerHTML = html;
    return e;
  }
  function fx(x, d) { if (!isFinite(x)) return String(x); d = d == null ? 3 : d; var v = Number(x).toFixed(d); return v === '-' + (0).toFixed(d) ? (0).toFixed(d) : v; }
  function sig(x, n) {
    n = n || 4;
    if (x === 0) return '0';
    if (!isFinite(x)) return String(x);
    var a = Math.abs(x);
    if (a >= 1e6 || a < 1e-3) return x.toExponential(n - 1);
    return String(Number(x.toPrecision(n)));
  }
  function pct(x, d) { return fx(100 * x, d == null ? 1 : d) + '%'; }
  function int(x) { return Math.round(x).toLocaleString('en-US'); }
  function gb(bytes) { return fx(bytes / 1e9, 2) + ' GB'; }

  /** Build the card skeleton; returns {ctrls, out, note}. */
  function card(host, title, what) {
    host.innerHTML = '';
    var w = el('div', { class: 'wj' });
    w.appendChild(el('div', { class: 'wj-title' }, esc(title)));
    w.appendChild(el('div', { class: 'wj-what' }, what));
    var ctrls = el('div', { class: 'wj-ctrls' }), out = el('div'), note = el('div', { class: 'wj-note' });
    w.appendChild(ctrls); w.appendChild(out); w.appendChild(note);
    host.appendChild(w);
    return { root: w, ctrls: ctrls, out: out, note: note };
  }
  function setNote(c, html) { c.note.innerHTML = '<b>What to notice:</b> ' + html; }

  /** Range slider with live value label. */
  function slider(parent, label, min, max, step, value, onInput, fmtFn) {
    var lab = el('label', { class: 'wj-l' });
    lab.appendChild(document.createTextNode(label + ' '));
    var inp = el('input', { type: 'range', min: min, max: max, step: step });
    inp.value = value;
    var v = el('span', { class: 'wj-v' });
    var show = function () { v.textContent = fmtFn ? fmtFn(+inp.value) : inp.value; };
    show();
    inp.addEventListener('input', function () { show(); onInput(); });
    lab.appendChild(inp); lab.appendChild(v); parent.appendChild(lab);
    return { input: inp, get: function () { return +inp.value; }, set: function (x) { inp.value = x; show(); }, setMax: function (m) { inp.max = m; if (+inp.value > m) inp.value = m; show(); }, refresh: show };
  }
  function numInput(parent, label, value, step, onInput, attrs) {
    var lab = el('label', { class: 'wj-l' });
    if (label) lab.appendChild(document.createTextNode(label + ' '));
    var inp = el('input', { type: 'number', step: step || 'any' });
    if (attrs) for (var k in attrs) inp.setAttribute(k, attrs[k]);
    inp.value = value;
    inp.addEventListener('input', onInput);
    lab.appendChild(inp); parent.appendChild(lab);
    return { input: inp, get: function () { var v = parseFloat(inp.value); return isFinite(v) ? v : 0; }, set: function (x) { inp.value = x; } };
  }
  function select(parent, label, options, value, onInput) {
    var lab = el('label', { class: 'wj-l' });
    lab.appendChild(document.createTextNode(label + ' '));
    var s = el('select');
    options.forEach(function (o) { var op = el('option', { value: o[0] }, esc(o[1])); s.appendChild(op); });
    s.value = value;
    s.addEventListener('change', onInput);
    lab.appendChild(s); parent.appendChild(lab);
    return { input: s, get: function () { return s.value; } };
  }
  function button(parent, text, onClick) { var b = el('button', { type: 'button' }, esc(text)); b.addEventListener('click', onClick); parent.appendChild(b); return b; }
  function checkbox(parent, label, checked, onInput) {
    var lab = el('label', { class: 'wj-l' }), inp = el('input', { type: 'checkbox' });
    inp.checked = checked; inp.addEventListener('change', onInput);
    lab.appendChild(inp); lab.appendChild(document.createTextNode(' ' + label)); parent.appendChild(lab);
    return { input: inp, get: function () { return inp.checked; } };
  }

  /** CSS bars: items [{label, value, max, color, text}] -> html string */
  function bars(items, max) {
    max = max || Math.max.apply(null, items.map(function (i) { return i.value; })) || 1;
    return items.map(function (it) {
      var w = Math.max(0, Math.min(100, 100 * it.value / max));
      return '<div class="wj-bar"><span class="wj-bl" title="' + esc(it.label) + '">' + esc(it.label) + '</span><span class="wj-bt"><span class="wj-bf" style="display:block;width:' + w + '%;' + (it.value > 0 && w < 0.6 ? 'min-width:2px;' : '') + 'background:' + (it.color || '#4c6ef5') + '"></span></span><span class="wj-bn">' + (it.text != null ? it.text : sig(it.value)) + '</span></div>';
    }).join('');
  }

  /** Inline SVG line chart. opts: {w,h,xmin,xmax,ymin,ymax,series:[{pts:[[x,y]],color,dash,width,label}],
   *  points:[{x,y,color,label,r}], vlines:[{x,color,label}], xlabel, ylabel, xticks, yticks, yfmt, xfmt} */
  function lineChart(o) {
    var W = o.w || 640, H = o.h || 240, L = 56, R = 14, T = 14, B = 40;
    var pw = W - L - R, ph = H - T - B;
    var X = function (x) { return L + (x - o.xmin) / (o.xmax - o.xmin) * pw; };
    var Y = function (y) { return T + ph - (y - o.ymin) / (o.ymax - o.ymin) * ph; };
    var s = '<svg viewBox="0 0 ' + W + ' ' + H + '" xmlns="http://www.w3.org/2000/svg" font-family="system-ui,sans-serif" font-size="13" role="img">';
    s += '<rect x="' + L + '" y="' + T + '" width="' + pw + '" height="' + ph + '" fill="#fff" stroke="#d9dce3"/>';
    var xt = o.xticks || 5, yt = o.yticks || 4, i;
    var xf = o.xfmt || function (v) { return sig(v, 3); }, yf = o.yfmt || function (v) { return sig(v, 3); };
    for (i = 0; i <= xt; i++) {
      var xv = o.xmin + (o.xmax - o.xmin) * i / xt;
      s += '<line x1="' + X(xv) + '" x2="' + X(xv) + '" y1="' + T + '" y2="' + (T + ph) + '" stroke="#f0f1f4"/>';
      s += '<text x="' + X(xv) + '" y="' + (T + ph + 16) + '" text-anchor="middle" fill="#4a5160">' + esc(xf(xv)) + '</text>';
    }
    for (i = 0; i <= yt; i++) {
      var yv = o.ymin + (o.ymax - o.ymin) * i / yt;
      s += '<line x1="' + L + '" x2="' + (L + pw) + '" y1="' + Y(yv) + '" y2="' + Y(yv) + '" stroke="#f0f1f4"/>';
      s += '<text x="' + (L - 6) + '" y="' + (Y(yv) + 4) + '" text-anchor="end" fill="#4a5160">' + esc(yf(yv)) + '</text>';
    }
    if (o.xlabel) s += '<text x="' + (L + pw / 2) + '" y="' + (H - 4) + '" text-anchor="middle" fill="#1f2430">' + esc(o.xlabel) + '</text>';
    if (o.ylabel) s += '<text x="13" y="' + (T + ph / 2) + '" text-anchor="middle" fill="#1f2430" transform="rotate(-90 13 ' + (T + ph / 2) + ')">' + esc(o.ylabel) + '</text>';
    (o.vlines || []).forEach(function (v) {
      s += '<line x1="' + X(v.x) + '" x2="' + X(v.x) + '" y1="' + T + '" y2="' + (T + ph) + '" stroke="' + (v.color || '#888') + '" stroke-dasharray="4 3"/>';
      if (v.label) s += '<text x="' + (X(v.x) + 4) + '" y="' + (T + 14) + '" fill="' + (v.color || '#555') + '">' + esc(v.label) + '</text>';
    });
    s += '<clipPath id="wjc' + (lineChart.n = (lineChart.n || 0) + 1) + '"><rect x="' + L + '" y="' + T + '" width="' + pw + '" height="' + ph + '"/></clipPath><g clip-path="url(#wjc' + lineChart.n + ')">';
    (o.series || []).forEach(function (se) {
      var d = se.pts.map(function (p, j) { return (j ? 'L' : 'M') + X(p[0]).toFixed(1) + ' ' + Y(M.clamp(p[1], o.ymin - (o.ymax - o.ymin), o.ymax + (o.ymax - o.ymin))).toFixed(1); }).join('');
      s += '<path d="' + d + '" fill="none" stroke="' + se.color + '" stroke-width="' + (se.width || 2.2) + '"' + (se.dash ? ' stroke-dasharray="' + se.dash + '"' : '') + '/>';
    });
    s += '</g>';
    (o.points || []).forEach(function (p) {
      s += '<circle cx="' + X(p.x) + '" cy="' + Y(p.y) + '" r="' + (p.r || 5) + '" fill="' + (p.color || '#e8590c') + '" stroke="#fff" stroke-width="1.5"/>';
      if (p.label) {
        var anchor = X(p.x) > L + pw * 0.7 ? 'end' : 'start', dx = anchor === 'end' ? -8 : 8;
        s += '<text x="' + (X(p.x) + dx) + '" y="' + (Math.max(T + 12, Y(p.y) - 8)) + '" text-anchor="' + anchor + '" fill="' + (p.color || '#e8590c') + '" font-weight="600">' + esc(p.label) + '</text>';
      }
    });
    var lx = L + 8, ly = T + 16;
    (o.series || []).forEach(function (se) {
      if (!se.label) return;
      s += '<line x1="' + lx + '" x2="' + (lx + 18) + '" y1="' + (ly - 4) + '" y2="' + (ly - 4) + '" stroke="' + se.color + '" stroke-width="2.5"' + (se.dash ? ' stroke-dasharray="' + se.dash + '"' : '') + '/>';
      s += '<text x="' + (lx + 24) + '" y="' + ly + '" fill="#1f2430">' + esc(se.label) + '</text>';
      ly += 17;
    });
    return s + '</svg>';
  }

  function matrixTable(rowNames, colNames, mat, fmtFn, cellStyle) {
    var h = '<table><tr><th></th>' + colNames.map(function (c) { return '<th>' + esc(c) + '</th>'; }).join('') + '</tr>';
    mat.forEach(function (row, i) {
      h += '<tr><td><b>' + esc(rowNames[i]) + '</b></td>' + row.map(function (v, j) { return '<td' + (cellStyle ? ' style="' + cellStyle(v, i, j) + '"' : '') + '>' + fmtFn(v) + '</td>'; }).join('') + '</tr>';
    });
    return h + '</table>';
  }

  /* ===================================================================== */
  /*  WIDGETS                                                               */
  /* ===================================================================== */
  var W = {};

  /* 1. softmax-temp */
  W['softmax-temp'] = function (host) {
    var c = card(host, 'Temperature, top-k and top-p (nucleus) sampling',
      'How five token scores (logits) become probabilities, and how temperature, top-k and top-p reshape and cut that list before sampling.');
    var toks = ['the', 'a', 'cat', 'dog', 'sat'], def = [2.0, 1.0, 0.5, 0.2, -1.0];
    var row = el('div', { class: 'wj-ctrls' }); c.ctrls.appendChild(row);
    row.appendChild(el('span', { class: 'wj-muted' }, 'logits:'));
    var L = toks.map(function (t, i) { return numInput(row, t, def[i], 0.1, upd); });
    var T = slider(c.ctrls, 'temperature T', 0.1, 3, 0.05, 1, upd, function (v) { return fx(v, 2); });
    var K = slider(c.ctrls, 'top-k', 1, 5, 1, 5, upd);
    var P = slider(c.ctrls, 'top-p', 0.1, 1, 0.01, 1, upd, function (v) { return fx(v, 2); });
    function upd() {
      var logits = L.map(function (x) { return x.get(); });
      var r = M.sampleFilter(logits, T.get(), K.get(), P.get());
      var order = M.argsortDesc(r.probs);
      var tbl = '<table><tr><th>token</th><th>logit</th><th>logit / T</th><th>p (after T)</th><th>kept?</th><th>final p</th></tr>';
      order.forEach(function (i) {
        tbl += '<tr><td>' + esc(toks[i]) + '</td><td>' + fx(logits[i], 2) + '</td><td>' + fx(logits[i] / T.get(), 2) + '</td><td>' + fx(r.probs[i], 4) + '</td><td>' + (r.keep[i] ? 'yes' : (r.keepK[i] ? 'cut by top-p' : 'cut by top-k')) + '</td><td>' + fx(r.final[i], 4) + '</td></tr>';
      });
      tbl += '</table>';
      var before = bars(order.map(function (i) { return { label: toks[i], value: r.probs[i], text: pct(r.probs[i]), color: '#adb5bd' }; }), 1);
      var after = bars(order.map(function (i) { return { label: toks[i], value: r.final[i], text: pct(r.final[i]), color: r.keep[i] ? '#4c6ef5' : '#dee2e6' }; }), 1);
      var kept = order.filter(function (i) { return r.keep[i]; }).map(function (i) { return toks[i]; });
      c.out.innerHTML = '<div class="wj-out"><div class="wj-sub">Before truncation (softmax of logits / T)</div>' + before +
        '<div class="wj-sub">After top-k then top-p, renormalised</div>' + after + '</div>' +
        '<div class="wj-grid"><div class="wj-stat"><div class="wj-sl">kept set</div><b>{' + esc(kept.join(', ')) + '}</b> (' + kept.length + ' of 5)</div>' +
        '<div class="wj-stat"><div class="wj-sl">entropy before</div><span class="wj-big">' + fx(r.hBefore, 3) + '</span> bits</div>' +
        '<div class="wj-stat"><div class="wj-sl">entropy after</div><span class="wj-big">' + fx(r.hAfter, 3) + '</span> bits</div>' +
        '<div class="wj-stat"><div class="wj-sl">max possible (5 tokens)</div>' + fx(Math.log2(5), 3) + ' bits</div></div>' + tbl;
      var t = T.get(), msg;
      if (t < 0.5) msg = 'At T = ' + fx(t, 2) + ' the distribution is nearly greedy: the top token holds ' + pct(r.probs[order[0]]) + '. Dividing by a small T stretches the gaps between logits.';
      else if (t > 1.5) msg = 'At T = ' + fx(t, 2) + ' the distribution flattens (entropy ' + fx(r.hBefore, 2) + ' of max ' + fx(Math.log2(5), 2) + ' bits), so rare tokens get real chances. Top-k / top-p then cut the tail.';
      else msg = 'Temperature changes the shape; top-k and top-p only remove tokens and renormalise the rest. Here ' + kept.length + ' token(s) survive and the entropy drops from ' + fx(r.hBefore, 2) + ' to ' + fx(r.hAfter, 2) + ' bits.';
      setNote(c, msg);
    }
    upd();
  };

  /* 2. attention */
  W['attention'] = function (host) {
    var c = card(host, 'Scaled dot-product self-attention (3 tokens)',
      'Each token\'s query is compared with every key; softmax turns the scores into weights that mix the value vectors. Toggle the sqrt(d_k) scaling to see why it exists.');
    var toks = ['I', 'love', 'cats'];
    var Q0 = [[1, 0.5], [0.2, 1], [1, 1]], K0 = [[1, 0], [0, 1], [0.8, 0.8]], V0 = [[1, 0], [0, 1], [0.5, 0.5]];
    var tbl = el('table');
    tbl.innerHTML = '<tr><th>token</th><th>q1</th><th>q2</th><th>k1</th><th>k2</th><th>v1</th><th>v2</th></tr>';
    var inputs = toks.map(function (t, i) {
      var tr = el('tr'); tr.appendChild(el('td', null, '<b>' + t + '</b>'));
      var vals = Q0[i].concat(K0[i]).concat(V0[i]);
      var row = vals.map(function (v) {
        var td = el('td'), inp = el('input', { type: 'number', step: '0.1' }); inp.value = v; inp.style.width = '58px';
        inp.addEventListener('input', upd); td.appendChild(inp); tr.appendChild(td); return inp;
      });
      tbl.appendChild(tr); return row;
    });
    var wrap = el('div'); wrap.appendChild(tbl); c.ctrls.appendChild(wrap);
    var dk = select(c.ctrls, 'd_k', [['2', '2 (the actual 2-d vectors)'], ['64', '64 (simulated: each vector tiled 32 times)']], '2', upd);
    var sc = checkbox(c.ctrls, 'divide scores by sqrt(d_k)', true, upd);
    function upd() {
      var v = inputs.map(function (r) { return r.map(function (i) { var x = parseFloat(i.value); return isFinite(x) ? x : 0; }); });
      var Q = v.map(function (r) { return [r[0], r[1]]; }), K = v.map(function (r) { return [r[2], r[3]]; }), V = v.map(function (r) { return [r[4], r[5]]; });
      var d = +dk.get(), tile = d / 2;
      var a = M.attention(Q, K, V, { dk: d, tile: tile, scale: sc.get() });
      var heat = function (w) { return 'background:rgba(59,91,219,' + (0.08 + 0.82 * w).toFixed(3) + ');color:' + (w > 0.55 ? '#fff' : '#1f2430'); };
      var rowMax = a.weights.map(function (r) { return Math.max.apply(null, r); });
      c.out.innerHTML = '<div class="wj-out"><div class="wj-sub">1. Raw dot products q.k' + (tile > 1 ? ' (x' + tile + ' because each 2-d pattern is repeated ' + tile + ' times in 64-d)' : '') + '</div>' +
        matrixTable(toks.map(function (t) { return 'q(' + t + ')'; }), toks.map(function (t) { return 'k(' + t + ')'; }), a.raw, function (x) { return fx(x, 3); }) +
        '<div class="wj-sub">2. Scores = ' + (sc.get() ? 'q.k / sqrt(' + d + ') = q.k / ' + fx(Math.sqrt(d), 3) : 'q.k (unscaled)') + '</div>' +
        matrixTable(toks.map(function (t) { return 'q(' + t + ')'; }), toks.map(function (t) { return 'k(' + t + ')'; }), a.scores, function (x) { return fx(x, 3); }) +
        '<div class="wj-sub">3. Attention weights = softmax of each row (heatmap)</div>' +
        matrixTable(toks, toks, a.weights, function (x) { return fx(x, 4); }, heat) +
        '<div class="wj-sub">4. Outputs = weights x V</div>' +
        matrixTable(toks.map(function (t) { return 'out(' + t + ')'; }), ['dim 1', 'dim 2'], a.out, function (x) { return fx(x, 4); }) + '</div>';
      var mx = Math.max.apply(null, rowMax);
      var msg;
      if (d === 64 && !sc.get()) msg = 'Unscaled in 64 dimensions, dot products are ' + tile + 'x larger, so softmax saturates: the largest weight is ' + fx(mx, 4) + '. Near one-hot rows have almost zero gradient, which is why the paper divides by sqrt(d_k).';
      else if (d === 64) msg = 'Dividing by sqrt(64) = 8 brings the ' + tile + 'x larger dot products back to a moderate range (largest weight ' + fx(mx, 4) + '). Untick the box to watch softmax saturate.';
      else msg = 'Each row of weights sums to 1, and each output is that row\'s weighted average of the value vectors. The largest single weight here is ' + fx(mx, 4) + '. Switch d_k to 64 and untick scaling to see saturation.';
      setNote(c, msg);
    }
    upd();
  };

  /* 3. mlm-mask */
  W['mlm-mask'] = function (host) {
    var c = card(host, 'BERT masked-language-model corruption (15%, then 80/10/10)',
      'BERT picks 15% of positions to predict; of those, 80% become [MASK], 10% become a random token and 10% stay unchanged. The loss is computed only at picked positions.');
    var toks = 'the quick brown fox jumps over the lazy dog while the cat sleeps on a warm mat near the door'.split(' ');
    var vocab = ['apple', 'river', 'blue', 'run', 'paper', 'seven', 'cloud', 'green', 'house', 'sing', 'table', 'quiet'];
    var seed = 1, cum = { mask: 0, random: 0, keep: 0, tokens: 0, rolls: 0 };
    button(c.ctrls, 'Re-roll', function () { seed++; roll(true); });
    button(c.ctrls, 'Simulate 1000 sequences', function () {
      for (var i = 0; i < 1000; i++) { seed++; tally(M.mlmCorrupt(toks, vocab, M.mulberry32(seed * 7919), 0.15)); }
      roll(false);
    });
    button(c.ctrls, 'Reset counts', function () { cum = { mask: 0, random: 0, keep: 0, tokens: 0, rolls: 0 }; roll(false); });
    var last;
    function tally(res) {
      res.forEach(function (r) { if (r.kind !== 'none') cum[r.kind]++; });
      cum.tokens += res.length; cum.rolls++;
    }
    function roll(count) {
      last = M.mlmCorrupt(toks, vocab, M.mulberry32(seed * 7919), 0.15);
      if (count) tally(last);
      var n = { mask: 0, random: 0, keep: 0 };
      last.forEach(function (r) { if (r.kind !== 'none') n[r.kind]++; });
      var line1 = last.map(function (r) { return '<span class="wj-chip' + (r.selected ? ' sel' : '') + '">' + esc(r.orig) + '</span>'; }).join('');
      var line2 = last.map(function (r) { return '<span class="wj-chip ' + (r.kind === 'none' ? '' : r.kind) + '">' + esc(r.out) + '</span>'; }).join('');
      var sel = cum.mask + cum.random + cum.keep;
      c.out.innerHTML = '<div class="wj-out"><div class="wj-sub">Original (outlined = picked for prediction)</div>' + line1 +
        '<div class="wj-sub">Model input</div>' + line2 +
        '<div class="wj-muted" style="font-size:13px;margin-top:4px"><span class="wj-chip mask">[MASK]</span> 80% <span class="wj-chip random">random</span> 10% <span class="wj-chip keep">unchanged</span> 10% (of picked positions)</div></div>' +
        '<div class="wj-grid"><div class="wj-stat"><div class="wj-sl">this roll</div>picked ' + (n.mask + n.random + n.keep) + ' of ' + toks.length + ': ' + n.mask + ' mask, ' + n.random + ' random, ' + n.keep + ' unchanged</div>' +
        '<div class="wj-stat"><div class="wj-sl">all rolls so far (' + cum.rolls + ' sequences)</div>' + (sel ? 'picked ' + sel + ' of ' + cum.tokens + ' tokens (' + pct(sel / cum.tokens) + ')' : 'none yet') + '</div></div>' +
        (sel ? bars([{ label: '[MASK]', value: cum.mask / sel, text: cum.mask + ' (' + pct(cum.mask / sel) + ')', color: '#fa5252' },
          { label: 'random token', value: cum.random / sel, text: cum.random + ' (' + pct(cum.random / sel) + ')', color: '#f59f00' },
          { label: 'unchanged', value: cum.keep / sel, text: cum.keep + ' (' + pct(cum.keep / sel) + ')', color: '#40c057' }], 1) : '');
      setNote(c, sel >= 1000 ? 'Over many sequences the split approaches 80/10/10 of the picked 15%, i.e. 12% / 1.5% / 1.5% of all tokens. The unchanged and random cases stop the model from learning "only [MASK] positions matter", since [MASK] never appears at fine-tuning time.'
        : 'With only 20 tokens, 15% means 3 picked positions per sequence, so single rolls are noisy. Press "Simulate 1000 sequences" to see the 80/10/10 split emerge.');
    }
    roll(true);
  };

  /* 4. lora-rank */
  W['lora-rank'] = function (host) {
    var c = card(host, 'LoRA parameter count: d x k versus r(d + k)',
      'LoRA freezes a d x k weight W and trains only B (d x r) and A (r x k). This compares the trainable parameters.');
    var D = slider(c.ctrls, 'd', 64, 8192, 64, 4096, upd, int);
    var K = slider(c.ctrls, 'k', 64, 8192, 64, 4096, upd, int);
    var R = slider(c.ctrls, 'rank r', 1, 256, 1, 8, upd);
    var Ly = slider(c.ctrls, 'layers adapted', 1, 96, 1, 32, upd);
    var Mt = slider(c.ctrls, 'matrices per layer', 1, 4, 1, 2, upd);
    function upd() {
      var r = M.loraCounts(D.get(), K.get(), R.get(), Ly.get(), Mt.get());
      c.out.innerHTML = '<div class="wj-grid">' +
        '<div class="wj-stat"><div class="wj-sl">full update per matrix: d x k</div><span class="wj-big">' + int(r.full) + '</span></div>' +
        '<div class="wj-stat"><div class="wj-sl">LoRA per matrix: r(d + k)</div><span class="wj-big">' + int(r.lora) + '</span></div>' +
        '<div class="wj-stat"><div class="wj-sl">LoRA as % of full</div><span class="wj-big">' + fx(r.pct, 3) + '%</span></div>' +
        '<div class="wj-stat"><div class="wj-sl">reduction factor</div><span class="wj-big">' + fx(r.ratio, 1) + 'x</span></div></div>' +
        '<div class="wj-out"><div class="wj-sub">Totals over ' + r.nMatrices + ' adapted matrices (' + Ly.get() + ' layers x ' + Mt.get() + ')</div>' +
        bars([{ label: 'full fine-tune', value: r.totalFull, text: int(r.totalFull), color: '#adb5bd' },
          { label: 'LoRA', value: r.totalLora, text: int(r.totalLora), color: '#4c6ef5' }]) + '</div>';
      var rr = R.get();
      setNote(c, 'The ratio is r(d + k) / (dk) = r(1/d + 1/k). With d = k = ' + int(D.get()) + (D.get() === K.get() ? '' : '') + ', doubling r doubles LoRA\'s count but it stays tiny: r = ' + rr + ' trains ' + fx(r.pct, 3) + '% of the full update. LoRA only matches the full count when r reaches dk/(d + k) = ' + fx(D.get() * K.get() / (D.get() + K.get()), 1) + '.');
    }
    upd();
  };

  /* 5. quant */
  W['quant'] = function (host) {
    var c = card(host, 'Quantization: absmax (symmetric) vs zero-point (asymmetric)',
      'Eight real numbers are snapped to b-bit integer codes with scale s (codes per unit) and, for zero-point, an integer offset z; then mapped back to see the rounding error.');
    var def = [5.47, 3.08, -7.59, 0, -1.95, -4.57, 10.8, 1.2];
    var row = el('div', { class: 'wj-ctrls' }); c.ctrls.appendChild(row);
    var X = def.map(function (v, i) { return numInput(row, 'x' + (i + 1), v, 0.01, upd); });
    var B = slider(c.ctrls, 'bits b', 2, 8, 1, 8, upd);
    var Md = select(c.ctrls, 'scheme', [['absmax', 'absmax (symmetric)'], ['zeropoint', 'zero-point (asymmetric)']], 'absmax', upd);
    var saved = null;
    var ob = button(c.ctrls, 'Add outlier (x8 = 60)', function () {
      if (saved === null) { saved = X[7].get(); X[7].set(60); ob.textContent = 'Remove outlier'; }
      else { X[7].set(saved); saved = null; ob.textContent = 'Add outlier (x8 = 60)'; }
      upd();
    });
    function upd() {
      var xs = X.map(function (x) { return x.get(); }), b = B.get(), mode = Md.get();
      var r = M.quantize(xs, b, mode);
      var formula = mode === 'absmax'
        ? 's = (2^(b-1) - 1) / max|x| = ' + (Math.pow(2, b - 1) - 1) + ' / ' + fx(Math.max.apply(null, xs.map(Math.abs)), 4) + ' = ' + fx(r.s, 4) + '; codes in [' + r.qmin + ', ' + r.qmax + ']; q = round(s x); x_hat = q / s'
        : 's = (2^b - 1) / (max - min) = ' + (Math.pow(2, b) - 1) + ' / ' + fx(Math.max.apply(null, xs) - Math.min.apply(null, xs), 4) + ' = ' + fx(r.s, 4) + '; z = round(-s min) - 2^(b-1) = ' + r.z + '; codes in [' + r.qmin + ', ' + r.qmax + ']; q = clamp(round(s x + z)); x_hat = (q - z) / s';
      var tbl = '<table><tr><th>x</th><th>' + (mode === 'absmax' ? 's x' : 's x + z') + '</th><th>q (int)</th><th>x_hat</th><th>error</th><th>squared error</th></tr>';
      xs.forEach(function (x, i) {
        tbl += '<tr><td>' + fx(x, 3) + '</td><td>' + fx(r.pre[i], 3) + '</td><td>' + r.q[i] + '</td><td>' + fx(r.deq[i], 4) + '</td><td>' + fx(r.err[i], 4) + '</td><td>' + sig(r.sqerr[i], 3) + '</td></tr>';
      });
      tbl += '</table>';
      var maxSq = Math.max.apply(null, r.sqerr) || 1;
      c.out.innerHTML = '<div class="wj-out" style="font-size:13.5px">' + esc(formula) + '</div>' +
        '<div class="wj-grid"><div class="wj-stat"><div class="wj-sl">scale s (codes per unit)</div><span class="wj-big">' + fx(r.s, 4) + '</span></div>' +
        '<div class="wj-stat"><div class="wj-sl">step 1/s (real units)</div><span class="wj-big">' + fx(r.step, 4) + '</span></div>' +
        '<div class="wj-stat"><div class="wj-sl">zero point z</div><span class="wj-big">' + r.z + '</span></div>' +
        '<div class="wj-stat"><div class="wj-sl">mean squared error</div><span class="wj-big">' + sig(r.mse, 3) + '</span></div></div>' + tbl +
        '<div class="wj-sub">Squared error per value</div>' + bars(xs.map(function (x, i) { return { label: 'x' + (i + 1) + ' = ' + fx(x, 2), value: r.sqerr[i], text: sig(r.sqerr[i], 3), color: '#f76707' }; }), maxSq);
      var small = xs.filter(function (x, i) { return i < 7 && Math.abs(x) < 11; });
      var msg;
      if (saved !== null) msg = 'The outlier 60 sets the range, so the step grows to ' + fx(r.step, 3) + ' and the seven ordinary values share only ' + (new Set(r.q.slice(0, 7))).size + ' distinct codes. MSE is now ' + sig(r.mse, 3) + '. This is the outlier problem that LLM.int8() and per-block scales address.';
      else if (b <= 4) msg = 'At ' + b + ' bits there are only ' + Math.pow(2, b) + ' codes, so the step is ' + fx(r.step, 3) + ' and errors become large (MSE ' + sig(r.mse, 3) + '). Each extra bit halves the step.';
      else msg = mode === 'absmax' ? 'Absmax keeps 0 exactly at code 0 but wastes the codes below -max|x| that the data never uses. Switch to zero-point and compare the MSE.' : 'Zero-point stretches the codes over [min, max] exactly, so no codes are wasted and the step is smaller; real 0 is stored as the integer z = ' + r.z + '.';
      setNote(c, msg);
    }
    upd();
  };

  /* 6. kl-fit */
  W['kl-fit'] = function (host) {
    var c = card(host, 'Forward vs reverse KL: fitting one Gaussian to two modes',
      'Target p = 0.7 N(2, 1) + 0.3 N(9, 1.5^2). Move the student q = N(mu, sigma^2) and watch both KL divergences, computed numerically on a grid.');
    var Mu = slider(c.ctrls, 'mu', -2, 12, 0.05, 4, upd, function (v) { return fx(v, 2); });
    var Sg = slider(c.ctrls, 'sigma', 0.3, 6, 0.05, 2, upd, function (v) { return fx(v, 2); });
    var fwdOpt = null, revOpt = null;
    button(c.ctrls, 'Jump to forward-KL minimum', function () { opt(); Mu.set(fwdOpt.mu.toFixed(2)); Sg.set(fwdOpt.sigma.toFixed(2)); upd(); });
    button(c.ctrls, 'Jump to reverse-KL minimum', function () { opt(); Mu.set(revOpt.mu.toFixed(2)); Sg.set(revOpt.sigma.toFixed(2)); upd(); });
    function opt() { if (!fwdOpt) { fwdOpt = M.klMinimize('forward'); revOpt = M.klMinimize('reverse'); } }
    function upd() {
      opt();
      var mu = Mu.get(), sg = Sg.get(), xs = [];
      for (var x = -4; x <= 15.001; x += 0.1) xs.push(x);
      var pdf = function (m, s) { return xs.map(function (x) { return [x, Math.exp(M.logNormal(x, m, s))]; }); };
      var target = xs.map(function (x) { return [x, Math.exp(M.logMixture(x))]; });
      var fw = M.klForward(mu, sg), rv = M.klReverse(mu, sg);
      var ymax = Math.max(0.35, Math.max.apply(null, pdf(mu, sg).map(function (p) { return p[1]; })) * 1.05);
      c.out.innerHTML = lineChart({ w: 680, h: 260, xmin: -4, xmax: 15, ymin: 0, ymax: ymax, xticks: 19 > 10 ? 6 : 5, yticks: 4, xlabel: 'x', ylabel: 'density',
        yfmt: function (v) { return fx(v, 2); }, xfmt: function (v) { return fx(v, 1); },
        series: [{ pts: target, color: '#1f2430', label: 'target p' },
          { pts: pdf(fwdOpt.mu, fwdOpt.sigma), color: '#1c7ed6', dash: '6 4', width: 1.6, label: 'forward-KL optimum' },
          { pts: pdf(revOpt.mu, revOpt.sigma), color: '#e03131', dash: '6 4', width: 1.6, label: 'reverse-KL optimum' },
          { pts: pdf(mu, sg), color: '#f08c00', width: 2.6, label: 'your q' }] }) +
        '<div class="wj-grid"><div class="wj-stat"><div class="wj-sl">forward KL(p || q), mass-covering</div><span class="wj-big">' + fx(fw, 4) + '</span> nats</div>' +
        '<div class="wj-stat"><div class="wj-sl">reverse KL(q || p), mode-seeking</div><span class="wj-big">' + fx(rv, 4) + '</span> nats</div>' +
        '<div class="wj-stat"><div class="wj-sl">forward minimum</div>mu = ' + fx(fwdOpt.mu, 3) + ', sigma = ' + fx(fwdOpt.sigma, 3) + ' (KL ' + fx(fwdOpt.v, 4) + ')</div>' +
        '<div class="wj-stat"><div class="wj-sl">reverse minimum</div>mu = ' + fx(revOpt.mu, 3) + ', sigma = ' + fx(revOpt.sigma, 3) + ' (KL ' + fx(revOpt.v, 4) + ')</div></div>';
      setNote(c, 'Forward KL punishes q for missing any place where p has mass, so its best fit (mu ' + fx(fwdOpt.mu, 2) + ', sigma ' + fx(fwdOpt.sigma, 2) + ') sits between the modes and covers both: it matches p\'s mean 4.1 and variance. Reverse KL punishes q for putting mass where p has little, so its best fit locks onto the big mode near 2. MiniLLM uses reverse KL for exactly this mode-seeking behaviour.' +
        (Math.abs(mu - 9) < 1.5 ? ' (Near 9 you are in a second, worse local minimum of reverse KL.)' : ''));
    }
    upd();
  };

  /* 7. grpo-adv */
  W['grpo-adv'] = function (host) {
    var c = card(host, 'GRPO group advantages and the clipped objective',
      'G answers to the same prompt get rewards; each advantage is (reward - group mean) / group std. The clipped term then limits how far one update can push the policy.');
    var rewards = [1, 1, 0, 0];
    var G = slider(c.ctrls, 'group size G', 2, 12, 1, 4, function () { resize(); upd(); });
    var SD = select(c.ctrls, 'std', [['sample', 'sample (divide by G-1)'], ['pop', 'population (divide by G)']], 'sample', upd);
    var cellsWrap = el('div', { class: 'wj-cells' }); c.ctrls.appendChild(cellsWrap);
    var c2 = el('div', { class: 'wj-ctrls' }); c.root.insertBefore(c2, c.out);
    var Ix = select(c2, 'answer', [['0', '1']], '0', upd);
    var Rt = slider(c2, 'ratio pi_new / pi_old', 0.5, 1.5, 0.01, 1.3, upd, function (v) { return fx(v, 2); });
    var Ep = slider(c2, 'epsilon', 0.05, 0.4, 0.01, 0.2, upd, function (v) { return fx(v, 2); });
    var inputs = [];
    function resize() {
      var g = G.get();
      while (rewards.length < g) rewards.push(0);
      rewards.length = g;
      cellsWrap.innerHTML = '';
      inputs = rewards.map(function (r, i) {
        var cell = el('div', { class: 'wj-cell' });
        cell.appendChild(el('span', { class: 'wj-muted' }, 'r' + (i + 1)));
        var inp = el('input', { type: 'number', step: '0.1' }); inp.value = r;
        inp.addEventListener('input', function () { var v = parseFloat(inp.value); rewards[i] = isFinite(v) ? v : 0; upd(); });
        var b = el('button', { type: 'button' }, 'flip 0/1');
        b.addEventListener('click', function () { rewards[i] = rewards[i] >= 0.5 ? 0 : 1; inp.value = rewards[i]; upd(); });
        cell.appendChild(inp); cell.appendChild(b); cellsWrap.appendChild(cell); return inp;
      });
      var cur = Ix.get();
      Ix.input.innerHTML = rewards.map(function (_, i) { return '<option value="' + i + '">' + (i + 1) + '</option>'; }).join('');
      Ix.input.value = +cur < g ? cur : '0';
    }
    function upd() {
      var r = M.grpoAdvantages(rewards, SD.get() === 'sample');
      var i = +Ix.get(), A = r.adv[i], rt = Rt.get(), ep = Ep.get();
      var term = M.clipTerm(rt, A, ep), clipped = Math.abs(term - rt * A) > 1e-12;
      var maxA = Math.max.apply(null, r.adv.map(Math.abs)) || 1;
      var advBars = r.adv.map(function (a, j) { return { label: 'r' + (j + 1) + ' = ' + sig(rewards[j], 3), value: Math.abs(a), text: (a >= 0 ? '+' : '') + fx(a, 4), color: a >= 0 ? '#2f9e44' : '#e03131' }; });
      var pts = []; for (var x = 0.5; x <= 1.5001; x += 0.01) pts.push([x, M.clipTerm(x, A, ep)]);
      var unc = []; for (x = 0.5; x <= 1.5001; x += 0.01) unc.push([x, x * A]);
      var ys = pts.map(function (p) { return p[1]; }).concat(unc.map(function (p) { return p[1]; }));
      var ymin = Math.min.apply(null, ys), ymax = Math.max.apply(null, ys);
      if (ymax - ymin < 1e-9) { ymin -= 1; ymax += 1; }
      c.out.innerHTML = '<div class="wj-grid"><div class="wj-stat"><div class="wj-sl">group mean</div><span class="wj-big">' + fx(r.mean, 4) + '</span></div>' +
        '<div class="wj-stat"><div class="wj-sl">' + (SD.get() === 'sample' ? 'sample' : 'population') + ' std</div><span class="wj-big">' + fx(r.std, 4) + '</span></div>' +
        '<div class="wj-stat"><div class="wj-sl">sum of advantages</div><span class="wj-big">' + fx(M.sum(r.adv), 4) + '</span></div></div>' +
        '<div class="wj-out"><div class="wj-sub">Advantages A_i = (r_i - mean) / std (green = pushed up, red = pushed down)</div>' + bars(advBars, maxA) + '</div>' +
        '<div class="wj-out"><div class="wj-sub">Clipped term for answer ' + (i + 1) + ' (A = ' + fx(A, 4) + '): min(ratio x A, clip(ratio, ' + fx(1 - ep, 2) + ', ' + fx(1 + ep, 2) + ') x A) = <span class="wj-big">' + fx(term, 4) + '</span>' + (clipped ? ' (clipped; unclipped would be ' + fx(rt * A, 4) + ')' : ' (not clipped)') + '</div>' +
        lineChart({ w: 640, h: 220, xmin: 0.5, xmax: 1.5, ymin: ymin, ymax: ymax, xlabel: 'ratio pi_new / pi_old', ylabel: 'objective term',
          series: [{ pts: unc, color: '#adb5bd', dash: '5 4', width: 1.6, label: 'ratio x A' }, { pts: pts, color: '#3b5bdb', label: 'clipped term' }],
          vlines: [{ x: 1 - ep, color: '#868e96' }, { x: 1 + ep, color: '#868e96' }],
          points: [{ x: rt, y: term, label: fx(term, 3) }], xfmt: function (v) { return fx(v, 2); }, yfmt: function (v) { return fx(v, 2); } }) + '</div>';
      var msg;
      if (r.std < 1e-12) msg = 'All rewards are equal, so the std is 0 and every advantage is 0: this group gives no learning signal at all.';
      else if (A > 0) msg = 'A is positive, so raising the ratio helps, but beyond 1 + epsilon = ' + fx(1 + ep, 2) + ' the term goes flat: there is no gradient to push further. With (1,1,0,0) the sample std gives +/-0.866 and the population std gives +/-1.';
      else if (A < 0) msg = 'A is negative, so lowering the ratio helps, but below 1 - epsilon = ' + fx(1 - ep, 2) + ' the term goes flat. The min() always picks the more pessimistic of the clipped and unclipped values.';
      else msg = 'This answer\'s reward equals the group mean, so its advantage is 0 and it is not pushed either way.';
      setNote(c, msg);
    }
    resize(); upd();
  };

  /* 8. zero-signal */
  W['zero-signal'] = function (host) {
    var c = card(host, 'When does a GRPO group give zero signal?',
      'With binary rewards and success rate p, a group of G answers is useless if all succeed or all fail. That happens with probability p^G + (1 - p)^G.');
    var P = slider(c.ctrls, 'success rate p', 0, 1, 0.005, 0.03, upd, function (v) { return fx(v, 3); });
    var G = slider(c.ctrls, 'group size G', 2, 64, 1, 8, upd);
    function upd() {
      var p = P.get(), g = G.get(), z = M.zeroSignal(p, g);
      var pts = []; for (var x = 0; x <= 1.0001; x += 0.005) pts.push([x, M.zeroSignal(x, g)]);
      c.out.innerHTML = '<div class="wj-grid"><div class="wj-stat"><div class="wj-sl">all ' + g + ' succeed: p^G</div><span class="wj-big">' + sig(Math.pow(p, g), 4) + '</span></div>' +
        '<div class="wj-stat"><div class="wj-sl">all ' + g + ' fail: (1-p)^G</div><span class="wj-big">' + sig(Math.pow(1 - p, g), 4) + '</span></div>' +
        '<div class="wj-stat"><div class="wj-sl">zero-signal probability</div><span class="wj-big">' + fx(z, 4) + '</span></div>' +
        '<div class="wj-stat"><div class="wj-sl">useful groups per 100</div><span class="wj-big">' + fx(100 * (1 - z), 1) + '</span></div></div>' +
        lineChart({ w: 640, h: 220, xmin: 0, xmax: 1, ymin: 0, ymax: 1, xlabel: 'success rate p', ylabel: 'P(zero signal)', xfmt: function (v) { return fx(v, 1); }, yfmt: function (v) { return fx(v, 2); },
          series: [{ pts: pts, color: '#3b5bdb', label: 'G = ' + g }], points: [{ x: p, y: z, label: fx(z, 3) }] });
      setNote(c, 'The curve is a U: tasks that are far too hard (p near 0) or far too easy (p near 1) waste almost every group. At p = ' + fx(p, 3) + ' and G = ' + g + ', ' + pct(z) + ' of groups are wasted. Larger G shrinks the U; the minimum is at p = 0.5, where it equals 2 x 0.5^G = ' + sig(2 * Math.pow(0.5, g), 3) + '.');
    }
    upd();
  };

  /* 9. passk */
  W['passk'] = function (host) {
    var c = card(host, 'pass@k (unbiased estimator) and majority voting',
      'From n samples of which c are correct, pass@k estimates the chance that at least one of k samples is correct. Majority voting instead needs most of the k votes to be right.');
    var N = slider(c.ctrls, 'n samples', 1, 200, 1, 20, function () { C.setMax(N.get()); K.setMax(N.get()); upd(); });
    var C = slider(c.ctrls, 'c correct', 0, 200, 1, 3, upd);
    var K = slider(c.ctrls, 'k', 1, 200, 1, 5, upd);
    var Pv = slider(c.ctrls, 'per-sample p (voting)', 0, 1, 0.01, 0.6, upd, function (v) { return fx(v, 2); });
    C.setMax(20); K.setMax(20);
    function upd() {
      var n = N.get(), cc = Math.min(C.get(), n), k = Math.min(K.get(), n), p = Pv.get();
      var pk = M.passAtK(n, cc, k), naive = 1 - Math.pow(1 - cc / n, k), mv = M.majorityVote(k, p), pk1 = 1 - Math.pow(1 - p, k);
      var curve = [], curve2 = [], curve3 = [];
      for (var j = 1; j <= n; j++) { curve.push([j, M.passAtK(n, cc, j)]); curve2.push([j, M.majorityVote(j, p)]); curve3.push([j, 1 - Math.pow(1 - p, j)]); }
      if (n === 1) { curve.push([1.0001, curve[0][1]]); curve2.push([1.0001, curve2[0][1]]); curve3.push([1.0001, curve3[0][1]]); }
      c.out.innerHTML = '<div class="wj-grid"><div class="wj-stat"><div class="wj-sl">unbiased pass@' + k + ' = 1 - C(n-c,k)/C(n,k)</div><span class="wj-big">' + fx(pk, 4) + '</span><div class="wj-muted" style="font-size:12.5px">C(' + (n - cc) + ',' + k + ') = ' + sig(M.comb(n - cc, k), 6) + ', C(' + n + ',' + k + ') = ' + sig(M.comb(n, k), 6) + '</div></div>' +
        '<div class="wj-stat"><div class="wj-sl">naive 1 - (1 - c/n)^k</div><span class="wj-big">' + fx(naive, 4) + '</span></div>' +
        '<div class="wj-stat"><div class="wj-sl">majority of ' + k + ' votes correct (p = ' + fx(p, 2) + ')</div><span class="wj-big">' + fx(mv, 4) + '</span></div>' +
        '<div class="wj-stat"><div class="wj-sl">any of ' + k + ' correct (p = ' + fx(p, 2) + ')</div><span class="wj-big">' + fx(pk1, 4) + '</span></div></div>' +
        lineChart({ w: 640, h: 230, xmin: 1, xmax: Math.max(2, n), ymin: 0, ymax: 1, xlabel: 'k', ylabel: 'probability', yfmt: function (v) { return fx(v, 2); }, xfmt: function (v) { return String(Math.round(v)); },
          series: [{ pts: curve, color: '#3b5bdb', label: 'pass@k from n, c' }, { pts: curve3, color: '#2f9e44', dash: '5 4', label: 'any correct, rate p' }, { pts: curve2, color: '#e8590c', label: 'majority vote, rate p' }],
          points: [{ x: k, y: pk, color: '#3b5bdb' }, { x: k, y: mv, color: '#e8590c' }] }) +
        '<div class="wj-muted" style="font-size:13px">Majority-vote model: each vote is right with probability p, all wrong votes agree (worst case), ties are a coin flip.</div>';
      var msg = cc === 0 ? 'With c = 0 no subset can contain a correct sample, so pass@k is 0 for every k.' :
        (n - cc < k ? 'k > n - c, so every subset of k samples must include a correct one: pass@k = 1 exactly.' :
          'The naive formula plugs c/n into 1 - (1-p)^k and is biased (here ' + fx(naive - pk, 4) + ' off); the combinatorial form is exact for drawing k of the n samples without replacement. Voting helps only when p > 0.5: at p = ' + fx(p, 2) + ' more votes push the majority toward ' + (p > 0.5 ? '1' : (p < 0.5 ? '0' : '0.5')) + '.');
      setNote(c, msg);
    }
    upd();
  };

  /* 10. pareto-select */
  W['pareto-select'] = function (host) {
    var c = card(host, 'GEPA Pareto candidate selection',
      'Rows are prompt candidates and columns are validation tasks. GEPA keeps every candidate that is best on at least one task, drops dominated ones, and samples a parent in proportion to how many tasks it wins.');
    var S0 = [[0.6, 0.0, 0.3, 1.0, 0.2, 0.5], [0.8, 0.4, 0.3, 1.0, 0.2, 0.5], [0.5, 0.9, 0.6, 1.0, 0.1, 0.4], [0.7, 0.4, 0.5, 1.0, 0.7, 0.3], [0.7, 0.3, 0.2, 1.0, 0.2, 0.5]];
    var names = ['P0', 'P1', 'P2', 'P3', 'P4'];
    var tbl = el('table'), cells = [];
    tbl.innerHTML = '<tr><th>cand</th>' + [1, 2, 3, 4, 5, 6].map(function (t) { return '<th>t' + t + '</th>'; }).join('') + '</tr>';
    S0.forEach(function (row, i) {
      var tr = el('tr'); tr.appendChild(el('td', null, '<b>' + names[i] + '</b>'));
      cells.push(row.map(function (v) {
        var td = el('td'), inp = el('input', { type: 'number', step: '0.1', min: '0', max: '1' }); inp.value = v; inp.style.width = '56px';
        inp.addEventListener('input', upd); td.appendChild(inp); tr.appendChild(td); return { td: td, inp: inp };
      }));
      tbl.appendChild(tr);
    });
    var wrap = el('div'); wrap.style.overflowX = 'auto'; wrap.appendChild(tbl); c.ctrls.appendChild(wrap);
    button(c.ctrls, 'Reset to chapter example', function () { S0.forEach(function (row, i) { row.forEach(function (v, j) { cells[i][j].inp.value = v; }); }); upd(); });
    function upd() {
      var S = cells.map(function (r) { return r.map(function (x) { var v = parseFloat(x.inp.value); return isFinite(v) ? v : 0; }); });
      var r = M.paretoSelect(S);
      cells.forEach(function (row, i) { row.forEach(function (x, t) { x.td.style.background = r.best[t].indexOf(i) >= 0 ? '#d3f9d8' : ''; }); });
      var greedy = M.argsortDesc(r.means)[0];
      var info = '<table><tr><th>cand</th><th>mean</th><th>best on tasks</th><th>step A: in C?</th><th>step B: dominated?</th><th>wins f</th><th>P(parent)</th></tr>';
      S.forEach(function (row, i) {
        var tasks = r.best.map(function (set, t) { return set.indexOf(i) >= 0 ? 't' + (t + 1) : null; }).filter(Boolean);
        info += '<tr><td><b>' + names[i] + '</b></td><td>' + fx(r.means[i], 3) + '</td><td>' + (tasks.join(', ') || '-') + '</td><td>' + (r.inC[i] ? 'yes' : 'no') + '</td><td>' + (r.inC[i] ? (r.dominatedBy[i] >= 0 ? 'yes, by ' + names[r.dominatedBy[i]] : 'no') : '-') + '</td><td>' + r.f[i] + '</td><td>' + fx(r.probs[i], 4) + '</td></tr>';
      });
      info += '</table>';
      var F = M.sum(r.f);
      c.out.innerHTML = '<div class="wj-muted" style="font-size:13px">Green cells = best score on that task (ties all count).</div>' + info +
        '<div class="wj-out"><div class="wj-sub">Sampling probabilities f / sum f (sum f = ' + F + ')</div>' +
        bars(names.map(function (n, i) { return { label: n + (i === greedy ? ' (best mean)' : ''), value: r.probs[i], text: r.f[i] + '/' + F + ' = ' + pct(r.probs[i]), color: r.kept[i] ? '#4c6ef5' : '#dee2e6' }; }), 1) + '</div>';
      setNote(c, 'A greedy optimiser would always mutate ' + names[greedy] + ' (best mean ' + fx(r.means[greedy], 3) + '), but Pareto selection gives it only ' + pct(r.probs[greedy]) + '. Candidates that win a task nobody else wins stay in play, so their lessons are not lost. Try making P0 best on t2 and watch it rejoin the front.');
    }
    upd();
  };

  /* 11. dgm-select */
  W['dgm-select'] = function (host) {
    var c = card(host, 'Darwin Godel Machine parent selection',
      'Each archived agent gets weight sigmoid(lambda (score - alpha0)) x 1/(1 + children); parents are sampled in proportion to these weights.');
    var agents = [{ n: 'A', score: 0.20, children: 3 }, { n: 'B', score: 0.40, children: 1 }, { n: 'C', score: 0.50, children: 0 }, { n: 'D', score: 0.55, children: 4 }];
    var listWrap = el('div'); c.ctrls.appendChild(listWrap);
    var Lm = slider(c.ctrls, 'lambda', 0, 30, 0.5, 10, upd, function (v) { return fx(v, 1); });
    var A0 = slider(c.ctrls, 'alpha0', 0, 1, 0.01, 0.5, upd, function (v) { return fx(v, 2); });
    button(c.ctrls, 'Add agent', function () { agents.push({ n: String.fromCharCode(65 + agents.length % 26) + (agents.length >= 26 ? agents.length : ''), score: 0.3, children: 0 }); build(); upd(); });
    button(c.ctrls, 'Remove last', function () { if (agents.length > 1) { agents.pop(); build(); upd(); } });
    function build() {
      var t = el('table');
      t.innerHTML = '<tr><th>agent</th><th>score (0-1)</th><th>working children</th></tr>';
      agents.forEach(function (a) {
        var tr = el('tr'); tr.appendChild(el('td', null, '<b>' + esc(a.n) + '</b>'));
        var td1 = el('td'), s = el('input', { type: 'number', step: '0.01', min: '0', max: '1' }); s.value = a.score; s.style.width = '64px';
        s.addEventListener('input', function () { var v = parseFloat(s.value); a.score = isFinite(v) ? v : 0; upd(); });
        var td2 = el('td'), ch = el('input', { type: 'number', step: '1', min: '0' }); ch.value = a.children; ch.style.width = '56px';
        ch.addEventListener('input', function () { var v = parseInt(ch.value, 10); a.children = isFinite(v) && v >= 0 ? v : 0; upd(); });
        td1.appendChild(s); td2.appendChild(ch); tr.appendChild(td1); tr.appendChild(td2); t.appendChild(tr);
      });
      listWrap.innerHTML = ''; listWrap.appendChild(t);
    }
    function upd() {
      var rows = M.dgmSelect(agents, Lm.get(), A0.get());
      var W2 = M.sum(rows.map(function (r) { return r.w; }));
      var tbl = '<table><tr><th>agent</th><th>s = sigmoid</th><th>h = 1/(1+n)</th><th>w = s h</th><th>p = w / sum w</th></tr>';
      rows.forEach(function (r, i) { tbl += '<tr><td><b>' + esc(agents[i].n) + '</b></td><td>' + fx(r.s, 4) + '</td><td>' + fx(r.h, 4) + '</td><td>' + fx(r.w, 4) + '</td><td>' + (r.eligible ? fx(r.p, 4) : 'not eligible (score 1)') + '</td></tr>'; });
      tbl += '<tr><td><b>sum</b></td><td></td><td></td><td>' + fx(W2, 4) + '</td><td>' + fx(M.sum(rows.map(function (r) { return r.p; })), 4) + '</td></tr></table>';
      var best = M.argsortDesc(agents.map(function (a) { return a.score; }))[0], most = M.argsortDesc(rows.map(function (r) { return r.p; }))[0];
      c.out.innerHTML = tbl + '<div class="wj-out"><div class="wj-sub">Parent-selection probability</div>' +
        bars(rows.map(function (r, i) { return { label: agents[i].n + ' (score ' + fx(agents[i].score, 2) + ', ' + agents[i].children + ' ch.)', value: r.p, text: pct(r.p), color: '#4c6ef5' }; }), 1) + '</div>';
      setNote(c, (best !== most ? 'The best-scoring agent ' + esc(agents[best].n) + ' is not the most likely parent; ' + esc(agents[most].n) + ' is (' + pct(rows[most].p) + '), because the 1/(1 + children) term favours agents nobody has built on yet. ' : 'The best-scoring agent ' + esc(agents[best].n) + ' is also the most likely parent here. ') +
        'Larger lambda makes the sigmoid a sharper threshold around alpha0; lambda = 0 ignores scores entirely.');
    }
    build(); upd();
  };

  /* 12. team-credit */
  W['team-credit'] = function (host) {
    var c = card(host, 'Credit dilution in a team (s3, OR-type task)',
      'The team succeeds if any of N agents succeeds. One agent\'s own success only changes the shared reward when all N - 1 teammates fail, which has probability (1 - p)^(N - 1).');
    var N = slider(c.ctrls, 'agents N', 1, 16, 1, 4, upd);
    var P = slider(c.ctrls, 'per-agent success p', 0.01, 0.99, 0.001, 0.333, upd, function (v) { return fx(v, 3); });
    function upd() {
      var n = N.get(), p = P.get(), r = M.teamCredit(n, p);
      var items = []; for (var i = 1; i <= n; i++) items.push({ label: 'agent ' + i, value: r.decisive, text: pct(r.decisive, 2), color: '#4c6ef5' });
      var curve = []; for (var j = 1; j <= 16; j++) curve.push([j, Math.pow(1 - p, j - 1)]);
      c.out.innerHTML = '<div class="wj-grid"><div class="wj-stat"><div class="wj-sl">teammates all fail: (1-p)^(N-1)</div><span class="wj-big">' + fx(r.othersFail, 4) + '</span><div class="wj-muted" style="font-size:12.5px">= one agent\'s marginal influence</div></div>' +
        '<div class="wj-stat"><div class="wj-sl">this agent succeeds AND is decisive: p (1-p)^(N-1)</div><span class="wj-big">' + fx(r.decisive, 4) + '</span></div>' +
        '<div class="wj-stat"><div class="wj-sl">solo agent (N = 1): decisive whenever it succeeds</div><span class="wj-big">' + fx(r.soloDecisive, 4) + '</span></div>' +
        '<div class="wj-stat"><div class="wj-sl">team success 1 - (1-p)^N</div><span class="wj-big">' + fx(r.teamSuccess, 4) + '</span></div></div>' +
        '<div class="wj-out"><div class="wj-sub">Chance each agent\'s success is decisive for the shared reward</div>' + bars(items, Math.max(p, 1e-9)) + '</div>' +
        lineChart({ w: 640, h: 200, xmin: 1, xmax: 16, ymin: 0, ymax: 1, xlabel: 'team size N', ylabel: '(1-p)^(N-1)', xticks: 15, xfmt: function (v) { return String(Math.round(v)); }, yfmt: function (v) { return fx(v, 2); },
          series: [{ pts: curve, color: '#3b5bdb', label: 'marginal influence' }], points: [{ x: n, y: r.othersFail, label: fx(r.othersFail, 3) }] });
      setNote(c, 'Adding agents raises team success (' + pct(r.teamSuccess) + ' at N = ' + n + ') but dilutes credit: each agent\'s success matters only ' + pct(r.othersFail) + ' of the time, versus 100% when solo. So the shared reward says less and less about any one agent\'s actions, and its learning signal gets noisier.');
    }
    upd();
  };

  /* 13. metric-f1 */
  W['metric-f1'] = function (host) {
    var c = card(host, 'Token-overlap F1 and exact match',
      'Both strings are lowercased and split on whitespace; overlapping tokens (counted with multiplicity) give precision, recall and F1. Exact match needs the token lists to be identical.');
    var lab1 = el('label', { class: 'wj-l' }, 'prediction&nbsp;'); lab1.style.width = '100%';
    var pi = el('input', { type: 'text' }); pi.value = 'the cat sat on the mat'; lab1.appendChild(pi);
    var lab2 = el('label', { class: 'wj-l' }, 'reference&nbsp;&nbsp;'); lab2.style.width = '100%';
    var ri = el('input', { type: 'text' }); ri.value = 'a cat sat on a mat'; lab2.appendChild(ri);
    c.ctrls.appendChild(lab1); c.ctrls.appendChild(lab2);
    pi.addEventListener('input', upd); ri.addEventListener('input', upd);
    function upd() {
      var r = M.tokenF1(pi.value, ri.value);
      var chips = function (toks, m) { return toks.length ? toks.map(function (t, i) { return '<span class="wj-chip ' + (m[i] ? 'hit' : 'miss') + '">' + esc(t) + '</span>'; }).join('') : '<span class="wj-muted">(empty)</span>'; };
      c.out.innerHTML = '<div class="wj-out"><div class="wj-sub">Prediction tokens (green = matched in reference)</div>' + chips(r.pred, r.predMatched) +
        '<div class="wj-sub">Reference tokens (green = matched in prediction)</div>' + chips(r.ref, r.refMatched) + '</div>' +
        '<div class="wj-grid"><div class="wj-stat"><div class="wj-sl">overlap</div><span class="wj-big">' + r.common + '</span> tokens</div>' +
        '<div class="wj-stat"><div class="wj-sl">precision = ' + r.common + '/' + r.pred.length + '</div><span class="wj-big">' + fx(r.precision, 4) + '</span></div>' +
        '<div class="wj-stat"><div class="wj-sl">recall = ' + r.common + '/' + r.ref.length + '</div><span class="wj-big">' + fx(r.recall, 4) + '</span></div>' +
        '<div class="wj-stat"><div class="wj-sl">F1 = 2PR/(P+R)</div><span class="wj-big">' + fx(r.f1, 4) + '</span></div>' +
        '<div class="wj-stat"><div class="wj-sl">exact match</div><span class="wj-big">' + r.em + '</span></div></div>';
      setNote(c, r.em ? 'Identical token lists: EM = 1 and F1 = 1.' :
        'F1 gives partial credit (' + fx(r.f1, 3) + ') where exact match gives 0. Precision punishes extra tokens, recall punishes missing ones. Note this simple version keeps punctuation and articles; the SQuAD script also strips those before comparing.');
    }
    upd();
  };

  /* 14. lr-schedule */
  W['lr-schedule'] = function (host) {
    var c = card(host, 'Transformer learning-rate schedule (warmup, then inverse square root)',
      'lrate = d_model^-0.5 x min(step^-0.5, step x warmup^-1.5): a linear ramp for warmup_steps, then decay proportional to 1/sqrt(step).');
    var D = slider(c.ctrls, 'd_model', 64, 2048, 64, 512, upd);
    var Wm = slider(c.ctrls, 'warmup_steps', 100, 20000, 100, 4000, upd, int);
    var St = slider(c.ctrls, 'read step', 1, 100000, 1, 1000, upd, int);
    function upd() {
      var d = D.get(), w = Wm.get(), maxS = Math.max(10 * w, 20000);
      St.setMax(maxS);
      var pk = M.lrPeak(d, w), s = St.get(), cur = M.lrate(s, d, w);
      var pts = []; for (var i = 0; i <= 400; i++) { var x = Math.max(1, maxS * i / 400); pts.push([x, M.lrate(x, d, w)]); }
      pts.push([w, pk.value]); pts.sort(function (a, b) { return a[0] - b[0]; });
      c.out.innerHTML = lineChart({ w: 660, h: 240, xmin: 0, xmax: maxS, ymin: 0, ymax: pk.value * 1.15, xlabel: 'training step', ylabel: 'learning rate',
        yfmt: function (v) { return v === 0 ? '0' : v.toExponential(1); }, xfmt: function (v) { return v >= 1000 ? fx(v / 1000, 0) + 'k' : fx(v, 0); },
        series: [{ pts: pts, color: '#3b5bdb' }], vlines: [{ x: w, color: '#868e96', label: 'warmup' }],
        points: [{ x: w, y: pk.value, label: 'peak ' + pk.value.toExponential(3), color: '#e03131' }, { x: s, y: cur, color: '#2f9e44' }] }) +
        '<div class="wj-grid"><div class="wj-stat"><div class="wj-sl">peak step (= warmup_steps)</div><span class="wj-big">' + int(pk.step) + '</span></div>' +
        '<div class="wj-stat"><div class="wj-sl">peak lr = (d_model x warmup)^-0.5</div><span class="wj-big">' + pk.value.toExponential(4) + '</span></div>' +
        '<div class="wj-stat"><div class="wj-sl">lr at step ' + int(s) + '</div><span class="wj-big">' + cur.toExponential(4) + '</span></div>' +
        '<div class="wj-stat"><div class="wj-sl">lr at 4 x warmup</div>' + M.lrate(4 * w, d, w).toExponential(4) + ' (= peak / 2)</div></div>';
      setNote(c, 'The two terms of min() cross exactly at step = warmup_steps, so that is the peak. Longer warmup lowers the peak (it scales as warmup^-0.5), and a larger d_model lowers the whole curve by d_model^-0.5. With d_model = 512 and 4000 warmup steps the peak is about 7.0e-4.');
    }
    upd();
  };

  /* 15. mem-calc */
  W['mem-calc'] = function (host) {
    var c = card(host, 'GPU memory: weights, training state and KV cache',
      'Memory is roughly (number of parameters x bytes per parameter) for the weights, plus gradients and optimizer states when training, plus the KV cache for every token kept in context.');
    var Pb = numInput(c.ctrls, 'params (billions)', 7, 0.1, upd, { min: '0' });
    var Bp = select(c.ctrls, 'weights', [['4', 'FP32 (4 B)'], ['2', 'BF16 (2 B)'], ['1', 'INT8 (1 B)'], ['0.5', 'INT4 (0.5 B)']], '2', upd);
    var Op = select(c.ctrls, 'training', [['none', 'none (inference only)'], ['sgd', 'gradients only (plain SGD)'], ['adam', 'Adam: gradients + m + v (FP32)']], 'none', upd);
    var Ms = checkbox(c.ctrls, 'FP32 master weights (mixed precision, +4 B)', true, upd);
    var row = el('div', { class: 'wj-ctrls' }); c.root.insertBefore(row, c.out);
    row.appendChild(el('span', { class: 'wj-muted' }, 'KV cache:'));
    var Ly = numInput(row, 'layers', 32, 1, upd, { min: '1' });
    var Hd = numInput(row, 'KV heads', 32, 1, upd, { min: '1' });
    var Dh = numInput(row, 'head dim', 128, 1, upd, { min: '1' });
    var Sq = numInput(row, 'seq len', 4096, 1, upd, { min: '0' });
    var Bt = numInput(row, 'batch', 1, 1, upd, { min: '0' });
    var Kb = select(row, 'KV bytes', [['4', 'FP32 (4)'], ['2', 'FP16/BF16 (2)'], ['1', 'INT8 (1)']], '2', upd);
    function upd() {
      var o = { paramsB: Pb.get(), bytesPerParam: +Bp.get(), optimizer: Op.get(), master: Ms.get(), layers: Ly.get(), kvHeads: Hd.get(), headDim: Dh.get(), seqLen: Sq.get(), batch: Bt.get(), kvBytes: +Kb.get() };
      var r = M.memCalc(o);
      var items = [{ label: 'weights', value: r.weights, text: gb(r.weights), color: '#4c6ef5' }];
      if (o.optimizer !== 'none') {
        items.push({ label: 'gradients', value: r.grads, text: gb(r.grads), color: '#f59f00' });
        if (o.optimizer === 'adam') { items.push({ label: 'Adam m + v', value: r.optim, text: gb(r.optim), color: '#e8590c' }); if (o.master) items.push({ label: 'FP32 master', value: r.master, text: gb(r.master), color: '#c2255c' }); }
      }
      items.push({ label: 'KV cache', value: r.kv, text: gb(r.kv), color: '#2f9e44' });
      c.out.innerHTML = '<div class="wj-grid"><div class="wj-stat"><div class="wj-sl">weights = ' + o.paramsB + 'e9 x ' + o.bytesPerParam + ' B</div><span class="wj-big">' + gb(r.weights) + '</span></div>' +
        '<div class="wj-stat"><div class="wj-sl">gradients + optimizer states</div><span class="wj-big">' + gb(r.training) + '</span></div>' +
        '<div class="wj-stat"><div class="wj-sl">KV cache = 2 x L x H x d_h x seq x batch x B</div><span class="wj-big">' + gb(r.kv) + '</span><div class="wj-muted" style="font-size:12.5px">' + fx(r.kvPerToken / 1e6, 3) + ' MB per token</div></div>' +
        '<div class="wj-stat"><div class="wj-sl">total</div><span class="wj-big">' + gb(r.total) + '</span><div class="wj-muted" style="font-size:12.5px">' + fx(r.total / Math.pow(2, 30), 2) + ' GiB</div></div></div>' +
        '<div class="wj-out">' + bars(items) + '</div>' +
        '<div class="wj-muted" style="font-size:13px">GB = 10^9 bytes. Activations, framework overhead and fragmentation are not included.</div>';
      var msg = o.optimizer === 'adam'
        ? 'Training with Adam costs ' + fx(r.bytesPerParamTrain, 1) + ' bytes per parameter before activations (BF16 weights + BF16 grads + FP32 m, v and master = 16 B), so a ' + o.paramsB + 'B model needs ' + gb(r.weights + r.training) + ' for its training state alone. This is why LoRA and QLoRA freeze the base weights.'
        : 'For inference only the weights and the KV cache matter. The KV cache grows linearly with sequence length and batch: doubling seq len to ' + int(2 * o.seqLen) + ' would make it ' + gb(2 * r.kv) + '.';
      setNote(c, msg);
    }
    upd();
  };

  /* ===================================================================== */
  function renderAll() {
    injectCSS();
    var nodes = document.querySelectorAll('div.widget[data-w]');
    for (var i = 0; i < nodes.length; i++) {
      var node = nodes[i], name = node.getAttribute('data-w');
      if (node.getAttribute('data-wj-done')) continue;
      node.setAttribute('data-wj-done', '1');
      try {
        if (W[name]) W[name](node);
        else node.innerHTML = '<div class="wj"><span class="wj-err">Unknown widget: ' + esc(name) + '</span></div>';
      } catch (e) {
        node.innerHTML = '<div class="wj"><span class="wj-err">Widget "' + esc(name) + '" failed: ' + esc(e && e.message) + '</span></div>';
        if (root.console) root.console.error(e);
      }
    }
  }
  root.WidgetRender = renderAll;
  root.WidgetNames = Object.keys(W);
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', renderAll);
  else renderAll();
})(typeof window !== 'undefined' ? window : globalThis);
