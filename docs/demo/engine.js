// Browser port of the parts of ecgrobust the demo runs live: noise mixing, beat detection, the single-rule
// model and the 1-D CNN. scripts/test_demo.py checks every output against the Python pipeline.
"use strict";

const mean = (x) => { let s = 0; for (const v of x) s += v; return s / x.length; };
const median = (x) => {
  const s = Float64Array.from(x).sort(), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
const sigmoid = (z) => 1 / (1 + Math.exp(-z));

// Power-based SNR, as in src/ecgrobust/noise.py
function addNoise(signal, noise, snrDb) {
  const ms = mean(signal), mn = mean(noise), n = signal.length;
  let ps = 0, pn = 0;
  for (let i = 0; i < n; i++) { ps += (signal[i] - ms) ** 2; pn += (noise[i] - mn) ** 2; }
  if (ps <= 0 || pn <= 0) return Float32Array.from(signal);
  const gain = Math.sqrt(ps / (pn * 10 ** (snrDb / 10)));
  return Float32Array.from(signal, (v, i) => v + gain * (noise[i] - mn));
}

function oddExtend(x, edge) {
  const n = x.length, out = new Float64Array(n + 2 * edge);
  for (let i = 0; i < edge; i++) {
    out[i] = 2 * x[0] - x[edge - i];
    out[n + edge + i] = 2 * x[n - 1] - x[n - 2 - i];
  }
  out.set(x, edge);
  return out;
}

function forwardBackward(x, edge, pass) {
  const ext = oddExtend(x, edge);
  const back = pass(pass(ext).reverse()).reverse();
  return back.slice(edge, edge + x.length);
}

// scipy.signal.sosfiltfilt with the filter's own coefficients and initial state
function highpass(x, sos, zi) {
  return forwardBackward(x, 18, (u) => {
    let y = Float64Array.from(u);
    sos.forEach(([b0, b1, b2, , a1, a2], k) => {
      const x0 = u[0];
      let z0 = zi[k][0] * x0, z1 = zi[k][1] * x0;
      for (let i = 0; i < y.length; i++) {
        const v = y[i], o = b0 * v + z0;
        z0 = b1 * v - a1 * o + z1;
        z1 = b2 * v - a2 * o;
        y[i] = o;
      }
    });
    return y;
  });
}

// NeuroKit2's powerline smoother: a moving average one 50 Hz period long, run forward and backward
function powerline(x, width) {
  return forwardBackward(x, 3 * width, (u) => {
    const y = new Float64Array(u.length);
    for (let i = 0; i < u.length; i++) {
      let s = 0;
      for (let k = 0; k < width; k++) s += u[Math.max(0, i - k)];
      y[i] = s / width;
    }
    return y;
  });
}

const cleanEcg = (x, demo) => powerline(highpass(x, demo.sos, demo.zi), Math.floor(demo.fs / 50));

// Is the trace upside down? Median over 2 s windows of the value with the largest square.
function isInverted(clean, fs) {
  const w = 2 * fs, m = mean(clean), x = clean.map((v) => v - m), picks = [];
  let best = -1;
  for (let s = 0; s + w <= x.length; s++) {
    if (best < s) {
      best = s;
      for (let i = s + 1; i < s + w; i++) if (x[i] * x[i] > x[best] * x[best]) best = i;
    } else if (x[s + w - 1] ** 2 > x[best] ** 2) best = s + w - 1;
    picks.push(x[best]);
  }
  return median(picks) < 0;
}

function boxcar(x, size) {
  const n = x.length, left = size >> 1, out = new Float64Array(n);
  const at = (i) => x[Math.min(n - 1, Math.max(0, i))];
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let k = i - left; k < i - left + size; k++) s += at(k);
    out[i] = s / size;
  }
  return out;
}

function mostProminentPeak(x) {
  const last = x.length - 1;
  let best = -1, bestProm = -Infinity;
  for (let i = 1; i < last; i++) {
    if (!(x[i - 1] < x[i])) continue;
    let ahead = i + 1;
    while (ahead < last && x[ahead] === x[i]) ahead++;
    if (x[ahead] < x[i]) {
      const p = (i + ahead - 1) >> 1;
      let lo = x[p], hi = x[p];
      for (let k = p; k >= 0 && x[k] <= x[p]; k--) lo = Math.min(lo, x[k]);
      for (let k = p; k <= last && x[k] <= x[p]; k++) hi = Math.min(hi, x[k]);
      const prom = x[p] - Math.max(lo, hi);
      if (prom > bestProm) { bestProm = prom; best = p; }
      i = ahead;
    }
  }
  return best;
}

// NeuroKit2 0.3.0 default R-peak detector (MIT license, Makowski et al., https://github.com/neuropsychology/NeuroKit)
function findBeats(x, demo) {
  const fs = demo.fs;
  let clean = cleanEcg(x, demo);
  if (isInverted(clean, fs)) {
    const m = mean(x);
    clean = cleanEcg(Float64Array.from(x, (v) => -v + 2 * m), demo);
  }
  const n = clean.length, grad = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    grad[i] = Math.abs(i === 0 ? clean[1] - clean[0] : i === n - 1 ? clean[n - 1] - clean[n - 2] : (clean[i + 1] - clean[i - 1]) / 2);
  }
  const smooth = boxcar(grad, Math.round(0.1 * fs)), avg = boxcar(smooth, Math.round(0.75 * fs));
  const on = smooth.map((v, i) => (v > 1.5 * avg[i] ? 1 : 0)), beg = [];
  let end = [];
  for (let i = 0; i < n - 1; i++) {
    if (!on[i] && on[i + 1]) beg.push(i);
    if (on[i] && !on[i + 1]) end.push(i);
  }
  if (!beg.length) return [];
  end = end.filter((e) => e > beg[0]);
  const k = Math.min(beg.length, end.length);
  let len = 0;
  for (let i = 0; i < k; i++) len += end[i] - beg[i];
  const minLen = (len / k) * 0.4, delay = Math.round(0.3 * fs), peaks = [0];
  for (let i = 0; i < k; i++) {
    if (end[i] - beg[i] < minLen) continue;
    const p = mostProminentPeak(clean.subarray(beg[i], end[i]));
    if (p >= 0 && beg[i] + p - peaks[peaks.length - 1] > delay) peaks.push(beg[i] + p);
  }
  return peaks.slice(1);
}

// Pair beats within the tolerance, as in features.match_beats
function matchBeats(ref, test, tol) {
  let i = 0, j = 0;
  const kept = [], extra = [], missed = [];
  while (i < ref.length && j < test.length) {
    const d = test[j] - ref[i];
    if (Math.abs(d) <= tol) { kept.push(test[j++]); i++; } else if (d < 0) extra.push(test[j++]); else missed.push(ref[i++]);
  }
  return { kept, extra: extra.concat(test.slice(j)), missed: missed.concat(ref.slice(i)) };
}

// RMSSD / mean RR, or null when there are too few beats
function irregularity(peaks, demo) {
  const r = demo.rr;
  if (peaks.length < r.min_beats) return null;
  const rr = peaks.slice(1).map((p, i) => ((p - peaks[i]) / demo.fs) * 1000);
  const ok = rr.map((v) => v >= r.rr_min_ms && v <= r.rr_max_ms), v = rr.filter((_, i) => ok[i]), d = [];
  for (let i = 1; i < rr.length; i++) if (ok[i] && ok[i - 1]) d.push(rr[i] - rr[i - 1]);
  if (v.length < 4 || d.length < 2) return null;
  return Math.sqrt(mean(d.map((e) => e * e))) / mean(v);
}

function ruleProbability(peaks, demo) {
  const c = demo.calibration.rule, raw = irregularity(peaks, demo);
  return sigmoid((c.a * ((raw === null ? demo.rule_fill : raw) - c.mu)) / c.sd + c.b);
}

function conv(x, nIn, layer, weights, stride, pad) {
  const [nOut, , k] = layer.w, len = x.length / nIn, outLen = Math.floor((len + 2 * pad - k) / stride) + 1;
  const bias = layer.at + nOut * nIn * k, y = new Float32Array(nOut * outLen), acc = new Float64Array(outLen);
  for (let o = 0; o < nOut; o++) {
    acc.fill(weights[bias + o]);
    for (let c = 0; c < nIn; c++) {
      for (let j = 0; j < k; j++) {
        const w = weights[layer.at + (o * nIn + c) * k + j], off = j - pad, u = c * len + off;
        const from = Math.max(0, Math.ceil(-off / stride)), to = Math.min(outLen, Math.ceil((len - off) / stride));
        for (let t = from, q = u + from * stride; t < to; t++, q += stride) acc[t] += w * x[q];
      }
    }
    y.set(acc, o * outLen);
  }
  return y;
}

const relu = (x) => { for (let i = 0; i < x.length; i++) if (x[i] < 0) x[i] = 0; return x; };

function cnnWindow(x, demo, weights) {
  const layers = demo.layers;
  let at = 0, ch = layers[0].w[0];
  const first = relu(conv(x, 1, layers[at++], weights, 2, 7)), p = demo.stem_pool;
  const len = first.length / ch, pooled = Math.floor(len / p);
  let h = new Float32Array(ch * pooled);
  for (let c = 0; c < ch; c++) {
    for (let t = 0; t < pooled; t++) {
      let m = -Infinity;
      for (let j = 0; j < p; j++) m = Math.max(m, first[c * len + t * p + j]);
      h[c * pooled + t] = m;
    }
  }
  demo.strides.forEach((stride, b) => {
    const l1 = layers[at++], l2 = layers[at++], out = l1.w[0];
    const body = conv(relu(conv(h, ch, l1, weights, stride, 4)), out, l2, weights, 1, 4);
    const skip = demo.skip[b] ? conv(h, ch, layers[at++], weights, stride, 0) : h;
    for (let i = 0; i < body.length; i++) body[i] += skip[i];
    h = relu(body);
    ch = out;
  });
  const lin = layers[at], n = h.length / ch;
  let z = weights[lin.at + ch];
  for (let c = 0; c < ch; c++) z += weights[lin.at + c] * mean(h.subarray(c * n, (c + 1) * n));
  return sigmoid(z);
}

function cnnProbability(x, demo, weights) {
  const win = demo.window_s * demo.fs, stride = demo.stride_s * demo.fs, probs = [];
  for (let s = 0; s + win <= x.length; s += stride) {
    const w = x.subarray(s, s + win), med = median(w), m = mean(w);
    const sd = Math.sqrt(mean(w.map((v) => (v - m) ** 2)));
    probs.push(cnnWindow(w.map((v) => (v - med) / (sd + 1e-6)), demo, weights));
  }
  const c = demo.calibration.cnn, raw = Math.min(1 - 1e-6, Math.max(1e-6, mean(probs)));
  return sigmoid(c.a * Math.log(raw / (1 - raw)) + c.b);
}

async function loadDemo(base) {
  const get = async (f) => {
    const r = await fetch(base + f);
    if (!r.ok) throw new Error(f + " " + r.status);
    return r;
  };
  const [demo, sig, cnn] = await Promise.all([
    get("demo.json").then((r) => r.json()), get("signals.bin").then((r) => r.arrayBuffer()), get("cnn.bin").then((r) => r.arrayBuffer())]);
  const all = new Float32Array(sig), n = demo.n, per = 1 + demo.noise.length;
  demo.records.forEach((rec, i) => {
    rec.signal = all.subarray(i * per * n, (i * per + 1) * n);
    rec.noise = {};
    demo.noise.forEach((name, k) => { rec.noise[name] = all.subarray((i * per + 1 + k) * n, (i * per + 2 + k) * n); });
  });
  return { demo, weights: new Float32Array(cnn) };
}

function corrupt(rec, noise, snr) {
  return snr === null ? Float32Array.from(rec.signal) : addNoise(rec.signal, rec.noise[noise], snr);
}
