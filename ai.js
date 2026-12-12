// Transformers.js models: CLIP identifier, OWL-ViT open-vocabulary finder, depth, Florence-2 describer.
import * as Store from './store.js';

let T = null, src = null, devicePromise = null;
export const info = { device: '?', clipId: '', clipDtype: '' };

export async function lib(transformersUrl) {
  if (T) return T;
  src = transformersUrl || src;
  T = await import(src);
  T.env.allowLocalModels = false;
  T.env.useBrowserCache = true;
  try { T.env.useWasmCache = true; } catch {}
  return T;
}

export function webgpuDevice() {
  if (!devicePromise) devicePromise = (async () => {
    try { if (navigator.gpu) { const a = await navigator.gpu.requestAdapter(); if (a) return 'webgpu'; } } catch {}
    return 'wasm';
  })();
  return devicePromise;
}

function progressAgg(onProgress) {
  const files = {};
  return p => {
    if (!onProgress) return;
    if (p.status === 'progress_total') { onProgress(p.progress / 100, p.loaded, p.total); return; }
    if (p.status === 'progress' && p.file) {
      files[p.file] = [p.loaded || 0, p.total || 0];
      let l = 0, t = 0; for (const k in files) { l += files[k][0]; t += files[k][1]; }
      if (t) onProgress(l / t, l, t);
    }
  };
}

// Try a list of {device, dtype} options until one loads.
async function tryLoad(fn, attempts) {
  let err;
  for (const a of attempts) {
    try { const m = await fn(a); return { m, a }; } catch (e) { err = e; console.warn('load attempt failed', a, e); }
  }
  throw err || new Error('model failed to load');
}
async function attemptsFor(kind) {
  const dev = forceWasm ? 'wasm' : await webgpuDevice();
  const list = [];
  if (dev === 'webgpu') list.push({ device: 'webgpu', dtype: kind === 'florence' ? { embed_tokens: 'fp16', vision_encoder: 'fp16', encoder_model: 'q4', decoder_model_merged: 'q4' } : 'fp16' });
  if (dev === 'webgpu' && kind === 'depth') list.push({ device: 'webgpu', dtype: 'fp32' });
  list.push({ device: 'wasm', dtype: 'q8' });
  return list;
}

// fp16 tensors can arrive as Uint16Array bits on some browsers.
function toF32(data) {
  if (data instanceof Float32Array) return data;
  if (typeof Float16Array !== 'undefined' && data instanceof Float16Array) return Float32Array.from(data);
  if (data instanceof Uint16Array) {
    const out = new Float32Array(data.length);
    for (let i = 0; i < data.length; i++) {
      const h = data[i], s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
      out[i] = e === 0 ? s * Math.pow(2, -14) * (f / 1024) : e === 31 ? (f ? NaN : s * Infinity) : s * Math.pow(2, e - 15) * (1 + f / 1024);
    }
    return out;
  }
  return Float32Array.from(data);
}
function normRows(arr, D) {
  const n = arr.length / D;
  for (let r = 0; r < n; r++) {
    let s = 0; const o = r * D;
    for (let i = 0; i < D; i++) s += arr[o + i] * arr[o + i];
    s = 1 / Math.sqrt(s || 1);
    for (let i = 0; i < D; i++) arr[o + i] *= s;
  }
  return arr;
}

// ---------------- CLIP identifier ----------------
export const clip = { ready: false, loading: false, id: null, D: 0, N: 0, emb: null, ms: 0, textReady: false };
let tok = null, proc = null, vis = null, txt = null, clipPromise = null, clipAttempt = null, forceWasm = false;
export function setForceWasm(v) { forceWasm = !!v; }

export async function loadClip(id, onProgress) {
  if (clip.ready && clip.id === id) return clip;
  if (clipPromise && clip.id === id) return clipPromise;
  await disposeClip();
  clip.id = id; clip.loading = true;
  clipPromise = (async () => {
    await lib();
    const pcb = progressAgg(onProgress);
    tok = await T.AutoTokenizer.from_pretrained(id);
    proc = await T.AutoProcessor.from_pretrained(id);
    const r = await tryLoad(a => T.CLIPVisionModelWithProjection.from_pretrained(id, { ...a, progress_callback: pcb }), await attemptsFor('clip'));
    vis = r.m; clipAttempt = r.a;
    info.device = r.a.device; info.clipId = id; info.clipDtype = String(r.a.dtype);
    clip.ready = true; clip.loading = false;
    return clip;
  })();
  try { return await clipPromise; } catch (e) { clip.loading = false; clipPromise = null; clip.id = null; throw e; }
}
async function disposeClip() {
  for (const m of [vis, txt]) { try { await m?.dispose(); } catch {} }
  vis = txt = tok = proc = null; clip.ready = false; clip.textReady = false; clip.emb = null; clip.N = 0;
}

async function textModel(onProgress) {
  if (!txt) txt = await T.CLIPTextModelWithProjection.from_pretrained(clip.id, { ...clipAttempt, progress_callback: progressAgg(onProgress) });
  return txt;
}
export async function freeText() { try { await txt?.dispose(); } catch {} txt = null; }
async function textEmbed(texts) {
  await textModel();
  const inputs = tok(texts, { padding: true, truncation: true });
  const { text_embeds } = await txt(inputs);
  const D = text_embeds.dims[text_embeds.dims.length - 1];
  return { data: normRows(toF32(text_embeds.data).slice(), D), D };
}

function hashStr(s) { let h = 2166136261; for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); } return (h >>> 0).toString(36); }

// Build (or load cached) text embeddings for the label list.
export async function buildLabels(names, onProgress) {
  const key = 'temb:' + clip.id + ':' + hashStr(names.join('\n'));
  const cached = await Store.get(key);
  if (cached && cached.N === names.length) { clip.emb = cached.emb; clip.D = cached.D; clip.N = cached.N; clip.textReady = true; onProgress?.(1); return true; }
  await textModel(f => onProgress?.(f * 0.3));
  const B = 32; let D = 0, out = null;
  for (let i = 0; i < names.length; i += B) {
    const batch = names.slice(i, i + B).map(n => 'a photo of a ' + n + '.');
    const r = await textEmbed(batch);
    if (!out) { D = r.D; out = new Float32Array(names.length * D); }
    out.set(r.data, i * D);
    onProgress?.(0.3 + 0.7 * Math.min(1, (i + B) / names.length));
    await new Promise(r => setTimeout(r, 0));
  }
  clip.emb = out; clip.D = D; clip.N = names.length; clip.textReady = true;
  for (const k of await Store.keys()) if (String(k).startsWith('temb:' + clip.id + ':')) await Store.del(k);
  await Store.set(key, { emb: out, D, N: names.length });
  await freeText();
  return true;
}
export async function embedTexts(names) { const r = (await textEmbed(names.map(n => 'a photo of a ' + n + '.'))).data; await freeText(); return r; }

export async function embedImage(canvas) {
  const t0 = performance.now();
  const image = T.RawImage.fromCanvas(canvas);
  const inputs = await proc(image);
  const { image_embeds } = await vis(inputs);
  const D = image_embeds.dims[image_embeds.dims.length - 1];
  const e = normRows(toF32(image_embeds.data).slice(0, D), D);
  const ms = performance.now() - t0; clip.ms = clip.ms ? clip.ms * 0.8 + ms * 0.2 : ms;
  return e;
}
// Cosine similarity of an image embedding against label rows (all, or a list of indices).
export function cosines(e, idxs) {
  const D = clip.D, E = clip.emb;
  if (!idxs) { const out = new Float32Array(clip.N); for (let r = 0; r < clip.N; r++) { let s = 0; const o = r * D; for (let i = 0; i < D; i++) s += e[i] * E[o + i]; out[r] = s; } return out; }
  const out = new Float32Array(idxs.length);
  for (let k = 0; k < idxs.length; k++) { let s = 0; const o = idxs[k] * D; for (let i = 0; i < D; i++) s += e[i] * E[o + i]; out[k] = s; }
  return out;
}
export function cos(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }

// ---------------- OWL-ViT finder ----------------
let owl = null, owlP = null; export const owlInfo = { ready: false, ms: 0, device: '' };
export async function loadOwl(id, onProgress) {
  if (owl) return owl;
  if (!owlP) owlP = (async () => {
    await lib();
    const r = await tryLoad(a => T.pipeline('zero-shot-object-detection', id, { ...a, progress_callback: progressAgg(onProgress) }), await attemptsFor('owl'));
    owl = r.m; owlInfo.ready = true; owlInfo.device = r.a.device; return owl;
  })();
  try { return await owlP; } catch (e) { owlP = null; throw e; }
}
export async function find(canvas, words, threshold = 0.12) {
  const t0 = performance.now();
  const out = await owl(T.RawImage.fromCanvas(canvas), words, { threshold, top_k: 20 });
  owlInfo.ms = performance.now() - t0;
  const W = canvas.width, H = canvas.height;
  return out.map(o => ({ label: o.label, score: o.score, x: o.box.xmin / W, y: o.box.ymin / H, w: (o.box.xmax - o.box.xmin) / W, h: (o.box.ymax - o.box.ymin) / H }));
}
export async function unloadOwl() { try { await owl?.dispose(); } catch {} owl = null; owlP = null; owlInfo.ready = false; }

// ---------------- Depth ----------------
let depth = null, depthP = null; export const depthInfo = { ready: false, ms: 0, id: '' };
export async function loadDepth(ids, onProgress) {
  if (depth) return depth;
  if (!depthP) depthP = (async () => {
    await lib(); let err;
    for (const id of ids) {
      try { const r = await tryLoad(a => T.pipeline('depth-estimation', id, { ...a, progress_callback: progressAgg(onProgress) }), await attemptsFor('depth')); depth = r.m; depthInfo.ready = true; depthInfo.id = id; return depth; }
      catch (e) { err = e; }
    }
    throw err;
  })();
  try { return await depthP; } catch (e) { depthP = null; throw e; }
}
// Returns nearness map 0..1 (1 = closest).
export async function runDepth(canvas) {
  const t0 = performance.now();
  const out = await depth(T.RawImage.fromCanvas(canvas));
  const im = out.depth; const n = im.width * im.height; const ch = im.channels || 1;
  const near = new Float32Array(n); let mn = 255, mx = 0;
  for (let i = 0; i < n; i++) { const v = im.data[i * ch]; near[i] = v; if (v < mn) mn = v; if (v > mx) mx = v; }
  const sc = 1 / Math.max(1, mx - mn); for (let i = 0; i < n; i++) near[i] = (near[i] - mn) * sc;
  depthInfo.ms = performance.now() - t0;
  return { near, w: im.width, h: im.height };
}
export async function unloadDepth() { try { await depth?.dispose(); } catch {} depth = null; depthP = null; depthInfo.ready = false; }

// ---------------- Florence-2 "What is this?" ----------------
let flo = null, floProc = null, floP = null; export const floInfo = { ready: false, ms: 0 };
export async function loadFlorence(id, onProgress) {
  if (flo) return flo;
  if (!floP) floP = (async () => {
    await lib();
    const r = await tryLoad(a => T.Florence2ForConditionalGeneration.from_pretrained(id, { ...a, progress_callback: progressAgg(onProgress) }), await attemptsFor('florence'));
    floProc = await T.AutoProcessor.from_pretrained(id);
    flo = r.m; floInfo.ready = true; return flo;
  })();
  try { return await floP; } catch (e) { floP = null; throw e; }
}
export async function describe(canvas) {
  const t0 = performance.now();
  const task = '<DETAILED_CAPTION>';
  const image = T.RawImage.fromCanvas(canvas);
  const prompts = floProc.construct_prompts(task);
  const inputs = await floProc(image, prompts);
  const ids = await flo.generate({ ...inputs, max_new_tokens: 64 });
  const text = floProc.batch_decode(ids, { skip_special_tokens: false })[0];
  const res = floProc.post_process_generation(text, task, image.size);
  floInfo.ms = performance.now() - t0;
  return String(res[task] || text).replace(/<[^>]+>/g, '').trim();
}
export async function unloadFlorence() { try { await flo?.dispose(); } catch {} flo = null; floProc = null; floP = null; floInfo.ready = false; }
