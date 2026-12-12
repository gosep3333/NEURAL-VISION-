// Neuronal Vision 2.0: live on-device detection, tracking, identification and more.
import { LABELS, GROUPS } from './labels.js';
import * as Store from './store.js';
import * as MP from './mp.js';
import * as AI from './ai.js';

// ---------------- configuration ----------------
const DEFAULT_SOURCES = {
  mediapipe: 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3',
  transformers: 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js',
  faceapi: 'https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.15',
  detectors: {
    lite0: 'https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite',
    lite2: 'https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite2/float16/1/efficientdet_lite2.tflite',
    lite2f32: 'https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite2/float32/1/efficientdet_lite2.tflite'
  },
  pose: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
  hands: 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
  face: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
  clip: { b32: 'Xenova/clip-vit-base-patch32', b16: 'Xenova/clip-vit-base-patch16' },
  owl: 'Xenova/owlvit-base-patch32',
  depth: ['onnx-community/depth-anything-v2-small', 'Xenova/depth-anything-small-hf'],
  describe: 'onnx-community/Florence-2-base-ft'
};
const DET_INFO = {
  lite0: { name: 'Fast', sub: 'EfficientDet-Lite0 · FP16 · 320 px', score: 25.7, size: '≈7 MB' },
  lite2: { name: 'Accurate', sub: 'EfficientDet-Lite2 · FP16 · 448 px', score: 33.9, size: '≈12 MB' },
  lite2f32: { name: 'Max', sub: 'EfficientDet-Lite2 · FP32 · 448 px', score: 34.0, size: '≈23 MB' }
};
const DEF = { camRes: '1080', mode: 'detect', det: 'lite2', conf: 0.4, cap: 1280, auto: true, id: true, clip: 'b32', strict: 0.5, far: false, dist: false, outline: true, faceMesh: true, memory: true, debug: false, find: 'keys, headphones, water bottle' };
const S = Object.assign({}, DEF, Store.loadJSON('nv-settings', {}));
let SRC = mergeSources(Store.loadJSON('nv-sources', null));
const READY = Store.loadJSON('nv-ready', {});
let BENCH = Store.loadJSON('nv-bench', {});
function mergeSources(o) { const s = JSON.parse(JSON.stringify(DEFAULT_SOURCES)); if (o && typeof o === 'object') for (const k in o) s[k] = (o[k] && typeof o[k] === 'object' && !Array.isArray(o[k])) ? Object.assign(s[k] || {}, o[k]) : o[k]; return s; }
const saveS = () => Store.saveJSON('nv-settings', S);
const markReady = (k) => { READY[k] = Date.now(); Store.saveJSON('nv-ready', READY); renderOffline(); };

// ---------------- DOM ----------------
const $ = s => document.querySelector(s);
const video = $('#video'), overlay = $('#overlay'), octx = overlay.getContext('2d'), freezeC = $('#freeze');
const cap = document.createElement('canvas'); const cctx = cap.getContext('2d');
const tileC = document.createElement('canvas'); const tctx = tileC.getContext('2d');
const cropC = document.createElement('canvas'); cropC.width = cropC.height = 224; const crctx = cropC.getContext('2d', { willReadFrequently: true });
const smallC = document.createElement('canvas'); const sctx = smallC.getContext('2d', { willReadFrequently: true });
const depthC = document.createElement('canvas'); const dctx = depthC.getContext('2d');
const owlC = document.createElement('canvas'); const owctx = owlC.getContext('2d');
const faceC = document.createElement('canvas'); const fctx = faceC.getContext('2d');

function toast(msg, ms = 3200) { const d = document.createElement('div'); d.className = 'toast'; d.textContent = msg; $('#toasts').appendChild(d); setTimeout(() => d.remove(), ms); }
function setStatus(t, cls = '') { const p = $('#status'); p.textContent = t; p.className = 'pill ' + cls; }
const loads = new Map();
function loadProgress(key, label, frac) {
  if (frac == null || frac >= 1) loads.delete(key); else loads.set(key, label + ' ' + Math.round(frac * 100) + '%');
  updateStatus();
}
function updateStatus() {
  if (loads.size) { setStatus([...loads.values()][0] + (loads.size > 1 ? ' +' + (loads.size - 1) : ''), 'warn'); return; }
  if (!detector) { setStatus(running ? 'Loading detector…' : 'Ready to start'); return; }
  setStatus((navigator.onLine ? 'Live' : 'Offline') + ' · ' + DET_INFO[S.det].name + (S.id && AI.clip.textReady ? ' · ' + NAMES.length + ' labels' : ''), 'ok');
}
const errMsg = e => { const m = (e && (e.message || e.name)) || String(e); return /failed to fetch|networkerror|load failed/i.test(m) ? 'could not download (needs internet the first time)' : m; };
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

// ---------------- labels ----------------
const PRETTY = { 'cell phone': 'phone', tv: 'TV', 'hair drier': 'hair dryer', 'sports ball': 'ball', 'dining table': 'table', 'potted plant': 'plant' };
const GENERIC = { mouse: 'computer mouse', remote: 'remote control', tv: 'television', 'cell phone': 'mobile phone', 'sports ball': 'ball', 'hair drier': 'hair dryer', keyboard: 'computer keyboard', person: 'person' };
const COCO_GROUPS = {
  bicycle: ['vehicle', 'sports'], car: ['vehicle'], motorcycle: ['vehicle'], airplane: ['vehicle'], bus: ['vehicle'], train: ['vehicle'], truck: ['vehicle'], boat: ['vehicle'],
  'traffic light': ['street'], 'fire hydrant': ['street'], 'stop sign': ['street', 'sign_text'], 'parking meter': ['street'], bench: ['street', 'furniture', 'garden'],
  bird: ['bird', 'pet'], cat: ['cat_breed', 'pet'], dog: ['dog_breed', 'pet'], horse: ['animal', 'pet'], sheep: ['animal'], cow: ['animal'], elephant: ['animal'], bear: ['animal', 'toys'], zebra: ['animal'], giraffe: ['animal'],
  backpack: ['bags'], umbrella: ['accessories', 'garden'], handbag: ['bags', 'accessories'], tie: ['clothing'], suitcase: ['bags'],
  frisbee: ['sports', 'toys'], skis: ['sports'], snowboard: ['sports'], 'sports ball': ['sports', 'toys'], kite: ['toys', 'sports'], 'baseball bat': ['sports'], 'baseball glove': ['sports'], skateboard: ['sports'], surfboard: ['sports'], 'tennis racket': ['sports'],
  bottle: ['drink', 'kitchenware', 'snack', 'bathroom', 'beauty', 'cleaning'], 'wine glass': ['tableware', 'drink'], cup: ['tableware', 'drink', 'kitchenware'], fork: ['tableware'], knife: ['tableware', 'kitchenware', 'tools'], spoon: ['tableware', 'kitchenware'], bowl: ['tableware', 'food_dish', 'kitchenware', 'fruit', 'snack'],
  banana: ['fruit'], apple: ['fruit'], sandwich: ['food_dish', 'bakery_sweets'], orange: ['fruit'], broccoli: ['vegetable'], carrot: ['vegetable'], 'hot dog': ['food_dish'], pizza: ['food_dish'], donut: ['bakery_sweets'], cake: ['bakery_sweets'],
  chair: ['furniture'], couch: ['furniture'], 'potted plant': ['plant', 'flower', 'decor'], bed: ['furniture'], 'dining table': ['furniture', 'food_dish', 'tableware'], toilet: ['bathroom'],
  tv: ['tv_media', 'computer'], laptop: ['computer'], mouse: ['computer', 'pet'], remote: ['tv_media', 'gaming', 'audio'], keyboard: ['computer', 'music'], 'cell phone': ['phone', 'tablet_reader', 'gaming', 'camera_photo', 'audio'],
  microwave: ['kitchen_appliance', 'home_appliance'], oven: ['kitchen_appliance', 'home_appliance'], toaster: ['kitchen_appliance'], sink: ['bathroom', 'kitchenware'], refrigerator: ['home_appliance', 'kitchen_appliance'],
  book: ['books_media', 'office', 'stationery_school', 'religious'], clock: ['decor', 'sign_text', 'accessories'], vase: ['decor', 'flower', 'plant'], scissors: ['office', 'tools', 'kitchenware'], 'teddy bear': ['toys'], 'hair drier': ['bathroom', 'beauty'], toothbrush: ['bathroom']
};
const SIZE_M = { person: 1.7, bicycle: 1.7, car: 4.5, motorcycle: 2.1, bus: 12, truck: 8, boat: 6, 'traffic light': 0.9, 'stop sign': 0.75, bench: 1.5, bird: 0.25, cat: 0.45, dog: 0.7, horse: 2.2, sheep: 1.2, cow: 2.2, backpack: 0.48, umbrella: 1, handbag: 0.35, suitcase: 0.65, 'sports ball': 0.22, skateboard: 0.8, 'tennis racket': 0.68, bottle: 0.25, 'wine glass': 0.2, cup: 0.1, fork: 0.19, knife: 0.22, spoon: 0.17, bowl: 0.16, banana: 0.19, apple: 0.08, orange: 0.08, pizza: 0.3, donut: 0.09, chair: 0.9, couch: 2, 'potted plant': 0.5, bed: 2, 'dining table': 1.5, toilet: 0.75, tv: 1.1, laptop: 0.34, mouse: 0.11, remote: 0.18, keyboard: 0.44, 'cell phone': 0.15, microwave: 0.5, toaster: 0.3, refrigerator: 1.8, book: 0.23, clock: 0.3, vase: 0.3, scissors: 0.2, 'teddy bear': 0.35, toothbrush: 0.19 };

let NAMES = [], GIDX = [], GNAMES = [...GROUPS, 'generic', 'custom'];
const candCache = new Map();
function buildLabelList(extra) {
  NAMES = LABELS.map(l => l[0]); GIDX = LABELS.map(l => l[1]);
  const lower = new Map(NAMES.map((n, i) => [n.toLowerCase(), i]));
  const add = (n, g) => { const k = n.toLowerCase(); if (lower.has(k)) return; lower.set(k, NAMES.length); NAMES.push(n); GIDX.push(GNAMES.indexOf(g)); };
  for (const c of Object.keys(COCO_GROUPS).concat(['person'])) add(GENERIC[c] || c, 'generic');
  for (const n of extra) if (n.trim()) add(n.trim(), 'custom');
  NAMES._lower = lower; candCache.clear();
}
function genericIdx(cls) { return NAMES._lower.get((GENERIC[cls] || cls).toLowerCase()); }
function candFor(cls) {
  if (candCache.has(cls)) return candCache.get(cls);
  const gs = new Set((COCO_GROUPS[cls] || []).map(g => GNAMES.indexOf(g)));
  const custom = GNAMES.indexOf('custom'); const out = [];
  for (let i = 0; i < NAMES.length; i++) if (gs.has(GIDX[i]) || GIDX[i] === custom) out.push(i);
  const g = genericIdx(cls); if (g != null && !out.includes(g)) out.push(g);
  const arr = Int32Array.from(out); candCache.set(cls, arr); return arr;
}
// Decide a label from an image embedding. Hierarchical: only labels that fit the detector's class compete.
function decide(emb, cls) {
  const idxs = cls && COCO_GROUPS[cls] ? candFor(cls) : null;
  const c = AI.cosines(emb, idxs);
  let mx = -9; for (let i = 0; i < c.length; i++) if (c[i] > mx) mx = c[i];
  const ex = new Float32Array(c.length); let sum = 0;
  for (let i = 0; i < c.length; i++) { ex[i] = Math.exp(100 * (c[i] - mx)); sum += ex[i]; }
  const order = []; for (let k = 0; k < 5; k++) { let b = -1, bv = -1; for (let i = 0; i < ex.length; i++) if (ex[i] > bv && !order.includes(i)) { bv = ex[i]; b = i; } if (b < 0) break; order.push(b); }
  const top = order.map(k => { const i = idxs ? idxs[k] : k; return { i, name: NAMES[i], group: GNAMES[GIDX[i]], p: ex[k] / sum, cos: c[k] }; });
  const s = S.strict, minP = 0.25 + 0.4 * s, margin = 0.05 + 0.25 * s, minCos = 0.18 + 0.06 * s;
  const t0 = top[0], t1 = top[1] || { p: 0 };
  let accepted = !!t0 && t0.p >= minP && (t0.p - t1.p) >= margin && t0.cos >= minCos;
  if (cls && t0 && t0.i === genericIdx(cls)) accepted = false;
  return { top, accepted, label: t0?.name, group: t0?.group, p: t0?.p || 0, minP };
}

// ---------------- state ----------------
let running = false, frozen = false, stream = null, track = null, camZoom = null;
let zoomAll = 1, zoomHw = 1, zoomDig = 1, V = null;
let detector = null; const detCache = {};
let frameNo = 0, lastRvfc = 0;
const stats = { prevFps: 0, detMs: 0, detRate: 0, detTimes: [], poseMs: 0, handsMs: 0, faceMs: 0, procAvg: 0, lastDet: 0 };
const jobs = { id: false, find: false, depth: false, faces: false, edge: false };
let poses = [], handsLm = [], faceLm = [], depthMap = null, depthK = null, farStep = 0;
let mem = {}, things = [], faces = [], findWords = [], memDirty = false;
const degraded = [];
let paused = false;

// ---------------- tracker ----------------
const iou = (a, b) => { const x1 = Math.max(a.x, b.x), y1 = Math.max(a.y, b.y), x2 = Math.min(a.x + a.w, b.x + b.w), y2 = Math.min(a.y + a.h, b.y + b.h); const i = Math.max(0, x2 - x1) * Math.max(0, y2 - y1); return i / (a.w * a.h + b.w * b.h - i + 1e-9); };
class Tracker {
  constructor(maxMiss = 6) { this.tracks = []; this.next = 1; this.maxMiss = maxMiss; }
  clear() { this.tracks = []; }
  update(dets, region, now) {
    const pairs = [];
    this.tracks.forEach((t, ti) => dets.forEach((d, di) => { const v = iou(t.box, d); if (v > 0.25) pairs.push([v + (t.cls === d.label ? 0.15 : 0), ti, di]); }));
    pairs.sort((a, b) => b[0] - a[0]);
    const usedT = new Set(), usedD = new Set();
    for (const [, ti, di] of pairs) { if (usedT.has(ti) || usedD.has(di)) continue; usedT.add(ti); usedD.add(di); this.tracks[ti].hit(dets[di], now); }
    dets.forEach((d, di) => { if (!usedD.has(di)) this.tracks.push(newTrack(this.next++, d, now)); });
    for (const [ti, t] of this.tracks.entries()) {
      if (usedT.has(ti) || t.born === now) continue;
      const cx = t.box.x + t.box.w / 2, cy = t.box.y + t.box.h / 2;
      if (!region || (cx >= region.x && cx <= region.x + region.w && cy >= region.y && cy <= region.y + region.h)) t.miss++;
    }
    this.tracks = this.tracks.filter(t => t.miss <= (t.hits < 2 ? 1 : this.maxMiss));
  }
}
function newTrack(id, d, now) {
  const t = { id, box: { x: d.x, y: d.y, w: d.w, h: d.h }, disp: { x: d.x, y: d.y, w: d.w, h: d.h }, cls: d.label, votes: { [d.label]: d.score }, score: d.score, hits: 1, miss: 0, born: now, last: now, src: d.src || 'det' };
  t.hit = (dd, n) => {
    const a = 0.55, b = 0.4;
    t.box.x += (dd.x - t.box.x) * a; t.box.y += (dd.y - t.box.y) * a;
    t.box.w += (dd.w - t.box.w) * b; t.box.h += (dd.h - t.box.h) * b;
    for (const k in t.votes) t.votes[k] *= 0.9;
    t.votes[dd.label] = (t.votes[dd.label] || 0) + dd.score;
    let best = t.cls, bv = -1; for (const k in t.votes) if (t.votes[k] > bv) { bv = t.votes[k]; best = k; }
    if (best !== t.cls) { t.cls = best; t.idAt = 0; t.idAccepted = false; t.idLabel = null; }
    t.score = t.score * 0.6 + dd.score * 0.4; t.hits++; t.miss = 0; t.last = n;
  };
  return t;
}
const tracker = new Tracker(6), ftracker = new Tracker(4);
const confirmed = t => t.hits >= 2 || t.score > 0.62;

// ---------------- camera, geometry, zoom ----------------
async function startCamera() {
  const R = { '720': [1280, 720], '1080': [1920, 1080], '4k': [3840, 2160] }[S.camRes] || [1920, 1080];
  const tries = [
    { audio: false, video: { facingMode: { ideal: 'environment' }, width: { ideal: R[0] }, height: { ideal: R[1] }, frameRate: { ideal: 30 } } },
    { audio: false, video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } } },
    { audio: false, video: true }
  ];
  let err;
  for (const c of tries) { try { stream = await navigator.mediaDevices.getUserMedia(c); break; } catch (e) { err = e; } }
  if (!stream) throw err || new Error('Camera unavailable');
  video.srcObject = stream; await video.play().catch(() => {});
  track = stream.getVideoTracks()[0];
  const caps = track.getCapabilities ? track.getCapabilities() : {};
  camZoom = caps.zoom && caps.zoom.max > caps.zoom.min ? { min: caps.zoom.min, max: caps.zoom.max } : null;
  track.addEventListener('ended', () => { if (running) restartCamera(); });
  await new Promise(r => { if (video.videoWidth) r(); else video.addEventListener('loadedmetadata', r, { once: true }); });
  setZoom(zoomAll, true);
}
async function restartCamera() { try { stream?.getTracks().forEach(t => t.stop()); stream = null; await startCamera(); toast('Camera restarted'); } catch (e) { toast('Camera error: ' + e.message); } }
let zoomPending = false;
function setZoom(z, force) {
  z = Math.min(10, Math.max(1, +z));
  const changed = Math.abs(z - zoomAll) / zoomAll > 0.04;
  zoomAll = z;
  let hw = 1;
  if (camZoom) hw = Math.min(Math.max(z, camZoom.min), camZoom.max);
  zoomDig = Math.max(1, z / hw);
  if (camZoom && (Math.abs(hw - zoomHw) > 0.01 || force) && !zoomPending) {
    zoomPending = true;
    track.applyConstraints({ advanced: [{ zoom: hw }] }).then(() => { zoomHw = hw; }).catch(() => { camZoom = null; zoomHw = 1; zoomDig = zoomAll; video.style.transform = 'scale(' + zoomDig + ')'; }).finally(() => { zoomPending = false; });
  } else if (!camZoom) zoomHw = 1;
  video.style.transform = 'scale(' + zoomDig + ')';
  $('#zoom').value = z; $('#zoomOut').textContent = z.toFixed(1) + '×';
  if (changed || force) { tracker.clear(); ftracker.clear(); depthMap = null; }
}
function computeV() {
  const vw = video.videoWidth, vh = video.videoHeight; if (!vw) return null;
  const sw = innerWidth, sh = innerHeight;
  const s = Math.max(sw / vw, sh / vh) * zoomDig;
  const w = sw / s, h = sh / s;
  return { x: (vw - w) / 2, y: (vh - h) / 2, w, h, vw, vh, sw, sh };
}
function grab() {
  V = computeV(); if (!V) return false;
  const sc = Math.min(1, S.cap / Math.max(V.w, V.h));
  const W = Math.max(64, Math.round(V.w * sc)), H = Math.max(64, Math.round(V.h * sc));
  if (cap.width !== W || cap.height !== H) { cap.width = W; cap.height = H; }
  cctx.drawImage(video, V.x, V.y, V.w, V.h, 0, 0, W, H);
  return true;
}

// ---------------- detector ----------------
async function getDetector(key) {
  if (detCache[key]) return detCache[key];
  await MP.init(SRC.mediapipe);
  const d = await MP.makeDetector(SRC.detectors[key], f => loadProgress('det' + key, 'Detector', f));
  loadProgress('det' + key, '', 1);
  detCache[key] = d; markReady('det_' + key); return d;
}
async function useDetector(key) {
  try {
    const d = await getDetector(key);
    S.det = key; saveS(); detector = d; $('#sDet').value = key;
    for (const k in detCache) if (k !== key && !benchRunning) { try { detCache[k].close(); } catch {} delete detCache[k]; }
    updateStatus();
  } catch (e) { loadProgress('det' + key, '', 1); if (!detector && key !== 'lite0') return useDetector('lite0'); toast('Detector ' + errMsg(e), 7000); if (!detector) setStatus('Detector ' + errMsg(e), 'warn'); }
}
function mapDets(raw, ox, oy, sw, shh, W, H) {
  const out = [];
  for (const d of raw) {
    const c = d.categories?.[0]; const b = d.boundingBox; if (!c || !b) continue;
    if (c.score < S.conf) continue;
    out.push({ label: c.categoryName, score: c.score, x: (ox + b.originX * sw) / W, y: (oy + b.originY * shh) / H, w: (b.width * sw) / W, h: (b.height * shh) / H });
  }
  return out;
}

// ---------------- main frame loop ----------------
function onFrame(now) {
  const t = performance.now();
  if (lastRvfc) { const dt = t - lastRvfc; stats.prevFps = stats.prevFps ? stats.prevFps * 0.9 + (1000 / dt) * 0.1 : 1000 / dt; }
  lastRvfc = t;
  if (running && !frozen && !paused && detector && !document.hidden) {
    try { processFrame(t); } catch (e) { console.error(e); }
  }
  schedule();
}
function schedule() { if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(onFrame); else requestAnimationFrame(onFrame); }

function processFrame(now) {
  frameNo++;
  const t0 = performance.now();
  if (!grab()) return;
  const W = cap.width, H = cap.height;
  // detector: full frame, or a tile in Far mode
  let dets, region = null;
  if (S.far && farStep % 5 !== 0) {
    const k = (farStep % 5) - 1, tw = Math.round(W * 0.6), th = Math.round(H * 0.6);
    const ox = k % 2 ? W - tw : 0, oy = k > 1 ? H - th : 0;
    if (tileC.width !== tw || tileC.height !== th) { tileC.width = tw; tileC.height = th; }
    tctx.drawImage(cap, ox, oy, tw, th, 0, 0, tw, th);
    const a = performance.now(); const raw = MP.detect(detector, tileC); stats.detMs = ema(stats.detMs, performance.now() - a);
    dets = mapDets(raw, ox, oy, 1, 1, W, H); region = { x: ox / W, y: oy / H, w: tw / W, h: th / H };
  } else {
    const a = performance.now(); const raw = MP.detect(detector, cap); stats.detMs = ema(stats.detMs, performance.now() - a);
    dets = mapDets(raw, 0, 0, 1, 1, W, H);
  }
  farStep++;
  stats.detTimes.push(now); while (stats.detTimes.length && now - stats.detTimes[0] > 1000) stats.detTimes.shift();
  stats.detRate = stats.detTimes.length;
  tracker.update(dets, region, now);
  // people & dots models (synchronous, scheduled)
  const people = tracker.tracks.some(t => t.cls === 'person' && confirmed(t));
  if ((S.mode === 'people' || S.mode === 'dots') && MP.ready().pose && (people || frameNo % 10 === 0) && frameNo % 2 === 0) { const a = performance.now(); poses = MP.runPose(cap); stats.poseMs = ema(stats.poseMs, performance.now() - a); }
  else if (!(S.mode === 'people' || S.mode === 'dots')) poses = [];
  if (S.mode === 'dots' && S.faceMesh && people && !degraded.includes('faceMesh')) {
    if (MP.ready().hands && frameNo % 3 === 1) { const a = performance.now(); handsLm = MP.runHands(cap); stats.handsMs = ema(stats.handsMs, performance.now() - a); }
    if (MP.ready().face && frameNo % 3 === 2) { const a = performance.now(); faceLm = MP.runFace(cap); stats.faceMs = ema(stats.faceMs, performance.now() - a); }
  } else { handsLm = []; faceLm = []; }
  stats.procAvg = ema(stats.procAvg, performance.now() - t0, 0.05);
  autoFallback(now);
  // async jobs
  idJob(now); findJob(now); depthJob(now); facesJob(now); edgeJob(now); memoryUpdate(now);
}
const ema = (a, v, k = 0.15) => a ? a * (1 - k) + v * k : v;

let slowSince = 0, fastSince = 0;
function autoFallback(now) {
  if (!S.auto) return;
  if (stats.procAvg > 55) { slowSince ||= now; fastSince = 0; } else if (stats.procAvg < 28) { fastSince ||= now; slowSince = 0; } else { slowSince = 0; fastSince = 0; }
  if (slowSince && now - slowSince > 2500) {
    slowSince = 0; stats.procAvg = 0;
    if (S.mode === 'dots' && S.faceMesh && !degraded.includes('faceMesh')) { degraded.push('faceMesh'); toast('Phone is busy: paused face mesh and hands'); }
    else if (S.far) { S.far = false; $('#tFar').classList.remove('on'); toast('Phone is busy: Far mode off'); }
    else if (S.det === 'lite2f32') { toast('Phone is busy: switched to Accurate detector'); useDetector('lite2'); }
    else if (S.det === 'lite2') { toast('Phone is busy: switched to Fast detector'); useDetector('lite0'); }
  }
  if (fastSince && now - fastSince > 12000 && degraded.length) { fastSince = 0; const f = degraded.pop(); toast('Restored ' + (f === 'faceMesh' ? 'face mesh and hands' : f)); }
}

// ---------------- crops ----------------
function cropBox(b, pad = 0.12, size = 224, canvas = cropC, ctx = crctx) {
  const W = cap.width, H = cap.height;
  const cx = (b.x + b.w / 2) * W, cy = (b.y + b.h / 2) * H;
  let side = Math.max(b.w * W, b.h * H) * (1 + pad * 2); side = Math.min(side, Math.max(W, H));
  let x = cx - side / 2, y = cy - side / 2;
  if (canvas.width !== size) { canvas.width = canvas.height = size; }
  ctx.fillStyle = '#000'; ctx.fillRect(0, 0, size, size);
  ctx.drawImage(cap, x, y, side, side, 0, 0, size, size);
  return canvas;
}
function thumbOf(b) { const c = document.createElement('canvas'); cropBox(b, 0.1, 96, c, c.getContext('2d')); return c.toDataURL('image/jpeg', 0.62); }

// ---------------- identifier ----------------
function idPriority(t, now) {
  if (!confirmed(t) || t.cls === 'person' || t.src !== 'det') return -1;
  const age = now - (t.idAt || 0);
  if (!t.idAt) return 1e6 + t.box.w * t.box.h;
  if (age > (t.idAccepted ? 7000 : 2500)) return age + t.box.w * t.box.h * 1000;
  return -1;
}
async function idJob(now) {
  if (!S.id || !AI.clip.textReady || jobs.id) return;
  let best = null, bp = -1;
  for (const t of tracker.tracks) { const p = idPriority(t, now); if (p > bp) { bp = p; best = t; } }
  if (!best) return;
  jobs.id = true;
  try {
    const emb = await AI.embedImage(cropBox(best.box));
    applyId(best, emb, performance.now());
  } catch (e) { console.warn('identify', e); } finally { jobs.id = false; }
}
function applyId(t, emb, now) {
  const r = decide(emb, t.cls);
  t.idAt = now; t.emb = emb; t.idTop = r.top;
  const m = matchThing(emb); t.mine = m ? m.name : null;
  if (r.accepted) {
    if (t.idPending === r.label || r.p >= r.minP + 0.25) { t.idLabel = r.label; t.idGroup = r.group; t.idP = r.p; t.idAccepted = true; }
    t.idPending = r.label;
  } else { t.idPending = null; if (!t.idAccepted) t.idLabel = null; }
}
function finalLabel(t) {
  if (t.faceName && performance.now() - t.faceAt < 2500) return t.faceName;
  if (t.mine) return 'My ' + t.mine;
  if (t.src === 'find') return t.cls;
  if (t.idAccepted && t.idLabel) return t.idLabel;
  return PRETTY[t.cls] || t.cls;
}
function matchThing(emb) {
  let best = null, bs = 0;
  for (const th of things) for (const e of th.embs) { const c = AI.cos(emb, e); if (c > bs) { bs = c; best = th; } }
  return bs >= 0.88 ? best : null;
}
async function ensureIdentifier() {
  if (!S.id) return;
  const id = SRC.clip[S.clip] || SRC.clip.b32;
  markStage('identifier');
  try {
    await AI.lib(SRC.transformers);
    await AI.loadClip(id, f => loadProgress('clip', 'Identifier', f));
    loadProgress('clip', '', 1);
    await AI.buildLabels(NAMES, f => loadProgress('labels', 'Preparing labels', f));
    loadProgress('labels', '', 1);
    markReady('clip_' + S.clip);
    tracker.tracks.forEach(t => t.idAt = 0);
    updateStatus(); markStage('running');
  } catch (e) { markStage('running'); loadProgress('clip', '', 1); loadProgress('labels', '', 1); toast('Identifier failed to load: ' + errMsg(e), 6000); }
}

// ---------------- Find (open vocabulary) ----------------
async function findJob(now) {
  if (S.mode !== 'find' || !findWords.length || jobs.find || !AI.owlInfo.ready) return;
  jobs.find = true;
  try {
    const sc = Math.min(1, 768 / Math.max(cap.width, cap.height));
    owlC.width = Math.round(cap.width * sc); owlC.height = Math.round(cap.height * sc);
    owctx.drawImage(cap, 0, 0, owlC.width, owlC.height);
    const res = await AI.find(owlC, findWords, 0.1);
    ftracker.update(res.map(r => ({ ...r, src: 'find' })), null, performance.now());
  } catch (e) { console.warn('find', e); } finally { jobs.find = false; }
}
async function ensureFind() {
  markStage('find model');
  try { await AI.lib(SRC.transformers); await AI.loadOwl(SRC.owl, f => loadProgress('owl', 'Find model', f)); loadProgress('owl', '', 1); markReady('owl'); markStage('running'); }
  catch (e) { markStage('running'); loadProgress('owl', '', 1); toast('Find model failed: ' + errMsg(e), 6000); }
}

// ---------------- depth & distance ----------------
async function depthJob(now) {
  if (!(S.dist || S.mode === 'dots') || jobs.depth || !AI.depthInfo.ready) return;
  if (depthMap && now - depthMap.t < 300) return;
  jobs.depth = true;
  try {
    const sc = Math.min(1, 320 / Math.max(cap.width, cap.height));
    depthC.width = Math.round(cap.width * sc); depthC.height = Math.round(cap.height * sc);
    dctx.drawImage(cap, 0, 0, depthC.width, depthC.height);
    const d = await AI.runDepth(depthC); d.t = performance.now(); depthMap = d;
  } catch (e) { console.warn('depth', e); } finally { jobs.depth = false; }
}
async function ensureDepth() {
  markStage('depth model');
  try { await AI.lib(SRC.transformers); await AI.loadDepth(SRC.depth, f => loadProgress('depth', 'Depth model', f)); loadProgress('depth', '', 1); markReady('depth'); markStage('running'); }
  catch (e) { markStage('running'); loadProgress('depth', '', 1); toast('Depth model failed: ' + errMsg(e), 6000); }
}
function nearAt(x, y) {
  if (!depthMap) return null;
  const { near, w, h } = depthMap; const px = Math.min(w - 1, Math.max(0, Math.round(x * w))), py = Math.min(h - 1, Math.max(0, Math.round(y * h)));
  return near[py * w + px];
}
function sizeDistance(t) {
  const sz = SIZE_M[t.cls]; if (!sz || !V) return null;
  const b = t.box, m = 0.01; if (b.x < m || b.y < m || b.x + b.w > 1 - m || b.y + b.h > 1 - m) return null;
  const f = (Math.max(V.vw, V.vh) / 2) / Math.tan(35 * Math.PI / 180) * zoomHw;
  const bpx = Math.max(b.w * V.w, b.h * V.h); if (bpx < 4) return null;
  return sz * f / bpx;
}
function updateDistances() {
  if (!S.dist) return;
  let ks = [];
  for (const t of tracker.tracks) {
    t.dist = sizeDistance(t);
    if (t.dist && depthMap) { const n = nearAt(t.box.x + t.box.w / 2, t.box.y + t.box.h / 2); if (n > 0.05) ks.push(t.dist * n); }
  }
  ks.sort((a, b) => a - b); depthK = ks.length ? ks[ks.length >> 1] : null;
  if (depthK && depthMap) for (const t of tracker.tracks) if (!t.dist) { const n = nearAt(t.box.x + t.box.w / 2, t.box.y + t.box.h / 2); if (n > 0.05) t.dist = Math.min(40, depthK / n); }
}
const fmtDist = d => d < 1 ? '~' + Math.round(d * 100) + ' cm' : '~' + d.toFixed(d < 10 ? 1 : 0) + ' m';

// ---------------- object dots (edges) ----------------
let edgeRR = 0;
function edgeJob(now) {
  if (S.mode !== 'dots' || !S.outline || jobs.edge) return;
  const ts = tracker.tracks.filter(t => confirmed(t) && t.cls !== 'person');
  if (!ts.length) return;
  const t = ts[edgeRR++ % ts.length];
  if (t.edgeAt && now - t.edgeAt < 250) return;
  jobs.edge = true;
  try {
    const N = 72; smallC.width = smallC.height = N;
    const W = cap.width, H = cap.height, b = t.box;
    sctx.drawImage(cap, b.x * W, b.y * H, Math.max(2, b.w * W), Math.max(2, b.h * H), 0, 0, N, N);
    const px = sctx.getImageData(0, 0, N, N).data; const g = new Float32Array(N * N);
    for (let i = 0; i < N * N; i++) g[i] = px[i * 4] * 0.3 + px[i * 4 + 1] * 0.59 + px[i * 4 + 2] * 0.11;
    const mags = []; const pts = [];
    for (let y = 1; y < N - 1; y++) for (let x = 1; x < N - 1; x++) {
      const i = y * N + x;
      const gx = -g[i - N - 1] - 2 * g[i - 1] - g[i + N - 1] + g[i - N + 1] + 2 * g[i + 1] + g[i + N + 1];
      const gy = -g[i - N - 1] - 2 * g[i - N] - g[i - N + 1] + g[i + N - 1] + 2 * g[i + N] + g[i + N + 1];
      const m = Math.abs(gx) + Math.abs(gy); mags.push(m); pts.push([x / N, y / N, m]);
    }
    const sorted = mags.slice().sort((a, b) => b - a); const thr = sorted[Math.floor(sorted.length * 0.1)] || 1;
    const sel = pts.filter(p => p[2] >= thr); const step = Math.max(1, Math.floor(sel.length / 160));
    t.edge = sel.filter((_, i) => i % step === 0).map(p => [p[0], p[1]]); t.edgeAt = now;
  } catch (e) { console.warn(e); } finally { jobs.edge = false; }
}

// ---------------- faces (opt-in) ----------------
async function facesJob(now) {
  if (S.mode !== 'people' || !faces.length || jobs.faces || !MP.faceApiReady()) return;
  if (facesJob.last && now - facesJob.last < 700) return;
  if (!tracker.tracks.some(t => t.cls === 'person')) return;
  jobs.faces = true; facesJob.last = now;
  try {
    const sc = Math.min(1, 720 / Math.max(cap.width, cap.height));
    faceC.width = Math.round(cap.width * sc); faceC.height = Math.round(cap.height * sc);
    fctx.drawImage(cap, 0, 0, faceC.width, faceC.height);
    const found = await MP.faceDescriptors(faceC, 416);
    for (const f of found) {
      let best = null, bd = 9;
      for (const p of faces) for (const d of p.descs) { const dist = MP.faceDistance(f.descriptor, d); if (dist < bd) { bd = dist; best = p; } }
      if (!best || bd > 0.52) continue;
      const cx = (f.box.x + f.box.width / 2) / faceC.width, cy = (f.box.y + f.box.height / 2) / faceC.height;
      const pt = tracker.tracks.filter(t => t.cls === 'person' && cx > t.box.x && cx < t.box.x + t.box.w && cy > t.box.y && cy < t.box.y + t.box.h).sort((a, b) => a.box.w * a.box.h - b.box.w * b.box.h)[0];
      if (pt) { pt.faceName = best.name; pt.faceAt = performance.now(); }
    }
  } catch (e) { console.warn('faces', e); } finally { jobs.faces = false; }
}
async function ensureFaceApi() {
  try { await MP.loadFaceApi(SRC.faceapi, f => loadProgress('fa', 'Face model', f)); loadProgress('fa', '', 1); markReady('faceapi'); return true; }
  catch (e) { loadProgress('fa', '', 1); toast('Face model failed: ' + errMsg(e), 6000); return false; }
}

// ---------------- memory ----------------
function memoryUpdate(now) {
  if (!S.memory) return;
  for (const t of tracker.tracks) {
    if (!confirmed(t) || t.hits < 4) continue;
    if (t.cls === 'person' && !t.faceName) continue;
    const label = finalLabel(t); const key = label.toLowerCase();
    let m = mem[key];
    if (!m) m = mem[key] = { label, first: Date.now(), last: 0, count: 0, thumb: null };
    if (t.memLabel !== key) { t.memLabel = key; m.count++; memDirty = true; if (!m.thumbAt || Date.now() - m.thumbAt > 60000) { m.thumb = thumbOf(t.box); m.thumbAt = Date.now(); } }
    if (Date.now() - m.last > 3000) { m.last = Date.now(); m.zoom = zoomAll; memDirty = true; }
  }
}
setInterval(() => { if (memDirty) { memDirty = false; Store.set('mem', mem); } }, 5000);

// ---------------- rendering ----------------
const PAL = ['#c6f35a', '#5ad1f3', '#f35a9e', '#f3c85a', '#9b8cff', '#5af3a6', '#ff8a5a', '#e9eef0'];
const hash = s => { let h = 0; for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) | 0; return Math.abs(h); };
const colorOf = t => t.src === 'find' ? '#c6f35a' : t.cls === 'person' ? '#e9eef0' : PAL[hash(t.idGroup || t.cls) % PAL.length];
let dpr = 1, topInset = 60;
function resize() {
  dpr = Math.min(devicePixelRatio || 1, 2);
  topInset = document.querySelector('.top').getBoundingClientRect().bottom;
  overlay.width = Math.round(innerWidth * dpr); overlay.height = Math.round(innerHeight * dpr);
  freezeC.width = overlay.width; freezeC.height = overlay.height;
}
addEventListener('resize', () => { resize(); tracker.clear(); });

function roundRect(ctx, x, y, w, h, r) { ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r); ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath(); }
function drawBox(ctx, b, color, label, sub, dashed) {
  const sw = innerWidth, sh = innerHeight;
  const x = b.x * sw, y = b.y * sh, w = b.w * sw, h = b.h * sh;
  const L = Math.max(10, Math.min(w, h) * 0.22);
  ctx.lineWidth = 2.5; ctx.strokeStyle = color; ctx.lineCap = 'round';
  if (dashed) { ctx.setLineDash([7, 6]); ctx.strokeRect(x, y, w, h); ctx.setLineDash([]); }
  else {
    ctx.globalAlpha = 0.22; ctx.lineWidth = 1.2; ctx.strokeRect(x, y, w, h); ctx.globalAlpha = 1; ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(x, y + L); ctx.lineTo(x, y); ctx.lineTo(x + L, y);
    ctx.moveTo(x + w - L, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + L);
    ctx.moveTo(x + w, y + h - L); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w - L, y + h);
    ctx.moveTo(x + L, y + h); ctx.lineTo(x, y + h); ctx.lineTo(x, y + h - L);
    ctx.stroke();
  }
  if (!label) return;
  ctx.font = '600 14px -apple-system,system-ui,sans-serif';
  const tw = ctx.measureText(label).width; ctx.font = '500 11.5px -apple-system,system-ui,sans-serif';
  const sw2 = sub ? ctx.measureText(sub).width : 0;
  const pw = Math.max(tw, sw2) + 16, ph = sub ? 38 : 24;
  let lx = Math.min(Math.max(4, x), sw - pw - 4), ly = y - ph - 6; if (ly < topInset) ly = y + 6;
  ctx.fillStyle = 'rgba(8,10,10,.78)'; roundRect(ctx, lx, ly, pw, ph, 9); ctx.fill();
  ctx.fillStyle = color; ctx.fillRect(lx + 6, ly + 7, 3, ph - 14);
  ctx.fillStyle = '#fff'; ctx.font = '600 14px -apple-system,system-ui,sans-serif'; ctx.textBaseline = 'top';
  ctx.fillText(label, lx + 13, ly + 5);
  if (sub) { ctx.fillStyle = '#aab3ac'; ctx.font = '500 11.5px -apple-system,system-ui,sans-serif'; ctx.fillText(sub, lx + 13, ly + 22); }
}
function glowDots(ctx, pts, color, r = 1.8) {
  ctx.fillStyle = color; ctx.globalAlpha = 0.22;
  for (const p of pts) { ctx.beginPath(); ctx.arc(p[0], p[1], r * 2.6, 0, 6.283); ctx.fill(); }
  ctx.globalAlpha = 1;
  for (const p of pts) ctx.fillRect(p[0] - r / 2, p[1] - r / 2, r, r);
}
function drawLandmarks(ctx, list, conns, color, r, lineAlpha) {
  const sw = innerWidth, sh = innerHeight;
  for (const lm of list) {
    if (conns && conns.length) {
      ctx.strokeStyle = color; ctx.globalAlpha = lineAlpha; ctx.lineWidth = 2; ctx.beginPath();
      for (const c of conns) { const a = lm[c.start], b = lm[c.end]; if (!a || !b) continue; ctx.moveTo(a.x * sw, a.y * sh); ctx.lineTo(b.x * sw, b.y * sh); }
      ctx.stroke(); ctx.globalAlpha = 1;
    }
    glowDots(ctx, lm.map(p => [p.x * sw, p.y * sh]), color, r);
  }
}
function drawDepthField(ctx) {
  if (!depthMap) return;
  const sw = innerWidth, sh = innerHeight, step = 24;
  ctx.globalCompositeOperation = 'lighter';
  for (let y = step / 2; y < sh; y += step) for (let x = step / 2; x < sw; x += step) {
    const n = nearAt(x / sw, y / sh); if (n == null) continue;
    ctx.globalAlpha = 0.06 + n * 0.32; ctx.fillStyle = n > 0.6 ? '#c6f35a' : '#5ad1f3';
    const r = 0.8 + n * 1.8; ctx.fillRect(x - r / 2, y - r / 2, r, r);
  }
  ctx.globalAlpha = 1; ctx.globalCompositeOperation = 'source-over';
}
function drawObjectDots(ctx, t, color) {
  const sw = innerWidth, sh = innerHeight, b = t.disp;
  if (t.edge) glowDots(ctx, t.edge.map(p => [(b.x + p[0] * b.w) * sw, (b.y + p[1] * b.h) * sh]), color, 2);
  if (depthMap) {
    const pts = []; const step = 11;
    for (let y = b.y * sh + step / 2; y < (b.y + b.h) * sh; y += step) for (let x = b.x * sw + step / 2; x < (b.x + b.w) * sw; x += step) {
      const n = nearAt(x / sw, y / sh); if (n == null || n < 0.2) continue; pts.push([x, y, n]);
    }
    ctx.globalCompositeOperation = 'lighter';
    for (const p of pts) { ctx.globalAlpha = 0.25 + p[2] * 0.6; ctx.fillStyle = color; const r = 0.8 + p[2] * 2.4; ctx.fillRect(p[0] - r / 2, p[1] - r / 2, r, r); }
    ctx.globalAlpha = 1; ctx.globalCompositeOperation = 'source-over';
  }
}
let snapResults = null;
function draw() {
  requestAnimationFrame(draw);
  const ctx = octx; ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, innerWidth, innerHeight);
  if (frozen) { if (snapResults) for (const r of snapResults) drawBox(ctx, r.box, PAL[hash(r.group || r.cls) % PAL.length], r.label, r.sub); drawDebug(); return; }
  if (!running) return;
  const dots = S.mode === 'dots';
  if (dots) drawDepthField(ctx);
  if (S.dist) updateDistances();
  let nPeople = 0;
  for (const t of tracker.tracks) {
    for (const k of ['x', 'y', 'w', 'h']) t.disp[k] += (t.box[k] - t.disp[k]) * 0.35;
    if (!confirmed(t)) continue;
    if (t.cls === 'person') nPeople++;
    const col = colorOf(t);
    if (dots && t.cls !== 'person') drawObjectDots(ctx, t, col);
    const label = finalLabel(t);
    const parts = [];
    if (t.idAccepted && t.idP && !t.mine) parts.push(Math.round(t.idP * 100) + '% sure');
    else parts.push(Math.round(t.score * 100) + '%');
    if (t.idAccepted && t.idLabel && !t.mine) parts.push(PRETTY[t.cls] || t.cls);
    if (S.dist && t.dist) parts.push(fmtDist(t.dist));
    if (dots && t.cls === 'person') { if (label !== 'person') drawBox(ctx, t.disp, col, label, parts.join(' · '), true); continue; }
    drawBox(ctx, t.disp, col, label, parts.join(' · '), false);
  }
  for (const t of ftracker.tracks) { for (const k of ['x', 'y', 'w', 'h']) t.disp[k] += (t.box[k] - t.disp[k]) * 0.35; if (t.hits >= 1) drawBox(ctx, t.disp, '#c6f35a', 'Found: ' + t.cls, Math.round(t.score * 100) + '% match', true); }
  if (S.mode === 'people' || dots) {
    const C = MP.connections();
    drawLandmarks(ctx, poses, C.pose, dots ? '#c6f35a' : '#e9eef0', dots ? 3 : 4, 0.75);
    if (dots) { drawLandmarks(ctx, handsLm, C.hand, '#5ad1f3', 2.2, 0.6); for (const f of faceLm) glowDots(ctx, f.map(p => [p.x * innerWidth, p.y * innerHeight]), '#e9eef0', 1.3); }
    if (S.mode === 'people') {
      const txt = nPeople === 1 ? '1 person' : nPeople + ' people';
      ctx.font = '700 16px -apple-system,system-ui,sans-serif'; const w = ctx.measureText(txt).width + 22;
      const ty = topInset + 8;
      ctx.fillStyle = 'rgba(8,10,10,.75)'; roundRect(ctx, innerWidth / 2 - w / 2, ty, w, 30, 15); ctx.fill();
      ctx.fillStyle = '#c6f35a'; ctx.textBaseline = 'middle'; ctx.fillText(txt, innerWidth / 2 - w / 2 + 11, ty + 15);
    }
  }
  drawDebug();
}
let dbgAt = 0;
function drawDebug() {
  if (!S.debug) return; const now = performance.now(); if (now - dbgAt < 250) return; dbgAt = now;
  const d = detector ? (detector._delegate || '') : '-';
  const lines = [
    `preview ${stats.prevFps.toFixed(0)} fps · detections ${stats.detRate}/s · ${stats.detMs.toFixed(1)} ms`,
    `detector ${DET_INFO[S.det].name} (${d}) · conf ${Math.round(S.conf * 100)}% · frame work ${stats.procAvg.toFixed(1)} ms`,
    `identifier ${S.id ? (AI.clip.textReady ? AI.clip.ms.toFixed(0) + ' ms/crop · ' + NAMES.length + ' labels · ' + AI.info.device : 'loading') : 'off'}`,
    `tracks ${tracker.tracks.filter(confirmed).length} · zoom ${zoomAll.toFixed(1)}× (camera ${zoomHw.toFixed(1)}, digital ${zoomDig.toFixed(1)})`,
    `analysis ${cap.width}×${cap.height} · camera ${video.videoWidth}×${video.videoHeight} · far ${S.far ? 'on' : 'off'}`
  ];
  if (S.mode === 'people' || S.mode === 'dots') lines.push(`pose ${stats.poseMs.toFixed(1)} ms · hands ${stats.handsMs.toFixed(1)} ms · face ${stats.faceMs.toFixed(1)} ms`);
  if (AI.depthInfo.ready) lines.push(`depth ${AI.depthInfo.ms.toFixed(0)} ms`);
  if (AI.owlInfo.ready) lines.push(`find ${AI.owlInfo.ms.toFixed(0)} ms`);
  if (degraded.length) lines.push('auto-fallback: ' + degraded.join(', '));
  $('#debug').textContent = lines.join('\n');
}

// ---------------- tap to identify ----------------
let tapCtx = null;
function trackAt(x, y, list) {
  return list.filter(t => confirmed(t) && x >= t.disp.x && x <= t.disp.x + t.disp.w && y >= t.disp.y && y <= t.disp.y + t.disp.h).sort((a, b) => a.disp.w * a.disp.h - b.disp.w * b.disp.h)[0];
}
async function handleTap(px, py) {
  const x = px / innerWidth, y = py / innerHeight;
  if (frozen && snapResults) { const r = snapResults.filter(r => x >= r.box.x && x <= r.box.x + r.box.w && y >= r.box.y && y <= r.box.y + r.box.h).sort((a, b) => a.box.w * a.box.h - b.box.w * b.box.h)[0]; if (r) openTapCard(r.box, r.cls, r); return; }
  if (!running || !V) return;
  const t = trackAt(x, y, tracker.tracks);
  if (t) openTapCard({ ...t.disp }, t.cls === 'person' ? null : t.cls, null, t);
  else { const s = 0.32 * Math.min(1, innerWidth / innerHeight); const bw = s, bh = s * innerWidth / innerHeight; openTapCard({ x: x - bw / 2, y: y - bh / 2, w: bw, h: bh }, null); }
}
async function openTapCard(box, cls, snapR, trk) {
  const card = $('#tapCard'); card.classList.add('open');
  $('#tapTitle').textContent = 'Identifying…'; $('#tapSub').textContent = ''; $('#tapCands').innerHTML = ''; $('#tapDesc').textContent = '';
  if (!frozen) grab();
  const crop = cropBox(box, 0.1);
  const thumb = $('#tapThumb'); thumb.getContext('2d').drawImage(crop, 0, 0, thumb.width, thumb.height);
  const keep = document.createElement('canvas'); keep.width = keep.height = 224; keep.getContext('2d').drawImage(crop, 0, 0);
  tapCtx = { box, cls, crop: keep, emb: null };
  if (!S.id) { $('#tapTitle').textContent = cls ? (PRETTY[cls] || cls) : 'Object'; $('#tapSub').textContent = 'Turn on the identifier in Settings for names'; return; }
  if (!AI.clip.textReady) { $('#tapTitle').textContent = 'Identifier is loading…'; ensureIdentifier(); return; }
  try {
    const emb = await AI.embedImage(keep); tapCtx.emb = emb;
    const smart = cls && COCO_GROUPS[cls] ? decide(emb, cls) : null;
    const open = decide(emb, null);
    const m = matchThing(emb);
    let title, sub;
    if (m) { title = 'My ' + m.name; sub = 'Recognized as your own thing'; }
    else if (smart && smart.accepted) { title = smart.label; sub = Math.round(smart.p * 100) + '% sure · ' + (PRETTY[cls] || cls); }
    else if (open.accepted) { title = open.label; sub = Math.round(open.p * 100) + '% sure'; }
    else { title = cls ? (PRETTY[cls] || cls) : 'Unsure'; sub = 'Not sure of the exact name' + (open.top[0] ? ', maybe ' + open.top[0].name : ''); }
    $('#tapTitle').textContent = title; $('#tapSub').textContent = sub;
    const list = (smart ? smart.top : open.top).slice(0, 3);
    $('#tapCands').innerHTML = list.map(c => `<div class="cand"><span>${esc(c.name)}</span><span>${Math.round(c.p * 100)}%</span></div>`).join('');
    if (trk && trk.emb !== emb) applyId(trk, emb, performance.now());
  } catch (e) { $('#tapTitle').textContent = 'Could not identify'; $('#tapSub').textContent = e.message; }
}
$('#btnTapClose').onclick = () => { $('#tapCard').classList.remove('open'); $('#teachRow')?.remove(); };
$('#btnTeach').onclick = () => {
  if (!tapCtx?.emb) { toast('Wait for the identifier first'); return; }
  if ($('#teachRow')) return;
  const row = document.createElement('form'); row.id = 'teachRow'; row.className = 'row';
  row.innerHTML = `<input type="text" placeholder="Name it: keys, Luna, blue mug" style="max-width:100%;flex:1" required><button class="btn pri">Save</button>`;
  $('#tapCard').appendChild(row); row.querySelector('input').focus();
  row.onsubmit = async ev => {
    ev.preventDefault();
    const name = row.querySelector('input').value.trim(); if (!name) return;
    let th = things.find(t => t.name.toLowerCase() === name.toLowerCase());
    if (!th) { th = { id: Date.now(), name, embs: [], thumb: tapCtx.crop.toDataURL('image/jpeg', 0.7), created: Date.now() }; things.push(th); }
    th.embs.push(tapCtx.emb); if (th.embs.length > 12) th.embs.shift();
    await Store.set('things', things);
    toast('Saved "' + name + '" (' + th.embs.length + ' view' + (th.embs.length > 1 ? 's' : '') + '). Teach it from a few angles for best results.');
    row.remove(); renderThings();
  };
};
$('#btnDescribe').onclick = async () => {
  if (!tapCtx) return;
  const out = $('#tapDesc'); out.textContent = 'Loading the description model (large, first time only)…';
  try {
    await AI.lib(SRC.transformers);
    await AI.loadFlorence(SRC.describe, f => { out.textContent = 'Downloading description model ' + Math.round(f * 100) + '%'; });
    markReady('describe');
    out.textContent = 'Thinking…';
    const big = document.createElement('canvas'); big.width = big.height = 512;
    const b = tapCtx.box; if (!frozen) grab();
    big.getContext('2d').drawImage(frozen ? freezeSource : cap, ...srcRect(b, frozen ? freezeSource : cap, 0.25), 0, 0, 512, 512);
    const text = await AI.describe(big);
    out.textContent = text || 'No description.'; out.classList.remove('dim');
    clearTimeout(describeTimer); describeTimer = setTimeout(() => AI.unloadFlorence(), 90000);
  } catch (e) { out.textContent = 'Description failed: ' + errMsg(e); }
};
let describeTimer = 0, freezeSource = null;
function srcRect(b, c, pad) { const W = c.width, H = c.height; const cx = (b.x + b.w / 2) * W, cy = (b.y + b.h / 2) * H; const side = Math.max(b.w * W, b.h * H) * (1 + pad * 2); return [cx - side / 2, cy - side / 2, side, side]; }

// ---------------- snap ----------------
async function snap() {
  if (frozen) { unfreeze(); return; }
  if (!running || !detector) return;
  frozen = true; $('#btnSnap').classList.remove('live');
  const oldCap = S.cap; S.cap = Math.max(S.cap, 1920); grab(); S.cap = oldCap;
  freezeSource = document.createElement('canvas'); freezeSource.width = cap.width; freezeSource.height = cap.height; freezeSource.getContext('2d').drawImage(cap, 0, 0);
  const fctx2 = freezeC.getContext('2d'); fctx2.drawImage(freezeSource, 0, 0, freezeC.width, freezeC.height); freezeC.style.display = 'block';
  snapResults = []; $('#snapBar').classList.add('open'); $('#snapList').innerHTML = '<p class="note">Analyzing at maximum accuracy…</p>';
  await new Promise(r => setTimeout(r, 30));
  try {
    const W = cap.width, H = cap.height; let all = mapDets(MP.detect(detector, cap), 0, 0, 1, 1, W, H);
    const tw = Math.round(W * 0.6), th = Math.round(H * 0.6);
    const tiles = [[0, 0], [W - tw, 0], [0, H - th], [W - tw, H - th], [(W - tw) / 2, (H - th) / 2]];
    tileC.width = tw; tileC.height = th;
    for (const [ox, oy] of tiles) { tctx.drawImage(cap, ox, oy, tw, th, 0, 0, tw, th); all = all.concat(mapDets(MP.detect(detector, tileC), ox, oy, 1, 1, W, H)); }
    all.sort((a, b) => b.score - a.score);
    const keep = []; for (const d of all) if (!keep.some(k => iou(k, d) > (k.label === d.label ? 0.45 : 0.8))) keep.push(d);
    if (findWords.length && AI.owlInfo.ready) {
      const sc = Math.min(1, 768 / Math.max(W, H)); owlC.width = Math.round(W * sc); owlC.height = Math.round(H * sc); owctx.drawImage(cap, 0, 0, owlC.width, owlC.height);
      for (const r of await AI.find(owlC, findWords, 0.1)) keep.push({ ...r, src: 'find' });
    }
    for (const d of keep.slice(0, 24)) {
      const r = { box: { x: d.x, y: d.y, w: d.w, h: d.h }, cls: d.label, label: d.src === 'find' ? 'Found: ' + d.label : (PRETTY[d.label] || d.label), sub: Math.round(d.score * 100) + '%', group: null, top: [] };
      if (S.id && AI.clip.textReady && d.label !== 'person' && d.src !== 'find') {
        const emb = await AI.embedImage(cropBox(r.box, 0.1)); const dd = decide(emb, d.label); const m = matchThing(emb);
        r.top = dd.top.slice(0, 3); r.group = dd.group;
        if (m) r.label = 'My ' + m.name; else if (dd.accepted) { r.label = dd.label; r.sub = Math.round(dd.p * 100) + '% sure · ' + (PRETTY[d.label] || d.label); }
        r.thumb = cropC.toDataURL('image/jpeg', 0.7);
      } else r.thumb = (cropBox(r.box, 0.1), cropC.toDataURL('image/jpeg', 0.7));
      snapResults.push(r);
    }
    $('#snapList').innerHTML = snapResults.length ? snapResults.map(r => `<div class="item"><img src="${r.thumb}" alt=""><div class="t"><b>${esc(r.label)}</b><span class="dim">${esc(r.sub)}${r.top.length ? ' · also: ' + esc(r.top.slice(1).map(c => c.name).join(', ')) : ''}</span></div></div>`).join('') : '<p class="note">Nothing detected. Try zooming in or better light.</p>';
  } catch (e) { $('#snapList').innerHTML = '<p class="note">Snap failed: ' + esc(e.message) + '</p>'; }
}
function unfreeze() { frozen = false; snapResults = null; freezeC.style.display = 'none'; $('#snapBar').classList.remove('open'); $('#btnSnap').classList.add('live'); $('#tapCard').classList.remove('open'); }
$('#btnSnap').onclick = snap; $('#btnSnapClose').onclick = unfreeze;

// ---------------- gestures ----------------
const ptrs = new Map(); let pinch0 = null, tapStart = null;
const stage = $('#stage');
stage.addEventListener('pointerdown', e => { ptrs.set(e.pointerId, [e.clientX, e.clientY]); if (ptrs.size === 1) tapStart = { x: e.clientX, y: e.clientY, t: performance.now() }; if (ptrs.size === 2) { const [a, b] = [...ptrs.values()]; pinch0 = { d: Math.hypot(a[0] - b[0], a[1] - b[1]), z: zoomAll }; tapStart = null; } });
stage.addEventListener('pointermove', e => { if (!ptrs.has(e.pointerId)) return; ptrs.set(e.pointerId, [e.clientX, e.clientY]); if (pinch0 && ptrs.size === 2 && !frozen) { const [a, b] = [...ptrs.values()]; setZoom(pinch0.z * Math.hypot(a[0] - b[0], a[1] - b[1]) / pinch0.d); } if (tapStart && Math.hypot(e.clientX - tapStart.x, e.clientY - tapStart.y) > 12) tapStart = null; });
const endPtr = e => { ptrs.delete(e.pointerId); if (ptrs.size < 2) pinch0 = null; if (tapStart && performance.now() - tapStart.t < 450 && ptrs.size === 0) handleTap(tapStart.x, tapStart.y); if (!ptrs.size) tapStart = null; };
stage.addEventListener('pointerup', endPtr); stage.addEventListener('pointercancel', e => { ptrs.delete(e.pointerId); pinch0 = null; tapStart = null; });

// ---------------- modes & controls ----------------
function setMode(m) {
  S.mode = m; saveS();
  document.querySelectorAll('#modes [data-mode]').forEach(b => b.classList.toggle('on', b.dataset.mode === m));
  $('#findBar').classList.toggle('show', m === 'find');
  if (m !== 'find') ftracker.clear();
  if (m === 'find') { $('#findInput').value = S.find; setFindWords(S.find); ensureFind(); }
  if (m === 'people' || m === 'dots') { MP.init(SRC.mediapipe).then(() => MP.loadPose(SRC.pose, f => loadProgress('pose', 'Pose model', f))).then(() => { loadProgress('pose', '', 1); markReady('pose'); }).catch(e => { loadProgress('pose', '', 1); toast('Pose model failed: ' + errMsg(e)); }); }
  if (m === 'dots') {
    if (S.faceMesh) {
      MP.init(SRC.mediapipe).then(() => MP.loadHands(SRC.hands, f => loadProgress('hands', 'Hand model', f))).then(() => { loadProgress('hands', '', 1); markReady('hands'); }).catch(e => { loadProgress('hands', '', 1); toast('Hand model failed: ' + errMsg(e)); });
      MP.init(SRC.mediapipe).then(() => MP.loadFace(SRC.face, f => loadProgress('face', 'Face mesh', f))).then(() => { loadProgress('face', '', 1); markReady('face'); }).catch(e => { loadProgress('face', '', 1); toast('Face mesh failed: ' + errMsg(e)); });
    }
    ensureDepth();
  }
  if (m === 'people' && faces.length) ensureFaceApi();
}
function setFindWords(s) { findWords = s.split(',').map(w => w.trim()).filter(Boolean).slice(0, 12); ftracker.clear(); }
document.querySelectorAll('#modes [data-mode]').forEach(b => b.onclick = () => setMode(b.dataset.mode));
$('#findBar').onsubmit = e => { e.preventDefault(); S.find = $('#findInput').value; saveS(); setFindWords(S.find); $('#findInput').blur(); if (!AI.owlInfo.ready) ensureFind(); };
$('#tFar').onclick = () => { S.far = !S.far; saveS(); $('#tFar').classList.toggle('on', S.far); toast(S.far ? 'Far mode: scanning tiles for small, distant objects' : 'Far mode off'); };
$('#tDepth').onclick = () => { S.dist = !S.dist; saveS(); $('#tDepth').classList.toggle('on', S.dist); if (S.dist) { ensureDepth(); toast('Distances are estimates (~)'); } };
$('#zoom').oninput = e => setZoom(e.target.value);
$('#btnDebug').onclick = () => { S.debug = !S.debug; saveS(); $('#btnDebug').classList.toggle('on', S.debug); $('#debug').style.display = S.debug ? 'block' : 'none'; };
document.addEventListener('visibilitychange', () => { if (!document.hidden && running && track && track.readyState === 'ended') restartCamera(); });

// ---------------- sheets ----------------
function openSheet(id) { document.querySelectorAll('.sheet.open').forEach(s => s.classList.remove('open')); $(id).classList.add('open'); }
document.querySelectorAll('[data-close]').forEach(b => b.onclick = () => b.closest('.sheet').classList.remove('open'));
$('#btnSettings').onclick = () => { renderSettings(); openSheet('#sheetSettings'); };
$('#btnCompare').onclick = () => { renderCompare(); openSheet('#sheetCompare'); };
$('#btnHistory').onclick = () => { renderHistory(); openSheet('#sheetHistory'); };
$('#btnThings').onclick = () => { renderThings(); openSheet('#sheetThings'); };
$('#btnFaces').onclick = () => { renderFaces(); openSheet('#sheetFaces'); };
$('#btnEval').onclick = () => openSheet('#sheetEval');
$('#btnLabels').onclick = () => { renderLabels(); openSheet('#sheetLabels'); };

function renderSettings() {
  $('#sDet').innerHTML = Object.entries(DET_INFO).map(([k, v]) => `<option value="${k}">${v.name} (${v.sub.split(' · ')[0].replace('EfficientDet-', '')}${k === 'lite2f32' ? ' FP32' : ''})</option>`).join('');
  $('#sDet').value = S.det; $('#sConf').value = S.conf; $('#sConfOut').textContent = Math.round(S.conf * 100) + '%';
  $('#sCap').value = String(S.cap); $('#sCam').value = S.camRes; $('#sAuto').checked = S.auto; $('#sId').checked = S.id; $('#sClip').value = S.clip;
  $('#sStrict').value = S.strict; $('#sStrictOut').textContent = Math.round(S.strict * 100) + '%';
  $('#sOutline').checked = S.outline; $('#sFaceMesh').checked = S.faceMesh; $('#sMemory').checked = S.memory;
  $('#sUrls').value = JSON.stringify(SRC, null, 1);
  renderOffline();
}
$('#sDet').onchange = e => useDetector(e.target.value);
$('#sConf').oninput = e => { S.conf = +e.target.value; $('#sConfOut').textContent = Math.round(S.conf * 100) + '%'; saveS(); };
$('#sCap').onchange = e => { S.cap = +e.target.value; saveS(); };
$('#sCam').onchange = e => { S.camRes = e.target.value; saveS(); if (running) restartCamera(); };
$('#sAuto').onchange = e => { S.auto = e.target.checked; saveS(); };
$('#sId').onchange = e => { S.id = e.target.checked; saveS(); if (S.id) ensureIdentifier(); updateStatus(); };
$('#sClip').onchange = e => { S.clip = e.target.value; saveS(); toast('Switching identifier model…'); ensureIdentifier(); };
$('#sStrict').oninput = e => { S.strict = +e.target.value; $('#sStrictOut').textContent = Math.round(S.strict * 100) + '%'; saveS(); tracker.tracks.forEach(t => { t.idAt = 0; t.idAccepted = false; }); };
$('#sOutline').onchange = e => { S.outline = e.target.checked; saveS(); };
$('#sFaceMesh').onchange = e => { S.faceMesh = e.target.checked; saveS(); if (S.mode === 'dots') setMode('dots'); };
$('#sMemory').onchange = e => { S.memory = e.target.checked; saveS(); };
$('#btnSaveUrls').onclick = () => { try { const o = JSON.parse($('#sUrls').value); Store.saveJSON('nv-sources', o); SRC = mergeSources(o); toast('Sources saved. Reload the app to use them.'); } catch { toast('That is not valid JSON'); } };
$('#btnReset').onclick = async () => {
  if ($('#btnReset').dataset.armed !== '1') { $('#btnReset').dataset.armed = '1'; $('#btnReset').textContent = 'Tap again to erase everything'; setTimeout(() => { $('#btnReset').dataset.armed = ''; $('#btnReset').textContent = 'Reset app data'; }, 4000); return; }
  await Store.clearAll(); try { localStorage.clear(); } catch {} try { for (const k of await caches.keys()) await caches.delete(k); } catch {}
  toast('Everything erased. Reloading…'); setTimeout(() => location.reload(), 900);
};

// ---------------- compare models ----------------
let benchRunning = false;
function renderCompare() {
  const best = bestFit();
  const rows = Object.entries(DET_INFO).map(([k, v]) => {
    const b = BENCH[k]; const sp = b ? `${b.ms.toFixed(1)} ms<br><span class="${1000 / b.ms >= 25 ? 'ready' : 'dim'}">${Math.min(999, 1000 / b.ms).toFixed(1)}/s</span>` : 'Untested';
    return `<tr class="${k === S.det ? 'best' : ''}"><td><b>${v.name}</b>${k === best ? ' ★' : ''}<br><small class="dim">${v.sub}</small></td><td>${b?.mb ? b.mb.toFixed(1) + ' MB' : v.size}</td><td>${sp}</td><td>${v.score.toFixed(1)}</td></tr>`;
  });
  const clipRow = `<tr><td><b>Identifier</b><br><small class="dim">${esc(AI.info.clipId || (SRC.clip[S.clip]))}</small></td><td>${S.clip === 'b16' ? '≈180 MB' : '≈150 MB'}</td><td>${AI.clip.ms ? AI.clip.ms.toFixed(0) + ' ms<br><span class="dim">per crop</span>' : 'Untested'}</td><td>${S.clip === 'b16' ? '68%' : '63%'}*</td></tr>`;
  $('#cmpBody').innerHTML = rows.join('') + clipRow;
  $('#cmpNote').textContent = '★ = most accurate detector that keeps about 25+ detections per second. *Identifier score = published zero-shot ImageNet accuracy.';
}
function bestFit() { let best = null; for (const [k, v] of Object.entries(DET_INFO)) { const b = BENCH[k]; if (b && 1000 / b.ms >= 25 && (!best || v.score > DET_INFO[best].score || (v.score === DET_INFO[best].score && b.ms < BENCH[best].ms))) best = k; } return best; }
async function benchAll() {
  if (!running || !V) { toast('Start the camera first'); return; }
  benchRunning = true; paused = true; $('#cmpNote').textContent = 'Testing on this phone… keep the camera pointed at a normal scene.';
  try {
    for (const k of Object.keys(DET_INFO)) {
      $('#cmpNote').textContent = 'Testing ' + DET_INFO[k].name + '…';
      const d = await getDetector(k); grab();
      const times = []; for (let i = 0; i < 28; i++) { const a = performance.now(); MP.detect(d, cap); times.push(performance.now() - a); await new Promise(r => setTimeout(r, 0)); }
      times.splice(0, 4); times.sort((a, b) => a - b);
      BENCH[k] = { ms: times[times.length >> 1], mb: (d._bytes || 0) / 1048576, at: Date.now() };
      Store.saveJSON('nv-bench', BENCH); renderCompare();
    }
  } catch (e) { toast('Test failed: ' + e.message); }
  benchRunning = false; paused = false;
  for (const k in detCache) if (k !== S.det) { try { detCache[k].close(); } catch {} delete detCache[k]; }
  renderCompare();
}
$('#btnBench').onclick = benchAll;
$('#btnBestFit').onclick = async () => {
  if (Object.keys(DET_INFO).some(k => !BENCH[k])) await benchAll();
  const b = bestFit(); if (!b) { toast('No model reached 25/s; using Fast'); await useDetector('lite0'); }
  else { await useDetector(b); toast('Best fit: ' + DET_INFO[b].name); }
  renderCompare();
};

// ---------------- history ----------------
function ago(t) { const s = (Date.now() - t) / 1000; if (s < 60) return 'just now'; if (s < 3600) return Math.round(s / 60) + ' min ago'; if (s < 86400) return Math.round(s / 3600) + ' h ago'; return Math.round(s / 86400) + ' days ago'; }
function renderHistory() {
  const q = $('#histSearch').value.trim().toLowerCase();
  const list = Object.values(mem).filter(m => !q || m.label.toLowerCase().includes(q)).sort((a, b) => b.last - a.last).slice(0, 200);
  $('#histList').innerHTML = list.length ? list.map(m => `<div class="item">${m.thumb ? `<img src="${m.thumb}" alt="">` : '<canvas></canvas>'}<div class="t"><b>${esc(m.label)}</b><span class="dim">Last seen ${ago(m.last)} · seen ${m.count} time${m.count === 1 ? '' : 's'}</span></div></div>`).join('') : '<p class="note">Nothing remembered yet. Point the camera around.</p>';
}
$('#histSearch').oninput = renderHistory;
$('#btnClearHist').onclick = async () => { mem = {}; await Store.set('mem', mem); renderHistory(); toast('History cleared'); };

// ---------------- my things ----------------
function renderThings() {
  $('#thingsList').innerHTML = things.length ? things.map(t => `<div class="item"><img src="${t.thumb}" alt=""><div class="t"><b>${esc(t.name)}</b><span class="dim">${t.embs.length} view${t.embs.length === 1 ? '' : 's'}</span></div><button class="btn bad" data-del="${t.id}">Delete</button></div>`).join('') : '<p class="note">No things taught yet.</p>';
  $('#thingsList').querySelectorAll('[data-del]').forEach(b => b.onclick = async () => { things = things.filter(t => String(t.id) !== b.dataset.del); await Store.set('things', things); renderThings(); });
}

// ---------------- people I know ----------------
function renderFaces() {
  $('#faceList').innerHTML = faces.length ? faces.map(p => `<div class="item"><img src="${p.thumb}" alt=""><div class="t"><b>${esc(p.name)}</b><span class="dim">${p.descs.length} photo${p.descs.length === 1 ? '' : 's'}</span></div><button class="btn bad" data-del="${p.id}">Delete</button></div>`).join('') : '<p class="note">Nobody added.</p>';
  $('#faceList').querySelectorAll('[data-del]').forEach(b => b.onclick = async () => { faces = faces.filter(p => String(p.id) !== b.dataset.del); await Store.set('faces', faces); renderFaces(); });
}
$('#faceFiles').onchange = async e => {
  const files = [...e.target.files]; e.target.value = '';
  const name = $('#faceName').value.trim();
  if (!name) { $('#faceNote').textContent = 'Type the person’s name first.'; return; }
  if (!$('#faceConsent').checked) { $('#faceNote').textContent = 'Only add people who agreed. Tick the box to confirm.'; return; }
  $('#faceNote').textContent = 'Loading face model…';
  if (!await ensureFaceApi()) { $('#faceNote').textContent = 'Face model could not load.'; return; }
  let p = faces.find(f => f.name.toLowerCase() === name.toLowerCase());
  const c = document.createElement('canvas'); const cx = c.getContext('2d'); let added = 0;
  for (const f of files) {
    try {
      const bmp = await createImageBitmap(f); const sc = Math.min(1, 1024 / Math.max(bmp.width, bmp.height));
      c.width = Math.round(bmp.width * sc); c.height = Math.round(bmp.height * sc); cx.drawImage(bmp, 0, 0, c.width, c.height);
      const found = await MP.faceDescriptors(c, 512); if (!found.length) continue;
      const f0 = found.sort((a, b) => b.box.width * b.box.height - a.box.width * a.box.height)[0];
      if (!p) { p = { id: Date.now(), name, descs: [], thumb: '' }; faces.push(p); }
      p.descs.push(Float32Array.from(f0.descriptor)); added++;
      if (!p.thumb) { const t = document.createElement('canvas'); t.width = t.height = 96; const b = f0.box; t.getContext('2d').drawImage(c, b.x, b.y, b.width, b.height, 0, 0, 96, 96); p.thumb = t.toDataURL('image/jpeg', 0.7); }
    } catch (err) { console.warn(err); }
  }
  await Store.set('faces', faces);
  $('#faceNote').textContent = added ? `Added ${added} photo${added > 1 ? 's' : ''} of ${name}. Use People mode to recognize them.` : 'No clear face found in those photos.';
  renderFaces();
};

// ---------------- labels sheet ----------------
function renderLabels() {
  $('#labelsNote').textContent = NAMES.length.toLocaleString() + ' labels in ' + (GNAMES.length - 2) + ' groups. The identifier only compares labels that fit what the detector found, then keeps the broad name if it is not sure.';
  $('#extraLabels').value = Store.loadJSON('nv-extra', []).join('\n');
}
$('#labelSearch').oninput = e => { const q = e.target.value.trim().toLowerCase(); if (q.length < 2) { $('#labelHits').textContent = ''; return; } const hits = NAMES.filter(n => n.toLowerCase().includes(q)); $('#labelHits').textContent = hits.length ? hits.slice(0, 40).join(', ') + (hits.length > 40 ? ' … +' + (hits.length - 40) : '') : 'Not in the list. Add it below.'; };
$('#btnSaveLabels').onclick = async () => { const extra = $('#extraLabels').value.split('\n').map(s => s.trim()).filter(Boolean).slice(0, 2000); Store.saveJSON('nv-extra', extra); buildLabelList(extra); toast('Saved ' + extra.length + ' extra labels. Rebuilding…'); if (AI.clip.ready) { AI.clip.textReady = false; await AI.buildLabels(NAMES, f => loadProgress('labels', 'Preparing labels', f)); loadProgress('labels', '', 1); } renderLabels(); updateStatus(); };

// ---------------- accuracy test ----------------
const normWords = s => s.toLowerCase().replace(/\.[a-z0-9]+$/, '').replace(/[_\-]+/g, ' ').replace(/\b(img|image|photo|pic|test)\b/g, '').replace(/\d+/g, '').replace(/\s+/g, ' ').trim();
function matches(pred, truth) { const p = normWords(pred), t = normWords(truth); if (!p || !t) return false; if (p === t || p.includes(t) || t.includes(p)) return true; const pw = new Set(p.split(' ')); return t.split(' ').filter(w => w.length > 2).every(w => pw.has(w) || pw.has(w.replace(/s$/, ''))); }
$('#evalFiles').onchange = async e => {
  const files = [...e.target.files]; e.target.value = '';
  if (!files.length) return;
  if (!detector) { toast('Start the camera first so the detector loads'); return; }
  if (S.id && !AI.clip.textReady) { toast('Waiting for the identifier…'); await ensureIdentifier(); }
  paused = true; const res = []; const c = document.createElement('canvas'); const cx = c.getContext('2d');
  const savedW = cap.width, savedH = cap.height;
  for (let i = 0; i < files.length; i++) {
    const f = files[i]; $('#evalBar').style.width = Math.round((i + 1) / files.length * 100) + '%';
    try {
      const bmp = await createImageBitmap(f); const sc = Math.min(1, 1280 / Math.max(bmp.width, bmp.height));
      cap.width = Math.round(bmp.width * sc); cap.height = Math.round(bmp.height * sc); cctx.drawImage(bmp, 0, 0, cap.width, cap.height);
      const dets = mapDets(MP.detect(detector, cap), 0, 0, 1, 1, cap.width, cap.height).sort((a, b) => (b.w * b.h * b.score) - (a.w * a.h * a.score));
      const d = dets[0]; const box = d || { x: 0.1, y: 0.1, w: 0.8, h: 0.8 };
      let final = d ? (PRETTY[d.label] || d.label) : '(nothing)', accepted = false, top = [];
      if (S.id && AI.clip.textReady && d?.label !== 'person') {
        const emb = await AI.embedImage(cropBox(box, 0.08));
        const dd = d && COCO_GROUPS[d.label] ? decide(emb, d.label) : decide(emb, null);
        top = dd.top.slice(0, 3).map(t => t.name); accepted = dd.accepted; if (dd.accepted) final = dd.label;
      }
      const truth = f.name; const ok1 = matches(final, truth) || (d && matches(d.label, truth));
      const ok3 = ok1 || top.some(t => matches(t, truth));
      res.push({ name: f.name, final, top, ok1, ok3, wrongConfident: accepted && !ok1, thumb: (cropBox(box, 0.08, 96, c, cx), c.toDataURL('image/jpeg', 0.6)) });
    } catch (err) { res.push({ name: f.name, final: 'error', top: [], ok1: false, ok3: false }); }
  }
  cap.width = savedW; cap.height = savedH; paused = false;
  const n = res.length, a1 = res.filter(r => r.ok1).length, a3 = res.filter(r => r.ok3).length, wc = res.filter(r => r.wrongConfident).length;
  $('#evalSummary').innerHTML = `<table><tr><th>Top answer right</th><td><b>${Math.round(a1 / n * 100)}%</b> (${a1}/${n})</td></tr><tr><th>Right answer in top 3</th><td><b>${Math.round(a3 / n * 100)}%</b> (${a3}/${n})</td></tr><tr><th>Confident but wrong</th><td><b>${Math.round(wc / n * 100)}%</b> (${wc}/${n})</td></tr><tr><th>Settings</th><td>${DET_INFO[S.det].name} detector · ${S.clip === 'b16' ? 'Max' : 'Standard'} identifier · strictness ${Math.round(S.strict * 100)}%</td></tr></table>`;
  $('#evalList').innerHTML = res.map(r => `<div class="item"><img src="${r.thumb || ''}" alt=""><div class="t"><b>${r.ok1 ? '✓' : r.ok3 ? '≈' : '✗'} ${esc(r.final)}</b><span class="dim">${esc(r.name)}${r.top.length ? ' · top 3: ' + esc(r.top.join(', ')) : ''}</span></div></div>`).join('');
};

// ---------------- offline ----------------
const OFFLINE_ITEMS = [
  ['det_lite0', 'Fast detector', '7 MB'], ['det_lite2', 'Accurate detector', '12 MB'], ['det_lite2f32', 'Max detector', '23 MB'],
  ['clip_b32', 'Identifier (standard)', '150 MB'], ['clip_b16', 'Identifier (max)', '180 MB'],
  ['pose', 'People pose', '6 MB'], ['hands', 'Hands', '8 MB'], ['face', 'Face mesh', '4 MB'],
  ['depth', 'Depth / distance', '30–100 MB'], ['owl', 'Find (type anything)', '150–300 MB'], ['faceapi', 'Face recognition', '8 MB'], ['describe', '“What is this?”', '250–450 MB']
];
async function renderOffline() {
  const el = $('#offlineList'); if (!el) return;
  el.innerHTML = OFFLINE_ITEMS.map(([k, n, s]) => `<div class="item"><div class="t"><b>${n}</b><span class="dim">${s}</span></div><span class="${READY[k] ? 'ready' : 'notready'}">${READY[k] ? 'Stored' : 'Not downloaded'}</span></div>`).join('');
  try {
    const est = await navigator.storage?.estimate?.(); const persisted = await navigator.storage?.persisted?.();
    if (est) $('#storageNote').textContent = `Using ${(est.usage / 1048576).toFixed(0)} MB on this phone${persisted ? ' · protected from automatic clean-up' : ''}. ${navigator.serviceWorker?.controller ? 'Offline mode active.' : 'Offline mode starts after the next reload.'}`;
  } catch {}
}
$('#btnDownloadAll').onclick = async () => {
  const bar = $('#dlBar'), note = $('#dlNote'); const btn = $('#btnDownloadAll'); btn.disabled = true;
  try { await navigator.storage?.persist?.(); } catch {}
  const steps = [
    ['Detectors', async () => { await MP.init(SRC.mediapipe); for (const k of Object.keys(DET_INFO)) { await MP.fetchModel(SRC.detectors[k]); markReady('det_' + k); } }],
    ['People models', async () => { await MP.fetchModel(SRC.pose); markReady('pose'); await MP.fetchModel(SRC.hands); markReady('hands'); await MP.fetchModel(SRC.face); markReady('face'); }],
    ['Face recognition', async () => { await ensureFaceApi(); }],
    ['Identifier', async () => { S.id = true; saveS(); await ensureIdentifier(); }],
    ['Depth model', async () => { await ensureDepth(); if (!S.dist && S.mode !== 'dots') await AI.unloadDepth(); }],
    ['Find model', async () => { await ensureFind(); if (S.mode !== 'find') await AI.unloadOwl(); }],
    ['“What is this?” model', async () => { await AI.lib(SRC.transformers); await AI.loadFlorence(SRC.describe, f => note.textContent = '“What is this?” model ' + Math.round(f * 100) + '%'); markReady('describe'); await AI.unloadFlorence(); }]
  ];
  for (let i = 0; i < steps.length; i++) {
    note.textContent = steps[i][0] + '…'; bar.style.width = Math.round(i / steps.length * 100) + '%';
    try { await steps[i][1](); } catch (e) { toast(steps[i][0] + ' failed: ' + errMsg(e), 5000); }
  }
  bar.style.width = '100%'; note.textContent = 'Done. Turn on Airplane Mode and reopen from your Home Screen to test.'; btn.disabled = false; renderOffline();
};

// ---------------- start ----------------
async function start() {
  $('#startNote').textContent = 'Asking for the camera…';
  if (SAFE) {
    S.det = 'lite0'; S.id = false; S.camRes = '720'; S.mode = 'detect'; S.far = false; S.dist = false; saveS();
    if (SAFE === 'detector') MP.setPreferCPU(true);
    if (['identifier', 'labels'].includes(SAFE)) AI.setForceWasm(true);
  }
  markStage('camera');
  try { await startCamera(); }
  catch (e) { $('#startNote').textContent = 'Camera unavailable: ' + (e.message || e.name) + '. This app needs an https:// address and camera permission.'; return; }
  $('#start').style.display = 'none'; running = true; resize(); updateStatus();
  markStage('detector');
  await useDetector(S.det);
  markStage('running');
  if (SAFE) toast('Safe mode: last time the app closed while loading the ' + SAFE + '. Fast detector only, identifier off. Turn things back on in Settings one at a time.', 9000);
  setTimeout(() => { if (S.id) ensureIdentifier(); }, 2500);
  setTimeout(() => { if (S.dist) ensureDepth(); setMode(S.mode); }, S.id ? 6000 : 1500);
}
// Crash guard: remember which step was loading; if the page dies there, the next start uses safe mode.
function markStage(s) { Store.saveJSON('nv-boot', { stage: s, t: Date.now() }); clearTimeout(markStage.ok); if (s === 'running') markStage.ok = setTimeout(() => Store.saveJSON('nv-boot', { stage: 'ok', t: Date.now() }), 12000); }
const BOOT = Store.loadJSON('nv-boot', null);
const SAFE = BOOT && BOOT.stage && BOOT.stage !== 'ok' && BOOT.stage !== 'running' ? BOOT.stage : false;
$('#btnStart').onclick = start;

(async function boot() {
  buildLabelList(Store.loadJSON('nv-extra', []));
  [mem, things, faces] = await Promise.all([Store.get('mem', {}), Store.get('things', []), Store.get('faces', [])]);
  $('#tFar').classList.toggle('on', S.far); $('#tDepth').classList.toggle('on', S.dist);
  $('#btnDebug').classList.toggle('on', S.debug); $('#debug').style.display = S.debug ? 'block' : 'none';
  document.querySelectorAll('#modes [data-mode]').forEach(b => b.classList.toggle('on', b.dataset.mode === S.mode));
  const art = $('#dotsart'); for (let i = 0; i < 26; i++) { const d = document.createElement('i'); const a = i / 26 * 6.283; d.style.left = (50 + Math.cos(a) * (22 + (i % 3) * 9)) + '%'; d.style.top = (50 + Math.sin(a) * (30 + (i % 3) * 8)) + '%'; d.style.animationDelay = (i * 0.09) + 's'; art.appendChild(d); }
  resize(); requestAnimationFrame(draw); schedule(); updateStatus();
  if ('serviceWorker' in navigator && (location.protocol === 'https:' || location.hostname === 'localhost')) navigator.serviceWorker.register('sw.js').catch(e => console.warn('sw', e));
  addEventListener('online', updateStatus); addEventListener('offline', updateStatus);
  if (SAFE) $('#startNote').textContent = 'Last time the app closed while loading the ' + SAFE + '. It will start in safe mode.';
  if (!window.isSecureContext) $('#startNote').textContent = 'Open this page from an https:// address so the camera can work.';
  window.__nv = { S, tracker, stats, decide, NAMES: () => NAMES, AI, MP };
})();
