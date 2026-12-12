// MediaPipe (detector, pose, hands, face mesh) and face-api (optional face recognition).
let V = null, fileset = null, base = '';

export async function init(mediapipeBase) {
  if (V) return V;
  base = mediapipeBase;
  V = await import(base + '/vision_bundle.mjs');
  fileset = await V.FilesetResolver.forVisionTasks(base + '/wasm');
  return V;
}

// Download a model file with progress. Goes through the service worker cache, so it is offline afterwards.
export async function fetchModel(url, onProgress) {
  const res = await fetch(url, { mode: 'cors' });
  if (!res.ok) throw new Error('Download failed (' + res.status + ') ' + url.split('/').pop());
  const total = +res.headers.get('content-length') || 0;
  if (!res.body || !total) { const b = new Uint8Array(await res.arrayBuffer()); onProgress?.(1, b.length, b.length); return b; }
  const reader = res.body.getReader(); const parts = []; let got = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); got += value.length; onProgress?.(got / total, got, total); }
  const out = new Uint8Array(got); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

let preferCPU = false;
export function setPreferCPU(v) { preferCPU = !!v; }
async function create(Cls, buf, opts) {
  if (preferCPU) { const t = await Cls.createFromOptions(fileset, { ...opts, baseOptions: { modelAssetBuffer: buf, delegate: 'CPU' } }); t._delegate = 'CPU'; return t; }
  try {
    const t = await Cls.createFromOptions(fileset, { ...opts, baseOptions: { modelAssetBuffer: buf, delegate: 'GPU' } });
    t._delegate = 'GPU'; return t;
  } catch (e) {
    console.warn('GPU delegate failed, using CPU', e);
    const t = await Cls.createFromOptions(fileset, { ...opts, baseOptions: { modelAssetBuffer: buf, delegate: 'CPU' } });
    t._delegate = 'CPU'; return t;
  }
}

const lastTs = new WeakMap();
function ts(task) { const t = Math.max(performance.now(), (lastTs.get(task) || 0) + 1); lastTs.set(task, t); return t; }

export async function makeDetector(url, onProgress) {
  const buf = await fetchModel(url, onProgress);
  const d = await create(V.ObjectDetector, buf, { runningMode: 'VIDEO', scoreThreshold: 0.15, maxResults: 40 });
  d._bytes = buf.length; return d;
}
export function detect(det, src) {
  const r = det.detectForVideo(src, ts(det));
  return r.detections || [];
}

let pose = null, hands = null, face = null;
const loading = {};
async function lazy(name, url, Cls, opts, onProgress) {
  if (loading[name]) return loading[name];
  loading[name] = (async () => { const b = await fetchModel(url, onProgress); return create(Cls, b, opts); })();
  try { return await loading[name]; } catch (e) { loading[name] = null; throw e; }
}
export async function loadPose(url, p) { pose = await lazy('pose', url, V.PoseLandmarker, { runningMode: 'VIDEO', numPoses: 4, minPoseDetectionConfidence: 0.5, minTrackingConfidence: 0.5 }, p); return pose; }
export async function loadHands(url, p) { hands = await lazy('hands', url, V.HandLandmarker, { runningMode: 'VIDEO', numHands: 4 }, p); return hands; }
export async function loadFace(url, p) { face = await lazy('face', url, V.FaceLandmarker, { runningMode: 'VIDEO', numFaces: 3, outputFaceBlendshapes: false }, p); return face; }
export const ready = () => ({ pose: !!pose, hands: !!hands, face: !!face });
export function runPose(src) { return pose ? (pose.detectForVideo(src, ts(pose)).landmarks || []) : []; }
export function runHands(src) { return hands ? (hands.detectForVideo(src, ts(hands)).landmarks || []) : []; }
export function runFace(src) { return face ? (face.detectForVideo(src, ts(face)).faceLandmarks || []) : []; }
export function connections() {
  return { pose: V?.PoseLandmarker?.POSE_CONNECTIONS || [], hand: V?.HandLandmarker?.HAND_CONNECTIONS || [] };
}

// ---------- face-api (opt-in face recognition) ----------
let FA = null, faLoading = null;
export async function loadFaceApi(faBase, onProgress) {
  if (FA) return FA;
  if (!faLoading) faLoading = (async () => {
    onProgress?.(0.05);
    const m = await import(faBase + '/dist/face-api.esm.js');
    const fa = m.default && m.default.nets ? m.default : m;
    try { await fa.tf.setBackend('webgl'); } catch {}
    await fa.tf.ready();
    onProgress?.(0.3);
    await fa.nets.tinyFaceDetector.loadFromUri(faBase + '/model');
    onProgress?.(0.45);
    await fa.nets.faceLandmark68TinyNet.loadFromUri(faBase + '/model');
    onProgress?.(0.6);
    await fa.nets.faceRecognitionNet.loadFromUri(faBase + '/model');
    onProgress?.(1);
    FA = fa; return fa;
  })();
  try { return await faLoading; } catch (e) { faLoading = null; throw e; }
}
export const faceApiReady = () => !!FA;
export async function faceDescriptors(src, inputSize = 416) {
  if (!FA) return [];
  const r = await FA.detectAllFaces(src, new FA.TinyFaceDetectorOptions({ inputSize, scoreThreshold: 0.5 })).withFaceLandmarks(true).withFaceDescriptors();
  return r.map(f => ({ box: f.detection.box, descriptor: f.descriptor }));
}
export function faceDistance(a, b) { let s = 0; for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; s += d * d; } return Math.sqrt(s); }
