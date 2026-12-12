// Tiny IndexedDB key-value store. Everything stays on this device.
let dbp = null;
function db() {
  if (!dbp) dbp = new Promise((res, rej) => {
    const r = indexedDB.open('neuronal-vision', 1);
    r.onupgradeneeded = () => r.result.createObjectStore('kv');
    r.onsuccess = () => res(r.result);
    r.onerror = () => rej(r.error);
  });
  return dbp;
}
async function tx(mode, fn) {
  const d = await db();
  return new Promise((res, rej) => {
    const t = d.transaction('kv', mode);
    const s = t.objectStore('kv');
    const out = fn(s);
    t.oncomplete = () => res(out && 'result' in out ? out.result : undefined);
    t.onerror = () => rej(t.error);
    t.onabort = () => rej(t.error);
  });
}
export async function get(key, fallback = null) {
  try { const v = await tx('readonly', s => s.get(key)); return v === undefined ? fallback : v; }
  catch { return fallback; }
}
export async function set(key, val) {
  try { await tx('readwrite', s => s.put(val, key)); return true; } catch (e) { console.warn('store.set', key, e); return false; }
}
export async function del(key) {
  try { await tx('readwrite', s => s.delete(key)); } catch {}
}
export async function keys() {
  try { return await tx('readonly', s => s.getAllKeys()); } catch { return []; }
}
export async function clearAll() {
  try { await tx('readwrite', s => s.clear()); } catch {}
}
// Small sync settings in localStorage (guarded).
export function loadJSON(k, fb) { try { const v = localStorage.getItem(k); return v ? JSON.parse(v) : fb; } catch { return fb; } }
export function saveJSON(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch {} }
