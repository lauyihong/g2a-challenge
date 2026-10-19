// Local preview of index.html with an in-memory stand-in for the claude.ai `db` capability (2026-10-15).
// Serves http://localhost:8787/ ; data from ./data/*.json, media from ./media/. Development only; never published.
// usage: node dashboard_20261015/dev_harness.mjs
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT || 8787);
const read = (p, fb) => { try { return JSON.parse(fs.readFileSync(path.join(ROOT, p), 'utf8')); } catch { return fb; } };

function collections() {
  const sprites = read('data/sprites_manifest.json', {});
  const runs = read('data/runs.json', []).map(r => {
    const sp = sprites[r.id];
    return sp ? { ...r, sprite: { ...sp, url: '/media/' + sp.file } } : r;
  });
  const rowsByKey = new Map(runs.flatMap(r => (r.rows || []).map(x => [x.k, x])));
  const videos = read('data/videos_media.json', []).map(v => {
    const row = rowsByKey.get(v.k) || {};
    return { ...v, id: v.k, url: '/media/' + v.file,
      events: { release1_s: row.releases_s?.[0] ?? null, release2_s: row.releases_s?.[1] ?? null, first_success_s: row.first_success_s ?? null, end_s: row.seconds ?? null } };
  });
  return {
    models: read('data/models.json', []), runs, experiments: read('data/experiments.json', []), experiment_notes: [],
    videos, video_requests: [],
    meta: { status: read('data/meta.json', null), official: read('data/official.json', null) },
  };
}

const MOCK = `
(() => {
  const listeners = new Map();
  let store = null;
  const load = async () => { if (!store) store = await (await fetch('/__data')).json(); return store; };
  const docSnap = (id, data) => ({ id, exists: data !== undefined && data !== null, data: () => data, metadata: { fromCache: false, hasPendingWrites: false } });
  const emit = name => (listeners.get(name) || []).forEach(fn => fn());
  const coll = name => ({
    path: name,
    onSnapshot(next) {
      const fire = async () => { const s = await load(); const arr = s[name] || []; next({ docs: arr.map(d => docSnap(d.id || d.k, d)), size: arr.length, empty: !arr.length, docChanges: () => [], metadata: {} }); };
      listeners.set(name, [...(listeners.get(name) || []), fire]); setTimeout(fire, 300); return () => {};
    },
    doc(id) { return docRef(name + '/' + id); },
    async add(data) { const s = await load(); const id = 'n' + Math.random().toString(36).slice(2, 8); (s[name] = s[name] || []).push({ id, ...data }); emit(name); return docRef(name + '/' + id); },
  });
  const docRef = p => {
    const [c, id] = p.split('/');
    return {
      id, path: p,
      async get() { const s = await load(); return docSnap(id, c === 'meta' ? s.meta[id] : (s[c] || []).find(d => (d.id || d.k) === id)); },
      async set(data) { const s = await load(); s[c] = (s[c] || []).filter(d => d.id !== id); s[c].push({ id, ...data }); emit(c); },
      async update(data) { const s = await load(); const d = (s[c] || []).find(x => x.id === id); if (!d) throw { code: 'invalid_argument' }; Object.assign(d, data); emit(c); },
      async delete() { const s = await load(); s[c] = (s[c] || []).filter(d => d.id !== id); emit(c); },
      onSnapshot(next) { setTimeout(async () => { const s = await load(); next(docSnap(id, c === 'meta' ? s.meta[id] : (s[c] || []).find(d => d.id === id))); }, 300); return () => {}; },
      collection(sub) { return coll(p + '/' + sub); },
    };
  };
  const db = { collection: coll, doc: docRef };
  window.claude = { use: async name => name === 'db' ? db : name === 'user' ? { can: async () => true } : null };
})();`;

const RESET = 'html{color-scheme:light}:root{padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}body{margin:0;font:14px system-ui,sans-serif}img{max-width:100%}[hidden]{display:none!important}';
const TYPES = { '.mp4': 'video/mp4', '.jpg': 'image/jpeg', '.png': 'image/png', '.json': 'application/json' };

http.createServer((req, res) => {
  const url = new URL(req.url, 'http://x');
  if (url.pathname === '/' || url.pathname === '/index.html') {
    const theme = url.searchParams.get('theme');
    const page = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
    res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
    res.end(`<!doctype html><html${theme ? ` data-theme="${theme}"` : ''}><head><meta charset=utf8><meta name=viewport content="width=device-width,initial-scale=1,viewport-fit=cover"><style>${RESET}</style></head><body>${url.searchParams.has('nodb') ? '' : `<script>${MOCK}</script>`}${page}</body></html>`);
    return;
  }
  if (url.pathname === '/__data') { res.writeHead(200, { 'content-type': 'application/json' }); res.end(JSON.stringify(collections())); return; }
  if (url.pathname.startsWith('/media/')) {
    const f = path.join(ROOT, path.normalize(url.pathname).replace(/^([\\/])+/, ''));
    if (!f.startsWith(path.join(ROOT, 'media')) || !fs.existsSync(f)) { res.writeHead(404); res.end(); return; }
    const size = fs.statSync(f).size, type = TYPES[path.extname(f)] || 'application/octet-stream';
    const m = /bytes=(\d*)-(\d*)/.exec(req.headers.range || '');
    if (m) {
      const start = m[1] ? Number(m[1]) : 0, end = m[2] ? Math.min(Number(m[2]), size - 1) : size - 1;
      res.writeHead(206, { 'content-type': type, 'content-range': `bytes ${start}-${end}/${size}`, 'accept-ranges': 'bytes', 'content-length': end - start + 1 });
      fs.createReadStream(f, { start, end }).pipe(res); return;
    }
    res.writeHead(200, { 'content-type': type, 'content-length': size, 'accept-ranges': 'bytes' });
    fs.createReadStream(f).pipe(res); return;
  }
  res.writeHead(404); res.end();
}).listen(PORT, '127.0.0.1', () => console.log(`dashboard harness on http://localhost:${PORT}/`));
