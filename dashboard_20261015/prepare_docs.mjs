// Split dashboard data into one JSON file per database document, ready for ArtifactData batch writes (2026-10-15).
// usage: node dashboard_20261015/prepare_docs.mjs [--now ISO]
// Inputs (data/): models.json, runs.json, experiments.json, official.json, meta.json, sprites_manifest.json,
//                 videos_media.json, assets_map.json ({"<published media path>": "<asset url>"}).
// Output: data/docs/<collection>/<doc_id>.json and data/docs/writes_<n>.json (batches of <= 45 writes, <= 900 KB).
// Only media that already have an uploaded asset url are referenced; nothing else is invented.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const D = p => path.join(ROOT, 'data', p);
const read = (p, fb) => { try { return JSON.parse(fs.readFileSync(D(p), 'utf8')); } catch (e) { if (fb === undefined) throw e; return fb; } };
const nowArg = process.argv.indexOf('--now');
const NOW = nowArg > 0 ? process.argv[nowArg + 1] : new Date().toISOString().replace(/\.\d+Z$/, 'Z');

const assets = read('assets_map.json', {});
const sprites = read('sprites_manifest.json', {});
const models = read('models.json');
const runs = read('runs.json');
const experiments = read('experiments.json');
const official = read('official.json', null);
const meta = read('meta.json', {});
const media = read('videos_media.json', []);

const OUT = D('docs');
fs.rmSync(OUT, { recursive: true, force: true });
const docs = [];
const put = (collection, id, body) => {
  const dir = path.join(OUT, collection);
  fs.mkdirSync(dir, { recursive: true });
  const file = path.join(dir, id + '.json');
  const text = JSON.stringify(body);
  if (Buffer.byteLength(text) > 250 * 1024) throw new Error(`${collection}/${id} is ${Buffer.byteLength(text)} bytes, over the 256 KiB document limit`);
  fs.writeFileSync(file, text);
  docs.push({ collection, id, file, bytes: Buffer.byteLength(text) });
};

for (const m of models) put('models', m.id, m);

const rowsByKey = new Map();
for (const r of runs) {
  const sp = sprites[r.id];
  const url = sp && assets[sp.file];
  const body = { ...r, sprite: url ? { file: sp.file, url, cell_w: sp.cell_w, cell_h: sp.cell_h, cols: sp.cols, rows: sp.rows } : null };
  for (const row of body.rows || []) rowsByKey.set(row.k, row);
  put('runs', r.id, body);
}

let videoCount = 0;
for (const v of media) {
  const url = assets[v.file];
  if (!url) continue;
  const row = rowsByKey.get(v.k);
  if (!row) throw new Error(`video ${v.k} has no matching run row`);
  row.video = true;
  put('videos', v.k, {
    k: v.k, run_id: v.run_id, url, duration_s: v.duration_s, fps: v.fps, width: v.width, height: v.height, bytes: v.bytes,
    rerun: !!v.rerun, tier: v.tier ?? null,
    events: { release1_s: row.releases_s?.[0] ?? null, release2_s: row.releases_s?.[1] ?? null, first_success_s: row.first_success_s ?? null, end_s: row.seconds ?? null },
  });
  videoCount++;
}
// rewrite runs whose rows gained video flags
for (const r of runs) put('runs', r.id, JSON.parse(fs.readFileSync(path.join(OUT, 'runs', r.id + '.json'), 'utf8')));

for (const e of experiments) put('experiments', e.id, { ...e, created_by: e.created_by || 'claude', updated_utc: e.updated_utc || NOW });
if (official) put('meta', 'official', official);
put('meta', 'status', { ...meta, built_utc: meta.built_utc || NOW, published_utc: NOW, videos: videoCount });

// de-duplicate (runs were written twice) keeping the last file per doc
const uniq = new Map(docs.map(d => [`${d.collection}/${d.id}`, d]));
const ordered = [...uniq.values()].sort((a, b) => (a.collection === 'meta') - (b.collection === 'meta'));   // meta/status last
const batches = [];
let cur = [], size = 0;
for (const d of ordered) {
  if (cur.length >= 45 || size + d.bytes > 900 * 1024) { batches.push(cur); cur = []; size = 0; }
  cur.push({ op: 'set', collection: d.collection, doc_id: d.id, file_path: d.file });
  size += d.bytes;
}
if (cur.length) batches.push(cur);
batches.forEach((b, i) => fs.writeFileSync(path.join(OUT, `writes_${i + 1}.json`), JSON.stringify(b, null, 1)));
const by = {};
for (const d of uniq.values()) by[d.collection] = (by[d.collection] || 0) + 1;
console.log(JSON.stringify({ docs: uniq.size, by, batches: batches.map(b => b.length), videos: videoCount, sprites_with_url: runs.filter(r => sprites[r.id] && assets[sprites[r.id].file]).length }));
