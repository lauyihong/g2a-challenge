// Endurance test of a public tower-infer-v1 endpoint from this PC (Node 24, no dependencies), 2026-10-15.
// Mimics the official evaluation worker: N concurrent connections, each: metadata, reset (seed 0), then STEPS infer
// requests with four 480x640 RGB uint8 images (zeros), step_index += 16, PAUSE seconds between steps.
// The URL is read from the private sheet block "Model name: <NAME>" (next line "Model URL: ...") and never printed.
// usage: node endurance_node.mjs "<model name line text>" CONNECTIONS STEPS PAUSE_S OUT.json
import fs from 'node:fs';

const [, , NAME, CONN = '2', STEPS = '132', PAUSE = '4', OUT = 'endurance_node.json'] = process.argv;
const SHEET = 'C:/Users/arche/Documents/tower-challenge/submission/TASK32_MODELS_PRIVATE.txt';
const lines = fs.readFileSync(SHEET, 'utf8').split(/\r?\n/);
const at = lines.findIndex(l => l.trim() === `Model name: ${NAME}`);
if (at < 0 || !lines[at + 1].startsWith('Model URL: ')) { console.error('model block not found'); process.exit(2); }
const URL_ = lines[at + 1].slice('Model URL: '.length).trim();

// ---- minimal MessagePack with NumPy ext 42 ([dtype, shape, bytes]) ----
class Ext { constructor(type, data) { this.type = type; this.data = data; } }
class F64 { constructor(v) { this.v = v; } }
class Arr { constructor(dtype, shape, bytes) { this.dtype = dtype; this.shape = shape; this.bytes = bytes; } }
function enc(v, out) {
  if (v === null || v === undefined) out.push(Buffer.from([0xc0]));
  else if (v === true || v === false) out.push(Buffer.from([v ? 0xc3 : 0xc2]));
  else if (v instanceof F64) { const b = Buffer.alloc(9); b[0] = 0xcb; b.writeDoubleBE(v.v, 1); out.push(b); }
  else if (typeof v === 'number' && Number.isInteger(v) && v >= 0 && v < 2 ** 32) {
    if (v < 128) out.push(Buffer.from([v]));
    else { const b = Buffer.alloc(5); b[0] = 0xce; b.writeUInt32BE(v, 1); out.push(b); }
  } else if (typeof v === 'number') { const b = Buffer.alloc(9); b[0] = 0xcb; b.writeDoubleBE(v, 1); out.push(b); }
  else if (typeof v === 'string') {
    const s = Buffer.from(v, 'utf8');
    if (s.length < 32) out.push(Buffer.from([0xa0 | s.length]));
    else if (s.length < 256) out.push(Buffer.from([0xd9, s.length]));
    else { const h = Buffer.alloc(3); h[0] = 0xda; h.writeUInt16BE(s.length, 1); out.push(h); }
    out.push(s);
  } else if (Buffer.isBuffer(v)) {
    const h = Buffer.alloc(5); h[0] = 0xc6; h.writeUInt32BE(v.length, 1); out.push(h, v);
  } else if (v instanceof Arr) {
    const inner = pack([v.dtype, v.shape, v.bytes]);
    const h = Buffer.alloc(6); h[0] = 0xc9; h.writeUInt32BE(inner.length, 1); h[5] = 42; out.push(h, inner);
  } else if (Array.isArray(v)) {
    if (v.length < 16) out.push(Buffer.from([0x90 | v.length]));
    else { const h = Buffer.alloc(3); h[0] = 0xdc; h.writeUInt16BE(v.length, 1); out.push(h); }
    for (const x of v) enc(x, out);
  } else {
    const keys = Object.keys(v);
    if (keys.length < 16) out.push(Buffer.from([0x80 | keys.length]));
    else { const h = Buffer.alloc(3); h[0] = 0xde; h.writeUInt16BE(keys.length, 1); out.push(h); }
    for (const k of keys) { enc(k, out); enc(v[k], out); }
  }
}
function pack(v) { const out = []; enc(v, out); return Buffer.concat(out); }
function unpack(buf) {
  let i = 0;
  const str = n => { const s = buf.toString('utf8', i, i + n); i += n; return s; };
  const bin = n => { const b = buf.subarray(i, i + n); i += n; return b; };
  const arr = n => { const a = []; for (let k = 0; k < n; k++) a.push(dec()); return a; };
  const map = n => { const o = {}; for (let k = 0; k < n; k++) { const key = dec(); o[key] = dec(); } return o; };
  const ext = (n) => { const t = buf.readInt8(i); i += 1; const d = bin(n); if (t === 42) { const [dtype, shape, bytes] = unpack(d); return new Arr(dtype, shape, bytes); } return new Ext(t, d); };
  function dec() {
    const b = buf[i++];
    if (b <= 0x7f) return b;
    if (b >= 0xe0) return b - 256;
    if ((b & 0xf0) === 0x80) return map(b & 0x0f);
    if ((b & 0xf0) === 0x90) return arr(b & 0x0f);
    if ((b & 0xe0) === 0xa0) return str(b & 0x1f);
    switch (b) {
      case 0xc0: return null; case 0xc2: return false; case 0xc3: return true;
      case 0xc4: { const n = buf[i]; i += 1; return bin(n); }
      case 0xc5: { const n = buf.readUInt16BE(i); i += 2; return bin(n); }
      case 0xc6: { const n = buf.readUInt32BE(i); i += 4; return bin(n); }
      case 0xc7: { const n = buf[i]; i += 1; return ext(n); }
      case 0xc8: { const n = buf.readUInt16BE(i); i += 2; return ext(n); }
      case 0xc9: { const n = buf.readUInt32BE(i); i += 4; return ext(n); }
      case 0xca: { const v = buf.readFloatBE(i); i += 4; return v; }
      case 0xcb: { const v = buf.readDoubleBE(i); i += 8; return v; }
      case 0xcc: { const v = buf[i]; i += 1; return v; }
      case 0xcd: { const v = buf.readUInt16BE(i); i += 2; return v; }
      case 0xce: { const v = buf.readUInt32BE(i); i += 4; return v; }
      case 0xcf: { const v = Number(buf.readBigUInt64BE(i)); i += 8; return v; }
      case 0xd0: { const v = buf.readInt8(i); i += 1; return v; }
      case 0xd1: { const v = buf.readInt16BE(i); i += 2; return v; }
      case 0xd2: { const v = buf.readInt32BE(i); i += 4; return v; }
      case 0xd3: { const v = Number(buf.readBigInt64BE(i)); i += 8; return v; }
      case 0xd4: return ext(1); case 0xd5: return ext(2); case 0xd6: return ext(4); case 0xd7: return ext(8); case 0xd8: return ext(16);
      case 0xd9: { const n = buf[i]; i += 1; return str(n); }
      case 0xda: { const n = buf.readUInt16BE(i); i += 2; return str(n); }
      case 0xdb: { const n = buf.readUInt32BE(i); i += 4; return str(n); }
      case 0xdc: { const n = buf.readUInt16BE(i); i += 2; return arr(n); }
      case 0xdd: { const n = buf.readUInt32BE(i); i += 4; return arr(n); }
      case 0xde: { const n = buf.readUInt16BE(i); i += 2; return map(n); }
      case 0xdf: { const n = buf.readUInt32BE(i); i += 4; return map(n); }
      default: throw new Error('unsupported msgpack byte 0x' + b.toString(16));
    }
  }
  return dec();
}

// ---- one episode ----
const f32 = a => Buffer.from(new Float32Array(a).buffer);
const IMG = Buffer.alloc(480 * 640 * 3);
const CAMS = ['left_back_camera', 'right_front_camera', 'left_wrist_camera', 'back_wrist_camera'];
const INSTR = 'Use both arms cooperatively to stack the Jenga blocks vertically at the designated target position.';
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function episode(n, steps, pause) {
  const rec = { conn: n, rtt_s: [], completed_steps: 0, error: null, close_code: null, close_reason: null };
  const t0 = Date.now();
  const queue = []; let waiter = null; let closed = null;
  let ws;
  try { ws = new WebSocket(URL_, { headers: { 'X-Tower-Task-Variant': 'task3-2_vertical_stacking_2' } }); }
  catch { ws = new WebSocket(URL_); }
  ws.binaryType = 'arraybuffer';
  ws.onmessage = ev => { const m = unpack(Buffer.from(ev.data)); if (waiter) { const w = waiter; waiter = null; w.resolve(m); } else queue.push(m); };
  ws.onclose = ev => { closed = ev; if (waiter) { const w = waiter; waiter = null; w.reject(new Error(`closed ${ev.code} ${ev.reason}`)); } };
  ws.onerror = () => {};
  const recv = (ms) => new Promise((resolve, reject) => {
    if (queue.length) return resolve(queue.shift());
    if (closed) return reject(new Error(`closed ${closed.code} ${closed.reason}`));
    waiter = { resolve, reject };
    setTimeout(() => { if (waiter && waiter.resolve === resolve) { waiter = null; reject(new Error('timeout')); } }, ms);
  });
  try {
    await new Promise((res, rej) => { ws.onopen = res; setTimeout(() => rej(new Error('open timeout')), 20000); });
    rec.connect_s = (Date.now() - t0) / 1000;
    const t1 = Date.now(); const md = await recv(10000); rec.metadata_s = (Date.now() - t1) / 1000;
    rec.policy_id = md.policy_id; rec.identity_prefix = String(md.artifact_identity).slice(0, 23);
    const base = { protocol: 'tower-infer-v1', session_id: `node-endurance-${n}`, policy_id: md.policy_id };
    ws.send(pack({ ...base, trial_id: `node-${n}`, request_id: 'reset', type: 'reset', seed: 0 }));
    const ack = await recv(30000); if (ack.type !== 'reset_ack') throw new Error('no reset_ack');
    for (let s = 0; s < steps; s++) {
      const obs = { schema: 'tower-challenge-observation-v1', step_index: 16 * s, sim_time_s: new F64(1.6 * s), task_variant: 'task3-2_vertical_stacking_2', instruction: INSTR,
        joint_positions: new Arr('<f4', [2, 7], f32(new Array(14).fill(0))), gripper_widths_m: new Arr('<f4', [2], f32([0.05, 0.05])),
        images: Object.fromEntries(CAMS.map(c => [c, new Arr('|u1', [480, 640, 3], IMG)])) };
      const t2 = Date.now();
      ws.send(pack({ ...base, trial_id: `node-${n}`, request_id: `infer-${s}`, type: 'infer', observation: obs }));
      const r = await recv(180000);
      if (r.type !== 'infer_result') throw new Error('reply type ' + r.type + ' ' + JSON.stringify(r).slice(0, 200));
      if (!(r.actions instanceof Arr) || r.actions.dtype !== '<f4') throw new Error('bad actions');
      rec.rtt_s.push((Date.now() - t2) / 1000); rec.completed_steps++;
      if (s < steps - 1) await sleep(pause * 1000);
    }
    ws.close(1000);
  } catch (e) { rec.error = String(e.message || e); }
  await sleep(500);
  if (closed) { rec.close_code = closed.code; rec.close_reason = closed.reason; }
  rec.seconds = (Date.now() - t0) / 1000;
  const q = [...rec.rtt_s].sort((a, b) => a - b);
  if (q.length) rec.rtt_summary = { median: q[q.length >> 1], p90: q[Math.floor(0.9 * (q.length - 1))], max: q[q.length - 1] };
  rec.ok = !rec.error && rec.completed_steps === steps;
  return rec;
}

const started = new Date().toISOString();
const recs = await Promise.all(Array.from({ length: +CONN }, (_, n) => episode(n, +STEPS, +PAUSE)));
const result = { model: NAME, started_utc: started, finished_utc: new Date().toISOString(), all_ok: recs.every(r => r.ok), connections: recs };
fs.writeFileSync(OUT, JSON.stringify(result, null, 1));
console.log(JSON.stringify({ all_ok: result.all_ok, per_connection: recs.map(r => ({ conn: r.conn, ok: r.ok, steps: r.completed_steps, seconds: r.seconds, metadata_s: r.metadata_s, rtt: r.rtt_summary, error: r.error, close: r.close_code })) }));
process.exit(result.all_ok ? 0 : 1);
