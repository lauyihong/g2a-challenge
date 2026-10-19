// Saves a verbatim copy of https://challenge.tower-benchmark.com/docs/ (HTML), a readable text version, the
// search index and the two starter-kit zips. Run: node official_docs_20261015/fetch_docs.mjs
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
const BASE = 'https://challenge.tower-benchmark.com/docs/';
const DIR = path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'));
const PAGES = ['', 'getting-started/', 'walkthrough/', 'websocket/', 'encoding/', 'observations/', 'actions/', 'reset-seeds/',
  'task-prompts/', 'qualification/', 'results/', 'python-example/', 'agent-skill/'];
const EXTRA = ['search/search_index.json', 'sitemap.xml', 'downloads/tower-policy-adapter.zip', 'downloads/tower-policy-example.zip'];
const decode = s => s.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;|&#x27;/g, "'").replace(/&nbsp;/g, ' ').replace(/&rarr;/g, '→').replace(/&amp;/g, '&');
function toText(html) {
  let a = (html.match(/<article[\s\S]*?<\/article>/) || [html])[0];
  a = a.replace(/<a class="headerlink"[\s\S]*?<\/a>/g, '').replace(/<script[\s\S]*?<\/script>/g, '').replace(/<style[\s\S]*?<\/style>/g, '');
  // Code blocks are swapped for placeholders until the end: their decoded text (e.g. "<f4") must not be taken for tags.
  const blocks = [];
  a = a.replace(/<pre[^>]*>([\s\S]*?)<\/pre>/g, (_, c) => { blocks.push('\n```\n' + decode(c.replace(/<[^>]+>/g, '')).replace(/\n+$/, '') + '\n```\n'); return `\u0000PRE${blocks.length - 1}\u0000`; });
  a = a.replace(/<h([1-6])[^>]*>([\s\S]*?)<\/h\1>/g, (_, n, t) => '\n' + '#'.repeat(+n) + ' ' + t.replace(/<[^>]+>/g, '').trim() + '\n');
  a = a.replace(/<li[^>]*>/g, '\n- ').replace(/<\/(p|div|ul|ol|table|tr|h\d)>/g, '\n').replace(/<br\s*\/?>/g, '\n').replace(/<\/t[dh]>/g, ' | ');
  a = a.replace(/<a [^>]*href="([^"]+)"[^>]*>([\s\S]*?)<\/a>/g, (_, h, t) => `${t.replace(/<[^>]+>/g, '')} (${h})`);
  a = decode(a.replace(/<code>([\s\S]*?)<\/code>/g, '`$1`').replace(/<[^>]+>/g, ''));
  a = a.replace(/\u0000PRE(\d+)\u0000/g, (_, i) => blocks[+i]);
  return a.split('\n').map(l => l.replace(/[ \t]+$/g, '')).join('\n').replace(/\n{3,}/g, '\n\n').trim() + '\n';
}
const manifest = { source: BASE, fetched_utc: new Date().toISOString(), files: [] };
for (const p of PAGES) {
  const r = await fetch(BASE + p); const html = await r.text();
  const name = (p.replace(/\/$/, '') || 'index');
  fs.writeFileSync(path.join(DIR, 'html', name + '.html'), html);
  fs.writeFileSync(path.join(DIR, 'text', name + '.md'), `<!-- source: ${BASE + p} | fetched ${manifest.fetched_utc} -->\n\n` + toText(html));
  manifest.files.push({ url: BASE + p, status: r.status, bytes: html.length, sha256: crypto.createHash('sha256').update(html).digest('hex'), saved: `html/${name}.html`, text: `text/${name}.md` });
}
for (const e of EXTRA) {
  const r = await fetch(BASE + e); const buf = Buffer.from(await r.arrayBuffer());
  const out = e.startsWith('downloads/') ? e : path.basename(e);
  fs.writeFileSync(path.join(DIR, out), buf);
  manifest.files.push({ url: BASE + e, status: r.status, bytes: buf.length, sha256: crypto.createHash('sha256').update(buf).digest('hex'), saved: out });
}
fs.writeFileSync(path.join(DIR, 'MANIFEST.json'), JSON.stringify(manifest, null, 1));
console.log(manifest.files.map(f => `${f.status} ${String(f.bytes).padStart(7)} ${f.saved}`).join('\n'));
