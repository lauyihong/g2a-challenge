// Explicit allowlist: one anonymous, read-only public API GET. No cookies.
import fs from 'node:fs/promises';
import crypto from 'node:crypto';
const dir=new URL('./raw_site/',import.meta.url);
const manifest=JSON.parse(await fs.readFile(new URL('MANIFEST.json',dir),'utf8'));
for(const path of ['/sitemap.xml','/api/v1/auth/captcha']) {
  await new Promise(r=>setTimeout(r,1100));
  const url='https://challenge.tower-benchmark.com'+path;
  const fetched_at=new Date().toISOString();
  const r=await fetch(url,{redirect:'manual',signal:AbortSignal.timeout(30000)});
  const bytes=Buffer.from(await r.arrayBuffer());
  const file=path.slice(1).replaceAll('/','__')+(path.endsWith('captcha')?'.json':'');
  await fs.writeFile(new URL(file,dir),bytes);
  manifest.push({url,status:r.status,sha256:crypto.createHash('sha256').update(bytes).digest('hex'),fetched_at,file,content_type:r.headers.get('content-type'),bytes:bytes.length,kind:path.startsWith('/api/')?'public_api_get':'static'});
  await fs.writeFile(new URL('MANIFEST.json',dir),JSON.stringify(manifest,null,2)+'\n');
  console.log(r.status,file,bytes.toString('utf8'));
  if([401,403,429].includes(r.status)) break;
}
