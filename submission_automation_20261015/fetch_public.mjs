// Run from the repository root. Remote code is treated solely as text/bytes.
import fs from 'node:fs/promises';
import crypto from 'node:crypto';
const origin = 'https://challenge.tower-benchmark.com';
const dir = new URL('./raw_site/', import.meta.url);
await fs.mkdir(dir, {recursive:true});
const manifest=[];
const seen=new Set();
const queue=['/', '/robots.txt', '/manifest.json', '/manifest.webmanifest'];
while(queue.length && seen.size<60){
  const url=new URL(queue.shift(),origin);
  if(url.origin!==origin || seen.has(url.href)) continue;
  seen.add(url.href);
  await new Promise(r=>setTimeout(r,1100));
  const fetched_at=new Date().toISOString();
  const response=await fetch(url,{redirect:'manual',signal:AbortSignal.timeout(30000)});
  const bytes=Buffer.from(await response.arrayBuffer());
  // Windows is case-insensitive: fetched manifest.json must not collide with MANIFEST.json.
  const file=url.pathname==='/'?'index.html':url.pathname==='/manifest.json'?'site_manifest.json':url.pathname.slice(1).replaceAll('/','__');
  await fs.writeFile(new URL(file,dir),bytes);
  manifest.push({url:url.href,status:response.status,sha256:crypto.createHash('sha256').update(bytes).digest('hex'),fetched_at,file,content_type:response.headers.get('content-type'),bytes:bytes.length});
  await fs.writeFile(new URL('MANIFEST.json',dir),JSON.stringify(manifest,null,2)+'\n');
  console.log(response.status,file,bytes.length);
  if(response.status!==200 || (file!=='index.html' && response.headers.get('content-type')?.includes('text/html'))) continue;
  const text=bytes.toString('utf8');
  if(file==='index.html'){
    for(const m of text.matchAll(/(?:src|href)=["']([^"']+)["']/g)){
      if(/\.(?:js|css|json|webmanifest)(?:\?|$)/.test(m[1])) queue.push(m[1]);
    }
  }
  if(/\.(js|css)$/.test(file)){
    for(const m of text.matchAll(/(?:["'])([^"'\s]+\.(?:js|css))(?:["'])/g)){
      const asset=new URL(m[1],m[1].startsWith('assets/')?origin:url); if(asset.origin===origin) queue.push(asset.href);
    }
    const maps=[...text.matchAll(/sourceMappingURL=([^\s*]+)/g)];
    if(maps.length) for(const m of maps) queue.push(new URL(m[1],url).href);
    else queue.push(url.href+'.map');
  }
}
