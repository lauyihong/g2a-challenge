"""Mirror local-only JAX JSON metrics into the existing local TensorBoard."""
import json,time,sys
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
R=Path('/nvme4/tower-challenge-training');name=sys.argv[1] if len(sys.argv)>1 else 'pi05_lora_s42';run=R/'comparison/runs'/name;dest=R/'runs'/name/'tensorboard'
cursor=run/'tensorboard_cursor.json';last=json.loads(cursor.read_text()) if cursor.exists() else -1
writer=SummaryWriter(str(dest));deadline=time.monotonic()+7200
while time.monotonic()<deadline:
 p=run/'metrics.jsonl'
 if p.exists():
  for line in p.read_text().splitlines():
   try:row=json.loads(line)
   except json.JSONDecodeError:continue
   step=row['step']
   if step<=last:continue
   for k,v in row.items():
    if k!='step' and isinstance(v,(int,float)):writer.add_scalar(k,v,step)
   if 'device_memory' in row:writer.add_scalar('peak_gpu_mib',row['device_memory']['peak_bytes_in_use']/1024**2,step)
   writer.flush();last=step;cursor.write_text(json.dumps(last))
 if (run/'complete.json').exists():break
 time.sleep(15)
writer.close()
