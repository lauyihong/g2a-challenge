"""Import existing JSON metrics and diagnostics into TensorBoard once."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from torch.utils.tensorboard import SummaryWriter

run=Path('/nvme4/tower-challenge-training/runs/first_batch_dp_v0')
writer=SummaryWriter(str(run/'tensorboard'))
for row in map(json.loads,(run/'metrics.jsonl').read_text().splitlines()):
    for key in ['train_noise_mse','validation_noise_mse','validation_sample_normalized_mse']:
        writer.add_scalar('loss/'+key,row[key],row['step'])
    writer.add_scalar('system/elapsed_seconds',row['elapsed_seconds'],row['step'])
for name in ['training_curves','action_prediction_example']:
    writer.add_image('diagnostics/'+name,np.asarray(Image.open(run/(name+'.png')).convert('RGB')),2000,dataformats='HWC')
writer.add_image('data/episode_1_four_views',np.asarray(Image.open(run.parents[1]/'prepared/episode_1_preview.jpg').convert('RGB')),0,dataformats='HWC')
writer.add_text('experiment/config',(run/'config.json').read_text(),0)
writer.add_text('experiment/summary',(run/'summary.json').read_text(),2000)
writer.close()
print('TENSORBOARD_IMPORT_COMPLETE')
