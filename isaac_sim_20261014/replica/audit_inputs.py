import pathlib,json,hashlib,datetime
W=pathlib.Path('/root/autodl-tmp/tower_sim')
paths=[W/'assets/station/station.usdz',W/'assets/blocks/base/block_base.usd',W/'assets/manifest.json',W/'reference/protocol/data_protocol.json',W/'reference/protocol/task3-2_track_10hz.json',W/'reference/protocol/tower_protocol.py',W/'reference/simulation/mapping.json']+list((W/'reference/closed_loop/scenes').glob('*.json'))
rec={'time_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'sha256':{str(p.relative_to(W)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},'demonstrations':{p.name:{'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in (W/'data/task3-2_vertical_stacking_2').glob('*.hdf5')}}
(W/'replica/results/input_manifest.json').write_text(json.dumps(rec,indent=2));print('INPUT_MANIFEST',len(rec['sha256']),len(rec['demonstrations']))
