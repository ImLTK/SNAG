import argparse,json,pathlib
import numpy as np
p=argparse.ArgumentParser(); p.add_argument('--output',default='/workspace/results/snag_autotuned'); args=p.parse_args()
root=pathlib.Path(args.output)
rows=[]
for name in ['random','e_to_w','w_to_e','colorado','climate','climate_hard','forest','forest_hard']:
    records=[]
    required=[42,2025,2026] if name=='random' else [42]
    for seed in required:
        path=root/name/f'seed_{seed}'/'result.json'
        if path.exists(): records.append(json.loads(path.read_text()))
    row={'scenario':name,'completed_seeds':[r['seed'] for r in records],'required_seeds':required}
    if name!='random' and len(records)==1:
        row['summary_status']='complete'
        row['dead_tree']=records[0]['west_all_metrics']['dead_tree']
    elif len(records)==3:
        row['summary_status']='complete'
        row['dead_tree']={k:{'mean':float(np.mean([r['west_all_metrics']['dead_tree'][k] for r in records])),
                             'sample_std_ddof1':float(np.std([r['west_all_metrics']['dead_tree'][k] for r in records],ddof=1))}
                          for k in ['f1','precision','recall','iou']}
    else: row['summary_status']='pending required seeds'
    rows.append(row)
root.mkdir(parents=True,exist_ok=True)
(root/'three_seed_summary.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(rows,indent=2))
