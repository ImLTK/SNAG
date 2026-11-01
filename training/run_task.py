"""One scenario/seed per process: no live CUDA tensors survive task exit."""
import argparse, copy, gc, hashlib, json, os, pathlib, random, sys, time
ROOT=pathlib.Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'treefinder')]
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from pathlib import Path
import yaml
from execution_config import FIXED_EXECUTION_CONFIG
from training_schedule import print_training_schedule, resolve_training_schedule
from pilot_loss import (FIXED_LOSS_STRATEGY, HYBRID_GRADNORM_STRATEGY,
                        FIXED_AUXILIARY_COEFFICIENTS, M2F_COMPONENT_COEFFICIENTS,
                        M2F_FIXED_COEFFICIENT)


def project_python_hashes(root):
    """Bind checkpoints to project code, never generated virtual environments."""
    paths = list(root.glob('*.py'))
    for directory in ('src', 'stages', 'treefinder'):
        paths.extend((root / directory).rglob('*.py'))
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(paths)}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--scenario',required=True)
    parser.add_argument('--seed',type=int,required=True,choices=[42,2025,2026])
    parser.add_argument('--data',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--tune-only',action='store_true',help='Benchmark execution without starting experiment training')
    parser.add_argument('--loss-strategy',choices=[FIXED_LOSS_STRATEGY,HYBRID_GRADNORM_STRATEGY],
                        default=FIXED_LOSS_STRATEGY,
                        help='Proposal fixed objective by default; GradNorm requires explicit selection')
    args=parser.parse_args()
    if args.scenario!='random' and args.seed!=42:
        parser.error('Domain scenarios use seed42 only; three seeds are reserved for Random')
    from logging_config import load_logging_env,run_name
    load_logging_env(ROOT/'.env')
    import preflight
    preflight.check()
    folder=Path(args.output)/args.scenario/f'seed_{args.seed}'
    folder.mkdir(parents=True,exist_ok=True)
    checkpoints=sorted(folder.glob('*/latest.pt'),key=lambda p:p.stat().st_mtime)
    resume=str(checkpoints[-1]) if checkpoints else None
    env=globals().copy()
    env.update(DATA_ROOT=args.data,OUTPUT_ROOT=str(folder),SEED=args.seed,PILOT_TASK=args.scenario,
        LOSS_STRATEGY=args.loss_strategy,
        WANDB_PROJECT=os.environ.get('WANDB_PROJECT','treefinder-main'),
        WANDB_ENTITY=os.environ.get('WANDB_ENTITY') or 'gdkiet2006-fpt-university',
        WANDB_RUN_NAME=run_name(args.scenario,args.seed,resume is not None,args.loss_strategy)
                       + ('__fixed_proposal_eb8' if args.loss_strategy==FIXED_LOSS_STRATEGY else '__ablation_eb8'),
        RUN_SANITY_CHECK=True,RUN_TINY_OVERFIT_TEST=True,RUN_FULL_TRAINING=True,
        MIN_RESUME_ITERATION=None,PILOT_STOP_AFTER_ITERATION=None,RESUME_CHECKPOINT=resume,
        ORIGINAL_RESUME_CHECKPOINT=Path(resume) if resume else None,CACHE_SOURCE_ROOT=None,
        PRETRAINED_DINO_PATH=None,SCALE_DISTRIBUTION='Uniform(0.75, 1.25)',RUN={'num_workers':0})
    # A fresh EB8 run reads and validates this instance's own TreeFinder TIFFs.
    # Resume may reuse only its own digest-bound cache.
    def stage(name):
        p=ROOT/'stages'/f'{name}.py'
        print('STAGE',name,flush=True); exec(compile(p.read_text(encoding='utf-8'),str(p),'exec'),env)
    import mmdet.models,mmseg.models
    from CrossEarth.models.heads.rein_mask2former import ReinMask2FormerHead
    from mmengine.config import Config
    import pilot_data,pilot_runtime
    from pilot_model import TreeFinderDGModel
    env.update({k:v for k,v in vars(pilot_data).items() if not k.startswith('_')})
    env.update({k:v for k,v in vars(pilot_runtime).items() if not k.startswith('_')})
    env.update(TreeFinderDGModel=TreeFinderDGModel,MODEL_CONFIG=Config.fromfile(str(ROOT/'src/cross_earth_config.py')).model)
    from numbers_audit import write_runtime_audit
    env['write_runtime_audit']=write_runtime_audit
    stage('helpers'); stage('layout')
    configs={'random':'res_random','e_to_w':'res_state_EW','w_to_e':'res_state_WE','colorado':'res_state_CO',
             'climate':'res_climate1','climate_hard':'res_climate3','forest':'res_treetype1','forest_hard':'res_treetype3'}
    cfg=yaml.safe_load((ROOT/'configs'/f'{configs[args.scenario]}.yaml').read_text())
    cfg=env['scenario_config'](args.scenario,args.seed,env['TREEFINDER_ROOT'],env['TILE_DIR'],{args.scenario:cfg})
    from data_loader.by_state_split import StateSplitDataset
    from data_loader.random_split import RandomSplitDataset
    from data_loader.by_climate_split import ClimateSplitDataset
    from data_loader.by_tree_split import TreeSplitDataset
    from data_loader.utils import load_tile,augment_tile
    # Official constructors derive *_aux.csv from the MAIN metadata name.
    helper_cfg=copy.deepcopy(cfg); helper_cfg['data']['dataset_info']='tile_info224_v3.csv'
    classes={'by_state':StateSplitDataset,'random':RandomSplitDataset,
             'by_climate':ClimateSplitDataset,'by_tree_type':TreeSplitDataset}
    env['seed_all'](args.seed)
    datasets,ids=env['construct_splits'](helper_cfg,classes)
    (folder/'split.json').write_text(json.dumps(ids))
    env.update(BASE_DATASETS=datasets,TILE_IDS=ids,CFG=cfg,load_tile=load_tile,augment_tile=augment_tile,
               TREEFINDER_RELEASE_COMMIT='3191651e6d3dc11a69bfebf946be8f45ff28268f')
    path=folder/'identity.json'
    # A crash before the first recovery checkpoint leaves identity.json behind.
    # Rebuild the run from iteration zero; the identity comparison below still
    # rejects changed data, source, objective, schedule, or execution.
    env['SHARED_WEIGHT_ROOT']=str(Path(args.output)/'weights')
    for s,ds in datasets.items(): print(s,len(ds))
    env['verify_tiles'](datasets,load_tile,full_scan=False)
    stage('cache'); stage('data'); stage('weights')
    if not args.tune_only:
        stage('sanity'); stage('tiny')
    if resume is not None:
        if not path.is_file():
            raise ValueError('Recovery checkpoint exists but identity.json is missing')
        execution=env['RESUME_EXECUTION']
        if execution is None:
            raise ValueError('Recovery checkpoint has no physical execution metadata')
        if execution.get('effective_batch') != 8:
            raise ValueError('Cannot resume a non-EB8 checkpoint in production EB8 mode')
        if env['RESUME_SCHEDULE'].get('schedule_version') != 'proposal_eb8_native_v1':
            raise ValueError('Cannot resume an EB128 translated schedule')
        execution_audit={'resume_checkpoint':resume,'selected':execution}
        env['DINO_CHECKPOINT_SHA256']=json.loads(path.read_text()).get('dino_checkpoint_sha256')
    else:
        if args.loss_strategy==FIXED_LOSS_STRATEGY:
            trial_model=TreeFinderDGModel(env['converted_dino'],env['MODEL_CONFIG']).to(env['DEVICE'])
            trial_raw=None
            from torch.nn import functional as F
            for candidate_index,candidate in enumerate(env['train_loader']):
                if not candidate['valid'].any():
                    continue
                if env['domain_info']['prototype_enabled']:
                    small=F.interpolate(candidate['label'][:,None].float(),
                                        size=(128,128),mode='nearest')[:,0].long()
                    eligible=0
                    for domain in torch.unique(candidate['domain']):
                        if int(domain)<0: continue
                        labels=small[candidate['domain']==domain]
                        eligible+=int((labels==1).sum()>=20 and (labels==0).sum()>=20)
                    if eligible<2:
                        if candidate_index<63: continue
                        raise RuntimeError('Could not find a prototype-eligible EB8 '
                                           'trial batch in 64 source batches')
                trial_raw=candidate
                break
            if trial_raw is None:
                raise RuntimeError('No valid EB8 physical trial batch')
            trial_batch=pilot_runtime.to_device(trial_raw,env['DEVICE'])
            from eb8_execution import select_execution
            execution=select_execution(trial_model,trial_batch,env['domain_info']['prototype_enabled'],
                                       env['rng_state'],env['restore_rng'],folder/'execution_audit.json')
            del trial_model,trial_batch
            gc.collect();torch.cuda.empty_cache()
        else:
            execution=FIXED_EXECUTION_CONFIG
        execution_audit=(json.loads((folder/'execution_audit.json').read_text())
                         if (folder/'execution_audit.json').is_file() else {'selected':execution})
    training_schedule=resolve_training_schedule(len(datasets['train']),execution)
    env.update(TRAINING_SCHEDULE=training_schedule,SELECTED_EXECUTION=execution,
               EXECUTION_AUDIT=execution_audit)
    print_training_schedule(training_schedule)
    (folder/'schedule_audit.json').write_text(json.dumps(training_schedule,indent=2))
    if args.tune_only:
        print('Execution benchmark complete. No experiment optimizer update was retained.')
        return
    identity={'scenario':args.scenario,'seed':args.seed,'data':str(Path(args.data).resolve()),
              'config_sha256':hashlib.sha256((ROOT/'configs'/f'{configs[args.scenario]}.yaml').read_bytes()).hexdigest(),
              'split_sha256':hashlib.sha256(json.dumps(ids,sort_keys=True).encode('utf-8')).hexdigest(),
              'execution':{key:execution[key]
                           for key in ('effective_batch','microbatch','checkpointing')},
              'accumulation_steps':execution['effective_batch']//execution['microbatch'],
              'training_schedule':training_schedule,
              'dino_checkpoint_sha256':env['DINO_CHECKPOINT_SHA256'],
              'loss_weighting':{
                  'strategy':args.loss_strategy,
                  'm2f_fixed_coefficient':M2F_FIXED_COEFFICIENT,
                  'm2f_component_coefficients':dict(M2F_COMPONENT_COEFFICIENTS),
                  'auxiliary_coefficients':dict(FIXED_AUXILIARY_COEFFICIENTS),
                  'prototype_threshold_updates':training_schedule['prototype_threshold_updates'],
                  **({'gradnorm_tasks':['ref','mim','proto'],
                      'probe_reins_layer':7,'alpha':1.5,'learning_rate':0.025}
                     if args.loss_strategy==HYBRID_GRADNORM_STRATEGY else {})},
              'torch':torch.__version__,'cuda':torch.version.cuda,
              'source':project_python_hashes(ROOT)}
    if path.exists():
        if json.loads(path.read_text()) != identity:
            raise ValueError('Run identity differs from the existing checkpoint; use a fresh output root')
    else:
        path.write_text(json.dumps(identity,indent=2))
    if args.loss_strategy==HYBRID_GRADNORM_STRATEGY:
        from gradnorm_training import install
        install(pilot_runtime,folder/'gradnorm.jsonl',env.get('RESUME_EXECUTION'),
                training_schedule=training_schedule,
                resume_schedule=env.get('RESUME_SCHEDULE'))
    stage('train')
    result=json.loads((folder/'result.json').read_text())
    result['scenario']=args.scenario
    result['test_domain_metrics']=result['west_all_metrics']
    result['note']='west_* are legacy pilot key names; test domain is defined in split.json'
    (folder/'result.json').write_text(json.dumps(result,indent=2))
    env.clear(); gc.collect(); torch.cuda.empty_cache()

if __name__=='__main__': main()
