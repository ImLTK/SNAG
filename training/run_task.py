"""One scenario/seed per process: no live CUDA tensors survive task exit."""
import argparse, copy, gc, hashlib, json, math, os, pathlib, random, sys, time
ROOT=pathlib.Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'treefinder')]
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from pathlib import Path
import yaml
from run_identity import DEFAULT_SPECTRAL, MODE_TO_VARIANT, SCENARIOS, read_json, resolve_run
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

def _stage_external_resume(resume_from, folder, run):
    """Stage a checkpoint (and sidecars) from a read-only Kaggle input into folder."""
    import shutil, zipfile
    src = Path(resume_from)
    if not src.exists():
        raise FileNotFoundError(f'Resume source does not exist: {src}')
    staged_dir = folder / 'resumed_from_input'
    # Find latest.pt (file or Kaggle-extracted zip dir)
    if src.is_file() and src.name == 'latest.pt':
        latest_src = src
        run_dir = src.parent
    elif (src / 'data.pkl').is_file() and (src / 'version').is_file():
        latest_src = src
        run_dir = src.parent
    else:
        candidates = sorted(
            [p for p in [src / 'latest.pt', *src.glob('*/latest.pt'), *src.glob('*/*/latest.pt')]
             if p.is_file() or ((p / 'data.pkl').is_file() and (p / 'version').is_file())],
            key=lambda p: p.stat().st_mtime,
        )
        if not candidates:
            raise FileNotFoundError(f'No latest.pt found under --resume-from {src}')
        latest_src = candidates[-1]
        run_dir = latest_src.parent
    parents = (run_dir, run_dir.parent, src)
    identity_source = next((parent / 'identity.json' for parent in parents
                            if (parent / 'identity.json').is_file()), None)
    if identity_source is None:
        raise ValueError('External resume requires the original identity.json')
    source_identity = read_json(identity_source)
    run.validate(source_identity, identity_source)
    local_identity = folder / 'identity.json'
    if local_identity.is_file():
        strip_data = lambda value: {k: v for k, v in value.items() if k != 'data'}
        if strip_data(read_json(local_identity)) != strip_data(source_identity):
            raise ValueError('External checkpoint conflicts with local run identity')
    staged_dir.mkdir(parents=True, exist_ok=True)
    def _copy_or_repack(item_src, dst_file):
        if item_src.is_file():
            shutil.copyfile(item_src, dst_file)
        elif item_src.is_dir() and (item_src / 'data.pkl').is_file():
            entries = sorted(p for p in item_src.rglob('*') if p.is_file())
            tmp = dst_file.with_suffix('.pt.tmp')
            with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
                for entry in entries:
                    zf.write(entry, dst_file.stem + '/' + entry.relative_to(item_src).as_posix())
            os.replace(tmp, dst_file)
        else:
            return False
        sha_src = item_src.with_suffix('.pt.sha256')
        sha_dst = dst_file.with_suffix('.pt.sha256')
        if sha_src.is_file():
            shutil.copyfile(sha_src, sha_dst)
        else:
            digest = hashlib.sha256()
            with dst_file.open('rb') as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    digest.update(chunk)
            sha_dst.write_text(digest.hexdigest() + '\n', encoding='ascii')
        return True
    latest_dst = staged_dir / 'latest.pt'
    _copy_or_repack(latest_src, latest_dst)
    for best_cand in (run_dir / 'best.pt', run_dir.parent / 'best.pt'):
        if best_cand.exists():
            _copy_or_repack(best_cand, staged_dir / 'best.pt')
            break
    for meta_name in ('identity.json', 'source_scan.json'):
        if not (folder / meta_name).is_file():
            for parent in (run_dir, run_dir.parent, src):
                if (parent / meta_name).is_file():
                    shutil.copyfile(parent / meta_name, folder / meta_name)
                    break
    return str(latest_dst)


def evaluate_best(checkpoint, supplied_identity, run, env, result_path):
    """Score a trusted selected checkpoint without constructing an optimizer."""
    from pilot_runtime import evaluate_dual_thresholds, verify_checkpoint_digest
    verify_checkpoint_digest(checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    run.validate(state.get("metadata") or {}, checkpoint)
    progress = state["progress"]
    tau = progress.get("best_threshold")
    if type(tau) not in (int, float) or not math.isfinite(tau) or not 0 <= tau <= 1:
        raise ValueError("Selected checkpoint has no valid source-selected threshold")
    if progress.get("iteration") != progress.get("best_iteration"):
        raise ValueError("Use the selected best.pt, not the last training checkpoint")
    if state["metadata"].get("stats") != env["stats"]:
        raise ValueError("Recreated source normalization differs from checkpoint metadata")
    converted = {name.removeprefix("backbone."): v for name, v in state["model"].items()
                 if name.startswith("backbone.")}
    model = env["TreeFinderDGModel"](converted, env["MODEL_CONFIG"],
                                     **env["MODEL_KWARGS"]).to(env["DEVICE"])
    model.load_state_dict(state["model"], strict=True)
    del state, converted
    scores = evaluate_dual_thresholds(model, env["west_loader"], env["DEVICE"], tau,
                                    env["global_metrics"])
    result = dict(status="completed", training_completed=True, evaluation_only=True,
                  scenario=run.scenario, seed=run.seed, ablation_id=run.variant,
                  spectral_mode=run.spectral_mode, ablation_flags=run.model_flags,
                  loss_strategy=run.loss_strategy, best_threshold=tau,
                  best_checkpoint_iteration=progress["best_iteration"],
                  checkpoint_sha256=checkpoint.with_suffix(".pt.sha256").read_text().strip(),
                  split_sha256=supplied_identity["split_sha256"],
                  config_sha256=supplied_identity["config_sha256"],
                  evaluation_source=project_python_hashes(ROOT),
                  west_all_metrics=scores["tuned"], test_all_metrics_fixed_0p5=scores["fixed_0p5"])
    staging = result_path.with_suffix(".json.tmp")
    staging.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staging.replace(result_path)
    run.completed(result_path)
    print(f"Saved both held-out thresholds: {result_path}", flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--scenario',required=True,choices=SCENARIOS)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--data',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--ablation-config',default=None,
                        help='Optional JSON path specifying ablation_id and model_flags')
    parser.add_argument('--spectral-mode',default=None,
                        choices=tuple(MODE_TO_VARIANT),
                        help=f'Spectral input mode (paper default: {DEFAULT_SPECTRAL})')
    parser.add_argument('--tune-only',action='store_true',help='Benchmark execution without starting experiment training')
    parser.add_argument('--loss-strategy',choices=[FIXED_LOSS_STRATEGY,HYBRID_GRADNORM_STRATEGY],
                        default=FIXED_LOSS_STRATEGY,
                        help='Proposal fixed objective by default; GradNorm requires explicit selection')
    parser.add_argument('--max-runtime-hours',type=float,default=None,
                        help='Gracefully save latest.pt and pause before Kaggle 12h limit (e.g. 11.2)')
    parser.add_argument('--resume-from',default=None,
                        help='Optional path to previous session folder or latest.pt (e.g. /kaggle/input/...)')
    parser.add_argument('--cache-source',default=None,
                        help='Optional path to pre-built decoded_tiles_v1 cache folder')
    parser.add_argument('--checkpoints-only',action='store_true',
                        help='Skip final test eval and keep only best.pt + last.pt in scenario seed folder')
    parser.add_argument('--evaluate-checkpoint', type=Path,
                        help='Evaluate a trusted best.pt from this runner’s completed checkpoint export')
    args=parser.parse_args()
    if args.evaluate_checkpoint is not None and (args.resume_from or args.tune_only or args.checkpoints_only):
        parser.error('--evaluate-checkpoint cannot be combined with a training mode')
    run = resolve_run(args.scenario, args.seed, args.spectral_mode,
                      args.ablation_config, args.loss_strategy)
    spectral_mode, ablation_id, ablation_flags = run.spectral_mode, run.variant, run.model_flags
    folder = run.folder(args.output)
    path = folder / 'identity.json'
    if path.is_file():
        run.validate(read_json(path), path)
    result_path = folder / 'result.json'
    if result_path.is_file() and not args.tune_only:
        completed = run.completed(result_path)
        if args.evaluate_checkpoint is not None:
            from run_identity import sha256_file
            if completed.get('checkpoint_sha256') != sha256_file(args.evaluate_checkpoint):
                raise ValueError('An existing result used a different checkpoint; use another output root')
        print(f'SKIP completed {run.variant}/{run.scenario} seed {run.seed}: {result_path}')
        return
    export_path = folder / 'checkpoint_export.json'
    if export_path.is_file() and not args.tune_only and args.evaluate_checkpoint is None:
        export = read_json(export_path)
        run.validate(export, export_path)
        if export.get('status') != 'completed_checkpoints_only' or export.get('training_completed') is not True:
            raise ValueError(f'Incomplete checkpoint export at {export_path}')
        for name in ('best.pt', 'last.pt'):
            if not (folder / name).is_file() or not (folder / (name + '.sha256')).is_file():
                raise FileNotFoundError(f'Missing checkpoint or digest for {folder / name}')
        print(f'SKIP completed checkpoint export: {export_path}')
        if not args.checkpoints_only:
            raise ValueError('Evaluate the saved best.pt separately; this run has already trained')
        return
    supplied_identity = None
    if args.evaluate_checkpoint is not None:
        checkpoint = args.evaluate_checkpoint.resolve()
        if checkpoint.name != "best.pt" or not checkpoint.is_file():
            raise ValueError("Supply the exported best.pt")
        source_identity_path = checkpoint.parent / "identity.json"
        supplied_identity = read_json(source_identity_path)
        run.validate(supplied_identity, source_identity_path)
        source_export_path = checkpoint.parent / "checkpoint_export.json"
        source_export = read_json(source_export_path)
        run.validate(source_export, source_export_path)
        if (source_export.get("status") != "completed_checkpoints_only"
                or source_export.get("training_completed") is not True
                or source_export.get("split_sha256") != supplied_identity.get("split_sha256")
                or source_export.get("config_sha256") != supplied_identity.get("config_sha256")):
            raise ValueError("Checkpoint export and split/config identity do not match")
        from run_identity import sha256_file
        if source_export.get("checkpoint_sha256") != sha256_file(checkpoint):
            raise ValueError("Selected checkpoint differs from the completed export")
        if path.is_file():
            local_identity = read_json(path)
            if any(local_identity.get(k) != supplied_identity.get(k)
                   for k in ("split_sha256", "config_sha256", "source")):
                raise ValueError("Evaluation target conflicts with existing run identity")
    model_kwargs = {
        'spectral_mode': spectral_mode,
        'use_spectral_branch': bool(ablation_flags['use_spectral_branch']),
        'use_c2_skip': bool(ablation_flags['use_c2_skip']),
        'use_c1_refine': bool(ablation_flags['use_c1_refine']),
        'use_mim': bool(ablation_flags['use_mim']),
    }
    from logging_config import load_logging_env,run_name
    load_logging_env(ROOT/'.env')
    import preflight
    preflight.check()
    folder.mkdir(parents=True,exist_ok=True)
    checkpoints=sorted(folder.glob('*/latest.pt'),key=lambda p:p.stat().st_mtime)
    if supplied_identity is not None:
        resume = None
    elif checkpoints:
        if not path.is_file():
            raise ValueError('Recovery checkpoint exists but identity.json is missing')
        resume=str(checkpoints[-1])
    elif args.resume_from:
        resume=_stage_external_resume(args.resume_from, folder, run)
    else:
        resume=None
    env=globals().copy()
    env.update(DATA_ROOT=args.data,OUTPUT_ROOT=str(folder),SEED=args.seed,PILOT_TASK=args.scenario,
        ABLATION_ID=ablation_id,ABLATION_FLAGS=ablation_flags,SPECTRAL_MODE=spectral_mode,MODEL_KWARGS=model_kwargs,
        LOSS_STRATEGY=args.loss_strategy,MAX_RUNTIME_HOURS=args.max_runtime_hours,CHECKPOINTS_ONLY=args.checkpoints_only,
        WANDB_PROJECT=os.environ.get('WANDB_PROJECT','treefinder-dino'),
        WANDB_ENTITY=os.environ.get('WANDB_ENTITY'),
        WANDB_RUN_NAME=run_name(args.scenario,args.seed,resume is not None,args.loss_strategy,variant=ablation_id),
        RUN_SANITY_CHECK=True,RUN_TINY_OVERFIT_TEST=True,RUN_FULL_TRAINING=True,
        MIN_RESUME_ITERATION=None,PILOT_STOP_AFTER_ITERATION=None,RESUME_CHECKPOINT=resume,
        ORIGINAL_RESUME_CHECKPOINT=Path(resume) if resume else None,CACHE_SOURCE_ROOT=args.cache_source,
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
    split_sha = hashlib.sha256(json.dumps(ids, sort_keys=True).encode('utf-8')).hexdigest()
    config_sha = hashlib.sha256((ROOT/'configs'/f'{configs[args.scenario]}.yaml').read_bytes()).hexdigest()
    if supplied_identity is not None and (supplied_identity.get('split_sha256') != split_sha
                                          or supplied_identity.get('config_sha256') != config_sha):
        raise ValueError("Evaluation split/config differs from original run")
    (folder/'split.json').write_text(json.dumps(ids), encoding='utf-8')
    env.update(BASE_DATASETS=datasets,TILE_IDS=ids,CFG=cfg,load_tile=load_tile,augment_tile=augment_tile,
               TREEFINDER_RELEASE_COMMIT='3191651e6d3dc11a69bfebf946be8f45ff28268f')
    # A crash before the first recovery checkpoint leaves identity.json behind.
    # Rebuild the run from iteration zero; the identity comparison below still
    # rejects changed data, source, objective, schedule, or execution.
    env['SHARED_WEIGHT_ROOT']=str((Path(args.output).parent/'_shared_weights') if args.checkpoints_only else (Path(args.output)/'weights'))
    for s,ds in datasets.items(): print(s,len(ds))
    env['verify_tiles'](datasets,load_tile,full_scan=False)
    stage('cache'); stage('data')
    if supplied_identity is not None:
        evaluate_best(checkpoint, supplied_identity, run, env, result_path)
        return
    stage('weights')
    if not ablation_flags['use_proto']:
        env['domain_info']['prototype_enabled'] = False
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
            trial_model=TreeFinderDGModel(env['converted_dino'],env['MODEL_CONFIG'],**model_kwargs).to(env['DEVICE'])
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
              'ablation_id':ablation_id,'ablation_flags':ablation_flags,'spectral_mode':spectral_mode,
              'config_sha256':config_sha,'split_sha256':split_sha,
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
        saved_id = json.loads(path.read_text())
        if args.resume_from:
            # Allow Kaggle mount-path differences across sessions if split/config/schedule match.
            saved_cmp = {k: v for k, v in saved_id.items() if k != 'data'}
            curr_cmp = {k: v for k, v in identity.items() if k != 'data'}
            if saved_cmp != curr_cmp:
                raise ValueError('Run identity differs from the existing checkpoint; use a fresh output root')
        elif saved_id != identity:
            raise ValueError('Run identity differs from the existing checkpoint; use a fresh output root')
    else:
        path.write_text(json.dumps(identity,indent=2))
    if args.loss_strategy==HYBRID_GRADNORM_STRATEGY:
        from gradnorm_training import install
        install(pilot_runtime,folder/'gradnorm.jsonl',env.get('RESUME_EXECUTION'),
                training_schedule=training_schedule,
                resume_schedule=env.get('RESUME_SCHEDULE'))
    stage('train')
    if result_path.is_file():
        run.completed(result_path)
    elif args.checkpoints_only and export_path.is_file():
        print('Exported clean checkpoints:', folder/'best.pt', 'and', folder/'last.pt', flush=True)
    elif (folder/'session_status.json').is_file():
        print('Paused cleanly before session time limit; see', folder/'session_status.json', flush=True)
    env.clear(); gc.collect(); torch.cuda.empty_cache()

if __name__=='__main__': main()
