"""Kaggle two-GPU TreeFinder DINOv2 + Mask2Former benchmark runner."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from data import make_loaders, make_cache_loaders
from scenario_data import SCENARIOS, make_scenario_loaders
from loss import treefinder_loss
from metrics import Confusion
from model import TreeFinderDinoMask2Former, forward_model, raw_model


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def gpu_snapshot():
    """Best-effort instantaneous telemetry; never block or fail training."""
    try:
        sample = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used,power.draw',
             '--format=csv,noheader,nounits'], capture_output=True, text=True,
            timeout=3, check=False)
        if sample.returncode == 0:
            return [line.strip() for line in sample.stdout.splitlines() if line.strip()]
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str), encoding='utf-8')


def batch_to_device(batch, device):
    return tuple(batch[key].to(device, non_blocking=True)
                 for key in ('rgb', 'label', 'valid'))


def build_model(cfg, require_dual=True):
    if require_dual and torch.cuda.device_count() < 2:
        raise RuntimeError('Select Kaggle two-GPU accelerator; two CUDA GPUs are required')
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    dino_layers = tuple(cfg['model'].get('dino_layers', (8, 12, 16, 24)))
    model = TreeFinderDinoMask2Former(
        cfg['model']['dino_checkpoint'], cfg['model']['mask2former_checkpoint'],
        cfg['model']['dino_revision'], cfg['model']['mask2former_revision'],
        dino_layers=dino_layers).to(device)
    model = nn.DataParallel(model, device_ids=[0, 1], output_device=0) if require_dual else model
    base = raw_model(model)
    counts = {
        name: {'total': sum(p.numel() for p in module.parameters()),
               'trainable': sum(p.numel() for p in module.parameters() if p.requires_grad)}
        for name, module in {
            'dino': base.pyramid.dino,
            'pyramid_projections': base.pyramid.projections,
            'pixel_decoder': base.mask2former.model.pixel_level_module.decoder,
            'transformer_decoder': base.mask2former.model.transformer_module,
            'class_predictor': base.mask2former.class_predictor,
        }.items()
    }
    if counts['dino']['trainable'] != 0:
        raise AssertionError('DINOv2 is not frozen')
    return model, device, counts


def dataset_audit(tables, loaders, cfg, output_dir):
    names = {split: sorted(table.FileName.tolist()) for split, table in tables.items()}
    sizes = {split: len(values) for split, values in names.items()}
    result = {'scenario': cfg['scenario'], 'seed': cfg['seed'], 'sizes': sizes,
              'split_sha256': hashlib.sha256(json.dumps(names, sort_keys=True).encode()).hexdigest(),
              'metadata_sha256': sha256(cfg['metadata_path']),
              'first_names': {split: values[:3] for split, values in names.items()}}
    if cfg['scenario'] in ('climate', 'climate_hard', 'forest', 'forest_hard'):
        aux = Path(cfg['metadata_path']).with_name('tile_info224_v3_aux.csv')
        if not aux.is_file():
            aux = Path(__file__).resolve().parent / 'tile_info224_v3_aux.csv'
        result['aux_metadata_sha256'] = sha256(aux)
    for split, table in tables.items():
        if {'LabelSize', 'NoDataSize'}.issubset(table.columns):
            dead = int(table.LabelSize.sum())
            valid_count = len(table) * 224 * 224 - int(table.NoDataSize.sum())
            result[f'{split}_dead_fraction_valid_from_csv'] = dead / valid_count
    old = output_dir / 'split.json'
    if old.exists():
        prior = json.loads(old.read_text(encoding='utf-8'))
        if (prior['split_sha256'] != result['split_sha256'] or
                prior['metadata_sha256'] != result['metadata_sha256'] or
                prior.get('scenario', 'e_to_w') != result['scenario'] or
                prior.get('aux_metadata_sha256') != result.get('aux_metadata_sha256')):
            raise RuntimeError('Output directory belongs to a different TreeFinder split or dataset')
    save_json(output_dir / 'tile_ids.json', names)
    save_json(output_dir / 'split.json', result)
    for split in ('train', 'val', 'test'):
        sample = loaders[split].dataset[0]
        if sample['rgb'].shape != (3, 224, 224) or sample['label'].shape != (1, 224, 224):
            raise AssertionError(f'{split} tile shape mismatch')
        result[f'{split}_first_valid_fraction'] = float(sample['valid'].float().mean())
        result[f'{split}_first_dead_fraction'] = (
            float(sample['label'][sample['valid']].float().mean())
            if sample['valid'].any() else None)
    save_json(output_dir / 'dataset_audit.json', result)
    return result


def best_val_threshold(scores, labels):
    """Exact empirical dead-tree F1 maximization over valid source-val pixels."""
    order = np.argsort(scores)[::-1]
    ordered_scores = scores[order]
    positives = labels[order].astype(np.int64)
    tp = np.cumsum(positives)
    predicted = np.arange(1, len(scores) + 1)
    f1 = 2 * tp / np.maximum(predicted + int(positives.sum()), 1)
    boundaries = np.r_[np.flatnonzero(np.diff(ordered_scores)), len(scores) - 1]
    chosen = boundaries[np.argmax(f1[boundaries])]
    return float(ordered_scores[chosen])


def evaluation(model, loader, device, dice_weight=1.0, tuned_threshold=None,
               find_val_threshold=False):
    model.eval()
    stats, loss_sum, batches = Confusion(), 0.0, 0
    stats_tuned = Confusion() if tuned_threshold is not None else None
    val_scores, val_labels = ([], []) if find_val_threshold else (None, None)
    with torch.no_grad():
        for batch in loader:
            rgb, label, valid = batch_to_device(batch, device)
            logits = forward_model(model, rgb)
            loss, _ = treefinder_loss(logits, label, valid, dice_weight)
            probs = logits.sigmoid()
            truth = label > 0.5
            stats.add(probs > 0.5, truth, valid)
            if stats_tuned is not None:
                stats_tuned.add(probs >= tuned_threshold, truth, valid)
            if find_val_threshold:
                mask = valid.bool()
                if mask.any():
                    val_scores.append(probs[mask].float().cpu().numpy().astype(np.float32))
                    val_labels.append(truth[mask].cpu().numpy().astype(np.uint8))
            loss_sum += float(loss)
            batches += 1
    out = {'loss': loss_sum / batches, **stats.compute(), 'threshold': 0.5}
    if stats_tuned is not None:
        out['tuned'] = {**stats_tuned.compute(), 'threshold': float(tuned_threshold)}
    if find_val_threshold and val_scores:
        all_scores = np.concatenate(val_scores)
        all_labels = np.concatenate(val_labels)
        tau = best_val_threshold(all_scores, all_labels)
        pred_t = all_scores >= tau
        truth_t = all_labels.astype(bool)
        tp = int(np.sum(pred_t & truth_t))
        fp = int(np.sum(pred_t & ~truth_t))
        fn = int(np.sum(~pred_t & truth_t))
        tn = int(np.sum(~pred_t & ~truth_t))
        c_t = Confusion(tp=tp, fp=fp, fn=fn, tn=tn)
        out['tuned'] = {**c_t.compute(), 'threshold': tau}
    return out


def preflight(model, loaders, device, cfg, output_dir, counts):
    model.train()
    batch = next(iter(loaders['train']))
    rgb, label, valid = batch_to_device(batch, device)
    if rgb.shape[0] < 2:
        raise AssertionError('A dual-GPU preflight needs at least two samples')
    if not (rgb.min() >= 0 and rgb.max() <= 1):
        raise AssertionError('RGB scaling differs from the released TreeFinder loader')
    hooks, shapes = [], {}
    for name, module in [('pyramid', raw_model(model).pyramid),
                         ('decoder', raw_model(model).mask2former.model.pixel_level_module.decoder)]:
        def capture(_, __, output, name=name):
            if name == 'pyramid':
                shapes[name] = [list(x.shape) for x in output.feature_maps]
            else:
                shapes[name] = {'mask': list(output.mask_features.shape),
                                'multi': [list(x.shape) for x in output.multi_scale_features]}
        hooks.append(module.register_forward_hook(capture))
    try:
        # GPU 0's replica records shape. Both GPUs run the same module path.
        logits = forward_model(model, rgb)
    finally:
        for hook in hooks:
            hook.remove()
    if logits.shape != label.shape:
        raise AssertionError(f'Prediction/label shape mismatch: {logits.shape}/{label.shape}')
    expected_pyramid = [(96, 56, 56), (192, 28, 28),
                        (384, 14, 14), (768, 7, 7)]
    if 'pyramid' not in shapes or [tuple(s[1:]) for s in shapes['pyramid']] != expected_pyramid:
        raise AssertionError(f'Unexpected pyramid maps: {shapes.get("pyramid")}')
    loss, components = treefinder_loss(logits, label, valid, cfg['training']['dice_weight'])
    loss.backward()
    dino = raw_model(model).pyramid.dino
    if dino.config.patch_size != 16 or dino.config.hidden_size != 1024:
        raise AssertionError(
            f'Expected converted DINOv2-L/16 config, got patch={dino.config.patch_size}, '
            f'hidden={dino.config.hidden_size}'
        )
    if tuple(dino.embeddings.patch_embeddings.projection.weight.shape) != (1024, 3, 16, 16):
        raise AssertionError('Converted patch_embed weight shape mismatch')
    if tuple(dino.embeddings.position_embeddings.shape) != (1, 1025, 1024):
        raise AssertionError('Converted position_embeddings shape mismatch')
    if any(p.grad is not None for p in dino.parameters()):
        raise AssertionError('Frozen DINOv2 received gradients')
    projections = raw_model(model).pyramid.projections
    if not all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in projections.parameters()):
        raise AssertionError('Pyramid projections lack finite gradients')
    gradient_report = {}
    for name, module in {
        'pyramid_projections': projections,
        'pixel_decoder': raw_model(model).mask2former.model.pixel_level_module.decoder,
        'transformer_decoder': raw_model(model).mask2former.model.transformer_module,
    }.items():
        grads = [p.grad for p in module.parameters() if p.requires_grad and p.grad is not None]
        gradient_report[name] = {'grad_tensors': len(grads),
                                 'finite': all(bool(torch.isfinite(g).all()) for g in grads)}
        if not grads or not gradient_report[name]['finite']:
            raise AssertionError(f'{name} has missing or nonfinite gradients')
    if not torch.isfinite(loss):
        raise AssertionError('Nonfinite loss')
    model.eval()
    with torch.no_grad():
        one_tile = forward_model(model, rgb[:1])
    if one_tile.shape != (1, 1, 224, 224):
        raise AssertionError('Single-tile DataParallel evaluation fallback failed')
    if torch.cuda.device_count() >= 2 and torch.cuda.max_memory_allocated(1) == 0:
        raise AssertionError('GPU 1 was not used by DataParallel')
    report = {'dino_patch_size': int(dino.config.patch_size),
              'dino_hidden_size': int(dino.config.hidden_size),
              'dino_layers': list(raw_model(model).pyramid.layers),
              'loss': float(loss), 'bce': float(components['bce']),
              'dice': float(components['dice']), 'rgb': list(rgb.shape),
              'label': list(label.shape), 'prediction': list(logits.shape),
              'features': shapes, 'counts': counts, 'gradients': gradient_report,
              'single_tile_prediction': list(one_tile.shape),
              'gpu_memory_gib': [round(torch.cuda.max_memory_allocated(i) / 2**30, 3)
                                 for i in range(torch.cuda.device_count())]}
    model.zero_grad(set_to_none=True)
    save_json(output_dir / 'preflight.json', report)
    return report


def tiny_overfit(model, loader, device, cfg, output_dir, steps=60):
    dataset = loader.dataset
    if 'LabelSize' not in dataset.table:
        raise ValueError('TreeFinder metadata needs LabelSize for positive tiny-overfit tiles')
    positive = dataset.table[dataset.table.LabelSize > 0]
    if len(positive) < 2:
        raise ValueError('Need two positive eastern training tiles for tiny overfit')
    selected = positive.nlargest(2, 'LabelSize').index.tolist()
    fixed = [dataset[index] for index in selected]
    rgb, label, valid = (
        torch.stack([sample[key] for sample in fixed]).to(device)
        for key in ('rgb', 'label', 'valid')
    )

    def tiny_f1():
        model.eval()
        with torch.no_grad():
            logits = forward_model(model, rgb)
        stats = Confusion()
        stats.add(logits.sigmoid() > 0.5, label > 0.5, valid)
        return stats.compute()['f1']

    first_f1 = tiny_f1()
    model.train()
    # The temporary optimizer never writes to the full-training checkpoint.
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=float(cfg['training']['learning_rate']),
                                  weight_decay=float(cfg['training']['weight_decay']))
    losses = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = forward_model(model, rgb)
        loss, _ = treefinder_loss(logits, label, valid, cfg['training']['dice_weight'])
        if not torch.isfinite(loss):
            raise AssertionError(f'Nonfinite tiny-overfit loss at step {step}')
        loss.backward()
        optimizer.step()
        losses.append(float(loss))
    last_f1 = tiny_f1()
    result = {'first_loss': losses[0], 'last_loss': losses[-1], 'steps': steps,
              'first_f1': first_f1, 'last_f1': last_f1,
              'tiles': [sample['filename'] for sample in fixed],
              'passed': losses[-1] < 0.8 * losses[0] and last_f1 > max(0.05, first_f1 + 0.01),
              'losses': losses}
    save_json(output_dir / 'tiny_overfit.json', result)
    if not result['passed']:
        raise AssertionError('Tiny-overfit did not reduce loss by 20% and improve dead-tree F1')
    return result


def atomic_checkpoint(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    torch.save(state, temp)
    os.replace(temp, path)


def train(model, loaders, device, cfg, output_dir, resume=None,
          max_runtime_hours=None, min_epochs=0, skip_test=False):
    tr = cfg['training']
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=float(tr['learning_rate']),
                                  weight_decay=float(tr['weight_decay']))
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=float(tr['gamma']))
    start_epoch, best, patience = 1, float('inf'), 0
    best_epoch_num, best_threshold = None, 0.5
    if resume:
        state = torch.load(resume, map_location='cpu', weights_only=False)
        for key in ('scenario', 'seed', 'model', 'training'):
            if state['config'].get(key) != cfg[key]:
                raise RuntimeError(f'Resume configuration mismatch: {key}')
        raw_model(model).load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        start_epoch, best, patience = state['epoch'] + 1, state['best'], state['patience']
        best_epoch_num = state.get('best_epoch')
        best_threshold = float(state.get('best_threshold', 0.5))
        torch.set_rng_state(state['torch_rng'])
        torch.cuda.set_rng_state_all(state['cuda_rng'])
        np.random.set_state(state['numpy_rng'])
        random.setstate(state['python_rng'])
    elif ((output_dir / 'last.pt').exists() or
          (output_dir / 'latest.pt').exists() or
          (output_dir / 'best.pt').exists()):
        raise RuntimeError('Existing checkpoint found; pass --resume or choose a new output directory')
    use_wandb = bool(cfg.get('wandb', {}).get('enabled', False))
    wandb_run = None
    if use_wandb:
        import wandb
        wandb_config = {
            **cfg,
            'learning_rate': float(tr['learning_rate']),
            'architecture': 'frozen DINOv2-L/16 (converted from L/14) + TreeFinder Mask2Former',
            'dataset': 'TreeFinder ' + cfg['scenario'],
            'epochs': int(tr['epochs']),
            'max_runtime_hours': max_runtime_hours,
            'min_epochs': min_epochs,
        }
        wandb_run = wandb.init(entity=cfg['wandb']['entity'],
                               project=cfg['wandb']['project'],
                               config=wandb_config,
                               name=f"SNAG_DINO-Mask2Former_{cfg['scenario']}_{cfg['seed']}")
    history_path = output_dir / 'history.json'
    history = json.loads(history_path.read_text(encoding='utf-8')) if resume and history_path.exists() else []
    session_start = time.monotonic()
    max_session_seconds = float(max_runtime_hours) * 3600.0 if max_runtime_hours is not None else None
    paused_for_time_limit = False
    total_epochs = int(tr['epochs'])
    for epoch in range(start_epoch, total_epochs + 1):
        if patience >= int(tr['patience']):
            break
        # Recreating workers and reseeding their generator makes epoch-boundary
        # resume independent of how many earlier epochs ran in this process.
        loaders['train'].generator.manual_seed(cfg['seed'] + epoch)
        model.train()
        start = time.monotonic()
        total, batches = 0.0, 0
        previous_batch_end = start
        window_data_wait, window_step_time, window_batches = 0.0, 0.0, 0
        for batch in loaders['train']:
            data_wait = time.monotonic() - previous_batch_end
            step_start = time.monotonic()
            rgb, label, valid = batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = forward_model(model, rgb)
            loss, _ = treefinder_loss(logits, label, valid, tr['dice_weight'])
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite train loss at epoch {epoch}, batch {batches}')
            loss.backward()
            optimizer.step()
            loss_value = float(loss.detach())
            total += loss_value
            batches += 1
            step_time = time.monotonic() - step_start
            window_data_wait += data_wait
            window_step_time += step_time
            window_batches += 1
            if batches == 1 or batches % 25 == 0 or batches == len(loaders['train']):
                print(json.dumps({'stage': 'train_progress', 'scenario': cfg['scenario'],
                                  'seed': cfg['seed'], 'epoch': epoch, 'batch': batches,
                                  'batches_total': len(loaders['train']),
                                  'loss': round(loss_value, 5),
                                  'data_wait_s_per_batch': round(window_data_wait / window_batches, 3),
                                  'step_s_per_batch': round(window_step_time / window_batches, 3),
                                  'elapsed_s': round(time.monotonic() - start, 1),
                                  'gpu_allocated_gib': [round(torch.cuda.memory_allocated(i) / 2**30, 2)
                                                        for i in range(torch.cuda.device_count())],
                                  'gpu_snapshot_index_util_pct_mem_mib_power_w': gpu_snapshot()}),
                      flush=True)
                window_data_wait, window_step_time, window_batches = 0.0, 0.0, 0
            previous_batch_end = time.monotonic()
        val = evaluation(model, loaders['val'], device, tr['dice_weight'],
                         find_val_threshold=True)
        epoch_seconds = time.monotonic() - start
        record = {'epoch': epoch, 'train_loss': total / batches,
                  'val': val, 'seconds': epoch_seconds,
                  'lr': optimizer.param_groups[0]['lr']}
        history.append(record)
        save_json(history_path, history)
        print(json.dumps(record), flush=True)
        if use_wandb:
            log_payload = {'epoch': epoch, 'train_loss': record['train_loss'],
                           **{f'val_{key}': val[key] for key in ('loss', 'f1', 'iou', 'precision', 'recall')},
                           'lr': record['lr']}
            if 'tuned' in val:
                log_payload['val_f1_tuned'] = val['tuned']['f1']
                log_payload['val_threshold'] = val['tuned']['threshold']
            wandb_run.log(log_payload)
        if val['loss'] < best:
            best, patience = val['loss'], 0
            best_epoch_num = epoch
            best_threshold = float(val.get('tuned', {}).get('threshold', 0.5))
            atomic_checkpoint(output_dir / 'best.pt',
                              {'model': raw_model(model).state_dict(),
                               'epoch': epoch, 'val_loss': best,
                               'best_threshold': best_threshold,
                               'config': cfg})
        elif epoch >= int(min_epochs):
            patience += 1
        else:
            patience = 0
        scheduler.step()
        atomic_checkpoint(output_dir / 'last.pt', {
            'model': raw_model(model).state_dict(), 'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(), 'epoch': epoch, 'best': best,
            'best_epoch': best_epoch_num, 'best_threshold': best_threshold,
            'patience': patience, 'torch_rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state_all(), 'numpy_rng': np.random.get_state(),
            'python_rng': random.getstate(), 'config': cfg,
        })
        if patience >= int(tr['patience']):
            break
        if (max_session_seconds is not None and epoch < total_epochs and
                (time.monotonic() - session_start) + max(epoch_seconds * 1.25, 120.0) >= max_session_seconds):
            paused_for_time_limit = True
            status_payload = {
                'status': 'paused_for_time_limit',
                'training_completed': False,
                'scenario': cfg['scenario'],
                'seed': cfg['seed'],
                'epoch': epoch,
                'total_epochs': total_epochs,
                'best_epoch': best_epoch_num,
                'best_val_loss': best,
                'best_threshold': best_threshold,
                'session_elapsed_seconds': time.monotonic() - session_start,
                'last_checkpoint': str(output_dir / 'last.pt'),
                'best_checkpoint': str(output_dir / 'best.pt'),
            }
            save_json(output_dir / 'session_status.json', status_payload)
            print(f"[TIME LIMIT] Paused cleanly at epoch {epoch}/{total_epochs} "
                  f"after {(time.monotonic() - session_start)/3600:.2f}h. "
                  f"Attach this output folder in the next Kaggle session to resume.",
                  flush=True)
            if use_wandb:
                wandb_run.summary.update(status_payload)
                wandb_run.finish()
            return status_payload
    if skip_test:
        best_path = output_dir / 'best.pt'
        last_path = output_dir / 'last.pt'
        if not best_path.is_file():
            raise FileNotFoundError(f'Missing best.pt after training: {best_path}')
        if not last_path.is_file():
            raise FileNotFoundError(f'Missing last.pt after training: {last_path}')
        state = torch.load(best_path, map_location='cpu', weights_only=False)
        summary = {
            'status': 'trained_awaiting_test',
            'training_completed': True,
            'scenario': cfg['scenario'],
            'seed': cfg['seed'],
            'best_epoch': state['epoch'],
            'best_val_loss': state['val_loss'],
            'best_threshold': float(state.get('best_threshold', best_threshold)),
            'best_checkpoint': str(best_path),
            'last_checkpoint': str(last_path),
            'note': 'Test-set evaluation skipped during training; evaluate best.pt separately after uploading checkpoints to Hugging Face.',
        }
        save_json(output_dir / 'train_summary.json', summary)
        print('TRAIN_SUMMARY', json.dumps(summary), flush=True)
        if use_wandb:
            wandb_run.summary.update(summary)
            wandb_run.finish()
        return summary
    state = torch.load(output_dir / 'best.pt', map_location='cpu', weights_only=False)
    raw_model(model).load_state_dict(state['model'], strict=True)
    tau = state.get('best_threshold')
    if tau is None:
        val_check = evaluation(model, loaders['val'], device, tr['dice_weight'],
                               find_val_threshold=True)
        tau = float(val_check.get('tuned', {}).get('threshold', 0.5))
    test = evaluation(model, loaders['test'], device, tr['dice_weight'],
                      tuned_threshold=float(tau))
    test_tuned = test.pop('tuned')
    result = {'status': 'completed',
              'training_completed': True,
              'scenario': cfg['scenario'], 'seed': cfg['seed'],
              'best_epoch': state['epoch'], 'best_val_loss': state['val_loss'],
              'best_threshold': float(tau),
              'test': test,
              'test_tuned': test_tuned,
              'threshold_provenance': 'dual evaluation: fixed > 0.5 (TreeFinder) and source-val tuned >= tau*'}
    if cfg['scenario'] == 'e_to_w':
        result['published_mask2former_ew_f1'] = 0.216
    save_json(output_dir / 'result.json', result)
    if use_wandb:
        wandb_run.log({'test_f1': test['f1'], 'test_iou': test['iou'],
                       'test_precision': test['precision'], 'test_recall': test['recall'],
                       'test_f1_tuned': test_tuned['f1'], 'test_iou_tuned': test_tuned['iou'],
                       'test_precision_tuned': test_tuned['precision'],
                       'test_recall_tuned': test_tuned['recall'],
                       'best_threshold': float(tau),
                       'best_epoch': state['epoch']})
        wandb_run.finish()
    return result


def check_checkpoint_identity(state, scenario, seed, split_sha256):
    """Return whether all three identifiers are recorded; reject conflicts."""
    config = state.get('config') or {}
    expected = {'scenario': scenario, 'seed': seed, 'split_sha256': split_sha256}
    for key, value in expected.items():
        if key in config and config[key] != value:
            raise ValueError(f'Checkpoint {key} mismatch: {config[key]!r} != {value!r}')
    return all(key in config for key in expected)


def evaluation_record(test, scenario, seed, checkpoint_sha256, split_sha256, models):
    tau = float(test['tuned']['threshold'])
    if not math.isfinite(tau) or not 0 <= tau <= 1:
        raise ValueError('Invalid source-validation threshold')
    keys = ('f1', 'precision', 'recall', 'iou')

    def metrics(result):
        values = {k: float(result[k]) for k in keys}
        if any(not math.isfinite(x) or not 0 <= x <= 1 for x in values.values()):
            raise ValueError('Invalid metric in baseline evaluation')
        return values

    return {
        'status': 'completed', 'variant': 'dinov2_l',
        'scenario': scenario, 'seed': seed,
        'checkpoint_sha256': checkpoint_sha256, 'split_sha256': split_sha256,
        'threshold_fixed': 0.5, 'threshold_tuned': tau,
        'metrics_fixed_0p5': metrics(test), 'metrics_tuned': metrics(test['tuned']),
        'counts_fixed_0p5': test['counts'], 'counts_tuned': test['tuned']['counts'],
        'environment': models,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(Path(__file__).with_name('config_scenarios.yaml')))
    parser.add_argument('--scenario', choices=SCENARIOS, default='e_to_w')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--data-root')
    parser.add_argument('--cache-root')
    parser.add_argument('--output-dir', default='/kaggle/working/treefinder_dinol16_ew_seed42')
    parser.add_argument('--stage', choices=['data', 'preflight', 'tiny', 'train', 'evaluate'], required=True)
    parser.add_argument('--resume')
    parser.add_argument('--allow-full-training', action='store_true')
    parser.add_argument('--max-runtime-hours', type=float, default=None,
                        help='Gracefully save last.pt and pause before Kaggle 12h timeout (e.g. 11.2)')
    parser.add_argument('--min-epochs', type=int, default=0,
                        help='Minimum epochs before early stopping patience increments')
    parser.add_argument('--skip-test', action='store_true',
                        help='Stop after saving best.pt and last.pt; run test evaluation separately later')
    parser.add_argument('--checkpoint', default=None,
                        help='Explicit checkpoint path for --stage evaluate (defaults to output_dir/best.pt)')
    parser.add_argument('--eval-output', type=Path,
                        help='Write a table-ready JSON for an identity-verified best checkpoint')
    args = parser.parse_args()
    if args.eval_output is not None and args.stage != 'evaluate':
        parser.error('--eval-output requires --stage evaluate')
    if bool(args.data_root) == bool(args.cache_root):
        parser.error('Pass exactly one of --data-root or --cache-root')
    cfg = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    if args.seed is not None:
        cfg['seed'] = args.seed
    cfg['scenario'] = args.scenario
    if args.scenario == 'random' and cfg['seed'] not in (42, 2025, 2026):
        parser.error('Random task uses seeds 42, 2025 and 2026')
    if args.scenario != 'random' and cfg['seed'] != 42:
        parser.error('Domain scenarios use seed 42')
    if args.data_root:
        cfg['data_root'] = str(Path(args.data_root).resolve())
        cfg['metadata_path'] = str(Path(args.data_root).resolve() / 'tile_info224_v3.csv')
    else:
        cfg['cache_root'] = str(Path(args.cache_root).resolve())
        cfg['metadata_path'] = str(Path(__file__).resolve().parent / 'tile_info224_v3.csv')
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_all(cfg['seed'])
    if args.scenario == 'e_to_w':
        # Preserve the released E→W seed-42 cache order and data path used by
        # the already-running baseline notebook.
        if args.data_root:
            tables, loaders = make_loaders(args.data_root, cfg['seed'],
                                           cfg['training']['batch_size'], cfg['num_workers'])
        else:
            tables, loaders, _ = make_cache_loaders(args.cache_root, cfg['seed'],
                                                    cfg['training']['batch_size'], cfg['num_workers'])
    else:
        tables, loaders, _ = make_scenario_loaders(args.data_root, args.cache_root,
                                                  args.scenario, cfg['seed'],
                                                  cfg['training']['batch_size'], cfg['num_workers'])
    audit = dataset_audit(tables, loaders, cfg, output_dir)
    print('DATASET', json.dumps(audit), flush=True)
    if args.stage == 'data':
        return
    cfg['split_sha256'] = audit['split_sha256']
    state = ckpt_path = None
    if args.stage == 'evaluate':
        ckpt_path = Path(args.checkpoint) if args.checkpoint else (output_dir / 'best.pt')
        if args.eval_output is not None and args.eval_output.resolve() in {
            ckpt_path.resolve(), *((output_dir / name).resolve() for name in (
                'tile_ids.json', 'split.json', 'dataset_audit.json', 'environment.json',
                'train_summary.json', 'session_status.json', 'result.json', 'last.pt', 'best.pt'))
        }:
            parser.error('--eval-output must be a separate JSON file')
        # best.pt contains tensors and plain configuration. Do not unpickle arbitrary code.
        state = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        verified = check_checkpoint_identity(state, cfg['scenario'], cfg['seed'], audit['split_sha256'])
        if not verified:
            warning = 'Legacy checkpoint lacks scenario/seed/split identity; historical scores are not verified.'
            if args.eval_output is not None:
                parser.error(warning + ' Use the archived evaluation and original split manifest for paper tables.')
            print('WARNING:', warning, file=sys.stderr, flush=True)
    model, device, counts = build_model(cfg, require_dual=(args.stage != 'evaluate'))
    base = raw_model(model)
    environment = {
        'torch': torch.__version__, 'cuda': torch.version.cuda,
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'gpus': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        'parameter_counts': counts, 'config': cfg,
        'dino_commit': getattr(base.pyramid.dino.config, '_commit_hash', None),
        'mask2former_commit': getattr(base.mask2former.config, '_commit_hash', None),
        'source_sha256': {name: sha256(Path(__file__).parent / name)
                          for name in ('run.py', 'model.py', 'data.py', 'scenario_data.py',
                                       'loss.py', 'metrics.py')},
    }
    save_json(output_dir / 'environment.json', environment)
    if args.stage == 'train':
        cfg['model_provenance'] = {key: environment[key] for key in
                                   ('dino_commit', 'mask2former_commit')}
    if args.stage == 'preflight':
        print('PREFLIGHT', json.dumps(preflight(model, loaders, device, cfg, output_dir, counts)), flush=True)
    elif args.stage == 'tiny':
        preflight(model, loaders, device, cfg, output_dir, counts)
        print('TINY', json.dumps(tiny_overfit(model, loaders['train'], device, cfg, output_dir)), flush=True)
    elif args.stage == 'train':
        if not args.allow_full_training:
            raise RuntimeError('Full training requires --allow-full-training')
        tiny_path = output_dir / 'tiny_overfit.json'
        if not args.resume and (not tiny_path.exists() or not json.loads(tiny_path.read_text(encoding='utf-8')).get('passed')):
            raise RuntimeError('Run --stage tiny successfully before full training')
        train(model, loaders, device, cfg, output_dir, args.resume,
              max_runtime_hours=args.max_runtime_hours,
              min_epochs=args.min_epochs,
              skip_test=args.skip_test)
    elif args.stage == 'evaluate':
        raw_model(model).load_state_dict(state['model'], strict=True)
        tau = state.get('best_threshold')
        if tau is None:
            val_res = evaluation(model, loaders['val'], device,
                                 cfg['training']['dice_weight'],
                                 find_val_threshold=True)
            if args.eval_output is not None and 'tuned' not in val_res:
                raise ValueError('Source validation returned no valid pixels for threshold selection')
            tau = float(val_res.get('tuned', {}).get('threshold', 0.5))
        test_res = evaluation(model, loaders['test'], device,
                              cfg['training']['dice_weight'],
                              tuned_threshold=float(tau))
        print('TEST', json.dumps(test_res), flush=True)
        if args.eval_output is not None:
            models = {'evaluation': {key: environment[key] for key in
                                     ('dino_commit', 'mask2former_commit')},
                      'checkpoint_training': state['config'].get('model_provenance')}
            save_json(args.eval_output, evaluation_record(
                test_res, cfg['scenario'], cfg['seed'], sha256(ckpt_path), audit['split_sha256'], models))


if __name__ == '__main__':
    main()
