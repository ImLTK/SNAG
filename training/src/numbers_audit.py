"""Resolved numerical evidence, measured before the expensive training loop."""
import hashlib, importlib.metadata, json, platform
import torch
def write_runtime_audit(path,model,run_config,split_config,model_config,datasets,ids):
    from pilot_runtime import build_optimizer
    from pilot_loss import (FIXED_LOSS_STRATEGY, M2F_FIXED_COEFFICIENT,
                            M2F_COMPONENT_COEFFICIENTS,
                            FIXED_AUXILIARY_COEFFICIENTS)
    counts={}
    for name,component in model.named_children():
        total=sum(p.numel() for p in component.parameters())
        trainable=sum(p.numel() for p in component.parameters() if p.requires_grad)
        counts[name]={'total':total,'trainable':trainable,'frozen':total-trainable}
    optimizer=build_optimizer(model)
    trainable_ids={id(p) for p in model.parameters() if p.requires_grad}
    optimizer_ids=[id(p) for group in optimizer.param_groups for p in group['params']]
    if len(optimizer_ids) != len(set(optimizer_ids)) or set(optimizer_ids) != trainable_ids:
        raise ValueError('Optimizer does not contain every trainable parameter exactly once')
    groups=[{'parameter_elements':sum(p.numel() for p in g['params']),
             **{k:v for k,v in g.items() if k!='params'}} for g in optimizer.param_groups]
    names=['torch','torchvision','mmcv','mmengine','mmdet','mmsegmentation','numpy','rasterio']
    schedule=run_config['training_schedule']
    report={'measured':True,'total_parameters':sum(p.numel() for p in model.parameters()),
      'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
      'frozen_parameters':sum(p.numel() for p in model.parameters() if not p.requires_grad),
      'components':counts,'optimizer_covers_all_trainable':True,
      'dino_checkpoint_sha256':run_config.get('dino_checkpoint_sha256'),
      'loss_strategy':run_config['loss_strategy'],
      'fixed_loss':{'m2f_outer':M2F_FIXED_COEFFICIENT,
                    'm2f_components':dict(M2F_COMPONENT_COEFFICIENTS),
                    'auxiliaries':dict(FIXED_AUXILIARY_COEFFICIENTS),
                    'prototype_start_update':schedule['prototype_start_update']},
      'optimizer_groups':groups,'run_config':run_config,'released_split_config':split_config,
      'decoder_config':dict(model_config),'split_counts':{s:len(d) for s,d in datasets.items()},
      'split_id_sha256':{s:hashlib.sha256('\n'.join(v).encode()).hexdigest() for s,v in ids.items()},
      'budget':{**schedule,
         'execution_policy':run_config['execution_policy'],
         'precision':'FP16 autocast / GradScaler','initial_amp_scale':256},
      'environment':{'python':platform.python_version(),'gpu':torch.cuda.get_device_name(),
         'vram_bytes':torch.cuda.get_device_properties(0).total_memory,'cuda':torch.version.cuda,
         'cudnn':torch.backends.cudnn.version(),'packages':{n:importlib.metadata.version(n) for n in names}}}
    if run_config['loss_strategy'] != FIXED_LOSS_STRATEGY:
        report['gradnorm']={'mode':'explicit_ablation',
                            'selected_parameters':'Reins probe; see GradNorm run telemetry'}
    path.write_text(json.dumps(report,indent=2,default=str),encoding='utf-8')
    del optimizer
    return report
