"""Small explicit .env loader: no shell execution or secret output."""
import os
from datetime import datetime, timezone
ALLOWED={'WANDB_API_KEY','WANDB_ENTITY','WANDB_PROJECT','WANDB_RUN_PREFIX'}
def load_logging_env(path):
    if not path.is_file(): return
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        line=line.strip()
        if not line or line.startswith('#'): continue
        key,sep,value=line.partition('=')
        if not sep or key.strip() not in ALLOWED: raise ValueError('Unsupported .env entry; use only documented W&B keys')
        value=value.strip()
        if len(value)>=2 and value[0]==value[-1] and value[0] in ('"',"'"): value=value[1:-1]
        if value: os.environ[key.strip()]=value

def run_name(scenario,seed,resuming=False,strategy='proposal_fixed_v1'):
    labels={'random':'Random','e_to_w':'East-to-West','w_to_e':'West-to-East','colorado':'Colorado-to-Others',
            'climate':'Climate-Cfa-to-Others','climate_hard':'Climate-Hard-Dfa-to-Others',
            'forest':'Forest-Top5-to-Others','forest_hard':'Forest-Hard-Maple-to-Others'}
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    default_prefix = 'SNAG-Fixed' if strategy == 'proposal_fixed_v1' else 'SNAG-GradNorm'
    return f"{os.environ.get('WANDB_RUN_PREFIX',default_prefix)}__{labels[scenario]}__seed{seed}__{'resume' if resuming else 'start'}__{stamp}"
