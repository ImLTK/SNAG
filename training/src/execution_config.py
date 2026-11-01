"""Explicit contract between loader batches and physical execution chunks."""

EXECUTION_FIELDS = ('effective_batch', 'microbatch', 'checkpointing')
FIXED_EXECUTION_CONFIG = {
    'effective_batch': 8,
    'microbatch': 1,
    'checkpointing': True,
    'policy': 'EB8 startup placeholder; real RTX 4090 trial selects physical execution',
}


def validate_execution(config):
    if not isinstance(config, dict):
        raise ValueError('Execution config must contain effective_batch, microbatch and checkpointing')
    config = dict(config)
    for key in ('effective_batch', 'microbatch'):
        if type(config.get(key)) is not int or config[key] < 1:
            raise ValueError(f'Execution {key} must be a positive integer')
    if config['microbatch'] > config['effective_batch']:
        raise ValueError('Physical microbatch cannot exceed effective batch')
    if type(config.get('checkpointing')) is not bool:
        raise ValueError('Execution checkpointing must be a boolean')
    return config


def require_same_execution(recorded, selected):
    recorded, selected = validate_execution(recorded), validate_execution(selected)
    for key in EXECUTION_FIELDS:
        if recorded[key] != selected[key]:
            raise ValueError(f'Execution mismatch for {key}: recorded {recorded[key]}, selected {selected[key]}')


def require_effective_batch(batch, config):
    expected = config['effective_batch']
    for name, value in batch.items():
        if len(value) != expected:
            raise ValueError(f'Loader {name} batch {len(value)} differs from effective batch {expected}')
