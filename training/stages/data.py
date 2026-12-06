scan_cache_path = Path(OUTPUT_ROOT) / "source_scan.json"
if not scan_cache_path.is_file():
    previous_caches = []
    if RESUME_CHECKPOINT is not None:
        checkpoint_path = Path(RESUME_CHECKPOINT)
        previous_caches.extend([checkpoint_path.parent / scan_cache_path.name,
                                checkpoint_path.parent.parent / scan_cache_path.name])
        previous_caches.extend([ORIGINAL_RESUME_CHECKPOINT.parent / scan_cache_path.name,
                                ORIGINAL_RESUME_CHECKPOINT.parent.parent / scan_cache_path.name])
    if PREVIOUS_CACHE_ROOT is not None:
        previous_caches.append(PREVIOUS_CACHE_ROOT.parent / scan_cache_path.name)
    previous_scan_cache = next((p for p in previous_caches if p.is_file()), None)
    if previous_scan_cache is not None:
        import shutil
        scan_cache_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(previous_scan_cache, scan_cache_path)
        print("Copied East scan cache from the checkpoint output:", previous_scan_cache)
stats, source_positive = scan_east_training(
    BASE_DATASETS["train"], cached_load_tile, scan_cache_path, workers=24)
aux_path = Path(TREEFINDER_ROOT) / "tile_info224_v3_aux.csv"
aux_metadata = pd.read_csv(aux_path) if aux_path.is_file() else None
domain_info = choose_east_domain_key(BASE_DATASETS["train"], cached_load_tile,
                                     aux_metadata, positive_flags=source_positive,
                                     scenario=PILOT_TASK)
print("East spectral stats:", stats)
print("Source prototype domain:", {k: v for k, v in domain_info.items()
                                   if k not in ("ids", "positive")})
train_data = PilotDataset(BASE_DATASETS["train"], cached_load_tile, augment_tile,
                          stats, domain_info["ids"])
tiny_data = PilotDataset(BASE_DATASETS["train"], cached_load_tile, augment_tile,
                         stats, domain_info["ids"], train_override=False)
val_data = PilotDataset(BASE_DATASETS["val"], cached_load_tile, augment_tile, stats)
west_data = PilotDataset(BASE_DATASETS["test"], cached_load_tile, augment_tile, stats)
from execution_config import FIXED_EXECUTION_CONFIG
batch_sampler = EastDomainBatchSampler(
    domain_info, len(train_data),
    batch_size=FIXED_EXECUTION_CONFIG['effective_batch'], seed=SEED)
train_loader = DataLoader(train_data, batch_sampler=batch_sampler, num_workers=0,
                          pin_memory=True, generator=torch.Generator().manual_seed(SEED))
val_loader = DataLoader(val_data, batch_size=1, shuffle=False, num_workers=0,
                        pin_memory=True, generator=torch.Generator().manual_seed(SEED + 1))
west_loader = DataLoader(west_data, batch_size=1, shuffle=False, num_workers=0,
                         pin_memory=True, generator=torch.Generator().manual_seed(SEED + 2))
DEVICE = torch.device("cuda:0")
