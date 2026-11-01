CACHE_ROOT = Path(OUTPUT_ROOT) / "decoded_tiles_v1"
previous_cache_roots = []
if CACHE_SOURCE_ROOT is not None:
    previous_cache_roots.append(Path(CACHE_SOURCE_ROOT))
if RESUME_CHECKPOINT is not None:
    checkpoint_path = Path(RESUME_CHECKPOINT)
    previous_cache_roots.extend([checkpoint_path.parent / CACHE_ROOT.name,
                                 checkpoint_path.parent.parent / CACHE_ROOT.name])
    previous_cache_roots.extend([ORIGINAL_RESUME_CHECKPOINT.parent / CACHE_ROOT.name,
                                 ORIGINAL_RESUME_CHECKPOINT.parent.parent / CACHE_ROOT.name])
PREVIOUS_CACHE_ROOT = next((p for p in previous_cache_roots
                            if (p / "manifest.json").is_file()), None)
if CACHE_SOURCE_ROOT is not None and PREVIOUS_CACHE_ROOT is None:
    raise FileNotFoundError(f"Attached cache manifest not found: {CACHE_SOURCE_ROOT}")
cached_load_tile = prepare_tile_cache(BASE_DATASETS, CACHE_ROOT, load_tile,
                                      source_cache_root=PREVIOUS_CACHE_ROOT,
                                      workers=24)
