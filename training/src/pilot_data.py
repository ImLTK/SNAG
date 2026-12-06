"""TreeFinder input adaptation for the proposed E→W architecture.

The notebook supplies the unchanged pinned StateSplitDataset split constructor,
load_tile and augment_tile from its embedded TreeFinder source.
"""

from __future__ import annotations

import math
import random
import hashlib
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

IMNET_MEAN = torch.tensor([123.675, 116.28, 103.53]).view(3, 1, 1)
IMNET_STD = torch.tensor([58.395, 57.12, 57.375]).view(3, 1, 1)


def decode_cached_raw(raw, no_data_value=255, normalize=True):
    """Match the pinned TreeFinder load_tile transform after rasterio.read()."""
    if raw.shape != (5, 224, 224):
        raise ValueError(f"Unexpected TreeFinder tile shape: {raw.shape}")
    img = raw[:4].astype(np.float32)
    raw_label = raw[4].astype(np.uint8)
    no_data = raw_label == no_data_value
    label = raw_label.copy()
    label[no_data] = 0
    nir, red = img[3], img[0]
    ndvi = np.clip((nir - red) / (nir + red + 1e-10), -1, 1)
    if normalize:
        img = img / 255.0
        ndvi = (ndvi + 1) / 2.0
    return np.concatenate((img, ndvi[np.newaxis]), axis=0), label, no_data


class CachedTileLoader:
    """Read decoded raw bands from three compact, memory-mapped split arrays."""

    def __init__(self, cache_root, split_paths):
        self.arrays = {}
        self.lookup = {}
        for split, paths in split_paths.items():
            self.arrays[split] = np.load(cache_root / f"{split}.npy", mmap_mode="r")
            for index, path in enumerate(paths):
                key = str(path)
                if key in self.lookup:
                    raise ValueError(f"Duplicate TreeFinder path across splits: {key}")
                self.lookup[key] = (split, index)

    def __call__(self, path, no_data_value=255, normalize=True):
        split, index = self.lookup[str(path)]
        return decode_cached_raw(self.arrays[split][index], no_data_value,
                                 normalize)


def prepare_tile_cache(datasets, cache_root, original_loader,
                       source_cache_root=None, workers=24, progress_interval=100):
    """Build/reuse exact raw-band cache; every TIFF is read once per cache build.

    Progress is committed after each block so an interrupted local Kaggle
    session can resume. A completed attached output cache is copied into
    /kaggle/working once, avoiding repeated random reads from the input mount.
    """
    import rasterio

    cache_root = Path(cache_root)
    split_paths = {split: list(map(str, datasets[split].paths))
                   for split in ("train", "val", "test")}
    digests = {split: hashlib.sha256("\n".join(paths).encode("utf-8")).hexdigest()
               for split, paths in split_paths.items()}
    counts = {split: len(paths) for split, paths in split_paths.items()}
    manifest_path = cache_root / "manifest.json"

    def matches(root, require_complete=False):
        path = root / "manifest.json"
        if not path.is_file():
            return None
        state = json.loads(path.read_text(encoding="utf-8"))
        if (state.get("version") != 1 or state.get("digests") != digests or
                state.get("counts") != counts or
                state.get("shape") != [5, 224, 224]):
            raise ValueError(f"TreeFinder cache does not match this split: {root}")
        dtype = np.dtype(state["dtype"])
        for split, count in counts.items():
            done = state["done"][split]
            if not 0 <= done <= count or (require_complete and done != count):
                return None
            array = np.load(root / f"{split}.npy", mmap_mode="r")
            if array.shape != (count, 5, 224, 224) or array.dtype != dtype:
                raise ValueError(f"TreeFinder cache array mismatch: {split}")
        return state

    if not manifest_path.is_file() and source_cache_root is not None:
        source_cache_root = Path(source_cache_root)
        source_state = matches(source_cache_root) if source_cache_root.is_dir() else None
        if source_state is not None and sum(source_state["done"].values()) > 0:
            source_bytes = sum((source_cache_root / f"{split}.npy").stat().st_size
                               for split in counts)
            if shutil.disk_usage(cache_root.parent).free < source_bytes:
                raise RuntimeError("Insufficient Kaggle working storage for decoded tile cache")
            cache_root.mkdir(parents=True, exist_ok=True)
            print(f"Copying {source_bytes / 1e9:.2f} GB decoded tile cache "
                  "from attached output to Kaggle working storage; "
                  f"saved tiles {sum(source_state['done'].values())}/{sum(counts.values())}",
                  flush=True)
            for split in counts:
                shutil.copyfile(source_cache_root / f"{split}.npy",
                                cache_root / f"{split}.npy")
            shutil.copyfile(source_cache_root / "manifest.json", manifest_path)

    if manifest_path.is_file():
        state = matches(cache_root)
        if state is None:
            raise ValueError("Invalid partial TreeFinder tile cache")
    else:
        with rasterio.open(split_paths["train"][0]) as source:
            first_raw = source.read()
        if first_raw.shape != (5, 224, 224):
            raise ValueError(f"Unexpected TreeFinder tile shape: {first_raw.shape}")
        expected_bytes = sum(counts.values()) * first_raw.nbytes
        if shutil.disk_usage(cache_root.parent).free < expected_bytes:
            raise RuntimeError(f"Decoded tile cache needs {expected_bytes / 1e9:.2f} GB "
                               "of free Kaggle working storage")
        cache_root.mkdir(parents=True, exist_ok=True)
        state = {"version": 1, "digests": digests, "counts": counts,
                 "shape": [5, 224, 224], "dtype": first_raw.dtype.str,
                 "done": {split: 0 for split in counts}}
        for split, count in counts.items():
            array = np.lib.format.open_memmap(
                cache_root / f"{split}.npy", mode="w+", dtype=first_raw.dtype,
                shape=(count, 5, 224, 224))
            del array
        manifest_path.write_text(json.dumps(state), encoding="utf-8")

    def raw_tile(path):
        with rasterio.open(path) as source:
            raw = source.read()
        if raw.shape != (5, 224, 224) or raw.dtype != np.dtype(state["dtype"]):
            raise ValueError(f"TreeFinder tile shape/dtype differs from cache: {path}")
        if not set(np.unique(raw[4])).issubset({0, 1, 255}):
            raise ValueError(f"Unexpected TreeFinder label values: {path}")
        return raw

    for split, paths in split_paths.items():
        start = state["done"][split]
        if start == len(paths):
            print(f"Decoded cache ready: {split} {start}/{len(paths)} tiles", flush=True)
            continue
        array = np.load(cache_root / f"{split}.npy", mmap_mode="r+")
        print(f"Building decoded {split} cache: {start}/{len(paths)} tiles; "
              f"trying {workers}, {2 * workers}, {3 * workers} TIFF readers",
              flush=True)
        began = time.monotonic()
        trial_workers = list(dict.fromkeys(min(workers * factor, progress_interval)
                                           for factor in (1, 2, 3)))
        rates = {}
        for block_start in range(start, len(paths), progress_interval):
            block_end = min(block_start + progress_interval, len(paths))
            active_workers = (trial_workers.pop(0) if trial_workers else
                              max(rates, key=rates.get))
            active_workers = min(active_workers, block_end - block_start)
            block_started = time.monotonic()
            with ThreadPoolExecutor(max_workers=active_workers) as pool:
                for offset, raw in enumerate(pool.map(raw_tile,
                                                      paths[block_start:block_end])):
                    array[block_start + offset] = raw
            array.flush()
            state["done"][split] = block_end
            temporary = manifest_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(state), encoding="utf-8")
            temporary.replace(manifest_path)
            block_rate = (block_end - block_start) / max(
                time.monotonic() - block_started, 1e-9)
            if block_end - block_start == progress_interval:
                rates[active_workers] = block_rate
            rate = (block_end - start) / max(time.monotonic() - began, 1e-9)
            eta_rate = max(rates.values()) if not trial_workers and rates else block_rate
            print(f"Decoded {split} cache: {block_end}/{len(paths)} tiles; "
                  f"{active_workers} readers, {block_rate:.1f} tiles/s this block "
                  f"({rate:.1f} overall); about "
                  f"{(len(paths) - block_end) / max(eta_rate, 1e-9) / 60:.0f} min remaining",
                  flush=True)
        del array

    cached_loader = CachedTileLoader(cache_root, split_paths)
    for split, paths in split_paths.items():
        for index in dict.fromkeys((0, len(paths) - 1)):
            expected = original_loader(paths[index], 255, True)
            actual = cached_loader(paths[index], 255, True)
            if not all(np.array_equal(a, b) for a, b in zip(expected, actual)):
                raise ValueError(f"Cached tile differs from pinned TIFF loader: {paths[index]}")
    print("Decoded tile cache matches the pinned loader on six split endpoints", flush=True)
    return cached_loader


def source_spectral_stats(dataset, load_tile):
    """Compute RGBNIR statistics on valid pixels of East *training* tiles only."""
    total = np.zeros(4, dtype=np.float64)
    square = np.zeros(4, dtype=np.float64)
    count = 0
    for path in dataset.paths:
        image, _, no_data = load_tile(path, 255, True)
        valid = ~no_data
        rgbnir = image[:4, valid].astype(np.float64)
        total += rgbnir.sum(axis=1)
        square += np.square(rgbnir).sum(axis=1)
        count += int(valid.sum())
    if count == 0:
        raise ValueError("No valid East training pixels for spectral statistics")
    mean = total / count
    std = np.sqrt(np.maximum(square / count - mean ** 2, 0))
    if (std <= 0).any():
        raise ValueError(f"Zero source spectral standard deviation: {std}")
    return {"mean": mean.tolist(), "std": std.tolist(), "valid_pixels": count}


def scan_east_training(dataset, load_tile, cache_path, workers=24,
                       progress_interval=100):
    """One ordered East-only pass for exact spectral moments and positive flags.

    Checkpointing the partial scan lets a restarted kernel continue without
    reading completed TIFFs again. The digest binds the cache to the ordered
    source paths and therefore to the released split and pilot seed.
    """
    paths = list(map(str, dataset.paths))
    digest = hashlib.sha256("\n".join(paths).encode("utf-8")).hexdigest()
    cache_path = Path(cache_path)
    state = {"version": 1, "source_path_digest": digest,
             "source_count": len(paths), "next_index": 0,
             "total": [0.] * 4, "square": [0.] * 4,
             "valid_pixels": 0, "positive": []}
    if cache_path.is_file():
        saved = json.loads(cache_path.read_text(encoding="utf-8"))
        if (saved.get("version") == 1 and
                saved.get("source_path_digest") == digest and
                saved.get("source_count") == len(paths) and
                len(saved.get("positive", [])) == saved.get("next_index") and
                0 <= saved.get("next_index", -1) <= len(paths)):
            state = saved
            print(f"Resuming East source scan: {state['next_index']}/{len(paths)} tiles",
                  flush=True)

    total = np.asarray(state["total"], dtype=np.float64)
    square = np.asarray(state["square"], dtype=np.float64)
    count = int(state["valid_pixels"])
    positive = list(state["positive"])

    def tile_summary(path):
        image, label, no_data = load_tile(path, 255, True)
        valid = ~no_data
        pixels = image[:4, valid].astype(np.float64)
        return (pixels.sum(axis=1), np.square(pixels).sum(axis=1),
                int(valid.sum()), bool(np.any((label == 1) & valid)))

    def save(next_index):
        state.update(next_index=next_index, total=total.tolist(),
                     square=square.tolist(), valid_pixels=count,
                     positive=positive)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache_path.with_suffix(cache_path.suffix + ".tmp")
        temporary.write_text(json.dumps(state), encoding="utf-8")
        temporary.replace(cache_path)

    start = state["next_index"]
    if start < len(paths):
        print(f"Scanning East source TIFFs: {start}/{len(paths)} complete; "
              f"trying up to {min(3 * workers, progress_interval)} concurrent readers",
              flush=True)
        began = time.monotonic()
        trial_workers = list(dict.fromkeys(min(workers * factor, progress_interval)
                                           for factor in (1, 2, 3)))
        rates = {}
        done = start
        while done < len(paths):
            next_index = min(done + progress_interval, len(paths))
            count_this_block = next_index - done
            active_workers = (trial_workers.pop(0) if trial_workers else
                              max(rates, key=rates.get))
            active_workers = min(active_workers, count_this_block)
            block_started = time.monotonic()
            with ThreadPoolExecutor(max_workers=active_workers) as pool:
                for tile_total, tile_square, tile_count, is_positive in pool.map(
                        tile_summary, paths[done:next_index]):
                    total += tile_total
                    square += tile_square
                    count += tile_count
                    positive.append(is_positive)
            block_seconds = max(time.monotonic() - block_started, 1e-9)
            block_rate = count_this_block / block_seconds
            if count_this_block == progress_interval:
                rates[active_workers] = block_rate
            done = next_index
            save(done)
            elapsed = max(time.monotonic() - began, 1e-9)
            overall_rate = (done - start) / elapsed
            eta_rate = max(rates.values()) if not trial_workers and rates else block_rate
            eta = (len(paths) - done) / eta_rate
            print(f"East source scan: {done}/{len(paths)} tiles; "
                  f"{active_workers} readers, {block_rate:.1f} tiles/s this block "
                  f"({overall_rate:.1f} overall); about {eta / 60:.0f} min remaining",
                  flush=True)
        if rates:
            print(f"Selected East scan readers: {max(rates, key=rates.get)} "
                  f"from measured rates {rates}", flush=True)

    if count == 0:
        raise ValueError("No valid East training pixels for spectral statistics")
    mean = total / count
    std = np.sqrt(np.maximum(square / count - mean ** 2, 0))
    if (std <= 0).any():
        raise ValueError(f"Zero source spectral standard deviation: {std}")
    stats = {"mean": mean.tolist(), "std": std.tolist(), "valid_pixels": count}
    assert len(positive) == len(paths)
    return stats, positive


def _scale_crop_pad(image, label, valid, scale):
    """Apply the user-selected continuous scale and official-style crop/pad."""
    side = max(1, round(512 * scale))
    image = F.interpolate(image[None], size=(side, side), mode="bilinear",
                          align_corners=False)[0]
    label = F.interpolate(label[None, None].float(), size=(side, side),
                          mode="nearest")[0, 0].long()
    valid = F.interpolate(valid[None, None].float(), size=(side, side),
                          mode="nearest")[0, 0].bool()
    if side > 512:
        top = random.randint(0, side - 512)
        left = random.randint(0, side - 512)
        image = image[:, top:top + 512, left:left + 512]
        label = label[top:top + 512, left:left + 512]
        valid = valid[top:top + 512, left:left + 512]
    elif side < 512:
        pad = (0, 512 - side, 0, 512 - side)
        image = F.pad(image, pad, value=0)
        label = F.pad(label, pad, value=255)
        valid = F.pad(valid, pad, value=False)
    return image, label, valid


# Architecture source: Kiến trúc chi tiết DG cây chết v2, §0.2–0.5, pp.4–7.
# Pilot decision: scale ~ continuous Uniform(0.75, 1.25), explicitly approved
# by the user; the PDF supplies the range and order but not the distribution.
class PilotPreprocess:
    def __init__(self, stats, augment_tile, train):
        self.train = train
        self.augment_tile = augment_tile
        self.mean = torch.tensor(stats["mean"], dtype=torch.float32).view(4, 1, 1)
        self.std = torch.tensor(stats["std"], dtype=torch.float32).view(4, 1, 1)
        if train:
            from mmseg.datasets.transforms import PhotoMetricDistortion
            self.photometric = PhotoMetricDistortion()

    def __call__(self, image5, label, no_data):
        assert image5.shape == (5, 224, 224)
        assert label.shape == no_data.shape == (224, 224)
        image4 = image5[:4].copy()
        original_label = label.copy()
        original_valid = ~no_data
        if self.train:
            image4, label, no_data = self.augment_tile(
                image4, label, no_data,
                {"random_flip": True, "rotation": {"type": "90"}},
            )
        x = torch.from_numpy(np.ascontiguousarray(image4)).float()
        y = torch.from_numpy(np.ascontiguousarray(label)).long()
        valid = torch.from_numpy(np.ascontiguousarray(~no_data)).bool()
        y = torch.where(valid, y, torch.full_like(y, 255))
        if self.train:
            gain = 1 + 0.1 * torch.randn(4, 1, 1)
            bias = 0.05 * torch.randn(4, 1, 1)
            x = (gain * x + bias).clamp(0, 1)
        ndvi = (x[3] - x[0]) / (x[3] + x[0] + 1e-6)
        x5 = torch.cat([x, ndvi[None]], dim=0)
        x5 = F.interpolate(x5[None], size=(512, 512), mode="bilinear",
                           align_corners=False)[0]
        y = F.interpolate(y[None, None].float(), size=(512, 512),
                          mode="nearest")[0, 0].long()
        valid = F.interpolate(valid[None, None].float(), size=(512, 512),
                              mode="nearest")[0, 0].bool()
        if self.train:
            x5, y, valid = _scale_crop_pad(x5, y, valid, random.uniform(0.75, 1.25))
        y = torch.where(valid, y, torch.full_like(y, 255))
        target = (x5[:4] - self.mean) / self.std
        spec = torch.cat([target, x5[4:]], dim=0)
        rgb = (x5[:3] * 255).clamp(0, 255)
        if self.train:
            # The named mmseg transform operates on BGR uint8; convert back to
            # RGB after it, and leave spectral/MIM targets untouched.
            bgr = rgb.flip(0).permute(1, 2, 0).byte().numpy()
            rgb_bgr = self.photometric({"img": bgr})["img"]
            rgb = torch.from_numpy(np.ascontiguousarray(rgb_bgr[..., ::-1]))
            rgb = rgb.permute(2, 0, 1).float()
        rgb = (rgb - IMNET_MEAN) / IMNET_STD
        return {
            "rgb": rgb, "spec": spec, "label": y,
            "mim_target": target, "valid": valid,
            "original_label": torch.from_numpy(original_label.copy()).long(),
            "original_valid": torch.from_numpy(original_valid.copy()).bool(),
        }


class PilotDataset(torch.utils.data.Dataset):
    """Wrap the existing StateSplitDataset paths and pinned TIFF loader."""

    def __init__(self, base_dataset, load_tile, augment_tile, stats, domain_ids=None,
                 train_override=None):
        self.base = base_dataset
        self.load_tile = load_tile
        training = base_dataset.split == "train" if train_override is None else train_override
        self.preprocess = PilotPreprocess(stats, augment_tile, train=training)
        self.domain_ids = domain_ids

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        image, label, no_data = self.load_tile(self.base.paths[index], 255, True)
        result = self.preprocess(image, label, no_data)
        if self.domain_ids is not None:
            result["domain"] = int(self.domain_ids[index])
        result["index"] = index
        return result


SCENARIO_DOMAIN_KEYS = {
    "forest": ("TreeTypes", "ClimateType", "State"),
    "forest_hard": ("ClimateType", "State"),
    "colorado": ("ClimateType", "State"),
    "climate": ("State", "TreeTypes", "ClimateType"),
    "climate_hard": ("State", "TreeTypes", "ClimateType"),
}


def choose_east_domain_key(train_dataset, load_tile, aux_metadata=None,
                           min_positive_patches=20, positive_flags=None,
                           scenario=None):
    """Choose PDF Table 12.5b source domain key safely without column collisions."""
    frame = train_dataset.df.copy()
    if aux_metadata is not None:
        missing_cols = [col for col in ("ClimateType", "TreeTypes", "State")
                        if col in aux_metadata.columns and col not in frame.columns]
        if missing_cols:
            frame = frame.merge(aux_metadata[["FileName", *missing_cols]],
                                on="FileName", how="left", validate="one_to_one")
    if positive_flags is None:
        positive = []
        for path in train_dataset.paths:
            _, label, no_data = load_tile(path, 255, True)
            positive.append(bool(np.any((label == 1) & ~no_data)))
    else:
        positive = list(positive_flags)
        assert len(positive) == len(train_dataset.paths)
    frame["positive_patch"] = positive
    candidate_keys = SCENARIO_DOMAIN_KEYS.get(scenario, ("ClimateType", "State"))
    for key in candidate_keys:
        if key not in frame:
            continue
        counts = frame.groupby(key, dropna=True)["positive_patch"].sum()
        eligible = sorted(map(str, counts[counts >= min_positive_patches].index))
        if len(eligible) >= 2:
            mapping = {name: i for i, name in enumerate(eligible)}
            ids = [mapping.get(str(value), -1) for value in frame[key]]
            return {"key": key, "eligible": eligible,
                    "positive_patch_counts": {str(k): int(v) for k, v in counts.items()},
                    "ids": ids, "positive": positive, "prototype_enabled": True}
    return {"key": None, "eligible": [], "positive_patch_counts": {},
            "ids": [-1] * len(frame), "positive": positive,
            "prototype_enabled": False}


class EastDomainBatchSampler(torch.utils.data.Sampler):
    """Sample source batches with multiple positive domains, PDF §0 step6."""

    def __init__(self, domain_info, sample_count, batch_size=8, seed=42):
        self.info = domain_info
        self.batch_size = batch_size
        self.steps = math.ceil(sample_count / batch_size)
        self.seed = seed
        self.epoch = 0
        self.cursor = 0
        self.by_domain = {}
        self.positives = {}
        for index, domain in enumerate(domain_info["ids"]):
            if domain >= 0:
                self.by_domain.setdefault(domain, []).append(index)
                if domain_info["positive"][index]:
                    self.positives.setdefault(domain, []).append(index)
        self.all_indices = list(range(sample_count))

    def __len__(self):
        return self.steps

    def set_epoch(self, epoch, cursor=0):
        self.epoch = int(epoch)
        self.cursor = int(cursor)
        assert 0 <= self.cursor <= self.steps

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        domains = list(self.by_domain)
        for step in range(self.steps):
            if len(domains) < 2:
                positive = [i for i, flag in enumerate(self.info["positive"]) if flag]
                batch = [rng.choice(positive if rng.random() < .5 and positive
                                    else self.all_indices) for _ in range(self.batch_size)]
                if step >= self.cursor:
                    self.cursor = step + 1
                    yield batch
                continue
            selected = rng.sample(domains, min(4, len(domains)))
            batch = []
            while len(batch) < self.batch_size:
                domain = selected[len(batch) % len(selected)]
                pool = self.positives.get(domain) if rng.random() < .5 else None
                batch.append(rng.choice(pool or self.by_domain[domain]))
            if step >= self.cursor:
                self.cursor = step + 1
                yield batch
