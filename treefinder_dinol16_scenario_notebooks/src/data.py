"""TreeFinder E→W split and tile reading, following the released loader."""
from __future__ import annotations

import random
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

EAST = ('AL', 'CT', 'DE', 'FL', 'GA', 'IL', 'IN', 'KY', 'MA', 'MD', 'ME',
        'MI', 'MS', 'NC', 'NH', 'NJ', 'NY', 'OH', 'PA', 'RI', 'SC', 'TN',
        'VA', 'VT', 'WV', 'WI')
WEST = ('AR', 'AZ', 'CA', 'CO', 'IA', 'ID', 'KS', 'LA', 'MN', 'MO', 'MT',
        'ND', 'NE', 'NM', 'NV', 'OK', 'OR', 'SD', 'TX', 'UT', 'WA', 'WY')


def split_table(csv_path: str | Path, seed: int = 42):
    table = pd.read_csv(csv_path)
    required = {'FileName', 'State'}
    if not required.issubset(table):
        raise ValueError(f'Missing CSV fields: {required - set(table)}')
    if table.FileName.duplicated().any():
        raise ValueError('Duplicate tile filenames in TreeFinder metadata')
    east = table[table.State.isin(EAST)].reset_index(drop=True)
    west = table[table.State.isin(WEST)].reset_index(drop=True)
    if len(east) + len(west) != len(table):
        raise ValueError('Unassigned states in TreeFinder metadata')
    train, val = train_test_split(east, test_size=0.1, random_state=seed)
    if not set(train.FileName).isdisjoint(val.FileName) or not set(east.FileName).isdisjoint(west.FileName):
        raise AssertionError('Overlapping train/validation/test tile names')
    return {'train': train, 'val': val, 'test': west}


def find_tile_dir(root: Path) -> Path:
    candidates = [root / 'tiles224_v3', root / 'tiles224_v3' / 'tiles224_v3', root]
    for directory in candidates:
        if (directory / 'AL00000.tif').is_file():
            return directory
    raise FileNotFoundError(f'Cannot locate TreeFinder GeoTIFF tiles under {root}')


class TreeFinderTiles(Dataset):
    def __init__(self, table: pd.DataFrame, tile_dir: Path, augment: bool = False):
        self.table = table.reset_index(drop=True)
        self.tile_dir = tile_dir
        self.augment = augment

    def __len__(self):
        return len(self.table)

    def __getitem__(self, index: int):
        filename = self.table.iloc[index].FileName
        with rasterio.open(self.tile_dir / filename) as source:
            raw = source.read()
        return tile_sample(raw, filename, self.augment)


def tile_sample(raw: np.ndarray, filename: str, augment: bool):
    """Apply the same RGB, label and valid-mask transform to TIFF or raw cache."""
    if raw.shape != (5, 224, 224):
        raise ValueError(f'{filename}: expected 5x224x224, found {raw.shape}')
    rgb = raw[:3].astype(np.float32) / 255.0
    label = raw[4].astype(np.uint8)
    if not np.isin(label, (0, 1, 255)).all():
        raise ValueError(f'{filename}: labels outside {{0,1,255}}')
    valid = label != 255
    label = np.where(valid, label, 0).astype(np.float32)
    if augment:
        if random.random() < 0.5:
            rgb, label, valid = rgb[:, :, ::-1], label[:, ::-1], valid[:, ::-1]
        if random.random() < 0.5:
            rgb, label, valid = rgb[:, ::-1, :], label[::-1, :], valid[::-1, :]
        k = random.choice((0, 1, 2, 3))
        rgb, label, valid = np.rot90(rgb, k, axes=(1, 2)), np.rot90(label, k), np.rot90(valid, k)
    return {'rgb': torch.from_numpy(rgb.copy()),
            'label': torch.from_numpy(label.copy()).unsqueeze(0),
            'valid': torch.from_numpy(valid.copy()).unsqueeze(0),
            'filename': filename}


class CachedTreeFinderTiles(Dataset):
    """Memory-map an existing SNAG raw-band cache without copying 3.89 GB."""
    def __init__(self, table: pd.DataFrame, array_path: Path, augment: bool):
        self.table = table.reset_index(drop=True)
        self.array = np.load(array_path, mmap_mode='r')
        self.augment = augment
        if self.array.shape != (len(self.table), 5, 224, 224) or self.array.dtype != np.uint8:
            raise ValueError(f'Cache array shape/dtype mismatch: {array_path}')

    def __len__(self):
        return len(self.table)

    def __getitem__(self, index: int):
        return tile_sample(self.array[index], self.table.iloc[index].FileName,
                           self.augment)


def cache_tables(cache_root: str | Path):
    """Verify the cache manifest and ordered tile IDs against bundled metadata."""
    cache_root = Path(cache_root)
    package = Path(__file__).resolve().parent
    reference = json.loads((package / 'cache_reference.json').read_text(encoding='utf-8'))
    manifest = json.loads((cache_root / 'manifest.json').read_text(encoding='utf-8'))
    for field in ('version', 'digests', 'counts', 'shape', 'dtype'):
        if manifest.get(field) != reference[field]:
            raise ValueError(f'Cached TreeFinder manifest differs at {field}: {cache_root}')
    if manifest.get('done') != reference['counts']:
        raise ValueError('Cached TreeFinder split arrays are incomplete')
    csv_path = package / 'tile_info224_v3.csv'
    if hashlib.sha256(csv_path.read_bytes()).hexdigest() != reference['metadata_sha256']:
        raise ValueError('Bundled TreeFinder metadata hash mismatch')
    ids = json.loads((package / 'cache_tile_ids.json').read_text(encoding='utf-8'))
    for split, names in ids.items():
        digest = hashlib.sha256('\n'.join(reference['source_tile_dir'] + '/' + n
                                         for n in names).encode('utf-8')).hexdigest()
        if len(names) != reference['counts'][split] or digest != reference['digests'][split]:
            raise ValueError(f'Bundled {split} tile order differs from cache manifest')
    official = split_table(csv_path, seed=42)
    metadata = pd.read_csv(csv_path).set_index('FileName', drop=False)
    tables = {}
    for split, names in ids.items():
        if set(official[split].FileName) != set(names):
            raise ValueError(f'Official seed-42 {split} membership differs from the raw cache')
        table = metadata.loc[names].reset_index(drop=True)
        tables[split] = table
        array = np.load(cache_root / f'{split}.npy', mmap_mode='r')
        if array.shape != (len(table), 5, 224, 224) or array.dtype != np.uint8:
            raise ValueError(f'{split}.npy shape/dtype differs from manifest')
        for index in (0, len(table) - 1):
            label = array[index, 4]
            row = table.iloc[index]
            if (int((label == 1).sum()) != int(row.LabelSize) or
                    int((label == 255).sum()) != int(row.NoDataSize)):
                raise ValueError(f'{split}.npy tile {index} label counts differ from metadata')
    return tables, csv_path


def make_loaders(data_root: str | Path, seed: int, batch_size: int,
                 workers: int):
    root = Path(data_root)
    csv_path = root / 'tile_info224_v3.csv'
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    tables = split_table(csv_path, seed)
    tile_dir = find_tile_dir(root)
    datasets = {name: TreeFinderTiles(table, tile_dir, name == 'train')
                for name, table in tables.items()}
    return tables, _loaders(datasets, seed, batch_size, workers)


def make_cache_loaders(cache_root: str | Path, seed: int, batch_size: int,
                       workers: int):
    if seed != 42:
        raise ValueError('The uploaded decoded cache is pinned to seed 42')
    tables, csv_path = cache_tables(cache_root)
    datasets = {name: CachedTreeFinderTiles(table, Path(cache_root) / f'{name}.npy',
                                            name == 'train')
                for name, table in tables.items()}
    return tables, _loaders(datasets, seed, batch_size, workers), csv_path


def _loaders(datasets, seed, batch_size, workers):
    def worker_seed(worker_id):
        seed_value = torch.initial_seed() % (2 ** 32)
        random.seed(seed_value)
        np.random.seed(seed_value)
    loaders = {
        name: DataLoader(dataset, batch_size=batch_size, shuffle=name == 'train',
                         num_workers=workers, pin_memory=True,
                         worker_init_fn=worker_seed,
                         generator=torch.Generator().manual_seed(seed + offset),
                         persistent_workers=False)
        for offset, (name, dataset) in enumerate(datasets.items())
    }
    return loaders
