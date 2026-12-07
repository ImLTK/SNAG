"""Released TreeFinder scenario splits over TIFFs or the reusable raw-tile cache."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from data import (EAST, WEST, TreeFinderTiles, _loaders, cache_tables,
                  find_tile_dir, split_table, tile_sample)

SCENARIOS = ('random', 'e_to_w', 'w_to_e', 'colorado',
             'climate', 'climate_hard', 'forest', 'forest_hard')
TOP_FIVE_TREES = ('Maple - maple spp.', 'Pine - pine spp.', 'Oak - oak spp',
                  'DouglasFir - Douglas-fir',
                  'Cottonwood - cottonwood and poplar spp.')


def scenario_tables(csv_path: str | Path, scenario: str, seed: int):
    """Match the released random/state/climate/tree loader membership and order."""
    if scenario not in SCENARIOS:
        raise ValueError(f'Unknown TreeFinder scenario: {scenario}')
    csv_path = Path(csv_path)
    package = Path(__file__).resolve().parent
    reference = json.loads((package / 'cache_reference.json').read_text(encoding='utf-8'))
    if hashlib.sha256(csv_path.read_bytes()).hexdigest() != reference['metadata_sha256']:
        raise ValueError('TreeFinder main metadata differs from the verified release')
    if scenario == 'e_to_w':
        return split_table(csv_path, seed)

    if scenario in ('climate', 'climate_hard', 'forest', 'forest_hard'):
        source = csv_path.with_name(csv_path.stem + '_aux.csv')
        if not source.is_file():
            source = package / 'tile_info224_v3_aux.csv'
        if not source.is_file():
            raise FileNotFoundError(f'TreeFinder auxiliary metadata required: {source}')
    else:
        source = csv_path
    if (source != csv_path and
            hashlib.sha256(source.read_bytes()).hexdigest() != reference['aux_metadata_sha256']):
        raise ValueError('TreeFinder auxiliary metadata differs from the verified release')
    info = pd.read_csv(source)
    if info.FileName.isnull().any() or info.FileName.duplicated().any():
        raise ValueError('TreeFinder metadata contains empty or duplicate tile filenames')

    if scenario == 'random':
        # Released random_split.py: one RandomState controls the test shuffle,
        # positive/negative shuffle and final train/validation shuffle. With
        # pos_threshold=0 and pos_frac=0 all tiles are in its positive bucket.
        all_tiles = info.FileName.unique().tolist()
        rng = np.random.RandomState(seed)
        rng.shuffle(all_tiles)
        n_test = int(0.2 * len(all_tiles))
        n_trainval = int(0.8 * len(all_tiles))
        test_tiles = info[info.FileName.isin(all_tiles[:n_test])].FileName.unique().tolist()
        trainval = info[info.FileName.isin(all_tiles[n_test:n_test + n_trainval])]
        pos_tiles = trainval[trainval.LabelSize >= 0].FileName.unique().tolist()
        neg_tiles = trainval[trainval.LabelSize < 0].FileName.unique().tolist()
        rng.shuffle(pos_tiles)
        rng.shuffle(neg_tiles)
        balanced_tiles = pos_tiles + neg_tiles
        rng.shuffle(balanced_tiles)
        n_val = int(0.1 * len(balanced_tiles))
        names = {'train': balanced_tiles[n_val:],
                 'val': balanced_tiles[:n_val], 'test': test_tiles}
        tables = {part: info[info.FileName.isin(values)] for part, values in names.items()}
    else:
        if scenario == 'w_to_e':
            source_group = info.State.isin(WEST)
            target_group = info.State.isin(EAST)
        elif scenario == 'colorado':
            source_group = info.State.eq('CO')
            target_group = ~source_group
        elif scenario == 'climate':
            source_group = info.ClimateType.eq('Cfa')
            target_group = ~source_group
        elif scenario == 'climate_hard':
            source_group = info.ClimateType.eq('Dfa')
            target_group = ~source_group
        else:
            # The released tree loader removes rows without TreeTypes before
            # selecting source or target for both forest scenarios.
            info = info[info.TreeTypes.notnull()]
            if scenario == 'forest':
                source_group = info.TreeTypes.isin(TOP_FIVE_TREES)
            else:
                source_group = info.TreeTypes.eq('Maple - maple spp.')
            target_group = ~source_group
        source_table = info[source_group].reset_index(drop=True)
        train, val = train_test_split(source_table, test_size=0.1, random_state=seed)
        tables = {'train': train, 'val': val,
                  'test': info[target_group].reset_index(drop=True)}

    names = {part: set(table.FileName) for part, table in tables.items()}
    if any(not values for values in names.values()):
        raise ValueError(f'{scenario}: empty train, validation or test split')
    if names['train'] & names['val'] or names['train'] & names['test'] or names['val'] & names['test']:
        raise ValueError(f'{scenario}: tile leakage across splits')
    return tables


class IndexedCachedTreeFinderTiles(Dataset):
    """Read any scenario from the three existing E→W memmaps by tile ID."""
    def __init__(self, table: pd.DataFrame, cache_root: Path,
                 locations: dict[str, tuple[str, int]], augment: bool):
        self.table = table.reset_index(drop=True)
        self.arrays = {part: np.load(cache_root / f'{part}.npy', mmap_mode='r')
                       for part in ('train', 'val', 'test')}
        self.locations = []
        for filename in self.table.FileName:
            if filename not in locations:
                raise ValueError(f'{filename}: absent from complete TreeFinder cache')
            self.locations.append(locations[filename])
        self.augment = augment

    def __len__(self):
        return len(self.table)

    def __getitem__(self, index: int):
        part, row = self.locations[index]
        return tile_sample(self.arrays[part][row], self.table.iloc[index].FileName,
                           self.augment)


def make_scenario_loaders(data_root: str | Path | None,
                          cache_root: str | Path | None, scenario: str,
                          seed: int, batch_size: int, workers: int):
    if bool(data_root) == bool(cache_root):
        raise ValueError('Pass exactly one of data_root or cache_root')
    if cache_root:
        cache_root = Path(cache_root)
        # Validate manifest, full tile IDs, E→W reference membership, array
        # headers and endpoint labels before reusing the raw bytes elsewhere.
        cache_tables(cache_root)
        package = Path(__file__).resolve().parent
        ids = json.loads((package / 'cache_tile_ids.json').read_text(encoding='utf-8'))
        locations = {}
        for part, filenames in ids.items():
            for row, filename in enumerate(filenames):
                if filename in locations:
                    raise ValueError(f'Cache contains duplicate tile ID: {filename}')
                locations[filename] = (part, row)
        csv_path = package / 'tile_info224_v3.csv'
        all_names = set(pd.read_csv(csv_path).FileName)
        if set(locations) != all_names:
            raise ValueError('Cache does not cover every TreeFinder metadata tile')
        tables = scenario_tables(csv_path, scenario, seed)
        datasets = {part: IndexedCachedTreeFinderTiles(table, cache_root, locations,
                                                       part == 'train')
                    for part, table in tables.items()}
    else:
        data_root = Path(data_root)
        csv_path = data_root / 'tile_info224_v3.csv'
        if not csv_path.is_file():
            raise FileNotFoundError(csv_path)
        tables = scenario_tables(csv_path, scenario, seed)
        tile_dir = find_tile_dir(data_root)
        datasets = {part: TreeFinderTiles(table, tile_dir, part == 'train')
                    for part, table in tables.items()}
    return tables, _loaders(datasets, seed, batch_size, workers), csv_path
