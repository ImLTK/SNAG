import csv, copy, json, os, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
# GDAL otherwise lists the tile directory on every TIFF open. TreeFinder's
# image bands and label are inside each TIFF, so sibling discovery is unused.
os.environ["GDAL_DISABLE_READDIR_ON_OPEN"] = "TRUE"
print("GDAL_DISABLE_READDIR_ON_OPEN =", os.environ["GDAL_DISABLE_READDIR_ON_OPEN"])
    
def data_layout(input_dir='/kaggle/input'):
    observed_root = Path('/kaggle/input/datasets/zhihaow/tree-finder')
    observed_csv = observed_root / 'tile_info224_v3.csv'
    csvs = ([observed_csv] if observed_csv.is_file() else
            list(Path(input_dir).rglob('tile_info224_v3.csv')))
    matches = []
    inspected = []
    for metadata in csvs:
        if not metadata.is_file():
            continue
        root = metadata.parent
        with metadata.open(newline='', encoding='utf-8-sig') as handle:
            reader = csv.DictReader(handle)
            if 'FileName' not in (reader.fieldnames or []):
                continue
            filenames = [row['FileName'] for _, row in zip(range(10), reader)
                         if row.get('FileName')]
        candidates = [root / 'tiles224_v3',
                      root / 'tiles224_v3' / 'tiles224_v3', root]
        for folder in candidates:
            if folder.is_dir() and any((folder / name).is_file() for name in filenames):
                matches.append((root, folder.relative_to(root).as_posix()))
        inspected.append((str(metadata), filenames[:2]))
    if len(matches) != 1:
        raise FileNotFoundError(
            f'Expected one TreeFinder CSV and matching tile folder; '
            f'matches={matches}; inspected={inspected}. '
            'Check that the TreeFinder imagery dataset is attached.'
        )
    return str(matches[0][0]), matches[0][1]

KAGGLE_INPUT = Path(DATA_ROOT)
TREEFINDER_ROOT, TILE_DIR = data_layout(KAGGLE_INPUT)
print('TREEFINDER_ROOT =', TREEFINDER_ROOT)
print('Verified tile directory =', TILE_DIR)
print('Metadata exists:', (Path(TREEFINDER_ROOT) / 'tile_info224_v3.csv').is_file())