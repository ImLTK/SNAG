def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)

def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}

def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if torch.cuda.is_available():
        torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda']])

def scenario_config(name, seed, root, tile_dir, official_configs):
    config = copy.deepcopy(official_configs[name])
    # Run scripts override seeds, including climate2.yaml's stale seed=2020.
    config['experiment'].update(seed=seed, num_workers=RUN['num_workers'], gpu_id=0)
    config['data'].update(root_dir=str(root), dataset_dir=tile_dir)
    return config

def data_frames(config):
    main = Path(config['data']['root_dir']) / config['data']['dataset_info']
    info = pd.read_csv(main)
    assert {'FileName','State'} <= set(info.columns), 'Main metadata must include FileName and State.'
    method = config['data']['split']['method']
    if method in ('by_climate', 'by_tree_type'):
        aux = main.with_name(main.stem + '_aux.csv')
        if not aux.is_file():
            raise FileNotFoundError(f'Official auxiliary metadata required: {aux}. Attach the released aux CSV; no inferred groups.')
        info = pd.read_csv(aux)
        required = {'FileName', 'ClimateType', 'TreeTypes'}
        assert required <= set(info.columns), f'Aux columns missing: {required - set(info.columns)}'
        if method == 'by_tree_type':
            info = info[info['TreeTypes'].notnull()]
    return info

def construct_splits(config, classes):
    info = data_frames(config)
    assert info['FileName'].notnull().all()
    assert info['FileName'].is_unique, 'Duplicate tile IDs in metadata; official split cannot be trusted.'
    cls = classes[config['data']['split']['method']]
    datasets = {split: cls(config, split) for split in ('train', 'val', 'test')}
    by_filename = info.set_index('FileName', drop=False)
    base = Path(config['data']['root_dir']) / config['data']['dataset_dir']
    ids = {}
    for split, dataset in datasets.items():
        names = [Path(p).relative_to(base).as_posix() for p in dataset.paths]
        assert names and len(names) == len(set(names)), f'Empty/duplicate {split} IDs'
        dataset.tile_ids = names
        dataset.df = by_filename.loc[names].reset_index(drop=True)
        ids[split] = names
    for a, b in [('train','val'), ('train','test'), ('val','test')]:
        assert set(ids[a]).isdisjoint(ids[b]), f'Tile leakage: {a}/{b}'
    method = config['data']['split']['method']
    if method != 'random':
        attr = {'by_state': 'State', 'by_climate': 'ClimateType', 'by_tree_type': 'TreeTypes'}[method]
        source = set(datasets['train'].df[attr]) | set(datasets['val'].df[attr])
        target = set(datasets['test'].df[attr])
        assert source.isdisjoint(target), f'Domain leakage in {attr}'
    return datasets, ids

def verify_tiles(datasets, load_tile, full_scan):
    """Target scan validates encoding/shape only; no target label statistics are used."""
    import rasterio
    checked = set()
    for split, dataset in datasets.items():
        missing = [p for p in dataset.paths[:3] if not Path(p).is_file()]
        assert not missing, f'Missing {split} tiles: {missing[:5]}'
        paths = dataset.paths if full_scan else dataset.paths[:3]
        for p in paths:
            if p in checked:
                continue
            checked.add(p)
            with rasterio.open(p) as tif:
                assert (tif.count, tif.height, tif.width) == (5,224,224), f'Unexpected TIFF structure: {p}'
                raw = tif.read()
            assert set(np.unique(raw[4])).issubset({0,1,255}), f'Unknown labels: {p}'
            assert (raw[4] != 255).any(), f'All-no-data tile: {p}; requires a protocol decision, not silent dropping.'
            if p in dataset.paths[:3]:
                image, label, no_data = load_tile(p, 255, True)
                assert image.shape == (5,224,224) and label.shape == no_data.shape == (224,224)
                assert np.isfinite(image).all()
                assert np.allclose(image[:3], raw[:3].astype(np.float32)/255.)
                assert np.array_equal(no_data, raw[4] == 255)
                assert np.array_equal(label[~no_data], raw[4][~no_data])
                assert (label[no_data] == 0).all()
                print(split, dataset.tile_ids[dataset.paths.index(p)], 'RGB', image[:3].shape,
                      'label', label.shape, 'valid', (~no_data).shape, 'ignored', int(no_data.sum()))
        if full_scan:
            print('Encoding/shape scan verified:', split, len(dataset), 'tiles')
    return len(checked)

def global_metrics(tp, fp, fn, tn):
    tp, fp, fn, tn = map(int, (tp,fp,fn,tn))
    div = lambda a,b: float(a)/(float(b)+1e-6)
    def per_class(t,p,n):
        precision, recall = div(t,t+p), div(t,t+n)
        return {'precision':precision, 'recall':recall,
                'f1':div(2*precision*recall,precision+recall), 'iou':div(t,t+p+n)}
    positive, background = per_class(tp,fp,fn), per_class(tn,fn,fp)
    return {'counts':{'tp':tp,'fp':fp,'fn':fn,'tn':tn}, 'dead_tree':positive,
            'background':background, 'all':{k:(positive[k]+background[k])/2 for k in positive},
            'accuracy':div(tp+tn,tp+fp+fn+tn)}
