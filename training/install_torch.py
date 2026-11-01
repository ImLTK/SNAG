"""CUDA wheels from PyTorch only; remaining dependencies from PyPI."""
import importlib.metadata as metadata
import subprocess,sys
PINS={'torch':'2.7.1+cu128','torchvision':'0.22.1+cu128'}
def installed(name):
    try: return metadata.version(name)
    except metadata.PackageNotFoundError: return None
def main():
    wrong={name:version for name,version in PINS.items() if installed(name)!=version}
    if wrong:
        subprocess.run(['uv','pip','install','--python',sys.executable,'--no-deps',
            '--default-index','https://download.pytorch.org/whl/cu128',
            *[f'{name}=={version}' for name,version in wrong.items()]],check=True)
    else: print('Pinned Torch/Torchvision wheels installed; skipping wheel downloads.')
    subprocess.run(['uv','pip','install','--python',sys.executable,'--default-index',
                    'https://pypi.org/simple','packaging'],check=True)
    from packaging.requirements import Requirement
    dependencies=['numpy<2']
    for name in PINS:
        for text in metadata.requires(name) or []:
            req=Requirement(text)
            if req.name.lower() in PINS: continue
            if req.marker is None or req.marker.evaluate({'extra':''}): dependencies.append(str(req))
    subprocess.run(['uv','pip','install','--python',sys.executable,'--default-index',
                    'https://pypi.org/simple',*dependencies],check=True)
    import torch,torchvision
    assert torch.__version__==PINS['torch'] and torchvision.__version__==PINS['torchvision']
    assert torch.version.cuda=='12.8'
    print('Torch import and pinned CUDA versions verified.')
if __name__=='__main__': main()
