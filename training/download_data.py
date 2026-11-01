"""Download original data once; cache is intentionally not downloaded by default."""
import argparse, pathlib, subprocess, sys, time
from prepare_data import prepare
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--destination',default='/workspace/data/treefinder')
    args=parser.parse_args()
    root=pathlib.Path(args.destination); root.mkdir(parents=True,exist_ok=True)
    # If data was uploaded, do not initiate another network transfer implicitly.
    if list(root.rglob('tile_info224_v3.csv')):
        print('Existing metadata found. Use prepare_data.py with the original archive to validate/repair extraction; no redownload.'); return
    archives=list(root.glob('*.zip'))
    if len(archives)>1: raise ValueError('Multiple ZIPs: choose one with prepare_data.py')
    if not archives:
        for attempt in range(4):
            try:
                subprocess.run([sys.executable,'-m','kaggle','datasets','download','-d','zhihaow/tree-finder','-p',str(root)],check=True)
                break
            except subprocess.CalledProcessError:
                if attempt==3: raise
                print('Download failed. Check Kaggle authentication if failures repeat. Retrying...',flush=True)
                time.sleep(min(60,5*2**attempt))
        archives=list(root.glob('*.zip'))
    if len(archives)!=1: raise ValueError('Expected one dataset archive')
    # An existing partial ZIP is never silently treated as complete.
    prepare(archives[0],root)
if __name__=='__main__': main()
