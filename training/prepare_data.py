"""Verify and extract an uploaded archive; no network or training."""
import argparse,hashlib,json,pathlib,zipfile
def prepare(archive,destination,expected_sha=None):
    archive=pathlib.Path(archive).resolve(); destination=pathlib.Path(destination).resolve()
    digest=hashlib.sha256()
    with archive.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''): digest.update(block)
    actual=digest.hexdigest()
    if expected_sha and actual.lower()!=expected_sha.lower(): raise ValueError('SHA256 mismatch; do not extract')
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        for item in z.infolist():
            if not (destination/item.filename).resolve().is_relative_to(destination): raise ValueError('Unsafe archive path')
        main=[n for n in names if pathlib.PurePosixPath(n).name=='tile_info224_v3.csv']
        aux=[n for n in names if pathlib.PurePosixPath(n).name=='tile_info224_v3_aux.csv']
        tiffs=[n for n in names if n.lower().endswith('.tif')]
        if len(main)!=1 or len(aux)!=1 or not tiffs: raise ValueError('ZIP must contain one main/aux metadata set and TIFFs')
        if z.testzip() is not None: raise ValueError('ZIP CRC failed')
        required=[item for item in z.infolist() if not item.is_dir()]
        complete=all((destination/i.filename).is_file() and (destination/i.filename).stat().st_size==i.file_size for i in required)
        marker=destination/'.snag_data_ready.json'
        previous=json.loads(marker.read_text()) if marker.exists() else {}
        if complete and previous.get('sha256')==actual:
            print('Dataset already verified and extracted; skipping.'); return
        destination.mkdir(parents=True,exist_ok=True)
        z.extractall(destination)
        report={'archive':str(archive),'sha256':actual,'crc':'passed','tiffs':len(tiffs),
                'uncompressed_bytes':sum(i.file_size for i in required),'destination':str(destination)}
        marker.write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2))
def main():
    p=argparse.ArgumentParser(); p.add_argument('--archive',required=True)
    p.add_argument('--destination',default='/workspace/data/treefinder'); p.add_argument('--sha256')
    args=p.parse_args(); prepare(args.archive,args.destination,args.sha256)
if __name__=='__main__': main()
