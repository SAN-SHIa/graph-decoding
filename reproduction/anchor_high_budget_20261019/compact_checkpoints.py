"""Losslessly deflate completed extension checkpoints to conserve disk space.

Only ZIP storage and JSON whitespace change. Every tensor must load
bit-identically, and parsed JSON must compare equal, before replacement.
Original thirteen-rule artifacts are never touched.
Run while batches are active, before the final analysis reads audit hashes.
"""
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

import torch

PROJECT=Path(__file__).resolve().parents[2]
ROOTS=[PROJECT/'task/geoand/outputs/anchor_high_budget_geometry_20261019',
       PROJECT/'task/downstream_task/outputs/anchor_high_budget_downstream_20261019']

def sha(data):return hashlib.sha256(data).hexdigest()

def main():
    torch.set_num_threads(1)
    saved=checked=0
    for root in ROOTS:
        manifest=root/'lossless_checkpoint_storage.json'
        report=json.loads(manifest.read_text()) if manifest.exists() else dict(
            action='ZIP_DEFLATED storage; all loaded tensors verified bit-identical',checkpoints={})
        for path in sorted(root.glob('*/seed*/*/*/model.pt' if 'geometry' in root.name else '*/seed*/*/model.pt')):
            auditpath=path.parent/'audit.json';resultpath=path.parent/'result.json'
            if not auditpath.exists() or not resultpath.exists():continue
            if time.time()-resultpath.stat().st_mtime<60:continue
            original=path.read_bytes()
            with zipfile.ZipFile(io.BytesIO(original)) as src:
                if all(info.compress_type==zipfile.ZIP_DEFLATED for info in src.infolist()):continue
                buffer=io.BytesIO()
                with zipfile.ZipFile(buffer,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as dst:
                    for info in src.infolist():
                        dst.writestr(info,src.read(info.filename),compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
            compressed=buffer.getvalue()
            a=torch.load(io.BytesIO(original),map_location='cpu',weights_only=True)
            b=torch.load(io.BytesIO(compressed),map_location='cpu',weights_only=True)
            assert a.keys()==b.keys()
            for key in a:
                assert isinstance(a[key],torch.Tensor) and a[key].dtype==b[key].dtype
                assert torch.equal(a[key],b[key]),key
            audit=json.loads(auditpath.read_text());assert audit['passed']
            assert audit['checkpoint_sha256']==sha(original)
            if len(compressed)>=len(original):continue
            temp=path.with_suffix('.deflated.tmp');temp.write_bytes(compressed);temp.replace(path)
            audit['checkpoint_sha256']=sha(compressed)
            audit['lossless_storage_repacked']=True
            temp=auditpath.with_suffix('.storage.tmp');temp.write_text(json.dumps(audit,indent=2)+'\n');temp.replace(auditpath)
            report['checkpoints'][str(path)]=dict(original_sha256=sha(original),stored_sha256=sha(compressed),
                original_bytes=len(original),stored_bytes=len(compressed),all_tensors_bit_identical=True)
            saved+=len(original)-len(compressed);checked+=1
        report['saved_bytes']=sum(r['original_bytes']-r['stored_bytes'] for r in report['checkpoints'].values())
        manifest.write_text(json.dumps(report,indent=2)+'\n')
        metadata=root/'lossless_json_storage.json'
        records=json.loads(metadata.read_text()) if metadata.exists() else dict(
            action='Remove JSON whitespace only; parsed data verified equal; alias source hashes refreshed',files={})
        for name in ['result.json','anchors.json']:
            for path in sorted(root.rglob(name)):
                if time.time()-path.stat().st_mtime<60:continue
                original=path.read_bytes();value=json.loads(original)
                compact=(json.dumps(value,separators=(',',':'),allow_nan=False)+'\n').encode()
                assert json.loads(compact)==value
                if len(compact)>=len(original):continue
                temp=path.with_suffix('.compact.tmp');temp.write_bytes(compact);temp.replace(path)
                records['files'][str(path)]=dict(original_sha256=sha(original),stored_sha256=sha(compact),
                    original_bytes=len(original),stored_bytes=len(compact),parsed_data_equal=True)
                saved+=len(original)-len(compact)
        for path in sorted(root.rglob('alias.json')):
            value=json.loads(path.read_text());canonical=Path(value['canonical_result'])
            digest=sha(canonical.read_bytes())
            if value['canonical_result_sha256']!=digest:
                value['canonical_result_sha256']=digest
                temp=path.with_suffix('.compact.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)
        records['saved_bytes']=sum(r['original_bytes']-r['stored_bytes'] for r in records['files'].values())
        metadata.write_text(json.dumps(records,indent=2)+'\n')
    print(json.dumps(dict(repacked_checkpoints=checked,recovered_bytes=saved)))

if __name__=='__main__':main()
