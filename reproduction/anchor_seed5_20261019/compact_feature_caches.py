"""Losslessly deflate owned reconstructible tensor caches, verifying values."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np
import torch

PROJECT=Path(__file__).resolve().parents[2]
MANIFEST=Path(__file__).resolve().parent/'cache_compaction.json'
BATCHES=['anchor_power13_geometry_20261019','anchor_count_geometry_20261015']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    rows=json.loads(MANIFEST.read_text()) if MANIFEST.exists() else []
    completed={r['path'] for r in rows}
    for batch in BATCHES:
        root=PROJECT/'task/geoand/outputs'/batch
        assert json.loads((root/'status.json').read_text())['status']=='complete'
        for p in sorted(root.glob('*/*/*/positions.pt')):
            if str(p) in completed:continue
            before=p.stat().st_size;old_sha=sha(p)
            metadata=json.loads((p.parent/'anchors.json').read_text())
            original=torch.load(p,map_location='cpu',weights_only=True)
            tensor_hash=hashlib.sha256(original.numpy().tobytes()).hexdigest()
            assert tensor_hash==metadata['position_sha256']
            with tempfile.TemporaryDirectory(prefix='yanglei_anchor_deflate_',dir='/dev/shm') as tmp:
                q=Path(tmp)/'positions.pt'
                with zipfile.ZipFile(p) as source,zipfile.ZipFile(q,'w') as target:
                    for old in source.infolist():
                        info=copy.copy(old);info.compress_type=zipfile.ZIP_DEFLATED
                        target.writestr(info,source.read(old.filename),compress_type=zipfile.ZIP_DEFLATED,compresslevel=3)
                restored=torch.load(q,map_location='cpu',weights_only=True)
                np.testing.assert_array_equal(original.numpy(),restored.numpy())
                assert hashlib.sha256(restored.numpy().tobytes()).hexdigest()==tensor_hash
                if q.stat().st_size>=before:continue
                assert shutil.disk_usage(p.parent).free>q.stat().st_size+100*2**20
                staged=p.with_suffix('.deflate.tmp')
                shutil.copyfile(q,staged)
                assert sha(staged)==sha(q)
                staged.replace(p)
            rows.append(dict(path=str(p),old_file_sha256=old_sha,new_file_sha256=sha(p),tensor_sha256=tensor_hash,
                old_bytes=before,new_bytes=p.stat().st_size,torch_load_and_tensor_equality=True))
            temp=MANIFEST.with_suffix('.tmp');temp.write_text(json.dumps(rows,indent=2)+'\n');temp.replace(MANIFEST)
            print('COMPACT',p,'saved_MiB',round((before-p.stat().st_size)/2**20,2),flush=True)
    print('TOTAL_SAVED_MiB',sum(r['old_bytes']-r['new_bytes'] for r in rows)/2**20,flush=True)


if __name__=='__main__':main()
