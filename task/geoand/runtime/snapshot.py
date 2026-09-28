"""Freeze executable training/report code and local data for a fresh batch."""
from pathlib import Path
from datetime import datetime
from importlib import metadata
import hashlib
import json
import os
import shutil
import sys


def snapshot(project, experiment):
    project, experiment = Path(project).resolve(), Path(experiment).resolve()
    destination = experiment / 'source_snapshot'
    destination.mkdir(exist_ok=False)
    files = [project/'README.md', project/'task/geoand/scripts/run_knn_eball.sh']
    for folder, pattern in [('task/geoand','*.py'),('task/geoand','*.data'),
                            ('task/geoand/scripts','*.py'),('task/geoand/scripts','*.sh'),
                            ('task/geoand/tests','*.py'),('configs','*.yaml'),
                            ('task/geoand/docs','*.md')]:
        files.extend((project/folder).rglob(pattern))
    hashes = {}
    for source in files:
        if not source.is_file():
            continue
        relative = source.relative_to(project)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source,target)
        hashes[str(relative)] = hashlib.sha256(target.read_bytes()).hexdigest()
    # Report fonts resolve relative to the experiment when source is frozen.
    for font_directory in ('Arial', 'HelveticaNeue'):
        font_source = project.parent / '.local/share/fonts' / font_directory
        if font_source.is_dir():
            shutil.copytree(font_source, experiment/'.local/share/fonts'/font_directory)
    manifest = dict(created_at=datetime.now().isoformat(),project=str(project),
                    source_snapshot=str(destination),executed_from_snapshot=True,
                    source_sha256=hashes,python=sys.version,
                    cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                    environment=sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions() if d.metadata['Name']))
    (experiment/'experiment_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Frozen {len(hashes)} source/data files for execution: {destination}',flush=True)
    return destination


if __name__=='__main__':
    snapshot(sys.argv[1],sys.argv[2])
