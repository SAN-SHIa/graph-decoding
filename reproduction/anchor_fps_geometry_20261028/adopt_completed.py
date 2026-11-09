"""Retain only exact canonical-input fits from this request's interrupted v1 run."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
from run import REPO,ROOT,source_hash,sha,write_json,load_prepared,study


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--previous',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();previous=args.previous.resolve();output=args.output.resolve()
    if output.exists():raise ValueError('Adoption destination must not exist')
    old=json.loads((previous/'config.json').read_text())
    config=dict(old,output=str(output),source_sha256=source_hash(),protocol='geoand_manifold_fps_random_v2',
                resume=True,detach=False,report_only=False)
    identity={k:v for k,v in config.items() if k not in ('output','resume','detach','report_only','experiment_id')}
    config['experiment_id']=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True);retained=[];rejected=[]
    for dataset in config['datasets']:
        for seed in config['seeds']:
            prepared,_=load_prepared(config,dataset,seed)
            for tag in ('EBALL','KNN'):
                old_root=previous/dataset/f'seed{seed}'/tag;new_root=output/dataset/f'seed{seed}'/tag
                if (old_root/'unsupported.json').exists():
                    r=json.loads((old_root/'unsupported.json').read_text());r['experiment_id']=config['experiment_id']
                    new_root.mkdir(parents=True,exist_ok=True);write_json(new_root/'unsupported.json',r)
                for policy in ('random','fps'):
                    src=old_root/policy;dst=new_root/policy;path=src/'result.json'
                    if not path.exists():continue
                    r=json.loads(path.read_text());assert r['experiment_id']==old['experiment_id']
                    for name,digest in r['artifacts'].items():assert sha(src/name)==digest
                    assert r['graph_sha256']==prepared['graphs'][tag]['graph_sha256']
                    assert r['coordinates_sha256']==prepared['coordinates_sha256'] and r['split_sha256']==prepared['split_sha256']
                    with np.load(src/'positions.npz') as saved:
                        raw=np.array(saved['raw_hops'],dtype=np.float64,order='F')
                        ids=saved['anchor_nodes'].copy();positions=saved['positions'].copy()
                    transformed=np.log1p(raw)
                    canonical=np.ascontiguousarray((transformed-transformed.mean(0))/(transformed.std(0)+1e-9),dtype=np.float32)
                    if not np.array_equal(canonical,positions):
                        rejected.append(dict(dataset=dataset,seed=seed,graph=tag,policy=policy,reason='canonical_features_differ'));continue
                    dst.mkdir(parents=True,exist_ok=True)
                    for name in r['artifacts']:shutil.copy2(src/name,dst/name)
                    provenance=dict(result=str(path),result_sha256=sha(path),original_experiment_id=r['experiment_id'],
                                    canonical_features_exact=True,retained_from_same_request=True)
                    r.update(experiment_id=config['experiment_id'],retained_provenance=provenance)
                    write_json(dst/'result.json',r)
                    retained.append(dict(dataset=dataset,seed=seed,graph=tag,policy=policy,**provenance))
            del prepared
    write_json(output/'config.json',config)
    write_json(output/'retained_results.json',dict(previous=str(previous),previous_config_sha256=sha(previous/'config.json'),
               previous_completion=json.loads((previous/'completion.json').read_text()),retained_count=len(retained),
               rejected=rejected,results=retained))
    print('Retained',len(retained),'exact-input fits; rejected',len(rejected),'destination',output)


if __name__=='__main__':main()
