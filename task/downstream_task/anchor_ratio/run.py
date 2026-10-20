"""Compare freshly trained GeoAnD anchor-budget rules against audited baselines."""
import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import csv
import fcntl
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from data import load_graph
from edge_bce_tuning.core import fit
from models.improvements import landmark_positions
from runtime.integrity import code_hash, initialize_worker, write_json
from training import linear_probes, scores
from budget_rules import SQRT_POWER_POLICIES, LABELS as POWER_LABELS, count_for as power_count

DEFAULT_POLICIES = ('500', 'n10')
ORIGINAL_POLICIES = ('500', '1000', 'sqrt', 'log2sq', 'n20', 'n10', 'n5', 'sqrt20')
ADDITIONAL_POLICIES = tuple(p for p in SQRT_POWER_POLICIES if p not in ORIGINAL_POLICIES)
POLICIES = ORIGINAL_POLICIES + ADDITIONAL_POLICIES
RULE_LABELS = {'500':'500', '1000':'1000', 'sqrt':'floor(sqrt(N))',
    'log2sq':'floor(log2(N))^2', 'n20':'floor(N/20)', 'n10':'floor(N/10)',
    'n5':'floor(N/5)', 'sqrt20':'ceil(20*sqrt(N))',
    **POWER_LABELS}
REFERENCE_GEOAND = 'edge_lr004_e400'
DISPLAY = {'geoand_500':'GeoAnD (500, fresh)', 'geoand_n10':'GeoAnD (floor(N/10), fresh)',
    'icml2023':'ICML2023', 'gcn_e400':'GCN', 'gat_e400':'GAT', 'gin_e400':'GIN',
    'sage_e400':'GraphSAGE', 'pna_e400':'PNA', 'ours_e400':'SimpleScale',
    'ours_uniform3_e400':'Scale-GNN', 'pgnn_native_edge_e400':'P-GNN (native)',
    'pgnn_8d_edge_e400':'P-GNN (8-D)'}
DISPLAY.update({'geoand_'+p:'GeoAnD ('+RULE_LABELS[p]+', fresh)' for p in POLICIES})


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def count_for(policy, n):
    if policy not in POLICIES or isinstance(n, bool) or not isinstance(n, int) or n < 2:
        raise ValueError('Need a supported policy and integer N>=2')
    if policy in SQRT_POWER_POLICIES:
        return power_count(policy,n)
    if policy.isdigit():
        value = int(policy)
    elif policy == 'sqrt':
        value = math.isqrt(n)
    elif policy == 'log2sq':
        value = (n.bit_length()-1)**2
    else:
        value = n//{'n20':20, 'n10':10, 'n5':5}[policy]
    return min(n, max(1, value))


def source_files():
    paths = list(HERE.glob('*.py'))+[HERE/'PLAN.md', ROOT/'edge_bce_tuning/core.py', ROOT/'cli.py']
    for package in ('data','models','training','evaluation','runtime'):
        paths.extend((ROOT/package).rglob('*.py'))
    return sorted(set(paths))


def source_digest():
    h=hashlib.sha256()
    for p in source_files():
        h.update(str(p.relative_to(ROOT)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def check_numerical_source():
    frozen=ROOT/'outputs/edge_bce_tuning_20260917/source'
    pairs=[('improvements.py','models/improvements.py', ['landmark_positions','five_fields','LandmarkEncoder','pair_loss']),
        ('bc_optimization.py','models/bc_optimization.py',['SkipLandmarkEncoder']),
        ('training.py','training/edge.py',['EdgeSampler']),
        ('training.py','evaluation/probes.py',['linear_probes','fit_lr','scores']),
        ('edge_bce_tuning/core.py','edge_bce_tuning/core.py',['fit','make_encoder'])]
    audit=[]
    for old,new,names in pairs:
        a={getattr(x,'name',None):ast.dump(x,include_attributes=False) for x in ast.parse((frozen/old).read_text()).body}
        b={getattr(x,'name',None):ast.dump(x,include_attributes=False) for x in ast.parse((ROOT/new).read_text()).body}
        for name in names:
            if a.get(name) is None or a[name] != b.get(name):
                raise ValueError(f'Numerical source differs: {new}:{name}')
            audit.append(dict(symbol=name,old=str(frozen/old),current=str(ROOT/new),ast_equal=True))
    return audit


def verify_graph_split(reference, dataset, seed, metadata, labels, masks):
    folder=Path(reference)/dataset/f'seed{seed}'
    previous=json.loads((folder/'dataset.json').read_text())
    assert previous['graph_sha256']==metadata['graph_sha256']
    assert previous['nodes']==metadata['nodes'] and previous['split_sizes']==metadata['split_sizes']
    with np.load(folder/'evaluation_split.npz') as saved:
        np.testing.assert_array_equal(saved['labels'],labels.numpy())
        for name,mask in masks.items():
            np.testing.assert_array_equal(saved[name],mask.numpy())
    return folder


def replay(folder, method, labels, masks):
    path=folder/(method+'.json')
    result=json.loads(path.read_text())
    embedding_path=folder/(method+'_embeddings.npz')
    with np.load(embedding_path) as saved:
        embedding=saved['embedding'].copy()
        assert embedding.shape[0]==len(labels) and np.isfinite(embedding).all()
        probes,predictions=linear_probes(embedding,labels,masks)
        if probes!=result['probes']:
            raise ValueError(f'Full probe replay mismatch: {path}')
        for k,v in predictions.items():
            np.testing.assert_array_equal(v,saved[k])
        for protocol in ('author','tuned'):
            for split in ('val','test'):
                idx=masks[split].numpy()
                assert scores(labels.numpy()[idx],predictions[protocol+'_predictions'][idx])==probes[protocol][split]
    return result,dict(result=str(path),result_sha256=sha(path),embedding=str(embedding_path),
                       embedding_sha256=sha(embedding_path),full_probe_replay=True)


def audit_references(config):
    output=Path(config['output'])
    details=[]
    for dataset in config['datasets']:
        _,labels,masks,meta=load_graph(dataset,0)
        for seed in config['seeds']:
            folder=verify_graph_split(config['reference'],dataset,seed,meta,labels,masks)
            for method in config['baseline_methods']+[REFERENCE_GEOAND]:
                result,provenance=replay(folder,method,labels,masks)
                assert result['graph_sha256']==meta['graph_sha256']
                if method!='icml2023':
                    d=result['details']
                    assert d['epochs']==400 and d['lr']==.004 and d['positive_walk_pairs_per_epoch']==0
                if method!=REFERENCE_GEOAND:
                    dest=output/'references'/dataset/f'seed{seed}'
                    dest.mkdir(parents=True,exist_ok=True)
                    result=dict(result,reference_experiment_id=result['experiment_id'],
                                experiment_id=config['experiment_id'],reused_reference=True,provenance=provenance)
                    write_json(dest/(method+'.json'),result)
                details.append(dict(dataset=dataset,seed=seed,method=method,**provenance))
        print(f'BASELINE AUDIT {dataset} passed',flush=True)
    write_json(output/'reference_audit.json',dict(passed=True,checked_results=len(details),results=details))


def run_group(config, dataset, seed):
    with threadpool_limits(limits=config['threads']):
        if source_digest()!=config['source_sha256']:
            raise RuntimeError('Source changed after launch')
        devices=config.get('devices') or [config['device']]
        worker_index=(mp.current_process()._identity or (1,))[-1]-1
        device=devices[worker_index % len(devices)]
        if device.startswith('cuda'):
            torch.cuda.set_device(device)
        graph,labels,masks,meta=load_graph(dataset,0)
        verify_graph_split(config['reference'],dataset,seed,meta,labels,masks)
        folder=Path(config['output'])/dataset/f'seed{seed}'
        folder.mkdir(parents=True,exist_ok=True)
        write_json(folder/'dataset.json',meta)
        np.savez_compressed(folder/'evaluation_split.npz',labels=labels.numpy(),
                            **{k:v.numpy() for k,v in masks.items()})
        policies=config['policies']
        maximum=max(count_for(p,graph.num_nodes) for p in policies)
        prefix=np.random.RandomState(seed).choice(graph.num_nodes,maximum,replace=False)
        for policy in policies:
            dest=folder/policy
            dest.mkdir(exist_ok=True)
            path=dest/'result.json'
            if path.exists():
                assert json.loads(path.read_text())['experiment_id']==config['experiment_id']
                continue
            m=count_for(policy,graph.num_nodes)
            print(f'START {dataset} seed={seed} policy={policy} N={graph.num_nodes} anchors={m}',flush=True)
            positions,position_meta=landmark_positions(graph,seed,m)
            np.testing.assert_array_equal(position_meta['landmark_nodes'],prefix[:m])
            write_json(dest/'anchors.json',position_meta)
            np.savez_compressed(dest/'landmark_positions.npz',positions=positions.numpy(),
                                landmark_nodes=np.array(position_meta['landmark_nodes']))
            def emit(epoch, embedding, details, state):
                probes,predictions=linear_probes(embedding,labels,masks)
                assert embedding.shape==(graph.num_nodes,8) and np.isfinite(embedding).all()
                torch.save(state,dest/'model.pt')
                np.savez_compressed(dest/'embeddings.npz',embedding=embedding,**predictions)
                with (dest/'history.csv').open('w',newline='') as handle:
                    writer=csv.DictWriter(handle,fieldnames=list(details['history'][0]))
                    writer.writeheader()
                    writer.writerows(details['history'])
                write_json(path,dict(experiment_id=config['experiment_id'],dataset=dataset,seed=seed,
                    method='geoand_'+policy,policy=policy,nodes=graph.num_nodes,landmarks=m,
                    device=device,worker_pid=os.getpid(),
                    graph_sha256=meta['graph_sha256'],original_attributes_used=False,
                    reused_reference=False,details=details,probes=probes,positions=position_meta,
                    representation_seconds=details['training_seconds']+position_meta['preprocessing_seconds']))
                print(f"DONE {dataset} seed={seed} policy={policy} val={probes['tuned']['val']['accuracy']:.6f}",flush=True)
            fit('edge_lr004',graph,positions,seed,[config['epochs']],device,emit,100)
            if device.startswith('cuda'):
                torch.cuda.empty_cache()
        return dict(dataset=dataset,seed=seed,completed=True)


def audit_fresh(config):
    output=Path(config['output'])
    results=[]
    for dataset in config['datasets']:
        graph,labels,masks,meta=load_graph(dataset,0)
        for seed in config['seeds']:
            group=output/dataset/f'seed{seed}'
            for policy in config['policies']:
                folder=group/policy
                result=json.loads((folder/'result.json').read_text())
                assert result['experiment_id']==config['experiment_id'] and result['graph_sha256']==meta['graph_sha256']
                m=count_for(policy,graph.num_nodes)
                assert result['landmarks']==m and result['details']['epochs']==config['epochs']
                assert result['details']['positive_walk_pairs_per_epoch']==0
                assert len(result['details']['history'])==config['epochs']
                with np.load(folder/'landmark_positions.npz') as saved:
                    assert saved['positions'].shape==(graph.num_nodes,m)
                    np.testing.assert_array_equal(saved['landmark_nodes'],np.random.RandomState(seed).choice(graph.num_nodes,m,replace=False))
                    assert hashlib.sha256(saved['positions'].tobytes()).hexdigest()==result['positions']['position_sha256']
                state=torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
                assert state['encoder.position_projection.0.weight'].shape==(32,m)
                with np.load(folder/'embeddings.npz') as saved:
                    probes,predictions=linear_probes(saved['embedding'],labels,masks)
                    assert probes==result['probes']
                    for name,values in predictions.items():
                        np.testing.assert_array_equal(values,saved[name])
                results.append(result)
    write_json(output/'fresh_audit.json',dict(passed=True,checked_fits=len(results),
        graph_split_identity=True,anchor_identity=True,weights_shape=True,full_probe_replay=True))
    return results


def select_by_validation(config, aggregates):
    """Policy nomination reads only validation fields and actual anchor counts."""
    scores_by_policy=[]
    for policy in config['policies']:
        subset=[r for r in aggregates if r['protocol']=='tuned' and r['method']=='geoand_'+policy]
        assert len(subset)==len(config['datasets'])
        mean_anchors=float(np.mean([count_for(policy,load_graph(d,0)[0].num_nodes) for d in config['datasets']]))
        scores_by_policy.append(dict(policy=policy,label=RULE_LABELS[policy],mean_anchors=mean_anchors,
            validation_accuracy=float(np.mean([r['val_accuracy_mean'] for r in subset])),
            validation_macro_f1=float(np.mean([r['val_macro_f1_mean'] for r in subset]))))
    best_accuracy=max(scores_by_policy,key=lambda r:(r['validation_accuracy'],-r['mean_anchors']))
    best_f1=max(scores_by_policy,key=lambda r:(r['validation_macro_f1'],-r['mean_anchors']))
    eligible=[r for r in scores_by_policy if r['validation_accuracy']>=best_accuracy['validation_accuracy']-.005]
    budget_choice=min(eligible,key=lambda r:(r['mean_anchors'],-r['validation_accuracy']))
    return dict(uses_test=False,rule='equal-dataset mean validation; practical accuracy tolerance=0.005',
        best_validation_accuracy=best_accuracy,best_validation_macro_f1=best_f1,
        smallest_budget_within_0_5pp=budget_choice,ranking=scores_by_policy)


def summarize(config, fresh):
    output=Path(config['output'])
    results=list(fresh)
    for dataset in config['datasets']:
        for seed in config['seeds']:
            for method in config['baseline_methods']:
                results.append(json.loads((output/'references'/dataset/f'seed{seed}'/(method+'.json')).read_text()))
    methods=['geoand_'+p for p in config['policies']]+config['baseline_methods']
    rows=[]
    for result in results:
        for protocol in ('tuned','author'):
            p=result['probes'][protocol]
            rows.append(dict(dataset=result['dataset'],seed=result['seed'],method=result['method'],
                label=DISPLAY[result['method']],protocol=protocol,reused_reference=result['reused_reference'],
                val_accuracy=p['val']['accuracy'],val_macro_f1=p['val']['macro_f1'],
                test_accuracy=p['test']['accuracy'],test_macro_f1=p['test']['macro_f1']))
    with (output/'all_metrics.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    aggregates=[]
    for protocol in ('tuned','author'):
        for method in methods:
            for dataset in config['datasets']:
                subset=[r for r in rows if r['protocol']==protocol and r['method']==method and r['dataset']==dataset]
                assert len(subset)==3
                r=dict(protocol=protocol,method=method,label=DISPLAY[method],dataset=dataset,n=3,
                    source='fresh' if method.startswith('geoand_') else 'audited_historical')
                for metric in ('val_accuracy','val_macro_f1','test_accuracy','test_macro_f1'):
                    values=[s[metric] for s in subset]
                    r[metric+'_mean']=float(np.mean(values));r[metric+'_std']=float(np.std(values,ddof=1))
                aggregates.append(r)
    with (output/'summary.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(aggregates[0]));writer.writeheader();writer.writerows(aggregates)
    paired=[]
    for dataset in config['datasets']:
        for seed in config['seeds']:
            subset={r['method']:r for r in rows if r['protocol']=='tuned' and r['dataset']==dataset and r['seed']==seed and r['method'].startswith('geoand_')}
            for policy in (config['policies'] if '500' in config['policies'] else []):
                if policy=='500':
                    continue
                r=dict(dataset=dataset,seed=seed,policy=policy)
                for metric in ('val_accuracy','val_macro_f1','test_accuracy','test_macro_f1'):
                    r[metric+'_delta_pp']=100*(subset['geoand_'+policy][metric]-subset['geoand_500'][metric])
                paired.append(r)
    with (output/'paired_deltas.csv').open('w',newline='') as handle:
        fields=list(paired[0]) if paired else ['dataset','seed','policy','val_accuracy_delta_pp','val_macro_f1_delta_pp','test_accuracy_delta_pp','test_macro_f1_delta_pp']
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader();writer.writerows(paired)
    selection=select_by_validation(config,aggregates)
    write_json(output/'selection.json',selection)
    with (output/'validation_ranking.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(selection['ranking'][0]));writer.writeheader();writer.writerows(selection['ranking'])
    resources=[]
    for policy in config['policies']:
        for dataset in config['datasets']:
            batch=[r for r in fresh if r['policy']==policy and r['dataset']==dataset]
            resources.append(dict(policy=policy,dataset=dataset,anchors=batch[0]['landmarks'],
                parameters=batch[0]['details']['encoder_parameters'],
                preprocessing_seconds_mean=float(np.mean([r['positions']['preprocessing_seconds'] for r in batch])),
                training_seconds_mean=float(np.mean([r['details']['training_seconds'] for r in batch]))))
    with (output/'resource_summary.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(resources[0]));writer.writeheader();writer.writerows(resources)
    lines=['# GeoAnD 下游：锚点数量规则比较','',
        f"完成 {len(fresh)} 次新训练；另核验复用 {len(results)-len(fresh)} 个基线结果。",
        'Cora/CiteSeer/PubMed/Photo；seed 0、1、2；400 轮，lr=0.004，纯边 BCE；GeoAnD 输出 8 维。',
        'N 为最大连通分量的实际节点数。所有 GeoAnD 数量设置均在本批重新训练。数值为百分数，均值 ± 样本标准差。',
        'tuned：仅用训练节点拟合标准化，验证集选择线性探针 C；author：原始表示、C=1。','',
        '| 数据集 | N | '+' | '.join(RULE_LABELS[p] for p in config['policies'])+' |',
        '|---|---:|'+'---:|'*len(config['policies'])]
    for dataset in config['datasets']:
        r=next(r for r in fresh if r['dataset']==dataset)
        lines.append(f"| {dataset} | {r['nodes']} | "+' | '.join(str(count_for(p,r['nodes'])) for p in config['policies'])+' |')
    lines+=['','## 验证集规则提名','',
        f"四图等权平均验证 Accuracy 最高：**{selection['best_validation_accuracy']['label']}**。",
        f"四图等权平均验证 Macro-F1 最高：**{selection['best_validation_macro_f1']['label']}**。",
        f"距最佳验证 Accuracy 不超过 0.5 个百分点的最小平均预算规则：**{selection['smallest_budget_within_0_5pp']['label']}**。",
        '这里只读取验证指标；0.5 pp 为实用容差，不是统计显著性检验。线性探针 C 继续按原协议由验证 Accuracy 选择。']
    for protocol in ('tuned','author'):
        for metric,caption in (('test_accuracy','测试 Accuracy'),('test_macro_f1','测试 Macro-F1'),('val_accuracy','验证 Accuracy'),('val_macro_f1','验证 Macro-F1')):
            lines+=['',f'## {protocol} — {caption}','',
                '| 方法 | '+' | '.join(config['datasets'])+' | 四数据集均值 |',
                '|---|'+'---:|'*(len(config['datasets'])+1)]
            for method in methods:
                values=[];cells=[]
                for dataset in config['datasets']:
                    r=next(r for r in aggregates if r['protocol']==protocol and r['method']==method and r['dataset']==dataset)
                    mean,std=100*r[metric+'_mean'],100*r[metric+'_std']
                    values.append(mean);cells.append(f'{mean:.2f} ± {std:.2f}')
                lines.append('| '+DISPLAY[method]+' | '+' | '.join(cells)+f' | {np.mean(values):.2f} |')
    if paired:
        lines+=['','## 配对差值：各规则 − 500（tuned，百分点）','',
            '| 规则 | 数据集 | 验证 Accuracy Δ | 测试 Accuracy Δ | 测试 Macro-F1 Δ |','|---|---|---:|---:|---:|']
    for policy in (config['policies'] if paired else []):
        if policy=='500':
            continue
        for dataset in config['datasets']:
            batch=[r for r in paired if r['dataset']==dataset and r['policy']==policy]
            cells=[]
            for metric in ('val_accuracy','test_accuracy','test_macro_f1'):
                v=[r[metric+'_delta_pp'] for r in batch]
                cells.append(f'{np.mean(v):+.2f} ± {np.std(v,ddof=1):.2f}')
            lines.append('| '+RULE_LABELS[policy]+' | '+dataset+' | '+' | '.join(cells)+' |')
    diagnostic=[]
    for r in fresh:
        if r['policy']=='500':
            old=json.loads((Path(config['reference'])/r['dataset']/f"seed{r['seed']}"/(REFERENCE_GEOAND+'.json')).read_text())
            diagnostic.append(dict(dataset=r['dataset'],seed=r['seed'],
                fresh_minus_historical_test_accuracy_pp=100*(r['probes']['tuned']['test']['accuracy']-old['probes']['tuned']['test']['accuracy'])))
    if diagnostic:
        write_json(output/'historical_500_replay_diagnostic.json',diagnostic)
    lines+=['','基线为现有冻结批次的核验复用结果；全部 GeoAnD 设置均为本批新训练。保存的基线表示已重算探针及预测，图和划分逐项一致。',
        '方法的输入、参数量和计算成本不相同；原生 P-GNN 输出维度不同，ICML 无编码器训练。',
        '改变 anchor 数量也改变投影参数量及后续初始化随机流；3 个 seed 不足以宣称统计显著。',
        '所有候选设置预先固定，规则提名仅使用验证指标。资源计时来自共享 GPU。',
        '只有四个不同的数据集，网络结构与规模同时改变；此结果不能证明节点数单独决定最优锚点数。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    write_json(output/'status.json',dict(status='complete',fresh_fits=len(fresh),reused_baseline_results=len(results)-len(fresh),failures=0))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reference',type=Path,default=ROOT/'outputs/pgnn_bce400_20260920')
    parser.add_argument('--device',default='cuda:2')
    parser.add_argument('--devices',nargs='+',help='Optional independent worker GPUs, assigned round-robin by worker')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--epochs',type=int,default=400)
    parser.add_argument('--datasets',nargs='+',choices=['Cora','CiteSeer','PubMed','Photo'],default=['Cora','CiteSeer','PubMed','Photo'])
    parser.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    parser.add_argument('--policies',nargs='+',choices=POLICIES,default=list(DEFAULT_POLICIES))
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if min(args.epochs,args.workers,args.threads)<1 or (not args.smoke and (args.epochs!=400 or args.seeds!=[0,1,2])):
        parser.error('Formal experiment fixes 400 epochs and seeds 0,1,2; use --smoke for pipeline checks')
    if len(set(args.datasets))!=len(args.datasets) or len(set(args.seeds))!=len(args.seeds) or len(set(args.policies))!=len(args.policies):
        parser.error('Duplicate datasets, seeds or policies')
    if len(args.policies)<2:
        parser.error('Need at least two comparison policies; no fixed-count baseline is required')
    output=args.output.resolve();reference=args.reference.resolve()
    if not output.is_relative_to(ROOT/'outputs') or output==ROOT/'outputs' or output==reference:
        parser.error('Use separate dedicated outputs directory')
    ref=json.loads((reference/'config.json').read_text())
    numerical=check_numerical_source()
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config=dict(output=str(output),reference=str(reference),datasets=args.datasets,seeds=args.seeds,
            epochs=args.epochs,policies=args.policies,lr=.004,device=args.device,workers=args.workers,threads=args.threads,
            smoke=args.smoke,baseline_methods=[m for m in ref['methods'] if m!=REFERENCE_GEOAND],
            shared_source_sha256=code_hash(),reference_shared_source_sha256=ref['root_source_sha256'],source_sha256=source_digest())
        if args.devices:
            if len(set(args.devices))!=len(args.devices) or any(not d.startswith('cuda:') for d in args.devices):
                parser.error('Use distinct explicit CUDA devices')
            config['devices']=args.devices
        identity={k:v for k,v in config.items() if k not in ('output','workers')}
        config['experiment_id']=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        manifest=output/'config.json'
        if manifest.exists() and (not args.resume or json.loads(manifest.read_text())['experiment_id']!=config['experiment_id']):
            parser.error('Existing output requires matching identity and --resume')
        write_json(manifest,config)
        write_json(output/'numerical_source_audit.json',dict(passed=True,symbols=numerical))
        for path in source_files():
            dest=output/'source'/path.relative_to(ROOT)
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
        write_json(output/'environment.json',dict(python=sys.version,numpy=np.__version__,torch=torch.__version__,
            device=args.device,started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid()))
        expected=len(args.datasets)*len(args.seeds)*len(args.policies)
        write_json(output/'status.json',dict(status='running',expected_fits=expected))
        failures=[]
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn'),
                                 initializer=initialize_worker,initargs=(args.threads,)) as pool:
            futures={pool.submit(run_group,config,d,s):(d,s) for d in config['datasets'] for s in config['seeds']}
            for future in as_completed(futures):
                try:
                    print(future.result(),flush=True)
                except Exception:
                    failure=dict(job=futures[future],traceback=traceback.format_exc());failures.append(failure)
                    print(failure,flush=True)
                write_json(output/'progress.json',dict(completed_fits=len(list(output.glob('*/*/*/result.json'))),
                    expected_fits=expected,failures=len(failures)))
        if failures:
            write_json(output/'status.json',dict(status='failed',failures=failures));raise SystemExit(1)
        torch.set_num_threads(1)
        with threadpool_limits(limits=1):
            try:
                fresh=audit_fresh(config)
                if not args.smoke:
                    audit_references(config)
                    summarize(config,fresh)
                else:
                    write_json(output/'status.json',dict(status='smoke_complete',checked_fits=len(fresh)))
            except Exception:
                write_json(output/'status.json',dict(status='failed',phase='audit_or_summary',traceback=traceback.format_exc()))
                raise


if __name__=='__main__':
    main()
