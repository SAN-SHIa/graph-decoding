"""Read-only verification of the two reference experiments; writes a fresh report."""
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'task'))
sys.path.insert(0, str(ROOT / 'task/geoand/scripts'))
from visualize_recovery_comparison import load_case

METHODS = {'GCN':'gcn_e400', 'GAT':'gat_e400', 'GIN':'gin_e400',
           'GraphSAGE':'sage_e400', 'PNA':'pna_e400', 'PGNN':'pgnn_native_edge_e400',
           'ICML 2023':'icml2023', 'ours(pre v1)':'ours_e400',
           'ours(pre v2)':'ours_uniform3_e400', 'GeoAnD(ours)':'edge_lr004_e400'}
DATASETS = ['Cora', 'CiteSeer', 'PubMed', 'Photo']

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--geometry', type=Path, default=ROOT/'task/geoand/outputs/recovery_structural5_lr002_20260920_174242')
    parser.add_argument('--downstream', type=Path, default=ROOT/'task/downstream_task/outputs/pgnn_bce400_20260920')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = json.loads((args.geometry/'batch_protocol.json').read_text())
    audit=[]
    for seed in config['seeds']:
        for dataset in config['datasets']:
            load_case(args.geometry, dataset, seed, audit)
    with (args.output/'geometry_audit.csv').open('w') as f:
        w=csv.DictWriter(f, fieldnames=list(audit[0])); w.writeheader(); w.writerows(audit)
    values={}
    checked=0
    for dataset in DATASETS:
        for label, method in METHODS.items():
            values[dataset,method]=[]
            for seed in range(3):
                folder=args.downstream/dataset/f'seed{seed}'
                result=json.loads((folder/f'{method}.json').read_text())
                with np.load(folder/'evaluation_split.npz') as split, np.load(folder/f'{method}_embeddings.npz') as saved:
                    y=split['labels']; mask=split['test'].astype(bool); pred=saved['tuned_predictions']
                    scores={'accuracy':accuracy_score(y[mask],pred[mask]),
                            'macro_f1':f1_score(y[mask],pred[mask],average='macro',zero_division=0)}
                    for key, score in scores.items():
                        np.testing.assert_allclose(score,result['probes']['tuned']['test'][key],rtol=0,atol=1e-12)
                values[dataset,method].append(scores); checked+=1
    lines=['# 两个核心实验：历史产物核验', '',
           '本报告从已有坐标和分类预测重新计算指标；不是重新训练，也未重新拟合逻辑回归。', '',
           f'几何恢复：核验 {len(audit)} 个 all/test dG；540 个成功项，10 个 BCSkip 非连通图不支持项以原协议为准。',
           f'节点分类：核验 {checked} 份预测；固定划分，种子 0/1/2，样本标准差（ddof=1）。',
           f'几何来源：{args.geometry}', f'节点分类来源：{args.downstream}', '']
    for metric,title in [('macro_f1','Macro-F1（对应第一张表）'),('accuracy','Accuracy（对应第二张表）')]:
        lines += [f'## {title}', '', '| Method | Cora | CiteSeer | PubMed | Amazon Photo |', '|---|---:|---:|---:|---:|']
        for label,method in METHODS.items():
            cells=[]
            for dataset in DATASETS:
                a=np.array([x[metric] for x in values[dataset,method]])*100
                cells.append(f'{a.mean():.2f} ± {a.std(ddof=1):.2f}')
            lines.append('| '+label+' | '+' | '.join(cells)+' |')
        lines.append('')
    (args.output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'geometry_metric_checks':len(audit),'downstream_prediction_checks':checked,'report':str(args.output/'REPORT.md')}))

if __name__=='__main__': main()
