"""Persistent GPU-aware scheduler; one full dataset/seed case per GPU.

No migration of live training; OOM retries replay a case with original seeds.
Only admits GPUs with <=1 GiB allocated and <=10% utilization.
"""
import argparse
import csv
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'task'))
sys.path.insert(0, str(ROOT/'task/geoand/scripts'))
from run_recovery_comparison import DATASETS, METHODS, PROTOCOL, summarize
from geoand.runtime.snapshot import snapshot


def save(path, value):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2)+'\n'); tmp.replace(path)


def gpu_status():
    raw = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=15)
    return [dict(zip(('index','used_mb','free_mb','utilization'), map(int,row))) for row in csv.reader(raw.splitlines())]


def downstream_summary(root, jobs):
    rows=[]
    for job in jobs:
        if job['kind']!='pgnn' or job['state']!='complete': continue
        shard=Path(job['output'])
        folder=root/job['dataset']/f"seed{job['seed']}"
        folder.parent.mkdir(exist_ok=True)
        if not folder.exists(): folder.symlink_to(shard/job['dataset']/f"seed{job['seed']}", target_is_directory=True)
        for p in folder.glob('*.json'):
            r=json.loads(p.read_text())
            if 'probes' in r and 'method' in r: rows.append(r)
    lines=['# 正式节点分类重训', '', f'完成 {len(rows)}/120 项。各分片 completion.json 均须通过审计。',
           '九种可训练模型重新训练；ICML 无训练参数的表示复用并重新核验探针。', '']
    summary=[]
    for metric in ('macro_f1','accuracy'):
        lines += [f'## Test {metric} — tuned', '', '| Method | Cora | CiteSeer | PubMed | Photo |','|---|---:|---:|---:|---:|']
        from statistics import mean, stdev
        methods=['gcn_e400','gat_e400','gin_e400','sage_e400','pna_e400','pgnn_native_edge_e400','icml2023','ours_e400','ours_uniform3_e400','edge_lr004_e400']
        for method in methods:
            cells=[]
            for ds in ('Cora','CiteSeer','PubMed','Photo'):
                values=[r['probes']['tuned']['test'][metric]*100 for r in rows if r['dataset']==ds and r['method']==method]
                if not values: cells.append('pending'); continue
                sd=stdev(values) if len(values)>1 else None
                cells.append(f'{mean(values):.2f} ± {sd:.2f} (n={len(values)})' if sd is not None else f'{mean(values):.2f} (n=1)')
                summary.append(dict(dataset=ds,method=method,metric=metric,runs=len(values),mean=mean(values),std=sd))
            lines.append('| '+method+' | '+' | '.join(cells)+' |')
        lines.append('')
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    if summary:
        with (root/'summary.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    save(root/'completion.json',dict(completed=len(rows),expected=120,audit_passed=len(rows)==120,
                                    failure_count=sum(j['state']=='failed' for j in jobs if j['kind']!='geometry'),
                                    audit_scope='Each dataset/seed/stage audited by unchanged original runner; aggregate retains shard identities.'))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tag',required=True)
    ap.add_argument('--poll',type=int,default=30)
    ap.add_argument('--dry-run',action='store_true')
    args=ap.parse_args()
    if not args.tag.replace('_','').replace('-','').isalnum(): ap.error('Invalid tag')
    run=ROOT/'task/geoand/outputs'/f'core_scheduler_{args.tag}'
    geo=ROOT/'task/geoand/outputs'/f'core_geometry_{args.tag}'
    down=ROOT/'task/downstream_task/outputs'/f'core_downstream_{args.tag}'
    jobs=[]
    # Prioritize a downstream chain when its predecessor completes; geometry fills the other slots.
    for ds in ('Cora','CiteSeer','PubMed','Photo'):
        for seed in range(3):
            previous=None
            for kind in ('geoand','baselines','pgnn'):
                name=f'{kind}-{ds}-{seed}'
                out=down/'shards'/name
                jobs.append(dict(id=name,kind=kind,dataset=ds,seed=seed,output=str(out),dependency=previous,state='pending',attempts=0))
                previous=name
    for seed in range(5):
        for ds in DATASETS:
            jobs.append(dict(id=f'geometry-{ds}-{seed}',kind='geometry',dataset=ds,seed=seed,
                             output=str(geo/'runs'/f'{ds}-seed{seed}'),dependency=None,state='pending',attempts=0))
    if args.dry_run:
        print(json.dumps(dict(jobs=len(jobs),geometry_cases=55,downstream_stages=36,gpus=gpu_status()),indent=2));return
    run.mkdir(parents=True,exist_ok=True)
    with (run/'scheduler.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        statefile=run/'state.json'
        if statefile.exists():
            jobs=json.loads(statefile.read_text())['jobs']
            for j in jobs:
                if j['state']=='running':
                    try: os.kill(j['pid'],0)
                    except ProcessLookupError: j['state']='pending'
                    else: raise RuntimeError(f"Worker {j['pid']} still alive; do not duplicate it")
        else:
            geo.mkdir();down.mkdir();(down/'shards').mkdir()
            source=snapshot(ROOT,geo)
            save(geo/'batch_protocol.json',dict(protocol_version=PROTOCOL,seeds=list(range(5)),datasets=list(DATASETS),expected_fits=550,epochs=100,lr=.002,n=5000,methods=METHODS,scheduler=str(run)))
            shutil.copy2(__file__,run/'schedule_core.py')
        source=geo/'source_snapshot'
        active={}
        def persist(gpus=None):
            save(statefile,dict(pid=os.getpid(),updated_at=datetime.now().isoformat(),gpus=gpus,jobs=jobs))
        def command(j):
            if j['kind']=='geometry':
                # Runs from the frozen source_snapshot via cwd (see Popen below), so -m resolves geoand there.
                return [sys.executable,'-u','-m','geoand.compare_recovery','--dataset',j['dataset'],'--K',str(DATASETS[j['dataset']]),'--seed',str(j['seed']),'--output',j['output']]
            script={'geoand':'edge_bce_tuning','baselines':'baselines_bce400','pgnn':'pgnn_bce400'}[j['kind']]
            cmd=[sys.executable,'-u',str(ROOT/'task'/'downstream_task'/script/'run_experiment.py'),'--output',j['output'],'--datasets',j['dataset'],'--seeds',str(j['seed']),'--checkpoints','400','--gpus','0']
            if j['kind']=='geoand':cmd+=['--variants','edge_lr004']
            else:cmd+=['--reference',next(x['output'] for x in jobs if x['id']==j['dependency'])]
            if j['kind']=='pgnn':cmd+=['--variants','pgnn_native_edge']
            if (Path(j['output'])/'config.json').exists():cmd+=['--resume']
            return cmd
        (geo/'batch_status.txt').write_text('running\n')
        while True:
            changed=False
            for idx,(proc,j,handle) in list(active.items()):
                code=proc.poll()
                if code is None:continue
                handle.close();del active[idx];changed=True
                if j['kind']=='geometry':
                    ok=code==0 and (Path(j['output'])/'status.txt').read_text().strip()=='complete'
                else:
                    cp=Path(j['output'])/'completion.json'
                    c=json.loads(cp.read_text()) if cp.exists() else {}
                    ok=code==0 and c.get('completed')==c.get('expected') and c.get('audit_passed') and c.get('failure_count')==0
                log=Path(j['log']).read_text(errors='replace')
                oom='out of memory' in log.lower() or 'cuda error: out of memory' in log.lower()
                j.update(state='complete' if ok else 'pending' if oom and j['attempts']<3 else 'failed',exit_code=code,finished_at=datetime.now().isoformat())
                if j['state']=='pending' and j['kind']=='geometry':
                    Path(j['output']).rename(Path(j['output']+f".oom_attempt{j['attempts']}"))
                print(f"{j['id']} {j['state']} exit={code}",flush=True)
                if j['kind']=='geometry':summarize(geo,550)
                else:downstream_summary(down,jobs)
            for j in jobs:
                if j['state']=='pending' and j['dependency'] and next(x for x in jobs if x['id']==j['dependency'])['state'] in ('failed','blocked'):
                    j['state']='blocked'
            if not active and not any(j['state']=='pending' for j in jobs):break
            try:gpus=gpu_status()
            except Exception as e:
                print(f'GPU query failed: {e}',flush=True);persist();time.sleep(args.poll);continue
            available=sorted((g for g in gpus if g['index'] not in active and g['used_mb']<=1024 and g['utilization']<=10),key=lambda g:-g['free_mb'])
            for g in available:
                ready=[j for j in jobs if j['state']=='pending' and (j['dependency'] is None or next(x for x in jobs if x['id']==j['dependency'])['state']=='complete') and g['free_mb']>=(70000 if j['kind']=='geometry' else 16000)]
                if not ready:continue
                # Run both experiment families concurrently where possible.
                active_kinds={j['kind']=='geometry' for _,j,_ in active.values()}
                ready.sort(key=lambda j: ((j['kind']=='geometry') in active_kinds, j['kind']=='geometry'))
                j=ready[0];j['attempts']+=1
                logfile=run/f"{j['id']}.attempt{j['attempts']}.log"
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g['index']),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONDONTWRITEBYTECODE='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
                cmd=command(j);h=logfile.open('w')
                p=subprocess.Popen(cmd,cwd=(source/'task') if j['kind']=='geometry' else ROOT,env=env,stdin=subprocess.DEVNULL,stdout=h,stderr=subprocess.STDOUT)
                j.update(state='running',pid=p.pid,gpu=g['index'],log=str(logfile),command=cmd,started_at=datetime.now().isoformat())
                active[g['index']]=(p,j,h)
                print(f"START GPU {g['index']}: {j['id']} PID {p.pid}",flush=True)
            persist(gpus);time.sleep(args.poll)
        downstream_summary(down,jobs)
        failed=[j['id'] for j in jobs if j['state']!='complete']
        if not failed:
            count,unsupported=summarize(geo,550)
            if count+unsupported!=550:raise RuntimeError('Geometry count mismatch')
            (geo/'batch_status.txt').write_text(f'complete_with_unsupported ({count} completed, {unsupported} unsupported)\n')
            with (run/'figures.log').open('w') as log:
                subprocess.run([sys.executable,str(source/'task/geoand/scripts/visualize_recovery_comparison.py'),str(geo),'--seed','0'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            subprocess.run([sys.executable,str(ROOT/'reproduction/audit_reference.py'),'--geometry',str(geo),'--downstream',str(down),'--output',str(run/'final_audit')],check=True)
        else:(geo/'batch_status.txt').write_text('scheduler_finished_with_failures; see scheduler state\n')
        persist();save(run/'completion.json',dict(complete=not failed,failed_jobs=failed,finished_at=datetime.now().isoformat()))
        print('Scheduler finished',flush=True)

if __name__=='__main__':main()
