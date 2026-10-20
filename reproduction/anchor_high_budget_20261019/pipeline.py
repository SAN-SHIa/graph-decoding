"""Wait for owned training batches and automatically generate the final comparison."""
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import time

PROJECT=Path(__file__).resolve().parents[2]
OUTPUT=PROJECT/'task/geoand/outputs/anchor_high_budget_comparison_20261019'
OUTPUT.mkdir(parents=True,exist_ok=True)
ROOTS={
    'geometry':PROJECT/'task/geoand/outputs/anchor_high_budget_geometry_20261019',
    'downstream':PROJECT/'task/downstream_task/outputs/anchor_high_budget_downstream_20261019'}

def write(value):
    value['updated_utc']=datetime.now(timezone.utc).isoformat()
    temp=OUTPUT/'pipeline_status.tmp';temp.write_text(json.dumps(value,indent=2)+'\n')
    temp.replace(OUTPUT/'pipeline_status.json')

def main():
    while True:
        states={}
        for task,root in ROOTS.items():
            path=root/'status.json'
            states[task]=json.loads(path.read_text()) if path.exists() else dict(status='not_started')
            pattern='*/seed*/*/*/result.json' if task=='geometry' else '*/seed*/*/result.json'
            states[task]['observed_fits']=len(list(root.glob(pattern)))
        if any(r['status']=='failed' for r in states.values()):
            write(dict(phase='training_failed',batches=states));return
        if all(r['status']=='complete' for r in states.values()):break
        write(dict(phase='training',batches=states));time.sleep(30)
    write(dict(phase='analysis',batches=states))
    command=['/home/lirq/yanglei/.codex/skill-runtimes/arena-chart/bin/python',
             str(PROJECT/'reproduction/anchor_high_budget_20261019/analyze.py')]
    with (OUTPUT/'analysis.log').open('w') as log:
        result=subprocess.run(command,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT)
    write(dict(phase='analysis_complete' if result.returncode==0 else 'analysis_failed',
               returncode=result.returncode,batches=states))

if __name__=='__main__':main()
