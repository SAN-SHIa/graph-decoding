"""Exact integer high-budget rules; old thirteen definitions remain unchanged."""
import importlib.util
import math
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[2]
OLD_FILE=PROJECT/'task/downstream_task/anchor_ratio/budget_rules.py'
spec=importlib.util.spec_from_file_location('original_anchor_rules',OLD_FILE)
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
OLD_POLICIES=old.SQRT_POWER_POLICIES
NEW_POLICIES=('sqrt40','sqrt50','sqrt60','sqrt70','power19_20','power49_50','power99_100','power1_1')
POLICIES=OLD_POLICIES+NEW_POLICIES
LABELS={**old.LABELS,**{p:f'ceil({p[4:]}*sqrt(N))' for p in NEW_POLICIES if p.startswith('sqrt')},
        **{p:f'ceil(N^({p[5:].replace("_","/")}))' for p in NEW_POLICIES if p.startswith('power')}}
LABELS['power1_1']='N (all nodes)'

def count_for(policy,n):
    if isinstance(n,bool) or not isinstance(n,int) or n<2 or policy not in POLICIES:
        raise ValueError('Need supported policy and integer N>=2')
    if policy in OLD_POLICIES:return old.count_for(policy,n)
    if policy.startswith('sqrt'):
        target=int(policy[4:])**2*n;root=math.isqrt(target)
        return min(n,root+(root*root<target))
    numerator,denominator=map(int,policy[5:].split('_'))
    target=n**numerator;low,high=0,n
    while low+1<high:
        middle=(low+high)//2
        if middle**denominator>=target:high=middle
        else:low=middle
    return high

def canonical_budgets(n,policies=NEW_POLICIES):
    counts={};result={}
    for policy in policies:
        result[policy]=counts.setdefault(count_for(policy,n),policy)
    return result
