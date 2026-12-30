"""Sequential, restart-safe orchestration; never selects checkpoints by test metrics."""
import json, subprocess, sys, time, traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from experiment import dump

def run(args,name):
    dump(ROOT/'artifacts/progress.json',dict(stage=name,status='running',time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),command=[sys.executable]+args))
    p=ROOT/'artifacts/logs'/f'{name}.log'; p.parent.mkdir(parents=True,exist_ok=True)
    print('START',name,flush=True)
    with p.open('a',encoding='utf-8') as f:
        f.write('\nCOMMAND '+json.dumps([sys.executable]+args)+'\n'); f.flush()
        subprocess.run([sys.executable,'-u']+args,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    print('DONE',name,flush=True)

def main():
    if not (ROOT/'artifacts/benchmark/decision.json').exists(): run(['scripts/experiment.py','benchmark'],'benchmark')
    d=json.loads((ROOT/'artifacts/benchmark/decision.json').read_text())
    run(['scripts/evaluate.py','--manifest'],'evaluation-manifest')
    if not (ROOT/'artifacts/results/bert_mean-s42/metrics.json').exists(): run(['scripts/evaluate.py','--method','bert_mean'],'eval-bert_mean-s42')
    matrix=[(m,42) for m in ['simcse','promptbert','prompt_no_delta']]
    if d['multi_seed']: matrix += [(m,s) for s in [2026,3407] for m in ['simcse','promptbert']]
    for m,s in matrix:
        summary=ROOT/'artifacts/runs'/f'{m}-s{s}'/'summary.json'
        if not summary.exists(): run(['scripts/experiment.py','train','--method',m,'--seed',str(s),'--n',str(d['n']),'--batch',str(d['batch'])],f'train-{m}-s{s}')
        cfg=json.loads((summary.parent/'config.json').read_text(encoding='utf-8'))
        assert cfg['n']==d['n'] and cfg['batch']==d['batch'] and cfg['seed']==s
        if not (ROOT/'artifacts/results'/f'{m}-s{s}'/'metrics.json').exists(): run(['scripts/evaluate.py','--method',m,'--seed',str(s)],f'eval-{m}-s{s}')
    run(['scripts/analyze.py'],'analysis')
    run(['scripts/verify_experiment.py'],'verification')
    dump(ROOT/'artifacts/progress.json',dict(stage='all',status='completed',time=time.strftime('%Y-%m-%dT%H:%M:%S%z')))

if __name__=='__main__':
    try: main()
    except Exception:
        traceback.print_exc()
        dump(ROOT/'artifacts/progress.json',dict(status='failed',time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),traceback=traceback.format_exc()))
        raise
