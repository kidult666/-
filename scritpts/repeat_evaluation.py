"""Repeat ALL seven tasks for one fixed final checkpoint, never select a new model."""
import json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'artifacts/results/promptbert-s42/metrics.json'
before=json.loads(p.read_text(encoding='utf-8'))
out=ROOT/'artifacts/reproducibility'; out.mkdir(parents=True,exist_ok=True)
(out/'promptbert-s42-first-metrics.json').write_text(json.dumps(before,ensure_ascii=False,indent=2),encoding='utf-8')
with (ROOT/'artifacts/logs/repeat-evaluation.log').open('w',encoding='utf-8') as f:
    subprocess.run([sys.executable,'-u','scripts/evaluate.py','--method','promptbert','--seed','42'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
after=json.loads(p.read_text(encoding='utf-8'))
difference=max(abs(before['tasks'][t][metric]-after['tasks'][t][metric]) for t in before['tasks'] for metric in ['spearman','pearson'])
assert difference<1e-6
assert before['predictions_sha256']==after['predictions_sha256']
result=dict(status='passed',model='promptbert-s42 final checkpoint',tasks=7,max_correlation_difference= difference,
    identical_predictions_sha256=after['predictions_sha256'],tolerance=1e-6,note='Full reevaluation, not just repeated first batch; no model/setting selection')
(out/'repeat-evaluation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
