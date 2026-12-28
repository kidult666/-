"""Validate existing results without downloading data or executing training."""
import hashlib,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
results=sorted((ROOT/'artifacts/results').glob('*/metrics.json'))
assert len(results)==8,f'Expected baseline + 7 training evaluations, found {len(results)}'
for p in results:
    r=json.loads(p.read_text(encoding='utf-8')); assert len(r['tasks'])==7
    assert abs(sum(t['spearman'] for t in r['tasks'].values())/7-r['average_spearman'])<1e-10
    assert all(math.isfinite(t['spearman']) and t['n']>0 for t in r['tasks'].values())
    assert r['repeat_max_absolute_error']<1e-6
    assert hashlib.sha256((p.parent/'predictions.jsonl').read_bytes()).hexdigest()==r['predictions_sha256']
    print(f'{r["method"]:18} seed={r["seed"]:4} average={r["average_spearman"]:.6f} verified')
assert json.loads((ROOT/'artifacts/verification.json').read_text())['status']=='passed'
print('PASS: 8 evaluated models, 7 tasks each, verified saved metrics and prediction hashes. No new training performed.')
