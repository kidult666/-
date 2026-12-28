"""Derive every report number and fixed STS-B cases from machine-readable results."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from experiment import ROOT, dump
from evaluate import TASKS, datasets

def predictions(method,seed=42):
    p=ROOT/'artifacts/results'/f'{method}-s{seed}'/'predictions.jsonl'
    return [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines()]

def main():
    results=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((ROOT/'artifacts/results').glob('*/metrics.json'))]
    grouped={}
    for method in ['bert_mean','simcse','promptbert','prompt_no_delta']:
        rr=[r for r in results if r['method']==method]
        grouped[method]=dict(seeds=[r['seed'] for r in rr],n_runs=len(rr),
           average_mean=float(np.mean([r['average_spearman'] for r in rr])),
           average_std=float(np.std([r['average_spearman'] for r in rr],ddof=1)) if len(rr)>1 else None,
           tasks={t:dict(mean=float(np.mean([r['tasks'][t]['spearman'] for r in rr])),
                std=float(np.std([r['tasks'][t]['spearman'] for r in rr],ddof=1)) if len(rr)>1 else None,n=rr[0]['tasks'][t]['n']) for t in TASKS})
    allpred={m:predictions(m) for m in grouped}
    test={m:[r for r in rows if r['task']=='STSBenchmark_test'] for m,rows in allpred.items()}
    dev={m:[r for r in rows if r['task']=='STSBenchmark_dev'] for m,rows in allpred.items()}
    ref=test['promptbert']; y=np.array([r['gold'] for r in ref]); score={}
    calibration={}
    for m in test:
        assert [r['id'] for r in test[m]]==[r['id'] for r in ref]
        x=np.array([r['cosine'] for r in dev[m]]); yd=np.array([r['gold'] for r in dev[m]])
        slope,intercept=np.linalg.lstsq(np.column_stack([x,np.ones_like(x)]),yd,rcond=None)[0]
        calibration[m]=dict(slope=float(slope),intercept=float(intercept),fit_split='STS-B dev only',fit_n=len(x))
        score[m]=np.array([r['cosine'] for r in test[m]])*slope+intercept
    gain=np.abs(score['simcse']-y)-np.abs(score['promptbert']-y)
    order=sorted(range(len(y)),key=lambda i:(-gain[i],int(ref[i]['id'])))
    best=order[:2]; worst=sorted(range(len(y)),key=lambda i:(gain[i],int(ref[i]['id'])))[:2]
    selected=set(best+worst)
    hardest=sorted((i for i in range(len(y)) if i not in selected),key=lambda i:(-abs(score['promptbert'][i]-y[i]),int(ref[i]['id'])))[:2]
    cases=[]
    for kind,indices in [('largest improvement',best),('largest regression',worst),('largest remaining PromptBERT error',hardest)]:
        for i in indices:
            cases.append(dict(category=kind,id=ref[i]['id'],a=ref[i]['a'],b=ref[i]['b'],gold=float(y[i]),
                gain=float(gain[i]),models={m:dict(cosine=test[m][i]['cosine'],calibrated=float(score[m][i]),absolute_error=float(abs(score[m][i]-y[i]))) for m in test}))
    rng=np.random.default_rng(42); differences=[]
    pp=np.array([r['cosine'] for r in ref]); sp=np.array([r['cosine'] for r in test['simcse']])
    for _ in range(1000):
        idx=rng.integers(0,len(y),len(y)); differences.append(100*(spearmanr(y[idx],pp[idx]).statistic-spearmanr(y[idx],sp[idx]).statistic))
    bootstrap=dict(seed=42,resamples=1000,n=len(y),comparison='PromptBERT minus SimCSE, seed42 fixed models, STS-B test Spearman x100',
        difference=float(100*(spearmanr(y,pp).statistic-spearmanr(y,sp).statistic)),ci95=np.percentile(differences,[2.5,97.5]).tolist(),
        interpretation='Paired test-sample uncertainty only; NOT training-seed uncertainty')
    resources=[]
    for p in sorted((ROOT/'artifacts/runs').glob('*/summary.json')):
        r=json.loads(p.read_text()); c=json.loads((p.parent/'config.json').read_text(encoding='utf-8'))
        resources.append(dict(method=c['method'],seed=c['seed'],**r))
    train_texts=json.loads((ROOT/'data/processed/train-100000.json').read_text(encoding='utf-8'))
    train_set={' '.join(s.split()).casefold() for s in train_texts}
    eval_rows=datasets(); overlap={}
    for task in TASKS:
        rows=eval_rows[task if task.startswith('STS') and task not in ['STSBenchmark'] else task+'_test']
        hits={r[k] for r in rows for k in ['a','b'] if r[k].casefold() in train_set}
        overlap[task]=dict(exact_casefolded_distinct_sentences=len(hits),
            pairs_with_any_training_sentence=sum(r['a'].casefold() in train_set or r['b'].casefold() in train_set for r in rows))
    summary=dict(grouped=grouped,individual=results,resources=resources,bootstrap=bootstrap,calibration=calibration,cases=cases,train_test_exact_overlap=overlap,
        mean_gap=grouped['promptbert']['average_mean']-grouped['simcse']['average_mean'],
        ablation_gap_seed42=next(r for r in results if r['method']=='promptbert' and r['seed']==42)['average_spearman']-grouped['prompt_no_delta']['average_mean'])
    dump(ROOT/'artifacts/analysis/summary.json',summary)
    figures=ROOT/'artifacts/figures'; figures.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(8.6,3.5))
    for m in ['simcse','promptbert','prompt_no_delta']:
        rows=[json.loads(s) for s in (ROOT/'artifacts/runs'/f'{m}-s42'/'train.jsonl').read_text().splitlines()]
        loss=np.array([r['loss'] for r in rows]); width=50
        moving=np.convolve(loss,np.ones(width)/width,mode='valid')
        ax.plot(np.arange(width,len(loss)+1),moving,label=m)
    ax.set_yscale('log')
    ax.set(xlabel='Optimizer iteration (seed 42)',ylabel='Contrastive loss (50-step mean; log scale)',title='Identical data order and budget; losses are not STS scores')
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(figures/'training-curves.png',dpi=240); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5.2)); ax.set_xlim(0,10); ax.set_ylim(0,10); ax.axis('off')
    def box(x,y,w,h,label,color='#e6eef8'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.10',edgecolor='#315078',facecolor=color)); ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=10)
    def arrow(x,y,xx,yy): ax.annotate('',xy=(xx,yy),xytext=(x,y),arrowprops=dict(arrowstyle='->',color='#315078',lw=1.4))
    box(3.1,8.6,3.8,.9,'Same sentence x: content <=54 WordPieces')
    box(.4,6.8,4.2,1,'Template 1 + x -> [B, L1<=64]')
    box(5.4,6.8,4.2,1,'Template 2 + x -> [B, L2<=64]')
    arrow(4,8.5,2.5,7.9); arrow(6,8.5,7.5,7.9)
    box(2.5,5.2,5,1,'Shared BERT: 12 layers, H=768, 12 heads\n109,482,240 parameters (pooler retained)')
    arrow(2.5,6.7,4,6.3); arrow(7.5,6.7,6,6.3)
    box(.4,3.35,4.2,1.1,'h1 at MASK - delta1(length)\n[B,768]; gradients through both terms')
    box(5.4,3.35,4.2,1.1,'h2 at MASK - delta2(length)\n[B,768]; shifted suffix position IDs')
    arrow(4,5.1,2.5,4.55); arrow(6,5.1,7.5,4.55)
    box(2.5,1.65,5,1,'Shared training MLP: 768 -> 768 + tanh\n590,592 parameters; cosine / 0.05 -> [B,B]')
    arrow(2.5,3.25,4,2.75); arrow(7.5,3.25,6,2.75)
    box(2.5,.2,5,.7,'Cross entropy: diagonal positive, B-1 negatives')
    arrow(5,1.55,5,1)
    fig.tight_layout(); fig.savefig(figures/'architecture.png',dpi=240); plt.close(fig)
    print(json.dumps({k:v['average_mean'] for k,v in grouped.items()},indent=2)); print('paired bootstrap',bootstrap)

if __name__=='__main__': main()
