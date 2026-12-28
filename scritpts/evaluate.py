"""Labelled SentEval STS protocol, vectorized cosine; no classifier or test selection.
STS12-16 concatenate labelled subtasks (STS13 excludes SMT); seven-task macro mean.
Original sample IDs retained; token whitespace is normalized as in SentEval split/join.
"""
import argparse, csv, json, time
from pathlib import Path
import numpy as np
import torch
from scipy.stats import spearmanr, pearsonr
from transformers import AutoTokenizer
from experiment import ROOT, MODEL, EncoderInput, create_model, dump, digest
SUBTASKS={
 'STS12':['MSRpar','MSRvid','SMTeuroparl','surprise.OnWN','surprise.SMTnews'],
 'STS13':['FNWN','headlines','OnWN'],
 'STS14':['deft-forum','deft-news','headlines','images','OnWN','tweet-news'],
 'STS15':['answers-forums','answers-students','belief','headlines','images'],
 'STS16':['answer-answer','headlines','plagiarism','postediting','question-question']}
TASKS=list(SUBTASKS)+['STSBenchmark','SICKRelatedness']

def norm(s): return ' '.join(s.split())

def datasets():
    base=ROOT/'data/senteval'
    result={}
    for task,subs in SUBTASKS.items():
        rows=[]
        for sub in subs:
            candidates=list(base.rglob(f'STS.input.{sub}.txt'))
            # Names such as headlines occur in multiple years.
            candidates=[p for p in candidates if any(task.lower() in a.lower().replace('-','') for a in p.parts)]
            if len(candidates)!=1: raise ValueError((task,sub,candidates))
            ip=candidates[0]; gp=ip.with_name(f'STS.gs.{sub}.txt')
            lines=ip.read_text(encoding='utf-8').splitlines(); gold=gp.read_text(encoding='utf-8').splitlines()
            assert len(lines)==len(gold)
            for i,(line,g) in enumerate(zip(lines,gold)):
                if not g.strip(): continue
                a,b=line.split('\t')
                rows.append(dict(id=f'{sub}:{i}',subtask=sub,a=norm(a),b=norm(b),gold=float(g)))
        result[task]=rows
    for split in ['train','dev','test']:
        p=next(base.rglob(f'sts-{split}.csv')); rows=[]
        for i,line in enumerate(p.read_text(encoding='utf-8').splitlines()):
            r=line.split('\t'); rows.append(dict(id=str(i),a=norm(r[5]),b=norm(r[6]),gold=float(r[4])))
        result[f'STSBenchmark_{split}']=rows
    for split,name in [('train','SICK_train.txt'),('dev','SICK_trial.txt'),('test','SICK_test_annotated.txt')]:
        p=next(base.rglob(name)); rows=[]
        for line in p.read_text(encoding='utf-8').splitlines()[1:]:
            r=line.split('\t'); rows.append(dict(id=r[0],a=norm(r[1]),b=norm(r[2]),gold=float(r[3])))
        result[f'SICKRelatedness_{split}']=rows
    return result

def corr(y,p):
    a=float(spearmanr(y,p).statistic); b=float(pearsonr(y,p).statistic)
    if not np.isfinite([a,b]).all(): raise ValueError('Degenerate predictions')
    return dict(spearman=100*a,pearson=100*b,n=len(y))

@torch.inference_mode()
def embeddings(model,inp,texts,method,batch=64):
    model.eval(); outputs=[]
    for start in range(0,len(texts),batch):
        content=[inp.content(s) for s in texts[start:start+batch]]
        x=inp.batch(content,method,training=False)
        enc=model if method=='bert_mean' else model.bert
        # FP32 evaluation is common to all methods, regardless of training AMP.
        h=enc(**x).last_hidden_state
        if method=='bert_mean':
            m=x['attention_mask'].bool()
            for token in inp.tok.all_special_ids: m &= x['input_ids']!=token
            z=(h*m.unsqueeze(-1)).sum(1)/m.sum(1).clamp_min(1).unsqueeze(-1)
        elif method=='simcse': z=h[:,0]
        else:
            m=x['input_ids']==inp.tok.mask_token_id
            assert (m.sum(1)==1).all()
            z=h[m]
        z=torch.nn.functional.normalize(z,dim=-1)
        outputs.append(z.cpu().numpy())
    return np.concatenate(outputs)

def evaluate(method,seed=42,batch=64):
    start=time.perf_counter(); inp=EncoderInput(AutoTokenizer.from_pretrained(MODEL)); data=datasets()
    model=create_model(method,inp,seed)
    run=ROOT/'artifacts/runs'/f'{method}-s{seed}'
    if method!='bert_mean':
        from safetensors.torch import load_file
        model.load_state_dict(load_file(run/'checkpoint/model.safetensors',device='cuda'),strict=True)
    selected={t:data[t] for t in SUBTASKS}
    selected.update({t+'_'+s:data[t+'_'+s] for t in ['STSBenchmark','SICKRelatedness'] for s in ['dev','test']})
    texts=sorted({r[k] for rows in selected.values() for r in rows for k in ['a','b']})
    lookup={s:i for i,s in enumerate(texts)}
    print('EVALUATE',method,seed,'unique sentences',len(texts),flush=True)
    t=time.perf_counter(); z=embeddings(model,inp,texts,method,batch); secs=time.perf_counter()-t
    # Repeat identical inputs with eval/dropout disabled; saved tolerance check.
    check=embeddings(model,inp,texts[:batch],method,batch)
    repeat_error=float(np.max(np.abs(z[:batch]-check))); assert repeat_error<1e-6
    allrows=[]; results={}
    for task,rows in selected.items():
        pred=np.array([np.dot(z[lookup[r['a']]],z[lookup[r['b']]]) for r in rows])
        gold=np.array([r['gold'] for r in rows]); results[task]=corr(gold,pred)
        for r,p in zip(rows,pred): allrows.append(dict(task=task,**r,cosine=float(p)))
        if task in SUBTASKS:
            results[task]['subtasks']={s:corr([r['gold'] for r in rows if r['subtask']==s],
                [p for r,p in zip(rows,pred) if r['subtask']==s]) for s in SUBTASKS[task]}
        print(task,results[task]['spearman'],len(rows),flush=True)
    main={t:results[t if t in SUBTASKS else t+'_test'] for t in TASKS}
    avg=float(np.mean([v['spearman'] for v in main.values()]))
    out=ROOT/'artifacts/results'/f'{method}-s{seed}'; out.mkdir(parents=True,exist_ok=True)
    with open(out/'predictions.jsonl','w',encoding='utf-8') as f:
        for r in allrows: f.write(json.dumps(r,ensure_ascii=False)+'\n')
    meta=dict(method=method,seed=seed,tasks=main,all_splits=results,average_spearman=avg,
        protocol='SentEval labelled STS, STS12-16 concatenated all Spearman; STS-B/SICK test; 7-task macro mean (unrounded)',
        max_total_tokens=64,content_limit=inp.content_limit,eval_precision='FP32',eval_batch=batch,
        elapsed_seconds=time.perf_counter()-start,embedding_seconds=secs,unique_sentences=len(texts),
        repeat_max_absolute_error=repeat_error,predictions_sha256=digest(out/'predictions.jsonl'))
    if method!='bert_mean': meta['training_config_hash']=json.loads((run/'config.json').read_text(encoding='utf-8'))['config_hash']
    dump(out/'metrics.json',meta); print('AVERAGE',avg,'RESULT',out,flush=True)
    return meta

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--method',default='bert_mean'); p.add_argument('--seed',type=int,default=42); p.add_argument('--batch',type=int,default=64); p.add_argument('--manifest',action='store_true'); a=p.parse_args()
    if a.manifest:
        d=datasets(); dump(ROOT/'data/processed/eval-manifest.json',{k:len(v) for k,v in d.items()}); print({k:len(v) for k,v in d.items()})
    else: evaluate(a.method,a.seed,a.batch)
