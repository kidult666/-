"""Auditable reduced-budget reproduction. Official forward/loss, local orchestration.
See THIRD_PARTY.md for provenance and the one explicit PromptBERT patch.
"""
import argparse, hashlib, importlib.util, json, math, os, random, statistics, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from transformers import AutoTokenizer, BertConfig, BertModel, get_linear_schedule_with_warmup
ROOT=Path(__file__).resolve().parents[1]
MODEL=ROOT/'models/bert-base-uncased'
TEMPLATES=[('This sentence of "','" means [MASK].'),('This sentence : "','" means [MASK].')]

def dump(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8'); tmp.replace(path)

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(2**20),b''): h.update(block)
    return h.hexdigest()

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(6)

class EncoderInput:
    def __init__(self,tokenizer):
        self.tok=tokenizer
        self.parts=[(tokenizer.encode(a,add_special_tokens=False),tokenizer.encode(b,add_special_tokens=False)) for a,b in TEMPLATES]
        self.content_limit=64-max(len(a)+len(b)+2 for a,b in self.parts)
    def content(self,s):
        ids=self.tok.encode(s,add_special_tokens=False)[:self.content_limit]
        # Literal special tokens in corpus must not create a second MASK.
        return [self.tok.unk_token_id if x in self.tok.all_special_ids else x for x in ids]
    def sequence(self,ids,template=None):
        if template is not None:
            a,b=self.parts[template]; ids=a+ids+b
        return [self.tok.cls_token_id]+ids+[self.tok.sep_token_id]
    def batch(self,contents,method,training=True):
        seq=[]
        for c in contents:
            for view in range(2) if training else [0]:
                seq.append(self.sequence(c,view if training else 0) if method.startswith('prompt') else self.sequence(c))
        n=max(map(len,seq)); ids=torch.tensor([s+[0]*(n-len(s)) for s in seq],device='cuda')
        mask=(ids!=0).long()
        if training: ids=ids.reshape(len(contents),2,n); mask=mask.reshape(len(contents),2,n)
        return {'input_ids':ids,'attention_mask':mask}

def official_module(method):
    if method.startswith('prompt'):
        p=ROOT/'vendor/Prompt-BERT/prompt_bert/models.py'
        source=p.read_text(encoding='utf-8')
        assert source.count('def get_delta(template_token, length=50):')==1
        source=source.replace('def get_delta(template_token, length=50):','def get_delta(template_token, length=65):')
        module=type(sys)('promptbert_official_patched')
        exec(compile(source,str(p),'exec'),module.__dict__)
    else:
        p=ROOT/'vendor/SimCSE/simcse/models.py'
        spec=importlib.util.spec_from_file_location('simcse_official_models',p)
        module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module

def create_model(method,inp,seed):
    seed_all(seed)
    cfg=BertConfig.from_pretrained(MODEL)
    cfg._attn_implementation='eager'
    if method=='bert_mean': return BertModel.from_pretrained(MODEL,config=cfg).cuda()
    options=dict(temp=.05,pooler_type='cls',mlp_only_train=True,do_mlm=False,hard_negative_weight=0.0,
                 mask_embedding_sentence_org_mlp=False,mask_embedding_sentence_num_masks=1,
                 mask_embedding_sentence_autoprompt=False,mask_embedding_sentence_delta=method=='promptbert',
                 mask_embedding_sentence_delta_freeze=False,mask_embedding_sentence_delta_no_position=False,
                 mask_embedding_sentence_different_template='template2',mask_embedding_sentence=True,
                 only_embedding_training=False,dot_sim=False,norm_instead_temp=False)
    model=official_module(method).BertForCL.from_pretrained(MODEL,config=cfg,model_args=SimpleNamespace(**options))
    if method.startswith('prompt'):
        model.mask_token_id=inp.tok.mask_token_id; model.pad_token_id=inp.tok.pad_token_id
        model.bs,model.es=inp.parts[0]
        model.mask_embedding_template=inp.sequence([],0)
        model.mask_embedding_template2=inp.sequence([],1)
    return model.cuda()

def prepare_subset():
    out=ROOT/'data/processed'; out.mkdir(parents=True,exist_ok=True)
    raw=ROOT/'data/raw/wiki1m_for_simcse.txt'
    seen=set(); clean=[]; original=[]; empty=duplicates=0
    with open(raw,encoding='utf-8') as f:
        for i,s in enumerate(f):
            s=' '.join(s.split())
            if not s: empty+=1; continue
            if s in seen: duplicates+=1; continue
            seen.add(s); clean.append(s); original.append(i)
    order=np.random.default_rng(42).permutation(len(clean))
    order=order[:100000]
    texts=[clean[i] for i in order]; indices=[original[i] for i in order]
    (out/'train-100000.json').write_text(json.dumps(texts,ensure_ascii=False),encoding='utf-8')
    np.save(out/'original-line-indices.npy',indices)
    dump(out/'manifest.json',dict(raw_lines=i+1,unique_nonempty=len(clean),empty=empty,duplicates=duplicates,
         sampling_seed=42,algorithm='numpy.default_rng(42).permutation; prefix subsets; zero-based original line indices',
         selected=len(texts),raw_sha256=digest(raw),subset_sha256=digest(out/'train-100000.json'),indices_sha256=digest(out/'original-line-indices.npy')))
    print('Prepared fixed subset',len(texts),flush=True)

def load_contents(inp,n):
    texts=json.loads((ROOT/'data/processed/train-100000.json').read_text(encoding='utf-8'))[:n]
    return [inp.content(s) for s in texts]

def train(method,seed,n,batch,benchmark=False):
    inp=EncoderInput(AutoTokenizer.from_pretrained(MODEL)); contents=load_contents(inp,n)
    model=create_model(method,inp,seed); model.train()
    # Official forward does not use BERT's built-in pooler (retained in state).
    groups=[{'params':[p for k,p in model.named_parameters() if p.requires_grad and not ('bias' in k or 'LayerNorm.weight' in k)],'weight_decay':0.0},
            {'params':[p for k,p in model.named_parameters() if p.requires_grad and ('bias' in k or 'LayerNorm.weight' in k)],'weight_decay':0.0}]
    opt=torch.optim.AdamW(groups,lr=3e-5,eps=1e-8,betas=(.9,.999))
    steps=10 if benchmark else math.ceil(n/batch)
    scheduler=get_linear_schedule_with_warmup(opt,0,steps)
    scaler=torch.amp.GradScaler('cuda'); torch.cuda.reset_peak_memory_stats()
    config=dict(method=method,seed=seed,n=n,batch=batch,epochs=1,lr=3e-5,temperature=.05,max_seq_length=64,
        content_limit=inp.content_limit,attention='eager; strict deterministic algorithms',order='fixed sampled order; no epoch reshuffle',precision='fp16 autocast + FP32 optimizer',
        optimizer='AdamW',weight_decay=0.0,adam_eps=1e-8,adam_betas=[.9,.999],scheduler='linear decay; warmup=0',
        max_grad_norm=1.0,gradient_accumulation=1,dropout=.1,templates=TEMPLATES,delta_grad=True,
        evaluation='raw MASK template1, no denoising/no MLP; SimCSE raw CLS',
        model_revision=json.loads((ROOT/'artifacts/sources/assets.json').read_text())['model_revision'],
        subset_sha256=digest(ROOT/'data/processed/train-100000.json'),
        code_sha256=digest(Path(__file__)),official_source_sha256=digest(ROOT/('vendor/Prompt-BERT/prompt_bert/models.py' if method.startswith('prompt') else 'vendor/SimCSE/simcse/models.py')))
    config_hash=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    out=ROOT/'artifacts'/('benchmark' if benchmark else 'runs')/f'{method}-s{seed}'
    out.mkdir(parents=True,exist_ok=True); dump(out/'config.json',dict(**config,config_hash=config_hash,command=sys.argv))
    times=[]; start=time.perf_counter(); losses=[]; skipped=0
    with open(out/'train.jsonl','w',encoding='utf-8') as log:
        for step in range(steps):
            c=contents[(step*batch)%n:min((step*batch)%n+batch,n)]
            if len(c)<2: raise ValueError('Singleton contrastive batch')
            x=inp.batch(c,method); opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); t=time.perf_counter()
            with torch.autocast('cuda',dtype=torch.float16): loss=model(**x).loss
            if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            old_scale=scaler.get_scale(); scaler.step(opt); scaler.update()
            was_skipped=scaler.get_scale()<old_scale
            if not was_skipped: scheduler.step()
            else: skipped+=1
            torch.cuda.synchronize(); seconds=time.perf_counter()-t
            rec=dict(step=step+1,loss=float(loss.detach()),grad_norm=float(grad),lr=opt.param_groups[0]['lr'],
                     seconds=seconds,batch=len(c),negatives=len(c)-1,amp_skipped=was_skipped,scale=scaler.get_scale(),time=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
            log.write(json.dumps(rec)+'\n'); log.flush(); times.append(seconds); losses.append(rec['loss'])
            if step<10 or (step+1)%25==0 or step==steps-1:
                print(f'{method} seed={seed} step={step+1}/{steps} loss={rec["loss"]:.5f} sec={seconds:.3f} batch={len(c)} negatives={len(c)-1}',flush=True)
    meta=dict(config_hash=config_hash,steps=steps,examples=n if not benchmark else sum(min(batch,n-i*batch) for i in range(steps)),
        elapsed_seconds=time.perf_counter()-start,median_step_seconds=statistics.median(times[5:]),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        amp_skipped_steps=skipped,final_loss=losses[-1],completed=True)
    if not benchmark:
        model.save_pretrained(out/'checkpoint'); inp.tok.save_pretrained(out/'checkpoint')
        torch.save(dict(optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),step=steps,
            config_hash=config_hash,python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),out/'training-state.pt')
        meta['checkpoint_sha256']=digest(out/'checkpoint/model.safetensors')
    dump(out/'summary.json',meta); print('COMPLETE',out,flush=True)
    return meta

def benchmark_all():
    results={}; chosen=None
    for b in [32,16,8,4]:
        try:
            for m in ['simcse','promptbert','prompt_no_delta']:
                results[m]=train(m,42,5000,b,True)
                torch.cuda.empty_cache()
            chosen=b; break
        except torch.cuda.OutOfMemoryError:
            dump(ROOT/f'artifacts/benchmark/oom-b{b}.json',{'batch':b,'status':'CUDA OOM; retry all methods at smaller batch'})
            torch.cuda.empty_cache()
    if chosen is None: raise RuntimeError('Even batch 4 cannot fit')
    decision=None
    for repeats in [True,False]:
        for n in [100000,20000,5000]:
            count={'simcse':3 if repeats else 1,'promptbert':3 if repeats else 1,'prompt_no_delta':1}
            seconds=1.5*sum(results[m]['median_step_seconds']*math.ceil(n/chosen)*count[m] for m in results)
            if seconds<=16*3600:
                decision=dict(n=n,batch=chosen,multi_seed=repeats,estimated_training_seconds=seconds,safety_factor=1.5,budget_seconds=16*3600)
                break
        if decision: break
    if decision is None: raise RuntimeError('5000-sample core matrix exceeds budget')
    dump(ROOT/'artifacts/benchmark/decision.json',dict(**decision,benchmarks=results))
    print('RESOURCE DECISION',decision,flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('action',choices=['prepare','benchmark','train']); a.add_argument('--method',default='promptbert',choices=['simcse','promptbert','prompt_no_delta']); a.add_argument('--seed',type=int,default=42); a.add_argument('--n',type=int,default=5000); a.add_argument('--batch',type=int,default=32)
    args=a.parse_args()
    if args.action=='prepare': prepare_subset()
    elif args.action=='benchmark': benchmark_all()
    else: train(args.method,args.seed,args.n,args.batch)
