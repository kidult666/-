"""Tests are real assertions; exit nonzero rather than emit a success placeholder."""
import ast, json, logging, math, sys
from types import SimpleNamespace
import numpy as np
import torch
from scipy.stats import pearsonr,spearmanr
from transformers import AutoTokenizer, BertConfig
from experiment import ROOT,MODEL,EncoderInput,official_module,create_model,digest,dump,seed_all
from evaluate import datasets,SUBTASKS

def main():
    passed=[]
    def ok(name): passed.append(name); print('PASS',name,flush=True)
    inp=EncoderInput(AutoTokenizer.from_pretrained(MODEL))
    assert inp.content_limit==54
    content=[inp.content('A man is not running.'),inp.content('Two dogs play on the grass.'),inp.content('A short example.')]
    batch=inp.batch(content,'promptbert')
    assert batch['input_ids'].shape[0:2]==(3,2)
    assert (batch['input_ids']==inp.tok.mask_token_id).sum(-1).eq(1).all()
    assert batch['input_ids'].shape[-1]<=64
    assert inp.tok.mask_token_id not in inp.content('text [MASK] text')
    ok('Input shapes, common 54-token content cap, exactly one template MASK; literal special-token sanitization')
    seed_all(42)
    config=BertConfig(vocab_size=30522,hidden_size=24,num_hidden_layers=2,num_attention_heads=4,intermediate_size=32,hidden_dropout_prob=0,attention_probs_dropout_prob=0)
    config._attn_implementation='eager'
    args=SimpleNamespace(mask_embedding_sentence_org_mlp=False,mask_embedding_sentence_num_masks=1,temp=.05,
        mask_embedding_sentence_delta=True,mask_embedding_sentence_delta_freeze=False,
        mask_embedding_sentence_delta_no_position=False,mask_embedding_sentence_autoprompt=False,
        mask_embedding_sentence_different_template='template2',mask_embedding_sentence=True,
        dot_sim=False,norm_instead_temp=False,only_embedding_training=False)
    m=official_module('promptbert').BertForCL(config,model_args=args).cuda()
    m.bs,m.es=inp.parts[0]; m.mask_token_id=103
    m.mask_embedding_template=inp.sequence([],0); m.mask_embedding_template2=inp.sequence([],1)
    calls=[]
    def hook(module,inputs,output):
        output.last_hidden_state.retain_grad(); calls.append(output.last_hidden_state)
    handle=m.bert.register_forward_hook(hook)
    out=m(**batch); out.loss.backward(); handle.remove()
    assert len(calls)==3 and calls[0].shape[0]==65 and calls[1].shape[0]==65
    assert all(z.grad is not None and torch.isfinite(z.grad).all() and float(z.grad.abs().sum())>0 for z in calls)
    assert out.logits.shape==(3,3)
    reference=torch.nn.functional.cross_entropy(out.logits,torch.arange(3,device='cuda'))
    assert torch.allclose(out.loss,reference)
    ok('Official PromptBERT forward: two differentiable position-shifted delta branches, main branch, [B,B] logits, diagonal CE')
    prefix,suffix=inp.parts[0]; length=len(content[0]); empty=inp.sequence([],0)
    positions=np.arange(len(empty)); positions[len(prefix)+1:]+=length
    assert positions[len(prefix)+1]==len(prefix)+1+length
    assert positions[-1]==len(inp.sequence(content[0],0))-1
    ok('Template suffix position IDs align exactly with corresponding full sentence positions')
    y=np.array([0,1,2,3]); x=np.array([3,2,1,0])
    assert spearmanr(x,y).statistic==-1 and abs(pearsonr(x,y).statistic+1)<1e-12
    a=torch.tensor([[1.,0.],[0.,1.]]); assert torch.equal(a@a.T,torch.eye(2))
    ok('Hand-checkable cosine and Spearman/Pearson examples')
    if '--mechanism-only' in sys.argv:
        dump(ROOT/'artifacts/mechanism-smoke.json',dict(status='passed',checks=passed,scope='mechanism tests only; not full matrix verification'))
        return
    sim=create_model('simcse',inp,42).cpu()
    prompt=create_model('promptbert',inp,42).cpu()
    from safetensors import safe_open
    with safe_open(MODEL/'model.safetensors',framework='pt') as weights:
        for k,v in sim.bert.state_dict().items():
            assert torch.equal(v,prompt.bert.state_dict()[k]),k
            upstream='bert.'+k
            if upstream not in weights.keys():
                upstream=upstream.replace('LayerNorm.weight','LayerNorm.gamma').replace('LayerNorm.bias','LayerNorm.beta')
            assert torch.equal(v,weights.get_tensor(upstream)),upstream
    assert all(torch.equal(v,prompt.mlp.state_dict()[k]) for k,v in sim.mlp.state_dict().items())
    del sim,prompt
    torch.cuda.empty_cache()
    ok('Actual pretrained encoder weights match source tensors exactly across methods; same-seed newly initialized MLPs match')
    assets=json.loads((ROOT/'artifacts/sources/assets.json').read_text())
    for r in assets['files']: assert digest(ROOT/r['path'])==r['sha256'],r['path']
    ok('Every downloaded asset matches recorded SHA256')
    manifest=json.loads((ROOT/'data/processed/manifest.json').read_text())
    assert digest(ROOT/'data/processed/train-100000.json')==manifest['subset_sha256']
    assert digest(ROOT/'data/processed/original-line-indices.npy')==manifest['indices_sha256']
    d=datasets(); counts=json.loads((ROOT/'data/processed/eval-manifest.json').read_text())
    assert {k:len(v) for k,v in d.items()}==counts
    ok('Fixed subset and original line indices hashes; all labelled split counts')
    # Execute the upstream aggregation METHOD unchanged, with measured saved cosines
    # as its similarity callback. This verifies all-vs-subtask/weighted aggregation.
    source=ROOT/'vendor/Prompt-BERT/SentEval/senteval/sts.py'
    tree=ast.parse(source.read_text(encoding='utf-8'))
    cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='STSEval')
    run=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='run')
    module=ast.Module(body=[run],type_ignores=[]); ast.fix_missing_locations(module)
    ns=dict(np=np,logging=logging,spearmanr=spearmanr,pearsonr=pearsonr)
    exec(compile(module,str(source),'exec'),ns)
    paths=sorted((ROOT/'artifacts/results').glob('*/metrics.json'))
    for p in paths:
        metrics=json.loads(p.read_text()); pred=[json.loads(s) for s in (p.parent/'predictions.jsonl').read_text(encoding='utf-8').splitlines()]
        assert metrics['repeat_max_absolute_error']<1e-6
        for t,subs in SUBTASKS.items():
            rows=[r for r in pred if r['task']==t]; lookup={}; pair={}
            def number(s):
                key=' '.join(s) if isinstance(s,list) else s
                if key not in lookup: lookup[key]=len(lookup)
                return lookup[key]
            for r in rows: pair[(number(r['a']),number(r['b']))]=r['cosine']
            state=SimpleNamespace(datasets=subs,data={s:([r['a'].split() for r in rows if r['subtask']==s],
                [r['b'].split() for r in rows if r['subtask']==s],[r['gold'] for r in rows if r['subtask']==s]) for s in subs},
                similarity=lambda a,b:pair[(int(a[0]),int(b[0]))])
            result=ns['run'](state,SimpleNamespace(batch_size=64),lambda params,b:np.array([[number(s)] for s in b]))
            assert abs(result['all']['spearman']['all']*100-metrics['tasks'][t]['spearman'])<1e-10
    ok('All models: repeated FP32 evaluation <1e-6; STS12-16 aggregation matches executed upstream SentEval.run <1e-10')
    configs=[]
    for p in sorted((ROOT/'artifacts/runs').glob('*/summary.json')):
        s=json.loads(p.read_text()); c=json.loads((p.parent/'config.json').read_text(encoding='utf-8')); configs.append(c)
        assert s['config_hash']==c['config_hash'] and s['completed']
        assert digest(p.parent/'checkpoint/model.safetensors')==s['checkpoint_sha256']
        log=[json.loads(x) for x in (p.parent/'train.jsonl').read_text().splitlines()]
        assert len(log)==math.ceil(c['n']/c['batch'])==s['steps']
        assert sum(r['batch'] for r in log)==c['n']
        assert all(np.isfinite(r['loss']) and r['batch']>=2 for r in log)
        assert (p.parent/'training-state.pt').exists()
    for key in ['n','batch','epochs','lr','temperature','max_seq_length','content_limit','subset_sha256','model_revision']:
        assert len({json.dumps(c[key]) for c in configs})==1,key
    assert len(configs)==7
    ok('Seven complete runs: common initialization revision/data/order/hyperparameters, one full epoch, final checkpoint hashes and training states')
    dump(ROOT/'artifacts/verification.json',dict(status='passed',checks=passed,count=len(passed),numeric_tolerance=1e-6,
         caveat='Determinism on same pinned software/hardware; cross-version bitwise identity is not guaranteed. Tiny-model gradient test is not an accuracy experiment.'))

if __name__=='__main__': main()
