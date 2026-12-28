"""Download official-route assets; preserve hashes and revisions. Run in promptbert env."""
import hashlib, json, tarfile, time
from pathlib import Path
import requests
from huggingface_hub import HfApi, snapshot_download
ROOT = Path(__file__).resolve().parents[1]

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(2**20), b''): h.update(b)
    return h.hexdigest()

def download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists(): return
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=(30, 120)) as r:
                r.raise_for_status()
                with open(str(path)+'.part', 'wb') as f:
                    for block in r.iter_content(2**20): f.write(block)
            Path(str(path)+'.part').replace(path)
            return
        except Exception:
            if attempt == 3: raise
            time.sleep(3)

def main():
    out = ROOT/'artifacts/sources'; out.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    model_id = 'google-bert/bert-base-uncased'
    revision = api.model_info(model_id).sha
    print('BERT revision:', revision, flush=True)
    snapshot_download(model_id, revision=revision, local_dir=ROOT/'models/bert-base-uncased',
                      allow_patterns=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','vocab.txt','README.md','LICENSE'])
    ds = 'princeton-nlp/datasets-for-simcse'
    dsrev = api.dataset_info(ds).sha
    records = {'access_time':time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'model_id':model_id,
               'model_revision':revision, 'data_revision':dsrev, 'files':[]}
    for name in ['wiki1m_for_simcse.txt','senteval.tar']:
        url=f'https://huggingface.co/datasets/{ds}/resolve/{dsrev}/{name}'
        path=ROOT/'data/raw'/name
        print('Downloading', name, flush=True)
        download(url,path)
        records['files'].append({'url':url,'path':str(path.relative_to(ROOT)),'bytes':path.stat().st_size,'sha256':sha(path)})
    target=ROOT/'data/senteval'; target.mkdir(parents=True,exist_ok=True)
    with tarfile.open(ROOT/'data/raw/senteval.tar') as tf:
        # Avoid archive path traversal and links.
        for m in tf.getmembers():
            if not (target/m.name).resolve().is_relative_to(target.resolve()) or m.issym() or m.islnk():
                raise ValueError('Unsafe tar entry: '+m.name)
        tf.extractall(target, filter='data')
    for p in (ROOT/'models/bert-base-uncased').glob('*'):
        if p.is_file(): records['files'].append({'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sha(p)})
    (out/'assets.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    print('Assets ready:', out/'assets.json',flush=True)

if __name__=='__main__': main()
