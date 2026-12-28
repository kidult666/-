"""Obtain pinned upstream source locally; do not overwrite existing modified repos."""
import subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REPOS=[('Prompt-BERT','https://github.com/kongds/Prompt-BERT.git','690ba6ef3a1d954c24d9a992ff8e339816866a05'),
       ('SimCSE','https://github.com/princeton-nlp/SimCSE.git','102d4506f1c7b516948698c392954756e6269492')]
for name,url,commit in REPOS:
    p=ROOT/'vendor'/name
    if not p.exists():
        p.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run(['git','clone','--no-checkout',url,str(p)],check=True)
        subprocess.run(['git','-C',str(p),'checkout',commit],check=True)
    actual=subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True).strip()
    if actual!=commit: raise RuntimeError(f'{name}: expected {commit}, found {actual}; refusing overwrite')
    if subprocess.check_output(['git','-C',str(p),'status','--porcelain'],text=True).strip():
        raise RuntimeError(f'{name}: local modifications detected')
    print(name,actual,'verified')
