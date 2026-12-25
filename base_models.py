"""Download only on explicit invocation. Verify the exact frozen model files before use."""
from pathlib import Path
from hashlib import sha256
import argparse, json
HERE=Path(__file__).resolve().parent
MODELS=json.loads((HERE/'model_files.json').read_text(encoding='utf8'))
ALIAS={'MAEST':'discogs-maest-5s-pw-129e','MERT':'MERT-v1-95M','Qwen':'Qwen2.5-0.5B-Instruct'}

def digest(file):
    h=sha256()
    with open(file,'rb') as src:
        for b in iter(lambda:src.read(2**20),b''):h.update(b)
    return h.hexdigest()

def checked(path,name):
    identifier=ALIAS[name]
    folder=Path(path)/identifier
    for f,expected in MODELS[identifier]['files'].items():
        if digest(folder/f)!=expected:raise ValueError(f'Unexpected file {identifier}/{f}')
    return folder

if __name__=='__main__':
    from huggingface_hub import snapshot_download
    p=argparse.ArgumentParser()
    p.add_argument('--models',type=Path,default=Path('models'))
    p.add_argument('--only',nargs='+',choices=list(ALIAS),default=list(ALIAS))
    a=p.parse_args()
    for name in a.only:
        ident=ALIAS[name]
        s=MODELS[ident]
        snapshot_download(repo_id=s['repo'],revision=s['revision'],allow_patterns=list(s['files']),local_dir=a.models/ident)
        print('Verified',checked(a.models,name))
