"""Replay the 30 matched-input systems on FMA. All weights loaded locally."""
from pathlib import Path
from statistics import mean
import os,csv,argparse
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import numpy as np
import torch
from heads import SegmentPool,QwenMusicHead
from base_models import checked,digest,HERE
from reproduce import read,score,SEEDS
HEADS=['E5b','C2','D2']
ENCODERS=['MERT','MAEST']
BUDGET={'E5b':123710,'C2':126279,'D2':123649}

def inputs(folder,enc,split):
    rows=[r for r in read('split') if r['split']==split]
    with np.load(folder/f'{enc}_{split}.npz',allow_pickle=False) as f:
        ids=f['ids'].tolist()
        x=f['x']
    assert ids==[int(r['track_id']) for r in rows] and x.dtype==np.float32 and x.shape==(len(rows),6,768) and np.isfinite(x).all()
    y=torch.tensor([int(r['label']) for r in rows],dtype=torch.long)
    return ids,torch.from_numpy(x),y

def build(head,qwen,seed):
    if head=='E5b':net=SegmentPool('E5b')
    else:net=QwenMusicHead(head[0],str(qwen),torch.bfloat16,seed,feature_dim=768,adapter_dim=71 if head=='C2' else 35)
    assert sum(p.numel() for p in net.parameters() if p.requires_grad)==BUDGET[head]
    return net.cuda()

def restore(net,path):
    obj=torch.load(path,map_location='cpu',weights_only=True)
    trainable={k:p for k,p in net.named_parameters() if p.requires_grad}
    params=obj['state_dict']
    assert trainable.keys()==params.keys()
    with torch.no_grad():
        for key,p in trainable.items():
            assert params[key].shape==p.shape and params[key].dtype==p.dtype and torch.isfinite(params[key]).all()
            p.copy_(params[key])

@torch.inference_mode()
def predict(net,x):
    net.eval()
    p=[]
    for group in x.split(8):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            scores=net(group.cuda()).float()
        if not torch.isfinite(scores).all():raise ValueError('Nonfinite logits')
        p.extend(scores.argmax(-1).cpu().tolist())
    return p

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--models',type=Path,default=Path('models'))
    p.add_argument('--features',type=Path,default=Path('features'))
    p.add_argument('--heads',nargs='+',choices=HEADS,default=HEADS)
    p.add_argument('--encoders',nargs='+',choices=ENCODERS,default=ENCODERS)
    p.add_argument('--split',choices=['test','validation'],default='test')
    p.add_argument('--output',type=Path,default=Path('replayed.csv'))
    a=p.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True,warn_only=True)
    assert torch.cuda.is_bf16_supported()
    qwen=checked(a.models,'Qwen') if set(a.heads)-{'E5b'} else None
    predictions=read(a.split)
    table={int(row['track_id']):dict(track_id=row['track_id'],label=row['label']) for row in predictions}
    ref={int(r['track_id']):r for r in predictions}
    with (HERE/'weights/manifest.csv').open(encoding='utf8') as f:
        manifest={row['file']:row['sha256'] for row in csv.DictReader(f)}
    total=errors=0
    for h in a.heads:
        model=build(h,qwen,SEEDS[0])
        for e in a.encoders:
            ids,x,truth=inputs(a.features,e,a.split)
            assert all(int(ref[key]['label'])==int(y) for key,y in zip(ids,truth))
            scores=[]
            for s in SEEDS:
                key=f'{e}_{h}_{s}'
                file=HERE/'weights'/(key+'.pt')
                assert digest(file)==manifest[file.name]
                restore(model,file)
                result=predict(model,x)
                f1=score(truth.tolist(),result)[0]
                scores.append(f1)
                mismatch=sum(int(ref[i][key])!=k for i,k in zip(ids,result))
                total+=len(ids)
                errors+=mismatch
                for i,k in zip(ids,result):table[i][key]=k
                print(key,'macro-F1',round(f1,4),'different predictions',mismatch,flush=True)
            print(e,h,'mean',round(mean(scores),4),flush=True)
        del model
        torch.cuda.empty_cache()
    a.output.parent.mkdir(exist_ok=True,parents=True)
    with a.output.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(next(iter(table.values()))))
        w.writeheader()
        w.writerows(table.values())
    print(total-errors,'/',total,'identical predictions',flush=True)
    if errors:raise SystemExit('One or more predictions differ. Compare the exported CSV, hardware and library revisions.')

if __name__=='__main__':main()
