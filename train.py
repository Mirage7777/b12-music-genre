"""Fit one matched-input head, using only the training and validation splits.
This portable entry point omits the orchestration, job resumption and experiment locks.
"""
from pathlib import Path
import argparse
from replay import HEADS,ENCODERS,inputs,build,predict,checked,score,SEEDS,np,torch
from torch.nn import functional as F

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--models',type=Path,default=Path('models'))
    p.add_argument('--features',type=Path,default=Path('features'))
    p.add_argument('--out',type=Path,default=Path('refitted'))
    p.add_argument('--encoder',choices=ENCODERS,required=True)
    p.add_argument('--head',choices=HEADS,required=True)
    p.add_argument('--seed',type=int,choices=SEEDS,default=17)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    dest=a.out/f'{a.encoder}_{a.head}_{a.seed}.pt'
    if dest.exists():raise FileExistsError('Use a fresh --out directory to protect prior checkpoints.')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True,warn_only=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    assert torch.cuda.is_bf16_supported()
    qwen=checked(a.models,'Qwen') if a.head!='E5b' else None
    net=build(a.head,qwen,a.seed)
    train,x,y=inputs(a.features,a.encoder,'training')
    val,xv,yv=inputs(a.features,a.encoder,'validation')
    assert len(train)==6385 and len(val)==800 and not set(train)&set(val)
    params={k:t for k,t in net.named_parameters() if t.requires_grad}
    groups=[(k,[p for n,p in params.items() if (n=='task_prompt')==k]) for k in (False,True)]
    opt=torch.optim.AdamW([{'params':ps,'lr':.001 if task else .0003} for task,ps in groups if ps],weight_decay=.01)
    best,best_epoch=-1,0
    for epoch in range(1,11):
        generator=torch.Generator().manual_seed(a.seed+epoch-1)
        order=torch.randperm(len(train),generator=generator)
        net.train()
        if a.head!='E5b':net.decoder.eval()
        for group in order.split(32):
            opt.zero_grad(set_to_none=True)
            for indices in group.split(8):
                with torch.autocast('cuda',dtype=torch.bfloat16):scores=net(x[indices].cuda()).float()
                loss=F.cross_entropy(scores,y[indices].cuda(),reduction='sum')
                (loss/len(group)).backward()
            torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True)
            opt.step()
        f=score(yv.tolist(),predict(net,xv))[0]
        if f>best:
            best,best_epoch=f,epoch
            torch.save(dict(seed=a.seed,epoch=epoch,state_dict={k:t.detach().cpu() for k,t in params.items()}),dest)
        print('epoch',epoch,'validation F1',round(f,5),'best epoch',best_epoch,flush=True)
        if epoch-best_epoch>=3:break
if __name__=='__main__':main()
