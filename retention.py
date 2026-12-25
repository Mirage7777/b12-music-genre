"""Inference only. Frozen Qwen on four-choice AI2 ARC-Easy test questions.
Use output of prepare_arc.py. No audio injection. Report prefix effects separately from bypass.
"""
import argparse, csv, hashlib, json, time
from pathlib import Path
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
P=argparse.ArgumentParser()
for k in ['questions','out']: P.add_argument('--'+k,type=Path,required=True)
P.add_argument('--models',type=Path,default=Path('models'))
P.add_argument('--batch',type=int,default=32)
a=P.parse_args()
start=time.perf_counter()
a.out.mkdir(parents=True,exist_ok=True)
questions=json.loads(a.questions.read_text('utf-8'))
assert len(questions)==2268
from base_models import checked,HERE,digest
model=checked(a.models,'Qwen')
with (HERE/'weights'/'manifest.csv').open(encoding='utf8') as f:
    manifest={row['file']:row['sha256'] for row in csv.DictReader(f)}
SEEDS=(17,42,73,101,137)
task=[('base',None)]
def ck(name):
    path=HERE/'weights'/name
    assert digest(path)==manifest[name]
    return torch.load(path,map_location='cpu',weights_only=True)['state_dict']['task_prompt']
for enc in ['MAEST','MERT']:
    for head in ['D2','C2']:
        for seed in SEEDS:
            path=f'{enc}_{head}_{seed}.pt'
            task.append((f'{enc}_{head}_{seed}',ck(path)))
task.append(('B_17',ck('MERT32_B_17.pt')))
for seed in SEEDS:
    task.append((f'init_{seed}',torch.randn(8,896,generator=torch.Generator().manual_seed(seed))*0.02))
task.append(('bypass',None))
assert all(t is None or (t.shape==(8,896) and t.isfinite().all()) for k,t in task)
tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
def make(q):
    prompt=q['question']+'\n'+'\n'.join(f'{l}. {ans}' for l,ans in zip('ABCD',q['choices']['text']))+'\nAnswer with only the letter of the correct option.'
    chat=tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True)
    return tok.encode(chat,add_special_tokens=False)
seq=list(map(make,questions))
choice_ids=[tok.encode(c,add_special_tokens=False) for c in 'ABCD']
assert all(len(x)==1 for x in choice_ids)
order=sorted(range(len(seq)),key=lambda j:len(seq[j]))
print('N',len(seq),'tokens',sum(map(len,seq)),max(map(len,seq)),flush=True)
llm=AutoModelForCausalLM.from_pretrained(model,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').requires_grad_(False).eval().to('cuda')
readout=llm.get_output_embeddings().weight[[t[0] for t in choice_ids]].contiguous()
assert llm.get_output_embeddings().bias is None
states={k:(hashlib.sha256(t.numpy().tobytes()).hexdigest() if t is not None else None) for k,t in task}
metadata=dict(questions=len(seq),batch=a.batch,choice_ids=choice_ids,torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),prefixes=states)
(a.out/'plan.json').write_text(json.dumps(metadata,indent=2))
pred={'id':[q['id'] for q in questions], 'label':[q['answerKey'] for q in questions]}
@torch.inference_mode()
def classify(t):
    # Right padding comes strictly after each scored query. A causal mask suffices.
    if t is not None: t=t.to(device='cuda',dtype=torch.bfloat16)
    result=['']*len(seq)
    for first in range(0,len(order),a.batch):
        js=order[first:first+a.batch]
        L=len(seq[js[-1]])
        ids=torch.tensor([seq[j]+[tok.pad_token_id]*(L-len(seq[j])) for j in js],dtype=torch.long,device='cuda')
        x=llm.get_input_embeddings()(ids)
        if t is not None:x=torch.cat([t.unsqueeze(0).expand(len(js),-1,-1),x],1)
        last=torch.tensor([len(seq[j])-1+(8 if t is not None else 0) for j in js],device='cuda')
        h=llm.model(inputs_embeds=x,use_cache=False,return_dict=True).last_hidden_state
        logits=torch.nn.functional.linear(h[torch.arange(len(js),device='cuda'),last],readout)
        if not torch.isfinite(logits).all():raise FloatingPointError('logits')
        for j,c in zip(js,logits.argmax(-1).tolist()):result[j]='ABCD'[c]
    return result
for k,t in task:
    old=time.perf_counter()
    pred[k]=classify(t)
    assert all(pred[k])
    print(k,sum(x==y for x,y in zip(pred[k],pred['label'])),sum(x!=y for x,y in zip(pred[k],pred['base'])),round(time.perf_counter()-old,2),round(time.perf_counter()-start,2),flush=True)
    with open(a.out/'predictions.csv','w',encoding='utf8',newline='') as f:
        w=csv.writer(f);w.writerow(pred.keys());w.writerows(zip(*pred.values()))
assert pred['bypass']==pred['base']
metadata.update(elapsed_s=time.perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
(a.out/'verified.json').write_text(json.dumps(metadata,indent=2))
