"""Recreate the 32-dimensional comparison, including the numbers-as-text baseline, on 800 test recordings."""
import argparse,csv
from pathlib import Path
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
from statistics import mean
from replay import np,torch,restore,checked,digest,HERE,score,SEEDS,read
from heads import QwenMusicHead, GENRES
from torch import nn
from extract import samples

def compress(raw,params):
    projected=(raw.astype(np.float64)-params['pca_mean']) @ params['pca_components'].T
    scaled=(projected-params['scaled_mean'])/params['scaled_std']
    x=np.round(np.clip(scaled,-4,4),decimals=1).astype(np.float32)
    x[x==0]=0
    return x

@torch.inference_mode()
def prepare(a,rows):
    from transformers import AutoModel,Wav2Vec2FeatureExtractor
    folder=checked(a.models,'MERT')
    model=AutoModel.from_pretrained(str(folder),local_files_only=True,trust_remote_code=True).requires_grad_(False).eval().cuda()
    processor=Wav2Vec2FeatureExtractor.from_pretrained(str(folder),local_files_only=True)
    raw=np.empty((len(rows),6,768),dtype=np.float32)
    torch.backends.cudnn.allow_tf32=True
    with ThreadPoolExecutor(max_workers=4) as pool:
        for j in range(0,len(rows),8):
            batch=pool.map(lambda r:samples(r,a.audio,False),rows[j:j+8])
            for k,x in enumerate(batch):
                parts=[x[i*120000:(i+1)*120000] for i in range(6)]
                z=processor(parts,sampling_rate=24000,padding='max_length',max_length=120000,return_attention_mask=True,return_tensors='pt').to('cuda')
                h=model(**z,return_dict=True).last_hidden_state
                valid=model._get_feature_vector_attention_mask(h.shape[1],z.attention_mask)
                raw[j+k]=((h*valid.unsqueeze(-1)).sum(dim=1)/valid.sum(dim=1,keepdim=True)).float().cpu().numpy()
            if j%160==0:print('Original MERT features',j+8,'/',len(rows),flush=True)
    with np.load(HERE/'data/transform.npz',allow_pickle=False) as params:
        values=compress(raw,params)
        print('Compressed feature digest',sha256(values.tobytes()).hexdigest(),'expected',str(params['expected_sha256']),flush=True)
    a.cache.parent.mkdir(parents=True,exist_ok=True)
    np.savez(a.cache,x=values,ids=np.array([r['track_id'] for r in rows]))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--models',type=Path,default=Path('models'))
    p.add_argument('--audio',type=Path)
    p.add_argument('--cache',type=Path,default=Path('features/MERT32_test.npz'))
    p.add_argument('--output',type=Path,default=Path('replayed_original.csv'))
    a=p.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True,warn_only=True)
    rows=[r for r in read('split') if r['split']=='test']
    if a.audio:prepare(a,rows)
    with np.load(a.cache,allow_pickle=False) as f,np.load(HERE/'data/transform.npz',allow_pickle=False) as ref:
        assert len(rows)==800 and f['ids'].tolist()==[r['track_id'] for r in rows]
        assert sha256(f['x'].tobytes()).hexdigest()==str(ref['expected_sha256']),'Compressed features differ. Check encoder precision and package versions.'
        x=torch.from_numpy(f['x'])
    expected={row['track_id']:row for row in read('original_test')}
    out=[{'track_id':r['track_id'],'true_genre':r['genre']} for r in rows]
    y=[int(r['label']) for r in rows]
    qwen=checked(a.models,'Qwen')
    with (HERE/'weights/manifest.csv').open(encoding='utf8') as f:
        hashes={r['file']:r['sha256'] for r in csv.DictReader(f)}
    errors=total=0
    for arm in 'ABCD':
        if arm=='A':net=nn.Sequential(nn.Flatten(),nn.Linear(192,256),nn.GELU(),nn.Linear(256,8))
        else:net=QwenMusicHead(arm,str(qwen),torch.bfloat16,17)
        net.cuda().eval()
        tokens=net.make_numeric_tokens(x) if arm=='B' else None
        results=[]
        for s in ([17] if arm=='B' else SEEDS):
            key=f'{arm}_{s}'
            file=HERE/'weights'/('MERT32_'+key+'.pt')
            assert digest(file)==hashes[file.name]
            restore(net,file)
            pred=[]
            with torch.inference_mode():
                for j,b in enumerate(x.split(8)):
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        logits=net(b.cuda(),tokens[8*j:8*j+8]) if tokens else net(b.cuda())
                    assert torch.isfinite(logits).all()
                    pred.extend(logits.float().argmax(-1).cpu().tolist())
            for row,v in zip(out,pred):
                row[key]=GENRES[v]
                errors+=int(row[key]!=expected[row['track_id']][key])
                total+=1
            results.append(score(y,pred)[0])
            print(key,'test F1',round(results[-1],5),'correct',sum(a==b for a,b in zip(y,pred)),flush=True)
        print('Average',arm,round(mean(results),4),flush=True)
        del net
        torch.cuda.empty_cache()
    a.output.parent.mkdir(exist_ok=True,parents=True)
    with a.output.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=out[0]);writer.writeheader();writer.writerows(out)
    print(total-errors,'/',total,'identical predictions.')
    if errors:raise SystemExit('One or more predictions differ from the original run.')
if __name__=='__main__':main()
