"""Create the six 768-d segment vectors per track from the original FMA-small MP3s."""
from pathlib import Path
from hashlib import sha256
from math import gcd
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor
import argparse,os,json
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from base_models import checked
from reproduce import read

def samples(row,base,maest):
    key=f"{int(row['track_id']):06d}"
    f=base/key[:3]/(key+'.mp3')
    if not f.exists():f=base/(key+'.mp3')
    b=f.read_bytes()
    if sha256(b).hexdigest()!=row['sha256']:raise ValueError('MP3 hash mismatch '+key)
    with sf.SoundFile(BytesIO(b)) as stream:
        sr=stream.samplerate
        mono=stream.read(30*sr,dtype='float32',always_2d=True).mean(axis=1)
    def resample(rate):
        d=gcd(rate,sr)
        values=resample_poly(mono,rate//d,sr//d) if sr!=rate else mono
        return np.asarray(values[:30*rate],dtype=np.float32)
    pcm=resample(24000)
    if sha256(pcm.tobytes()).hexdigest()!=row['pcm_sha256']:raise ValueError('Decoded PCM hash mismatch '+key+' (check libsndfile, SciPy and NumPy versions)')
    if not maest:return pcm
    x=resample(16000)
    pad=480000-len(x)
    if not 0<=pad<=1600:raise ValueError('Unexpected recording length for '+key)
    return np.pad(x,(0,pad)).reshape(6,80000)

def mert(audio,model,processor):
    parts=[audio[i*120000:(i+1)*120000] for i in range(6)]
    z=processor(parts,sampling_rate=24000,padding='max_length',max_length=120000,return_attention_mask=True,return_tensors='pt').to('cuda')
    output=model(**z,output_hidden_states=True,return_dict=True)
    states=output.hidden_states
    if len(states)!=13:raise ValueError('Unexpected MERT depth')
    valid=model._get_feature_vector_attention_mask(states[-1].shape[1],z.attention_mask)
    h=(states[6]*valid.unsqueeze(-1)).sum(dim=1)/valid.sum(dim=1,keepdim=True)
    return h.float().cpu().numpy()

@torch.inference_mode()
def extract(a,enc,rows):
    # Match each study's feature-extraction kernels. MERT used cuDNN TF32 convolutions.
    torch.backends.cudnn.allow_tf32=(enc=='MERT')
    torch.use_deterministic_algorithms(enc=='MERT',warn_only=True)
    folder=checked(a.models,enc)
    if enc=='MERT':
        from transformers import AutoModel,Wav2Vec2FeatureExtractor
        # The exact local modeling_MERT.py and configuration_MERT.py are hash checked above.
        model=AutoModel.from_pretrained(str(folder),local_files_only=True,trust_remote_code=True)
        processor=Wav2Vec2FeatureExtractor.from_pretrained(str(folder),local_files_only=True)
    else:
        from maest import MAEST
        model=MAEST(folder)
    model=model.eval().requires_grad_(False).cuda()
    x=np.empty((len(rows),6,768),dtype=np.float32)
    with ThreadPoolExecutor(max_workers=4) as pool,torch.autocast('cuda',enabled=False):
        for i in range(0,len(rows),8):
            sub=rows[i:i+8]
            clips=list(pool.map(lambda r:samples(r,a.audio,enc=='MAEST'),sub))
            if enc=='MAEST':
                feat=model(torch.from_numpy(np.concatenate(clips)).cuda()).cpu().numpy()
                # Train-derived RMS matching scalar. No test data are used to estimate it.
                x[i:i+len(sub)]=feat.reshape(len(sub),6,2304)[:,:,1536:]*np.float32(0.13233102078427114)
            else:
                for j,clip in enumerate(clips):x[i+j]=mert(clip,model,processor)
            if i%80==0:print(enc,i+len(sub),'/',len(rows),flush=True)
    if not np.isfinite(x).all():raise ValueError('Invalid audio embeddings')
    dst=a.out/f'{enc}_{a.split}.npz'
    np.savez(dst,ids=np.array([int(r['track_id']) for r in rows]),x=x)
    print('Saved',dst,x.shape,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--models',type=Path,default=Path('models'))
    p.add_argument('--audio',type=Path,required=True,help='FMA-small root containing 000/000002.mp3 etc.')
    p.add_argument('--out',type=Path,default=Path('features'))
    p.add_argument('--split',choices=['training','validation','test'],default='test')
    p.add_argument('--encoders',nargs='+',choices=['MERT','MAEST'],default=['MAEST','MERT'])
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    # The per-encoder cuDNN flags are set inside extract().
    torch.backends.cudnn.benchmark=False
    rows=[r for r in read('split') if r['split']==a.split]
    for enc in a.encoders:extract(a,enc,rows)
