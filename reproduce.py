"""Rebuild the paper's comparisons from per-track records with the Python standard library.
Run python reproduce.py [--bootstrap] from any directory. The optional interval check needs NumPy.
"""
from pathlib import Path
from collections import Counter,defaultdict
from statistics import mean,stdev
import argparse,csv,hashlib,json
D=Path(__file__).resolve().parent/'data'
SEEDS=[17,42,73,101,137]
G=['Electronic','Experimental','Folk','Hip-Hop','Instrumental','International','Pop','Rock']
def read(n):
    with (D/(n+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def score(y,p,classes=range(8)):
    assert len(y)==len(p) and len(y)
    support=Counter(y); counts=Counter(p)
    true=Counter(t for t,r in zip(y,p) if t==r)
    fs=[200*true[c]/max(1,support[c]+counts[c]) for c in classes]
    return (mean(fs),100*sum(true.values())/len(y),fs)
def by_seed(rows,head,y='label',classes=range(8),seeds=SEEDS):
    target=[int(r[y]) for r in rows]
    trials=[score(target,[int(r[f'{head}_{s}']) for r in rows],classes) for s in seeds]
    f1,acc,fg=zip(*trials)
    return dict(f1=mean(f1),acc=mean(acc),sd=stdev(f1) if len(f1)>1 else 0,genres=list(map(mean,zip(*fg))),seeds=list(f1))
def paired(rows,enc):
    pos,neg=Counter(),Counter()
    for r in rows:
        for s in SEEDS:
            a=r[f'{enc}_E5b_{s}']==r['label']
            b=r[f'{enc}_D2_{s}']==r['label']
            if a!=b:(pos if b else neg).update([r['artist_id']])
    diff={r['artist_id']:(pos[r['artist_id']]-neg[r['artist_id']])/5 for r in rows}
    return dict(fixed=sum(pos.values())/5,lost=sum(neg.values())/5,net=sum(diff.values()),artist_wins=sum(d>0 for d in diff.values()),artist_losses=sum(d<0 for d in diff.values()),max_gain=max(diff.values()),max_loss=min(diff.values()))
def checks():
    splits=read('split')
    sample={s:[r for r in splits if r['split']==s] for s in ('training','validation','test')}
    assert [len(t) for t in sample.values()]==[6385,800,800]
    assert [len({r['artist_id'] for r in t}) for t in sample.values()]==[1886,219,202]
    for field in ('track_id','artist_id','sha256','pcm_sha256'):
        train,val,test=[{r[field] for r in group} for group in sample.values()]
        assert not (train&val or train&test or test&val)
    assert [sum(int(r[k]) for r in sample['training']) for k in ('subset10','subset30')]==[640,1920]
    assert not any(r['subset10']=='1' and r['subset30']=='0' for r in splits)
    print('No overlapping track IDs, artists, audio file hashes or PCM hashes across splits.')
    summary={}
    rows=read('test')
    vrows=read('validation')
    for split,rs in [('test',rows),('validation',vrows)]:
        fields=('track_id','artist_id','label','genre')
        assert {tuple(r[k] for k in fields) for r in rs}=={tuple(r[k] for k in fields) for r in sample[split]}
        assert len(rs)==800 and Counter(r['genre'] for r in rs)==Counter({k:100 for k in G})
    unique=[r for r in rows if r['keep_unique']=='1']
    assert len(unique)==797
    previous=read("mean_test")
    assert {e['track_id']:e['true_genre'] for e in previous}=={e['track_id']:e['genre'] for e in rows}
    meanpool=mean(score([G.index(t['true_genre']) for t in previous],[G.index(t['A2-Mean_'+str(s)]) for t in previous])[0] for s in SEEDS)
    print('Test macro-F1 with simple MERT mean pooling',round(meanpool,4))
    assert round(meanpool,2)==55.40
    print('\nMatched input comparison, per-seed scores averaged, points')
    print('Encoder Head   Val F1   Test F1   SD   Test Acc   Gap vs pool   Wins')
    times={(r['encoder'],r['head']):float(r['mean_train_s']) for r in read('timing')}
    gaps={(r['encoder'],r['head']):r for r in read('gaps') if r['split']=='test' and r['metric']=='macro_f1'}
    for e in ['MERT','MAEST']:
        for h in ['E5b','C2','D2']:
            k=e+'_'+h
            t=by_seed(rows,k); v=by_seed(vrows,k); u=by_seed(unique,k)
            r=summary[k]=dict(test=t,val=v,unique=u,sec=times[e,h])
            ref=summary[e+'_E5b']['test']
            r['gap']=t['f1']-ref['f1'];r['wins']=sum(a>b for a,b in zip(t['seeds'],ref['seeds']))
            if h!='E5b':
                g=gaps[e,h]; assert abs(float(g['delta_pp'])-r['gap'])<1e-9
                r['ci']=[float(g[q]) for q in ['artist_low975','artist_high975']]
            print(f"{e:7s} {h:4s} {v['f1']:7.3f}  {t['f1']:7.3f}  {t['sd']:5.2f} {t['acc']:8.3f}     {r['gap']:+6.3f}    {r['wins']}/5")
        print('Cross-attention vs pooling:',paired(rows,e))
        print('Unique 797-recording difference',round(summary[e+'_D2']['unique']['f1']-summary[e+'_E5b']['unique']['f1'],4))
        print('Folk F1, validation and test',*[round(summary[e+'_D2'][k]['genres'][2],4) for k in ['val','test']])
        if e=='MERT':print('Cross minus simple mean pooling',round(summary['MERT_D2']['test']['f1']-meanpool,4))
        for h in ['C2','D2']:
            print(e,h,'paired artist 97.5% interval',summary[e+'_'+h]['ci'])
        changes=[]
        for j,genre in enumerate(G):
            sub=[r for r in rows if r['genre']==genre]
            changes.append(round(paired(sub,e)['net'],3))
        print(e,'net correct change by genre',dict(zip(G,changes)))
    assert len(set(r['artist_id'] for r in vrows if r['genre']=='Folk'))==25
    for artist in [True,False]:
        group=[r for r in rows if r['genre']=='Folk' and (r['artist_id']=='77')==artist]
        print('Folk recall','Big Blood' if artist else 'others',len(group),round(100*mean(r[f'MAEST_D2_{s}']==r['label'] for s in SEEDS for r in group),3))
    artists=sorted({r['artist_id'] for r in rows},key=int)
    net_art={a:round(paired([r for r in rows if r['artist_id']==a],'MAEST')['net'],5) for a in artists}
    plus,minus=sum(w>0 for w in net_art.values()),sum(w<0 for w in net_art.values())
    print('MAEST artist net counts + / - / =',plus,minus,len(artists)-plus-minus)
    assert (plus,minus,net_art['3222'])==(30,31,4.2)
    print('Garmisch',sum(r['artist_id']=='3222' for r in rows),'tracks, net',net_art['3222'])
    loo=[]
    for art in artists:
        rr=[r for r in rows if r['artist_id']!=art]
        loo.append((by_seed(rr,'MAEST_D2')['f1']-by_seed(rr,'MAEST_E5b')['f1'],art))
    print('MAEST artist omission extremes',min(loo),max(loo))
    assert min(loo)[1]=='3222' and max(loo)[1]=='77'
    for i in ('10250','12061'):
        r=next(x for x in rows if x['track_id']==i)
        print('FMA',i,r['genre'],{k:[G[int(r[k+'_'+str(s)])] for s in SEEDS] for k in summary})
    assert len([r for r in rows if r['artist_id']=='77' and r['genre']=='Folk'])==91
    est=[k for k in rows[0] if k.startswith(('MAEST','MERT'))]
    print('Correct in all 30, incorrect in all 30:',sum(all(r[k]==r['label'] for k in est) for r in rows),sum(all(r[k]!=r['label'] for k in est) for r in rows))
    for art in ['77','3222']:
        minus=[r for r in rows if r['artist_id']!=art]
        g=by_seed(minus,'MAEST_D2')['f1']-by_seed(minus,'MAEST_E5b')['f1']
        print('Post hoc leave out artist',art,'N',len(minus),'MAEST gap',round(g,4))
    old=read('original_test')
    assert {r['track_id']:r['true_genre'] for r in old}=={r['track_id']:r['genre'] for r in rows}
    print('\n32-d test, seed 17 and available-seed mean')
    for h in 'BACD':
        t=[score([G.index(r['true_genre']) for r in old],[G.index(r[f'{h}_{s}']) for r in old]) for s in (SEEDS if h!='B' else [17])]
        print(h,*[round(i,4) for i in (*t[0][:2],mean(x[0] for x in t),mean(x[1] for x in t))])
    curves={};orig=read('original_validation')
    for h in 'ABCD':
        curves[h]=[by_seed(orig,f'{h}_{n}',seeds=SEEDS if h!='B' else [17]) for n in [10,30,100]]
        print('Validation at 10/30/100%',h,[round(x['f1'],4) for x in curves[h]])
    windows={};a=read('windows')
    for h in ['C2','D2','A2-Mean']:
        windows[h]=[by_seed(a,f'{h}-T{t}',y='true_label') for t in range(1,6)]
        print('1, 2.5, 5, 10, 30 s',h,[round(x['f1'],4) for x in windows[h]])
        print('MERT blocks 12 and 6',h,[round(by_seed(read('layers'),f'{h}-L{t}',y='true_label')['f1'],4) for t in [0,2]])
    print('Injection 23/21/19/13',[round(by_seed(read('positions'),f'P{j}',y='true_label')['f1'],4) for j in range(4)])
    z=read('remapping')
    for groups in [['P'],['R1001','R1002','R1003']]:
        raw=[by_seed(z,g,y='true_label') for g in groups]
        shifts=[[(ord(a)-65-int(r['true_label']))%8==i for i,a in enumerate(r[f'{g}_{s}_letters_k0_to_7']) if i] for g in groups for r in z for s in SEEDS]
        print('Original F1, accuracy and rotated accuracy',groups,mean(r['f1'] for r in raw),mean(r['acc'] for r in raw),100*mean(map(mean,shifts)))
        letters=[r[f'{g}_{s}_letters_k0_to_7'] for g in groups for r in z for s in SEEDS]
        print('Unchanged answer letters after rotating the key (%)',100*mean(a==seq[0] for seq in letters for a in seq[1:]))
    transfer=read('transfer')
    for p in ['mtg6','gt3','mtat4']:
        take=[r for r in transfer if r['panel']==p]
        classes=sorted(set(int(r['label']) for r in take))
        f=[by_seed(take,'full_'+h,classes=classes)['f1'] for h in ['E5b','D2']]
        print(p,len(take),classes,'pool, cross, gap',f,f[1]-f[0])
    print('Transfer interval estimates in points',[(r['panel'],round(float(r['ci975_low'])*100,3),round(float(r['ci975_high'])*100,3)) for r in read('transfer_gaps')])
    print('MERT block selection, training out-of-fold macro-F1',[(x['layers'],round(100*float(x['oof_macro_f1']),3)) for x in read('linear')])
    qa=read('arc')
    assert len(qa)==2268 and all(r['base']==r['bypass'] for r in qa)
    print('\nARC-Easy accuracy, SD and % of changed answers from base')
    for g in ['base','init','B','MERT_C2','MERT_D2','MAEST_C2','MAEST_D2','bypass']:
        keys=[g] if g in ('base','bypass') else [g+'_'+str(s) for s in ([17] if g=='B' else SEEDS)]
        rates=[100*mean(r[key]==r['label'] for r in qa) for key in keys]
        print(g,round(mean(rates),4),round(stdev(rates),4) if len(keys)>1 else '-',round(100*mean(r[key]!=r['base'] for r in qa for key in keys),4))
    print('ARC-Easy raw correct answers',sum(r['base']==r['label'] for r in qa),'of',len(qa))
    history=read('history')
    for enc in ['MERT','MAEST']:
        for h in ['C2','D2','E5b']:
            sub=[r for r in history if r['encoder']==enc and r['head']==h]
            assert abs(sum(float(r['train_s']) for r in sub)/5-times[enc,h])<1e-5
            for s in SEEDS:
                hist=[r for r in sub if int(r['seed'])==s]
                assert [r['epoch'] for r in hist if r['selected']=='True']==[max(hist,key=lambda r:float(r['val_macro_f1']))['epoch']]
    print('Training times and peak validation epochs verified.')
    return summary,curves,windows
def bootstrap(draws=100000):
    """Pairs the same artist draw across all heads and seeds. Compare the stored endpoints."""
    import numpy as np
    from threadpoolctl import threadpool_limits
    rows=read('test')
    systems=[e+'_'+h for e in ['MERT','MAEST'] for h in ['E5b','C2','D2']]
    pred=np.array([[[int(r[f'{k}_{s}']) for r in rows] for k in systems] for s in SEEDS])
    y=np.asarray([int(r['label']) for r in rows])
    artists,inv=np.unique([int(r['artist_id']) for r in rows],return_inverse=True)
    counts=np.zeros((len(artists),len(SEEDS),len(systems),8,2))
    for c in range(8):
        num=2*((pred==c)&(y==c))
        den=(pred==c).astype(int)+(y==c)
        np.add.at(counts[:,:,:,c,0],inv,num.transpose(2,0,1))
        np.add.at(counts[:,:,:,c,1],inv,den.transpose(2,0,1))
    rng=np.random.default_rng(17)
    store=[]
    with threadpool_limits(limits=1):
        for j in range(0,draws,1024):
            w=rng.multinomial(len(artists),np.full(len(artists),1/len(artists)),size=min(draws-j,1024))
            z=(w@counts.reshape(len(artists),-1)).reshape(len(w),5,6,8,2)
            f=100*(z[...,0]/np.maximum(z[...,1],1)).mean((1,3))
            store.append(f[:,[1,2,4,5]]-f[:,[0,0,3,3]])
    for k,interval in zip([systems[i] for i in [1,2,4,5]],np.percentile(np.vstack(store),[1.25,98.75],axis=0).T):
        print(k,interval)
        expected=next(r for r in read('gaps') if r['split']=='test' and r['metric']=='macro_f1' and r['encoder']+'_'+r['head']==k)
        np.testing.assert_allclose(interval,[float(expected[t]) for t in ('artist_low975','artist_high975')],atol=1e-6)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--bootstrap',action='store_true')
    options=parser.parse_args()
    checks()
    if options.bootstrap: bootstrap()
