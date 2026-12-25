"""Render four pairs of editable, equally sized figures for the paper."""
from pathlib import Path
import re,os,sys
from collections import Counter
from statistics import mean
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Polygon
from matplotlib import font_manager as fm
import numpy as np
from reproduce import read,checks,by_seed,SEEDS,paired
here=Path(__file__).resolve().parent
out=here.parent/'Figures'
out.mkdir(exist_ok=True)
font='Arial' if any(f.name=='Arial' for f in fm.fontManager.ttflist) else 'DejaVu Sans'
K='#1A1B2F'; V='#653486'; T='#006E69'; O='#AE4918'; N='#4D5669'; D='#D6DCE4'; LV='#F3EEF7'; LT='#E7F4F2'; L='#F2F5F7'
mpl.rcParams.update({'font.family':font,'font.size':8.5,'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'FMA-B12','axes.unicode_minus':True,'text.color':K,'axes.edgecolor':D,'axes.labelcolor':N,'xtick.color':N,'ytick.color':N,'mathtext.fontset':'stix'})
def sheet(h):
    global fig,main,H
    H=h
    fig=plt.figure(figsize=(5.5,h/72),facecolor='white')
    main=fig.add_axes([0,0,1,1]);main.set(xlim=(0,396),ylim=(h,0));main.axis('off')
def txt(x,y,s,size=8.5,c=K,bold=False,ha='left',va='center',**kw):
    return main.text(x,y,s,fontsize=size,color=c,ha=ha,va=va,fontweight='bold' if bold else 'normal',linespacing=1.08,**kw)
def line(x,y,u,v,c=D,w=.65,**kw):
    return main.plot([x,u],[y,v],lw=w,color=c,solid_capstyle='round',**kw)
def arrow(x,y,u,v,c=N,w=.85):
    main.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=7,linewidth=w,shrinkA=0,shrinkB=0,color=c))
def rect(x,y,w,h,c,edge='none',lw=.6):
    main.add_patch(Rectangle((x,y),w,h,facecolor=c,edgecolor=edge,lw=lw))
def sv(name):
    fig.canvas.draw()
    ren=fig.canvas.get_renderer()
    for ax in fig.axes:
        for t in ax.texts:
            b=t.get_window_extent(ren)
            if b.x0 < -0.7 or b.x1>fig.bbox.width+.7 or b.y0<-.7 or b.y1>fig.bbox.height+.7: print('OUT',name,t.get_text(),b)
    for ext in ['svg','pdf']:
        fig.savefig(out/(name+'.'+ext),dpi=300,transparent=False)
    if '--png' in sys.argv:
        dest=Path(sys.argv[sys.argv.index('--png')+1]); dest.mkdir(parents=True,exist_ok=True)
        fig.savefig(dest/(name+'.png'),dpi=180)
    plt.close(fig)
def sign(x):
    return f'{x:+.2f}'.replace('-','−')
def contrast(mode):
    sheet(106)
    x0,x1=106,296
    X=lambda v:x0+(v+4.5)/7.8*(x1-x0)
    txt(1,6,'Audio input',8.3,N,True);txt(54,6,'Adapter',8.3,N,True)
    txt(x0+2,6,'Pooling leads',8.3,N,True);txt(x1-1,6,'Qwen leads',8.3,N,True,'right')
    txt(393,6,'Gap  [97.5% interval]',8.3,N,True,'right')
    line(1,14,394,14,K,.7);line(1,51.5,394,51.5,D)
    for t in [-4,-3,-2,-1,0,1,2,3]:
        xx=X(t)
        line(xx,16,xx,88,N if t==0 else D,.85 if t==0 else .35)
        txt(xx,96,str(t).replace('-','−'),8,N,False,'center')
    txt(1,32.5,'MERT',9,K,True);txt(1,70.5,'MAEST',9,K,True)
    for i,(enc,h) in enumerate([('MERT','C2'),('MERT','D2'),('MAEST','C2'),('MAEST','D2')]):
        y=[24,41,62,79][i];r=summary[enc+'_'+h];lo,hi=r['ci'];z=r['gap'];c=T if h=='D2' else V
        txt(54,y,'Soft' if h=='C2' else 'Cross',8.5,c,True)
        if mode=='A':
            line(X(lo),y,X(hi),y,c,1.25)
            for xx in [X(lo),X(hi)]:line(xx,y-2.65,xx,y+2.65,c,1)
            main.scatter(X(z),y,s=32,marker='D' if h=='C2' else 'o',linewidth=.65,edgecolor='white',color=c,zorder=5)
        else:
            rect(X(lo),y-4.5,X(hi)-X(lo),9,LV if h=='C2' else LT)
            line(X(lo),y,X(hi),y,c,.9)
            line(X(z),y-4.3,X(z),y+4.3,c,2.6)
        txt(329,y,sign(z),8.7,c,True,'right')
        txt(394,y,'['+sign(lo)+', '+sign(hi)+']',8.35,K,False,'right')
    txt(1,96,'Macro-F1 points',8,N)
    sv('1'+mode+'_effects')
def pipeline(mode):
    sheet(136)
    if mode=='A':
        txt(2,7,'30 s of music',9,K,True)
        txt(198,7,'Frozen music encoder',9,K,True,'center')
        txt(392,7,'Six 768-d vectors',9,K,True,'right')
        for j in range(6):
            rect(2+14*j,17,12,13,LV if j%2 else '#E7DBEF')
            txt(8+j*14,23.5,str(j+1),7.7,V,True,'center')
        arrow(91,23,124,23);txt(198,23,'MERT block 6 or MAEST block 7',8.2,N,False,'center');arrow(272,23,305,23)
        for j in range(6):
            rect(312+j*14,17,11,13,LT)
            for s in range(3):line(314+j*14,20+s*3.4,321+j*14,20+s*3.4,T,.6)
        line(2,37,394,37,K,.75)
        for row,(method,bridge,outcome,color,fill) in enumerate([
            ('Pooling','Learn one weight per segment','Linear classifier',N,L),
            ('Soft prompt','Project each segment to 896 dimensions','Qwen input',V,LV),
            ('Cross-attention','Text queries the six segments','Qwen after block 23',T,LT)]):
            y=53+27*row
            rect(2,y-10,77,20,fill);txt(6,y,method,8.8,color,True)
            arrow(83,y,94,y,color);txt(99,y,bridge,8.5,K)
            arrow(260,y,274,y,color);txt(281,y,outcome,8.6,color,True)
        line(2,121,394,121,D)
        txt(2,130,'All three predict one of eight genres. Only the two adapters use a language model.',8.3,N)
    else:
        txt(198,7,'Six 5 s segments from one recording',9.3,K,True,'center')
        arrow(198,14,198,23)
        rect(63,24,270,19,L)
        txt(198,33.5,'Frozen MERT or MAEST produces six 768-d vectors',8.8,K,True,'center')
        line(198,43,198,50,N,.8);line(64,50,332,50,N,.8)
        for x,c,fill,cap,desc,down in [(64,N,L,'Audio pooling','Score segments and\ntake a weighted sum','Linear classifier'),(198,V,LV,'Soft prompt','Map each segment to\na Qwen embedding','All 24 Qwen blocks'),(332,T,LT,'Cross-attention','Query the segments\nafter Qwen block 23','Final Qwen block')]:
            arrow(x,50,x,57,c)
            rect(x-61,59,122,39,fill)
            txt(x,67,cap,9,c,True,'center')
            txt(x,85,desc,8.5,K,False,'center')
            arrow(x,99,x,107,c)
            txt(x,115,down,8.6,c,True,'center')
        line(2,122,394,122,D)
        txt(198,130,'Each route selects one of the same eight genres.',8.6,N,False,'center')
    sv('2'+mode+'_architecture')
def axis(x,y,w,h,low,high,ticks,xticks,labels):
    ax=fig.add_axes([x/396,(H-y-h)/H,w/396,h/H])
    ax.set_ylim(low,high);ax.set_yticks(ticks)
    ax.set_xticks(xticks,labels)
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='both',length=0,labelsize=8,pad=3)
    ax.set_axisbelow(True);ax.yaxis.grid(True,lw=.52,color=D)
    return ax
def key(x,y,col,m,label):
    line(x,y,x+11,y,col,1.35)
    main.scatter(x+5.5,y,s=15,marker=m,color=col,zorder=5)
    txt(x+15,y,label,8.2,K)
def curves_plot(mode):
    sheet(139)
    txt(2,7,'A   Training set size',9.3,K,True);txt(207,7,'B   Segment duration',9.3,K,True)
    txt(2,20,'MERT block 12, 32 dimensions',8.35,N);txt(207,20,'MERT block 6, 768 dimensions',8.35,N)
    line(195,3,195,135,D)
    key(6,34,N,'s','Direct');key(55,34,O,'^','Text');key(102,34,V,'D','Soft');key(146,34,T,'o','Cross')
    key(252,34,V,'D','Soft');key(321,34,T,'o','Cross')
    for j in range(2):
        x=[640,1920,6385] if j==0 else [1,2.5,5,10,30]
        ax=axis(31+205*j,45,146 if not j else 149,65,5 if not j else 58,55 if not j else 63,[10,20,30,40,50] if not j else [58,59,60,61,62,63],np.arange(len(x)),['640','1,920','6,385'] if not j else ['1','2.5','5','10','30'])
        ax.set_xlim(-.21,len(x)-.79)
        ax.set_ylabel('Validation macro-F1',fontsize=8.0,labelpad=2)
        rows=[('A',N,'s'),('B',O,'^'),('C',V,'D'),('D',T,'o')] if not j else [('C2',V,'D'),('D2',T,'o')]
        for ix,(head,c,m) in enumerate(rows):
            r=curves[head] if not j else windows[head]
            y=np.array([k['f1'] for k in r]); sd=np.array([k['sd'] for k in r])
            xx=np.arange(len(x))
            if mode=='A':
                ax.plot(xx,y,marker=m,markersize=4.5,markeredgewidth=.55,markeredgecolor='white',color=c,lw=1.5,ls='--' if head=='B' else '-',clip_on=True)
            else:
                xx=xx+(ix-(len(rows)-1)/2)*(.075 if not j else .12)
                ax.plot(xx,y,marker=m,markersize=4.6,color=c,lw=.7)
                if head!='B':ax.vlines(xx,y-sd,y+sd,color=c,lw=1.3)
        if mode=='B':
            if j:ax.set_ylim(57.9,64.2);ax.set_yticks([58,60,62,64])
            else:ax.set_ylim(4.5,55)
        txt(104+205*j,133,'Training tracks' if not j else 'Seconds per segment',8.5,N,False,'center')
    sv('3'+mode+'_data_windows')
def artist(mode):
    sheet(103)
    rs=read('test')
    def effect(rows):return by_seed(rows,'MAEST_D2')['f1']-by_seed(rows,'MAEST_E5b')['f1']
    q=effect(rs);names=sorted({r['artist_id'] for r in rs})
    gaps={a:effect([r for r in rs if r['artist_id']!=a]) for a in names}
    assert min(gaps,key=gaps.get)=='3222' and max(gaps,key=gaps.get)=='77'
    data=np.array(sorted(gaps.values()))
    if mode=='A':
        txt(2,7,'Effect of omitting one test artist',9,K,True)
        txt(393,7,'Cross-attention minus pooling, MAEST',8.35,N,False,'right')
        x=lambda val:15+val*300
        for t in np.arange(0,1.21,.2):
            line(x(t),39,x(t),70,D,.4);txt(x(t),79,f'{t:.1f}',8,N,False,'center')
        for v in data:
            line(x(v),42,x(v),65,T,.65,alpha=.58)
        line(x(q),33,x(q),68,K,1.3,ls='--')
        for val,cap,c,align in [(.1616808011,'Garmisch',O,'center'),(q,'All artists',K,'center'),(1.1552344,'Big Blood',V,'right')]:
            xx=x(val)
            txt(xx,25,cap+'  '+sign(val),8.4,c,True,align)
            line(xx,33,xx,66,c,1.5,ls='--' if c==K else '-')
        line(15,69,375,69,N,.7)
        txt(196,96,'Test macro-F1 gap (points)',8.6,N,False,'center')
    else:
        txt(2,7,'MAEST cross-attention advantage',9,K,True)
        txt(393,7,'vs. pooling, macro-F1 points',8.4,N,False,'right')
        x=lambda v:148+v*181
        for t in [0,.3,.6,.9,1.2]:
            line(x(t),17,x(t),83,D,.5);txt(x(t),94,f'{t:.1f}',8,N,False,'center')
        for k,(name,z,c) in enumerate([('Without Garmisch',data.min(),O),('All 202 artists',q,T),('Without Big Blood',data.max(),V)]):
            y=27+23*k
            txt(2,y,name,8.6,K,False);txt(137,y,sign(z),8.7,c,True,'right')
            rect(x(0),y-4,x(z)-x(0),8,c)
        line(148,83,365,83,N)
    sv('4'+mode+'_artists')
if __name__=='__main__':
    summary,curves,windows=checks()
    for m in 'AB':
        contrast(m);pipeline(m);curves_plot(m);artist(m)
